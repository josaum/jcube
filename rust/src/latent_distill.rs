//! Pure-Rust Sedenion / Calibrated Latent Distillation kernels & Arrow IPC FFI.
//!
//! Zero PyO3, zero NumPy C ABI, zero CUDA, zero additional Cargo dependencies (`INV-003`).
//! Provides:
//! 1. Canonical and sign-randomized Cayley-Dickson algebra (`CayleyDicksonTable`),
//!    exact skew-Cayley orthogonal frames `Q = (I - S)^{-1}(I + S)`, and pre-baked
//!    fused encode/decode inference plans (`DistillAdapterPlan`).
//! 2. Sub-microsecond CPU forward inference (`forward_batch_into`, Rayon-parallelized
//!    for large batches with zero-allocation stack-resident inner loops for `block_dim <= 64`)
//!    with exact float64 parity against `event_jepa_cube.latent_distillation.CalibratedLatentAdapter`.
//! 3. Theorem 6 margin-safe trust-region enforcement (`apply_latent_trust_region` in `O(D)`
//!    and streaming `apply_head_trust_region` in `O(VD)` without materializing an `N x V`
//!    logit buffer).
//! 4. Exact Eq. (4) target-normalized temporal-difference loss and prediction gradient
//!    (`temporal_difference_loss_into`) with overflow-safe norm division.
//! 5. Additive C-ABI `extern "C"` exports (`jcube_distill_*`) preserving `jcube_graph_abi_version() == 1`
//!    with strict `catch_unwind` panic containment, pointer/bounds checks, and `INV-005`/`INV-013`/`INV-014`
//!    keyed Arrow IPC `node_id` & finiteness guards.

use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, LargeStringArray, RecordBatch,
    StringArray,
};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::{read_ipc_batches, IpcBuffer};

/// Hard element bound matching `rust/src/learning.rs` (`INV-014`).
pub const MAX_DISTILL_ELEMENTS: usize = 32_000_000;
const UNIT_EPS: f64 = 1e-12;
const ENERGY_EPS: f64 = 1e-8;
const PARALLEL_ROW_THRESHOLD: usize = 64;
const STACK_BLOCK_CAP: usize = 64;

/// Supported adapter topologies matching `CalibratedLatentAdapter`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistillTopology {
    Rank6 = 0,
    Static = 1,
    Ordered = 2,
    Split = 3,
}

impl DistillTopology {
    /// Decode integer topology discriminant across the C ABI.
    pub fn from_u32(code: u32) -> Result<Self, String> {
        match code {
            0 => Ok(Self::Rank6),
            1 => Ok(Self::Static),
            2 => Ok(Self::Ordered),
            3 => Ok(Self::Split),
            _ => Err(format!("invalid distill topology code: {code}")),
        }
    }
}

/// Bitflags packing adapter boolean configuration across the C ABI.
pub const FLAG_CALIBRATED_SPLIT: u32 = 1 << 0;
pub const FLAG_SYMMETRIC_GATES: u32 = 1 << 1;
pub const FLAG_DYNAMIC_ENERGY_NORM: u32 = 1 << 2;
/// Set only when caller validated parameter buffers as finite/immutable once at plan creation.
pub const FLAG_PARAMS_VALIDATED: u32 = 1 << 3;

const TILE_ROWS: usize = 8;
const HEAD_TR_TILE_ROWS: usize = 16;
const LATENT_TR_PARALLEL_ELEMS: usize = 262_144;

/// Metrics returned by [`temporal_difference_loss_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalLossOutput {
    pub loss: f64,
    pub state_loss: f64,
    pub change_loss: f64,
    pub pair_count: usize,
}

/// Recursive Biss et al. Cayley-Dickson basis product sign `e_i * e_j = sign * e_{i ^ j}`.
fn recursive_cd_sign(dim: usize, i: usize, j: usize) -> f64 {
    if dim == 1 {
        return 1.0;
    }
    let half = dim / 2;
    let i_hi = i >= half;
    let j_hi = j >= half;
    let i_lo = i & (half - 1);
    let j_lo = j & (half - 1);
    // (a, b)(c, d) = (a c - d_bar b, d a + b c_bar)
    match (i_hi, j_hi) {
        (false, false) => recursive_cd_sign(half, i_lo, j_lo),
        (true, true) => {
            // - d_bar * b; conj(e_{j_lo}) = +1 if j_lo == 0 else -1
            let conj = if j_lo == 0 { 1.0 } else { -1.0 };
            -conj * recursive_cd_sign(half, j_lo, i_lo)
        }
        (false, true) => {
            // d * a
            recursive_cd_sign(half, j_lo, i_lo)
        }
        (true, false) => {
            // b * c_bar
            let conj = if j_lo == 0 { 1.0 } else { -1.0 };
            conj * recursive_cd_sign(half, i_lo, j_lo)
        }
    }
}

/// Precomputed Cayley-Dickson algebra multiplication table of power-of-two dimension `dim`.
#[derive(Debug, Clone)]
pub struct CayleyDicksonTable {
    dim: usize,
    signs: Vec<f64>,
    left_signs: Vec<f64>,
}

impl CayleyDicksonTable {
    /// Construct the canonical Biss et al. Cayley-Dickson algebra `A_n` (`dim = 2^n`).
    pub fn canonical(dim: usize) -> Result<Self, String> {
        if dim == 0 || !dim.is_power_of_two() {
            return Err("Cayley-Dickson dimension must be a positive power of two".into());
        }
        let mut signs = vec![0.0; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                signs[i * dim + j] = recursive_cd_sign(dim, i, j);
            }
        }
        Self::from_signs(dim, signs)
    }

    /// Construct from an explicit `(dim, dim)` row-major sign table with entries in `{-1.0, +1.0}`.
    pub fn from_signs(dim: usize, signs: Vec<f64>) -> Result<Self, String> {
        if dim == 0 || !dim.is_power_of_two() {
            return Err("Cayley-Dickson dimension must be a positive power of two".into());
        }
        if signs.len() != dim * dim {
            return Err(format!(
                "signs length {} must equal dim*dim ({})",
                signs.len(),
                dim * dim
            ));
        }
        if signs.iter().any(|&v| v != 1.0 && v != -1.0) {
            return Err("signs must contain only -1.0 or +1.0".into());
        }
        // left_signs[k, j] = signs[k ^ j, j] so (L(a) @ b)_k = sum_j left_signs[k, j] * a[k ^ j] * b[j]
        let mut left_signs = vec![0.0; dim * dim];
        for k in 0..dim {
            for j in 0..dim {
                left_signs[k * dim + j] = signs[(k ^ j) * dim + j];
            }
        }
        Ok(Self {
            dim,
            signs,
            left_signs,
        })
    }

    /// Construct directly from precomputed `left_signs` `(dim, dim)` row-major entries in `{-1, +1}`.
    pub fn from_left_signs(dim: usize, left_signs: Vec<f64>) -> Result<Self, String> {
        if dim == 0 || !dim.is_power_of_two() {
            return Err("Cayley-Dickson dimension must be a positive power of two".into());
        }
        if left_signs.len() != dim * dim {
            return Err(format!(
                "left_signs length {} must equal dim*dim ({})",
                left_signs.len(),
                dim * dim
            ));
        }
        if left_signs.iter().any(|&v| v != 1.0 && v != -1.0) {
            return Err("left_signs must contain only -1.0 or +1.0".into());
        }
        let mut signs = vec![0.0; dim * dim];
        for k in 0..dim {
            for j in 0..dim {
                signs[(k ^ j) * dim + j] = left_signs[k * dim + j];
            }
        }
        Ok(Self {
            dim,
            signs,
            left_signs,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn signs(&self) -> &[f64] {
        &self.signs
    }

    pub fn left_signs(&self) -> &[f64] {
        &self.left_signs
    }

    /// Build dense row-major `(dim, dim)` left-multiplication matrix `L(x)`.
    pub fn left_matrix(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        if x.len() != self.dim {
            return Err(format!("expected vector len {}, got {}", self.dim, x.len()));
        }
        let d = self.dim;
        let mut mat = vec![0.0; d * d];
        for k in 0..d {
            let row = k * d;
            for j in 0..d {
                mat[row + j] = x[k ^ j] * self.left_signs[row + j];
            }
        }
        Ok(mat)
    }

    /// Compute Cayley-Dickson product `a * b` into caller-provided `out`.
    pub fn multiply(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<(), String> {
        let d = self.dim;
        if a.len() != d || b.len() != d || out.len() != d {
            return Err(format!("multiply operands must all have length {d}"));
        }
        cd_mul_unchecked(a, b, &self.left_signs, d, out);
        Ok(())
    }
}

#[inline]
fn cd_mul_unchecked(a: &[f64], b: &[f64], left_signs: &[f64], d: usize, out: &mut [f64]) {
    for (k, slot) in out.iter_mut().enumerate().take(d) {
        let row = &left_signs[k * d..(k + 1) * d];
        let mut acc = 0.0f64;
        for j in 0..d {
            acc += row[j] * a[k ^ j] * b[j];
        }
        *slot = acc;
    }
}

/// Solve `A X = B` for `d x d` matrices using Gauss-Jordan elimination with partial pivoting.
fn solve_matrix_system(a_in: &[f64], b_in: &[f64], d: usize) -> Result<Vec<f64>, String> {
    if a_in.len() != d * d || b_in.len() != d * d {
        return Err("matrix dimensions mismatch".into());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..d {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * d + col].abs();
        for r in (col + 1)..d {
            let val = a[r * d + col].abs();
            if val > pivot_abs {
                pivot_abs = val;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-15 {
            return Err("singular matrix in Cayley orthogonal solve".into());
        }
        if pivot_row != col {
            for k in 0..d {
                a.swap(col * d + k, pivot_row * d + k);
                b.swap(col * d + k, pivot_row * d + k);
            }
        }
        let inv_pivot = 1.0 / a[col * d + col];
        for k in col..d {
            a[col * d + k] *= inv_pivot;
        }
        for k in 0..d {
            b[col * d + k] *= inv_pivot;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let factor = a[r * d + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..d {
                a[r * d + k] -= factor * a[col * d + k];
            }
            for k in 0..d {
                b[r * d + k] -= factor * b[col * d + k];
            }
        }
    }
    Ok(b)
}

/// Compute exact Cayley orthogonal frame `Q = (I - S)^{-1} (I + S)` from upper-triangular `angles`.
pub fn cayley_orthogonal_frame(angles: &[f64], block_dim: usize) -> Result<Vec<f64>, String> {
    let expected = block_dim * block_dim.saturating_sub(1) / 2;
    if angles.len() != expected {
        return Err(format!(
            "angles length {} must equal block_dim*(block_dim-1)/2 ({expected})",
            angles.len()
        ));
    }
    if angles.iter().any(|v| !v.is_finite()) {
        return Err("angles must be finite".into());
    }
    let mut lhs = vec![0.0; block_dim * block_dim];
    let mut rhs = vec![0.0; block_dim * block_dim];
    for i in 0..block_dim {
        lhs[i * block_dim + i] = 1.0;
        rhs[i * block_dim + i] = 1.0;
    }
    let mut idx = 0usize;
    for i in 0..block_dim {
        for j in (i + 1)..block_dim {
            let s = angles[idx];
            idx += 1;
            // S[i, j] = s, S[j, i] = -s
            // I - S has -s at (i, j) and +s at (j, i)
            lhs[i * block_dim + j] = -s;
            lhs[j * block_dim + i] = s;
            // I + S has +s at (i, j) and -s at (j, i)
            rhs[i * block_dim + j] = s;
            rhs[j * block_dim + i] = -s;
        }
    }
    solve_matrix_system(&lhs, &rhs, block_dim)
}

/// Bake fused encode `(U * d, D)` and decode `(D, U * d)` matrices from raw structured parameters.
///
/// Matches `CalibratedLatentAdapter` exactly:
/// - `A_mat[u * d + k, b * d + m] = (L(conj(a[u, b] @ Q^T)) @ Q)[k, m]`
/// - `C_mat[b * d + m, u * d + j] = (Q^T @ L(c[u, b] @ Q^T))[m, j]`
#[allow(clippy::too_many_arguments)]
pub fn bake_fused_matrices(
    dim: usize,
    units: usize,
    block_dim: usize,
    a: &[f64],
    c: &[f64],
    angles: &[f64],
    outer_table: &CayleyDicksonTable,
    out_a_mat: &mut [f64],
    out_c_mat: &mut [f64],
) -> Result<(), String> {
    if dim == 0
        || units == 0
        || block_dim < 4
        || !block_dim.is_power_of_two()
        || !dim.is_multiple_of(block_dim)
    {
        return Err("invalid (dim, units, block_dim) configuration".into());
    }
    if outer_table.dim() != block_dim {
        return Err("outer_table dimension must match block_dim".into());
    }
    let num_blocks = dim / block_dim;
    let param_len = units.checked_mul(dim).ok_or("parameter size overflow")?;
    let fused_len = units
        .checked_mul(block_dim)
        .and_then(|v| v.checked_mul(dim))
        .ok_or("fused matrix size overflow")?;
    if a.len() != param_len || c.len() != param_len {
        return Err(format!("a and c must each have length {param_len}"));
    }
    if out_a_mat.len() != fused_len || out_c_mat.len() != fused_len {
        return Err(format!(
            "out_a_mat and out_c_mat must each have length {fused_len}"
        ));
    }
    if a.iter().any(|v| !v.is_finite()) || c.iter().any(|v| !v.is_finite()) {
        return Err("a and c must be finite".into());
    }

    let q = cayley_orthogonal_frame(angles, block_dim)?;
    let d = block_dim;
    let ud = units * d;
    let mut a_rot = vec![0.0; d];
    let mut c_rot = vec![0.0; d];

    for u in 0..units {
        for b in 0..num_blocks {
            let base = (u * num_blocks + b) * d;
            let a_blk = &a[base..base + d];
            let c_blk = &c[base..base + d];
            // a_rot = a_blk @ Q^T -> a_rot[j] = sum_m a_blk[m] * Q[j, m]
            for j in 0..d {
                let q_row = &q[j * d..(j + 1) * d];
                let mut acc_a = 0.0;
                let mut acc_c = 0.0;
                for m in 0..d {
                    acc_a += a_blk[m] * q_row[m];
                    acc_c += c_blk[m] * q_row[m];
                }
                a_rot[j] = acc_a;
                c_rot[j] = acc_c;
            }
            // Conjugate a_rot: keep coord 0, negate 1..d
            for val in a_rot.iter_mut().skip(1) {
                *val = -*val;
            }
            let left_a = outer_table.left_matrix(&a_rot)?;
            let left_c = outer_table.left_matrix(&c_rot)?;

            // A_mat[u*d + k, b*d + m] = sum_j left_a[k, j] * Q[j, m]
            for k in 0..d {
                let out_row = (u * d + k) * dim + b * d;
                let la_row = &left_a[k * d..(k + 1) * d];
                for m in 0..d {
                    let mut acc = 0.0;
                    for j in 0..d {
                        acc += la_row[j] * q[j * d + m];
                    }
                    out_a_mat[out_row + m] = acc;
                }
            }
            // C_mat[b*d + m, u*d + j] = sum_k Q[k, m] * left_c[k, j]
            for m in 0..d {
                let out_row = (b * d + m) * ud + u * d;
                for j in 0..d {
                    let mut acc = 0.0;
                    for k in 0..d {
                        acc += q[k * d + m] * left_c[k * d + j];
                    }
                    out_c_mat[out_row + j] = acc;
                }
            }
        }
    }
    Ok(())
}

/// Pre-baked pure-Rust inference plan for `CalibratedLatentAdapter`.
///
/// Holds contiguous row-major `a_mat` and `c_mat` matrices for cache-friendly,
/// zero-allocation per-row inference across all topologies (`rank6`, `static`, `ordered`, `split`,
/// and sign-randomized outer/inner variants).
#[derive(Debug, Clone)]
pub struct DistillAdapterPlan {
    pub topology: DistillTopology,
    pub dim: usize,
    pub units: usize,
    pub block_dim: usize,
    pub calibrated_split: bool,
    pub symmetric_gates: bool,
    pub dynamic_energy_norm: bool,
    pub rms_eps: f64,
    pub a_mat: Vec<f64>,
    pub c_mat: Vec<f64>,
    pub gains: Vec<f64>,
    pub gamma: Vec<f64>,
    pub inner_left_signs: Vec<f64>,
    pub half_left_signs: Vec<f64>,
}

impl DistillAdapterPlan {
    /// Build a pre-baked inference plan directly from raw adapter parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parameters(
        topology: DistillTopology,
        dim: usize,
        units: usize,
        block_dim: usize,
        calibrated_split: bool,
        symmetric_gates: bool,
        dynamic_energy_norm: bool,
        rms_eps: f64,
        a: &[f64],
        c: &[f64],
        gains: &[f64],
        angles: &[f64],
        gamma: &[f64],
        outer_table: Option<&CayleyDicksonTable>,
        inner_table: Option<&CayleyDicksonTable>,
    ) -> Result<Self, String> {
        validate_plan_dims(dim, units, block_dim, rms_eps, gamma)?;
        let param_len = units.checked_mul(dim).ok_or("parameter size overflow")?;
        if a.len() != param_len || c.len() != param_len {
            return Err(format!("a and c must each have length {param_len}"));
        }
        if a.iter().any(|v| !v.is_finite()) || c.iter().any(|v| !v.is_finite()) {
            return Err("a and c must be finite".into());
        }

        if topology == DistillTopology::Rank6 {
            return Ok(Self {
                topology,
                dim,
                units,
                block_dim,
                calibrated_split,
                symmetric_gates,
                dynamic_energy_norm,
                rms_eps,
                a_mat: a.to_vec(),
                c_mat: c.to_vec(),
                gains: Vec::new(),
                gamma: gamma.to_vec(),
                inner_left_signs: Vec::new(),
                half_left_signs: Vec::new(),
            });
        }

        if gains.len() != units * block_dim || gains.iter().any(|v| !v.is_finite()) {
            return Err("gains must be finite with length units * block_dim".into());
        }
        let canonical_outer;
        let outer_ref = match outer_table {
            Some(t) => t,
            None => {
                canonical_outer = CayleyDicksonTable::canonical(block_dim)?;
                &canonical_outer
            }
        };
        let fused_len = units
            .checked_mul(block_dim)
            .and_then(|v| v.checked_mul(dim))
            .ok_or("fused matrix size overflow")?;
        let mut a_mat = vec![0.0; fused_len];
        let mut c_mat = vec![0.0; fused_len];
        bake_fused_matrices(
            dim, units, block_dim, a, c, angles, outer_ref, &mut a_mat, &mut c_mat,
        )?;

        let inner_left_signs = if topology == DistillTopology::Ordered {
            match inner_table {
                Some(t) => {
                    if t.dim() != block_dim {
                        return Err("inner_table dimension must match block_dim".into());
                    }
                    t.left_signs().to_vec()
                }
                None => CayleyDicksonTable::canonical(block_dim)?
                    .left_signs()
                    .to_vec(),
            }
        } else {
            Vec::new()
        };
        let half_left_signs = if topology == DistillTopology::Split {
            CayleyDicksonTable::canonical(block_dim / 2)?
                .left_signs()
                .to_vec()
        } else {
            Vec::new()
        };

        Ok(Self {
            topology,
            dim,
            units,
            block_dim,
            calibrated_split,
            symmetric_gates,
            dynamic_energy_norm,
            rms_eps,
            a_mat,
            c_mat,
            gains: gains.to_vec(),
            gamma: gamma.to_vec(),
            inner_left_signs,
            half_left_signs,
        })
    }

    /// Run forward pass over `n_rows` hidden-state triples, returning a newly allocated `Vec<f64>`.
    pub fn forward_batch(
        &self,
        h10: &[f64],
        h20: &[f64],
        h30: &[f64],
        n_rows: usize,
    ) -> Result<Vec<f64>, String> {
        let total = n_rows.checked_mul(self.dim).ok_or("batch size overflow")?;
        let mut out = vec![0.0; total];
        self.forward_batch_into(h10, h20, h30, n_rows, &mut out)?;
        Ok(out)
    }

    /// Run forward pass over `n_rows` hidden-state triples directly into caller-owned `out`.
    pub fn forward_batch_into(
        &self,
        h10: &[f64],
        h20: &[f64],
        h30: &[f64],
        n_rows: usize,
        out: &mut [f64],
    ) -> Result<(), String> {
        let cfg = FusedForwardRef {
            topology: self.topology,
            dim: self.dim,
            units: self.units,
            block_dim: self.block_dim,
            calibrated_split: self.calibrated_split,
            symmetric_gates: self.symmetric_gates,
            dynamic_energy_norm: self.dynamic_energy_norm,
            params_validated: true,
            rms_eps: self.rms_eps,
            a_mat: &self.a_mat,
            c_mat: &self.c_mat,
            gains: &self.gains,
            gamma: &self.gamma,
            inner_left_signs: &self.inner_left_signs,
            half_left_signs: &self.half_left_signs,
        };
        forward_fused_into(&cfg, h10, h20, h30, n_rows, out)
    }

    /// Run keyed Arrow IPC forward inference enforcing strict `INV-005`/`INV-013` `node_id` hygiene.
    pub fn forward_arrow_ipc(&self, ipc_bytes: &[u8]) -> Result<Vec<u8>, String> {
        let cfg = FusedForwardRef {
            topology: self.topology,
            dim: self.dim,
            units: self.units,
            block_dim: self.block_dim,
            calibrated_split: self.calibrated_split,
            symmetric_gates: self.symmetric_gates,
            dynamic_energy_norm: self.dynamic_energy_norm,
            params_validated: true,
            rms_eps: self.rms_eps,
            a_mat: &self.a_mat,
            c_mat: &self.c_mat,
            gains: &self.gains,
            gamma: &self.gamma,
            inner_left_signs: &self.inner_left_signs,
            half_left_signs: &self.half_left_signs,
        };
        forward_arrow_ipc_with_ref(&cfg, ipc_bytes)
    }
}

fn validate_plan_dims(
    dim: usize,
    units: usize,
    block_dim: usize,
    rms_eps: f64,
    gamma: &[f64],
) -> Result<(), String> {
    if dim == 0
        || units == 0
        || block_dim < 4
        || !block_dim.is_power_of_two()
        || !dim.is_multiple_of(block_dim)
    {
        return Err("invalid (dim, units, block_dim) configuration".into());
    }
    if !rms_eps.is_finite() || rms_eps <= 0.0 {
        return Err("rms_eps must be finite and positive".into());
    }
    if gamma.len() != dim || gamma.iter().any(|v| !v.is_finite()) {
        return Err(format!("gamma must be finite with length {dim}"));
    }
    Ok(())
}

/// Borrowed view over baked adapter buffers (used by both `DistillAdapterPlan` and zero-copy C ABI).
struct FusedForwardRef<'a> {
    topology: DistillTopology,
    dim: usize,
    units: usize,
    block_dim: usize,
    calibrated_split: bool,
    symmetric_gates: bool,
    dynamic_energy_norm: bool,
    params_validated: bool,
    rms_eps: f64,
    a_mat: &'a [f64],
    c_mat: &'a [f64],
    gains: &'a [f64],
    gamma: &'a [f64],
    inner_left_signs: &'a [f64],
    half_left_signs: &'a [f64],
}

impl FusedForwardRef<'_> {
    fn validate(&self) -> Result<(), String> {
        if self.dim == 0
            || self.units == 0
            || self.block_dim < 4
            || !self.block_dim.is_power_of_two()
            || !self.dim.is_multiple_of(self.block_dim)
        {
            return Err("invalid (dim, units, block_dim) configuration".into());
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err("rms_eps must be finite and positive".into());
        }
        if self.gamma.len() != self.dim {
            return Err(format!("gamma must have length {}", self.dim));
        }
        if !self.params_validated && self.gamma.iter().any(|v| !v.is_finite()) {
            return Err("gamma must be finite".into());
        }
        if self.topology == DistillTopology::Rank6 {
            let need = self.units.checked_mul(self.dim).ok_or("size overflow")?;
            if self.a_mat.len() != need || self.c_mat.len() != need {
                return Err(format!("rank6 a_mat and c_mat must have length {need}"));
            }
            if !self.params_validated
                && (self.a_mat.iter().any(|v| !v.is_finite())
                    || self.c_mat.iter().any(|v| !v.is_finite()))
            {
                return Err("rank6 matrices must be finite".into());
            }
            return Ok(());
        }
        let ud = self
            .units
            .checked_mul(self.block_dim)
            .ok_or("units*block_dim overflow")?;
        let fused = ud
            .checked_mul(self.dim)
            .ok_or("fused matrix size overflow")?;
        if self.a_mat.len() != fused || self.c_mat.len() != fused {
            return Err(format!("fused a_mat and c_mat must have length {fused}"));
        }
        if self.gains.len() != ud {
            return Err(format!("gains must have length {ud}"));
        }
        if !self.params_validated
            && (self.a_mat.iter().any(|v| !v.is_finite())
                || self.c_mat.iter().any(|v| !v.is_finite())
                || self.gains.iter().any(|v| !v.is_finite()))
        {
            return Err("adapter parameters must be finite".into());
        }
        if self.topology == DistillTopology::Ordered {
            let need = self.block_dim * self.block_dim;
            if self.inner_left_signs.len() != need
                || (!self.params_validated
                    && self.inner_left_signs.iter().any(|&v| v != 1.0 && v != -1.0))
            {
                return Err(format!(
                    "ordered topology requires inner_left_signs of length {need} with +-1 entries"
                ));
            }
        } else if self.topology == DistillTopology::Split {
            let half = self.block_dim / 2;
            let need = half * half;
            if self.half_left_signs.len() != need
                || (!self.params_validated
                    && self.half_left_signs.iter().any(|&v| v != 1.0 && v != -1.0))
            {
                return Err(format!(
                    "split topology requires half_left_signs of length {need} with +-1 entries"
                ));
            }
        }
        Ok(())
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
fn rms_slice(x: &[f64], rms_eps: f64) -> f64 {
    let sq = dot_slice(x, x);
    (sq / (x.len() as f64) + rms_eps).sqrt()
}

#[inline]
fn unit_normalize_into(src: &[f64], dst: &mut [f64]) {
    let sq = dot_slice(src, src);
    let inv = 1.0 / sq.max(UNIT_EPS).sqrt();
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        *o = v * inv;
    }
}

fn forward_row_rank6(
    cfg: &FusedForwardRef<'_>,
    h30_row: &[f64],
    out_row: &mut [f64],
    v_buf: &mut [f64],
    z0_buf: &mut [f64],
) {
    let dim = cfg.dim;
    let units = cfg.units;
    let inv_scale = 1.0 / (dim as f64).sqrt();
    let r30 = rms_slice(h30_row, cfg.rms_eps);
    let inv_r30 = 1.0 / r30;
    for i in 0..dim {
        v_buf[i] = h30_row[i] * inv_r30;
    }
    for (u, slot) in z0_buf.iter_mut().enumerate().take(units) {
        let a_row = &cfg.a_mat[u * dim..(u + 1) * dim];
        *slot = dot_slice(v_buf, a_row) * inv_scale;
    }
    // delta[j] = sum_u z0[u] * c_mat[u, j]
    out_row.fill(0.0);
    for (u, &zu) in z0_buf.iter().enumerate().take(units) {
        let c_row = &cfg.c_mat[u * dim..(u + 1) * dim];
        for (o, &cval) in out_row.iter_mut().zip(c_row.iter()) {
            *o += zu * cval;
        }
    }
    let mut pre_sq = 0.0;
    for i in 0..dim {
        let pre = h30_row[i] + r30 * out_row[i];
        out_row[i] = pre;
        pre_sq += pre * pre;
    }
    let inv_rpre = 1.0 / (pre_sq / (dim as f64) + cfg.rms_eps).sqrt();
    for (o, &g) in out_row.iter_mut().zip(cfg.gamma.iter()) {
        *o = *o * inv_rpre * g;
    }
}

struct StructuredScratch {
    v: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    enc_x: Vec<f64>,
    enc_y: Vec<f64>,
    hidden: Vec<f64>,
    p_buf: Vec<f64>,
    q_buf: Vec<f64>,
    pz_buf: Vec<f64>,
    m_buf: Vec<f64>,
}

impl StructuredScratch {
    fn new(dim: usize, units: usize, block_dim: usize) -> Self {
        let ud = units * block_dim;
        Self {
            v: vec![0.0; dim],
            x: vec![0.0; dim],
            y: vec![0.0; dim],
            z: vec![0.0; ud],
            enc_x: vec![0.0; ud],
            enc_y: vec![0.0; ud],
            hidden: vec![0.0; ud],
            p_buf: vec![0.0; block_dim],
            q_buf: vec![0.0; block_dim],
            pz_buf: vec![0.0; block_dim],
            m_buf: vec![0.0; block_dim],
        }
    }
}

fn forward_row_structured(
    cfg: &FusedForwardRef<'_>,
    h10_row: &[f64],
    h20_row: &[f64],
    h30_row: &[f64],
    out_row: &mut [f64],
    sc: &mut StructuredScratch,
) {
    let dim = cfg.dim;
    let units = cfg.units;
    let d = cfg.block_dim;
    let ud = units * d;
    let inv_scale = 1.0 / (dim as f64).sqrt();

    let r30 = rms_slice(h30_row, cfg.rms_eps);
    let inv_r30 = 1.0 / r30;
    for (v_slot, &h) in sc.v.iter_mut().zip(h30_row.iter()) {
        *v_slot = h * inv_r30;
    }

    if cfg.topology == DistillTopology::Static {
        for r in 0..ud {
            let a_row = &cfg.a_mat[r * dim..(r + 1) * dim];
            sc.z[r] = dot_slice(&sc.v, a_row) * inv_scale;
        }
        for u in 0..units {
            let base = u * d;
            sc.hidden[base] = if cfg.symmetric_gates {
                cfg.gains[base] * sc.z[base]
            } else {
                sc.z[base]
            };
            for k in 1..d {
                sc.hidden[base + k] = cfg.gains[base + k] * sc.z[base + k];
            }
        }
    } else {
        let inv_r10 = 1.0 / rms_slice(h10_row, cfg.rms_eps);
        let mut diff_sq = 0.0;
        for i in 0..dim {
            sc.x[i] = h10_row[i] * inv_r10;
            let diff = h20_row[i] - h10_row[i];
            sc.y[i] = diff;
            diff_sq += diff * diff;
        }
        let inv_rdiff = 1.0 / (diff_sq / (dim as f64) + cfg.rms_eps).sqrt();
        for val in &mut sc.y[..dim] {
            *val *= inv_rdiff;
        }

        // Fuse v, x, y dot products against each row of A_mat with 4-way unrolled accumulators
        // so A_mat is streamed from L2 ONCE and FP64 FMA latency chains are broken!
        let chunks = dim / 4;
        for r in 0..ud {
            let a_row = &cfg.a_mat[r * dim..(r + 1) * dim];
            let (mut dv0, mut dv1, mut dv2, mut dv3) = (0.0, 0.0, 0.0, 0.0);
            let (mut dx0, mut dx1, mut dx2, mut dx3) = (0.0, 0.0, 0.0, 0.0);
            let (mut dy0, mut dy1, mut dy2, mut dy3) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..chunks {
                let b = i * 4;
                let (a0, a1, a2, a3) = (a_row[b], a_row[b + 1], a_row[b + 2], a_row[b + 3]);
                dv0 += a0 * sc.v[b];
                dv1 += a1 * sc.v[b + 1];
                dv2 += a2 * sc.v[b + 2];
                dv3 += a3 * sc.v[b + 3];
                dx0 += a0 * sc.x[b];
                dx1 += a1 * sc.x[b + 1];
                dx2 += a2 * sc.x[b + 2];
                dx3 += a3 * sc.x[b + 3];
                dy0 += a0 * sc.y[b];
                dy1 += a1 * sc.y[b + 1];
                dy2 += a2 * sc.y[b + 2];
                dy3 += a3 * sc.y[b + 3];
            }
            let mut dv = (dv0 + dv1) + (dv2 + dv3);
            let mut dx = (dx0 + dx1) + (dx2 + dx3);
            let mut dy = (dy0 + dy1) + (dy2 + dy3);
            for (((&a_val, &vv), &xv), &yv) in a_row[chunks * 4..]
                .iter()
                .zip(&sc.v[chunks * 4..])
                .zip(&sc.x[chunks * 4..])
                .zip(&sc.y[chunks * 4..])
            {
                dv += a_val * vv;
                dx += a_val * xv;
                dy += a_val * yv;
            }
            sc.z[r] = dv * inv_scale;
            sc.enc_x[r] = dx;
            sc.enc_y[r] = dy;
        }

        let half = d / 2;
        for u in 0..units {
            let base = u * d;
            let zu = &sc.z[base..base + d];
            let ex = &sc.enc_x[base..base + d];
            let ey = &sc.enc_y[base..base + d];

            if cfg.topology == DistillTopology::Split {
                if cfg.calibrated_split {
                    unit_normalize_into(&ex[..half], &mut sc.p_buf[..half]);
                    unit_normalize_into(&ex[half..], &mut sc.p_buf[half..]);
                    unit_normalize_into(&ey[..half], &mut sc.q_buf[..half]);
                    unit_normalize_into(&ey[half..], &mut sc.q_buf[half..]);
                } else {
                    unit_normalize_into(ex, &mut sc.p_buf[..d]);
                    unit_normalize_into(ey, &mut sc.q_buf[..d]);
                }
                cd_mul_unchecked(
                    &sc.p_buf[..half],
                    &zu[..half],
                    cfg.half_left_signs,
                    half,
                    &mut sc.pz_buf[..half],
                );
                cd_mul_unchecked(
                    &sc.p_buf[half..],
                    &zu[half..],
                    cfg.half_left_signs,
                    half,
                    &mut sc.pz_buf[half..],
                );
                cd_mul_unchecked(
                    &sc.q_buf[..half],
                    &sc.pz_buf[..half],
                    cfg.half_left_signs,
                    half,
                    &mut sc.m_buf[..half],
                );
                cd_mul_unchecked(
                    &sc.q_buf[half..],
                    &sc.pz_buf[half..],
                    cfg.half_left_signs,
                    half,
                    &mut sc.m_buf[half..],
                );
            } else {
                // Ordered 32D (including random_inner / random_outer / random_both sign tables)
                unit_normalize_into(ex, &mut sc.p_buf[..d]);
                unit_normalize_into(ey, &mut sc.q_buf[..d]);
                cd_mul_unchecked(
                    &sc.p_buf[..d],
                    zu,
                    cfg.inner_left_signs,
                    d,
                    &mut sc.pz_buf[..d],
                );
                cd_mul_unchecked(
                    &sc.q_buf[..d],
                    &sc.pz_buf[..d],
                    cfg.inner_left_signs,
                    d,
                    &mut sc.m_buf[..d],
                );
            }

            let alpha_en = if cfg.dynamic_energy_norm {
                let s_z = dot_slice(zu, zu) + ENERGY_EPS;
                let s_m = dot_slice(&sc.m_buf[..d], &sc.m_buf[..d]) + ENERGY_EPS;
                (s_z / s_m).sqrt()
            } else {
                1.0
            };

            sc.hidden[base] = if cfg.symmetric_gates {
                cfg.gains[base] * zu[0]
            } else {
                zu[0]
            };
            for k in 1..d {
                sc.hidden[base + k] = cfg.gains[base + k] * (alpha_en * sc.m_buf[k]);
            }
        }
    }

    // Decode: delta[m] = dot(C_mat[m], hidden), residual + final RMSNorm
    let mut pre_sq = 0.0;
    for m in 0..dim {
        let c_row = &cfg.c_mat[m * ud..(m + 1) * ud];
        let delta = dot_slice(c_row, &sc.hidden);
        let pre = h30_row[m] + r30 * delta;
        out_row[m] = pre;
        pre_sq += pre * pre;
    }
    let inv_rpre = 1.0 / (pre_sq / (dim as f64) + cfg.rms_eps).sqrt();
    for (o, &g) in out_row.iter_mut().zip(cfg.gamma.iter()) {
        *o = *o * inv_rpre * g;
    }
}

/// Tile-reusable scratch space processing up to `TILE_ROWS` (8) tokens per `A_mat`/`C_mat` pass.
struct TileScratch {
    v: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    r30: [f64; TILE_ROWS],
    z: Vec<f64>,
    enc_x: Vec<f64>,
    enc_y: Vec<f64>,
    hidden: Vec<f64>,
    p_buf: Vec<f64>,
    q_buf: Vec<f64>,
    pz_buf: Vec<f64>,
    m_buf: Vec<f64>,
}

impl TileScratch {
    fn new(dim: usize, units: usize, block_dim: usize) -> Self {
        let ud = units * block_dim;
        Self {
            v: vec![0.0; TILE_ROWS * dim],
            x: vec![0.0; TILE_ROWS * dim],
            y: vec![0.0; TILE_ROWS * dim],
            r30: [0.0; TILE_ROWS],
            z: vec![0.0; TILE_ROWS * ud],
            enc_x: vec![0.0; TILE_ROWS * ud],
            enc_y: vec![0.0; TILE_ROWS * ud],
            hidden: vec![0.0; TILE_ROWS * ud],
            p_buf: vec![0.0; block_dim],
            q_buf: vec![0.0; block_dim],
            pz_buf: vec![0.0; block_dim],
            m_buf: vec![0.0; block_dim],
        }
    }
}

/// Process a micro-tile of `tile_len <= TILE_ROWS` tokens while streaming `A_mat` and `C_mat` ONCE.
fn forward_tile_structured(
    cfg: &FusedForwardRef<'_>,
    h10_tile: &[f64],
    h20_tile: &[f64],
    h30_tile: &[f64],
    out_tile: &mut [f64],
    tile_len: usize,
    ts: &mut TileScratch,
) {
    let dim = cfg.dim;
    let units = cfg.units;
    let d = cfg.block_dim;
    let ud = units * d;
    let inv_scale = 1.0 / (dim as f64).sqrt();

    // 1. Pre-normalize v (and x, y for non-static) for every token in the tile
    for t in 0..tile_len {
        let h30_row = &h30_tile[t * dim..(t + 1) * dim];
        let r30 = rms_slice(h30_row, cfg.rms_eps);
        ts.r30[t] = r30;
        let inv_r30 = 1.0 / r30;
        let v_dst = &mut ts.v[t * dim..(t + 1) * dim];
        for (o, &h) in v_dst.iter_mut().zip(h30_row.iter()) {
            *o = h * inv_r30;
        }
        if cfg.topology != DistillTopology::Static {
            let h10_row = &h10_tile[t * dim..(t + 1) * dim];
            let h20_row = &h20_tile[t * dim..(t + 1) * dim];
            let inv_r10 = 1.0 / rms_slice(h10_row, cfg.rms_eps);
            let x_dst = &mut ts.x[t * dim..(t + 1) * dim];
            let y_dst = &mut ts.y[t * dim..(t + 1) * dim];
            let mut diff_sq = 0.0;
            for i in 0..dim {
                x_dst[i] = h10_row[i] * inv_r10;
                let diff = h20_row[i] - h10_row[i];
                y_dst[i] = diff;
                diff_sq += diff * diff;
            }
            let inv_rdiff = 1.0 / (diff_sq / (dim as f64) + cfg.rms_eps).sqrt();
            for val in y_dst.iter_mut() {
                *val *= inv_rdiff;
            }
        }
    }

    // 2. Stream A_mat ONCE across all `tile_len` tokens (8x L2/RAM reuse!)
    if cfg.topology == DistillTopology::Static {
        for r in 0..ud {
            let a_row = &cfg.a_mat[r * dim..(r + 1) * dim];
            for t in 0..tile_len {
                let v_row = &ts.v[t * dim..(t + 1) * dim];
                ts.z[t * ud + r] = dot_slice(v_row, a_row) * inv_scale;
            }
        }
        for t in 0..tile_len {
            let z_t = &ts.z[t * ud..(t + 1) * ud];
            let h_t = &mut ts.hidden[t * ud..(t + 1) * ud];
            for u in 0..units {
                let base = u * d;
                h_t[base] = if cfg.symmetric_gates {
                    cfg.gains[base] * z_t[base]
                } else {
                    z_t[base]
                };
                for k in 1..d {
                    h_t[base + k] = cfg.gains[base + k] * z_t[base + k];
                }
            }
        }
    } else {
        for r in 0..ud {
            let a_row = &cfg.a_mat[r * dim..(r + 1) * dim];
            for t in 0..tile_len {
                let v_row = &ts.v[t * dim..(t + 1) * dim];
                let x_row = &ts.x[t * dim..(t + 1) * dim];
                let y_row = &ts.y[t * dim..(t + 1) * dim];
                ts.z[t * ud + r] = dot_slice(a_row, v_row) * inv_scale;
                ts.enc_x[t * ud + r] = dot_slice(a_row, x_row);
                ts.enc_y[t * ud + r] = dot_slice(a_row, y_row);
            }
        }

        let half = d / 2;
        for t in 0..tile_len {
            let z_t = &ts.z[t * ud..(t + 1) * ud];
            let ex_t = &ts.enc_x[t * ud..(t + 1) * ud];
            let ey_t = &ts.enc_y[t * ud..(t + 1) * ud];
            let h_t = &mut ts.hidden[t * ud..(t + 1) * ud];
            for u in 0..units {
                let base = u * d;
                let zu = &z_t[base..base + d];
                let ex = &ex_t[base..base + d];
                let ey = &ey_t[base..base + d];

                if cfg.topology == DistillTopology::Split {
                    if cfg.calibrated_split {
                        unit_normalize_into(&ex[..half], &mut ts.p_buf[..half]);
                        unit_normalize_into(&ex[half..], &mut ts.p_buf[half..]);
                        unit_normalize_into(&ey[..half], &mut ts.q_buf[..half]);
                        unit_normalize_into(&ey[half..], &mut ts.q_buf[half..]);
                    } else {
                        unit_normalize_into(ex, &mut ts.p_buf[..d]);
                        unit_normalize_into(ey, &mut ts.q_buf[..d]);
                    }
                    cd_mul_unchecked(
                        &ts.p_buf[..half],
                        &zu[..half],
                        cfg.half_left_signs,
                        half,
                        &mut ts.pz_buf[..half],
                    );
                    cd_mul_unchecked(
                        &ts.p_buf[half..],
                        &zu[half..],
                        cfg.half_left_signs,
                        half,
                        &mut ts.pz_buf[half..],
                    );
                    cd_mul_unchecked(
                        &ts.q_buf[..half],
                        &ts.pz_buf[..half],
                        cfg.half_left_signs,
                        half,
                        &mut ts.m_buf[..half],
                    );
                    cd_mul_unchecked(
                        &ts.q_buf[half..],
                        &ts.pz_buf[half..],
                        cfg.half_left_signs,
                        half,
                        &mut ts.m_buf[half..],
                    );
                } else {
                    unit_normalize_into(ex, &mut ts.p_buf[..d]);
                    unit_normalize_into(ey, &mut ts.q_buf[..d]);
                    cd_mul_unchecked(
                        &ts.p_buf[..d],
                        zu,
                        cfg.inner_left_signs,
                        d,
                        &mut ts.pz_buf[..d],
                    );
                    cd_mul_unchecked(
                        &ts.q_buf[..d],
                        &ts.pz_buf[..d],
                        cfg.inner_left_signs,
                        d,
                        &mut ts.m_buf[..d],
                    );
                }

                let alpha_en = if cfg.dynamic_energy_norm {
                    let s_z = dot_slice(zu, zu) + ENERGY_EPS;
                    let s_m = dot_slice(&ts.m_buf[..d], &ts.m_buf[..d]) + ENERGY_EPS;
                    (s_z / s_m).sqrt()
                } else {
                    1.0
                };

                h_t[base] = if cfg.symmetric_gates {
                    cfg.gains[base] * zu[0]
                } else {
                    zu[0]
                };
                for k in 1..d {
                    h_t[base + k] = cfg.gains[base + k] * (alpha_en * ts.m_buf[k]);
                }
            }
        }
    }

    // 3. Stream C_mat ONCE across all `tile_len` tokens (8x L2/RAM reuse!)
    let mut pre_sq = [0.0f64; TILE_ROWS];
    for m in 0..dim {
        let c_row = &cfg.c_mat[m * ud..(m + 1) * ud];
        for t in 0..tile_len {
            let h_t = &ts.hidden[t * ud..(t + 1) * ud];
            let delta = dot_slice(c_row, h_t);
            let pre = h30_tile[t * dim + m] + ts.r30[t] * delta;
            out_tile[t * dim + m] = pre;
            pre_sq[t] += pre * pre;
        }
    }
    for (t, &psq) in pre_sq.iter().enumerate().take(tile_len) {
        let inv_rpre = 1.0 / (psq / (dim as f64) + cfg.rms_eps).sqrt();
        let out_row = &mut out_tile[t * dim..(t + 1) * dim];
        for (o, &g) in out_row.iter_mut().zip(cfg.gamma.iter()) {
            *o = *o * inv_rpre * g;
        }
    }
}

fn forward_fused_into(
    cfg: &FusedForwardRef<'_>,
    h10: &[f64],
    h20: &[f64],
    h30: &[f64],
    n_rows: usize,
    out: &mut [f64],
) -> Result<(), String> {
    cfg.validate()?;
    let total = n_rows.checked_mul(cfg.dim).ok_or("batch size overflow")?;
    if total > MAX_DISTILL_ELEMENTS {
        return Err(format!(
            "batch element count {total} exceeds limit {MAX_DISTILL_ELEMENTS}"
        ));
    }
    if h10.len() != total || h20.len() != total || h30.len() != total || out.len() != total {
        return Err(format!(
            "h10, h20, h30, and out must each have length {total}"
        ));
    }
    if n_rows == 0 {
        return Ok(());
    }
    if h30.iter().any(|v| !v.is_finite()) {
        return Err("h30 contains non-finite values".into());
    }
    if cfg.topology != DistillTopology::Rank6
        && cfg.topology != DistillTopology::Static
        && (h10.iter().any(|v| !v.is_finite()) || h20.iter().any(|v| !v.is_finite()))
    {
        return Err("h10 or h20 contains non-finite values".into());
    }

    let dim = cfg.dim;
    if cfg.topology == DistillTopology::Rank6 {
        if n_rows < PARALLEL_ROW_THRESHOLD {
            let mut v_buf = vec![0.0; dim];
            let mut z0_buf = vec![0.0; cfg.units];
            for r in 0..n_rows {
                let sl = r * dim..(r + 1) * dim;
                forward_row_rank6(cfg, &h30[sl.clone()], &mut out[sl], &mut v_buf, &mut z0_buf);
            }
        } else {
            out.par_chunks_exact_mut(dim).enumerate().for_each_init(
                || (vec![0.0; dim], vec![0.0; cfg.units]),
                |(v_buf, z0_buf), (r, out_row)| {
                    let sl = r * dim..(r + 1) * dim;
                    forward_row_rank6(cfg, &h30[sl], out_row, v_buf, z0_buf);
                },
            );
        }
    } else if n_rows == 1 {
        let mut sc = StructuredScratch::new(dim, cfg.units, cfg.block_dim);
        forward_row_structured(cfg, h10, h20, h30, out, &mut sc);
    } else if n_rows < 32 {
        let mut ts = TileScratch::new(dim, cfg.units, cfg.block_dim);
        let mut start = 0usize;
        while start < n_rows {
            let tlen = (n_rows - start).min(TILE_ROWS);
            let sl = start * dim..(start + tlen) * dim;
            forward_tile_structured(
                cfg,
                &h10[sl.clone()],
                &h20[sl.clone()],
                &h30[sl.clone()],
                &mut out[sl],
                tlen,
                &mut ts,
            );
            start += tlen;
        }
    } else {
        let tile_elems = TILE_ROWS * dim;
        out.par_chunks_mut(tile_elems).enumerate().for_each_init(
            || TileScratch::new(dim, cfg.units, cfg.block_dim),
            |ts, (tile_idx, out_tile)| {
                let start = tile_idx * TILE_ROWS;
                let tlen = out_tile.len() / dim;
                let sl = start * dim..(start + tlen) * dim;
                forward_tile_structured(
                    cfg,
                    &h10[sl.clone()],
                    &h20[sl.clone()],
                    &h30[sl],
                    out_tile,
                    tlen,
                    ts,
                );
            },
        );
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("adapter output contained non-finite values".into());
    }
    Ok(())
}

/// Extract a `(n_rows, dim)` float64 flat buffer from an Arrow `FixedSizeList<Float32|Float64>` column.
fn extract_fsl_f64(column: &ArrayRef, expected_dim: usize, name: &str) -> Result<Vec<f64>, String> {
    let fsl = column
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| format!("column {name} must be FixedSizeList"))?;
    if fsl.null_count() != 0 {
        return Err(format!("column {name} must not contain nulls"));
    }
    let width =
        usize::try_from(fsl.value_length()).map_err(|_| format!("invalid width for {name}"))?;
    if width != expected_dim {
        return Err(format!(
            "column {name} width {width} does not match adapter dim {expected_dim}"
        ));
    }
    let n_rows = fsl.len();
    let total = n_rows.checked_mul(width).ok_or("element count overflow")?;
    if total > MAX_DISTILL_ELEMENTS {
        return Err(format!(
            "column {name} element count {total} exceeds limit {MAX_DISTILL_ELEMENTS}"
        ));
    }
    let values = fsl.values();
    if values.null_count() != 0 {
        return Err(format!("column {name} values must not contain nulls"));
    }
    let offset = fsl.offset() * width;
    let mut out = Vec::with_capacity(total);
    if let Some(arr) = values.as_any().downcast_ref::<Float64Array>() {
        for i in offset..offset + total {
            let v = arr.value(i);
            if !v.is_finite() {
                return Err(format!("column {name} contains non-finite values"));
            }
            out.push(v);
        }
    } else if let Some(arr) = values.as_any().downcast_ref::<Float32Array>() {
        for i in offset..offset + total {
            let v = f64::from(arr.value(i));
            if !v.is_finite() {
                return Err(format!("column {name} contains non-finite values"));
            }
            out.push(v);
        }
    } else {
        return Err(format!(
            "column {name} must have Float32 or Float64 elements"
        ));
    }
    Ok(out)
}

/// Keyed Arrow IPC forward enforcing `INV-005`/`INV-013` strict non-null, non-empty, unique `node_id`.
fn forward_arrow_ipc_with_ref(
    cfg: &FusedForwardRef<'_>,
    ipc_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    cfg.validate()?;
    let (_, batches) = read_ipc_batches(ipc_bytes)?;
    let mut node_ids: Vec<String> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut h10_all: Vec<f64> = Vec::new();
    let mut h20_all: Vec<f64> = Vec::new();
    let mut h30_all: Vec<f64> = Vec::new();

    for batch in &batches {
        let id_col = batch
            .column_by_name("node_id")
            .ok_or("Arrow table must contain column node_id")?;
        if id_col.null_count() != 0 {
            return Err("node_id must not contain nulls".into());
        }
        if let Some(s) = id_col.as_any().downcast_ref::<StringArray>() {
            for i in 0..s.len() {
                let val = s.value(i);
                if val.is_empty() {
                    return Err("node_id must not contain empty strings".into());
                }
                if !seen_ids.insert(val.to_string()) {
                    return Err("node_id must contain unique values".into());
                }
                node_ids.push(val.to_string());
            }
        } else if let Some(s) = id_col.as_any().downcast_ref::<LargeStringArray>() {
            for i in 0..s.len() {
                let val = s.value(i);
                if val.is_empty() {
                    return Err("node_id must not contain empty strings".into());
                }
                if !seen_ids.insert(val.to_string()) {
                    return Err("node_id must contain unique values".into());
                }
                node_ids.push(val.to_string());
            }
        } else {
            return Err("node_id must be Arrow string or large_string".into());
        }

        let c10 = batch
            .column_by_name("h10")
            .ok_or("Arrow table must contain column h10")?;
        let c20 = batch
            .column_by_name("h20")
            .ok_or("Arrow table must contain column h20")?;
        let c30 = batch
            .column_by_name("h30")
            .ok_or("Arrow table must contain column h30")?;
        h10_all.extend_from_slice(&extract_fsl_f64(c10, cfg.dim, "h10")?);
        h20_all.extend_from_slice(&extract_fsl_f64(c20, cfg.dim, "h20")?);
        h30_all.extend_from_slice(&extract_fsl_f64(c30, cfg.dim, "h30")?);
        if h30_all.len() > MAX_DISTILL_ELEMENTS {
            return Err(format!(
                "total element count exceeds limit {MAX_DISTILL_ELEMENTS}"
            ));
        }
    }

    let n_rows = node_ids.len();
    if n_rows == 0 {
        return Err("node_id must be nonempty".into());
    }
    let mut pred_f64 = vec![0.0; n_rows * cfg.dim];
    forward_fused_into(cfg, &h10_all, &h20_all, &h30_all, n_rows, &mut pred_f64)?;

    let f32_max = f64::from(f32::MAX);
    let mut pred_f32 = Vec::with_capacity(pred_f64.len());
    for &v in &pred_f64 {
        if !v.is_finite() || v.abs() > f32_max {
            return Err("adapted embedding overflowed float32 representation".into());
        }
        pred_f32.push(v as f32);
    }

    let item_field = Arc::new(Field::new("item", DataType::Float32, false));
    let emb_arr = FixedSizeListArray::try_new(
        item_field.clone(),
        i32::try_from(cfg.dim).map_err(|_| "dim exceeds i32")?,
        Arc::new(Float32Array::from(pred_f32)),
        None,
    )
    .map_err(|e| e.to_string())?;
    let id_arr = StringArray::from(node_ids);
    let schema = Arc::new(Schema::new(vec![
        Field::new("node_id", DataType::Utf8, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                item_field,
                i32::try_from(cfg.dim).map_err(|_| "dim exceeds i32")?,
            ),
            false,
        ),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(id_arr), Arc::new(emb_arr)])
        .map_err(|e| e.to_string())?;

    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut out, &schema).map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// **Theorem 6 (Pure-Latent $O(D)$ Trust Region):** scale `delta = adapted - parent` by
/// `alpha = min(1, max_logit_range / max(row_contrast_bound * ||delta||_2, eps))`.
#[allow(clippy::too_many_arguments)]
pub fn apply_latent_trust_region(
    parent: &[f64],
    adapted: &[f64],
    n_rows: usize,
    dim: usize,
    row_contrast_bound: f64,
    max_logit_range: f64,
    eps: f64,
    out_bounded: &mut [f64],
    out_scales: &mut [f64],
) -> Result<(), String> {
    if dim == 0 {
        return Err("dim must be positive".into());
    }
    if !row_contrast_bound.is_finite() || row_contrast_bound <= 0.0 {
        return Err("row_contrast_bound must be finite and positive".into());
    }
    if !max_logit_range.is_finite() || max_logit_range <= 0.0 {
        return Err("max_logit_range must be finite and positive".into());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("eps must be finite and positive".into());
    }
    let total = n_rows.checked_mul(dim).ok_or("size overflow")?;
    if total > MAX_DISTILL_ELEMENTS {
        return Err(format!(
            "element count {total} exceeds limit {MAX_DISTILL_ELEMENTS}"
        ));
    }
    if parent.len() != total
        || adapted.len() != total
        || out_bounded.len() != total
        || out_scales.len() != n_rows
    {
        return Err("trust region buffer length mismatch".into());
    }
    let run_row = |r: usize, bounded_row: &mut [f64], scale_slot: &mut f64| -> bool {
        let p_row = &parent[r * dim..(r + 1) * dim];
        let a_row = &adapted[r * dim..(r + 1) * dim];
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let chunks = dim / 4;
        for i in 0..chunks {
            let b = i * 4;
            let d0 = a_row[b] - p_row[b];
            let d1 = a_row[b + 1] - p_row[b + 1];
            let d2 = a_row[b + 2] - p_row[b + 2];
            let d3 = a_row[b + 3] - p_row[b + 3];
            s0 += d0 * d0;
            s1 += d1 * d1;
            s2 += d2 * d2;
            s3 += d3 * d3;
        }
        let mut sq = (s0 + s1) + (s2 + s3);
        for i in (chunks * 4)..dim {
            let d = a_row[i] - p_row[i];
            sq += d * d;
        }
        if !sq.is_finite() {
            return false;
        }
        let range = row_contrast_bound * sq.sqrt();
        let alpha = (max_logit_range / range.max(eps)).min(1.0);
        *scale_slot = alpha;
        let mut ok = true;
        for i in 0..dim {
            let val = p_row[i] + alpha * (a_row[i] - p_row[i]);
            ok &= val.is_finite();
            bounded_row[i] = val;
        }
        ok
    };
    let all_ok = if total < LATENT_TR_PARALLEL_ELEMS {
        let mut ok = true;
        for r in 0..n_rows {
            if !run_row(
                r,
                &mut out_bounded[r * dim..(r + 1) * dim],
                &mut out_scales[r],
            ) {
                ok = false;
                break;
            }
        }
        ok
    } else {
        out_bounded
            .par_chunks_exact_mut(dim)
            .zip(out_scales.par_iter_mut())
            .enumerate()
            .all(|(r, (bounded_row, scale_slot))| run_row(r, bounded_row, scale_slot))
    };
    if !all_ok {
        return Err("parent and adapted states must be finite".into());
    }
    Ok(())
}

/// **Theorem 6 (Streaming Exact-Head $O(VD)$ Trust Region):** computes exact
/// `max_j (W_S delta)_j - min_j (W_S delta)_j` per row WITHOUT allocating an `N x V` logit matrix.
/// Tiles up to 16 tokens per `student_head` pass to cut vocabulary RAM traffic by up to 16x.
#[allow(clippy::too_many_arguments)]
pub fn apply_head_trust_region(
    parent: &[f64],
    adapted: &[f64],
    student_head: &[f64],
    n_rows: usize,
    vocab: usize,
    dim: usize,
    max_logit_range: f64,
    eps: f64,
    out_bounded: &mut [f64],
    out_scales: &mut [f64],
) -> Result<(), String> {
    if dim == 0 || vocab == 0 {
        return Err("dim and vocab must be positive".into());
    }
    if !max_logit_range.is_finite() || max_logit_range <= 0.0 {
        return Err("max_logit_range must be finite and positive".into());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("eps must be finite and positive".into());
    }
    let total = n_rows.checked_mul(dim).ok_or("size overflow")?;
    let head_len = vocab.checked_mul(dim).ok_or("head size overflow")?;
    if total > MAX_DISTILL_ELEMENTS {
        return Err(format!(
            "element count {total} exceeds limit {MAX_DISTILL_ELEMENTS}"
        ));
    }
    if parent.len() != total
        || adapted.len() != total
        || student_head.len() != head_len
        || out_bounded.len() != total
        || out_scales.len() != n_rows
    {
        return Err("head trust region buffer length mismatch".into());
    }
    if parent.iter().any(|v| !v.is_finite()) || adapted.iter().any(|v| !v.is_finite()) {
        return Err("inputs to head trust region must be finite".into());
    }
    if n_rows == 0 {
        return Ok(());
    }

    // Stream student_head across tiles of up to HEAD_TR_TILE_ROWS (16) tokens simultaneously
    let run_tile = |tile_idx: usize, bounded_tile: &mut [f64], scale_tile: &mut [f64]| -> bool {
        let start = tile_idx * HEAD_TR_TILE_ROWS;
        let tlen = scale_tile.len();
        let mut deltas = vec![0.0; tlen * dim];
        for t in 0..tlen {
            let p_row = &parent[(start + t) * dim..(start + t + 1) * dim];
            let a_row = &adapted[(start + t) * dim..(start + t + 1) * dim];
            let d_row = &mut deltas[t * dim..(t + 1) * dim];
            for i in 0..dim {
                d_row[i] = a_row[i] - p_row[i];
            }
        }

        // Parallelize across vocabulary chunks when row count is small so all cores stay busy
        let vocab_chunk = 1024usize;
        let (b_min, b_max, head_finite) = if n_rows <= HEAD_TR_TILE_ROWS && vocab >= 2048 {
            student_head
                .par_chunks(vocab_chunk * dim)
                .map(|w_chunk| {
                    let mut mn = [f64::INFINITY; HEAD_TR_TILE_ROWS];
                    let mut mx = [f64::NEG_INFINITY; HEAD_TR_TILE_ROWS];
                    let mut ok = true;
                    let v_count = w_chunk.len() / dim;
                    for v in 0..v_count {
                        let w_row = &w_chunk[v * dim..(v + 1) * dim];
                        for t in 0..tlen {
                            let s = dot_slice(w_row, &deltas[t * dim..(t + 1) * dim]);
                            if !s.is_finite() {
                                ok = false;
                            }
                            if s < mn[t] {
                                mn[t] = s;
                            }
                            if s > mx[t] {
                                mx[t] = s;
                            }
                        }
                    }
                    (mn, mx, ok)
                })
                .reduce(
                    || {
                        (
                            [f64::INFINITY; HEAD_TR_TILE_ROWS],
                            [f64::NEG_INFINITY; HEAD_TR_TILE_ROWS],
                            true,
                        )
                    },
                    |(mut mn1, mut mx1, ok1), (mn2, mx2, ok2)| {
                        for t in 0..tlen {
                            if mn2[t] < mn1[t] {
                                mn1[t] = mn2[t];
                            }
                            if mx2[t] > mx1[t] {
                                mx1[t] = mx2[t];
                            }
                        }
                        (mn1, mx1, ok1 && ok2)
                    },
                )
        } else {
            let mut mn = [f64::INFINITY; HEAD_TR_TILE_ROWS];
            let mut mx = [f64::NEG_INFINITY; HEAD_TR_TILE_ROWS];
            let mut ok = true;
            for v in 0..vocab {
                let w_row = &student_head[v * dim..(v + 1) * dim];
                for t in 0..tlen {
                    let s = dot_slice(w_row, &deltas[t * dim..(t + 1) * dim]);
                    if !s.is_finite() {
                        ok = false;
                    }
                    if s < mn[t] {
                        mn[t] = s;
                    }
                    if s > mx[t] {
                        mx[t] = s;
                    }
                }
            }
            (mn, mx, ok)
        };

        if !head_finite {
            return false;
        }
        for t in 0..tlen {
            let range = (b_max[t] - b_min[t]).max(0.0);
            let alpha = (max_logit_range / range.max(eps)).min(1.0);
            scale_tile[t] = alpha;
            let p_row = &parent[(start + t) * dim..(start + t + 1) * dim];
            let d_row = &deltas[t * dim..(t + 1) * dim];
            let b_row = &mut bounded_tile[t * dim..(t + 1) * dim];
            for i in 0..dim {
                b_row[i] = p_row[i] + alpha * d_row[i];
            }
        }
        true
    };

    let tile_elems = HEAD_TR_TILE_ROWS * dim;
    let all_ok = if n_rows <= HEAD_TR_TILE_ROWS {
        run_tile(0, out_bounded, out_scales)
    } else {
        out_bounded
            .par_chunks_mut(tile_elems)
            .zip(out_scales.par_chunks_mut(HEAD_TR_TILE_ROWS))
            .enumerate()
            .all(|(tile_idx, (b_tile, s_tile))| run_tile(tile_idx, b_tile, s_tile))
    };
    if !all_ok {
        return Err("student_head or logits contained non-finite values".into());
    }
    Ok(())
}

/// Safe row L2 norm avoiding `v * v` overflow for large representable values (`~1e155`).
fn row_l2_norm(row: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    for &v in row {
        let a = v.abs();
        if a > scale {
            scale = a;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &v in row {
        let r = v / scale;
        sum_sq += r * r;
    }
    scale * sum_sq.sqrt()
}

/// Exact Eq. (4) temporal-difference loss and prediction gradient (unweighted or target-normalized).
///
/// Matches `event_jepa_cube.temporal_loss.temporal_difference_loss` identically, including
/// overflow-safe norm division and strict `sequence_offsets` validation.
#[allow(clippy::too_many_arguments)]
pub fn temporal_difference_loss_into(
    predicted: &[f64],
    target: &[f64],
    n_rows: usize,
    dim: usize,
    sequence_offsets: &[usize],
    delta_weight: f64,
    normalize_by_target: bool,
    eps: f64,
    out_grad: &mut [f64],
) -> Result<TemporalLossOutput, String> {
    if n_rows == 0 || dim == 0 {
        return Err("predicted and target must be nonempty".into());
    }
    if !delta_weight.is_finite() || delta_weight < 0.0 {
        return Err("delta_weight must be finite and non-negative".into());
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err("eps must be finite and positive".into());
    }
    let total = n_rows.checked_mul(dim).ok_or("size overflow")?;
    if total > MAX_DISTILL_ELEMENTS {
        return Err(format!(
            "element count {total} exceeds limit {MAX_DISTILL_ELEMENTS}"
        ));
    }
    if predicted.len() != total || target.len() != total || out_grad.len() != total {
        return Err("predicted, target, and out_grad must have length n_rows * dim".into());
    }
    if sequence_offsets.len() < 2
        || sequence_offsets[0] != 0
        || *sequence_offsets.last().unwrap() != n_rows
        || sequence_offsets.windows(2).any(|w| w[1] <= w[0])
    {
        return Err("sequence_offsets must strictly increase from 0 to n_rows".into());
    }
    if predicted.iter().any(|v| !v.is_finite()) || target.iter().any(|v| !v.is_finite()) {
        return Err("predicted and target must contain only finite values".into());
    }

    let mut is_pair_start = vec![false; n_rows.saturating_sub(1)];
    let mut pair_count = 0usize;
    for w in sequence_offsets.windows(2) {
        let (start, end) = (w[0], w[1]);
        if end > start + 1 {
            for slot in is_pair_start.iter_mut().take(end - 1).skip(start) {
                *slot = true;
            }
            pair_count += end - start - 1;
        }
    }

    out_grad.fill(0.0);

    let (state_loss, change_loss) = if normalize_by_target {
        let eps_sqrt = eps.sqrt();
        let mut t_norms = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let nrm = row_l2_norm(&target[r * dim..(r + 1) * dim]).max(eps_sqrt);
            t_norms.push(nrm);
        }
        let mut state_sum = 0.0f64;
        let state_scale = 2.0 / (n_rows as f64);
        for r in 0..n_rows {
            let p_row = &predicted[r * dim..(r + 1) * dim];
            let t_row = &target[r * dim..(r + 1) * dim];
            let g_row = &mut out_grad[r * dim..(r + 1) * dim];
            let nrm = t_norms[r];
            let mut row_ratio_sq = 0.0f64;
            for i in 0..dim {
                let ratio = (p_row[i] - t_row[i]) / nrm;
                row_ratio_sq += ratio * ratio;
                g_row[i] = (state_scale * ratio) / nrm;
            }
            state_sum += row_ratio_sq;
        }
        let state_loss = state_sum / (n_rows as f64);

        let mut change_loss = 0.0f64;
        if pair_count > 0 {
            let mut pair_sum = 0.0f64;
            let pair_wt_per = delta_weight / (pair_count as f64);
            for (r, &active) in is_pair_start.iter().enumerate() {
                if !active {
                    continue;
                }
                let nrm_next = t_norms[r + 1];
                let p0 = &predicted[r * dim..(r + 1) * dim];
                let p1 = &predicted[(r + 1) * dim..(r + 2) * dim];
                let t0 = &target[r * dim..(r + 1) * dim];
                let t1 = &target[(r + 1) * dim..(r + 2) * dim];
                let mut pair_ratio_sq = 0.0f64;
                for i in 0..dim {
                    let de = (p1[i] - t1[i]) - (p0[i] - t0[i]);
                    let ratio = de / nrm_next;
                    pair_ratio_sq += ratio * ratio;
                    if delta_weight > 0.0 {
                        let g_contrib = 2.0 * (pair_wt_per * ratio) / nrm_next;
                        out_grad[r * dim + i] -= g_contrib;
                        out_grad[(r + 1) * dim + i] += g_contrib;
                    }
                }
                pair_sum += pair_ratio_sq;
            }
            change_loss = pair_sum / (pair_count as f64);
        }
        (state_loss, change_loss)
    } else {
        let total_f = total as f64;
        let state_scale = 2.0 / total_f;
        let mut state_sum = 0.0f64;
        for i in 0..total {
            let e = predicted[i] - target[i];
            state_sum += (e * e) / total_f;
            out_grad[i] = state_scale * e;
        }
        let mut change_loss = 0.0f64;
        if pair_count > 0 {
            let pair_elems = (pair_count * dim) as f64;
            let pair_wt_per = delta_weight / pair_elems;
            for (r, &active) in is_pair_start.iter().enumerate() {
                if !active {
                    continue;
                }
                for i in 0..dim {
                    let e0 = predicted[r * dim + i] - target[r * dim + i];
                    let e1 = predicted[(r + 1) * dim + i] - target[(r + 1) * dim + i];
                    let de = e1 - e0;
                    change_loss += (de * de) / pair_elems;
                    if delta_weight > 0.0 {
                        let g_contrib = 2.0 * (pair_wt_per * de);
                        out_grad[r * dim + i] -= g_contrib;
                        out_grad[(r + 1) * dim + i] += g_contrib;
                    }
                }
            }
        }
        (state_sum, change_loss)
    };

    let weighted_change = if delta_weight == 0.0 {
        0.0
    } else {
        delta_weight * change_loss
    };
    let loss = state_loss + weighted_change;
    if !loss.is_finite()
        || !state_loss.is_finite()
        || !change_loss.is_finite()
        || out_grad.iter().any(|v| !v.is_finite())
    {
        return Err("loss or gradient overflowed float64".into());
    }

    Ok(TemporalLossOutput {
        loss,
        state_loss,
        change_loss,
        pair_count,
    })
}

// ============================================================================
// C-ABI Exports (`jcube_distill_*`) — Additive on ABI v1, zero heap leaks
// ============================================================================

fn validate_slice_len(len: usize, elem_size: usize) -> Result<(), String> {
    let bytes = len
        .checked_mul(elem_size)
        .ok_or("slice byte size overflow")?;
    if bytes > isize::MAX as usize {
        return Err("slice byte size exceeds isize::MAX".into());
    }
    Ok(())
}

unsafe fn slice_from_ptr<'a, T>(ptr: *const T, len: usize, name: &str) -> Result<&'a [T], String> {
    validate_slice_len(len, std::mem::size_of::<T>())?;
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(format!("null pointer for {name}"));
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

unsafe fn slice_from_mut_ptr<'a, T>(
    ptr: *mut T,
    len: usize,
    name: &str,
) -> Result<&'a mut [T], String> {
    validate_slice_len(len, std::mem::size_of::<T>())?;
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(format!("null mutable pointer for {name}"));
    }
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

/// Bake fused `(U*d, D)` encode and `(D, U*d)` decode matrices into caller-owned `f64` buffers.
///
/// Returns `0` on success, `-1` on validation or numerical error.
///
/// # Safety
/// - `a_ptr` and `c_ptr` must be valid readable arrays of `units * dim` `f64` values.
/// - `angles_ptr` must be valid for `block_dim * (block_dim - 1) / 2` `f64` values.
/// - `outer_left_signs_ptr` must be null (canonical table) or valid for `block_dim * block_dim` `f64` values.
/// - `out_a_mat_ptr` and `out_c_mat_ptr` must be disjoint, writable buffers of `units * block_dim * dim` `f64` values.
#[no_mangle]
pub unsafe extern "C" fn jcube_distill_bake_fused_f64(
    dim: usize,
    units: usize,
    block_dim: usize,
    a_ptr: *const f64,
    c_ptr: *const f64,
    angles_ptr: *const f64,
    outer_left_signs_ptr: *const f64,
    out_a_mat_ptr: *mut f64,
    out_c_mat_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if dim == 0
            || units == 0
            || block_dim < 4
            || !block_dim.is_power_of_two()
            || !dim.is_multiple_of(block_dim)
        {
            return Err("invalid dimensions".into());
        }
        let param_len = units.checked_mul(dim).ok_or("param size overflow")?;
        let fused_len = units
            .checked_mul(block_dim)
            .and_then(|v| v.checked_mul(dim))
            .ok_or("fused size overflow")?;
        let ang_len = block_dim * (block_dim - 1) / 2;
        let a = unsafe { slice_from_ptr(a_ptr, param_len, "a")? };
        let c = unsafe { slice_from_ptr(c_ptr, param_len, "c")? };
        let angles = unsafe { slice_from_ptr(angles_ptr, ang_len, "angles")? };
        let outer = if outer_left_signs_ptr.is_null() {
            CayleyDicksonTable::canonical(block_dim)?
        } else {
            let ls = unsafe {
                slice_from_ptr(
                    outer_left_signs_ptr,
                    block_dim * block_dim,
                    "outer_left_signs",
                )?
            };
            CayleyDicksonTable::from_left_signs(block_dim, ls.to_vec())?
        };
        let out_a = unsafe { slice_from_mut_ptr(out_a_mat_ptr, fused_len, "out_a_mat")? };
        let out_c = unsafe { slice_from_mut_ptr(out_c_mat_ptr, fused_len, "out_c_mat")? };
        bake_fused_matrices(dim, units, block_dim, a, c, angles, &outer, out_a, out_c)
    }));
    match res {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

/// Zero-copy pure-Rust forward inference using caller-owned pre-baked `a_mat`/`c_mat` buffers.
///
/// Returns `0` on success, `-1` on validation or numerical error.
///
/// # Safety
/// - All non-null input pointers must point to valid, aligned, immutable `f64` arrays of the
///   documented lengths for the duration of this synchronous call.
/// - `out_pred_ptr` must be disjoint from all inputs and writable for `n_rows * dim` `f64` values.
#[no_mangle]
pub unsafe extern "C" fn jcube_distill_forward_fused_f64(
    topology_code: u32,
    dim: usize,
    units: usize,
    block_dim: usize,
    flags: u32,
    rms_eps: f64,
    a_mat_ptr: *const f64,
    c_mat_ptr: *const f64,
    gains_ptr: *const f64,
    gamma_ptr: *const f64,
    inner_left_signs_ptr: *const f64,
    half_left_signs_ptr: *const f64,
    h10_ptr: *const f64,
    h20_ptr: *const f64,
    h30_ptr: *const f64,
    n_rows: usize,
    out_pred_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let topology = DistillTopology::from_u32(topology_code)?;
        let gamma = unsafe { slice_from_ptr(gamma_ptr, dim, "gamma")? };
        let (a_mat, c_mat, gains) = if topology == DistillTopology::Rank6 {
            let need = units.checked_mul(dim).ok_or("size overflow")?;
            (
                unsafe { slice_from_ptr(a_mat_ptr, need, "a_mat")? },
                unsafe { slice_from_ptr(c_mat_ptr, need, "c_mat")? },
                &[][..],
            )
        } else {
            let ud = units.checked_mul(block_dim).ok_or("ud overflow")?;
            let fused = ud.checked_mul(dim).ok_or("fused overflow")?;
            (
                unsafe { slice_from_ptr(a_mat_ptr, fused, "a_mat")? },
                unsafe { slice_from_ptr(c_mat_ptr, fused, "c_mat")? },
                unsafe { slice_from_ptr(gains_ptr, ud, "gains")? },
            )
        };
        let inner_ls = if topology == DistillTopology::Ordered {
            let need = block_dim.checked_mul(block_dim).ok_or("sign overflow")?;
            unsafe { slice_from_ptr(inner_left_signs_ptr, need, "inner_left_signs")? }
        } else {
            &[]
        };
        let half_ls = if topology == DistillTopology::Split {
            let half = block_dim / 2;
            let need = half.checked_mul(half).ok_or("half sign overflow")?;
            unsafe { slice_from_ptr(half_left_signs_ptr, need, "half_left_signs")? }
        } else {
            &[]
        };
        let total = n_rows.checked_mul(dim).ok_or("total overflow")?;
        let h10 = unsafe { slice_from_ptr(h10_ptr, total, "h10")? };
        let h20 = unsafe { slice_from_ptr(h20_ptr, total, "h20")? };
        let h30 = unsafe { slice_from_ptr(h30_ptr, total, "h30")? };
        let out = unsafe { slice_from_mut_ptr(out_pred_ptr, total, "out_pred")? };

        let cfg = FusedForwardRef {
            topology,
            dim,
            units,
            block_dim,
            calibrated_split: (flags & FLAG_CALIBRATED_SPLIT) != 0,
            symmetric_gates: (flags & FLAG_SYMMETRIC_GATES) != 0,
            dynamic_energy_norm: (flags & FLAG_DYNAMIC_ENERGY_NORM) != 0,
            params_validated: (flags & FLAG_PARAMS_VALIDATED) != 0,
            rms_eps,
            a_mat,
            c_mat,
            gains,
            gamma,
            inner_left_signs: inner_ls,
            half_left_signs: half_ls,
        };
        forward_fused_into(&cfg, h10, h20, h30, n_rows, out)
    }));
    match res {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

/// Keyed Arrow IPC forward inference returning an owned [`IpcBuffer`] (`node_id` + `embedding`).
///
/// Must be freed via [`crate::jcube_ipc_free_buffer`].
///
/// # Safety
/// - `ipc_ptr` must point to `ipc_len` valid Arrow IPC bytes.
/// - Parameter pointers must satisfy the same validity/length preconditions as [`jcube_distill_forward_fused_f64`].
#[no_mangle]
pub unsafe extern "C" fn jcube_distill_arrow_forward_ipc(
    ipc_ptr: *const u8,
    ipc_len: usize,
    topology_code: u32,
    dim: usize,
    units: usize,
    block_dim: usize,
    flags: u32,
    rms_eps: f64,
    a_mat_ptr: *const f64,
    c_mat_ptr: *const f64,
    gains_ptr: *const f64,
    gamma_ptr: *const f64,
    inner_left_signs_ptr: *const f64,
    half_left_signs_ptr: *const f64,
) -> IpcBuffer {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        let ipc_bytes = unsafe { slice_from_ptr(ipc_ptr, ipc_len, "ipc")? };
        let topology = DistillTopology::from_u32(topology_code)?;
        let gamma = unsafe { slice_from_ptr(gamma_ptr, dim, "gamma")? };
        let (a_mat, c_mat, gains) = if topology == DistillTopology::Rank6 {
            let need = units.checked_mul(dim).ok_or("size overflow")?;
            (
                unsafe { slice_from_ptr(a_mat_ptr, need, "a_mat")? },
                unsafe { slice_from_ptr(c_mat_ptr, need, "c_mat")? },
                &[][..],
            )
        } else {
            let ud = units.checked_mul(block_dim).ok_or("ud overflow")?;
            let fused = ud.checked_mul(dim).ok_or("fused overflow")?;
            (
                unsafe { slice_from_ptr(a_mat_ptr, fused, "a_mat")? },
                unsafe { slice_from_ptr(c_mat_ptr, fused, "c_mat")? },
                unsafe { slice_from_ptr(gains_ptr, ud, "gains")? },
            )
        };
        let inner_ls = if topology == DistillTopology::Ordered {
            let need = block_dim.checked_mul(block_dim).ok_or("sign overflow")?;
            unsafe { slice_from_ptr(inner_left_signs_ptr, need, "inner_left_signs")? }
        } else {
            &[]
        };
        let half_ls = if topology == DistillTopology::Split {
            let half = block_dim / 2;
            let need = half.checked_mul(half).ok_or("half sign overflow")?;
            unsafe { slice_from_ptr(half_left_signs_ptr, need, "half_left_signs")? }
        } else {
            &[]
        };
        let cfg = FusedForwardRef {
            topology,
            dim,
            units,
            block_dim,
            calibrated_split: (flags & FLAG_CALIBRATED_SPLIT) != 0,
            symmetric_gates: (flags & FLAG_SYMMETRIC_GATES) != 0,
            dynamic_energy_norm: (flags & FLAG_DYNAMIC_ENERGY_NORM) != 0,
            params_validated: (flags & FLAG_PARAMS_VALIDATED) != 0,
            rms_eps,
            a_mat,
            c_mat,
            gains,
            gamma,
            inner_left_signs: inner_ls,
            half_left_signs: half_ls,
        };
        forward_arrow_ipc_with_ref(&cfg, ipc_bytes)
    }));
    match res {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_distill_arrow_forward_ipc"),
    }
}

/// Zero-copy Theorem 6 pure-latent $O(D)$ trust-region scaling into caller-owned buffers.
///
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `parent_ptr` and `adapted_ptr` must be valid readable arrays of `n_rows * dim` `f64` values.
/// - `out_bounded_ptr` (`n_rows * dim`) and `out_scales_ptr` (`n_rows`) must be disjoint writable buffers.
#[no_mangle]
pub unsafe extern "C" fn jcube_distill_trust_region_latent_f64(
    parent_ptr: *const f64,
    adapted_ptr: *const f64,
    n_rows: usize,
    dim: usize,
    row_contrast_bound: f64,
    max_logit_range: f64,
    eps: f64,
    out_bounded_ptr: *mut f64,
    out_scales_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let total = n_rows.checked_mul(dim).ok_or("size overflow")?;
        let parent = unsafe { slice_from_ptr(parent_ptr, total, "parent")? };
        let adapted = unsafe { slice_from_ptr(adapted_ptr, total, "adapted")? };
        let out_bounded = unsafe { slice_from_mut_ptr(out_bounded_ptr, total, "out_bounded")? };
        let out_scales = unsafe { slice_from_mut_ptr(out_scales_ptr, n_rows, "out_scales")? };
        apply_latent_trust_region(
            parent,
            adapted,
            n_rows,
            dim,
            row_contrast_bound,
            max_logit_range,
            eps,
            out_bounded,
            out_scales,
        )
    }));
    match res {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

/// Zero-copy streaming Theorem 6 exact-head $O(VD)$ trust-region scaling into caller-owned buffers.
///
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `parent_ptr` and `adapted_ptr` must be valid readable arrays of `n_rows * dim` `f64` values.
/// - `head_ptr` must be a valid readable array of `vocab * dim` `f64` values.
/// - `out_bounded_ptr` (`n_rows * dim`) and `out_scales_ptr` (`n_rows`) must be disjoint writable buffers.
#[no_mangle]
pub unsafe extern "C" fn jcube_distill_trust_region_head_f64(
    parent_ptr: *const f64,
    adapted_ptr: *const f64,
    head_ptr: *const f64,
    n_rows: usize,
    vocab: usize,
    dim: usize,
    max_logit_range: f64,
    eps: f64,
    out_bounded_ptr: *mut f64,
    out_scales_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let total = n_rows.checked_mul(dim).ok_or("size overflow")?;
        let head_len = vocab.checked_mul(dim).ok_or("head size overflow")?;
        let parent = unsafe { slice_from_ptr(parent_ptr, total, "parent")? };
        let adapted = unsafe { slice_from_ptr(adapted_ptr, total, "adapted")? };
        let head = unsafe { slice_from_ptr(head_ptr, head_len, "student_head")? };
        let out_bounded = unsafe { slice_from_mut_ptr(out_bounded_ptr, total, "out_bounded")? };
        let out_scales = unsafe { slice_from_mut_ptr(out_scales_ptr, n_rows, "out_scales")? };
        apply_head_trust_region(
            parent,
            adapted,
            head,
            n_rows,
            vocab,
            dim,
            max_logit_range,
            eps,
            out_bounded,
            out_scales,
        )
    }));
    match res {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

/// Zero-copy Eq. (4) temporal-difference loss + gradient into caller-owned buffers.
///
/// Writes `[loss, state_loss, change_loss, pair_count as f64]` to `out_metrics_ptr[0..4]`
/// and prediction gradients to `out_grad_ptr[0..n_rows*dim]`. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `pred_ptr` and `target_ptr` must be valid readable arrays of `n_rows * dim` `f64` values.
/// - `offsets_ptr` must be a valid readable array of `offsets_len` `usize` values.
/// - `out_grad_ptr` (`n_rows * dim`) and `out_metrics_ptr` (`4`) must be disjoint writable buffers.
#[no_mangle]
pub unsafe extern "C" fn jcube_distill_temporal_loss_f64(
    pred_ptr: *const f64,
    target_ptr: *const f64,
    n_rows: usize,
    dim: usize,
    offsets_ptr: *const usize,
    offsets_len: usize,
    delta_weight: f64,
    normalize_by_target: u32,
    eps: f64,
    out_grad_ptr: *mut f64,
    out_metrics_ptr: *mut f64,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let total = n_rows.checked_mul(dim).ok_or("size overflow")?;
        let pred = unsafe { slice_from_ptr(pred_ptr, total, "predicted")? };
        let target = unsafe { slice_from_ptr(target_ptr, total, "target")? };
        let offsets = unsafe { slice_from_ptr(offsets_ptr, offsets_len, "sequence_offsets")? };
        let out_grad = unsafe { slice_from_mut_ptr(out_grad_ptr, total, "out_grad")? };
        let out_metrics = unsafe { slice_from_mut_ptr(out_metrics_ptr, 4, "out_metrics")? };
        let out = temporal_difference_loss_into(
            pred,
            target,
            n_rows,
            dim,
            offsets,
            delta_weight,
            normalize_by_target != 0,
            eps,
            out_grad,
        )?;
        out_metrics[0] = out.loss;
        out_metrics[1] = out.state_loss;
        out_metrics[2] = out.change_loss;
        out_metrics[3] = out.pair_count as f64;
        Ok(())
    }));
    match res {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

// Keep constant used to document stack-friendly design bounds
const _: usize = STACK_BLOCK_CAP;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cayley_dickson_octonion_norm_and_sedenion_identities() {
        let oct = CayleyDicksonTable::canonical(8).unwrap();
        let a = [0.4, -0.7, 1.2, 0.3, -0.9, 0.5, 0.8, -0.2];
        let b = [-0.6, 0.9, 0.1, -1.1, 0.4, -0.3, 0.7, 0.5];
        let mut prod = [0.0; 8];
        oct.multiply(&a, &b, &mut prod).unwrap();
        let norm_ab = dot_slice(&prod, &prod).sqrt();
        let norm_a_norm_b = dot_slice(&a, &a).sqrt() * dot_slice(&b, &b).sqrt();
        assert!((norm_ab - norm_a_norm_b).abs() < 1e-12);

        // Sedenion e_0 is identity and e_i^2 = -e_0 for i > 0
        let sed = CayleyDicksonTable::canonical(16).unwrap();
        for i in 0..16 {
            assert_eq!(sed.signs()[i], 1.0);
            assert_eq!(sed.signs()[i * 16], 1.0);
            if i > 0 {
                assert_eq!(sed.signs()[i * 16 + i], -1.0);
            }
        }
    }

    #[test]
    fn cayley_orthogonal_frame_is_exact_orthogonal() {
        let d = 16;
        let n_ang = d * (d - 1) / 2;
        let angles: Vec<f64> = (0..n_ang)
            .map(|i| ((i as f64) * 0.37).sin() * 0.25)
            .collect();
        let q = cayley_orthogonal_frame(&angles, d).unwrap();
        for i in 0..d {
            for j in 0..d {
                let mut qtq = 0.0;
                for k in 0..d {
                    qtq += q[k * d + i] * q[k * d + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((qtq - expected).abs() < 1e-13, "Q^T Q[{i},{j}]={qtq}");
            }
        }
    }

    #[test]
    fn split_plan_forward_and_arrow_ipc_respect_invariants() {
        let dim = 32;
        let units = 2;
        let block_dim = 16;
        let a: Vec<f64> = (0..units * dim)
            .map(|i| ((i as f64) * 0.19).sin())
            .collect();
        let c: Vec<f64> = (0..units * dim)
            .map(|i| ((i as f64) * 0.23).cos() * 0.01)
            .collect();
        let mut gains = vec![0.25; units * block_dim];
        for u in 0..units {
            gains[u * block_dim] = 1.0;
        }
        let angles = vec![0.05; block_dim * (block_dim - 1) / 2];
        let gamma = vec![1.0; dim];

        let plan = DistillAdapterPlan::from_parameters(
            DistillTopology::Split,
            dim,
            units,
            block_dim,
            true,
            true,
            true,
            1e-5,
            &a,
            &c,
            &gains,
            &angles,
            &gamma,
            None,
            None,
        )
        .unwrap();

        let n_rows = 70; // exercises Rayon parallel path (>= 64)
        let h10: Vec<f64> = (0..n_rows * dim)
            .map(|i| ((i as f64) * 0.11).sin())
            .collect();
        let h20: Vec<f64> = (0..n_rows * dim)
            .map(|i| ((i as f64) * 0.13).cos())
            .collect();
        let h30: Vec<f64> = (0..n_rows * dim)
            .map(|i| ((i as f64) * 0.17).sin() + 0.3)
            .collect();
        let pred = plan.forward_batch(&h10, &h20, &h30, n_rows).unwrap();
        assert_eq!(pred.len(), n_rows * dim);
        assert!(pred.iter().all(|v| v.is_finite()));

        // Verify keyed Arrow IPC rejects duplicate node_id (INV-005 / INV-013)
        let item_field = Arc::new(Field::new("item", DataType::Float32, false));
        let make_col = |src: &[f64]| -> ArrayRef {
            let vals: Vec<f32> = src.iter().take(2 * dim).map(|&v| v as f32).collect();
            Arc::new(
                FixedSizeListArray::try_new(
                    item_field.clone(),
                    dim as i32,
                    Arc::new(Float32Array::from(vals)),
                    None,
                )
                .unwrap(),
            )
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("node_id", DataType::Utf8, false),
            Field::new(
                "h10",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
            Field::new(
                "h20",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
            Field::new(
                "h30",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let dup_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["dup", "dup"])),
                make_col(&h10),
                make_col(&h20),
                make_col(&h30),
            ],
        )
        .unwrap();
        let mut dup_ipc = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut dup_ipc, &schema).unwrap();
            w.write(&dup_batch).unwrap();
            w.finish().unwrap();
        }
        assert!(plan.forward_arrow_ipc(&dup_ipc).is_err());

        // Valid unique IDs succeed and round-trip cleanly
        let ok_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["row-0", "row-1"])),
                make_col(&h10),
                make_col(&h20),
                make_col(&h30),
            ],
        )
        .unwrap();
        let mut ok_ipc = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut ok_ipc, &schema).unwrap();
            w.write(&ok_batch).unwrap();
            w.finish().unwrap();
        }
        let out_ipc = plan.forward_arrow_ipc(&ok_ipc).unwrap();
        let (_, out_batches) = read_ipc_batches(&out_ipc).unwrap();
        assert_eq!(out_batches.len(), 1);
        assert_eq!(out_batches[0].num_rows(), 2);
    }

    #[test]
    fn trust_region_and_overflow_safe_temporal_loss() {
        let parent = [0.0, 0.0, 1.0, -1.0];
        let adapted = [2.0, 0.0, 1.0, 3.0];
        let mut bounded = [0.0; 4];
        let mut scales = [0.0; 2];
        apply_latent_trust_region(
            &parent,
            &adapted,
            2,
            2,
            2.0,
            0.5,
            1e-12,
            &mut bounded,
            &mut scales,
        )
        .unwrap();
        assert!((scales[0] - 0.125).abs() < 1e-12);
        assert!((scales[1] - 0.0625).abs() < 1e-12);

        // Exact streaming head trust region
        let head = [1.0, 0.0, -1.0, 0.0, 0.5, 0.5]; // vocab=3, dim=2
        apply_head_trust_region(
            &parent,
            &adapted,
            &head,
            2,
            3,
            2,
            0.5,
            1e-12,
            &mut bounded,
            &mut scales,
        )
        .unwrap();
        // Row 0 delta=(2,0) -> logits=(2,-2,1), range=4 -> alpha=0.5/4=0.125
        assert!((scales[0] - 0.125).abs() < 1e-12);

        // Overflow-safe Eq. 4 temporal loss with ||target|| ~ 1e155
        let pred = [2e155, 0.0];
        let targ = [1e155, 1e155];
        let mut grad = [0.0; 2];
        let out =
            temporal_difference_loss_into(&pred, &targ, 2, 1, &[0, 2], 1.0, true, 1e-12, &mut grad)
                .unwrap();
        assert!((out.state_loss - 1.0).abs() < 1e-12);
        assert!((out.change_loss - 4.0).abs() < 1e-12);
        assert!((out.loss - 5.0).abs() < 1e-12);
        assert!(grad.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ffi_rejects_null_and_invalid_inputs_without_ub() {
        let mut out = [0.0; 4];
        let mut scales = [0.0; 2];
        let rc = unsafe {
            jcube_distill_trust_region_latent_f64(
                std::ptr::null(),
                out.as_ptr(),
                2,
                2,
                1.0,
                0.5,
                1e-12,
                out.as_mut_ptr(),
                scales.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -1);

        let buf = unsafe {
            jcube_distill_arrow_forward_ipc(
                std::ptr::null(),
                16,
                99,
                32,
                2,
                16,
                0,
                1e-5,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        assert_ne!(buf.status, 0);
        crate::jcube_ipc_free_buffer(buf);
    }
}
