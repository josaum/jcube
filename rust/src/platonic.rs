//! Pure-Rust, zero-PyTorch Platonic Representation Hypothesis (PRH) Arrow IPC kernels.
//!
//! Implements the three CPU-transferable primitives proven in `HYP-015`
//! (`arXiv:2610.39302v1`, Balestriero & LeCun):
//!
//! 1. [`platonic_spectral_fit_ipc`] (`jcube_platonic_spectral_fit_ipc`):
//!    Exact closed-form $O(D^2)$ all-pairs Multi-View Spectral JEPA using the algebraic identity
//!    $\sum_{a \neq b} V_a^T V_b = (\sum_a V_a)^T(\sum_a V_a) - \sum_a V_a^T V_a$,
//!    avoiding $O(N m^2 D)$ pair materialization.
//!
//! 2. [`platonic_static_encode_ipc`] (`jcube_platonic_static_encode_ipc`):
//!    Zero-`torch` distilled Platonic runtime codec over Arrow CSR token lists (`List<Int32>`):
//!    sparse TF-IDF + optional Hellinger `sqrt` + optional hashed bigrams + row-L2 weighted
//!    lookup into a distilled static weight table `W_tok`, plus an optional 1-layer nonlinear
//!    `tanh`-GELU residual (`z_lin -> [z_lin, gelu(z_lin W1 + b1)] W2`), parallelized with `rayon`.
//!
//! 3. [`platonic_epps_pulley_sigreg_ipc`] (`jcube_platonic_epps_pulley_sigreg_ipc`):
//!    Exact unwhitened sliced Epps-Pulley Gaussianity statistic using a single `cos`/`sin` per
//!    element + exact angle-addition recurrence ($c_{k+1} = c_k c_1 - s_k s_1$) across uniform
//!    knots $t_k = k \Delta t$, with zero `(N, M, K)` allocation.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::slice;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
    ListArray, RecordBatch,
};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::IpcBuffer;

/// Upper bound on total dense batch elements accepted across FFI boundaries (`INV-014`).
const MAX_ELEMENTS: usize = 32_000_000;
/// Upper bound for read-only distilled static lookup tables (e.g., 96k unigram+bigram x 384D).
const MAX_TABLE_ELEMENTS: usize = 64_000_000;
/// Maximum feature dimension for the symmetric Jacobi eigensolver (`D x D`).
const MAX_SPECTRAL_DIM: usize = 2048;
/// Maximum quadrature knots for sliced Epps-Pulley SIGReg (bounds per-thread buffers).
const MAX_SIGREG_KNOTS: usize = 65_536;

fn read_ipc_batches_with_schema(bytes: &[u8]) -> Result<(Arc<Schema>, Vec<RecordBatch>), String> {
    if bytes.is_empty() {
        return Err("Empty Arrow IPC buffer".to_string());
    }
    let cursor = Cursor::new(bytes);
    let reader =
        StreamReader::try_new(cursor, None).map_err(|e| format!("Arrow IPC read error: {e}"))?;
    let schema = reader.schema();
    let mut batches = Vec::new();
    for item in reader {
        let batch = item.map_err(|e| format!("Arrow IPC batch error: {e}"))?;
        if batch.num_rows() > 0 {
            batches.push(batch);
        }
    }
    Ok((schema, batches))
}

fn read_ipc_batches(bytes: &[u8]) -> Result<Vec<RecordBatch>, String> {
    Ok(read_ipc_batches_with_schema(bytes)?.1)
}

/// Parse optional comma-separated `jcube.ignore_token_ids` Arrow schema metadata.
///
/// When absent or empty, no positive token IDs are stripped beyond `t <= 0` and `t >= vocab_size`.
fn parse_ignore_token_ids(schema: &Schema) -> Result<HashSet<i32>, String> {
    let mut out = HashSet::new();
    let Some(raw) = schema.metadata().get("jcube.ignore_token_ids") else {
        return Ok(out);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(out);
    }
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        let id = tok
            .parse::<i32>()
            .map_err(|_| format!("Invalid integer '{tok}' in jcube.ignore_token_ids metadata"))?;
        out.insert(id);
    }
    Ok(out)
}

fn write_ipc_batch(batch: &RecordBatch) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut writer = StreamWriter::try_new(&mut buf, &batch.schema())
        .map_err(|e| format!("Arrow IPC writer init error: {e}"))?;
    writer
        .write(batch)
        .map_err(|e| format!("Arrow IPC write error: {e}"))?;
    writer
        .finish()
        .map_err(|e| format!("Arrow IPC finish error: {e}"))?;
    Ok(buf)
}

/// Extract a contiguous row-major `Vec<f64>` of shape `(n_rows, dim)` from a `FixedSizeList`
/// column of `Float32` or `Float64`, rejecting nulls and non-finite entries (`INV-014`).
fn extract_fsl_f64(
    batches: &[RecordBatch],
    col_name: &str,
) -> Result<(Vec<f64>, usize, usize), String> {
    let mut out: Vec<f64> = Vec::new();
    let mut dim: Option<usize> = None;
    let mut total_rows: usize = 0;

    for batch in batches {
        let col = batch
            .column_by_name(col_name)
            .ok_or_else(|| format!("Missing column '{col_name}'"))?;
        if col.null_count() > 0 {
            return Err(format!("Column '{col_name}' contains nulls"));
        }
        let fsl = col
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .ok_or_else(|| format!("Column '{col_name}' must be FixedSizeList"))?;
        let d = usize::try_from(fsl.value_length())
            .map_err(|_| format!("Invalid FixedSizeList width in '{col_name}'"))?;
        if d == 0 {
            return Err(format!("Column '{col_name}' has zero width"));
        }
        if let Some(prev) = dim {
            if prev != d {
                return Err(format!("Inconsistent width in '{col_name}': {prev} vs {d}"));
            }
        } else {
            dim = Some(d);
        }
        let n = fsl.len();
        total_rows = total_rows.saturating_add(n);
        if total_rows.saturating_mul(d) > MAX_ELEMENTS {
            return Err(format!(
                "Element cap exceeded in '{col_name}' ({} > {MAX_ELEMENTS})",
                total_rows.saturating_mul(d)
            ));
        }
        let vals = fsl.values();
        let start = fsl.value_offset_at(0);
        let len = n * d;
        if let Some(arr) = vals.as_any().downcast_ref::<Float64Array>() {
            if arr.null_count() > 0 {
                return Err(format!("Column '{col_name}' values contain nulls"));
            }
            let sl = &arr.values()[start..start + len];
            for &v in sl {
                if !v.is_finite() {
                    return Err(format!("Non-finite value in '{col_name}'"));
                }
            }
            out.extend_from_slice(sl);
        } else if let Some(arr) = vals.as_any().downcast_ref::<Float32Array>() {
            if arr.null_count() > 0 {
                return Err(format!("Column '{col_name}' values contain nulls"));
            }
            let sl = &arr.values()[start..start + len];
            out.reserve(len);
            for &v in sl {
                if !v.is_finite() {
                    return Err(format!("Non-finite value in '{col_name}'"));
                }
                out.push(f64::from(v));
            }
        } else {
            return Err(format!(
                "Column '{col_name}' inner type must be Float32 or Float64"
            ));
        }
    }

    let d = dim.ok_or_else(|| format!("No rows found for column '{col_name}'"))?;
    Ok((out, total_rows, d))
}

fn extract_fsl_f32(
    batches: &[RecordBatch],
    col_name: &str,
) -> Result<(Vec<f32>, usize, usize), String> {
    let mut out: Vec<f32> = Vec::new();
    let mut dim: Option<usize> = None;
    let mut total_rows: usize = 0;

    for batch in batches {
        let col = batch
            .column_by_name(col_name)
            .ok_or_else(|| format!("Missing column '{col_name}'"))?;
        if col.null_count() > 0 {
            return Err(format!("Column '{col_name}' contains nulls"));
        }
        let fsl = col
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .ok_or_else(|| format!("Column '{col_name}' must be FixedSizeList"))?;
        let d = usize::try_from(fsl.value_length())
            .map_err(|_| format!("Invalid FixedSizeList width in '{col_name}'"))?;
        if d == 0 {
            return Err(format!("Column '{col_name}' has zero width"));
        }
        if let Some(prev) = dim {
            if prev != d {
                return Err(format!("Inconsistent width in '{col_name}': {prev} vs {d}"));
            }
        } else {
            dim = Some(d);
        }
        let n = fsl.len();
        total_rows = total_rows.saturating_add(n);
        if total_rows.saturating_mul(d) > MAX_TABLE_ELEMENTS {
            return Err(format!(
                "Element cap exceeded in '{col_name}' ({} > {MAX_TABLE_ELEMENTS})",
                total_rows.saturating_mul(d)
            ));
        }
        let vals = fsl.values();
        let start = fsl.value_offset_at(0);
        let len = n * d;
        if let Some(arr) = vals.as_any().downcast_ref::<Float32Array>() {
            if arr.null_count() > 0 {
                return Err(format!("Column '{col_name}' values contain nulls"));
            }
            let sl = &arr.values()[start..start + len];
            for &v in sl {
                if !v.is_finite() {
                    return Err(format!("Non-finite value in '{col_name}'"));
                }
            }
            out.extend_from_slice(sl);
        } else if let Some(arr) = vals.as_any().downcast_ref::<Float64Array>() {
            if arr.null_count() > 0 {
                return Err(format!("Column '{col_name}' values contain nulls"));
            }
            let sl = &arr.values()[start..start + len];
            out.reserve(len);
            for &v in sl {
                let vf = v as f32;
                if !v.is_finite() || !vf.is_finite() {
                    return Err(format!("Non-finite or f32-overflow value in '{col_name}'"));
                }
                out.push(vf);
            }
        } else {
            return Err(format!(
                "Column '{col_name}' inner type must be Float32 or Float64"
            ));
        }
    }

    let d = dim.ok_or_else(|| format!("No rows found for column '{col_name}'"))?;
    Ok((out, total_rows, d))
}

fn extract_i64_col(batches: &[RecordBatch], col_name: &str) -> Result<Vec<i64>, String> {
    let mut out = Vec::new();
    for batch in batches {
        let col = batch
            .column_by_name(col_name)
            .ok_or_else(|| format!("Missing column '{col_name}'"))?;
        if col.null_count() > 0 {
            return Err(format!("Column '{col_name}' contains nulls"));
        }
        if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
            out.extend_from_slice(a.values());
        } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
            out.extend(a.values().iter().map(|&x| i64::from(x)));
        } else {
            return Err(format!("Column '{col_name}' must be Int32 or Int64"));
        }
    }
    Ok(out)
}

fn extract_optional_f32_col(
    batches: &[RecordBatch],
    col_name: &str,
) -> Result<Option<Vec<f32>>, String> {
    if batches.is_empty() || batches[0].column_by_name(col_name).is_none() {
        return Ok(None);
    }
    let mut out = Vec::new();
    for batch in batches {
        let col = batch
            .column_by_name(col_name)
            .ok_or_else(|| format!("Missing column '{col_name}' in subsequent batch"))?;
        if col.null_count() > 0 {
            return Err(format!("Column '{col_name}' contains nulls"));
        }
        if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            for &v in a.values() {
                if !v.is_finite() {
                    return Err(format!("Non-finite value in '{col_name}'"));
                }
            }
            out.extend_from_slice(a.values());
        } else if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            for &v in a.values() {
                let vf = v as f32;
                if !v.is_finite() || !vf.is_finite() {
                    return Err(format!("Non-finite or f32-overflow value in '{col_name}'"));
                }
                out.push(vf);
            }
        } else {
            return Err(format!("Column '{col_name}' must be Float32 or Float64"));
        }
    }
    Ok(Some(out))
}

/// Deterministic cyclic Jacobi symmetric eigensolver (`A = V diag(evals) V^T`, sorted descending).
///
/// Returns `(eigenvalues_desc, eigenvectors_row_major_d_by_d)` where column `j` of `V` is the
/// eigenvector for `eigenvalues_desc[j]` (i.e. `V[r * d + j]`).
fn jacobi_symmetric_eigen(a_sym: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_sym.to_vec();
    let mut v = vec![0.0_f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    if d <= 1 {
        let ev = if d == 1 { vec![a[0]] } else { vec![] };
        return (ev, v);
    }

    let max_sweeps = 60;
    let eps = 1e-13_f64;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= eps {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;

                for r in 0..d {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * d + p];
                    let arq = a[r * d + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * d + p] = nrp;
                    a[p * d + r] = nrp;
                    a[r * d + q] = nrq;
                    a[q * d + r] = nrq;
                }
                for r in 0..d {
                    let vrp = v[r * d + p];
                    let vrq = v[r * d + q];
                    v[r * d + p] = c * vrp - s * vrq;
                    v[r * d + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= eps {
            break;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..d).map(|i| (a[i * d + i], i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));

    let evals: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let mut evecs = vec![0.0_f64; d * d];
    for (new_col, &(_, old_col)) in pairs.iter().enumerate() {
        for r in 0..d {
            evecs[r * d + new_col] = v[r * d + old_col];
        }
    }
    (evals, evecs)
}

fn matmul_sq(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; d * d];
    out.par_chunks_mut(d).enumerate().for_each(|(i, row)| {
        let a_row = &a[i * d..(i + 1) * d];
        for (k, &aik) in a_row.iter().enumerate() {
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[k * d..(k + 1) * d];
            for j in 0..d {
                row[j] += aik * b_row[j];
            }
        }
    });
    out
}

// ============================================================================
// 1. Zero-GPU Pure-Rust O(D^2) Multi-View Spectral JEPA
// ============================================================================

/// Result of fitting exact $O(D^2)$ multi-view Spectral JEPA in pure Rust.
#[derive(Debug, Clone)]
pub struct SpectralFitResult {
    pub dim: usize,
    pub latent_dim: usize,
    pub mean: Vec<f64>,
    pub projection: Vec<f64>, // row-major (dim, latent_dim)
    pub eigenvalues: Vec<f64>,
    pub eigengap: f64,
}

/// Exact $O(D^2)$ multi-view Spectral JEPA over arbitrary view observations grouped by `state_ids`.
///
/// Uses $\sum_{a \neq b} \tilde{v}_a \tilde{v}_b^T = (\sum_a \tilde{v}_a)(\sum_a \tilde{v}_a)^T - \sum_a \tilde{v}_a \tilde{v}_a^T$
/// so memory stays strictly $O(D^2)$ regardless of the number of observations or views per state.
pub fn fit_multiview_spectral_o_d2(
    features: &[f64],
    state_ids: &[i64],
    dim: usize,
    latent_dim: usize,
    reg: f64,
) -> Result<SpectralFitResult, String> {
    if dim == 0 || dim > MAX_SPECTRAL_DIM {
        return Err(format!("dim must be in 1..={MAX_SPECTRAL_DIM}, got {dim}"));
    }
    if latent_dim == 0 || latent_dim > dim {
        return Err(format!("latent_dim must be in 1..={dim}, got {latent_dim}"));
    }
    if !reg.is_finite() || reg < 0.0 {
        return Err(format!("reg must be finite and >= 0, got {reg}"));
    }
    let n_obs = state_ids.len();
    if n_obs < 4 || features.len() != n_obs * dim {
        return Err("Invalid features / state_ids length".to_string());
    }

    // Group row indices by state_id (keeping only states with >= 2 views)
    let mut groups_map: HashMap<i64, Vec<usize>> = HashMap::new();
    for (idx, &sid) in state_ids.iter().enumerate() {
        groups_map.entry(sid).or_default().push(idx);
    }
    let mut groups: Vec<Vec<usize>> = groups_map.into_values().filter(|g| g.len() >= 2).collect();
    if groups.len() < 2 {
        return Err("Need at least 2 states with >= 2 views each".to_string());
    }
    // Sort groups deterministically by first row index for reproducible floating-point sums
    groups.sort_unstable_by_key(|g| g[0]);

    // Weighted endpoint mean across all unordered pairs (each observation in a state of size m
    // participates in (m - 1) ordered pairs, matching `fit_multi_view_spectral_jepa` exactly!)
    let mut mean = vec![0.0_f64; dim];
    let mut total_pair_endpoints = 0.0_f64;
    for g in &groups {
        let weight = (g.len() - 1) as f64;
        for &row_i in g {
            let row = &features[row_i * dim..(row_i + 1) * dim];
            for j in 0..dim {
                mean[j] += weight * row[j];
            }
            total_pair_endpoints += weight;
        }
    }
    for m_j in &mut mean {
        *m_j /= total_pair_endpoints;
    }

    // Parallel O(D^2) accumulation over states:
    //   S_total = sum_g (m_g - 1) * sum_{a in g} vc_a vc_a^T
    //   S_cross = sum_g [ (sum_{a in g} vc_a)(sum_{a in g} vc_a)^T - sum_{a in g} vc_a vc_a^T ]
    let d2 = dim * dim;
    let (s_total, s_cross) = groups
        .par_iter()
        .fold(
            || {
                (
                    vec![0.0_f64; d2],
                    vec![0.0_f64; d2],
                    vec![0.0_f64; dim],
                    vec![0.0_f64; dim],
                )
            },
            |(mut loc_tot, mut loc_cross, mut sum_v, mut vc), g| {
                sum_v.fill(0.0);
                let w_end = (g.len() - 1) as f64;
                for &row_i in g {
                    let row = &features[row_i * dim..(row_i + 1) * dim];
                    for j in 0..dim {
                        let v = row[j] - mean[j];
                        vc[j] = v;
                        sum_v[j] += v;
                    }
                    // Upper triangle outer product
                    for r in 0..dim {
                        let vr = vc[r];
                        let base = r * dim;
                        for c in r..dim {
                            let prod = vr * vc[c];
                            loc_tot[base + c] += w_end * prod;
                            loc_cross[base + c] -= prod;
                        }
                    }
                }
                for r in 0..dim {
                    let sr = sum_v[r];
                    let base = r * dim;
                    for c in r..dim {
                        loc_cross[base + c] += sr * sum_v[c];
                    }
                }
                (loc_tot, loc_cross, sum_v, vc)
            },
        )
        .map(|(t, c, _, _)| (t, c))
        .reduce(
            || (vec![0.0_f64; d2], vec![0.0_f64; d2]),
            |(mut t1, mut c1), (t2, c2)| {
                for i in 0..d2 {
                    t1[i] += t2[i];
                    c1[i] += c2[i];
                }
                (t1, c1)
            },
        );

    // Symmetrize and normalize by total ordered pairs (= total_pair_endpoints)
    let mut sigma = vec![0.0_f64; d2];
    let mut c_pos = vec![0.0_f64; d2];
    let inv_n = 1.0 / total_pair_endpoints;
    for r in 0..dim {
        for c in r..dim {
            let sv = s_total[r * dim + c] * inv_n;
            let cv = s_cross[r * dim + c] * inv_n;
            sigma[r * dim + c] = sv;
            sigma[c * dim + r] = sv;
            c_pos[r * dim + c] = cv;
            c_pos[c * dim + r] = cv;
        }
    }

    // Whitening transform W = U_s diag(max(ev_s, floor)^{-1/2}) U_s^T
    let (ev_s, u_s) = jacobi_symmetric_eigen(&sigma, dim);
    let max_ev = ev_s[0].max(1e-12);
    let floor = (reg * max_ev).max(1e-8);
    let inv_sqrt: Vec<f64> = ev_s.iter().map(|&e| 1.0 / e.max(floor).sqrt()).collect();

    let mut wh = vec![0.0_f64; d2];
    wh.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
        for k in 0..dim {
            let w_ik = u_s[i * dim + k] * inv_sqrt[k];
            for j in 0..dim {
                row[j] += w_ik * u_s[j * dim + k];
            }
        }
    });

    // K = W C_pos W (symmetric)
    let tmp = matmul_sq(&wh, &c_pos, dim);
    let mut k_mat = matmul_sq(&tmp, &wh, dim);
    for r in 0..dim {
        for c in (r + 1)..dim {
            let avg = 0.5 * (k_mat[r * dim + c] + k_mat[c * dim + r]);
            k_mat[r * dim + c] = avg;
            k_mat[c * dim + r] = avg;
        }
    }

    let (ev_k, u_k) = jacobi_symmetric_eigen(&k_mat, dim);

    // Projection P = W @ U_k[:, :latent_dim], shape (dim, latent_dim)
    let mut projection = vec![0.0_f64; dim * latent_dim];
    projection
        .par_chunks_mut(latent_dim)
        .enumerate()
        .for_each(|(i, out_row)| {
            let w_row = &wh[i * dim..(i + 1) * dim];
            for j in 0..latent_dim {
                let mut acc = 0.0_f64;
                for m in 0..dim {
                    acc += w_row[m] * u_k[m * dim + j];
                }
                out_row[j] = acc;
            }
        });

    let eigengap = if latent_dim < dim {
        ev_k[latent_dim - 1] - ev_k[latent_dim]
    } else {
        0.0
    };

    Ok(SpectralFitResult {
        dim,
        latent_dim,
        mean,
        projection,
        eigenvalues: ev_k,
        eigengap,
    })
}

/// Arrow IPC entrypoint for [`fit_multiview_spectral_o_d2`].
///
/// Input IPC columns: `state_id: Int32|Int64`, `features: FixedSizeList<Float32|Float64, D>`.
/// Output IPC columns (D rows): `mean: Float64`, `eigenvalue: Float64`, `eigengap: Float64`,
/// `projection: FixedSizeList<Float64, latent_dim>`.
pub fn platonic_spectral_fit_ipc(
    ipc_bytes: &[u8],
    latent_dim: usize,
    reg: f64,
) -> Result<Vec<u8>, String> {
    let batches = read_ipc_batches(ipc_bytes)?;
    let state_ids = extract_i64_col(&batches, "state_id")?;
    let (features, n_rows, dim) = extract_fsl_f64(&batches, "features")?;
    if state_ids.len() != n_rows {
        return Err("state_id and features row counts differ".to_string());
    }

    let res = fit_multiview_spectral_o_d2(&features, &state_ids, dim, latent_dim, reg)?;

    let item_field = Arc::new(Field::new("item", DataType::Float64, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("mean", DataType::Float64, false),
        Field::new("eigenvalue", DataType::Float64, false),
        Field::new("eigengap", DataType::Float64, false),
        Field::new(
            "projection",
            DataType::FixedSizeList(item_field.clone(), latent_dim as i32),
            false,
        ),
    ]));
    let eigengap_col = vec![res.eigengap; dim];
    let proj_vals: ArrayRef = Arc::new(Float64Array::from(res.projection));
    let proj_fsl = FixedSizeListArray::try_new(item_field, latent_dim as i32, proj_vals, None)
        .map_err(|e| format!("FixedSizeList build error: {e}"))?;

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Float64Array::from(res.mean)) as ArrayRef,
            Arc::new(Float64Array::from(res.eigenvalues)) as ArrayRef,
            Arc::new(Float64Array::from(eigengap_col)) as ArrayRef,
            Arc::new(proj_fsl) as ArrayRef,
        ],
    )
    .map_err(|e| format!("RecordBatch build error: {e}"))?;

    write_ipc_batch(&batch)
}

// ============================================================================
// 2. Pure-Rust Distilled Static + 1-Layer GELU Platonic Encoder (Zero Torch!)
// ============================================================================

#[inline(always)]
fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    if alpha == 0.0 {
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = alpha.mul_add(s, *d);
    }
}

/// Register-blocked small-batch GEMM accumulation: `C[0..m, 0..n] += A[0..m, 0..k] @ B[0..k, 0..n]`
/// (row-major). Sweeps `j`-panels of `B` (`k × 8` = 12 KB, L1-resident) on the outer loop across
/// all `m` rows of `A`, keeping a `4 × 8` accumulator tile in SIMD registers across the `k` loop.
#[inline]
fn gemm_accum_small(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const BM: usize = 4;
    const BN: usize = 8;
    let mut j = 0;
    while j + BN <= n {
        let mut i = 0;
        while i + BM <= m {
            let mut acc = [[0.0_f32; BN]; BM];
            for p in 0..k {
                let b_row = &b[p * n + j..p * n + j + BN];
                let a0 = a[i * k + p];
                let a1 = a[(i + 1) * k + p];
                let a2 = a[(i + 2) * k + p];
                let a3 = a[(i + 3) * k + p];
                for lane in 0..BN {
                    let bv = b_row[lane];
                    acc[0][lane] = a0.mul_add(bv, acc[0][lane]);
                    acc[1][lane] = a1.mul_add(bv, acc[1][lane]);
                    acc[2][lane] = a2.mul_add(bv, acc[2][lane]);
                    acc[3][lane] = a3.mul_add(bv, acc[3][lane]);
                }
            }
            for r in 0..BM {
                let c_slice = &mut c[(i + r) * n + j..(i + r) * n + j + BN];
                for lane in 0..BN {
                    c_slice[lane] += acc[r][lane];
                }
            }
            i += BM;
        }
        while i < m {
            let mut acc = [0.0_f32; BN];
            for p in 0..k {
                let av = a[i * k + p];
                let b_row = &b[p * n + j..p * n + j + BN];
                for lane in 0..BN {
                    acc[lane] = av.mul_add(b_row[lane], acc[lane]);
                }
            }
            let c_slice = &mut c[i * n + j..i * n + j + BN];
            for lane in 0..BN {
                c_slice[lane] += acc[lane];
            }
            i += 1;
        }
        j += BN;
    }
    if j < n {
        for i in 0..m {
            for p in 0..k {
                let av = a[i * k + p];
                axpy_f32(&mut c[i * n + j..i * n + n], &b[p * n + j..p * n + n], av);
            }
        }
    }
}

#[inline]
fn fast_tanh_gelu(x: f32) -> f32 {
    let x3 = x * x * x;
    let inner = 0.797_884_6_f32 * (x + 0.044715_f32 * x3);
    0.5_f32 * x * (1.0_f32 + inner.tanh())
}

/// Pure-Rust zero-`torch` runtime codec over Arrow CSR token lists (`List<Int32>`).
///
/// `csr_ipc`: Arrow IPC stream with column `tokens: List<Int32>`.
/// `table_ipc`: Arrow IPC stream with `token_weights: FixedSizeList<Float32, D>` and optional `idf: Float32`.
/// `nl_ipc`: optional Arrow IPC stream (empty slice if unused) containing:
///   - batch 0 (rows = `D`): `w1: FixedSizeList<Float32, H>`
///   - batch 1 (rows = `H`): `b1: Float32`
///   - batch 2 (rows = `D + H`): `w2: FixedSizeList<Float32, D_out>`
///
/// Output: Arrow IPC stream with `embedding: FixedSizeList<Float32, D_out>`.
#[allow(clippy::too_many_arguments)]
pub fn platonic_static_encode_ipc(
    csr_ipc: &[u8],
    table_ipc: &[u8],
    nl_ipc: &[u8],
    vocab_size: usize,
    bigram_buckets: usize,
    hellinger: bool,
    l2_normalize_out: bool,
) -> Result<Vec<u8>, String> {
    let (csr_schema, csr_batches) = read_ipc_batches_with_schema(csr_ipc)?;
    let ignored_ids = parse_ignore_token_ids(&csr_schema)?;
    let table_batches = read_ipc_batches(table_ipc)?;
    let (w_tok, n_buckets, d_lin) = extract_fsl_f32(&table_batches, "token_weights")?;
    let idf = extract_optional_f32_col(&table_batches, "idf")?;
    if let Some(ref idf_v) = idf {
        if idf_v.len() != n_buckets {
            return Err(format!(
                "idf length {} != token_weights rows {n_buckets}",
                idf_v.len()
            ));
        }
    }
    let total_buckets = vocab_size.checked_add(bigram_buckets).ok_or_else(|| {
        format!("vocab_size ({vocab_size}) + bigram_buckets ({bigram_buckets}) overflow")
    })?;
    if vocab_size == 0 {
        return Err("vocab_size must be > 0".to_string());
    }
    if total_buckets > n_buckets {
        return Err(format!(
            "vocab_size ({vocab_size}) + bigram_buckets ({bigram_buckets}) exceeds table rows ({n_buckets})"
        ));
    }
    if bigram_buckets > 0 && !bigram_buckets.is_power_of_two() {
        return Err("bigram_buckets must be 0 or a power of two".to_string());
    }

    // Optional 1-layer nonlinear residual head
    struct NonlinearHead {
        w1: Vec<f32>, // (d_lin, h)
        b1: Vec<f32>, // (h,)
        w2: Vec<f32>, // (d_lin + h, d_out)
        h: usize,
        d_out: usize,
    }
    let nl_head: Option<NonlinearHead> = if nl_ipc.is_empty() {
        None
    } else {
        // Expect 3 independent streams packed? No: read a single schema or separate IPC?
        // Single IPC stream with columns: `w1: FixedSizeList<f32, H>` in batch 0 is incompatible
        // with differing schemas in one Arrow IPC stream. Instead, encode the 1-layer head cleanly
        // in one single-schema Arrow IPC stream:
        //   column `kind: Int32` (0 = w1 row, 1 = b1 row, 2 = w2 row)
        //   column `row: FixedSizeList<Float32, max_width>` -> wait, even cleaner:
        //   `w1_flat: Float32`? No: 3 FixedSizeList/Float32 columns of length = max(d_lin, h, d_lin+h)
        //   OR `param_id: Int32` + `values: List<Float32>` (3 rows: row 0 = w1 flat, row 1 = b1, row 2 = w2 flat)!
        // Using `values: List<Float32>` + `rows: Int32` + `cols: Int32` (3 rows) is 100% Arrow-native,
        // zero-padding, self-describing, and takes one single RecordBatch!
        let nl_batches = read_ipc_batches(nl_ipc)?;
        if nl_batches.len() != 1 || nl_batches[0].num_rows() != 3 {
            return Err(
                "nl_ipc must contain exactly 1 RecordBatch with 3 rows (w1, b1, w2)".to_string(),
            );
        }
        let b = &nl_batches[0];
        let rows_col = b
            .column_by_name("rows")
            .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
            .ok_or("nl_ipc missing Int32 column 'rows'")?;
        let cols_col = b
            .column_by_name("cols")
            .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
            .ok_or("nl_ipc missing Int32 column 'cols'")?;
        let vals_list = b
            .column_by_name("values")
            .and_then(|c| c.as_any().downcast_ref::<ListArray>())
            .ok_or("nl_ipc missing List<Float32> column 'values'")?;
        let inner = vals_list
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or("nl_ipc 'values' inner type must be Float32")?;
        if rows_col.null_count() > 0
            || cols_col.null_count() > 0
            || vals_list.null_count() > 0
            || inner.null_count() > 0
        {
            return Err("nl_ipc columns and values must not contain nulls".to_string());
        }

        let nl_offs = vals_list.value_offsets();
        let extract_row = |idx: usize| -> Result<(usize, usize, Vec<f32>), String> {
            let r = usize::try_from(rows_col.value(idx)).map_err(|_| "negative rows")?;
            let c = usize::try_from(cols_col.value(idx)).map_err(|_| "negative cols")?;
            let expected = r
                .checked_mul(c)
                .ok_or_else(|| format!("nl_ipc row {idx} shape overflow ({r}*{c})"))?;
            let s = usize::try_from(nl_offs[idx]).map_err(|_| "negative nl_ipc offset")?;
            let e = usize::try_from(nl_offs[idx + 1]).map_err(|_| "negative nl_ipc offset")?;
            if s > e || e > inner.len() {
                return Err(format!("nl_ipc row {idx} invalid offsets ({s}..{e})"));
            }
            let sl = &inner.values()[s..e];
            if sl.len() != expected {
                return Err(format!("nl_ipc row {idx} length {} != {r}*{c}", sl.len()));
            }
            for &v in sl {
                if !v.is_finite() {
                    return Err(format!("Non-finite weight in nl_ipc row {idx}"));
                }
            }
            Ok((r, c, sl.to_vec()))
        };

        let (r1, h, w1) = extract_row(0)?;
        let (rb, cb, b1) = extract_row(1)?;
        let (r2, d_out, w2) = extract_row(2)?;
        if r1 != d_lin
            || rb.checked_mul(cb) != Some(h)
            || d_lin.checked_add(h) != Some(r2)
            || d_out == 0
            || d_out > i32::MAX as usize
        {
            return Err(format!(
                "nl_ipc shape mismatch or invalid d_out: w1=({r1},{h}) b1=({rb},{cb}) w2=({r2},{d_out}) for d_lin={d_lin}"
            ));
        }
        Some(NonlinearHead {
            w1,
            b1,
            w2,
            h,
            d_out,
        })
    };

    // Flatten all CSR sequences across batches into (offsets, values)
    let mut seq_slices: Vec<&[i32]> = Vec::new();
    // Hold references via collected offsets/values owned in Vec to cleanly share across rayon
    let mut flat_tokens: Vec<i32> = Vec::new();
    let mut flat_offsets: Vec<usize> = vec![0];
    for batch in &csr_batches {
        let col = batch
            .column_by_name("tokens")
            .ok_or("csr_ipc missing List<Int32> column 'tokens'")?;
        if col.null_count() > 0 {
            return Err("csr_ipc 'tokens' contains nulls".to_string());
        }
        let list = col
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or("csr_ipc 'tokens' must be List<Int32>")?;
        let vals = list
            .values()
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or("csr_ipc 'tokens' inner type must be Int32")?;
        if vals.null_count() > 0 {
            return Err("csr_ipc 'tokens' inner values contain nulls".to_string());
        }
        let raw = vals.values();
        let offs = list.value_offsets();
        for i in 0..list.len() {
            let s = offs[i] as usize;
            let e = offs[i + 1] as usize;
            flat_tokens.extend_from_slice(&raw[s..e]);
            flat_offsets.push(flat_tokens.len());
        }
    }
    let _ = &mut seq_slices;
    let n_seq = flat_offsets.len() - 1;
    let d_out = nl_head.as_ref().map_or(d_lin, |nl| nl.d_out);
    if d_out == 0 || d_out > i32::MAX as usize {
        return Err(format!("Invalid output dimension d_out={d_out}"));
    }
    let out_elems = n_seq
        .checked_mul(d_out)
        .ok_or_else(|| "Output size overflow".to_string())?;
    if out_elems > MAX_ELEMENTS {
        return Err(format!("Output exceeds MAX_ELEMENTS ({MAX_ELEMENTS})"));
    }

    let bi_mask = if bigram_buckets > 0 {
        (bigram_buckets - 1) as u64
    } else {
        0
    };

    // Cache-blocked M=32 sequence micro-kernel: eliminates per-sequence heap allocations
    // and reuses each L1-resident k×8 weight panel of W1/W2 across 32 sequences at once.
    const BLOCK_M: usize = 32;
    let mut out_flat = vec![0.0_f32; out_elems];
    out_flat
        .par_chunks_mut(BLOCK_M * d_out)
        .enumerate()
        .for_each(|(blk_i, out_blk)| {
            let seq_start = blk_i * BLOCK_M;
            let m_eff = (n_seq - seq_start).min(BLOCK_M);
            let mut clean: Vec<u64> = Vec::with_capacity(64);
            let mut buckets: Vec<usize> = Vec::with_capacity(128);
            let mut uniq: Vec<(usize, f32)> = Vec::with_capacity(128);
            let mut z_blk = vec![0.0_f32; m_eff * d_lin];
            let mut non_empty = [false; BLOCK_M];

            for local_i in 0..m_eff {
                let seq_i = seq_start + local_i;
                let s = flat_offsets[seq_i];
                let e = flat_offsets[seq_i + 1];
                let toks = &flat_tokens[s..e];
                clean.clear();
                for &t in toks {
                    if t > 0 && (t as usize) < vocab_size && !ignored_ids.contains(&t) {
                        clean.push(t as u64);
                    }
                }
                if clean.is_empty() {
                    continue;
                }
                non_empty[local_i] = true;
                buckets.clear();
                for &t in &clean {
                    buckets.push(t as usize);
                }
                if bigram_buckets > 0 && clean.len() >= 2 {
                    for w in clean.windows(2) {
                        let h = ((w[0].wrapping_mul(1_000_003))
                            ^ (w[1].wrapping_mul(2_654_435_761)))
                            & bi_mask;
                        buckets.push(vocab_size + h as usize);
                    }
                }
                buckets.sort_unstable();

                uniq.clear();
                let mut i = 0;
                let mut sq_norm = 0.0_f32;
                while i < buckets.len() {
                    let b_id = buckets[i];
                    let mut cnt = 1usize;
                    while i + cnt < buckets.len() && buckets[i + cnt] == b_id {
                        cnt += 1;
                    }
                    let mut w = (cnt as f32).ln_1p();
                    if let Some(ref idf_v) = idf {
                        w *= idf_v[b_id];
                    }
                    if hellinger {
                        w = w.max(0.0).sqrt();
                    }
                    sq_norm += w * w;
                    uniq.push((b_id, w));
                    i += cnt;
                }
                let inv_norm = if sq_norm > 1e-16 {
                    1.0 / sq_norm.sqrt()
                } else {
                    0.0
                };
                let z_row = &mut z_blk[local_i * d_lin..(local_i + 1) * d_lin];
                for &(b_id, w_raw) in &uniq {
                    let w = w_raw * inv_norm;
                    let row = &w_tok[b_id * d_lin..(b_id + 1) * d_lin];
                    axpy_f32(z_row, row, w);
                }
            }

            if let Some(ref nl) = nl_head {
                let mut h_blk = vec![0.0_f32; m_eff * nl.h];
                for local_i in 0..m_eff {
                    if non_empty[local_i] {
                        h_blk[local_i * nl.h..(local_i + 1) * nl.h].copy_from_slice(&nl.b1);
                    }
                }
                // Register-blocked 4x8 GEMM: h_blk[m_eff, h] += z_blk[m_eff, d_lin] @ W1[d_lin, h]
                gemm_accum_small(&z_blk, &nl.w1, &mut h_blk, m_eff, d_lin, nl.h);
                for local_i in 0..m_eff {
                    if non_empty[local_i] {
                        for hk in &mut h_blk[local_i * nl.h..(local_i + 1) * nl.h] {
                            *hk = fast_tanh_gelu(*hk);
                        }
                    } else {
                        h_blk[local_i * nl.h..(local_i + 1) * nl.h].fill(0.0);
                    }
                }
                // Register-blocked 4x8 GEMM: out_blk += z_blk @ W2[:d_lin] + h_blk @ W2[d_lin:]
                let out_slice = &mut out_blk[..m_eff * d_out];
                gemm_accum_small(
                    &z_blk,
                    &nl.w2[..d_lin * d_out],
                    out_slice,
                    m_eff,
                    d_lin,
                    d_out,
                );
                gemm_accum_small(
                    &h_blk,
                    &nl.w2[d_lin * d_out..],
                    out_slice,
                    m_eff,
                    nl.h,
                    d_out,
                );
                for local_i in 0..m_eff {
                    if !non_empty[local_i] {
                        out_slice[local_i * d_out..(local_i + 1) * d_out].fill(0.0);
                    }
                }
            } else {
                out_blk[..m_eff * d_out].copy_from_slice(&z_blk);
            }

            if l2_normalize_out {
                for local_i in 0..m_eff {
                    if !non_empty[local_i] {
                        continue;
                    }
                    let out_row = &mut out_blk[local_i * d_out..(local_i + 1) * d_out];
                    let n2: f32 = out_row.iter().map(|&v| v * v).sum();
                    if n2 > 1e-16 {
                        let inv = 1.0 / n2.sqrt();
                        for v in out_row.iter_mut() {
                            *v *= inv;
                        }
                    }
                }
            }
        });

    let item_field = Arc::new(Field::new("item", DataType::Float32, false));
    let schema = Arc::new(Schema::new(vec![Field::new(
        "embedding",
        DataType::FixedSizeList(item_field.clone(), d_out as i32),
        false,
    )]));
    let val_arr: ArrayRef = Arc::new(Float32Array::from(out_flat));
    let fsl = FixedSizeListArray::try_new(item_field, d_out as i32, val_arr, None)
        .map_err(|e| format!("FixedSizeList build error: {e}"))?;
    let batch = RecordBatch::try_new(schema, vec![Arc::new(fsl) as ArrayRef])
        .map_err(|e| format!("RecordBatch build error: {e}"))?;
    write_ipc_batch(&batch)
}

// ============================================================================
// 3. Pure-Rust Angle-Addition Recurrence Epps-Pulley SIGReg (Zero (N,M,K) Alloc)
// ============================================================================

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn u64_to_unit_f64(x: u64) -> f64 {
    // (0, 1] open at 0 for Box-Muller log safety
    let u = ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    u.max(1e-15)
}

/// Deterministic sliced Epps-Pulley SIGReg over `(n_pts, dim)` row-major `embeddings`
/// using exact angle-addition recurrence across `num_knots` uniform knots on `[0, t_max]`.
pub fn epps_pulley_sigreg_cpu(
    embeddings: &[f64],
    n_pts: usize,
    dim: usize,
    num_directions: usize,
    num_knots: usize,
    t_max: f64,
    seed: u64,
) -> Result<f64, String> {
    if n_pts < 2 || dim == 0 || n_pts.checked_mul(dim) != Some(embeddings.len()) {
        return Err("Invalid embeddings shape".to_string());
    }
    if num_directions == 0 || num_knots < 2 || !t_max.is_finite() || t_max <= 0.0 {
        return Err("Invalid Epps-Pulley parameters".to_string());
    }
    if num_knots > MAX_SIGREG_KNOTS {
        return Err(format!(
            "num_knots ({num_knots}) exceeds MAX_SIGREG_KNOTS ({MAX_SIGREG_KNOTS})"
        ));
    }
    let dir_elems = num_directions
        .checked_mul(dim)
        .ok_or_else(|| "num_directions * dim overflow".to_string())?;
    if dir_elems > MAX_ELEMENTS {
        return Err(format!(
            "num_directions * dim ({dir_elems}) exceeds MAX_ELEMENTS ({MAX_ELEMENTS})"
        ));
    }

    // Generate deterministic unit directions via SplitMix64 + Box-Muller
    let mut rng = seed;
    let mut dirs = vec![0.0_f64; dir_elems];
    for m in 0..num_directions {
        let row = &mut dirs[m * dim..(m + 1) * dim];
        let mut sq = 0.0_f64;
        let mut j = 0;
        while j < dim {
            let u1 = u64_to_unit_f64(splitmix64(&mut rng));
            let u2 = u64_to_unit_f64(splitmix64(&mut rng));
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            row[j] = r * theta.cos();
            sq += row[j] * row[j];
            if j + 1 < dim {
                row[j + 1] = r * theta.sin();
                sq += row[j + 1] * row[j + 1];
            }
            j += 2;
        }
        let inv = 1.0 / sq.sqrt().max(1e-12);
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    let dt = t_max / ((num_knots - 1) as f64);
    let phi: Vec<f64> = (0..num_knots)
        .map(|k| {
            let t = (k as f64) * dt;
            (-0.5 * t * t).exp()
        })
        .collect();
    let trap_w: Vec<f64> = (0..num_knots)
        .map(|k| {
            if k == 0 || k + 1 == num_knots {
                dt
            } else {
                2.0 * dt
            }
        })
        .collect();

    let inv_n = 1.0 / (n_pts as f64);
    let sum_trap: f64 = (0..num_directions)
        .into_par_iter()
        .map(|m| {
            let d_row = &dirs[m * dim..(m + 1) * dim];
            let mut acc_r = vec![0.0_f64; num_knots];
            let mut acc_i = vec![0.0_f64; num_knots];
            acc_r[0] = n_pts as f64;

            for n in 0..n_pts {
                let x = &embeddings[n * dim..(n + 1) * dim];
                let mut proj = 0.0_f64;
                for j in 0..dim {
                    proj += x[j] * d_row[j];
                }
                // Single cos/sin + exact angle-addition recurrence across knots k=1..K-1
                let ang1 = proj * dt;
                let (s1, c1) = ang1.sin_cos();
                let mut ck = c1;
                let mut sk = s1;
                acc_r[1] += ck;
                acc_i[1] += sk;
                for k in 2..num_knots {
                    let c_next = ck * c1 - sk * s1;
                    let s_next = sk * c1 + ck * s1;
                    ck = c_next;
                    sk = s_next;
                    acc_r[k] += ck;
                    acc_i[k] += sk;
                }
            }

            let mut trap = 0.0_f64;
            for k in 0..num_knots {
                let er = acc_r[k] * inv_n;
                let ei = acc_i[k] * inv_n;
                let diff = er - phi[k];
                trap += (diff * diff + ei * ei) * phi[k] * trap_w[k];
            }
            trap
        })
        .sum();

    Ok((n_pts as f64) * (sum_trap / (num_directions as f64)))
}

/// Arrow IPC entrypoint for [`epps_pulley_sigreg_cpu`].
///
/// Input IPC column: `embeddings: FixedSizeList<Float32|Float64, D>`.
/// Output IPC columns (1 row): `sigreg: Float64`, `n_points: Int64`, `num_directions: Int64`.
pub fn platonic_epps_pulley_sigreg_ipc(
    ipc_bytes: &[u8],
    num_directions: usize,
    num_knots: usize,
    t_max: f64,
    seed: u64,
) -> Result<Vec<u8>, String> {
    let batches = read_ipc_batches(ipc_bytes)?;
    let (emb, n_pts, dim) = extract_fsl_f64(&batches, "embeddings")?;
    let val = epps_pulley_sigreg_cpu(&emb, n_pts, dim, num_directions, num_knots, t_max, seed)?;

    let schema = Arc::new(Schema::new(vec![
        Field::new("sigreg", DataType::Float64, false),
        Field::new("n_points", DataType::Int64, false),
        Field::new("num_directions", DataType::Int64, false),
    ]));
    let n_pts_i64 = i64::try_from(n_pts).map_err(|_| "n_points exceeds i64::MAX".to_string())?;
    let n_dir_i64 =
        i64::try_from(num_directions).map_err(|_| "num_directions exceeds i64::MAX".to_string())?;
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Float64Array::from(vec![val])) as ArrayRef,
            Arc::new(Int64Array::from(vec![n_pts_i64])) as ArrayRef,
            Arc::new(Int64Array::from(vec![n_dir_i64])) as ArrayRef,
        ],
    )
    .map_err(|e| format!("RecordBatch build error: {e}"))?;
    write_ipc_batch(&batch)
}

// ============================================================================
// C-ABI Exports (wrapped in catch_unwind per INV-003)
// ============================================================================

/// C-ABI wrapper around [`platonic_spectral_fit_ipc`].
///
/// # Safety
/// `ipc_ptr` must point to `ipc_len` valid readable bytes.
#[no_mangle]
pub unsafe extern "C" fn jcube_platonic_spectral_fit_ipc(
    ipc_ptr: *const u8,
    ipc_len: usize,
    latent_dim: usize,
    reg: f64,
) -> IpcBuffer {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ipc_ptr.is_null() || ipc_len == 0 || ipc_len > isize::MAX as usize {
            return IpcBuffer::err("Null, empty, or oversized ipc_ptr");
        }
        let bytes = unsafe { slice::from_raw_parts(ipc_ptr, ipc_len) };
        match platonic_spectral_fit_ipc(bytes, latent_dim, reg) {
            Ok(out) => IpcBuffer::ok(out),
            Err(e) => IpcBuffer::err(&e),
        }
    }))
    .unwrap_or_else(|_| IpcBuffer::err("Panic in jcube_platonic_spectral_fit_ipc"))
}

/// C-ABI wrapper around [`platonic_static_encode_ipc`].
///
/// # Safety
/// Non-null pointers must point to valid readable buffers of their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn jcube_platonic_static_encode_ipc(
    csr_ptr: *const u8,
    csr_len: usize,
    table_ptr: *const u8,
    table_len: usize,
    nl_ptr: *const u8,
    nl_len: usize,
    vocab_size: usize,
    bigram_buckets: usize,
    hellinger: i32,
    l2_normalize_out: i32,
) -> IpcBuffer {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if csr_ptr.is_null()
            || csr_len == 0
            || csr_len > isize::MAX as usize
            || table_ptr.is_null()
            || table_len == 0
            || table_len > isize::MAX as usize
        {
            return IpcBuffer::err("Null, empty, or oversized csr/table buffer");
        }
        if nl_len > isize::MAX as usize {
            return IpcBuffer::err("Oversized nl buffer");
        }
        if nl_ptr.is_null() && nl_len > 0 {
            return IpcBuffer::err("Null nl_ptr with non-zero nl_len");
        }
        let csr_bytes = unsafe { slice::from_raw_parts(csr_ptr, csr_len) };
        let table_bytes = unsafe { slice::from_raw_parts(table_ptr, table_len) };
        let nl_bytes = if nl_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(nl_ptr, nl_len) }
        };
        match platonic_static_encode_ipc(
            csr_bytes,
            table_bytes,
            nl_bytes,
            vocab_size,
            bigram_buckets,
            hellinger != 0,
            l2_normalize_out != 0,
        ) {
            Ok(out) => IpcBuffer::ok(out),
            Err(e) => IpcBuffer::err(&e),
        }
    }))
    .unwrap_or_else(|_| IpcBuffer::err("Panic in jcube_platonic_static_encode_ipc"))
}

// ============================================================================
// 4. Pure-Rust Batched Sparse-CG Ridge Distiller (GPU Teacher -> Static Table)
// ============================================================================

/// Distill teacher embeddings `(N, D)` onto a static TF-IDF (+ optional Hellinger + bigrams)
/// lookup table `W_tok: (vocab_size + bigram_buckets, D)` via Rayon-parallel batched Conjugate
/// Gradient solving `min_W ||X W - Y||_F^2 + ridge_lambda ||W||_F^2`.
///
/// `csr_ipc`: Arrow IPC stream with `tokens: List<Int32>`.
/// `targets_ipc`: Arrow IPC stream with `embeddings: FixedSizeList<Float32|Float64, D>`.
/// Output: Arrow IPC stream with `token_weights: FixedSizeList<Float32, D>` and `idf: Float32`.
pub fn platonic_static_distill_ipc(
    csr_ipc: &[u8],
    targets_ipc: &[u8],
    vocab_size: usize,
    bigram_buckets: usize,
    hellinger: bool,
    ridge_lambda: f64,
    max_iter: usize,
) -> Result<Vec<u8>, String> {
    if vocab_size == 0 {
        return Err("vocab_size must be > 0".to_string());
    }
    if bigram_buckets > 0 && !bigram_buckets.is_power_of_two() {
        return Err("bigram_buckets must be 0 or a power of two".to_string());
    }
    let lam = ridge_lambda as f32;
    if !ridge_lambda.is_finite() || ridge_lambda <= 0.0 || !lam.is_finite() || lam <= 0.0 {
        return Err("ridge_lambda must be finite and > 0 in f32".to_string());
    }
    if max_iter == 0 {
        return Err("max_iter must be >= 1".to_string());
    }

    let (csr_schema, csr_batches) = read_ipc_batches_with_schema(csr_ipc)?;
    let ignored_ids = parse_ignore_token_ids(&csr_schema)?;
    let tgt_batches = read_ipc_batches(targets_ipc)?;
    let (y_flat, n_y, dim) = extract_fsl_f32(&tgt_batches, "embeddings")?;

    let mut flat_tokens: Vec<i32> = Vec::new();
    let mut flat_offsets: Vec<usize> = vec![0];
    for batch in &csr_batches {
        let col = batch
            .column_by_name("tokens")
            .ok_or("csr_ipc missing List<Int32> column 'tokens'")?;
        if col.null_count() > 0 {
            return Err("csr_ipc 'tokens' contains nulls".to_string());
        }
        let list = col
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or("csr_ipc 'tokens' must be List<Int32>")?;
        let vals = list
            .values()
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or("csr_ipc 'tokens' inner type must be Int32")?;
        if vals.null_count() > 0 {
            return Err("csr_ipc 'tokens' inner values contain nulls".to_string());
        }
        let raw = vals.values();
        let offs = list.value_offsets();
        for i in 0..list.len() {
            let s = offs[i] as usize;
            let e = offs[i + 1] as usize;
            flat_tokens.extend_from_slice(&raw[s..e]);
            flat_offsets.push(flat_tokens.len());
        }
    }

    let n_seq = flat_offsets.len() - 1;
    if n_seq != n_y || n_seq == 0 {
        return Err(format!(
            "tokens row count ({n_seq}) must match embeddings row count ({n_y}) and be > 0"
        ));
    }
    let n_cols = vocab_size.checked_add(bigram_buckets).ok_or_else(|| {
        format!("vocab_size ({vocab_size}) + bigram_buckets ({bigram_buckets}) overflow")
    })?;
    let table_elems = n_cols
        .checked_mul(dim)
        .ok_or_else(|| "Output table size overflow".to_string())?;
    if table_elems > MAX_TABLE_ELEMENTS {
        return Err(format!(
            "Output table exceeds MAX_TABLE_ELEMENTS ({table_elems} > {MAX_TABLE_ELEMENTS})"
        ));
    }
    let bi_mask = if bigram_buckets > 0 {
        (bigram_buckets - 1) as u64
    } else {
        0
    };

    // Pass 1 (Rayon): extract per-row unique (bucket_id, log1p_tf)
    let raw_rows: Vec<Vec<(usize, f32)>> = (0..n_seq)
        .into_par_iter()
        .map(|seq_i| {
            let toks = &flat_tokens[flat_offsets[seq_i]..flat_offsets[seq_i + 1]];
            let mut clean: Vec<u64> = Vec::with_capacity(toks.len());
            for &t in toks {
                if t > 0 && (t as usize) < vocab_size && !ignored_ids.contains(&t) {
                    clean.push(t as u64);
                }
            }
            if clean.is_empty() {
                return Vec::new();
            }
            let mut buckets: Vec<usize> = Vec::with_capacity(clean.len() * 2);
            for &t in &clean {
                buckets.push(t as usize);
            }
            if bigram_buckets > 0 && clean.len() >= 2 {
                for w in clean.windows(2) {
                    let h = ((w[0].wrapping_mul(1_000_003)) ^ (w[1].wrapping_mul(2_654_435_761)))
                        & bi_mask;
                    buckets.push(vocab_size + h as usize);
                }
            }
            buckets.sort_unstable();
            let mut uniq: Vec<(usize, f32)> = Vec::with_capacity(buckets.len());
            let mut i = 0;
            while i < buckets.len() {
                let b_id = buckets[i];
                let mut cnt = 1usize;
                while i + cnt < buckets.len() && buckets[i + cnt] == b_id {
                    cnt += 1;
                }
                uniq.push((b_id, (cnt as f32).ln_1p()));
                i += cnt;
            }
            uniq
        })
        .collect();

    // Document frequencies -> IDF vector
    let mut df = vec![0u32; n_cols];
    for row in &raw_rows {
        for &(c, _) in row {
            df[c] += 1;
        }
    }
    let idf: Vec<f32> = df
        .iter()
        .map(|&d_c| (((n_seq as f32) + 1.0) / ((d_c as f32) + 1.0)).ln() + 1.0)
        .collect();

    // Pass 2 (Rayon): apply IDF + optional Hellinger sqrt + row L2 normalization -> CSR
    let csr_rows: Vec<Vec<(usize, f32)>> = raw_rows
        .into_par_iter()
        .map(|mut row| {
            let mut sq = 0.0_f32;
            for (c, w) in &mut row {
                let mut v = *w * idf[*c];
                if hellinger {
                    v = v.max(0.0).sqrt();
                }
                sq += v * v;
                *w = v;
            }
            let inv = if sq > 1e-16 { 1.0 / sq.sqrt() } else { 0.0 };
            for (_, w) in &mut row {
                *w *= inv;
            }
            row
        })
        .collect();

    // Build CSC transpose once for lock-free Rayon X^T @ Q
    let mut csc_cols: Vec<Vec<(usize, f32)>> = df
        .iter()
        .map(|&cnt| Vec::with_capacity(cnt as usize))
        .collect();
    for (r_i, row) in csr_rows.iter().enumerate() {
        for &(c_i, w) in row {
            csc_cols[c_i].push((r_i, w));
        }
    }

    // Batched Conjugate Gradient over all `dim` columns in parallel with fused reductions:
    let mut w_mat = vec![0.0_f32; table_elems];
    let mut r_mat = vec![0.0_f32; table_elems];
    let mut rs_old: Vec<f64> = r_mat
        .par_chunks_mut(dim)
        .enumerate()
        .fold(
            || vec![0.0_f64; dim],
            |mut acc, (c_i, r_row)| {
                for &(row_i, x_val) in &csc_cols[c_i] {
                    let y_row = &y_flat[row_i * dim..(row_i + 1) * dim];
                    axpy_f32(r_row, y_row, x_val);
                }
                for (a, &rv) in acc.iter_mut().zip(r_row.iter()) {
                    let v = f64::from(rv);
                    *a += v * v;
                }
                acc
            },
        )
        .reduce(
            || vec![0.0_f64; dim],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += *y;
                }
                a
            },
        );
    let mut p_mat = r_mat.clone();

    let mut xp_mat = vec![0.0_f32; n_seq * dim];
    let mut ap_mat = vec![0.0_f32; n_cols * dim];

    for _iter in 0..max_iter {
        xp_mat
            .par_chunks_mut(dim)
            .enumerate()
            .for_each(|(r_i, xp_row)| {
                xp_row.fill(0.0);
                for &(c_i, x_val) in &csr_rows[r_i] {
                    let p_row = &p_mat[c_i * dim..(c_i + 1) * dim];
                    axpy_f32(xp_row, p_row, x_val);
                }
            });

        // Fused Ap + <p, Ap> reduction eliminates an entire 150 MB RAM scan per iteration
        let denom: Vec<f64> = ap_mat
            .par_chunks_mut(dim)
            .enumerate()
            .fold(
                || vec![0.0_f64; dim],
                |mut acc, (c_i, ap_row)| {
                    let p_row = &p_mat[c_i * dim..(c_i + 1) * dim];
                    for (dst, &pv) in ap_row.iter_mut().zip(p_row.iter()) {
                        *dst = lam * pv;
                    }
                    for &(r_i, x_val) in &csc_cols[c_i] {
                        let xp_row = &xp_mat[r_i * dim..(r_i + 1) * dim];
                        axpy_f32(ap_row, xp_row, x_val);
                    }
                    for ((d, &pv), &apv) in acc.iter_mut().zip(p_row.iter()).zip(ap_row.iter()) {
                        *d += f64::from(pv) * f64::from(apv);
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0_f64; dim],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );
        let alpha: Vec<f32> = (0..dim)
            .map(|j| {
                if denom[j] > 1e-14 {
                    (rs_old[j] / denom[j]) as f32
                } else {
                    0.0
                }
            })
            .collect();

        // Fused W/R update + ||R||^2 reduction eliminates a second 150 MB RAM scan per iteration
        let rs_new: Vec<f64> = w_mat
            .par_chunks_mut(dim)
            .zip(r_mat.par_chunks_mut(dim))
            .enumerate()
            .fold(
                || vec![0.0_f64; dim],
                |mut acc, (c_i, (w_row, r_row))| {
                    let p_row = &p_mat[c_i * dim..(c_i + 1) * dim];
                    let ap_row = &ap_mat[c_i * dim..(c_i + 1) * dim];
                    for j in 0..dim {
                        let a = alpha[j];
                        w_row[j] = a.mul_add(p_row[j], w_row[j]);
                        let rv = (-a).mul_add(ap_row[j], r_row[j]);
                        r_row[j] = rv;
                        let v = f64::from(rv);
                        acc[j] += v * v;
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0_f64; dim],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );
        let max_res = rs_new.iter().copied().fold(0.0_f64, f64::max).sqrt();
        if max_res < 1e-4 {
            break;
        }
        let beta: Vec<f32> = (0..dim)
            .map(|j| {
                if rs_old[j] > 1e-14 {
                    (rs_new[j] / rs_old[j]) as f32
                } else {
                    0.0
                }
            })
            .collect();
        p_mat
            .par_chunks_mut(dim)
            .enumerate()
            .for_each(|(c_i, p_row)| {
                let r_row = &r_mat[c_i * dim..(c_i + 1) * dim];
                for ((pv, &rv), &bv) in p_row.iter_mut().zip(r_row.iter()).zip(beta.iter()) {
                    *pv = bv.mul_add(*pv, rv);
                }
            });
        rs_old = rs_new;
    }

    let item_field = Arc::new(Field::new("item", DataType::Float32, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "token_weights",
            DataType::FixedSizeList(item_field.clone(), dim as i32),
            false,
        ),
        Field::new("idf", DataType::Float32, false),
    ]));
    let fsl = FixedSizeListArray::try_new(
        item_field,
        dim as i32,
        Arc::new(Float32Array::from(w_mat)) as ArrayRef,
        None,
    )
    .map_err(|e| format!("FixedSizeList build error: {e}"))?;
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(fsl) as ArrayRef,
            Arc::new(Float32Array::from(idf)) as ArrayRef,
        ],
    )
    .map_err(|e| format!("RecordBatch build error: {e}"))?;
    write_ipc_batch(&batch)
}

/// C-ABI wrapper around [`platonic_static_distill_ipc`].
///
/// # Safety
/// `csr_ptr` and `targets_ptr` must point to valid readable buffers of `csr_len` and `targets_len`.
#[no_mangle]
pub unsafe extern "C" fn jcube_platonic_static_distill_ipc(
    csr_ptr: *const u8,
    csr_len: usize,
    targets_ptr: *const u8,
    targets_len: usize,
    vocab_size: usize,
    bigram_buckets: usize,
    hellinger: i32,
    ridge_lambda: f64,
    max_iter: usize,
) -> IpcBuffer {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if csr_ptr.is_null()
            || csr_len == 0
            || csr_len > isize::MAX as usize
            || targets_ptr.is_null()
            || targets_len == 0
            || targets_len > isize::MAX as usize
        {
            return IpcBuffer::err("Null, empty, or oversized csr/targets buffer");
        }
        let csr_bytes = unsafe { slice::from_raw_parts(csr_ptr, csr_len) };
        let tgt_bytes = unsafe { slice::from_raw_parts(targets_ptr, targets_len) };
        match platonic_static_distill_ipc(
            csr_bytes,
            tgt_bytes,
            vocab_size,
            bigram_buckets,
            hellinger != 0,
            ridge_lambda,
            max_iter,
        ) {
            Ok(out) => IpcBuffer::ok(out),
            Err(e) => IpcBuffer::err(&e),
        }
    }))
    .unwrap_or_else(|_| IpcBuffer::err("Panic in jcube_platonic_static_distill_ipc"))
}

/// C-ABI wrapper around [`platonic_epps_pulley_sigreg_ipc`].
///
/// # Safety
/// `ipc_ptr` must point to `ipc_len` valid readable bytes.
#[no_mangle]
pub unsafe extern "C" fn jcube_platonic_epps_pulley_sigreg_ipc(
    ipc_ptr: *const u8,
    ipc_len: usize,
    num_directions: usize,
    num_knots: usize,
    t_max: f64,
    seed: u64,
) -> IpcBuffer {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ipc_ptr.is_null() || ipc_len == 0 || ipc_len > isize::MAX as usize {
            return IpcBuffer::err("Null, empty, or oversized ipc_ptr");
        }
        let bytes = unsafe { slice::from_raw_parts(ipc_ptr, ipc_len) };
        match platonic_epps_pulley_sigreg_ipc(bytes, num_directions, num_knots, t_max, seed) {
            Ok(out) => IpcBuffer::ok(out),
            Err(e) => IpcBuffer::err(&e),
        }
    }))
    .unwrap_or_else(|_| IpcBuffer::err("Panic in jcube_platonic_epps_pulley_sigreg_ipc"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_buffer::OffsetBuffer;

    #[test]
    fn test_spectral_o_d2_recovers_shared_signal_subspace() {
        // 40 states x 3 views each; first 2 dims carry shared world signal, dims 2..4 pure nuisance
        let n_states = 40usize;
        let dim = 4usize;
        let mut features = Vec::with_capacity(n_states * 3 * dim);
        let mut state_ids = Vec::with_capacity(n_states * 3);
        let mut rng = 42u64;
        for s in 0..n_states {
            let z0 = ((s as f64) - 20.0) / 10.0;
            let z1 = ((s as f64) * 0.37).sin();
            for _v in 0..3 {
                let n0 = (u64_to_unit_f64(splitmix64(&mut rng)) - 0.5) * 0.05;
                let n1 = (u64_to_unit_f64(splitmix64(&mut rng)) - 0.5) * 0.05;
                let n2 = (u64_to_unit_f64(splitmix64(&mut rng)) - 0.5) * 4.0;
                let n3 = (u64_to_unit_f64(splitmix64(&mut rng)) - 0.5) * 4.0;
                features.extend_from_slice(&[z0 + n0, z1 + n1, n2, n3]);
                state_ids.push(s as i64);
            }
        }
        let res = fit_multiview_spectral_o_d2(&features, &state_ids, dim, 2, 1e-4).unwrap();
        assert!(res.eigenvalues[0] > 0.9);
        assert!(res.eigenvalues[1] > 0.9);
        assert!(res.eigenvalues[2] < 0.2);
        assert!(res.eigengap > 0.7);
    }

    #[test]
    fn test_static_encode_ipc_linear_and_1layer_gelu() {
        // 2 sequences: [101, 2, 3, 102] and [101, 3, 3, 102]
        let offsets = OffsetBuffer::new(vec![0i32, 4, 8].into());
        let val_arr: ArrayRef = Arc::new(Int32Array::from(vec![101, 2, 3, 102, 101, 3, 3, 102]));
        let item_i32 = Arc::new(Field::new("item", DataType::Int32, false));
        let list = ListArray::new(item_i32.clone(), offsets, val_arr, None);
        let csr_schema = Arc::new(Schema::new(vec![Field::new(
            "tokens",
            DataType::List(item_i32),
            false,
        )]));
        let csr_batch = RecordBatch::try_new(csr_schema, vec![Arc::new(list) as ArrayRef]).unwrap();
        let csr_ipc = write_ipc_batch(&csr_batch).unwrap();

        // Vocab size 5, dim 2: token 2 -> [1, 0], token 3 -> [0, 1]
        let w_flat = vec![0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let item_f32 = Arc::new(Field::new("item", DataType::Float32, false));
        let fsl = FixedSizeListArray::try_new(
            item_f32.clone(),
            2,
            Arc::new(Float32Array::from(w_flat)) as ArrayRef,
            None,
        )
        .unwrap();
        let tab_schema = Arc::new(Schema::new(vec![Field::new(
            "token_weights",
            DataType::FixedSizeList(item_f32, 2),
            false,
        )]));
        let tab_batch = RecordBatch::try_new(tab_schema, vec![Arc::new(fsl) as ArrayRef]).unwrap();
        let tab_ipc = write_ipc_batch(&tab_batch).unwrap();

        let out_ipc =
            platonic_static_encode_ipc(&csr_ipc, &tab_ipc, &[], 5, 0, true, false).unwrap();
        let out_batches = read_ipc_batches(&out_ipc).unwrap();
        let (emb, n, d) = extract_fsl_f32(&out_batches, "embedding").unwrap();
        assert_eq!((n, d), (2, 2));
        // Sequence 0 has equal weights on tok 2 and tok 3 -> [1/sqrt(2), 1/sqrt(2)]
        assert!((emb[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((emb[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        // Sequence 1 has only tok 3 -> [0, 1]
        assert!(emb[2].abs() < 1e-5);
        assert!((emb[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_epps_pulley_sigreg_distinguishes_gaussian_from_collapsed() {
        let n = 512usize;
        let d = 8usize;
        let mut rng = 123u64;
        let mut gauss = vec![0.0_f64; n * d];
        let mut i = 0;
        while i < n * d {
            let u1 = u64_to_unit_f64(splitmix64(&mut rng));
            let u2 = u64_to_unit_f64(splitmix64(&mut rng));
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            gauss[i] = r * th.cos();
            if i + 1 < n * d {
                gauss[i + 1] = r * th.sin();
            }
            i += 2;
        }
        let collapsed = vec![0.0_f64; n * d];
        let s_gauss = epps_pulley_sigreg_cpu(&gauss, n, d, 64, 17, 3.0, 42).unwrap();
        let s_coll = epps_pulley_sigreg_cpu(&collapsed, n, d, 64, 17, 3.0, 42).unwrap();
        assert!(
            s_gauss < 3.0,
            "standard Gaussian SIGReg should be small, got {s_gauss}"
        );
        assert!(
            s_coll > 100.0,
            "collapsed SIGReg should be huge, got {s_coll}"
        );
    }

    #[test]
    fn test_static_distill_recovers_linear_teacher_embeddings() {
        let offsets = OffsetBuffer::new(vec![0i32, 3, 6, 9].into());
        let val_arr: ArrayRef = Arc::new(Int32Array::from(vec![
            101, 2, 102, 101, 3, 102, 101, 4, 102,
        ]));
        let item_i32 = Arc::new(Field::new("item", DataType::Int32, false));
        let list = ListArray::new(item_i32.clone(), offsets, val_arr, None);
        let csr_schema = Arc::new(Schema::new(vec![Field::new(
            "tokens",
            DataType::List(item_i32),
            false,
        )]));
        let csr_ipc = write_ipc_batch(
            &RecordBatch::try_new(csr_schema, vec![Arc::new(list) as ArrayRef]).unwrap(),
        )
        .unwrap();

        let y = vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let item_f32 = Arc::new(Field::new("item", DataType::Float32, false));
        let fsl_y = FixedSizeListArray::try_new(
            item_f32.clone(),
            3,
            Arc::new(Float32Array::from(y.clone())) as ArrayRef,
            None,
        )
        .unwrap();
        let tgt_schema = Arc::new(Schema::new(vec![Field::new(
            "embeddings",
            DataType::FixedSizeList(item_f32, 3),
            false,
        )]));
        let tgt_ipc = write_ipc_batch(
            &RecordBatch::try_new(tgt_schema, vec![Arc::new(fsl_y) as ArrayRef]).unwrap(),
        )
        .unwrap();

        let table_ipc =
            platonic_static_distill_ipc(&csr_ipc, &tgt_ipc, 8, 0, true, 1e-3, 30).unwrap();
        let pred_ipc =
            platonic_static_encode_ipc(&csr_ipc, &table_ipc, &[], 8, 0, true, false).unwrap();
        let (pred, n, d) =
            extract_fsl_f32(&read_ipc_batches(&pred_ipc).unwrap(), "embedding").unwrap();
        assert_eq!((n, d), (3, 3));
        for i in 0..9 {
            assert!(
                (pred[i] - y[i]).abs() < 1e-2,
                "idx {i}: {} vs {}",
                pred[i],
                y[i]
            );
        }
    }

    #[test]
    fn test_platonic_ffi_safety_overflow_nulls_and_ignore_tokens() {
        // Helper to build a tiny valid CSR IPC stream with optional metadata
        let make_csr = |seqs: &[&[i32]], meta: Option<(&str, &str)>| -> Vec<u8> {
            let mut offs = vec![0i32];
            let mut vals = Vec::new();
            for s in seqs {
                vals.extend_from_slice(s);
                offs.push(vals.len() as i32);
            }
            let item_i32 = Arc::new(Field::new("item", DataType::Int32, false));
            let list = ListArray::new(
                item_i32.clone(),
                OffsetBuffer::new(offs.into()),
                Arc::new(Int32Array::from(vals)) as ArrayRef,
                None,
            );
            let mut schema =
                Schema::new(vec![Field::new("tokens", DataType::List(item_i32), false)]);
            if let Some((k, v)) = meta {
                let mut m = HashMap::new();
                m.insert(k.to_string(), v.to_string());
                schema = schema.with_metadata(m);
            }
            let batch =
                RecordBatch::try_new(Arc::new(schema), vec![Arc::new(list) as ArrayRef]).unwrap();
            write_ipc_batch(&batch).unwrap()
        };

        // 1. Default encoding preserves tokens 101 and 102 (no hardcoded BERT stripping),
        //    while jcube.ignore_token_ids="101,102" strips them on request.
        let vocab = 128usize;
        let mut w_flat = vec![0.0_f32; vocab * 2];
        w_flat[101 * 2] = 1.0;
        w_flat[102 * 2 + 1] = 1.0;
        let item_f32 = Arc::new(Field::new("item", DataType::Float32, false));
        let fsl = FixedSizeListArray::try_new(
            item_f32.clone(),
            2,
            Arc::new(Float32Array::from(w_flat)) as ArrayRef,
            None,
        )
        .unwrap();
        let tab_schema = Arc::new(Schema::new(vec![Field::new(
            "token_weights",
            DataType::FixedSizeList(item_f32.clone(), 2),
            false,
        )]));
        let tab_ipc = write_ipc_batch(
            &RecordBatch::try_new(tab_schema, vec![Arc::new(fsl) as ArrayRef]).unwrap(),
        )
        .unwrap();

        let csr_keep = make_csr(&[&[101, 102]], None);
        let out_keep =
            platonic_static_encode_ipc(&csr_keep, &tab_ipc, &[], vocab, 0, true, false).unwrap();
        let (emb_keep, n, d) =
            extract_fsl_f32(&read_ipc_batches(&out_keep).unwrap(), "embedding").unwrap();
        assert_eq!((n, d), (1, 2));
        assert!((emb_keep[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((emb_keep[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);

        let csr_ignore = make_csr(&[&[101, 102]], Some(("jcube.ignore_token_ids", "101,102")));
        let out_ignore =
            platonic_static_encode_ipc(&csr_ignore, &tab_ipc, &[], vocab, 0, true, false).unwrap();
        let (emb_ignore, _, _) =
            extract_fsl_f32(&read_ipc_batches(&out_ignore).unwrap(), "embedding").unwrap();
        assert!(emb_ignore[0].abs() < 1e-6 && emb_ignore[1].abs() < 1e-6);

        // 2. Checked addition rejects vocab_size = usize::MAX, bigram_buckets = 2 (no wraparound)
        assert!(
            platonic_static_encode_ipc(&csr_keep, &tab_ipc, &[], usize::MAX, 2, true, false)
                .is_err()
        );

        // 3. C-ABI fails closed on (null, non-zero nl_len) and oversized lengths > isize::MAX
        let bad_nl = unsafe {
            jcube_platonic_static_encode_ipc(
                csr_keep.as_ptr(),
                csr_keep.len(),
                tab_ipc.as_ptr(),
                tab_ipc.len(),
                std::ptr::null(),
                16,
                vocab,
                0,
                1,
                0,
            )
        };
        assert_ne!(bad_nl.status, 0);
        crate::jcube_ipc_free_buffer(bad_nl);

        let bad_len = unsafe {
            jcube_platonic_spectral_fit_ipc(csr_keep.as_ptr(), (isize::MAX as usize) + 1, 2, 1e-4)
        };
        assert_ne!(bad_len.status, 0);
        crate::jcube_ipc_free_buffer(bad_len);

        let bad_sig_len = unsafe {
            jcube_platonic_epps_pulley_sigreg_ipc(
                csr_keep.as_ptr(),
                (isize::MAX as usize) + 1,
                16,
                17,
                3.0,
                42,
            )
        };
        assert_ne!(bad_sig_len.status, 0);
        crate::jcube_ipc_free_buffer(bad_sig_len);

        // 4. Epps-Pulley SIGReg rejects wraparound / oversized num_directions and num_knots
        let pts = vec![0.0_f64; 32]; // 2 x 16
        assert!(epps_pulley_sigreg_cpu(&pts, 2, 16, usize::MAX, 17, 3.0, 42).is_err());
        assert!(epps_pulley_sigreg_cpu(&pts, 2, 16, 1usize << 60, 17, 3.0, 42).is_err());
        assert!(epps_pulley_sigreg_cpu(&pts, 2, 16, 16, MAX_SIGREG_KNOTS + 1, 3.0, 42).is_err());

        // 5. nl_ipc rejects d_out == 0 and null entries
        let nl_zero_schema = Arc::new(Schema::new(vec![
            Field::new("rows", DataType::Int32, true),
            Field::new("cols", DataType::Int32, true),
            Field::new(
                "values",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                true,
            ),
        ]));
        let list_zero = ListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            OffsetBuffer::new(vec![0i32, 4, 6, 6].into()),
            Arc::new(Float32Array::from(vec![0.1, 0.2, 0.3, 0.4, 0.0, 0.0])) as ArrayRef,
            None,
        );
        let nl_zero_ipc = write_ipc_batch(
            &RecordBatch::try_new(
                nl_zero_schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![Some(2), Some(1), Some(4)])) as ArrayRef,
                    Arc::new(Int32Array::from(vec![Some(2), Some(2), Some(0)])) as ArrayRef,
                    Arc::new(list_zero) as ArrayRef,
                ],
            )
            .unwrap(),
        )
        .unwrap();
        assert!(platonic_static_encode_ipc(
            &csr_keep,
            &tab_ipc,
            &nl_zero_ipc,
            vocab,
            0,
            true,
            false
        )
        .is_err());

        let list_null = ListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            OffsetBuffer::new(vec![0i32, 4, 6, 10].into()),
            Arc::new(Float32Array::from(vec![
                Some(0.1),
                None,
                Some(0.3),
                Some(0.4),
                Some(0.0),
                Some(0.0),
                Some(0.1),
                Some(0.2),
                Some(0.3),
                Some(0.4),
            ])) as ArrayRef,
            None,
        );
        let nl_null_ipc = write_ipc_batch(
            &RecordBatch::try_new(
                nl_zero_schema,
                vec![
                    Arc::new(Int32Array::from(vec![Some(2), Some(1), Some(4)])) as ArrayRef,
                    Arc::new(Int32Array::from(vec![Some(2), Some(2), Some(1)])) as ArrayRef,
                    Arc::new(list_null) as ArrayRef,
                ],
            )
            .unwrap(),
        )
        .unwrap();
        assert!(platonic_static_encode_ipc(
            &csr_keep,
            &tab_ipc,
            &nl_null_ipc,
            vocab,
            0,
            true,
            false
        )
        .is_err());

        // 6. Float64 -> Float32 overflow (> f32::MAX) rejected by extract_fsl_f32 & extract_optional_f32_col
        let item_f64 = Arc::new(Field::new("item", DataType::Float64, false));
        let fsl_ovf = FixedSizeListArray::try_new(
            item_f64.clone(),
            2,
            Arc::new(Float64Array::from(vec![1e39_f64, 0.0, 0.0, 0.0])) as ArrayRef,
            None,
        )
        .unwrap();
        let ovf_schema = Arc::new(Schema::new(vec![Field::new(
            "token_weights",
            DataType::FixedSizeList(item_f64, 2),
            false,
        )]));
        let ovf_batch =
            RecordBatch::try_new(ovf_schema, vec![Arc::new(fsl_ovf) as ArrayRef]).unwrap();
        assert!(extract_fsl_f32(&[ovf_batch], "token_weights").is_err());

        let idf_ovf_schema = Arc::new(Schema::new(vec![Field::new(
            "idf",
            DataType::Float64,
            false,
        )]));
        let idf_ovf_batch = RecordBatch::try_new(
            idf_ovf_schema,
            vec![Arc::new(Float64Array::from(vec![1.0_f64, 1e39_f64])) as ArrayRef],
        )
        .unwrap();
        assert!(extract_optional_f32_col(&[idf_ovf_batch], "idf").is_err());
    }
}
