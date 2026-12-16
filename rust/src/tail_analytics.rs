//! Pure-Rust Taleb SCFT + EVT tail analytics and Arrow column signature kernels.
//!
//! Zero PyTorch, SciPy, or DuckDB required. Implements:
//! - Grimshaw profile-likelihood Generalized Pareto Distribution (GPD) MLE
//! - Hill tail index estimator at standard quantiles (0.90, 0.95, 0.975, 0.99)
//! - Maximum-to-sum moment ratios R_n(p) for p = 1..4
//! - Taleb kappa(n0=1, n) and equivalent Gaussian sample size N_eq
//! - Full 1D tail profile (`jcube_tail_profile`) with small-sample & negative-xi guards
//! - EVT score calibration (`jcube_evt_calibrate`) and causal rolling/burst-SPOT EVT (`jcube_rolling_evt_calibrate`)
//! - 12-feature Atlas binder column signature (`jcube_column_signature`) over any Arrow array

use std::collections::{HashSet, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal128Array,
    Decimal256Array, DurationMicrosecondArray, DurationMillisecondArray, DurationNanosecondArray,
    DurationSecondArray, FixedSizeBinaryArray, Float32Array, Float64Array, Int16Array, Int32Array,
    Int64Array, Int8Array, LargeBinaryArray, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, Time32MillisecondArray, Time32SecondArray, Time64MicrosecondArray,
    Time64NanosecondArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt16Array, UInt32Array, UInt64Array,
    UInt8Array,
};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use rayon::prelude::*;

use crate::{read_ipc_batches, IpcBuffer};

#[derive(Clone, Debug)]
pub struct GpdFit {
    pub threshold: f64,
    pub xi: f64,
    pub sigma: f64,
    pub tail_fraction: f64,
    pub n_exceedances: usize,
}

#[derive(Clone, Debug)]
pub struct HillPoint {
    pub quantile: f64,
    pub threshold: f64,
    pub k: usize,
    pub alpha: f64,
}

#[derive(Clone, Debug)]
pub struct TailProfileOut {
    pub n: usize,
    pub median: f64,
    pub mean: f64,
    pub iqr: f64,
    pub p95: f64,
    pub p99: f64,
    pub max_val: f64,
    pub top1_share: f64,
    pub top10_share: f64,
    pub max_to_sum: [f64; 4],
    pub kappa_100: f64,
    pub equiv_gauss_n30: f64,
    pub hills: Vec<HillPoint>,
    pub gpd: GpdFit,
    pub regime_code: i32,
}

pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    let v_lo = sorted[lo];
    let v_hi = sorted[hi];
    if lo == hi || v_lo == v_hi {
        return v_lo;
    }
    let frac = pos - (lo as f64);
    v_lo + frac * (v_hi - v_lo)
}

/// Pure-Rust Grimshaw-style profile-likelihood GPD MLE (matches `fit_gpd_mle` in Python,
/// with Smith 1985 `xi <= -0.95` boundary-pole guard per `INV-004`).
pub fn fit_gpd_mle_rs(exceedances: &[f64], threshold: f64, tail_fraction: f64) -> GpdFit {
    let mut y: Vec<f64> = exceedances
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let n = y.len();
    if n < 5 {
        let mean_y = if n > 0 {
            (y.iter().sum::<f64>() / (n as f64)).max(1e-6)
        } else {
            1.0
        };
        return GpdFit {
            threshold,
            xi: 0.0,
            sigma: mean_y,
            tail_fraction,
            n_exceedances: n,
        };
    }

    y.sort_unstable_by(f64::total_cmp);
    let y_max = (*y.last().unwrap()).max(1e-12);
    let med_y = quantile_sorted(&y, 0.5).max(1e-9);
    let nf = n as f64;
    let y_mean = (y.iter().map(|&v| v / nf).sum::<f64>()).max(1e-12);
    let zero_tol = 1e-12 / y_max.max(1.0);

    let profile_ll = |theta: f64| -> (f64, f64, f64) {
        if theta.abs() < zero_tol {
            return (-nf * (y_mean.ln() + 1.0), 0.0, y_mean);
        }
        let mut sum_log = 0.0_f64;
        for &yi in &y {
            let arg = 1.0 + theta * yi;
            if arg <= 1e-12 {
                return (f64::NEG_INFINITY, 0.0, y_mean);
            }
            sum_log += arg.ln();
        }
        let xi_hat = sum_log / nf;
        let sigma_hat = xi_hat / theta;
        if !xi_hat.is_finite() || !sigma_hat.is_finite() || sigma_hat <= 1e-12 || xi_hat <= -0.95 {
            return (f64::NEG_INFINITY, xi_hat, sigma_hat.max(1e-12));
        }
        let ll = -nf * sigma_hat.ln() - nf * (1.0 + xi_hat);
        if ll.is_finite() {
            (ll, xi_hat, sigma_hat)
        } else {
            (f64::NEG_INFINITY, xi_hat, sigma_hat)
        }
    };

    // Match Python fit_gpd_mle grid: 64 log-spaced negative + 0.0 + 96 log-spaced positive = 161 points.
    let mut grid = Vec::with_capacity(161);
    let neg_lo = 1e-6 / y_max;
    let neg_hi = 0.95 / y_max;
    let neg_ratio = neg_hi / neg_lo;
    for i in (0..64usize).rev() {
        let v = if i == 0 {
            neg_lo
        } else if i == 63 {
            neg_hi
        } else {
            neg_lo * neg_ratio.powf((i as f64) / 63.0)
        };
        grid.push(-v);
    }
    grid.push(0.0);
    let pos_lo = 1e-6 / med_y;
    let pos_hi = 100.0 / med_y;
    let pos_ratio = pos_hi / pos_lo;
    for i in 0..96usize {
        let v = if i == 0 {
            pos_lo
        } else if i == 95 {
            pos_hi
        } else {
            pos_lo * pos_ratio.powf((i as f64) / 95.0)
        };
        grid.push(v);
    }

    let mut best_idx = 0usize;
    let mut best_ll = f64::NEG_INFINITY;
    for (idx, &th) in grid.iter().enumerate() {
        let (ll_val, _, _) = profile_ll(th);
        if ll_val > best_ll {
            best_ll = ll_val;
            best_idx = idx;
        }
    }

    let mut lo = grid[best_idx.saturating_sub(1)];
    let mut hi = grid[(best_idx + 1).min(grid.len() - 1)];
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = profile_ll(c).0;
    let mut fd = profile_ll(d).0;
    for _ in 0..40 {
        if fc < fd {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = profile_ll(d).0;
        } else {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = profile_ll(c).0;
        }
    }

    let best_theta = 0.5 * (lo + hi);
    let (ll_opt, mut xi_opt, mut sigma_opt) = profile_ll(best_theta);
    if best_ll > ll_opt {
        let (_, xi_g, sigma_g) = profile_ll(grid[best_idx]);
        xi_opt = xi_g;
        sigma_opt = sigma_g;
    }

    GpdFit {
        threshold,
        xi: xi_opt,
        sigma: sigma_opt.max(1e-9),
        tail_fraction,
        n_exceedances: n,
    }
}

pub fn hill_estimates_rs(sorted_pos: &[f64]) -> Vec<HillPoint> {
    let n = sorted_pos.len();
    let quantiles = [0.90_f64, 0.95, 0.975, 0.99];
    let mut out = Vec::with_capacity(quantiles.len());
    for &q in &quantiles {
        let k = (((1.0 - q) * (n as f64)).round() as usize).clamp(2, n.saturating_sub(1).max(2));
        if k >= n {
            continue;
        }
        let u = sorted_pos[n - k - 1];
        if u <= 0.0 {
            continue;
        }
        let mut sum_log = 0.0_f64;
        for &v in &sorted_pos[n - k..] {
            sum_log += (v / u).ln();
        }
        let mean_log = sum_log / (k as f64);
        let alpha = if mean_log > 1e-12 {
            (1.0 / mean_log).min(50.0)
        } else {
            50.0
        };
        out.push(HillPoint {
            quantile: q,
            threshold: u,
            k,
            alpha,
        });
    }
    out
}

pub fn max_to_sum_rs(sorted_pos: &[f64]) -> [f64; 4] {
    let mut out = [0.0_f64; 4];
    if sorted_pos.is_empty() {
        return out;
    }
    let max_v = *sorted_pos.last().unwrap();
    if max_v <= 0.0 {
        return out;
    }
    for (idx, p) in (1..=4).enumerate() {
        // Compute (max / v)^(-p) = (v / max)^p to prevent overflow
        let denom: f64 = sorted_pos.iter().map(|&v| (v / max_v).powi(p)).sum();
        out[idx] = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    }
    out
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

pub fn taleb_kappa_rs(pos: &[f64], kappa_n: usize, seed: u64) -> f64 {
    let m = pos.len();
    if m < 4 {
        return 0.0;
    }
    let n_eff = kappa_n.max(2).min(m);
    let mean1 = pos.iter().sum::<f64>() / (m as f64);
    let mad1 = pos.iter().map(|&v| (v - mean1).abs()).sum::<f64>() / (m as f64);
    if mad1 <= 1e-12 {
        return 0.0;
    }
    let draws = 256usize;
    let mut rng = SplitMix64(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut sum_draws = Vec::with_capacity(draws);
    for _ in 0..draws {
        let mut s = 0.0_f64;
        for _ in 0..n_eff {
            s += pos[rng.next_usize(m)];
        }
        sum_draws.push(s);
    }
    let mean_n = sum_draws.iter().sum::<f64>() / (draws as f64);
    let mad_n = sum_draws.iter().map(|&s| (s - mean_n).abs()).sum::<f64>() / (draws as f64);
    if mad_n <= 1e-12 {
        return 0.0;
    }
    let ratio = (mad_n / mad1).ln() / (n_eff as f64).ln();
    let kappa = 2.0 - (2.0_f64.ln() / (2.0_f64.ln() * ratio).max(1e-9)).min(100.0);
    // Standard Taleb kappa formula: 2 - (log(n) - log(n0)) / log(M_n / M_n0)
    let log_ratio = (mad_n / mad1).ln();
    if log_ratio <= 1e-12 {
        let _ = kappa;
        return 0.0;
    }
    (2.0 - (n_eff as f64).ln() / log_ratio).clamp(-1.0, 1.0)
}

pub fn equivalent_gaussian_n_rs(kappa: f64, n0: usize) -> f64 {
    if kappa >= 0.999 {
        return f64::INFINITY;
    }
    if kappa <= 0.0 {
        return n0 as f64;
    }
    (n0 as f64).powf(1.0 / (1.0 - kappa)).min(1e12)
}

pub fn compute_tail_profile_rs(
    values: &[f64],
    gpd_quantile: f64,
    kappa_n: usize,
    min_tail_exceedances: usize,
    seed: u64,
) -> Result<TailProfileOut, String> {
    let mut pos: Vec<f64> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let n = pos.len();
    if n < 30 {
        return Err("At least 30 positive observations are required for tail_profile".into());
    }
    pos.sort_by(|a, b| a.total_cmp(b));

    let total: f64 = pos.iter().sum::<f64>().max(1e-12);
    let top1_idx = ((0.99 * (n as f64)) as usize).min(n - 1);
    let top10_idx = ((0.90 * (n as f64)) as usize).min(n - 1);
    let top1_share = pos[top1_idx..].iter().sum::<f64>() / total;
    let top10_share = pos[top10_idx..].iter().sum::<f64>() / total;

    let hills = hill_estimates_rs(&pos);
    let u_gpd = quantile_sorted(&pos, gpd_quantile);
    let exc: Vec<f64> = pos
        .iter()
        .copied()
        .filter(|&v| v > u_gpd)
        .map(|v| v - u_gpd)
        .collect();
    let raw_exceedances = exc.len();
    let gpd = fit_gpd_mle_rs(&exc, u_gpd, 1.0 - gpd_quantile);
    let kap = taleb_kappa_rs(&pos, kappa_n, seed);
    let n_eq = equivalent_gaussian_n_rs(kap, 30);
    let r_ratios = max_to_sum_rs(&pos);

    let hill_95_alpha = hills
        .iter()
        .find(|h| (h.quantile - 0.95).abs() < 1e-6)
        .or_else(|| hills.last())
        .map(|h| h.alpha)
        .unwrap_or(50.0);

    // Regime codes:
    // 0 = insufficient_tail_sample
    // 1 = extremistan_infinite_mean
    // 2 = extremistan_infinite_variance
    // 3 = subexponential_fat_tail
    // 4 = bounded_concentrated_tail
    // 5 = mediocristan_thin_tail
    let regime_code = if raw_exceedances < min_tail_exceedances {
        0
    } else if gpd.xi < 0.0 {
        if kap > 0.15 || hill_95_alpha <= 4.0 {
            4
        } else {
            5
        }
    } else if hill_95_alpha <= 1.0 && gpd.xi >= 1.0 {
        1
    } else if hill_95_alpha <= 2.0 && gpd.xi >= 0.5 {
        2
    } else if hill_95_alpha <= 4.0 || gpd.xi > 0.25 || kap > 0.15 {
        3
    } else {
        5
    };

    Ok(TailProfileOut {
        n,
        median: quantile_sorted(&pos, 0.5),
        mean: total / (n as f64),
        iqr: quantile_sorted(&pos, 0.75) - quantile_sorted(&pos, 0.25),
        p95: quantile_sorted(&pos, 0.95),
        p99: quantile_sorted(&pos, 0.99),
        max_val: *pos.last().unwrap(),
        top1_share,
        top10_share,
        max_to_sum: r_ratios,
        kappa_100: kap,
        equiv_gauss_n30: n_eq,
        hills,
        gpd,
        regime_code,
    })
}

fn slog(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    v.signum() * v.abs().ln_1p()
}

pub fn compute_column_signature_arrays(cols: &[&dyn Array], seed: u64) -> [f64; 12] {
    let mut sig = [0.0_f64; 12];
    if cols.is_empty() {
        return sig;
    }

    let mut total_rows: usize = 0;
    let mut null_rows: usize = 0;
    let mut is_numeric = false;
    let mut numeric_vals: Vec<f64> = Vec::new();
    let mut distinct_bits: HashSet<u64> = HashSet::new();
    let mut distinct_strs: HashSet<String> = HashSet::new();
    let mut distinct_bytes: HashSet<Vec<u8>> = HashSet::new();

    for &col in cols {
        total_rows += col.len();
        null_rows += col.null_count();
        match col.data_type() {
            DataType::Float64 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<Float64Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i);
                        if v.is_finite() {
                            numeric_vals.push(v);
                            distinct_bits.insert(v.to_bits());
                        }
                    }
                }
            }
            DataType::Float32 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<Float32Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        if v.is_finite() {
                            numeric_vals.push(v);
                            distinct_bits.insert(v.to_bits());
                        }
                    }
                }
            }
            DataType::Int64 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<Int64Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::Int32 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<Int32Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::Int16 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<Int16Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::Int8 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<Int8Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::UInt64 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<UInt64Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::UInt32 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<UInt32Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::UInt16 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<UInt16Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::UInt8 => {
                is_numeric = true;
                let a = col.as_any().downcast_ref::<UInt8Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let v = a.value(i) as f64;
                        numeric_vals.push(v);
                        distinct_bits.insert(v.to_bits());
                    }
                }
            }
            DataType::Decimal128(_, scale) => {
                is_numeric = true;
                let factor = 10.0_f64.powi(-(*scale as i32));
                let a = col.as_any().downcast_ref::<Decimal128Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let raw = a.value(i);
                        let v = (raw as f64) * factor;
                        numeric_vals.push(v);
                        distinct_bytes.insert(raw.to_le_bytes().to_vec());
                    }
                }
            }
            DataType::Decimal256(_, scale) => {
                is_numeric = true;
                let factor = 10.0_f64.powi(-(*scale as i32));
                let a = col.as_any().downcast_ref::<Decimal256Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        let raw = a.value(i);
                        distinct_bytes.insert(raw.to_le_bytes().to_vec());
                        if let Ok(parsed) = raw.to_string().parse::<f64>() {
                            let v = parsed * factor;
                            if v.is_finite() {
                                numeric_vals.push(v);
                            }
                        }
                    }
                }
            }
            DataType::Date32 => {
                let a = col.as_any().downcast_ref::<Date32Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_bits.insert(a.value(i) as u64);
                    }
                }
            }
            DataType::Date64 => {
                let a = col.as_any().downcast_ref::<Date64Array>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_bits.insert(a.value(i) as u64);
                    }
                }
            }
            DataType::Timestamp(unit, _) => match unit {
                TimeUnit::Second => {
                    let a = col.as_any().downcast_ref::<TimestampSecondArray>().unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Millisecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<TimestampMillisecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Microsecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<TimestampMicrosecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Nanosecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<TimestampNanosecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
            },
            DataType::Time32(unit) => match unit {
                TimeUnit::Second => {
                    let a = col.as_any().downcast_ref::<Time32SecondArray>().unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Millisecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<Time32MillisecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                _ => {}
            },
            DataType::Time64(unit) => match unit {
                TimeUnit::Microsecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<Time64MicrosecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Nanosecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<Time64NanosecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                _ => {}
            },
            DataType::Duration(unit) => match unit {
                TimeUnit::Second => {
                    let a = col.as_any().downcast_ref::<DurationSecondArray>().unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Millisecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<DurationMillisecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Microsecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<DurationMicrosecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
                TimeUnit::Nanosecond => {
                    let a = col
                        .as_any()
                        .downcast_ref::<DurationNanosecondArray>()
                        .unwrap();
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            distinct_bits.insert(a.value(i) as u64);
                        }
                    }
                }
            },
            DataType::Utf8 => {
                let a = col.as_any().downcast_ref::<StringArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_strs.insert(a.value(i).to_string());
                    }
                }
            }
            DataType::LargeUtf8 => {
                let a = col.as_any().downcast_ref::<LargeStringArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_strs.insert(a.value(i).to_string());
                    }
                }
            }
            DataType::Utf8View => {
                let a = col.as_any().downcast_ref::<StringViewArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_strs.insert(a.value(i).to_string());
                    }
                }
            }
            DataType::Binary => {
                let a = col.as_any().downcast_ref::<BinaryArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_bytes.insert(a.value(i).to_vec());
                    }
                }
            }
            DataType::LargeBinary => {
                let a = col.as_any().downcast_ref::<LargeBinaryArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_bytes.insert(a.value(i).to_vec());
                    }
                }
            }
            DataType::BinaryView => {
                let a = col.as_any().downcast_ref::<BinaryViewArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_bytes.insert(a.value(i).to_vec());
                    }
                }
            }
            DataType::FixedSizeBinary(_) => {
                let a = col.as_any().downcast_ref::<FixedSizeBinaryArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_bytes.insert(a.value(i).to_vec());
                    }
                }
            }
            DataType::Boolean => {
                let a = col.as_any().downcast_ref::<BooleanArray>().unwrap();
                for i in 0..a.len() {
                    if !a.is_null(i) {
                        distinct_bits.insert(if a.value(i) { 1 } else { 0 });
                    }
                }
            }
            _ => {}
        }
    }

    if total_rows == 0 {
        return sig;
    }
    let nf = total_rows as f64;
    let distinct = if !distinct_strs.is_empty() {
        distinct_strs.len()
    } else if !distinct_bytes.is_empty() {
        distinct_bytes.len()
    } else {
        distinct_bits.len()
    };
    sig[0] = (null_rows as f64) / nf;
    sig[1] = (distinct as f64) / nf;

    if is_numeric {
        sig[2] = 1.0;
        if !numeric_vals.is_empty() {
            let min_v = numeric_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = numeric_vals
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mean_v = numeric_vals.iter().sum::<f64>() / (numeric_vals.len() as f64);
            sig[3] = slog(min_v);
            sig[4] = slog(max_v);
            sig[5] = slog(mean_v);
            if let Ok(tp) = compute_tail_profile_rs(&numeric_vals, 0.95, 100, 20, seed) {
                sig[6] = 1.0;
                sig[7] = tp.kappa_100;
                sig[8] = tp.hills.first().map(|h| h.alpha).unwrap_or(0.0);
                sig[9] = tp.gpd.xi;
                sig[10] = tp.top1_share;
                sig[11] = tp.max_to_sum.iter().sum::<f64>() / 4.0;
            }
        }
    }

    for v in &mut sig {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    sig
}

fn column_signature_ipc(input: &[u8], seed: u64) -> Result<Vec<u8>, String> {
    let (_, batches) = read_ipc_batches(input)?;
    if batches.is_empty() || batches[0].num_columns() == 0 {
        return encode_f64_vec(vec![0.0_f64; 12]);
    }
    let cols: Vec<&dyn Array> = batches.iter().map(|b| b.column(0).as_ref()).collect();
    encode_f64_vec(compute_column_signature_arrays(&cols, seed).to_vec())
}

fn table_column_signatures_ipc(input: &[u8], seed: u64) -> Result<Vec<u8>, String> {
    let (schema, batches) = read_ipc_batches(input)?;
    let n_cols = schema.fields().len();
    if n_cols == 0 || batches.is_empty() {
        return encode_f64_vec(Vec::new());
    }
    let per_col: Vec<[f64; 12]> = (0..n_cols)
        .into_par_iter()
        .map(|c| {
            let cols: Vec<&dyn Array> = batches.iter().map(|b| b.column(c).as_ref()).collect();
            compute_column_signature_arrays(&cols, seed)
        })
        .collect();
    let mut flat = Vec::with_capacity(n_cols * 12);
    for sig in per_col {
        flat.extend_from_slice(&sig);
    }
    encode_f64_vec(flat)
}

pub type EvtCalibration = (f64, f64, f64, [f64; 4], Vec<f64>, Vec<f64>);

pub fn evt_calibrate_rs(
    cal_scores: &[f64],
    test_scores: &[f64],
    threshold_quantile: f64,
) -> Result<EvtCalibration, String> {
    let mut finite_cal: Vec<f64> = cal_scores
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if finite_cal.len() < 10 {
        return Err("At least 10 finite calibration scores required for EVT calibration".into());
    }
    finite_cal.sort_by(|a, b| a.total_cmp(b));
    let u = quantile_sorted(&finite_cal, threshold_quantile);
    let exc: Vec<f64> = finite_cal
        .iter()
        .copied()
        .filter(|&v| v > u)
        .map(|v| v - u)
        .collect();
    let tail_frac = (exc.len() as f64 / finite_cal.len() as f64).max(1e-6);
    let gpd = fit_gpd_mle_rs(&exc, u, tail_frac);
    let xi = gpd.xi;
    let sigma = gpd.sigma.max(1e-9);

    let survival = |s: f64| -> f64 {
        if !s.is_finite() {
            return 1.0;
        }
        if s <= u {
            let idx = finite_cal.partition_point(|&v| v < s);
            let emp_surv = 1.0 - (idx as f64) / (finite_cal.len() as f64);
            return emp_surv.clamp(tail_frac, 1.0);
        }
        let y = s - u;
        let cond = if xi.abs() < 1e-8 {
            (-y / sigma).exp()
        } else {
            let base = 1.0 + xi * y / sigma;
            if base <= 0.0 {
                1e-15
            } else {
                base.powf(-1.0 / xi)
            }
        };
        (tail_frac * cond).clamp(1e-15, 1.0)
    };

    let mut probs = Vec::with_capacity(test_scores.len());
    let mut bits = Vec::with_capacity(test_scores.len());
    for &s in test_scores {
        let p = survival(s);
        probs.push(p);
        bits.push(-p.log2());
    }

    let alphas = [0.10_f64, 0.05, 0.01, 0.001];
    let mut alarms = [u; 4];
    for (i, &alpha) in alphas.iter().enumerate() {
        let q_ratio = (tail_frac / alpha).max(1.0);
        alarms[i] = if xi.abs() < 1e-8 {
            u + sigma * q_ratio.ln()
        } else {
            u + (sigma / xi) * (q_ratio.powf(xi) - 1.0)
        };
    }
    Ok((u, xi, sigma, alarms, probs, bits))
}

/// Hard memory bound (`INV-014`) matching `rust/src/learning.rs` (`32_000_000` elements).
const MAX_ROLLING_EVT_ELEMENTS: usize = 32_000_000;

/// Configuration for causal rolling / burst-SPOT EVT score calibration (`INV-004`, `INV-007`).
#[derive(Clone, Debug)]
pub struct RollingEvtConfig {
    pub threshold_quantile: f64,
    pub window_size: usize,
    pub refit_stride: usize,
    pub alarm_alpha: f64,
    pub exclude_anomalies: bool,
    pub exclude_alpha: Option<f64>,
    pub min_consecutive_to_exclude: usize,
    pub winsorize_alpha: Option<f64>,
    pub max_consecutive_exclusions: Option<usize>,
}

impl Default for RollingEvtConfig {
    fn default() -> Self {
        Self {
            threshold_quantile: 0.95,
            window_size: 500,
            refit_stride: 64,
            alarm_alpha: 0.05,
            exclude_anomalies: false,
            exclude_alpha: None,
            min_consecutive_to_exclude: 1,
            winsorize_alpha: None,
            max_consecutive_exclusions: None,
        }
    }
}

impl RollingEvtConfig {
    /// Validated `HYP-012` burst-gated + winsorized SPOT preset.
    pub fn burst_spot(window_size: usize, refit_stride: usize) -> Self {
        Self {
            threshold_quantile: 0.95,
            window_size,
            refit_stride,
            alarm_alpha: 0.05,
            exclude_anomalies: true,
            exclude_alpha: Some(0.02),
            min_consecutive_to_exclude: 3,
            winsorize_alpha: Some(0.01),
            max_consecutive_exclusions: Some(window_size),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.window_size < 20 || self.window_size > MAX_ROLLING_EVT_ELEMENTS {
            return Err(format!(
                "window_size must lie in [20, {MAX_ROLLING_EVT_ELEMENTS}], got {}",
                self.window_size
            ));
        }
        if self.refit_stride < 1 {
            return Err("refit_stride must be at least 1".into());
        }
        if !self.threshold_quantile.is_finite() || !(0.5..1.0).contains(&self.threshold_quantile) {
            return Err("threshold_quantile must lie in [0.5, 1.0)".into());
        }
        if !self.alarm_alpha.is_finite() || self.alarm_alpha <= 0.0 || self.alarm_alpha > 1.0 {
            return Err("alarm_alpha must lie in (0.0, 1.0]".into());
        }
        if let Some(alpha) = self.exclude_alpha {
            if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
                return Err("exclude_alpha must lie in (0.0, 1.0]".into());
            }
        }
        if self.min_consecutive_to_exclude < 1 {
            return Err("min_consecutive_to_exclude must be at least 1".into());
        }
        if let Some(alpha) = self.winsorize_alpha {
            if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
                return Err("winsorize_alpha must lie in (0.0, 1.0]".into());
            }
        }
        if let Some(cap) = self.max_consecutive_exclusions {
            if cap < 1 {
                return Err("max_consecutive_exclusions must be at least 1".into());
            }
        }
        Ok(())
    }
}

fn fit_evt_window_rs(
    buf: &VecDeque<f64>,
    threshold_quantile: f64,
    sorted_out: &mut Vec<f64>,
    exc_scratch: &mut Vec<f64>,
) -> Result<(f64, f64, f64, f64), String> {
    if buf.len() < 20 {
        return Err("Need at least 20 finite warmup scores for rolling EVT calibration".into());
    }
    sorted_out.clear();
    sorted_out.extend(buf.iter().copied());
    sorted_out.sort_unstable_by(f64::total_cmp);
    let n = sorted_out.len();

    let mut u = quantile_sorted(sorted_out, threshold_quantile);
    let fill_exc = |sorted: &[f64], thresh: f64, exc: &mut Vec<f64>| {
        exc.clear();
        let start = sorted.partition_point(|&v| v <= thresh);
        exc.extend(sorted[start..].iter().map(|&v| v - thresh));
    };
    fill_exc(sorted_out, u, exc_scratch);
    if exc_scratch.len() < 5 {
        let back = 15usize.min(n / 2);
        u = sorted_out[n - back - 1];
        fill_exc(sorted_out, u, exc_scratch);
    }

    let nf = n as f64;
    let tail_frac = ((exc_scratch.len() as f64) / nf).max(1.0 / nf);
    if exc_scratch.len() < 5 {
        let sigma_fb = if !exc_scratch.is_empty() {
            exc_scratch.iter().sum::<f64>() / (exc_scratch.len() as f64)
        } else {
            let mean = sorted_out.iter().sum::<f64>() / nf;
            let var = sorted_out
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / nf;
            var.sqrt()
        }
        .max(1e-6);
        return Ok((u, 0.0, sigma_fb, tail_frac));
    }

    let gpd = fit_gpd_mle_rs(exc_scratch, u, tail_frac);
    Ok((u, gpd.xi, gpd.sigma.max(1e-9), tail_frac))
}

#[inline]
fn score_evt_scalar_rs(
    sorted_tr: &[f64],
    threshold: f64,
    xi: f64,
    sigma: f64,
    tail_frac: f64,
    s: f64,
) -> (f64, f64) {
    if !s.is_finite() {
        return (1.0, 0.0);
    }
    let p = if s <= threshold {
        let rank = sorted_tr.partition_point(|&v| v <= s);
        let emp_surv = 1.0 - (rank as f64) / ((sorted_tr.len() + 1) as f64);
        emp_surv.clamp(tail_frac, 1.0)
    } else {
        let y = s - threshold;
        let surv = if xi.abs() < 1e-6 {
            (-y / sigma).exp()
        } else {
            let inner = (1.0 + xi * y / sigma).max(1e-12);
            inner.powf(-1.0 / xi)
        };
        (tail_frac * surv).clamp(1e-12, 1.0)
    };
    let bits = -(p.max(1e-12)).log2();
    (p, bits)
}

#[inline]
fn evt_inv_prob_rs(
    sorted_tr: &[f64],
    threshold: f64,
    xi: f64,
    sigma: f64,
    tail_frac: f64,
    p_target: f64,
) -> f64 {
    if p_target >= tail_frac {
        return quantile_sorted(sorted_tr, 1.0 - p_target);
    }
    let ratio = (p_target / tail_frac.max(1e-12)).max(1e-12);
    if xi.abs() < 1e-6 {
        threshold - sigma * ratio.ln()
    } else {
        threshold + (sigma / xi) * (ratio.powf(-xi) - 1.0)
    }
}

/// Strictly causal rolling-window EVT calibration with optional burst-gated SPOT exclusion
/// and GPD-quantile Winsorization (`INV-004`, `INV-007`, `INV-014`).
pub fn rolling_evt_calibrate_rs(
    warmup_scores: &[f64],
    stream_scores: &[f64],
    cfg: &RollingEvtConfig,
) -> Result<EvtCalibration, String> {
    cfg.validate()?;
    let total_elems = warmup_scores.len().saturating_add(stream_scores.len());
    if total_elems > MAX_ROLLING_EVT_ELEMENTS {
        return Err(format!(
            "rolling EVT input exceeds MAX_ROLLING_EVT_ELEMENTS ({MAX_ROLLING_EVT_ELEMENTS})"
        ));
    }

    let init_cap = cfg.window_size.min(total_elems).max(20);
    let mut buf: VecDeque<f64> = VecDeque::with_capacity(init_cap);
    for &v in warmup_scores {
        if v.is_finite() {
            if buf.len() == cfg.window_size {
                buf.pop_front();
            }
            buf.push_back(v);
        }
    }
    if buf.len() < 20 {
        return Err("Need at least 20 finite warmup scores for rolling EVT calibration".into());
    }

    let mut sorted_tr: Vec<f64> = Vec::with_capacity(init_cap);
    let mut exc_scratch: Vec<f64> = Vec::with_capacity((init_cap / 4 + 16).min(init_cap));
    let mut u = 0.0_f64;
    let mut xi = 0.0_f64;
    let mut sigma = 1.0_f64;
    let mut tail_frac = 1.0 - cfg.threshold_quantile;
    let mut fitted = false;

    let mut steps_since_refit = cfg.refit_stride;
    let mut consecutive_anomalies: usize = 0;
    let mut consecutive_exclusions: usize = 0;
    let mut adaptation_remaining: usize = 0;
    let eff_alpha = cfg.exclude_alpha.unwrap_or(cfg.alarm_alpha);

    let mut probs = Vec::with_capacity(stream_scores.len());
    let mut bits = Vec::with_capacity(stream_scores.len());

    for &s_val in stream_scores {
        if !s_val.is_finite() {
            probs.push(1.0);
            bits.push(0.0);
            continue;
        }
        if !fitted || steps_since_refit >= cfg.refit_stride {
            let (fu, fxi, fsigma, ftf) = fit_evt_window_rs(
                &buf,
                cfg.threshold_quantile,
                &mut sorted_tr,
                &mut exc_scratch,
            )?;
            u = fu;
            xi = fxi;
            sigma = fsigma;
            tail_frac = ftf;
            fitted = true;
            steps_since_refit = 0;
        }

        let (p_val, b_val) = score_evt_scalar_rs(&sorted_tr, u, xi, sigma, tail_frac, s_val);
        probs.push(p_val);
        bits.push(b_val);

        let mut skip_push = false;
        let mut in_adaptation = false;
        if cfg.exclude_anomalies {
            if adaptation_remaining > 0 {
                in_adaptation = true;
                adaptation_remaining -= 1;
                consecutive_anomalies = 0;
                consecutive_exclusions = 0;
            } else if p_val <= eff_alpha {
                consecutive_anomalies = consecutive_anomalies.saturating_add(1);
                if consecutive_anomalies >= cfg.min_consecutive_to_exclude {
                    let under_cap = match cfg.max_consecutive_exclusions {
                        None => true,
                        Some(cap) => consecutive_exclusions < cap,
                    };
                    if under_cap {
                        skip_push = true;
                        consecutive_exclusions = consecutive_exclusions.saturating_add(1);
                    } else {
                        in_adaptation = true;
                        adaptation_remaining = cfg.window_size;
                        consecutive_anomalies = 0;
                        consecutive_exclusions = 0;
                    }
                }
            } else {
                consecutive_anomalies = 0;
                consecutive_exclusions = 0;
            }
        }

        if !skip_push {
            let mut push_val = s_val;
            if !in_adaptation {
                if let Some(w_alpha) = cfg.winsorize_alpha {
                    if p_val <= w_alpha {
                        let cap_val = evt_inv_prob_rs(&sorted_tr, u, xi, sigma, tail_frac, w_alpha);
                        push_val = push_val.min(cap_val);
                    }
                }
            }
            if buf.len() == cfg.window_size {
                buf.pop_front();
            }
            buf.push_back(push_val);
            steps_since_refit = steps_since_refit.saturating_add(1);
        }
    }

    if !fitted {
        let (fu, fxi, fsigma, ftf) = fit_evt_window_rs(
            &buf,
            cfg.threshold_quantile,
            &mut sorted_tr,
            &mut exc_scratch,
        )?;
        u = fu;
        xi = fxi;
        sigma = fsigma;
        tail_frac = ftf;
    }

    let alphas = [0.10_f64, 0.05, 0.01, 0.001];
    let mut alarms = [u; 4];
    for (i, &alpha) in alphas.iter().enumerate() {
        alarms[i] = evt_inv_prob_rs(&sorted_tr, u, xi, sigma, tail_frac, alpha);
    }
    Ok((u, xi, sigma, alarms, probs, bits))
}

fn extract_f64_ipc(ipc: &[u8], max_elems: usize) -> Result<Vec<f64>, String> {
    let (_, batches) = read_ipc_batches(ipc)?;
    let mut out = Vec::new();
    for b in &batches {
        if b.num_columns() == 0 {
            return Err("EVT calibrate expects at least 1 Float64/Float32 column".into());
        }
        if out.len().saturating_add(b.num_rows()) > max_elems {
            return Err(format!(
                "EVT IPC input exceeds MAX_ROLLING_EVT_ELEMENTS ({MAX_ROLLING_EVT_ELEMENTS})"
            ));
        }
        let col = b.column(0);
        if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            out.extend((0..a.len()).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) }));
        } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            out.extend((0..a.len()).map(|i| {
                if a.is_null(i) {
                    f64::NAN
                } else {
                    a.value(i) as f64
                }
            }));
        } else {
            return Err("EVT calibrate expects Float64/Float32 column".into());
        }
    }
    Ok(out)
}

fn rolling_evt_calibrate_ipc(
    warmup_ipc: &[u8],
    stream_ipc: &[u8],
    cfg: &RollingEvtConfig,
) -> Result<Vec<u8>, String> {
    cfg.validate()?;
    let warmup = extract_f64_ipc(warmup_ipc, MAX_ROLLING_EVT_ELEMENTS)?;
    let remaining = MAX_ROLLING_EVT_ELEMENTS.saturating_sub(warmup.len());
    let stream = extract_f64_ipc(stream_ipc, remaining)?;
    let (u, xi, sigma, alarms, probs, bits) = rolling_evt_calibrate_rs(&warmup, &stream, cfg)?;
    let m = probs.len();
    let mut packed = Vec::with_capacity(8 + 2 * m);
    packed.extend_from_slice(&[
        u, xi, sigma, alarms[0], alarms[1], alarms[2], alarms[3], m as f64,
    ]);
    packed.extend_from_slice(&probs);
    packed.extend_from_slice(&bits);
    encode_f64_vec(packed)
}

fn evt_calibrate_ipc(
    cal_ipc: &[u8],
    test_ipc: &[u8],
    threshold_quantile: f64,
) -> Result<Vec<u8>, String> {
    let extract = |ipc: &[u8]| -> Result<Vec<f64>, String> {
        let (_, batches) = read_ipc_batches(ipc)?;
        let mut out = Vec::new();
        for b in &batches {
            let col = b.column(0);
            if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
                out.extend((0..a.len()).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) }));
            } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
                out.extend((0..a.len()).map(|i| {
                    if a.is_null(i) {
                        f64::NAN
                    } else {
                        a.value(i) as f64
                    }
                }));
            } else {
                return Err("EVT calibrate expects Float64/Float32 column".into());
            }
        }
        Ok(out)
    };
    let cal = extract(cal_ipc)?;
    let test = extract(test_ipc)?;
    let (u, xi, sigma, alarms, probs, bits) = evt_calibrate_rs(&cal, &test, threshold_quantile)?;
    // Layout: [0..7] = u, xi, sigma, alarm_10, alarm_05, alarm_01, alarm_001
    //         [7]    = len(test)
    //         [8..8+m] = probs
    //         [8+m..8+2m] = bits
    let m = probs.len();
    let mut packed = Vec::with_capacity(8 + 2 * m);
    packed.extend_from_slice(&[
        u, xi, sigma, alarms[0], alarms[1], alarms[2], alarms[3], m as f64,
    ]);
    packed.extend_from_slice(&probs);
    packed.extend_from_slice(&bits);
    encode_f64_vec(packed)
}

fn tail_profile_ipc(
    input: &[u8],
    gpd_quantile: f64,
    kappa_n: usize,
    min_tail_exceedances: usize,
    seed: u64,
) -> Result<Vec<u8>, String> {
    let (_, batches) = read_ipc_batches(input)?;
    let mut vals: Vec<f64> = Vec::new();
    for batch in &batches {
        let col = batch.column(0);
        if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            for i in 0..a.len() {
                if !a.is_null(i) {
                    vals.push(a.value(i));
                }
            }
        } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            for i in 0..a.len() {
                if !a.is_null(i) {
                    vals.push(a.value(i) as f64);
                }
            }
        } else {
            return Err("jcube_tail_profile expects Float64 or Float32 column".into());
        }
    }
    let tp = compute_tail_profile_rs(&vals, gpd_quantile, kappa_n, min_tail_exceedances, seed)?;
    // Pack fixed-layout Float64 vector:
    // [0..16]: n, median, mean, iqr, p95, p99, max_val, top1_share, top10_share,
    //          r1, r2, r3, r4, kappa_100, equiv_gauss_n30, regime_code
    // [16..21]: gpd.threshold, gpd.xi, gpd.sigma, gpd.tail_fraction, gpd.n_exceedances
    // [21..]:   hill_count, then 4 floats per hill (quantile, threshold, k, alpha)
    let mut packed = Vec::with_capacity(22 + tp.hills.len() * 4);
    packed.extend_from_slice(&[
        tp.n as f64,
        tp.median,
        tp.mean,
        tp.iqr,
        tp.p95,
        tp.p99,
        tp.max_val,
        tp.top1_share,
        tp.top10_share,
        tp.max_to_sum[0],
        tp.max_to_sum[1],
        tp.max_to_sum[2],
        tp.max_to_sum[3],
        tp.kappa_100,
        tp.equiv_gauss_n30,
        tp.regime_code as f64,
        tp.gpd.threshold,
        tp.gpd.xi,
        tp.gpd.sigma,
        tp.gpd.tail_fraction,
        tp.gpd.n_exceedances as f64,
        tp.hills.len() as f64,
    ]);
    for h in &tp.hills {
        packed.extend_from_slice(&[h.quantile, h.threshold, h.k as f64, h.alpha]);
    }
    encode_f64_vec(packed)
}

fn encode_f64_vec(vals: Vec<f64>) -> Result<Vec<u8>, String> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Float64,
        false,
    )]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Float64Array::from(vals))])
        .map_err(|e| e.to_string())?;
    let mut output = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut output, &schema).map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
    }
    Ok(output)
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_column_signature(
    ipc_ptr: *const u8,
    ipc_len: usize,
    seed: u64,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if ipc_ptr.is_null() || ipc_len == 0 {
            return Err("empty Arrow IPC buffer".to_string());
        }
        let slice = unsafe { std::slice::from_raw_parts(ipc_ptr, ipc_len) };
        column_signature_ipc(slice, seed)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_column_signature".to_string()),
    }
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_table_column_signatures(
    ipc_ptr: *const u8,
    ipc_len: usize,
    seed: u64,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if ipc_ptr.is_null() || ipc_len == 0 {
            return Err("empty Arrow IPC buffer".to_string());
        }
        let slice = unsafe { std::slice::from_raw_parts(ipc_ptr, ipc_len) };
        table_column_signatures_ipc(slice, seed)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_table_column_signatures".to_string()),
    }
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_evt_calibrate(
    cal_ptr: *const u8,
    cal_len: usize,
    test_ptr: *const u8,
    test_len: usize,
    threshold_quantile: f64,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if cal_ptr.is_null() || cal_len == 0 || test_ptr.is_null() || test_len == 0 {
            return Err("empty Arrow IPC buffer".to_string());
        }
        let cal = unsafe { std::slice::from_raw_parts(cal_ptr, cal_len) };
        let test = unsafe { std::slice::from_raw_parts(test_ptr, test_len) };
        evt_calibrate_ipc(cal, test, threshold_quantile)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_evt_calibrate".to_string()),
    }
}

/// Causal rolling / burst-SPOT EVT calibration over Arrow IPC Float64/Float32 streams.
///
/// C-ABI sentinel conventions (validated fail-closed):
/// - `exclude_anomalies`: `0` = false, `1` = true (any other value returns an error).
/// - `exclude_alpha`: `0.0` = `None` (inherit `alarm_alpha`), else finite value in `(0.0, 1.0]`.
/// - `winsorize_alpha`: `0.0` = `None` (disabled), else finite value in `(0.0, 1.0]`.
/// - `max_consecutive_exclusions`: `0` = `None` (unbounded), else `>= 1`.
///
/// Packed Float64 Arrow IPC return layout (`values` column):
/// `[0..7] = u, xi, sigma, alarm_10, alarm_05, alarm_01, alarm_001`,
/// `[7] = m`, `[8..8+m] = exceedance_probs`, `[8+m..8+2*m] = surprise_bits`.
///
/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with `jcube_ipc_free_buffer`.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn jcube_rolling_evt_calibrate(
    warmup_ptr: *const u8,
    warmup_len: usize,
    stream_ptr: *const u8,
    stream_len: usize,
    threshold_quantile: f64,
    window_size: usize,
    refit_stride: usize,
    alarm_alpha: f64,
    exclude_anomalies: u32,
    exclude_alpha: f64,
    min_consecutive_to_exclude: usize,
    winsorize_alpha: f64,
    max_consecutive_exclusions: usize,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if warmup_ptr.is_null() || warmup_len == 0 || stream_ptr.is_null() || stream_len == 0 {
            return Err("empty Arrow IPC buffer".to_string());
        }
        let exclude_flag = match exclude_anomalies {
            0 => false,
            1 => true,
            other => {
                return Err(format!("exclude_anomalies must be 0 or 1, got {other}"));
            }
        };
        let opt_exclude_alpha = if exclude_alpha == 0.0 {
            None
        } else {
            Some(exclude_alpha)
        };
        let opt_winsorize_alpha = if winsorize_alpha == 0.0 {
            None
        } else {
            Some(winsorize_alpha)
        };
        let opt_max_ex = if max_consecutive_exclusions == 0 {
            None
        } else {
            Some(max_consecutive_exclusions)
        };
        let cfg = RollingEvtConfig {
            threshold_quantile,
            window_size,
            refit_stride,
            alarm_alpha,
            exclude_anomalies: exclude_flag,
            exclude_alpha: opt_exclude_alpha,
            min_consecutive_to_exclude,
            winsorize_alpha: opt_winsorize_alpha,
            max_consecutive_exclusions: opt_max_ex,
        };
        let warmup = unsafe { std::slice::from_raw_parts(warmup_ptr, warmup_len) };
        let stream = unsafe { std::slice::from_raw_parts(stream_ptr, stream_len) };
        rolling_evt_calibrate_ipc(warmup, stream, &cfg)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_rolling_evt_calibrate".to_string()),
    }
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_tail_profile(
    ipc_ptr: *const u8,
    ipc_len: usize,
    gpd_quantile: f64,
    kappa_n: usize,
    min_tail_exceedances: usize,
    seed: u64,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if ipc_ptr.is_null() || ipc_len == 0 {
            return Err("empty Arrow IPC buffer".to_string());
        }
        let slice = unsafe { std::slice::from_raw_parts(ipc_ptr, ipc_len) };
        tail_profile_ipc(slice, gpd_quantile, kappa_n, min_tail_exceedances, seed)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_tail_profile".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sample_and_bounded_tail_guards_match_spec() {
        let small: Vec<f64> = (1..=86).map(|i| (i as f64).powf(1.5)).collect();
        let tp_small = compute_tail_profile_rs(&small, 0.95, 100, 20, 42).unwrap();
        assert_eq!(tp_small.regime_code, 0); // insufficient_tail_sample

        // Monotonicity check: every sample size with < 20 exceedances above p95 must stay insufficient_tail_sample
        for n in [40usize, 41, 60, 100, 200, 381] {
            let v: Vec<f64> = (1..=n).map(|i| (i as f64).powf(1.5)).collect();
            let tp = compute_tail_profile_rs(&v, 0.95, 100, 20, 42).unwrap();
            assert_eq!(
                tp.regime_code, 0,
                "n={n} must stay insufficient_tail_sample"
            );
            assert!(
                tp.gpd.n_exceedances < 20,
                "n={n} exceedances={}",
                tp.gpd.n_exceedances
            );
        }

        // Bounded uniform(1, 100) of size 1000 -> negative xi, never infinite variance
        let bounded: Vec<f64> = (0..1000).map(|i| 1.0 + 99.0 * (i as f64) / 999.0).collect();
        let tp_bounded = compute_tail_profile_rs(&bounded, 0.95, 100, 20, 42).unwrap();
        assert!(tp_bounded.gpd.xi < 0.0);
        assert!(tp_bounded.regime_code == 4 || tp_bounded.regime_code == 5);
    }

    #[test]
    fn pareto_alpha_15_classified_as_infinite_variance() {
        // Exact Pareto(alpha=1.5) quantile grid of size 2000: x_i = (1 - u_i)^(-1/1.5)
        let pareto: Vec<f64> = (1..=2000)
            .map(|i| {
                let u = (i as f64) / 2001.0;
                (1.0 - u).powf(-1.0 / 1.5)
            })
            .collect();
        let tp = compute_tail_profile_rs(&pareto, 0.95, 100, 20, 42).unwrap();
        assert!(tp.gpd.xi > 0.5, "expected xi > 0.5, got {}", tp.gpd.xi);
        assert_eq!(tp.regime_code, 2); // extremistan_infinite_variance
    }

    #[test]
    fn column_signature_produces_12_finite_features() {
        let vals: Vec<f64> = (1..=500).map(|i| (i as f64) * 1.25).collect();
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Float64, false)]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Float64Array::from(vals))]).unwrap();
        let mut buf = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut buf, &schema).unwrap();
            w.write(&batch).unwrap();
            w.finish().unwrap();
        }
        let out = column_signature_ipc(&buf, 42).unwrap();
        let (_, batches) = read_ipc_batches(&out).unwrap();
        let arr = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(arr.len(), 12);
        assert_eq!(arr.value(2), 1.0); // numeric
        assert_eq!(arr.value(6), 1.0); // has_tail
        for i in 0..12 {
            assert!(arr.value(i).is_finite());
        }

        // Date32 & TimestampMicrosecond columns must report exact distinct ratio (never 0)
        let dates = Date32Array::from(vec![Some(20000), Some(20001), Some(20000), Some(20002)]);
        let d_schema = Arc::new(Schema::new(vec![Field::new("d", DataType::Date32, true)]));
        let d_batch = RecordBatch::try_new(d_schema.clone(), vec![Arc::new(dates)]).unwrap();
        let mut d_buf = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut d_buf, &d_schema).unwrap();
            w.write(&d_batch).unwrap();
            w.finish().unwrap();
        }
        let d_out = column_signature_ipc(&d_buf, 42).unwrap();
        let (_, d_batches) = read_ipc_batches(&d_out).unwrap();
        let d_arr = d_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!((d_arr.value(1) - 0.75).abs() < 1e-12); // 3 distinct / 4 rows
        assert_eq!(d_arr.value(2), 0.0); // non-numeric

        // Decimal128 column must report exact distinct ratio + numeric slog(min/max/mean)
        let decs = Decimal128Array::from(vec![Some(1000i128), Some(2500), Some(1000), Some(5000)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let dec_schema = Arc::new(Schema::new(vec![Field::new(
            "amt",
            DataType::Decimal128(10, 2),
            true,
        )]));
        let dec_batch = RecordBatch::try_new(dec_schema.clone(), vec![Arc::new(decs)]).unwrap();
        let mut dec_buf = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut dec_buf, &dec_schema).unwrap();
            w.write(&dec_batch).unwrap();
            w.finish().unwrap();
        }
        let dec_out = column_signature_ipc(&dec_buf, 42).unwrap();
        let (_, dec_batches) = read_ipc_batches(&dec_out).unwrap();
        let dec_arr = dec_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!((dec_arr.value(1) - 0.75).abs() < 1e-12);
        assert_eq!(dec_arr.value(2), 1.0);
        assert!((dec_arr.value(3) - 10.0_f64.ln_1p()).abs() < 1e-9); // min = 10.00
        assert!((dec_arr.value(4) - 50.0_f64.ln_1p()).abs() < 1e-9); // max = 50.00
    }

    fn deterministic_gaussians(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = SplitMix64(seed);
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1 = (((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
            let u2 = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            out.push(r * theta.cos());
            if out.len() < n {
                out.push(r * theta.sin());
            }
        }
        out
    }

    #[test]
    fn rolling_evt_burst_spot_prevents_stationary_censoring_ratchet() {
        let warm = deterministic_gaussians(500, 42);
        let stream = deterministic_gaussians(5000, 1337);

        let legacy = RollingEvtConfig {
            threshold_quantile: 0.95,
            window_size: 500,
            refit_stride: 64,
            alarm_alpha: 0.05,
            exclude_anomalies: true,
            exclude_alpha: Some(0.05),
            min_consecutive_to_exclude: 1,
            winsorize_alpha: None,
            max_consecutive_exclusions: None,
        };
        let (_, _, _, _, probs_legacy, _) =
            rolling_evt_calibrate_rs(&warm, &stream, &legacy).unwrap();
        let legacy_late_flag =
            probs_legacy[3000..].iter().filter(|&&p| p <= 0.05).count() as f64 / 2000.0;
        assert!(
            legacy_late_flag > 0.35,
            "legacy hard-SPOT must exhibit censoring ratchet, got {legacy_late_flag:.3}"
        );

        let burst = RollingEvtConfig::burst_spot(500, 64);
        let (_, _, _, _, probs_burst, _) =
            rolling_evt_calibrate_rs(&warm, &stream, &burst).unwrap();
        let burst_late_flag =
            probs_burst[3000..].iter().filter(|&&p| p <= 0.05).count() as f64 / 2000.0;
        assert!(
            (0.02..=0.09).contains(&burst_late_flag),
            "burst_spot must stay calibrated near 0.05 on stationary stream, got {burst_late_flag:.3}"
        );
    }

    #[test]
    fn rolling_evt_burst_spot_shields_plateau_and_recovers_permanent_shift() {
        let warm = deterministic_gaussians(500, 7);
        let mut plateau = deterministic_gaussians(500, 99);
        for v in &mut plateau[100..] {
            *v += 5.5;
        }

        let base = RollingEvtConfig::default();
        let (_, _, _, _, p_base, _) = rolling_evt_calibrate_rs(&warm, &plateau, &base).unwrap();
        let base_late = p_base[350..].iter().filter(|&&p| p <= 0.05).count() as f64 / 150.0;

        let burst = RollingEvtConfig::burst_spot(500, 64);
        let (_, _, _, _, p_burst, _) = rolling_evt_calibrate_rs(&warm, &plateau, &burst).unwrap();
        let burst_late = p_burst[350..].iter().filter(|&&p| p <= 0.05).count() as f64 / 150.0;
        assert!(
            burst_late >= 0.95,
            "expected burst_spot plateau recall >= 0.95, got {burst_late:.3}"
        );
        assert!(
            base_late < 0.35,
            "expected baseline plateau decay < 0.35, got {base_late:.3}"
        );

        // Permanent +6 sigma shift longer than max_consecutive_exclusions + window_size must adapt
        let mut shift = deterministic_gaussians(1400, 2026);
        for v in &mut shift[100..] {
            *v += 6.0;
        }
        let (_, _, _, _, p_shift, _) = rolling_evt_calibrate_rs(&warm, &shift, &burst).unwrap();
        let shift_early = p_shift[100..250].iter().filter(|&&p| p <= 0.05).count() as f64 / 150.0;
        let shift_late = p_shift[1200..].iter().filter(|&&p| p <= 0.05).count() as f64 / 200.0;
        assert!(
            shift_early >= 0.95,
            "expected early shift detection, got {shift_early:.3}"
        );
        assert!(
            shift_late <= 0.12,
            "expected permanent shift recovery, got {shift_late:.3}"
        );
    }

    #[test]
    fn rolling_evt_zero_lookahead_and_input_guards() {
        let warm = deterministic_gaussians(200, 11);
        let mut stream = deterministic_gaussians(600, 22);
        stream[50] = f64::NAN;
        stream[51] = f64::INFINITY;
        let mut perturbed = stream.clone();
        for v in &mut perturbed[300..] {
            *v += 50.0;
        }

        let cfg = RollingEvtConfig::burst_spot(200, 32);
        let (_, _, _, _, p1, b1) = rolling_evt_calibrate_rs(&warm, &stream, &cfg).unwrap();
        let (_, _, _, _, p2, b2) = rolling_evt_calibrate_rs(&warm, &perturbed, &cfg).unwrap();
        assert_eq!(p1[50], 1.0);
        assert_eq!(b1[50], 0.0);
        assert_eq!(p1[51], 1.0);
        assert_eq!(b1[51], 0.0);
        assert_eq!(&p1[..300], &p2[..300]);
        assert_eq!(&b1[..300], &b2[..300]);

        // Empty stream returns fitted alarms with 0 output points
        let (u, _, sigma, alarms, pe, be) = rolling_evt_calibrate_rs(&warm, &[], &cfg).unwrap();
        assert!(u.is_finite() && sigma > 0.0);
        assert!(alarms[3] >= alarms[1]);
        assert!(pe.is_empty() && be.is_empty());

        // Reject invalid parameters fail-closed
        let mut bad = cfg.clone();
        bad.min_consecutive_to_exclude = 0;
        assert!(rolling_evt_calibrate_rs(&warm, &stream, &bad).is_err());

        let mut bad_w = cfg;
        bad_w.winsorize_alpha = Some(-0.01);
        assert!(rolling_evt_calibrate_rs(&warm, &stream, &bad_w).is_err());

        // Subnormal positive exceedances must produce finite GPD parameters without Inf/NaN
        let tiny = vec![1e-320_f64, 2e-320, 3e-320, 4e-320, 5e-320, 6e-320];
        let tiny_fit = fit_gpd_mle_rs(&tiny, 0.0, 0.05);
        assert!(tiny_fit.xi.is_finite() && tiny_fit.sigma.is_finite() && tiny_fit.sigma > 0.0);
    }

    #[test]
    fn quantile_sorted_preserves_exact_ties_without_ulp_drift() {
        // IEEE-754 v*(1-frac) + v*frac rounds below v for many floats; tie short-circuit must prevent it.
        for &val in &[0.1_f64, 0.3, 0.7, 1.37, 2.91, 42.19] {
            let tied = vec![val; 500];
            let q = quantile_sorted(&tied, 0.95);
            assert_eq!(q, val, "tied quantile drifted from exact value {val}");
            let start = tied.partition_point(|&v| v <= q);
            assert_eq!(start, tied.len(), "tied values must produce 0 exceedances");
        }
    }

    #[test]
    fn fit_gpd_mle_guards_smith_boundary_pole_on_bounded_tail() {
        // Uniform(0, 1) exceedances have true xi = -1; Smith (1985) pole must be guarded at xi > -0.95
        let bounded: Vec<f64> = (1..=25).map(|i| (i as f64) / 25.0).collect();
        let fit = fit_gpd_mle_rs(&bounded, 0.0, 0.05);
        assert!(
            fit.xi > -0.95 && fit.xi < 0.0,
            "expected guarded bounded xi in (-0.95, 0), got {}",
            fit.xi
        );
        assert!(
            fit.sigma > 0.0 && fit.sigma < 1.2,
            "expected uninflated sigma near 1.0, got {}",
            fit.sigma
        );
    }

    #[test]
    fn jcube_rolling_evt_calibrate_ffi_rejects_invalid_and_frees_safely() {
        use crate::jcube_ipc_free_buffer;

        let warm_vals = deterministic_gaussians(60, 101);
        let stream_vals = deterministic_gaussians(40, 202);
        let warm_ipc = encode_f64_vec(warm_vals).unwrap();
        let stream_ipc = encode_f64_vec(stream_vals).unwrap();

        unsafe {
            // Null pointer rejection
            let b_null = jcube_rolling_evt_calibrate(
                std::ptr::null(),
                0,
                stream_ipc.as_ptr(),
                stream_ipc.len(),
                0.95,
                50,
                16,
                0.05,
                0,
                0.0,
                1,
                0.0,
                0,
            );
            assert_ne!(b_null.status, 0);
            jcube_ipc_free_buffer(b_null);

            // Invalid exclude_anomalies flag (2)
            let b_flag = jcube_rolling_evt_calibrate(
                warm_ipc.as_ptr(),
                warm_ipc.len(),
                stream_ipc.as_ptr(),
                stream_ipc.len(),
                0.95,
                50,
                16,
                0.05,
                2,
                0.0,
                1,
                0.0,
                0,
            );
            assert_ne!(b_flag.status, 0);
            jcube_ipc_free_buffer(b_flag);

            // Negative / NaN alpha rejected fail-closed
            let b_neg = jcube_rolling_evt_calibrate(
                warm_ipc.as_ptr(),
                warm_ipc.len(),
                stream_ipc.as_ptr(),
                stream_ipc.len(),
                0.95,
                50,
                16,
                0.05,
                1,
                -0.02,
                3,
                0.01,
                50,
            );
            assert_ne!(b_neg.status, 0);
            jcube_ipc_free_buffer(b_neg);

            let b_nan = jcube_rolling_evt_calibrate(
                warm_ipc.as_ptr(),
                warm_ipc.len(),
                stream_ipc.as_ptr(),
                stream_ipc.len(),
                0.95,
                50,
                16,
                0.05,
                1,
                f64::NAN,
                3,
                0.01,
                50,
            );
            assert_ne!(b_nan.status, 0);
            jcube_ipc_free_buffer(b_nan);

            // Valid burst-SPOT call succeeds and returns 8 + 2*40 = 88 Float64 values
            let b_ok = jcube_rolling_evt_calibrate(
                warm_ipc.as_ptr(),
                warm_ipc.len(),
                stream_ipc.as_ptr(),
                stream_ipc.len(),
                0.95,
                50,
                16,
                0.05,
                1,
                0.02,
                3,
                0.01,
                50,
            );
            assert_eq!(b_ok.status, 0);
            let slice = std::slice::from_raw_parts(b_ok.ptr, b_ok.len);
            let (_, batches) = read_ipc_batches(slice).unwrap();
            let arr = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            assert_eq!(arr.len(), 88);
            assert_eq!(arr.value(7), 40.0);
            jcube_ipc_free_buffer(b_ok);
        }
    }
}
