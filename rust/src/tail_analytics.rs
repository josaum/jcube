//! Pure-Rust Taleb SCFT + EVT tail analytics and Arrow column signature kernels.
//!
//! Zero PyTorch, SciPy, or DuckDB required. Implements:
//! - Grimshaw profile-likelihood Generalized Pareto Distribution (GPD) MLE
//! - Hill tail index estimator at standard quantiles (0.90, 0.95, 0.975, 0.99)
//! - Maximum-to-sum moment ratios R_n(p) for p = 1..4
//! - Taleb kappa(n0=1, n) and equivalent Gaussian sample size N_eq
//! - Full 1D tail profile (`jcube_tail_profile`) with small-sample & negative-xi guards
//! - EVT score calibration (`jcube_evt_calibrate`)
//! - 12-feature Atlas binder column signature (`jcube_column_signature`) over any Arrow array

use std::collections::HashSet;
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
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Pure-Rust Grimshaw-style profile-likelihood GPD MLE (matches `fit_gpd_mle` in Python).
pub fn fit_gpd_mle_rs(exceedances: &[f64], threshold: f64, tail_fraction: f64) -> GpdFit {
    let y: Vec<f64> = exceedances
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

    let y_max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_mean = (y.iter().sum::<f64>() / (n as f64)).max(1e-12);
    let nf = n as f64;

    let eval_theta = |theta: f64| -> Option<(f64, f64, f64)> {
        if theta.abs() < 1e-12 {
            let sigma = y_mean;
            let nll = nf * (sigma.ln() + 1.0);
            return Some((nll, 0.0, sigma));
        }
        let mut sum_log = 0.0_f64;
        for &yi in &y {
            let arg = 1.0 - theta * yi;
            if arg <= 1e-12 {
                return None;
            }
            sum_log += arg.ln();
        }
        let k = -sum_log / nf;
        if !k.is_finite() || k.abs() < 1e-12 {
            let sigma = y_mean;
            let nll = nf * (sigma.ln() + 1.0);
            return Some((nll, 0.0, sigma));
        }
        let xi = -k;
        let sigma = k / theta;
        if !sigma.is_finite() || sigma <= 1e-12 {
            return None;
        }
        let nll = nf * (sigma.ln() + 1.0 - k);
        if nll.is_finite() {
            Some((nll, xi, sigma))
        } else {
            None
        }
    };

    let mut best_nll = nf * (y_mean.ln() + 1.0);
    let mut best_xi = 0.0_f64;
    let mut best_sigma = y_mean;

    // Coarse grid across negative (heavy tail, xi > 0) and positive (bounded tail, xi < 0) theta.
    let theta_hi = (1.0 - 1e-6) / y_max;
    let theta_lo = -20.0 / y_mean;
    let steps = 200usize;
    let mut best_theta = 0.0_f64;

    // Log-spaced negative theta grid + linear positive theta grid
    for i in 1..=steps {
        let frac = (i as f64) / (steps as f64);
        let t_neg = -((-theta_lo).ln() * frac - 12.0 * (1.0 - frac)).exp();
        if let Some((nll, xi, sigma)) = eval_theta(t_neg) {
            if nll < best_nll {
                best_nll = nll;
                best_xi = xi;
                best_sigma = sigma;
                best_theta = t_neg;
            }
        }
        let t_pos = theta_hi * frac * 0.999;
        if let Some((nll, xi, sigma)) = eval_theta(t_pos) {
            if nll < best_nll {
                best_nll = nll;
                best_xi = xi;
                best_sigma = sigma;
                best_theta = t_pos;
            }
        }
    }

    // Golden-section local refinement around best_theta
    let span = best_theta.abs().max(1e-6 / y_mean) * 0.5;
    let mut lo = (best_theta - span).max(theta_lo * 2.0);
    let mut hi = (best_theta + span).min(theta_hi);
    let phi = 0.6180339887498949_f64;
    for _ in 0..48 {
        let m1 = hi - phi * (hi - lo);
        let m2 = lo + phi * (hi - lo);
        let v1 = eval_theta(m1).map(|t| t.0).unwrap_or(f64::INFINITY);
        let v2 = eval_theta(m2).map(|t| t.0).unwrap_or(f64::INFINITY);
        if v1 < v2 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    if let Some((nll, xi, sigma)) = eval_theta(0.5 * (lo + hi)) {
        if nll < best_nll {
            best_xi = xi;
            best_sigma = sigma;
        }
    }

    GpdFit {
        threshold,
        xi: best_xi.clamp(-0.5, 5.0),
        sigma: best_sigma.max(1e-9),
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
}
