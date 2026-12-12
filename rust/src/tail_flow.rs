//! Zero-shot schema-agnostic heavy-tailed tabular anomaly scoring kernel (pure Rust, Arrow IPC).
//!
//! No PyTorch, NumPy, or SciPy required. Accepts any Arrow IPC stream with numeric
//! columns (`Float64`, `Float32`, `Int64`, `Int32`, `UInt64`, `UInt32`), applies a
//! robust heavy-tailed marginal dual-log transform per column, and evaluates the
//! multivariate Student-t(nu) negative log-density (including the log-Jacobian
//! determinant) in parallel via Rayon.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use arrow_array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch, UInt32Array,
    UInt64Array,
};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;

use crate::{read_ipc_batches, IpcBuffer};

fn extract_numeric_column(col: &dyn Array) -> Option<Vec<f64>> {
    let n = col.len();
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        return Some(
            (0..n)
                .map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) })
                .collect(),
        );
    }
    if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        return Some(
            (0..n)
                .map(|i| {
                    if a.is_null(i) {
                        f64::NAN
                    } else {
                        a.value(i) as f64
                    }
                })
                .collect(),
        );
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return Some(
            (0..n)
                .map(|i| {
                    if a.is_null(i) {
                        f64::NAN
                    } else {
                        a.value(i) as f64
                    }
                })
                .collect(),
        );
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return Some(
            (0..n)
                .map(|i| {
                    if a.is_null(i) {
                        f64::NAN
                    } else {
                        a.value(i) as f64
                    }
                })
                .collect(),
        );
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        return Some(
            (0..n)
                .map(|i| {
                    if a.is_null(i) {
                        f64::NAN
                    } else {
                        a.value(i) as f64
                    }
                })
                .collect(),
        );
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        return Some(
            (0..n)
                .map(|i| {
                    if a.is_null(i) {
                        f64::NAN
                    } else {
                        a.value(i) as f64
                    }
                })
                .collect(),
        );
    }
    None
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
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

fn robust_loc_scale(col: &[f64]) -> (f64, f64) {
    let mut finite: Vec<f64> = col.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let med = quantile_sorted(&finite, 0.5);
    let q25 = quantile_sorted(&finite, 0.25);
    let q75 = quantile_sorted(&finite, 0.75);
    let iqr_scale = (q75 - q25) / 1.3489795003921634;
    if iqr_scale > 1e-9 {
        return (med, iqr_scale);
    }
    // Fallback to std over finite values when IQR collapses (e.g. sparse/binary columns).
    let mean = finite.iter().sum::<f64>() / (finite.len() as f64);
    let var = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (finite.len() as f64);
    let std = var.sqrt();
    if std > 1e-9 {
        (med, std)
    } else {
        (med, 1.0)
    }
}

fn score_table_ipc(input: &[u8], nu: f64) -> Result<Vec<u8>, String> {
    let nu = if nu.is_finite() && nu > 0.5 { nu } else { 4.0 };
    let (schema, batches) = read_ipc_batches(input)?;
    let n_cols = schema.fields().len();
    let mut numeric_cols: Vec<Vec<f64>> = Vec::new();
    let mut col_indices: Vec<usize> = Vec::new();

    if batches.is_empty() {
        let out_schema = Arc::new(Schema::new(vec![Field::new(
            "anomaly_score",
            DataType::Float64,
            false,
        )]));
        let batch = RecordBatch::try_new(
            out_schema.clone(),
            vec![Arc::new(Float64Array::from(Vec::<f64>::new()))],
        )
        .map_err(|e| e.to_string())?;
        let mut output = Vec::new();
        {
            let mut writer =
                StreamWriter::try_new(&mut output, &out_schema).map_err(|e| e.to_string())?;
            writer.write(&batch).map_err(|e| e.to_string())?;
            writer.finish().map_err(|e| e.to_string())?;
        }
        return Ok(output);
    }

    for c in 0..n_cols {
        if extract_numeric_column(batches[0].column(c).as_ref()).is_some() {
            col_indices.push(c);
            numeric_cols.push(Vec::new());
        }
    }
    if numeric_cols.is_empty() {
        return Err("table contains no numeric columns for tailflow scoring".into());
    }

    for batch in &batches {
        for (slot, &c) in col_indices.iter().enumerate() {
            let vals = extract_numeric_column(batch.column(c).as_ref())
                .ok_or_else(|| format!("column {c} changed type across batches"))?;
            numeric_cols[slot].extend(vals);
        }
    }

    let d = numeric_cols.len() as f64;
    let scores: Vec<_> = score_terms(&numeric_cols)
        .into_iter()
        .map(|terms| score(terms, nu, d))
        .collect();

    let out_schema = Arc::new(Schema::new(vec![Field::new(
        "anomaly_score",
        DataType::Float64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        out_schema.clone(),
        vec![Arc::new(Float64Array::from(scores))],
    )
    .map_err(|e| e.to_string())?;
    let mut output = Vec::new();
    {
        let mut writer =
            StreamWriter::try_new(&mut output, &out_schema).map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
    }
    Ok(output)
}

fn score((quad, log_jac): (f64, f64), nu: f64, d: f64) -> f64 {
    0.5 * (nu + d) * (1.0 + quad / nu).ln() + log_jac
}

fn score_terms(numeric_cols: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let n_rows = numeric_cols[0].len();
    let d_usize = numeric_cols.len();
    let params: Vec<(f64, f64)> = numeric_cols
        .par_iter()
        .map(|col| robust_loc_scale(col))
        .collect();

    // Transform each column into signed dual-log space z_ij and compute shrinkage precision via Cholesky.
    let z_cols: Vec<Vec<f64>> = numeric_cols
        .par_iter()
        .enumerate()
        .map(|(j, col)| {
            let (med, scale) = params[j];
            col.iter()
                .map(|&x| {
                    if !x.is_finite() {
                        0.0
                    } else {
                        let diff = x - med;
                        diff.signum() * (diff.abs() / scale).ln_1p()
                    }
                })
                .collect()
        })
        .collect();

    // Column means and sample covariance in z-space, shrunk toward diagonal (Ledoit-Wolf style alpha=0.15)
    let mut z_mean = vec![0.0_f64; d_usize];
    for j in 0..d_usize {
        if n_rows > 0 {
            z_mean[j] = z_cols[j].iter().sum::<f64>() / (n_rows as f64);
        }
    }
    let mut cov = vec![vec![0.0_f64; d_usize]; d_usize];
    if n_rows > 1 {
        let denom = (n_rows - 1) as f64;
        for j in 0..d_usize {
            for k in j..d_usize {
                let mut acc = 0.0_f64;
                for (u, v) in z_cols[j].iter().zip(&z_cols[k]) {
                    acc += (u - z_mean[j]) * (v - z_mean[k]);
                }
                let c = acc / denom;
                cov[j][k] = c;
                cov[k][j] = c;
            }
        }
    }
    let shrink = 0.15_f64;
    for (j, row) in cov.iter_mut().enumerate() {
        for (k, entry) in row.iter_mut().enumerate() {
            if j == k {
                *entry = entry.max(1e-6) + 1e-4;
            } else {
                *entry *= 1.0 - shrink;
            }
        }
    }

    // Cholesky factorization L L^T = cov (falls back cleanly to diagonal if ill-conditioned)
    let mut chol = vec![vec![0.0_f64; d_usize]; d_usize];
    let mut chol_ok = true;
    for j in 0..d_usize {
        for k in 0..=j {
            let mut s = cov[j][k];
            for (a, b) in chol[j][..k].iter().zip(&chol[k][..k]) {
                s -= a * b;
            }
            if j == k {
                if s <= 1e-12 || !s.is_finite() {
                    chol_ok = false;
                    break;
                }
                chol[j][k] = s.sqrt();
            } else {
                chol[j][k] = s / chol[k][k];
            }
        }
        if !chol_ok {
            break;
        }
    }

    // Parallel row-wise correlated Student-t(nu) NLL with dual-log marginal Jacobian.
    (0..n_rows)
        .into_par_iter()
        .map(|i| {
            let mut dz = vec![0.0_f64; d_usize];
            let mut log_jac = 0.0_f64;
            for j in 0..d_usize {
                let z = z_cols[j][i];
                dz[j] = z - z_mean[j];
                log_jac += z.abs();
            }
            let quad = if chol_ok {
                // Forward-substitute L y = dz => quad = ||y||^2 = dz^T Sigma^{-1} dz
                let mut y = vec![0.0_f64; d_usize];
                let mut q = 0.0_f64;
                for j in 0..d_usize {
                    let mut s = dz[j];
                    for m in 0..j {
                        s -= chol[j][m] * y[m];
                    }
                    let yj = s / chol[j][j];
                    y[j] = yj;
                    q += yj * yj;
                }
                q
            } else {
                dz.iter()
                    .enumerate()
                    .map(|(j, &v)| v * v / cov[j][j].max(1e-6))
                    .sum()
            };
            (quad, log_jac)
        })
        .collect()
}

pub(crate) fn calibrate(grid: &[Vec<f64>], steps: u32, seed: u32) -> Result<Vec<f64>, String> {
    if !(1..=1024).contains(&steps)
        || !(1..=32).contains(&grid.len())
        || grid
            .iter()
            .any(|r| r.len() != 1 || !(0.5..=1e6).contains(&r[0]) || r[0] == 0.5)
    {
        return Err("invalid calibration grid or steps".into());
    }
    let mut wins = vec![0u64; grid.len()];
    for task in 0..steps {
        let samples = crate::graph::lcg_samples(true, 384, seed.wrapping_add(task))?;
        let mut cols: Vec<Vec<f64>> = samples
            .as_chunks::<128>()
            .0
            .iter()
            .map(|c| c.iter().copied().map(f64::from).collect())
            .collect();
        for x in &mut cols[0][112..] {
            *x *= 8.;
        }
        let terms = score_terms(&cols);
        let mut scores = [0.; 128];
        for (row, count) in grid.iter().zip(&mut wins) {
            for (out, term) in scores.iter_mut().zip(&terms) {
                *out = score(*term, row[0], 3.);
            }
            for s in &scores[112..] {
                *count += scores[..112]
                    .iter()
                    .filter(|&baseline| s > baseline)
                    .count() as u64;
            }
        }
    }
    let mut best = 0;
    for i in 1..wins.len() {
        if wins[i] > wins[best] {
            best = i;
        }
    }
    Ok(vec![grid[best][0]])
}

/// # Safety
/// Each non-null input must reference its declared number of immutable bytes
/// for the duration of this call. Free the returned buffer once with jcube_ipc_free_buffer.
#[no_mangle]
pub unsafe extern "C" fn jcube_tailflow_score_table(
    ipc_ptr: *const u8,
    ipc_len: usize,
    nu: f64,
) -> IpcBuffer {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if ipc_ptr.is_null() || ipc_len == 0 {
            return Err("empty Arrow IPC buffer".to_string());
        }
        let slice = unsafe { std::slice::from_raw_parts(ipc_ptr, ipc_len) };
        score_table_ipc(slice, nu)
    }));
    match result {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(msg)) => IpcBuffer::err(msg),
        Err(_) => IpcBuffer::err("panic in jcube_tailflow_score_table".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_heavy_tail_outlier_highest() {
        let mut u: Vec<f64> = (1..=64).map(|i| (i as f64) * 1.5).collect();
        let mut rev: Vec<f64> = (1..=64).map(|i| (i as f64) * 15.0).collect();
        u[0] = 500.0;
        rev[0] = 25000.0;

        let schema = Arc::new(Schema::new(vec![
            Field::new("units", DataType::Float64, false),
            Field::new("rev", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Float64Array::from(u)),
                Arc::new(Float64Array::from(rev)),
            ],
        )
        .unwrap();
        let mut buf = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut buf, &schema).unwrap();
            w.write(&batch).unwrap();
            w.finish().unwrap();
        }
        let out = score_table_ipc(&buf, 4.0).unwrap();
        let (_, out_batches) = read_ipc_batches(&out).unwrap();
        let scores = out_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let max_idx = (0..scores.len())
            .max_by(|&a, &b| scores.value(a).total_cmp(&scores.value(b)))
            .unwrap();
        assert_eq!(max_idx, 0);
    }
}
