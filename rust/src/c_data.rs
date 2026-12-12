//! Zero-copy Arrow C Data Interface entrypoints (`FFI_ArrowArray` + `FFI_ArrowSchema`).
//!
//! Accepts raw Arrow C Data Interface pointers exported via PyArrow's
//! `arr._export_to_c(array_ptr, schema_ptr)` — zero IPC serialization, zero buffer
//! copies, and direct writes into caller-allocated `f64` buffers.

use std::panic::{catch_unwind, AssertUnwindSafe};

use arrow_array::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{make_array, Array, Float32Array, Float64Array};

use crate::tail_analytics::{compute_column_signature_arrays, compute_tail_profile_rs};

/// Import an Arrow C Data Interface `(array_ptr, schema_ptr)` pair zero-copy.
///
/// Ownership of `FFI_ArrowArray` is transferred per the Arrow C Data spec; the
/// schema is borrowed via `&FFI_ArrowSchema`.
unsafe fn import_c_array(
    array_ptr: *mut FFI_ArrowArray,
    schema_ptr: *const FFI_ArrowSchema,
) -> Result<arrow_array::ArrayRef, String> {
    if array_ptr.is_null() || schema_ptr.is_null() {
        return Err("null Arrow C Data Interface pointer".into());
    }
    let ffi_array = std::ptr::replace(array_ptr, FFI_ArrowArray::empty());
    if ffi_array.is_released() {
        return Err("Arrow array already released".into());
    }
    let data = from_ffi(ffi_array, &*schema_ptr).map_err(|e| e.to_string())?;
    Ok(make_array(data))
}

/// Zero-copy 12-feature column signature written straight into `out_ptr[0..12]`.
/// Returns `0` on success, non-zero on error.
/// # Safety
/// Supply a valid, exclusively owned Arrow C array and its matching borrowed schema.
/// The array is moved on import. The output must be disjoint and writable for 12 doubles.
#[no_mangle]
pub unsafe extern "C" fn jcube_cdata_column_signature(
    array_ptr: *mut FFI_ArrowArray,
    schema_ptr: *const FFI_ArrowSchema,
    seed: u64,
    out_ptr: *mut f64,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if out_ptr.is_null() {
            return Err("null output buffer".into());
        }
        let arr = unsafe { import_c_array(array_ptr, schema_ptr)? };
        let sig = compute_column_signature_arrays(&[arr.as_ref()], seed);
        unsafe {
            std::ptr::copy_nonoverlapping(sig.as_ptr(), out_ptr, 12);
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        _ => -1,
    }
}

/// Zero-copy 1D SCFT + Grimshaw GPD tail profile written into caller's `out_ptr[0..out_cap]`.
/// Returns number of `f64` values written (> 0) on success, or negative error code.
/// # Safety
/// Supply a valid, exclusively owned Arrow C array and its matching borrowed schema.
/// The array is moved on import. The output must be disjoint and writable for out_cap doubles.
#[no_mangle]
pub unsafe extern "C" fn jcube_cdata_tail_profile(
    array_ptr: *mut FFI_ArrowArray,
    schema_ptr: *const FFI_ArrowSchema,
    gpd_quantile: f64,
    kappa_n: usize,
    min_tail_exceedances: usize,
    seed: u64,
    out_ptr: *mut f64,
    out_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<usize, String> {
        if out_ptr.is_null() || out_cap < 22 {
            return Err("output buffer too small".into());
        }
        let arr = unsafe { import_c_array(array_ptr, schema_ptr)? };
        let vals: Vec<f64> = if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
            (0..a.len())
                .filter_map(|i| if a.is_null(i) { None } else { Some(a.value(i)) })
                .collect()
        } else if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
            (0..a.len())
                .filter_map(|i| {
                    if a.is_null(i) {
                        None
                    } else {
                        Some(a.value(i) as f64)
                    }
                })
                .collect()
        } else {
            return Err("expected Float64 or Float32 array".into());
        };
        let tp = compute_tail_profile_rs(&vals, gpd_quantile, kappa_n, min_tail_exceedances, seed)?;
        let needed = 22 + tp.hills.len() * 4;
        if out_cap < needed {
            return Err("output buffer too small for hill estimates".into());
        }
        let mut packed = Vec::with_capacity(needed);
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
        unsafe {
            std::ptr::copy_nonoverlapping(packed.as_ptr(), out_ptr, packed.len());
        }
        Ok(packed.len())
    }));
    match result {
        Ok(Ok(written)) => written as i32,
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ownership_is_transferred_exactly_once() {
        let values = Float64Array::from(vec![2., 3., 4., 5.]);
        let mut array = FFI_ArrowArray::new(&values.to_data());
        let schema = FFI_ArrowSchema::try_from(values.data_type()).unwrap();
        let mut out = [0.; 12];
        assert!(!array.is_released());
        let status =
            unsafe { jcube_cdata_column_signature(&mut array, &schema, 42, out.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert!(array.is_released());
        assert_ne!(
            unsafe { jcube_cdata_column_signature(&mut array, &schema, 42, out.as_mut_ptr()) },
            0
        );
        assert_eq!(values.value(1), 3.);
    }

    #[test]
    fn rejection_before_import_keeps_ownership_with_caller() {
        let values = Float64Array::from(vec![2., 3., 4., 5.]);
        let mut array = FFI_ArrowArray::new(&values.to_data());
        let schema = FFI_ArrowSchema::try_from(values.data_type()).unwrap();
        let mut out = [0.; 1];
        let status = unsafe {
            jcube_cdata_tail_profile(
                &mut array,
                &schema,
                0.95,
                2,
                1,
                42,
                out.as_mut_ptr(),
                out.len(),
            )
        };
        assert_ne!(status, 0);
        assert!(!array.is_released());
    }
}
