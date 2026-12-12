//! Versioned training setup kernels. All output owns its Arrow IPC buffers.
//!
//! No training objective, random stream or external identity version changes.
//! The C ABI borrows immutable IPC input synchronously and contains panics.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Float32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::{read_ipc_batches, IpcBuffer};

const IDENTITY_PREFIX: &[u8] = b"external-sha256-v1\0";
const CHUNK: usize = 16_384; // even: normal chunks begin at a Box-Muller pair boundary

fn encode(array: ArrayRef, dtype: DataType) -> Result<Vec<u8>, String> {
    let schema = Arc::new(Schema::new(vec![Field::new("values", dtype, false)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![array]).map_err(|e| e.to_string())?;
    let mut output = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut output, &schema).map_err(|e| e.to_string())?;
        writer.write(&batch).map_err(|e| e.to_string())?;
        writer.finish().map_err(|e| e.to_string())?;
    }
    Ok(output)
}

pub(crate) fn identity_key(value: &str) -> i64 {
    let mut digest = Sha256::new();
    digest.update(IDENTITY_PREFIX);
    digest.update(value.as_bytes());
    let bytes = digest.finalize();
    let mut head = [0; 8];
    head.copy_from_slice(&bytes[..8]);
    (u64::from_be_bytes(head) & 0x7fff_ffff_ffff_ffff) as i64
}

fn identity_keys_ipc(input: &[u8]) -> Result<Vec<u8>, String> {
    let (_, batches) = read_ipc_batches(input)?;
    let mut keys = Vec::new();
    for batch in batches {
        let column = batch
            .column_by_name("node_id")
            .ok_or("missing node_id column")?;
        if column.null_count() != 0 {
            return Err("external node IDs must not be null".into());
        }
        let part: Vec<i64> = if let Some(ids) = column.as_any().downcast_ref::<StringArray>() {
            (0..ids.len())
                .into_par_iter()
                .map(|i| identity_key(ids.value(i)))
                .collect()
        } else if let Some(ids) = column.as_any().downcast_ref::<LargeStringArray>() {
            (0..ids.len())
                .into_par_iter()
                .map(|i| identity_key(ids.value(i)))
                .collect()
        } else {
            return Err("node_id must be Arrow string or large_string".into());
        };
        keys.extend(part);
    }
    let mut sorted = keys.clone();
    sorted.par_sort_unstable();
    if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("duplicate external IDs or stable identity hash collision".into());
    }
    encode(Arc::new(Int64Array::from(keys)), DataType::Int64)
}

fn next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// Compose the affine LCG transformation by exponentiation in Z/(2^32).
/// Chunk scheduling therefore cannot change a single random-stream position.
fn advance(state: u32, mut steps: usize) -> u32 {
    let (mut mul, mut plus) = (1_664_525u32, 1_013_904_223u32);
    let (mut acc_mul, mut acc_plus) = (1u32, 0u32);
    while steps != 0 {
        if steps & 1 != 0 {
            acc_mul = acc_mul.wrapping_mul(mul);
            acc_plus = acc_plus.wrapping_mul(mul).wrapping_add(plus);
        }
        plus = mul.wrapping_add(1).wrapping_mul(plus);
        mul = mul.wrapping_mul(mul);
        steps >>= 1;
    }
    acc_mul.wrapping_mul(state).wrapping_add(acc_plus)
}

pub(crate) fn lcg_samples(normal: bool, count: usize, seed: u32) -> Result<Vec<f32>, String> {
    count
        .checked_mul(std::mem::size_of::<f32>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or("random sample allocation length overflow")?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|e| format!("cannot allocate random samples: {e}"))?;
    output.resize(count, 0.0);
    output
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(chunk, rows)| {
            let mut state = advance(seed, chunk * CHUNK);
            if normal {
                for pair in rows.chunks_mut(2) {
                    let u1 = ((next(&mut state) >> 8) as f64 + 1.0) / 16_777_216.0;
                    let u2 = (next(&mut state) >> 8) as f64 / 16_777_216.0;
                    let radius = (-2.0 * u1.ln()).sqrt();
                    let angle = 2.0 * std::f64::consts::PI * u2;
                    pair[0] = (radius * angle.cos()) as f32;
                    if pair.len() == 2 {
                        pair[1] = (radius * angle.sin()) as f32;
                    }
                }
            } else {
                for value in rows {
                    let raw = next(&mut state);
                    let magnitude = ((raw >> 9) & 0x7f_ffff) as f32 / 8_388_608.0;
                    *value = if raw & 1 == 0 { magnitude } else { -magnitude };
                }
            }
        });
    Ok(output)
}

pub(crate) fn ffi_result(operation: impl FnOnce() -> Result<Vec<u8>, String>) -> IpcBuffer {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(bytes)) => IpcBuffer::ok(bytes),
        Ok(Err(error)) => IpcBuffer::err(error),
        Err(_) => IpcBuffer::err("native graph kernel panicked"),
    }
}

/// Additive capability version, separate from the existing IPC storage ABI.
#[no_mangle]
pub extern "C" fn jcube_graph_abi_version() -> u32 {
    1
}

/// External identity hashes in input row order, with duplicate/collision checks.
///
/// # Safety
/// `input` must point to `length` readable, initialized bytes in one allocation,
/// immutable for this synchronous call. Null is permitted only for zero length.
/// The returned allocation must be freed with `jcube_ipc_free_buffer`.
#[no_mangle]
pub unsafe extern "C" fn jcube_graph_identity_keys(input: *const u8, length: usize) -> IpcBuffer {
    if length > isize::MAX as usize || (input.is_null() && length != 0) {
        return IpcBuffer::err("invalid graph IPC input pointer or length");
    }
    ffi_result(|| {
        let bytes = if length == 0 {
            &[]
        } else {
            // SAFETY: the caller supplies a valid immutable byte allocation;
            // length/null checks above also handle empty C/Python buffers.
            unsafe { std::slice::from_raw_parts(input, length) }
        };
        identity_keys_ipc(bytes)
    })
}

/// `kind=0`: normal Box-Muller; `kind=1`: signed dyadic uniform. Owned output.
#[no_mangle]
pub extern "C" fn jcube_graph_lcg_samples(kind: u32, count: usize, seed: u32) -> IpcBuffer {
    ffi_result(|| {
        let normal = match kind {
            0 => true,
            1 => false,
            _ => return Err("unknown LCG sample kind".into()),
        };
        encode(
            Arc::new(Float32Array::from(lcg_samples(normal, count, seed)?)),
            DataType::Float32,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jump_ahead_matches_serial_wrapping_stream() {
        for seed in [0, 1, 42, u32::MAX] {
            let mut serial = seed;
            for steps in 0..50_000 {
                assert_eq!(advance(seed, steps), serial);
                next(&mut serial);
            }
        }
    }

    #[test]
    fn uniform_chunk_boundaries_are_exact() {
        let count = CHUNK * 2 + 3;
        let actual = lcg_samples(false, count, 42).unwrap();
        let mut state = 42;
        for item in actual {
            let raw = next(&mut state);
            let value = ((raw >> 9) & 0x7f_ffff) as f32 / 8_388_608.0;
            let expected = if raw & 1 == 0 { value } else { -value };
            assert_eq!(item.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn normal_chunks_match_a_serial_libm_reference() {
        let count = CHUNK * 2 + 1;
        let actual = lcg_samples(true, count, 0).unwrap();
        let mut expected = Vec::new();
        let mut state = 0;
        while expected.len() < count {
            let u = ((next(&mut state) >> 8) as f64 + 1.0) / 16_777_216.0;
            let v = (next(&mut state) >> 8) as f64 / 16_777_216.0;
            let radius = (-2.0 * u.ln()).sqrt();
            let angle = 2.0 * std::f64::consts::PI * v;
            expected.extend([(radius * angle.cos()) as f32, (radius * angle.sin()) as f32]);
        }
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn identity_domain_is_versioned_and_unicode_safe() {
        assert_ne!(identity_key("tenant/a"), identity_key("tenant/b"));
        assert_ne!(identity_key("é"), identity_key("e\u{301}"));
        assert!(identity_key("零\0id") >= 0);
    }

    #[test]
    fn malformed_ffi_inputs_return_owned_errors() {
        let result = unsafe { jcube_graph_identity_keys(std::ptr::null(), 1) };
        assert_ne!(result.status, 0);
        crate::jcube_ipc_free_buffer(result);
        let result = jcube_graph_lcg_samples(3, 0, 42);
        assert_ne!(result.status, 0);
        crate::jcube_ipc_free_buffer(result);
    }
}
