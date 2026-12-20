// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Dionisio Chiuratto Agourakis, josaum/jcube rust/src/composition.rs
//! Empirical conditional embeddings for composition of finite relations.
//!
//! Each row means that an anonymous anchor reached a value by one path.
//! Repetitions have mass. Anchor IDs are alignment keys only. A path ID
//! scopes its vocabulary, and neither ID is a numeric input to the model.
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float64Array, RecordBatch, UInt64Array,
};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::Arc;

use crate::IpcBuffer;

const MAX_ANCHORS: usize = 2048;
const MAX_OBSERVATIONS: usize = 131072;
const MAX_WORK: usize = 32_000_000;

/// A view of the same anchor set, e.g. rows grouped by a foreign key on
/// the left and attributes pulled back along two lookups on the right.
pub struct RelationEncoder {
    anchors: BTreeMap<u64, usize>,
    train: usize,
    // path -> (value, anchor coordinate) -> multiplicity
    counts: BTreeMap<u64, BTreeMap<(u64, usize), u32>>,
    observations: usize,
}

pub struct RelationEmbedding {
    anchors: BTreeMap<u64, usize>,
    vectors: Vec<Vec<f64>>,
    /// Digest of training anchors and their normalized, informative fibers.
    pub training_sha256: String,
    pub features: usize,
    pub paths: usize,
    train: usize,
}

impl RelationEncoder {
    /// Train and query keys must be disjoint. All views use the same split.
    pub fn new(train: &[u64], query: &[u64]) -> Result<Self, String> {
        if train.len() < 2 || train.len().saturating_add(query.len()) > MAX_ANCHORS {
            return Err("invalid composition anchor count".into());
        }
        let mut anchors = BTreeMap::new();
        for keys in [train, query] {
            let mut sorted = keys.to_vec();
            sorted.sort_unstable();
            for id in sorted {
                if anchors.insert(id, anchors.len()).is_some() {
                    return Err("duplicate composition anchor".into());
                }
            }
        }
        Ok(Self {
            anchors,
            train: train.len(),
            counts: BTreeMap::new(),
            observations: 0,
        })
    }

    /// Consume one batch of (anchor, path, value) UInt64 observations.
    /// Missing endpoint values contribute no evidence.
    pub fn observe(&mut self, batch: &RecordBatch) -> Result<(), String> {
        if batch.num_columns() != 3 || batch.num_rows() > MAX_OBSERVATIONS - self.observations {
            return Err("invalid composition batch or observation budget".into());
        }
        let field = |i, name| {
            batch
                .column_by_name(name)
                .filter(|_| batch.schema().field(i).name() == name)
                .and_then(|a| a.as_any().downcast_ref::<UInt64Array>())
                .ok_or_else(|| "expected UInt64 anchor, path, value".to_owned())
        };
        let anchor = field(0, "anchor")?;
        let path = field(1, "path")?;
        let value = field(2, "value")?;
        if anchor.null_count() != 0
            || path.null_count() != 0
            || anchor
                .values()
                .iter()
                .any(|id| !self.anchors.contains_key(id))
        {
            return Err("null path or unknown composition anchor".into());
        }
        self.observations += batch.num_rows();
        for i in 0..batch.num_rows() {
            if value.is_valid(i) {
                let coordinate = self.anchors[&anchor.value(i)];
                *self
                    .counts
                    .entry(path.value(i))
                    .or_default()
                    .entry((value.value(i), coordinate))
                    .or_default() += 1;
            }
        }
        Ok(())
    }

    /// Fit a centered vector in training-key space for each recurrent
    /// value. A query is a mixture of these vectors, weighted by its own
    /// conditional frequencies. This is the dual of fitting all pairwise
    /// standardized cross-covariances, without a vocabulary cross-product.
    pub fn fit(self) -> Result<RelationEmbedding, String> {
        let n = self.train;
        let m = self.anchors.len();
        let mut profiles = Vec::new();
        let mut paths = 0;
        let mut work = 0;
        for counts in self.counts.into_values() {
            let mut totals = vec![0_u32; m];
            for (&(_, i), &count) in &counts {
                totals[i] += count;
            }
            let rows = counts.into_iter().collect::<Vec<_>>();
            let before = profiles.len();
            for group in rows.chunk_by(|&((a, _), _), &((b, _), _)| a == b) {
                let observed = group.partition_point(|((_, i), _)| *i < n);
                if observed < 2 {
                    continue;
                }
                let normalized = group
                    .iter()
                    .map(|&((_, i), count)| (i, f64::from(count) / f64::from(totals[i])))
                    .collect::<Vec<_>>();
                if observed == n && normalized[..n].iter().all(|&(_, x)| x == normalized[0].1) {
                    continue;
                }
                work += n * (normalized.len() + 1);
                if work > MAX_WORK {
                    return Err("composition work budget exceeded".into());
                }
                profiles.push(normalized);
            }
            paths += usize::from(profiles.len() != before);
        }
        // Sum in a canonical order, even after a column or vocabulary permutation.
        profiles.sort_by(|a, b| a.partial_cmp(b).expect("finite frequencies"));
        let mut vectors = vec![vec![0.; n]; m];
        let mut digest = Sha256::new();
        digest.update(b"jcube-composition-v1\0");
        digest.update((n as u64).to_le_bytes());
        for (&id, &index) in &self.anchors {
            if index < n {
                digest.update(id.to_le_bytes());
            }
        }
        // Fit on training rows exclusively. A query-only symbol cannot
        // change the learned basis or the model fingerprint.
        let mut fingerprints = Vec::new();
        for profile in &profiles {
            let mut basis = vec![0.; n];
            for &(i, p) in profile.iter().take_while(|(i, _)| *i < n) {
                basis[i] = p;
            }
            let mean = basis.iter().sum::<f64>() / n as f64;
            for x in &mut basis {
                *x -= mean;
            }
            let norm = basis.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut feature = Sha256::new();
            for x in &mut basis {
                *x /= norm;
                feature.update(x.to_le_bytes());
            }
            fingerprints.push(feature.finalize());
            for &(i, p) in profile {
                for (z, &x) in vectors[i].iter_mut().zip(&basis) {
                    *z += p * x;
                }
            }
        }
        fingerprints.sort_unstable();
        for f in fingerprints {
            digest.update(f);
        }
        Ok(RelationEmbedding {
            anchors: self.anchors,
            vectors,
            training_sha256: format!("{:x}", digest.finalize()),
            features: profiles.len(),
            paths,
            train: n,
        })
    }
}

impl RelationEmbedding {
    pub fn vector(&self, id: u64) -> Option<&[f64]> {
        self.anchors.get(&id).map(|&i| self.vectors[i].as_slice())
    }

    /// Compare correct and crossed pairings without materializing a dense
    /// matrix of anchor pairs. Return a tie when cancellation dominates.
    pub fn swaps(&self, other: &Self, pairs: &[u64]) -> Result<(usize, usize), String> {
        if self.anchors != other.anchors || self.train != other.train {
            return Err("different composition anchors or folds".into());
        }
        let mut seen = BTreeSet::new();
        for id in pairs {
            if !seen.insert(id) || self.anchors.get(id).is_none_or(|&i| i < self.train) {
                return Err("invalid held-out composition keys".into());
            }
        }
        let mut wins = 0;
        let mut losses = 0;
        for pair in pairs.as_chunks::<2>().0 {
            let i = self.anchors[&pair[0]];
            let j = self.anchors[&pair[1]];
            let mut sum = 0.;
            let mut magnitude = 0.;
            for k in 0..self.train {
                let term = (self.vectors[i][k] - self.vectors[j][k])
                    * (other.vectors[i][k] - other.vectors[j][k]);
                sum += term;
                magnitude += term.abs();
            }
            let epsilon = 64. * f64::EPSILON * self.train as f64 * (1. + magnitude);
            wins += usize::from(sum > epsilon);
            losses += usize::from(sum < -epsilon);
        }
        Ok((wins, losses))
    }
}

/// Fit [`RelationEncoder`] over an Arrow IPC stream of `(anchor, path, value)` UInt64 batches
/// and return an Arrow IPC stream of `(anchor, is_train, embedding)` with training receipt metadata.
pub fn relation_encode_ipc(
    train_ids: &[u64],
    query_ids: &[u64],
    observations_ipc: &[u8],
) -> Result<Vec<u8>, String> {
    let mut encoder = RelationEncoder::new(train_ids, query_ids)?;
    if !observations_ipc.is_empty() {
        let reader = StreamReader::try_new(Cursor::new(observations_ipc), None)
            .map_err(|e| format!("relation observations Arrow IPC read failed: {e}"))?;
        for batch in reader {
            let batch =
                batch.map_err(|e| format!("relation observations batch decode failed: {e}"))?;
            encoder.observe(&batch)?;
        }
    }
    let emb = encoder.fit()?;
    let dim = i32::try_from(emb.train).map_err(|_| "train anchor count overflow".to_string())?;
    let mut anchors = Vec::with_capacity(emb.anchors.len());
    let mut is_train = Vec::with_capacity(emb.anchors.len());
    let mut flat = Vec::with_capacity(emb.anchors.len() * emb.train);
    for (&anchor_id, &idx) in &emb.anchors {
        anchors.push(anchor_id);
        is_train.push(idx < emb.train);
        flat.extend_from_slice(&emb.vectors[idx]);
    }
    let item_field = Arc::new(Field::new("item", DataType::Float64, false));
    let mut meta = HashMap::new();
    meta.insert("jcube.training_sha256".to_string(), emb.training_sha256);
    meta.insert("jcube.features".to_string(), emb.features.to_string());
    meta.insert("jcube.paths".to_string(), emb.paths.to_string());
    meta.insert("jcube.train_anchors".to_string(), emb.train.to_string());
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("anchor", DataType::UInt64, false),
            Field::new("is_train", DataType::Boolean, false),
            Field::new(
                "embedding",
                DataType::FixedSizeList(item_field.clone(), dim),
                false,
            ),
        ],
        meta,
    ));
    let flat_arr: ArrayRef = Arc::new(Float64Array::from(flat));
    let fsl = FixedSizeListArray::try_new(item_field, dim, flat_arr, None)
        .map_err(|e| format!("relation embedding list build failed: {e}"))?;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(anchors)) as ArrayRef,
            Arc::new(BooleanArray::from(is_train)) as ArrayRef,
            Arc::new(fsl) as ArrayRef,
        ],
    )
    .map_err(|e| format!("relation embedding output batch failed: {e}"))?;

    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut out, &schema)
            .map_err(|e| format!("relation embedding IPC writer init failed: {e}"))?;
        writer
            .write(&batch)
            .map_err(|e| format!("relation embedding IPC write failed: {e}"))?;
        writer
            .finish()
            .map_err(|e| format!("relation embedding IPC finish failed: {e}"))?;
    }
    Ok(out)
}

/// Pure-Rust C-ABI entrypoint for [`relation_encode_ipc`].
///
/// Fails closed on null pointers with non-zero lengths, misaligned `*const u64` pointers,
/// or buffer lengths exceeding `isize::MAX`.
///
/// # Safety
/// `train_ptr`, `query_ptr`, and `obs_ptr` must be valid, properly aligned slices of their
/// respective lengths (or null when length is 0).
#[no_mangle]
pub unsafe extern "C" fn jcube_relation_encode_ipc(
    train_ptr: *const u64,
    train_len: usize,
    query_ptr: *const u64,
    query_len: usize,
    obs_ptr: *const u8,
    obs_len: usize,
) -> IpcBuffer {
    catch_unwind(AssertUnwindSafe(|| {
        if (train_ptr.is_null() && train_len != 0)
            || (query_ptr.is_null() && query_len != 0)
            || (obs_ptr.is_null() && obs_len != 0)
        {
            return IpcBuffer::err(
                "null pointer with non-zero length in jcube_relation_encode_ipc",
            );
        }
        let max_u64_len = (isize::MAX as usize) / std::mem::size_of::<u64>();
        if train_len > max_u64_len || query_len > max_u64_len || obs_len > isize::MAX as usize {
            return IpcBuffer::err("slice length overflow in jcube_relation_encode_ipc");
        }
        if (train_len != 0 && !train_ptr.is_aligned())
            || (query_len != 0 && !query_ptr.is_aligned())
        {
            return IpcBuffer::err("unaligned u64 pointer in jcube_relation_encode_ipc");
        }
        let train_ids = if train_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(train_ptr, train_len) }
        };
        let query_ids = if query_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(query_ptr, query_len) }
        };
        let obs_bytes = if obs_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(obs_ptr, obs_len) }
        };
        match relation_encode_ipc(train_ids, query_ids, obs_bytes) {
            Ok(bytes) => IpcBuffer::ok(bytes),
            Err(msg) => IpcBuffer::err(msg),
        }
    }))
    .unwrap_or_else(|_| IpcBuffer::err("panic in jcube_relation_encode_ipc"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::ArrayRef;
    use std::sync::Arc;

    fn batch(rows: &[(u64, u64, Option<u64>)]) -> RecordBatch {
        RecordBatch::try_from_iter([
            (
                "anchor",
                Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.0))) as ArrayRef,
            ),
            (
                "path",
                Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.1))),
            ),
            (
                "value",
                Arc::new(UInt64Array::from_iter(rows.iter().map(|r| r.2))),
            ),
        ])
        .unwrap()
    }
    fn learn(recode: u64, crossed: bool, chunk: usize) -> RelationEmbedding {
        let mut e = RelationEncoder::new(&[1, 2, 4, 3], &[6, 5]).unwrap();
        let mut rows = vec![];
        for id in 1..=6 {
            let flip = u64::from(crossed && id > 4);
            rows.push((id, 10 + recode, Some(recode + ((id + flip) % 2))));
            rows.push((id, 12, Some(id))); // unique IDs cannot help
            rows.push((id, 13, None));
            rows.push((id, 14, Some(8))); // constant
        }
        if recode > 0 {
            rows.reverse();
        }
        for part in rows.chunks(chunk) {
            e.observe(&batch(part)).unwrap();
        }
        e.fit().unwrap()
    }
    #[test]
    fn schema_recoding_and_query_swap() {
        let a = learn(0, false, 1);
        let b = learn(100, false, 8);
        let c = learn(300, true, 5);
        assert_eq!(a.paths, 1);
        assert_eq!(a.features, 2);
        assert_eq!(a.vector(5), b.vector(5));
        assert_eq!(a.training_sha256, b.training_sha256);
        assert_eq!(b.training_sha256, c.training_sha256);
        assert_eq!(a.swaps(&b, &[6, 5]).unwrap(), (1, 0));
        assert_eq!(a.swaps(&c, &[6, 5]).unwrap(), (0, 1));
        assert!(a.swaps(&b, &[1, 2]).is_err());
        assert!(a.swaps(&b, &[5, 5]).is_err());
    }
    #[test]
    fn conditional_mass_survives_batch_boundaries() {
        let mut e = RelationEncoder::new(&[1, 2, 3, 4], &[5, 6]).unwrap();
        let rows = [
            (1, 0, Some(1)),
            (2, 0, Some(1)),
            (3, 0, Some(2)),
            (4, 0, Some(2)),
            (5, 0, Some(2)),
            (5, 0, Some(1)),
            (6, 0, Some(2)),
            (6, 0, Some(1)),
        ];
        e.observe(&batch(&rows)).unwrap();
        e.observe(&batch(&[(6, 0, Some(1))])).unwrap();
        let a = e.fit().unwrap();
        assert_eq!(a.vector(5), Some([0.; 4].as_slice()));
        assert!(a.vector(6).unwrap()[0] > 0.);
    }
    #[test]
    fn rejects_leaks_and_malformed_batches() {
        assert!(RelationEncoder::new(&[1, 2], &[2]).is_err());
        let mut e = RelationEncoder::new(&[1, 2], &[3]).unwrap();
        assert!(e.observe(&batch(&[(4, 0, Some(3))])).is_err());
        let b = batch(&[(1, 0, None)]);
        assert!(e.observe(&b.project(&[0, 2, 1]).unwrap()).is_err());
        assert!(e.observe(&b.project(&[1, 2]).unwrap()).is_err());
    }

    #[test]
    fn relation_encode_ipc_roundtrip() {
        let rows = [
            (1, 10, Some(100)),
            (2, 10, Some(100)),
            (3, 10, Some(200)),
            (4, 10, Some(200)),
            (5, 10, Some(100)),
            (6, 10, Some(200)),
        ];
        let b = batch(&rows);
        let mut ipc_bytes = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut ipc_bytes, &b.schema()).unwrap();
            w.write(&b).unwrap();
            w.finish().unwrap();
        }
        let out = relation_encode_ipc(&[1, 2, 3, 4], &[5, 6], &ipc_bytes).unwrap();
        let mut rdr = StreamReader::try_new(Cursor::new(out), None).unwrap();
        let schema = rdr.schema();
        assert_eq!(
            schema.metadata().get("jcube.paths").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            schema.metadata().get("jcube.features").map(String::as_str),
            Some("2")
        );
        let res = rdr.next().unwrap().unwrap();
        assert_eq!(res.num_rows(), 6);
    }

    #[test]
    fn relation_encode_c_abi_rejects_null_and_misaligned() {
        let null_err = unsafe {
            jcube_relation_encode_ipc(
                std::ptr::null(),
                2,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
            )
        };
        assert_ne!(null_err.status, 0);
        crate::jcube_ipc_free_buffer(null_err);

        let buf = [0_u8; 32];
        let unaligned = unsafe { buf.as_ptr().add(1).cast::<u64>() };
        let align_err = unsafe {
            jcube_relation_encode_ipc(unaligned, 2, std::ptr::null(), 0, std::ptr::null(), 0)
        };
        assert_ne!(align_err.status, 0);
        crate::jcube_ipc_free_buffer(align_err);
    }
}
