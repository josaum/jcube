//! Check factorization of a required decision through a finite projection.
//! IDs must be exact, injectively interned symbols in their respective scopes.
//! Embedding coordinates, hashes and approximate neighbors are not IDs.
use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, StringArray, UInt64Array};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use std::collections::BTreeMap;
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::Arc;

use crate::IpcBuffer;

const MAX_ORIGINS: usize = 1 << 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Witness {
    pub projection: u64,
    pub origins: [u64; 2],
    pub required: [u64; 2],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Finding {
    Collision(Witness),
    Incomplete,
    PreservedOnSupport,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Report {
    pub required: usize,
    pub paired: usize,
    pub extra: usize,
    pub complete: bool,
    pub finding: Finding,
}

/// Feed obligations independently from projected observations. This avoids
/// dropping uncovered origins in an inner join. Both maps are single-valued.
#[derive(Default)]
pub struct DecisionAudit {
    required: BTreeMap<u64, u64>,
    observed: BTreeMap<u64, u64>,
}

fn ingest(map: &mut BTreeMap<u64, u64>, batch: &RecordBatch, name: &str) -> Result<(), String> {
    if batch.num_columns() != 2 || batch.num_rows() > MAX_ORIGINS {
        return Err("invalid decision batch".into());
    }
    let column = |i, expected: &str| {
        (batch.schema().field(i).name() == expected)
            .then(|| batch.column(i).as_any().downcast_ref::<UInt64Array>())
            .flatten()
            .filter(|a| a.null_count() == 0)
            .ok_or_else(|| format!("expected non-null UInt64 {expected}"))
    };
    let keys = column(0, "origin")?;
    let values = column(1, name)?;
    // Validate the whole batch before changing accumulated support.
    let mut additional = BTreeMap::new();
    for (&k, &v) in keys.values().iter().zip(values.values()) {
        if let Some(old) = map.get(&k).or_else(|| additional.get(&k)) {
            if *old != v {
                return Err("conflicting decision map".into());
            }
        } else {
            if map.len() + additional.len() >= MAX_ORIGINS {
                return Err("decision support budget exceeded".into());
            }
            additional.insert(k, v);
        }
    }
    map.extend(additional);
    Ok(())
}
impl DecisionAudit {
    /// (origin, required) from an independent obligation stream.
    pub fn require(&mut self, batch: &RecordBatch) -> Result<(), String> {
        ingest(&mut self.required, batch, "required")
    }
    /// (origin, projection) after the final map, including any compositions.
    pub fn observe(&mut self, batch: &RecordBatch) -> Result<(), String> {
        ingest(&mut self.observed, batch, "projection")
    }
    /// The caller supplies completeness of the independently attested support.
    /// A real counterexample survives missing rows. Silence on partial support
    /// never becomes a positive result, even if the observed keys coincide.
    pub fn finish(self, support_complete: bool) -> Report {
        let mut classes = BTreeMap::new();
        let mut witness = None;
        let mut paired = 0;
        for (&origin, &required) in &self.required {
            let Some(&projection) = self.observed.get(&origin) else {
                continue;
            };
            paired += 1;
            let (first, decision) = *classes.entry(projection).or_insert((origin, required));
            if decision != required && witness.is_none() {
                witness = Some(Witness {
                    projection,
                    origins: [first, origin],
                    required: [decision, required],
                });
            }
        }
        let required = self.required.len();
        let extra = self.observed.len() - paired;
        let complete = support_complete && required != 0 && paired == required && extra == 0;
        let finding = match witness {
            Some(w) => Finding::Collision(w),
            None if complete => Finding::PreservedOnSupport,
            None => Finding::Incomplete,
        };
        Report {
            required,
            paired,
            extra,
            complete,
            finding,
        }
    }
}

/// Execute [`DecisionAudit`] over two Arrow IPC streams (`required` and `observed`) and return
/// a single-row Arrow IPC stream describing the finding and deterministic collision witness.
pub fn decision_audit_ipc(
    required_ipc: &[u8],
    observed_ipc: &[u8],
    support_complete: bool,
) -> Result<Vec<u8>, String> {
    let mut audit = DecisionAudit::default();

    if !required_ipc.is_empty() {
        let reader = StreamReader::try_new(Cursor::new(required_ipc), None)
            .map_err(|e| format!("required Arrow IPC read failed: {e}"))?;
        for batch in reader {
            let batch =
                batch.map_err(|e| format!("required Arrow IPC batch decode failed: {e}"))?;
            audit.require(&batch)?;
        }
    }

    if !observed_ipc.is_empty() {
        let reader = StreamReader::try_new(Cursor::new(observed_ipc), None)
            .map_err(|e| format!("observed Arrow IPC read failed: {e}"))?;
        for batch in reader {
            let batch =
                batch.map_err(|e| format!("observed Arrow IPC batch decode failed: {e}"))?;
            audit.observe(&batch)?;
        }
    }

    let report = audit.finish(support_complete);
    let (finding_str, has_witness, w_proj, w_oa, w_ob, w_ra, w_rb) = match report.finding {
        Finding::PreservedOnSupport => (
            "preserved_on_support",
            false,
            0_u64,
            0_u64,
            0_u64,
            0_u64,
            0_u64,
        ),
        Finding::Incomplete => ("incomplete", false, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64),
        Finding::Collision(w) => (
            "collision",
            true,
            w.projection,
            w.origins[0],
            w.origins[1],
            w.required[0],
            w.required[1],
        ),
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("finding", DataType::Utf8, false),
        Field::new("required", DataType::UInt64, false),
        Field::new("paired", DataType::UInt64, false),
        Field::new("extra", DataType::UInt64, false),
        Field::new("complete", DataType::Boolean, false),
        Field::new("has_witness", DataType::Boolean, false),
        Field::new("witness_projection", DataType::UInt64, false),
        Field::new("witness_origin_a", DataType::UInt64, false),
        Field::new("witness_origin_b", DataType::UInt64, false),
        Field::new("witness_required_a", DataType::UInt64, false),
        Field::new("witness_required_b", DataType::UInt64, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![finding_str])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![report.required as u64])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![report.paired as u64])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![report.extra as u64])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![report.complete])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![has_witness])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![w_proj])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![w_oa])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![w_ob])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![w_ra])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![w_rb])) as ArrayRef,
        ],
    )
    .map_err(|e| format!("decision audit output batch failed: {e}"))?;

    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut out, &schema)
            .map_err(|e| format!("decision audit IPC writer init failed: {e}"))?;
        writer
            .write(&batch)
            .map_err(|e| format!("decision audit IPC write failed: {e}"))?;
        writer
            .finish()
            .map_err(|e| format!("decision audit IPC finish failed: {e}"))?;
    }
    Ok(out)
}

/// Pure-Rust C-ABI entrypoint for [`decision_audit_ipc`].
///
/// Fails closed on null pointers with non-zero lengths, out-of-range buffer sizes,
/// or invalid boolean flags (`support_complete > 1`).
///
/// # Safety
/// `req_ptr` and `obs_ptr` must be valid byte slices of their respective lengths (or null if length is 0).
#[no_mangle]
pub unsafe extern "C" fn jcube_decision_audit_ipc(
    req_ptr: *const u8,
    req_len: usize,
    obs_ptr: *const u8,
    obs_len: usize,
    support_complete: u32,
) -> IpcBuffer {
    catch_unwind(AssertUnwindSafe(|| {
        if support_complete > 1 {
            return IpcBuffer::err("invalid support_complete flag; expected 0 or 1");
        }
        if (req_ptr.is_null() && req_len != 0) || (obs_ptr.is_null() && obs_len != 0) {
            return IpcBuffer::err("null pointer with non-zero length in jcube_decision_audit_ipc");
        }
        if req_len > isize::MAX as usize || obs_len > isize::MAX as usize {
            return IpcBuffer::err("buffer length exceeds isize::MAX in jcube_decision_audit_ipc");
        }
        let req_bytes = if req_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(req_ptr, req_len) }
        };
        let obs_bytes = if obs_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(obs_ptr, obs_len) }
        };
        match decision_audit_ipc(req_bytes, obs_bytes, support_complete != 0) {
            Ok(bytes) => IpcBuffer::ok(bytes),
            Err(msg) => IpcBuffer::err(msg),
        }
    }))
    .unwrap_or_else(|_| IpcBuffer::err("panic in jcube_decision_audit_ipc"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::ArrayRef;
    use std::sync::Arc;

    fn rows(column: &str, ids: &[u64], values: &[u64]) -> RecordBatch {
        RecordBatch::try_from_iter([
            (
                "origin",
                Arc::new(UInt64Array::from(ids.to_vec())) as ArrayRef,
            ),
            (column, Arc::new(UInt64Array::from(values.to_vec()))),
        ])
        .unwrap()
    }
    fn obligations() -> DecisionAudit {
        let mut check = DecisionAudit::default();
        check
            .require(&rows("required", &[11, 12, 13], &[71, 72, 71]))
            .unwrap();
        check
    }
    #[test]
    fn composition_can_destroy_a_sufficient_projection() {
        // 11 -> 4 -> 9, 12 -> 5 -> 9, 13 -> 4 -> 9.
        let first = [4_u64, 5, 4];
        let mut exact = obligations();
        exact
            .observe(&rows("projection", &[11, 12, 13], &first))
            .unwrap();
        assert_eq!(exact.finish(true).finding, Finding::PreservedOnSupport);
        let mut merged = obligations();
        let second = BTreeMap::from([(4, 9), (5, 9)]);
        let composed = first.map(|k| second[&k]);
        merged
            .observe(&rows("projection", &[12, 13], &composed[1..]))
            .unwrap();
        merged
            .observe(&rows("projection", &[11], &composed[..1]))
            .unwrap();
        let report = merged.finish(true);
        assert!(report.complete);
        assert_eq!(
            report.finding,
            Finding::Collision(Witness {
                projection: 9,
                origins: [11, 12],
                required: [71, 72]
            })
        );
    }
    #[test]
    fn zero_based_classes_are_exact_symbols() {
        // Equal terminal wealth, different drawdown decisions. Class 0
        // is a real symbol in all three scopes, never a missing-value tag.
        let mut audit = DecisionAudit::default();
        audit.require(&rows("required", &[0, 1], &[0, 1])).unwrap();
        audit
            .observe(&rows("projection", &[0, 1], &[0, 0]))
            .unwrap();
        assert_eq!(
            audit.finish(true).finding,
            Finding::Collision(Witness {
                projection: 0,
                origins: [0, 1],
                required: [0, 1],
            })
        );
    }

    #[test]
    fn coverage_and_collision_are_independent() {
        let mut check = obligations();
        check
            .observe(&rows("projection", &[11, 13], &[4, 4]))
            .unwrap();
        assert_eq!(check.finish(true).finding, Finding::Incomplete);
        let mut check = obligations();
        check
            .observe(&rows("projection", &[11, 12, 13], &[4, 5, 4]))
            .unwrap();
        assert_eq!(check.finish(false).finding, Finding::Incomplete);
        let mut check = obligations();
        check
            .observe(&rows("projection", &[11, 12], &[4, 4]))
            .unwrap();
        let report = check.finish(false);
        assert!(!report.complete);
        assert!(matches!(report.finding, Finding::Collision(_)));
        assert_eq!(
            DecisionAudit::default().finish(true).finding,
            Finding::Incomplete
        );
    }
    #[test]
    fn reject_conflicts_and_foreign_support() {
        let mut check = obligations();
        assert!(check
            .require(&rows("required", &[14, 12], &[91, 71]))
            .is_err());
        assert!(check.observe(&rows("required", &[11], &[4])).is_err());
        check
            .observe(&rows("projection", &[11, 12, 13, 14], &[4, 5, 4, 6]))
            .unwrap();
        let r = check.finish(true);
        assert_eq!((r.required, r.paired, r.extra), (3, 3, 1));
        assert_eq!(r.finding, Finding::Incomplete);
    }

    #[test]
    fn decision_audit_ipc_roundtrip_collision_and_preserved() {
        let pack = |b: &RecordBatch| -> Vec<u8> {
            let mut out = Vec::new();
            let mut w = StreamWriter::try_new(&mut out, &b.schema()).unwrap();
            w.write(b).unwrap();
            w.finish().unwrap();
            out
        };
        let req = pack(&rows("required", &[11, 12, 13], &[71, 72, 71]));
        let ok_obs = pack(&rows("projection", &[11, 12, 13], &[4, 5, 4]));
        let res_ok = decision_audit_ipc(&req, &ok_obs, true).unwrap();
        let mut rdr = StreamReader::try_new(Cursor::new(res_ok), None).unwrap();
        let b_ok = rdr.next().unwrap().unwrap();
        assert_eq!(
            b_ok.column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "preserved_on_support"
        );
        assert!(!b_ok
            .column(5)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .value(0));

        let bad_obs = pack(&rows("projection", &[11, 12, 13], &[9, 9, 9]));
        let res_bad = decision_audit_ipc(&req, &bad_obs, true).unwrap();
        let mut rdr_bad = StreamReader::try_new(Cursor::new(res_bad), None).unwrap();
        let b_bad = rdr_bad.next().unwrap().unwrap();
        assert_eq!(
            b_bad
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "collision"
        );
        assert_eq!(
            b_bad
                .column(6)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0),
            9
        );
        assert_eq!(
            b_bad
                .column(7)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0),
            11
        );
        assert_eq!(
            b_bad
                .column(8)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0),
            12
        );
    }

    #[test]
    fn decision_audit_c_abi_rejects_malformed_and_frees_cleanly() {
        let null_err =
            unsafe { jcube_decision_audit_ipc(std::ptr::null(), 8, std::ptr::null(), 0, 1) };
        assert_ne!(null_err.status, 0);
        crate::jcube_ipc_free_buffer(null_err);

        let flag_err =
            unsafe { jcube_decision_audit_ipc(std::ptr::null(), 0, std::ptr::null(), 0, 2) };
        assert_ne!(flag_err.status, 0);
        crate::jcube_ipc_free_buffer(flag_err);

        let empty_ok =
            unsafe { jcube_decision_audit_ipc(std::ptr::null(), 0, std::ptr::null(), 0, 1) };
        assert_eq!(empty_ok.status, 0);
        crate::jcube_ipc_free_buffer(empty_ok);
    }
}
