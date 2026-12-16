//! Check factorization of a required decision through a finite projection.
//! IDs must be exact, injectively interned symbols in their respective scopes.
//! Embedding coordinates, hashes and approximate neighbors are not IDs.
use arrow_array::{Array, RecordBatch, UInt64Array};
use std::collections::BTreeMap;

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
}
