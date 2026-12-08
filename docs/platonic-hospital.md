# Platonic representations on the hospital DuckDB warehouse

This retrospective pilot tests whether repeat observations in two structured
hospital streams yield transferable representations. The warehouse coverage
screen selected GOHOSP-CNU, which had the most eligible admissions after
requiring two observations in each stream and excluding clinical evolution
records explicitly linked to a bed record by evolution ID. This selection
used coverage only.

## Cohort and target

- Read `data/aggregated_fixed_union.db` directly in DuckDB, read-only.
- Use `agg_tb_capta_internacao_cain` for admissions and
  `agg_tb_capta_evo_status_caes.DH_DESOSPITALIZACAO` for recorded discharge.
  Require status 2, a unique admission timestamp, patient and discharge
  calendar date in the scoped source, and discharge after the landmark
  calendar day. Use the earliest qualifying admission per scoped patient.
- The prediction landmark is seven days after admission. Select the two
  latest distinct eligible records from each of two streams, clinical
  evolution assessments (`agg_tb_capta_evolucao_caev`) and bed history
  (`agg_tb_capta_hist_leitos_cahl`). Both event time and the latest known
  creation or update timestamp must precede the landmark. Exclude records
  with conflicting duplicate IDs and evolution observations linked to
  eligible bed history. The label is the difference in calendar days from
  landmark to recorded discharge.
- Inputs are allowlisted structured codes and flags from the observation
  streams. The model receives no identifiers, text, dates, duration fields,
  discharge status or projected discharge. Report the time spans of the
  selected observations so the coarseness of the seven-day state is visible.

## Comparison

Order by admission day and split approximately 50/15/15/20 into encoder,
alignment, probe and test cohorts, keeping calendar-day ties together.
Fit categorical vocabularies and remove redundant feature directions on
the encoder cohort. Take the latest observation from each stream for
alignment and evaluation. Fit the two whitened linear encoders independently
using the existing synthetic experiment's solver. The training-only schema
preflight found three supported evolution levels, all from `FL_EVOLUCAO`,
and eight bed levels, all from `ID_CD_ORIGEM`. Use two latent dimensions so
the solver can select directions on both sides. The planned three dimensions
were reduced before any held-out scores were available.
Compare distinct observations from the same admission with two corrupted
copies of one observation and distinct observations shuffled across
admissions. Each condition sees exactly the same corrupted endpoints. A
second-checkpoint control requires more repeat coverage than this cohort has.

Fit the orthogonal map using only unlabeled paired alignment anchors. Test
alignment RMSE and paired retrieval on the held-out admissions. Repeat the
probe with 16 and 32 source labels under seeds 42–46, compare both transfer
directions with directly supervised same-modality heads and a median
baseline. Fit ridge to log-one-plus remaining calendar days and score
absolute error in calendar days. A positive transfer result requires lower
matched-pair MAE than both pairing controls in both directions at 16 labels,
plus better alignment RMSE and retrieval.

This pilot covers selected longer stays with sufficiently dense records at
one source. The two tables describe different aspects of an admission, can
share a care workflow, and provide only a coarse proxy for common state.
The timestamp screen cannot recover earlier versions of overwritten records.
Results are retrospective and use an operational recorded-discharge label.

## Results

```sh
python -m examples.platonic_hospital --db data/aggregated_fixed_union.db
python -m pytest tests/test_platonic_hospital.py -q
```

The query yielded 285 admissions from 285 scoped patients. The chronological
cohorts contained 142 admissions for encoder fitting, 42 for unlabeled
alignment, 43 for supervised probes and 58 for testing. The test cohort starts
in May 2017 and ends in May 2024. In that cohort the median recorded remaining
stay was 4 calendar days. The [aggregate and per-seed output](benchmarks/platonic-views-hospital.json)
reproduced byte-for-byte on a second run.

| Training pairs | Alignment RMSE ↓ | Bed-to-clinical retrieval MRR ↑ | Clinical-to-bed MAE ↓ | Bed-to-clinical MAE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Same admission, distinct records | 1.54 | 0.035 | 4.57 days | 5.80 days |
| Two corruptions of one record | 1.94 | 0.035 | 5.22 days | 4.75 days |
| Shuffled admissions | 1.61 | 0.035 | 4.69 days | 4.92 days |

Means are over five draws of 16 source labels and endpoint corruptions on
one fixed holdout. The median-label baseline had **4.11 days MAE**. With 32
source labels it scored 4.30, while matched-admission transfer scored 5.10
clinical-to-bed and 4.34 bed-to-clinical. The pilot failed the directional
check. Lower alignment error came with essentially flat retrieval and no
transfer improvement over the median baseline.

Over the cohort, the four selected observations covered a median of 120 hours.
The gap between the latest clinical record and latest bed record was 72 hours
at the median and 120 hours at the 90th percentile. After feature selection,
the 58 test admissions had only three distinct clinical input vectors and
eight bed vectors. The data therefore test coarse within-admission pairing
under sparse features. A test of shared clinical state requires richer,
contemporaneous independent observations.

> **Follow-up:** [platonic-hospital-jepa.md](platonic-hospital-jepa.md) evaluates
> nonlinear `TemporalJEPAEncoder` models with `WeakSIGReg` across two disjoint
> multi-stream suites on 22,342 `GOHOSP-CNU` admissions and zero-shot inductive
> transfer to 8,327 `GHO-BRADESCO` admissions.
