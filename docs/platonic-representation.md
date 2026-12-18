# Testing JCube's Platonic representation thesis

JCube's hypothesis is that independently trained encoders can recover a shared
entity-state representation from different observation modalities when their
positive pairs relate the same underlying states. The aim is to reuse a
prediction head across modalities with a small labeling budget.

[Balestriero and LeCun, §2 and Appendix A](https://arxiv.org/pdf/2610.39302#page=3)
give a population result under specific assumptions, including shared pair
distributions and optima unique up to rotation. Their whitened squared-error
objective provides an exact linear reference experiment. This experiment
measures finite-sample alignment and transfer under known observation noise.

## Protocol

Generate two checkpoints per synthetic admission from stable and time-varying
latent factors. Render every checkpoint in two modalities with different
linear observation maps, independent observation-specific nuisance and
measurement noise. The label is a synthetic remaining-stay proxy generated
from the latent state and separate noise. Inputs contain neither labels nor
admission identifiers. Keep both checkpoints of each admission in the same
split, in order of admission. Use distinct cohorts for encoder fitting,
orthogonal alignment, probe supervision and held-out scoring.

Fit each modality separately. Minimize the mean squared difference between
paired embeddings subject to zero mean and identity covariance over the
training endpoints. Whiten the training inputs, then use the lowest
eigenvectors of the covariance of the whitened pair differences. This solves
the stated finite-sample linear problem. Render two observations per state
and apply two independent corruptions to each. Use both observations as
first endpoints and reuse exactly the same second endpoints across all
conditions. The pairing changes only their assignment. Keep the output
dimension, number of pairs and solver fixed across four pairing rules:

| Rule | Second endpoint |
| --- | --- |
| Matched state | A separately rendered observation of the same checkpoint |
| Same observation | A second corruption of the first rendering |
| Wrong checkpoint | An independent rendering of the other checkpoint of the same admission |
| Shuffled state | An independent rendering from a different admission |

Fit one orthogonal map from modality B to A without outcome labels. Report
held-out alignment RMSE, whether B retrieves the correct checkpoint of the
same admission, and remaining-stay MAE after transferring an A-only ridge head
to B. At each label budget also score A-to-A and a B-only head fitted with the
same labeled anchors. Report per-seed scores and across-seed means and sample
standard deviations. Fix the five seeds and budgets before running. The
predeclared directional check is lower alignment RMSE, higher checkpoint
accuracy and lower transfer MAE for matched-state views than for each control
at the smallest label budget, using means across seeds.

The matched-state experiment is the test of the pairing rule. The generated
data deliberately satisfy a shared-state model, and each modality can in
principle recover all four shared factors. Real systems can have asynchronous
and missing views, correlated errors, source-specific state, or labels that
depend on information unique to one modality. The experiment supplies no
hospital accuracy, external validation, or Kumo comparison.

## Reproduce and inspect the results

```sh
python -m examples.platonic_views
python -m pytest tests/test_platonic_views.py -q
```

The [run output](benchmarks/platonic-views-synthetic.json) contains the full
configuration and per-seed scores. The table shows the mean and sample
standard deviation for five seeds on a CPU with NumPy 2.4.3. Every seed
scores both checkpoints of 400 held-out admissions.

| Pairing rule | Alignment RMSE ↓ | Checkpoint accuracy ↑ | Transfer MAE with 16 source labels ↓ |
| --- | ---: | ---: | ---: |
| Matched state | 0.285 ± 0.020 | 93.4% ± 0.7 pp | 0.532 ± 0.061 |
| Same observation | 1.386 ± 0.014 | 50.4% ± 2.0 pp | 1.723 ± 0.093 |
| Wrong checkpoint | 0.388 ± 0.032 | 86.8% ± 1.7 pp | 0.690 ± 0.043 |
| Shuffled state | 1.171 ± 0.081 | 54.5% ± 4.7 pp | 1.490 ± 0.265 |

Matched state passed the directional check. With 16 labels, its direct
B-only head had 0.530 MAE and its transfer head had 0.532. The transfer
head used zero B outcome labels and 400 paired, unlabeled calibration
checkpoints. At 64 and 256 source labels, transfer MAE fell to 0.436 and
0.423. These figures describe a synthetic label proxy.

## Hospital data feasibility

A read-only aggregate query on the local `data/aggregated_fixed_union.db`
checked the first 24 hours of admissions with one unambiguous
`DH_ADMISSAO_HOSP` for each `(source_db, ID_CD_INTERNACAO)` in
`agg_tb_capta_internacao_cain`. For notes and vitals in
`agg_tb_capta_evolucao_caev`, the estimated availability time was the latest
of the event, creation and available update timestamps. A note required
nonempty `DS_OBS` or `DS_DESCRICAO_EVOLUCAO`. A vital required a positive
systolic pressure, heart rate or oximetry field. For exam codes in
`agg_tb_capta_av_exame_caex`, the query required both performed and creation
timestamps by the cutoff and a non-null exam type. The counts use distinct
source evolution or exam IDs within each modality.

| Candidate observations | Admissions with at least one record |
| --- | ---: |
| Notes | 4,490 |
| Selected vital fields | 274 |
| Coded exams | 10,587 |
| Notes and selected vital fields | 0 |
| Notes and coded exams | 984 |
| At least two notes and two coded exams | 2 |

Coverage for the inspected fields is insufficient for the planned pairing
and holdout protocol. The availability timestamps are a conservative
screening proxy. This query establishes overlap for the inspected fields and
window, and leaves observation independence and actual discharge-label
semantics open. No hospital model was fit.

The separate [hospital DuckDB pilot](platonic-hospital.md) tests a day-seven
landmark and two structured streams with more repeat coverage.

## Full-Scale Flickr30k Proof & Pure-Rust Zero-`torch` Engine (`HYP-015`)

For the full 29,000-image Karpathy Flickr30k replication of
`arXiv:2610.39302v1` (200-epoch BERT-S vs. frozen DINOv2 ViT-B/14, Theorem 3
$\rho_{32}$ verification, $N$-scaling sweep, custom Triton Epps–Pulley SIGReg,
and pure-Rust CPU distillation reaching `34.7%` R@1 / `FOSCTTM 0.0134` at
`38k–317k seq/s` with zero PyTorch), see
[`docs/research/hyp015-platonic-jepa-gpu-to-rust.md`](research/hyp015-platonic-jepa-gpu-to-rust.md)
and the four pure-Rust Arrow IPC kernels in `rust/src/platonic.rs`
(`fit_multi_view_spectral_jepa`, `PlatonicStaticEncoder.fit_distill`,
`PlatonicStaticEncoder.encode_csr_arrow`, and `epps_pulley_sigreg_native`).
