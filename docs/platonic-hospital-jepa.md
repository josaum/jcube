# Multi-view JCube JEPA benchmark on hospital timelines

This experiment scales the hospital paired-view test from the [285-admission
snapshot pilot](platonic-hospital.md) to **22,342** `GOHOSP-CNU` admissions and
**8,327** `GHO-BRADESCO` admissions in `data/aggregated_fixed_union.db`, using a
neural temporal encoder (`TemporalJEPAEncoder`) regularized with
`event_jepa_cube.regularizers.WeakSIGReg` and evaluated across three seeds
(`42, 43, 44`).

## Protocol

- **Cohort and landmark:** Read `agg_tb_capta_internacao_cain` directly in
  DuckDB (read-only). Require `in_situacao = 2`, unambiguous admission and
  patient IDs, a unique calendar date on `DH_FINALIZACAO`, and stay length
  between `> 3` and `<= 365` days. Select the earliest qualifying admission per
  scoped patient. The prediction landmark is **3 days (72 hours)** after
  admission; the targets are remaining calendar days (`DH_FINALIZACAO::DATE`
  minus `(admitted + 3 days)::DATE`) and prolonged stay (`remaining_days >= 7`).
  *(Caveat: `DH_FINALIZACAO` is an operational administrative finalization
  timestamp in the warehouse rather than `DH_DESOSPITALIZACAO` from
  `agg_tb_capta_evo_status_caes`; across overlapping `GOHOSP-CNU` records their
  median absolute difference is 2 days.)*
- **Two disjoint multi-stream views** in `[admitted, admitted + 3 days)` using
  availability guard `greatest(occurred, dh_cadastro, updated) < admitted + 3d`
  and duplicate-observation screening:
  - **View A (Care/Clinical Operations, 30 vocab tokens):** `evolution`
    (`caev.fl_evolucao`), `bed` (`cahl.id_cd_origem`), `intervention`
    (`cait.fl_tipo`).
  - **View B (Diagnostics, Procedures & Devices, 132 vocab tokens):**
    `procedure` (`ccli.ds_codigo_proced`), `device` (`cidi.id_cd_tipo_dispositivo`),
    `exam` (`caex.id_cd_tipo_exame`), `specialist` (`caae.id_cd_especialidade`).
  - Require `>= 2` distinct availability timestamps in **both** View A and
    View B.
- **Chronological 4-way split with 3-day embargoes:**
  - Encoder: `12,229` (`2019-01-15` to `2023-06-08`)
  - Alignment (unlabeled): `3,333` (`2023-06-12` to `2023-11-16`)
  - Probe: `3,305` (`2023-11-20` to `2024-10-05`)
  - Test: `3,361` (`2024-10-09` to `2026-03-09`; median remaining stay `3.0`d,
    p90 `13.0`d, `21.78%` prolonged stays `>= 7`d)
- **Encoders and pairing controls:** Fit vocabularies (`<= 128` frequent codes +
  rare buckets per family) on the encoder split only. For each modality
  independently, train a causal GRU (`latent_dim = 16`, `epochs = 12`,
  `AdamW lr=2e-3`) minimizing `MSE(z_left, z_right) + 0.05 * WeakSIGReg(z) +
  0.1 * mean(z)^2` under three pairing rules:
  1. `matched_admission`: split each admission's distinct timestamps in that
     modality into earlier vs. later halves (using relative within-slice
     `log1p(dt_hours)` so absolute clock time does not leak).
  2. `same_observation`: two independent `0.25` token-drop views of the full
     3-day sequence.
  3. `shuffled_admission`: earlier half of admission `i` paired with later half
     of a deranged admission `perm[i]`.
- **Alignment and downstream probes:** Center embeddings by the encoder-cohort
  mean, fit orthogonal Procrustes `R` (`B -> A`) on the unlabeled alignment
  split, and score bidirectional cosine retrieval, remaining-stay ridge MAE, and
  prolonged-stay logistic ROC-AUC at `32`, `128`, and `full` (`3,305`) probe
  labels against median and `raw_bow` baselines. Also evaluate zero-shot
  inductive transfer (`GOHOSP-CNU` frozen vocabularies, encoders, `R`, and
  full-probe A head) on `8,327` `GHO-BRADESCO` admissions.

## Reproduce

```sh
.venv/bin/python -m examples.platonic_hospital_jepa --db data/aggregated_fixed_union.db > docs/benchmarks/platonic-hospital-jepa.json
.venv/bin/pytest tests/test_platonic_hospital_jepa.py -v
```

See [platonic-hospital-jepa.json](benchmarks/platonic-hospital-jepa.json) for full per-seed outputs.

## Results (mean ± SD across seeds 42, 43, 44)

### 1. Alignment, retrieval, and representation rank (`GOHOSP-CNU` test, `N = 3,361`)

| Pairing rule | Align RMSE ↓ | Eff. rank A / B ↑ | B→A MRR ↑ | A→B MRR ↑ | B→A / A→B Recall@10 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `matched_admission` | 1.139 ± 0.047 | 3.64 / 9.27 | 0.00387 ± 0.00097 | 0.00428 ± 0.00036 | 0.48% / 0.56% |
| `same_observation` | **1.053 ± 0.049** | **7.36 / 10.59** | **0.00388 ± 0.00048** | 0.00409 ± 0.00049 | 0.45% / 0.51% |
| `shuffled_admission` | 1.120 ± 0.063 | 4.17 / 9.49 | 0.00363 ± 0.00047 | **0.00440 ± 0.00019** | 0.37% / **0.61%** |
| *Chance baseline* | — | — | *0.00259* | *0.00259* | *0.30% / 0.30%* |

### 2. Downstream clinical tasks (`GOHOSP-CNU` test)

At `128` probe labels (median-label MAE = `4.325 ± 0.039` days; `full` median MAE = `4.303` days):

| Method / View | LOS MAE @128 ↓ | LOS MAE @full ↓ | Prolonged AUC @128 ↑ | Prolonged AUC @full ↑ |
| --- | ---: | ---: | ---: | ---: |
| `matched_admission` A→B (transfer) | 5.740 ± 0.988 | 5.365 ± 0.983 | 0.516 ± 0.010 | 0.521 ± 0.057 |
| `matched_admission` B→A (transfer) | 4.678 ± 0.652 | 4.267 ± 0.066 | 0.580 ± 0.055 | 0.634 ± 0.030 |
| `same_observation` A→B (transfer) | **4.593 ± 0.014** | **4.485 ± 0.072** | **0.540 ± 0.053** | **0.528 ± 0.086** |
| `same_observation` B→A (transfer) | **4.604 ± 0.609** | **4.218 ± 0.075** | **0.637 ± 0.008** | 0.633 ± 0.020 |
| `shuffled_admission` A→B (transfer) | 5.254 ± 0.587 | 5.515 ± 0.588 | 0.536 ± 0.028 | 0.513 ± 0.005 |
| `shuffled_admission` B→A (transfer) | 5.950 ± 2.774 | 4.250 ± 0.119 | 0.554 ± 0.085 | 0.610 ± 0.057 |
| `matched_admission` A→A (direct) | 4.226 ± 0.100 | 4.075 ± 0.008 | **0.615 ± 0.004** | 0.690 ± 0.006 |
| `matched_admission` B→B (direct) | 4.446 ± 0.236 | 4.159 ± 0.027 | 0.592 ± 0.036 | 0.637 ± 0.014 |
| `raw_bow_a` (direct baseline) | **4.163 ± 0.069** | **4.052** | 0.611 ± 0.029 | 0.691 |
| `raw_bow_b` (direct baseline) | 4.507 ± 0.176 | 4.103 | 0.559 ± 0.049 | **0.716** |

### 3. Zero-shot cross-hospital transfer (`GOHOSP-CNU` → `GHO-BRADESCO`, `N = 8,327`)

| Evaluation | LOS MAE ↓ | Prolonged AUC ↑ | B→A / A→B MRR ↑ |
| --- | ---: | ---: | ---: |
| Zero-shot A→B transfer (all `8,327`) | 4.399 ± 0.855 | 0.485 ± 0.015 | — |
| Target median baseline (all `8,327`) | **3.409** | — | — |
| Zero-shot A→B transfer (30% holdout, `2,499`) | 4.057 ± 0.897 | 0.489 ± 0.031 | 0.00433 / 0.00343 *(chance 0.00336)* |
| Target median baseline (holdout) | **3.145** | — | — |
| Target `raw_bow_b` @128 labels (holdout, CNU vocab) | 3.197 ± 0.047 | 0.509 ± 0.046 | — |

## Gate verdicts and diagnosis

| Predeclared gate | Result | Why |
| --- | --- | --- |
| `alignment_beats_controls` | **FAIL** | `same_observation` had lower alignment RMSE (`1.053` vs `1.139`) and higher B→A MRR (`0.00388` vs `0.00387`); `shuffled_admission` had higher A→B MRR (`0.00440` vs `0.00428`). |
| `transfer_los_beats_controls_and_median_at_128` | **FAIL** | Both `matched_admission` transfer directions (`5.740`d / `4.678`d) failed to beat median (`4.325`d) and `same_observation` (`4.593`d / `4.604`d). |
| `transfer_auc_beats_controls_at_128` | **FAIL** | `matched_admission` A→B AUC (`0.516`) was below the `0.55` threshold and below both controls (`0.540` / `0.536`); `same_observation` B→A (`0.637`) beat `matched_admission` B→A (`0.580`). |
| `cross_hospital_beats_median` | **FAIL** | Zero-shot `GOHOSP-CNU -> GHO-BRADESCO` transfer (`4.399`d MAE, `0.485` AUC) performed worse than `GHO-BRADESCO` median (`3.409`d) and near chance on AUC. |

### What this proves and what is still missing

1. **The data and single-modality signal are real:** Moving from the 285-row
   pilot to `22,342` admissions raised direct within-modality prolonged-stay
   ROC-AUC to `0.690` (View A) and `0.637` (View B), and beat the median LOS
   baseline (`4.075`d / `4.159`d vs. `4.303`d).
2. **Independent within-modality JEPA encoders did not produce Platonic
   cross-modal alignment on real hospital streams:** Even though retrieval sat
   slightly above chance (`0.0039`–`0.0043` vs. `0.00259`), `matched_admission`
   did not beat `same_observation` or `shuffled_admission`. Two concrete bottlenecks
   stand out:
   - **View A representational bottleneck:** View A only has 30 distinct tokens,
     and splitting its early/late timestamps compressed its effective rank to
     `3.64` (vs. `7.36` under `same_observation`), starving A→B transfer.
   - **Representation quality vs. bag-of-words:** At `full` labels on View B,
     simple `raw_bow_b` scored `0.716` AUC and `4.103`d MAE, beating the
     `TemporalJEPAEncoder` (`0.637` AUC, `4.159`d MAE). Self-supervised temporal
     pooling lost rare diagnostic/procedure codes that bag-of-words preserved.
3. **Cross-hospital coding shift remains unbridged:** Even a supervised 128-label
   `raw_bow_b` baseline on `GHO-BRADESCO` using `GOHOSP-CNU`'s View B vocabulary
   scored only `0.509` AUC, indicating that hospital-specific procedure/exam codes
   do not transfer without a shared clinical ontology or cross-hospital
   normalization.
4. **Remote V7 cluster gaps remain open:** Downstream Glosa/LOS clinical probes
   on the trained `GHO-BRADESCO` V7 L4 checkpoint (`docs/FULL_TRAINING_AND_FUSED_HASH.md`)
   and full `35.2M`-node graph training for the compact-tensor changes in
   `event_jepa_cube/scale_pipeline_v7.py` cannot be run locally without cluster
   access and remain unverified.

> **Follow-up:** [hyper-platonic-encoder.md](hyper-platonic-encoder.md) tests
> `HyperPlatonicEncoder` (LLM-generated code weights + Perceiver LoRA +
> fast-weight temporal memory) on these exact cohorts. It eliminates rank
> collapse (`19.56 / 23.52` vs `3.64 / 9.27`), raises `full` A→B AUC from
> `0.521` to `0.612`, and reaches `0.584` zero-shot View A AUC on `GHO-BRADESCO`,
> while diagnosing why `raw_bow_b` (`0.716` AUC) and the `128`-label gates
> remain open.
