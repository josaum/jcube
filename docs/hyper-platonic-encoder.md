# HyperPlatonic-JEPA: LLM-Generated Weights & Fast-Weight Temporal Encoding

Implemented in [`event_jepa_cube/hyper_encoder.py`](../event_jepa_cube/hyper_encoder.py)
and benchmarked in [`examples/hyper_platonic_hospital.py`](../examples/hyper_platonic_hospital.py)
head-to-head against the GRU baseline ([platonic-hospital-jepa.md](platonic-hospital-jepa.md))
on the exact same `GOHOSP-CNU` (`22,342` admissions) and `GHO-BRADESCO` (`8,327`
admissions) cohorts from `data/aggregated_fixed_union.db`.

## Research Basis & Architecture

Recent 2025–2026 work replaces static token-ID lookup tables and fixed RNN hidden
states with hypernetwork-generated parameters and online fast weights:

- **LLM-to-Weight Schema Compiler (`SchemaToWeightHypernet` & `PerceiverLoRAHypernet`):**
  Inspired by *Text-to-LoRA* (`arXiv:2506.06105`), *Doc-to-LoRA*
  (`arXiv:2602.15902`), *SHINE* (ICML 2026), *Infinite-Parameter LLMs*
  (`arXiv:2609.18842`), *MotherNet* (`arXiv:2312.08598`), and *Relational
  Transformers* (`RT-v1` `arXiv:2510.06377`, `RT-J` `arXiv:2610.17867`). Each
  distinct hospital code is resolved to a Portuguese catalog card (from
  `agg_tb_capta_cfg_*` / `agg_tb_cfg_*` and cleaned `ds_descricao_proced`,
  resolving `1,436/1,456` (`98.6%`) `GOHOSP-CNU` codes and `684/685` (`99.9%`)
  `GHO-BRADESCO` codes), embedded once with frozen
  `intfloat/multilingual-e5-small` (`614241f622f5`, 384-dim, cached locally),
  and compiled in one forward pass into per-code `(token_emb, key, value,
  decay_rate)` weights plus a rank-8 domain LoRA update $\Delta W_h$ via
  Perceiver cross-attention.
- **Surprise-Gated Fast-Weight Memory (`FastWeightTemporalMemory`):**
  Inspired by *LaCT / Test-Time Training* (`arXiv:2505.23884`), irregular
  events update an associative matrix state $M_i \in \mathbb{R}^{16 \times 16}$
  in $O(1)$ per event with continuous-time multi-scale decay and a surprise-gated
  delta rule ($\eta_i \in (0, 0.5)$ on residual $v_i - M_i^\top k_i$), paired
  with an IDF-weighted semantic skip branch.
- **Objective & Regularization:** Asymmetric prefix-to-full temporal JEPA
  prediction + masked future-event fast-weight retrieval + exact
  `CorrelatedSIGReg(rho=0.0)`, `SACReg(eps=5e-3)`, and `NormReg` from
  [`event_jepa_cube/regularizers.py`](../event_jepa_cube/regularizers.py),
  guided by Balestriero & LeCun's Platonic JEPA theorem (`arXiv:2610.39302`).

## Reproduce

```sh
.venv/bin/python -m examples.hyper_platonic_hospital --db data/aggregated_fixed_union.db > docs/benchmarks/hyper-platonic-hospital.json
.venv/bin/pytest tests/test_hyper_encoder.py -v
```

See [hyper-platonic-hospital.json](benchmarks/hyper-platonic-hospital.json) for full per-seed outputs.

## Head-to-Head Results (`GOHOSP-CNU` test, `N = 3,361`, seeds `42, 43, 44`)

### 1. Alignment, spectral rank, and retrieval (`chance MRR = 0.00259`)

| Model / Arm | Align RMSE ↓ | Eff. rank A / B ↑ | B→A MRR ↑ | A→B MRR ↑ |
| --- | ---: | ---: | ---: | ---: |
| Prior GRU JEPA (`matched_admission`, dim 16) | 1.139 ± 0.047 | 3.64 / 9.27 | 0.00387 ± 0.00097 | 0.00428 ± 0.00036 |
| **HP-JEPA `matched_admission` (dim 32)** | 1.463 ± 0.011 | **19.56 / 23.52** | 0.00412 ± 0.00076 | 0.00410 ± 0.00010 |
| HP-JEPA `same_observation` | 1.463 ± 0.021 | 18.92 / **25.44** | **0.00457 ± 0.00058** | 0.00413 ± 0.00056 |
| HP-JEPA `shuffled_admission` | 1.520 ± 0.006 | 19.50 / 22.54 | 0.00361 ± 0.00036 | **0.00478 ± 0.00060** |
| HP-JEPA `paired_multimodal` (joint A+B) | **1.438 ± 0.024** | 18.71 / 20.74 | 0.00375 ± 0.00075 | 0.00442 ± 0.00116 |

### 2. Downstream clinical tasks (`GOHOSP-CNU` test)

Median-label MAE: `4.325 ± 0.039`d (`@128`), `4.303`d (`@full`).

| Model / Method | LOS MAE @128 ↓ | LOS MAE @full ↓ | Prolonged AUC @128 ↑ | Prolonged AUC @full ↑ |
| --- | ---: | ---: | ---: | ---: |
| Prior GRU `matched` A→B (transfer) | 5.740 ± 0.988 | 5.365 ± 0.983 | 0.516 ± 0.010 | 0.521 ± 0.057 |
| Prior GRU `matched` B→A (transfer) | 4.678 ± 0.652 | 4.267 ± 0.066 | 0.580 ± 0.055 | 0.634 ± 0.030 |
| **HP-JEPA `matched` A→B (transfer)** | **5.319 ± 0.653** | **4.253 ± 0.046** | 0.533 ± 0.040 | **0.612 ± 0.006** |
| **HP-JEPA `matched` B→A (transfer)** | 5.373 ± 0.880 | 4.276 ± 0.072 | 0.565 ± 0.020 | 0.617 ± 0.011 |
| HP-JEPA `same_observation` A→B / B→A | 5.941 / 5.497 | 4.314 / 4.269 | 0.517 / 0.550 | 0.603 / 0.615 |
| HP-JEPA `shuffled_admission` A→B / B→A | 5.704 / 5.500 | 4.250 / 4.277 | **0.542** / 0.553 | **0.613** / 0.619 |
| HP-JEPA `paired_multimodal` A→B / B→A | 5.900 / 4.955 | 4.330 / **4.209** | 0.535 / **0.584** | 0.609 / **0.646** |
| HP-JEPA `matched` A→A / B→B (direct) | 6.096 / 4.735 | 4.077 / 4.128 | 0.536 / **0.570** | **0.692** / 0.653 |
| Prior GRU `matched` A→A / B→B (direct) | 4.226 / 4.446 | 4.075 / 4.159 | 0.615 / 0.592 | 0.690 / 0.637 |
| `raw_bow_a` / `raw_bow_b` (baseline) | **4.163 / 4.507** | **4.052 / 4.103** | **0.611** / 0.559 | 0.691 / **0.716** |

### 3. Zero-shot cross-hospital transfer (`GOHOSP-CNU` → `GHO-BRADESCO`, `N = 8,327`)

| Evaluation | LOS MAE (all / holdout) ↓ | Prolonged AUC (all / holdout) ↑ |
| --- | ---: | ---: |
| Prior GRU `matched` A→B (zero-shot) | 4.399 / 4.057 | 0.485 / 0.489 |
| HP-JEPA `matched` A→A (zero-shot) | 3.504 / — | **0.584** / — |
| HP-JEPA `matched` B→B (zero-shot) | 3.802 / 3.629 | 0.517 / 0.496 |
| HP-JEPA `matched` A→B (zero-shot) | 3.878 / 3.688 | 0.499 / 0.473 |
| HP-JEPA `paired_multimodal` A→B (zero-shot) | 4.757 / 4.652 | 0.510 / 0.492 |
| Target median baseline | **3.409 / 3.145** | — |
| Target `raw_bow_b` @128 (CNU vocab, holdout) | — / 3.197 | — / **0.509** |
| Target `raw_bow_b` @128 (BRADESCO native vocab, holdout) | — / 3.177 | — / **0.508** |

## Predeclared Gate Verdicts & Honest Diagnosis

All six predeclared gates returned **`False`**:

| Gate | Verdict | Evidence |
| --- | --- | --- |
| `beats_bow_view_b_auc_full` | **FAIL** | HP-JEPA View B improved over GRU (`0.653` vs `0.637`), but did not beat `raw_bow_b` (`0.716`). |
| `alignment_beats_controls` | **FAIL** | `same_observation` had lower RMSE (`1.4630` vs `1.4634`) and higher B→A MRR (`0.00457` vs `0.00412`); `shuffled_admission` had higher A→B MRR (`0.00478` vs `0.00410`). |
| `transfer_los_beats_controls_and_median_at_128` | **FAIL** | `matched_admission` (`5.319`d / `5.373`d) did not beat median (`4.325`d); ZCA-whitened 32-dim features overfit ridge at `N=32/128`. |
| `transfer_auc_beats_controls_at_128` | **FAIL** | `matched_admission` A→B AUC (`0.533`) was below `0.55` and below `shuffled_admission` (`0.542`). |
| `cross_hospital_b_to_b_beats_median_and_auc` | **FAIL** | Zero-shot View B on `GHO-BRADESCO` (`3.802`d MAE, `0.517` AUC) did not clear `3.409`d median / `0.60` AUC. |
| `cross_hospital_a_to_b_beats_median` | **FAIL** | Zero-shot A→B on `GHO-BRADESCO` (`3.878`d MAE, `0.499` AUC) did not clear `3.409`d median / `0.55` AUC. |

### What Actually Changed vs. What Still Blocks Full Proof

1. **Rank collapse is solved, and cross-modal A→B transfer jumped `+0.091` AUC:** Effective rank climbed from `3.64 / 9.27` (GRU) to **`19.56 / 23.52`**, View A→B AUC at `full` jumped from `0.521` to **`0.612`** (MAE `5.365`d → **`4.253`d**, beating median), View B direct AUC rose from `0.637` to **`0.653`**, and zero-shot `GOHOSP-CNU → GHO-BRADESCO` View A reached **`0.584` AUC** (`4.40` → `3.50`d MAE).
2. **ZCA whitening in 32 dims hurt low-label ridge (`@32` and `@128`):** Equalizing low-variance ZCA directions inflated ridge variance (`a_to_a_mae_128` jumped to `6.096`d vs `4.077`d at `full`; `b_to_a_mae_32` hit `27.32`d). Low-budget probes need either unwhitened/PCA-truncated features or stronger L2 regularization.
3. **Why View B still trails `raw_bow_b` (`0.653` vs `0.716`) and `matched_admission` ties controls:** A `32`-dim bottleneck trained purely self-supervised cannot preserve all `1,427` procedural/exam distinctions as cleanly as a `132`-dim frequency vector when `3,305` labels are available; meanwhile `same_observation` and `shuffled_admission` inherit the exact same frozen `multilingual-e5-small` semantic topology and IDF skip branch.
4. **`GHO-BRADESCO` day-3 View B has almost no day-3 LOS signal:** Even a supervised `128`-label `raw_bow_b` model trained on `GHO-BRADESCO`'s **own native vocabulary** scored `0.508 ± 0.056` AUC (`3.177`d MAE vs `3.145`d median). Proving zero-shot cross-hospital transfer on View B requires either a richer target hospital (`GHO-PETROBRAS` / `PASA`) or a target clinical endpoint with actual day-3 signal (such as Glosa or 7-day readmission).
