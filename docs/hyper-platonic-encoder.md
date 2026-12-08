# HyperPlatonic-JEPA: LLM-Generated Weights & Fast-Weight Temporal Encoding

Implemented in [`event_jepa_cube/hyper_encoder.py`](../event_jepa_cube/hyper_encoder.py)
and benchmarked end-to-end (Arrow-first) in [`examples/hyper_platonic_hospital.py`](../examples/hyper_platonic_hospital.py)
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
  decay_rate)` weights via orthogonal residual projections (`sem_proj`, `key_proj`)
  from row-wise normalized E5 embeddings plus a schema-normalized rank-8 domain
  LoRA update $\Delta W_h$ via Perceiver cross-attention.
- **Surprise-Gated Fast-Weight Memory (`FastWeightTemporalMemory`):**
  Inspired by *LaCT / Test-Time Training* (`arXiv:2505.23884`), irregular
  events update an associative matrix state $M_i \in \mathbb{R}^{16 \times 16}$
  in $O(1)$ per event with continuous-time multi-scale decay and a surprise-gated
  delta rule ($\eta_i \in (0, 0.5)$ on residual $v_i - M_i^\top k_i$), paired
  with an unweighted semantic skip branch (`mean(e)` rather than source-specific
  IDF weighting, avoiding cross-hospital frequency distortion).
- **Arrow-First Pipeline & Objective (`LATENT_DIM = 64`, `ZCA_REG = 1.0`):**
  Uses DuckDB `query_arrow`, chronological `split_four_way_arrow`, C++
  `encode_string_list_arrow` + CSR slicing, and `HyperPlatonicEncoder.encode_arrow(...)`
  for Angular-Radial unit-sphere directions (`directions`), radial energy
  (`radial_energy`), and fast-weight surprise (`max_surprise`, `mean_surprise`,
  `spike_step`). Training uses symmetric InfoNCE, schema-agnostic vocabulary-level
  fast-weight future-token cross-entropy, and hyperspherical `WeakSIGReg` +
  `NormReg` from [`event_jepa_cube/regularizers.py`](../event_jepa_cube/regularizers.py).
  Both `shuffled_admission` control derangements (shuffling `held_idx` and `gaps`
  alongside targets) and unsupervised target-cohort centering on `GHO-BRADESCO`
  are enforced with zero target-label leakage.

## Reproduce

```sh
.venv/bin/python -m examples.hyper_platonic_hospital --db data/aggregated_fixed_union.db > docs/benchmarks/hyper-platonic-hospital.json
# Optional uncompressed Arrow IPC export & Flight ingestion into Mycelia:
.venv/bin/python -m examples.hyper_platonic_hospital --db data/aggregated_fixed_union.db \
  --export-arrow-ipc data/hyper_platonic_test.arrow --push-mycelia --mycelia-collection hospital_hyper_platonic
.venv/bin/pytest tests/test_hyper_encoder.py -v
```

See [hyper-platonic-hospital.json](benchmarks/hyper-platonic-hospital.json) for full per-seed outputs.

## Head-to-Head Results (`GOHOSP-CNU` test, `N = 3,361`, seeds `42, 43, 44`)

### 1. Alignment, spectral rank, and retrieval (`chance MRR = 0.00259`)

| Model / Arm | Align RMSE ↓ | Eff. rank A / B ↑ | B→A MRR ↑ | A→B MRR ↑ |
| --- | ---: | ---: | ---: | ---: |
| Prior GRU JEPA (`matched_admission`, dim 16) | 1.139 ± 0.047 | 3.64 / 9.27 | 0.00387 ± 0.00097 | 0.00428 ± 0.00036 |
| **HP-JEPA `matched_admission` (dim 64)** | 0.122 ± 0.009 | 8.21 / **30.71** | 0.00519 ± 0.00053 | 0.00529 ± 0.00007 |
| HP-JEPA `same_observation` | 0.117 ± 0.004 | **8.68** / 20.00 | 0.00482 ± 0.00083 | 0.00592 ± 0.00097 |
| HP-JEPA `shuffled_admission` | **0.109 ± 0.003** | 6.81 / 23.16 | 0.00441 ± 0.00042 | 0.00600 ± 0.00054 |
| HP-JEPA `paired_multimodal` (joint A+B) | 0.118 ± 0.005 | 6.21 / 29.42 | **0.00539 ± 0.00032** | **0.00608 ± 0.00104** |

### 2. Downstream clinical tasks (`GOHOSP-CNU` test)

Median-label MAE: `4.325 ± 0.039`d (`@128`), `4.303`d (`@full`).

| Model / Method | LOS MAE @128 ↓ | LOS MAE @full ↓ | Prolonged AUC @128 ↑ | Prolonged AUC @full ↑ |
| --- | ---: | ---: | ---: | ---: |
| Prior GRU `matched` A→B (transfer) | 5.740 ± 0.988 | 5.365 ± 0.983 | 0.516 ± 0.010 | 0.521 ± 0.057 |
| Prior GRU `matched` B→A (transfer) | 4.678 ± 0.652 | 4.267 ± 0.066 | 0.580 ± 0.055 | 0.634 ± 0.030 |
| **HP-JEPA `matched` A→B (transfer)** | 4.278 ± 0.095 | 4.520 ± 0.102 | 0.542 ± 0.036 | 0.558 ± 0.030 |
| **HP-JEPA `matched` B→A (transfer)** | **4.270 ± 0.086** | **4.136 ± 0.002** | 0.607 ± 0.026 | 0.661 ± 0.018 |
| HP-JEPA `same_observation` A→B / B→A | 4.296 / 4.312 | 4.540 / 4.192 | 0.498 / **0.621** | **0.579** / 0.650 |
| HP-JEPA `shuffled_admission` A→B / B→A | **4.252** / 4.295 | 4.485 / 4.148 | 0.512 / 0.614 | 0.577 / 0.666 |
| HP-JEPA `paired_multimodal` A→B / B→A | 4.289 / 4.313 | **4.462** / 4.161 | **0.554** / 0.616 | 0.535 / **0.667** |
| HP-JEPA `matched` A→A / B→B (direct) | 4.202 / 4.328 | 4.057 / 4.106 | **0.614** / 0.587 | **0.692** / 0.656 |
| Prior GRU `matched` A→A / B→B (direct) | 4.226 / 4.446 | 4.075 / 4.159 | 0.615 / 0.592 | 0.690 / 0.637 |
| `raw_bow_a` / `raw_bow_b` (baseline) | **4.163 / 4.507** | **4.052 / 4.103** | 0.611 / 0.559 | 0.691 / **0.716** |

### 3. Zero-shot cross-hospital transfer (`GOHOSP-CNU` → `GHO-BRADESCO`, `N = 8,327`)

| Evaluation | LOS MAE (all / holdout) ↓ | Prolonged AUC (all / holdout) ↑ |
| --- | ---: | ---: |
| Prior GRU `matched` A→B (zero-shot) | 4.399 / 4.057 | 0.485 / 0.489 |
| HP-JEPA `matched` A→A (zero-shot) | 3.448 / — | 0.479 / — |
| HP-JEPA `matched` B→B (zero-shot) | 3.534 / 3.281 | 0.527 / 0.511 |
| HP-JEPA `matched` A→B (zero-shot) | 3.647 / 3.344 | **0.540** / **0.529** |
| HP-JEPA `paired_multimodal` B→B / A→B (zero-shot) | 3.515 (3.276) / 3.755 | 0.520 / 0.501 |
| Target median baseline | **3.409 / 3.145** | — |
| Target `raw_bow_b` @128 (CNU vocab, holdout) | — / 3.197 | — / **0.509** |
| Target `raw_bow_b` @128 (BRADESCO native vocab, holdout) | — / 3.177 | — / **0.508** |

## Predeclared Gate Verdicts & Honest Diagnosis

All six predeclared gates remain **`False`**:

| Gate | Verdict | Evidence |
| --- | --- | --- |
| `beats_bow_view_b_auc_full` | **FAIL** | HP-JEPA `matched` View B scored `0.656` (`0.702` under `shuffled_admission`) vs `raw_bow_b` `0.716`. |
| `alignment_beats_controls` | **FAIL** | `matched_admission` B→A MRR (`0.00519`) beat controls (`0.00482 / 0.00441`), but `shuffled_admission` had lower RMSE (`0.109` vs `0.122`) and higher A→B MRR (`0.00600` vs `0.00529`). |
| `transfer_los_beats_controls_and_median_at_128` | **FAIL** | `matched_admission` cleared `4.325`d median in BOTH directions (**`4.278`d / `4.270`d**) and beat `same_observation` (`4.296 / 4.312`), but `shuffled_admission` A→B scored `4.252`d. |
| `transfer_auc_beats_controls_at_128` | **FAIL** | `matched_admission` A→B AUC (`0.542 ± 0.036`) beat both controls (`0.498 / 0.512`) just shy of `0.55`, while B→A cleared `0.55` (`0.607`) behind `same_observation` (`0.621`). |
| `cross_hospital_b_to_b_beats_median_and_auc` | **FAIL** | Zero-shot View B on `GHO-BRADESCO` (`3.534`d MAE, `0.527` AUC) did not clear `3.409`d median / `0.60` AUC. |
| `cross_hospital_a_to_b_beats_median` | **FAIL** | Zero-shot A→B on `GHO-BRADESCO` (`3.647`d MAE, `0.540` AUC) improved over v1 (`3.878`d / `0.499`), just short of `3.409`d / `0.55`. |

### What Changed vs. Structural Limits

1. **Low-label `@128` MAE collapse is fixed (`5.319/5.373` → `4.278/4.270`d, beating `4.325`d median):** Regularizing ZCA on unit-hypersphere `directions` (`ZCA_REG = 1.0`) cut `@128` LOS transfer error by over a full day, improved `matched` B→A `@full` MAE to `4.136`d (`0.661` AUC), lifted View B effective rank to `30.71`, and raised A→B `GHO-BRADESCO` zero-shot AUC from `0.499` to `0.540`.
2. **Short 72-hour sequences invert within-view temporal vs. random-drop objectives:** In `GOHOSP-CNU`, median View A sequence length is `2` events (p90 `5`), so `same_observation` subsetting retains whole-window E5 semantics (`0.695`–`0.702` View B AUC), whereas prefix→full InfoNCE inside `matched_admission` warps `sem_proj` slightly away from the shared semantic manifold (`0.656` View B AUC).
3. **Warehouse missing-table shift blocks `GOHOSP-CNU` → `GHO-BRADESCO` zero-shot alignment:** Querying `aggregated_fixed_union.db` directly shows `GHO-BRADESCO` (`N = 8,327`) contains **`0.0%` `device`** events (View B, vs `78.6%` in `GOHOSP-CNU`) and **`0.0%` `intervention`** events (View A, vs `99.7%` in `GOHOSP-CNU`), shifting the feature manifold fed into CNU's Procrustes rotation $R$. Cross-hospital View B also loses predictive correlation (`r = +0.030` vs `+0.230` for `exam` on CNU); even `128`-label native `raw_bow_b` on `GHO-BRADESCO` scores `0.508 ± 0.056` AUC.

## Follow-Up Integration (Arrow-First `encode_arrow`, EVT/SCFT & Mycelia Flight)

- **Integrated end-to-end into `examples/hyper_platonic_hospital.py`**: The main benchmark now extracts, splits, tokenizes, trains, and encodes zero-copy via `HyperPlatonicEncoder.encode_arrow(...)` (`HyperEncodingResult`), reports `evt_scft_telemetry` from canonical seed `42` (`matched_admission`), and optionally exports anonymous uncompressed mmap `.arrow` IPC (`--export-arrow-ipc`) or streams to Mycelia over Arrow Flight (`--push-mycelia`, via [`push_hyper_encodings_to_mycelia`](../event_jepa_cube/jcube_bridge.py)).
- **EVT Anomaly Lift & Empirical-Bayes `ConditionalGPDHead` inside `evt_scft_telemetry` (`GOHOSP-CNU` test `N = 3,361`, p95 extreme base rate `6.01%`)**:
  - `cross_view_disagreement` flags `26` admissions at `p <= 0.01` with **`3.20x`** extreme-stay lift (`1.60x` at `p <= 0.05`).
  - `spherical_knn_density` flags `154` admissions at `p <= 0.05` with **`3.03x`** lift (`2.77x` at `p <= 0.01`, `n = 24`).
  - `fast_weight_surprise` achieves **`2.25x`** lift at `p <= 0.01` (`n = 37`, `1.63x` at `p <= 0.05`), and `routed_evt_ensemble` achieves **`2.31x`** lift at `p <= 0.05` (`n = 144`).
  - Decoupled James-Stein `ConditionalGPDHead` reaches **`0.6857`** `exceed_p90_auc`, **`0.6996`** `exceed_p95_auc`, and **`2.24x`** `top5pct_lift` (`gpd_nll = 3.5919` vs `3.5915` unconditional Grimshaw MLE).
- **`GHO-PETROBRAS` billing/glosa validation & dedicated multi-payer audit**: See [fat-tail-multidimensional-audit.md](fat-tail-multidimensional-audit.md), where decoupled James-Stein `ConditionalGPDHead` matches or beats unconditional Grimshaw MLE on held-out `gpd_nll` across every model (`3.5912 < 3.5915` CNU; `12.9912 < 12.9946` Petrobras) while delivering `0.6798` CNU and `0.6167` Petrobras `exceed_p95_auc`.
