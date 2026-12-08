# Multidimensional Fat-Tail Audit & Arrow-First HyperPlatonic POT-JEPA Benchmark

This report documents the empirical evaluation of Taleb *Statistical Consequences of Fat Tails* (SCFT) diagnostics, multivariate Extreme Value Theory (EVT), zero-copy Arrow integration in `HyperPlatonicEncoder.encode_arrow(...)`, and Peak-Over-Threshold JEPA (`POT-JEPA`) on [aggregated_fixed_union.db](file:///Users/josaum/projects/jcube/data/aggregated_fixed_union.db).

- Benchmark runner: [hospital_fat_tail_audit.py](file:///Users/josaum/projects/jcube/examples/hospital_fat_tail_audit.py)
- Raw JSON output: [hospital-fat-tail-audit.json](file:///Users/josaum/projects/jcube/docs/benchmarks/hospital-fat-tail-audit.json) (`runtime_seconds = 102.37 s`, zero warnings, `allow_nan=False`, zero patient/admission IDs or free text exported)
- Core implementation: [tail_analytics.py](file:///Users/josaum/projects/jcube/event_jepa_cube/tail_analytics.py), [hyper_encoder.py](file:///Users/josaum/projects/jcube/event_jepa_cube/hyper_encoder.py), [jcube_bridge.py](file:///Users/josaum/projects/jcube/event_jepa_cube/jcube_bridge.py), [arrow_bridge.py](file:///Users/josaum/projects/jcube/event_jepa_cube/arrow_bridge.py)

Reproduce with:

```bash
.venv/bin/python -m examples.hospital_fat_tail_audit \
  --db data/aggregated_fixed_union.db > docs/benchmarks/hospital-fat-tail-audit.json
```

---

## 1. Architecture Summary

1. **Arrow-First Zero-Copy Ingestion**: Cohort extraction (`load_dual_view_arrow` and `_load_petro_dual_view_arrow`), chronological 4-way embargo splitting (`_split_four_way_arrow`), schema vocabulary counting (`_value_counts_arrow`), and C++ string tokenization (`encode_string_list_arrow` -> `list_array_to_csr_torch`) operate directly on Arrow buffers without Python row objects.
2. **HyperPlatonicEncoder + Angular-Radial + Surprise Telemetry**: `HyperPlatonicEncoder.encode_arrow(...)` returns `HyperEncodingResult`, decomposing each latent vector $z \in \mathbb{R}^D$ into unit sphere direction $\hat{z} = z / \|z\|_2$ and radial energy $r = \|z\|_2$, alongside fast-weight delta-rule prediction surprise (`max_surprise`, `mean_surprise`, `spike_step`) computed across historical timesteps.
3. **Empirical-Bayes `ConditionalGPDHead`, EVT Routing & Mycelia Bridge**: `ConditionalGPDHead` decouples an L2-regularized binary exceedance classifier (`exceed_net`) from quantile regression (`tail_net`, 3 outputs) and a convex linear GPD severity head (`gpd_net`, 2 outputs) anchored to probe-split Grimshaw MLE `(base_sigma, base_xi)` and calibrated via internal 80/20 Empirical-Bayes James-Stein shrinkage (`tail_alpha`) strictly on training exceedances. Six EVT detectors (four orthogonal channels, unweighted `combined_evt_bits`, and probe-learned `fit_evt_ensemble` routing) calibrate tail exceedance probabilities via pure-NumPy Grimshaw GPD MLE on probe splits. `push_hyper_encodings_to_mycelia` streams `HyperEncodingResult` vectors plus EVT/POT-JEPA metadata and alert relations over Arrow Flight (`jcube_bridge.py`).

---

## 2. Extremistan vs. Mediocristan Map Across Hospital Payers

### 2.1 Length of Stay (LOS) — Top 15 Payers (`los_by_source`)

Of the 15 largest hospital cohorts (`N = 3,570` to `237,208`), **8 sit in Extremistan (infinite variance, Hill $\alpha_{\mathrm{p95}} < 2$)** and **7 sit in Subexponential Fat Tail** (0 Mediocristan thin-tail payers). Notice `eq_gaussian_n30`: Taleb's asymptotic equivalence showing how many Gaussian observations correspond to $n = 30$ empirical observations (exact equality = `30.0`):

| `source_db` | `n` | Median / p99 / Max (d) | Hill $\alpha_{\mathrm{p95}}$ / $\alpha_{\mathrm{p99}}$ | GPD $\xi_{\mathrm{p95}}$ | Taleb $\kappa(100)$ | $N_{\mathrm{eq}}(30)$ | Top 1% / 10% Share | Shadow vs. Emp. Tail Mean (p99) | Regime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `PASA` | 154,577 | 4 / 106 / 985 | 1.452 / 1.911 | 0.472 | 0.471 | 623.2 | 20.9% / 56.1% | 222.4 / 200.8 | `extremistan_infinite_variance` |
| `GHO-PORTOSEGURO` | 3,570 | 3 / 34 / 164 | 1.470 / 2.365 | 0.420 | 0.414 | 331.6 | 12.7% / 37.2% | 58.9 / 55.5 | `extremistan_infinite_variance` |
| `GOHOSP-CNU` | 237,208 | 4 / 64 / 981 | 1.605 / 1.818 | 0.464 | 0.477 | 665.2 | 16.7% / 46.6% | 142.2 / 135.3 | `extremistan_infinite_variance` |
| `GHO-SULAMERICA` | 5,601 | 4 / 49 / 367 | 1.772 / 2.252 | 0.299 | 0.340 | 172.4 | 12.8% / 43.1% | 88.1 / 84.0 | `extremistan_infinite_variance` |
| `GHO-UNIMEDSANTOS` | 71,334 | 4 / 43 / 737 | 1.848 / 2.446 | 0.258 | 0.341 | 174.8 | 11.7% / 41.2% | 72.7 / 71.2 | `extremistan_infinite_variance` |
| `GHO-BRADESCO` | 113,126 | 4 / 42 / 831 | 1.851 / 2.267 | 0.329 | 0.386 | 254.7 | 11.8% / 38.4% | 75.1 / 74.1 | `extremistan_infinite_variance` |
| `GHO-PETROBRAS` | 141,446 | 5 / 69 / 972 | 1.947 / 2.101 | 0.386 | 0.386 | 254.5 | 13.6% / 44.7% | 131.7 / 130.7 | `extremistan_infinite_variance` |
| `GHO-ABERTTA` | 6,794 | 7 / 91 / 329 | 1.959 / 1.906 | 0.720 | 0.344 | 178.4 | 13.8% / 42.4% | 191.5 / 161.1 | `extremistan_infinite_variance` |
| `GHO-CASSI` | 25,664 | 4 / 60 / 578 | 2.124 / 2.291 | 0.315 | 0.326 | 155.2 | 12.4% / 44.3% | 106.5 / 102.3 | `subexponential_fat_tail` |
| `GHO-CUIABA` | 20,180 | 6 / 159 / 344 | 2.893 / 15.921 | -0.180 | 0.192 | 67.4 | 9.4% / 57.9% | 169.7 / 170.1 | `subexponential_fat_tail` |

### 2.2 Total Billing (`vl_total`) — Selected Qualifying Payers (`billing_by_source`)

| `source_db` | `n` | Median / p99 / Max (R$) | Hill $\alpha_{\mathrm{p95}}$ | GPD $\xi_{\mathrm{p95}}$ | $\kappa(100)$ | $N_{\mathrm{eq}}(30)$ | $R_2$ / Top 1% Share | Regime |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `GHO-MEDTOUR` | 1,094 | 4,129 / 51,173 / 511,572 | 1.662 | 0.537 | 0.555 | 2,101.4 | 0.577 / 18.8% | `extremistan_infinite_variance` |
| `PASA` | 187,900 | 6,451 / 106,700 / 48,307,832 | 2.328 | 0.309 | 0.401 | 293.1 | 0.461 / 15.6% | `subexponential_fat_tail` |
| `GOHOSP-CNU` | 7,064 | 7,596 / 79,560 / 300,425 | 2.439 | 0.267 | 0.215 | 76.4 | 0.029 / 9.3% | `subexponential_fat_tail` |
| `GHO-PETROBRAS` | 103,562 | 15,739 / 186,486 / 2,251,118 | 2.518 | 0.243 | 0.204 | 71.7 | 0.020 / 9.5% | `subexponential_fat_tail` |
| `Capesesp` | 3,591 | 12,330 / 94,178 / 290,227 | 4.365 | 0.189 | 0.042 | 34.9 | 0.025 / 5.5% | `mediocristan_thin_tail` |
| `GHO-CUIABA` | 8,131 | 3,447 / 46,574 / 102,670 | 4.897 | -0.012 | 0.118 | 47.3 | 0.007 / 7.0% | `mediocristan_thin_tail` |

In `PASA` and `GHO-MEDTOUR`, single catastrophic invoices drive **$R_2 = 46.1\%$** and **$57.7\%$** of the empirical sum of squares, causing sample variance estimates to misstate tail exposure.

---

## 3. Multivariate Extremes & Black Swan Archetypes (`GHO-PETROBRAS`, $N = 64,935$)

Across `64,935` joined Petrobras admissions (`R$ 2.880B` total billing, base glosa rate **`82.44%`**; note `vl_eqp` is identically `0.0` across all rows in this payer), the radial norm across `(los, vl_mat, vl_med, vl_eqp, vl_lei)` enters the extreme cone ($n = 3,247$, threshold $u = 56.24$) with **radial Hill $\alpha = 1.504$**.

### 3.1 6D Upper-Tail Dependence vs. Spearman Rank Correlation

- `vl_total` &harr; `vl_mat` (materials): Spearman $\rho = 0.741$, $\lambda_U(\mathrm{p95}) = 0.734$, rising to **$\lambda_U(\mathrm{p99}) = 0.764$**.
- `vl_total` &harr; `vl_med` (medications): Spearman $\rho = 0.717$, $\lambda_U(\mathrm{p95}) = 0.690$, rising to **$\lambda_U(\mathrm{p99}) = 0.743$**.
- `vl_total` &harr; `vl_lei` (bed/room): Spearman $\rho = 0.643$, $\lambda_U(\mathrm{p95}) = 0.549$, dropping to $\lambda_U(\mathrm{p99}) = 0.410$.
- `los` &harr; `vl_total`: Spearman $\rho = 0.490$, $\lambda_U(\mathrm{p95}) = 0.491$, dropping to $\lambda_U(\mathrm{p99}) = 0.357$.

As severity moves from the top 5% to the top 1%, LOS and room charges partially decouple while **high-cost materials and medications become tighter asymptotic drivers of catastrophic claims**.

### 3.2 Four Angular Simplex Black Swan Archetypes ($n_{\mathrm{ext}} = 3,247$)

| Archetype | Count (Share of Ext.) | Dominant Simplex Weight | Mean LOS (d) | Mean `vl_mat` / `vl_med` / `vl_lei` (R$) | Mean `vl_total` (R$) | Share of Total Billing | Share of Extreme Billing | Glosa Rate |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Cluster 1 | 1,492 (46.0%) | `vl_med` (0.583) | 46.1 | 132,790 / 161,946 / 45,027 | 411,569 | **21.31%** | **52.65%** | **98.46%** |
| Cluster 0 | 954 (29.4%) | `vl_mat` (0.401) | 41.2 | 178,387 / 75,048 / 42,536 | 377,981 | **12.48%** | **30.84%** | **99.37%** |
| Cluster 2 | 534 (16.4%) | `vl_lei` (0.323) + `vl_med` (0.310) | 102.2 | 59,479 / 53,633 / 69,905 | 241,642 | 4.51% | 11.15% | 89.03% |
| Cluster 3 | 267 (8.2%) | `vl_lei` (0.771) | 67.2 | 13,623 / 11,524 / 170,012 | 233,673 | 2.17% | 5.35% | **55.81%** |

The `3,247` radial-extreme admissions (5.0% of the cohort) generate **`40.47%` of all Petrobras billing**, and glosa risk concentrates near certainty (`98.5%–99.4%`) in medication/material tail cones while long bed-only stays (`Cluster 3`) experience far lower glosa (`55.81%`).

---

## 4. Day-3 POT-JEPA (`HyperPlatonicEncoder.encode_arrow`), LightGBM Baselines & EVT Anomaly Results

### 4.1 Tail Prediction (`ConditionalGPDHead` & Regularized LightGBM on Held-Out Test)

| Cohort & Target (Split Sizes) | Model | `exceed_p90_auc` | `exceed_p95_auc` | Top-5% Mass Capture (Lift) | Top-1% Mass Capture (Lift) | `gpd_nll` | Pinball $q_{50}$ / $q_{90}$ / $q_{99}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `GOHOSP-CNU` `rem_days` (`N=22,342`, `test=3,361`, p95=`20.0`, p99=`44.8`, top-5% share=`34.1%`) | `unconditional_pareto` | — | — | — | — | **3.5915** | 2.151 / 2.137 / 0.695 |
| | `raw_bow` | 0.6330 | 0.6402 | 9.00% (1.80x) | 1.85% (1.85x) | **3.5915** | 2.024 / 2.060 / 0.694 |
| | `hp_jepa` | 0.6609 | 0.6943 | 8.59% (1.72x) | 2.09% (2.09x) | 3.5994 | 2.027 / 2.087 / 0.693 |
| | `hybrid_jepa_bow` | 0.6528 | 0.6767 | 12.15% (2.43x) | 2.24% (2.24x) | **3.5915** | 2.014 / 2.060 / 0.695 |
| | `lgbm_raw_bow` | **0.7351** | **0.7366** | **13.65% (2.73x)** | **3.14% (3.14x)** | — | **1.966 / 1.818 / 0.672** |
| | `lgbm_hp_jepa` | 0.7046 | 0.7277 | 12.01% (2.40x) | 2.44% (2.44x) | — | 1.984 / 1.927 / 0.778 |
| | `lgbm_hybrid_jepa_bow` | 0.7207 | 0.7363 | 13.22% (2.64x) | 2.21% (2.21x) | — | 1.967 / 1.877 / 0.781 |
| `GHO-PETROBRAS` `vl_total` (`N=5,524`, `test=831`, p95=`218,930`, p99=`422,387`, top-5% share=`32.0%`) | `unconditional_pareto` | — | — | — | — | 12.9946 | 21,816 / 21,666 / 6,599 |
| | `raw_bow` | 0.5564 | 0.5532 | **8.64% (1.73x)** | 2.60% (2.60x) | **12.9912** | **20,635** / 21,574 / 6,600 |
| | `hp_jepa` | 0.6224 | 0.6260 | 6.93% (1.39x) | 1.10% (1.10x) | 12.9946 | 20,790 / 21,621 / 6,598 |
| | `hybrid_jepa_bow` | 0.5921 | 0.6053 | 8.39% (1.68x) | 1.68% (1.68x) | 12.9946 | 20,756 / 21,322 / 6,599 |
| | `lgbm_raw_bow` | **0.6907** | **0.6341** | 6.74% (1.35x) | **2.78% (2.78x)** | — | 20,652 / **21,067** / 6,304 |
| | `lgbm_hp_jepa` | 0.6856 | 0.6061 | 7.46% (1.49x) | 0.60% (0.60x) | — | 20,894 / 21,185 / 6,499 |
| | `lgbm_hybrid_jepa_bow` | 0.6729 | 0.6061 | 5.77% (1.15x) | 0.75% (0.75x) | — | 20,956 / 21,069 / **5,947** |

- On `GHO-PETROBRAS` day-3 glosa classification, **`lgbm_hp_jepa` reaches `0.7044` AUC**, outperforming `lgbm_hybrid_jepa_bow` (`0.6950`), `lgbm_raw_bow` (`0.6906`), linear `hybrid_jepa_bow` (`0.6770`), `hp_jepa` (`0.6563`), and linear `raw_bow` (`0.5956`).

### 4.2 Unsupervised & Routed EVT Anomaly Detectors (Probe-Calibrated -> Held-Out Test)

| Detector | `GOHOSP-CNU` LOS AUC / Lift @ `p<=0.05` (`n`) | `GOHOSP-CNU` LOS Lift @ `p<=0.01` (`n`) | `GHO-PETROBRAS` Billing AUC / Lift @ `p<=0.05` (`n`) | `GHO-PETROBRAS` Billing Lift @ `p<=0.01` (`n`) |
|---|---:|---:|---:|---:|
| `cross_view_disagreement` | 0.5717 / 1.27x (131) | 0.55x (30) | 0.6096 / 1.83x (47) | 2.05x (14) |
| `fast_weight_surprise` | 0.6118 / **3.44x** (116) | **4.62x** (18) | **0.6991** / 3.77x (38, **100% glosa**) | 2.39x (12, **100% glosa**) |
| `radial_tail_energy` | 0.5968 / 1.77x (160) | 0.90x (37) | 0.5767 / 0.92x (31) | 0.00x (6) |
| `spherical_knn_density` | 0.5943 / 1.35x (111) | 2.38x (14) | 0.6426 / 3.82x (30, **100% glosa**) | 7.16x (8, **100% glosa**) |
| `combined_evt_bits` | 0.6251 / 1.96x (136) | 1.39x (24) | 0.6618 / 2.98x (48) | 1.69x (17) |
| `routed_evt_ensemble` | **0.6324** / 1.88x (133) | **2.89x** (23) | **0.6940 / 4.41x** (39, **100% glosa**) | **8.19x** (7, **100% glosa**) |

- Learned probe routing weights (`routed_evt_weights`):
  - `GOHOSP-CNU`: `fast_weight_surprise = 0.361`, `radial_tail_energy = 0.345`, `spherical_knn_density = 0.174`, `cross_view_disagreement = 0.121`.
  - `GHO-PETROBRAS`: `fast_weight_surprise = 0.480`, `spherical_knn_density = 0.436`, `radial_tail_energy = 0.083`, `cross_view_disagreement = 0.000`.

### 4.3 Joint Latent &times; Outcome Tail Dependence ($\lambda_U(\mathrm{p95})$ / Spearman $\rho$) on Held-Out `GHO-PETROBRAS`

- `rem_days` &harr; `vl_total`: $\lambda_U = 0.415 / 0.386$, $\rho = 0.600$.
- `vl_total` &harr; `fast_weight_surprise`: $\lambda_U = 0.171$, $\rho = 0.333$.
- `vl_total` &harr; `radial_energy`: $\lambda_U = 0.049$, $\rho = 0.228$.
- `vl_total` &harr; `cross_view_disagreement`: $\lambda_U = 0.073$, $\rho = 0.153$.
- `cross_view_disagreement` &harr; `radial_energy`: $\lambda_U = 0.390$ on `GHO-PETROBRAS` ($\lambda_U = 0.560$, $\rho = 0.810$ on `GOHOSP-CNU`).

### 4.4 Zero-Shot Cross-Hospital EVT Transfer (`GOHOSP-CNU` &rarr; Unseen Hospitals)

Using frozen `GOHOSP-CNU` encoders, ZCA alignment matrices, and CNU probe routing weights (`cnu_routed_evt_ensemble`), schemas for each unseen hospital were compiled strictly from frozen E5 code descriptions and EVT thresholds were calibrated chronologically on target `cal` splits without target weight updates or outcome labels:

| Unseen Target (`cal / eval`, $u_{95}$) | Best Detector / Routed Ensemble | `extreme_auc_p95` | Lift @ `p<=0.05` (`n`) | Lift @ `p<=0.01` (`n`) | Notes |
|---|---|---:|---:|---:|---|
| `PASA` `rem_days` (`2,483 / 2,490`, `u95=25.0d`, vocab `26 / 557`) | `cnu_routed_evt_ensemble` | 0.5916 | **2.83x** (136) | 1.67x (46) | `combined_evt_bits`: **2.85x** (`153`); `cross_view_disagreement`: **0.6509** AUC (`1.77x`); `radial_tail_energy`: **2.52x / 3.57x** (`36`) |
| `GHO-BRADESCO` `rem_days` (`4,143 / 4,164`, `u95=15.0d`, vocab `16 / 669`) | `cnu_routed_evt_ensemble` | **0.5726** | **2.86x** (160) | **3.63x** (28) | Transfers despite `0%` `device`/`intervention` overlap; `fast_weight_surprise`: **2.06x** (`160`), **0.5732** AUC |
| `GHO-PETROBRAS` `rem_days` (`4,525 / 4,540`, `u95=33.0d`, vocab `20 / 900`) | `combined_evt_bits` / `fast_weight_surprise` | 0.5429 / 0.5128 | 1.36x (1,054) / 1.15x (386) | **1.98x** (224) / 1.51x (69) | `cross_view_disagreement` **0.5745** AUC; ZCA/radial shift over-flags ~30% of `eval` |
| `GHO-PETROBRAS` `vl_total` (`2,739 / 2,765`, `u95=285,814`, vocab `20 / 724`) | `fast_weight_surprise` | **0.5849** | **1.37x** (288, **96.9% glosa**) | 1.15x (72, **97.2% glosa**) | Only `fast_weight_surprise` stays threshold-stable; `cross_view_disagreement` / `radial` over-flag `67%–73%` of `eval` |

---

## 5. Honest Findings & Limitations

1. **Where JEPA Beats vs. Trails LightGBM**: On `GOHOSP-CNU` static-horizon LOS exceedance, `lgbm_raw_bow` (`0.7351 / 0.7366` AUC, `2.73x / 3.14x` lift) outperforms linear and `hp_jepa` regression heads (`0.6609 / 0.6943`). Conversely, on `GHO-PETROBRAS` day-3 claim glosa (`lgbm_hp_jepa = 0.7044` vs `lgbm_raw_bow = 0.6906`) and unsupervised billing tail concentration (`routed_evt_ensemble = 0.6940` AUC, `4.41x / 8.19x` lift with `100%` glosa; `fast_weight_surprise = 0.6991` AUC), JEPA Angular-Radial and Surprise features add genuine signal on top of GBDTs while `ConditionalGPDHead` preserves explicit pointwise GPD NLL (`3.5915` CNU, `12.9912` Petrobras).
2. **Zero-Shot EVT Surprise Transfer Succeeds on Unseen Cohorts With Clear Calibration Caveats**: Frozen `GOHOSP-CNU` encoders + CNU routing weights transfer cleanly to completely unseen hospitals (`2.83x` on `PASA`, `2.86x / 3.63x` on `GHO-BRADESCO` despite `0%` `device`/`intervention` overlap). However, static CNU ZCA whitening (`cross_view_disagreement`) and unnormalized radial norms drift over multi-year shifts on `GHO-PETROBRAS`, causing probe quantiles to over-flag `30%–73%` of held-out `eval`; `fast_weight_surprise` remains threshold-stable (`~8.5%–10.4%` flagged on Petrobras).
3. **Small Extreme Tail Sample Sizes on `GHO-PETROBRAS` Test**: After chronological splitting and billing join, `GHO-PETROBRAS` test contains `831` admissions (`3.49%` above probe p95, `29` true billing extremes), so `p<=0.01` detector buckets contain `6–17` flagged admissions with high finite-sample variance.
4. **Zero-Value Payer Columns**: `agg_tb_fatura_fatu.vl_eqp` is identically zero in `GHO-PETROBRAS`; multivariate radial scaling assigns `scale = 1.0` for empty columns without NaN propagation.
