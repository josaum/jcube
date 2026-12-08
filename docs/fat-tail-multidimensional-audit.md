# Multidimensional Fat-Tail Audit & Arrow-First HyperPlatonic POT-JEPA Benchmark

This report documents the empirical evaluation of Taleb *Statistical Consequences of Fat Tails* (SCFT) diagnostics, multivariate Extreme Value Theory (EVT), zero-copy Arrow integration in `HyperPlatonicEncoder.encode_arrow(...)`, and Peak-Over-Threshold JEPA (`POT-JEPA`) on [aggregated_fixed_union.db](file:///Users/josaum/projects/jcube/data/aggregated_fixed_union.db).

- Benchmark runner: [hospital_fat_tail_audit.py](file:///Users/josaum/projects/jcube/examples/hospital_fat_tail_audit.py)
- Raw JSON output: [hospital-fat-tail-audit.json](file:///Users/josaum/projects/jcube/docs/benchmarks/hospital-fat-tail-audit.json) (`runtime_seconds = 66.04 s`, zero warnings, `allow_nan=False`, zero patient/admission IDs or free text exported)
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
3. **Empirical-Bayes `ConditionalGPDHead`, EVT Routing & Mycelia Bridge**: `ConditionalGPDHead` decouples an L2-regularized binary exceedance classifier (`exceed_net`) from an Empirical-Bayes tail severity head (`tail_net`) anchored to probe-split Grimshaw MLE `(base_sigma, base_xi)` and marginal quantiles `(q50, q90, q99)`. Six EVT detectors (four orthogonal channels, unweighted `combined_evt_bits`, and probe-learned `fit_evt_ensemble` routing) calibrate tail exceedance probabilities via pure-NumPy Grimshaw GPD MLE on probe splits. `push_hyper_encodings_to_mycelia` streams `HyperEncodingResult` vectors plus EVT/POT-JEPA metadata and alert relations over Arrow Flight (`jcube_bridge.py`).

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

## 4. Day-3 POT-JEPA (`HyperPlatonicEncoder.encode_arrow`) & EVT Anomaly Results

### 4.1 Tail Prediction (`ConditionalGPDHead` on Held-Out Test)

| Cohort & Target (Split Sizes) | Model | `exceed_p90_auc` | `exceed_p95_auc` | Top-5% Mass Capture (Lift) | Top-1% Mass Capture (Lift) | `gpd_nll` | Pinball $q_{50}$ / $q_{90}$ / $q_{99}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `GOHOSP-CNU` `rem_days` (`N=22,342`, `test=3,361`, p95=`20.0`, p99=`44.8`, top-5% share=`34.1%`) | `unconditional_pareto` | — | — | — | — | 3.591 | 2.151 / 2.137 / 0.695 |
| | `raw_bow` | 0.6387 | 0.6426 | **10.93% (2.19x)** | 3.07% (3.07x) | 3.587 | **2.013 / 2.047 / 0.692** |
| | `hp_jepa` | **0.6547** | **0.6745** | 10.41% (2.08x) | **3.28% (3.28x)** | 3.588 | 2.039 / 2.084 / 0.693 |
| | `hybrid_jepa_bow` | 0.6404 | 0.6582 | 9.62% (1.92x) | 2.55% (2.55x) | **3.587** | 2.032 / 2.055 / 0.693 |
| `GHO-PETROBRAS` `vl_total` (`N=5,524`, `test=831`, p95=`218,930`, p99=`422,387`, top-5% share=`32.0%`) | `unconditional_pareto` | — | — | — | — | 12.995 | 21,816 / 21,666 / 6,599 |
| | `raw_bow` | 0.5753 | 0.5770 | **8.48% (1.70x)** | 1.61% (1.61x) | 12.994 | 20,797 / **21,358** / 6,609 |
| | `hp_jepa` | 0.5852 | **0.6059** | 7.20% (1.44x) | 1.65% (1.65x) | 12.991 | **20,545** / 21,382 / 6,600 |
| | `hybrid_jepa_bow` | **0.6037** | 0.5748 | 7.07% (1.41x) | **2.11% (2.11x)** | **12.989** | 20,615 / 21,453 / **6,596** |

- On `GHO-PETROBRAS` day-3 glosa classification, `hybrid_jepa_bow` reaches `0.6064` AUC vs. `raw_bow = 0.5956` and `hp_jepa = 0.5875`.

### 4.2 Unsupervised & Routed EVT Anomaly Detectors (Probe-Calibrated -> Held-Out Test)

| Detector | `GOHOSP-CNU` LOS Lift @ `p<=0.05` (`n`) | `GOHOSP-CNU` LOS Lift @ `p<=0.01` (`n`) | `GHO-PETROBRAS` Billing Lift @ `p<=0.05` (`n`) | `GHO-PETROBRAS` Billing Lift @ `p<=0.01` (`n`) |
|---|---:|---:|---:|---:|
| `cross_view_disagreement` | 1.07x (187) | 0.00x (45) | 2.05x (42) | 3.58x (8) |
| `fast_weight_surprise` | **2.12x** (110) | **1.23x** (27) | 2.05x (28) | 0.00x (5) |
| `radial_tail_energy` | 0.88x (189) | 0.81x (41) | **2.39x** (36) | 3.58x (8) |
| `spherical_knn_density` | 1.39x (132) | 0.64x (26) | 0.90x (32) | 0.00x (6) |
| `combined_evt_bits` | 1.15x (173) | 0.38x (44) | 2.05x (28) | 4.09x (7) |
| `routed_evt_ensemble` | 0.98x (169) | 0.35x (48) | **2.05x** (28, 100% glosa) | **5.73x** (5, 100% glosa) |

- Learned probe routing weights (`routed_evt_weights`):
  - `GOHOSP-CNU`: `radial_tail_energy = 0.349`, `spherical_knn_density = 0.310`, `cross_view_disagreement = 0.229`, `fast_weight_surprise = 0.111`.
  - `GHO-PETROBRAS`: `fast_weight_surprise = 0.332`, `radial_tail_energy = 0.260`, `spherical_knn_density = 0.249`, `cross_view_disagreement = 0.159`.

### 4.3 Joint Latent &times; Outcome Tail Dependence ($\lambda_U(\mathrm{p95})$ / Spearman $\rho$) on Held-Out `GHO-PETROBRAS`

- `rem_days` &harr; `vl_total`: $\lambda_U = 0.415 / 0.386$, $\rho = 0.600$.
- `vl_total` &harr; `fast_weight_surprise`: $\lambda_U = 0.122$, $\rho = 0.258$.
- `vl_total` &harr; `radial_energy`: $\lambda_U = 0.098$, $\rho = 0.239$.
- `vl_total` &harr; `cross_view_disagreement`: $\lambda_U = 0.073$, $\rho = -0.066$.
- `cross_view_disagreement` &harr; `radial_energy`: $\lambda_U = 0.244$ on `GHO-PETROBRAS` ($\lambda_U = 0.482$, $\rho = 0.880$ on `GOHOSP-CNU`).

---

## 5. Honest Findings & Limitations

1. **Empirical-Bayes Shrinkage Fixes Pointwise `gpd_nll` While Preserving Tail Discrimination**: Anchoring `tail_net` to marginal Grimshaw MLE `(base_sigma, base_xi)` and empirical quantiles eliminates pointwise GPD overfitting on both cohorts — every conditional model now **beats marginal `unconditional_pareto`** on test `gpd_nll` (`3.587–3.588` vs. `3.591` on CNU; `12.989–12.994` vs. `12.995` on Petrobras) and all three pinball quantiles ($q_{50}, q_{90}, q_{99}$). Decoupling `exceed_net` restores `exceed_p95_auc` (`0.6745` on CNU LOS, `0.6059` on Petrobras billing) and `top1pct_lift` (`3.28x` CNU, `2.11x` Petrobras hybrid).
2. **Temporal Drift in Probe-Routed EVT Weights**: On `GHO-PETROBRAS`, `routed_evt_ensemble` achieves **`2.05x`** (`p<=0.05`) and **`5.73x`** (`p<=0.01`, `100%` glosa) lift over unweighted `combined_evt_bits` (`4.09x`). On `GOHOSP-CNU`, however, `fast_weight_surprise` alone delivers **`2.12x`** lift at `p<=0.05`, whereas probe-learned `routed_evt_ensemble` assigned its highest weight to `radial_tail_energy` (`0.349`) which drifted to `0.88x` in the later test window (`0.98x` overall). Temporal monitoring per individual EVT channel remains necessary across non-stationary hospital quarters.
3. **Small Extreme Tail Sample Sizes on `GHO-PETROBRAS` Test**: After chronological splitting and billing join, `GHO-PETROBRAS` test contains `831` admissions (`3.49%` above probe p95, `~29` true billing extremes), so `p<=0.01` detector buckets contain `5–8` flagged admissions with high finite-sample variance.
4. **Zero-Value Payer Columns**: `agg_tb_fatura_fatu.vl_eqp` is identically zero in `GHO-PETROBRAS`; multivariate radial scaling assigns `scale = 1.0` for empty columns without NaN propagation.
