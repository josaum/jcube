# Public Anomaly Detection Benchmark: SMD (38D) & PhysioNet eICU-CRD Demo

> **Navigation:** [Docs Hub](README.md) · [TailFlow Guide](tailflow-guide.md) · [Fat-Tail Audit](fat-tail-multidimensional-audit.md) · [Lean 4 Proofs](formal-verification.md)

This report documents the reproducible dual public benchmark implemented in [`examples/public_anomaly_benchmark.py`](../examples/public_anomaly_benchmark.py) and saved to [`benchmarks/public-anomaly-benchmark.json`](benchmarks/public-anomaly-benchmark.json) (`seeds = 42, 43, 44`, `bootstrap_draws = 500`, `runtime_seconds = 63.13 s`, zero warnings, `allow_nan=False`).

Reproduce with:

```bash
.venv/bin/python -m examples.public_anomaly_benchmark \
  --output docs/benchmarks/public-anomaly-benchmark.json --seeds 42,43,44
```

---

## 1. Server Machine Dataset (SMD, 6 Machines × 38D Telemetry)

We evaluate strictly non-inflated point-wise and incident-level anomaly detection across six SMD servers (`23,694–28,703` test points per machine, `1.07%–11.95%` ground-truth anomaly rates; **zero point-adjustment inflation**). Every detector operates strictly causally:

- **`jcube_rolling_evt`**: Online `MultiChannelEVTDetector` (`window_size = 500`, `refit_stride = 64`, `threshold_quantile = 0.95`, `alarm_alpha = 0.05`) combining four causal streaming signals (`fast_ema_innovation` at $\alpha = 0.25$ and `slow_ema_innovation` at $\alpha = 0.05$ from `StreamingJEPA`, train-fit `pca_recon_error`, and `radial_energy`).
- **`jcube_static_evt`**: Identical 4 channels calibrated statically on `train`.
- **`pca_static_evt`**: Train-fit PCA residual calibrated statically on `train`.
- **`rolling_zscore_max`**: Causal sliding `W = 500` max $|\text{z-score}|$ across all 38 dimensions.

### 1.1 Aggregate Comparison (6-Machine Mean)

| Detector | Mean Point-wise ROC-AUC | Mean Point-wise PR-AUC | Mean F1 (`p0.05`) | Incident Recall (`p0.05`) | Flagged Rate (`p0.05`, Target `5%`) | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| **`jcube_rolling_evt`** | **0.6509** | 0.0926 | 0.1173 | **98.3%** | **6.30%** | **6,405.6 ev/s** |
| `jcube_static_evt` | 0.7294 | 0.1965 | 0.1642 | 98.3% | 17.28% (drift spike) | — |
| `pca_static_evt` | 0.6877 | 0.2495 | 0.1612 | 98.3% | 26.66% (drift spike) | — |
| `rolling_zscore_max` | 0.6427 | 0.1086 | 0.1322 | 98.3% | 5.87% | — |

### 1.2 Per-Machine Breakdown & Channel Attribution

| Machine (`n_test`, Anom %) | `jcube_rolling_evt` AUC / AP / Flag% (Inc.) | `jcube_static_evt` AUC / Flag% | `pca_static_evt` AUC / Flag% | `rolling_zscore_max` AUC / Flag% | Rolling EVT Top-Channel Alarms (`fast / slow / pca / rad`) |
|---|---:|---:|---:|---:|---:|
| `machine-1-1` (`28,479`, `9.46%`) | 0.7002 / 0.1774 / **9.28%** (`8/8`) | 0.9001 / **52.64%** | 0.7986 / **65.97%** | 0.6973 / 11.24% | `390 / 249 / 1,192 / 811` |
| `machine-1-2` (`23,694`, `2.29%`) | 0.7927 / 0.0804 / **6.49%** (`10/10`) | 0.8813 / 5.18% | 0.8639 / 6.02% | 0.8423 / 6.39% | `413 / 179 / 549 / 397` |
| `machine-2-1` (`23,694`, `4.94%`) | 0.5356 / 0.0732 / **5.41%** (`13/13`) | 0.6416 / 18.66% | 0.6132 / 20.64% | 0.6244 / 2.52% | `346 / 140 / 508 / 287` |
| `machine-2-2` (`23,700`, `11.95%`) | **0.4702** / 0.1178 / **5.32%** (`11/11`) | 0.6015 / 10.98% | 0.5932 / 13.00% | 0.4225 / 7.82% | `394 / 222 / 371 / 274` |
| `machine-3-1` (`28,700`, `1.07%`) | **0.8330** / 0.0501 / **6.17%** (`4/4`) | 0.8714 / 11.74% | 0.8668 / **48.49%** | 0.7430 / 3.69% | `448 / 187 / 688 / 449` |
| `machine-3-2` (`23,703`, `4.68%`) | **0.5739** / 0.0565 / **5.14%** (`9/10`) | 0.4807 / 4.46% | 0.3906 / 5.83% | 0.5266 / 3.54% | `344 / 97 / 464 / 313` |

**Key SMD Takeaways:**
1. **Calibrated alarm budgets under telemetry shift:** Static EVT thresholds explode to `52.6%–66.0%` false alarms on `machine-1-1` and `48.5%` on `machine-3-1`, whereas `jcube_rolling_evt` maintains `5.14%–9.28%` actual alarm rates (`6.30%` mean) while detecting `55/56 = 98.3%` ground-truth anomaly incidents at `6,406 events/sec`.
2. **Adaptation into sustained plateaus (`machine-2-1`, `machine-2-2`):** Because `MultiChannelEVTDetector` currently pushes all non-NaN points (including already-flagged anomalies) into its 500-step ring buffer, prolonged contiguous anomaly plateaus (`~12%` of `machine-2-2`) gradually pull the sliding threshold upward, lowering point-wise AUC (`0.470` vs `0.602` static) even though incident entry is detected (`11/11`). **Follow-up (`HYP-012`, [`hyp012-burst-spot-smd28.json`](benchmarks/hyp012-burst-spot-smd28.json)):** Naive single-step hard SPOT exclusion on a finite ring buffer triggers a catastrophic right-tail censoring ratchet (`63.3%` stationary false alarms, `91.32%` SMD-28 flags), whereas opt-in burst-gated + winsorized SPOT (`StreamingEVTDetector.burst_spot()`, `MultiChannelEVTDetector.burst_spot()`, pure-Rust `rolling_evt_calibrate_native()` at `823k ev/s`, `45.8×` faster than Python) lifts held-out 22-server SMD ROC-AUC `0.7189 → 0.8129` (`+9.41pp`), PR-AUC `0.1018 → 0.1512` (`+48.5%`), and F1 `0.1390 → 0.1995` (`+43.5%`), with an explicit drift alarm-rate trade-off (`6.68% → 16.32%` mean; `exclude_anomalies=False` is the default across all streaming EVT APIs including `StreamingEVTDetector`, `MultiChannelEVTDetector`, `rolling_evt_calibrate_*`, and `TailFlow` for strict `<10%` budgets).

---

## 2. PhysioNet eICU-CRD Demo 2.0.1 (Multi-Hospital US ICU Cohort)

All stays in the public `eicu-crd-demo` (`n = 2,508` with positive discharge offsets across `185` hospitals) were profiled via DuckDB/Arrow zero-copy and split **strictly disjointly by `hospitalid`** at a 24h landmark (`encoder = 681`, `alignment = 140`, `probe = 192`, `test = 476` stays across `59` completely unseen test hospitals; `test_expired = 17`, `test_rem_los_p90_extremes = 34`, `u90 = 6.16 d`).

### 2.1 Taleb SCFT Extremistan Map (`n = 2,508`)

| Metric | Median / Mean (d) | p99 / Max (d) | Hill $\alpha_{\mathrm{p95}}$ / $\alpha_{\mathrm{p99}}$ | GPD $\xi_{\mathrm{p95}}$ | Taleb $\kappa(100)$ | $N_{\mathrm{eq}}(30)$ | Top-1% Share | Shadow vs. Emp. Tail Mean (p99) | Regime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `icu_los_days` | 1.48 / 2.43 | 17.41 / 46.18 | 2.068 / 2.288 | 0.260 | 0.272 | 107.2 | 10.7% | 26.86 / 26.07 | `subexponential_fat_tail` |
| `hosp_los_days` | 3.80 / 5.58 | 31.96 / 99.32 | 2.747 / 2.570 | 0.309 | 0.187 | 65.5 | 8.3% | 48.03 / 46.29 | `subexponential_fat_tail` |

### 2.2 3-Seed Hospital-Disjoint 24h Evaluation (`test = 476` Stays, `59` Unseen US Hospitals)

| Target | Method / Baseline | AUC (`mean ± sd`) | `[95% CI]` | Verdict vs. `baseline_raw_event_count` |
|---|---|---:|---:|---|
| **Extreme Remaining ICU LOS** (`> p90 = 6.16 d`, `34` positives) | **`ConditionalGPDHead` (`gpd_raw_bow_p90`)** | **0.6894 ± 0.0140** | — | Strongest supervised tail ranker (**beats `lgbm_raw_bow_p90 = 0.6077` by `+0.0817`**) |
| | `gpd_hybrid_p90` | 0.6754 ± 0.0296 | — | Beats `lgbm_hybrid_p90 = 0.6264` |
| | `baseline_raw_event_count` | 0.6703 ± 0.0000 | `[0.591, 0.749]` | Strong chart-density baseline |
| | `volume_augmented_evt_ensemble` | 0.5718 ± 0.0407 | `[0.450, 0.608]` | $\Delta\mathrm{AUC} = -0.0985\,[-0.177, -0.017]$, $p = 0.975$ (tiny probe dilution) |
| | `routed_evt_ensemble` | 0.4811 ± 0.0203 | `[0.388, 0.564]` | Under-trained encoder (`n_enc = 681`) |
| | `baseline_e5_mean_pool_knn` | 0.4412 ± 0.0000 | `[0.333, 0.546]` | Below chance |
| **ICU Mortality** (`Expired`, `17` positives) | **`baseline_raw_event_count`** | **0.7715 ± 0.0000** | `[0.666, 0.882]` | Dominant signal in tiny cohort |
| | `lgbm_raw_bow` | 0.6768 ± 0.0109 | — | Supervised GBDT baseline |
| | `volume_augmented_evt_ensemble` | 0.5818 ± 0.1206 | `[0.437, 0.666]` | $\Delta\mathrm{AUC} = -0.1897\,[-0.293, -0.072]$, $p = 0.954$ |
| | `routed_evt_ensemble` | 0.5384 ± 0.1084 | `[0.401, 0.711]` | Under-trained encoder (`n_enc = 681`) |
| | `baseline_e5_mean_pool_knn` | 0.4345 ± 0.0000 | `[0.294, 0.581]` | Below chance |

**Honest Boundary Findings on `eICU Demo`:**
1. **`ConditionalGPDHead` excels in small-sample heavy-tail supervision:** With only `192` probe stays (`~19` tail exceedances), `gpd_raw_bow_p90` (`0.6894`) beats `LightGBM` (`0.6077`) by **`+0.0817` AUC** thanks to Empirical-Bayes James--Stein shrinkage toward marginal Grimshaw MLE.
2. **Sample-size floor for dual-view `HyperPlatonicEncoder` + `fit_evt_ensemble`:** When `n_enc = 681` and `n_probe = 192` (`~14–19` positives), self-supervised JEPA embeddings underfit across `185` heterogeneous hospitals and unconstrained 5-channel `fit_evt_ensemble` dilutes `baseline_raw_event_count` (`ΔAUC = -0.0985` / `-0.1897`). Scaling from the 2,508-stay Demo to full credentialed eICU (`~200k` stays) is needed for the self-supervised encoder arm, while small probe splits should retain a strong prior / shrinkage on `baseline_raw_event_count`.
