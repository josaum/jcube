# TailFlow & HyperTailFlow Developer Guide

> **Navigation:** [Docs Hub](README.md) · [Database Connectors](database-connectors.md) · [Databricks Integration](databricks.md) · [Formal Verification](formal-verification.md)

**TailFlow** ([`event_jepa_cube/tail_flow.py`](../event_jepa_cube/tail_flow.py)) is a single-pass heavy-tailed normalizing flow unifying **density estimation**, **calibrated classification**, **probabilistic forecasting**, and **EVT anomaly detection** inside one exact invertible bijection.

**HyperTailFlow** ([`event_jepa_cube/hyper_tail_flow.py`](../event_jepa_cube/hyper_tail_flow.py)) generalizes TailFlow zero-shot across unseen tabular schemas of arbitrary dimensionality $D$ via a Perceiver LoRA + orthogonal Householder hypernetwork.

---

## Unified Verb Reference (`scikit-learn` Compatible)

Every method below accepts **database `TableRef`s** (`db.table(...)` / `db.sql(...)`), **`pyarrow.Table` / `RecordBatchReader`**, **Polars / Pandas DataFrames**, **NumPy arrays**, or **PyTorch tensors**:

| Method | Returns | Description |
| :--- | :--- | :--- |
| `TailFlow(**kwargs)` | `TailFlow` | Zero-config constructor; `in_dim` and `num_classes` are inferred automatically on `.fit()`. |
| `TailFlow.from_db(db_or_uri, table_or_sql, ...)` | `TailFlow` | One-liner connecting via Arrow-native (or ODBC fallback), querying, and fitting. |
| `.fit(X, y=None, *, target=None, ...)` | `self` | Fits `GPDMarginalPIT`, RQS normalizing flow, Student-$t$ mixture base, and post-hoc temperature calibration. |
| `.predict(X)` | `NDArray` | Class labels (if supervised), forecast mean (if temporal), boolean EVT flags (if EVT calibrated), or anomaly scores. |
| `.predict_proba(X)` | `NDArray (B, C)` | Temperature-calibrated exact Bayes class posteriors $P_\theta(y = c \mid \mathbf{x}; T)$. |
| `.transform(X)` | `NDArray (B, D)` | Exact forward bijection $\mathbf{x} \mapsto \mathbf{u} = f_\theta(\mathrm{PIT}(\mathbf{x}))$ in heavy-tailed latent space. |
| `.inverse_transform(U)` | `NDArray (B, D)` | Exact inverse bijection $\mathbf{u} \mapsto \mathbf{x} = \mathrm{PIT}^{-1}(f_\theta^{-1}(\mathbf{u}))$ back to raw input units. |
| `.fit_transform(X, y=None, ...)` | `NDArray (B, D)` | Fit and return exact latent coordinates $\mathbf{u}$ in one call. |
| `.log_prob(X)` | `NDArray (B,)` | Exact normalized joint log-likelihood $\log p_\theta(\mathbf{x})$ ($\int p_\theta(\mathbf{x})\,d\mathbf{x} = 1$). |
| `.score(X, y=None)` | `float` | Classification accuracy when labeled; mean exact log-likelihood when unsupervised. |
| `.score_anomalies(X, mode="auto")` | `NDArray (B,)` | Coordinate-invariant latent surprise (`"latent"`), negative log-likelihood (`"nll"`), or `"auto"`. |
| `.forecast(X_hist, num_samples=64)` | `dict[str, NDArray]` | Antithetic multi-horizon probabilistic forecast (`mean`, `q10`, `q50`, `q90`). |
| `.fit_evt(X_calib, ...)` | `self` | Attaches a strictly causal rolling SPOT `StreamingEVTDetector` over validation anomaly scores. |
| `.predict_all(X, x_hist=None)` | `TailFlowOutput` | Single unified pass returning density, class posteriors, forecast quantiles, anomaly scores, and EVT p-values. |
| `.predict_arrow(X, keep_columns=True)` | `pa.Table` | Single-pass typed Arrow table ready for `db.write(...)`. |
| `.save(path)` / `TailFlow.load(path)` | `None` / `TailFlow` | Persists config, PIT parameters, weights, EVT detector, class names, and Arrow schema adapter. |

---

## Recipes by Pillar

### 1. Density Estimation & Exact Invertible Latent Space

```python
import numpy as np
import event_jepa_cube as jc

rng = np.random.default_rng(42)
x_train = rng.standard_t(df=3.0, size=(1000, 6))
x_test = rng.standard_t(df=3.0, size=(128, 6))

model = jc.TailFlow(num_blocks=4, max_epochs=50).fit(x_train)
mean_ll = model.score(x_test)  # mean exact log p(x)
z = model.transform(x_test)  # forward bijection x -> u
x_rec = model.inverse_transform(z)  # exact inverse u -> x (max error ~1e-5)
```

### 2. Calibrated Classification + Simultaneous OOD Anomaly Detection

```python
import event_jepa_cube as jc

with jc.connect("warehouse.duckdb") as db:
    model = jc.TailFlow(num_blocks=4, max_epochs=60).fit(
        db.table("train_labeled"),
        target="label",
        exclude=["entity_id"],
    )
    out = model.predict_all(db.table("live_batch"))
    print("Classes:", model.classes_)
    print("Calibrated posteriors:", out.class_probs.shape)
    print("Coordinate-invariant OOD scores:", out.anomaly_score.shape)
    print("Exact log-density:", out.log_prob.shape)
```

### 3. Probabilistic Multivariate Time-Series Forecasting & Streaming EVT AD

```python
import numpy as np
import event_jepa_cube as jc

# Multivariate series of shape (T, D)
rng = np.random.default_rng(0)
t = np.linspace(0, 40, 800)
series = np.column_stack([np.sin(t), np.cos(0.5 * t), 0.2 * rng.standard_t(df=4.0, size=800)])

model = jc.TailFlow(lookback=48, horizon=12, num_blocks=3, max_epochs=40).fit(series[:650])

# Multi-horizon probabilistic quantiles (mean, q10, q50, q90)
x_hist = series[650 - 48 : 650][None, :, :]
fc = model.forecast(x_hist, num_samples=64)
print("Forecast mean shape:", fc["mean"].shape)  # (1, 12, 3)

# Strictly causal streaming EVT anomaly detection (zero future lookahead)
# For long streams, pass exclude_anomalies=False (strict alarm budget) or HYP-012 burst-SPOT kwargs:
stream_scores = model.score_sequence_anomalies(
    series[650:],
    history_seed=series[:650],
    exclude_anomalies=True,
    exclude_alpha=0.02,
    min_consecutive_to_exclude=3,
    winsorize_alpha=0.01,
    max_consecutive_exclusions=500,
)
print("EVT surprise bits:", stream_scores["evt_bits"].shape)

# Standalone zero-torch / zero-NumPy burst-SPOT EVT in pure Rust (823k ev/s, 45.8x faster than Python):
det = jc.StreamingEVTDetector.burst_spot(window_size=500, refit_stride=64)
rust_evt = jc.rolling_evt_calibrate_native(
    series[:500, 0].tolist(),
    series[500:, 0].tolist(),
    window_size=500,
    refit_stride=64,
    exclude_anomalies=True,
    exclude_alpha=0.02,
    min_consecutive_to_exclude=3,
    winsorize_alpha=0.01,
    max_consecutive_exclusions=500,
)
```

### 4. Zero-Shot Cross-Schema Transfer with `HyperTailFlow`

Pretrain once on synthetic variable-$D$ tasks (or load a saved checkpoint), then compile unseen database tables of **any dimensionality $D$** in milliseconds with zero real-data training steps:

```python
import event_jepa_cube as jc

hyper = jc.HyperTailFlow(num_blocks=3, hidden_dim=64)
hyper.meta_fit_synthetic(num_steps=120, dim_range=(2, 24))

with jc.connect("prod.duckdb") as db:
    # Zero-shot compilation (adapt_steps=0) or optional few-shot adaptation (adapt_steps=20)
    compiled = hyper.compile_table(db.table("unseen_table_train"), target="status", adapt_steps=0)
    preds = compiled.predict(db.table("unseen_table_live"))
    latent = compiled.transform(db.table("unseen_table_live"))
    scored = compiled.predict_arrow(db.table("unseen_table_live"))
    db.write("unseen_table_scored", scored)
```

---

## Key Configuration Knobs (`TailFlowConfig`)

| Parameter | Default | Guidance |
| :--- | :--- | :--- |
| `in_dim` | `0` (auto) | Automatically inferred on `.fit()` when `0`. |
| `num_classes` | `0` (auto) | Automatically inferred from `y` / `target` when `0`. |
| `num_blocks` | `4` | Number of `ActNorm -> LULinear -> RQS` blocks (use `2–3` for small tables, `4–6` for rich tabular manifolds). |
| `hidden_dim` | `64` | Coupling conditioner width (`32–128`). |
| `pit_df` | `8.0` | Student-$t$ marginal PIT latent degrees of freedom $\nu_0 > 2$. |
| `tail_quantile` | `0.05` | Lower/upper POT threshold quantile for Grimshaw GPD tail fitting. |
| `lookback` / `horizon` | `0` / `1` | Set `lookback > 0` to enable causal Stage A DLinear + Stage B residual bijection forecasting. |
| `max_epochs` / `patience` | `80` / `12` | Validation early stopping with post-hoc temperature calibration for classification. |
| `device` | `"cpu"` | `"cpu"`, `"cuda"`, or `"mps"`. |
