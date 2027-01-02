# JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube

**Single-pass heavy-tailed normalizing flows, zero-shot Perceiver hypernetworks, and Arrow-first Joint-Embedding Predictive Architectures (JEPA) for multidimensional tabular density estimation, classification, probabilistic forecasting, and Extreme Value Theory (EVT) anomaly detection — machine-verified from first principles in Lean 4 (`0 sorry`).**

[![CI](https://github.com/josaum/jcube/actions/workflows/ci.yml/badge.svg)](https://github.com/josaum/jcube/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.9.0-0ea5e9.svg)](https://github.com/josaum/jcube/releases/tag/v0.9.0)
[![Rust ABI](https://img.shields.io/badge/Rust%20Arrow%20IPC-zero--torch%20runtime-f97316.svg)](docs/ontology-and-rust-kernels.md)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24993685.svg)](https://doi.org/10.5281/zenodo.24993685)
[![Companion DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24989226.svg)](https://doi.org/10.5281/zenodo.24989226)
[![Lean 4](https://img.shields.io/badge/Lean%204-v4.36.0%20%2B%20v4.37.1%20Cert%20%7C%200%20sorry-6f42c1.svg)](docs/formal-verification.md)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--4863--9143-A6CE39.svg?logo=orcid&logoColor=white)](https://orcid.org/0009-0000-4863-9143)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-1465+%20passed-brightgreen.svg)](https://github.com/josaum/jcube/actions/workflows/ci.yml)

- **Preprints & Docs:**
  - **Flagship Paper:** [*TailFlow: A Single-Pass Heavy-Tailed Normalizing Flow for Unified Multidimensional Density Estimation, Classification, Forecasting, and Anomaly Detection*](https://doi.org/10.5281/zenodo.24993685) ([PDF/A-2b](paper/Agourakis_2026_TailFlow_Unified_Single_Pass_SOTA_PDFA.pdf) · [arXiv Source](paper/Agourakis_2026_TailFlow_arXiv_source.tar.gz) · [Lean 4 Proofs](docs/formal-verification.md))
  - **Companion Paper:** [*HyperPlatonic POT-JEPA: Arrow-First Multidimensional Fat-Tail Diagnostics, Empirical-Bayes Conditional GPD Heads, and Causal Rolling Extreme Value Theory on Multi-Hospital Event Streams*](https://doi.org/10.5281/zenodo.24989226)
  - **Developer Docs & AI Index:** [Docs Hub](docs/README.md) · [Ontology & Rust Kernels](docs/ontology-and-rust-kernels.md) · [Typed Measure Algebra](docs/ontology-measure-algebra.md) · [Joint Ontology Alignment Benchmark](docs/benchmarks/joint-ontology-alignment.md) · [Relational Encoders & Decision Audit](docs/relation-encoders.md) · [Multi-Target Wheels](docs/MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md) · [Database Connectors](docs/database-connectors.md) · [Databricks Integration](docs/databricks.md) · [TailFlow Guide](docs/tailflow-guide.md) · [Formal Verification](docs/formal-verification.md) · [`llms.txt`](llms.txt) · [`llms-full.txt`](llms-full.txt) · [`.well-known/agent-card.json`](.well-known/agent-card.json)
  - **Author:** Dionisio Chiuratto Agourakis ([ORCID: 0009-0000-4863-9143](https://orcid.org/0009-0000-4863-9143)) · Sovereign namespace: `https://github.com/josaum/jcube`

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.24993685">
    <img src="docs/assets/social-preview.png" alt="TailFlow & HyperTailFlow — Single-Pass Heavy-Tailed Normalizing Flows Architecture and Lean 4 Formal Verification Summary" width="100%" />
  </a>
</p>

---

## Native learning on Arrow

From source, run `cargo build --release --locked --manifest-path rust/Cargo.toml`.
The native platform wheel bundles the same library. Every dependency extra,
including `train` and `all`, resolves without PyTorch. The historical neural
experiments below still need their separate reference environment.

```python
import pyarrow as pa
import event_jepa_cube as jc

edges = pa.table({"subject_id": ["a", "b"], "object_id": ["c", "d"]})
fit = jc.train_graph(edges, dim=32)
print(fit.before, fit.after)
fit.save("node_embeddings.arrow")
vectors_by_symbol = jc.build_embeddings_by_symbol_from_vocab(["d", "c", "b", "a"], fit.embeddings)
vectors = fit.embeddings["embedding"]
health = jc.representation_health(vectors)
projected = jc.project_embeddings(vectors, dim=16)
```

The [Arrow temporal latent loss](docs/temporal-latent-loss.md) also computes a
state-and-change loss and an explicit gradient without PyTorch or a Rust
extension. It operates on ordered fixed-size Arrow vectors and explicit sequence
boundaries; it does not itself train model parameters.

Train without Python using the Rust library's `fit_graph` function with
Arrow record batches, or run the standalone command below. Pass an Arrow
IPC file or stream containing UTF-8 `subject_id` and `object_id` columns.

```bash
cargo run --release --locked --manifest-path rust/Cargo.toml --bin jcube-fit -- edges.arrow nodes.arrow 32 3 42
```

The last three arguments are dimension, epochs and seed. Omitting all three
uses 64, 3 and 42. Both interfaces return the same sorted node IDs and
fixed-size float vectors. The training receipt records the hash of the
undirected graph, configuration, comparison count and initial and fitted
metrics. The metrics are pair accuracy, positive cosine, negative cosine and
ranking loss, in that order. The Python binding also records the library hash.
The graph hash covers the sorted set of node names and unique undirected
non-self edges. It does not attest to the provenance of the input.

For anonymous relational data, the [Rust relation encoder and decision audit](docs/relation-encoders.md)
(`jcube_arrow_ipc::RelationEncoder`, `jcube_arrow_ipc::decision::DecisionAudit`, Python Arrow IPC bindings `jc.relation_encode_native` and `jc.decision_audit_native`)
learn conditional embeddings over paths and check decision preservation
independently. The audit returns concrete conflicting origins when a
projection erases a distinction required downstream.

For schema and ontology alignment across opaque enterprise databases and OWL/RDF TBoxes, the zero-`torch` [JCube ↔ O-Laya ontology alignment bridge](docs/ontology-and-rust-kernels.md#4-jcube--o-laya-ontology-alignment-bridge-event_jepa_cubealignment-olaya-align-v1) (`jc.align_abox_to_ontology`, `jc.align_abox_to_abox`, `jc.extract_extensional_profile`, `jc.audit_alignment_decisions`) pairs JCube's pure-Rust extensional profiling, FK discovery, tail regimes, and `DecisionAudit` with O-Laya's merged-TBox OWL 2 RL coherence repair and Abbreviatio warrant gating over Arrow IPC (`olaya-align-v1`). See [`examples/ontology_alignment_quickstart.py`](examples/ontology_alignment_quickstart.py) and the reproducible 5-track benchmark in [`docs/benchmarks/joint-ontology-alignment.md`](docs/benchmarks/joint-ontology-alignment.md).

The saved Arrow IPC file contains node IDs, fixed-size float vectors and a
training receipt. The twin API, command-line reader, ingestion adapters and
bridge align these by ID. Reordering the graph leaves the mapping intact.
Duplicate, missing and extra IDs fail before serving or writing any vectors.
Use the same vocabulary as training for historical anonymous matrices since
they only carry row positions. A row-count mismatch now fails. Explicit
`.pt` and `.pth` inputs support one contiguous floating-point matrix in the standard
protocol-2 ZIP layout. The reader only disassembles the metadata. It never
unpickles the checkpoint. Convert other training formats in their original
environment before import.

For streamed training input, `ArrowBatchLoader` defaults to NumPy views
backed by Arrow buffers. Reading uses at most the requested batch size
and preserves source chunk boundaries. A sliced ragged column borrows only
its visible values and rebases its offsets when necessary. Use
`writable=True` for copies or `backend="torch"` for historical consumers
with their own reference environment.

The Rust kernel fits pairwise rankings on undirected edges, excludes known
neighbours from negative sampling and reports in-sample diagnostics. Input
order and duplicate edges leave the result unchanged. The vector operations
also accept fixed-size Arrow float lists from other encoders. JCube serializes
the input over its Arrow IPC boundary. `predict_sequence` fits a per-column
autoregression in row order. `CalibratedTailFlow.meta_fit()` selects a
Student-t parameter on synthetic examples. It has its own JSON checkpoint
format. These methods do not load neural checkpoints or imply model parity.

The default HyperTailFlow class uses this native scorer for synthetic fitting,
checkpoint round trips, and Arrow predictions. Calibration runs in one Rust
call and reuses the transformed rows and covariance across candidate values.
Only numeric inputs are accepted. Scores describe the input batch. The
checkpoint is always JSON, regardless of the filename. Loading never
deserializes a Python object.

The earlier Perceiver model, its neural configuration, table compilation,
and invertible transforms remain available explicitly from
`event_jepa_cube.reference_hyper_tail_flow`. Use that module for the
historical experiments and their trusted checkpoints. A native score is
not a neural likelihood or a classifier prediction. The reference imports
and weights are separate from the native API.

## Scoped Arrow database streams (v0.6.0)

Use a scope for ADBC queries that may end early. Closing the scope releases
the reader before its cursor, even when the first batch is never requested.
Drivers control ADBC batch sizes. The scoped API rejects table-only drivers.

```python
import event_jepa_cube as jc

with jc.connect("sqlite:///example.sqlite", driver="adbc") as db:
    with db.catalog_stream() as catalog:
        for batch in catalog:
            print(batch.column("table_schema"), batch.column("table_name"))
    with db.stream_scoped("SELECT ? AS n", (42,)) as rows:
        print(rows.read_next_batch())
```

The catalog keeps names separate, filters PostgreSQL by SELECT privilege,
and limits DuckDB results to the selected database. Install the `db-arrow`
extra to use the SQLite and PostgreSQL ADBC drivers.

## Pure-Rust Arrow Runtime, Ontology Engine (TBox + ABox) & Multi-Target Wheels (`v0.5.1`, Zero-`torch`)

Every core production kernel — entity identity hashing, SCFT/GPD tail diagnostics, EVT score calibration, zero-copy Arrow C Data Interface column signatures, batch Rayon table profiling, zero-shot correlated Student-$t_\nu$ tabular anomaly scoring, pure-Rust RDF/TBox parsing (Turtle `.ttl`, JSON-LD `.jsonld`, N-Quads/N-Triples `.nq`/`.nt`), and Arrow IPC edge discovery / level-split / placeholder detection / multi-hop inherited-read walks — ships compiled in **pure Rust** inside `libjcube_arrow_ipc` (`cdylib`, zero PyO3/NumPy ABI coupling). All PyTorch modules in `event_jepa_cube` are **100% lazy (PEP 562 `__getattr__`)**, so production runtimes never import or allocate PyTorch unless a neural model is explicitly called. See the full **[Ontology & Pure-Rust Arrow Kernels Guide](docs/ontology-and-rust-kernels.md)**.

### Measured Native Rust Performance (warm dylib, zero `torch`)

| Kernel | Workload | Pure Rust (`v0.5.1`) | Throughput / Capabilities |
| :--- | :--- | ---: | :--- |
| `table_column_signatures` (Rayon batch) | `100 cols × 10,000 rows` | **33.82 ms** | **0.34 ms/col** (all 100 cols in parallel, full Arrow Date/Timestamp/Binary/Decimal parity) |
| `column_signature` (Arrow C Data zero-copy) | `1 col × 10,000 rows` | **1.46 ms** | Zero IPC serialization (`FFI_ArrowArray` pointer handoff) |
| `tail_profile_native` (`jcube_tail_profile`) | `1,000` / `10,000` / `100,000` rows | **0.81 / 1.34 / 10.47 ms** | **1.5–5.3× faster** than Python/NumPy |
| `rolling_evt_calibrate_native` (`jcube_rolling_evt_calibrate`) | `23,700` SMD events (`W=500`, burst-SPOT) | **28.80 ms** | **823k ev/s** (**45.8× faster** than Python, `100.0%` alarm agreement, zero-`torch`/zero-NumPy) |
| `tailflow_score_table` (zero-shot) | `10,000` / `100,000` rows × 16 cols | **4.65 / 38.37 ms** | **2.61M rows/sec** (shrinkage Cholesky Student-$t_\nu$, `adapt_steps=0`) |
| `identity_keys` (`jcube_graph_identity_keys`) | `100,000` string IDs | **6.04 ms** | **16.5M keys/sec** (SHA-256 + collision check) |
| `parse_tbox_native` (`jcube_parse_tbox`) | `.ttl` / `.jsonld` / `.nq` / `.nt` | **Pure Rust** | Zero RDF/JSON crate deps → Arrow quad table `(s, p, o, g)` |
| `score_edge_native`, `level_split_native`, `detect_placeholders_native`, `inherited_walk_native` | Relational Arrow IPC tables | **Pure Rust + Rayon** | Edge containment/uniqueness/cycles, complementary fill-rate splits, lexical placeholder detection, fan-out-guarded multi-hop walks |
| `RelationEncoder` & `decision::DecisionAudit` (Rust `rlib`) | Anonymous relational `(anchor, path, value)` & `(origin, required/projection)` Arrow batches | **Pure Rust (`rlib`)** | Disjoint-fold conditional path embeddings (`MAX_WORK = 32M`) and exact finite-support decision preservation audits with concrete collision witnesses ([docs/relation-encoders.md](docs/relation-encoders.md)) |

### Ontology-Native TBox + ABox Binding (`jc.bind_ontology`)
Pass a **TBox** (`.ttl`, `.jsonld`, `.nq`/`.nt`, or Arrow quads) and an **ABox** (any `jc.connect(...)`, `jc.connect_databricks(...)`, DuckDB connection, or Arrow table dict) directly:

```python
import event_jepa_cube as jc

with jc.connect("prod.duckdb") as db:
    model = jc.bind_ontology(tbox="commerce_tbox.ttl", abox=db)
    bindings = model.bind_columns("daily_sales")  # Rust signatures + TBox domain/range/vocab
    audit = model.verify_invariants(
        "daily_sales",
        period_col="period_label",
        expected_periods=["Sep 2026", "Oct 2026", "Dec 1-7 2026"],
        value_col="reported_sales_usd",
    )
    # Deterministically surfaces non-additive basis guards (1P vs 3P),
    # freshness skews, missing (UNOBSERVED != 0) periods, sentinel (-1) conservation & tail anomalies
```

### Monotonic Tail Regime Guards & Burst-SPOT Streaming EVT (`HYP-012`)
`tail_profile()`, `tail_profile_native()`, and `rolling_evt_calibrate_native()` enforce statistical invariants across Python and Rust (`INV-004`, `INV-007`):
- **Strict monotonic sample guard**: exceedances are counted strictly above the requested `gpd_quantile` (never lowered to the median on small $n$); any sample with fewer than `min_tail_exceedances` (default `20`) returns `"insufficient_tail_sample"`.
- **Hill / GPD shape reconciliation & Smith (1985) pole guard**: negative GPD shape ($\hat{\xi} < 0$, bounded upper tail) can never be classified as `"extremistan_infinite_variance"` or `"extremistan_infinite_mean"`, and GPD MLE guards the unbounded $\xi \le -0.95$ boundary pole with tie-preserving quantiles.
- **Burst-gated + winsorized streaming SPOT (`StreamingEVTDetector.burst_spot()`, `MultiChannelEVTDetector.burst_spot()`, `jc.rolling_evt_calibrate_native(...)`)**: single-step hard SPOT exclusion on a finite ring buffer triggers a right-tail censoring ratchet (`63.3%` stationary false alarms, `91.32%` SMD-28 flags). Opt-in `burst_spot` (`min_consecutive_to_exclude=3`, `exclude_alpha=0.02`, `winsorize_alpha=0.01`, `max_consecutive_exclusions=W`) stays calibrated on stationary $\mathcal{N}(0,1)$ / $t_3$ streams (`5.1% / 5.0%`), preserves 400-step plateau recall (`100%`) and permanent shift recovery (`5.0%`), and lifts locked 22-server held-out SMD (`556,450` events) ROC-AUC `0.7189 → 0.8129`, PR-AUC `0.1018 → 0.1512`, and F1 `0.1390 → 0.1995` ([`docs/benchmarks/hyp012-burst-spot-smd28.json`](docs/benchmarks/hyp012-burst-spot-smd28.json)); `exclude_anomalies=False` is the default across all streaming EVT APIs (`StreamingEVTDetector`, `MultiChannelEVTDetector`, `rolling_evt_calibrate_*`, and `TailFlow.fit_evt` / `score_sequence_anomalies`) for strict `<10%` alarm budgets.

### Prebuilt Multi-Target Wheels (All 64 Modules, All 13 Extras)
Every GitHub Release ships verified `py3-none-<platform>` wheels (working across Python 3.11+) plus `py3-none-any`, `tar.gz`, and `SHA256SUMS.txt`:
- `macosx_11_0_arm64` (Apple Silicon) · `macosx_10_12_x86_64` (macOS Intel)
- `manylinux_2_17_x86_64` (Linux x86_64) · `manylinux_2_17_aarch64` (Linux ARM64)
- `win_amd64` (Windows x64) · `py3-none-any` (pure-Python fallback)

```bash
# Install core + native Rust runtime (zero torch)
pip install event-jepa-cube

# Install with specific extras or everything (all supported extras)
pip install "event-jepa-cube[native,db,databricks-mlflow]"
pip install "event-jepa-cube[all]"

# Rebuild all 5 native platform wheels locally
python3 scripts/build_wheels.py
```

---

## TailFlow & HyperTailFlow — Unified Single-Pass Heavy-Tailed Normalizing Flows

Most tabular and time-series ML stacks stitch together separate models for **density estimation**, **classification**, **probabilistic forecasting**, and **anomaly detection**, while Gaussian-base normalizing flows provably suffer **tail-rate collapse** under heavy-tailed data ($\xi > 0$). **TailFlow** ([`tail_flow.py`](event_jepa_cube/tail_flow.py)) unifies all four tasks in a **single exact invertible forward pass**, and **HyperTailFlow** ([`hyper_tail_flow.py`](event_jepa_cube/hyper_tail_flow.py)) generalizes it zero-shot across unseen tabular schemas of arbitrary dimensionality $D$:

1. **Exact Heavy-Tailed Marginal PIT (`GPDMarginalPIT`)** — Combines smoothed empirical CDF bulks with Peaks-Over-Thresholds **Generalized Pareto Distribution (GPD)** tails mapped via $F_{t_{\nu_0}}^{-1}$, preserving exact polynomial power-law decay without Gaussian tail collapse.
2. **Volume-Preserving Rational-Quadratic Spline (RQS) Flows** — Bi-Lipschitz Durkan RQS coupling layers paired with ActNorm, LU-factored mixing (or variable-$D$ orthogonal **Householder reflections** in HyperTailFlow), and a class-conditional **Student-$t$ Mixture** base density with Bayes posterior inference and log-density + SPOT EVT anomaly scoring.
3. **Causal Residual-Bijection & Irregular Continuous-Time Forecasting** — Decomposes multivariate horizons via a causal trend-seasonal locator (`_LinearTrendSeasonalLocator`) and continuous-time exponential-decay `FastWeightTemporalMemory` with zero future lookahead.
4. **Zero-Shot Schema-Agnostic Transfer (`HyperTailFlow`)** — A Perceiver LoRA hypernetwork pretrained purely on synthetic variable-$D$ heavy-tailed tasks (20 s on CPU) compiles weights for unseen real-world schemas in **26–475 ms** with **zero gradient steps** on real data.

### Key Benchmark Highlights

| Benchmark Suite | Task | Metric | TailFlow / HyperTailFlow | Strongest Baselines |
| :--- | :--- | :--- | :--- | :--- |
| **ADBench-16** (3 seeds) | Tabular Anomaly Detection | ROC-AUC / PR-AUC | **0.9056 / 0.7685 (#1)** · HyperTailFlow zero-shot **0.8937 (#2)** | Isolation Forest, ECOD, COPOD, DeepSVDD, NSF |
| **SMD-28** (all 28 machines, 38D, non-PA) | Multivariate Time-Series AD | PR-AUC / ROC-AUC | **0.3935 / 0.8519** | EVT SPOT (`0.2011` PR-AUC) |
| **UCI `Wdbc`** ($D=30$, 3 seeds) | Density & Classification | NLL / ROC-AUC | **-39.56 nats** (+7.15 over NSF) / **0.9940** | NSF (`-32.41`), LightGBM (`0.9927`), CatBoost (`0.9926`) |
| **UCI `Magic`** (3 seeds) | Classification & Calibration | ROC-AUC / Acc / ECE | **0.9399 / 0.8826 / 0.0126** | CatBoost (`0.9361 / 0.8816 / 0.0156`), LightGBM (`0.9354 / 0.8778`) |
| **UCI `Banknote`** (3 seeds) | Classification & Calibration | ROC-AUC / Acc / ECE | **1.0000 / 0.9992 / 0.0010** | CatBoost, LightGBM, NSF |
| **ETT (`ETTh1`, `ETTh2`)** ($L=96, H\in\{24,96\}$) | Probabilistic Forecasting | CRPS / Joint NLL | **Lowest CRPS on `ETTh1`**; **lowest joint NLL on all 4 settings** | PatchTST-Quantile, DeepAR ($t$), DLinear, LightGBM-Q, SeasonalNaive |
| **PhysioNet `eICU-CRD`** (hospital-disjoint) | Irregular Clinical Labs | Conditional Step NLL | **-1.015 nats** reduction (HyperTailFlow) | Static / regular-grid flow baselines |

---

## First-Principles Formal Verification in Lean 4 (`0 sorry`)

All core mathematical and structural guarantees of **JCube** (**TailFlow**, **HyperTailFlow**, **Latent Distillation**, **Platonic PRH**, **Typed Measure Algebra**, **W3C JSON-LD 1.1**, **Ontology Alignment**, **Burst-SPOT Rolling EVT**, and **Causal Graph Discovery**) are machine-checked from first principles in **Lean `v4.36.0` + Mathlib `v4.36.0`** (`lake build` exits `0`, **zero `sorry`**, **zero `admit`**, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only — with **39 constructive theorems** depending on **no axioms at all**):

| Module | Theorem / Guarantee | Key Machine-Verified Results |
| :--- | :--- | :--- |
| [`lean/TailFlow/Calculus.lean`](lean/TailFlow/Calculus.lean) | First-Principles Derivative Engine | `HasDeriv1`, Carathéodory chain rule, `exp` / `log` / `rpow` derivatives |
| [`lean/TailFlow/MarginalPIT.lean`](lean/TailFlow/MarginalPIT.lean) | **Proposition 1** — `GPDMarginalPIT` | GPD PDF/CDF & limit `1`, exponential fallback, 3-piece continuity, global `StrictMono`, global bijection |
| [`lean/TailFlow/Bijections.lean`](lean/TailFlow/Bijections.lean) | **Theorem 1** — Exact Invertibility & Jacobian | Durkan RQS $C^1$ matching & quadratic inverse, `_ActNorm`, `_LULinear`, Householder $\log\|\det\| = 0$, Bayes temperature calibration invariance |
| [`lean/TailFlow/RegularVariation.lean`](lean/TailFlow/RegularVariation.lean) | **Theorem 2** — Tail Preservation vs. Gaussian Collapse | Exact power-law ray exponents (`-(1 + (ν_min + D - 1)/(ν_0 ξ))`, `-(D + 1/ξ)`), bi-Lipschitz Gaussian collapse, $D_{\mathrm{KL}} = +\infty$ ($\xi \ge 1/2$), super-exponential $\chi^2$ explosion ($\forall \xi > 0$) |
| [`lean/TailFlow/TemporalMemory.lean`](lean/TailFlow/TemporalMemory.lean) | **Theorem 3** — Continuous-Time Stability & Causality | Decay semigroup, exact closed-form `FastWeightTemporalMemory` kernel, BIBO stability, zero-axiom `causal_fold_zero_lookahead` |
| [`lean/TailFlow/LatentDistillation.lean`](lean/TailFlow/LatentDistillation.lean) | **Sedenion Distillation** — Eq. (8)–(9), Prop. 1–2, Thm. 5–6 | Exact NLL perturbation identity & logit-range bound, zero-axiom `greedy_prefix_preserved`, frame invariance, vocabulary-metric Pythagorean equivalence, margin trust-region bound |
| [`lean/TailFlow/Platonic.lean`](lean/TailFlow/Platonic.lean) | **Platonic PRH** (`arXiv:2610.39302v1` & `HYP-015`) | Orthogonal JEPA invariance & single rotation `Q = Q_B Q_Aᵀ`, spectral trace & streaming cross-Gram identities, `σ = √(c⁻² - 1)` Tikhonov equivalence, Theorem 3 lower bound `2k(1 - ρ)`, pair-free GW invariance, Affine Illusion, SIGReg–GW Paradox, Anchor Breaking & Capacity Inversion iff (`21` theorems) |
| [`lean/TailFlow/MeasureAlgebra.lean`](lean/TailFlow/MeasureAlgebra.lean) | **Typed Measure Algebra & Causal Table** | Zero-axiom `Space`/`Morphism` category laws, affine inverse & chain-rule log-det, Student-$t$ log-convexity, Gibbs/KL/MI non-negativity, zero-axiom `causal_prefix_forecast_zero_lookahead` (`27` theorems) |
| [`lean/TailFlow/JsonLd.lean`](lean/TailFlow/JsonLd.lean) | **W3C JSON-LD 1.1 API & Recommended Context** | `@protected` conflict fail-closedness, zero-axiom `@reverse` involution & value expansion idempotence, W3C Recommended Context IRI validity (`12` theorems, `6` zero-axiom) |
| [`lean/TailFlow/Alignment.lean`](lean/TailFlow/Alignment.lean) | **Ontology Alignment, `DecisionAudit` & `RelationEncoder`** | Exact factorization iff zero collisions, zero-axiom partial-support fail-closedness & `owl:disjointWith` blocking, disjoint-fold query isolation & centered unit-norm `RelationEncoder` basis (`15` theorems, `9` zero-axiom) |
| [`lean/TailFlow/RollingEVT.lean`](lean/TailFlow/RollingEVT.lean) | **Burst-SPOT & Causal Rolling EVT** (`INV-004`, `INV-007`) | Two-sided GPD/exponential bijections, Smith (1985) pole guard, Grimshaw `σ_hat > 0`, conditional Winsorization & zero-axiom adaptation bypass, Burst-SPOT spike admission & zero-lookahead prefix invariance (`15` theorems, `6` zero-axiom) |
| [`lean/TailFlow/GraphDiscovery.lean`](lean/TailFlow/GraphDiscovery.lean) | **Edge Discovery, Causal Truncation & `node_id` Gather** | Unit-interval ratios, symmetric level-split, zero-axiom F6 duplicate-parent fan-out guard, self-loop cycle guard, subject/object/scope 2-hop truncation & permutation-invariant `node_id` gather (`14` theorems, `12` zero-axiom) |
| [`lean/TailFlow/EndToEnd.lean`](lean/TailFlow/EndToEnd.lean) | **End-to-End Pipeline Composition** | Zero-axiom 4-stage sequential causal stream invariance (`GraphDiscovery → TemporalMemory → RollingEVT → MeasureAlgebra`), unified 7-layer zero-axiom constructive contract & unified 7-layer probabilistic contract (`3` theorems, `2` zero-axiom) |
| [`lean/TailFlow.lean`](lean/TailFlow.lean) | Umbrella Audit Target | Imports all 13 modules via [`lean/TailFlow/Theorems.lean`](lean/TailFlow/Theorems.lean) with **125 live `#print axioms` checks** (`39` zero-axiom, `scripts/audit_lean_proofs.py`) |

```bash
cd lean && lake build && cd .. && python3 scripts/audit_lean_proofs.py
```

### Zero-Mathlib Lean 4.37.1 DDP Sharding Certificate (`lean-cert/`)

Alongside the Mathlib `v4.36.0` `TailFlow` suite in `lean/`, [`lean-cert/`](lean-cert/) provides a standalone zero-Mathlib, zero-axiom **`JCubeCert`** package (`leanprover/lean4:v4.37.1`, `375` declarations, **10/10 zero-axiom roots**: `0 propext`, `0 Classical.choice`, `0 Quot.sound`, `0 sorry`) sharing `ZeroAxiom.NatC` ([`lean-cert/JCubeCert/NatC.lean`](lean-cert/JCubeCert/NatC.lean)). [`DDPShardCert.lean`](lean-cert/JCubeCert/DDPShardCert.lean) certifies multi-GPU DDP node sharding (`v6_ddp_shard_{bounds,disjoint,complete,unique}`, `v6_ddp_small_total_tail`, `v6_balanced_shard_{bounds,disjoint,complete,unique}`) and `v6_int4_emb128_no_int32_overflow` for [`event_jepa_cube/ddp_shard.py`](event_jepa_cube/ddp_shard.py) (verified by 74 tests in [`tests/test_ddp_shard_cert.py`](tests/test_ddp_shard_cert.py)). Reproduce the build, axiom gate, cone slice, and independent Rust `leanbc` bytecode verification + tamper control with `./scripts/verify_lean_cert.sh` (automated in [`.github/workflows/lean.yml`](.github/workflows/lean.yml)).

---

## Reference models on Arrow databases → `.fit()` / `.predict()` / `.transform()`

`jc.connect(...)` connects to DuckDB, PostgreSQL, SQLite, MySQL, Arrow Flight SQL, Snowflake, BigQuery, Parquet/CSV/IPC files, or any ODBC DSN — **always preferring Apache Arrow native transports first** (`ADBC` → `DuckDB-Arrow` → `ConnectorX` → `arrow-odbc`) with **automatic plain `pyodbc` / DB-API fallback**. Both `TailFlow` and `HyperTailFlow` infer dimensions and classes automatically and expose standard scikit-learn verbs directly over database tables, SQL queries, Arrow tables, DataFrames, or NumPy arrays:

```bash
pip install -e ".[native]"               # Native Arrow APIs
# The neural examples below also require a separate PyTorch reference environment.
pip install -e ".[db-arrow]"             # Optional ADBC drivers (Postgres, SQLite, FlightSQL)
pip install -e ".[db-odbc]"              # Optional plain ODBC fallback (pyodbc)
```

```python
import event_jepa_cube as jc

# Arrow-native first (ADBC -> DuckDB-Arrow -> ConnectorX -> arrow-odbc -> plain pyodbc fallback)
with jc.connect("prod.duckdb") as db:  # or "postgresql://...", "sqlite:///app.db", "odbc://DSN=ERP"
    # 1. Zero-config fit directly on a database table or SQL query
    model = jc.TailFlow().fit(db.table("telemetry"), target="fault", exclude=["row_id"])

    # 2. Standard scikit-learn verbs (all accept TableRef, Arrow, DataFrame, or NumPy)
    live = db.table("telemetry_live").where("sensor_ok = true")
    preds = model.predict(live)  # class labels (or forecast / anomaly flags)
    probs = model.predict_proba(live)  # calibrated Bayes posteriors
    latent = model.transform(live)  # exact bijective latent Student-t coordinates
    rebuilt = model.inverse_transform(latent)  # exact inverse back to raw input units
    score = model.score(live)  # accuracy (labeled) or mean exact log-likelihood

    # 3. Single-pass Arrow output -> write predictions straight back to the DB
    scored = model.predict_arrow(live)
    db.write("telemetry_scored", scored, mode="replace")

# Or as a one-liner directly from a database URI:
model = jc.TailFlow.from_db("postgresql://user:pass@host/prod", "SELECT * FROM telemetry", target="fault")
```

Inspect active transports and installed drivers anytime with `db.info()` and `jc.available_db_drivers()`. For raw NumPy arrays, `jc.TailFlow().fit(x_train, y_train)` and `model.predict_all(x_test)` work identically with zero config boilerplate.

### Ultracompatible Databricks Integration

`jc.connect_databricks(...)` and `jc.connect("databricks://...")` run across Databricks Notebooks, Serverless Jobs, Databricks Connect, local machines, and CI — resolving Databricks Unified Auth automatically across a 7-tier Arrow-first → Simba ODBC fallback chain (including zero-dependency REST Arrow IPC), plus Unity Catalog 3-level quoting & Volumes, managed Delta write-back, distributed Spark `mapInArrow` scoring (`jc.score_spark_dataframe`), MLflow Unity Catalog `pyfunc` registration (`jc.log_tailflow_to_mlflow`), and Lakebase Postgres (`jc.connect_lakebase`):

```python
import event_jepa_cube as jc

with jc.connect_databricks(catalog="my-catalog", schema="telemetry") as db:
    model = jc.TailFlow().fit(db.table("train_sensors"), target="fault")
    scored = model.predict_arrow(db.table("live_sensors"))
    db.write("scored_sensors", scored, mode="replace")
    db.save_model(model, "/Volumes/my-catalog/ml/artifacts/tailflow_v1.pt")
```

See the full **[Databricks Guide](docs/databricks.md)**, **[Database Connectors Guide](docs/database-connectors.md)**, **[TailFlow & HyperTailFlow Guide](docs/tailflow-guide.md)**, and **[Documentation Hub](docs/README.md)**.

---

## Event-JEPA-Cube Architecture & Project Goals

Event-JEPA-Cube complements TailFlow/HyperTailFlow with a Python/Arrow/DuckDB framework for processing long, irregular event sequences and multi-semantic entity relationships using Joint-Embedding Predictive Architecture (JEPA) principles — addressing fixed context windows, quadratic memory scaling, and single-modality bias via hierarchical temporal processing, multi-modal embedding cubes, and mathematically grounded regularizers.

JCube tests whether independently trained JEPA encoders can learn compatible representations of the
same evolving entity state. The [Platonic representation experiment](docs/platonic-representation.md)
and the full-scale 29k Flickr30k [`HYP-015` GPU → pure-Rust CPU transfer study](docs/research/hyp015-platonic-jepa-gpu-to-rust.md)
test how the choice of positive pairs affects alignment and downstream transfer, extended with
zero-copy [Arrow-first pipelines](docs/arrow-first-pipeline.md), the
[HyperPlatonic-JEPA schema compiler & fast-weight encoder](docs/hyper-platonic-encoder.md), and
[Taleb SCFT fat-tail & POT-JEPA hospital audits](docs/fat-tail-multidimensional-audit.md).

1. **Process irregular event sequences at scale** — Handle 5K-10K+ events with O(m log m) memory complexity, compared to O(n^2) in standard Transformers, using hierarchical temporal aggregation that respects irregular timestamps.

2. **Unify multi-modal entity representations** — Combine text, image, audio, sensor, and behavioral embeddings into a single entity representation (the "Embedding Cube") with cross-modal relationship discovery via cosine similarity.

3. **Ground embeddings in theory** — Implement eight regularizers from JEPA research published in 2025–2026. These target embedding shape, sparsity, covariance, scale, spectral health, temporal change, and multimodal correlation without relying on stop-gradients or EMA teachers.

4. **Stay lightweight and extensible** — Minimal runtime dependencies (PyArrow and DuckDB). PyTorch is optional (only needed for regularizers). Decorator-based plugin system for custom embeddings and models.

---

## Installation

```bash
# Core library (PyArrow >= 23.0.1 and DuckDB >= 2.0 required; includes Arrow-first DB connectors & zero-dep Databricks REST Arrow IPC)
pip install -e .

# Native numerical support
pip install -e ".[native]"

# Optional database driver extras (Arrow-native ADBC drivers and/or plain ODBC fallback)
pip install -e ".[db-arrow]"             # ADBC native drivers (PostgreSQL, SQLite, Flight SQL)
pip install -e ".[db-odbc]"              # Plain ODBC fallback (pyodbc)
pip install -e ".[db]"                   # Both Arrow ADBC and plain ODBC fallback

# Optional Databricks extras
pip install -e ".[databricks]"           # databricks-sdk + databricks-sql-connector (Cloud Fetch Arrow)
pip install -e ".[databricks-mlflow]"    # Adds MLflow Unity Catalog pyfunc registry support

# Complete test and development dependencies
pip install -e ".[test]"

# Supported extras including native learning and tests
pip install -e ".[all]"
```

---

## Quick Start

```python
from event_jepa_cube import EventJEPA, EventSequence

# 1. Create an event sequence with embeddings and timestamps
sequence = EventSequence(
    embeddings=[[0.1, 0.2, 0.3], [0.0, 0.1, 0.0], [0.2, 0.2, 0.2]], timestamps=[1.0, 2.0, 3.0], modality="text"
)

# 2. Process with hierarchical temporal aggregation
processor = EventJEPA(embedding_dim=3, num_levels=2, temporal_resolution="adaptive")
representation = processor.process(sequence)

# 3. Detect salient patterns (z-score thresholding)
patterns = processor.detect_patterns(representation)

# 4. Predict next events (trend-based extrapolation)
predictions = processor.predict_next(sequence, num_steps=3)

print("Representation:", representation)  # Temporally-weighted aggregate
print("Patterns:", patterns)  # Indices of salient dimensions
print("Predictions:", predictions)  # Next predicted embeddings
```

Run the included example:

```bash
python -m examples.basic_usage
```

---

## Core Components

### EventJEPA — Sequence Processor

Processes irregular event sequences through multi-level temporal windowing with exponential time-decay weighting.

```python
from event_jepa_cube import EventJEPA, EventSequence

# Simulated user journey: browsing, idle, then purchase
sequence = EventSequence(
    embeddings=[
        [0.8, 0.1, 0.0],  # browse product A
        [0.7, 0.2, 0.1],  # browse product B
        [0.1, 0.0, 0.0],  # idle
        [0.2, 0.9, 0.8],  # add to cart
        [0.1, 0.8, 0.9],  # purchase
    ],
    timestamps=[1.0, 2.0, 50.0, 51.0, 52.0],  # note the irregular gap
    modality="behavior",
)

processor = EventJEPA(
    embedding_dim=3,
    num_levels=2,  # 2 hierarchical levels
    temporal_resolution="adaptive",  # split at natural timestamp gaps
)

# Process: groups [browse, browse] and [idle, cart, purchase] into
# separate windows based on the gap, aggregates with recency weighting,
# then merges at the next level.
representation = processor.process(sequence)

# Detect which embedding dimensions are most salient
salient_dims = processor.detect_patterns(representation)

# Predict next 3 events by exponentially-weighted trend extrapolation
next_events = processor.predict_next(sequence, num_steps=3)
```

**How it works:**

| Parameter | Effect |
|-----------|--------|
| `num_levels` | Number of hierarchical aggregation passes. Level 1 groups events into windows; level 2 merges windows; etc. |
| `temporal_resolution` | `"adaptive"`: splits at gaps > median inter-event interval. `"fixed"`: equal-width time bins. |
| Time-decay | Within each window, recent events get exponentially higher weight: `w_i = exp(-alpha * (t_max - t_i))` |

### EmbeddingCube — Entity Relationship Manager

Manages multi-semantic entities and discovers relationships through cosine similarity across shared embedding modalities.

```python
from event_jepa_cube import EmbeddingCube, Entity

# Create entities with multi-modal embeddings
laptop = Entity(
    embeddings={
        "text": [0.9, 0.1, 0.0, 0.2],  # from product description
        "image": [0.3, 0.8, 0.1, 0.0],  # from product photo
        "behavior": [0.5, 0.5, 0.7, 0.1],  # from purchase patterns
    },
    hierarchy_info={"category": "electronics", "subcategory": "laptops"},
)

phone = Entity(
    embeddings={
        "text": [0.85, 0.15, 0.05, 0.18],  # similar text embedding
        "image": [0.2, 0.7, 0.2, 0.1],  # somewhat similar image
        "behavior": [0.6, 0.4, 0.8, 0.05],  # similar purchase pattern
    },
    hierarchy_info={"category": "electronics", "subcategory": "phones"},
)

headphones = Entity(
    embeddings={
        "text": [0.1, 0.0, 0.9, 0.8],  # very different text
        "audio": [0.5, 0.5, 0.5, 0.5],  # different modality entirely
    },
    hierarchy_info={"category": "electronics", "subcategory": "audio"},
)

cube = EmbeddingCube()
cube.add_entity(laptop)
cube.add_entity(phone)
cube.add_entity(headphones)

# Discover relationships (cosine similarity >= threshold)
relationships = cube.discover_relationships(entity_ids=[laptop.id], threshold=0.7)
# laptop <-> phone: high cosine similarity on shared modalities + hierarchy bonus
# laptop <-> headphones: only "text" is shared, low similarity — excluded

print(relationships)  # {laptop.id: [phone.id]}
```

**Similarity computation:**
1. Find shared embedding modalities between two entities
2. Compute cosine similarity per shared modality
3. Average across modalities
4. Add +0.1 bonus (capped at 1.0) if `hierarchy_info["category"]` matches
5. Include only if final similarity >= `threshold`

---

## JEPA Regularizers

Event-JEPA-Cube implements eight regularizers from recent JEPA research that control embedding distribution, covariance, sparsity, scale, spectral health, temporal change, and multimodal correlation. These require PyTorch.

### SIGReg — Sketched Isotropic Gaussian Regularization

From [LeJEPA (arXiv:2511.08544)](https://arxiv.org/abs/2511.08544). Enforces an isotropic Gaussian distribution on embeddings — proven to be the optimal distribution that minimizes worst-case downstream prediction risk.

**How it works:** Projects embeddings onto M random unit-norm directions, then compares each 1D projected distribution to N(0,1) using the Epps-Pulley characteristic function test via trapezoidal quadrature.

```python
from event_jepa_cube.regularizers import SIGReg

sigreg = SIGReg(
    num_directions=64,  # M random projection directions
    sigma=1.0,  # Epps-Pulley weighting window
    num_quadrature_points=17,  # integration precision
)

# In your training loop:
embedding_batch = encoder(input_batch)  # (N, d) tensor
reg_loss = sigreg.compute_loss(embedding_batch)
total_loss = prediction_loss + 0.05 * reg_loss
total_loss.backward()
```

### WeakSIGReg — Covariance Regularization

From [Weak-SIGReg (arXiv:2603.05924)](https://arxiv.org/abs/2603.05924). A computationally cheaper variant that targets only the covariance matrix (not the full characteristic function), suitable as a general training stabilizer for supervised settings.

```python
from event_jepa_cube.regularizers import WeakSIGReg

weak = WeakSIGReg(sketch_dim=64)  # random sketch dimension K

# Loss = ||sketch(Cov(Z)) - sketch(I)||_F^2
reg_loss = weak.compute_loss(embedding_batch)
```

### RDMReg — Rectified Distribution Matching

From [Rectified LpJEPA (arXiv:2602.01456)](https://arxiv.org/abs/2602.01456). Generalizes SIGReg by matching embeddings to a Rectified Generalized Gaussian (RGG) distribution, enabling explicit control over sparsity (up to 95% zero entries).

```python
from event_jepa_cube.regularizers import RDMReg

rdmreg = RDMReg(
    p=2.0,  # distribution shape (2.0=Gaussian, 1.0=Laplacian)
    target_sparsity=0.5,  # 50% of entries will be zero
    num_projections=64,  # sliced Wasserstein projections
)

# Uses sliced 2-Wasserstein distance with ReLU rectification
reg_loss = rdmreg.compute_loss(embedding_batch)
```

### NormReg — Representation-Norm Regularization

From [BiJEPA (arXiv:2603.00049)](https://arxiv.org/abs/2603.00049). Penalizes deviation of per-sample squared norms from the isotropic Gaussian expectation `E[||z||^2] = d`. Symmetric (bidirectional) prediction without a stop-gradient or EMA teacher admits "representation explosion" — both predictors inflate norms instead of learning structure. NormReg closes that escape (and the collapse-to-zero one) while leaving the distribution's shape to SIGReg-family regularizers.

```python
from event_jepa_cube.regularizers import NormReg

normreg = NormReg(target_scale=1.0)  # target for ||z||^2 / d

# Loss = mean(( ||z||^2 / d - 1 )^2)
reg_loss = normreg.compute_loss(embedding_batch)
```

### SACReg — Spectral Anti-Collapse Regularization

From [λ-JEPA (arXiv:2609.35288)](https://arxiv.org/abs/2609.35288). Applies mean, covariance-trace, and log-determinant penalties directly to the backbone representation used downstream. This addresses the projector/backbone mismatch: a healthy projected embedding does not guarantee a healthy backbone.

```python
from event_jepa_cube.regularizers import SACReg

sacreg = SACReg(eps=1e-4)
backbone_loss = sacreg.compute_loss(backbone_embeddings)
```

### SubSIGReg — Subspace Gaussian Regularization

From [Sub-JEPA (arXiv:2605.09241)](https://arxiv.org/abs/2605.09241). Applies SIGReg to frozen row-orthonormal subspaces rather than forcing the full latent space to be isotropic. This is useful when task-relevant structure has lower intrinsic dimensionality.

```python
from event_jepa_cube.regularizers import SubSIGReg

subreg = SubSIGReg(num_subspaces=4, subspace_dim=16)
subspace_loss = subreg.compute_loss(embeddings)
```

Use `effective_rank(embeddings)` to compare representation geometries on training and validation data instead of assuming that higher rank is always better.

### TemporalDifferenceReg — Motion-Aware Prediction

From [MotionJEPA (arXiv:2609.23881)](https://arxiv.org/abs/2609.23881). Adds an embedding-difference MSE to the usual next-state objective, so static predictions cannot look accurate when the target is changing.

```python
from event_jepa_cube.regularizers import TemporalDifferenceReg

motion = TemporalDifferenceReg(delta_weight=1.0)
loss = motion.compute_loss(current, predicted_next, target_next)
```

### CorrelatedSIGReg — Correlated Gaussian Targets

From [MM-LeJEPA (arXiv:2610.24681)](https://arxiv.org/abs/2610.24681). Matches full covariance to a target with cross-modal correlation `rho`, rather than forcing every dimension or modality to be independent.

```python
from event_jepa_cube.regularizers import CorrelatedSIGReg

correlated = CorrelatedSIGReg(rho=0.5)
loss = correlated.compute_loss(joint_multimodal_embeddings)
```

### Choosing a Regularizer

| Regularizer | Use When | Complexity | Sparsity |
|-------------|----------|------------|----------|
| **SIGReg** | Self-supervised pretraining, replacing stop-gradients/EMA | O(N * M) | Dense |
| **WeakSIGReg** | Supervised training stabilization, preventing collapse | O(N * K) | Dense |
| **RDMReg** | Need sparse/interpretable features (anomaly detection, efficient inference) | O(N * M * log N) | Controllable |
| **NormReg** | Symmetric/bidirectional prediction (BiJEPA); scale control alongside any of the above | O(N * d) | Dense |
| **SACReg** | Protecting the backbone used for downstream transfer | O(N * d + d³) | Spectral |
| **SubSIGReg** | Preserving low intrinsic dimensionality while preventing collapse | O(K * N * M) | Subspace |
| **TemporalDifferenceReg** | Motion-aware sequential prediction | O(N * T * D) | Dynamic |
| **CorrelatedSIGReg** | Learning correlated multimodal geometry | O(N * d²) | Correlated |

### Bidirectional Training — BiJEPATrainer

From [BiJEPA (arXiv:2603.00049)](https://arxiv.org/abs/2603.00049). Trains a forward predictor (context → target) and a mirrored backward predictor (target → context) jointly, with cycle-consistency losses `g(f(ctx)) ≈ ctx` and `f(g(tgt)) ≈ tgt` capturing the informative signal in the inverse relationship that uni-directional prediction discards.

```python
from event_jepa_cube import BiJEPATrainer, MLPPredictor
from event_jepa_cube.regularizers import WeakSIGReg

forward = MLPPredictor(embedding_dim=768, context_length=5, num_steps=2)

trainer = BiJEPATrainer(
    forward,  # backward predictor auto-mirrored
    cycle_weight=1.0,  # weight of the two cycle-consistency terms
    norm_weight=0.01,  # NormReg against representation explosion
    regularizer=WeakSIGReg(),  # optional SIGReg-family term
)

history = trainer.train(sequences, epochs=100)
metrics = trainer.evaluate(sequences)  # forward_mse, backward_mse, cycle_mse, cosine_similarity
```

### Integrated Usage

```python
from event_jepa_cube import EventJEPA
from event_jepa_cube.regularizers import SIGReg

processor = EventJEPA(
    embedding_dim=768,
    num_levels=3,
    regularizer=SIGReg(num_directions=64),
    reg_weight=0.05,  # lambda balancing prediction vs regularization
)

# Combined loss: L = L_pred + 0.05 * L_SIGReg
total_loss = processor.compute_regularized_loss(embeddings, prediction_loss)
```

---

## Arrow-First HyperPlatonic-JEPA & Fat-Tail Analytics

Event-JEPA-Cube pairs zero-copy Arrow C++ data movement with LLM-to-weight fast-weight sequence encoding and Taleb *Statistical Consequences of Fat Tails* (SCFT) / Extreme Value Theory (EVT) diagnostics:

- **Arrow-First Zero-Copy (`event_jepa_cube.arrow_bridge`)**: `query_arrow`, `stream_arrow`, `encode_string_list_arrow`, `list_array_to_csr_torch`, and uncompressed memory-mapped Arrow IPC (`write_arrow_ipc`, `read_arrow_ipc_mmap`, `ArrowBatchLoader`) move DuckDB 2.0 streams and tokenized sequences directly into PyTorch tensors without Python object copies.
- **Schema-to-Weight Encoder (`HyperPlatonicEncoder.encode_arrow`)**: Compiles frozen text/LLM code-card vectors into per-token embeddings, key/value pairs, decay rates, and rank-8 Perceiver LoRA adapters, returning `HyperEncodingResult` with Angular-Radial decomposition (`directions`, `radial_energy`) and fast-weight surprise telemetry (`max_surprise`, `mean_surprise`, `spike_step`).
- **Taleb SCFT, EVT & `POT-JEPA` (`event_jepa_cube.tail_analytics`)**: Pure-NumPy Hill estimators, `taleb_kappa`, `equivalent_gaussian_n`, `max_to_sum_ratios`, Grimshaw GPD MLE (`fit_gpd_mle`), upper-tail dependence (`upper_tail_dependence_matrix`), angular simplex archetypes (`multivariate_angular_archetypes`), probe-learned `fit_evt_ensemble`, and decoupled Empirical-Bayes `ConditionalGPDHead` (`fit_conditional_gpd_head`).
- **Flight-First Telemetry Ingestion (`push_hyper_encodings_to_mycelia`)**: Streams unit-sphere directions/embeddings plus radial energy, fast-weight surprise, `tail_archetype:*`, and `evt_alert:p01`/`evt_alert:p05` tags to Mycelia/Milvus over Arrow Flight.

```python
import pyarrow as pa
import torch
from event_jepa_cube import HyperPlatonicEncoder, fit_conditional_gpd_head, tail_profile

# Zero-copy Arrow C++ encoding + Angular-Radial & fast-weight surprise telemetry
enc = HyperPlatonicEncoder(text_dim=384, latent_dim=32)
schema = enc.compile_schema(code_card_embs, log_freqs)
tok_arr = pa.array([["CODE_A", "CODE_B"], ["CODE_A", "CODE_C"]], type=pa.list_(pa.string()))
hr_arr = pa.array([[0.0, 4.0], [0.0, 12.0]], type=pa.list_(pa.float32()))
encoded = enc.encode_arrow(tok_arr, hr_arr, vocab={"CODE_A": 0, "CODE_B": 1, "CODE_C": 2}, schema=schema)

# Fit Empirical-Bayes Grimshaw-anchored ConditionalGPDHead & inspect Extremistan regime
profile = tail_profile(outcomes)  # hill_estimates, kappa_100, equivalent_gaussian_n30, regime
head = fit_conditional_gpd_head(features_train, outcomes_train, threshold_quantile=0.90)
tail_preds = head.predict(features_test)  # exceed_prob, sigma, xi, conditional_shadow_mean, q50/q90/q99
```

---

## Extensibility

### Custom Embedding Types

Register custom embedding processors via decorators:

```python
from event_jepa_cube import register_embedding_type


@register_embedding_type("sensor")
class SensorEmbedding:
    def __init__(self, dim: int, sampling_rate: float):
        self.dim = dim
        self.sampling_rate = sampling_rate

    def encode(self, raw_signal):
        # Your encoding logic
        return embedding_vector
```

### Custom Relationship Models

Register custom models for the EmbeddingCube:

```python
from event_jepa_cube import register_model


@register_model("graph_attention")
class GraphAttentionModel:
    def __init__(self, input_dim, heads=4):
        self.input_dim = input_dim
        self.heads = heads

    def forward(self, entity_embeddings):
        # Your relationship modeling logic
        return attention_scores


# Load into a cube
cube.load_registered_model("graph_attention", input_dim=768, heads=4)
```

---

## Architecture Overview

```
jcube/
├── event_jepa_cube/
│   ├── __init__.py          # Public API exports + __version__ ("0.8.0") + PEP 562 lazy torch imports
│   ├── ontology.py          # OntologyModel, TBoxContract, PropertyContract, load_tbox, bind_ontology (zero torch)
│   ├── native_graph.py      # Rust C ABI bindings (Arrow C Data signatures, TBox parser, tail/EVT, edge/walk kernels)
│   ├── tail_flow.py         # TailFlow: GPDMarginalPIT, RQS stack, Student-t base, .fit/.predict/.transform
│   ├── hyper_tail_flow.py   # HyperTailFlow: native zero-torch calibrated flow wrapper (reference PyTorch Perceiver in reference_hyper_tail_flow.py)
│   ├── db_connectors.py     # Arrow-first DB connectors (ADBC/DuckDB/FlightSQL/ConnectorX) + ODBC fallback
│   ├── databricks.py        # Ultracompatible Databricks connector (7-tier), Spark mapInArrow, UC, MLflow, Lakebase
│   ├── tail_analytics.py    # Taleb SCFT diagnostics, Grimshaw GPD MLE, StreamingEVTDetector, ConditionalGPDHead
│   ├── arrow_bridge.py      # Zero-copy DuckDB/Arrow IPC, C++ tokenization & CSR bridge
│   ├── arrow_ipc.py         # Native Rust + PyArrow shared-memory IPC tensors
│   ├── platonic.py          # Zero-torch Platonic PRH suite (O(D^2) Spectral JEPA, PlatonicStaticEncoder, Epps-Pulley SIGReg, Procrustes/GW)
│   ├── hyper_encoder.py     # HyperPlatonicEncoder (LLM-to-weight + Perceiver LoRA + fast-weight memory)
│   ├── sequence.py          # EventSequence & Entity dataclasses
│   ├── event_jepa.py        # Hierarchical temporal processing and losses
│   ├── embedding_cube.py    # Multi-semantic entity relationships
│   ├── registry.py          # Decorator-based plugin registries
│   ├── streaming.py         # Incremental O(1) processing and snapshots
│   ├── training.py          # V-JEPA cooldown schedule
│   ├── numpy_ops.py         # NumPy acceleration with stdlib fallbacks
│   ├── regularizers.py      # Eight regularizers + effective-rank diagnostics
│   ├── predictors.py        # MLP and Transformer predictors
│   ├── bijepa.py            # Bidirectional cycle-consistent training
│   ├── materializer.py      # DuckDB → temporal event sequences
│   ├── digital_twin.py      # Warehouse profiling and metadata graphs
│   ├── jcube_bridge.py      # Flight-first vector & HyperEncodingResult ingestion to Mycelia/Milvus
│   └── mycelia_store.py     # Vector storage, search, and Flight ingestion
├── rust/src/                # Pure-Rust Arrow C Data & IPC cdylib/rlib (c_data, composition, decision, edges, graph, latent_distill, learning, ontology, platonic, tail_analytics, tail_flow)
├── lean/TailFlow/           # First-principles Lean 4 (v4.36.0) formal proofs (0 sorry, standard axioms)
├── scripts/build_wheels.py  # Multi-target native wheel builder (macOS arm64/x86_64, Linux x86_64/arm64, Windows)
├── docs/                    # Developer Docs Hub, Ontology/Rust, DB & Databricks guides, benchmarks, research logs
├── paper/                   # Flagship PDF/A-2b preprint (Zenodo 10.5281/zenodo.24993685) & arXiv source
├── llms.txt & llms-full.txt # AI/LLM documentation index (llmstxt.org)
└── .well-known/             # Machine-readable agent-card.json & llms.txt discovery manifests
```

### Design Principles

- **Arrow-first, minimal core dependencies** — Core requires only PyArrow and DuckDB; NumPy, PyTorch, ADBC, `pyodbc`, and Databricks SDK/MLflow remain cleanly optional with graceful `ImportError` fallbacks.
- **Zero-boilerplate DX** — `jc.connect(uri)` + `jc.TailFlow().fit(db.table(...))` / `.predict()` / `.transform()` / `.inverse_transform()` / `.predict_arrow()` work identically across local files, cloud warehouses, Databricks, and raw NumPy arrays.
- **Formally verified mathematics** — Core invertibility, Jacobian, regular-variation tail preservation, and continuous-time causality theorems are machine-checked from first principles in Lean 4 (`0 sorry`).
- **Plugin registries** — `@register_embedding_type` and `@register_model` decorators allow extending the framework without modifying source code.

### Theoretical Performance Characteristics

> The figures below are architectural targets based on JEPA's structural advantages
> over token-based Transformers. They are not measured benchmarks of this library.

| Metric | Token-Based Transformers | Event-JEPA-Cube | Why |
|--------|--------------------------|-----------------|-----|
| Max Sequence Length | ~2K-4K tokens | 5K-10K+ events | Hierarchical windowing avoids full-sequence attention |
| Memory | O(n^2) | O(m log m) | Window-based aggregation, not pairwise attention |
| Modality Support | Single / forced fusion | Native multi-modal | Embedding Cube stores per-modality embeddings natively |
| Regularization | Stop-gradients, EMA, schedulers | Single SIGReg objective | Mathematically grounded (LeJEPA Theorem 4) |

---

## Industry Applications

| Domain | Use Cases | Key Components |
|--------|-----------|----------------|
| **E-Commerce** | User journey modeling, product recommendations, dynamic pricing | EventJEPA for session sequences, EmbeddingCube for product entities |
| **Healthcare** | Patient journey analysis, treatment optimization, readmission prediction | Multi-level temporal aggregation over irregular clinical events |
| **Manufacturing / IoT** | Predictive maintenance, anomaly detection, supply chain events | Sensor event sequences with adaptive temporal resolution |
| **Security** | Intrusion detection, access pattern analysis, fraud detection | RDMReg for sparse anomaly representations, pattern detection |

---

## Development

```bash
# Install complete test and development dependencies
pip install -e ".[test]"

# Run tests
pytest tests/ -v

# Lint and format
ruff check .
ruff format .

# Type check
mypy event_jepa_cube/ --ignore-missing-imports

# Verify Lean 4 formal proofs (requires elan / Lean v4.36.0)
cd lean && lake build
```

CI runs `lint` (`ruff check`, `ruff format --check`, `mypy`, and `.agents/scripts/validate_customizations.py --strict`), Rust native tests + Python 3.11 & 3.12 torchless suites (`.[test]`, with coverage reporting on 3.11), `legacy-model-reference` (installing optional PyTorch dependencies explicitly outside torchless `.[all]`), and path-filtered Lean 4 formal proof builds + axiom audits (`.github/workflows/lean.yml`).

For a reproducible containerized test environment:

```bash
docker build -t event-jepa-cube .
docker run --rm event-jepa-cube
```

Run the five synthetic research-gap experiments (leakage-free probes, shared graph memory, regularizer A/B, temporal-difference A/B, and correlated multimodal masking):

```bash
python -m examples.representation_gap_experiments
```

Run the Arrow-first, HyperPlatonic-JEPA, and multidimensional SCFT hospital fat-tail benchmarks against a DuckDB warehouse:

```bash
python -m examples.arrow_zero_copy_benchmark --db data/aggregated_fixed_union.db
python -m examples.hyper_platonic_hospital --db data/aggregated_fixed_union.db
python -m examples.hospital_fat_tail_audit --db data/aggregated_fixed_union.db
```

See [docs/README.md](docs/README.md) for all guides, [CONTRIBUTING.md](CONTRIBUTING.md) for contributor guidelines, and [CHANGELOG.md](CHANGELOG.md) for the full release history (`v0.8.0`).

---

## References

The regularizer implementations are based on the following papers:

- **LeJEPA** — Provable and Scalable Self-Supervised Learning Without the Heuristics. Introduces SIGReg and proves the isotropic Gaussian is the optimal JEPA embedding distribution. [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)

- **Weak-SIGReg** — Covariance Regularization for Stable Deep Learning. Adapts SIGReg as a general optimization stabilizer for supervised training. [arXiv:2603.05924](https://arxiv.org/abs/2603.05924)

- **Rectified LpJEPA** — Joint-Embedding Predictive Architectures with Sparse and Maximum-Entropy Representations. Generalizes Gaussian JEPAs via RDMReg for controllable sparsity. [arXiv:2602.01456](https://arxiv.org/abs/2602.01456)

- **BiJEPA** — Bi-directional Joint Embedding Predictive Architecture for Symmetric Representation Learning. Adds cycle-consistent bidirectional prediction with representation-norm regularization. [arXiv:2603.00049](https://arxiv.org/abs/2603.00049)

- **λ-JEPA** — Spectral Anti-Collapse Regularization for Self-Supervised Learning. Protects the backbone representation used for downstream transfer. [arXiv:2609.35288](https://arxiv.org/abs/2609.35288)

- **Sub-JEPA** — Subspace Gaussian Regularization for Stable End-to-End World Models. Relaxes full-space isotropy using multiple lower-dimensional Gaussian views. [arXiv:2605.09241](https://arxiv.org/abs/2605.09241)

- **MotionJEPA** — Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space. Motivates temporal-difference prediction objectives. [arXiv:2609.23881](https://arxiv.org/abs/2609.23881)

- **MM-LeJEPA** — Correlated Gaussian Regularization for Multimodal Joint-Embedding Predictive Architectures. Motivates correlated covariance targets across modalities. [arXiv:2610.24681](https://arxiv.org/abs/2610.24681)

- **Text-to-LoRA & Doc-to-LoRA** — Hypernetwork parameter & adapter generation conditioned on text/document representations (`SchemaToWeightHypernet`, `PerceiverLoRAHypernet`). [arXiv:2506.06105](https://arxiv.org/abs/2506.06105) · [arXiv:2602.15902](https://arxiv.org/abs/2602.15902)

- **LaCT / Test-Time Training** — Fast-weight associative state updates over irregular streams (`FastWeightTemporalMemory`). [arXiv:2505.23884](https://arxiv.org/abs/2505.23884)

- **Statistical Consequences of Fat Tails** — Nassim Nicholas Taleb (STEM Academic Press, 2020). Motivates `taleb_kappa`, `equivalent_gaussian_n`, `max_to_sum_ratios`, Pareto shadow tail means, and subexponential vs. Extremistan regime classification in `tail_analytics.py`.

## Citation

If you use **TailFlow**, **HyperTailFlow**, **Event-JEPA-Cube**, or the **Lean 4 formal proofs**, please cite:

```bibtex
@misc{agourakis2026tailflow,
  author       = {Agourakis, Dionisio Chiuratto},
  title        = {TailFlow: A Single-Pass Heavy-Tailed Normalizing Flow for Unified Multidimensional Density Estimation, Classification, Forecasting, and Anomaly Detection},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24993685},
  url          = {https://doi.org/10.5281/zenodo.24993685}
}

@misc{agourakis2026potjepa,
  author       = {Agourakis, Dionisio Chiuratto},
  title        = {HyperPlatonic POT-JEPA: Arrow-First Multidimensional Fat-Tail Diagnostics, Empirical-Bayes Conditional GPD Heads, and Causal Rolling Extreme Value Theory on Multi-Hospital Event Streams},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24989226},
  url          = {https://doi.org/10.5281/zenodo.24989226}
}

@software{event_jepa_cube2026,
  author       = {Agourakis, Dionisio Chiuratto},
  title        = {JCube (event-jepa-cube): TailFlow, HyperTailFlow, Event-JEPA-Cube, and Lean 4 Formal Proofs},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/josaum/jcube}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.
