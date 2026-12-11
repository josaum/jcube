# Changelog

## [Unreleased]

## [0.5.1] - 2026-12-11

### Added
- **Pure-Rust Arrow IPC Edge Discovery & Inheritance Kernels (`rust/src/edges.rs`, `event_jepa_cube/native_graph.py`)**:
  - `score_edge_native`: scores candidate many-to-one edges (containment, target uniqueness, self-loops, cycle depth, partition purity) with optional placeholder filtering.
  - `level_split_native`: Rayon-parallel complementary fill-rate analysis separating child-owned vs. parent-inherited attributes.
  - `detect_placeholders_native`: recurring cross-group sentinel/placeholder and lexical-variant detector.
  - `inherited_walk_native`: multi-hop inherited attribute read with strict fan-out guard (`ValueError` on duplicate non-blank parent keys).
- Added unit tests in `tests/test_edges_native.py`.

### Fixed
- Migrated macOS wheel builds in `.github/workflows/wheels.yml` from retired `macos-14` to `macos-15` so all 5 platform wheel targets (`macos-arm64`, `macos-x86_64`, `linux-x86_64`, `linux-arm64`, `win-amd64`) build cleanly.
- Unpinned hardcoded `0.4.0` version check in `tests/test_db_connectors.py` and applied `ruff format` / `mypy` fixes across new native bindings.

## [0.5.0] - 2026-12-11

### Added
- **Pure-Rust TBox + ABox Ontology Engine (`rust/src/ontology.rs`, `event_jepa_cube/ontology.py`)**: Zero-dependency Rust parser (`parse_tbox_native`) for Turtle (`.ttl`), JSON-LD (`.jsonld`), and N-Quads/N-Triples (`.nq`/`.nt`), plus `TBoxContract`, `PropertyContract`, `OntologyModel`, `load_tbox`, and `bind_ontology` verifying non-additive basis guards, freshness skews, canonical vocabularies, empty≠zero period coverage, sentinel bucket conservation, and zero-shot Rust tail anomalies directly over any `jc.connect` / `jc.connect_databricks` / DuckDB / Arrow ABox.
- **Zero-Copy Arrow C Data Interface & Batch Rayon Signatures (`rust/src/c_data.rs`, `native_graph.py`)**: `column_signature` (`FFI_ArrowArray` pointer handoff, zero IPC serialization) and Rayon-parallel `table_column_signatures` (`33.82 ms` on 100×10k).
- Added unit tests in `tests/test_ontology_model.py`.

## [0.4.4] - 2026-12-11

### Fixed
- Full Arrow Date, Timestamp, Binary, and Decimal type parity in `column_signature` and `table_column_signatures`.

## [0.4.3] - 2026-12-11

### Fixed
- Enforced strict monotonic tail exceedance count guard in `tail_profile()` and `tail_profile_native()` so small samples never drop thresholds below the requested `gpd_quantile`.

## [0.4.2] - 2026-12-11

### Added
- **Pure-Rust Tail Analytics & Zero-Shot Correlated TailFlow (`rust/src/tail_analytics.rs`, `rust/src/tail_flow.rs`)**: `tail_profile_native`, `evt_calibrate_native`, and `tailflow_score_table` (**2.61M rows/sec**, zero `torch`).
- **100% Lazy PEP 562 PyTorch Exports (`event_jepa_cube/__init__.py`)**: Importing `event_jepa_cube` never eagerly loads `torch`.
- Guarded small-sample and negative-$\xi$ regimes in `tail_analytics.py` and added the Atlas Amazon 1P/3P evaluation harness (`scripts/eval_atlas_amazon_benchmark.py`).

## [0.4.1] - 2026-12-11

### Added
- **Multi-Target Native Wheels (`scripts/build_wheels.py`, `.github/workflows/wheels.yml`)**: Precompiled `py3-none-<platform>` wheels bundling `libjcube_arrow_ipc` across macOS (`arm64`, `x86_64`), Linux (`x86_64`, `aarch64`), Windows (`amd64`), plus `py3-none-any` and sdist, documented in `docs/MULTI_TARGET_WHEELS_AND_ATLAS_INTEGRATION.md`.

## [0.4.0] - 2026-12-09

### Added
- **TailFlow (`event_jepa_cube/tail_flow.py`)**: Single-pass heavy-tailed normalizing flow combining `GPDMarginalPIT` (piecewise-linear KDE bulk + Grimshaw GPD tails mapped to Student-$t_{\nu_0}$), linear-tail Rational-Quadratic Spline coupling layers (`_ActNorm`, `_LULinear`, `_RQSCouplingLayer`), class-conditional `_StudentTMixtureBase` with post-hoc temperature calibration, causal residual-bijection forecasting, and rolling SPOT EVT anomaly detection.
- **HyperTailFlow (`event_jepa_cube/hyper_tail_flow.py`)**: Schema-agnostic Perceiver LoRA + orthogonal Householder reflection hypernetwork (`ColumnCardExtractor`, `PerceiverFlowHypernet`, `CompiledTableFlow`, `IrregularFastWeightContext`) synthesizing normalized heavy-tailed flows zero-shot across unseen tabular schemas of arbitrary dimensionality $D$.
- **First-Principles Formal Verification in Lean 4 (`lean/TailFlow/`)**: Complete machine-checked proofs in Lean `v4.36.0` + Mathlib `v4.36.0` (`0 sorry`, `0 admit`, standard axioms `[propext, Classical.choice, Quot.sound]` only; `causal_fold_zero_lookahead` uses zero axioms) covering Proposition 1 (`GPDMarginalPIT` global bijection) and Theorems 1–3 (exact invertibility/Jacobian/calibration invariance, exact regular-variation exponents vs. Gaussian tail collapse / $D_{\mathrm{KL}} = +\infty$ / $\chi^2$ explosion, and continuous-time BIBO stability + causality).
- **Arrow-Native Database Connectors with Automatic ODBC Fallback (`event_jepa_cube/db_connectors.py`)**: Universal `connect()`, `DatabaseConnector`, lazy composable `TableRef` (with `__arrow_c_stream__`), zero-leakage `TabularArrowAdapter`, `available_db_drivers()`, and Arrow write-back (`db.write(..., mode="replace" | "append")`) — always preferring Arrow-native transports (`ADBC` → `DuckDB-Arrow` → `Flight SQL` → `ConnectorX` → `arrow-odbc`) before falling back seamlessly to plain `pyodbc` / `sqlite3` / custom DB-API 2.0.
- **Scikit-Learn Style `.fit()` / `.predict()` / `.transform()` DX**: Zero-config `TailFlow()` / `HyperTailFlow()` with automatic `in_dim` and `num_classes` inference, `TailFlow.from_db(...)`, and unified `.fit()`, `.predict()`, `.predict_proba()`, `.transform()`, `.inverse_transform()`, `.fit_transform()`, `.score()`, and `.predict_arrow()` across database `TableRef`s, Arrow tables, DataFrames, NumPy, and PyTorch.
- **Ultracompatible Databricks Integration (`event_jepa_cube/databricks.py`)**: `connect_databricks()` & `jc.connect("databricks://...")` with 7-tier Arrow-first → Simba ODBC fallback (`databricks-spark-arrow` → `databricks-sql-arrow` → `databricks-sdk-arrow` → zero-dep `databricks-rest-arrow` → `arrow-odbc` → `pyodbc`), literal Unity Catalog 3-level backtick quoting (`quote_uc_identifier`), Delta write-back, Unity Catalog Volumes model persistence (`save_model`/`load_model`), distributed Spark `mapInArrow` scoring (`score_spark_dataframe`), MLflow Unity Catalog `pyfunc` registration (`TailFlowMLflowModel`, `log_tailflow_to_mlflow`), and Lakebase Postgres (`connect_lakebase`).
- **Developer Docs Hub & AI Discovery**: Added `docs/README.md`, `docs/database-connectors.md`, `docs/databricks.md`, `docs/tailflow-guide.md`, `docs/formal-verification.md`, `llms.txt`, `llms-full.txt`, `.well-known/llms.txt`, `.well-known/agent-card.json`, and 1280×640 social preview card (`docs/assets/social-preview.png`).
- **Preprints & Reproducibility Artifacts**: Added flagship `PDF/A-2b:2010` manuscript (`10.5281/zenodo.24993685`) and standalone-verified arXiv LaTeX source bundle under `paper/`.
- Exported `__version__` from `event_jepa_cube` and added optional packaging extras `db-arrow`, `db-odbc`, `db`, `databricks`, and `databricks-mlflow` in `pyproject.toml`.

### Fixed
- Dense context supervision now scales linearly with `lambda_coeff`; previously,
  lambda cancelled during weight normalization and every non-zero value had the
  same effect.
- Restored Python 3.10 compatibility for Flight IPC enums while preserving
  `StrEnum` string behavior.
- CI now installs the dependencies imported by the tests and runs lint,
  formatting, mypy, and tests successfully on Python 3.10–3.12.
- GEPA local search now preserves the best candidate ever evaluated and rejects
  invalid search parameters.
- Multilevel loss handles empty levels and mismatched weights safely; streaming
  validates dimensions and timestamp order without partial state mutation.
- Fixed variable shadowing in `twin_api._load_embeddings`, pushed single-entity
  filtering (`entity_ids=[entity_id]`) down to SQL in `/twin/entity/{entity_type}/{entity_id}`,
  enabled `:path` matching for V4 slash-delimited `node_id` routes in `/twin/similar`,
  and guarded `np.argpartition` / `.reshape(-1)` against 0-D and `k >= N` edge cases.
- Parameterized `TriggerEngine` sequence history and alert queries via
  `DuckDBConnector.load_sequences(..., params=...)` and escaped SQL string filters
  in `Materializer.materialize()`.
- Enabled strict `mypy` type checking across `numpy_ops`, `predictors`, and
  `regularizers` (removing `ignore_errors = true` overrides) and enabled
  `test_scale_pipeline_v6.py` in Modal-free environments via `_install_modal_stub()`.

### Added
- `SACReg` for backbone spectral anti-collapse regularization and `SubSIGReg`
  for Gaussian regularization over frozen orthogonal subspaces.
- `effective_rank` diagnostics and opt-in train/validation rank histories in
  `BiJEPATrainer`.
- Reproducible Docker test environment and expanded 2026 research gap analysis.
- Leakage-aware `temporal_probe_split`, attachable `SharedGraphStore`,
  `TemporalDifferenceReg`, `CorrelatedSIGReg`, and relation-aware masking.
- Runnable five-track synthetic experiment: `python -m examples.representation_gap_experiments`.
- `arrow_bridge.py` for zero-copy DuckDB 2.0 Arrow streams, C++ string list tokenization (`encode_string_list_arrow`), CSR slicing (`list_array_to_csr_torch`), and uncompressed mmap IPC batches (`ArrowBatchLoader`, writable `ArrowIpcSharedTensor.to_numpy()`/`to_torch()`).
- `hyper_encoder.py` (`HyperPlatonicEncoder`, `SchemaToWeightHypernet`, `PerceiverLoRAHypernet`, `FastWeightTemporalMemory`, and `HyperEncodingResult` via `encode_arrow`) generating per-code weights with orthogonal residual semantic/key projections and schema-normalized rank-8 LoRA adapters from frozen LLM code-card embeddings, plus Angular-Radial & fast-weight surprise telemetry, vocab-level CE / `infonce` / hyperspherical `WeakSIGReg` loss modes.
- `tail_analytics.py` for Taleb SCFT diagnostics (`tail_profile`, `taleb_kappa`, `equivalent_gaussian_n`, `max_to_sum_ratios`, `hill_estimator`, pure-NumPy Grimshaw `fit_gpd_mle`, `dual_log_transform`), multivariate extremes (`upper_tail_dependence_matrix`, `multivariate_angular_archetypes`), outcome-aware `fit_evt_ensemble`, and decoupled linear James-Stein Empirical-Bayes `ConditionalGPDHead` (`exceed_net` + quantile `tail_net` + internal-CV `gpd_net`).
- `push_hyper_encodings_to_mycelia` in `jcube_bridge.py` to stream `HyperEncodingResult` vectors, radial energy, surprise, archetype labels, and EVT alert relations to Mycelia over Arrow Flight, wired directly into Arrow-first `examples/hyper_platonic_hospital.py` (`--export-arrow-ipc`, `--push-mycelia`, and `evt_scft_telemetry`).
- Real warehouse benchmarks and reports (`docs/arrow-first-pipeline.md`, `docs/hyper-platonic-encoder.md`, `docs/fat-tail-multidimensional-audit.md`, `docs/platonic-hospital-jepa.md`, and JSON outputs under `docs/benchmarks/`).

### Changed
- Added a complete `.[test]` extra and aligned `.[all]`, CI, and contributor
  setup instructions around it.
- Made PyArrow and DuckDB required runtime dependencies; Torch remains optional.
- Raised the minimum Python version to 3.11 because DuckDB 2.0 requires it.
- Updated project guides, current metrics, probe descriptions, and historical
  document context.

## [0.3.0] - 2026-07-26

### Added
- `event_jepa_cube/train_local.py` — Modal-free entrypoint running the same
  `V6Trainer` on local GPU hardware (K8s/Kueue, Slurm, bare box). Installs a
  stub for `import modal` when the SDK is absent, so the training image needs
  no cloud vendor SDK.
- Preflight guards that refuse to start rather than failing mid-epoch: no CUDA
  device, insufficient free disk at `--artifact-dir`, estimated VRAM above
  device capacity; plus automatic bf16 -> fp16 downgrade on pre-Ampere GPUs
  (Turing has no bfloat16).
- `--check-image`: CUDA + pyg_lib verification, non-zero exit, usable as a
  gating Job before committing GPU hours.
- `deploy/k8s-gpu-job.yaml` — Kueue-queued training + image-check Jobs.
- `docs/CLUSTER_TRAINING.md` — local-cluster runbook and sizing math.


## [0.2.1] - 2026-07-25

### Fixed (V6 training pipeline — see docs/V63_PREFLIGHT.md)
- DDP now actually syncs encoder gradients (DDP wrapper; predictor/TGN
  grads all-reduced manually) — previously 4-GPU runs trained divergent
  encoders and kept only rank 0's
- TGN msg_fn/GRU now train (batch integration inside the gradient path);
  previously they ran only under no_grad and stayed at random init
- Node embedding gradients are sparse (removes an 18GB dense grad per step)
- Checkpoint latest is a JSON pointer; dropped duplicate per-epoch writes
  (~90GB/epoch → ~45GB/epoch of volume churn)
- Deterministic numeric-column priority in materialization (was set
  iteration — hash-randomized across processes)
- Rank-0-only ontology encoding/caching with DDP barriers
- Materialize step respects --parquet-path/--ontology-path
- Removed the no-op CSR "cache"; honest causality/curriculum comments

### Added
- `lookahead_mode` config: "cross_entity" (legacy V6.2 objective) vs
  "same_entity" (time-cutoff, entity-grounded, causal) for the V6.3 A/B
- `--action smoke`: cheap image pre-flight (pyg_lib presence, sampler run)
  before paying for H100 hours
- `docs/V63_PREFLIGHT.md`: audit findings, fixes, and the gated launch order
- Tests for the pure pipeline logic (numeric priority, config round-trip,
  checkpoint key cleaning, curriculum bounds)

## [0.2.0] - 2026-07-24

### Added
- `NormReg` regularizer — representation-norm regularization from BiJEPA
  (arXiv:2603.00049); closes the norm-explosion and collapse-to-zero escapes
  of symmetric prediction, composable with SIGReg/WeakSIGReg/RDMReg
- `BiJEPATrainer` — bidirectional cycle-consistent JEPA training
  (forward + mirrored backward predictor, cycle-consistency losses,
  NormReg, optional SIGReg-family regularization)
- `make_sliding_windows` helper in `predictors` (extracted from
  `PredictorTrainer.prepare_dataset`, shared with `BiJEPATrainer`)
- `docs/SOTA_2026.md` — July 2026 JEPA SOTA gap analysis and V6.3
  experiment plan

## [0.1.0] - 2026-03-14

### Added
- Core `EventJEPA` processor with hierarchical temporal aggregation
- `EmbeddingCube` for multi-semantic entity relationship discovery
- `EventSequence` and `Entity` dataclasses
- Decorator-based extension registries (`@register_embedding_type`, `@register_model`)
- JEPA regularizers: `SIGReg`, `WeakSIGReg`, `RDMReg`
- Runnable example in `examples/basic_usage.py`
- Project packaging via `pyproject.toml`
- CI/CD via GitHub Actions
- Comprehensive test suite
