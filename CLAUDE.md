# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

> **Antigravity & Engineering OS:** See [`AGENTS.md`](AGENTS.md) for canonical project identity, hard invariants (`INV-001`..`INV-015`), and verified commands; see `.agents/rules/` and `.agents/skills/` for modular engineering rules/runbooks, and [`docs/engineering/`](docs/engineering/CHARTER.md) for living governance docs.

## Build & Test
- Install test dependencies (zero-torch CI parity): `pip install -e ".[test]"`
- Install native NumPy + SciPy extras (zero-torch): `pip install -e ".[native]"`
- Install optional DB / Databricks connectors: `pip install -e ".[db]"` or `pip install -e ".[databricks-mlflow]"`
- Install for native CPU training (zero-torch; `train = ["event-jepa-cube[native]"]`): `pip install -e ".[train]"`
- Install all zero-torch extras (`numpy`, `native`, `mycelia-arrow`, `db`, `databricks-mlflow`, `twin`, `train`, `test`): `pip install -e ".[all]"`
- Install legacy PyTorch reference / GPU neural training stack (explicit outside extras, matches CI `legacy-model-reference`):
  `pip install -e ".[all]" torch transformers peft accelerate torch-geometric --extra-index-url https://download.pytorch.org/whl/cpu`
- Rust native build, lint & unit tests (always `stable` Rust per `INV-010` / `ADR-0002`):
  - `cargo fmt --manifest-path rust/Cargo.toml -- --check`
  - `cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings`
  - `cargo test --manifest-path rust/Cargo.toml --locked`
  - `cargo build --release --manifest-path rust/Cargo.toml --locked`
  - Standalone zero-Python graph trainer CLI: `cargo run --release --locked --manifest-path rust/Cargo.toml --bin jcube-fit -- EDGES.arrow EMBEDDINGS.arrow 32 3 42`
- Test (enforcing native Rust library & `jcube-fit`, matching CI): `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short`
- Test (without native requirement): `pytest tests/ -v`
- Single test: `pytest tests/test_db_connectors.py tests/test_databricks.py -v`
- Lint: `ruff check .`
- Format check / apply: `ruff format --check .` / `ruff format .`
- Type check (torchless CI parity): `mypy event_jepa_cube/ --ignore-missing-imports`
- Formal proofs (Lean 4 v4.36.0): `cd lean && lake build`
- Customization & governance validator: `python3 .agents/scripts/validate_customizations.py --strict`
- Build multi-target native wheels: `python3 scripts/build_wheels.py` (or `--targets host`)
- CI: `lint` (torchless `.[test]` + `.agents/scripts/validate_customizations.py --strict`) + Python 3.11/3.12 (`test`: `.[test]` + Rust native `JCUBE_REQUIRE_NATIVE=1` + coverage on 3.11) + `legacy-model-reference` (`.[all]` + explicit CPU PyTorch stack + Rust native), plus `.github/workflows/lean.yml` (path-filtered Lean 4 build + `scripts/audit_lean_proofs.py`) and `.github/workflows/wheels.yml` (`macos-15`, `ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`)
- Run digital twin API: `digital-twin --db /path/to/db.duckdb --port 8000`
- GPU training (Modal): `modal run event_jepa_cube/scale_pipeline_v6.py --action full`
- Pre-flight before ANY paid training run: `--action smoke`, then the gated order in `docs/V63_PREFLIGHT.md`

## Architecture

The package has a layered dependency structure — PyArrow (`>=23.0.1`) and DuckDB (`>=2.0`) are required, while heavier deps are imported lazily and guarded by try/except or PEP 562 `__getattr__` in `__init__.py`.

### Core Layer (PyArrow and DuckDB required; zero-torch runtime, PyTorch is 100% lazy via PEP 562 `__getattr__`)
- `ontology.py` — Pure-Rust TBox + ABox ontology engine (`OntologyModel`, `TBoxContract`, `PropertyContract`, `load_tbox`, `bind_ontology`) for deterministic governance invariants + column binding
- `native_graph.py` — Rust C ABI bindings (`rust/src/{lib,c_data,composition,decision,edges,graph,ontology,tail_analytics,tail_flow}.rs`): Arrow C Data Interface `column_signature`, Rayon `table_column_signatures`, `tail_profile_native`, `evt_calibrate_native`, `rolling_evt_calibrate_native`, `tailflow_score_table`, `parse_tbox_native`, and Arrow IPC `score_edge_native`, `level_split_native`, `detect_placeholders_native`, `inherited_walk_native` (plus `rlib` `RelationEncoder` & `decision::DecisionAudit`)
- `native_learning.py` — Pure-Rust Arrow IPC graph learning & calibrated flow wrappers (`rust/src/learning.rs`, paired with standalone CLI `rust/src/bin/jcube-fit.rs`: `train_graph`, `GraphFit`, `CalibratedTailFlow`, `predict_sequence`, `project_embeddings`, `representation_health` over `jcube_learning_ipc`)
- `hyper_tail_flow.py` — Native zero-torch `HyperTailFlow` & `HyperTailFlowConfig` CPU wrapper around `CalibratedTailFlow` (eagerly exported from `__init__.py`)
- `identity.py` — Stable external node identity (`IDENTITY_VERSION = "external-sha256-v1"`, `stable_node_key`, `entity_scope`)
- `embedding_artifact.py` — Identity-preserving Arrow IPC embedding artifact writer/reader (`.arrow`/`.ipc`/`.feather`, exclusive `"xb"` non-overwrite, training receipts)
- `legacy_checkpoint.py` — Safe historical `.pt`/`.pth` metadata/matrix reader via `pickletools.genops` opcode disassembly (never unpickles)
- `arrow_ipc.py` — Low-level Rust `libjcube_arrow_ipc` ctypes C ABI & zero-copy shared-memory Arrow IPC bridge
- `numpy_ops.py` — Optional NumPy acceleration & `MmapEmbeddingStore` (`HAS_NUMPY`)
- `evaluation.py` & `masking.py` — `SharedGraphStore`, causal zero-lookahead `temporal_probe_split`, `truncate_sequence_at_time`, and `relation_aware_mask`
- `sequence.py` — `EventSequence` and `Entity` dataclasses
- `event_jepa.py` — Hierarchical temporal processor (multi-level windowing, time-decay weighting, pattern detection, trend prediction)
- `embedding_cube.py` — Multi-modal entity manager (cosine similarity across shared modalities)
- `registry.py` — Plugin system (`@register_embedding_type`, `@register_model`)
- `training.py` — `CooldownSchedule` (V-JEPA 2.1 two-phase LR schedule)
- `streaming.py` — `StreamingJEPA` for O(1) per-event incremental processing with numpy acceleration
- `mycelia_store.py` — Mycelia vector DB client (Flight-first for bulk vector ingestion, HTTP for search/admin APIs, preserves scope + metadata + relations + text snippets)
- `flight_transfer.py` & `flight_compression.py` — `FlightTransfer` client and generated Flight IPC compression policy (do not hand-edit generated policy)
- `arrow_bridge.py` — Zero-copy DuckDB/Arrow IPC buffers, C++ `index_in` tokenization, CSR sequence slicing, and uncompressed mmap `ArrowBatchLoader`
- `db_connectors.py` — Arrow-native-first universal database connectors (`connect()`, `DatabaseConnector`, lazy `TableRef`, zero-leakage `TabularArrowAdapter`, `available_db_drivers()`) with automatic `arrow-odbc` → plain `pyodbc`/DB-API fallback
- `databricks.py` — Ultracompatible Databricks connector (`connect_databricks()`, `jc.connect("databricks://...")`, 7-tier Arrow-first → Simba ODBC chain including zero-dep REST Arrow IPC, literal UC backtick quoting, Delta write-back, UC Volumes, Spark `mapInArrow` scoring, MLflow UC `pyfunc`, Lakebase Postgres)
- `tail_analytics.py` — Taleb SCFT fat-tail diagnostics, Grimshaw GPD MLE, `StreamingEVTDetector` (SPOT), multivariate angular archetypes, EVT calibration/`fit_evt_ensemble`, and Empirical-Bayes `ConditionalGPDHead`
- `code_ingestion.py` — LEIO Code / code-symbol ingestion adapters (query-cache → rich Mycelia payloads)
- `bandit.py` — Contextual bandit client for adaptive decisions (LinUCB via Mycelia API)
- `gepa.py` — GEPA evolutionary embedding search (remote via Mycelia or local in-memory)

### DuckDB Layer (uses required `duckdb` + `pyarrow`)
- `duckdb_connector.py` — Multi-source data warehouse connector (Postgres, MySQL, SQLite, Arrow Flight → DuckDB UNION ALL)
- `materializer.py` — Turns flat DB tables into `EventSequence` temporal lifecycles (entity-ID + timestamp → embeddings)
- `generic_materialize.py` — Schema-agnostic DuckDB 2+ materialization (`MaterializeResult`, `materialize_generic`, `require_duckdb_2`)
- `formal_context_materialize.py` — LEIO formal-context export materializer
- `digital_twin.py` — DB introspection/profiling → rich metadata graph (`DigitalTwin`, `TwinSnapshot`)
- `triggers.py` — `TriggerEngine` watches tables for new records, runs JEPA incrementally, fires alert rules
- `cascade.py` — `ForecastCascade` chains trigger levels (patient → department → financial predictions)
- `orchestrator.py` — `Pipeline` wires all components: DuckDB → Cascade → Mycelia → StreamingJEPA → GEPA, and defaults Mycelia vector sync to `vector_ingest_transport="flight"`

### PyTorch Layer (optional legacy/reference stack: requires explicit `torch`, plus `scipy` for flows)
- `tail_flow.py` — `TailFlow` (`GPDMarginalPIT` + linear-tail RQS coupling stack + Student-$t$ mixture base + causal DLinear residual bijection + zero-config sklearn-style `.fit()` / `.predict()` / `.transform()` / `.inverse_transform()` / `.predict_arrow()` / `from_db()`)
- `reference_hyper_tail_flow.py` — Legacy/reference PyTorch `CompiledTableFlow`, `ColumnCardExtractor`, `HyperTailFlowOutput`, `IrregularFastWeightContext`, `PerceiverFlowHypernet` (Perceiver LoRA + variable-$D$ orthogonal Householder hypernetwork; lazily guarded in `__init__.py`)
- `regularizers.py` — Eight regularizers plus effective-rank diagnostics (SIGReg/WeakSIGReg/RDMReg/NormReg/SACReg/SubSIGReg/TemporalDifferenceReg/CorrelatedSIGReg)
- `predictors.py` — `MLPPredictor`, `TransformerPredictor` (replace trend extrapolation with trained models)
- `bijepa.py` — `BiJEPATrainer` bidirectional cycle-consistent JEPA training (BiJEPA, arXiv:2603.00049; see `docs/SOTA_2026.md`)
- `hyper_encoder.py` — `HyperPlatonicEncoder` (LLM-to-weight schema compiler + Perceiver LoRA + surprise-gated fast-weight memory + `encode_arrow` Angular-Radial/surprise telemetry)

### Formal Verification Layer (`lean/`, Lean 4 v4.36.0 + Mathlib)
- `lean/TailFlow.lean` & `lean/TailFlow/{Calculus,MarginalPIT,Bijections,RegularVariation,TemporalMemory,LatentDistillation,Platonic,MeasureAlgebra,JsonLd,Alignment,RollingEVT,GraphDiscovery,EndToEnd,Theorems}.lean` — First-principles machine-checked proofs (`0 sorry`, `0 admit`, standard axioms only) covering Proposition 1, Theorems 1–3, Sedenion Latent Distillation, Platonic PRH, Typed Measure Algebra, W3C JSON-LD 1.1, Ontology Alignment (`DecisionAudit`/`RelationEncoder`), Burst-SPOT Rolling EVT, Causal Graph Discovery, and End-to-End Pipeline Composition; audit via `cd lean && lake build && cd .. && python3 scripts/audit_lean_proofs.py` (`125` live `#print axioms` theorems, including `39` zero-axiom constructive theorems).

### Training Layer (requires explicit `torch` + `transformers` + `duckdb` + `pyarrow`)
- `lora_encoder.py` — Qwen backbone with LoRA; Phase A: extract/cache hidden states, Phase B: train projection
- `jepa_trainer.py` — JEPA training with curriculum learning (context encoder → EMA target → predictor)
- `graph_loader.py` — Graph-relational context loader (resolves entity relations across bridge tables)
- `scale_pipeline_v6.py` — V6 Dense Temporal JEPA (simplified: dense lookahead + Weak-SIGReg only, latent_dim=128)
- `scale_pipeline_v7.py`, `v7_benchmark.py`, `v7_quality.py` — V7 inductive typed temporal link encoder, benchmarks, and quality diagnostics
- `train_local.py` & `verify_v62_epoch1.py` — Local training runner and epoch-1 delta/structural/probe verifier

### Deployment / Bridge
- `twin_api.py` — FastAPI server exposing digital twin + materializer (entry point: `digital-twin` CLI)
- `exploit_twin.py` — Semantic search / anomaly detection on trained embeddings (numpy, cosine similarity)
- `jcube_bridge.py` — Push graph embeddings and `HyperEncodingResult` Angular-Radial/EVT telemetry (`push_hyper_encodings_to_mycelia`) to Mycelia/Milvus through `MyceliaStore.store_vectors()` over Arrow Flight `do_exchange("vectors:{collection}")`
- `code_ingestion.py` keeps code-symbol sync backend-agnostic: training may happen on Modal, but ingestion into Mycelia should consume artifacts through a stable adapter instead of ad hoc scripts
- `run_probe.py` / `run_probe_sweep.py` — LogisticRegression + Ridge probes on Modal CPU
- `run_probe_hospital.py` — Hospital-specific LightGBM probes

### Data Flow (production pipeline)
```
DB tables → Materializer → (S,P,O,T) Parquet → scale_pipeline_v6 (Modal GPU)
    → node_embeddings.pt → jcube_bridge (Flight-first bulk ingest) → Mycelia → agent queries

edges.arrow → rust/src/bin/jcube-fit (or jc.train_graph) → node_embeddings.arrow (external-sha256-v1)

LEIO Code query-cache → code_ingestion.py → MyceliaStore.store_code_symbols()
    → code-symbol collections in Mycelia/Milvus

DuckDB / Postgres / Databricks (Arrow-first or ODBC fallback) → db_connectors / databricks TableRef
    → TailFlow / HyperTailFlow (.fit / .predict / .transform / .predict_arrow) → db.write / Spark mapInArrow / MLflow UC

DuckDB query_arrow → arrow_bridge CSR → HyperPlatonicEncoder.encode_arrow()
    → tail_analytics (EVT / ConditionalGPDHead) → push_hyper_encodings_to_mycelia() → Mycelia Flight
```

### Mycelia transport rules

- Vector ingestion is `Flight-first`. `MyceliaStore.store_vectors()` streams Arrow batches to `vectors:{collection}` and keeps the rich row contract intact.
- Search, collection lifecycle, and lighter control operations still use HTTP/JSON.
- `jcube_bridge.py` and `Pipeline` default to Flight for vector writes; only override to HTTP intentionally.
- The generic Mycelia Flight path preserves scope (`tenant_id`, `repo`, `rev`), `filter_tag`, and `metadata`, and folds unsupported extra columns into `metadata` instead of dropping them.
- The specialized `LEIO Code` Milvus reinjection script is a different path: it still talks to Milvus directly because it fills a custom multi-vector schema (`code_vec`, `semantic_vec`, `ontology_vec`, `execution_vec_bin`) rather than the generic Mycelia collection API.

## Conventions
- Type annotations on all public functions
- PyArrow and DuckDB are required — torch remains optional with graceful ImportError fallback
- All public API exported from `__init__.py`
- Ruff config: line-length=120, target Python 3.11 (`requires-python >= 3.11`), rules E/F/I/UP/B
- Tests in `tests/` mirror module names (`test_<module>.py`)
- Use `LEIO Code` first when the task is cross-cutting across `jcube`, `mycelia`, deploy targets, or operational topology; prefer semantic lookup before raw grep.
- Retroaliment `LEIO Code` when a real drift is discovered around code ingestion, Mycelia sync, Flight transport, or Modal artifacts by adding a focused doctor, test, or canonical evidence path.
