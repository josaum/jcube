# Changelog

All notable changes to **JCube (`event-jepa-cube`)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/) (`2.0.0`) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`2.0.0`). Per Keep a Changelog 2.0.0, tools and LLMs may assist in drafting entries, while human curation governs every user-facing bullet.

## [Unreleased]

### Fixed
- Conditioning a mixture retains a uniform component's fixed coordinates when they fall inside the constraint.
- Row-aligned observations now update overlap mutual information when pairs change but marginal counts stay the same. Student-t entropy is invariant to the sign of each scale.
- Gaussian transforms now preserve correlations even at small scales. Student-t KL estimates use log densities, so empty sample bins no longer imply infinite divergence.
- **Measure combinations and conditioning** preserve weighted computed and predicted particles, conditional means, and Gaussian tail probabilities. Student-t weights respect degrees of freedom, and rotations that mix independent Student-t coordinates use the transformed particles. High-dimensional mixture entropy and KL use log densities.
- **Derived field bounds** retain the same particle indices across dependent fields, so filtering an identity copy keeps its ratio to the source equal to one.
- **Bounded distribution expectations and native-required JEPA/TailFlow fallbacks (`event_jepa_cube/{measure_algebra,generalized_table}.py`):** `Measure.mean_vector()` now reports the clipped-law expectation for bounded Gaussians, and `JEPAPredictMorphism` / `TailFlowMorphism` re-raise native failures when `JCUBE_REQUIRE_NATIVE=1` (`INV-008`).
- **Derived-field constraint order and inferred vocabulary hashing (`event_jepa_cube/generalized_table.py`):** Constraints on a computable field now apply before dependent derivations run, and inferred vocabularies are hashed from a JSON array so labels containing commas cannot collide.
- **Computable field bounds and independent source-field sampling (`event_jepa_cube/generalized_table.py`):** Declared `FieldSpec.bounds` now clip computable results, and distinct source fields draw from hashed independent streams even when their names are anagrams.
- **Future-field dependency order and constrained missing entropy (`event_jepa_cube/{generalized_table,measure_diagnostics}.py`):** Computable fields now wait for later future predictors, and continuous missing priors report entropy from their projected support instead of an unconditional `log2(bins)` floor.
- **Translated entropy degeneracy and future-field bounds (`event_jepa_cube/{generalized_table,measure_diagnostics}.py`):** Degenerate continuous support is detected with exact equality so large coordinate offsets keep positive entropy, and future predictions are clipped to declared `FieldSpec.bounds`.
- **Predictor-only future scheduling and chained derivation lineage (`event_jepa_cube/generalized_table.py`):** Future fields that name their source only through `predictor` now wait for that source, and downstream derivations reuse the particle lineage of earlier computable fields so `ratio(x, identity(x))` stays 1.
- **Forecast draw alignment and weighted particle subsampling (`event_jepa_cube/{generalized_table,measure_diagnostics}.py`):** Cached one-particle forecasts are resized before combining with ordinary sources, and paired diagnostics keep positive-weight particles instead of dropping their mass.
- **Mutual-information weighting (`event_jepa_cube/measure_diagnostics.py`):** Self-MI now aggregates the full weighted particle pairing so large empirical measures keep their original category masses.
- **Observation-conditioned parallel information gain (`event_jepa_cube/ontology_measure.py`):** `parallel_gain_bits` now adds only the drop in sibling mutual information caused by the observation; static overlap MI stays in `overlap_mi_bits`.
- **Paired MI masses and pooled categorical representatives (`event_jepa_cube/{measure_diagnostics,ontology_measure}.py`):** Mutual information now requires matching particle masses, and discrete field summaries pool categorical particles with their probability masses instead of four sampled atoms.
- **Continuous mutual-information grids (`event_jepa_cube/measure_diagnostics.py`):** Each continuous MI marginal is discretized on its own support so separated but perfectly dependent ranges keep their mutual information.
- **Independent field-summary pooling (`event_jepa_cube/ontology_measure.py`):** Continuous field representatives now salt pooling seeds by field id so identical independent Gaussians are not treated as paired observations.
- **Categorical overlap independence (`event_jepa_cube/ontology_measure.py`):** Sibling mutual information is estimated from row-aligned cells with independent missing-prior draws, so shared categorical supports are not treated as paired observations.
- **Zero-mass MI bins and transported report entropy (`event_jepa_cube/measure_diagnostics.py`):** Continuous MI bin edges now ignore zero-mass particles, and `geometry_report` reports right-hand entropy after the supplied morphism.
- **Cross-table overlap lineage (`event_jepa_cube/ontology_measure.py`):** Sibling mutual information is reported only when fields share row-aligned joint observations; cross-table summaries are not paired by category order.
- **Consistent prior and posterior overlap MI (`event_jepa_cube/ontology_measure.py`):** Unchanged field observations reuse the same row-aligned overlap MI, so mixed missing categoricals no longer report spurious parallel gain.
- **Marginalized sibling overlap (`event_jepa_cube/ontology_measure.py`):** Row-aligned overlap MI now uses cell means, so independent missing continuous priors no longer look dependent from one synthetic draw per row.
- **Explicit categorical vocabulary identity (`event_jepa_cube/generalized_table.py`):** Declared ordered vocabularies are hashed into discrete space versions, so `('A', 'B')` and `('B', 'A')` no longer share a space while encoding different labels as coordinate 0.
- **Future-field space versions and categorical support (`event_jepa_cube/generalized_table.py`):** Future fields keep explicitly declared space versions, and discrete forecasts are projected onto the declared vocabulary.
- **Computable categorical support and equivalent prior overlap (`event_jepa_cube/{generalized_table,ontology_measure}.py`):** Discrete computable results are projected onto the declared vocabulary, and re-encoded equivalent priors keep the original sibling coupling.
- **Missing categorical computable priors and constrained source draws (`event_jepa_cube/generalized_table.py`):** Missing discrete computable fields keep the declared vocabulary prior, and independently constrained source fields resample from field-keyed streams instead of sharing default particles.

- **Mixed-measure algebra, conditioning, and information diagnostics (`event_jepa_cube/{measure_algebra,measure_diagnostics,generalized_table,ontology_measure}.py`):** Measures now carry a canonical mixed decomposition, invertible morphisms preserve analytic pushforwards, constraints condition rather than clip, KL returns `inf` on support mismatch, and sibling overlap MI works across per-column spaces.
- **Mixed-measure review hardening (`event_jepa_cube/{measure_algebra,measure_diagnostics,generalized_table}.py`):** Continuous combinations keep both component laws, mixed KL includes atom-weight divergence, mixture conditioning renormalizes surviving mass, orthogonal swaps transform anisotropic scales and bounds, truncated Gaussian KL respects support, bounded Student-t means stay inside support, constraint `apply_atom` fails closed, and Arrow interchange preserves `params`.
- **Mixture transport, pooling, and cross-geometry overlap (`event_jepa_cube/{measure_algebra,measure_diagnostics,ontology_measure}.py`):** Bounded continuous mixtures keep component conditioning, analytic transport preserves mixture components, combining a mixture with an atom pools both atomic supports, overlap MI keeps each sibling's geometry, bounded Student-t entropy respects support width, and uniform KL checks every axis.
- **High-dimensional bounds, mixture pooling, and missing derived supports (`event_jepa_cube/{measure_algebra,measure_diagnostics,generalized_table}.py`):** Signed-permutation bounds map axis-wise without enumerating `2^d` corners, combining a mixture with a continuous law keeps both continuous components, bounded Gaussian entropy uses the differential histogram correction, and unresolved derived fields keep their declared bounds.
- **Continuous-mixture entropy and KL termination (`event_jepa_cube/{measure_algebra,measure_diagnostics}.py`):** Continuous-only mixtures keep union support, report entropy from their component densities, and compute KL without recursively re-extracting the same continuous mixture.
- **Mixture conditioning, composed atoms, and scaled affine inverses (`event_jepa_cube/measure_algebra.py`):** Bound constraints condition each continuous mixture component, repeated truncation keeps mixture weights, composed `apply_atom` uses public atom maps, derivations sample the full mixed law, narrow Student-t supports stay sampleable, and affine invertibility uses `slogdet`.
- **Generic mixture pushforwards (`event_jepa_cube/measure_algebra.py`):** Non-invertible morphism fallbacks now sample the full mixed law, so a non-square affine projection keeps continuous mixture mass instead of collapsing to the atomic support.

### Added
- **Typed Embedding Measure Algebra & Ontology Graph (`event_jepa_cube/{measure_algebra,generalized_table,measure_diagnostics,ontology_measure}.py`, `examples/ontology_measure_algebra.py`, `docs/ontology-measure-algebra.md`):** Added zero-`torch` first-class `Space` / `Atom` / `Measure` / `Morphism` types with fail-closed `SpaceMismatchError`, Arrow `jcube-measure-v1` interchange, generalized table compilation (Dirac observed values, explicit missing priors, bounds, JEPA futures, computable derivations), TailFlow/JEPA/orthogonal/constraint morphisms, geometry & Shannon diagnostics, and ontology-graph schema blocks with Holland implicit-parallelism queries.
- **Pure-Rust Platonic PRH Arrow IPC Kernels & `HYP-015` Full-Scale Proof (`rust/src/platonic.rs`, `event_jepa_cube/platonic.py`, `event_jepa_cube/arrow_ipc.py`, `tests/test_platonic_rust.py`, `docs/research/hyp015-platonic-jepa-gpu-to-rust.md`):** Added four zero-`torch` Rayon-parallel C-ABI Arrow IPC kernels (`jcube_platonic_spectral_fit_ipc`, `jcube_platonic_static_distill_ipc`, `jcube_platonic_static_encode_ipc`, `jcube_platonic_epps_pulley_sigreg_ipc`) wired to `fit_multi_view_spectral_jepa` (exact $O(D^2)$ streaming accumulator, `500×` less RAM), `PlatonicStaticEncoder.{fit_distill,encode_csr_arrow,save_arrow,load_arrow}` (`316k seq/s` linear / `38k seq/s` 1L-GELU on Apple Silicon CPU), and `epps_pulley_sigreg_native` (angle-addition trig recurrence, zero `(N, M, K)` allocation), plus `normalization="l2"` in `audit_platonic_alignment`. Logged the complete 29k Karpathy Flickr30k `HYP-015` benchmark receipt ([`docs/benchmarks/hyp015-platonic-jepa-gpu-to-rust.json`](docs/benchmarks/hyp015-platonic-jepa-gpu-to-rust.json)), validating `arXiv:2610.39302v1` §2–§3, §4.2 (>10× sample efficiency), Theorem 3, and pure-Rust static distillation outperforming its own 33M GPU BERT-S teacher (`24.9%` val1k / `34.7%` cal30k R@1, `FOSCTTM 0.0134`, `CKA 0.3583`, `cos 0.374`).
- **Pure-Rust `DecisionAudit` & `RelationEncoder` Arrow IPC C-ABI Exports (`rust/src/decision.rs`, `rust/src/composition.rs`, `rust/src/lib.rs`, `event_jepa_cube/native_graph.py`):** Exposed `jcube_decision_audit_ipc` (`decision_audit_native`) and `jcube_relation_encode_ipc` (`relation_encode_native`) over the existing ABI v1 boundary (`INV-003`) with fail-closed null, length, alignment, overflow, and `u64` range guards plus Rust C-ABI unit tests (`50/50` passing).
- **Zero-`torch` Extensional Ontology Alignment Bridge to O-Laya (`event_jepa_cube/alignment.py`, `event_jepa_cube/ontology.py`, `examples/ontology_alignment_quickstart.py`, `scripts/benchmark_joint_alignment.py`, `docs/benchmarks/joint-ontology-alignment.md`):** Added symmetric `owl:disjointWith` parsing in `TBoxContract` and the 3-stage Arrow IPC (`olaya-align-v1`) alignment pipeline (`extract_extensional_profile`, `build_extensional_priors_to_tbox`, `align_abox_to_ontology`, `align_abox_to_abox`, `audit_alignment_decisions`, `align_views_via_relation_encoder`, `certify_aligned_abox`), featuring deterministic bottom-$k$ SHA-256 value sketching (`>2,275`-row shuffled FK discovery), FK-referenced PK structural role matching, safe Table-Per-Type IS-A inference, multi-collision Rust `DecisionAudit` witness downgrading, `.summary()` / `.filter()` / `.to_json()` / `.to_tsv()` / `.to_rdf_xml()` / `.save()`, fail-closed `jcube-standalone` fallback, a runnable quickstart example, a 5-track reproducible benchmark suite (incl. official OAEI Conference `ra1`), and [`TD-013`](docs/engineering/TECH_DEBT.md#td-013) tracking cross-crate Arrow alignment (`60.1.0` vs. `olaya-core` `58.3.0`).

## [0.8.0] - 2026-12-18

### Added
- **Platonic Representation Hypothesis (`arXiv:2610.39302v1`) Zero-`torch` Suite, Multi-View Encoders & Lean 4 Proofs (`event_jepa_cube/platonic.py`, `event_jepa_cube/embedding_cube.py`, `event_jepa_cube/hyper_encoder.py`, `lean/TailFlow/Platonic.lean`, `scripts/audit_lean_proofs.py`, `Y-013`, `HYP-014`)**: Implemented the complete zero-`torch` mathematical stack of Balestriero & LeCun (Oct 2026): closed-form whitened single- and multi-view Spectral JEPA (`fit_spectral_jepa`, `fit_multi_view_spectral_jepa`, `fit_multiview_graph_embeddings`), single orthogonal rotation Procrustes alignment (`fit_orthogonal_procrustes`, `EmbeddingCube.align_modalities`, `query_cross_modal`), pair-free geometric alignment (`align_without_pairs` combining Memoli 2011 rotation-invariant weighted 1D $W_2$ FLB + annealed Entropic Gromov-Wasserstein + annealed Sinkhorn–Procrustes with duplicate-landmark collapse handling), `foscttm`, `mutual_knn`, `unbiased_linear_cka`, `scene_explained_fraction`, `noise_matched_cross_modal_transfer` (§5.1 exact $\sigma = \sqrt{c^{-2}-1}$ closed-form Tikhonov transfer), and lazy-`torch` `good_view_lejepa_loss` (`jepa_mode="good_view_lejepa"` with explicit vectorized trapezoidal Epps–Pulley `SIGReg`, `25.9×` faster per step on Apple Silicon MPS). Machine-verified 11 PRH theorems from first principles in Lean 4 `v4.36.0` ([`lean/TailFlow/Platonic.lean`](lean/TailFlow/Platonic.lean), `0 sorry`, `0 admit`, standard axioms only; `29` live audited headline theorems in `scripts/audit_lean_proofs.py`) and logged the real Flickr30k (`3,532` photos × 5 human captions, `14.0×` R@1 lift via 1.12s closed-form Good-View Spectral JEPA vs. `2.0×` bad-view; honest 3-seed small-scale neural sample-efficiency floor) and AdventureWorks ERP (`9.0×` R@1 / `+17%` CKA vs. modest `mKNN`/`R@5` trade-off via multi-view graph JEPA) empirical receipt ([`docs/benchmarks/hyp014-flickr30k-platonic-jepa.json`](docs/benchmarks/hyp014-flickr30k-platonic-jepa.json)).
- **Zero-`torch`, Zero-Pillow Pure-Python Raster Pixel Decoders & Multimodal Media Embeddings (`event_jepa_cube/media_embeddings.py`, `event_jepa_cube/universal_materialize.py`, `Y-013`)**: Added pure-Python/NumPy image decoders (`decode_media_rgb`) supporting baseline & progressive JPEG (`SOF0`/`SOF1`/`SOF2` exact `DQT`/`DHT` DC decoding + BT.601 YCbCr→RGB), GIF87a/89a (full LZW + 4-pass de-interlacing), PNG (all 5 RFC 2083 scanline unfilters + `PLTE`), and 8/24/32-bit BMP — decoding raw binary, hex-encoded, Base64, and OLE-wrapped ERP BLOBs (`312/312` Northwind & AdventureWorks photos) into a pure 49D RGB/HSV/HOG visual vector (`encode_media_embedding`, `extract_image_good_views`, `fit_multiview_media_embeddings`, `extract_table_media_embeddings`) with placeholder-spill filtering (PRH Fig. 3c) on `media_sha256` graph dedup edges.
- **Taleb SCFT Density Triad & Zero-`torch` Interactive Visual Workbench / Capabilities Tutorial (`examples/zeroshot_pillars.py`, `examples/visual_workbench.py`, `examples/visual_capabilities_tutorial.py`, `docs/capabilities-tutorial.html`)**: Added Taleb *Statistical Consequences of Fat Tails* (SCFT) 3-family heavy-tail density competition (`Pareto/GPD`, `Lognormal`, and `Student-t` vs. Gaussian) with analytical PIT KS uniformity, $\kappa(n_0, n)$ convergence metric, Equivalent Gaussian Sample Size $N_{\text{eq}}(30)$, and Shadow Tail Mean, alongside a zero-`torch` live browser workbench (`examples/visual_workbench.py`) supporting arbitrary database/folder upload, 5 multi-table ERP presets, 0-shot density/classification/forecasting, media gallery thumbnails, and Platonic PRH scorecards, plus a self-contained offline tutorial ([`docs/capabilities-tutorial.html`](docs/capabilities-tutorial.html)).
- **Universal Zero-Hardcoding Relational Graph Materializer & Multi-Database Stack (`event_jepa_cube/universal_materialize.py`, `event_jepa_cube/identity.py`, `event_jepa_cube/db_connectors.py`, `event_jepa_cube/digital_twin.py`, `event_jepa_cube/materializer.py`, `event_jepa_cube/graph_loader.py`, `event_jepa_cube/jcube_bridge.py`, `event_jepa_cube/twin_api.py`, `event_jepa_cube/exploit_twin.py`, `event_jepa_cube/train_local.py`, `Y-012`)**: Added zero-`torch`, zero-external-dep `discover_database_schema()` and `materialize_database_graph()` supporting **any database** (DuckDB, SQLite, PostgreSQL, MySQL, Snowflake, BigQuery, Arrow Flight SQL, ODBC/DB-API 2.0, Parquet/CSV/Arrow files, or in-memory `Mapping[str, pa.Table]`) and **any domain** with zero hardcoded table names, column prefixes, or `ai_friendly_catalog.json` requirement (auto-detecting declared + inferred PKs/FKs, Arrow temporal & SQLite ISO-8601 string timestamps, numeric measures, free-text ontology nodes, optional `tenant_column` + `scope_filter`, and `scope_columns` for domain-agnostic 2-hop sibling causal truncation). Added universal `parse_node_id()` / `extract_entity_type()` / `matches_entity_type()` supporting canonical `urn:jcube:entity:v1:...`, colon (`type:id`), path (`scope/type/id`), underscore, and legacy `ID_CD_*` IDs; defaulted `BridgeConfig.key_types = None` (pushing all domains); promoted domain-agnostic `roc_auc_exact`, `pr_auc_exact`, `paired_bootstrap_ci`, and `evaluate_temporal_probe` into `event_jepa_cube.evaluation`; added `DatabaseConnector.{sql_table_ref,table_entries,primary_keys,foreign_keys}`; generalized `DigitalTwin`, `Materializer`, `EntityGraph`, `jepa_trainer.load_raw_events`, `V6Config.scope_filter`, `_pick_numeric_column`, and catalog-less `train_local.py --materialize` across any SQL/file backend.
- **Zero-`torch` Causal Graph Truncation, Chronological Entity Splitting & 3-Hospital Causal Probe Benchmark (`event_jepa_cube/evaluation.py`, `event_jepa_cube/run_probe_hospital.py`, `examples/admission_truncated_hospital_probe.py`, retiring `TD-009`, `HYP-013`)**: Exported vectorized pure-PyArrow `truncate_graph_at_cutoffs(..., scope_col=..., excluded_predicates=..., max_global_time=...)` (blocking direct post-admission edges, 13 mutable post-discharge header predicates `POST_ADMISSION_LEAK_PREDICATES`, and 2-hop sibling child-event leaks) and `chronological_entity_split()` from `event_jepa_cube`. Upgraded `run_probe_hospital.py` to chronological `DH_ADMISSAO_HOSP` splits over finalized stays (`DH_FINALIZACAO IS NOT NULL`), strict `NaN`/non-finite guards in `roc_auc_exact`/`pr_auc_exact`/`evaluate_admission_probe`, native LightGBM (`lgb.Dataset`/`lgb.train`, zero `scikit-learn` requirement), `paired_bootstrap_ci`, and explicit non-causal caveats. Executed and saved the 3-hospital (`24,957` finalized admissions, `2,000` bootstrap draws, billing-date-gated prior glosa) audited causal benchmark ([`docs/benchmarks/admission-truncated-hospital-probe.json`](docs/benchmarks/admission-truncated-hospital-probe.json)), quantifying the exact leakage gap (`+10.2pp` to `+21.3pp` extreme-LOS AUC inflation; `+8.0pp` to `+13.2pp` stationary Glosa inflation) and pure-Rust `jc.train_graph` CPU throughput (`173k edges/s` on `3.08M` edges).
- **Zero-Copy Arrow IPC `SharedGraphStore` Multi-Rank DDP Loading (`event_jepa_cube/arrow_ipc.py`, `event_jepa_cube/evaluation.py`, `event_jepa_cube/scale_pipeline_v6.py`, `event_jepa_cube/train_local.py`, retiring `TD-010`, `Y-011`)**: Extended `ArrowIpcSharedTensor` and `SharedGraphStore` with custom `directory`, `readonly` worker mmaps, `.closed`, `.to_numpy()`, and `.to_torch()`, and wired global-rank-safe rank-0/local-rank-0 Arrow IPC publish (storing node vocabularies in compact Arrow IPC `_nodes.arrow` instead of multi-GB JSON) + read-only zero-copy worker attach (`V6Config.use_shared_graph_store=True`, `shared_graph_dir`), multi-node `local_rank` DDP device binding, and exception-safe (`sync=False`, `BufferError`-safe) mmap teardown (`close_shared_graph_stores()`) into `V6Trainer`, `_ddp_worker`, and `train_local.py`, eliminating `R×` per-rank Parquet reads and duplicate host-RAM edge tensors.

### Changed
- **Breaking:** **Safe `TailFlow` Rolling EVT Defaults (`event_jepa_cube/tail_flow.py`, retiring `TD-012`)**: Changed `TailFlow.fit_evt()` and `TailFlow.score_sequence_anomalies()` defaults from `exclude_anomalies=True` to `exclude_anomalies=False` (matching `StreamingEVTDetector`, `MultiChannelEVTDetector`, `rolling_evt_calibrate_scores`, and `rolling_evt_calibrate_native`) to eliminate the finite-window hard-exclusion right-tail censoring ratchet (`HYP-012`). Migration: pass `exclude_anomalies=True, exclude_alpha=0.02, min_consecutive_to_exclude=3, winsorize_alpha=0.01, max_consecutive_exclusions=window_size` for `HYP-012` burst-SPOT plateau shielding, or `exclude_anomalies=True, min_consecutive_to_exclude=1` to reproduce historical pre-`v0.8.0` benchmarks (`examples/peer_review_expansion_benchmark.py`, `examples/unified_sota_benchmark.py`).
- **100% Package Static Analysis & V6 Local Materialization Routing (`pyproject.toml`, `event_jepa_cube/scale_pipeline_v6.py`)**: Removed all per-module `ruff` and `mypy` exclusions from `pyproject.toml` (`63/63` package modules checked with zero warnings) and routed `scale_pipeline_v6.py --action materialize` through `event_jepa_cube.train_local.materialize_local` (using local `data/` defaults, supporting `--scope-filter`/`--hospital-filter`/`--tenant-column`, emitting V6 `numeric_value` + `ontology_nodes.parquet`, and failing closed with exit `2` on unsupported flags or Modal-only actions).

### Removed
- **Breaking:** **Retired Historical V1/V5/Modal GPU Runners (`event_jepa_cube/{modal_gpu,scale_pipeline,scale_pipeline_v5}.py`, retiring `TD-001`)**: Removed the three superseded historical Modal/V1/V5 training scripts from the published package (historical sources remain preserved in git history at tag `v0.7.2`). Migration: use `event_jepa_cube/train_local.py` (`--materialize` / local V6 training), `event_jepa_cube/scale_pipeline_v6.py`, `event_jepa_cube/scale_pipeline_v7.py`, or zero-`torch` pure-Rust `jc.train_graph` / `jcube-fit`.

### Fixed
- **Zero-Copy DuckDB 2.0 Cursor-Scoped Relation Arrow Streaming & Node 24 Artifact Actions (`event_jepa_cube/{digital_twin,flight_transfer,graph_loader,jepa_trainer,materializer}.py`, `.github/workflows/wheels.yml`)**: Replaced legacy `con.execute(...).to_arrow_table()` DB-API calls with isolated `con.cursor().sql(...).to_arrow_table()` relation transfers (eliminating all DuckDB 2.0 extra-copy `UserWarning`s without colliding with unfinished DB-API cursors), and upgraded `actions/upload-artifact@v7` and `actions/download-artifact@v8` in `wheels.yml` (eliminating Node.js 20 deprecation warnings).

## [0.7.2] - 2026-12-16

### Added
- **Pure-Rust Relational Path Encoder & Decision Preservation Audit (`rust/src/composition.rs`, `rust/src/decision.rs`, `rust/src/lib.rs`, `docs/relation-encoders.md`)**: Integrated `jcube_arrow_ipc::{RelationEncoder, RelationEmbedding}` (disjoint-fold conditional path embeddings over typed Arrow `(anchor, path, value)` batches with `MAX_WORK = 32_000_000`) and independent `jcube_arrow_ipc::decision::DecisionAudit` (exact finite-support factorization checks returning deterministic `Witness` counterexamples on collisions even under partial support; `MAX_ORIGINS = 1 << 20`, zero new Cargo deps or C-ABI breaking changes), unblocking `atlas-discovery` linking directly against `main`.
- **Burst-Gated + Winsorized Streaming SPOT EVT (`event_jepa_cube/tail_analytics.py`, `event_jepa_cube/tail_flow.py`, `HYP-012`)**: Added backwards-compatible `min_consecutive_to_exclude` and `winsorize_alpha` controls plus validated `StreamingEVTDetector.burst_spot(...)` and `MultiChannelEVTDetector.burst_spot(...)` opt-in presets (keeping `exclude_anomalies=False` as the default on `StreamingEVTDetector`, `MultiChannelEVTDetector`, and `rolling_evt_calibrate_*`; legacy `TailFlow` defaults are tracked for `v0.8.0` under `TD-012`). Eliminates the finite-window hard-exclusion right-tail censoring ratchet (`63.3% → 5.1%` stationary false alarms), preserves 400-step plateau recall (`100%` vs `10%` baseline) and permanent shift recovery (`5.0%`), and lifts locked 22-server held-out SMD (`556,450` events, [`docs/benchmarks/hyp012-burst-spot-smd28.json`](docs/benchmarks/hyp012-burst-spot-smd28.json)) ROC-AUC `0.7189 → 0.8129`, PR-AUC `0.1018 → 0.1512`, and F1 `0.1390 → 0.1995` (with an explicit `6.68% → 16.32%` flag-rate trade-off on autocorrelated drifting servers).
- **Pure-Rust Causal Rolling / Burst-SPOT EVT Kernel (`rust/src/tail_analytics.rs`, `event_jepa_cube/native_graph.py`, `event_jepa_cube/__init__.py`)**: Added zero-dependency `RollingEvtConfig`, `rolling_evt_calibrate_rs`, additive C-ABI `jcube_rolling_evt_calibrate` (preserving `jcube_graph_abi_version() == 1` and per-batch `MAX_ROLLING_EVT_ELEMENTS = 32_000_000` per `INV-003`/`INV-014`), and zero-`torch`/zero-NumPy `rolling_evt_calibrate_native` (`823k ev/s`, `45.8×` faster than Python `StreamingEVTDetector.burst_spot` with `100.0%` alarm agreement and `max|Δp| = 3.90e-03` on SMD `machine-2-2`), plus `use_native` support in `rolling_evt_calibrate_scores`.

### Changed
- **Arrow `=60.1.0` Ecosystem Alignment (`rust/Cargo.toml`, `rust/Cargo.lock`, `docs/adr/0001-ecosystem-integration-jcube-atlas-leio-leanbc.md`, `Y-009`)**: Moved the Rust Arrow crates (`arrow-array`, `arrow-data`, `arrow-ipc`, `arrow-schema`) from `=58.3.0` to `=60.1.0` so `jcube`, `atlas-brain`, `leio-code`, and `leanbc` link a single Arrow line while keeping `jcube-arrow-ipc` at `0.3.0`, graph C-ABI version `1` (`Y-008`), and bundled `zstd` `1.5.7` (`zstd` and `lz4_flex` crates updated to `0.14` as required by Arrow 60).

### Fixed
- **Smith (1985) GPD Boundary-Pole Guard & Tie-Preserving Quantiles in Pure-Rust EVT (`rust/src/tail_analytics.rs`, `INV-004`)**: Guarded `fit_gpd_mle_rs` against the unbounded $\xi \le -0.95$ boundary pole as $\theta \to 1 / y_{\max}$ (which previously returned inflated `sigma` before clamping `xi` to `-0.5`), aligned its profile-likelihood grid with Python `fit_gpd_mle`, and fixed `quantile_sorted` IEEE-754 1-ULP tie drift (`v_lo + frac * (v_hi - v_lo)` with exact-tie short-circuit), achieving `< 1e-6` unit-test differential parity and `100.0%` alarm agreement on SMD `machine-2-2`.

## [0.7.1] - 2026-12-16

### Added
- **Pure-Python Cross-Platform Wheel Binary ABI & `INV-011` Verifier (`scripts/build_wheels.py`, `tests/test_build_wheels.py`)**: Added stdlib-only ELF64 (`SHT_GNU_verneed` `GLIBC <= 2.17`, zero `GLIBC_PRIVATE`, `GCC <= 4.8.5`, PEP 599 `DT_NEEDED` allowlist, `e_machine`), Mach-O64 (`LC_BUILD_VERSION`/`LC_VERSION_MIN_MACOSX` `minos` ceiling, `cputype`, system-only `LC_LOAD_DYLIB`), PE32+ (`AMD64`), PEP 427 `RECORD` completeness, and `INV-011` wheel/sdist boundary verification, plus `--verify-only`, `--write-checksums`, `--smoke-wheel`, and `--extract-release-notes` CLI modes.
- **CentOS 7 (`glibc 2.17`) Container `dlopen` Smoke Tests & Automated Release Pipeline (`.github/workflows/wheels.yml`)**: Upgraded the 5-platform wheel workflow to run on PRs touching packaging/Rust files, execute real `quay.io/pypa/manylinux2014_{x86_64,aarch64}` CentOS 7 `dlopen` + C-ABI checks on Linux wheels, run isolated zero-`torch` runtime smoke tests on native runners, consolidate & re-audit all 7 distributions with `SHA256SUMS.txt`, and publish GitHub Releases automatically on `v*` tag pushes.

### Changed
- **Always `stable` Rust Toolchain Invariant (`rust-toolchain.toml`, `.github/workflows/{ci,wheels}.yml`, `docs/adr/0002-always-stable-rust-toolchain.md`, `INV-010`)**: Switched from a hardcoded point pin (`1.98.1`) to `channel = "stable"` across the toolchain manifest and all GitHub Actions workflows, mechanically enforced by `.agents/scripts/validate_customizations.py --strict` (`validate_rust_stable_invariant`) and Tier-5 E2E tests (rejecting `nightly`, `beta`, and point-version pins while retaining `--locked` dependency reproducibility).

### Fixed
- **Genuine `manylinux_2_17` Linux Wheel Portability (`scripts/build_wheels.py`, `.github/workflows/wheels.yml`, retiring `TD-011`)**: Fixed `should_use_zigbuild()` so Linux `manylinux_2_17` targets compile via `cargo zigbuild --target ...2.17` (with portable `zig`/`ziglang` wheel resolution and pinned `MACOSX_DEPLOYMENT_TARGET` on macOS) even on native Ubuntu 24.04 runners, eliminating `GLIBC_2.18`–`GLIBC_2.34` symbol requirements from Linux wheels.
- **Lean Lexer Audit, Anchored Release-Header Sync & Pytest Torch Markers (`scripts/audit_lean_proofs.py`, `.agents/scripts/validate_customizations.py`, `tests/conftest.py`)**: Preserved token boundaries across stripped Lean `/- ... -/` block comments and char literals, anchored `validate_version_sync()` to release headers/anchors (`docs/README.md`, `CHARTER.md`, `llms.txt`), and added the 6 remaining torch-dependent test modules to `tests/conftest.py` (`ddffc09`, PR #26).

## [0.7.0] - 2026-12-15

### Added
- **Zero-`torch` Vocabulary-Metric Latent Distillation & Margin Bounds (`event_jepa_cube/latent_distillation.py`, `event_jepa_cube/__init__.py`)**: Added `VocabularyMetric` (Theorem 5 centered head-Gram and unlabeled Expected-Teacher-Fisher alignment), `certify_logit_margin` & `apply_margin_trust_region` (Equations 8–9 & Theorem 6), `CayleyDicksonAlgebra` (with inner/outer XOR-triple sign randomization), and `CalibratedLatentAdapter` (Proposition 1 balanced gain init, Proposition 2 per-block 16D key normalization + dynamic per-token energy matching `||m_cal|| == ||z||`, exact analytical backprop, AdamW, `arrow_forward`, and `step_arrow_temporal_loss`).
- **Pure-Rust Latent Distillation, Trust-Region & Eq. (4) Loss Kernels (`rust/src/latent_distill.rs`, `event_jepa_cube/native_distill.py`)**: Added zero-dependency pure-Rust `CayleyDicksonTable`, `DistillAdapterPlan`, 8-row micro-tiled SIMD FMA forward inference (`NativeDistillAdapter`, `CalibratedLatentAdapter.compile_native()`), Theorem 6 $O(D)$ latent and 16-row tiled zero-`N×V`-allocation streaming $O(VD)$ head trust-region kernels, overflow-safe `temporal_difference_loss_native`, and 6 additive `jcube_distill_*` C-ABI exports preserving `jcube_graph_abi_version() == 1` (`INV-003`, `ADR-0001`).
- **Eq. (4) Target-Normalized Arrow Loss & Consecutive Temporal Regularizer (`event_jepa_cube/temporal_loss.py`, `event_jepa_cube/regularizers.py`)**: Added overflow-safe `normalize_by_target=True` to pure-PyArrow `temporal_difference_loss` and backwards-compatible `TemporalDifferenceReg(consecutive=True)` with finite `delta_weight` validation.
- **Lean 4 Formal Verification of Latent Distillation (`lean/TailFlow/LatentDistillation.lean`, `lean/TailFlow/Theorems.lean`)**: Mechanized 15 `#print axioms`-checked theorems (`0 sorry`, `v4.36.0`) covering Eq. (8)–(9) NLL bounds & argmax preservation, zero-axiom constructive `greedy_prefix_preserved`, Proposition 1 frame invariance & general RMS cancellation, Proposition 2 orthogonal-basis left-mul second-moment scaling, Theorem 5 Pythagorean equivalence, and Theorem 6 trust-region guarantee (`INV-001`).
- **Sedenion Latent Distillation v2 Study, Follow-Up Controls & Preprint v2 (`experiments/sedenion_distill/`, `docs/research/sedenion-distillation-v2.md`, `paper/Agourakis_2026_Sedenion_Latent_Distillation_v2_PDFA.pdf`)**: Self-contained `SmolLM2-135M-Instruct` (`12fd25f`) 12-arm controlled comparisons across 3-bit (with $\lambda_{\text{tr}} \in \{0.30, 0.75, 1.50, 3.00, 6.00\}$ sweep), shared-head ($W_S=W_T$), full 12-arm 5-seed 4-bit Sed10-regime (with full 5-seed × example Owen–Eckles language/latent CIs and greedy decoding), zero-`torch` Arrow training, 5-seed synthetic algebraic composition benchmarks (`HYP-009`–`HYP-011`), and 7-page ISO 19005-2 PDF/A-2b Preprint v2.
- **Path-Filtered Lean 4 CI & Axiom Audit Gate (`.github/workflows/lean.yml`, `scripts/audit_lean_proofs.py`)**: Added automated GitHub Actions verification for `lean/**` running `lake build` plus live `#print axioms` checks across all 6 `TailFlow` modules (`18` headline theorems, enforcing zero `sorry`/`admit`/custom axioms and zero axioms on `causal_fold_zero_lookahead` and `greedy_prefix_preserved`, retiring `TD-005`).
- **Shared Pytest Infrastructure & Strict Markers (`tests/conftest.py`, `pyproject.toml`, `.github/workflows/ci.yml`)**: Added shared `native_graph_module` fixture, registered `--strict-markers` (`unit`, `native`, `torch`, `invariant`, `slow`) with automatic test routing, and enabled CI module coverage reporting on Python 3.11 (retiring `TD-007`).

### Changed
- **Python 3.11 Ruff Modernization & Strict Coverage Expansion (`pyproject.toml`, `event_jepa_cube/`)**: Upgraded `[tool.ruff] target-version` from `"py39"` to `"py311"` with explicit `zip(..., strict=...)` and `enum.StrEnum` / `datetime.UTC` idioms (`TD-003`), and promoted 9 actively maintained modules (`exploit_twin.py`, `graph_loader.py`, `jepa_trainer.py`, `lora_encoder.py`, `run_probe*.py`, `scale_pipeline_v6.py`, `verify_v62_epoch1.py`) into strict `ruff` + `mypy` enforcement (reducing `TD-001` exclusions from 12 → 3 retired V1/V5/Modal runners).
- **Automated Multi-Manifest Version Sync & Crate Lockstep (`rust/src/lib.rs`, `.agents/scripts/validate_customizations.py`, `.github/workflows/ci.yml`)**: Derived `jcube_ipc_version()` directly from `env!("CARGO_PKG_VERSION")` (`TD-002`, codified under `Y-008`), expanded `validate_customizations.py --strict` to verify synchronization across 9 manifests (`pyproject.toml`, `__init__.py`, `CITATION.cff`, `.well-known/agent-card.json`, `docs/README.md`, `CHARTER.md`, `llms.txt`, `.well-known/llms.txt`, `rust/Cargo.toml`), and wired `--strict` validation into CI `lint` (`TD-008`).

### Fixed
- **Static Analysis & Repo Hygiene (`pyproject.toml`, `reports/`, `rust/src/lib.rs`, `event_jepa_cube/verify_v62_epoch1.py`, `event_jepa_cube/databricks.py`, `README.md`, `llms-full.txt`)**: Pruned unused `mypy` override patterns (`mycelia.flight.contracts`, `sklearn`; retained `lightgbm` for promoted `run_probe_hospital.py`) for zero config warnings (`TD-004`), untracked 4 legacy LaTeX build byproducts in `reports/` (`TD-006`), added `catch_unwind` and bounds-checked metadata parsing to legacy `jcube_ipc_*` C-ABI entrypoints (`INV-003`), fixed a `NameError` on deleted `diff` in `verify_v62_epoch1.py`, derived `databricks.py` `User-Agent` from `__version__`, and corrected stale torchless CI/install references in `README.md` and `llms-full.txt` (`TD-008`).

## [0.6.0] - 2026-12-14

### Added
- `DatabaseConnector.stream_scoped()` owns the ADBC reader and cursor through early exits and errors. Use `with db.stream_scoped(sql, params) as rows` for deterministic release.
- `DatabaseConnector.catalog_stream()` streams separate schema and relation names for SQLite, DuckDB and PostgreSQL, preserving dotted names and restricting PostgreSQL results to readable relations.
- Arrow-native temporal latent loss with an explicit prediction gradient and sequence-boundary checks; it requires no PyTorch or Rust extension.
- Mixed-domain latent research study with Cayley–Dickson topologies, a post-hoc real-valued JCube control, downstream language diagnostics and Arrow training checks; no production operator is promoted.
- Isolated research prototype for Cayley–Dickson latent operators with JCube regularizers and keyed Arrow IPC.
- **Pure-Rust CPU Graph Learning & Arrow Vector Scoring (`rust/src/learning.rs`, `event_jepa_cube/native_learning.py`, `event_jepa_cube/__init__.py`)**: Exported `GraphFit`, `train_graph`, `predict_sequence`, `project_embeddings`, `representation_health`, and `CalibratedTailFlow` directly from `event_jepa_cube` for reproducible zero-`torch` CPU graph ranking with true non-neighbor negatives, checked Arrow projections, sequence forecasts, spectral/loss diagnostics, and synthetic Student-$t$ calibration (`a1dd264`, `b1f7542`).
- **Keyed Graph ABI & Standalone Rust CLI (`rust/src/bin/jcube-fit.rs`, `rust/src/learning.rs`)**: Added keyed Arrow record batch return with canonical graph digest and in-sample metrics plus the standalone `jcube-fit` binary training keyed graph models directly from Arrow inputs without Python and refusing to overwrite existing artifacts (`b1f7542`).
- **Identity-Preserving Embedding Exchange & Safe Legacy Checkpoint Reader (`event_jepa_cube/embedding_artifact.py`, `event_jepa_cube/legacy_checkpoint.py`)**: Added `graph_vocabulary`, `save_embeddings`, `load_embedding_matrix`, `load_graph_embeddings` with Rust training receipts, and `load_legacy_matrix` reading contiguous protocol-2 ZIP tensor metadata via constrained `pickletools.genops` opcode disassembly without loading PyTorch or executing pickled bytecode (`b093ea9`).
- **Borrowed NumPy CSR Slicing (`event_jepa_cube/arrow_bridge.py`)**: Exported `list_array_to_csr_numpy` and bounded record-batch streaming in `ArrowBatchLoader` (`b1f7542`).
- **Antigravity Engineering Operating System & Living Governance Docs (`AGENTS.md`, `.agents/`, `docs/engineering/`, `docs/adr/`, `docs/research/`)**: Adopted a 3-tier progressive-disclosure Engineering OS with modular `.agents/rules/`, progressive-disclosure `.agents/skills/`, read-only specialist subagents, deterministic `.agents/hooks.json` and stdlib-only validator scripts, `.githooks/commit-msg`, `.github/PULL_REQUEST_TEMPLATE.md`, and living Charter, Invariants (`INV-001`–`INV-015`), Roadmap & Milestones, Session Log, Lessons Learned (`LL-001`–`LL-009`), Technical Debt Register (`TD-001`–`TD-010`), MADR 4.0.0 ADRs (`ADR-0000`, `ADR-0001`, `Y-001`–`Y-007`), and Research Lab Notebook / SOTA Literature Hub (`HYP-001`–`HYP-008`).
- **Federated Four-Repository Ecosystem Contract (`docs/adr/0001-ecosystem-integration-jcube-atlas-leio-leanbc.md`)**: Codified cross-repo Rust/Python/Arrow/Lean/MCP integration contracts and release-coordination checklists (`Y-007`) across `josaum/jcube`, `josaum/atlas-brain`, `josaum/leio-code`, and `josaum/leanbc`.

### Changed
- **Breaking:** **Native-First `HyperTailFlow` & Preserved PyTorch Reference (`event_jepa_cube/hyper_tail_flow.py`, `event_jepa_cube/reference_hyper_tail_flow.py`, `event_jepa_cube/__init__.py`)**: Promoted `HyperTailFlow` and `HyperTailFlowConfig` to eager zero-`torch` CPU exports backed by Rust Student-$t$ scoring and pickle-free native checkpoints; migration: import the historical PyTorch Perceiver implementation byte-for-byte from `event_jepa_cube.reference_hyper_tail_flow` (`a1dd264`).
- **Breaking:** **Torchless Packaging & Stricter Rust CI Gates (`pyproject.toml`, `.github/workflows/ci.yml`, `rust/`)**: Removed PyTorch from all published extras (`pip install "event-jepa-cube[all]"` no longer installs `torch`; migration: install `torch` separately as in the `legacy-model-reference` CI job when PyTorch reference modules are required), applied pinned `rustfmt` across Arrow kernels (`a6f2883`), gated `cargo fmt --check` and `cargo clippy --release --all-targets --locked -- -D warnings` in CI, and defaulted `ArrowBatchLoader` to borrowed NumPy buffers and bounded record batches (`a1dd264`, `b1f7542`, `docs/adr/0001-ecosystem-integration-jcube-atlas-leio-leanbc.md`).

### Fixed
- ADBC `stream()` and exported Arrow streams retain the cursor until exhaustion or destruction. Existing callers still receive a PyArrow record batch reader.
- Keep core Arrow APIs importable without NumPy; NumPy-dependent tail analytics now report how to install the optional extra.
- **Strict Node-ID Embedding Alignment Across Ingestion & Serving (`event_jepa_cube/embedding_artifact.py`, `twin_api.py`, `exploit_twin.py`, `code_ingestion.py`, `jcube_bridge.py`)**: Replaced silent positional truncation with exact `node_id` vocabulary validation and gather, rejecting duplicate, missing, extra, or invalid identities across reordered keyed Arrow artifacts (`b093ea9`).
- **Arrow C Data Interface Ownership & Ragged Batch Slicing (`rust/src/c_data.rs`, `rust/src/edges.rs`, `event_jepa_cube/arrow_bridge.py`)**: Declared explicit raw-pointer caller contracts ensuring Arrow C arrays move out of callers exactly once on early rejection, and rebased visible ragged list offsets with reader-limit enforcement (`b1f7542`).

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

[Unreleased]: https://github.com/josaum/jcube/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/josaum/jcube/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/josaum/jcube/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/josaum/jcube/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/josaum/jcube/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/josaum/jcube/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/josaum/jcube/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/josaum/jcube/compare/v0.4.4...v0.5.0
[0.4.4]: https://github.com/josaum/jcube/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/josaum/jcube/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/josaum/jcube/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/josaum/jcube/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/josaum/jcube/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/josaum/jcube/releases/tag/v0.3.0
