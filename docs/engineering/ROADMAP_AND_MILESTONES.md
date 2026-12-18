# Roadmap, Architecture Evolution & Major Milestones — JCube (`event-jepa-cube`)

**Status:** Living Timeline & Milestone Charter Ledger
**Snapshot Anchor:** `2026-12-18` · Current Release `v0.8.0`
**Related Docs:** [Project Charter](CHARTER.md) · [Invariants](INVARIANTS.md) · [Tech Debt](TECH_DEBT.md) · [Changelog](../../CHANGELOG.md)

---

## 1. Verified Historical Releases & Git Tags

Every release date, tag type, and commit SHA below is verified against live git history and [`CHANGELOG.md`](../../CHANGELOG.md):

| Release | Tag Type | Exact Verified Date(s) | Git Tag / Commit SHA(s) | Verified Scope & Primary Artifacts |
| :--- | :--- | :--- | :--- | :--- |
| **V0 (Initial Stub)** | Untagged pre-release | `2025-01-28` → `2025-05-26` | `7785398` → `d8ae08f` | Initial repository & minimal ~120 LOC stdlib stub ([`PROJECT_ASSESSMENT.md`](../PROJECT_ASSESSMENT.md)) |
| **`v0.1.0`** | Untagged (`CHANGELOG.md`) | `2026-03-14` | `f7d430c`..`959a1e2` (PR #2) | `pyproject.toml`, `EventJEPA`, `EmbeddingCube`, `SIGReg`/`WeakSIGReg`/`RDMReg`, CI & unit tests ([`PLAN.md`](../PLAN.md)) |
| **V1–V6.2 TKG Era** | Iterative commits | `2026-03-16` → `2026-03-30` | `78ee248` → `075bb7c` | DuckDB/Mycelia/Flight (`78ee248`–`7c6d682`), V-JEPA 2.1 (`e2de8d0`), Digital Twin & Modal GPU (`4439c58`), V2 (`574bffc`), TKG 17.4M/165M (`8036340`), `source_db/` scoping (`8a379fd`), V4 (`f83bc87`), V5 GraphGPS+VICReg+8-loss (`f4b4780`, postmortem `fed6a9a`), V6 Dense Temporal JEPA (`69f27f1`), V6.2 checkpoint/DDP recovery (`075bb7c`) |
| **`v0.2.0`** | Untagged (`CHANGELOG.md`) | `2026-07-24` (merged `2026-09-26`) | `eed8a7a` | BiJEPA `NormReg`, `BiJEPATrainer`, `make_sliding_windows`, [`docs/SOTA_2026.md`](../SOTA_2026.md) |
| **`v0.2.1`** | Untagged (`CHANGELOG.md`) | `2026-07-25` (merged `2026-09-26`) | `eed8a7a` | V6.3 Pre-flight: real DDP sync, live TGN grads, sparse node emb grads, JSON checkpoint pointer, deterministic `NUMERIC_PRIORITY`, `same_entity` lookahead, `--action smoke` ([`V63_PREFLIGHT.md`](../V63_PREFLIGHT.md)) |
| **`v0.3.0`** | Lightweight tag (`v0.3.0`) | CHANGELOG: `2026-07-26` · Sync commit: `2026-09-26` · Tag created: `2026-12-09` | Tag `efac11c` *(sovereign sync `eed8a7a`)* | Sovereign local training (`train_local.py`, `deploy/k8s-gpu-job.yaml`, [`CLUSTER_TRAINING.md`](../CLUSTER_TRAINING.md)), followed prior to `v0.4.0` by `SACReg`/`SubSIGReg` (`dabbd67`), PyArrow+DuckDB 2.0 + Python 3.11 (`18992c3`–`67fd685`), first Rust Arrow IPC engine (`cc8628f`, `2026-11-03`), V7 typed temporal link & L4 fused hash (`19e0309`–`b5dd621`), HyperPlatonic POT-JEPA & Streaming EVT (`8fb0a3e`–`5ec6e3a`), and TailFlow/Lean 4 proofs (`852311f`–`327b62c`) |
| **`v0.4.0`** | Lightweight tag (`v0.4.0`) | `2026-12-09` | `fbffac3` (PR #14) | TailFlow, HyperTailFlow, Lean 4 `v4.36.0` formal proofs (`0 sorry`), Arrow-first DB connectors + ODBC fallback, 7-tier Databricks integration, sklearn-style DX, Zenodo PDF/A (`10.5281/zenodo.24993685`), docs hub & AI discovery (`llms.txt`, `.well-known/`) |
| **`v0.4.1`** | Lightweight tag (`v0.4.1`) | `2026-12-11` | `29778eb` | Multi-target precompiled native wheels (`macos-arm64/x86_64`, `linux-x86_64/arm64`, `win-amd64`) bundling `libjcube_arrow_ipc` |
| **`v0.4.2`** | Lightweight tag (`v0.4.2`) | `2026-12-11` | `6fde9cc` | Pure-Rust `tail_analytics` & zero-shot correlated `tail_flow` (`2.61M rows/sec`, zero `torch`), 100% lazy PEP 562 PyTorch exports, negative-$\xi$/small-sample guards, Atlas 1P/3P harness |
| **`v0.4.3`** | Lightweight tag (`v0.4.3`) | `2026-12-11` | `766d889` | Strict monotonic tail exceedance count guard in `tail_profile()` and `tail_profile_native()` (`INV-004`) |
| **`v0.4.4`** | Lightweight tag (`v0.4.4`) | `2026-12-11` | `135396b` | Full Arrow Date, Timestamp, Binary, and Decimal parity in `column_signature` & `table_column_signatures` |
| **`v0.5.0`** | Lightweight tag (`v0.5.0`) | `2026-12-11` | `86f3cbf` | Pure-Rust TBox+ABox Ontology Engine (`rust/src/ontology.rs`, `event_jepa_cube/ontology.py`) + zero-copy Arrow C Data Interface & Rayon batch signatures (`rust/src/c_data.rs`) |
| **`v0.5.1`** | **Annotated tag** (`v0.5.1`) | `2026-12-11` | Tag `94cbcac` → `f08b1de` *(CI/docs sync `8710ccc`, `2c8c834`)* | Pure-Rust Arrow IPC edge discovery, `level_split_native`, `detect_placeholders_native`, `inherited_walk_native` (`rust/src/edges.rs`); `macos-15` wheel CI migration |
| **`v0.6.0`** | **Annotated tag** (`v0.6.0`) | `2026-12-14` | Tag `v0.6.0` (`353805b`) | Pure-Rust CPU graph learning (`train_graph`, `jcube-fit`), native zero-`torch` `HyperTailFlow`, strict `node_id` alignment & pickle-free `.pt` reader, scoped ADBC / catalog streams, ADR-0001 ecosystem contract, and 3-tier Antigravity Engineering OS |
| **`v0.7.0`** | **Annotated tag** (`v0.7.0`) | `2026-12-15` | `a7ebe38` (PR #24 `fb0ded3` + PR #25) | Zero-`torch` Vocabulary-Metric latent distillation & Theorem 6 trust-region scaling, pure-Rust `jcube_distill_*` C-ABI kernels (`3.7×–5.7×` Batch-1 speedup), 15 Lean 4 theorems + automated Lean CI (`TD-005`), Preprint v2 PDF/A-2b, and `TD-001`–`TD-008` debt paydown (`py311`, 9 promoted modules, `tests/conftest.py` + strict markers + CI coverage, 9-manifest sync gate) |
| **`v0.7.1`** | **Annotated tag** (`v0.7.1`) | `2026-12-16` | Tag `b700422` (PR #26 `ddffc09` + PR #27) | Genuine `manylinux_2_17` Linux wheels via `cargo-zigbuild` (`.2.17`), pure-Python ELF64 (`GLIBC <= 2.17` & PEP 599 `DT_NEEDED`) / Mach-O64 / PE32+ / `INV-011` wheel & sdist verifier (`scripts/build_wheels.py`, `tests/test_build_wheels.py`), CentOS 7 `manylinux2014` container `dlopen` smoke tests, automated GitHub Release workflow, always-`stable` Rust (`ADR-0002`), and PR #26 Lean lexer / version-anchor / torch-marker hardenings |
| **`v0.7.2`** | **Annotated tag** (`v0.7.2`) | `2026-12-16` | PR #28 (`e61d50e`), PR #29 (`8add968`), PR #30 (`5b0b47d`), PR #31 | Burst-SPOT streaming EVT (`HYP-012`), pure-Rust `jcube_rolling_evt_calibrate` (`823k ev/s`, `45.8×` faster than Python) & Smith (1985) GPD boundary-pole fix, pure-Rust `RelationEncoder` & `decision::DecisionAudit` (`rust/src/composition.rs`, `rust/src/decision.rs`) for `atlas-discovery`, and Arrow `=60.1.0` ecosystem alignment (`Y-009`) |
| **`v0.8.0`** | **Release cut** (`v0.8.0`) | `2026-12-18` | `chore/v0.8.0-debt-paydown` | Universal zero-hardcoding multi-DB graph materializer (`Y-012`), Taleb SCFT Pareto/Lognormal/Student-$t$ density triad, zero-`torch`/zero-Pillow pure-Python JPEG/GIF/PNG/BMP pixel decoders, full Platonic PRH (`arXiv:2610.39302v1`) suite + pair-free Memoli-FLB/GW + multi-view encoders + Lean 4 `TailFlow.Platonic` (`0 sorry`, 29 live audited theorems, `Y-013`, `HYP-014`), interactive zero-`torch` visual workbench & tutorial, `TD-001`/`TD-009`/`TD-010`/`TD-012` debt paydown (`0` open debt), and `HYP-013` 3-hospital causal benchmark |

> **Transparency Note on `v0.3.0` Dates:** [`CHANGELOG.md`](../../CHANGELOG.md) dates `[0.3.0]` at `2026-07-26` (when sovereign local training was authored) and those commits were merged in `eed8a7a` on `2026-09-26`, whereas the lightweight git tag `v0.3.0` was created retroactively on `2026-12-09` at `efac11c` immediately prior to cutting `v0.4.0`. Starting with `v0.5.1`, all releases use SemVer 2.0.0 **annotated** git tags (`git tag -a vX.Y.Z -m "..."`).

---

## 2. Five-Era Architecture Evolution Narrative

1. **Era 1 — Minimal Stub → Core JEPA Foundation (`V0` / `v0.1.0`, Jan 2025 – Mar 2026):**
   Transitioned from a ~120 LOC stdlib prototype ([`PROJECT_ASSESSMENT.md`](../PROJECT_ASSESSMENT.md)) to a tested Python package ([`PLAN.md`](../PLAN.md)) featuring hierarchical temporal `EventJEPA`, `EmbeddingCube`, extension registries, and LeJEPA/Rectified-LpJEPA regularizers (`SIGReg`, `WeakSIGReg`, `RDMReg`).
2. **Era 2 — Hospital Temporal Knowledge Graphs (`V1` → `V4` → `V5` → `V6/V6.3`, Mar – Sep 2026):**
   Scaled to 17.4M→35.2M nodes and 165M edges on multi-hospital EHR warehouses (`8036340`, `8a379fd` `source_db/` scoping). [`V5_POSTMORTEM.md`](../V5_POSTMORTEM.md) demonstrated strong BGE-M3 ontology anchors (+38% anomaly top-z, `0.920` semantic search) while proving that auxiliary graph-reconstruction losses (`edge_type_pred`, `link_pred`) conflict with temporal prediction and VICReg variance hinges spike 6× on frozen anchors (`LL-001`, `LL-002`). `V6`/`V6.3` ([`V63_PREFLIGHT.md`](../V63_PREFLIGHT.md)) simplified to a 2-loss objective (dense temporal lookahead + `Weak-SIGReg`), added xVal numeric encoding, fixed 11 silent GPU/DDP/determinism bugs (`LL-004`), and decoupled from Modal via `train_local.py` (`v0.3.0`).
3. **Era 3 — V7 Typed Temporal Link & Arrow-First Rust Setup (`V7`, Oct – Nov 2026):**
   Standardized on PyArrow + DuckDB 2.0 (`18992c3`, `9476fbd`) and introduced the first pure-Rust Arrow IPC crate (`cc8628f`, `2026-11-03`). In November 2026 (`v7-design.md`, `v7-log.md`, `v7-quality.md`), `V7` tested constant-memory hash-codebook LeJEPA, transparently withdrew the edge-blind alignment+SIGReg objective when link AUC stayed near chance (`0.524–0.527`, `HYP-003`), caught an empty-history shortcut failure on a 20,550-node synthetic graph (`AUC 0.0204`), and pivoted to masked-edge completion with held-out type-matched negatives (`HYP-004`, `LL-005`) plus Rust setup kernels and fused CUDA hash lookups (`dddd42e`–`b5dd621`).
4. **Era 4 — Heavy-Tailed Flows, Lean 4 Proofs & Pure-Rust Runtime (`v0.4.0` – `v0.5.1`, Dec 8–11, 2026):**
   Broadened into unified heavy-tailed tabular density estimation, classification, forecasting, and EVT anomaly detection via `HyperPlatonicEncoder`, `TailFlow`, and `HyperTailFlow` — machine-verified from first principles in Lean 4 `v4.36.0` (`0 sorry`, `INV-001`). Paired with Arrow-first DB & 7-tier Databricks connectors (`v0.4.0`), precompiled 5-platform `py3-none-<platform>` native wheels (`v0.4.1`), 100% lazy zero-`torch` exports + pure-Rust tail/EVT/TailFlow (`2.61M rows/sec`, `v0.4.2`–`v0.4.4`), pure-Rust TBox+ABox Ontology Engine & Arrow C Data Interface (`v0.5.0`), and Arrow IPC edge discovery/inheritance kernels (`v0.5.1`).
5. **Era 5 — Pure-Rust CPU Graph Learning, Latent Distillation v2 & Antigravity Engineering OS (`v0.6.0` – `v0.7.2`, Dec 12–16, 2026+):**
   `v0.6.0` (`353805b`) promoted CPU graph embedding training (`train_graph`, standalone `jcube-fit`), native `HyperTailFlow`, strict `node_id` vocabulary alignment (`embedding_artifact.py`), pickle-free legacy checkpoint loading (`legacy_checkpoint.py`), and the 3-tier Antigravity Engineering Operating System ([ADR-0000](../adr/0000-use-madr-and-engineering-os.md), [ADR-0001](../adr/0001-ecosystem-integration-jcube-atlas-leio-leanbc.md)). `v0.7.0` added zero-`torch` Vocabulary-Metric latent distillation, pure-Rust `jcube_distill_*` C-ABI kernels, 15 mechanized Lean 4 theorems + automated Lean CI (`TD-005`), Preprint v2 PDF/A-2b, and the `TD-001`–`TD-008` debt paydown.

---

## 3. Upcoming Milestone Charters

### Milestone `v0.6.0` — Native Rust CPU Graph Learning & Antigravity Engineering OS *(Shipped `2026-12-14`)*

- **Objective:** Cut a cohesive, verified `v0.6.0` minor release shipping (a) pure-Rust CPU graph learning (`rust/src/learning.rs`, `jcube-fit`, `native_learning.py`, native `HyperTailFlow`), (b) strict `node_id` embedding alignment & pickle-free legacy checkpoint loading (`embedding_artifact.py`, `legacy_checkpoint.py`), (c) bounded Arrow batch loading & C Data Interface ownership hardening, and (d) the complete 3-tier Antigravity Engineering Operating System (`.agents/` + `docs/{engineering,adr,research}/`).
- **Explicit Non-Goals:**
  - Do NOT refactor or remove the 12 legacy excluded GPU modules (`TD-001` — scheduled for `v0.7.0`).
  - Do NOT add Lean 4 CI caching infrastructure yet (`TD-005` — scheduled for `v0.7.0`).
  - Do NOT break any existing Python/Rust/Lean public API or pre-existing `docs/*.md` path (`Y-005`).
- **Dependencies:**
  - Post-`v0.5.1` commits `a1dd264`, `b093ea9`, `b1f7542` already landed on `main`.
  - Antigravity Engineering OS milestones M1–M5 (rules, skills, agents, hooks/validators, living docs, E2E Tiers 1–5 — `380/380` passed) verified on `2026-12-13`.
- **Top Risks & Mitigations:**
  1. *Manifest version drift across 8+ files (`TD-002`, `TD-008`):* Mitigate via explicit Release Readiness Gate audit ([Section 4](#4-release-readiness-gate-mandatory-pre-tag-checklist)) and fixing `README.md:785` before tagging.
  2. *Customization schema/budget regressions across Antigravity surfaces:* Mitigate via `python3 .agents/scripts/validate_customizations.py --strict` and opaque-box E2E tests (`tests/e2e_antigravity/`).
- **Binary Verifiable Exit Criteria (Definition of Done):**
  - [x] `python3 .agents/scripts/validate_customizations.py --strict` exits `0`.
  - [x] `ruff check .` and `ruff format --check .` exit `0`.
  - [x] `mypy event_jepa_cube/ --ignore-missing-imports` exits `0`.
  - [x] `cargo fmt --manifest-path rust/Cargo.toml -- --check`, `cargo test --manifest-path rust/Cargo.toml --locked`, and `cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings` all exit `0`.
  - [x] `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` passes 100% (including zero-`torch` guards `INV-002` and alignment tests `INV-005`).
  - [x] [`CHANGELOG.md`](../../CHANGELOG.md) `[0.6.0]` finalized, manifests synced (`pyproject.toml`, `__init__.py`, `CITATION.cff`, `.well-known/agent-card.json`), and annotated tag `v0.6.0` created (`353805b`).

---

### Milestone `v0.7.0` — Latent Distillation v2, Technical Debt Paydown, CI Hardening & Lean/Coverage Gates *(Shipped `2026-12-15`; Patches `v0.7.1` & `v0.7.2` `2026-12-16`)*

- **Objective:** Ship Sedenion Latent Distillation v2 (zero-`torch` Expected-Teacher-Fisher & Theorem 6 trust-region, pure-Rust `jcube_distill_*`, 15 Lean 4 theorems, Preprint v2 PDF/A-2b) and systematically retire accumulated engineering debt (`TD-001` through `TD-008`) to tighten mechanical enforcement across Python, Rust, Lean 4, and release automation.
- **Explicit Non-Goals:**
  - Do NOT launch paid multi-GPU hospital training runs (`TD-009`, `TD-010` — scheduled for `v0.8.0+`).
  - Do NOT introduce PyO3 or PyTorch runtime dependencies (`INV-002`, `INV-003`).
- **Dependencies:** `v0.6.0` tagged (`353805b`) and PR #24 (`fb0ded3`) merged with `4/4` green CI.
- **Top Risks & Mitigations:**
  1. *Mathlib CI cache misses causing slow Lean jobs (`TD-005`):* Mitigated by path-filtering `.github/workflows/lean.yml` to `lean/**` and caching `.lake/` via `leanprover/lean-action@v1`.
  2. *Breaking historical V5/V6 scripts when paying down `TD-001`:* Mitigated by promoting 9 actively maintained modules cleanly under `ruff`/`mypy` while retaining the 3 retired V1/V5/Modal runners with explicit `v0.8.0` archival disposition.
- **Binary Verifiable Exit Criteria (Definition of Done):**
  - [x] `TD-003` & `TD-004` closed: `ruff target-version = "py311"`, 0 unused `mypy` override notes.
  - [x] `TD-002` & `TD-008` closed: Rust crate version policy codified (`Y-008`, `env!("CARGO_PKG_VERSION")` in `lib.rs`) and automated 9-manifest release-sync check added to `validate_customizations.py --strict` + CI `lint`.
  - [x] `TD-005` closed: Lean 4 `lake build` + zero-`sorry` + 18-theorem `#print axioms` audit (`scripts/audit_lean_proofs.py`) automated in `.github/workflows/lean.yml`.
  - [x] `TD-006` closed: 4 tracked LaTeX build artifacts (`.aux/.log/.out/.toc`) removed from git index.
  - [x] `TD-007` closed: `tests/conftest.py` added, `--strict-markers` registered (`unit`, `native`, `torch`, `invariant`, `slow`), and CI coverage reporting enabled.
  - [x] `TD-001` reduced 75% (`12 → 3`): 9 active modules promoted under `ruff` + `mypy` (`60/63` package source files checked, fixing a real `NameError` in `verify_v62_epoch1.py`), with explicit `v0.8.0` archival disposition for the 3 retired V1/V5/Modal runners.

---

### Milestone `v0.8.0` — Universal Multi-DB Stack, Platonic PRH + Lean 4 Proofs, Causal Probes & Zero Open Debt *(Ready for Tagging `2026-12-18`)*

- **Objective:** Close the remaining causal hospital-probe gap (`TD-009`), wire `SharedGraphStore` into multi-rank DDP loading while codifying the pure-Rust `jcube-fit` vs. GPU DDP scale boundary (`TD-010`, `Y-011`), retire historical V1/V5/Modal runners (`TD-001`, `Y-010`), align `TailFlow` rolling EVT defaults (`TD-012`, `Y-010`), and verify burst-SPOT streaming EVT (`HYP-012`).
- **Explicit Non-Goals:**
  - Do NOT claim clinical/billing deployment readiness without admission-time truncated embeddings (`INV-007`, `TD-009`).
- **Dependencies:** `v0.7.2` published; local hospital DuckDB warehouse verified for causal truncation benchmark (`HYP-013`).
- **Top Risks & Mitigations:**
  1. *Metric drop after removing post-admission probe leakage (`TD-009`):* Expected and healthy — empirically quantified across 3 hospitals (`+10.2pp` to `+21.3pp` extreme-LOS AUC leakage gap) and logged honestly in [`HYPOTHESES_AND_DISCOVERIES.md`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-013) (`docs/benchmarks/admission-truncated-hospital-probe.json`).
  2. *Ring-buffer contamination on sustained anomaly plateaus (`HYP-007`):* Mitigated via `HYP-012` burst-SPOT + pure-Rust `jcube_rolling_evt_calibrate`.
- **Binary Verifiable Exit Criteria (Definition of Done):**
  - [x] `TD-001` closed: V6 local `--action materialize` routed to `train_local.materialize_local`, retired V1/V5/Modal runners (`modal_gpu.py`, `scale_pipeline.py`, `scale_pipeline_v5.py`) removed under Expand-and-Contract (`Y-010`), and `63/63` (`100%`) package modules enforced under `ruff` + `mypy`.
  - [x] `Y-012` universal polish: Zero-hardcoding multi-database/multi-domain `universal_materialize.py` (`discover_database_schema`, `materialize_database_graph`), universal `parse_node_id`, `DatabaseConnector` schema/constraint introspection, and generalized `DigitalTwin` / `Materializer` / `EntityGraph` / `jcube_bridge` / `twin_api` / `exploit_twin` / `evaluation.evaluate_temporal_probe` / catalog-less `train_local.py` verified across SQLite, DuckDB multi-schema, in-memory Arrow, Parquet/CSV, and generic DB-API 2.0 (`tests/test_universal_domain_agnostic.py`).
  - [x] `Y-013` Platonic PRH, media decoders, SCFT density & Lean 4 formalization: Pure-Python JPEG/GIF/PNG/BMP pixel decoders (`media_embeddings.py`), full zero-`torch` `arXiv:2610.39302v1` suite (`platonic.py`: Spectral JEPA, Procrustes `Q`, Memoli-FLB + annealed GW `align_without_pairs`, `foscttm`, §5.1 noise-matched transfer, multi-view media/graph encoders), lazy-`torch` `good_view_lejepa_loss` (`25.9×` per-step MPS fix), Taleb SCFT Pareto/Lognormal/Student-$t$ density triad & live visual workbench (`examples/visual_workbench.py`, `docs/capabilities-tutorial.html`), Lean 4 `TailFlow.Platonic` (`0 sorry`, 29 live audited theorems in `scripts/audit_lean_proofs.py`), and `HYP-014` real Flickr30k + AdventureWorks empirical receipt (`docs/benchmarks/hyp014-flickr30k-platonic-jepa.json`).
  - [x] `TD-012` closed: `TailFlow.fit_evt()` and `TailFlow.score_sequence_anomalies()` defaults flipped to `exclude_anomalies=False` (`Y-010`), matching `StreamingEVTDetector` / `rolling_evt_calibrate_*`, with regression tests and `**Breaking:**` migration notes.
  - [x] `TD-009` closed: Admission-time truncated 3-hospital probe benchmark (`24,957` finalized admissions, `2,000` paired bootstrap draws, billing-date-gated prior glosa, zero-leakage `truncate_graph_at_cutoffs(..., scope_col="scope_id")`) executed and recorded with 95% CIs in [`HYP-013`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-013) and [`docs/benchmarks/admission-truncated-hospital-probe.json`](../benchmarks/admission-truncated-hospital-probe.json).
  - [x] `TD-010` closed: Zero-copy Arrow IPC `SharedGraphStore` (with Arrow IPC `_nodes.arrow` vocab, read-only worker mmaps, global-rank multi-node safety, and exception-safe teardown) wired into `V6Trainer._load_graph` DDP + `train_local.py` (verified by `TestSharedGraphStoreDDP`), and CPU (`jcube-fit` ≤ `32M/dim` nodes) vs. GPU DDP (`V6Trainer`) boundary codified in [`Y-011`](../adr/DECISION_LOG.md#y-011).
  - [x] SPOT anomaly-exclusion spike recorded in [`HYPOTHESES_AND_DISCOVERIES.md`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-012) with synthetic 4-regime stress, SMD 6-machine dev + 22-machine held-out (`556,450` events) metrics ([`docs/benchmarks/hyp012-burst-spot-smd28.json`](../benchmarks/hyp012-burst-spot-smd28.json)), opt-in `burst_spot` Python presets, and pure-Rust `jcube_rolling_evt_calibrate` (`823k ev/s`, `45.8×` faster than Python).

---

## 4. Release Readiness Gate (Mandatory Pre-Tag Checklist)

Before running `git tag -a vX.Y.Z -m "Release vX.Y.Z"`:

1. **Invariants Green (`INV-001`–`INV-015`):**
   - `ruff check . && ruff format --check .` exits `0`
   - `mypy event_jepa_cube/ --ignore-missing-imports` exits `0`
   - `cargo fmt --manifest-path rust/Cargo.toml -- --check` exits `0`
   - `cargo test --manifest-path rust/Cargo.toml --locked` passes 100%
   - `cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings` exits `0`
   - `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` passes 100%
   - If `lean/` changed: `cd lean && lake build` exits `0` with `0 sorry` / `0 admit`
   - `python3 .agents/scripts/validate_customizations.py --strict` exits `0`
2. **Metadata & Changelog Sync:**
   - Version updated consistently across all 9 canonical manifests (`pyproject.toml`, `event_jepa_cube/__init__.py`, `CITATION.cff`, `.well-known/agent-card.json`, `docs/README.md`, `docs/engineering/CHARTER.md`, `llms.txt`, `.well-known/llms.txt`, and `rust/Cargo.toml` ↔ `rust/src/lib.rs` per `Y-008`) — enforced automatically via `validate_customizations.py --strict`.
   - [`CHANGELOG.md`](../../CHANGELOG.md) `[Unreleased]` promoted to `## [X.Y.Z] - YYYY-MM-DD` with human-curated Keep a Changelog 2.0.0 bullets and updated bottom comparison links.
3. **Governance Audit:**
   - [`TECH_DEBT.md`](TECH_DEBT.md) reviewed for triggered repayments.
   - [`SESSION_LOG.md`](SESSION_LOG.md) updated with final release verification outputs.
   - Packaging boundary verified (`INV-011`): wheel contains only `event_jepa_cube*` + native shared library (no `reports/`, no `.agents/`).
