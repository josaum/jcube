# Technical Debt Register — JCube (`event-jepa-cube`)

**Point-in-Time Snapshot:** `As of 2026-12-30` · `v0.9.0` (**`TD-001`–`TD-012` Repaid · `1` Open: `TD-013`**)
**Status:** Living Register — Reviewed at Every Milestone Boundary

---

## 1. Classification Framework & Policies

### Martin Fowler's Technical Debt Quadrant

Every chosen or discovered debt item is classified honestly on Fowler's 2×2 matrix so maintenance priorities reflect root causes rather than blame:

| | **Reckless** | **Prudent** |
| :--- | :--- | :--- |
| **Deliberate** | *"We don't have time for design."* (Avoid — block in Self-Critic gate) | *"We must ship now and deal with consequences."* (Acceptable when explicitly logged here with a Repayment Trigger) |
| **Inadvertent** | *"What's layering?"* (Root-cause into [`LESSONS_LEARNED.md`](LESSONS_LEARNED.md) and graduate into rules/tests) | *"Now we know how we should have done it."* (Expected byproduct of real-world learning; schedule paydown) |

### Operating Policies

1. **Inline Code Tagging (`TODO(TD-NNN)`):** Any new `TODO`, `FIXME`, `pytest.skip`, `noqa`, or `# type: ignore` introduced for a deferred fix MUST reference an active entry in this file as `TODO(TD-NNN): <concise reason>`. Unlinked `TODO`s are forbidden in new code.
2. **No Silent Accumulation:** Every entry MUST carry all **8 mandatory fields**: `ID & Status`, `Date & Commit/Ref`, `Fowler Quadrant`, `Context & Rationale`, `Affected Files / Modules`, `Ongoing Cost ("Interest")`, `Repayment Trigger`, and `Owner & Target Milestone`.
3. **Milestone-Boundary Review:** Before cutting any minor/major release (see [Release Readiness Gate](ROADMAP_AND_MILESTONES.md#4-release-readiness-gate-mandatory-pre-tag-checklist)), review every `Open` `TD-NNN` item, pay down triggered items, or explicitly re-affirm their target milestone with updated rationale.

---

## 2. Active Technical Debt Summary (`TD-001`–`TD-013`)

| ID | Status | Fowler Quadrant | Summary | Target Milestone |
| :--- | :--- | :--- | :--- | :--- |
| [`TD-001`](#td-001) | **Repaid (`v0.8.0` prep)** | Deliberate & Prudent | All 3 retired V1/V5/Modal GPU runners removed, `scale_pipeline_v6.py --action materialize` routed to `train_local.materialize_local`, and `pyproject.toml` per-module exclusions eliminated (`60/60` checked) | `v0.8.0` (Done) |
| [`TD-002`](#td-002) | **Repaid (`v0.7.0`)** | Deliberate & Prudent | Rust crate `0.3.0` independent ABI v1 versioning codified via `Y-008` + `env!("CARGO_PKG_VERSION")` | `v0.7.0` (Done) |
| [`TD-003`](#td-003) | **Repaid (`v0.7.0`)** | Inadvertent & Prudent | `ruff` upgraded from `py39` to `target-version = "py311"` across all 201 formatted files | `v0.7.0` (Done) |
| [`TD-004`](#td-004) | **Repaid (`v0.7.0`)** | Inadvertent & Prudent | Pruned unused `mypy` override patterns (`mycelia.flight.contracts`, `sklearn`; retained `lightgbm` for promoted `run_probe_hospital.py`) | `v0.7.0` (Done) |
| [`TD-005`](#td-005) | **Repaid (`v0.7.0`)** | Deliberate & Prudent | Lean 4 `lake build` + 18-theorem axiom audit automated in `.github/workflows/lean.yml` | `v0.7.0` (Done) |
| [`TD-006`](#td-006) | **Repaid (`v0.7.0`)** | Inadvertent & Reckless → Repaid | 4 tracked LaTeX build byproducts (`.aux/.log/.out/.toc`) removed from git index in `reports/` | `v0.7.0` (Done) |
| [`TD-007`](#td-007) | **Repaid (`v0.7.0`)** | Deliberate & Prudent | Added `tests/conftest.py`, `--strict-markers`, automatic marker routing, and CI coverage reporting | `v0.7.0` (Done) |
| [`TD-008`](#td-008) | **Repaid (`v0.7.0`)** | Deliberate & Prudent | Automated 9-manifest version sync in `validate_customizations.py --strict` + CI `lint` & fixed stale docs | `v0.7.0` (Done) |
| [`TD-009`](#td-009) | **Repaid (`v0.8.0` prep)** | Deliberate & Prudent | Added zero-`torch` `truncate_graph_at_cutoffs` (`scope_col` + `POST_ADMISSION_LEAK_PREDICATES`) & `chronological_entity_split`, upgraded `run_probe_hospital.py`, and executed 3-hospital causal benchmark with 95% CIs (`HYP-013`) | `v0.8.0` (Done) |
| [`TD-010`](#td-010) | **Repaid (`v0.8.0` prep)** | Deliberate & Prudent | Wired zero-copy Arrow IPC `SharedGraphStore` publish/read-only attach (`_nodes.arrow`, multi-node global rank, exception-safe teardown) into `V6Trainer._load_graph` DDP & `train_local.py`, finalizing `SharedGraphStore` vs `jcube-fit` scale boundary (`Y-011`) | `v0.8.0` (Done) |
| [`TD-011`](#td-011) | **Repaid (`v0.7.1`)** | Deliberate & Prudent | Linux wheels now compile via `cargo-zigbuild` (`.2.17`), verified by pure-Python ELF `GLIBC<=2.17` audit & CentOS 7 container `dlopen` smoke tests | `v0.7.1` (Done) |
| [`TD-012`](#td-012) | **Repaid (`v0.8.0` prep)** | Deliberate & Prudent | `TailFlow.fit_evt` and `TailFlow.score_sequence_anomalies` defaults flipped to `exclude_anomalies=False` (matching `StreamingEVTDetector` / `rolling_evt_calibrate_*`) with explicit `HYP-012` migration notes & regression tests | `v0.8.0` (Done) |
| [`TD-013`](#td-013) | **Open** | Deliberate & Prudent | Arrow Rust crate pin split (`jcube-arrow-ipc` `arrow-* = "=60.1.0"` vs sibling `olaya-core` `arrow = "=58.3.0"`) prevents direct in-process Rust Cargo linking; interop currently crosses Python/process boundary via Arrow IPC wire (`olaya-align-v1`) | `v0.10.0` |

---

## 3. Detailed Technical Debt Ledger (8 Mandatory Fields Each)

### `TD-001`

- **ID & Status:** `TD-001` — `Repaid (2026-12-17, v0.8.0 prep)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (reduced `12 → 3` in `v0.7.0`; fully repaid `2026-12-17` via [`Y-010`](../adr/DECISION_LOG.md#y-010))
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Originally 12 legacy GPU, Modal, and probe scripts were excluded from `ruff` and `mypy`. In `v0.7.0`, 9 actively maintained modules were promoted into full `ruff` (`py311`) + `mypy` enforcement. In `v0.8.0` prep, `event_jepa_cube/scale_pipeline_v6.py` (`--action materialize`) was routed to the typed local V6 materializer `event_jepa_cube.train_local.materialize_local` (emitting `numeric_value` + `ontology_nodes.parquet`, covered by `TestLocalMaterializeCli`), the 3 superseded runners (`modal_gpu.py`, `scale_pipeline.py`, `scale_pipeline_v5.py`) were removed under Expand-and-Contract (historical sources remain tagged at `v0.7.2`), and all per-module `ruff`/`mypy` exclusions were deleted from `pyproject.toml`.
- **Affected Files / Modules:** [`pyproject.toml`](../../pyproject.toml) (`extend-exclude` & `mypy.exclude`), [`event_jepa_cube/scale_pipeline_v6.py`](../../event_jepa_cube/scale_pipeline_v6.py), [`tests/test_scale_pipeline_v6.py`](../../tests/test_scale_pipeline_v6.py), and removed runners `event_jepa_cube/{modal_gpu,scale_pipeline,scale_pipeline_v5}.py`.
- **Ongoing Cost ("Interest"):** Zero — 100% (`60/60`) of `event_jepa_cube/*.py` modules are checked under strict `ruff` (`py311`) + `mypy` (`disallow_untyped_defs = true`) with zero retired Modal/V1/V5 wheel footprint (`INV-009`, `INV-011`).
- **Repayment Trigger:** Satisfied in `v0.8.0` prep (`2026-12-17`).
- **Owner & Target Milestone:** `@josaum` · `v0.8.0` (Repaid)

---

### `TD-002`

- **ID & Status:** `TD-002` — `Repaid (2026-12-15, v0.7.0)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (repaid `2026-12-15` via [`Y-008`](../adr/DECISION_LOG.md#y-008) + `v0.7.0`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** The Rust crate `jcube-arrow-ipc` stayed pinned at `0.3.0` while Python moved through `v0.4.0`–`v0.7.0` because its C ABI contract remained backwards-compatible (`jcube_graph_abi_version() == 1`) and `tests/test_arrow_ipc.py:30` asserts `info["rust_version"] == "0.3.0"`. Formally codified independent crate versioning in [`Y-008`](../adr/DECISION_LOG.md#y-008), derived `VERSION_CSTR` directly from `env!("CARGO_PKG_VERSION")` in `rust/src/lib.rs`, and enforced `Cargo.toml` ↔ `lib.rs` consistency in `.agents/scripts/validate_customizations.py`.
- **Affected Files / Modules:** [`rust/Cargo.toml`](../../rust/Cargo.toml), [`rust/src/lib.rs`](../../rust/src/lib.rs), [`docs/adr/DECISION_LOG.md`](../adr/DECISION_LOG.md) (`Y-008`), [`.agents/scripts/validate_customizations.py`](../../.agents/scripts/validate_customizations.py), `tests/test_arrow_ipc.py`.
- **Ongoing Cost ("Interest"):** Zero — independent crate semver (`0.3.0`, ABI `1`) is now documented, intentional, and mechanically checked in CI.
- **Repayment Trigger:** Satisfied in `v0.7.0`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0` (Repaid)

---

### `TD-003`

- **ID & Status:** `TD-003` — `Repaid (2026-12-15, v0.7.0)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (repaid `2026-12-15` in `v0.7.0`)
- **Fowler Quadrant:** Inadvertent & Prudent
- **Context & Rationale:** Minimum Python was raised to `>=3.11` in `v0.4.0`, but `[tool.ruff] target-version = "py39"` lingered. Repaid in `v0.7.0` by bumping `target-version = "py311"`, adopting `enum.StrEnum`, `datetime.UTC`, stdlib `tomllib` import ordering, and explicit `zip(..., strict=...)` across the entire repository.
- **Affected Files / Modules:** [`pyproject.toml`](../../pyproject.toml), `event_jepa_cube/`, `tests/`, `.agents/`.
- **Ongoing Cost ("Interest"):** Zero — `ruff` enforces Python 3.11+ idioms cleanly across all 201 formatted files.
- **Repayment Trigger:** Satisfied in `v0.7.0`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0` (Repaid)

---

### `TD-004`

- **ID & Status:** `TD-004` — `Repaid (2026-12-15, v0.7.0)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (repaid `2026-12-15` in `v0.7.0`)
- **Fowler Quadrant:** Inadvertent & Prudent
- **Context & Rationale:** Unused `[[tool.mypy.overrides]]` entries (`mycelia.flight.contracts`, `sklearn`, and previously `lightgbm`) emitted config warnings under `warn_unused_configs = true`. Repaid in `v0.7.0` by pruning `mycelia.flight.contracts` and redundant `sklearn` while retaining `lightgbm` (now actively used by promoted `run_probe_hospital.py` under `TD-001`); `mypy event_jepa_cube/ --ignore-missing-imports --no-incremental` reports zero warnings across all 60 checked source files.
- **Affected Files / Modules:** [`pyproject.toml`](../../pyproject.toml).
- **Ongoing Cost ("Interest"):** Zero.
- **Repayment Trigger:** Satisfied in `v0.7.0`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0` (Repaid)

---

### `TD-005`

- **ID & Status:** `TD-005` — `Repaid (2026-12-15, v0.7.0)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (repaid `2026-12-15` in `v0.7.0`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Lean 4 formal proofs (`lean/`) previously lacked automated CI gating. Repaid in `v0.7.0` by adding path-filtered [`.github/workflows/lean.yml`](../../.github/workflows/lean.yml) (`leanprover/lean-action@v1` with Mathlib cache + `lake build`) paired with [`scripts/audit_lean_proofs.py`](../../scripts/audit_lean_proofs.py), which enforces zero `sorry`/`admit`/custom axioms and runs live `#print axioms` verification across 18 headline theorems spanning all 6 `TailFlow` modules (including zero-axiom `causal_fold_zero_lookahead` and `greedy_prefix_preserved`).
- **Affected Files / Modules:** [`.github/workflows/lean.yml`](../../.github/workflows/lean.yml), [`scripts/audit_lean_proofs.py`](../../scripts/audit_lean_proofs.py), [`lean/TailFlow/Theorems.lean`](../../lean/TailFlow/Theorems.lean), [`lean/TailFlow/LatentDistillation.lean`](../../lean/TailFlow/LatentDistillation.lean), [`docs/formal-verification.md`](../formal-verification.md).
- **Ongoing Cost ("Interest"):** Zero — `lean/**` PRs are now automatically verified by GitHub Actions with cached Mathlib builds.
- **Repayment Trigger:** Satisfied in `v0.7.0`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0` (Repaid)

---

### `TD-006`

- **ID & Status:** `TD-006` — `Repaid (2026-12-15, v0.7.0)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (repaid `2026-12-15` in `v0.7.0`)
- **Fowler Quadrant:** Inadvertent & Reckless → Repaid
- **Context & Rationale:** Early March 2026 hospital anomaly report runs had committed 4 LaTeX build byproducts (`reports/anomaly_report_2026_03.{aux,log,out,toc}`) before `.gitignore` rules were tightened. Repaid in `v0.7.0` via `git rm --cached` on all 4 build artifacts while explicitly retaining the 3 historical report PDFs outside wheels (`INV-011`).
- **Affected Files / Modules:** `reports/anomaly_report_2026_03.{aux,log,out,toc}` (untracked), [`.gitignore`](../../.gitignore).
- **Ongoing Cost ("Interest"):** Zero — no `.aux/.log/.out/.toc` LaTeX build artifacts remain tracked anywhere in git.
- **Repayment Trigger:** Satisfied in `v0.7.0`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0` (Repaid)

---

### `TD-007`

- **ID & Status:** `TD-007` — `Repaid (2026-12-15, v0.7.0)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (repaid `2026-12-15` in `v0.7.0`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** The test suite previously lacked a shared `tests/conftest.py`, registered pytest markers, and CI coverage visibility. Repaid in `v0.7.0` by adding [`tests/conftest.py`](../../tests/conftest.py) (shared `native_graph_module` fixture + automatic `unit`/`native`/`torch`/`invariant` marker routing across all 1,190+ tests), enabling `--strict-markers` in [`pyproject.toml`](../../pyproject.toml), and adding `--cov=event_jepa_cube --cov-report=term-missing:skip-covered` to CI `test (3.11)`.
- **Affected Files / Modules:** [`tests/conftest.py`](../../tests/conftest.py), [`pyproject.toml`](../../pyproject.toml), [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml).
- **Ongoing Cost ("Interest"):** Zero.
- **Repayment Trigger:** Satisfied in `v0.7.0`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0` (Repaid)

---

### `TD-008`

- **ID & Status:** `TD-008` — `Repaid (2026-12-15, v0.7.0)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (repaid `2026-12-15` in `v0.7.0`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Version numbers and CI/install prose previously drifted across manifests (e.g., stale PyTorch-in-`.[all]` prose in `README.md` and `llms-full.txt`). Repaid in `v0.7.0` by fixing `README.md` and `llms-full.txt`, expanding `.agents/scripts/validate_customizations.py` `validate_version_sync()` to check 9 canonical manifests (`pyproject.toml`, `CITATION.cff`, `__init__.py`, `.well-known/agent-card.json`, `docs/README.md`, `CHARTER.md`, `llms.txt`, `.well-known/llms.txt`, and `rust/Cargo.toml` ↔ `rust/src/lib.rs`), and wiring `validate_customizations.py --strict` directly into CI `lint`.
- **Affected Files / Modules:** [`README.md`](../../README.md), [`llms-full.txt`](../../llms-full.txt), [`.agents/scripts/validate_customizations.py`](../../.agents/scripts/validate_customizations.py), [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml).
- **Ongoing Cost ("Interest"):** Zero — multi-manifest version drift now fails CI `lint` automatically.
- **Repayment Trigger:** Satisfied in `v0.7.0`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0` (Repaid)

---

### `TD-009`

- **ID & Status:** `TD-009` — `Repaid (2026-12-17, v0.8.0 prep)`
- **Date & Commit/Ref:** `2026-07-25` · [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (`lines 30–34`); repaid `2026-12-17` via [`HYP-013`](../research/HYPOTHESES_AND_DISCOVERIES.md#hyp-013) & [`Y-011`](../adr/DECISION_LOG.md#y-011)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Historical V5/V6 hospital probes trained on full admission histories including post-admission outcomes (`LL-009`). Repaid by adding vectorized pure-PyArrow `truncate_graph_at_cutoffs(..., scope_col=..., excluded_predicates=...)` (blocking direct post-admission edges, 13 mutable post-discharge header predicates `POST_ADMISSION_LEAK_PREDICATES`, and 2-hop sibling child-event leaks) and `chronological_entity_split()` in [`event_jepa_cube/evaluation.py`](../../event_jepa_cube/evaluation.py), upgrading [`event_jepa_cube/run_probe_hospital.py`](../../event_jepa_cube/run_probe_hospital.py) to default chronological splits + finalized stays + `NaN`/non-finite metric & embedding guards + native LightGBM + explicit non-causal caveats, and executing a 3-hospital (`24,957` finalized admissions, `2,000` paired bootstrap draws, billing-date-gated prior glosa) causal benchmark ([`docs/benchmarks/admission-truncated-hospital-probe.json`](../benchmarks/admission-truncated-hospital-probe.json)) quantifying the exact leakage gap (`+10.2pp` to `+21.3pp` extreme-LOS AUC inflation; `+8.0pp` to `+13.2pp` Glosa inflation on stationary cohorts).
- **Affected Files / Modules:** [`event_jepa_cube/evaluation.py`](../../event_jepa_cube/evaluation.py), [`event_jepa_cube/__init__.py`](../../event_jepa_cube/__init__.py), [`event_jepa_cube/run_probe_hospital.py`](../../event_jepa_cube/run_probe_hospital.py), [`examples/admission_truncated_hospital_probe.py`](../../examples/admission_truncated_hospital_probe.py), [`docs/benchmarks/admission-truncated-hospital-probe.json`](../benchmarks/admission-truncated-hospital-probe.json), [`tests/test_evaluation.py`](../../tests/test_evaluation.py), [`tests/test_run_probe_hospital.py`](../../tests/test_run_probe_hospital.py), [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md).
- **Ongoing Cost ("Interest"):** Zero — causal graph truncation and chronological bootstrap probes are now first-class, tested, zero-`torch` library primitives, and historical V5/V6 non-truncated numbers remain bounded by audited leakage intervals.
- **Repayment Trigger:** Satisfied in `v0.8.0` prep (`2026-12-17`).
- **Owner & Target Milestone:** `@josaum` · `v0.8.0` (Repaid)

---

### `TD-010`

- **ID & Status:** `TD-010` — `Repaid (2026-12-17, v0.8.0 prep)`
- **Date & Commit/Ref:** `2026-07-25` · [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (`lines 35–37`); repaid `2026-12-17` via [`Y-011`](../adr/DECISION_LOG.md#y-011)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Multi-rank PyTorch DDP runs previously loaded independent per-rank copies of `edge_index`, `edge_attr`, `edge_time`, and `edge_numeric` (~`R×` host RAM). Empirical benchmarking (`HYP-013`) confirmed that pure-Rust `jc.train_graph` (`jcube-fit`) handles single-hospital graphs up to `3.08M` edges in `17.8s` on CPU, while multi-million-node graphs (`> 32M / dim` nodes, e.g. exploratory `GHO-CASSI` `12.66M` edges or the 165M-edge full warehouse) intentionally hit `INV-014`'s `32_000_000`-element cap and still need `V6Trainer`. Repaid by extending `ArrowIpcSharedTensor` and `SharedGraphStore` with `directory`, `readonly` worker mmaps, `.to_numpy()`, and `.to_torch()`, wiring global-rank-safe rank-0 / local-rank-0 Arrow IPC publish (storing `node_list` in compact `{prefix}_nodes.arrow` instead of multi-GB JSON) + read-only worker-rank zero-copy mmap attach (`use_shared_graph_store=True`) into `V6Trainer._load_graph`, fixing `train_local.py` global `rank` / `DDP(device_ids=[local_rank])`, and adding exception-safe (`sync=False`, `BufferError`-safe) `close_shared_graph_stores()` lifecycle across `__init__`, `train()`, `_ddp_worker`, and `train_local.py`, verified by `TestSharedGraphStoreDDP`.
- **Affected Files / Modules:** [`event_jepa_cube/arrow_ipc.py`](../../event_jepa_cube/arrow_ipc.py), [`event_jepa_cube/evaluation.py`](../../event_jepa_cube/evaluation.py), [`event_jepa_cube/scale_pipeline_v6.py`](../../event_jepa_cube/scale_pipeline_v6.py), [`event_jepa_cube/train_local.py`](../../event_jepa_cube/train_local.py), [`tests/test_evaluation.py`](../../tests/test_evaluation.py), [`tests/test_scale_pipeline_v6.py`](../../tests/test_scale_pipeline_v6.py), [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md).
- **Ongoing Cost ("Interest"):** Zero — multi-rank DDP graph tensors map `1×` shared OS page-cache memory across all local ranks with clean teardown, and the CPU (`jcube-fit`) vs. GPU DDP (`SharedGraphStore` `V6Trainer`) scale boundary is explicitly codified in [`Y-011`](../adr/DECISION_LOG.md#y-011).
- **Repayment Trigger:** Satisfied in `v0.8.0` prep (`2026-12-17`).
- **Owner & Target Milestone:** `@josaum` · `v0.8.0` (Repaid)

---

### `TD-011`

- **ID & Status:** `TD-011` — `Repaid (2026-12-16, v0.7.1)`
- **Date & Commit/Ref:** `2026-12-15` · `v0.7.0` pre-release self-critic audit (repaid `2026-12-16` in `v0.7.1`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Previously [`.github/workflows/wheels.yml`](../../.github/workflows/wheels.yml) passed `--native-only` on `ubuntu-latest` / `ubuntu-24.04-arm` (glibc 2.39) and `scripts/build_wheels.py` disabled `cargo-zigbuild` when `is_host=True`, producing Linux wheels requiring `GLIBC_2.34` while stamped `manylinux_2_17`. Repaid in `v0.7.1` by updating `should_use_zigbuild()` to always build Linux `manylinux_2_17` targets via `cargo zigbuild --target ...2.17` (resolving `zig` from `PATH` or `ziglang`), enforcing stdlib ELF64 (`GLIBC <= 2.17`, zero `GLIBC_PRIVATE`, PEP 599 `DT_NEEDED`), Mach-O64 (`minos` + system dylibs), PE32+, and `INV-011` verification in [`scripts/build_wheels.py`](../../scripts/build_wheels.py) + [`tests/test_build_wheels.py`](../../tests/test_build_wheels.py), and running real CentOS 7 (`quay.io/pypa/manylinux2014_{x86_64,aarch64}`) `dlopen` smoke tests plus automated GitHub Release publishing in `.github/workflows/wheels.yml`.
- **Affected Files / Modules:** [`.github/workflows/wheels.yml`](../../.github/workflows/wheels.yml), [`scripts/build_wheels.py`](../../scripts/build_wheels.py), [`tests/test_build_wheels.py`](../../tests/test_build_wheels.py).
- **Ongoing Cost ("Interest"):** Zero — Linux wheels are mechanically verified against `GLIBC <= 2.17` both statically and inside CentOS 7 containers on every packaging PR and release tag.
- **Repayment Trigger:** Satisfied in `v0.7.1`.
- **Owner & Target Milestone:** `@josaum` · `v0.7.1` (Repaid)

---

### `TD-012`

- **ID & Status:** `TD-012` — `Repaid (2026-12-17, v0.8.0 prep)`
- **Date & Commit/Ref:** `2026-12-16` · `HYP-012` Burst-SPOT streaming EVT (`e61d50e`); repaid `2026-12-17` via [`Y-010`](../adr/DECISION_LOG.md#y-010)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** `HYP-012` proved that single-step hard SPOT exclusion on finite FIFO ring buffers (`exclude_anomalies=True, min_consecutive_to_exclude=1, max_consecutive_exclusions=None`) triggers a right-tail censoring ratchet (`63.3%` stationary false alarms, `91.32%` SMD-28 flags). Flipped `TailFlow.fit_evt()` and `TailFlow.score_sequence_anomalies()` defaults in `event_jepa_cube/tail_flow.py` to `exclude_anomalies=False` (matching `StreamingEVTDetector`, `MultiChannelEVTDetector`, `rolling_evt_calibrate_scores`, and `rolling_evt_calibrate_native`), removed stale `TODO(TD-012)` notes, pinned explicit historical parameters (`exclude_anomalies=True, min_consecutive_to_exclude=1`) in `examples/peer_review_expansion_benchmark.py` and `examples/unified_sota_benchmark.py`, added regression tests (`test_tailflow_evt_defaults_avoid_finite_window_ratchet`), and documented the `**Breaking:**` migration note in `CHANGELOG.md`.
- **Affected Files / Modules:** [`event_jepa_cube/tail_flow.py`](../../event_jepa_cube/tail_flow.py), [`tests/test_tail_flow.py`](../../tests/test_tail_flow.py), [`examples/peer_review_expansion_benchmark.py`](../../examples/peer_review_expansion_benchmark.py), [`examples/unified_sota_benchmark.py`](../../examples/unified_sota_benchmark.py), [`CHANGELOG.md`](../../CHANGELOG.md), [`docs/tailflow-guide.md`](../tailflow-guide.md).
- **Ongoing Cost ("Interest"):** Zero — all Python and Rust rolling EVT entrypoints now default uniformly to `exclude_anomalies=False` with opt-in `HYP-012` burst-SPOT plateau shielding.
- **Repayment Trigger:** Satisfied in `v0.8.0` prep (`2026-12-17`).
- **Owner & Target Milestone:** `@josaum` · `v0.8.0` (Repaid)

---

### `TD-013`

- **ID & Status:** `TD-013` — `Open`
- **Date & Commit/Ref:** `2026-12-18` · Joint JCube ↔ O-Laya ontology alignment integration (`olaya-align-v1`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** `rust/Cargo.toml` (`jcube-arrow-ipc`) pins `arrow-array` / `arrow-ipc` / `arrow-schema` at `=60.1.0`, while sibling repository `josaum/olaya` (`crates/olaya-core/Cargo.toml`) pins `arrow = "=58.3.0"`. Cross-process and Python-level interoperability works cleanly and zero-copy via the binary-compatible Apache Arrow IPC wire schema (`olaya-align-v1`), avoiding a disruptive Cargo upgrade in `olaya-core` during the initial alignment API rollout. Direct single-binary Rust Cargo linking between `jcube-arrow-ipc` and `olaya-core` cannot share `arrow_array::RecordBatch` types in memory until both crates align on the same major Arrow version.
- **Affected Files / Modules:** [`rust/Cargo.toml`](../../rust/Cargo.toml), [`event_jepa_cube/alignment.py`](../../event_jepa_cube/alignment.py), [`docs/benchmarks/joint-ontology-alignment.md`](../benchmarks/joint-ontology-alignment.md), and sibling `olaya/crates/olaya-core/Cargo.toml`.
- **Ongoing Cost ("Interest"):** Low — Python and multi-service callers serialize small ontology-level priors/correspondences over Arrow IPC (`< 1 ms` per schema alignment); only future single-binary Rust-to-Rust in-process composition (`jcube-fit` + `olaya-core` without Python) is deferred.
- **Repayment Trigger:** When `olaya-core` bumps `arrow` from `58.3.0` to `60.x` (or both repos adopt Arrow `60+` / Arrow C Data Interface FFI between `cdylib`s), or before shipping a single-binary pure-Rust `jcube-align` CLI. Reviewed at `v0.9.0` release boundary (`2026-12-30`) and re-affirmed for `v0.10.0` as Arrow IPC (`olaya-align-v1`) continues to satisfy cross-process interop without friction.
- **Owner & Target Milestone:** `@josaum` · `v0.10.0`
