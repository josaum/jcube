# Technical Debt Register — JCube (`event-jepa-cube`)

**Point-in-Time Snapshot:** `As of 2026-12-13` · Git `HEAD` `b1f7542` (`b1f754234a1217b9bbadeee19cfffb11d82be62c`, `2026-12-12`)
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

## 2. Active Technical Debt Summary (`TD-001`–`TD-010`)

| ID | Status | Fowler Quadrant | Summary | Target Milestone |
| :--- | :--- | :--- | :--- | :--- |
| [`TD-001`](#td-001) | Open | Deliberate & Prudent | 12 legacy/GPU/Modal Python modules excluded from both `ruff` and `mypy` | `v0.7.0` |
| [`TD-002`](#td-002) | Open | Deliberate & Prudent | Rust crate version `0.3.0` desynchronized from Python package & git tags `0.5.1` | `v0.6.0` / `v0.7.0` |
| [`TD-003`](#td-003) | Open | Inadvertent & Prudent | `ruff` `target-version = "py39"` mismatches `requires-python = ">=3.11"` | `v0.7.0` |
| [`TD-004`](#td-004) | Open | Inadvertent & Prudent | 4 unused `mypy` override patterns emit config note on every run | `v0.7.0` |
| [`TD-005`](#td-005) | Open | Deliberate & Prudent | Lean 4 formal proofs (`lean/`) are not gated in `.github/workflows/ci.yml` | `v0.7.0` |
| [`TD-006`](#td-006) | Open (Accepted Historical) | Inadvertent & Reckless → Accepted Historical | 4 tracked LaTeX build artifacts & 3 PDFs committed in `reports/` despite `.gitignore` | `v0.7.0` |
| [`TD-007`](#td-007) | Open | Deliberate & Prudent | Missing `tests/conftest.py`, pytest markers, and CI coverage enforcement | `v0.7.0` |
| [`TD-008`](#td-008) | Open | Deliberate & Prudent | Manual multi-manifest release version sync & stale doc drift (`README.md:785`) | `v0.6.0` / `v0.7.0` |
| [`TD-009`](#td-009) | Open | Deliberate & Prudent | Production hospital probes still need admission-time truncated graph embeddings | `v0.8.0+` |
| [`TD-010`](#td-010) | Open | Deliberate & Prudent | Full 165M-edge DDP loader has not yet adopted `SharedGraphStore` | `v0.8.0+` |

---

## 3. Detailed Technical Debt Ledger (8 Mandatory Fields Each)

### `TD-001`

- **ID & Status:** `TD-001` — `Open`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542`
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Twelve legacy GPU, Modal, and ad-hoc probe scripts remain inside `event_jepa_cube/` for historical reproducibility while active development shifted to pure-Rust CPU kernels and Arrow-first APIs. Excluding them allowed strict `ruff` and `mypy` (`disallow_untyped_defs = true`) to pass cleanly on the 48 active modules without stalling releases.
- **Affected Files / Modules:** [`pyproject.toml`](../../pyproject.toml) (lines `98–112`, `126–136`) and the 12 excluded modules: `event_jepa_cube/exploit_twin.py`, `event_jepa_cube/graph_loader.py`, `event_jepa_cube/jepa_trainer.py`, `event_jepa_cube/lora_encoder.py`, `event_jepa_cube/modal_gpu.py`, `event_jepa_cube/run_probe.py`, `event_jepa_cube/run_probe_hospital.py`, `event_jepa_cube/run_probe_sweep.py`, `event_jepa_cube/scale_pipeline.py`, `event_jepa_cube/scale_pipeline_v5.py`, `event_jepa_cube/scale_pipeline_v6.py`, `event_jepa_cube/verify_v62_epoch1.py`.
- **Ongoing Cost ("Interest"):** Static-analysis blind spot inside the distributed Python package; bugs in `scale_pipeline_v6.py` or `exploit_twin.py` bypass `ruff`/`mypy` CI gates (`INV-009`), and every wheel ships these legacy files (`INV-011`).
- **Repayment Trigger:** Any new feature edit to one of the 12 files, or the `v0.7.0` maintenance window (bring actively maintained modules under `ruff`/`mypy`, and archive retired V5/probe runners cleanly via Expand-and-Contract).
- **Owner & Target Milestone:** `@josaum` · `v0.7.0`

---

### `TD-002`

- **ID & Status:** `TD-002` — `Open`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542`
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** The Rust crate `jcube-arrow-ipc` stayed pinned at `0.3.0` across `v0.4.0`–`v0.5.1` because its C ABI contract remained backwards-compatible (`jcube_graph_abi_version() == 1`) and `tests/test_arrow_ipc.py:30` asserts `info["rust_version"] == "0.3.0"`.
- **Affected Files / Modules:** [`rust/Cargo.toml`](../../rust/Cargo.toml) (line `3`), `rust/Cargo.lock` (line `392`), [`rust/src/lib.rs`](../../rust/src/lib.rs) (`VERSION_CSTR = b"0.3.0\0"` at line `42`, `jcube_ipc_version()` at line `1008`), `tests/test_arrow_ipc.py` (line `30`).
- **Ongoing Cost ("Interest"):** Confusing version skew when diagnosing installed wheel provenance (`event_jepa_cube.__version__ == "0.5.1"` vs `backend_info()["rust_version"] == "0.3.0"`); breaks mental model of lockstep release artifacts.
- **Repayment Trigger:** Next minor release (`v0.6.0` or `v0.7.0`): decide via ADR or Y-Statement whether to synchronize crate version lockstep with `pyproject.toml` (deriving `VERSION_CSTR` from `env!("CARGO_PKG_VERSION")`) or formally decouple ABI/crate versioning.
- **Owner & Target Milestone:** `@josaum` · `v0.6.0` / `v0.7.0`

---

### `TD-003`

- **ID & Status:** `TD-003` — `Open`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542`
- **Fowler Quadrant:** Inadvertent & Prudent
- **Context & Rationale:** Minimum Python was raised to `>=3.11` in `v0.4.0` (`pyproject.toml:11`, `mypy` `python_version = "3.11"`, CI matrix `["3.11", "3.12"]`), but `[tool.ruff] target-version = "py39"` was inadvertently left behind from the earlier Python 3.9/3.10 era.
- **Affected Files / Modules:** [`pyproject.toml`](../../pyproject.toml) (line `97`).
- **Ongoing Cost ("Interest"):** `ruff`'s `UP` (pyupgrade) rule set cannot enforce Python 3.11+ idioms (e.g., `StrEnum`, `Self`, modern `typing` syntax), quietly permitting pre-3.11 compatibility shims to linger.
- **Repayment Trigger:** `v0.7.0` lint modernization pass: bump `target-version = "py311"`, run `ruff check --fix .`, and verify `mypy` + full test suite on Python 3.11 & 3.12.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0`

---

### `TD-004`

- **ID & Status:** `TD-004` — `Open`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542`
- **Fowler Quadrant:** Inadvertent & Prudent
- **Context & Rationale:** After removing or isolating optional ML imports during the torchless refactor, four entries in `[[tool.mypy.overrides]]` no longer match any checked module, while `warn_unused_configs = true` (`pyproject.toml:123`) remains enabled.
- **Affected Files / Modules:** [`pyproject.toml`](../../pyproject.toml) (lines `138–153`: `'mycelia.flight.contracts'` at `:141`, `'sklearn'` at `:145`, `'sklearn.*'` at `:146`, `'lightgbm'` at `:147`).
- **Ongoing Cost ("Interest"):** Emits `pyproject.toml: note: unused section(s): module = ['lightgbm', 'mycelia.flight.contracts', 'sklearn', 'sklearn.*']` on every `mypy` invocation, creating log noise that can mask real static-analysis diagnostics.
- **Repayment Trigger:** `v0.7.0` static-analysis cleanup: prune the 4 dead override patterns and confirm zero notes on both torchless and legacy-reference `mypy` runs.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0`

---

### `TD-005`

- **ID & Status:** `TD-005` — `Open` (Re-affirmed `2026-12-15` after adding `LatentDistillation.lean` with 15 live `#print axioms` checks verified locally via `cd lean && lake build`)
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542` (updated `2026-12-15`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Building Mathlib `v4.36.0` on GitHub Actions requires dedicated caching (`lake exe cache get`) and adds runner minutes, so [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) currently omits a Lean 4 job and relies on local `cd lean && lake build`. While [`lean/TailFlow/LatentDistillation.lean`](../../lean/TailFlow/LatentDistillation.lean) embeds 15 live `#print axioms` checks directly during `lake build`, the earlier 5 modules still document axiom audits in [`docs/formal-verification.md`](../formal-verification.md) rather than gating them in CI.
- **Affected Files / Modules:** [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) (lines `1–51`), [`lean/TailFlow/Theorems.lean`](../../lean/TailFlow/Theorems.lean), [`lean/TailFlow/LatentDistillation.lean`](../../lean/TailFlow/LatentDistillation.lean), [`docs/formal-verification.md`](../formal-verification.md).
- **Ongoing Cost ("Interest"):** A PR modifying `lean/` could theoretically introduce a broken proof or `sorry` without automated CI rejection unless the maintainer runs `lake build` locally (`INV-001` currently relies on local Tier 1 discipline).
- **Repayment Trigger:** Next CI hardening pass (`v0.7.0` milestone: add a path-filtered `lean/**` GitHub Actions job using `leanprover/lean-action` + Mathlib cache and extend live `#print axioms` / zero-`sorry` checks across all `TailFlow` modules).
- **Owner & Target Milestone:** `@josaum` · `v0.7.0`

---

### `TD-006`

- **ID & Status:** `TD-006` — `Open (Accepted Historical)`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542`
- **Fowler Quadrant:** Inadvertent & Reckless → Accepted Historical
- **Context & Rationale:** Early March 2026 hospital anomaly report runs committed LaTeX build byproducts and compiled PDFs into `reports/` before `.gitignore` rules (`lines 54–59`) were tightened to ignore `*.pdf`, `*.aux`, `*.log`, `*.out`, and `*.toc`.
- **Affected Files / Modules:** `reports/anomaly_report_2026_03.aux`, `reports/anomaly_report_2026_03.log`, `reports/anomaly_report_2026_03.out`, `reports/anomaly_report_2026_03.toc`, `reports/anomaly_report_2026_03.pdf`, `reports/anomaly_report_v4_2026_03.pdf`, `reports/anomaly_report_v4_explained_2026_03.pdf`, and [`.gitignore`](../../.gitignore) (lines `54–59`).
- **Ongoing Cost ("Interest"):** Clutters `git grep`, repository clone size, and file listings with non-source LaTeX build artifacts (`reports/` is already excluded from wheel packaging per `INV-011`).
- **Repayment Trigger:** `v0.7.0` repository hygiene pass: untrack the 4 `.aux/.log/.out/.toc` artifacts (`git rm --cached`) and decide whether to retain or archive the 3 historical report PDFs outside git.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0`

---

### `TD-007`

- **ID & Status:** `TD-007` — `Open`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542`
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Rapid test expansion (53 files, 616 `def test_` functions) kept tests self-contained per module without introducing a shared `tests/conftest.py`, registered pytest markers in `[tool.pytest.ini_options]`, or CI coverage thresholds (`pytest-cov` is declared in `pyproject.toml:67` `[dev]` extra but not executed in CI).
- **Affected Files / Modules:** `tests/` (`tests/test_native_graph.py:15-22`, `tests/test_native_learning.py:15-17`), [`pyproject.toml`](../../pyproject.toml) (lines `67, 91–93`), [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) (lines `39, 51`).
- **Ongoing Cost ("Interest"):** Duplicated `JCUBE_REQUIRE_NATIVE` fixture boilerplate across native test modules; cannot selectively run `pytest -m "unit"`, `-m "native"`, `-m "invariant"`, or `-m "slow"`; no automated diff-coverage visibility in CI.
- **Repayment Trigger:** `v0.7.0` test-infrastructure pass: introduce `tests/conftest.py` for shared native/Arrow fixtures, register strict pytest markers (`--strict-markers`), and enable informational `--cov=event_jepa_cube` reporting in CI.
- **Owner & Target Milestone:** `@josaum` · `v0.7.0`

---

### `TD-008`

- **ID & Status:** `TD-008` — `Open`
- **Date & Commit/Ref:** `2026-12-13` · `b1f7542`
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Version numbers, CI job descriptions, and manifest metadata are maintained manually across 8+ files (`pyproject.toml`, `__init__.py`, `rust/Cargo.toml`, `CITATION.cff`, `.well-known/agent-card.json`, `docs/README.md`, `README.md`, `CHANGELOG.md`). Without an automated release-sync check, minor drift slips in — e.g., [`README.md`](../../README.md) line `785` still states CI runs *"the complete PyTorch suite (`.[all]`)"* even though [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) (`lines 41–51`) replaced that with `legacy-model-reference` installing PyTorch explicitly outside `.[all]` (`INV-002`).
- **Affected Files / Modules:** [`README.md`](../../README.md) (line `785`), [`pyproject.toml`](../../pyproject.toml) (`:7`), [`event_jepa_cube/__init__.py`](../../event_jepa_cube/__init__.py) (`:3`), [`rust/Cargo.toml`](../../rust/Cargo.toml) (`:3`), [`CITATION.cff`](../../CITATION.cff) (`:56`), [`.well-known/agent-card.json`](../../.well-known/agent-card.json) (`:5`), [`docs/README.md`](../README.md) (`:1`), [`CHANGELOG.md`](../../CHANGELOG.md).
- **Ongoing Cost ("Interest"):** Every release requires manual multi-file edits; inaccurate CI/packaging prose misleads contributors and external users about `.[all]` being torchless.
- **Repayment Trigger:** `v0.6.0` release cut (fix `README.md:785` immediately at release) and `v0.7.0` (add automated version-consistency check to release script / `.agents/scripts/validate_customizations.py`).
- **Owner & Target Milestone:** `@josaum` · `v0.6.0` / `v0.7.0`

---

### `TD-009`

- **ID & Status:** `TD-009` — `Open`
- **Date & Commit/Ref:** `2026-07-25` (re-affirmed `2026-12-13` · `b1f7542`) · [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (`lines 30–34`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** Historical V5/V6 hospital embeddings were trained on full admission histories including post-admission outcomes, so downstream LOS/Glosa probes (`0.690` AUC, `6.86d` MAE) partially saw outcome-correlated events (`LL-009`). While `temporal_probe_split` (`event_jepa_cube/evaluation.py`, `INV-007`) now provides a unit-tested sample-level causal split builder, full-scale production hospital embeddings have not yet been recomputed with edges strictly truncated at admission time.
- **Affected Files / Modules:** [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (lines `30–34`), `event_jepa_cube/evaluation.py`, `event_jepa_cube/run_probe_hospital.py`, `event_jepa_cube/scale_pipeline_v6.py`.
- **Ongoing Cost ("Interest"):** Any headline V5/V6 hospital LOS or Glosa probe number must carry an explicit non-admission-truncated caveat and cannot be used as a clinical deployment gate.
- **Repayment Trigger:** Before promoting any hospital TKG model to clinical/billing production or launching the next full-scale hospital GPU training run (`v0.8.0+`).
- **Owner & Target Milestone:** `@josaum` · `v0.8.0+`

---

### `TD-010`

- **ID & Status:** `TD-010` — `Open`
- **Date & Commit/Ref:** `2026-07-25` (re-affirmed `2026-12-13` · `b1f7542`) · [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (`lines 35–37`)
- **Fowler Quadrant:** Deliberate & Prudent
- **Context & Rationale:** `SharedGraphStore` already provides attachable shared-memory graph storage for worker processes, but the full 165M-edge DDP loader in `scale_pipeline_v6.py` still loads per-rank copies because current 200 GB training containers fit the duplicated footprint without OOMing.
- **Affected Files / Modules:** [`docs/V63_PREFLIGHT.md`](../V63_PREFLIGHT.md) (lines `35–37`), `event_jepa_cube/scale_pipeline_v6.py`, `event_jepa_cube/graph_loader.py`.
- **Ongoing Cost ("Interest"):** Multi-GPU PyTorch TKG runs consume ~`R×` host RAM across `R` DDP ranks, limiting host-memory headroom if graph size grows beyond 165M edges or moves to smaller RAM nodes.
- **Repayment Trigger:** Only if full-scale multi-rank PyTorch TKG training resumes beyond the 200 GB container ceiling (otherwise retired if pure-Rust `jcube-fit` supersedes the legacy PyTorch DDP pipeline in `v0.8.0+`).
- **Owner & Target Milestone:** `@josaum` · `v0.8.0+`
