# JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube

Canonical project index and always-on Antigravity rules for `josaum/jcube` (`event-jepa-cube` v0.7.0+, MIT).

## Project Identity (SSoT: `docs/engineering/CHARTER.md`)

- **Title:** JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube (`event-jepa-cube`, Python `>=3.11`, Rust `stable`, Lean 4 `v4.36.0`).
- **Vision:** Machine-verified, zero-bloat heavy-tailed probabilistic modeling and Arrow-first temporal graph intelligence running deterministically from CPU to multi-GPU cluster.
- **Description:** Single-pass heavy-tailed normalizing flows (`TailFlow`), native zero-torch calibrated flows (`HyperTailFlow`), pure-Rust Arrow IPC/C-Data kernels (`jcube-arrow-ipc`, `jcube-fit`), Event-JEPA-Cube temporal embeddings, and Lean 4 proofs (`0 sorry`).
- **Non-Goals:** No PyTorch-mandatory runtime; no PyO3/NumPy-ABI; no unpickled `.pt` pipelines; no multi-team bureaucracy while solo.
- **Attribution:** Solo author **Dionisio Chiuratto Agourakis** (`josaum`, ORCID `0009-0000-4863-9143`) + AI `Co-Authored-By:` provenance (`CITATION.cff`). Conditional Multi-Person (`CODEOWNERS`, DRI) and Multi-Team (`All Contributors`, `CRediT`, RACI) scaling rules live in `docs/engineering/CHARTER.md`.

## Hard Invariants (Registry: `docs/engineering/INVARIANTS.md`, `INV-001`–`INV-015`)

- **`INV-001` (Lean 4 proofs):** `lean/TailFlow/*.lean` (`v4.36.0`) builds with `0 sorry`, `0 admit`, standard axioms only, and zero-axiom `causal_fold_zero_lookahead`.
- **`INV-002` (Zero-`torch` runtime & PEP 562):** Required deps are strictly `pyarrow>=23.0.1` and `duckdb>=2.0`; all extras (`train`, `all`) stay torchless. PyTorch modules (`tail_flow`, `reference_hyper_tail_flow`, `hyper_encoder`, `regularizers`, `predictors`, `bijepa`) load strictly via lazy `__getattr__` (`_LAZY_TORCH_EXPORTS`, not in `__all__`).
- **`INV-003` (Pure-Rust C ABI):** `rust/` (`jcube-arrow-ipc`, `cdylib`/`rlib`) uses zero PyO3/NumPy-ABI/CUDA; exchanges Arrow IPC (`IpcBuffer` + `jcube_ipc_free_buffer`) and C Data (`c_data.rs`) with `catch_unwind` and `jcube_graph_abi_version() == 1`; `jcube-fit` matches `train_graph`.
- **`INV-004` & `INV-007` (EVT & causal eval):** Guard small-sample & negative-$\xi$ GPD bounds in Python/Rust (`INV-004`); enforce zero-lookahead splits, rolling EVT, and residualization (`INV-007`); run `docs/V63_PREFLIGHT.md` before paid GPU runs.
- **`INV-005`, `INV-013`–`INV-015` (Artifacts, identity, memory & determinism):** Keyed Arrow embeddings enforce `node_id` alignment & exclusive `"xb"`/`create_new` writes, and legacy `.pt` files use `pickletools.genops` only (`INV-005`); external IDs use `stable_node_key` (`external-sha256-v1`) & `entity_scope` (`INV-013`); Rust learning caps batch elements (`32_000_000`) & rejects `NaN`/`Inf` (`INV-014`); columns use `NUMERIC_PRIORITY` & UC SQL uses `quote_uc_identifier()` (`INV-015`).
- **`INV-006` (Flight-first Mycelia):** Bulk vectors stream via Arrow Flight `do_exchange("vectors:{collection}")` preserving scope (`tenant_id`, `repo`, `rev`), `filter_tag`, and `metadata`; HTTP/JSON serves search/lifecycle.
- **`INV-008`–`INV-012` (CI, wheels & workspace hygiene):** Enforce `JCUBE_REQUIRE_NATIVE=1` (`INV-008`), zero-warning Python `ruff`/`mypy` (`INV-009`), always-`stable` Rust (`channel = "stable"`, never nightly/beta/point pins) `fmt`/`--locked test`/`clippy -D warnings` (`INV-010`), clean ABI-verified `event_jepa_cube*` wheels (`INV-011`), and gitignored `.agents/teamwork/` with valid `.agents/` customizations (`INV-012`).
- **Verification & Debt (Tier-5 Gate):** Run fresh post-edit verification with exact exit codes; every `TODO`/`FIXME`/`HACK` or skipped test MUST cite `TD-NNN` in `docs/engineering/TECH_DEBT.md`.

## Verified Commands

```bash
pip install -e ".[test]"                        # torchless CI setup
ruff check . && ruff format --check .           # scans repo + .agents/
mypy event_jepa_cube/ --ignore-missing-imports  # torchless typecheck
cargo fmt --manifest-path rust/Cargo.toml -- --check
cargo test --manifest-path rust/Cargo.toml --locked
cargo build --release --manifest-path rust/Cargo.toml --locked
cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings
cargo run --release --locked --manifest-path rust/Cargo.toml --bin jcube-fit -- EDGES.arrow EMBEDDINGS.arrow 32 3 42
JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short
cd lean && lake build
python3 .agents/scripts/validate_customizations.py --strict
```

## Directory Map

- `event_jepa_cube/` — Zero-torch core, DuckDB/Arrow/DB/Databricks connectors, native FFI, lazy PyTorch reference modules.
- `rust/` — Pure-Rust C ABI crate `jcube-arrow-ipc` (`rust/src/`) and standalone `jcube-fit` CLI (`rust/src/bin/jcube-fit.rs`).
- `lean/` — Lean 4 `v4.36.0` Mathlib proofs (`lean/TailFlow/*.lean`).
- `tests/` — Pytest suite (`test_<module>.py`) plus `tests/e2e_antigravity/`.
- `docs/` — Guides, benchmarks, postmortems, `docs/engineering/`, `docs/adr/`, and `docs/research/`.
- `.agents/` — Antigravity OS (`rules/`, `skills/`, `agents/`, `hooks.json`, `scripts/`). `.agents/teamwork/` is gitignored; NEVER place `AGENTS.md` or `GEMINI.md` inside `.agents/teamwork/`.

## Ecosystem Integration (`docs/adr/0001-ecosystem-integration-jcube-atlas-leio-leanbc.md`)

- **Consumed by `josaum/atlas-brain`:** `atlas-discovery` links `jcube-arrow-ipc` (`fit_graph`), and Atlas scripts/Canon v3 consume `event-jepa-cube` (`column_signature`, typed Arrow streams); coordinate before breaking ABI v1 or cutting `v0.6.0` (`Y-007`).
- **Audited by `josaum/leanbc`:** `leanbc stream`/`audit` independently verifies `lean/TailFlow/*.olean` (`v4.36.0`, `0 sorry`).
- **Navigated by `josaum/leio-code`:** `leio-code` maps `event_jepa_cube` imports (`src/code_graph.rs`) via local stdio MCP.

## Progressive Disclosure Index

- **Rules (`.agents/rules/`):** `invariants-and-architecture.md`, `python-standards.md`, `rust-and-lean-standards.md`, `testing-standards.md`, `git-and-evolution.md`, `problem-solving-and-research.md`, `self-critic-and-tech-debt.md`, `docs-and-changelog.md`.
- **Skills (`.agents/skills/`):** `/swe-problem-structuring`, `/swe-problem-solving`, `/sota-paper-research`, `/hypothesis-and-discovery`, `/session-and-milestone-ops`, `/adr-and-evolution`, `/self-critic-and-debt`, `/test-and-git-hygiene`.
- **Custom Subagents (`.agents/agents/`):** `self-critic.md` (read-only adversarial review), `research-synthesizer.md` (read-only SOTA & hypothesis synthesis).
- **Guardrails & Docs:** `.agents/hooks.json`, `.githooks/commit-msg`, `CLAUDE.md`, `CONTRIBUTING.md`, `docs/engineering/`, `docs/adr/`, `docs/research/`.
