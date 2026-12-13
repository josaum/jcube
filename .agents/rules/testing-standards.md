---
trigger: glob
globs: "**/tests/**/*.py, **/event_jepa_cube/**/*.py, **/rust/**/*.rs"
description: "Enforce F.I.R.S.T. and AAA test quality, JCUBE_REQUIRE_NATIVE=1 native gating, torchless CI parity, property-based tests, and zero unlinked skipped assertions."
---

# Testing & Verification Standards (`tests/`, `event_jepa_cube/`, `rust/`)

This rule enforces industry-standard testing practices tailored to JCube's polyglot Python + Rust + optional PyTorch architecture.

## 1. Test Architecture — Hybrid Test Pyramid / Testing Trophy

Layer verification bottom-up so defects are caught at the cheapest, most deterministic level:

1. **Static Analysis:** `ruff check .`, `ruff format --check .`, `mypy event_jepa_cube/ --ignore-missing-imports`, `cargo fmt -- --check`, `cargo clippy -- -D warnings`.
2. **Fast Deterministic Unit & Property-Based Tests:** Pure mathematical, EVT, identity, masking, Arrow serialization, and Rust kernel tests (`tests/test_<module>.py`, `rust/src/*.rs` `#[test]`).
3. **Differential & Integration Tests:** Rust-vs-Python parity (`JCUBE_NO_RUST=1` vs native `libjcube_arrow_ipc`), `jcube-fit` CLI-vs-`train_graph` parity, DuckDB/Arrow IPC round-trips, and Flight/DB connector contracts.
4. **Thin End-to-End Suites:** Requirement-driven E2E verification (`tests/e2e_antigravity/`) validating external user/system contracts without coupling to private internals.

## 2. F.I.R.S.T. & AAA / Given-When-Then Discipline

Every unit and integration test MUST satisfy **F.I.R.S.T.**:
- **Fast:** Run in milliseconds; never rely on wall-clock `time.sleep()`, live external network calls, or GPU hardware in unit tests.
- **Isolated:** Use `tmp_path`, `monkeypatch`, and fresh fixtures with zero shared mutable global state or order dependence.
- **Repeatable:** Seed every stochastic generator explicitly (e.g., `np.random.default_rng(42)`, explicit `seed=42` in `train_graph` / `jcube-fit`).
- **Self-Validating:** Assert explicit expected values, bounds, schemas, or exception types — never print-only checks or "does not raise" coverage theater.
- **Timely:** Write or update tests alongside the implementation, mirroring `event_jepa_cube/<module>.py` → `tests/test_<module>.py`.

Structure tests cleanly with **AAA** (Arrange / Act / Assert) or **Given-When-Then**, asserting observable public behavior rather than brittle private mock call sequences.

## 3. JCube Native Gating, Differential Parity & Torchless CI

- **`JCUBE_REQUIRE_NATIVE=1` Enforcement:** Every test exercising `libjcube_arrow_ipc` or the release `jcube-fit` binary MUST mirror `tests/test_native_graph.py` and `tests/test_native_learning.py`: clear `JCUBE_NO_RUST`, check native availability, and call `pytest.fail(...)` when `JCUBE_REQUIRE_NATIVE == "1"` and the native artifact is missing (skipping cleanly only when unset locally).
- **Differential Rust-vs-Python Parity:** Any change to a Rust kernel or its Python fallback (`JCUBE_NO_RUST=1`) MUST include differential tests verifying exact or tight-tolerance (`rtol`/`atol`) agreement across boundary cases: empty inputs, single-row tables, Arrow sliced/chunked arrays, Unicode/special-character external node IDs, duplicate/null IDs, non-finite floats (`NaN`/`Inf`), and invalid dtypes.
- **Standalone `jcube-fit` Parity:** Preserve verification that `jcube-fit` runs with empty `PATH` (zero Python), produces tables matching `jc.train_graph(...)`, and refuses to overwrite existing output files.
- **Torchless CI Parity (`INV-002`, `INV-008`):** Tests requiring **optional** packages not installed by `.[test]` (`torch`, `scipy`, `adbc`, `pyodbc`, `databricks`, `mlflow`, `quad_fast`) MUST use `pytest.importorskip("<pkg>")` so CI's torchless `test` job (`pip install -e ".[test]"`) stays 100% green while `legacy-model-reference` executes the full PyTorch reference suite. Note that `pyarrow>=23.0.1` and `duckdb>=2.0` are required core dependencies installed by `.[test]` (defensively guarded with `importorskip` only when running isolated tests in bare containers without `pip install -e .`).

## 4. Mandatory Regression Tests, Property-Based Testing & Anti-Theater

- **Bug-Fix Regression Rule:** Every bug fix MUST add a minimal regression test that reproduces the exact failure mode before/with the fix.
- **Property-Based & Invariant Testing:** For pure math, EVT calibration, bijections, Arrow IPC round-trips, and identity hashing, add property-based tests (e.g., Hypothesis in Python, `proptest` or deterministic randomized suites in Rust) checking invertibility, monotonicity, permutation/edge-order invariance, and finite bounds. Persist every shrunk counterexample as a deterministic regression test.
- **Zero Weakened or Unlinked Skipped Assertions:** NEVER delete, loosen, or mark tests `@pytest.mark.skip` / `#[ignore]` to make CI pass unless accompanied by a registered `TD-NNN` ID in `docs/engineering/TECH_DEBT.md` and explicit rationale.
- **Diff-Scoped Mutation Mindset:** On critical modules (identity, EVT, FFI safety, hooks/validators), verify that mutating key conditions or boundary operators causes at least one test to fail.

## 5. Verification Commands & On-Demand Runbooks

Run fresh post-edit verification and record exact commands, exit codes, and counts before completion:

```bash
ruff check . && ruff format --check .
mypy event_jepa_cube/ --ignore-missing-imports
cargo test --manifest-path rust/Cargo.toml --locked
cargo build --release --manifest-path rust/Cargo.toml --locked
JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short
```

Invoke `/test-and-git-hygiene` for test-strategy design and diff-scoped mutation audits, and `/self-critic-and-debt` before signing off on non-trivial changes.
