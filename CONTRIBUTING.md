# Contributing to JCube (`event-jepa-cube`)

JCube (`event-jepa-cube`) supports **Python 3.11–3.12** and **always `stable` Rust** (`rust-toolchain.toml` `channel = "stable"`, `INV-010`). Both `.[test]` and
`.[all]` resolve completely **without PyTorch** (zero-`torch` default runtime). Use `.[test]` for
standard local development, `.[all]` for the full zero-torch ecosystem (`numpy`, `native`, `mycelia-arrow`,
`db`, `databricks-mlflow`, `twin`, `train`, `test`), or install the explicit legacy PyTorch
reference stack when working on optional PyTorch modules (`TailFlow`, `reference_hyper_tail_flow`,
`HyperPlatonicEncoder`, and JEPA regularizers).

> **Engineering Standards & Governance:** Read [`AGENTS.md`](AGENTS.md) for canonical project
> identity, hard invariants, and verified commands, [`docs/engineering/CHARTER.md`](docs/engineering/CHARTER.md),
> [`docs/engineering/INVARIANTS.md`](docs/engineering/INVARIANTS.md),
> [`docs/engineering/TECH_DEBT.md`](docs/engineering/TECH_DEBT.md), and
> [`docs/adr/README.md`](docs/adr/README.md).

## Development Setup

1. Clone the repository and enable the Conventional Commits hook:
   ```bash
   git clone https://github.com/josaum/jcube.git
   cd jcube
   git config core.hooksPath .githooks
   ```
   This enables [`.githooks/commit-msg`](.githooks/commit-msg) to validate commits against
   [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/).

2. Install in development mode (zero-`torch`, matches CI `lint` and `test`):
   ```bash
   pip install -e ".[test]"
   ```

3. Install all zero-`torch` optional extras:
   ```bash
   pip install -e ".[all]"
   ```

4. For optional legacy PyTorch reference features (`TailFlow`, `reference_hyper_tail_flow`,
   `HyperPlatonicEncoder`, JEPA regularizers — matches CI `legacy-model-reference`):
   ```bash
   pip install -e ".[all]" torch transformers peft accelerate torch-geometric --extra-index-url https://download.pytorch.org/whl/cpu
   ```

5. Optional database / Databricks extras:
   ```bash
   pip install -e ".[db]"                 # ADBC Arrow drivers + pyodbc fallback
   pip install -e ".[databricks-mlflow]"  # Databricks SDK, SQL Connector, MLflow UC
   ```

## Running Tests, Rust Native Build & Formal Proofs

Build and verify the Rust native crate (`jcube-arrow-ipc` + `jcube-fit`) and run the Python test
suite with native enforcement enabled (matching CI):

```bash
cargo test --manifest-path rust/Cargo.toml --locked
cargo build --release --manifest-path rust/Cargo.toml --locked
JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short
```

If you modify mathematical definitions or proofs under `lean/`:

```bash
cd lean && lake build
```

## Code Quality

Before submitting a PR, ensure all Python, Rust, and Antigravity customization checks pass:

```bash
ruff check .
ruff format --check .
mypy event_jepa_cube/ --ignore-missing-imports
cargo fmt --manifest-path rust/Cargo.toml -- --check
cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings
python3 .agents/scripts/validate_customizations.py --strict
```

Note that CI runs `mypy` in a **torchless** environment (`.[test]`), so modules with optional
PyTorch dependencies must guard imports cleanly and avoid leaking `Any` from `@torch.no_grad()`.

## Pull Request Process

1. Create a short-lived feature branch from `main` (e.g., `feat/<slug>` or `fix/<slug>`).
2. Write atomic, bisectable commits following [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) (`type(scope): subject`, ≤72 chars, imperative mood; validated by `.githooks/commit-msg`).
3. Add tests for new functionality (mirroring `tests/test_<module>.py`) and a regression test for every bug fix.
4. Ensure all local checks pass and wait for `lint`, `test (3.11)`, `test (3.12)`, and `legacy-model-reference` CI jobs to go green.
5. Submit a PR with clear context, verification evidence, invariant/tech-debt impact, and `CHANGELOG.md` `[Unreleased]` updates for user-facing changes.

## Code Style

- Follow PEP 8 conventions (`ruff`, line length 120)
- Use strict type annotations for all public APIs
- Keep required runtime dependencies minimal: PyArrow (`>=23.0.1`) and DuckDB (`>=2.0`) are required; NumPy, PyTorch, ADBC, ODBC, and Databricks packages stay cleanly optional
- Native `hyper_tail_flow.py` stays zero-`torch`; PyTorch-dependent code (`tail_flow.py`, `reference_hyper_tail_flow.py`, `hyper_encoder.py`, `regularizers.py`, `predictors.py`, `bijepa.py`) must remain lazily guarded via PEP 562 `__getattr__` in `event_jepa_cube/__init__.py`
- Update relevant guides under [`docs/`](docs/README.md) and [`CHANGELOG.md`](CHANGELOG.md) when adding public APIs
