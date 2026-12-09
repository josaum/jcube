# Contributing to JCube (`event-jepa-cube`)

JCube (`event-jepa-cube`) supports **Python 3.11–3.12**. Use the `.[test]` extra for a complete
local test environment, `.[all]` when working on PyTorch-dependent features (`TailFlow`,
`HyperTailFlow`, `HyperPlatonicEncoder`, JEPA regularizers), or `.[db]` / `.[databricks-mlflow]`
for optional database & Databricks connectors.

## Development Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/josaum/jcube.git
   cd jcube
   ```

2. Install in development mode:
   ```bash
   pip install -e ".[test]"
   ```

3. For PyTorch-dependent features (`TailFlow`, `HyperTailFlow`, regularizers):
   ```bash
   pip install -e ".[all]"
   ```

4. Optional database / Databricks extras:
   ```bash
   pip install -e ".[db]"                 # ADBC Arrow drivers + pyodbc fallback
   pip install -e ".[databricks-mlflow]"  # Databricks SDK, SQL Connector, MLflow UC
   ```

## Running Tests & Formal Proofs

```bash
python -m pytest tests/ -q
```

If you modify mathematical definitions or proofs under `lean/`:

```bash
cd lean && lake build
```

## Code Quality

Before submitting a PR, ensure:

```bash
ruff check .
ruff format --check .
mypy event_jepa_cube/ --ignore-missing-imports
```

Note that CI runs `mypy` in a **torchless** environment (`.[test]`), so modules with optional
PyTorch dependencies must guard imports cleanly and avoid leaking `Any` from `@torch.no_grad()`.

## Pull Request Process

1. Create a feature branch from `main`
2. Make your changes with clear commit messages
3. Add tests for new functionality (mirroring `tests/test_<module>.py`)
4. Ensure all local checks pass and wait for `lint`, `test (3.11)`, `test (3.12)`, and `test-torch` CI jobs to go green
5. Submit a PR with a description of the changes and the validation performed

## Code Style

- Follow PEP 8 conventions (`ruff`, line length 120)
- Use strict type annotations for all public APIs
- Keep required runtime dependencies minimal: PyArrow and DuckDB are required; NumPy, PyTorch, ADBC, ODBC, and Databricks packages stay cleanly optional
- PyTorch-dependent code (`tail_flow.py`, `hyper_tail_flow.py`, `hyper_encoder.py`, `regularizers.py`, `predictors.py`, `bijepa.py`) must remain lazily guarded in `event_jepa_cube/__init__.py`
- Update relevant guides under [`docs/`](docs/README.md) and [`CHANGELOG.md`](CHANGELOG.md) when adding public APIs
