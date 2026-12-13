---
trigger: glob
globs: "**/event_jepa_cube/**/*.py, **/scripts/**/*.py, **/examples/**/*.py, **/.agents/**/*.py"
description: "Enforce JCube Python 3.11+ typing, PEP 562 lazy torch imports, ruff formatting, mypy torchless parity, public __all__ exports, and stdlib-only agent scripts."
---

# Python Coding Standards (`event_jepa_cube`, `scripts`, `examples`, `.agents`)

This rule activates automatically for Python files across the package, scripts, examples, and Antigravity automation scripts.

## 1. Python Version, Formatting & Lint (`pyproject.toml`)

- **Runtime Target:** Package requires Python `>=3.11` (CI tests `3.11` and `3.12`). Use `from __future__ import annotations` and clean modern type syntax (`list[str]`, `dict[str, Any]`, `X | None`).
- **Ruff Alignment:** `pyproject.toml` configures `ruff` with `line-length = 120`, `select = ["E", "F", "I", "UP", "B"]`, and legacy `target-version = "py39"` (tracked tech debt — keep code compatible with both `ruff` and `mypy` `python_version = "3.11"`).
- **Whole-Repo Coverage:** `ruff check .` and `ruff format --check .` scan `event_jepa_cube/`, `scripts/`, `examples/`, `tests/`, AND `.agents/**/*.py`. Run both after every Python edit.
- **No Exclude Creep:** Never add new modules to `ruff.extend-exclude` or `mypy.exclude` in `pyproject.toml` (the 12 existing legacy/GPU scripts are historical tech debt, not a precedent for new code).

## 2. Strict Typing & Torchless `mypy` Parity

- **Strict Signatures:** `pyproject.toml` enables `disallow_untyped_defs = true` and `warn_return_any = true` on `event_jepa_cube/`. Every public and internal function or method MUST carry full parameter and return type annotations.
- **Torchless CI Typecheck:** CI runs `mypy event_jepa_cube/ --ignore-missing-imports` in a **torchless** `.[test]` environment. Guard optional `torch`, `scipy`, `numpy`, `adbc`, `pyodbc`, `databricks`, `mlflow`, and `fastapi` imports cleanly using `TYPE_CHECKING` or `try/except ImportError` (`pyarrow>=23.0.1` and `duckdb>=2.0` are required core dependencies, though legacy connectors in `__init__.py` retain defensive `ImportError` guards for bare un-installed environments).
- **Avoid `Any` Leaks:** Do not allow untyped optional decorators (such as `@torch.no_grad()` when `torch` is absent) or bare `dict`/`list` annotations to leak `Any` into public return types.

## 3. Zero-`torch` Import Hygiene & Public API Surface

- **Minimal Required Dependencies:** Core runtime requires strictly `pyarrow>=23.0.1` and `duckdb>=2.0`. Optional dependencies (`numpy`, `scipy`, `torch`, `adbc`, `pyodbc`, `databricks`, `mlflow`, `fastapi`) MUST degrade gracefully or raise an actionable `ImportError` explaining the exact install command at call time.
- **PEP 562 Lazy PyTorch Exports:** Never import `torch` at module top level in `event_jepa_cube/__init__.py` or any core/native/Arrow/ontology/identity module (`hyper_tail_flow.py`, `native_graph.py`, `native_learning.py`, `arrow_ipc.py`, `ontology.py`, `identity.py`, `embedding_artifact.py`, `legacy_checkpoint.py`). Register every PyTorch-dependent public symbol in `_LAZY_TORCH_EXPORTS` inside `event_jepa_cube/__init__.py` so `__getattr__` resolves and caches it lazily.
- **Explicit Public Exports (`__all__` vs. `_LAZY_TORCH_EXPORTS`):** Export every new eager public zero-`torch` class, function, or constant in `event_jepa_cube/__init__.py`'s `__all__` and document it in `docs/`. Register PyTorch-dependent public symbols strictly in `_LAZY_TORCH_EXPORTS` — and **NOT** in `__all__` — so `from event_jepa_cube import *` and `__all__` introspection never trigger eager `torch` loading (`INV-002`).

## 4. Native Rust FFI, Artifacts & Generated Files

- **ctypes C-ABI Discipline (`arrow_ipc.py`, `native_graph.py`, `native_learning.py`):**
  - Mirror Rust `#[repr(C)]` structs (`_IpcBuffer`, `_TensorFileLayout`, `_StreamingEmaResult`) field-for-field with exact C types.
  - Always release Rust-allocated `IpcBuffer` handles via `jcube_ipc_free_buffer` inside a `try/finally` block so exceptions never leak native memory.
  - Verify `jcube_graph_abi_version() == 1` when loading graph symbols, and honor `JCUBE_NO_RUST=1` wherever a Python reference fallback exists.
- **Artifact & Security Hygiene:**
  - Use `embedding_artifact.py` (Arrow IPC, exclusive `"xb"` mode, non-empty/unique external node IDs) for embedding persistence.
  - Never call `pickle.load` or `torch.load(..., weights_only=False)` on untrusted or legacy `.pt` files; use `legacy_checkpoint.py` (`pickletools.genops`).
- **Generated Policies:** Do not hand-edit generated files such as `event_jepa_cube/flight_compression.py`.

## 5. `.agents/scripts/*.py` Automation Standards

- All Python scripts under `.agents/scripts/` MUST be **stdlib-only Python 3.11+** (zero third-party imports such as `yaml`, `tomlkit`, or `requests`) so Antigravity hooks and validators run in any bare environment.
- Hook scripts invoked by `.agents/hooks.json` (e.g., `pre_tool_guard.py`) MUST read JSON from `stdin`, write strict camelCase protojson (`{}` or `{"decision": "deny", "reason": "..."}`) to `stdout`, and exit `0` on valid invocation.
- Every script under `.agents/scripts/` MUST pass `ruff check .` and `ruff format --check .`.

## 6. Code Hygiene & Cross-References

- Never create bare `TODO`, `FIXME`, `HACK`, or `WORKAROUND` comments — always link an entry from `docs/engineering/TECH_DEBT.md`: `TODO(TD-NNN): <concise reason>`.
- Avoid broad bare `except:` clauses; catch narrow exceptions and attach contextual diagnostics.
- Avoid dumping-ground modules (`utils.py`, `helpers.py`, `misc.py`).
- Before completing Python changes, run `ruff check .`, `ruff format --check .`, `mypy event_jepa_cube/ --ignore-missing-imports`, and `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short`, and use `/test-and-git-hygiene` or `/self-critic-and-debt` as needed.
