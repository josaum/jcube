# SemVer 2.0.0 Release, Deprecation & Project Identity Sync Checklist (JCube)

Operational checklist for Keep a Changelog 2.0.0 curation, Expand-and-Contract deprecation, SemVer 2.0.0 release cuts, and canonical metadata synchronization in `josaum/jcube`.

---

## 1. Keep a Changelog 2.0.0 & SemVer 2.0.0 Release-Cut Checklist

1. **Draft from Commits, Then Human-Curate (Mandatory)**:
   - Inspect commits since the last tag: `git log <last-tag>..HEAD --oneline`.
   - Draft bullets under `## [Unreleased]` in `CHANGELOG.md`, then **rewrite for downstream users** (impact and migration steps — drop internal noise/typos/WIP churn; never dump raw `git log`).
2. **Enforce Keep a Changelog 2.0.0 Structure**:
   - Strictly use only the 6 canonical subsections (omit empty ones): `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security`.
   - Prefix breaking behavioral/API/schema changes with **`**Breaking:**`** and include a concrete migration snippet.
   - Maintain reverse-chronological order with ISO 8601 dates: `## [X.Y.Z] - YYYY-MM-DD`.
   - Update compare links at the bottom of `CHANGELOG.md` (`[Unreleased]` and `[X.Y.Z]`).
3. **Determine SemVer 2.0.0 Bump (`MAJOR.MINOR.PATCH`)**:
   - `PATCH`: Backwards-compatible bug fixes, doc/typing/packaging fixes.
   - `MINOR`: Backwards-compatible new features or deprecations (for `0.y.z`, document any breaking change explicitly with `**Breaking:**` and migration guide).
   - `MAJOR`: Breaking public API, Arrow schema, or Rust C ABI changes (once `>= 1.0.0`).
4. **Verify Full Gate Before Tagging**:
   - Run the complete touched-layer matrix from `/test-and-git-hygiene` (`ruff check .`, `ruff format --check .`, `mypy event_jepa_cube/ --ignore-missing-imports`, `cargo fmt/clippy/test/build`, `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short`, `cd lean && lake build` if math touched, `python3 .agents/scripts/validate_customizations.py --strict`).
   - Confirm `docs/engineering/TECH_DEBT.md` triggered repayments were reviewed.
5. **Sync Canonical Identity & Version Manifests** (see §3 Matrix below).
6. **Create Annotated Tag & Trigger Release Wheels**:
   ```bash
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin main --follow-tags
   ```
   - Pushing a `v*` tag triggers `.github/workflows/wheels.yml`, building 5 native platform wheels (`macos-arm64` & `macos-x86_64` on `macos-15`, `linux-x86_64` on `ubuntu-latest`, `linux-arm64` on `ubuntu-24.04-arm`, `win-amd64` on `windows-latest`) plus `py3-none-any` and sdist.

---

## 2. Expand-and-Contract Deprecation Checklist (Hyrum's Law)

Audit **all observable contracts** before removing or altering behavior: Python `__all__` exports, function signatures/defaults, Arrow IPC column names/types, Rust `#[no_mangle] pub extern "C"` symbols (`jcube_graph_abi_version`), `jcube-fit` CLI flags, and exception classes.

- [ ] **Phase 1 — Expand**: Add new API/column/symbol alongside legacy contract; keep existing tests green.
- [ ] **Phase 2 — Deprecate**:
  - Emit `DeprecationWarning` naming exact replacement, target removal version, and migration step.
  - Add bullet under `### Deprecated` in `CHANGELOG.md`.
  - Log a `TD-NNN` removal entry in `docs/engineering/TECH_DEBT.md` with target removal milestone and `TODO(TD-NNN)` at the compatibility shim.
- [ ] **Phase 3 — Migrate**: Keep legacy path working through the documented deprecation window and update docs/examples to the new contract.
- [ ] **Phase 4 — Contract**: Remove legacy path in the scheduled release, document `**Breaking:**` + migration in `CHANGELOG.md`, and mark the linked `TD-NNN` as `Repaid`.

---

## 3. JCube Project Identity & Manifest Sync Matrix

Canonical Project Identity (Title, North-Star Vision, Description, Explicit Non-Goals, Attribution Policy) lives in `docs/engineering/CHARTER.md` (Single Source of Truth). Check **every** row below on identity updates or releases:

| File | Authoritative Role | Verified Sync Rule & Current Nuances |
| :--- | :--- | :--- |
| `docs/engineering/CHARTER.md` | Canonical Identity SSoT | Update Title, Vision, Description, Non-Goals, or Attribution Policy here **first**. |
| `AGENTS.md` | Always-on Antigravity index | Keep Identity summary & verified commands synced (stay `<8 KB`). |
| `pyproject.toml` | Python package manifest | Sync `version` (currently `0.5.1`), `description`, `urls`; keep zero-`torch` required deps (`pyarrow>=23.0.1`, `duckdb>=2.0`). |
| `event_jepa_cube/__init__.py` | Runtime `__version__` | Must match `pyproject.toml` `version` verbatim (currently `"0.5.1"`). |
| `rust/Cargo.toml` | Rust crate `jcube-arrow-ipc` | **Verified nuance**: currently `version = "0.3.0"` while Python is `0.5.1`. Confirm explicitly whether Rust crate follows independent semver or lockstep bump before tagging; never leave drift accidental. |
| `CHANGELOG.md` | User-facing release history | Move `## [Unreleased]` into `## [X.Y.Z] - YYYY-MM-DD` and update compare links. |
| `README.md` | Landing page & quickstart | Sync Title, positioning, badges, quickstart, and version references. |
| `CITATION.cff` | CFF 1.2.0 software citation | Sync `version` (`0.5.1`), `date-released`, `title`, ORCID `0009-0000-4863-9143`, and DOIs; validate with `cffconvert --validate` when installed. |
| `.zenodo.json` | Zenodo publication metadata | **CRITICAL PREPRINT NUANCE**: currently `upload_type: "publication"`, `publication_type: "preprint"`, `license: "cc-by-4.0"`, `version: "1.0.0"` (tracks the *HyperPlatonic POT-JEPA* preprint, NOT software semver). Verify creator/ORCID/repo links, and **ONLY bump `.zenodo.json` `version` on a new preprint deposit — NEVER blindly overwrite during routine Python software releases!** |
| `.well-known/agent-card.json` | Structured capability card | Sync `version` (`"0.5.1"`), `description`, capabilities, and documentation links. |
| `llms.txt`, `.well-known/llms.txt`, `llms-full.txt` | AI/LLM discovery indices | Sync version references, module inventory, and doc paths. |
| `docs/README.md` | Documentation hub index | Sync version heading (`v0.5.1`) and verify every guide/governance link resolves. |
