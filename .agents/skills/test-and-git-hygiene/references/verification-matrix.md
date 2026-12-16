# JCube Verification Matrix, Git Hygiene & Attribution Reference

Exact CI-verified commands, PBT/mutation recipes, Conventional Commits & PR sizing rules, and the Conditional Attribution Scaling + CRediT (`ANSI/NISO Z39.104-2022`) taxonomy for `josaum/jcube`.

---

## 1. JCube Layer-to-Command Verification Matrix

Every command below matches `.github/workflows/ci.yml`, `.github/workflows/wheels.yml`, `pyproject.toml`, `rust/Cargo.toml`, and `lean/lakefile.toml`. Note: **every optional extra (`test`, `train`, `all`) resolves with ZERO PyTorch** — there is NO `.[torch]` extra.

| Changed Path / Layer | Required Exact Commands | Notes / CI Parity |
| :--- | :--- | :--- |
| **Any `.py` file anywhere** (incl. `.agents/scripts/`, `tests/`) | `ruff check .`<br>`ruff format --check .` | Line length `120`, rules `E, F, I, UP, B` (`lint` CI job). |
| **`event_jepa_cube/**`** (core zero-`torch` Python) | `pip install -e ".[test]"`<br>`mypy event_jepa_cube/ --ignore-missing-imports`<br>`JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` | `mypy` runs **torchless** (`python_version = "3.11"`, `disallow_untyped_defs = true`). `hyper_tail_flow.py` is zero-`torch` native. |
| **Lazy PyTorch reference modules** (`tail_flow.py`, `reference_hyper_tail_flow.py`, `hyper_encoder.py`, `regularizers.py`, `predictors.py`, `bijepa.py`) | `pip install -e ".[all]" torch transformers peft accelerate torch-geometric --extra-index-url https://download.pytorch.org/whl/cpu`<br>`JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` | Exact CI job name: **`legacy-model-reference`** (Python 3.11 + Rust `stable`). Must NEVER make `import event_jepa_cube` eagerly import `torch`. |
| **`rust/**`** (`jcube-arrow-ipc` + `jcube-fit`, always `stable` per `INV-010`) | `cargo fmt --manifest-path rust/Cargo.toml -- --check`<br>`cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings`<br>`cargo test --manifest-path rust/Cargo.toml --locked && cargo build --release --manifest-path rust/Cargo.toml --locked` | Also verify standalone CLI when touching `learning.rs`/`jcube-fit.rs`:<br>`cargo run --release --locked --manifest-path rust/Cargo.toml --bin jcube-fit -- EDGES.arrow EMBEDDINGS.arrow 32 3 42` |
| **`lean/**`** or mathematical equations (`TailFlow`, EVT, temporal fold) | `cd lean && lake build` | Local gate (`elan` + `leanprover/lean4:v4.36.0` + Mathlib `v4.36.0`): `0 sorry`, `0 admit`, standard axioms only (`0` axioms on `causal_fold_zero_lookahead`). |
| **Multi-target wheels / packaging** | `python3 scripts/build_wheels.py --targets host` | CI `.github/workflows/wheels.yml` builds 5 native targets: `macos-arm64` & `macos-x86_64` (`macos-15`), `linux-x86_64` (`ubuntu-latest`), `linux-arm64` (`ubuntu-24.04-arm`), `win-amd64` (`windows-latest`). |
| **`.agents/**`, `AGENTS.md`, `docs/{engineering,adr,research}/`** | `python3 .agents/scripts/validate_customizations.py --strict`<br>`ruff check . && ruff format --check .` | Stdlib-only Python 3.11+ validator checking all Antigravity contracts. |
| **GPU training pipelines** (`scale_pipeline_v6.py`, etc.) | `modal run event_jepa_cube/scale_pipeline_v6.py --action smoke` | Must clear all 4 steps in `docs/V63_PREFLIGHT.md` before paid GPU runs. |

---

## 2. Property-Based Testing (PBT) & Diff-Scoped Mutation Audits

### Python (`hypothesis`) & Rust (`proptest`) Patterns
- **Target properties**: round-trip serialization (`Arrow IPC → Rust → Arrow IPC`), bijection invertibility (`f⁻¹(f(x)) ≈ x`), monotonic EVT exceedance bounds (`raw_exceedances < 20`), causal fold invariance to future events, deterministic SHA-256 `stable_node_key`.
- **Counterexample Pinning**: Whenever `hypothesis` or `proptest` shrinks a failing seed, commit the shrunk case permanently via `@hypothesis.example(...)` or an explicit `#[test]` regression case.

### Diff-Scoped Mutation Audits (Anti-Coverage-Theater)
Run mutation audits strictly scoped to changed critical domain files (never unbounded full-repo runs in CI):
- **Python**: `mutmut run --paths-to-mutate event_jepa_cube/<changed_module>.py`
- **Rust**: `cargo mutants --manifest-path rust/Cargo.toml --in-diff <(git diff main)`
- **Triage Policy**: For every surviving mutant in modified lines, either (a) add a stronger contract assertion that kills it, or (b) confirm it is a semantically equivalent mutant / logging-only line.

---

## 3. Conventional Commits 1.0.0 & Atomic PR Reference

### Header Grammar & SemVer Mapping
`<type>(<optional-scope>)[!]: <imperative subject ≤72 chars>`

| Type | SemVer Impact | Typical JCube Scope Examples |
| :--- | :--- | :--- |
| `fix` | `PATCH` | `fix(tail-analytics): guard negative xi regime classification` |
| `feat` | `MINOR` | `feat(rust-learning): add deterministic jcube-fit CLI trainer` |
| `<type>!` or `BREAKING CHANGE:` footer | `MAJOR` (or pre-1.0 documented `MINOR`) | `feat(artifact)!: require explicit node_vocab on matrix load` |
| `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `style`, `revert` | `None` (unless breaking) | `docs(adr): record MADR 4.0.0 engineering OS` |

### Local Hook Setup & Validator
```bash
git config core.hooksPath .githooks
printf 'feat(rust): add catch_unwind guard\n' | python3 .agents/scripts/commit_msg_check.py --stdin
```

### Atomic PR Sizing & Conventional Comments
- **Target size**: `100–250` LOC diff; **soft cap**: `400` LOC; **hard split**: `>1,000` LOC (except generated lockfiles/data).
- **Conventional Comments prefixes**: `blocking:` (must resolve), `issue:` (defect/risk), `suggestion:` (concrete alternative), `nit:` (non-blocking style), `praise:` (explicit positive reinforcement).

---

## 4. Conditional People & Team Attribution Scaling

Strictly match attribution overhead to the repository's actual contributor nature (`docs/engineering/CHARTER.md`):

| Tier | Trigger Condition | Active Status in `josaum/jcube` | Required Attribution & Governance Practices |
| :--- | :--- | :--- | :--- |
| **Tier 1: Solo + AI-Provenance** | 1 human maintainer (with optional AI coding assistants) | **ACTIVE** (`Dionisio Chiuratto Agourakis`, `josaum`, ORCID `0009-0000-4863-9143`, 122/122 human commits) | `LICENSE` (MIT), `CITATION.cff` (CFF 1.2.0 + ORCID + Zenodo DOIs), transparent `Co-Authored-By:` trailers for AI-assisted commits. **Do NOT add blocking `CODEOWNERS` or RACI ceremony.** |
| **Tier 2: Small Team** | `≥2` active human maintainers | Conditional (Dormant) | Add `.github/CODEOWNERS` (remember GitHub rules: **last-match-wins**, listed owners **must have write access**, **draft PRs skip auto-assignment**), single DRI per milestone/RFC, pairing `Co-authored-by:`, MADR `deciders`/`consulted`/`informed`. |
| **Tier 3: Multi-Team / Research Consortium** | Multiple teams, OSS community, or multi-author scholarly papers | Conditional (Dormant) | Adopt **All Contributors** specification (crediting docs, design, review, bug reports, infra), **CRediT (`ANSI/NISO Z39.104-2022`)** contributor roles in `CITATION.cff` and preprints, and lightweight **RACI** strictly for cross-team interfaces and release gates. |

### Complete CRediT (`ANSI/NISO Z39.104-2022`) 14-Role Taxonomy (For Tier 3 / Multi-Author Papers)
1. **Conceptualization**
2. **Data curation**
3. **Formal analysis**
4. **Funding acquisition**
5. **Investigation**
6. **Methodology**
7. **Project administration**
8. **Resources**
9. **Software**
10. **Supervision**
11. **Validation**
12. **Visualization**
13. **Writing – original draft**
14. **Writing – review & editing**
