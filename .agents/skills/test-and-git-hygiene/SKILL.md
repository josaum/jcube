---
name: test-and-git-hygiene
description: "Applies hybrid Test Pyramid/Trophy, F.I.R.S.T., AAA/GWT, Hypothesis/proptest PBT, diff-scoped mutation audits, JCube Python/Rust/Lean verification matrices, Conventional Commits 1.0.0, atomic bisectable PRs, and Solo plus conditional CRediT/CODEOWNERS attribution. Use when designing tests, verifying builds, preparing commits/PRs, or updating attribution. Do not use for pre-mortems or TD-NNN logging (use self-critic-and-debt instead)."
---

# Testing, Multi-Layer Verification, Git & Attribution Hygiene

Guarantee high-signal automated verification across Python, Rust, and Lean 4, maintain a clean bisectable Conventional Commits history, and keep people/team attribution proportional to `josaum/jcube`'s real contributor model.

## When to Use / When Not to Use

- **Use this skill when**:
  - Designing unit, property-based, contract, or regression tests in `tests/` or `rust/src/`.
  - Running JCube's exact CI/local verification commands across Python, Rust, Lean 4, and `.agents/`.
  - Formatting Conventional Commits 1.0.0, structuring atomic bisectable PRs, or configuring `.githooks/commit-msg`.
  - Checking or scaling project attribution (`CITATION.cff`, `Co-Authored-By`, conditional `CODEOWNERS`/CRediT).
- **Do not use this skill when**:
  - Performing adversarial self-critiques, pre-mortems, or `TD-NNN` debt registration — use `/self-critic-and-debt`.
  - Authoring MADR 4.0.0 ADRs, curating `CHANGELOG.md`, or cutting SemVer tags — use `/adr-and-evolution`.
  - Isolating a defect via `git bisect` or Delta Debugging — use `/swe-problem-solving`.

## Step-by-Step Protocol

### Workflow 1 — Test Design & Anti-Coverage-Theater Discipline

1. **Hybrid Test Pyramid / Testing Trophy**:
   - **Static Analysis Base**: `ruff`, torchless `mypy`, `cargo clippy -- -D warnings`, and Lean 4 type/proof checking catch whole bug classes before runtime.
   - **Fast Unit & Property-Based Tests (PBT)**: Majority of behavioral tests; verify mathematical/algebraic/schema invariants.
   - **Integration / Contract Tests**: Arrow IPC round-trips, Rust `cdylib` C ABI parity (`JCUBE_REQUIRE_NATIVE=1`), DuckDB/Mycelia/DB connector contracts, `jcube-fit` vs Python `train_graph` parity.
   - **Thin End-to-End Tests**: Minimal high-signal E2E scenarios (e.g., `tests/e2e_antigravity/`).
2. **F.I.R.S.T. Unit Test Principles**:
   - **Fast** (`<50ms` per unit test), **Isolated** (zero shared mutable state or test-order coupling), **Repeatable** (pinned RNG seeds, offline, injected clocks — zero `sleep()`), **Self-Validating** (deterministic boolean pass/fail), **Timely** (written alongside the behavior).
3. **AAA / Given-When-Then & Observable Contracts**:
   - Structure tests clearly into Arrange/Act/Assert (or Given/When/Then). Assert observable public behavior and invariants — never write mock-mirroring tests coupled to private implementation details.
4. **Mandatory Regression Test & Zero Silent Skipping**:
   - Every bug fix MUST include a minimal regression test that reproduces the defect before the fix and passes after.
   - NEVER add `@pytest.mark.skip`, `pytest.mark.xfail`, or `#[ignore]` without a registered `TD-NNN` / issue ID and explicit rationale (`docs/engineering/TECH_DEBT.md`).
5. **Property-Based Testing (PBT) & Diff-Scoped Mutation Audits**:
   - Use `hypothesis` (Python) and `proptest` (Rust) for algebraic, EVT, bijection, parser, and Arrow round-trip invariants. Always pin shrunk failing counterexamples permanently via `@example(...)` or explicit unit tests.
   - On critical domain diffs, run diff-scoped mutation audits (`mutmut` / `cargo-mutants`) to eliminate weak assertions and AI-generated coverage theater (see [JCube Verification Matrix, Git & Attribution Reference](references/verification-matrix.md)).

### Workflow 2 — JCube Multi-Layer Verification Matrix

Load [JCube Verification Matrix, Git & Attribution Reference](references/verification-matrix.md) and execute **every** required command for touched layers:

- **Python lint, format & torchless typecheck**: `ruff check .`, `ruff format --check .`, `mypy event_jepa_cube/ --ignore-missing-imports`.
- **Rust native crate (always `stable`, `INV-010`)**: `cargo fmt --manifest-path rust/Cargo.toml -- --check`, `cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings`, `cargo test --manifest-path rust/Cargo.toml --locked && cargo build --release --manifest-path rust/Cargo.toml --locked`.
- **Python tests with native Rust enforced**: `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` (add `legacy-model-reference` CPU-torch install ONLY when touching lazy PyTorch reference modules).
- **Lean 4 formal proofs (local)**: `cd lean && lake build` (`0 sorry`, `0 admit`, standard axioms only).
- **Antigravity customizations**: `python3 .agents/scripts/validate_customizations.py --strict`.

### Workflow 3 — Git Usage: Conventional Commits 1.0.0 & Atomic Bisectable PRs

1. **Conventional Commits 1.0.0 Header**:
   - Format: `<type>(<optional-scope>)[!]: <imperative subject ≤72 chars>`
   - Allowed types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
   - Validate via `.githooks/commit-msg` (`git config core.hooksPath .githooks`) or `python3 .agents/scripts/commit_msg_check.py`.
2. **Body & Trailers**: Explain **Why > What**; include `BREAKING CHANGE:`, `Refs:`, and transparent `Co-Authored-By:` trailers when AI-assisted.
3. **Atomic, Bisectable Commits**: One logical change per commit; separate mechanical reformatting/refactors from behavioral changes; every commit on `main` MUST compile and pass core tests (`git bisect` invariant).
4. **Trunk-Based & Small PRs**: Prefer short-lived branches (`<1–2 days`, `≤3` active), focused PRs (`100–250` LOC target, `400` soft cap, split above `1,000`), Conventional Comments (`nit:`, `suggestion:`, `issue:`, `blocking:`), and NEVER force-push `main` (`--force-with-lease` only on private unmerged branches).

### Workflow 4 — Conditional People & Team Attribution

Match attribution ceremony strictly to the real contributor model (full taxonomy in [JCube Verification Matrix, Git & Attribution Reference](references/verification-matrix.md)):

- **Tier 1 — Solo + AI-Provenance (ACTIVE for `josaum/jcube`)**: Sole human author **Dionisio Chiuratto Agourakis** (`josaum`, ORCID `0009-0000-4863-9143`), `LICENSE`, `CITATION.cff` (CFF 1.2.0), and transparent `Co-Authored-By:` AI session provenance — **NO artificial squads, blocking `CODEOWNERS`, or RACI bureaucracy**.
- **Tier 2 — Multi-Person Small Team (Conditional: `≥2` human maintainers)**: Add `.github/CODEOWNERS` + per-area DRI + MADR `deciders`/`consulted`/`informed`.
- **Tier 3 — Multi-Team / Collaborative Research (Conditional)**: Adopt **All Contributors** specification, **CRediT (`ANSI/NISO Z39.104-2022`)** 14 scholarly roles, and lightweight RACI strictly at cross-team boundaries.

## Reference Material

- Read [JCube Verification Matrix, Git & Attribution Reference](references/verification-matrix.md) for the exact path-to-command verification table, Hypothesis/`proptest`/mutation recipes, Conventional Commits & PR sizing rules, and full Tier 1–3 attribution + 14-role CRediT (`ANSI/NISO Z39.104-2022`) taxonomy.

## Verification Checklist

- [ ] Every verification command required for touched layers executed fresh post-edit and exited `0`.
- [ ] Bug fixes include a minimal permanent regression test; zero skipped tests lack `TD-NNN`.
- [ ] Commit message passes Conventional Commits 1.0.0 (`commit_msg_check.py`) with Why > What body.
- [ ] Behavioral changes are isolated from mechanical refactors; history remains `git bisect`-clean.
- [ ] Attribution matches Solo + AI-Provenance reality without synthetic multi-team ceremony.

## Anti-Patterns

- **Coverage Theater**: High line coverage from weak tests that assert only `is not None` or mirror mocks instead of testing contracts.
- **Silent Native Fallback**: Running `pytest` without `JCUBE_REQUIRE_NATIVE=1` when verifying Rust-backed features.
- **Mega-PRs & WIP Chains**: Mixing unrelated refactors, formatting, and features in one unbisectable 1,500-LOC commit.
- **Fake Multi-Team Bureaucracy**: Adding RACI matrices or blocking `CODEOWNERS` to a solo-maintained repository.

## Cross-Skill & Governance Handoffs

- Scientific bug isolation & `git bisect` → `/swe-problem-solving`.
- Pre-PR adversarial review & `TD-NNN` registration → `/self-critic-and-debt` or `.agents/agents/self-critic.md`.
- SemVer release cuts, `CHANGELOG.md`, and manifest sync → `/adr-and-evolution`.
- Session deliverables & milestone DoD closeout → `/session-and-milestone-ops`.
