# Milestone Charter & Release Readiness Gate Template (JCube)

Use this template for every major milestone in `docs/engineering/ROADMAP_AND_MILESTONES.md`.

---

## 1. Copy-Paste Milestone Charter Template

```markdown
## Milestone M<N>: <Concise Milestone Title> (Target: `vX.Y.Z`)

- **Status**: `PLANNED` | `IN_PROGRESS` | `BLOCKED` | `DONE` | `DEFERRED`
- **DRI (Directly Responsible Individual)**: `<Dionisio Chiuratto Agourakis (@josaum) or assigned DRI>`
- **Target Window / Timebox**: `YYYY-MM-DD` → `YYYY-MM-DD`
- **Related Records**: `RFC-NNNN`, `ADR-NNNN`, `HYP-NNN`, `TD-NNN`

### 1. Objective
<2–3 sentences stating the concrete user-visible or architectural capability this milestone delivers and how it advances `docs/engineering/CHARTER.md`.>

### 2. Explicit Non-Goals (Scope Guardrails)
1. Will **NOT** <adjacent feature intentionally deferred to a later milestone>.
2. Will **NOT** <out-of-scope refactor or dependency expansion>.
3. Will **NOT** relax any invariant in `docs/engineering/INVARIANTS.md` without an accepted ADR.

### 3. Dependencies
| Dependency | Type (Upstream Milestone / Toolchain / Data / External) | Status | Fallback / Mitigation |
| :--- | :--- | :--- | :--- |
| `<e.g., Rust stable + Arrow 58.3.0>` | Toolchain | Ready | Enforced via `rust-toolchain.toml` (`stable`) & `rust/Cargo.lock` |
| `<e.g., Validated HYP-NNN spike>` | Upstream Research | Pending | Defer feature behind timebox if falsified |

### 4. Risk Register (Seeded via Gary Klein 7-Step Pre-Mortem)
| Risk | Likelihood | Impact | Concrete Mitigation / Preventive Guardrail | Owner |
| :--- | :--- | :--- | :--- | :--- |
| `<e.g., Accidental eager torch import>` | Medium | High | Torchless `.[test]` CI + `tests/test_native_learning.py` (`test_native_calls_do_not_load_torch`, `test_every_published_extra_is_free_of_torch_dependencies`) | DRI |
| `<e.g., GPU run collapse / wasted spend>` | Medium | High | Mandatory 4-step `docs/V63_PREFLIGHT.md` smoke gate | DRI |

### 5. Binary Verifiable Exit Criteria (Definition of Done)
> **Rule**: Every row MUST be objectively pass/fail via an exact command or verifiable artifact check. Subjective adjectives ("clean", "polished", "fast enough") are forbidden.

| # | Exit Criterion | Exact Verification Command / Check | Pass Condition | Fresh Evidence (Commit & Result) |
|---:|---|---|---|---|
| 1 | Python lint, format & torchless types | `ruff check . && ruff format --check . && mypy event_jepa_cube/ --ignore-missing-imports` | Exit `0`, 0 errors | `<pending / sha + pass>` |
| 2 | Rust fmt, clippy & unit tests | `cargo fmt --manifest-path rust/Cargo.toml -- --check && cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings && cargo test --manifest-path rust/Cargo.toml --locked` | Exit `0`, all tests pass | `<pending / sha + pass>` |
| 3 | Native Python test suite | `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` | Exit `0`, 0 failures | `<pending / sha + pass>` |
| 4 | Lean 4 proofs (if math touched) | `cd lean && lake build` | Exit `0`, `0 sorry`, standard axioms | `<N/A or sha + pass>` |
| 5 | Antigravity customizations | `python3 .agents/scripts/validate_customizations.py --strict` | Exit `0` | `<pending / sha + pass>` |
| 6 | Feature-specific acceptance test | `<exact command or artifact check>` | `<exact binary threshold>` | `<pending / sha + pass>` |

### 6. Scope-Change Protocol
Any addition or removal of an Exit Criterion after status becomes `IN_PROGRESS` MUST record the date, rationale, and impact on the target window directly in this charter (and log a Y-Statement in `docs/adr/DECISION_LOG.md` if architectural).
```

---

## 2. Release Readiness Gate Checklist (Mandatory Before Marking `DONE`)

Do NOT mark a milestone `DONE` or cut a release tag until every applicable box is verified with fresh post-edit evidence:

- [ ] **Binary Exit Criteria**: 100% of rows in §5 executed post-final-edit with exact exit codes and counts recorded.
- [ ] **Invariants Verified**: Zero regressions across `docs/engineering/INVARIANTS.md` (`INV-NNN`).
- [ ] **Adversarial Self-Critic Pass**: Completed 5-point Self-Critic audit (`/self-critic-and-debt` or read-only `.agents/agents/self-critic.md`) with zero unresolved `BLOCKER` findings.
- [ ] **Technical Debt Reviewed**: Audited `docs/engineering/TECH_DEBT.md` — repaid items whose Repayment Trigger fired, registered any newly accepted deliberate/prudent shortcuts as `TD-NNN`, and removed stale `TODO(TD-NNN)` comments for paid debt.
- [ ] **Changelog Curated**: `CHANGELOG.md` updated following Keep a Changelog 2.0.0 (human-curated user impact under the 6 canonical sections).
- [ ] **Rollback & Migration Documented**: Breaking or schema-changing milestones document Expand-and-Contract migration and concrete rollback steps.
- [ ] **Session Log Closed**: Final 5-field entry appended to `docs/engineering/SESSION_LOG.md`.
