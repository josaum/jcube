# Martin Fowler Tech Debt Quadrant & 8-Field `TD-NNN` Register Template (JCube)

Standardized policy and copy-paste template for explicit point-in-time technical debt tracking in `docs/engineering/TECH_DEBT.md`.

---

## 1. Martin Fowler Technical Debt Quadrant Policy

| | **Deliberate** | **Inadvertent** |
| :--- | :--- | :--- |
| **Prudent** | **"We must ship now and deal with consequences."**<br>**Policy: ALLOWED ONLY WITH EXPLICIT `TD-NNN`.**<br>Must record all 8 register fields, a concrete Repayment Trigger, and `TODO(TD-NNN)` in code. | **"Now we know how we should have built it."**<br>**Policy: LOG IMMEDIATELY UPON DISCOVERY.**<br>Register as `TD-NNN` and schedule repayment at next touch or milestone planning. |
| **Reckless** | **"We don't have time for design, tests, or invariants."**<br>**Policy: STRICTLY REJECTED.**<br>Never merge. Violates `docs/engineering/INVARIANTS.md` and Evidence-before-completion. | **"What's layering / C ABI panic safety / zero-torch?"**<br>**Policy: REMEDIATE SYSTEMICALLY.**<br>Fix defect and graduate lesson into `.agents/rules/`, linters, hooks, or tests. |

### What Is (and Is Not) Technical Debt
- **IS Technical Debt**: Conscious structural shortcuts, tooling/CI drift (e.g., `ruff target-version = "py39"` vs `requires-python >= 3.11`, 12 legacy files excluded from `ruff`/`mypy`, `rust/Cargo.toml` `0.3.0` vs Python `0.5.1` version divergence, Lean 4 local-only proof build not yet in GitHub CI, missing `tests/conftest.py`/markers, temporary deprecation shims).
- **IS NOT Technical Debt**: Unfixed correctness bugs, invariant violations, unimplemented roadmap features, or missing tests for newly written code.

---

## 2. Copy-Paste 8-Field `TD-NNN` Register Entry (`docs/engineering/TECH_DEBT.md`)

Every entry in `docs/engineering/TECH_DEBT.md` MUST contain all **8 mandatory fields**:

```markdown
### TD-NNN: <Concise, Specific Technical Debt Title>

1. **ID & Status**: `TD-NNN` — `Open` | `In Progress` | `Repaid` | `Accepted-Permanent`
2. **Date & Commit/Ref**: `YYYY-MM-DD` (`<short-sha or PR/milestone ref>`)
3. **Fowler Quadrant**: `Deliberate / Prudent` | `Inadvertent / Prudent` *(never Deliberate / Reckless)*
4. **Context & Rationale**: <Why this shortcut was taken or discovered at this point in time, and what concrete benefit justified deferring the clean fix.>
5. **Affected Files / Modules**: `<exact file paths and symbols, e.g., pyproject.toml:97, rust/Cargo.toml:3>`
6. **Ongoing Cost ("Interest")**: <Measurable friction, risk, maintenance drag, or CI blind spot paid until repaid.>
7. **Repayment Trigger / Condition**: <Exact objective event that forces repayment — e.g., "Before v0.6.0 release cut", "When touching `scale_pipeline_v6.py`", or "When Python 3.11+ syntax is adopted in core modules".>
8. **Owner & Target Milestone**: `<DRI, e.g., @josaum>` — Target `<e.g., v0.6.0 / M<N>>`
```

---

## 3. Mandatory `TODO(TD-NNN)` Code Annotation Conventions

Bare `TODO`, `FIXME`, `HACK`, `WORKAROUND`, or skipped tests without a register/issue ID are **forbidden**.

### Language-Specific Examples
```python
# Python (event_jepa_cube/ or tests/)
# TODO(TD-012): Remove legacy alias after v0.7.0 Expand-and-Contract deprecation window.


@pytest.mark.skip(reason="TD-013: Requires local Lean 4 elan toolchain; tracked for CI runner.")
def test_lean_theorem_parity() -> None: ...
```

```rust
// Rust (rust/src/)
// TODO(TD-014): Replace O(N log N) sort with partial select once profiling shows >10% hot-path share.
```

```lean
-- Lean 4 (lean/TailFlow/) — Note: `sorry` and `admit` are NEVER allowed even with a TD-NNN!
-- TODO(TD-015): Simplify intermediate algebraic lemma proof step without changing theorem statement.
```

### Feature-Flag & Compatibility-Shim Expiration Rule
- Every short-lived feature flag or Expand-and-Contract compatibility shim MUST create a paired `TD-NNN` entry at creation time specifying its exact removal release/trigger.
- Never allow an expired flag or shim to linger past its repayment milestone without an explicit, documented renewal.

---

## 4. Milestone-Boundary Debt Review Checklist

Run this audit at every milestone boundary (linked from `/session-and-milestone-ops` Release Readiness Gate):

- [ ] Inspect every `Open` item in `docs/engineering/TECH_DEBT.md` to check whether its **Repayment Trigger** has fired.
- [ ] Allocate explicit repayment capacity for triggered items (or record an updated rationale & new trigger if consciously deferred).
- [ ] Search the repo for `TODO(TD-` / `FIXME` / `HACK` and confirm:
  - Zero bare untracked `TODO`/`FIXME`/`HACK` comments were introduced.
  - Zero stale `TODO(TD-NNN)` comments still point to `Repaid` entries.
- [ ] Confirm zero `Deliberate / Reckless` shortcuts were merged during the milestone.
