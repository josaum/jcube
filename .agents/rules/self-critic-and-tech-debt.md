---
trigger: model_decision
description: "Apply before claiming task or milestone completion, during code or plan review, when logging technical debt or TODOs, or when running postmortems and lessons."
---

# Self-Critic Verification & Explicit Point-in-Time Technical Debt

This rule enforces evidence-backed completion, adversarial self-review, cognitive bias hygiene, transparent technical-debt accounting, and compounding lessons learned in `josaum/jcube`.

## 1. Evidence Before Completion (Non-Negotiable Tier-5 Gate)

- Never claim a task, bug fix, refactor, or milestone is complete without running **fresh post-edit verification commands** (such as `ruff check .`, `ruff format --check .`, `mypy event_jepa_cube/ --ignore-missing-imports` [`INV-009`], `cargo fmt/clippy/test` [`INV-010`], `JCUBE_REQUIRE_NATIVE=1 pytest` [`INV-008`], and `python3 .agents/scripts/validate_customizations.py --strict` [`INV-012`]) and citing observed exit codes and key outputs.
- Outputs captured *before* your final file edit are stale and invalid.
- If a check cannot be executed in the current environment (for example, `cd lean && lake build` when `lean` is not installed, or `pytest` in a bare container missing `.[test]`), explicitly declare the unverified gap and exact command required — never imply or fabricate a passing run.

## 2. Mandatory 5-Point Adversarial Self-Critic Pass

Before signing off on any non-trivial code change, RFC, design plan, or milestone deliverable, run all five adversarial checks:

1. **Pre-Mortem (Gary Klein):** Imagine this change failed painfully 6 months from now — list the top 3 concrete failure causes and confirm each has a concrete mitigation or guard.
2. **Steelman:** Articulate the strongest honest case for the best rejected alternative (never strawman).
3. **Edge & Failure Modes:** Audit empty/null/duplicate inputs, non-finite floats (`NaN`/`Inf`), small-sample or negative-$\xi$ EVT regimes, Rust FFI / Arrow ownership boundaries, 10×–100× scale, partial failures, and rollback paths.
4. **Invariant & Debt Audit:** Verify zero registered `INV-NNN` invariants (`docs/engineering/INVARIANTS.md`) were weakened and zero untracked technical debt was smuggled in.
5. **Cognitive Bias Audit:** Explicitly check four failure-prone biases:
   - *Confirmation Bias:* Did I actively try to break my own implementation?
   - *Sunk Cost Fallacy:* Am I preserving convoluted code only because it took effort to write?
   - *Anchoring:* Did I fixate on my initial hypothesis instead of following contradictory evidence?
   - *Over-Engineering / Premature Optimization:* Is every abstraction justified by a real current requirement?

For high-impact architectural changes, releases, or milestone gates, run the full 7-step **Gary Klein Pre-Mortem** and/or invoke the read-only `self-critic` custom subagent (`.agents/agents/self-critic.md`) to break single-context confirmation bias.

## 3. Explicit Point-in-Time Technical Debt (`docs/engineering/TECH_DEBT.md`)

- **Martin Fowler Technical Debt Quadrant Policy:**
  - *Deliberate & Prudent:* **Permitted ONLY when explicitly registered** in `docs/engineering/TECH_DEBT.md` with a concrete repayment trigger before merging.
  - *Deliberate & Reckless:* **Rejected** — never ship unguarded shortcuts, disabled checks, or silently skipped tests to save minutes.
  - *Inadvertent & Prudent:* Register immediately upon discovery; schedule repayment when next touching the module or during milestone planning.
  - *Inadvertent & Reckless:* Remediate systematically via rules, linters, hooks, and tests so the entire class of error cannot recur.
- **Eight Mandatory Fields per `TD-NNN` Entry:**
  1. `ID` (`TD-NNN`) & `Status` (`Open` | `In Progress` | `Repaid` | `Accepted-Permanent`)
  2. `Date & Commit/Ref` (point-in-time provenance when accepted)
  3. `Fowler Quadrant`
  4. `Context & Rationale` (why this tradeoff was chosen now)
  5. `Affected Files / Modules`
  6. `Ongoing Cost ("Interest")`
  7. `Repayment Trigger / Condition` (measurable condition or threshold)
  8. `Owner & Target Milestone`
- **Code Cross-Reference Rule:** Every new `TODO`, `FIXME`, `HACK`, `WORKAROUND`, or skipped test MUST carry a linked tracking ID: `TODO(TD-NNN): <concise reason>` (or `TODO(#issue)`). Bare untracked `TODO`s are prohibited. When repaying a debt item, delete stale `TODO(TD-NNN)` markers and update `docs/engineering/TECH_DEBT.md` to `Repaid` with the closing commit reference.

## 4. Blameless Postmortems & Compounding Lessons Learned

- After major bugs, failed GPU runs, or regressions, record a **Google SRE Blameless Postmortem** (following JCube's `docs/V5_POSTMORTEM.md`: systemic causes, quantitative deltas, zero personal blame, tracked remediation actions).
- Curate durable takeaways in `docs/engineering/LESSONS_LEARNED.md` and graduate recurring lessons into automated lints, tests, rules, or `.agents/hooks.json` guards.

## 5. On-Demand Skill & Subagent

Invoke `/self-critic-and-debt` (7-step Pre-Mortem, 5-point self-critic rubric, `TD-NNN` creation/repayment) or spawn `.agents/agents/self-critic.md` for independent read-only adversarial review.
