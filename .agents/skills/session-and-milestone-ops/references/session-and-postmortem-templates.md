# Session Log, Blameless Postmortem & Lessons Learned Templates (JCube)

Copy-paste templates for `docs/engineering/SESSION_LOG.md`, Google SRE Blameless Postmortems, and `docs/engineering/LESSONS_LEARNED.md` promotion.

---

## 1. 5-Field Session-by-Session Deliverables Log (`docs/engineering/SESSION_LOG.md`)

Append one compact entry at the end of every substantial work session. Keep all 5 fields exact and concise.

### Copy-Paste Template
```markdown
## YYYY-MM-DD — <Short Descriptive Session Topic>

1. **Goal**: <Single concrete objective for this session.>
2. **Deliverables (files/commits)**: <Exact files created/modified and commit SHA(s) or branch ref.>
3. **Decisions Made**: <Key design/process decisions; cite `ADR-NNNN`, `DECISION_LOG.md`, `HYP-NNN`, or `TD-NNN` if created.>
4. **Verification Commands & Outcomes**: <Exact post-edit commands executed + observed exit codes/counts (e.g., `ruff check .` exit 0; `cargo test --manifest-path rust/Cargo.toml --locked` 22/22 pass).>
5. **Next Concrete Step / Blockers**: <Single unambiguous next action for the following session, plus any active blockers.>
```

### JCube-Realistic Worked Example
```markdown
## 2026-12-12 — Pure-Rust CPU Graph Trainer (`jcube-fit`) & Keyed Arrow Artifacts

1. **Goal**: Eliminate pickle checkpoint loading and ship a deterministic pure-Rust graph trainer matching Python `train_graph` over keyed Arrow IPC.
2. **Deliverables (files/commits)**: `rust/src/learning.rs`, `rust/src/bin/jcube-fit.rs`, `event_jepa_cube/native_learning.py`, `event_jepa_cube/embedding_artifact.py`, `event_jepa_cube/legacy_checkpoint.py`, `event_jepa_cube/identity.py` (commits `a6f2883`..`b1f7542`).
3. **Decisions Made**: Standardize external node alignment on `external-sha256-v1` SHA-256 keys (`identity.py`) and read legacy `.pt` files solely via `pickletools.genops()` bytecode disassembly (never `pickle.loads`).
4. **Verification Commands & Outcomes**: `ruff check .` (exit 0); `cargo test --manifest-path rust/Cargo.toml --locked` (22/22 pass); `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short` (exit 0).
5. **Next Concrete Step / Blockers**: Backfill `CHANGELOG.md` `[Unreleased]` entries and reconcile `rust/Cargo.toml` (`0.3.0`) vs Python (`0.5.1`) version policy before `v0.6.0`.
```

---

## 2. Google SRE Blameless Postmortem Template

Modeled on Google SRE blameless postmortem standards and JCube's existing precedent `docs/V5_POSTMORTEM.md`.

```markdown
# Blameless Postmortem: <Incident / Failure Title> (`PM-YYYY-MM-DD`)

- **Date**: YYYY-MM-DD
- **Author / DRI**: `<Name / Handle>`
- **Status**: `Draft` | `Reviewed` | `Action Items Complete`
- **Duration & Cost**: `<e.g., 18h wall-clock, ~$78 Modal A100 compute, or CI outage duration>`
- **Severity / Scope**: `<Production / Training Run / Release / CI / Local Benchmark>`

> **Blameless Notice**: This postmortem assumes every engineer, script, and agent acted reasonably with the information available at the time. Its sole purpose is diagnosing systemic, architectural, and tooling gaps so this failure class cannot recur.

## 1. Executive Summary
<3–5 sentences: what happened, measurable impact, systemic root cause(s), and key preventive changes.>

## 2. Impact
- **User / Downstream Impact**: <Broken API, wasted compute, delayed release, invalid metrics, etc.>
- **Quantitative Cost**: <Compute dollars, GPU hours, engineering hours, or affected runs/artifacts.>

## 3. Timeline (UTC)
| Time (UTC) | Event / Signal | Action Taken |
| :--- | :--- | :--- |
| `YYYY-MM-DDTHH:MMZ` | <Trigger or deployment/launch> | <Observation> |
| `YYYY-MM-DDTHH:MMZ` | <First anomaly detected> | <Investigation / mitigation> |
| `YYYY-MM-DDTHH:MMZ` | <Containment / rollback / abort> | <Verified stabilization> |

## 4. Trigger & Systemic Root Causes
- **Trigger**: <Immediate event that initiated the failure.>
- **Contributing Systemic Causes**: <Use Ishikawa Fishbone or Fault Tree Analysis from `/swe-problem-structuring` for multi-factor incidents; never reduce a multi-factor incident to a single human error.>

## 5. Reflection
- **What Went Well**: <Fast detection, clean checkpoints, deterministic reproduction, etc.>
- **What Went Wrong**: <Missing smoke gate, conflicting loss terms, absent invariant check, etc.>
- **Where We Got Lucky**: <Near-misses that prevented worse damage and need explicit hardening.>

## 6. Tracked Action Items (Mandatory DRI + Target Milestone)
| ID | Concrete Action (No "be more careful") | Type (`Prevent` / `Detect` / `Mitigate`) | DRI | Target Milestone / Date | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `AI-1` | <e.g., Add mandatory cheap L4 `--action smoke` gate (`docs/V63_PREFLIGHT.md`)> | Prevent | `@josaum` | `v0.6.0` | Open |
| `AI-2` | <e.g., Add automated epoch-1 downstream probe abort check> | Detect | `@josaum` | `v0.6.0` | Open |

## 7. Lessons Promoted
- Promoted to `docs/engineering/LESSONS_LEARNED.md` as `LL-NNN` and graduated to `<rule / skill / hook / test>`.
```

---

## 3. Compounding Lessons Learned (`LL-NNN`) & `/learn` Promotion

Append to `docs/engineering/LESSONS_LEARNED.md` whenever a failure, debugging surprise, or recurring review finding reveals a reusable principle.

```markdown
### LL-NNN: <Short Actionable Lesson Title>

- **Date**: YYYY-MM-DD
- **Source**: `<Postmortem PM-... | Session YYYY-MM-DD | Debugging Bug | PR #...>`
- **Failure Mode / Anti-Pattern**: <What went wrong or what trap wastes time/compute.>
- **Systemic Rule / Practice**: <Exact concrete rule to follow from now on.>
- **Graduated Guardrail Locus** (Required for closure):
  - [ ] Tier 1 Rule: `.agents/rules/<file>.md`
  - [ ] Tier 2 Skill: `.agents/skills/<name>/SKILL.md`
  - [ ] Tier 3 Hook / Automated Test: `<.agents/hooks.json | tests/... | rust/src/...>`
  - [ ] Antigravity `/learn` recommendation issued (if cross-session agent behavior should persist)
```
