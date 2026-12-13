# Spike Charter, Hypothesis & Negative Results Templates (JCube)

Copy-paste templates for `docs/research/HYPOTHESES_AND_DISCOVERIES.md` covering falsifiable `HYP-NNN` hypotheses, timeboxed throwaway spikes, ideas/curiosities triage, and negative results.

---

## 1. Falsifiable Hypothesis Entry (`HYP-NNN`)

```markdown
### HYP-NNN: <Concise Descriptive Title>

- **Date**: YYYY-MM-DD
- **Status**: `Proposed` | `Active` | `Validated` | `Falsified` | `Inconclusive`
- **Origin**: `<Paper citekey / Profiling / Curiosity / Incident>`
- **Scope Level**: `Synthetic Micro-Benchmark` | `Library Scale` | `Production Downstream Probe`

**Falsifiable Statement**:
> We believe that `[specific mechanism/change]` will result in `[measurable outcome]` relative to `[named baseline]`. We will know this is true when `[exact metric, threshold, and statistical/deterministic check]` within `[timebox & compute budget]`.

- **Baseline Reference**: `<exact script/module/commit, e.g., examples/bijepa_ab_benchmark.py @ sha>`
- **Reproducibility Spec**:
  - Commit SHA: `<short-sha>`
  - Seeds: `<e.g., 5 seeds: 0, 1, 2, 3, 4>`
  - Dataset / Fixture: `<exact fixture size, graph node/edge count, or synthetic distribution>`
  - Environment: `<Python 3.12, Rust 1.98.1, CPU/GPU model, torchless or legacy-model-reference>`
- **Observed Results**:
  | Metric | Baseline | Variant | Delta | Notes |
  | :--- | ---: | ---: | ---: | :--- |
  | `<primary metric>` | `<val>` | `<val>` | `<delta>` | `<variance/edge behavior>` |
  | `<latency / memory>` | `<val>` | `<val>` | `<delta>` | `<CPU/GPU profile>` |
- **Verdict**: `Validated` | `Falsified` | `Inconclusive`
- **Next Action**: `<If Validated: RFC/ADR link | If Falsified: see Negative Result & Invalidation Conditions below>`
```

---

## 2. Timeboxed Spike Charter & Closeout Card

Use before writing any exploratory throwaway code.

```markdown
### Spike Charter: <Spike Name> (Linked to `HYP-NNN`)

- **Single Question**: <Exact binary or quantitative question this spike must answer>
- **Hard Timebox**: <e.g., 4 hours / 1 day — STOP when elapsed>
- **Compute / Cost Cap**: <e.g., Local CPU only | Modal L4 smoke <= $2 (per `docs/V63_PREFLIGHT.md`)>
- **Throwaway Isolation Path**: `<e.g., branch spike/hyp-nnn or scripts/spike_hyp_nnn.py>`
- **Isolation Invariant**: Zero imports from this spike exist in `event_jepa_cube/` or `rust/src/`.
- **Stop Conditions (Early Exit)**:
  1. Metric crosses validation threshold across all pinned seeds (`Validated`), OR
  2. Fails sanity check / diverges / causes invariant violation (`Falsified`), OR
  3. Hard timebox expires (`Inconclusive` — log findings and stop).

#### Experiment Run Log
| Run # | Timestamp (UTC) | Single Variable Changed | Command | Key Observed Output |
|---:|---|---|---|---|
| 1 | `YYYY-MM-DDTHH:MMZ` | Baseline run | `<cmd>` | `<metric / exit code>` |
| 2 | `YYYY-MM-DDTHH:MMZ` | `<variant>` | `<cmd>` | `<metric / exit code>` |

#### Closeout & Throwaway Cleanup Gate
- [ ] Terminal verdict recorded under `HYP-NNN` in `docs/research/HYPOTHESES_AND_DISCOVERIES.md`.
- [ ] Throwaway spike code deleted or archived outside production packages (never merged raw).
- [ ] If `Falsified` or claim withdrawn, Negative Result entry added with explicit Invalidation Conditions.
- [ ] If `Validated`, production re-implementation tracked via RFC (`/swe-problem-structuring`) with unit/PBT tests.
```

---

## 3. Ideas & Curiosities Inbox Table

Park unvalidated ideas here so they never interrupt active milestone scope:

```markdown
| ID | Date | Idea / Curiosity | Domain | Potential Impact | Triage Trigger (When to Promote to `HYP-NNN`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CUR-001` | `YYYY-MM-DD` | `<1–2 sentence spark or anomaly>` | `<EVT / Rust / JEPA / Lean / Tooling>` | `High / Med / Low` | `<Concrete event or bottleneck that justifies a spike>` |
```

---

## 4. Negative Results, Surprising Discoveries & Withdrawn Claims

Honors JCube's empirical honesty culture (`docs/v7-design.md` Attempt 1 scale collapse, `docs/v7-log.md` superseded claims, `docs/V5_POSTMORTEM.md` auxiliary loss conflict).

```markdown
### Negative Result / Discovery: <Short Title> (`HYP-NNN` / `DISC-NNN`)

- **Date**: YYYY-MM-DD
- **Commit SHA & Environment**: `<sha>`, `<hardware / Python / Rust>`
- **Status**: `Falsified` | `Withdrawn Claim` | `Surprising Discovery`
- **What Was Tried**: <Exact method, hyperparameters, dataset/graph scale, and command>
- **Observed Failure / Null Result**: <Exact numbers vs baseline; note if tiny fixture passed while realistic scale failed>
- **Diagnosed Mechanism**: <Why it failed or behaved unexpectedly>
- **Invalidation Conditions (When to Revisit)**:
  - Revisit **ONLY IF** `<specific data scale, algorithm, invariant, or hardware condition changes>`.
  - Until then, treat this path as closed so future sessions do not repeat it.
```
