# MADR 4.0.0 & Olaf Zimmermann Y-Statement Templates (JCube)

Copy-paste templates for immutable Architecture Decision Records under `docs/adr/NNNN-<slug>.md` and lightweight tactical decisions in `docs/adr/DECISION_LOG.md`.

---

## 1. ADR Lifecycle & Strict Nygard Immutability

```text
proposed ──▶ accepted ──▶ deprecated
                │
                └──▶ superseded by ADR-NNNN  (new ADR file created; old body NEVER edited)
```

- **Hard Rule**: Once an ADR reaches `status: accepted`, its body is **immutable**. Never rewrite rationale or outcomes retroactively. To evolve or reverse a decision, author `docs/adr/NNNN-<new-slug>.md`, link back to the old ADR, and update only the old ADR's frontmatter `status` field + `docs/adr/README.md` index.
- **Invariant Coupling**: Any decision that adds, changes, or relaxes an `INV-NNN` in `docs/engineering/INVARIANTS.md` MUST be recorded as a numbered ADR.

---

## 2. MADR 4.0.0 Minimal Template (Recommended Default for JCube)

Filename: `docs/adr/NNNN-<kebab-case-slug>.md` (sequentially numbered after `0000-use-madr-and-engineering-os.md`).

```markdown
---
status: proposed
date: YYYY-MM-DD
deciders: Dionisio Chiuratto Agourakis (@josaum)
consulted: <Optional reviewers, papers, or None>
informed: <Downstream users / contributors or None>
---

# ADR-NNNN: <Short Title of Solved Problem and Solution>

## Context and Problem Statement

<Describe the context and problem statement in 2–4 concise sentences, or frame as an engineering question grounded in current `josaum/jcube` architecture.>

## Decision Drivers

- <Driver 1 — e.g., preserve zero-`torch` default runtime (`INV-NNN`)>
- <Driver 2 — e.g., cross-Python wheel portability without PyO3 ABI coupling>
- <Driver 3 — e.g., deterministic reproducibility and formal verifiability in Lean 4>

## Considered Options

- **Option 1**: <Chosen option>
- **Option 2**: <Strongest realistic alternative (steelmanned)>
- **Option 3**: <Status quo / second alternative>

## Decision Outcome

Chosen option: **Option 1 (<Name>)**, because <exact justification linked to Decision Drivers>.

### Consequences

- **Good**, because <concrete positive architectural, performance, or invariant consequence>.
- **Bad**, because <explicit trade-off, maintenance cost, or constraint accepted>.
- **Neutral / Follow-Up**: <Any `TD-NNN` created in `docs/engineering/TECH_DEBT.md` or deprecation window>.

### Confirmation

<How compliance is enforced automatically: exact test path, `INV-NNN` check, `ruff`/`mypy`/`cargo clippy`/`lake build`, or `validate_customizations.py`.>

## Pros and Cons of the Options

### Option 1: <Name>
- Good, because <benefit>
- Bad, because <cost>

### Option 2: <Name>
- Good, because <honest steelman benefit>
- Bad, because <concrete reason rejected>

### Option 3: <Name>
- Good, because <honest benefit>
- Bad, because <concrete reason rejected>

## More Information

- Related records: `RFC-NNNN`, `INV-NNN`, `TD-NNN`, `HYP-NNN`, or paper citekey (`paper/*.bib`).
- Revisit trigger: <Specific change in constraints that would warrant a superseding ADR.>
```

### When to Expand to MADR 4.0.0 Full
Only add MADR 4.0.0's full weighted criteria matrix if a decision spans multiple teams/repos or has >3 closely matched options with conflicting non-functional requirements. For solo and small-team engineering, MADR 4.0.0 Minimal maximizes signal and prevents bureaucratic drift.

---

## 3. Olaf Zimmermann Y-Statement Template (`docs/adr/DECISION_LOG.md`)

Use Y-Statements for tactical, local, or easily reversible decisions so `docs/adr/` stays focused on major architectural pivots.

### Copy-Paste Format
```markdown
### YYYY-MM-DD — <Short Component / Topic> (`Y-NNN`)
> In the context of `<use case / module>`, facing `<technical or operational concern>`, we decided for `<chosen option>` and neglected `<rejected alternatives>`, to achieve `<desired quality attribute>`, accepting `<known downside or trade-off>`.
- **Scope / Refs**: `<files, commit SHA, or TD-NNN>`
```

### JCube Worked Example
```markdown
### 2026-12-12 — Legacy Checkpoint Inspection (`Y-NNN`)
> In the context of `event_jepa_cube/legacy_checkpoint.py`, facing arbitrary code execution risk when inspecting historical `.pt`/`.pth` artifacts without requiring PyTorch, we decided for `pickletools.genops()` bytecode disassembly plus raw zip storage reads and neglected `torch.load`/`pickle.loads`, to achieve zero-unpickling security and torchless runtime parity, accepting support only for standard dense tensor storage layouts.
- **Scope / Refs**: `event_jepa_cube/legacy_checkpoint.py`, `docs/engineering/INVARIANTS.md`
```
