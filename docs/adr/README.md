# Architecture Decision Records (ADRs) — JCube (`event-jepa-cube`)

This directory captures the **time evolution** of JCube's architecture using **MADR 4.0.0 Minimal** for significant, hard-to-reverse decisions and **Olaf Zimmermann Y-Statements** ([`DECISION_LOG.md`](DECISION_LOG.md)) for lighter-weight tactical decisions.

---

## 1. ADR Index

| ADR | Title | Status | Date |
| :--- | :--- | :--- | :--- |
| [ADR-0000](0000-use-madr-and-engineering-os.md) | Adopt MADR 4.0.0 and 3-Tier Antigravity Engineering Operating System | `accepted` | `2026-12-13` |
| [ADR-0001](0001-ecosystem-integration-jcube-atlas-leio-leanbc.md) | Federated Four-Repository Ecosystem Integration (`jcube`, `atlas-brain`, `leio-code`, `leanbc`) | `accepted` | `2026-12-13` |
| [ADR-0002](0002-always-stable-rust-toolchain.md) | Always Target Stable Rust (`channel = "stable"`) as a Hard Invariant | `accepted` | `2026-12-16` |

- **Tactical & Localized Decisions:** [`DECISION_LOG.md`](DECISION_LOG.md) (`Y-001`–`Y-010`)

---

## 2. Format, Schema & Lifecycle Policy

### File Naming Convention

- `docs/adr/NNNN-<kebab-slug>.md` (4-digit zero-padded sequential ID starting at `0000`).

### Mandatory MADR 4.0.0 YAML Frontmatter

Every ADR MUST begin with valid YAML frontmatter containing all 5 fields:

```yaml
---
status: proposed | accepted | rejected | deprecated | superseded by ADR-NNNN
date: YYYY-MM-DD
deciders:
  - Dionisio Chiuratto Agourakis (@josaum)
consulted: []
informed: []
---
```

- **Strict `status` enum:** `proposed`, `accepted`, `rejected`, `deprecated`, or `superseded by ADR-NNNN`.

### Nygard Immutability Policy (Mandatory)

MADR 4.0.0 does not mechanically enforce immutability; JCube enforces **Michael Nygard's immutability rule** by convention and review:
- **Never rewrite the body of an `accepted` ADR.** Historical rationale must remain trustworthy even after assumptions change.
- To reverse or evolve a past decision, create a **new** numbered ADR (`ADR-NNNN`), then update ONLY the `status:` line of the earlier ADR to `superseded by ADR-NNNN` (or `deprecated`).

### MADR 4.0.0 Minimal Body Structure

Keep ADRs crisp and load-bearing (avoid checkbox theater):
1. `# ADR-NNNN: <Short Decision Title>`
2. `## Context and Problem Statement`
3. `## Decision Drivers`
4. `## Considered Options`
5. `## Decision Outcome` (Chosen option + Good / Bad / Neutral consequences + Confirmation)
6. `## Pros and Cons of the Options`
7. `## More Information` (links to [`INVARIANTS.md`](../engineering/INVARIANTS.md), [`TECH_DEBT.md`](../engineering/TECH_DEBT.md), or research docs)

---

## 3. When to Write an ADR vs. a Y-Statement

| Criterion | Write a Full MADR 4.0.0 ADR (`NNNN-*.md`) | Record a Y-Statement (`DECISION_LOG.md`) |
| :--- | :--- | :--- |
| **Reversibility** | Hard to reverse (public API/ABI, storage format, packaging boundary, relaxing an `INV-NNN`, governance OS) | Reversible within a module or tooling layer |
| **Blast Radius** | Cross-cutting (Python ↔ Rust ↔ Lean, CI/release contract, multi-subsystem) | Localized to one subsystem, script, or convention |
| **Effort** | 15–30 minutes (capture alternatives & trade-offs) | 2–3 minutes (single structured paragraph) |

### API & Schema Time Evolution (Expand-and-Contract + Hyrum's Law)

When an ADR modifies a public Python export, Rust C ABI symbol, Arrow schema, or CLI contract:
1. Respect **Hyrum's Law**: assume any observable behavior in a released version is depended upon by downstream users.
2. Prefer **Expand-and-Contract** (add the new symbol/field alongside the legacy one, emit a clear deprecation notice in [`CHANGELOG.md`](../../CHANGELOG.md), and remove the old path only on a planned breaking milestone).
3. Any change that relaxes or retires a registered invariant in [`docs/engineering/INVARIANTS.md`](../engineering/INVARIANTS.md) **requires** an `accepted` ADR first.
