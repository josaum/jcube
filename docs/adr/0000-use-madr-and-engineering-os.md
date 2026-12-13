---
status: accepted
date: 2026-12-13
deciders:
  - Dionisio Chiuratto Agourakis (@josaum)
consulted: []
informed: []
---

# ADR-0000: Adopt MADR 4.0.0 and 3-Tier Antigravity Engineering Operating System

## Context and Problem Statement

`josaum/jcube` (`event-jepa-cube`) has grown from a ~120 LOC Python prototype in early 2025 into a multi-language research and production repository spanning 60 Python modules, 9 pure-Rust Arrow C Data/IPC/learning source files, 7 Lean 4 formal proof files (`0 sorry`), 32 pre-existing Markdown docs, 53 test modules, and 3 academic preprints. As velocity accelerated across `v0.4.0`–`v0.5.1` and post-`v0.5.1` native CPU graph learning (`a1dd264`–`b1f7542`), two failure modes emerged:

1. **Context & Governance Fragmentation:** Hard invariants, chosen technical debts, historical postmortem lessons, and experimental retractions were scattered across prose documents, leading to version/doc drift (`README.md:785`, `CLAUDE.md`, `rust/Cargo.toml`) and missing `[Unreleased]` changelog entries.
2. **Agent Token-Budget & Enforcement Trade-Offs:** Loading every engineering policy unconditionally into an AI agent's system prompt wastes Antigravity's 20,000-token rules budget and causes instruction dilution, whereas relying on unverified prose alone lets destructive commands, malformed commits, or broken customizations slip through.

How should JCube codify industry-standard software engineering practices, architecture decision history, and AI-assisted guardrails without slowing down solo-author velocity or breaking any existing repository paths or builds?

## Decision Drivers

- **Token-budget discipline:** Keep always-on Antigravity rule context well below 20% of the 20,000-token rules budget, loading deep playbooks only on demand.
- **Mechanical shift-left enforcement:** Prefer deterministic validators, compiler/proof checks, and pre-tool hooks over manual checklists whenever feasible.
- **Zero breakage:** Preserve 100% of existing Python/Rust/Lean APIs, all 32 pre-existing `docs/*.md` paths, all 45 pre-existing links in [`docs/README.md`](../README.md), and baseline `ruff`/`mypy`/`cargo` gates.
- **Authenticity to solo-authored reality:** Match attribution and governance ceremony to a solo human maintainer (`@josaum`) with AI assistance, with explicit conditional scaling rules rather than artificial multi-team overhead.
- **Cross-surface Antigravity compatibility:** Avoid deprecated `.agents/workflows/` and unsupported triggers (such as `manual` rules) so customizations work identically across Antigravity App, CLI, and IDE surfaces.

## Considered Options

1. **Option 1 — Monolithic root instructions file (`AGENTS.md` only) + ad-hoc docs:** Put all SWE standards, invariants, debt, and research protocols in one large root file without modular rules, skills, hooks, or ADRs.
2. **Option 2 — Deprecated `.agents/workflows/` + heavy enterprise ceremony (`CODEOWNERS`, RACI, full MADR templates for every decision):** Enforce multi-team review workflows and monolithic 12k-char workflow files.
3. **Option 3 — 3-Tier Progressive-Disclosure Antigravity Engineering OS + MADR 4.0.0 Minimal ADRs + Additive Living Docs (Chosen).**

## Decision Outcome

Chosen option: **Option 3 — 3-Tier Progressive-Disclosure Antigravity Engineering OS + MADR 4.0.0 Minimal ADRs + Additive Living Docs**, because it delivers deterministic enforcement where it matters most, stays well under Antigravity's token ceilings, preserves every legacy path and API, and keeps decision history immutable and auditable.

Specifically, JCube adopts:
- **Tier 1 (Always-On & Scoped Rules):** Concise plain-Markdown root `AGENTS.md` (≤8,000 bytes, target <6 KB) + 8 flat, 1-level `.agents/rules/*.md` files using strict snake_case `trigger` (`glob` / `model_decision`).
- **Tier 2 (On-Demand Skills & Read-Only Specialist Subagents):** 8 progressive-disclosure `.agents/skills/<name>/SKILL.md` skills with `references/` + 2 read-only specialist subagents (`.agents/agents/self-critic.md`, `.agents/agents/research-synthesizer.md`), with **zero** `.agents/workflows/`.
- **Tier 3 (Deterministic Guardrails & Living Governance Artifacts):** Schema-strict `.agents/hooks.json`, stdlib-only `ruff`-clean `.agents/scripts/{pre_tool_guard,commit_msg_check,validate_customizations}.py`, `.githooks/commit-msg`, `.github/PULL_REQUEST_TEMPLATE.md`, `.gitignore` isolation for `.agents/teamwork/`, and additive living governance/research docs under `docs/engineering/`, `docs/adr/`, and `docs/research/`.
- **Decision Records:** MADR 4.0.0 Minimal with strict YAML frontmatter (`status`, `date`, `deciders`, `consulted`, `informed`) and **Nygard immutability** (never rewrite an `accepted` ADR's body) in [`docs/adr/`](README.md), paired with Olaf Zimmermann Y-Statements in [`DECISION_LOG.md`](DECISION_LOG.md).

### Consequences

- **Good:** Always-on prompt overhead stays lean while deep workflows (SOTA paper critique, problem structuring, pre-mortems, release ops) remain one command away.
- **Good:** Hard invariants (`INV-001`–`INV-015`), technical debt (`TD-001`–`TD-010`), hypotheses (`HYP-001`–`HYP-008`), and lessons (`LL-001`–`LL-009`) gain canonical, cross-linkable IDs across code, tests, docs, and CI.
- **Good:** Zero existing files are moved or broken; every pre-existing link in `README.md`, `docs/README.md`, `llms.txt`, `CITATION.cff`, and archived Zenodo preprints remains intact.
- **Bad:** Adds 11 living governance Markdown files and customization files that must be kept accurate at milestone boundaries (mitigated by `validate_customizations.py --strict` and the Release Readiness Gate).
- **Neutral:** Historical pre-MADR design records (`docs/v7-design.md`, `docs/V5_POSTMORTEM.md`, `docs/PLAN.md`) remain in place as historical context rather than being retroactively rewritten into ADRs.

### Confirmation

Compliance is verified mechanically via:
- `python3 .agents/scripts/validate_customizations.py --strict`
- `ruff check . && ruff format --check .`
- `cargo fmt --manifest-path rust/Cargo.toml -- --check && cargo test --manifest-path rust/Cargo.toml --locked`
- Opaque-box E2E tests under `tests/e2e_antigravity/`.

## Pros and Cons of the Options

### Option 1 — Monolithic `AGENTS.md` + ad-hoc docs

- **Good:** Single file to read; zero upfront directory structure.
- **Bad:** Rapidly exceeds Antigravity's 24 KB per-file cap and 20,000-token rules budget; mixes language-specific Python/Rust/Lean rules into every unrelated session; provides zero deterministic guardrails against destructive commands or schema drift.

### Option 2 — Deprecated `.agents/workflows/` + Enterprise Multi-Team Ceremony

- **Good:** Familiar template for large corporate teams.
- **Bad:** `.agents/workflows/` is deprecated in Antigravity and lacks progressive-disclosure `references/`; `CODEOWNERS` and RACI gates create self-blocking friction for a solo maintainer (`122/122` human commits by `@josaum`).

### Option 3 — 3-Tier Antigravity Engineering OS + MADR 4.0.0 + Additive Living Docs

- **Good:** Respects Antigravity's native progressive disclosure (`rules` → `skills` → `hooks`/`scripts`), enforces invariants mechanically, scales attribution conditionally ([`CHARTER.md`](../engineering/CHARTER.md)), and preserves 100% backward link compatibility.
- **Bad:** Requires disciplined upkeep of `SESSION_LOG.md`, `TECH_DEBT.md`, and `CHANGELOG.md` at session and release boundaries.

## More Information

- Project Identity & Conditional Attribution: [`docs/engineering/CHARTER.md`](../engineering/CHARTER.md)
- Canonical Invariants (`INV-001`–`INV-015`): [`docs/engineering/INVARIANTS.md`](../engineering/INVARIANTS.md)
- Point-in-Time Technical Debt (`TD-001`–`TD-010`): [`docs/engineering/TECH_DEBT.md`](../engineering/TECH_DEBT.md)
- Tactical Y-Statements (`Y-001`–`Y-006`): [`docs/adr/DECISION_LOG.md`](DECISION_LOG.md)
- MADR 4.0.0 Specification: [https://adr.github.io/madr/](https://adr.github.io/madr/)
