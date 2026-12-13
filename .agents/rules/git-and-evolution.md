---
trigger: model_decision
description: "Apply when committing, branching, opening PRs, tagging releases, authoring ADRs, evolving APIs or schemas, or managing solo and team attribution metadata."
---

# Git Workflow, Time Evolution & Attribution Standards

This rule governs git hygiene, branching, PRs, releases, immutable architectural evolution (MADR 4.0.0 & Y-Statements), safe deprecation, and conditional attribution in `josaum/jcube`.

## 1. Conventional Commits 1.0.0 & Bisectable Atomic History

- **Mandatory Header Format** (enforced by `.agents/scripts/commit_msg_check.py` and `.githooks/commit-msg`, enabled via `git config core.hooksPath .githooks`):
  `^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9._/-]+\))?!?: .{1,72}$`
  (Auto-generated `Merge ...` and `Revert ...` headers are permitted.)
- **Why > What Body & Trailers:** Use the commit body to explain *why* the change was needed, tradeoffs evaluated, invariants preserved, and verification performed. Attach standard git trailers when relevant: `BREAKING CHANGE:`, `Refs: INV-NNN / TD-NNN`, and `Co-Authored-By:` for AI-assisted sessions.
- **Atomic & Bisectable Commits:** Keep one logical change per commit. Separate mechanical formatting (`style:`) and pure refactors (`refactor:`) from behavior changes (`feat:`, `fix:`). Every commit landed on `main` MUST build and pass core checks so `git bisect` stays reliable.
- **Destructive-Operation Safety** (deterministically guarded by `.agents/hooks.json` → `.agents/scripts/pre_tool_guard.py`): Never force-push `main`/`master` or published tags; never run `git reset --hard` on unbacked work; use `--force-with-lease` solely on private, unmerged feature branches.

## 2. Trunk-Based Branching, Small PRs & Releases

- **Short-Lived Branches & Small PRs:** Branch from `main` as `<type>/<slug>` (target lifetime <1–2 days, ≤3 concurrent branches). Aim for focused diffs (~100–250 LOC, soft ceiling 400 LOC; split >1,000 LOC changes excluding generated files or fixtures).
- **Structured PRs:** Fill out `.github/PULL_REQUEST_TEMPLATE.md` (Context/Why, Verification Evidence, Invariants & `TD-NNN` Tech Debt impact, Changelog update, Rollback path). User-facing `feat:`, `fix:`, or breaking changes MUST update `CHANGELOG.md` `## [Unreleased]` in the same PR.
- **SemVer 2.0.0 Releases & Release Readiness Gate:** Tag releases with annotated SemVer 2.0.0 tags (`vX.Y.Z`). Before cutting a release: (1) all CI jobs green (`lint`, `test` 3.11/3.12, `legacy-model-reference`), (2) `docs/engineering/INVARIANTS.md` verified, (3) `CHANGELOG.md` promoted from `[Unreleased]` with ISO date and compare links, (4) `docs/engineering/TECH_DEBT.md` reviewed, (5) version synced across `README.md`, `pyproject.toml`, `event_jepa_cube/__init__.py`, `CITATION.cff`, `.well-known/agent-card.json`, `docs/README.md`, `llms.txt`, and `AGENTS.md` (with intentional review of `rust/Cargo.toml` ABI version).
- **Feature Flags:** Any newly introduced feature flag MUST have a registered `TD-NNN` entry in `docs/engineering/TECH_DEBT.md` with an explicit cleanup milestone.

## 3. Time Evolution — Immutable ADRs, Y-Statements & Safe Deprecation

- **MADR 4.0.0 ADRs (`docs/adr/`):** Significant or hard-to-reverse architectural choices — and ANY proposal to relax or alter an `INV-NNN` invariant — MUST be recorded as `docs/adr/NNNN-<slug>.md` with MADR 4.0.0 YAML frontmatter (`status`, `date`, `deciders`, `consulted`, `informed`) and indexed in `docs/adr/README.md`.
- **Append-Only Immutability:** Never rewrite the decision body of an `accepted` ADR. Lifecycle transitions are strictly `proposed → accepted → deprecated | superseded by ADR-NNNN`; evolve or reverse by authoring a new numbered ADR.
- **Tactical Y-Statements (`docs/adr/DECISION_LOG.md`):** Record smaller reversible design choices as compact Olaf Zimmermann Y-Statements (*In the context of X, facing Y, we decided for Z and neglected W, to achieve A, accepting downside B*).
- **Expand-and-Contract & Hyrum's Law:** Assume every observable public Python, Rust C ABI, CLI, or Arrow schema detail has a consumer. Evolve breaking contracts in three phases: (1) **Expand** (add new interface alongside old), (2) **Deprecate** (emit runtime deprecation warning citing replacement, removal version, and migration notes), (3) **Contract** (remove old path only in a MAJOR release, or pre-1.0 MINOR with an explicit `**Breaking:**` changelog callout and migration guide).

## 4. Conditional Attribution Policy (Solo + AI-Provenance Default)

- **Active Tier (`josaum/jcube` = Solo + AI-Provenance):** Sole human author **Dionisio Chiuratto Agourakis** (`josaum`, ORCID `0009-0000-4863-9143`). Maintain `LICENSE`, `CITATION.cff`, clean Git author identity, and transparent `Co-Authored-By:` trailers for AI-assisted sessions. Do **NOT** introduce blocking `.github/CODEOWNERS` or multi-team RACI ceremony while solo-authored.
- **Conditional Scaling Triggers (activate only when project nature changes):**
  - *Multi-Person (≥2 active human maintainers):* Add `.github/CODEOWNERS`, `AUTHORS.md`, a single **DRI** per milestone/RFC/postmortem action item, and populated ADR `deciders`/`consulted`/`informed`.
  - *Multi-Team / OSS / Multi-Author Research:* Adopt **All Contributors** (crediting code, docs, QA, design, and reviews), **CRediT (`ANSI/NISO Z39.104-2022`)** 14-role statements on scholarly outputs, and lightweight **RACI** strictly for cross-team RFCs and releases.

## 5. On-Demand Skills

Invoke `/test-and-git-hygiene` (commits, PRs, `.githooks/commit-msg`), `/adr-and-evolution` (MADR 4.0.0, Y-Statements, Expand-and-Contract), and `/session-and-milestone-ops` (milestone charters and release readiness).
