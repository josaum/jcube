---
trigger: glob
globs: "**/docs/**/*.md, CHANGELOG.md, README.md, CITATION.cff, pyproject.toml"
description: "Enforce Diataxis documentation structure, canonical identity sync, Keep a Changelog 2.0.0, living governance doc schemas, and citation attribution hygiene."
---

# Documentation Architecture, Identity Sync & Changelog Standards

This rule activates automatically when editing documentation, `CHANGELOG.md`, `README.md`, `CITATION.cff`, or `pyproject.toml`.

## 1. Canonical Project Identity Single Source of Truth (`docs/engineering/CHARTER.md`)

- `docs/engineering/CHARTER.md` is the canonical Single Source of Truth for JCube's **Title** (`JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube` / package `event-jepa-cube`), **North-Star Vision**, **Unambiguous Description**, and **Explicit Non-Goals**.
- Keep `README.md`, `pyproject.toml`, `event_jepa_cube/__init__.py`, `CITATION.cff`, `.well-known/agent-card.json`, `docs/README.md`, `llms.txt`, and `AGENTS.md` synchronized on Title, concise Description, License (`MIT`), Repository URL (`https://github.com/josaum/jcube`), Author/ORCID (`Dionisio Chiuratto Agourakis`, `0009-0000-4863-9143`), and software release Version (`0.5.1`+ when releasing).
- **Preprint vs. Software Metadata Distinction:** Do **not** overwrite `.zenodo.json`'s `version` (`1.0.0`) or `license` (`cc-by-4.0`) to match `pyproject.toml` — `.zenodo.json` is metadata for the companion `HyperPlatonic POT-JEPA` Zenodo preprint, whereas `CITATION.cff` tracks both the software release (`version: 0.5.1`, `MIT`) and preferred preprint citations (`10.5281/zenodo.24993685`, `10.5281/zenodo.24989226`).

## 2. Diátaxis 4-Quadrant Discipline & Additive Link Preservation

- Keep the four Diátaxis quadrants cleanly separated (do not mix theory essays into quickstart tutorials or exhaustive API flag tables into architectural explanations):
  - **Tutorials** — Learning-oriented onboarding walkthroughs.
  - **How-to Guides** — Task-oriented operational recipes (e.g., `docs/database-connectors.md`, `docs/databricks.md`, `docs/CLUSTER_TRAINING.md`, `docs/V63_PREFLIGHT.md`).
  - **Reference** — Exact factual specifications and contracts (e.g., `docs/formal-verification.md`, `docs/engineering/INVARIANTS.md`).
  - **Explanation** — Design rationale, tradeoffs, and history (e.g., `docs/adr/`, `docs/V5_POSTMORTEM.md`, `docs/v7-design.md`).
- **Additive-Only Link Integrity:** Never rename, move, or delete existing `docs/*.md` files linked from `README.md`, `docs/README.md`, `llms.txt`, `llms-full.txt`, or `CITATION.cff`. Place new governance, evolution, and research docs under `docs/engineering/`, `docs/adr/`, and `docs/research/`, and index them additively in `docs/README.md`.
- **Historical Context Banners:** Keep explicit historical-context banners on archived snapshots (`docs/PLAN.md`, `docs/PROJECT_ASSESSMENT.md`, `docs/V5_POSTMORTEM.md`, `docs/SOTA_2026.md`, `docs/v7-log.md`) so agents and readers never mistake historical notes for active install or runtime instructions.

## 3. Living Governance, Timeline & Research Document Schemas

- `docs/engineering/INVARIANTS.md` — Canonical `INV-NNN` table (ID, Category, Statement, Rationale, 5-Tier Enforcement Locus). Relaxing any invariant requires an ADR.
- `docs/engineering/TECH_DEBT.md` — Point-in-time `TD-NNN` register carrying all 8 mandatory fields (Status, Date/Ref, Fowler Quadrant, Rationale, Affected Files, Cost, Repayment Trigger, Owner/Target Milestone).
- `docs/engineering/ROADMAP_AND_MILESTONES.md` — Living timeline and Milestone Charters (Objective, Explicit Non-Goals, Dependencies, Risks, binary verifiable DoD).
- `docs/engineering/SESSION_LOG.md` — Compact 5-field session-by-session log (Goal, Deliverables, Decisions Made, Verification Commands & Outcomes, Next Concrete Step / Blockers).
- `docs/engineering/LESSONS_LEARNED.md` — Curated evergreen knowledge base promoted from session logs and blameless postmortems.
- `docs/adr/NNNN-<slug>.md` & `docs/adr/DECISION_LOG.md` — MADR 4.0.0 frontmatter (`status`, `date`, `deciders`, `consulted`, `informed`), immutable `accepted` bodies, and Y-Statements for tactical decisions.
- `docs/research/HYPOTHESES_AND_DISCOVERIES.md` & `docs/research/SOTA_LITERATURE.md` — Falsifiable `HYP-NNN` entries, explicit Negative Results section, Keshav 3-pass protocol, verbatim reading provenance, and DOI/BibTeX links.

## 4. Keep a Changelog 2.0.0 & SemVer 2.0.0 (`CHANGELOG.md`)

- Maintain reverse-chronological order with `## [Unreleased]` at top, release headings as `## [X.Y.Z] - YYYY-MM-DD` (ISO 8601), and reference comparison links (`[Unreleased]`, `[X.Y.Z]`) at EOF.
- Use strictly the 6 canonical subsection headings for all new or updated releases: `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security` (no duplicate headings inside a single release; no parenthetical subtitles on new headings).
- Prefix breaking changes with `**Breaking:**` under `Changed` or `Removed` and link migration steps or the governing ADR.
- **LLM-Draft / Human-Curate Rule (Keep a Changelog 2.0.0):** Agents may draft `[Unreleased]` items from Conventional Commits, but entries MUST be concise, user-impact-focused, and human-curated — never raw `git log` dumps.

## 5. Citation, Attribution & Automated Validation

- Keep `CITATION.cff` valid CFF 1.2.0 (sole author `Dionisio Chiuratto Agourakis`, ORCID `0009-0000-4863-9143`, current software version/release date, Zenodo DOIs). Record multi-author scholarly contributions with **CRediT (`ANSI/NISO Z39.104-2022`)** if future multi-author papers are added.
- Run `python3 .agents/scripts/validate_customizations.py --strict` after modifying governance docs, `CHANGELOG.md`, or `.agents/` files.
