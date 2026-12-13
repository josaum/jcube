# Project: JCube Antigravity Engineering Operating System (`josaum/jcube`)

## Architecture
- **Goal**: Research, consolidate, apply, and verify industry-standard software engineering best practices across all 16 mandatory dimensions in `ORIGINAL_REQUEST.md` as native, schema-valid **Antigravity customizations** and additive living governance/research documentation tailored to `josaum/jcube` (`event-jepa-cube`, v0.5.1+).
- **3-Tier Progressive-Disclosure Enforcement Architecture** (keeping always-on context <10% of Antigravity's 20,000-token rules budget and upfront skill metadata <8% of the 20,000-token customization budget):
  1. **Tier 1 — Always-On & Scoped Rules (`AGENTS.md` + `.agents/rules/*.md`)**:
     - Concise root `AGENTS.md` (<6 KB, plain Markdown, no frontmatter) serving as canonical project index, identity anchor, hard invariants summary, and verified build/test/lint/Rust/Lean commands.
     - 8 flat, 1-level `.agents/rules/*.md` files using strict snake_case `trigger` (`glob` for file/language/doc rules, `model_decision` for behavioral/process rules; **never** `manual` since Antigravity CLI does not support `@rule` mentions; quoted comma-separated `globs`).
  2. **Tier 2 — On-Demand Skills & Custom Specialist Subagents (`.agents/skills/<name>/SKILL.md` + `.agents/agents/<name>.md`)**:
     - 8 focused, progressive-disclosure Antigravity Skills (`kebab-case` names matching folder names, concise descriptions ≤1,024 chars with negative triggers, `SKILL.md` <350 lines / <24 KB, detailed templates/rubrics/playbooks in `references/`).
     - **Zero** deprecated `.agents/workflows/*.md` files.
     - 2 specialist custom subagents (`.agents/agents/self-critic.md`, `.agents/agents/research-synthesizer.md`).
  3. **Tier 3 — Deterministic Guardrails & Living Governance Artifacts (`.agents/hooks.json`, `.agents/scripts/`, `.githooks/`, `.github/`, `docs/{engineering,adr,research}/`)**:
     - Schema-strict `.agents/hooks.json` (camelCase protojson, named hook groups, `matcher` wrapper only on `PreToolUse`/`PostToolUse`, exit `0` + `{"decision":"deny","reason":"..."}` to block, regex alternation covering both active and retired tool names).
     - Stdlib-only, `ruff`-clean Python scripts (`.agents/scripts/pre_tool_guard.py`, `commit_msg_check.py`, `validate_customizations.py`).
     - Additive living docs under `docs/engineering/`, `docs/adr/`, and `docs/research/` seeded with real verified `josaum/jcube` facts, invariants, history, and technical debt, linked from `docs/README.md` without breaking any existing links, imports, or builds.
- **Project Nature (Verified via Git & Metadata Survey)**:
  - `josaum/jcube` is **solo-authored** (`Dionisio Chiuratto Agourakis`, `josaum`, ORCID `0009-0000-4863-9143`, 122/122 human commits) with AI-assisted sessions (`Claude`/`Codex`, 31 `Co-Authored-By` trailers).
  - Attribution follows the **Solo + AI-Provenance** tier (`LICENSE`, `CITATION.cff`, `Co-Authored-By`) with a documented conditional scaling policy for Multi-Person (`CODEOWNERS`, DRI) and Multi-Team/Research (`All Contributors`, `CRediT ANSI/NISO Z39.104-2022`, RACI) — avoiding artificial multi-team bureaucracy.
- **Survey Ground Truth**:
  - Antigravity Spec Survey: `.agents/teamwork/spec_miner_survey_1/handoff.md`
  - `josaum/jcube` Codebase Survey: `.agents/teamwork/explorer_survey_2/handoff.md`
  - Industry SWE Best Practices Survey: `.agents/teamwork/spec_miner_survey_3/handoff.md`

## Feature Inventory
Every Survey & `ORIGINAL_REQUEST.md` feature is assigned a milestone (none unassigned).

| # | ID | Feature | Description | Milestone | Source |
|---|---|---|---|---|---|
| 1 | F01 | Antigravity Core Discovery & `.gitignore` Isolation | Root `AGENTS.md` (<6 KB, plain Markdown), `.gitignore` ignoring `.agents/teamwork/` (keeping `.agents/` tracked), zero `AGENTS.md`/`GEMINI.md` in `.agents/teamwork/`, flat `.agents/rules/` compliance, token-budget safety | M1 | survey_1, survey_2 |
| 2 | F02 | Testing Best Practices | Hybrid Test Pyramid / Testing Trophy, F.I.R.S.T., AAA/Given-When-Then, mandatory bug-fix regression tests, PBT (Hypothesis/`proptest`), diff-scoped mutation audits, zero skipped/weakened assertions without `TD-NNN`, JCube `JCUBE_REQUIRE_NATIVE=1` / torchless / Rust / Lean verification | M1, M2 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 3 | F03 | Git Usage | Conventional Commits 1.0.0, atomic bisectable commits, trunk-based short-lived branches & small PRs, SemVer 2.0.0 annotated tags, Why>What body, trailers, installable `.githooks/commit-msg` & `commit_msg_check.py`, `.github/PULL_REQUEST_TEMPLATE.md` | M1, M2, M3 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 4 | F04 | Project Organization — Logic Files & Folders | Modular domain boundaries, acyclic dependencies, explicit public APIs (`__all__`/`pub`), ban dumping grounds (`utils/`/`misc/`), Diátaxis 4-quadrant docs separation, additive repo layout map, reconcile stale `CLAUDE.md` & `CONTRIBUTING.md` | M1, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 5 | F05 | Project Organization — Timeline, Schedule, Session Deliverables & Lessons Learned | Living roadmap/timeline, standardized 5-field `SESSION_LOG.md`, Google SRE Blameless Postmortems template & index, compounding `LESSONS_LEARNED.md` KB graduating lessons into rules/hooks/tests | M1, M2, M4 | ORIGINAL_REQUEST, survey_3 |
| 6 | F06 | Major Milestones | Milestone Charters (Objective, Explicit Non-Goals, Dependencies, Risks, Binary Verifiable DoD), Release Readiness Gate, historical (`v0.1`–`v0.5.1`) & upcoming (`v0.6.0+`) milestones in `ROADMAP_AND_MILESTONES.md` | M1, M2, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 7 | F07 | Ideas, Hypotheses, Curiosities & Discoveries | Engineering Lab Notebook (`docs/research/HYPOTHESES_AND_DISCOVERIES.md`), falsifiable `HYP-NNN` format, timeboxed Spikes with throwaway isolation, explicit Negative Results logging | M1, M2, M4 | ORIGINAL_REQUEST, survey_3 |
| 8 | F08 | Research on State-of-the-Art (SOTA) Papers | Keshav 3-Pass Protocol + Five Cs, verbatim-reading provenance, Paper Critique Card template, BibTeX/DOI hygiene, Paper-to-Benchmark Spike bridge integrating `docs/SOTA_2026.md` & `paper/*.bib` | M1, M2, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 9 | F09 | Smart Problem Structuring Methods | Cynefin 5C domain triage, SCQA framing, MECE Issue Trees, First Principles, Google Design Docs / RFCs (mandatory Non-Goals & Alternatives, RFC 2119), 5 Whys + Fishbone/Fault Tree RCA | M1, M2 | ORIGINAL_REQUEST, survey_3 |
| 10 | F10 | Problem Solving Methods | Pólya 4-Step method, Scientific Debugging (MRE + hypothesis + `git bisect` / Delta Debugging), Inversion, Steelmanning, Walking Skeleton / Tracer Bullets | M1, M2 | ORIGINAL_REQUEST, survey_3 |
| 11 | F11 | Clear Project Title, Vision, Description & Non-Goals | Canonical Project Identity Single Source of Truth (`docs/engineering/CHARTER.md` + `AGENTS.md`) synced with `README.md`, `pyproject.toml`, `CITATION.cff`, `.zenodo.json`, `llms.txt` | M1, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 12 | F12 | Invariants That Must Be Held True | Living Invariant Registry (`docs/engineering/INVARIANTS.md`, `INV-001`..`INV-012+`) with 5-tier Enforcement Hierarchy (Lean/Types → DbC Asserts → PBT/Unit → Fitness Functions → Review Gate), seeded with all verified JCube invariants | M1, M3, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 13 | F13 | Time Evolution | MADR 4.0.0 immutable ADRs (`docs/adr/0000-use-madr-and-engineering-os.md` + index), Olaf Zimmermann Y-Statements (`docs/adr/DECISION_LOG.md`), Expand-and-Contract API/schema evolution, Hyrum's Law deprecation policy | M1, M2, M4 | ORIGINAL_REQUEST, survey_3 |
| 14 | F14 | Changelogs | Keep a Changelog 2.0.0 (6 sections, `[Unreleased]`, ISO dates, compare links, LLM-draft / human-curate rule) + SemVer 2.0.0, backfilling post-`v0.5.1` commits in `CHANGELOG.md` | M1, M2, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 15 | F15 | Self-Critic | Evidence-before-completion rule, Gary Klein 7-step Pre-Mortem, 5-point Adversarial Self-Critic rubric, Cognitive Bias audit, read-only custom subagent (`.agents/agents/self-critic.md`) | M1, M2 | ORIGINAL_REQUEST, survey_1, survey_3 |
| 16 | F16 | Explicit Chosen Technical Debt (Point-in-Time) | Martin Fowler Tech Debt Quadrant, `docs/engineering/TECH_DEBT.md` (`TD-NNN` 8-field register seeded with real verified JCube debts `TD-001`..`TD-008`), `TODO(TD-NNN)` enforcement | M1, M2, M3, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 17 | F17 | People / Team Attributions (Conditional) | Authentic Solo + AI-Provenance attribution for `josaum/jcube` (Dionisio Chiuratto Agourakis, ORCID `0009-0000-4863-9143`, `CITATION.cff`, `Co-Authored-By`) + explicit conditional scaling rules for Small Team (`CODEOWNERS`, DRI) and Multi-Team/Research (`All Contributors`, `CRediT ANSI/NISO Z39.104-2022`, RACI) | M1, M2, M4 | ORIGINAL_REQUEST, survey_2, survey_3 |
| 18 | F18 | Deterministic Hooks & Customization Validator | Schema-strict `.agents/hooks.json` (camelCase protojson, exit 0 deny JSON, active+retired tool matcher alternation), `.agents/scripts/pre_tool_guard.py`, `commit_msg_check.py`, `validate_customizations.py` (stdlib-only, `ruff`-clean) | M3, M5 | survey_1, survey_2, survey_3 |

## Milestones

| # | Name | Scope | Dependencies | Status | Sub-Orch Conv ID |
|---|---|---|---|---|---|
| M1 | Core Antigravity Foundation & Modular Rules | `.gitignore` isolation, root `AGENTS.md`, 8 `.agents/rules/*.md`, drift fixes in `CLAUDE.md` & `CONTRIBUTING.md` | none | DONE (12 files; 5/5 gate pass; live Antigravity glob firing verified) | `ae0a6dab4b46a6c1dbaaf6eb5388b88a` |
| M2 | On-Demand Skills & Custom Subagents | 8 `.agents/skills/<name>/SKILL.md` + `references/`, 2 `.agents/agents/<name>.md` (zero deprecated `.agents/workflows/`) | none | DONE (22 files; 5/5 gate pass; 97/97 paths + 30/30 links verified) | `c1cfa8d4f7e97d08b7d646de89f5bccb` |
| M3 | Deterministic Hooks, Validators & Git/PR Guardrails | `.agents/hooks.json`, `.agents/scripts/{pre_tool_guard,commit_msg_check,validate_customizations}.py`, `.githooks/commit-msg`, `.github/PULL_REQUEST_TEMPLATE.md` | none | DONE (6 files; 5/5 gate pass in Iter 7; ReDoS-free <0.6ms, 45/45 strict) | `a2aa29d885acfb35ffca1f6fb2836727` |
| M4 | Living Engineering Governance, Research & Evolution Docs | `docs/engineering/{CHARTER,INVARIANTS,ROADMAP_AND_MILESTONES,SESSION_LOG,LESSONS_LEARNED,TECH_DEBT}.md`, `docs/adr/{README,0000-use-madr-and-engineering-os,DECISION_LOG}.md`, `docs/research/{HYPOTHESES_AND_DISCOVERIES,SOTA_LITERATURE}.md`, `docs/README.md` index update, `CHANGELOG.md` `[Unreleased]` backfill | none | DONE (13 files; 5/5 gate pass; 486/486 links + 53 IDs verified) | `da6502eed80128a81fa99d8046042512` |
| E2E | E2E Testing Track (Opaque-Box, Requirement-Driven) | `TEST_INFRA.md`, 4-tier E2E test suite (`tests/e2e_antigravity/`), `TEST_READY.md` covering F01–F18 | none | DONE (317 tests; 5/5 gate pass; `TEST_READY.md` published) | `a935dfd93d2b80cbb717f785ba93f3c0` |
| M5 | Final Milestone: Full Integration, E2E Tiers 1–4 & Tier 5 Hardening | Phase 1: pass 100% of E2E Tiers 1–4 + `validate_customizations.py --strict` + all JCube baseline lint/Rust checks; Phase 2: Tier 5 white-box adversarial coverage hardening & whole-project audit | M1, M2, M3, M4, E2E | DONE (Phase 1 317/317 5/5 PASS; Phase 2 Tier 5 380/380 PASS, `REMAINING_GAPS: NONE`, Whole-Project Auditor `CLEAN`) | `af014326...` / `124d17e47a269317a5934bf024a62ee9` |

## Interface Contracts

### 1. Antigravity Rules Contract (M1 ↔ M3 Validator ↔ E2E)
- **Root `AGENTS.md`**: Plain Markdown (no YAML frontmatter required), **≤8,000 bytes** (hard Antigravity cap is 24,000 bytes), includes Project Title/Vision/Description, hard invariants summary, exact verified JCube commands (`ruff`, `mypy`, `cargo fmt/clippy/test`, `JCUBE_REQUIRE_NATIVE=1 pytest`, `lake build`), directory map, and pointers to `.agents/rules/`, `.agents/skills/`, and `docs/engineering/`.
- **`.agents/rules/*.md`**:
  - Strictly **flat 1-level** under `.agents/rules/` (no subdirectories).
  - Mandatory YAML frontmatter delimited by `---` lines:
    - `trigger`: MUST be exact snake_case in `{"always_on", "model_decision", "glob"}` (**NO** camelCase, **NO** `manual` for cross-surface CLI compatibility).
    - `description`: Required non-empty single-line string (concise, ≤240 chars) on every rule (mandatory for `model_decision` and fallback for budget demotion).
    - `globs`: Required on `trigger: glob` rules; MUST be a **quoted comma-separated string** (e.g., `globs: "tests/**/*.py, event_jepa_cube/**/*.py"`), NEVER a YAML list or unquoted `*`.
  - Per-file size strictly **<16,000 bytes** (well below 24,000-byte hard cap); aggregate always-on rule footprint strictly **<20,000 bytes** (~5,000 tokens, <25% of 20k budget).
  - Exact 8 rule filenames:
    1. `.agents/rules/invariants-and-architecture.md` (`model_decision`)
    2. `.agents/rules/python-standards.md` (`glob`)
    3. `.agents/rules/rust-and-lean-standards.md` (`glob`)
    4. `.agents/rules/testing-standards.md` (`glob`)
    5. `.agents/rules/git-and-evolution.md` (`model_decision`)
    6. `.agents/rules/problem-solving-and-research.md` (`model_decision`)
    7. `.agents/rules/self-critic-and-tech-debt.md` (`model_decision`)
    8. `.agents/rules/docs-and-changelog.md` (`glob`)

### 2. Antigravity Skills & Custom Subagents Contract (M2 ↔ M1/M3/M4 ↔ E2E)
- **Zero deprecated `.agents/workflows/` directory**.
- **`.agents/skills/<name>/SKILL.md`**:
  - Directory name and YAML frontmatter `name` MUST match verbatim in lowercase `kebab-case` (`^[a-z0-9]+(-[a-z0-9]+)*$`, 1–64 chars).
  - YAML frontmatter MUST include `name` and `description` (1–1,024 chars, third-person positive trigger + explicit negative trigger sentence starting with e.g. `Do not use...` or `Not for...`).
  - `SKILL.md` body strictly **<400 lines** and **<20,000 bytes** (hard preloaded ceiling 24,000 bytes); deep templates/playbooks/rubrics live under `references/*.md` and every relative link from `SKILL.md` MUST resolve to an existing file.
  - Exact 8 skill names:
    1. `swe-problem-structuring`
    2. `swe-problem-solving`
    3. `sota-paper-research`
    4. `hypothesis-and-discovery`
    5. `session-and-milestone-ops`
    6. `adr-and-evolution`
    7. `self-critic-and-debt`
    8. `test-and-git-hygiene`
- **`.agents/agents/<name>.md`**:
  - Exact 2 custom specialist agents: `self-critic.md` and `research-synthesizer.md`.
  - Mandatory YAML frontmatter: `name` (matches filename stem in `kebab-case`), `description` (non-empty), `subagent: true`, `mainAgent: false`, `model: inherit`, `commandExecutionPolicy: "off"` (read-only safety; **omit** `tools:` array to avoid Antigravity Edge Case #14 tool-name hang across App/CLI/Sandbox surfaces!).

### 3. Antigravity Hooks & Validation Scripts Contract (M3 ↔ M1/M2/M4 ↔ E2E)
- **`.agents/hooks.json`**:
  - Valid JSON with named top-level hook group(s) (e.g., `"jcube-engineering-guardrails"`), `"enabled": true`, and valid event keys from `{"SessionStart", "PreToolUse", "PostToolUse", "PreInvocation", "PostInvocation", "Stop"}`.
  - `PreToolUse` / `PostToolUse` entries MUST use `[{"matcher": "<regex>", "hooks": [{"type": "command", "command": "...", "timeout": 10}]}]`.
  - `SessionStart` / `PreInvocation` / `PostInvocation` / `Stop` entries (if present) MUST use flat `[{"type": "command", "command": "...", "timeout": 10}]`.
  - Hook commands use relative paths from `.agents/` (e.g., `python3 ./scripts/pre_tool_guard.py`) since hook CWD is the directory containing `hooks.json`.
  - Tool matchers use alternation covering both active and retired Antigravity tool names (`run_command`, `write_file|edit_file|write_to_file|replace_file_content`).
- **`.agents/scripts/pre_tool_guard.py`**:
  - Reads camelCase JSON event from `stdin`; ALWAYS exits `0` on valid invocation.
  - To allow: prints `{}` to stdout and exits `0`.
  - To block: prints strict camelCase protojson `{"decision": "deny", "reason": "<clear explanation>"}` (zero unknown keys!) and exits `0`.
  - Blocks at minimum:
    1. Force-push (`git push --force` / `-f` without `--force-with-lease` to `main`/`master`), `git reset --hard`, destructive root wipes (`rm -rf /`, `rm -rf ~`, `rm -rf .git`).
    2. Direct edits/writes inside `.git/`, secret files (`.env`, `*.pem`, `id_rsa`, `credentials.json`), or placing `AGENTS.md`/`GEMINI.md` inside `.agents/teamwork/`.
- **`.agents/scripts/commit_msg_check.py`**:
  - CLI: `python3 .agents/scripts/commit_msg_check.py <commit-msg-file>` (also supports `--stdin`).
  - Enforces Conventional Commits 1.0.0 (`^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9._/-]+\))?!?: .{1,72}$` on first non-comment line; allows `Merge ...` / `Revert ...` git auto-messages), exits `0` on valid, non-zero with actionable diagnostic on invalid.
- **`.agents/scripts/validate_customizations.py`**:
  - CLI: `python3 .agents/scripts/validate_customizations.py [--root <path>] [--strict] [--json]`.
  - Stdlib-only Python 3.11+ (ZERO third-party imports like `yaml`), passes `ruff check .` & `ruff format --check .`!
  - Validates all Contracts #1–#4 (rules frontmatter/size/budget, skills frontmatter/links/size, zero deprecated `.agents/workflows/`, agents frontmatter, `hooks.json` schema + live dry-run tests of `pre_tool_guard.py`, governance doc IDs `INV-NNN`/`TD-NNN`/`HYP-NNN`, MADR 4.0.0 ADR frontmatter, `CHANGELOG.md` Keep a Changelog structure, `.gitignore` isolating `.agents/teamwork/`).
  - Exits `0` on full pass, non-zero with structured failure list on any violation.

### 4. Living Governance & Research Documents Contract (M4 ↔ M1/M2/M3 ↔ E2E)
- Canonical ID conventions across all docs and rules:
  - Invariants: `INV-001`, `INV-002`, ... in `docs/engineering/INVARIANTS.md` (each row includes: ID, Category, Statement, Rationale, Enforcement Tier & Exact File/Command Locus).
  - Technical Debt: `TD-001`, `TD-002`, ... in `docs/engineering/TECH_DEBT.md` (each entry includes all 8 mandatory fields: ID & Status, Date & Commit/Ref, Fowler Quadrant, Context & Rationale, Affected Files/Modules, Ongoing Cost/Interest, Repayment Trigger, Owner & Target Milestone).
  - Hypotheses / Spikes: `HYP-001`, `HYP-002`, ... in `docs/research/HYPOTHESES_AND_DISCOVERIES.md` (falsifiable `We believe... will result in... know true when...`, Status, Verdict, Negative Results section).
  - ADRs: `docs/adr/NNNN-<slug>.md` with MADR 4.0.0 YAML frontmatter (`status`, `date`, `deciders`, `consulted`, `informed`), starting with `0000-use-madr-and-engineering-os.md` (`status: accepted`), plus `docs/adr/DECISION_LOG.md` for Y-Statements.
  - Project Charter: `docs/engineering/CHARTER.md` with Canonical Title, North-Star Vision, Unambiguous Description, Explicit Non-Goals, Attribution Policy (Solo + AI-Provenance + conditional Multi-Person/Multi-Team scaling), and Folder/Diátaxis Architecture Map.
  - All existing links in `README.md`, `docs/README.md`, `llms.txt`, `CITATION.cff`, and existing Python/Rust/Lean code MUST remain 100% intact.

### 5. Baseline Repo Quality Gates (Non-Negotiable Across All Milestones)
- Every Python file added anywhere in the repo (including `.agents/scripts/` and `tests/e2e_antigravity/`) MUST pass:
  - `ruff check .` (line-length 120, rules `E/F/I/UP/B`)
  - `ruff format --check .`
- Rust baseline MUST remain green:
  - `cargo fmt --manifest-path rust/Cargo.toml -- --check`
  - `cargo test --manifest-path rust/Cargo.toml --locked` (22/22)
  - `cargo clippy --release --manifest-path rust/Cargo.toml --all-targets --locked -- -D warnings`
- `.agents/teamwork/` MUST be ignored by `.gitignore` while `.agents/rules/`, `.agents/skills/`, `.agents/agents/`, `.agents/scripts/`, and `.agents/hooks.json` remain tracked.

## Code Layout
```
/home/antigravity/josaum/jcube/
├── AGENTS.md                                       # [M1] Always-on Antigravity root rule (<6 KB)
├── CLAUDE.md                                       # [M1] Reconciled Claude Code guide
├── CONTRIBUTING.md                                 # [M1] Reconciled contributor guide
├── CHANGELOG.md                                    # [M4] Keep a Changelog 2.0.0 (+ backfilled Unreleased)
├── .gitignore                                      # [M1] Add .agents/teamwork/ exclusion
├── .githooks/
│   └── commit-msg                                  # [M3] Installable Conventional Commits hook
├── .github/
│   └── PULL_REQUEST_TEMPLATE.md                    # [M3] Structured PR template
├── .agents/
│   ├── hooks.json                                  # [M3] Strict protojson Antigravity lifecycle hooks
│   ├── rules/                                      # [M1] 8 flat modular rules (strict snake_case trigger)
│   │   ├── invariants-and-architecture.md
│   │   ├── python-standards.md
│   │   ├── rust-and-lean-standards.md
│   │   ├── testing-standards.md
│   │   ├── git-and-evolution.md
│   │   ├── problem-solving-and-research.md
│   │   ├── self-critic-and-tech-debt.md
│   │   └── docs-and-changelog.md
│   ├── skills/                                     # [M2] 8 progressive-disclosure skills + references/
│   │   ├── swe-problem-structuring/
│   │   ├── swe-problem-solving/
│   │   ├── sota-paper-research/
│   │   ├── hypothesis-and-discovery/
│   │   ├── session-and-milestone-ops/
│   │   ├── adr-and-evolution/
│   │   ├── self-critic-and-debt/
│   │   └── test-and-git-hygiene/
│   ├── agents/                                     # [M2] 2 read-only specialist custom subagents
│   │   ├── self-critic.md
│   │   └── research-synthesizer.md
│   ├── scripts/                                    # [M3] Stdlib-only, ruff-clean hook & validator scripts
│   │   ├── pre_tool_guard.py
│   │   ├── commit_msg_check.py
│   │   └── validate_customizations.py
│   └── teamwork/                                   # [IGNORED in .gitignore] Ephemeral agent metadata only
├── docs/
│   ├── README.md                                   # [M4] Updated additive index
│   ├── engineering/                                # [M4] Living governance & engineering OS docs
│   │   ├── CHARTER.md
│   │   ├── INVARIANTS.md
│   │   ├── ROADMAP_AND_MILESTONES.md
│   │   ├── SESSION_LOG.md
│   │   ├── LESSONS_LEARNED.md
│   │   └── TECH_DEBT.md
│   ├── adr/                                        # [M4] MADR 4.0.0 ADRs + Y-Statement log
│   │   ├── README.md
│   │   ├── 0000-use-madr-and-engineering-os.md
│   │   └── DECISION_LOG.md
│   └── research/                                   # [M4] Lab notebook & SOTA literature hub
│       ├── HYPOTHESES_AND_DISCOVERIES.md
│       └── SOTA_LITERATURE.md
├── tests/
│   └── e2e_antigravity/                            # [E2E] Requirement-driven 4-tier opaque-box E2E suite
│       ├── __init__.py
│       ├── helpers.py
│       ├── test_tier1_features.py
│       ├── test_tier2_boundaries.py
│       ├── test_tier3_interactions.py
│       └── test_tier4_scenarios.py
├── PROJECT.md                                      # Project Orchestrator living scope document
├── TEST_INFRA.md                                   # [E2E] E2E testing architecture & inventory
└── TEST_READY.md                                   # [E2E] E2E completion signal & coverage summary
```
