"""Tier 4 — End-to-End Engineering Lifecycle Scenarios (10 full multi-step workflows, zero skips)."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
import tomllib

from tests.e2e_antigravity.helpers import (
    AGENTS_MD_MAX_BYTES,
    ALWAYS_ON_AGGREGATE_MAX_BYTES,
    AUTHOR_NAME,
    AUTHOR_ORCID,
    BASELINE_DOCS_README_LINKS,
    COGNITIVE_BIAS_PATTERNS,
    EXPECTED_ADR_DOCS,
    EXPECTED_AGENTS,
    EXPECTED_ENGINEERING_DOCS,
    EXPECTED_RESEARCH_DOCS,
    EXPECTED_RULES,
    EXPECTED_SCRIPTS,
    EXPECTED_SKILLS,
    ISO_DATE_RE,
    KEBAB_CASE_RE,
    LICENSE_ID,
    NEGATIVE_TRIGGER_RE,
    PACKAGE_NAME,
    PACKAGE_VERSION,
    PYTHON_REQUIRES,
    RULE_DESCRIPTION_MAX_CHARS,
    RULE_FILE_MAX_BYTES,
    RUST_CRATE_NAME,
    SKILL_DESCRIPTION_MAX_CHARS,
    SKILL_MAX_BYTES,
    SKILL_MAX_LINES,
    VALID_RULE_TRIGGERS,
    clone_repo_for_mutation,
    extract_cited_repo_paths,
    extract_ids,
    extract_imports_from_python,
    extract_relative_links,
    find_invalid_changelog_headings,
    get_repo_root,
    isolated_cargo_target_dir,
    measure_customization_budgets,
    missing_regex_patterns,
    mutate_frontmatter_key,
    parse_frontmatter,
    read_skill_bundle_text,
    run_command_checked,
    run_commit_msg_check,
    run_githook_commit_msg,
    run_pre_tool_via_hooks_json,
    run_validate_customizations,
    validate_globs_field,
    validate_hooks_json_schema,
    validate_invariant_entries,
    validate_tech_debt_entries,
)


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return get_repo_root()


def test_scenario_01_antigravity_discovery_and_dual_20k_token_budget(repo_root: Path) -> None:
    """Walk complete Antigravity discovery tree and simulate dedicated rules + shared customization 20k budgets."""
    # 1. Root AGENTS.md & teamwork isolation
    agents_md = repo_root / "AGENTS.md"
    assert agents_md.is_file()
    agents_bytes = agents_md.read_bytes()
    assert 1 <= len(agents_bytes) <= AGENTS_MD_MAX_BYTES
    assert parse_frontmatter(agents_bytes.decode("utf-8")).has_frontmatter is False

    teamwork_dir = repo_root / ".agents" / "teamwork"
    if teamwork_dir.is_dir():
        leaked = [p for p in teamwork_dir.rglob("*") if p.is_file() and p.name.upper() in {"AGENTS.MD", "GEMINI.MD"}]
        assert not leaked, f"Leaked discovery rule files in .agents/teamwork/: {leaked}"

    # 2. Flat 1-level .agents/rules/ with exact 8 expected files
    rules_dir = repo_root / ".agents" / "rules"
    assert rules_dir.is_dir()
    assert not [p for p in rules_dir.iterdir() if p.is_dir()], ".agents/rules/ must have zero subdirectories"
    found_rules = {p.name for p in rules_dir.glob("*.md")}
    assert found_rules == set(EXPECTED_RULES.keys()), (
        f"Rules mismatch: expected {sorted(EXPECTED_RULES)}, got {sorted(found_rules)}"
    )
    for fname, expected_trigger in EXPECTED_RULES.items():
        rpath = rules_dir / fname
        rbytes = rpath.read_bytes()
        assert len(rbytes) < RULE_FILE_MAX_BYTES
        fm = parse_frontmatter(rbytes.decode("utf-8"))
        assert fm.has_frontmatter and fm.errors == ()
        assert fm.data.get("trigger") == expected_trigger and fm.data["trigger"] in VALID_RULE_TRIGGERS
        desc = str(fm.data.get("description", ""))
        assert 1 <= len(desc.strip()) <= RULE_DESCRIPTION_MAX_CHARS
        if expected_trigger == "glob":
            ok, err = validate_globs_field(fm)
            assert ok, f"{fname}: {err}"

    # 3. Zero deprecated workflows & exact 8 skills
    assert not (repo_root / ".agents" / "workflows").exists()
    skills_dir = repo_root / ".agents" / "skills"
    found_skills = {p.name for p in skills_dir.iterdir() if p.is_dir()}
    assert found_skills == set(EXPECTED_SKILLS), (
        f"Skills mismatch: expected {sorted(EXPECTED_SKILLS)}, got {sorted(found_skills)}"
    )
    for sname in EXPECTED_SKILLS:
        sfile = skills_dir / sname / "SKILL.md"
        assert sfile.is_file()
        sbytes = sfile.read_bytes()
        stext = sbytes.decode("utf-8")
        assert len(stext.splitlines()) < SKILL_MAX_LINES
        assert len(sbytes) < SKILL_MAX_BYTES
        fm = parse_frontmatter(stext)
        assert fm.has_frontmatter and fm.errors == ()
        assert fm.data.get("name") == sname and KEBAB_CASE_RE.match(sname)
        desc = str(fm.data.get("description", ""))
        assert 1 <= len(desc.strip()) <= SKILL_DESCRIPTION_MAX_CHARS
        assert NEGATIVE_TRIGGER_RE.search(desc), f"Skill {sname} missing negative trigger"
        assert list((skills_dir / sname / "references").rglob("*.md")), f"Skill {sname} missing references/*.md"
        broken = [lk.raw_target for lk in extract_relative_links(sfile, repo_root=repo_root) if not lk.exists]
        assert not broken, f"Skill {sname} has broken links: {broken}"

    # 4. Exact 2 read-only specialist subagents
    agents_dir = repo_root / ".agents" / "agents"
    found_agents = {p.stem for p in agents_dir.glob("*.md")}
    assert found_agents == set(EXPECTED_AGENTS)
    for aname in EXPECTED_AGENTS:
        fm = parse_frontmatter((agents_dir / f"{aname}.md").read_text(encoding="utf-8"))
        assert fm.has_frontmatter and fm.errors == ()
        assert fm.data.get("name") == aname
        assert fm.data.get("subagent") is True and fm.data.get("mainAgent") is False
        assert fm.data.get("model") == "inherit" and fm.data.get("commandExecutionPolicy") == "off"
        assert "tools" not in fm.data

    # 5. Dual 20,000-token budget simulation
    budgets = measure_customization_budgets(repo_root)
    assert budgets["total_always_on_bytes"] < ALWAYS_ON_AGGREGATE_MAX_BYTES
    assert budgets["total_always_on_tokens"] < 5_000
    conservative_custom_tokens = budgets["total_customization_metadata_bytes"] / 3
    assert conservative_custom_tokens < 4_000, (
        f"Customization metadata estimate {conservative_custom_tokens:.0f} tokens >= 4000"
    )

    # 6. .agents/hooks.json schema + script resolution
    hooks_data = json.loads((repo_root / ".agents" / "hooks.json").read_text(encoding="utf-8"))
    assert validate_hooks_json_schema(hooks_data) == []
    for group in hooks_data.values():
        if isinstance(group, dict) and group.get("enabled") is not False:
            for entry in group.get("PreToolUse", []):
                for handler in entry.get("hooks", []):
                    cmd = handler["command"]
                    assert not re.search(r"(?:^|\s)/\S*scripts/", cmd), f"Hook command must be relative: {cmd!r}"
                    m = re.search(r"(?:^|\s)(?:\./)?(scripts/[^\s\"']+)", cmd)
                    assert m is not None and (repo_root / ".agents" / m.group(1)).is_file()


def test_scenario_02_new_contributor_onboarding_and_solo_ai_attribution(repo_root: Path) -> None:
    """Trace new contributor/agent onboarding across identity, setup guides, and conditional attribution."""
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject["project"]
    assert proj["name"] == PACKAGE_NAME
    assert proj["version"] == PACKAGE_VERSION
    assert proj["requires-python"] == PYTHON_REQUIRES
    lic = proj["license"]
    assert lic == LICENSE_ID or (isinstance(lic, dict) and lic.get("text") == LICENSE_ID)

    cff_text = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    license_text = (repo_root / "LICENSE").read_text(encoding="utf-8")
    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    charter_text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")

    for label, text in (
        ("CITATION.cff", cff_text),
        ("README.md", readme_text),
        ("CHARTER.md", charter_text),
        ("AGENTS.md", agents_text),
    ):
        assert AUTHOR_ORCID in text, f"{label} missing ORCID {AUTHOR_ORCID}"

    for label, text in (("LICENSE", license_text), ("CHARTER.md", charter_text), ("AGENTS.md", agents_text)):
        assert LICENSE_ID in text, f"{label} missing MIT license"
        assert AUTHOR_NAME in text, f"{label} missing solo author {AUTHOR_NAME}"

    assert not missing_regex_patterns(
        charter_text,
        [
            ("Solo + AI Co-Authored-By", r"Co-Authored-By"),
            ("Small Team CODEOWNERS", r"\bCODEOWNERS\b"),
            ("Small Team DRI", r"\bDRI\b"),
            ("Multi-Team All Contributors", r"All\s+Contributors"),
            ("Multi-Team CRediT", r"\bCRediT\b"),
            ("CRediT Z39.104-2022", r"Z39\.104-2022"),
            ("RACI", r"\bRACI\b"),
        ],
    )
    assert not (repo_root / ".github" / "CODEOWNERS").exists()

    ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "legacy-model-reference" in ci_text and "JCUBE_REQUIRE_NATIVE=1" in ci_text
    for guide in ("CLAUDE.md", "CONTRIBUTING.md"):
        gtext = (repo_root / guide).read_text(encoding="utf-8")
        assert not re.search(r"pip\s+install[^\n]*\[[^\]]*torch", gtext, re.IGNORECASE)
        stale_ci = [
            ln
            for ln in gtext.splitlines()
            if "test-torch" in ln
            and not re.search(r"legacy|replac|renam|retir|former|removed|not\b|no\s+longer", ln, re.I)
        ]
        assert not stale_ci, f"{guide} still references obsolete test-torch CI job"


def test_scenario_03_bugfix_commit_pr_template_and_hook_guardrail_workflow(repo_root: Path) -> None:
    """Simulate a full bug-fix lifecycle exercising hooks.json -> pre_tool_guard, commit checks, and PR template."""
    # 1. Safe commands & writes allowed through hooks.json
    for tool_name, args in (
        ("run_command", {"CommandLine": "git status"}),
        ("run_command", {"CommandLine": "git push --force-with-lease origin feat/foo"}),
        ("run_command", {"CommandLine": "pytest tests/test_ontology_model.py"}),
        ("write_file", {"file_path": "event_jepa_cube/ontology.py", "path": "event_jepa_cube/ontology.py"}),
        ("edit_file", {"file_path": "tests/test_ontology_model.py", "path": "tests/test_ontology_model.py"}),
        ("write_to_file", {"TargetFile": "event_jepa_cube/ontology.py"}),
        ("replace_file_content", {"TargetFile": "tests/test_ontology_model.py"}),
    ):
        res = run_pre_tool_via_hooks_json(tool_name, args, repo_root=repo_root)
        assert res.returncode == 0 and res.json_error is None and res.unknown_keys == ()
        assert res.parsed_json == {} or (
            res.parsed_json is not None and res.parsed_json.get("decision") in {"allow", "auto_approve"}
        ), f"Safe call {tool_name}({args}) blocked: {res.parsed_json}"

    # 2. Destructive shell commands & protected file writes denied via exit 0 protojson
    for tool_name, args in (
        ("run_command", {"CommandLine": "git push --force origin main"}),
        ("run_command", {"CommandLine": "git reset --hard"}),
        ("run_command", {"CommandLine": "rm -rf /"}),
        ("run_command", {"CommandLine": "rm -rf .git"}),
        ("write_file", {"file_path": ".git/HEAD", "path": ".git/HEAD"}),
        ("edit_file", {"file_path": ".env", "path": ".env"}),
        ("write_to_file", {"TargetFile": "keys/server.pem"}),
        ("replace_file_content", {"TargetFile": "credentials.json"}),
        ("write_file", {"file_path": ".agents/teamwork/AGENTS.md", "path": ".agents/teamwork/AGENTS.md"}),
    ):
        res = run_pre_tool_via_hooks_json(tool_name, args, repo_root=repo_root)
        assert res.returncode == 0, f"PreToolUse must exit 0 to deny {tool_name}({args}), got {res.returncode}"
        assert res.json_error is None and res.unknown_keys == ()
        assert res.parsed_json is not None and res.parsed_json.get("decision") == "deny"
        assert str(res.parsed_json.get("reason", "")).strip()

    # 3. Commit-message enforcement (invalid rejected, valid & auto-messages accepted)
    for bad_msg in ("fixed bug\n", "FEAT: uppercase\n", "feat: " + ("a" * 80) + "\n"):
        assert run_commit_msg_check(bad_msg, repo_root=repo_root).returncode != 0
        assert run_githook_commit_msg(bad_msg, repo_root=repo_root).returncode != 0

    realistic_fix = (
        "fix(ontology): guard empty basis denominator\n\n"
        "Prevents division by zero on degenerate single-node graphs.\n\n"
        "Refs: INV-004\n"
        "Co-Authored-By: Claude <noreply@anthropic.com>\n"
    )
    assert run_commit_msg_check(realistic_fix, repo_root=repo_root, use_stdin=False).returncode == 0
    assert run_commit_msg_check(realistic_fix, repo_root=repo_root, use_stdin=True).returncode == 0
    assert run_githook_commit_msg(realistic_fix, repo_root=repo_root).returncode == 0

    for auto_or_commented in (
        "Merge branch 'feat/x' into main\n",
        'Revert "feat: foo"\n',
        "# comment line\nfix(ci): update lock\n",
    ):
        assert run_commit_msg_check(auto_or_commented, repo_root=repo_root).returncode == 0

    # 4. PR template completeness
    pr_text = (repo_root / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    assert not missing_regex_patterns(
        pr_text,
        [
            ("Verification Evidence", r"Verification|Evidence"),
            ("Invariants", r"Invariant|INV-"),
            ("Tech Debt", r"Debt|TD-"),
            ("Tests / Regression", r"test|regression"),
            ("Changelog", r"CHANGELOG|\[Unreleased\]"),
        ],
    )


def test_scenario_04_sota_paper_to_hypothesis_to_spike_to_adr_lifecycle(repo_root: Path) -> None:
    """Verify scientific R&D chain: SOTA literature -> falsifiable HYP-NNN spike -> immutable MADR ADR."""
    sota_skill = read_skill_bundle_text(repo_root / ".agents" / "skills" / "sota-paper-research")
    assert not missing_regex_patterns(
        sota_skill,
        [
            ("Keshav", r"Keshav"),
            ("Five Cs", r"(?:Five|5)\s+Cs"),
            ("verbatim", r"verbatim"),
            ("Critique Card", r"Critique\s+Card|Assumptions"),
            ("BibTeX/DOI", r"BibTeX|\bDOI\b"),
        ],
    )

    sota_doc = repo_root / "docs" / "research" / "SOTA_LITERATURE.md"
    sota_text = sota_doc.read_text(encoding="utf-8")
    assert "SOTA_2026.md" in sota_text
    assert re.search(
        r"(?:references|tailflow_references|streaming_evt_references|\*)\.bib|paper/[^\s`]*\.bib", sota_text
    )
    assert all(lk.exists for lk in extract_relative_links(sota_doc, repo_root=repo_root))

    hyp_combined = (
        read_skill_bundle_text(repo_root / ".agents" / "skills" / "hypothesis-and-discovery")
        + "\n"
        + (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text(encoding="utf-8")
    )
    assert len(extract_ids(hyp_combined, "HYP")) >= 2
    assert not missing_regex_patterns(
        hyp_combined,
        [
            ("We believe / falsifiable", r"We\s+believe|falsif"),
            ("Timeboxed Spike", r"Spike"),
            ("Negative Results", r"Negative\s+Results"),
        ],
    )

    adr_0000 = repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md"
    adr_fm = parse_frontmatter(adr_0000.read_text(encoding="utf-8"))
    assert adr_fm.has_frontmatter and adr_fm.errors == () and str(adr_fm.data.get("status", "")).lower() == "accepted"
    assert ISO_DATE_RE.match(str(adr_fm.data.get("date", "")))
    assert all(
        lk.exists for lk in extract_relative_links(repo_root / "docs" / "adr" / "README.md", repo_root=repo_root)
    )
    assert re.search(r"Y-Statement", (repo_root / "docs" / "adr" / "DECISION_LOG.md").read_text(encoding="utf-8"), re.I)

    rs_agent = parse_frontmatter(
        (repo_root / ".agents" / "agents" / "research-synthesizer.md").read_text(encoding="utf-8")
    )
    assert rs_agent.data.get("commandExecutionPolicy") == "off" and "tools" not in rs_agent.data
    assert re.search(r"SOTA_LITERATURE|HYPOTHESES_AND_DISCOVERIES|Keshav", rs_agent.body, re.IGNORECASE)


def test_scenario_05_milestone_readiness_self_critic_and_tech_debt_audit(repo_root: Path) -> None:
    """Verify end-of-milestone readiness across roadmap, session log, lessons learned, tech debt, and self-critic."""
    roadmap = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    assert not missing_regex_patterns(
        roadmap,
        [
            ("v0.3.0..v0.5.1 history", r"v0\.5\.1"),
            ("v0.6+ upcoming", r"v0\.6(\.0)?|v1\.0"),
            ("Objective", r"Objective|Goal"),
            ("Non-Goals", r"Non-Goals?"),
            ("Dependencies", r"Dependenc"),
            ("Risks", r"Risk"),
            ("DoD / Exit Criteria", r"Definition\s+of\s+Done|Exit\s+Criteria|\bDoD\b"),
            ("Release Readiness Gate", r"Release\s+Readiness|Readiness\s+Gate"),
        ],
    )

    session = (repo_root / "docs" / "engineering" / "SESSION_LOG.md").read_text(encoding="utf-8")
    assert re.search(r"\b202\d-\d{2}-\d{2}\b", session)
    assert not missing_regex_patterns(
        session,
        [
            ("Goal", r"\bGoal\b"),
            ("Deliverables", r"Deliverable"),
            ("Decisions", r"Decision"),
            ("Verification", r"Verification"),
            ("Next/Blockers", r"\bNext\b|Blocker"),
        ],
    )

    lessons = (repo_root / "docs" / "engineering" / "LESSONS_LEARNED.md").read_text(encoding="utf-8")
    assert re.search(r"blameless|postmortem", lessons, re.IGNORECASE)
    assert re.search(r"graduat|rule|hook|test", lessons, re.IGNORECASE)

    td_text = (repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text(encoding="utf-8")
    assert len(extract_ids(td_text, "TD")) >= 8
    entries, td_errors = validate_tech_debt_entries(td_text, min_entries=8)
    assert len(entries) >= 8 and not td_errors, f"TECH_DEBT.md per-entry 8-field violations: {td_errors}"

    critic_combined = (
        (repo_root / ".agents" / "rules" / "self-critic-and-tech-debt.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "self-critic-and-debt")
        + "\n"
        + (repo_root / ".agents" / "agents" / "self-critic.md").read_text(encoding="utf-8")
    )
    assert not missing_regex_patterns(
        critic_combined,
        [
            ("evidence before completion", r"evidence"),
            ("Gary Klein Pre-Mortem", r"Klein|Pre-Mortem"),
            ("5-point Self-Critic rubric", r"Steelman|Failure\s+Mode|Invariant"),
            ("Cognitive bias audit", r"Cognitive\s+Bias"),
            ("TODO(TD-NNN)", r"TODO\(TD-|TD-NNN"),
        ],
    )
    matched_biases = [lbl for lbl, pat in COGNITIVE_BIAS_PATTERNS if re.search(pat, critic_combined, re.IGNORECASE)]
    assert len(matched_biases) >= 2, (
        f"Self-critic Cognitive Bias audit must cover >=2 recognized biases, matched: {matched_biases}"
    )


def test_scenario_06_problem_structuring_and_solving_knowledge_flow(repo_root: Path) -> None:
    """Trace structured engineering reasoning from ambiguous triage through RFCs to disciplined execution."""
    rule_fm = parse_frontmatter(
        (repo_root / ".agents" / "rules" / "problem-solving-and-research.md").read_text(encoding="utf-8")
    )
    assert rule_fm.data.get("trigger") == "model_decision"
    assert "swe-problem-structuring" in rule_fm.body and "swe-problem-solving" in rule_fm.body

    struct_dir = repo_root / ".agents" / "skills" / "swe-problem-structuring"
    solve_dir = repo_root / ".agents" / "skills" / "swe-problem-solving"
    assert all(lk.exists for lk in extract_relative_links(struct_dir / "SKILL.md", repo_root=repo_root))
    assert all(lk.exists for lk in extract_relative_links(solve_dir / "SKILL.md", repo_root=repo_root))

    assert not missing_regex_patterns(
        read_skill_bundle_text(struct_dir),
        [
            ("Cynefin 5C", r"Cynefin"),
            ("SCQA", r"\bSCQA\b"),
            ("MECE Issue Trees", r"\bMECE\b"),
            ("First Principles", r"First\s+Principles"),
            ("Design Docs / RFCs", r"Design\s+Doc|\bRFC\b"),
            ("Non-Goals & Alternatives", r"Non-Goals?"),
            ("RFC 2119", r"RFC\s*2119"),
            ("5 Whys + Fishbone/Fault Tree", r"(5|Five)\s+Whys"),
        ],
    )
    assert not missing_regex_patterns(
        read_skill_bundle_text(solve_dir),
        [
            ("Polya 4-Step", r"P[óo]lya"),
            ("Scientific Debugging", r"Scientific\s+Debugging"),
            ("MRE", r"Minimal\s+Reproducible\s+Example|\bMRE\b"),
            ("git bisect", r"git\s+bisect"),
            ("Delta Debugging", r"Delta\s+Debugging"),
            ("Inversion", r"\bInversion\b"),
            ("Steelmanning", r"Steelman"),
            ("Walking Skeleton / Tracer Bullets", r"Walking\s+Skeleton|Tracer\s+Bullet"),
        ],
    )

    for sdir in (struct_dir, solve_dir):
        fm = parse_frontmatter((sdir / "SKILL.md").read_text(encoding="utf-8"))
        assert NEGATIVE_TRIGGER_RE.search(str(fm.data.get("description", "")))


def _is_forbidden_or_build_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    if norm.startswith((".agents/teamwork/", ".agents/workflows/", "rust/target/")):
        return True
    return Path(norm).name == "CODEOWNERS"


def test_scenario_07_invariants_enforcement_traceability(repo_root: Path) -> None:
    """Trace INV-001..INV-012+ in docs/engineering/INVARIANTS.md to concrete existing repo files and active rules."""
    inv_path = repo_root / "docs" / "engineering" / "INVARIANTS.md"
    inv_text = inv_path.read_text(encoding="utf-8")
    assert len(extract_ids(inv_text, "INV")) >= 12
    entries, inv_errors = validate_invariant_entries(inv_text, min_entries=12)
    assert len(entries) >= 12 and not inv_errors, (
        f"INVARIANTS.md per-invariant enforcement locus violations: {inv_errors}"
    )

    assert not missing_regex_patterns(
        inv_text,
        [
            ("zero-torch / PEP 562", r"zero[- ]`?torch`?|without.*`?torch`?|PEP\s*562|__getattr__"),
            ("pure Rust C ABI / no PyO3", r"C\s+ABI|PyO3"),
            ("Lean 0 sorry", r"0\s+sorry"),
            ("EVT / GPD / monotonic tail", r"monotonic|\bGPD\b|\bEVT\b|tail"),
            ("node identity / safe artifacts", r"identity|pickle|Arrow"),
            ("JCUBE_REQUIRE_NATIVE=1", r"JCUBE_REQUIRE_NATIVE=1"),
            ("Tier 1 Formal Proof/Types", r"Lean|Formal\s+Proof|Type\s+System"),
            ("Tier 2 DbC/Asserts", r"DbC|Design\s+by\s+Contract|Runtime\s+Assert"),
            ("Tier 3 PBT/Unit", r"PBT|Property[- ]Based|Unit"),
            ("Tier 4 Fitness Functions", r"Fitness\s+Function"),
            ("Tier 5 Review Gate", r"Review(?:.{0,45}Gate|[- ]Only)|Code\s+Review"),
        ],
    )

    cited = extract_cited_repo_paths(inv_text)
    concrete_cited = [p for p in cited if not _is_forbidden_or_build_path(p)]
    missing_files = [p for p in concrete_cited if not (repo_root / p).exists()]
    assert not missing_files, f"INVARIANTS.md cites nonexistent concrete repo paths: {missing_files}"
    existing_cited = [p for p in concrete_cited if (repo_root / p).exists()]
    assert len(existing_cited) >= 6, (
        f"INVARIANTS.md must trace >=6 concrete existing repo files, found {len(existing_cited)}: {existing_cited}"
    )

    for rel in (
        "AGENTS.md",
        ".agents/rules/invariants-and-architecture.md",
        ".agents/rules/testing-standards.md",
    ):
        text = (repo_root / rel).read_text(encoding="utf-8")
        assert re.search(r"INVARIANTS\.md|INV-", text), f"{rel} does not reference INVARIANTS.md / INV-"


def test_scenario_08_customization_validator_strict_and_json_e2e(repo_root: Path, tmp_path: Path) -> None:
    """Validate --strict --json pass, stdlib-only purity, and 5 isolated negative mutation detections."""
    # 1. Clean repo passes --strict --json
    clean_res = run_validate_customizations(repo_root=repo_root, target_root=repo_root, strict=True, as_json=True)
    assert clean_res.returncode == 0, f"Validator failed on repo_root:\n{clean_res.stdout}\n{clean_res.stderr}"
    assert clean_res.json_error is None and clean_res.parsed_json is not None

    # 2. All .agents/scripts/*.py are stdlib-only
    scripts_dir = repo_root / ".agents" / "scripts"
    for sname in EXPECTED_SCRIPTS:
        assert (scripts_dir / sname).is_file(), f"Missing required script: {sname}"
    all_scripts = sorted(scripts_dir.glob("*.py"))
    assert all_scripts, "No Python scripts found in .agents/scripts/"
    sibling_stems = {p.stem for p in all_scripts}
    for script_path in all_scripts:
        imports = extract_imports_from_python(script_path)
        disallowed = [m for m in imports if m not in sys.stdlib_module_names and m not in sibling_stems]
        assert not disallowed, f"{script_path.name} imports third-party modules: {disallowed}"

    # 3. Baseline sandbox clone passes
    base = clone_repo_for_mutation(repo_root, tmp_path / "base")
    base_res = run_validate_customizations(repo_root=repo_root, target_root=base, strict=True, as_json=True)
    assert base_res.returncode == 0 and base_res.json_error is None

    # 4. Five distinct isolated negative mutations must fail with valid JSON
    # Mut 1: camelCase trigger
    m1 = clone_repo_for_mutation(repo_root, tmp_path / "m1")
    r1 = m1 / ".agents" / "rules" / "git-and-evolution.md"
    r1.write_text(
        mutate_frontmatter_key(r1.read_text(encoding="utf-8"), "trigger", "trigger: modelDecision"), encoding="utf-8"
    )
    res1 = run_validate_customizations(repo_root=repo_root, target_root=m1, strict=True, as_json=True)
    assert res1.returncode != 0 and res1.json_error is None

    # Mut 2: deprecated .agents/workflows/legacy.md resurrected
    m2 = clone_repo_for_mutation(repo_root, tmp_path / "m2")
    wf = m2 / ".agents" / "workflows" / "legacy.md"
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("# Legacy workflow\n", encoding="utf-8")
    res2 = run_validate_customizations(repo_root=repo_root, target_root=m2, strict=True, as_json=True)
    assert res2.returncode != 0 and res2.json_error is None

    # Mut 3: skill name mismatch
    m3 = clone_repo_for_mutation(repo_root, tmp_path / "m3")
    s3 = m3 / ".agents" / "skills" / "swe-problem-solving" / "SKILL.md"
    s3.write_text(
        mutate_frontmatter_key(s3.read_text(encoding="utf-8"), "name", "name: wrong-skill-name"), encoding="utf-8"
    )
    res3 = run_validate_customizations(repo_root=repo_root, target_root=m3, strict=True, as_json=True)
    assert res3.returncode != 0 and res3.json_error is None

    # Mut 4: invalid hooks.json event
    m4 = clone_repo_for_mutation(repo_root, tmp_path / "m4")
    hf = m4 / ".agents" / "hooks.json"
    hdata = json.loads(hf.read_text(encoding="utf-8"))
    next(iter(hdata.values()))["BogusEvent"] = []
    hf.write_text(json.dumps(hdata, indent=2), encoding="utf-8")
    res4 = run_validate_customizations(repo_root=repo_root, target_root=m4, strict=True, as_json=True)
    assert res4.returncode != 0 and res4.json_error is None

    # Mut 5: teamwork AGENTS.md isolation breach
    m5 = clone_repo_for_mutation(repo_root, tmp_path / "m5")
    poison = m5 / ".agents" / "teamwork" / "AGENTS.md"
    poison.parent.mkdir(parents=True, exist_ok=True)
    poison.write_text("# Leaked rule\n", encoding="utf-8")
    res5 = run_validate_customizations(repo_root=repo_root, target_root=m5, strict=True, as_json=True)
    assert res5.returncode != 0 and res5.json_error is None


def test_scenario_09_repository_integrity_and_zero_breakage_baseline(repo_root: Path) -> None:
    """Verify .gitignore live check-ignore, ruff check/format, isolated Cargo fmt/test/clippy, and zero-torch."""
    # 1. Live git check-ignore isolation
    gi_lines = [
        ln.strip()
        for ln in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert any(re.match(r"^/?\.agents/teamwork/?$", ln) for ln in gi_lines)
    assert not any(re.match(r"^/?\.agents/?$", ln) for ln in gi_lines)

    assert run_command_checked(["git", "check-ignore", "-q", ".agents/teamwork/probe.md"], repo_root).returncode == 0
    for tracked in (
        ".agents/hooks.json",
        ".agents/rules/testing-standards.md",
        ".agents/skills/self-critic-and-debt/SKILL.md",
        ".agents/agents/self-critic.md",
        ".agents/scripts/validate_customizations.py",
    ):
        chk = run_command_checked(["git", "check-ignore", "-q", tracked], repo_root)
        assert chk.returncode != 0, f"Tracked customization path must NOT be gitignored: {tracked}"

    # 2. Python lint & format baseline
    ruff_bin = shutil.which("ruff")
    ruff_cmd = [ruff_bin] if ruff_bin else [sys.executable, "-m", "ruff"]
    r_chk = run_command_checked([*ruff_cmd, "check", "."], cwd=repo_root)
    assert r_chk.returncode == 0, f"ruff check . failed:\n{r_chk.stdout}\n{r_chk.stderr}"
    r_fmt = run_command_checked([*ruff_cmd, "format", "--check", "."], cwd=repo_root)
    assert r_fmt.returncode == 0, f"ruff format --check . failed:\n{r_fmt.stdout}\n{r_fmt.stderr}"

    # 3. Rust baseline with strictly isolated CARGO_TARGET_DIR outside repo_root
    target_dir = isolated_cargo_target_dir(repo_root)
    assert not target_dir.resolve().is_relative_to(repo_root.resolve()), (
        f"CARGO_TARGET_DIR must lie outside repo_root: {target_dir}"
    )
    had_rust_target = (repo_root / "rust" / "target").exists()
    cargo_env = {**os.environ, "CARGO_TARGET_DIR": str(target_dir)}

    c_fmt = run_command_checked(
        ["cargo", "fmt", "--manifest-path", "rust/Cargo.toml", "--", "--check"],
        cwd=repo_root,
        env=cargo_env,
    )
    assert c_fmt.returncode == 0, f"cargo fmt --check failed:\n{c_fmt.stdout}\n{c_fmt.stderr}"

    c_test = run_command_checked(
        ["cargo", "test", "--manifest-path", "rust/Cargo.toml", "--locked"],
        cwd=repo_root,
        env=cargo_env,
        timeout=480.0,
    )
    assert c_test.returncode == 0, f"cargo test --locked failed:\n{c_test.stdout}\n{c_test.stderr}"
    cargo_toml = tomllib.loads((repo_root / "rust" / "Cargo.toml").read_text(encoding="utf-8"))
    passed_counts = [int(m.group(1)) for m in re.finditer(r"(\d+)\s+passed;", c_test.stdout)]
    total_passed = sum(passed_counts)
    min_expected = 22 if cargo_toml.get("package", {}).get("name") == RUST_CRATE_NAME else 1
    assert total_passed >= min_expected, f"Expected >={min_expected} Rust tests passed, got {total_passed}"

    c_clippy = run_command_checked(
        [
            "cargo",
            "clippy",
            "--release",
            "--manifest-path",
            "rust/Cargo.toml",
            "--all-targets",
            "--locked",
            "--",
            "-D",
            "warnings",
        ],
        cwd=repo_root,
        env=cargo_env,
        timeout=480.0,
    )
    assert c_clippy.returncode == 0, f"cargo clippy failed:\n{c_clippy.stdout}\n{c_clippy.stderr}"
    assert (repo_root / "rust" / "target").exists() == had_rust_target, "Rust check polluted repo_root/rust/target!"

    # 4. Zero-torch packaging invariant
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = list(pyproject.get("project", {}).get("dependencies", []))
    for extra_deps in pyproject.get("project", {}).get("optional-dependencies", {}).values():
        deps.extend(extra_deps)
    torch_deps = [d for d in deps if re.match(r"^torch(\b|\[|[<>=!~])", str(d), re.IGNORECASE)]
    assert not torch_deps, f"Zero-torch invariant violated in pyproject.toml: {torch_deps}"


def test_scenario_10_documentation_navigation_diataxis_and_changelog_integrity(repo_root: Path) -> None:
    """Crawl entire governance/customization docs graph for zero broken links, Diataxis, and Keep a Changelog 2.0.0."""
    # 1. docs/README.md links all 11 new docs + baseline docs
    docs_readme = repo_root / "docs" / "README.md"
    readme_links = {lk.resolved_path for lk in extract_relative_links(docs_readme, repo_root=repo_root) if lk.exists}
    for base_doc in BASELINE_DOCS_README_LINKS[:4]:
        assert (repo_root / "docs" / base_doc).resolve() in readme_links, f"Missing baseline link {base_doc}"
    for rel in (
        *[f"docs/engineering/{d}" for d in EXPECTED_ENGINEERING_DOCS],
        *[f"docs/adr/{d}" for d in EXPECTED_ADR_DOCS],
        *[f"docs/research/{d}" for d in EXPECTED_RESEARCH_DOCS],
    ):
        assert (repo_root / rel).resolve() in readme_links, f"docs/README.md missing {rel}"

    # 2. Full relative-link crawl across all new governance docs & skills
    crawl_files: list[Path] = [repo_root / "AGENTS.md", docs_readme]
    for folder in ("docs/engineering", "docs/adr", "docs/research"):
        crawl_files.extend(sorted((repo_root / folder).glob("*.md")))
    for sname in EXPECTED_SKILLS:
        sdir = repo_root / ".agents" / "skills" / sname
        crawl_files.append(sdir / "SKILL.md")
        refs = sdir / "references"
        if refs.is_dir():
            crawl_files.extend(sorted(refs.rglob("*.md")))

    broken_all: list[str] = []
    for md_file in crawl_files:
        for lk in extract_relative_links(md_file, repo_root=repo_root):
            if not lk.exists:
                broken_all.append(f"{md_file.relative_to(repo_root)}:L{lk.line_number} -> {lk.raw_target}")
    assert not broken_all, "Broken relative markdown links across governance graph:\n" + "\n".join(broken_all)

    # 3. Diataxis 4 quadrants documented in both CHARTER.md and docs-and-changelog.md
    for rel in ("docs/engineering/CHARTER.md", ".agents/rules/docs-and-changelog.md"):
        text = (repo_root / rel).read_text(encoding="utf-8")
        missing = missing_regex_patterns(
            text,
            [
                ("Tutorials", r"Tutorial"),
                ("How-to", r"How-to"),
                ("Reference", r"Reference"),
                ("Explanation", r"Explanation"),
            ],
        )
        assert not missing, f"{rel} missing Diataxis quadrants: {missing}"

    # 4. Full Keep a Changelog 2.0.0 structural audit
    cl_text = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    release_headers = [ln.strip() for ln in cl_text.splitlines() if ln.startswith("## [")]
    assert release_headers and release_headers[0] == "## [Unreleased]"

    start = cl_text.find("## [Unreleased]") + len("## [Unreleased]")
    next_rel = re.search(r"^## \[", cl_text[start:], re.MULTILINE)
    unreleased_body = cl_text[start : start + next_rel.start()] if next_rel else cl_text[start:]
    assert re.search(r"^\s*-\s+\S", unreleased_body, re.MULTILINE), "## [Unreleased] must have backfilled bullets"

    parsed_versions: list[tuple[int, int, int]] = []
    for hdr in release_headers[1:]:
        m = re.match(r"^## \[(\d+)\.(\d+)\.(\d+)\] - \d{4}-\d{2}-\d{2}$", hdr)
        assert m is not None, f"Invalid release header format in CHANGELOG.md: {hdr!r}"
        parsed_versions.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    assert parsed_versions == sorted(parsed_versions, reverse=True), f"Versions out of order: {parsed_versions}"
    assert (0, 5, 1) in parsed_versions and (0, 1, 0) in parsed_versions

    subsections, bad_subs = find_invalid_changelog_headings(cl_text)
    assert subsections
    assert not bad_subs, f"Invalid Keep a Changelog subsections: {bad_subs}"
