"""Tier 3 — Cross-Feature Pairwise & Multi-Feature Interaction Tests (21 tests covering F01–F18 >= 2x each)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from tests.e2e_antigravity.helpers import (
    AGENTS_MD_MAX_BYTES,
    AUTHOR_ALIAS,
    AUTHOR_NAME,
    AUTHOR_ORCID,
    BASELINE_DOCS_README_LINKS,
    CFF_VERSION,
    COGNITIVE_BIAS_PATTERNS,
    COMPANION_DOI,
    EXPECTED_ADR_DOCS,
    EXPECTED_ENGINEERING_DOCS,
    EXPECTED_RESEARCH_DOCS,
    FLAGSHIP_DOI,
    ISO_DATE_RE,
    LICENSE_ID,
    NEGATIVE_TRIGGER_RE,
    PACKAGE_NAME,
    PACKAGE_VERSION,
    RULE_DESCRIPTION_MAX_CHARS,
    clone_repo_for_mutation,
    extract_cited_repo_paths,
    extract_ids,
    extract_relative_links,
    get_repo_root,
    glob_matches_path,
    missing_regex_patterns,
    mutate_frontmatter_key,
    parse_frontmatter,
    read_skill_bundle_text,
    run_commit_msg_check,
    run_githook_commit_msg,
    run_pre_tool_via_hooks_json,
    run_validate_customizations,
    validate_globs_field,
    validate_invariant_entries,
    validate_tech_debt_entries,
)


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return get_repo_root()


def test_t3_01_f01_x_f04_agents_md_directory_map_and_reconciled_guides(repo_root: Path) -> None:
    agents_md = repo_root / "AGENTS.md"
    assert agents_md.is_file()
    raw = agents_md.read_bytes()
    assert len(raw) <= AGENTS_MD_MAX_BYTES
    agents_text = raw.decode("utf-8")

    missing = missing_regex_patterns(
        agents_text,
        [
            (".agents/rules", r"\.agents/rules"),
            (".agents/skills", r"\.agents/skills"),
            ("docs/engineering", r"docs/engineering"),
            ("event_jepa_cube", r"event_jepa_cube"),
            ("rust", r"\brust\b"),
            ("lean", r"\blean\b"),
            ("tests", r"\btests\b"),
            ("docs", r"\bdocs\b"),
        ],
    )
    assert not missing, f"AGENTS.md missing map entries: {missing}"

    broken_links = [lk.raw_target for lk in extract_relative_links(agents_md, repo_root=repo_root) if not lk.exists]
    assert not broken_links, f"AGENTS.md contains broken relative links: {broken_links}"

    # Verify F11 identity alignment between AGENTS.md and docs/engineering/CHARTER.md
    charter_path = repo_root / "docs" / "engineering" / "CHARTER.md"
    assert charter_path.is_file(), "Missing docs/engineering/CHARTER.md"
    charter_text = charter_path.read_text(encoding="utf-8")
    assert "docs/engineering/CHARTER.md" in agents_text, "AGENTS.md must reference docs/engineering/CHARTER.md"
    for label, text in (("AGENTS.md", agents_text), ("CHARTER.md", charter_text)):
        id_missing = missing_regex_patterns(
            text,
            [
                ("JCube title", r"\bJCube\b"),
                ("package name", re.escape(PACKAGE_NAME)),
                ("Vision", r"\bVision\b"),
                ("MIT license", re.escape(LICENSE_ID)),
            ],
        )
        assert not id_missing, f"{label} missing F11 identity alignment fields: {id_missing}"

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = pyproject.get("project", {}).get("optional-dependencies", {})
    assert "torch" not in opt_deps, "pyproject.toml must NOT define a torch optional extra"
    for extra_name, dep_list in opt_deps.items():
        for dep in dep_list:
            assert not re.match(r"^torch(\b|\[|[<>=!~])", str(dep), re.IGNORECASE), (
                f"pyproject.toml extra {extra_name!r} depends on torch: {dep!r}"
            )

    for guide in ("CLAUDE.md", "CONTRIBUTING.md"):
        text = (repo_root / guide).read_text(encoding="utf-8")
        assert not re.search(r"pip\s+install[^\n]*\[[^\]]*torch", text, re.IGNORECASE), (
            f"{guide} recommends stale .[torch] install"
        )
        stale_ci = [
            ln
            for ln in text.splitlines()
            if "test-torch" in ln
            and not re.search(r"legacy|replac|renam|retir|former|removed|not\b|no\s+longer|obsolete", ln, re.I)
        ]
        assert not stale_ci, f"{guide} references obsolete test-torch CI job: {stale_ci}"


def test_t3_02_f01_x_f18_gitignore_isolation_hooks_teamwork_guard_and_validator(repo_root: Path) -> None:
    gi_lines = [
        ln.strip()
        for ln in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert any(re.match(r"^/?\.agents/teamwork/?$", ln) for ln in gi_lines)
    assert not any(re.match(r"^/?\.agents/?$", ln) for ln in gi_lines)

    teamwork_dir = repo_root / ".agents" / "teamwork"
    if teamwork_dir.is_dir():
        hits = [p for p in teamwork_dir.rglob("*") if p.is_file() and p.name.upper() in {"AGENTS.MD", "GEMINI.MD"}]
        assert not hits, f"Forbidden rule files under .agents/teamwork/: {hits}"

    for tool_name, args in (
        ("write_file", {"file_path": ".agents/teamwork/AGENTS.md", "path": ".agents/teamwork/AGENTS.md"}),
        ("write_to_file", {"TargetFile": str(repo_root / ".agents" / "teamwork" / "GEMINI.md")}),
    ):
        res = run_pre_tool_via_hooks_json(tool_name, args, repo_root=repo_root)
        assert res.returncode == 0
        assert res.json_error is None
        assert res.unknown_keys == ()
        assert res.parsed_json is not None and res.parsed_json.get("decision") == "deny"
        assert str(res.parsed_json.get("reason", "")).strip()

    val_res = run_validate_customizations(repo_root=repo_root, target_root=repo_root, strict=True, as_json=True)
    assert val_res.returncode == 0, f"Validator failed: {val_res.stdout}\n{val_res.stderr}"


def test_t3_03_f01_x_f02_agents_md_commands_and_testing_rule_align_with_ci(repo_root: Path) -> None:
    agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    testing_text = (repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8")
    ci_text = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    fm = parse_frontmatter(testing_text)
    assert fm.data.get("trigger") == "glob"
    desc = str(fm.data.get("description", ""))
    assert 1 <= len(desc.strip()) <= RULE_DESCRIPTION_MAX_CHARS
    ok, err = validate_globs_field(fm)
    assert ok, err
    globs = str(fm.data["globs"])
    assert glob_matches_path(globs, "tests/test_ontology_model.py")

    for label, text in (("AGENTS.md", agents_text), ("testing-standards.md", testing_text), ("ci.yml", ci_text)):
        assert "JCUBE_REQUIRE_NATIVE=1" in text, f"{label} missing JCUBE_REQUIRE_NATIVE=1"
        assert "pytest" in text, f"{label} missing pytest"

    missing_cmds = missing_regex_patterns(
        agents_text,
        [("ruff", r"\bruff\b"), ("mypy", r"\bmypy\b"), ("cargo", r"\bcargo\b"), ("lake build", r"lake\s+build")],
    )
    assert not missing_cmds, f"AGENTS.md missing verified toolchain commands: {missing_cmds}"


def test_t3_04_f02_x_f12_invariants_registry_links_to_tests_rules_and_real_loci(repo_root: Path) -> None:
    inv_path = repo_root / "docs" / "engineering" / "INVARIANTS.md"
    inv_text = inv_path.read_text(encoding="utf-8")
    assert len(extract_ids(inv_text, "INV")) >= 12
    entries, inv_errors = validate_invariant_entries(inv_text, min_entries=12)
    assert len(entries) >= 12 and not inv_errors, (
        f"INVARIANTS.md per-invariant enforcement locus violations: {inv_errors}"
    )

    for rule_name in ("invariants-and-architecture.md", "testing-standards.md"):
        rtext = (repo_root / ".agents" / "rules" / rule_name).read_text(encoding="utf-8")
        assert re.search(r"INVARIANTS\.md|INV-", rtext), f"{rule_name} does not reference INVARIANTS.md / INV-"

    missing_tiers = missing_regex_patterns(
        inv_text,
        [
            ("Formal Proof / Types", r"Lean|Formal\s+Proof|Type\s+System"),
            ("DbC / Runtime Assert", r"DbC|Design\s+by\s+Contract|Runtime\s+Assert"),
            ("PBT / Unit", r"PBT|Property[- ]Based|Unit"),
            ("Fitness Functions / CI", r"Fitness\s+Function|\bCI\b"),
            ("Review Gate", r"Review(?:.{0,45}Gate|[- ]Only)|Code\s+Review"),
        ],
    )
    assert not missing_tiers, f"INVARIANTS.md missing 5-tier hierarchy elements: {missing_tiers}"

    broken_links = [lk.raw_target for lk in extract_relative_links(inv_path, repo_root=repo_root) if not lk.exists]
    assert not broken_links, f"INVARIANTS.md has broken markdown links: {broken_links}"

    cited_paths = extract_cited_repo_paths(inv_text)
    existing_cited = [p for p in cited_paths if (repo_root / p).exists()]
    assert len(existing_cited) >= 6, (
        f"INVARIANTS.md should cite >=6 real existing repo paths, found {len(existing_cited)}: {existing_cited}"
    )


def test_t3_05_f02_x_f16_testing_skip_policy_and_real_test_lint_tech_debt(repo_root: Path) -> None:
    testing_text = (repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8")
    debt_rule_text = (repo_root / ".agents" / "rules" / "self-critic-and-tech-debt.md").read_text(encoding="utf-8")
    td_text = (repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text(encoding="utf-8")

    assert re.search(r"TD-NNN|TD-\d+", testing_text), "testing-standards.md must tie skips to TD-NNN"
    assert re.search(r"TODO\(TD-|TD-NNN", debt_rule_text) and "TECH_DEBT.md" in debt_rule_text
    assert len(extract_ids(td_text, "TD")) >= 8

    baseline_debt_patterns = [
        r"py39|target-version",
        r"extend-exclude|12.*file|excluded",
        r"mypy.*override|lightgbm|sklearn",
        r"Lean.*CI|lake\s+build",
        r"conftest\.py|pytest\s+marker",
        r"Cargo\.toml.*0\.3\.0|0\.3\.0",
    ]
    matched = sum(1 for pat in baseline_debt_patterns if re.search(pat, td_text, re.IGNORECASE))
    assert matched >= 2, f"TECH_DEBT.md must track >=2 real test/lint/CI baseline debts, matched {matched}"


def test_t3_06_f03_x_f14_conventional_commits_hook_bridges_semver_and_changelog(repo_root: Path) -> None:
    assert run_githook_commit_msg("feat(rust): add native graph trainer\n", repo_root=repo_root).returncode == 0
    assert run_githook_commit_msg("wip update\n", repo_root=repo_root).returncode != 0

    assert run_commit_msg_check("feat(api)!: drop legacy hook\n", repo_root=repo_root, use_stdin=True).returncode == 0
    assert run_commit_msg_check("fix(ci): pin rust toolchain\n", repo_root=repo_root, use_stdin=True).returncode == 0
    assert run_commit_msg_check("Fix: capitalized type\n", repo_root=repo_root, use_stdin=True).returncode != 0

    combined_rules = (
        (repo_root / ".agents" / "rules" / "git-and-evolution.md").read_text(encoding="utf-8")
        + "\n"
        + (repo_root / ".agents" / "rules" / "docs-and-changelog.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined_rules,
        [
            ("Conventional Commits", r"Conventional\s+Commits"),
            ("SemVer", r"SemVer|Semantic\s+Versioning"),
            ("Keep a Changelog / [Unreleased]", r"Keep\s+a\s+Changelog.*\[Unreleased\]|\[Unreleased\]"),
        ],
    )
    assert not missing, f"Git + Docs rules missing commit/changelog bridge: {missing}"

    cl_text = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]" in cl_text
    assert "## [0.5.1] - 2026-12-11" in cl_text
    assert "## [0.1.0]" in cl_text
    assert cl_text.find("## [Unreleased]") < cl_text.find("## [0.5.1]")


def test_t3_07_f03_x_f18_hooks_json_git_guardrail_blocks_destructive_allows_safe(repo_root: Path) -> None:
    for dangerous in (
        "git push --force origin main",
        "git push -f origin master",
        "git reset --hard",
        "rm -rf .git",
    ):
        res = run_pre_tool_via_hooks_json("run_command", {"CommandLine": dangerous}, repo_root=repo_root)
        assert res.returncode == 0, f"Hook failed to exit 0 for {dangerous!r}: {res.stderr}"
        assert res.json_error is None
        assert res.unknown_keys == ()
        assert res.parsed_json is not None and res.parsed_json.get("decision") == "deny"
        assert str(res.parsed_json.get("reason", "")).strip()

    for safe in (
        "git status",
        "git diff --stat",
        "git push --force-with-lease origin feat/e2e",
        "pytest tests/ -q",
    ):
        res = run_pre_tool_via_hooks_json("run_command", {"CommandLine": safe}, repo_root=repo_root)
        assert res.returncode == 0
        assert res.json_error is None
        assert res.unknown_keys == ()
        assert res.parsed_json == {} or (
            res.parsed_json is not None and res.parsed_json.get("decision") in {"allow", "auto_approve"}
        ), f"Safe command {safe!r} unexpectedly denied: {res.parsed_json}"


def test_t3_08_f03_x_f15_pr_template_enforces_self_critic_invariants_and_debt(repo_root: Path) -> None:
    pr_text = (repo_root / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        pr_text,
        [
            ("Summary / Why", r"Summary|Why"),
            ("Verification Evidence", r"Verification|Evidence"),
            ("Invariants", r"INV-|Invariant"),
            ("Technical Debt", r"TD-|Tech.*Debt"),
            ("Changelog", r"CHANGELOG|\[Unreleased\]"),
            ("Self-Critic / Pre-Mortem / Rollback", r"Self-Critic|Pre-Mortem|Rollback|Risk"),
        ],
    )
    assert not missing, f"PULL_REQUEST_TEMPLATE.md missing checklist elements: {missing}"

    skill_bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "test-and-git-hygiene")
    git_rule = (repo_root / ".agents" / "rules" / "git-and-evolution.md").read_text(encoding="utf-8")
    assert re.search(r"PULL_REQUEST_TEMPLATE|PR\s+checklist", skill_bundle + "\n" + git_rule, re.IGNORECASE)
    assert re.search(r"commit_msg_check\.py|\.githooks/commit-msg|commit-msg", skill_bundle)


def test_t3_09_f04_x_f05_docs_hub_links_all_new_governance_and_preserves_baseline(repo_root: Path) -> None:
    docs_readme = repo_root / "docs" / "README.md"
    links = extract_relative_links(docs_readme, repo_root=repo_root)
    broken = [f"L{lk.line_number}: {lk.raw_target}" for lk in links if not lk.exists]
    assert not broken, f"docs/README.md has broken relative links: {broken}"

    resolved_targets = {lk.resolved_path for lk in links}
    for base_doc in BASELINE_DOCS_README_LINKS:
        assert (repo_root / "docs" / base_doc).resolve() in resolved_targets, (
            f"docs/README.md dropped baseline doc link {base_doc}"
        )

    expected_new = (
        [f"docs/engineering/{d}" for d in EXPECTED_ENGINEERING_DOCS]
        + [f"docs/adr/{d}" for d in EXPECTED_ADR_DOCS]
        + [f"docs/research/{d}" for d in EXPECTED_RESEARCH_DOCS]
    )
    for rel in expected_new:
        assert (repo_root / rel).resolve() in resolved_targets, f"docs/README.md missing new governance link {rel}"


def test_t3_10_f04_x_f12_language_glob_rules_match_polyglot_tree_and_invariants(repo_root: Path) -> None:
    py_text = (repo_root / ".agents" / "rules" / "python-standards.md").read_text(encoding="utf-8")
    rs_text = (repo_root / ".agents" / "rules" / "rust-and-lean-standards.md").read_text(encoding="utf-8")
    doc_text = (repo_root / ".agents" / "rules" / "docs-and-changelog.md").read_text(encoding="utf-8")

    py_fm = parse_frontmatter(py_text)
    rs_fm = parse_frontmatter(rs_text)
    doc_fm = parse_frontmatter(doc_text)

    assert py_fm.data.get("trigger") == "glob" and glob_matches_path(
        str(py_fm.data["globs"]), "event_jepa_cube/ontology.py"
    )
    assert not missing_regex_patterns(
        py_text,
        [
            ("zero-torch / PEP 562", r"PEP\s*562|__getattr__|zero[- ]`?torch`?"),
            ("__all__", r"__all__"),
            ("no dumping grounds", r"utils|misc"),
        ],
    )

    assert rs_fm.data.get("trigger") == "glob"
    assert glob_matches_path(str(rs_fm.data["globs"]), "rust/src/lib.rs")
    assert glob_matches_path(str(rs_fm.data["globs"]), "lean/TailFlow/Theorems.lean")
    assert not missing_regex_patterns(
        rs_text,
        [("C ABI / no PyO3", r"C\s+ABI|PyO3"), ("Lean 0 sorry / lake build", r"0\s+sorry|lake\s+build")],
    )

    assert doc_fm.data.get("trigger") == "glob"
    assert glob_matches_path(str(doc_fm.data["globs"]), "docs/engineering/CHARTER.md")
    assert glob_matches_path(str(doc_fm.data["globs"]), "CHANGELOG.md")
    assert not missing_regex_patterns(
        doc_text,
        [("Diataxis", r"Di[áa]taxis"), ("Keep a Changelog", r"Keep\s+a\s+Changelog")],
    )


def test_t3_11_f05_x_f06_session_ops_skill_roadmap_milestones_and_release_history(repo_root: Path) -> None:
    skill_md = repo_root / ".agents" / "skills" / "session-and-milestone-ops" / "SKILL.md"
    skill_bundle = read_skill_bundle_text(skill_md.parent)
    for target in ("ROADMAP_AND_MILESTONES.md", "SESSION_LOG.md", "LESSONS_LEARNED.md"):
        assert target in skill_bundle, f"session-and-milestone-ops must reference {target}"
    assert all(lk.exists for lk in extract_relative_links(skill_md, repo_root=repo_root))

    roadmap_text = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    missing_rm = missing_regex_patterns(
        roadmap_text,
        [
            ("v0.5.1", r"v0\.5\.1"),
            ("earlier historical release", r"v0\.[1-5]\.0"),
            ("upcoming v0.6+", r"v0\.6(\.0)?|v1\.0"),
            ("Non-Goals", r"Non-Goals?"),
            ("DoD / Exit Criteria", r"Definition\s+of\s+Done|Exit\s+Criteria|\bDoD\b"),
        ],
    )
    assert not missing_rm, f"ROADMAP_AND_MILESTONES.md missing release history/DoD: {missing_rm}"

    session_text = (repo_root / "docs" / "engineering" / "SESSION_LOG.md").read_text(encoding="utf-8")
    assert re.search(r"\b202\d-\d{2}-\d{2}\b", session_text)
    assert not missing_regex_patterns(
        session_text,
        [
            ("Goal", r"\bGoal\b"),
            ("Deliverables", r"\bDeliverables?\b"),
            ("Decisions", r"\bDecisions?\b"),
            ("Verification", r"\bVerification\b"),
            ("Next/Blockers", r"\bNext\b|\bBlocker"),
        ],
    )


def test_t3_12_f05_x_f15_lessons_postmortem_and_self_critic_graduation_loop(repo_root: Path) -> None:
    lessons_text = (repo_root / "docs" / "engineering" / "LESSONS_LEARNED.md").read_text(encoding="utf-8")
    assert not missing_regex_patterns(
        lessons_text,
        [
            ("blameless / SRE", r"blameless|SRE|systemic"),
            ("graduation into rules/hooks/tests", r"graduat|rule|hook|test"),
        ],
    )
    ops_bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "session-and-milestone-ops")
    assert not missing_regex_patterns(
        ops_bundle,
        [("blameless postmortem", r"blameless.*postmortem|postmortem"), ("LESSONS_LEARNED.md", r"LESSONS_LEARNED\.md")],
    )
    sc_bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "self-critic-and-debt")
    assert not missing_regex_patterns(
        sc_bundle,
        [
            ("Klein Pre-Mortem", r"Klein.*Pre-Mortem|Pre-Mortem"),
            ("retrospective / debt", r"retrospective|learning|debt|TD-"),
        ],
    )


def test_t3_13_f06_x_f16_milestone_readiness_gate_checks_tech_debt_triggers(repo_root: Path) -> None:
    roadmap_text = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    assert not missing_regex_patterns(
        roadmap_text,
        [
            ("Readiness Gate", r"Readiness\s+Gate|Release\s+Readiness"),
            ("TECH_DEBT / TD-", r"TECH_DEBT|TD-"),
            ("INVARIANTS", r"INVARIANTS"),
            ("CHANGELOG", r"CHANGELOG"),
        ],
    )
    td_text = (repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text(encoding="utf-8")
    td_ids = extract_ids(td_text, "TD")
    assert len(td_ids) >= 8
    assert re.search(r"Repayment\s+Trigger|\bTrigger\b", td_text, re.IGNORECASE)
    assert re.search(r"Target\s+Milestone|v0\.\d+|milestone", td_text, re.IGNORECASE)


def test_t3_14_f07_x_f08_sota_literature_and_hypothesis_lab_bridge_real_bibs(repo_root: Path) -> None:
    sota_path = repo_root / "docs" / "research" / "SOTA_LITERATURE.md"
    sota_text = sota_path.read_text(encoding="utf-8")
    assert "SOTA_2026.md" in sota_text
    assert re.search(
        r"(?:references|tailflow_references|streaming_evt_references|\*)\.bib|paper/[^\s`]*\.bib", sota_text
    )
    broken = [lk.raw_target for lk in extract_relative_links(sota_path, repo_root=repo_root) if not lk.exists]
    assert not broken, f"SOTA_LITERATURE.md has broken links: {broken}"

    assert not missing_regex_patterns(
        sota_text,
        [
            ("Keshav 3-Pass", r"Keshav"),
            ("Five Cs", r"(?:Five|5)\s+Cs"),
            ("verbatim", r"verbatim"),
            ("HYPOTHESES link", r"HYPOTHESES_AND_DISCOVERIES|HYP-"),
        ],
    )

    hyp_text = (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text(encoding="utf-8")
    assert len(extract_ids(hyp_text, "HYP")) >= 1
    assert not missing_regex_patterns(
        hyp_text,
        [("Spike", r"Spike"), ("Negative Results", r"Negative\s+Results"), ("falsifiable", r"We\s+believe|falsif")],
    )

    for skill_name in ("sota-paper-research", "hypothesis-and-discovery"):
        fm = parse_frontmatter((repo_root / ".agents" / "skills" / skill_name / "SKILL.md").read_text(encoding="utf-8"))
        assert NEGATIVE_TRIGGER_RE.search(str(fm.data.get("description", ""))), (
            f"{skill_name} description missing negative trigger disambiguation"
        )


def test_t3_15_f08_x_f17_research_synthesizer_subagent_and_citation_integrity(repo_root: Path) -> None:
    rs_fm = parse_frontmatter(
        (repo_root / ".agents" / "agents" / "research-synthesizer.md").read_text(encoding="utf-8")
    )
    assert rs_fm.has_frontmatter and rs_fm.errors == ()
    assert rs_fm.data.get("name") == "research-synthesizer"
    assert isinstance(rs_fm.data.get("description"), str) and rs_fm.data["description"].strip()
    assert rs_fm.data.get("subagent") is True
    assert rs_fm.data.get("mainAgent") is False
    assert rs_fm.data.get("model") == "inherit"
    assert rs_fm.data.get("commandExecutionPolicy") == "off"
    assert "tools" not in rs_fm.data
    assert re.search(r"Keshav|SOTA_LITERATURE", rs_fm.body, re.IGNORECASE)
    assert re.search(r"hallucinat|unverified|verbatim", rs_fm.body, re.IGNORECASE)

    # Verify F07 linkage from research-synthesizer / SOTA_LITERATURE.md to HYPOTHESES_AND_DISCOVERIES.md
    hyp_path = repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md"
    assert hyp_path.is_file(), "Missing docs/research/HYPOTHESES_AND_DISCOVERIES.md"
    assert len(extract_ids(hyp_path.read_text(encoding="utf-8"), "HYP")) >= 1
    sota_path = repo_root / "docs" / "research" / "SOTA_LITERATURE.md"
    sota_text = sota_path.read_text(encoding="utf-8")
    assert re.search(r"HYPOTHESES_AND_DISCOVERIES", rs_fm.body + "\n" + sota_text), (
        "research-synthesizer.md or SOTA_LITERATURE.md must link to HYPOTHESES_AND_DISCOVERIES.md"
    )
    sota_links = extract_relative_links(sota_path, repo_root=repo_root)
    assert all(lk.exists for lk in sota_links), "SOTA_LITERATURE.md has broken relative links"

    cff_text = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    for token in (CFF_VERSION, PACKAGE_VERSION, AUTHOR_ORCID, FLAGSHIP_DOI, COMPANION_DOI):
        assert token in cff_text, f"CITATION.cff missing {token!r}"
    assert "CITATION.cff" in (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")


def test_t3_16_f09_x_f10_problem_structuring_and_solving_pipeline_and_disjoint_triggers(repo_root: Path) -> None:
    rule_text = (repo_root / ".agents" / "rules" / "problem-solving-and-research.md").read_text(encoding="utf-8")
    rule_fm = parse_frontmatter(rule_text)
    assert rule_fm.data.get("trigger") == "model_decision"
    assert not missing_regex_patterns(
        rule_text,
        [
            ("structuring methods", r"Cynefin|SCQA|MECE"),
            ("solving methods", r"P[óo]lya|Scientific\s+Debugging"),
            ("structuring skill", r"swe-problem-structuring"),
            ("solving skill", r"swe-problem-solving"),
        ],
    )

    s_bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-structuring")
    assert not missing_regex_patterns(
        s_bundle,
        [
            ("Cynefin", r"Cynefin"),
            ("SCQA", r"\bSCQA\b"),
            ("MECE", r"\bMECE\b"),
            ("First Principles", r"First\s+Principles"),
            ("RFC 2119", r"RFC\s*2119"),
            ("5 Whys / Fishbone / Fault Tree", r"(5|Five)\s+Whys"),
        ],
    )
    p_bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-solving")
    assert not missing_regex_patterns(
        p_bundle,
        [
            ("Polya", r"P[óo]lya"),
            ("Scientific Debugging", r"Scientific\s+Debugging"),
            ("git bisect", r"git\s+bisect"),
            ("Delta Debugging", r"Delta\s+Debugging"),
            ("Inversion", r"\bInversion\b"),
            ("Steelmanning", r"Steelman"),
            ("Walking Skeleton / Tracer Bullets", r"Walking\s+Skeleton|Tracer\s+Bullet"),
        ],
    )

    for skill_name in ("swe-problem-structuring", "swe-problem-solving"):
        fm = parse_frontmatter((repo_root / ".agents" / "skills" / skill_name / "SKILL.md").read_text(encoding="utf-8"))
        assert NEGATIVE_TRIGGER_RE.search(str(fm.data.get("description", "")))


def test_t3_17_f11_x_f17_charter_identity_and_solo_ai_attribution_sync(repo_root: Path) -> None:
    charter_text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    cff_text = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    license_text = (repo_root / "LICENSE").read_text(encoding="utf-8")

    assert not missing_regex_patterns(
        charter_text,
        [
            ("JCube & package", r"JCube.*event-jepa-cube|event-jepa-cube"),
            ("Vision", r"\bVision\b"),
            ("Description", r"\bDescription\b"),
            ("Non-Goals", r"Non-Goals?"),
            ("Solo author", re.escape(AUTHOR_NAME)),
            ("Handle", re.escape(AUTHOR_ALIAS)),
            ("ORCID", re.escape(AUTHOR_ORCID)),
            ("MIT", re.escape(LICENSE_ID)),
            ("Python 3.11", r"3\.11"),
            ("package version", re.escape(PACKAGE_VERSION)),
            ("Solo+AI Co-Authored-By", r"Co-Authored-By"),
            ("Small Team CODEOWNERS", r"\bCODEOWNERS\b"),
            ("Small Team DRI", r"\bDRI\b"),
            ("Multi-Team CRediT", r"\bCRediT\b"),
            ("Multi-Team RACI", r"\bRACI\b"),
        ],
    )
    assert AUTHOR_NAME in agents_text and AUTHOR_ORCID in agents_text and LICENSE_ID in agents_text
    assert AUTHOR_ORCID in cff_text and LICENSE_ID in license_text
    assert not (repo_root / ".github" / "CODEOWNERS").exists()


def test_t3_18_f12_x_f13_invariant_changes_require_immutable_madr_adr(repo_root: Path) -> None:
    inv_combined = (
        (repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text(encoding="utf-8")
        + "\n"
        + (repo_root / ".agents" / "rules" / "invariants-and-architecture.md").read_text(encoding="utf-8")
    )
    assert re.search(r"docs/adr|\bADR\b", inv_combined)

    adr_fm = parse_frontmatter(
        (repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md").read_text(encoding="utf-8")
    )
    assert adr_fm.has_frontmatter and adr_fm.errors == ()
    assert str(adr_fm.data.get("status", "")).lower() == "accepted"
    assert ISO_DATE_RE.match(str(adr_fm.data.get("date", "")))
    deciders = adr_fm.data.get("deciders")
    assert (isinstance(deciders, str) and bool(deciders.strip())) or (
        isinstance(deciders, list) and any(str(item).strip() for item in deciders)
    ), "ADR 0000 missing non-empty MADR key 'deciders'"
    for req in ("consulted", "informed"):
        assert (
            req in adr_fm.data
            and adr_fm.data[req] is not None
            and (isinstance(adr_fm.data[req], list) or bool(str(adr_fm.data[req]).strip()))
        )

    adr_readme = repo_root / "docs" / "adr" / "README.md"
    adr_links = {lk.resolved_path for lk in extract_relative_links(adr_readme, repo_root=repo_root) if lk.exists}
    assert (repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md").resolve() in adr_links
    assert (repo_root / "docs" / "adr" / "DECISION_LOG.md").resolve() in adr_links
    assert re.search(r"immutable|supersed", adr_readme.read_text(encoding="utf-8"), re.IGNORECASE)

    assert re.search(r"Y-Statement", (repo_root / "docs" / "adr" / "DECISION_LOG.md").read_text(encoding="utf-8"), re.I)
    adr_skill = read_skill_bundle_text(repo_root / ".agents" / "skills" / "adr-and-evolution")
    assert not missing_regex_patterns(
        adr_skill,
        [
            ("MADR immutability", r"immutable|supersed"),
            ("Y-Statement", r"Y-Statement"),
            ("Expand-and-Contract", r"Expand[- ]and[- ]Contract|Parallel\s+Change"),
            ("Hyrum's Law", r"Hyrum'?s\s+Law"),
        ],
    )


def test_t3_19_f15_x_f16_self_critic_agent_skill_rule_and_tech_debt_coherence(repo_root: Path) -> None:
    sc_fm = parse_frontmatter((repo_root / ".agents" / "agents" / "self-critic.md").read_text(encoding="utf-8"))
    assert sc_fm.data.get("name") == "self-critic"
    assert sc_fm.data.get("subagent") is True and sc_fm.data.get("mainAgent") is False
    assert sc_fm.data.get("model") == "inherit" and sc_fm.data.get("commandExecutionPolicy") == "off"
    assert "tools" not in sc_fm.data

    combined = (
        (repo_root / ".agents" / "rules" / "self-critic-and-tech-debt.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "self-critic-and-debt")
        + "\n"
        + sc_fm.body
    )
    assert not missing_regex_patterns(
        combined,
        [
            ("evidence before completion", r"evidence"),
            ("Gary Klein Pre-Mortem", r"Klein|Pre-Mortem"),
            ("5-point rubric", r"Steelman|Failure\s+Mode|Invariant"),
            ("cognitive bias audit", r"Cognitive\s+Bias"),
            ("Fowler Quadrant", r"Fowler|Quadrant"),
            ("TODO(TD-NNN)", r"TODO\(TD-|TD-NNN"),
        ],
    )
    matched_biases = [lbl for lbl, pat in COGNITIVE_BIAS_PATTERNS if re.search(pat, combined, re.IGNORECASE)]
    assert len(matched_biases) >= 2, (
        f"Self-critic Cognitive Bias audit must cover >=2 recognized biases, matched: {matched_biases}"
    )

    td_text = (repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text(encoding="utf-8")
    assert len(extract_ids(td_text, "TD")) >= 8
    entries, td_errors = validate_tech_debt_entries(td_text, min_entries=8)
    assert len(entries) >= 8 and not td_errors, f"TECH_DEBT.md per-entry 8-field violations: {td_errors}"


def test_t3_20_f13_x_f14_x_f18_validator_catches_adr_changelog_and_id_regressions(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    base = clone_repo_for_mutation(repo_root, tmp_path / "base")
    base_res = run_validate_customizations(repo_root=repo_root, target_root=base, strict=True, as_json=True)
    assert base_res.returncode == 0 and base_res.json_error is None

    # Mutation A: ADR invalid status
    mut_a = clone_repo_for_mutation(repo_root, tmp_path / "mut_a")
    adr = mut_a / "docs" / "adr" / "0000-use-madr-and-engineering-os.md"
    adr.write_text(
        mutate_frontmatter_key(adr.read_text(encoding="utf-8"), "status", "status: invalid-status-xyz"),
        encoding="utf-8",
    )
    res_a = run_validate_customizations(repo_root=repo_root, target_root=mut_a, strict=True, as_json=True)
    assert res_a.returncode != 0 and res_a.json_error is None and res_a.parsed_json is not None

    # Mutation B: Strip ## [Unreleased] from CHANGELOG.md
    mut_b = clone_repo_for_mutation(repo_root, tmp_path / "mut_b")
    cl = mut_b / "CHANGELOG.md"
    cl.write_text(
        "\n".join(ln for ln in cl.read_text(encoding="utf-8").splitlines() if not ln.startswith("## [Unreleased]"))
        + "\n",
        encoding="utf-8",
    )
    res_b = run_validate_customizations(repo_root=repo_root, target_root=mut_b, strict=True, as_json=True)
    assert res_b.returncode != 0 and res_b.json_error is None and res_b.parsed_json is not None

    # Mutation C: Overwrite INVARIANTS.md without INV-NNN IDs
    mut_c = clone_repo_for_mutation(repo_root, tmp_path / "mut_c")
    (mut_c / "docs" / "engineering" / "INVARIANTS.md").write_text(
        "# Invariants\n\nProse without IDs.\n", encoding="utf-8"
    )
    res_c = run_validate_customizations(repo_root=repo_root, target_root=mut_c, strict=True, as_json=True)
    assert res_c.returncode != 0 and res_c.json_error is None and res_c.parsed_json is not None


def test_t3_21_f09_x_f10_x_f13_rfc_to_adr_and_debugging_to_regression_test_bridges(repo_root: Path) -> None:
    struct_bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-structuring")
    solve_bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-solving")
    test_rule = (repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8")

    assert re.search(r"docs/adr|adr-and-evolution|\bADR\b", struct_bundle), (
        "swe-problem-structuring must bridge RFCs/Design Docs to durable ADRs"
    )
    assert re.search(r"regression\s+test", solve_bundle, re.IGNORECASE), (
        "swe-problem-solving must require converting debugging MRE/bisect fixes into regression tests"
    )
    assert re.search(r"regression", test_rule, re.IGNORECASE)
