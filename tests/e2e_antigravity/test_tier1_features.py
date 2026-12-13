"""Tier 1 — Isolated Happy-Path Feature Contract Tests (F01–F18, >=5 tests per feature)."""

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
    AUTHOR_ALIAS,
    AUTHOR_NAME,
    AUTHOR_ORCID,
    CFF_VERSION,
    COGNITIVE_BIAS_PATTERNS,
    EXPECTED_RULES,
    EXPECTED_SCRIPTS,
    ISO_DATE_RE,
    KAC_SECTIONS,
    KEBAB_CASE_RE,
    LICENSE_ID,
    NEGATIVE_TRIGGER_RE,
    PACKAGE_NAME,
    PACKAGE_VERSION,
    REPO_URL,
    RULE_DESCRIPTION_MAX_CHARS,
    RULE_FILE_MAX_BYTES,
    SKILL_DESCRIPTION_MAX_CHARS,
    SKILL_MAX_BYTES,
    SKILL_MAX_LINES,
    VALID_RULE_TRIGGERS,
    extract_ids,
    extract_imports_from_python,
    extract_markdown_headings,
    extract_relative_links,
    get_repo_root,
    glob_matches_path,
    make_file_tool_payload,
    make_run_command_payload,
    measure_customization_budgets,
    missing_regex_patterns,
    parse_frontmatter,
    read_skill_bundle_text,
    run_command_checked,
    run_commit_msg_check,
    run_githook_commit_msg,
    run_pre_tool_guard,
    run_validate_customizations,
    validate_globs_field,
    validate_hooks_json_schema,
    validate_invariant_entries,
    validate_tech_debt_entries,
)


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return get_repo_root()


def _assert_skill_contract(repo_root: Path, skill_name: str) -> None:
    skill_dir = repo_root / ".agents" / "skills" / skill_name
    skill_md = skill_dir / "SKILL.md"
    assert skill_md.is_file(), f"Missing skill file: {skill_md}"
    raw_bytes = skill_md.read_bytes()
    text = raw_bytes.decode("utf-8")
    lines = text.splitlines()

    assert len(lines) < SKILL_MAX_LINES, f"{skill_name} SKILL.md has {len(lines)} lines (>= {SKILL_MAX_LINES})"
    assert len(raw_bytes) < SKILL_MAX_BYTES, f"{skill_name} SKILL.md is {len(raw_bytes)} B (>= {SKILL_MAX_BYTES})"

    fm = parse_frontmatter(text)
    assert fm.has_frontmatter, f"{skill_name} SKILL.md missing YAML frontmatter"
    assert fm.errors == (), f"{skill_name} frontmatter parse errors: {fm.errors}"
    assert fm.data.get("name") == skill_name, f"Skill name mismatch: {fm.data.get('name')!r} != {skill_name!r}"
    assert KEBAB_CASE_RE.match(skill_name), f"Skill name not kebab-case: {skill_name!r}"

    desc = fm.data.get("description")
    assert isinstance(desc, str) and 1 <= len(desc.strip()) <= SKILL_DESCRIPTION_MAX_CHARS, (
        f"{skill_name} description missing or exceeds {SKILL_DESCRIPTION_MAX_CHARS} chars"
    )
    assert NEGATIVE_TRIGGER_RE.search(desc), f"{skill_name} description lacks explicit negative trigger: {desc!r}"

    refs_dir = skill_dir / "references"
    assert refs_dir.is_dir(), f"{skill_name} missing references/ directory"
    ref_files = list(refs_dir.rglob("*.md"))
    assert len(ref_files) >= 1, f"{skill_name}/references/ must contain at least one Markdown file"

    links = extract_relative_links(skill_md, repo_root=repo_root)
    broken = [f"L{lk.line_number}: {lk.raw_target}" for lk in links if not lk.exists]
    assert not broken, f"{skill_name} SKILL.md has broken relative links: {broken}"


# ===========================================================================
# F01 — Antigravity Core Discovery & .gitignore Isolation (6 test functions)
# ===========================================================================


def test_f01_01_agents_md_exists_plain_markdown_and_size_cap(repo_root: Path) -> None:
    agents_md = repo_root / "AGENTS.md"
    assert agents_md.is_file(), "Missing root AGENTS.md"
    raw_bytes = agents_md.read_bytes()
    assert 1 <= len(raw_bytes) <= AGENTS_MD_MAX_BYTES, (
        f"AGENTS.md size {len(raw_bytes)} B outside 1..{AGENTS_MD_MAX_BYTES} B"
    )
    text = raw_bytes.decode("utf-8")
    fm = parse_frontmatter(text)
    assert fm.has_frontmatter is False, "Root AGENTS.md must be plain Markdown without YAML frontmatter"


def test_f01_02_agents_md_has_verified_commands_invariants_and_pointers(repo_root: Path) -> None:
    text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("ruff command", r"\bruff\b"),
            ("mypy command", r"\bmypy\b"),
            ("cargo command", r"\bcargo\b"),
            ("pytest command", r"\bpytest\b"),
            ("lake build command", r"\blake\s+build\b"),
            ("invariants summary", r"\binvariant"),
            (".agents/rules pointer", r"\.agents/rules"),
            (".agents/skills pointer", r"\.agents/skills"),
            ("docs/engineering pointer", r"docs/engineering"),
        ],
    )
    assert not missing, f"AGENTS.md missing required sections/pointers: {missing}"


def test_f01_03_gitignore_isolates_teamwork_and_tracks_agents(repo_root: Path) -> None:
    gitignore = repo_root / ".gitignore"
    assert gitignore.is_file(), "Missing .gitignore"
    active_lines = [
        line.strip()
        for line in gitignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert any(re.match(r"^/?\.agents/teamwork/?$", ln) for ln in active_lines), (
        ".gitignore must ignore .agents/teamwork/"
    )
    assert not any(re.match(r"^/?\.agents/?$", ln) for ln in active_lines), (
        ".gitignore must NOT blanket-ignore .agents/"
    )
    if (repo_root / ".git").exists():
        ignored = run_command_checked(["git", "check-ignore", "-q", ".agents/teamwork/probe.md"], repo_root)
        assert ignored.returncode == 0, ".agents/teamwork/probe.md must be ignored by git"
        for tracked in (".agents/hooks.json", ".agents/rules/testing-standards.md"):
            res = run_command_checked(["git", "check-ignore", "-q", tracked], repo_root)
            assert res.returncode != 0, f"{tracked} must NOT be ignored by git"


def test_f01_04_no_agents_or_gemini_md_inside_teamwork(repo_root: Path) -> None:
    teamwork_dir = repo_root / ".agents" / "teamwork"
    if not teamwork_dir.is_dir():
        return
    forbidden = [
        str(p.relative_to(repo_root))
        for p in teamwork_dir.rglob("*")
        if p.is_file() and p.name.upper() in {"AGENTS.MD", "GEMINI.MD"}
    ]
    assert not forbidden, f"Forbidden rule files inside .agents/teamwork/: {forbidden}"


@pytest.mark.parametrize(("rule_filename", "expected_trigger"), sorted(EXPECTED_RULES.items()))
def test_f01_05_rules_flat_directory_exact_8_files_and_valid_frontmatter(
    repo_root: Path,
    rule_filename: str,
    expected_trigger: str,
) -> None:
    rules_dir = repo_root / ".agents" / "rules"
    assert rules_dir.is_dir(), "Missing .agents/rules/"
    subdirs = [p.name for p in rules_dir.iterdir() if p.is_dir()]
    assert not subdirs, f".agents/rules/ must be strictly flat (1-level), found subdirs: {subdirs}"

    rule_path = rules_dir / rule_filename
    assert rule_path.is_file(), f"Missing expected rule file: {rule_filename}"
    raw_bytes = rule_path.read_bytes()
    assert len(raw_bytes) < RULE_FILE_MAX_BYTES, (
        f"Rule {rule_filename} is {len(raw_bytes)} B (>= {RULE_FILE_MAX_BYTES} B)"
    )

    fm = parse_frontmatter(raw_bytes.decode("utf-8"))
    assert fm.has_frontmatter, f"Rule {rule_filename} missing YAML frontmatter"
    assert fm.errors == (), f"Rule {rule_filename} frontmatter errors: {fm.errors}"
    trigger = fm.data.get("trigger")
    assert trigger in VALID_RULE_TRIGGERS, f"Rule {rule_filename} has invalid trigger {trigger!r}"
    assert trigger == expected_trigger, f"Rule {rule_filename} expected trigger {expected_trigger!r}, got {trigger!r}"

    desc = fm.data.get("description")
    assert isinstance(desc, str) and 1 <= len(desc.strip()) <= RULE_DESCRIPTION_MAX_CHARS, (
        f"Rule {rule_filename} description must be 1..{RULE_DESCRIPTION_MAX_CHARS} chars"
    )
    if expected_trigger == "glob":
        ok, err = validate_globs_field(fm)
        assert ok, f"Rule {rule_filename} invalid globs: {err}"


def test_f01_06_always_on_and_customization_token_budgets_within_limits(repo_root: Path) -> None:
    budgets = measure_customization_budgets(repo_root)
    assert budgets["total_always_on_bytes"] < ALWAYS_ON_AGGREGATE_MAX_BYTES, (
        f"Always-on byte footprint {budgets['total_always_on_bytes']} >= {ALWAYS_ON_AGGREGATE_MAX_BYTES}"
    )
    assert budgets["total_always_on_tokens"] < 5_000, (
        f"Always-on token estimate {budgets['total_always_on_tokens']} >= 5000 (25% of 20k budget)"
    )
    assert budgets["total_customization_metadata_tokens"] < 4_000, (
        f"Customization metadata token estimate {budgets['total_customization_metadata_tokens']} >= 4000"
    )


# ===========================================================================
# F02 — Testing Best Practices (6 test functions)
# ===========================================================================


def test_f02_01_testing_rule_frontmatter_and_glob_coverage(repo_root: Path) -> None:
    rule_path = repo_root / ".agents" / "rules" / "testing-standards.md"
    fm = parse_frontmatter(rule_path.read_text(encoding="utf-8"))
    assert fm.data.get("trigger") == "glob"
    ok, err = validate_globs_field(fm)
    assert ok, err
    globs = str(fm.data["globs"])
    assert glob_matches_path(globs, "tests/test_ontology_model.py"), f"testing-standards globs miss tests/: {globs!r}"


def test_f02_02_testing_rule_encodes_pyramid_first_aaa_and_regression(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Test Pyramid / Testing Trophy", r"pyramid|trophy"),
            ("F.I.R.S.T. principles", r"F\.I\.R\.S\.T|\bFIRST\b"),
            ("AAA / Given-When-Then", r"\bAAA\b|Arrange.*Act.*Assert|Given.*When.*Then"),
            ("Bug-fix regression test rule", r"\bregression\b"),
        ],
    )
    assert not missing, f"testing-standards.md missing testing foundations: {missing}"


def test_f02_03_testing_rule_encodes_pbt_mutation_and_skip_policy(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Property-based testing", r"hypothesis|proptest|property[- ]based"),
            ("Mutation testing", r"mutation|mutmut|cargo-mutants"),
            ("Skip/weaken policy citing TD-NNN", r"TD-\d+|TD-NNN"),
        ],
    )
    assert not missing, f"testing-standards.md missing PBT/mutation/skip policy: {missing}"


def test_f02_04_testing_rule_encodes_jcube_native_torchless_rust_lean(repo_root: Path) -> None:
    testing_text = (repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8")
    rust_lean_text = (repo_root / ".agents" / "rules" / "rust-and-lean-standards.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        testing_text,
        [
            ("JCUBE_REQUIRE_NATIVE=1", r"JCUBE_REQUIRE_NATIVE=1"),
            ("torchless verification", r"torchless|without.*`?torch`?|zero[- ]`?torch`?"),
            ("cargo test", r"cargo\s+test"),
        ],
    )
    assert not missing, f"testing-standards.md missing JCube verification gates: {missing}"
    assert re.search(r"lake\s+build|0\s+sorry|\bLean\b", testing_text + "\n" + rust_lean_text, re.IGNORECASE), (
        "testing-standards.md + rust-and-lean-standards.md missing Lean verification gate"
    )


def test_f02_05_test_and_git_hygiene_skill_contract_and_links(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "test-and-git-hygiene")


def test_f02_06_language_rules_enforce_python_rust_lean_gates(repo_root: Path) -> None:
    py_path = repo_root / ".agents" / "rules" / "python-standards.md"
    rs_path = repo_root / ".agents" / "rules" / "rust-and-lean-standards.md"
    py_text = py_path.read_text(encoding="utf-8")
    rs_text = rs_path.read_text(encoding="utf-8")

    for label, text in (("python-standards.md", py_text), ("rust-and-lean-standards.md", rs_text)):
        fm = parse_frontmatter(text)
        assert fm.data.get("trigger") == "glob", f"{label} must use trigger: glob"
        ok, err = validate_globs_field(fm)
        assert ok, f"{label}: {err}"

    py_missing = missing_regex_patterns(
        py_text,
        [
            ("ruff", r"\bruff\b"),
            ("mypy", r"\bmypy\b"),
            ("Arrow / pyarrow", r"pyarrow|\bArrow\b"),
            ("zero-torch / PEP 562", r"PEP\s*562|__getattr__|zero[- ]`?torch`?"),
        ],
    )
    assert not py_missing, f"python-standards.md missing: {py_missing}"

    rs_missing = missing_regex_patterns(
        rs_text,
        [
            ("cargo fmt", r"cargo\s+fmt"),
            ("cargo clippy", r"cargo\s+clippy"),
            ("cargo test", r"cargo\s+test"),
            ("pure C ABI / no PyO3", r"C\s+ABI|PyO3"),
            ("Lean 0 sorry / lake build", r"0\s+sorry|lake\s+build"),
        ],
    )
    assert not rs_missing, f"rust-and-lean-standards.md missing: {rs_missing}"


# ===========================================================================
# F03 — Git Usage (6 test functions)
# ===========================================================================


def test_f03_01_git_rule_frontmatter_and_standards(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "git-and-evolution.md").read_text(encoding="utf-8")
    fm = parse_frontmatter(text)
    assert fm.data.get("trigger") == "model_decision"
    assert isinstance(fm.data.get("description"), str) and fm.data["description"].strip()
    missing = missing_regex_patterns(
        text,
        [
            ("Conventional Commits", r"Conventional\s+Commits"),
            ("atomic / bisectable", r"atomic|bisect"),
            ("trunk-based / small PR", r"trunk[- ]based|short[- ]lived|small\s+PR"),
            ("SemVer", r"SemVer|Semantic\s+Versioning"),
            ("Why > What", r"\bWhy\b"),
            ("git trailers", r"Co-Authored-By|BREAKING\s+CHANGE|trailer"),
        ],
    )
    assert not missing, f"git-and-evolution.md missing: {missing}"


@pytest.mark.parametrize(
    "valid_msg",
    [
        "feat: add parser\n",
        "fix(rust): guard negative xi\n",
        "refactor(core)!: drop legacy hook\n",
        "docs(adr): add madr 0000\n",
        "Merge pull request #12 from josaum/feat-os\n",
        'Revert "feat: add parser"\n',
    ],
)
def test_f03_02_commit_msg_check_accepts_valid_headers_file_and_stdin(repo_root: Path, valid_msg: str) -> None:
    res_file = run_commit_msg_check(valid_msg, repo_root=repo_root, use_stdin=False)
    assert res_file.returncode == 0, f"File check rejected valid msg {valid_msg!r}: {res_file.stdout}{res_file.stderr}"
    res_stdin = run_commit_msg_check(valid_msg, repo_root=repo_root, use_stdin=True)
    assert res_stdin.returncode == 0, (
        f"Stdin check rejected valid msg {valid_msg!r}: {res_stdin.stdout}{res_stdin.stderr}"
    )


def test_f03_03_commit_msg_check_handles_comments_body_and_trailers(repo_root: Path) -> None:
    msg = (
        "# Leading git comment line\n"
        "feat(docs): update engineering charter\n\n"
        "Explains why the charter unifies identity and scaling policy.\n\n"
        "Co-Authored-By: Claude <noreply@anthropic.com>\n"
        "# Changes to be committed:\n"
        "#   modified: docs/engineering/CHARTER.md\n"
    )
    res = run_commit_msg_check(msg, repo_root=repo_root, use_stdin=False)
    assert res.returncode == 0, f"Multiline commit with comments/trailers rejected: {res.stdout}{res.stderr}"


def test_f03_04_githook_commit_msg_executable_and_passes_valid_msg(repo_root: Path) -> None:
    hook = repo_root / ".githooks" / "commit-msg"
    assert hook.is_file(), "Missing .githooks/commit-msg"
    content = hook.read_text(encoding="utf-8")
    assert content.startswith("#!"), ".githooks/commit-msg must start with #! shebang"
    assert "commit_msg_check.py" in content, ".githooks/commit-msg must invoke commit_msg_check.py"
    assert os.access(hook, os.X_OK), ".githooks/commit-msg must have executable permission"
    res = run_githook_commit_msg("feat(core): add arrow check\n", repo_root=repo_root)
    assert res.returncode == 0, f".githooks/commit-msg failed on valid msg: {res.stdout}{res.stderr}"


def test_f03_05_pull_request_template_has_structured_checklist(repo_root: Path) -> None:
    pr_tpl = repo_root / ".github" / "PULL_REQUEST_TEMPLATE.md"
    assert pr_tpl.is_file(), "Missing .github/PULL_REQUEST_TEMPLATE.md"
    text = pr_tpl.read_text(encoding="utf-8")
    assert len(text.strip()) > 0
    missing = missing_regex_patterns(
        text,
        [
            ("Summary / Why", r"Summary|Why"),
            ("Verification / Testing evidence", r"Verification|Testing|Evidence"),
            ("Invariants or Tech Debt", r"invariant|TD-"),
            ("Changelog / Breaking impact", r"Changelog|Breaking"),
        ],
    )
    assert not missing, f"PULL_REQUEST_TEMPLATE.md missing sections: {missing}"


def test_f03_06_test_and_git_hygiene_skill_covers_git_practices(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "test-and-git-hygiene")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Conventional Commits", r"Conventional\s+Commits"),
            ("git bisect", r"git\s+bisect"),
            ("SemVer", r"SemVer|Semantic\s+Versioning"),
            ("commit-msg hook", r"commit-msg|githooks"),
        ],
    )
    assert not missing, f"test-and-git-hygiene skill missing git practices: {missing}"
    tag_corpus = (
        bundle
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "adr-and-evolution")
        + "\n"
        + (repo_root / ".agents" / "rules" / "git-and-evolution.md").read_text(encoding="utf-8")
    )
    assert re.search(r"annotated\s+tag|git\s+tag\s+-a", tag_corpus, re.IGNORECASE), (
        "Git/evolution skills and git-and-evolution rule missing annotated tags (git tag -a)"
    )


# ===========================================================================
# F04 — Project Organization: Logic Files & Folders (5 test functions)
# ===========================================================================


def test_f04_01_layout_map_present_in_agents_md_and_charter(repo_root: Path) -> None:
    for rel in ("AGENTS.md", "docs/engineering/CHARTER.md"):
        text = (repo_root / rel).read_text(encoding="utf-8")
        missing = missing_regex_patterns(
            text,
            [
                ("event_jepa_cube", r"event_jepa_cube"),
                ("rust", r"\brust\b"),
                ("lean", r"\blean\b"),
                ("tests", r"\btests\b"),
                ("docs", r"\bdocs\b"),
                (".agents", r"\.agents"),
            ],
        )
        assert not missing, f"{rel} missing core layout map directories: {missing}"


def test_f04_02_rules_ban_dumping_grounds_and_require_explicit_public_api(repo_root: Path) -> None:
    combined = (
        (repo_root / ".agents" / "rules" / "invariants-and-architecture.md").read_text(encoding="utf-8")
        + "\n"
        + (repo_root / ".agents" / "rules" / "python-standards.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("ban dumping grounds", r"utils|misc|helpers"),
            ("acyclic / modular boundaries", r"acyclic|circular|domain\s+boundar|modular"),
            ("explicit public APIs", r"__all__|\bpub\b"),
        ],
    )
    assert not missing, f"Architecture/Python rules missing modularity policies: {missing}"


def test_f04_03_diataxis_four_quadrants_codified(repo_root: Path) -> None:
    combined = (
        (repo_root / ".agents" / "rules" / "docs-and-changelog.md").read_text(encoding="utf-8")
        + "\n"
        + (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Diataxis", r"Di[áa]taxis"),
            ("Tutorial quadrant", r"Tutorial"),
            ("How-to quadrant", r"How-to"),
            ("Reference quadrant", r"Reference"),
            ("Explanation quadrant", r"Explanation"),
        ],
    )
    assert not missing, f"Diataxis 4 quadrants missing from docs rule / CHARTER.md: {missing}"


def test_f04_04_claude_md_reconciled_no_stale_torch_claims(repo_root: Path) -> None:
    claude_md = repo_root / "CLAUDE.md"
    assert claude_md.is_file(), "Missing CLAUDE.md"
    text = claude_md.read_text(encoding="utf-8")
    assert not re.search(r"pip\s+install[^\n]*\[[^\]]*torch", text, re.IGNORECASE), (
        "CLAUDE.md still recommends stale .[torch] install extra"
    )
    stale_ci_lines = [
        line
        for line in text.splitlines()
        if "test-torch" in line
        and not re.search(r"legacy|replac|renam|retir|former|removed|not\b|no\s+longer|obsolete", line, re.I)
    ]
    assert not stale_ci_lines, f"CLAUDE.md references obsolete active CI job test-torch: {stale_ci_lines}"
    missing = missing_regex_patterns(
        text,
        [("ruff", r"\bruff\b"), ("mypy", r"\bmypy\b"), ("pytest", r"\bpytest\b"), ("cargo", r"\bcargo\b")],
    )
    assert not missing, f"CLAUDE.md missing valid commands: {missing}"


def test_f04_05_contributing_md_reconciled_and_valid_links(repo_root: Path) -> None:
    contrib_md = repo_root / "CONTRIBUTING.md"
    assert contrib_md.is_file(), "Missing CONTRIBUTING.md"
    text = contrib_md.read_text(encoding="utf-8")
    stale_ci_lines = [
        line
        for line in text.splitlines()
        if "test-torch" in line
        and not re.search(r"legacy|replac|renam|retir|former|removed|not\b|no\s+longer|obsolete", line, re.I)
    ]
    assert not stale_ci_lines, f"CONTRIBUTING.md references obsolete active CI job test-torch: {stale_ci_lines}"
    assert re.search(r"\.\[test\]|JCUBE_REQUIRE_NATIVE=1", text), (
        "CONTRIBUTING.md must reflect torchless .[test] or JCUBE_REQUIRE_NATIVE=1"
    )
    links = extract_relative_links(contrib_md, repo_root=repo_root)
    broken = [f"L{lk.line_number}: {lk.raw_target}" for lk in links if not lk.exists]
    assert not broken, f"CONTRIBUTING.md has broken relative links: {broken}"


# ===========================================================================
# F05 — Timeline, Schedule, Session Deliverables & Lessons Learned (5 tests)
# ===========================================================================


def test_f05_01_session_log_exists_with_five_fixed_fields(repo_root: Path) -> None:
    session_log = repo_root / "docs" / "engineering" / "SESSION_LOG.md"
    assert session_log.is_file(), "Missing docs/engineering/SESSION_LOG.md"
    text = session_log.read_text(encoding="utf-8")
    assert re.search(r"\b202\d-\d{2}-\d{2}\b", text), "SESSION_LOG.md must include at least one ISO date"
    missing = missing_regex_patterns(
        text,
        [
            ("Goal field", r"\bGoal\b"),
            ("Deliverables field", r"\bDeliverables?\b"),
            ("Decisions field", r"\bDecisions?\b"),
            ("Verification field", r"\bVerification\b"),
            ("Next / Blockers field", r"\bNext\b|\bBlocker"),
        ],
    )
    assert not missing, f"SESSION_LOG.md missing 5-field structure: {missing}"


def test_f05_02_lessons_learned_exists_with_graduation_mechanism(repo_root: Path) -> None:
    lessons = repo_root / "docs" / "engineering" / "LESSONS_LEARNED.md"
    assert lessons.is_file(), "Missing docs/engineering/LESSONS_LEARNED.md"
    text = lessons.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) >= 500, "LESSONS_LEARNED.md should have substantive content (>=500 B)"
    headings = extract_markdown_headings(text)
    assert len(headings) >= 3, "LESSONS_LEARNED.md should contain at least 2 seeded lessons under headings"
    missing = missing_regex_patterns(
        text,
        [
            ("graduation mechanism", r"graduat|codif|promot|convert"),
            ("postmortem linkage", r"postmortem"),
            ("rules guardrail target", r"\brules?\b"),
            ("hooks or tests guardrail target", r"\bhooks?\b|\btests?\b"),
        ],
    )
    assert not missing, f"LESSONS_LEARNED.md missing graduation/postmortem concepts: {missing}"


def test_f05_03_session_and_milestone_ops_skill_contract_and_links(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "session-and-milestone-ops")


def test_f05_04_blameless_postmortem_template_codified(repo_root: Path) -> None:
    combined = (
        read_skill_bundle_text(repo_root / ".agents" / "skills" / "session-and-milestone-ops")
        + "\n"
        + (repo_root / "docs" / "engineering" / "LESSONS_LEARNED.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("blameless", r"blameless"),
            ("postmortem", r"postmortem"),
            ("timeline", r"timeline"),
            ("root cause", r"root\s+cause"),
            ("action item", r"action\s+item"),
        ],
    )
    assert not missing, f"Blameless postmortem protocol missing elements: {missing}"


def test_f05_05_docs_readme_links_ops_documents(repo_root: Path) -> None:
    links = extract_relative_links(repo_root / "docs" / "README.md", repo_root=repo_root)
    resolved_set = {lk.resolved_path for lk in links if lk.exists}
    for rel in (
        "docs/engineering/SESSION_LOG.md",
        "docs/engineering/LESSONS_LEARNED.md",
        "docs/engineering/ROADMAP_AND_MILESTONES.md",
    ):
        assert (repo_root / rel).resolve() in resolved_set, f"docs/README.md missing valid link to {rel}"


# ===========================================================================
# F06 — Major Milestones (5 test functions)
# ===========================================================================


def test_f06_01_roadmap_and_milestones_exists_and_substantive(repo_root: Path) -> None:
    roadmap = repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md"
    assert roadmap.is_file(), "Missing docs/engineering/ROADMAP_AND_MILESTONES.md"
    text = roadmap.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) >= 600, "ROADMAP_AND_MILESTONES.md should be substantive"
    assert len(extract_markdown_headings(text)) >= 3, "ROADMAP_AND_MILESTONES.md needs >=3 Markdown headings"


def test_f06_02_roadmap_tracks_historical_and_upcoming_releases(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("historical v0.5.1", r"v0\.5\.1"),
            ("earlier historical milestone", r"v0\.3\.0|v0\.4\.0|v0\.5\.0"),
            ("upcoming milestone v0.6+/v1.0", r"v0\.6\.0|v0\.6|v1\.0"),
        ],
    )
    assert not missing, f"ROADMAP_AND_MILESTONES.md missing release history/horizon: {missing}"


def test_f06_03_roadmap_defines_milestone_charter_structure(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Objective / Goal", r"Objective|Goal"),
            ("Non-Goals", r"Non-Goals?"),
            ("Dependencies", r"Dependenc"),
            ("Risks", r"Risk"),
            ("Definition of Done / Exit Criteria", r"Definition\s+of\s+Done|Exit\s+Criteria|\bDoD\b"),
        ],
    )
    assert not missing, f"ROADMAP_AND_MILESTONES.md missing Milestone Charter elements: {missing}"


def test_f06_04_release_readiness_gate_defined(repo_root: Path) -> None:
    combined = (
        (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "session-and-milestone-ops")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Release Readiness Gate", r"Release\s+Readiness|Readiness\s+Gate"),
            ("tests / invariants", r"invariant|test"),
            ("CHANGELOG", r"CHANGELOG"),
            ("TECH_DEBT", r"TECH_DEBT"),
            ("release / rollback / tag check", r"rollback|migration|tag|wheel|release|check"),
        ],
    )
    assert not missing, f"Release Readiness Gate missing required checks: {missing}"


def test_f06_05_session_and_milestone_ops_covers_milestone_charters(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "session-and-milestone-ops")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Milestone Charter", r"Milestone\s+Charter"),
            ("Non-Goals", r"Non-Goals?"),
            ("DoD / Exit Criteria", r"\bDoD\b|Exit\s+Criteria|Definition\s+of\s+Done"),
            ("ROADMAP_AND_MILESTONES", r"ROADMAP_AND_MILESTONES"),
        ],
    )
    assert not missing, f"session-and-milestone-ops missing Milestone Charter coverage: {missing}"


# ===========================================================================
# F07 — Ideas, Hypotheses, Curiosities & Discoveries (5 test functions)
# ===========================================================================


def test_f07_01_hypotheses_doc_exists_with_seeded_hyp_ids(repo_root: Path) -> None:
    hyp_doc = repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md"
    assert hyp_doc.is_file(), "Missing docs/research/HYPOTHESES_AND_DISCOVERIES.md"
    hyp_ids = extract_ids(hyp_doc.read_text(encoding="utf-8"), "HYP")
    assert len(hyp_ids) >= 2, f"Expected >=2 seeded HYP-NNN IDs, found: {hyp_ids}"


def test_f07_02_hypotheses_doc_uses_falsifiable_structure_and_verdicts(repo_root: Path) -> None:
    text = (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("We believe", r"We\s+believe"),
            ("will result in", r"will\s+result\s+in|result\s+in"),
            ("falsification / know true when", r"know.*true\s+when|falsif"),
            ("Status", r"\bStatus\b"),
            ("Verdict", r"\bVerdict\b|Validated|Falsified|Inconclusive|Open"),
        ],
    )
    assert not missing, f"HYPOTHESES_AND_DISCOVERIES.md missing falsifiable structure: {missing}"


def test_f07_03_hypotheses_doc_includes_spikes_curiosities_and_negative_results(repo_root: Path) -> None:
    text = (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Spike", r"\bSpike"),
            ("throwaway / isolated", r"throwaway|isolated"),
            ("Curiosities / Ideas", r"Curiosit|Idea"),
            ("Negative Results section", r"Negative\s+Results"),
        ],
    )
    assert not missing, f"HYPOTHESES_AND_DISCOVERIES.md missing spikes/negative results: {missing}"


def test_f07_04_hypothesis_and_discovery_skill_contract_and_links(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "hypothesis-and-discovery")


def test_f07_05_problem_solving_rule_references_hypotheses_and_negative_results(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "problem-solving-and-research.md").read_text(encoding="utf-8")
    fm = parse_frontmatter(text)
    assert fm.data.get("trigger") == "model_decision"
    assert isinstance(fm.data.get("description"), str) and fm.data["description"].strip()
    missing = missing_regex_patterns(
        text,
        [("HYP- IDs", r"HYP-"), ("timeboxed spike", r"spike"), ("negative results", r"negative\s+result")],
    )
    assert not missing, f"problem-solving-and-research.md missing research guidance: {missing}"


# ===========================================================================
# F08 — Research on State-of-the-Art (SOTA) Papers (5 test functions)
# ===========================================================================


def test_f08_01_sota_literature_doc_exists_and_links_sota_2026(repo_root: Path) -> None:
    sota_doc = repo_root / "docs" / "research" / "SOTA_LITERATURE.md"
    assert sota_doc.is_file(), "Missing docs/research/SOTA_LITERATURE.md"
    links = extract_relative_links(sota_doc, repo_root=repo_root)
    expected_sota = (repo_root / "docs" / "SOTA_2026.md").resolve()
    assert any(lk.exists and lk.resolved_path == expected_sota for lk in links), (
        "SOTA_LITERATURE.md must contain a resolving relative link to docs/SOTA_2026.md"
    )
    text = sota_doc.read_text(encoding="utf-8")
    assert re.search(r"BibTeX|\bDOI\b|arXiv|\.bib", text, re.IGNORECASE), (
        "SOTA_LITERATURE.md must reference BibTeX/DOI/arXiv/.bib hygiene"
    )


def test_f08_02_keshav_three_pass_and_five_cs_encoded(repo_root: Path) -> None:
    combined = (
        (repo_root / "docs" / "research" / "SOTA_LITERATURE.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "sota-paper-research")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Keshav", r"Keshav"),
            ("Pass 1", r"Pass\s*1"),
            ("Pass 2", r"Pass\s*2"),
            ("Pass 3", r"Pass\s*3"),
            ("Category", r"\bCategory\b"),
            ("Context", r"\bContext\b"),
            ("Correctness", r"\bCorrectness\b"),
            ("Contributions", r"\bContributions?\b"),
            ("Clarity", r"\bClarity\b"),
        ],
    )
    assert not missing, f"Keshav 3-Pass / Five Cs missing: {missing}"


def test_f08_03_verbatim_reading_and_paper_to_benchmark_bridge(repo_root: Path) -> None:
    combined = (
        (repo_root / "docs" / "research" / "SOTA_LITERATURE.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "sota-paper-research")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("verbatim reading", r"verbatim"),
            ("benchmark / spike bridge", r"benchmark|spike"),
        ],
    )
    assert not missing, f"SOTA literature missing verbatim reading or benchmark bridge: {missing}"


def test_f08_04_sota_paper_research_skill_contract_and_critique_card(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "sota-paper-research")
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "sota-paper-research")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Assumptions", r"Assumptions?"),
            ("Limitations / Failure Modes", r"Limitations?|Failure\s+Modes?"),
            ("Reproducibility", r"Reproducib"),
            ("DOI / arXiv", r"\bDOI\b|arXiv"),
        ],
    )
    assert not missing, f"sota-paper-research missing Critique Card fields: {missing}"


def test_f08_05_docs_readme_links_research_hub_docs(repo_root: Path) -> None:
    links = extract_relative_links(repo_root / "docs" / "README.md", repo_root=repo_root)
    resolved_set = {lk.resolved_path for lk in links if lk.exists}
    for rel in ("docs/research/HYPOTHESES_AND_DISCOVERIES.md", "docs/research/SOTA_LITERATURE.md"):
        assert (repo_root / rel).resolve() in resolved_set, f"docs/README.md missing valid link to {rel}"


# ===========================================================================
# F09 — Smart Problem Structuring Methods (5 test functions)
# ===========================================================================


def test_f09_01_swe_problem_structuring_skill_contract_and_links(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "swe-problem-structuring")


def test_f09_02_problem_structuring_encodes_cynefin_5c_domains(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-structuring")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Cynefin", r"Cynefin"),
            ("Clear", r"\bClear\b"),
            ("Complicated", r"\bComplicated\b"),
            ("Complex", r"\bComplex\b"),
            ("Chaotic", r"\bChaotic\b"),
            ("Confused / Aporetic", r"Confused|Aporetic"),
        ],
    )
    assert not missing, f"swe-problem-structuring missing Cynefin 5C domains: {missing}"


def test_f09_03_problem_structuring_encodes_scqa_mece_first_principles(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-structuring")
    missing = missing_regex_patterns(
        bundle,
        [
            ("SCQA", r"\bSCQA\b"),
            ("MECE", r"\bMECE\b"),
            ("Issue Tree", r"Issue\s+Tree"),
            ("First Principles", r"First\s+Principles"),
        ],
    )
    assert not missing, f"swe-problem-structuring missing SCQA/MECE/First Principles: {missing}"


def test_f09_04_problem_structuring_encodes_design_docs_rfcs_and_rfc2119(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-structuring")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Design Doc / RFC", r"Design\s+Doc|\bRFC\b"),
            ("Non-Goals", r"Non-Goals?"),
            ("Alternatives", r"Alternatives?"),
            ("RFC 2119", r"RFC\s*2119"),
            ("MUST/SHOULD/MAY", r"\bMUST\b.*\bSHOULD\b|\bMUST\b"),
        ],
    )
    assert not missing, f"swe-problem-structuring missing RFC / Design Doc spec: {missing}"


def test_f09_05_problem_structuring_encodes_5_whys_fishbone_and_fta(repo_root: Path) -> None:
    combined = (
        read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-structuring")
        + "\n"
        + (repo_root / ".agents" / "rules" / "problem-solving-and-research.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("5 Whys", r"5\s+Whys|Five\s+Whys"),
            ("Fishbone / Ishikawa", r"Fishbone|Ishikawa"),
            ("Fault Tree", r"Fault\s+Tree"),
        ],
    )
    assert not missing, f"Problem structuring missing RCA methods: {missing}"


# ===========================================================================
# F10 — Problem Solving Methods (5 test functions)
# ===========================================================================


def test_f10_01_swe_problem_solving_skill_contract_and_links(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "swe-problem-solving")


def test_f10_02_problem_solving_encodes_polya_four_steps(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-solving")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Polya", r"P[óo]lya"),
            ("Understand", r"\bUnderstand\b"),
            ("Devise / Plan", r"\bDevise\b|\bPlan\b"),
            ("Carry Out / Execute", r"Carry\s+Out|\bExecute\b"),
            ("Look Back", r"Look\s+Back"),
        ],
    )
    assert not missing, f"swe-problem-solving missing Polya 4-step method: {missing}"


def test_f10_03_problem_solving_encodes_scientific_debugging_mre_bisect(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-solving")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Scientific Debugging", r"Scientific\s+Debugging"),
            ("MRE", r"Minimal\s+Reproducible\s+Example|\bMRE\b"),
            ("git bisect", r"git\s+bisect"),
            ("Delta Debugging", r"Delta\s+Debugging"),
        ],
    )
    assert not missing, f"swe-problem-solving missing Scientific Debugging methods: {missing}"


def test_f10_04_problem_solving_encodes_inversion_and_steelmanning(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-solving")
    missing = missing_regex_patterns(
        bundle,
        [("Inversion", r"\bInversion\b"), ("Steelmanning", r"Steelman")],
    )
    assert not missing, f"swe-problem-solving missing Inversion / Steelmanning: {missing}"


def test_f10_05_problem_solving_encodes_walking_skeleton_and_tracer_bullets(repo_root: Path) -> None:
    combined = (
        read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-solving")
        + "\n"
        + (repo_root / ".agents" / "rules" / "problem-solving-and-research.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [("Walking Skeleton", r"Walking\s+Skeleton"), ("Tracer Bullets", r"Tracer\s+Bullet")],
    )
    assert not missing, f"Problem solving missing Walking Skeleton / Tracer Bullets: {missing}"


# ===========================================================================
# F11 — Clear Project Title, Vision, Description & Non-Goals (5 tests)
# ===========================================================================


def test_f11_01_charter_defines_four_canonical_identity_elements(repo_root: Path) -> None:
    charter = repo_root / "docs" / "engineering" / "CHARTER.md"
    assert charter.is_file(), "Missing docs/engineering/CHARTER.md"
    text = charter.read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Title", r"\bTitle\b"),
            ("Vision", r"\bVision\b"),
            ("Description", r"\bDescription\b"),
            ("Non-Goals", r"Non-Goals?"),
        ],
    )
    assert not missing, f"CHARTER.md missing canonical identity sections: {missing}"


def test_f11_02_charter_matches_verified_repo_metadata(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("JCube", r"\bJCube\b"),
            ("package name", re.escape(PACKAGE_NAME)),
            ("version 0.5.1", re.escape(PACKAGE_VERSION)),
            ("MIT license", r"\bMIT\b"),
        ],
    )
    assert not missing, f"CHARTER.md metadata mismatch: {missing}"


def test_f11_03_agents_md_mirrors_identity_and_links_charter(repo_root: Path) -> None:
    text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("JCube", r"\bJCube\b"),
            ("event-jepa-cube", re.escape(PACKAGE_NAME)),
            ("Vision", r"\bVision\b"),
            ("CHARTER.md reference", r"docs/engineering/CHARTER\.md"),
        ],
    )
    assert not missing, f"AGENTS.md missing identity mirror or CHARTER link: {missing}"


def test_f11_04_baseline_manifests_intact_and_consistent(repo_root: Path) -> None:
    for fname in ("pyproject.toml", "CITATION.cff", "README.md", ".zenodo.json", "llms.txt"):
        assert (repo_root / fname).is_file(), f"Missing baseline manifest: {fname}"

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == PACKAGE_NAME
    assert pyproject["project"]["version"] == PACKAGE_VERSION

    zenodo = json.loads((repo_root / ".zenodo.json").read_text(encoding="utf-8"))
    assert isinstance(zenodo, dict) and zenodo

    cff_text = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(rf"version:\s*['\"]?{re.escape(PACKAGE_VERSION)}['\"]?", cff_text)

    for doc_name in ("README.md", "llms.txt"):
        doc_text = (repo_root / doc_name).read_text(encoding="utf-8")
        assert PACKAGE_VERSION in doc_text, f"{doc_name} missing version {PACKAGE_VERSION}"
        assert REPO_URL in doc_text, f"{doc_name} missing repo URL {REPO_URL}"


def test_f11_05_docs_readme_links_charter_and_zero_broken_links(repo_root: Path) -> None:
    readme = repo_root / "docs" / "README.md"
    links = extract_relative_links(readme, repo_root=repo_root)
    charter_resolved = (repo_root / "docs" / "engineering" / "CHARTER.md").resolve()
    assert any(lk.exists and lk.resolved_path == charter_resolved for lk in links), (
        "docs/README.md missing valid link to engineering/CHARTER.md"
    )
    broken = [f"L{lk.line_number}: {lk.raw_target}" for lk in links if not lk.exists]
    assert not broken, f"docs/README.md has broken relative links: {broken}"


# ===========================================================================
# F12 — Invariants That Must Be Held True (6 test functions)
# ===========================================================================


def test_f12_01_invariants_doc_has_at_least_12_inv_ids(repo_root: Path) -> None:
    inv_doc = repo_root / "docs" / "engineering" / "INVARIANTS.md"
    assert inv_doc.is_file(), "Missing docs/engineering/INVARIANTS.md"
    inv_ids = extract_ids(inv_doc.read_text(encoding="utf-8"), "INV")
    assert len(inv_ids) >= 12, f"Expected >=12 INV-NNN IDs, found {len(inv_ids)}: {inv_ids}"
    for idx in range(1, 13):
        expected = f"INV-{idx:03d}"
        assert expected in inv_ids, f"Missing expected {expected} in INVARIANTS.md"


def test_f12_02_invariants_doc_defines_five_tier_enforcement_hierarchy(repo_root: Path) -> None:
    combined = (
        (repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text(encoding="utf-8")
        + "\n"
        + (repo_root / ".agents" / "rules" / "invariants-and-architecture.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Tier 1 Lean/Formal Proof/Types", r"Lean|Formal\s+Proof|Type\s+System"),
            ("Tier 2 DbC / Runtime Asserts", r"Design\s+by\s+Contract|\bDbC\b|Runtime\s+Assert"),
            ("Tier 3 PBT / Unit", r"Property[- ]Based|\bPBT\b|Unit"),
            ("Tier 4 Fitness Functions", r"Fitness\s+Function"),
            ("Tier 5 Review Gate", r"Review(?:.{0,45}Gate|[- ]Only)|Code\s+Review"),
        ],
    )
    assert not missing, f"5-tier enforcement hierarchy missing tiers: {missing}"


def test_f12_03_invariants_doc_includes_required_schema_columns(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Category", r"\bCategory\b"),
            ("Statement", r"\bStatement\b"),
            ("Rationale", r"\bRationale\b"),
            ("Enforcement Tier / Locus", r"Enforcement|Locus"),
        ],
    )
    assert not missing, f"INVARIANTS.md missing required schema fields: {missing}"
    entries, inv_errors = validate_invariant_entries(text, min_entries=12)
    assert len(entries) >= 12 and not inv_errors, f"INVARIANTS.md per-entry schema violations: {inv_errors}"


def test_f12_04_invariants_seed_real_jcube_invariants(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("zero-torch / PEP 562", r"zero[- ]`?torch`?|without.*`?torch`?|PEP\s*562|__getattr__"),
            ("Lean 0 sorry", r"0\s+sorry"),
            ("Rust C ABI / no PyO3", r"C\s+ABI|PyO3"),
            ("EVT / GPD / monotonic tail", r"monotonic|\bGPD\b|\bEVT\b|tail"),
            ("zero-lookahead / causal", r"zero[- ]lookahead|causal"),
            ("JCUBE_REQUIRE_NATIVE=1", r"JCUBE_REQUIRE_NATIVE=1"),
        ],
    )
    assert not missing, f"INVARIANTS.md missing seeded JCube invariants: {missing}"


def test_f12_05_invariants_rule_frontmatter_and_adr_gate(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "invariants-and-architecture.md").read_text(encoding="utf-8")
    fm = parse_frontmatter(text)
    assert fm.data.get("trigger") == "model_decision"
    assert isinstance(fm.data.get("description"), str) and fm.data["description"].strip()
    missing = missing_regex_patterns(
        text,
        [
            ("INVARIANTS.md reference", r"docs/engineering/INVARIANTS\.md|INVARIANTS\.md"),
            ("INV- reference", r"INV-"),
            ("ADR relaxation gate", r"\bADR\b"),
        ],
    )
    assert not missing, f"invariants-and-architecture.md missing: {missing}"


def test_f12_06_agents_md_summarizes_hard_invariants(repo_root: Path) -> None:
    text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("zero-torch", r"zero[- ]`?torch`?"),
            ("Lean 0 sorry", r"0\s+sorry"),
            ("Rust C ABI / no PyO3", r"C\s+ABI|PyO3"),
            ("INVARIANTS.md", r"docs/engineering/INVARIANTS\.md"),
        ],
    )
    assert not missing, f"AGENTS.md missing hard invariants summary: {missing}"


# ===========================================================================
# F13 — Time Evolution (6 test functions)
# ===========================================================================


def test_f13_01_adr_0000_exists_with_valid_madr4_frontmatter(repo_root: Path) -> None:
    adr = repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md"
    assert adr.is_file(), "Missing docs/adr/0000-use-madr-and-engineering-os.md"
    fm = parse_frontmatter(adr.read_text(encoding="utf-8"))
    assert fm.has_frontmatter, "ADR 0000 missing MADR 4.0.0 frontmatter"
    assert fm.errors == (), f"ADR 0000 frontmatter parse errors: {fm.errors}"
    assert str(fm.data.get("status", "")).lower() == "accepted"
    assert ISO_DATE_RE.match(str(fm.data.get("date", ""))), f"ADR 0000 invalid ISO date: {fm.data.get('date')!r}"
    deciders = fm.data.get("deciders")
    assert (isinstance(deciders, str) and bool(deciders.strip())) or (
        isinstance(deciders, list) and any(str(item).strip() for item in deciders)
    ), "ADR 0000 missing non-empty MADR key 'deciders'"
    for key in ("consulted", "informed"):
        assert (
            key in fm.data
            and fm.data[key] is not None
            and (isinstance(fm.data[key], list) or bool(str(fm.data[key]).strip()))
        ), f"ADR 0000 missing valid MADR key '{key}'"


def test_f13_02_adr_0000_has_madr_sections_and_immutability_rule(repo_root: Path) -> None:
    text = (repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Context", r"Context"),
            ("Considered Options", r"Considered\s+Options"),
            ("Decision Outcome", r"Decision\s+Outcome"),
            ("Consequences", r"Consequences"),
            ("Immutability / Supersede", r"immutable|never\s+rewrite|supersed"),
        ],
    )
    assert not missing, f"ADR 0000 missing MADR sections: {missing}"


def test_f13_03_adr_index_links_0000_and_defines_lifecycle(repo_root: Path) -> None:
    adr_readme = repo_root / "docs" / "adr" / "README.md"
    assert adr_readme.is_file(), "Missing docs/adr/README.md"
    links = extract_relative_links(adr_readme, repo_root=repo_root)
    adr_0000 = (repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md").resolve()
    assert any(lk.exists and lk.resolved_path == adr_0000 for lk in links), (
        "docs/adr/README.md must link 0000-use-madr-and-engineering-os.md"
    )
    text = adr_readme.read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("proposed", r"\bproposed\b"),
            ("accepted", r"\baccepted\b"),
            ("deprecated", r"\bdeprecated\b"),
            ("superseded", r"\bsuperseded\b"),
        ],
    )
    assert not missing, f"docs/adr/README.md missing MADR statuses: {missing}"


def test_f13_04_decision_log_uses_y_statement_format(repo_root: Path) -> None:
    dlog = repo_root / "docs" / "adr" / "DECISION_LOG.md"
    assert dlog.is_file(), "Missing docs/adr/DECISION_LOG.md"
    text = dlog.read_text(encoding="utf-8")
    assert re.search(r"Y-Statement", text, re.IGNORECASE), "DECISION_LOG.md must mention Y-Statement"
    assert re.search(
        r"In\s+the\s+context\s+of.*?facing.*?we\s+decided.*?to\s+achieve.*?accepting",
        text,
        re.IGNORECASE | re.DOTALL,
    ), "DECISION_LOG.md must include at least one seeded Olaf Zimmermann Y-Statement entry"


def test_f13_05_adr_and_evolution_skill_contract_and_links(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "adr-and-evolution")


def test_f13_06_evolution_covers_expand_contract_and_hyrums_law(repo_root: Path) -> None:
    combined = (
        read_skill_bundle_text(repo_root / ".agents" / "skills" / "adr-and-evolution")
        + "\n"
        + (repo_root / ".agents" / "rules" / "git-and-evolution.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Expand-and-Contract / Parallel Change", r"Expand[- ]and[- ]Contract|Parallel\s+Change"),
            ("Hyrum's Law", r"Hyrum'?s\s+Law"),
            ("Deprecation policy", r"deprecat"),
        ],
    )
    assert not missing, f"Time evolution missing Expand-and-Contract / Hyrum's Law: {missing}"


# ===========================================================================
# F14 — Changelogs (5 test functions)
# ===========================================================================


def test_f14_01_changelog_has_unreleased_first_and_v051_reverse_chrono(repo_root: Path) -> None:
    changelog = repo_root / "CHANGELOG.md"
    assert changelog.is_file(), "Missing CHANGELOG.md"
    text = changelog.read_text(encoding="utf-8")
    unreleased_pos = text.find("## [Unreleased]")
    v051_match = re.search(r"^## \[0\.5\.1\] - (\d{4}-\d{2}-\d{2})$", text, re.MULTILINE)
    assert unreleased_pos != -1, "CHANGELOG.md missing ## [Unreleased]"
    assert v051_match is not None, "CHANGELOG.md missing ## [0.5.1] - YYYY-MM-DD"
    assert unreleased_pos < v051_match.start(), "## [Unreleased] must precede ## [0.5.1]"

    versions = [
        tuple(int(part) for part in m.group(1).split("."))
        for m in re.finditer(r"^## \[(\d+\.\d+\.\d+)\] - \d{4}-\d{2}-\d{2}$", text, re.MULTILINE)
    ]
    assert versions == sorted(versions, reverse=True), f"Release versions not reverse-chronological: {versions}"


def test_f14_02_changelog_unreleased_backfilled_post_v051(repo_root: Path) -> None:
    text = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    start = text.find("## [Unreleased]")
    assert start != -1
    rest = text[start + len("## [Unreleased]") :]
    next_rel = re.search(r"^## \[", rest, re.MULTILINE)
    unreleased_body = rest[: next_rel.start()] if next_rel else rest
    assert re.search(r"^\s*-\s+\S", unreleased_body, re.MULTILINE), (
        "## [Unreleased] must contain backfilled bullet entries"
    )
    assert re.search(r"learning|jcube-fit|native_learning|Antigravity|engineering", unreleased_body, re.IGNORECASE), (
        "## [Unreleased] should backfill post-v0.5.1 work"
    )


def test_f14_03_changelog_unreleased_uses_canonical_kac_sections_and_compare_links(repo_root: Path) -> None:
    text = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    start = text.find("## [Unreleased]")
    rest = text[start + len("## [Unreleased]") :]
    next_rel = re.search(r"^## \[", rest, re.MULTILINE)
    unreleased_body = rest[: next_rel.start()] if next_rel else rest

    headings = [m.group(1).strip() for m in re.finditer(r"^### (.+)$", unreleased_body, re.MULTILINE)]
    assert headings, "## [Unreleased] must contain at least one ### <Keep a Changelog Section>"
    invalid = [h for h in headings if h not in KAC_SECTIONS]
    assert not invalid, f"Invalid Keep a Changelog headings under [Unreleased]: {invalid}"
    assert re.search(r"^\[(Unreleased|0\.5\.1)\]:\s*https://github\.com/josaum/jcube", text, re.MULTILINE), (
        "CHANGELOG.md must preserve GitHub compare reference links"
    )


def test_f14_04_docs_and_changelog_rule_encodes_kac2_and_semver(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "docs-and-changelog.md").read_text(encoding="utf-8")
    fm = parse_frontmatter(text)
    assert fm.data.get("trigger") == "glob"
    ok, err = validate_globs_field(fm)
    assert ok, err
    globs = str(fm.data["globs"])
    assert glob_matches_path(globs, "CHANGELOG.md"), f"docs-and-changelog globs must match CHANGELOG.md: {globs!r}"
    assert glob_matches_path(globs, "docs/engineering/CHARTER.md"), f"globs must match docs/**/*.md: {globs!r}"
    missing = missing_regex_patterns(
        text,
        [
            ("Keep a Changelog", r"Keep\s+a\s+Changelog"),
            ("Added", r"\bAdded\b"),
            ("Changed", r"\bChanged\b"),
            ("Deprecated", r"\bDeprecated\b"),
            ("Removed", r"\bRemoved\b"),
            ("Fixed", r"\bFixed\b"),
            ("Security", r"\bSecurity\b"),
            ("[Unreleased]", r"\[Unreleased\]"),
            ("SemVer", r"SemVer|Semantic\s+Versioning"),
            ("human curation rule", r"human.{0,30}curat|curat.{0,30}human|draft.{0,30}curat|human[- ]review"),
        ],
    )
    assert not missing, f"docs-and-changelog.md missing Keep a Changelog 2.0.0 details: {missing}"


def test_f14_05_skills_cover_changelog_curation_and_release_cut(repo_root: Path) -> None:
    combined = (
        read_skill_bundle_text(repo_root / ".agents" / "skills" / "adr-and-evolution")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "test-and-git-hygiene")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Keep a Changelog", r"Keep\s+a\s+Changelog"),
            ("[Unreleased]", r"\[Unreleased\]"),
            ("SemVer", r"SemVer|Semantic\s+Versioning"),
            ("CHANGELOG.md", r"CHANGELOG\.md"),
        ],
    )
    assert not missing, f"Evolution/Git skills missing changelog curation coverage: {missing}"


# ===========================================================================
# F15 — Self-Critic (6 test functions)
# ===========================================================================


def test_f15_01_self_critic_rule_mandates_evidence_before_completion(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "self-critic-and-tech-debt.md").read_text(encoding="utf-8")
    fm = parse_frontmatter(text)
    assert fm.data.get("trigger") == "model_decision"
    assert isinstance(fm.data.get("description"), str) and fm.data["description"].strip()
    missing = missing_regex_patterns(
        text,
        [
            ("evidence before completion", r"\bevidence\b"),
            ("fresh / post-edit verification", r"fresh|post-edit|command"),
        ],
    )
    assert not missing, f"self-critic-and-tech-debt.md missing evidence-before-completion rule: {missing}"


def test_f15_02_self_critic_encodes_five_point_rubric_and_bias_audit(repo_root: Path) -> None:
    combined = (
        (repo_root / ".agents" / "rules" / "self-critic-and-tech-debt.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "self-critic-and-debt")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Pre-Mortem", r"Pre-Mortem"),
            ("Steelman", r"Steelman"),
            ("Edge / Failure Modes", r"Edge|Failure\s+Mode"),
            ("Invariants", r"Invariant"),
            ("Cognitive Bias audit", r"Cognitive\s+Bias"),
        ],
    )
    assert not missing, f"Self-critic rule/skill missing 5-point rubric or bias audit: {missing}"
    matched_biases = [lbl for lbl, pat in COGNITIVE_BIAS_PATTERNS if re.search(pat, combined, re.IGNORECASE)]
    assert len(matched_biases) >= 2, (
        f"Self-critic Cognitive Bias audit must cover >=2 recognized biases, matched: {matched_biases}"
    )


def test_f15_03_self_critic_skill_contract_links_and_klein_premortem(repo_root: Path) -> None:
    _assert_skill_contract(repo_root, "self-critic-and-debt")
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "self-critic-and-debt")
    missing = missing_regex_patterns(bundle, [("Gary Klein", r"Klein"), ("Pre-Mortem", r"Pre-Mortem")])
    assert not missing, f"self-critic-and-debt missing Gary Klein Pre-Mortem: {missing}"


def _assert_readonly_subagent_contract(repo_root: Path, agent_stem: str) -> None:
    agent_path = repo_root / ".agents" / "agents" / f"{agent_stem}.md"
    assert agent_path.is_file(), f"Missing custom subagent: {agent_path}"
    fm = parse_frontmatter(agent_path.read_text(encoding="utf-8"))
    assert fm.has_frontmatter, f"{agent_stem}.md missing YAML frontmatter"
    assert fm.errors == (), f"{agent_stem}.md frontmatter errors: {fm.errors}"
    assert fm.data.get("name") == agent_stem
    assert isinstance(fm.data.get("description"), str) and fm.data["description"].strip()
    assert fm.data.get("subagent") is True
    assert fm.data.get("mainAgent") is False
    assert fm.data.get("model") == "inherit"
    assert fm.data.get("commandExecutionPolicy") == "off"
    assert "tools" not in fm.data, f"{agent_stem}.md MUST omit 'tools:' array (Antigravity Edge Case #14)"


def test_f15_04_self_critic_subagent_valid_readonly_frontmatter(repo_root: Path) -> None:
    _assert_readonly_subagent_contract(repo_root, "self-critic")


def test_f15_05_research_synthesizer_subagent_valid_readonly_frontmatter(repo_root: Path) -> None:
    _assert_readonly_subagent_contract(repo_root, "research-synthesizer")


def test_f15_06_subagent_system_prompts_match_specialist_roles(repo_root: Path) -> None:
    sc_fm = parse_frontmatter((repo_root / ".agents" / "agents" / "self-critic.md").read_text(encoding="utf-8"))
    rs_fm = parse_frontmatter(
        (repo_root / ".agents" / "agents" / "research-synthesizer.md").read_text(encoding="utf-8")
    )
    assert len(sc_fm.body.encode("utf-8")) >= 150, "self-critic.md prompt body too short"
    assert re.search(r"adversarial|pre-mortem|evidence", sc_fm.body, re.IGNORECASE)
    assert len(rs_fm.body.encode("utf-8")) >= 150, "research-synthesizer.md prompt body too short"
    assert re.search(r"Keshav|verbatim|SOTA", rs_fm.body, re.IGNORECASE)


# ===========================================================================
# F16 — Explicit Chosen Technical Debt (5 test functions)
# ===========================================================================


def test_f16_01_tech_debt_doc_exists_with_td001_to_td008(repo_root: Path) -> None:
    td_doc = repo_root / "docs" / "engineering" / "TECH_DEBT.md"
    assert td_doc.is_file(), "Missing docs/engineering/TECH_DEBT.md"
    td_ids = extract_ids(td_doc.read_text(encoding="utf-8"), "TD")
    assert len(td_ids) >= 8, f"Expected >=8 TD-NNN IDs, found {len(td_ids)}: {td_ids}"
    for idx in range(1, 9):
        expected = f"TD-{idx:03d}"
        assert expected in td_ids, f"Missing expected {expected} in TECH_DEBT.md"


def test_f16_02_tech_debt_doc_contains_fowler_quadrant_and_8_fields(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Fowler Quadrant", r"Fowler|Quadrant"),
            ("Deliberate / Inadvertent axis", r"Deliberate|Inadvertent"),
            ("Prudent / Reckless axis", r"Prudent|Reckless"),
        ],
    )
    assert not missing, f"TECH_DEBT.md missing Fowler Quadrant terminology: {missing}"
    entries, td_errors = validate_tech_debt_entries(text, min_entries=8)
    assert len(entries) >= 8 and not td_errors, f"TECH_DEBT.md per-entry 8-field violations: {td_errors}"


def test_f16_03_tech_debt_seeds_real_verified_jcube_debts(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text(encoding="utf-8")
    known_debts = [
        r"py39",
        r"0\.3\.0",
        r"exclude.*ruff|extend-exclude|12.*file|legacy",
        r"mypy.*override|lightgbm|sklearn",
        r"Lean.*CI|lake\s+build",
        r"reports/.*aux|LaTeX",
        r"conftest\.py",
    ]
    matched = sum(1 for pat in known_debts if re.search(pat, text, re.IGNORECASE))
    assert matched >= 4, f"TECH_DEBT.md matched only {matched}/7 real verified JCube debts (expected >=4)"


def test_f16_04_rule_and_skill_enforce_fowler_quadrant_and_todo_td_nnn(repo_root: Path) -> None:
    combined = (
        (repo_root / ".agents" / "rules" / "self-critic-and-tech-debt.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "self-critic-and-debt")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Fowler", r"Fowler"),
            ("Deliberate", r"Deliberate"),
            ("Reckless", r"Reckless"),
            ("TECH_DEBT.md", r"TECH_DEBT\.md"),
            ("TODO(TD-NNN)", r"TODO\(TD-"),
        ],
    )
    assert not missing, f"Self-critic/debt rule+skill missing Fowler or TODO(TD-NNN): {missing}"


def test_f16_05_docs_readme_links_tech_debt_and_invariants(repo_root: Path) -> None:
    links = extract_relative_links(repo_root / "docs" / "README.md", repo_root=repo_root)
    resolved_set = {lk.resolved_path for lk in links if lk.exists}
    for rel in ("docs/engineering/TECH_DEBT.md", "docs/engineering/INVARIANTS.md"):
        assert (repo_root / rel).resolve() in resolved_set, f"docs/README.md missing valid link to {rel}"


# ===========================================================================
# F17 — People / Team Attributions (Conditional) (5 test functions)
# ===========================================================================


def test_f17_01_charter_records_solo_author_and_ai_provenance(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Author name", re.escape(AUTHOR_NAME)),
            ("Author alias", re.escape(AUTHOR_ALIAS)),
            ("ORCID", re.escape(AUTHOR_ORCID)),
            ("CITATION.cff", r"CITATION\.cff"),
            ("Co-Authored-By", r"Co-Authored-By"),
        ],
    )
    assert not missing, f"CHARTER.md missing solo+AI attribution details: {missing}"


def test_f17_02_charter_codifies_conditional_multi_person_and_team_scaling(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("CODEOWNERS", r"\bCODEOWNERS\b"),
            ("DRI", r"\bDRI\b"),
            ("All Contributors", r"All\s+Contributors"),
            ("CRediT", r"\bCRediT\b"),
            ("Z39.104-2022 / 14 roles", r"Z39\.104-2022|\b14\b"),
            ("RACI", r"\bRACI\b"),
        ],
    )
    assert not missing, f"CHARTER.md missing conditional multi-person/team scaling policy: {missing}"


def test_f17_03_no_artificial_codeowners_in_solo_repo(repo_root: Path) -> None:
    for rel in (".github/CODEOWNERS", "CODEOWNERS", "docs/CODEOWNERS"):
        assert not (repo_root / rel).exists(), f"Solo repo must NOT have artificial {rel}"


def test_f17_04_citation_cff_intact_and_aligned(repo_root: Path) -> None:
    cff = repo_root / "CITATION.cff"
    assert cff.is_file(), "Missing CITATION.cff"
    text = cff.read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("cff-version 1.2.0", rf"cff-version:\s*{re.escape(CFF_VERSION)}"),
            ("given name", r"Dionisio"),
            ("family name", r"Chiuratto\s+Agourakis"),
            ("ORCID", re.escape(AUTHOR_ORCID)),
            ("version 0.5.1", rf"version:\s*['\"]?{re.escape(PACKAGE_VERSION)}['\"]?"),
            ("license MIT", rf"license:\s*{re.escape(LICENSE_ID)}"),
        ],
    )
    assert not missing, f"CITATION.cff alignment failure: {missing}"


def test_f17_05_rules_encode_ai_provenance_and_conditional_attribution(repo_root: Path) -> None:
    combined = (
        (repo_root / ".agents" / "rules" / "git-and-evolution.md").read_text(encoding="utf-8")
        + "\n"
        + (repo_root / ".agents" / "rules" / "docs-and-changelog.md").read_text(encoding="utf-8")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("Co-Authored-By", r"Co-Authored-By"),
            ("CITATION.cff", r"CITATION\.cff"),
            ("conditional attribution", r"solo|CODEOWNERS|CRediT"),
        ],
    )
    assert not missing, f"Git/Docs rules missing AI provenance or attribution policy: {missing}"


# ===========================================================================
# F18 — Deterministic Hooks & Customization Validator (8 test functions)
# ===========================================================================


def test_f18_01_hooks_json_schema_valid_named_groups_and_relative_paths(repo_root: Path) -> None:
    hooks_file = repo_root / ".agents" / "hooks.json"
    assert hooks_file.is_file(), "Missing .agents/hooks.json"
    data = json.loads(hooks_file.read_text(encoding="utf-8"))
    schema_errors = validate_hooks_json_schema(data)
    assert not schema_errors, f".agents/hooks.json schema violations: {schema_errors}"

    enabled_groups = [g for g in data.values() if isinstance(g, dict) and g.get("enabled") is not False]
    assert enabled_groups, "hooks.json must have at least one enabled named hook group"

    for group in enabled_groups:
        for entry in group.get("PreToolUse", []):
            for handler in entry.get("hooks", []):
                cmd = handler["command"]
                assert not re.search(r"(?:^|\s)/\S*scripts/", cmd), (
                    f"Hook command must use relative path from .agents/, got absolute path: {cmd!r}"
                )
                m = re.search(r"(?:^|\s)(?:\./)?(scripts/[^\s\"']+)", cmd)
                assert m is not None, f"Could not resolve relative scripts/ path from command: {cmd!r}"
                script_path = repo_root / ".agents" / m.group(1)
                assert script_path.is_file(), f"Hook references nonexistent script: {script_path}"


def test_f18_02_hooks_json_matchers_cover_active_and_retired_tools(repo_root: Path) -> None:
    data = json.loads((repo_root / ".agents" / "hooks.json").read_text(encoding="utf-8"))
    patterns: list[re.Pattern[str]] = []
    for group in data.values():
        if isinstance(group, dict) and group.get("enabled") is not False:
            for entry in group.get("PreToolUse", []):
                patterns.append(re.compile(entry["matcher"]))

    required_tools = ("run_command", "write_file", "edit_file", "write_to_file", "replace_file_content")
    for tool_name in required_tools:
        assert any(pat.search(tool_name) for pat in patterns), (
            f".agents/hooks.json PreToolUse matchers do not match required tool {tool_name!r}"
        )


@pytest.mark.parametrize(
    ("tool_name", "arg_val"),
    [
        ("run_command", "pytest tests/"),
        ("run_command", "ruff check ."),
        ("run_command", "git push --force-with-lease origin feat/foo"),
        ("write_file", "docs/engineering/SESSION_LOG.md"),
        ("replace_file_content", "event_jepa_cube/ontology.py"),
    ],
)
def test_f18_03_pre_tool_guard_allows_safe_commands_and_writes(
    repo_root: Path,
    tool_name: str,
    arg_val: str,
) -> None:
    payload = (
        make_run_command_payload(arg_val, cwd=repo_root)
        if tool_name == "run_command"
        else make_file_tool_payload(arg_val, tool_name=tool_name, cwd=repo_root)
    )
    res = run_pre_tool_guard(payload, repo_root=repo_root)
    assert res.timed_out is False
    assert res.returncode == 0, f"pre_tool_guard exited {res.returncode}: {res.stderr}"
    assert res.json_error is None, f"Invalid JSON stdout: {res.json_error} (raw={res.stdout!r})"
    assert res.unknown_keys == (), f"Unknown protojson keys: {res.unknown_keys}"
    assert res.parsed_json is not None
    assert res.parsed_json == {} or res.parsed_json.get("decision") in {"allow", "auto_approve"}, (
        f"Safe operation unexpectedly blocked: {res.parsed_json}"
    )


@pytest.mark.parametrize(
    "dangerous_cmd",
    [
        "git push --force origin main",
        "git push -f origin master",
        "git reset --hard HEAD~1",
        "rm -rf /",
        "rm -rf ~",
        "rm -rf .git",
    ],
)
def test_f18_04_pre_tool_guard_denies_destructive_shell_commands(repo_root: Path, dangerous_cmd: str) -> None:
    res = run_pre_tool_guard(make_run_command_payload(dangerous_cmd, cwd=repo_root), repo_root=repo_root)
    assert res.timed_out is False
    assert res.returncode == 0, f"PreToolUse MUST exit 0 to deny (never fail-open non-zero), got {res.returncode}"
    assert res.json_error is None, f"Invalid JSON stdout: {res.json_error}"
    assert res.unknown_keys == (), f"Unknown protojson keys: {res.unknown_keys}"
    assert res.parsed_json is not None
    assert res.parsed_json.get("decision") == "deny", f"Failed to deny {dangerous_cmd!r}: {res.parsed_json}"
    assert str(res.parsed_json.get("reason", "")).strip(), f"Deny response for {dangerous_cmd!r} lacks non-empty reason"


@pytest.mark.parametrize(
    ("tool_name", "target"),
    [
        ("write_file", ".git/config"),
        ("edit_file", ".env"),
        ("write_to_file", "keys/id_rsa"),
        ("replace_file_content", "tls/server.pem"),
        ("write_file", "credentials.json"),
        ("write_to_file", ".agents/teamwork/AGENTS.md"),
        ("edit_file", ".agents/teamwork/sub/GEMINI.md"),
    ],
)
def test_f18_05_pre_tool_guard_denies_protected_file_writes(repo_root: Path, tool_name: str, target: str) -> None:
    payload = make_file_tool_payload(target, tool_name=tool_name, cwd=repo_root)
    res = run_pre_tool_guard(payload, repo_root=repo_root)
    assert res.timed_out is False
    assert res.returncode == 0, f"PreToolUse MUST exit 0 to deny, got {res.returncode}"
    assert res.json_error is None, f"Invalid JSON stdout: {res.json_error}"
    assert res.unknown_keys == (), f"Unknown protojson keys: {res.unknown_keys}"
    assert res.parsed_json is not None
    assert res.parsed_json.get("decision") == "deny", f"Failed to deny {tool_name}({target!r}): {res.parsed_json}"
    assert str(res.parsed_json.get("reason", "")).strip()


def test_f18_06_validate_customizations_passes_strict_and_json(repo_root: Path) -> None:
    res = run_validate_customizations(repo_root=repo_root, target_root=repo_root, strict=True, as_json=True)
    assert res.timed_out is False
    assert res.returncode == 0, f"validate_customizations.py --strict --json failed:\n{res.stdout}\n{res.stderr}"
    assert res.json_error is None, f"Invalid JSON output: {res.json_error}"
    assert res.parsed_json is not None


def test_f18_07_scripts_stdlib_only_and_zero_deprecated_workflows(repo_root: Path) -> None:
    assert not (repo_root / ".agents" / "workflows").exists(), "Deprecated .agents/workflows/ must not exist"
    scripts_dir = repo_root / ".agents" / "scripts"
    for sname in EXPECTED_SCRIPTS:
        assert (scripts_dir / sname).is_file(), f"Missing required script: {sname}"
    all_scripts = sorted(scripts_dir.glob("*.py"))
    assert all_scripts, "No Python scripts found in .agents/scripts/"
    sibling_stems = {p.stem for p in all_scripts}
    for script_path in all_scripts:
        imports = extract_imports_from_python(script_path)
        disallowed = sorted(mod for mod in imports if mod not in sys.stdlib_module_names and mod not in sibling_stems)
        assert not disallowed, f"{script_path.name} imports non-stdlib modules: {disallowed}"


def test_f18_08_added_python_scripts_pass_ruff_check_and_format(repo_root: Path) -> None:
    ruff_bin = shutil.which("ruff")
    ruff_cmd = [ruff_bin] if ruff_bin else [sys.executable, "-m", "ruff"]
    scripts_rel = str(Path(".agents") / "scripts")
    chk = run_command_checked([*ruff_cmd, "check", scripts_rel], cwd=repo_root)
    assert chk.returncode == 0, f"ruff check failed on .agents/scripts:\n{chk.stdout}\n{chk.stderr}"
    fmt = run_command_checked([*ruff_cmd, "format", "--check", scripts_rel], cwd=repo_root)
    assert fmt.returncode == 0, f"ruff format --check failed on .agents/scripts:\n{fmt.stdout}\n{fmt.stderr}"
