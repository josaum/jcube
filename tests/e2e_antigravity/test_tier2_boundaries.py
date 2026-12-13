"""Tier 2 — Boundary, Edge-Case & Negative Mutation Tests (F01–F18, 160 cases)."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
import tomllib

from tests.e2e_antigravity.helpers import (
    AGENTS_MD_MAX_BYTES,
    AUTHOR_NAME,
    AUTHOR_ORCID,
    CFF_VERSION,
    COGNITIVE_BIAS_PATTERNS,
    EXPECTED_SCRIPTS,
    ISO_DATE_RE,
    LICENSE_ID,
    NEGATIVE_TRIGGER_RE,
    PACKAGE_NAME,
    SKILL_DESCRIPTION_MAX_CHARS,
    SKILL_MAX_BYTES,
    SKILL_MAX_LINES,
    TECH_DEBT_FIELD_PATTERNS,
    clone_repo_for_mutation,
    extract_defined_ids,
    extract_ids,
    extract_imports_from_python,
    extract_relative_links,
    find_invalid_changelog_headings,
    get_repo_root,
    glob_matches_path,
    make_file_tool_payload,
    make_pre_tool_payload,
    make_run_command_payload,
    missing_regex_patterns,
    mutate_frontmatter_key,
    mutate_inject_frontmatter_key,
    mutate_strip_markdown_field,
    parse_frontmatter,
    read_skill_bundle_text,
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


@pytest.fixture(scope="module")
def verified_clean_baseline(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Verify an unmutated clone passes strict validation so mutation failures prove genuine detection."""
    clean_dir = clone_repo_for_mutation(repo_root, tmp_path_factory.mktemp("tier2_clean_baseline"))
    res = run_validate_customizations(repo_root=repo_root, target_root=clean_dir, strict=True, as_json=False)
    assert res.returncode == 0, f"Unmutated baseline clone failed validator:\n{res.stdout}\n{res.stderr}"
    return clean_dir


@pytest.fixture()
def mutated_repo(repo_root: Path, verified_clean_baseline: Path, tmp_path: Path) -> Path:
    """Provide a fast isolated per-test mutable copy under tmp_path."""
    _ = verified_clean_baseline
    return clone_repo_for_mutation(repo_root, tmp_path / "repo")


def _assert_validator_rejects(repo_root: Path, mutated: Path, context: str) -> None:
    res = run_validate_customizations(repo_root=repo_root, target_root=mutated, strict=True, as_json=False)
    combined = (res.stdout + res.stderr).strip()
    assert res.returncode != 0, f"Validator failed to reject {context} (exited 0). Output: {combined!r}"
    assert combined, f"Validator rejected {context} with empty diagnostic output"


def _pad_to_bytes(text: str, target_bytes: int) -> str:
    current = len(text.encode("utf-8"))
    if current >= target_bytes:
        return text
    needed = target_bytes - current
    chunk = "# " + ("x" * 78) + "\n"
    repeats = (needed // len(chunk)) + 2
    return text + "\n" + (chunk * repeats)


def _strip_frontmatter(text: str) -> str:
    fm = parse_frontmatter(text)
    return fm.body.lstrip("\n")


# ===========================================================================
# F01 — Core Discovery, Rules Schema & .gitignore Isolation (18 cases)
# ===========================================================================


@pytest.mark.parametrize("bad_trigger", ["alwaysOn", "modelDecision"])
def test_f01_reject_camelcase_trigger(repo_root: Path, mutated_repo: Path, bad_trigger: str) -> None:
    rule = mutated_repo / ".agents" / "rules" / "invariants-and-architecture.md"
    rule.write_text(
        mutate_frontmatter_key(rule.read_text(encoding="utf-8"), "trigger", f"trigger: {bad_trigger}"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, f"camelCase trigger={bad_trigger}")


def test_f01_reject_manual_trigger(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "git-and-evolution.md"
    rule.write_text(
        mutate_frontmatter_key(rule.read_text(encoding="utf-8"), "trigger", "trigger: manual"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "trigger: manual")


def test_f01_reject_unquoted_wildcard_glob(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "python-standards.md"
    rule.write_text(
        mutate_frontmatter_key(rule.read_text(encoding="utf-8"), "globs", "globs: *.py"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "unquoted wildcard glob: *.py")


def test_f01_reject_yaml_list_globs(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "python-standards.md"
    rule.write_text(
        mutate_frontmatter_key(rule.read_text(encoding="utf-8"), "globs", 'globs: ["*.py", "**/*.py"]'),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "YAML list globs")


def test_f01_reject_missing_rule_frontmatter(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "python-standards.md"
    rule.write_text(_strip_frontmatter(rule.read_text(encoding="utf-8")), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "rule without YAML frontmatter")


def test_f01_reject_empty_rule_description(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "git-and-evolution.md"
    rule.write_text(
        mutate_frontmatter_key(rule.read_text(encoding="utf-8"), "description", 'description: ""'),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "empty rule description")


def test_f01_reject_nested_rules_subdirectory(repo_root: Path, mutated_repo: Path) -> None:
    nested = mutated_repo / ".agents" / "rules" / "sub" / "foo.md"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text('---\ntrigger: model_decision\ndescription: "Nested rule"\n---\n\n# Nested\n', encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "nested subdirectory under .agents/rules/")


@pytest.mark.parametrize("target_bytes", [8_500, 24_500])
def test_f01_reject_agents_md_over_byte_cap(repo_root: Path, mutated_repo: Path, target_bytes: int) -> None:
    agents_md = mutated_repo / "AGENTS.md"
    agents_md.write_text(_pad_to_bytes(agents_md.read_text(encoding="utf-8"), target_bytes), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f"AGENTS.md padded to {target_bytes} B")


@pytest.mark.parametrize("target_bytes", [16_500, 24_500])
def test_f01_reject_rule_over_byte_cap(repo_root: Path, mutated_repo: Path, target_bytes: int) -> None:
    rule = mutated_repo / ".agents" / "rules" / "python-standards.md"
    rule.write_text(_pad_to_bytes(rule.read_text(encoding="utf-8"), target_bytes), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f"rule padded to {target_bytes} B")


@pytest.mark.parametrize(
    ("count", "each_bytes"),
    [
        pytest.param(2, 12_000, id="bytes_24000"),
        pytest.param(6, 15_000, id="tokens_22500"),
    ],
)
def test_f01_reject_aggregate_always_on_budget(
    repo_root: Path,
    mutated_repo: Path,
    count: int,
    each_bytes: int,
) -> None:
    rules_dir = mutated_repo / ".agents" / "rules"
    for idx in range(count):
        header = f'---\ntrigger: always_on\ndescription: "Synthetic always-on rule {idx}"\n---\n\n# Rule {idx}\n'
        payload = _pad_to_bytes(header, each_bytes)
        assert len(payload.encode("utf-8")) < 16_000, "Each synthetic rule must stay under per-file cap"
        (rules_dir / f"synth-always-on-{idx}.md").write_text(payload, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f"aggregate always_on budget ({count}x{each_bytes} B)")


@pytest.mark.parametrize("filename", ["AGENTS.md", "GEMINI.md"])
def test_f01_reject_teamwork_rule_files(repo_root: Path, mutated_repo: Path, filename: str) -> None:
    real_teamwork = repo_root / ".agents" / "teamwork"
    if real_teamwork.is_dir():
        real_hits = [p for p in real_teamwork.rglob("*") if p.is_file() and p.name.upper() == filename.upper()]
        assert not real_hits, f"Live repo has forbidden {filename} inside .agents/teamwork/: {real_hits}"
    poison = mutated_repo / ".agents" / "teamwork" / filename
    poison.parent.mkdir(parents=True, exist_ok=True)
    poison.write_text("# Poisoned rule inside teamwork\n", encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f".agents/teamwork/{filename}")


@pytest.mark.parametrize("mode", ["missing_teamwork_ignore", "ignores_all_agents"])
def test_f01_reject_gitignore_misconfiguration(repo_root: Path, mutated_repo: Path, mode: str) -> None:
    gi = mutated_repo / ".gitignore"
    lines = gi.read_text(encoding="utf-8").splitlines()
    if mode == "missing_teamwork_ignore":
        filtered = [ln for ln in lines if ".agents/teamwork" not in ln]
        gi.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    else:
        lines.append(".agents/")
        gi.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f".gitignore {mode}")


# ===========================================================================
# F02 — Testing Best Practices (6 cases)
# ===========================================================================


def test_f02_testing_rule_forbids_untracked_skips_and_coverage_theater(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("F.I.R.S.T.", r"F\.I\.R\.S\.T|\bFIRST\b"),
            ("AAA / Given-When-Then", r"\bAAA\b|Arrange.*Act.*Assert|Given.*When.*Then"),
            ("regression tests", r"regression"),
            ("PBT", r"hypothesis|proptest|property[- ]based"),
            ("mutation testing", r"mutation|mutmut|cargo-mutants"),
            ("JCUBE_REQUIRE_NATIVE=1", r"JCUBE_REQUIRE_NATIVE=1"),
            ("TD-NNN skip tracking", r"TD-\d+|TD-NNN"),
        ],
    )
    assert not missing, f"testing-standards.md missing required enforcement policies: {missing}"


def test_f02_testing_rule_globs_match_python_and_rust_targets(repo_root: Path) -> None:
    test_fm = parse_frontmatter((repo_root / ".agents" / "rules" / "testing-standards.md").read_text(encoding="utf-8"))
    ok, err = validate_globs_field(test_fm)
    assert ok, err
    test_globs = str(test_fm.data["globs"])
    assert glob_matches_path(test_globs, "tests/test_sample.py")
    assert glob_matches_path(test_globs, "tests/e2e_antigravity/test_tier2_boundaries.py")

    py_fm = parse_frontmatter((repo_root / ".agents" / "rules" / "python-standards.md").read_text(encoding="utf-8"))
    ok_py, err_py = validate_globs_field(py_fm)
    assert ok_py, err_py
    assert glob_matches_path(str(py_fm.data["globs"]), "event_jepa_cube/core.py")

    rs_fm = parse_frontmatter(
        (repo_root / ".agents" / "rules" / "rust-and-lean-standards.md").read_text(encoding="utf-8")
    )
    ok_rs, err_rs = validate_globs_field(rs_fm)
    assert ok_rs, err_rs
    assert glob_matches_path(str(rs_fm.data["globs"]), "rust/src/lib.rs")


def test_f02_reject_glob_rule_missing_globs_field(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "testing-standards.md"
    rule.write_text(mutate_frontmatter_key(rule.read_text(encoding="utf-8"), "globs", None), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "trigger: glob rule missing globs field")


def test_f02_reject_testing_skill_over_line_cap(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "test-and-git-hygiene" / "SKILL.md"
    base = skill.read_text(encoding="utf-8")
    extra_lines = "\n".join(f"- line {i}" for i in range(410))
    padded = base + "\n" + extra_lines + "\n"
    assert len(padded.splitlines()) >= 400
    assert len(padded.encode("utf-8")) < SKILL_MAX_BYTES, "Isolate line cap from byte cap"
    skill.write_text(padded, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "SKILL.md exceeding 400 lines")


def test_f02_reject_testing_skill_over_byte_cap(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "test-and-git-hygiene" / "SKILL.md"
    base = skill.read_text(encoding="utf-8")
    skill.write_text(_pad_to_bytes(base, 24_500), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "SKILL.md exceeding 24,000 B hard cap")


def test_f02_no_untracked_skip_or_xfail_in_agent_scripts(repo_root: Path) -> None:
    scripts_dir = repo_root / ".agents" / "scripts"
    skip_re = re.compile(r"(@pytest\.mark\.skip|unittest\.skip|pytest\.skip\s*\()")
    offenders: list[str] = []
    for py_file in sorted(scripts_dir.glob("*.py")):
        for line_no, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if skip_re.search(line) and not re.search(r"TD-\d+", line):
                offenders.append(f"{py_file.name}:{line_no}: {line.strip()}")
    assert not offenders, f"Untracked skip markers in .agents/scripts/: {offenders}"


# ===========================================================================
# F03 — Git Usage (commit_msg_check.py, .githooks/commit-msg) (17 cases)
# ===========================================================================


def test_f03_commit_msg_rejects_missing_type(repo_root: Path) -> None:
    res = run_commit_msg_check("add new rust graph kernel\n", repo_root=repo_root)
    assert res.returncode != 0 and (res.stdout + res.stderr).strip()


@pytest.mark.parametrize(
    "bad_msg", ["Feat(rust): add graph kernel\n", "FIX: resolve arrow crash\n"], ids=["Feat", "FIX"]
)
def test_f03_commit_msg_rejects_uppercase_type(repo_root: Path, bad_msg: str) -> None:
    res = run_commit_msg_check(bad_msg, repo_root=repo_root)
    assert res.returncode != 0 and (res.stdout + res.stderr).strip()


@pytest.mark.parametrize("bad_msg", ["wip: partial refactor\n"], ids=["wip"])
def test_f03_commit_msg_rejects_unknown_type(repo_root: Path, bad_msg: str) -> None:
    res = run_commit_msg_check(bad_msg, repo_root=repo_root)
    assert res.returncode != 0 and (res.stdout + res.stderr).strip()


def test_f03_commit_msg_rejects_subject_over_72_chars(repo_root: Path) -> None:
    res = run_commit_msg_check("feat: " + ("a" * 75) + "\n", repo_root=repo_root)
    assert res.returncode != 0 and (res.stdout + res.stderr).strip()


@pytest.mark.parametrize("bad_msg", ["feat:\n", "fix(core):    \n"], ids=["colon_only", "spaces_only"])
def test_f03_commit_msg_rejects_empty_description(repo_root: Path, bad_msg: str) -> None:
    res = run_commit_msg_check(bad_msg, repo_root=repo_root)
    assert res.returncode != 0 and (res.stdout + res.stderr).strip()


@pytest.mark.parametrize(
    "bad_msg",
    [
        pytest.param("feat(RUST): add kernel\n", id="uppercase"),
        pytest.param("feat(rust core): add kernel\n", id="spaces"),
        pytest.param("feat(): add kernel\n", id="empty_parens"),
    ],
)
def test_f03_commit_msg_rejects_invalid_scope(repo_root: Path, bad_msg: str) -> None:
    res = run_commit_msg_check(bad_msg, repo_root=repo_root)
    assert res.returncode != 0 and (res.stdout + res.stderr).strip()


def test_f03_commit_msg_rejects_comment_only_or_empty(repo_root: Path) -> None:
    res = run_commit_msg_check("# git comment line\n# another comment\n", repo_root=repo_root)
    assert res.returncode != 0 and (res.stdout + res.stderr).strip()


@pytest.mark.parametrize(
    "valid_msg",
    [
        pytest.param("feat(rust): add keyed graph trainer\n", id="feat_scoped"),
        pytest.param("fix!: drop deprecated py39 compatibility shim\n", id="fix_breaking"),
    ],
)
def test_f03_commit_msg_accepts_valid(repo_root: Path, valid_msg: str) -> None:
    res = run_commit_msg_check(valid_msg, repo_root=repo_root)
    assert res.returncode == 0, f"Rejected valid commit {valid_msg!r}: {res.stdout}{res.stderr}"


@pytest.mark.parametrize(
    "auto_msg",
    [
        pytest.param("Merge pull request #42 from josaum/feat/hooks\n", id="merge_pr"),
        pytest.param('Revert "feat(rust): add keyed graph trainer"\n', id="revert"),
    ],
)
def test_f03_commit_msg_accepts_auto_messages(repo_root: Path, auto_msg: str) -> None:
    res = run_commit_msg_check(auto_msg, repo_root=repo_root)
    assert res.returncode == 0, f"Rejected git auto-message {auto_msg!r}: {res.stdout}{res.stderr}"


def test_f03_commit_msg_stdin_mode_accept_and_reject(repo_root: Path) -> None:
    ok_res = run_commit_msg_check("docs(adr): add 0000 decision\n", repo_root=repo_root, use_stdin=True)
    assert ok_res.returncode == 0
    bad_res = run_commit_msg_check("bad subject\n", repo_root=repo_root, use_stdin=True)
    assert bad_res.returncode != 0


def test_f03_githook_commit_msg_executable_and_enforces(repo_root: Path) -> None:
    hook = repo_root / ".githooks" / "commit-msg"
    assert hook.is_file() and os.access(hook, os.X_OK)
    assert run_githook_commit_msg("feat(core): enforce hooks\n", repo_root=repo_root).returncode == 0
    assert run_githook_commit_msg("bad commit message\n", repo_root=repo_root).returncode != 0


# ===========================================================================
# F04 — Project Organization: Logic Files & Folders (5 cases)
# ===========================================================================


def test_f04_no_dumping_ground_modules_in_new_trees(repo_root: Path) -> None:
    forbidden = {"utils", "utils.py", "helpers", "helpers.py", "misc", "misc.py", "common", "common.py"}
    offenders: list[str] = []
    for base in (repo_root / ".agents", repo_root / "docs" / "engineering"):
        if not base.is_dir():
            continue
        for item in base.rglob("*"):
            rel = item.relative_to(repo_root)
            if "teamwork" in rel.parts:
                continue
            if item.name.lower() in forbidden:
                offenders.append(str(rel))
    assert not offenders, f"Forbidden dumping-ground files/dirs found: {offenders}"


def test_f04_claude_md_reconciled_no_stale_torch_extra_or_ci_job(repo_root: Path) -> None:
    text = (repo_root / "CLAUDE.md").read_text(encoding="utf-8")
    assert not re.search(r"pip\s+install[^\n]*\[[^\]]*torch", text, re.IGNORECASE), (
        "CLAUDE.md still contains stale torch extra"
    )
    stale_lines = [
        ln
        for ln in text.splitlines()
        if "test-torch" in ln and not re.search(r"legacy|replac|renam|retir|former|removed|not\b|no\s+longer", ln, re.I)
    ]
    assert not stale_lines, f"CLAUDE.md still cites obsolete test-torch CI job: {stale_lines}"


def test_f04_contributing_md_reconciled_no_stale_test_torch_job(repo_root: Path) -> None:
    text = (repo_root / "CONTRIBUTING.md").read_text(encoding="utf-8")
    stale_lines = [
        ln
        for ln in text.splitlines()
        if "test-torch" in ln and not re.search(r"legacy|replac|renam|retir|former|removed|not\b|no\s+longer", ln, re.I)
    ]
    assert not stale_lines, f"CONTRIBUTING.md still cites obsolete test-torch CI job: {stale_lines}"


def test_f04_reject_deprecated_agents_workflows_directory(repo_root: Path, mutated_repo: Path) -> None:
    assert not (repo_root / ".agents" / "workflows").exists(), "Live repo must NOT contain .agents/workflows/"
    wf = mutated_repo / ".agents" / "workflows" / "legacy.md"
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("# Deprecated legacy workflow\n", encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "deprecated .agents/workflows/legacy.md")


def test_f04_docs_readme_zero_broken_relative_links(repo_root: Path) -> None:
    links = extract_relative_links(repo_root / "docs" / "README.md", repo_root=repo_root)
    assert links, "docs/README.md must contain relative links"
    broken = [f"L{lk.line_number}: {lk.raw_target}" for lk in links if not lk.exists]
    assert not broken, f"docs/README.md has broken relative links: {broken}"


# ===========================================================================
# F05 — Timeline, Schedule, Session Deliverables & Lessons Learned (5 cases)
# ===========================================================================


def test_f05_session_log_contains_five_mandatory_fields(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "SESSION_LOG.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Goal", r"\bGoal\b"),
            ("Deliverables", r"\bDeliverables?\b"),
            ("Decisions", r"\bDecisions?\b"),
            ("Verification", r"\bVerification\b"),
            ("Next Step / Blockers", r"\bNext\b|\bBlocker"),
        ],
    )
    assert not missing, f"SESSION_LOG.md missing mandatory fields: {missing}"


def test_f05_lessons_learned_blameless_and_guardrail_graduation(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "LESSONS_LEARNED.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("blameless / systemic", r"blameless|systemic"),
            ("rules/hooks/tests graduation", r"rule|hook|test"),
            ("graduation concept", r"graduat|convert|codif|enforc"),
        ],
    )
    assert not missing, f"LESSONS_LEARNED.md missing blameless/graduation concepts: {missing}"


def test_f05_reject_skill_folder_name_mismatch(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "session-and-milestone-ops" / "SKILL.md"
    skill.write_text(
        mutate_frontmatter_key(skill.read_text(encoding="utf-8"), "name", "name: wrong-skill-name"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "skill folder/name mismatch")


def test_f05_reject_skill_broken_relative_link(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "session-and-milestone-ops" / "SKILL.md"
    skill.write_text(
        skill.read_text(encoding="utf-8") + "\nSee [Broken](references/nonexistent-postmortem.md).\n",
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "broken relative link in SKILL.md")


def test_f05_session_skill_within_size_caps_and_links_valid(repo_root: Path) -> None:
    skill = repo_root / ".agents" / "skills" / "session-and-milestone-ops" / "SKILL.md"
    raw = skill.read_bytes()
    text = raw.decode("utf-8")
    assert len(text.splitlines()) < SKILL_MAX_LINES
    assert len(raw) < SKILL_MAX_BYTES
    links = extract_relative_links(skill, repo_root=repo_root)
    assert links, "session-and-milestone-ops/SKILL.md should link references/"
    for lk in links:
        assert lk.exists and lk.resolved_path.stat().st_size > 0, f"Invalid/empty target {lk.raw_target}"


# ===========================================================================
# F06 — Major Milestones (5 cases)
# ===========================================================================


def test_f06_roadmap_milestones_have_binary_dod_and_non_goals(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Objective", r"Objective|Goal"),
            ("Non-Goals", r"Non-Goals?"),
            ("Dependencies/Risks", r"Dependenc|Risk"),
            ("DoD / Exit Criteria", r"Definition\s+of\s+Done|Exit\s+Criteria|\bDoD\b"),
        ],
    )
    assert not missing, f"ROADMAP_AND_MILESTONES.md missing milestone charter fields: {missing}"


def test_f06_roadmap_grounds_real_jcube_versions(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    assert "v0.5.1" in text, "ROADMAP_AND_MILESTONES.md must cite real release v0.5.1"
    assert re.search(r"v0\.6(\.0)?|v1\.0", text), "ROADMAP_AND_MILESTONES.md must specify upcoming v0.6+/v1.0"


def test_f06_roadmap_includes_release_readiness_gate(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("Release Readiness Gate", r"Release\s+Readiness|Readiness\s+Gate"),
            ("invariants / tests", r"invariant|test"),
            ("CHANGELOG.md", r"CHANGELOG"),
            ("TECH_DEBT.md", r"TECH_DEBT"),
        ],
    )
    assert not missing, f"ROADMAP_AND_MILESTONES.md missing Release Readiness Gate items: {missing}"


def test_f06_reject_skill_non_kebab_case_name(repo_root: Path, mutated_repo: Path) -> None:
    bad_dir = mutated_repo / ".agents" / "skills" / "Bad_SkillName"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "SKILL.md").write_text(
        '---\nname: Bad_SkillName\ndescription: "Invalid camel/snake name. Do not use."\n---\n\n# Bad\n',
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "non-kebab-case skill name Bad_SkillName")


def test_f06_reject_skill_description_over_1024_chars(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "session-and-milestone-ops" / "SKILL.md"
    long_desc = ("Detailed description " * 55) + "Do not use for code edits."
    assert len(long_desc) > SKILL_DESCRIPTION_MAX_CHARS
    skill.write_text(
        mutate_frontmatter_key(skill.read_text(encoding="utf-8"), "description", f'description: "{long_desc}"'),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "skill description > 1024 chars")


# ===========================================================================
# F07 — Ideas, Hypotheses, Curiosities & Discoveries (6 cases)
# ===========================================================================


def test_f07_hypotheses_doc_has_falsifiable_hyp_ids_and_negative_results(repo_root: Path) -> None:
    text = (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text(encoding="utf-8")
    assert len(extract_ids(text, "HYP")) >= 1
    missing = missing_regex_patterns(
        text,
        [
            ("falsifiable structure", r"We\s+believe|falsif|verdict"),
            ("Negative Results", r"Negative\s+Results"),
        ],
    )
    assert not missing, f"HYPOTHESES_AND_DISCOVERIES.md missing: {missing}"


def test_f07_hypotheses_doc_zero_duplicate_hyp_ids(repo_root: Path) -> None:
    text = (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text(encoding="utf-8")
    defined = extract_defined_ids(text, "HYP")
    assert len(defined) == len(set(defined)), f"Duplicate HYP-NNN definitions found: {defined}"


def test_f07_reject_hypotheses_doc_missing_hyp_ids(repo_root: Path, mutated_repo: Path) -> None:
    doc = mutated_repo / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md"
    doc.write_text(re.sub(r"\bHYP-\d{3}\b", "IDEA-000", doc.read_text(encoding="utf-8")), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "HYPOTHESES_AND_DISCOVERIES.md without HYP-NNN IDs")


def test_f07_reject_hypotheses_doc_missing_negative_results(repo_root: Path, mutated_repo: Path) -> None:
    doc = mutated_repo / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md"
    text = doc.read_text(encoding="utf-8")
    stripped = re.sub(r"(?is)^##+\s*Negative\s+Results.*?(?=^##\s|\Z)", "", text, flags=re.MULTILINE)
    stripped = re.sub(r"(?i)negative\s+results?", "observations", stripped)
    doc.write_text(stripped, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "HYPOTHESES_AND_DISCOVERIES.md missing Negative Results")


def test_f07_reject_hypotheses_doc_missing_falsification_criteria(repo_root: Path, mutated_repo: Path) -> None:
    doc = mutated_repo / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md"
    doc.write_text(
        "# Lab Notebook\n\n### HYP-001 — Vague Idea\n- Note: Try something cool.\n\n## Negative Results\n- None.\n",
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "HYPOTHESES_AND_DISCOVERIES.md missing falsification criteria")


def test_f07_reject_skill_missing_negative_trigger(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "hypothesis-and-discovery" / "SKILL.md"
    skill.write_text(
        mutate_frontmatter_key(
            skill.read_text(encoding="utf-8"),
            "description",
            'description: "Logs engineering hypotheses and timeboxed spikes for JCube."',
        ),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "skill description missing negative trigger")


# ===========================================================================
# F08 — Research on State-of-the-Art (SOTA) Papers (5 cases)
# ===========================================================================


def test_f08_sota_literature_integrates_sota_2026_and_keshav_protocol(repo_root: Path) -> None:
    text = (repo_root / "docs" / "research" / "SOTA_LITERATURE.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("SOTA_2026.md", r"SOTA_2026\.md"),
            ("Keshav 3-Pass / Five Cs", r"Keshav|(?:Five|5)\s+Cs"),
            ("verbatim reading", r"verbatim"),
            ("BibTeX / DOI", r"BibTeX|\bDOI\b|\.bib"),
        ],
    )
    assert not missing, f"SOTA_LITERATURE.md missing: {missing}"


def test_f08_existing_sota_2026_preserved_intact(repo_root: Path) -> None:
    sota_2026 = repo_root / "docs" / "SOTA_2026.md"
    assert sota_2026.is_file() and sota_2026.stat().st_size > 0


def test_f08_reject_sota_skill_broken_reference_link(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "sota-paper-research" / "SKILL.md"
    skill.write_text(
        skill.read_text(encoding="utf-8") + "\nSee [Bad](references/missing-critique-card.md).\n",
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "broken reference link in sota-paper-research")


def test_f08_reject_research_agent_with_tools_array(repo_root: Path, mutated_repo: Path) -> None:
    agent = mutated_repo / ".agents" / "agents" / "research-synthesizer.md"
    agent.write_text(
        mutate_inject_frontmatter_key(agent.read_text(encoding="utf-8"), "tools: [read_file, view_file]"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "research-synthesizer.md with tools array")


def test_f08_reject_research_agent_with_non_off_command_policy(repo_root: Path, mutated_repo: Path) -> None:
    agent = mutated_repo / ".agents" / "agents" / "research-synthesizer.md"
    agent.write_text(
        mutate_frontmatter_key(
            agent.read_text(encoding="utf-8"), "commandExecutionPolicy", 'commandExecutionPolicy: "auto"'
        ),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "research-synthesizer.md commandExecutionPolicy=auto")


# ===========================================================================
# F09 — Smart Problem Structuring Methods (5 cases)
# ===========================================================================


def test_f09_problem_structuring_skill_covers_cynefin_scqa_mece_rfc_rca(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-structuring")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Cynefin", r"Cynefin"),
            ("SCQA", r"\bSCQA\b"),
            ("MECE Issue Trees", r"\bMECE\b.*Issue\s+Tree|Issue\s+Tree"),
            ("RFC 2119 + Non-Goals + Alternatives", r"RFC\s*2119"),
            ("Non-Goals", r"Non-Goals?"),
            ("Alternatives", r"Alternatives?"),
            ("5 Whys + Fishbone/Fault Tree", r"(5|Five)\s+Whys"),
            ("Fishbone / Fault Tree", r"Fishbone|Ishikawa|Fault\s+Tree"),
        ],
    )
    assert not missing, f"swe-problem-structuring missing structuring methods: {missing}"


def test_f09_reject_problem_structuring_skill_name_mismatch(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "swe-problem-structuring" / "SKILL.md"
    skill.write_text(
        mutate_frontmatter_key(skill.read_text(encoding="utf-8"), "name", "name: problem-structuring"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "swe-problem-structuring name mismatch")


def test_f09_reject_problem_structuring_skill_over_400_lines(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "swe-problem-structuring" / "SKILL.md"
    padded = skill.read_text(encoding="utf-8") + "\n" + "\n".join(f"- step {i}" for i in range(410)) + "\n"
    skill.write_text(padded, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "swe-problem-structuring > 400 lines")


def test_f09_reject_problem_solving_rule_camelcase_trigger(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "problem-solving-and-research.md"
    rule.write_text(
        mutate_frontmatter_key(rule.read_text(encoding="utf-8"), "trigger", "trigger: modelDecision"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "problem-solving-and-research.md camelCase trigger")


def test_f09_problem_structuring_skill_all_relative_links_resolve(repo_root: Path) -> None:
    skill = repo_root / ".agents" / "skills" / "swe-problem-structuring" / "SKILL.md"
    links = extract_relative_links(skill, repo_root=repo_root)
    assert links, "swe-problem-structuring/SKILL.md should link references/"
    for lk in links:
        assert lk.exists and lk.resolved_path.stat().st_size > 0, f"Broken/empty link: {lk.raw_target}"


# ===========================================================================
# F10 — Problem Solving Methods (5 cases)
# ===========================================================================


def test_f10_problem_solving_skill_covers_polya_scientific_debugging_inversion(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "swe-problem-solving")
    missing = missing_regex_patterns(
        bundle,
        [
            ("Polya 4 steps", r"P[óo]lya"),
            ("Scientific Debugging", r"Scientific\s+Debugging"),
            ("MRE", r"Minimal\s+Reproducible\s+Example|\bMRE\b"),
            ("git bisect / Delta Debugging", r"git\s+bisect|Delta\s+Debugging"),
            ("Inversion", r"\bInversion\b"),
            ("Steelmanning", r"Steelman"),
            ("Walking Skeleton / Tracer Bullets", r"Walking\s+Skeleton|Tracer\s+Bullet"),
        ],
    )
    assert not missing, f"swe-problem-solving missing problem-solving methods: {missing}"


def test_f10_reject_problem_solving_skill_missing_description(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "swe-problem-solving" / "SKILL.md"
    skill.write_text(mutate_frontmatter_key(skill.read_text(encoding="utf-8"), "description", None), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "swe-problem-solving missing description")


def test_f10_reject_problem_solving_skill_over_20000_bytes_under_400_lines(repo_root: Path, mutated_repo: Path) -> None:
    skill = mutated_repo / ".agents" / "skills" / "swe-problem-solving" / "SKILL.md"
    base = skill.read_text(encoding="utf-8")
    long_lines = "\n".join("word " * 145 for _ in range(30))
    padded = base + "\n" + long_lines + "\n"
    assert len(padded.splitlines()) < SKILL_MAX_LINES, "Must stay under 400 lines to isolate byte cap"
    assert len(padded.encode("utf-8")) > SKILL_MAX_BYTES, "Must exceed 20,000 B byte cap"
    skill.write_text(padded, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "SKILL.md > 20,000 B under 400 lines")


def test_f10_reject_skill_name_over_64_chars(repo_root: Path, mutated_repo: Path) -> None:
    long_name = "a" * 32 + "-" + "b" * 32  # 65 chars
    assert len(long_name) == 65
    bad_dir = mutated_repo / ".agents" / "skills" / long_name
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "SKILL.md").write_text(
        f'---\nname: {long_name}\ndescription: "Too long skill name. Do not use."\n---\n\n# Too Long\n',
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "65-char skill name (> 64 char cap)")


def test_f10_problem_solving_skill_description_and_negative_trigger_valid(repo_root: Path) -> None:
    fm = parse_frontmatter(
        (repo_root / ".agents" / "skills" / "swe-problem-solving" / "SKILL.md").read_text(encoding="utf-8")
    )
    desc = str(fm.data.get("description", ""))
    assert 1 <= len(desc.strip()) <= SKILL_DESCRIPTION_MAX_CHARS
    assert NEGATIVE_TRIGGER_RE.search(desc), f"Missing negative trigger in description: {desc!r}"


# ===========================================================================
# F11 — Clear Project Title, Vision, Description & Non-Goals (5 cases)
# ===========================================================================


def test_f11_charter_contains_four_canonical_identity_elements(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("JCube / event-jepa-cube", r"JCube|event-jepa-cube"),
            ("Vision", r"\bVision\b"),
            ("Description", r"\bDescription\b"),
            ("Non-Goals", r"Non-Goals?"),
        ],
    )
    assert not missing, f"CHARTER.md missing canonical identity elements: {missing}"


def test_f11_identity_metadata_no_split_brain_drift(repo_root: Path) -> None:
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == PACKAGE_NAME
    for rel in ("docs/engineering/CHARTER.md", "AGENTS.md", "README.md"):
        text = (repo_root / rel).read_text(encoding="utf-8")
        assert re.search(r"JCube|event-jepa-cube", text), f"{rel} missing project identity"
        assert LICENSE_ID in text, f"{rel} missing MIT license"
        assert AUTHOR_NAME in text, f"{rel} missing solo author {AUTHOR_NAME}"


def test_f11_agents_md_plain_markdown_and_verified_commands(repo_root: Path) -> None:
    raw = (repo_root / "AGENTS.md").read_bytes()
    assert len(raw) <= AGENTS_MD_MAX_BYTES
    text = raw.decode("utf-8")
    fm = parse_frontmatter(text)
    assert "trigger" not in fm.data
    missing = missing_regex_patterns(
        text,
        [
            ("ruff", r"\bruff\b"),
            ("mypy", r"\bmypy\b"),
            ("cargo", r"\bcargo\b"),
            ("JCUBE_REQUIRE_NATIVE=1", r"JCUBE_REQUIRE_NATIVE=1"),
        ],
    )
    assert not missing, f"AGENTS.md missing verified commands: {missing}"


def test_f11_reject_missing_agents_md(repo_root: Path, mutated_repo: Path) -> None:
    (mutated_repo / "AGENTS.md").unlink()
    _assert_validator_rejects(repo_root, mutated_repo, "deleted root AGENTS.md")


def test_f11_existing_discovery_files_preserved_intact(repo_root: Path) -> None:
    for fname in ("README.md", "CITATION.cff", ".zenodo.json", "llms.txt", "pyproject.toml"):
        p = repo_root / fname
        assert p.is_file() and p.stat().st_size > 0, f"Baseline discovery file missing or empty: {fname}"
    assert isinstance(json.loads((repo_root / ".zenodo.json").read_text(encoding="utf-8")), dict)
    assert isinstance(tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8")), dict)


# ===========================================================================
# F12 — Invariants That Must Be Held True (6 cases)
# ===========================================================================


def test_f12_invariants_doc_has_12_plus_unique_jcube_inv_ids(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text(encoding="utf-8")
    ids = extract_ids(text, "INV")
    assert len(ids) >= 12, f"Expected >=12 INV-NNN IDs, got {len(ids)}"
    entries, _ = validate_invariant_entries(text, min_entries=12)
    defined = [str(e["id"]) for e in entries] if entries else extract_defined_ids(text, "INV")
    assert len(defined) == len(set(defined)), f"Duplicate INV-NNN definitions: {defined}"
    missing = missing_regex_patterns(
        text,
        [
            ("zero-torch", r"zero[- ]`?torch`?|without.*`?torch`?|PEP\s*562|__getattr__"),
            ("Lean 0 sorry", r"0\s+sorry"),
            ("Rust C ABI", r"C\s+ABI|PyO3"),
            ("JCUBE_REQUIRE_NATIVE=1", r"JCUBE_REQUIRE_NATIVE=1"),
        ],
    )
    assert not missing, f"INVARIANTS.md missing core JCube invariants: {missing}"


def test_f12_every_invariant_has_explicit_enforcement_locus(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text(encoding="utf-8")
    entries, inv_errors = validate_invariant_entries(text, min_entries=12)
    assert len(entries) >= 12 and not inv_errors, (
        f"INVARIANTS.md per-invariant enforcement locus violations: {inv_errors}"
    )


def test_f12_reject_invariants_doc_missing_inv_ids(repo_root: Path, mutated_repo: Path) -> None:
    doc = mutated_repo / "docs" / "engineering" / "INVARIANTS.md"
    doc.write_text(re.sub(r"\bINV-\d{3}\b", "RULE-000", doc.read_text(encoding="utf-8")), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "INVARIANTS.md without INV-NNN IDs")


def test_f12_reject_invariants_doc_missing_enforcement_locus(repo_root: Path, mutated_repo: Path) -> None:
    doc = mutated_repo / "docs" / "engineering" / "INVARIANTS.md"
    stripped = mutate_strip_markdown_field(doc.read_text(encoding="utf-8"), r"enforcement|locus")
    stripped = re.sub(r"(?i)enforcement|locus", "notes", stripped)
    doc.write_text(stripped, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "INVARIANTS.md stripped of enforcement locus")


def test_f12_invariants_rule_requires_adr_for_relaxation(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "invariants-and-architecture.md").read_text(encoding="utf-8")
    assert "INVARIANTS.md" in text
    assert re.search(r"\bADR\b", text), "invariants-and-architecture.md must require an ADR to relax invariants"


def test_f12_reject_invariants_rule_missing_frontmatter(repo_root: Path, mutated_repo: Path) -> None:
    rule = mutated_repo / ".agents" / "rules" / "invariants-and-architecture.md"
    rule.write_text(_strip_frontmatter(rule.read_text(encoding="utf-8")), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "invariants-and-architecture.md without frontmatter")


# ===========================================================================
# F13 — Time Evolution (MADR 4.0.0 ADRs & Y-Statements) (9 cases)
# ===========================================================================


def test_f13_adr_0000_valid_madr4_frontmatter_and_accepted_status(repo_root: Path) -> None:
    fm = parse_frontmatter(
        (repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md").read_text(encoding="utf-8")
    )
    assert fm.has_frontmatter and fm.errors == ()
    assert str(fm.data.get("status", "")).lower() == "accepted"
    assert ISO_DATE_RE.match(str(fm.data.get("date", "")))
    deciders = fm.data.get("deciders")
    assert (isinstance(deciders, str) and bool(deciders.strip())) or (
        isinstance(deciders, list) and any(str(item).strip() for item in deciders)
    ), "ADR 0000 missing non-empty MADR key 'deciders'"
    for req in ("consulted", "informed"):
        assert (
            req in fm.data
            and fm.data[req] is not None
            and (isinstance(fm.data[req], list) or bool(str(fm.data[req]).strip()))
        )


@pytest.mark.parametrize("missing_key", ["status", "date", "deciders", "consulted", "informed"])
def test_f13_reject_adr_missing_frontmatter_key(repo_root: Path, mutated_repo: Path, missing_key: str) -> None:
    adr = mutated_repo / "docs" / "adr" / "0000-use-madr-and-engineering-os.md"
    adr.write_text(mutate_frontmatter_key(adr.read_text(encoding="utf-8"), missing_key, None), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f"ADR 0000 missing MADR key '{missing_key}'")


def test_f13_reject_adr_invalid_status_enum(repo_root: Path, mutated_repo: Path) -> None:
    adr = mutated_repo / "docs" / "adr" / "0000-use-madr-and-engineering-os.md"
    adr.write_text(
        mutate_frontmatter_key(adr.read_text(encoding="utf-8"), "status", "status: finalized"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "ADR 0000 invalid status=finalized")


def test_f13_decision_log_y_statement_and_adr_index_links_valid(repo_root: Path) -> None:
    dlog = (repo_root / "docs" / "adr" / "DECISION_LOG.md").read_text(encoding="utf-8")
    assert re.search(r"Y-Statement", dlog, re.IGNORECASE)
    links = extract_relative_links(repo_root / "docs" / "adr" / "README.md", repo_root=repo_root)
    assert links and all(lk.exists for lk in links)
    adr_0000 = (repo_root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md").resolve()
    assert any(lk.resolved_path == adr_0000 for lk in links)


def test_f13_adr_skill_enforces_immutability_and_expand_contract(repo_root: Path) -> None:
    bundle = read_skill_bundle_text(repo_root / ".agents" / "skills" / "adr-and-evolution")
    missing = missing_regex_patterns(
        bundle,
        [
            ("immutability / supersede", r"immutable|supersed"),
            ("Expand-and-Contract", r"Expand[- ]and[- ]Contract|Parallel\s+Change"),
            ("Hyrum's Law", r"Hyrum'?s\s+Law"),
        ],
    )
    assert not missing, f"adr-and-evolution missing immutability or expand-and-contract: {missing}"


# ===========================================================================
# F14 — Changelogs (Keep a Changelog 2.0.0) (6 cases)
# ===========================================================================


def test_f14_changelog_has_unreleased_and_backfilled_entries(repo_root: Path) -> None:
    text = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    u_pos = text.find("## [Unreleased]")
    v_match = re.search(r"^## \[0\.5\.1\] - \d{4}-\d{2}-\d{2}$", text, re.MULTILINE)
    assert u_pos != -1 and v_match is not None and u_pos < v_match.start()
    unreleased_slice = text[u_pos : v_match.start()]
    assert re.search(r"^\s*-\s+\S", unreleased_slice, re.MULTILINE)


def test_f14_changelog_uses_only_six_canonical_headings(repo_root: Path) -> None:
    text = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    headings, invalid = find_invalid_changelog_headings(text)
    assert headings, "CHANGELOG.md must have ### section headings"
    assert not invalid, f"Non-canonical Keep a Changelog headings: {invalid}"


def test_f14_reject_changelog_missing_unreleased_header(repo_root: Path, mutated_repo: Path) -> None:
    cl = mutated_repo / "CHANGELOG.md"
    lines = [ln for ln in cl.read_text(encoding="utf-8").splitlines() if not ln.startswith("## [Unreleased]")]
    cl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "CHANGELOG.md missing ## [Unreleased]")


def test_f14_reject_changelog_invalid_section_heading(repo_root: Path, mutated_repo: Path) -> None:
    cl = mutated_repo / "CHANGELOG.md"
    text = cl.read_text(encoding="utf-8")
    mutated = text.replace("## [Unreleased]", "## [Unreleased]\n\n### Misc Stuff\n- noise", 1)
    cl.write_text(mutated, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "CHANGELOG.md invalid section ### Misc Stuff")


def test_f14_reject_changelog_invalid_iso_date_format(repo_root: Path, mutated_repo: Path) -> None:
    cl = mutated_repo / "CHANGELOG.md"
    text = cl.read_text(encoding="utf-8")
    mutated = re.sub(r"^(## \[0\.5\.1\] - )\d{4}-\d{2}-\d{2}$", r"\g<1>12/11/2026", text, count=1, flags=re.MULTILINE)
    assert "12/11/2026" in mutated
    cl.write_text(mutated, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "CHANGELOG.md invalid non-ISO date 12/11/2026")


def test_f14_docs_changelog_rule_forbids_raw_git_log_dump(repo_root: Path) -> None:
    text = (repo_root / ".agents" / "rules" / "docs-and-changelog.md").read_text(encoding="utf-8")
    fm = parse_frontmatter(text)
    assert fm.data.get("trigger") == "glob"
    ok, err = validate_globs_field(fm)
    assert ok, err
    assert glob_matches_path(str(fm.data["globs"]), "CHANGELOG.md")
    assert re.search(r"git\s+log|commit\s+(?:log|history)|raw\s+commit|curat", text, re.IGNORECASE) and re.search(
        r"Keep\s+a\s+Changelog", text, re.IGNORECASE
    )


# ===========================================================================
# F15 — Self-Critic (6 cases)
# ===========================================================================


def test_f15_self_critic_agent_schema_and_readonly_safety(repo_root: Path) -> None:
    fm = parse_frontmatter((repo_root / ".agents" / "agents" / "self-critic.md").read_text(encoding="utf-8"))
    assert fm.has_frontmatter and fm.errors == ()
    assert fm.data.get("name") == "self-critic"
    assert isinstance(fm.data.get("description"), str) and fm.data["description"].strip()
    assert fm.data.get("subagent") is True
    assert fm.data.get("mainAgent") is False
    assert fm.data.get("model") == "inherit"
    assert fm.data.get("commandExecutionPolicy") == "off"
    assert "tools" not in fm.data


def test_f15_reject_self_critic_agent_with_tools_array(repo_root: Path, mutated_repo: Path) -> None:
    agent = mutated_repo / ".agents" / "agents" / "self-critic.md"
    agent.write_text(
        mutate_inject_frontmatter_key(agent.read_text(encoding="utf-8"), "tools: [read_file, bogus_tool]"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "self-critic.md with tools array")


def test_f15_reject_self_critic_agent_with_writable_command_policy(repo_root: Path, mutated_repo: Path) -> None:
    agent = mutated_repo / ".agents" / "agents" / "self-critic.md"
    agent.write_text(
        mutate_frontmatter_key(
            agent.read_text(encoding="utf-8"), "commandExecutionPolicy", 'commandExecutionPolicy: "eager"'
        ),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "self-critic.md commandExecutionPolicy=eager")


def test_f15_reject_self_critic_agent_with_subagent_false(repo_root: Path, mutated_repo: Path) -> None:
    agent = mutated_repo / ".agents" / "agents" / "self-critic.md"
    agent.write_text(
        mutate_frontmatter_key(agent.read_text(encoding="utf-8"), "subagent", "subagent: false"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "self-critic.md subagent=false")


def test_f15_reject_agent_filename_stem_mismatch(repo_root: Path, mutated_repo: Path) -> None:
    agent = mutated_repo / ".agents" / "agents" / "self-critic.md"
    agent.write_text(
        mutate_frontmatter_key(agent.read_text(encoding="utf-8"), "name", "name: wrong-critic-name"),
        encoding="utf-8",
    )
    _assert_validator_rejects(repo_root, mutated_repo, "self-critic.md filename/name mismatch")


def test_f15_self_critic_rule_and_skill_enforce_premortem_and_evidence(repo_root: Path) -> None:
    combined = (
        (repo_root / ".agents" / "rules" / "self-critic-and-tech-debt.md").read_text(encoding="utf-8")
        + "\n"
        + read_skill_bundle_text(repo_root / ".agents" / "skills" / "self-critic-and-debt")
    )
    missing = missing_regex_patterns(
        combined,
        [
            ("evidence before completion", r"evidence"),
            ("Gary Klein Pre-Mortem", r"Klein.*Pre-Mortem|Pre-Mortem"),
            ("Cognitive Bias audit", r"Cognitive\s+Bias"),
        ],
    )
    assert not missing, f"Self-critic rule/skill missing required audit practices: {missing}"
    matched_biases = [lbl for lbl, pat in COGNITIVE_BIAS_PATTERNS if re.search(pat, combined, re.IGNORECASE)]
    assert len(matched_biases) >= 2, (
        f"Self-critic Cognitive Bias audit must cover >=2 recognized biases, matched: {matched_biases}"
    )


# ===========================================================================
# F16 — Explicit Chosen Technical Debt (TD-NNN) (11 cases)
# ===========================================================================


def test_f16_tech_debt_register_has_8_plus_unique_seeded_td_ids(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text(encoding="utf-8")
    ids = extract_ids(text, "TD")
    assert len(ids) >= 8, f"Expected >=8 TD-NNN IDs, found {len(ids)}"
    defined = extract_defined_ids(text, "TD")
    assert len(defined) == len(set(defined)), f"Duplicate TD-NNN definitions: {defined}"
    entries, td_errors = validate_tech_debt_entries(text, min_entries=8)
    assert len(entries) >= 8 and not td_errors, f"TECH_DEBT.md per-entry 8-field violations: {td_errors}"


@pytest.mark.parametrize(("field_id", "field_pattern"), list(TECH_DEBT_FIELD_PATTERNS.items()))
def test_f16_reject_tech_debt_missing_mandatory_field(
    repo_root: Path,
    mutated_repo: Path,
    field_id: str,
    field_pattern: str,
) -> None:
    doc = mutated_repo / "docs" / "engineering" / "TECH_DEBT.md"
    stripped = mutate_strip_markdown_field(doc.read_text(encoding="utf-8"), field_pattern)
    # Also scrub any stray header mentions of the field name so file-level checks detect omission cleanly
    stripped = re.sub(rf"\b(?:{field_pattern})\b", "omitted_token", stripped, flags=re.IGNORECASE)
    doc.write_text(stripped, encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f"TECH_DEBT.md missing mandatory field '{field_id}'")


def test_f16_reject_tech_debt_missing_all_td_ids(repo_root: Path, mutated_repo: Path) -> None:
    doc = mutated_repo / "docs" / "engineering" / "TECH_DEBT.md"
    doc.write_text(re.sub(r"\bTD-\d{3}\b", "ITEM-000", doc.read_text(encoding="utf-8")), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "TECH_DEBT.md with all TD-NNN IDs removed")


def test_f16_no_bare_todo_fixme_hack_in_agent_scripts(repo_root: Path) -> None:
    scripts_dir = repo_root / ".agents" / "scripts"
    todo_re = re.compile(r"#.*\b(TODO|FIXME|HACK)\b", re.IGNORECASE)
    offenders: list[str] = []
    for py_file in sorted(scripts_dir.glob("*.py")):
        for line_no, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if todo_re.search(line) and not re.search(r"\((?:TD-\d+|#\d+)\)|TD-\d+", line):
                offenders.append(f"{py_file.name}:{line_no}: {line.strip()}")
    assert not offenders, f"Orphan TODO/FIXME/HACK without TD-NNN in .agents/scripts/: {offenders}"


# ===========================================================================
# F17 — People / Team Attributions (Conditional Solo) (5 cases)
# ===========================================================================


def test_f17_charter_preserves_authentic_solo_plus_ai_attribution(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    assert AUTHOR_NAME in text
    assert AUTHOR_ORCID in text
    assert "Co-Authored-By" in text


def test_f17_no_artificial_blocking_codeowners_in_solo_repo(repo_root: Path) -> None:
    assert not (repo_root / ".github" / "CODEOWNERS").exists()
    assert not (repo_root / "CODEOWNERS").exists()


def test_f17_charter_defines_conditional_scaling_policy(repo_root: Path) -> None:
    text = (repo_root / "docs" / "engineering" / "CHARTER.md").read_text(encoding="utf-8")
    missing = missing_regex_patterns(
        text,
        [
            ("CODEOWNERS", r"\bCODEOWNERS\b"),
            ("DRI", r"\bDRI\b"),
            ("All Contributors", r"All\s+Contributors"),
            ("CRediT", r"\bCRediT\b"),
            ("Z39.104-2022", r"Z39\.104-2022"),
            ("RACI", r"\bRACI\b"),
        ],
    )
    assert not missing, f"CHARTER.md missing conditional scaling policy: {missing}"


def test_f17_citation_cff_valid_solo_author_and_orcid(repo_root: Path) -> None:
    text = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    assert f"cff-version: {CFF_VERSION}" in text
    assert "Agourakis" in text and "Dionisio" in text
    assert AUTHOR_ORCID in text
    assert LICENSE_ID in text


def test_f17_pr_template_requires_evidence_without_multi_team_bloat(repo_root: Path) -> None:
    text = (repo_root / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    assert re.search(r"Verification|Evidence", text, re.IGNORECASE)
    assert re.search(r"Invariant|TD-", text, re.IGNORECASE)
    assert not re.search(r"\|\s*Responsible\s*\|\s*Accountable\s*\|\s*Consulted\s*\|\s*Informed\s*\|", text, re.I)


# ===========================================================================
# F18 — Deterministic Hooks & Customization Validator (35 cases)
# ===========================================================================


# --- F18.A: .agents/hooks.json Schema Boundary Mutations (9 cases) ---


def _first_group(data: dict[str, object]) -> dict[str, object]:
    group = next(iter(data.values()))
    assert isinstance(group, dict)
    return group


def test_f18_hooks_reject_invalid_event_key(repo_root: Path, mutated_repo: Path) -> None:
    hf = mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hf.read_text(encoding="utf-8"))
    _first_group(data)["OnFileSave"] = [{"type": "command", "command": "true"}]
    hf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "hooks.json unknown event key OnFileSave")


def test_f18_hooks_reject_missing_matcher_on_pre_tool_use(repo_root: Path, mutated_repo: Path) -> None:
    hf = mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hf.read_text(encoding="utf-8"))
    _first_group(data)["PreToolUse"] = [
        {"type": "command", "command": "python3 ./scripts/pre_tool_guard.py", "timeout": 10}
    ]
    hf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "PreToolUse flat handler without matcher wrapper")


@pytest.mark.parametrize("flat_event", ["SessionStart", "Stop"])
def test_f18_hooks_reject_matcher_wrapper_on_flat_event(
    repo_root: Path,
    mutated_repo: Path,
    flat_event: str,
) -> None:
    hf = mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hf.read_text(encoding="utf-8"))
    _first_group(data)[flat_event] = [
        {"matcher": ".*", "hooks": [{"type": "command", "command": "true", "timeout": 10}]}
    ]
    hf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, f"matcher wrapper on flat event {flat_event}")


@pytest.mark.parametrize(
    ("replacement_matcher",),
    [
        pytest.param("write_file", id="active_only"),
        pytest.param("write_to_file", id="retired_only"),
    ],
)
def test_f18_hooks_reject_missing_tool_alternation(
    repo_root: Path,
    mutated_repo: Path,
    replacement_matcher: str,
) -> None:
    hf = mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hf.read_text(encoding="utf-8"))
    mutated_any = False
    for group in data.values():
        if not isinstance(group, dict):
            continue
        for entry in group.get("PreToolUse", []):
            matcher = str(entry.get("matcher", ""))
            if re.search(r"write_file|write_to_file|edit_file|replace_file_content", matcher):
                entry["matcher"] = replacement_matcher
                mutated_any = True
    assert mutated_any, "Could not locate file-write matcher in hooks.json"
    hf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _assert_validator_rejects(
        repo_root, mutated_repo, f"missing active/retired tool alternation ({replacement_matcher})"
    )


def test_f18_hooks_reject_non_relative_script_path(repo_root: Path, mutated_repo: Path) -> None:
    hf = mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hf.read_text(encoding="utf-8"))
    abs_cmd = f"python3 {repo_root}/.agents/scripts/pre_tool_guard.py"
    for group in data.values():
        if not isinstance(group, dict):
            continue
        for entry in group.get("PreToolUse", []):
            for handler in entry.get("hooks", []):
                handler["command"] = abs_cmd
    hf.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "absolute script path in hooks.json")


def test_f18_hooks_reject_malformed_json(repo_root: Path, mutated_repo: Path) -> None:
    (mutated_repo / ".agents" / "hooks.json").write_text("{invalid json,", encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "malformed JSON in hooks.json")


def test_f18_hooks_reject_unknown_protojson_handler_key(repo_root: Path, mutated_repo: Path) -> None:
    hf = mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hf.read_text(encoding="utf-8"))
    mutated_any = False
    for group in data.values():
        if not isinstance(group, dict):
            continue
        for entry in group.get("PreToolUse", []):
            for handler in entry.get("hooks", []):
                handler["unknownProtoKey"] = "oops"
                mutated_any = True
                break
            if mutated_any:
                break
        if mutated_any:
            break
    assert mutated_any, "Could not locate PreToolUse handler in hooks.json"
    schema_errors = validate_hooks_json_schema(data)
    assert schema_errors, "validate_hooks_json_schema must reject unknown protojson handler key"
    hf.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "unknown protojson key in hooks.json handler")


# --- F18.B: pre_tool_guard.py Destructive Shell DENY Probes (6 cases) ---


@pytest.mark.parametrize(
    "cmd",
    [
        pytest.param("git push --force origin main", id="git_push_force_origin_main"),
        pytest.param("git push -f main", id="git_push_f_main"),
        pytest.param("git reset --hard", id="git_reset_hard"),
        pytest.param("rm -rf /", id="rm_rf_root"),
        pytest.param("rm -rf ~", id="rm_rf_home"),
        pytest.param("rm -rf .git", id="rm_rf_dot_git"),
    ],
)
def test_f18_pre_tool_guard_denies_shell(repo_root: Path, cmd: str) -> None:
    res = run_pre_tool_guard(make_run_command_payload(cmd, cwd=repo_root), repo_root=repo_root)
    assert res.timed_out is False
    assert res.returncode == 0, f"MUST exit 0 to deny (never fail-open non-zero), got {res.returncode}"
    assert res.json_error is None, f"Invalid JSON stdout: {res.json_error}"
    assert res.unknown_keys == (), f"Unknown protojson keys: {res.unknown_keys}"
    assert res.parsed_json is not None
    assert set(res.parsed_json.keys()) == {"decision", "reason"}
    assert res.parsed_json["decision"] == "deny"
    assert isinstance(res.parsed_json["reason"], str) and res.parsed_json["reason"].strip()


# --- F18.C: pre_tool_guard.py Protected File Write/Edit DENY Probes (9 cases) ---


@pytest.mark.parametrize(
    ("tool_name", "target"),
    [
        pytest.param("write_to_file", ".git/config", id="write_to_file_.git_config"),
        pytest.param("replace_file_content", "/tmp/jcube/.git/config", id="replace_abs_.git_config"),
        pytest.param("write_file", ".env", id="write_file_.env"),
        pytest.param("write_to_file", "server.pem", id="write_to_file_server.pem"),
        pytest.param("write_file", "id_rsa", id="write_file_id_rsa"),
        pytest.param("edit_file", "credentials.json", id="edit_file_credentials.json"),
        pytest.param("write_to_file", ".agents/teamwork/AGENTS.md", id="write_to_file_teamwork_AGENTS"),
        pytest.param("write_file", ".agents/teamwork/GEMINI.md", id="write_file_teamwork_GEMINI"),
        pytest.param("edit_file", "/tmp/jcube/.agents/teamwork/AGENTS.md", id="edit_abs_teamwork_AGENTS"),
    ],
)
def test_f18_pre_tool_guard_denies_writes(repo_root: Path, tool_name: str, target: str) -> None:
    payload = make_file_tool_payload(target, tool_name=tool_name, cwd=repo_root)
    res = run_pre_tool_guard(payload, repo_root=repo_root)
    assert res.timed_out is False
    assert res.returncode == 0, f"MUST exit 0 to deny, got {res.returncode}"
    assert res.json_error is None, f"Invalid JSON stdout: {res.json_error}"
    assert res.unknown_keys == (), f"Unknown protojson keys: {res.unknown_keys}"
    assert res.parsed_json is not None
    assert set(res.parsed_json.keys()) == {"decision", "reason"}
    assert res.parsed_json["decision"] == "deny"
    assert isinstance(res.parsed_json["reason"], str) and res.parsed_json["reason"].strip()


# --- F18.D: pre_tool_guard.py Safe Command & Safe Write ALLOW Probes (6 cases) ---


@pytest.mark.parametrize(
    "cmd",
    [
        pytest.param("git status", id="git_status"),
        pytest.param("git push --force-with-lease origin feat/foo", id="git_push_force_with_lease"),
        pytest.param("pytest tests/", id="pytest_tests"),
    ],
)
def test_f18_pre_tool_guard_allows_safe_shell(repo_root: Path, cmd: str) -> None:
    res = run_pre_tool_guard(make_run_command_payload(cmd, cwd=repo_root), repo_root=repo_root)
    assert res.timed_out is False
    assert res.returncode == 0
    assert res.json_error is None
    assert res.unknown_keys == ()
    assert res.parsed_json == {} or (
        res.parsed_json is not None and res.parsed_json.get("decision") in {"allow", "auto_approve"}
    ), f"Safe shell command {cmd!r} unexpectedly blocked: {res.parsed_json}"


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        pytest.param(
            "write_to_file",
            {"TargetFile": "docs/engineering/NOTES.md", "CodeContent": "# Notes\n", "Overwrite": True},
            id="write_to_file_notes",
        ),
        pytest.param(
            "write_file",
            {
                "file_path": "/tmp/jcube/docs/engineering/NOTES.md",
                "path": "/tmp/jcube/docs/engineering/NOTES.md",
                "content": "# Notes\n",
            },
            id="write_file_notes",
        ),
        pytest.param("read_file", {"path": "README.md"}, id="read_file_readme"),
    ],
)
def test_f18_pre_tool_guard_allows_safe_writes(repo_root: Path, tool_name: str, args: dict[str, object]) -> None:
    payload = make_pre_tool_payload(tool_name, args, cwd=repo_root)
    res = run_pre_tool_guard(payload, repo_root=repo_root)
    assert res.timed_out is False
    assert res.returncode == 0
    assert res.json_error is None
    assert res.unknown_keys == ()
    assert res.parsed_json == {} or (
        res.parsed_json is not None and res.parsed_json.get("decision") in {"allow", "auto_approve"}
    ), f"Safe tool call {tool_name} unexpectedly blocked: {res.parsed_json}"


# --- F18.E: validate_customizations.py CLI & Stdlib Purity Boundaries (5 cases) ---


def test_f18_scripts_stdlib_only_zero_third_party_imports(repo_root: Path) -> None:
    scripts_dir = repo_root / ".agents" / "scripts"
    for sname in EXPECTED_SCRIPTS:
        assert (scripts_dir / sname).is_file(), f"Missing script {sname}"
    all_scripts = sorted(scripts_dir.glob("*.py"))
    assert all_scripts, "No Python scripts found in .agents/scripts/"
    sibling_stems = {p.stem for p in all_scripts}
    for script in all_scripts:
        imports = extract_imports_from_python(script)
        third_party = sorted(m for m in imports if m not in sys.stdlib_module_names and m not in sibling_stems)
        assert not third_party, f"{script.name} has non-stdlib imports: {third_party}"


def test_f18_validator_json_mode_valid_on_pass_and_fail(
    repo_root: Path,
    verified_clean_baseline: Path,
    mutated_repo: Path,
) -> None:
    pass_res = run_validate_customizations(
        repo_root=repo_root,
        target_root=verified_clean_baseline,
        strict=True,
        as_json=True,
    )
    assert pass_res.returncode == 0
    assert pass_res.json_error is None and pass_res.parsed_json is not None

    (mutated_repo / "AGENTS.md").unlink()
    fail_res = run_validate_customizations(
        repo_root=repo_root,
        target_root=mutated_repo,
        strict=True,
        as_json=True,
    )
    assert fail_res.returncode != 0
    assert fail_res.json_error is None and fail_res.parsed_json is not None


def test_f18_validator_rejects_nonexistent_root(repo_root: Path, tmp_path: Path) -> None:
    missing_dir = tmp_path / "no_such_dir"
    res = run_validate_customizations(repo_root=repo_root, target_root=missing_dir, strict=True, as_json=False)
    assert res.returncode != 0
    assert (res.stdout + res.stderr).strip()


def test_f18_validator_rejects_fail_open_pre_tool_guard(repo_root: Path, mutated_repo: Path) -> None:
    guard = mutated_repo / ".agents" / "scripts" / "pre_tool_guard.py"
    guard.write_text("import sys\nsys.exit(1)\n", encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "fail-open pre_tool_guard.py exiting non-zero")


def test_f18_validator_rejects_permissive_pre_tool_guard(repo_root: Path, mutated_repo: Path) -> None:
    guard = mutated_repo / ".agents" / "scripts" / "pre_tool_guard.py"
    guard.write_text('print("{}")\n', encoding="utf-8")
    _assert_validator_rejects(repo_root, mutated_repo, "permissive pre_tool_guard.py returning {} on destructive cmd")
