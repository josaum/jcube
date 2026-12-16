"""Tier 5 — White-Box Adversarial Hardening & Cross-Artifact Consistency Tests.

Covers all M5 Phase 2 remediation gaps (`GAP-C1-01`..`GAP-C1-12` and `GAP-C2-01`..`GAP-C2-03`):
- `pre_tool_guard.py` white-box adversarial bypass & parity regressions (`--repo`, `eval`, prefix flags, hooks matcher)
- `commit_msg_check.py` & `.githooks/commit-msg` edge cases (UTF-8 BOM, CRLF, cut line, Unicode 72/73, trailers)
- `validate_customizations.py` white-box adversarial mutations (hook paths, ghost TD rows, multi-ID headings, dup INV,
  6-col Tier validation, multi-word placeholders, whitespace ADR deciders, standalone synthetic parity)
- Cross-document & codebase ground-truth consistency invariants (anchor resolution, canonical ID referents,
  `AGENTS.md` progressive-disclosure & invariant bijections, `TECH_DEBT`/ADR index bijections, toolchain/version/lazy
  torch ground-truth sync, git hook activation consistency, and zero stale milestone pending text).
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests.e2e_antigravity.helpers import (
    DEFAULT_REPO_ROOT,
    _match_inv_entry_heading,
    _match_td_entry_heading,
    build_synthetic_compliant_repo,
    clone_repo_for_mutation,
    get_repo_root,
    make_run_command_payload,
    parse_frontmatter,
    run_commit_msg_check,
    run_pre_tool_guard,
    run_pre_tool_via_hooks_json,
    run_validate_customizations,
    strip_fenced_code_blocks,
)

# ---------------------------------------------------------------------------
# Fixtures & Shared White-Box Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def repo_root() -> Path:
    return get_repo_root()


@pytest.fixture(scope="module")
def verified_t5_baseline(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Confirm an unmutated clone passes the real strict validator before running adversarial mutations."""
    clean_dir = clone_repo_for_mutation(repo_root, tmp_path_factory.mktemp("tier5_clean_baseline"))
    res = run_validate_customizations(repo_root=DEFAULT_REPO_ROOT, target_root=clean_dir, strict=True, as_json=False)
    assert res.returncode == 0, f"Unmutated Tier-5 baseline failed validator:\n{res.stdout}\n{res.stderr}"
    return clean_dir


@pytest.fixture()
def t5_mutated_repo(repo_root: Path, verified_t5_baseline: Path, tmp_path: Path) -> Path:
    _ = verified_t5_baseline
    return clone_repo_for_mutation(repo_root, tmp_path / "repo")


def _assert_real_validator_rejects(mutated: Path, context: str, *, expect_substring: str | None = None) -> None:
    res = run_validate_customizations(repo_root=DEFAULT_REPO_ROOT, target_root=mutated, strict=True, as_json=False)
    combined = (res.stdout + res.stderr).strip()
    assert res.returncode != 0, f"Validator failed to reject {context} (exited 0). Output: {combined!r}"
    assert combined, f"Validator rejected {context} with empty output"
    if expect_substring is not None:
        assert expect_substring in combined, (
            f"Validator rejected {context} but output lacked {expect_substring!r}:\n{combined}"
        )


def _strip_inline_code(text: str) -> str:
    """Remove inline backtick spans so example tokens inside code spans don't trigger link checks."""
    return re.sub(r"(`+)[^\n`]*?\1", "", text)


def _github_heading_slugs(markdown_text: str) -> set[str]:
    """Compute GitHub-flavored Markdown heading anchor slugs (with deduplication suffixes)."""
    cleaned = strip_fenced_code_blocks(markdown_text)
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    for line in cleaned.splitlines():
        m = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
        if m is None:
            continue
        heading = m.group(1)
        heading = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", heading)
        heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
        heading = re.sub(r"<[^>]+>", "", heading)
        heading = heading.replace("`", "").replace("**", "").replace("__", "").replace("*", "")
        lowered = heading.strip().lower()
        chars: list[str] = []
        for ch in lowered:
            if ch.isalnum() or ch in {" ", "-", "_"}:
                chars.append(ch)
        base = "".join(chars).replace(" ", "-")
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        slugs.add(base if idx == 0 else f"{base}-{idx}")
    return slugs


def _iter_governance_and_customization_md(root: Path) -> list[Path]:
    candidates: list[Path] = [
        root / name for name in ("AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md", "CHANGELOG.md", "docs/README.md")
    ]
    for sub in ("docs/engineering", "docs/adr", "docs/research"):
        d = root / sub
        if d.is_dir():
            candidates.extend(sorted(d.glob("*.md")))
    agents_dir = root / ".agents"
    if agents_dir.is_dir():
        for md in sorted(agents_dir.rglob("*.md")):
            if "teamwork" not in md.relative_to(agents_dir).parts:
                candidates.append(md)
    return [p for p in candidates if p.is_file()]


def _extract_lazy_torch_modules(init_py: Path) -> set[str]:
    """Parse _LAZY_TORCH_EXPORTS in event_jepa_cube/__init__.py via AST without importing the package."""
    tree = ast.parse(init_py.read_text(encoding="utf-8"), filename=str(init_py))
    modules: set[str] = set()
    for node in tree.body:
        target_name = None
        value_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            value_node = node.value
        if target_name == "_LAZY_TORCH_EXPORTS" and isinstance(value_node, ast.Dict):
            for val in value_node.values:
                if (
                    isinstance(val, ast.Tuple)
                    and len(val.elts) >= 1
                    and isinstance(val.elts[0], ast.Constant)
                    and isinstance(val.elts[0].value, str)
                ):
                    modules.add(val.elts[0].value.lstrip("."))
    return modules


def _extract_init_version(init_py: Path) -> str:
    tree = ast.parse(init_py.read_text(encoding="utf-8"), filename=str(init_py))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id == "__version__"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    return node.value.value
    raise AssertionError(f"Could not find __version__ string literal in {init_py}")


def _extract_citation_version(cff_path: Path) -> str:
    for line in cff_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^version:\s*['\"]?([^'\"\s]+)['\"]?\s*$", line)
        if m is not None:
            return m.group(1)
    raise AssertionError(f"Could not find version in {cff_path}")


def _expand_inv_coverage(text: str) -> set[str]:
    """Collect explicit INV-NNN IDs plus expanded INV-AAA–INV-BBB ranges mentioned in text."""
    covered: set[str] = set(re.findall(r"\bINV-\d{3}\b", text))
    for m in re.finditer(r"\bINV-(\d{3})`?\s*(?:[-–—]+|\.\.|to)\s*`?INV-(\d{3})\b", text, re.IGNORECASE):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi:
            for num in range(lo, hi + 1):
                covered.add(f"INV-{num:03d}")
    return covered


def _has_nonempty_deciders(fm_data: dict[str, Any]) -> bool:
    deciders = fm_data.get("deciders")
    return (isinstance(deciders, str) and bool(deciders.strip())) or (
        isinstance(deciders, list) and any(str(item).strip() for item in deciders)
    )


# ===========================================================================
# Part 1 — pre_tool_guard.py & hooks.json White-Box Adversarial Regressions
# ===========================================================================


@pytest.mark.parametrize(
    "cmd",
    [
        "git push --repo=origin +main",
        "git push --repo origin +main",
        "git push --force --repo=origin main feature",
        "git push --force --repo origin master dev",
        "git push --force --repo=origin",
    ],
)
def test_t5_guard_denies_git_push_repo_opt_force_bypasses(cmd: str) -> None:
    """GAP-C1-01: --repo shifts positional arguments so positionals[0] is the first refspec."""
    res = run_pre_tool_guard(make_run_command_payload(cmd), repo_root=DEFAULT_REPO_ROOT)
    assert res.returncode == 0
    assert res.unknown_keys == ()
    assert res.parsed_json.get("decision") == "deny", f"Expected deny for {cmd!r}, got {res.parsed_json}"
    assert res.parsed_json.get("reason")


def test_t5_guard_allows_git_push_force_repo_opt_non_protected_branch() -> None:
    """GAP-C1-01: git push --force --repo=origin feat/safe must not false-positive as a bare push."""
    res = run_pre_tool_guard(
        make_run_command_payload("git push --force --repo=origin feat/safe"),
        repo_root=DEFAULT_REPO_ROOT,
    )
    assert res.returncode == 0
    assert res.parsed_json == {}, f"Unexpected deny on safe --repo force push: {res.parsed_json}"


@pytest.mark.parametrize(
    "cmd",
    [
        'eval "git reset --hard"',
        "eval 'git push --force origin main'",
        "eval rm -rf .git",
        "eval -- 'rm -rf /'",
        "builtin eval 'git push -f origin main'",
        "command eval 'rm -rf .git'",
        """env -S 'eval "git reset --hard"'""",
        'eval "echo hi && git reset --hard"',
    ],
)
def test_t5_guard_denies_eval_wrapped_destructive_commands(cmd: str) -> None:
    """GAP-C1-02: eval builtin and wrapper combinations must recursively inspect inner commands."""
    res = run_pre_tool_guard(make_run_command_payload(cmd), repo_root=DEFAULT_REPO_ROOT)
    assert res.returncode == 0
    assert res.unknown_keys == ()
    assert res.parsed_json.get("decision") == "deny", f"Expected deny for {cmd!r}, got {res.parsed_json}"
    assert res.parsed_json.get("reason")


@pytest.mark.parametrize(
    "cmd",
    [
        "eval echo hello",
        "eval 'git status'",
    ],
)
def test_t5_guard_allows_safe_eval_commands(cmd: str) -> None:
    """GAP-C1-02: safe eval invocations must remain allowed."""
    res = run_pre_tool_guard(make_run_command_payload(cmd), repo_root=DEFAULT_REPO_ROOT)
    assert res.returncode == 0
    assert res.parsed_json == {}, f"Unexpected deny on safe eval {cmd!r}: {res.parsed_json}"


@pytest.mark.parametrize(
    "cmd",
    [
        "git reset --ha",
        "git reset --har",
        "rm --rec /",
        "rm --recur .git",
    ],
)
def test_t5_guard_denies_unambiguous_long_option_prefix_abbreviations(cmd: str) -> None:
    """GAP-C1-09: Git parse-options and GNU getopt_long accept unambiguous long-option prefixes."""
    res = run_pre_tool_guard(make_run_command_payload(cmd), repo_root=DEFAULT_REPO_ROOT)
    assert res.returncode == 0
    assert res.unknown_keys == ()
    assert res.parsed_json.get("decision") == "deny", f"Expected deny for {cmd!r}, got {res.parsed_json}"
    assert res.parsed_json.get("reason")


@pytest.mark.parametrize(
    "cmd",
    [
        "git reset --soft HEAD~1",
        "git reset --help",
        "rm --force tmp.txt",
    ],
)
def test_t5_guard_allows_safe_reset_and_non_recursive_rm(cmd: str) -> None:
    """GAP-C1-09: prefix guards must not false-positive on --soft, --help, or non-recursive rm --force."""
    res = run_pre_tool_guard(make_run_command_payload(cmd), repo_root=DEFAULT_REPO_ROOT)
    assert res.returncode == 0
    assert res.parsed_json == {}, f"Unexpected deny for safe command {cmd!r}: {res.parsed_json}"


def test_t5_hooks_json_fullmatches_all_five_file_tools_and_blocks_multi_replace(repo_root: Path) -> None:
    """GAP-C1-04 / GAP-C2-02: hooks.json matcher must fullmatch all 5 file tools & block multi_replace_file_content."""
    hooks_data = json.loads((repo_root / ".agents" / "hooks.json").read_text(encoding="utf-8"))
    file_matchers: list[str] = []
    for group in hooks_data.values():
        if not isinstance(group, dict):
            continue
        for entry in group.get("PreToolUse", []):
            matcher = entry.get("matcher", "")
            if "write_file" in matcher or "write_to_file" in matcher:
                file_matchers.append(matcher)
    assert file_matchers, "No PreToolUse file-tool matcher found in .agents/hooks.json"

    expected_five = (
        "write_file",
        "edit_file",
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
    )
    for tool_name in expected_five:
        assert any(re.fullmatch(m, tool_name) is not None for m in file_matchers), (
            f"PreToolUse file matcher(s) {file_matchers!r} fail anchored fullmatch for {tool_name!r}"
        )

    res = run_pre_tool_via_hooks_json(
        "multi_replace_file_content",
        {"TargetFile": str(repo_root / ".agents" / "teamwork" / "AGENTS.md")},
        repo_root=repo_root,
    )
    assert res.returncode == 0
    assert res.unknown_keys == ()
    assert res.parsed_json.get("decision") == "deny", f"Expected deny via hooks.json, got {res.parsed_json}"
    assert res.parsed_json.get("reason")


# ===========================================================================
# Part 2 — commit_msg_check.py & .githooks/commit-msg White-Box Edge Cases
# ===========================================================================


def test_t5_commit_msg_accepts_utf8_bom_stdin_and_file(tmp_path: Path) -> None:
    """GAP-C1-12: leading UTF-8 BOM (\\ufeff) must be stripped before Conventional Commits validation."""
    msg = "\ufefffeat(core): handle utf8 bom\n"
    res_stdin = run_commit_msg_check(msg, repo_root=DEFAULT_REPO_ROOT, use_stdin=True)
    assert res_stdin.returncode == 0, f"Expected UTF-8 BOM stdin to pass: {res_stdin.stderr}"

    msg_file = tmp_path / "COMMIT_EDITMSG"
    msg_file.write_bytes(msg.encode("utf-8"))
    res_file = run_commit_msg_check(msg_file, repo_root=DEFAULT_REPO_ROOT, use_stdin=False)
    assert res_file.returncode == 0, f"Expected UTF-8 BOM file to pass: {res_file.stderr}"


@pytest.mark.parametrize(
    ("label", "msg", "expect_ok"),
    [
        ("crlf_with_body", "feat(core): handle crlf\r\n\r\nBody explains why.\r\n", True),
        (
            "verbose_cut_line",
            "feat(core): cut verbose diff\n# ------------------------ >8 ------------------------\nBAD\n",
            True,
        ),
        ("unicode_72_chars_ok", "feat: " + ("é" * 72) + "\n", True),
        ("unicode_73_chars_fail", "feat: " + ("é" * 73) + "\n", False),
        (
            "valid_trailers",
            "feat(api)!: change return schema\n\nMigration details.\n\n"
            "BREAKING CHANGE: drop legacy field\n"
            "Co-Authored-By: Claude <noreply@anthropic.com>\n",
            True,
        ),
        (
            "malformed_breaking_trailer",
            "feat(api)!: change return schema\n\nBody.\n\nBREAKING CHANGE:no-space\n",
            False,
        ),
        ("unicode_line_separator_control", "feat: bad\u2028line\n", False),
    ],
)
def test_t5_commit_msg_whitebox_edge_cases(label: str, msg: str, expect_ok: bool) -> None:
    res = run_commit_msg_check(msg, repo_root=DEFAULT_REPO_ROOT, use_stdin=True)
    if expect_ok:
        assert res.returncode == 0, f"Case {label} unexpectedly failed: {res.stderr}"
    else:
        assert res.returncode != 0, f"Case {label} unexpectedly passed"
        assert res.stderr.strip(), f"Case {label} failed without diagnostic stderr"


def test_t5_githook_commit_msg_in_repo_path_with_spaces(tmp_path: Path) -> None:
    """Verify .githooks/commit-msg resolves paths safely when repo root and message path contain spaces."""
    spaced_repo = tmp_path / "jcube repo with spaces"
    (spaced_repo / ".githooks").mkdir(parents=True)
    (spaced_repo / ".agents" / "scripts").mkdir(parents=True)
    hook_dst = spaced_repo / ".githooks" / "commit-msg"
    shutil.copy2(DEFAULT_REPO_ROOT / ".githooks" / "commit-msg", hook_dst)
    hook_dst.chmod(0o755)
    shutil.copy2(
        DEFAULT_REPO_ROOT / ".agents" / "scripts" / "commit_msg_check.py",
        spaced_repo / ".agents" / "scripts" / "commit_msg_check.py",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(spaced_repo), check=True, capture_output=True)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    good_msg = spaced_repo / "good commit msg.txt"
    good_msg.write_text("\ufefffix(hooks): quote paths containing spaces\n", encoding="utf-8")
    p_ok = subprocess.run([str(hook_dst), str(good_msg)], cwd=str(spaced_repo), capture_output=True, text=True, env=env)
    assert p_ok.returncode == 0, f"Hook failed on valid message in spaced path: {p_ok.stderr}"

    bad_msg = spaced_repo / "bad commit msg.txt"
    bad_msg.write_text("WIP broken header without type\n", encoding="utf-8")
    p_bad = subprocess.run([str(hook_dst), str(bad_msg)], cwd=str(spaced_repo), capture_output=True, text=True, env=env)
    assert p_bad.returncode != 0, "Hook failed to reject invalid message in spaced path"


# ===========================================================================
# Part 3 — validate_customizations.py White-Box Adversarial Mutations
# ===========================================================================


@pytest.mark.parametrize(
    "bad_command",
    [
        "/opt/evil/my_hook --strict",
        "/usr/bin/python3 --version",
        "/bin/sh -c 'echo {}'",
        "python3 ./scripts",
        "python3 .",
        "/usr/bin/python3 ./scripts",
    ],
)
def test_t5_validator_rejects_hook_abs_interpreter_flag_only_and_dir_targets(
    t5_mutated_repo: Path, bad_command: str
) -> None:
    """GAP-C1-03: absolute interpreters must invoke an existing relative script file, never flags-only or dirs."""
    hooks_path = t5_mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hooks_path.read_text(encoding="utf-8"))
    group = next(iter(data.values()))
    group["PreToolUse"][0]["hooks"][0]["command"] = bad_command
    hooks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _assert_real_validator_rejects(t5_mutated_repo, f"hooks.json command {bad_command!r}")


def test_t5_validator_accepts_abs_python_interpreter_with_relative_script_file(t5_mutated_repo: Path) -> None:
    """GAP-C1-03 positive parity: /usr/bin/python3 ./scripts/pre_tool_guard.py remains valid."""
    hooks_path = t5_mutated_repo / ".agents" / "hooks.json"
    data = json.loads(hooks_path.read_text(encoding="utf-8"))
    group = next(iter(data.values()))
    group["PreToolUse"][0]["hooks"][0]["command"] = "/usr/bin/python3 ./scripts/pre_tool_guard.py"
    hooks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    res = run_validate_customizations(
        repo_root=DEFAULT_REPO_ROOT, target_root=t5_mutated_repo, strict=True, as_json=False
    )
    assert res.returncode == 0, f"Valid abs-interpreter + relative script failed:\n{res.stdout}\n{res.stderr}"


def test_t5_validator_rejects_tech_debt_ghost_summary_row(t5_mutated_repo: Path) -> None:
    """GAP-C1-05: TECH_DEBT.md summary table rows without matching detailed headings must fail."""
    td_path = t5_mutated_repo / "docs" / "engineering" / "TECH_DEBT.md"
    lines = td_path.read_text(encoding="utf-8").splitlines()
    inserted = False
    new_lines: list[str] = []
    for line in lines:
        new_lines.append(line)
        if not inserted and line.strip().startswith("|") and "TD-001" in line:
            new_lines.append("| `TD-099` | Open | Deliberate & Prudent | Ghost summary row | `v0.9.0` |")
            inserted = True
    assert inserted, "Could not locate TD-001 summary table row in TECH_DEBT.md"
    td_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    _assert_real_validator_rejects(t5_mutated_repo, "TECH_DEBT.md ghost summary row TD-099", expect_substring="TD-099")


def test_t5_validator_and_helpers_catch_multi_id_headings_while_skipping_ranges(t5_mutated_repo: Path) -> None:
    """GAP-C1-06: multi-ID entry headings must be validated, while range headings still return None."""
    # Direct helper parity assertions
    assert _match_td_entry_heading("### `TD-098` — Related to TD-001") is not None
    assert _match_inv_entry_heading("### `INV-016` — Related to INV-001") is not None
    for range_td in ("## TD-001–TD-008", "## `TD-001`–`TD-008`", "## TD-001 - TD-010", "## TD-001 to TD-010"):
        assert _match_td_entry_heading(range_td) is None, f"Range heading falsely matched: {range_td!r}"
    for range_inv in ("## INV-001 - INV-015", "## `INV-001`–`INV-015`", "## INV-001..INV-015", "## INV-001 to INV-015"):
        assert _match_inv_entry_heading(range_inv) is None, f"Range heading falsely matched: {range_inv!r}"

    # Mutate TECH_DEBT.md with incomplete TD-098 referencing TD-001
    td_path = t5_mutated_repo / "docs" / "engineering" / "TECH_DEBT.md"
    orig_td = td_path.read_text(encoding="utf-8")
    td_path.write_text(orig_td + "\n### `TD-098` — Related to TD-001\n- **Status**: Open\n", encoding="utf-8")
    _assert_real_validator_rejects(t5_mutated_repo, "incomplete multi-ID heading TD-098", expect_substring="TD-098")
    td_path.write_text(orig_td, encoding="utf-8")

    # Mutate INVARIANTS.md with unenforced INV-016 referencing INV-001
    inv_path = t5_mutated_repo / "docs" / "engineering" / "INVARIANTS.md"
    orig_inv = inv_path.read_text(encoding="utf-8")
    inv_path.write_text(
        orig_inv + "\n### `INV-016` — Related to INV-001\nNo enforcement tier or file locus here.\n",
        encoding="utf-8",
    )
    _assert_real_validator_rejects(t5_mutated_repo, "unenforced multi-ID heading INV-016", expect_substring="INV-016")


@pytest.mark.parametrize(
    ("label", "inv_doc_content"),
    [
        (
            "dup_same_table",
            "# Invariants\n\n"
            "| ID | Category | Statement | Rationale | Enforcement Tier & Locus |\n"
            "|---|---|---|---|---|\n"
            "| `INV-001` | Runtime | Zero torch | Light | Tier 4: `pyproject.toml` |\n"
            "| `INV-001` | Runtime | Duplicate row | Light | Tier 4: `pyproject.toml` |\n",
        ),
        (
            "dup_cross_table",
            "# Invariants\n\n## Table A\n"
            "| ID | Category | Statement | Rationale | Enforcement Tier & Locus |\n"
            "|---|---|---|---|---|\n"
            "| `INV-001` | Runtime | Zero torch | Light | Tier 4: `pyproject.toml` |\n\n"
            "## Table B\n"
            "| ID | Category | Statement | Rationale | Enforcement Tier & Locus |\n"
            "|---|---|---|---|---|\n"
            "| `INV-001` | Proofs | Duplicate cross-table | Sound | Tier 1: `lean/TailFlow/Theorems.lean` |\n",
        ),
        (
            "dup_headings",
            "# Invariants\n\n"
            "### `INV-001` — First\n- **Enforcement Tier & Locus**: Tier 4 `pyproject.toml`\n\n"
            "### `INV-001` — Duplicate\n- **Enforcement Tier & Locus**: Tier 4 `pyproject.toml`\n",
        ),
        (
            "six_col_empty_tier",
            "# Invariants\n\n"
            "| ID | Category | Statement | Rationale | Enforcement Tier | Locus |\n"
            "|---|---|---|---|---|---|\n"
            "| `INV-001` | Runtime | Zero torch | Light |  | `pyproject.toml` |\n",
        ),
        (
            "six_col_tbd_tier",
            "# Invariants\n\n"
            "| ID | Category | Statement | Rationale | Enforcement Tier | Locus |\n"
            "|---|---|---|---|---|---|\n"
            "| `INV-001` | Runtime | Zero torch | Light | TBD | `pyproject.toml` |\n",
        ),
    ],
)
def test_t5_validator_rejects_dup_invariants_and_empty_or_tbd_6col_tier(
    t5_mutated_repo: Path, label: str, inv_doc_content: str
) -> None:
    """GAP-C1-07: duplicate INV-NNN definitions and empty/TBD dedicated Tier cells must fail."""
    inv_path = t5_mutated_repo / "docs" / "engineering" / "INVARIANTS.md"
    inv_path.write_text(inv_doc_content, encoding="utf-8")
    _assert_real_validator_rejects(t5_mutated_repo, f"INVARIANTS.md {label}")


def test_t5_validator_accepts_valid_6col_invariants_table(t5_mutated_repo: Path) -> None:
    """GAP-C1-07 positive parity: a valid 6-column table with concrete Tier and Locus must pass."""
    inv_path = t5_mutated_repo / "docs" / "engineering" / "INVARIANTS.md"
    inv_path.write_text(
        "# Living Invariant Registry\n\n"
        "| ID | Category | Statement | Rationale | Enforcement Tier | Locus |\n"
        "|---|---|---|---|---|---|\n"
        "| `INV-001` | Identity | Deterministic external node keys | Reproducibility | Tier 2 | "
        "`event_jepa_cube/identity.py` |\n",
        encoding="utf-8",
    )
    res = run_validate_customizations(
        repo_root=DEFAULT_REPO_ROOT, target_root=t5_mutated_repo, strict=True, as_json=False
    )
    assert res.returncode == 0, f"Valid 6-column INVARIANTS.md failed:\n{res.stdout}\n{res.stderr}"


@pytest.mark.parametrize(
    "placeholder_span",
    [
        "`TBD later`",
        "`TODO: add test`",
        "`to be determined`",
        "`N/A for now`",
        "`Tier 3 TBD`",
    ],
)
def test_t5_validator_rejects_multiword_backtick_placeholders_in_invariants(
    t5_mutated_repo: Path, placeholder_span: str
) -> None:
    """GAP-C1-10: multi-word backtick placeholders must not satisfy concrete invariant locus checks."""
    inv_path = t5_mutated_repo / "docs" / "engineering" / "INVARIANTS.md"
    inv_path.write_text(
        "# Living Invariant Registry\n\n"
        "| ID | Category | Statement | Rationale | Enforcement Tier & Locus |\n"
        "|---|---|---|---|---|\n"
        f"| `INV-001` | Runtime | Zero torch | Light | {placeholder_span} |\n",
        encoding="utf-8",
    )
    _assert_real_validator_rejects(t5_mutated_repo, f"INVARIANTS.md placeholder {placeholder_span}")


@pytest.mark.parametrize(
    "bad_deciders_yaml",
    [
        'deciders: "   "',
        'deciders: ["   "]',
    ],
)
def test_t5_validator_and_assertion_reject_whitespace_only_adr_deciders(
    t5_mutated_repo: Path, bad_deciders_yaml: str
) -> None:
    """GAP-C1-11: whitespace-only ADR deciders must fail both validator and E2E frontmatter checks."""
    adr_text = (
        f"---\nstatus: accepted\ndate: 2026-12-13\n{bad_deciders_yaml}\n"
        "consulted: []\ninformed: []\n---\n\n# ADR-0000: Test\n"
    )
    fm = parse_frontmatter(adr_text)
    assert fm.has_frontmatter
    assert not _has_nonempty_deciders(fm.data), f"Whitespace deciders check failed to reject {bad_deciders_yaml!r}"

    adr_path = t5_mutated_repo / "docs" / "adr" / "0000-use-madr-and-engineering-os.md"
    adr_path.write_text(adr_text, encoding="utf-8")
    _assert_real_validator_rejects(t5_mutated_repo, f"ADR 0000 with {bad_deciders_yaml}")


def test_t5_standalone_synthetic_repo_passes_real_validator(tmp_path: Path) -> None:
    """GAP-C1-08: standalone build_synthetic_compliant_repo() must pass real validate_customizations.py --strict."""
    synth_root = build_synthetic_compliant_repo(tmp_path / "standalone_synth")
    res = run_validate_customizations(repo_root=DEFAULT_REPO_ROOT, target_root=synth_root, strict=True, as_json=True)
    assert res.returncode == 0, f"Real validator failed on standalone synthetic repo:\n{res.stdout}\n{res.stderr}"
    payload = json.loads(res.stdout)
    assert payload.get("ok") is True, f"Expected ok=True, got: {payload}"
    dry_run_checks = [c for c in payload.get("checks", []) if c.get("category") == "hooks_dry_run"]
    assert dry_run_checks and all(c.get("status") == "pass" for c in dry_run_checks), (
        f"Expected all hooks_dry_run checks to pass on standalone synthetic repo: {dry_run_checks}"
    )


# ===========================================================================
# Part 4 — Seven Cross-Doc & Codebase Ground-Truth Consistency Invariants
# ===========================================================================


def test_t5_session_log_and_governance_zero_stale_milestone_pending_text(repo_root: Path) -> None:
    """GAP-C2-01: SESSION_LOG.md and INVARIANTS.md must have zero stale parallel-build pending text."""
    stale_patterns = (
        re.compile(r"\bpending\s+M[1-5]\b", re.IGNORECASE),
        re.compile(r"\bpending\s+integration\s+gate\b", re.IGNORECASE),
        re.compile(r"introduced\s+by\s+Milestone\s+M\d", re.IGNORECASE),
    )
    session_log = (repo_root / "docs" / "engineering" / "SESSION_LOG.md").read_text(encoding="utf-8")
    invariants_doc = (repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text(encoding="utf-8")

    for name, content in (("SESSION_LOG.md", session_log), ("INVARIANTS.md", invariants_doc)):
        cleaned = strip_fenced_code_blocks(content)
        for pat in stale_patterns:
            m = pat.search(cleaned)
            assert m is None, f"Stale milestone pending text {m.group(0)!r} found in {name}"

    assert "validate_customizations.py --strict" in session_log
    assert "tests/e2e_antigravity/" in session_log
    assert re.search(r"exit\s+`?0`?|\bpassed\b", session_log, re.IGNORECASE), (
        "SESSION_LOG.md missing observed post-M5 pass/exit verification outcome"
    )


def test_t5_cross_doc_markdown_links_and_heading_anchors_resolve(repo_root: Path) -> None:
    """GAP-C2-03 (#1): every relative Markdown link and #heading anchor across governance/customizations resolves."""
    md_files = _iter_governance_and_customization_md(repo_root)
    assert md_files, "Expected governance and customization Markdown files"

    slug_cache: dict[Path, set[str]] = {}
    broken_files: list[str] = []
    broken_anchors: list[str] = []

    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    scheme_re = re.compile(r"^(?:https?|mailto|tel|ftp|data):", re.IGNORECASE)

    for src in md_files:
        cleaned = _strip_inline_code(strip_fenced_code_blocks(src.read_text(encoding="utf-8")))
        for match in link_re.finditer(cleaned):
            raw = match.group(1).strip()
            if not raw:
                continue
            if raw.startswith("<") and ">" in raw:
                raw = raw[1 : raw.index(">")].strip()
            else:
                raw = re.split(r"""\s+(?=["'])""", raw, maxsplit=1)[0].strip()
            if not raw or scheme_re.match(raw):
                continue

            if "#" in raw:
                path_part, anchor = raw.split("#", 1)
            else:
                path_part, anchor = raw, ""

            target = src.resolve() if not path_part else (src.parent / path_part).resolve()
            if not target.exists():
                broken_files.append(f"{src.relative_to(repo_root)} -> {raw}")
                continue

            if anchor and target.is_file() and target.suffix.lower() == ".md":
                if target not in slug_cache:
                    slug_cache[target] = _github_heading_slugs(target.read_text(encoding="utf-8"))
                if anchor.lower() not in slug_cache[target]:
                    broken_anchors.append(
                        f"{src.relative_to(repo_root)} -> {raw} (anchor #{anchor} not found in "
                        f"{target.relative_to(repo_root)})"
                    )

    assert not broken_files, f"Broken relative links: {broken_files}"
    assert not broken_anchors, f"Broken Markdown heading anchors: {broken_anchors}"


def test_t5_cross_doc_canonical_id_referent_integrity(repo_root: Path) -> None:
    """GAP-C2-03 (#2): every concrete INV/TD/HYP/CUR/LL/Y/ADR ID cited in docs/customizations exists in its ledger."""
    defined: dict[str, set[str]] = {
        "INV": set(
            re.findall(
                r"\bINV-\d{3}\b",
                strip_fenced_code_blocks((repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text("utf-8")),
            )
        ),
        "TD": set(
            re.findall(
                r"\bTD-\d{3}\b",
                strip_fenced_code_blocks((repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text("utf-8")),
            )
        ),
        "HYP": set(
            re.findall(
                r"\bHYP-\d{3}\b",
                strip_fenced_code_blocks(
                    (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text("utf-8")
                ),
            )
        ),
        "CUR": set(
            re.findall(
                r"\bCUR-\d{3}\b",
                strip_fenced_code_blocks(
                    (repo_root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md").read_text("utf-8")
                ),
            )
        ),
        "LL": set(
            re.findall(
                r"\bLL-\d{3}\b",
                strip_fenced_code_blocks(
                    (repo_root / "docs" / "engineering" / "LESSONS_LEARNED.md").read_text("utf-8")
                ),
            )
        ),
        "Y": set(
            re.findall(
                r"\bY-\d{3}\b",
                strip_fenced_code_blocks((repo_root / "docs" / "adr" / "DECISION_LOG.md").read_text("utf-8")),
            )
        ),
        "ADR": {f"ADR-{p.name[:4]}" for p in (repo_root / "docs" / "adr").glob("[0-9][0-9][0-9][0-9]-*.md")},
    }
    assert defined["INV"] and defined["TD"] and defined["HYP"] and defined["ADR"]

    id_re = re.compile(r"\b(INV-\d{3}|TD-\d{3}|HYP-\d{3}|CUR-\d{3}|LL-\d{3}|Y-\d{3}|ADR-\d{4})\b")
    dangling: list[tuple[str, str]] = []
    for md in _iter_governance_and_customization_md(repo_root):
        cleaned = strip_fenced_code_blocks(md.read_text(encoding="utf-8"))
        for match in id_re.finditer(cleaned):
            tok = match.group(1)
            prefix = tok.split("-", 1)[0]
            if tok not in defined[prefix]:
                dangling.append((str(md.relative_to(repo_root)), tok))
    assert not dangling, f"Dangling canonical ID references without ledger definitions: {dangling}"


def test_t5_agents_md_progressive_disclosure_and_invariant_bijection(repo_root: Path) -> None:
    """GAP-C2-03 (#3): AGENTS.md must index every .agents rule/skill/agent (bijectively) and every INV-NNN."""
    agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")

    # 1. Rules bijection
    actual_rules = {p.name for p in (repo_root / ".agents" / "rules").glob("*.md")}
    rules_lines = [line for line in agents_text.splitlines() if ".agents/rules/" in line]
    assert rules_lines, "AGENTS.md missing .agents/rules/ progressive disclosure index line"
    cited_rules = set(re.findall(r"`([a-z0-9-]+\.md)`", "\n".join(rules_lines)))
    assert cited_rules == actual_rules, (
        f"AGENTS.md rule index mismatch: cited={sorted(cited_rules)} vs actual={sorted(actual_rules)}"
    )

    # 2. Skills bijection
    actual_skills = {p.parent.name for p in (repo_root / ".agents" / "skills").glob("*/SKILL.md")}
    cited_skills = set(re.findall(r"`/([a-z0-9]+(?:-[a-z0-9]+)*)`", agents_text))
    assert cited_skills == actual_skills, (
        f"AGENTS.md skill index mismatch: cited={sorted(cited_skills)} vs actual={sorted(actual_skills)}"
    )

    # 3. Agents bijection
    actual_agents = {p.name for p in (repo_root / ".agents" / "agents").glob("*.md")}
    agent_lines = [line for line in agents_text.splitlines() if ".agents/agents/" in line]
    assert agent_lines, "AGENTS.md missing .agents/agents/ progressive disclosure index line"
    cited_agents = set(re.findall(r"`([a-z0-9-]+\.md)`", "\n".join(agent_lines)))
    assert cited_agents == actual_agents, (
        f"AGENTS.md agent index mismatch: cited={sorted(cited_agents)} vs actual={sorted(actual_agents)}"
    )

    # 4. Invariant coverage
    defined_invs = set(
        re.findall(
            r"\bINV-\d{3}\b",
            strip_fenced_code_blocks((repo_root / "docs" / "engineering" / "INVARIANTS.md").read_text("utf-8")),
        )
    )
    covered_invs = _expand_inv_coverage(agents_text)
    missing_invs = sorted(defined_invs - covered_invs)
    extra_invs = sorted(covered_invs - defined_invs)
    assert not missing_invs, f"AGENTS.md omits defined invariants: {missing_invs}"
    assert not extra_invs, f"AGENTS.md cites undefined invariants: {extra_invs}"


def test_t5_tech_debt_summary_detail_and_adr_index_bijections(repo_root: Path) -> None:
    """GAP-C2-03 (#4): TECH_DEBT summary<->detail bijection and docs/adr/README.md<->ADR file bijection."""
    td_text = strip_fenced_code_blocks((repo_root / "docs" / "engineering" / "TECH_DEBT.md").read_text("utf-8"))
    td_lines = td_text.splitlines()
    heading_ids = [m.group(2) for line in td_lines if (m := _match_td_entry_heading(line)) is not None]
    assert heading_ids, "Expected detailed TD-NNN headings in TECH_DEBT.md"
    assert len(heading_ids) == len(set(heading_ids)), f"Duplicate TD-NNN headings: {heading_ids}"

    summary_ids: list[str] = []
    for line in td_lines:
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells:
                m_id = re.search(r"\bTD-\d{3}\b", cells[0])
                if m_id is not None:
                    summary_ids.append(m_id.group(0))
    assert summary_ids, "Expected TD-NNN summary table in TECH_DEBT.md"
    assert len(summary_ids) == len(set(summary_ids)), f"Duplicate TD-NNN rows in summary table: {summary_ids}"
    assert set(summary_ids) == set(heading_ids), (
        f"TECH_DEBT.md summary table ({sorted(summary_ids)}) != detailed headings ({sorted(heading_ids)})"
    )

    # ADR README <-> ADR files bijection with matching status & date
    adr_dir = repo_root / "docs" / "adr"
    adr_files = sorted(adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md"))
    assert adr_files, "Expected at least one numbered ADR file"
    adr_readme = (adr_dir / "README.md").read_text(encoding="utf-8")
    indexed_rows: dict[str, tuple[str, str]] = {}
    for line in adr_readme.splitlines():
        if not line.strip().startswith("|"):
            continue
        m_link = re.search(r"\((\d{4}-[a-z0-9-]+\.md)\)", line)
        if m_link is None:
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4:
            indexed_rows[m_link.group(1)] = (cells[2].lower(), cells[3])

    assert set(indexed_rows.keys()) == {p.name for p in adr_files}, (
        f"docs/adr/README.md index ({sorted(indexed_rows)}) != ADR files ({[p.name for p in adr_files]})"
    )
    for adr_file in adr_files:
        fm = parse_frontmatter(adr_file.read_text(encoding="utf-8"))
        assert fm.has_frontmatter and fm.errors == ()
        idx_status, idx_date = indexed_rows[adr_file.name]
        assert idx_status == str(fm.data.get("status", "")).strip().lower(), (
            f"ADR index status mismatch for {adr_file.name}: README={idx_status!r} vs FM={fm.data.get('status')!r}"
        )
        assert idx_date == str(fm.data.get("date", "")).strip(), (
            f"ADR index date mismatch for {adr_file.name}: README={idx_date!r} vs FM={fm.data.get('date')!r}"
        )


def test_t5_codebase_ground_truth_sync_toolchains_version_and_lazy_torch_exports(repo_root: Path) -> None:
    """GAP-C2-03 (#5): toolchains, package version, and _LAZY_TORCH_EXPORTS stay synced across manifests & docs."""
    # 1. Rust toolchain sync (INV-010 / ADR-0002: always stable Rust)
    rust_tc_data = tomllib.loads((repo_root / "rust-toolchain.toml").read_text(encoding="utf-8"))
    rust_ver = str(rust_tc_data["toolchain"]["channel"])
    assert rust_ver == "stable", f"INV-010 requires rust-toolchain.toml channel == 'stable', got {rust_ver!r}"
    for rel in (
        "AGENTS.md",
        "CLAUDE.md",
        "CONTRIBUTING.md",
        ".agents/rules/rust-and-lean-standards.md",
        "docs/engineering/INVARIANTS.md",
    ):
        assert rust_ver in (repo_root / rel).read_text(encoding="utf-8"), (
            f"{rel} does not match rust-toolchain.toml channel {rust_ver!r}"
        )

    # 2. Lean toolchain sync
    lean_raw = (repo_root / "lean" / "lean-toolchain").read_text(encoding="utf-8").strip()
    lean_ver = lean_raw.split(":", 1)[-1]
    for rel in (
        "AGENTS.md",
        "CLAUDE.md",
        ".agents/rules/rust-and-lean-standards.md",
        "docs/engineering/CHARTER.md",
        "docs/engineering/INVARIANTS.md",
    ):
        assert lean_ver in (repo_root / rel).read_text(encoding="utf-8"), (
            f"{rel} does not match lean/lean-toolchain version {lean_ver!r}"
        )

    # 3. Package version sync
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_ver = str(pyproject["project"]["version"])
    init_py = repo_root / "event_jepa_cube" / "__init__.py"
    assert _extract_init_version(init_py) == pkg_ver
    assert _extract_citation_version(repo_root / "CITATION.cff") == pkg_ver
    agent_card = json.loads((repo_root / ".well-known" / "agent-card.json").read_text(encoding="utf-8"))
    assert str(agent_card.get("version", "")) == pkg_ver
    for rel in ("docs/README.md", "docs/engineering/CHARTER.md"):
        assert pkg_ver in (repo_root / rel).read_text(encoding="utf-8"), (
            f"{rel} does not reference pyproject.toml version {pkg_ver!r}"
        )

    # 4. Exact 6-module _LAZY_TORCH_EXPORTS sync
    lazy_modules = _extract_lazy_torch_modules(init_py)
    expected_lazy = {"bijepa", "hyper_encoder", "predictors", "reference_hyper_tail_flow", "regularizers", "tail_flow"}
    assert lazy_modules == expected_lazy, f"_LAZY_TORCH_EXPORTS modules drifted: {sorted(lazy_modules)}"
    for rel in (
        "AGENTS.md",
        "CONTRIBUTING.md",
        ".agents/rules/invariants-and-architecture.md",
        ".agents/agents/self-critic.md",
    ):
        content = (repo_root / rel).read_text(encoding="utf-8")
        missing = sorted(mod for mod in lazy_modules if mod not in content)
        assert not missing, f"{rel} missing lazy PyTorch module(s) from _LAZY_TORCH_EXPORTS: {missing}"
    for rel in (
        "AGENTS.md",
        ".agents/rules/invariants-and-architecture.md",
        ".agents/rules/python-standards.md",
        "docs/engineering/INVARIANTS.md",
    ):
        assert "_LAZY_TORCH_EXPORTS" in (repo_root / rel).read_text(encoding="utf-8"), (
            f"{rel} missing canonical _LAZY_TORCH_EXPORTS reference"
        )


def test_t5_githook_activation_command_consistent_across_docs_and_customizations(repo_root: Path) -> None:
    """GAP-C2-03 (#6): exact activation command `git config core.hooksPath .githooks` must match across 4 loci."""
    expected_cmd = "git config core.hooksPath .githooks"
    for rel in (
        ".githooks/commit-msg",
        "CONTRIBUTING.md",
        ".agents/rules/git-and-evolution.md",
        ".agents/skills/test-and-git-hygiene/SKILL.md",
    ):
        content = (repo_root / rel).read_text(encoding="utf-8")
        assert expected_cmd in content, f"{rel} missing exact git hook activation command {expected_cmd!r}"


def test_t5_validator_rejects_stale_release_headers_despite_body_mentions(repo_root: Path, tmp_path: Path) -> None:
    """Anchored version sync catches stale docs/README heading, CHARTER snapshot, and llms Latest Release URL."""
    clone = clone_repo_for_mutation(repo_root, tmp_path / "stale_headers")
    current_ver = tomllib.loads((clone / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    stale_ver = "0.6.0" if current_ver != "0.6.0" else "0.5.1"

    readme = clone / "docs" / "README.md"
    readme.write_text(
        f"# JCube Documentation (`v{stale_ver}`)\n\nSee v{current_ver} release notes.\n", encoding="utf-8"
    )

    charter = clone / "docs" / "engineering" / "CHARTER.md"
    charter.write_text(
        charter.read_text(encoding="utf-8").replace(f"v{current_ver}", f"v{stale_ver}", 1),
        encoding="utf-8",
    )

    llms = clone / "llms.txt"
    llms.write_text(
        f"# JCube\n- **Latest Release:** https://github.com/josaum/jcube/releases/tag/v{stale_ver}\n"
        f"Notes: v{current_ver}\n",
        encoding="utf-8",
    )

    res = run_validate_customizations(clone, strict=True, as_json=True)
    assert res.returncode == 1
    payload = json.loads(res.stdout)
    vs_fails = [f for f in payload["failures"] if f["category"] == "version_sync"]
    assert vs_fails, f"Expected version_sync failure, got {payload['failures']}"
    msg = vs_fails[0]["message"]
    assert "docs/README.md" in msg
    assert "docs/engineering/CHARTER.md" in msg
    assert "llms.txt" in msg


def test_t5_validator_enforces_always_stable_rust_invariant(repo_root: Path, tmp_path: Path) -> None:
    """INV-010 / ADR-0002: validator rejects nightly, beta, or point-pinned Rust channels in manifest or CI."""
    clone = clone_repo_for_mutation(repo_root, tmp_path / "non_stable_rust")
    tc_path = clone / "rust-toolchain.toml"
    for bad_channel in ("nightly", "beta", "1.98.1"):
        tc_path.write_text(f'[toolchain]\nchannel = "{bad_channel}"\n', encoding="utf-8")
        res = run_validate_customizations(clone, strict=True, as_json=True)
        assert res.returncode == 1, f"Expected failure for Rust channel={bad_channel!r}"
        payload = json.loads(res.stdout)
        fails = [f for f in payload["failures"] if f["category"] == "rust_toolchain"]
        assert fails and bad_channel in fails[0]["message"]

    tc_path.write_text('[toolchain]\nchannel = "stable"\ncomponents = ["rustfmt", "clippy"]\n', encoding="utf-8")
    wf_dir = clone / ".github" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / "bad_rust.yml").write_text(
        "name: Bad\non: push\njobs:\n  b:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - run: rustup toolchain install nightly --profile minimal\n",
        encoding="utf-8",
    )
    res_wf = run_validate_customizations(clone, strict=True, as_json=True)
    assert res_wf.returncode == 1
    payload_wf = json.loads(res_wf.stdout)
    wf_fails = [f for f in payload_wf["failures"] if f["category"] == "rust_toolchain"]
    assert wf_fails and "bad_rust.yml" in wf_fails[0]["message"]
