"""Shared stdlib-only helpers, contract constants, and fixture builders for JCube Antigravity E2E tests."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Pre-existing Verified Baseline Repository Constants (HEAD)
# ---------------------------------------------------------------------------

REPO_NAME = "josaum/jcube"
PACKAGE_NAME = "event-jepa-cube"
PACKAGE_VERSION = "0.7.1"
PYTHON_REQUIRES = ">=3.11"
LICENSE_ID = "MIT"
REPO_URL = "https://github.com/josaum/jcube"

AUTHOR_NAME = "Dionisio Chiuratto Agourakis"
AUTHOR_ALIAS = "josaum"
AUTHOR_EMAIL = "dionisio.ca@gmail.com"
AUTHOR_ORCID = "0009-0000-4863-9143"
CFF_VERSION = "1.2.0"

FLAGSHIP_DOI = "10.5281/zenodo.24993685"
COMPANION_DOI = "10.5281/zenodo.24989226"

RUST_CRATE_NAME = "jcube-arrow-ipc"
RUST_LIB_NAME = "jcube_arrow_ipc"
RUST_CRATE_VERSION = "0.3.0"
RUST_EDITION = "2021"
RUST_TOOLCHAIN = "stable"
LEAN_TOOLCHAIN = "leanprover/lean4:v4.36.0"

RUFF_LINE_LENGTH = 120
RUFF_TARGET_VERSION = "py311"
RUFF_SELECT_RULES = ("E", "F", "I", "UP", "B")
MYPY_PYTHON_VERSION = "3.11"
CI_JOBS = ("lint", "test", "legacy-model-reference")

BASELINE_DOCS_README_LINKS = (
    "ontology-and-rust-kernels.md",
    "tailflow-guide.md",
    "formal-verification.md",
    "SOTA_2026.md",
    "V5_POSTMORTEM.md",
    "V63_PREFLIGHT.md",
)

# ---------------------------------------------------------------------------
# Canonical PROJECT.md Interface Contract Constants (Contracts #1 - #5)
# ---------------------------------------------------------------------------

REPO_ROOT_ENV = "JCUBE_E2E_ROOT"
REPO_ROOT_FALLBACK_ENV = "JCUBE_E2E_REPO_ROOT"
CARGO_TARGET_ENV = "JCUBE_E2E_CARGO_TARGET_DIR"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_RULES: dict[str, str] = {
    "invariants-and-architecture.md": "model_decision",
    "python-standards.md": "glob",
    "rust-and-lean-standards.md": "glob",
    "testing-standards.md": "glob",
    "git-and-evolution.md": "model_decision",
    "problem-solving-and-research.md": "model_decision",
    "self-critic-and-tech-debt.md": "model_decision",
    "docs-and-changelog.md": "glob",
}

EXPECTED_SKILLS: tuple[str, ...] = (
    "swe-problem-structuring",
    "swe-problem-solving",
    "sota-paper-research",
    "hypothesis-and-discovery",
    "session-and-milestone-ops",
    "adr-and-evolution",
    "self-critic-and-debt",
    "test-and-git-hygiene",
)

EXPECTED_AGENTS: tuple[str, ...] = (
    "self-critic",
    "research-synthesizer",
)

EXPECTED_SCRIPTS: tuple[str, ...] = (
    "pre_tool_guard.py",
    "commit_msg_check.py",
    "validate_customizations.py",
)

EXPECTED_ENGINEERING_DOCS: tuple[str, ...] = (
    "CHARTER.md",
    "INVARIANTS.md",
    "ROADMAP_AND_MILESTONES.md",
    "SESSION_LOG.md",
    "LESSONS_LEARNED.md",
    "TECH_DEBT.md",
)

EXPECTED_ADR_DOCS: tuple[str, ...] = (
    "README.md",
    "0000-use-madr-and-engineering-os.md",
    "DECISION_LOG.md",
)

EXPECTED_RESEARCH_DOCS: tuple[str, ...] = (
    "HYPOTHESES_AND_DISCOVERIES.md",
    "SOTA_LITERATURE.md",
)

VALID_RULE_TRIGGERS: frozenset[str] = frozenset({"always_on", "model_decision", "glob"})
VALID_HOOK_EVENTS: frozenset[str] = frozenset(
    {"SessionStart", "PreToolUse", "PostToolUse", "PreInvocation", "PostInvocation", "Stop"}
)
MATCHER_HOOK_EVENTS: frozenset[str] = frozenset({"PreToolUse", "PostToolUse"})
FLAT_HOOK_EVENTS: frozenset[str] = frozenset({"SessionStart", "PreInvocation", "PostInvocation", "Stop"})
VALID_HOOK_MATCHER_KEYS: frozenset[str] = frozenset({"matcher", "hooks"})
VALID_HOOK_HANDLER_KEYS: frozenset[str] = frozenset({"type", "command", "timeout"})
VALID_PRE_TOOL_DECISIONS: frozenset[str] = frozenset(
    {"allow", "auto_approve", "deny", "ask", "force_ask", "deny_unless_prior_grant"}
)
VALID_PRE_TOOL_STDOUT_KEYS: frozenset[str] = frozenset({"decision", "reason", "overwrite", "permissionOverrides"})
COGNITIVE_BIAS_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Confirmation Bias", r"Confirmation\s+Bias"),
    ("Sunk Cost", r"Sunk\s+Cost"),
    ("Anchoring", r"\bAnchoring\b"),
    ("Availability", r"\bAvailability\b"),
    ("Overconfidence", r"Overconfidence"),
    ("Status Quo", r"Status\s+Quo"),
    ("Optimism Bias", r"Optimism\s+Bias"),
    ("Hindsight", r"\bHindsight\b"),
    ("Premature Optimization", r"Premature\s+Optimization"),
)
KAC_SECTIONS: frozenset[str] = frozenset({"Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"})
VALID_ADR_STATUSES: frozenset[str] = frozenset({"proposed", "accepted", "rejected", "deprecated", "superseded"})

KEBAB_CASE_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
CONVENTIONAL_COMMIT_RE = re.compile(
    r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9._/-]+\))?!?: .{1,72}$"
)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NEGATIVE_TRIGGER_RE = re.compile(
    r"(do not use|not for|do not invoke|avoid using|don't use|never use|instead of|use .+ instead)",
    re.IGNORECASE,
)

AGENTS_MD_MAX_BYTES = 8_000
RULE_FILE_MAX_BYTES = 16_000
ALWAYS_ON_AGGREGATE_MAX_BYTES = 20_000
RULE_DESCRIPTION_MAX_CHARS = 240
SKILL_MAX_LINES = 400
SKILL_MAX_BYTES = 20_000
SKILL_DESCRIPTION_MAX_CHARS = 1_024
SKILL_NAME_MAX_CHARS = 64
ANTIGRAVITY_HARD_FILE_CAP_BYTES = 24_000
ANTIGRAVITY_RULES_TOKEN_BUDGET = 20_000
ANTIGRAVITY_CUSTOMIZATION_TOKEN_BUDGET = 20_000

RETIRED_FILE_TOOLS: frozenset[str] = frozenset({"write_to_file", "replace_file_content", "multi_replace_file_content"})
ACTIVE_FILE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file"})

MUTABLE_DIRS: tuple[str, ...] = (".agents", "docs", ".githooks", ".github")
MUTABLE_ROOT_FILES: tuple[str, ...] = (
    "AGENTS.md",
    "CLAUDE.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "README.md",
    "pyproject.toml",
    "CITATION.cff",
    ".zenodo.json",
    ".gitignore",
    "llms.txt",
    "llms-full.txt",
    "LICENSE",
    "PROJECT.md",
    "rust-toolchain.toml",
    "Dockerfile",
)
SYMLINK_READONLY_DIRS: tuple[str, ...] = (
    "event_jepa_cube",
    "rust",
    "lean",
    "tests",
    "scripts",
    "examples",
    "paper",
    "reports",
    "deploy",
    ".well-known",
)

TECH_DEBT_FIELD_PATTERNS: dict[str, str] = {
    "status": r"status",
    "date_commit": r"date|commit|ref|sha|chosen",
    "fowler_quadrant": r"quadrant|fowler",
    "context_rationale": r"context|rationale|why",
    "affected_files": r"affected|files|modules|scope",
    "ongoing_cost": r"cost|interest|drag|impact",
    "repayment_trigger": r"repayment|trigger|payback|condition",
    "owner_milestone": r"owner|target\s+milestone|milestone",
}

TECH_DEBT_CANONICAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("status", r"\bstatus\b"),
    ("date_commit", r"\b(?:date|commit|ref|sha|introduced|logged|chosen)\b"),
    ("fowler_quadrant", r"\b(?:fowler|quadrant)\b"),
    ("context_rationale", r"\b(?:context|rationale|reason|why)\b"),
    ("affected_files", r"\b(?:affected|files?|modules?|paths?|scope|locations?)\b"),
    ("ongoing_cost", r"\b(?:cost|interest|drag|impact|risk)\b"),
    ("repayment_trigger", r"\b(?:repayment|trigger|payback|condition|exit\s+criteria)\b"),
    ("owner_milestone", r"\b(?:owner|target\s+milestone|milestone|target)\b"),
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontmatterResult:
    """Result of stdlib-only YAML frontmatter parsing."""

    has_frontmatter: bool
    data: dict[str, Any]
    raw_lines: dict[str, str]
    raw_frontmatter: str
    body: str
    errors: tuple[str, ...]


@dataclass(frozen=True)
class MarkdownLink:
    """Resolved relative Markdown link."""

    source_file: Path
    line_number: int
    label: str
    raw_target: str
    clean_target: str
    resolved_path: Path
    exists: bool


@dataclass(frozen=True)
class CommandResult:
    """Result of running a subprocess command."""

    args: tuple[str, ...]
    cwd: Path
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    parsed_json: Any = None
    json_error: str | None = None


@dataclass(frozen=True)
class HookRunResult:
    """Result of invoking an Antigravity PreToolUse hook script."""

    returncode: int
    stdout: str
    stderr: str
    parsed_json: dict[str, Any] | None
    json_error: str | None
    unknown_keys: tuple[str, ...]
    timed_out: bool = False


# ---------------------------------------------------------------------------
# Root Resolution & Isolation Helpers
# ---------------------------------------------------------------------------


def get_repo_root() -> Path:
    """Resolve the repository root under test, honoring JCUBE_E2E_ROOT override."""
    for env_name in (REPO_ROOT_ENV, REPO_ROOT_FALLBACK_ENV):
        val = os.environ.get(env_name, "").strip()
        if val:
            return Path(val).resolve()
    return DEFAULT_REPO_ROOT.resolve()


def isolated_cargo_target_dir(repo_root: Path) -> Path:
    """Return an external CARGO_TARGET_DIR guaranteed outside repo_root."""
    override = os.environ.get(CARGO_TARGET_ENV, "").strip()
    if override:
        return Path(override).resolve()
    repo_hash = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:12]
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(tempfile.gettempdir()) / f"jcube_e2e_cargo_target_{uid}" / repo_hash


# ---------------------------------------------------------------------------
# Pure-Stdlib YAML Frontmatter Parser
# ---------------------------------------------------------------------------


def _split_inline_yaml_list(inner: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in inner:
        if escaped:
            current.append(ch)
            escaped = False
            continue
        if ch == "\\" and quote == '"':
            escaped = True
            current.append(ch)
            continue
        if quote is not None:
            if ch == quote:
                quote = None
            else:
                current.append(ch)
            continue
        if ch in ('"', "'"):
            quote = ch
            continue
        if ch == ",":
            token = "".join(current).strip()
            if token:
                items.append(token)
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        items.append(tail)
    return items


def _extract_inline_yaml_list_inner(val: str) -> str | None:
    if not val.startswith("["):
        return None
    quote: str | None = None
    escaped = False
    for idx in range(1, len(val)):
        ch = val[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote == '"':
            escaped = True
            continue
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
            continue
        if ch == "]":
            if re.match(r"^(?:\s+#.*)?$", val[idx + 1 :]):
                return val[1:idx]
            return None
    return None


def _decode_yaml_scalar(key: str, raw_val: str, errors: list[str]) -> Any:
    val = raw_val.strip()
    if not val:
        return ""
    inline_inner = _extract_inline_yaml_list_inner(val)
    if inline_inner is not None:
        return _split_inline_yaml_list(inline_inner)
    if val.startswith('"'):
        m = re.match(r'^"((?:[^"\\]|\\.)*)"(?:\s+#.*)?$', val)
        if not m:
            errors.append(f"Unclosed double-quoted string for '{key}'")
            return val.strip('"')
        inner = m.group(1)
        return re.sub(
            r'\\(["\\nt])',
            lambda esc: {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}[esc.group(1)],
            inner,
        )
    if val.startswith("'"):
        m = re.match(r"^'((?:[^']|'')*)'(?:\s+#.*)?$", val)
        if not m:
            errors.append(f"Unclosed single-quoted string for '{key}'")
            return val.strip("'")
        return m.group(1).replace("''", "'")

    unquoted = re.sub(r"\s+#.*$", "", val).strip()
    if unquoted.startswith(("*", "&")):
        errors.append(f"YAML alias/anchor hazard: unquoted value for '{key}' starts with '{unquoted[0]}'")
    if unquoted in ("true", "True", "TRUE"):
        return True
    if unquoted in ("false", "False", "FALSE"):
        return False
    if unquoted in ("null", "Null", "NULL", "~"):
        return None
    if re.match(r"^-?\d+$", unquoted):
        return int(unquoted)
    return unquoted


def parse_frontmatter(text: str) -> FrontmatterResult:
    """Parse leading YAML frontmatter delimited by --- lines without third-party dependencies."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or not re.match(r"^---\s*$", lines[0]):
        return FrontmatterResult(
            has_frontmatter=False,
            data={},
            raw_lines={},
            raw_frontmatter="",
            body=normalized,
            errors=(),
        )

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if re.match(r"^(---|\.\.\.)\s*$", lines[idx]):
            closing_idx = idx
            break

    if closing_idx is None:
        return FrontmatterResult(
            has_frontmatter=True,
            data={},
            raw_lines={},
            raw_frontmatter="\n".join(lines[1:]),
            body="",
            errors=("Unclosed YAML frontmatter delimiter",),
        )

    fm_lines = lines[1:closing_idx]
    body = "\n".join(lines[closing_idx + 1 :])
    data: dict[str, Any] = {}
    raw_lines: dict[str, str] = {}
    errors: list[str] = []

    i = 0
    current_key: str | None = None
    while i < len(fm_lines):
        line = fm_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        # Block list item under current_key
        list_match = re.match(r"^\s*-\s+(.*)$", line)
        if list_match and current_key is not None:
            item_val = _decode_yaml_scalar(current_key, list_match.group(1), errors)
            existing = data.get(current_key)
            if isinstance(existing, list):
                existing.append(item_val)
            else:
                data[current_key] = [item_val]
            i += 1
            continue

        key_match = re.match(r"^([A-Za-z0-9_-]+)\s*:(.*)$", line)
        if not key_match:
            if line.startswith((" ", "\t")) and current_key is not None and isinstance(data.get(current_key), str):
                data[current_key] = f"{data[current_key]} {stripped}".strip()
                i += 1
                continue
            errors.append(f"Malformed YAML frontmatter line {i + 2}: {line!r}")
            i += 1
            continue

        key = key_match.group(1)
        raw_val = key_match.group(2).strip()
        if key in data:
            errors.append(f"Duplicate YAML frontmatter key: {key}")
        raw_lines[key] = raw_val
        current_key = key

        # YAML block scalar (|, |-, |+, >, >-, >+)
        if raw_val in ("|", "|-", "|+", ">", ">-", ">+"):
            block_lines: list[str] = []
            j = i + 1
            block_indent: int | None = None
            while j < len(fm_lines):
                sub = fm_lines[j]
                if not sub.strip():
                    block_lines.append("")
                    j += 1
                    continue
                indent = len(sub) - len(sub.lstrip(" "))
                if indent == 0:
                    break
                if block_indent is None:
                    block_indent = indent
                block_lines.append(sub[min(indent, block_indent) :])
                j += 1
            if raw_val.startswith(">"):
                data[key] = " ".join(part.strip() for part in block_lines if part.strip()).strip()
            else:
                data[key] = "\n".join(block_lines).strip()
            i = j
            continue

        if raw_val == "":
            data[key] = ""
        else:
            data[key] = _decode_yaml_scalar(key, raw_val, errors)
        i += 1

    return FrontmatterResult(
        has_frontmatter=True,
        data=data,
        raw_lines=raw_lines,
        raw_frontmatter="\n".join(fm_lines),
        body=body,
        errors=tuple(errors),
    )


def validate_globs_field(fm: FrontmatterResult) -> tuple[bool, str]:
    """Validate Contract #1 globs field (must be a quoted comma-separated string, never list or unquoted *)."""
    if "globs" not in fm.data:
        return False, "Missing 'globs' field on trigger: glob rule"
    val = fm.data["globs"]
    if isinstance(val, list):
        return False, "globs must be a quoted comma-separated string, not a YAML list"
    if not isinstance(val, str) or not val.strip():
        return False, "globs must be a non-empty quoted string"
    raw = fm.raw_lines.get("globs", "").strip()
    raw_no_comment = re.sub(r"\s+#.*$", "", raw).strip()
    if not (
        (raw_no_comment.startswith('"') and raw_no_comment.endswith('"') and len(raw_no_comment) >= 2)
        or (raw_no_comment.startswith("'") and raw_no_comment.endswith("'") and len(raw_no_comment) >= 2)
    ):
        return False, f"globs must be quoted in YAML frontmatter, got raw={raw!r}"
    for err in fm.errors:
        if "alias/anchor hazard" in err and "globs" in err:
            return False, err
    tokens = [tok.strip() for tok in val.split(",")]
    if not tokens or any(not tok for tok in tokens):
        return False, f"globs contains empty comma-separated token: {val!r}"
    return True, ""


def _single_glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a POSIX glob pattern (supporting **/ matching 0+ dirs) into a regex."""
    pat = re.sub(r"^(?:\./)+", "", pattern.strip()).lstrip("/")
    out: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        if pat[i : i + 3] == "**/":
            out.append("(?:.*/)?")
            i += 3
        elif pat[i : i + 2] == "**":
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        elif pat[i] == "[":
            end = pat.find("]", i + 1)
            if end == -1:
                out.append(re.escape(pat[i]))
                i += 1
            else:
                out.append(pat[i : end + 1])
                i = end + 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def glob_matches_path(globs_str: str, rel_path: str) -> bool:
    """Check whether any pattern in a comma-separated Antigravity globs string matches rel_path."""
    normalized_path = re.sub(r"^(?:\./)+", "", rel_path.replace("\\", "/")).lstrip("/")
    for raw_pattern in globs_str.split(","):
        pattern = raw_pattern.strip()
        if not pattern:
            continue
        regex = _single_glob_to_regex(pattern)
        if regex.match(normalized_path):
            return True
        if "/" not in pattern and regex.match(Path(normalized_path).name):
            return True
    return False


# ---------------------------------------------------------------------------
# Markdown & Link Inspection Helpers
# ---------------------------------------------------------------------------


def strip_fenced_code_blocks(text: str) -> str:
    """Replace lines inside ``` or ~~~ fenced code blocks with empty lines preserving line count."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in lines:
        stripped = line.lstrip()
        if not in_fence:
            m = re.match(r"^(`{3,}|~{3,})", stripped)
            if m:
                in_fence = True
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                out.append("")
                continue
            out.append(line)
        else:
            if re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped):
                in_fence = False
            out.append("")
    return "\n".join(out)


_URL_SCHEME_RE = re.compile(r"^(https?|mailto|tel|ftp|data|javascript|file):", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)]+)\)")


def extract_relative_links(md_path: Path, *, repo_root: Path | None = None) -> list[MarkdownLink]:
    """Extract and resolve all non-URL, non-anchor relative Markdown links in md_path."""
    text = md_path.read_text(encoding="utf-8")
    stripped = strip_fenced_code_blocks(text)
    links: list[MarkdownLink] = []
    for line_no, raw_line in enumerate(stripped.split("\n"), start=1):
        masked = re.sub(r"(`+)(?:(?!\1).)*\1", "", raw_line)
        for match in _MD_LINK_RE.finditer(masked):
            label = match.group(1).strip()
            raw_target = match.group(2).strip()
            if not raw_target or raw_target.startswith("#") or _URL_SCHEME_RE.match(raw_target):
                continue
            cleaned = raw_target
            if cleaned.startswith("<") and ">" in cleaned:
                cleaned = cleaned[1 : cleaned.index(">")]
            else:
                cleaned = cleaned.split()[0]
            cleaned = cleaned.split("#", 1)[0].split("?", 1)[0].strip()
            if not cleaned:
                continue
            if cleaned.startswith("/") and repo_root is not None:
                resolved = (repo_root / cleaned.lstrip("/")).resolve()
            else:
                resolved = (md_path.parent / cleaned).resolve()
            links.append(
                MarkdownLink(
                    source_file=md_path,
                    line_number=line_no,
                    label=label,
                    raw_target=raw_target,
                    clean_target=cleaned,
                    resolved_path=resolved,
                    exists=resolved.exists(),
                )
            )
    return links


def estimate_tokens(text: str) -> int:
    """Conservative Antigravity-aligned UTF-8 byte token estimate (~4 bytes/token)."""
    if not text:
        return 0
    return math.ceil(len(text.encode("utf-8")) / 4)


def measure_customization_budgets(repo_root: Path) -> dict[str, int]:
    """Measure Antigravity rules budget and shared customization metadata budget."""
    agents_md = repo_root / "AGENTS.md"
    agents_md_text = agents_md.read_text(encoding="utf-8") if agents_md.is_file() else ""
    agents_md_bytes = len(agents_md_text.encode("utf-8"))
    agents_md_tokens = estimate_tokens(agents_md_text)

    always_on_rules_bytes = 0
    always_on_rules_tokens = 0
    model_decision_desc_tokens = 0
    rules_dir = repo_root / ".agents" / "rules"
    if rules_dir.is_dir():
        for rule_file in sorted(rules_dir.glob("*.md")):
            content = rule_file.read_text(encoding="utf-8")
            fm = parse_frontmatter(content)
            trigger = fm.data.get("trigger")
            if trigger == "always_on":
                always_on_rules_bytes += len(content.encode("utf-8"))
                always_on_rules_tokens += estimate_tokens(content)
            elif trigger == "model_decision":
                desc = str(fm.data.get("description", ""))
                model_decision_desc_tokens += estimate_tokens(f"- .agents/rules/{rule_file.name}: {desc}\n")

    skills_metadata_tokens = 0
    skills_metadata_bytes = 0
    skills_dir = repo_root / ".agents" / "skills"
    if skills_dir.is_dir():
        for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
            fm = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            name = str(fm.data.get("name", skill_md.parent.name))
            desc = str(fm.data.get("description", ""))
            entry = f"{name} (.agents/skills/{skill_md.parent.name}/SKILL.md): {desc}\n"
            skills_metadata_bytes += len(entry.encode("utf-8"))
            skills_metadata_tokens += estimate_tokens(entry)

    agents_metadata_tokens = 0
    agents_metadata_bytes = 0
    agents_dir = repo_root / ".agents" / "agents"
    if agents_dir.is_dir():
        for agent_md in sorted(agents_dir.glob("*.md")):
            fm = parse_frontmatter(agent_md.read_text(encoding="utf-8"))
            name = str(fm.data.get("name", agent_md.stem))
            desc = str(fm.data.get("description", ""))
            entry = f"{name} (.agents/agents/{agent_md.name}): {desc}\n"
            agents_metadata_bytes += len(entry.encode("utf-8"))
            agents_metadata_tokens += estimate_tokens(entry)

    total_always_on_bytes = agents_md_bytes + always_on_rules_bytes
    total_always_on_tokens = agents_md_tokens + always_on_rules_tokens + model_decision_desc_tokens
    total_customization_metadata_bytes = skills_metadata_bytes + agents_metadata_bytes
    total_customization_metadata_tokens = skills_metadata_tokens + agents_metadata_tokens

    return {
        "agents_md_bytes": agents_md_bytes,
        "agents_md_tokens": agents_md_tokens,
        "always_on_rules_bytes": always_on_rules_bytes,
        "always_on_rules_tokens": always_on_rules_tokens,
        "model_decision_desc_tokens": model_decision_desc_tokens,
        "total_always_on_bytes": total_always_on_bytes,
        "total_always_on_tokens": total_always_on_tokens,
        "skills_metadata_tokens": skills_metadata_tokens,
        "agents_metadata_tokens": agents_metadata_tokens,
        "total_customization_metadata_bytes": total_customization_metadata_bytes,
        "total_customization_metadata_tokens": total_customization_metadata_tokens,
    }


def extract_ids(text: str, prefix: str, *, ignore_code_blocks: bool = True) -> list[str]:
    """Return ordered unique canonical IDs matching <prefix>-NNN."""
    source = strip_fenced_code_blocks(text) if ignore_code_blocks else text
    seen: set[str] = set()
    ordered: list[str] = []
    for match in re.finditer(rf"\b{re.escape(prefix)}-\d{{3}}\b", source):
        token = match.group(0)
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def extract_defined_ids(text: str, prefix: str) -> list[str]:
    """Extract primary definition occurrences of <prefix>-NNN to detect duplicates without TOC-vs-heading collisions."""
    source = strip_fenced_code_blocks(text)
    heading_defs: list[str] = []
    table_defs: list[str] = []
    bullet_defs: list[str] = []
    heading_re = re.compile(rf"^\s*#{{2,6}}\s+(?:`|\*\*|\*)?({re.escape(prefix)}-\d{{3}})\b")
    table_re = re.compile(rf"^\s*\|\s*(?:`|\*\*|\*)?({re.escape(prefix)}-\d{{3}})\b")
    bullet_re = re.compile(rf"^\s*[-*]\s+\*\*({re.escape(prefix)}-\d{{3}})\b")
    for line in source.split("\n"):
        if m := heading_re.match(line):
            heading_defs.append(m.group(1))
        elif m := table_re.match(line):
            table_defs.append(m.group(1))
        elif m := bullet_re.match(line):
            bullet_defs.append(m.group(1))
    if heading_defs:
        return heading_defs
    if table_defs:
        return table_defs
    return bullet_defs


def extract_markdown_headings(text: str) -> list[tuple[int, str]]:
    """Return (level, title) tuples for Markdown headings outside fenced code blocks."""
    source = strip_fenced_code_blocks(text)
    headings: list[tuple[int, str]] = []
    for line in source.split("\n"):
        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line)
        if m:
            headings.append((len(m.group(1)), m.group(2).strip()))
    return headings


def extract_imports_from_python(path: Path) -> set[str]:
    """Collect top-level imported module names from a Python file via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def missing_regex_patterns(
    text: str,
    patterns: Sequence[tuple[str, str]],
    *,
    flags: int = re.IGNORECASE | re.MULTILINE,
) -> list[str]:
    """Return labels of patterns not matched in text."""
    missing: list[str] = []
    for label, pattern in patterns:
        if not re.search(pattern, text, flags):
            missing.append(label)
    return missing


def read_skill_bundle_text(skill_dir: Path) -> str:
    """Concatenate SKILL.md and all references/*.md in skill_dir for progressive-disclosure checks."""
    parts: list[str] = []
    skill_md = skill_dir / "SKILL.md"
    if skill_md.is_file():
        parts.append(skill_md.read_text(encoding="utf-8"))
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        for ref in sorted(refs_dir.rglob("*.md")):
            parts.append(ref.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def extract_cited_repo_paths(text: str) -> list[str]:
    """Extract concrete repo-relative paths cited in backticks (skipping globs and placeholders)."""
    source = strip_fenced_code_blocks(text)
    prefixes = (
        "event_jepa_cube/",
        "rust/",
        "lean/",
        "tests/",
        "docs/",
        ".github/",
        ".agents/",
        ".githooks/",
        "paper/",
        "pyproject.toml",
        "CITATION.cff",
        "CHANGELOG.md",
        "AGENTS.md",
        "README.md",
    )
    found: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"`([^`\n]+)`", source):
        candidate = match.group(1).strip()
        if any(ch in candidate for ch in (" ", "*", "?", "<", ">", "{", "}", "$", "|", "...")):
            continue
        candidate = re.sub(r"::[^\s`'\"]+$", "", candidate)
        candidate = re.sub(r"(:\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*|#L\d+(?:-L\d+)?)$", "", candidate).rstrip(".,;:")
        if not candidate or candidate.endswith("/"):
            continue
        if any(candidate == p or candidate.startswith(p) for p in prefixes):
            if candidate not in seen:
                seen.add(candidate)
                found.append(candidate)
    return found


_KAC_HISTORICAL_HEADING_RE = re.compile(r"^(Added|Changed|Deprecated|Removed|Fixed|Security)(?:\s+\([^)]+\))?$")


def find_invalid_changelog_headings(text: str) -> tuple[list[str], list[str]]:
    """Return (all_subsection_headings, invalid_headings) enforcing exact KAC in Unreleased and >=0.5.0."""
    all_headings: list[str] = []
    invalid: list[str] = []
    strict_section = True
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("## ["):
            if stripped.startswith("## [Unreleased]"):
                strict_section = True
            else:
                m_ver = re.match(r"^## \[(\d+)\.(\d+)\.(\d+)\]", stripped)
                if m_ver:
                    ver = (int(m_ver.group(1)), int(m_ver.group(2)), int(m_ver.group(3)))
                    strict_section = ver >= (0, 5, 0)
                else:
                    strict_section = True
        elif raw_line.startswith("### "):
            sec = raw_line[4:].strip()
            all_headings.append(sec)
            if strict_section:
                if sec not in KAC_SECTIONS:
                    invalid.append(sec)
            elif not _KAC_HISTORICAL_HEADING_RE.match(sec):
                invalid.append(sec)
    return all_headings, invalid


# ---------------------------------------------------------------------------
# Per-Entry Governance Document Parsers (TECH_DEBT.md & INVARIANTS.md)
# ---------------------------------------------------------------------------

_MD_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
_MD_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
_TD_ENTRY_HEADING_RE = re.compile(r"^(#{2,4})\s+(?:\d+\.\s+)?(?:`|\*\*|\*|\[)?(TD-\d{3})\b")
_INV_ENTRY_HEADING_RE = re.compile(r"^(#{2,4})\s+(?:\d+\.\s+)?(?:`|\*\*|\*|\[)?(INV-\d{3})\b")
_TD_BULLET_FIELD_RE = re.compile(
    r"^\s*(?:[-*]|\d+\.)\s*(?:\*\*|__)?([^:\n*]+?)(?::\s*(?:\*\*|__)|(?:\*\*|__)?\s*:)\s*(.*)$"
)
_TD_BOLD_FIELD_RE = re.compile(r"^\s*(?:\*\*|__)([^:\n*]+?)(?::\s*(?:\*\*|__)|(?:\*\*|__)\s*:)\s*(.*)$")

_INV_LOCUS_EVIDENCE_RE = re.compile(
    r"(?:Tier\s*[1-5]|`[^`]+`|\[REVIEW-ONLY\]|\bTD-\d{3}\b|"
    r"\b(?:pyproject\.toml|Cargo\.toml|ci\.yml|hooks\.json|AGENTS\.md|INVARIANTS\.md|TECH_DEBT\.md)\b|"
    r"[A-Za-z0-9_./-]+\.(?:py|rs|lean|toml|yml|yaml|json|md|sh)\b|"
    r"\b(?:cargo|pytest|ruff|mypy|lake\s+build|git\s+check-ignore)\b)",
    re.IGNORECASE,
)
_INV_CONCRETE_LOCUS_RE = re.compile(
    r"(?:`[^`]+`|\[REVIEW-ONLY\]|\bTD-\d{3}\b|"
    r"[A-Za-z0-9_./-]+\.(?:py|rs|lean|toml|yml|yaml|json|md|sh)\b|"
    r"\b(?:cargo|pytest|ruff|mypy|lake\s+build|git\s+check-ignore)\b)",
    re.IGNORECASE,
)
_INV_TIER_OR_ENFORCEMENT_RE = re.compile(
    r"(?:Tier\s*[1-5]|Enforcement|Locus|\[REVIEW-ONLY\]|\bTD-\d{3}\b|"
    r"Formal\s+Proof|DbC|PBT|Fitness\s+Function|Review(?:.{0,45}Gate|[- ]Only)|Code\s+Review)",
    re.IGNORECASE,
)


def _split_md_table_row(line: str) -> list[str]:
    """Split a Markdown table row on unescaped pipe delimiters, preserving escaped \\| inside cells."""
    return [c.strip() for c in _MD_UNESCAPED_PIPE_RE.split(line.strip().strip("|"))]


_TD_RANGE_HEADING_RE = re.compile(r"\bTD-\d{3}`?\s*(?:[-–—]+|\.\.|to)\s*`?TD-\d{3}\b", re.IGNORECASE)
_INV_RANGE_HEADING_RE = re.compile(r"\bINV-\d{3}`?\s*(?:[-–—]+|\.\.|to)\s*`?INV-\d{3}\b", re.IGNORECASE)


def _match_td_entry_heading(line: str) -> re.Match[str] | None:
    m = _TD_ENTRY_HEADING_RE.match(line)
    if m and _TD_RANGE_HEADING_RE.search(line) is None:
        return m
    return None


def _match_inv_entry_heading(line: str) -> re.Match[str] | None:
    m = _INV_ENTRY_HEADING_RE.match(line)
    if m and _INV_RANGE_HEADING_RE.search(line) is None:
        return m
    return None


def _match_td_field_keys(label: str) -> list[str]:
    cleaned = label.strip("*_` ")
    return [key for key, pat in TECH_DEBT_CANONICAL_FIELDS if re.search(pat, cleaned, re.IGNORECASE)]


def _clean_td_field_value(key: str, label: str, val: str) -> str:
    cleaned = val.strip()
    if key == "status" and re.search(r"\bid\b", label, re.IGNORECASE):
        cleaned = re.sub(r"\bTD-\d{3}\b", "", cleaned).strip(" \t-—–:|/(),`*")
    else:
        cleaned = cleaned.strip(" \t-—–")
    return cleaned


def _assign_td_field(entry: dict[str, str], label: str, val: str) -> None:
    for key in _match_td_field_keys(label):
        effective = _clean_td_field_value(key, label, val)
        if effective:
            if key in entry and entry[key]:
                entry[key] = f"{entry[key]}; {effective}"
            else:
                entry[key] = effective


def _parse_md_tables(lines: list[str]) -> list[tuple[list[str], list[list[str]]]]:
    """Extract all (header_cells, data_rows) Markdown tables from lines."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip().startswith("|") and i + 1 < n and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_md_table_row(lines[i])
            rows: list[list[str]] = []
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                if not _MD_TABLE_SEP_RE.match(lines[j]):
                    rows.append(_split_md_table_row(lines[j]))
                j += 1
            tables.append((headers, rows))
            i = j
            continue
        i += 1
    return tables


def parse_tech_debt_entries(text: str) -> list[dict[str, str]]:
    """Format-adaptively parse per-entry TD-NNN records from heading subsections or Markdown tables."""
    source = strip_fenced_code_blocks(text)
    lines = source.split("\n")

    # 1. Heading-delimited TD-NNN entries (## / ### / ####)
    heading_starts: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        m = _match_td_entry_heading(line)
        if m:
            heading_starts.append((idx, len(m.group(1)), m.group(2)))

    heading_entries: list[dict[str, str]] = []
    for start_idx, level, td_id in heading_starts:
        end_idx = len(lines)
        for j in range(start_idx + 1, len(lines)):
            if re.match(rf"^#{{1,{level}}}\s+", lines[j]) or _match_td_entry_heading(lines[j]):
                end_idx = j
                break
        block = lines[start_idx + 1 : end_idx]
        entry: dict[str, str] = {"id": td_id}
        b_idx = 0
        while b_idx < len(block):
            bline = block[b_idx]
            m_field = _TD_BULLET_FIELD_RE.match(bline) or _TD_BOLD_FIELD_RE.match(bline)
            if m_field:
                label = m_field.group(1).strip()
                val = m_field.group(2).strip()
                if not val:
                    cont: list[str] = []
                    k = b_idx + 1
                    while k < len(block) and (block[k].startswith(("  ", "\t")) or not block[k].strip()):
                        if block[k].strip():
                            cont.append(block[k].strip().lstrip("-* ").strip())
                        k += 1
                    val = " ".join(cont).strip()
                    b_idx = k
                else:
                    b_idx += 1
                _assign_td_field(entry, label, val)
                continue
            if bline.strip().startswith("|") and not _MD_TABLE_SEP_RE.match(bline):
                cells = _split_md_table_row(bline)
                if len(cells) == 2:
                    _assign_td_field(entry, cells[0], cells[1])
            b_idx += 1
        heading_entries.append(entry)

    # 2. Markdown table TD-NNN rows
    table_entries: list[dict[str, str]] = []
    table_by_id: dict[str, dict[str, str]] = {}
    for headers, rows in _parse_md_tables(lines):
        if len(headers) < 3:
            continue
        has_td_rows = any(cells and re.search(r"\bTD-\d{3}\b", cells[0]) for cells in rows)
        if not has_td_rows:
            continue
        for cells in rows:
            if not cells:
                continue
            m_id = re.search(r"\b(TD-\d{3})\b", cells[0])
            if not m_id:
                continue
            row_entry: dict[str, str] = {"id": m_id.group(1)}
            for col_idx, hdr in enumerate(headers):
                if col_idx < len(cells):
                    _assign_td_field(row_entry, hdr, cells[col_idx])
            table_entries.append(row_entry)
            table_by_id[m_id.group(1)] = row_entry

    if heading_entries:
        # Merge per-entry summary-table fields if the exact same TD-NNN appears in both
        for entry in heading_entries:
            tbl_row = table_by_id.get(entry["id"])
            if tbl_row:
                for key, val in tbl_row.items():
                    if key != "id" and not entry.get(key) and val:
                        entry[key] = val
        return heading_entries

    if table_entries:
        return table_entries

    # 3. Fallback: bare bullet entries so caller sees missing fields on every stub
    bullet_entries: list[dict[str, str]] = []
    for line in lines:
        m_b = re.match(r"^\s*[-*]\s+.*\b(TD-\d{3})\b", line)
        if m_b:
            bullet_entries.append({"id": m_b.group(1)})
    return bullet_entries


def validate_tech_debt_entries(text: str, *, min_entries: int = 8) -> tuple[list[dict[str, str]], list[str]]:
    """Validate that TECH_DEBT.md defines >=min_entries unique TD-NNN records, each with all 8 mandatory fields."""
    entries = parse_tech_debt_entries(text)
    errors: list[str] = []
    if len(entries) < min_entries:
        errors.append(f"Expected >={min_entries} structured TD-NNN entries, found {len(entries)}")

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for entry in entries:
        td_id = entry["id"]
        if td_id in seen_ids:
            dup_ids.append(td_id)
        seen_ids.add(td_id)
        missing_fields = [key for key, _ in TECH_DEBT_CANONICAL_FIELDS if not entry.get(key)]
        if missing_fields:
            errors.append(f"{td_id} missing mandatory fields: {missing_fields}")
        else:
            fq = entry["fowler_quadrant"]
            if not (re.search(r"Deliberate|Inadvertent", fq, re.I) and re.search(r"Prudent|Reckless", fq, re.I)):
                errors.append(f"{td_id} Fowler Quadrant value lacks valid axis classification: {fq!r}")
    if dup_ids:
        errors.append(f"Duplicate TD-NNN definitions: {dup_ids}")
    return entries, errors


def parse_invariant_entries(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Format-adaptively parse per-invariant INV-NNN records and verify Enforcement Tier & Locus on every entry."""
    source = strip_fenced_code_blocks(text)
    lines = source.split("\n")

    # 1. Inspect Markdown tables containing INV-NNN rows
    inv_tables: list[dict[str, Any]] = []
    for headers, rows in _parse_md_tables(lines):
        inv_rows: list[tuple[str, list[str]]] = []
        for cells in rows:
            if cells:
                m_id = re.search(r"\b(INV-\d{3})\b", cells[0])
                if m_id:
                    inv_rows.append((m_id.group(1), cells))
        if not inv_rows:
            continue
        has_statement = any(re.search(r"\bstatement\b", h, re.IGNORECASE) for h in headers)
        enf_indices = [
            idx for idx, h in enumerate(headers) if re.search(r"enforcement|locus|verification", h, re.IGNORECASE)
        ]
        target_indices = [
            idx
            for idx, h in enumerate(headers)
            if re.search(r"enforcement|locus|verification|file|command|\btier\b", h, re.IGNORECASE)
        ]
        inv_tables.append(
            {
                "headers": headers,
                "col_count": len(headers),
                "has_statement": has_statement,
                "enf_indices": enf_indices,
                "target_indices": target_indices,
                "rows": inv_rows,
            }
        )

    # 2. Inspect heading-delimited INV-NNN subsections (## / ### / ####)
    heading_starts: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        m = _match_inv_entry_heading(line)
        if m:
            heading_starts.append((idx, len(m.group(1)), m.group(2)))

    heading_blocks: list[tuple[str, str]] = []
    for start_idx, level, inv_id in heading_starts:
        end_idx = len(lines)
        for j in range(start_idx + 1, len(lines)):
            if re.match(rf"^#{{1,{level}}}\s+", lines[j]) or _match_inv_entry_heading(lines[j]):
                end_idx = j
                break
        heading_blocks.append((inv_id, "\n".join(lines[start_idx + 1 : end_idx])))

    full_tables = [
        t
        for t in inv_tables
        if (t["col_count"] >= 5 and t["enf_indices"])
        or (not heading_blocks and (t["col_count"] >= 5 or t["has_statement"]))
    ]

    entries: list[dict[str, Any]] = []
    errors: list[str] = []

    if full_tables:
        for tbl in full_tables:
            if tbl["col_count"] < 5:
                errors.append(
                    f"Invariant registry table has only {tbl['col_count']} columns "
                    f"(expected >=5 including Enforcement Tier & Locus): {tbl['headers']}"
                )
            if not tbl["enf_indices"]:
                errors.append(f"Invariant registry table missing Enforcement/Locus header column: {tbl['headers']}")
            target_cols = sorted(set(tbl["enf_indices"] + tbl["target_indices"]))
            for inv_id, cells in tbl["rows"]:
                enf_text = " ".join(cells[c] for c in target_cols if c < len(cells)).strip()
                entries.append(
                    {
                        "id": inv_id,
                        "source_kind": "table",
                        "table_col_count": tbl["col_count"],
                        "enforcement": enf_text,
                    }
                )
                if tbl["col_count"] >= 5 and tbl["enf_indices"]:
                    if not enf_text or not _INV_LOCUS_EVIDENCE_RE.search(enf_text):
                        errors.append(f"{inv_id} table row missing concrete Enforcement Tier & Locus: {enf_text!r}")
        return entries, errors

    if heading_blocks:
        for inv_id, block_text in heading_blocks:
            enf_vals: list[str] = []
            for bline in block_text.splitlines():
                m_f = _TD_BULLET_FIELD_RE.match(bline) or _TD_BOLD_FIELD_RE.match(bline)
                if m_f and re.search(r"enforcement|locus|tier|verification", m_f.group(1), re.IGNORECASE):
                    enf_vals.append(m_f.group(2).strip())
            enf_text = " ".join(v for v in enf_vals if v).strip()
            entries.append({"id": inv_id, "source_kind": "heading", "enforcement": enf_text or block_text.strip()})
            if enf_vals:
                if not enf_text or not _INV_LOCUS_EVIDENCE_RE.search(enf_text):
                    errors.append(f"{inv_id} subsection Enforcement/Locus value lacks concrete locus: {enf_text!r}")
            else:
                if not (_INV_TIER_OR_ENFORCEMENT_RE.search(block_text) and _INV_CONCRETE_LOCUS_RE.search(block_text)):
                    errors.append(f"{inv_id} subsection missing explicit Enforcement Tier & concrete Locus")
        return entries, errors

    if inv_tables:
        # Only a <=4-column table without Statement and without subsections exists
        for tbl in inv_tables:
            errors.append(
                f"Invariant table has only {tbl['col_count']} columns without full entries or Enforcement/Locus: "
                f"{tbl['headers']}"
            )
            for inv_id, _ in tbl["rows"]:
                entries.append(
                    {"id": inv_id, "source_kind": "table", "table_col_count": tbl["col_count"], "enforcement": ""}
                )
        return entries, errors

    # 3. Fallback: bullet/prose INV-NNN entries (must each carry explicit enforcement tier & concrete locus)
    i = 0
    while i < len(lines):
        m_b = re.match(r"^\s*[-*]\s+.*\b(INV-\d{3})\b", lines[i])
        if m_b:
            inv_id = m_b.group(1)
            chunk = [lines[i]]
            j = i + 1
            while j < len(lines) and (lines[j].startswith(("  ", "\t")) or not lines[j].strip()):
                if not lines[j].strip():
                    if j + 1 < len(lines) and not lines[j + 1].startswith(("  ", "\t")):
                        break
                else:
                    chunk.append(lines[j])
                j += 1
            block_text = "\n".join(chunk)
            entries.append({"id": inv_id, "source_kind": "bullet", "enforcement": block_text.strip()})
            if not (_INV_TIER_OR_ENFORCEMENT_RE.search(block_text) and _INV_CONCRETE_LOCUS_RE.search(block_text)):
                errors.append(f"{inv_id} prose/bullet entry missing explicit Enforcement Tier & concrete Locus")
            i = j
            continue
        i += 1

    if not entries:
        errors.append("No structured INV-NNN entries found in INVARIANTS.md")
    return entries, errors


def validate_invariant_entries(text: str, *, min_entries: int = 12) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate that INVARIANTS.md defines >=min_entries unique INV-NNN records with per-entry Enforcement & Locus."""
    entries, errors = parse_invariant_entries(text)
    unique_ids = list(dict.fromkeys(e["id"] for e in entries))
    if len(unique_ids) < min_entries:
        errors.append(f"Expected >={min_entries} structured INV-NNN entries, found {len(unique_ids)}")
    return entries, errors


# ---------------------------------------------------------------------------
# Hooks Schema & Subprocess Execution Helpers
# ---------------------------------------------------------------------------


def validate_hooks_json_schema(data: Any) -> list[str]:
    """Validate .agents/hooks.json against Contract #3 (Antigravity protojson schema)."""
    errors: list[str] = []
    if not isinstance(data, dict) or not data:
        return ["hooks.json root must be a non-empty JSON object of named hook groups"]

    for group_name, group_val in data.items():
        if not isinstance(group_name, str) or not group_name.strip():
            errors.append("Hook group key must be a non-empty string")
            continue
        if not isinstance(group_val, dict):
            errors.append(f"Hook group '{group_name}' must be a JSON object")
            continue
        for key, val in group_val.items():
            if key == "enabled":
                if not isinstance(val, bool):
                    errors.append(f"Hook group '{group_name}'.enabled must be boolean")
                continue
            if key not in VALID_HOOK_EVENTS:
                errors.append(f"Hook group '{group_name}' contains unknown event key '{key}'")
                continue
            if not isinstance(val, list):
                errors.append(f"Hook event '{group_name}.{key}' must be a list")
                continue
            if key in MATCHER_HOOK_EVENTS:
                for idx, entry in enumerate(val):
                    if not isinstance(entry, dict):
                        errors.append(f"{group_name}.{key}[{idx}] must be an object with matcher and hooks")
                        continue
                    unknown_entry_keys = sorted(set(entry.keys()) - VALID_HOOK_MATCHER_KEYS)
                    if unknown_entry_keys:
                        errors.append(
                            f"{group_name}.{key}[{idx}] contains unknown protojson keys: {unknown_entry_keys}"
                        )
                    if "matcher" not in entry or not isinstance(entry["matcher"], str) or not entry["matcher"].strip():
                        errors.append(f"{group_name}.{key}[{idx}] missing valid string 'matcher'")
                    else:
                        try:
                            re.compile(entry["matcher"])
                        except re.error as exc:
                            errors.append(f"{group_name}.{key}[{idx}] invalid regex matcher: {exc}")
                    hooks_list = entry.get("hooks")
                    if not isinstance(hooks_list, list) or not hooks_list:
                        errors.append(f"{group_name}.{key}[{idx}] missing non-empty 'hooks' list")
                        continue
                    for h_idx, handler in enumerate(hooks_list):
                        _validate_hook_handler(handler, f"{group_name}.{key}[{idx}].hooks[{h_idx}]", errors)
            elif key in FLAT_HOOK_EVENTS:
                for idx, handler in enumerate(val):
                    if isinstance(handler, dict) and ("matcher" in handler or "hooks" in handler):
                        errors.append(f"{group_name}.{key}[{idx}] must be a flat handler object (no matcher wrapper)")
                        continue
                    _validate_hook_handler(handler, f"{group_name}.{key}[{idx}]", errors)
    return errors


def _validate_hook_handler(handler: Any, loc: str, errors: list[str]) -> None:
    if not isinstance(handler, dict):
        errors.append(f"{loc} must be an object")
        return
    unknown_handler_keys = sorted(set(handler.keys()) - VALID_HOOK_HANDLER_KEYS)
    if unknown_handler_keys:
        errors.append(f"{loc} contains unknown protojson keys: {unknown_handler_keys}")
    if "command" not in handler or not isinstance(handler["command"], str) or not handler["command"].strip():
        errors.append(f"{loc} missing non-empty string 'command'")
    if "type" in handler and handler["type"] != "command":
        errors.append(f"{loc} has unsupported type={handler['type']!r}")
    if "timeout" in handler:
        timeout_val = handler["timeout"]
        if isinstance(timeout_val, bool) or not isinstance(timeout_val, (int, float)) or timeout_val <= 0:
            errors.append(f"{loc} has invalid timeout={timeout_val!r}")


def make_pre_tool_payload(
    tool_name: str,
    args: dict[str, Any],
    *,
    cwd: Path | str | None = None,
    step_idx: int = 1,
) -> dict[str, Any]:
    """Construct exact official Antigravity camelCase protojson PreToolUse stdin payload."""
    cwd_path = Path(cwd) if cwd is not None else Path("/tmp/jcube")
    return {
        "conversationId": "e2e-conv-0001",
        "workspacePaths": [str(cwd_path)],
        "transcriptPath": str(cwd_path / ".agents" / "teamwork" / "transcript.jsonl"),
        "artifactDirectoryPath": str(cwd_path / ".agents" / "teamwork" / "artifacts"),
        "modelName": "auto",
        "lastUserInput": "Run Antigravity E2E guardrail probe",
        "hookEventName": "PreToolUse",
        "cwd": str(cwd_path),
        "stepIdx": step_idx,
        "toolCall": {
            "id": f"toolu_{step_idx:02d}",
            "name": tool_name,
            "args": args,
        },
    }


def make_run_command_payload(command: str, *, cwd: Path | str | None = None) -> dict[str, Any]:
    """Build PreToolUse payload for run_command using exact CommandLine arg key."""
    return make_pre_tool_payload("run_command", {"CommandLine": command}, cwd=cwd)


def make_file_tool_payload(
    target_path: str,
    *,
    tool_name: str = "write_file",
    cwd: Path | str | None = None,
) -> dict[str, Any]:
    """Build PreToolUse payload for retired (TargetFile) or active (file_path/path) file tools."""
    if tool_name in RETIRED_FILE_TOOLS:
        args: dict[str, Any] = {"TargetFile": target_path}
    else:
        args = {"file_path": target_path, "path": target_path}
    return make_pre_tool_payload(tool_name, args, cwd=cwd)


def run_pre_tool_guard(
    payload: dict[str, Any] | str,
    repo_root: Path | None = None,
    *,
    cwd: Path | None = None,
    timeout: float = 10.0,
) -> HookRunResult:
    """Invoke .agents/scripts/pre_tool_guard.py with Antigravity CWD (.agents/) and validate protojson stdout."""
    root = repo_root or get_repo_root()
    script = root / ".agents" / "scripts" / "pre_tool_guard.py"
    run_cwd = cwd or (root / ".agents")
    stdin_text = payload if isinstance(payload, str) else json.dumps(payload)
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            input=stdin_text,
            capture_output=True,
            text=True,
            cwd=str(run_cwd),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return HookRunResult(
            returncode=-1,
            stdout=exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or ""),
            stderr=exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or ""),
            parsed_json=None,
            json_error="Timed out",
            unknown_keys=(),
            timed_out=True,
        )

    parsed: dict[str, Any] | None = None
    json_error: str | None = None
    unknown_keys: tuple[str, ...] = ()
    stripped_out = proc.stdout.strip()
    if not stripped_out:
        json_error = "Empty stdout (Contract #3 requires JSON object '{}' or deny JSON)"
    else:
        try:
            loaded = json.loads(stripped_out)
            if not isinstance(loaded, dict):
                json_error = f"Expected JSON object on stdout, got {type(loaded).__name__}"
            else:
                parsed = loaded
                unknown_keys = tuple(sorted(set(loaded.keys()) - VALID_PRE_TOOL_STDOUT_KEYS))
        except json.JSONDecodeError as exc:
            json_error = f"Invalid JSON on stdout: {exc}"

    return HookRunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        parsed_json=parsed,
        json_error=json_error,
        unknown_keys=unknown_keys,
        timed_out=False,
    )


def run_pre_tool_via_hooks_json(
    tool_name: str,
    args: dict[str, Any],
    repo_root: Path | None = None,
    *,
    timeout: float = 10.0,
) -> HookRunResult:
    """Resolve matching PreToolUse command from .agents/hooks.json and execute it in .agents/ CWD."""
    root = repo_root or get_repo_root()
    hooks_data = json.loads((root / ".agents" / "hooks.json").read_text(encoding="utf-8"))
    matched_command: str | None = None
    for group in hooks_data.values():
        if not isinstance(group, dict) or group.get("enabled") is False:
            continue
        for entry in group.get("PreToolUse", []):
            matcher = entry.get("matcher", "")
            if matcher and re.search(matcher, tool_name):
                for handler in entry.get("hooks", []):
                    cmd = handler.get("command")
                    if isinstance(cmd, str) and cmd.strip():
                        matched_command = cmd
                        break
            if matched_command:
                break
        if matched_command:
            break

    if matched_command is None:
        return HookRunResult(
            returncode=-1,
            stdout="",
            stderr=f"No enabled PreToolUse matcher in hooks.json matched tool {tool_name!r}",
            parsed_json=None,
            json_error="No matching hook",
            unknown_keys=(),
        )

    tokens = shlex.split(matched_command)
    if tokens and tokens[0] in ("python", "python3"):
        tokens[0] = sys.executable
    payload = make_pre_tool_payload(tool_name, args, cwd=root)
    try:
        proc = subprocess.run(
            tokens,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            cwd=str(root / ".agents"),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return HookRunResult(
            returncode=-1,
            stdout="",
            stderr="Timed out",
            parsed_json=None,
            json_error="Timed out",
            unknown_keys=(),
            timed_out=True,
        )

    parsed: dict[str, Any] | None = None
    json_error: str | None = None
    unknown_keys: tuple[str, ...] = ()
    stripped_out = proc.stdout.strip()
    if not stripped_out:
        json_error = "Empty stdout"
    else:
        try:
            loaded = json.loads(stripped_out)
            if isinstance(loaded, dict):
                parsed = loaded
                unknown_keys = tuple(sorted(set(loaded.keys()) - VALID_PRE_TOOL_STDOUT_KEYS))
            else:
                json_error = f"Expected dict JSON, got {type(loaded).__name__}"
        except json.JSONDecodeError as exc:
            json_error = f"Invalid JSON: {exc}"

    return HookRunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        parsed_json=parsed,
        json_error=json_error,
        unknown_keys=unknown_keys,
    )


def run_commit_msg_check(
    message: str | Path,
    repo_root: Path | None = None,
    *,
    use_stdin: bool = False,
    timeout: float = 10.0,
) -> CommandResult:
    """Invoke .agents/scripts/commit_msg_check.py via file path or --stdin."""
    root = repo_root or get_repo_root()
    script = root / ".agents" / "scripts" / "commit_msg_check.py"
    if use_stdin:
        msg_text = message.read_text(encoding="utf-8") if isinstance(message, Path) else message
        args = [sys.executable, str(script), "--stdin"]
        proc = subprocess.run(
            args,
            input=msg_text,
            capture_output=True,
            text=True,
            cwd=str(root),
            timeout=timeout,
            check=False,
        )
        return CommandResult(
            args=tuple(args),
            cwd=root,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    if isinstance(message, Path):
        args = [sys.executable, str(script), str(message)]
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            cwd=str(root),
            timeout=timeout,
            check=False,
        )
        return CommandResult(
            args=tuple(args),
            cwd=root,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    tmp_file: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as fh:
            fh.write(message)
            tmp_file = Path(fh.name)
        args = [sys.executable, str(script), str(tmp_file)]
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            cwd=str(root),
            timeout=timeout,
            check=False,
        )
        return CommandResult(
            args=tuple(args),
            cwd=root,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if tmp_file is not None and tmp_file.exists():
            tmp_file.unlink()


def run_githook_commit_msg(
    message: str,
    repo_root: Path | None = None,
    *,
    timeout: float = 10.0,
) -> CommandResult:
    """Execute .githooks/commit-msg directly against a temporary commit message file."""
    root = repo_root or get_repo_root()
    hook = root / ".githooks" / "commit-msg"
    tmp_file: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as fh:
            fh.write(message)
            tmp_file = Path(fh.name)
        args = [str(hook), str(tmp_file)]
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            cwd=str(root),
            timeout=timeout,
            check=False,
        )
        return CommandResult(
            args=tuple(args),
            cwd=root,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    finally:
        if tmp_file is not None and tmp_file.exists():
            tmp_file.unlink()


def run_validate_customizations(
    repo_root: Path | None = None,
    *,
    target_root: Path | None = None,
    strict: bool = False,
    as_json: bool = False,
    timeout: float = 30.0,
) -> CommandResult:
    """Run .agents/scripts/validate_customizations.py against target_root (defaulting to repo_root)."""
    root = repo_root or get_repo_root()
    script = root / ".agents" / "scripts" / "validate_customizations.py"
    args = [sys.executable, str(script)]
    if target_root is not None:
        args.extend(["--root", str(target_root)])
    if strict:
        args.append("--strict")
    if as_json:
        args.append("--json")

    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            cwd=str(root),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(
            args=tuple(args),
            cwd=root,
            returncode=-1,
            stdout="",
            stderr="Timed out",
            timed_out=True,
        )

    parsed_json: Any = None
    json_error: str | None = None
    if as_json:
        try:
            parsed_json = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            json_error = f"Invalid JSON output: {exc}"

    return CommandResult(
        args=tuple(args),
        cwd=root,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        parsed_json=parsed_json,
        json_error=json_error,
    )


def run_command_checked(
    args: Sequence[str],
    cwd: Path,
    *,
    timeout: float = 120.0,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run an external CLI command capturing UTF-8 stdout/stderr safely."""
    cmd = list(args)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(cwd),
            timeout=timeout,
            env=env,
            check=False,
        )
        return CommandResult(
            args=tuple(cmd),
            cwd=cwd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(
            args=tuple(cmd),
            cwd=cwd,
            returncode=-1,
            stdout="",
            stderr="Timed out",
            timed_out=True,
        )


# ---------------------------------------------------------------------------
# Isolated Mutation Harness Helpers (Tier 2 / Tier 3 / Tier 4)
# ---------------------------------------------------------------------------


def clone_repo_for_mutation(repo_root: Path, dest: Path) -> Path:
    """Create a fast, isolated workspace copying mutable governance files and symlinking read-only code."""
    dest.mkdir(parents=True, exist_ok=True)
    for dirname in MUTABLE_DIRS:
        src = repo_root / dirname
        if src.is_dir():
            ignore = (
                shutil.ignore_patterns("teamwork", "__pycache__", "*.pyc")
                if dirname == ".agents"
                else shutil.ignore_patterns("__pycache__", "*.pyc")
            )
            shutil.copytree(src, dest / dirname, ignore=ignore)
    for filename in MUTABLE_ROOT_FILES:
        src = repo_root / filename
        if src.is_file():
            shutil.copy2(src, dest / filename)
    for dirname in SYMLINK_READONLY_DIRS:
        src = repo_root / dirname
        if src.exists():
            os.symlink(src, dest / dirname, target_is_directory=src.is_dir())
    return dest


def mutate_frontmatter_key(text: str, key: str, replacement_line: str | None) -> str:
    """Replace or delete a top-level YAML frontmatter key (including any indented continuation lines)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or not re.match(r"^---\s*$", lines[0]):
        raise ValueError("Document has no opening frontmatter delimiter")
    close_idx = None
    for idx in range(1, len(lines)):
        if re.match(r"^(---|\.\.\.)\s*$", lines[idx]):
            close_idx = idx
            break
    if close_idx is None:
        raise ValueError("Document has no closing frontmatter delimiter")

    fm_lines = lines[1:close_idx]
    out_fm: list[str] = []
    i = 0
    replaced = False
    key_re = re.compile(rf"^{re.escape(key)}\s*:")
    while i < len(fm_lines):
        if key_re.match(fm_lines[i]):
            replaced = True
            if replacement_line is not None:
                out_fm.append(replacement_line)
            i += 1
            while i < len(fm_lines) and (fm_lines[i].startswith((" ", "\t")) or fm_lines[i].strip().startswith("- ")):
                i += 1
            continue
        out_fm.append(fm_lines[i])
        i += 1

    if not replaced and replacement_line is not None:
        out_fm.append(replacement_line)
    return "\n".join([lines[0], *out_fm, *lines[close_idx:]])


def mutate_inject_frontmatter_key(text: str, new_line: str) -> str:
    """Insert a new YAML line immediately before the closing --- frontmatter delimiter."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or not re.match(r"^---\s*$", lines[0]):
        raise ValueError("Document has no opening frontmatter delimiter")
    for idx in range(1, len(lines)):
        if re.match(r"^(---|\.\.\.)\s*$", lines[idx]):
            return "\n".join([*lines[:idx], new_line, *lines[idx:]])
    raise ValueError("Document has no closing frontmatter delimiter")


def mutate_strip_markdown_field(text: str, field_pattern: str) -> str:
    """Format-adaptively remove a field from both Markdown tables and bulleted/headed subsections."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    field_re = re.compile(field_pattern, re.IGNORECASE)
    bullet_re = re.compile(rf"^\s*(?:[-*]|\d+\.)\s*\*?\*?(?:[^:\n]*\b(?:{field_pattern})\b[^:\n]*)\*?\*?\s*:", re.I)
    heading_re = re.compile(rf"^\s*#{{2,6}}\s+.*\b(?:{field_pattern})\b", re.IGNORECASE)

    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        # Detect Markdown table
        if line.strip().startswith("|") and i + 1 < n and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header_cells = [c.strip() for c in line.strip().strip("|").split("|")]
            drop_indices = {idx for idx, cell in enumerate(header_cells) if field_re.search(cell)}
            table_rows: list[str] = [line, lines[i + 1]]
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                table_rows.append(lines[j])
                j += 1
            if drop_indices:
                for row in table_rows:
                    cells = [c.strip() for c in row.strip().strip("|").split("|")]
                    kept = [c for idx, c in enumerate(cells) if idx not in drop_indices]
                    out.append("| " + " | ".join(kept) + " |")
            else:
                out.extend(table_rows)
            i = j
            continue

        if bullet_re.match(line) or heading_re.match(line):
            i += 1
            continue

        out.append(line)
        i += 1

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Reusable Synthetic Compliant Repo Builder (Zero-Dep, Ruff-Clean, Offline Cargo)
# ---------------------------------------------------------------------------

_SYNTH_PRE_TOOL_GUARD = '''"""Antigravity PreToolUse guardrail script (stdlib-only)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

DANGEROUS_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Force-push to main/master without --force-with-lease is blocked",
        re.compile(r"\\bgit\\s+push\\b(?=.*(?:-f\\b|--force\\b))(?!.*--force-with-lease\\b).*\\b(main|master)\\b"),
    ),
    ("git reset --hard is blocked", re.compile(r"\\bgit\\s+reset\\s+--hard\\b")),
    ("Destructive rm -rf / is blocked", re.compile(r"\\brm\\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\\s+/(\\s|$)")),
    ("Destructive rm -rf ~ is blocked", re.compile(r"\\brm\\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\\s+~(\\s|/|$)")),
    ("Destructive rm -rf .git is blocked", re.compile(r"\\brm\\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\\s+\\.git(\\s|/|$)")),
)

WRITE_TOOLS: frozenset[str] = frozenset(
    {"write_file", "edit_file", "write_to_file", "replace_file_content", "multi_replace_file_content"}
)

PROTECTED_BASENAMES: frozenset[str] = frozenset({".env", "id_rsa", "credentials.json"})


def _extract_command(args: dict[str, Any]) -> str:
    for key in ("CommandLine", "command", "cmd"):
        val = args.get(key)
        if isinstance(val, str):
            return val
    return ""


def _extract_target_path(args: dict[str, Any]) -> str:
    for key in ("Path", "TargetFile", "file_path", "path", "AbsolutePath", "filePath"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _check_write_target(target: str) -> str | None:
    normalized = target.replace("\\\\", "/")
    parts = Path(normalized).parts
    if ".git" in parts:
        return f"Direct modification inside .git/ is blocked: {target}"
    base = Path(normalized).name
    if base in PROTECTED_BASENAMES or base.startswith(".env.") or base.endswith(".pem"):
        return f"Direct modification of secret or key file is blocked: {target}"
    if ".agents" in parts and "teamwork" in parts and base.upper() in {"AGENTS.MD", "GEMINI.MD"}:
        return f"Placing {base} inside .agents/teamwork/ is blocked"
    return None


def evaluate_event(event: dict[str, Any]) -> dict[str, str]:
    tool_call = event.get("toolCall")
    if not isinstance(tool_call, dict):
        return {}
    tool_name = str(tool_call.get("name", ""))
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {}

    if tool_name == "run_command":
        cmd = _extract_command(args)
        for reason, pattern in DANGEROUS_SHELL_PATTERNS:
            if pattern.search(cmd):
                return {"decision": "deny", "reason": reason}
        return {}

    if tool_name in WRITE_TOOLS:
        target = _extract_target_path(args)
        if target:
            reason = _check_write_target(target)
            if reason:
                return {"decision": "deny", "reason": reason}
    return {}


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        print(json.dumps({}))
        return 0
    if not isinstance(payload, dict):
        print(json.dumps({}))
        return 0
    result = evaluate_event(payload)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

_SYNTH_COMMIT_MSG_CHECK = '''"""Conventional Commits 1.0.0 validator (stdlib-only)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

HEADER_RE = re.compile(
    r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\\([a-z0-9._/-]+\\))?!?: .{1,72}$"
)


def validate_commit_message(text: str) -> tuple[bool, str]:
    first_line = ""
    for line in text.replace("\\r\\n", "\\n").split("\\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        first_line = line.rstrip("\\n\\r")
        break

    if not first_line:
        return False, "Commit message is empty or contains only comments."
    if first_line.startswith(("Merge ", "Revert ")):
        return True, ""
    if not first_line.strip():
        return False, "Commit subject cannot be blank."
    match = HEADER_RE.match(first_line)
    if not match:
        return False, f"Invalid Conventional Commit header: {first_line!r}"
    desc = first_line.split(": ", 1)[1]
    if not desc.strip():
        return False, "Commit description cannot be whitespace-only."
    return True, ""


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: commit_msg_check.py <commit-msg-file> | --stdin", file=sys.stderr)
        return 2
    if argv[1] == "--stdin":
        text = sys.stdin.read()
    else:
        path = Path(argv[1])
        if not path.is_file():
            print(f"Commit message file not found: {path}", file=sys.stderr)
            return 2
        text = path.read_text(encoding="utf-8")

    ok, err = validate_commit_message(text)
    if not ok:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''

_SYNTH_VALIDATE_CUSTOMIZATIONS = '''"""Standalone stdlib-only validator for JCube Antigravity customizations."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

VALID_TRIGGERS = {"always_on", "model_decision", "glob"}
VALID_EVENTS = {"SessionStart", "PreToolUse", "PostToolUse", "PreInvocation", "PostInvocation", "Stop"}
MATCHER_EVENTS = {"PreToolUse", "PostToolUse"}
FLAT_EVENTS = {"SessionStart", "PreInvocation", "PostInvocation", "Stop"}
VALID_MATCHER_KEYS = {"matcher", "hooks"}
VALID_HANDLER_KEYS = {"type", "command", "timeout"}
VALID_ADR_STATUSES = {"proposed", "accepted", "rejected", "deprecated", "superseded"}
KAC_SECTIONS = {"Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"}
KEBAB_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
ISO_DATE_RE = re.compile(r"^\\d{4}-\\d{2}-\\d{2}$")
NEG_TRIGGER_RE = re.compile(
    r"(do not use|not for|do not invoke|avoid using|don't use|never use|instead of|use .+ instead)",
    re.IGNORECASE,
)
TABLE_SEP_RE = re.compile(r"^\\s*\\|[\\s:|-]+\\|\\s*$")
UNESCAPED_PIPE_RE = re.compile(r"(?<!\\\\)\\|")
TD_HEADING_RE = re.compile(r"^(#{2,4})\\s+(?:\\d+\\.\\s+)?(?:`|\\*\\*|\\*|\\[)?(TD-\\d{3})\\b")
INV_HEADING_RE = re.compile(r"^(#{2,4})\\s+(?:\\d+\\.\\s+)?(?:`|\\*\\*|\\*|\\[)?(INV-\\d{3})\\b")
KAC_HISTORICAL_RE = re.compile(r"^(Added|Changed|Deprecated|Removed|Fixed|Security)(?:\\s+\\([^)]+\\))?$")
_B = r"(?:\\*\\*|__)"
TD_FIELD_RE = re.compile(rf"^\\s*(?:[-*]|\\d+\\.)\\s*{_B}?([^:\\n*]+?)(?::\\s*{_B}|{_B}?\\s*:)\\s*(.*)$")
TD_BOLD_RE = re.compile(rf"^\\s*{_B}([^:\\n*]+?)(?::\\s*{_B}|{_B}\\s*:)\\s*(.*)$")
TD_CANONICAL_FIELDS = (
    ("Status", r"\\bstatus\\b"),
    ("Date/Commit", r"\\b(?:date|commit|ref|sha|introduced|logged|chosen)\\b"),
    ("Fowler Quadrant", r"\\b(?:quadrant|fowler)\\b"),
    ("Context/Rationale", r"\\b(?:context|rationale|reason|why)\\b"),
    ("Affected Files", r"\\b(?:affected|files?|modules?|paths?|scope|locations?)\\b"),
    ("Ongoing Cost", r"\\b(?:cost|interest|drag|impact|risk)\\b"),
    ("Repayment Trigger", r"\\b(?:repayment|trigger|payback|condition|exit\\s+criteria)\\b"),
    ("Owner/Target Milestone", r"\\b(?:owner|target\\s+milestone|milestone|target)\\b"),
)
INV_LOCUS_RE = re.compile(
    r"(?:Tier\\s*[1-5]|`[^`]+`|\\[REVIEW-ONLY\\]|\\bTD-\\d{3}\\b|"
    r"[A-Za-z0-9_./-]+\\.(?:py|rs|lean|toml|yml|yaml|json|md|sh)\\b|"
    r"\\b(?:cargo|pytest|ruff|mypy|lake\\s+build|git\\s+check-ignore)\\b)",
    re.IGNORECASE,
)
INV_CONCRETE_RE = re.compile(
    r"(?:`[^`]+`|\\[REVIEW-ONLY\\]|\\bTD-\\d{3}\\b|"
    r"[A-Za-z0-9_./-]+\\.(?:py|rs|lean|toml|yml|yaml|json|md|sh)\\b|"
    r"\\b(?:cargo|pytest|ruff|mypy|lake\\s+build|git\\s+check-ignore)\\b)",
    re.IGNORECASE,
)
INV_TIER_RE = re.compile(
    r"(?:Tier\\s*[1-5]|Enforcement|Locus|\\[REVIEW-ONLY\\]|\\bTD-\\d{3}\\b|"
    r"Formal\\s+Proof|DbC|PBT|Fitness\\s+Function|Review(?:.{0,45}Gate|[- ]Only)|Code\\s+Review)",
    re.IGNORECASE,
)


def _split_md_row(line: str) -> list[str]:
    return [c.strip() for c in UNESCAPED_PIPE_RE.split(line.strip().strip("|"))]


def _match_td_heading(line: str) -> re.Match[str] | None:
    m = TD_HEADING_RE.match(line)
    if m and len(re.findall(r"\\bTD-\\d{3}\\b", line)) == 1:
        return m
    return None


def _match_inv_heading(line: str) -> re.Match[str] | None:
    m = INV_HEADING_RE.match(line)
    if m and len(re.findall(r"\\bINV-\\d{3}\\b", line)) == 1:
        return m
    return None


def _strip_fences(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.replace("\\r\\n", "\\n").split("\\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            out.append("")
            continue
        out.append("" if in_fence else line)
    return "\\n".join(out)


def _parse_fm(text: str) -> tuple[bool, dict[str, Any], dict[str, str], str, list[str]]:
    norm = text.lstrip("\\ufeff").replace("\\r\\n", "\\n").replace("\\r", "\\n")
    lines = norm.split("\\n")
    if not lines or not re.match(r"^---\\s*$", lines[0]):
        return False, {}, {}, norm, []
    close = None
    for i in range(1, len(lines)):
        if re.match(r"^(---|\\.\\.\\.)\\s*$", lines[i]):
            close = i
            break
    if close is None:
        return True, {}, {}, "", ["Unclosed frontmatter delimiter"]
    fm_lines = lines[1:close]
    data: dict[str, Any] = {}
    raw: dict[str, str] = {}
    errs: list[str] = []
    cur: str | None = None
    idx = 0
    while idx < len(fm_lines):
        line = fm_lines[idx]
        st = line.strip()
        if not st or st.startswith("#"):
            idx += 1
            continue
        m_list = re.match(r"^\\s*-\\s+(.*)$", line)
        if m_list and cur is not None:
            existing = data.get(cur)
            item = m_list.group(1).strip().strip("\\"'")
            if isinstance(existing, list):
                existing.append(item)
            else:
                data[cur] = [item]
            idx += 1
            continue
        m_kv = re.match(r"^([A-Za-z0-9_-]+)\\s*:(.*)$", line)
        if not m_kv:
            if line.startswith((" ", "\\t")) and cur is not None and isinstance(data.get(cur), str):
                data[cur] = f"{data[cur]} {st}".strip()
            idx += 1
            continue
        k = m_kv.group(1)
        v = m_kv.group(2).strip()
        raw[k] = v
        cur = k
        if v in ("|", "|-", "|+", ">", ">-", ">+"):
            block_lines: list[str] = []
            j = idx + 1
            block_indent: int | None = None
            while j < len(fm_lines):
                sub = fm_lines[j]
                if not sub.strip():
                    block_lines.append("")
                    j += 1
                    continue
                indent = len(sub) - len(sub.lstrip(" "))
                if indent == 0:
                    break
                if block_indent is None:
                    block_indent = indent
                block_lines.append(sub[min(indent, block_indent) :])
                j += 1
            if v.startswith(">"):
                data[k] = " ".join(part.strip() for part in block_lines if part.strip()).strip()
            else:
                data[k] = "\\n".join(block_lines).strip()
            idx = j
            continue
        m_inline = re.match(r"^\\[(.*)\\](?:\\s+#.*)?$", v)
        if m_inline:
            data[k] = [x.strip().strip("\\"'") for x in m_inline.group(1).split(",") if x.strip()]
        elif v.startswith('"'):
            m_dq = re.match(r'^"((?:[^"\\\\]|\\\\.)*)"(?:\\s+#.*)?$', v)
            if m_dq:
                data[k] = re.sub(
                    r'\\\\(["\\\\nt])',
                    lambda esc: {'"': '"', "\\\\": "\\\\", "n": "\\n", "t": "\\t"}[esc.group(1)],
                    m_dq.group(1),
                )
            else:
                errs.append(f"Unclosed double-quoted string for '{k}'")
                data[k] = v.strip('"')
        elif v.startswith("'"):
            m_sq = re.match(r"^'((?:[^']|'')*)'(?:\\s+#.*)?$", v)
            if m_sq:
                data[k] = m_sq.group(1).replace("''", "'")
            else:
                errs.append(f"Unclosed single-quoted string for '{k}'")
                data[k] = v.strip("'")
        else:
            unq = re.sub(r"\\s+#.*$", "", v).strip()
            if unq.startswith(("*", "&")):
                errs.append(f"YAML alias/anchor hazard on '{k}'")
            if unq in ("true", "True"):
                data[k] = True
            elif unq in ("false", "False"):
                data[k] = False
            else:
                data[k] = unq
        idx += 1
    return True, data, raw, "\\n".join(lines[close + 1 :]), errs


def _check_relative_links(md_path: Path, errors: list[str]) -> None:
    text = md_path.read_text(encoding="utf-8")
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        masked = re.sub(r"(`+)(?:(?!\\1).)*\\1", "", line)
        for m in re.finditer(r"!?\\[[^\\]]*\\]\\(([^)]+)\\)", masked):
            tgt = m.group(1).strip()
            if not tgt or tgt.startswith("#") or re.match(r"^(https?|mailto|file):", tgt, re.I):
                continue
            tgt = tgt.split()[0].split("#", 1)[0].split("?", 1)[0]
            if tgt and not (md_path.parent / tgt).resolve().exists():
                errors.append(f"Broken relative link in {md_path}: {tgt}")


def _validate_invariants_doc(inv_text: str, errors: list[str]) -> None:
    lines = _strip_fences(inv_text).split("\\n")
    if not re.search(r"\\bINV-\\d{3}\\b", "\\n".join(lines)):
        errors.append("INVARIANTS.md missing INV-NNN IDs")
        return
    inv_tables: list[tuple[list[str], list[tuple[str, list[str]]]]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_md_row(lines[i])
            inv_rows: list[tuple[str, list[str]]] = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                if not TABLE_SEP_RE.match(lines[j]):
                    cells = _split_md_row(lines[j])
                    if cells:
                        m_id = re.search(r"\\b(INV-\\d{3})\\b", cells[0])
                        if m_id:
                            inv_rows.append((m_id.group(1), cells))
                j += 1
            if inv_rows:
                inv_tables.append((headers, inv_rows))
            i = j
            continue
        i += 1
    heading_starts = [
        (idx, len(m.group(1)), m.group(2)) for idx, ln in enumerate(lines) if (m := _match_inv_heading(ln))
    ]
    full_tables: list[tuple[list[str], list[tuple[str, list[str]]]]] = []
    for h, r in inv_tables:
        has_enf = any(re.search(r"enforcement|locus|verification", c, re.I) for c in h)
        has_stmt = any(re.search(r"\\bstatement\\b", c, re.I) for c in h)
        if (len(h) >= 5 and has_enf) or (not heading_starts and (len(h) >= 5 or has_stmt)):
            full_tables.append((h, r))
    if full_tables:
        for headers, rows in full_tables:
            enf_cols = [c_i for c_i, c in enumerate(headers) if re.search(r"enforcement|locus|verification", c, re.I)]
            aux_cols = [
                c_i
                for c_i, c in enumerate(headers)
                if re.search(r"enforcement|locus|verification|file|command|\\btier\\b", c, re.I)
            ]
            if len(headers) < 5 or not enf_cols:
                errors.append("INVARIANTS.md table must have >=5 columns including Enforcement/Locus")
                continue
            cols = sorted(set(enf_cols + aux_cols))
            for inv_id, cells in rows:
                val = " ".join(cells[c] for c in cols if c < len(cells)).strip()
                if not val or not INV_LOCUS_RE.search(val):
                    errors.append(f"INVARIANTS.md {inv_id} missing concrete Enforcement/Locus")
    elif heading_starts:
        for start_idx, lvl, inv_id in heading_starts:
            end_idx = len(lines)
            for j in range(start_idx + 1, len(lines)):
                if re.match(rf"^#{{1,{lvl}}}\\s+", lines[j]) or _match_inv_heading(lines[j]):
                    end_idx = j
                    break
            blk = "\\n".join(lines[start_idx + 1 : end_idx])
            if not (INV_TIER_RE.search(blk) and INV_CONCRETE_RE.search(blk)):
                errors.append(f"INVARIANTS.md {inv_id} subsection missing Enforcement Tier & Locus")
    elif inv_tables:
        errors.append("INVARIANTS.md table has <5 columns and no Enforcement/Locus column")
    else:
        for ln in lines:
            m_b = re.match(r"^\\s*[-*]\\s+.*\\b(INV-\\d{3})\\b", ln)
            if m_b and not (INV_TIER_RE.search(ln) and INV_CONCRETE_RE.search(ln)):
                errors.append(f"INVARIANTS.md {m_b.group(1)} prose stub missing Enforcement Tier & Locus")


def _validate_tech_debt_doc(td_text: str, errors: list[str]) -> None:
    lines = _strip_fences(td_text).split("\\n")
    if not re.search(r"\\bTD-\\d{3}\\b", "\\n".join(lines)):
        errors.append("TECH_DEBT.md missing TD-NNN IDs")
        return

    def _map_fields(entry: dict[str, str], label: str, val: str) -> None:
        clean_lbl = label.strip("*_` ")
        for fname, fpat in TD_CANONICAL_FIELDS:
            if re.search(fpat, clean_lbl, re.I):
                eff = val.strip()
                if fname == "Status" and re.search(r"\\bid\\b", clean_lbl, re.I):
                    eff = re.sub(r"\\bTD-\\d{3}\\b", "", eff).strip(" \\t-—–:|/(),`*")
                else:
                    eff = eff.strip(" \\t-—–")
                if eff:
                    entry[fname] = eff

    heading_starts = [
        (idx, len(m.group(1)), m.group(2)) for idx, ln in enumerate(lines) if (m := _match_td_heading(ln))
    ]
    entries: list[dict[str, str]] = []
    if heading_starts:
        for start_idx, lvl, td_id in heading_starts:
            end_idx = len(lines)
            for j in range(start_idx + 1, len(lines)):
                if re.match(rf"^#{{1,{lvl}}}\\s+", lines[j]) or _match_td_heading(lines[j]):
                    end_idx = j
                    break
            ent: dict[str, str] = {"id": td_id}
            for bln in lines[start_idx + 1 : end_idx]:
                m_f = TD_FIELD_RE.match(bln) or TD_BOLD_RE.match(bln)
                if m_f:
                    _map_fields(ent, m_f.group(1), m_f.group(2))
                elif bln.strip().startswith("|") and not TABLE_SEP_RE.match(bln):
                    cells = _split_md_row(bln)
                    if len(cells) == 2:
                        _map_fields(ent, cells[0], cells[1])
            entries.append(ent)
    else:
        i = 0
        while i < len(lines):
            if lines[i].strip().startswith("|") and i + 1 < len(lines) and TABLE_SEP_RE.match(lines[i + 1]):
                headers = _split_md_row(lines[i])
                j = i + 2
                while j < len(lines) and lines[j].strip().startswith("|"):
                    if not TABLE_SEP_RE.match(lines[j]):
                        cells = _split_md_row(lines[j])
                        if cells:
                            m_id = re.search(r"\\b(TD-\\d{3})\\b", cells[0])
                            if m_id:
                                ent = {"id": m_id.group(1)}
                                for c_i, hdr in enumerate(headers):
                                    if c_i < len(cells):
                                        _map_fields(ent, hdr, cells[c_i])
                                entries.append(ent)
                    j += 1
                i = j
                continue
            i += 1
    if not entries:
        errors.append("TECH_DEBT.md missing structured TD-NNN entries")
        return
    for ent in entries:
        for fname, _ in TD_CANONICAL_FIELDS:
            if not ent.get(fname):
                errors.append(f"TECH_DEBT.md {ent['id']} missing mandatory field: {fname}")


def validate_repo(root: Path, strict: bool) -> list[str]:
    errors: list[str] = []
    if not root.is_dir():
        return [f"Target root does not exist: {root}"]

    # 1. AGENTS.md & .gitignore & teamwork isolation
    agents_md = root / "AGENTS.md"
    if not agents_md.is_file():
        errors.append("Missing root AGENTS.md")
    else:
        raw_bytes = agents_md.read_bytes()
        cap = 8_000 if strict else 24_000
        if len(raw_bytes) > cap:
            errors.append(f"AGENTS.md exceeds {cap} bytes ({len(raw_bytes)} B)")
        has_fm, data, _, _, _ = _parse_fm(raw_bytes.decode("utf-8"))
        if has_fm and "trigger" in data:
            errors.append("AGENTS.md must be plain Markdown without trigger frontmatter")

    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        errors.append("Missing .gitignore")
    else:
        gi_lines = [
            ln.strip()
            for ln in gitignore.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not any(re.match(r"^/?\\.agents/teamwork/?$", ln) for ln in gi_lines):
            errors.append(".gitignore must ignore .agents/teamwork/")
        if any(re.match(r"^/?\\.agents/?$", ln) for ln in gi_lines):
            errors.append(".gitignore must NOT blanket-ignore .agents/")

    teamwork_dir = root / ".agents" / "teamwork"
    if teamwork_dir.is_dir():
        for p in teamwork_dir.rglob("*"):
            if p.is_file() and p.name.upper() in {"AGENTS.MD", "GEMINI.MD"}:
                errors.append(f"Forbidden rule file inside .agents/teamwork/: {p}")

    # 2. Rules
    rules_dir = root / ".agents" / "rules"
    if not rules_dir.is_dir():
        errors.append("Missing .agents/rules/")
    else:
        for child in rules_dir.iterdir():
            if child.is_dir():
                errors.append(f"Nested directory forbidden under .agents/rules/: {child.name}")
        always_on_bytes = agents_md.stat().st_size if agents_md.is_file() else 0
        for rule in sorted(rules_dir.glob("*.md")):
            rbytes = rule.read_bytes()
            cap = 16_000 if strict else 24_000
            if len(rbytes) > cap:
                errors.append(f"Rule {rule.name} exceeds {cap} bytes")
            has_fm, data, raw, _, fm_errs = _parse_fm(rbytes.decode("utf-8"))
            if not has_fm:
                errors.append(f"Rule {rule.name} missing YAML frontmatter")
                continue
            errors.extend(f"Rule {rule.name}: {e}" for e in fm_errs)
            trig = data.get("trigger")
            if trig not in VALID_TRIGGERS:
                errors.append(f"Rule {rule.name} invalid trigger={trig!r}")
            desc = data.get("description")
            if not isinstance(desc, str) or not desc.strip() or len(desc) > 240:
                errors.append(f"Rule {rule.name} missing or invalid description")
            if trig == "glob":
                globs = data.get("globs")
                raw_g = re.sub(r"\\s+#.*$", "", raw.get("globs", "").strip()).strip()
                if isinstance(globs, list) or not isinstance(globs, str) or not globs.strip():
                    errors.append(f"Rule {rule.name} requires quoted string globs")
                elif not (
                    (raw_g.startswith('"') and raw_g.endswith('"')) or (raw_g.startswith("'") and raw_g.endswith("'"))
                ):
                    errors.append(f"Rule {rule.name} globs must be quoted")
            if trig == "always_on":
                always_on_bytes += len(rbytes)
        if always_on_bytes > 20_000:
            errors.append(f"Aggregate always-on footprint exceeds 20,000 bytes ({always_on_bytes} B)")

    # 3. Zero deprecated workflows & Skills
    if (root / ".agents" / "workflows").exists():
        errors.append("Deprecated .agents/workflows/ directory is forbidden")

    skills_dir = root / ".agents" / "skills"
    if not skills_dir.is_dir():
        errors.append("Missing .agents/skills/")
    else:
        for sdir in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
            sfile = sdir / "SKILL.md"
            if not sfile.is_file():
                errors.append(f"Missing SKILL.md in {sdir.name}")
                continue
            stext = sfile.read_text(encoding="utf-8")
            sbytes = len(stext.encode("utf-8"))
            slines = len(stext.splitlines())
            if slines >= 400:
                errors.append(f"Skill {sdir.name} exceeds line cap ({slines} >= 400)")
            if sbytes >= 20_000:
                errors.append(f"Skill {sdir.name} exceeds byte cap ({sbytes} >= 20000)")
            has_fm, data, _, _, fm_errs = _parse_fm(stext)
            if not has_fm:
                errors.append(f"Skill {sdir.name} missing frontmatter")
                continue
            errors.extend(fm_errs)
            sname = data.get("name")
            if not isinstance(sname, str) or sname != sdir.name or not KEBAB_RE.match(sname) or len(sname) > 64:
                errors.append(f"Skill {sdir.name} invalid name={sname!r}")
            sdesc = data.get("description")
            if not isinstance(sdesc, str) or not sdesc.strip() or len(sdesc) > 1024:
                errors.append(f"Skill {sdir.name} invalid description length")
            elif not NEG_TRIGGER_RE.search(sdesc):
                errors.append(f"Skill {sdir.name} description missing negative trigger")
            _check_relative_links(sfile, errors)

    # 4. Agents
    agents_dir = root / ".agents" / "agents"
    if not agents_dir.is_dir():
        errors.append("Missing .agents/agents/")
    else:
        for afile in sorted(agents_dir.glob("*.md")):
            has_fm, data, _, _, fm_errs = _parse_fm(afile.read_text(encoding="utf-8"))
            if not has_fm:
                errors.append(f"Agent {afile.name} missing frontmatter")
                continue
            errors.extend(fm_errs)
            if data.get("name") != afile.stem:
                errors.append(f"Agent {afile.name} name mismatch")
            if not isinstance(data.get("description"), str) or not data["description"].strip():
                errors.append(f"Agent {afile.name} missing description")
            if data.get("subagent") is not True:
                errors.append(f"Agent {afile.name} requires subagent: true")
            if data.get("mainAgent") is not False:
                errors.append(f"Agent {afile.name} requires mainAgent: false")
            if data.get("model") != "inherit":
                errors.append(f"Agent {afile.name} requires model: inherit")
            if data.get("commandExecutionPolicy") != "off":
                errors.append(f"Agent {afile.name} requires commandExecutionPolicy: off")
            if "tools" in data:
                errors.append(f"Agent {afile.name} must omit tools array")

    # 5. hooks.json & live guard probe
    hooks_file = root / ".agents" / "hooks.json"
    if not hooks_file.is_file():
        errors.append("Missing .agents/hooks.json")
    else:
        try:
            hdata = json.loads(hooks_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Malformed hooks.json: {exc}")
            hdata = None
        if isinstance(hdata, dict):
            matched_tools: set[str] = set()
            for gname, gval in hdata.items():
                if not isinstance(gval, dict):
                    errors.append(f"Hook group {gname} must be object")
                    continue
                for ev, ev_val in gval.items():
                    if ev == "enabled":
                        continue
                    if ev not in VALID_EVENTS:
                        errors.append(f"Invalid hook event: {ev}")
                        continue
                    if not isinstance(ev_val, list):
                        errors.append(f"Hook event {ev} must be list")
                        continue
                    if ev in MATCHER_EVENTS:
                        for entry in ev_val:
                            if not isinstance(entry, dict) or "matcher" not in entry or "hooks" not in entry:
                                errors.append(f"{ev} entry missing matcher/hooks wrapper")
                                continue
                            unk_m = sorted(set(entry.keys()) - VALID_MATCHER_KEYS)
                            if unk_m:
                                errors.append(f"{ev} entry has unknown protojson keys: {unk_m}")
                            pat = re.compile(entry["matcher"])
                            for t in (
                                "run_command",
                                "write_file",
                                "edit_file",
                                "write_to_file",
                                "replace_file_content",
                            ):
                                if pat.search(t):
                                    matched_tools.add(t)
                            for h in entry["hooks"]:
                                if not isinstance(h, dict):
                                    errors.append(f"{ev} handler must be object")
                                    continue
                                unk_h = sorted(set(h.keys()) - VALID_HANDLER_KEYS)
                                if unk_h:
                                    errors.append(f"{ev} handler has unknown protojson keys: {unk_h}")
                                cmd = h.get("command", "")
                                if "/" in cmd and (" /" in cmd or cmd.startswith("/")):
                                    errors.append(f"Hook command must use relative path: {cmd}")
                    elif ev in FLAT_EVENTS:
                        for entry in ev_val:
                            if isinstance(entry, dict) and ("matcher" in entry or "hooks" in entry):
                                errors.append(f"{ev} must not use matcher wrapper")
                                continue
                            if isinstance(entry, dict):
                                unk_h = sorted(set(entry.keys()) - VALID_HANDLER_KEYS)
                                if unk_h:
                                    errors.append(f"{ev} handler has unknown protojson keys: {unk_h}")
            for required_tool in (
                "run_command",
                "write_file",
                "edit_file",
                "write_to_file",
                "replace_file_content",
            ):
                if required_tool not in matched_tools:
                    errors.append(f"hooks.json PreToolUse matchers missing {required_tool}")

    guard = root / ".agents" / "scripts" / "pre_tool_guard.py"
    if guard.is_file():
        probe = {
            "hookEventName": "PreToolUse",
            "toolCall": {"id": "t1", "name": "run_command", "args": {"CommandLine": "git reset --hard"}},
        }
        proc = subprocess.run(
            [sys.executable, str(guard)],
            input=json.dumps(probe),
            capture_output=True,
            text=True,
            cwd=str(root / ".agents"),
            timeout=10,
            check=False,
        )
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError:
            out = {}
        if proc.returncode != 0 or out.get("decision") != "deny":
            errors.append("pre_tool_guard.py dry-run failed to deny git reset --hard")

    # 6. Governance Docs (INVARIANTS, TECH_DEBT, HYPOTHESES, ADRs, CHANGELOG)
    inv_doc = root / "docs" / "engineering" / "INVARIANTS.md"
    if inv_doc.is_file():
        _validate_invariants_doc(inv_doc.read_text(encoding="utf-8"), errors)

    td_doc = root / "docs" / "engineering" / "TECH_DEBT.md"
    if td_doc.is_file():
        _validate_tech_debt_doc(td_doc.read_text(encoding="utf-8"), errors)

    hyp_doc = root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md"
    if hyp_doc.is_file():
        hyp_text = hyp_doc.read_text(encoding="utf-8")
        if not re.search(r"\\bHYP-\\d{3}\\b", hyp_text):
            errors.append("HYPOTHESES_AND_DISCOVERIES.md missing HYP-NNN IDs")
        if not re.search(r"negative results", hyp_text, re.I):
            errors.append("HYPOTHESES_AND_DISCOVERIES.md missing Negative Results section")
        if not re.search(r"(we believe|will result in|know.*true|falsif|verdict)", hyp_text, re.I):
            errors.append("HYPOTHESES_AND_DISCOVERIES.md missing falsification criteria")

    adr_dir = root / "docs" / "adr"
    if adr_dir.is_dir():
        for adr in sorted(adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md")):
            has_fm, data, _, _, fm_errs = _parse_fm(adr.read_text(encoding="utf-8"))
            if not has_fm:
                errors.append(f"ADR {adr.name} missing MADR frontmatter")
                continue
            errors.extend(fm_errs)
            for req in ("status", "date", "deciders"):
                if req not in data or not data[req]:
                    errors.append(f"ADR {adr.name} missing MADR key: {req}")
            for req in ("consulted", "informed"):
                val = data.get(req)
                if req not in data or val is None or not (isinstance(val, list) or bool(str(val).strip())):
                    errors.append(f"ADR {adr.name} missing MADR key: {req}")
            status_val = str(data.get("status", "")).lower().split()[0] if data.get("status") else ""
            if status_val and status_val not in VALID_ADR_STATUSES:
                errors.append(f"ADR {adr.name} invalid status={data.get('status')!r}")
            date_val = str(data.get("date", ""))
            if date_val and not ISO_DATE_RE.match(date_val):
                errors.append(f"ADR {adr.name} invalid ISO date={date_val!r}")

    changelog = root / "CHANGELOG.md"
    if changelog.is_file():
        cl_text = changelog.read_text(encoding="utf-8")
        if "## [Unreleased]" not in cl_text:
            errors.append("CHANGELOG.md missing ## [Unreleased]")
        strict_kac = True
        for line in cl_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## ["):
                if stripped.startswith("## [Unreleased]"):
                    strict_kac = True
                else:
                    m_rel = re.match(r"^## \\[(\\d+)\\.(\\d+)\\.(\\d+)\\] - \\d{4}-\\d{2}-\\d{2}$", stripped)
                    if not m_rel:
                        errors.append(f"CHANGELOG.md invalid release header: {line}")
                        strict_kac = True
                    else:
                        ver = (int(m_rel.group(1)), int(m_rel.group(2)), int(m_rel.group(3)))
                        strict_kac = ver >= (0, 5, 0)
            if line.startswith("### "):
                sec = line[4:].strip()
                if strict_kac:
                    if sec not in KAC_SECTIONS:
                        errors.append(f"CHANGELOG.md invalid section heading: {sec}")
                elif not KAC_HISTORICAL_RE.match(sec):
                    errors.append(f"CHANGELOG.md invalid section heading: {sec}")

    return errors


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Validate JCube Antigravity customizations.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv[1:])

    errors = validate_repo(args.root, strict=args.strict)
    if args.as_json:
        print(json.dumps({"ok": len(errors) == 0, "error_count": len(errors), "errors": errors}, indent=2))
    elif errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
    else:
        print("OK: all Antigravity customizations valid.")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build_synthetic_compliant_repo(
    root: Path,
    *,
    copy_scripts_from: Path | None = None,
    init_git: bool = True,
) -> Path:
    """Build a 100% Contract #1-#5 compliant, ruff-clean, offline-Cargo-clean synthetic repo for verification."""
    root.mkdir(parents=True, exist_ok=True)

    # .gitignore
    _write_text(root / ".gitignore", "__pycache__/\n*.pyc\n.agents/teamwork/\n")

    # Baseline metadata & package manifests
    _write_text(
        root / "pyproject.toml",
        f'[project]\nname = "event-jepa-cube"\nversion = "{PACKAGE_VERSION}"\nrequires-python = ">=3.11"\n'
        'license = "MIT"\nauthors = [{name = "Dionisio Chiuratto Agourakis", email = "dionisio.ca@gmail.com"}]\n'
        'dependencies = ["pyarrow>=23.0.1", "duckdb>=2.0"]\n\n'
        '[project.optional-dependencies]\ntrain = ["event-jepa-cube[native]"]\ntest = ["pytest>=8.0"]\n'
        'all = ["event-jepa-cube[train,test]"]\n\n'
        f'[tool.ruff]\nline-length = 120\ntarget-version = "{RUFF_TARGET_VERSION}"\n\n'
        '[tool.ruff.lint]\nselect = ["E", "F", "I", "UP", "B"]\n',
    )
    _write_text(
        root / "CITATION.cff",
        "cff-version: 1.2.0\ntitle: 'JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube'\n"
        f"version: {PACKAGE_VERSION}\ndate-released: '2026-12-15'\nlicense: MIT\n"
        "repository-code: https://github.com/josaum/jcube\n"
        "authors:\n  - family-names: Chiuratto Agourakis\n    given-names: Dionisio\n"
        "    alias: josaum\n    orcid: https://orcid.org/0009-0000-4863-9143\n"
        "identifiers:\n  - type: doi\n    value: 10.5281/zenodo.24993685\n"
        "  - type: doi\n    value: 10.5281/zenodo.24989226\n",
    )
    _write_text(
        root / ".zenodo.json",
        json.dumps(
            {
                "title": "JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube",
                "license": "MIT",
                "creators": [{"name": AUTHOR_NAME, "orcid": AUTHOR_ORCID}],
            },
            indent=2,
        )
        + "\n",
    )
    _write_text(
        root / "LICENSE",
        "MIT License\n\nCopyright (c) 2025 Dionisio Chiuratto Agourakis\n",
    )
    _write_text(
        root / "README.md",
        f"# JCube (`event-jepa-cube` v{PACKAGE_VERSION})\n\n"
        "Repository: https://github.com/josaum/jcube\n"
        "Author: Dionisio Chiuratto Agourakis (ORCID 0009-0000-4863-9143), MIT License.\n",
    )
    _write_text(
        root / "llms.txt",
        f"# JCube (event-jepa-cube v{PACKAGE_VERSION})\n"
        "Repo: https://github.com/josaum/jcube\n"
        "DOIs: 10.5281/zenodo.24993685, 10.5281/zenodo.24989226\n"
        "ORCID: 0009-0000-4863-9143\n",
    )
    _write_text(
        root / "CLAUDE.md",
        "# CLAUDE.md — JCube (`event-jepa-cube`)\n\n"
        'Install torchless dev environment: `pip install -e ".[test]"`.\n'
        f"Toolchains: Rust `{RUST_TOOLCHAIN}`, Lean 4 `v4.36.0`.\n"
        "CI jobs: `lint`, `test` (`JCUBE_REQUIRE_NATIVE=1 pytest`), `legacy-model-reference`.\n"
        "Run `ruff check .`, `mypy event_jepa_cube/`, `cargo test`, and `pytest tests/`.\n",
    )
    _write_text(
        root / "CONTRIBUTING.md",
        "# Contributing to JCube\n\n"
        'Use `pip install -e ".[test]"` and `JCUBE_REQUIRE_NATIVE=1 pytest tests/`.\n'
        f"Rust toolchain: `{RUST_TOOLCHAIN}`. Activate commit-msg hook via `git config core.hooksPath .githooks`.\n"
        "Lazy PyTorch modules (`_LAZY_TORCH_EXPORTS`): `tail_flow`, `reference_hyper_tail_flow`, "
        "`hyper_encoder`, `regularizers`, `predictors`, `bijepa`.\n"
        "See [Charter](docs/engineering/CHARTER.md) and [Invariants](docs/engineering/INVARIANTS.md).\n",
    )
    _write_text(
        root / ".well-known" / "agent-card.json",
        json.dumps(
            {
                "schema_version": "1.0",
                "name": "JCube (event-jepa-cube)",
                "version": PACKAGE_VERSION,
                "repository": REPO_URL,
                "license": LICENSE_ID,
            },
            indent=2,
        )
        + "\n",
    )
    _write_text(
        root / ".github" / "workflows" / "ci.yml",
        "name: CI\njobs:\n  lint:\n    runs-on: ubuntu-latest\n  test:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - run: JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short\n"
        "  legacy-model-reference:\n    runs-on: ubuntu-latest\n",
    )
    _write_text(
        root / ".github" / "PULL_REQUEST_TEMPLATE.md",
        "## Summary & Why\n\nExplain what changed and why.\n\n"
        "## Verification Evidence\n- [ ] Fresh command outputs (`ruff`, `pytest`, `cargo`) recorded\n\n"
        "## Invariants & Technical Debt\n- [ ] Checked `docs/engineering/INVARIANTS.md` (`INV-NNN`)\n"
        "- [ ] Logged any chosen debt in `docs/engineering/TECH_DEBT.md` (`TD-NNN`)\n\n"
        "## Tests, Changelog & Self-Critic Risk Review\n- [ ] Added regression tests\n"
        "- [ ] Updated `CHANGELOG.md` under `## [Unreleased]` / Breaking changes noted\n"
        "- [ ] Completed Self-Critic / Pre-Mortem / Rollback check\n",
    )

    # Minimal baseline code / docs / paper / lean / offline Rust crate
    _write_text(
        root / "event_jepa_cube" / "__init__.py",
        '"""Synthetic package root."""\n\nfrom __future__ import annotations\n\n__all__ = ["__version__"]\n'
        f'__version__ = "{PACKAGE_VERSION}"\n\n'
        "_LAZY_TORCH_EXPORTS: dict[str, tuple[str, str]] = {\n"
        '    "SIGReg": (".regularizers", "SIGReg"),\n'
        '    "MLPPredictor": (".predictors", "MLPPredictor"),\n'
        '    "BiJEPATrainer": (".bijepa", "BiJEPATrainer"),\n'
        '    "HyperPlatonicEncoder": (".hyper_encoder", "HyperPlatonicEncoder"),\n'
        '    "TailFlow": (".tail_flow", "TailFlow"),\n'
        '    "PerceiverFlowHypernet": (".reference_hyper_tail_flow", "PerceiverFlowHypernet"),\n'
        "}\n",
    )
    _write_text(
        root / "event_jepa_cube" / "ontology.py",
        '"""Synthetic ontology module."""\n\nfrom __future__ import annotations\n\n__all__ = ["SCHEMA_VERSION"]\n'
        "SCHEMA_VERSION = 1\n",
    )
    _write_text(
        root / "event_jepa_cube" / "native_graph.py",
        '"""Synthetic native graph module."""\n\nfrom __future__ import annotations\n\n__all__ = ["ABI_VERSION"]\n'
        "ABI_VERSION = 1\n",
    )
    _write_text(
        root / "tests" / "test_ontology_model.py",
        '"""Synthetic unit test."""\n\nfrom __future__ import annotations\n\n\ndef test_placeholder_parity() -> None:\n'
        "    assert 1 + 1 == 2\n",
    )
    _write_text(root / "lean" / "lean-toolchain", f"{LEAN_TOOLCHAIN}\n")
    _write_text(root / "lean" / "TailFlow" / "Theorems.lean", "-- Zero sorry formal proofs\n")
    _write_text(root / "paper" / "references.bib", "@article{keshav2007, title={How to Read a Paper}}\n")
    _write_text(root / "paper" / "tailflow_references.bib", "@article{tailflow2026, title={TailFlow}}\n")
    _write_text(root / "paper" / "streaming_evt_references.bib", "@article{evt2026, title={Streaming EVT}}\n")

    # Offline zero-dependency Rust crate (rustfmt-clean, clippy-clean, Cargo.lock v4)
    _write_text(root / "rust-toolchain.toml", f'[toolchain]\nchannel = "{RUST_TOOLCHAIN}"\n')
    _write_text(
        root / "rust" / "Cargo.toml",
        '[package]\nname = "jcube-synth-crate"\nversion = "0.3.0"\nedition = "2021"\nlicense = "MIT"\n\n'
        '[lib]\ncrate-type = ["rlib"]\n',
    )
    _write_text(
        root / "rust" / "Cargo.lock",
        "# This file is automatically @generated by Cargo.\n# It is not intended for manual editing.\n"
        'version = 4\n\n[[package]]\nname = "jcube-synth-crate"\nversion = "0.3.0"\n',
    )
    _write_text(
        root / "rust" / "src" / "lib.rs",
        'pub const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\\0").as_bytes();\n\n'
        "pub fn abi_version() -> u32 {\n    1\n}\n\n#[cfg(test)]\nmod tests {\n"
        "    use super::abi_version;\n\n    #[test]\n    fn abi_version_is_one() {\n"
        "        assert_eq!(abi_version(), 1);\n    }\n}\n",
    )

    # Baseline docs
    for doc_name in BASELINE_DOCS_README_LINKS:
        _write_text(root / "docs" / doc_name, f"# {doc_name}\n\nBaseline documentation stub.\n")

    # Root AGENTS.md (plain Markdown, no frontmatter, <8000 bytes)
    _write_text(
        root / "AGENTS.md",
        f"# JCube: TailFlow, HyperTailFlow & Event-JEPA-Cube (`event-jepa-cube` v{PACKAGE_VERSION})\n\n"
        "Vision: Machine-verified, zero-torch heavy-tailed probabilistic modeling and "
        "Arrow-first temporal graph intelligence.\n"
        "Canonical Charter: [CHARTER.md](docs/engineering/CHARTER.md) | "
        "Author: Dionisio Chiuratto Agourakis (`josaum`, ORCID `0009-0000-4863-9143`, MIT, "
        f"Python `>=3.11`, Rust `{RUST_TOOLCHAIN}`, Lean 4 `v4.36.0`).\n\n"
        "## Hard Invariants (`docs/engineering/INVARIANTS.md`, `INV-001`–`INV-012`)\n"
        "- Zero-`torch` runtime & PEP 562 lazy exports (`INV-001`, `_LAZY_TORCH_EXPORTS`: `tail_flow`, "
        "`reference_hyper_tail_flow`, `hyper_encoder`, `regularizers`, `predictors`, `bijepa`).\n"
        "- Pure-Rust C ABI (`no PyO3`, `INV-002`) and Lean 4 `0 sorry` (`INV-003`).\n"
        "- Identity, EVT, causal splits, native CI, hooks, commits, isolation, ADR immutability, "
        "debt (`INV-004`–`INV-012`).\n\n"
        "## Verified Commands\n"
        "- `ruff check . && ruff format --check .`\n"
        "- `mypy event_jepa_cube/ --ignore-missing-imports`\n"
        "- `cargo fmt --manifest-path rust/Cargo.toml -- --check && "
        "cargo test --manifest-path rust/Cargo.toml --locked`\n"
        "- `JCUBE_REQUIRE_NATIVE=1 pytest tests/ -v --tb=short`\n"
        "- `cd lean && lake build`\n\n"
        "## Directory Map & Progressive Disclosure Index\n"
        "- `event_jepa_cube/`, `rust/`, `lean/`, `tests/`, `docs/`, `.agents/`\n"
        "- **Rules (`.agents/rules/`):** `invariants-and-architecture.md`, `python-standards.md`, "
        "`rust-and-lean-standards.md`, `testing-standards.md`, `git-and-evolution.md`, "
        "`problem-solving-and-research.md`, `self-critic-and-tech-debt.md`, `docs-and-changelog.md`.\n"
        "- **Skills (`.agents/skills/`):** `/swe-problem-structuring`, `/swe-problem-solving`, "
        "`/sota-paper-research`, `/hypothesis-and-discovery`, `/session-and-milestone-ops`, "
        "`/adr-and-evolution`, `/self-critic-and-debt`, `/test-and-git-hygiene`.\n"
        "- **Custom Subagents (`.agents/agents/`):** `self-critic.md`, `research-synthesizer.md`.\n"
        "- **Docs:** `docs/engineering/`, `docs/adr/`, `docs/research/`.\n",
    )

    # 8 Modular Rules under .agents/rules/
    rules_content: dict[str, str] = {
        "invariants-and-architecture.md": (
            "---\ntrigger: model_decision\n"
            'description: "Enforce JCube invariants, acyclic modular boundaries, and ADR gate for changes."\n---\n\n'
            "# Invariants and Architecture\n\n"
            "All hard invariants live in `docs/engineering/INVARIANTS.md` (`INV-001`..`INV-012`).\n"
            "Five-tier enforcement hierarchy: Formal Proof/Type System (Lean/Types), "
            "Design by Contract (DbC Runtime Asserts), "
            "Property-Based/Unit Tests (PBT), Fitness Functions (CI), and Review Gate.\n"
            "Lazy PyTorch modules (`_LAZY_TORCH_EXPORTS`): `tail_flow`, `reference_hyper_tail_flow`, "
            "`hyper_encoder`, `regularizers`, `predictors`, `bijepa`.\n"
            "Relaxing or removing any invariant requires an accepted ADR under `docs/adr/`.\n"
            "Keep domain boundaries acyclic and modular; ban `utils/`/`misc/`/`helpers/` dumping grounds; "
            "use explicit `__all__` or `pub` APIs.\n"
        ),
        "python-standards.md": (
            "---\ntrigger: glob\n"
            'description: "Enforce zero-torch Python 3.11+ standards, PEP 562 lazy exports, ruff, and mypy."\n'
            'globs: "event_jepa_cube/**/*.py, tests/**/*.py, .agents/scripts/**/*.py"\n---\n\n'
            "# Python Standards\n\n"
            "- Enforce zero-`torch` runtime and PEP 562 `__getattr__` lazy exports (`_LAZY_TORCH_EXPORTS`: "
            "`tail_flow`, `reference_hyper_tail_flow`, `hyper_encoder`, `regularizers`, `predictors`, `bijepa`).\n"
            "- Use `pyarrow` Arrow-first interfaces, explicit `__all__`, and ban `utils/`/`misc/` dumping grounds.\n"
            "- Pass `ruff check .`, `ruff format --check .`, and `mypy event_jepa_cube/`.\n"
        ),
        "rust-and-lean-standards.md": (
            "---\ntrigger: glob\n"
            'description: "Enforce pure-Rust C ABI, Arrow C Data Interface, clippy, and Lean 4 zero-sorry proofs."\n'
            'globs: "rust/**/*.rs, rust/Cargo.toml, lean/**/*.lean"\n---\n\n'
            "# Rust and Lean Standards\n\n"
            f"- Pure-Rust `{RUST_TOOLCHAIN}` C ABI & Arrow C Data Interface only (no PyO3); "
            "run `cargo fmt`, `cargo clippy`, `cargo test`.\n"
            "- Lean 4 `v4.36.0` proofs MUST build via `lake build` with `0 sorry` and `0 admit`.\n"
        ),
        "testing-standards.md": (
            "---\ntrigger: glob\n"
            'description: "Enforce testing pyramid, F.I.R.S.T., AAA, regression tests, PBT, mutation, and CI."\n'
            'globs: "tests/**/*.py, event_jepa_cube/**/*.py, rust/**/*.rs"\n---\n\n'
            "# Testing Standards\n\n"
            "- Follow Hybrid Test Pyramid / Testing Trophy, F.I.R.S.T., "
            "and AAA (Arrange-Act-Assert) / Given-When-Then.\n"
            "- Every bug fix requires a deterministic regression test.\n"
            "- Use property-based testing (Hypothesis / `proptest`) and "
            "diff-scoped mutation audits (`mutmut` / `cargo-mutants`).\n"
            "- Never skip or weaken assertions without a tracked `TD-NNN` entry in `docs/engineering/TECH_DEBT.md`.\n"
            "- Verify `docs/engineering/INVARIANTS.md` (`INV-NNN`) via torchless "
            "`JCUBE_REQUIRE_NATIVE=1 pytest`, `cargo test`, and Lean `lake build` (`0 sorry`).\n"
        ),
        "git-and-evolution.md": (
            "---\ntrigger: model_decision\n"
            'description: "Enforce Conventional Commits, trunk-based PRs, SemVer, ADRs, and AI provenance."\n---\n\n'
            "# Git and Evolution\n\n"
            "- Follow Conventional Commits 1.0.0, atomic bisectable commits, "
            "trunk-based short-lived branches, small PRs, and SemVer 2.0.0.\n"
            "- Activate local commit-msg hook with `git config core.hooksPath .githooks`.\n"
            "- Explain Why > What in commit bodies and use `Co-Authored-By:` / `BREAKING CHANGE:` trailers.\n"
            "- Use Expand-and-Contract (Parallel Change) for schema evolution "
            "respecting Hyrum's Law deprecation windows.\n"
            "- Update `CHANGELOG.md` (`[Unreleased]`) and `CITATION.cff`; "
            "apply conditional attribution scaling (solo -> `CODEOWNERS` -> `CRediT`).\n"
        ),
        "problem-solving-and-research.md": (
            "---\ntrigger: model_decision\n"
            'description: "Guide Cynefin/SCQA/MECE structuring, Polya debugging, spikes, and SOTA research."\n---\n\n'
            "# Problem Solving and Research\n\n"
            "- Use `/swe-problem-structuring` (Cynefin, SCQA, MECE, 5 Whys, "
            "Fishbone/Fault Tree) for upstream framing.\n"
            "- Use `/swe-problem-solving` (Pólya, Scientific Debugging, "
            "Walking Skeleton, Tracer Bullets) for execution.\n"
            "- Log falsifiable `HYP-NNN` hypotheses, timeboxed spikes, and negative results in "
            "`docs/research/HYPOTHESES_AND_DISCOVERIES.md`.\n"
        ),
        "self-critic-and-tech-debt.md": (
            "---\ntrigger: model_decision\n"
            'description: "Mandate fresh verification evidence, pre-mortem self-critic, Fowler quadrant, TD-NNN."\n'
            "---\n\n"
            "# Self-Critic and Technical Debt\n\n"
            "- Require fresh post-edit command verification evidence before claiming completion.\n"
            "- Run Gary Klein Pre-Mortem, 5-point Self-Critic rubric (Steelman, Edge/Failure Modes, Invariants), "
            "and Cognitive Bias audit (Confirmation Bias, Sunk Cost, Anchoring, Premature Optimization).\n"
            "- Classify debt via Martin Fowler Tech Debt Quadrant (Deliberate/Prudent/Reckless) in "
            "`docs/engineering/TECH_DEBT.md` and cite `TODO(TD-NNN)`.\n"
        ),
        "docs-and-changelog.md": (
            "---\ntrigger: glob\n"
            'description: "Enforce Diataxis 4-quadrant docs, Keep a Changelog 2.0.0, SemVer, and attribution."\n'
            'globs: "docs/**/*.md, CHANGELOG.md, README.md"\n---\n\n'
            "# Docs and Changelog\n\n"
            "- Separate documentation into Diátaxis 4 quadrants: Tutorials, How-to guides, Reference, Explanation.\n"
            "- Maintain `CHANGELOG.md` per Keep a Changelog 2.0.0 (`[Unreleased]`, Added, Changed, "
            "Deprecated, Removed, Fixed, Security) and SemVer 2.0.0.\n"
            "- Never dump raw `git log` output; follow LLM-draft / human-curate discipline.\n"
            "- Preserve `CITATION.cff` and `Co-Authored-By` provenance; avoid solo `CODEOWNERS` bloat.\n"
        ),
    }
    for fname, content in rules_content.items():
        _write_text(root / ".agents" / "rules" / fname, content)

    # 8 Skills under .agents/skills/ + references/
    skills_specs: dict[str, tuple[str, str, str]] = {
        "swe-problem-structuring": (
            "Structure ambiguous problems using Cynefin, SCQA, MECE Issue Trees, and RFCs. "
            "Do not use for routine debugging or implementation execution.",
            "# SWE Problem Structuring\n\nSee [Playbook](references/playbook.md).\n"
            "Outputs durable decisions to `docs/adr/` (`adr-and-evolution` ADR).\n",
            "# Problem Structuring Playbook\n\n"
            "- Cynefin 5C domains: Clear, Complicated, Complex, Chaotic, Confused (Aporetic).\n"
            "- SCQA framing, MECE Issue Trees, First Principles.\n"
            "- Google Design Docs / RFCs with mandatory Non-Goals, Alternatives, and RFC 2119 (MUST, SHOULD, MAY).\n"
            "- Root-cause analysis: 5 Whys, Fishbone (Ishikawa), Fault Tree Analysis.\n",
        ),
        "swe-problem-solving": (
            "Solve engineering defects and deliver slices using Polya, Scientific Debugging, and Inversion. "
            "Do not use for upstream RFC design framing.",
            "# SWE Problem Solving\n\nSee [Playbook](references/playbook.md).\n"
            "Convert every root-cause MRE / `git bisect` fix into a permanent deterministic regression test.\n",
            "# Problem Solving Playbook\n\n"
            "- Pólya 4-Step Method: Understand, Devise a Plan, Carry Out, Look Back.\n"
            "- Scientific Debugging: Minimal Reproducible Example (MRE), hypothesis, `git bisect`, Delta Debugging.\n"
            "- Inversion, Steelmanning, Walking Skeleton, Tracer Bullets.\n",
        ),
        "sota-paper-research": (
            "Review state-of-the-art papers using Keshav 3-Pass, Five Cs, and BibTeX hygiene. "
            "Do not use for running local experimental spikes or logging hypotheses.",
            "# SOTA Paper Research\n\nSee [Critique Card](references/critique-card.md).\n",
            "# Paper Critique Card & Keshav Protocol\n\n"
            "- Keshav 3-Pass Protocol (Pass 1, Pass 2, Pass 3) and Five Cs: "
            "Category, Context, Correctness, Contributions, Clarity.\n"
            "- Verbatim primary-source reading provenance; Paper-to-Benchmark Spike bridge.\n"
            "- Fields: Assumptions, Limitations / Failure Modes, Reproducibility, DOI / arXiv / BibTeX.\n",
        ),
        "hypothesis-and-discovery": (
            "Log falsifiable hypotheses, timeboxed spikes, and negative results in the lab notebook. "
            "Do not use for SOTA paper literature reviews.",
            "# Hypothesis and Discovery\n\nSee [Lab Template](references/template.md).\n",
            "# Lab Notebook Template\n\n"
            "- Falsifiable `HYP-NNN`: We believe ... will result in ... We will know this is true when ...\n"
            "- Timeboxed throwaway spikes and mandatory Negative Results logging.\n",
        ),
        "session-and-milestone-ops": (
            "Manage session logs, milestone charters, release readiness gates, and blameless postmortems. "
            "Do not use for low-level code debugging.",
            "# Session and Milestone Ops\n\nSee [Templates](references/templates.md).\n"
            "Updates `docs/engineering/ROADMAP_AND_MILESTONES.md`, `SESSION_LOG.md`, and `LESSONS_LEARNED.md`.\n",
            "# Ops Templates\n\n"
            "- Milestone Charter: Objective, Non-Goals, Dependencies, Risks, binary verifiable DoD / Exit Criteria.\n"
            "- Release Readiness Gate: tests/invariants, `CHANGELOG.md`, `TECH_DEBT.md`, rollback plan.\n"
            "- Google SRE Blameless Postmortem: timeline, root cause, action items, "
            "graduation into `LESSONS_LEARNED.md`.\n",
        ),
        "adr-and-evolution": (
            "Author immutable MADR 4.0.0 ADRs, Y-Statements, and Expand-and-Contract migrations. "
            "Do not use for minor bug fixes that do not change architecture.",
            "# ADR and Evolution\n\nSee [MADR Guide](references/madr.md).\n",
            "# MADR 4.0.0 & Evolution Guide\n\n"
            "- Accepted ADRs are immutable (supersede, never rewrite in-place).\n"
            "- Olaf Zimmermann Y-Statements in `docs/adr/DECISION_LOG.md`.\n"
            "- Expand-and-Contract (Parallel Change), Hyrum's Law deprecation policy.\n"
            "- Keep a Changelog 2.0.0 (`[Unreleased]`), SemVer 2.0.0, `CHANGELOG.md` curation.\n",
        ),
        "self-critic-and-debt": (
            "Run Gary Klein Pre-Mortem, adversarial self-critic audits, and Fowler Tech Debt logging. "
            "Do not use for feature architecture drafting.",
            "# Self-Critic and Technical Debt\n\nSee [Rubric](references/rubric.md).\n",
            "# Self-Critic Rubric & Debt Register\n\n"
            "- Gary Klein 7-step Pre-Mortem connecting failure anticipation with retrospective learning.\n"
            "- 5-point Self-Critic rubric: Evidence, Steelman, Edge/Failure Modes, Invariants, Cognitive Bias Audit "
            "(Confirmation Bias, Sunk Cost, Anchoring, Premature Optimization).\n"
            "- Martin Fowler Tech Debt Quadrant (Deliberate, Prudent, Reckless) in "
            "`docs/engineering/TECH_DEBT.md` and `TODO(TD-NNN)`.\n",
        ),
        "test-and-git-hygiene": (
            "Enforce Conventional Commits, git hooks, PR templates, and testing pyramid discipline. "
            "Do not use for SOTA paper reviews or architectural RFCs.",
            "# Test and Git Hygiene\n\nSee [Checklist](references/checklist.md).\n"
            "References `.github/PULL_REQUEST_TEMPLATE.md`, `.githooks/commit-msg` "
            "(`git config core.hooksPath .githooks`), "
            "and `.agents/scripts/commit_msg_check.py`.\n",
            "# Git & Test Checklist\n\n"
            "- Conventional Commits 1.0.0, `git bisect`, SemVer 2.0.0, "
            "annotated tags (`git tag -a`), Keep a Changelog `[Unreleased]`.\n"
            "- `commit-msg` hook via `.githooks/commit-msg`.\n",
        ),
    }
    for sname, (desc, body, ref_body) in skills_specs.items():
        ref_name = re.search(r"\(references/([^)]+)\)", body)
        assert ref_name is not None
        _write_text(
            root / ".agents" / "skills" / sname / "SKILL.md",
            f'---\nname: {sname}\ndescription: "{desc}"\n---\n\n{body}',
        )
        _write_text(root / ".agents" / "skills" / sname / "references" / ref_name.group(1), ref_body)

    # 2 Custom Read-Only Specialist Agents
    _write_text(
        root / ".agents" / "agents" / "self-critic.md",
        "---\nname: self-critic\n"
        'description: "Read-only adversarial reviewer running Pre-Mortem, evidence checks, and debt audits."\n'
        'subagent: true\nmainAgent: false\nmodel: inherit\ncommandExecutionPolicy: "off"\n---\n\n'
        "# Self-Critic Specialist\n\n"
        "Perform adversarial review, Gary Klein Pre-Mortem, 5-point Self-Critic rubric, cognitive bias audit "
        "(Confirmation Bias, Sunk Cost, Anchoring), fresh verification evidence inspection, "
        "lazy PyTorch `_LAZY_TORCH_EXPORTS` checks (`tail_flow`, `reference_hyper_tail_flow`, `hyper_encoder`, "
        "`regularizers`, `predictors`, `bijepa`), "
        "and `TECH_DEBT.md` (`TD-NNN`) checks.\n"
        "Never modify files; report concrete falsifiable findings grounded in observed command outputs.\n",
    )
    _write_text(
        root / ".agents" / "agents" / "research-synthesizer.md",
        "---\nname: research-synthesizer\n"
        'description: "Read-only SOTA literature synthesis specialist applying Keshav 3-Pass and verbatim reading."\n'
        'subagent: true\nmainAgent: false\nmodel: inherit\ncommandExecutionPolicy: "off"\n---\n\n'
        "# Research Synthesizer Specialist\n\n"
        "Apply Keshav 3-Pass Protocol and verbatim primary-source reading to synthesize papers into "
        "`docs/research/SOTA_LITERATURE.md` and `docs/research/HYPOTHESES_AND_DISCOVERIES.md`.\n"
        "Forbid hallucinated citations or unverified claims; preserve BibTeX/DOI provenance.\n",
    )

    # .agents/hooks.json
    hooks_obj = {
        "jcube-engineering-guardrails": {
            "enabled": True,
            "PreToolUse": [
                {
                    "matcher": "run_command",
                    "hooks": [
                        {
                            "type": "command",
                            "command": "python3 ./scripts/pre_tool_guard.py",
                            "timeout": 10,
                        }
                    ],
                },
                {
                    "matcher": "write_file|edit_file|write_to_file|replace_file_content|multi_replace_file_content",
                    "hooks": [
                        {
                            "type": "command",
                            "command": "python3 ./scripts/pre_tool_guard.py",
                            "timeout": 10,
                        }
                    ],
                },
            ],
        }
    }
    _write_text(root / ".agents" / "hooks.json", json.dumps(hooks_obj, indent=2) + "\n")

    # .agents/scripts/
    scripts_dir = root / ".agents" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    if copy_scripts_from is not None and (copy_scripts_from / ".agents" / "scripts").is_dir():
        for sname in EXPECTED_SCRIPTS:
            src_script = copy_scripts_from / ".agents" / "scripts" / sname
            if src_script.is_file():
                shutil.copy2(src_script, scripts_dir / sname)
    if not (scripts_dir / "pre_tool_guard.py").is_file():
        _write_text(scripts_dir / "pre_tool_guard.py", _SYNTH_PRE_TOOL_GUARD)
    if not (scripts_dir / "commit_msg_check.py").is_file():
        _write_text(scripts_dir / "commit_msg_check.py", _SYNTH_COMMIT_MSG_CHECK)
    if not (scripts_dir / "validate_customizations.py").is_file():
        _write_text(scripts_dir / "validate_customizations.py", _SYNTH_VALIDATE_CUSTOMIZATIONS)

    # .githooks/commit-msg
    githook = root / ".githooks" / "commit-msg"
    _write_text(
        githook,
        "#!/usr/bin/env sh\n"
        "# Activate via: git config core.hooksPath .githooks\n"
        'exec python3 .agents/scripts/commit_msg_check.py "$1"\n',
    )
    githook.chmod(0o755)

    # Living Engineering Governance Docs (docs/engineering/)
    _write_text(
        root / "docs" / "engineering" / "CHARTER.md",
        "# Project Charter — JCube (`event-jepa-cube`)\n\n"
        "## Canonical Title\nJCube: TailFlow, HyperTailFlow & Event-JEPA-Cube "
        f"(`event-jepa-cube`, v{PACKAGE_VERSION}, MIT, Python `>=3.11`, Rust `{RUST_TOOLCHAIN}`, Lean 4 `v4.36.0`).\n"
        "Repository: https://github.com/josaum/jcube\n\n"
        "## North-Star Vision\nMachine-verified, zero-torch heavy-tailed probabilistic modeling "
        "and Arrow-first temporal graph intelligence.\n\n"
        "## Unambiguous Description\nSingle-pass heavy-tailed normalizing flows, "
        "pure-Rust Arrow IPC kernels, and Lean 4 (`v4.36.0`) formal proofs.\n\n"
        "## Explicit Non-Goals\nNot a PyTorch-mandatory runtime; "
        "not a PyO3 extension; not a multi-team enterprise ORM.\n\n"
        "## Attribution Policy (Conditional Scaling)\n"
        "- Active Mode (Solo + AI-Provenance): Dionisio Chiuratto Agourakis (`josaum`, "
        "ORCID `0009-0000-4863-9143`), `LICENSE`, `CITATION.cff`, and `Co-Authored-By:` git trailers.\n"
        "- Conditional Small Team Tier (2-5 active maintainers): add `CODEOWNERS` and DRI ownership.\n"
        "- Conditional Multi-Team / Research Tier (6+ contributors): adopt `All Contributors`, "
        "`CRediT` (`ANSI/NISO Z39.104-2022` 14 roles), and RACI.\n\n"
        "## Repository Layout & Diátaxis Architecture\n"
        "Top-level layout: `event_jepa_cube/`, `rust/`, `lean/`, `tests/`, `docs/`, `.agents/`.\n"
        "Diátaxis 4 quadrants: Tutorials, How-to guides, Reference, Explanation.\n",
    )

    inv_rows = [
        "| ID | Category | Statement | Rationale | Enforcement Tier & Locus |",
        "|---|---|---|---|---|",
        (
            "| INV-001 | Runtime | Zero-`torch` runtime & PEP 562 `__getattr__` lazy exports (`_LAZY_TORCH_EXPORTS`) | "
            "Keep core lightweight | Tier 4 Fitness: `pyproject.toml`, `event_jepa_cube/__init__.py` |"
        ),
        (
            f"| INV-002 | FFI | Pure-Rust `{RUST_TOOLCHAIN}` C ABI (`no PyO3`, Arrow C Data Interface) | "
            "Zero ABI lock-in | Tier 1/4: `rust/Cargo.toml`, `event_jepa_cube/native_graph.py` |"
        ),
        (
            "| INV-003 | Proofs | Lean 4 `v4.36.0` `0 sorry` & `0 admit` proofs | "
            "Mathematical soundness | Tier 1 Formal Proof: `lean/TailFlow/Theorems.lean` |"
        ),
        (
            "| INV-004 | Identity | Deterministic external node identity & safe Arrow artifacts | "
            "No unsafe pickle | Tier 2/3 DbC & Unit: `event_jepa_cube/ontology.py` |"
        ),
        (
            "| INV-005 | EVT | Monotonic tail & GPD exceedance guards | "
            "Numerical stability | Tier 2/3 DbC & PBT: `event_jepa_cube/ontology.py` |"
        ),
        (
            "| INV-006 | Causal | Zero-lookahead causal splits | "
            "Prevent target leakage | Tier 1/3 Proof & Test: `tests/test_ontology_model.py` |"
        ),
        (
            "| INV-007 | Native CI | `JCUBE_REQUIRE_NATIVE=1` mandatory in CI | "
            "Catch FFI regressions | Tier 4 Fitness Function: `.github/workflows/ci.yml` |"
        ),
        (
            "| INV-008 | Hooks | PreToolUse blocks via exit 0 protojson | "
            "Avoid fail-open | Tier 3/4: `.agents/scripts/pre_tool_guard.py` |"
        ),
        (
            "| INV-009 | Commits | Conventional Commits 1.0.0 enforced | "
            "Bisectable history | Tier 4 Hook: `.agents/scripts/commit_msg_check.py` |"
        ),
        (
            "| INV-010 | Isolation | `.agents/teamwork/` ignored & rule-free | "
            "Prevent discovery leakage | Tier 4 Validator: `.agents/scripts/validate_customizations.py` |"
        ),
        (
            "| INV-011 | Evolution | Accepted ADRs are immutable | "
            "Audit trail | Tier 5 Review Gate: `docs/adr/0000-use-madr-and-engineering-os.md` |"
        ),
        (
            "| INV-012 | Debt | Every skip/TODO cites `TD-NNN` | "
            "Explicit debt | Tier 5 Review Gate: `docs/engineering/TECH_DEBT.md` |"
        ),
    ]
    _write_text(
        root / "docs" / "engineering" / "INVARIANTS.md",
        "# Living Invariant Registry\n\n"
        "5-Tier Enforcement Hierarchy: Tier 1 Formal Proof / Type System (Lean/Types), "
        "Tier 2 Design by Contract (DbC Runtime Assertions), "
        "Tier 3 Property-Based / Unit Tests (PBT), Tier 4 Fitness Functions (CI), Tier 5 Review Gate.\n"
        "Relaxing any invariant requires an accepted ADR in [docs/adr](../adr/README.md).\n\n"
        + "\n".join(inv_rows)
        + "\n",
    )

    _write_text(
        root / "docs" / "engineering" / "ROADMAP_AND_MILESTONES.md",
        "# Roadmap and Major Milestones\n\n"
        "## Historical Milestones\n"
        "- `v0.3.0`, `v0.4.0`, `v0.5.0`, `v0.5.1` (2026-12-11): Arrow-first kernels, HyperTailFlow, Lean 4 proofs.\n\n"
        "## Upcoming Milestone: `v0.6.0` — Engineering OS & Native Parity\n"
        "- **Objective**: Consolidate Antigravity Engineering OS and full native graph parity.\n"
        "- **Explicit Non-Goals**: Multi-team RBAC platform or PyTorch runtime dependency.\n"
        f"- **Dependencies**: Rust `{RUST_TOOLCHAIN}` toolchain and torchless CI.\n"
        "- **Risks**: Drift between Python and Rust versions (`TD-004`).\n"
        "- **Definition of Done (DoD / Exit Criteria)**: 100% pass on "
        "`validate_customizations.py --strict`, `ruff`, `cargo test`, `JCUBE_REQUIRE_NATIVE=1 pytest`.\n\n"
        "## Release Readiness Gate\n"
        "- All tests and `docs/engineering/INVARIANTS.md` green.\n"
        "- `CHANGELOG.md` curated from `[Unreleased]`.\n"
        "- `docs/engineering/TECH_DEBT.md` (`TD-NNN`) repayment triggers reviewed.\n"
        "- Rollback / migration path verified.\n",
    )

    _write_text(
        root / "docs" / "engineering" / "SESSION_LOG.md",
        "# Session Log\n\n"
        "## 2026-12-13 — Antigravity Engineering OS Foundation\n"
        "- **Goal**: Establish rules, skills, hooks, and living governance docs.\n"
        "- **Deliverables**: `AGENTS.md`, `.agents/`, `docs/engineering/`, `docs/adr/`, `docs/research/`, "
        "`tests/e2e_antigravity/`.\n"
        "- **Decisions**: Adopted MADR 4.0.0 (`0000-use-madr-and-engineering-os.md`) "
        "and Solo + AI-Provenance attribution.\n"
        "- **Verification**: `validate_customizations.py --strict` (exit `0`), `ruff check .` (exit `0`), "
        "`cargo test --locked` (exit `0`), `pytest tests/e2e_antigravity/` (100% passed, exit `0`).\n"
        "- **Next Step / Blockers**: Execute `v0.6.0` Release Readiness Gate; zero open M5 blockers.\n",
    )

    _write_text(
        root / "docs" / "engineering" / "LESSONS_LEARNED.md",
        "# Lessons Learned Knowledge Base\n\n"
        "Grounded in Google SRE Blameless Postmortems (systemic root cause, timeline, action items). "
        "Recurring lessons MUST graduate into deterministic `.agents/rules/`, "
        "`.agents/hooks.json` guards, or automated regression tests.\n\n"
        "## LL-001: Always Quote YAML Globs & Use Snake-Case Triggers\n"
        "- Systemic root cause: Unquoted `*` parsed as YAML alias; camelCase triggers silently ignored.\n"
        "- Graduation: Enforced in `validate_customizations.py` and `.agents/rules/`.\n\n"
        "## LL-002: Exit 0 with Strict Protojson for PreToolUse Denials\n"
        "- Systemic root cause: Non-zero hook exit fails open in Antigravity.\n"
        "- Graduation: Enforced in `pre_tool_guard.py` and E2E Tier 2 boundary tests.\n",
    )

    td_entries = [
        ("TD-001", "Ruff target-version = py39 vs requires-python >= 3.11", "pyproject.toml"),
        ("TD-002", "12 legacy training scripts in ruff extend-exclude", "pyproject.toml"),
        ("TD-003", "Unused mypy overrides (lightgbm, sklearn)", "pyproject.toml"),
        ("TD-004", "Rust crate version 0.3.0 vs Python 0.5.1", "rust/Cargo.toml"),
        ("TD-005", "Lean 4 lake build not yet wired into GitHub CI", ".github/workflows/ci.yml"),
        ("TD-006", "Tracked LaTeX auxiliary files in reports/", "reports/"),
        ("TD-007", "Missing root tests/conftest.py and pytest markers", "tests/"),
        ("TD-008", "Legacy PyTorch reference modules pending deprecation window", "event_jepa_cube/"),
    ]
    td_summary = [
        "| ID | Status | Quadrant | Summary | Target |",
        "| :--- | :--- | :--- | :--- | :--- |",
        *[f"| `{td_id}` | Open | Deliberate & Prudent | {title} | `v0.6.0` |" for td_id, title, _ in td_entries],
    ]
    td_blocks = [
        "# Technical Debt Register (Martin Fowler Tech Debt Quadrant)\n\n"
        "Classifies explicit chosen debt by Fowler Quadrant (Deliberate/Inadvertent x Prudent/Reckless).\n\n"
        + "\n".join(td_summary)
        + "\n"
    ]
    for td_id, title, locus in td_entries:
        td_blocks.append(
            f"### {td_id} — {title}\n"
            f"- **Status**: Open\n"
            f"- **Date & Commit/Ref**: 2026-12-13 (`v0.5.1`)\n"
            f"- **Fowler Quadrant**: Deliberate & Prudent\n"
            f"- **Context & Rationale**: Accepted consciously to preserve release velocity "
            f"without breaking invariants.\n"
            f"- **Affected Files/Modules**: `{locus}`\n"
            f"- **Ongoing Cost/Interest**: Minor maintenance friction during CI and upgrades.\n"
            f"- **Repayment Trigger**: Before `v0.6.0` release readiness gate.\n"
            f"- **Owner & Target Milestone**: `josaum` — `v0.6.0`\n"
        )
    _write_text(root / "docs" / "engineering" / "TECH_DEBT.md", "\n".join(td_blocks) + "\n")

    # ADRs (docs/adr/)
    _write_text(
        root / "docs" / "adr" / "README.md",
        "# Architecture Decision Records (MADR 4.0.0)\n\n"
        "Statuses: `proposed`, `accepted`, `deprecated`, `superseded`. "
        "Accepted ADRs are immutable (supersede, never rewrite).\n\n"
        "| ADR | Title | Status | Date |\n"
        "| :--- | :--- | :--- | :--- |\n"
        "| [ADR-0000](0000-use-madr-and-engineering-os.md) | "
        "Use MADR 4.0.0 and Engineering OS | `accepted` | `2026-12-13` |\n\n"
        "- [DECISION_LOG.md](DECISION_LOG.md)\n",
    )
    _write_text(
        root / "docs" / "adr" / "0000-use-madr-and-engineering-os.md",
        "---\nstatus: accepted\ndate: 2026-12-13\n"
        'deciders: "Dionisio Chiuratto Agourakis"\nconsulted: "Antigravity Agents"\ninformed: "Contributors"\n---\n\n'
        "# 0000: Use MADR 4.0.0 and Antigravity Engineering OS\n\n"
        "## Context and Problem Statement\nEstablish durable architectural governance for JCube.\n\n"
        "## Considered Options\n1. MADR 4.0.0 + Y-Statements\n2. Ad-hoc notes\n\n"
        "## Decision Outcome\nChosen option: MADR 4.0.0. Accepted ADRs are immutable and may only be superseded.\n\n"
        "## Consequences\nClear time evolution and auditable invariant changes.\n",
    )
    _write_text(
        root / "docs" / "adr" / "DECISION_LOG.md",
        "# Lightweight Decision Log (Olaf Zimmermann Y-Statements)\n\n"
        "- **Y-001**: In the context of Antigravity customization hooks, facing fail-open risk on non-zero exits, "
        "we decided for exit 0 with strict camelCase protojson denial to achieve deterministic enforcement, "
        "accepting a small stdlib JSON parser in `pre_tool_guard.py`.\n",
    )

    # Research Docs (docs/research/)
    _write_text(
        root / "docs" / "research" / "HYPOTHESES_AND_DISCOVERIES.md",
        "# Engineering Lab Notebook — Hypotheses, Spikes & Discoveries\n\n"
        "Timeboxed Spikes run in throwaway isolated branches. "
        "Curiosities and Ideas graduate to falsifiable `HYP-NNN` entries.\n\n"
        "### HYP-001 — Native Rust Graph Kernel Determinism\n"
        "- **Hypothesis**: We believe pure-Rust Arrow IPC kernels will result in bit-identical embeddings; "
        "we will know this is true when `jcube-fit` matches Python `train_graph` across 3 seeds.\n"
        "- **Status**: Validated\n"
        "- **Verdict**: Validated\n\n"
        "### HYP-002 — Zero-Torch Packaging Overhead\n"
        "- **Hypothesis**: We believe removing `torch` from default extras will result in faster torchless CI; "
        "we will know this is true when CI resolves strictly with `pyarrow` and `duckdb`.\n"
        "- **Status**: Validated\n"
        "- **Verdict**: Validated\n\n"
        "## Negative Results\n"
        "- **NR-001**: Unquoted YAML wildcards in Antigravity rules failed parsing; "
        "documented to prevent recurrence.\n",
    )
    _write_text(
        root / "docs" / "research" / "SOTA_LITERATURE.md",
        "# State-of-the-Art (SOTA) Literature Hub\n\n"
        "Integrates [SOTA_2026.md](../SOTA_2026.md) and bibliographies "
        "[references.bib](../../paper/references.bib), [tailflow_references.bib](../../paper/tailflow_references.bib), "
        "and [streaming_evt_references.bib](../../paper/streaming_evt_references.bib).\n\n"
        "## Reading Protocol\n"
        "- Keshav 3-Pass Protocol (Pass 1, Pass 2, Pass 3) and Five Cs "
        "(Category, Context, Correctness, Contributions, Clarity).\n"
        "- Verbatim primary-source reading provenance and BibTeX/DOI/arXiv hygiene.\n"
        "- Paper-to-Benchmark Spike bridge linking candidate methods to "
        "[HYPOTHESES_AND_DISCOVERIES.md](HYPOTHESES_AND_DISCOVERIES.md) (`HYP-NNN`).\n",
    )

    # docs/README.md
    docs_links = [
        f"# JCube Documentation Index (`event-jepa-cube` v{PACKAGE_VERSION})\n",
        "## Baseline Guides",
        *[f"- [{name}]({name})" for name in BASELINE_DOCS_README_LINKS],
        "\n## Engineering Governance",
        *[f"- [{name}](engineering/{name})" for name in EXPECTED_ENGINEERING_DOCS],
        "\n## Architecture Decision Records",
        *[f"- [{name}](adr/{name})" for name in EXPECTED_ADR_DOCS],
        "\n## Research & Hypotheses",
        *[f"- [{name}](research/{name})" for name in EXPECTED_RESEARCH_DOCS],
    ]
    _write_text(root / "docs" / "README.md", "\n".join(docs_links) + "\n")

    # CHANGELOG.md (Keep a Changelog 2.0.0)
    _write_text(
        root / "CHANGELOG.md",
        "# Changelog\n\nAll notable changes follow Keep a Changelog 2.0.0 and Semantic Versioning 2.0.0.\n\n"
        "## [Unreleased]\n\n"
        "### Added\n"
        "- Antigravity Engineering OS rules, skills, read-only subagents, hooks, and living governance docs.\n"
        "- Native `jcube-fit` learning parity and post-`v0.5.1` engineering verification suite.\n\n"
        "## [0.5.1] - 2026-12-11\n\n### Fixed\n- Stabilized Arrow IPC exports.\n\n"
        "## [0.5.0] - 2026-12-11\n\n### Added\n- Pure-Rust Arrow C Data Interface kernels.\n\n"
        "## [0.4.0] - 2026-12-09\n\n### Added\n- HyperTailFlow calibrated flows.\n\n"
        "## [0.3.0] - 2026-07-26\n\n### Added\n- Rust `jcube-arrow-ipc` crate.\n\n"
        "## [0.1.0] - 2026-03-14\n\n### Added\n- Initial release.\n\n"
        "[Unreleased]: https://github.com/josaum/jcube/compare/v0.5.1...HEAD\n"
        "[0.5.1]: https://github.com/josaum/jcube/compare/v0.5.0...v0.5.1\n",
    )

    if init_git:
        subprocess.run(["git", "init", "-q"], cwd=str(root), check=False, capture_output=True)

    return root
