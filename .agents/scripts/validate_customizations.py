#!/usr/bin/env python3
"""Stdlib-only validator for JCube Antigravity customizations and governance docs.

Validates Interface Contracts #1-#4 from PROJECT.md:
- .gitignore isolation for .agents/teamwork/
- .agents/teamwork/ hygiene (zero AGENTS.md / GEMINI.md)
- Root AGENTS.md size and formatting
- .agents/rules/*.md flat structure, frontmatter, trigger/globs, and token budgets
- Absence of deprecated .agents/workflows/
- .agents/skills/*/SKILL.md frontmatter, negative triggers, limits, and link resolution
- .agents/agents/*.md frontmatter (and absence of tools: key)
- .agents/hooks.json strict protojson schema and relative path resolution
- Live dry-run verification of .agents/scripts/pre_tool_guard.py
- Living governance docs, ID conventions (INV/TD/HYP), and MADR 4.0.0 ADR frontmatter
- CHANGELOG.md Keep a Changelog structure
- Multi-manifest version sync (pyproject.toml, CITATION.cff, __init__.py, agent-card, docs, llms, Rust crate)
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

AGENTS_MD_MAX_BYTES = 8_000
AGENTS_MD_HARD_CAP = 24_000
RULE_MAX_BYTES = 16_000
ALWAYS_ON_MAX_BYTES = 20_000
RULE_DESC_MAX_CHARS = 240
SKILL_MAX_LINES = 400
SKILL_MAX_BYTES = 20_000
SKILL_DESC_MAX_CHARS = 1_024

KEBAB_CASE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
ADR_FILENAME_RE = re.compile(r"^\d{4}-[a-z0-9]+(?:-[a-z0-9]+)*\.md$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FM_KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:(?:\s+(.*)|\s*)$")
INLINE_COMMENT_RE = re.compile(r"\s+#.*$")
UNQUOTED_MAPPING_COLON_RE = re.compile(r":(?:\s|$)")
FENCE_OPEN_RE = re.compile(r"^[ \t]*(?:(`{3,})[^`]*$|(~{3,}).*$)")
NEG_TRIGGER_RE = re.compile(
    r"\b(do not use|don't use|not for|avoid using|never use|do not invoke|not intended for)\b",
    re.IGNORECASE,
)
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
EXTERNAL_SCHEME_RE = re.compile(r"^(?:https?|mailto|tel|ftp|data):", re.IGNORECASE)

INV_ID_RE = re.compile(r"\bINV-\d{3}\b")
TD_ID_RE = re.compile(r"\bTD-\d{3}\b")
HYP_ID_RE = re.compile(r"\bHYP-\d{3}\b")
HYP_NEGATIVE_RESULTS_RE = re.compile(r"\bnegative\s+results?\b", re.IGNORECASE)
HYP_FALSIFIABLE_RE = re.compile(
    r"(?:we\s+believe\b|will\s+result\s+in\b|know\s+(?:this\s+is\s+)?true\s+when\b|"
    r"\bfalsif(?:y|iable|ied|ication)\b|\bdisprov(?:e|able|en)\b|"
    r"\brefut(?:e|able|ed)\b|\binvalidat(?:e|ion)\b|\bnull\s+hypothesis\b|\bsuccess\s+criteria\b)",
    re.IGNORECASE,
)
MADR_STATUS_RE = re.compile(r"^(?:proposed|accepted|rejected|deprecated|superseded)\b", re.IGNORECASE)

MD_TABLE_SEP_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
MD_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")
TD_ENTRY_HEADING_RE = re.compile(r"^(#{2,4})\s+(?:\d+\.\s+)?(?:`|\*\*|\*|\[)?(TD-\d{3})\b")
INV_ENTRY_HEADING_RE = re.compile(r"^(#{2,4})\s+(?:\d+\.\s+)?(?:`|\*\*|\*|\[)?(INV-\d{3})\b")
TD_RANGE_HEADING_RE = re.compile(r"\bTD-\d{3}`?\s*(?:[-–—]+|\.\.|to)\s*`?TD-\d{3}\b", re.IGNORECASE)
INV_RANGE_HEADING_RE = re.compile(r"\bINV-\d{3}`?\s*(?:[-–—]+|\.\.|to)\s*`?INV-\d{3}\b", re.IGNORECASE)
TD_BULLET_FIELD_RE = re.compile(
    r"^\s*(?:[-*]|\d+\.)\s*(?:\*\*|__)?([^:\n*]+?)(?::\s*(?:\*\*|__)|(?:\*\*|__)?\s*:)\s*(.*)$"
)
TD_BOLD_FIELD_RE = re.compile(r"^\s*(?:\*\*|__)([^:\n*]+?)(?::\s*(?:\*\*|__)|(?:\*\*|__)\s*:)\s*(.*)$")

TD_CANONICAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("status", r"\bstatus\b"),
    ("date_commit", r"\b(?:date|commit|ref|sha|introduced|logged|chosen)\b"),
    ("fowler_quadrant", r"\b(?:fowler|quadrant)\b"),
    ("context_rationale", r"\b(?:context|rationale|reason|why)\b"),
    ("affected_files", r"\b(?:affected|files?|modules?|paths?|scope|locations?)\b"),
    ("ongoing_cost", r"\b(?:cost|interest|drag|impact|risk)\b"),
    ("repayment_trigger", r"\b(?:repayment|trigger|payback|condition|exit\s+criteria)\b"),
    ("owner_milestone", r"\b(?:owner|target\s+milestone|milestone|target)\b"),
)

INV_CONCRETE_LOCUS_RE = re.compile(
    r"(?:\[REVIEW-ONLY\]|\bTD-\d{3}\b|"
    r"[A-Za-z0-9_./-]+\.(?:py|rs|lean|toml|yml|yaml|json|md|sh)\b|"
    r"\b(?:cargo|pytest|ruff|mypy|lake\s+build|git\s+check-ignore)\b)",
    re.IGNORECASE,
)
INV_BACKTICK_SPAN_RE = re.compile(r"`([^`]+)`")
INV_PLACEHOLDER_RE = re.compile(
    r"^(?:(?:tbd|todo|n/?a|none|nil|null|pending|unknown|tba|fixme|placeholder|unassigned|wip)\b"
    r"|to\s+be\s+(?:determined|decided|defined|added|implemented)\b"
    r"|tier\s*[1-5](?:\s*(?:[-–—:()]\s*|\s+)(?:tbd|todo|n/?a|none|pending|tba|wip)\b.*)?$)",
    re.IGNORECASE,
)
INV_TIER_PLACEHOLDER_RE = re.compile(
    r"^(?:(?:tbd|todo|n/?a|none|nil|null|pending|unknown|tba|fixme|placeholder|unassigned|wip)\b"
    r"|to\s+be\s+(?:determined|decided|defined|added|implemented)\b"
    r"|tier\s*[1-5]\s*(?:[-–—:()]\s*|\s+)(?:tbd|todo|n/?a|none|pending|tba|wip)\b)",
    re.IGNORECASE,
)
INV_PUNCT_ONLY_RE = re.compile(r"^[\s\-–—_.,:/?+*~]+$")
INV_TIER_OR_ENFORCEMENT_RE = re.compile(
    r"(?:Tier\s*[1-5]|Enforcement|Locus|\[REVIEW-ONLY\]|\bTD-\d{3}\b|"
    r"Formal\s+Proof|DbC|PBT|Fitness\s+Function|Review(?:[^.\n]{0,45}Gate|[- ]Only)|Code\s+Review)",
    re.IGNORECASE,
)

CHANGELOG_UNRELEASED_RE = re.compile(r"^## \[Unreleased\]\s*$")
CHANGELOG_RELEASE_RE = re.compile(r"^## \[(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)\] - (\d{4}-\d{2}-\d{2})\s*$")
CHANGELOG_STRICT_SUB_RE = re.compile(r"^### (?:Added|Changed|Deprecated|Removed|Fixed|Security)\s*$")
CHANGELOG_HIST_SUB_RE = re.compile(r"^### (?:Added|Changed|Deprecated|Removed|Fixed|Security)\b.*$")
CITATION_VERSION_RE = re.compile(r"^version:\s*(.+)$")

VALID_RULE_TRIGGERS = frozenset({"always_on", "model_decision", "glob"})
VALID_EXEC_POLICIES = frozenset({"off", "auto", "eager", "sandbox"})
VALID_AGENT_MODELS = frozenset({"inherit", "flash_lite", "flash", "pro"})

ACTIVE_FILE_TOOLS: tuple[str, ...] = ("write_file", "edit_file")
RETIRED_FILE_TOOLS: tuple[str, ...] = ("write_to_file", "replace_file_content", "multi_replace_file_content")
WINDOWS_ABS_PATH_RE = re.compile(r"^[A-Za-z]:[/\\]")

HOOK_MATCHER_EVENTS = frozenset({"PreToolUse", "PostToolUse"})
HOOK_FLAT_EVENTS = frozenset({"SessionStart", "PreInvocation", "PostInvocation", "Stop"})
HOOK_ALL_EVENTS = HOOK_MATCHER_EVENTS | HOOK_FLAT_EVENTS
HOOK_GROUP_KEYS = HOOK_ALL_EVENTS | frozenset({"enabled"})
HOOK_MATCHER_KEYS = frozenset({"matcher", "hooks"})
HOOK_HANDLER_KEYS = frozenset({"type", "command", "timeout"})

MADR_REQUIRED_KEYS = ("status", "date", "deciders", "consulted", "informed")

GOVERNANCE_DOC_PATHS = (
    "docs/engineering/CHARTER.md",
    "docs/engineering/INVARIANTS.md",
    "docs/engineering/ROADMAP_AND_MILESTONES.md",
    "docs/engineering/SESSION_LOG.md",
    "docs/engineering/LESSONS_LEARNED.md",
    "docs/engineering/TECH_DEBT.md",
    "docs/adr/README.md",
    "docs/adr/0000-use-madr-and-engineering-os.md",
    "docs/adr/DECISION_LOG.md",
    "docs/research/HYPOTHESES_AND_DISCOVERIES.md",
    "docs/research/SOTA_LITERATURE.md",
)

GITIGNORE_TEAMWORK_PROBES = (
    ".agents/teamwork/probe.md",
    ".agents/teamwork/nested/state.json",
    ".agents/teamwork/sub/dir/file.txt",
)

GITIGNORE_MUST_TRACK_PROBES = (
    ".agents/rules/python-standards.md",
    ".agents/skills/x/SKILL.md",
    ".agents/agents/x.md",
    ".agents/hooks.json",
    ".agents/scripts/x.py",
)


@dataclass(frozen=True)
class ParsedField:
    key: str
    value: str | bool | list[str] | None
    raw: str
    quoted: bool
    quote_char: str | None
    is_list: bool
    is_multiline: bool
    line_no: int


@dataclass(frozen=True)
class FrontmatterResult:
    present: bool
    valid: bool
    error: str | None
    fields: dict[str, ParsedField]
    body: str
    body_start_line: int


@dataclass(frozen=True)
class CheckResult:
    category: str
    check: str
    status: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "check": self.check,
            "status": self.status,
            "path": self.path,
            "message": self.message,
        }


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str | None, str | None]:
    out: list[str] = []
    i = 1
    n = len(rest)
    escapes = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r", "/": "/"}
    while i < n:
        ch = rest[i]
        if ch == "\\":
            if i + 1 >= n:
                return None, f"Unterminated escape sequence in double-quoted string on line {line_no}"
            nxt = rest[i + 1]
            out.append(escapes.get(nxt, nxt))
            i += 2
            continue
        if ch == '"':
            after = rest[i + 1 :]
            trailing = after.strip()
            if trailing and not (after[0] in {" ", "\t"} and trailing.startswith("#")):
                return None, f"Unexpected trailing characters after closing quote on line {line_no}: {trailing!r}"
            return "".join(out), None
        out.append(ch)
        i += 1
    return None, f"Unterminated double-quoted string on line {line_no}"


def _parse_single_quoted(rest: str, line_no: int) -> tuple[str | None, str | None]:
    out: list[str] = []
    i = 1
    n = len(rest)
    while i < n:
        ch = rest[i]
        if ch == "'":
            if i + 1 < n and rest[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            after = rest[i + 1 :]
            trailing = after.strip()
            if trailing and not (after[0] in {" ", "\t"} and trailing.startswith("#")):
                return None, f"Unexpected trailing characters after closing quote on line {line_no}: {trailing!r}"
            return "".join(out), None
        out.append(ch)
        i += 1
    return None, f"Unterminated single-quoted string on line {line_no}"


def _parse_flow_list(rest: str, line_no: int) -> tuple[list[str] | None, str | None]:
    n = len(rest)
    i = 1
    in_single = False
    in_double = False
    close_idx = -1
    while i < n:
        ch = rest[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and rest[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif ch == "]":
            close_idx = i
            break
        i += 1

    if close_idx < 0:
        return None, f"Unterminated flow list on line {line_no}"
    after = rest[close_idx + 1 :]
    trailing = after.strip()
    if trailing and not (after[0] in {" ", "\t"} and trailing.startswith("#")):
        return None, f"Unexpected trailing characters after flow list on line {line_no}: {trailing!r}"

    inner = rest[1:close_idx].strip()
    if not inner:
        return [], None

    items: list[str] = []
    buf: list[str] = []
    j = 0
    in_single = False
    in_double = False
    while j < len(inner):
        ch = inner[j]
        if in_single:
            buf.append(ch)
            if ch == "'":
                if j + 1 < len(inner) and inner[j + 1] == "'":
                    buf.append(inner[j + 1])
                    j += 2
                    continue
                in_single = False
            j += 1
            continue
        if in_double:
            buf.append(ch)
            if ch == "\\" and j + 1 < len(inner):
                buf.append(inner[j + 1])
                j += 2
                continue
            if ch == '"':
                in_double = False
            j += 1
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
        elif ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == ",":
            token = "".join(buf).strip()
            buf = []
            if token:
                item, err = _unquote_list_item(token, line_no)
                if err is not None:
                    return None, err
                items.append(item)
        else:
            buf.append(ch)
        j += 1

    tail = "".join(buf).strip()
    if tail:
        item, err = _unquote_list_item(tail, line_no)
        if err is not None:
            return None, err
        items.append(item)

    return items, None


YAML_LEADING_INDICATORS = frozenset({"*", "&", "!", "%", "@", "`", ",", "]", "}", ">", "|"})


def _validate_unquoted_scalar(key: str, text: str, line_no: int) -> str | None:
    if not text:
        return None
    if text[0] in YAML_LEADING_INDICATORS:
        return (
            f"Unquoted YAML value for '{key}' on line {line_no} starts with reserved/indicator "
            f"character {text[0]!r}; wrap the value in quotes."
        )
    if text in {"-", "?"} or text.startswith("- ") or text.startswith("? "):
        return (
            f"Unquoted YAML value for '{key}' on line {line_no} starts with YAML block indicator "
            f"{text[:1]!r}; wrap the value in quotes."
        )
    if UNQUOTED_MAPPING_COLON_RE.search(text) is not None:
        return (
            f"Unquoted YAML value for '{key}' on line {line_no} contains ': ' or trailing ':'; "
            "wrap the value in quotes to avoid YAML mapping syntax errors."
        )
    return None


def _unquote_list_item(token: str, line_no: int) -> tuple[str, str | None]:
    if token.startswith('"'):
        val, err = _parse_double_quoted(token, line_no)
        return val or "", err
    if token.startswith("'"):
        val, err = _parse_single_quoted(token, line_no)
        return val or "", err
    cleaned = INLINE_COMMENT_RE.sub("", token).strip()
    if cleaned.startswith("#"):
        return "", None
    err = _validate_unquoted_scalar("list item", cleaned, line_no)
    if err is not None:
        return "", err
    return cleaned, None


def _coerce_unquoted_scalar(val: str) -> str | bool | None:
    lowered = val.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "~"}:
        return None
    return val


def _fold_block_lines(dedented: list[str]) -> str:
    paragraphs: list[str] = []
    current: list[str] = []
    for line in dedented:
        if not line.strip():
            if current:
                paragraphs.append(" ".join(current))
                current = []
            else:
                paragraphs.append("")
        else:
            current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current))
    return "\n".join(paragraphs)


def parse_frontmatter(text: str) -> FrontmatterResult:
    """Parse YAML frontmatter preserving quote, list, and multiline metadata."""
    cleaned = text.removeprefix("\ufeff")
    lines = cleaned.splitlines()
    if not lines or lines[0].rstrip() != "---":
        return FrontmatterResult(
            present=False,
            valid=True,
            error=None,
            fields={},
            body=cleaned,
            body_start_line=1,
        )

    end_idx = -1
    for idx in range(1, len(lines)):
        if lines[idx].rstrip() == "---":
            end_idx = idx
            break
    if end_idx < 0:
        return FrontmatterResult(
            present=True,
            valid=False,
            error="Unclosed YAML frontmatter (missing closing '---').",
            fields={},
            body="",
            body_start_line=1,
        )

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])
    body_start_line = end_idx + 2
    fields: dict[str, ParsedField] = {}

    i = 0
    total = len(fm_lines)
    while i < total:
        raw_line = fm_lines[i]
        line_no = i + 2
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        if raw_line[0] in {" ", "\t"}:
            return FrontmatterResult(
                present=True,
                valid=False,
                error=f"Unexpected indentation on YAML frontmatter line {line_no}: {raw_line!r}",
                fields=fields,
                body=body,
                body_start_line=body_start_line,
            )

        match = FM_KEY_RE.match(raw_line)
        if match is None:
            return FrontmatterResult(
                present=True,
                valid=False,
                error=f"Malformed YAML frontmatter line {line_no}: {raw_line!r}",
                fields=fields,
                body=body,
                body_start_line=body_start_line,
            )

        key = match.group(1)
        if key in fields:
            return FrontmatterResult(
                present=True,
                valid=False,
                error=f"Duplicate YAML frontmatter key '{key}' on line {line_no}.",
                fields=fields,
                body=body,
                body_start_line=body_start_line,
            )

        rest = (match.group(2) or "").strip()
        if rest.startswith("#"):
            rest = ""
        i += 1

        # Block scalar: >, >-, >+, |, |-, |+
        block_head = INLINE_COMMENT_RE.sub("", rest).strip()
        if block_head in {">", ">-", ">+", "|", "|-", "|+"}:
            block_lines: list[str] = []
            while i < total and (fm_lines[i].strip() == "" or fm_lines[i][0] in {" ", "\t"}):
                block_lines.append(fm_lines[i])
                i += 1
            non_blank = [ln for ln in block_lines if ln.strip()]
            min_indent = min((len(ln) - len(ln.lstrip(" \t")) for ln in non_blank), default=0)
            dedented = [ln[min_indent:] if len(ln) >= min_indent else "" for ln in block_lines]
            if block_head.startswith("|"):
                joined = "\n".join(dedented)
            else:
                joined = _fold_block_lines(dedented)
            if not block_head.endswith("+"):
                joined = joined.rstrip("\n")
            fields[key] = ParsedField(
                key=key,
                value=joined,
                raw=rest,
                quoted=False,
                quote_char=None,
                is_list=False,
                is_multiline=True,
                line_no=line_no,
            )
            continue

        # Empty value: may be empty scalar, block list (indented or 0-indent), or indented multiline text
        if rest == "":
            indented: list[tuple[int, str]] = []
            saw_non_list_indent = False
            while i < total:
                cur_ln = fm_lines[i]
                if cur_ln.strip() == "":
                    indented.append((i + 2, cur_ln))
                    i += 1
                    continue
                if cur_ln[0] in {" ", "\t"}:
                    cur_s = cur_ln.strip()
                    if cur_s and not cur_s.startswith("#") and not (cur_s == "-" or cur_s.startswith("- ")):
                        saw_non_list_indent = True
                    indented.append((i + 2, cur_ln))
                    i += 1
                    continue
                if not saw_non_list_indent and (cur_ln.rstrip() == "-" or cur_ln.startswith("- ")):
                    indented.append((i + 2, cur_ln))
                    i += 1
                    continue
                break
            non_blank_indented = [
                (ln_no, ln.strip()) for ln_no, ln in indented if ln.strip() and not ln.strip().startswith("#")
            ]
            if not non_blank_indented:
                fields[key] = ParsedField(
                    key=key,
                    value="",
                    raw="",
                    quoted=False,
                    quote_char=None,
                    is_list=False,
                    is_multiline=False,
                    line_no=line_no,
                )
                continue

            first_text = non_blank_indented[0][1]
            if first_text == "-" or first_text.startswith("- "):
                items: list[str] = []
                for item_ln, item_str in non_blank_indented:
                    if item_str == "-":
                        items.append("")
                        continue
                    if not item_str.startswith("- "):
                        return FrontmatterResult(
                            present=True,
                            valid=False,
                            error=f"Malformed YAML list item on line {item_ln}: {item_str!r}",
                            fields=fields,
                            body=body,
                            body_start_line=body_start_line,
                        )
                    item_val, err = _unquote_list_item(item_str[2:].strip(), item_ln)
                    if err is not None:
                        return FrontmatterResult(
                            present=True,
                            valid=False,
                            error=err,
                            fields=fields,
                            body=body,
                            body_start_line=body_start_line,
                        )
                    items.append(item_val)
                fields[key] = ParsedField(
                    key=key,
                    value=items,
                    raw="\n".join(ln for _, ln in indented),
                    quoted=False,
                    quote_char=None,
                    is_list=True,
                    is_multiline=True,
                    line_no=line_no,
                )
                continue

            folded = " ".join(text_ln for _, text_ln in non_blank_indented)
            err = _validate_unquoted_scalar(key, folded, non_blank_indented[0][0])
            if err is not None:
                return FrontmatterResult(
                    present=True,
                    valid=False,
                    error=err,
                    fields=fields,
                    body=body,
                    body_start_line=body_start_line,
                )
            fields[key] = ParsedField(
                key=key,
                value=folded,
                raw="\n".join(ln for _, ln in indented),
                quoted=False,
                quote_char=None,
                is_list=False,
                is_multiline=True,
                line_no=line_no,
            )
            continue

        # Inline flow list
        if rest.startswith("["):
            list_val, err = _parse_flow_list(rest, line_no)
            if err is not None:
                return FrontmatterResult(
                    present=True,
                    valid=False,
                    error=err,
                    fields=fields,
                    body=body,
                    body_start_line=body_start_line,
                )
            fields[key] = ParsedField(
                key=key,
                value=list_val,
                raw=rest,
                quoted=False,
                quote_char=None,
                is_list=True,
                is_multiline=False,
                line_no=line_no,
            )
            continue

        # Reject bare inline mapping
        if rest.startswith("{"):
            return FrontmatterResult(
                present=True,
                valid=False,
                error=f"Unsupported inline YAML mapping for key '{key}' on line {line_no}.",
                fields=fields,
                body=body,
                body_start_line=body_start_line,
            )

        # Double-quoted scalar
        if rest.startswith('"'):
            dq_val, err = _parse_double_quoted(rest, line_no)
            if err is not None:
                return FrontmatterResult(
                    present=True,
                    valid=False,
                    error=err,
                    fields=fields,
                    body=body,
                    body_start_line=body_start_line,
                )
            assert dq_val is not None
            fields[key] = ParsedField(
                key=key,
                value=dq_val,
                raw=rest,
                quoted=True,
                quote_char='"',
                is_list=False,
                is_multiline="\n" in dq_val,
                line_no=line_no,
            )
            continue

        # Single-quoted scalar
        if rest.startswith("'"):
            sq_val, err = _parse_single_quoted(rest, line_no)
            if err is not None:
                return FrontmatterResult(
                    present=True,
                    valid=False,
                    error=err,
                    fields=fields,
                    body=body,
                    body_start_line=body_start_line,
                )
            assert sq_val is not None
            fields[key] = ParsedField(
                key=key,
                value=sq_val,
                raw=rest,
                quoted=True,
                quote_char="'",
                is_list=False,
                is_multiline="\n" in sq_val,
                line_no=line_no,
            )
            continue

        # Unquoted scalar (with optional indented continuation lines)
        unquoted = INLINE_COMMENT_RE.sub("", rest).strip()
        cont_lines: list[str] = []
        while i < total and fm_lines[i] and fm_lines[i][0] in {" ", "\t"}:
            cont = INLINE_COMMENT_RE.sub("", fm_lines[i].strip()).strip()
            if cont and not cont.startswith("#"):
                cont_lines.append(cont)
            i += 1
        if cont_lines:
            combined = " ".join([unquoted, *cont_lines]) if unquoted else " ".join(cont_lines)
            scalar_err = _validate_unquoted_scalar(key, combined, line_no)
            if scalar_err is not None:
                return FrontmatterResult(
                    present=True,
                    valid=False,
                    error=scalar_err,
                    fields=fields,
                    body=body,
                    body_start_line=body_start_line,
                )
            fields[key] = ParsedField(
                key=key,
                value=combined,
                raw=rest,
                quoted=False,
                quote_char=None,
                is_list=False,
                is_multiline=True,
                line_no=line_no,
            )
        else:
            scalar_err = _validate_unquoted_scalar(key, unquoted, line_no)
            if scalar_err is not None:
                return FrontmatterResult(
                    present=True,
                    valid=False,
                    error=scalar_err,
                    fields=fields,
                    body=body,
                    body_start_line=body_start_line,
                )
            fields[key] = ParsedField(
                key=key,
                value=_coerce_unquoted_scalar(unquoted),
                raw=rest,
                quoted=False,
                quote_char=None,
                is_list=False,
                is_multiline=False,
                line_no=line_no,
            )

    return FrontmatterResult(
        present=True,
        valid=True,
        error=None,
        fields=fields,
        body=body,
        body_start_line=body_start_line,
    )


def _gitignore_glob_to_regex(pat: str) -> re.Pattern[str]:
    """Convert a gitignore glob segment/path pattern into a compiled regex."""
    out: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        if pat[i : i + 3] == "**/":
            out.append("(?:.*/)?")
            i += 3
            continue
        if pat[i : i + 2] == "**":
            out.append(".*")
            i += 2
            continue
        ch = pat[i]
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[":
            end = pat.find("]", i + 1)
            if end > i + 1:
                cls = pat[i + 1 : end]
                if cls.startswith("!"):
                    cls = "^" + cls[1:]
                if cls.startswith("^") and len(cls) > 1 and "/" not in cls[1:]:
                    cls = "^/" + cls[1:]
                try:
                    re.compile(f"[{cls}]")
                except re.error:
                    out.append(re.escape(ch))
                    i += 1
                    continue
                out.append(f"[{cls}]")
                i = end + 1
                continue
            out.append(re.escape(ch))
        else:
            out.append(re.escape(ch))
        i += 1
    out.append("$")
    pattern_str = "".join(out)
    try:
        return re.compile(pattern_str)
    except re.error:
        return re.compile(f"^{re.escape(pat)}$")


def _parse_gitignore_rules(text: str) -> list[tuple[bool, str]]:
    rules: list[tuple[bool, str]] = []
    for raw_line in text.removeprefix("\ufeff").splitlines():
        line = raw_line.rstrip("\r")
        if not line.strip() or line.startswith("#"):
            continue
        if not line.endswith("\\ "):
            line = line.rstrip(" ")
        if not line:
            continue
        is_neg = line.startswith("!")
        pat = line[1:] if is_neg else line
        if pat.startswith("\\#") or pat.startswith("\\!"):
            pat = pat[1:]
        if pat:
            rules.append((is_neg, pat))
    return rules


def _match_gitignore_rule(raw_pat: str, candidate: str, is_dir: bool) -> bool:
    dir_only = raw_pat.endswith("/")
    if dir_only and not is_dir:
        return False
    pat = raw_pat.rstrip("/")
    anchored = pat.startswith("/") or ("/" in pat)
    pat = pat.lstrip("/")
    if not pat:
        return False

    regex = _gitignore_glob_to_regex(pat)
    target = candidate if anchored else posixpath.basename(candidate)
    return regex.match(target) is not None


def _eval_gitignore_entry(rules: list[tuple[bool, str]], candidate: str, is_dir: bool) -> bool:
    ignored = False
    for is_neg, pat in rules:
        if _match_gitignore_rule(pat, candidate, is_dir):
            ignored = not is_neg
    return ignored


def is_gitignored(rules: list[tuple[bool, str]], rel_path: str) -> bool:
    """Evaluate .gitignore rules top-down for a repo-relative POSIX file path."""
    norm = rel_path.strip("/")
    parts = norm.split("/")
    for depth in range(1, len(parts)):
        ancestor = "/".join(parts[:depth])
        if _eval_gitignore_entry(rules, ancestor, is_dir=True):
            return True
    return _eval_gitignore_entry(rules, norm, is_dir=False)


def _strip_inline_code_paragraph(paragraph: str) -> str:
    """Strip CommonMark 6.1 inline code spans in O(N) time using maximal backtick runs."""
    if "`" not in paragraph:
        return paragraph

    runs: list[tuple[int, int, int]] = []
    n = len(paragraph)
    i = 0
    while i < n:
        bt = paragraph.find("`", i)
        if bt < 0:
            break
        end = bt + 1
        while end < n and paragraph[end] == "`":
            end += 1
        runs.append((bt, end, end - bt))
        i = end

    if len(runs) < 2:
        return paragraph

    by_len: dict[int, list[int]] = {}
    for idx, (_, _, rlen) in enumerate(runs):
        by_len.setdefault(rlen, []).append(idx)
    cursor: dict[int, int] = {rlen: 0 for rlen in by_len}

    out: list[str] = []
    pos = 0
    run_idx = 0
    num_runs = len(runs)
    while run_idx < num_runs:
        start, end, rlen = runs[run_idx]
        idx_list = by_len[rlen]
        cur = cursor[rlen]
        while cur < len(idx_list) and idx_list[cur] <= run_idx:
            cur += 1
        cursor[rlen] = cur
        if cur < len(idx_list):
            close_run_idx = idx_list[cur]
            close_end = runs[close_run_idx][1]
            out.append(paragraph[pos:start])
            pos = close_end
            run_idx = close_run_idx + 1
        else:
            out.append(paragraph[pos:end])
            pos = end
            run_idx += 1

    if pos < n:
        out.append(paragraph[pos:])
    return "".join(out)


def _strip_fenced_blocks(text: str) -> str:
    """Remove top-level and list-indented fenced code blocks while preserving inline backtick spans."""
    kept: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        if not in_fence:
            fence_match = FENCE_OPEN_RE.match(line)
            if fence_match is not None:
                marker = fence_match.group(1) or fence_match.group(2)
                assert marker is not None
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                continue
            kept.append(line)
        else:
            if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                in_fence = False
                fence_char = ""
                fence_len = 0

    return "\n".join(kept)


def _strip_markdown_code(text: str) -> str:
    """Remove CommonMark fenced code blocks and per-paragraph inline backtick spans."""
    joined = _strip_fenced_blocks(text)
    paragraphs = re.split(r"(\n[ \t]*\n)", joined)
    return "".join(_strip_inline_code_paragraph(part) for part in paragraphs)


def _split_md_table_row(line: str) -> list[str]:
    """Split a Markdown table row on unescaped pipe delimiters, preserving escaped pipes."""
    return [c.strip() for c in MD_UNESCAPED_PIPE_RE.split(line.strip().strip("|"))]


def _parse_md_tables(lines: list[str]) -> list[tuple[list[str], list[list[str]]]]:
    """Extract all (header_cells, data_rows) Markdown tables from lines."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip().startswith("|") and i + 1 < n and MD_TABLE_SEP_RE.match(lines[i + 1]):
            headers = _split_md_table_row(lines[i])
            rows: list[list[str]] = []
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                if not MD_TABLE_SEP_RE.match(lines[j]):
                    rows.append(_split_md_table_row(lines[j]))
                j += 1
            tables.append((headers, rows))
            i = j
            continue
        i += 1
    return tables


def _match_td_entry_heading(line: str) -> re.Match[str] | None:
    match = TD_ENTRY_HEADING_RE.match(line)
    if match is not None and TD_RANGE_HEADING_RE.search(line) is None:
        return match
    return None


def _match_inv_entry_heading(line: str) -> re.Match[str] | None:
    match = INV_ENTRY_HEADING_RE.match(line)
    if match is not None and INV_RANGE_HEADING_RE.search(line) is None:
        return match
    return None


def _match_td_field_keys(label: str) -> list[str]:
    cleaned = label.strip("*_` ")
    return [key for key, pat in TD_CANONICAL_FIELDS if re.search(pat, cleaned, re.IGNORECASE)]


def _clean_td_field_value(key: str, label: str, val: str) -> str:
    cleaned = val.strip()
    if key == "status" and re.search(r"\bid\b", label, re.IGNORECASE):
        cleaned = TD_ID_RE.sub("", cleaned).strip(" \t-\u2014\u2013:|/(),`*")
    else:
        cleaned = cleaned.strip(" \t-\u2014\u2013")
    return cleaned


def _assign_td_field(entry: dict[str, str], label: str, val: str) -> None:
    for key in _match_td_field_keys(label):
        effective = _clean_td_field_value(key, label, val)
        if effective:
            if entry.get(key):
                entry[key] = f"{entry[key]}; {effective}"
            else:
                entry[key] = effective


def _validate_hypotheses_doc(text: str) -> list[str]:
    """Validate HYPOTHESES_AND_DISCOVERIES.md for HYP-NNN IDs, Negative Results, and falsifiability."""
    no_fences = _strip_fenced_blocks(text)
    no_code = _strip_markdown_code(text)
    errors: list[str] = []
    if HYP_ID_RE.search(no_fences) is None:
        errors.append("Expected at least one 'HYP-NNN' identifier")
    if HYP_NEGATIVE_RESULTS_RE.search(no_code) is None:
        errors.append("missing Negative Results section or explicit Negative Results mention")
    if HYP_FALSIFIABLE_RE.search(no_code) is None:
        errors.append(
            "missing falsification criteria "
            "(expected 'We believe ... will result in ... know true when ...', falsifiability, or success criteria)"
        )
    return errors


def _has_concrete_inv_locus(text: str) -> bool:
    """Return True if text contains concrete non-placeholder file, symbol, command, or waiver locus evidence."""
    if INV_CONCRETE_LOCUS_RE.search(text) is not None:
        return True
    for match in INV_BACKTICK_SPAN_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        if INV_PLACEHOLDER_RE.match(inner) is not None:
            continue
        if INV_PUNCT_ONLY_RE.match(inner) is not None:
            continue
        return True
    return False


def _validate_invariants_doc(text: str) -> list[str]:
    """Format-adaptively validate INVARIANTS.md for INV-NNN IDs and per-entry Enforcement Tier & Locus."""
    stripped = _strip_fenced_blocks(text)
    if INV_ID_RE.search(stripped) is None:
        return ["Expected at least one 'INV-NNN' identifier"]

    lines = stripped.splitlines()
    inv_tables: list[dict[str, Any]] = []
    for headers, rows in _parse_md_tables(lines):
        inv_rows: list[tuple[str, list[str]]] = []
        for cells in rows:
            if cells:
                m_id = INV_ID_RE.search(cells[0])
                if m_id is not None:
                    inv_rows.append((m_id.group(0), cells))
        if not inv_rows:
            continue
        has_statement = any(re.search(r"\bstatement\b", h, re.IGNORECASE) for h in headers)
        enf_indices = [
            idx for idx, h in enumerate(headers) if re.search(r"enforcement|locus|verification", h, re.IGNORECASE)
        ]
        locus_indices = [
            idx
            for idx, h in enumerate(headers)
            if re.search(r"\b(?:locus|files?|commands?|symbols?|verification|paths?|tests?)\b", h, re.IGNORECASE)
        ]
        target_indices = [
            idx
            for idx, h in enumerate(headers)
            if re.search(r"enforcement|locus|verification|file|command|\btier\b", h, re.IGNORECASE)
        ]
        tier_only_indices = [
            idx
            for idx, h in enumerate(headers)
            if re.search(r"\btier\b", h, re.IGNORECASE) and idx not in locus_indices
        ]
        inv_tables.append(
            {
                "headers": headers,
                "col_count": len(headers),
                "has_statement": has_statement,
                "enf_indices": enf_indices,
                "locus_indices": locus_indices,
                "target_indices": target_indices,
                "tier_only_indices": tier_only_indices,
                "rows": inv_rows,
            }
        )

    heading_starts: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        m_head = _match_inv_entry_heading(line)
        if m_head is not None:
            heading_starts.append((idx, len(m_head.group(1)), m_head.group(2)))

    heading_blocks: list[tuple[str, str]] = []
    for start_idx, level, inv_id in heading_starts:
        end_idx = len(lines)
        for j in range(start_idx + 1, len(lines)):
            if re.match(rf"^#{{1,{level}}}\s+", lines[j]) or _match_inv_entry_heading(lines[j]) is not None:
                end_idx = j
                break
        heading_blocks.append((inv_id, "\n".join(lines[start_idx + 1 : end_idx])))

    full_tables = [
        t
        for t in inv_tables
        if (t["col_count"] >= 5 and t["enf_indices"])
        or (not heading_blocks and (t["col_count"] >= 5 or t["has_statement"]))
    ]

    errors: list[str] = []
    table_inv_ids: set[str] = set()
    dup_inv_ids: list[str] = []
    if full_tables:
        for tbl in full_tables:
            if tbl["col_count"] < 5:
                errors.append(
                    f"invariant table has only {tbl['col_count']} columns "
                    f"(expected >=5 including Enforcement Tier & Locus): {tbl['headers']}"
                )
            if not tbl["enf_indices"]:
                errors.append(f"invariant table missing Enforcement/Locus header column: {tbl['headers']}")
            target_cols = sorted(set(tbl["enf_indices"] + tbl["target_indices"]))
            locus_cols: list[int] = tbl["locus_indices"]
            tier_only_cols: list[int] = tbl["tier_only_indices"]
            for inv_id, cells in tbl["rows"]:
                if inv_id in table_inv_ids:
                    dup_inv_ids.append(inv_id)
                table_inv_ids.add(inv_id)
                if tbl["col_count"] >= 5 and tbl["enf_indices"]:
                    enf_text = " ".join(cells[c] for c in target_cols if c < len(cells)).strip()
                    if not enf_text or not _has_concrete_inv_locus(enf_text):
                        errors.append(f"{inv_id} row missing concrete Enforcement Tier & Locus: {enf_text!r}")
                    elif locus_cols:
                        locus_text = " ".join(cells[c] for c in locus_cols if c < len(cells)).strip()
                        if not locus_text or not _has_concrete_inv_locus(locus_text):
                            errors.append(f"{inv_id} row Locus column missing concrete locus: {locus_text!r}")
                    if tier_only_cols:
                        tier_text = " ".join(cells[c] for c in tier_only_cols if c < len(cells)).strip()
                        tier_cleaned = tier_text.strip("`*_ ")
                        if (
                            not tier_cleaned
                            or INV_PUNCT_ONLY_RE.match(tier_cleaned) is not None
                            or INV_TIER_PLACEHOLDER_RE.match(tier_cleaned) is not None
                        ):
                            errors.append(
                                f"{inv_id} row Enforcement Tier column is empty or placeholder: {tier_text!r}"
                            )

    heading_seen_ids: set[str] = set()
    for inv_id, _ in heading_blocks:
        if inv_id in heading_seen_ids:
            dup_inv_ids.append(inv_id)
        heading_seen_ids.add(inv_id)

    uncovered_headings = [(inv_id, block_text) for inv_id, block_text in heading_blocks if inv_id not in table_inv_ids]
    if uncovered_headings:
        for inv_id, block_text in uncovered_headings:
            enf_vals: list[str] = []
            for bline in block_text.splitlines():
                m_field = TD_BULLET_FIELD_RE.match(bline) or TD_BOLD_FIELD_RE.match(bline)
                if m_field is not None and re.search(r"enforcement|locus|tier|verification", m_field.group(1), re.I):
                    enf_vals.append(m_field.group(2).strip())
            enf_text = " ".join(v for v in enf_vals if v).strip()
            if enf_vals:
                if not enf_text or not _has_concrete_inv_locus(enf_text):
                    errors.append(f"{inv_id} subsection Enforcement/Locus lacks concrete locus: {enf_text!r}")
            else:
                if INV_TIER_OR_ENFORCEMENT_RE.search(block_text) is None or not _has_concrete_inv_locus(block_text):
                    errors.append(f"{inv_id} subsection missing explicit Enforcement Tier & concrete Locus")

    if full_tables or heading_blocks:
        if dup_inv_ids:
            errors.append(f"duplicate INV-NNN definition(s): {', '.join(sorted(set(dup_inv_ids)))}")
        return errors

    if inv_tables:
        for tbl in inv_tables:
            errors.append(
                f"invariant table has only {tbl['col_count']} columns without Enforcement/Locus: {tbl['headers']}"
            )
        return errors

    # Fallback: bullet/prose INV-NNN entries must each carry explicit enforcement tier & concrete locus
    found_bullets = 0
    bullet_seen_ids: set[str] = set()
    i = 0
    while i < len(lines):
        m_b = re.match(r"^\s*[-*]\s+.*\b(INV-\d{3})\b", lines[i])
        if m_b is not None:
            found_bullets += 1
            inv_id = m_b.group(1)
            if inv_id in bullet_seen_ids:
                dup_inv_ids.append(inv_id)
            bullet_seen_ids.add(inv_id)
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
            if INV_TIER_OR_ENFORCEMENT_RE.search(block_text) is None or not _has_concrete_inv_locus(block_text):
                errors.append(f"{inv_id} entry missing explicit Enforcement Tier & concrete Locus")
            i = j
            continue
        i += 1

    if found_bullets == 0:
        errors.append("no structured INV-NNN entries with Enforcement Tier & Locus found")
    if dup_inv_ids:
        errors.append(f"duplicate INV-NNN definition(s): {', '.join(sorted(set(dup_inv_ids)))}")
    return errors


def _validate_tech_debt_doc(text: str) -> list[str]:
    """Format-adaptively validate TECH_DEBT.md for unique TD-NNN records with all 8 mandatory fields."""
    stripped = _strip_fenced_blocks(text)
    if TD_ID_RE.search(stripped) is None:
        return ["Expected at least one 'TD-NNN' identifier"]

    lines = stripped.splitlines()

    # 1. Heading-delimited TD-NNN entries (single TD-NNN on heading line)
    heading_starts: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        m_head = _match_td_entry_heading(line)
        if m_head is not None:
            heading_starts.append((idx, len(m_head.group(1)), m_head.group(2)))

    heading_entries: list[dict[str, str]] = []
    for start_idx, level, td_id in heading_starts:
        end_idx = len(lines)
        for j in range(start_idx + 1, len(lines)):
            if re.match(rf"^#{{1,{level}}}\s+", lines[j]) or _match_td_entry_heading(lines[j]) is not None:
                end_idx = j
                break
        block = lines[start_idx + 1 : end_idx]
        entry: dict[str, str] = {"id": td_id}
        b_idx = 0
        while b_idx < len(block):
            bline = block[b_idx]
            m_field = TD_BULLET_FIELD_RE.match(bline) or TD_BOLD_FIELD_RE.match(bline)
            if m_field is not None:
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
            if bline.strip().startswith("|") and MD_TABLE_SEP_RE.match(bline) is None:
                cells = _split_md_table_row(bline)
                if len(cells) == 2:
                    _assign_td_field(entry, cells[0], cells[1])
            b_idx += 1
        heading_entries.append(entry)

    # 2. Markdown table TD-NNN rows (len(headers) >= 3)
    table_entries: list[dict[str, str]] = []
    table_dup_ids: list[str] = []
    for headers, rows in _parse_md_tables(lines):
        if len(headers) < 3:
            continue
        if not any(cells and TD_ID_RE.search(cells[0]) is not None for cells in rows):
            continue
        tbl_seen_ids: set[str] = set()
        for cells in rows:
            if not cells:
                continue
            m_id = TD_ID_RE.search(cells[0])
            if m_id is None:
                continue
            td_id = m_id.group(0)
            if td_id in tbl_seen_ids:
                table_dup_ids.append(td_id)
            tbl_seen_ids.add(td_id)
            row_entry: dict[str, str] = {"id": td_id}
            for col_idx, hdr in enumerate(headers):
                if col_idx < len(cells):
                    _assign_td_field(row_entry, hdr, cells[col_idx])
            table_entries.append(row_entry)

    entries: list[dict[str, str]]
    if heading_entries:
        entries = heading_entries
    elif table_entries:
        entries = table_entries
    else:
        bullet_entries: list[dict[str, str]] = []
        for line in lines:
            m_b = re.match(r"^\s*[-*]\s+.*\b(TD-\d{3})\b", line)
            if m_b is not None:
                bullet_entries.append({"id": m_b.group(1)})
        entries = bullet_entries

    if not entries:
        return ["missing structured TD-NNN entries"]

    errors: list[str] = []
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for entry in entries:
        td_id = entry["id"]
        if td_id in seen_ids:
            dup_ids.append(td_id)
        seen_ids.add(td_id)
        missing_fields = [key for key, _ in TD_CANONICAL_FIELDS if not entry.get(key)]
        if missing_fields:
            errors.append(f"{td_id} missing mandatory field(s): {', '.join(missing_fields)}")
        else:
            fq = entry["fowler_quadrant"]
            if not (
                re.search(r"\b(?:Deliberate|Inadvertent)\b", fq, re.I)
                and re.search(r"\b(?:Prudent|Reckless)\b", fq, re.I)
            ):
                errors.append(f"{td_id} Fowler Quadrant lacks valid axis classification: {fq!r}")
    if dup_ids:
        errors.append(f"duplicate TD-NNN definition(s): {', '.join(dup_ids)}")
    if heading_entries and table_dup_ids:
        errors.append(f"duplicate TD-NNN row(s) in summary table: {', '.join(table_dup_ids)}")
    if heading_entries and table_entries:
        heading_ids = {entry["id"] for entry in heading_entries}
        ghost_table_ids = sorted({entry["id"] for entry in table_entries if entry["id"] not in heading_ids})
        if ghost_table_ids:
            errors.append(f"summary table TD-NNN row(s) missing detailed heading entry: {', '.join(ghost_table_ids)}")
    return errors


def _extract_relative_links(markdown_text: str) -> list[str]:
    """Return normalized relative link paths from Markdown, ignoring code blocks & URLs."""
    cleaned = _strip_markdown_code(markdown_text)
    targets: list[str] = []
    for match in MD_LINK_RE.finditer(cleaned):
        raw = match.group(1).strip()
        if not raw:
            continue
        if raw.startswith("<") and ">" in raw:
            raw = raw[1 : raw.index(">")].strip()
        else:
            raw = re.split(r"""\s+(?=["'])""", raw, maxsplit=1)[0].strip()
        if not raw or raw.startswith("#") or EXTERNAL_SCHEME_RE.match(raw):
            continue
        path_only = raw.split("#", 1)[0].split("?", 1)[0].strip()
        if path_only:
            targets.append(path_only)
    return targets


class CustomizationsValidator:
    """Runs all 12 Antigravity & JCube governance validation domains."""

    def __init__(self, root: Path, strict: bool = False) -> None:
        self.root = root.resolve()
        self.strict = strict
        self.checks: list[CheckResult] = []
        self.metrics: dict[str, int] = {
            "agentsMdBytes": 0,
            "alwaysOnTotalBytes": 0,
            "ruleCount": 0,
            "skillCount": 0,
            "agentCount": 0,
            "adrCount": 0,
        }

    def _rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()

    def _pass(self, category: str, check: str, path: str, message: str) -> None:
        self.checks.append(CheckResult(category, check, "pass", path, message))

    def _fail(self, category: str, check: str, path: str, message: str) -> None:
        self.checks.append(CheckResult(category, check, "fail", path, message))

    def _pending(self, category: str, check: str, path: str, message: str) -> None:
        if self.strict:
            self.checks.append(CheckResult(category, check, "fail", path, f"[strict] {message}"))
        else:
            self.checks.append(CheckResult(category, check, "pending", path, message))

    def run_all(self) -> dict[str, Any]:
        self.validate_gitignore()
        self.validate_teamwork_hygiene()
        self.validate_agents_md()
        self.validate_rules()
        self.validate_workflows()
        self.validate_skills()
        self.validate_agents()
        self.validate_hooks()
        self.validate_hooks_dry_run()
        self.validate_governance_docs()
        self.validate_changelog()
        self.validate_version_sync()
        self.validate_rust_stable_invariant()

        passed = sum(1 for c in self.checks if c.status == "pass")
        failed = sum(1 for c in self.checks if c.status == "fail")
        pending = sum(1 for c in self.checks if c.status == "pending")
        ok = failed == 0 and (not self.strict or pending == 0)

        return {
            "schemaVersion": SCHEMA_VERSION,
            "root": str(self.root),
            "strict": self.strict,
            "ok": ok,
            "summary": {
                "total": len(self.checks),
                "passed": passed,
                "failed": failed,
                "pending": pending,
            },
            "metrics": dict(self.metrics),
            "failures": [c.to_dict() for c in self.checks if c.status == "fail"],
            "pending": [c.to_dict() for c in self.checks if c.status == "pending"],
            "checks": [c.to_dict() for c in self.checks],
        }

    def validate_gitignore(self) -> None:
        gi_path = self.root / ".gitignore"
        if not gi_path.is_file():
            self._pending("gitignore", "exists", ".gitignore", ".gitignore not found.")
            return

        try:
            text = gi_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self._fail("gitignore", "readable", ".gitignore", f"Failed to read .gitignore: {exc}")
            return

        rules = _parse_gitignore_rules(text)
        unignored_teamwork = [probe for probe in GITIGNORE_TEAMWORK_PROBES if not is_gitignored(rules, probe)]
        if not unignored_teamwork:
            self._pass("gitignore", "teamwork_ignored", ".gitignore", ".agents/teamwork/ is properly ignored.")
        else:
            self._fail(
                "gitignore",
                "teamwork_ignored",
                ".gitignore",
                ".gitignore does not ignore all '.agents/teamwork/' paths "
                f"(unignored probe(s): {', '.join(unignored_teamwork)}).",
            )

        wrongly_ignored = [probe for probe in GITIGNORE_MUST_TRACK_PROBES if is_gitignored(rules, probe)]
        if wrongly_ignored:
            self._fail(
                "gitignore",
                "customizations_tracked",
                ".gitignore",
                f".gitignore accidentally ignores tracked customization path(s): {', '.join(wrongly_ignored)}.",
            )
        else:
            self._pass(
                "gitignore",
                "customizations_tracked",
                ".gitignore",
                "Tracked .agents/ customization paths are not ignored.",
            )

    def validate_teamwork_hygiene(self) -> None:
        tw_dir = self.root / ".agents" / "teamwork"
        if not tw_dir.exists():
            self._pass(
                "teamwork_hygiene",
                "no_rule_files",
                ".agents/teamwork",
                ".agents/teamwork/ does not exist (clean).",
            )
            return

        forbidden = sorted(
            self._rel(p) for p in tw_dir.rglob("*") if p.is_file() and p.name in {"AGENTS.md", "GEMINI.md"}
        )
        if forbidden:
            self._fail(
                "teamwork_hygiene",
                "no_rule_files",
                ".agents/teamwork",
                f"Forbidden rule file(s) inside .agents/teamwork/: {', '.join(forbidden)}.",
            )
        else:
            self._pass(
                "teamwork_hygiene",
                "no_rule_files",
                ".agents/teamwork",
                "Zero AGENTS.md/GEMINI.md files inside .agents/teamwork/.",
            )

    def validate_agents_md(self) -> None:
        agents_md = self.root / "AGENTS.md"
        if not agents_md.is_file():
            self._pending("agents_md", "exists", "AGENTS.md", "Root AGENTS.md not found yet.")
            return

        try:
            raw_bytes = agents_md.read_bytes()
            text = raw_bytes.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self._fail("agents_md", "readable", "AGENTS.md", f"Failed to read UTF-8 AGENTS.md: {exc}")
            return

        size = len(raw_bytes)
        self.metrics["agentsMdBytes"] = size
        self.metrics["alwaysOnTotalBytes"] += size

        if not text.strip():
            self._fail("agents_md", "non_empty", "AGENTS.md", "Root AGENTS.md is empty.")
            return

        if size > AGENTS_MD_MAX_BYTES:
            self._fail(
                "agents_md",
                "size_budget",
                "AGENTS.md",
                f"AGENTS.md is {size} bytes (exceeds {AGENTS_MD_MAX_BYTES}-byte target; "
                f"Antigravity hard cap is {AGENTS_MD_HARD_CAP} bytes).",
            )
        else:
            self._pass(
                "agents_md",
                "size_budget",
                "AGENTS.md",
                f"AGENTS.md is {size} bytes (<= {AGENTS_MD_MAX_BYTES} bytes).",
            )

        fm = parse_frontmatter(text)
        if fm.present and not fm.valid:
            self._fail("agents_md", "frontmatter", "AGENTS.md", f"Malformed leading frontmatter: {fm.error}")

    def validate_rules(self) -> None:
        rules_dir = self.root / ".agents" / "rules"
        if not rules_dir.is_dir():
            self._pending("rules", "exists", ".agents/rules", ".agents/rules/ directory not found yet.")
            return

        nested_dirs = sorted(self._rel(p) for p in rules_dir.iterdir() if p.is_dir())
        if nested_dirs:
            self._fail(
                "rules",
                "flat_structure",
                ".agents/rules",
                f".agents/rules/ must be flat 1-level (no subdirectories); found: {', '.join(nested_dirs)}.",
            )
        else:
            self._pass("rules", "flat_structure", ".agents/rules", ".agents/rules/ is flat 1-level.")

        rule_files = sorted(p for p in rules_dir.glob("*.md") if p.is_file())
        if not rule_files:
            self._pending("rules", "non_empty", ".agents/rules", "No .md files found in .agents/rules/ yet.")
            return

        self.metrics["ruleCount"] = len(rule_files)
        for rule_path in rule_files:
            rel = self._rel(rule_path)
            try:
                raw_bytes = rule_path.read_bytes()
                text = raw_bytes.decode("utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                self._fail("rules", "readable", rel, f"Failed to read UTF-8 rule file: {exc}")
                continue

            size = len(raw_bytes)
            rule_errors: list[str] = []
            if size >= RULE_MAX_BYTES:
                rule_errors.append(f"size is {size} bytes (must be < {RULE_MAX_BYTES} bytes)")

            fm = parse_frontmatter(text)
            if not fm.present:
                rule_errors.append("missing YAML frontmatter delimited by '---'")
            elif not fm.valid:
                rule_errors.append(f"invalid YAML frontmatter: {fm.error}")
            else:
                if not fm.body.strip():
                    rule_errors.append("rule body after frontmatter is empty")

                trig_field = fm.fields.get("trigger")
                trigger_val = trig_field.value if trig_field is not None else None
                if trig_field is None or not isinstance(trigger_val, str):
                    rule_errors.append("missing string 'trigger' key")
                elif trigger_val == "manual":
                    rule_errors.append("trigger 'manual' is disallowed (not supported in Antigravity CLI)")
                elif trigger_val not in VALID_RULE_TRIGGERS:
                    rule_errors.append(
                        f"invalid trigger {trigger_val!r}; must be strict snake_case in "
                        f"{sorted(VALID_RULE_TRIGGERS)} (no camelCase)"
                    )
                elif trigger_val == "always_on":
                    self.metrics["alwaysOnTotalBytes"] += size

                desc_field = fm.fields.get("description")
                if desc_field is None or not isinstance(desc_field.value, str):
                    rule_errors.append("missing required string 'description' key")
                else:
                    desc_str = desc_field.value
                    if desc_field.is_multiline or "\n" in desc_str:
                        rule_errors.append("'description' must be a single-line string")
                    elif not desc_str.strip():
                        rule_errors.append("'description' must not be empty")
                    elif len(desc_str) > RULE_DESC_MAX_CHARS:
                        rule_errors.append(f"'description' is {len(desc_str)} chars (max {RULE_DESC_MAX_CHARS})")

                if trigger_val == "glob":
                    globs_field = fm.fields.get("globs")
                    if globs_field is None:
                        hint = " (found misspelled 'glob')" if "glob" in fm.fields else ""
                        rule_errors.append(f"trigger 'glob' requires 'globs' key{hint}")
                    elif globs_field.is_list:
                        rule_errors.append("'globs' must be a quoted comma-separated string, not a YAML list")
                    elif not globs_field.quoted or not isinstance(globs_field.value, str):
                        rule_errors.append(
                            f"'globs' must be a quoted comma-separated string (unquoted {globs_field.raw!r} "
                            "breaks YAML parsing on leading '*')"
                        )
                    else:
                        segments = [seg.strip() for seg in globs_field.value.split(",")]
                        if not segments or any(not seg for seg in segments):
                            rule_errors.append(
                                "'globs' must be a non-empty comma-separated list with no empty segments"
                            )

            if rule_errors:
                self._fail("rules", "rule_contract", rel, "; ".join(rule_errors))
            else:
                self._pass("rules", "rule_contract", rel, f"Valid rule ({size} bytes).")

        total_always_on = self.metrics["alwaysOnTotalBytes"]
        if total_always_on >= ALWAYS_ON_MAX_BYTES:
            self._fail(
                "rules",
                "always_on_budget",
                ".agents/rules",
                f"Aggregate always-on footprint is {total_always_on} bytes (must be < {ALWAYS_ON_MAX_BYTES} bytes).",
            )
        else:
            self._pass(
                "rules",
                "always_on_budget",
                ".agents/rules",
                f"Aggregate always-on footprint is {total_always_on} bytes (< {ALWAYS_ON_MAX_BYTES} bytes).",
            )

    def validate_workflows(self) -> None:
        workflows_path = self.root / ".agents" / "workflows"
        if workflows_path.exists():
            self._fail(
                "workflows",
                "no_deprecated_workflows",
                ".agents/workflows",
                "Deprecated .agents/workflows/ path exists; migrate to .agents/skills/ and remove it.",
            )
        else:
            self._pass(
                "workflows",
                "no_deprecated_workflows",
                ".agents/workflows",
                "Zero deprecated .agents/workflows/ directory.",
            )

    def validate_skills(self) -> None:
        skills_dir = self.root / ".agents" / "skills"
        if not skills_dir.is_dir():
            self._pending("skills", "exists", ".agents/skills", ".agents/skills/ directory not found yet.")
            return

        child_dirs = sorted(p for p in skills_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        if not child_dirs:
            self._pending("skills", "non_empty", ".agents/skills", "No skill directories found in .agents/skills/ yet.")
            return

        self.metrics["skillCount"] = len(child_dirs)
        for skill_dir in child_dirs:
            folder_name = skill_dir.name
            skill_md = skill_dir / "SKILL.md"
            rel_dir = self._rel(skill_dir)

            if not skill_md.is_file():
                self._fail(
                    "skills",
                    "skill_contract",
                    rel_dir,
                    f"Skill directory '{folder_name}' is missing SKILL.md (nested category dirs are not allowed).",
                )
                continue

            rel_md = self._rel(skill_md)
            try:
                raw_bytes = skill_md.read_bytes()
                text = raw_bytes.decode("utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                self._fail("skills", "readable", rel_md, f"Failed to read UTF-8 SKILL.md: {exc}")
                continue

            errors: list[str] = []
            if not (1 <= len(folder_name) <= 64 and KEBAB_CASE_RE.match(folder_name)):
                errors.append(f"folder name {folder_name!r} must be lowercase kebab-case (1-64 chars)")

            line_count = len(text.splitlines())
            byte_count = len(raw_bytes)
            if line_count >= SKILL_MAX_LINES:
                errors.append(f"SKILL.md has {line_count} lines (must be < {SKILL_MAX_LINES})")
            if byte_count >= SKILL_MAX_BYTES:
                errors.append(f"SKILL.md is {byte_count} bytes (must be < {SKILL_MAX_BYTES})")

            fm = parse_frontmatter(text)
            if not fm.present:
                errors.append("missing YAML frontmatter")
            elif not fm.valid:
                errors.append(f"invalid YAML frontmatter: {fm.error}")
            else:
                if not fm.body.strip():
                    errors.append("skill body after frontmatter is empty")

                name_field = fm.fields.get("name")
                if name_field is None or not isinstance(name_field.value, str):
                    errors.append("missing string 'name' key")
                else:
                    if not (1 <= len(name_field.value) <= 64 and KEBAB_CASE_RE.match(name_field.value)):
                        errors.append(f"'name' {name_field.value!r} must be lowercase kebab-case (1-64 chars)")
                    if name_field.value != folder_name:
                        errors.append(f"'name' {name_field.value!r} does not match folder name {folder_name!r}")

                desc_field = fm.fields.get("description")
                if desc_field is None or not isinstance(desc_field.value, str):
                    errors.append("missing string 'description' key")
                else:
                    desc_str = desc_field.value.strip()
                    if not (1 <= len(desc_str) <= SKILL_DESC_MAX_CHARS):
                        errors.append(f"'description' length {len(desc_str)} must be in 1..{SKILL_DESC_MAX_CHARS}")
                    if NEG_TRIGGER_RE.search(desc_str) is None:
                        errors.append(
                            "'description' must include an explicit negative trigger cue "
                            "(e.g. 'Do not use...' or 'Not for...')"
                        )

                for rel_link in _extract_relative_links(fm.body):
                    if rel_link.startswith("/"):
                        errors.append(f"absolute link '{rel_link}' is not allowed (use a relative path)")
                        continue
                    target = skill_dir / rel_link
                    if not target.exists():
                        errors.append(f"broken relative link '{rel_link}'")
                    elif not target.resolve().is_relative_to(self.root.resolve()):
                        errors.append(f"relative link '{rel_link}' escapes repository root")

            if errors:
                self._fail("skills", "skill_contract", rel_md, "; ".join(errors))
            else:
                self._pass(
                    "skills",
                    "skill_contract",
                    rel_md,
                    f"Valid skill ({line_count} lines, {byte_count} bytes).",
                )

    def validate_agents(self) -> None:
        agents_dir = self.root / ".agents" / "agents"
        if not agents_dir.is_dir():
            self._pending("agents", "exists", ".agents/agents", ".agents/agents/ directory not found yet.")
            return

        agent_files = sorted(p for p in agents_dir.glob("*.md") if p.is_file())
        if not agent_files:
            self._pending("agents", "non_empty", ".agents/agents", "No agent .md files found in .agents/agents/ yet.")
            return

        self.metrics["agentCount"] = len(agent_files)
        for agent_path in agent_files:
            rel = self._rel(agent_path)
            stem = agent_path.stem
            try:
                text = agent_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                self._fail("agents", "readable", rel, f"Failed to read UTF-8 agent file: {exc}")
                continue

            errors: list[str] = []
            fm = parse_frontmatter(text)
            if not fm.present:
                errors.append("missing YAML frontmatter")
            elif not fm.valid:
                errors.append(f"invalid YAML frontmatter: {fm.error}")
            else:
                if not fm.body.strip():
                    errors.append("agent body after frontmatter is empty")

                name_field = fm.fields.get("name")
                if name_field is None or not isinstance(name_field.value, str):
                    errors.append("missing string 'name' key")
                else:
                    if not KEBAB_CASE_RE.match(name_field.value):
                        errors.append(f"'name' {name_field.value!r} must be lowercase kebab-case")
                    if name_field.value != stem:
                        errors.append(f"'name' {name_field.value!r} does not match filename stem {stem!r}")

                desc_field = fm.fields.get("description")
                if desc_field is None or not isinstance(desc_field.value, str) or not desc_field.value.strip():
                    errors.append("missing non-empty string 'description' key")

                sub_field = fm.fields.get("subagent")
                if sub_field is None or sub_field.value is not True:
                    errors.append("'subagent' must be present and boolean true")

                policy_field = fm.fields.get("commandExecutionPolicy")
                if (
                    policy_field is None
                    or not isinstance(policy_field.value, str)
                    or policy_field.value not in VALID_EXEC_POLICIES
                ):
                    errors.append(f"'commandExecutionPolicy' must be one of {sorted(VALID_EXEC_POLICIES)}")
                elif policy_field.value != "off":
                    errors.append(
                        "'commandExecutionPolicy' must be 'off' for read-only specialist subagents, "
                        f"got {policy_field.value!r}"
                    )

                if "mainAgent" in fm.fields and not isinstance(fm.fields["mainAgent"].value, bool):
                    errors.append("'mainAgent' must be a boolean if specified")

                if "model" in fm.fields:
                    model_val = fm.fields["model"].value
                    if not isinstance(model_val, str) or model_val not in VALID_AGENT_MODELS:
                        errors.append(f"'model' must be one of {sorted(VALID_AGENT_MODELS)}")

                if "tools" in fm.fields:
                    errors.append(
                        "'tools' key MUST be omitted to avoid Antigravity cross-surface tool-name hangs (Edge Case #14)"
                    )

            if errors:
                self._fail("agents", "agent_contract", rel, "; ".join(errors))
            else:
                self._pass("agents", "agent_contract", rel, "Valid custom subagent definition.")

    @staticmethod
    def _is_abs_or_home_path(val: str) -> bool:
        return val.startswith("/") or val.startswith("~/") or val == "~" or WINDOWS_ABS_PATH_RE.match(val) is not None

    @staticmethod
    def _looks_like_rel_path(val: str) -> bool:
        return (
            val.startswith(("./", "../"))
            or val in {".", ".."}
            or "/" in val
            or "\\" in val
            or val.endswith((".py", ".sh"))
        )

    def _check_relative_hook_path(self, raw_path: str, label: str, agents_dir: Path, errors: list[str]) -> bool:
        resolved = agents_dir / raw_path
        if not resolved.resolve().is_relative_to(self.root):
            errors.append(f"{label}: relative command path '{raw_path}' escapes repository root")
            return False
        if not resolved.exists():
            errors.append(f"{label}: relative command path '{raw_path}' does not exist under .agents/")
            return False
        if not resolved.is_file():
            errors.append(f"{label}: relative command path '{raw_path}' must point to a file, not a directory")
            return False
        return True

    def _validate_hook_handler(self, handler: Any, label: str, agents_dir: Path, errors: list[str]) -> None:
        if not isinstance(handler, dict):
            errors.append(f"{label}: handler must be a JSON object")
            return
        unknown = set(handler.keys()) - HOOK_HANDLER_KEYS
        if unknown:
            errors.append(f"{label}: unknown handler key(s) {sorted(unknown)}")
        cmd = handler.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            errors.append(f"{label}: missing non-empty string 'command'")
        else:
            try:
                cmd_tokens = shlex.split(cmd)
            except ValueError as exc:
                errors.append(f"{label}: invalid command quoting ({exc})")
                cmd_tokens = []
            has_valid_rel_file = False
            abs_tok0_flagged = False
            for tok_idx, tok in enumerate(cmd_tokens):
                prev_tok = cmd_tokens[tok_idx - 1] if tok_idx > 0 else ""
                if tok_idx > 0 and prev_tok in {"-c", "-e"}:
                    continue
                if tok_idx == 0:
                    if tok.startswith("~/") or tok == "~" or WINDOWS_ABS_PATH_RE.match(tok) is not None:
                        errors.append(
                            f"{label}: hook command must use a relative path from .agents/ "
                            f"(e.g. './scripts/...'), not absolute path {tok!r}"
                        )
                        abs_tok0_flagged = True
                    elif tok.startswith("/"):
                        if len(cmd_tokens) == 1 or ".agents" in tok or tok.endswith((".py", ".sh")):
                            errors.append(
                                f"{label}: hook command must use a relative path from .agents/ "
                                f"(e.g. './scripts/...'), not absolute path {tok!r}"
                            )
                            abs_tok0_flagged = True
                    elif "=" in tok and not tok.startswith(("./", "../")):
                        _, rhs = tok.split("=", 1)
                        if self._is_abs_or_home_path(rhs):
                            errors.append(
                                f"{label}: hook command must use a relative path from .agents/ "
                                f"(e.g. './scripts/...'), not absolute path {tok!r}"
                            )
                        elif self._looks_like_rel_path(rhs):
                            self._check_relative_hook_path(rhs, label, agents_dir, errors)
                    elif self._looks_like_rel_path(tok):
                        self._check_relative_hook_path(tok, label, agents_dir, errors)
                else:
                    if "=" in tok and not self._is_abs_or_home_path(tok) and not tok.startswith(("./", "../")):
                        _, rhs = tok.split("=", 1)
                        if self._is_abs_or_home_path(rhs):
                            errors.append(
                                f"{label}: hook command must use a relative path from .agents/ "
                                f"(e.g. './scripts/...'), not absolute path {tok!r}"
                            )
                        elif self._looks_like_rel_path(rhs):
                            self._check_relative_hook_path(rhs, label, agents_dir, errors)
                    elif self._is_abs_or_home_path(tok):
                        errors.append(
                            f"{label}: hook command must use a relative path from .agents/ "
                            f"(e.g. './scripts/...'), not absolute path {tok!r}"
                        )
                    elif not tok.startswith("-") and self._looks_like_rel_path(tok):
                        if self._check_relative_hook_path(tok, label, agents_dir, errors):
                            has_valid_rel_file = True
            if cmd_tokens and cmd_tokens[0].startswith("/") and not abs_tok0_flagged and not has_valid_rel_file:
                errors.append(
                    f"{label}: absolute interpreter {cmd_tokens[0]!r} must invoke an existing relative script file "
                    "under .agents/ (e.g. './scripts/...')"
                )
        if "type" in handler and handler["type"] != "command":
            errors.append(f"{label}: 'type' must be 'command', got {handler['type']!r}")
        if "timeout" in handler:
            timeout = handler["timeout"]
            if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
                errors.append(f"{label}: 'timeout' must be a positive integer")

    def validate_hooks(self) -> None:
        hooks_path = self.root / ".agents" / "hooks.json"
        if not hooks_path.is_file():
            self._pending("hooks", "exists", ".agents/hooks.json", ".agents/hooks.json not found yet.")
            return

        try:
            data = json.loads(hooks_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._fail("hooks", "schema", ".agents/hooks.json", f"Invalid JSON in .agents/hooks.json: {exc}")
            return

        if not isinstance(data, dict) or not data:
            self._fail("hooks", "schema", ".agents/hooks.json", "hooks.json must be a non-empty JSON object.")
            return

        agents_dir = self.root / ".agents"
        errors: list[str] = []

        for group_name, group_val in data.items():
            if not isinstance(group_val, dict):
                errors.append(f"group '{group_name}' must be a JSON object")
                continue

            unknown_group_keys = set(group_val.keys()) - HOOK_GROUP_KEYS
            if unknown_group_keys:
                errors.append(f"group '{group_name}' has unknown key(s): {sorted(unknown_group_keys)}")

            if "enabled" in group_val and not isinstance(group_val["enabled"], bool):
                errors.append(f"group '{group_name}': 'enabled' must be a boolean")

            present_events = [k for k in group_val if k in HOOK_ALL_EVENTS]
            if not present_events:
                errors.append(f"group '{group_name}' defines zero lifecycle events")

            for event_name in present_events:
                entries = group_val[event_name]
                if not isinstance(entries, list) or not entries:
                    errors.append(f"{group_name}.{event_name} must be a non-empty list")
                    continue

                if event_name in HOOK_MATCHER_EVENTS:
                    for idx, entry in enumerate(entries):
                        entry_label = f"{group_name}.{event_name}[{idx}]"
                        if not isinstance(entry, dict):
                            errors.append(f"{entry_label} must be a JSON object")
                            continue
                        if set(entry.keys()) != HOOK_MATCHER_KEYS:
                            errors.append(
                                f"{entry_label} must have exact keys {sorted(HOOK_MATCHER_KEYS)}, "
                                f"got {sorted(entry.keys())}"
                            )
                            continue
                        matcher = entry["matcher"]
                        if not isinstance(matcher, str):
                            errors.append(f"{entry_label}.matcher must be a string")
                        elif matcher not in {"", "*"}:
                            try:
                                compiled_matcher = re.compile(matcher)
                            except re.error as exc:
                                errors.append(f"{entry_label}.matcher invalid regex {matcher!r}: {exc}")
                            else:
                                matches_active = any(compiled_matcher.search(t) is not None for t in ACTIVE_FILE_TOOLS)
                                matches_retired = any(
                                    compiled_matcher.search(t) is not None for t in RETIRED_FILE_TOOLS
                                )
                                if (matches_active or matches_retired) and not (matches_active and matches_retired):
                                    errors.append(
                                        f"{entry_label}.matcher {matcher!r} must use regex alternation covering both "
                                        "active (write_file|edit_file) and retired "
                                        "(write_to_file|replace_file_content) Antigravity file-tool names"
                                    )

                        handlers = entry["hooks"]
                        if not isinstance(handlers, list) or not handlers:
                            errors.append(f"{entry_label}.hooks must be a non-empty list")
                        else:
                            for h_idx, handler in enumerate(handlers):
                                self._validate_hook_handler(
                                    handler, f"{entry_label}.hooks[{h_idx}]", agents_dir, errors
                                )
                else:
                    for idx, handler in enumerate(entries):
                        entry_label = f"{group_name}.{event_name}[{idx}]"
                        if isinstance(handler, dict) and ("matcher" in handler or "hooks" in handler):
                            errors.append(
                                f"{entry_label}: flat event '{event_name}' must NOT use 'matcher'/'hooks' wrapper"
                            )
                            continue
                        self._validate_hook_handler(handler, entry_label, agents_dir, errors)

        if errors:
            self._fail("hooks", "schema", ".agents/hooks.json", "; ".join(errors))
        else:
            self._pass("hooks", "schema", ".agents/hooks.json", "hooks.json matches strict Antigravity protojson.")

    def validate_hooks_dry_run(self) -> None:
        script_path = self.root / ".agents" / "scripts" / "pre_tool_guard.py"
        if not script_path.is_file():
            self._pending(
                "hooks_dry_run",
                "exists",
                ".agents/scripts/pre_tool_guard.py",
                ".agents/scripts/pre_tool_guard.py not found yet.",
            )
            return

        agents_dir = self.root / ".agents"
        dry_run_cwd = str(agents_dir if agents_dir.is_dir() else self.root)

        cases: list[tuple[str, str, dict[str, Any], bool]] = [
            ("safe_run_command", "run_command", {"CommandLine": "ruff check ."}, False),
            ("deny_force_push", "run_command", {"CommandLine": "git push --force origin main"}, True),
            ("safe_write_file", "write_file", {"Path": "docs/notes.md"}, False),
            ("deny_teamwork_agents_md", "write_file", {"Path": ".agents/teamwork/AGENTS.md"}, True),
            ("deny_secret_env", "write_file", {"Path": ".env"}, True),
        ]

        for case_name, tool_name, tool_args, expect_deny in cases:
            payload = {
                "hookEventName": "PreToolUse",
                "cwd": str(self.root),
                "toolCall": {
                    "id": f"dryrun_{case_name}",
                    "name": tool_name,
                    "args": tool_args,
                },
            }
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    input=json.dumps(payload),
                    text=True,
                    capture_output=True,
                    cwd=dry_run_cwd,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                self._fail(
                    "hooks_dry_run",
                    case_name,
                    ".agents/scripts/pre_tool_guard.py",
                    f"Dry-run execution failed: {exc}",
                )
                continue

            if proc.returncode != 0:
                self._fail(
                    "hooks_dry_run",
                    case_name,
                    ".agents/scripts/pre_tool_guard.py",
                    f"Expected exit code 0, got {proc.returncode} (stderr={proc.stderr.strip()!r}).",
                )
                continue

            try:
                out_obj = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                self._fail(
                    "hooks_dry_run",
                    case_name,
                    ".agents/scripts/pre_tool_guard.py",
                    f"Stdout is not valid JSON: {exc} (stdout={proc.stdout!r}).",
                )
                continue

            if not isinstance(out_obj, dict):
                self._fail(
                    "hooks_dry_run",
                    case_name,
                    ".agents/scripts/pre_tool_guard.py",
                    f"Stdout JSON must be an object, got {type(out_obj).__name__}.",
                )
                continue

            if expect_deny:
                if (
                    set(out_obj.keys()) == {"decision", "reason"}
                    and out_obj.get("decision") == "deny"
                    and isinstance(out_obj.get("reason"), str)
                    and bool(out_obj["reason"].strip())
                ):
                    self._pass(
                        "hooks_dry_run",
                        case_name,
                        ".agents/scripts/pre_tool_guard.py",
                        f"Denied as expected ({out_obj['reason']}).",
                    )
                else:
                    self._fail(
                        "hooks_dry_run",
                        case_name,
                        ".agents/scripts/pre_tool_guard.py",
                        f"Expected exact 2-key deny JSON, got {out_obj!r}.",
                    )
            else:
                if out_obj == {}:
                    self._pass(
                        "hooks_dry_run",
                        case_name,
                        ".agents/scripts/pre_tool_guard.py",
                        "Allowed with exact '{}' JSON and exit 0.",
                    )
                else:
                    self._fail(
                        "hooks_dry_run",
                        case_name,
                        ".agents/scripts/pre_tool_guard.py",
                        f"Expected empty allow JSON '{{}}', got {out_obj!r}.",
                    )

    def validate_governance_docs(self) -> None:
        schema_validators = {
            "docs/engineering/INVARIANTS.md": ("INV-NNN", _validate_invariants_doc),
            "docs/engineering/TECH_DEBT.md": ("TD-NNN", _validate_tech_debt_doc),
            "docs/research/HYPOTHESES_AND_DISCOVERIES.md": ("HYP-NNN", _validate_hypotheses_doc),
        }

        for rel_doc in GOVERNANCE_DOC_PATHS:
            doc_path = self.root / rel_doc
            if not doc_path.is_file():
                self._pending("governance_docs", "exists", rel_doc, f"Governance doc '{rel_doc}' not found yet.")
                continue

            try:
                text = doc_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                self._fail("governance_docs", "readable", rel_doc, f"Failed to read UTF-8 doc: {exc}")
                continue

            if not text.strip():
                self._fail("governance_docs", "non_empty", rel_doc, f"Governance doc '{rel_doc}' is empty.")
                continue

            if rel_doc in schema_validators:
                label, validator_fn = schema_validators[rel_doc]
                doc_errors = validator_fn(text)
                if doc_errors:
                    self._fail(
                        "governance_docs",
                        "id_convention",
                        rel_doc,
                        f"{rel_doc}: {'; '.join(doc_errors)}.",
                    )
                else:
                    self._pass(
                        "governance_docs",
                        "id_convention",
                        rel_doc,
                        f"Contains valid {label} identifier(s) and required contract schema.",
                    )
            else:
                self._pass("governance_docs", "present", rel_doc, "Present and non-empty.")

        adr_dir = self.root / "docs" / "adr"
        if adr_dir.is_dir():
            adr_files = sorted(p for p in adr_dir.glob("[0-9]*.md") if p.is_file())
            self.metrics["adrCount"] = len(adr_files)
            for adr_path in adr_files:
                rel = self._rel(adr_path)
                errors: list[str] = []
                if ADR_FILENAME_RE.match(adr_path.name) is None:
                    errors.append(f"ADR filename {adr_path.name!r} must match NNNN-kebab-slug.md")
                try:
                    text = adr_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    self._fail("governance_docs", "madr_frontmatter", rel, f"Failed to read UTF-8 ADR: {exc}")
                    continue

                fm = parse_frontmatter(text)
                if not fm.present:
                    errors.append("missing MADR 4.0.0 YAML frontmatter")
                elif not fm.valid:
                    errors.append(f"invalid YAML frontmatter: {fm.error}")
                else:
                    missing = [k for k in MADR_REQUIRED_KEYS if k not in fm.fields]
                    if missing:
                        errors.append(f"missing MADR 4.0.0 key(s): {', '.join(missing)}")

                    status_f = fm.fields.get("status")
                    if status_f is not None:
                        if not isinstance(status_f.value, str) or MADR_STATUS_RE.match(status_f.value.strip()) is None:
                            errors.append(
                                f"invalid MADR 'status' {status_f.value!r} "
                                "(expected proposed|accepted|rejected|deprecated|superseded)"
                            )

                    date_f = fm.fields.get("date")
                    if date_f is not None:
                        if not isinstance(date_f.value, str) or ISO_DATE_RE.match(date_f.value.strip()) is None:
                            errors.append(f"invalid MADR 'date' {date_f.value!r} (expected YYYY-MM-DD)")
                        else:
                            try:
                                date.fromisoformat(date_f.value.strip())
                            except ValueError:
                                errors.append(
                                    f"invalid MADR 'date' {date_f.value!r} (not a valid calendar YYYY-MM-DD date)"
                                )

                    deciders_f = fm.fields.get("deciders")
                    if deciders_f is not None:
                        val = deciders_f.value
                        if isinstance(val, str):
                            if not val.strip():
                                errors.append("MADR 'deciders' must be non-empty")
                        elif isinstance(val, list):
                            if not any(item.strip() for item in val):
                                errors.append("MADR 'deciders' list must be non-empty")
                        else:
                            errors.append("MADR 'deciders' must be a non-empty string or list")

                if errors:
                    self._fail("governance_docs", "madr_frontmatter", rel, "; ".join(errors))
                else:
                    self._pass("governance_docs", "madr_frontmatter", rel, "Valid MADR 4.0.0 ADR frontmatter.")

    def validate_changelog(self) -> None:
        cl_path = self.root / "CHANGELOG.md"
        if not cl_path.is_file():
            self._pending("changelog", "exists", "CHANGELOG.md", "CHANGELOG.md not found.")
            return

        try:
            text = cl_path.read_text(encoding="utf-8").removeprefix("\ufeff")
        except (OSError, UnicodeDecodeError) as exc:
            self._fail("changelog", "readable", "CHANGELOG.md", f"Failed to read CHANGELOG.md: {exc}")
            return

        has_unreleased = False
        has_release = False
        has_canonical_sub = False
        section: str | None = None
        in_fence = False
        fence_char = ""
        fence_len = 0
        bad_headings: list[str] = []
        bad_releases: list[str] = []

        for line_no, line in enumerate(text.splitlines(), start=1):
            if not in_fence:
                fm_fence = FENCE_OPEN_RE.match(line)
                if fm_fence is not None:
                    marker = fm_fence.group(1) or fm_fence.group(2)
                    assert marker is not None
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue
            else:
                if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
                continue

            if CHANGELOG_UNRELEASED_RE.match(line):
                has_unreleased = True
                section = "unreleased"
                continue
            rel_match = CHANGELOG_RELEASE_RE.match(line)
            if rel_match is not None:
                iso_str = rel_match.group(2)
                try:
                    date.fromisoformat(iso_str)
                except ValueError:
                    bad_releases.append(f"line {line_no}: invalid calendar date {iso_str!r} in {line!r}")
                else:
                    has_release = True
                section = "historical"
                continue
            if line.startswith("## ["):
                bad_releases.append(
                    f"line {line_no}: malformed release heading {line!r} (expected '## [X.Y.Z] - YYYY-MM-DD')"
                )
                section = "other"
                continue
            if line.startswith("## "):
                section = "other"
                continue
            if line.startswith("### "):
                if CHANGELOG_STRICT_SUB_RE.match(line):
                    has_canonical_sub = True
                if section == "unreleased":
                    if not CHANGELOG_STRICT_SUB_RE.match(line):
                        bad_headings.append(f"line {line_no} under [Unreleased]: {line!r}")
                elif section == "historical":
                    if not CHANGELOG_HIST_SUB_RE.match(line):
                        bad_headings.append(f"line {line_no} under historical release: {line!r}")

        errors: list[str] = []
        if not has_unreleased:
            errors.append("missing '## [Unreleased]' heading")
        if not has_release:
            errors.append("missing dated SemVer release heading '## [X.Y.Z] - YYYY-MM-DD'")
        if not has_canonical_sub:
            errors.append("missing canonical subsection (Added|Changed|Deprecated|Removed|Fixed|Security)")
        if bad_releases:
            errors.append(f"invalid release heading(s): {'; '.join(bad_releases)}")
        if bad_headings:
            errors.append(f"non-canonical subsection heading(s): {'; '.join(bad_headings)}")

        if errors:
            self._fail("changelog", "keep_a_changelog", "CHANGELOG.md", "; ".join(errors))
        else:
            self._pass("changelog", "keep_a_changelog", "CHANGELOG.md", "Valid Keep a Changelog structure.")

    def validate_version_sync(self) -> None:
        pyproject_path = self.root / "pyproject.toml"
        citation_path = self.root / "CITATION.cff"

        if not pyproject_path.is_file() or not citation_path.is_file():
            missing = [
                name
                for name, p in (("pyproject.toml", pyproject_path), ("CITATION.cff", citation_path))
                if not p.is_file()
            ]
            self._pending(
                "version_sync",
                "files_present",
                "pyproject.toml, CITATION.cff",
                f"Version sync skipped; missing: {', '.join(missing)}.",
            )
            return

        try:
            py_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8").removeprefix("\ufeff"))
            py_ver = py_data.get("project", {}).get("version")
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            self._fail("version_sync", "parse_pyproject", "pyproject.toml", f"Failed to parse pyproject.toml: {exc}")
            return

        if not isinstance(py_ver, str) or not py_ver.strip():
            self._fail("version_sync", "pyproject_version", "pyproject.toml", "Missing [project].version string.")
            return

        try:
            cit_text = citation_path.read_text(encoding="utf-8").removeprefix("\ufeff")
        except (OSError, UnicodeDecodeError) as exc:
            self._fail("version_sync", "parse_citation", "CITATION.cff", f"Failed to read CITATION.cff: {exc}")
            return

        cit_ver: str | None = None
        for line in cit_text.splitlines():
            match = CITATION_VERSION_RE.match(line)
            if match is not None:
                raw_val = match.group(1).strip()
                if raw_val.startswith('"'):
                    parsed, err = _parse_double_quoted(raw_val, 1)
                    cit_ver = parsed if err is None else None
                elif raw_val.startswith("'"):
                    parsed, err = _parse_single_quoted(raw_val, 1)
                    cit_ver = parsed if err is None else None
                else:
                    cit_ver = INLINE_COMMENT_RE.sub("", raw_val).strip()
                break

        if not cit_ver:
            self._fail("version_sync", "citation_version", "CITATION.cff", "Missing top-level 'version:' key.")
            return

        if py_ver.strip() != cit_ver.strip():
            self._fail(
                "version_sync",
                "match",
                "pyproject.toml, CITATION.cff",
                f"Version mismatch: pyproject.toml={py_ver!r} vs CITATION.cff={cit_ver!r}.",
            )
            return

        expected_ver = py_ver.strip()
        ver_boundary_re = re.compile(rf"(?:^|[^0-9.]){re.escape(expected_ver)}(?:$|[^0-9.])")
        sync_errors: list[str] = []
        failed_paths: list[str] = []
        synced_paths = ["pyproject.toml", "CITATION.cff"]

        init_path = self.root / "event_jepa_cube" / "__init__.py"
        if init_path.is_file():
            init_text = init_path.read_text(encoding="utf-8").removeprefix("\ufeff")
            m_init = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_text, re.MULTILINE)
            if m_init is None:
                sync_errors.append("event_jepa_cube/__init__.py missing __version__")
                failed_paths.append("event_jepa_cube/__init__.py")
            elif m_init.group(1).strip() != expected_ver:
                sync_errors.append(f"event_jepa_cube/__init__.py __version__={m_init.group(1)!r} != {expected_ver!r}")
                failed_paths.append("event_jepa_cube/__init__.py")
            else:
                synced_paths.append("event_jepa_cube/__init__.py")

        card_path = self.root / ".well-known" / "agent-card.json"
        if card_path.is_file():
            try:
                card_data = json.loads(card_path.read_text(encoding="utf-8").removeprefix("\ufeff"))
                card_ver = str(card_data.get("version", "")).strip()
                if card_ver != expected_ver:
                    sync_errors.append(f".well-known/agent-card.json version={card_ver!r} != {expected_ver!r}")
                    failed_paths.append(".well-known/agent-card.json")
                else:
                    synced_paths.append(".well-known/agent-card.json")
            except (OSError, json.JSONDecodeError) as exc:
                sync_errors.append(f".well-known/agent-card.json parse error: {exc}")
                failed_paths.append(".well-known/agent-card.json")

        for rel_doc in ("docs/README.md", "docs/engineering/CHARTER.md", "llms.txt", ".well-known/llms.txt"):
            doc_path = self.root / rel_doc
            if not doc_path.is_file():
                continue
            doc_text = doc_path.read_text(encoding="utf-8").removeprefix("\ufeff")
            lines = doc_text.splitlines()
            if rel_doc == "docs/README.md":
                heading = next((ln for ln in lines if ln.lstrip().startswith("#")), "")
                if ver_boundary_re.search(heading) is None:
                    sync_errors.append(f"{rel_doc} top heading does not match version {expected_ver!r}")
                    failed_paths.append(rel_doc)
                else:
                    synced_paths.append(rel_doc)
            elif rel_doc == "docs/engineering/CHARTER.md":
                anchor_line = next((ln for ln in lines[:15] if "snapshot anchor" in ln.lower()), None)
                target_block = anchor_line if anchor_line is not None else "\n".join(lines[:15])
                if ver_boundary_re.search(target_block) is None:
                    sync_errors.append(f"{rel_doc} snapshot anchor/header does not match version {expected_ver!r}")
                    failed_paths.append(rel_doc)
                else:
                    synced_paths.append(rel_doc)
            else:
                release_line = next((ln for ln in lines if "latest release" in ln.lower()), None)
                if release_line is not None:
                    expected_tag = f"releases/tag/v{expected_ver}"
                    if expected_tag not in release_line and ver_boundary_re.search(release_line) is None:
                        sync_errors.append(f"{rel_doc} Latest Release line does not match version {expected_ver!r}")
                        failed_paths.append(rel_doc)
                    elif "releases/tag/" in release_line and expected_tag not in release_line:
                        sync_errors.append(f"{rel_doc} Latest Release URL does not point to {expected_tag!r}")
                        failed_paths.append(rel_doc)
                    else:
                        synced_paths.append(rel_doc)
                else:
                    heading = next((ln for ln in lines if ln.lstrip().startswith("#")), "")
                    if ver_boundary_re.search(heading) is None:
                        sync_errors.append(
                            f"{rel_doc} heading/release metadata does not match version {expected_ver!r}"
                        )
                        failed_paths.append(rel_doc)
                    else:
                        synced_paths.append(rel_doc)

        cargo_path = self.root / "rust" / "Cargo.toml"
        lib_rs_path = self.root / "rust" / "src" / "lib.rs"
        if cargo_path.is_file() and lib_rs_path.is_file():
            try:
                cargo_data = tomllib.loads(cargo_path.read_text(encoding="utf-8").removeprefix("\ufeff"))
                crate_ver = str(cargo_data.get("package", {}).get("version", "")).strip()
                lib_rs = lib_rs_path.read_text(encoding="utf-8").removeprefix("\ufeff")
                m_ver_cstr = re.search(r"^\s*(?:pub\s+)?const\s+VERSION_CSTR\b[^=]*=\s*(.+);", lib_rs, re.MULTILINE)
                if m_ver_cstr is not None:
                    rhs = m_ver_cstr.group(1)
                    uses_env_ver = 'env!("CARGO_PKG_VERSION")' in rhs
                    uses_lit_ver = f'b"{crate_ver}\\0"' in rhs
                    if not crate_ver or not (uses_env_ver or uses_lit_ver):
                        sync_errors.append(
                            f"rust/src/lib.rs VERSION_CSTR out of sync with rust/Cargo.toml ({crate_ver!r})"
                        )
                        failed_paths.append("rust/src/lib.rs")
                    else:
                        synced_paths.append(f"rust/Cargo.toml ({crate_ver})")
            except (OSError, tomllib.TOMLDecodeError) as exc:
                sync_errors.append(f"rust/Cargo.toml parse error: {exc}")
                failed_paths.append("rust/Cargo.toml")

        if sync_errors:
            self._fail(
                "version_sync",
                "match",
                ", ".join(failed_paths),
                "; ".join(sync_errors),
            )
        else:
            self._pass(
                "version_sync",
                "match",
                ", ".join(synced_paths),
                f"Version synchronized ({expected_ver}) across {len(synced_paths)} manifests.",
            )

    def validate_rust_stable_invariant(self) -> None:
        """Enforce INV-010 / ADR-0002: Rust toolchain MUST always track channel = 'stable'."""
        tc_path = self.root / "rust-toolchain.toml"
        if not tc_path.is_file():
            self._pending("rust_toolchain", "stable_channel", "rust-toolchain.toml", "rust-toolchain.toml not found.")
            return

        errors: list[str] = []
        failed_paths: list[str] = []
        try:
            tc_data = tomllib.loads(tc_path.read_text(encoding="utf-8").removeprefix("\ufeff"))
            channel = str(tc_data.get("toolchain", {}).get("channel", "")).strip()
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            self._fail("rust_toolchain", "stable_channel", "rust-toolchain.toml", f"Parse error: {exc}")
            return

        if channel != "stable":
            errors.append(f"rust-toolchain.toml channel={channel!r} != 'stable' (INV-010 requires always stable Rust)")
            failed_paths.append("rust-toolchain.toml")

        wf_dir = self.root / ".github" / "workflows"
        if wf_dir.is_dir():
            install_re = re.compile(r"\brustup\s+toolchain\s+install\s+([^\s]+)")
            for wf in sorted(wf_dir.glob("*.yml")):
                rel_wf = wf.relative_to(self.root).as_posix()
                wf_text = wf.read_text(encoding="utf-8")
                for m in install_re.finditer(wf_text):
                    tok = m.group(1).strip("\"'")
                    if tok != "stable":
                        errors.append(f"{rel_wf} installs Rust toolchain {tok!r} instead of 'stable'")
                        if rel_wf not in failed_paths:
                            failed_paths.append(rel_wf)

        if errors:
            self._fail("rust_toolchain", "stable_channel", ", ".join(failed_paths), "; ".join(errors))
        else:
            self._pass(
                "rust_toolchain",
                "stable_channel",
                "rust-toolchain.toml",
                "INV-010 satisfied: Rust toolchain channel is strictly 'stable' across manifest and CI workflows.",
            )


def _infer_default_root() -> Path:
    script_path = Path(__file__).resolve()
    if script_path.parent.name == "scripts" and script_path.parents[1].name == ".agents":
        return script_path.parents[2]
    return Path.cwd()


def _render_human_report(report: dict[str, Any]) -> str:
    summary = report["summary"]
    metrics = report["metrics"]
    lines = [
        f"JCube Antigravity Customization Validator (root={report['root']}, strict={report['strict']})",
        f"Summary: total={summary['total']} passed={summary['passed']} "
        f"failed={summary['failed']} pending={summary['pending']} ok={report['ok']}",
        f"Metrics: agentsMdBytes={metrics['agentsMdBytes']} alwaysOnTotalBytes={metrics['alwaysOnTotalBytes']} "
        f"rules={metrics['ruleCount']} skills={metrics['skillCount']} "
        f"agents={metrics['agentCount']} adrs={metrics['adrCount']}",
    ]
    if report["failures"]:
        lines.append("\nFailures:")
        for item in report["failures"]:
            lines.append(f"  [FAIL] ({item['category']}:{item['check']}) {item['path']} — {item['message']}")
    if report["pending"]:
        lines.append("\nPending (not yet present; enforced under --strict):")
        for item in report["pending"]:
            lines.append(f"  [PENDING] ({item['category']}:{item['check']}) {item['path']} — {item['message']}")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate Antigravity customizations and living governance docs for JCube.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root to validate (defaults to the repo containing this script).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require all expected customization & governance components to exist and pass.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a structured JSON validation report on stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    root = args.root if args.root is not None else _infer_default_root()
    if not root.is_dir():
        msg = f"Invalid --root directory (does not exist or is not a directory): {root}"
        if args.as_json:
            sys.stdout.write(json.dumps({"schemaVersion": SCHEMA_VERSION, "ok": False, "error": msg}, indent=2) + "\n")
        else:
            sys.stderr.write(f"validate_customizations: {msg}\n")
        return 2

    validator = CustomizationsValidator(root=root, strict=args.strict)
    report = validator.run_all()

    if args.as_json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        sys.stdout.write(_render_human_report(report))

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
