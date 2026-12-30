"""Unit tests for scripts/audit_lean_proofs.py (INV-001, TD-005)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_lean_proofs.py"
_SPEC = importlib.util.spec_from_file_location("audit_lean_proofs", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
audit_lean_proofs: Any = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit_lean_proofs)


def test_strip_comments_and_strings_preserves_line_numbers() -> None:
    src = (
        "theorem ok : True := by\n"
        "  /- nested /- sorry -/\n"
        "  admit -/\n"
        "  -- axiom fake\n"
        '  let s := "sorry\\nadmit"\n'
        "  trivial\n"
    )
    stripped = audit_lean_proofs._strip_lean_comments_and_strings(src)
    assert "sorry" not in stripped
    assert "admit" not in stripped
    assert "axiom" not in stripped
    assert stripped.count("\n") == src.count("\n")


@pytest.mark.parametrize(
    "bad_snippet",
    [
        "theorem bad : True := by\n  sorry\n",
        "theorem bad : True := by\n  admit\n",
        "private axiom fake_ax : False\n",
        "noncomputable axiom fake_ax2 : False\n",
        "theorem bad : True := sorryAx True false\n",
        "theorem unlisted : True := by/- proof -/sorry\n",
        "def c : Char := '\"'\ntheorem unchecked : True := by sorry\n",
        "def q : Char := '\\''\ndef d : Char := '\"'\ntheorem sneak : True := by admit\n",
    ],
)
def test_audit_source_tokens_rejects_forbidden_constructs(tmp_path: Path, bad_snippet: str) -> None:
    (tmp_path / "Bad.lean").write_text(bad_snippet, encoding="utf-8")
    errors = audit_lean_proofs.audit_source_tokens(tmp_path)
    assert errors, f"Expected forbidden-token error for: {bad_snippet!r}"


def test_audit_source_tokens_handles_char_literals_and_primed_identifiers(tmp_path: Path) -> None:
    src = "def quoteChar : Char := '\"'\ndef tickChar : Char := '\\''\ntheorem ok' (x' : Nat) : x' = x' := rfl\n"
    (tmp_path / "Ok.lean").write_text(src, encoding="utf-8")
    assert audit_lean_proofs.audit_source_tokens(tmp_path) == []


def test_audit_source_tokens_accepts_clean_repo_lean_dir() -> None:
    lean_dir = Path(__file__).resolve().parents[1] / "lean"
    assert audit_lean_proofs.audit_source_tokens(lean_dir) == []


def test_parse_axiom_output_enforces_standard_and_zero_axiom_theorems() -> None:
    good = (
        "'TailFlow.hasDeriv1_rpow' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
        "'TailFlow.causal_fold_zero_lookahead' does not depend on any axioms\n"
    )
    assert (
        audit_lean_proofs.parse_axiom_output(
            good, expected_theorems=("TailFlow.hasDeriv1_rpow", "TailFlow.causal_fold_zero_lookahead")
        )
        == []
    )

    bad_custom = (
        "'TailFlow.hasDeriv1_rpow' depends on axioms: [propext, sorryAx]\n"
        "'TailFlow.causal_fold_zero_lookahead' depends on axioms: [propext]\n"
    )
    errs = audit_lean_proofs.parse_axiom_output(
        bad_custom, expected_theorems=("TailFlow.hasDeriv1_rpow", "TailFlow.causal_fold_zero_lookahead")
    )
    assert len(errs) == 2
    assert "sorryAx" in errs[0]
    assert "expected 0 axioms" in errs[1]


def test_audit_axioms_reports_missing_lake_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_not_found(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("lake")

    monkeypatch.setattr(audit_lean_proofs.subprocess, "run", _raise_not_found)
    errs = audit_lean_proofs.audit_axioms(tmp_path)
    assert len(errs) == 1
    assert "lake" in errs[0]


def test_registered_theorems_are_unique_and_disjoint() -> None:
    standard = audit_lean_proofs.STANDARD_THEOREMS
    zero = audit_lean_proofs.ZERO_AXIOM_THEOREMS
    assert len(standard) == len(set(standard)), "Duplicate entries in STANDARD_THEOREMS"
    assert len(zero) == len(set(zero)), "Duplicate entries in ZERO_AXIOM_THEOREMS"
    overlap = set(standard) & set(zero)
    assert not overlap, f"Overlap between STANDARD_THEOREMS and ZERO_AXIOM_THEOREMS: {sorted(overlap)}"


def test_every_registered_theorem_exists_in_lean_sources() -> None:
    import re

    lean_dir = Path(__file__).resolve().parents[1] / "lean" / "TailFlow"
    ns_open_re = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.']+)")
    ns_end_re = re.compile(r"^\s*end\s+([A-Za-z0-9_.']+)")
    decl_re = re.compile(r"^\s*(?:theorem|lemma)\s+([A-Za-z0-9_.']+)")
    declared: set[str] = set()
    for path in sorted(lean_dir.glob("*.lean")):
        stripped = audit_lean_proofs._strip_lean_comments_and_strings(path.read_text(encoding="utf-8"))
        ns_stack: list[str] = []
        for line in stripped.splitlines():
            m_open = ns_open_re.match(line)
            if m_open:
                ns_stack.extend(m_open.group(1).split("."))
                continue
            m_end = ns_end_re.match(line)
            if m_end:
                closing = m_end.group(1).split(".")
                if ns_stack[-len(closing) :] == closing:
                    del ns_stack[-len(closing) :]
                continue
            m_decl = decl_re.match(line)
            if m_decl:
                name = m_decl.group(1)
                fq = ".".join([*ns_stack, name]) if ns_stack else name
                declared.add(fq)

    all_registered = audit_lean_proofs.STANDARD_THEOREMS + audit_lean_proofs.ZERO_AXIOM_THEOREMS
    missing = [thm for thm in all_registered if thm not in declared]
    assert not missing, f"Registered theorems not found in lean/TailFlow/*.lean: {missing}"


def test_theorems_entrypoint_imports_every_tailflow_module() -> None:
    lean_dir = Path(__file__).resolve().parents[1] / "lean" / "TailFlow"
    theorems_src = (lean_dir / "Theorems.lean").read_text(encoding="utf-8")
    imported = {
        line.strip().removeprefix("import ").strip()
        for line in theorems_src.splitlines()
        if line.strip().startswith("import ")
    }
    expected = {f"TailFlow.{p.stem}" for p in sorted(lean_dir.glob("*.lean")) if p.name != "Theorems.lean"}
    missing = sorted(expected - imported)
    assert not missing, f"lean/TailFlow/Theorems.lean is missing imports: {missing}"


def test_parse_axiom_output_reports_missing_theorems() -> None:
    partial = "'TailFlow.hasDeriv1_rpow' depends on axioms: [propext, Classical.choice, Quot.sound]\n"
    errs = audit_lean_proofs.parse_axiom_output(
        partial,
        expected_theorems=("TailFlow.hasDeriv1_rpow", "TailFlow.causal_fold_zero_lookahead"),
    )
    assert len(errs) == 1
    assert "Missing #print axioms output for TailFlow.causal_fold_zero_lookahead" in errs[0]
