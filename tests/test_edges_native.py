"""Tests for pure-Rust Arrow IPC edge discovery, level-split, placeholder, and inherited-walk kernels."""

from __future__ import annotations

import subprocess
import sys

import pyarrow as pa
import pytest

from event_jepa_cube.native_graph import (
    detect_placeholders_native,
    inherited_walk_native,
    level_split_native,
    score_edge_native,
)


def test_score_edge_native_self_ref_partition_and_decoy() -> None:
    from_tbl = pa.table(
        {
            "ref": ["P1", "P1", "P2", "P2", None, None],
            "key": ["C1", "C2", "C3", "C4", "P1", "P2"],
            "part": ["child", "child", "child", "child", "parent", "parent"],
        }
    )
    to_good = pa.table(
        {
            "key": ["C1", "C2", "C3", "C4", "P1", "P2"],
            "part": ["child", "child", "child", "child", "parent", "parent"],
        }
    )
    to_decoy = pa.table(
        {
            "key": ["X1", "X2", "X3", "X4", "P1", "ZZ"],
            "part": ["child", "child", "child", "child", "parent", "parent"],
        }
    )
    good = score_edge_native(from_tbl, to_good, is_self_ref=True, max_depth=8)
    decoy = score_edge_native(from_tbl, to_decoy, is_self_ref=True, max_depth=8)
    assert good is not None and decoy is not None
    assert good["value_containment"] == pytest.approx(1.0)
    assert good["row_containment"] == pytest.approx(1.0)
    assert good["coverage"] == pytest.approx(1.0)
    assert good["key_unique"] is True
    assert good["self_loop_rate"] == pytest.approx(0.0)
    assert good["cycle_rate"] == pytest.approx(0.0)
    assert good["partition_purity"] == pytest.approx(1.0)
    assert good["best_child_value"] == "child"
    assert good["best_parent_value"] == "parent"
    assert decoy["value_containment"] == pytest.approx(0.5)


def test_level_split_and_placeholder_blanking_native() -> None:
    child = pa.table(
        {
            "brand": ["B1", "B2", "B3", "B4"],
            "sub_brand": ["No Sub Brand", "NOSUBBRAND", "NO SUB BRA", "RealSub"],
            "hier": [None, None, None, None],
        }
    )
    parent = pa.table(
        {
            "brand": [None, None],
            "sub_brand": ["RealP1", "RealP2"],
            "hier": ["Cat > Sub", '["FamA","FamB"]'],
        }
    )
    before = level_split_native(child, parent, low_bound=0.10, high_bound=0.70)
    assert before is not None
    before_rows = {r["column"]: r for r in before.to_pylist()}
    assert before_rows["brand"]["level_split_side"] == "child"
    assert before_rows["hier"]["level_split_side"] == "parent"
    assert before_rows["hier"]["has_multi_valued"] is True
    assert before_rows["sub_brand"]["child_fill"] == pytest.approx(1.0)

    # Confirm placeholders -> sub_brand fill on child drops from 1.0 to 0.25
    after = level_split_native(
        child,
        parent,
        low_bound=0.25,
        high_bound=0.70,
        placeholders={"sub_brand": ["No Sub Brand", "NOSUBBRAND", "NO SUB BRA"]},
    )
    assert after is not None
    after_rows = {r["column"]: r for r in after.to_pylist()}
    assert after_rows["sub_brand"]["child_fill"] == pytest.approx(0.25)
    assert after_rows["sub_brand"]["level_split_side"] == "parent"


def test_detect_placeholders_native() -> None:
    groups = ["B1", "B2", "B3", "B4", "B1", "B2", "B3", "B4", "B1", "B2"]
    vals = [
        "No Sub Brand",
        "No Sub Brand",
        "No Sub Brand",
        "No Sub Brand",
        "LineA",
        "LineB",
        "LineC",
        "LineD",
        "NOSUBBRAND",
        "NO SUB BRA",
    ]
    out = detect_placeholders_native(groups, vals, min_groups=3, min_group_share=0.5)
    assert out is not None
    found = set(out.column("value").to_pylist())
    assert {"No Sub Brand", "NOSUBBRAND", "NO SUB BRA"} <= found
    assert "LineA" not in found


def test_inherited_walk_native_guarantees_and_fanout_error() -> None:
    child = pa.table(
        {
            "ref": ["M1", "P_ARR", "CYC_B", None, "ORPHAN", "P_OWN"],
            "self_k": ["C1", "C2", "CYC_A", "C4", "C5", "C6"],
            "attr": [None, None, None, None, None, "CHILD_OWN"],
        }
    )
    parent = pa.table(
        {
            "key": ["M1", "TOP", "P_ARR", "CYC_A", "CYC_B", "P_OWN"],
            "next_ref": ["TOP", None, None, "CYC_B", "CYC_A", None],
            "attr": [None, "TOP_VAL", '["F1","F2"]', None, None, "PARENT_VAL"],
        }
    )
    out_1 = inherited_walk_native(child, parent, max_depth=1)
    out_2 = inherited_walk_native(child, parent, max_depth=2)
    assert out_1 is not None and out_2 is not None
    assert out_1.num_rows == child.num_rows
    r1 = out_1.to_pylist()
    r2 = out_2.to_pylist()

    # F13: 1-hop is gap(inherited_blank), 2-hop inherits TOP_VAL with hops=2
    assert r1[0]["attr__origin"] == "gap" and r1[0]["attr__gap_reason"] == "inherited_blank"
    assert r2[0]["attr__value"] == "TOP_VAL" and r2[0]["attr__origin"] == "inherited" and r2[0]["attr__hops"] == 2
    # F5: JSON array preserved and flagged multi_valued
    assert r2[1]["attr__value"] == '["F1","F2"]' and r2[1]["attr__multi_valued"] is True
    # F7: cycle flagged cleanly without looping
    assert r2[2]["attr__origin"] == "gap" and r2[2]["attr__gap_reason"] == "cycle"
    # F4: no_reference & unresolved_reference preserved
    assert r2[3]["attr__gap_reason"] == "no_reference"
    assert r2[4]["attr__gap_reason"] == "unresolved_reference"
    # F12: own value wins
    assert r2[5]["attr__value"] == "CHILD_OWN" and r2[5]["attr__origin"] == "own" and r2[5]["attr__hops"] == 0

    # F6: duplicate parent key raises ValueError rather than fanning out
    dup_parent = pa.table(
        {
            "key": ["P1", "P1"],
            "next_ref": [None, None],
            "attr": ["A", "B"],
        }
    )
    with pytest.raises(ValueError, match="not unique"):
        inherited_walk_native(child, dup_parent, max_depth=1)


def test_edges_native_does_not_load_torch() -> None:
    code = (
        "import sys, pyarrow as pa; "
        "from event_jepa_cube.native_graph import score_edge_native, level_split_native, "
        "detect_placeholders_native, inherited_walk_native; "
        "print('torch' in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip().splitlines()[-1] == "False"
