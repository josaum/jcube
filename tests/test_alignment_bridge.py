"""End-to-end tests for Rust DecisionAudit/RelationEncoder IPC and the JCube <-> O-Laya alignment bridge."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import event_jepa_cube as jc

_OLAYA_SRC = Path(__file__).resolve().parents[2] / "olaya" / "src"


def _with_olaya_on_path() -> bool:
    if _OLAYA_SRC.is_dir() and str(_OLAYA_SRC) not in sys.path:
        sys.path.insert(0, str(_OLAYA_SRC))
    try:
        import olaya.align  # noqa: F401

        return True
    except ImportError:
        return False


def test_rust_decision_audit_native_preserved_and_collision() -> None:
    req = pa.table(
        {
            "origin": pa.array([10, 11, 12], type=pa.uint64()),
            "required": pa.array([1, 2, 1], type=pa.uint64()),
        }
    )
    ok_obs = pa.table(
        {
            "origin": pa.array([10, 11, 12], type=pa.uint64()),
            "projection": pa.array([100, 200, 100], type=pa.uint64()),
        }
    )
    res_ok = jc.decision_audit_native(req, ok_obs, support_complete=True)
    assert res_ok is not None
    assert res_ok["finding"] == "preserved_on_support"
    assert res_ok["complete"] is True
    assert res_ok["witness"] is None

    # Collapsing origins 10 (required=1) and 11 (required=2) onto projection 999 triggers exact witness
    bad_obs = pa.table(
        {
            "origin": pa.array([10, 11, 12], type=pa.uint64()),
            "projection": pa.array([999, 999, 100], type=pa.uint64()),
        }
    )
    res_bad = jc.decision_audit_native(req, bad_obs, support_complete=True)
    assert res_bad is not None
    assert res_bad["finding"] == "collision"
    assert res_bad["witness"] == {
        "projection": 999,
        "origins": [10, 11],
        "required": [1, 2],
    }

    # Partial support without collision is Incomplete, never PreservedOnSupport
    res_inc = jc.decision_audit_native(req, ok_obs, support_complete=False)
    assert res_inc is not None
    assert res_inc["finding"] == "incomplete"
    assert res_inc["complete"] is False


def test_rust_relation_encode_native_is_invariant_to_schema_recoding() -> None:
    rng = np.random.default_rng(42)
    train = list(range(1, 21))
    query = list(range(21, 31))
    all_anchors = train + query

    # Assign each anchor a latent binary/ternary class driving multi-path relational observations
    latent = {a: a % 4 for a in all_anchors}
    rows_a: list[tuple[int, int, int]] = []
    rows_b: list[tuple[int, int, int]] = []
    for a in all_anchors:
        cls = latent[a]
        for path_idx in range(3):
            # View A uses path IDs 10..12 and value IDs 100..119
            # View B completely recodes paths to 700..702 and values to 9000..9019!
            val_code = cls * 3 + path_idx
            rows_a.append((a, 10 + path_idx, 100 + val_code))
            rows_b.append((a, 700 + path_idx, 9000 + val_code))
            if int(rng.integers(0, 2)) == 0:
                rows_a.append((a, 10 + path_idx, 100 + val_code))
                rows_b.append((a, 700 + path_idx, 9000 + val_code))

    def _to_tbl(rows: list[tuple[int, int, int]]) -> pa.Table:
        return pa.table(
            {
                "anchor": pa.array([r[0] for r in rows], type=pa.uint64()),
                "path": pa.array([r[1] for r in rows], type=pa.uint64()),
                "value": pa.array([r[2] for r in rows], type=pa.uint64()),
            }
        )

    res = jc.align_views_via_relation_encoder(train, query, _to_tbl(rows_a), _to_tbl(rows_b))
    assert res["source_metadata"]["training_sha256"] == res["target_metadata"]["training_sha256"]
    assert res["mean_query_cosine"] == pytest.approx(1.0, abs=1e-4)


def _build_cryptic_erp_and_canonical_target() -> tuple[dict[str, pa.Table], dict[str, pa.Table], str]:
    rng = np.random.default_rng(123)
    n_cust = 60
    n_ord = 180
    cust_ids = [f"CUST-{1000 + i}" for i in range(n_cust)]
    regions = ["NA", "EMEA", "APAC", "LATAM"]
    cust_regions = [regions[i % len(regions)] for i in range(n_cust)]

    # Cryptic source tables with placeholders ("N/A", "-1") and heavy-tailed Pareto revenues
    ord_cust_fk = [cust_ids[i % n_cust] if i % 19 != 0 else "N/A" for i in range(n_ord)]
    ord_channels = ["1P" if i % 2 == 0 else "3P" for i in range(n_ord)]
    ord_accounts = ["Amazon Vendor" if c == "1P" else "Amazon Seller" for c in ord_channels]
    ord_revenues = (rng.pareto(1.8, size=n_ord) * 500.0 + 10.0).round(2).tolist()
    ord_prod_sk = [-1 if i % 11 == 0 else int(2000 + (i % 40)) for i in range(n_ord)]

    source_abox = {
        "Z_KNA1": pa.table(
            {
                "K_01": pa.array(cust_ids, type=pa.string()),
                "R_02": pa.array(cust_regions, type=pa.string()),
            }
        ),
        "Z_VBAK": pa.table(
            {
                "V_KEY": pa.array([f"ORD-{5000 + i}" for i in range(n_ord)], type=pa.string()),
                "V_K01": pa.array(ord_cust_fk, type=pa.string()),
                "V_M03": pa.array(ord_channels, type=pa.string()),
                "V_A04": pa.array(ord_accounts, type=pa.string()),
                "V_W05": pa.array(ord_revenues, type=pa.float64()),
                "V_P06": pa.array(ord_prod_sk, type=pa.int64()),
            }
        ),
    }

    # Reference warehouse sample already mapped to canonical names
    rng_ref = np.random.default_rng(999)
    ref_cust_ids = cust_ids[:50]
    target_abox = {
        "Customer": pa.table(
            {
                "customer_id": pa.array(ref_cust_ids, type=pa.string()),
                "region": pa.array([regions[i % len(regions)] for i in range(50)], type=pa.string()),
            }
        ),
        "Order": pa.table(
            {
                "order_id": pa.array([f"REF-ORD-{i}" for i in range(150)], type=pa.string()),
                "ordered_by": pa.array([ref_cust_ids[i % 50] for i in range(150)], type=pa.string()),
                "model": pa.array(["1P" if i % 2 == 0 else "3P" for i in range(150)], type=pa.string()),
                "account": pa.array(
                    ["Amazon Vendor" if i % 2 == 0 else "Amazon Seller" for i in range(150)], type=pa.string()
                ),
                "revenue_usd": pa.array((rng_ref.pareto(1.8, size=150) * 500.0 + 10.0).round(2), type=pa.float64()),
                "product_sk": pa.array(
                    [-1 if i % 10 == 0 else int(2000 + (i % 40)) for i in range(150)], type=pa.int64()
                ),
            }
        ),
    }

    tbox_ttl = """
    @prefix ex: <https://example.org/commerce#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    ex:Customer a rdfs:Class .
    ex:Order a rdfs:Class .

    ex:customer_id a rdfs:Property ;
        rdfs:domain ex:Customer ;
        rdfs:range xsd:string .

    ex:region a rdfs:Property ;
        rdfs:domain ex:Customer ;
        rdfs:range xsd:string ;
        ex:allowedValue "NA", "EMEA", "APAC", "LATAM" .

    ex:order_id a rdfs:Property ;
        rdfs:domain ex:Order ;
        rdfs:range xsd:string .

    ex:ordered_by a rdfs:Property ;
        rdfs:domain ex:Order ;
        rdfs:range ex:Customer .

    ex:model a ex:NonAdditiveDimension ;
        rdfs:domain ex:Order ;
        rdfs:range xsd:string ;
        ex:allowedValue "1P", "3P" .

    ex:account a ex:CanonicalVocabulary ;
        rdfs:domain ex:Order ;
        rdfs:range xsd:string ;
        ex:allowedValue "Amazon Vendor", "Amazon Seller" .

    ex:revenue_usd a rdfs:Property ;
        rdfs:domain ex:Order ;
        rdfs:range xsd:decimal ;
        ex:unit "USD" .

    ex:product_sk a rdfs:Property ;
        rdfs:domain ex:Order ;
        rdfs:range xsd:integer ;
        ex:sentinelValue "-1" .
    """
    return source_abox, target_abox, tbox_ttl


def test_extensional_profile_discovers_cryptic_fk_and_tail_regimes() -> None:
    source_abox, _, _ = _build_cryptic_erp_and_canonical_target()
    prof = jc.extract_extensional_profile(source_abox, name="erp_legacy", seed=42)
    assert set(prof.tables) == {"Z_KNA1", "Z_VBAK"}
    # Name-free FK discovery via Rust score_edge_native must recover Z_VBAK.V_K01 -> Z_KNA1.K_01
    fk_edges = {(fk.from_table, fk.from_column, fk.to_table, fk.to_column) for fk in prof.foreign_keys}
    assert ("Z_VBAK", "V_K01", "Z_KNA1", "K_01") in fk_edges
    # Pure-Rust placeholder & tail regime profiling
    assert "-1" in prof.columns["Z_VBAK.V_P06"].placeholders
    assert prof.columns["Z_VBAK.V_W05"].tail_regime is not None


def test_joint_jcube_olaya_alignment_on_cryptic_erp_with_decision_and_invariant_audit() -> None:
    has_olaya = _with_olaya_on_path()
    source_abox, target_abox, tbox_ttl = _build_cryptic_erp_and_canonical_target()
    tbox = jc.load_tbox(tbox_ttl, fmt="ttl")

    report = jc.align_abox_to_ontology(
        source_abox,
        tbox,
        source_name="erp_legacy",
        target_abox=target_abox,
        method="lexical",
        structural="ppr",
        verify_tbox_invariants=True,
        decision_origins=["row_1p", "row_3p"],
        decision_source_entities=["Z_VBAK.V_M03", "Z_VBAK.V_A04"],
        decision_required=["basis_1p", "basis_3p"],
        seed=42,
    )
    if has_olaya:
        assert report.backend == "jcube+olaya"
        assert report.axioms_verified is True
        # Verify Arrow IPC schema parity directly against O-Laya's decoder
        import olaya.align as oa

        decoded_priors = oa.priors_from_arrow(jc.priors_to_ipc(report.extensional_priors))
        assert len(decoded_priors) == report.extensional_priors.num_rows
        assert "<Alignment>" in report.to_rdf_xml()
    else:
        assert report.backend == "jcube-standalone"
        assert report.axioms_verified is False

    matched = {(c["source_entity"], c["target_entity"]) for c in report.correspondences}
    assert ("Z_KNA1", "Customer") in matched
    assert ("Z_VBAK", "Order") in matched
    assert ("Z_VBAK.V_M03", "model") in matched
    assert ("Z_VBAK.V_A04", "account") in matched
    assert ("Z_VBAK.V_W05", "revenue_usd") in matched
    assert ("Z_VBAK.V_P06", "product_sk") in matched

    # Post-alignment TBox governance verification caught both non-additive 1P/3P and sentinel -1!
    assert "Z_VBAK" in report.invariant_audits
    vbak_audit = report.invariant_audits["Z_VBAK"]
    assert len(vbak_audit["non_additive_guards"]) == 1
    assert len(vbak_audit["sentinel_buckets"]) == 1
    assert report.decision_preserved is True

    # Arrow serialization roundtrip
    out_tbl = report.to_arrow()
    assert out_tbl.num_rows == len(report.correspondences)
    assert len(report.to_arrow_ipc()) > 0


def test_decision_audit_downgrades_colliding_correspondences_to_conflict() -> None:
    corrs: list[dict[str, Any]] = [
        {
            "source_entity": "seg_1p",
            "target_entity": "TotalAmazon",
            "entity_kind": "class",
            "relation": "=",
            "score": 0.90,
            "warrant": "sealed",
            "warrant_glyph": "●",
            "provenance": "lexical",
        },
        {
            "source_entity": "seg_3p",
            "target_entity": "TotalAmazon",
            "entity_kind": "class",
            "relation": "=",
            "score": 0.88,
            "warrant": "sealed",
            "warrant_glyph": "●",
            "provenance": "lexical",
        },
    ]
    summary = jc.audit_alignment_decisions(
        corrs,
        origin_ids=["acct_vendor", "acct_seller"],
        source_entities=["seg_1p", "seg_3p"],
        required_decisions=["margin_1p_policy", "fee_3p_policy"],
    )
    assert summary.finding == "collision"
    assert summary.preserved is False
    assert summary.colliding_target == "TotalAmazon"
    assert summary.witness == {
        "projection": "TotalAmazon",
        "origins": ["acct_vendor", "acct_seller"],
        "required": ["margin_1p_policy", "fee_3p_policy"],
    }


def test_alignment_pipeline_never_loads_torch() -> None:
    probe = (
        "import sys, pyarrow as pa, event_jepa_cube as jc; "
        "ttl = '@prefix ex: <urn:> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . "
        "ex:Order a rdfs:Class . ex:model a ex:NonAdditiveDimension ; rdfs:domain ex:Order ; "
        'ex:allowedValue "1P", "3P" .\'; '
        "abox = {'Z1': pa.table({'C1': ['1P', '3P', '1P', '3P'], 'C2': [1.0, 2.0, 3.0, 40.0]})}; "
        "rep = jc.align_abox_to_ontology(abox, jc.load_tbox(ttl, fmt='ttl'), verify_tbox_invariants=True); "
        "assert rep.to_arrow().num_rows >= 0; "
        "print('torch' in sys.modules)"
    )
    env = dict(os.environ)
    env["JCUBE_REQUIRE_NATIVE"] = "1"
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=env)
    assert proc.stdout.strip().splitlines()[-1] == "False"


def test_large_table_fk_discovery_survives_above_2275_rows_and_shuffling() -> None:
    rng = np.random.default_rng(2026)
    n_parent = 5000
    n_child = 5000
    parent_ids = [f"ENT-{100000 + i}" for i in range(n_parent)]
    # Independently shuffle parent and child so sequential head-2048 truncation would miss >50% of keys
    shuffled_parent = list(parent_ids)
    rng.shuffle(shuffled_parent)
    shuffled_child_fk = list(parent_ids)
    rng.shuffle(shuffled_child_fk)

    abox = {
        "T_PARENT": pa.table(
            {
                "P_KEY": pa.array(shuffled_parent, type=pa.string()),
                "P_FLAG": pa.array([i % 2 for i in range(n_parent)], type=pa.int64()),
            }
        ),
        "T_CHILD": pa.table(
            {
                "C_KEY": pa.array([f"CH-{i}" for i in range(n_child)], type=pa.string()),
                "C_PFK": pa.array(shuffled_child_fk, type=pa.string()),
                "C_VAL": pa.array(rng.normal(100.0, 20.0, size=n_child), type=pa.float64()),
            }
        ),
    }
    prof = jc.extract_extensional_profile(abox, name="large_5k", seed=42)
    assert prof.columns["T_PARENT.P_KEY"].distinct_count == n_parent
    assert prof.columns["T_PARENT.P_FLAG"].placeholders == ()
    fk_edges = {(fk.from_table, fk.from_column, fk.to_table, fk.to_column) for fk in prof.foreign_keys}
    assert ("T_CHILD", "C_PFK", "T_PARENT", "P_KEY") in fk_edges


def test_extensional_profile_handles_negative_zero_and_small_numeric_columns() -> None:
    rng = np.random.default_rng(7)
    abox = {
        "T_EDGE": pa.table(
            {
                "id": pa.array([f"K{i}" for i in range(40)], type=pa.string()),
                "signed_margin": pa.array(rng.normal(-5.0, 15.0, size=40), type=pa.float64()),
                "all_zeros": pa.array([0.0] * 40, type=pa.float64()),
                "binary_flag": pa.array([i % 2 for i in range(40)], type=pa.int64()),
            }
        ),
        "T_TINY": pa.table(
            {
                "id": pa.array([f"S{i}" for i in range(20)], type=pa.string()),
                "small_pos": pa.array([float(i + 1) for i in range(20)], type=pa.float64()),
            }
        ),
    }
    prof = jc.extract_extensional_profile(abox, name="edge_cases", seed=42)
    assert prof.columns["T_EDGE.all_zeros"].tail_regime in (None, "insufficient_tail_sample")
    assert prof.columns["T_EDGE.signed_margin"].tail_regime in (None, "insufficient_tail_sample")
    assert prof.columns["T_TINY.small_pos"].tail_regime is None
    assert prof.columns["T_EDGE.binary_flag"].placeholders == ()
    assert len(prof.columns["T_EDGE.signed_margin"].signature) == 12


def test_align_abox_to_ontology_handles_ttl_file_owl_file_and_disjoint_with(tmp_path: Path) -> None:
    has_olaya = _with_olaya_on_path()
    source_abox, target_abox, base_ttl = _build_cryptic_erp_and_canonical_target()
    ttl_with_disjoint = (
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n" + base_ttl + "\nex:Customer owl:disjointWith ex:Order .\n"
    )
    ttl_path = tmp_path / "commerce.ttl"
    ttl_path.write_text(ttl_with_disjoint, encoding="utf-8")

    # Verify TBoxContract parses owl:disjointWith symmetrically
    parsed_tbox = jc.load_tbox(ttl_path)
    disj_local = {
        k.rsplit("#", 1)[-1]: {v.rsplit("#", 1)[-1] for v in vals} for k, vals in parsed_tbox.disjoint_with.items()
    }
    assert "Order" in disj_local.get("Customer", set())
    assert "Customer" in disj_local.get("Order", set())

    # Passing real .ttl Path directly must preserve both OWL disjointness AND rdfs:Property + TBox governance
    rep_file = jc.align_abox_to_ontology(
        source_abox,
        ttl_path,
        source_name="erp_file",
        target_abox=target_abox,
        method="lexical",
        structural="ppr",
        verify_tbox_invariants=True,
        seed=42,
    )
    matched_file = {(c["source_entity"], c["target_entity"]) for c in rep_file.correspondences}
    assert ("Z_KNA1", "Customer") in matched_file
    assert ("Z_VBAK", "Order") in matched_file
    assert ("Z_VBAK.V_M03", "model") in matched_file
    assert "Z_VBAK" in rep_file.invariant_audits
    if has_olaya:
        assert rep_file.axioms_verified is True

    # Passing inline Turtle text directly also works end-to-end
    rep_inline = jc.align_abox_to_ontology(
        source_abox,
        ttl_with_disjoint,
        source_name="erp_inline",
        target_abox=target_abox,
        method="lexical",
        structural="ppr",
        verify_tbox_invariants=True,
        seed=42,
    )
    assert ("Z_KNA1", "Customer") in {(c["source_entity"], c["target_entity"]) for c in rep_inline.correspondences}

    # Passing a real .owl file loads via O-Laya OWLParser when verify_tbox_invariants=False
    # and fails loudly when verify_tbox_invariants=True
    cmt_owl = _OLAYA_SRC.parent / "tests" / "fixtures" / "oaei" / "ontologies" / "cmt.owl"
    if has_olaya and cmt_owl.is_file():
        small_abox = {"T1": pa.table({"C1": ["Alice", "Bob", "Carol"]})}
        rep_owl = jc.align_abox_to_ontology(
            small_abox,
            cmt_owl,
            method="lexical",
            structural="none",
            verify_tbox_invariants=False,
        )
        assert rep_owl.backend == "jcube+olaya"
        with pytest.raises(ValueError, match="verify_tbox_invariants=True"):
            jc.align_abox_to_ontology(small_abox, cmt_owl, verify_tbox_invariants=True)


def test_align_abox_to_abox_and_dotted_table_certification() -> None:
    _with_olaya_on_path()
    source_abox, target_abox, base_ttl = _build_cryptic_erp_and_canonical_target()
    rep = jc.align_abox_to_abox(source_abox, target_abox, method="lexical", structural="ppr", seed=42)
    matched = {(c["source_entity"], c["target_entity"]) for c in rep.correspondences}
    assert ("Z_KNA1", "Customer") in matched
    assert ("Z_VBAK", "Order") in matched

    # Dotted Unity Catalog table names must split cleanly in certify_aligned_abox
    tbox = jc.load_tbox(base_ttl, fmt="ttl")
    dotted_abox = {"prod.erp.Z_VBAK": source_abox["Z_VBAK"]}
    dotted_corrs = [
        {"source_entity": "prod.erp.Z_VBAK", "target_entity": "Order", "entity_kind": "class", "relation": "="},
        {
            "source_entity": "prod.erp.Z_VBAK.V_M03",
            "target_entity": "model",
            "entity_kind": "property",
            "relation": "=",
        },
        {
            "source_entity": "prod.erp.Z_VBAK.V_P06",
            "target_entity": "product_sk",
            "entity_kind": "property",
            "relation": "=",
        },
    ]
    audits = jc.certify_aligned_abox(dotted_abox, tbox, dotted_corrs)
    assert "prod.erp.Z_VBAK" in audits
    assert len(audits["prod.erp.Z_VBAK"]["non_additive_guards"]) == 1
    assert len(audits["prod.erp.Z_VBAK"]["sentinel_buckets"]) == 1


def test_decision_audit_multi_collision_neq_exclusion_and_rust_python_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    corrs: list[dict[str, Any]] = [
        {
            "source_entity": "a1",
            "target_entity": "TargetA",
            "entity_kind": "class",
            "relation": "=",
            "score": 0.9,
            "warrant": "sealed",
            "warrant_glyph": "●",
            "provenance": "lexical",
        },
        {
            "source_entity": "a2",
            "target_entity": "TargetA",
            "entity_kind": "class",
            "relation": "=",
            "score": 0.85,
            "warrant": "sealed",
            "warrant_glyph": "●",
            "provenance": "lexical",
        },
        {
            "source_entity": "b1",
            "target_entity": "TargetB",
            "entity_kind": "class",
            "relation": "=",
            "score": 0.9,
            "warrant": "sealed",
            "warrant_glyph": "●",
            "provenance": "lexical",
        },
        {
            "source_entity": "b2",
            "target_entity": "TargetB",
            "entity_kind": "class",
            "relation": "=",
            "score": 0.85,
            "warrant": "sealed",
            "warrant_glyph": "●",
            "provenance": "lexical",
        },
        # Disjointness ("!=") must NOT project c1 onto TargetA
        {
            "source_entity": "c1",
            "target_entity": "TargetA",
            "entity_kind": "class",
            "relation": "!=",
            "score": 0.95,
            "warrant": "sealed",
            "warrant_glyph": "●",
            "provenance": "lexical",
        },
    ]
    summary = jc.audit_alignment_decisions(
        corrs,
        origin_ids=["o1", "o2", "o3", "o4", "o5"],
        source_entities=["a1", "a2", "b1", "b2", "c1"],
        required_decisions=["r1", "r2", "r3", "r4", "r5"],
    )
    assert summary.finding == "collision"
    assert set(summary.colliding_targets) == {"TargetA", "TargetB"}
    assert len(summary.all_witnesses) == 2

    downgraded = jc.alignment._apply_decision_audit_to_correspondences(corrs, summary)
    for item in downgraded:
        if item["relation"] == "!=":
            # Disjointness constraints do not project origins and must remain untouched
            assert item["warrant"] == "sealed"
        elif item["target_entity"] in {"TargetA", "TargetB"}:
            assert item["warrant"] == "conflict"

    # Conflicting required decisions for the same origin must raise ValueError in BOTH Rust and Python fallback
    with pytest.raises(ValueError):
        jc.audit_alignment_decisions(
            corrs[:2],
            origin_ids=["same_origin", "same_origin"],
            source_entities=["a1", "a1"],
            required_decisions=["r1", "r2"],
        )
    monkeypatch.setenv("JCUBE_NO_RUST", "1")
    monkeypatch.delenv("JCUBE_REQUIRE_NATIVE", raising=False)
    with pytest.raises(ValueError):
        jc.audit_alignment_decisions(
            corrs[:2],
            origin_ids=["same_origin", "same_origin"],
            source_entities=["a1", "a1"],
            required_decisions=["r1", "r2"],
        )

    # Partial decision_* arguments to align_abox_to_ontology must raise ValueError
    monkeypatch.delenv("JCUBE_NO_RUST", raising=False)
    monkeypatch.setenv("JCUBE_REQUIRE_NATIVE", "1")
    abox = {"T1": pa.table({"C1": ["x", "y"]})}
    ttl = "@prefix ex: <urn:> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . ex:T1 a rdfs:Class ."
    with pytest.raises(ValueError, match="decision_origins"):
        jc.align_abox_to_ontology(abox, jc.load_tbox(ttl, fmt="ttl"), decision_origins=["o1"])


def test_relation_encode_native_rejects_negative_overflow_and_bool_anchors() -> None:
    obs = pa.table(
        {
            "anchor": pa.array([1], type=pa.uint64()),
            "path": pa.array([10], type=pa.uint64()),
            "value": pa.array([100], type=pa.uint64()),
        }
    )
    for bad in ([-1], [1 << 64], [True]):
        with pytest.raises(ValueError, match=r"2\^64 - 1"):
            jc.relation_encode_native(bad, [1], obs)
        with pytest.raises(ValueError, match=r"2\^64 - 1"):
            jc.relation_encode_native([1], bad, obs)


def test_joint_report_arrow_wire_preserves_axioms_verified_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    has_olaya = _with_olaya_on_path()
    source_abox, target_abox, base_ttl = _build_cryptic_erp_and_canonical_target()
    tbox = jc.load_tbox(base_ttl, fmt="ttl")

    if has_olaya:
        import olaya.align as oa

        rep_verified = jc.align_abox_to_ontology(
            source_abox,
            tbox,
            target_abox=target_abox,
            method="lexical",
            structural="ppr",
            coherence="merged_owl2rl",
            seed=42,
        )
        assert rep_verified.axioms_verified is True
        decoded_ok = oa.AlignmentResult.from_arrow(rep_verified.to_arrow_ipc())
        assert decoded_ok.axioms_verified is True

    # Always test jcube-standalone fail-closed semantics (including on CI without olaya installed)
    monkeypatch.setattr(jc.alignment, "_try_import_olaya_align", lambda: None)
    rep_standalone = jc.align_abox_to_ontology(
        source_abox,
        tbox,
        target_abox=target_abox,
        seed=42,
    )
    assert rep_standalone.backend == "jcube-standalone"
    assert rep_standalone.axioms_verified is False
    meta = rep_standalone.to_arrow().schema.metadata or {}
    assert meta.get(b"jcube.axioms_verified") == b"false"
    assert meta.get(b"olaya.axioms_verified") == b"false"
    if has_olaya:
        import olaya.align as oa

        decoded_standalone = oa.AlignmentResult.from_arrow(rep_standalone.to_arrow_ipc())
        assert decoded_standalone.axioms_verified is False


def test_signature_similarity_omits_zero_padded_tail_slots_when_tail_unavailable() -> None:
    # Two unrelated signed/small numeric columns with sig[6] == 0.0 (tail_ok=False) and wildly different
    # slog_min/slog_max/slog_mean must not get a free ~38.5% similarity boost from zero-padded tail slots 6..11.
    sig_a = (0.0, 0.05, 1.0, -5.0, -1.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_b = (0.8, 0.99, 1.0, 8.0, 12.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sim = jc.alignment._signature_similarity(sig_a, sig_b)
    assert sim < 0.35


def test_table_per_type_inheritance_vs_one_to_one_association_and_na_region_safety() -> None:
    ids = [f"ID-{i}" for i in range(40)]
    abox = {
        "Order": pa.table({"order_id": pa.array(ids, type=pa.string())}),
        # Clean Table-Per-Type subclass: sole non-null shared PK -> SHOULD infer rdfs:subClassOf Order
        "WholesaleOrder": pa.table(
            {
                "order_id": pa.array(ids[:20], type=pa.string()),
                "discount_band": pa.array(["A" if i % 2 == 0 else "B" for i in range(20)], type=pa.string()),
            }
        ),
        # Separate-PK 1:1 association: has its own PK (invoice_id) -> must NOT infer rdfs:subClassOf Order
        "Invoice": pa.table(
            {
                "invoice_id": pa.array([f"INV-{i}" for i in range(40)], type=pa.string()),
                "order_fk": pa.array(ids, type=pa.string()),
                # "NA" (North America) must NOT be falsely stripped as a placeholder; "N/A" must be stripped
                "region": pa.array(["NA", "EMEA", "APAC", "LATAM"] * 10, type=pa.string()),
                "notes_fk": pa.array(["N/A" if i % 5 == 0 else f"N-{i}" for i in range(40)], type=pa.string()),
            }
        ),
    }
    prof = jc.extract_extensional_profile(abox, name="tpt_vs_assoc", seed=42)
    tbox_dict = prof.to_candidate_tbox_dict()
    parents_by_cls = {c["curie"]: c["parents"] for c in tbox_dict["concepts"]}
    assert parents_by_cls["WholesaleOrder"] == ["Order"]
    assert parents_by_cls["Order"] == []
    assert parents_by_cls["Invoice"] == []
    assert prof.columns["Invoice.region"].distinct_count == 4
    assert prof.columns["Invoice.region"].placeholders == ()
    assert "N/A" in prof.columns["Invoice.notes_fk"].placeholders


def test_report_and_profile_ergonomics_summary_filter_save_and_standalone_rdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    source_abox, target_abox, base_ttl = _build_cryptic_erp_and_canonical_target()
    tbox = jc.load_tbox(base_ttl, fmt="ttl")

    # Force standalone mode to verify pure-stdlib RDF/XML export and ergonomics work without olaya
    monkeypatch.setattr(jc.alignment, "_try_import_olaya_align", lambda: None)
    rep = jc.align_abox_to_ontology(source_abox, tbox, target_abox=target_abox, seed=42)
    assert rep.backend == "jcube-standalone"
    assert "ExtensionalProfile(" in rep.source_profile.summary()
    assert "JCube JointAlignmentReport (olaya-align-v1)" in rep.summary(max_rows=5)
    assert sum(rep.warrant_summary.values()) == len(rep.correspondences)
    assert len(rep.filter(entity_kind="class")) >= 1
    assert json.loads(rep.to_json())["backend"] == "jcube-standalone"
    assert rep.to_tsv().splitlines()[0].startswith("source_entity\trelation\ttarget_entity")
    import xml.etree.ElementTree as ET

    rdf = rep.to_rdf_xml()
    assert "<Alignment>" in rdf and "<Cell>" in rdf
    ET.fromstring(rdf)

    # Verify XML attribute escaping has zero double-escaping on special characters (& and ")
    rep_special = jc.JointAlignmentReport(
        backend="jcube-standalone",
        source_name="R&D_ERP",
        target_name="Target",
        correspondences=[
            {
                "source_entity": 'R&D."Table"',
                "target_entity": "urn:example:Order",
                "entity_kind": "class",
                "relation": "=",
                "score": 0.9,
                "warrant": "open",
            }
        ],
        dropped_incoherent=[],
        extensional_priors=rep.extensional_priors,
        source_profile=rep.source_profile,
        axioms_verified=False,
    )
    special_rdf = rep_special.to_rdf_xml()
    assert "&amp;amp;" not in special_rdf
    root = ET.fromstring(special_rdf)
    e1_uri = root.find(".//{http://knowledgeweb.semanticweb.org/heterogeneity/alignment#}entity1")
    e2_uri = root.find(".//{http://knowledgeweb.semanticweb.org/heterogeneity/alignment#}entity2")
    assert e1_uri is not None and e1_uri.attrib["{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"] == (
        'urn:jcube:R&D_ERP#R&D."Table"'
    )
    assert e2_uri is not None and e2_uri.attrib["{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"] == (
        "urn:example:Order"
    )

    for ext in (".json", ".tsv", ".rdf", ".arrow"):
        out_p = rep.save(tmp_path / f"joint{ext}")
        assert out_p.is_file() and out_p.stat().st_size > 0
    bad_dir = tmp_path / "never_created"
    with pytest.raises(ValueError, match="Unsupported alignment output extension"):
        rep.save(bad_dir / "joint.csv")
    assert not bad_dir.exists()


def test_merge_tbox_normalizes_snake_case_curies_without_duplicates() -> None:
    has_olaya = _with_olaya_on_path()
    ttl = """
    @prefix ex: <https://example.org/erp#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    ex:Sales_Order a owl:Class .
    ex:Customer_Account a owl:Class .
    ex:revenue_usd a owl:DatatypeProperty ; rdfs:domain ex:Sales_Order ; rdfs:range xsd:decimal .
    ex:product_sk a rdfs:Property ; rdfs:domain ex:Sales_Order ; rdfs:range xsd:integer ; ex:sentinelValue "-1" .
    """
    tbox = jc.load_tbox(ttl, fmt="ttl")

    if has_olaya:
        from olaya.ontology import Concept, ObjectProperty, Ontology

        # Simulate olaya.ontology_io.load_ontology(..., curie_style="local") which turns first '_' into ':'
        parsed = Ontology(name="erp")
        parsed.add_concept(
            Concept(
                curie="Sales:Order",
                label="Sales Order",
                disjoint_with={"Customer:Account"},
                metadata={"iri": "https://example.org/erp#Sales_Order"},
            )
        )
        parsed.add_concept(
            Concept(
                curie="Customer:Account",
                label="Customer Account",
                disjoint_with={"Sales:Order"},
                metadata={"iri": "https://example.org/erp#Customer_Account"},
            )
        )
        parsed.add_property(
            ObjectProperty(
                curie="revenue:usd",
                label="Revenue USD",
                domains={"Sales:Order"},
                metadata={"iri": "https://example.org/erp#revenue_usd", "kind": "datatype"},
            )
        )
        merged = jc.alignment._merge_tbox_into_olaya_ontology(tbox, parsed)
        assert "Sales_Order" in merged.concepts and "Sales:Order" not in merged.concepts
        assert "Customer_Account" in merged.concepts and "Customer:Account" not in merged.concepts
        assert "Customer_Account" in merged.concepts["Sales_Order"].disjoint_with
        assert merged.concepts["Sales_Order"].label == "Sales Order"
        assert "revenue_usd" in merged.properties and "revenue:usd" not in merged.properties
        assert "Sales_Order" in merged.properties["revenue_usd"].domains
        assert "product_sk" in merged.properties

    # certify_aligned_abox also resolves colon-mangled target CURIEs like "product:sk" -> "product_sk"
    abox = {"Z_ORD": pa.table({"P_COL": pa.array([-1, 100, 101], type=pa.int64())})}
    corrs = [
        {"source_entity": "Z_ORD.P_COL", "target_entity": "product:sk", "entity_kind": "property", "relation": "="}
    ]
    audits = jc.certify_aligned_abox(abox, tbox, corrs)
    assert len(audits["Z_ORD"]["sentinel_buckets"]) == 1


def test_empty_zero_row_table_does_not_crash_gw_or_alignment() -> None:
    _with_olaya_on_path()
    src_abox = {
        "T_EMPTY": pa.table({"e1": pa.array([], type=pa.string()), "e2": pa.array([], type=pa.float64())}),
        "T_POP": pa.table(
            {
                "k": pa.array([f"K{i}" for i in range(40)], type=pa.string()),
                "v": pa.array([float(i + 1) for i in range(40)], type=pa.float64()),
                "cat": pa.array(["A", "B"] * 20, type=pa.string()),
            }
        ),
    }
    tgt_abox = {
        "EmptyRef": pa.table({"e1": pa.array([], type=pa.string()), "e2": pa.array([], type=pa.float64())}),
        "PopRef": pa.table(
            {
                "key_id": pa.array([f"K{i}" for i in range(40)], type=pa.string()),
                "amount": pa.array([float(i + 1) for i in range(40)], type=pa.float64()),
                "category": pa.array(["A", "B"] * 20, type=pa.string()),
            }
        ),
    }
    prof = jc.extract_extensional_profile(src_abox, name="with_empty")
    assert len(prof.columns["T_EMPTY.e1"].signature) == 12
    assert len(prof.columns["T_EMPTY.e2"].signature) == 12
    rep = jc.align_abox_to_abox(src_abox, tgt_abox, method="lexical", structural="ppr", use_gw=True, seed=42)
    assert len(rep.correspondences) >= 1


def test_nquads_file_target_falls_back_cleanly_even_with_olaya_installed(tmp_path: Path) -> None:
    _with_olaya_on_path()
    rdf_type = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
    rdfs_class = "<http://www.w3.org/2000/01/rdf-schema#Class>"
    rdfs_domain = "<http://www.w3.org/2000/01/rdf-schema#domain>"
    nq_content = "\n".join(
        [
            f"<https://example.org/c#Order> {rdf_type} {rdfs_class} .",
            f"<https://example.org/c#model> {rdf_type} <https://example.org/c#NonAdditiveDimension> .",
            f"<https://example.org/c#model> {rdfs_domain} <https://example.org/c#Order> .",
            '<https://example.org/c#model> <https://example.org/c#allowedValue> "1P" .',
            '<https://example.org/c#model> <https://example.org/c#allowedValue> "3P" .',
        ]
    )
    nq_path = tmp_path / "commerce.nq"
    nq_path.write_text(nq_content + "\n", encoding="utf-8")
    abox = {"Z_ORD": pa.table({"C_MOD": pa.array(["1P", "3P", "1P", "3P"], type=pa.string())})}
    rep = jc.align_abox_to_ontology(
        abox,
        nq_path,
        method="lexical",
        structural="none",
        verify_tbox_invariants=True,
        seed=42,
    )
    assert ("Z_ORD.C_MOD", "model") in {(c["source_entity"], c["target_entity"]) for c in rep.correspondences}
    assert len(rep.invariant_audits["Z_ORD"]["non_additive_guards"]) == 1


def test_object_properties_with_substring_class_ranges_or_no_range_align_to_fks() -> None:
    ttl = """
    @prefix ex: <https://example.org/domain#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

    ex:Order a owl:Class .
    ex:Account a owl:Class .
    ex:Point a owl:Class .
    ex:belongsToAccount a owl:ObjectProperty ; rdfs:domain ex:Order ; rdfs:range ex:Account .
    ex:assignedPoint a owl:ObjectProperty ; rdfs:domain ex:Order ; rdfs:range ex:Point .
    ex:partOf a owl:ObjectProperty ; rdfs:domain ex:Order .
    """
    tbox = jc.load_tbox(ttl, fmt="ttl")
    _, props = jc.alignment._tbox_property_descriptors(tbox)
    for pname in ("belongsToAccount", "assignedPoint", "partOf"):
        assert props[pname]["kind"] == "object"
        assert props[pname]["dtype_family"] is None

    # String FK column ("ACC-...") must produce priors to Account/Point/rangeless object properties without target_abox
    ids = [f"ACC-{i}" for i in range(25)]
    src_abox = {
        "T_PARENT": pa.table({"P_ID": pa.array(ids, type=pa.string())}),
        "T_CHILD": pa.table(
            {
                "C_ID": pa.array([f"ORD-{i}" for i in range(50)], type=pa.string()),
                "C_FK": pa.array([ids[i % 25] for i in range(50)], type=pa.string()),
            }
        ),
    }
    prof = jc.extract_extensional_profile(src_abox, name="fk_obj_props")
    priors = jc.build_extensional_priors_to_tbox(prof, tbox, target_abox=None)
    matched_targets = {row["target_entity"] for row in priors.to_pylist() if row["source_entity"] == "T_CHILD.C_FK"}
    assert {"belongsToAccount", "assignedPoint", "partOf"}.issubset(matched_targets)


def test_windowed_bottom_k_sketch_preserves_subsumption_above_2048_rows() -> None:
    # Source has 1,000 IDs (100% strict subset of Target's 10,000 IDs, exceeding _MAX_VALUE_SKETCH=2048)
    src_ids = [f"ITEM-{i}" for i in range(1000)]
    tgt_ids = [f"ITEM-{i}" for i in range(10000)]
    src_abox = {"SubItems": pa.table({"code": pa.array(src_ids, type=pa.string())})}
    tgt_abox = {"AllItems": pa.table({"item_code": pa.array(tgt_ids, type=pa.string())})}
    ttl = """
    @prefix ex: <urn:test:> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
    ex:AllItems a rdfs:Class .
    ex:item_code a rdfs:Property ; rdfs:domain ex:AllItems ; rdfs:range xsd:string .
    """
    src_prof = jc.extract_extensional_profile(src_abox, name="sub")
    tgt_prof = jc.extract_extensional_profile(tgt_abox, name="all")
    assert tgt_prof.columns["AllItems.item_code"].sketch_hash_bound is not None

    priors = jc.build_extensional_priors_to_tbox(src_prof, jc.load_tbox(ttl, fmt="ttl"), target_abox=tgt_prof)
    rows = [
        r for r in priors.to_pylist() if r["source_entity"] == "SubItems.code" and r["target_entity"] == "item_code"
    ]
    assert len(rows) == 1
    assert rows[0]["value_containment"] == pytest.approx(1.0, abs=1e-6)
    assert rows[0]["relation"] == "<"


def test_self_ref_fk_detects_cycle_with_earlier_unique_column_and_no_rust_null_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # email (col 0) is unique, emp_id (col 1) is self-referenced by manager_id (col 2) with a 2-cycle E1 <-> E2
    abox = {
        "employees": pa.table(
            {
                "email": pa.array(["a@x.io", "b@x.io", "c@x.io", "d@x.io"], type=pa.string()),
                "emp_id": pa.array(["E1", "E2", "E3", "E4"], type=pa.string()),
                "manager_id": pa.array(["E2", "E1", "E1", "E3"], type=pa.string()),
            }
        )
    }
    prof = jc.extract_extensional_profile(abox, name="org_cycle")
    self_fks = [fk for fk in prof.foreign_keys if fk.from_column == "manager_id" and fk.to_column == "emp_id"]
    assert len(self_fks) == 1
    assert self_fks[0].is_self_ref is True
    assert self_fks[0].cycle_depth >= 1

    # In JCUBE_NO_RUST=1 fallback, a target column containing nulls must NOT qualify as a unique FK target
    monkeypatch.setenv("JCUBE_NO_RUST", "1")
    monkeypatch.delenv("JCUBE_REQUIRE_NATIVE", raising=False)
    nullable_abox = {
        "Parent": pa.table(
            {"p_id": pa.array(["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", None], pa.string())}
        ),
        "Child": pa.table({"c_fk": pa.array(["P1", "P2", "P3", "P4"], pa.string())}),
    }
    prof_py = jc.extract_extensional_profile(nullable_abox, name="no_rust_null")
    assert prof_py.foreign_keys == []


def test_certify_aligned_abox_reserves_mapped_names_and_avoids_duplicate_columns() -> None:
    ttl = """
    @prefix ex: <urn:cert:> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
    ex:Order a rdfs:Class .
    ex:model a ex:NonAdditiveDimension ; rdfs:domain ex:Order ; rdfs:range xsd:string ; ex:allowedValue "1P", "3P" .
    ex:a a rdfs:Property ; rdfs:domain ex:Order ; rdfs:range xsd:string .
    """
    tbox = jc.load_tbox(ttl, fmt="ttl")

    # Trigger (a): unmapped "model" precedes aligned "V_M03 -> model"; V_M03 MUST claim "model" and trigger guard
    abox_a = {
        "T1": pa.table(
            {
                "model": pa.array(["1P", "1P", "1P"], type=pa.string()),
                "V_M03": pa.array(["1P", "3P", "1P"], type=pa.string()),
            }
        )
    }
    corrs_a = [
        {
            "source_entity": "T1.V_M03",
            "target_entity": "model",
            "entity_kind": "property",
            "relation": "=",
            "score": 0.9,
        }
    ]
    audits_a = jc.certify_aligned_abox(abox_a, tbox, corrs_a)
    assert len(audits_a["T1"]["non_additive_guards"]) == 1

    # Trigger (b): collision with existing "a__b" column must never create duplicate Arrow column names
    abox_b = {
        "T2": pa.table(
            {
                "c0": pa.array(["x", "y"], type=pa.string()),
                "a__b": pa.array(["m", "n"], type=pa.string()),
                "b": pa.array(["p", "q"], type=pa.string()),
            }
        )
    }
    corrs_b = [
        {"source_entity": "T2.c0", "target_entity": "a", "entity_kind": "property", "relation": "=", "score": 0.95},
        {"source_entity": "T2.b", "target_entity": "a", "entity_kind": "property", "relation": "=", "score": 0.80},
    ]
    audits_b = jc.certify_aligned_abox(abox_b, tbox, corrs_b)
    assert "T2" in audits_b


def test_target_column_priority_binding_xsd_datatypes_case_sketch_and_object_dtype_filter() -> None:
    # Bug 8: xsd:gYear, xsd:gYearMonth, xsd:anyURI must map cleanly despite CamelCase tokenization
    assert jc.alignment._range_dtype_family(["http://www.w3.org/2001/XMLSchema#gYear"]) == "temporal"
    assert jc.alignment._range_dtype_family(["http://www.w3.org/2001/XMLSchema#gYearMonth"]) == "temporal"
    assert jc.alignment._range_dtype_family(["http://www.w3.org/2001/XMLSchema#anyURI"]) == "string"

    # Bug 6 & Bug 7: Account.status (alphabetically earlier) must NOT steal status (domain Order) from Order.status;
    # and a float source column must NOT emit a prior against a string FK object property in target_abox.
    ttl = """
    @prefix ex: <urn:prio:> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
    ex:Account a owl:Class .
    ex:Order a owl:Class .
    ex:status a owl:DatatypeProperty ; rdfs:domain ex:Order ; rdfs:range xsd:string .
    ex:orderedBy a owl:ObjectProperty ; rdfs:domain ex:Order ; rdfs:range ex:Account .
    """
    tbox = jc.load_tbox(ttl, fmt="ttl")
    tgt_abox = {
        "Account": pa.table(
            {
                "account_id": pa.array([f"ACC-{i}" for i in range(20)], type=pa.string()),
                "status": pa.array(["ACTIVE", "CLOSED"] * 10, type=pa.string()),
            }
        ),
        "Order": pa.table(
            {
                "status": pa.array(["PAID", "PENDING"] * 10, type=pa.string()),
                "orderedBy": pa.array([f"ACC-{i}" for i in range(20)], type=pa.string()),
            }
        ),
    }
    src_abox = {
        "Z_ORD": pa.table(
            {
                "S_COL": pa.array(["PAID", "PENDING"] * 10, type=pa.string()),
                "F_COL": pa.array([float(i) + 0.5 for i in range(20)], type=pa.float64()),
            }
        )
    }
    src_prof = jc.extract_extensional_profile(src_abox, name="src_prio")
    priors = jc.build_extensional_priors_to_tbox(src_prof, tbox, target_abox=tgt_abox)
    rows = priors.to_pylist()
    status_rows = [r for r in rows if r["source_entity"] == "Z_ORD.S_COL" and r["target_entity"] == "status"]
    assert len(status_rows) == 1 and status_rows[0]["value_containment"] == pytest.approx(1.0)
    # Float column must be filtered out against string-backed orderedBy object property (dtype_sim == 0.0)
    bad_obj_rows = [r for r in rows if r["source_entity"] == "Z_ORD.F_COL" and r["target_entity"] == "orderedBy"]
    assert bad_obj_rows == []

    # Bug 10: Case-insensitive bottom-k sketch keeps containment=1.0 across >2048 distinct mixed-case keys
    src_case = jc.extract_extensional_profile(
        {"Sub": pa.table({"k": pa.array([f"cust-{i:05d}" for i in range(1000)], type=pa.string())})},
        name="sub_case",
    )
    tgt_case = jc.extract_extensional_profile(
        {"All": pa.table({"cust_key": pa.array([f"CUST-{i:05d}" for i in range(6000)], type=pa.string())})},
        name="all_case",
    )
    tbox_case = jc.load_tbox(
        "@prefix ex: <urn:c:> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . "
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> . "
        "ex:All a rdfs:Class . ex:cust_key a rdfs:Property ; rdfs:domain ex:All ; rdfs:range xsd:string .",
        fmt="ttl",
    )
    case_priors = jc.build_extensional_priors_to_tbox(src_case, tbox_case, target_abox=tgt_case).to_pylist()
    case_rows = [r for r in case_priors if r["source_entity"] == "Sub.k" and r["target_entity"] == "cust_key"]
    assert len(case_rows) == 1
    assert case_rows[0]["value_containment"] == pytest.approx(1.0, abs=1e-6)
    assert case_rows[0]["relation"] == "<"


def test_dictionary_encoded_fks_mutual_pk_acyclic_tbox_and_multi_ns_dedup() -> None:
    # 1. Dictionary-encoded string & integer keys/FKs recover 100% of FKs in native Rust mode
    dict_abox = {
        "Customers": pa.table(
            {
                "cust_id": pa.array([f"C-{i:03d}" for i in range(40)], type=pa.string()).dictionary_encode(),
                "tier_code": pa.array([i % 4 for i in range(40)], type=pa.int64()).dictionary_encode(),
            }
        ),
        "Orders": pa.table(
            {
                "order_id": pa.array(list(range(1000, 1080)), type=pa.int64()).dictionary_encode(),
                "cust_ref": pa.array([f"C-{i % 40:03d}" for i in range(80)], type=pa.string()).dictionary_encode(),
            }
        ),
    }
    dict_prof = jc.extract_extensional_profile(dict_abox, name="dict_erp", seed=42)
    fk_pairs = {(fk.from_table, fk.from_column, fk.to_table, fk.to_column) for fk in dict_prof.foreign_keys}
    assert ("Orders", "cust_ref", "Customers", "cust_id") in fk_pairs

    # 2. Equal-size & near-equal-size independent tables with auto-increment integer PKs 1..N must NOT
    #    emit cyclic rdfs:subClassOf axioms or drop valid alignments under merged OWL 2 RL disjointness.
    for n_cust, n_prod in ((60, 60), (57, 60)):
        seq_abox = {
            "Customer": pa.table(
                {
                    "id": pa.array(list(range(1, n_cust + 1)), type=pa.int64()),
                    "region": pa.array(["NA", "EMEA", "APAC"] * (n_cust // 3), type=pa.string()),
                }
            ),
            "Product": pa.table(
                {
                    "id": pa.array(list(range(1, n_prod + 1)), type=pa.int64()),
                    "category": pa.array(["Books", "Hardware", "Audio"] * (n_prod // 3), type=pa.string()),
                }
            ),
        }
        seq_prof = jc.extract_extensional_profile(seq_abox, name=f"seq_{n_cust}_{n_prod}", seed=42)
        tbox_dict = seq_prof.to_candidate_tbox_dict()
        parents = {c["curie"]: c["parents"] for c in tbox_dict["concepts"]}
        assert parents["Customer"] == []
        assert parents["Product"] == []
        prop_kinds = {p["curie"]: p["metadata"]["kind"] for p in tbox_dict["properties"]}
        assert prop_kinds["Customer.id"] == "datatype"
        assert prop_kinds["Product.id"] == "datatype"

    disjoint_ttl = """
    @prefix ex: <urn:shop:> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    ex:Customer a owl:Class ; owl:disjointWith ex:Product .
    ex:Product a owl:Class .
    ex:region a owl:DatatypeProperty ; rdfs:domain ex:Customer ; rdfs:range xsd:string .
    ex:category a owl:DatatypeProperty ; rdfs:domain ex:Product ; rdfs:range xsd:string .
    """
    equal_abox = {
        "Customer": pa.table(
            {
                "id": pa.array(list(range(1, 61)), type=pa.int64()),
                "region": pa.array(["NA", "EMEA", "APAC"] * 20, type=pa.string()),
            }
        ),
        "Product": pa.table(
            {
                "id": pa.array(list(range(1, 61)), type=pa.int64()),
                "category": pa.array(["Books", "Hardware", "Audio"] * 20, type=pa.string()),
            }
        ),
    }
    rep = jc.align_abox_to_ontology(
        equal_abox,
        jc.load_tbox(disjoint_ttl, fmt="ttl"),
        target_abox=equal_abox,
        seed=42,
    )
    cls_pairs = {(c["source_entity"], c["target_entity"]) for c in rep.correspondences if c["entity_kind"] == "class"}
    assert ("Customer", "Customer") in cls_pairs
    assert ("Product", "Product") in cls_pairs
    assert rep.dropped_incoherent == []

    # 3. Duplicate local class names across namespaces in TBoxContract are deduplicated cleanly
    multi_ns_ttl = """
    @prefix ns1: <urn:ns1#> .
    @prefix ns2: <urn:ns2#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    ns1:Order a owl:Class ; rdfs:subClassOf ns2:Order .
    ns2:Order a owl:Class .
    ns1:amount a owl:DatatypeProperty ; rdfs:domain ns1:Order ; rdfs:domain ns2:Order ; rdfs:range xsd:double .
    """
    tbox_multi = jc.load_tbox(multi_ns_ttl, fmt="ttl")
    classes, props = jc.alignment._tbox_property_descriptors(tbox_multi)
    assert classes == ["Order"]
    assert props["amount"]["domains"] == ["Order"]
    olaya_dict = jc.alignment._tbox_contract_to_olaya_dict(tbox_multi)
    assert [c["curie"] for c in olaya_dict["concepts"]] == ["Order"]
    assert olaya_dict["concepts"][0]["parents"] == []
    src_multi = jc.extract_extensional_profile(
        {"Orders": pa.table({"amount": pa.array([float(i + 1) for i in range(40)], type=pa.float64())})},
        name="src_multi",
    )
    priors_multi = jc.build_extensional_priors_to_tbox(src_multi, tbox_multi).to_pylist()
    cls_priors = [r for r in priors_multi if r["entity_kind"] == "class"]
    assert len(cls_priors) == len({(r["source_entity"], r["target_entity"], r["relation"]) for r in cls_priors})
