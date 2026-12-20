#!/usr/bin/env python3
"""Reproducible, zero-leakage benchmark for the JCube + O-Laya ontology alignment stack.

Evaluates five independent tracks:
  1. Blind Cryptic Enterprise ERP <-> Canonical Commerce OWL TBox (3 seeds, 4 tables, 21 gold mappings)
  1b. Mixed Migration (21 cryptic ERP ABox mappings + 7 TBox-only logistics mappings)
  1c. Hard 5,000-Row Stress ERP (shuffled 5k rows, disjoint random IDs, distractor unmapped columns,
      signed negative margins, and 0/1 binary flags)
  2. Subsumption (<) & Many-to-One (n:1) Schema Alignment (equivalences + specializations)
  3. Adversarial Coherence & Decision-Erasure Traps (5 traps: 3-hop OWL 2 RL, disjoint n:1,
     Rust DecisionAudit collision without TBox disjointness, disjoint-rival Abbreviatio warrant,
     and total-recoding RelationEncoder alignment)
  4. Official OAEI Conference Track (ra1, all 21 real OntoFarm pairs) via O-Laya's public
     `olaya.align_ontologies` API (lexical, PPR, default threshold=0.45 vs 0.50, and offline Rust
     NativeEncoder hybrid), including merged-TBox OWL 2 RL repair and Sealed vs Open precision.

Usage:
    JCUBE_REQUIRE_NATIVE=1 .venv/bin/python scripts/benchmark_joint_alignment.py
"""

from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

import event_jepa_cube as jc

ROOT = Path(__file__).resolve().parents[1]
OLAYA_ROOT = ROOT.parent / "olaya"
if (OLAYA_ROOT / "src").is_dir() and str(OLAYA_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(OLAYA_ROOT / "src"))

import olaya.align as oa  # noqa: E402
from olaya.abbreviatio import SemiopticMark  # noqa: E402
from olaya.benchmarks.oaei import (  # noqa: E402
    CONFERENCE_PAIRS,
    PRF,
    OAEIAlignment,
    OAEIAlignmentParser,
    OWLParser,
    evaluate_alignment,
)
from olaya.ontology import Concept, ObjectProperty, Ontology  # noqa: E402


def _prf(pred: set[tuple[str, str, str]], gold: set[tuple[str, str, str]]) -> dict[str, Any]:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


# ---------------------------------------------------------------------------
# Track 1: Blind Cryptic Enterprise ERP <-> Canonical Commerce OWL TBox
# ---------------------------------------------------------------------------


def _build_cryptic_erp_scenario(
    seed: int,
) -> tuple[dict[str, pa.Table], dict[str, pa.Table], Ontology, set[tuple[str, str, str]]]:
    """Generate a 4-table cryptic ERP ABox and an independent canonical reference ABox + OWL TBox."""
    rng_s = np.random.default_rng(seed)
    rng_t = np.random.default_rng(seed + 10_000)

    n_sup, n_cust, n_prod, n_ord = 30, 80, 90, 320
    sup_ids = [f"SUP-{100 + i}" for i in range(n_sup)]
    cust_ids = [f"CUS-{1000 + i}" for i in range(n_cust)]
    prod_ids = [f"SKU-{5000 + i}" for i in range(n_prod)]

    countries = ["US", "DE", "BR", "JP", "GB", "FR"]
    regions = ["NA", "EMEA", "APAC", "LATAM"]
    categories = ["Electronics", "Apparel", "Industrial", "Home", "Health"]
    channels = ["1P", "3P"]
    currencies = ["USD", "EUR", "BRL"]

    base_date = datetime.date(2026, 1, 1)

    # Source ABox: 100% cryptic ERP codes (zero lexical overlap with canonical names) + placeholders
    src_abox = {
        "T_A1": pa.table(  # Supplier
            {
                "F_01": pa.array(sup_ids, type=pa.string()),  # supplier_id
                "F_02": pa.array(
                    [countries[i % len(countries)] if i % 13 != 0 else "N/A" for i in range(n_sup)],
                    type=pa.string(),
                ),  # country_code
            }
        ),
        "T_B2": pa.table(  # Customer
            {
                "F_03": pa.array(cust_ids, type=pa.string()),  # customer_id
                "F_04": pa.array([regions[i % len(regions)] for i in range(n_cust)], type=pa.string()),  # region
                "F_05": pa.array(
                    rng_s.integers(18, 82, size=n_cust),
                    type=pa.int64(),
                ),  # customer_age
            }
        ),
        "T_C3": pa.table(  # Product
            {
                "F_06": pa.array(prod_ids, type=pa.string()),  # product_id
                "F_07": pa.array(
                    [sup_ids[i % n_sup] if i % 17 != 0 else "UNKNOWN" for i in range(n_prod)],
                    type=pa.string(),
                ),  # supplied_by (FK -> T_A1)
                "F_08": pa.array(
                    [categories[i % len(categories)] for i in range(n_prod)],
                    type=pa.string(),
                ),  # product_category
                "F_09": pa.array(
                    np.round(rng_s.lognormal(mean=3.5, sigma=0.6, size=n_prod), 2),
                    type=pa.float64(),
                ),  # unit_list_price
            }
        ),
        "T_D4": pa.table(  # SalesOrder
            {
                "F_10": pa.array([f"ORD-{90000 + i}" for i in range(n_ord)], type=pa.string()),  # order_id
                "F_11": pa.array(
                    [cust_ids[i % n_cust] if i % 23 != 0 else "N/A" for i in range(n_ord)],
                    type=pa.string(),
                ),  # ordered_by (FK -> T_B2)
                "F_12": pa.array(
                    [prod_ids[i % n_prod] if i % 29 != 0 else "N/A" for i in range(n_ord)],
                    type=pa.string(),
                ),  # line_product (FK -> T_C3)
                "F_13": pa.array([channels[i % 2] for i in range(n_ord)], type=pa.string()),  # sales_channel
                "F_14": pa.array([currencies[i % 3] for i in range(n_ord)], type=pa.string()),  # currency_code
                "F_15": pa.array(
                    np.round(rng_s.pareto(1.6, size=n_ord) * 1200.0 + 25.0, 2),
                    type=pa.float64(),
                ),  # revenue_usd (heavy-tailed Pareto!)
                "F_16": pa.array(
                    np.round(rng_s.uniform(0.0, 0.30, size=n_ord), 4),
                    type=pa.float64(),
                ),  # discount_rate (bounded uniform!)
                "F_17": pa.array(
                    [base_date + datetime.timedelta(days=int(rng_s.integers(0, 300))) for _ in range(n_ord)],
                    type=pa.date32(),
                ),  # order_date
            }
        ),
    }

    # Independent target reference ABox (different random sample, disjoint order IDs, overlapping domain keys)
    tgt_abox = {
        "Supplier": pa.table(
            {
                "supplier_id": pa.array(sup_ids[:25], type=pa.string()),
                "country_code": pa.array([countries[i % len(countries)] for i in range(25)], type=pa.string()),
            }
        ),
        "Customer": pa.table(
            {
                "customer_id": pa.array(cust_ids[:65], type=pa.string()),
                "region": pa.array([regions[i % len(regions)] for i in range(65)], type=pa.string()),
                "customer_age": pa.array(rng_t.integers(18, 82, size=65), type=pa.int64()),
            }
        ),
        "Product": pa.table(
            {
                "product_id": pa.array(prod_ids[:75], type=pa.string()),
                "supplied_by": pa.array([sup_ids[i % 25] for i in range(75)], type=pa.string()),
                "product_category": pa.array([categories[i % len(categories)] for i in range(75)], type=pa.string()),
                "unit_list_price": pa.array(
                    np.round(rng_t.lognormal(mean=3.5, sigma=0.6, size=75), 2), type=pa.float64()
                ),
            }
        ),
        "SalesOrder": pa.table(
            {
                "order_id": pa.array([f"REF-{70000 + i}" for i in range(260)], type=pa.string()),
                "ordered_by": pa.array([cust_ids[i % 65] for i in range(260)], type=pa.string()),
                "line_product": pa.array([prod_ids[i % 75] for i in range(260)], type=pa.string()),
                "sales_channel": pa.array([channels[i % 2] for i in range(260)], type=pa.string()),
                "currency_code": pa.array([currencies[i % 3] for i in range(260)], type=pa.string()),
                "revenue_usd": pa.array(np.round(rng_t.pareto(1.6, size=260) * 1200.0 + 25.0, 2), type=pa.float64()),
                "discount_rate": pa.array(np.round(rng_t.uniform(0.0, 0.30, size=260), 4), type=pa.float64()),
                "order_date": pa.array(
                    [base_date + datetime.timedelta(days=int(rng_t.integers(0, 300))) for _ in range(260)],
                    type=pa.date32(),
                ),
            }
        ),
    }

    # Canonical OWL TBox with pairwise disjoint entity classes + rich property domains/ranges
    onto = Ontology(name="canonical_commerce_v1")
    for cls_name, disjoints in (
        ("Supplier", {"Customer", "Product", "SalesOrder"}),
        ("Customer", {"Supplier", "Product", "SalesOrder"}),
        ("Product", {"Supplier", "Customer", "SalesOrder"}),
        ("SalesOrder", {"Supplier", "Customer", "Product"}),
    ):
        onto.add_concept(Concept(curie=cls_name, label=cls_name, disjoint_with=disjoints))

    prop_specs: list[tuple[str, str, str, str | None, bool, list[str]]] = [
        ("supplier_id", "Supplier", "datatype", "string", True, []),
        ("country_code", "Supplier", "datatype", "string", False, countries),
        ("customer_id", "Customer", "datatype", "string", True, []),
        ("region", "Customer", "datatype", "string", False, regions),
        ("customer_age", "Customer", "datatype", "integer", False, []),
        ("product_id", "Product", "datatype", "string", True, []),
        ("supplied_by", "Product", "object", "Supplier", True, []),
        ("product_category", "Product", "datatype", "string", False, categories),
        ("unit_list_price", "Product", "datatype", "float", False, []),
        ("order_id", "SalesOrder", "datatype", "string", True, []),
        ("ordered_by", "SalesOrder", "object", "Customer", True, []),
        ("line_product", "SalesOrder", "object", "Product", True, []),
        ("sales_channel", "SalesOrder", "datatype", "string", False, channels),
        ("currency_code", "SalesOrder", "datatype", "string", False, currencies),
        ("revenue_usd", "SalesOrder", "datatype", "float", False, []),
        ("discount_rate", "SalesOrder", "datatype", "float", False, []),
        ("order_date", "SalesOrder", "datatype", "temporal", False, []),
    ]
    for pname, dom, kind, rng_or_dt, is_func, allowed in prop_specs:
        meta: dict[str, Any] = {"kind": kind}
        ranges: set[str] = set()
        if kind == "object" and rng_or_dt is not None:
            ranges.add(rng_or_dt)
        elif rng_or_dt is not None:
            meta["datatype"] = rng_or_dt
        if allowed:
            meta["allowed_values"] = allowed
        onto.add_property(
            ObjectProperty(
                curie=pname,
                label=pname.replace("_", " ").title(),
                domains={dom},
                ranges=ranges,
                is_functional=is_func,
                metadata=meta,
            )
        )

    gold: set[tuple[str, str, str]] = {
        ("T_A1", "Supplier", "="),
        ("T_B2", "Customer", "="),
        ("T_C3", "Product", "="),
        ("T_D4", "SalesOrder", "="),
        ("T_A1.F_01", "supplier_id", "="),
        ("T_A1.F_02", "country_code", "="),
        ("T_B2.F_03", "customer_id", "="),
        ("T_B2.F_04", "region", "="),
        ("T_B2.F_05", "customer_age", "="),
        ("T_C3.F_06", "product_id", "="),
        ("T_C3.F_07", "supplied_by", "="),
        ("T_C3.F_08", "product_category", "="),
        ("T_C3.F_09", "unit_list_price", "="),
        ("T_D4.F_10", "order_id", "="),
        ("T_D4.F_11", "ordered_by", "="),
        ("T_D4.F_12", "line_product", "="),
        ("T_D4.F_13", "sales_channel", "="),
        ("T_D4.F_14", "currency_code", "="),
        ("T_D4.F_15", "revenue_usd", "="),
        ("T_D4.F_16", "discount_rate", "="),
        ("T_D4.F_17", "order_date", "="),
    }
    return src_abox, tgt_abox, onto, gold


def run_track1_cryptic_erp() -> dict[str, Any]:
    seeds = (11, 29, 47)
    per_system: dict[str, list[dict[str, Any]]] = {
        "olaya_only_intensional": [],
        "jcube_only_standalone": [],
        "jcube_plus_olaya_joint": [],
    }
    fk_recalls: list[float] = []
    sealed_precisions: list[float] = []
    expected_fks = {
        ("T_C3", "F_07", "T_A1", "F_01"),
        ("T_D4", "F_11", "T_B2", "F_03"),
        ("T_D4", "F_12", "T_C3", "F_06"),
    }

    for seed in seeds:
        src_abox, tgt_abox, onto, gold = _build_cryptic_erp_scenario(seed)
        prof = jc.extract_extensional_profile(src_abox, name=f"erp_s{seed}", seed=seed)
        got_fks = {(fk.from_table, fk.from_column, fk.to_table, fk.to_column) for fk in prof.foreign_keys}
        fk_recalls.append(len(got_fks & expected_fks) / float(len(expected_fks)))

        # 1) O-Laya only (no extensional priors; same selection='hungarian' for apples-to-apples fairness)
        t0 = time.perf_counter()
        olaya_only = oa.align_ontologies(
            prof.to_candidate_tbox_dict(),
            onto,
            method="lexical",
            structural="ppr",
            selection="hungarian",
            threshold=0.45,
            coherence="merged_owl2rl",
        )
        dt_olaya = (time.perf_counter() - t0) * 1000.0
        pred_olaya = {(c.source_entity, c.target_entity, c.relation) for c in olaya_only.correspondences}
        m_olaya = _prf(pred_olaya, gold)
        m_olaya["runtime_ms"] = round(dt_olaya, 2)
        per_system["olaya_only_intensional"].append(m_olaya)

        # 2) JCube extensional standalone (include profiling time for apples-to-apples runtime comparison)
        t0 = time.perf_counter()
        prof_standalone = jc.extract_extensional_profile(src_abox, name=f"erp_s{seed}", seed=seed)
        priors_tbl = jc.build_extensional_priors_to_tbox(prof_standalone, onto, target_abox=tgt_abox, seed=seed)
        standalone_corrs = jc.alignment._standalone_select_from_priors(
            priors_tbl,
            allow_many_to_one=False,
            allow_subsumption=False,
            threshold=0.45,
            subsumption_threshold=0.55,
        )
        dt_jc = (time.perf_counter() - t0) * 1000.0
        pred_jc = {(c["source_entity"], c["target_entity"], c["relation"]) for c in standalone_corrs}
        m_jc = _prf(pred_jc, gold)
        m_jc["runtime_ms"] = round(dt_jc, 2)
        per_system["jcube_only_standalone"].append(m_jc)

        # 3) JCube + O-Laya Joint Pipeline (Arrow IPC priors -> O-Laya PPR + Hungarian + Merged OWL 2 RL + Abbreviatio)
        t0 = time.perf_counter()
        joint = jc.align_abox_to_ontology(
            src_abox,
            onto,
            source_name=f"erp_s{seed}",
            target_abox=tgt_abox,
            method="lexical",
            structural="ppr",
            selection="hungarian",
            allow_subsumption=False,
            prior_weight=0.65,
            threshold=0.45,
            coherence="merged_owl2rl",
            seed=seed,
        )
        dt_joint = (time.perf_counter() - t0) * 1000.0
        pred_joint = {(c["source_entity"], c["target_entity"], c["relation"]) for c in joint.correspondences}
        m_joint = _prf(pred_joint, gold)
        m_joint["runtime_ms"] = round(dt_joint, 2)
        m_joint["axioms_verified"] = joint.axioms_verified
        per_system["jcube_plus_olaya_joint"].append(m_joint)

        sealed = {
            (c["source_entity"], c["target_entity"], c["relation"])
            for c in joint.correspondences
            if c["warrant"] == "sealed"
        }
        if sealed:
            sealed_precisions.append(len(sealed & gold) / float(len(sealed)))

    summary: dict[str, Any] = {
        "n_seeds": len(seeds),
        "gold_correspondences_per_seed": 21,
        "name_free_fk_discovery_recall": round(sum(fk_recalls) / len(fk_recalls), 4),
        "joint_sealed_precision": round(sum(sealed_precisions) / len(sealed_precisions), 4)
        if sealed_precisions
        else None,
        "systems": {},
    }
    for sys_name, runs in per_system.items():
        summary["systems"][sys_name] = {
            "mean_precision": round(sum(r["precision"] for r in runs) / len(runs), 4),
            "mean_recall": round(sum(r["recall"] for r in runs) / len(runs), 4),
            "mean_f1": round(sum(r["f1"] for r in runs) / len(runs), 4),
            "mean_runtime_ms": round(sum(r["runtime_ms"] for r in runs) / len(runs), 2),
        }
    return summary


# ---------------------------------------------------------------------------
# Track 2: Subsumption (<) & Many-to-One (n:1) Alignment
# ---------------------------------------------------------------------------


def run_track2_subsumption_and_n_to_1() -> dict[str, Any]:
    src = Ontology(name="regional_erp")
    src.add_concept(Concept(curie="WholesaleOrder", label="Wholesale Order", disjoint_with={"RetailOrder"}))
    src.add_concept(Concept(curie="RetailOrder", label="Retail Order", disjoint_with={"WholesaleOrder"}))
    src.add_concept(
        Concept(curie="EnterpriseCustomer", label="Enterprise Customer", disjoint_with={"ConsumerCustomer"})
    )
    src.add_concept(Concept(curie="ConsumerCustomer", label="Consumer Customer", disjoint_with={"EnterpriseCustomer"}))
    src.add_concept(Concept(curie="Invoice", label="Invoice"))
    src.add_property(
        ObjectProperty(
            curie="eu_country",
            label="eu_country",
            domains={"EnterpriseCustomer"},
            metadata={"kind": "datatype", "datatype": "string"},
        )
    )

    tgt = Ontology(name="enterprise_canonical")
    tgt.add_concept(Concept(curie="Order", label="Order", disjoint_with={"Customer", "Invoice"}))
    tgt.add_concept(Concept(curie="Customer", label="Customer", disjoint_with={"Order", "Invoice"}))
    tgt.add_concept(Concept(curie="Invoice", label="Invoice", disjoint_with={"Order", "Customer"}))
    tgt.add_property(
        ObjectProperty(
            curie="country_code",
            label="Country Code",
            domains={"Customer"},
            metadata={"kind": "datatype", "datatype": "string", "allowed_values": ["US", "DE", "FR", "BR", "JP", "GB"]},
        )
    )

    # Extensional ABox where eu_country only observes {"DE", "FR"} (strict subset of 6 global countries -> <)
    src_abox = {
        "EnterpriseCustomer": pa.table(
            {"eu_country": pa.array(["DE", "FR", "DE", "FR", "DE", "FR"], type=pa.string())}
        ),
    }
    prof = jc.extract_extensional_profile(src_abox, name="regional_erp")
    # Remap property key to match source ontology curie "eu_country"
    raw_priors = jc.build_extensional_priors_to_tbox(prof, tgt)
    priors_mapped = []
    cols = {n: raw_priors.column(n).to_pylist() for n in raw_priors.column_names}
    for i in range(raw_priors.num_rows):
        se = str(cols["source_entity"][i])
        if se == "EnterpriseCustomer.eu_country":
            priors_mapped.append(
                oa.ExtensionalPrior(
                    source_entity="eu_country",
                    target_entity=str(cols["target_entity"][i]),
                    entity_kind=str(cols["entity_kind"][i]),
                    relation=str(cols["relation"][i]),
                    prior_score=float(cols["prior_score"][i]),
                    distributional_sim=float(cols["distributional_sim"][i]),
                    structural_sim=float(cols["structural_sim"][i]),
                    value_containment=float(cols["value_containment"][i]),
                    evidence_rows=int(cols["evidence_rows"][i]),
                    signal_source=str(cols["signal_source"][i]),
                )
            )

    gold: set[tuple[str, str, str]] = {
        ("Invoice", "Invoice", "="),
        ("WholesaleOrder", "Order", "<"),
        ("RetailOrder", "Order", "<"),
        ("EnterpriseCustomer", "Customer", "<"),
        ("ConsumerCustomer", "Customer", "<"),
        ("eu_country", "country_code", "<"),
    }

    eq_only = oa.align_ontologies(src, tgt, method="lexical", structural="ppr", allow_subsumption=False, threshold=0.50)
    pred_eq = {(c.source_entity, c.target_entity, c.relation) for c in eq_only.correspondences}

    joint_sub = oa.align_ontologies(
        src,
        tgt,
        method="lexical",
        structural="ppr",
        allow_subsumption=True,
        allow_many_to_one=True,
        extensional_priors=oa.priors_to_arrow_ipc(priors_mapped),
        threshold=0.50,
        subsumption_threshold=0.55,
        coherence="merged_owl2rl",
    )
    pred_sub = {(c.source_entity, c.target_entity, c.relation) for c in joint_sub.correspondences}

    return {
        "gold_total": len(gold),
        "gold_subsumptions": sum(1 for _, _, r in gold if r == "<"),
        "eq_only_1to1": _prf(pred_eq, gold),
        "joint_subsumption_n_to_1": {
            **_prf(pred_sub, gold),
            "axioms_verified": joint_sub.axioms_verified,
            "dropped_incoherent": len(joint_sub.dropped_incoherent),
        },
    }


# ---------------------------------------------------------------------------
# Track 3: Adversarial Coherence & Decision-Erasure Trap Suite
# ---------------------------------------------------------------------------


def run_track3_adversarial_traps() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # Trap 1: 3-hop cross-ontology unsatisfiability
    src1 = Ontology(name="t1_src")
    src1.add_concept(Concept(curie="B", label="B"))
    src1.add_concept(Concept(curie="A", label="A", parents={"B"}, disjoint_with={"C"}))
    src1.add_concept(Concept(curie="C", label="C", disjoint_with={"A"}))
    tgt1 = Ontology(name="t1_tgt")
    tgt1.add_concept(Concept(curie="Z", label="Z"))
    tgt1.add_concept(Concept(curie="Y", label="Y", parents={"Z"}))
    tgt1.add_concept(Concept(curie="X", label="X", parents={"Y"}))
    c1 = [
        oa.AlignmentCandidate("B", "X", "class", "=", score=0.95),
        oa.AlignmentCandidate("C", "Z", "class", "=", score=0.70),
    ]
    _, drop_pw, _, _ = oa.merged_coherence_repair(c1, src1, tgt1, mode="pairwise")
    _, drop_m, ub, ua = oa.merged_coherence_repair(c1, src1, tgt1, mode="merged_owl2rl")
    results["trap1_multihop_unsat"] = {
        "pairwise_caught": len(drop_pw) > 0,
        "merged_owl2rl_caught": len(drop_m) > 0 and "src::A" in ub and len(ua) == 0,
        "unsat_before": ub,
        "unsat_after": ua,
    }

    # Trap 2: Disjoint classes equated to one target class
    src2 = Ontology(name="t2_src")
    src2.add_concept(Concept(curie="Vendor1P", label="Vendor 1P", disjoint_with={"Seller3P"}))
    src2.add_concept(Concept(curie="Seller3P", label="Seller 3P", disjoint_with={"Vendor1P"}))
    tgt2 = Ontology(name="t2_tgt")
    tgt2.add_concept(Concept(curie="Channel", label="Channel"))
    c2 = [
        oa.AlignmentCandidate("Vendor1P", "Channel", "class", "=", score=0.90),
        oa.AlignmentCandidate("Seller3P", "Channel", "class", "=", score=0.80),
    ]
    _, drop2, ub2, ua2 = oa.merged_coherence_repair(c2, src2, tgt2, mode="merged_owl2rl")
    results["trap2_disjoint_merge_repair"] = {
        "caught_and_repaired": len(drop2) == 1 and len(ub2) >= 1 and len(ua2) == 0,
    }

    # Trap 3: Decision erasure WITHOUT declared OWL disjointness (Rust DecisionAudit catches it!)
    corrs3 = [
        {"source_entity": "Vendor1P", "target_entity": "TotalAmazon", "score": 0.90, "warrant": "sealed"},
        {"source_entity": "Seller3P", "target_entity": "TotalAmazon", "score": 0.88, "warrant": "sealed"},
    ]
    dec3 = jc.audit_alignment_decisions(
        corrs3,
        origin_ids=["acct_1p", "acct_3p"],
        source_entities=["Vendor1P", "Seller3P"],
        required_decisions=["wholesale_margin_calc", "marketplace_fee_calc"],
    )
    downgraded = jc.alignment._apply_decision_audit_to_correspondences(corrs3, dec3)
    results["trap3_undeclared_decision_collision"] = {
        "rust_decision_audit_caught": dec3.finding == "collision" and dec3.witness is not None,
        "all_colliding_downgraded_to_conflict": all(c["warrant"] == "conflict" for c in downgraded),
        "witness": dec3.witness,
    }

    # Trap 4: Disjoint rival ambiguity -> Abbreviatio CONFLICT (never false SEALED)
    src4 = Ontology(name="t4_src")
    src4.add_concept(Concept(curie="UnknownMetric", label="Unknown Metric"))
    tgt4 = Ontology(name="t4_tgt")
    tgt4.add_concept(Concept(curie="GrossSales", label="Gross Sales", disjoint_with={"NetMargin"}))
    tgt4.add_concept(Concept(curie="NetMargin", label="Net Margin", disjoint_with={"GrossSales"}))
    res4 = oa.align_ontologies(
        src4,
        tgt4,
        method="lexical",
        structural="none",
        extensional_priors=[
            oa.ExtensionalPrior("UnknownMetric", "GrossSales", "class", "=", 0.72, 0.7, 0.7, 0.0, 100, "sig"),
            oa.ExtensionalPrior("UnknownMetric", "NetMargin", "class", "=", 0.69, 0.7, 0.7, 0.0, 100, "sig"),
        ],
        threshold=0.45,
    )
    results["trap4_disjoint_rival_abbreviatio"] = {
        "flagged_conflict": len(res4.correspondences) == 1
        and res4.correspondences[0].warrant == SemiopticMark.CONFLICT,
        "warrant": res4.correspondences[0].warrant.wire_name if res4.correspondences else None,
    }

    # Trap 5: Total schema recoding invariance via Rust RelationEncoder
    train = list(range(1, 25))
    query = list(range(25, 41))
    rows_a: list[tuple[int, int, int]] = []
    rows_b: list[tuple[int, int, int]] = []
    for a in train + query:
        # 16 distinct binary 4-bit fingerprints across 4 recoded paths
        for bit in range(4):
            val = (a >> bit) & 1
            rows_a.append((a, 10 + bit, 100 + bit * 10 + val))
            rows_b.append((a, 5000 + bit, 90000 + bit * 100 + val))

    def _tbl(rows: list[tuple[int, int, int]]) -> pa.Table:
        return pa.table(
            {
                "anchor": pa.array([r[0] for r in rows], type=pa.uint64()),
                "path": pa.array([r[1] for r in rows], type=pa.uint64()),
                "value": pa.array([r[2] for r in rows], type=pa.uint64()),
            }
        )

    rel_res = jc.align_views_via_relation_encoder(train, query, _tbl(rows_a), _tbl(rows_b))
    results["trap5_relation_encoder_total_recoding"] = {
        "digest_identical": rel_res["source_metadata"]["training_sha256"]
        == rel_res["target_metadata"]["training_sha256"],
        "query_top1_accuracy": rel_res["query_top1_accuracy"],
        "mean_query_cosine": rel_res["mean_query_cosine"],
    }

    checks = [
        bool(results["trap1_multihop_unsat"]["merged_owl2rl_caught"]),
        bool(results["trap2_disjoint_merge_repair"]["caught_and_repaired"]),
        bool(
            results["trap3_undeclared_decision_collision"]["rust_decision_audit_caught"]
            and results["trap3_undeclared_decision_collision"]["all_colliding_downgraded_to_conflict"]
        ),
        bool(results["trap4_disjoint_rival_abbreviatio"]["flagged_conflict"]),
        bool(
            results["trap5_relation_encoder_total_recoding"]["digest_identical"]
            and results["trap5_relation_encoder_total_recoding"]["query_top1_accuracy"] == 1.0
        ),
    ]
    results["traps_passed"] = f"{sum(checks)}/{len(checks)}"
    results["all_passed"] = all(checks)
    return results


# ---------------------------------------------------------------------------
# Track 4: Official OAEI Conference Track (ra1, all 21 pairs) via olaya.align_ontologies
# ---------------------------------------------------------------------------


def run_track4_oaei_conference() -> dict[str, Any]:
    onto_dir = OLAYA_ROOT / "tests" / "fixtures" / "oaei" / "ontologies"
    ref_dir = OLAYA_ROOT / "tests" / "fixtures" / "oaei" / "reference_alignments"
    if not (onto_dir.is_dir() and ref_dir.is_dir()):
        return {"skipped": True, "reason": "OAEI fixtures not found"}

    name_to_file = {p.stem.lower(): p for p in onto_dir.glob("*.owl")}
    ontos = {k: OWLParser.parse(p) for k, p in name_to_file.items()}

    configs = (
        ("olaya_public_lexical_th045_merged_owl2rl", "lexical", "none", 0.45),
        ("olaya_public_lexical_th050_merged_owl2rl", "lexical", "none", 0.50),
        ("olaya_public_lexical_ppr_th050_merged_owl2rl", "lexical", "ppr", 0.50),
        ("olaya_public_hybrid_native_th050_merged_owl2rl", "hybrid", "none", 0.50),
        ("olaya_public_hybrid_native_ppr_th050_merged_owl2rl", "hybrid", "ppr", 0.50),
    )
    out: dict[str, Any] = {"pairs": len(CONFERENCE_PAIRS), "runs": {}}

    for label, method, structural, threshold in configs:
        t0 = time.perf_counter()
        totals = {"M1": PRF(), "M2": PRF(), "M3": PRF()}
        unsat_before_total = 0
        unsat_after_total = 0
        dropped_total = 0
        warrant_tp: dict[str, int] = {}
        warrant_total: dict[str, int] = {}
        effective_methods: set[str] = set()

        for s_name, t_name in CONFERENCE_PAIRS:
            src = ontos[s_name.lower()]
            tgt = ontos[t_name.lower()]
            ref_path = ref_dir / f"{s_name}-{t_name}.rdf"
            ref = OAEIAlignmentParser.parse(ref_path)
            ref_keys = {a.key for a in ref}

            res = oa.align_ontologies(
                src,
                tgt,
                method=method,
                structural=structural,
                selection="mutual",
                threshold=threshold,
                coherence="merged_owl2rl",
            )
            effective_methods.add(res.method)
            unsat_before_total += len(res.new_unsatisfiable_before_repair)
            unsat_after_total += len(res.new_unsatisfiable_after_repair)
            dropped_total += len(res.dropped_incoherent)

            ev = evaluate_alignment(res.to_oaei(), ref, src, tgt)
            for mod in ("M1", "M2", "M3"):
                totals[mod] = totals[mod] + ev[mod]

            for corr in res.correspondences:
                w = corr.warrant.wire_name
                warrant_total[w] = warrant_total.get(w, 0) + 1
                if OAEIAlignment(corr.source_entity, corr.target_entity, corr.relation, corr.score).key in ref_keys:
                    warrant_tp[w] = warrant_tp.get(w, 0) + 1

        elapsed_s = time.perf_counter() - t0
        warrant_precision = {
            w: {
                "count": cnt,
                "tp": warrant_tp.get(w, 0),
                "precision": round(warrant_tp.get(w, 0) / float(cnt), 4) if cnt else 0.0,
            }
            for w, cnt in sorted(warrant_total.items())
        }
        out["runs"][label] = {
            "effective_methods": sorted(effective_methods),
            "threshold": threshold,
            "M1": totals["M1"].to_dict(),
            "M2": totals["M2"].to_dict(),
            "M3": totals["M3"].to_dict(),
            "runtime_s": round(elapsed_s, 3),
            "unsat_before_repair_total": unsat_before_total,
            "unsat_after_repair_total": unsat_after_total,
            "dropped_incoherent_total": dropped_total,
            "warrant_calibration": warrant_precision,
        }
    return out


def run_track1b_mixed_cryptic_and_tbox_only() -> dict[str, Any]:
    """Mixed migration: cryptic ERP tables (with ABox data) + new TBox-only tables (no reference ABox).

    Demonstrates strict synergy: O-Laya alone misses the cryptic half, JCube alone misses the
    TBox-only half, and JCube + O-Laya solves both halves coherently in one pass.
    """
    src_abox, tgt_abox, onto, erp_gold = _build_cryptic_erp_scenario(seed=73)

    # Extend target ontology with 3 new logistics classes + 4 properties that have NO reference ABox rows
    onto.add_concept(Concept(curie="Shipment", label="Shipment", disjoint_with={"Carrier", "Warehouse", "Customer"}))
    onto.add_concept(Concept(curie="Carrier", label="Logistics Carrier", disjoint_with={"Shipment", "Warehouse"}))
    onto.add_concept(Concept(curie="Warehouse", label="Fulfillment Warehouse", disjoint_with={"Shipment", "Carrier"}))
    onto.add_property(
        ObjectProperty(
            curie="tracking_number",
            label="Tracking Number",
            domains={"Shipment"},
            metadata={"kind": "datatype", "datatype": "string"},
        )
    )
    onto.add_property(
        ObjectProperty(
            curie="carrier_name",
            label="Carrier Name",
            domains={"Carrier"},
            metadata={"kind": "datatype", "datatype": "string"},
        )
    )
    onto.add_property(
        ObjectProperty(
            curie="shipped_via",
            label="Shipped Via",
            domains={"Shipment"},
            ranges={"Carrier"},
            metadata={"kind": "object"},
        )
    )
    onto.add_property(
        ObjectProperty(
            curie="warehouse_code",
            label="Warehouse Code",
            domains={"Warehouse"},
            metadata={"kind": "datatype", "datatype": "string"},
        )
    )

    # Build source ontology = synthesized extensional candidate TBox + new named TBox-only tables
    prof = jc.extract_extensional_profile(src_abox, name="mixed_erp", seed=73)
    src_tbox_dict = prof.to_candidate_tbox_dict()
    src_tbox_dict["concepts"].extend(
        [
            {
                "curie": "Shipment",
                "label": "Shipment",
                "parents": [],
                "disjoint_with": ["Carrier", "Warehouse"],
                "synonyms": [],
                "metadata": {},
            },
            {
                "curie": "Carrier",
                "label": "Logistics Carrier",
                "parents": [],
                "disjoint_with": ["Shipment", "Warehouse"],
                "synonyms": [],
                "metadata": {},
            },
            {
                "curie": "Warehouse",
                "label": "Fulfillment Warehouse",
                "parents": [],
                "disjoint_with": ["Shipment", "Carrier"],
                "synonyms": [],
                "metadata": {},
            },
        ]
    )
    src_tbox_dict["properties"].extend(
        [
            {
                "curie": "Shipment.tracking_number",
                "label": "tracking_number",
                "domains": ["Shipment"],
                "ranges": [],
                "metadata": {"kind": "datatype", "datatype": "string"},
            },
            {
                "curie": "Carrier.carrier_name",
                "label": "carrier_name",
                "domains": ["Carrier"],
                "ranges": [],
                "metadata": {"kind": "datatype", "datatype": "string"},
            },
            {
                "curie": "Shipment.shipped_via",
                "label": "shipped_via",
                "domains": ["Shipment"],
                "ranges": ["Carrier"],
                "metadata": {"kind": "object"},
            },
            {
                "curie": "Warehouse.warehouse_code",
                "label": "warehouse_code",
                "domains": ["Warehouse"],
                "ranges": [],
                "metadata": {"kind": "datatype", "datatype": "string"},
            },
        ]
    )

    tbox_only_gold: set[tuple[str, str, str]] = {
        ("Shipment", "Shipment", "="),
        ("Carrier", "Carrier", "="),
        ("Warehouse", "Warehouse", "="),
        ("Shipment.tracking_number", "tracking_number", "="),
        ("Carrier.carrier_name", "carrier_name", "="),
        ("Shipment.shipped_via", "shipped_via", "="),
        ("Warehouse.warehouse_code", "warehouse_code", "="),
    }
    gold = erp_gold | tbox_only_gold

    # 1) O-Laya only (intensional only)
    olaya_only = oa.align_ontologies(
        src_tbox_dict,
        onto,
        method="lexical",
        structural="ppr",
        selection="hungarian",
        threshold=0.45,
        coherence="merged_owl2rl",
    )
    pred_olaya = {(c.source_entity, c.target_entity, c.relation) for c in olaya_only.correspondences}

    # 2) JCube extensional standalone (ABox priors only)
    priors_tbl = jc.build_extensional_priors_to_tbox(prof, onto, target_abox=tgt_abox, seed=73)
    standalone = jc.alignment._standalone_select_from_priors(
        priors_tbl, allow_many_to_one=False, allow_subsumption=False, threshold=0.45, subsumption_threshold=0.55
    )
    pred_jc = {(c["source_entity"], c["target_entity"], c["relation"]) for c in standalone}

    # 3) JCube + O-Laya Joint (both halves unified via Arrow IPC)
    joint = jc.align_abox_to_ontology(
        src_abox,
        onto,
        source_name="mixed_erp",
        source_ontology=src_tbox_dict,
        target_abox=tgt_abox,
        method="lexical",
        structural="ppr",
        selection="hungarian",
        allow_subsumption=False,
        prior_weight=0.65,
        threshold=0.45,
        coherence="merged_owl2rl",
        seed=73,
    )
    pred_joint = {(c["source_entity"], c["target_entity"], c["relation"]) for c in joint.correspondences}

    return {
        "gold_total": len(gold),
        "cryptic_erp_gold": len(erp_gold),
        "tbox_only_gold": len(tbox_only_gold),
        "olaya_only_intensional": _prf(pred_olaya, gold),
        "jcube_only_standalone": _prf(pred_jc, gold),
        "jcube_plus_olaya_joint": {
            **_prf(pred_joint, gold),
            "axioms_verified": joint.axioms_verified,
        },
    }


def run_track1c_stress_5k_disjoint_distractors() -> dict[str, Any]:
    """Hard 5,000-row stress ERP: shuffled >2,275-row FK tables, zero shared entity IDs
    between source and reference ABox, unmapped distractor columns, signed negative margins,
    and 0/1 binary flags.
    """
    rng_s = np.random.default_rng(314)
    rng_t = np.random.default_rng(2718)
    n_acct = 5000
    n_tx = 5000

    # Source IDs ("SRC-...") and Target reference IDs ("REF-...") have ZERO string overlap!
    src_acct_ids = [f"SRC-A-{100000 + i}" for i in range(n_acct)]
    tgt_acct_ids = [f"REF-A-{900000 + i}" for i in range(1500)]
    src_acct_shuffled = list(src_acct_ids)
    rng_s.shuffle(src_acct_shuffled)
    src_tx_fk = [src_acct_ids[i] if i % 25 != 0 else "N/A" for i in range(n_tx)]
    rng_s.shuffle(src_tx_fk)

    regions = ["NA", "EMEA", "APAC", "LATAM"]
    tiers = ["Gold", "Silver", "Bronze"]
    base_date = datetime.date(2026, 1, 1)

    src_abox = {
        "Z_ACC": pa.table(
            {
                "A_ID": pa.array(src_acct_shuffled, type=pa.string()),
                "A_REG": pa.array([regions[i % 4] for i in range(n_acct)], type=pa.string()),
                "A_ACT": pa.array([i % 2 for i in range(n_acct)], type=pa.int64()),  # 0/1 binary flag
                # Unmapped distractor column (internal checksum hash — must NOT map to any target property!)
                "A_CHECKSUM_DISTRACTOR": pa.array([f"sha-{i:08x}-{i % 97}" for i in range(n_acct)], type=pa.string()),
            }
        ),
        "Z_TXN": pa.table(
            {
                "X_ID": pa.array([f"SRC-X-{i}" for i in range(n_tx)], type=pa.string()),
                "X_AFK": pa.array(src_tx_fk, type=pa.string()),
                "X_TIER": pa.array([tiers[i % 3] for i in range(n_tx)], type=pa.string()),
                # Signed negative profit margins (tests tail_profile_native safety on negative floats)
                "X_MARGIN": pa.array(np.round(rng_s.normal(-12.0, 35.0, size=n_tx), 2), type=pa.float64()),
                "X_GROSS": pa.array(np.round(rng_s.pareto(1.7, size=n_tx) * 800.0 + 20.0, 2), type=pa.float64()),
                "X_DT": pa.array(
                    [base_date + datetime.timedelta(days=int(rng_s.integers(0, 365))) for _ in range(n_tx)],
                    type=pa.date32(),
                ),
                # Unmapped numeric distractor (constant small batch version)
                "X_LEGACY_BATCH_DISTRACTOR": pa.array([7] * n_tx, type=pa.int64()),
            }
        ),
    }

    tgt_abox = {
        "Account": pa.table(
            {
                "account_id": pa.array(tgt_acct_ids, type=pa.string()),
                "region": pa.array([regions[i % 4] for i in range(1500)], type=pa.string()),
                "is_active_flag": pa.array([i % 2 for i in range(1500)], type=pa.int64()),
            }
        ),
        "LedgerEntry": pa.table(
            {
                "entry_id": pa.array([f"REF-X-{i}" for i in range(1500)], type=pa.string()),
                "posted_account": pa.array([tgt_acct_ids[i % 1500] for i in range(1500)], type=pa.string()),
                "service_tier": pa.array([tiers[i % 3] for i in range(1500)], type=pa.string()),
                "net_margin_usd": pa.array(np.round(rng_t.normal(-12.0, 35.0, size=1500), 2), type=pa.float64()),
                "gross_amount_usd": pa.array(
                    np.round(rng_t.pareto(1.7, size=1500) * 800.0 + 20.0, 2), type=pa.float64()
                ),
                "posting_date": pa.array(
                    [base_date + datetime.timedelta(days=int(rng_t.integers(0, 365))) for _ in range(1500)],
                    type=pa.date32(),
                ),
            }
        ),
    }

    onto = Ontology(name="canonical_ledger_stress")
    onto.add_concept(Concept(curie="Account", label="Account", disjoint_with={"LedgerEntry"}))
    onto.add_concept(Concept(curie="LedgerEntry", label="Ledger Entry", disjoint_with={"Account"}))
    for pname, dom, kind, rng_or_dt, is_func, allowed in (
        ("account_id", "Account", "datatype", "string", True, []),
        ("region", "Account", "datatype", "string", False, regions),
        ("is_active_flag", "Account", "datatype", "integer", False, []),
        ("entry_id", "LedgerEntry", "datatype", "string", True, []),
        ("posted_account", "LedgerEntry", "object", "Account", True, []),
        ("service_tier", "LedgerEntry", "datatype", "string", False, tiers),
        ("net_margin_usd", "LedgerEntry", "datatype", "float", False, []),
        ("gross_amount_usd", "LedgerEntry", "datatype", "float", False, []),
        ("posting_date", "LedgerEntry", "datatype", "temporal", False, []),
    ):
        meta: dict[str, Any] = {"kind": kind}
        ranges: set[str] = set()
        if kind == "object":
            ranges.add(rng_or_dt)
        else:
            meta["datatype"] = rng_or_dt
        if allowed:
            meta["allowed_values"] = allowed
        onto.add_property(
            ObjectProperty(
                curie=pname,
                label=pname.replace("_", " ").title(),
                domains={dom},
                ranges=ranges,
                is_functional=is_func,
                metadata=meta,
            )
        )

    gold: set[tuple[str, str, str]] = {
        ("Z_ACC", "Account", "="),
        ("Z_TXN", "LedgerEntry", "="),
        ("Z_ACC.A_ID", "account_id", "="),
        ("Z_ACC.A_REG", "region", "="),
        ("Z_ACC.A_ACT", "is_active_flag", "="),
        ("Z_TXN.X_ID", "entry_id", "="),
        ("Z_TXN.X_AFK", "posted_account", "="),
        ("Z_TXN.X_TIER", "service_tier", "="),
        ("Z_TXN.X_MARGIN", "net_margin_usd", "="),
        ("Z_TXN.X_GROSS", "gross_amount_usd", "="),
        ("Z_TXN.X_DT", "posting_date", "="),
    }

    prof = jc.extract_extensional_profile(src_abox, name="stress_5k", seed=42)
    fk_recovered = ("Z_TXN", "X_AFK", "Z_ACC", "A_ID") in {
        (fk.from_table, fk.from_column, fk.to_table, fk.to_column) for fk in prof.foreign_keys
    }
    binary_flag_intact = prof.columns["Z_ACC.A_ACT"].placeholders == ()
    exact_5k_distinct = prof.columns["Z_ACC.A_ID"].distinct_count == n_acct

    t0 = time.perf_counter()
    joint = jc.align_abox_to_ontology(
        src_abox,
        onto,
        source_name="stress_5k",
        target_abox=tgt_abox,
        method="lexical",
        structural="ppr",
        selection="hungarian",
        allow_subsumption=False,
        prior_weight=0.65,
        threshold=0.45,
        coherence="merged_owl2rl",
        seed=42,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    pred_joint = {(c["source_entity"], c["target_entity"], c["relation"]) for c in joint.correspondences}
    distractor_fps = [
        (c["source_entity"], c["target_entity"], c["warrant"])
        for c in joint.correspondences
        if "DISTRACTOR" in c["source_entity"]
    ]
    return {
        "rows_per_table": n_acct,
        "gold_total": len(gold),
        "distractor_columns": 2,
        "exact_5k_distinct_recovered": exact_5k_distinct,
        "shuffled_5k_fk_recovered": fk_recovered,
        "binary_01_flag_preserved": binary_flag_intact,
        "distractor_false_positives": distractor_fps,
        "jcube_plus_olaya_joint": {
            **_prf(pred_joint, gold),
            "axioms_verified": joint.axioms_verified,
            "runtime_ms": round(dt_ms, 2),
        },
    }


def main() -> None:
    report = {
        "benchmark": "jcube-olaya-joint-ontology-alignment-v1",
        "date": datetime.date.today().isoformat(),
        "jcube_version": jc.__version__,
        "jcube_native_backend": jc.native_graph.backend_info(),
        "wire_version": jc.ALIGNMENT_WIRE_VERSION,
        "track1_cryptic_erp": run_track1_cryptic_erp(),
        "track1b_mixed_cryptic_and_tbox_only": run_track1b_mixed_cryptic_and_tbox_only(),
        "track1c_stress_5k_disjoint_distractors": run_track1c_stress_5k_disjoint_distractors(),
        "track2_subsumption_n_to_1": run_track2_subsumption_and_n_to_1(),
        "track3_adversarial_traps": run_track3_adversarial_traps(),
        "track4_oaei_conference_ra1": run_track4_oaei_conference(),
    }

    out_dir = ROOT / "docs" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "joint-ontology-alignment.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
