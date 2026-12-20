#!/usr/bin/env python3
"""Zero-torch quickstart for JCube + O-Laya ontology alignment (`olaya-align-v1`).

Demonstrates the full 3-stage pipeline on a cryptic legacy ERP ABox aligned to a
canonical commerce Turtle TBox:
  1. Pure-Rust extensional profiling (12-D column signatures, placeholders, name-free FK discovery,
     and Taleb SCFT tail regimes) -> Arrow IPC extensional priors.
  2. O-Laya intensional + structural + merged-TBox OWL 2 RL coherence repair + Abbreviatio warrants
     (gracefully falls back to fail-closed `jcube-standalone` when `leio-decision` is not installed).
  3. Pure-Rust `DecisionAudit` preservation check + TBox governance invariant certification.

Usage:
    JCUBE_REQUIRE_NATIVE=1 python examples/ontology_alignment_quickstart.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

import event_jepa_cube as jc

# Optional: auto-discover sibling O-Laya checkout when running from a mono-workspace
_SIBLING_OLAYA = Path(__file__).resolve().parents[2] / "olaya" / "src"
if _SIBLING_OLAYA.is_dir() and str(_SIBLING_OLAYA) not in sys.path:
    sys.path.insert(0, str(_SIBLING_OLAYA))


def main() -> None:
    rng = np.random.default_rng(42)
    cust_ids = [f"CUST-{1000 + i}" for i in range(60)]
    regions = ["NA", "EMEA", "APAC", "LATAM"]

    # Cryptic legacy ERP tables (zero lexical overlap with canonical ontology)
    legacy_erp = {
        "Z_KNA1": pa.table(
            {
                "K_01": pa.array(cust_ids, type=pa.string()),
                "R_02": pa.array([regions[i % 4] for i in range(60)], type=pa.string()),
            }
        ),
        "Z_VBAK": pa.table(
            {
                "V_KEY": pa.array([f"ORD-{5000 + i}" for i in range(180)], type=pa.string()),
                "V_K01": pa.array([cust_ids[i % 60] if i % 19 != 0 else "N/A" for i in range(180)], type=pa.string()),
                "V_M03": pa.array(["1P" if i % 2 == 0 else "3P" for i in range(180)], type=pa.string()),
                "V_W05": pa.array(np.round(rng.pareto(1.8, size=180) * 500.0 + 10.0, 2), type=pa.float64()),
                "V_P06": pa.array([-1 if i % 11 == 0 else int(2000 + (i % 40)) for i in range(180)], type=pa.int64()),
            }
        ),
    }

    # Reference warehouse sample already mapped to canonical terms
    rng_ref = np.random.default_rng(999)
    ref_cust = cust_ids[:50]
    canonical_sample = {
        "Customer": pa.table(
            {
                "customer_id": pa.array(ref_cust, type=pa.string()),
                "region": pa.array([regions[i % 4] for i in range(50)], type=pa.string()),
            }
        ),
        "Order": pa.table(
            {
                "order_id": pa.array([f"REF-{i}" for i in range(150)], type=pa.string()),
                "ordered_by": pa.array([ref_cust[i % 50] for i in range(150)], type=pa.string()),
                "model": pa.array(["1P" if i % 2 == 0 else "3P" for i in range(150)], type=pa.string()),
                "revenue_usd": pa.array(np.round(rng_ref.pareto(1.8, size=150) * 500.0 + 10.0, 2), type=pa.float64()),
                "product_sk": pa.array(
                    [-1 if i % 10 == 0 else int(2000 + (i % 40)) for i in range(150)], type=pa.int64()
                ),
            }
        ),
    }

    canonical_tbox_ttl = """
    @prefix ex: <https://example.org/commerce#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    ex:Customer a rdfs:Class ; owl:disjointWith ex:Order .
    ex:Order a rdfs:Class .
    ex:customer_id a rdfs:Property ; rdfs:domain ex:Customer ; rdfs:range xsd:string .
    ex:region a rdfs:Property ; rdfs:domain ex:Customer ; rdfs:range xsd:string ;
        ex:allowedValue "NA", "EMEA", "APAC", "LATAM" .
    ex:order_id a rdfs:Property ; rdfs:domain ex:Order ; rdfs:range xsd:string .
    ex:ordered_by a rdfs:Property ; rdfs:domain ex:Order ; rdfs:range ex:Customer .
    ex:model a ex:NonAdditiveDimension ; rdfs:domain ex:Order ; rdfs:range xsd:string ;
        ex:allowedValue "1P", "3P" .
    ex:revenue_usd a rdfs:Property ; rdfs:domain ex:Order ; rdfs:range xsd:decimal ; ex:unit "USD" .
    ex:product_sk a rdfs:Property ; rdfs:domain ex:Order ; rdfs:range xsd:integer ; ex:sentinelValue "-1" .
    """

    report = jc.align_abox_to_ontology(
        legacy_erp,
        canonical_tbox_ttl,
        source_name="legacy_erp",
        target_abox=canonical_sample,
        method="lexical",
        structural="ppr",
        selection="hungarian",
        allow_subsumption=True,
        verify_tbox_invariants=True,
        decision_origins=["acct_1p", "acct_3p"],
        decision_source_entities=["Z_VBAK.V_M03", "Z_VBAK.V_W05"],
        decision_required=["basis_1p_margin", "basis_gross_revenue"],
        seed=42,
    )

    print(report.source_profile.summary())
    print()
    print(report.summary())
    print()
    print(f"Arrow table rows: {report.to_arrow().num_rows} | RDF/XML bytes: {len(report.to_rdf_xml())}")
    print(f"TBox invariant audits: {sorted(report.invariant_audits.keys())}")


if __name__ == "__main__":
    main()
