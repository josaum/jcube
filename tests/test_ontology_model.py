"""End-to-end tests for pure-Rust TBox + ABox OntologyModel, C Data Interface, and EVT kernels."""

from __future__ import annotations

import datetime
import decimal
import subprocess
import sys

import duckdb
import numpy as np
import pyarrow as pa

import event_jepa_cube as jc

SAMPLE_TTL = """
@prefix atlas: <https://atlas.central.com/ontologies/commerce#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

atlas:DailySalesFact a rdfs:Class .
atlas:ItemFact a rdfs:Class .

atlas:model a atlas:NonAdditiveDimension ;
    rdfs:domain atlas:DailySalesFact ;
    rdfs:range xsd:string ;
    atlas:allowedValue "1P", "3P" .

atlas:account a atlas:CanonicalVocabulary ;
    rdfs:domain atlas:DailySalesFact ;
    rdfs:range xsd:string ;
    atlas:allowedValue "Amazon Vendor", "Amazon Seller" .

atlas:observed_through a atlas:FreshnessProperty ;
    rdfs:domain atlas:DailySalesFact ;
    rdfs:range xsd:date .

atlas:product_sk a rdfs:Property ;
    rdfs:domain atlas:ItemFact ;
    rdfs:range xsd:integer ;
    atlas:sentinelValue "-1" .

atlas:ordered_revenue_usd a rdfs:Property ;
    rdfs:domain atlas:ItemFact ;
    rdfs:range xsd:decimal ;
    atlas:unit "USD" .
"""

SAMPLE_JSONLD = """
{
  "@context": {
    "atlas": "https://atlas.central.com/ontologies/commerce#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#"
  },
  "@graph": [
    {
      "@id": "atlas:model",
      "@type": "atlas:NonAdditiveDimension",
      "rdfs:range": {"@id": "xsd:string"},
      "atlas:allowedValue": ["1P", "3P"]
    },
    {
      "@id": "atlas:account",
      "@type": "atlas:CanonicalVocabulary",
      "atlas:allowedValue": ["Amazon Vendor", "Amazon Seller"]
    }
  ]
}
"""

_NQ_COMMERCE = "https://atlas.central.com/ontologies/commerce#"
_NQ_RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SAMPLE_NQUADS = (
    f"<{_NQ_COMMERCE}model> <{_NQ_RDF_TYPE}> <{_NQ_COMMERCE}NonAdditiveDimension> <urn:tbox:v1> .\n"
    f'<{_NQ_COMMERCE}model> <{_NQ_COMMERCE}allowedValue> "1P" <urn:tbox:v1> .\n'
    f'<{_NQ_COMMERCE}model> <{_NQ_COMMERCE}allowedValue> "3P" <urn:tbox:v1> .\n'
)


def test_pure_rust_tbox_loaders_across_ttl_jsonld_nquads() -> None:
    t_ttl = jc.load_tbox(SAMPLE_TTL, fmt="ttl")
    assert "model" in t_ttl.non_additive_dimensions
    assert "observed_through" in t_ttl.freshness_columns
    assert t_ttl.canonical_vocabularies["account"] == {"Amazon Vendor", "Amazon Seller"}
    assert t_ttl.sentinel_values["product_sk"] == {"-1"}

    t_jld = jc.load_tbox(SAMPLE_JSONLD, fmt="jsonld")
    assert "model" in t_jld.non_additive_dimensions
    assert t_jld.canonical_vocabularies["account"] == {"Amazon Vendor", "Amazon Seller"}

    t_nq = jc.load_tbox(SAMPLE_NQUADS, fmt="nq")
    assert "model" in t_nq.non_additive_dimensions
    assert t_nq.canonical_vocabularies["model"] == {"1P", "3P"}


def test_zero_copy_cdata_and_batch_table_signatures_match() -> None:
    tbl = pa.table(
        {
            "d": pa.array(
                [datetime.date(2026, 10, 1), datetime.date(2026, 10, 2), datetime.date(2026, 10, 1), None],
                type=pa.date32(),
            ),
            "amt": pa.array(
                [
                    decimal.Decimal("10.00"),
                    decimal.Decimal("25.50"),
                    decimal.Decimal("10.00"),
                    decimal.Decimal("50.00"),
                ],
                type=pa.decimal128(10, 2),
            ),
            "acct": pa.array(["Amazon Vendor", "Amazon Seller", "Amazon Vendor", "Amazon Seller"]).dictionary_encode(),
        }
    )
    batch = jc.table_column_signatures(tbl, seed=42)
    assert batch is not None
    for name in tbl.column_names:
        single = jc.column_signature(tbl.column(name), seed=42)
        assert single is not None
        assert np.allclose(batch[name], single, atol=1e-12)
    assert abs(batch["d"][1] - 0.50) < 1e-12
    assert batch["amt"][2] == 1.0


def test_pure_rust_evt_calibrate_native() -> None:
    rng = np.random.default_rng(7)
    cal = (rng.pareto(2.0, size=500) + 1.0).tolist()
    test = [1.5, 5.0, 50.0, 500.0]
    res = jc.evt_calibrate_native(cal, test, threshold_quantile=0.95)
    assert res is not None
    assert len(res["exceedance_probs"]) == 4
    assert len(res["surprise_bits"]) == 4
    # Extreme value 500.0 must have much higher surprise than normal 1.5
    assert res["surprise_bits"][-1] > res["surprise_bits"][0]
    assert res["alarm_thresholds"][0.001] >= res["alarm_thresholds"][0.05]


def test_pure_rust_rolling_evt_calibrate_native() -> None:
    rng = np.random.default_rng(19)
    warm = pa.array(rng.normal(0.0, 1.0, size=250), type=pa.float64())
    stream = pa.array(
        np.concatenate(
            (
                rng.normal(0.0, 1.0, size=100),
                np.array([float("nan"), float("inf")]),
                rng.normal(5.5, 0.6, size=220),
            )
        ),
        type=pa.float64(),
    )
    res = jc.rolling_evt_calibrate_native(
        warm,
        stream,
        threshold_quantile=0.95,
        window_size=250,
        refit_stride=32,
        exclude_anomalies=True,
        exclude_alpha=0.02,
        min_consecutive_to_exclude=3,
        winsorize_alpha=0.01,
        max_consecutive_exclusions=250,
    )
    assert res is not None
    assert len(res["exceedance_probs"]) == len(stream)
    assert len(res["surprise_bits"]) == len(stream)
    assert res["exceedance_probs"][100] == 1.0
    assert res["surprise_bits"][100] == 0.0
    assert res["exceedance_probs"][101] == 1.0
    assert res["surprise_bits"][101] == 0.0
    # Late plateau recall stays >= 0.95 under burst-SPOT
    late_flags = [p <= 0.05 for p in res["exceedance_probs"][-120:]]
    assert sum(late_flags) / len(late_flags) >= 0.95
    assert res["alarm_thresholds"][0.001] >= res["alarm_thresholds"][0.05]

    # Empty stream returns valid fitted thresholds and empty arrays
    empty_res = jc.rolling_evt_calibrate_native(warm, pa.array([], type=pa.float64()), window_size=250)
    assert empty_res is not None
    assert empty_res["exceedance_probs"] == []
    assert empty_res["surprise_bits"] == []


def test_ontology_model_enforces_all_traps_on_duckdb_abox() -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE totals AS
        SELECT * FROM (VALUES
            ('Oct 2026', DATE '2026-10-31', 'Amazon Vendor', '1P', 2952133.25),
            ('Oct 2026', DATE '2026-10-31', 'Amazon Seller', '3P', 3231948.94),
            ('Dec 1-7 2026', DATE '2026-12-05', 'Amazon Vendor', '1P', 538386.08),
            ('Dec 1-7 2026', DATE '2026-12-03', 'Amazon Seller', '3P', 323990.78)
        ) AS t(period_label, observed_through, account, model, reported_sales_usd)
        """
    )
    con.execute(
        """
        CREATE TABLE items AS
        SELECT * FROM (VALUES
            ('B000084F4A', 14622, 16, 95.84),
            ('B0002ASLRC', 14564, 0, 0.00),
            ('B018WBALD4', -1, 129, 5481.21),
            ('B00QKZAKPY', -1, 90, 2523.60),
            ('B003621V98', 11590, 72, 2519.28)
        ) AS t(asin, product_sk, ordered_units, ordered_revenue_usd)
        """
    )

    model = jc.bind_ontology(tbox=SAMPLE_TTL, abox=con)
    bindings = model.bind_columns("totals")
    assert bindings["model"]["non_additive"] is True
    assert bindings["observed_through"]["freshness"] is True
    assert bindings["account"]["property"] == "account"

    audit_totals = model.verify_invariants(
        "totals",
        period_col="period_label",
        expected_periods=["Sep 2026", "Oct 2026", "Dec 1-7 2026"],
    )
    assert len(audit_totals["non_additive_guards"]) == 1
    assert audit_totals["non_additive_guards"][0]["distinct_bases"] == ["1P", "3P"]
    assert len(audit_totals["freshness_skews"]) == 1
    assert audit_totals["freshness_skews"][0]["period"] == "Dec 1-7 2026"
    assert audit_totals["missing_periods"] == [{"period": "Sep 2026", "status": "UNOBSERVED", "is_zero": False}]

    audit_items = model.verify_invariants("items", value_col="ordered_revenue_usd")
    assert len(audit_items["sentinel_buckets"]) == 1
    sb = audit_items["sentinel_buckets"][0]
    assert sb["unmatched_rows"] == 2
    assert abs(sb["unmatched_value"] - 8004.81) < 1e-2
    assert abs(sb["matched_value"] + sb["unmatched_value"] - sb["total_value"]) < 1e-2
    assert 2 in audit_items["top_anomaly_rows"]  # B018WBALD4 ($5,481.21)


def test_full_ontology_and_rust_pipeline_never_loads_torch() -> None:
    ttl = '@prefix a: <urn:> . a:m a a:NonAdditiveDimension ; a:allowedValue "1P", "3P" .'
    probe = (
        "import sys, pyarrow as pa, event_jepa_cube as jc; "
        f"t = jc.load_tbox({ttl!r}, fmt='ttl'); "
        "tbl = pa.table({'m': ['1P', '3P', '1P', '3P'], 'x': [1.0, 2.0, 3.0, 100.0]}); "
        "m = jc.bind_ontology(t, {'t': tbl}); "
        "m.profile_table('t'); m.bind_columns('t'); m.verify_invariants('t'); "
        "jc.evt_calibrate_native([float(i) for i in range(1, 200)], [10.0, 500.0]); "
        "jc.rolling_evt_calibrate_native([float(i) for i in range(1, 200)], [10.0, 500.0], "
        "window_size=150, refit_stride=32, exclude_anomalies=True, exclude_alpha=0.02, "
        "min_consecutive_to_exclude=3, winsorize_alpha=0.01, max_consecutive_exclusions=150); "
        "print('torch' in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert proc.stdout.strip().splitlines()[-1] == "False"
