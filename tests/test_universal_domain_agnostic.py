"""End-to-end proof that JCube v0.8.0 works on ANY database and ANY domain with nothing hardcoded.

Exercises completely non-healthcare schemas across multiple storage engines:
1. SQLite (`sqlite3`) — E-commerce / SaaS (`customers`, `orders`, `support_tickets`, ISO-8601 text timestamps)
2. DuckDB multi-schema — Industrial IoT (`iot.factories`, `iot.sensors`, `iot.readings`, multi-tenant `tenant_id`)
3. In-memory Arrow (`dict[str, pa.Table]`) — Fintech / Fraud (`accounts`, `merchants`, `transactions`, inferred FKs)
4. Parquet & CSV files — Supply chain (`shipments.parquet`, `shipments.csv`)
5. Generic DB-API 2.0 connection (`dbapi_connection=...`) — arbitrary SQL engine adapter
"""

from __future__ import annotations

import datetime
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import pytest

import event_jepa_cube as jc
from event_jepa_cube.digital_twin import DigitalTwin
from event_jepa_cube.embedding_artifact import save_embeddings
from event_jepa_cube.exploit_twin import (
    detect_anomalies,
    find_cross_type_links,
    find_similar,
    load_digital_twin,
    probe_anomaly_score,
)
from event_jepa_cube.graph_loader import EntityGraph
from event_jepa_cube.jcube_bridge import BridgeConfig, describe_node, push_embeddings_to_mycelia, should_push_node
from event_jepa_cube.lora_encoder import RowSerializer
from event_jepa_cube.materializer import Materializer
from event_jepa_cube.scale_pipeline_v6 import V6Config, _pick_numeric_column
from event_jepa_cube.train_local import build_config, materialize_local


def _build_sqlite_ecommerce(path: Path) -> Path:
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            tier TEXT NOT NULL,
            bio TEXT
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            channel TEXT NOT NULL,
            created_at TEXT NOT NULL,
            total_amount REAL NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        );
        CREATE TABLE support_tickets (
            ticket_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_id INTEGER,
            opened_at TEXT NOT NULL,
            severity TEXT NOT NULL,
            notes TEXT,
            FOREIGN KEY (customer_id) REFERENCES customers(id),
            FOREIGN KEY (order_id) REFERENCES orders(order_id)
        );
        """
    )
    for cid in range(1, 16):
        tier = "enterprise" if cid % 3 == 0 else "growth"
        bio = f"Customer profile #{cid} operating distributed logistics and SaaS subscriptions across regions."
        con.execute("INSERT INTO customers VALUES (?, ?, ?)", (cid, tier, bio))

    oid = 100
    for cid in range(1, 16):
        for step in range(3):
            oid += 1
            day = 1 + (cid + step) % 27
            ts = f"2026-03-{day:02d}T10:{step * 15:02d}:00Z"
            channel = "api" if (oid % 2 == 0) else "web"
            amount = 49.5 * (1 + (cid % 4)) + step * 25.0
            con.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", (oid, cid, channel, ts, amount))
            if step == 2:
                tid = oid * 10
                t_ts = f"2026-03-{min(28, day + 1):02d}T14:00:00Z"
                note = f"Follow-up ticket for order {oid}: latency spike observed during checkout webhook dispatch."
                con.execute(
                    "INSERT INTO support_tickets VALUES (?, ?, ?, ?, ?, ?)", (tid, cid, oid, t_ts, "high", note)
                )
    con.commit()
    con.close()
    return path


def _build_duckdb_iot(path: Path) -> Path:
    con = duckdb.connect(str(path))
    con.execute(
        """
        CREATE SCHEMA iot;
        SET schema = 'iot';
        CREATE TABLE factories (
            factory_id INTEGER PRIMARY KEY,
            tenant_id VARCHAR NOT NULL,
            region VARCHAR NOT NULL,
            description VARCHAR
        );
        CREATE TABLE sensors (
            sensor_id VARCHAR PRIMARY KEY,
            factory_id INTEGER NOT NULL,
            tenant_id VARCHAR NOT NULL,
            sensor_kind VARCHAR NOT NULL,
            FOREIGN KEY (factory_id) REFERENCES factories(factory_id)
        );
        CREATE TABLE readings (
            reading_id BIGINT PRIMARY KEY,
            sensor_id VARCHAR NOT NULL,
            tenant_id VARCHAR NOT NULL,
            recorded_at TIMESTAMP NOT NULL,
            temperature_c DOUBLE NOT NULL,
            status VARCHAR NOT NULL,
            FOREIGN KEY (sensor_id) REFERENCES sensors(sensor_id)
        );
        """
    )
    con.execute(
        """
        INSERT INTO factories VALUES
            (1, 'plant_a', 'us-east', 'Primary turbine assembly plant with automated thermal monitoring'),
            (2, 'plant_b', 'eu-west', 'Secondary precision robotics assembly facility');
        INSERT INTO sensors VALUES
            ('s-101', 1, 'plant_a', 'thermal'),
            ('s-102', 1, 'plant_a', 'vibration'),
            ('s-201', 2, 'plant_b', 'thermal');
        INSERT INTO readings VALUES
            (1, 's-101', 'plant_a', TIMESTAMP '2026-04-01 08:00:00', 71.5, 'ok'),
            (2, 's-101', 'plant_a', TIMESTAMP '2026-04-01 09:00:00', 89.2, 'warn'),
            (3, 's-102', 'plant_a', TIMESTAMP '2026-04-01 09:30:00', 64.0, 'ok'),
            (4, 's-201', 'plant_b', TIMESTAMP '2026-04-01 10:00:00', 95.8, 'alarm');
        """
    )
    con.close()
    return path


def test_universal_node_id_parser_handles_every_domain_and_convention() -> None:
    urn = jc.entity_scope("shop.sqlite", "main", "orders", ("order_id",)) + '["1042"]'
    p_urn = jc.parse_node_id(urn)
    assert p_urn.entity_type == "ORDERS"
    assert p_urn.entity_id == "1042"
    assert p_urn.scope == "shop.sqlite"
    assert p_urn.table == "orders"
    assert jc.matches_entity_type(urn, "orders")
    assert not jc.matches_entity_type(urn, "order_id")

    p_colon = jc.parse_node_id("acme/orders:991")
    assert p_colon.scope == "acme"
    assert p_colon.entity_type == "ORDERS"
    assert p_colon.entity_id == "991"
    assert jc.matches_entity_type("acme/orders:991", "ORDERS")

    # Multi-segment tenant scope with colon ID must preserve full scope
    p_multi = jc.parse_node_id("org/west/orders:1")
    assert p_multi.scope == "org/west"
    assert p_multi.entity_type == "ORDERS"
    assert p_multi.entity_id == "1"
    assert jc.matches_entity_type("org/west/orders:1", "ORDERS")

    # No false-positive substring match when entity_type is already cleanly parsed
    assert not jc.matches_entity_type("customer_order_1", "ORDER")
    assert jc.matches_entity_type("customer_order_1", "CUSTOMER")

    p_path = jc.parse_node_id("eu-west/sensor/s-42")
    assert p_path.scope == "eu-west"
    assert p_path.entity_type == "SENSOR"
    assert p_path.entity_id == "s-42"

    p_us = jc.parse_node_id("tenant1/account_8841")
    assert p_us.scope == "tenant1"
    assert p_us.entity_type == "ACCOUNT"
    assert p_us.entity_id == "8841"

    # Legacy healthcare format remains 100% supported
    p_leg = jc.parse_node_id("GHO-BRADESCO/ID_CD_INTERNACAO_123")
    assert p_leg.scope == "GHO-BRADESCO"
    assert p_leg.entity_type == "INTERNACAO"
    assert p_leg.entity_id == "123"
    assert jc.matches_entity_type("GHO-BRADESCO/ID_CD_INTERNACAO_123", "INTERNACAO")

    # RowSerializer strips generic prefixes cleanly
    assert RowSerializer.shorten_table("fact_orders") == "orders"
    assert RowSerializer.shorten_table("dim_customers") == "customers"
    assert RowSerializer.shorten_table("orders") == "orders"
    assert RowSerializer.shorten_table("agg_tb_legacy") == "legacy"


def test_sqlite_ecommerce_end_to_end_materialization_rust_fit_twin_materializer_and_graph(tmp_path: Path) -> None:
    db_file = _build_sqlite_ecommerce(tmp_path / "shop.sqlite")

    # 1. Zero-config schema discovery on SQLite (PRAGMA PK/FK + ISO-8601 text timestamps)
    schema = jc.discover_database_schema(db_file)
    assert schema.transport in ("sqlite3", "adbc-sqlite", "duckdb-sqlite")
    assert set(t.name for t in schema.tables) == {"customers", "orders", "support_tickets"}
    orders_spec = schema.table_map["orders"]
    assert orders_spec.primary_key == ("order_id",)
    assert orders_spec.timestamp_column == "created_at"
    assert orders_spec.numeric_column == "total_amount"
    assert any(fk.to_table == "customers" and fk.from_columns == ("customer_id",) for fk in orders_spec.foreign_keys)

    # 2. Universal graph materialization (scoped & URN modes + Parquet persistence)
    out_dir = tmp_path / "mat_out"
    mat = jc.materialize_database_graph(db_file, output_dir=out_dir, id_format="scoped")
    assert mat.n_edges > 0
    assert mat.n_nodes > 0
    assert mat.ontology.num_rows > 0
    assert mat.edges.schema.names == ["subject_id", "predicate", "object_id", "t_epoch", "numeric_value", "scope_id"]
    assert mat.edges_path is not None and Path(mat.edges_path).is_file()
    assert mat.ontology_path is not None and Path(mat.ontology_path).is_file()
    # Verify FK edges connect `orders:<id>` directly to `customers:<id>` (not isolated attribute nodes!)
    objs = set(mat.edges.column("object_id").to_pylist())
    subjs = set(mat.edges.column("subject_id").to_pylist())
    assert "customers:1" in objs
    assert "orders:101" in subjs
    assert any(t > 1_700_000_000.0 for t in mat.edges.column("t_epoch").to_pylist())
    assert any(v > 0.0 for v in mat.edges.column("numeric_value").to_pylist())

    # 3. Causal cutoff truncation with `scope_columns` blocks 2-hop sibling edges on e-commerce
    mat_scoped = jc.materialize_database_graph(
        db_file, id_format="scoped", scope_columns={"support_tickets": "order_id"}
    )
    # Order 103 happened on 2026-03-04T10:30:00Z; its support ticket (1030) opened a day later (2026-03-05).
    # Without scope_col, ticket -> customer edge would survive an order-103 cutoff;
    # WITH scope_col="scope_id", it is blocked!
    order_103_cutoff = datetime.datetime(2026, 3, 4, 10, 30, tzinfo=datetime.UTC).timestamp()
    trunc_unscoped = jc.truncate_graph_at_cutoffs(mat_scoped.edges, {"orders:103": order_103_cutoff}, scope_col=None)
    trunc_scoped = jc.truncate_graph_at_cutoffs(
        mat_scoped.edges, {"orders:103": order_103_cutoff}, scope_col="scope_id"
    )
    assert any(
        s == "support_tickets:1030" and o == "customers:1"
        for s, o in zip(
            trunc_unscoped.column("subject_id").to_pylist(), trunc_unscoped.column("object_id").to_pylist(), strict=True
        )
    )
    assert not any(s == "support_tickets:1030" for s in trunc_scoped.column("subject_id").to_pylist())

    # 4. Pure-Rust graph training (zero torch) directly on SQLite-materialized edges
    fit = jc.train_graph(mat.edges, dim=16, epochs=2, seed=42)
    assert fit.embeddings.num_rows == mat.n_nodes
    assert fit.after["pair_accuracy"] > 0.5

    # 5. Domain-agnostic chronological probe evaluation (zero sklearn)
    node_ids = fit.embeddings.column("node_id").to_pylist()
    emb_col = fit.embeddings.column("embedding").combine_chunks()
    emb_mat = emb_col.values.to_numpy(zero_copy_only=False).reshape(len(node_ids), 16).astype(np.float64)
    emb_map = {str(nid): emb_mat[i] for i, nid in enumerate(node_ids)}
    order_nodes = sorted(n for n in emb_map if n.startswith("orders:"))
    order_times = [float(i) * 3600.0 for i in range(len(order_nodes))]
    order_labels = [float(i % 2) for i in range(len(order_nodes))]
    probe = jc.evaluate_temporal_probe(
        order_nodes, order_times, order_labels, emb_map, task="classification", backend="linear", n_bootstrap=50
    )
    assert probe["backend"] == "linear"
    assert probe["n_train"] + probe["n_test"] == len(order_nodes)

    # 6. DigitalTwin works directly on SQLite with zero fake `agg_tb_` prefixes or hospital descriptions
    with DigitalTwin(db_file) as twin:
        snap = twin.build(profile_columns=True, discover_fks=True)
        assert snap.total_tables == 3
        assert snap.tables["orders"].has_timestamps is True
        assert "orders" in snap.domain_groups
        assert snap.domain_groups["orders"].prefix == "orders"
        assert "Hospital" not in snap.domain_groups["orders"].description
        assert any(fk.from_table == "orders" and fk.to_table == "customers" for fk in snap.foreign_keys)

    # 7. Materializer works directly on SQLite with zero `ID_CD_*` columns
    with Materializer(db_file, embedding_dim=16) as m:
        ttables = m.scan()
        assert any(t.name == "orders" and t.entity_type == "CUSTOMER" for t in ttables)
        mres = m.materialize("CUSTOMER", limit_entities=5)
        assert mres.entities_found == 5
        mres = m.process(mres, num_prediction_steps=2)
        assert len(mres.representations) == 5

    # 8. EntityGraph works directly on SQLite without hardcoded CORE_ENTITIES
    with EntityGraph(db_file) as eg:
        eg.discover()
        ctx = eg.load_context("customer_id", "1")
        assert len(ctx.events) >= 3
        assert "order_id" in ctx.related_ids

    # 9. jcube_bridge pushes ALL non-hospital nodes when key_types=None
    class _MemStore:
        def __init__(self) -> None:
            self.pushed: dict[str, list[float]] = {}

        def ensure_collection(self, _name: str, *, dimension: int, modality: str = "tabular") -> None:
            assert dimension == 16 and modality == "tabular"

        def store_vectors(self, _collection: str, vectors: dict[str, list[float]], **_kwargs: Any) -> dict[str, Any]:
            self.pushed.update(vectors)
            return {"inserted": len(vectors)}

        def search_similar(self, _collection: str, **_kwargs: Any) -> dict[str, Any]:
            return {"matches": []}

    store = _MemStore()
    bcfg = BridgeConfig(
        base_url="http://localhost",
        api_key="k",
        namespace="shop",
        collection="shop_embeddings",
        filter_tag="graph_node",
        batch_size=100,
        graph_path=str(mat.edges_path),
        weights_path="/unused",
        tenant_id="acme",
        repo="shop",
        rev="v1",
        key_types=None,
    )
    assert should_push_node("orders:101") is True
    assert describe_node("orders:101").entity_type == "ORDERS"
    summary = push_embeddings_to_mycelia(store, bcfg, node_ids, emb_mat.tolist())
    assert summary["selected"] == len(node_ids)
    assert summary["inserted"] == len(node_ids)

    # 10. exploit_twin loads & queries non-hospital keyed Arrow embeddings cleanly
    weights_path = tmp_path / "shop_weights.arrow"
    save_embeddings(fit.embeddings, weights_path)
    t_idx = load_digital_twin(str(mat.edges_path), str(weights_path))
    assert "ORDERS" in t_idx.entity_type_mask
    assert "CUSTOMERS" in t_idx.entity_type_mask
    sim = find_similar(t_idx, "orders:101", k=3, same_type=True)
    assert len(sim) == 3 and all(name.startswith("orders:") for name, _ in sim)
    anoms = detect_anomalies(t_idx, "orders", top_n=3)
    assert len(anoms) == 3
    cross = find_cross_type_links(t_idx, "orders:101", target_type="customers", k=3)
    assert len(cross) == 3 and all(name.startswith("customers:") for name, _ in cross)
    anom_probe = probe_anomaly_score(t_idx, entity_type="orders")
    assert anom_probe.n_test == 45


def test_duckdb_multi_schema_iot_tenant_filtering_and_catalogless_train_local(tmp_path: Path) -> None:
    # Intentionally name the DuckDB file `iot.duckdb` matching schema `iot` to verify 3-part catalog.schema.table SQL.
    db_file = _build_duckdb_iot(tmp_path / "iot.duckdb")

    # Multi-schema + generic tenant_column filtering (`plant_a` only)
    mat_a = jc.materialize_database_graph(
        db_file,
        id_format="urn",
        tenant_column="tenant_id",
        scope_filter="plant_a",
    )
    assert mat_a.n_edges > 0
    assert all("plant_b" not in s for s in mat_a.edges.column("subject_id").to_pylist())
    assert any("plant_a" in s for s in mat_a.edges.column("subject_id").to_pylist())
    assert any(abs(v - 89.2) < 1e-3 for v in mat_a.edges.column("numeric_value").to_pylist())

    # train_local.materialize_local works WITHOUT any ai_friendly_catalog.json (even across distinct output dirs)!
    out_edges = tmp_path / "edges_out" / "v6_iot.parquet"
    out_onto = tmp_path / "onto_out" / "v6_iot_onto.parquet"
    stats = materialize_local(
        catalog_path="",
        db_path=str(db_file),
        output_path=str(out_edges),
        ontology_output_path=str(out_onto),
        scope_filter="plant_a",
        tenant_column="tenant_id",
    )
    assert stats["n_edges"] == mat_a.n_edges
    assert pq.read_table(out_edges).num_rows == mat_a.n_edges
    assert pq.read_table(out_onto).num_rows == mat_a.ontology.num_rows

    # scope_filter without tenant_column fails fast rather than silently returning 0 edges
    with pytest.raises(ValueError, match="tenant_column"):
        jc.materialize_database_graph(db_file, scope_filter="plant_a")

    # Dialect-aware identifier quoting (backticks for non-DuckDB BigQuery/MySQL; double-quotes for DuckDB/Postgres)
    bq_conn = jc.DatabaseConnector(
        uri="bigquery://proj/ds", scheme="bigquery", transport="adbc", is_arrow_native=True, backend_handle=None
    )
    assert bq_conn.sql_table_ref("events", schema="analytics") == "`analytics`.`events`"
    duck_mysql = jc.DatabaseConnector(
        uri="mysql://h/db",
        scheme="mysql",
        transport="duckdb-mysql",
        is_arrow_native=True,
        backend_handle=None,
        attached_alias="src",
    )
    assert duck_mysql.sql_table_ref("orders", schema="shop") == '"src"."shop"."orders"'

    # V6Config.scope_filter & generic _pick_numeric_column
    cfg = V6Config(scope_filter="plant_a")
    assert cfg.hospital_filter == "plant_a"
    assert (
        _pick_numeric_column(
            ["reading_id", "temperature_c"], col_types={"reading_id": "BIGINT", "temperature_c": "DOUBLE"}
        )
        == "temperature_c"
    )
    assert _pick_numeric_column(["order_id", "total_amount", "qty"]) == "total_amount"


def test_in_memory_arrow_fintech_inferred_fks_and_parquet_csv_supply_chain(tmp_path: Path) -> None:
    # 1. In-memory Arrow tables with NO declared SQL constraints -> automatic FK inference!
    accounts = pa.table({"id": [1, 2, 3], "segment": ["retail", "vip", "smb"]})
    merchants = pa.table({"id": [10, 20], "category": ["cloud", "travel"]})
    transactions = pa.table(
        {
            "tx_id": [1001, 1002, 1003, 1004],
            "account_id": [1, 1, 2, 3],
            "merchant_id": [10, 20, 10, 20],
            "event_ts": [
                datetime.datetime(2026, 5, 1, 10, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 5, 1, 11, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 5, 2, 9, 0, tzinfo=datetime.UTC),
                datetime.datetime(2026, 5, 3, 14, 0, tzinfo=datetime.UTC),
            ],
            "amount": [125.0, 420.5, 19.99, 980.0],
        }
    )

    mat = jc.materialize_database_graph(
        {"accounts": accounts, "merchants": merchants, "transactions": transactions},
        id_format="scoped",
    )
    tx_spec = mat.schema.table_map["transactions"]
    fk_targets = {(fk.from_columns, fk.to_table) for fk in tx_spec.foreign_keys}
    assert (("account_id",), "accounts") in fk_targets
    assert (("merchant_id",), "merchants") in fk_targets
    assert "accounts:1" in set(mat.edges.column("object_id").to_pylist())
    assert "merchants:10" in set(mat.edges.column("object_id").to_pylist())
    fit = jc.train_graph(mat.edges, dim=8, epochs=2, seed=7)
    assert fit.embeddings.num_rows == mat.n_nodes

    # 2. Parquet & CSV single-file supply-chain sources
    shipments = pa.table(
        {
            "shipment_id": ["SHP-1", "SHP-2", "SHP-3"],
            "carrier_code": ["DHL", "UPS", "DHL"],
            "origin_port": ["RTM", "SGP", "RTM"],
            "event_time": ["2026-06-01T00:00:00Z", "2026-06-02T00:00:00Z", "2026-06-03T00:00:00Z"],
            "weight": [1200.0, 850.5, 2400.0],
        }
    )
    pq_file = tmp_path / "shipments.parquet"
    csv_file = tmp_path / "shipments.csv"
    pq.write_table(shipments, pq_file)
    pa_csv.write_csv(shipments, csv_file)

    mat_pq = jc.materialize_database_graph(pq_file, id_format="scoped")
    mat_csv = jc.materialize_database_graph(csv_file, id_format="scoped")
    assert mat_pq.n_edges == mat_csv.n_edges > 0
    assert any(t > 1_700_000_000.0 for t in mat_csv.edges.column("t_epoch").to_pylist())


def test_generic_dbapi_connection_works_without_duckdb_or_sqlite_shortcut(tmp_path: Path) -> None:
    db_file = _build_sqlite_ecommerce(tmp_path / "generic_dbapi.sqlite")
    raw_con = sqlite3.connect(str(db_file))
    try:
        # Force generic DB-API 2.0 transport (`dbapi_connection=raw_con`)
        with jc.connect("sqlite://custom", dbapi_connection=raw_con) as db:
            assert db.transport == "dbapi"
            mat = jc.materialize_database_graph(db, id_format="scoped")
            assert mat.transport == "dbapi"
            assert mat.n_edges > 0
            assert "customers:1" in set(mat.edges.column("object_id").to_pylist())
            with DigitalTwin(db) as twin:
                snap = twin.build(profile_columns=True, discover_fks=True)
                assert snap.total_tables == 3
    finally:
        raw_con.close()


def test_twin_api_works_on_sqlite_and_non_hospital_embeddings(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from event_jepa_cube.twin_api import _load_embeddings, app, configure_runtime, reset_runtime_state

    db_file = _build_sqlite_ecommerce(tmp_path / "api_shop.sqlite")
    mat = jc.materialize_database_graph(db_file, output_dir=tmp_path / "api_out", id_format="scoped")
    fit = jc.train_graph(mat.edges, dim=8, epochs=2, seed=42)
    weights_path = tmp_path / "api_weights.arrow"
    save_embeddings(fit.embeddings, weights_path)

    configure_runtime(
        mode="local", allow_connect=True, require_explicit_db=False, allowed_db_roots=[], reset_state=True
    )
    try:
        _load_embeddings(graph_path=str(mat.edges_path), weights_path=str(weights_path))
        with TestClient(app) as client:
            # 1. Entity timeline on SQLite e-commerce table (zero hospital names!)
            tl = client.get("/twin/entity/CUSTOMER/1", params={"db_path": str(db_file), "run_jepa": True})
            assert tl.status_code == 200
            assert tl.json()["entities_found"] == 1

            # 2. Anomalies endpoint on `ORDERS` entity type (colon-scoped IDs!)
            anom = client.get("/twin/anomalies/ORDERS", params={"top": 5})
            assert anom.status_code == 200
            payload = anom.json()
            assert payload["total_nodes"] == 45
            assert all(row["node_id"].startswith("orders:") for row in payload["anomalies"])

            # 3. Similar endpoint filtering by `entity_type=ORDERS`
            sim = client.get("/twin/similar/orders:101", params={"k": 3, "entity_type": "ORDERS"})
            assert sim.status_code == 200
            assert len(sim.json()["matches"]) == 3

            # 4. Vector search endpoint uses universal matches_entity_type (case-insensitive)
            q_vec = [0.1] * 8
            vsearch = client.post("/twin/search-vector", json={"vector": q_vec, "k": 3, "entity_type": "ORDERS"})
            assert vsearch.status_code == 200
            vmatches = vsearch.json()["matches"]
            assert len(vmatches) == 3
            assert all(m["node_id"].startswith("orders:") for m in vmatches)

            # 5. Legacy anomaly alias forwards `scope` parameter cleanly
            alias_anom = client.get("/twin/embedding/anomalies/orders", params={"top": 3, "scope": "orders:"})
            assert alias_anom.status_code == 200
            assert len(alias_anom.json()["anomalies"]) == 3
    finally:
        reset_runtime_state()


def test_null_and_corrupt_timestamps_never_forged_to_zero_and_time64_excluded() -> None:
    """INV-007: missing/corrupt timestamps never become 0.0 (1970-01-01) and time64 is not a Unix epoch."""
    import math

    events = pa.table(
        {
            "event_id": pa.array([1, 2, 3, 4], type=pa.int64()),
            "account_id": pa.array(["a1", "a1", "a2", "a2"]),
            "occurred_at": pa.array(["2026-05-01T10:00:00Z", None, "not-a-timestamp", "2026-05-05T10:00:00Z"]),
            "shift_start": pa.array([3600_000_000, 7200_000_000, 3600_000_000, 7200_000_000], type=pa.time64("us")),
            "amount": pa.array([10.0, 999.0, 888.0, 20.0], type=pa.float64()),
        }
    )
    accounts = pa.table({"account_id": pa.array(["a1", "a2"]), "tier": pa.array(["gold", "silver"])})

    # time64("us") must NOT be misclassified as a temporal Unix epoch column
    schema = jc.discover_database_schema({"events": events, "accounts": accounts})
    ev_spec = schema.table_map["events"]
    assert ev_spec.timestamp_column == "occurred_at"
    assert next(c for c in ev_spec.columns if c.name == "shift_start").role != "temporal"

    # Default policy ("drop") skips edges on rows with NULL/unparseable timestamps instead of forging 0.0
    mat_drop = jc.materialize_database_graph({"events": events, "accounts": accounts}, id_format="scoped")
    ev_edges_drop = mat_drop.edges.filter(pa.compute.starts_with(mat_drop.edges.column("subject_id"), "events:"))
    drop_ids = sorted(ev_edges_drop.column("subject_id").to_pylist())
    assert drop_ids == ["events:1", "events:4"]
    assert all(t > 1_700_000_000.0 for t in ev_edges_drop.column("t_epoch").to_pylist())

    # "nan" policy emits NaN (never 0.0), so causal truncation strictly rejects those rows!
    mat_nan = jc.materialize_database_graph(
        {"events": events, "accounts": accounts}, id_format="scoped", null_timestamp_policy="nan"
    )
    ev_edges_nan = mat_nan.edges.filter(pa.compute.starts_with(mat_nan.edges.column("subject_id"), "events:"))
    nan_rows = [
        s
        for s, t in zip(
            ev_edges_nan.column("subject_id").to_pylist(), ev_edges_nan.column("t_epoch").to_pylist(), strict=True
        )
        if math.isnan(t)
    ]
    assert sorted(nan_rows) == ["events:2", "events:3"]
    cutoff = datetime.datetime(2026, 5, 2, tzinfo=datetime.UTC).timestamp()
    trunc = jc.truncate_graph_at_cutoffs(mat_nan.edges, {"accounts:a1": cutoff}, require_finite_time=True)
    # Row 2 (NULL timestamp -> NaN, account a1) MUST be rejected by causal truncation!
    trunc_ids = trunc.column("subject_id").to_pylist()
    assert "events:2" not in trunc_ids
    assert "events:1" in trunc_ids


def test_tenant_scoped_fact_joins_unscoped_shared_dimension_table() -> None:
    """INV-013: tenant-scoped facts referencing shared unscoped dimension tables must emit matching node IDs."""
    products = pa.table(
        {
            "product_id": ["p1", "p2"],
            "category": ["hardware", "software"],
            "description": [
                "Industrial thermal sensor module with stainless housing and calibration certificate",
                "Enterprise telemetry streaming platform license with high-availability failover",
            ],
        }
    )
    orders = pa.table(
        {
            "order_id": [1, 2, 3],
            "tenant_id": ["acme", "acme", "globex"],
            "product_id": ["p1", "p2", "p1"],
            "created_at": ["2026-05-01T00:00:00Z", "2026-05-02T00:00:00Z", "2026-05-03T00:00:00Z"],
            "amount": [120.0, 250.0, 99.0],
        }
    )

    mat = jc.materialize_database_graph(
        {"products": products, "orders": orders},
        id_format="scoped",
        tenant_column="tenant_id",
        scope_filter="acme",
    )
    subjs = set(mat.edges.column("subject_id").to_pylist())
    objs = set(mat.edges.column("object_id").to_pylist())
    onto_ids = set(mat.ontology.column("node_id").to_pylist())

    # Tenant filter excludes globex while retaining shared unscoped products
    assert "acme/orders:1" in subjs
    assert "globex/orders:3" not in subjs
    assert "products:p1" in subjs
    assert "products:p1" in onto_ids
    # FK edge from acme/orders:1 MUST point to `products:p1` (NOT disconnected `acme/products:p1`)
    assert "products:p1" in objs
    assert "acme/products:p1" not in objs

    # Opt-out: include_unscoped_tables=False skips unscoped tables cleanly
    mat_strict = jc.materialize_database_graph(
        {"products": products, "orders": orders},
        id_format="scoped",
        tenant_column="tenant_id",
        scope_filter="acme",
        include_unscoped_tables=False,
    )
    assert "products:p1" not in set(mat_strict.edges.column("subject_id").to_pylist())
    assert "products:p1" in set(mat_strict.edges.column("object_id").to_pylist())


def test_multi_schema_same_table_name_collision_and_non_pk_unique_fk_and_composite_fk(tmp_path: Path) -> None:
    """INV-013: same-named tables across schemas never collide; non-PK UNIQUE & composite FKs stay exact."""
    db_file = tmp_path / "corp.duckdb"
    con = duckdb.connect(str(db_file))
    con.execute(
        """
        CREATE SCHEMA sales;
        CREATE SCHEMA hr;
        CREATE TABLE sales.users (
            user_id INTEGER PRIMARY KEY,
            sku_code VARCHAR UNIQUE,
            region VARCHAR
        );
        CREATE TABLE hr.users (
            user_id INTEGER PRIMARY KEY,
            dept VARCHAR
        );
        CREATE TABLE sales.orders (
            order_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            ref_sku VARCHAR,
            created_at TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES sales.users(user_id)
        );
        CREATE TABLE hr.reviews (
            review_id INTEGER PRIMARY KEY,
            user_id INTEGER,
            reviewed_at TIMESTAMP
        );
        INSERT INTO sales.users VALUES (1, 'SKU-A', 'north');
        INSERT INTO hr.users VALUES (1, 'engineering');
        INSERT INTO sales.orders VALUES (10, 1, 'SKU-A', TIMESTAMP '2026-05-01 10:00:00');
        INSERT INTO hr.reviews VALUES (20, 1, TIMESTAMP '2026-05-02 10:00:00');
        """
    )
    con.close()

    mat = jc.materialize_database_graph(
        db_file,
        id_format="urn",
        foreign_keys={"sales.orders": [("ref_sku", "sales.users", "sku_code")]},
    )
    edges_py = mat.edges.to_pylist()
    # sales.orders -> sales.users (NOT hr.users!)
    sales_fk_objs = [
        e["object_id"] for e in edges_py if '"sales","orders"' in e["subject_id"] and "user_id" in e["predicate"]
    ]
    assert sales_fk_objs and all('"sales","users"' in o for o in sales_fk_objs)
    assert not any('"hr","users"' in o for o in sales_fk_objs)

    # hr.reviews inferred FK -> hr.users (same schema preferred over sales.users!)
    hr_fk_objs = [
        e["object_id"] for e in edges_py if '"hr","reviews"' in e["subject_id"] and "user_id" in e["predicate"]
    ]
    assert hr_fk_objs and all('"hr","users"' in o for o in hr_fk_objs)

    # Non-PK UNIQUE target column `sku_code` MUST NOT be overwritten by PK `user_id`
    sku_objs = [
        e["object_id"] for e in edges_py if '"sales","orders"' in e["subject_id"] and "ref_sku" in e["predicate"]
    ]
    assert sku_objs and all('["sku_code"]]:["SKU-A"]' in o for o in sku_objs)

    # Composite FK via information_schema (PostgreSQL ANSI + MySQL) must NOT produce K^2 Cartesian product
    class _CompositeFkConnector(jc.DatabaseConnector):
        def __init__(self, scheme: str) -> None:
            super().__init__(
                uri=f"{scheme}://host/db",
                scheme=scheme,
                transport="adbc",
                is_arrow_native=True,
                backend_handle=None,
            )
            self.seen_sql: list[str] = []

        def query(self, sql: str, params: Any = None) -> pa.Table:
            self.seen_sql.append(sql)
            if "referential_constraints" in sql and self.scheme == "postgres":
                assert "position_in_unique_constraint = ref_kcu.ordinal_position" in sql
                return pa.table(
                    {
                        "constraint_name": ["fk_comp", "fk_comp"],
                        "column_name": ["org_id", "item_id"],
                        "table_schema": ["sales", "sales"],
                        "ref_schema": ["catalog", "catalog"],
                        "ref_table": ["items", "items"],
                        "ref_column": ["org_id", "id"],
                    }
                )
            if "referenced_table_name IS NOT NULL" in sql and self.scheme == "mysql":
                return pa.table(
                    {
                        "constraint_name": ["fk_comp", "fk_comp"],
                        "column_name": ["org_id", "item_id"],
                        "table_schema": ["shop", "shop"],
                        "referenced_table_schema": ["shop", "shop"],
                        "referenced_table_name": ["items", "items"],
                        "referenced_column_name": ["org_id", "id"],
                    }
                )
            raise RuntimeError("unsupported metadata view")

    pg = _CompositeFkConnector("postgres")
    pg_fks = pg.foreign_keys("orders", schema="sales")
    assert pg_fks == (("fk_comp", ("org_id", "item_id"), "catalog.items", ("org_id", "id")),)

    my = _CompositeFkConnector("mysql")
    my_fks = my.foreign_keys("orders", schema="shop")
    assert my_fks == (("fk_comp", ("org_id", "item_id"), "items", ("org_id", "id")),)


def test_train_local_build_config_syncs_scope_filter_and_v6_effective_scope(tmp_path: Path) -> None:
    cfg = build_config(
        '{"scope_filter": "plant_a", "epochs": 2}',
        artifact_dir=str(tmp_path / "art"),
        parquet=str(tmp_path / "edges.parquet"),
        ontology=str(tmp_path / "onto.parquet"),
    )
    assert cfg.scope_filter == "plant_a"
    assert cfg.hospital_filter == "plant_a"
    assert cfg.effective_scope_filter == "plant_a"

    # Even if mutated after construction, effective_scope_filter still honors scope_filter
    cfg2 = V6Config()
    cfg2.scope_filter = "tenant_z"
    assert cfg2.effective_scope_filter == "tenant_z"


def test_sql_dialect_portability_mysql_and_bigquery_and_materializer_scope_guard(tmp_path: Path) -> None:
    """INV-015: MySQL/BigQuery connectors emit dialect-safe quotes/casts and Materializer fails fast on bad scope."""

    class _RecordingDialectDB(jc.DatabaseConnector):
        def __init__(self, scheme: str) -> None:
            super().__init__(
                uri=f"{scheme}://host/db",
                scheme=scheme,
                transport="adbc",
                is_arrow_native=True,
                backend_handle=None,
            )
            self.queries: list[str] = []

        def table_entries(self, *, schema: str | None = None) -> list[tuple[str, str]]:
            return [("analytics", "events")]

        def primary_keys(self, table_name: str, *, schema: str | None = None) -> tuple[str, ...]:
            return ("event_id",)

        def foreign_keys(
            self, table_name: str, *, schema: str | None = None
        ) -> tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...]:
            return ()

        def query(self, sql: str, params: Any = None) -> pa.Table:
            self.queries.append(sql)
            if "SUM(cnt)" in sql or "DISTINCT" in sql:
                return pa.table({"eid": ["1", "2"]})
            if "COUNT(*) AS cnt" in sql:
                return pa.table({"cnt": [2]})
            return pa.table(
                {
                    "event_id": [1, 2],
                    "tenant_id": ["acme", "acme"],
                    "occurred_at": ["2026-05-01T00:00:00Z", "2026-05-02T00:00:00Z"],
                    "status": ["ok", "warn"],
                }
            )

    for scheme, expected_cast, expected_eid_cast in (
        ("mysql", "CAST(`tenant_id` AS CHAR)", "CAST(`event_id` AS CHAR)"),
        ("bigquery", "CAST(`tenant_id` AS STRING)", "CAST(`event_id` AS STRING)"),
    ):
        mock_db = _RecordingDialectDB(scheme)
        assert mock_db.quote_identifier("tenant_id") == "`tenant_id`"
        assert mock_db.cast_as_text_sql("`tenant_id`") == expected_cast
        mat = jc.materialize_database_graph(mock_db, id_format="scoped", tenant_column="tenant_id", scope_filter="acme")
        assert mat.n_edges > 0
        with Materializer(mock_db, embedding_dim=16, tenant_column="tenant_id") as mat_seq:
            res_seq = mat_seq.materialize("EVENT", limit_entities=5, scope_filter="acme")
            assert res_seq.entities_found == 2
        with EntityGraph(mock_db, tenant_column="tenant_id") as eg:
            eg.discover()
            ctxs = eg.load_all_contexts("event_id", limit_entities=5)
            assert len(ctxs) == 2
        with DigitalTwin(mock_db, tenant_column="tenant_id") as dt:
            snap = dt.build(profile_columns=True, discover_fks=False)
            assert snap.total_tables == 1
        assert any(expected_cast in q and "`analytics`.`events`" in q for q in mock_db.queries)
        assert any(expected_eid_cast in q for q in mock_db.queries)
        assert not any('"' in q for q in mock_db.queries), f"Unexpected double-quote in {scheme} SQL: {mock_db.queries}"
        assert not any("AS VARCHAR" in q for q in mock_db.queries), f"Unexpected VARCHAR in {scheme}: {mock_db.queries}"

    # Materializer must fail fast (never silently drop scope filter) if tenant column is absent
    db_file = _build_sqlite_ecommerce(tmp_path / "no_tenant.sqlite")
    with Materializer(str(db_file), embedding_dim=16, tenant_column="nonexistent_tenant") as m:
        with pytest.raises(ValueError, match="nonexistent_tenant"):
            m.materialize("CUSTOMER", limit_entities=5, scope_filter="acme")


def test_universal_sqlite_pipeline_never_loads_torch(tmp_path: Path) -> None:
    """INV-002: universal schema discovery + graph materialization + Rust train_graph stays 100% torchless."""
    db_file = _build_sqlite_ecommerce(tmp_path / "torchless.sqlite")
    code = (
        "import sys\n"
        "import event_jepa_cube as jc\n"
        f"mat = jc.materialize_database_graph({str(db_file)!r}, id_format='urn')\n"
        "fit = jc.train_graph(mat.edges, dim=8, epochs=1, seed=1)\n"
        "assert fit.embeddings.num_rows == mat.n_nodes > 0\n"
        "assert 'torch' not in sys.modules, 'torch must not be imported on universal native path'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=60)
    assert proc.returncode == 0, f"Torchless universal pipeline failed:\n{proc.stdout}\n{proc.stderr}"


def test_visual_capabilities_tutorial_runs_torchless_and_emits_valid_html(tmp_path: Path) -> None:
    """Visual capabilities tutorial executes all 8 tracks live with zero torch and valid offline HTML."""
    import json
    import re

    script = Path(__file__).resolve().parent.parent / "examples" / "visual_capabilities_tutorial.py"
    out_html = tmp_path / "tutorial.html"
    proc = subprocess.run(
        [sys.executable, str(script), "--out", str(out_html)],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert proc.returncode == 0, f"Tutorial script failed:\n{proc.stdout}\n{proc.stderr}"
    text = out_html.read_text(encoding="utf-8")
    m = re.search(r'<script id="jcube-live-data" type="application/json">(.*?)</script>', text, re.S)
    assert m is not None
    payload = json.loads(m.group(1))
    assert payload["meta"]["torch_loaded"] is False
    assert payload["track4_causal_eval"]["ticket_501_leaked_without_scope_col"] is True
    assert payload["track4_causal_eval"]["ticket_501_leaked_with_scope_col"] is False
    p3b = payload["track3b_zeroshot_pillars"]
    assert p3b["density"] is not None and len(p3b["density"]["pit_bins"]) == 10
    assert p3b["density"]["selected_family"] in ("pareto", "lognormal", "student_t")
    assert len(p3b["density"]["family_comparison"]) == 4
    assert len(p3b["density"]["per_feature_families"]) == 5
    ch3b_fams = {fv["selected_family"] for fv in p3b["density"]["per_feature_families"]}
    assert {"pareto", "lognormal", "student_t"}.issubset(ch3b_fams)
    assert p3b["density"]["scft_diagnostics"]["kappa_100"] >= 0.0
    assert p3b["classification"] is not None and p3b["classification"]["accuracy"] > 0.5
    assert p3b["forecast"] is not None and len(p3b["forecast"]["q50"]) == p3b["forecast"]["horizon"]
    assert 'id="ch3b"' in text and "__SLOT_" not in text
    assert not re.search(r'<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["\']https?://', text, re.I)


def test_folder_of_mixed_datasets_concatenated_ids_and_pure_numeric_fallback(tmp_path: Path) -> None:
    """Folders of CSV/Parquet/JSONL files mount as relational tables, infer camelCase *id FKs, and bin numeric CSVs."""
    folder = tmp_path / "telemetry_folder"
    folder.mkdir()
    pa_csv.write_csv(
        pa.table({"deviceid": [1, 2], "zone": ["north", "south"]}),
        folder / "device.csv",
    )
    pq.write_table(
        pa.table(
            {
                "readingid": [10, 11, 12],
                "deviceid": [1, 1, 2],
                "recorded_at": ["2026-06-01T00:00:00Z", "2026-06-02T00:00:00Z", "2026-06-03T00:00:00Z"],
                "temp": [61.2, 85.4, 72.1],
            }
        ),
        folder / "reading.parquet",
    )

    mat = jc.materialize_database_graph(folder, id_format="scoped")
    assert mat.n_tables == 2
    assert mat.n_edges > 0
    reading_spec = mat.schema.table_map["reading"]
    assert reading_spec.primary_key == ("readingid",)
    assert any(fk.from_columns == ("deviceid",) and fk.to_table == "device" for fk in reading_spec.foreign_keys)
    assert "device:1" in set(mat.edges.column("object_id").to_pylist())

    # Pure-numeric CSV (no ID or categorical cols) synthesizes quartile-binned graph edges cleanly
    num_csv = tmp_path / "sensors_only.csv"
    pa_csv.write_csv(
        pa.table(
            {
                "date": ["2026-06-01 00:00:00", "2026-06-01 01:00:00", "2026-06-01 02:00:00", "2026-06-01 03:00:00"],
                "ch_a": [1.0, 2.5, 4.0, 9.5],
                "ch_b": [10.0, 11.0, 15.0, 20.0],
            }
        ),
        num_csv,
    )
    mat_num = jc.materialize_database_graph(num_csv, id_format="scoped")
    assert mat_num.n_edges == 8  # 4 rows x 2 numeric quartile-binned channels
    assert "sensors_only" in mat_num.schema.table_map


def test_visual_workbench_http_upload_folder_and_traversal_guard(tmp_path: Path) -> None:
    """Live workbench server streams uploaded folder files, rejects traversal, and analyzes zero-torch."""
    import importlib.util
    import json
    import threading
    import urllib.error
    import urllib.request

    wb_path = Path(__file__).resolve().parent.parent / "examples" / "visual_workbench.py"
    spec = importlib.util.spec_from_file_location("visual_workbench_test_mod", wb_path)
    assert spec is not None and spec.loader is not None
    wb_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wb_mod)

    server = wb_mod.start_workbench_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            page = resp.read().decode("utf-8")
            assert "__JCUBE_LIVE_API__ = true" in page

        # Create upload session
        req_s = urllib.request.Request(f"{base}/api/session", method="POST")
        with urllib.request.urlopen(req_s) as resp:
            sid = json.loads(resp.read().decode("utf-8"))["session_id"]

        # Reject path traversal strictly
        bad_req = urllib.request.Request(
            f"{base}/api/session/{sid}/file?relpath=../../etc/passwd",
            data=b"nope",
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400

        # Upload a 2-file folder (CSV + CSV with numeric measures & label) and run full live analysis
        csv_bytes = b"accountid,tier\n1,gold\n2,silver\n3,gold\n"
        tx_rows = ["txid,accountid,occurred_at,amount,fee,status"] + [
            (
                f"{i},{(i % 3) + 1},2026-06-{(i % 28) + 1:02d}T10:00:00Z,"
                f"{100.0 + (i * 3.5) + (900.0 if i == 95 else 0.0)},"
                f"{2.5 + (i % 7) * 0.8 + (35.0 if i % 4 == 0 else 0.0)},"
                f"{'flagged' if (i % 4 == 0) else 'settled'}"
            )
            for i in range(1, 121)
        ]
        tx_bytes = ("\n".join(tx_rows) + "\n").encode("utf-8")

        for rel, raw in (("demo_dir/account.csv", csv_bytes), ("demo_dir/tx.csv", tx_bytes)):
            u_req = urllib.request.Request(
                f"{base}/api/session/{sid}/file?relpath={rel}",
                data=raw,
                method="POST",
            )
            with urllib.request.urlopen(u_req) as resp:
                assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        a_req = urllib.request.Request(
            f"{base}/api/session/{sid}/analyze",
            data=json.dumps({"label": "demo_dir/", "max_rows_per_table": 200, "dim": 8, "epochs": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(a_req) as resp:
            report = json.loads(resp.read().decode("utf-8"))
        assert report["n_tables"] == 2
        assert report["n_edges"] > 0
        assert report["n_nodes"] > 0
        assert len(report["embed_points"]) > 0
        assert len(report["tail_profiles"]) >= 1
        assert len(report["evt_channels"]) >= 1
        assert report["causal_check"]["has_temporal_edges"] is True
        # All 3 zero-shot ML pillars execute live on the uploaded folder (zero torch)
        assert report["zeroshot_density"] is not None
        assert len(report["zeroshot_density"]["pdf_heavy"]) == 60
        assert len(report["zeroshot_density"]["pdf_pareto"]) == 60
        assert len(report["zeroshot_density"]["pdf_lognormal"]) == 60
        assert len(report["zeroshot_density"]["pdf_student_t"]) == 60
        assert report["zeroshot_density"]["selected_family"] in ("pareto", "lognormal", "student_t")
        assert len(report["zeroshot_density"]["family_comparison"]) == 4
        assert "kappa_100" in report["zeroshot_density"]["scft_diagnostics"]
        assert report["zeroshot_classification"] is not None
        assert report["zeroshot_classification"]["target_column"] == "status"
        assert report["zeroshot_classification"]["roc_auc"] is not None
        assert len(report["classification_targets"]) >= 1
        assert len(report["zeroshot_forecasts"]) >= 1
        assert len(report["zeroshot_forecasts"][0]["q50"]) == report["zeroshot_forecasts"][0]["horizon"]
        assert len(report["forecast_channels"]) >= 1
        # Dynamic plain-English executive brief & multi-table ERP topology populated for any user source
        brief = report["executive_brief"]
        assert brief["headline"] and len(brief["what_happened"]) >= 3 and len(brief["why_it_is_good"]) >= 2
        assert all(k in brief["pillar_notes"] for k in ("density", "classification", "forecast"))
        topo = report["erp_topology"]
        assert topo is not None and topo["total_tables"] == 2 and topo["max_join_depth"] >= 1
        assert len(topo["hub_tables"]) >= 1 and len(topo["top_hub_entities"]) >= 1
        # Verify server /api/health reports cleanly and fresh workbench import stays strictly torchless (INV-002)
        with urllib.request.urlopen(f"{base}/api/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True and health["live_backend"] is True
    finally:
        server.shutdown()
        server.server_close()

    # Subprocess check: importing & initializing workbench never loads torch (even though earlier pytest tests did)
    torchless_check = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(wb_path.parent)!r}); "
        "import visual_workbench as wb; "
        "assert 'torch' not in sys.modules; "
        "assert wb.discover_local_presets() is not None; "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", torchless_check], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Workbench loaded torch unexpectedly:\n{proc.stderr}"


def test_legacy_erp_sqlite_resilience_cp1252_tsql_views_and_dynamic_types(tmp_path: Path) -> None:
    """Real legacy ERP SQLite quirks (T-SQL [...] views, CP1252 bytes, float-in-INTEGER) ingest cleanly."""
    db_path = tmp_path / "legacy_erp.sqlite"
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE "Order Details" (
            order_id INTEGER NOT NULL,
            sku_id INTEGER NOT NULL,
            standard_cost INTEGER NOT NULL,
            customer_name TEXT NOT NULL,
            PRIMARY KEY (order_id, sku_id)
        );
        CREATE TABLE products (
            sku_id INTEGER PRIMARY KEY,
            category TEXT NOT NULL
        );
        CREATE VIEW [Alphabetical List] AS SELECT * FROM [Order Details];
        """
    )
    con.execute("INSERT INTO products VALUES (10, 'Industrial'), (20, 'Medical')")
    # Store float in INTEGER column + raw CP1252 bytes with SQLite TEXT affinity (like AdventureWorks)
    con.execute(
        "INSERT INTO \"Order Details\" VALUES (1, 10, 1059.31, CAST(X'4672616ee76f6973204d6f6e7472e9616c' AS TEXT))"
    )
    con.execute("INSERT INTO \"Order Details\" VALUES (2, 20, 420.50, CAST(X'4a6f73e92053e36f205061756c6f' AS TEXT))")
    con.commit()
    con.close()

    with jc.connect(str(db_path)) as db:
        entries = db.table_entries()
        tbl_names = {t for _, t in entries}
        assert "Order Details" in tbl_names and "products" in tbl_names
        od = db.query(f"SELECT * FROM {db.sql_table_ref('Order Details')}")
        assert od.num_rows == 2
        costs = sorted(float(v) for v in od.column("standard_cost").to_pylist())
        assert costs == [420.5, 1059.31]
        names = od.column("customer_name").to_pylist()
        assert any("François" in str(n) for n in names)

    mat = jc.materialize_database_graph(db_path, id_format="scoped")
    assert mat.n_tables >= 2 and mat.n_edges > 0


def test_scft_density_triad_selects_pareto_lognormal_and_student_t() -> None:
    """Taleb SCFT density selector recovers Pareto/GPD, Lognormal, and Student-t without test leakage."""
    import importlib.util
    import json

    import numpy as np

    zp_path = Path(__file__).resolve().parent.parent / "examples" / "zeroshot_pillars.py"
    spec = importlib.util.spec_from_file_location("zeroshot_pillars_scft_test", zp_path)
    assert spec is not None and spec.loader is not None
    zp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zp)

    rng = np.random.default_rng(42)
    n = 600
    tbl = pa.table(
        {
            "pareto_claims": pa.array(1.0 + rng.pareto(1.8, size=n), type=pa.float64()),
            "lognormal_latency": pa.array(rng.lognormal(2.0, 1.05, size=n), type=pa.float64()),
            "student_returns": pa.array(rng.standard_t(2.5, size=n) * 3.0 + 10.0, type=pa.float64()),
        }
    )

    res = zp.run_zeroshot_density_estimation(
        tbl,
        ["pareto_claims", "lognormal_latency", "student_returns"],
        table_label="scft_triad_test",
        seed=42,
    )
    assert res is not None
    # Strict RFC-8259 JSON (no NaN / Infinity)
    _ = json.dumps(res, allow_nan=False)

    by_feat = {fv["feature"]: fv for fv in res["per_feature_families"]}
    assert by_feat["pareto_claims"]["selected_family"] == "pareto"
    assert by_feat["lognormal_latency"]["selected_family"] == "lognormal"
    assert by_feat["student_returns"]["selected_family"] == "student_t"

    # All three fat-tail laws beat Mediocristan Gaussian on held-out NLL with well-calibrated analytical PITs
    for fname in ("pareto_claims", "lognormal_latency", "student_returns"):
        fv = by_feat[fname]
        assert fv["delta_ll_vs_gaussian"] > 0.05, f"{fname} should beat Gaussian: {fv['delta_ll_vs_gaussian']}"
        assert fv["pit_ks_uniformity"] < 0.15, f"{fname} analytical PIT KS too large: {fv['pit_ks_uniformity']}"
        assert len(fv["family_comparison"]) == 4
        diag = fv["scft_diagnostics"]
        assert 0.0 <= diag["kappa_100"] <= 1.0
        assert "2" in diag["max_to_sum"] and "4" in diag["max_to_sum"]

    assert by_feat["lognormal_latency"]["scft_diagnostics"]["lognormal_subexponential_alert"] is True
    assert res["delta_nll_vs_gaussian"] > 0.5
    assert res["extreme_tail_ll_gain"] > 1.0


def test_zero_torch_media_blob_detection_embeddings_and_dedup_edges(tmp_path: Path) -> None:
    """Raw BLOBs, OLE-wrapped JPEGs, and hex-encoded ERP GIFs become 32D visual embeddings + dedup graph edges."""
    import importlib.util
    import struct
    import zlib

    import numpy as np

    # Build valid minimal PNG (red 4x4) and GIF89a (2 distinct color palettes) with zero Pillow
    def _make_png(r_val: int, g_val: int, b_val: int) -> bytes:
        def _chunk(ctype: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + ctype
                + payload
                + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
            )

        ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
        raw_rows = b"".join(b"\x00" + bytes([r_val, g_val, b_val]) * 4 for _ in range(4))
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw_rows))
            + _chunk(b"IEND", b"")
        )

    def _make_gif(palette_rgb: tuple[int, int, int]) -> bytes:
        # 4x4 GIF89a with 2-color Global Color Table
        r, g, b = palette_rgb
        gct = bytes([r, g, b, 255 - r, 255 - g, 255 - b])
        return (
            b"GIF89a"
            + struct.pack("<HHBBB", 4, 4, 0x80, 0, 0)
            + gct
            + b"\x2c\x00\x00\x00\x00\x04\x00\x04\x00\x00\x02\x02\x44\x01\x00\x3b"
        )

    png_red = _make_png(220, 30, 30)
    png_blue = _make_png(25, 60, 230)
    ole_wrapped_png = b"\x15\x1c\x2f\x00" + (b"\x00" * 74) + png_blue
    gif_hex_a = _make_gif((10, 200, 40)).hex().upper()
    gif_hex_b = _make_gif((230, 180, 20)).hex().upper()

    # Check direct media blob inspector (including OLE unwrap & hex decoding & zero false positive on short ASCII bytes)
    info_red = jc.inspect_media_blob(png_red)
    assert info_red is not None and info_red.fmt == "PNG" and info_red.width == 4 and info_red.height == 4
    info_ole = jc.inspect_media_blob(ole_wrapped_png)
    assert info_ole is not None and info_ole.fmt == "PNG" and info_ole.encoding_source == "ole_unwrapped"
    info_hex = jc.inspect_media_blob(gif_hex_a)
    assert info_hex is not None and info_hex.fmt == "GIF" and info_hex.encoding_source == "hex_string"
    assert jc.inspect_media_blob(b"Product") is None

    db_path = tmp_path / "catalog_media.sqlite"
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY,
            category_name TEXT NOT NULL,
            picture BLOB
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category_id INTEGER NOT NULL,
            thumbnail_hex TEXT,
            FOREIGN KEY (category_id) REFERENCES categories(category_id)
        );
        """
    )
    con.execute("INSERT INTO categories VALUES (1, 'Beverages', ?)", (png_red,))
    con.execute("INSERT INTO categories VALUES (2, 'Condiments', ?)", (ole_wrapped_png,))
    # 2 products share identical hex GIF (duplicate/placeholder cluster), 1 has distinct GIF
    con.execute("INSERT INTO products VALUES (10, 'Jersey S', 1, ?)", (gif_hex_a,))
    con.execute("INSERT INTO products VALUES (11, 'Jersey M', 1, ?)", (gif_hex_a,))
    con.execute("INSERT INTO products VALUES (12, 'Helmet Pro', 2, ?)", (gif_hex_b,))
    con.commit()
    con.close()

    mat = jc.materialize_database_graph(db_path, id_format="scoped")
    assert mat.schema.table_map["categories"].media_columns == ("picture",)
    assert mat.schema.table_map["products"].media_columns == ("thumbnail_hex",)
    # Hex media column must NOT pollute text ontology payloads
    assert "thumbnail_hex" not in mat.schema.table_map["products"].text_columns
    # Content-hash deduplication edges emitted for both raw BLOB and hex-encoded media columns
    media_edges = [r for r in mat.edges.to_pylist() if ".media_sha256" in r["predicate"]]
    assert len(media_edges) == 5
    prod_hashes = {r["subject_id"]: r["object_id"] for r in media_edges if r["subject_id"].startswith("products:")}
    assert prod_hashes["products:10"] == prod_hashes["products:11"]
    assert prod_hashes["products:10"] != prod_hashes["products:12"]

    # Deterministic 32D zero-torch visual embeddings: identical images cos==1.0, distinct images < 0.99
    v_red = jc.encode_media_embedding(info_red, dim=32)
    v_blue = jc.encode_media_embedding(info_ole, dim=32)
    assert v_red.shape == (32,) and abs(float(np.linalg.norm(v_red)) - 1.0) < 1e-5
    assert float(np.dot(v_red, v_red)) > 0.9999
    assert float(np.dot(v_red, v_blue)) < 0.99

    # Workbench analysis renders inline thumbnail dicts & media_intelligence duplicate clusters cleanly
    wb_path = Path(__file__).resolve().parent.parent / "examples" / "visual_workbench.py"
    spec = importlib.util.spec_from_file_location("visual_workbench_media_test", wb_path)
    assert spec is not None and spec.loader is not None
    wb_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wb_mod)
    rep = wb_mod.analyze_user_source(db_path)
    mi = rep["media_intelligence"]
    assert mi is not None and mi["total_assets"] == 5 and mi["unique_hashes"] == 4
    assert len(mi["duplicate_clusters"]) == 1 and mi["duplicate_clusters"][0]["count"] == 2
    cat_card = next(t for t in rep["tables"] if t["name"] == "categories")
    assert any(isinstance(c, dict) and "__media_thumb__" in c for c in cat_card["preview_rows"][0])


def test_platonic_prh_theorems_procrustes_cube_and_placeholder_spill_guard(tmp_path: Path) -> None:
    """Verify arXiv:2610.39302v1 Thm. 1-3, Prop. 1-2, EmbeddingCube alignment, and Fig. 3c spill guard."""
    import struct

    import numpy as np

    rng = np.random.default_rng(42)
    # 1. Synthetic world with k=4 shared world factors + independent 8D modality nuisances (Thm. 1 & 3)
    n_states = 240
    z_world = rng.normal(size=(n_states, 4))
    q_a, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    q_b, _ = np.linalg.qr(rng.normal(size=(12, 12)))

    def _obs(q_mat: np.ndarray) -> np.ndarray:
        nuis = rng.normal(0.0, 2.5, size=(n_states, 8))
        return np.asarray(np.column_stack([z_world, nuis]) @ q_mat + rng.normal(0.0, 0.15, size=(n_states, 12)))

    # Good views: two independent renderings of the same world state z (independent nuisances)
    a1, a2 = _obs(q_a), _obs(q_a)
    b1, b2 = _obs(q_b), _obs(q_b)

    enc_a = jc.fit_spectral_jepa(a1[:160], a2[:160], latent_dim=4)
    enc_b = jc.fit_spectral_jepa(b1[:160], b2[:160], latent_dim=4)
    assert enc_a.eigengap > 0.1 and enc_b.eigengap > 0.1

    ea = enc_a.encode(a1[160:])
    eb = enc_b.encode(b1[160:])
    audit = jc.audit_platonic_alignment(ea, eb, modality_a_name="modA", modality_b_name="modB", k_nn=8, seed=42)
    assert audit is not None
    assert audit["unbiased_linear_cka"] > 0.85
    assert audit["procrustes_mean_cosine"] > 0.85
    assert audit["mutual_knn_lift"] > 2.0
    assert audit["leading_spectral_corrs"][0] > 0.85

    # Theorem 3 scene-explained fraction rho(f): good-view encoder ignores nuisance (rho close to 1)
    ea_rep1 = enc_a.encode(a1[160:])
    ea_rep2 = enc_a.encode(a2[160:])
    rho_good = jc.scene_explained_fraction(
        np.vstack([ea_rep1, ea_rep2]),
        list(range(len(ea_rep1))) * 2,
        k=4,
    )
    assert rho_good["rho"] > 0.80

    # EmbeddingCube Orthogonal Procrustes cross-modal retrieval (Prop. 2)
    cube = jc.EmbeddingCube()
    for i in range(len(ea)):
        cube.add_entity(jc.Entity(id=f"e:{i}", embeddings={"modA": ea[i].tolist(), "modB": eb[i].tolist()}))
    cube.align_modalities("modB", "modA", anchor_entity_ids=[f"e:{i}" for i in range(40)])
    top_hits = cube.query_cross_modal("e:55", "modB", "modA", top_k=3)
    assert top_hits[0][0] == "e:55" and top_hits[0][1] > 0.85

    # 2. PRH Fig. 3c / Thm. 2 placeholder-media spill guard (>=25% & >=5 identical BLOBs excluded from graph)
    def _gif(rgb: tuple[int, int, int]) -> bytes:
        gct = bytes([rgb[0], rgb[1], rgb[2], 255 - rgb[0], 255 - rgb[1], 255 - rgb[2]])
        return (
            b"GIF89a"
            + struct.pack("<HHBBB", 4, 4, 0x80, 0, 0)
            + gct
            + b"\x2c\x00\x00\x00\x00\x04\x00\x04\x00\x00\x02\x02\x44\x01\x00\x3b"
        )

    placeholder_gif = _gif((128, 128, 128))
    real_sku_gif = _gif((220, 30, 30))
    db_p = tmp_path / "placeholder_spill.sqlite"
    con = sqlite3.connect(str(db_p))
    con.execute("CREATE TABLE items (item_id INTEGER PRIMARY KEY, title TEXT, photo BLOB)")
    for i in range(1, 7):  # 6/10 = 60% placeholder -> MUST be excluded from graph edges
        con.execute("INSERT INTO items VALUES (?, ?, ?)", (i, f"NoImg {i}", placeholder_gif))
    for i in range(7, 9):  # 2/10 = 20% real SKU variant pair -> MUST stay linked
        con.execute("INSERT INTO items VALUES (?, ?, ?)", (i, f"RedBike {i}", real_sku_gif))
    for i in range(9, 11):  # 2 distinct unique photos
        con.execute("INSERT INTO items VALUES (?, ?, ?)", (i, f"Unique {i}", _gif((10 * i, 20 * i, 50))))
    con.commit()
    con.close()

    mat = jc.materialize_database_graph(db_p, id_format="scoped")
    m_edges = [r for r in mat.edges.to_pylist() if ".media_sha256" in r["predicate"]]
    m_subjs = {r["subject_id"] for r in m_edges}
    assert len(m_edges) == 4  # only items 7, 8, 9, 10 (6 placeholders blocked!)
    assert "items:1" not in m_subjs and "items:7" in m_subjs and "items:8" in m_subjs


def test_full_pixel_decoders_pair_free_gw_and_noise_matched_transfer() -> None:
    """Verify real RGB pixel decoders (PNG Paeth, GIF LZW, BMP 24-bit), pair-free GW (§5.2), and transfer (§5.1)."""
    import struct
    import zlib

    import numpy as np

    # 1. Exact RGB pixel reconstruction across PNG (Paeth filter=4), GIF89a LZW, and 24-bit BMP
    # PNG 4x4 with filter=4 (Paeth) encoding solid RGB=(200, 50, 80)
    def _make_paeth_png(r_v: int, g_v: int, b_v: int) -> bytes:
        def _chunk(ctype: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + ctype
                + payload
                + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
            )

        ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
        # Filter 4 (Paeth): row 0 pixel 0 is raw; pixels 1..3 have diff 0 from left; rows 1..3 diff 0 from up
        row0 = b"\x04" + bytes([r_v, g_v, b_v]) + b"\x00" * 9
        row_rest = b"\x04" + b"\x00" * 12
        raw = row0 + row_rest * 3
        return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")

    # 24-bit uncompressed BMP 4x4 encoding solid RGB=(30, 180, 90)
    def _make_bmp24(r_v: int, g_v: int, b_v: int) -> bytes:
        row = bytes([b_v, g_v, r_v]) * 4  # 12 bytes (already 4-byte aligned)
        pix = row * 4
        bih = struct.pack("<IIIHHIIIIII", 40, 4, 4, 1, 24, 0, len(pix), 2835, 2835, 0, 0)
        bfh = struct.pack("<2sIHHI", b"BM", 14 + len(bih) + len(pix), 0, 0, 14 + len(bih))
        return bfh + bih + pix

    # GIF89a 4x4 LZW solid palette index 0 -> RGB=(25, 95, 225)
    # Exact LSB-packed LZW codes for 16 zeros (1+2+3+4+5+1=16): Clear(4), 0, 6, 7, 8, 9, 0, EOI(5)
    lzw_bits = 0
    lzw_pos = 0
    for code_v, n_b in ((4, 3), (0, 3), (6, 3), (7, 3), (8, 4), (9, 4), (0, 4), (5, 4)):
        lzw_bits |= code_v << lzw_pos
        lzw_pos += n_b
    lzw_bytes = lzw_bits.to_bytes((lzw_pos + 7) // 8, "little")
    gct = bytes([25, 95, 225, 230, 160, 30])
    gif_blue = (
        b"GIF89a"
        + struct.pack("<HHBBB", 4, 4, 0x80, 0, 0)
        + gct
        + b"\x2c"
        + struct.pack("<HHHHB", 0, 0, 4, 4, 0)
        + bytes([2, len(lzw_bytes)])
        + lzw_bytes
        + b"\x00\x3b"
    )

    for blob, exp_rgb in (
        (_make_paeth_png(200, 50, 80), (200 / 255.0, 50 / 255.0, 80 / 255.0)),
        (_make_bmp24(30, 180, 90), (30 / 255.0, 180 / 255.0, 90 / 255.0)),
        (gif_blue, (25 / 255.0, 95 / 255.0, 225 / 255.0)),
    ):
        info = jc.inspect_media_blob(blob)
        assert info is not None
        rgb = jc.decode_media_rgb(info)
        assert rgb is not None and rgb.shape == (4, 4, 3)
        mean_rgb = rgb.mean(axis=(0, 1))
        assert np.allclose(mean_rgb, exp_rgb, atol=0.02), f"{info.fmt}: got {mean_rgb}, expected {exp_rgb}"

    # 2. Multi-View Good-View Spectral JEPA + Pair-Free GW Alignment (§5.2, 0 pairs!) + Noise-Matched Transfer (§5.1)
    rng = np.random.default_rng(7)
    n_states = 180
    clusters = np.array(
        [
            [2.4, 0.0, 0.0, 0.0],
            [-2.4, 0.5, 0.0, 0.0],
            [0.0, 2.4, 0.4, 0.0],
            [0.0, -2.4, -0.4, 0.0],
            [0.4, 0.0, 2.4, 0.5],
            [-0.4, 0.0, -2.4, 2.1],
        ]
    )
    z_world = np.vstack([rng.normal(loc=c, scale=0.45, size=(n_states // 6, 4)) for c in clusters])
    perm_w = rng.permutation(n_states)
    z_world = z_world[perm_w]
    q_a, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    q_b, _ = np.linalg.qr(rng.normal(size=(12, 12)))

    def _render_multi(q_mat: np.ndarray) -> list[np.ndarray]:
        out = []
        for i in range(n_states):
            vs = [
                np.concatenate([z_world[i], rng.normal(0.0, 2.0, size=8)]) @ q_mat + rng.normal(0.0, 0.1, size=12)
                for _ in range(3)
            ]
            out.append(np.asarray(vs))
        return out

    va, vb = _render_multi(q_a), _render_multi(q_b)
    enc_a = jc.fit_multi_view_spectral_jepa(va[:120], latent_dim=4)
    enc_b = jc.fit_multi_view_spectral_jepa(vb[:120], latent_dim=4)
    ea_te = enc_a.encode(np.vstack([v[0] for v in va[120:]]))
    eb_te = enc_b.encode(np.vstack([v[0] for v in vb[120:]]))

    # Pair-free GW alignment receives completely shuffled unpaired clouds (0 pairs!)
    eb_shuf = eb_te[rng.permutation(len(eb_te))]
    pf = jc.align_without_pairs(eb_shuf, ea_te, max_dim=4, n_restarts=8, seed=7)
    fos_pf = jc.foscttm(pf.project_target(ea_te), pf.map_source(eb_te))
    assert fos_pf < 0.08, f"Pair-free GW FOSCTTM should be << 0.50 chance, got {fos_pf}"

    # EmbeddingCube pair-free alignment retrieves true cross-modal match without any shared entity IDs
    cube = jc.EmbeddingCube()
    for i in range(len(ea_te)):
        cube.add_entity(jc.Entity(id=f"a:{i}", embeddings={"modA": ea_te[i].tolist()}))
        cube.add_entity(jc.Entity(id=f"b:{i}", embeddings={"modB": eb_te[i].tolist()}))
    cube.align_modalities("modB", "modA", method="pair_free", max_dim=4, seed=7)
    top3 = [eid for eid, _ in cube.query_cross_modal("b:4", "modB", "modA", top_k=3)]
    assert "a:4" in top3

    # Duplicate-heavy point clouds (unique points < max_landmarks, e.g. ERP shared thumbnails) must never crash
    eb_dups = np.vstack([eb_shuf[:12]] * 8)
    ea_dups = np.vstack([ea_te[:12]] * 8)
    pf_dup = jc.align_without_pairs(eb_dups, ea_dups, max_dim=4, max_landmarks=64, n_restarts=3, seed=7)
    assert pf_dup.subspace_dim == 4 and np.isfinite(pf_dup.gw_loss)

    # 3. Multi-view zero-torch media & graph encoders (extract_image_good_views / fit_multiview_*)
    png_red = _make_paeth_png(220, 40, 40)
    png_grn = _make_paeth_png(40, 210, 50)
    png_blu = _make_paeth_png(40, 60, 220)
    png_yel = _make_paeth_png(230, 210, 35)
    png_cyn = _make_paeth_png(35, 215, 220)
    png_mag = _make_paeth_png(215, 40, 200)
    mv_blobs = [jc.inspect_media_blob(b) for b in (png_red, png_grn, png_blu, png_yel, png_cyn, png_mag, png_red)]
    assert all(b is not None for b in mv_blobs)
    mv_blobs_clean = [b for b in mv_blobs if b is not None]
    rgb0 = jc.decode_media_rgb(mv_blobs_clean[0])
    assert rgb0 is not None
    views0 = jc.extract_image_good_views(rgb0, n_views=4)
    assert views0.shape == (4, 48) and np.all(np.isfinite(views0))
    mv_emb, n_uniq_mv, gap_mv = jc.fit_multiview_media_embeddings(mv_blobs_clean, latent_dim=4, n_views=4)
    assert mv_emb.shape == (7, 4) and n_uniq_mv == 6 and gap_mv >= 0.0
    # Identical content blobs (index 0 and index 6) must map to the exact same multi-view embedding
    assert np.allclose(mv_emb[0], mv_emb[6], atol=1e-6)

    # Multi-view pure-Rust graph encoder aligns independent edge-subsampled views
    mv_edges = pa.table(
        {
            "subject_id": [f"item:{i}" for i in range(18)] + [f"item:{i}" for i in range(18)],
            "predicate": ["belongs_to"] * 18 + ["co_bought"] * 18,
            "object_id": [f"cat:{i % 3}" for i in range(18)] + [f"item:{(i + 1) % 18}" for i in range(18)],
            "t_epoch": [float(1_700_000_000 + i * 3600) for i in range(36)],
        }
    )
    g_ids, g_mat, g_gap = jc.fit_multiview_graph_embeddings(mv_edges, dim=6, n_views=3, keep_frac=0.85, epochs=2)
    assert len(g_ids) >= 6 and g_mat.shape == (len(g_ids), 6) and g_gap >= 0.0 and np.all(np.isfinite(g_mat))

    # Section 5.1 noise-matched cross-modal linear transfer (zero labels on modB!)
    y_all = z_world @ np.array([1.5, -1.0, 0.8, 1.2]) + rng.normal(0.0, 0.2, size=n_states)
    ea_cal = enc_a.encode(np.vstack([v[0] for v in va[:60]]))
    eb_cal = enc_b.encode(np.vstack([v[0] for v in vb[:60]]))
    ea_tr = enc_a.encode(np.vstack([v[0] for v in va[60:120]]))
    tr = jc.noise_matched_cross_modal_transfer(eb_cal, ea_cal, ea_tr, y_all[60:120], eb_te)
    mae_tr = float(np.mean(np.abs(tr["predictions"] - y_all[120:])))
    mae_base = float(np.mean(np.abs(np.median(y_all[60:120]) - y_all[120:])))
    assert mae_tr < 0.30 * mae_base, f"Noise-matched transfer MAE {mae_tr} should beat {mae_base}"


def test_jpeg_dri_restart_png_zlib_bomb_multiview_edge_cases_and_finite_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression suite for JPEG DRI/RST0 decoding, PNG zlib-bomb cap, multiview edge cases, and NaN/Inf guards."""
    import struct
    import zlib

    import numpy as np
    import pyarrow as pa
    import pytest

    import event_jepa_cube as jc

    # 1. Construct a valid 16x8 grayscale baseline JPEG (2 MCUs) with DRI=1 and an explicit RST0 (0xFFD0) marker:
    #    DQT q_dc=8 -> block_val = 128 + DC.
    #    MCU 0: DC diff = +64 (cat=7, bits=1000000 -> 192/255 ≈ 0.753); EOB (AC sym=0x00)
    #    RST0 (0xFF 0xD0) resets dc_pred to 0!
    #    MCU 1: DC diff = -64 (cat=7, bits=0111111 -> 64/255 ≈ 0.251); EOB (AC sym=0x00)
    #    DC Huffman table (id=0): len 1 -> sym 7 (code 0); AC Huffman table (id=0): len 1 -> sym 0 (code 0).
    dqt_body = bytes([0]) + bytes([8] * 64)
    sof0_body = struct.pack(">BHHBBBB", 8, 8, 16, 1, 1, 0x11, 0)
    dht_dc_body = bytes([0x00, 1] + [0] * 15 + [7])
    dht_ac_body = bytes([0x10, 1] + [0] * 15 + [0])
    dri_body = struct.pack(">H", 1)
    sos_body = bytes([1, 1, 0x00, 0, 63, 0])

    def _seg(marker: bytes, payload: bytes) -> bytes:
        return marker + struct.pack(">H", len(payload) + 2) + payload

    # MCU 0 bits: DC sym7='0', val(+64)='1000000', AC EOB='0', pad 7 ones -> 01000000 01111111 = 0x40 0x7F
    # MCU 1 bits: DC sym7='0', val(-64)='0111111', AC EOB='0', pad 7 ones -> 00111111 01111111 = 0x3F 0x7F
    jpeg_dri = (
        b"\xff\xd8"
        + _seg(b"\xff\xdb", dqt_body)
        + _seg(b"\xff\xc0", sof0_body)
        + _seg(b"\xff\xc4", dht_dc_body)
        + _seg(b"\xff\xc4", dht_ac_body)
        + _seg(b"\xff\xdd", dri_body)
        + _seg(b"\xff\xda", sos_body)
        + bytes([0x40, 0x7F, 0xFF, 0xD0, 0x3F, 0x7F])
        + b"\xff\xd9"
    )
    j_info = jc.inspect_media_blob(jpeg_dri)
    assert j_info is not None and j_info.fmt == "JPEG"
    j_rgb = jc.decode_media_rgb(j_info)
    assert j_rgb is not None and j_rgb.shape == (1, 2, 3)
    assert np.allclose(j_rgb[0, 0], 192.0 / 255.0, atol=0.01)
    assert np.allclose(j_rgb[0, 1], 64.0 / 255.0, atol=0.01)

    # 2. PNG zlib-bomb guard (IHDR 4x4 expects 52 bytes, IDAT decompresses to 200 KB -> rejected safely)
    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + ctype
            + payload
            + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    png_bomb = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(b"\x00" * 200_000))
        + _chunk(b"IEND", b"")
    )
    bomb_info = jc.inspect_media_blob(png_bomb)
    assert bomb_info is not None
    assert jc.decode_media_rgb(bomb_info) is None

    # Even when Pillow is installed, PNG decompression bombs must NEVER fall back to PIL
    import types

    fake_pil = types.ModuleType("PIL")
    fake_pil_image = types.ModuleType("PIL.Image")

    def _pil_must_not_run(_bio: Any) -> Any:
        raise AssertionError("PIL fallback must not execute after PNG decompression bomb detection")

    fake_pil_image.open = _pil_must_not_run  # type: ignore[attr-defined]
    fake_pil.Image = fake_pil_image  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil_image)
    assert jc.decode_media_rgb(bomb_info) is None

    # 2b. ADBC-SQLite query() and stream() both sanitize legacy CP1252 bytes in Arrow StringArrays
    from event_jepa_cube.db_connectors import DatabaseConnector

    buf_offsets = pa.py_buffer(bytearray((0).to_bytes(4, "little") + (9).to_bytes(4, "little")))
    buf_data = pa.py_buffer(b"Fran\xe7ois!")
    bad_str_arr = pa.Array.from_buffers(pa.string(), 1, [None, buf_offsets, buf_data])
    bad_tbl = pa.table({"customer_name": bad_str_arr})
    bad_batch = pa.RecordBatch.from_arrays([bad_str_arr], names=["customer_name"])

    class _FakeAdbcCursor:
        def execute(self, _sql: str, _params: Any = None) -> None:
            pass

        def fetch_arrow_table(self) -> pa.Table:
            return bad_tbl

        def fetch_record_batch(self) -> pa.RecordBatchReader:
            return pa.RecordBatchReader.from_batches(bad_batch.schema, [bad_batch])

        def close(self) -> None:
            pass

    class _FakeAdbcHandle:
        def cursor(self) -> _FakeAdbcCursor:
            return _FakeAdbcCursor()

        def close(self) -> None:
            pass

    adbc_db = DatabaseConnector(
        uri="sqlite:///legacy_cp1252.db",
        scheme="sqlite",
        transport="adbc-sqlite",
        is_arrow_native=True,
        backend_handle=_FakeAdbcHandle(),
        attempted_transports=("adbc-sqlite",),
    )
    assert adbc_db.query("SELECT customer_name FROM t").column("customer_name").to_pylist() == ["François!"]
    assert adbc_db.stream("SELECT customer_name FROM t").read_all().column("customer_name").to_pylist() == ["François!"]

    # 3. fit_multiview_media_embeddings empty input & mixed raster+PDF with latent_dim < 8
    empty_emb, empty_u, empty_gap = jc.fit_multiview_media_embeddings([], latent_dim=4)
    assert empty_emb.shape == (0, 4) and empty_u == 0 and empty_gap == 0.0

    def _solid_bmp(r_v: int, g_v: int, b_v: int) -> bytes:
        pix = (bytes([b_v, g_v, r_v]) * 4) * 4
        bih = struct.pack("<IIIHHIIIIII", 40, 4, 4, 1, 24, 0, len(pix), 2835, 2835, 0, 0)
        bfh = struct.pack("<2sIHHI", b"BM", 14 + len(bih) + len(pix), 0, 0, 14 + len(bih))
        return bfh + bih + pix

    pdf_blob = jc.inspect_media_blob(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n")
    mixed_blobs = [
        jc.inspect_media_blob(_solid_bmp(220, 20, 20)),
        jc.inspect_media_blob(_solid_bmp(20, 220, 20)),
        jc.inspect_media_blob(_solid_bmp(20, 20, 220)),
        jc.inspect_media_blob(_solid_bmp(220, 220, 20)),
        jc.inspect_media_blob(_solid_bmp(20, 220, 220)),
        jc.inspect_media_blob(_solid_bmp(220, 20, 220)),
        pdf_blob,
    ]
    assert all(b is not None for b in mixed_blobs)
    mv_mixed, n_u_m, _ = jc.fit_multiview_media_embeddings([b for b in mixed_blobs if b is not None], latent_dim=4)
    assert mv_mixed.shape == (7, 4) and n_u_m == 6 and np.all(np.isfinite(mv_mixed))

    # 4. fit_multiview_graph_embeddings dim=1 and full leaf-node preservation (zero degree-1 attrition)
    star_edges = pa.table(
        {
            "subject_id": [f"leaf:{i}" for i in range(20)],
            "predicate": ["linked_to"] * 20,
            "object_id": [f"hub:{i % 2}" for i in range(20)],
            "t_epoch": [float(1_700_000_000 + i * 60) for i in range(20)],
        }
    )
    g1_ids, g1_mat, _ = jc.fit_multiview_graph_embeddings(star_edges, dim=1, n_views=3, keep_frac=0.70, epochs=2)
    assert len(g1_ids) == 22 and g1_mat.shape == (22, 1) and np.all(np.isfinite(g1_mat))

    # 5. NaN / Inf rejection across platonic.py public APIs (INV-014)
    bad = np.array([[1.0, np.nan], [0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    good = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    with pytest.raises(ValueError, match="finite"):
        jc.whiten_embeddings(bad)
    with pytest.raises(ValueError, match="finite"):
        jc.fit_orthogonal_procrustes(bad, good)
    with pytest.raises(ValueError, match="finite"):
        jc.align_without_pairs(bad, good)
    with pytest.raises(ValueError, match="finite"):
        jc.foscttm(bad, good)
