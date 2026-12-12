"""Tests for the Digital Twin API runtime hardening."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

duckdb = pytest.importorskip("duckdb")

from event_jepa_cube.twin_api import app, configure_runtime, reset_runtime_state  # noqa: E402


def _build_test_db(tmp_path: Path) -> str:
    db_path = tmp_path / "sample.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE events (
            id INTEGER,
            label VARCHAR,
            timestamp DOUBLE
        )
        """
    )
    conn.execute(
        """
        INSERT INTO events VALUES
        (1, 'alpha', 1.0),
        (2, 'beta', 2.0)
        """
    )
    conn.close()
    return str(db_path)


@pytest.fixture(autouse=True)
def _reset_runtime() -> None:
    configure_runtime(
        mode="local",
        allow_connect=True,
        require_explicit_db=False,
        allowed_db_roots=[],
        reset_state=True,
    )
    yield
    reset_runtime_state()


def test_query_endpoint_allows_read_only_select(tmp_path: Path) -> None:
    db_path = _build_test_db(tmp_path)

    with TestClient(app) as client:
        connect = client.post("/twin/connect", json={"db_path": db_path, "profile_columns": False})
        assert connect.status_code == 200

        response = client.post(
            "/twin/query",
            json={"sql": "SELECT id, label FROM events ORDER BY id", "limit": 10},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["row_count"] == 2
        assert payload["rows"][0] == {"id": 1, "label": "alpha"}


def test_connect_rejects_writable_mode(tmp_path: Path) -> None:
    db_path = _build_test_db(tmp_path)

    with TestClient(app) as client:
        response = client.post("/twin/connect", json={"db_path": db_path, "read_only": False})
        assert response.status_code == 400
        assert "Writable database connections are disabled" in response.text


def test_query_endpoint_rejects_write_sql(tmp_path: Path) -> None:
    db_path = _build_test_db(tmp_path)

    with TestClient(app) as client:
        connect = client.post("/twin/connect", json={"db_path": db_path, "profile_columns": False})
        assert connect.status_code == 200

        response = client.post("/twin/query", json={"sql": "DROP TABLE events"})
        assert response.status_code == 400
        assert "read-only" in response.text or "write or schema-changing" in response.text


def test_server_mode_disables_connect_and_requires_explicit_db(tmp_path: Path) -> None:
    db_path = _build_test_db(tmp_path)

    with TestClient(app) as client:
        connect = client.post("/twin/connect", json={"db_path": db_path, "profile_columns": False})
        assert connect.status_code == 200

        configure_runtime(
            mode="server",
            allow_connect=False,
            require_explicit_db=True,
            reset_state=False,
        )

        missing_db = client.get("/twin/snapshot")
        assert missing_db.status_code == 400
        assert "db_path is required in server mode" in missing_db.text

        explicit_db = client.get("/twin/snapshot", params={"db_path": db_path})
        assert explicit_db.status_code == 200

        blocked_connect = client.post("/twin/connect", json={"db_path": db_path})
        assert blocked_connect.status_code == 403


def test_entity_timeline_endpoint_single_entity(tmp_path: Path) -> None:
    db_path = tmp_path / "clinical.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE internacoes (
            ID_CD_INTERNACAO VARCHAR,
            DH_EVENTO TIMESTAMP,
            VL_TOTAL DOUBLE
        )
        """
    )
    conn.execute(
        """
        INSERT INTO internacoes VALUES
        ('101', TIMESTAMP '2026-01-01 08:00:00', 100.0),
        ('101', TIMESTAMP '2026-01-02 09:00:00', 250.0),
        ('202', TIMESTAMP '2026-01-01 10:00:00', 50.0)
        """
    )
    conn.close()

    with TestClient(app) as client:
        resp = client.get(
            "/twin/entity/INTERNACAO/101",
            params={"db_path": str(db_path), "run_jepa": True, "num_prediction_steps": 2},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["entities_found"] == 1
        assert [t["entity_id"] for t in data["timelines"]] == ["101"]
        assert len(data["event_timestamps"]) == 2

        missing = client.get("/twin/entity/INTERNACAO/999", params={"db_path": str(db_path)})
        assert missing.status_code == 404


def _write_weights(path, ids, values):
    if path.suffix == ".pt":
        torch = pytest.importorskip("torch")
        torch.save(torch.as_tensor(values, dtype=torch.float32), path)
        return
    import pyarrow as pa

    from event_jepa_cube.embedding_artifact import save_embeddings

    vectors = pa.array(list(values), type=pa.list_(pa.float32(), len(values[0])))
    table = pa.table({"node_id": ids, "embedding": vectors})
    save_embeddings(table.take(list(reversed(range(len(ids))))), path)


@pytest.mark.parametrize("ext", ["arrow", "pt"])
def test_load_embeddings_and_vector_endpoints_edge_cases(tmp_path: Path, ext: str) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from event_jepa_cube.twin_api import _load_embeddings

    graph_path = tmp_path / "graph.parquet"
    weights_path = tmp_path / f"weights.{ext}"

    table = pa.table(
        {
            "subject_id": ["GHO/ID_CD_INTERNACAO_1", "GHO/ID_CD_INTERNACAO_2"],
            "object_id": ["GHO/ID_CD_PACIENTE_10", "GHO/ID_CD_FATURA_99"],
        }
    )
    pq.write_table(table, graph_path)

    weights = [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    _write_weights(weights_path, table["subject_id"].to_pylist() + table["object_id"].to_pylist(), weights)

    _load_embeddings(graph_path=str(graph_path), weights_path=str(weights_path))

    with TestClient(app) as client:
        info = client.get("/twin/embedding/info")
        assert info.status_code == 200
        assert info.json() == {"num_nodes": 4, "dim": 4, "loaded": True}

        # k >= num_nodes (previously triggered np.argpartition out-of-bounds)
        sim_all = client.get("/twin/similar/GHO%2FID_CD_INTERNACAO_1", params={"k": 10})
        assert sim_all.status_code == 200
        assert len(sim_all.json()["matches"]) == 3

        # Single candidate after entity_type filter (previously triggered 0-D .squeeze() crash)
        sim_one = client.get(
            "/twin/similar/GHO%2FID_CD_INTERNACAO_1",
            params={"k": 5, "entity_type": "FATURA"},
        )
        assert sim_one.status_code == 200
        assert len(sim_one.json()["matches"]) == 1
        assert sim_one.json()["matches"][0]["node_id"] == "GHO/ID_CD_FATURA_99"

        # Anomalies when top >= matching nodes
        anom = client.get("/twin/anomalies/INTERNACAO", params={"top": 10})
        assert anom.status_code == 200
        assert anom.json()["total_nodes"] == 2
        assert len(anom.json()["anomalies"]) == 2

        # Vector search with single candidate and with k >= total nodes
        vec_one = client.post(
            "/twin/search-vector",
            json={"vector": [0.0, 0.0, 1.0, 0.0], "k": 5, "entity_type": "FATURA"},
        )
        assert vec_one.status_code == 200
        assert len(vec_one.json()["matches"]) == 1
        assert vec_one.json()["matches"][0]["node_id"] == "GHO/ID_CD_FATURA_99"


@pytest.mark.parametrize("ext", ["arrow", "pt"])
def test_twin_anomalies_evt_knn_catches_intercluster_outlier(tmp_path: Path, ext: str) -> None:
    """Spherical k-NN + EVT must flag a centroid-adjacent void outlier between two clusters."""
    import numpy as np

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from event_jepa_cube.twin_api import _load_embeddings

    rng = np.random.default_rng(7)
    n_per_cluster = 30
    c1 = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n_per_cluster, 1)) + rng.normal(0.0, 0.03, (n_per_cluster, 4))
    c2 = np.tile(np.array([-1.0, 0.0, 0.0, 0.0]), (n_per_cluster, 1)) + rng.normal(0.0, 0.03, (n_per_cluster, 4))
    # Outlier sits at [0, 0.8, 0, 0]: distance to origin is ~0.8 < cluster norms (~1.0),
    # so Euclidean centroid z-score completely misses it, whereas spherical k-NN isolates it orthogonally.
    outlier = np.array([[0.0, 0.8, 0.0, 0.0]], dtype=np.float64)
    vecs = np.vstack([c1, c2, outlier]).astype(np.float32)

    node_ids = [f"GHO/ID_CD_PACIENTE_{i}" for i in range(len(vecs) - 1)] + ["GHO/ID_CD_PACIENTE_VOID"]
    table = pa.table({"subject_id": node_ids, "object_id": node_ids})
    graph_path = tmp_path / "bimodal_graph.parquet"
    weights_path = tmp_path / f"bimodal_weights.{ext}"
    pq.write_table(table, graph_path)
    _write_weights(weights_path, node_ids, vecs)

    _load_embeddings(graph_path=str(graph_path), weights_path=str(weights_path))

    with TestClient(app) as client:
        evt_resp = client.get("/twin/anomalies/PACIENTE", params={"top": 3, "method": "evt_knn", "k": 8})
        assert evt_resp.status_code == 200
        evt_data = evt_resp.json()
        assert evt_data["method"] == "evt_knn"
        assert evt_data["anomalies"][0]["node_id"] == "GHO/ID_CD_PACIENTE_VOID"
        assert evt_data["anomalies"][0]["p_value"] < 0.05
        assert evt_data["anomalies"][0]["dominant_channel"] == "spherical_knn"
        assert evt_data["evt_summary"]["flagged_p05"] >= 1

        # Legacy centroid mode stays intact and fails to rank the void point #1
        legacy_resp = client.get("/twin/anomalies/PACIENTE", params={"top": 3, "method": "centroid_zscore"})
        assert legacy_resp.status_code == 200
        legacy_data = legacy_resp.json()
        assert legacy_data["method"] == "centroid_zscore"
        assert legacy_data["anomalies"][0]["node_id"] != "GHO/ID_CD_PACIENTE_VOID"
