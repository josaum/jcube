"""Tests for ultracompatible Databricks integration (Arrow-native tiers, ODBC fallback, Spark, UC, MLflow, Lakebase)."""

from __future__ import annotations

import io
import sqlite3
import types
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pytest

import event_jepa_cube as jc
from event_jepa_cube import databricks as dbx
from event_jepa_cube.databricks import (
    DatabricksConfig,
    DatabricksConnector,
    TailFlowMLflowModel,
    available_databricks_drivers,
    connect_databricks,
    connect_lakebase,
    log_tailflow_to_mlflow,
    quote_uc_identifier,
    score_spark_dataframe,
)


def _arrow_ipc_stream_bytes(tbl: pa.Table) -> bytes:
    sink = io.BytesIO()
    with pa_ipc.new_stream(sink, tbl.schema) as writer:
        writer.write_table(tbl)
    return sink.getvalue()


def test_quote_uc_identifier_literal_and_hyphens() -> None:
    assert quote_uc_identifier("telemetry") == "`telemetry`"
    assert quote_uc_identifier("my-catalog.raw-data.sensor-events") == "`my-catalog`.`raw-data`.`sensor-events`"
    assert quote_uc_identifier("`cat`.`sch`.`tbl`") == "`cat`.`sch`.`tbl`"
    with pytest.raises(ValueError):
        quote_uc_identifier("")
    with pytest.raises(ValueError):
        quote_uc_identifier("a.b.c.d")


def test_databricks_config_resolution_and_secret_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / ".databrickscfg"
    cfg_file.write_text(
        "[DEFAULT]\n"
        "host = https://default.cloud.databricks.com\n"
        "token = dapi_default_secret\n"
        "\n"
        "[prod]\n"
        "host = https://prod.azuredatabricks.net\n"
        "token = dapi_prod_super_secret\n"
        "warehouse_id = wh_prod_99\n"
        "catalog = main-prod\n"
        "schema = telemetry\n"
    )
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(cfg_file))
    for var in (
        "DATABRICKS_HOST",
        "DATABRICKS_TOKEN",
        "DATABRICKS_WAREHOUSE_ID",
        "DATABRICKS_HTTP_PATH",
        "DATABRICKS_CATALOG",
        "DATABRICKS_SCHEMA",
        "DATABRICKS_CONFIG_PROFILE",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg_prof = DatabricksConfig.resolve(profile="prod")
    assert cfg_prof.host == "https://prod.azuredatabricks.net"
    assert cfg_prof.warehouse_id == "wh_prod_99"
    assert cfg_prof.http_path == "/sql/1.0/warehouses/wh_prod_99"
    assert cfg_prof.catalog == "main-prod"
    assert cfg_prof.schema == "telemetry"
    assert "dapi_prod_super_secret" not in repr(cfg_prof)

    cfg_uri = DatabricksConfig.resolve(
        "databricks://token:dapi_uri_secret@adb-42.azuredatabricks.net/my-cat/my-sch?warehouse_id=wh42"
    )
    assert cfg_uri.host == "https://adb-42.azuredatabricks.net"
    assert cfg_uri.token == "dapi_uri_secret"
    assert cfg_uri.catalog == "my-cat"
    assert cfg_uri.schema == "my-sch"
    assert cfg_uri.http_path == "/sql/1.0/warehouses/wh42"
    assert "dapi_uri_secret" not in repr(cfg_uri)

    drivers = available_databricks_drivers()
    assert drivers["databricks-rest-arrow"]["available"] is True
    assert drivers["databricks-rest-arrow"]["arrow_native"] is True


def test_databricks_spark_arrow_tier1_and_delta_write() -> None:
    sample = pa.table({"id": [1, 2, 3], "val": [10.0, 20.0, 30.0]})
    saved_tables: list[tuple[str, str, str, int]] = []
    seen_sql: list[str] = []

    class _FakeSparkDF:
        def __init__(self, tbl: pa.Table) -> None:
            self._tbl = tbl

        def toArrow(self) -> pa.Table:
            return self._tbl

        @property
        def write(self) -> Any:
            tbl = self._tbl

            class _Writer:
                def __init__(self) -> None:
                    self._mode = "error"
                    self._fmt = "parquet"

                def mode(self, m: str) -> _Writer:
                    self._mode = m
                    return self

                def format(self, f: str) -> _Writer:
                    self._fmt = f
                    return self

                def saveAsTable(self, name: str) -> None:
                    saved_tables.append((name, self._mode, self._fmt, tbl.num_rows))

            return _Writer()

    class _FakeSpark:
        def sql(self, q: str) -> _FakeSparkDF:
            seen_sql.append(q)
            if q == "SHOW CATALOGS":
                return _FakeSparkDF(pa.table({"catalog": ["main", "my-cat"]}))
            if q.startswith("SHOW SCHEMAS"):
                return _FakeSparkDF(pa.table({"databaseName": ["iot", "ml"]}))
            if q.startswith("SHOW TABLES"):
                return _FakeSparkDF(pa.table({"database": ["iot"], "tableName": ["sensors"]}))
            return _FakeSparkDF(sample)

        def createDataFrame(self, data: Any) -> _FakeSparkDF:
            return _FakeSparkDF(
                pa.Table.from_pandas(data, preserve_index=False) if not isinstance(data, pa.Table) else data
            )

    with connect_databricks(spark=_FakeSpark(), catalog="my-cat", schema="iot") as db:
        assert db.transport == "databricks-spark-arrow"
        assert db.is_arrow_native is True
        assert db.catalogs() == ["main", "my-cat"]
        assert db.schemas() == ["iot", "ml"]
        assert db.tables() == ["sensors"]

        ref = db.table("sensors").where("val >= 10").limit(2)
        assert ref.to_sql() == "SELECT * FROM `my-cat`.`iot`.`sensors` WHERE (val >= 10) LIMIT 2"
        assert ref.to_arrow().num_rows == 3

        assert db.write("scored", sample, mode="replace") == 3
        assert saved_tables == [("my-cat.iot.scored", "overwrite", "delta", 3)]


def test_databricks_sql_connector_cloud_fetch_arrow_via_universal_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = pa.table({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    seen_connect_kwargs: dict[str, Any] = {}

    class _FakeSQLCursor:
        def __init__(self) -> None:
            self._offset = 0

        def execute(self, sql: str, params: Any = None) -> None:
            self._offset = 0

        def fetchall_arrow(self) -> pa.Table:
            return sample

        def fetchmany_arrow(self, size: int) -> pa.Table:
            if self._offset >= sample.num_rows:
                return pa.Table.from_batches([], schema=sample.schema)
            chunk = sample.slice(self._offset, size)
            self._offset += size
            return chunk

        def close(self) -> None:
            pass

    class _FakeSQLConn:
        def cursor(self) -> _FakeSQLCursor:
            return _FakeSQLCursor()

        def close(self) -> None:
            pass

    def _fake_sql_connect(**kw: Any) -> _FakeSQLConn:
        seen_connect_kwargs.update(kw)
        return _FakeSQLConn()

    fake_dbsql = types.SimpleNamespace(connect=_fake_sql_connect)
    monkeypatch.setattr(dbx, "_detect_active_spark", lambda *a, **kw: None)
    monkeypatch.setattr(dbx, "_try_import", lambda name: fake_dbsql if name == "databricks.sql" else None)

    # Route directly through universal jc.connect("databricks://...")!
    with jc.connect("databricks://token:dapi123@adb-1.azuredatabricks.net/main/iot?warehouse_id=wh1") as db:
        assert isinstance(db, DatabricksConnector)
        assert db.transport == "databricks-sql-arrow"
        assert db.is_arrow_native is True
        assert seen_connect_kwargs["server_hostname"] == "adb-1.azuredatabricks.net"
        assert seen_connect_kwargs["http_path"] == "/sql/1.0/warehouses/wh1"
        assert db.query("SELECT * FROM t").num_rows == 3
        assert db.stream("SELECT * FROM t", batch_size=2).read_all().num_rows == 3


def test_databricks_pure_rest_and_sdk_arrow_ipc_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk0 = pa.table({"x": [1.0, 2.0], "y": [10, 20]})
    chunk1 = pa.table({"x": [3.0, 4.0], "y": [30, 40]})
    bytes0 = _arrow_ipc_stream_bytes(chunk0)
    bytes1 = _arrow_ipc_stream_bytes(chunk1)

    class _FakeHTTPResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeHTTPResp:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/api/2.0/sql/statements"):
            payload = {
                "statement_id": "stmt_001",
                "status": {"state": "SUCCEEDED"},
                "result": {
                    "external_links": [
                        {"chunk_index": 0, "external_link": "https://storage.fake/chunk0", "next_chunk_index": 1}
                    ]
                },
            }
            return _FakeHTTPResp(str(payload).replace("'", '"').encode("utf-8"))
        if url.endswith("/result/chunks/1"):
            payload = {"external_links": [{"chunk_index": 1, "external_link": "https://storage.fake/chunk1"}]}
            return _FakeHTTPResp(str(payload).replace("'", '"').encode("utf-8"))
        if url == "https://storage.fake/chunk0":
            return _FakeHTTPResp(bytes0)
        if url == "https://storage.fake/chunk1":
            return _FakeHTTPResp(bytes1)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(dbx, "_detect_active_spark", lambda *a, **kw: None)
    monkeypatch.setattr(dbx, "_try_import", lambda name: None)

    # Pure-stdlib zero-dependency REST Arrow IPC fallback!
    with connect_databricks(
        host="https://adb-rest.azuredatabricks.net",
        token="dapi_test",
        warehouse_id="wh_rest",
    ) as db:
        assert db.transport == "databricks-rest-arrow"
        assert db.is_arrow_native is True
        res = db.query("SELECT x, y FROM main.iot.events")
        assert res.num_rows == 4
        assert res.column("x").to_pylist() == [1.0, 2.0, 3.0, 4.0]
        assert res.column("y").to_pylist() == [10, 20, 30, 40]

    # Official databricks-sdk Statement Execution Arrow IPC path!
    class _FakeStmtExec:
        def execute_statement(self, **kw: Any) -> Any:
            return types.SimpleNamespace(
                statement_id="stmt_sdk",
                status=types.SimpleNamespace(state="SUCCEEDED"),
                result=types.SimpleNamespace(
                    external_links=[
                        types.SimpleNamespace(
                            chunk_index=0,
                            external_link="https://storage.fake/chunk0",
                            http_headers={},
                            next_chunk_index=None,
                        )
                    ]
                ),
            )

    fake_ws = types.SimpleNamespace(statement_execution=_FakeStmtExec())
    with connect_databricks(workspace_client=fake_ws, warehouse_id="wh_sdk", driver="sdk") as db_sdk:
        assert db_sdk.transport == "databricks-sdk-arrow"
        assert db_sdk.is_arrow_native is True
        assert db_sdk.query("SELECT * FROM main.iot.events").num_rows == 2


def test_databricks_automatic_odbc_fallback_simba(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sq_file = tmp_path / "simba_backing.db"
    raw = sqlite3.connect(sq_file)
    raw.execute("CREATE TABLE t (a DOUBLE, b DOUBLE)")
    raw.executemany("INSERT INTO t VALUES (?, ?)", [(1.0, 2.0), (3.0, 4.0)])
    raw.commit()
    raw.close()

    seen_conn_strs: list[str] = []

    def _fake_pyodbc_connect(conn_str: str, **kw: Any) -> sqlite3.Connection:
        seen_conn_strs.append(conn_str)
        return sqlite3.connect(sq_file)

    fake_pyodbc = types.SimpleNamespace(connect=_fake_pyodbc_connect)
    monkeypatch.setattr(dbx, "_detect_active_spark", lambda *a, **kw: None)
    monkeypatch.setattr(dbx, "_try_import", lambda name: fake_pyodbc if name == "pyodbc" else None)

    # No warehouse_id / no token for REST -> automatically falls back to Simba Spark pyodbc!
    with connect_databricks(
        host="https://adb-odbc.azuredatabricks.net",
        http_path="/sql/protocolv1/o/12345/cluster",
    ) as db:
        assert db.transport == "pyodbc"
        assert db.is_arrow_native is False
        assert db.fallback_reason is not None
        assert "Driver={Simba Spark ODBC Driver}" in seen_conn_strs[0]
        assert "Host=adb-odbc.azuredatabricks.net" in seen_conn_strs[0]
        assert "HTTPPath=/sql/protocolv1/o/12345/cluster" in seen_conn_strs[0]
        assert db.query("SELECT * FROM t").num_rows == 2


def test_connect_lakebase_with_oauth_credential_minting(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeDBApi:
        def generate_database_credential(self, **kw: Any) -> Any:
            captured["cred_kw"] = kw
            return types.SimpleNamespace(token="lb_oauth_tok")

    fake_ws = types.SimpleNamespace(database=_FakeDBApi())

    def _fake_connect(uri: str, **kw: Any) -> Any:
        captured["uri"] = uri
        captured["kw"] = kw
        return "mock_lakebase_conn"

    monkeypatch.setattr(dbx, "connect", _fake_connect)
    out = connect_lakebase(
        "ep-demo.database.cloud.databricks.com",
        "analytics",
        user="alice",
        instance_name="prod-lakebase",
        workspace_client=fake_ws,
    )
    assert out == "mock_lakebase_conn"
    assert captured["cred_kw"]["instance_names"] == ["prod-lakebase"]
    assert (
        captured["uri"]
        == "postgresql://alice:lb_oauth_tok@ep-demo.database.cloud.databricks.com:5432/analytics?sslmode=require"
    )


def test_databricks_e2e_tailflow_spark_mapinarrow_uc_volume_and_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("scipy")

    rng = np.random.default_rng(23)
    n_tr, n_te = 160, 32
    y_tr = rng.integers(0, 2, size=n_tr)
    y_te = rng.integers(0, 2, size=n_te)
    x_tr = rng.standard_t(df=4.0, size=(n_tr, 4)) + (2.0 * y_tr - 1.0)[:, None] * 1.4
    x_te = rng.standard_t(df=4.0, size=(n_te, 4)) + (2.0 * y_te - 1.0)[:, None] * 1.4

    tr_tbl = pa.table(
        {
            "row_id": list(range(n_tr)),
            "f0": x_tr[:, 0],
            "f1": x_tr[:, 1],
            "f2": x_tr[:, 2],
            "f3": x_tr[:, 3],
            "status": ["fault" if v else "normal" for v in y_tr],
        }
    )
    te_tbl = pa.table(
        {
            "row_id": list(range(1000, 1000 + n_te)),
            "f0": x_te[:, 0],
            "f1": x_te[:, 1],
            "f2": x_te[:, 2],
            "f3": x_te[:, 3],
            "status": ["fault" if v else "normal" for v in y_te],
        }
    )

    # 1. End-to-end TailFlow fit/predict/transform over DatabricksConnector (Spark Arrow)
    class _FakeSparkDF:
        def __init__(self, tbl: pa.Table) -> None:
            self._tbl = tbl
            self.dtypes = [
                (
                    f.name,
                    "bigint" if pa.types.is_integer(f.type) else ("string" if pa.types.is_string(f.type) else "double"),
                )
                for f in tbl.schema
            ]

        def toArrow(self) -> pa.Table:
            return self._tbl

        def mapInArrow(self, fn: Any, schema: str) -> tuple[pa.Table, str]:
            out_batches = list(fn(iter(self._tbl.to_batches(max_chunksize=16))))
            return pa.Table.from_batches(out_batches), schema

    class _FakeSpark:
        def sql(self, q: str) -> _FakeSparkDF:
            return _FakeSparkDF(tr_tbl if "train" in q else te_tbl)

    with connect_databricks(spark=_FakeSpark(), catalog="main", schema="iot") as db:
        model = jc.TailFlow(num_blocks=2, hidden_dim=32, max_epochs=12, seed=23).fit(
            db.table("train_sensors"),
            target="status",
            exclude=["row_id"],
        )
        assert model.score(db.table("test_sensors")) > 0.80

        # 2. Distributed Spark mapInArrow scoring
        scored_tbl, out_ddl = score_spark_dataframe(model, _FakeSparkDF(te_tbl), keep_columns=True)
        assert scored_tbl.num_rows == n_te
        assert "`prediction` string" in out_ddl
        assert "`log_prob` double" in out_ddl
        assert "`anomaly_score` double" in out_ddl
        assert "`prob_fault` double" in out_ddl
        assert "prediction" in scored_tbl.schema.names

    # 3. Unity Catalog Volume save/load via SDK Files API
    volume_store: dict[str, bytes] = {}

    class _FakeFilesAPI:
        def upload(self, path: str, stream: io.BytesIO, overwrite: bool = True) -> None:
            volume_store[path] = stream.read()

        def download(self, path: str) -> Any:
            return types.SimpleNamespace(contents=io.BytesIO(volume_store[path]))

    fake_ws = types.SimpleNamespace(files=_FakeFilesAPI())
    with connect_databricks(workspace_client=fake_ws, warehouse_id="wh1", driver="sdk") as db_sdk:
        vol_path = "/Volumes/main/ml/artifacts/tailflow_v1.pt"
        db_sdk.save_model(model, vol_path)
        assert vol_path in volume_store
        reloaded = db_sdk.load_model(jc.TailFlow, vol_path)
        assert np.array_equal(reloaded.predict(te_tbl), model.predict(te_tbl))

    # 4. MLflow Unity Catalog pyfunc wrapper & registration
    ckpt = tmp_path / "mlflow_tf.pt"
    model.save(ckpt)
    pyfunc = TailFlowMLflowModel()
    pyfunc.load_context(types.SimpleNamespace(artifacts={"tailflow_checkpoint": str(ckpt)}))
    preds_out = pyfunc.predict(None, te_tbl)
    if isinstance(preds_out, dict):
        assert len(preds_out["prediction"]) == n_te
    else:
        assert len(preds_out) == n_te and "log_prob" in preds_out.columns

    mlflow_calls: dict[str, Any] = {}

    class _FakePythonModel:
        pass

    fake_mlflow = types.SimpleNamespace(
        set_registry_uri=lambda uri: mlflow_calls.__setitem__("registry_uri", uri),
        pyfunc=types.SimpleNamespace(
            PythonModel=_FakePythonModel,
            log_model=lambda **kw: mlflow_calls.__setitem__("log_model", kw) or "logged_model_info",
        ),
        models=types.SimpleNamespace(infer_signature=lambda inp, out: "mock_sig"),
    )
    monkeypatch.setattr(dbx, "_try_import", lambda name: fake_mlflow if name == "mlflow" else None)
    logged = log_tailflow_to_mlflow(
        model,
        registered_model_name="main.ml.tailflow_sensor_v1",
        input_example=te_tbl.slice(0, 5),
    )
    assert logged == "logged_model_info"
    assert mlflow_calls["registry_uri"] == "databricks-uc"
    assert mlflow_calls["log_model"]["registered_model_name"] == "main.ml.tailflow_sensor_v1"
    assert mlflow_calls["log_model"]["signature"] == "mock_sig"
