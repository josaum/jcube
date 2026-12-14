"""Tests for Arrow-native database connectors, ODBC fallback, and TailFlow/HyperTailFlow DX."""

from __future__ import annotations

import gc
import sqlite3
import types
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import pytest

import event_jepa_cube as jc
from event_jepa_cube import db_connectors
from event_jepa_cube.db_connectors import (
    TabularArrowAdapter,
    available_db_drivers,
    connect,
)


def test_available_db_drivers_report() -> None:
    assert isinstance(jc.__version__, str) and len(jc.__version__.split(".")) == 3
    drivers = available_db_drivers()
    assert "duckdb-arrow" in drivers
    assert drivers["duckdb-arrow"]["available"] is True
    assert drivers["duckdb-arrow"]["arrow_native"] is True
    assert "adbc-postgresql" in drivers
    assert drivers["adbc-postgresql"]["arrow_native"] is True
    assert "pyodbc" in drivers
    assert drivers["pyodbc"]["arrow_native"] is False
    assert "sqlite3" in drivers
    assert drivers["sqlite3"]["available"] is True


def test_duckdb_arrow_native_query_stream_tableref_and_write(tmp_path: Path) -> None:
    db_file = tmp_path / "telemetry.duckdb"
    tbl = pa.table(
        {
            "row_id": [1, 2, 3, 4],
            "temp": [20.5, 22.0, 19.8, 35.1],
            "pressure": [1.01, 1.03, 0.99, 1.45],
            "status": ["ok", "ok", "ok", "fault"],
        }
    )

    with connect(db_file) as db:
        assert db.transport == "duckdb-arrow"
        assert db.is_arrow_native is True
        assert db.fallback_reason is None
        assert db.write("telemetry", tbl, mode="replace") == 4
        assert "telemetry" in db.tables()

        # Lazy composable TableRef
        ref = db.table("telemetry").select("row_id", "temp", "pressure").where("temp > 20").order_by("row_id DESC")
        res = ref.to_arrow()
        assert isinstance(res, pa.Table)
        assert res.column("row_id").to_pylist() == [4, 2, 1]

        # Streaming Arrow RecordBatchReader + Arrow C Stream protocol
        reader = ref.stream(batch_size=2)
        assert isinstance(reader, pa.RecordBatchReader)
        assert reader.read_all().num_rows == 3
        via_c_stream = pa.Table.from_batches(pa.RecordBatchReader.from_stream(ref))
        assert via_c_stream.num_rows == 3

        # Append write-back
        assert db.write("telemetry", tbl.slice(0, 2), mode="append") == 2
        assert db.table("telemetry").to_arrow().num_rows == 6
        assert db.schema("telemetry").names == ["row_id", "temp", "pressure", "status"]


def test_parquet_and_arrow_ipc_file_connectors(tmp_path: Path) -> None:
    tbl = pa.table({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    pq_path = tmp_path / "sample.parquet"
    ipc_path = tmp_path / "sample.arrow"
    pq.write_table(tbl, pq_path)
    with pa.OSFile(str(ipc_path), "wb") as sink:
        with pa_ipc.new_file(sink, tbl.schema) as writer:
            writer.write_table(tbl)

    with connect(pq_path) as db_pq:
        assert db_pq.is_arrow_native is True
        assert db_pq.table("data").to_arrow().num_rows == 3

    with connect(ipc_path) as db_ipc:
        assert db_ipc.is_arrow_native is True
        assert db_ipc.table("data").to_arrow().column("b").to_pylist() == [4.0, 5.0, 6.0]


def test_sqlite_connector_query_stream_and_write(tmp_path: Path) -> None:
    sq_path = tmp_path / "app.sqlite"
    with connect(f"sqlite:///{sq_path}", driver="sqlite3") as db:
        assert db.transport == "sqlite3"
        assert db.is_arrow_native is False
        n = db.write("metrics", pa.table({"k": [1, 2, 3], "v": [10.0, 20.0, 30.0]}))
        assert n == 3
        assert "metrics" in db.tables()
        out = db.table("metrics").where("k >= 2").order_by("k ASC").to_arrow()
        assert out.column("v").to_pylist() == [20.0, 30.0]
        streamed = db.stream("SELECT * FROM metrics", batch_size=2).read_all()
        assert streamed.num_rows == 3


@pytest.mark.parametrize("consume", ["all", "partial", "none", "raise"])
def test_scoped_adbc_closes_reader_before_cursor(consume: str) -> None:
    events: list[str] = []

    class Reader:
        def read_all(self) -> None:
            events.append("read_all")

        def read_next_batch(self) -> None:
            events.append("read_next_batch")

        def close(self) -> None:
            events.append("reader_close")

    class Cursor:
        def execute(self, sql: str) -> None:
            events.append("execute")

        def fetch_record_batch(self) -> Reader:
            return Reader()

        def close(self) -> None:
            events.append("cursor_close")

    class Handle:
        def cursor(self) -> Cursor:
            return Cursor()

    db = db_connectors.DatabaseConnector(
        uri="sqlite://",
        scheme="sqlite",
        transport="adbc-sqlite",
        is_arrow_native=True,
        backend_handle=Handle(),
    )
    if consume == "raise":
        with pytest.raises(RuntimeError, match="consumer failure"), db.stream_scoped("SELECT 1"):
            raise RuntimeError("consumer failure")
    else:
        with db.stream_scoped("SELECT 1") as reader:
            if consume == "all":
                reader.read_all()
            elif consume == "partial":
                reader.read_next_batch()
            assert "cursor_close" not in events
    assert events[-2:] == ["reader_close", "cursor_close"]


@pytest.mark.parametrize("failure", ["execute", "fetch"])
def test_scoped_adbc_closes_cursor_on_open_failure(failure: str) -> None:
    events: list[str] = []

    class Cursor:
        def execute(self, sql: str) -> None:
            if failure == "execute":
                raise RuntimeError("execute failed")

        def fetch_record_batch(self) -> None:
            raise RuntimeError("fetch failed")

        def close(self) -> None:
            events.append("cursor_close")

    class Handle:
        def cursor(self) -> Cursor:
            return Cursor()

    db = db_connectors.DatabaseConnector(
        uri="sqlite://",
        scheme="sqlite",
        transport="adbc-sqlite",
        is_arrow_native=True,
        backend_handle=Handle(),
    )
    with pytest.raises(RuntimeError, match=f"{failure} failed"), db.stream_scoped("SELECT 1"):
        pytest.fail("opening the stream should fail")
    assert events == ["cursor_close"]


def test_scoped_adbc_refuses_buffering_fallback_and_closes_cursor() -> None:
    events: list[str] = []

    class Cursor:
        def execute(self, sql: str) -> None:
            events.append("execute")

        def fetch_arrow_table(self) -> pa.Table:
            pytest.fail("scoped streaming must not materialize the result")

        def close(self) -> None:
            events.append("cursor_close")

    class Handle:
        def cursor(self) -> Cursor:
            return Cursor()

    db = db_connectors.DatabaseConnector(
        uri="sqlite://",
        scheme="sqlite",
        transport="adbc-sqlite",
        is_arrow_native=True,
        backend_handle=Handle(),
    )
    with pytest.raises(NotImplementedError, match="streaming batches"), db.stream_scoped("SELECT 1"):
        pytest.fail("opening the stream should fail")
    assert events == ["cursor_close"]


def test_scoped_stream_rejects_non_adbc_transport() -> None:
    db = db_connectors.DatabaseConnector(
        uri="sqlite://",
        scheme="sqlite",
        transport="sqlite3",
        is_arrow_native=False,
        backend_handle=object(),
    )
    with pytest.raises(NotImplementedError, match="ADBC transport"), db.stream_scoped("SELECT 1"):
        pytest.fail("opening the stream should fail")


def test_scoped_adbc_sqlite_survives_gc_and_releases_resources(tmp_path: Path) -> None:
    pytest.importorskip("adbc_driver_sqlite.dbapi")
    sq_path = tmp_path / "scoped.sqlite"
    with sqlite3.connect(sq_path) as raw:
        raw.execute("CREATE TABLE metrics (k INTEGER)")
        raw.executemany("INSERT INTO metrics VALUES (?)", [(1,), (2,), (3,)])
    with connect(f"sqlite:///{sq_path}", driver="adbc") as db:
        assert db.transport == "adbc-sqlite"
        with db.stream_scoped("SELECT k FROM metrics ORDER BY k") as reader:
            gc.collect()
            assert reader.read_all().column("k").to_pylist() == [1, 2, 3]
        with db.stream_scoped("SELECT k FROM metrics"):
            pass  # An unread reader is closed before its cursor.
        with pytest.raises(RuntimeError, match="consumer stopped"):
            with db.stream_scoped("SELECT k FROM metrics WHERE k > ?", params=(1,)) as reader:
                assert reader.read_next_batch().column(0).to_pylist() == [2, 3]
                raise RuntimeError("consumer stopped")
        assert db.query("SELECT COUNT(*) AS n FROM metrics").column("n").to_pylist() == [3]


def test_arrow_native_adbc_prioritized_first(monkeypatch: pytest.MonkeyPatch) -> None:
    ingested: list[tuple[str, pa.Table, str]] = []
    sample = pa.table({"x1": [1.0, 2.0], "x2": [3.0, 4.0]})

    class _FakeADBCCursor:
        def execute(self, sql: str, params: Any = None) -> None:
            self._sql = sql

        def fetch_arrow_table(self) -> pa.Table:
            return sample

        def fetch_record_batch(self) -> pa.RecordBatchReader:
            return pa.RecordBatchReader.from_batches(sample.schema, sample.to_batches())

        def adbc_ingest(self, table_name: str, data: pa.Table, mode: str = "create") -> None:
            ingested.append((table_name, data, mode))

        def close(self) -> None:
            pass

    class _FakeADBCConn:
        def cursor(self) -> _FakeADBCCursor:
            return _FakeADBCCursor()

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    fake_adbc = types.SimpleNamespace(connect=lambda uri, **kw: _FakeADBCConn())
    real_try = db_connectors._try_import

    def _patched_import(name: str) -> Any | None:
        if name == "adbc_driver_postgresql.dbapi":
            return fake_adbc
        return real_try(name)

    monkeypatch.setattr(db_connectors, "_try_import", _patched_import)

    with connect("postgresql://user:pass@localhost:5432/prod") as db:
        assert db.transport == "adbc-postgresql"
        assert db.is_arrow_native is True
        assert db.attempted_transports == ("adbc-postgresql",)
        assert db.fallback_reason is None
        assert db.query("SELECT * FROM t").num_rows == 2
        assert db.stream("SELECT * FROM t").read_all().num_rows == 2
        assert db.write("scored", sample, mode="replace") == 2
        assert len(ingested) == 1 and ingested[0][0] == "scored"


def test_automatic_fallback_from_arrow_to_plain_odbc(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Seed a real sqlite database to act as the backing store for fake pyodbc
    sq_file = tmp_path / "odbc_backing.db"
    raw = sqlite3.connect(sq_file)
    raw.execute("CREATE TABLE sensors (id INTEGER, f1 DOUBLE, f2 DOUBLE)")
    raw.executemany("INSERT INTO sensors VALUES (?, ?, ?)", [(1, 1.5, 2.5), (2, 3.5, 4.5), (3, -1.0, 0.5)])
    raw.commit()
    raw.close()

    seen_conn_strs: list[str] = []

    def _fake_pyodbc_connect(conn_str: str, **kwargs: Any) -> sqlite3.Connection:
        seen_conn_strs.append(conn_str)
        return sqlite3.connect(sq_file)

    fake_pyodbc = types.SimpleNamespace(connect=_fake_pyodbc_connect)

    def _no_arrow_only_pyodbc(name: str) -> Any | None:
        if name == "pyodbc":
            return fake_pyodbc
        return None

    monkeypatch.setattr(db_connectors, "_try_import", _no_arrow_only_pyodbc)
    monkeypatch.setattr(
        db_connectors,
        "_open_duckdb_attached",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("postgres scanner unavailable offline")),
    )

    with connect("postgresql://alice:secret@db.internal:5432/analytics") as db:
        assert db.transport == "pyodbc"
        assert db.is_arrow_native is False
        assert db.fallback_reason is not None
        assert "adbc-postgresql" in db.attempted_transports
        assert "duckdb-postgres" in db.attempted_transports
        assert "pyodbc" in db.attempted_transports
        assert seen_conn_strs and "Server=db.internal" in seen_conn_strs[0]

        tbl = db.table("sensors").where("id >= 2").to_arrow()
        assert isinstance(tbl, pa.Table)
        assert tbl.num_rows == 2
        assert db.stream("SELECT * FROM sensors", batch_size=2).read_all().num_rows == 3
        assert db.write("out_tbl", pa.table({"a": [1, 2], "b": [0.1, 0.2]})) == 2
        assert db.query("SELECT * FROM out_tbl").num_rows == 2


def test_arrow_odbc_preferred_before_plain_pyodbc(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = pa.table({"x": [1.0, 2.0, 3.0]})

    fake_arrow_odbc = types.SimpleNamespace(
        read_arrow_batches_from_odbc=lambda query, connection_string, batch_size=65536: sample.to_batches()
    )

    def _only_arrow_odbc(name: str) -> Any | None:
        if name == "arrow_odbc":
            return fake_arrow_odbc
        return None

    monkeypatch.setattr(db_connectors, "_try_import", _only_arrow_odbc)

    with connect("odbc://DSN=EnterpriseERP") as db:
        assert db.transport == "arrow-odbc"
        assert db.is_arrow_native is True
        assert db.query("SELECT x FROM ledger").num_rows == 3


def test_wrap_existing_dbapi_connection() -> None:
    raw = sqlite3.connect(":memory:")
    raw.execute("CREATE TABLE t (a DOUBLE, b DOUBLE)")
    raw.executemany("INSERT INTO t VALUES (?, ?)", [(1.0, 2.0), (3.0, 4.0)])
    raw.commit()

    with connect(dbapi_connection=raw) as db:
        assert db.transport == "dbapi"
        assert db.is_arrow_native is False
        assert db.query("SELECT * FROM t").num_rows == 2
    # Connector does not close caller-owned handle
    assert raw.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 2
    raw.close()


def test_tabular_arrow_adapter_zero_leakage_and_alignment() -> None:
    train = pa.table(
        {
            "id": [1, 2, 3, 4],
            "f1": [1.0, 2.0, None, 4.0],
            "f2": [10.0, 20.0, 30.0, 40.0],
            "label": ["a", "a", "b", "b"],
        }
    )
    adapter = TabularArrowAdapter()
    x_tr, y_tr, _ = adapter.fit_extract(train, target="label", exclude=["id"])
    assert adapter.feature_names == ("f1", "f2")
    assert x_tr.shape == (4, 2)
    assert x_tr[2, 0] == pytest.approx(2.0)  # median of [1, 2, 4]
    assert y_tr is not None and y_tr.tolist() == ["a", "a", "b", "b"]

    # Permuted columns + extra column + null filled with TRAINING median
    test = pa.table({"extra": ["x", "y"], "f2": [100.0, 200.0], "f1": [None, 5.0]})
    x_te, _ = adapter.transform_extract(test)
    assert x_te.shape == (2, 2)
    assert x_te[0, 0] == pytest.approx(2.0)
    assert x_te[1, 1] == pytest.approx(200.0)

    # Missing required feature raises actionable error
    with pytest.raises(ValueError, match="missing fitted feature columns"):
        adapter.transform_extract(pa.table({"f1": [1.0]}))


def test_tailflow_db_end_to_end_fit_predict_transform_and_writeback(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("scipy")

    rng = np.random.default_rng(7)
    n_tr, n_te = 180, 40
    y_tr_bin = rng.integers(0, 2, size=n_tr)
    y_te_bin = rng.integers(0, 2, size=n_te)
    x_tr = rng.standard_t(df=4.0, size=(n_tr, 4)) + (2.0 * y_tr_bin - 1.0)[:, None] * 1.4
    x_te = rng.standard_t(df=4.0, size=(n_te, 4)) + (2.0 * y_te_bin - 1.0)[:, None] * 1.4

    # Inject a null in train & test to test training-median zero-leakage imputation
    f0_tr: list[float | None] = x_tr[:, 0].tolist()
    f0_tr[3] = None
    f0_te: list[float | None] = x_te[:, 0].tolist()
    f0_te[1] = None

    train_tbl = pa.table(
        {
            "row_id": list(range(n_tr)),
            "f0": f0_tr,
            "f1": x_tr[:, 1].tolist(),
            "f2": x_tr[:, 2].tolist(),
            "f3": x_tr[:, 3].tolist(),
            "status": ["fault" if v == 1 else "normal" for v in y_tr_bin],
        }
    )
    # Deliberately permute column order in test table
    test_tbl = pa.table(
        {
            "f3": x_te[:, 3].tolist(),
            "row_id": list(range(1000, 1000 + n_te)),
            "f1": x_te[:, 1].tolist(),
            "f0": f0_te,
            "f2": x_te[:, 2].tolist(),
            "status": ["fault" if v == 1 else "normal" for v in y_te_bin],
        }
    )

    db_path = tmp_path / "dx_demo.duckdb"
    with connect(db_path) as db:
        db.write("train_events", train_tbl)
        db.write("test_events", test_tbl)

        # Zero-config TailFlow: no in_dim, no num_classes needed!
        model = jc.TailFlow(num_blocks=2, hidden_dim=32, max_epochs=15, seed=7)
        model.fit(db.table("train_events"), target="status", exclude=["row_id"])

        assert model.feature_names_ == ("f0", "f1", "f2", "f3")
        assert model.config.in_dim == 4
        assert model.config.num_classes == 2

        preds = model.predict(db.table("test_events"))
        probs = model.predict_proba(db.table("test_events"))
        acc = model.score(db.table("test_events"))
        assert preds.shape == (n_te,)
        assert set(preds.tolist()).issubset({"normal", "fault"})
        assert probs.shape == (n_te, 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert acc > 0.80

        # Exact bijective transform <-> inverse_transform round-trip
        z = model.transform(db.table("test_events"))
        x_rec = model.inverse_transform(z)
        x_aligned, _ = model._tabular_adapter.transform_extract(db.table("test_events"))  # type: ignore[union-attr]
        assert z.shape == (n_te, 4)
        assert np.all(np.isfinite(z))
        assert np.allclose(x_rec, x_aligned, atol=1e-4, rtol=1e-4)

        # Arrow prediction output + write-back to DB
        scored_arrow = model.predict_arrow(db.table("test_events"))
        assert "prediction" in scored_arrow.schema.names
        assert "log_prob" in scored_arrow.schema.names
        assert "anomaly_score" in scored_arrow.schema.names
        assert "prob_fault" in scored_arrow.schema.names
        assert "prob_normal" in scored_arrow.schema.names
        assert db.write("scored_events", scored_arrow) == n_te
        assert db.table("scored_events").to_arrow().num_rows == n_te

        # Save + reload preserves Arrow schema adapter & class names
        ckpt = tmp_path / "tailflow_db.pt"
        model.save(ckpt)
        reloaded = jc.TailFlow.load(ckpt)
        assert reloaded.feature_names_ == ("f0", "f1", "f2", "f3")
        assert np.array_equal(reloaded.predict(db.table("test_events")), preds)

    # One-liner TailFlow.from_db directly from URI
    one_liner = jc.TailFlow.from_db(
        db_path,
        "SELECT f0, f1, f2, f3, status FROM train_events",
        target="status",
        num_blocks=2,
        hidden_dim=32,
        max_epochs=8,
        seed=7,
    )
    assert one_liner.feature_names_ == ("f0", "f1", "f2", "f3")
    assert one_liner.predict(test_tbl).shape == (n_te,)


def test_tailflow_unsupervised_fit_transform_over_dbapi_fallback() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("scipy")

    rng = np.random.default_rng(11)
    x = rng.standard_t(df=5.0, size=(120, 3))
    raw = sqlite3.connect(":memory:")
    with connect(dbapi_connection=raw) as db:
        db.write("signals", pa.table({"s0": x[:, 0], "s1": x[:, 1], "s2": x[:, 2]}))
        model = jc.TailFlow(num_blocks=2, hidden_dim=24, max_epochs=8, seed=11)
        z = model.fit_transform(db.table("signals"))
        assert z.shape == (120, 3)
        x_rec = model.inverse_transform(z)
        assert np.allclose(x_rec, x, atol=1e-4, rtol=1e-4)
        mean_ll = model.score(db.table("signals"))
        assert np.isfinite(mean_ll)
        anom = model.predict(db.table("signals"))
        assert anom.shape == (120,)
        assert np.all(np.isfinite(anom))
    raw.close()


def test_hypertailflow_db_zero_shot_compile_predict_and_transform() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("scipy")

    rng = np.random.default_rng(19)
    n_tr, n_te = 120, 30
    y_tr = rng.integers(0, 2, size=n_tr)
    y_te = rng.integers(0, 2, size=n_te)
    x_tr = rng.standard_t(df=5.0, size=(n_tr, 5)) + (2.0 * y_tr - 1.0)[:, None] * 1.5
    x_te = rng.standard_t(df=5.0, size=(n_te, 5)) + (2.0 * y_te - 1.0)[:, None] * 1.5

    tr_tbl = pa.table({**{f"c{i}": x_tr[:, i] for i in range(5)}, "cls": ["hi" if v else "lo" for v in y_tr]})
    te_tbl = pa.table({**{f"c{i}": x_te[:, i] for i in range(5)}, "cls": ["hi" if v else "lo" for v in y_te]})

    with connect(":memory:") as db:
        db.write("sup", tr_tbl)
        db.write("qry", te_tbl)

        from event_jepa_cube.reference_hyper_tail_flow import HyperTailFlow

        hyper = HyperTailFlow(num_blocks=2, hidden_dim=32, seed=19)
        compiled = hyper.compile_table(db.table("sup"), target="cls")
        preds = compiled.predict(db.table("qry"))
        probs = compiled.predict_proba(db.table("qry"))
        z = compiled.transform(db.table("qry"))
        x_rec = compiled.inverse_transform(z)
        out_tbl = compiled.predict_arrow(db.table("qry"))

        assert preds.shape == (n_te,)
        assert set(preds.tolist()).issubset({"hi", "lo"})
        assert probs.shape == (n_te, 2)
        assert z.shape == (n_te, 5)
        assert np.allclose(x_rec, x_te, atol=1e-4, rtol=1e-4)
        assert compiled.score(db.table("qry")) > 0.75
        assert "prediction" in out_tbl.schema.names and "anomaly_score" in out_tbl.schema.names


def test_adbc_stream_and_exported_reader_own_their_cursor(tmp_path: Path) -> None:
    pytest.importorskip("adbc_driver_sqlite.dbapi")
    path = tmp_path / "catalog.sqlite"
    with sqlite3.connect(path) as raw:
        raw.execute('CREATE TABLE "a.b" (id INTEGER PRIMARY KEY AUTOINCREMENT)')
        raw.execute('INSERT INTO "a.b" VALUES (5)')
        raw.execute('CREATE VIEW v AS SELECT * FROM "a.b"')
    with connect(f"sqlite:///{path}", driver="adbc") as db:
        reader = db.stream("SELECT ? AS answer", (42,))
        assert isinstance(reader, pa.RecordBatchReader)
        gc.collect()
        assert reader.read_all().to_pylist() == [{"answer": 42}]
        exported = pa.RecordBatchReader.from_stream(db.table("v"))
        gc.collect()
        assert exported.read_all().to_pylist() == [{"id": 5}]
        with db.catalog_stream() as catalog:
            assert catalog.read_all().to_pylist() == [
                {"table_schema": "main", "table_name": name} for name in ("a.b", "v")
            ]
        with db.catalog_stream():
            pass
        assert db.query("SELECT 1").num_rows == 1


def test_catalog_stream_keeps_names_separate_and_isolates_attachments(tmp_path: Path) -> None:
    with connect(tmp_path / "catalog.duckdb") as db:
        for statement in (
            "CREATE SCHEMA other",
            "CREATE TABLE main.t(id INTEGER)",
            "CREATE VIEW other.t AS SELECT * FROM main.t",
            """CREATE TABLE other."a.b"(id INTEGER)""",
            "ATTACH ':memory:' AS unrelated",
            "CREATE TABLE unrelated.main.hidden(id INTEGER)",
        ):
            db._handle.execute(statement)
        with db.catalog_stream(batch_size=1) as reader:
            assert [batch.to_pylist() for batch in reader] == [
                [{"table_schema": schema, "table_name": name}]
                for schema, name in (("main", "t"), ("other", "a.b"), ("other", "t"))
            ]
        attached = db_connectors.DatabaseConnector(
            uri="",
            scheme="duckdb",
            transport=db.transport,
            is_arrow_native=True,
            backend_handle=db._handle,
            attached_alias="unrelated",
            owns_handle=False,
        )
        with attached.catalog_stream() as reader:
            assert reader.read_all().to_pylist() == [{"table_schema": "main", "table_name": "hidden"}]
