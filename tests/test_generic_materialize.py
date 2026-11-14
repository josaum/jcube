"""Generic DuckDB 2.0 materializer: types and constraints, not column names."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from urllib.parse import quote

import duckdb
import pyarrow.parquet as pq
import pytest

from event_jepa_cube.duckdb_connector import DuckDBConnector
from event_jepa_cube.generic_materialize import materialize_generic, require_duckdb_2

_ROOT = Path(__file__).resolve().parents[2]
_QUAD = _ROOT / "dataplane-rs" / "quad-fast-py"
if _QUAD.is_dir() and str(_QUAD) not in sys.path:
    sys.path.insert(0, str(_QUAD))
_JSON = _ROOT / "parsers-rs" / "json-fast-py" / "json_fast"
if any(_JSON.glob("_core.*")) and str(_JSON.parent) not in sys.path:
    sys.path.insert(0, str(_JSON.parent))

quad_fast = pytest.importorskip("quad_fast")

_NOTE = "N" * 200
_XSD_STRING = "http://www.w3.org/2001/XMLSchema#string"


def _build_mixed(path: Path) -> None:
    connection = duckdb.connect(str(path))
    connection.execute(
        """
        CREATE TABLE places (id VARCHAR PRIMARY KEY, label VARCHAR);
        CREATE TABLE visits (
            person_id INTEGER PRIMARY KEY,
            code VARCHAR,
            place_id VARCHAR,
            happened TIMESTAMP,
            amount DOUBLE,
            note VARCHAR,
            payload JSON,
            FOREIGN KEY (place_id) REFERENCES places(id)
        );
        CREATE TABLE "Visit Log" ("at" VARCHAR, buddy INTEGER, when_ts TIMESTAMP);
        CREATE TABLE only_measure (amount DECIMAL(10, 2), flag BOOLEAN);
        CREATE TABLE people (
            person_id INTEGER PRIMARY KEY,
            manager_id INTEGER,
            FOREIGN KEY (manager_id) REFERENCES people(person_id)
        );
        """
    )
    connection.execute("INSERT INTO places VALUES ('p1', 'lab')")
    connection.execute(
        "INSERT INTO visits VALUES (?, ?, ?, TIMESTAMP '2024-01-02 03:04:05', 1.5, ?, ?)",
        [7, "A1", "p1", _NOTE, '{"ticket": "T-9", "nested": {"a": 1}}'],
    )
    connection.execute("INSERT INTO visits VALUES (8, 'B', NULL, NULL, NULL, NULL, NULL)")
    connection.execute("""INSERT INTO "Visit Log" VALUES ('x', 9, TIMESTAMP '2024-05-01 00:00:00')""")
    connection.execute("INSERT INTO only_measure VALUES (3.25, TRUE)")
    connection.execute("INSERT INTO people VALUES (1, NULL)")
    connection.execute("INSERT INTO people VALUES (2, 1)")
    connection.close()


def _constraint_name(path: Path, table: str) -> str:
    connection = duckdb.connect(str(path), read_only=True)
    try:
        row = connection.execute(
            """
            SELECT constraint_name
            FROM duckdb_constraints()
            WHERE table_name = ? AND constraint_type = 'FOREIGN KEY'
            """,
            [table],
        ).fetchone()
    finally:
        connection.close()
    assert row is not None and row[0]
    return str(row[0])


def _epoch(path: Path, sql: str) -> float:
    connection = duckdb.connect(str(path), read_only=True)
    try:
        row = connection.execute(sql).fetchone()
    finally:
        connection.close()
    assert row is not None
    return float(row[0])


def _edges(path: str) -> list[dict[str, object]]:
    table = pq.read_table(path)
    assert table.schema.names == ["subject_id", "predicate", "object_id", "t_epoch"]
    rows: list[dict[str, object]] = []
    for index in range(table.num_rows):
        rows.append(
            {
                "subject_id": table.column("subject_id")[index].as_py(),
                "predicate": table.column("predicate")[index].as_py(),
                "object_id": table.column("object_id")[index].as_py(),
                "t_epoch": table.column("t_epoch")[index].as_py(),
            }
        )
    return rows


def _ipc_frames(path: Path) -> list[bytes]:
    data = path.read_bytes()
    frames: list[bytes] = []
    cursor = 0
    while cursor < len(data):
        (size,) = struct.unpack_from(">I", data, cursor)
        cursor += 4
        frames.append(data[cursor : cursor + size])
        cursor += size
    assert cursor == len(data)
    return frames


def _id(table: str, columns: tuple[str, ...], *values: str) -> str:
    scope = json.dumps(["test-source", "main", table, list(columns)], separators=(",", ":"))
    return "urn:jcube:entity:v1:" + scope + ":" + json.dumps(list(values), separators=(",", ":"))


def test_installed_duckdb_is_at_least_2() -> None:
    require_duckdb_2()
    assert int(str(duckdb.__version__).split(".", 1)[0]) >= 2


def test_require_duckdb_2_rejects_older(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(duckdb, "__version__", "1.5.2")
    with pytest.raises(RuntimeError, match="2.0"):
        require_duckdb_2()


def test_connector_rejects_older_duckdb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(duckdb, "__version__", "1.5.2")
    with pytest.raises(RuntimeError, match="2.0"):
        DuckDBConnector()


def test_cli_requires_a_database_or_both_parquet_paths() -> None:
    pytest.importorskip("torch")
    from event_jepa_cube.scale_pipeline_v7 import main

    with pytest.raises(SystemExit):
        main([])


def test_types_and_constraints_become_edges(tmp_path: Path) -> None:
    database = tmp_path / "mixed.duckdb"
    _build_mixed(database)
    visit_epoch = _epoch(database, "SELECT epoch(happened) FROM visits WHERE person_id = 7")
    log_epoch = _epoch(database, 'SELECT epoch(when_ts) FROM "Visit Log"')
    visit_fk = _constraint_name(database, "visits")
    people_fk = _constraint_name(database, "people")
    result = materialize_generic(database, tmp_path / "out", batch_size=2, source_namespace="test-source")
    edges = _edges(result.edges_path)
    found = {(row["subject_id"], row["predicate"], row["object_id"]): row["t_epoch"] for row in edges}

    expected = {
        (_id("places", ("id",), "p1"), "main.places.label", _id("places", ("label",), "lab")): 0.0,
        (_id("visits", ("person_id",), "7"), "main.visits.code", _id("visits", ("code",), "A1")): visit_epoch,
        (_id("visits", ("person_id",), "7"), visit_fk, _id("places", ("id",), "p1")): visit_epoch,
        (_id("visits", ("person_id",), "8"), "main.visits.code", _id("visits", ("code",), "B")): 0.0,
        (_id("Visit Log", ("at",), "x"), "main.Visit Log.buddy", _id("Visit Log", ("buddy",), "9")): log_epoch,
        (_id("people", ("person_id",), "2"), people_fk, _id("people", ("person_id",), "1")): 0.0,
    }
    try:
        from json_fast import loads
    except ImportError:
        loads = None
    if loads is None:
        assert "main.visits.payload" in result.json_columns_skipped
    else:
        assert result.json_columns_skipped == ()
        expected[
            (
                _id("visits", ("person_id",), "7"),
                "main.visits.payload.ticket",
                _id("visits", ("main.visits.payload.ticket",), "T-9"),
            )
        ] = visit_epoch
        assert loads('{"ticket": "T-9"}')["ticket"] == "T-9"

    assert found.keys() == expected.keys()
    for key, epoch in expected.items():
        assert found[key] == pytest.approx(epoch)
    assert result.n_edges == len(edges)

    blob = " ".join(str(value) for row in edges for value in row.values())
    assert "ID_CD_" not in blob
    assert "source_db" not in blob
    assert _NOTE not in blob
    assert "1.5" not in blob
    assert "3.25" not in blob

    ontology = pq.read_table(result.ontology_path)
    assert ontology.schema.names == ["node_id", "text_payload"]
    assert ontology.column("node_id").to_pylist() == [_id("visits", ("person_id",), "7")]
    assert ontology.column("text_payload").to_pylist() == [_NOTE]

    frames = _ipc_frames(Path(result.quads_path))
    assert len(frames) >= 2
    quads = [quad for frame in frames for quad in quad_fast.read_quad_ipc(frame)]
    coded = [quad for quad in quads if quad[2][1] == _id("visits", ("code",), "A1")]
    assert len(coded) == 1
    subject, predicate, obj, graph, _provenance = coded[0]
    assert subject == ("iri", "urn:id:" + quote(_id("visits", ("person_id",), "7"), safe=""))
    assert predicate == "urn:pred:main.visits.code"
    assert obj[:3] == ("literal", _id("visits", ("code",), "A1"), _XSD_STRING)
    assert graph == ("iri", f"urn:epoch:{int(visit_epoch)}")
    logged = [quad for quad in quads if quad[2][1] == _id("Visit Log", ("buddy",), "9")]
    assert logged and "Visit%20Log" in logged[0][1]


def test_measure_only_database_raises(tmp_path: Path) -> None:
    database = tmp_path / "measures.duckdb"
    connection = duckdb.connect(str(database))
    connection.execute("CREATE TABLE totals (amount DOUBLE, flag BOOLEAN)")
    connection.execute("INSERT INTO totals VALUES (1.0, FALSE)")
    connection.close()
    with pytest.raises(ValueError, match="no edges") as raised:
        materialize_generic(database, tmp_path / "out")
    assert "ID_CD" not in str(raised.value)


def test_missing_database_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "missing.duckdb"
    with pytest.raises(FileNotFoundError):
        materialize_generic(missing, tmp_path / "out")
    assert not missing.exists()


def test_composite_foreign_key_is_one_object(tmp_path: Path) -> None:
    database = tmp_path / "composite.duckdb"
    connection = duckdb.connect(str(database))
    connection.execute(
        """
        CREATE TABLE owner (a INTEGER, b INTEGER, PRIMARY KEY (a, b));
        CREATE TABLE tag (
            tag_id INTEGER PRIMARY KEY,
            a INTEGER,
            b INTEGER,
            FOREIGN KEY (a, b) REFERENCES owner(a, b)
        );
        INSERT INTO owner VALUES (4, 5);
        INSERT INTO tag VALUES (1, 4, 5);
        """
    )
    connection.close()
    result = materialize_generic(database, tmp_path / "out", source_namespace="test-source")
    edges = _edges(result.edges_path)
    matched = [row for row in edges if row["object_id"] == _id("owner", ("a", "b"), "4", "5")]
    assert len(matched) == 1
    assert matched[0]["subject_id"] == _id("tag", ("tag_id",), "1")
    assert matched[0]["predicate"] == _constraint_name(database, "tag")
    assert not any(row["predicate"] in {"main.tag.a", "main.tag.b"} for row in edges)


def test_equal_keys_are_separate_but_foreign_unique_key_resolves_parent(tmp_path):
    database = tmp_path / "keys.duckdb"
    connection = duckdb.connect(str(database))
    connection.execute("""
        CREATE TABLE parent (id INTEGER PRIMARY KEY, code VARCHAR UNIQUE, label VARCHAR);
        CREATE TABLE child (id INTEGER PRIMARY KEY, parent_code VARCHAR REFERENCES parent(code));
        INSERT INTO parent VALUES (1, 'external', 'example');
        INSERT INTO child VALUES (1, 'external');
    """)
    connection.close()
    result = materialize_generic(database, tmp_path / "out", source_namespace="test-source")
    edges = _edges(result.edges_path)
    child = next(row for row in edges if row["predicate"] == _constraint_name(database, "child"))
    parent = next(row for row in edges if row["predicate"] == "main.parent.label")
    assert child["subject_id"] != parent["subject_id"]
    assert child["object_id"] == parent["subject_id"]
    assert child["object_id"] == _id("parent", ("id",), "1")
    assert json.loads((tmp_path / "out/identity_manifest.json").read_text())["source_namespace"] == "test-source"
    other = materialize_generic(database, tmp_path / "other", source_namespace="different-source")
    assert {row["subject_id"] for row in edges}.isdisjoint(row["subject_id"] for row in _edges(other.edges_path))


def test_composite_values_with_separator_characters_do_not_alias(tmp_path):
    database = tmp_path / "tuples.duckdb"
    connection = duckdb.connect(str(database))
    connection.execute("""
        CREATE TABLE parent (a VARCHAR, b VARCHAR, PRIMARY KEY(a,b));
        CREATE TABLE child (id INTEGER PRIMARY KEY, x VARCHAR, y VARCHAR,
                            FOREIGN KEY(x,y) REFERENCES parent(a,b));
    """)
    for index, pair in enumerate((("a\x1fb", "c"), ("a", "b\x1fc"))):
        connection.execute("INSERT INTO parent VALUES (?,?)", pair)
        connection.execute("INSERT INTO child VALUES (?,?,?)", [index, *pair])
    connection.close()
    result = materialize_generic(database, tmp_path / "out", source_namespace="test-source")
    objects = [row["object_id"] for row in _edges(result.edges_path)]
    assert len(objects) == len(set(objects)) == 2


def test_composite_primary_key_is_used_for_every_subject_role(tmp_path):
    database = tmp_path / "composite_subject.duckdb"
    connection = duckdb.connect(str(database))
    connection.execute("""
        CREATE TABLE records (a INTEGER, b INTEGER, label VARCHAR, PRIMARY KEY(a,b));
        INSERT INTO records VALUES (1,2,'left'),(1,3,'right');
    """)
    connection.close()
    result = materialize_generic(database, tmp_path / "out", source_namespace="test-source")
    subjects = {row["subject_id"] for row in _edges(result.edges_path)}
    assert subjects == {_id("records", ("a", "b"), "1", "2"), _id("records", ("a", "b"), "1", "3")}
