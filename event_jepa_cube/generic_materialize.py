"""Materialize any DuckDB 2.0 file into the v7 edge parquet and quad IPC.

Roles come from catalog types and declared keys. Nothing here matches a
column name, a table name, or a hospital prefix. A short code and a long
description are both ``VARCHAR``; the split is the average length of a
sample, not a prefix. Declared foreign keys become edges. Other identifier
columns on the same row become edges by co-occurrence.

JSON and VARIANT values are opened with parsers-rs ``json_fast`` when that
extension imports. Top-level scalar keys are then projected in DuckDB.
Without the extension those columns are skipped and listed on the result;
the stdlib ``json`` module is not a stand-in. Edge batches are encoded with
dataplane-rs ``quad_fast`` (Arrow IPC), one length-prefixed frame per batch.

The quad model has no time column. Time rides the graph IRI ``urn:epoch:N``.
Subject and predicate are IRIs; the object is an ``xsd:string`` literal.

Entity IDs are scoped by source namespace, schema, table and key columns.
Declared foreign keys resolve to their referenced entity scope. Composite key
values are JSON arrays, so embedded separators cannot collide.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .identity import entity_scope

_TEXT_AVG_MAX = 128
_LENGTH_SAMPLE = 256
_JSON_SAMPLE = 32
_DEFAULT_BATCH = 8192
_XSD_STRING = "http://www.w3.org/2001/XMLSchema#string"
_SKIP_SCHEMAS = frozenset({"information_schema", "pg_catalog"})

_TEMPORAL = frozenset(
    {
        "TIMESTAMP",
        "TIMESTAMPTZ",
        "TIMESTAMP WITH TIME ZONE",
        "TIMESTAMP_TZ",
        "DATETIME",
        "DATE",
        "TIME",
        "TIME WITH TIME ZONE",
    }
)
_INTEGER = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "SHORT",
        "INTEGER",
        "INT",
        "INT1",
        "INT2",
        "INT4",
        "INT8",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UINT",
        "UBIGINT",
        "UHUGEINT",
    }
)
_MEASURE = frozenset({"DOUBLE", "FLOAT", "REAL", "DECIMAL", "NUMERIC"})
_JSON = frozenset({"JSON", "VARIANT"})
_TEXT = frozenset({"VARCHAR", "TEXT", "CHAR", "BPCHAR", "STRING", "CHARACTER"})

_QUAD_INSTALL = (
    "quad_fast from dataplane-rs is required to encode edges. "
    "Build quad-fast-py (maturin develop in dataplane-rs/quad-fast-py) and import it."
)


@dataclass(frozen=True)
class MaterializeResult:
    """Files written for one database, plus JSON columns that were not expanded."""

    edges_path: str
    ontology_path: str
    quads_path: str
    n_edges: int
    json_columns_skipped: tuple[str, ...]


@dataclass(frozen=True)
class _Column:
    name: str
    index: int
    family: str


@dataclass(frozen=True)
class _ForeignKey:
    name: str
    columns: tuple[str, ...]
    referenced_table: str
    referenced_columns: tuple[str, ...]


@dataclass(frozen=True)
class _Table:
    database: str
    schema: str
    name: str
    columns: tuple[_Column, ...]
    primary_key: tuple[str, ...]
    foreign_keys: tuple[_ForeignKey, ...]

    def qualified(self) -> str:
        return f"{_quote_ident(self.schema)}.{_quote_ident(self.name)}"

    def label(self) -> str:
        return f"{self.schema}.{self.name}"


def require_duckdb_2() -> None:
    """Raise when the installed DuckDB module is older than 2.0."""
    version = getattr(duckdb, "__version__", "")
    major_text = str(version).split(".", 1)[0]
    digits = "".join(ch for ch in major_text if ch.isdigit())
    if not digits:
        raise RuntimeError(f"Cannot read a DuckDB major version from {version!r}. DuckDB 2.0 or newer is required.")
    major = int(digits)
    if major < 2:
        raise RuntimeError(f"DuckDB {version} is installed. This path requires DuckDB 2.0 or newer.")


def materialize_generic(
    db_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    batch_size: int = _DEFAULT_BATCH,
    source_namespace: str | None = None,
) -> MaterializeResult:
    """Scan ``db_path`` once into edges, an ontology parquet, and quad IPC frames.

    ``output_dir`` receives ``edges.parquet``, ``ontology.parquet``, and
    ``edges.quads.ipc``. The IPC file is a sequence of big-endian uint32
    lengths followed by one ``quad_fast.build_quad_ipc`` buffer each.
    """
    require_duckdb_2()
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    build_quad_ipc = _load_quad_fast()
    source = Path(db_path)
    if not source.is_file():
        raise FileNotFoundError(f"DuckDB database does not exist: {source}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    edges_path = out / "edges.parquet"
    ontology_path = out / "ontology.parquet"
    quads_path = out / "edges.quads.ipc"
    written: tuple[Path, ...] = (edges_path, ontology_path, quads_path)
    manifest_path = out / "identity_manifest.json"
    written += (manifest_path,)
    namespace = source_namespace or source.resolve().as_uri()
    for path in written:
        if path.exists():
            path.unlink()

    connection = duckdb.connect(str(source), read_only=True)
    try:
        edge_sql, ontology_sql, skipped = _plan(connection, namespace)
        if not edge_sql:
            raise ValueError("database produced no edges")
        union = "\nUNION ALL\n".join(edge_sql)
        connection.execute(f"CREATE TEMP TABLE _jcube_edges AS {union}")
        count_row = connection.execute("SELECT count(*) FROM _jcube_edges").fetchone()
        n_edges = 0 if count_row is None else int(count_row[0])
        if n_edges == 0:
            raise ValueError("database produced no edges")
        connection.execute(
            "COPY ("
            "SELECT CAST(subject_id AS VARCHAR) AS subject_id, "
            "CAST(predicate AS VARCHAR) AS predicate, "
            "CAST(object_id AS VARCHAR) AS object_id, "
            "CAST(t_epoch AS DOUBLE) AS t_epoch "
            "FROM _jcube_edges"
            f") TO {_quote_literal(str(edges_path))} (FORMAT PARQUET)"
        )
        _write_ontology(connection, ontology_sql, ontology_path)
        _write_quads(connection, quads_path, batch_size, build_quad_ipc)
        manifest_path.write_text(
            json.dumps({"version": "source-table-key-v1", "source_namespace": namespace}, indent=2)
        )
    except Exception:
        for path in written:
            if path.exists():
                path.unlink()
        raise
    finally:
        connection.close()

    return MaterializeResult(
        edges_path=str(edges_path),
        ontology_path=str(ontology_path),
        quads_path=str(quads_path),
        n_edges=n_edges,
        json_columns_skipped=tuple(sorted(skipped)),
    )


def _load_quad_fast() -> Any:
    try:
        from quad_fast import build_quad_ipc
    except ImportError as exc:
        raise ImportError(_QUAD_INSTALL) from exc
    return build_quad_ipc


def _json_loads() -> Any | None:
    try:
        from json_fast import loads
    except ImportError:
        return None
    return loads


def _plan(connection: duckdb.DuckDBPyConnection, namespace: str) -> tuple[list[str], list[str], list[str]]:
    tables = _discover(connection)
    has_json = any(column.family == "json" for table in tables for column in table.columns)
    loads = _json_loads() if has_json else None
    edge_sql: list[str] = []
    ontology_sql: list[str] = []
    skipped: list[str] = []
    for table in tables:
        edges, ontology, table_skipped = _table_plan(connection, table, loads, namespace, tables)
        edge_sql.extend(edges)
        if ontology:
            ontology_sql.append(ontology)
        skipped.extend(table_skipped)
    return edge_sql, ontology_sql, skipped


def _discover(connection: duckdb.DuckDBPyConnection) -> list[_Table]:
    rows = connection.execute(
        """
        SELECT database_name, schema_name, table_name
        FROM duckdb_tables()
        WHERE COALESCE(internal, FALSE) = FALSE
          AND COALESCE(temporary, FALSE) = FALSE
        ORDER BY database_name, schema_name, table_name
        """
    ).fetchall()
    tables: list[_Table] = []
    for database_name, schema_name, table_name in rows:
        database = str(database_name)
        schema = str(schema_name)
        name = str(table_name)
        if schema.lower() in _SKIP_SCHEMAS:
            continue
        tables.append(_load_table(connection, database, schema, name))
    return tables


def _load_table(connection: duckdb.DuckDBPyConnection, database: str, schema: str, name: str) -> _Table:
    column_rows = connection.execute(
        """
        SELECT column_name, column_index, data_type
        FROM duckdb_columns()
        WHERE database_name = ? AND schema_name = ? AND table_name = ?
        ORDER BY column_index
        """,
        [database, schema, name],
    ).fetchall()
    columns = tuple(
        _Column(str(column_name), int(column_index), _family(str(data_type)))
        for column_name, column_index, data_type in column_rows
    )
    constraint_rows = connection.execute(
        """
        SELECT constraint_type, constraint_name, constraint_column_names, referenced_table, referenced_column_names
        FROM duckdb_constraints()
        WHERE database_name = ? AND schema_name = ? AND table_name = ?
          AND constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY')
        ORDER BY constraint_index
        """,
        [database, schema, name],
    ).fetchall()
    primary: list[str] = []
    foreign: list[_ForeignKey] = []
    for constraint_type, constraint_name, column_names, target, target_columns in constraint_rows:
        names = tuple(str(column) for column in (column_names or ()) if column is not None and str(column))
        if constraint_type == "PRIMARY KEY":
            for column in names:
                if column not in primary:
                    primary.append(column)
        elif names:
            label = str(constraint_name).strip() if constraint_name else ""
            foreign.append(_ForeignKey(label, names, str(target), tuple(target_columns or ())))
    return _Table(database, schema, name, columns, tuple(primary), tuple(foreign))


def _family(data_type: str) -> str:
    """Map one DuckDB type string to a role. Nested values are skipped."""
    raw = data_type.strip().upper()
    if raw.endswith("[]") or raw.startswith(("STRUCT", "LIST", "MAP", "UNION", "ARRAY")):
        return "skip"
    base = raw.split("(", 1)[0].strip()
    if base in _TEMPORAL:
        return "temporal"
    if base in _MEASURE:
        return "measure"
    if base in _JSON:
        return "json"
    if base in _TEXT:
        return "text_candidate"
    if base in _INTEGER or base == "UUID":
        return "identifier"
    return "skip"


def _table_plan(
    connection: duckdb.DuckDBPyConnection,
    table: _Table,
    loads: Any | None,
    namespace: str,
    tables: list[_Table],
) -> tuple[list[str], str, list[str]]:
    refined = _refine_text(connection, table)
    identifiers = [column for column in refined if column.family == "identifier"]
    texts = [column for column in refined if column.family == "text"]
    temporal = [column for column in refined if column.family == "temporal"]
    by_name = {column.name: column for column in refined}
    key_names = table.primary_key or ((identifiers[0].name,) if identifiers else ())
    subject_identity = _identity_sql(table, key_names, namespace) if key_names else None
    fk_subject_sql = subject_identity
    skipped: list[str] = []
    extra_endpoints: list[tuple[str, str]] = []
    extra_text: list[str] = []
    for column in refined:
        if column.family != "json":
            continue
        qualified = f"{table.label()}.{column.name}"
        if loads is None:
            skipped.append(qualified)
            continue
        for key in _scalar_keys(connection, table, column.name, loads):
            extracted = _json_value_sql(column.name, key)
            average = _average_length(connection, table.qualified(), extracted)
            predicate = f"{qualified}.{key}"
            if average is None:
                continue
            if average > _TEXT_AVG_MAX:
                extra_text.append(extracted)
            else:
                extra_endpoints.append((predicate, extracted))

    covered: set[str] = set()
    fk_edges: list[tuple[str, str]] = []
    for foreign in table.foreign_keys:
        if fk_subject_sql is None:
            break
        if any(column not in by_name for column in foreign.columns):
            continue
        covered.update(foreign.columns)
        predicate = foreign.name or f"{table.label()}.{foreign.columns[0]}"
        target = next(
            (
                item
                for item in tables
                if item.database == table.database
                and item.schema == table.schema
                and item.name == foreign.referenced_table
            ),
            None,
        )
        if target is None or not target.primary_key:
            raise ValueError(f"cannot resolve referenced key scope for {table.label()}.{foreign.name}")
        mapping = dict(zip(foreign.referenced_columns, foreign.columns, strict=True))
        if set(target.primary_key) == set(mapping):
            values = tuple(mapping[column] for column in target.primary_key)
            object_sql = _identity_sql(target, target.primary_key, namespace, values=values)
        else:
            # A foreign key to an alternate UNIQUE key still denotes the target
            # primary entity, not a new alias entity.
            target_id = _identity_sql(target, target.primary_key, namespace, alias="_jcube_ref")
            conditions = " AND ".join(
                f"_jcube_ref.{_quote_ident(right)} = _jcube_source.{_quote_ident(left)}"
                for right, left in mapping.items()
            )
            object_sql = f"(SELECT {target_id} FROM {target.qualified()} AS _jcube_ref WHERE {conditions})"
        fk_edges.append((predicate, object_sql))

    co_edges: list[tuple[str, str]] = []
    if subject_identity is not None and len(identifiers) >= 2:
        for column in identifiers:
            if column.name in key_names or column.name in covered:
                continue
            co_edges.append((f"{table.label()}.{column.name}", _identity_sql(table, (column.name,), namespace)))

    time_sql = f"COALESCE(epoch({_quote_ident(temporal[0].name)}), 0)" if temporal else "0"
    selects: list[str] = []
    subject_exprs: list[str] = []
    if subject_identity is not None and (co_edges or extra_endpoints):
        subject_sql = subject_identity
        subject_exprs.append(subject_sql)
        for predicate, object_sql in co_edges:
            selects.append(_edge_select(table.qualified(), subject_sql, predicate, object_sql, time_sql))
        for predicate, object_sql in extra_endpoints:
            selects.append(
                _edge_select(
                    table.qualified(),
                    subject_sql,
                    predicate,
                    _identity_value_sql(table, (predicate,), namespace, (object_sql,)),
                    time_sql,
                )
            )
    if fk_subject_sql is not None and fk_edges:
        if fk_subject_sql not in subject_exprs:
            subject_exprs.append(fk_subject_sql)
        for predicate, object_sql in fk_edges:
            selects.append(_edge_select(table.qualified(), fk_subject_sql, predicate, object_sql, time_sql))

    ontology = ""
    text_exprs = [_cast_column(column.name) for column in texts]
    text_exprs.extend(extra_text)
    if selects and text_exprs and subject_exprs:
        ontology = _ontology_select(table.qualified(), subject_exprs, text_exprs)
    return selects, ontology, skipped


def _refine_text(connection: duckdb.DuckDBPyConnection, table: _Table) -> tuple[_Column, ...]:
    refined: list[_Column] = []
    declared = set(table.primary_key) | {name for fk in table.foreign_keys for name in fk.columns}
    for column in table.columns:
        family = "identifier" if column.name in declared else column.family
        if family == "text_candidate":
            average = _average_length(connection, table.qualified(), _quote_ident(column.name))
            family = "identifier" if average is None or average <= _TEXT_AVG_MAX else "text"
        refined.append(_Column(column.name, column.index, family))
    return tuple(refined)


def _identity_value_sql(
    table: _Table,
    columns: tuple[str, ...],
    namespace: str,
    expressions: tuple[str, ...],
) -> str:
    guards = " OR ".join(f"({expression}) IS NULL" for expression in expressions)
    values = ", ".join(expressions)
    prefix = _quote_literal(entity_scope(namespace, table.schema, table.name, columns))
    return f"CASE WHEN {guards} THEN NULL ELSE {prefix} || CAST(to_json(list_value({values})) AS VARCHAR) END"


def _identity_sql(
    table: _Table,
    columns: tuple[str, ...],
    namespace: str,
    *,
    values: tuple[str, ...] | None = None,
    alias: str = "",
) -> str:
    names = values if values is not None else columns
    prefix = alias + "." if alias else ""
    expressions = tuple(f"CAST({prefix}{_quote_ident(name)} AS VARCHAR)" for name in names)
    return _identity_value_sql(table, columns, namespace, expressions)


def _scalar_keys(
    connection: duckdb.DuckDBPyConnection,
    table: _Table,
    column: str,
    loads: Any,
) -> list[str]:
    rows = connection.execute(
        f"""
        SELECT CAST({_quote_ident(column)} AS VARCHAR) AS document
        FROM {table.qualified()}
        WHERE {_quote_ident(column)} IS NOT NULL
        LIMIT {_JSON_SAMPLE}
        """
    ).fetchall()
    found: set[str] = set()
    for (document,) in rows:
        if not isinstance(document, str) or not document:
            continue
        try:
            value = loads(document)
        except Exception:
            continue
        if not isinstance(value, dict):
            continue
        for key, item in value.items():
            if isinstance(key, str) and _is_scalar(item):
                found.add(key)
    return sorted(found)


def _is_scalar(value: object) -> bool:
    if isinstance(value, (dict, list)):
        return False
    return value is None or isinstance(value, (str, int, float))


def _average_length(connection: duckdb.DuckDBPyConnection, table_sql: str, value_sql: str) -> float | None:
    row = connection.execute(
        f"""
        SELECT avg(length(CAST(sampled AS VARCHAR)))
        FROM (
            SELECT {value_sql} AS sampled
            FROM {table_sql}
            WHERE {value_sql} IS NOT NULL
            LIMIT {_LENGTH_SAMPLE}
        ) length_sample
        """
    ).fetchone()
    if row is None or row[0] is None:
        return None
    return float(row[0])


def _json_value_sql(column: str, key: str) -> str:
    escaped = key.replace("\\", "\\\\").replace('"', '\\"')
    path = _quote_literal(f'$."{escaped}"')
    return f"json_extract_string(CAST({_quote_ident(column)} AS VARCHAR), {path})"


def _edge_select(table_sql: str, subject_sql: str, predicate: str, object_sql: str, time_sql: str) -> str:
    return (
        "SELECT "
        f"{subject_sql} AS subject_id, "
        f"{_quote_literal(predicate)} AS predicate, "
        f"{object_sql} AS object_id, "
        f"CAST({time_sql} AS DOUBLE) AS t_epoch "
        f"FROM {table_sql} AS _jcube_source "
        f"WHERE {subject_sql} IS NOT NULL AND {object_sql} IS NOT NULL"
    )


def _ontology_select(table_sql: str, subjects: list[str], texts: list[str]) -> str:
    payload = "concat_ws(' ', " + ", ".join(texts) + ")"
    parts: list[str] = []
    for subject_sql in subjects:
        parts.append(
            "SELECT "
            f"CAST({subject_sql} AS VARCHAR) AS node_id, "
            f"CAST({payload} AS VARCHAR) AS text_payload "
            f"FROM {table_sql} "
            f"WHERE {subject_sql} IS NOT NULL AND {payload} IS NOT NULL AND {payload} <> ''"
        )
    return "\nUNION ALL\n".join(parts)


def _write_ontology(connection: duckdb.DuckDBPyConnection, parts: list[str], path: Path) -> None:
    if not parts:
        empty = pa.table(
            {
                "node_id": pa.array([], type=pa.string()),
                "text_payload": pa.array([], type=pa.string()),
            }
        )
        pq.write_table(empty, path)
        return
    union = "\nUNION ALL\n".join(parts)
    connection.execute(
        "COPY ("
        "SELECT CAST(node_id AS VARCHAR) AS node_id, "
        "string_agg(DISTINCT CAST(text_payload AS VARCHAR), ' ' "
        "ORDER BY CAST(text_payload AS VARCHAR)) AS text_payload "
        f"FROM ({union}) ontology_rows GROUP BY node_id ORDER BY node_id"
        f") TO {_quote_literal(str(path))} (FORMAT PARQUET)"
    )


def _write_quads(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    batch_size: int,
    build_quad_ipc: Any,
) -> None:
    reader = connection.sql("SELECT subject_id, predicate, object_id, t_epoch FROM _jcube_edges").to_arrow_reader(
        batch_size=batch_size
    )
    with path.open("wb") as handle:
        for batch in reader:
            quads = _quads_from_batch(batch)
            if not quads:
                continue
            payload = build_quad_ipc(quads)
            handle.write(struct.pack(">I", len(payload)))
            handle.write(payload)


def _quads_from_batch(batch: pa.RecordBatch) -> list[tuple[Any, ...]]:
    subjects = batch.column(0).to_pylist()
    predicates = batch.column(1).to_pylist()
    objects = batch.column(2).to_pylist()
    times = batch.column(3).to_pylist()
    quads: list[tuple[Any, ...]] = []
    for subject, predicate, obj, when in zip(subjects, predicates, objects, times, strict=True):
        if subject is None or predicate is None or obj is None:
            continue
        epoch = 0 if when is None else int(float(when))
        quads.append(
            (
                ("iri", "urn:id:" + quote(str(subject), safe="")),
                "urn:pred:" + quote(str(predicate), safe=""),
                ("literal", str(obj), _XSD_STRING, None),
                ("iri", f"urn:epoch:{epoch}"),
            )
        )
    return quads


def _cast_column(name: str) -> str:
    return f"CAST({_quote_ident(name)} AS VARCHAR)"


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
