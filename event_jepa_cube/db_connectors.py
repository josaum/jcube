"""Arrow-native database connectors with automatic plain-ODBC fallback.

Connects to DuckDB, PostgreSQL, SQLite, MySQL/MariaDB, Arrow Flight SQL,
Snowflake, BigQuery, Databricks, SQL Server, Oracle, ClickHouse, Parquet/CSV/IPC
files, and generic ODBC/DB-API 2.0 sources while **always preferring Apache Arrow
native transports first**:

1. **Arrow-native Tier 1 (always attempted first):**
   - **ADBC** (``adbc_driver_postgresql``, ``adbc_driver_sqlite``,
     ``adbc_driver_flightsql``, ``adbc_driver_snowflake``, ``adbc_driver_bigquery``,
     ``adbc_driver_duckdb``) — zero-copy Arrow C Data Interface streaming.
   - **DuckDB 2.0 native Arrow** — zero-copy ``to_arrow_table()`` /
     ``to_arrow_reader()`` for local DuckDB, Parquet/CSV/IPC, and attached
     PostgreSQL / MySQL / SQLite / Flight SQL (``airport``) catalogs.
   - **ConnectorX** — Rust Arrow-native scanner when installed.
2. **Arrow-over-ODBC Tier 2a:**
   - ``arrow-odbc`` — streams Arrow ``RecordBatch``es directly over any ODBC DSN.
3. **Plain ODBC / DB-API 2.0 Fallback Tier 2b:**
   - ``pyodbc`` / ``turbodbc`` / ``sqlite3`` / user-supplied DB-API 2.0 connection —
     chunked ``fetchmany`` converted seamlessly into ``pyarrow.RecordBatch`` /
     ``pyarrow.Table`` so downstream models (``TailFlow``, ``HyperTailFlow``)
     **always** consume Apache Arrow uniformly.

Quick Start::

    import event_jepa_cube as jc

    with jc.connect("prod.duckdb") as db:
        model = jc.TailFlow().fit(db.table("telemetry"), target="fault")
        preds = model.predict(db.table("telemetry_live"))
        latent = model.transform(db.table("telemetry_live"))
        scored = model.predict_arrow(db.table("telemetry_live"))
        db.write("telemetry_scored", scored)
"""

from __future__ import annotations

import importlib
import math
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import quote, unquote, urlparse

import pyarrow as pa
import pyarrow.types as pat

try:
    import duckdb

    _DUCKDB_AVAILABLE = True
except ImportError:
    _DUCKDB_AVAILABLE = False
    duckdb = None  # type: ignore[assignment]

try:
    import numpy as np
    from numpy.typing import NDArray

    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False
    np = None  # type: ignore[assignment]
    NDArray = Any  # type: ignore[assignment,misc]

FloatArray = Any

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FILE_SUFFIXES = (".duckdb", ".ddb", ".parquet", ".pq", ".csv", ".tsv", ".arrow", ".ipc", ".feather")
_SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")

_DRIVER_CATALOG: tuple[tuple[str, str, bool, str], ...] = (
    ("duckdb-arrow", "duckdb", True, "pip install duckdb"),
    ("adbc-postgresql", "adbc_driver_postgresql.dbapi", True, "pip install adbc-driver-postgresql"),
    ("adbc-sqlite", "adbc_driver_sqlite.dbapi", True, "pip install adbc-driver-sqlite"),
    ("adbc-flightsql", "adbc_driver_flightsql.dbapi", True, "pip install adbc-driver-flightsql"),
    ("adbc-snowflake", "adbc_driver_snowflake.dbapi", True, "pip install adbc-driver-snowflake"),
    ("adbc-bigquery", "adbc_driver_bigquery.dbapi", True, "pip install adbc-driver-bigquery"),
    ("connectorx", "connectorx", True, "pip install connectorx"),
    ("arrow-odbc", "arrow_odbc", True, "pip install arrow-odbc"),
    ("pyodbc", "pyodbc", False, "pip install pyodbc"),
    ("turbodbc", "turbodbc", False, "pip install turbodbc"),
    ("sqlite3", "sqlite3", False, "Python stdlib"),
)


def _try_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _quote_ident(name: str) -> str:
    """Validate and double-quote a SQL identifier (supports dotted ``schema.table``)."""
    parts = name.split(".")
    if not parts or any(not _SAFE_IDENT_RE.match(p) for p in parts):
        raise ValueError(
            f"Invalid SQL identifier {name!r}. Use letters, digits, underscores, and optional 'schema.table' dots."
        )
    return ".".join(f'"{p}"' for p in parts)


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def available_db_drivers() -> dict[str, dict[str, Any]]:
    """Inspect which Arrow-native and ODBC fallback drivers are installed locally."""
    status: dict[str, dict[str, Any]] = {}
    for name, mod_name, arrow_native, install_hint in _DRIVER_CATALOG:
        mod = _try_import(mod_name)
        status[name] = {
            "available": mod is not None,
            "arrow_native": arrow_native,
            "module": mod_name,
            "install": install_hint,
        }
    return status


def _detect_scheme(uri: str) -> str:
    raw = uri.strip()
    lower = raw.lower()
    if raw == ":memory:":
        return "duckdb"
    if lower.startswith("odbc://") or ("driver=" in lower and ";" in raw) or lower.startswith("dsn="):
        return "odbc"
    if "://" in raw:
        parsed = urlparse(raw)
        scheme = parsed.scheme.lower()
        if scheme in ("postgres", "postgresql"):
            return "postgresql"
        if scheme in ("mysql", "mariadb"):
            return "mysql"
        if scheme in ("flightsql", "grpc", "grpc+tls", "grpc+tcp"):
            return "flightsql"
        if scheme in ("mssql", "sqlserver", "mssql+pyodbc", "mssql+odbc"):
            return "mssql"
        if scheme in ("s3", "gs", "gcs", "abfs", "abfss", "http", "https"):
            return "duckdb-file"
        return scheme
    if lower.endswith(_SQLITE_SUFFIXES):
        return "sqlite"
    if lower.endswith(_FILE_SUFFIXES):
        return "duckdb-file" if not lower.endswith((".duckdb", ".ddb")) else "duckdb"
    return "duckdb"


def _sqlite_path_from_uri(uri: str) -> str:
    if uri.lower().startswith("sqlite:///"):
        return unquote(uri[len("sqlite:///") :])
    if uri.lower().startswith("sqlite://"):
        return unquote(uri[len("sqlite://") :])
    return uri


def _duckdb_path_from_uri(uri: str) -> str:
    if uri == ":memory:":
        return ":memory:"
    if uri.lower().startswith("duckdb:///"):
        return unquote(uri[len("duckdb:///") :])
    if uri.lower().startswith("duckdb://"):
        rest = unquote(uri[len("duckdb://") :])
        return ":memory:" if rest in ("", ":memory:") else rest
    return uri


def _odbc_str_from_uri(uri: str, explicit_odbc: str | None = None) -> str:
    if explicit_odbc:
        return explicit_odbc
    raw = uri.strip()
    if raw.lower().startswith("odbc://"):
        return unquote(raw[len("odbc://") :])
    if ("driver=" in raw.lower() and ";" in raw) or raw.lower().startswith("dsn="):
        return raw
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    parts: list[str] = []
    if scheme in ("postgres", "postgresql"):
        parts.append("Driver={PostgreSQL Unicode}")
    elif scheme in ("mysql", "mariadb"):
        parts.append("Driver={MySQL ODBC 8.0 Unicode Driver}")
    elif scheme in ("mssql", "sqlserver"):
        parts.append("Driver={ODBC Driver 18 for SQL Server}")
    elif scheme == "snowflake":
        parts.append("Driver={SnowflakeDSIIDriver}")
    elif scheme == "sqlite":
        parts.append("Driver={SQLite3 ODBC Driver}")
        parts.append(f"Database={_sqlite_path_from_uri(raw)}")
        return ";".join(parts) + ";"
    if parsed.hostname:
        parts.append(f"Server={parsed.hostname}")
    if parsed.port:
        parts.append(f"Port={parsed.port}")
    db_name = parsed.path.lstrip("/")
    if db_name:
        parts.append(f"Database={unquote(db_name)}")
    if parsed.username:
        parts.append(f"UID={unquote(parsed.username)}")
    if parsed.password:
        parts.append(f"PWD={unquote(parsed.password)}")
    return ";".join(parts) + (";" if parts else "")


def _decode_legacy_bytes(raw: bytes | bytearray | memoryview) -> str:
    b = bytes(raw)
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace")


def _is_arrow_string_type(dtype: pa.DataType) -> bool:
    return bool(
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(dtype))
    )


def _cast_string_col_to_binary(col: Any, dtype: pa.DataType) -> Any:
    if pa.types.is_large_string(dtype):
        return col.cast(pa.large_binary())
    if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(dtype):
        return col.cast(pa.binary_view())
    return col.cast(pa.binary())


def _sanitize_arrow_utf8(table: pa.Table) -> pa.Table:
    """Repair invalid UTF-8 bytes in Arrow string columns (e.g. legacy CP1252/Latin-1 ERP SQLite)."""
    if table.num_rows == 0:
        return table
    new_cols: list[pa.ChunkedArray | pa.Array] | None = None
    for idx, fobj in enumerate(table.schema):
        if _is_arrow_string_type(fobj.type):
            col = table.column(idx)
            try:
                col.validate(full=True)
            except (pa.ArrowInvalid, UnicodeDecodeError):
                raw_list = _cast_string_col_to_binary(col, fobj.type).to_pylist()
                fixed = pa.array(
                    [_decode_legacy_bytes(v) if v is not None else None for v in raw_list],
                    type=fobj.type,
                )
                if new_cols is None:
                    new_cols = [table.column(i) for i in range(table.num_columns)]
                new_cols[idx] = fixed
    if new_cols is None:
        return table
    return pa.Table.from_arrays(new_cols, schema=table.schema)


def _sanitize_record_batch_utf8(batch: pa.RecordBatch) -> pa.RecordBatch:
    """Repair invalid UTF-8 bytes in a single Arrow RecordBatch (legacy CP1252/Latin-1 SQLite)."""
    if batch.num_rows == 0:
        return batch
    new_cols: list[pa.Array] | None = None
    for idx, fobj in enumerate(batch.schema):
        if _is_arrow_string_type(fobj.type):
            col = batch.column(idx)
            try:
                col.validate(full=True)
            except (pa.ArrowInvalid, UnicodeDecodeError):
                raw_list = _cast_string_col_to_binary(col, fobj.type).to_pylist()
                fixed = pa.array(
                    [_decode_legacy_bytes(v) if v is not None else None for v in raw_list],
                    type=fobj.type,
                )
                if new_cols is None:
                    new_cols = [batch.column(i) for i in range(batch.num_columns)]
                new_cols[idx] = fixed
    if new_cols is None:
        return batch
    return pa.RecordBatch.from_arrays(new_cols, schema=batch.schema)


def _safe_py_array(vals: list[Any], target_type: pa.DataType | None = None) -> pa.Array:
    """Build a PyArrow array resilient to SQLite dynamic typing (mixed int/float/str/bytes)."""
    try:
        if target_type is not None:
            return pa.array(vals, type=target_type, from_pandas=False)
        return pa.array(vals, from_pandas=False)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
        # Promote mixed numeric values (e.g. int + float/Decimal) to float64; otherwise string
        floats: list[float | None] = []
        all_num = True
        for v in vals:
            if v is None:
                floats.append(None)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                floats.append(float(v))
            else:
                all_num = False
                break
        if all_num:
            return pa.array(floats, type=pa.float64())
        return pa.array(
            [
                _decode_legacy_bytes(v)
                if isinstance(v, (bytes, bytearray, memoryview))
                else (None if v is None else str(v))
                for v in vals
            ],
            type=pa.string(),
        )


def _rows_to_record_batch(
    col_names: Sequence[str],
    rows: Sequence[Sequence[Any]],
    schema: pa.Schema | None = None,
) -> pa.RecordBatch:
    if not col_names:
        return pa.RecordBatch.from_pydict({})
    if not rows:
        if schema is not None:
            return pa.RecordBatch.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)
        return pa.RecordBatch.from_pydict({c: [] for c in col_names})
    cols: dict[str, list[Any]] = {c: [] for c in col_names}
    for row in rows:
        for idx, c in enumerate(col_names):
            cols[c].append(row[idx])
    if schema is not None:
        arrays = [_safe_py_array(cols[f.name], target_type=f.type) for f in schema]
        return pa.RecordBatch.from_arrays(arrays, schema=schema)
    arrays_inferred = [_safe_py_array(cols[c]) for c in col_names]
    return pa.RecordBatch.from_arrays(arrays_inferred, names=list(col_names))


def _dbapi_cursor_to_batches(
    cursor: Any,
    *,
    batch_size: int = 65_536,
) -> tuple[pa.Schema, Iterator[pa.RecordBatch]]:
    """Convert any DB-API 2.0 / pyodbc / sqlite3 cursor into chunked Arrow batches."""
    desc = getattr(cursor, "description", None)
    col_names = [str(col[0]) for col in desc] if desc else []
    first_rows = cursor.fetchmany(batch_size) if col_names else []
    first_batch = _rows_to_record_batch(col_names, first_rows)
    schema = first_batch.schema

    def _gen() -> Iterator[pa.RecordBatch]:
        try:
            if first_batch.num_rows > 0:
                yield first_batch
            while col_names:
                more = cursor.fetchmany(batch_size)
                if not more:
                    break
                yield _rows_to_record_batch(col_names, more, schema=schema)
        finally:
            try:
                cursor.close()
            except Exception:
                pass

    return schema, _gen()


def coerce_to_arrow(data: Any) -> pa.Table:
    """Convert TableRef, Arrow objects, DuckDB relations, DataFrames, or dicts into a ``pyarrow.Table``."""
    if isinstance(data, TableRef):
        return data.to_arrow()
    if isinstance(data, pa.Table):
        return data
    if isinstance(data, pa.RecordBatch):
        return pa.Table.from_batches([data])
    if isinstance(data, pa.RecordBatchReader):
        return data.read_all()
    if hasattr(data, "to_arrow_table") and callable(data.to_arrow_table):
        return cast(pa.Table, data.to_arrow_table())
    if hasattr(data, "to_arrow") and callable(data.to_arrow):
        out = data.to_arrow()
        if isinstance(out, pa.Table):
            return out
    if hasattr(data, "__arrow_c_stream__"):
        return pa.Table.from_batches(pa.RecordBatchReader.from_stream(data))
    if isinstance(data, Mapping):
        return pa.Table.from_pydict(dict(data))
    # Pandas DataFrame fallback without hard pandas dependency
    if type(data).__name__ == "DataFrame" and hasattr(data, "columns"):
        return pa.Table.from_pandas(data, preserve_index=False)
    raise TypeError(
        f"Cannot coerce {type(data).__name__} to pyarrow.Table. "
        "Pass a TableRef (db.table(...)), pyarrow.Table, RecordBatchReader, DuckDB relation, "
        "Polars/Pandas DataFrame, or dict of columns."
    )


def is_tabular_arrow_like(obj: Any) -> bool:
    """Return True if *obj* is a database TableRef, Arrow object, DataFrame, or column mapping."""
    if isinstance(obj, (TableRef, pa.Table, pa.RecordBatch, pa.RecordBatchReader, Mapping)):
        return True
    if hasattr(obj, "to_arrow_table") or hasattr(obj, "to_arrow") or hasattr(obj, "__arrow_c_stream__"):
        return True
    return type(obj).__name__ == "DataFrame" and hasattr(obj, "columns")


@dataclass
class TableRef:
    """Lazy, composable reference to a database table or SQL query.

    Plugs directly into ``TailFlow.fit(ref, target=...)``, ``model.predict(ref)``,
    ``model.transform(ref)``, and any library supporting the Arrow C Stream interface.
    """

    connector: DatabaseConnector
    table_name: str | None = None
    raw_sql: str | None = None
    params: Any = None
    columns: tuple[str, ...] | None = None
    where_clauses: tuple[str, ...] = ()
    order_by_clause: str | None = None
    limit_rows: int | None = None

    def select(self, *columns: str) -> TableRef:
        """Return a new ``TableRef`` projecting only *columns*."""
        return TableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=tuple(columns),
            where_clauses=self.where_clauses,
            order_by_clause=self.order_by_clause,
            limit_rows=self.limit_rows,
        )

    def where(self, predicate: str) -> TableRef:
        """Return a new ``TableRef`` with an additional SQL ``WHERE`` predicate."""
        return TableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=self.columns,
            where_clauses=(*self.where_clauses, predicate),
            order_by_clause=self.order_by_clause,
            limit_rows=self.limit_rows,
        )

    def order_by(self, clause: str) -> TableRef:
        """Return a new ``TableRef`` ordered by *clause*."""
        return TableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=self.columns,
            where_clauses=self.where_clauses,
            order_by_clause=clause,
            limit_rows=self.limit_rows,
        )

    def limit(self, n: int) -> TableRef:
        """Return a new ``TableRef`` capped at *n* rows."""
        if n < 0:
            raise ValueError(f"limit must be >= 0, got {n}")
        return TableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=self.columns,
            where_clauses=self.where_clauses,
            order_by_clause=self.order_by_clause,
            limit_rows=int(n),
        )

    def to_sql(self) -> str:
        """Compile this lazy reference into a SQL query string."""
        proj = ", ".join(_quote_ident(c) for c in self.columns) if self.columns else "*"
        if self.raw_sql is not None:
            base_sql = self.raw_sql.strip().rstrip(";")
            if (
                self.columns is None
                and not self.where_clauses
                and self.order_by_clause is None
                and self.limit_rows is None
            ):
                return base_sql
            sql = f"SELECT {proj} FROM ({base_sql}) AS _jcube_src"
        elif self.table_name is not None:
            sql = f"SELECT {proj} FROM {_quote_ident(self.table_name)}"
        else:
            raise ValueError("TableRef requires either table_name or raw_sql")

        if self.where_clauses:
            joined = " AND ".join(f"({clause})" for clause in self.where_clauses)
            sql += f" WHERE {joined}"
        if self.order_by_clause:
            sql += f" ORDER BY {self.order_by_clause}"
        if self.limit_rows is not None:
            sql += f" LIMIT {self.limit_rows}"
        return sql

    def to_arrow(self) -> pa.Table:
        """Execute via the connector's Arrow-native (or ODBC fallback) transport."""
        return self.connector.query(self.to_sql(), params=self.params)

    def stream(self, *, batch_size: int = 65_536) -> pa.RecordBatchReader:
        """Stream results as Arrow ``RecordBatch``es."""
        return self.connector.stream(self.to_sql(), params=self.params, batch_size=batch_size)

    def head(self, n: int = 5) -> pa.Table:
        """Preview the first *n* rows as a ``pyarrow.Table``."""
        return self.limit(n).to_arrow()

    @property
    def schema(self) -> pa.Schema:
        """Inspect Arrow schema without loading the full table."""
        return self.limit(0).to_arrow().schema

    @property
    def column_names(self) -> list[str]:
        """Return ordered column names."""
        return list(self.schema.names)

    def to_numpy(
        self,
        *,
        columns: Sequence[str] | None = None,
        dtype: Any = None,
    ) -> NDArray[Any]:
        """Materialize numeric columns directly into a contiguous 2D NumPy matrix."""
        if not _NUMPY_AVAILABLE:
            raise ImportError("NumPy is required for TableRef.to_numpy()")
        tbl = self.select(*columns).to_arrow() if columns is not None else self.to_arrow()
        adapter = TabularArrowAdapter()
        x_np, _, _ = adapter.fit_extract(tbl, features=list(columns) if columns is not None else None)
        return np.asarray(x_np, dtype=dtype or np.float64)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        reader = self.stream()
        return reader.__arrow_c_stream__(requested_schema)

    def __repr__(self) -> str:
        target = self.table_name or "<sql>"
        return (
            f"TableRef({target!r}, transport={self.connector.transport!r}, "
            f"arrow_native={self.connector.is_arrow_native})"
        )


@dataclass
class TabularArrowAdapter:
    """Zero-leakage Arrow-to-NumPy schema adapter for ``TailFlow`` / ``HyperTailFlow``.

    Records exact feature column ordering, target column name, and training-only
    per-column median fill values so ``.predict()`` / ``.transform()`` align incoming
    database tables by column name automatically.
    """

    feature_names: tuple[str, ...] = ()
    target_name: str | None = None
    time_col: str | None = None
    fill_values: dict[str, float] = field(default_factory=dict)

    @property
    def is_fitted(self) -> bool:
        return len(self.feature_names) > 0

    @staticmethod
    def _is_numeric_field(field_obj: pa.Field) -> bool:
        t = field_obj.type
        return bool(pat.is_floating(t) or pat.is_integer(t) or pat.is_decimal(t) or pat.is_boolean(t))

    @staticmethod
    def _column_to_float64(col: pa.ChunkedArray | pa.Array) -> NDArray[Any]:
        if not _NUMPY_AVAILABLE:
            raise ImportError("NumPy is required for numeric extraction")
        # Fast Arrow C++ cast to float64 preserves nulls as NaN in numpy conversion
        casted = col.cast(pa.float64(), safe=False)
        arr = casted.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        return cast(NDArray[Any], arr)

    def fit_extract(
        self,
        data: Any,
        *,
        target: str | None = None,
        features: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        time_col: str | None = None,
    ) -> tuple[FloatArray, NDArray[Any] | None, pa.Table]:
        """Fit column selection + training medians on *data* and return ``(X, y, arrow_table)``."""
        if not _NUMPY_AVAILABLE:
            raise ImportError("NumPy is required for TabularArrowAdapter")

        tbl = coerce_to_arrow(data)
        if time_col is not None:
            if time_col not in tbl.schema.names:
                raise ValueError(f"time_col={time_col!r} not found in columns {tbl.schema.names}")
            tbl = tbl.sort_by([(time_col, "ascending")])

        excluded = set(exclude or ())
        if target is not None:
            if target not in tbl.schema.names:
                raise ValueError(f"target={target!r} not found in columns {tbl.schema.names}")
            excluded.add(target)
        if time_col is not None and (features is None or time_col not in features):
            excluded.add(time_col)

        if features is not None:
            missing = [c for c in features if c not in tbl.schema.names]
            if missing:
                raise ValueError(f"Missing requested feature columns {missing}; available: {tbl.schema.names}")
            selected = tuple(features)
        else:
            selected = tuple(f.name for f in tbl.schema if f.name not in excluded and self._is_numeric_field(f))
            if not selected:
                raise ValueError(
                    f"No numeric feature columns found in schema {tbl.schema.names} "
                    f"(excluded={sorted(excluded)}). Pass features=[...] explicitly."
                )

        cols_np: list[NDArray[Any]] = []
        fill_vals: dict[str, float] = {}
        for col_name in selected:
            arr = self._column_to_float64(tbl.column(col_name)).copy()
            finite_mask = np.isfinite(arr)
            med = float(np.median(arr[finite_mask])) if np.any(finite_mask) else 0.0
            if not math.isfinite(med):
                med = 0.0
            fill_vals[col_name] = med
            if not np.all(finite_mask):
                arr[~finite_mask] = med
            cols_np.append(arr)

        x_np = np.column_stack(cols_np).astype(np.float64, copy=False)
        y_np: NDArray[Any] | None = None
        if target is not None:
            y_np = tbl.column(target).to_numpy(zero_copy_only=False)

        self.feature_names = selected
        self.target_name = target
        self.time_col = time_col
        self.fill_values = fill_vals
        return x_np, y_np, tbl

    def transform_extract(self, data: Any) -> tuple[FloatArray, pa.Table]:
        """Extract aligned ``X`` matrix from *data* using fitted column names and training medians."""
        if not _NUMPY_AVAILABLE:
            raise ImportError("NumPy is required for TabularArrowAdapter")
        if not self.is_fitted:
            raise RuntimeError("TabularArrowAdapter has not been fitted yet")

        tbl = coerce_to_arrow(data)
        if self.time_col is not None and self.time_col in tbl.schema.names:
            tbl = tbl.sort_by([(self.time_col, "ascending")])

        missing = [c for c in self.feature_names if c not in tbl.schema.names]
        if missing:
            raise ValueError(f"Input table is missing fitted feature columns {missing}; available: {tbl.schema.names}")

        cols_np: list[NDArray[Any]] = []
        for col_name in self.feature_names:
            arr = self._column_to_float64(tbl.column(col_name)).copy()
            finite_mask = np.isfinite(arr)
            if not np.all(finite_mask):
                arr[~finite_mask] = self.fill_values.get(col_name, 0.0)
            cols_np.append(arr)

        return np.column_stack(cols_np).astype(np.float64, copy=False), tbl

    def attach_predictions(
        self,
        source_table: pa.Table | None,
        *,
        prediction: NDArray[Any] | None = None,
        log_prob: NDArray[Any] | None = None,
        anomaly_score: NDArray[Any] | None = None,
        class_probs: NDArray[Any] | None = None,
        classes: NDArray[Any] | None = None,
        evt_p_value: NDArray[Any] | None = None,
        evt_surprise_bits: NDArray[Any] | None = None,
        keep_columns: bool = True,
    ) -> pa.Table:
        """Append model outputs to *source_table* as typed Arrow columns."""
        extra: dict[str, pa.Array] = {}
        if prediction is not None:
            extra["prediction"] = pa.array(prediction.tolist())
        if log_prob is not None:
            extra["log_prob"] = pa.array(log_prob, type=pa.float64())
        if anomaly_score is not None:
            extra["anomaly_score"] = pa.array(anomaly_score, type=pa.float64())
        if class_probs is not None:
            n_cls = class_probs.shape[1]
            labels = classes.tolist() if classes is not None else list(range(n_cls))
            for idx, lbl in enumerate(labels):
                safe_lbl = re.sub(r"[^A-Za-z0-9_]+", "_", str(lbl)).strip("_") or str(idx)
                extra[f"prob_{safe_lbl}"] = pa.array(class_probs[:, idx], type=pa.float64())
        if evt_p_value is not None:
            extra["evt_p_value"] = pa.array(evt_p_value, type=pa.float64())
        if evt_surprise_bits is not None:
            extra["evt_surprise_bits"] = pa.array(evt_surprise_bits, type=pa.float64())

        if source_table is not None and keep_columns:
            out = source_table
            for name, arr in extra.items():
                if name in out.schema.names:
                    idx = out.schema.get_field_index(name)
                    out = out.set_column(idx, name, arr)
                else:
                    out = out.append_column(name, arr)
            return out
        return pa.table(extra)

    def state_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "target_name": self.target_name,
            "time_col": self.time_col,
            "fill_values": dict(self.fill_values),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> TabularArrowAdapter:
        return cls(
            feature_names=tuple(state.get("feature_names", ())),
            target_name=state.get("target_name"),
            time_col=state.get("time_col"),
            fill_values=dict(state.get("fill_values", {})),
        )


class DatabaseConnector:
    """Unified Arrow-first database connector with automatic plain-ODBC fallback.

    Use :func:`connect` to instantiate with automatic transport selection.
    """

    def __init__(
        self,
        *,
        uri: str,
        scheme: str,
        transport: str,
        is_arrow_native: bool,
        backend_handle: Any,
        attempted_transports: Sequence[str] = (),
        fallback_reason: str | None = None,
        attached_alias: str | None = None,
        odbc_connection_string: str | None = None,
        default_file_path: str | None = None,
        owns_handle: bool = True,
    ) -> None:
        self.uri = uri
        self.scheme = scheme
        self.transport = transport
        self.is_arrow_native = is_arrow_native
        self._handle = backend_handle
        self.attempted_transports: tuple[str, ...] = tuple(attempted_transports)
        self.fallback_reason = fallback_reason
        self._attached_alias = attached_alias
        self._odbc_conn_str = odbc_connection_string
        self._default_file_path = default_file_path
        self._owns_handle = owns_handle
        self._closed = False
        self._duckdb_catalog_name: str | None = None

    def __enter__(self) -> DatabaseConnector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying database handle (if owned by this connector)."""
        if self._closed:
            return
        self._closed = True
        if self._owns_handle and self._handle is not None and hasattr(self._handle, "close"):
            try:
                self._handle.close()
            except Exception:
                pass

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"DatabaseConnector ({self.transport}) is closed")

    def info(self) -> dict[str, Any]:
        """Return structured transport and fallback diagnostics."""
        return {
            "scheme": self.scheme,
            "transport": self.transport,
            "is_arrow_native": self.is_arrow_native,
            "attempted_transports": list(self.attempted_transports),
            "fallback_reason": self.fallback_reason,
            "attached_alias": self._attached_alias,
        }

    def __repr__(self) -> str:
        fb = f", fallback_reason={self.fallback_reason!r}" if self.fallback_reason else ""
        return (
            f"DatabaseConnector(scheme={self.scheme!r}, transport={self.transport!r}, "
            f"arrow_native={self.is_arrow_native}{fb})"
        )

    # ------------------------------------------------------------------
    # Query & streaming (always Apache Arrow)
    # ------------------------------------------------------------------

    def query(self, sql: str, params: Any = None) -> pa.Table:
        """Execute *sql* and return results as a ``pyarrow.Table``."""
        self._ensure_open()

        if self.transport.startswith("duckdb"):
            try:
                rel = self._handle.sql(sql, params=params) if params is not None else self._handle.sql(sql)
                tbl = cast(pa.Table, rel.to_arrow_table())
                if self.transport == "duckdb-sqlite":
                    return _sanitize_arrow_utf8(tbl)
                return tbl
            except Exception as exc:
                # Legacy SQLite DBs (e.g. AdventureWorks) store floats inside INTEGER-declared columns;
                # DuckDB sqlite_scanner raises TypeMismatchException -> fall back seamlessly to sqlite3.
                if self.transport == "duckdb-sqlite" and "mismatch type" in str(exc).lower():
                    return self._query_sqlite_direct(sql, params=params)
                raise

        if self.transport.startswith("adbc"):
            cur = self._handle.cursor()
            try:
                cur.execute(sql, params) if params is not None else cur.execute(sql)
                tbl = cast(pa.Table, cur.fetch_arrow_table())
                if self.scheme == "sqlite":
                    return _sanitize_arrow_utf8(tbl)
                return tbl
            finally:
                cur.close()

        if self.transport == "connectorx":
            return cast(pa.Table, self._handle.read_sql(self.uri, sql, return_type="arrow"))

        if self.transport == "arrow-odbc":
            reader = self.stream(sql, params=params)
            return reader.read_all()

        # Plain ODBC (pyodbc / turbodbc) / sqlite3 / custom DB-API 2.0
        cur = self._handle.cursor()
        if params is not None:
            cur.execute(sql, params)
        else:
            cur.execute(sql)
        if hasattr(cur, "fetch_arrow_table"):
            try:
                return cast(pa.Table, cur.fetch_arrow_table())
            finally:
                cur.close()
        schema, batch_iter = _dbapi_cursor_to_batches(cur)
        batches = list(batch_iter)
        if not batches:
            return pa.Table.from_batches([], schema=schema)
        return pa.Table.from_batches(batches, schema=schema)

    @contextmanager
    def stream_scoped(
        self,
        sql: str,
        params: Any = None,
        *,
        batch_size: int = 65_536,
    ) -> Iterator[pa.RecordBatchReader]:
        """Stream ADBC results within a scope that owns reader and cursor.

        Some ADBC readers borrow the cursor and become invalid if it is
        collected. The scope keeps it alive and closes reader before cursor,
        including on early exit and query or fetch errors. This method rejects
        non-ADBC transports and drivers without a batch reader rather than
        silently materializing the query result. Batch sizing is controlled
        by the ADBC driver; ``batch_size`` is accepted for API compatibility.
        """
        self._ensure_open()
        if not self.transport.startswith("adbc"):
            raise NotImplementedError("scoped streaming requires an ADBC transport")
        with closing(self._handle.cursor()) as cursor:
            if not callable(getattr(cursor, "fetch_record_batch", None)):
                raise NotImplementedError("ADBC driver does not provide streaming batches")
            cursor.execute(sql, params) if params is not None else cursor.execute(sql)
            with closing(cursor.fetch_record_batch()) as reader:
                yield cast(pa.RecordBatchReader, reader)

    def stream(
        self,
        sql: str,
        params: Any = None,
        *,
        batch_size: int = 65_536,
    ) -> pa.RecordBatchReader:
        """Execute *sql* and stream results as an Arrow ``RecordBatchReader``.

        An ADBC reader owns its cursor until exhaustion or destruction.
        Use :meth:`stream_scoped` for deterministic release on early exit
        and to reject drivers which only support materialized tables.
        """
        self._ensure_open()

        if self.transport.startswith("duckdb"):
            rel = self._handle.sql(sql, params=params) if params is not None else self._handle.sql(sql)
            reader = cast(pa.RecordBatchReader, rel.to_arrow_reader(batch_size=batch_size))
            if self.transport == "duckdb-sqlite":
                return pa.RecordBatchReader.from_batches(
                    reader.schema,
                    (_sanitize_record_batch_utf8(b) for b in reader),
                )
            return reader

        if self.transport.startswith("adbc"):
            # The Arrow stream can outlive the Python reader (C stream
            # export). Bind ownership to the batch iterator itself. Prime
            # it once for the schema, without fetching the first batch.
            sanitize_sqlite = self.scheme == "sqlite"

            def adbc_batches() -> Iterator[Any]:
                with closing(self._handle.cursor()) as cursor:
                    cursor.execute(sql, params) if params is not None else cursor.execute(sql)
                    if callable(getattr(cursor, "fetch_record_batch", None)):
                        with closing(cursor.fetch_record_batch()) as reader:
                            yield reader.schema
                            for batch in reader:
                                yield _sanitize_record_batch_utf8(batch) if sanitize_sqlite else batch
                    else:
                        table = cursor.fetch_arrow_table()
                        if sanitize_sqlite:
                            table = _sanitize_arrow_utf8(table)
                        yield table.schema
                        yield from table.to_batches(max_chunksize=batch_size)

            stream = adbc_batches()
            return pa.RecordBatchReader.from_batches(next(stream), stream)

        if self.transport == "connectorx":
            tbl = cast(pa.Table, self._handle.read_sql(self.uri, sql, return_type="arrow"))
            return pa.RecordBatchReader.from_batches(tbl.schema, tbl.to_batches(max_chunksize=batch_size))

        if self.transport == "arrow-odbc":
            assert self._odbc_conn_str is not None
            batch_reader = self._handle.read_arrow_batches_from_odbc(
                query=sql,
                connection_string=self._odbc_conn_str,
                batch_size=batch_size,
            )
            if isinstance(batch_reader, pa.RecordBatchReader):
                return batch_reader
            batches = list(batch_reader)
            if not batches:
                return pa.RecordBatchReader.from_batches(pa.schema([]), [])
            return pa.RecordBatchReader.from_batches(batches[0].schema, batches)

        # Plain ODBC (pyodbc / turbodbc) / sqlite3 / custom DB-API 2.0
        cur = self._handle.cursor()
        if params is not None:
            cur.execute(sql, params)
        else:
            cur.execute(sql)
        if hasattr(cur, "fetch_record_batch"):
            return cast(pa.RecordBatchReader, cur.fetch_record_batch())
        schema, batch_iter = _dbapi_cursor_to_batches(cur, batch_size=batch_size)
        return pa.RecordBatchReader.from_batches(schema, batch_iter)

    def execute(self, sql: str, params: Any = None) -> None:
        """Execute a DDL/DML statement (``CREATE TABLE``, ``INSERT``, etc.)."""
        self._ensure_open()
        if self.transport.startswith("duckdb"):
            self._handle.execute(sql, params) if params is not None else self._handle.execute(sql)
            return
        if self.transport in ("connectorx", "arrow-odbc"):
            raise NotImplementedError(f"DDL/DML execute() is not supported on read-only transport {self.transport!r}")
        cur = self._handle.cursor()
        try:
            cur.execute(sql, params) if params is not None else cur.execute(sql)
            if hasattr(self._handle, "commit"):
                self._handle.commit()
        finally:
            cur.close()

    # ------------------------------------------------------------------
    # Introspection & lazy TableRef builders
    # ------------------------------------------------------------------

    @contextmanager
    def catalog_stream(self, *, batch_size: int = 65_536) -> Iterator[pa.RecordBatchReader]:
        """Yield a scoped Arrow stream of visible (table_schema, table_name) pairs.

        Names are separate, unquoted values. An attached DuckDB source is
        restricted to its own catalog (see info()["attached_alias"]). Errors
        propagate. No lookup uses the unqualified, materializing tables() API.
        """
        self._ensure_open()
        if not self.transport.startswith(("duckdb", "adbc")) and self.transport != "sqlite3":
            raise NotImplementedError("catalog requires a streaming database driver")
        if self.scheme == "sqlite" and not self._attached_alias:
            sql = (
                "SELECT 'main' AS table_schema, name AS table_name FROM main.sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT GLOB 'sqlite_*' ORDER BY name"
            )
        else:
            sql = (
                "SELECT table_schema, table_name FROM information_schema.tables "
                "WHERE lower(table_schema) NOT IN ('information_schema', 'pg_catalog', "
                "'sys', 'mysql', 'performance_schema') "
            )
            if self._attached_alias:
                sql += f"AND table_catalog = '{_escape_sql_literal(self._attached_alias)}' "
            elif self.transport.startswith("duckdb"):
                sql += "AND table_catalog = current_database() "
            elif self.scheme in {"postgres", "postgresql"}:
                sql += "AND has_table_privilege(format('%I.%I', table_schema, table_name), 'SELECT') "
            sql += "ORDER BY table_schema, table_name"
        if self.transport.startswith("adbc"):
            with self.stream_scoped(sql, batch_size=batch_size) as reader:
                yield reader
        else:
            with self.stream(sql, batch_size=batch_size) as reader:
                yield reader

    def _query_sqlite_direct(self, sql: str, params: Any = None) -> pa.Table:
        """Read-only sqlite3 fallback for dynamic-typed or legacy CP1252 SQLite tables."""
        path = _sqlite_path_from_uri(self.uri)
        if not path or path == ":memory:":
            raise RuntimeError("Direct sqlite3 fallback requires a file-backed SQLite database")
        sq_sql = sql
        if self._attached_alias:
            alias = self._attached_alias
            sq_sql = sq_sql.replace(f'"{alias}".', "").replace(f"{alias}.", "")
        con = sqlite3.connect(f"file:{quote(path, safe='/:')}?mode=ro", uri=True)
        con.text_factory = _decode_legacy_bytes
        try:
            cur = con.cursor()
            if params is not None:
                cur.execute(sq_sql, params)
            else:
                cur.execute(sq_sql)
            schema, batch_iter = _dbapi_cursor_to_batches(cur)
            batches = list(batch_iter)
            if not batches:
                return pa.Table.from_batches([], schema=schema)
            return pa.Table.from_batches(batches, schema=schema)
        finally:
            con.close()

    def _sqlite_master_tables(self) -> list[str]:
        """Read base table names directly from sqlite_master (immune to T-SQL [...] view parse errors)."""
        path = _sqlite_path_from_uri(self.uri)
        if not path or path == ":memory:":
            return []
        con = sqlite3.connect(f"file:{quote(path, safe='/:')}?mode=ro", uri=True)
        con.text_factory = _decode_legacy_bytes
        try:
            rows = con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [str(r[0]) for r in rows]
        finally:
            con.close()

    def tables(self) -> list[str]:
        """List available tables in the connected database."""
        self._ensure_open()
        if self.transport.startswith("duckdb"):
            if self._attached_alias:
                q = (
                    "SELECT table_name FROM information_schema.tables "
                    f"WHERE table_catalog = '{_escape_sql_literal(self._attached_alias)}' "
                    "ORDER BY table_name"
                )
            else:
                q = (
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') "
                    "ORDER BY table_name"
                )
            try:
                tbl = self.query(q)
                return [str(v) for v in tbl.column(0).to_pylist()] if tbl.num_rows > 0 else []
            except Exception:
                if self.transport == "duckdb-sqlite":
                    return self._sqlite_master_tables()
                raise

        if self.transport == "sqlite3":
            tbl = self.query(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            return [str(v) for v in tbl.column(0).to_pylist()] if tbl.num_rows > 0 else []

        if self.transport in ("pyodbc", "turbodbc", "dbapi"):
            cur = self._handle.cursor()
            try:
                if hasattr(cur, "tables"):
                    rows = list(cur.tables(tableType="TABLE"))
                    return sorted({str(r.table_name if hasattr(r, "table_name") else r[2]) for r in rows})
            finally:
                cur.close()

        # Portable SQL fallback
        try:
            tbl = self.query(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') ORDER BY table_name"
            )
            return [str(v) for v in tbl.column(0).to_pylist()] if tbl.num_rows > 0 else []
        except Exception:
            return []

    def quote_identifier(self, ident: str) -> str:
        """Quote a single SQL identifier (column, table, schema, or catalog) for this dialect."""
        if not ident or "\x00" in ident:
            raise ValueError(f"Invalid SQL identifier: {ident!r}")
        use_backticks = not self.transport.startswith("duckdb") and self.scheme in ("bigquery", "mysql", "mariadb")
        quote_ch = "`" if use_backticks else '"'
        return quote_ch + ident.replace(quote_ch, quote_ch + quote_ch) + quote_ch

    def cast_as_text_sql(self, expr: str) -> str:
        """Return a dialect-portable SQL expression casting *expr* to text."""
        if self.transport.startswith("duckdb"):
            return f"CAST({expr} AS VARCHAR)"
        if self.scheme in ("mysql", "mariadb"):
            return f"CAST({expr} AS CHAR)"
        if self.scheme == "bigquery":
            return f"CAST({expr} AS STRING)"
        return f"CAST({expr} AS VARCHAR)"

    def sql_table_ref(self, table: str, *, schema: str | None = None) -> str:
        """Return a safely dialect-quoted SQL table reference honoring attached catalogs and schemas.

        Pass *schema* separately when qualifying a table; *table* is treated as a literal identifier.
        """
        _q = self.quote_identifier

        parts: list[str] = []
        if self._attached_alias:
            parts.append(_q(self._attached_alias))
            if schema and not (self.scheme == "sqlite" and schema == "main"):
                parts.append(_q(schema))
            parts.append(_q(table))
            return ".".join(parts)

        if schema and self.scheme not in ("sqlite", "duckdb-file") and schema != "main":
            # In DuckDB, a schema with the same name as the database catalog (e.g. iot.duckdb + schema iot)
            # requires 3-part catalog.schema.table qualification to avoid BinderException ambiguity.
            if self.transport == "duckdb-arrow":
                if self._duckdb_catalog_name is None:
                    try:
                        cat_tbl = self.query("SELECT current_database()")
                        if cat_tbl.num_rows > 0:
                            cat_val = cat_tbl.column(0).to_pylist()[0]
                            if cat_val:
                                self._duckdb_catalog_name = str(cat_val)
                    except Exception:
                        self._duckdb_catalog_name = ""
                if self._duckdb_catalog_name:
                    parts.append(_q(self._duckdb_catalog_name))
            parts.append(_q(schema))
        parts.append(_q(table))
        return ".".join(parts)

    def table_entries(self, *, schema: str | None = None) -> list[tuple[str, str]]:
        """List visible ``(table_schema, table_name)`` pairs across any connected database."""
        self._ensure_open()
        skip_schemas = ("information_schema", "pg_catalog", "sys", "mysql", "performance_schema")

        if self.scheme == "duckdb-file":
            entries: list[tuple[str, str]] = []
            try:
                tbl = self.query(
                    "SELECT table_schema, table_name FROM information_schema.tables "
                    "WHERE lower(table_schema) NOT IN ('information_schema', 'pg_catalog') "
                    "ORDER BY table_schema, table_name"
                )
                for s_val, t_val in zip(tbl.column(0).to_pylist(), tbl.column(1).to_pylist(), strict=True):
                    entries.append((str(s_val or "main"), str(t_val)))
            except Exception:
                pass
            if not entries:
                entries = [("main", "data")]
            if schema is not None:
                entries = [(s, t) for s, t in entries if s == schema]
            return entries

        if self.transport.startswith("duckdb"):
            where = [
                "lower(table_schema) NOT IN ('information_schema', 'pg_catalog', 'sys', 'mysql', 'performance_schema')"
            ]
            if self._attached_alias:
                where.append(f"table_catalog = '{_escape_sql_literal(self._attached_alias)}'")
            else:
                where.append("table_catalog = current_database()")
            if schema is not None:
                where.append(f"table_schema = '{_escape_sql_literal(schema)}'")
            try:
                tbl = self.query(
                    "SELECT table_schema, table_name FROM information_schema.tables "
                    f"WHERE {' AND '.join(where)} ORDER BY table_schema, table_name"
                )
            except Exception:
                if self.transport == "duckdb-sqlite":
                    if schema is not None and schema != "main":
                        return []
                    return [("main", name) for name in self._sqlite_master_tables()]
                raise
            if tbl.num_rows == 0:
                return []
            return [
                (str(s_val or "main"), str(t_val))
                for s_val, t_val in zip(tbl.column(0).to_pylist(), tbl.column(1).to_pylist(), strict=True)
            ]

        if self.scheme == "sqlite" and not self._attached_alias:
            if schema is not None and schema != "main":
                return []
            tbl = self.query(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            return [("main", str(v)) for v in tbl.column(0).to_pylist()] if tbl.num_rows > 0 else []

        # Standard information_schema path (PostgreSQL, MySQL, Snowflake, BigQuery, MSSQL, ADBC, ODBC)
        try:
            where_std = [
                "lower(table_schema) NOT IN ('information_schema', 'pg_catalog', 'sys', 'mysql', 'performance_schema')"
            ]
            if schema is not None:
                where_std.append(f"table_schema = '{_escape_sql_literal(schema)}'")
            tbl = self.query(
                "SELECT table_schema, table_name FROM information_schema.tables "
                f"WHERE {' AND '.join(where_std)} ORDER BY table_schema, table_name"
            )
            if tbl.num_rows > 0:
                return [
                    (str(s_val or "main"), str(t_val))
                    for s_val, t_val in zip(tbl.column(0).to_pylist(), tbl.column(1).to_pylist(), strict=True)
                ]
        except Exception:
            pass

        # Generic DB-API fallback: probe sqlite_master when information_schema is absent
        if schema in (None, "main"):
            try:
                tbl = self.query(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
                if tbl.num_rows > 0:
                    return [("main", str(v)) for v in tbl.column(0).to_pylist()]
            except Exception:
                pass

        # Fallback to unqualified tables()
        return [(schema or "main", t) for t in self.tables() if (schema or "main").lower() not in skip_schemas]

    def _sqlite_pragma_table_info(self, tbl_only: str) -> tuple[str, ...]:
        safe_tbl = self.quote_identifier(tbl_only)
        if self.transport == "duckdb-sqlite":
            path = _sqlite_path_from_uri(self.uri)
            if not path or path == ":memory:":
                return ()
            con = sqlite3.connect(f"file:{quote(path, safe='/:')}?mode=ro", uri=True)
            try:
                rows = con.execute(f"PRAGMA table_info({safe_tbl})").fetchall()
            finally:
                con.close()
            ranked = sorted(((int(r[5]), str(r[1])) for r in rows if r[5]), key=lambda item: item[0])
            return tuple(col_n for _, col_n in ranked)
        tbl = self.query(f"PRAGMA table_info({safe_tbl})")
        if tbl.num_rows == 0:
            return ()
        names = tbl.column("name").to_pylist()
        pk_ords = tbl.column("pk").to_pylist()
        ranked = sorted(
            ((int(ord_v), str(col_n)) for col_n, ord_v in zip(names, pk_ords, strict=True) if ord_v),
            key=lambda item: item[0],
        )
        return tuple(col_n for _, col_n in ranked)

    def _sqlite_pragma_foreign_keys(
        self, tbl_only: str
    ) -> tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...]:
        safe_tbl = self.quote_identifier(tbl_only)
        grouped: dict[int, list[tuple[int, str, str, str]]] = {}
        if self.transport == "duckdb-sqlite":
            path = _sqlite_path_from_uri(self.uri)
            if not path or path == ":memory:":
                return ()
            con = sqlite3.connect(f"file:{quote(path, safe='/:')}?mode=ro", uri=True)
            try:
                rows = con.execute(f"PRAGMA foreign_key_list({safe_tbl})").fetchall()
            finally:
                con.close()
            for r in rows:
                grouped.setdefault(int(r[0]), []).append((int(r[1]), str(r[3]), str(r[2]), str(r[4] or "")))
        else:
            tbl = self.query(f"PRAGMA foreign_key_list({safe_tbl})")
            if tbl.num_rows == 0:
                return ()
            for row in tbl.to_pylist():
                grouped.setdefault(int(row["id"]), []).append(
                    (int(row["seq"]), str(row["from"]), str(row["table"]), str(row["to"] or ""))
                )
        fks_sq: list[tuple[str, tuple[str, ...], str, tuple[str, ...]]] = []
        for fk_id, items in sorted(grouped.items()):
            items.sort(key=lambda x: x[0])
            ref_tbl = items[0][2]
            from_cols = tuple(it[1] for it in items)
            to_cols = tuple(it[3] for it in items if it[3])
            fks_sq.append((f"fk_{tbl_only}_{fk_id}", from_cols, ref_tbl, to_cols))
        return tuple(fks_sq)

    def primary_keys(self, table_name: str, *, schema: str | None = None) -> tuple[str, ...]:
        """Return declared primary-key columns for *table_name*, or ``()`` if unavailable."""
        self._ensure_open()
        tbl_only = table_name.split(".")[-1]
        schema_eff = schema or (table_name.split(".")[0] if "." in table_name else None)

        if self.scheme == "sqlite":
            try:
                return self._sqlite_pragma_table_info(tbl_only)
            except Exception:
                return ()

        if self.transport.startswith("duckdb"):
            try:
                clauses = ["table_name = ?", "constraint_type = 'PRIMARY KEY'"]
                params: list[Any] = [tbl_only]
                if self._attached_alias:
                    clauses.append("database_name = ?")
                    params.append(self._attached_alias)
                else:
                    clauses.append("database_name = current_database()")
                if schema_eff:
                    clauses.append("schema_name = ?")
                    params.append(schema_eff)
                tbl_pk = self.query(
                    f"SELECT constraint_column_names FROM duckdb_constraints() "
                    f"WHERE {' AND '.join(clauses)} ORDER BY constraint_index",
                    params=params,
                )
                pks: list[str] = []
                if tbl_pk.num_rows > 0:
                    for col_names in tbl_pk.column(0).to_pylist():
                        for col in col_names or ():
                            c_str = str(col)
                            if c_str and c_str not in pks:
                                pks.append(c_str)
                if pks:
                    return tuple(pks)
            except Exception:
                pass

        # Standard information_schema fallback (PostgreSQL, MySQL, MSSQL, Snowflake, etc.)
        try:
            s_filter = f" AND tc.table_schema = '{_escape_sql_literal(schema_eff)}'" if schema_eff else ""
            q = (
                "SELECT kcu.column_name "
                "FROM information_schema.table_constraints tc "
                "JOIN information_schema.key_column_usage kcu "
                "  ON tc.constraint_name = kcu.constraint_name "
                " AND tc.table_schema = kcu.table_schema "
                " AND tc.table_name = kcu.table_name "
                f"WHERE tc.constraint_type = 'PRIMARY KEY' "
                f"  AND tc.table_name = '{_escape_sql_literal(tbl_only)}'{s_filter} "
                "ORDER BY kcu.ordinal_position"
            )
            tbl = self.query(q)
            if tbl.num_rows > 0:
                return tuple(str(v) for v in tbl.column(0).to_pylist())
        except Exception:
            pass

        # Generic DB-API SQLite PRAGMA fallback
        try:
            return self._sqlite_pragma_table_info(tbl_only)
        except Exception:
            return ()

    def foreign_keys(
        self,
        table_name: str,
        *,
        schema: str | None = None,
    ) -> tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...]:
        """Return declared foreign keys as ``(name, from_cols, to_table, to_cols)`` tuples.

        When a foreign key references a table in a different schema, ``to_table`` is
        qualified as ``"<ref_schema>.<ref_table>"``.
        """
        self._ensure_open()
        tbl_only = table_name.split(".")[-1]
        schema_eff = schema or (table_name.split(".")[0] if "." in table_name else None)

        if self.scheme == "sqlite":
            try:
                return self._sqlite_pragma_foreign_keys(tbl_only)
            except Exception:
                return ()

        if self.transport.startswith("duckdb"):
            try:
                clauses = ["table_name = ?", "constraint_type = 'FOREIGN KEY'"]
                params: list[Any] = [tbl_only]
                if self._attached_alias:
                    clauses.append("database_name = ?")
                    params.append(self._attached_alias)
                else:
                    clauses.append("database_name = current_database()")
                if schema_eff:
                    clauses.append("schema_name = ?")
                    params.append(schema_eff)
                tbl_fk = self.query(
                    "SELECT constraint_name, constraint_column_names, referenced_table, referenced_column_names "
                    f"FROM duckdb_constraints() WHERE {' AND '.join(clauses)} ORDER BY constraint_index",
                    params=params,
                )
                fks: list[tuple[str, tuple[str, ...], str, tuple[str, ...]]] = []
                if tbl_fk.num_rows > 0:
                    for cname, fcols, ref_tbl, ref_cols in zip(
                        tbl_fk.column(0).to_pylist(),
                        tbl_fk.column(1).to_pylist(),
                        tbl_fk.column(2).to_pylist(),
                        tbl_fk.column(3).to_pylist(),
                        strict=True,
                    ):
                        fc = tuple(str(c) for c in (fcols or ()) if c)
                        tc = tuple(str(c) for c in (ref_cols or ()) if c)
                        if fc and ref_tbl:
                            fks.append((str(cname or ""), fc, str(ref_tbl), tc))
                if fks:
                    return tuple(fks)
            except Exception:
                pass

        # Standard SQL information_schema fallback (ordinal-aligned for composite FKs; MySQL + ANSI)
        esc_tbl = _escape_sql_literal(tbl_only)
        s_filter_kcu = f" AND kcu.table_schema = '{_escape_sql_literal(schema_eff)}'" if schema_eff else ""
        s_filter_plain = f" AND table_schema = '{_escape_sql_literal(schema_eff)}'" if schema_eff else ""
        ansi_fk_sql = (
            "SELECT kcu.constraint_name, kcu.column_name, kcu.table_schema, "
            "       ref_kcu.table_schema AS ref_schema, ref_kcu.table_name AS ref_table, "
            "       ref_kcu.column_name AS ref_column "
            "FROM information_schema.referential_constraints rc "
            "JOIN information_schema.key_column_usage kcu "
            "  ON rc.constraint_name = kcu.constraint_name "
            " AND rc.constraint_schema = kcu.table_schema "
            "JOIN information_schema.key_column_usage ref_kcu "
            "  ON rc.unique_constraint_name = ref_kcu.constraint_name "
            " AND rc.unique_constraint_schema = ref_kcu.table_schema "
            " AND kcu.position_in_unique_constraint = ref_kcu.ordinal_position "
            f"WHERE kcu.table_name = '{esc_tbl}'{s_filter_kcu} "
            "ORDER BY kcu.constraint_name, kcu.ordinal_position"
        )
        mysql_fk_sql = (
            "SELECT constraint_name, column_name, table_schema, "
            "       referenced_table_schema, referenced_table_name, referenced_column_name "
            "FROM information_schema.key_column_usage "
            f"WHERE referenced_table_name IS NOT NULL AND table_name = '{esc_tbl}'{s_filter_plain} "
            "ORDER BY constraint_name, ordinal_position"
        )
        fk_queries = (mysql_fk_sql, ansi_fk_sql) if self.scheme in ("mysql", "mariadb") else (ansi_fk_sql, mysql_fk_sql)
        for fk_q in fk_queries:
            try:
                tbl = self.query(fk_q)
                if tbl.num_rows > 0:
                    grouped_std: dict[str, list[tuple[str, str, str]]] = {}
                    for cname_v, fcol_v, src_sch_v, ref_sch_v, rtbl_v, rcol_v in zip(
                        tbl.column(0).to_pylist(),
                        tbl.column(1).to_pylist(),
                        tbl.column(2).to_pylist(),
                        tbl.column(3).to_pylist(),
                        tbl.column(4).to_pylist(),
                        tbl.column(5).to_pylist(),
                        strict=True,
                    ):
                        src_s = str(src_sch_v or "")
                        ref_s = str(ref_sch_v or "")
                        rtbl_s = str(rtbl_v)
                        tgt_label = f"{ref_s}.{rtbl_s}" if ref_s and src_s and ref_s != src_s else rtbl_s
                        grouped_std.setdefault(str(cname_v), []).append((str(fcol_v), tgt_label, str(rcol_v)))
                    out_std: list[tuple[str, tuple[str, ...], str, tuple[str, ...]]] = []
                    for cname, entries in grouped_std.items():
                        out_std.append(
                            (cname, tuple(e[0] for e in entries), entries[0][1], tuple(e[2] for e in entries))
                        )
                    return tuple(out_std)
            except Exception:
                continue

        # Generic DB-API SQLite PRAGMA fallback
        try:
            return self._sqlite_pragma_foreign_keys(tbl_only)
        except Exception:
            return ()

    def schema(self, table_or_sql: str) -> pa.Schema:
        """Inspect Arrow schema of a table name or SQL query without scanning rows."""
        stripped = table_or_sql.strip()
        if " " in stripped or stripped.lower().startswith(("select ", "with ")):
            return self.sql(stripped).schema
        return self.table(stripped).schema

    def table(
        self,
        name: str,
        *,
        columns: Sequence[str] | None = None,
        where: str | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> TableRef:
        """Create a lazy ``TableRef`` for *name* (plugs directly into ``.fit()`` / ``.predict()``)."""
        self._ensure_open()
        qualified = name
        if self._attached_alias and "." not in name:
            qualified = f"{self._attached_alias}.{name}"
        return TableRef(
            connector=self,
            table_name=qualified,
            columns=tuple(columns) if columns is not None else None,
            where_clauses=(where,) if where else (),
            order_by_clause=order_by,
            limit_rows=limit,
        )

    def sql(self, query: str, params: Any = None) -> TableRef:
        """Create a lazy ``TableRef`` backed by an arbitrary SQL query."""
        self._ensure_open()
        return TableRef(connector=self, raw_sql=query, params=params)

    # ------------------------------------------------------------------
    # Arrow-first write-back
    # ------------------------------------------------------------------

    @staticmethod
    def _arrow_type_to_sql(arrow_type: pa.DataType) -> str:
        if pat.is_boolean(arrow_type):
            return "BOOLEAN"
        if pat.is_integer(arrow_type):
            return "BIGINT"
        if pat.is_floating(arrow_type) or pat.is_decimal(arrow_type):
            return "DOUBLE"
        return "TEXT"

    def write(
        self,
        table_name: str,
        data: Any,
        *,
        mode: Literal["replace", "append"] = "replace",
    ) -> int:
        """Write an Arrow table, DataFrame, or column dict back to the database.

        Returns the number of rows written.
        """
        self._ensure_open()
        tbl = coerce_to_arrow(data)
        target_name = (
            f"{self._attached_alias}.{table_name}" if (self._attached_alias and "." not in table_name) else table_name
        )
        quoted = _quote_ident(target_name)

        if self.transport.startswith("duckdb"):
            tmp_view = "_jcube_write_arrow_buf"
            self._handle.register(tmp_view, tbl)
            try:
                if mode == "replace":
                    self._handle.execute(f"CREATE OR REPLACE TABLE {quoted} AS SELECT * FROM {tmp_view}")
                elif mode == "append":
                    self._handle.execute(f"CREATE TABLE IF NOT EXISTS {quoted} AS SELECT * FROM {tmp_view} LIMIT 0")
                    self._handle.execute(f"INSERT INTO {quoted} SELECT * FROM {tmp_view}")
                else:
                    raise ValueError(f"Unsupported write mode: {mode!r}")
            finally:
                try:
                    self._handle.unregister(tmp_view)
                except Exception:
                    pass
            return int(tbl.num_rows)

        if self.transport.startswith("adbc"):
            cur = self._handle.cursor()
            try:
                adbc_mode = "replace" if mode == "replace" else "create_append"
                cur.adbc_ingest(table_name, tbl, mode=adbc_mode)
                if hasattr(self._handle, "commit"):
                    self._handle.commit()
            finally:
                cur.close()
            return int(tbl.num_rows)

        if self.transport in ("connectorx", "arrow-odbc"):
            raise NotImplementedError(f"write() is not supported on read-only transport {self.transport!r}")

        # Plain ODBC (pyodbc) / sqlite3 / generic DB-API 2.0 write-back
        col_defs = ", ".join(f"{_quote_ident(f.name)} {self._arrow_type_to_sql(f.type)}" for f in tbl.schema)
        placeholders = ", ".join("?" for _ in tbl.schema)
        col_list = ", ".join(_quote_ident(f.name) for f in tbl.schema)
        rows = [tuple(row[c] for c in tbl.schema.names) for row in tbl.to_pylist()]

        cur = self._handle.cursor()
        try:
            if mode == "replace":
                try:
                    cur.execute(f"DROP TABLE IF EXISTS {quoted}")
                except Exception:
                    pass
                cur.execute(f"CREATE TABLE {quoted} ({col_defs})")
            elif mode == "append":
                try:
                    cur.execute(f"CREATE TABLE IF NOT EXISTS {quoted} ({col_defs})")
                except Exception:
                    pass
            else:
                raise ValueError(f"Unsupported write mode: {mode!r}")

            if rows:
                cur.executemany(f"INSERT INTO {quoted} ({col_list}) VALUES ({placeholders})", rows)
            if hasattr(self._handle, "commit"):
                self._handle.commit()
        finally:
            cur.close()
        return int(tbl.num_rows)


# ----------------------------------------------------------------------
# Transport resolution helpers
# ----------------------------------------------------------------------


def _open_duckdb_native(uri: str, *, read_only: bool = False) -> DatabaseConnector:
    if not _DUCKDB_AVAILABLE:
        raise ImportError("DuckDB is required for DuckDB/Parquet/CSV Arrow-native access")
    path = _duckdb_path_from_uri(uri)
    con = duckdb.connect(path, read_only=read_only and path != ":memory:")
    return DatabaseConnector(
        uri=uri,
        scheme="duckdb",
        transport="duckdb-arrow",
        is_arrow_native=True,
        backend_handle=con,
        attempted_transports=("duckdb-arrow",),
    )


def _open_duckdb_file(uri: str) -> DatabaseConnector:
    if not _DUCKDB_AVAILABLE:
        raise ImportError("DuckDB is required to query Parquet/CSV/Arrow files directly")
    con = duckdb.connect(":memory:")
    safe_uri = _escape_sql_literal(uri)
    lower = uri.lower()
    if lower.endswith((".arrow", ".ipc", ".feather")):
        import pyarrow.ipc as pa_ipc

        with pa.memory_map(uri, "r") as src:
            try:
                tbl = pa_ipc.open_file(src).read_all()
            except Exception:
                tbl = pa_ipc.open_stream(src).read_all()
        con.register("data", tbl)
    else:
        con.execute(f"CREATE VIEW data AS SELECT * FROM '{safe_uri}'")
    return DatabaseConnector(
        uri=uri,
        scheme="duckdb-file",
        transport="duckdb-arrow",
        is_arrow_native=True,
        backend_handle=con,
        attempted_transports=("duckdb-arrow",),
        default_file_path=uri,
    )


def _open_adbc(
    module_name: str, transport_name: str, uri: str, scheme: str, kwargs: dict[str, Any]
) -> DatabaseConnector:
    mod = _try_import(module_name)
    if mod is None:
        raise ImportError(f"{module_name} is not installed")
    con = mod.connect(uri, **kwargs)
    return DatabaseConnector(
        uri=uri,
        scheme=scheme,
        transport=transport_name,
        is_arrow_native=True,
        backend_handle=con,
    )


def _open_duckdb_attached(
    uri: str,
    scheme: str,
    ext_name: str,
    attach_target: str,
    *,
    read_only: bool = False,
    from_community: bool = False,
) -> DatabaseConnector:
    if not _DUCKDB_AVAILABLE:
        raise ImportError("DuckDB is not installed")
    con = duckdb.connect(":memory:")
    try:
        install_sql = f"INSTALL {ext_name} FROM community" if from_community else f"INSTALL {ext_name}"
        con.execute(install_sql)
        con.execute(f"LOAD {ext_name}")
        ro = ", READ_ONLY" if read_only else ""
        alias = "src"
        con.execute(f"ATTACH '{_escape_sql_literal(attach_target)}' AS {alias} (TYPE {ext_name}{ro})")
    except Exception:
        con.close()
        raise
    return DatabaseConnector(
        uri=uri,
        scheme=scheme,
        transport=f"duckdb-{ext_name}",
        is_arrow_native=True,
        backend_handle=con,
        attached_alias=alias,
    )


def _open_connectorx(uri: str, scheme: str) -> DatabaseConnector:
    mod = _try_import("connectorx")
    if mod is None:
        raise ImportError("connectorx is not installed")
    return DatabaseConnector(
        uri=uri,
        scheme=scheme,
        transport="connectorx",
        is_arrow_native=True,
        backend_handle=mod,
        owns_handle=False,
    )


def _open_arrow_odbc(uri: str, scheme: str, odbc_conn_str: str) -> DatabaseConnector:
    mod = _try_import("arrow_odbc")
    if mod is None:
        raise ImportError("arrow-odbc is not installed")
    return DatabaseConnector(
        uri=uri,
        scheme=scheme,
        transport="arrow-odbc",
        is_arrow_native=True,
        backend_handle=mod,
        odbc_connection_string=odbc_conn_str,
        owns_handle=False,
    )


def _open_pyodbc(uri: str, scheme: str, odbc_conn_str: str, kwargs: dict[str, Any]) -> DatabaseConnector:
    mod = _try_import("pyodbc")
    if mod is None:
        raise ImportError("pyodbc is not installed")
    con = mod.connect(odbc_conn_str, **kwargs)
    return DatabaseConnector(
        uri=uri,
        scheme=scheme,
        transport="pyodbc",
        is_arrow_native=False,
        backend_handle=con,
        odbc_connection_string=odbc_conn_str,
    )


def _open_sqlite_stdlib(uri: str, *, read_only: bool = False) -> DatabaseConnector:
    path = _sqlite_path_from_uri(uri)
    if read_only and path != ":memory:":
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(path)
    return DatabaseConnector(
        uri=uri,
        scheme="sqlite",
        transport="sqlite3",
        is_arrow_native=False,
        backend_handle=con,
    )


def connect(
    uri: str | Path = ":memory:",
    *,
    driver: str | None = None,
    prefer_arrow: bool = True,
    allow_odbc_fallback: bool = True,
    read_only: bool = False,
    odbc_connection_string: str | None = None,
    dbapi_connection: Any | None = None,
    connect_kwargs: dict[str, Any] | None = None,
) -> DatabaseConnector:
    """Connect to any database using **Arrow-native transports first**, with automatic **ODBC fallback**.

    Args:
        uri: Database URI, file path, or raw ODBC connection string:
            - ``":memory:"``, ``"warehouse.duckdb"``, ``"duckdb:///path.duckdb"``
            - ``"data.parquet"``, ``"events.csv"``, ``"batch.arrow"`` (queried as table ``"data"``)
            - ``"postgresql://user:pass@host:5432/db"``
            - ``"sqlite:///app.db"`` or ``"app.sqlite"``
            - ``"mysql://user:pass@host:3306/db"``
            - ``"flightsql://host:8815"`` or ``"grpc+tls://host:443"``
            - ``"snowflake://..."``, ``"bigquery://..."``, ``"mssql://..."``, ``"oracle://..."``
            - ``"odbc://DSN=Warehouse"`` or ``"Driver={ODBC Driver 18 for SQL Server};Server=..."``
        driver: Optional explicit transport override (e.g. ``"adbc"``, ``"duckdb"``,
            ``"connectorx"``, ``"arrow-odbc"``, ``"pyodbc"``, ``"odbc"``, ``"sqlite3"``).
        prefer_arrow: Always try Arrow-native transports (ADBC, DuckDB-Arrow, FlightSQL,
            ConnectorX, arrow-odbc) before plain ODBC (default ``True``).
        allow_odbc_fallback: Automatically fall back to ``arrow-odbc`` / ``pyodbc`` when
            Arrow-native drivers are unavailable (default ``True``).
        read_only: Open in read-only mode where supported.
        odbc_connection_string: Optional explicit ODBC DSN/connection string used if falling
            back to ``arrow-odbc`` / ``pyodbc``.
        dbapi_connection: Wrap an existing live DB-API 2.0 / ADBC / pyodbc connection directly.
        connect_kwargs: Extra keyword arguments forwarded to the underlying driver's ``connect()``.

    Returns:
        :class:`DatabaseConnector` whose ``.query()``, ``.stream()``, ``.table()``, and ``.sql()``
        always yield Apache Arrow objects and plug directly into ``TailFlow.fit()`` / ``.predict()``.
    """
    kwargs = dict(connect_kwargs or {})
    uri_str = str(uri)

    # Bring-your-own live connection (ADBC, pyodbc, turbodbc, sqlite3, psycopg, etc.)
    if dbapi_connection is not None:
        mod_name = type(dbapi_connection).__module__.lower()
        is_arrow = "adbc" in mod_name or hasattr(dbapi_connection, "adbc_get_info")
        if not is_arrow:
            try:
                probe = dbapi_connection.cursor()
                is_arrow = hasattr(probe, "fetch_arrow_table") or hasattr(probe, "fetch_record_batch")
                probe.close()
            except Exception:
                is_arrow = False
        transport = "adbc-custom" if is_arrow else ("pyodbc" if "pyodbc" in mod_name else "dbapi")
        return DatabaseConnector(
            uri=uri_str,
            scheme="dbapi",
            transport=transport,
            is_arrow_native=is_arrow,
            backend_handle=dbapi_connection,
            attempted_transports=(transport,),
            owns_handle=False,
        )

    scheme = _detect_scheme(uri_str)

    # Fast paths for local DuckDB, columnar files, and ultracompatible Databricks integration
    if scheme == "databricks":
        from .databricks import connect_databricks

        return connect_databricks(
            uri_str,
            driver=driver,
            prefer_arrow=prefer_arrow,
            allow_odbc_fallback=allow_odbc_fallback,
            odbc_connection_string=odbc_connection_string,
            **kwargs,
        )
    if driver is None and scheme == "duckdb":
        return _open_duckdb_native(uri_str, read_only=read_only)
    if driver is None and scheme == "duckdb-file":
        return _open_duckdb_file(uri_str)

    odbc_str = _odbc_str_from_uri(uri_str, explicit_odbc=odbc_connection_string)
    candidates: list[tuple[str, Any]] = []

    def _add_arrow_candidates() -> None:
        if scheme == "duckdb":
            candidates.append(("duckdb-arrow", lambda: _open_duckdb_native(uri_str, read_only=read_only)))
        elif scheme == "duckdb-file":
            candidates.append(("duckdb-arrow", lambda: _open_duckdb_file(uri_str)))
        elif scheme == "postgresql":
            candidates.append(
                (
                    "adbc-postgresql",
                    lambda: _open_adbc("adbc_driver_postgresql.dbapi", "adbc-postgresql", uri_str, scheme, kwargs),
                )
            )
            candidates.append(
                (
                    "duckdb-postgres",
                    lambda: _open_duckdb_attached(uri_str, scheme, "postgres", uri_str, read_only=read_only),
                )
            )
            candidates.append(("connectorx", lambda: _open_connectorx(uri_str, scheme)))
        elif scheme == "sqlite":
            sq_path = _sqlite_path_from_uri(uri_str)
            candidates.append(
                (
                    "adbc-sqlite",
                    lambda: _open_adbc("adbc_driver_sqlite.dbapi", "adbc-sqlite", sq_path, scheme, kwargs),
                )
            )
            candidates.append(
                (
                    "duckdb-sqlite",
                    lambda: _open_duckdb_attached(uri_str, scheme, "sqlite", sq_path, read_only=read_only),
                )
            )
        elif scheme == "mysql":
            candidates.append(
                (
                    "duckdb-mysql",
                    lambda: _open_duckdb_attached(uri_str, scheme, "mysql", uri_str, read_only=read_only),
                )
            )
            candidates.append(("connectorx", lambda: _open_connectorx(uri_str, scheme)))
        elif scheme == "flightsql":
            candidates.append(
                (
                    "adbc-flightsql",
                    lambda: _open_adbc("adbc_driver_flightsql.dbapi", "adbc-flightsql", uri_str, scheme, kwargs),
                )
            )
            candidates.append(
                (
                    "duckdb-airport",
                    lambda: _open_duckdb_attached(
                        uri_str, scheme, "airport", uri_str, read_only=read_only, from_community=True
                    ),
                )
            )
        elif scheme == "snowflake":
            candidates.append(
                (
                    "adbc-snowflake",
                    lambda: _open_adbc("adbc_driver_snowflake.dbapi", "adbc-snowflake", uri_str, scheme, kwargs),
                )
            )
        elif scheme == "bigquery":
            candidates.append(
                (
                    "adbc-bigquery",
                    lambda: _open_adbc("adbc_driver_bigquery.dbapi", "adbc-bigquery", uri_str, scheme, kwargs),
                )
            )
        elif scheme in ("mssql", "oracle", "clickhouse", "redshift"):
            candidates.append(("connectorx", lambda: _open_connectorx(uri_str, scheme)))

    def _add_fallback_candidates() -> None:
        if scheme == "sqlite":
            candidates.append(("sqlite3", lambda: _open_sqlite_stdlib(uri_str, read_only=read_only)))
        if allow_odbc_fallback or scheme == "odbc":
            if prefer_arrow:
                candidates.append(("arrow-odbc", lambda: _open_arrow_odbc(uri_str, scheme, odbc_str)))
            candidates.append(("pyodbc", lambda: _open_pyodbc(uri_str, scheme, odbc_str, kwargs)))

    if driver is not None:
        d_low = driver.lower()
        if d_low in ("duckdb", "duckdb-arrow"):
            candidates.append(("duckdb-arrow", lambda: _open_duckdb_native(uri_str, read_only=read_only)))
        elif d_low == "adbc":
            _add_arrow_candidates()
            candidates = [c for c in candidates if c[0].startswith("adbc")]
        elif d_low == "connectorx":
            candidates.append(("connectorx", lambda: _open_connectorx(uri_str, scheme)))
        elif d_low == "arrow-odbc":
            candidates.append(("arrow-odbc", lambda: _open_arrow_odbc(uri_str, scheme, odbc_str)))
        elif d_low in ("odbc", "pyodbc"):
            if d_low == "odbc" and prefer_arrow:
                candidates.append(("arrow-odbc", lambda: _open_arrow_odbc(uri_str, scheme, odbc_str)))
            candidates.append(("pyodbc", lambda: _open_pyodbc(uri_str, scheme, odbc_str, kwargs)))
        elif d_low == "sqlite3":
            candidates.append(("sqlite3", lambda: _open_sqlite_stdlib(uri_str, read_only=read_only)))
        else:
            raise ValueError(
                f"Unknown driver {driver!r}. Expected one of: 'adbc', 'duckdb', 'connectorx', "
                "'arrow-odbc', 'odbc', 'pyodbc', 'sqlite3'."
            )
    else:
        if prefer_arrow:
            _add_arrow_candidates()
        _add_fallback_candidates()

    attempted: list[str] = []
    errors: list[str] = []
    for name, opener in candidates:
        attempted.append(name)
        try:
            conn = cast(DatabaseConnector, opener())
            conn.attempted_transports = tuple(attempted)
            if errors:
                conn.fallback_reason = "; ".join(errors)
            return conn
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    detail = "\n  - ".join(errors) if errors else "no matching drivers"
    raise RuntimeError(
        f"Failed to connect to {scheme!r} ({uri_str!r}) across transports {attempted}:\n  - {detail}\n"
        "Install an Arrow-native driver (`pip install event-jepa-cube[db-arrow]`) "
        "or plain ODBC fallback (`pip install event-jepa-cube[db-odbc]`)."
    )


__all__ = [
    "DatabaseConnector",
    "TableRef",
    "TabularArrowAdapter",
    "available_db_drivers",
    "coerce_to_arrow",
    "connect",
    "is_tabular_arrow_like",
]
