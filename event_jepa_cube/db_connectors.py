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
from urllib.parse import unquote, urlparse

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
        arrays = [pa.array(cols[f.name], type=f.type, from_pandas=False) for f in schema]
        return pa.RecordBatch.from_arrays(arrays, schema=schema)
    return pa.RecordBatch.from_pydict(cols)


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
            rel = self._handle.sql(sql, params=params) if params is not None else self._handle.sql(sql)
            return cast(pa.Table, rel.to_arrow_table())

        if self.transport.startswith("adbc"):
            cur = self._handle.cursor()
            try:
                cur.execute(sql, params) if params is not None else cur.execute(sql)
                return cast(pa.Table, cur.fetch_arrow_table())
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
            return cast(pa.RecordBatchReader, rel.to_arrow_reader(batch_size=batch_size))

        if self.transport.startswith("adbc"):
            # The Arrow stream can outlive the Python reader (C stream
            # export). Bind ownership to the batch iterator itself. Prime
            # it once for the schema, without fetching the first batch.
            def adbc_batches() -> Iterator[Any]:
                with closing(self._handle.cursor()) as cursor:
                    cursor.execute(sql, params) if params is not None else cursor.execute(sql)
                    if callable(getattr(cursor, "fetch_record_batch", None)):
                        with closing(cursor.fetch_record_batch()) as reader:
                            yield reader.schema
                            yield from reader
                    else:
                        table = cursor.fetch_arrow_table()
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
            tbl = self.query(q)
            return [str(v) for v in tbl.column(0).to_pylist()] if tbl.num_rows > 0 else []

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
