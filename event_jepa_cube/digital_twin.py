"""Digital Twin builder for any relational database (Arrow-native via ``jc.connect``).

Connects to DuckDB, SQLite, PostgreSQL, MySQL, Snowflake, BigQuery, Arrow
Flight SQL, ODBC/DB-API 2.0, or Parquet/CSV/Arrow files via Apache Arrow,
introspects every table, profiles columns, discovers foreign-key relationships,
groups tables by domain, and exposes the result as a rich metadata graph —
effectively a "digital twin" of the database with zero hardcoded schema rules.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.types as pat

from .db_connectors import DatabaseConnector, connect
from .universal_materialize import _sample_string_stats

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    nullable: bool = True
    total_count: int = 0
    null_count: int = 0
    distinct_count: int = 0
    min_value: Any = None
    max_value: Any = None
    mean_value: float | None = None
    sample_values: list[Any] = field(default_factory=list)
    is_id_column: bool = False
    is_timestamp: bool = False
    is_foreign_key_candidate: bool = False


@dataclass
class TableProfile:
    name: str
    row_count: int = 0
    column_count: int = 0
    columns: list[ColumnProfile] = field(default_factory=list)
    domain_group: str = ""
    source_databases: list[str] = field(default_factory=list)
    size_category: str = ""  # small/medium/large/xlarge
    has_timestamps: bool = False
    primary_key_candidates: list[str] = field(default_factory=list)


@dataclass
class ForeignKeyCandidate:
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    confidence: float = 0.0  # 0-1 based on value overlap
    sample_overlap: int = 0


@dataclass
class DomainGroup:
    name: str
    prefix: str
    tables: list[str] = field(default_factory=list)
    total_rows: int = 0
    description: str = ""


@dataclass
class TwinSnapshot:
    """Complete digital twin of a database."""

    db_path: str
    db_size_mb: float
    total_tables: int
    total_rows: int
    total_columns: int
    tables: dict[str, TableProfile] = field(default_factory=dict)
    domain_groups: dict[str, DomainGroup] = field(default_factory=dict)
    foreign_keys: list[ForeignKeyCandidate] = field(default_factory=list)
    source_databases: list[str] = field(default_factory=list)
    built_at: float = 0.0
    build_duration_s: float = 0.0
    fingerprint: str = ""


# ---------------------------------------------------------------------------
# Domain grouping rules (domain-agnostic; caller may supply custom descriptions)
# ---------------------------------------------------------------------------

_STRIP_TABLE_PREFIXES: tuple[str, ...] = ("agg_tb_", "agg_", "tb_", "tbl_", "dim_", "fact_", "stg_", "raw_")


def _classify_domain(table_name: str) -> tuple[str, str]:
    """Return ``(group_name, prefix)`` for any table name without domain hardcoding."""
    raw = table_name.split(".")[-1]
    low = raw.lower()
    matched_prefix = ""
    remainder = low
    for pref in _STRIP_TABLE_PREFIXES:
        if low.startswith(pref) and len(low) > len(pref):
            matched_prefix = pref
            remainder = low[len(pref) :]
            break
    parts = [p for p in remainder.split("_") if p]
    if parts:
        key = parts[0]
        prefix = f"{matched_prefix}{key}" if matched_prefix else key
        return key, prefix
    return "other", raw


def _size_category(row_count: int) -> str:
    if row_count < 100:
        return "tiny"
    if row_count < 10_000:
        return "small"
    if row_count < 100_000:
        return "medium"
    if row_count < 1_000_000:
        return "large"
    return "xlarge"


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

_ID_PATTERN = re.compile(
    r"^(?:id|pk|uuid|guid|id_.+|.+_id|.+_key|.+_uuid|.+_guid|.+_code|.+_cd|.+_fk|.+_ref)$",
    re.IGNORECASE,
)
_TS_TYPES = {"TIMESTAMP", "TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE", "DATE", "DATETIME"}
_NUMERIC_TYPES = {
    "BIGINT",
    "INTEGER",
    "SMALLINT",
    "TINYINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
    "HUGEINT",
    "INT",
    "INT64",
    "INT32",
    "FLOAT64",
    "FLOAT32",
}
_AUTO_TENANT_CANDIDATES: tuple[str, ...] = ("source_db", "tenant_id", "org_id", "workspace_id")
_READ_ONLY_SQL_PREFIX = re.compile(r"^\s*(SELECT|WITH|SHOW|DESCRIBE|DESC|EXPLAIN)\b", re.IGNORECASE)
_READ_ONLY_SQL_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|ALTER|DROP|CREATE|TRUNCATE|COPY|CALL|ATTACH|DETACH|EXPORT|IMPORT|LOAD|INSTALL|MERGE|REPLACE|VACUUM)\b",
    re.IGNORECASE,
)


def validate_read_only_sql(sql: str) -> str:
    """Validate that *sql* is a single read-only statement."""
    normalized = sql.strip()
    if not normalized:
        raise ValueError("SQL query must not be empty")
    if "--" in normalized or "/*" in normalized or "*/" in normalized:
        raise ValueError("SQL comments are not allowed")

    without_trailing_semicolon = normalized.rstrip(";").strip()
    if ";" in without_trailing_semicolon:
        raise ValueError("Only a single SQL statement is allowed")
    if not _READ_ONLY_SQL_PREFIX.match(without_trailing_semicolon):
        raise ValueError("Only read-only SELECT/SHOW/DESCRIBE/EXPLAIN queries are allowed")
    if _READ_ONLY_SQL_FORBIDDEN.search(without_trailing_semicolon):
        raise ValueError("SQL query contains write or schema-changing operations")
    return without_trailing_semicolon


class DigitalTwin:
    """Builds and holds a digital twin of any connected database."""

    def __init__(
        self,
        db_path: str | Path | DatabaseConnector,
        *,
        read_only: bool = True,
        schema: str | None = None,
        tenant_column: str | None = None,
        domain_descriptions: Mapping[str, str] | None = None,
        driver: str | None = None,
        dbapi_connection: Any | None = None,
    ) -> None:
        if isinstance(db_path, DatabaseConnector):
            self._db_path = db_path.uri
            self._db: DatabaseConnector | None = db_path
            self._owns_db = False
        else:
            self._db_path = str(db_path)
            self._db = None
            self._owns_db = True
        self._read_only = read_only
        self._schema = schema
        self._tenant_column = tenant_column
        self._domain_descriptions = dict(domain_descriptions) if domain_descriptions else {}
        self._driver = driver
        self._dbapi_connection = dbapi_connection
        self._table_sql_map: dict[str, str] = {}
        self._snapshot: TwinSnapshot | None = None

    # -- connection ---------------------------------------------------------

    def connect(self) -> None:
        if self._db is not None:
            return
        self._db = connect(
            self._db_path,
            driver=self._driver,
            read_only=self._read_only,
            dbapi_connection=self._dbapi_connection,
        )

    def close(self) -> None:
        if self._db is not None and self._owns_db:
            self._db.close()
            self._db = None

    def __enter__(self) -> DigitalTwin:
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _connector(self) -> DatabaseConnector:
        if self._db is None:
            self.connect()
        assert self._db is not None
        return self._db

    def _table_sql(self, table: str) -> str:
        if table in self._table_sql_map:
            return self._table_sql_map[table]
        if "." in table:
            sch, tbl = table.split(".", 1)
            return self._connector().sql_table_ref(tbl, schema=sch)
        return self._connector().sql_table_ref(table)

    # -- introspection via Arrow -------------------------------------------

    def _list_tables(self) -> list[str]:
        db = self._connector()
        entries = db.table_entries(schema=self._schema)
        distinct_schemas = {sch for sch, _ in entries}
        multi_schema = len(distinct_schemas) > 1 or any(s not in ("", "main", "public") for s in distinct_schemas)
        names: list[str] = []
        self._table_sql_map = {}
        for sch, tname in entries:
            use_sch = multi_schema and db.scheme not in ("sqlite", "duckdb-file")
            key = f"{sch}.{tname}" if use_sch else tname
            sql_ref = db.sql_table_ref(tname, schema=sch if use_sch else None)
            names.append(key)
            self._table_sql_map[key] = sql_ref
        return names

    def _describe_table(self, table: str) -> list[dict[str, Any]]:
        db = self._connector()
        safe_tbl = self._table_sql(table)
        sample = db.query(f"SELECT * FROM {safe_tbl} LIMIT 32")
        out: list[dict[str, Any]] = []
        for field_obj in sample.schema:
            dt = field_obj.type
            is_ts = bool(pat.is_timestamp(dt) or pat.is_date(dt))
            if not is_ts and (pat.is_string(dt) or pat.is_large_string(dt)) and sample.num_rows > 0:
                _, looks_iso = _sample_string_stats(sample.column(field_obj.name).to_pylist())
                is_ts = looks_iso
            out.append(
                {
                    "name": field_obj.name,
                    "dtype": str(dt).upper(),
                    "nullable": bool(field_obj.nullable),
                    "is_timestamp": is_ts,
                    "is_numeric": bool(pat.is_integer(dt) or pat.is_floating(dt) or pat.is_decimal(dt)),
                    "is_string": bool(pat.is_string(dt) or pat.is_large_string(dt)),
                }
            )
        return out

    def _row_count(self, table: str) -> int:
        tbl = self._connector().query(f"SELECT COUNT(*) AS cnt FROM {self._table_sql(table)}")
        if tbl.num_rows == 0:
            return 0
        val = tbl.column(0)[0].as_py()
        return int(val) if val is not None else 0

    def _profile_column(
        self,
        table: str,
        col_name: str,
        dtype: str,
        total_rows: int,
        *,
        is_numeric: bool = False,
        is_timestamp: bool = False,
        is_string: bool = False,
    ) -> dict[str, Any]:
        """Profile a single column using portable ANSI SQL via Arrow."""
        db = self._connector()
        safe_col = db.quote_identifier(col_name)
        safe_tbl = self._table_sql(table)

        stats: dict[str, Any] = {}

        # Portable null count (works on DuckDB, SQLite, PostgreSQL, MySQL, Snowflake, BigQuery, ODBC)
        try:
            r_tbl = db.query(f"SELECT SUM(CASE WHEN {safe_col} IS NULL THEN 1 ELSE 0 END) AS n FROM {safe_tbl}")
            val = r_tbl.column(0)[0].as_py() if r_tbl.num_rows > 0 else 0
            stats["null_count"] = int(val) if val is not None else 0
        except Exception:
            stats["null_count"] = 0

        # Distinct count (approximate on large DuckDB tables, portable COUNT(DISTINCT ...) elsewhere)
        try:
            if total_rows > 500_000 and db.transport.startswith("duckdb"):
                d_tbl = db.query(f"SELECT approx_count_distinct({safe_col}) AS d FROM {safe_tbl}")
            else:
                d_tbl = db.query(f"SELECT COUNT(DISTINCT {safe_col}) AS d FROM {safe_tbl}")
            d_val = d_tbl.column(0)[0].as_py() if d_tbl.num_rows > 0 else 0
            stats["distinct_count"] = int(d_val) if d_val is not None else 0
        except Exception:
            stats["distinct_count"] = 0

        # Min/max for orderable types
        base_type = dtype.upper().split("(")[0].strip()
        if is_numeric or is_timestamp or is_string or base_type in _NUMERIC_TYPES or base_type in _TS_TYPES:
            try:
                mm = db.query(f"SELECT MIN({safe_col}), MAX({safe_col}) FROM {safe_tbl}")
                if mm.num_rows > 0:
                    stats["min_value"] = _serialize(mm.column(0)[0].as_py())
                    stats["max_value"] = _serialize(mm.column(1)[0].as_py())
            except Exception:
                pass

        # Mean for numeric (portable AVG)
        if is_numeric or base_type in _NUMERIC_TYPES:
            try:
                avg_tbl = db.query(f"SELECT AVG(CAST({safe_col} AS DOUBLE)) FROM {safe_tbl}")
                avg_val = avg_tbl.column(0)[0].as_py() if avg_tbl.num_rows > 0 else None
                if avg_val is not None:
                    stats["mean_value"] = float(avg_val)
            except Exception:
                try:
                    avg_tbl = db.query(f"SELECT AVG({safe_col}) FROM {safe_tbl}")
                    avg_val = avg_tbl.column(0)[0].as_py() if avg_tbl.num_rows > 0 else None
                    if avg_val is not None:
                        stats["mean_value"] = float(avg_val)
                except Exception:
                    pass

        # Sample values (via Arrow)
        try:
            arrow = db.query(f"SELECT DISTINCT {safe_col} FROM {safe_tbl} WHERE {safe_col} IS NOT NULL LIMIT 5")
            stats["sample_values"] = [_serialize(v) for v in arrow.column(0).to_pylist()]
        except Exception:
            stats["sample_values"] = []

        return stats

    # -- tenant / source scopes ---------------------------------------------

    def _resolve_tenant_col(self, col_names: list[str]) -> str | None:
        if self._tenant_column:
            for c in col_names:
                if c.lower() == self._tenant_column.lower():
                    return c
            return None
        lower_map = {c.lower(): c for c in col_names}
        for candidate in _AUTO_TENANT_CANDIDATES:
            if candidate in lower_map:
                return lower_map[candidate]
        return None

    def _discover_table_sources(self, table: str, col_names: list[str]) -> list[str]:
        t_col = self._resolve_tenant_col(col_names)
        if not t_col:
            return []
        try:
            db = self._connector()
            safe_col = db.quote_identifier(t_col)
            arrow = db.query(
                f"SELECT DISTINCT {safe_col} FROM {self._table_sql(table)} WHERE {safe_col} IS NOT NULL LIMIT 100"
            )
            return sorted({str(v) for v in arrow.column(0).to_pylist() if v is not None})
        except Exception:
            return []

    # -- FK discovery -------------------------------------------------------

    def _discover_foreign_keys(
        self,
        tables: dict[str, TableProfile],
        *,
        max_checks: int = 2000,
        sample_size: int = 200,
    ) -> list[ForeignKeyCandidate]:
        """Discover FK relationships from declared DB constraints and value-overlap matching."""
        db = self._connector()
        candidates: list[ForeignKeyCandidate] = []
        seen_pairs: set[tuple[str, str, str, str]] = set()

        # 1. Include declared foreign keys first (confidence = 1.0)
        for tname in tables:
            tbl_only = tname.split(".")[-1]
            sch_only = tname.split(".")[0] if "." in tname else None
            for _, from_cols, to_tbl, to_cols in db.foreign_keys(tbl_only, schema=sch_only):
                if from_cols:
                    to_col = to_cols[0] if to_cols else from_cols[0]
                    target_key = to_tbl if to_tbl in tables else (f"{sch_only}.{to_tbl}" if sch_only else to_tbl)
                    sig = (tname, from_cols[0], target_key, to_col)
                    if sig not in seen_pairs:
                        seen_pairs.add(sig)
                        candidates.append(
                            ForeignKeyCandidate(
                                from_table=tname,
                                from_column=from_cols[0],
                                to_table=target_key,
                                to_column=to_col,
                                confidence=1.0,
                                sample_overlap=sample_size,
                            )
                        )

        # 2. Statistical overlap for undeclared shared ID columns
        col_index: dict[str, list[tuple[str, str, int]]] = {}
        for tname, tprof in tables.items():
            for cp in tprof.columns:
                if cp.is_id_column and cp.name.lower() not in ("id", "pk") and cp.distinct_count > 1:
                    key = cp.name.upper()
                    col_index.setdefault(key, []).append((tname, cp.dtype, cp.distinct_count))

        checks = 0
        for col_key, locations in col_index.items():
            if len(locations) < 2:
                continue
            for i in range(len(locations)):
                for j in range(i + 1, len(locations)):
                    if checks >= max_checks:
                        break
                    t1, _, d1 = locations[i]
                    t2, _, d2 = locations[j]
                    if t1 == t2:
                        continue
                    parent_t, child_t = (t1, t2) if d1 <= d2 else (t2, t1)
                    col_parent = next(cp.name for cp in tables[parent_t].columns if cp.name.upper() == col_key)
                    col_child = next(cp.name for cp in tables[child_t].columns if cp.name.upper() == col_key)
                    sig = (child_t, col_child, parent_t, col_parent)
                    if sig in seen_pairs:
                        continue
                    try:
                        q_parent = db.quote_identifier(col_parent)
                        q_child = db.quote_identifier(col_child)
                        p_tbl = db.query(
                            f"SELECT DISTINCT {q_parent} FROM {self._table_sql(parent_t)} "
                            f"WHERE {q_parent} IS NOT NULL LIMIT {int(sample_size)}"
                        )
                        c_tbl = db.query(
                            f"SELECT DISTINCT {q_child} FROM {self._table_sql(child_t)} "
                            f"WHERE {q_child} IS NOT NULL LIMIT {int(sample_size)}"
                        )
                        p_vals = {str(v) for v in p_tbl.column(0).to_pylist() if v is not None}
                        c_vals = {str(v) for v in c_tbl.column(0).to_pylist() if v is not None}
                        overlap = len(p_vals & c_vals)
                    except Exception:
                        overlap = 0
                    checks += 1
                    if overlap > 0:
                        seen_pairs.add(sig)
                        candidates.append(
                            ForeignKeyCandidate(
                                from_table=child_t,
                                from_column=col_child,
                                to_table=parent_t,
                                to_column=col_parent,
                                confidence=min(overlap / float(sample_size), 1.0),
                                sample_overlap=overlap,
                            )
                        )

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates

    # -- full build ---------------------------------------------------------

    def build(
        self,
        *,
        profile_columns: bool = True,
        discover_fks: bool = True,
        max_fk_checks: int = 2000,
    ) -> TwinSnapshot:
        """Build the complete digital twin snapshot on any connected database."""
        import os

        t0 = time.time()
        self.connect()

        db_size = os.path.getsize(self._db_path) / (1024 * 1024) if os.path.isfile(self._db_path) else 0.0
        table_names = self._list_tables()

        tables: dict[str, TableProfile] = {}
        all_sources: set[str] = set()
        total_rows = 0
        total_cols = 0

        for tname in table_names:
            cols_info = self._describe_table(tname)
            row_count = self._row_count(tname)
            total_rows += row_count
            total_cols += len(cols_info)

            declared_pks = set(
                self._connector().primary_keys(
                    tname.split(".")[-1], schema=tname.split(".")[0] if "." in tname else None
                )
            )
            columns: list[ColumnProfile] = []
            pk_candidates: list[str] = list(declared_pks)

            for ci in cols_info:
                cp = ColumnProfile(
                    name=ci["name"],
                    dtype=ci["dtype"],
                    nullable=ci["nullable"],
                    total_count=row_count,
                )

                cp.is_id_column = bool(ci["name"] in declared_pks or _ID_PATTERN.match(ci["name"]))
                cp.is_timestamp = bool(ci["is_timestamp"])

                if profile_columns and row_count > 0:
                    stats = self._profile_column(
                        tname,
                        ci["name"],
                        ci["dtype"],
                        row_count,
                        is_numeric=bool(ci["is_numeric"]),
                        is_timestamp=bool(ci["is_timestamp"]),
                        is_string=bool(ci["is_string"]),
                    )
                    cp.null_count = stats.get("null_count", 0)
                    cp.distinct_count = stats.get("distinct_count", 0)
                    cp.min_value = stats.get("min_value")
                    cp.max_value = stats.get("max_value")
                    cp.mean_value = stats.get("mean_value")
                    cp.sample_values = stats.get("sample_values", [])

                    if cp.is_id_column and 1 < cp.distinct_count < row_count * 0.9:
                        cp.is_foreign_key_candidate = True

                    if (
                        cp.is_id_column
                        and cp.distinct_count == row_count
                        and cp.null_count == 0
                        and ci["name"] not in pk_candidates
                    ):
                        pk_candidates.append(ci["name"])

                columns.append(cp)

            group_name, _ = _classify_domain(tname)
            tbl_sources = self._discover_table_sources(tname, [ci["name"] for ci in cols_info])
            all_sources.update(tbl_sources)

            tables[tname] = TableProfile(
                name=tname,
                row_count=row_count,
                column_count=len(cols_info),
                columns=columns,
                domain_group=group_name,
                source_databases=tbl_sources,
                size_category=_size_category(row_count),
                has_timestamps=any(c.is_timestamp for c in columns),
                primary_key_candidates=pk_candidates,
            )

        domain_groups: dict[str, DomainGroup] = {}
        for tname, tp in tables.items():
            gname = tp.domain_group
            if gname not in domain_groups:
                _, prefix = _classify_domain(tname)
                domain_groups[gname] = DomainGroup(
                    name=gname,
                    prefix=prefix,
                    description=self._domain_descriptions.get(gname, f"{gname} domain"),
                )
            domain_groups[gname].tables.append(tname)
            domain_groups[gname].total_rows += tp.row_count

        fks: list[ForeignKeyCandidate] = []
        if discover_fks:
            fks = self._discover_foreign_keys(tables, max_checks=max_fk_checks)

        duration = time.time() - t0
        fp_data = "|".join(f"{t}:{tables[t].row_count}" for t in sorted(tables))
        fingerprint = hashlib.sha256(fp_data.encode()).hexdigest()[:16]

        self._snapshot = TwinSnapshot(
            db_path=self._db_path,
            db_size_mb=round(db_size, 2),
            total_tables=len(tables),
            total_rows=total_rows,
            total_columns=total_cols,
            tables=tables,
            domain_groups=domain_groups,
            foreign_keys=fks,
            source_databases=sorted(all_sources),
            built_at=t0,
            build_duration_s=round(duration, 2),
            fingerprint=fingerprint,
        )
        return self._snapshot

    @property
    def snapshot(self) -> TwinSnapshot | None:
        return self._snapshot

    # -- query helpers (post-build) -----------------------------------------

    def query_arrow(self, sql: str, *, validate_read_only_query: bool = False) -> pa.Table:
        """Execute arbitrary SQL and return an Arrow table."""
        if validate_read_only_query:
            sql = validate_read_only_sql(sql)
        return self._connector().query(sql)

    def table_sample(self, table: str, limit: int = 10) -> list[dict[str, Any]]:
        """Return sample rows from a table as list of dicts."""
        arrow = self._connector().query(f"SELECT * FROM {self._table_sql(table)} LIMIT {int(limit)}")
        return cast(list[dict[str, Any]], arrow.to_pylist())

    def table_arrow(self, table: str, *, limit: int | None = None) -> pa.Table:
        """Return a table as an Arrow Table."""
        sql = f"SELECT * FROM {self._table_sql(table)}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self._connector().query(sql)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _serialize(val: Any) -> Any:
    """Make a value JSON-safe."""
    if val is None:
        return None
    if isinstance(val, (int, float, str, bool)):
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return str(val)
        return val
    if hasattr(val, "as_tuple") and hasattr(val, "is_finite"):  # decimal.Decimal
        return float(val) if val.is_finite() else str(val)
    return str(val)


def snapshot_to_dict(snap: TwinSnapshot) -> dict[str, Any]:
    """Convert a TwinSnapshot to a JSON-serializable dict."""
    return {
        "db_path": snap.db_path,
        "db_size_mb": snap.db_size_mb,
        "total_tables": snap.total_tables,
        "total_rows": snap.total_rows,
        "total_columns": snap.total_columns,
        "source_databases": snap.source_databases,
        "fingerprint": snap.fingerprint,
        "built_at": snap.built_at,
        "build_duration_s": snap.build_duration_s,
        "domain_groups": {
            name: {
                "name": dg.name,
                "prefix": dg.prefix,
                "description": dg.description,
                "table_count": len(dg.tables),
                "total_rows": dg.total_rows,
                "tables": dg.tables,
            }
            for name, dg in snap.domain_groups.items()
        },
        "tables": {name: _table_to_dict(tp) for name, tp in snap.tables.items()},
        "foreign_keys": [
            {
                "from_table": fk.from_table,
                "from_column": fk.from_column,
                "to_table": fk.to_table,
                "to_column": fk.to_column,
                "confidence": round(fk.confidence, 3),
                "sample_overlap": fk.sample_overlap,
            }
            for fk in snap.foreign_keys
        ],
    }


def _table_to_dict(tp: TableProfile) -> dict[str, Any]:
    return {
        "name": tp.name,
        "row_count": tp.row_count,
        "column_count": tp.column_count,
        "domain_group": tp.domain_group,
        "size_category": tp.size_category,
        "has_timestamps": tp.has_timestamps,
        "source_databases": tp.source_databases,
        "primary_key_candidates": tp.primary_key_candidates,
        "columns": [
            {
                "name": c.name,
                "dtype": c.dtype,
                "nullable": c.nullable,
                "null_count": c.null_count,
                "null_pct": round(c.null_count / c.total_count * 100, 1) if c.total_count > 0 else 0,
                "distinct_count": c.distinct_count,
                "min_value": _serialize(c.min_value),
                "max_value": _serialize(c.max_value),
                "mean_value": round(c.mean_value, 4) if c.mean_value is not None else None,
                "sample_values": c.sample_values,
                "is_id_column": c.is_id_column,
                "is_timestamp": c.is_timestamp,
                "is_foreign_key_candidate": c.is_foreign_key_candidate,
            }
            for c in tp.columns
        ],
    }
