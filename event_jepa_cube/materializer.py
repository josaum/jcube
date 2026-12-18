"""EventSequence materializer for any relational database (Arrow-native via ``jc.connect``).

Scans any connected database (DuckDB, SQLite, PostgreSQL, MySQL, Snowflake,
BigQuery, Arrow Flight SQL, ODBC/DB-API 2.0, Parquet/CSV/Arrow files) for tables
with entity-ID + timestamp columns, encodes context columns into fixed-dimension
embeddings, and produces EventSequences that can be fed into EventJEPA — with
zero hardcoded domain schemas.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.types as pat

from .db_connectors import DatabaseConnector, connect
from .event_jepa import EventJEPA
from .sequence import EventSequence
from .universal_materialize import _sample_string_stats

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Legacy entity hierarchy retained for backward-compatible ranking when present;
# Materializer automatically discovers universal entity keys (*_id, id_*, id,
# *_key, *_uuid, declared PKs/FKs) on any non-matching domain.
ENTITY_HIERARCHY: list[str] = [
    "ID_CD_INTERNACAO",
    "ID_CD_PACIENTE",
    "ID_CD_FATURA",
    "ID_CD_PESSOA",
    "ID_CD_ORCAMENTO",
    "ID_CD_HOSPITAL",
    "ID_CD_RELATORIO",
    "ID_CD_AUDITORIA",
    "ID_CD_EVOLUCAO",
    "ID_CD_TICKET",
]

# Universal + legacy timestamp preference order (any Arrow temporal or ISO-8601
# string column is automatically discovered even if not listed here).
TIMESTAMP_PRIORITY: list[str] = [
    "event_time",
    "event_ts",
    "occurred_at",
    "recorded_at",
    "created_at",
    "timestamp",
    "updated_at",
    "ts",
    "event_date",
    "DH_CADASTRO",
    "DH_ATUALIZACAO",
    "DH_VISITA",
    "DH_PROCEDIMENTO",
    "DH_ADMISSAO_HOSP",
    "DH_INICIO",
    "DH_ALTA",
    "DT_CRIACAO",
]

_ID_COL_RE = re.compile(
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
    "INT64",
    "INT32",
    "INT16",
    "INT8",
    "FLOAT64",
    "FLOAT32",
}


def _infer_entity_type_from_column(entity_col: str, table_name: str) -> str:
    """Derive a clean uppercase entity type name from any entity ID column."""
    upper = entity_col.upper()
    if upper in ("ID", "PK", "UUID", "GUID"):
        raw = table_name.split(".")[-1]
        for pref in ("agg_tb_", "tb_", "tbl_", "dim_", "fact_", "stg_", "raw_"):
            if raw.lower().startswith(pref) and len(raw) > len(pref):
                raw = raw[len(pref) :]
                break
        return raw.upper()
    if upper.startswith("ID_CD_") and len(upper) > 6:
        return upper[6:]
    if upper.startswith("ID_") and len(upper) > 3:
        return upper[3:]
    for suffix in ("_ID", "_KEY", "_UUID", "_GUID", "_CODE", "_CD", "_FK", "_REF"):
        if upper.endswith(suffix) and len(upper) > len(suffix):
            return upper[: -len(suffix)]
    return upper


# ---------------------------------------------------------------------------
# Column encoder
# ---------------------------------------------------------------------------


class ColumnEncoder:
    """Encodes heterogeneous database columns into a fixed-dimension float vector.

    Strategy per type:
    - **Numeric** (BIGINT, FLOAT, etc.): log-scale normalization → 1 dimension
    - **Categorical** (VARCHAR with low cardinality): hash-based one-hot into
      ``cat_dims`` dimensions (locality-sensitive hashing)
    - **Text** (VARCHAR with high cardinality): character trigram hash →
      ``text_dims`` dimensions
    - **Timestamp** (used as context, not the event timestamp): cyclical
      encoding (hour-of-day, day-of-week, month) → 6 dimensions
    - **Boolean**: 0.0 / 1.0 → 1 dimension
    - **NULL**: 0.0 for the slot

    The output dimension is deterministic given the column schema.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        cat_dims: int = 8,
        text_dims: int = 16,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.cat_dims = cat_dims
        self.text_dims = text_dims

    def dims_for_column(self, dtype: str, is_timestamp: bool = False) -> int:
        """Return how many dimensions a column of this type contributes."""
        base = dtype.upper().split("(")[0].strip()
        if is_timestamp:
            return 6  # sin/cos for hour, dow, month
        if base == "BOOLEAN":
            return 1
        if base in _NUMERIC_TYPES:
            return 1
        if base == "VARCHAR":
            return self.text_dims  # hash embedding
        return 1  # fallback

    def encode_value(self, value: Any, dtype: str, is_timestamp: bool = False) -> list[float]:
        """Encode a single value into a float vector."""
        base = dtype.upper().split("(")[0].strip()

        if value is None:
            dim = self.dims_for_column(dtype, is_timestamp)
            return [0.0] * dim

        if is_timestamp:
            return self._encode_timestamp(value)

        if base == "BOOLEAN":
            return [1.0 if value else 0.0]

        if base in _NUMERIC_TYPES:
            return [self._encode_numeric(value)]

        if base == "VARCHAR":
            return self._encode_text(str(value))

        # Fallback: hash to single float
        return [self._hash_float(str(value))]

    def _encode_numeric(self, value: Any) -> float:
        """Log-scale normalization for numeric values."""
        try:
            v = float(value)
            if v == 0:
                return 0.0
            sign = 1.0 if v > 0 else -1.0
            return sign * math.log1p(abs(v)) / 20.0  # normalize roughly to [-1, 1]
        except (ValueError, TypeError):
            return 0.0

    def _encode_timestamp(self, value: Any) -> list[float]:
        """Cyclical time encoding: hour, day-of-week, month → 6 dims (sin/cos pairs)."""
        try:
            import datetime

            if isinstance(value, (int, float)):
                dt = datetime.datetime.fromtimestamp(value)
            elif isinstance(value, str):
                dt = datetime.datetime.fromisoformat(value)
            elif isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
                dt = datetime.datetime(value.year, value.month, value.day)
            else:
                dt = value

            hour_frac = dt.hour / 24.0
            dow_frac = dt.weekday() / 7.0
            month_frac = (dt.month - 1) / 12.0

            return [
                math.sin(2 * math.pi * hour_frac),
                math.cos(2 * math.pi * hour_frac),
                math.sin(2 * math.pi * dow_frac),
                math.cos(2 * math.pi * dow_frac),
                math.sin(2 * math.pi * month_frac),
                math.cos(2 * math.pi * month_frac),
            ]
        except Exception:
            return [0.0] * 6

    def _encode_text(self, text: str) -> list[float]:
        """Character trigram hashing into fixed-dim vector."""
        vec = [0.0] * self.text_dims
        if not text:
            return vec
        text = text.lower().strip()
        # Character trigrams
        for i in range(max(1, len(text) - 2)):
            trigram = text[i : i + 3]
            h = int(hashlib.md5(trigram.encode(), usedforsecurity=False).hexdigest()[:8], 16)
            idx = h % self.text_dims
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[idx] += sign
        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def _hash_float(self, text: str) -> float:
        """Hash any string to a float in [-1, 1]."""
        h = hashlib.md5(text.encode(), usedforsecurity=False).digest()[:4]
        value = struct.unpack("<I", h)[0]
        return (float(value) / (2**32)) * 2 - 1

    def encode_row(
        self,
        row: dict[str, Any],
        columns: list[tuple[str, str, bool]],
    ) -> list[float]:
        """Encode an entire row into a fixed-dimension vector.

        Args:
            row: Column name → value mapping.
            columns: List of (col_name, dtype, is_context_timestamp) tuples
                describing which columns to encode and their types.

        Returns:
            Fixed-dimension float vector.
        """
        parts: list[float] = []
        for col_name, dtype, is_ts in columns:
            parts.extend(self.encode_value(row.get(col_name), dtype, is_ts))
        return parts

    def project(self, vec: list[float], target_dim: int) -> list[float]:
        """Project a vector to target_dim using deterministic hash projection.

        Uses a sparse random projection (count-sketch style) that preserves
        approximate distances.  Much faster than a full matrix multiply.
        """
        if len(vec) <= target_dim:
            # Pad with zeros
            return vec + [0.0] * (target_dim - len(vec))

        out = [0.0] * target_dim
        for i, v in enumerate(vec):
            if v == 0.0:
                continue
            # Deterministic hash: which output bucket and sign
            h = ((i + 1) * 2654435761) & 0xFFFFFFFF  # Knuth multiplicative hash
            idx = h % target_dim
            sign = 1.0 if (h >> 16) & 1 else -1.0
            out[idx] += sign * v
        return out


# ---------------------------------------------------------------------------
# Table scanner
# ---------------------------------------------------------------------------


@dataclass
class TemporalTable:
    """A table that can produce event sequences."""

    name: str
    entity_column: str  # the entity ID column to group by
    entity_type: str  # e.g. "INTERNACAO", "PACIENTE"
    timestamp_column: str  # the primary timestamp column
    context_columns: list[tuple[str, str, bool]] = field(default_factory=list)
    # (col_name, dtype, is_context_timestamp)
    row_count: int = 0
    embedding_dim: int = 0  # computed from context columns
    all_columns: tuple[str, ...] = ()


@dataclass
class EntityTimeline:
    """A materialized timeline for one entity across one or more tables."""

    entity_id: str
    entity_type: str
    sequence: EventSequence
    source_tables: list[str] = field(default_factory=list)
    event_count: int = 0
    time_span_days: float = 0.0


@dataclass
class MaterializationResult:
    """Result of materializing event sequences from a database."""

    entity_type: str
    tables_scanned: int
    entities_found: int
    total_events: int
    embedding_dim: int
    timelines: dict[str, EntityTimeline] = field(default_factory=dict)
    duration_s: float = 0.0
    # EventJEPA results (if processed)
    representations: dict[str, list[float]] = field(default_factory=dict)
    patterns: dict[str, list[int]] = field(default_factory=dict)
    predictions: dict[str, list[list[float]]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Materializer
# ---------------------------------------------------------------------------


class Materializer:
    """Materializes EventSequences from any database via ``jc.connect()``.

    Workflow:
    1. ``scan()`` — discover which tables have entity ID + timestamp columns
       (works on any domain and any SQL/file backend)
    2. ``materialize()`` — pull events for a given entity type, encode rows,
       build EventSequences grouped by entity ID
    3. ``process()`` — run EventJEPA on the materialized sequences
    """

    def __init__(
        self,
        db_path: str | Path | DatabaseConnector,
        *,
        read_only: bool = True,
        embedding_dim: int = 64,
        text_dims: int = 16,
        entity_hierarchy: Sequence[str] | None = None,
        timestamp_priority: Sequence[str] | None = None,
        tenant_column: str | None = None,
        schema: str | None = None,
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
        self._entity_hierarchy = list(entity_hierarchy) if entity_hierarchy is not None else None
        self._timestamp_priority = (
            list(timestamp_priority) if timestamp_priority is not None else list(TIMESTAMP_PRIORITY)
        )
        self._tenant_column = tenant_column
        self._schema = schema
        self._driver = driver
        self._dbapi_connection = dbapi_connection
        self._table_sql_map: dict[str, str] = {}
        self._encoder = ColumnEncoder(embedding_dim=embedding_dim, text_dims=text_dims)
        self._temporal_tables: list[TemporalTable] | None = None

    def connect(self) -> None:
        if self._db is None:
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

    def __enter__(self) -> Materializer:
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _connector(self) -> DatabaseConnector:
        if self._db is None:
            self.connect()
        assert self._db is not None
        return self._db

    def _table_sql(self, name: str) -> str:
        if name in self._table_sql_map:
            return self._table_sql_map[name]
        if "." in name:
            sch, tbl = name.split(".", 1)
            return self._connector().sql_table_ref(tbl, schema=sch)
        return self._connector().sql_table_ref(name)

    # -- scan ---------------------------------------------------------------

    def scan(self) -> list[TemporalTable]:
        """Scan any connected database and return all tables that can produce event sequences."""
        db = self._connector()
        entries = db.table_entries(schema=self._schema)
        distinct_schemas = {sch for sch, _ in entries}
        multi_schema = len(distinct_schemas) > 1 or any(s not in ("", "main", "public") for s in distinct_schemas)

        explicit_rank = (
            {col.upper(): rank for rank, col in enumerate(self._entity_hierarchy)}
            if self._entity_hierarchy is not None
            else None
        )
        legacy_rank = {col.upper(): rank for rank, col in enumerate(ENTITY_HIERARCHY)}
        ts_rank = {col.upper(): rank for rank, col in enumerate(self._timestamp_priority)}

        results: list[TemporalTable] = []
        self._table_sql_map = {}

        for sch, tname in entries:
            use_sch = multi_schema and db.scheme not in ("sqlite", "duckdb-file")
            table_key = f"{sch}.{tname}" if use_sch else tname
            sql_ref = db.sql_table_ref(tname, schema=sch if use_sch else None)
            self._table_sql_map[table_key] = sql_ref

            try:
                sample = db.query(f"SELECT * FROM {sql_ref} LIMIT 32")
            except Exception:
                continue

            declared_pks = {c.upper() for c in db.primary_keys(tname, schema=sch if use_sch else None)}
            declared_fks = {
                c.upper() for _, fcols, _, _ in db.foreign_keys(tname, schema=sch if use_sch else None) for c in fcols
            }

            best_entity: tuple[str, int] | None = None
            best_ts: tuple[str, int] | None = None
            col_info: list[tuple[str, str, bool]] = []  # (name, dtype_str, is_ts)

            for idx, field_obj in enumerate(sample.schema):
                cname = field_obj.name
                dt = field_obj.type
                upper = cname.upper()
                is_ts = bool(pat.is_timestamp(dt) or pat.is_date(dt))
                if not is_ts and (pat.is_string(dt) or pat.is_large_string(dt)) and sample.num_rows > 0:
                    _, looks_iso = _sample_string_stats(sample.column(cname).to_pylist())
                    is_ts = looks_iso
                dtype_str = "VARCHAR" if (pat.is_string(dt) or pat.is_large_string(dt)) else str(dt).upper()
                col_info.append((cname, dtype_str, is_ts))

                # Rank entity ID candidate (domain-agnostic!)
                if not is_ts and not pat.is_floating(dt) and not pat.is_boolean(dt):
                    cand_rank: int | None = None
                    if explicit_rank is not None:
                        if upper in explicit_rank:
                            cand_rank = explicit_rank[upper]
                    else:
                        if upper in legacy_rank:
                            cand_rank = legacy_rank[upper]
                        elif upper in declared_fks:
                            cand_rank = 100 + idx
                        elif _ID_COL_RE.match(cname) and upper not in ("ID", "PK", "UUID", "GUID"):
                            cand_rank = 200 + idx
                        elif upper in declared_pks:
                            cand_rank = 300 + idx
                        elif upper in ("ID", "PK", "UUID", "GUID"):
                            cand_rank = 400 + idx
                    if cand_rank is not None and (best_entity is None or cand_rank < best_entity[1]):
                        best_entity = (cname, cand_rank)

                # Rank timestamp candidate
                if is_ts:
                    tr = ts_rank.get(upper, 1000 + idx)
                    if best_ts is None or tr < best_ts[1]:
                        best_ts = (cname, tr)

            if best_entity is None or best_ts is None:
                continue

            entity_col = best_entity[0]
            ts_col = best_ts[0]
            entity_type = _infer_entity_type_from_column(entity_col, tname)

            skip = {entity_col.upper(), ts_col.upper()}
            if self._tenant_column:
                skip.add(self._tenant_column.upper())
            else:
                skip.add("SOURCE_DB")

            context: list[tuple[str, str, bool]] = [
                (cname, dtype_str, is_ts) for cname, dtype_str, is_ts in col_info if cname.upper() not in skip
            ]
            emb_dim = sum(self._encoder.dims_for_column(dt, is_ts) for _, dt, is_ts in context)

            try:
                rc_tbl = db.query(f"SELECT COUNT(*) AS cnt FROM {sql_ref}")
                rc_val = rc_tbl.column(0)[0].as_py() if rc_tbl.num_rows > 0 else 0
                rc = int(rc_val) if rc_val is not None else 0
            except Exception:
                rc = 0

            results.append(
                TemporalTable(
                    name=table_key,
                    entity_column=entity_col,
                    entity_type=entity_type,
                    timestamp_column=ts_col,
                    context_columns=context,
                    row_count=rc,
                    embedding_dim=emb_dim,
                    all_columns=tuple(sample.schema.names),
                )
            )

        self._temporal_tables = results
        return results

    def scan_entity_types(self) -> dict[str, dict[str, Any]]:
        """Return a summary of entity types found, with table counts and total rows."""
        if self._temporal_tables is None:
            self.scan()
        assert self._temporal_tables is not None

        summary: dict[str, dict[str, Any]] = {}
        for tt in self._temporal_tables:
            et = tt.entity_type
            if et not in summary:
                summary[et] = {"tables": [], "total_rows": 0, "entity_column": tt.entity_column}
            summary[et]["tables"].append(tt.name)
            summary[et]["total_rows"] += tt.row_count

        return dict(sorted(summary.items(), key=lambda x: -x[1]["total_rows"]))

    # -- materialize --------------------------------------------------------

    def materialize(
        self,
        entity_type: str,
        *,
        limit_entities: int | None = None,
        limit_events_per_entity: int | None = 5000,
        table_filter: list[str] | None = None,
        source_db_filter: str | None = None,
        scope_filter: str | None = None,
        entity_ids: list[str] | None = None,
    ) -> MaterializationResult:
        """Materialize EventSequences for any discovered entity type on any database."""
        t0 = time.time()
        db = self._connector()
        eff_scope_filter = scope_filter if scope_filter is not None else source_db_filter
        tenant_col_name = self._tenant_column or "source_db"

        if self._temporal_tables is None:
            self.scan()
        assert self._temporal_tables is not None

        target_etype = entity_type.strip().upper()
        tables = [tt for tt in self._temporal_tables if tt.entity_type.upper() == target_etype]
        if table_filter:
            tables = [tt for tt in tables if tt.name in table_filter]

        if not tables:
            return MaterializationResult(
                entity_type=entity_type,
                tables_scanned=0,
                entities_found=0,
                total_events=0,
                embedding_dim=0,
                duration_s=time.time() - t0,
            )

        if eff_scope_filter:
            scoped_tables: list[tuple[TemporalTable, str]] = []
            for tt in tables:
                cols_to_check = tt.all_columns or (tt.entity_column, tt.timestamp_column)
                matched = next((c for c in cols_to_check if c.lower() == tenant_col_name.lower()), None)
                if matched is not None:
                    scoped_tables.append((tt, matched))
            if not scoped_tables:
                raise ValueError(
                    f"scope_filter={eff_scope_filter!r} requires tenant column {tenant_col_name!r}, "
                    f"which is absent on tables {[tt.name for tt in tables]}"
                )
            tables = [tt for tt, _ in scoped_tables]
            table_tenant_col = {tt.name: tcol for tt, tcol in scoped_tables}
        else:
            table_tenant_col = {}

        raw_max = max(tt.embedding_dim for tt in tables)
        max_emb_dim = max(1, min(raw_max, self._encoder.embedding_dim))

        # ---- Phase 1: Discover target entity IDs ---------------------------
        if entity_ids is not None:
            target_ids: set[str] | None = set(entity_ids)
        elif limit_entities is not None:
            count_parts: list[str] = []
            for tt in tables:
                safe_tbl = self._table_sql(tt.name)
                safe_eid = db.quote_identifier(tt.entity_column)
                eid_text = db.cast_as_text_sql(safe_eid)
                where = f"WHERE {safe_eid} IS NOT NULL"
                if eff_scope_filter:
                    escaped_src = eff_scope_filter.replace("'", "''")
                    where += f" AND {db.quote_identifier(table_tenant_col[tt.name])} = '{escaped_src}'"
                count_parts.append(
                    f"SELECT {eid_text} AS eid, COUNT(*) AS cnt FROM {safe_tbl} {where} GROUP BY {safe_eid}"
                )

            if count_parts:
                union_sql = " UNION ALL ".join(count_parts)
                top_sql = (
                    f"SELECT eid, SUM(cnt) AS total FROM ({union_sql}) AS _counts "
                    f"GROUP BY eid ORDER BY total DESC LIMIT {int(limit_entities)}"
                )
                try:
                    top_tbl = db.query(top_sql)
                    target_ids = {str(v) for v in top_tbl.column(0).to_pylist() if v is not None}
                except Exception:
                    tt0 = tables[0]
                    fb_where = f"WHERE {db.quote_identifier(tt0.entity_column)} IS NOT NULL"
                    if eff_scope_filter:
                        escaped_src = eff_scope_filter.replace("'", "''")
                        fb_where += f" AND {db.quote_identifier(table_tenant_col[tt0.name])} = '{escaped_src}'"
                    fb_eid_text = db.cast_as_text_sql(db.quote_identifier(tt0.entity_column))
                    fb_tbl = db.query(
                        f"SELECT DISTINCT {fb_eid_text} FROM {self._table_sql(tt0.name)} "
                        f"{fb_where} LIMIT {int(limit_entities)}"
                    )
                    target_ids = {str(v) for v in fb_tbl.column(0).to_pylist() if v is not None}
            else:
                target_ids = set()
        else:
            target_ids = None

        # ---- Phase 2: Targeted queries per table ----------------------------
        entity_events: dict[str, list[tuple[float, list[float], str]]] = {}

        for tt in tables:
            safe_tbl = self._table_sql(tt.name)
            safe_eid = db.quote_identifier(tt.entity_column)
            safe_ts = db.quote_identifier(tt.timestamp_column)

            where_parts = [f"{safe_eid} IS NOT NULL", f"{safe_ts} IS NOT NULL"]
            if eff_scope_filter:
                escaped_src = eff_scope_filter.replace("'", "''")
                where_parts.append(f"{db.quote_identifier(table_tenant_col[tt.name])} = '{escaped_src}'")

            if target_ids is not None and len(target_ids) <= 500:
                if not target_ids:
                    continue
                id_list = ", ".join("'" + eid.replace("'", "''") + "'" for eid in target_ids)
                where_parts.append(f"{db.cast_as_text_sql(safe_eid)} IN ({id_list})")

            where = "WHERE " + " AND ".join(where_parts)

            try:
                arrow_table = db.query(f"SELECT * FROM {safe_tbl} {where} ORDER BY {safe_ts}")
            except Exception:
                continue

            if len(arrow_table) == 0:
                continue

            col_names = arrow_table.schema.names

            # Build column encoding plan
            encode_plan: list[tuple[str, str, bool]] = []
            for cname, dtype, is_ts in tt.context_columns:
                if cname in col_names:
                    encode_plan.append((cname, dtype, is_ts))

            # Process rows via Arrow columnar access
            rows_py = arrow_table.to_pydict()
            eid_col = rows_py[tt.entity_column]
            ts_col = rows_py[tt.timestamp_column]
            n_rows = len(eid_col)

            for i in range(n_rows):
                eid_val = eid_col[i]
                ts_val = ts_col[i]
                if eid_val is None or ts_val is None:
                    continue

                eid_str = str(eid_val)

                # Skip if not in target set (for large target sets not pushed to SQL)
                if target_ids is not None and eid_str not in target_ids:
                    continue

                epoch = _to_epoch(ts_val)
                if epoch is None:
                    continue

                # Encode context columns
                emb: list[float] = []
                for cname, dtype, is_ts in encode_plan:
                    val = rows_py[cname][i]
                    emb.extend(self._encoder.encode_value(val, dtype, is_ts))

                # Project to fixed dimension
                emb = self._encoder.project(emb, max_emb_dim)

                if eid_str not in entity_events:
                    entity_events[eid_str] = []
                entity_events[eid_str].append((epoch, emb, tt.name))

        # Build EventSequences
        timelines: dict[str, EntityTimeline] = {}
        total_events = 0

        for eid, events in entity_events.items():
            # Sort by timestamp
            events.sort(key=lambda e: e[0])

            # Apply per-entity event limit (keep most recent)
            if limit_events_per_entity and len(events) > limit_events_per_entity:
                events = events[-limit_events_per_entity:]

            timestamps = [e[0] for e in events]
            embeddings = [e[1] for e in events]
            source_tables = list({e[2] for e in events})

            # Time span
            if len(timestamps) >= 2:
                span_days = (timestamps[-1] - timestamps[0]) / 86400.0
            else:
                span_days = 0.0

            seq = EventSequence(
                embeddings=embeddings,
                timestamps=timestamps,
                modality="db_row",
            )

            timelines[eid] = EntityTimeline(
                entity_id=eid,
                entity_type=entity_type,
                sequence=seq,
                source_tables=source_tables,
                event_count=len(events),
                time_span_days=span_days,
            )
            total_events += len(events)

        return MaterializationResult(
            entity_type=entity_type,
            tables_scanned=len(tables),
            entities_found=len(timelines),
            total_events=total_events,
            embedding_dim=max_emb_dim if tables else 0,
            timelines=timelines,
            duration_s=round(time.time() - t0, 2),
        )

    # -- process with EventJEPA ---------------------------------------------

    def process(
        self,
        result: MaterializationResult,
        *,
        num_levels: int = 2,
        temporal_resolution: str = "adaptive",
        num_prediction_steps: int = 3,
    ) -> MaterializationResult:
        """Run EventJEPA on materialized timelines.

        Populates ``result.representations``, ``result.patterns``, and
        ``result.predictions``.
        """
        jepa = EventJEPA(
            embedding_dim=result.embedding_dim,
            num_levels=num_levels,
            temporal_resolution=temporal_resolution,
        )

        for eid, timeline in result.timelines.items():
            seq = timeline.sequence
            if len(seq.embeddings) < 2:
                continue

            rep = jepa.process(seq)
            result.representations[eid] = rep
            result.patterns[eid] = jepa.detect_patterns(rep)
            result.predictions[eid] = jepa.predict_next(seq, num_prediction_steps)

        return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_epoch(value: Any) -> float | None:
    """Convert a timestamp-like value to Unix epoch seconds."""
    import datetime

    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime.datetime):
        return value.timestamp()
    if isinstance(value, datetime.date):
        return datetime.datetime(value.year, value.month, value.day).timestamp()
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            return datetime.datetime.fromisoformat(text).timestamp()
        except ValueError:
            return None
    return None


def result_to_dict(result: MaterializationResult) -> dict[str, Any]:
    """Serialize a MaterializationResult to a JSON-safe dict."""
    timelines_summary: list[dict[str, Any]] = []
    for eid, tl in sorted(result.timelines.items(), key=lambda x: -x[1].event_count):
        entry: dict[str, Any] = {
            "entity_id": eid,
            "entity_type": tl.entity_type,
            "event_count": tl.event_count,
            "time_span_days": round(tl.time_span_days, 1),
            "source_tables": tl.source_tables,
        }
        if eid in result.representations:
            rep = result.representations[eid]
            entry["representation_dim"] = len(rep)
            entry["representation_norm"] = round(math.sqrt(sum(v * v for v in rep)), 4)
        if eid in result.patterns:
            entry["salient_dimensions"] = result.patterns[eid]
        if eid in result.predictions:
            entry["prediction_steps"] = len(result.predictions[eid])
        timelines_summary.append(entry)

    return {
        "entity_type": result.entity_type,
        "tables_scanned": result.tables_scanned,
        "entities_found": result.entities_found,
        "total_events": result.total_events,
        "embedding_dim": result.embedding_dim,
        "duration_s": result.duration_s,
        "timelines": timelines_summary,
    }


def result_to_mycelia_payloads(
    result: MaterializationResult,
    *,
    tenant_id: str | None = None,
    repo: str | None = None,
    rev: str | None = None,
) -> dict[str, Any]:
    """Convert a processed materialization result into MyceliaStore-ready payloads.

    The returned dict matches the richer input contract understood by
    ``MyceliaStore.sync_pipeline_results()``:

    - ``scope``
    - ``representations``
    - ``representation_metadata``
    - ``representation_relations``
    - ``representation_text``
    - ``predictions``
    - ``prediction_metadata``
    - ``prediction_relations``
    - ``prediction_text``
    """

    scope = {key: value for key, value in {"tenant_id": tenant_id, "repo": repo, "rev": rev}.items() if value}
    payload: dict[str, Any] = {
        "scope": scope,
        "representations": dict(result.representations),
        "predictions": dict(result.predictions),
        "representation_metadata": {},
        "representation_relations": {},
        "representation_text": {},
        "prediction_metadata": {},
        "prediction_relations": {},
        "prediction_text": {},
    }

    for entity_id, timeline in result.timelines.items():
        base_relations = [
            "kind:timeline",
            "kind:representation",
            f"entity:{entity_id}",
            f"entity_type:{timeline.entity_type.lower()}",
            f"modality:{timeline.sequence.modality}",
            *[f"table:{table}" for table in timeline.source_tables],
        ]

        if entity_id in result.representations:
            rep = result.representations[entity_id]
            payload["representation_metadata"][entity_id] = {
                "entity_id": entity_id,
                "entity_type": timeline.entity_type,
                "event_count": timeline.event_count,
                "time_span_days": round(timeline.time_span_days, 4),
                "source_tables": timeline.source_tables,
                "modality": timeline.sequence.modality,
                "embedding_dim": len(rep),
                "tables_scanned": result.tables_scanned,
                "salient_dimensions": result.patterns.get(entity_id, []),
            }
            payload["representation_relations"][entity_id] = base_relations
            payload["representation_text"][entity_id] = (
                f"representation entity={entity_id} type={timeline.entity_type} "
                f"events={timeline.event_count} tables={','.join(timeline.source_tables)}"
            )

        if entity_id in result.predictions:
            for step_num, pred in enumerate(result.predictions[entity_id], start=1):
                pred_id = f"{entity_id}_step_{step_num}"
                payload["prediction_metadata"][pred_id] = {
                    "entity_id": entity_id,
                    "entity_type": timeline.entity_type,
                    "sequence_id": entity_id,
                    "step": step_num,
                    "prediction_dim": len(pred),
                    "source_tables": timeline.source_tables,
                    "modality": timeline.sequence.modality,
                }
                payload["prediction_relations"][pred_id] = [
                    "kind:prediction",
                    f"entity:{entity_id}",
                    f"entity_type:{timeline.entity_type.lower()}",
                    f"step:{step_num}",
                    f"modality:{timeline.sequence.modality}",
                    *[f"table:{table}" for table in timeline.source_tables],
                ]
                payload["prediction_text"][pred_id] = (
                    f"prediction entity={entity_id} type={timeline.entity_type} "
                    f"step={step_num} tables={','.join(timeline.source_tables)}"
                )

    return payload
