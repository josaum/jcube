"""Domain- and database-agnostic graph-relational context loader for JEPA training.

Given an entity (e.g., ``order_id="1042"``, ``sensor_id="s-09"``, or legacy
``ID_CD_INTERNACAO="1106"``), discovers entity relationships across bridge
tables in **any** connected database (DuckDB, SQLite, PostgreSQL, MySQL,
Snowflake, BigQuery, ODBC, Parquet/CSV/Arrow via ``jc.connect()``) and loads
their events as a unified temporal context.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.types as pat

from .db_connectors import DatabaseConnector, connect
from .lora_encoder import RowSerializer
from .materializer import TIMESTAMP_PRIORITY, _infer_entity_type_from_column, _to_epoch
from .universal_materialize import _sample_string_stats

# Legacy healthcare core entities retained for backward compatibility when present;
# EntityGraph automatically discovers shared entity key columns on any domain.
CORE_ENTITIES = [
    "ID_CD_INTERNACAO",
    "ID_CD_PACIENTE",
    "ID_CD_FATURA",
    "ID_CD_HOSPITAL",
    "ID_CD_ORCAMENTO",
    "ID_CD_RELATORIO",
    "ID_CD_AUDITORIA",
    "ID_CD_EVOLUCAO",
]

_ID_COL_RE = re.compile(
    r"^(?:id|pk|uuid|guid|id_.+|.+_id|.+_key|.+_uuid|.+_guid|.+_code|.+_cd|.+_fk|.+_ref)$",
    re.IGNORECASE,
)


@dataclass
class GraphEvent:
    """A single event with its entity graph context."""

    epoch: float
    text: str
    entity_type: str  # which entity column this came from
    table: str


@dataclass
class EntityContext:
    """Full graph context for a single entity."""

    entity_type: str
    entity_id: str
    events: list[GraphEvent] = field(default_factory=list)
    related_ids: dict[str, set[str]] = field(default_factory=dict)
    n_tables: int = 0


class EntityGraph:
    """Discovers entity relationships and loads cross-table context from any database."""

    def __init__(
        self,
        db_path: str | Path | DatabaseConnector,
        *,
        entity_columns: Sequence[str] | None = None,
        timestamp_priority: Sequence[str] | None = None,
        tenant_column: str | None = None,
        schema: str | None = None,
        driver: str | None = None,
        dbapi_connection: Any | None = None,
    ) -> None:
        if isinstance(db_path, DatabaseConnector):
            self.db_path = db_path.uri
            self._db: DatabaseConnector = db_path
            self._owns_db = False
        else:
            self.db_path = str(db_path)
            self._db = connect(self.db_path, driver=driver, read_only=True, dbapi_connection=dbapi_connection)
            self._owns_db = True
        self._explicit_entities = list(entity_columns) if entity_columns is not None else None
        self._timestamp_priority = (
            list(timestamp_priority) if timestamp_priority is not None else list(TIMESTAMP_PRIORITY)
        )
        self._tenant_column = tenant_column
        self._schema = schema
        self.serializer = RowSerializer()

        # Discovered structures
        self._bridges: dict[tuple[str, str], list[str]] = {}  # (colA, colB) → [table,...]
        self._table_meta: dict[str, dict[str, Any]] = {}  # table → {sql_ref, entity_cols, ts_col, ctx_cols}
        self._entity_columns: list[str] = []
        self._discovered = False

    def __enter__(self) -> EntityGraph:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def discover(self) -> None:
        """Scan any connected database for entity relationships and temporal tables."""
        t0 = time.time()
        entries = self._db.table_entries(schema=self._schema)
        distinct_schemas = {sch for sch, _ in entries}
        multi_schema = len(distinct_schemas) > 1 or any(s not in ("", "main", "public") for s in distinct_schemas)
        ts_rank = {col.upper(): rank for rank, col in enumerate(self._timestamp_priority)}
        explicit_set = {c.upper() for c in self._explicit_entities} if self._explicit_entities is not None else None

        discovered_entities: set[str] = set()
        self._bridges = {}
        self._table_meta = {}

        for sch, tname in entries:
            use_sch = multi_schema and self._db.scheme not in ("sqlite", "duckdb-file")
            table_key = f"{sch}.{tname}" if use_sch else tname
            sql_ref = self._db.sql_table_ref(tname, schema=sch if use_sch else None)

            try:
                sample = self._db.query(f"SELECT * FROM {sql_ref} LIMIT 32")
            except Exception:
                continue

            declared_keys = {c.upper() for c in self._db.primary_keys(tname, schema=sch if use_sch else None)} | {
                c.upper()
                for _, fcols, _, _ in self._db.foreign_keys(tname, schema=sch if use_sch else None)
                for c in fcols
            }

            col_names = list(sample.schema.names)
            entity_cols: list[str] = []
            best_ts: tuple[str, int] | None = None

            for idx, field_obj in enumerate(sample.schema):
                cname = field_obj.name
                dt = field_obj.type
                upper = cname.upper()
                is_ts = bool(pat.is_timestamp(dt) or pat.is_date(dt))
                if not is_ts and (pat.is_string(dt) or pat.is_large_string(dt)) and sample.num_rows > 0:
                    _, looks_iso = _sample_string_stats(sample.column(cname).to_pylist())
                    is_ts = looks_iso

                if is_ts:
                    rank = ts_rank.get(upper, 1000 + idx)
                    if best_ts is None or rank < best_ts[1]:
                        best_ts = (cname, rank)
                elif explicit_set is not None:
                    if upper in explicit_set:
                        entity_cols.append(cname)
                elif not pat.is_floating(dt) and not pat.is_boolean(dt):
                    if upper in declared_keys or _ID_COL_RE.match(cname):
                        entity_cols.append(cname)

            if not entity_cols or best_ts is None:
                continue

            ts_col = best_ts[0]
            discovered_entities.update(entity_cols)
            skip = set(entity_cols) | {ts_col}
            if self._tenant_column:
                skip.add(self._tenant_column)
            else:
                skip.add("source_db")
            ctx_cols = [c for c in col_names if c not in skip]
            self._table_meta[table_key] = {
                "sql_ref": sql_ref,
                "entity_cols": entity_cols,
                "ts_col": ts_col,
                "ctx_cols": ctx_cols,
            }

            if len(entity_cols) >= 2:
                for i in range(len(entity_cols)):
                    for j in range(i + 1, len(entity_cols)):
                        sorted_pair = sorted([entity_cols[i], entity_cols[j]])
                        key = (sorted_pair[0], sorted_pair[1])
                        self._bridges.setdefault(key, []).append(table_key)

        self._entity_columns = sorted(discovered_entities)
        self._discovered = True
        n_bridges = sum(len(v) for v in self._bridges.values())
        print(
            f"  Graph discovered: {len(self._table_meta)} temporal tables, "
            f"{len(self._bridges)} relationship types, {n_bridges} bridge tables "
            f"({time.time() - t0:.1f}s)"
        )

    def resolve_related(
        self,
        entity_type: str,
        entity_id: str,
        max_bridges: int = 3,
        max_related: int = 50,
    ) -> dict[str, set[str]]:
        """Resolve all related entity IDs across discovered entity columns via bridge tables."""
        if not self._discovered:
            self.discover()
        related: dict[str, set[str]] = {entity_type: {str(entity_id)}}
        escaped_id = str(entity_id).replace("'", "''")

        for other_type in self._entity_columns:
            if other_type == entity_type:
                continue

            sorted_pair = sorted([entity_type, other_type])
            key: tuple[str, str] = (sorted_pair[0], sorted_pair[1])
            bridge_tables = self._bridges.get(key, [])
            if not bridge_tables:
                continue

            ids: set[str] = set()
            for bt in bridge_tables[:max_bridges]:
                sql_ref = self._table_meta[bt]["sql_ref"]
                q_other = self._db.quote_identifier(other_type)
                q_entity = self._db.quote_identifier(entity_type)
                try:
                    tbl = self._db.query(
                        f"SELECT DISTINCT {self._db.cast_as_text_sql(q_other)} "
                        f"FROM {sql_ref} "
                        f"WHERE {self._db.cast_as_text_sql(q_entity)} = '{escaped_id}' "
                        f"AND {q_other} IS NOT NULL "
                        f"LIMIT {int(max_related)}"
                    )
                    ids.update(str(v) for v in tbl.column(0).to_pylist() if v is not None)
                except Exception:
                    continue

            if ids:
                related[other_type] = ids

        return related

    def load_context(
        self,
        entity_type: str,
        entity_id: str,
        max_events: int = 500,
        max_events_per_type: int = 100,
    ) -> EntityContext:
        """Load full graph context for an entity across any connected database."""
        if not self._discovered:
            self.discover()

        related = self.resolve_related(entity_type, entity_id)
        ctx = EntityContext(
            entity_type=entity_type,
            entity_id=entity_id,
            related_ids=related,
        )

        tables_used: set[str] = set()

        for etype, eids in related.items():
            if not eids:
                continue
            id_list = ", ".join("'" + str(eid).replace("'", "''") + "'" for eid in sorted(eids))
            events_for_type: list[GraphEvent] = []

            for tname, meta in self._table_meta.items():
                if etype not in meta["entity_cols"]:
                    continue

                ts_col = meta["ts_col"]
                ctx_cols = meta["ctx_cols"]
                sql_ref = meta["sql_ref"]

                q_etype = self._db.quote_identifier(etype)
                q_ts = self._db.quote_identifier(ts_col)
                try:
                    arrow = self._db.query(
                        f"SELECT * FROM {sql_ref} "
                        f"WHERE {self._db.cast_as_text_sql(q_etype)} IN ({id_list}) "
                        f"AND {q_ts} IS NOT NULL "
                        f"ORDER BY {q_ts} "
                        f"LIMIT {int(max_events_per_type)}"
                    )
                except Exception:
                    continue

                if len(arrow) == 0:
                    continue

                tables_used.add(tname)
                rows_py = arrow.to_pydict()
                ts_values = rows_py[ts_col]
                tag = _infer_entity_type_from_column(etype, tname)

                for i in range(len(ts_values)):
                    ts_val = ts_values[i]
                    if ts_val is None:
                        continue
                    epoch = _to_epoch(ts_val)
                    if epoch is None:
                        continue

                    col_vals = {c: rows_py[c][i] for c in ctx_cols if c in rows_py}
                    text = f"<{tag}> " + self.serializer.serialize_event(tname, ts_val, col_vals)
                    events_for_type.append(
                        GraphEvent(
                            epoch=epoch,
                            text=text,
                            entity_type=etype,
                            table=tname,
                        )
                    )

            ctx.events.extend(events_for_type)

        ctx.events.sort(key=lambda e: e.epoch)
        if len(ctx.events) > max_events:
            ctx.events = ctx.events[-max_events:]
        ctx.n_tables = len(tables_used)

        return ctx

    def load_all_contexts(
        self,
        entity_type: str,
        limit_entities: int = 50,
        max_events: int = 500,
    ) -> list[EntityContext]:
        """Load graph contexts for the richest entities of a given entity column."""
        if not self._discovered:
            self.discover()

        tables_for_type = [tname for tname, meta in self._table_meta.items() if entity_type in meta["entity_cols"]]
        if not tables_for_type:
            return []

        count_parts = []
        for tname in tables_for_type:
            meta = self._table_meta[tname]
            safe_col = self._db.quote_identifier(entity_type)
            safe_ts = self._db.quote_identifier(meta["ts_col"])
            count_parts.append(
                f"SELECT {self._db.cast_as_text_sql(safe_col)} AS eid, COUNT(*) AS cnt "
                f"FROM {meta['sql_ref']} "
                f"WHERE {safe_col} IS NOT NULL AND {safe_ts} IS NOT NULL "
                f"GROUP BY {safe_col}"
            )

        union = " UNION ALL ".join(count_parts)
        top_sql = (
            f"SELECT eid, SUM(cnt) AS total FROM ({union}) AS _counts "
            f"GROUP BY eid ORDER BY total DESC LIMIT {int(limit_entities)}"
        )
        top_tbl = self._db.query(top_sql)
        target_ids = [str(v) for v in top_tbl.column(0).to_pylist() if v is not None]

        print(f"  Loading graph contexts for {len(target_ids)} {entity_type} entities...")
        t0 = time.time()

        contexts = []
        for i, eid in enumerate(target_ids):
            ctx = self.load_context(entity_type, eid, max_events=max_events)
            contexts.append(ctx)
            if (i + 1) % 10 == 0:
                n_evts = sum(len(c.events) for c in contexts)
                print(f"    {i + 1}/{len(target_ids)}: {n_evts:,} events total")

        elapsed = time.time() - t0
        total_events = sum(len(c.events) for c in contexts)
        total_relations = sum(len(c.related_ids) for c in contexts)
        print(f"  Loaded {total_events:,} events across {total_relations} relationships ({elapsed:.1f}s)")

        return contexts

    def close(self) -> None:
        if self._owns_db:
            self._db.close()
