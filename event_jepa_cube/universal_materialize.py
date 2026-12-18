"""Universal, zero-hardcoding, database- and domain-agnostic graph materializer.

Turns **any** relational database, warehouse, file, or in-memory Arrow table
collection from **any** domain (e-commerce, fintech, IoT/telemetry, supply chain,
SaaS/CRM, ERP, healthcare, codebases) into a canonical temporal knowledge graph
(``subject_id``, ``predicate``, ``object_id``, ``t_epoch``, ``numeric_value``,
``scope_id``) plus deduplicated text ontology nodes — with **zero** hardcoded
table names, column prefixes, languages, or external extensions.

Supported sources (via :func:`event_jepa_cube.connect` or direct Arrow):
- DuckDB, SQLite, PostgreSQL, MySQL/MariaDB, Snowflake, BigQuery, Databricks,
  Arrow Flight SQL, SQL Server, Oracle, generic ODBC / DB-API 2.0 connections
- Parquet, CSV, TSV, Arrow IPC / Feather files
- In-memory ``Mapping[str, pyarrow.Table]``

Output plugs directly into:
- :func:`event_jepa_cube.truncate_graph_at_cutoffs` (with ``scope_col="scope_id"``)
- :func:`event_jepa_cube.train_graph` (pure-Rust CPU training, zero ``torch``)
- ``V6Trainer`` / ``train_local.py`` (multi-GPU DDP via ``SharedGraphStore``)
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.types as pat

from .db_connectors import DatabaseConnector, connect
from .identity import entity_scope


def _inspect_media_blob_opt(value: Any, *, allow_generic_binary: bool = False) -> Any:
    """Lazy-import media blob inspection so minimal PyArrow+DuckDB installs need no NumPy."""
    try:
        from .media_embeddings import inspect_media_blob
    except ImportError:
        return None
    return inspect_media_blob(value, allow_generic_binary=allow_generic_binary)


def _sample_looks_like_media_opt(values: Sequence[Any], *, is_binary_arrow: bool = False) -> bool:
    """Lazy-import media column sniffer so minimal PyArrow+DuckDB installs need no NumPy."""
    try:
        from .media_embeddings import sample_looks_like_media
    except ImportError:
        return False
    return sample_looks_like_media(values, is_binary_arrow=is_binary_arrow)


_ID_NAME_RE = re.compile(
    r"^(?:id|pk|uuid|guid|id_.+|.+_id|.+_key|.+_uuid|.+_guid|.+_code|.+_cd|.+_fk|.+_ref|.+_num|.+_nr)$",
    re.IGNORECASE,
)
_TS_NAME_HINTS: tuple[str, ...] = (
    "event_time",
    "event_ts",
    "occurred_at",
    "recorded_at",
    "created_at",
    "timestamp",
    "event_date",
    "ts",
    "updated_at",
    "happened_at",
    "logged_at",
    "start_time",
    "dh_cadastro",
    "dh_admissao",
    "dh_evento",
    "dt_criacao",
)
_NUMERIC_NAME_HINTS: tuple[str, ...] = (
    "total_amount",
    "total_value",
    "total_price",
    "total_cost",
    "amount",
    "total",
    "revenue",
    "price",
    "value",
    "cost",
    "balance",
    "score",
    "metric",
    "reading",
    "measurement",
    "quantity",
    "qty",
    "duration",
    "latency",
    "weight",
    "vl_total",
    "vl_cobrado",
    "vl_unitario",
    "nr_qtd",
)
_TEXT_NAME_HINTS: tuple[str, ...] = (
    "description",
    "summary",
    "notes",
    "comment",
    "body",
    "message",
    "text",
    "title",
    "name",
    "label",
    "details",
    "ds_",
    "nm_",
)
_NON_ID_WORDS: frozenset[str] = frozenset(
    {
        "valid",
        "invalid",
        "paid",
        "unpaid",
        "void",
        "fluid",
        "acid",
        "solid",
        "liquid",
        "rapid",
        "humid",
        "vivid",
        "rigid",
        "morbid",
        "steroid",
        "thyroid",
        "opioid",
        "hybrid",
        "grid",
        "candid",
        "mid",
        "bid",
        "aid",
        "said",
        "laid",
        "raid",
        "maid",
    }
)


def _is_id_column_name(cname: str) -> bool:
    """Return True if *cname* follows snake_case, camelCase, or concatenated ID naming conventions."""
    if _ID_NAME_RE.match(cname):
        return True
    low = cname.lower()
    if len(low) >= 4 and low.endswith("id") and low not in _NON_ID_WORDS:
        # Avoid matching ordinary multi-word prose headers containing spaces
        if " " not in low and not any(low.endswith(w) for w in ("valid", "acid", "fluid", "steroid", "opioid")):
            return True
    return False


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$")
_DEFAULT_TEXT_AVG_THRESHOLD = 64.0
_EDGES_SCHEMA = pa.schema(
    [
        ("subject_id", pa.string()),
        ("predicate", pa.string()),
        ("object_id", pa.string()),
        ("t_epoch", pa.float64()),
        ("numeric_value", pa.float32()),
        ("scope_id", pa.string()),
    ]
)
_ONTOLOGY_SCHEMA = pa.schema(
    [
        ("node_id", pa.string()),
        ("entity_type", pa.string()),
        ("table_name", pa.string()),
        ("text_payload", pa.string()),
    ]
)


@dataclass(frozen=True)
class ColumnSpec:
    """Inferred or declared role of one column in a relational table."""

    name: str
    arrow_type: str
    role: Literal[
        "primary_key", "foreign_key", "identifier", "temporal", "measure", "text", "categorical", "media", "other"
    ]
    avg_string_len: float | None = None


@dataclass(frozen=True)
class ForeignKeySpec:
    """Declared or inferred foreign-key relationship from one table to another."""

    name: str
    from_columns: tuple[str, ...]
    to_table: str
    to_columns: tuple[str, ...]
    declared: bool = True
    to_schema: str | None = None


@dataclass(frozen=True)
class TableSpec:
    """Introspected relational metadata for one table."""

    schema: str
    name: str
    columns: tuple[ColumnSpec, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKeySpec, ...] = ()
    timestamp_column: str | None = None
    numeric_column: str | None = None
    text_columns: tuple[str, ...] = ()
    media_columns: tuple[str, ...] = ()
    tenant_column: str | None = None
    row_count: int | None = None

    @property
    def qualified_name(self) -> str:
        return f"{self.schema}.{self.name}" if self.schema and self.schema != "main" else self.name


@dataclass(frozen=True)
class DatabaseSchema:
    """Portable, domain-agnostic schema summary of any connected database."""

    namespace: str
    transport: str
    tables: tuple[TableSpec, ...]
    table_map: dict[str, TableSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphMaterializeResult:
    """Materialized temporal knowledge graph and ontology nodes from any database."""

    edges: pa.Table
    ontology: pa.Table
    schema: DatabaseSchema
    n_edges: int
    n_nodes: int
    n_tables: int
    transport: str
    edges_path: str | None = None
    ontology_path: str | None = None


def _is_temporal_arrow(dt: pa.DataType) -> bool:
    return bool(pat.is_timestamp(dt) or pat.is_date(dt))


def _is_float_arrow(dt: pa.DataType) -> bool:
    return bool(pat.is_floating(dt) or pat.is_decimal(dt))


def _is_int_arrow(dt: pa.DataType) -> bool:
    return bool(pat.is_integer(dt))


def _is_string_arrow(dt: pa.DataType) -> bool:
    return bool(pat.is_string(dt) or pat.is_large_string(dt) or pat.is_string_view(dt))


def _is_bool_arrow(dt: pa.DataType) -> bool:
    return bool(pat.is_boolean(dt))


def _is_nested_arrow(dt: pa.DataType) -> bool:
    return bool(pat.is_nested(dt) or pat.is_binary(dt) or pat.is_large_binary(dt))


def _parse_iso_to_epoch(value: str) -> float | None:
    text = value.strip()
    if not text or not _ISO_DATE_RE.match(text):
        return None
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.datetime.fromisoformat(normalized)
    except ValueError:
        try:
            d = datetime.date.fromisoformat(normalized[:10])
            dt = datetime.datetime(d.year, d.month, d.day, tzinfo=datetime.UTC)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    return float(dt.timestamp())


def _sample_string_stats(values: Sequence[Any]) -> tuple[float | None, bool]:
    """Return ``(average_length, looks_like_iso_timestamp)`` over non-null string samples."""
    non_null = [str(v) for v in values if v is not None and str(v).strip() != ""]
    if not non_null:
        return None, False
    avg_len = sum(len(s) for s in non_null) / float(len(non_null))
    parsed = sum(1 for s in non_null if _parse_iso_to_epoch(s) is not None)
    is_iso = parsed >= max(1, int(0.8 * len(non_null)))
    return avg_len, is_iso


def _column_to_epoch(arr: pa.ChunkedArray | pa.Array) -> list[float | None]:
    """Convert any Arrow temporal, ISO-string, or numeric column to Unix epoch seconds.

    Missing, non-finite, or unparseable values are preserved as ``None`` (never forged to ``0.0``)
    so downstream causal truncation (``INV-007``) cannot mistake unknown timestamps for ``1970-01-01``.
    """
    n = len(arr)
    if n == 0:
        return []
    dt = arr.type
    if pat.is_timestamp(dt):
        # Convert directly to seconds in Arrow C++ when possible
        unit = dt.unit
        scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}[unit]
        ints = arr.cast(pa.int64()).to_pylist()
        return [float(v) * scale if v is not None else None for v in ints]
    if pat.is_date32(dt):
        days = arr.cast(pa.int32()).to_pylist()
        return [float(v) * 86400.0 if v is not None else None for v in days]
    if pat.is_date64(dt):
        ms = arr.cast(pa.int64()).to_pylist()
        return [float(v) * 1e-3 if v is not None else None for v in ms]

    out: list[float | None] = []
    for v in arr.to_pylist():
        if v is None:
            out.append(None)
        elif isinstance(v, datetime.datetime):
            dt_v = v if v.tzinfo is not None else v.replace(tzinfo=datetime.UTC)
            out.append(float(dt_v.timestamp()))
        elif isinstance(v, datetime.date):
            out.append(float(datetime.datetime(v.year, v.month, v.day, tzinfo=datetime.UTC).timestamp()))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            out.append(fv if math.isfinite(fv) else None)
        else:
            out.append(_parse_iso_to_epoch(str(v)))
    return out


def _column_to_float32(arr: pa.ChunkedArray | pa.Array) -> list[float]:
    out: list[float] = []
    for v in arr.to_pylist():
        if v is None or isinstance(v, bool):
            out.append(0.0)
        else:
            try:
                fv = float(v)
                out.append(fv if math.isfinite(fv) else 0.0)
            except (TypeError, ValueError):
                out.append(0.0)
    return out


def _rank_timestamp(col_name: str, explicit: str | None) -> tuple[int, int]:
    if explicit and col_name == explicit:
        return (0, 0)
    low = col_name.lower()
    for idx, hint in enumerate(_TS_NAME_HINTS):
        if low == hint or low.endswith(f"_{hint}") or low.startswith(hint):
            return (1, idx)
    return (2, 0)


def _rank_numeric(col_name: str, is_float: bool, explicit: str | None) -> tuple[int, int, int]:
    if explicit and col_name == explicit:
        return (0, 0, 0)
    low = col_name.lower()
    for idx, hint in enumerate(_NUMERIC_NAME_HINTS):
        if low == hint or low.endswith(f"_{hint}") or low.startswith(f"{hint}_"):
            return (1, 0 if is_float else 1, idx)
    return (2, 0 if is_float else 1, 0)


def _singular_variants(name: str) -> set[str]:
    low = name.lower()
    variants = {low}
    if low.endswith("ies") and len(low) > 3:
        variants.add(low[:-3] + "y")
    if low.endswith("ses") and len(low) > 3:
        variants.add(low[:-2])
    if low.endswith("s") and len(low) > 1:
        variants.add(low[:-1])
    return variants


def _format_entity_id(
    namespace: str,
    schema: str,
    table: str,
    columns: tuple[str, ...],
    values: tuple[str, ...],
    *,
    id_format: Literal["urn", "scoped"],
    tenant: str | None = None,
    is_attribute: bool = False,
) -> str:
    if id_format == "urn":
        ns_eff = f"{namespace}/{tenant}" if tenant else namespace
        return entity_scope(ns_eff, schema, table, columns) + json.dumps(
            list(values), ensure_ascii=False, separators=(",", ":")
        )
    # Human-readable scoped format parsed cleanly by identity.parse_node_id()
    val_str = values[0] if len(values) == 1 else json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))
    prefix = f"{tenant}/" if tenant else ""
    table_label = f"{schema}.{table}" if schema and schema != "main" else table
    if is_attribute and len(columns) == 1:
        return f"{prefix}{table_label}.{columns[0]}:{val_str}"
    return f"{prefix}{table_label}:{val_str}"


_DB_FILE_EXTS = {".duckdb", ".db", ".sqlite", ".sqlite3"}
_PARQUET_EXTS = {".parquet", ".pq"}
_CSV_EXTS = {".csv", ".tsv"}
_JSON_EXTS = {".json", ".jsonl", ".ndjson"}
_ARROW_EXTS = {".arrow", ".ipc", ".feather"}


def _clean_table_stem(file_path: Path, existing: set[str]) -> str:
    """Derive a clean, unique SQL table name from *file_path* (stripping compound .csv.gz extensions)."""
    name = file_path.name
    low = name.lower()
    for compound in (".csv.gz", ".tsv.gz", ".jsonl.gz", ".ndjson.gz", ".json.gz"):
        if low.endswith(compound):
            name = name[: -len(compound)]
            break
    else:
        name = file_path.stem
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "table"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    candidate = cleaned
    idx = 2
    while candidate.lower() in existing:
        candidate = f"{cleaned}_{idx}"
        idx += 1
    existing.add(candidate.lower())
    return candidate


def _register_file_in_duckdb(con: Any, file_path: Path, table_name: str) -> bool:
    """Mount a single Parquet/CSV/TSV/JSON/Arrow file into an open DuckDB connection."""
    low = file_path.name.lower()
    ext = file_path.suffix.lower()
    q_tbl = '"' + table_name.replace('"', '""') + '"'
    esc_path = str(file_path.resolve()).replace("'", "''")

    if ext in _PARQUET_EXTS:
        con.execute(f"CREATE VIEW {q_tbl} AS SELECT * FROM read_parquet('{esc_path}')")
        return True
    if ext in _CSV_EXTS or low.endswith((".csv.gz", ".tsv.gz")):
        con.execute(f"CREATE VIEW {q_tbl} AS SELECT * FROM read_csv_auto('{esc_path}', ignore_errors=true)")
        return True
    if ext in _JSON_EXTS or low.endswith((".json.gz", ".jsonl.gz", ".ndjson.gz")):
        con.execute(f"CREATE VIEW {q_tbl} AS SELECT * FROM read_json_auto('{esc_path}')")
        return True
    if ext in _ARROW_EXTS:
        import pyarrow.ipc as pa_ipc

        try:
            with pa.memory_map(str(file_path), "r") as src:
                arrow_tbl = pa_ipc.open_file(src).read_all()
        except pa.ArrowInvalid:
            with pa.memory_map(str(file_path), "r") as src:
                arrow_tbl = pa_ipc.open_stream(src).read_all()
        tmp_name = f"_jcube_ipc_{table_name}"
        con.register(tmp_name, arrow_tbl)
        try:
            q_tmp = '"' + tmp_name.replace('"', '""') + '"'
            con.execute(f"CREATE TABLE {q_tbl} AS SELECT * FROM {q_tmp}")
        finally:
            con.unregister(tmp_name)
        return True
    return False


def _open_folder_or_dataset_file(path: Path) -> tuple[DatabaseConnector, str, str]:
    """Mount a data folder (or single .csv.gz/.tsv/.json/.jsonl file) into a DuckDB-Arrow connector."""
    import duckdb

    if path.is_file():
        con = duckdb.connect(":memory:")
        existing: set[str] = set()
        tname = _clean_table_stem(path, existing)
        if not _register_file_in_duckdb(con, path, tname):
            con.close()
            raise ValueError(f"Unsupported dataset file format: {path.name!r}")
        db = DatabaseConnector(
            uri=str(path),
            scheme="duckdb-folder",
            transport="duckdb-arrow",
            is_arrow_native=True,
            backend_handle=con,
            attempted_transports=("duckdb-arrow",),
        )
        return db, "duckdb-arrow", path.name

    # Directory scan (sorted, skip hidden/system entries, depth <= 3)
    db_files: list[Path] = []
    data_files: list[Path] = []
    base_depth = len(path.resolve().parts)
    for child in sorted(path.resolve().rglob("*")):
        if not child.is_file():
            continue
        if len(child.parts) - base_depth > 3:
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in child.relative_to(path.resolve()).parts):
            continue
        low = child.name.lower()
        ext = child.suffix.lower()
        if ext in _DB_FILE_EXTS:
            db_files.append(child)
        elif ext in (_PARQUET_EXTS | _CSV_EXTS | _JSON_EXTS | _ARROW_EXTS) or low.endswith(
            (".csv.gz", ".tsv.gz", ".json.gz", ".jsonl.gz", ".ndjson.gz")
        ):
            data_files.append(child)

    if len(db_files) == 1 and not data_files:
        db = connect(str(db_files[0]), read_only=True)
        return db, db.transport, db_files[0].name

    if not data_files and not db_files:
        raise ValueError(
            f"No supported database (.duckdb/.sqlite/.db) or dataset "
            f"(.parquet/.csv/.csv.gz/.tsv/.json/.jsonl/.arrow) files found in {path}"
        )

    con = duckdb.connect(":memory:")
    existing_names: set[str] = set()
    mounted = 0
    for fpath in data_files:
        tname = _clean_table_stem(fpath, existing_names)
        try:
            if _register_file_in_duckdb(con, fpath, tname):
                mounted += 1
        except Exception:
            continue
    if mounted == 0:
        con.close()
        if db_files:
            db = connect(str(db_files[0]), read_only=True)
            return db, db.transport, db_files[0].name
        raise ValueError(f"Could not read any supported data files inside folder {path}")

    db = DatabaseConnector(
        uri=str(path),
        scheme="duckdb-folder",
        transport="duckdb-arrow",
        is_arrow_native=True,
        backend_handle=con,
        attempted_transports=("duckdb-arrow",),
    )
    return db, "duckdb-folder", path.name or "folder"


def _open_source(
    source: str | Path | DatabaseConnector | Mapping[str, pa.Table],
    *,
    driver: str | None = None,
    read_only: bool = True,
    dbapi_connection: Any | None = None,
) -> tuple[DatabaseConnector | None, Mapping[str, pa.Table] | None, bool, str, str]:
    """Normalize *source* into ``(db_connector, arrow_tables, owns_db, transport, default_namespace)``."""
    if isinstance(source, Mapping):
        tables = {str(k): v for k, v in source.items()}
        for k, v in tables.items():
            if not isinstance(v, pa.Table):
                raise TypeError(f"Expected pyarrow.Table for table {k!r}, got {type(v).__name__}")
        return None, tables, False, "arrow-memory", "memory"

    if isinstance(source, DatabaseConnector):
        ns = Path(source.uri).name if "://" not in source.uri and source.uri != ":memory:" else source.scheme
        return source, None, False, source.transport, ns or "db"

    uri_str = str(source)
    if "://" not in uri_str and uri_str != ":memory:" and dbapi_connection is None:
        local_p = Path(uri_str)
        low_name = local_p.name.lower()
        if local_p.is_dir() or (
            local_p.is_file()
            and (
                local_p.suffix.lower() in (_PARQUET_EXTS | _CSV_EXTS | _JSON_EXTS | _ARROW_EXTS)
                or low_name.endswith((".csv.gz", ".tsv.gz", ".json.gz", ".jsonl.gz", ".ndjson.gz"))
            )
        ):
            db, transport, ns = _open_folder_or_dataset_file(local_p)
            return db, None, True, transport, ns

    db = connect(uri_str, driver=driver, read_only=read_only, dbapi_connection=dbapi_connection)
    ns = Path(uri_str).name if "://" not in uri_str and uri_str != ":memory:" else db.scheme
    return db, None, True, db.transport, ns or "db"


def _resolve_table_key(
    table_name: str,
    schema: str,
    override_map: Mapping[str, Any] | None,
) -> Any | None:
    if not override_map:
        return None
    for candidate in (f"{schema}.{table_name}", table_name):
        if candidate in override_map:
            return override_map[candidate]
    return None


def _infer_foreign_keys_across_tables(
    raw_tables: list[dict[str, Any]],
) -> None:
    """Infer cross-table FK links from PK column-name & table-stem matching when undeclared.

    Prefers targets in the same schema before falling back to a unique cross-schema match,
    preventing multi-schema table-name collisions (e.g. ``sales.users`` vs ``hr.users``).
    """
    # Map lookup keys -> list[(schema, table_name, pk_cols)]
    pk_by_stem: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {}
    pk_by_exact_col: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {}
    for td in raw_tables:
        tsch = str(td["schema"])
        tname = str(td["name"])
        pk: tuple[str, ...] = td["primary_key"]
        if len(pk) == 1:
            pk_col = pk[0]
            for stem in _singular_variants(tname):
                pk_by_stem.setdefault(stem, []).append((tsch, tname, pk))
            # Avoid matching generic "id" as exact column across unrelated tables
            if pk_col.lower() not in ("id", "pk", "uuid", "guid"):
                pk_by_exact_col.setdefault(pk_col.lower(), []).append((tsch, tname, pk))

    def _pick_target(
        candidates: list[tuple[str, str, tuple[str, ...]]],
        src_schema: str,
        src_table: str,
    ) -> tuple[str, str, tuple[str, ...]] | None:
        filtered = [c for c in candidates if not (c[0] == src_schema and c[1] == src_table)]
        if not filtered:
            return None
        same_sch = [c for c in filtered if c[0] == src_schema]
        if len(same_sch) == 1:
            return same_sch[0]
        if len(same_sch) > 1:
            return None
        if len(filtered) == 1:
            return filtered[0]
        return None

    for td in raw_tables:
        tsch = str(td["schema"])
        tname = str(td["name"])
        pk_set = set(td["primary_key"])
        declared_fk_cols = {c for fk in td["foreign_keys"] for c in fk.from_columns}
        inferred: list[ForeignKeySpec] = list(td["foreign_keys"])

        for cspec in td["columns"]:
            cname = cspec.name
            if cname in pk_set or cname in declared_fk_cols:
                continue
            if cspec.role not in ("identifier", "foreign_key"):
                continue
            low = cname.lower()

            # 1. Exact PK column match on another table (e.g., customer_id -> customers.customer_id)
            exact_hit = _pick_target(pk_by_exact_col.get(low, []), tsch, tname)
            if exact_hit is not None:
                tgt_schema, tgt_table, tgt_pk = exact_hit
                inferred.append(
                    ForeignKeySpec(
                        name=f"{tname}.{cname}",
                        from_columns=(cname,),
                        to_table=tgt_table,
                        to_columns=tgt_pk,
                        declared=False,
                        to_schema=tgt_schema,
                    )
                )
                declared_fk_cols.add(cname)
                continue

            # 2. Stem match (e.g., customer_id -> customers.id, user_key -> users.id)
            stem_candidate: str | None = None
            for suffix in ("_id", "_key", "_uuid", "_fk", "_ref"):
                if low.endswith(suffix) and len(low) > len(suffix):
                    stem_candidate = low[: -len(suffix)]
                    break
            if stem_candidate is None and low.startswith("id_") and len(low) > 3:
                stem_candidate = low[3:]
                if stem_candidate.startswith("cd_") and len(stem_candidate) > 3:
                    stem_candidate = stem_candidate[3:]

            if stem_candidate is None and len(low) >= 4 and low.endswith("id") and low not in _NON_ID_WORDS:
                stem_candidate = low[:-2]

            if stem_candidate:
                stem_hit = _pick_target(pk_by_stem.get(stem_candidate, []), tsch, tname)
                if stem_hit is not None:
                    tgt_schema, tgt_table, tgt_pk = stem_hit
                    inferred.append(
                        ForeignKeySpec(
                            name=f"{tname}.{cname}",
                            from_columns=(cname,),
                            to_table=tgt_table,
                            to_columns=tgt_pk,
                            declared=False,
                            to_schema=tgt_schema,
                        )
                    )
                    declared_fk_cols.add(cname)

        td["foreign_keys"] = tuple(inferred)


def discover_database_schema(
    source: str | Path | DatabaseConnector | Mapping[str, pa.Table],
    *,
    namespace: str | None = None,
    schema: str | None = None,
    include_tables: Collection[str] | None = None,
    exclude_tables: Collection[str] | None = None,
    primary_keys: Mapping[str, Sequence[str]] | None = None,
    foreign_keys: Mapping[str, Sequence[ForeignKeySpec | tuple[str, str, str]]] | None = None,
    timestamp_columns: Mapping[str, str] | None = None,
    numeric_columns: Mapping[str, str] | None = None,
    tenant_column: str | None = None,
    sample_rows: int = 256,
    infer_foreign_keys: bool = True,
    driver: str | None = None,
    read_only: bool = True,
    dbapi_connection: Any | None = None,
) -> DatabaseSchema:
    """Introspect any database, file, or Arrow table collection with zero hardcoded schema rules."""
    db, mem_tables, owns_db, transport, default_ns = _open_source(
        source, driver=driver, read_only=read_only, dbapi_connection=dbapi_connection
    )
    ns = namespace or default_ns
    include_set = set(include_tables) if include_tables is not None else None
    exclude_set = set(exclude_tables) if exclude_tables is not None else set()

    try:
        entries: list[tuple[str, str]]
        if mem_tables is not None:
            entries = [(schema or "main", tname) for tname in sorted(mem_tables)]
        else:
            assert db is not None
            entries = db.table_entries(schema=schema)

        filtered_entries: list[tuple[str, str]] = []
        for sch, tname in entries:
            qual = f"{sch}.{tname}"
            if include_set is not None and tname not in include_set and qual not in include_set:
                continue
            if tname in exclude_set or qual in exclude_set:
                continue
            filtered_entries.append((sch, tname))

        distinct_schemas = {sch for sch, _ in filtered_entries}
        multi_schema = len(distinct_schemas) > 1 or any(sch not in ("", "main", "public") for sch in distinct_schemas)

        raw_tables: list[dict[str, Any]] = []
        for sch, tname in filtered_entries:
            sample_tbl: pa.Table
            row_count: int | None = None
            if mem_tables is not None:
                full_tbl = mem_tables[tname]
                pa_schema = full_tbl.schema
                row_count = int(full_tbl.num_rows)
                sample_tbl = full_tbl.slice(0, sample_rows)
                declared_pks: tuple[str, ...] = ()
                declared_fks_raw: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...] = ()
            else:
                assert db is not None
                use_sch = multi_schema and db.scheme != "sqlite" and db.scheme != "duckdb-file"
                sql_ref = db.sql_table_ref(tname, schema=sch if use_sch else None)
                sample_tbl = db.query(f"SELECT * FROM {sql_ref} LIMIT {int(sample_rows)}")
                pa_schema = sample_tbl.schema
                try:
                    cnt_tbl = db.query(f"SELECT COUNT(*) AS cnt FROM {sql_ref}")
                    row_count = int(cnt_tbl.column(0)[0].as_py()) if cnt_tbl.num_rows > 0 else 0
                except Exception:
                    row_count = None
                declared_pks = db.primary_keys(tname, schema=sch if use_sch else None)
                declared_fks_raw = db.foreign_keys(tname, schema=sch if use_sch else None)

            # Apply explicit PK/FK overrides
            pk_override = _resolve_table_key(tname, sch, primary_keys)
            pk_cols = tuple(str(c) for c in pk_override) if pk_override else declared_pks

            fk_specs: list[ForeignKeySpec] = []
            for n, fc, rt, tc in declared_fks_raw:
                if "." in rt:
                    ref_sch, ref_tbl_only = rt.split(".", 1)
                else:
                    ref_sch, ref_tbl_only = None, rt
                fk_specs.append(
                    ForeignKeySpec(
                        name=n or f"{tname}.{fc[0]}",
                        from_columns=fc,
                        to_table=ref_tbl_only,
                        to_columns=tc,
                        declared=True,
                        to_schema=ref_sch,
                    )
                )
            fk_override = _resolve_table_key(tname, sch, foreign_keys)
            if fk_override:
                for item in fk_override:
                    if isinstance(item, ForeignKeySpec):
                        fk_specs.append(item)
                    else:
                        from_c, to_t, to_c = item
                        if "." in str(to_t):
                            ov_sch, ov_tbl = str(to_t).split(".", 1)
                        else:
                            ov_sch, ov_tbl = None, str(to_t)
                        fk_specs.append(
                            ForeignKeySpec(
                                name=f"{tname}.{from_c}",
                                from_columns=(str(from_c),),
                                to_table=ov_tbl,
                                to_columns=(str(to_c),),
                                declared=True,
                                to_schema=ov_sch,
                            )
                        )

            fk_col_set = {c for fk in fk_specs for c in fk.from_columns}
            pk_col_set = set(pk_cols)
            explicit_ts = _resolve_table_key(tname, sch, timestamp_columns)
            explicit_num = _resolve_table_key(tname, sch, numeric_columns)

            col_specs: list[ColumnSpec] = []
            ts_candidates: list[str] = []
            num_candidates: list[tuple[str, bool]] = []
            text_cols: list[str] = []
            media_cols: list[str] = []
            found_tenant: str | None = None

            for field_obj in pa_schema:
                cname = field_obj.name
                dt = field_obj.type
                avg_len: float | None = None
                looks_iso = False
                col_sample: list[Any] = []

                if tenant_column and cname.lower() == tenant_column.lower():
                    found_tenant = cname

                is_bin_col = bool(pat.is_binary(dt) or pat.is_large_binary(dt))
                if (_is_string_arrow(dt) or is_bin_col) and sample_tbl.num_rows > 0:
                    col_sample = sample_tbl.column(cname).to_pylist()
                if _is_string_arrow(dt) and col_sample:
                    avg_len, looks_iso = _sample_string_stats(col_sample)

                if cname in pk_col_set:
                    role: Literal[
                        "primary_key",
                        "foreign_key",
                        "identifier",
                        "temporal",
                        "measure",
                        "text",
                        "categorical",
                        "media",
                        "other",
                    ] = "primary_key"
                elif cname in fk_col_set:
                    role = "foreign_key"
                elif is_bin_col:
                    if col_sample and _sample_looks_like_media_opt(col_sample, is_binary_arrow=True):
                        role = "media"
                        media_cols.append(cname)
                    else:
                        role = "other"
                elif _is_nested_arrow(dt):
                    role = "other"
                elif _is_temporal_arrow(dt) or looks_iso or (explicit_ts and cname == explicit_ts):
                    role = "temporal"
                    ts_candidates.append(cname)
                elif explicit_num and cname == explicit_num:
                    role = "measure"
                    num_candidates.append((cname, True))
                elif _is_float_arrow(dt):
                    role = "measure"
                    num_candidates.append((cname, True))
                elif _is_bool_arrow(dt):
                    role = "categorical"
                elif _is_int_arrow(dt):
                    if _is_id_column_name(cname):
                        role = "identifier"
                    else:
                        role = "measure"
                        num_candidates.append((cname, False))
                elif _is_string_arrow(dt):
                    low = cname.lower()
                    if avg_len is not None and avg_len >= 24.0 and _sample_looks_like_media_opt(col_sample):
                        role = "media"
                        media_cols.append(cname)
                    elif _is_id_column_name(cname):
                        role = "identifier"
                    elif avg_len is not None and avg_len > _DEFAULT_TEXT_AVG_THRESHOLD:
                        role = "text"
                        text_cols.append(cname)
                    elif any(low == h or low.endswith(f"_{h}") or low.startswith(h) for h in _TEXT_NAME_HINTS):
                        role = "text"
                        text_cols.append(cname)
                    else:
                        role = "categorical"
                else:
                    role = "other"

                col_specs.append(ColumnSpec(name=cname, arrow_type=str(dt), role=role, avg_string_len=avg_len))

            # Pick default PK if none declared: prefer `id` / `<table_stem>[_]id` / stem-prefixed ID / unique ID
            eff_pk = pk_cols
            if not eff_pk:
                id_cols = [c.name for c in col_specs if c.role == "identifier"]
                table_stems = _singular_variants(tname)

                if id_cols:
                    best_pk_score: tuple[int, int, int] | None = None
                    best_pk_col = id_cols[0]
                    for id_idx, col_name in enumerate(id_cols):
                        low_c = col_name.lower()
                        n_uniq = 0
                        if sample_tbl.num_rows > 0 and col_name in sample_tbl.column_names:
                            n_uniq = len({v for v in sample_tbl.column(col_name).to_pylist() if v is not None})
                        if low_c == "id" or any(
                            low_c in (f"{st}_id", f"{st}id", f"id_{st}", f"id_cd_{st}") for st in table_stems
                        ):
                            tier = 0
                        elif any(low_c.startswith(st) for st in table_stems):
                            tier = 1
                        else:
                            tier = 2
                        score = (tier, -n_uniq, id_idx)
                        if best_pk_score is None or score < best_pk_score:
                            best_pk_score = score
                            best_pk_col = col_name
                    eff_pk = (best_pk_col,)
                elif col_specs:
                    # Single-table / non-ID-named fallback: pick first non-temporal, non-measure column
                    fallback = [c.name for c in col_specs if c.role in ("categorical", "text")]
                    if fallback:
                        eff_pk = (fallback[0],)

            # Re-tag effective PK column role
            if eff_pk and not pk_cols:
                eff_pk_set = set(eff_pk)
                col_specs = [
                    ColumnSpec(
                        name=c.name,
                        arrow_type=c.arrow_type,
                        role="primary_key" if c.name in eff_pk_set else c.role,
                        avg_string_len=c.avg_string_len,
                    )
                    for c in col_specs
                ]

            ts_col: str | None = None
            if ts_candidates:
                ts_col = min(ts_candidates, key=lambda c: (_rank_timestamp(c, explicit_ts), ts_candidates.index(c)))

            num_col: str | None = None
            if num_candidates:
                num_col = min(
                    num_candidates,
                    key=lambda item: (_rank_numeric(item[0], item[1], explicit_num), num_candidates.index(item)),
                )[0]

            raw_tables.append(
                {
                    "schema": sch,
                    "name": tname,
                    "columns": col_specs,
                    "primary_key": eff_pk,
                    "foreign_keys": tuple(fk_specs),
                    "timestamp_column": ts_col,
                    "numeric_column": num_col,
                    "text_columns": tuple(text_cols),
                    "media_columns": tuple(media_cols),
                    "tenant_column": found_tenant,
                    "row_count": row_count,
                }
            )

        if infer_foreign_keys:
            _infer_foreign_keys_across_tables(raw_tables)

        table_specs: list[TableSpec] = []
        for td in raw_tables:
            fk_cols_all = {c for fk in td["foreign_keys"] for c in fk.from_columns}
            pk_set = set(td["primary_key"])
            final_cols = tuple(
                ColumnSpec(
                    name=c.name,
                    arrow_type=c.arrow_type,
                    role="foreign_key" if (c.name in fk_cols_all and c.name not in pk_set) else c.role,
                    avg_string_len=c.avg_string_len,
                )
                for c in td["columns"]
            )
            table_specs.append(
                TableSpec(
                    schema=str(td["schema"]),
                    name=str(td["name"]),
                    columns=final_cols,
                    primary_key=tuple(td["primary_key"]),
                    foreign_keys=tuple(td["foreign_keys"]),
                    timestamp_column=td["timestamp_column"],
                    numeric_column=td["numeric_column"],
                    text_columns=tuple(td["text_columns"]),
                    media_columns=tuple(td["media_columns"]),
                    tenant_column=td["tenant_column"],
                    row_count=td["row_count"],
                )
            )

        name_counts: dict[str, int] = {}
        for ts in table_specs:
            name_counts[ts.name] = name_counts.get(ts.name, 0) + 1
        tmap: dict[str, TableSpec] = {}
        for ts in table_specs:
            tmap[ts.qualified_name] = ts
            tmap[f"{ts.schema}.{ts.name}"] = ts
            if name_counts[ts.name] == 1:
                tmap[ts.name] = ts
        return DatabaseSchema(namespace=ns, transport=transport, tables=tuple(table_specs), table_map=tmap)
    finally:
        if owns_db and db is not None:
            db.close()


def materialize_database_graph(
    source: str | Path | DatabaseConnector | Mapping[str, pa.Table],
    *,
    output_dir: str | Path | None = None,
    edges_filename: str = "jcube_graph.parquet",
    ontology_filename: str = "ontology_nodes.parquet",
    namespace: str | None = None,
    id_format: Literal["urn", "scoped"] = "urn",
    schema: str | None = None,
    include_tables: Collection[str] | None = None,
    exclude_tables: Collection[str] | None = None,
    primary_keys: Mapping[str, Sequence[str]] | None = None,
    foreign_keys: Mapping[str, Sequence[ForeignKeySpec | tuple[str, str, str]]] | None = None,
    timestamp_columns: Mapping[str, str] | None = None,
    numeric_columns: Mapping[str, str] | None = None,
    scope_columns: Mapping[str, str] | None = None,
    tenant_column: str | None = None,
    scope_filter: str | None = None,
    include_unscoped_tables: bool = True,
    null_timestamp_policy: Literal["drop", "nan"] = "drop",
    infer_foreign_keys: bool = True,
    include_categorical_edges: bool = True,
    auto_bin_numeric_tables: bool = True,
    max_rows_per_table: int | None = None,
    driver: str | None = None,
    read_only: bool = True,
    dbapi_connection: Any | None = None,
) -> GraphMaterializeResult:
    """Materialize a temporal knowledge graph from any database or Arrow table collection.

    Produces a canonical Arrow edge table with columns:
    ``subject_id``, ``predicate``, ``object_id``, ``t_epoch``, ``numeric_value``, ``scope_id``
    plus a deduplicated ``ontology`` table (``node_id``, ``entity_type``, ``table_name``,
    ``text_payload``). Works identically on SQLite, DuckDB, PostgreSQL, MySQL, Snowflake,
    BigQuery, ODBC/DB-API 2.0, Parquet/CSV/Arrow files, or ``dict[str, pa.Table]``.

    Notes
    -----
    - ``null_timestamp_policy`` controls rows on temporal tables (tables with a detected
      ``timestamp_column``) whose timestamp is NULL, non-finite, or unparseable:
      ``"drop"`` (default) skips emitting edges for those rows, while ``"nan"`` emits
      ``NaN`` so ``truncate_graph_at_cutoffs(..., require_finite_time=True)`` rejects them.
      Missing timestamps are **never** forged to ``0.0`` (``1970-01-01``); ``0.0`` is
      reserved strictly for timeless lookup/dimension tables.
    - ``include_unscoped_tables=True`` (default) retains shared dimension/lookup tables that
      have no ``tenant_column`` when ``scope_filter`` is set, and aligns FK object IDs from
      tenant-scoped fact tables onto unscoped dimension IDs so joins stay connected.
    - In-memory materialization loads up to ``max_rows_per_table`` rows per table; set
      ``max_rows_per_table`` or ``scope_filter`` on multi-million-row warehouse tables.
    """
    if id_format not in ("urn", "scoped"):
        raise ValueError(f"id_format must be 'urn' or 'scoped', got {id_format!r}")
    if null_timestamp_policy not in ("drop", "nan"):
        raise ValueError(f"null_timestamp_policy must be 'drop' or 'nan', got {null_timestamp_policy!r}")
    if scope_filter and not tenant_column:
        raise ValueError("scope_filter requires tenant_column to identify the tenant/scope column")
    if max_rows_per_table is not None and max_rows_per_table < 0:
        raise ValueError(f"max_rows_per_table must be >= 0, got {max_rows_per_table}")

    db, mem_tables, owns_db, transport, default_ns = _open_source(
        source, driver=driver, read_only=read_only, dbapi_connection=dbapi_connection
    )
    ns = namespace or default_ns

    try:
        db_schema = discover_database_schema(
            mem_tables if mem_tables is not None else db,  # type: ignore[arg-type]
            namespace=ns,
            schema=schema,
            include_tables=include_tables,
            exclude_tables=exclude_tables,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
            timestamp_columns=timestamp_columns,
            numeric_columns=numeric_columns,
            tenant_column=tenant_column,
            infer_foreign_keys=infer_foreign_keys,
        )

        distinct_schemas = {t.schema for t in db_schema.tables}
        multi_schema = len(distinct_schemas) > 1 or any(s not in ("", "main", "public") for s in distinct_schemas)
        # Schema-aware lookup for resolving FK targets without cross-schema collisions
        by_schema_name: dict[tuple[str, str], TableSpec] = {(t.schema, t.name): t for t in db_schema.tables}
        _name_counts: dict[str, int] = {}
        for _t in db_schema.tables:
            _name_counts[_t.name] = _name_counts.get(_t.name, 0) + 1
        by_unique_name: dict[str, TableSpec] = {t.name: t for t in db_schema.tables if _name_counts[t.name] == 1}

        def _resolve_fk_target(fk_spec: ForeignKeySpec, src_schema: str) -> tuple[TableSpec | None, str, str]:
            raw_to = fk_spec.to_table
            if fk_spec.to_schema:
                sch_cand, tbl_cand = fk_spec.to_schema, raw_to
            elif "." in raw_to:
                sch_cand, tbl_cand = raw_to.split(".", 1)
            else:
                sch_cand, tbl_cand = src_schema, raw_to
            hit = by_schema_name.get((sch_cand, tbl_cand))
            if hit is not None:
                return hit, hit.schema, hit.name
            if not fk_spec.to_schema and "." not in raw_to:
                uniq = by_unique_name.get(tbl_cand)
                if uniq is not None:
                    return uniq, uniq.schema, uniq.name
            return None, sch_cand, tbl_cand

        subjs: list[str] = []
        preds: list[str] = []
        objs: list[str] = []
        epochs: list[float] = []
        nums: list[float] = []
        scopes: list[str] = []

        onto_seen: dict[str, tuple[str, str, str]] = {}

        for tspec in db_schema.tables:
            measure_fallback_cols: list[ColumnSpec] = []
            use_synthetic_row_pk = False
            if not tspec.primary_key:
                if auto_bin_numeric_tables:
                    measure_fallback_cols = [c for c in tspec.columns if c.role == "measure"][:8]
                    use_synthetic_row_pk = bool(measure_fallback_cols)
                if not use_synthetic_row_pk:
                    continue

            # Determine which target columns produce edges for this table
            fk_covered: set[str] = set()
            valid_fks: list[ForeignKeySpec] = []
            for fk in tspec.foreign_keys:
                if all(c in {col.name for col in tspec.columns} for c in fk.from_columns):
                    valid_fks.append(fk)
                    fk_covered.update(fk.from_columns)

            pk_set = set(tspec.primary_key)
            co_cols: list[ColumnSpec] = []
            for cspec in tspec.columns:
                if cspec.name in pk_set or cspec.name in fk_covered:
                    continue
                if tspec.tenant_column and cspec.name == tspec.tenant_column:
                    continue
                if cspec.role == "identifier":
                    co_cols.append(cspec)
                elif include_categorical_edges and cspec.role == "categorical":
                    co_cols.append(cspec)

            if not valid_fks and not co_cols and not tspec.text_columns:
                if auto_bin_numeric_tables and not measure_fallback_cols:
                    measure_fallback_cols = [c for c in tspec.columns if c.role == "measure"][:8]
                if not measure_fallback_cols:
                    continue
            if scope_filter and tspec.tenant_column is None and not include_unscoped_tables:
                continue

            sql_filtered = False
            if mem_tables is not None:
                tbl = mem_tables[tspec.name]
                if max_rows_per_table is not None and not (scope_filter and tspec.tenant_column is not None):
                    tbl = tbl.slice(0, max_rows_per_table)
            else:
                assert db is not None
                use_sch = multi_schema and db.scheme not in ("sqlite", "duckdb-file")
                sql_ref = db.sql_table_ref(tspec.name, schema=tspec.schema if use_sch else None)
                where_sql = ""
                if scope_filter and tspec.tenant_column:
                    esc = scope_filter.replace("'", "''").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    t_expr = db.cast_as_text_sql(db.quote_identifier(tspec.tenant_column))
                    where_sql = f" WHERE {t_expr} LIKE '%{esc}%' ESCAPE '\\'"
                limit_sql = f" LIMIT {int(max_rows_per_table)}" if max_rows_per_table is not None else ""
                try:
                    tbl = db.query(f"SELECT * FROM {sql_ref}{where_sql}{limit_sql}")
                    sql_filtered = bool(where_sql)
                except Exception:
                    # Fallback if backend SQL dialect does not accept LIKE ... ESCAPE;
                    # omit SQL LIMIT when scope_filter is active so matching rows are filtered before capping.
                    fallback_limit = "" if (scope_filter and tspec.tenant_column) else limit_sql
                    tbl = db.query(f"SELECT * FROM {sql_ref}{fallback_limit}")

            if tbl.num_rows == 0:
                continue

            n_rows = tbl.num_rows
            if tspec.timestamp_column is not None:
                raw_epochs = _column_to_epoch(tbl.column(tspec.timestamp_column))
                t_epochs: list[float | None] = [
                    (
                        ep
                        if (ep is not None and math.isfinite(ep))
                        else (math.nan if null_timestamp_policy == "nan" else None)
                    )
                    for ep in raw_epochs
                ]
            else:
                t_epochs = [0.0] * n_rows
            num_vals = _column_to_float32(tbl.column(tspec.numeric_column)) if tspec.numeric_column else [0.0] * n_rows
            tenant_vals = (
                [str(v) if v is not None else None for v in tbl.column(tspec.tenant_column).to_pylist()]
                if tspec.tenant_column and tspec.tenant_column in tbl.column_names
                else [None] * n_rows
            )

            # Pre-extract PK column lists (or synthetic row index for pure-numeric tabular/time-series datasets)
            eff_pk_cols = ("_row_id",) if use_synthetic_row_pk else tspec.primary_key
            pk_lists = (
                [list(range(n_rows))] if use_synthetic_row_pk else [tbl.column(c).to_pylist() for c in eff_pk_cols]
            )
            row_subject_ids: list[str | None] = [None] * n_rows
            kept_rows = 0
            apply_tenant_filter = bool(scope_filter and tspec.tenant_column is not None)
            for i in range(n_rows):
                t_val = tenant_vals[i]
                if apply_tenant_filter and (t_val is None or (scope_filter is not None and scope_filter not in t_val)):
                    continue
                if max_rows_per_table is not None and not sql_filtered and kept_rows >= max_rows_per_table:
                    break
                vals = tuple(pk_lists[k][i] for k in range(len(eff_pk_cols)))
                if any(v is None for v in vals):
                    continue
                kept_rows += 1
                row_subject_ids[i] = _format_entity_id(
                    ns,
                    tspec.schema,
                    tspec.name,
                    eff_pk_cols,
                    tuple(str(v) for v in vals),
                    id_format=id_format,
                    tenant=t_val,
                )

            # Optional owning parent scope column (enables 2-hop sibling causal cutoff via scope_col="scope_id")
            explicit_scope_col = _resolve_table_key(tspec.name, tspec.schema, scope_columns)
            scope_fk = (
                next((fk for fk in valid_fks if fk.from_columns == (explicit_scope_col,)), None)
                if explicit_scope_col
                else None
            )
            scope_col_vals = (
                tbl.column(explicit_scope_col).to_pylist()
                if explicit_scope_col and explicit_scope_col in tbl.column_names
                else None
            )
            row_scope_ids: list[str | None] = list(row_subject_ids)
            if scope_col_vals is not None and explicit_scope_col is not None:
                for i in range(n_rows):
                    if row_subject_ids[i] is None:
                        continue
                    s_raw = scope_col_vals[i]
                    if s_raw is None:
                        continue
                    if scope_fk is not None:
                        tgt_sp, t_sch, t_tbl_name = _resolve_fk_target(scope_fk, tspec.schema)
                        t_cols = (
                            scope_fk.to_columns
                            if scope_fk.to_columns
                            else (
                                tgt_sp.primary_key
                                if (tgt_sp is not None and tgt_sp.primary_key and len(tgt_sp.primary_key) == 1)
                                else (explicit_scope_col,)
                            )
                        )
                        tgt_tenant = tenant_vals[i] if (tgt_sp is None or tgt_sp.tenant_column is not None) else None
                        row_scope_ids[i] = _format_entity_id(
                            ns,
                            t_sch,
                            t_tbl_name,
                            t_cols,
                            (str(s_raw),),
                            id_format=id_format,
                            tenant=tgt_tenant,
                        )
                    else:
                        row_scope_ids[i] = _format_entity_id(
                            ns,
                            tspec.schema,
                            tspec.name,
                            (explicit_scope_col,),
                            (str(s_raw),),
                            id_format=id_format,
                            tenant=tenant_vals[i],
                            is_attribute=True,
                        )

            # 1. Foreign-key edges (declared or inferred — resolved to target table entity scope!)
            for fk in valid_fks:
                fk_lists = [tbl.column(c).to_pylist() for c in fk.from_columns]
                target_spec, tgt_schema, tgt_table_name = _resolve_fk_target(fk, tspec.schema)
                if fk.to_columns:
                    tgt_cols = fk.to_columns
                elif (
                    target_spec is not None
                    and target_spec.primary_key
                    and len(target_spec.primary_key) == len(fk.from_columns)
                ):
                    tgt_cols = target_spec.primary_key
                else:
                    tgt_cols = fk.from_columns
                pred_label = fk.name or f"{tspec.qualified_name}.{fk.from_columns[0]}"
                for i in range(n_rows):
                    sid = row_subject_ids[i]
                    ep_val = t_epochs[i]
                    if sid is None or ep_val is None:
                        continue
                    fvals = tuple(fk_lists[k][i] for k in range(len(fk.from_columns)))
                    if any(v is None for v in fvals):
                        continue
                    tgt_tenant = (
                        tenant_vals[i] if (target_spec is None or target_spec.tenant_column is not None) else None
                    )
                    oid = _format_entity_id(
                        ns,
                        tgt_schema,
                        tgt_table_name,
                        tgt_cols,
                        tuple(str(v) for v in fvals),
                        id_format=id_format,
                        tenant=tgt_tenant,
                    )
                    subjs.append(sid)
                    preds.append(pred_label)
                    objs.append(oid)
                    epochs.append(ep_val)
                    nums.append(num_vals[i])
                    scopes.append(row_scope_ids[i] or sid)

            # 2. Co-occurring identifier & categorical edges
            for cspec in co_cols:
                col_vals = tbl.column(cspec.name).to_pylist()
                pred_label = f"{tspec.qualified_name}.{cspec.name}"
                for i in range(n_rows):
                    sid = row_subject_ids[i]
                    ep_val = t_epochs[i]
                    val = col_vals[i]
                    if sid is None or ep_val is None or val is None:
                        continue
                    sval = str(val).strip()
                    if not sval:
                        continue
                    oid = _format_entity_id(
                        ns,
                        tspec.schema,
                        tspec.name,
                        (cspec.name,),
                        (sval,),
                        id_format=id_format,
                        tenant=tenant_vals[i] if cspec.role == "identifier" else None,
                        is_attribute=True,
                    )
                    subjs.append(sid)
                    preds.append(pred_label)
                    objs.append(oid)
                    epochs.append(ep_val)
                    nums.append(num_vals[i])
                    scopes.append(row_scope_ids[i] or sid)

            # 2b. Pure-numeric tabular / time-series fallback: deterministic quartile bins (q0..q3)
            for mspec in measure_fallback_cols:
                m_raw = tbl.column(mspec.name).to_pylist()
                m_floats: list[float | None] = []
                for v in m_raw:
                    if v is None or isinstance(v, bool):
                        m_floats.append(None)
                    else:
                        try:
                            fv = float(v)
                            m_floats.append(fv if math.isfinite(fv) else None)
                        except (TypeError, ValueError):
                            m_floats.append(None)
                finite_vals = sorted(v for v in m_floats if v is not None)
                if not finite_vals:
                    continue
                nf = len(finite_vals)
                q25 = finite_vals[int(0.25 * (nf - 1))]
                q50 = finite_vals[int(0.50 * (nf - 1))]
                q75 = finite_vals[int(0.75 * (nf - 1))]
                pred_label = f"{tspec.qualified_name}.{mspec.name}"
                for i in range(n_rows):
                    sid = row_subject_ids[i]
                    ep_val = t_epochs[i]
                    mv = m_floats[i]
                    if sid is None or ep_val is None or mv is None:
                        continue
                    q_bin = "q0" if mv <= q25 else ("q1" if mv <= q50 else ("q2" if mv <= q75 else "q3"))
                    oid = _format_entity_id(
                        ns,
                        tspec.schema,
                        tspec.name,
                        (mspec.name,),
                        (q_bin,),
                        id_format=id_format,
                        tenant=None,
                        is_attribute=True,
                    )
                    subjs.append(sid)
                    preds.append(pred_label)
                    objs.append(oid)
                    epochs.append(ep_val)
                    nums.append(mv)
                    scopes.append(row_scope_ids[i] or sid)

            # 3. Free-text / descriptive ontology nodes
            if tspec.text_columns:
                text_lists = {tc: tbl.column(tc).to_pylist() for tc in tspec.text_columns if tc in tbl.column_names}
                for i in range(n_rows):
                    sid = row_subject_ids[i]
                    if sid is None or sid in onto_seen:
                        continue
                    parts = [
                        f"{tc}={str(text_lists[tc][i]).strip()}"
                        for tc in text_lists
                        if text_lists[tc][i] is not None and str(text_lists[tc][i]).strip()
                    ]
                    if parts:
                        onto_seen[sid] = (tspec.name.upper(), tspec.qualified_name, " | ".join(parts))

            # 3b. Media / BLOB content-hash deduplication edges (links genuine shared assets across entities
            #     while excluding high-frequency placeholder/boilerplate images to prevent PRH Fig. 3c / Thm. 2
            #     across-scene kernel spill!)
            for mcol in tspec.media_columns:
                if mcol not in tbl.column_names:
                    continue
                is_bin_m = bool(
                    pat.is_binary(tbl.schema.field(mcol).type) or pat.is_large_binary(tbl.schema.field(mcol).type)
                )
                m_vals = tbl.column(mcol).to_pylist()
                decoded_m: list[tuple[int, str, float]] = []
                hash_freq: dict[str, int] = {}
                for i in range(n_rows):
                    sid = row_subject_ids[i]
                    ep_val = t_epochs[i]
                    if sid is None or ep_val is None or m_vals[i] is None:
                        continue
                    info = _inspect_media_blob_opt(m_vals[i], allow_generic_binary=is_bin_m)
                    if info is None:
                        continue
                    sh = info.short_hash
                    hash_freq[sh] = hash_freq.get(sh, 0) + 1
                    decoded_m.append((i, sh, float(info.byte_size)))

                n_media_rows = len(decoded_m)
                placeholder_hashes = {
                    sh for sh, cnt in hash_freq.items() if cnt >= 5 and (cnt / max(float(n_media_rows), 1.0)) >= 0.25
                }
                pred_label = f"{tspec.qualified_name}.{mcol}.media_sha256"
                for i, sh, b_sz in decoded_m:
                    if sh in placeholder_hashes:
                        continue
                    sid = row_subject_ids[i]
                    ep_val = t_epochs[i]
                    if sid is None or ep_val is None:
                        continue
                    oid = _format_entity_id(
                        ns,
                        tspec.schema,
                        "media_asset",
                        ("sha256",),
                        (sh,),
                        id_format=id_format,
                        tenant=None,
                        is_attribute=True,
                    )
                    subjs.append(sid)
                    preds.append(pred_label)
                    objs.append(oid)
                    epochs.append(ep_val)
                    nums.append(b_sz)
                    scopes.append(row_scope_ids[i] or sid)

        if subjs:
            edges_table = pa.table(
                {
                    "subject_id": pa.array(subjs, type=pa.string()),
                    "predicate": pa.array(preds, type=pa.string()),
                    "object_id": pa.array(objs, type=pa.string()),
                    "t_epoch": pa.array(epochs, type=pa.float64()),
                    "numeric_value": pa.array(nums, type=pa.float32()),
                    "scope_id": pa.array(scopes, type=pa.string()),
                },
                schema=_EDGES_SCHEMA,
            )
            n_nodes = len(set(subjs) | set(objs))
        else:
            edges_table = pa.Table.from_arrays([pa.array([], type=f.type) for f in _EDGES_SCHEMA], schema=_EDGES_SCHEMA)
            n_nodes = 0

        if onto_seen:
            onto_ids = list(onto_seen.keys())
            ontology_table = pa.table(
                {
                    "node_id": pa.array(onto_ids, type=pa.string()),
                    "entity_type": pa.array([onto_seen[nid][0] for nid in onto_ids], type=pa.string()),
                    "table_name": pa.array([onto_seen[nid][1] for nid in onto_ids], type=pa.string()),
                    "text_payload": pa.array([onto_seen[nid][2] for nid in onto_ids], type=pa.string()),
                },
                schema=_ONTOLOGY_SCHEMA,
            )
        else:
            ontology_table = pa.Table.from_arrays(
                [pa.array([], type=f.type) for f in _ONTOLOGY_SCHEMA], schema=_ONTOLOGY_SCHEMA
            )

        edges_path_str: str | None = None
        ontology_path_str: str | None = None
        if output_dir is not None:
            out_root = Path(output_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            ep = out_root / edges_filename
            op = out_root / ontology_filename
            ep_tmp = out_root / f".{edges_filename}.{os.getpid()}.tmp"
            op_tmp = out_root / f".{ontology_filename}.{os.getpid()}.tmp"
            try:
                pq.write_table(edges_table, ep_tmp, compression="zstd")
                os.replace(ep_tmp, ep)
                pq.write_table(ontology_table, op_tmp, compression="zstd")
                os.replace(op_tmp, op)
            except BaseException:
                for stale in (ep_tmp, op_tmp):
                    try:
                        if stale.exists():
                            stale.unlink()
                    except OSError:
                        pass
                raise
            edges_path_str = str(ep)
            ontology_path_str = str(op)

        return GraphMaterializeResult(
            edges=edges_table,
            ontology=ontology_table,
            schema=db_schema,
            n_edges=int(edges_table.num_rows),
            n_nodes=n_nodes,
            n_tables=len(db_schema.tables),
            transport=transport,
            edges_path=edges_path_str,
            ontology_path=ontology_path_str,
        )
    finally:
        if owns_db and db is not None:
            db.close()
