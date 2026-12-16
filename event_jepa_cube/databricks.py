"""Ultracompatible Databricks integration for JCube (TailFlow, HyperTailFlow, Event-JEPA-Cube).

Works seamlessly across **every** Databricks execution surface — inside Databricks Notebooks,
Serverless Compute, Lakeflow Jobs, Spark Declarative Pipelines, Databricks Connect, local
laptops, CI runners, and enterprise ODBC environments — while **always preferring Apache Arrow
native transports first** with automatic fallback down to pure-stdlib REST Arrow IPC and plain
ODBC (Simba Spark ODBC Driver):

Transport Resolution Priority (Arrow-Native First -> Plain ODBC Fallback):
1. ``databricks-spark-arrow`` — Active PySpark / Databricks Connect ``SparkSession``
   (``df.toArrow()`` or Arrow-enabled ``toPandas()`` -> ``pyarrow.Table``).
2. ``adbc-databricks`` — ADBC Databricks / Flight SQL driver (zero-copy Arrow C Data Interface).
3. ``databricks-sql-arrow`` — Official ``databricks-sql-connector`` with Cloud Fetch Arrow
   (``fetchall_arrow()`` / ``fetchmany_arrow()``).
4. ``databricks-sdk-arrow`` — Official ``databricks-sdk`` ``WorkspaceClient`` Statement Execution
   API (``format=ARROW_STREAM``, ``disposition=EXTERNAL_LINKS`` -> native Arrow IPC stream).
5. ``databricks-rest-arrow`` — Zero-dependency pure-stdlib REST client calling
   ``/api/2.0/sql/statements`` with ``ARROW_STREAM`` + ``EXTERNAL_LINKS`` (works with only
   ``pyarrow`` + ``DATABRICKS_HOST`` / ``DATABRICKS_TOKEN`` / ``DATABRICKS_WAREHOUSE_ID``).
6. ``arrow-odbc`` — Arrow batches over Simba Spark ODBC Driver.
7. ``pyodbc`` — Plain ODBC fallback (Simba Spark ODBC Driver -> chunked Arrow batches).

Additional First-Class Databricks Capabilities:
- **Unity Catalog 3-level namespaces** (``catalog.schema.table``) with literal backtick quoting
  (safe for hyphenated catalogs/schemas like `` `my-catalog`.`raw-data`.telemetry ``).
- **Unity Catalog Volumes** (``/Volumes/catalog/schema/volume/...``) model persistence working both
  locally on Databricks compute (POSIX FUSE) and remotely via Files API.
- **Distributed Spark Arrow Scoring** (``score_spark_dataframe`` via ``mapInArrow``) to score
  100M+ row Spark DataFrames across executors with zero-copy Arrow batches.
- **MLflow Unity Catalog ``pyfunc`` Wrapper** (``TailFlowMLflowModel`` & ``log_tailflow_to_mlflow``)
  ready for Databricks Model Serving endpoints.
- **Lakebase (Managed Postgres on Databricks)** via ``connect_lakebase(...)`` (Arrow-first ADBC /
  DuckDB-Postgres -> automatic ODBC fallback with optional OAuth credential generation).
"""

from __future__ import annotations

import configparser
import io
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import parse_qs, unquote, urlparse

import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.types as pat

from .db_connectors import (
    DatabaseConnector,
    TableRef,
    _dbapi_cursor_to_batches,
    _try_import,
    coerce_to_arrow,
    connect,
)

_UC_PART_RE = re.compile(r"^[^`]+$")


def quote_uc_identifier(name: str) -> str:
    """Backtick-quote a 1-, 2-, or 3-level Unity Catalog identifier literally.

    Preserves hyphens and special characters exactly as given (e.g.
    ``my-catalog.raw-data.events`` -> `` `my-catalog`.`raw-data`.`events` ``).
    """
    stripped = name.strip()
    if not stripped:
        raise ValueError("Unity Catalog identifier cannot be empty")
    raw_parts = [p.strip().strip("`") for p in stripped.split(".")]
    if not raw_parts or len(raw_parts) > 3 or any(not p or not _UC_PART_RE.match(p) for p in raw_parts):
        raise ValueError(
            f"Invalid Unity Catalog identifier {name!r}. Expected 'table', 'schema.table', or 'catalog.schema.table'."
        )
    return ".".join(f"`{p}`" for p in raw_parts)


def _escape_sql_str(val: str) -> str:
    return val.replace("'", "''")


def _normalize_host(host: str | None) -> str | None:
    if not host:
        return None
    h = host.strip().rstrip("/")
    if not h:
        return None
    if not h.startswith(("https://", "http://")):
        h = f"https://{h}"
    return h


def _load_databrickscfg_profile(profile: str | None = None, config_path: Path | None = None) -> dict[str, str]:
    """Read host/token/warehouse/profile settings from ``~/.databrickscfg`` without extra deps."""
    cfg_file = config_path or Path(os.environ.get("DATABRICKS_CONFIG_FILE", "~/.databrickscfg")).expanduser()
    if not cfg_file.exists():
        return {}
    parser = configparser.ConfigParser()
    try:
        parser.read(cfg_file)
    except Exception:
        return {}
    target = profile or os.environ.get("DATABRICKS_CONFIG_PROFILE") or "DEFAULT"
    if target == "DEFAULT":
        return dict(parser.defaults())
    if parser.has_section(target):
        return dict(parser.items(target))
    return {}


def _extract_warehouse_id(http_path: str | None) -> str | None:
    if not http_path:
        return None
    m = re.search(r"/warehouses/([A-Za-z0-9_-]+)", http_path)
    return m.group(1) if m else None


def _build_simba_odbc_string(cfg: DatabricksConfig) -> str:
    if cfg.odbc_connection_string:
        return cfg.odbc_connection_string
    host_only = (cfg.host or "").replace("https://", "").replace("http://", "").rstrip("/")
    http_path = cfg.http_path or (f"/sql/1.0/warehouses/{cfg.warehouse_id}" if cfg.warehouse_id else "")
    parts = [
        f"Driver={{{cfg.odbc_driver}}}",
        f"Host={host_only}",
        "Port=443",
        f"HTTPPath={http_path}",
        "ThriftTransport=2",
        "SSL=1",
        "AuthMech=3",
        "UID=token",
    ]
    if cfg.token:
        parts.append(f"PWD={cfg.token}")
    if cfg.catalog:
        parts.append(f"Catalog={cfg.catalog}")
    if cfg.schema:
        parts.append(f"Schema={cfg.schema}")
    return ";".join(parts) + ";"


@dataclass
class DatabricksConfig:
    """Unified Databricks connection & auth configuration (secrets redacted in repr)."""

    host: str | None = None
    token: str | None = None
    http_path: str | None = None
    warehouse_id: str | None = None
    catalog: str | None = None
    schema: str | None = None
    profile: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    cluster_id: str | None = None
    odbc_driver: str = "Simba Spark ODBC Driver"
    odbc_connection_string: str | None = None
    auth_type: str | None = None

    def __repr__(self) -> str:
        tok = "***" if self.token else None
        sec = "***" if self.client_secret else None
        return (
            f"DatabricksConfig(host={self.host!r}, warehouse_id={self.warehouse_id!r}, "
            f"catalog={self.catalog!r}, schema={self.schema!r}, profile={self.profile!r}, "
            f"token={tok!r}, client_secret={sec!r})"
        )

    @classmethod
    def resolve(
        cls,
        uri: str | None = None,
        *,
        host: str | None = None,
        token: str | None = None,
        http_path: str | None = None,
        warehouse_id: str | None = None,
        catalog: str | None = None,
        schema: str | None = None,
        profile: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        cluster_id: str | None = None,
        odbc_driver: str = "Simba Spark ODBC Driver",
        odbc_connection_string: str | None = None,
        auth_type: str | None = None,
    ) -> DatabricksConfig:
        """Resolve Databricks config from URI -> explicit kwargs -> env vars -> ``~/.databrickscfg``."""
        u_host: str | None = None
        u_token: str | None = None
        u_http_path: str | None = None
        u_wh: str | None = None
        u_cat: str | None = None
        u_sch: str | None = None
        u_prof: str | None = None
        u_cid: str | None = None
        u_csec: str | None = None
        u_cluster: str | None = None

        if uri and uri.strip().lower().startswith("databricks://"):
            parsed = urlparse(uri.strip())
            if parsed.hostname:
                port_part = f":{parsed.port}" if parsed.port and parsed.port != 443 else ""
                u_host = f"https://{parsed.hostname}{port_part}"
            if parsed.password:
                u_token = unquote(parsed.password)
            elif parsed.username and parsed.username.lower() not in ("token", "oauth"):
                u_token = unquote(parsed.username)
            path_segs = [unquote(s) for s in parsed.path.strip("/").split("/") if s]
            if len(path_segs) >= 1:
                u_cat = path_segs[0]
            if len(path_segs) >= 2:
                u_sch = path_segs[1]
            qs = parse_qs(parsed.query)
            u_http_path = qs.get("http_path", [None])[0]
            u_wh = qs.get("warehouse_id", [None])[0]
            u_cat = qs.get("catalog", [u_cat])[0]
            u_sch = qs.get("schema", [u_sch])[0]
            u_prof = qs.get("profile", [None])[0]
            u_cid = qs.get("client_id", [None])[0]
            u_csec = qs.get("client_secret", [None])[0]
            u_cluster = qs.get("cluster_id", [None])[0]

        eff_profile = profile or u_prof or os.environ.get("DATABRICKS_CONFIG_PROFILE")
        cfg_file_vals = _load_databrickscfg_profile(eff_profile)

        eff_host = _normalize_host(host or u_host or os.environ.get("DATABRICKS_HOST") or cfg_file_vals.get("host"))
        eff_token = token or u_token or os.environ.get("DATABRICKS_TOKEN") or cfg_file_vals.get("token")
        eff_cid = client_id or u_cid or os.environ.get("DATABRICKS_CLIENT_ID") or cfg_file_vals.get("client_id")
        eff_csec = (
            client_secret or u_csec or os.environ.get("DATABRICKS_CLIENT_SECRET") or cfg_file_vals.get("client_secret")
        )
        eff_http_path = (
            http_path or u_http_path or os.environ.get("DATABRICKS_HTTP_PATH") or cfg_file_vals.get("http_path")
        )
        eff_wh = (
            warehouse_id
            or u_wh
            or os.environ.get("DATABRICKS_WAREHOUSE_ID")
            or cfg_file_vals.get("warehouse_id")
            or _extract_warehouse_id(eff_http_path)
        )
        if not eff_http_path and eff_wh:
            eff_http_path = f"/sql/1.0/warehouses/{eff_wh}"
        eff_cat = catalog or u_cat or os.environ.get("DATABRICKS_CATALOG") or cfg_file_vals.get("catalog")
        eff_sch = schema or u_sch or os.environ.get("DATABRICKS_SCHEMA") or cfg_file_vals.get("schema")
        eff_cluster = (
            cluster_id or u_cluster or os.environ.get("DATABRICKS_CLUSTER_ID") or cfg_file_vals.get("cluster_id")
        )
        eff_auth = auth_type or os.environ.get("DATABRICKS_AUTH_TYPE") or cfg_file_vals.get("auth_type")

        return cls(
            host=eff_host,
            token=eff_token,
            http_path=eff_http_path,
            warehouse_id=eff_wh,
            catalog=eff_cat,
            schema=eff_sch,
            profile=eff_profile,
            client_id=eff_cid,
            client_secret=eff_csec,
            cluster_id=eff_cluster,
            odbc_driver=odbc_driver,
            odbc_connection_string=odbc_connection_string,
            auth_type=eff_auth,
        )


def available_databricks_drivers() -> dict[str, dict[str, Any]]:
    """Inspect which Databricks Arrow-native, SDK, Spark, MLflow, and ODBC packages are installed."""
    catalog: tuple[tuple[str, str, bool, str], ...] = (
        ("databricks-spark-arrow", "pyspark.sql", True, "Built-in on Databricks or: pip install databricks-connect"),
        ("databricks-connect", "databricks.connect", True, "pip install databricks-connect"),
        ("databricks-sql-arrow", "databricks.sql", True, "pip install databricks-sql-connector"),
        ("databricks-sdk-arrow", "databricks.sdk", True, "pip install databricks-sdk"),
        ("databricks-rest-arrow", "pyarrow.ipc", True, "Built-in (stdlib urllib + pyarrow)"),
        ("adbc-flightsql", "adbc_driver_flightsql.dbapi", True, "pip install adbc-driver-flightsql"),
        ("arrow-odbc", "arrow_odbc", True, "pip install arrow-odbc"),
        ("pyodbc", "pyodbc", False, "pip install pyodbc"),
        ("mlflow", "mlflow", True, "pip install mlflow"),
    )
    out: dict[str, dict[str, Any]] = {}
    for name, mod_name, arrow_native, install in catalog:
        out[name] = {
            "available": _try_import(mod_name) is not None,
            "arrow_native": arrow_native,
            "module": mod_name,
            "install": install,
        }
    return out


def _detect_active_spark(spark: Any | None = None, *, use_databricks_connect: bool = False) -> Any | None:
    """Return an active PySpark / Databricks Connect session if present (never starts local Spark)."""
    if spark is not None:
        return spark
    pyspark_sql = _try_import("pyspark.sql")
    if pyspark_sql is not None:
        sess_cls = getattr(pyspark_sql, "SparkSession", None)
        if sess_cls is not None and hasattr(sess_cls, "getActiveSession"):
            active = sess_cls.getActiveSession()
            if active is not None:
                return active
    if use_databricks_connect:
        db_conn = _try_import("databricks.connect")
        if db_conn is not None and hasattr(db_conn, "DatabricksSession"):
            return db_conn.DatabricksSession.builder.getOrCreate()
    return None


def _spark_df_to_arrow(df: Any) -> pa.Table:
    """Convert a PySpark / Databricks Connect DataFrame to ``pyarrow.Table`` Arrow-natively."""
    if hasattr(df, "toArrow") and callable(df.toArrow):
        out = df.toArrow()
        if isinstance(out, pa.Table):
            return out
    if hasattr(df, "_collect_as_arrow") and callable(df._collect_as_arrow):
        batches = df._collect_as_arrow()
        if batches:
            return pa.Table.from_batches(batches)
    pdf = df.toPandas()
    return pa.Table.from_pandas(pdf, preserve_index=False)


def _decode_arrow_ipc_bytes(raw: bytes) -> pa.Table:
    if not raw:
        return pa.table({})
    buf = io.BytesIO(raw)
    try:
        return pa_ipc.open_stream(buf).read_all()
    except Exception:
        buf.seek(0)
        return pa_ipc.open_file(buf).read_all()


def _download_arrow_external_links(
    links: Sequence[dict[str, Any]],
    *,
    fetch_next_chunk: Any | None = None,
) -> list[pa.Table]:
    """Download signed Cloud Fetch Arrow IPC chunks returned by Databricks Statement Execution API."""
    tables: list[pa.Table] = []
    queue = list(links)
    seen_idx: set[int] = set()
    while queue:
        item = queue.pop(0)
        c_idx = int(item.get("chunk_index", len(seen_idx)))
        if c_idx in seen_idx:
            continue
        seen_idx.add(c_idx)
        ext_url = item.get("external_link")
        if ext_url:
            headers = dict(item.get("http_headers") or {})
            req = urllib.request.Request(ext_url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read()
            tbl = _decode_arrow_ipc_bytes(raw)
            if tbl.num_rows > 0 or tbl.num_columns > 0:
                tables.append(tbl)
        next_idx = item.get("next_chunk_index")
        if next_idx is not None and fetch_next_chunk is not None and int(next_idx) not in seen_idx:
            next_links = fetch_next_chunk(int(next_idx))
            if next_links:
                queue.extend(next_links)
    return tables


def _schema_from_statement_manifest(manifest: dict[str, Any] | None) -> pa.Schema:
    if not manifest:
        return pa.schema([])
    cols = (manifest.get("schema") or {}).get("columns") or []
    fields: list[pa.Field] = []
    for col in cols:
        name = str(col.get("name", ""))
        t_name = str(col.get("type_name", "STRING")).upper()
        if t_name in ("INT", "INTEGER", "SHORT", "SMALLINT", "TINYINT", "BYTE"):
            pa_t: pa.DataType = pa.int64()
        elif t_name in ("LONG", "BIGINT"):
            pa_t = pa.int64()
        elif t_name in ("FLOAT", "DOUBLE", "REAL", "DECIMAL"):
            pa_t = pa.float64()
        elif t_name in ("BOOLEAN", "BOOL"):
            pa_t = pa.bool_()
        else:
            pa_t = pa.string()
        fields.append(pa.field(name, pa_t))
    return pa.schema(fields)


class _DatabricksRestArrowClient:
    """Zero-dependency Databricks Statement Execution API client streaming native Arrow IPC."""

    def __init__(self, cfg: DatabricksConfig, *, timeout: float = 120.0) -> None:
        if not cfg.host:
            raise ValueError("DATABRICKS_HOST is required for Databricks Statement Execution REST API")
        if not cfg.token:
            raise ValueError("DATABRICKS_TOKEN is required for pure-REST Databricks auth (or install databricks-sdk)")
        if not cfg.warehouse_id:
            raise ValueError(
                "DATABRICKS_WAREHOUSE_ID (or DATABRICKS_HTTP_PATH='/sql/1.0/warehouses/<id>') "
                "is required for Databricks SQL Statement Execution"
            )
        self.cfg = cfg
        self.timeout = timeout

    def _request_json(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self.cfg.host and self.cfg.token
        url = f"{self.cfg.host}{path}"
        from . import __version__

        headers = {
            "Authorization": f"Bearer {self.cfg.token}",
            "Content-Type": "application/json",
            "User-Agent": f"event-jepa-cube/{__version__}",
        }
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return cast(dict[str, Any], json.loads(resp.read().decode("utf-8")))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Databricks REST {method} {path} failed ({exc.code}): {err_body}") from exc

    def execute_arrow(self, sql: str) -> pa.Table:
        payload: dict[str, Any] = {
            "statement": sql,
            "warehouse_id": self.cfg.warehouse_id,
            "format": "ARROW_STREAM",
            "disposition": "EXTERNAL_LINKS",
            "wait_timeout": "30s",
            "on_wait_timeout": "CONTINUE",
        }
        if self.cfg.catalog:
            payload["catalog"] = self.cfg.catalog
        if self.cfg.schema:
            payload["schema"] = self.cfg.schema

        resp = self._request_json("POST", "/api/2.0/sql/statements", payload)
        stmt_id = resp.get("statement_id")
        state = (resp.get("status") or {}).get("state", "")

        deadline = time.monotonic() + self.timeout
        while state in ("PENDING", "RUNNING"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Databricks SQL statement {stmt_id} timed out after {self.timeout}s")
            time.sleep(0.4)
            resp = self._request_json("GET", f"/api/2.0/sql/statements/{stmt_id}")
            state = (resp.get("status") or {}).get("state", "")

        if state != "SUCCEEDED":
            err = (resp.get("status") or {}).get("error") or {}
            raise RuntimeError(
                f"Databricks SQL statement {stmt_id} ended with state={state!r}: {err.get('message', resp)}"
            )

        manifest = resp.get("manifest")
        result = resp.get("result") or {}
        ext_links = result.get("external_links") or []

        def _fetch_chunk(idx: int) -> list[dict[str, Any]]:
            chunk_resp = self._request_json("GET", f"/api/2.0/sql/statements/{stmt_id}/result/chunks/{idx}")
            return cast(list[dict[str, Any]], chunk_resp.get("external_links") or [])

        if ext_links:
            parts = _download_arrow_external_links(ext_links, fetch_next_chunk=_fetch_chunk)
            if parts:
                return pa.concat_tables(parts, promote_options="default") if len(parts) > 1 else parts[0]

        schema = _schema_from_statement_manifest(manifest)
        return pa.Table.from_batches([], schema=schema)

    def upload_volume_file(self, volume_path: str, data: bytes) -> None:
        assert self.cfg.host and self.cfg.token
        clean = volume_path if volume_path.startswith("/") else f"/{volume_path}"
        url = f"{self.cfg.host}/api/2.0/fs/files{clean}?overwrite=true"
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Authorization": f"Bearer {self.cfg.token}", "Content-Type": "application/octet-stream"},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=self.timeout):
            pass

    def download_volume_file(self, volume_path: str) -> bytes:
        assert self.cfg.host and self.cfg.token
        clean = volume_path if volume_path.startswith("/") else f"/{volume_path}"
        url = f"{self.cfg.host}/api/2.0/fs/files{clean}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.cfg.token}"}, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return cast(bytes, resp.read())


class DatabricksTableRef(TableRef):
    """Unity-Catalog-aware lazy ``TableRef`` using literal backtick quoting."""

    def to_sql(self) -> str:
        proj = ", ".join(quote_uc_identifier(c) for c in self.columns) if self.columns else "*"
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
            sql = f"SELECT {proj} FROM {quote_uc_identifier(self.table_name)}"
        else:
            raise ValueError("DatabricksTableRef requires either table_name or raw_sql")

        if self.where_clauses:
            joined = " AND ".join(f"({clause})" for clause in self.where_clauses)
            sql += f" WHERE {joined}"
        if self.order_by_clause:
            sql += f" ORDER BY {self.order_by_clause}"
        if self.limit_rows is not None:
            sql += f" LIMIT {self.limit_rows}"
        return sql

    def select(self, *columns: str) -> DatabricksTableRef:
        return DatabricksTableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=tuple(columns),
            where_clauses=self.where_clauses,
            order_by_clause=self.order_by_clause,
            limit_rows=self.limit_rows,
        )

    def where(self, predicate: str) -> DatabricksTableRef:
        return DatabricksTableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=self.columns,
            where_clauses=(*self.where_clauses, predicate),
            order_by_clause=self.order_by_clause,
            limit_rows=self.limit_rows,
        )

    def order_by(self, clause: str) -> DatabricksTableRef:
        return DatabricksTableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=self.columns,
            where_clauses=self.where_clauses,
            order_by_clause=clause,
            limit_rows=self.limit_rows,
        )

    def limit(self, n: int) -> DatabricksTableRef:
        if n < 0:
            raise ValueError(f"limit must be >= 0, got {n}")
        return DatabricksTableRef(
            connector=self.connector,
            table_name=self.table_name,
            raw_sql=self.raw_sql,
            params=self.params,
            columns=self.columns,
            where_clauses=self.where_clauses,
            order_by_clause=self.order_by_clause,
            limit_rows=int(n),
        )


class DatabricksConnector(DatabaseConnector):
    """Ultracompatible Arrow-native Databricks connector (subclasses :class:`DatabaseConnector`).

    Plugs seamlessly into ``TailFlow.fit(db.table("cat.sch.tbl"), target=...)``,
    ``model.predict(...)``, ``model.transform(...)``, ``model.predict_arrow(...)``,
    Unity Catalog Volumes, Spark ``mapInArrow`` scoring, and Delta write-back.
    """

    def __init__(
        self,
        *,
        config: DatabricksConfig,
        transport: str,
        is_arrow_native: bool,
        backend_handle: Any,
        attempted_transports: Sequence[str] = (),
        fallback_reason: str | None = None,
        owns_handle: bool = True,
    ) -> None:
        super().__init__(
            uri=config.host or "databricks://active-spark",
            scheme="databricks",
            transport=transport,
            is_arrow_native=is_arrow_native,
            backend_handle=backend_handle,
            attempted_transports=attempted_transports,
            fallback_reason=fallback_reason,
            odbc_connection_string=_build_simba_odbc_string(config) if config.host else config.odbc_connection_string,
            owns_handle=owns_handle,
        )
        self.config = config

    def info(self) -> dict[str, Any]:
        base = super().info()
        base.update(
            {
                "host": self.config.host,
                "warehouse_id": self.config.warehouse_id,
                "catalog": self.config.catalog,
                "schema": self.config.schema,
                "profile": self.config.profile,
            }
        )
        return base

    def _qualify_uc_name(self, name: str) -> str:
        parts = [p.strip() for p in name.strip().split(".") if p.strip()]
        if len(parts) == 1:
            if self.config.catalog and self.config.schema:
                return f"{self.config.catalog}.{self.config.schema}.{parts[0]}"
            if self.config.schema:
                return f"{self.config.schema}.{parts[0]}"
        elif len(parts) == 2 and self.config.catalog:
            return f"{self.config.catalog}.{parts[0]}.{parts[1]}"
        return name.strip()

    def table(
        self,
        name: str,
        *,
        columns: Sequence[str] | None = None,
        where: str | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> DatabricksTableRef:
        """Create a lazy Unity-Catalog-aware ``TableRef`` (supports ``catalog.schema.table``)."""
        self._ensure_open()
        qualified = self._qualify_uc_name(name)
        return DatabricksTableRef(
            connector=self,
            table_name=qualified,
            columns=tuple(columns) if columns is not None else None,
            where_clauses=(where,) if where else (),
            order_by_clause=order_by,
            limit_rows=limit,
        )

    def sql(self, query: str, params: Any = None) -> DatabricksTableRef:
        self._ensure_open()
        return DatabricksTableRef(connector=self, raw_sql=query, params=params)

    # ------------------------------------------------------------------
    # Arrow-native query & streaming across all 7 Databricks transports
    # ------------------------------------------------------------------

    def query(self, sql: str, params: Any = None) -> pa.Table:
        """Execute Databricks SQL and return a ``pyarrow.Table`` via Arrow-native transport."""
        self._ensure_open()

        if self.transport == "databricks-spark-arrow":
            df = self._handle.sql(sql)
            return _spark_df_to_arrow(df)

        if self.transport == "databricks-sql-arrow":
            cur = self._handle.cursor()
            try:
                cur.execute(sql, params) if params is not None else cur.execute(sql)
                if hasattr(cur, "fetchall_arrow"):
                    return cast(pa.Table, cur.fetchall_arrow())
                schema, batch_iter = _dbapi_cursor_to_batches(cur)
                batches = list(batch_iter)
                return pa.Table.from_batches(batches, schema=schema)
            finally:
                cur.close()

        if self.transport == "databricks-sdk-arrow":
            return self._sdk_execute_arrow(sql)

        if self.transport == "databricks-rest-arrow":
            return cast(_DatabricksRestArrowClient, self._handle).execute_arrow(sql)

        return super().query(sql, params=params)

    def stream(
        self,
        sql: str,
        params: Any = None,
        *,
        batch_size: int = 65_536,
    ) -> pa.RecordBatchReader:
        """Stream Databricks query results as Arrow ``RecordBatch``es."""
        self._ensure_open()

        if self.transport == "databricks-sql-arrow":
            cur = self._handle.cursor()
            cur.execute(sql, params) if params is not None else cur.execute(sql)
            if hasattr(cur, "fetchmany_arrow"):
                first = cast(pa.Table, cur.fetchmany_arrow(batch_size))
                schema = first.schema

                def _gen() -> Iterator[pa.RecordBatch]:
                    try:
                        for b in first.to_batches(max_chunksize=batch_size):
                            if b.num_rows > 0:
                                yield b
                        while True:
                            nxt = cast(pa.Table, cur.fetchmany_arrow(batch_size))
                            if nxt.num_rows == 0:
                                break
                            for b in nxt.to_batches(max_chunksize=batch_size):
                                yield b
                    finally:
                        try:
                            cur.close()
                        except Exception:
                            pass

                return pa.RecordBatchReader.from_batches(schema, _gen())

        if self.transport in ("databricks-spark-arrow", "databricks-sdk-arrow", "databricks-rest-arrow"):
            tbl = self.query(sql, params=params)
            return pa.RecordBatchReader.from_batches(tbl.schema, tbl.to_batches(max_chunksize=batch_size))

        return super().stream(sql, params=params, batch_size=batch_size)

    def _sdk_execute_arrow(self, sql: str) -> pa.Table:
        """Run Statement Execution API via ``databricks-sdk`` requesting ``ARROW_STREAM``."""
        w = self._handle
        if not self.config.warehouse_id:
            raise ValueError("warehouse_id is required for Databricks SDK Statement Execution API")

        stmt_mod = _try_import("databricks.sdk.service.sql")
        fmt = getattr(getattr(stmt_mod, "Format", None), "ARROW_STREAM", "ARROW_STREAM") if stmt_mod else "ARROW_STREAM"
        disp = (
            getattr(getattr(stmt_mod, "Disposition", None), "EXTERNAL_LINKS", "EXTERNAL_LINKS")
            if stmt_mod
            else "EXTERNAL_LINKS"
        )
        resp = w.statement_execution.execute_statement(
            statement=sql,
            warehouse_id=self.config.warehouse_id,
            catalog=self.config.catalog,
            schema=self.config.schema,
            format=fmt,
            disposition=disp,
            wait_timeout="30s",
        )
        stmt_id = getattr(resp, "statement_id", None)
        status = getattr(resp, "status", None)
        state_obj = getattr(status, "state", "")
        state = getattr(state_obj, "value", str(state_obj))

        deadline = time.monotonic() + 120.0
        while state in ("PENDING", "RUNNING"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Databricks SDK statement {stmt_id} timed out")
            time.sleep(0.4)
            resp = w.statement_execution.get_statement(stmt_id)
            status = getattr(resp, "status", None)
            state_obj = getattr(status, "state", "")
            state = getattr(state_obj, "value", str(state_obj))

        if state != "SUCCEEDED":
            err = getattr(status, "error", None)
            raise RuntimeError(f"Databricks SDK statement {stmt_id} failed ({state}): {err}")

        result = getattr(resp, "result", None)
        raw_links = getattr(result, "external_links", None) or []

        def _link_to_dict(lk: Any) -> dict[str, Any]:
            if isinstance(lk, dict):
                return lk
            return {
                "chunk_index": getattr(lk, "chunk_index", 0),
                "external_link": getattr(lk, "external_link", None),
                "http_headers": getattr(lk, "http_headers", None),
                "next_chunk_index": getattr(lk, "next_chunk_index", None),
            }

        def _fetch_chunk(idx: int) -> list[dict[str, Any]]:
            c_resp = w.statement_execution.get_statement_result_chunk_n(stmt_id, idx)
            c_links = getattr(c_resp, "external_links", None) or []
            return [_link_to_dict(lk) for lk in c_links]

        link_dicts = [_link_to_dict(lk) for lk in raw_links]
        if link_dicts:
            parts = _download_arrow_external_links(link_dicts, fetch_next_chunk=_fetch_chunk)
            if parts:
                return pa.concat_tables(parts, promote_options="default") if len(parts) > 1 else parts[0]

        manifest = getattr(resp, "manifest", None)
        if manifest is not None and hasattr(manifest, "as_dict"):
            return pa.Table.from_batches([], schema=_schema_from_statement_manifest(manifest.as_dict()))
        return pa.table({})

    # ------------------------------------------------------------------
    # Unity Catalog introspection
    # ------------------------------------------------------------------

    def catalogs(self) -> list[str]:
        """List Unity Catalog catalogs."""
        tbl = self.query("SHOW CATALOGS")
        return [str(v) for v in tbl.column(0).to_pylist()] if tbl.num_rows > 0 else []

    def schemas(self, catalog: str | None = None) -> list[str]:
        """List Unity Catalog schemas in *catalog* (or default catalog)."""
        cat = catalog or self.config.catalog
        sql = f"SHOW SCHEMAS IN {quote_uc_identifier(cat)}" if cat else "SHOW SCHEMAS"
        tbl = self.query(sql)
        return [str(v) for v in tbl.column(0).to_pylist()] if tbl.num_rows > 0 else []

    def tables(self, catalog: str | None = None, schema: str | None = None) -> list[str]:
        """List Unity Catalog tables in ``catalog.schema``."""
        cat = catalog or self.config.catalog
        sch = schema or self.config.schema
        if cat and sch:
            sql = f"SHOW TABLES IN {quote_uc_identifier(f'{cat}.{sch}')}"
        elif sch:
            sql = f"SHOW TABLES IN {quote_uc_identifier(sch)}"
        else:
            sql = "SHOW TABLES"
        tbl = self.query(sql)
        if tbl.num_rows == 0:
            return []
        col_name = "tableName" if "tableName" in tbl.schema.names else tbl.schema.names[min(1, tbl.num_columns - 1)]
        return [str(v) for v in tbl.column(col_name).to_pylist()]

    # ------------------------------------------------------------------
    # Delta / Unity Catalog write-back
    # ------------------------------------------------------------------

    @staticmethod
    def _arrow_type_to_spark_sql(arrow_type: pa.DataType) -> str:
        if pat.is_boolean(arrow_type):
            return "BOOLEAN"
        if pat.is_integer(arrow_type):
            return "BIGINT"
        if pat.is_floating(arrow_type) or pat.is_decimal(arrow_type):
            return "DOUBLE"
        if pat.is_timestamp(arrow_type):
            return "TIMESTAMP"
        if pat.is_date(arrow_type):
            return "DATE"
        return "STRING"

    @staticmethod
    def _sql_literal(val: Any) -> str:
        if val is None:
            return "NULL"
        if isinstance(val, bool):
            return "TRUE" if val else "FALSE"
        if isinstance(val, (int, float)):
            if isinstance(val, float) and (val != val or val in (float("inf"), float("-inf"))):
                return "NULL"
            return repr(val)
        return f"'{_escape_sql_str(str(val))}'"

    def write(
        self,
        table_name: str,
        data: Any,
        *,
        mode: Literal["replace", "append"] = "replace",
        batch_size: int = 1000,
    ) -> int:
        """Write an Arrow table / predictions back to a Unity Catalog Delta table."""
        self._ensure_open()
        tbl = coerce_to_arrow(data)
        qualified = self._qualify_uc_name(table_name)
        quoted = quote_uc_identifier(qualified)

        if self.transport == "databricks-spark-arrow":
            spark_mode = "overwrite" if mode == "replace" else "append"
            try:
                sdf = self._handle.createDataFrame(tbl)
            except Exception:
                if _try_import("pandas") is not None:
                    sdf = self._handle.createDataFrame(tbl.to_pandas())
                else:
                    sdf = self._handle.createDataFrame(tbl.to_pylist())
            sdf.write.mode(spark_mode).format("delta").saveAsTable(qualified)
            return int(tbl.num_rows)

        if self.transport in ("databricks-sql-arrow", "databricks-sdk-arrow", "databricks-rest-arrow"):
            col_defs = ", ".join(
                f"{quote_uc_identifier(f.name)} {self._arrow_type_to_spark_sql(f.type)}" for f in tbl.schema
            )
            if mode == "replace":
                self.query(f"CREATE OR REPLACE TABLE {quoted} ({col_defs}) USING DELTA")
            elif mode == "append":
                self.query(f"CREATE TABLE IF NOT EXISTS {quoted} ({col_defs}) USING DELTA")
            else:
                raise ValueError(f"Unsupported write mode: {mode!r}")

            rows = tbl.to_pylist()
            cols = tbl.schema.names
            col_list = ", ".join(quote_uc_identifier(c) for c in cols)
            for st in range(0, len(rows), batch_size):
                chunk = rows[st : st + batch_size]
                vals_sql = ", ".join("(" + ", ".join(self._sql_literal(r[c]) for c in cols) + ")" for r in chunk)
                self.query(f"INSERT INTO {quoted} ({col_list}) VALUES {vals_sql}")
            return int(tbl.num_rows)

        return super().write(qualified, tbl, mode=mode)

    # ------------------------------------------------------------------
    # Unity Catalog Volumes model persistence
    # ------------------------------------------------------------------

    def save_model(self, model: Any, volume_path: str) -> str:
        """Persist a ``TailFlow`` or ``HyperTailFlow`` checkpoint to a Unity Catalog Volume.

        Works locally on Databricks compute via POSIX ``/Volumes/...`` FUSE or remotely via
        Databricks Files API (SDK or REST).
        """
        self._ensure_open()
        vp = Path(volume_path)
        if str(vp).startswith("/Volumes/") and vp.parent.exists():
            model.save(vp)
            return str(vp)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            model.save(tmp_path)
            payload = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

        if self.transport == "databricks-sdk-arrow" and hasattr(self._handle, "files"):
            self._handle.files.upload(volume_path, io.BytesIO(payload), overwrite=True)
            return volume_path

        rest = _DatabricksRestArrowClient(self.config)
        rest.upload_volume_file(volume_path, payload)
        return volume_path

    def load_model(self, model_cls: type[Any], volume_path: str, *, device: str | None = None) -> Any:
        """Load a persisted ``TailFlow`` or ``HyperTailFlow`` checkpoint from a Unity Catalog Volume."""
        self._ensure_open()
        vp = Path(volume_path)
        if vp.exists():
            return model_cls.load(vp, device=device)

        if self.transport == "databricks-sdk-arrow" and hasattr(self._handle, "files"):
            resp = self._handle.files.download(volume_path)
            raw = resp.contents.read()
        else:
            rest = _DatabricksRestArrowClient(self.config)
            raw = rest.download_volume_file(volume_path)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp_path.write_bytes(raw)
        try:
            return model_cls.load(tmp_path, device=device)
        finally:
            tmp_path.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# Public factory functions: connect_databricks & connect_lakebase
# ----------------------------------------------------------------------


def connect_databricks(
    uri: str | None = None,
    *,
    host: str | None = None,
    token: str | None = None,
    http_path: str | None = None,
    warehouse_id: str | None = None,
    catalog: str | None = None,
    schema: str | None = None,
    profile: str | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
    cluster_id: str | None = None,
    spark: Any | None = None,
    workspace_client: Any | None = None,
    driver: str | None = None,
    prefer_arrow: bool = True,
    allow_odbc_fallback: bool = True,
    use_databricks_connect: bool = False,
    odbc_driver: str = "Simba Spark ODBC Driver",
    odbc_connection_string: str | None = None,
) -> DatabricksConnector:
    """Connect to Databricks using **Arrow-native transports first** with automatic **ODBC fallback**.

    Works seamlessly inside Databricks Notebooks/Jobs (auto-detects active ``spark``), via
    Databricks Connect, via ``databricks-sql-connector`` (Cloud Fetch Arrow), via
    ``databricks-sdk`` Statement Execution API (``ARROW_STREAM``), via zero-dependency pure-REST
    Arrow IPC, or via Simba Spark ODBC (``arrow-odbc`` -> ``pyodbc``).
    """
    cfg = DatabricksConfig.resolve(
        uri,
        host=host,
        token=token,
        http_path=http_path,
        warehouse_id=warehouse_id,
        catalog=catalog,
        schema=schema,
        profile=profile,
        client_id=client_id,
        client_secret=client_secret,
        cluster_id=cluster_id,
        odbc_driver=odbc_driver,
        odbc_connection_string=odbc_connection_string,
    )

    def _open_spark() -> DatabricksConnector:
        active = _detect_active_spark(spark, use_databricks_connect=use_databricks_connect)
        if active is None:
            raise RuntimeError("No active SparkSession / Databricks Connect session detected")
        return DatabricksConnector(
            config=cfg,
            transport="databricks-spark-arrow",
            is_arrow_native=True,
            backend_handle=active,
            owns_handle=False,
        )

    def _open_sql_connector() -> DatabricksConnector:
        dbsql = _try_import("databricks.sql")
        if dbsql is None:
            raise ImportError("databricks-sql-connector is not installed")
        if not cfg.host or not cfg.http_path:
            raise ValueError("host and http_path/warehouse_id are required for databricks-sql-connector")
        server_hostname = cfg.host.replace("https://", "").replace("http://", "").rstrip("/")
        kw: dict[str, Any] = {"server_hostname": server_hostname, "http_path": cfg.http_path}
        if cfg.token:
            kw["access_token"] = cfg.token
        elif cfg.client_id and cfg.client_secret:
            # Official Databricks OAuth M2M credentials provider via databricks-sdk
            sdk_core = _try_import("databricks.sdk.core")
            if sdk_core is None:
                raise ImportError("databricks-sdk is required for OAuth M2M with databricks-sql-connector")
            sdk_cfg = sdk_core.Config(
                host=cfg.host,
                client_id=cfg.client_id,
                client_secret=cfg.client_secret,
            )
            kw["credentials_provider"] = lambda: sdk_core.oauth_service_principal(sdk_cfg)
        if cfg.catalog:
            kw["catalog"] = cfg.catalog
        if cfg.schema:
            kw["schema"] = cfg.schema
        con = dbsql.connect(**kw)
        return DatabricksConnector(
            config=cfg,
            transport="databricks-sql-arrow",
            is_arrow_native=True,
            backend_handle=con,
        )

    def _open_sdk_arrow() -> DatabricksConnector:
        if workspace_client is not None:
            w = workspace_client
        else:
            sdk = _try_import("databricks.sdk")
            if sdk is None:
                raise ImportError("databricks-sdk is not installed")
            sdk_kw: dict[str, Any] = {}
            if cfg.profile:
                sdk_kw["profile"] = cfg.profile
            if cfg.host:
                sdk_kw["host"] = cfg.host
            if cfg.client_id and cfg.client_secret:
                sdk_kw["client_id"] = cfg.client_id
                sdk_kw["client_secret"] = cfg.client_secret
                if cfg.auth_type:
                    sdk_kw["auth_type"] = cfg.auth_type
            elif cfg.token:
                sdk_kw["token"] = cfg.token
            w = sdk.WorkspaceClient(**sdk_kw)
        if not cfg.warehouse_id:
            raise ValueError("warehouse_id (or http_path) is required for Statement Execution API")
        return DatabricksConnector(
            config=cfg,
            transport="databricks-sdk-arrow",
            is_arrow_native=True,
            backend_handle=w,
            owns_handle=False,
        )

    def _open_rest_arrow() -> DatabricksConnector:
        client = _DatabricksRestArrowClient(cfg)
        return DatabricksConnector(
            config=cfg,
            transport="databricks-rest-arrow",
            is_arrow_native=True,
            backend_handle=client,
            owns_handle=False,
        )

    def _open_arrow_odbc() -> DatabricksConnector:
        mod = _try_import("arrow_odbc")
        if mod is None:
            raise ImportError("arrow-odbc is not installed")
        conn_str = _build_simba_odbc_string(cfg)
        if "Host=;" in conn_str:
            raise ValueError("Databricks host is required for Simba Spark ODBC")
        return DatabricksConnector(
            config=cfg,
            transport="arrow-odbc",
            is_arrow_native=True,
            backend_handle=mod,
            owns_handle=False,
        )

    def _open_pyodbc() -> DatabricksConnector:
        mod = _try_import("pyodbc")
        if mod is None:
            raise ImportError("pyodbc is not installed")
        conn_str = _build_simba_odbc_string(cfg)
        if "Host=;" in conn_str:
            raise ValueError("Databricks host is required for Simba Spark ODBC")
        con = mod.connect(conn_str, autocommit=True)
        return DatabricksConnector(
            config=cfg,
            transport="pyodbc",
            is_arrow_native=False,
            backend_handle=con,
        )

    all_openers: dict[str, Any] = {
        "spark": _open_spark,
        "databricks-spark-arrow": _open_spark,
        "sql": _open_sql_connector,
        "databricks-sql-arrow": _open_sql_connector,
        "sdk": _open_sdk_arrow,
        "databricks-sdk-arrow": _open_sdk_arrow,
        "rest": _open_rest_arrow,
        "databricks-rest-arrow": _open_rest_arrow,
        "arrow-odbc": _open_arrow_odbc,
        "pyodbc": _open_pyodbc,
        "odbc": _open_pyodbc,
    }

    candidates: list[tuple[str, Any]] = []
    if driver is not None:
        key = driver.lower()
        if key == "odbc" and prefer_arrow:
            candidates.append(("arrow-odbc", _open_arrow_odbc))
            candidates.append(("pyodbc", _open_pyodbc))
        elif key in all_openers:
            candidates.append((key, all_openers[key]))
        else:
            raise ValueError(
                f"Unknown Databricks driver {driver!r}. Expected one of: "
                "'spark', 'sql', 'sdk', 'rest', 'arrow-odbc', 'odbc', 'pyodbc'."
            )
    else:
        if prefer_arrow:
            candidates.extend(
                [
                    ("databricks-spark-arrow", _open_spark),
                    ("databricks-sql-arrow", _open_sql_connector),
                    ("databricks-sdk-arrow", _open_sdk_arrow),
                    ("databricks-rest-arrow", _open_rest_arrow),
                ]
            )
        if allow_odbc_fallback:
            if prefer_arrow:
                candidates.append(("arrow-odbc", _open_arrow_odbc))
            candidates.append(("pyodbc", _open_pyodbc))

    attempted: list[str] = []
    errors: list[str] = []
    for name, opener in candidates:
        attempted.append(name)
        try:
            conn = cast(DatabricksConnector, opener())
            conn.attempted_transports = tuple(attempted)
            if errors:
                conn.fallback_reason = "; ".join(errors)
            return conn
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    detail = "\n  - ".join(errors) if errors else "no matching transports"
    raise RuntimeError(
        f"Failed to connect to Databricks across transports {attempted}:\n  - {detail}\n"
        "Set DATABRICKS_HOST + DATABRICKS_TOKEN + DATABRICKS_WAREHOUSE_ID, pass an active SparkSession, "
        "or install `pip install event-jepa-cube[databricks]`."
    )


def connect_lakebase(
    host: str,
    database: str = "databricks_postgres",
    *,
    user: str | None = None,
    password: str | None = None,
    port: int = 5432,
    sslmode: str = "require",
    instance_name: str | None = None,
    workspace_client: Any | None = None,
    prefer_arrow: bool = True,
    allow_odbc_fallback: bool = True,
) -> DatabaseConnector:
    """Connect to Databricks Lakebase (managed Postgres) via Arrow-first Postgres -> ODBC fallback.

    When *password* is omitted and *workspace_client* + *instance_name* are supplied, automatically
    mints a short-lived Lakebase OAuth credential via ``workspace_client.database.generate_database_credential``.
    """
    eff_pwd = password
    if eff_pwd is None and workspace_client is not None and instance_name is not None:
        import uuid

        cred = workspace_client.database.generate_database_credential(
            request_id=str(uuid.uuid4()),
            instance_names=[instance_name],
        )
        eff_pwd = getattr(cred, "token", None)

    eff_user = user or os.environ.get("PGUSER") or "databricks"
    auth_part = f"{eff_user}:{eff_pwd}@" if eff_pwd else f"{eff_user}@"
    pg_uri = f"postgresql://{auth_part}{host}:{port}/{database}?sslmode={sslmode}"
    return connect(pg_uri, prefer_arrow=prefer_arrow, allow_odbc_fallback=allow_odbc_fallback)


# ----------------------------------------------------------------------
# Distributed Spark Arrow Scoring (mapInArrow)
# ----------------------------------------------------------------------


def score_spark_dataframe(
    model: Any,
    spark_df: Any,
    *,
    keep_columns: bool = True,
) -> Any:
    """Score a PySpark / Databricks Connect DataFrame in parallel using zero-copy ``mapInArrow``.

    Works with both fitted ``TailFlow`` and zero-shot ``CompiledTableFlow`` (``HyperTailFlow``)
    models. Appends ``prediction``, ``log_prob``, ``anomaly_score``, and per-class ``prob_*``
    columns natively as Arrow batches on every Spark executor.
    """
    if not hasattr(spark_df, "mapInArrow"):
        raise TypeError(
            f"Expected a PySpark/Databricks Connect DataFrame supporting mapInArrow, got {type(spark_df).__name__}"
        )

    # Build output Spark DDL schema cleanly without requiring pyspark import at module load
    in_fields: list[str] = []
    if keep_columns and hasattr(spark_df, "dtypes"):
        for col_name, dtype_str in spark_df.dtypes:
            in_fields.append(f"`{col_name}` {dtype_str}")

    extra_fields: list[str] = []
    classes = getattr(model, "classes_", None)
    if classes is None:
        classes = getattr(model, "classes", None)
    num_classes = getattr(getattr(model, "config", None), "num_classes", 0) or getattr(model, "num_classes", 0)
    if num_classes >= 2:
        pred_type = "string" if (classes is not None and len(classes) > 0 and isinstance(classes[0], str)) else "bigint"
        extra_fields.append(f"`prediction` {pred_type}")
    elif getattr(model, "evt_detector", None) is not None:
        extra_fields.append("`prediction` boolean")

    extra_fields.append("`log_prob` double")
    extra_fields.append("`anomaly_score` double")
    if num_classes >= 2:
        labels = classes.tolist() if classes is not None else list(range(num_classes))
        for idx, lbl in enumerate(labels):
            safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(lbl)).strip("_") or str(idx)
            extra_fields.append(f"`prob_{safe}` double")
    if getattr(model, "evt_detector", None) is not None:
        extra_fields.append("`evt_p_value` double")
        extra_fields.append("`evt_surprise_bits` double")

    output_ddl = ", ".join([*in_fields, *extra_fields])

    def _score_batches(batch_iter: Iterator[pa.RecordBatch]) -> Iterator[pa.RecordBatch]:
        for batch in batch_iter:
            if batch.num_rows == 0:
                continue
            scored_tbl = model.predict_arrow(batch, keep_columns=keep_columns)
            yield from scored_tbl.to_batches()

    return spark_df.mapInArrow(_score_batches, schema=output_ddl)


# ----------------------------------------------------------------------
# MLflow & Unity Catalog Model Registry pyfunc Wrapper
# ----------------------------------------------------------------------


class TailFlowMLflowModel:
    """MLflow ``pyfunc`` wrapper for ``TailFlow`` compatible with Unity Catalog & Model Serving.

    Subclasses ``mlflow.pyfunc.PythonModel`` automatically when MLflow is installed, while
    remaining importable and directly testable without MLflow.
    """

    def __init__(self, model: Any | None = None, *, device: str = "cpu") -> None:
        self._model = model
        self._device = device

    def load_context(self, context: Any) -> None:
        from .tail_flow import TailFlow

        ckpt_path = context.artifacts["tailflow_checkpoint"]
        self._model = TailFlow.load(ckpt_path, device=self._device)

    def predict(self, context: Any, model_input: Any, params: dict[str, Any] | None = None) -> Any:
        if self._model is None:
            raise RuntimeError("TailFlowMLflowModel has not been loaded. Call load_context() or pass a fitted model.")
        keep_cols = bool((params or {}).get("keep_columns", False))
        out_arrow = self._model.predict_arrow(model_input, keep_columns=keep_cols)
        if type(model_input).__name__ == "DataFrame" or _try_import("pandas") is not None:
            return out_arrow.to_pandas()
        return out_arrow.to_pydict()


def log_tailflow_to_mlflow(
    model: Any,
    *,
    artifact_path: str = "tailflow",
    registered_model_name: str | None = None,
    input_example: Any | None = None,
    use_unity_catalog: bool = True,
    pip_requirements: Sequence[str] | None = None,
) -> Any:
    """Package and log a fitted ``TailFlow`` model to MLflow / Databricks Unity Catalog Registry.

    Args:
        model: Fitted ``TailFlow`` instance.
        artifact_path: MLflow artifact directory name (default ``"tailflow"``).
        registered_model_name: Optional 3-level UC model name (``"catalog.schema.model_name"``).
        input_example: Optional sample Arrow table / DataFrame / NumPy batch for signature inference.
        use_unity_catalog: Sets ``mlflow.set_registry_uri("databricks-uc")`` when registering a
            3-level ``catalog.schema.model`` name (default ``True``).
        pip_requirements: Optional explicit pip requirements list for Databricks Model Serving.
    """
    mlflow = _try_import("mlflow")
    if mlflow is None:
        raise ImportError("MLflow is required for log_tailflow_to_mlflow(). Install with: pip install mlflow")

    if use_unity_catalog and registered_model_name and registered_model_name.count(".") == 2:
        mlflow.set_registry_uri("databricks-uc")

    pyfunc_base: Any = mlflow.pyfunc.PythonModel

    class _PyFuncWrapper(pyfunc_base):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self._inner = TailFlowMLflowModel()

        def load_context(self, context: Any) -> None:
            self._inner.load_context(context)

        def predict(self, context: Any, model_input: Any, params: dict[str, Any] | None = None) -> Any:
            return self._inner.predict(context, model_input, params=params)

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt = Path(tmpd) / "tailflow.pt"
        model.save(ckpt)

        example_pd: Any | None = None
        signature: Any | None = None
        if input_example is not None:
            ex_tbl = coerce_to_arrow(input_example) if not hasattr(input_example, "dtype") else None
            if ex_tbl is not None:
                example_pd = ex_tbl.to_pandas() if _try_import("pandas") is not None else ex_tbl.to_pydict()
            else:
                example_pd = input_example
            pred_sample = TailFlowMLflowModel(model).predict(None, example_pd)
            infer_sig = getattr(getattr(mlflow, "models", None), "infer_signature", None)
            if infer_sig is not None:
                signature = infer_sig(example_pd, pred_sample)

        reqs = list(pip_requirements) if pip_requirements is not None else ["event-jepa-cube[torch,numpy]"]
        return mlflow.pyfunc.log_model(
            artifact_path=artifact_path,
            python_model=_PyFuncWrapper(),
            artifacts={"tailflow_checkpoint": str(ckpt)},
            input_example=example_pd,
            signature=signature,
            registered_model_name=registered_model_name,
            pip_requirements=reqs,
        )


__all__ = [
    "DatabricksConfig",
    "DatabricksConnector",
    "DatabricksTableRef",
    "TailFlowMLflowModel",
    "available_databricks_drivers",
    "connect_databricks",
    "connect_lakebase",
    "log_tailflow_to_mlflow",
    "quote_uc_identifier",
    "score_spark_dataframe",
]
