"""Live Zero-Torch JCube Interactive Visual Workbench Server.

Serves the interactive JCube visual capabilities studio over local HTTP
(``127.0.0.1``) using **only Python stdlib** (``http.server`` — zero FastAPI,
zero ``python-multipart``, zero PyTorch) so any user can:

- Drag-and-drop or upload a **database** (``.duckdb``, ``.sqlite``, ``.sqlite3``, ``.db``)
- Drag-and-drop or upload a **dataset file** (``.parquet``, ``.csv``, ``.csv.gz``,
  ``.tsv``, ``.json``, ``.jsonl``, ``.arrow``, ``.ipc``, ``.feather``)
- Drag-and-drop or select an **entire folder of data files** (auto-mounted as
  a relational multi-table database with automatic PK/FK discovery!)
- Or run immediately on real local datasets / paths without copying large files

and inspect live pure-Rust embeddings, column signatures, heavy-tail profiles,
Burst-SPOT streaming EVT, zero-torch ``HyperTailFlow`` top anomalies, causal
graph truncation, DigitalTwin, and Event-JEPA-Cube results in real time.

Usage::

    python examples/visual_workbench.py --port 8765 --open
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.types as pat

import event_jepa_cube as jc
from event_jepa_cube.digital_twin import DigitalTwin
from event_jepa_cube.materializer import Materializer
from event_jepa_cube.universal_materialize import _open_source

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from visual_capabilities_tutorial import (  # noqa: E402
    _project_2d_svd,
    build_tutorial_html,
    run_all_capabilities,
)
from zeroshot_pillars import (  # noqa: E402
    discover_classification_targets,
    run_zeroshot_classification,
    run_zeroshot_density_estimation,
    run_zeroshot_forecasting,
)

MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MiB per file
MAX_SESSION_FILES = 200
MAX_ACTIVE_SESSIONS = 8

_SESSIONS_LOCK = threading.Lock()
_SESSIONS: OrderedDict[str, Path] = OrderedDict()


def _cleanup_all_sessions() -> None:
    with _SESSIONS_LOCK:
        for path in _SESSIONS.values():
            shutil.rmtree(path, ignore_errors=True)
        _SESSIONS.clear()


atexit.register(_cleanup_all_sessions)


def create_upload_session() -> tuple[str, Path]:
    """Allocate a clean temporary directory for one browser upload session."""
    sid = uuid.uuid4().hex[:16]
    root = Path(tempfile.mkdtemp(prefix=f"jcube_wb_{sid}_")).resolve()
    with _SESSIONS_LOCK:
        _SESSIONS[sid] = root
        while len(_SESSIONS) > MAX_ACTIVE_SESSIONS:
            _, evicted = _SESSIONS.popitem(last=False)
            shutil.rmtree(evicted, ignore_errors=True)
    return sid, root


def get_upload_session(sid: str) -> Path | None:
    with _SESSIONS_LOCK:
        path = _SESSIONS.get(sid)
        if path is not None and path.is_dir():
            _SESSIONS.move_to_end(sid)
            return path
    return None


def safe_session_target(session_dir: Path, relpath: str) -> Path:
    """Resolve *relpath* strictly inside *session_dir* (rejects traversal/NUL/absolute)."""
    if not relpath or "\x00" in relpath:
        raise ValueError("Invalid filename")
    raw = relpath.replace("\\", "/").lstrip("/")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Path traversal rejected: {relpath!r}")
    # Keep nesting shallow and clean
    if len(parts) > 4:
        parts = parts[-4:]
    target = (session_dir / Path(*parts)).resolve()
    base = session_dir.resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError(f"Upload path escapes session root: {relpath!r}")
    return target


def discover_local_presets() -> list[dict[str, Any]]:
    """Discover real challenging multi-table ERP databases & benchmark datasets on disk."""
    presets: list[dict[str, Any]] = []
    erp_dir = REPO_ROOT / "data" / "public_benchmarks" / "erp"
    candidates = [
        (
            "northwind_erp",
            "Northwind Order-to-Cash ERP (13 Tables)",
            "Enterprise ERP · Order-to-Cash & Inventory",
            "RECOMMENDED · 13 TABLES",
            (
                "625,889 rows across 13 tables & 13 FKs (Orders, Order Details, Products, Suppliers, "
                "self-FK HR hierarchy). All insights live: 0.95 AUC 0-shot, +3.9 nats tail gain, 88% P80 forecast."
            ),
            erp_dir / "northwind_erp.sqlite",
            "database",
        ),
        (
            "adventureworks_erp",
            "Microsoft AdventureWorks ERP (13 Tables)",
            "Enterprise ERP · Manufacturing & B2B Sales",
            "LEGACY ERP · CP1252",
            (
                "13 B2B tables & 12 FKs with legacy Latin-1/CP1252 text & mixed SQLite types. "
                "Auto-repaired ingest, +2.87 nats tail gain, 0.77 AUC categorization, 6,422 causal leaks blocked."
            ),
            erp_dir / "adventureworks_erp.sqlite",
            "database",
        ),
        (
            "tpch_erp",
            "Global Supply Chain ERP (TPC-H · 8 Tables)",
            "Enterprise ERP · Global Supply Chain",
            "5-HOP FKS · 174K ROWS",
            (
                "173,745 rows in non-default erp.* schema with composite PKs & 5-hop FK chains "
                "(lineitem → orders → customer → nation → region). 350k edges/s pure Rust + revenue forecasting."
            ),
            erp_dir / "tpch_supply_chain_erp.duckdb",
            "database",
        ),
        (
            "chinook_erp",
            "Digital Billing & Catalog ERP (Chinook · 11 Tables)",
            "Subscription Billing & Catalog ERP",
            "11 TABLES · 0.999 AUC",
            (
                "11 tables & 11 FKs (Invoice, InvoiceLine, Track, Customer, Employee). "
                "0.999 ROC-AUC 0-shot catalog classification with FK label resolution & +3.1 to +56.8 nats tail gain."
            ),
            erp_dir / "chinook_billing_erp.sqlite",
            "database",
        ),
        (
            "sakila_erp",
            "Multi-Store Rental Operations ERP (Sakila · 21 Tables)",
            "Retail & Multi-Store Operations ERP",
            "21 TABLES · 22 FKS",
            (
                "Complex 21-table / 22-FK store, inventory, rental, payment, staff & catalog DB. "
                "12,945 edges, 4,872 future leaks blocked, payment forecasting (79% P80) & EventJEPA timelines."
            ),
            erp_dir / "sakila_operations_erp.sqlite",
            "database",
        ),
        (
            "eicu_demo",
            "Clinical Hospital Folder (eICU · 4 .csv.gz)",
            "Healthcare Multi-Table Folder",
            "4-FILE FOLDER · +31 NATS",
            (
                "Drop-in folder of 4 raw .csv.gz tables (patient, diagnosis, lab, medication): "
                "auto-discovers joins with zero SQL, +31.3 nats tail-risk protection, and 0.91 AUC 0-shot scoring."
            ),
            REPO_ROOT / "data" / "public_benchmarks" / "eicu_demo",
            "folder",
        ),
        (
            "etth1",
            "Grid Asset Telemetry (ETTh1 · 17K Hours)",
            "Energy & Industrial IoT",
            "7 CHANNELS · 92% P80",
            (
                "17,420 hourly transformer readings: instant 0-shot forecasting (92% P80 risk cones), "
                "0.815 AUC high-load classification, Burst-SPOT outage alerts, and causal audit."
            ),
            REPO_ROOT / "data" / "public_benchmarks" / "ett" / "ETTh1.csv",
            "dataset",
        ),
        (
            "winequality",
            "Product Quality Grading (UCI Wine · 6-Class)",
            "Manufacturing & QA",
            "6-CLASS QA · <0.5s",
            (
                "4,898 physicochemical lab batches: 6-grade 0-shot quality classification "
                "(0.78 AUC, 0.068 ECE) and heavy-tail density scoring with zero training loops."
            ),
            REPO_ROOT / "data" / "public_benchmarks" / "uci" / "winequality-white.csv",
            "dataset",
        ),
    ]
    for pid, label, sector, badge, desc, path, kind in candidates:
        if path.exists():
            presets.append(
                {
                    "id": pid,
                    "label": label,
                    "sector": sector,
                    "badge": badge,
                    "description": desc,
                    "path": str(path),
                    "kind": kind,
                }
            )
    return presets


def _resolve_preset_path(preset_id: str) -> Path | None:
    for item in discover_local_presets():
        if item["id"] == preset_id:
            return Path(item["path"])
    return None


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _serialize_cell(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, float):
        return f"{val:.4g}" if math.isfinite(val) else "NaN"
    if isinstance(val, (bytes, bytearray, memoryview)) or (isinstance(val, str) and len(val) >= 24):
        info = jc.inspect_media_blob(val)
        if info is not None:
            uri = info.to_data_uri(max_bytes=64_000)
            if uri is not None:
                return {"__media_thumb__": uri, "label": info.summary_label, "sha": info.short_hash}
            return f"[{info.summary_label} · #{info.short_hash}]"
        if isinstance(val, (bytes, bytearray, memoryview)):
            return f"[BINARY · {len(val):,} B]"
    text = str(val)
    return text[:60] + ("..." if len(text) > 60 else "")


def build_executive_brief(report: dict[str, Any]) -> dict[str, Any]:
    """Generate a plain-English, business-centric narrative explaining what ran and why it matters."""
    src = str(report.get("source_label", "your dataset"))
    n_tables = int(report.get("n_tables", 0))
    n_edges = int(report.get("n_edges", 0))
    n_nodes = int(report.get("n_nodes", 0))
    elapsed_ms = float(report.get("elapsed_ms", 0.0))
    elapsed_txt = f"{elapsed_ms / 1000.0:.2f}s" if elapsed_ms >= 1000 else f"{elapsed_ms:.0f} ms"
    edges_per_sec = int(report.get("rust_edges_per_sec", 0))
    tables = report.get("tables") or []
    total_rows = sum(int(t.get("rows", 0)) for t in tables)
    total_fks = sum(len(t.get("fks") or []) for t in tables)

    d = report.get("zeroshot_density")
    c = report.get("zeroshot_classification")
    f_list = report.get("zeroshot_forecasts") or []
    f0 = f_list[0] if f_list else None
    cc = report.get("causal_check") or {}
    topo = report.get("erp_topology") or {}
    max_depth = int(topo.get("max_join_depth", 0))

    headline = (
        f"Analyzed {src} ({total_rows:,} rows across {n_tables} table{'s' if n_tables != 1 else ''}"
        + (f", {total_fks} FKs, {max_depth}-hop joins" if total_fks > 0 else "")
        + f") in {elapsed_txt} on CPU with zero PyTorch and zero manual setup."
    )

    hub_names = ", ".join(h["table"] for h in (topo.get("hub_tables") or [])[:3])
    what_happened: list[str] = [
        (
            f"Automatic Multi-Table Mapping: Discovered {n_tables} table{'s' if n_tables != 1 else ''}, "
            f"{total_fks} cross-table relationship{'s' if total_fks != 1 else ''}"
            + (f" (hubs: {hub_names})" if hub_names else "")
            + f", and built a {n_edges:,}-edge knowledge graph ({n_nodes:,} entities) with zero hand-written SQL."
        ),
    ]
    if d:
        scft = d.get("scft_diagnostics") or {}
        fam_lbl = d.get("selected_family_label") or d.get("selected_family") or "Heavy-Tail"
        kap_v = float(scft.get("kappa_100", 0.0))
        neq_v = scft.get("equivalent_gaussian_n30")
        neq_txt = (
            f", Taleb kappa={kap_v:.2f} (N_eq={neq_v:,.0f} vs 30 Gaussian)" if neq_v is not None and neq_v > 35 else ""
        )
        what_happened.append(
            f"Taleb SCFT Tail-Family Calibration: Competed Pareto/GPD, Lognormal, and Student-t against "
            f"Gaussian across {d['dim']} numeric signals on '{d['table']}' ({d.get('copula', 'Sklar copula')}) — "
            f"selected {fam_lbl} for '{d['plot_feature']}'{neq_txt}."
        )
    if c:
        what_happened.append(
            f"Instant 0-Shot Classification: Predicted '{c['table']}.{c['target_column']}' across "
            f"{len(c['classes'])} outcome classes ({c['n_test']} held-out records) with 0 training epochs."
        )
    if f0:
        what_happened.append(
            f"Probabilistic Forecasting: Rolled out {f0['horizon']} future steps on '{f0['channel']}' "
            f"in pure Rust with causally calibrated P05–P95 uncertainty bands."
        )
    mi = report.get("media_intelligence")
    if mi:
        cols_txt = ", ".join(mi.get("columns") or [])
        what_happened.append(
            f"Multimodal Media Embeddings: Decoded {mi['total_assets']:,} embedded images/BLOBs across "
            f"{cols_txt} into {mi['embedding_dim']}D zero-torch visual embeddings + SHA-256 content-dedup graph edges."
        )

    why_good: list[dict[str, str]] = [
        {
            "label": "Time-to-Value (Zero ETL)",
            "metric": f"{elapsed_txt} end-to-end",
            "detail": (
                f"Replaced days of schema mapping and feature joins with instant automated discovery "
                f"and {edges_per_sec:,} edges/sec pure-Rust CPU training (no GPU cluster needed)."
            ),
        },
    ]
    if d:
        tg = float(d["extreme_tail_ll_gain"])
        dl = float(d["delta_nll_vs_gaussian"])
        scft = d.get("scft_diagnostics") or {}
        fam_lbl = d.get("selected_family_label") or "Heavy-Tail SCFT"
        kap_v = float(scft.get("kappa_100", 0.0))
        neq_v = scft.get("equivalent_gaussian_n30")
        sh_m = scft.get("shadow_tail_mean")
        emp_m = scft.get("empirical_tail_mean")
        shadow_txt = (
            f" Pareto Shadow Tail Mean ({sh_m:,.2f}) vs naive sample tail mean ({emp_m:,.2f})."
            if (sh_m is not None and emp_m is not None and abs(sh_m - emp_m) > 1e-3)
            else ""
        )
        neq_part = f" Taleb N_eq(30)={neq_v:,.0f} (kappa={kap_v:.2f})." if neq_v is not None and neq_v > 35 else ""
        why_good.append(
            {
                "label": f"Taleb SCFT Risk Law ({fam_lbl.split(' ')[0]})",
                "metric": f"{dl:+.2f} nats vs Gauss · {tg:+.2f} tail",
                "detail": (
                    f"Bell-curve Gaussian models misprice Extremistan shocks. Selecting {fam_lbl} improves held-out "
                    f"density by {dl:+.2f} nats/row ({tg:+.2f} on top-10% extremes, PIT KS={d['pit_ks_uniformity']})."
                    f"{neq_part}{shadow_txt}"
                ),
            }
        )
    if c:
        auc_txt = f"ROC-AUC {c['roc_auc']:.3f}" if c.get("roc_auc") is not None else f"{c['accuracy'] * 100:.1f}% Acc"
        why_good.append(
            {
                "label": "Day-1 Decision Scoring",
                "metric": f"{auc_txt} · 0 grad steps",
                "detail": (
                    f"Delivers {c['accuracy'] * 100:.1f}% accuracy and {c['ece']:.3f} calibration error (ECE) "
                    f"on '{c['target_column']}' immediately—no hyperparameter tuning or GPU training jobs."
                ),
            }
        )
    if f0:
        why_good.append(
            {
                "label": "Honest Planning Uncertainty",
                "metric": f"{f0['coverage_80'] * 100:.0f}% P80 / {f0['coverage_90'] * 100:.0f}% P90",
                "detail": (
                    f"Held-out future points fall inside the P80/P90 risk envelope on '{f0['channel']}' "
                    f"(MAE {f0['mae']}), giving operations realistic safety margins instead of single-line guesses."
                ),
            }
        )
    if cc.get("has_temporal_edges"):
        why_good.append(
            {
                "label": "Zero Future-Leakage Audit",
                "metric": f"{int(cc.get('future_edges_blocked', 0)):,} future links blocked",
                "detail": (
                    f"Verified strict chronological cutoff at {cc.get('median_cutoff_iso')} so backtests "
                    f"cannot silently cheat using post-event data—preventing costly production surprises."
                ),
            }
        )
    if mi:
        top_dup = (mi.get("duplicate_clusters") or [None])[0]
        if top_dup and int(top_dup["count"]) >= 2:
            why_good.append(
                {
                    "label": "Catalog Image Hygiene & SKU Linking",
                    "metric": f"{mi['unique_hashes']} unique / {mi['total_assets']} photos",
                    "detail": (
                        f"Detected {top_dup['count']} records sharing identical media hash #{top_dup['sha256']} "
                        f"({top_dup['share_pct']:.1f}% of catalog) plus automatic cross-SKU visual linking—zero GPU."
                    ),
                }
            )
        else:
            why_good.append(
                {
                    "label": "Zero-Torch Visual Asset Embeddings",
                    "metric": f"{mi['total_assets']} assets · {mi['embedding_dim']}D vectors",
                    "detail": (
                        f"Turned raw binary image BLOBs into {mi['embedding_dim']}D visual similarity vectors and "
                        f"SHA-256 graph links on CPU with zero PyTorch or external vision dependencies."
                    ),
                }
            )

    # Pillar-specific plain-English explainers ("What's happening" + "Why it's good")
    if d:
        scft_d = d.get("scft_diagnostics") or {}
        fam_lbl = d.get("selected_family_label") or "Heavy-Tail SCFT"
        kap_v = float(scft_d.get("kappa_100", 0.0))
        neq_v = scft_d.get("equivalent_gaussian_n30")
        neq_clause = (
            f" Taleb's kappa={kap_v:.2f} shows you need ~{neq_v:,.0f} samples for an average "
            f"to match 30 Gaussian draws."
            if (neq_v is not None and neq_v > 35)
            else f" Taleb's kappa={kap_v:.2f} confirms how fast averages converge on '{d['plot_feature']}'."
        )
        d_what = (
            f"Following Taleb's Statistical Consequences of Fat Tails (SCFT), JCube fits Pareto/GPD (emerald), "
            f"Lognormal (purple), and Student-t (blue) strictly on training data against a Gaussian bell curve "
            f"(dashed amber), selecting {fam_lbl} for '{d['plot_feature']}' and auditing exact analytical PIT u=F(x)."
        )
        d_why = (
            f"Using a Gaussian model on fat-tailed ERP/operational metrics hides catastrophic tail risk. "
            f"Here JCube's SCFT triad beats Gaussian by {d['delta_nll_vs_gaussian']:+.2f} nats/row overall "
            f"({d['extreme_tail_ll_gain']:+.2f} on top-10% shocks, PIT KS={d['pit_ks_uniformity']}).{neq_clause}"
        )
    else:
        d_what = (
            "Competes Pareto/GPD, Lognormal, and Student-t against a Gaussian bell curve to find the true risk law."
        )
        d_why = "Prevents underpricing rare, high-impact operational or financial shocks."
    d_note = {"what": d_what, "why": d_why}
    c_note = {
        "what": (
            f"Scores every record in '{c['table']}' into {len(c['classes'])} classes of '{c['target_column']}' using "
            f"closed-form Marginal PIT + Student-t Bayes posteriors—zero gradient descent, zero model training."
            if c
            else "Assigns calibrated class probabilities to records without running a training loop."
        ),
        "why": (
            f"Gives teams instant triage, QA grading, or risk routing on Day 1 (ROC-AUC "
            f"{c['roc_auc']:.3f}, ECE {c['ece']:.3f}). Dots hugging the diagonal reliability line mean "
            f"a predicted 80% probability truly happens ~80% of the time—crucial for automated decisions."
            if c and c.get("roc_auc") is not None
            else "Delivers calibrated decision probabilities immediately without costly training pipelines."
        ),
    }
    f_note = {
        "what": (
            f"Takes historical '{f0['channel']}', holds out the final {f0['horizon']} real steps as a blind test, "
            f"and forecasts the median trajectory (blue) plus P10–P90 and P05–P95 heavy-tail risk cones in pure Rust."
            if f0
            else "Forecasts future numeric trajectories with calibrated upper/lower risk intervals in pure Rust."
        ),
        "why": (
            f"Single-number forecasts fail whenever demand or load spikes. Here {f0['coverage_80'] * 100:.0f}% of real "
            f"future outcomes land inside the P80 band (green dots) with zero lookahead—letting planners size "
            f"inventory, grid capacity, or staffing buffers accurately."
            if f0
            else "Gives operations teams calibrated upper and lower planning bounds instead of fragile guesses."
        ),
    }

    return {
        "headline": headline,
        "what_happened": what_happened,
        "why_it_is_good": why_good[:4],
        "pillar_notes": {
            "density": d_note,
            "classification": c_note,
            "forecast": f_note,
        },
    }


def analyze_user_source(
    source: str | Path,
    *,
    label: str | None = None,
    max_rows_per_table: int = 500,
    dim: int = 16,
    epochs: int = 5,
    tenant_column: str | None = None,
    scope_filter: str | None = None,
    target_column: str | None = None,
    forecast_column: str | None = None,
) -> dict[str, Any]:
    """Run all applicable zero-torch JCube capabilities live on ANY user DB, file, or folder."""
    t0 = time.perf_counter()
    src_path = Path(source)
    source_label = label or src_path.name or str(source)
    max_rows = max(20, min(int(max_rows_per_table), 10_000))
    ml_rows = max(max_rows, 1200)
    ml_rows = min(ml_rows, 2000)
    emb_dim = max(4, min(int(dim), 64))
    n_epochs = max(1, min(int(epochs), 12))

    eff_tenant = (tenant_column or "").strip() or None
    eff_filter = (scope_filter or "").strip() or None
    eff_target = (target_column or "").strip() or None
    eff_forecast = (forecast_column or "").strip() or None
    if eff_filter and not eff_tenant:
        raise ValueError("scope_filter requires tenant_column")

    # 1. Universal Schema Discovery & Graph Materialization
    mat = jc.materialize_database_graph(
        src_path,
        id_format="scoped",
        tenant_column=eff_tenant,
        scope_filter=eff_filter,
        max_rows_per_table=max_rows,
        null_timestamp_policy="drop",
    )
    schema = mat.schema

    # Inspect tables, sample rows, column signatures, heavy-tail profiles, and numeric streams
    db_conn, mem_tables, owns_db, _, _ = _open_source(src_path, read_only=True)
    table_cards: list[dict[str, Any]] = []
    tail_profiles: list[dict[str, Any]] = []
    evt_channels: list[dict[str, Any]] = []
    htf_summary: dict[str, Any] | None = None
    ml_tables_pool: list[tuple[str, pa.Table, list[str], bool, set[str], set[str]]] = []
    all_sample_tables: dict[str, pa.Table] = {}
    tspec_by_qname: dict[str, Any] = {}
    col_sig_total = 0
    placeholders_total = 0
    candidate_tenant_cols: set[str] = set()
    distinct_schemas = {t.schema for t in schema.tables}
    multi_schema = len(distinct_schemas) > 1 or any(s not in ("", "main", "public") for s in distinct_schemas)

    try:
        for tspec in schema.tables:
            for cspec in tspec.columns:
                if cspec.role in ("categorical", "identifier"):
                    low = cspec.name.lower()
                    if any(k in low for k in ("tenant", "org", "source_db", "hospital", "company", "site", "region")):
                        candidate_tenant_cols.add(cspec.name)

            # Query bounded sample table for live analytics (larger slice for ML pillars)
            sample_tbl: pa.Table
            if mem_tables is not None:
                sample_tbl = mem_tables[tspec.name].slice(0, ml_rows)
            else:
                assert db_conn is not None
                use_sch = multi_schema and db_conn.scheme not in ("sqlite", "duckdb-file")
                sql_ref = db_conn.sql_table_ref(tspec.name, schema=tspec.schema if use_sch else None)
                order_sql = ""
                if tspec.timestamp_column:
                    q_ts = db_conn.quote_identifier(tspec.timestamp_column)
                    order_sql = f" ORDER BY {q_ts}"
                try:
                    sample_tbl = db_conn.query(f"SELECT * FROM {sql_ref}{order_sql} LIMIT {ml_rows}")
                except Exception:
                    sample_tbl = db_conn.query(f"SELECT * FROM {sql_ref} LIMIT {ml_rows}")

            # Preview rows (first 5 rows, up to 8 columns, always including detected media columns)
            preview_cols = list(sample_tbl.column_names[:8])
            for mc in tspec.media_columns:
                if mc in sample_tbl.column_names and mc not in preview_cols:
                    preview_cols.append(mc)
            preview_rows = [
                [_serialize_cell(sample_tbl.column(c)[i].as_py()) for c in preview_cols]
                for i in range(min(5, sample_tbl.num_rows))
            ]

            table_cards.append(
                {
                    "name": tspec.qualified_name,
                    "rows": tspec.row_count if tspec.row_count is not None else sample_tbl.num_rows,
                    "sampled_rows": sample_tbl.num_rows,
                    "pk": list(tspec.primary_key) or ["(row_id)"],
                    "fks": [
                        f"{','.join(fk.from_columns)} -> {fk.to_table}"
                        + (" (declared)" if fk.declared else " (inferred)")
                        for fk in tspec.foreign_keys
                    ],
                    "timestamp": tspec.timestamp_column,
                    "numeric": tspec.numeric_column,
                    "text_cols": list(tspec.text_columns),
                    "media_cols": list(tspec.media_columns),
                    "n_cols": len(tspec.columns),
                    "preview_cols": preview_cols,
                    "preview_rows": preview_rows,
                }
            )

            # Pure-Rust Arrow C-Data 12-dim column signatures
            if sample_tbl.num_rows >= 4:
                try:
                    sigs = jc.table_column_signatures(sample_tbl)
                    if sigs:
                        col_sig_total += len(sigs)
                except Exception:
                    pass

            # Pure-Rust heavy-tail profiles & streaming Burst-SPOT channels on real non-key numeric columns
            pk_set = set(tspec.primary_key)
            fk_col_set = {c for fk in tspec.foreign_keys for c in fk.from_columns}
            pk_fk_set = pk_set | fk_col_set
            all_sample_tables[tspec.qualified_name] = sample_tbl
            all_sample_tables[tspec.name] = sample_tbl
            tspec_by_qname[tspec.qualified_name] = tspec

            num_cols_in_tbl: list[str] = []
            for fobj in sample_tbl.schema:
                dt = fobj.type
                low_fn = fobj.name.lower()
                if pat.is_floating(dt) or pat.is_integer(dt) or pat.is_decimal(dt):
                    if fobj.name not in pk_fk_set and not low_fn.endswith(("_id", "id", "_key", "key")):
                        num_cols_in_tbl.append(fobj.name)

            if sample_tbl.num_rows >= 24 and num_cols_in_tbl:
                ml_tables_pool.append(
                    (
                        tspec.qualified_name,
                        sample_tbl,
                        num_cols_in_tbl,
                        bool(tspec.timestamp_column),
                        pk_fk_set,
                        fk_col_set,
                    )
                )

            for col_n in num_cols_in_tbl[:6]:
                raw_vals = [_safe_float(v) for v in sample_tbl.column(col_n).to_pylist()]
                finite = [v for v in raw_vals if v is not None]
                if len(finite) < 30:
                    continue
                if sum(1 for v in finite if v > 0.0) >= 30 and len(tail_profiles) < 12:
                    try:
                        tp = jc.tail_profile_native(finite)
                    except Exception:
                        tp = None
                    if tp is not None:
                        tail_profiles.append(
                            {
                                "table": tspec.qualified_name,
                                "column": col_n,
                                "n": len(finite),
                                "regime": str(tp.get("regime", "unknown")),
                                "kappa": round(float(tp.get("kappa", 0.0)), 4),
                                "gpd_xi": round(float(tp.get("gpd_xi", 0.0)), 4),
                                "n_exceedances": int(tp.get("n_exceedances", 0)),
                                "min": round(min(finite), 3),
                                "median": round(float(np.median(finite)), 3),
                                "max": round(max(finite), 3),
                            }
                        )

                # Build live Streaming EVT trace (warmup first 32%, stream remaining 68%)
                if len(finite) >= 80 and len(set(finite)) > 5 and len(evt_channels) < 6:
                    # Cap visualization points cleanly at 360 while preserving order
                    series = finite[:360]
                    split_i = max(40, int(0.32 * len(series)))
                    warm = series[:split_i]
                    stream = series[split_i:]
                    win_sz = min(160, max(40, len(warm)))
                    arms_out: dict[str, Any] = {}
                    for arm_key, kw in (
                        (
                            "burst_spot",
                            {
                                "exclude_anomalies": True,
                                "exclude_alpha": 0.02,
                                "min_consecutive_to_exclude": 3,
                                "winsorize_alpha": 0.01,
                                "max_consecutive_exclusions": max(20, win_sz // 2),
                            },
                        ),
                        ("baseline_noex", {"exclude_anomalies": False}),
                        (
                            "legacy_hard_spot",
                            {"exclude_anomalies": True, "exclude_alpha": 0.05, "min_consecutive_to_exclude": 1},
                        ),
                    ):
                        try:
                            evt_r = jc.rolling_evt_calibrate_native(
                                warm,
                                stream,
                                window_size=win_sz,
                                refit_stride=16,
                                threshold_quantile=0.95,
                                alarm_alpha=0.05,
                                **kw,
                            )
                        except Exception:
                            evt_r = None
                        if evt_r is not None:
                            alarms = [1 if float(p) < 0.05 else 0 for p in evt_r["exceedance_probs"]]
                            ths = [
                                round(float(x), 3) if math.isfinite(float(x)) else None
                                for x in evt_r["alarm_thresholds"]
                            ]
                            arms_out[arm_key] = {
                                "thresholds": ths,
                                "alarms": alarms,
                                "n_alarms": int(sum(alarms)),
                                "flag_rate": round(sum(alarms) / max(len(alarms), 1), 4),
                            }
                    if arms_out:
                        evt_channels.append(
                            {
                                "label": f"{tspec.qualified_name}.{col_n}",
                                "warmup_len": len(warm),
                                "stream_scores": [round(v, 3) for v in stream],
                                "arms": arms_out,
                            }
                        )

            # Zero-torch HyperTailFlow scoring on the first table with >= 2 numeric columns & >= 40 rows
            if htf_summary is None and len(num_cols_in_tbl) >= 2 and sample_tbl.num_rows >= 40:
                try:
                    htf_cols = num_cols_in_tbl[:8]
                    htf_dict: dict[str, pa.Array] = {}
                    for cn in htf_cols:
                        vals_f = [_safe_float(v) for v in sample_tbl.column(cn).to_pylist()]
                        finite_cn = [v for v in vals_f if v is not None]
                        med = float(np.median(finite_cn)) if finite_cn else 0.0
                        htf_dict[cn] = pa.array([v if v is not None else med for v in vals_f], type=pa.float64())
                    htf_tbl = pa.table(htf_dict)
                    htf = jc.HyperTailFlow().meta_fit(synthetic_steps=160, seed=42)
                    scores_arr = htf.score_table(htf_tbl)
                    scores_list = [
                        float(x) if x is not None and math.isfinite(float(x)) else 0.0 for x in scores_arr.to_pylist()
                    ]
                    top_idx = np.argsort(-np.asarray(scores_list))[:8]
                    top_rows = []
                    for r_i in top_idx:
                        ri = int(r_i)
                        row_preview = {
                            c: _serialize_cell(sample_tbl.column(c)[ri].as_py()) for c in sample_tbl.column_names[:5]
                        }
                        top_rows.append(
                            {
                                "row_index": ri,
                                "anomaly_score": round(scores_list[ri], 4),
                                "values": row_preview,
                            }
                        )
                    htf_summary = {
                        "table": tspec.qualified_name,
                        "backend": htf.backend,
                        "n_rows": sample_tbl.num_rows,
                        "n_features": len(htf_cols),
                        "features": htf_cols,
                        "top_anomalies": top_rows,
                    }
                except Exception:
                    pass

            # Placeholder detection across categorical columns
            cat_cols = [c.name for c in tspec.columns if c.role == "categorical"]
            if len(cat_cols) >= 2 and sample_tbl.num_rows >= 20:
                try:
                    ph = jc.detect_placeholders_native(sample_tbl.column(cat_cols[0]), sample_tbl.column(cat_cols[1]))
                    if ph is not None:
                        placeholders_total += int(ph.num_rows)
                except Exception:
                    pass

        # DigitalTwin + Materializer + EventJEPA (graceful on non-temporal tabular files)
        jepa_summary: dict[str, Any] = {
            "twin_tables": len(schema.tables),
            "twin_rows": sum(c["rows"] for c in table_cards),
            "twin_fks": sum(len(t.foreign_keys) for t in schema.tables),
            "materializer_entities": 0,
            "materializer_events": 0,
            "jepa_repr_dim": 0,
            "cube_links": 0,
        }
        if db_conn is not None:
            if db_conn.scheme != "duckdb-folder":
                try:
                    with DigitalTwin(db_conn, tenant_column=eff_tenant) as twin:
                        snap = twin.build(profile_columns=False, discover_fks=False)
                        jepa_summary["twin_tables"] = snap.total_tables
                        jepa_summary["twin_rows"] = snap.total_rows
                except Exception:
                    pass
            try:
                with Materializer(db_conn, embedding_dim=16, tenant_column=eff_tenant) as mseq:
                    ttables = mseq.scan()
                    if ttables:
                        etype = ttables[0].entity_type
                        sres = mseq.materialize(etype, limit_entities=8, scope_filter=eff_filter)
                        jepa_summary["materializer_entities"] = sres.entities_found
                        jepa_summary["materializer_events"] = sres.total_events
                        if sres.timelines:
                            jepa = jc.EventJEPA(embedding_dim=16, num_levels=2)
                            cube = jc.EmbeddingCube()
                            cids: list[str] = []
                            for cid_k, tl_obj in list(sres.timelines.items())[:8]:
                                rep = jepa.process(tl_obj.sequence)
                                jepa_summary["jepa_repr_dim"] = len(rep)
                                cube.add_entity(jc.Entity(id=str(cid_k), embeddings={"timeline": rep}))
                                cids.append(str(cid_k))
                            rels = cube.discover_relationships(cids, threshold=0.3)
                            jepa_summary["cube_links"] = sum(len(v) for v in rels.values())
            except Exception:
                pass
    finally:
        if owns_db and db_conn is not None:
            db_conn.close()

    # 1b. Zero-Torch 0-Shot ML Pillars (Density Estimation, Classification, Probabilistic Forecasting)
    zeroshot_density: dict[str, Any] | None = None
    zeroshot_classification: dict[str, Any] | None = None
    classification_targets: list[dict[str, Any]] = []
    zeroshot_forecasts: list[dict[str, Any]] = []
    forecast_channels: list[str] = []

    if ml_tables_pool:
        # Helper: resolve FK integer lookup codes -> human-readable parent names (e.g. CategoryID -> 'Beverages')
        def _resolve_fk_label_map(tname: str, col_name: str) -> dict[str, str]:
            ts = tspec_by_qname.get(tname)
            if ts is None:
                return {}
            for fk in ts.foreign_keys:
                if len(fk.from_columns) == 1 and fk.from_columns[0] == col_name:
                    ref_tbl = all_sample_tables.get(fk.to_table)
                    if ref_tbl is None or ref_tbl.num_rows == 0 or ref_tbl.num_rows > 500:
                        return {}
                    ref_pk = fk.to_columns[0] if fk.to_columns else ref_tbl.column_names[0]
                    if ref_pk not in ref_tbl.column_names:
                        return {}
                    # Pick the best short human-readable string name column in the lookup table
                    name_col = None
                    for rf in ref_tbl.schema:
                        if rf.name != ref_pk and (pat.is_string(rf.type) or pat.is_large_string(rf.type)):
                            if any(tok in rf.name.lower() for tok in ("name", "title", "label", "desc", "type")):
                                name_col = rf.name
                                break
                            if name_col is None:
                                name_col = rf.name
                    if name_col is None:
                        return {}
                    lmap: dict[str, str] = {}
                    for k_v, n_v in zip(
                        ref_tbl.column(ref_pk).to_pylist(),
                        ref_tbl.column(name_col).to_pylist(),
                        strict=True,
                    ):
                        if k_v is not None and n_v is not None and str(n_v).strip():
                            lmap[str(k_v).strip()] = str(n_v).strip()[:28]
                    return lmap
            return {}

        # Pillar 1: 0-Shot Taleb SCFT Density Estimation (prefer large fact tables with continuous numeric measures)
        def _density_table_rank(
            item: tuple[str, pa.Table, list[str], bool, set[str], set[str]],
        ) -> tuple[int, int, int, int]:
            _, tbl_i, ncols_i, _, _, _ = item
            cont_cols = 0
            for cn in ncols_i[:10]:
                vals = [_safe_float(v) for v in tbl_i.column(cn).to_pylist()[:400]]
                fin = [v for v in vals if v is not None]
                if len(fin) >= 30 and len(set(fin)) >= 15:
                    cont_cols += 1
            return (1 if tbl_i.num_rows >= 150 else 0, min(cont_cols, 5), tbl_i.num_rows, min(len(ncols_i), 6))

        density_ranked = sorted(ml_tables_pool, key=_density_table_rank, reverse=True)
        for d_tname, d_tbl, d_ncols, _, _, _ in density_ranked:
            try:
                zeroshot_density = run_zeroshot_density_estimation(d_tbl, d_ncols, table_label=d_tname)
                if zeroshot_density is not None:
                    break
            except Exception:
                continue

        # Pillar 2: 0-Shot Classification across all tables (natural & FK-lookup balanced labels first)
        tbl_meta = {tname: (tbl, pk_fk, fk_cols) for tname, tbl, _, _, pk_fk, fk_cols in ml_tables_pool}
        target_pool: list[tuple[tuple[int, int, float, str], dict[str, Any]]] = []
        for c_tname, c_tbl, c_ncols, _, _, c_fk_cols in ml_tables_pool:
            if len(c_ncols) < 1:
                continue
            for cand in discover_classification_targets(c_tbl, fk_lookup_cols=c_fk_cols):
                feat_cnt = sum(1 for c in c_ncols if c != cand["column"])
                if feat_cnt < 1:
                    continue
                norm_ent = 0.5
                if not cand["binarized"]:
                    raw_col = [str(v).strip() for v in c_tbl.column(cand["column"]).to_pylist() if v is not None]
                    c_cnts: dict[str, int] = {}
                    for v in raw_col:
                        if v:
                            c_cnts[v] = c_cnts.get(v, 0) + 1
                    tot_c = sum(c_cnts.values())
                    if tot_c > 0 and len(c_cnts) >= 2:
                        ent = -sum((cnt / tot_c) * math.log(cnt / tot_c) for cnt in c_cnts.values())
                        norm_ent = ent / max(math.log(len(c_cnts)), 1e-9)
                tid = f"{c_tname}.{cand['column']}"
                entry = {
                    "id": tid,
                    "table": c_tname,
                    "column": cand["column"],
                    "n_classes": cand["n_classes"],
                    "binarized": cand["binarized"],
                }
                prio = (
                    2 if cand["binarized"] else (1 if cand.get("is_fk_lookup") else 0),
                    -min(feat_cnt, 10),
                    -round(norm_ent, 2),
                    tid,
                )
                target_pool.append((prio, entry))
        target_pool.sort(key=lambda pair: pair[0])
        classification_targets = [entry for _, entry in target_pool[:16]]

        if classification_targets:
            chosen_t = classification_targets[0]
            if eff_target:
                for cand_t in classification_targets:
                    if eff_target in (cand_t["id"], cand_t["column"]):
                        chosen_t = cand_t
                        break
            try:
                c_tbl_sel, c_excl, c_fks = tbl_meta[chosen_t["table"]]
                fk_lmap = _resolve_fk_label_map(chosen_t["table"], chosen_t["column"])
                zeroshot_classification = run_zeroshot_classification(
                    c_tbl_sel,
                    target_column=chosen_t["column"],
                    table_label=chosen_t["table"],
                    exclude_feature_cols=c_excl,
                    fk_lookup_cols=c_fks,
                    label_map=fk_lmap,
                )
            except Exception:
                zeroshot_classification = None

        # Pillar 3: 0-Shot Probabilistic Forecasting (prefer timestamp-ordered tables & real continuous measures)
        fc_candidates: list[tuple[tuple[int, int, int, str], str, list[float]]] = []
        fc_ranked = sorted(ml_tables_pool, key=lambda item: (0 if item[3] else 1, -item[1].num_rows))
        for tbl_rank, (f_tname, f_tbl, f_ncols, _, _, _) in enumerate(fc_ranked):
            non_id_cols = [
                c
                for c in f_ncols
                if c.lower() not in ("id", "pk") and not c.lower().endswith(("_id", "id", "_key", "key"))
            ]
            ordered_cols = list(non_id_cols)
            if len(ordered_cols) > 4:
                ordered_cols = [ordered_cols[-1]] + ordered_cols[:-1]
            for col_i, cname in enumerate(ordered_cols[:8]):
                vals_fc = [_safe_float(v) for v in f_tbl.column(cname).to_pylist()]
                finite_fc = [v for v in vals_fc if v is not None]
                n_distinct = len(set(finite_fc))
                if len(finite_fc) >= 48 and n_distinct >= 6:
                    ch_id = f"{f_tname}.{cname}"
                    low_c = cname.lower()
                    is_meta_num = 1 if any(tok in low_c for tok in ("offset", "year", "code", "zip")) else 0
                    is_low_card = 1 if n_distinct < 12 else 0
                    fc_candidates.append(
                        ((is_meta_num, is_low_card, tbl_rank * 10 + col_i, ch_id), ch_id, finite_fc[:1200])
                    )
                if len(fc_candidates) >= 20:
                    break
            if len(fc_candidates) >= 20:
                break

        fc_candidates.sort(key=lambda item: item[0])
        forecast_channels = [ch_id for _, ch_id, _ in fc_candidates[:16]]
        if eff_forecast and fc_candidates:
            fc_candidates.sort(
                key=lambda item: (
                    0 if (item[1] == eff_forecast or item[1].endswith(f".{eff_forecast}")) else 1,
                    item[0],
                )
            )
        for _, ch_id, ch_vals in fc_candidates[:4]:
            try:
                fc_res = run_zeroshot_forecasting(ch_vals, channel_label=ch_id)
                if fc_res is not None:
                    zeroshot_forecasts.append(fc_res)
            except Exception:
                continue

    # 2. Pure-Rust train_graph + 2D SVD Embedding Projection
    fit_ms = 0.0
    embed_points: list[dict[str, Any]] = []
    emb_by_nid: dict[str, np.ndarray] = {}
    if mat.n_edges > 0:
        t_fit0 = time.perf_counter()
        fit = jc.train_graph(mat.edges, dim=emb_dim, epochs=n_epochs, seed=42)
        fit_ms = round((time.perf_counter() - t_fit0) * 1000.0, 2)
        emb_node_ids: list[str] = fit.embeddings.column("node_id").to_pylist()
        emb_mat = np.asarray(fit.embeddings.column("embedding").to_pylist(), dtype=np.float64)
        for _ei, _enid in enumerate(emb_node_ids):
            emb_by_nid[_enid] = emb_mat[_ei]
        coords_2d = _project_2d_svd(emb_mat)
        norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        normed = emb_mat / norms
        centroid = emb_mat.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(emb_mat - centroid, axis=1)
        z_scores = (dists - dists.mean()) / max(float(dists.std()), 1e-8)

        onto_map = {r["node_id"]: r["text_payload"] for r in mat.ontology.to_pylist()}
        # Keep up to 200 nodes (top-60 highest-z anomalies + evenly strided sample across types)
        n_total = len(emb_node_ids)
        if n_total <= 200:
            chosen_idx = list(range(n_total))
        else:
            top_anom = set(int(i) for i in np.argsort(-z_scores)[:60])
            step = max(1, n_total // 140)
            strided = set(range(0, n_total, step))
            chosen_idx = sorted(top_anom | strided)[:200]

        sub_normed = normed[chosen_idx]
        sim_mat = sub_normed @ sub_normed.T
        for local_i, orig_i in enumerate(chosen_idx):
            nid = emb_node_ids[orig_i]
            parsed = jc.parse_node_id(nid)
            etype = parsed.entity_type or "NODE"
            sims = sim_mat[local_i].copy()
            sims[local_i] = -2.0
            top_nb = np.argsort(-sims)[:3]
            neighbors = [
                {"id": emb_node_ids[chosen_idx[int(j)]], "cos": round(float(sims[int(j)]), 3)}
                for j in top_nb
                if int(j) != local_i
            ]
            embed_points.append(
                {
                    "id": nid,
                    "type": etype,
                    "x": round(float(coords_2d[orig_i, 0]), 4),
                    "y": round(float(coords_2d[orig_i, 1]), 4),
                    "z": round(float(z_scores[orig_i]), 2),
                    "neighbors": neighbors,
                    "text": onto_map.get(nid, "")[:140],
                }
            )

    # 3. Interactive Graph Sample (up to 140 clean edges for SVG rendering)
    edges_py = mat.edges.to_pylist()
    # Prefer FK edges when present
    fk_pred_names = {fk.name for t in schema.tables for fk in t.foreign_keys if fk.name}
    fk_only = [e for e in edges_py if e["predicate"] in fk_pred_names]
    graph_pool = fk_only if len(fk_only) >= 5 else edges_py
    step_e = max(1, len(graph_pool) // 140)
    sampled_edges = graph_pool[::step_e][:140]
    interactive_edges = []
    for row in sampled_edges:
        sp = jc.parse_node_id(row["subject_id"])
        op = jc.parse_node_id(row["object_id"])
        interactive_edges.append(
            {
                "s": row["subject_id"],
                "p": row["predicate"],
                "o": row["object_id"],
                "t": round(float(row["t_epoch"]), 1) if math.isfinite(float(row["t_epoch"])) else 0.0,
                "num": round(float(row["numeric_value"]), 2) if math.isfinite(float(row["numeric_value"])) else 0.0,
                "scope": row["scope_id"],
                "s_type": sp.entity_type or "ENTITY",
                "o_type": op.entity_type or "ATTR",
            }
        )

    # 4. Live Causal Graph Truncation Check (median timestamp cutoff when temporal edges exist)
    all_pos_times = sorted(
        float(t) for t in mat.edges.column("t_epoch").to_pylist() if t is not None and float(t) > 0.0
    )
    causal_check: dict[str, Any] = {
        "has_temporal_edges": bool(all_pos_times),
        "raw_edges": mat.n_edges,
        "median_cutoff_iso": None,
        "edges_after_causal_cutoff": mat.n_edges,
        "future_edges_blocked": 0,
    }
    if all_pos_times:
        med_t = all_pos_times[len(all_pos_times) // 2]
        trunc = jc.truncate_graph_at_cutoffs(
            mat.edges,
            {},
            max_global_time=med_t,
            require_finite_time=True,
        )
        causal_check = {
            "has_temporal_edges": True,
            "raw_edges": mat.n_edges,
            "median_cutoff_iso": datetime.datetime.fromtimestamp(med_t, tz=datetime.UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "edges_after_causal_cutoff": int(trunc.num_rows),
            "future_edges_blocked": int(mat.n_edges - trunc.num_rows),
        }

    # 4b. Cross-Table ERP Topology, Multi-Hop Join Depth & Top Hub Entities (100% domain-agnostic)
    erp_topology: dict[str, Any] | None = None
    if len(schema.tables) >= 2:
        adj_fk: dict[str, list[str]] = {t.name: [] for t in schema.tables}
        in_deg: dict[str, int] = {t.name: 0 for t in schema.tables}
        out_deg: dict[str, int] = {t.name: 0 for t in schema.tables}
        decl_fks = 0
        infr_fks = 0
        for t in schema.tables:
            for fk in t.foreign_keys:
                if fk.declared:
                    decl_fks += 1
                else:
                    infr_fks += 1
                tgt = fk.to_table.split(".")[-1]
                out_deg[t.name] = out_deg.get(t.name, 0) + 1
                if tgt in in_deg:
                    in_deg[tgt] += 1
                    if tgt != t.name:
                        adj_fk.setdefault(t.name, []).append(tgt)

        # Longest acyclic FK join path (max_join_depth)
        def _dfs_depth(node: str, visited: set[str]) -> int:
            best = 0
            for nxt in adj_fk.get(node, ()):
                if nxt not in visited:
                    best = max(best, 1 + _dfs_depth(nxt, visited | {nxt}))
            return best

        max_depth = max((_dfs_depth(t.name, {t.name}) for t in schema.tables), default=0)
        hub_rows: list[dict[str, Any]] = [
            {
                "table": t.qualified_name,
                "rows": int(t.row_count or 0),
                "in_fks": in_deg.get(t.name, 0),
                "out_fks": out_deg.get(t.name, 0),
                "degree": in_deg.get(t.name, 0) + out_deg.get(t.name, 0),
            }
            for t in schema.tables
        ]
        hub_tables = sorted(hub_rows, key=lambda x: (int(x["degree"]), int(x["rows"])), reverse=True)[:5]

        # Top cross-table entity hubs in the materialized graph (prefer FK edges)
        ent_deg: dict[str, int] = {}
        for row in fk_only if len(fk_only) >= 5 else edges_py:
            s_id = str(row["subject_id"])
            o_id = str(row["object_id"])
            ent_deg[s_id] = ent_deg.get(s_id, 0) + 1
            ent_deg[o_id] = ent_deg.get(o_id, 0) + 1
        onto_lookup = {str(r["node_id"]): str(r["text_payload"]) for r in mat.ontology.to_pylist()}
        top_hub_entities = []
        for nid, deg in sorted(ent_deg.items(), key=lambda kv: -kv[1])[:6]:
            parsed_n = jc.parse_node_id(nid)
            top_hub_entities.append(
                {
                    "node_id": nid,
                    "type": parsed_n.entity_type or "ENTITY",
                    "links": deg,
                    "summary": onto_lookup.get(nid, "")[:95],
                }
            )

        temporal_span: dict[str, str] | None = None
        if len(all_pos_times) >= 2:
            temporal_span = {
                "start": datetime.datetime.fromtimestamp(all_pos_times[0], tz=datetime.UTC).strftime("%Y-%m-%d"),
                "end": datetime.datetime.fromtimestamp(all_pos_times[-1], tz=datetime.UTC).strftime("%Y-%m-%d"),
            }
        erp_topology = {
            "total_tables": len(schema.tables),
            "total_rows": sum(int(t.row_count or 0) for t in schema.tables),
            "declared_fks": decl_fks,
            "inferred_fks": infr_fks,
            "max_join_depth": max_depth,
            "hub_tables": hub_tables,
            "top_hub_entities": top_hub_entities,
            "temporal_span": temporal_span,
        }

    # 4c. Multimodal Media Embeddings & Duplicate/Placeholder Image Audit (Zero Torch, Zero Pillow)
    media_intelligence: dict[str, Any] | None = None
    all_media_recs: list[dict[str, Any]] = []
    media_col_labels: list[str] = []
    for tspec in schema.tables:
        if not tspec.media_columns:
            continue
        m_tbl = all_sample_tables.get(tspec.qualified_name)
        if m_tbl is None or m_tbl.num_rows == 0:
            continue
        id_c = tspec.primary_key[0] if tspec.primary_key else None
        lbl_c = next(
            (
                c.name
                for c in tspec.columns
                if c.role in ("categorical", "text")
                and any(tok in c.name.lower() for tok in ("name", "title", "last", "desc", "label"))
            ),
            None,
        )
        for mc in tspec.media_columns:
            media_col_labels.append(f"{tspec.qualified_name}.{mc}")
        try:
            _, recs = jc.extract_table_media_embeddings(
                m_tbl,
                table_name=tspec.qualified_name,
                media_columns=tspec.media_columns,
                id_column=id_c,
                label_column=lbl_c,
                dim=32,
                max_assets=400,
            )
            all_media_recs.extend(recs)
        except Exception:
            continue

    if all_media_recs:
        m_vecs = np.vstack([r["_vec"] for r in all_media_recs]).astype(np.float64)
        m_sims = m_vecs @ m_vecs.T
        hash_groups: dict[str, list[int]] = {}
        fmt_counts: dict[str, int] = {}
        cube_m = jc.EmbeddingCube()
        cube_m_ids: list[str] = []
        for idx, rec in enumerate(all_media_recs):
            hash_groups.setdefault(rec["sha256"], []).append(idx)
            fmt_counts[rec["fmt"]] = fmt_counts.get(rec["fmt"], 0) + 1
            if idx < 80:
                uid = f"{rec['node_id']}#{idx}"
                cube_m.add_entity(jc.Entity(id=uid, embeddings={"media": rec["_vec"].tolist()}))
                cube_m_ids.append(uid)
        m_cube_links = 0
        if len(cube_m_ids) >= 2:
            try:
                m_rels = cube_m.discover_relationships(cube_m_ids, threshold=0.92)
                m_cube_links = sum(len(v) for v in m_rels.values()) // 2
            except Exception:
                m_cube_links = 0

        # Duplicate / placeholder content-hash clusters (shared by >= 2 rows)
        dup_clusters: list[dict[str, Any]] = []
        for sha_k, idxs in sorted(hash_groups.items(), key=lambda kv: -len(kv[1])):
            if len(idxs) < 2:
                continue
            rep_r = all_media_recs[idxs[0]]
            share_pct = round(100.0 * len(idxs) / float(len(all_media_recs)), 1)
            dup_clusters.append(
                {
                    "sha256": sha_k,
                    "count": len(idxs),
                    "share_pct": share_pct,
                    "excluded_from_graph": bool(len(idxs) >= 5 and share_pct >= 25.0),
                    "table": rep_r["table"],
                    "column": rep_r["column"],
                    "summary": rep_r["summary"],
                    "data_uri": rep_r["data_uri"],
                    "sample_labels": [all_media_recs[i]["label"] for i in idxs[:5]],
                }
            )

        # Pick up to 20 diverse gallery items (distinct hashes first so placeholders don't flood the gallery)
        chosen_gallery_idx: list[int] = []
        seen_hashes_g: set[str] = set()
        for idx, rec in enumerate(all_media_recs):
            if rec["sha256"] not in seen_hashes_g and rec["data_uri"] is not None:
                seen_hashes_g.add(rec["sha256"])
                chosen_gallery_idx.append(idx)
                if len(chosen_gallery_idx) >= 20:
                    break
        if len(chosen_gallery_idx) < 12:
            for idx, rec in enumerate(all_media_recs):
                if idx not in chosen_gallery_idx and rec["data_uri"] is not None:
                    chosen_gallery_idx.append(idx)
                    if len(chosen_gallery_idx) >= 12:
                        break

        gallery: list[dict[str, Any]] = []
        for idx in chosen_gallery_idx:
            rec = all_media_recs[idx]
            row_sims = m_sims[idx].copy()
            row_sims[idx] = -2.0
            order_s = np.argsort(-row_sims)
            neighbors_m: list[dict[str, Any]] = []
            seen_nb_lbl: set[str] = {rec["label"]}
            for j in order_s[:30]:
                ji = int(j)
                nb_r = all_media_recs[ji]
                if nb_r["label"] in seen_nb_lbl:
                    continue
                seen_nb_lbl.add(nb_r["label"])
                neighbors_m.append(
                    {
                        "label": nb_r["label"],
                        "node_id": nb_r["node_id"],
                        "cos": round(float(row_sims[ji]), 3),
                        "same_hash": nb_r["sha256"] == rec["sha256"],
                    }
                )
                if len(neighbors_m) >= 2:
                    break
            gallery.append(
                {
                    "node_id": rec["node_id"],
                    "label": rec["label"],
                    "table": rec["table"],
                    "column": rec["column"],
                    "fmt": rec["fmt"],
                    "summary": rec["summary"],
                    "sha256": rec["sha256"],
                    "encoding_source": rec["encoding_source"],
                    "pixel_decoded": bool(rec.get("pixel_decoded", False)),
                    "decoded_shape": str(rec.get("decoded_shape", "binary")),
                    "duplicate_count": len(hash_groups[rec["sha256"]]),
                    "data_uri": rec["data_uri"],
                    "neighbors": neighbors_m,
                }
            )

        media_intelligence = {
            "total_assets": len(all_media_recs),
            "pixel_decoded_count": sum(1 for r in all_media_recs if r.get("pixel_decoded")),
            "unique_hashes": len(hash_groups),
            "duplicate_assets": len(all_media_recs) - len(hash_groups),
            "embedding_dim": 32,
            "visual_cube_links": m_cube_links,
            "columns": media_col_labels,
            "formats": fmt_counts,
            "duplicate_clusters": dup_clusters[:8],
            "gallery": gallery,
        }

    # 4d. Platonic Cross-Modal Alignment Audit (Balestriero & LeCun arXiv:2610.39302v1, zero torch)
    platonic_alignment: list[dict[str, Any]] = []
    if emb_by_nid:
        # Lookup helper mapping stripped 'table:id' -> Rust graph embedding (handles optional tenant prefix)
        emb_suffix_map: dict[str, np.ndarray] = {}
        for _nid, _vec in emb_by_nid.items():
            emb_suffix_map[_nid] = _vec
            if "/" in _nid:
                emb_suffix_map[_nid.split("/", 1)[-1]] = _vec

        # Pair 1: Pure-Rust Graph Embeddings <-> 32D Visual Media Embeddings (on shared entities)
        if all_media_recs:
            g_pairs_m: list[np.ndarray] = []
            m_pairs_m: list[np.ndarray] = []
            seen_pm: set[str] = set()
            for rec in all_media_recs:
                nid_m = rec["node_id"]
                if nid_m in seen_pm:
                    continue
                g_v = emb_suffix_map.get(nid_m)
                if g_v is not None:
                    seen_pm.add(nid_m)
                    g_pairs_m.append(g_v)
                    m_pairs_m.append(rec["_vec"].astype(np.float64))
            if len(g_pairs_m) >= 12:
                try:
                    pa_res = jc.audit_platonic_alignment(
                        np.vstack(g_pairs_m),
                        np.vstack(m_pairs_m),
                        modality_a_name=f"Rust Graph ({emb_dim}D)",
                        modality_b_name="Zero-Torch Media (32D)",
                        k_nn=min(10, max(3, len(g_pairs_m) // 8)),
                        seed=42,
                    )
                    if pa_res is not None:
                        platonic_alignment.append(pa_res)
                except Exception:
                    pass

        # Pair 2: Pure-Rust Graph Embeddings <-> Tabular Numeric Measures (on richest shared entity table)
        for tname_p, tbl_p, ncols_p, _, _, _ in sorted(ml_tables_pool, key=lambda x: -x[1].num_rows):
            if len(ncols_p) < 2:
                continue
            ts_p = tspec_by_qname.get(tname_p)
            if ts_p is None or not ts_p.primary_key:
                continue
            pk_cols_p = [c for c in ts_p.primary_key if c in tbl_p.column_names]
            if not pk_cols_p:
                continue
            pk_lists = [tbl_p.column(c).to_pylist() for c in pk_cols_p]
            num_lists = []
            used_cols_p = []
            for cn in ncols_p[:8]:
                vals = [_safe_float(v) for v in tbl_p.column(cn).to_pylist()]
                fin = [v for v in vals if v is not None]
                if len(fin) >= 20 and float(np.std(fin)) > 1e-8:
                    med = float(np.median(fin))
                    num_lists.append([v if v is not None else med for v in vals])
                    used_cols_p.append(cn)
            if len(used_cols_p) < 2:
                continue
            g_pairs_t: list[np.ndarray] = []
            x_pairs_t: list[list[float]] = []
            seen_pt: set[str] = set()
            for r_i in range(min(tbl_p.num_rows, 400)):
                pk_v = "|".join(str(pk_lists[k][r_i]) for k in range(len(pk_cols_p)))
                cand_key = f"{ts_p.name}:{pk_v}"
                if cand_key in seen_pt:
                    continue
                g_v = emb_suffix_map.get(cand_key)
                if g_v is not None:
                    seen_pt.add(cand_key)
                    g_pairs_t.append(g_v)
                    x_pairs_t.append([num_lists[c_i][r_i] for c_i in range(len(used_cols_p))])
            if len(g_pairs_t) >= 20:
                try:
                    pa_tab = jc.audit_platonic_alignment(
                        np.vstack(g_pairs_t),
                        np.asarray(x_pairs_t, dtype=np.float64),
                        modality_a_name=f"Rust Graph ({emb_dim}D)",
                        modality_b_name=f"{ts_p.name} Measures ({len(used_cols_p)}D)",
                        k_nn=min(10, max(4, len(g_pairs_t) // 10)),
                        seed=42,
                    )
                    if pa_tab is not None:
                        platonic_alignment.append(pa_tab)
                        break
                except Exception:
                    continue

    # 5. Reproducible Python snippet tailored to this exact user source
    tenant_kw = f",\n    tenant_column={eff_tenant!r}" if eff_tenant else ""
    filter_kw = f",\n    scope_filter={eff_filter!r}" if eff_filter else ""
    extra_lines: list[str] = []
    if zeroshot_density is not None:
        extra_lines.append(
            "\n# 0-Shot Heavy-Tail Density & Anomaly Scoring (pure Rust, zero PyTorch)\n"
            "htf = jc.HyperTailFlow().meta_fit(synthetic_steps=160, seed=42)\n"
            f"# Calibrated nu={zeroshot_density['calibrated_nu']} on {zeroshot_density['table']!r} "
            f"(extreme-tail gain: {zeroshot_density['extreme_tail_ll_gain']:+.2f} nats/row)"
        )
    if zeroshot_forecasts:
        fc0 = zeroshot_forecasts[0]
        extra_lines.append(
            f"\n# 0-Shot Probabilistic Forecasting on {fc0['channel']!r} (pure-Rust Arrow IPC)\n"
            f"# forecast_tbl = jc.predict_sequence(history_arrow_tbl, context_length={fc0['context_length']}, "
            f"num_steps={fc0['horizon']}, epochs=8)"
        )
    repro_code = (
        "import event_jepa_cube as jc\n\n"
        f"# Reproduce this live run on {source_label!r} (zero PyTorch required)\n"
        f"mat = jc.materialize_database_graph(\n"
        f"    {source_label!r},\n"
        f"    id_format='scoped',\n"
        f"    max_rows_per_table={max_rows}{tenant_kw}{filter_kw},\n"
        f")\n"
        f"fit = jc.train_graph(mat.edges, dim={emb_dim}, epochs={n_epochs}, seed=42)\n"
        "print(f'Materialized {mat.n_edges:,} edges / {mat.n_nodes:,} nodes; '\n"
        "      f'trained {fit.embeddings.num_rows:,} keyed Rust embeddings')" + "".join(extra_lines)
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    report: dict[str, Any] = {
        "source_label": source_label,
        "transport": mat.transport,
        "elapsed_ms": elapsed_ms,
        "torch_loaded": "torch" in sys.modules,
        "rust_loaded": bool(jc.backend_info().get("rust_loaded")),
        "n_tables": mat.n_tables,
        "n_edges": mat.n_edges,
        "n_nodes": mat.n_nodes,
        "n_ontology_nodes": int(mat.ontology.num_rows),
        "fit_ms": fit_ms,
        "rust_edges_per_sec": round(mat.n_edges / max(fit_ms / 1000.0, 1e-4)) if fit_ms > 0 else 0,
        "dim": emb_dim,
        "epochs": n_epochs,
        "col_signatures_computed": col_sig_total,
        "placeholders_detected": placeholders_total,
        "candidate_tenant_cols": sorted(candidate_tenant_cols),
        "tables": table_cards,
        "interactive_edges": interactive_edges,
        "embed_points": embed_points,
        "tail_profiles": tail_profiles,
        "evt_channels": evt_channels,
        "hypertailflow": htf_summary,
        "zeroshot_density": zeroshot_density,
        "zeroshot_classification": zeroshot_classification,
        "classification_targets": classification_targets,
        "zeroshot_forecasts": zeroshot_forecasts,
        "forecast_channels": forecast_channels,
        "causal_check": causal_check,
        "erp_topology": erp_topology,
        "media_intelligence": media_intelligence,
        "platonic_alignment": platonic_alignment,
        "jepa_summary": jepa_summary,
        "repro_code": repro_code,
    }
    report["executive_brief"] = build_executive_brief(report)
    return report


def run_neural_tailflow_on_source(
    source: str | Path,
    *,
    target_column: str | None = None,
    max_rows_per_table: int = 800,
) -> dict[str, Any]:
    """Run opt-in lazy-PyTorch ``jc.TailFlow`` exact bijection in an isolated subprocess.

    Running in a child Python process guarantees the main workbench server
    strictly preserves ``torch_loaded == False`` (``INV-002``).
    """
    src_path = Path(source)
    limit = max(60, min(int(max_rows_per_table), 1000))
    schema = jc.discover_database_schema(src_path)
    db_conn, mem_tables, owns_db, _, _ = _open_source(src_path, read_only=True)
    chosen_tbl: pa.Table | None = None
    chosen_cols: list[str] = []
    chosen_tname = ""
    chosen_target = ""

    eff_tcol = (target_column or "").strip()
    distinct_schemas = {t.schema for t in schema.tables}
    multi_schema = len(distinct_schemas) > 1 or any(s not in ("", "main", "public") for s in distinct_schemas)
    try:
        candidates: list[tuple[int, str, pa.Table, list[str], str]] = []
        for tspec in schema.tables:
            if mem_tables is not None:
                tbl = mem_tables[tspec.name].slice(0, limit)
            else:
                assert db_conn is not None
                use_sch = multi_schema and db_conn.scheme not in ("sqlite", "duckdb-file")
                sql_ref = db_conn.sql_table_ref(tspec.name, schema=tspec.schema if use_sch else None)
                tbl = db_conn.query(f"SELECT * FROM {sql_ref} LIMIT {limit}")
            ncols = [
                f.name
                for f in tbl.schema
                if (pat.is_floating(f.type) or pat.is_integer(f.type) or pat.is_decimal(f.type))
                and f.name not in tspec.primary_key
                and not f.name.lower().endswith(("_id", "id"))
            ]
            if tbl.num_rows >= 40 and len(ncols) >= 2:
                matched_target = ""
                if eff_tcol:
                    if eff_tcol == f"{tspec.qualified_name}.{eff_tcol.split('.')[-1]}":
                        cand_c = eff_tcol.split(".")[-1]
                        if cand_c in tbl.column_names:
                            matched_target = cand_c
                    elif eff_tcol in tbl.column_names:
                        matched_target = eff_tcol
                score = (100 if matched_target else 0) + len(ncols)
                candidates.append((score, tspec.qualified_name, tbl, ncols, matched_target))
        if not candidates:
            raise ValueError("No table with >= 40 rows and >= 2 numeric columns for neural TailFlow")
        candidates.sort(key=lambda item: (item[0], item[2].num_rows), reverse=True)
        _, chosen_tname, chosen_tbl, chosen_cols, chosen_target = candidates[0]
        if chosen_target and chosen_target in chosen_cols:
            chosen_cols = [c for c in chosen_cols if c != chosen_target]
    finally:
        if owns_db and db_conn is not None:
            db_conn.close()

    assert chosen_tbl is not None
    with tempfile.TemporaryDirectory(prefix="jcube_ntf_") as tmpd:
        ipc_path = Path(tmpd) / "table.arrow"
        with ipc_path.open("wb") as sink, pa_ipc.new_file(sink, chosen_tbl.schema) as writer:
            writer.write_table(chosen_tbl)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "zeroshot_pillars.py"),
            "--arrow-ipc",
            str(ipc_path),
            "--cols",
            json.dumps(chosen_cols[:8]),
            "--target",
            chosen_target,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Subprocess failed").strip().splitlines()[-1]
            raise RuntimeError(f"Neural TailFlow unavailable or failed: {err}")
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        result["table"] = chosen_tname
        result["parent_torch_loaded"] = "torch" in sys.modules
        return dict(result)


def _make_handler(page_html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    class _WorkbenchHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stderr.write(f"[jcube-wb] {self.address_string()} - {format % args}\n")

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > 2 * 1024 * 1024:
                raise ValueError("JSON request body too large")
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Expected JSON object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page_html_bytes)
                return

            if parsed.path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "live_backend": True,
                        "version": jc.__version__,
                        "rust_loaded": bool(jc.backend_info().get("rust_loaded")),
                        "torch_loaded": "torch" in sys.modules,
                    }
                )
                return

            if parsed.path == "/api/presets":
                self._send_json({"presets": discover_local_presets()})
                return

            self._send_json({"error": f"Not found: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            parts = [p for p in parsed.path.split("/") if p]

            try:
                # POST /api/session -> allocate fresh upload workspace
                if parsed.path == "/api/session":
                    sid, _ = create_upload_session()
                    self._send_json({"session_id": sid})
                    return

                # POST /api/session/<sid>/file?relpath=... -> raw binary streaming upload
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "session" and parts[3] == "file":
                    sid = parts[2]
                    session_dir = get_upload_session(sid)
                    if session_dir is None:
                        self._send_json({"error": "Unknown or expired upload session"}, status=HTTPStatus.NOT_FOUND)
                        return
                    existing_count = sum(1 for p in session_dir.rglob("*") if p.is_file())
                    if existing_count >= MAX_SESSION_FILES:
                        self._send_json(
                            {"error": f"Session file limit ({MAX_SESSION_FILES}) exceeded"},
                            status=HTTPStatus.BAD_REQUEST,
                        )
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    relpath = (qs.get("relpath") or [self.headers.get("X-Filename", "")])[0]
                    target = safe_session_target(session_dir, relpath)
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length <= 0:
                        self._send_json({"error": "Empty upload body"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    if length > MAX_UPLOAD_BYTES:
                        self._send_json(
                            {"error": f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB upload cap"},
                            status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        )
                        return
                    target.parent.mkdir(parents=True, exist_ok=True)
                    remaining = length
                    with target.open("wb") as out_f:
                        while remaining > 0:
                            chunk = self.rfile.read(min(remaining, 1024 * 1024))
                            if not chunk:
                                break
                            out_f.write(chunk)
                            remaining -= len(chunk)
                    self._send_json(
                        {
                            "ok": True,
                            "relpath": str(target.relative_to(session_dir.resolve())),
                            "bytes": target.stat().st_size,
                        }
                    )
                    return

                # POST /api/session/<sid>/analyze -> run live JCube on uploaded DB / dataset / folder
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "session" and parts[3] == "analyze":
                    sid = parts[2]
                    session_dir = get_upload_session(sid)
                    if session_dir is None:
                        self._send_json({"error": "Unknown or expired upload session"}, status=HTTPStatus.NOT_FOUND)
                        return
                    body = self._read_json_body()
                    uploaded_files = [p for p in sorted(session_dir.rglob("*")) if p.is_file()]
                    if not uploaded_files:
                        self._send_json({"error": "No files uploaded in this session"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    # Single uploaded file -> analyze directly (preserving filename label); multiple -> folder
                    target_src = uploaded_files[0] if len(uploaded_files) == 1 else session_dir
                    default_lbl = (
                        uploaded_files[0].name
                        if len(uploaded_files) == 1
                        else str(body.get("label") or f"uploaded-folder ({len(uploaded_files)} files)")
                    )
                    report = analyze_user_source(
                        target_src,
                        label=str(body.get("label") or default_lbl),
                        max_rows_per_table=int(body.get("max_rows_per_table", 500)),
                        dim=int(body.get("dim", 16)),
                        epochs=int(body.get("epochs", 5)),
                        tenant_column=body.get("tenant_column") or None,
                        scope_filter=body.get("scope_filter") or None,
                        target_column=body.get("target_column") or None,
                        forecast_column=body.get("forecast_column") or None,
                    )
                    self._send_json(report)
                    return

                # POST /api/analyze-local -> run live JCube on a curated preset or local path/folder
                if parsed.path == "/api/analyze-local":
                    body = self._read_json_body()
                    preset_id = str(body.get("preset_id") or "").strip()
                    local_path_raw = str(body.get("path") or "").strip()
                    if preset_id:
                        resolved = _resolve_preset_path(preset_id)
                        if resolved is None or not resolved.exists():
                            self._send_json({"error": f"Unknown preset: {preset_id!r}"}, status=HTTPStatus.NOT_FOUND)
                            return
                        lbl = next((p["label"] for p in discover_local_presets() if p["id"] == preset_id), preset_id)
                    elif local_path_raw:
                        resolved = Path(local_path_raw).expanduser().resolve()
                        if not resolved.exists():
                            self._send_json(
                                {"error": f"Path does not exist: {local_path_raw}"}, status=HTTPStatus.NOT_FOUND
                            )
                            return
                        lbl = resolved.name or str(resolved)
                    else:
                        self._send_json({"error": "Provide 'preset_id' or 'path'"}, status=HTTPStatus.BAD_REQUEST)
                        return

                    report = analyze_user_source(
                        resolved,
                        label=lbl,
                        max_rows_per_table=int(body.get("max_rows_per_table", 500)),
                        dim=int(body.get("dim", 16)),
                        epochs=int(body.get("epochs", 5)),
                        tenant_column=body.get("tenant_column") or None,
                        scope_filter=body.get("scope_filter") or None,
                        target_column=body.get("target_column") or None,
                        forecast_column=body.get("forecast_column") or None,
                    )
                    self._send_json(report)
                    return

                # POST /api/neural-tailflow -> opt-in lazy-PyTorch exact bijection runner (isolated subprocess)
                if parsed.path == "/api/neural-tailflow":
                    body = self._read_json_body()
                    sid = str(body.get("session_id") or "").strip()
                    preset_id = str(body.get("preset_id") or "").strip()
                    local_path_raw = str(body.get("path") or "").strip()
                    if sid:
                        session_dir = get_upload_session(sid)
                        if session_dir is None:
                            self._send_json({"error": "Unknown or expired upload session"}, status=HTTPStatus.NOT_FOUND)
                            return
                        up_files = [p for p in sorted(session_dir.rglob("*")) if p.is_file()]
                        if not up_files:
                            self._send_json({"error": "No files uploaded in session"}, status=HTTPStatus.BAD_REQUEST)
                            return
                        src_ntf: Path = up_files[0] if len(up_files) == 1 else session_dir
                    elif preset_id:
                        resolved_ntf = _resolve_preset_path(preset_id)
                        if resolved_ntf is None or not resolved_ntf.exists():
                            self._send_json({"error": f"Unknown preset: {preset_id!r}"}, status=HTTPStatus.NOT_FOUND)
                            return
                        src_ntf = resolved_ntf
                    elif local_path_raw:
                        src_ntf = Path(local_path_raw).expanduser().resolve()
                        if not src_ntf.exists():
                            self._send_json(
                                {"error": f"Path does not exist: {local_path_raw}"}, status=HTTPStatus.NOT_FOUND
                            )
                            return
                    else:
                        self._send_json(
                            {"error": "Provide 'session_id', 'preset_id', or 'path'"}, status=HTTPStatus.BAD_REQUEST
                        )
                        return

                    ntf_res = run_neural_tailflow_on_source(
                        src_ntf,
                        target_column=body.get("target_column") or None,
                        max_rows_per_table=int(body.get("max_rows_per_table", 800)),
                    )
                    self._send_json(ntf_res)
                    return

                self._send_json({"error": f"Not found: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.BAD_REQUEST)

    return _WorkbenchHandler


def start_workbench_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Build the tutorial HTML once and start the live loopback workbench server."""
    payload = run_all_capabilities()
    html_str = build_tutorial_html(payload)
    # Inject live backend flag right before the closing </head>
    live_flag = "<script>window.__JCUBE_LIVE_API__ = true;</script>\n</head>"
    html_live = html_str.replace("</head>", live_flag, 1)
    handler_cls = _make_handler(html_live.encode("utf-8"))
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start live zero-torch JCube interactive visual workbench.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1 loopback only)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open the live workbench in the default browser")
    args = parser.parse_args(argv)

    server = start_workbench_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"
    print(
        f"JCube Live Visual Workbench running at {url} "
        f"[torch_loaded={'torch' in sys.modules}, duckdb={duckdb.__version__}, pyarrow={pa.__version__}]",
        flush=True,
    )
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down JCube Live Visual Workbench...")
    finally:
        server.server_close()
        _cleanup_all_sessions()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
