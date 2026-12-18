"""Admission-Time Causal Graph Truncation Benchmark (`TD-009` / `HYP-013` / `CUR-002` / `CUR-004`).

Quantifies the exact leakage gap between historical full-history hospital graph embeddings
and strictly causal admission-time (`t <= t_adm`) / 24h-landmark (`t <= t_adm + 24h`)
truncated graphs trained with pure-Rust `jc.train_graph` (`jcube-arrow-ipc`, zero `torch`),
evaluated on chronological 80/20 splits with 2,000-draw paired bootstrap 95% CIs across
multiple real hospital cohorts (LOS regression + extreme LOS + Glosa classification).

Usage:
    .venv/bin/python -m examples.admission_truncated_hospital_probe \
        --db-path data/aggregated_fixed_union.db \
        --catalog-path data/ai_friendly_catalog.json \
        --hospitals GHO-UNIMEDVITORIA2,GHO-REALGRANDEZA \
        --output docs/benchmarks/admission-truncated-hospital-probe.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

import event_jepa_cube as jc
from event_jepa_cube.evaluation import chronological_entity_split, truncate_graph_at_cutoffs
from event_jepa_cube.run_probe_hospital import (
    POST_ADMISSION_LEAK_PREDICATES,
    paired_bootstrap_ci,
    pr_auc_exact,
    roc_auc_exact,
)
from event_jepa_cube.scale_pipeline_v6 import _TS_TYPES, INSTANCE_TYPES, TIMESTAMP_PRIORITY

# Substrings identifying billing, glosa, discharge, downstream predictive models, or post-hoc DRG
# tables that can never appear in an admission-time / 24h causal clinical graph.
_POST_ADMISSION_TABLE_PATTERNS: tuple[str, ...] = (
    "fatura",
    "glosa",
    "drg",
    "alta",
    "fatu",
    "fait",
    "fapr",
    "preditiva",
    "previsao",
)

# Strictly immutable admission-header columns known at hospital admission (`DH_ADMISSAO_HOSP`).
# Excludes mutable `ID_CD_ACOMODACAO` (can reflect in-stay ICU upgrades).
_ADMISSION_TIME_CAIN_COLS: tuple[str, ...] = (
    "ID_CD_PACIENTE",
    "ID_CD_HOSPITAL",
    "ID_CD_CONVENIO",
    "ID_CD_ORIGEM",
)


def _mae(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _spearman(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    from scipy.stats import spearmanr

    if np.ptp(y_true) == 0.0 or np.ptp(y_pred) == 0.0:
        return 0.0
    rho = float(spearmanr(y_true, y_pred).statistic)
    return rho if math.isfinite(rho) else 0.0


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return round(obj, 6)
    return obj


def _extract_hospital_edges(
    con: duckdb.DuckDBPyConnection,
    catalog_path: str,
    hospital: str,
) -> pa.Table:
    """Extract all `source_db`-scoped hospital graph edges directly from DuckDB to Arrow."""
    with open(catalog_path, encoding="utf-8") as f:
        catalog: dict[str, Any] = json.load(f)

    escaped_h = hospital.replace("'", "''")
    selects: list[str] = []
    for table in catalog.get("tables", []):
        t_name = str(table["name"])
        cols: list[dict[str, Any]] = table.get("columns", [])
        col_names = [str(c["name"]) for c in cols]
        if "source_db" not in col_names:
            continue
        id_cols = [c for c in col_names if c.startswith("ID_CD_")]
        ts_cols = [
            str(c["name"])
            for c in cols
            if c.get("data_type", "") in _TS_TYPES
            or str(c["name"]).startswith("DH_")
            or str(c["name"]).startswith("DT_")
        ]
        if len(id_cols) < 2 or not ts_cols:
            continue

        t_col = next((tp for tp in TIMESTAMP_PRIORITY if tp in col_names), ts_cols[0])
        subject_col = id_cols[0]
        subj_type = subject_col.replace("ID_CD_", "")
        subj_expr = (
            f"source_db || '/' || '{subject_col}_' || CAST(\"{subject_col}\" AS VARCHAR)"
            if subj_type in INSTANCE_TYPES
            else f"'{subject_col}_' || CAST(\"{subject_col}\" AS VARCHAR)"
        )
        has_adm_fk = "ID_CD_INTERNACAO" in col_names
        scope_expr = (
            "CASE WHEN ID_CD_INTERNACAO IS NOT NULL "
            "THEN source_db || '/ID_CD_INTERNACAO_' || CAST(ID_CD_INTERNACAO AS VARCHAR) "
            "ELSE NULL END"
            if has_adm_fk
            else "CAST(NULL AS VARCHAR)"
        )
        for obj_col in id_cols[1:]:
            obj_type = obj_col.replace("ID_CD_", "")
            pred_name = f"HAS_{obj_type}_VIA_{t_name}"
            obj_expr = (
                f"source_db || '/' || '{obj_col}_' || CAST(\"{obj_col}\" AS VARCHAR)"
                if obj_type in INSTANCE_TYPES
                else f"'{obj_col}_' || CAST(\"{obj_col}\" AS VARCHAR)"
            )
            selects.append(
                f"SELECT {subj_expr} AS subject_id, '{pred_name}' AS predicate, "
                f'{obj_expr} AS object_id, CAST(EPOCH("{t_col}") AS DOUBLE) AS t_epoch, '
                f"{scope_expr} AS scope_id "
                f'FROM "{t_name}" '
                f"WHERE source_db = '{escaped_h}' "
                f'AND "{subject_col}" IS NOT NULL '
                f'AND "{obj_col}" IS NOT NULL '
                f'AND "{t_col}" IS NOT NULL'
            )

    query = " UNION ALL ".join(selects)
    return con.cursor().sql(query).to_arrow_table()


def _extract_admission_t0_edges(con: duckdb.DuckDBPyConnection, hospital: str) -> pa.Table:
    """Build strictly admission-time static identity edges stamped at exact `DH_ADMISSAO_HOSP`."""
    escaped_h = hospital.replace("'", "''")
    parts: list[str] = []
    for col in _ADMISSION_TIME_CAIN_COLS:
        obj_type = col.replace("ID_CD_", "")
        obj_expr = (
            f"source_db || '/' || '{col}_' || CAST(\"{col}\" AS VARCHAR)"
            if obj_type in INSTANCE_TYPES
            else f"'{col}_' || CAST(\"{col}\" AS VARCHAR)"
        )
        parts.append(
            f"SELECT source_db || '/ID_CD_INTERNACAO_' || CAST(ID_CD_INTERNACAO AS VARCHAR) AS subject_id, "
            f"'ADMISSION_T0_{obj_type}' AS predicate, "
            f"{obj_expr} AS object_id, "
            f"CAST(EPOCH(DH_ADMISSAO_HOSP) AS DOUBLE) AS t_epoch, "
            f"source_db || '/ID_CD_INTERNACAO_' || CAST(ID_CD_INTERNACAO AS VARCHAR) AS scope_id "
            f"FROM agg_tb_capta_internacao_cain "
            f"WHERE source_db = '{escaped_h}' "
            f"AND ID_CD_INTERNACAO IS NOT NULL "
            f"AND DH_ADMISSAO_HOSP IS NOT NULL "
            f'AND "{col}" IS NOT NULL'
        )
    return con.cursor().sql(" UNION ALL ".join(parts)).to_arrow_table()


def _load_admission_cohort(con: duckdb.DuckDBPyConnection, hospital: str) -> dict[str, Any]:
    """Load finalized admission timestamps, strict causal tabular features, LOS, and Glosa labels."""
    rows = con.execute(
        """
        WITH adm AS (
            SELECT
                ID_CD_INTERNACAO,
                MIN(ID_CD_PACIENTE) AS id_pac,
                MIN(ID_CD_HOSPITAL) AS id_hosp,
                MIN(ID_CD_CONVENIO) AS id_conv,
                MIN(ID_CD_ORIGEM) AS id_orig,
                MAX(COALESCE(FL_INTER_URGENCIA, 0)) AS fl_urg,
                EPOCH(MIN(DH_ADMISSAO_HOSP)) AS t_adm,
                EPOCH(MAX(DH_FINALIZACAO)) AS t_fin,
                EXTRACT(MONTH FROM MIN(DH_ADMISSAO_HOSP)) AS adm_month,
                EXTRACT(DOW FROM MIN(DH_ADMISSAO_HOSP)) AS adm_dow,
                DATEDIFF('day', MIN(DH_ADMISSAO_HOSP), MAX(DH_FINALIZACAO)) AS los
            FROM agg_tb_capta_internacao_cain
            WHERE source_db = ?
              AND ID_CD_INTERNACAO IS NOT NULL
              AND DH_ADMISSAO_HOSP IS NOT NULL
              AND DH_FINALIZACAO IS NOT NULL
            GROUP BY ID_CD_INTERNACAO
        ),
        fatu AS (
            SELECT
                ID_CD_INTERNACAO,
                MAX(CASE WHEN FL_GLOSA = 'S' THEN 1 ELSE 0 END) AS has_glosa,
                EPOCH(
                    MAX(
                        GREATEST(
                            DH_CADASTRO,
                            COALESCE(DH_ATUALIZACAO, DH_CADASTRO),
                            COALESCE(DH_AUDITORIA, DH_CADASTRO)
                        )
                    )
                ) AS t_fatu
            FROM agg_tb_fatura_fatu
            WHERE source_db = ? AND ID_CD_INTERNACAO IS NOT NULL
            GROUP BY ID_CD_INTERNACAO
        )
        SELECT
            CAST(a.ID_CD_INTERNACAO AS VARCHAR) AS iid,
            a.id_pac,
            a.id_hosp,
            a.id_conv,
            a.id_orig,
            a.fl_urg,
            a.t_adm,
            a.t_fin,
            a.adm_month,
            a.adm_dow,
            a.los,
            f.has_glosa,
            f.t_fatu
        FROM adm a
        LEFT JOIN fatu f ON a.ID_CD_INTERNACAO = f.ID_CD_INTERNACAO
        WHERE a.los BETWEEN 1 AND 365
        ORDER BY a.t_adm, a.ID_CD_INTERNACAO
        """,
        [hospital, hospital],
    ).fetchall()

    # Build strict causal patient prior features:
    # - prior_count / prior_los_mean require prior discharge t_fin < current t_adm.
    # - prior_glosa_rate additionally requires prior billing/audit timestamp t_fatu < current t_adm.
    patient_history: dict[int, list[tuple[float, float, float | None, float]]] = {}
    entity_ids: list[str] = []
    cutoffs: dict[str, float] = {}
    times: dict[str, float] = {}
    los_labels: dict[str, float] = {}
    glosa_labels: dict[str, float] = {}
    tabular: dict[str, NDArray[np.float64]] = {}

    for (
        iid,
        id_pac,
        id_hosp,
        id_conv,
        id_orig,
        fl_urg,
        t_adm,
        t_fin,
        adm_month,
        adm_dow,
        los,
        has_glosa,
        t_fatu,
    ) in rows:
        if t_adm is None or not math.isfinite(float(t_adm)):
            continue
        eid = f"{hospital}/ID_CD_INTERNACAO_{iid}"
        t_a = float(t_adm)
        t_f = float(t_fin) if t_fin is not None and math.isfinite(float(t_fin)) else float("inf")
        t_b = float(t_fatu) if t_fatu is not None and math.isfinite(float(t_fatu)) else float("inf")
        pac_key = int(id_pac) if id_pac is not None else -1

        prior = patient_history.get(pac_key, [])
        # Strictly completed prior admissions before current admission timestamp (zero leakage)
        completed_prior = [p for p in prior if p[0] < t_a]
        prior_count = float(len(completed_prior))
        prior_los_mean = float(np.mean([p[1] for p in completed_prior])) if completed_prior else 0.0
        # Prior glosa rate gated on BOTH discharge (t_fin < t_adm) AND billing/audit date (t_fatu < t_adm).
        prior_glosa_vals = [p[2] for p in completed_prior if p[2] is not None and p[3] < t_a]
        prior_glosa_rate = float(np.mean(prior_glosa_vals)) if prior_glosa_vals else -1.0

        entity_ids.append(eid)
        cutoffs[eid] = t_a
        times[eid] = t_a
        los_labels[eid] = float(los)
        if has_glosa is not None:
            glosa_labels[eid] = float(has_glosa)

        tabular[eid] = np.array(
            [
                float(id_hosp) if id_hosp is not None else -1.0,
                float(id_conv) if id_conv is not None else -1.0,
                float(id_orig) if id_orig is not None else -1.0,
                float(fl_urg) if fl_urg is not None else 0.0,
                float(adm_month) if adm_month is not None else 0.0,
                float(adm_dow) if adm_dow is not None else 0.0,
                prior_count,
                prior_los_mean,
                prior_glosa_rate,
            ],
            dtype=np.float64,
        )

        if pac_key >= 0:
            patient_history.setdefault(pac_key, []).append(
                (t_f, float(los), float(has_glosa) if has_glosa is not None else None, t_b)
            )

    return {
        "entity_ids": entity_ids,
        "cutoffs": cutoffs,
        "times": times,
        "los_labels": los_labels,
        "glosa_labels": glosa_labels,
        "tabular": tabular,
    }


def _build_causal_edges(
    raw_edges: pa.Table,
    t0_edges: pa.Table,
    cutoffs: dict[str, float],
    *,
    horizon_hours: float,
) -> tuple[pa.Table, dict[str, Any]]:
    """Construct a strictly causal admission-truncated edge table and verify zero leakage."""
    all_preds = set(pc.unique(raw_edges.column("predicate")).to_pylist())
    excluded = set(POST_ADMISSION_LEAK_PREDICATES)
    for pred in all_preds:
        p_str = str(pred)
        low = p_str.lower()
        # Exclude any post-admission billing/glosa/DRG/discharge table AND all mutable cain rows
        # (cain admission-time edges are injected cleanly from `t0_edges` stamped at DH_ADMISSAO_HOSP).
        if "agg_tb_capta_internacao_cain" in low or any(tok in low for tok in _POST_ADMISSION_TABLE_PATTERNS):
            excluded.add(p_str)

    shifted_cutoffs = {k: v + horizon_hours * 3600.0 for k, v in cutoffs.items()}
    # Restrict dynamic edges to admission-scoped rows so unscoped background/admin tables cannot
    # smuggle future patient events past the admission landmark (`INV-007`).
    scoped_raw = raw_edges.filter(pc.is_valid(raw_edges.column("scope_id")))
    unscoped_filtered_rows = truncate_graph_at_cutoffs(
        scoped_raw,
        shifted_cutoffs,
        scope_col=None,
        excluded_predicates=excluded,
        inclusive=True,
        require_finite_time=True,
    ).num_rows
    filtered_raw = truncate_graph_at_cutoffs(
        scoped_raw,
        shifted_cutoffs,
        scope_col="scope_id",
        excluded_predicates=excluded,
        inclusive=True,
        require_finite_time=True,
    )
    n_2hop_sibling_dropped = int(unscoped_filtered_rows - filtered_raw.num_rows)
    combined = pa.concat_tables([t0_edges, filtered_raw])

    # Hard INV-007 verification: zero edges (direct OR child-event sibling via scope_id) may exceed cutoff.
    verified = truncate_graph_at_cutoffs(
        combined,
        shifted_cutoffs,
        scope_col="scope_id",
        excluded_predicates=POST_ADMISSION_LEAK_PREDICATES,
        inclusive=True,
        require_finite_time=True,
    )
    assert verified.num_rows == combined.num_rows, (
        f"Causal leakage check failed: {combined.num_rows - verified.num_rows} violating edges found!"
    )

    stats = {
        "n_edges_raw": int(raw_edges.num_rows),
        "n_edges_scoped_raw": int(scoped_raw.num_rows),
        "n_edges_t0_static": int(t0_edges.num_rows),
        "n_edges_filtered_dynamic": int(filtered_raw.num_rows),
        "n_2hop_sibling_dropped": n_2hop_sibling_dropped,
        "n_edges_total": int(combined.num_rows),
        "n_excluded_predicates": len(excluded),
        "zero_leakage_verified": True,
    }
    return combined, stats


def _train_rust_embeddings(
    edges: pa.Table,
    *,
    dim: int,
    epochs: int,
    seed: int,
) -> tuple[dict[str, NDArray[np.float64]], dict[str, Any]]:
    """Train keyed node embeddings in pure Rust (`jc.train_graph`, zero `torch`)."""
    t0 = time.perf_counter()
    fit = jc.train_graph(edges, dim=dim, epochs=epochs, seed=seed)
    elapsed = time.perf_counter() - t0

    node_ids = fit.embeddings.column("node_id").to_pylist()
    # Extract fixed-size list vectors cleanly to float64 matrix
    emb_col = fit.embeddings.column("embedding").combine_chunks()
    flat = emb_col.values.to_numpy(zero_copy_only=False).astype(np.float64)
    mat = flat.reshape(len(node_ids), dim)
    emb_map = {str(nid): mat[i] for i, nid in enumerate(node_ids)}

    meta = {
        "engine": "jcube-arrow-ipc (pure Rust, zero torch)",
        "dim": dim,
        "epochs": epochs,
        "seed": seed,
        "n_edges": int(edges.num_rows),
        "n_nodes": len(node_ids),
        "train_seconds": elapsed,
        "edges_per_second": float(edges.num_rows / max(elapsed, 1e-6)),
        "before": fit.before,
        "after": fit.after,
        "comparisons": int(fit.comparisons),
    }
    return emb_map, meta


def _fit_and_predict_classification(
    x_tr: NDArray[np.float64],
    y_tr: NDArray[np.float64],
    x_te: NDArray[np.float64],
    *,
    seed: int,
) -> NDArray[np.float64]:
    dtrain = lgb.Dataset(x_tr, label=y_tr.astype(np.float64))
    booster = lgb.train(
        {
            "objective": "binary",
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "is_unbalance": True,
            "seed": seed,
            "verbosity": -1,
            "n_jobs": -1,
        },
        dtrain,
        num_boost_round=250,
    )
    return np.asarray(booster.predict(x_te), dtype=np.float64)


def _fit_and_predict_regression(
    x_tr: NDArray[np.float64],
    y_tr: NDArray[np.float64],
    x_te: NDArray[np.float64],
    *,
    seed: int,
) -> NDArray[np.float64]:
    dtrain = lgb.Dataset(x_tr, label=np.log1p(np.maximum(y_tr, 0.0)))
    booster = lgb.train(
        {
            "objective": "regression",
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "seed": seed,
            "verbosity": -1,
            "n_jobs": -1,
        },
        dtrain,
        num_boost_round=250,
    )
    return np.expm1(np.asarray(booster.predict(x_te), dtype=np.float64))


def _run_hospital(
    con: duckdb.DuckDBPyConnection,
    catalog_path: str,
    hospital: str,
    *,
    dim: int,
    epochs: int,
    seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    print(f"\n{'=' * 72}")
    print(f"HOSPITAL: {hospital}")
    print(f"{'=' * 72}", flush=True)

    cohort = _load_admission_cohort(con, hospital)
    raw_edges = _extract_hospital_edges(con, catalog_path, hospital)
    t0_edges = _extract_admission_t0_edges(con, hospital)

    causal_t0_edges, t0_stats = _build_causal_edges(raw_edges, t0_edges, cohort["cutoffs"], horizon_hours=0.0)
    causal_24h_edges, h24_stats = _build_causal_edges(raw_edges, t0_edges, cohort["cutoffs"], horizon_hours=24.0)

    print(
        f"  Admissions (LOS 1..365d): {len(cohort['entity_ids']):,} "
        f"(with Glosa labels: {len(cohort['glosa_labels']):,})"
    )
    print(
        f"  Edges — full_leaked: {raw_edges.num_rows:,} | "
        f"causal_t0: {causal_t0_edges.num_rows:,} | "
        f"causal_24h: {causal_24h_edges.num_rows:,}",
        flush=True,
    )

    emb_leaked, fit_leaked = _train_rust_embeddings(raw_edges, dim=dim, epochs=epochs, seed=seed)
    emb_t0, fit_t0 = _train_rust_embeddings(causal_t0_edges, dim=dim, epochs=epochs, seed=seed)
    emb_24h, fit_24h = _train_rust_embeddings(causal_24h_edges, dim=dim, epochs=epochs, seed=seed)

    print(
        f"  Pure-Rust train_graph (dim={dim}, ep={epochs}): "
        f"leaked={fit_leaked['train_seconds']:.2f}s ({fit_leaked['edges_per_second']:,.0f} ev/s), "
        f"t0={fit_t0['train_seconds']:.2f}s ({fit_t0['edges_per_second']:,.0f} ev/s), "
        f"24h={fit_24h['train_seconds']:.2f}s ({fit_24h['edges_per_second']:,.0f} ev/s)",
        flush=True,
    )

    # Common matched cohort across all 3 graph regimes for strict paired bootstrap CIs
    common_los_ids = [eid for eid in cohort["entity_ids"] if eid in emb_leaked and eid in emb_t0 and eid in emb_24h]
    los_times = [cohort["times"][eid] for eid in common_los_ids]
    los_tr_ids, los_te_ids, los_split_t = chronological_entity_split(common_los_ids, los_times, train_fraction=0.8)

    y_los_tr = np.asarray([cohort["los_labels"][eid] for eid in los_tr_ids], dtype=np.float64)
    y_los_te = np.asarray([cohort["los_labels"][eid] for eid in los_te_ids], dtype=np.float64)
    p90_thr = float(np.quantile(y_los_tr, 0.90))
    y_los_te_p90 = (y_los_te > p90_thr).astype(np.float64)

    tab_los_tr = np.vstack([cohort["tabular"][eid] for eid in los_tr_ids])
    tab_los_te = np.vstack([cohort["tabular"][eid] for eid in los_te_ids])

    los_arms: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
        "full_history_leaked": (
            np.vstack([emb_leaked[eid] for eid in los_tr_ids]),
            np.vstack([emb_leaked[eid] for eid in los_te_ids]),
        ),
        "causal_admission_t0": (
            np.vstack([emb_t0[eid] for eid in los_tr_ids]),
            np.vstack([emb_t0[eid] for eid in los_te_ids]),
        ),
        "causal_landmark_24h": (
            np.vstack([emb_24h[eid] for eid in los_tr_ids]),
            np.vstack([emb_24h[eid] for eid in los_te_ids]),
        ),
        "baseline_admission_tabular": (tab_los_tr, tab_los_te),
        "causal_t0_plus_tabular": (
            np.hstack([np.vstack([emb_t0[eid] for eid in los_tr_ids]), tab_los_tr]),
            np.hstack([np.vstack([emb_t0[eid] for eid in los_te_ids]), tab_los_te]),
        ),
        "causal_24h_plus_tabular": (
            np.hstack([np.vstack([emb_24h[eid] for eid in los_tr_ids]), tab_los_tr]),
            np.hstack([np.vstack([emb_24h[eid] for eid in los_te_ids]), tab_los_te]),
        ),
    }
    los_preds: dict[str, NDArray[np.float64]] = {
        "baseline_median": np.full(len(y_los_te), float(np.median(y_los_tr)), dtype=np.float64),
    }
    for arm_name, (x_tr, x_te) in los_arms.items():
        los_preds[arm_name] = _fit_and_predict_regression(x_tr, y_los_tr, x_te, seed=seed)

    los_metrics = {
        arm: {
            "mae": paired_bootstrap_ci(y_los_te, p, None, _mae, n_bootstrap=n_bootstrap, seed=seed),
            "spearman": paired_bootstrap_ci(y_los_te, p, None, _spearman, n_bootstrap=n_bootstrap, seed=seed),
            "extreme_p90_auc": paired_bootstrap_ci(
                y_los_te_p90, p, None, roc_auc_exact, n_bootstrap=n_bootstrap, seed=seed
            ),
        }
        for arm, p in los_preds.items()
    }
    los_contrasts = {
        "leakage_gap_mae_leaked_minus_t0": paired_bootstrap_ci(
            y_los_te,
            los_preds["full_history_leaked"],
            los_preds["causal_admission_t0"],
            _mae,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "leakage_gap_p90_auc_leaked_minus_t0": paired_bootstrap_ci(
            y_los_te_p90,
            los_preds["full_history_leaked"],
            los_preds["causal_admission_t0"],
            roc_auc_exact,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "leakage_gap_mae_leaked_minus_24h": paired_bootstrap_ci(
            y_los_te,
            los_preds["full_history_leaked"],
            los_preds["causal_landmark_24h"],
            _mae,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "causal_t0_vs_median_mae": paired_bootstrap_ci(
            y_los_te,
            los_preds["causal_admission_t0"],
            los_preds["baseline_median"],
            _mae,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "causal_24h_plus_tab_vs_tab_mae": paired_bootstrap_ci(
            y_los_te,
            los_preds["causal_24h_plus_tabular"],
            los_preds["baseline_admission_tabular"],
            _mae,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "causal_24h_plus_tab_vs_tab_p90_auc": paired_bootstrap_ci(
            y_los_te_p90,
            los_preds["causal_24h_plus_tabular"],
            los_preds["baseline_admission_tabular"],
            roc_auc_exact,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }

    # Glosa classification on common matched billed cohort
    common_glosa_ids = [eid for eid in common_los_ids if eid in cohort["glosa_labels"]]
    glosa_times = [cohort["times"][eid] for eid in common_glosa_ids]
    g_tr_ids, g_te_ids, g_split_t = chronological_entity_split(common_glosa_ids, glosa_times, train_fraction=0.8)

    y_g_tr = np.asarray([cohort["glosa_labels"][eid] for eid in g_tr_ids], dtype=np.float64)
    y_g_te = np.asarray([cohort["glosa_labels"][eid] for eid in g_te_ids], dtype=np.float64)
    tab_g_tr = np.vstack([cohort["tabular"][eid] for eid in g_tr_ids])
    tab_g_te = np.vstack([cohort["tabular"][eid] for eid in g_te_ids])

    glosa_arms: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
        "full_history_leaked": (
            np.vstack([emb_leaked[eid] for eid in g_tr_ids]),
            np.vstack([emb_leaked[eid] for eid in g_te_ids]),
        ),
        "causal_admission_t0": (
            np.vstack([emb_t0[eid] for eid in g_tr_ids]),
            np.vstack([emb_t0[eid] for eid in g_te_ids]),
        ),
        "causal_landmark_24h": (
            np.vstack([emb_24h[eid] for eid in g_tr_ids]),
            np.vstack([emb_24h[eid] for eid in g_te_ids]),
        ),
        "baseline_admission_tabular": (tab_g_tr, tab_g_te),
        "causal_t0_plus_tabular": (
            np.hstack([np.vstack([emb_t0[eid] for eid in g_tr_ids]), tab_g_tr]),
            np.hstack([np.vstack([emb_t0[eid] for eid in g_te_ids]), tab_g_te]),
        ),
        "causal_24h_plus_tabular": (
            np.hstack([np.vstack([emb_24h[eid] for eid in g_tr_ids]), tab_g_tr]),
            np.hstack([np.vstack([emb_24h[eid] for eid in g_te_ids]), tab_g_te]),
        ),
    }
    glosa_preds: dict[str, NDArray[np.float64]] = {}
    for arm_name, (x_tr, x_te) in glosa_arms.items():
        glosa_preds[arm_name] = _fit_and_predict_classification(x_tr, y_g_tr, x_te, seed=seed)

    glosa_metrics = {
        arm: {
            "roc_auc": paired_bootstrap_ci(y_g_te, p, None, roc_auc_exact, n_bootstrap=n_bootstrap, seed=seed),
            "pr_auc": paired_bootstrap_ci(y_g_te, p, None, pr_auc_exact, n_bootstrap=n_bootstrap, seed=seed),
        }
        for arm, p in glosa_preds.items()
    }
    glosa_contrasts = {
        "leakage_gap_roc_auc_leaked_minus_t0": paired_bootstrap_ci(
            y_g_te,
            glosa_preds["full_history_leaked"],
            glosa_preds["causal_admission_t0"],
            roc_auc_exact,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "leakage_gap_roc_auc_leaked_minus_24h": paired_bootstrap_ci(
            y_g_te,
            glosa_preds["full_history_leaked"],
            glosa_preds["causal_landmark_24h"],
            roc_auc_exact,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "causal_t0_plus_tab_vs_tab_roc_auc": paired_bootstrap_ci(
            y_g_te,
            glosa_preds["causal_t0_plus_tabular"],
            glosa_preds["baseline_admission_tabular"],
            roc_auc_exact,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "causal_24h_plus_tab_vs_tab_roc_auc": paired_bootstrap_ci(
            y_g_te,
            glosa_preds["causal_24h_plus_tabular"],
            glosa_preds["baseline_admission_tabular"],
            roc_auc_exact,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }

    def _fmt_los(arm: str, label: str) -> str:
        m = los_metrics[arm]
        return f"{label} MAE={m['mae']['point']:.2f}d / p90AUC={m['extreme_p90_auc']['point']:.4f}"

    print(
        f"  [LOS n_te={len(los_te_ids):,}] "
        + " | ".join(
            [
                _fmt_los("full_history_leaked", "leaked"),
                _fmt_los("causal_admission_t0", "causal_t0"),
                _fmt_los("causal_landmark_24h", "causal_24h"),
                _fmt_los("baseline_admission_tabular", "tab"),
                _fmt_los("causal_24h_plus_tabular", "24h+tab"),
            ]
        )
    )
    print(
        f"  [Glosa n_te={len(g_te_ids):,}, pos={100 * float(np.mean(y_g_te)):.1f}%] "
        f"leaked AUC={glosa_metrics['full_history_leaked']['roc_auc']['point']:.4f} | "
        f"causal_t0 AUC={glosa_metrics['causal_admission_t0']['roc_auc']['point']:.4f} | "
        f"causal_24h AUC={glosa_metrics['causal_landmark_24h']['roc_auc']['point']:.4f} | "
        f"tab AUC={glosa_metrics['baseline_admission_tabular']['roc_auc']['point']:.4f} | "
        f"t0+tab AUC={glosa_metrics['causal_t0_plus_tabular']['roc_auc']['point']:.4f} | "
        f"24h+tab AUC={glosa_metrics['causal_24h_plus_tabular']['roc_auc']['point']:.4f}",
        flush=True,
    )

    return {
        "hospital": hospital,
        "graph_truncation": {
            "causal_admission_t0": t0_stats,
            "causal_landmark_24h": h24_stats,
        },
        "rust_graph_fits": {
            "full_history_leaked": fit_leaked,
            "causal_admission_t0": fit_t0,
            "causal_landmark_24h": fit_24h,
        },
        "los": {
            "n_train": len(los_tr_ids),
            "n_test": len(los_te_ids),
            "split_t_epoch": los_split_t,
            "p90_threshold_days_train": p90_thr,
            "median_days_test": float(np.median(y_los_te)),
            "arms": los_metrics,
            "paired_contrasts": los_contrasts,
        },
        "glosa": {
            "n_train": len(g_tr_ids),
            "n_test": len(g_te_ids),
            "split_t_epoch": g_split_t,
            "pos_rate_train": float(np.mean(y_g_tr)),
            "pos_rate_test": float(np.mean(y_g_te)),
            "arms": glosa_metrics,
            "paired_contrasts": glosa_contrasts,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/aggregated_fixed_union.db")
    parser.add_argument("--catalog-path", default="data/ai_friendly_catalog.json")
    parser.add_argument("--hospitals", default="GHO-UNIMEDVITORIA2,GHO-REALGRANDEZA,GHO-MEDTOUR")
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--output", default="docs/benchmarks/admission-truncated-hospital-probe.json")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    hospitals = [h.strip() for h in args.hospitals.split(",") if h.strip()]
    con = duckdb.connect(args.db_path, read_only=True)
    try:
        results = [
            _run_hospital(
                con,
                args.catalog_path,
                h,
                dim=args.dim,
                epochs=args.epochs,
                seed=args.seed,
                n_bootstrap=args.bootstrap_draws,
            )
            for h in hospitals
        ]
    finally:
        con.close()

    raw_backend = jc.backend_info()
    backend_meta = {k: v for k, v in raw_backend.items() if k != "rust_library_path"}
    if raw_backend.get("rust_library_path"):
        backend_meta["rust_library_name"] = Path(str(raw_backend["rust_library_path"])).name

    payload = {
        "schema": "jcube.admission-truncated-hospital-probe.v1",
        "date": "2026-12-17",
        "hypothesis_id": "HYP-013",
        "tech_debt_id": "TD-009",
        "backend": backend_meta,
        "config": {
            "hospitals": hospitals,
            "dim": args.dim,
            "epochs": args.epochs,
            "seed": args.seed,
            "bootstrap_draws": args.bootstrap_draws,
            "split_protocol": "chronological_entity_split (80/20 by DH_ADMISSAO_HOSP, finalized stays only)",
            "graph_training_scope": "transductive_per_admission_truncated",
            "prior_glosa_gating": "t_fin < t_adm AND t_fatu < t_adm (MAX of DH_CADASTRO/DH_ATUALIZACAO/DH_AUDITORIA)",
            "tabular_features": [
                "id_hosp",
                "id_conv",
                "id_orig",
                "fl_urg",
                "adm_month",
                "adm_dow",
                "prior_count",
                "prior_los_mean",
                "prior_glosa_rate",
            ],
            "excluded_cain_leak_predicates": sorted(POST_ADMISSION_LEAK_PREDICATES),
            "excluded_post_admission_table_patterns": list(_POST_ADMISSION_TABLE_PATTERNS),
        },
        "runtime_seconds": time.perf_counter() - t_start,
        "hospitals": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize_for_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved audited benchmark receipt to {out_path} ({payload['runtime_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
