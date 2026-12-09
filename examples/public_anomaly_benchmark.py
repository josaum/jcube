"""Public Anomaly Detection & Tail Risk Benchmark on SMD (38D) and PhysioNet eICU-CRD Demo 2.0.1.

Runs two reproducible public benchmarks without point-adjustment inflation or PHI:
1. Server Machine Dataset (SMD, 6 machines x 38D telemetry): compares causal online
   ``MultiChannelEVTDetector`` (``StreamingJEPA`` multi-scale innovations + PCA residual
   + radial energy) against static EVT and causal rolling Gaussian z-score baselines.
2. PhysioNet eICU-CRD Demo 2.0.1 (multi-hospital US ICU cohort): computes Taleb SCFT
   Extremistan diagnostics and runs a 3-seed hospital-disjoint 24h dual-view POT-JEPA
   + residualized EVT audit with B=500 paired-bootstrap delta-AUC over raw event count.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from event_jepa_cube.arrow_bridge import (
    arrow_array_to_numpy,
    encode_string_list_arrow,
    list_array_to_csr_torch,
    query_arrow,
)
from event_jepa_cube.hyper_encoder import HyperPlatonicEncoder
from event_jepa_cube.streaming import StreamingJEPA
from event_jepa_cube.tail_analytics import (
    MultiChannelEVTDetector,
    evt_calibrate_scores,
    fit_conditional_gpd_head,
    fit_evt_ensemble,
    residualize_against_covariate,
    spherical_knn_anomaly_scores,
    tail_profile,
)
from examples.hospital_fat_tail_audit import (
    _bootstrap_auc_ci,
    _bootstrap_auc_delta_ci,
    _bootstrap_indices,
    _build_bow_vocab_arrow,
    _build_schema_tensors_arrow,
    _compute_trivial_zeroshot_baselines_arrow,
    _score_lgbm_binary_auc,
    _score_lgbm_tail_baseline,
    _train_single_arm_arrow,
)
from examples.hyper_platonic_hospital import (
    MAX_SCHEMA_TOKENS,
    embed_code_cards,
    fit_zca,
)
from examples.platonic_hospital_jepa import MAX_LEN, fit_logistic_head, roc_auc
from examples.platonic_views import FloatArray, fit_rotation

SMD_MACHINES = (
    "machine-1-1",
    "machine-1-2",
    "machine-2-1",
    "machine-2-2",
    "machine-3-1",
    "machine-3-2",
)
SMD_BASE_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
EICU_BASE_URL = "https://physionet.org/files/eicu-crd-demo/2.0.1"
EICU_LANDMARK_MIN = 1440  # 24h early-warning landmark


def _download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "jcube-public-benchmark/0.3"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def _average_precision(y_true: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    """Compute exact area under precision-recall curve (zero external deps)."""
    pos = int(np.sum(y_true))
    if pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp / ranks
    return float(np.sum(prec[y_sorted == 1]) / float(pos))


def _segment_recall(y_true: NDArray[np.int64], pred_alarm: NDArray[np.bool_]) -> tuple[int, int, float]:
    """Fraction of contiguous ground-truth anomaly incidents with >= 1 alarm inside the incident."""
    n = len(y_true)
    i = 0
    total_incidents = 0
    detected_incidents = 0
    while i < n:
        if y_true[i] == 1:
            total_incidents += 1
            j = i
            while j < n and y_true[j] == 1:
                j += 1
            if bool(np.any(pred_alarm[i:j])):
                detected_incidents += 1
            i = j
        else:
            i += 1
    rec = float(detected_incidents / total_incidents) if total_incidents > 0 else 1.0
    return detected_incidents, total_incidents, rec


def _pointwise_f1(y_true: NDArray[np.int64], pred_alarm: NDArray[np.bool_]) -> dict[str, float]:
    tp = int(np.sum((y_true == 1) & pred_alarm))
    fp = int(np.sum((y_true == 0) & pred_alarm))
    fn = int(np.sum((y_true == 1) & (~pred_alarm)))
    prec = float(tp / max(tp + fp, 1))
    rec = float(tp / max(tp + fn, 1))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-12)) if (prec + rec) > 0.0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def _causal_rolling_zscore_max(x: NDArray[np.float64], window: int = 500) -> NDArray[np.float64]:
    """Strictly causal sliding-window max absolute z-score over D telemetry dimensions."""
    t_len, dim = x.shape
    csum = np.vstack([np.zeros((1, dim), dtype=np.float64), np.cumsum(x, axis=0)])
    csum2 = np.vstack([np.zeros((1, dim), dtype=np.float64), np.cumsum(x * x, axis=0)])
    out = np.zeros(t_len, dtype=np.float64)
    for t in range(1, t_len):
        lo = max(0, t - window)
        cnt = float(t - lo)
        mu = (csum[t] - csum[lo]) / cnt
        ex2 = (csum2[t] - csum2[lo]) / cnt
        sd = np.sqrt(np.maximum(ex2 - mu * mu, 1e-4))
        out[t] = float(np.max(np.abs((x[t] - mu) / sd)))
    return out


def _smd_machine_channels(
    x_tr: NDArray[np.float64],
    x_te: NDArray[np.float64],
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
    """Extract 4 causal streaming telemetry signals from 38D SMD series (fit stats purely on train)."""
    med = np.median(x_tr, axis=0)
    iqr = np.quantile(x_tr, 0.75, axis=0) - np.quantile(x_tr, 0.25, axis=0)
    sd = np.std(x_tr, axis=0)
    scale = np.where(iqr > 1e-4, iqr, np.where(sd > 1e-4, sd, 1.0))

    z_tr = np.clip((x_tr - med) / scale, -20.0, 20.0)
    z_te = np.clip((x_te - med) / scale, -20.0, 20.0)

    # Fit PCA reconstruction basis strictly on train
    mu_tr = np.mean(z_tr, axis=0)
    centered_tr = z_tr - mu_tr
    _, s_vals, vt = np.linalg.svd(centered_tr, full_matrices=False)
    eig = (s_vals ** 2) / max(np.sum(s_vals ** 2), 1e-12)
    cum_var = np.cumsum(eig)
    k_pca = int(min(12, max(2, int(np.searchsorted(cum_var, 0.95)) + 1)))
    proj = vt[:k_pca].T @ vt[:k_pca]
    eye = np.eye(z_tr.shape[1], dtype=np.float64)
    resid_mat = eye - proj

    pca_tr = np.linalg.norm(centered_tr @ resid_mat, axis=1)
    pca_te = np.linalg.norm((z_te - mu_tr) @ resid_mat, axis=1)
    rad_tr = np.linalg.norm(z_tr, axis=1)
    rad_te = np.linalg.norm(z_te, axis=1)

    # Strictly causal StreamingJEPA multi-scale EMA innovations (unit time steps)
    fast_jepa = StreamingJEPA(embedding_dim=z_tr.shape[1], alpha=0.25)
    slow_jepa = StreamingJEPA(embedding_dim=z_tr.shape[1], alpha=0.05)

    def _run_jepa(mat: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        f_out = np.empty(mat.shape[0], dtype=np.float64)
        s_out = np.empty(mat.shape[0], dtype=np.float64)
        rows = mat.tolist()
        for t, row in enumerate(rows):
            fast_jepa.update(row, float(t + 1))
            slow_jepa.update(row, float(t + 1))
            f_out[t] = fast_jepa.last_surprise
            s_out[t] = slow_jepa.last_surprise
        return f_out, s_out

    fast_tr, slow_tr = _run_jepa(z_tr)
    n_tr = float(z_tr.shape[0])
    fast_te = np.empty(z_te.shape[0], dtype=np.float64)
    slow_te = np.empty(z_te.shape[0], dtype=np.float64)
    for t, row in enumerate(z_te.tolist()):
        ts = n_tr + float(t + 1)
        fast_jepa.update(row, ts)
        slow_jepa.update(row, ts)
        fast_te[t] = fast_jepa.last_surprise
        slow_te[t] = slow_jepa.last_surprise

    tr_ch = {
        "fast_ema_innovation": fast_tr,
        "slow_ema_innovation": slow_tr,
        "pca_recon_error": pca_tr,
        "radial_energy": rad_tr,
    }
    te_ch = {
        "fast_ema_innovation": fast_te,
        "slow_ema_innovation": slow_te,
        "pca_recon_error": pca_te,
        "radial_energy": rad_te,
    }
    return tr_ch, te_ch


def audit_smd_benchmark(cache_dir: Path) -> dict[str, Any]:
    """Run strictly non-inflated point-wise and incident-level evaluation on 6 SMD machines."""
    smd_dir = cache_dir / "smd"
    machines_out: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {}

    for m in SMD_MACHINES:
        for sub in ("train", "test", "test_label"):
            _download_if_missing(f"{SMD_BASE_URL}/{sub}/{m}.txt", smd_dir / sub / f"{m}.txt")

        x_tr = np.loadtxt(smd_dir / "train" / f"{m}.txt", delimiter=",", dtype=np.float64)
        x_te = np.loadtxt(smd_dir / "test" / f"{m}.txt", delimiter=",", dtype=np.float64)
        y_te = np.loadtxt(smd_dir / "test_label" / f"{m}.txt", dtype=np.int64).reshape(-1)

        tr_ch, te_ch = _smd_machine_channels(x_tr, x_te)
        ch_names = list(tr_ch.keys())

        # 1. Online causal rolling MultiChannelEVTDetector (warmed up on last 500 train samples)
        t0 = time.perf_counter()
        det = MultiChannelEVTDetector(
            channels=ch_names,
            window_size=500,
            refit_stride=64,
            threshold_quantile=0.95,
            alarm_alpha=0.05,
            min_warmup=100,
        )
        warm_slice = {ch: tr_ch[ch][-500:] for ch in ch_names}
        det.warmup(warm_slice)
        n_te = x_te.shape[0]
        roll_bits = np.empty(n_te, dtype=np.float64)
        roll_p = np.empty(n_te, dtype=np.float64)
        roll_top_counts: dict[str, int] = {ch: 0 for ch in ch_names}
        for idx in range(n_te):
            al = det.update({ch: float(te_ch[ch][idx]) for ch in ch_names}, trigger_step=idx)
            roll_bits[idx] = al.surprise_bits
            roll_p[idx] = al.exceedance_prob
            if al.is_anomaly and al.top_channel is not None:
                roll_top_counts[al.top_channel] += 1
        stream_sec = max(time.perf_counter() - t0, 1e-6)
        throughput = float(n_te / stream_sec)

        # 2. Static EVT on same 4 channels
        static_bits_cols = [evt_calibrate_scores(tr_ch[ch], te_ch[ch]).surprise_bits for ch in ch_names]
        static_bits_raw = np.mean(np.column_stack(static_bits_cols), axis=1)
        static_tr_cols = [evt_calibrate_scores(tr_ch[ch], tr_ch[ch]).surprise_bits for ch in ch_names]
        static_evt = evt_calibrate_scores(np.mean(np.column_stack(static_tr_cols), axis=1), static_bits_raw)

        # 3. Single-channel PCA static EVT
        pca_evt = evt_calibrate_scores(tr_ch["pca_recon_error"], te_ch["pca_recon_error"])

        # 4. Causal rolling 38D Gaussian z-score baseline
        full_x = np.vstack([x_tr[-500:], x_te])
        z_scores_all = _causal_rolling_zscore_max(full_x, window=500)
        z_te = z_scores_all[500:]
        # Upper-tail 5% threshold equivalent on max-over-38 Gaussians calibrated on train suffix (fair p0.05 alarm rate)
        z_tr_ref = z_scores_all[:500]
        z_u05 = float(np.quantile(z_tr_ref, 0.95))

        detectors = {
            "jcube_rolling_evt": (roll_bits, roll_p <= 0.05),
            "jcube_static_evt": (static_evt.surprise_bits, static_evt.exceedance_probs <= 0.05),
            "pca_static_evt": (pca_evt.surprise_bits, pca_evt.exceedance_probs <= 0.05),
            "rolling_zscore_max": (z_te, z_te > z_u05),
        }

        det_metrics: dict[str, dict[str, Any]] = {}
        for name, (scores, alarms) in detectors.items():
            auc = roc_auc(y_te, scores)
            ap = _average_precision(y_te, scores)
            pw = _pointwise_f1(y_te, alarms)
            inc_det, inc_tot, inc_rec = _segment_recall(y_te, alarms)
            flag_rate = float(np.mean(alarms))
            det_metrics[name] = {
                "pointwise_roc_auc": auc,
                "pointwise_pr_auc": ap,
                "pointwise_f1_p05": pw["f1"],
                "pointwise_precision_p05": pw["precision"],
                "pointwise_recall_p05": pw["recall"],
                "incident_recall_p05": inc_rec,
                "incidents_detected": inc_det,
                "incidents_total": inc_tot,
                "flagged_rate_p05": flag_rate,
            }
            bucket = agg.setdefault(name, {"auc": [], "ap": [], "f1": [], "inc_rec": [], "flag_rate": []})
            bucket["auc"].append(auc)
            bucket["ap"].append(ap)
            bucket["f1"].append(pw["f1"])
            bucket["inc_rec"].append(inc_rec)
            bucket["flag_rate"].append(flag_rate)

        machines_out.append(
            {
                "machine": m,
                "n_train": int(x_tr.shape[0]),
                "n_test": int(n_te),
                "n_features": int(x_tr.shape[1]),
                "anomaly_rate": float(np.mean(y_te)),
                "rolling_evt_events_per_sec": throughput,
                "rolling_evt_top_channel_alarms": roll_top_counts,
                "detectors": det_metrics,
            }
        )

    aggregate = {
        name: {
            "mean_pointwise_roc_auc": float(mean(vals["auc"])),
            "mean_pointwise_pr_auc": float(mean(vals["ap"])),
            "mean_pointwise_f1_p05": float(mean(vals["f1"])),
            "mean_incident_recall_p05": float(mean(vals["inc_rec"])),
            "mean_flagged_rate_p05": float(mean(vals["flag_rate"])),
        }
        for name, vals in agg.items()
    }
    mean_tp = float(mean(m["rolling_evt_events_per_sec"] for m in machines_out))
    return {
        "dataset": "SMD (Server Machine Dataset, 6 machines x 38D)",
        "evaluation_protocol": "strict_non_point_adjusted",
        "rolling_evt_mean_events_per_sec": mean_tp,
        "aggregate": aggregate,
        "machines": machines_out,
    }


def _eicu_tail_map(eicu_dir: Path) -> dict[str, Any]:
    """Compute Taleb SCFT Extremistan map for eICU Demo ICU and Hospital LOS."""
    p_path = str(eicu_dir / "patient.csv.gz")
    with duckdb.connect(":memory:") as con:
        los_tbl = query_arrow(
            con,
            f"""
            SELECT unitdischargeoffset::FLOAT8 / 1440.0 AS icu_los_days,
                   hospitaldischargeoffset::FLOAT8 / 1440.0 AS hosp_los_days
            FROM read_csv_auto('{p_path}', compression='gzip')
            WHERE unitdischargeoffset > 0 AND hospitaldischargeoffset > 0
            """,
        )
    out: dict[str, Any] = {}
    for col in ("icu_los_days", "hosp_los_days"):
        vals = arrow_array_to_numpy(los_tbl[col])
        prof = tail_profile(vals, seed=42)
        h95 = next((h for h in prof.hill_estimates if abs(h.quantile - 0.95) < 1e-6), prof.hill_estimates[-1])
        h99 = next((h for h in prof.hill_estimates if abs(h.quantile - 0.99) < 1e-6), prof.hill_estimates[-1])
        out[col] = {
            "n": prof.n,
            "median": prof.median,
            "mean": prof.mean,
            "p99": prof.p99,
            "max": prof.max_val,
            "hill_alpha_p95": h95.alpha,
            "hill_alpha_p99": h99.alpha,
            "gpd_xi_p95": prof.gpd_p95.xi,
            "kappa_100": prof.kappa_100,
            "eq_gaussian_n30": prof.equivalent_gaussian_n30,
            "top1pct_share": prof.top_1pct_empirical_share,
            "top10pct_share": prof.top_10pct_empirical_share,
            "r2": float(prof.max_to_sum.get(2, 0.0)),
            "pareto_shadow_tail_mean_p99": h99.shadow_tail_mean,
            "emp_tail_mean_p99": h99.empirical_tail_mean,
            "regime": prof.regime,
        }
    return out


def _load_eicu_dual_view(eicu_dir: Path) -> pa.Table:
    """Load strictly hospital-attributable 24h dual-view ICU stays via DuckDB -> Arrow IPC."""
    p_path = str(eicu_dir / "patient.csv.gz")
    l_path = str(eicu_dir / "lab.csv.gz")
    m_path = str(eicu_dir / "medication.csv.gz")
    d_path = str(eicu_dir / "diagnosis.csv.gz")

    sql = f"""
        WITH cohort AS (
            SELECT patientunitstayid,
                   hospitalid,
                   (abs(hash(hospitalid::VARCHAR)) % 100)::INTEGER AS split_bucket,
                   unitdischargeoffset::FLOAT8 / 1440.0 AS total_los_days,
                   (unitdischargeoffset - {EICU_LANDMARK_MIN})::FLOAT8 / 1440.0 AS rem_days,
                   CASE WHEN unitdischargestatus = 'Expired' THEN 1 ELSE 0 END AS expired
            FROM read_csv_auto('{p_path}', compression='gzip')
            WHERE unitdischargeoffset > {EICU_LANDMARK_MIN}
              AND hospitalid IS NOT NULL
        ),
        lab_bounds AS (
            SELECT l.labname,
                   quantile_cont(l.labresult, 0.10) AS q10,
                   quantile_cont(l.labresult, 0.90) AS q90
            FROM read_csv_auto('{l_path}', compression='gzip') l
            JOIN cohort c USING (patientunitstayid)
            WHERE c.split_bucket < 45
              AND l.labresultoffset BETWEEN 0 AND {EICU_LANDMARK_MIN}
              AND l.labresult IS NOT NULL
              AND l.labname IS NOT NULL
            GROUP BY l.labname
        ),
        va_dedup AS (
            SELECT DISTINCT c.patientunitstayid,
                   least(24.0, greatest(0.0, l.labresultoffset::FLOAT8 / 60.0)) AS hours,
                   'LAB:' || trim(l.labname::VARCHAR) ||
                   CASE
                     WHEN b.q10 IS NOT NULL AND l.labresult < b.q10 THEN '|LOW'
                     WHEN b.q90 IS NOT NULL AND l.labresult > b.q90 THEN '|HIGH'
                     ELSE ''
                   END AS token
            FROM cohort c
            JOIN read_csv_auto('{l_path}', compression='gzip') l USING (patientunitstayid)
            LEFT JOIN lab_bounds b ON l.labname = b.labname
            WHERE l.labresultoffset BETWEEN 0 AND {EICU_LANDMARK_MIN}
              AND l.labname IS NOT NULL
        ),
        va_agg AS (
            SELECT patientunitstayid,
                   list(hours::FLOAT4 ORDER BY hours, token) AS va_hours,
                   list(token ORDER BY hours, token) AS va_tokens
            FROM va_dedup
            GROUP BY patientunitstayid
            HAVING count(*) >= 2
        ),
        vb_raw AS (
            SELECT c.patientunitstayid,
                   least(24.0, greatest(0.0, m.drugstartoffset::FLOAT8 / 60.0)) AS hours,
                   'MED:' || substr(trim(m.drugname::VARCHAR), 1, 48) AS token
            FROM cohort c
            JOIN read_csv_auto('{m_path}', compression='gzip') m USING (patientunitstayid)
            WHERE m.drugstartoffset BETWEEN -1440 AND {EICU_LANDMARK_MIN}
              AND m.drugname IS NOT NULL
            UNION ALL
            SELECT c.patientunitstayid,
                   least(24.0, greatest(0.0, dx.diagnosisoffset::FLOAT8 / 60.0)) AS hours,
                   'DX:' || substr(trim(coalesce(nullif(dx.icd9code, ''), dx.diagnosisstring)::VARCHAR), 1, 48) AS token
            FROM cohort c
            JOIN read_csv_auto('{d_path}', compression='gzip') dx USING (patientunitstayid)
            WHERE dx.diagnosisoffset BETWEEN -1440 AND {EICU_LANDMARK_MIN}
              AND coalesce(dx.icd9code, dx.diagnosisstring) IS NOT NULL
        ),
        vb_dedup AS (
            SELECT DISTINCT patientunitstayid, hours, token FROM vb_raw
        ),
        vb_agg AS (
            SELECT patientunitstayid,
                   list(hours::FLOAT4 ORDER BY hours, token) AS vb_hours,
                   list(token ORDER BY hours, token) AS vb_tokens
            FROM vb_dedup
            GROUP BY patientunitstayid
            HAVING count(*) >= 2
        )
        SELECT c.hospitalid,
               c.split_bucket,
               c.rem_days,
               c.expired,
               va.va_hours,
               va.va_tokens,
               vb.vb_hours,
               vb.vb_tokens
        FROM cohort c
        JOIN va_agg va USING (patientunitstayid)
        JOIN vb_agg vb USING (patientunitstayid)
        ORDER BY c.hospitalid, c.patientunitstayid
    """
    with duckdb.connect(":memory:") as con:
        return query_arrow(con, sql)


def _split_hospitals_disjoint(tbl: pa.Table) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table]:
    """Deterministic hospital-disjoint 4-way split matching SQL split_bucket (zero test leakage)."""
    b_arr = tbl["split_bucket"]
    enc = tbl.filter(pc.less(b_arr, 45))
    aln = tbl.filter(pc.and_(pc.greater_equal(b_arr, 45), pc.less(b_arr, 57)))
    prb = tbl.filter(pc.and_(pc.greater_equal(b_arr, 57), pc.less(b_arr, 72)))
    tst = tbl.filter(pc.greater_equal(b_arr, 72))
    return enc, aln, prb, tst


def _raw_bow_arrow(
    token_lists: pa.Array | pa.ChunkedArray,
    hour_lists: pa.Array | pa.ChunkedArray,
    bow_vocab: dict[str, int],
) -> FloatArray:
    n = len(token_lists)
    width = len(bow_vocab)
    unk_id = bow_vocab["<UNK>"]
    ordered = [tok for tok, _ in sorted(bow_vocab.items(), key=lambda kv: kv[1])]
    enc_ids = encode_string_list_arrow(token_lists, ordered, unknown_id=unk_id)
    tok_csr = list_array_to_csr_torch(enc_ids)
    hr_csr = list_array_to_csr_torch(hour_lists)
    offsets = tok_csr.offsets.cpu().numpy().astype(np.int64)
    vals = tok_csr.values.cpu().numpy().astype(np.int64)
    hrs = hr_csr.values.cpu().numpy().astype(np.float64)
    lens = offsets[1:] - offsets[:-1]
    row_ids = np.repeat(np.arange(n, dtype=np.int64), lens)
    feats = np.zeros((n, width + 2), dtype=np.float64)
    if vals.size > 0:
        np.add.at(feats, (row_ids, vals), 1.0)
        feats[:, :width] = np.log1p(feats[:, :width])
    feats[:, width] = np.log1p(lens.astype(np.float64))
    has_span = lens > 1
    if np.any(has_span):
        span_hrs = hrs[offsets[1:][has_span] - 1] - hrs[offsets[:-1][has_span]]
        feats[has_span, width + 1] = np.maximum(0.0, span_hrs) / 24.0
    return feats


def _extract_eicu_seed_features(
    sub_tbl: pa.Table,
    enc_a: HyperPlatonicEncoder,
    enc_b: HyperPlatonicEncoder,
    voc_a: dict[str, int],
    voc_b: dict[str, int],
    sch_a: Any,
    sch_b: Any,
    rot_ba: FloatArray,
    zca_a: Any,
    zca_b: Any,
) -> tuple[FloatArray, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    res_a = enc_a.encode_arrow(sub_tbl["va_tokens"], sub_tbl["va_hours"], voc_a, sch_a, max_len=MAX_LEN)
    res_b = enc_b.encode_arrow(sub_tbl["vb_tokens"], sub_tbl["vb_hours"], voc_b, sch_b, max_len=MAX_LEN)
    za = res_a.embeddings.detach().cpu().numpy().astype(np.float64)
    zb = res_b.embeddings.detach().cpu().numpy().astype(np.float64) @ rot_ba
    mu_a, w_a = zca_a
    mu_b, w_b = zca_b
    za_w = (za - mu_a) @ w_a
    zb_w = (zb - mu_b) @ w_b
    x_feat = np.hstack([za_w, zb_w])
    surp = 0.5 * (
        res_a.max_surprise.detach().cpu().numpy().astype(np.float64)
        + res_b.max_surprise.detach().cpu().numpy().astype(np.float64)
    )
    rad = 0.5 * (
        res_a.radial_energy.detach().cpu().numpy().astype(np.float64)
        + res_b.radial_energy.detach().cpu().numpy().astype(np.float64)
    )
    ua = za / np.maximum(np.linalg.norm(za, axis=1, keepdims=True), 1e-8)
    ub = zb / np.maximum(np.linalg.norm(zb, axis=1, keepdims=True), 1e-8)
    xview = np.linalg.norm(ua - ub, axis=1)
    return x_feat, surp, rad, xview


def audit_eicu_demo(cache_dir: Path, *, seeds: tuple[int, ...] = (42, 43, 44), n_boot: int = 500) -> dict[str, Any]:
    """Run SCFT Extremistan profiling and 3-seed unseen-hospital audit on PhysioNet eICU Demo."""
    eicu_dir = cache_dir / "eicu_demo"
    for fn in ("patient.csv.gz", "lab.csv.gz", "medication.csv.gz", "diagnosis.csv.gz"):
        _download_if_missing(f"{EICU_BASE_URL}/{fn}", eicu_dir / fn)

    tail_map = _eicu_tail_map(eicu_dir)
    tbl = _load_eicu_dual_view(eicu_dir)
    enc_tbl, aln_tbl, prb_tbl, tst_tbl = _split_hospitals_disjoint(tbl)

    # Embed unique token strings via cached local multilingual-e5-small
    all_toks = set(enc_tbl["va_tokens"].combine_chunks().values.to_pylist())
    all_toks.update(enc_tbl["vb_tokens"].combine_chunks().values.to_pylist())
    all_toks.update(aln_tbl["va_tokens"].combine_chunks().values.to_pylist())
    all_toks.update(aln_tbl["vb_tokens"].combine_chunks().values.to_pylist())
    all_toks.update(prb_tbl["va_tokens"].combine_chunks().values.to_pylist())
    all_toks.update(prb_tbl["vb_tokens"].combine_chunks().values.to_pylist())
    all_toks.update(tst_tbl["va_tokens"].combine_chunks().values.to_pylist())
    all_toks.update(tst_tbl["vb_tokens"].combine_chunks().values.to_pylist())
    descriptions = {str(t): f"ICU clinical event {t}" for t in all_toks if t is not None}
    card_vecs, _used_e5 = embed_code_cards(descriptions)

    voc_a, emb_a, lfq_a = _build_schema_tensors_arrow(
        enc_tbl["va_tokens"], tbl["va_tokens"], card_vecs, max_tokens=MAX_SCHEMA_TOKENS
    )
    voc_b, emb_b, lfq_b = _build_schema_tensors_arrow(
        enc_tbl["vb_tokens"], tbl["vb_tokens"], card_vecs, max_tokens=MAX_SCHEMA_TOKENS
    )
    bow_a = _build_bow_vocab_arrow(enc_tbl["va_tokens"], max_tokens=192)
    bow_b = _build_bow_vocab_arrow(enc_tbl["vb_tokens"], max_tokens=192)

    raw_prb = np.hstack(
        [
            _raw_bow_arrow(prb_tbl["va_tokens"], prb_tbl["va_hours"], bow_a),
            _raw_bow_arrow(prb_tbl["vb_tokens"], prb_tbl["vb_hours"], bow_b),
        ]
    )
    raw_tst = np.hstack(
        [
            _raw_bow_arrow(tst_tbl["va_tokens"], tst_tbl["va_hours"], bow_a),
            _raw_bow_arrow(tst_tbl["vb_tokens"], tst_tbl["vb_hours"], bow_b),
        ]
    )

    y_rem_prb = arrow_array_to_numpy(prb_tbl["rem_days"])
    y_rem_tst = arrow_array_to_numpy(tst_tbl["rem_days"])
    y_exp_prb = arrow_array_to_numpy(prb_tbl["expired"]).astype(np.int64)
    y_exp_tst = arrow_array_to_numpy(tst_tbl["expired"]).astype(np.int64)

    u90 = float(np.quantile(y_rem_prb, 0.90))
    y_los_ext_prb = (y_rem_prb > u90).astype(np.int64)
    y_los_ext_tst = (y_rem_tst > u90).astype(np.int64)

    b_idx = _bootstrap_indices(len(tst_tbl), n_boot=n_boot, seed=42)
    triv_prb, triv_tst = _compute_trivial_zeroshot_baselines_arrow(prb_tbl, tst_tbl, card_vecs)
    count_prb = triv_prb["baseline_raw_event_count"]
    count_tst = triv_tst["baseline_raw_event_count"]

    per_seed_los_det: dict[str, list[float]] = {}
    per_seed_exp_det: dict[str, list[float]] = {}
    los_delta_rows: list[dict[str, float]] = []
    exp_delta_rows: list[dict[str, float]] = []
    sup_exp_rows: dict[str, list[float]] = {}
    sup_los_rows: dict[str, list[float]] = {}

    last_b_idx = b_idx
    last_scores_los: dict[str, NDArray[np.float64]] = {}
    last_scores_exp: dict[str, NDArray[np.float64]] = {}

    for seed in seeds:
        enc_a, sch_a = _train_single_arm_arrow(
            enc_tbl["va_tokens"], enc_tbl["va_hours"], voc_a, emb_a, lfq_a, seed=seed
        )
        enc_b, sch_b = _train_single_arm_arrow(
            enc_tbl["vb_tokens"], enc_tbl["vb_hours"], voc_b, emb_b, lfq_b, seed=seed + 100
        )

        # Orthogonal Procrustes alignment on unseen alignment hospitals
        res_a_aln = enc_a.encode_arrow(aln_tbl["va_tokens"], aln_tbl["va_hours"], voc_a, sch_a, max_len=MAX_LEN)
        res_b_aln = enc_b.encode_arrow(aln_tbl["vb_tokens"], aln_tbl["vb_hours"], voc_b, sch_b, max_len=MAX_LEN)
        za_aln = res_a_aln.embeddings.detach().cpu().numpy().astype(np.float64)
        zb_aln = res_b_aln.embeddings.detach().cpu().numpy().astype(np.float64)
        rot_ba = fit_rotation(za_aln, zb_aln)
        zca_a = fit_zca(za_aln)
        zca_b = fit_zca(zb_aln @ rot_ba)

        x_prb, surp_prb, rad_prb, xview_prb = _extract_eicu_seed_features(
            prb_tbl, enc_a, enc_b, voc_a, voc_b, sch_a, sch_b, rot_ba, zca_a, zca_b
        )
        x_tst, surp_tst, rad_tst, xview_tst = _extract_eicu_seed_features(
            tst_tbl, enc_a, enc_b, voc_a, voc_b, sch_a, sch_b, rot_ba, zca_a, zca_b
        )
        knn_prb, knn_tst = spherical_knn_anomaly_scores(x_prb, x_tst, k=15)

        r_surp_prb, r_surp_tst = residualize_against_covariate(surp_prb, count_prb, surp_tst, count_tst)
        r_knn_prb, r_knn_tst = residualize_against_covariate(knn_prb, count_prb, knn_tst, count_tst)
        r_rad_prb, r_rad_tst = residualize_against_covariate(rad_prb, count_prb, rad_tst, count_tst)
        r_xv_prb, r_xv_tst = residualize_against_covariate(xview_prb, count_prb, xview_tst, count_tst)

        raw_ch_prb = {
            "fast_weight_surprise": surp_prb,
            "spherical_knn_density": knn_prb,
            "radial_tail_energy": rad_prb,
            "cross_view_disagreement": xview_prb,
        }
        raw_ch_tst = {
            "fast_weight_surprise": surp_tst,
            "spherical_knn_density": knn_tst,
            "radial_tail_energy": rad_tst,
            "cross_view_disagreement": xview_tst,
        }
        vol_ch_prb = {
            "baseline_raw_event_count": count_prb,
            "resid_fast_weight_surprise": r_surp_prb,
            "resid_spherical_knn_density": r_knn_prb,
            "resid_radial_tail_energy": r_rad_prb,
            "resid_cross_view_disagreement": r_xv_prb,
        }
        vol_ch_tst = {
            "baseline_raw_event_count": count_tst,
            "resid_fast_weight_surprise": r_surp_tst,
            "resid_spherical_knn_density": r_knn_tst,
            "resid_radial_tail_energy": r_rad_tst,
            "resid_cross_view_disagreement": r_xv_tst,
        }

        for target_name, y_prb_bin, y_tst_bin, seed_store, delta_store, last_store in [
            ("rem_los_p90", y_los_ext_prb, y_los_ext_tst, per_seed_los_det, los_delta_rows, last_scores_los),
            ("icu_mortality", y_exp_prb, y_exp_tst, per_seed_exp_det, exp_delta_rows, last_scores_exp),
        ]:
            ens = fit_evt_ensemble(raw_ch_prb, raw_ch_tst, y_train_extreme=y_prb_bin)
            vol_ens = fit_evt_ensemble(vol_ch_prb, vol_ch_tst, y_train_extreme=y_prb_bin)
            resid_evt = evt_calibrate_scores(r_surp_prb, r_surp_tst)
            cnt_evt = evt_calibrate_scores(count_prb, count_tst)
            e5_evt = evt_calibrate_scores(
                triv_prb["baseline_e5_mean_pool_knn"], triv_tst["baseline_e5_mean_pool_knn"]
            )
            e5_xv_evt = evt_calibrate_scores(
                triv_prb["baseline_e5_view_disagreement"], triv_tst["baseline_e5_view_disagreement"]
            )

            scores_map = {
                "routed_evt_ensemble": ens.test_combined_bits,
                "resid_fast_weight_surprise": resid_evt.surprise_bits,
                "volume_augmented_evt_ensemble": vol_ens.test_combined_bits,
                "baseline_raw_event_count": cnt_evt.surprise_bits,
                "baseline_e5_mean_pool_knn": e5_evt.surprise_bits,
                "baseline_e5_view_disagreement": e5_xv_evt.surprise_bits,
            }
            for nm, sc in scores_map.items():
                seed_store.setdefault(nm, []).append(roc_auc(y_tst_bin, sc))
                last_store[nm] = sc

            d_res = _bootstrap_auc_delta_ci(y_tst_bin, vol_ens.test_combined_bits, cnt_evt.surprise_bits, b_idx)
            delta_store.append(d_res)

            if target_name == "icu_mortality":
                x_tr_hyb = np.hstack([x_prb, raw_prb])
                x_te_hyb = np.hstack([x_tst, raw_tst])
                w_bow, b_bow = fit_logistic_head(raw_prb, y_exp_prb)
                w_hyb, b_hyb = fit_logistic_head(x_tr_hyb, y_exp_prb)
                sup_exp_rows.setdefault("linear_raw_bow", []).append(roc_auc(y_exp_tst, raw_tst @ w_bow + b_bow))
                sup_exp_rows.setdefault("linear_hybrid_jepa_bow", []).append(
                    roc_auc(y_exp_tst, x_te_hyb @ w_hyb + b_hyb)
                )
                lg_bow = _score_lgbm_binary_auc(raw_prb, y_exp_prb, raw_tst, y_exp_tst, seed=seed, boot_idx=b_idx)
                lg_hyb = _score_lgbm_binary_auc(x_tr_hyb, y_exp_prb, x_te_hyb, y_exp_tst, seed=seed, boot_idx=b_idx)
                if lg_bow is not None:
                    sup_exp_rows.setdefault("lgbm_raw_bow", []).append(lg_bow[0])
                if lg_hyb is not None:
                    sup_exp_rows.setdefault("lgbm_hybrid_jepa_bow", []).append(lg_hyb[0])
            else:
                x_tr_hyb = np.hstack([x_prb, raw_prb])
                x_te_hyb = np.hstack([x_tst, raw_tst])
                gpd_bow = fit_conditional_gpd_head(raw_prb, y_rem_prb, threshold_quantile=0.90, seed=seed)
                gpd_hyb = fit_conditional_gpd_head(x_tr_hyb, y_rem_prb, threshold_quantile=0.90, seed=seed)
                sup_los_rows.setdefault("gpd_raw_bow_p90", []).append(
                    roc_auc(y_los_ext_tst, gpd_bow.predict(raw_tst)["exceed_prob"])
                )
                sup_los_rows.setdefault("gpd_hybrid_p90", []).append(
                    roc_auc(y_los_ext_tst, gpd_hyb.predict(x_te_hyb)["exceed_prob"])
                )
                lg_t_bow = _score_lgbm_tail_baseline(
                    raw_prb, y_rem_prb, raw_tst, y_rem_tst, seed=seed, boot_idx=b_idx
                )
                lg_t_hyb = _score_lgbm_tail_baseline(
                    x_tr_hyb, y_rem_prb, x_te_hyb, y_rem_tst, seed=seed, boot_idx=b_idx
                )
                if lg_t_bow is not None:
                    sup_los_rows.setdefault("lgbm_raw_bow_p90", []).append(float(lg_t_bow["exceed_p90_auc"]))
                if lg_t_hyb is not None:
                    sup_los_rows.setdefault("lgbm_hybrid_p90", []).append(float(lg_t_hyb["exceed_p90_auc"]))

    def _summarize_target(
        seed_store: dict[str, list[float]],
        delta_rows: list[dict[str, float]],
        last_scores: dict[str, NDArray[np.float64]],
        y_tst_bin: NDArray[np.int64],
    ) -> dict[str, Any]:
        detectors_summary = {}
        for nm, vals in seed_store.items():
            ci = _bootstrap_auc_ci(y_tst_bin, last_scores[nm], last_b_idx)
            detectors_summary[nm] = {
                "auc_mean": float(mean(vals)),
                "auc_sd": float(stdev(vals)) if len(vals) > 1 else 0.0,
                "auc_ci95_last_seed": [float(ci[0]), float(ci[1])],
            }
        return {
            "detectors": detectors_summary,
            "incremental_vs_event_count": {
                "delta_auc": float(mean(r["delta_auc"] for r in delta_rows)),
                "delta_auc_sd": float(stdev(r["delta_auc"] for r in delta_rows)) if len(delta_rows) > 1 else 0.0,
                "delta_auc_ci95_mean": [
                    float(mean(r["delta_auc_ci95"][0] for r in delta_rows)),  # type: ignore[index]
                    float(mean(r["delta_auc_ci95"][1] for r in delta_rows)),  # type: ignore[index]
                ],
                "p_le_zero": float(mean(r["p_le_zero"] for r in delta_rows)),
            },
        }

    return {
        "dataset": "PhysioNet eICU-CRD Demo 2.0.1 (hospital-disjoint 24h landmark)",
        "tail_map": tail_map,
        "counts": {
            "total_dual_view": len(tbl),
            "encoder": len(enc_tbl),
            "alignment": len(aln_tbl),
            "probe": len(prb_tbl),
            "test_unseen_hospitals": len(tst_tbl),
            "n_hospitals_total": len(set(tbl["hospitalid"].to_pylist())),
            "n_hospitals_test": len(set(tst_tbl["hospitalid"].to_pylist())),
            "test_expired": int(np.sum(y_exp_tst)),
            "test_rem_los_p90_extremes": int(np.sum(y_los_ext_tst)),
            "u90_rem_days_probe": u90,
        },
        "rem_los_p90": {
            **_summarize_target(per_seed_los_det, los_delta_rows, last_scores_los, y_los_ext_tst),
            "supervised": {
                k: {"auc_mean": float(mean(v)), "auc_sd": float(stdev(v)) if len(v) > 1 else 0.0}
                for k, v in sup_los_rows.items()
            },
        },
        "icu_mortality": {
            **_summarize_target(per_seed_exp_det, exp_delta_rows, last_scores_exp, y_exp_tst),
            "supervised": {
                k: {"auc_mean": float(mean(v)), "auc_sd": float(stdev(v)) if len(v) > 1 else 0.0}
                for k, v in sup_exp_rows.items()
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/public_benchmarks"))
    parser.add_argument("--output", type=Path, default=Path("docs/benchmarks/public-anomaly-benchmark.json"))
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--bootstrap-draws", type=int, default=500)
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    t0 = time.perf_counter()
    smd = audit_smd_benchmark(args.cache_dir)
    eicu = audit_eicu_demo(args.cache_dir, seeds=seeds, n_boot=args.bootstrap_draws)
    elapsed = time.perf_counter() - t0

    payload = {
        "seeds": list(seeds),
        "bootstrap_draws": int(args.bootstrap_draws),
        "runtime_seconds": float(elapsed),
        "smd": smd,
        "eicu_demo": eicu,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"Wrote public benchmark JSON to {args.output} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
