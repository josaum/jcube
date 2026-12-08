"""Multidimensional Taleb SCFT fat-tail audit, POT-JEPA prediction, and EVT anomaly detection."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from numpy.typing import NDArray
from torch import Tensor

from event_jepa_cube.arrow_bridge import (
    arrow_array_to_numpy,
    encode_string_list_arrow,
    list_array_to_csr_torch,
    query_arrow,
)
from event_jepa_cube.hyper_encoder import (
    CompiledSchema,
    HyperPlatonicEncoder,
    TemporalJEPAPredictor,
    hyper_platonic_loss,
)
from event_jepa_cube.tail_analytics import (
    evt_calibrate_scores,
    fit_conditional_gpd_head,
    fit_evt_ensemble,
    fit_gpd_mle,
    multivariate_angular_archetypes,
    residualize_against_covariate,
    rolling_evt_calibrate_scores,
    spherical_knn_anomaly_scores,
    tail_profile,
    upper_tail_dependence_matrix,
)
from examples.hyper_platonic_hospital import (
    BATCH_SIZE,
    E5_DIM,
    EPOCHS,
    LATENT_DIM,
    LEARNING_RATE,
    MAX_SCHEMA_TOKENS,
    WEIGHT_DECAY,
    arrow_view_to_padded_tensors,
    embed_code_cards,
    fit_zca,
    load_code_descriptions,
    load_dual_view_arrow,
)
from examples.platonic_hospital_jepa import (
    LANDMARK_DAYS,
    MAX_LEN,
    MAX_STAY_DAYS,
    SOURCE,
    VIEW_A_SOURCES,
    VIEW_B_SOURCES,
    fit_logistic_head,
    roc_auc,
)
from examples.platonic_views import FloatArray, fit_rotation

PETRO_SOURCE = "GHO-PETROBRAS"
SEED = 42


def _arrow_stream_cte(
    sources: tuple[tuple[str, str, str, str, str, str], ...],
    prefix: str,
) -> str:
    parts = []
    for family, table, row_id, code, occurred, updated in sources:
        available = f"greatest(e.{occurred}, e.dh_cadastro, e.{updated})"
        token = f"trim(e.{code}::VARCHAR)"
        parts.append(
            f"""
            SELECT c.id_cd_internacao, '{family}' AS family, e.{row_id} AS obs,
                   '{family}:' || {token} AS token,
                   least(72.0, greatest(0.0, extract('epoch' FROM ({available} - c.admitted)) / 3600.0)) AS hours
            FROM cohort c JOIN agg_tb_{table} e USING (id_cd_internacao)
            WHERE e.source_db = $source AND e.{row_id} > 0
              AND regexp_full_match({token}, '[A-Za-z0-9._/-]{{1,24}}')
              AND e.{occurred} >= c.admitted AND e.dh_cadastro IS NOT NULL
              AND {available} < c.admitted + INTERVAL '{LANDMARK_DAYS} days'
            """
        )
    union_sql = " UNION ALL ".join(parts)
    return f"""
        {prefix}_raw AS ({union_sql}),
        {prefix}_unique AS (
            SELECT * FROM {prefix}_raw QUALIFY count(*) OVER (PARTITION BY id_cd_internacao, family, obs) = 1
        ),
        {prefix}_dedup AS (
            SELECT DISTINCT id_cd_internacao, hours, token FROM {prefix}_unique
        ),
        {prefix}_agg AS (
            SELECT id_cd_internacao,
                   list(hours::FLOAT4 ORDER BY hours, token) AS hours,
                   list(token ORDER BY hours, token) AS tokens
            FROM {prefix}_dedup
            GROUP BY id_cd_internacao
            HAVING count(DISTINCT hours) >= 2
        )
    """


def audit_extremistan_map(db_path: Path) -> dict[str, object]:
    """Profile LOS and Billing fat tails across top hospital sources using Arrow zero-copy."""
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        los_tbl = query_arrow(
            con,
            """
            SELECT source_db,
                   datediff('day', dh_admissao_hosp::DATE, dh_finalizacao::DATE)::FLOAT8 AS los
            FROM agg_tb_capta_internacao_cain
            WHERE in_situacao = 2
              AND dh_admissao_hosp BETWEEN DATE '2000-01-01' AND DATE '2026-03-13'
              AND dh_finalizacao > dh_admissao_hosp
              AND dh_finalizacao <= dh_admissao_hosp + INTERVAL '1000 days'
            """,
        )
        bill_tbl = query_arrow(
            con,
            """
            SELECT source_db, vl_total::FLOAT8 AS vl_total
            FROM agg_tb_fatura_fatu
            WHERE vl_total > 0 AND vl_total < 1e9
            """,
        )

    def _by_source(tbl: pa.Table, col: str, min_n: int = 500, limit: int = 15) -> list[dict[str, object]]:
        sources = tbl["source_db"].to_pylist()
        vals = arrow_array_to_numpy(tbl[col])
        buckets: dict[str, list[int]] = {}
        for idx, src in enumerate(sources):
            buckets.setdefault(str(src), []).append(idx)
        rows: list[dict[str, object]] = []
        for src, idxs in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            if len(idxs) < min_n:
                continue
            sub = vals[np.array(idxs, dtype=np.int64)]
            prof = tail_profile(sub, seed=SEED)
            h95 = next((h for h in prof.hill_estimates if abs(h.quantile - 0.95) < 1e-6), prof.hill_estimates[-1])
            h99 = next((h for h in prof.hill_estimates if abs(h.quantile - 0.99) < 1e-6), prof.hill_estimates[-1])
            rows.append(
                {
                    "source_db": src,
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
                    "r2": prof.max_to_sum[2],
                    "r4": prof.max_to_sum[4],
                    "pareto_shadow_tail_mean_p99": h99.shadow_tail_mean,
                    "emp_tail_mean_p99": h99.empirical_tail_mean,
                    "regime": prof.regime,
                }
            )
            if len(rows) >= limit:
                break
        rows.sort(key=lambda r: float(r["hill_alpha_p95"]))  # type: ignore[arg-type]
        return rows

    return {
        "los_by_source": _by_source(los_tbl, "los", min_n=500, limit=15),
        "billing_by_source": _by_source(bill_tbl, "vl_total", min_n=500, limit=12),
    }


def audit_petrobras_multivariate(db_path: Path) -> dict[str, object]:
    """Compute 6D upper-tail dependence and angular Black Swan archetypes on GHO-PETROBRAS."""
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        tbl = query_arrow(
            con,
            """
            WITH adm AS (
                SELECT id_cd_internacao,
                       datediff('day', min(dh_admissao_hosp)::DATE, min(dh_finalizacao)::DATE)::FLOAT8 AS los
                FROM agg_tb_capta_internacao_cain
                WHERE source_db = $s AND in_situacao = 2
                  AND dh_admissao_hosp BETWEEN DATE '2000-01-01' AND DATE '2026-03-13'
                  AND dh_finalizacao > dh_admissao_hosp
                  AND dh_finalizacao <= dh_admissao_hosp + INTERVAL '1000 days'
                GROUP BY 1
            ), fatu AS (
                SELECT id_cd_internacao,
                       sum(coalesce(vl_total, 0))::FLOAT8 AS vl_total,
                       sum(coalesce(vl_mat, 0))::FLOAT8 AS vl_mat,
                       sum(coalesce(vl_med, 0))::FLOAT8 AS vl_med,
                       sum(coalesce(vl_eqp, 0))::FLOAT8 AS vl_eqp,
                       sum(coalesce(vl_lei, 0))::FLOAT8 AS vl_lei,
                       max(CASE WHEN fl_glosa = 'S' THEN 1.0 ELSE 0.0 END)::FLOAT8 AS has_glosa
                FROM agg_tb_fatura_fatu
                WHERE source_db = $s AND id_cd_internacao IS NOT NULL
                GROUP BY 1
            )
            SELECT a.los, f.vl_total, f.vl_mat, f.vl_med, f.vl_eqp, f.vl_lei, f.has_glosa
            FROM adm a JOIN fatu f USING (id_cd_internacao)
            WHERE f.vl_total > 0 AND f.vl_total < 1e9
            """,
            params={"s": PETRO_SOURCE},
        )

    names_6d = ["los", "vl_total", "vl_mat", "vl_med", "vl_eqp", "vl_lei"]
    mat_6d = np.column_stack([arrow_array_to_numpy(tbl[c]) for c in names_6d])
    glosa = arrow_array_to_numpy(tbl["has_glosa"])

    dep_95 = upper_tail_dependence_matrix(mat_6d, names_6d, quantile=0.95)
    dep_99 = upper_tail_dependence_matrix(mat_6d, names_6d, quantile=0.99)

    names_5d = ["los", "vl_mat", "vl_med", "vl_eqp", "vl_lei"]
    mat_5d = np.column_stack([arrow_array_to_numpy(tbl[c]) for c in names_5d])
    arch_res = multivariate_angular_archetypes(mat_5d, names_5d, quantile=0.95, n_archetypes=4, seed=SEED)

    # Compute cluster-level billing and glosa enrichment on the exact extreme subset
    scales_list: list[float] = []
    for j in range(mat_5d.shape[1]):
        pos = mat_5d[:, j][mat_5d[:, j] > 0.0]
        scales_list.append(max(float(np.median(pos)), 1e-6) if pos.size > 0 else 1.0)
    scales = np.array(scales_list, dtype=np.float64)
    radii = (np.maximum(mat_5d, 0.0) / scales[None, :]).sum(axis=1)
    ext_mask = radii > arch_res.radial_threshold
    ext_angles = (np.maximum(mat_5d[ext_mask], 0.0) / scales[None, :]) / radii[ext_mask, None]
    ext_bill = mat_6d[ext_mask, 1]
    ext_glosa = glosa[ext_mask]

    centroid_mat = np.array([[a.simplex_weights[k] for k in names_5d] for a in arch_res.archetypes])
    assign = np.argmin(((ext_angles[:, None, :] - centroid_mat[None, :, :]) ** 2).sum(axis=-1), axis=1)

    archetype_rows: list[dict[str, object]] = []
    total_ext_bill = float(ext_bill.sum())
    total_all_bill = float(mat_6d[:, 1].sum())
    for idx, a in enumerate(arch_res.archetypes):
        m = assign == idx
        row = asdict(a)
        row["mean_vl_total"] = float(ext_bill[m].mean()) if m.any() else 0.0
        row["share_of_total_billing"] = float(ext_bill[m].sum() / max(total_all_bill, 1e-9))
        row["share_of_extreme_billing"] = float(ext_bill[m].sum() / max(total_ext_bill, 1e-9))
        row["glosa_rate"] = float(ext_glosa[m].mean()) if m.any() else 0.0
        archetype_rows.append(row)

    return {
        "n_joined_admissions": int(tbl.num_rows),
        "base_glosa_rate": float(glosa.mean()),
        "total_billing_sum": total_all_bill,
        "extreme_radial_threshold": arch_res.radial_threshold,
        "extreme_radial_hill_alpha": arch_res.radial_hill_alpha,
        "extreme_count": arch_res.extreme_count,
        "names_6d": names_6d,
        "upper_tail_dependence_p95": dep_95.upper_tail_dependence.tolist(),
        "upper_tail_dependence_p99": dep_99.upper_tail_dependence.tolist(),
        "spearman_correlation": dep_95.spearman_correlation.tolist(),
        "angular_archetypes": archetype_rows,
    }


def _load_petro_dual_view_arrow(db_path: Path) -> pa.Table:
    """Extract GHO-PETROBRAS dual-view admissions joined with billing vl_total and has_glosa directly as Arrow."""
    sql = f"""
        WITH cohort AS (
            SELECT id_cd_internacao,
                   min(id_cd_paciente) AS patient,
                   min(dh_admissao_hosp) AS admitted,
                   min(dh_finalizacao) AS finalized
            FROM agg_tb_capta_internacao_cain
            WHERE source_db = $source AND in_situacao = 2
              AND id_cd_paciente > 0 AND id_cd_internacao > 0
              AND dh_admissao_hosp BETWEEN DATE '2000-01-01' AND DATE '2026-03-13'
              AND dh_finalizacao > dh_admissao_hosp + INTERVAL '{LANDMARK_DAYS} days'
              AND dh_finalizacao <= dh_admissao_hosp + INTERVAL '{MAX_STAY_DAYS} days'
            GROUP BY id_cd_internacao
            HAVING count(DISTINCT dh_admissao_hosp) = 1
               AND count(DISTINCT id_cd_paciente) = 1
               AND count(DISTINCT dh_finalizacao::DATE) = 1
        ),
        fatu AS (
            SELECT id_cd_internacao,
                   sum(coalesce(vl_total, 0))::FLOAT8 AS vl_total,
                   max(CASE WHEN fl_glosa = 'S' THEN 1.0 ELSE 0.0 END)::FLOAT8 AS has_glosa
            FROM agg_tb_fatura_fatu
            WHERE source_db = $source AND id_cd_internacao IS NOT NULL
            GROUP BY 1
            HAVING sum(coalesce(vl_total, 0)) > 0 AND sum(coalesce(vl_total, 0)) < 1e9
        ),
        {_arrow_stream_cte(VIEW_A_SOURCES, "va")},
        {_arrow_stream_cte(VIEW_B_SOURCES, "vb")},
        selected AS (
            SELECT c.admitted::DATE AS admit_day,
                   c.id_cd_internacao,
                   datediff('day', (c.admitted + INTERVAL '{LANDMARK_DAYS} days')::DATE, c.finalized::DATE)::FLOAT8
                       AS rem_days,
                   f.vl_total,
                   f.has_glosa,
                   va.hours AS va_hours,
                   va.tokens AS va_tokens,
                   vb.hours AS vb_hours,
                   vb.tokens AS vb_tokens
            FROM cohort c
            JOIN fatu f USING (id_cd_internacao)
            JOIN va_agg va USING (id_cd_internacao)
            JOIN vb_agg vb USING (id_cd_internacao)
            QUALIFY row_number() OVER (PARTITION BY c.patient ORDER BY c.admitted, c.id_cd_internacao) = 1
        )
        SELECT admit_day, rem_days, vl_total, has_glosa, va_hours, va_tokens, vb_hours, vb_tokens
        FROM selected
        ORDER BY admit_day, id_cd_internacao
    """
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        return query_arrow(con, sql, params={"source": PETRO_SOURCE})


def _split_four_way_arrow(
    tbl: pa.Table,
    embargo_days: int = LANDMARK_DAYS,
) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table]:
    """Chronologically partition an Arrow admission table into disjoint 4-way splits with landmark embargo."""
    n = tbl.num_rows
    day_col = tbl["admit_day"]
    align_day = day_col[int(n * 0.55)].as_py()
    probe_day = day_col[int(n * 0.70)].as_py()
    test_day = day_col[int(n * 0.85)].as_py()
    embargo = timedelta(days=embargo_days)

    s_align_emb = pa.scalar(align_day - embargo, type=day_col.type)
    s_align = pa.scalar(align_day, type=day_col.type)
    s_probe_emb = pa.scalar(probe_day - embargo, type=day_col.type)
    s_probe = pa.scalar(probe_day, type=day_col.type)
    s_test = pa.scalar(test_day, type=day_col.type)

    enc_tbl = tbl.filter(pc.less(day_col, s_align_emb))
    aln_tbl = tbl.filter(pc.and_(pc.greater_equal(day_col, s_align), pc.less(day_col, s_probe_emb)))
    prb_tbl = tbl.filter(pc.and_(pc.greater_equal(day_col, s_probe), pc.less(day_col, s_test)))
    # Note: strictly preserve original split_four_way embargo between probe and test (`day + embargo < test_day`)
    s_test_emb = pa.scalar(test_day - embargo, type=day_col.type)
    prb_tbl = tbl.filter(pc.and_(pc.greater_equal(day_col, s_probe), pc.less(day_col, s_test_emb)))
    tst_tbl = tbl.filter(pc.greater_equal(day_col, s_test))
    return enc_tbl, aln_tbl, prb_tbl, tst_tbl


def _value_counts_arrow(list_col: pa.Array | pa.ChunkedArray) -> dict[str, int]:
    flat = list_col.combine_chunks().values
    vc = pc.value_counts(flat)
    vals = vc.field("values").to_pylist()
    cnts = vc.field("counts").to_pylist()
    return {str(v): int(c) for v, c in zip(vals, cnts, strict=True) if v is not None}


def _build_schema_tensors_arrow(
    enc_toks: pa.Array | pa.ChunkedArray,
    all_toks: pa.Array | pa.ChunkedArray,
    card_vectors: dict[str, Tensor],
    max_tokens: int = MAX_SCHEMA_TOKENS,
) -> tuple[dict[str, int], Tensor, Tensor]:
    """Build schema vocab, frozen LLM matrix (V, E5_DIM), and encoder-only log-freqs via Arrow C++."""
    enc_counts = _value_counts_arrow(enc_toks)
    all_counts = _value_counts_arrow(all_toks)
    ordered = sorted(
        all_counts.keys(),
        key=lambda tok: (-enc_counts.get(tok, 0), -all_counts[tok], tok),
    )[:max_tokens]
    vocab = {tok: idx for idx, tok in enumerate(ordered)}
    code_embs = torch.stack([card_vectors[tok] for tok in ordered], dim=0).float()
    log_freqs = torch.tensor([float(np.log1p(enc_counts.get(tok, 0))) for tok in ordered], dtype=torch.float32)
    return vocab, code_embs, log_freqs


def _build_bow_vocab_arrow(enc_toks: pa.Array | pa.ChunkedArray, max_tokens: int = 256) -> dict[str, int]:
    """Build capped top-K BoW vocabulary purely from Arrow value_counts."""
    counts = _value_counts_arrow(enc_toks)
    ordered = [tok for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_tokens]]
    vocab = {tok: idx for idx, tok in enumerate(ordered)}
    vocab["<UNK>"] = len(vocab)
    return vocab


def _raw_bow_arrow(
    token_lists: pa.Array | pa.ChunkedArray,
    hour_lists: pa.Array | pa.ChunkedArray,
    bow_vocab: dict[str, int],
) -> FloatArray:
    """Build log1p BoW + count + span features using Arrow C++ tokenization and CSR NumPy scatter."""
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
        first_h = hrs[offsets[:-1][has_span]]
        last_h = hrs[offsets[1:][has_span] - 1]
        feats[has_span, width + 1] = np.maximum(0.0, last_h - first_h) / 72.0
    return feats


def _train_single_arm_arrow(
    token_lists: pa.Array | pa.ChunkedArray,
    hour_lists: pa.Array | pa.ChunkedArray,
    vocab: dict[str, int],
    code_embs: Tensor,
    code_log_freqs: Tensor,
    seed: int,
) -> tuple[HyperPlatonicEncoder, CompiledSchema]:
    """Train one HyperPlatonicEncoder arm cleanly from zero-copy Arrow CSR tensors."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = HyperPlatonicEncoder(text_dim=E5_DIM, latent_dim=LATENT_DIM)
    predictor = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=64)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    pad_id = len(vocab)
    vocab_size = int(code_embs.shape[0])
    ft, fd, fs, fl = arrow_view_to_padded_tensors(token_lists, hour_lists, vocab, max_len=MAX_LEN)
    n, seq_len = ft.shape
    rel_h = torch.cumsum(fd, dim=1)
    col_idx = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    row_idx = torch.arange(n, dtype=torch.long)

    for _epoch in range(EPOCHS):
        encoder.train()
        predictor.train()
        u1 = torch.from_numpy(rng.random(n)).float()
        u2 = torch.from_numpy(rng.random(n)).float()
        pref_len = torch.where(fl >= 2, (u1 * (fl - 1).float()).floor().long() + 1, torch.ones_like(fl))
        rem_len = (fl - pref_len).clamp(min=1)
        fut_pos = torch.where(fl >= 2, pref_len + (u2 * rem_len.float()).floor().long(), torch.zeros_like(fl))
        fut_pos = fut_pos.clamp(max=seq_len - 1)

        keep_pref = col_idx < pref_len.unsqueeze(1)
        pt = torch.where(keep_pref, ft, torch.full_like(ft, pad_id))
        pd = torch.where(keep_pref, fd, torch.zeros_like(fd))
        pl = pref_len.clamp(min=1)
        last_pref = (pl - 1).clamp(min=0)
        last_full = (fl - 1).clamp(min=0)
        ps = (rel_h[row_idx, last_pref] - rel_h[:, 0]).clamp(min=0.0) / 72.0
        gaps = torch.log1p((rel_h[row_idx, last_full] - rel_h[row_idx, last_pref]).clamp(min=0.0))

        held_raw = ft[row_idx, fut_pos]
        held_idx = torch.where(held_raw < vocab_size, held_raw, torch.zeros_like(held_raw))

        perm = torch.from_numpy(rng.permutation(n))
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            if idx.numel() < 4:
                continue
            optimizer.zero_grad()
            schema = encoder.compile_schema(code_embs, code_log_freqs)
            zp, mem_p = encoder.encode_with_memory(pt[idx], pd[idx], ps[idx], pl[idx], schema, pad_id)
            zf = encoder(ft[idx], fd[idx], fs[idx], fl[idx], schema, pad_id)
            z_hat = predictor(zp, gaps[idx])
            h_tok = held_idx[idx]
            loss, _ = hyper_platonic_loss(
                z_hat,
                zf,
                torch.cat((zp, zf), dim=0),
                mem_state=mem_p,
                held_keys=schema.codebook.keys[h_tok],
                held_values=schema.codebook.values[h_tok],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 1.0)
            optimizer.step()

    encoder.eval()
    with torch.inference_mode():
        final_schema = encoder.compile_schema(code_embs, code_log_freqs)
    return encoder, final_schema


def _bootstrap_indices(n: int, n_boot: int = 500, seed: int = 777) -> NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int64)


def _bootstrap_auc_samples(
    y_bin: NDArray[np.int64],
    scores: FloatArray,
    boot_idx: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Exact tie-aware Mann-Whitney ROC-AUC across bootstrap resamples without per-draw sorting."""
    n_boot = int(boot_idx.shape[0])
    out = np.full(n_boot, np.nan, dtype=np.float64)
    if np.unique(y_bin).size < 2:
        return out
    _, inv = np.unique(scores, return_inverse=True)
    g = int(inv.max()) + 1
    y_f = y_bin.astype(np.float64)
    neg_f = 1.0 - y_f
    for b_i, idx in enumerate(boot_idx):
        inv_r = inv[idx]
        p = np.bincount(inv_r, weights=y_f[idx], minlength=g)
        q = np.bincount(inv_r, weights=neg_f[idx], minlength=g)
        tot_p = float(p.sum())
        tot_q = float(q.sum())
        if tot_p <= 0.0 or tot_q <= 0.0:
            continue
        cum_q_before = np.cumsum(q) - q
        out[b_i] = float(np.sum(p * (cum_q_before + 0.5 * q)) / (tot_p * tot_q))
    return out


def _bootstrap_auc_ci(
    y_bin: NDArray[np.int64],
    scores: FloatArray,
    boot_idx: NDArray[np.int64],
) -> list[float]:
    if np.unique(y_bin).size < 2:
        return [0.5, 0.5]
    pt = roc_auc(y_bin, scores)
    samples = _bootstrap_auc_samples(y_bin, scores, boot_idx)
    valid = samples[~np.isnan(samples)]
    if valid.size == 0:
        return [pt, pt]
    return [float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))]


def _bootstrap_auc_delta_ci(
    y_bin: NDArray[np.int64],
    scores_a: FloatArray,
    scores_b: FloatArray,
    boot_idx: NDArray[np.int64],
) -> dict[str, object]:
    """Compute paired-bootstrap ROC-AUC difference (A - B), 95% CI, and p(delta <= 0)."""
    if np.unique(y_bin).size < 2:
        return {"delta_auc": 0.0, "delta_auc_ci95": [0.0, 0.0], "p_le_zero": 1.0}
    pt = float(roc_auc(y_bin, scores_a) - roc_auc(y_bin, scores_b))
    s_a = _bootstrap_auc_samples(y_bin, scores_a, boot_idx)
    s_b = _bootstrap_auc_samples(y_bin, scores_b, boot_idx)
    valid = ~np.isnan(s_a) & ~np.isnan(s_b)
    if not np.any(valid):
        return {"delta_auc": pt, "delta_auc_ci95": [pt, pt], "p_le_zero": float(pt <= 0.0)}
    deltas = s_a[valid] - s_b[valid]
    return {
        "delta_auc": pt,
        "delta_auc_ci95": [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))],
        "p_le_zero": float(np.mean(deltas <= 0.0)),
    }


def _bootstrap_evt_lift_ci(
    ext_y: NDArray[np.float64],
    flagged: NDArray[np.bool_],
    boot_idx: NDArray[np.int64],
) -> list[float]:
    if not np.any(flagged):
        return [0.0, 0.0]
    ext_b = ext_y[boot_idx]
    flg_b = flagged[boot_idx]
    base_b = ext_b.mean(axis=1)
    cnt_b = flg_b.sum(axis=1)
    rate_b = np.where(cnt_b > 0, (ext_b * flg_b).sum(axis=1) / np.maximum(cnt_b, 1), 0.0)
    lifts = np.where(base_b > 1e-12, rate_b / np.maximum(base_b, 1e-12), 0.0)
    return [float(np.quantile(lifts, 0.025)), float(np.quantile(lifts, 0.975))]


def _bootstrap_mass_lift_ci(
    y_true: FloatArray,
    rank_score: FloatArray,
    frac: float,
    boot_idx: NDArray[np.int64],
) -> list[float]:
    n = int(y_true.size)
    k = max(1, int(frac * n))
    y_b = y_true[boot_idx]
    r_b = rank_score[boot_idx]
    top_idx = np.argpartition(-r_b, k - 1, axis=1)[:, :k]
    top_sum = np.take_along_axis(y_b, top_idx, axis=1).sum(axis=1)
    tot_sum = np.maximum(y_b.sum(axis=1), 1e-9)
    lifts = (top_sum / tot_sum) / frac
    return [float(np.quantile(lifts, 0.025)), float(np.quantile(lifts, 0.975))]


def _bootstrap_mean_ci(values: FloatArray, n_boot: int = 500, seed: int = 777) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1:
        v = float(arr[0])
        return [v, v]
    idx = _bootstrap_indices(int(arr.size), n_boot=n_boot, seed=seed)
    means = arr[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _mean_pool_e5_and_lengths_arrow(
    token_lists: pa.Array | pa.ChunkedArray,
    ordered_tokens: list[str],
    emb_matrix: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Compute admission lengths ``log1p(count)`` and L2-normalized mean-pooled E5 vectors."""
    n = len(token_lists)
    v = len(ordered_tokens)
    d = int(emb_matrix.shape[1])
    enc_ids = encode_string_list_arrow(token_lists, ordered_tokens, unknown_id=v)
    csr = list_array_to_csr_torch(enc_ids)
    offsets = csr.offsets.cpu().numpy().astype(np.int64)
    vals = csr.values.cpu().numpy().astype(np.int64)
    lens = offsets[1:] - offsets[:-1]
    row_ids = np.repeat(np.arange(n, dtype=np.int64), lens)

    pooled = np.zeros((n, d), dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    if vals.size > 0:
        valid = vals < v
        if np.any(valid):
            r_val = row_ids[valid]
            np.add.at(pooled, r_val, emb_matrix[vals[valid]])
            np.add.at(counts, r_val, 1.0)
    has_tok = counts > 0.0
    pooled[has_tok] /= counts[has_tok, None]
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    pooled[has_tok] /= np.maximum(norms[has_tok], 1e-12)
    return np.log1p(lens.astype(np.float64)), pooled


def _compute_trivial_zeroshot_baselines_arrow(
    cal_tbl: pa.Table,
    eval_tbl: pa.Table,
    vecs: dict[str, Tensor],
) -> tuple[dict[str, FloatArray], dict[str, FloatArray]]:
    """Build strictly unsupervised zero-shot raw-count & mean-pooled E5 baseline scores."""
    ordered = sorted(vecs.keys())
    emb_mat = torch.stack([vecs[t] for t in ordered], dim=0).cpu().numpy().astype(np.float64)

    la_cal, ea_cal = _mean_pool_e5_and_lengths_arrow(cal_tbl["va_tokens"], ordered, emb_mat)
    lb_cal, eb_cal = _mean_pool_e5_and_lengths_arrow(cal_tbl["vb_tokens"], ordered, emb_mat)
    la_eval, ea_eval = _mean_pool_e5_and_lengths_arrow(eval_tbl["va_tokens"], ordered, emb_mat)
    lb_eval, eb_eval = _mean_pool_e5_and_lengths_arrow(eval_tbl["vb_tokens"], ordered, emb_mat)

    knn_a_cal, knn_a_eval = spherical_knn_anomaly_scores(ea_cal, ea_eval, k=15)
    knn_b_cal, knn_b_eval = spherical_knn_anomaly_scores(eb_cal, eb_eval, k=15)

    cal_scores = {
        "baseline_raw_event_count": la_cal + lb_cal,
        "baseline_e5_mean_pool_knn": knn_a_cal + knn_b_cal,
        "baseline_e5_view_disagreement": 1.0 - np.sum(ea_cal * eb_cal, axis=1),
    }
    eval_scores = {
        "baseline_raw_event_count": la_eval + lb_eval,
        "baseline_e5_mean_pool_knn": knn_a_eval + knn_b_eval,
        "baseline_e5_view_disagreement": 1.0 - np.sum(ea_eval * eb_eval, axis=1),
    }
    return cal_scores, eval_scores


def _pinball(y_true: NDArray[np.float64], y_pred: NDArray[np.float64], tau: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))


def _score_tail_head(
    x_probe: FloatArray,
    y_probe: FloatArray,
    x_test: FloatArray,
    y_test: FloatArray,
    seed: int = SEED,
    boot_idx: NDArray[np.int64] | None = None,
) -> dict[str, object]:
    head = fit_conditional_gpd_head(x_probe, y_probe, threshold_quantile=0.90, epochs=120, seed=seed)
    preds = head.predict(x_test)
    u90 = head.threshold
    u95 = float(np.quantile(y_probe, 0.95))

    b_idx = boot_idx if boot_idx is not None else _bootstrap_indices(len(y_test))
    y_bin_90 = (y_test > u90).astype(np.int64)
    y_bin_95 = (y_test > u95).astype(np.int64)
    auc_90 = roc_auc(y_bin_90, preds["exceed_prob"])
    auc_95 = roc_auc(y_bin_95, preds["expected_tail_excess"])

    total_mass = float(np.sum(y_test))
    order = np.argsort(-preds["expected_tail_excess"])
    k5 = max(1, int(0.05 * len(y_test)))
    k1 = max(1, int(0.01 * len(y_test)))
    cap5 = float(np.sum(y_test[order[:k5]]) / max(total_mass, 1e-9))
    cap1 = float(np.sum(y_test[order[:k1]]) / max(total_mass, 1e-9))

    exc_mask = y_test > u90
    if np.any(exc_mask):
        exc = y_test[exc_mask] - u90
        sig = preds["sigma"][exc_mask]
        xi = preds["xi"][exc_mask]
        nll_vec = np.asarray(np.log(sig) + (1.0 + 1.0 / xi) * np.log1p(xi * exc / sig), dtype=np.float64)
        gpd_nll = float(np.mean(nll_vec))
        gpd_nll_ci = _bootstrap_mean_ci(nll_vec)
    else:
        gpd_nll = 0.0
        gpd_nll_ci = [0.0, 0.0]

    return {
        "u90": u90,
        "u95": u95,
        "exceed_p90_auc": auc_90,
        "exceed_p90_auc_ci95": _bootstrap_auc_ci(y_bin_90, preds["exceed_prob"], b_idx),
        "exceed_p95_auc": auc_95,
        "exceed_p95_auc_ci95": _bootstrap_auc_ci(y_bin_95, preds["expected_tail_excess"], b_idx),
        "top5pct_mass_capture": cap5,
        "top5pct_lift": cap5 / 0.05,
        "top5pct_lift_ci95": _bootstrap_mass_lift_ci(y_test, preds["expected_tail_excess"], 0.05, b_idx),
        "top1pct_mass_capture": cap1,
        "top1pct_lift": cap1 / 0.01,
        "top1pct_lift_ci95": _bootstrap_mass_lift_ci(y_test, preds["expected_tail_excess"], 0.01, b_idx),
        "gpd_nll": gpd_nll,
        "gpd_nll_ci95": gpd_nll_ci,
        "pinball_q50": _pinball(y_test, preds["q50"], 0.50),
        "pinball_q90": _pinball(y_test, preds["q90"], 0.90),
        "pinball_q99": _pinball(y_test, preds["q99"], 0.99),
    }


_LGBM_WORKER_SCRIPT = """
import sys
import numpy as np
import lightgbm as lgb

mode, seed_s, in_path, out_path = sys.argv[1:5]
seed = int(seed_s)
data = np.load(in_path)
x_probe = data["x_probe"]
y_probe = data["y_probe"]
x_test = data["x_test"]

base_params = {
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 25,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "seed": seed,
    "n_jobs": -1,
    "verbosity": -1,
}

if mode == "binary":
    ds = lgb.Dataset(x_probe, label=y_probe, free_raw_data=True)
    booster = lgb.train({**base_params, "objective": "binary"}, ds, num_boost_round=150)
    probs = np.asarray(booster.predict(x_test), dtype=np.float64)
    np.savez(out_path, probs=probs)
elif mode == "tail":
    u90 = float(data["u90"][0])
    u95 = float(data["u95"][0])
    y_prb_90 = (y_probe > u90).astype(np.int64)
    y_prb_95 = (y_probe > u95).astype(np.int64)

    if np.unique(y_prb_90).size >= 2:
        ds90 = lgb.Dataset(x_probe, label=y_prb_90, free_raw_data=True)
        b90 = lgb.train({**base_params, "objective": "binary"}, ds90, num_boost_round=150)
        p90 = np.asarray(b90.predict(x_test), dtype=np.float64)
    else:
        p90 = np.zeros(len(x_test), dtype=np.float64)

    if np.unique(y_prb_95).size >= 2:
        ds95 = lgb.Dataset(x_probe, label=y_prb_95, free_raw_data=True)
        b95 = lgb.train({**base_params, "objective": "binary"}, ds95, num_boost_round=150)
        p95 = np.asarray(b95.predict(x_test), dtype=np.float64)
    else:
        p95 = np.zeros(len(x_test), dtype=np.float64)

    ds_q = lgb.Dataset(x_probe, label=y_probe, free_raw_data=False)
    qs = {}
    for alpha in (0.50, 0.90, 0.99):
        bq = lgb.train({**base_params, "objective": "quantile", "alpha": alpha}, ds_q, num_boost_round=150)
        qs[alpha] = np.asarray(bq.predict(x_test), dtype=np.float64)
    np.savez(out_path, p90=p90, p95=p95, q50=qs[0.50], q90=qs[0.90], q99=qs[0.99])
else:
    raise ValueError(f"Unsupported mode: {mode}")
"""


def _run_lgbm_worker(arrays: dict[str, NDArray[Any]], mode: str, seed: int) -> dict[str, NDArray[np.float64]] | None:
    """Run LightGBM training/inference in a torch-free child process to avoid OpenMP runtime clashes."""
    if importlib.util.find_spec("lightgbm") is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.npz"
        out_path = Path(tmp) / "out.npz"
        np.savez(in_path, **arrays)
        subprocess.run(
            [sys.executable, "-c", _LGBM_WORKER_SCRIPT, mode, str(seed), str(in_path), str(out_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        with np.load(out_path) as out:
            return {k: np.asarray(out[k], dtype=np.float64) for k in out.files}


def _score_lgbm_binary_auc(
    x_probe: FloatArray,
    y_probe: NDArray[np.int64],
    x_test: FloatArray,
    y_test: NDArray[np.int64],
    seed: int = SEED,
    boot_idx: NDArray[np.int64] | None = None,
) -> tuple[float, list[float]] | None:
    """Fit a regularized LightGBM binary booster in a subprocess and return held-out ROC-AUC + 95% CI."""
    if np.unique(y_probe).size < 2 or np.unique(y_test).size < 2:
        return 0.5, [0.5, 0.5]
    out = _run_lgbm_worker({"x_probe": x_probe, "y_probe": y_probe, "x_test": x_test}, mode="binary", seed=seed)
    if out is None:
        return None
    b_idx = boot_idx if boot_idx is not None else _bootstrap_indices(len(y_test))
    return roc_auc(y_test, out["probs"]), _bootstrap_auc_ci(y_test, out["probs"], b_idx)


def _score_lgbm_tail_baseline(
    x_probe: FloatArray,
    y_probe: FloatArray,
    x_test: FloatArray,
    y_test: FloatArray,
    seed: int = SEED,
    boot_idx: NDArray[np.int64] | None = None,
) -> dict[str, object] | None:
    """Evaluate regularized LightGBM exceedance classifiers and quantile regressors in a subprocess."""
    u90 = float(np.quantile(y_probe, 0.90))
    u95 = float(np.quantile(y_probe, 0.95))
    out = _run_lgbm_worker(
        {
            "x_probe": x_probe,
            "y_probe": y_probe,
            "x_test": x_test,
            "u90": np.array([u90], dtype=np.float64),
            "u95": np.array([u95], dtype=np.float64),
        },
        mode="tail",
        seed=seed,
    )
    if out is None:
        return None

    b_idx = boot_idx if boot_idx is not None else _bootstrap_indices(len(y_test))
    y_tst_90 = (y_test > u90).astype(np.int64)
    y_tst_95 = (y_test > u95).astype(np.int64)
    p90 = out["p90"]
    p95 = out["p95"]
    auc_90 = roc_auc(y_tst_90, p90) if np.unique(y_tst_90).size >= 2 else 0.5
    auc_95 = roc_auc(y_tst_95, p95) if np.unique(y_tst_95).size >= 2 else 0.5

    total_mass = float(np.sum(y_test))
    order = np.argsort(-p95)
    k5 = max(1, int(0.05 * len(y_test)))
    k1 = max(1, int(0.01 * len(y_test)))
    cap5 = float(np.sum(y_test[order[:k5]]) / max(total_mass, 1e-9))
    cap1 = float(np.sum(y_test[order[:k1]]) / max(total_mass, 1e-9))

    q50 = out["q50"]
    q90 = np.maximum(out["q90"], q50)
    q99 = np.maximum(out["q99"], q90)

    return {
        "u90": u90,
        "u95": u95,
        "exceed_p90_auc": auc_90,
        "exceed_p90_auc_ci95": _bootstrap_auc_ci(y_tst_90, p90, b_idx),
        "exceed_p95_auc": auc_95,
        "exceed_p95_auc_ci95": _bootstrap_auc_ci(y_tst_95, p95, b_idx),
        "top5pct_mass_capture": cap5,
        "top5pct_lift": cap5 / 0.05,
        "top5pct_lift_ci95": _bootstrap_mass_lift_ci(y_test, p95, 0.05, b_idx),
        "top1pct_mass_capture": cap1,
        "top1pct_lift": cap1 / 0.01,
        "top1pct_lift_ci95": _bootstrap_mass_lift_ci(y_test, p95, 0.01, b_idx),
        "gpd_nll": None,
        "pinball_q50": _pinball(y_test, q50, 0.50),
        "pinball_q90": _pinball(y_test, q90, 0.90),
        "pinball_q99": _pinball(y_test, q99, 0.99),
    }


def _unconditional_tail_baseline(y_probe: FloatArray, y_test: FloatArray) -> dict[str, object]:
    u90 = float(np.quantile(y_probe, 0.90))
    exc_p = y_probe[y_probe > u90] - u90
    fit = fit_gpd_mle(exc_p, threshold=u90, tail_fraction=0.10)
    exc_mask = y_test > u90
    if np.any(exc_mask):
        exc_t = y_test[exc_mask] - u90
        nll_vec = np.asarray(
            np.log(fit.sigma) + (1.0 + 1.0 / fit.xi) * np.log1p(fit.xi * exc_t / fit.sigma),
            dtype=np.float64,
        )
        gpd_nll = float(np.mean(nll_vec))
        gpd_nll_ci = _bootstrap_mean_ci(nll_vec)
    else:
        gpd_nll = 0.0
        gpd_nll_ci = [0.0, 0.0]
    q50 = float(np.quantile(y_probe, 0.50))
    q90 = float(np.quantile(y_probe, 0.90))
    q99 = float(np.quantile(y_probe, 0.99))
    return {
        "u90": u90,
        "gpd_nll": gpd_nll,
        "gpd_nll_ci95": gpd_nll_ci,
        "pinball_q50": _pinball(y_test, np.full_like(y_test, q50), 0.50),
        "pinball_q90": _pinball(y_test, np.full_like(y_test, q90), 0.90),
        "pinball_q99": _pinball(y_test, np.full_like(y_test, q99), 0.99),
    }


@dataclass(slots=True)
class _TrainedDualEncoder:
    source: str
    enc_a: HyperPlatonicEncoder
    enc_b: HyperPlatonicEncoder
    mu_a: FloatArray
    zca_a: FloatArray
    mu_b: FloatArray
    zca_b: FloatArray
    rot: FloatArray
    routed_weights: dict[str, float]
    volume_augmented_weights: dict[str, float]


def _score_evt_enrichment(
    detectors: list[tuple[str, Any, FloatArray]],
    ext_y_eval: NDArray[np.float64],
    g_eval: FloatArray | None = None,
    boot_idx: NDArray[np.int64] | None = None,
) -> list[dict[str, object]]:
    """Summarize p0.05/p0.01 exceedance enrichment, ROC-AUC, and 95% bootstrap CIs for EVT detectors."""
    base_ext_rate = float(ext_y_eval.mean())
    base_glosa = float(g_eval.mean()) if g_eval is not None else None
    ext_bin = ext_y_eval.astype(np.int64)
    has_both_classes = np.unique(ext_bin).size >= 2
    b_idx = boot_idx if boot_idx is not None else _bootstrap_indices(len(ext_y_eval))

    rows: list[dict[str, object]] = []
    for name, res, raw_eval_score in detectors:
        row: dict[str, object] = {
            "detector": name,
            "gpd_xi": res.xi,
            "gpd_sigma": res.sigma,
            "base_extreme_rate_p95": base_ext_rate,
            "extreme_auc_p95": roc_auc(ext_bin, raw_eval_score) if has_both_classes else 0.5,
            "extreme_auc_p95_ci95": _bootstrap_auc_ci(ext_bin, raw_eval_score, b_idx),
        }
        for p_cut in (0.05, 0.01):
            mask = res.exceedance_probs <= p_cut
            n_flagged = int(mask.sum())
            rate = float(ext_y_eval[mask].mean()) if n_flagged > 0 else 0.0
            row[f"n_flagged_p{p_cut}"] = n_flagged
            row[f"extreme_rate_p{p_cut}"] = rate
            row[f"extreme_lift_p{p_cut}"] = rate / max(base_ext_rate, 1e-9)
            row[f"extreme_lift_p{p_cut}_ci95"] = _bootstrap_evt_lift_ci(ext_y_eval, mask, b_idx)
            if g_eval is not None:
                gr = float(g_eval[mask].mean()) if n_flagged > 0 else 0.0
                row[f"glosa_rate_p{p_cut}"] = gr
                row[f"glosa_lift_p{p_cut}"] = gr / max(base_glosa or 1.0, 1e-9)
        rows.append(row)
    return rows


def _run_pot_jepa_with_state(
    db_path: Path,
    source: str,
    tbl: pa.Table,
    target_col: str = "rem_days",
    *,
    seed: int = SEED,
    precomputed_vecs: dict[str, Tensor] | None = None,
) -> tuple[dict[str, object], _TrainedDualEncoder]:
    """Train HP-JEPA on Arrow tables, encode via encode_arrow, fit POT-JEPA tails, and score EVT anomalies."""
    print(
        f"Running Arrow-first POT-JEPA & EVT audit on {source} (n={tbl.num_rows}, target={target_col}, seed={seed})...",
        file=sys.stderr,
        flush=True,
    )
    enc_tbl, aln_tbl, prb_tbl, tst_tbl = _split_four_way_arrow(tbl)

    if precomputed_vecs is None:
        va_flat = tbl["va_tokens"].combine_chunks().values
        vb_flat = tbl["vb_tokens"].combine_chunks().values
        uniq_toks = [str(t) for t in pc.unique(pa.chunked_array([va_flat, vb_flat])).to_pylist() if t is not None]
        cards, _ = load_code_descriptions(db_path, source, uniq_toks)
        vecs, _ = embed_code_cards(cards)
    else:
        vecs = precomputed_vecs

    vocab_a, embs_a, freqs_a = _build_schema_tensors_arrow(enc_tbl["va_tokens"], tbl["va_tokens"], vecs)
    vocab_b, embs_b, freqs_b = _build_schema_tensors_arrow(enc_tbl["vb_tokens"], tbl["vb_tokens"], vecs)

    enc_a, sch_a = _train_single_arm_arrow(enc_tbl["va_tokens"], enc_tbl["va_hours"], vocab_a, embs_a, freqs_a, seed)
    enc_b, sch_b = _train_single_arm_arrow(
        enc_tbl["vb_tokens"], enc_tbl["vb_hours"], vocab_b, embs_b, freqs_b, seed + 1000
    )

    # Zero-copy Arrow encoding emitting embeddings, Angular-Radial (directions, radial_energy), & fast-weight surprise
    res_a_enc = enc_a.encode_arrow(enc_tbl["va_tokens"], enc_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
    res_b_enc = enc_b.encode_arrow(enc_tbl["vb_tokens"], enc_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)
    res_a_aln = enc_a.encode_arrow(aln_tbl["va_tokens"], aln_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
    res_b_aln = enc_b.encode_arrow(aln_tbl["vb_tokens"], aln_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)
    res_a_prb = enc_a.encode_arrow(prb_tbl["va_tokens"], prb_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
    res_b_prb = enc_b.encode_arrow(prb_tbl["vb_tokens"], prb_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)
    res_a_tst = enc_a.encode_arrow(tst_tbl["va_tokens"], tst_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
    res_b_tst = enc_b.encode_arrow(tst_tbl["vb_tokens"], tst_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)

    za_enc = res_a_enc.embeddings.numpy().astype(np.float64)
    zb_enc = res_b_enc.embeddings.numpy().astype(np.float64)
    za_aln = res_a_aln.embeddings.numpy().astype(np.float64)
    zb_aln = res_b_aln.embeddings.numpy().astype(np.float64)
    za_prb = res_a_prb.embeddings.numpy().astype(np.float64)
    zb_prb = res_b_prb.embeddings.numpy().astype(np.float64)
    za_tst = res_a_tst.embeddings.numpy().astype(np.float64)
    zb_tst = res_b_tst.embeddings.numpy().astype(np.float64)

    mu_a, zca_a = fit_zca(za_enc)
    mu_b, zca_b = fit_zca(zb_enc)
    rot = fit_rotation((zb_aln - mu_b) @ zca_b, (za_aln - mu_a) @ zca_a)

    def cross_disagree(za: FloatArray, zb: FloatArray) -> NDArray[np.float64]:
        za_w = (za - mu_a) @ zca_a
        zb_w = ((zb - mu_b) @ zca_b) @ rot
        return np.asarray(np.linalg.norm(za_w - zb_w, axis=1), dtype=np.float64)

    disagree_prb = cross_disagree(za_prb, zb_prb)
    disagree_tst = cross_disagree(za_tst, zb_tst)

    dir_a_enc = res_a_enc.directions.numpy().astype(np.float64)
    dir_b_enc = res_b_enc.directions.numpy().astype(np.float64)
    dir_a_prb = res_a_prb.directions.numpy().astype(np.float64)
    dir_b_prb = res_b_prb.directions.numpy().astype(np.float64)
    dir_a_tst = res_a_tst.directions.numpy().astype(np.float64)
    dir_b_tst = res_b_tst.directions.numpy().astype(np.float64)

    rad_a_prb = res_a_prb.radial_energy.numpy().astype(np.float64)
    rad_b_prb = res_b_prb.radial_energy.numpy().astype(np.float64)
    rad_a_tst = res_a_tst.radial_energy.numpy().astype(np.float64)
    rad_b_tst = res_b_tst.radial_energy.numpy().astype(np.float64)

    surp_a_prb = res_a_prb.max_surprise.numpy().astype(np.float64)
    surp_b_prb = res_b_prb.max_surprise.numpy().astype(np.float64)
    surp_a_tst = res_a_tst.max_surprise.numpy().astype(np.float64)
    surp_b_tst = res_b_tst.max_surprise.numpy().astype(np.float64)

    _, knn_a_prb = spherical_knn_anomaly_scores(dir_a_enc, dir_a_prb, k=15)
    _, knn_b_prb = spherical_knn_anomaly_scores(dir_b_enc, dir_b_prb, k=15)
    _, knn_a_tst = spherical_knn_anomaly_scores(dir_a_enc, dir_a_tst, k=15)
    _, knn_b_tst = spherical_knn_anomaly_scores(dir_b_enc, dir_b_tst, k=15)

    tot_surp_prb = surp_a_prb + surp_b_prb
    tot_surp_tst = surp_a_tst + surp_b_tst
    tot_rad_prb = np.log1p(rad_a_prb) + np.log1p(rad_b_prb)
    tot_rad_tst = np.log1p(rad_a_tst) + np.log1p(rad_b_tst)
    tot_knn_prb = knn_a_prb + knn_b_prb
    tot_knn_tst = knn_a_tst + knn_b_tst

    # 5 EVT-calibrated anomaly detectors calibrated on probe -> evaluated on held-out test
    evt_disagree = evt_calibrate_scores(disagree_prb, disagree_tst, threshold_quantile=0.95)
    evt_surprise = evt_calibrate_scores(tot_surp_prb, tot_surp_tst, threshold_quantile=0.95)
    evt_radial = evt_calibrate_scores(tot_rad_prb, tot_rad_tst, threshold_quantile=0.95)
    evt_knn = evt_calibrate_scores(tot_knn_prb, tot_knn_tst, threshold_quantile=0.95)

    comb_prb_bits = (
        evt_calibrate_scores(disagree_prb, disagree_prb, threshold_quantile=0.95).surprise_bits
        + evt_calibrate_scores(tot_surp_prb, tot_surp_prb, threshold_quantile=0.95).surprise_bits
        + evt_calibrate_scores(tot_rad_prb, tot_rad_prb, threshold_quantile=0.95).surprise_bits
        + evt_calibrate_scores(tot_knn_prb, tot_knn_prb, threshold_quantile=0.95).surprise_bits
    )
    comb_tst_bits = (
        evt_disagree.surprise_bits
        + evt_surprise.surprise_bits
        + evt_radial.surprise_bits
        + evt_knn.surprise_bits
    )
    evt_combined = evt_calibrate_scores(comb_prb_bits, comb_tst_bits, threshold_quantile=0.95)

    y_prb = arrow_array_to_numpy(prb_tbl[target_col])
    y_tst = arrow_array_to_numpy(tst_tbl[target_col])
    u95_probe = float(np.quantile(y_prb, 0.95))
    ext_y_prb = (y_prb > u95_probe).astype(np.float64)
    ext_y_tst = (y_tst > u95_probe).astype(np.float64)

    routed_ens = fit_evt_ensemble(
        {
            "cross_view_disagreement": disagree_prb,
            "fast_weight_surprise": tot_surp_prb,
            "radial_tail_energy": tot_rad_prb,
            "spherical_knn_density": tot_knn_prb,
        },
        {
            "cross_view_disagreement": disagree_tst,
            "fast_weight_surprise": tot_surp_tst,
            "radial_tail_energy": tot_rad_tst,
            "spherical_knn_density": tot_knn_tst,
        },
        y_train_extreme=ext_y_prb,
        threshold_quantile=0.95,
    )
    routed_tst_score = (
        routed_ens.weights["cross_view_disagreement"] * evt_disagree.surprise_bits
        + routed_ens.weights["fast_weight_surprise"] * evt_surprise.surprise_bits
        + routed_ens.weights["radial_tail_energy"] * evt_radial.surprise_bits
        + routed_ens.weights["spherical_knn_density"] * evt_knn.surprise_bits
    )

    has_glosa = "has_glosa" in tst_tbl.schema.names
    g_tst = arrow_array_to_numpy(tst_tbl["has_glosa"]) if has_glosa else None
    tst_boot = _bootstrap_indices(len(y_tst))

    base_prb, base_tst = _compute_trivial_zeroshot_baselines_arrow(prb_tbl, tst_tbl, vecs)
    cov_prb = base_prb["baseline_raw_event_count"]
    cov_tst = base_tst["baseline_raw_event_count"]
    res_dis_prb, res_dis_tst = residualize_against_covariate(disagree_prb, cov_prb, disagree_tst, cov_tst)
    res_surp_prb, res_surp_tst = residualize_against_covariate(tot_surp_prb, cov_prb, tot_surp_tst, cov_tst)
    res_rad_prb, res_rad_tst = residualize_against_covariate(tot_rad_prb, cov_prb, tot_rad_tst, cov_tst)
    res_knn_prb, res_knn_tst = residualize_against_covariate(tot_knn_prb, cov_prb, tot_knn_tst, cov_tst)

    evt_res_dis = evt_calibrate_scores(res_dis_prb, res_dis_tst, threshold_quantile=0.95)
    evt_res_surp = evt_calibrate_scores(res_surp_prb, res_surp_tst, threshold_quantile=0.95)
    evt_res_rad = evt_calibrate_scores(res_rad_prb, res_rad_tst, threshold_quantile=0.95)
    evt_res_knn = evt_calibrate_scores(res_knn_prb, res_knn_tst, threshold_quantile=0.95)

    vol_aug_ens = fit_evt_ensemble(
        {
            "baseline_raw_event_count": cov_prb,
            "resid_cross_view_disagreement": res_dis_prb,
            "resid_fast_weight_surprise": res_surp_prb,
            "resid_radial_tail_energy": res_rad_prb,
            "resid_spherical_knn_density": res_knn_prb,
        },
        {
            "baseline_raw_event_count": cov_tst,
            "resid_cross_view_disagreement": res_dis_tst,
            "resid_fast_weight_surprise": res_surp_tst,
            "resid_radial_tail_energy": res_rad_tst,
            "resid_spherical_knn_density": res_knn_tst,
        },
        y_train_extreme=ext_y_prb,
        threshold_quantile=0.95,
    )
    evt_cnt = evt_calibrate_scores(cov_prb, cov_tst, threshold_quantile=0.95)
    vol_aug_tst_score = (
        vol_aug_ens.weights["baseline_raw_event_count"] * evt_cnt.surprise_bits
        + vol_aug_ens.weights["resid_cross_view_disagreement"] * evt_res_dis.surprise_bits
        + vol_aug_ens.weights["resid_fast_weight_surprise"] * evt_res_surp.surprise_bits
        + vol_aug_ens.weights["resid_radial_tail_energy"] * evt_res_rad.surprise_bits
        + vol_aug_ens.weights["resid_spherical_knn_density"] * evt_res_knn.surprise_bits
    )
    inc_vs_count = _bootstrap_auc_delta_ci(ext_y_tst.astype(np.int64), vol_aug_tst_score, cov_tst, tst_boot)

    within_detectors: list[tuple[str, Any, FloatArray]] = [
        ("cross_view_disagreement", evt_disagree, disagree_tst),
        ("fast_weight_surprise", evt_surprise, tot_surp_tst),
        ("radial_tail_energy", evt_radial, tot_rad_tst),
        ("spherical_knn_density", evt_knn, tot_knn_tst),
        ("combined_evt_bits", evt_combined, comb_tst_bits),
        ("routed_evt_ensemble", routed_ens.evt, routed_tst_score),
        ("resid_fast_weight_surprise", evt_res_surp, res_surp_tst),
        ("volume_augmented_evt_ensemble", vol_aug_ens.evt, vol_aug_tst_score),
        ("baseline_raw_event_count", evt_cnt, cov_tst),
    ]
    for bname in ("baseline_e5_mean_pool_knn", "baseline_e5_view_disagreement"):
        evt_b = evt_calibrate_scores(base_prb[bname], base_tst[bname], threshold_quantile=0.95)
        within_detectors.append((bname, evt_b, base_tst[bname]))

    anomaly_enrichment = _score_evt_enrichment(
        within_detectors,
        ext_y_tst,
        g_eval=g_tst,
        boot_idx=tst_boot,
    )

    # Joint latent x outcome upper-tail dependence on held-out test
    if "vl_total" in tst_tbl.schema.names:
        joint_cols = ["rem_days", "vl_total", "cross_view_disagreement", "fast_weight_surprise", "radial_energy"]
        joint_mat = np.column_stack(
            [
                arrow_array_to_numpy(tst_tbl["rem_days"]),
                arrow_array_to_numpy(tst_tbl["vl_total"]),
                disagree_tst,
                tot_surp_tst,
                rad_a_tst + rad_b_tst,
            ]
        )
    else:
        joint_cols = ["rem_days", "cross_view_disagreement", "fast_weight_surprise", "radial_energy"]
        joint_mat = np.column_stack(
            [
                arrow_array_to_numpy(tst_tbl["rem_days"]),
                disagree_tst,
                tot_surp_tst,
                rad_a_tst + rad_b_tst,
            ]
        )
    latent_dep_95 = upper_tail_dependence_matrix(joint_mat, joint_cols, quantile=0.95)

    # Angular-Radial + Surprise representation for POT-JEPA tail prediction vs Raw BoW vs Hybrid & LightGBM
    bow_va = _build_bow_vocab_arrow(enc_tbl["va_tokens"])
    bow_vb = _build_bow_vocab_arrow(enc_tbl["vb_tokens"])
    bow_prb = np.hstack(
        [
            _raw_bow_arrow(prb_tbl["va_tokens"], prb_tbl["va_hours"], bow_va),
            _raw_bow_arrow(prb_tbl["vb_tokens"], prb_tbl["vb_hours"], bow_vb),
        ]
    )
    bow_tst = np.hstack(
        [
            _raw_bow_arrow(tst_tbl["va_tokens"], tst_tbl["va_hours"], bow_va),
            _raw_bow_arrow(tst_tbl["vb_tokens"], tst_tbl["vb_hours"], bow_vb),
        ]
    )

    jepa_prb = np.column_stack(
        [dir_a_prb, dir_b_prb, np.log1p(rad_a_prb), np.log1p(rad_b_prb), surp_a_prb, surp_b_prb, disagree_prb]
    )
    jepa_tst = np.column_stack(
        [dir_a_tst, dir_b_tst, np.log1p(rad_a_tst), np.log1p(rad_b_tst), surp_a_tst, surp_b_tst, disagree_tst]
    )
    hyb_prb = np.hstack([jepa_prb, bow_prb])
    hyb_tst = np.hstack([jepa_tst, bow_tst])

    tail_models: dict[str, object] = {
        "unconditional_pareto": _unconditional_tail_baseline(y_prb, y_tst),
        "raw_bow": _score_tail_head(bow_prb, y_prb, bow_tst, y_tst, seed=seed, boot_idx=tst_boot),
        "hp_jepa": _score_tail_head(jepa_prb, y_prb, jepa_tst, y_tst, seed=seed, boot_idx=tst_boot),
        "hybrid_jepa_bow": _score_tail_head(hyb_prb, y_prb, hyb_tst, y_tst, seed=seed, boot_idx=tst_boot),
    }
    for mname, xp, xt in (
        ("lgbm_raw_bow", bow_prb, bow_tst),
        ("lgbm_hp_jepa", jepa_prb, jepa_tst),
        ("lgbm_hybrid_jepa_bow", hyb_prb, hyb_tst),
    ):
        lgbm_res = _score_lgbm_tail_baseline(xp, y_prb, xt, y_tst, seed=seed, boot_idx=tst_boot)
        if lgbm_res is not None:
            tail_models[mname] = lgbm_res

    glosa_models: dict[str, object] | None = None
    if has_glosa:
        g_prb = arrow_array_to_numpy(prb_tbl["has_glosa"]).astype(np.int64)
        g_bin_tst = arrow_array_to_numpy(tst_tbl["has_glosa"]).astype(np.int64)
        glosa_models = {}
        for mname, xp, xt in (
            ("raw_bow", bow_prb, bow_tst),
            ("hp_jepa", jepa_prb, jepa_tst),
            ("hybrid_jepa_bow", hyb_prb, hyb_tst),
        ):
            w, b = fit_logistic_head(xp, g_prb)
            lin_scores = xt @ w + b
            glosa_models[f"{mname}_auc"] = roc_auc(g_bin_tst, lin_scores)
            glosa_models[f"{mname}_auc_ci95"] = _bootstrap_auc_ci(g_bin_tst, lin_scores, tst_boot)
            lgbm_out = _score_lgbm_binary_auc(xp, g_prb, xt, g_bin_tst, seed=seed, boot_idx=tst_boot)
            if lgbm_out is not None:
                glosa_models[f"lgbm_{mname}_auc"] = lgbm_out[0]
                glosa_models[f"lgbm_{mname}_auc_ci95"] = lgbm_out[1]

    report: dict[str, object] = {
        "source": source,
        "target_name": target_col,
        "counts": {
            "total": tbl.num_rows,
            "encoder": enc_tbl.num_rows,
            "alignment": aln_tbl.num_rows,
            "probe": prb_tbl.num_rows,
            "test": tst_tbl.num_rows,
        },
        "target_tail_profile_test": {
            "median": float(np.median(y_tst)),
            "mean": float(np.mean(y_tst)),
            "p95": float(np.quantile(y_tst, 0.95)),
            "p99": float(np.quantile(y_tst, 0.99)),
            "top5pct_empirical_mass_share": float(
                np.sum(np.sort(y_tst)[-max(1, int(0.05 * len(y_tst))) :]) / max(float(np.sum(y_tst)), 1e-9)
            ),
        },
        "pot_jepa_tail_models": tail_models,
        "glosa_models": glosa_models,
        "evt_anomaly_enrichment": anomaly_enrichment,
        "routed_evt_weights": routed_ens.weights,
        "volume_augmented_evt_weights": vol_aug_ens.weights,
        "incremental_vs_event_count": inc_vs_count,
        "latent_outcome_tail_dependence_p95": {
            "columns": latent_dep_95.names,
            "upper_tail_dependence": latent_dep_95.upper_tail_dependence.tolist(),
            "spearman_correlation": latent_dep_95.spearman_correlation.tolist(),
        },
    }
    state = _TrainedDualEncoder(
        source=source,
        enc_a=enc_a,
        enc_b=enc_b,
        mu_a=mu_a,
        zca_a=zca_a,
        mu_b=mu_b,
        zca_b=zca_b,
        rot=rot,
        routed_weights=dict(routed_ens.weights),
        volume_augmented_weights=dict(vol_aug_ens.weights),
    )
    return report, state


def _run_pot_jepa_and_evt_for_source(
    db_path: Path,
    source: str,
    tbl: pa.Table,
    target_col: str = "rem_days",
) -> dict[str, object]:
    report, _ = _run_pot_jepa_with_state(db_path, source, tbl, target_col=target_col)
    return report


def _evaluate_zeroshot_evt_transfer(
    db_path: Path,
    model: _TrainedDualEncoder,
    target_source: str,
    target_tbl: pa.Table,
    target_col: str = "rem_days",
    *,
    precomputed_vecs: dict[str, Tensor] | None = None,
    precomputed_baselines: tuple[dict[str, FloatArray], dict[str, FloatArray]] | None = None,
) -> dict[str, object]:
    """Evaluate zero-shot cross-hospital EVT surprise transfer without any target weight updates or label fitting."""
    print(
        f"Evaluating zero-shot EVT transfer {model.source} -> {target_source} "
        f"(n={target_tbl.num_rows}, target={target_col})...",
        file=sys.stderr,
        flush=True,
    )
    day_col = target_tbl["admit_day"]
    mid_day = day_col[target_tbl.num_rows // 2].as_py()
    embargo = timedelta(days=LANDMARK_DAYS)
    cal_tbl = target_tbl.filter(pc.less(day_col, pa.scalar(mid_day - embargo, type=day_col.type)))
    eval_tbl = target_tbl.filter(pc.greater_equal(day_col, pa.scalar(mid_day, type=day_col.type)))

    if precomputed_vecs is None:
        va_flat = target_tbl["va_tokens"].combine_chunks().values
        vb_flat = target_tbl["vb_tokens"].combine_chunks().values
        uniq_toks = [str(t) for t in pc.unique(pa.chunked_array([va_flat, vb_flat])).to_pylist() if t is not None]
        cards, _ = load_code_descriptions(db_path, target_source, uniq_toks)
        vecs, _ = embed_code_cards(cards)
    else:
        vecs = precomputed_vecs

    vocab_a, embs_a, freqs_a = _build_schema_tensors_arrow(cal_tbl["va_tokens"], target_tbl["va_tokens"], vecs)
    vocab_b, embs_b, freqs_b = _build_schema_tensors_arrow(cal_tbl["vb_tokens"], target_tbl["vb_tokens"], vecs)

    model.enc_a.eval()
    model.enc_b.eval()
    with torch.inference_mode():
        sch_a = model.enc_a.compile_schema(embs_a, freqs_a)
        sch_b = model.enc_b.compile_schema(embs_b, freqs_b)

    res_a_cal = model.enc_a.encode_arrow(cal_tbl["va_tokens"], cal_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
    res_b_cal = model.enc_b.encode_arrow(cal_tbl["vb_tokens"], cal_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)
    res_a_eval = model.enc_a.encode_arrow(eval_tbl["va_tokens"], eval_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
    res_b_eval = model.enc_b.encode_arrow(eval_tbl["vb_tokens"], eval_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)

    def _cross_disagree(za: FloatArray, zb: FloatArray) -> NDArray[np.float64]:
        za_w = (za - model.mu_a) @ model.zca_a
        zb_w = ((zb - model.mu_b) @ model.zca_b) @ model.rot
        return np.asarray(np.linalg.norm(za_w - zb_w, axis=1), dtype=np.float64)

    disagree_cal = _cross_disagree(
        res_a_cal.embeddings.numpy().astype(np.float64),
        res_b_cal.embeddings.numpy().astype(np.float64),
    )
    disagree_eval = _cross_disagree(
        res_a_eval.embeddings.numpy().astype(np.float64),
        res_b_eval.embeddings.numpy().astype(np.float64),
    )

    tot_surp_cal = (
        res_a_cal.max_surprise.numpy().astype(np.float64)
        + res_b_cal.max_surprise.numpy().astype(np.float64)
    )
    tot_surp_eval = (
        res_a_eval.max_surprise.numpy().astype(np.float64)
        + res_b_eval.max_surprise.numpy().astype(np.float64)
    )

    tot_rad_cal = (
        np.log1p(res_a_cal.radial_energy.numpy().astype(np.float64))
        + np.log1p(res_b_cal.radial_energy.numpy().astype(np.float64))
    )
    tot_rad_eval = (
        np.log1p(res_a_eval.radial_energy.numpy().astype(np.float64))
        + np.log1p(res_b_eval.radial_energy.numpy().astype(np.float64))
    )

    dir_a_cal = res_a_cal.directions.numpy().astype(np.float64)
    dir_b_cal = res_b_cal.directions.numpy().astype(np.float64)
    dir_a_eval = res_a_eval.directions.numpy().astype(np.float64)
    dir_b_eval = res_b_eval.directions.numpy().astype(np.float64)

    # Unsupervised kNN distance (leave-one-out on cal bank -> held-out eval)
    knn_a_cal, knn_a_eval = spherical_knn_anomaly_scores(dir_a_cal, dir_a_eval, k=15)
    knn_b_cal, knn_b_eval = spherical_knn_anomaly_scores(dir_b_cal, dir_b_eval, k=15)
    tot_knn_cal = knn_a_cal + knn_b_cal
    tot_knn_eval = knn_a_eval + knn_b_eval

    # Strictly unsupervised EVT threshold calibration on cal -> evaluation on held-out eval
    evt_disagree = evt_calibrate_scores(disagree_cal, disagree_eval, threshold_quantile=0.95)
    evt_surprise = evt_calibrate_scores(tot_surp_cal, tot_surp_eval, threshold_quantile=0.95)
    evt_radial = evt_calibrate_scores(tot_rad_cal, tot_rad_eval, threshold_quantile=0.95)
    evt_knn = evt_calibrate_scores(tot_knn_cal, tot_knn_eval, threshold_quantile=0.95)

    cal_bits = {
        "cross_view_disagreement": evt_calibrate_scores(
            disagree_cal, disagree_cal, threshold_quantile=0.95
        ).surprise_bits,
        "fast_weight_surprise": evt_calibrate_scores(
            tot_surp_cal, tot_surp_cal, threshold_quantile=0.95
        ).surprise_bits,
        "radial_tail_energy": evt_calibrate_scores(
            tot_rad_cal, tot_rad_cal, threshold_quantile=0.95
        ).surprise_bits,
        "spherical_knn_density": evt_calibrate_scores(
            tot_knn_cal, tot_knn_cal, threshold_quantile=0.95
        ).surprise_bits,
    }
    eval_bits = {
        "cross_view_disagreement": evt_disagree.surprise_bits,
        "fast_weight_surprise": evt_surprise.surprise_bits,
        "radial_tail_energy": evt_radial.surprise_bits,
        "spherical_knn_density": evt_knn.surprise_bits,
    }
    comb_cal_bits = sum(cal_bits.values())
    comb_eval_bits = sum(eval_bits.values())
    evt_combined = evt_calibrate_scores(comb_cal_bits, comb_eval_bits, threshold_quantile=0.95)

    routed_cal_bits = np.zeros(cal_tbl.num_rows, dtype=np.float64)
    routed_eval_bits = np.zeros(eval_tbl.num_rows, dtype=np.float64)
    for ch_name, w in model.routed_weights.items():
        routed_cal_bits += float(w) * cal_bits[ch_name]
        routed_eval_bits += float(w) * eval_bits[ch_name]
    evt_cnu_routed = evt_calibrate_scores(routed_cal_bits, routed_eval_bits, threshold_quantile=0.95)

    y_cal = arrow_array_to_numpy(cal_tbl[target_col])
    y_eval = arrow_array_to_numpy(eval_tbl[target_col])
    u95_cal = float(np.quantile(y_cal, 0.95))
    ext_y_eval = (y_eval > u95_cal).astype(np.float64)
    g_eval = arrow_array_to_numpy(eval_tbl["has_glosa"]) if "has_glosa" in eval_tbl.schema.names else None
    eval_boot = _bootstrap_indices(len(y_eval))

    if precomputed_baselines is None:
        base_cal, base_eval = _compute_trivial_zeroshot_baselines_arrow(cal_tbl, eval_tbl, vecs)
    else:
        base_cal, base_eval = precomputed_baselines

    cov_cal = base_cal["baseline_raw_event_count"]
    cov_eval = base_eval["baseline_raw_event_count"]
    res_dis_cal, res_dis_eval = residualize_against_covariate(disagree_cal, cov_cal, disagree_eval, cov_eval)
    res_surp_cal, res_surp_eval = residualize_against_covariate(tot_surp_cal, cov_cal, tot_surp_eval, cov_eval)
    res_rad_cal, res_rad_eval = residualize_against_covariate(tot_rad_cal, cov_cal, tot_rad_eval, cov_eval)
    res_knn_cal, res_knn_eval = residualize_against_covariate(tot_knn_cal, cov_cal, tot_knn_eval, cov_eval)

    evt_res_dis = evt_calibrate_scores(res_dis_cal, res_dis_eval, threshold_quantile=0.95)
    evt_res_surp = evt_calibrate_scores(res_surp_cal, res_surp_eval, threshold_quantile=0.95)
    evt_res_rad = evt_calibrate_scores(res_rad_cal, res_rad_eval, threshold_quantile=0.95)
    evt_res_knn = evt_calibrate_scores(res_knn_cal, res_knn_eval, threshold_quantile=0.95)
    evt_cnt_static = evt_calibrate_scores(cov_cal, cov_eval, threshold_quantile=0.95)

    vol_cal_bits = {
        "baseline_raw_event_count": evt_calibrate_scores(cov_cal, cov_cal, threshold_quantile=0.95).surprise_bits,
        "resid_cross_view_disagreement": evt_calibrate_scores(
            res_dis_cal, res_dis_cal, threshold_quantile=0.95
        ).surprise_bits,
        "resid_fast_weight_surprise": evt_calibrate_scores(
            res_surp_cal, res_surp_cal, threshold_quantile=0.95
        ).surprise_bits,
        "resid_radial_tail_energy": evt_calibrate_scores(
            res_rad_cal, res_rad_cal, threshold_quantile=0.95
        ).surprise_bits,
        "resid_spherical_knn_density": evt_calibrate_scores(
            res_knn_cal, res_knn_cal, threshold_quantile=0.95
        ).surprise_bits,
    }
    vol_static_bits = {
        "baseline_raw_event_count": evt_cnt_static.surprise_bits,
        "resid_cross_view_disagreement": evt_res_dis.surprise_bits,
        "resid_fast_weight_surprise": evt_res_surp.surprise_bits,
        "resid_radial_tail_energy": evt_res_rad.surprise_bits,
        "resid_spherical_knn_density": evt_res_knn.surprise_bits,
    }
    vol_cal_score = np.zeros(cal_tbl.num_rows, dtype=np.float64)
    vol_static_score = np.zeros(eval_tbl.num_rows, dtype=np.float64)
    for ch_name, w in model.volume_augmented_weights.items():
        vol_cal_score += float(w) * vol_cal_bits[ch_name]
        vol_static_score += float(w) * vol_static_bits[ch_name]
    evt_vol_static = evt_calibrate_scores(vol_cal_score, vol_static_score, threshold_quantile=0.95)

    static_detectors: list[tuple[str, Any, FloatArray]] = [
        ("cross_view_disagreement", evt_disagree, disagree_eval),
        ("fast_weight_surprise", evt_surprise, tot_surp_eval),
        ("radial_tail_energy", evt_radial, tot_rad_eval),
        ("spherical_knn_density", evt_knn, tot_knn_eval),
        ("combined_evt_bits", evt_combined, comb_eval_bits),
        ("cnu_routed_evt_ensemble", evt_cnu_routed, routed_eval_bits),
        ("resid_fast_weight_surprise", evt_res_surp, res_surp_eval),
        ("cnu_volume_augmented_evt_ensemble", evt_vol_static, vol_static_score),
        ("baseline_raw_event_count", evt_cnt_static, cov_eval),
    ]
    for bname in ("baseline_e5_mean_pool_knn", "baseline_e5_view_disagreement"):
        evt_b_static = evt_calibrate_scores(base_cal[bname], base_eval[bname], threshold_quantile=0.95)
        static_detectors.append((bname, evt_b_static, base_eval[bname]))

    static_enrichment = _score_evt_enrichment(
        static_detectors,
        ext_y_eval,
        g_eval=g_eval,
        boot_idx=eval_boot,
    )

    # Causal rolling-window EVT calibration adapting to multi-year covariate drift (zero target labels)
    roll_disagree = rolling_evt_calibrate_scores(
        disagree_cal, disagree_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_surprise = rolling_evt_calibrate_scores(
        tot_surp_cal, tot_surp_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_radial = rolling_evt_calibrate_scores(
        tot_rad_cal, tot_rad_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_knn = rolling_evt_calibrate_scores(
        tot_knn_cal, tot_knn_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_eval_bits = {
        "cross_view_disagreement": roll_disagree.surprise_bits,
        "fast_weight_surprise": roll_surprise.surprise_bits,
        "radial_tail_energy": roll_radial.surprise_bits,
        "spherical_knn_density": roll_knn.surprise_bits,
    }
    comb_roll_eval = sum(roll_eval_bits.values())
    roll_combined = rolling_evt_calibrate_scores(
        comb_cal_bits, comb_roll_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    routed_roll_eval = np.zeros(eval_tbl.num_rows, dtype=np.float64)
    for ch_name, w in model.routed_weights.items():
        routed_roll_eval += float(w) * roll_eval_bits[ch_name]
    roll_cnu_routed = rolling_evt_calibrate_scores(
        routed_cal_bits, routed_roll_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )

    roll_res_dis = rolling_evt_calibrate_scores(
        res_dis_cal, res_dis_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_res_surp = rolling_evt_calibrate_scores(
        res_surp_cal, res_surp_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_res_rad = rolling_evt_calibrate_scores(
        res_rad_cal, res_rad_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_res_knn = rolling_evt_calibrate_scores(
        res_knn_cal, res_knn_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    roll_cnt = rolling_evt_calibrate_scores(
        cov_cal, cov_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    vol_roll_bits = {
        "baseline_raw_event_count": roll_cnt.surprise_bits,
        "resid_cross_view_disagreement": roll_res_dis.surprise_bits,
        "resid_fast_weight_surprise": roll_res_surp.surprise_bits,
        "resid_radial_tail_energy": roll_res_rad.surprise_bits,
        "resid_spherical_knn_density": roll_res_knn.surprise_bits,
    }
    vol_roll_eval = np.zeros(eval_tbl.num_rows, dtype=np.float64)
    for ch_name, w in model.volume_augmented_weights.items():
        vol_roll_eval += float(w) * vol_roll_bits[ch_name]
    roll_vol_aug = rolling_evt_calibrate_scores(
        vol_cal_score, vol_roll_eval, threshold_quantile=0.95, window_size=500, refit_stride=64
    )
    inc_vs_count = _bootstrap_auc_delta_ci(ext_y_eval.astype(np.int64), vol_roll_eval, cov_eval, eval_boot)

    rolling_detectors: list[tuple[str, Any, FloatArray]] = [
        ("cross_view_disagreement", roll_disagree, disagree_eval),
        ("fast_weight_surprise", roll_surprise, tot_surp_eval),
        ("radial_tail_energy", roll_radial, tot_rad_eval),
        ("spherical_knn_density", roll_knn, tot_knn_eval),
        ("combined_evt_bits", roll_combined, comb_roll_eval),
        ("cnu_routed_evt_ensemble", roll_cnu_routed, routed_roll_eval),
        ("resid_fast_weight_surprise", roll_res_surp, res_surp_eval),
        ("cnu_volume_augmented_evt_ensemble", roll_vol_aug, vol_roll_eval),
        ("baseline_raw_event_count", roll_cnt, cov_eval),
    ]
    for bname in ("baseline_e5_mean_pool_knn", "baseline_e5_view_disagreement"):
        evt_b_roll = rolling_evt_calibrate_scores(
            base_cal[bname], base_eval[bname], threshold_quantile=0.95, window_size=500, refit_stride=64
        )
        rolling_detectors.append((bname, evt_b_roll, base_eval[bname]))

    rolling_enrichment = _score_evt_enrichment(
        rolling_detectors,
        ext_y_eval,
        g_eval=g_eval,
        boot_idx=eval_boot,
    )

    return {
        "trained_source": model.source,
        "target_source": target_source,
        "target_name": target_col,
        "calibration_mode": "causal_rolling_w500_s64",
        "counts": {"total": target_tbl.num_rows, "calibration": cal_tbl.num_rows, "eval": eval_tbl.num_rows},
        "schema_sizes": {"vocab_a": len(vocab_a), "vocab_b": len(vocab_b)},
        "u95_cal": u95_cal,
        "base_extreme_rate_p95": float(ext_y_eval.mean()),
        "cnu_routed_weights_used": dict(model.routed_weights),
        "cnu_volume_augmented_weights_used": dict(model.volume_augmented_weights),
        "incremental_vs_event_count": inc_vs_count,
        "evt_anomaly_enrichment": rolling_enrichment,
        "static_evt_anomaly_enrichment": static_enrichment,
    }


def _aggregate_flat_numeric_dict(items: list[dict[str, Any]], skip_sd_keys: set[str]) -> dict[str, Any]:
    """Aggregate scalar metrics (mean + *_sd) and pair CIs ([mean_lo, mean_hi]) across seeds."""
    if len(items) == 1:
        return dict(items[0])
    ref = items[0]
    out: dict[str, Any] = {}
    for k, val in ref.items():
        vals = [it.get(k) for it in items]
        if k.endswith("_ci95") and all(isinstance(v, list) and len(v) == 2 for v in vals):
            lo = float(np.mean([float(v[0]) for v in vals if v is not None]))
            hi = float(np.mean([float(v[1]) for v in vals if v is not None]))
            out[k] = [lo, hi]
        elif isinstance(val, (int, float)) and not isinstance(val, bool) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals
        ):
            arr = np.asarray([float(v) for v in vals if v is not None], dtype=np.float64)
            out[k] = float(np.mean(arr))
            if k not in skip_sd_keys:
                out[f"{k}_sd"] = float(np.std(arr, ddof=0))
        else:
            out[k] = val
    return out


def _aggregate_detector_lists(list_per_seed: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    by_name: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for rows in list_per_seed:
        for row in rows:
            name = str(row["detector"])
            if name not in by_name:
                by_name[name] = []
                order.append(name)
            by_name[name].append(row)
    return [_aggregate_flat_numeric_dict(by_name[name], {"base_extreme_rate_p95"}) for name in order]


def _aggregate_cohort_reports(reports: list[dict[str, Any]]) -> dict[str, object]:
    """Aggregate single-cohort POT-JEPA / EVT reports across seeds."""
    if len(reports) == 1:
        return dict(reports[0])
    ref = reports[0]
    tail_keys = list(ref["pot_jepa_tail_models"].keys())
    tail_agg: dict[str, object] = {}
    for mk in tail_keys:
        tail_agg[mk] = _aggregate_flat_numeric_dict(
            [r["pot_jepa_tail_models"][mk] for r in reports],
            {"u90", "u95"},
        )
    glosa_agg: dict[str, object] | None = None
    if ref["glosa_models"] is not None:
        glosa_agg = _aggregate_flat_numeric_dict([r["glosa_models"] for r in reports], set())
    dep_mats = [
        np.asarray(r["latent_outcome_tail_dependence_p95"]["upper_tail_dependence"], dtype=np.float64)
        for r in reports
    ]
    corr_mats = [
        np.asarray(r["latent_outcome_tail_dependence_p95"]["spearman_correlation"], dtype=np.float64)
        for r in reports
    ]
    return {
        "source": ref["source"],
        "target_name": ref["target_name"],
        "counts": ref["counts"],
        "target_tail_profile_test": ref["target_tail_profile_test"],
        "pot_jepa_tail_models": tail_agg,
        "glosa_models": glosa_agg,
        "evt_anomaly_enrichment": _aggregate_detector_lists([r["evt_anomaly_enrichment"] for r in reports]),
        "routed_evt_weights": _aggregate_flat_numeric_dict([r["routed_evt_weights"] for r in reports], set()),
        "volume_augmented_evt_weights": _aggregate_flat_numeric_dict(
            [r["volume_augmented_evt_weights"] for r in reports], set()
        ),
        "incremental_vs_event_count": _aggregate_flat_numeric_dict(
            [r["incremental_vs_event_count"] for r in reports], set()
        ),
        "latent_outcome_tail_dependence_p95": {
            "columns": ref["latent_outcome_tail_dependence_p95"]["columns"],
            "upper_tail_dependence": np.mean(dep_mats, axis=0).tolist(),
            "spearman_correlation": np.mean(corr_mats, axis=0).tolist(),
        },
    }


def _aggregate_transfer_reports(reports: list[dict[str, Any]]) -> dict[str, object]:
    """Aggregate zero-shot cross-hospital EVT transfer reports across seeds."""
    if len(reports) == 1:
        return dict(reports[0])
    ref = reports[0]
    return {
        "trained_source": ref["trained_source"],
        "target_source": ref["target_source"],
        "target_name": ref["target_name"],
        "calibration_mode": ref["calibration_mode"],
        "counts": ref["counts"],
        "schema_sizes": ref["schema_sizes"],
        "u95_cal": ref["u95_cal"],
        "base_extreme_rate_p95": ref["base_extreme_rate_p95"],
        "cnu_routed_weights_used": _aggregate_flat_numeric_dict([r["cnu_routed_weights_used"] for r in reports], set()),
        "cnu_volume_augmented_weights_used": _aggregate_flat_numeric_dict(
            [r["cnu_volume_augmented_weights_used"] for r in reports], set()
        ),
        "incremental_vs_event_count": _aggregate_flat_numeric_dict(
            [r["incremental_vs_event_count"] for r in reports], set()
        ),
        "evt_anomaly_enrichment": _aggregate_detector_lists([r["evt_anomaly_enrichment"] for r in reports]),
        "static_evt_anomaly_enrichment": _aggregate_detector_lists(
            [r["static_evt_anomaly_enrichment"] for r in reports]
        ),
    }


def _preload_vecs(db_path: Path, source: str, tbl: pa.Table) -> dict[str, Tensor]:
    va_flat = tbl["va_tokens"].combine_chunks().values
    vb_flat = tbl["vb_tokens"].combine_chunks().values
    uniq_toks = [str(t) for t in pc.unique(pa.chunked_array([va_flat, vb_flat])).to_pylist() if t is not None]
    cards, _ = load_code_descriptions(db_path, source, uniq_toks)
    vecs, _ = embed_code_cards(cards)
    return vecs


def _cal_eval_split_arrow(tbl: pa.Table) -> tuple[pa.Table, pa.Table]:
    day_col = tbl["admit_day"]
    mid_day = day_col[tbl.num_rows // 2].as_py()
    embargo = timedelta(days=LANDMARK_DAYS)
    cal_tbl = tbl.filter(pc.less(day_col, pa.scalar(mid_day - embargo, type=day_col.type)))
    eval_tbl = tbl.filter(pc.greater_equal(day_col, pa.scalar(mid_day, type=day_col.type)))
    return cal_tbl, eval_tbl


def run_audit(db_path: Path, seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, object]:
    """Run the full multi-seed multidimensional hospital fat-tail audit."""
    t0 = time.perf_counter()
    extremistan_map = audit_extremistan_map(db_path)
    petro_mv = audit_petrobras_multivariate(db_path)

    cnu_tbl = load_dual_view_arrow(db_path, source=SOURCE)
    petro_tbl = _load_petro_dual_view_arrow(db_path)
    petro_los_tbl = load_dual_view_arrow(db_path, source=PETRO_SOURCE)
    pasa_los_tbl = load_dual_view_arrow(db_path, source="PASA")
    bradesco_los_tbl = load_dual_view_arrow(db_path, source="GHO-BRADESCO")

    vecs_cnu = _preload_vecs(db_path, SOURCE, cnu_tbl)
    vecs_petro_bill = _preload_vecs(db_path, PETRO_SOURCE, petro_tbl)
    vecs_petro_los = _preload_vecs(db_path, PETRO_SOURCE, petro_los_tbl)
    vecs_pasa = _preload_vecs(db_path, "PASA", pasa_los_tbl)
    vecs_brad = _preload_vecs(db_path, "GHO-BRADESCO", bradesco_los_tbl)

    base_petro_los = _compute_trivial_zeroshot_baselines_arrow(*_cal_eval_split_arrow(petro_los_tbl), vecs_petro_los)
    base_petro_bill = _compute_trivial_zeroshot_baselines_arrow(*_cal_eval_split_arrow(petro_tbl), vecs_petro_bill)
    base_pasa = _compute_trivial_zeroshot_baselines_arrow(*_cal_eval_split_arrow(pasa_los_tbl), vecs_pasa)
    base_brad = _compute_trivial_zeroshot_baselines_arrow(*_cal_eval_split_arrow(bradesco_los_tbl), vecs_brad)

    cnu_runs: list[dict[str, Any]] = []
    petro_runs: list[dict[str, Any]] = []
    transfer_runs: dict[str, list[dict[str, Any]]] = {
        "GHO-PETROBRAS_los": [],
        "GHO-PETROBRAS_billing": [],
        "PASA_los": [],
        "GHO-BRADESCO_los": [],
    }

    for seed in seeds:
        cnu_rep, cnu_state = _run_pot_jepa_with_state(
            db_path, SOURCE, cnu_tbl, target_col="rem_days", seed=seed, precomputed_vecs=vecs_cnu
        )
        petro_rep, _ = _run_pot_jepa_with_state(
            db_path, PETRO_SOURCE, petro_tbl, target_col="vl_total", seed=seed, precomputed_vecs=vecs_petro_bill
        )
        cnu_runs.append(cnu_rep)
        petro_runs.append(petro_rep)

        transfer_runs["GHO-PETROBRAS_los"].append(
            _evaluate_zeroshot_evt_transfer(
                db_path,
                cnu_state,
                PETRO_SOURCE,
                petro_los_tbl,
                target_col="rem_days",
                precomputed_vecs=vecs_petro_los,
                precomputed_baselines=base_petro_los,
            )
        )
        transfer_runs["GHO-PETROBRAS_billing"].append(
            _evaluate_zeroshot_evt_transfer(
                db_path,
                cnu_state,
                PETRO_SOURCE,
                petro_tbl,
                target_col="vl_total",
                precomputed_vecs=vecs_petro_bill,
                precomputed_baselines=base_petro_bill,
            )
        )
        transfer_runs["PASA_los"].append(
            _evaluate_zeroshot_evt_transfer(
                db_path,
                cnu_state,
                "PASA",
                pasa_los_tbl,
                target_col="rem_days",
                precomputed_vecs=vecs_pasa,
                precomputed_baselines=base_pasa,
            )
        )
        transfer_runs["GHO-BRADESCO_los"].append(
            _evaluate_zeroshot_evt_transfer(
                db_path,
                cnu_state,
                "GHO-BRADESCO",
                bradesco_los_tbl,
                target_col="rem_days",
                precomputed_vecs=vecs_brad,
                precomputed_baselines=base_brad,
            )
        )

    cross_evt_transfer = {k: _aggregate_transfer_reports(v) for k, v in transfer_runs.items()}

    return {
        "dataset": db_path.name,
        "seeds": list(seeds),
        "bootstrap_draws": 500,
        "runtime_seconds": time.perf_counter() - t0,
        "extremistan_map": extremistan_map,
        "petrobras_multivariate_extremes": petro_mv,
        "pot_jepa_cnu_los": _aggregate_cohort_reports(cnu_runs),
        "pot_jepa_petrobras_billing": _aggregate_cohort_reports(petro_runs),
        "cross_hospital_evt_transfer": cross_evt_transfer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/aggregated_fixed_union.db"))
    parser.add_argument("--seeds", type=str, default="42,43,44")
    args = parser.parse_args()
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    print(json.dumps(run_audit(args.db, seeds=seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
