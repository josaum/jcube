"""Head-to-head benchmark of HyperPlatonic-JEPA on hospital timelines and cross-hospital transfer.

Implements Arrow-first zero-copy ingestion and C++ CSR tokenization, HyperPlatonicEncoder
with residual orthogonal LLM semantic anchoring, EVT / Taleb SCFT tail calibration and
decoupled Empirical-Bayes GPD scoring, uncompressed mmap Arrow IPC export, and Flight-first
Mycelia ingestion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Literal, TypedDict

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch import Tensor
from torch.nn import functional as F

from event_jepa_cube.arrow_bridge import (
    arrow_array_to_numpy,
    encode_string_list_arrow,
    list_array_to_csr_torch,
    numpy_to_fixed_size_list,
    query_arrow,
    read_arrow_ipc_mmap,
    write_arrow_ipc,
)
from event_jepa_cube.hyper_encoder import (
    CompiledSchema,
    HyperEncodingResult,
    HyperPlatonicEncoder,
    TemporalJEPAPredictor,
    hyper_platonic_loss,
)
from event_jepa_cube.jcube_bridge import BridgeConfig, load_bridge_config, push_hyper_encodings_to_mycelia
from event_jepa_cube.regularizers import effective_rank
from event_jepa_cube.tail_analytics import (
    evt_calibrate_scores,
    fit_conditional_gpd_head,
    fit_evt_ensemble,
    fit_gpd_mle,
    spherical_knn_anomaly_scores,
    tail_profile,
)
from examples.platonic_hospital_jepa import (
    EXACT_CODES,
    LABEL_BUDGETS,
    LANDMARK_DAYS,
    MAX_LEN,
    MAX_STAY_DAYS,
    PROLONGED_THRESHOLD_DAYS,
    SEEDS,
    SOURCE,
    TARGET_SOURCE,
    VIEW_A_SOURCES,
    VIEW_B_SOURCES,
    _predict_auc,
    _predict_mae,
    fit_logistic_head,
    retrieval_metrics,
    roc_auc,
)
from examples.platonic_views import FloatArray, IntArray, _ridge_head, fit_rotation

E5_MODEL_ID = "intfloat/multilingual-e5-small"
E5_MODEL_REV = "614241f622f5"
E5_DIM = 384
MAX_SCHEMA_TOKENS = 4096
EMBED_DIM = 64
HIDDEN_DIM = 128
LATENT_DIM = 64
EPOCHS = 12
BATCH_SIZE = 512
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
DROP_RATE = 0.25
ZCA_REG = 1.0

Arm = Literal["matched_admission", "same_observation", "shuffled_admission", "paired_multimodal"]
ARMS: tuple[Arm, ...] = ("matched_admission", "same_observation", "shuffled_admission", "paired_multimodal")


class ArmResult(TypedDict):
    arms: dict[str, dict[str, float]]
    cross_hospital: dict[str, dict[str, float]]


def _clean_text(text: str, max_chars: int = 100) -> str:
    collapsed = " ".join(text.split()).strip()
    return collapsed[:max_chars]


def load_code_descriptions(
    db_path: Path,
    source: str,
    tokens: Sequence[str],
) -> tuple[dict[str, str], dict[str, float]]:
    """Resolve Portuguese catalog cards for ``family:code`` tokens without exporting raw text."""
    wanted = sorted(set(tokens))
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        evo_src = dict(
            con.execute(
                "SELECT trim(id_cd_evolucao::VARCHAR), min(ds_titulo) "
                "FROM agg_tb_cfg_evolucao_clinica_evtc WHERE source_db = $s AND ds_titulo IS NOT NULL GROUP BY 1",
                {"s": source},
            ).fetchall()
        )
        evo_any = dict(
            con.execute(
                "SELECT trim(id_cd_evolucao::VARCHAR), min(ds_titulo) "
                "FROM agg_tb_cfg_evolucao_clinica_evtc WHERE ds_titulo IS NOT NULL GROUP BY 1"
            ).fetchall()
        )
        bed_src = dict(
            con.execute(
                "SELECT trim(id_cd_origem::VARCHAR), min(ds_titulo) "
                "FROM agg_tb_capta_cfg_origem_cago WHERE source_db = $s AND ds_titulo IS NOT NULL GROUP BY 1",
                {"s": source},
            ).fetchall()
        )
        bed_any = dict(
            con.execute(
                "SELECT trim(id_cd_origem::VARCHAR), min(ds_titulo) "
                "FROM agg_tb_capta_cfg_origem_cago WHERE ds_titulo IS NOT NULL GROUP BY 1"
            ).fetchall()
        )
        exam_src = dict(
            con.execute(
                "SELECT trim(id_cd_tipo_exame::VARCHAR), min(ds_exame) "
                "FROM agg_tb_capta_cfg_tipos_exames_cate WHERE source_db = $s AND ds_exame IS NOT NULL GROUP BY 1",
                {"s": source},
            ).fetchall()
        )
        exam_any = dict(
            con.execute(
                "SELECT trim(id_cd_tipo_exame::VARCHAR), min(ds_exame) "
                "FROM agg_tb_capta_cfg_tipos_exames_cate WHERE ds_exame IS NOT NULL GROUP BY 1"
            ).fetchall()
        )
        spec_src = dict(
            con.execute(
                "SELECT trim(id_cd_especialidade_drg::VARCHAR), min(ds_especialidade_drg) "
                "FROM agg_tb_cfg_especialidades_drg_esdr "
                "WHERE source_db = $s AND ds_especialidade_drg IS NOT NULL GROUP BY 1",
                {"s": source},
            ).fetchall()
        )
        spec_any = dict(
            con.execute(
                "SELECT trim(id_cd_especialidade_drg::VARCHAR), min(ds_especialidade_drg) "
                "FROM agg_tb_cfg_especialidades_drg_esdr WHERE ds_especialidade_drg IS NOT NULL GROUP BY 1"
            ).fetchall()
        )
        proc_short = dict(
            con.execute(
                "SELECT trim(ds_codigo_proced::VARCHAR) AS code, "
                "       arg_max(txt, (cnt, txt)) AS desc_txt "
                "FROM ("
                "  SELECT ds_codigo_proced, trim(ds_descricao_proced) AS txt, count(*) AS cnt "
                "  FROM agg_tb_capta_dados_cli_ccli "
                "  WHERE source_db = $s AND ds_codigo_proced IS NOT NULL "
                "    AND ds_descricao_proced IS NOT NULL "
                "    AND length(trim(ds_descricao_proced)) BETWEEN 3 AND 100 "
                "  GROUP BY 1, 2"
                ") GROUP BY 1",
                {"s": source},
            ).fetchall()
        )
        proc_any = dict(
            con.execute(
                "SELECT trim(ds_codigo_proced::VARCHAR), "
                "       left(regexp_replace(trim(min(ds_descricao_proced)), '\\s+', ' ', 'g'), 80) "
                "FROM agg_tb_capta_dados_cli_ccli "
                "WHERE source_db = $s AND ds_codigo_proced IS NOT NULL AND ds_descricao_proced IS NOT NULL "
                "GROUP BY 1",
                {"s": source},
            ).fetchall()
        )

    cards: dict[str, str] = {}
    resolved = 0
    for tok in wanted:
        family, code = tok.split(":", 1)
        desc: str | None = None
        if family == "evolution":
            raw = evo_src.get(code) or evo_any.get(code)
            desc = f"evolucao clinica: {_clean_text(str(raw))}" if raw else f"evolucao clinica status {code}"
        elif family == "bed":
            raw = bed_src.get(code) or bed_any.get(code)
            desc = f"leito unidade hospitalar: {_clean_text(str(raw))}" if raw else f"leito unidade origem {code}"
        elif family == "intervention":
            if code == "S":
                desc = "intervencao hospitalar ativa"
            elif code == "N":
                desc = "sem intervencao hospitalar ativa"
            else:
                desc = f"intervencao hospitalar {code}"
            raw = "resolved"
        elif family == "procedure":
            raw = proc_short.get(code) or proc_any.get(code)
            desc = f"procedimento clinico: {_clean_text(str(raw))}" if raw else f"procedimento clinico codigo {code}"
        elif family == "exam":
            raw = exam_src.get(code) or exam_any.get(code)
            desc = f"exame diagnostico: {_clean_text(str(raw))}" if raw else f"exame diagnostico tipo {code}"
        elif family == "specialist":
            raw = spec_src.get(code) or spec_any.get(code)
            desc = (
                f"avaliacao especialista: {_clean_text(str(raw))}"
                if raw
                else f"avaliacao especialista codigo {code}"
            )
        elif family == "device":
            raw = None
            desc = f"dispositivo hospitalar invasivo tipo {code}"
        else:
            raw = None
            desc = f"{family} {code}"

        if raw:
            resolved += 1
        cards[tok] = f"passage: {desc}"

    stats = {
        "total_tokens": float(len(wanted)),
        "resolved_tokens": float(resolved),
        "resolved_fraction": float(resolved / max(1, len(wanted))),
    }
    return cards, stats


def embed_code_cards(
    cards: dict[str, str],
    cache_dir: Path = Path(".cache/jepa"),
) -> tuple[dict[str, Tensor], bool]:
    """Compute or load content-addressed frozen multilingual-e5-small embeddings."""
    ordered = sorted(cards.items())
    hasher = hashlib.sha256()
    hasher.update(f"{E5_MODEL_ID}@{E5_MODEL_REV}\n".encode())
    for tok, card in ordered:
        hasher.update(f"{tok}\t{card}\n".encode())
    key = hasher.hexdigest()[:16]
    cache_path = cache_dir / f"e5_small_{key}.pt"

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        toks = payload["tokens"]
        embs = payload["embeddings"].float()
        if list(toks) == [t for t, _ in ordered] and embs.shape == (len(ordered), E5_DIM):
            return {tok: embs[i] for i, tok in enumerate(toks)}, True

    from transformers import AutoModel, AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(E5_MODEL_ID, revision=E5_MODEL_REV)
    model = AutoModel.from_pretrained(E5_MODEL_ID, revision=E5_MODEL_REV)
    model.eval()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    tok_names = [t for t, _ in ordered]
    texts = [c for _, c in ordered]
    chunks: list[Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(texts), 128):
            batch = tokenizer(
                texts[start : start + 128],
                padding=True,
                truncation=True,
                max_length=48,
                return_tensors="pt",
            ).to(device)
            out = model(**batch)
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            normed = F.normalize(pooled, dim=-1, eps=1e-6)
            chunks.append(normed.cpu().float())

    matrix = torch.cat(chunks, dim=0)
    tmp_path = cache_path.with_suffix(".pt.tmp")
    torch.save({"tokens": tok_names, "embeddings": matrix}, tmp_path)
    os.replace(tmp_path, cache_path)
    return {tok: matrix[i] for i, tok in enumerate(tok_names)}, False


def _value_counts_arrow(list_col: pa.Array | pa.ChunkedArray) -> dict[str, int]:
    flat = list_col.combine_chunks().values
    vc = pc.value_counts(flat)
    vals = vc.field("values").to_pylist()
    cnts = vc.field("counts").to_pylist()
    return {str(v): int(c) for v, c in zip(vals, cnts, strict=True) if v is not None}


def build_schema_tensors(
    encoder_tokens: pa.Array | pa.ChunkedArray | Sequence[Sequence[tuple[float, str]]],
    all_tokens: pa.Array | pa.ChunkedArray | Sequence[Sequence[tuple[float, str]]],
    card_vectors: dict[str, Tensor],
    max_tokens: int = MAX_SCHEMA_TOKENS,
) -> tuple[dict[str, int], Tensor, Tensor]:
    """Build full schema vocab, frozen LLM matrix ``(V, E5_DIM)``, and encoder-only log-freqs."""
    if isinstance(encoder_tokens, (pa.Array, pa.ChunkedArray)) and isinstance(
        all_tokens, (pa.Array, pa.ChunkedArray)
    ):
        enc_counts = _value_counts_arrow(encoder_tokens)
        all_counts = _value_counts_arrow(all_tokens)
    else:
        from collections import Counter

        enc_counts = Counter(tok for seq in encoder_tokens for _, tok in seq)  # type: ignore[misc]
        all_counts = Counter(tok for seq in all_tokens for _, tok in seq)  # type: ignore[misc]

    ordered = sorted(
        all_counts.keys(),
        key=lambda tok: (-enc_counts.get(tok, 0), -all_counts[tok], tok),
    )[:max_tokens]
    vocab = {tok: idx for idx, tok in enumerate(ordered)}
    code_embs = torch.stack([card_vectors[tok] for tok in ordered], dim=0).float()
    log_freqs = torch.tensor([float(np.log1p(enc_counts.get(tok, 0))) for tok in ordered], dtype=torch.float32)
    return vocab, code_embs, log_freqs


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


def load_dual_view_arrow(
    db_path: Path,
    source: str = SOURCE,
    *,
    cache_dir: Path | None = None,
) -> pa.Table:
    """Query dual-view hospital timelines directly into columnar Arrow ListArrays (no fetchall)."""
    if cache_dir is not None:
        safe_src = source.replace("/", "_").replace(" ", "_")
        cache_path = cache_dir / f"dual_view_{safe_src}_d{LANDMARK_DAYS}.arrow"
        if cache_path.exists():
            return read_arrow_ipc_mmap(cache_path)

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
        {_arrow_stream_cte(VIEW_A_SOURCES, "va")},
        {_arrow_stream_cte(VIEW_B_SOURCES, "vb")},
        selected AS (
            SELECT c.admitted::DATE AS admit_day,
                   c.id_cd_internacao,
                   datediff('day', (c.admitted + INTERVAL '{LANDMARK_DAYS} days')::DATE, c.finalized::DATE)::FLOAT4
                       AS rem_days,
                   va.hours AS va_hours,
                   va.tokens AS va_tokens,
                   vb.hours AS vb_hours,
                   vb.tokens AS vb_tokens
            FROM cohort c
            JOIN va_agg va USING (id_cd_internacao)
            JOIN vb_agg vb USING (id_cd_internacao)
            QUALIFY row_number() OVER (PARTITION BY c.patient ORDER BY c.admitted, c.id_cd_internacao) = 1
        )
        SELECT admit_day, rem_days, va_hours, va_tokens, vb_hours, vb_tokens
        FROM selected
        ORDER BY admit_day, id_cd_internacao
    """
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        table = query_arrow(con, sql, params={"source": source})
    if cache_dir is not None:
        safe_src = source.replace("/", "_").replace(" ", "_")
        write_arrow_ipc(table, cache_dir / f"dual_view_{safe_src}_d{LANDMARK_DAYS}.arrow")
    return table


def split_four_way_arrow(
    tbl: pa.Table,
    embargo_days: int = LANDMARK_DAYS,
) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table]:
    """Chronological 55/15/15/15 Arrow table split holding calendar days together with strict embargoes."""
    n = tbl.num_rows
    if n < 40:
        raise ValueError("Insufficient admissions for a four-way embargoed split")
    ordered = tbl.sort_by([("admit_day", "ascending")])
    day_col = ordered["admit_day"]
    align_day = day_col[int(n * 0.55)].as_py()
    probe_day = day_col[int(n * 0.70)].as_py()
    test_day = day_col[int(n * 0.85)].as_py()
    embargo = timedelta(days=embargo_days)

    s_align_emb = pa.scalar(align_day - embargo, type=day_col.type)
    s_align = pa.scalar(align_day, type=day_col.type)
    s_probe_emb = pa.scalar(probe_day - embargo, type=day_col.type)
    s_probe = pa.scalar(probe_day, type=day_col.type)
    s_test_emb = pa.scalar(test_day - embargo, type=day_col.type)
    s_test = pa.scalar(test_day, type=day_col.type)

    enc_tbl = ordered.filter(pc.less(day_col, s_align_emb))
    aln_tbl = ordered.filter(pc.and_(pc.greater_equal(day_col, s_align), pc.less(day_col, s_probe_emb)))
    prb_tbl = ordered.filter(pc.and_(pc.greater_equal(day_col, s_probe), pc.less(day_col, s_test_emb)))
    tst_tbl = ordered.filter(pc.greater_equal(day_col, s_test))
    if not enc_tbl.num_rows or not aln_tbl.num_rows or not prb_tbl.num_rows or not tst_tbl.num_rows:
        raise ValueError("One or more chronological cohorts are empty after the embargo")
    return enc_tbl, aln_tbl, prb_tbl, tst_tbl


def build_view_bow_vocab_arrow(
    token_lists: pa.Array | pa.ChunkedArray,
    sources: tuple[tuple[str, str, str, str, str, str], ...],
    exact_limit: int = EXACT_CODES,
) -> dict[str, int]:
    """Fit top-K exact BoW vocab on Arrow token lists plus one ``<family>:<rare>`` bucket per family."""
    counts = _value_counts_arrow(token_lists)
    common = sorted(counts, key=lambda tok: (-counts[tok], tok))[:exact_limit]
    vocab_tokens = common + [f"{family}:<rare>" for family, *_ in sources]
    return {tok: idx for idx, tok in enumerate(vocab_tokens)}


def raw_bow_features_arrow(
    token_lists: pa.Array | pa.ChunkedArray,
    hour_lists: pa.Array | pa.ChunkedArray,
    vocab: dict[str, int],
    sources: tuple[tuple[str, str, str, str, str, str], ...],
) -> FloatArray:
    """Build log1p bag-of-tokens + count + time-span features via Arrow C++ and CSR scatter."""
    n = len(token_lists)
    width = len(vocab)
    ordered = [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    enc_ids = encode_string_list_arrow(token_lists, ordered, unknown_id=-1)
    tok_csr = list_array_to_csr_torch(enc_ids)
    hr_csr = list_array_to_csr_torch(hour_lists)

    offsets = tok_csr.offsets.cpu().numpy().astype(np.int64)
    vals = tok_csr.values.cpu().numpy().astype(np.int64).copy()
    hrs = hr_csr.values.cpu().numpy().astype(np.float64)
    lens = offsets[1:] - offsets[:-1]
    row_ids = np.repeat(np.arange(n, dtype=np.int64), lens)

    unk_mask = vals < 0
    if np.any(unk_mask):
        flat_strs = token_lists.combine_chunks().values
        unk_strs = flat_strs.filter(pa.array(unk_mask))
        unk_ids = np.full(int(unk_mask.sum()), width - 1, dtype=np.int64)
        for family, *_ in sources:
            rare_id = vocab[f"{family}:<rare>"]
            hit = pc.starts_with(unk_strs, f"{family}:").to_numpy(zero_copy_only=False)
            unk_ids[hit] = rare_id
        vals[unk_mask] = unk_ids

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


def arrow_view_to_padded_tensors(
    token_lists: pa.Array | pa.ChunkedArray,
    hour_lists: pa.Array | pa.ChunkedArray,
    vocab: dict[str, int],
    *,
    max_len: int = MAX_LEN,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Tokenize Arrow string lists in C++ and slice zero-copy CSR tensors into padded training tensors."""
    pad_id = len(vocab)
    ordered_vocab = [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    encoded_ids = encode_string_list_arrow(token_lists, ordered_vocab, unknown_id=pad_id)
    tok_csr = list_array_to_csr_torch(encoded_ids)
    hr_csr = list_array_to_csr_torch(hour_lists)

    toks_i32, lens = tok_csr.slice_padded(max_len=max_len, pad_value=pad_id, tail=True)
    hours_raw, _ = hr_csr.slice_padded(max_len=max_len, pad_value=0.0, tail=True)
    toks = toks_i32.long()
    hours = hours_raw.float()

    dts = torch.zeros_like(hours)
    if max_len > 1:
        pos = torch.arange(max_len, dtype=torch.long).unsqueeze(0)
        valid_step = (pos >= 1) & (pos < lens.unsqueeze(1))
        diffs = (hours[:, 1:] - hours[:, :-1]).clamp(min=0.0)
        dts[:, 1:] = torch.where(valid_step[:, 1:], diffs, torch.zeros_like(diffs))
    last_idx = (lens - 1).clamp(min=0)
    spans = (hours[torch.arange(len(lens)), last_idx] - hours[:, 0]).clamp(min=0.0) / 72.0
    return toks, dts, spans, lens


def _sample_prefix_and_held_tensors(
    ft: Tensor,
    fd: Tensor,
    fl: Tensor,
    pad_id: int,
    vocab_size: int,
    rng: np.random.Generator,
) -> tuple[tuple[Tensor, Tensor, Tensor, Tensor], Tensor, Tensor]:
    """Sample causal prefix, true prefix span, held future token index, and log1p gap."""
    n, seq_len = ft.shape
    rel_h = torch.cumsum(fd, dim=1)
    col_idx = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    row_idx = torch.arange(n, dtype=torch.long)

    u1 = torch.from_numpy(rng.random(n)).float()
    u2 = torch.from_numpy(rng.random(n)).float()
    pl = torch.where(fl >= 2, (u1 * (fl - 1).float()).floor().long() + 1, torch.ones_like(fl))
    rem_len = (fl - pl).clamp(min=1)
    fpos = torch.where(fl >= 2, pl + (u2 * rem_len.float()).floor().long(), torch.zeros_like(fl)).clamp(max=seq_len - 1)

    keep_pref = col_idx < pl.unsqueeze(1)
    pt = torch.where(keep_pref, ft, torch.full_like(ft, pad_id))
    pd = torch.where(keep_pref, fd, torch.zeros_like(fd))
    last_pref = (pl - 1).clamp(min=0)
    last_full = (fl - 1).clamp(min=0)
    ps = (rel_h[row_idx, last_pref] - rel_h[:, 0]).clamp(min=0.0) / 72.0
    gaps = torch.log1p((rel_h[row_idx, last_full] - rel_h[row_idx, last_pref]).clamp(min=0.0))

    held_raw = ft[row_idx, fpos]
    held_idx = torch.where(held_raw < vocab_size, held_raw, torch.zeros_like(held_raw))
    return (pt, pd, ps, pl), held_idx, gaps


def _sample_dropped_tensors(
    ft: Tensor,
    fd: Tensor,
    fl: Tensor,
    pad_id: int,
    rng: np.random.Generator,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample random subset view with accurate true subset span."""
    n, seq_len = ft.shape
    rel_h = torch.cumsum(fd, dim=1)
    col_idx = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    keep = (torch.from_numpy(rng.random((n, seq_len))).float() >= DROP_RATE) & (col_idx < fl.unsqueeze(1))
    empty = ~keep.any(dim=1)
    if empty.any():
        keep[empty, 0] = True
    lt = torch.where(keep, ft, torch.full_like(ft, pad_id))
    ld = torch.where(keep, fd, torch.zeros_like(fd))
    ll = keep.sum(dim=1).clamp(min=1)
    min_h = torch.where(keep, rel_h, torch.full_like(rel_h, 1e9)).min(dim=1).values
    max_h = torch.where(keep, rel_h, torch.full_like(rel_h, -1e9)).max(dim=1).values
    ls = (max_h - min_h).clamp(min=0.0) / 72.0
    return lt, ld, ls, ll


def _train_single_arm_arrow(
    token_lists: pa.Array | pa.ChunkedArray,
    hour_lists: pa.Array | pa.ChunkedArray,
    vocab: dict[str, int],
    code_embs: Tensor,
    code_log_freqs: Tensor,
    arm: Literal["matched_admission", "same_observation", "shuffled_admission"],
    seed: int,
) -> tuple[HyperPlatonicEncoder, CompiledSchema, dict[str, float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = HyperPlatonicEncoder(
        text_dim=E5_DIM,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM,
    )
    predictor = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=96)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    pad_id = len(vocab)
    vocab_size = int(code_embs.shape[0])
    ft, fd, fs, fl = arrow_view_to_padded_tensors(token_lists, hour_lists, vocab, max_len=MAX_LEN)
    n = ft.shape[0]
    last_stats = {"total": 0.0, "jepa": 0.0, "mem": 0.0, "cov": 0.0, "sac": 0.0}

    for _epoch in range(EPOCHS):
        encoder.train()
        predictor.train()
        perm = torch.from_numpy(rng.permutation(n))
        if arm == "same_observation":
            lt, ld, ls, ll = _sample_dropped_tensors(ft, fd, fl, pad_id, rng)
            rt, rd, rs, rl = _sample_dropped_tensors(ft, fd, fl, pad_id, rng)
            for start in range(0, n, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                if idx.numel() < 8:
                    continue
                optimizer.zero_grad()
                schema = encoder.compile_schema(code_embs, code_log_freqs)
                zl = encoder(lt[idx], ld[idx], ls[idx], ll[idx], schema, pad_id)
                zr = encoder(rt[idx], rd[idx], rs[idx], rl[idx], schema, pad_id)
                loss, st = hyper_platonic_loss(
                    zl,
                    zr,
                    torch.cat((zl, zr), dim=0),
                    mem_weight=0.0,
                    cov_weight=0.05,
                    sac_weight=0.0,
                    norm_weight=0.02,
                    var_weight=0.0,
                    mean_weight=0.0,
                    reg_mode="weak",
                    jepa_mode="infonce",
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 1.0)
                optimizer.step()
                last_stats = st
        else:
            (pt, pd, ps, pl), held_idx, gaps = _sample_prefix_and_held_tensors(
                ft, fd, fl, pad_id, vocab_size, rng
            )
            tft, tfd, tfs, tfl = ft, fd, fs, fl
            theld, tgaps = held_idx, gaps
            if arm == "shuffled_admission":
                order = rng.permutation(n)
                deranged = np.empty_like(order)
                deranged[order] = np.roll(order, 1)
                d_t = torch.from_numpy(deranged)
                tft, tfd, tfs, tfl = ft[d_t], fd[d_t], fs[d_t], fl[d_t]
                theld, tgaps = held_idx[d_t], gaps[d_t]

            for start in range(0, n, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                if idx.numel() < 8:
                    continue
                optimizer.zero_grad()
                schema = encoder.compile_schema(code_embs, code_log_freqs)
                zp, mem_p = encoder.encode_with_memory(pt[idx], pd[idx], ps[idx], pl[idx], schema, pad_id)
                zf = encoder(tft[idx], tfd[idx], tfs[idx], tfl[idx], schema, pad_id)
                z_hat = predictor(zp, tgaps[idx])
                h_tok = theld[idx]
                loss, st = hyper_platonic_loss(
                    z_hat,
                    zf,
                    torch.cat((zp, zf), dim=0),
                    mem_state=mem_p,
                    held_keys=schema.codebook.keys[h_tok],
                    codebook_values=schema.codebook.values,
                    held_indices=h_tok,
                    mem_weight=0.5,
                    cov_weight=0.05,
                    sac_weight=0.0,
                    norm_weight=0.02,
                    var_weight=0.0,
                    mean_weight=0.0,
                    reg_mode="weak",
                    jepa_mode="infonce",
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 1.0)
                optimizer.step()
                last_stats = st

    encoder.eval()
    with torch.inference_mode():
        final_schema = encoder.compile_schema(code_embs, code_log_freqs)
    return encoder, final_schema, last_stats


def _train_paired_multimodal_arrow(
    va_tokens: pa.Array | pa.ChunkedArray,
    va_hours: pa.Array | pa.ChunkedArray,
    vb_tokens: pa.Array | pa.ChunkedArray,
    vb_hours: pa.Array | pa.ChunkedArray,
    vocab_a: dict[str, int],
    vocab_b: dict[str, int],
    embs_a: Tensor,
    embs_b: Tensor,
    freqs_a: Tensor,
    freqs_b: Tensor,
    seed: int,
) -> tuple[
    HyperPlatonicEncoder,
    HyperPlatonicEncoder,
    CompiledSchema,
    CompiledSchema,
    dict[str, float],
]:
    """Jointly train View A and View B HP-JEPA encoders directly from zero-copy Arrow tensors."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc_a = HyperPlatonicEncoder(text_dim=E5_DIM, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM)
    enc_b = HyperPlatonicEncoder(text_dim=E5_DIM, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM)
    pred_a = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=96)
    pred_b = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=96)
    pred_ab = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=96)
    pred_ba = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=96)

    params = (
        list(enc_a.parameters())
        + list(enc_b.parameters())
        + list(pred_a.parameters())
        + list(pred_b.parameters())
        + list(pred_ab.parameters())
        + list(pred_ba.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pad_a, pad_b = len(vocab_a), len(vocab_b)
    vocab_size_a, vocab_size_b = int(embs_a.shape[0]), int(embs_b.shape[0])

    fta, fda, fsa, fla = arrow_view_to_padded_tensors(va_tokens, va_hours, vocab_a, max_len=MAX_LEN)
    ftb, fdb, fsb, flb = arrow_view_to_padded_tensors(vb_tokens, vb_hours, vocab_b, max_len=MAX_LEN)
    n = fta.shape[0]
    last_a = {"total": 0.0}
    last_b = {"total": 0.0}

    for _epoch in range(EPOCHS):
        enc_a.train()
        enc_b.train()
        (pta, pda, psa, pla), held_a, gap_a = _sample_prefix_and_held_tensors(
            fta, fda, fla, pad_a, vocab_size_a, rng
        )
        (ptb, pdb, psb, plb), held_b, gap_b = _sample_prefix_and_held_tensors(
            ftb, fdb, flb, pad_b, vocab_size_b, rng
        )
        perm = torch.from_numpy(rng.permutation(n))
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            if idx.numel() < 8:
                continue
            optimizer.zero_grad()
            sch_a = enc_a.compile_schema(embs_a, freqs_a)
            sch_b = enc_b.compile_schema(embs_b, freqs_b)

            zpa, mem_a = enc_a.encode_with_memory(pta[idx], pda[idx], psa[idx], pla[idx], sch_a, pad_a)
            zpb, mem_b = enc_b.encode_with_memory(ptb[idx], pdb[idx], psb[idx], plb[idx], sch_b, pad_b)
            zfa = enc_a(fta[idx], fda[idx], fsa[idx], fla[idx], sch_a, pad_a)
            zfb = enc_b(ftb[idx], fdb[idx], fsb[idx], flb[idx], sch_b, pad_b)

            ha_tok = held_a[idx]
            hb_tok = held_b[idx]
            loss_a, st_a = hyper_platonic_loss(
                pred_a(zpa, gap_a[idx]),
                zfa,
                torch.cat((zpa, zfa), dim=0),
                mem_state=mem_a,
                held_keys=sch_a.codebook.keys[ha_tok],
                codebook_values=sch_a.codebook.values,
                held_indices=ha_tok,
                mem_weight=0.5,
                cov_weight=0.05,
                sac_weight=0.0,
                norm_weight=0.02,
                var_weight=0.0,
                mean_weight=0.0,
                reg_mode="weak",
                jepa_mode="infonce",
            )
            loss_b, st_b = hyper_platonic_loss(
                pred_b(zpb, gap_b[idx]),
                zfb,
                torch.cat((zpb, zfb), dim=0),
                mem_state=mem_b,
                held_keys=sch_b.codebook.keys[hb_tok],
                codebook_values=sch_b.codebook.values,
                held_indices=hb_tok,
                mem_weight=0.5,
                cov_weight=0.05,
                sac_weight=0.0,
                norm_weight=0.02,
                var_weight=0.0,
                mean_weight=0.0,
                reg_mode="weak",
                jepa_mode="infonce",
            )
            zeros = torch.zeros_like(gap_a[idx])
            u_ab = F.normalize(pred_ab(zfa, zeros), dim=-1, eps=1e-6)
            u_ba = F.normalize(pred_ba(zfb, zeros), dim=-1, eps=1e-6)
            ua = F.normalize(zfa, dim=-1, eps=1e-6)
            ub = F.normalize(zfb, dim=-1, eps=1e-6)
            labels = torch.arange(len(ua), device=ua.device)
            logits_ab = (u_ab @ ub.t()) / 0.15
            logits_ba = (u_ba @ ua.t()) / 0.15
            cross_ab = 0.5 * (F.cross_entropy(logits_ab, labels) + F.cross_entropy(logits_ab.t(), labels))
            cross_ba = 0.5 * (F.cross_entropy(logits_ba, labels) + F.cross_entropy(logits_ba.t(), labels))

            loss = loss_a + loss_b + 0.5 * (cross_ab + cross_ba)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            last_a = st_a
            last_b = st_b

    enc_a.eval()
    enc_b.eval()
    with torch.inference_mode():
        final_a = enc_a.compile_schema(embs_a, freqs_a)
        final_b = enc_b.compile_schema(embs_b, freqs_b)
    return enc_a, enc_b, final_a, final_b, {"loss_a": last_a["total"], "loss_b": last_b["total"]}


def fit_zca(x_train: FloatArray, reg: float = ZCA_REG) -> tuple[FloatArray, FloatArray]:
    """Fit centering mean and regularized ZCA whitening matrix on encoder split only."""
    mu = x_train.mean(axis=0, keepdims=True)
    xc = x_train - mu
    cov = (xc.T @ xc) / float(len(xc))
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + reg)
    zca = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mu, zca


def _evaluate_arm_metrics(
    res_a_enc: HyperEncodingResult,
    res_b_enc: HyperEncodingResult,
    res_a_aln: HyperEncodingResult,
    res_b_aln: HyperEncodingResult,
    res_a_prb: HyperEncodingResult,
    res_b_prb: HyperEncodingResult,
    res_a_tst: HyperEncodingResult,
    res_b_tst: HyperEncodingResult,
    bow_a: tuple[FloatArray, FloatArray],
    bow_b: tuple[FloatArray, FloatArray],
    y_probe: FloatArray,
    y_test: FloatArray,
    probe_perm: IntArray,
) -> tuple[dict[str, float], tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]]:
    za_enc_raw = res_a_enc.directions.numpy().astype(np.float64)
    zb_enc_raw = res_b_enc.directions.numpy().astype(np.float64)
    za_align_raw = res_a_aln.directions.numpy().astype(np.float64)
    zb_align_raw = res_b_aln.directions.numpy().astype(np.float64)
    za_probe_raw = res_a_prb.directions.numpy().astype(np.float64)
    zb_probe_raw = res_b_prb.directions.numpy().astype(np.float64)
    za_test_raw = res_a_tst.directions.numpy().astype(np.float64)
    zb_test_raw = res_b_tst.directions.numpy().astype(np.float64)

    mu_a, zca_a = fit_zca(za_enc_raw)
    mu_b, zca_b = fit_zca(zb_enc_raw)

    za_align = (za_align_raw - mu_a) @ zca_a
    zb_align = (zb_align_raw - mu_b) @ zca_b
    za_probe = (za_probe_raw - mu_a) @ zca_a
    zb_probe = (zb_probe_raw - mu_b) @ zca_b
    za_test = (za_test_raw - mu_a) @ zca_a
    zb_test = (zb_test_raw - mu_b) @ zca_b

    rotation = fit_rotation(zb_align, za_align)
    aligned_b_test = zb_test @ rotation
    aligned_a_test = za_test @ rotation.T

    metrics: dict[str, float] = {
        "alignment_rmse": float(np.sqrt(np.square(za_test - aligned_b_test).mean())),
        "effective_rank_a": float(effective_rank(res_a_tst.embeddings)),
        "effective_rank_b": float(effective_rank(res_b_tst.embeddings)),
    }
    metrics.update(retrieval_metrics(aligned_b_test, za_test))

    y_bin_probe = (y_probe >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)
    y_bin_test = (y_test >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)
    bow_a_probe, bow_a_test = bow_a
    bow_b_probe, bow_b_test = bow_b

    budgets: list[tuple[str, IntArray]] = [(str(b), probe_perm[:b]) for b in LABEL_BUDGETS]
    budgets.append(("full", np.arange(len(y_probe), dtype=np.int64)))

    for label, idx in budgets:
        yp = y_probe[idx]
        ybp = y_bin_probe[idx]
        metrics[f"median_mae_{label}"] = float(np.mean(np.abs(y_test - np.median(yp))))
        metrics[f"a_to_b_mae_{label}"] = _predict_mae(za_probe[idx], yp, aligned_b_test, y_test)
        metrics[f"b_to_a_mae_{label}"] = _predict_mae(zb_probe[idx], yp, aligned_a_test, y_test)
        metrics[f"a_to_a_mae_{label}"] = _predict_mae(za_probe[idx], yp, za_test, y_test)
        metrics[f"b_to_b_mae_{label}"] = _predict_mae(zb_probe[idx], yp, zb_test, y_test)
        metrics[f"raw_bow_a_mae_{label}"] = _predict_mae(bow_a_probe[idx], yp, bow_a_test, y_test)
        metrics[f"raw_bow_b_mae_{label}"] = _predict_mae(bow_b_probe[idx], yp, bow_b_test, y_test)

        metrics[f"a_to_b_auc_{label}"] = _predict_auc(za_probe[idx], ybp, aligned_b_test, y_bin_test)
        metrics[f"b_to_a_auc_{label}"] = _predict_auc(zb_probe[idx], ybp, aligned_a_test, y_bin_test)
        metrics[f"a_to_a_auc_{label}"] = _predict_auc(za_probe[idx], ybp, za_test, y_bin_test)
        metrics[f"b_to_b_auc_{label}"] = _predict_auc(zb_probe[idx], ybp, zb_test, y_bin_test)
        metrics[f"raw_bow_a_auc_{label}"] = _predict_auc(bow_a_probe[idx], ybp, bow_a_test, y_bin_test)
        metrics[f"raw_bow_b_auc_{label}"] = _predict_auc(bow_b_probe[idx], ybp, bow_b_test, y_bin_test)

    return metrics, (mu_a, zca_a, mu_b, zca_b, rotation)


def _evaluate_cross_hospital_arm_arrow(
    enc_a: HyperPlatonicEncoder,
    enc_b: HyperPlatonicEncoder,
    target_embs_a: Tensor,
    target_freqs_a: Tensor,
    target_vocab_a: dict[str, int],
    target_embs_b: Tensor,
    target_freqs_b: Tensor,
    target_vocab_b: dict[str, int],
    cnu_vocab_b: dict[str, int],
    target_tbl: pa.Table,
    transform: tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray],
    za_probe_whitened: FloatArray,
    zb_probe_whitened: FloatArray,
    y_probe: FloatArray,
    seed: int,
) -> dict[str, float]:
    """Compile target hospital schema in one forward pass and run zero-shot Arrow evaluation."""
    _, zca_a, _, zca_b, rotation = transform
    y_bin_probe = (y_probe >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)
    w_los_a, b_los_a = _ridge_head(za_probe_whitened, np.log1p(y_probe))
    w_los_b, b_los_b = _ridge_head(zb_probe_whitened, np.log1p(y_probe))
    w_auc_a, b_auc_a = fit_logistic_head(za_probe_whitened, y_bin_probe)
    w_auc_b, b_auc_b = fit_logistic_head(zb_probe_whitened, y_bin_probe)

    enc_a.eval()
    enc_b.eval()
    with torch.inference_mode():
        t_schema_a = enc_a.compile_schema(target_embs_a, target_freqs_a)
        t_schema_b = enc_b.compile_schema(target_embs_b, target_freqs_b)

    res_a_all = enc_a.encode_arrow(
        target_tbl["va_tokens"], target_tbl["va_hours"], target_vocab_a, t_schema_a, max_len=MAX_LEN
    )
    res_b_all = enc_b.encode_arrow(
        target_tbl["vb_tokens"], target_tbl["vb_hours"], target_vocab_b, t_schema_b, max_len=MAX_LEN
    )

    za_raw = res_a_all.directions.numpy().astype(np.float64)
    zb_raw = res_b_all.directions.numpy().astype(np.float64)
    # Unsupervised target-cohort mean centering (zero target labels touched).
    za_all = (za_raw - za_raw.mean(axis=0, keepdims=True)) @ zca_a
    zb_all = (zb_raw - zb_raw.mean(axis=0, keepdims=True)) @ zca_b
    aligned_b_all = zb_all @ rotation

    y_all = arrow_array_to_numpy(target_tbl["rem_days"]).astype(np.float64)
    y_bin_all = (y_all >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)

    n_target = target_tbl.num_rows
    cut = int(n_target * 0.70)
    rng = np.random.default_rng(seed)
    sup_idx = rng.permutation(cut)[:128]
    cnu_bow_b = raw_bow_features_arrow(target_tbl["vb_tokens"], target_tbl["vb_hours"], cnu_vocab_b, VIEW_B_SOURCES)
    native_vocab_b = build_view_bow_vocab_arrow(target_tbl["vb_tokens"].slice(0, cut), VIEW_B_SOURCES)
    native_bow_b = raw_bow_features_arrow(
        target_tbl["vb_tokens"], target_tbl["vb_hours"], native_vocab_b, VIEW_B_SOURCES
    )

    preds_aa = np.expm1(np.clip(za_all @ w_los_a + b_los_a, 0.0, 20.0))
    preds_bb = np.expm1(np.clip(zb_all @ w_los_b + b_los_b, 0.0, 20.0))
    preds_ab = np.expm1(np.clip(aligned_b_all @ w_los_a + b_los_a, 0.0, 20.0))

    scores_aa = za_all @ w_auc_a + b_auc_a
    scores_bb = zb_all @ w_auc_b + b_auc_b
    scores_ab = aligned_b_all @ w_auc_a + b_auc_a
    ret_holdout = retrieval_metrics(aligned_b_all[cut:], za_all[cut:])

    return {
        "n_target": float(n_target),
        "n_holdout": float(n_target - cut),
        "zeroshot_alignment_rmse_all": float(np.sqrt(np.square(za_all - aligned_b_all).mean())),
        "zeroshot_b_to_a_mrr_holdout": ret_holdout["b_to_a_mrr"],
        "zeroshot_a_to_b_mrr_holdout": ret_holdout["a_to_b_mrr"],
        "zeroshot_chance_mrr_holdout": ret_holdout["chance_mrr"],
        "zeroshot_a_to_a_mae_all": float(np.mean(np.abs(y_all - preds_aa))),
        "zeroshot_a_to_a_auc_all": roc_auc(y_bin_all, scores_aa),
        "zeroshot_b_to_b_mae_all": float(np.mean(np.abs(y_all - preds_bb))),
        "zeroshot_b_to_b_auc_all": roc_auc(y_bin_all, scores_bb),
        "zeroshot_a_to_b_mae_all": float(np.mean(np.abs(y_all - preds_ab))),
        "zeroshot_a_to_b_auc_all": roc_auc(y_bin_all, scores_ab),
        "target_median_mae_all": float(np.mean(np.abs(y_all - np.median(y_all)))),
        "zeroshot_b_to_b_mae_holdout": float(np.mean(np.abs(y_all[cut:] - preds_bb[cut:]))),
        "zeroshot_b_to_b_auc_holdout": roc_auc(y_bin_all[cut:], scores_bb[cut:]),
        "zeroshot_a_to_b_mae_holdout": float(np.mean(np.abs(y_all[cut:] - preds_ab[cut:]))),
        "zeroshot_a_to_b_auc_holdout": roc_auc(y_bin_all[cut:], scores_ab[cut:]),
        "target_median_mae_holdout": float(np.mean(np.abs(y_all[cut:] - np.median(y_all[:cut])))),
        "target_cnu_bow_b_mae_128_holdout": _predict_mae(
            cnu_bow_b[sup_idx], y_all[sup_idx], cnu_bow_b[cut:], y_all[cut:]
        ),
        "target_cnu_bow_b_auc_128_holdout": _predict_auc(
            cnu_bow_b[sup_idx], y_bin_all[sup_idx], cnu_bow_b[cut:], y_bin_all[cut:]
        ),
        "target_native_bow_b_mae_128_holdout": _predict_mae(
            native_bow_b[sup_idx], y_all[sup_idx], native_bow_b[cut:], y_all[cut:]
        ),
        "target_native_bow_b_auc_128_holdout": _predict_auc(
            native_bow_b[sup_idx], y_bin_all[sup_idx], native_bow_b[cut:], y_bin_all[cut:]
        ),
    }


def _compute_evt_scft_telemetry(
    res_a_enc: HyperEncodingResult,
    res_b_enc: HyperEncodingResult,
    res_a_prb: HyperEncodingResult,
    res_b_prb: HyperEncodingResult,
    res_a_tst: HyperEncodingResult,
    res_b_tst: HyperEncodingResult,
    transform: tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray],
    y_probe: FloatArray,
    y_test: FloatArray,
    y_target: FloatArray | None = None,
    seed: int = 42,
) -> tuple[dict[str, object], tuple[FloatArray, FloatArray, FloatArray]]:
    """Compute Taleb SCFT tail diagnostics, EVT anomaly calibration, and Empirical-Bayes GPD scoring."""
    mu_a, zca_a, mu_b, zca_b, rotation = transform

    def cross_disagree(da: FloatArray, db: FloatArray) -> FloatArray:
        zw_a = (da - mu_a) @ zca_a
        zw_b = ((db - mu_b) @ zca_b) @ rotation
        return np.asarray(np.linalg.norm(zw_a - zw_b, axis=1), dtype=np.float64)

    dir_a_enc = res_a_enc.directions.numpy().astype(np.float64)
    dir_b_enc = res_b_enc.directions.numpy().astype(np.float64)
    dir_a_prb = res_a_prb.directions.numpy().astype(np.float64)
    dir_b_prb = res_b_prb.directions.numpy().astype(np.float64)
    dir_a_tst = res_a_tst.directions.numpy().astype(np.float64)
    dir_b_tst = res_b_tst.directions.numpy().astype(np.float64)

    disagree_prb = cross_disagree(dir_a_prb, dir_b_prb)
    disagree_tst = cross_disagree(dir_a_tst, dir_b_tst)

    surp_a_prb = res_a_prb.max_surprise.numpy().astype(np.float64)
    surp_b_prb = res_b_prb.max_surprise.numpy().astype(np.float64)
    surp_a_tst = res_a_tst.max_surprise.numpy().astype(np.float64)
    surp_b_tst = res_b_tst.max_surprise.numpy().astype(np.float64)
    tot_surp_prb = surp_a_prb + surp_b_prb
    tot_surp_tst = surp_a_tst + surp_b_tst

    rad_a_prb = res_a_prb.radial_energy.numpy().astype(np.float64)
    rad_b_prb = res_b_prb.radial_energy.numpy().astype(np.float64)
    rad_a_tst = res_a_tst.radial_energy.numpy().astype(np.float64)
    rad_b_tst = res_b_tst.radial_energy.numpy().astype(np.float64)
    tot_rad_prb = np.log1p(rad_a_prb) + np.log1p(rad_b_prb)
    tot_rad_tst = np.log1p(rad_a_tst) + np.log1p(rad_b_tst)

    _, knn_a_prb = spherical_knn_anomaly_scores(dir_a_enc, dir_a_prb, k=15)
    _, knn_b_prb = spherical_knn_anomaly_scores(dir_b_enc, dir_b_prb, k=15)
    _, knn_a_tst = spherical_knn_anomaly_scores(dir_a_enc, dir_a_tst, k=15)
    _, knn_b_tst = spherical_knn_anomaly_scores(dir_b_enc, dir_b_tst, k=15)
    tot_knn_prb = knn_a_prb + knn_b_prb
    tot_knn_tst = knn_a_tst + knn_b_tst

    u95_probe = float(np.quantile(y_probe, 0.95))
    ext_y_prb = (y_probe > u95_probe).astype(np.float64)
    ext_y_tst = (y_test > u95_probe).astype(np.float64)
    base_ext_rate = float(ext_y_tst.mean())

    evt_dis = evt_calibrate_scores(disagree_prb, disagree_tst, threshold_quantile=0.95)
    evt_sur = evt_calibrate_scores(tot_surp_prb, tot_surp_tst, threshold_quantile=0.95)
    evt_rad = evt_calibrate_scores(tot_rad_prb, tot_rad_tst, threshold_quantile=0.95)
    evt_knn = evt_calibrate_scores(tot_knn_prb, tot_knn_tst, threshold_quantile=0.95)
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

    def _det_row(name: str, res: Any) -> dict[str, object]:
        row: dict[str, object] = {
            "detector": name,
            "gpd_xi": float(res.xi),
            "gpd_sigma": float(res.sigma),
            "base_extreme_rate_p95": base_ext_rate,
        }
        for p_cut in (0.05, 0.01):
            mask = res.exceedance_probs <= p_cut
            n_flag = int(mask.sum())
            rate = float(ext_y_tst[mask].mean()) if n_flag > 0 else 0.0
            row[f"n_flagged_p{p_cut}"] = n_flag
            row[f"extreme_lift_p{p_cut}"] = rate / max(base_ext_rate, 1e-9)
        return row

    # Empirical-Bayes ConditionalGPDHead on Angular-Radial + Surprise + Cross-view Disagreement
    x_prb = np.column_stack(
        [dir_a_prb, dir_b_prb, np.log1p(rad_a_prb), np.log1p(rad_b_prb), surp_a_prb, surp_b_prb, disagree_prb]
    )
    x_tst = np.column_stack(
        [dir_a_tst, dir_b_tst, np.log1p(rad_a_tst), np.log1p(rad_b_tst), surp_a_tst, surp_b_tst, disagree_tst]
    )
    gpd_head = fit_conditional_gpd_head(x_prb, y_probe, threshold_quantile=0.90, epochs=120, seed=seed)
    gpd_preds = gpd_head.predict(x_tst)
    u90 = float(gpd_head.threshold)
    exc_mask = y_test > u90
    if np.any(exc_mask):
        exc = y_test[exc_mask] - u90
        sig = gpd_preds["sigma"][exc_mask]
        xi = gpd_preds["xi"][exc_mask]
        cond_nll = float(np.mean(np.log(sig) + (1.0 + 1.0 / xi) * np.log1p(xi * exc / sig)))
        uncond_fit = fit_gpd_mle(y_probe[y_probe > u90] - u90, threshold=u90, tail_fraction=0.10)
        uncond_nll = float(
            np.mean(
                np.log(uncond_fit.sigma)
                + (1.0 + 1.0 / uncond_fit.xi) * np.log1p(uncond_fit.xi * exc / uncond_fit.sigma)
            )
        )
    else:
        cond_nll = 0.0
        uncond_nll = 0.0

    total_mass = float(np.sum(y_test))
    order = np.argsort(-gpd_preds["expected_tail_excess"])
    k5 = max(1, int(0.05 * len(y_test)))
    top5_cap = float(np.sum(y_test[order[:k5]]) / max(total_mass, 1e-9))

    def _prof_summary(arr: FloatArray) -> dict[str, object]:
        prof = tail_profile(arr, seed=seed)
        h95 = next((h for h in prof.hill_estimates if abs(h.quantile - 0.95) < 1e-6), prof.hill_estimates[-1])
        return {
            "n": prof.n,
            "median": prof.median,
            "mean": prof.mean,
            "p95": prof.p95,
            "p99": prof.p99,
            "hill_alpha_p95": h95.alpha,
            "gpd_xi_p95": prof.gpd_p95.xi,
            "kappa_100": prof.kappa_100,
            "top1pct_empirical_share": prof.top_1pct_empirical_share,
            "regime": prof.regime,
        }

    telemetry: dict[str, object] = {
        "cnu_test_tail_profile": _prof_summary(y_test),
        "target_tail_profile": _prof_summary(y_target) if y_target is not None and y_target.size > 0 else None,
        "detectors": [
            _det_row("cross_view_disagreement", evt_dis),
            _det_row("fast_weight_surprise", evt_sur),
            _det_row("radial_tail_energy", evt_rad),
            _det_row("spherical_knn_density", evt_knn),
            _det_row("routed_evt_ensemble", routed_ens.evt),
        ],
        "routed_evt_weights": routed_ens.weights,
        "conditional_gpd_head": {
            "u90": u90,
            "u95": u95_probe,
            "exceed_p90_auc": roc_auc((y_test > u90).astype(np.int64), gpd_preds["exceed_prob"]),
            "exceed_p95_auc": roc_auc((y_test > u95_probe).astype(np.int64), gpd_preds["expected_tail_excess"]),
            "top5pct_lift": (top5_cap / 0.05),
            "gpd_nll": cond_nll,
            "unconditional_gpd_nll": uncond_nll,
        },
    }
    arrays = (
        np.asarray(routed_ens.evt.surprise_bits, dtype=np.float64),
        np.asarray(routed_ens.evt.exceedance_probs, dtype=np.float64),
        np.asarray(gpd_preds["exceed_prob"], dtype=np.float64),
    )
    return telemetry, arrays


def export_hyper_encodings_arrow_ipc(
    path: Path,
    encoding_a: HyperEncodingResult,
    encoding_b: HyperEncodingResult,
    *,
    rem_days: FloatArray,
    evt_surprise_bits: FloatArray,
    evt_p_values: FloatArray,
    tail_exceed_probs: FloatArray,
    source: str = SOURCE,
) -> Path:
    """Export anonymous Angular-Radial + fast-weight surprise + EVT telemetry to uncompressed Arrow IPC."""
    n = len(rem_days)
    entity_ids = [f"{source}/test_{i}" for i in range(n)]
    dir_a_np = np.ascontiguousarray(encoding_a.directions.detach().cpu().numpy(), dtype=np.float32)
    dir_b_np = np.ascontiguousarray(encoding_b.directions.detach().cpu().numpy(), dtype=np.float32)

    table = pa.table(
        {
            "entity_id": pa.array(entity_ids, type=pa.string()),
            "rem_days": pa.array(np.asarray(rem_days, dtype=np.float32), type=pa.float32()),
            "view_a_dir": numpy_to_fixed_size_list(dir_a_np),
            "view_b_dir": numpy_to_fixed_size_list(dir_b_np),
            "radial_energy_a": pa.array(encoding_a.radial_energy.detach().cpu().numpy().astype(np.float32)),
            "radial_energy_b": pa.array(encoding_b.radial_energy.detach().cpu().numpy().astype(np.float32)),
            "max_surprise_a": pa.array(encoding_a.max_surprise.detach().cpu().numpy().astype(np.float32)),
            "max_surprise_b": pa.array(encoding_b.max_surprise.detach().cpu().numpy().astype(np.float32)),
            "mean_surprise_a": pa.array(encoding_a.mean_surprise.detach().cpu().numpy().astype(np.float32)),
            "mean_surprise_b": pa.array(encoding_b.mean_surprise.detach().cpu().numpy().astype(np.float32)),
            "spike_step_a": pa.array(encoding_a.spike_step.detach().cpu().numpy().astype(np.int64)),
            "spike_step_b": pa.array(encoding_b.spike_step.detach().cpu().numpy().astype(np.int64)),
            "evt_surprise_bits": pa.array(np.asarray(evt_surprise_bits, dtype=np.float32)),
            "evt_p_value": pa.array(np.asarray(evt_p_values, dtype=np.float32)),
            "tail_exceed_prob": pa.array(np.asarray(tail_exceed_probs, dtype=np.float32)),
        }
    )
    write_arrow_ipc(table, path)
    return path


def push_hospital_encodings_to_mycelia(
    encoding: HyperEncodingResult,
    *,
    source: str = SOURCE,
    collection: str = "hospital_hyper_platonic",
    evt_surprise_bits: FloatArray | None = None,
    evt_p_values: FloatArray | None = None,
    tail_exceed_probs: FloatArray | None = None,
    store: Any | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Stream anonymous ``HyperEncodingResult`` directions + EVT telemetry to Mycelia over Arrow Flight."""
    n = int(encoding.embeddings.shape[0])
    entity_ids = [f"{source}/test_{i}" for i in range(n)]
    if store is None:
        from event_jepa_cube.mycelia_store import MyceliaStore

        base_cfg = load_bridge_config()
        cfg = BridgeConfig(
            base_url=base_cfg.base_url,
            api_key=base_cfg.api_key,
            namespace=base_cfg.namespace,
            collection=collection,
            filter_tag="hyper_platonic_hospital",
            batch_size=base_cfg.batch_size,
            graph_path="",
            weights_path="",
            tenant_id=base_cfg.tenant_id,
            repo=base_cfg.repo,
            rev=base_cfg.rev,
            key_types=base_cfg.key_types,
        )
        store_obj: Any = MyceliaStore(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            namespace=cfg.namespace,
            vector_ingest_transport="flight",
        )
    else:
        cfg = BridgeConfig(
            base_url="http://localhost:8000",
            api_key="",
            namespace="hospital",
            collection=collection,
            filter_tag="hyper_platonic_hospital",
            batch_size=512,
            graph_path="",
            weights_path="",
            tenant_id=None,
            repo=None,
            rev=None,
            key_types=frozenset(),
        )
        store_obj = store

    return push_hyper_encodings_to_mycelia(
        store_obj,
        cfg,
        entity_ids,
        encoding,
        use_directions=True,
        evt_surprise_bits=evt_surprise_bits,
        evt_exceedance_probs=evt_p_values,
        tail_exceed_probs=tail_exceed_probs,
        verify=verify,
    )


def run_seed(
    enc_tbl: pa.Table,
    aln_tbl: pa.Table,
    prb_tbl: pa.Table,
    tst_tbl: pa.Table,
    vocab_a: dict[str, int],
    vocab_b: dict[str, int],
    embs_a: Tensor,
    embs_b: Tensor,
    freqs_a: Tensor,
    freqs_b: Tensor,
    bow_vocab_b: dict[str, int],
    bow_a: tuple[FloatArray, FloatArray],
    bow_b: tuple[FloatArray, FloatArray],
    target_tbl: pa.Table | None,
    target_vocab_a: dict[str, int],
    target_vocab_b: dict[str, int],
    target_embs_a: Tensor,
    target_embs_b: Tensor,
    target_freqs_a: Tensor,
    target_freqs_b: Tensor,
    seed: int,
    *,
    capture_canonical_artifacts: bool = False,
) -> tuple[ArmResult, dict[str, Any] | None]:
    """Run all four HyperPlatonic-JEPA arms for a single seed."""
    y_probe = arrow_array_to_numpy(prb_tbl["rem_days"]).astype(np.float64)
    y_test = arrow_array_to_numpy(tst_tbl["rem_days"]).astype(np.float64)
    rng = np.random.default_rng(seed)
    probe_perm = rng.permutation(prb_tbl.num_rows).astype(np.int64)

    arm_metrics: dict[str, dict[str, float]] = {}
    cross_metrics: dict[str, dict[str, float]] = {}
    canonical: dict[str, Any] | None = None

    for arm in ARMS:
        print(f"Training HyperPlatonic seed={seed} arm={arm}", file=sys.stderr, flush=True)
        if arm == "paired_multimodal":
            enc_a, enc_b, sch_a, sch_b, tr_stats = _train_paired_multimodal_arrow(
                enc_tbl["va_tokens"],
                enc_tbl["va_hours"],
                enc_tbl["vb_tokens"],
                enc_tbl["vb_hours"],
                vocab_a,
                vocab_b,
                embs_a,
                embs_b,
                freqs_a,
                freqs_b,
                seed,
            )
            train_scalars = {"train_loss_a": tr_stats["loss_a"], "train_loss_b": tr_stats["loss_b"]}
        else:
            enc_a, sch_a, st_a = _train_single_arm_arrow(
                enc_tbl["va_tokens"], enc_tbl["va_hours"], vocab_a, embs_a, freqs_a, arm, seed
            )
            enc_b, sch_b, st_b = _train_single_arm_arrow(
                enc_tbl["vb_tokens"], enc_tbl["vb_hours"], vocab_b, embs_b, freqs_b, arm, seed + 1000
            )
            train_scalars = {
                "train_loss_a": st_a["total"],
                "train_loss_b": st_b["total"],
                "train_mem_a": st_a["mem"],
                "train_mem_b": st_b["mem"],
            }

        res_a_enc = enc_a.encode_arrow(enc_tbl["va_tokens"], enc_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
        res_b_enc = enc_b.encode_arrow(enc_tbl["vb_tokens"], enc_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)
        res_a_aln = enc_a.encode_arrow(aln_tbl["va_tokens"], aln_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
        res_b_aln = enc_b.encode_arrow(aln_tbl["vb_tokens"], aln_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)
        res_a_prb = enc_a.encode_arrow(prb_tbl["va_tokens"], prb_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
        res_b_prb = enc_b.encode_arrow(prb_tbl["vb_tokens"], prb_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)
        res_a_tst = enc_a.encode_arrow(tst_tbl["va_tokens"], tst_tbl["va_hours"], vocab_a, sch_a, max_len=MAX_LEN)
        res_b_tst = enc_b.encode_arrow(tst_tbl["vb_tokens"], tst_tbl["vb_hours"], vocab_b, sch_b, max_len=MAX_LEN)

        metrics, transform = _evaluate_arm_metrics(
            res_a_enc,
            res_b_enc,
            res_a_aln,
            res_b_aln,
            res_a_prb,
            res_b_prb,
            res_a_tst,
            res_b_tst,
            bow_a,
            bow_b,
            y_probe,
            y_test,
            probe_perm,
        )
        metrics.update(train_scalars)
        arm_metrics[arm] = metrics

        if capture_canonical_artifacts and arm == "matched_admission":
            canonical = {
                "res_a_enc": res_a_enc,
                "res_b_enc": res_b_enc,
                "res_a_prb": res_a_prb,
                "res_b_prb": res_b_prb,
                "res_a_tst": res_a_tst,
                "res_b_tst": res_b_tst,
                "transform": transform,
                "y_probe": y_probe,
                "y_test": y_test,
            }

        if arm in ("matched_admission", "paired_multimodal") and target_tbl is not None and target_tbl.num_rows > 0:
            mu_a, zca_a, mu_b, zca_b, _ = transform
            za_probe_w = (res_a_prb.directions.numpy().astype(np.float64) - mu_a) @ zca_a
            zb_probe_w = (res_b_prb.directions.numpy().astype(np.float64) - mu_b) @ zca_b
            cross_metrics[arm] = _evaluate_cross_hospital_arm_arrow(
                enc_a,
                enc_b,
                target_embs_a,
                target_freqs_a,
                target_vocab_a,
                target_embs_b,
                target_freqs_b,
                target_vocab_b,
                bow_vocab_b,
                target_tbl,
                transform,
                za_probe_w,
                zb_probe_w,
                y_probe,
                seed,
            )

    return {"arms": arm_metrics, "cross_hospital": cross_metrics}, canonical


def benchmark(
    db_path: Path,
    source: str = SOURCE,
    target_source: str = TARGET_SOURCE,
    *,
    export_arrow_ipc: Path | None = None,
    push_mycelia: bool = False,
    mycelia_collection: str = "hospital_hyper_platonic",
) -> dict[str, object]:
    """Run the full Arrow-first HyperPlatonic-JEPA hospital benchmark and return JSON-serializable results."""
    print(f"Loading {source} and {target_source} (Arrow-first) from {db_path}...", file=sys.stderr, flush=True)
    cnu_tbl = load_dual_view_arrow(db_path, source=source)
    target_tbl = load_dual_view_arrow(db_path, source=target_source)
    enc_tbl, aln_tbl, prb_tbl, tst_tbl = split_four_way_arrow(cnu_tbl)

    def _unique_tokens(tbl: pa.Table) -> list[str]:
        va_flat = tbl["va_tokens"].combine_chunks().values
        vb_flat = tbl["vb_tokens"].combine_chunks().values
        return [str(t) for t in pc.unique(pa.chunked_array([va_flat, vb_flat])).to_pylist() if t is not None]

    cnu_cards, cnu_card_stats = load_code_descriptions(db_path, source, _unique_tokens(cnu_tbl))
    tgt_cards, tgt_card_stats = load_code_descriptions(db_path, target_source, _unique_tokens(target_tbl))
    cnu_vecs, cnu_hit = embed_code_cards(cnu_cards)
    tgt_vecs, tgt_hit = embed_code_cards(tgt_cards)
    print(
        f"E5 cards cached: CNU hit={cnu_hit} ({int(cnu_card_stats['resolved_tokens'])}/"
        f"{int(cnu_card_stats['total_tokens'])}), BRADESCO hit={tgt_hit} "
        f"({int(tgt_card_stats['resolved_tokens'])}/{int(tgt_card_stats['total_tokens'])})",
        file=sys.stderr,
        flush=True,
    )

    vocab_a, embs_a, freqs_a = build_schema_tensors(enc_tbl["va_tokens"], cnu_tbl["va_tokens"], cnu_vecs)
    vocab_b, embs_b, freqs_b = build_schema_tensors(enc_tbl["vb_tokens"], cnu_tbl["vb_tokens"], cnu_vecs)
    target_vocab_a, target_embs_a, target_freqs_a = build_schema_tensors(
        target_tbl["va_tokens"], target_tbl["va_tokens"], tgt_vecs
    )
    target_vocab_b, target_embs_b, target_freqs_b = build_schema_tensors(
        target_tbl["vb_tokens"], target_tbl["vb_tokens"], tgt_vecs
    )

    bow_vocab_a = build_view_bow_vocab_arrow(enc_tbl["va_tokens"], VIEW_A_SOURCES)
    bow_vocab_b = build_view_bow_vocab_arrow(enc_tbl["vb_tokens"], VIEW_B_SOURCES)
    bow_a = (
        raw_bow_features_arrow(prb_tbl["va_tokens"], prb_tbl["va_hours"], bow_vocab_a, VIEW_A_SOURCES),
        raw_bow_features_arrow(tst_tbl["va_tokens"], tst_tbl["va_hours"], bow_vocab_a, VIEW_A_SOURCES),
    )
    bow_b = (
        raw_bow_features_arrow(prb_tbl["vb_tokens"], prb_tbl["vb_hours"], bow_vocab_b, VIEW_B_SOURCES),
        raw_bow_features_arrow(tst_tbl["vb_tokens"], tst_tbl["vb_hours"], bow_vocab_b, VIEW_B_SOURCES),
    )

    runs: dict[int, ArmResult] = {}
    canonical_artifacts: dict[str, Any] | None = None
    for idx, seed in enumerate(SEEDS):
        res, can = run_seed(
            enc_tbl,
            aln_tbl,
            prb_tbl,
            tst_tbl,
            vocab_a,
            vocab_b,
            embs_a,
            embs_b,
            freqs_a,
            freqs_b,
            bow_vocab_b,
            bow_a,
            bow_b,
            target_tbl,
            target_vocab_a,
            target_vocab_b,
            target_embs_a,
            target_embs_b,
            target_freqs_a,
            target_freqs_b,
            seed,
            capture_canonical_artifacts=(idx == 0),
        )
        runs[seed] = res
        if can is not None:
            canonical_artifacts = can

    evt_scft_telemetry: dict[str, object] | None = None
    arrow_ipc_export_info: dict[str, object] | None = None
    mycelia_push_info: dict[str, object] | None = None
    if canonical_artifacts is not None:
        y_target = arrow_array_to_numpy(target_tbl["rem_days"]).astype(np.float64) if target_tbl.num_rows > 0 else None
        evt_scft_telemetry, (evt_bits, evt_pvals, tail_probs) = _compute_evt_scft_telemetry(
            canonical_artifacts["res_a_enc"],
            canonical_artifacts["res_b_enc"],
            canonical_artifacts["res_a_prb"],
            canonical_artifacts["res_b_prb"],
            canonical_artifacts["res_a_tst"],
            canonical_artifacts["res_b_tst"],
            canonical_artifacts["transform"],
            canonical_artifacts["y_probe"],
            canonical_artifacts["y_test"],
            y_target=y_target,
            seed=SEEDS[0],
        )
        if export_arrow_ipc is not None:
            out_path = export_hyper_encodings_arrow_ipc(
                export_arrow_ipc,
                canonical_artifacts["res_a_tst"],
                canonical_artifacts["res_b_tst"],
                rem_days=canonical_artifacts["y_test"],
                evt_surprise_bits=evt_bits,
                evt_p_values=evt_pvals,
                tail_exceed_probs=tail_probs,
                source=source,
            )
            arrow_ipc_export_info = {"path": str(out_path), "rows": int(tst_tbl.num_rows)}
        if push_mycelia:
            mycelia_push_info = push_hospital_encodings_to_mycelia(
                canonical_artifacts["res_b_tst"],
                source=source,
                collection=mycelia_collection,
                evt_surprise_bits=evt_bits,
                evt_p_values=evt_pvals,
                tail_exceed_probs=tail_probs,
            )

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for arm in ARMS:
        summary[arm] = {}
        keys = list(runs[SEEDS[0]]["arms"][arm].keys())
        for key in keys:
            vals = [float(runs[seed]["arms"][arm][key]) for seed in SEEDS]
            summary[arm][key] = {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else 0.0}

    cross_summary: dict[str, dict[str, dict[str, float]]] = {}
    if target_tbl.num_rows > 0:
        for arm in ("matched_admission", "paired_multimodal"):
            cross_summary[arm] = {}
            c_keys = list(runs[SEEDS[0]]["cross_hospital"][arm].keys())
            for key in c_keys:
                vals = [float(runs[seed]["cross_hospital"][arm][key]) for seed in SEEDS]
                cross_summary[arm][key] = {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else 0.0}

    matched = summary["matched_admission"]
    controls = [summary["same_observation"], summary["shuffled_admission"]]
    cross_m = cross_summary.get("matched_admission", {})

    gates = {
        "beats_bow_view_b_auc_full": matched["b_to_b_auc_full"]["mean"] > matched["raw_bow_b_auc_full"]["mean"],
        "alignment_beats_controls": all(
            matched["alignment_rmse"]["mean"] < ctrl["alignment_rmse"]["mean"]
            and matched["b_to_a_mrr"]["mean"] > ctrl["b_to_a_mrr"]["mean"]
            and matched["a_to_b_mrr"]["mean"] > ctrl["a_to_b_mrr"]["mean"]
            for ctrl in controls
        ),
        "transfer_los_beats_controls_and_median_at_128": all(
            matched["a_to_b_mae_128"]["mean"] < ctrl["a_to_b_mae_128"]["mean"]
            and matched["b_to_a_mae_128"]["mean"] < ctrl["b_to_a_mae_128"]["mean"]
            for ctrl in controls
        )
        and matched["a_to_b_mae_128"]["mean"] < matched["median_mae_128"]["mean"]
        and matched["b_to_a_mae_128"]["mean"] < matched["median_mae_128"]["mean"],
        "transfer_auc_beats_controls_at_128": matched["a_to_b_auc_128"]["mean"] > 0.55
        and matched["b_to_a_auc_128"]["mean"] > 0.55
        and all(
            matched["a_to_b_auc_128"]["mean"] > ctrl["a_to_b_auc_128"]["mean"]
            and matched["b_to_a_auc_128"]["mean"] > ctrl["b_to_a_auc_128"]["mean"]
            for ctrl in controls
        ),
        "cross_hospital_b_to_b_beats_median_and_auc": bool(
            cross_m
            and cross_m["zeroshot_b_to_b_mae_all"]["mean"] < cross_m["target_median_mae_all"]["mean"]
            and cross_m["zeroshot_b_to_b_auc_all"]["mean"] > 0.60
        ),
        "cross_hospital_a_to_b_beats_median": bool(
            cross_m
            and cross_m["zeroshot_a_to_b_mae_all"]["mean"] < cross_m["target_median_mae_all"]["mean"]
            and cross_m["zeroshot_a_to_b_auc_all"]["mean"] > 0.55
        ),
    }

    payload: dict[str, object] = {
        "dataset": db_path.name,
        "duckdb": duckdb.__version__,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "llm_embedder": f"{E5_MODEL_ID}@{E5_MODEL_REV}",
        "source": source,
        "target_source": target_source,
        "landmark_days": 3,
        "latent_dim": LATENT_DIM,
        "epochs": EPOCHS,
        "label_budgets": list(LABEL_BUDGETS) + ["full"],
        "seeds": list(SEEDS),
        "schema_sizes": {
            "cnu_view_a": len(vocab_a),
            "cnu_view_b": len(vocab_b),
            "target_view_a": len(target_vocab_a),
            "target_view_b": len(target_vocab_b),
        },
        "code_resolution_stats": {"cnu": cnu_card_stats, "target": tgt_card_stats},
        "counts": {
            "total": cnu_tbl.num_rows,
            "encoder": enc_tbl.num_rows,
            "alignment": aln_tbl.num_rows,
            "probe": prb_tbl.num_rows,
            "test": tst_tbl.num_rows,
            "target_hospital": target_tbl.num_rows,
        },
        "gates": gates,
        "evt_scft_telemetry": evt_scft_telemetry,
        "summary": summary,
        "cross_hospital_summary": cross_summary,
        "runs": runs,
    }
    if arrow_ipc_export_info is not None:
        payload["arrow_ipc_export"] = arrow_ipc_export_info
    if mycelia_push_info is not None:
        payload["mycelia_flight_push"] = mycelia_push_info
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/aggregated_fixed_union.db"))
    parser.add_argument("--export-arrow-ipc", type=Path, default=None)
    parser.add_argument("--push-mycelia", action="store_true", default=False)
    parser.add_argument("--mycelia-collection", type=str, default="hospital_hyper_platonic")
    args = parser.parse_args()
    out = benchmark(
        args.db,
        export_arrow_ipc=args.export_arrow_ipc,
        push_mycelia=args.push_mycelia,
        mycelia_collection=args.mycelia_collection,
    )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
