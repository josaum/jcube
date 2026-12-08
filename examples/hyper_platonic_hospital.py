"""Head-to-head benchmark of HyperPlatonic-JEPA on hospital timelines and cross-hospital transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev
from typing import Literal, TypedDict

import duckdb
import numpy as np
import pyarrow as pa
import torch
from torch import Tensor
from torch.nn import functional as F

from event_jepa_cube.arrow_bridge import (
    encode_string_list_arrow,
    list_array_to_csr_torch,
    query_arrow,
    read_arrow_ipc_mmap,
    write_arrow_ipc,
)
from event_jepa_cube.hyper_encoder import (
    CompiledSchema,
    HyperPlatonicEncoder,
    TemporalJEPAPredictor,
    hyper_platonic_loss,
)
from event_jepa_cube.regularizers import effective_rank
from examples.platonic_hospital_jepa import (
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
    DualViewAdmission,
    FourWaySplit,
    _predict_auc,
    _predict_mae,
    build_view_vocabulary,
    fit_logistic_head,
    load_dual_view_admissions,
    raw_bow_features,
    retrieval_metrics,
    roc_auc,
    split_four_way,
)
from examples.platonic_views import FloatArray, IntArray, _ridge_head, fit_rotation

E5_MODEL_ID = "intfloat/multilingual-e5-small"
E5_MODEL_REV = "614241f622f5"
E5_DIM = 384
MAX_SCHEMA_TOKENS = 4096
LATENT_DIM = 32
EPOCHS = 12
BATCH_SIZE = 512
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
DROP_RATE = 0.25
ZCA_REG = 1e-2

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
            if raw:
                desc = f"evolucao clinica: {_clean_text(str(raw))}"
            else:
                desc = f"evolucao clinica status {code}"
        elif family == "bed":
            raw = bed_src.get(code) or bed_any.get(code)
            if raw:
                desc = f"leito unidade hospitalar: {_clean_text(str(raw))}"
            else:
                desc = f"leito unidade origem {code}"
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
            if raw:
                desc = f"procedimento clinico: {_clean_text(str(raw))}"
            else:
                desc = f"procedimento clinico codigo {code}"
        elif family == "exam":
            raw = exam_src.get(code) or exam_any.get(code)
            if raw:
                desc = f"exame diagnostico: {_clean_text(str(raw))}"
            else:
                desc = f"exame diagnostico tipo {code}"
        elif family == "specialist":
            raw = spec_src.get(code) or spec_any.get(code)
            if raw:
                desc = f"avaliacao especialista: {_clean_text(str(raw))}"
            else:
                desc = f"avaliacao especialista codigo {code}"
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


def build_schema_tensors(
    encoder_sequences: Sequence[Sequence[tuple[float, str]]],
    all_sequences: Sequence[Sequence[tuple[float, str]]],
    card_vectors: dict[str, Tensor],
    max_tokens: int = MAX_SCHEMA_TOKENS,
) -> tuple[dict[str, int], Tensor, Tensor]:
    """Build full schema vocab, frozen LLM matrix (V, E5_DIM), and encoder-only log-freqs."""
    enc_counts = Counter(tok for seq in encoder_sequences for _, tok in seq)
    all_counts = Counter(tok for seq in all_sequences for _, tok in seq)
    ordered = sorted(
        all_counts.keys(),
        key=lambda tok: (-enc_counts.get(tok, 0), -all_counts[tok], tok),
    )[:max_tokens]
    vocab = {tok: idx for idx, tok in enumerate(ordered)}
    code_embs = torch.stack([card_vectors[tok] for tok in ordered], dim=0).float()
    log_freqs = torch.tensor([math.log1p(float(enc_counts.get(tok, 0))) for tok in ordered], dtype=torch.float32)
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
    hours, _ = hr_csr.slice_padded(max_len=max_len, pad_value=0.0, tail=True)
    dts = torch.zeros_like(hours)
    if max_len > 1:
        pos = torch.arange(max_len, dtype=torch.long).unsqueeze(0)
        valid_step = (pos >= 1) & (pos < lens.unsqueeze(1))
        diffs = (hours[:, 1:] - hours[:, :-1]).clamp(min=0.0)
        dts[:, 1:] = torch.where(valid_step[:, 1:], diffs, torch.zeros_like(diffs))
    last_idx = (lens - 1).clamp(min=0)
    spans = (hours[torch.arange(len(lens)), last_idx] - hours[:, 0]).clamp(min=0.0) / 72.0
    return toks_i32.long(), dts, spans, lens


def _pack_events(
    events: Sequence[tuple[float, str]],
    vocab: dict[str, int],
    pad_id: int,
    max_len: int = MAX_LEN,
) -> tuple[list[int], list[float], float]:
    """Convert raw ``(hours, token)`` events into capped IDs, relative deltas, and span."""
    kept = [ev for ev in events if ev[1] in vocab][-max_len:]
    if not kept:
        return [0], [0.0], 0.0
    ids: list[int] = []
    dts: list[float] = []
    prev_h = kept[0][0]
    for hours, tok in kept:
        ids.append(vocab.get(tok, pad_id))
        dts.append(max(0.0, hours - prev_h))
        prev_h = hours
    span = max(0.0, kept[-1][0] - kept[0][0]) / 72.0
    return ids, dts, span


def _collate_packed(
    packed: Sequence[tuple[list[int], list[float], float]],
    pad_id: int,
    max_len: int = MAX_LEN,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    n = len(packed)
    toks = torch.full((n, max_len), pad_id, dtype=torch.long)
    dts = torch.zeros((n, max_len), dtype=torch.float32)
    spans = torch.zeros(n, dtype=torch.float32)
    lens = torch.empty(n, dtype=torch.long)
    for i, (ids, deltas, span) in enumerate(packed):
        length = len(ids)
        toks[i, :length] = torch.tensor(ids, dtype=torch.long)
        dts[i, :length] = torch.tensor(deltas, dtype=torch.float32)
        spans[i] = span
        lens[i] = length
    return toks, dts, spans, lens


def _build_prefix_and_held(
    sequences: Sequence[Sequence[tuple[float, str]]],
    vocab: dict[str, int],
    pad_id: int,
    rng: np.random.Generator,
) -> tuple[
    tuple[Tensor, Tensor, Tensor, Tensor],
    tuple[Tensor, Tensor, Tensor, Tensor],
    Tensor,
    Tensor,
]:
    """Build causal prefix + held-out future token + full sequence tensors per admission."""
    pref_packed: list[tuple[list[int], list[float], float]] = []
    full_packed: list[tuple[list[int], list[float], float]] = []
    held_tokens = np.empty(len(sequences), dtype=np.int64)
    delta_gaps = np.empty(len(sequences), dtype=np.float32)

    for idx, seq in enumerate(sequences):
        clipped = [ev for ev in seq if ev[1] in vocab][-MAX_LEN:]
        full_packed.append(_pack_events(clipped, vocab, pad_id))
        unique_ts = sorted({ts for ts, _ in clipped})
        if len(unique_ts) >= 2:
            split_idx = int(rng.integers(1, len(unique_ts)))
            cutoff = unique_ts[split_idx]
            prefix = [ev for ev in clipped if ev[0] < cutoff]
            future = [ev for ev in clipped if ev[0] >= cutoff]
        else:
            split_pos = max(1, len(clipped) // 2)
            prefix = clipped[:split_pos]
            future = clipped[split_pos:] if len(clipped) > split_pos else clipped[-1:]

        pref_packed.append(_pack_events(prefix, vocab, pad_id))
        held_ev = future[int(rng.integers(len(future)))]
        held_tokens[idx] = vocab[held_ev[1]]
        delta_gaps[idx] = math.log1p(max(0.0, clipped[-1][0] - prefix[-1][0]))

    return (
        _collate_packed(pref_packed, pad_id),
        _collate_packed(full_packed, pad_id),
        torch.from_numpy(held_tokens),
        torch.from_numpy(delta_gaps),
    )


def _build_dropped_pair(
    sequences: Sequence[Sequence[tuple[float, str]]],
    vocab: dict[str, int],
    pad_id: int,
    rng: np.random.Generator,
) -> tuple[tuple[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor, Tensor]]:
    left_packed: list[tuple[list[int], list[float], float]] = []
    right_packed: list[tuple[list[int], list[float], float]] = []
    for seq in sequences:
        clipped = [ev for ev in seq if ev[1] in vocab][-MAX_LEN:]
        for out in (left_packed, right_packed):
            keep = rng.random(len(clipped)) >= DROP_RATE
            if not keep.any():
                keep[int(rng.integers(len(clipped)))] = True
            sub = [ev for ev, k in zip(clipped, keep, strict=True) if k]
            out.append(_pack_events(sub, vocab, pad_id))
    return _collate_packed(left_packed, pad_id), _collate_packed(right_packed, pad_id)


def _train_single_arm(
    sequences: Sequence[Sequence[tuple[float, str]]],
    vocab: dict[str, int],
    code_embs: Tensor,
    code_log_freqs: Tensor,
    arm: Literal["matched_admission", "same_observation", "shuffled_admission"],
    seed: int,
) -> tuple[HyperPlatonicEncoder, CompiledSchema, dict[str, float]]:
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
    n = len(sequences)
    last_stats = {"total": 0.0, "jepa": 0.0, "mem": 0.0, "cov": 0.0, "sac": 0.0}

    for _epoch in range(EPOCHS):
        encoder.train()
        predictor.train()
        perm = torch.from_numpy(rng.permutation(n))
        if arm == "same_observation":
            (lt, ld, ls, ll), (rt, rd, rs, rl) = _build_dropped_pair(sequences, vocab, pad_id, rng)
            for start in range(0, n, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                if idx.numel() < 4:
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
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 1.0)
                optimizer.step()
                last_stats = st
        else:
            (pt, pd, ps, pl), (ft, fd, fs, fl), held_idx, gaps = _build_prefix_and_held(
                sequences, vocab, pad_id, rng
            )
            if arm == "shuffled_admission":
                order = rng.permutation(n)
                deranged = np.empty_like(order)
                deranged[order] = np.roll(order, 1)
                d_t = torch.from_numpy(deranged)
                ft, fd, fs, fl = ft[d_t], fd[d_t], fs[d_t], fl[d_t]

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
                loss, st = hyper_platonic_loss(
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
                last_stats = st

    encoder.eval()
    with torch.inference_mode():
        final_schema = encoder.compile_schema(code_embs, code_log_freqs)
    return encoder, final_schema, last_stats


def _train_paired_multimodal(
    va_seqs: Sequence[Sequence[tuple[float, str]]],
    vb_seqs: Sequence[Sequence[tuple[float, str]]],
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
    """Jointly train View A and View B HP-JEPA encoders with symmetric cross-view prediction."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc_a = HyperPlatonicEncoder(text_dim=E5_DIM, latent_dim=LATENT_DIM)
    enc_b = HyperPlatonicEncoder(text_dim=E5_DIM, latent_dim=LATENT_DIM)
    pred_a = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=64)
    pred_b = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=64)
    pred_ab = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=64)
    pred_ba = TemporalJEPAPredictor(latent_dim=LATENT_DIM, hidden_dim=64)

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
    n = len(va_seqs)
    last_a = {"total": 0.0}
    last_b = {"total": 0.0}

    for _epoch in range(EPOCHS):
        enc_a.train()
        enc_b.train()
        (pta, pda, psa, pla), (fta, fda, fsa, fla), held_a, gap_a = _build_prefix_and_held(
            va_seqs, vocab_a, pad_a, rng
        )
        (ptb, pdb, psb, plb), (ftb, fdb, fsb, flb), held_b, gap_b = _build_prefix_and_held(
            vb_seqs, vocab_b, pad_b, rng
        )
        perm = torch.from_numpy(rng.permutation(n))
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            if idx.numel() < 4:
                continue
            optimizer.zero_grad()
            sch_a = enc_a.compile_schema(embs_a, freqs_a)
            sch_b = enc_b.compile_schema(embs_b, freqs_b)

            zpa, mem_a = enc_a.encode_with_memory(pta[idx], pda[idx], psa[idx], pla[idx], sch_a, pad_a)
            zpb, mem_b = enc_b.encode_with_memory(ptb[idx], pdb[idx], psb[idx], plb[idx], sch_b, pad_b)
            zfa = enc_a(fta[idx], fda[idx], fsa[idx], fla[idx], sch_a, pad_a)
            zfb = enc_b(ftb[idx], fdb[idx], fsb[idx], flb[idx], sch_b, pad_b)

            loss_a, st_a = hyper_platonic_loss(
                pred_a(zpa, gap_a[idx]),
                zfa,
                torch.cat((zpa, zfa), dim=0),
                mem_state=mem_a,
                held_keys=sch_a.codebook.keys[held_a[idx]],
                held_values=sch_a.codebook.values[held_a[idx]],
            )
            loss_b, st_b = hyper_platonic_loss(
                pred_b(zpb, gap_b[idx]),
                zfb,
                torch.cat((zpb, zfb), dim=0),
                mem_state=mem_b,
                held_keys=sch_b.codebook.keys[held_b[idx]],
                held_values=sch_b.codebook.values[held_b[idx]],
            )
            zeros = torch.zeros_like(gap_a[idx])
            cross_ab = F.mse_loss(pred_ab(zfa, zeros), zfb.detach())
            cross_ba = F.mse_loss(pred_ba(zfb, zeros), zfa.detach())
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


def encode_with_schema(
    encoder: HyperPlatonicEncoder,
    schema: CompiledSchema,
    sequences: Sequence[Sequence[tuple[float, str]]],
    vocab: dict[str, int],
    batch_size: int = 1024,
) -> FloatArray:
    """Encode sequences into float64 numpy arrays using a compiled schema."""
    pad_id = len(vocab)
    packed = [_pack_events(seq, vocab, pad_id) for seq in sequences]
    toks, dts, spans, lens = _collate_packed(packed, pad_id)
    chunks: list[FloatArray] = []
    encoder.eval()
    with torch.inference_mode():
        for start in range(0, len(packed), batch_size):
            end = start + batch_size
            z = encoder(toks[start:end], dts[start:end], spans[start:end], lens[start:end], schema, pad_id)
            chunks.append(z.cpu().numpy().astype(np.float64))
    return np.concatenate(chunks, axis=0)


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
    za_enc_raw: FloatArray,
    zb_enc_raw: FloatArray,
    za_align_raw: FloatArray,
    zb_align_raw: FloatArray,
    za_probe_raw: FloatArray,
    zb_probe_raw: FloatArray,
    za_test_raw: FloatArray,
    zb_test_raw: FloatArray,
    bow_a: tuple[FloatArray, FloatArray],
    bow_b: tuple[FloatArray, FloatArray],
    y_probe: FloatArray,
    y_test: FloatArray,
    probe_perm: IntArray,
) -> tuple[dict[str, float], tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]]:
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
        "effective_rank_a": float(effective_rank(torch.from_numpy(za_test_raw))),
        "effective_rank_b": float(effective_rank(torch.from_numpy(zb_test_raw))),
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


def _evaluate_cross_hospital_arm(
    enc_a: HyperPlatonicEncoder,
    enc_b: HyperPlatonicEncoder,
    target_embs_a: Tensor,
    target_freqs_a: Tensor,
    target_vocab_a: dict[str, int],
    target_embs_b: Tensor,
    target_freqs_b: Tensor,
    target_vocab_b: dict[str, int],
    cnu_vocab_b: dict[str, int],
    target_admissions: Sequence[DualViewAdmission],
    transform: tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray],
    za_probe_whitened: FloatArray,
    zb_probe_whitened: FloatArray,
    y_probe: FloatArray,
    seed: int,
) -> dict[str, float]:
    """Compile target hospital schema in one forward pass and run zero-shot evaluation."""
    mu_a, zca_a, mu_b, zca_b, rotation = transform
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

    va_seqs = [row.view_a for row in target_admissions]
    vb_seqs = [row.view_b for row in target_admissions]
    y_all = np.array([row.remaining_days for row in target_admissions], dtype=np.float64)
    y_bin_all = (y_all >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)

    za_all = (encode_with_schema(enc_a, t_schema_a, va_seqs, target_vocab_a) - mu_a) @ zca_a
    zb_all = (encode_with_schema(enc_b, t_schema_b, vb_seqs, target_vocab_b) - mu_b) @ zca_b
    aligned_b_all = zb_all @ rotation

    cut = int(len(target_admissions) * 0.70)
    rng = np.random.default_rng(seed)
    sup_idx = rng.permutation(cut)[:128]
    cnu_bow_b = raw_bow_features(vb_seqs, cnu_vocab_b)
    native_vocab_b = build_view_vocabulary(vb_seqs[:cut], VIEW_B_SOURCES)
    native_bow_b = raw_bow_features(vb_seqs, native_vocab_b)

    preds_aa = np.expm1(np.clip(za_all @ w_los_a + b_los_a, 0.0, 20.0))
    preds_bb = np.expm1(np.clip(zb_all @ w_los_b + b_los_b, 0.0, 20.0))
    preds_ab = np.expm1(np.clip(aligned_b_all @ w_los_a + b_los_a, 0.0, 20.0))

    scores_aa = za_all @ w_auc_a + b_auc_a
    scores_bb = zb_all @ w_auc_b + b_auc_b
    scores_ab = aligned_b_all @ w_auc_a + b_auc_a
    ret_holdout = retrieval_metrics(aligned_b_all[cut:], za_all[cut:])

    return {
        "n_target": float(len(target_admissions)),
        "n_holdout": float(len(target_admissions) - cut),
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


def run_seed(
    split: FourWaySplit,
    vocab_a: dict[str, int],
    vocab_b: dict[str, int],
    embs_a: Tensor,
    embs_b: Tensor,
    freqs_a: Tensor,
    freqs_b: Tensor,
    bow_vocab_b: dict[str, int],
    bow_a: tuple[FloatArray, FloatArray],
    bow_b: tuple[FloatArray, FloatArray],
    target_admissions: Sequence[DualViewAdmission],
    target_vocab_a: dict[str, int],
    target_vocab_b: dict[str, int],
    target_embs_a: Tensor,
    target_embs_b: Tensor,
    target_freqs_a: Tensor,
    target_freqs_b: Tensor,
    seed: int,
) -> ArmResult:
    """Run all four HyperPlatonic-JEPA arms for a single seed."""
    enc_va = [row.view_a for row in split.encoder]
    enc_vb = [row.view_b for row in split.encoder]
    align_va = [row.view_a for row in split.alignment]
    align_vb = [row.view_b for row in split.alignment]
    probe_va = [row.view_a for row in split.probe]
    probe_vb = [row.view_b for row in split.probe]
    test_va = [row.view_a for row in split.test]
    test_vb = [row.view_b for row in split.test]

    y_probe = np.array([row.remaining_days for row in split.probe], dtype=np.float64)
    y_test = np.array([row.remaining_days for row in split.test], dtype=np.float64)
    rng = np.random.default_rng(seed)
    probe_perm = rng.permutation(len(split.probe)).astype(np.int64)

    arm_metrics: dict[str, dict[str, float]] = {}
    cross_metrics: dict[str, dict[str, float]] = {}

    for arm in ARMS:
        print(f"Training HyperPlatonic seed={seed} arm={arm}", file=sys.stderr, flush=True)
        if arm == "paired_multimodal":
            enc_a, enc_b, sch_a, sch_b, tr_stats = _train_paired_multimodal(
                enc_va, enc_vb, vocab_a, vocab_b, embs_a, embs_b, freqs_a, freqs_b, seed
            )
            train_scalars = {"train_loss_a": tr_stats["loss_a"], "train_loss_b": tr_stats["loss_b"]}
        else:
            enc_a, sch_a, st_a = _train_single_arm(enc_va, vocab_a, embs_a, freqs_a, arm, seed)
            enc_b, sch_b, st_b = _train_single_arm(enc_vb, vocab_b, embs_b, freqs_b, arm, seed + 1000)
            train_scalars = {
                "train_loss_a": st_a["total"],
                "train_loss_b": st_b["total"],
                "train_mem_a": st_a["mem"],
                "train_mem_b": st_b["mem"],
            }

        za_enc = encode_with_schema(enc_a, sch_a, enc_va, vocab_a)
        zb_enc = encode_with_schema(enc_b, sch_b, enc_vb, vocab_b)
        za_align = encode_with_schema(enc_a, sch_a, align_va, vocab_a)
        zb_align = encode_with_schema(enc_b, sch_b, align_vb, vocab_b)
        za_probe = encode_with_schema(enc_a, sch_a, probe_va, vocab_a)
        zb_probe = encode_with_schema(enc_b, sch_b, probe_vb, vocab_b)
        za_test = encode_with_schema(enc_a, sch_a, test_va, vocab_a)
        zb_test = encode_with_schema(enc_b, sch_b, test_vb, vocab_b)

        metrics, transform = _evaluate_arm_metrics(
            za_enc,
            zb_enc,
            za_align,
            zb_align,
            za_probe,
            zb_probe,
            za_test,
            zb_test,
            bow_a,
            bow_b,
            y_probe,
            y_test,
            probe_perm,
        )
        metrics.update(train_scalars)
        arm_metrics[arm] = metrics

        if arm in ("matched_admission", "paired_multimodal") and target_admissions:
            mu_a, zca_a, mu_b, zca_b, _ = transform
            cross_metrics[arm] = _evaluate_cross_hospital_arm(
                enc_a,
                enc_b,
                target_embs_a,
                target_freqs_a,
                target_vocab_a,
                target_embs_b,
                target_freqs_b,
                target_vocab_b,
                bow_vocab_b,
                target_admissions,
                transform,
                (za_probe - mu_a) @ zca_a,
                (zb_probe - mu_b) @ zca_b,
                y_probe,
                seed,
            )

    return {"arms": arm_metrics, "cross_hospital": cross_metrics}


def benchmark(db_path: Path, source: str = SOURCE, target_source: str = TARGET_SOURCE) -> dict[str, object]:
    """Run the full HyperPlatonic-JEPA hospital benchmark and return JSON-serializable results."""
    print(f"Loading {source} and {target_source} from {db_path}...", file=sys.stderr, flush=True)
    admissions = load_dual_view_admissions(db_path, source=source)
    target_admissions = load_dual_view_admissions(db_path, source=target_source)
    split = split_four_way(admissions)

    cnu_va_tokens = [tok for row in admissions for _, tok in row.view_a]
    cnu_vb_tokens = [tok for row in admissions for _, tok in row.view_b]
    tgt_va_tokens = [tok for row in target_admissions for _, tok in row.view_a]
    tgt_vb_tokens = [tok for row in target_admissions for _, tok in row.view_b]

    cnu_cards, cnu_card_stats = load_code_descriptions(db_path, source, cnu_va_tokens + cnu_vb_tokens)
    tgt_cards, tgt_card_stats = load_code_descriptions(db_path, target_source, tgt_va_tokens + tgt_vb_tokens)
    cnu_vecs, cnu_hit = embed_code_cards(cnu_cards)
    tgt_vecs, tgt_hit = embed_code_cards(tgt_cards)
    print(
        f"E5 cards cached: CNU hit={cnu_hit} ({int(cnu_card_stats['resolved_tokens'])}/"
        f"{int(cnu_card_stats['total_tokens'])}), BRADESCO hit={tgt_hit} "
        f"({int(tgt_card_stats['resolved_tokens'])}/{int(tgt_card_stats['total_tokens'])})",
        file=sys.stderr,
        flush=True,
    )

    vocab_a, embs_a, freqs_a = build_schema_tensors(
        [r.view_a for r in split.encoder], [r.view_a for r in admissions], cnu_vecs
    )
    vocab_b, embs_b, freqs_b = build_schema_tensors(
        [r.view_b for r in split.encoder], [r.view_b for r in admissions], cnu_vecs
    )
    target_vocab_a, target_embs_a, target_freqs_a = build_schema_tensors(
        [r.view_a for r in target_admissions], [r.view_a for r in target_admissions], tgt_vecs
    )
    target_vocab_b, target_embs_b, target_freqs_b = build_schema_tensors(
        [r.view_b for r in target_admissions], [r.view_b for r in target_admissions], tgt_vecs
    )

    bow_vocab_a = build_view_vocabulary([r.view_a for r in split.encoder], VIEW_A_SOURCES)
    bow_vocab_b = build_view_vocabulary([r.view_b for r in split.encoder], VIEW_B_SOURCES)
    bow_a = (
        raw_bow_features([r.view_a for r in split.probe], bow_vocab_a),
        raw_bow_features([r.view_a for r in split.test], bow_vocab_a),
    )
    bow_b = (
        raw_bow_features([r.view_b for r in split.probe], bow_vocab_b),
        raw_bow_features([r.view_b for r in split.test], bow_vocab_b),
    )

    runs = {
        seed: run_seed(
            split,
            vocab_a,
            vocab_b,
            embs_a,
            embs_b,
            freqs_a,
            freqs_b,
            bow_vocab_b,
            bow_a,
            bow_b,
            target_admissions,
            target_vocab_a,
            target_vocab_b,
            target_embs_a,
            target_embs_b,
            target_freqs_a,
            target_freqs_b,
            seed,
        )
        for seed in SEEDS
    }

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for arm in ARMS:
        summary[arm] = {}
        keys = list(runs[SEEDS[0]]["arms"][arm].keys())
        for key in keys:
            vals = [float(runs[seed]["arms"][arm][key]) for seed in SEEDS]
            summary[arm][key] = {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else 0.0}

    cross_summary: dict[str, dict[str, dict[str, float]]] = {}
    if target_admissions:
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

    return {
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
            "total": len(admissions),
            "encoder": len(split.encoder),
            "alignment": len(split.alignment),
            "probe": len(split.probe),
            "test": len(split.test),
            "target_hospital": len(target_admissions),
        },
        "gates": gates,
        "summary": summary,
        "cross_hospital_summary": cross_summary,
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/aggregated_fixed_union.db"))
    db_path: Path = parser.parse_args().db
    print(json.dumps(benchmark(db_path), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
