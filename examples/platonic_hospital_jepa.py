"""Multi-view JCube JEPA benchmark on hospital admissions with cross-hospital transfer."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, stdev
from typing import Literal, TypedDict

import duckdb
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from event_jepa_cube.regularizers import WeakSIGReg, effective_rank
from examples.platonic_views import FloatArray, IntArray, _ridge_head, fit_rotation

SOURCE = "GOHOSP-CNU"
TARGET_SOURCE = "GHO-BRADESCO"
LANDMARK_DAYS = 3
MAX_STAY_DAYS = 365
PROLONGED_THRESHOLD_DAYS = 7.0
EXACT_CODES = 128
MAX_LEN = 16
LATENT_DIM = 16
EPOCHS = 12
BATCH_SIZE = 256
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4
REG_WEIGHT = 0.05
MEAN_WEIGHT = 0.1
DROP_RATE = 0.25
SEEDS = (42, 43, 44)
LABEL_BUDGETS = (32, 128)
Pairing = Literal["matched_admission", "same_observation", "shuffled_admission"]
PAIRINGS: tuple[Pairing, ...] = ("matched_admission", "same_observation", "shuffled_admission")

VIEW_A_SOURCES = (
    ("evolution", "capta_evolucao_caev", "id_cd_evolucao", "fl_evolucao", "dh_evolucao", "dh_atualizacao"),
    ("bed", "capta_hist_leitos_cahl", "id_cd_localizacao", "id_cd_origem", "dh_de", "dh_atualizacao"),
    ("intervention", "capta_inter_cait", "id_cd_capta_inter", "fl_tipo", "dh_cadastro", "dh_cadastro"),
)

VIEW_B_SOURCES = (
    ("procedure", "capta_dados_cli_ccli", "id_cd_dado_cli", "ds_codigo_proced", "dh_procedimento", "dh_cadastro"),
    (
        "device",
        "capta_internacao_dispositivos_cidi",
        "id_cd_capta_dispositivo",
        "id_cd_tipo_dispositivo",
        "dh_inicio",
        "dh_cadastro",
    ),
    ("exam", "capta_av_exame_caex", "id_cd_avexame", "id_cd_tipo_exame", "dt_realizacao", "dh_cadastro"),
    ("specialist", "capta_av_especialista_caae", "id_cd_avesp", "id_cd_especialidade", "dt_realizacao", "dh_cadastro"),
)


@dataclass(frozen=True)
class DualViewAdmission:
    day: date
    remaining_days: float
    view_a: list[tuple[float, str]]
    view_b: list[tuple[float, str]]


@dataclass(frozen=True)
class FourWaySplit:
    encoder: list[DualViewAdmission]
    alignment: list[DualViewAdmission]
    probe: list[DualViewAdmission]
    test: list[DualViewAdmission]


class SeedResult(TypedDict):
    policies: dict[str, dict[str, float]]
    cross_hospital: dict[str, float]


def _stream_cte(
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
                   list(struct_pack(h := hours, t := token) ORDER BY hours, token) AS events
            FROM {prefix}_dedup
            GROUP BY id_cd_internacao
            HAVING count(DISTINCT hours) >= 2
        )
    """


def load_dual_view_admissions(db_path: Path, source: str = SOURCE) -> list[DualViewAdmission]:
    """Extract earliest qualifying admission per patient with >=2 timestamps in both views."""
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
        {_stream_cte(VIEW_A_SOURCES, "va")},
        {_stream_cte(VIEW_B_SOURCES, "vb")},
        selected AS (
            SELECT c.admitted::DATE AS admit_day,
                   c.id_cd_internacao,
                   datediff('day', (c.admitted + INTERVAL '{LANDMARK_DAYS} days')::DATE, c.finalized::DATE) AS rem_days,
                   va.events AS va_events,
                   vb.events AS vb_events
            FROM cohort c
            JOIN va_agg va USING (id_cd_internacao)
            JOIN vb_agg vb USING (id_cd_internacao)
            QUALIFY row_number() OVER (PARTITION BY c.patient ORDER BY c.admitted, c.id_cd_internacao) = 1
        )
        SELECT admit_day, rem_days, va_events, vb_events
        FROM selected
        ORDER BY admit_day, id_cd_internacao
    """
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 3, "memory_limit": "1400MB"}) as con:
        rows = con.execute(sql, {"source": source}).fetchall()
    admissions: list[DualViewAdmission] = []
    for admit_day, rem_days, va_raw, vb_raw in rows:
        va = [(float(ev["h"]), str(ev["t"])) for ev in va_raw]
        vb = [(float(ev["h"]), str(ev["t"])) for ev in vb_raw]
        admissions.append(DualViewAdmission(admit_day, float(rem_days), va, vb))
    return admissions


def split_four_way(admissions: Sequence[DualViewAdmission], embargo_days: int = LANDMARK_DAYS) -> FourWaySplit:
    """Chronological 55/15/15/15 split holding calendar days together with strict embargoes."""
    n = len(admissions)
    if n < 40:
        raise ValueError("Insufficient admissions for a four-way embargoed split")
    ordered = sorted(admissions, key=lambda item: item.day)
    align_day = ordered[int(n * 0.55)].day
    probe_day = ordered[int(n * 0.70)].day
    test_day = ordered[int(n * 0.85)].day
    embargo = timedelta(days=embargo_days)
    encoder = [row for row in ordered if row.day + embargo < align_day]
    alignment = [row for row in ordered if align_day <= row.day and row.day + embargo < probe_day]
    probe = [row for row in ordered if probe_day <= row.day and row.day + embargo < test_day]
    test = [row for row in ordered if row.day >= test_day]
    if not encoder or not alignment or not probe or not test:
        raise ValueError("One or more chronological cohorts are empty after the embargo")
    return FourWaySplit(encoder, alignment, probe, test)


def build_view_vocabulary(
    sequences: Sequence[Sequence[tuple[float, str]]],
    sources: tuple[tuple[str, str, str, str, str, str], ...],
    exact_limit: int = EXACT_CODES,
) -> dict[str, int]:
    """Fit exact token vocabulary on encoder sequences only, plus one rare bucket per family."""
    counts = Counter(token for seq in sequences for _, token in seq)
    common = sorted(counts, key=lambda tok: (-counts[tok], tok))[:exact_limit]
    vocab_tokens = common + [f"{family}:<rare>" for family, *_ in sources]
    return {tok: idx for idx, tok in enumerate(vocab_tokens)}


def _map_token(token: str, vocab: dict[str, int]) -> int:
    if token in vocab:
        return vocab[token]
    family = token.split(":", 1)[0]
    return vocab[f"{family}:<rare>"]


def _encode_sequence(
    events: Sequence[tuple[float, str]], vocab: dict[str, int], max_len: int = MAX_LEN
) -> tuple[list[int], list[float]]:
    """Convert (hours, token) list into capped (token_ids, log1p(relative_delta_hours))."""
    clipped = events[-max_len:]
    ids: list[int] = []
    dts: list[float] = []
    prev_h = clipped[0][0]
    for hours, token in clipped:
        ids.append(_map_token(token, vocab))
        dts.append(math.log1p(max(0.0, hours - prev_h)))
        prev_h = hours
    return ids, dts


def _split_temporal_halves(
    events: Sequence[tuple[float, str]],
) -> tuple[list[tuple[float, str]], list[tuple[float, str]]]:
    """Split an admission's distinct timestamps into earlier and later halves."""
    unique_ts = sorted({ts for ts, _ in events})
    if len(unique_ts) < 2:
        raise ValueError("Expected at least two distinct timestamps for matched_admission split")
    cutoff = unique_ts[max(1, len(unique_ts) // 2)]
    left = [(ts, tok) for ts, tok in events if ts < cutoff]
    right = [(ts, tok) for ts, tok in events if ts >= cutoff]
    return left, right


def build_pairs(
    sequences: Sequence[Sequence[tuple[float, str]]],
    vocab: dict[str, int],
    pairing: Pairing,
    rng: np.random.Generator,
    drop_rate: float = DROP_RATE,
    max_len: int = MAX_LEN,
) -> tuple[list[tuple[list[int], list[float]]], list[tuple[list[int], list[float]]]]:
    """Build positive training pairs for one modality under the chosen pairing policy."""
    n = len(sequences)
    if n < 2:
        raise ValueError("At least two sequences are required to build training pairs")

    left_encoded: list[tuple[list[int], list[float]]] = []
    right_encoded: list[tuple[list[int], list[float]]] = []

    if pairing == "same_observation":
        for seq in sequences:
            for target in (left_encoded, right_encoded):
                keep = rng.random(len(seq)) >= drop_rate
                if not keep.any():
                    keep[int(rng.integers(len(seq)))] = True
                sub = [ev for ev, k in zip(seq, keep, strict=True) if k]
                target.append(_encode_sequence(sub, vocab, max_len=max_len))
        return left_encoded, right_encoded

    halves = [_split_temporal_halves(seq) for seq in sequences]
    if pairing == "matched_admission":
        for left, right in halves:
            left_encoded.append(_encode_sequence(left, vocab, max_len=max_len))
            right_encoded.append(_encode_sequence(right, vocab, max_len=max_len))
        return left_encoded, right_encoded

    order = rng.permutation(n)
    deranged = np.empty_like(order)
    deranged[order] = np.roll(order, 1)
    for idx, (left, _) in enumerate(halves):
        _, partner_right = halves[int(deranged[idx])]
        left_encoded.append(_encode_sequence(left, vocab, max_len=max_len))
        right_encoded.append(_encode_sequence(partner_right, vocab, max_len=max_len))
    return left_encoded, right_encoded


def _collate_sequences(
    encoded: Sequence[tuple[list[int], list[float]]], pad_id: int, max_len: int = MAX_LEN
) -> tuple[Tensor, Tensor, Tensor]:
    n = len(encoded)
    toks = torch.full((n, max_len), pad_id, dtype=torch.long)
    dts = torch.zeros((n, max_len), dtype=torch.float32)
    lens = torch.empty(n, dtype=torch.long)
    for i, (ids, deltas) in enumerate(encoded):
        length = len(ids)
        toks[i, :length] = torch.tensor(ids, dtype=torch.long)
        dts[i, :length] = torch.tensor(deltas, dtype=torch.float32)
        lens[i] = length
    return toks, dts, lens


class TemporalJEPAEncoder(nn.Module):
    """Causal GRU temporal encoder over irregular (token, log1p_dt) sequences."""

    def __init__(self, vocab_size: int, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.pad_id = vocab_size
        self.token_emb = nn.Embedding(vocab_size + 1, 32, padding_idx=vocab_size)
        self.dt_proj = nn.Linear(1, 8)
        self.gru = nn.GRU(40, 64, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, tokens: Tensor, dts: Tensor, lengths: Tensor) -> Tensor:
        tok_vec = self.token_emb(tokens)
        dt_vec = self.dt_proj(dts.unsqueeze(-1))
        x = torch.cat((tok_vec, dt_vec), dim=-1)
        out, _ = self.gru(x)
        mask = (tokens != self.pad_id).unsqueeze(-1).float()
        mean_pool = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        batch_idx = torch.arange(tokens.size(0), device=tokens.device)
        last_pool = out[batch_idx, lengths - 1]
        pooled = torch.cat((mean_pool, last_pool), dim=-1)
        z: Tensor = self.head(pooled)
        return z


def train_temporal_jepa(
    sequences: Sequence[Sequence[tuple[float, str]]],
    vocab: dict[str, int],
    pairing: Pairing,
    seed: int,
    *,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    latent_dim: int = LATENT_DIM,
    reg_weight: float = REG_WEIGHT,
    mean_weight: float = MEAN_WEIGHT,
) -> tuple[TemporalJEPAEncoder, dict[str, float]]:
    """Train one TemporalJEPAEncoder independently with WeakSIGReg from event_jepa_cube."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TemporalJEPAEncoder(len(vocab), latent_dim=latent_dim)
    regularizer = WeakSIGReg(sketch_dim=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    pad_id = len(vocab)
    n = len(sequences)

    final_inv = 0.0
    final_cov = 0.0
    final_total = 0.0

    for _epoch in range(epochs):
        left_list, right_list = build_pairs(sequences, vocab, pairing, rng)
        l_tok, l_dt, l_len = _collate_sequences(left_list, pad_id)
        r_tok, r_dt, r_len = _collate_sequences(right_list, pad_id)
        perm = torch.from_numpy(rng.permutation(n))
        model.train()
        epoch_inv = 0.0
        epoch_cov = 0.0
        epoch_total = 0.0
        steps = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            optimizer.zero_grad()
            zl = model(l_tok[idx], l_dt[idx], l_len[idx])
            zr = model(r_tok[idx], r_dt[idx], r_len[idx])
            z_all = torch.cat((zl, zr), dim=0)
            inv_loss = F.mse_loss(zl, zr)
            cov_loss = regularizer.compute_loss(z_all)
            mean_loss = z_all.mean(dim=0).pow(2).mean()
            loss = inv_loss + reg_weight * cov_loss + mean_weight * mean_loss
            loss.backward()
            optimizer.step()
            epoch_inv += float(inv_loss.item())
            epoch_cov += float(cov_loss.item())
            epoch_total += float(loss.item())
            steps += 1
        final_inv = epoch_inv / max(1, steps)
        final_cov = epoch_cov / max(1, steps)
        final_total = epoch_total / max(1, steps)

    model.eval()
    return model, {
        "final_loss": final_total,
        "final_invariance_mse": final_inv,
        "final_weaksigreg": final_cov,
    }


def encode_sequences(
    model: TemporalJEPAEncoder,
    sequences: Sequence[Sequence[tuple[float, str]]],
    vocab: dict[str, int],
    batch_size: int = 1024,
) -> FloatArray:
    """Encode full sequences into float64 embeddings without gradients."""
    encoded = [_encode_sequence(seq, vocab) for seq in sequences]
    pad_id = len(vocab)
    toks, dts, lens = _collate_sequences(encoded, pad_id)
    chunks: list[FloatArray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            end = start + batch_size
            z = model(toks[start:end], dts[start:end], lens[start:end])
            chunks.append(z.cpu().numpy().astype(np.float64))
    return np.concatenate(chunks, axis=0)


def raw_bow_features(sequences: Sequence[Sequence[tuple[float, str]]], vocab: dict[str, int]) -> FloatArray:
    """Build baseline log1p bag-of-tokens + count + time-span features for one view."""
    n = len(sequences)
    width = len(vocab)
    features = np.zeros((n, width + 2), dtype=np.float64)
    for row, seq in enumerate(sequences):
        for _, tok in seq:
            features[row, _map_token(tok, vocab)] += 1.0
        features[row, :width] = np.log1p(features[row, :width])
        features[row, width] = math.log1p(len(seq))
        features[row, width + 1] = (seq[-1][0] - seq[0][0]) / 72.0 if len(seq) > 1 else 0.0
    return features


def retrieval_metrics(source: FloatArray, target: FloatArray) -> dict[str, float]:
    """Compute bidirectional cosine retrieval MRR and Recall@10 plus exact chance values."""
    n = len(source)
    s_norm = source / np.maximum(np.linalg.norm(source, axis=1, keepdims=True), 1e-12)
    t_norm = target / np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-12)
    sims = s_norm @ t_norm.T  # row i is source[i] vs all target[j]
    diag = np.diag(sims)

    # source -> target
    strict_st = (sims > diag[:, None]).sum(axis=1)
    ties_st = (sims == diag[:, None]).sum(axis=1) - 1
    ranks_st = 1.0 + strict_st + 0.5 * ties_st

    # target -> source (transpose)
    strict_ts = (sims.T > diag[:, None]).sum(axis=1)
    ties_ts = (sims.T == diag[:, None]).sum(axis=1) - 1
    ranks_ts = 1.0 + strict_ts + 0.5 * ties_ts

    chance_mrr = float(sum(1.0 / k for k in range(1, n + 1)) / n)
    chance_r10 = float(min(10, n) / n)
    return {
        "b_to_a_mrr": float(np.reciprocal(ranks_st).mean()),
        "a_to_b_mrr": float(np.reciprocal(ranks_ts).mean()),
        "b_to_a_recall10": float(np.mean(ranks_st <= 10.0)),
        "a_to_b_recall10": float(np.mean(ranks_ts <= 10.0)),
        "chance_mrr": chance_mrr,
        "chance_recall10": chance_r10,
    }


def roc_auc(y_true: IntArray, scores: FloatArray) -> float:
    """Exact Mann-Whitney U ROC-AUC with average-rank tie handling."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[sorted_y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_logistic_head(features: FloatArray, labels: IntArray, l2: float = 1.0) -> tuple[FloatArray, float]:
    """Fit L2-regularized binary logistic regression head deterministically with L-BFGS."""
    mean_x = features.mean(axis=0)
    std_x = np.maximum(features.std(axis=0), 1e-6)
    x_norm = (features - mean_x) / std_x
    xt = torch.from_numpy(x_norm.astype(np.float64))
    yt = torch.from_numpy(labels.astype(np.float64))
    w = torch.zeros(features.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimizer.zero_grad()
        logits = xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt) + 0.5 * (l2 / len(xt)) * (w @ w)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.inference_mode():
        w_orig = w.numpy() / std_x
        b_orig = float(b.item() - np.dot(mean_x, w_orig))
    return w_orig, b_orig


def _predict_mae(x_train: FloatArray, y_train: FloatArray, x_test: FloatArray, y_test: FloatArray) -> float:
    weights, intercept = _ridge_head(x_train, np.log1p(y_train))
    preds = np.expm1(np.clip(x_test @ weights + intercept, 0.0, 20.0))
    return float(np.mean(np.abs(y_test - preds)))


def _predict_auc(x_train: FloatArray, y_train: IntArray, x_test: FloatArray, y_test: IntArray) -> float:
    weights, intercept = fit_logistic_head(x_train, y_train)
    logits = x_test @ weights + intercept
    return roc_auc(y_test, logits)


def _evaluate_downstream(
    za_probe: FloatArray,
    zb_probe: FloatArray,
    za_test: FloatArray,
    zb_test: FloatArray,
    aligned_b_test: FloatArray,
    aligned_a_test: FloatArray,
    bow_a_probe: FloatArray,
    bow_b_probe: FloatArray,
    bow_a_test: FloatArray,
    bow_b_test: FloatArray,
    y_probe: FloatArray,
    y_test: FloatArray,
    probe_perm: IntArray,
) -> dict[str, float]:
    y_bin_probe = (y_probe >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)
    y_bin_test = (y_test >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)
    budgets: list[tuple[str, IntArray]] = [(str(b), probe_perm[:b]) for b in LABEL_BUDGETS]
    budgets.append(("full", np.arange(len(y_probe), dtype=np.int64)))

    metrics: dict[str, float] = {}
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
    return metrics


def _evaluate_cross_hospital(
    enc_a: TemporalJEPAEncoder,
    enc_b: TemporalJEPAEncoder,
    vocab_a: dict[str, int],
    vocab_b: dict[str, int],
    mu_a: FloatArray,
    mu_b: FloatArray,
    rotation: FloatArray,
    head_a_los: tuple[FloatArray, float],
    head_a_auc: tuple[FloatArray, float],
    target_admissions: Sequence[DualViewAdmission],
    seed: int,
) -> dict[str, float]:
    """Evaluate zero-shot inductive transfer from source hospital encoders/heads to target hospital."""
    va_seqs = [row.view_a for row in target_admissions]
    vb_seqs = [row.view_b for row in target_admissions]
    y_all = np.array([row.remaining_days for row in target_admissions], dtype=np.float64)
    y_bin_all = (y_all >= PROLONGED_THRESHOLD_DAYS).astype(np.int64)

    za_all = encode_sequences(enc_a, va_seqs, vocab_a) - mu_a
    zb_all = encode_sequences(enc_b, vb_seqs, vocab_b) - mu_b
    aligned_b_all = zb_all @ rotation

    # Also split target chronologically 70/30 to compare against a 128-label target-supervised BoW baseline.
    cut = int(len(target_admissions) * 0.70)
    rng = np.random.default_rng(seed)
    sup_idx = rng.permutation(cut)[:128]
    bow_b_all = raw_bow_features(vb_seqs, vocab_b)

    w_los, b_los = head_a_los
    preds_los_all = np.expm1(np.clip(aligned_b_all @ w_los + b_los, 0.0, 20.0))
    w_auc, b_auc = head_a_auc
    scores_auc_all = aligned_b_all @ w_auc + b_auc

    ret_holdout = retrieval_metrics(aligned_b_all[cut:], za_all[cut:])
    return {
        "n_target": float(len(target_admissions)),
        "n_holdout": float(len(target_admissions) - cut),
        "zeroshot_alignment_rmse_all": float(np.sqrt(np.square(za_all - aligned_b_all).mean())),
        "zeroshot_b_to_a_mrr_holdout": ret_holdout["b_to_a_mrr"],
        "zeroshot_a_to_b_mrr_holdout": ret_holdout["a_to_b_mrr"],
        "zeroshot_chance_mrr_holdout": ret_holdout["chance_mrr"],
        "zeroshot_a_to_b_mae_all": float(np.mean(np.abs(y_all - preds_los_all))),
        "zeroshot_a_to_b_auc_all": roc_auc(y_bin_all, scores_auc_all),
        "target_median_mae_all": float(np.mean(np.abs(y_all - np.median(y_all)))),
        "zeroshot_a_to_b_mae_holdout": float(np.mean(np.abs(y_all[cut:] - preds_los_all[cut:]))),
        "zeroshot_a_to_b_auc_holdout": roc_auc(y_bin_all[cut:], scores_auc_all[cut:]),
        "target_median_mae_holdout": float(np.mean(np.abs(y_all[cut:] - np.median(y_all[:cut])))),
        "target_raw_bow_b_mae_128_holdout": _predict_mae(
            bow_b_all[sup_idx], y_all[sup_idx], bow_b_all[cut:], y_all[cut:]
        ),
        "target_raw_bow_b_auc_128_holdout": _predict_auc(
            bow_b_all[sup_idx], y_bin_all[sup_idx], bow_b_all[cut:], y_bin_all[cut:]
        ),
    }


def run_seed(
    split: FourWaySplit,
    vocab_a: dict[str, int],
    vocab_b: dict[str, int],
    bow_a: tuple[FloatArray, FloatArray],
    bow_b: tuple[FloatArray, FloatArray],
    target_admissions: Sequence[DualViewAdmission],
    seed: int,
) -> SeedResult:
    """Run all three pairing policies and cross-hospital transfer for one seed."""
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

    bow_a_probe, bow_a_test = bow_a
    bow_b_probe, bow_b_test = bow_b

    policies: dict[str, dict[str, float]] = {}
    cross_hospital: dict[str, float] = {}

    for pairing in PAIRINGS:
        print(f"Training seed={seed} pairing={pairing}", file=sys.stderr, flush=True)
        model_a, stats_a = train_temporal_jepa(enc_va, vocab_a, pairing, seed)
        model_b, stats_b = train_temporal_jepa(enc_vb, vocab_b, pairing, seed + 1000)

        za_enc = encode_sequences(model_a, enc_va, vocab_a)
        zb_enc = encode_sequences(model_b, enc_vb, vocab_b)
        mu_a = za_enc.mean(axis=0, keepdims=True)
        mu_b = zb_enc.mean(axis=0, keepdims=True)

        za_align = encode_sequences(model_a, align_va, vocab_a) - mu_a
        zb_align = encode_sequences(model_b, align_vb, vocab_b) - mu_b
        za_probe = encode_sequences(model_a, probe_va, vocab_a) - mu_a
        zb_probe = encode_sequences(model_b, probe_vb, vocab_b) - mu_b
        za_test_raw = encode_sequences(model_a, test_va, vocab_a)
        zb_test_raw = encode_sequences(model_b, test_vb, vocab_b)
        za_test = za_test_raw - mu_a
        zb_test = zb_test_raw - mu_b

        rotation = fit_rotation(zb_align, za_align)
        aligned_b_test = zb_test @ rotation
        aligned_a_test = za_test @ rotation.T

        rank_a = float(effective_rank(torch.from_numpy(za_test_raw)))
        rank_b = float(effective_rank(torch.from_numpy(zb_test_raw)))
        align_rmse = float(np.sqrt(np.square(za_test - aligned_b_test).mean()))

        metrics: dict[str, float] = {
            "alignment_rmse": align_rmse,
            "effective_rank_a": rank_a,
            "effective_rank_b": rank_b,
            "train_loss_a": stats_a["final_loss"],
            "train_loss_b": stats_b["final_loss"],
            "train_inv_mse_a": stats_a["final_invariance_mse"],
            "train_inv_mse_b": stats_b["final_invariance_mse"],
        }
        metrics.update(retrieval_metrics(aligned_b_test, za_test))
        metrics.update(
            _evaluate_downstream(
                za_probe,
                zb_probe,
                za_test,
                zb_test,
                aligned_b_test,
                aligned_a_test,
                bow_a_probe,
                bow_b_probe,
                bow_a_test,
                bow_b_test,
                y_probe,
                y_test,
                probe_perm,
            )
        )
        policies[pairing] = metrics

        if pairing == "matched_admission" and target_admissions:
            head_a_los = _ridge_head(za_probe, np.log1p(y_probe))
            head_a_auc = fit_logistic_head(za_probe, (y_probe >= PROLONGED_THRESHOLD_DAYS).astype(np.int64))
            cross_hospital = _evaluate_cross_hospital(
                model_a,
                model_b,
                vocab_a,
                vocab_b,
                mu_a,
                mu_b,
                rotation,
                head_a_los,
                head_a_auc,
                target_admissions,
                seed,
            )

    return {"policies": policies, "cross_hospital": cross_hospital}


def benchmark(db_path: Path, source: str = SOURCE, target_source: str = TARGET_SOURCE) -> dict[str, object]:
    """Run the full multi-view JCube JEPA benchmark and return JSON-serializable summary."""
    print(f"Loading {source} and {target_source} from {db_path}...", file=sys.stderr, flush=True)
    admissions = load_dual_view_admissions(db_path, source=source)
    target_admissions = load_dual_view_admissions(db_path, source=target_source)
    split = split_four_way(admissions)

    vocab_a = build_view_vocabulary([row.view_a for row in split.encoder], VIEW_A_SOURCES)
    vocab_b = build_view_vocabulary([row.view_b for row in split.encoder], VIEW_B_SOURCES)
    bow_a = (
        raw_bow_features([row.view_a for row in split.probe], vocab_a),
        raw_bow_features([row.view_a for row in split.test], vocab_a),
    )
    bow_b = (
        raw_bow_features([row.view_b for row in split.probe], vocab_b),
        raw_bow_features([row.view_b for row in split.test], vocab_b),
    )

    runs = {
        seed: run_seed(split, vocab_a, vocab_b, bow_a, bow_b, target_admissions, seed)
        for seed in SEEDS
    }

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for pairing in PAIRINGS:
        summary[pairing] = {}
        keys = list(runs[SEEDS[0]]["policies"][pairing].keys())
        for key in keys:
            vals = [float(runs[seed]["policies"][pairing][key]) for seed in SEEDS]
            summary[pairing][key] = {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else 0.0}

    cross_summary: dict[str, dict[str, float]] = {}
    if target_admissions:
        cross_keys = list(runs[SEEDS[0]]["cross_hospital"].keys())
        for key in cross_keys:
            vals = [float(runs[seed]["cross_hospital"][key]) for seed in SEEDS]
            cross_summary[key] = {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else 0.0}

    matched = summary["matched_admission"]
    controls = [summary[p] for p in PAIRINGS if p != "matched_admission"]
    gates = {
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
        "cross_hospital_beats_median": bool(
            cross_summary
            and cross_summary["zeroshot_a_to_b_mae_all"]["mean"] < cross_summary["target_median_mae_all"]["mean"]
            and cross_summary["zeroshot_a_to_b_auc_all"]["mean"] > 0.55
        ),
    }

    test_rem = np.array([row.remaining_days for row in split.test], dtype=np.float64)
    return {
        "dataset": db_path.name,
        "duckdb": duckdb.__version__,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "source": source,
        "target_source": target_source,
        "landmark_days": LANDMARK_DAYS,
        "latent_dim": LATENT_DIM,
        "epochs": EPOCHS,
        "reg_weight": REG_WEIGHT,
        "label_budgets": list(LABEL_BUDGETS) + ["full"],
        "seeds": list(SEEDS),
        "vocab_sizes": {"view_a": len(vocab_a), "view_b": len(vocab_b)},
        "counts": {
            "total": len(admissions),
            "encoder": len(split.encoder),
            "alignment": len(split.alignment),
            "probe": len(split.probe),
            "test": len(split.test),
            "target_hospital": len(target_admissions),
        },
        "split_date_ranges": {
            "encoder": [split.encoder[0].day.isoformat(), split.encoder[-1].day.isoformat()],
            "alignment": [split.alignment[0].day.isoformat(), split.alignment[-1].day.isoformat()],
            "probe": [split.probe[0].day.isoformat(), split.probe[-1].day.isoformat()],
            "test": [split.test[0].day.isoformat(), split.test[-1].day.isoformat()],
        },
        "test_target_stats": {
            "remaining_days_p50_p90": np.quantile(test_rem, [0.5, 0.9]).tolist(),
            "prolonged_stay_rate_ge_7d": float(np.mean(test_rem >= PROLONGED_THRESHOLD_DAYS)),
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
