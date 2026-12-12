# MINIMAL_PYTORCH_REQUIRED: Optional PyTorch module; core package imports safely without torch.
"""HyperTailFlow: Schema-Agnostic Normalizing Flow Synthesized by Hypernetworks.

Combines ``PerceiverLoRAHypernet`` and ``FastWeightTemporalMemory`` (from
``event_jepa_cube.hyper_encoder``) with the exact heavy-tailed normalizing flow
building blocks of ``tail_flow.py`` (``GPDMarginalPIT`` and linear-tail
Rational-Quadratic Splines):

1. ``ColumnCardExtractor`` computes fixed-width, permutation-equivariant 12-D
   statistical cards (skewness, log excess kurtosis, Grimshaw GPD upper/lower tail
   indices, IQR ratio, uniqueness/mode stats, cross-correlation & SVD loadings) plus
   optional text/semantic embeddings for any variable dimension ``D >= 1``.
2. ``PerceiverFlowHypernet`` maps ``(D, card_dim)`` column cards into per-block
   schema LoRA adapters (``delta_w``) and exact orthogonal Householder reflection
   vectors via cross-attention, enabling zero-shot flow instantiation across arbitrary
   unseen table schemas in a single forward pass.
3. ``_HyperHouseholderMix`` and ``_HyperRQSCouplingLayer`` execute dimension-agnostic
   invertible mixing and spline coupling while preserving exact normalized log-density
   (``int p(x | S) dx == 1`` identically).
4. ``IrregularFastWeightContext`` wraps ``FastWeightTemporalMemory`` with continuous-time
   ``exp(-lambda * dt)`` decay to condition normalizing flows on strictly causal
   irregular-time event streams (e.g., EHR labs).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy import stats as sp_stats
from torch import Tensor

from .db_connectors import TabularArrowAdapter, coerce_to_arrow, is_tabular_arrow_like
from .hyper_encoder import FastWeightTemporalMemory, PerceiverLoRAHypernet
from .tail_flow import GPDMarginalPIT, _rqs_forward_and_inverse, _student_t_log_const

FloatArray = NDArray[np.float64]

STAT_CARD_DIM = 12


def _multivariate_student_t_log_probs(
    u: Tensor,
    means: Tensor,
    prec_cholesky: Tensor,
    df: Tensor | float,
) -> Tensor:
    """Evaluate exact component log densities ``(B, K)`` for ``Sigma^-1 = L^T L``."""
    diff = u.unsqueeze(1) - means.unsqueeze(0)  # (B, K, D)
    whitened = torch.einsum("kij,bkj->bki", prec_cholesky, diff)
    quad = (whitened * whitened).sum(dim=-1)  # (B, K)
    d_f = float(u.shape[-1])
    log_det_half = torch.log(torch.diagonal(prec_cholesky, dim1=-2, dim2=-1).clamp(min=1e-6)).sum(dim=-1)
    df_t = torch.as_tensor(df, device=u.device, dtype=u.dtype)
    log_norm = (
        torch.lgamma(0.5 * (df_t + d_f))
        - torch.lgamma(0.5 * df_t)
        - 0.5 * d_f * torch.log(df_t * math.pi)
        + log_det_half
    )
    return log_norm.unsqueeze(0) - 0.5 * (df_t + d_f).unsqueeze(0) * torch.log1p(quad / df_t.unsqueeze(0))


def _fit_shrunk_covariance_cholesky(
    u: Tensor,
    center: Tensor,
    *,
    df: float,
    min_shrink: float = 0.05,
    fallback_cov: Tensor | None = None,
) -> Tensor:
    """Compute Empirical-Bayes shrunk Student-t scale precision factor ``L = C^-1``."""
    n, d = u.shape
    if n < 3:
        if fallback_cov is not None:
            c = torch.linalg.cholesky(fallback_cov)
            eye = torch.eye(d, device=u.device, dtype=u.dtype)
            return cast(Tensor, torch.linalg.solve_triangular(c, eye, upper=False))
        scale = math.sqrt(max(df, 2.5) / max(df - 2.0, 0.5))
        return torch.eye(d, device=u.device, dtype=u.dtype) * scale

    centered = u - center.unsqueeze(0)
    cov = (centered.t() @ centered) / float(max(1, n - 1))
    diag_mean = torch.diagonal(cov).mean().clamp(min=0.05)
    eye = torch.eye(d, device=u.device, dtype=u.dtype)
    alpha = min(0.85, max(min_shrink, float(d) / float(d + n)))
    if fallback_cov is not None:
        cov_shrunk = (1.0 - alpha) * cov + alpha * fallback_cov
    else:
        cov_shrunk = (1.0 - alpha) * cov + alpha * diag_mean * eye
    # Convert covariance to Student-t scale matrix: Sigma = ((df - 2) / df) * Cov(U)
    t_scale_factor = max(df - 2.0, 0.5) / max(df, 2.5)
    scale_mat = cov_shrunk * t_scale_factor + 1e-3 * eye
    c = torch.linalg.cholesky(scale_mat)
    return cast(Tensor, torch.linalg.solve_triangular(c, eye, upper=False))


class ColumnCardExtractor:
    """Extract permutation-equivariant 12-D statistical + optional semantic column cards."""

    def __init__(
        self,
        *,
        text_dim: int = 0,
        pit_df: float = 8.0,
        tail_quantile: float = 0.05,
        max_stat_rows: int = 4096,
    ) -> None:
        self.text_dim = int(text_dim)
        self.pit_df = float(pit_df)
        self.tail_quantile = float(tail_quantile)
        self.max_stat_rows = int(max_stat_rows)

    def extract(
        self,
        x_ref: NDArray[Any] | Tensor,
        *,
        column_text_embs: NDArray[Any] | Tensor | None = None,
        pit: GPDMarginalPIT | None = None,
        seed: int = 42,
    ) -> tuple[GPDMarginalPIT, FloatArray, FloatArray]:
        """Fit/reuse ``GPDMarginalPIT`` on ``x_ref`` and return ``(pit, cards (D, card_dim), log_freqs (D,))``."""
        x_np = x_ref.detach().cpu().numpy() if isinstance(x_ref, Tensor) else np.asarray(x_ref, dtype=np.float64)
        if x_np.ndim == 1:
            x_np = x_np[:, None]
        n, d = x_np.shape

        if pit is None:
            pit = GPDMarginalPIT(mode="gpd_pit", pit_df=self.pit_df, tail_quantile=self.tail_quantile).fit(x_np)

        if n > self.max_stat_rows:
            rng = np.random.default_rng(seed)
            sel = rng.choice(n, size=self.max_stat_rows, replace=False)
            x_sub = x_np[sel]
        else:
            x_sub = x_np

        z_sub, _ = pit.forward_np(x_sub)
        n_s = max(1, x_sub.shape[0])

        # Compute cross-column correlation and top-3 absolute singular loadings in PIT space
        if d > 1:
            z_std = z_sub.std(axis=0)
            valid_corr = z_std > 1e-8
            corr = np.eye(d, dtype=np.float64)
            if int(np.sum(valid_corr)) > 1:
                c_sub = np.corrcoef(z_sub[:, valid_corr], rowvar=False)
                c_sub = np.where(np.isfinite(c_sub), c_sub, 0.0)
                idx_v = np.where(valid_corr)[0]
                corr[np.ix_(idx_v, idx_v)] = c_sub
            np.fill_diagonal(corr, 1.0)
            abs_corr = np.abs(corr)
            np.fill_diagonal(abs_corr, 0.0)
            mean_abs_corr = abs_corr.sum(axis=1) / float(d - 1)
            max_abs_corr = abs_corr.max(axis=1)
            _, _, vt = np.linalg.svd(corr, full_matrices=False)
            top3 = np.zeros((d, 3), dtype=np.float64)
            k_sv = min(3, vt.shape[0])
            top3[:, :k_sv] = np.abs(vt[:k_sv].T) * math.sqrt(float(d))
        else:
            mean_abs_corr = np.zeros(1, dtype=np.float64)
            max_abs_corr = np.zeros(1, dtype=np.float64)
            top3 = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)

        stat_cards = np.zeros((d, STAT_CARD_DIM), dtype=np.float64)
        log_freqs = np.zeros(d, dtype=np.float64)
        for j in range(d):
            col = x_sub[:, j]
            col_fin = col[np.isfinite(col)]
            if col_fin.size == 0:
                col_fin = np.zeros(4, dtype=np.float64)
            rounded = np.round(col_fin, 6)
            uniq_vals, counts = np.unique(rounded, return_counts=True)
            n_u = float(uniq_vals.size)
            mode_frac = float(np.max(counts)) / float(col_fin.size)
            sd = float(np.std(col_fin))
            iqr = float(np.quantile(col_fin, 0.75) - np.quantile(col_fin, 0.25))
            iqr_ratio = float(np.clip(iqr / max(sd, 1e-6), 0.0, 2.0)) / 2.0
            if sd > 1e-8 and col_fin.size >= 4:
                sk = float(np.clip(sp_stats.skew(col_fin, bias=False), -5.0, 5.0)) / 5.0
                ku = float(sp_stats.kurtosis(col_fin, fisher=True, bias=False))
                ku_feat = float(np.clip(math.log1p(max(ku, 0.0)) / 4.0, -1.0, 1.0))
            else:
                sk, ku_feat = 0.0, 0.0

            p_j = pit._params[j] if j < len(pit._params) else {"xi_l": 0.0, "xi_u": 0.0}
            xi_l = float(p_j["xi_l"]) / 1.25
            xi_u = float(p_j["xi_u"]) / 1.25
            log_u_ratio = math.log1p(n_u) / max(math.log1p(float(n_s)), 1e-6)

            stat_cards[j, 0] = sk if math.isfinite(sk) else 0.0
            stat_cards[j, 1] = ku_feat if math.isfinite(ku_feat) else 0.0
            stat_cards[j, 2] = xi_l
            stat_cards[j, 3] = xi_u
            stat_cards[j, 4] = iqr_ratio
            stat_cards[j, 5] = log_u_ratio
            stat_cards[j, 6] = mode_frac
            stat_cards[j, 7] = float(mean_abs_corr[j])
            stat_cards[j, 8] = float(max_abs_corr[j])
            stat_cards[j, 9] = float(top3[j, 0])
            stat_cards[j, 10] = float(top3[j, 1])
            stat_cards[j, 11] = float(top3[j, 2])
            log_freqs[j] = math.log1p(n_u)

        if self.text_dim > 0:
            if column_text_embs is not None:
                t_np = (
                    column_text_embs.detach().cpu().numpy()
                    if isinstance(column_text_embs, Tensor)
                    else np.asarray(column_text_embs, dtype=np.float64)
                )
                if t_np.shape[0] != d:
                    raise ValueError(f"Expected column_text_embs rows={d}, got {t_np.shape[0]}")
                t_pad = np.zeros((d, self.text_dim), dtype=np.float64)
                k_t = min(self.text_dim, t_np.shape[1])
                t_pad[:, :k_t] = t_np[:, :k_t]
            else:
                t_pad = np.zeros((d, self.text_dim), dtype=np.float64)
            cards = np.concatenate((stat_cards, t_pad), axis=1)
        else:
            cards = stat_cards

        return pit, np.where(np.isfinite(cards), cards, 0.0), log_freqs


class PerceiverFlowHypernet(nn.Module):
    """Synthesize column embeddings, per-block LoRA deltas, and Householder rotations for any D."""

    def __init__(
        self,
        card_dim: int = STAT_CARD_DIM,
        col_dim: int = 32,
        hidden_dim: int = 64,
        num_blocks: int = 3,
        lora_rank: int = 8,
        num_reflections: int = 4,
    ) -> None:
        super().__init__()
        self.card_dim = int(card_dim)
        self.col_dim = int(col_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.num_reflections = int(num_reflections)

        self.card_encoder = nn.Sequential(
            nn.LayerNorm(self.card_dim),
            nn.Linear(self.card_dim, col_dim * 2),
            nn.GELU(),
            nn.Linear(col_dim * 2, col_dim),
            nn.LayerNorm(col_dim),
        )
        self.block_loras = nn.ModuleList(
            [
                PerceiverLoRAHypernet(
                    text_dim=col_dim,
                    in_dim=hidden_dim,
                    out_dim=hidden_dim,
                    lora_rank=lora_rank,
                    hidden_dim=hidden_dim,
                    alpha=1.0,
                )
                for _ in range(num_blocks)
            ]
        )
        # Per-block Householder reflection query bank -> yields (M, D) orthonormal reflection vectors
        self.householder_queries = nn.Parameter(
            torch.randn(num_blocks, num_reflections, col_dim) * (1.0 / math.sqrt(float(col_dim)))
        )
        self.householder_key = nn.Linear(col_dim, col_dim, bias=False)

    def forward(self, cards: Tensor, col_log_freqs: Tensor) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        """Compile variable-D column cards into ``(col_emb (D, col_dim), delta_ws, householder_vs)``."""
        col_emb = self.card_encoder(cards)  # (D, col_dim)
        h_keys = self.householder_key(col_emb)  # (D, col_dim)
        delta_ws: list[Tensor] = []
        householder_vs: list[Tensor] = []
        scale = 1.0 / math.sqrt(float(self.col_dim))
        for b_idx, lora_mod in enumerate(self.block_loras):
            assert isinstance(lora_mod, PerceiverLoRAHypernet)
            _, _, dw = lora_mod(col_emb, col_log_freqs)
            delta_ws.append(dw)
            # (M, col_dim) @ (col_dim, D) -> (M, D), unit-normalized rows
            raw_v = (self.householder_queries[b_idx] @ h_keys.t()) * scale
            v_hat = F.normalize(raw_v, dim=-1, eps=1e-6)
            householder_vs.append(v_hat)
        return col_emb, delta_ws, householder_vs


class _HyperHouseholderMix(nn.Module):
    """Exact orthogonal reflection stack H = H_M ... H_1 (det = +-1, log_det = 0 for any D)."""

    def forward(self, x: Tensor, v_stack: Tensor) -> tuple[Tensor, Tensor]:
        h = x
        v_hat = F.normalize(v_stack, dim=-1, eps=1e-6)
        for m in range(v_hat.shape[0]):
            v = v_hat[m]
            proj = (h @ v).unsqueeze(-1)
            h = h - 2.0 * proj * v.unsqueeze(0)
        return h, torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

    def inverse(self, y: Tensor, v_stack: Tensor) -> tuple[Tensor, Tensor]:
        h = y
        v_hat = F.normalize(v_stack, dim=-1, eps=1e-6)
        for m in range(v_hat.shape[0] - 1, -1, -1):
            v = v_hat[m]
            proj = (h @ v).unsqueeze(-1)
            h = h - 2.0 * proj * v.unsqueeze(0)
        return h, torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)


class _HyperRQSCouplingLayer(nn.Module):
    """Variable-D permutation-equivariant Rational-Quadratic Spline coupling with schema LoRA."""

    def __init__(
        self,
        *,
        col_dim: int = 32,
        hidden_dim: int = 64,
        num_bins: int = 8,
        tail_bound: float = 5.0,
        context_dim: int = 0,
        mask_parity: int = 0,
    ) -> None:
        super().__init__()
        self.col_dim = int(col_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_bins = int(num_bins)
        self.tail_bound = float(tail_bound)
        self.context_dim = int(context_dim)
        self.mask_parity = int(mask_parity)

        self.tok_net = nn.Sequential(
            nn.Linear(1 + col_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.q_proj = nn.Linear(col_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ctx_proj = nn.Linear(context_dim, hidden_dim) if context_dim > 0 else None

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.base_linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.to_spline = nn.Linear(hidden_dim, 3 * num_bins - 1)
        nn.init.zeros_(self.to_spline.weight)
        nn.init.zeros_(self.to_spline.bias)

    @staticmethod
    def _partition(dim: int, parity: int) -> tuple[list[int], list[int]]:
        idx_a = [i for i in range(dim) if (i + parity) % 2 == 0]
        idx_b = [i for i in range(dim) if (i + parity) % 2 == 1]
        if not idx_a or not idx_b:
            idx_a = list(range(dim // 2))
            idx_b = list(range(dim // 2, dim))
        return idx_a, idx_b

    def _spline_params(
        self,
        x_a: Tensor,
        col_emb: Tensor,
        idx_a: list[int],
        idx_b: list[int],
        delta_w: Tensor,
        context: Tensor | None,
        delta_spline_w: Tensor | None = None,
        delta_spline_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        b = x_a.shape[0]
        q_b = self.q_proj(col_emb[idx_b])  # (|B|, H)
        if idx_a:
            ca = col_emb[idx_a].unsqueeze(0).expand(b, len(idx_a), -1)
            tok_in = torch.cat((x_a.unsqueeze(-1), ca), dim=-1)
            tok = self.tok_net(tok_in)  # (B, |A|, H)
            k = self.k_proj(tok)
            v = self.v_proj(tok)
            logits = torch.einsum("qh,bah->bqa", q_b, k) / math.sqrt(float(self.hidden_dim))
            attn = F.softmax(logits, dim=-1)
            pooled = torch.einsum("bqa,bah->bqh", attn, v) + q_b.unsqueeze(0)
        else:
            pooled = q_b.unsqueeze(0).expand(b, len(idx_b), -1)

        if self.ctx_proj is not None and context is not None:
            pooled = pooled + self.ctx_proj(context).unsqueeze(1)

        h1 = F.silu(self.norm1(pooled))
        h2 = F.linear(h1, self.base_linear.weight, self.base_linear.bias) + F.linear(h1, delta_w)
        h_out = F.silu(self.norm2(h1 + h2))
        raw = self.to_spline(h_out)  # (B, |B|, 3*K - 1)
        if delta_spline_w is not None:
            raw = raw + F.linear(h_out, delta_spline_w, delta_spline_b)
        elif delta_spline_b is not None:
            raw = raw + delta_spline_b
        nb = self.num_bins
        return raw[..., :nb], raw[..., nb : 2 * nb], raw[..., 2 * nb :]

    def forward(
        self,
        x: Tensor,
        col_emb: Tensor,
        delta_w: Tensor,
        context: Tensor | None = None,
        delta_spline_w: Tensor | None = None,
        delta_spline_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        d = x.shape[1]
        if d == 1:
            return x, torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        idx_a, idx_b = self._partition(d, self.mask_parity)
        x_a = x[:, idx_a]
        x_b = x[:, idx_b]
        w, h, der = self._spline_params(
            x_a,
            col_emb,
            idx_a,
            idx_b,
            delta_w,
            context,
            delta_spline_w=delta_spline_w,
            delta_spline_b=delta_spline_b,
        )
        y_b, ld = _rqs_forward_and_inverse(x_b, w, h, der, inverse=False, tail_bound=self.tail_bound)
        y = x.clone()
        y[:, idx_b] = y_b
        return y, ld

    def inverse(
        self,
        y: Tensor,
        col_emb: Tensor,
        delta_w: Tensor,
        context: Tensor | None = None,
        delta_spline_w: Tensor | None = None,
        delta_spline_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        d = y.shape[1]
        if d == 1:
            return y, torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        idx_a, idx_b = self._partition(d, self.mask_parity)
        y_a = y[:, idx_a]
        y_b = y[:, idx_b]
        w, h, der = self._spline_params(
            y_a,
            col_emb,
            idx_a,
            idx_b,
            delta_w,
            context,
            delta_spline_w=delta_spline_w,
            delta_spline_b=delta_spline_b,
        )
        x_b, ld = _rqs_forward_and_inverse(y_b, w, h, der, inverse=True, tail_bound=self.tail_bound)
        x = y.clone()
        x[:, idx_b] = x_b
        return x, ld


class IrregularFastWeightContext(nn.Module):
    """Continuous-time causal FastWeightTemporalMemory adapter for variable-D irregular streams."""

    def __init__(
        self,
        *,
        col_dim: int = 32,
        embed_dim: int = 48,
        key_dim: int = 16,
        val_dim: int = 16,
        num_probes: int = 4,
        context_dim: int = 32,
    ) -> None:
        super().__init__()
        self.col_dim = int(col_dim)
        self.embed_dim = int(embed_dim)
        self.context_dim = int(context_dim)
        readout_dim = num_probes * val_dim

        self.step_pool_net = nn.Sequential(
            nn.Linear(1 + col_dim, embed_dim),
            nn.GELU(),
        )
        self.pool_gate = nn.Linear(embed_dim, 1)
        self.to_emb = nn.Linear(embed_dim, embed_dim)
        self.to_key = nn.Linear(embed_dim, key_dim)
        self.to_val = nn.Linear(embed_dim, val_dim)

        self.memory = FastWeightTemporalMemory(
            embed_dim=embed_dim,
            key_dim=key_dim,
            val_dim=val_dim,
            num_probes=num_probes,
        )
        self.col_readout_net = nn.Sequential(
            nn.Linear(readout_dim + col_dim, 64),
            nn.SiLU(),
        )
        self.delta_mu_head = nn.Linear(64, 1)
        self.log_scale_head = nn.Linear(64, 1)
        self.ctx_head = nn.Linear(readout_dim, context_dim)
        nn.init.zeros_(self.delta_mu_head.weight)
        nn.init.zeros_(self.delta_mu_head.bias)
        nn.init.zeros_(self.log_scale_head.weight)
        nn.init.zeros_(self.log_scale_head.bias)

    def _encode_steps(self, z_seq: Tensor, col_emb: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Pool variable-D steps ``(B, T, D)`` into ``(emb, key, val)`` of shapes ``(B, T, ...)``."""
        b, t_len, d = z_seq.shape
        c_exp = col_emb.view(1, 1, d, -1).expand(b, t_len, d, -1)
        tok = self.step_pool_net(torch.cat((z_seq.unsqueeze(-1), c_exp), dim=-1))  # (B, T, D, E)
        attn = F.softmax(self.pool_gate(tok), dim=2)  # (B, T, D, 1)
        pooled = (attn * tok).sum(dim=2)  # (B, T, E)
        emb = self.to_emb(pooled)
        key = F.normalize(self.to_key(pooled), dim=-1, eps=1e-6)
        val = F.normalize(self.to_val(pooled), dim=-1, eps=1e-6)
        return emb, key, val

    def forward(
        self,
        z_seq: Tensor,
        dts: Tensor,
        mask: Tensor,
        col_emb: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Causal forward returning ``(delta_mu (B,T,D), log_scale (B,T,D), ctx (B,T,C))`` + zero lookahead."""
        b, t_len, d = z_seq.shape
        embs, keys, vals = self._encode_steps(z_seq, col_emb)
        state = self.memory.init_state(b, z_seq.device, z_seq.dtype)

        readouts: list[Tensor] = []
        for t in range(t_len):
            # Strict causality: read memory accumulated purely from steps < t BEFORE updating with step t!
            readouts.append(self.memory.readout(state))
            state = self.memory.step(state, embs[:, t], keys[:, t], vals[:, t], dts[:, t], mask[:, t])

        ro = torch.stack(readouts, dim=1)  # (B, T, readout_dim)
        ctx = self.ctx_head(ro)  # (B, T, C)
        ro_exp = ro.unsqueeze(2).expand(b, t_len, d, -1)
        ce_exp = col_emb.view(1, 1, d, -1).expand(b, t_len, d, -1)
        feat = self.col_readout_net(torch.cat((ro_exp, ce_exp), dim=-1))
        delta_mu = 0.25 * self.delta_mu_head(feat).squeeze(-1)
        log_scale = self.log_scale_head(feat).squeeze(-1).clamp(-3.0, 3.0)
        return delta_mu, log_scale, ctx


@dataclass
class HyperTailFlowConfig:
    """Configuration for schema-agnostic HyperTailFlow."""

    text_dim: int = 0
    col_dim: int = 32
    hidden_dim: int = 64
    num_blocks: int = 3
    lora_rank: int = 8
    num_reflections: int = 4
    num_bins: int = 8
    tail_bound: float = 5.0
    pit_df: float = 8.0
    tail_quantile: float = 0.05
    temporal_context_dim: int = 32
    enable_temporal: bool = True
    seed: int = 42
    device: str = "cpu"


@dataclass
class CompiledTableFlow:
    """In-memory compiled normalizing flow & Empirical-Bayes Student-t prototypes for one table."""

    dim: int
    pit: GPDMarginalPIT
    col_emb: Tensor
    delta_ws: list[Tensor]
    householder_vs: list[Tensor]
    adapt_shift: Tensor
    adapt_log_scale: Tensor
    base_means: Tensor  # (K, D)
    base_chol: Tensor  # (K, D, D) where Sigma_c^-1 = L_c^T L_c
    base_df: Tensor  # (K,)
    mix_weights: Tensor  # (K,)
    num_classes: int = 0
    classes: NDArray[Any] | None = None
    cls_temperature: float = 1.0
    compile_ms: float = 0.0
    delta_spline_ws: list[Tensor] | None = None
    delta_spline_bs: list[Tensor] | None = None
    tabular_adapter: TabularArrowAdapter | None = None
    _hyper: HyperTailFlow | None = field(default=None, repr=False)

    def _require_hyper(self) -> HyperTailFlow:
        if self._hyper is None:
            raise RuntimeError("CompiledTableFlow is not bound to a HyperTailFlow instance")
        return self._hyper

    def predict_all(self, x: Any, *, batch_size: int = 512) -> HyperTailFlowOutput:
        """Single-pass evaluation over Arrow tables, TableRefs, DataFrames, NumPy, or Tensors."""
        return cast(HyperTailFlowOutput, self._require_hyper().predict_all(self, x, batch_size=batch_size))

    def predict(self, x: Any, *, batch_size: int = 512) -> NDArray[Any]:
        """Scikit-learn style ``.predict()`` returning class labels (if supervised) or anomaly scores."""
        out = self.predict_all(x, batch_size=batch_size)
        if out.class_probs is not None:
            idx = np.argmax(out.class_probs.numpy(), axis=-1)
            return np.asarray(self.classes[idx]) if self.classes is not None else idx
        return cast(NDArray[Any], out.anomaly_score.numpy().astype(np.float64))

    def predict_proba(self, x: Any, *, batch_size: int = 512) -> FloatArray:
        """Return ``(B, C)`` calibrated Bayes class posteriors."""
        out = self.predict_all(x, batch_size=batch_size)
        if out.class_probs is None:
            raise ValueError("CompiledTableFlow was not compiled with class labels (num_classes < 2)")
        return cast(FloatArray, out.class_probs.numpy().astype(np.float64))

    def log_prob(self, x: Any, *, batch_size: int = 512) -> FloatArray:
        """Return ``(B,)`` exact normalized log-likelihoods."""
        return cast(FloatArray, self.predict_all(x, batch_size=batch_size).log_prob.numpy().astype(np.float64))

    def score_anomalies(self, x: Any, *, batch_size: int = 512) -> FloatArray:
        """Return ``(B,)`` coordinate-invariant anomaly scores."""
        return cast(FloatArray, self.predict_all(x, batch_size=batch_size).anomaly_score.numpy().astype(np.float64))

    def transform(self, x: Any, *, batch_size: int = 512) -> FloatArray:
        """Exact forward bijective mapping ``x -> u`` into latent Student-t space."""
        return cast(FloatArray, self._require_hyper().transform(self, x, batch_size=batch_size))

    def inverse_transform(self, u: NDArray[Any] | Tensor, *, batch_size: int = 512) -> FloatArray:
        """Exact inverse bijective mapping ``u -> x`` back to input feature space."""
        return cast(FloatArray, self._require_hyper().inverse_transform(self, u, batch_size=batch_size))

    def score(self, x: Any, y: Any = None, *, batch_size: int = 512) -> float:
        """Scikit-learn compatible score: accuracy when labeled, mean exact log-likelihood otherwise."""
        if y is None and self.num_classes >= 2 and self.tabular_adapter is not None:
            tgt = self.tabular_adapter.target_name
            if tgt is not None and is_tabular_arrow_like(x):
                tbl = coerce_to_arrow(x)
                if tgt in tbl.schema.names:
                    y = tbl.column(tgt).to_numpy(zero_copy_only=False)
        if y is not None and self.num_classes >= 2:
            y_np = y.detach().cpu().numpy() if isinstance(y, Tensor) else np.asarray(y)
            return float(np.mean(self.predict(x, batch_size=batch_size) == y_np))
        return float(np.mean(self.log_prob(x, batch_size=batch_size)))

    def predict_arrow(self, x: Any, *, keep_columns: bool = True, batch_size: int = 512) -> pa.Table:
        """Run a single unified pass and return a typed ``pyarrow.Table`` ready for ``db.write()``."""
        return self._require_hyper().predict_arrow(self, x, keep_columns=keep_columns, batch_size=batch_size)


@dataclass
class HyperTailFlowOutput:
    """Single-pass inference outputs from a compiled ``HyperTailFlow`` table flow."""

    log_prob: Tensor
    marginal_log_prob: Tensor
    latent_anomaly_score: Tensor
    anomaly_score: Tensor
    class_probs: Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class HyperTailFlow(nn.Module):
    """Variable-D heavy-tailed normalizing flow synthesized zero-shot by a Perceiver hypernetwork."""

    def __init__(self, config: HyperTailFlowConfig | None = None, **config_kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = HyperTailFlowConfig(**config_kwargs)
        elif config_kwargs:
            raise TypeError("Pass either a HyperTailFlowConfig instance or keyword arguments, not both")
        self.config = config
        torch.manual_seed(config.seed)
        self.card_extractor = ColumnCardExtractor(
            text_dim=config.text_dim,
            pit_df=config.pit_df,
            tail_quantile=config.tail_quantile,
        )
        self.hypernet = PerceiverFlowHypernet(
            card_dim=STAT_CARD_DIM + config.text_dim,
            col_dim=config.col_dim,
            hidden_dim=config.hidden_dim,
            num_blocks=config.num_blocks,
            lora_rank=config.lora_rank,
            num_reflections=config.num_reflections,
        )
        ctx_dim = config.temporal_context_dim if config.enable_temporal else 0
        self.householder = _HyperHouseholderMix()
        self.couplings = nn.ModuleList(
            [
                _HyperRQSCouplingLayer(
                    col_dim=config.col_dim,
                    hidden_dim=config.hidden_dim,
                    num_bins=config.num_bins,
                    tail_bound=config.tail_bound,
                    context_dim=ctx_dim,
                    mask_parity=b % 2,
                )
                for b in range(config.num_blocks)
            ]
        )
        self.temporal_ctx: IrregularFastWeightContext | None = (
            IrregularFastWeightContext(
                col_dim=config.col_dim,
                context_dim=config.temporal_context_dim,
            )
            if config.enable_temporal
            else None
        )
        self.to(torch.device(config.device))

    def _to_device(self, arr: NDArray[Any] | Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
        dev = torch.device(self.config.device)
        if isinstance(arr, Tensor):
            return arr.to(device=dev, dtype=dtype)
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), dtype=dtype, device=dev)

    def flow_forward(
        self,
        z: Tensor,
        col_emb: Tensor,
        delta_ws: list[Tensor],
        householder_vs: list[Tensor],
        *,
        delta_spline_ws: list[Tensor] | None = None,
        delta_spline_bs: list[Tensor] | None = None,
        adapt_shift: Tensor | None = None,
        adapt_log_scale: Tensor | None = None,
        context: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exact invertible forward transform ``z -> (u, log_det)`` for any D."""
        h = z
        ld_sum = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)
        if adapt_shift is not None and adapt_log_scale is not None:
            ls = adapt_log_scale.clamp(-3.5, 3.5)
            h = h * torch.exp(ls).unsqueeze(0) + adapt_shift.unsqueeze(0)
            ld_sum = ld_sum + ls.sum()
        for b_idx, cpl in enumerate(self.couplings):
            assert isinstance(cpl, _HyperRQSCouplingLayer)
            h, ld_h = self.householder(h, householder_vs[b_idx])
            dsw = delta_spline_ws[b_idx] if delta_spline_ws is not None else None
            dsb = delta_spline_bs[b_idx] if delta_spline_bs is not None else None
            h, ld_c = cpl(
                h,
                col_emb,
                delta_ws[b_idx],
                context=context,
                delta_spline_w=dsw,
                delta_spline_b=dsb,
            )
            ld_sum = ld_sum + ld_h + ld_c
        return h, ld_sum

    def flow_inverse(
        self,
        u: Tensor,
        col_emb: Tensor,
        delta_ws: list[Tensor],
        householder_vs: list[Tensor],
        *,
        delta_spline_ws: list[Tensor] | None = None,
        delta_spline_bs: list[Tensor] | None = None,
        adapt_shift: Tensor | None = None,
        adapt_log_scale: Tensor | None = None,
        context: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exact inverse transform ``u -> (z, log_det)`` for any D."""
        h = u
        ld_sum = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)
        for b_idx in range(len(self.couplings) - 1, -1, -1):
            cpl = self.couplings[b_idx]
            assert isinstance(cpl, _HyperRQSCouplingLayer)
            dsw = delta_spline_ws[b_idx] if delta_spline_ws is not None else None
            dsb = delta_spline_bs[b_idx] if delta_spline_bs is not None else None
            h, ld_c = cpl.inverse(
                h,
                col_emb,
                delta_ws[b_idx],
                context=context,
                delta_spline_w=dsw,
                delta_spline_b=dsb,
            )
            h, ld_h = self.householder.inverse(h, householder_vs[b_idx])
            ld_sum = ld_sum + ld_c + ld_h
        if adapt_shift is not None and adapt_log_scale is not None:
            ls = adapt_log_scale.clamp(-3.5, 3.5)
            h = (h - adapt_shift.unsqueeze(0)) * torch.exp(-ls).unsqueeze(0)
            ld_sum = ld_sum - ls.sum()
        return h, ld_sum

    def compile_log_prob_from_tensor(self, compiled: CompiledTableFlow, x: Tensor) -> Tensor:
        """Differentiable exact log_prob(x) on compiled table flow (for autograd Jacobian verification)."""
        z, ld_pit = compiled.pit.forward(x)
        u, ld_flow = self.flow_forward(
            z,
            compiled.col_emb,
            compiled.delta_ws,
            compiled.householder_vs,
            delta_spline_ws=compiled.delta_spline_ws,
            delta_spline_bs=compiled.delta_spline_bs,
            adapt_shift=compiled.adapt_shift,
            adapt_log_scale=compiled.adapt_log_scale,
        )
        comp_lp = _multivariate_student_t_log_probs(u, compiled.base_means, compiled.base_chol, compiled.base_df)
        lw = torch.log(compiled.mix_weights.clamp(min=1e-12)).unsqueeze(0)
        lp_u = torch.logsumexp(comp_lp + lw, dim=-1)
        return lp_u + ld_flow + ld_pit

    @staticmethod
    def _sample_synthetic_task(
        rng: np.random.Generator,
        *,
        dim_range: tuple[int, int],
        n_sup: int,
        n_qry: int,
    ) -> tuple[FloatArray, NDArray[np.int64] | None, FloatArray, NDArray[np.int64] | None]:
        """Generate diverse variable-D synthetic heavy-tailed / correlated / multimodal / XOR tasks."""
        d = int(rng.integers(dim_range[0], dim_range[1] + 1))
        family = int(rng.integers(0, 4))
        n_tot = n_sup + n_qry

        if family == 0:
            # Correlated multivariate Student-t + nonlinear quadratic warp
            df = float(rng.uniform(3.0, 9.0))
            a = rng.normal(0.0, 1.0 / math.sqrt(float(d)), size=(d, d)) + 0.6 * np.eye(d)
            x = rng.standard_t(df=df, size=(n_tot, d)) @ a.T
            if d >= 2:
                x[:, 1] += 0.35 * np.tanh(x[:, 0])
            y = None
        elif family == 1:
            # Bimodal Student-t classification task (random discriminant direction)
            y = rng.integers(0, 2, size=n_tot, dtype=np.int64)
            w = rng.normal(size=d)
            w = w / max(float(np.linalg.norm(w)), 1e-6)
            a = rng.normal(0.0, 0.5 / math.sqrt(float(d)), size=(d, d)) + 0.7 * np.eye(d)
            sep = rng.uniform(1.2, 2.4)
            x = rng.standard_t(df=5.0, size=(n_tot, d)) @ a.T + (2.0 * y - 1.0)[:, None] * (0.5 * sep * w)[None, :]
        elif family == 2:
            # Skewed heavy-tailed + mixed discrete/continuous columns
            a = rng.normal(0.0, 0.6 / math.sqrt(float(d)), size=(d, d)) + 0.7 * np.eye(d)
            g = rng.standard_t(df=4.0, size=(n_tot, d)) @ a.T
            x = np.where(np.arange(d)[None, :] % 3 == 0, np.exp(np.clip(0.45 * g, -3.0, 3.0)), g)
            y = None
        else:
            # Non-linear XOR / interaction Student-t binary classification
            y = rng.integers(0, 2, size=n_tot, dtype=np.int64)
            quad = rng.choice([-1.0, 1.0], size=n_tot)
            x = rng.standard_t(df=4.5, size=(n_tot, d)) * 0.55
            x[:, 0] += 1.3 * quad
            if d >= 2:
                x[:, 1] += 1.3 * np.where(y == 1, -quad, quad)
            if d >= 3:
                x[:, 2] += 0.5 * x[:, 0] * x[:, 1]

        return (
            x[:n_sup],
            y[:n_sup] if y is not None else None,
            x[n_sup:],
            y[n_sup:] if y is not None else None,
        )

    def meta_fit(
        self,
        *,
        synthetic_steps: int = 200,
        dim_range: tuple[int, int] = (4, 32),
        n_sup: int = 160,
        n_qry: int = 128,
        lr: float = 1.5e-3,
        seed: int | None = None,
    ) -> HyperTailFlow:
        """Meta-train PerceiverFlowHypernet + shared couplings purely on variable-D synthetic tasks."""
        use_seed = self.config.seed if seed is None else int(seed)
        rng = np.random.default_rng(use_seed)
        torch.manual_seed(use_seed)

        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, synthetic_steps), eta_min=lr * 0.1
        )
        df_val = self.config.pit_df

        self.train()
        for _ in range(synthetic_steps):
            x_sup, y_sup, x_qry, y_qry = self._sample_synthetic_task(rng, dim_range=dim_range, n_sup=n_sup, n_qry=n_qry)
            pit, cards_np, lf_np = self.card_extractor.extract(x_sup, seed=use_seed)
            z_sup_np, _ = pit.forward_np(x_sup)
            z_qry_np, ld_qry_np = pit.forward_np(x_qry)

            cards_t = self._to_device(cards_np)
            lf_t = self._to_device(lf_np)
            z_sup_t = self._to_device(z_sup_np)
            z_qry_t = self._to_device(z_qry_np)
            ld_qry_t = self._to_device(ld_qry_np.sum(axis=-1))

            col_emb, delta_ws, h_vs = self.hypernet(cards_t, lf_t)
            u_sup, _ = self.flow_forward(z_sup_t, col_emb, delta_ws, h_vs)
            u_qry, ld_flow = self.flow_forward(z_qry_t, col_emb, delta_ws, h_vs)
            d = z_sup_t.shape[1]

            if y_sup is not None and y_qry is not None:
                y_s_t = self._to_device(y_sup, dtype=torch.long)
                y_q_t = self._to_device(y_qry, dtype=torch.long)
                means_list: list[Tensor] = []
                chols_list: list[Tensor] = []
                priors_list: list[float] = []
                # Pooled regularized covariance for small classes
                y_means = torch.stack(
                    [u_sup[y_s_t == c].mean(dim=0) if bool((y_s_t == c).any()) else u_sup.mean(0) for c in range(2)]
                )
                u_centered_pool = u_sup - y_means[y_s_t]
                pool_cov = (u_centered_pool.t() @ u_centered_pool) / float(max(1, u_sup.shape[0] - 2))
                pool_cov = pool_cov + 0.1 * torch.eye(d, device=u_sup.device, dtype=u_sup.dtype)

                for c in range(2):
                    mask_c = y_s_t == c
                    nc = int(mask_c.sum().item())
                    priors_list.append(float(nc + 1) / float(len(y_sup) + 2))
                    uc = u_sup[mask_c] if nc > 0 else u_sup
                    mc = y_means[c]
                    lc = _fit_shrunk_covariance_cholesky(uc, mc, df=df_val, min_shrink=0.1, fallback_cov=pool_cov)
                    means_list.append(mc)
                    chols_list.append(lc)

                means_t = torch.stack(means_list, dim=0)
                chols_t = torch.stack(chols_list, dim=0)
                priors_t = torch.tensor(priors_list, device=u_sup.device, dtype=u_sup.dtype)
                comp_lp = _multivariate_student_t_log_probs(u_qry, means_t, chols_t, df_val)
                joint_lp = comp_lp + torch.log(priors_t).unsqueeze(0)
                marg_lp = torch.logsumexp(joint_lp, dim=-1) + ld_flow + ld_qry_t
                log_post = joint_lp - torch.logsumexp(joint_lp, dim=-1, keepdim=True)
                loss = (-marg_lp.mean() / float(d)) + 1.5 * F.nll_loss(log_post, y_q_t)
            else:
                mu0 = u_sup.mean(dim=0)
                l0 = _fit_shrunk_covariance_cholesky(u_sup, mu0, df=df_val, min_shrink=0.05)
                comp_lp = _multivariate_student_t_log_probs(u_qry, mu0.unsqueeze(0), l0.unsqueeze(0), df_val)
                marg_lp = comp_lp.squeeze(-1) + ld_flow + ld_qry_t
                loss = -marg_lp.mean() / float(d)

            if torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
                optimizer.step()
            scheduler.step()

        self.eval()
        return self

    def _fit_prototypes(
        self,
        u_sup: Tensor,
        y_sup: Tensor | None,
        classes: NDArray[Any] | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
        d = u_sup.shape[1]
        df_val = self.config.pit_df
        if y_sup is not None and classes is not None and len(classes) >= 2:
            c_cnt = len(classes)
            y_means = torch.stack(
                [u_sup[y_sup == c].mean(dim=0) if bool((y_sup == c).any()) else u_sup.mean(0) for c in range(c_cnt)]
            )
            u_centered_pool = u_sup - y_means[y_sup]
            pool_cov = (u_centered_pool.t() @ u_centered_pool) / float(max(1, u_sup.shape[0] - c_cnt))
            pool_cov = pool_cov + 0.08 * torch.eye(d, device=u_sup.device, dtype=u_sup.dtype)

            means_l: list[Tensor] = []
            chols_l: list[Tensor] = []
            priors_l: list[float] = []
            for c in range(c_cnt):
                m_c = y_sup == c
                nc = int(m_c.sum().item())
                priors_l.append(float(nc + 1) / float(u_sup.shape[0] + c_cnt))
                uc = u_sup[m_c] if nc > 0 else u_sup
                mc = y_means[c]
                lc = _fit_shrunk_covariance_cholesky(uc, mc, df=df_val, min_shrink=0.08, fallback_cov=pool_cov)
                means_l.append(mc)
                chols_l.append(lc)
            means_t = torch.stack(means_l, dim=0)
            chols_t = torch.stack(chols_l, dim=0)
            df_t = torch.full((c_cnt,), df_val, device=u_sup.device, dtype=u_sup.dtype)
            mix_w = torch.tensor(priors_l, device=u_sup.device, dtype=u_sup.dtype)
            return means_t, chols_t, df_t, mix_w, c_cnt

        mu0 = u_sup.mean(dim=0)
        l0 = _fit_shrunk_covariance_cholesky(u_sup, mu0, df=df_val, min_shrink=0.05)
        return (
            mu0.unsqueeze(0),
            l0.unsqueeze(0),
            torch.tensor([df_val], device=u_sup.device, dtype=u_sup.dtype),
            torch.tensor([1.0], device=u_sup.device, dtype=u_sup.dtype),
            0,
        )

    def compile_table(
        self,
        x_support: Any,
        y_support: NDArray[Any] | Tensor | None = None,
        *,
        target: str | None = None,
        features: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        column_text_embs: NDArray[Any] | Tensor | None = None,
        adapt_steps: int = 0,
        adapt_lr: float = 1.5e-2,
        seed: int = 42,
    ) -> CompiledTableFlow:
        """Synthesize a normalized table flow (zero-shot at ``adapt_steps=0`` or few-shot adapted).

        Accepts NumPy arrays, PyTorch tensors, database ``TableRef`` handles, ``pyarrow.Table``,
        or Polars/Pandas DataFrames.
        """
        t0 = time.perf_counter()
        self.eval()
        tabular_adapter: TabularArrowAdapter | None = None
        if is_tabular_arrow_like(x_support):
            tabular_adapter = TabularArrowAdapter()
            x_np, y_from_tbl, _ = tabular_adapter.fit_extract(
                x_support,
                target=target,
                features=features,
                exclude=exclude,
            )
            if y_support is None and y_from_tbl is not None:
                y_support = y_from_tbl
        else:
            x_np = (
                x_support.detach().cpu().numpy()
                if isinstance(x_support, Tensor)
                else np.asarray(x_support, dtype=np.float64)
            )
        if x_np.ndim == 1:
            x_np = x_np[:, None]
        n, d = x_np.shape

        classes: NDArray[Any] | None = None
        y_idx_np: NDArray[np.int64] | None = None
        if y_support is not None:
            y_raw = (
                y_support.detach().cpu().numpy() if isinstance(y_support, Tensor) else np.asarray(y_support)
            ).reshape(-1)
            classes, y_idx_raw = np.unique(y_raw, return_inverse=True)
            y_idx_np = y_idx_raw.astype(np.int64)

        pit, cards_np, lf_np = self.card_extractor.extract(x_np, column_text_embs=column_text_embs, seed=seed)
        z_sup_np, ld_sup_np = pit.forward_np(x_np)
        z_sup_t = self._to_device(z_sup_np)
        ld_sup_t = self._to_device(ld_sup_np.sum(axis=-1))
        y_sup_t = self._to_device(y_idx_np, dtype=torch.long) if y_idx_np is not None else None

        cards_t = self._to_device(cards_np)
        lf_t = self._to_device(lf_np)

        with torch.no_grad():
            col_emb0, delta_ws0, h_vs0 = self.hypernet(cards_t, lf_t)

        col_emb = col_emb0.detach().clone()
        delta_ws = [dw.detach().clone() for dw in delta_ws0]
        h_vs = [hv.detach().clone() for hv in h_vs0]
        adapt_shift = torch.zeros(d, device=z_sup_t.device, dtype=z_sup_t.dtype)
        adapt_log_scale = torch.zeros(d, device=z_sup_t.device, dtype=z_sup_t.dtype)
        delta_spline_ws: list[Tensor] | None = None
        delta_spline_bs: list[Tensor] | None = None

        temp_val = 1.0
        if adapt_steps > 0:
            spline_out_dim = 3 * self.config.num_bins - 1
            h_dim = self.config.hidden_dim
            delta_spline_ws = [
                torch.zeros((spline_out_dim, h_dim), device=z_sup_t.device, dtype=z_sup_t.dtype)
                for _ in range(self.config.num_blocks)
            ]
            delta_spline_bs = [
                torch.zeros((spline_out_dim,), device=z_sup_t.device, dtype=z_sup_t.dtype)
                for _ in range(self.config.num_blocks)
            ]

            # Fine-tune synthesized table adapters (col_emb, LoRA, spline readout, householders, & affine)
            col_emb.requires_grad_(True)
            for p in delta_ws:
                p.requires_grad_(True)
            for p in delta_spline_ws:
                p.requires_grad_(True)
            for p in delta_spline_bs:
                p.requires_grad_(True)
            for p in h_vs:
                p.requires_grad_(True)
            adapt_shift.requires_grad_(True)
            adapt_log_scale.requires_grad_(True)

            # Hold out 15% of support for strict validation checkpointing (and temperature scaling if supervised)
            rng = np.random.default_rng(seed)
            if n >= 80:
                perm = rng.permutation(n)
                n_val = max(16, int(0.15 * n))
                tr_np = perm[n_val:]
                va_np = perm[:n_val]
                tr_idx = torch.as_tensor(tr_np, device=z_sup_t.device, dtype=torch.long)
                va_idx: Tensor | None = torch.as_tensor(va_np, device=z_sup_t.device, dtype=torch.long)
            else:
                tr_np = np.arange(n, dtype=np.int64)
                tr_idx = torch.arange(n, device=z_sup_t.device, dtype=torch.long)
                va_idx = None

            z_tr = z_sup_t[tr_idx]
            ld_tr = ld_sup_t[tr_idx]
            y_tr = y_sup_t[tr_idx] if y_sup_t is not None else None

            # Adaptive per-column dequantization jitter computed strictly from x_tr support
            x_tr_np = x_np[tr_np]
            jitter_vals = np.empty(d, dtype=np.float32)
            for j in range(d):
                col_fin = x_tr_np[:, j]
                col_fin = col_fin[np.isfinite(col_fin)]
                if col_fin.size == 0:
                    jitter_vals[j] = 0.05
                else:
                    n_uniq = int(len(np.unique(col_fin)))
                    col_std = float(np.std(col_fin))
                    jitter_vals[j] = 0.05 if (n_uniq < 15 or col_std < 0.2) else 0.01
            deq = torch.as_tensor(jitter_vals, device=z_tr.device, dtype=z_tr.dtype).unsqueeze(0)

            def _snapshot_state() -> dict[str, Any]:
                assert delta_spline_ws is not None and delta_spline_bs is not None
                return {
                    "col_emb": col_emb.detach().clone(),
                    "delta_ws": [p.detach().clone() for p in delta_ws],
                    "delta_spline_ws": [p.detach().clone() for p in delta_spline_ws],
                    "delta_spline_bs": [p.detach().clone() for p in delta_spline_bs],
                    "h_vs": [p.detach().clone() for p in h_vs],
                    "adapt_shift": adapt_shift.detach().clone(),
                    "adapt_log_scale": adapt_log_scale.detach().clone(),
                }

            def _restore_state(snap: dict[str, Any]) -> None:
                assert delta_spline_ws is not None and delta_spline_bs is not None
                with torch.no_grad():
                    col_emb.copy_(snap["col_emb"])
                    for dst, src in zip(delta_ws, snap["delta_ws"], strict=True):
                        dst.copy_(src)
                    for dst, src in zip(delta_spline_ws, snap["delta_spline_ws"], strict=True):
                        dst.copy_(src)
                    for dst, src in zip(delta_spline_bs, snap["delta_spline_bs"], strict=True):
                        dst.copy_(src)
                    for dst, src in zip(h_vs, snap["h_vs"], strict=True):
                        dst.copy_(src)
                    adapt_shift.copy_(snap["adapt_shift"])
                    adapt_log_scale.copy_(snap["adapt_log_scale"])

            def _eval_val_loss() -> float:
                assert va_idx is not None
                with torch.no_grad():
                    sub_tr = min(4096, len(z_tr))
                    u_fit, _ = self.flow_forward(
                        z_tr[:sub_tr],
                        col_emb,
                        delta_ws,
                        h_vs,
                        delta_spline_ws=delta_spline_ws,
                        delta_spline_bs=delta_spline_bs,
                        adapt_shift=adapt_shift,
                        adapt_log_scale=adapt_log_scale,
                    )
                    m_v, c_v, df_v, mw_v, num_c_v = self._fit_prototypes(
                        u_fit, y_tr[:sub_tr] if y_tr is not None else None, classes
                    )
                    u_va, ldf_va = self.flow_forward(
                        z_sup_t[va_idx],
                        col_emb,
                        delta_ws,
                        h_vs,
                        delta_spline_ws=delta_spline_ws,
                        delta_spline_bs=delta_spline_bs,
                        adapt_shift=adapt_shift,
                        adapt_log_scale=adapt_log_scale,
                    )
                    comp_v = _multivariate_student_t_log_probs(u_va, m_v, c_v, df_v)
                    joint_v = comp_v + torch.log(mw_v.clamp(min=1e-12)).unsqueeze(0)
                    marg_v = torch.logsumexp(joint_v, dim=-1) + ldf_va + ld_sup_t[va_idx]
                    loss_v = -marg_v.mean() / float(d)
                    if y_sup_t is not None and num_c_v >= 2:
                        lpost_v = joint_v - torch.logsumexp(joint_v, dim=-1, keepdim=True)
                        loss_v = loss_v + 2.0 * F.nll_loss(lpost_v, y_sup_t[va_idx])
                    val_num = float(loss_v.item())
                    return val_num if math.isfinite(val_num) else float("inf")

            best_val_loss = _eval_val_loss() if va_idx is not None else float("inf")
            best_snap: dict[str, Any] | None = _snapshot_state() if va_idx is not None else None

            # Subsample prototype fit batch cleanly; optimize adapters + centroids + diagonal precision scales
            with torch.no_grad():
                u_init, _ = self.flow_forward(
                    z_tr[: min(4096, len(z_tr))],
                    col_emb,
                    delta_ws,
                    h_vs,
                    delta_spline_ws=delta_spline_ws,
                    delta_spline_bs=delta_spline_bs,
                    adapt_shift=adapt_shift,
                    adapt_log_scale=adapt_log_scale,
                )
                y_init = y_tr[: min(4096, len(z_tr))] if y_tr is not None else None
                m0, c0, df0, mw0, _ = self._fit_prototypes(u_init, y_init, classes)

            m_p = nn.Parameter(m0.clone())
            diag_scale_p = nn.Parameter(torch.zeros_like(m0))
            fast_params: list[Tensor] = [
                *delta_ws,
                *delta_spline_ws,
                *delta_spline_bs,
                *h_vs,
                adapt_shift,
                adapt_log_scale,
                m_p,
                diag_scale_p,
            ]
            all_opt_params: list[Tensor] = [col_emb, *fast_params]
            opt = torch.optim.AdamW(
                [
                    {"params": [col_emb], "lr": 0.5 * adapt_lr},
                    {"params": fast_params, "lr": adapt_lr},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, adapt_steps), eta_min=0.1 * adapt_lr
            )
            bs = min(512, max(64, len(z_tr)))
            mid_step = adapt_steps // 2

            for step_idx in range(adapt_steps):
                perm_b = torch.randperm(len(z_tr), device=z_tr.device)[:bs]
                zb = z_tr[perm_b] + deq * torch.randn(len(perm_b), d, device=z_tr.device, dtype=z_tr.dtype)
                ub, ldf = self.flow_forward(
                    zb,
                    col_emb,
                    delta_ws,
                    h_vs,
                    delta_spline_ws=delta_spline_ws,
                    delta_spline_bs=delta_spline_bs,
                    adapt_shift=adapt_shift,
                    adapt_log_scale=adapt_log_scale,
                )
                c_eff = c0 * torch.exp(diag_scale_p.clamp(-1.5, 1.5)).unsqueeze(-1)
                comp_lp = _multivariate_student_t_log_probs(ub, m_p, c_eff, df0)
                joint_lp = comp_lp + torch.log(mw0.clamp(min=1e-12)).unsqueeze(0)
                marg_lp = torch.logsumexp(joint_lp, dim=-1) + ldf + ld_tr[perm_b]
                loss = -marg_lp.mean() / float(d)
                if y_tr is not None:
                    log_post = joint_lp - torch.logsumexp(joint_lp, dim=-1, keepdim=True)
                    loss = loss + 2.0 * F.nll_loss(log_post, y_tr[perm_b])
                if torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(all_opt_params, max_norm=4.0)
                    opt.step()
                scheduler.step()

                if adapt_steps >= 4 and (step_idx + 1) == mid_step:
                    if va_idx is not None:
                        mid_val = _eval_val_loss()
                        if mid_val < best_val_loss:
                            best_val_loss = mid_val
                            best_snap = _snapshot_state()
                    with torch.no_grad():
                        sub_mid = min(4096, len(z_tr))
                        u_mid, _ = self.flow_forward(
                            z_tr[:sub_mid],
                            col_emb,
                            delta_ws,
                            h_vs,
                            delta_spline_ws=delta_spline_ws,
                            delta_spline_bs=delta_spline_bs,
                            adapt_shift=adapt_shift,
                            adapt_log_scale=adapt_log_scale,
                        )
                        y_mid = y_tr[:sub_mid] if y_tr is not None else None
                        m0_new, c0_new, df0, mw0, _ = self._fit_prototypes(u_mid, y_mid, classes)
                        c0 = c0_new
                        m_p.data.copy_(m0_new)
                        diag_scale_p.data.zero_()

            for p in [col_emb, *delta_ws, *delta_spline_ws, *delta_spline_bs, *h_vs, adapt_shift, adapt_log_scale]:
                p.requires_grad_(False)

            if va_idx is not None and best_snap is not None:
                fin_val = _eval_val_loss()
                if best_val_loss < fin_val:
                    _restore_state(best_snap)

            with torch.no_grad():
                if y_sup_t is None:
                    sub_full = min(4096, n)
                    u_sup_fin, _ = self.flow_forward(
                        z_sup_t[:sub_full],
                        col_emb,
                        delta_ws,
                        h_vs,
                        delta_spline_ws=delta_spline_ws,
                        delta_spline_bs=delta_spline_bs,
                        adapt_shift=adapt_shift,
                        adapt_log_scale=adapt_log_scale,
                    )
                    means_t, chols_t, df_t, mix_w, num_cls = self._fit_prototypes(u_sup_fin, None, None)
                else:
                    sub_tr_f = min(4096, len(z_tr))
                    u_tr_fin, _ = self.flow_forward(
                        z_tr[:sub_tr_f],
                        col_emb,
                        delta_ws,
                        h_vs,
                        delta_spline_ws=delta_spline_ws,
                        delta_spline_bs=delta_spline_bs,
                        adapt_shift=adapt_shift,
                        adapt_log_scale=adapt_log_scale,
                    )
                    means_t, chols_t, df_t, mix_w, num_cls = self._fit_prototypes(
                        u_tr_fin, y_tr[:sub_tr_f] if y_tr is not None else None, classes
                    )
                    if va_idx is not None and num_cls >= 2:
                        u_va, _ = self.flow_forward(
                            z_sup_t[va_idx],
                            col_emb,
                            delta_ws,
                            h_vs,
                            delta_spline_ws=delta_spline_ws,
                            delta_spline_bs=delta_spline_bs,
                            adapt_shift=adapt_shift,
                            adapt_log_scale=adapt_log_scale,
                        )
                        va_comp = _multivariate_student_t_log_probs(u_va, means_t, chols_t, df_t)
                        va_joint = va_comp + torch.log(mix_w.clamp(min=1e-12)).unsqueeze(0)
                        va_lpost = va_joint - torch.logsumexp(va_joint, dim=-1, keepdim=True)
                        y_va_t = y_sup_t[va_idx]
                        log_t = nn.Parameter(torch.zeros(1, device=u_va.device, dtype=u_va.dtype))
                        t_opt = torch.optim.Adam([log_t], lr=0.05)
                        with torch.enable_grad():
                            for _ in range(60):
                                t_opt.zero_grad(set_to_none=True)
                                t_cur = torch.exp(log_t.clamp(-2.0, 3.0))
                                t_loss = F.nll_loss(F.log_softmax(va_lpost / t_cur, dim=-1), y_va_t)
                                t_loss.backward()
                                t_opt.step()
                        temp_val = float(torch.exp(log_t.clamp(-2.0, 3.0)).item())
                    if n < 1000:
                        sub_full = min(4096, n)
                        u_sup_fin, _ = self.flow_forward(
                            z_sup_t[:sub_full],
                            col_emb,
                            delta_ws,
                            h_vs,
                            delta_spline_ws=delta_spline_ws,
                            delta_spline_bs=delta_spline_bs,
                            adapt_shift=adapt_shift,
                            adapt_log_scale=adapt_log_scale,
                        )
                        means_t, chols_t, df_t, mix_w, num_cls = self._fit_prototypes(
                            u_sup_fin, y_sup_t[:sub_full], classes
                        )
        else:
            with torch.no_grad():
                sub_n = min(4096, n)
                u_sup, _ = self.flow_forward(z_sup_t[:sub_n], col_emb, delta_ws, h_vs)
                means_t, chols_t, df_t, mix_w, num_cls = self._fit_prototypes(
                    u_sup, y_sup_t[:sub_n] if y_sup_t is not None else None, classes
                )

        compile_ms = (time.perf_counter() - t0) * 1000.0
        return CompiledTableFlow(
            dim=d,
            pit=pit,
            col_emb=col_emb,
            delta_ws=delta_ws,
            householder_vs=h_vs,
            adapt_shift=adapt_shift,
            adapt_log_scale=adapt_log_scale,
            base_means=means_t,
            base_chol=chols_t,
            base_df=df_t,
            mix_weights=mix_w,
            num_classes=num_cls,
            classes=classes,
            cls_temperature=temp_val,
            compile_ms=compile_ms,
            delta_spline_ws=delta_spline_ws,
            delta_spline_bs=delta_spline_bs,
            tabular_adapter=tabular_adapter,
            _hyper=self,
        )

    def _coerce_compiled_x(self, compiled: CompiledTableFlow, x: Any) -> tuple[FloatArray, pa.Table | None]:
        if is_tabular_arrow_like(x):
            if compiled.tabular_adapter is not None and compiled.tabular_adapter.is_fitted:
                return compiled.tabular_adapter.transform_extract(x)
            tmp = TabularArrowAdapter()
            x_np, _, tbl = tmp.fit_extract(x)
            return x_np, tbl
        x_np = x.detach().cpu().numpy() if isinstance(x, Tensor) else np.asarray(x, dtype=np.float64)
        if x_np.ndim == 1:
            x_np = x_np[:, None]
        return x_np.astype(np.float64, copy=False), None

    @torch.no_grad()
    def predict_all(
        self,
        compiled: CompiledTableFlow,
        x: Any,
        *,
        batch_size: int = 512,
    ) -> HyperTailFlowOutput:
        """Single-pass evaluation returning exact NLL, Bayes class posteriors, & latent AD scores."""
        self.eval()
        x_np, _ = self._coerce_compiled_x(compiled, x)
        marg_lp_np = compiled.pit.marginal_log_prob_np(x_np)
        z_np, ld_np = compiled.pit.forward_np(x_np)
        z_all = self._to_device(z_np)
        ld_all = self._to_device(ld_np.sum(axis=-1))
        log_w = torch.log(compiled.mix_weights.clamp(min=1e-12)).unsqueeze(0)

        lp_chunks: list[Tensor] = []
        lat_ad_chunks: list[Tensor] = []
        post_chunks: list[Tensor] = []
        for st in range(0, z_all.shape[0], batch_size):
            zb = z_all[st : st + batch_size]
            ldb = ld_all[st : st + batch_size]
            ub, ldf = self.flow_forward(
                zb,
                compiled.col_emb,
                compiled.delta_ws,
                compiled.householder_vs,
                delta_spline_ws=compiled.delta_spline_ws,
                delta_spline_bs=compiled.delta_spline_bs,
                adapt_shift=compiled.adapt_shift,
                adapt_log_scale=compiled.adapt_log_scale,
            )
            comp_lp = _multivariate_student_t_log_probs(ub, compiled.base_means, compiled.base_chol, compiled.base_df)
            joint_lp = comp_lp + log_w
            lp_u = torch.logsumexp(joint_lp, dim=-1)
            lp_chunks.append((lp_u + ldf + ldb).cpu())
            lat_ad_chunks.append((-lp_u).cpu())
            if compiled.num_classes >= 2:
                lpost = joint_lp - torch.logsumexp(joint_lp, dim=-1, keepdim=True)
                post_chunks.append(F.softmax(lpost.cpu() / max(compiled.cls_temperature, 1e-2), dim=-1))

        log_prob = torch.cat(lp_chunks, dim=0)
        lat_ad = torch.cat(lat_ad_chunks, dim=0)
        class_probs = torch.cat(post_chunks, dim=0) if post_chunks else None
        return HyperTailFlowOutput(
            log_prob=log_prob,
            marginal_log_prob=torch.as_tensor(marg_lp_np, dtype=torch.float32),
            latent_anomaly_score=lat_ad,
            anomaly_score=lat_ad,
            class_probs=class_probs,
            metadata={"compile_ms": compiled.compile_ms, "dim": compiled.dim},
        )

    @torch.no_grad()
    def transform(
        self,
        compiled: CompiledTableFlow,
        x: Any,
        *,
        batch_size: int = 512,
    ) -> FloatArray:
        """Exact forward bijective mapping ``x -> u`` for a compiled table flow."""
        self.eval()
        x_np, _ = self._coerce_compiled_x(compiled, x)
        z_np, _ = compiled.pit.forward_np(x_np)
        z_all = self._to_device(z_np)
        chunks: list[NDArray[Any]] = []
        for st in range(0, z_all.shape[0], batch_size):
            ub, _ = self.flow_forward(
                z_all[st : st + batch_size],
                compiled.col_emb,
                compiled.delta_ws,
                compiled.householder_vs,
                delta_spline_ws=compiled.delta_spline_ws,
                delta_spline_bs=compiled.delta_spline_bs,
                adapt_shift=compiled.adapt_shift,
                adapt_log_scale=compiled.adapt_log_scale,
            )
            chunks.append(ub.cpu().numpy().astype(np.float64))
        return cast(FloatArray, np.concatenate(chunks, axis=0))

    @torch.no_grad()
    def inverse_transform(
        self,
        compiled: CompiledTableFlow,
        u: NDArray[Any] | Tensor,
        *,
        batch_size: int = 512,
    ) -> FloatArray:
        """Exact inverse bijective mapping ``u -> x`` for a compiled table flow."""
        self.eval()
        u_np = u.detach().cpu().numpy() if isinstance(u, Tensor) else np.asarray(u, dtype=np.float64)
        if u_np.ndim == 1:
            u_np = u_np[:, None]
        u_all = self._to_device(u_np)
        z_chunks: list[NDArray[Any]] = []
        for st in range(0, u_all.shape[0], batch_size):
            zb, _ = self.flow_inverse(
                u_all[st : st + batch_size],
                compiled.col_emb,
                compiled.delta_ws,
                compiled.householder_vs,
                delta_spline_ws=compiled.delta_spline_ws,
                delta_spline_bs=compiled.delta_spline_bs,
                adapt_shift=compiled.adapt_shift,
                adapt_log_scale=compiled.adapt_log_scale,
            )
            z_chunks.append(zb.cpu().numpy().astype(np.float64))
        z_rec = np.concatenate(z_chunks, axis=0)
        x_rec, _ = compiled.pit.inverse_np(z_rec)
        return cast(FloatArray, x_rec.astype(np.float64, copy=False))

    def predict_arrow(
        self,
        compiled: CompiledTableFlow,
        x: Any,
        *,
        keep_columns: bool = True,
        batch_size: int = 512,
    ) -> pa.Table:
        """Run single-pass evaluation and return a typed ``pyarrow.Table`` ready for ``db.write()``."""
        x_np, src_tbl = self._coerce_compiled_x(compiled, x)
        out = self.predict_all(compiled, x_np, batch_size=batch_size)
        preds: NDArray[Any] | None = None
        probs_np: NDArray[Any] | None = None
        if out.class_probs is not None:
            probs_np = out.class_probs.numpy().astype(np.float64)
            idx = np.argmax(probs_np, axis=-1)
            preds = np.asarray(compiled.classes[idx]) if compiled.classes is not None else idx
        adapter = compiled.tabular_adapter or TabularArrowAdapter()
        return adapter.attach_predictions(
            src_tbl,
            prediction=preds,
            log_prob=out.log_prob.numpy().astype(np.float64),
            anomaly_score=out.anomaly_score.numpy().astype(np.float64),
            class_probs=probs_np,
            classes=compiled.classes,
            keep_columns=keep_columns,
        )

    def fit_and_eval_irregular_sequences(
        self,
        z_tr: Tensor,
        dts_tr: Tensor,
        mask_tr: Tensor,
        ld_pit_tr: Tensor,
        z_te: Tensor,
        dts_te: Tensor,
        mask_te: Tensor,
        ld_pit_te: Tensor,
        col_emb: Tensor,
        delta_ws: list[Tensor],
        householder_vs: list[Tensor],
        *,
        epochs: int = 12,
        batch_size: int = 64,
        lr: float = 2e-3,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Fine-tune causal IrregularFastWeightContext on irregular-dt sequences & emit normalized step NLLs.

        Returns ``(mean_nll_per_seq_te, step_nll_te (B_te, T), z_norm_final_te)``.
        """
        if self.temporal_ctx is None:
            raise ValueError("IrregularFastWeightContext disabled (set enable_temporal=True)")

        dev = z_tr.device
        d = z_tr.shape[-1]
        temporal_params = [*self.temporal_ctx.parameters()]
        opt = torch.optim.AdamW(temporal_params, lr=lr, weight_decay=1e-4)
        base_df = self.config.pit_df
        log_c = _student_t_log_const(base_df)

        # Student-t_nu factorized standard density on final whitened flow output u_{b,t}
        def seq_step_log_probs(zs: Tensor, dt: Tensor, msk: Tensor, ld_p: Tensor) -> tuple[Tensor, Tensor]:
            assert self.temporal_ctx is not None
            b, t_len, _ = zs.shape
            dmu, ls, ctx = self.temporal_ctx(zs, dt, msk, col_emb)
            eps = (zs - dmu) * torch.exp(-ls)
            u, ld_f = self.flow_forward(
                eps.reshape(b * t_len, d),
                col_emb,
                delta_ws,
                householder_vs,
                context=ctx.reshape(b * t_len, -1),
            )
            lp_u = (log_c - 0.5 * (base_df + 1.0) * torch.log1p((u * u) / base_df)).sum(dim=-1)
            step_lp = (lp_u + ld_f).view(b, t_len) - ls.sum(dim=-1) + ld_p
            return step_lp, u.view(b, t_len, d)

        n_tr = z_tr.shape[0]
        self.temporal_ctx.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=dev)
            for st in range(0, n_tr, batch_size):
                idx = perm[st : st + batch_size]
                step_lp, _ = seq_step_log_probs(z_tr[idx], dts_tr[idx], mask_tr[idx], ld_pit_tr[idx])
                m_f = mask_tr[idx].float()
                loss = -(step_lp * m_f).sum() / m_f.sum().clamp(min=1.0) / float(d)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(temporal_params, max_norm=4.0)
                opt.step()

        self.temporal_ctx.eval()
        with torch.no_grad():
            nll_seq_list: list[FloatArray] = []
            step_nll_list: list[FloatArray] = []
            for st in range(0, z_te.shape[0], batch_size):
                mb = mask_te[st : st + batch_size]
                slp, _ = seq_step_log_probs(
                    z_te[st : st + batch_size], dts_te[st : st + batch_size], mb, ld_pit_te[st : st + batch_size]
                )
                snll = (-slp).cpu().numpy().astype(np.float64)
                step_nll_list.append(snll)
                mf = mb.float()
                seq_mean = (-(slp * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)).cpu().numpy().astype(np.float64)
                nll_seq_list.append(seq_mean)

        return np.concatenate(nll_seq_list, axis=0), np.concatenate(step_nll_list, axis=0), np.empty(0)

    def save(self, path: str | Path) -> None:
        """Persist HyperTailFlow configuration and weights."""
        torch.save({"config": self.config, "model_state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> HyperTailFlow:
        """Load a persisted HyperTailFlow model cleanly."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg: HyperTailFlowConfig = payload["config"]
        if device is not None:
            cfg.device = device
        model = cls(cfg)
        model.load_state_dict(payload["model_state"])
        model.to(torch.device(cfg.device))
        model.eval()
        return model


__all__ = [
    "ColumnCardExtractor",
    "CompiledTableFlow",
    "HyperTailFlow",
    "HyperTailFlowConfig",
    "HyperTailFlowOutput",
    "IrregularFastWeightContext",
    "PerceiverFlowHypernet",
]
