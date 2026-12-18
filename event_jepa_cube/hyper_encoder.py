"""HyperPlatonic-JEPA: LLM-to-weight schema compiler and fast-weight temporal encoder.

Synthesizes token weights and domain LoRA adapters directly from frozen text/LLM
activations over schema code cards, and encodes irregular event sequences via an
online delta-rule fast-weight memory matrix with IDF-weighted semantic skip
connections.

Requires PyTorch. Use a separate research environment.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .regularizers import CorrelatedSIGReg, NormReg, SACReg, WeakSIGReg

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:
    raise ImportError("PyTorch is required for HyperPlatonic-JEPA. Use a separate research environment.") from exc


@dataclass(frozen=True)
class CompiledCodebook:
    """Per-code executable weights synthesized from frozen text/LLM embeddings."""

    token_emb: Tensor
    keys: Tensor
    values: Tensor
    decay_rates: Tensor


@dataclass(frozen=True)
class CompiledSchema:
    """Schema-wide compiled weights: per-code primitives, domain LoRA, and IDF weights."""

    codebook: CompiledCodebook
    lora_a: Tensor
    lora_b: Tensor
    delta_w: Tensor
    idf_weights: Tensor


@dataclass(frozen=True)
class HyperEncodingResult:
    """Zero-copy Arrow-encoded representations with Angular-Radial & fast-weight surprise telemetry."""

    embeddings: Tensor
    directions: Tensor
    radial_energy: Tensor
    max_surprise: Tensor
    mean_surprise: Tensor
    spike_step: Tensor


class SchemaToWeightHypernet(nn.Module):
    """Map frozen text/LLM code embeddings (V, text_dim) directly to token weights."""

    def __init__(
        self,
        text_dim: int = 384,
        embed_dim: int = 48,
        key_dim: int = 16,
        val_dim: int = 16,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.embed_dim = embed_dim
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.in_norm = nn.LayerNorm(text_dim)
        self.sem_proj = nn.Linear(text_dim, embed_dim, bias=False)
        nn.init.orthogonal_(self.sem_proj.weight)
        self.key_proj = nn.Linear(text_dim, key_dim, bias=False)
        nn.init.orthogonal_(self.key_proj.weight)
        self.trunk = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.emb_head = nn.Linear(hidden_dim, embed_dim)
        nn.init.normal_(self.emb_head.weight, std=0.01)
        nn.init.zeros_(self.emb_head.bias)
        self.key_head = nn.Linear(hidden_dim, key_dim)
        self.val_head = nn.Linear(hidden_dim, val_dim)
        self.decay_head = nn.Linear(hidden_dim, 1)

    def forward(self, code_embeddings: Tensor) -> CompiledCodebook:
        """Compile frozen code vectors of shape ``(V, text_dim)`` into a codebook."""
        if code_embeddings.ndim != 2 or code_embeddings.shape[-1] != self.text_dim:
            raise ValueError(f"Expected shape (V, {self.text_dim}), got {tuple(code_embeddings.shape)}")
        x = self.in_norm(code_embeddings)
        h = self.trunk(x)
        token_emb = self.sem_proj(x) + self.emb_head(h)
        keys = F.normalize(self.key_proj(x) + 0.2 * self.key_head(h), dim=-1, eps=1e-6)
        values = F.normalize(self.val_head(h), dim=-1, eps=1e-6)
        decay_rates = F.softplus(self.decay_head(h).squeeze(-1)) + 1e-4
        return CompiledCodebook(
            token_emb=token_emb,
            keys=keys,
            values=values,
            decay_rates=decay_rates,
        )


class PerceiverLoRAHypernet(nn.Module):
    """Generate fixed-shape rank-r LoRA weights (out_dim, in_dim) from variable-size schemas."""

    def __init__(
        self,
        text_dim: int = 384,
        in_dim: int = 114,
        out_dim: int = 96,
        lora_rank: int = 8,
        hidden_dim: int = 64,
        alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lora_rank = lora_rank
        self.hidden_dim = hidden_dim
        self.alpha = alpha

        self.queries = nn.Parameter(torch.randn(lora_rank, hidden_dim))
        self.kv_proj = nn.Sequential(
            nn.LayerNorm(text_dim + 1),
            nn.Linear(text_dim + 1, hidden_dim),
            nn.GELU(),
        )
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.to_a = nn.Linear(hidden_dim, in_dim, bias=False)
        self.to_b = nn.Linear(hidden_dim, out_dim, bias=False)
        nn.init.normal_(self.to_b.weight, std=0.005)

    def forward(self, code_embeddings: Tensor, code_log_freqs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Cross-attend over ``(V, text_dim)`` schema cards and emit ``(lora_a, lora_b, delta_w)``."""
        if code_embeddings.ndim != 2 or code_embeddings.shape[-1] != self.text_dim:
            raise ValueError(f"Expected code_embeddings (V, {self.text_dim}), got {tuple(code_embeddings.shape)}")
        if code_log_freqs.ndim != 1 or code_log_freqs.shape[0] != code_embeddings.shape[0]:
            raise ValueError("code_log_freqs must be 1D matching V")
        lf = code_log_freqs.clamp(min=0.0)
        if lf.numel() > 1:
            lf = (lf - lf.mean()) / lf.std(unbiased=False).clamp(min=1e-4)
        schema_in = torch.cat((code_embeddings, lf.unsqueeze(-1)), dim=-1)
        kv = self.kv_proj(schema_in)
        keys = self.k_proj(kv)
        values = self.v_proj(kv)
        attn_logits = (self.queries @ keys.t()) / math.sqrt(float(self.hidden_dim))
        attn_weights = F.softmax(attn_logits, dim=-1)
        latents = self.norm1(self.queries + attn_weights @ values)
        latents = self.norm2(latents + self.ffn(latents))

        lora_a = self.to_a(latents)  # (r, in_dim)
        lora_b = self.to_b(latents).t()  # (out_dim, r)
        scale = self.alpha / float(self.lora_rank)
        delta_w = (lora_b @ lora_a) * scale
        return lora_a, lora_b, delta_w


class FastWeightTemporalMemory(nn.Module):
    """Continuous-time delta-rule fast-weight associative memory for irregular streams."""

    def __init__(
        self,
        embed_dim: int = 48,
        key_dim: int = 16,
        val_dim: int = 16,
        num_probes: int = 4,
        max_lr: float = 0.5,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.num_probes = num_probes
        self.max_lr = max_lr

        # Multi-scale decay rates spread across fast (hours) to slow (days) slots.
        init_rates = torch.linspace(-3.0, 0.5, key_dim)
        self.log_decay = nn.Parameter(init_rates)
        self.gate_net = nn.Linear(embed_dim + 2, 1)
        self.probes = nn.Parameter(torch.randn(num_probes, key_dim) / math.sqrt(float(key_dim)))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Create zero-initialized fast-weight state of shape ``(B, key_dim, val_dim)``."""
        return torch.zeros(batch_size, self.key_dim, self.val_dim, device=device, dtype=dtype)

    def step(
        self,
        state: Tensor,
        token_emb: Tensor,
        key: Tensor,
        value: Tensor,
        dt: Tensor,
        valid: Tensor,
    ) -> Tensor:
        """Update fast-weight matrix ``(B, key_dim, val_dim)`` in O(1) for a single event."""
        rates = F.softplus(self.log_decay).unsqueeze(0)  # (1, key_dim)
        decay = torch.exp(-dt.clamp(min=0.0).unsqueeze(-1) * rates)  # (B, key_dim)
        decayed = state * decay.unsqueeze(-1)
        pred_v = torch.einsum("bkv,bk->bv", decayed, key)
        residual = value - pred_v
        res_norm = residual.norm(dim=-1, keepdim=True)
        log_dt = torch.log1p(dt.clamp(min=0.0)).unsqueeze(-1)
        gate_in = torch.cat((token_emb, log_dt, res_norm), dim=-1)
        eta = torch.sigmoid(self.gate_net(gate_in)) * self.max_lr
        updated = decayed + eta.unsqueeze(-1) * torch.einsum("bk,bv->bkv", key, residual)
        return torch.where(valid.view(-1, 1, 1), updated, state)

    def forward(
        self,
        token_embs: Tensor,
        keys: Tensor,
        values: Tensor,
        dts: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """Compile an event sequence ``(B, T, ...)`` into a fast-weight matrix ``(B, key_dim, val_dim)``."""
        batch_size, seq_len, _ = token_embs.shape
        state = self.init_state(batch_size, token_embs.device, token_embs.dtype)
        for t in range(seq_len):
            state = self.step(
                state,
                token_embs[:, t],
                keys[:, t],
                values[:, t],
                dts[:, t],
                mask[:, t],
            )
        return state

    def readout(self, state: Tensor) -> Tensor:
        """Query the compiled fast-weight matrix using learned unit-norm probes."""
        probe_keys = F.normalize(self.probes, dim=-1, eps=1e-6)
        queried = torch.einsum("qk,bkv->bqv", probe_keys, state)
        return queried.reshape(state.shape[0], self.num_probes * self.val_dim)


class HyperPlatonicEncoder(nn.Module):
    """Schema-agnostic fast-weight temporal JEPA encoder with LLM-generated weights."""

    def __init__(
        self,
        text_dim: int = 384,
        embed_dim: int = 48,
        key_dim: int = 16,
        val_dim: int = 16,
        num_probes: int = 4,
        lora_rank: int = 8,
        hidden_dim: int = 96,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.embed_dim = embed_dim
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.num_probes = num_probes
        self.lora_rank = lora_rank
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.readout_in_dim = num_probes * val_dim + embed_dim + 2

        self.schema_net = SchemaToWeightHypernet(
            text_dim=text_dim,
            embed_dim=embed_dim,
            key_dim=key_dim,
            val_dim=val_dim,
        )
        self.lora_net = PerceiverLoRAHypernet(
            text_dim=text_dim,
            in_dim=self.readout_in_dim,
            out_dim=hidden_dim,
            lora_rank=lora_rank,
            hidden_dim=64,
        )
        self.memory = FastWeightTemporalMemory(
            embed_dim=embed_dim,
            key_dim=key_dim,
            val_dim=val_dim,
            num_probes=num_probes,
        )
        self.lora_scale = nn.Parameter(torch.tensor(0.05))
        self.base_in = nn.Linear(self.readout_in_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def compile_schema(self, code_embeddings: Tensor, code_log_freqs: Tensor) -> CompiledSchema:
        """Synthesize per-code primitives and domain LoRA weights for one schema."""
        codebook = self.schema_net(code_embeddings)
        lora_a, lora_b, delta_w = self.lora_net(code_embeddings, code_log_freqs)
        delta_w = delta_w * (0.1 * torch.tanh(self.lora_scale))
        idf_weights = 1.0 / (1.0 + code_log_freqs.clamp(min=0.0))
        return CompiledSchema(
            codebook=codebook,
            lora_a=lora_a,
            lora_b=lora_b,
            delta_w=delta_w,
            idf_weights=idf_weights,
        )

    def encode_with_memory(
        self,
        tokens: Tensor,
        dts: Tensor,
        spans: Tensor,
        lengths: Tensor,
        schema: CompiledSchema,
        pad_id: int,
    ) -> tuple[Tensor, Tensor]:
        """Encode padded sequences and return ``(embeddings, fast_weight_matrices)``."""
        mask = tokens != pad_id
        vocab_size = schema.codebook.token_emb.shape[0]
        safe_tokens = tokens.clamp(min=0, max=vocab_size - 1)
        valid_f = mask.unsqueeze(-1).float()

        e = schema.codebook.token_emb[safe_tokens] * valid_f
        k = schema.codebook.keys[safe_tokens] * valid_f
        v = schema.codebook.values[safe_tokens] * valid_f
        dt_eff = dts * schema.codebook.decay_rates[safe_tokens]

        state = self.memory(e, k, v, dt_eff, mask)
        mem_readout = F.layer_norm(self.memory.readout(state), (self.num_probes * self.val_dim,))

        skip = e.sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        skip_norm = F.layer_norm(skip, (self.embed_dim,))

        feats = torch.cat(
            (
                mem_readout,
                skip_norm,
                spans.unsqueeze(-1),
                torch.log1p(lengths.float()).unsqueeze(-1) / 3.0,
            ),
            dim=-1,
        )
        h = F.leaky_relu(F.linear(feats, self.base_in.weight + schema.delta_w, self.base_in.bias), negative_slope=0.1)
        z = self.out_proj(h)
        return z, state

    def forward(
        self,
        tokens: Tensor,
        dts: Tensor,
        spans: Tensor,
        lengths: Tensor,
        schema: CompiledSchema,
        pad_id: int,
    ) -> Tensor:
        """Encode padded sequences using a compiled schema into ``(B, latent_dim)``."""
        z, _ = self.encode_with_memory(tokens, dts, spans, lengths, schema, pad_id)
        return z

    def encode_arrow(
        self,
        token_lists: Any,
        hour_lists: Any,
        vocab: dict[str, int] | Sequence[str],
        schema: CompiledSchema,
        *,
        max_len: int = 16,
        batch_size: int = 1024,
    ) -> HyperEncodingResult:
        """Tokenize ragged Arrow event lists in C++, slice zero-copy CSR tensors, and emit Angular-Radial + surprise."""
        import pyarrow as pa

        from .arrow_bridge import encode_string_list_arrow, list_array_to_csr_torch
        from .tail_analytics import compute_surprise_trajectory

        if max_len < 1:
            raise ValueError("max_len must be >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        tok_arr = (
            token_lists
            if isinstance(token_lists, (pa.Array, pa.ChunkedArray))
            else pa.array(token_lists, type=pa.list_(pa.string()))
        )
        hr_arr = (
            hour_lists
            if isinstance(hour_lists, (pa.Array, pa.ChunkedArray))
            else pa.array(hour_lists, type=pa.list_(pa.float32()))
        )
        n = len(tok_arr)
        if len(hr_arr) != n:
            raise ValueError(f"token_lists ({n}) and hour_lists ({len(hr_arr)}) must have equal length")

        if isinstance(vocab, dict):
            ordered_vocab = [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        else:
            ordered_vocab = list(vocab)
        pad_id = len(ordered_vocab)

        if n == 0:
            latent_dim = int(self.out_proj.out_features)
            empty_f = torch.empty((0, latent_dim), dtype=torch.float32)
            empty_s = torch.empty((0,), dtype=torch.float32)
            empty_i = torch.empty((0,), dtype=torch.long)
            return HyperEncodingResult(
                embeddings=empty_f,
                directions=empty_f,
                radial_energy=empty_s,
                max_surprise=empty_s,
                mean_surprise=empty_s,
                spike_step=empty_i,
            )

        encoded_ids = encode_string_list_arrow(tok_arr, ordered_vocab, unknown_id=pad_id)
        tok_csr = list_array_to_csr_torch(encoded_ids)
        hr_csr = list_array_to_csr_torch(hr_arr)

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
        spans = (hours[torch.arange(n), last_idx] - hours[:, 0]).clamp(min=0.0) / 72.0

        device = schema.codebook.token_emb.device
        z_chunks: list[Tensor] = []
        max_s_chunks: list[Tensor] = []
        mean_s_chunks: list[Tensor] = []
        spike_chunks: list[Tensor] = []

        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                for start in range(0, n, batch_size):
                    end = min(n, start + batch_size)
                    b_tok = toks[start:end].to(device)
                    b_dt = dts[start:end].to(device)
                    b_span = spans[start:end].to(device)
                    b_len = lens[start:end].to(device)
                    z = self.forward(b_tok, b_dt, b_span, b_len, schema, pad_id)
                    s_max, s_mean, s_idx = compute_surprise_trajectory(self, schema, b_tok, b_dt, pad_id)
                    z_chunks.append(z.cpu())
                    max_s_chunks.append(s_max.cpu())
                    mean_s_chunks.append(s_mean.cpu())
                    spike_chunks.append(s_idx.cpu())
        finally:
            if was_training:
                self.train()

        embeddings = torch.cat(z_chunks, dim=0)
        radial_energy = embeddings.norm(dim=-1)
        directions = F.normalize(embeddings, dim=-1, eps=1e-12)
        return HyperEncodingResult(
            embeddings=embeddings,
            directions=directions,
            radial_energy=radial_energy,
            max_surprise=torch.cat(max_s_chunks, dim=0),
            mean_surprise=torch.cat(mean_s_chunks, dim=0),
            spike_step=torch.cat(spike_chunks, dim=0),
        )


class TemporalJEPAPredictor(nn.Module):
    """Residual latent predictor conditioned on a scalar context-to-target signal."""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_context: Tensor, delta_signal: Tensor) -> Tensor:
        """Predict target latent from ``z_context: (B, D)`` and ``delta_signal: (B,)``."""
        x = torch.cat((z_context, delta_signal.unsqueeze(-1)), dim=-1)
        out: Tensor = z_context + self.net(x)
        return out


def good_view_lejepa_loss(
    view_embeddings: Sequence[Tensor] | Tensor,
    *,
    global_view_count: int | None = None,
    sigreg_weight: float = 0.02,
    num_directions: int = 64,
    num_knots: int = 17,
    t_max: float = 3.0,
) -> tuple[Tensor, dict[str, float]]:
    """Balestriero & LeCun (``arXiv:2610.39302v1`` §3) Good-View LeJEPA objective.

    Minimizes rotation-invariant MSE of ``V >= 2`` independent trimmed observations of one world
    state to the centroid mean of its global views (``z_bar = mean(views[:global_view_count])``;
    all views if ``global_view_count`` is ``None``), combined with unwhitened sliced Epps-Pulley
    ``SIGReg`` on ``[0, 3]`` with ``17`` knots and ``exp(-t^2/2) * N`` weighting
    (``(1 - lambda) * inv + lambda * sigreg``, default ``lambda = 0.02``). Contains zero
    next-token cross-entropy (avoiding §2.4 ``GL(k)`` bad-view ambiguity).
    """
    if isinstance(view_embeddings, torch.Tensor):
        if view_embeddings.ndim != 3 or view_embeddings.shape[0] < 2:
            raise ValueError("view_embeddings tensor must have shape (V >= 2, B, D)")
        views = view_embeddings
    else:
        v_list = list(view_embeddings)
        if len(v_list) < 2:
            raise ValueError("good_view_lejepa_loss requires at least 2 independent good views")
        views = torch.stack(v_list, dim=0)  # (V, B, D)

    if int(num_knots) < 2:
        raise ValueError(f"num_knots must be >= 2, got {num_knots}")
    if int(num_directions) < 1:
        raise ValueError(f"num_directions must be >= 1, got {num_directions}")
    if float(t_max) <= 0.0 or not math.isfinite(float(t_max)):
        raise ValueError(f"t_max must be finite and > 0, got {t_max}")

    v_cnt, b_sz, dim = views.shape
    g_cnt = v_cnt if global_view_count is None else max(1, min(int(global_view_count), v_cnt))
    centroid = views[:g_cnt].mean(dim=0, keepdim=True)  # (1, B, D)
    inv_loss = (views - centroid).pow(2).mean()

    # Exact unwhitened sliced Epps-Pulley SIGReg on [0, t_max] (official lejepa/univariate/epps_pulley.py)
    flat = views.reshape(v_cnt * b_sz, dim)
    n_pts = flat.shape[0]
    dirs = torch.randn(dim, num_directions, device=flat.device, dtype=flat.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
    proj = flat @ dirs  # (N, M)

    t_grid = torch.linspace(0.0, float(t_max), int(num_knots), device=flat.device, dtype=flat.dtype)
    # (N, M, K)
    angles = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
    ecf_real = torch.cos(angles).mean(dim=0)  # (M, K)
    ecf_imag = torch.sin(angles).mean(dim=0)  # (M, K)
    phi = torch.exp(-0.5 * t_grid.pow(2)).unsqueeze(0)  # (1, K)
    err = (ecf_real - phi).pow(2) + ecf_imag.pow(2)
    # Exact symmetric trapezoidal integration over [-t_max, t_max] via explicit weights
    # (100% identical to 2 * trapezoid(err * phi, t_grid) and avoids slow MPS trapezoid backward)
    integrand = err * phi
    dt = float(t_max) / float(max(int(num_knots) - 1, 1))
    trap_w = torch.full((int(num_knots),), 2.0 * dt, device=flat.device, dtype=flat.dtype)
    trap_w[0] = dt
    trap_w[-1] = dt
    trap = (integrand * trap_w.unsqueeze(0)).sum(dim=-1)  # (M,)
    sigreg_loss = float(n_pts) * trap.mean()

    lam = min(max(float(sigreg_weight), 0.0), 1.0)
    total = (1.0 - lam) * inv_loss + lam * sigreg_loss
    return total, {
        "total": float(total.item()),
        "invariance": float(inv_loss.item()),
        "sigreg": float(sigreg_loss.item()),
    }


def hyper_platonic_loss(
    z_pred: Tensor,
    z_target: Tensor,
    z_reg: Tensor,
    *,
    mem_state: Tensor | None = None,
    held_keys: Tensor | None = None,
    held_values: Tensor | None = None,
    codebook_values: Tensor | None = None,
    held_indices: Tensor | None = None,
    mem_temp: float = 0.15,
    mem_weight: float = 0.5,
    cov_weight: float = 0.5,
    sac_weight: float = 0.5,
    norm_weight: float = 0.05,
    var_weight: float = 1.0,
    mean_weight: float = 0.1,
    reg_mode: Literal["full", "weak"] = "full",
    jepa_mode: Literal["mse", "infonce", "good_view_lejepa"] = "mse",
    infonce_temp: float = 0.15,
    sigreg_weight: float = 0.02,
) -> tuple[Tensor, dict[str, float]]:
    """Compute HyperPlatonic-JEPA loss with MSE, InfoNCE, or Good-View LeJEPA (``arXiv:2610.39302v1`` §3)."""
    if jepa_mode == "good_view_lejepa":
        # Pure rotation-invariant good-view LeJEPA: no next-token CE, unwhitened Epps-Pulley SIGReg
        total_gv, stats_gv = good_view_lejepa_loss([z_pred, z_target], sigreg_weight=sigreg_weight)
        return total_gv, {
            "total": stats_gv["total"],
            "jepa": stats_gv["invariance"],
            "mem": 0.0,
            "cov": stats_gv["sigreg"],
            "sac": 0.0,
            "norm": 0.0,
            "var_floor": 0.0,
        }
    if jepa_mode == "infonce":
        u1 = F.normalize(z_pred, dim=-1, eps=1e-6)
        u2 = F.normalize(z_target, dim=-1, eps=1e-6)
        logits = (u1 @ u2.t()) / infonce_temp
        labels = torch.arange(len(u1), device=u1.device)
        jepa_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
    else:
        jepa_loss = F.mse_loss(z_pred, z_target.detach())

    if (
        mem_state is not None
        and held_keys is not None
        and ((codebook_values is not None and held_indices is not None) or held_values is not None)
    ):
        pred_held = torch.einsum("bkv,bk->bv", mem_state, held_keys)
        if codebook_values is not None and held_indices is not None:
            pred_u = F.normalize(pred_held, dim=-1, eps=1e-6)
            logits_v = (pred_u @ codebook_values.t()) / mem_temp
            mem_loss = F.cross_entropy(logits_v, held_indices)
        else:
            assert held_values is not None
            mem_loss = F.mse_loss(pred_held, held_values.detach())
    else:
        mem_loss = z_pred.new_tensor(0.0)

    z_centered = z_reg - z_reg.mean(dim=0, keepdim=True)
    norm_loss = NormReg().compute_loss(z_centered)
    mean_loss = z_reg.mean(dim=0).pow(2).mean()
    if reg_mode == "weak":
        z_weak = (
            F.normalize(z_reg, dim=-1, eps=1e-6) * math.sqrt(float(max(1, z_reg.shape[1])))
            if jepa_mode == "infonce"
            else z_reg
        )
        cov_loss = WeakSIGReg(sketch_dim=64).compute_loss(z_weak)
        sac_loss = z_pred.new_tensor(0.0)
        var_floor = z_pred.new_tensor(0.0)
    else:
        dim = float(max(1, z_reg.shape[1]))
        cov_loss = CorrelatedSIGReg(rho=0.0).compute_loss(z_reg) / dim
        sac_loss = SACReg(eps=5e-3).compute_loss(z_reg) / dim
        var_floor = F.relu(1.0 - torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)).mean()

    total = (
        jepa_loss
        + mem_weight * mem_loss
        + cov_weight * cov_loss
        + sac_weight * sac_loss
        + norm_weight * norm_loss
        + var_weight * var_floor
        + mean_weight * mean_loss
    )
    stats = {
        "total": float(total.item()),
        "jepa": float(jepa_loss.item()),
        "mem": float(mem_loss.item()),
        "cov": float(cov_loss.item()),
        "sac": float(sac_loss.item()),
        "norm": float(norm_loss.item()),
        "var_floor": float(var_floor.item()),
    }
    return total, stats
