"""Controlled, calibrated Cayley-Dickson, Rank-6, Static, Random-Outer, and Multi-Depth MLP models."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from event_jepa_cube.latent_distillation import CayleyDicksonAlgebra

ALL_MODELS = (
    "rank6",
    "static_legacy",
    "split_legacy",
    "ordered_legacy",
    "static",
    "static_multidepth",
    "ordered_cal",
    "split_cal",
    "split_decoupled",
    "random_inner",
    "random_outer",
    "random_both",
    "mlp_v",
    "mlp_multidepth",
)


@cache
def _cached_algebra_tables(dim: int, mode: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    alg = CayleyDicksonAlgebra.canonical(dim)
    if mode == "random_inner":
        alg = alg.randomize_triples(130939 + seed)
    elif mode == "random_outer":
        alg = alg.randomize_triples(230939 + seed)
    return alg.xor_idx.copy(), alg.left_signs.copy()


def _cd_left_matrix(x: torch.Tensor, xor_idx: torch.Tensor, left_signs: torch.Tensor) -> torch.Tensor:
    return x[..., xor_idx] * left_signs


def _cd_mul(a: torch.Tensor, b: torch.Tensor, xor_idx: torch.Tensor, left_signs: torch.Tensor) -> torch.Tensor:
    left = _cd_left_matrix(a, xor_idx, left_signs)
    return torch.matmul(left, b.unsqueeze(-1)).squeeze(-1)


def _cd_conj(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((x[..., :1], -x[..., 1:]), dim=-1)


def _rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return torch.sqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _unit_vec(b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return b * torch.rsqrt(b.square().sum(dim=-1, keepdim=True).clamp_min(eps))


def _cayley_orthogonal(angles: torch.Tensor, dim: int) -> torch.Tensor:
    # Run the tiny 32x32 LU solve on CPU when on MPS to avoid PyTorch MPS lu_solve pivot corruption.
    dev = angles.device
    ang = angles.cpu() if dev.type == "mps" else angles
    skew = ang.new_zeros((dim, dim))
    tri = torch.triu_indices(dim, dim, offset=1, device=ang.device)
    skew[tri[0], tri[1]] = ang
    skew = skew - skew.T
    eye = torch.eye(dim, device=ang.device, dtype=ang.dtype)
    q = torch.linalg.solve(eye - skew, eye + skew)
    return q.to(dev) if dev.type == "mps" else q


class DistillationAdapter(nn.Module):
    """Unified parameter-matched latent distillation adapter covering all paper controls & fixes."""

    def __init__(
        self,
        kind: str,
        *,
        dim: int = 576,
        units: int = 6,
        block_dim: int = 32,
        seed: int = 0,
        gamma: torch.Tensor,
        rms_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if kind not in ALL_MODELS:
            raise ValueError(f"unknown model kind: {kind!r}")
        self.kind = kind
        self.dim = dim
        self.units = 4 if kind == "split_decoupled" else units
        self.block_dim = block_dim
        self.num_blocks = dim // block_dim
        self.seed = int(seed)
        self.rms_eps = float(rms_eps)
        self.value_scale = math.sqrt(float(dim))

        self.register_buffer("gamma", gamma.detach().clone().to(torch.float32))

        gen = torch.Generator().manual_seed(112700 + self.seed)

        if kind == "rank6":
            self.a_lin = nn.Parameter(torch.randn((units, dim), generator=gen))
            self.c_lin = nn.Parameter(torch.randn((units, dim), generator=gen) * 0.00012)
        elif kind == "mlp_v":
            # Matches Sed15 TemporalJEPAPredictor (~7,500 params) with clean residual init
            self.fc1 = nn.Linear(dim + 1, 6)
            self.fc2 = nn.Linear(6, dim)
            with torch.no_grad():
                torch.manual_seed(112700 + self.seed)
                nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
                nn.init.zeros_(self.fc1.bias)
                nn.init.normal_(self.fc2.weight, std=1e-4)
                nn.init.zeros_(self.fc2.bias)
        elif kind == "mlp_multidepth":
            # Matched-input multi-depth GELU MLP on [x, y, v] (3*576 -> 3 -> 576 = 7,491 params)
            self.fc1 = nn.Linear(3 * dim, 3)
            self.fc2 = nn.Linear(3, dim)
            with torch.no_grad():
                torch.manual_seed(112700 + self.seed)
                nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
                nn.init.zeros_(self.fc1.bias)
                nn.init.normal_(self.fc2.weight, std=1e-4)
                nn.init.zeros_(self.fc2.bias)
        else:
            # Structured Cayley-Dickson family
            outer_mode = "random_outer" if kind in ("random_outer", "random_both") else "canonical"
            inner_mode = "random_inner" if kind in ("random_inner", "random_both") else "canonical"
            ox, os = _cached_algebra_tables(block_dim, outer_mode, self.seed)
            ix, is_ = _cached_algebra_tables(block_dim, inner_mode, self.seed)
            hx, hs = _cached_algebra_tables(block_dim // 2, "canonical", self.seed)
            self.register_buffer("outer_xor", torch.from_numpy(ox))
            self.register_buffer("outer_signs", torch.from_numpy(os.astype(np.float32)))
            self.register_buffer("inner_xor", torch.from_numpy(ix))
            self.register_buffer("inner_signs", torch.from_numpy(is_.astype(np.float32)))
            self.register_buffer("half_xor", torch.from_numpy(hx))
            self.register_buffer("half_signs", torch.from_numpy(hs.astype(np.float32)))

            self.is_legacy = kind in ("static_legacy", "split_legacy", "ordered_legacy")
            self.a = nn.Parameter(torch.randn((self.units, self.num_blocks, block_dim), generator=gen))
            if kind == "split_decoupled":
                # Dedicated key encoder A_k completely decoupled from value encoder A_v
                self.a_key = nn.Parameter(torch.randn((self.units, self.num_blocks, block_dim), generator=gen))
            if kind == "static_multidepth":
                # Learnable per-unit linear depth combination weights [v, x, y] (no multiplication)
                self.depth_mix = nn.Parameter(torch.tensor([[1.0, 0.0, 0.0]] * self.units, dtype=torch.float32))

            # Decoder c initialized small so step 0 starts near parent identity
            self.c = nn.Parameter(torch.randn((self.units, self.num_blocks, block_dim), generator=gen) * 0.01)
            if self.is_legacy:
                # Exact Sed15: raw gains start at 0 with scale 0.10, scalar bypass ungated at 1.0
                self.gains = nn.Parameter(torch.zeros((self.units, block_dim - 1)))
            else:
                # Anti-starvation fix (Prop 1): nonzero balanced gains across ALL 32 coordinates!
                init_g = torch.full((self.units, block_dim), 0.25, dtype=torch.float32)
                init_g[:, 0] = 1.0
                self.gains = nn.Parameter(init_g)
            self.angles = nn.Parameter(torch.zeros(block_dim * (block_dim - 1) // 2))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _fused_encode_matrix(self, a_rot: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        a_bar = _cd_conj(a_rot)
        left_a = _cd_left_matrix(a_bar, self.outer_xor, self.outer_signs)  # (U, B, d, d)
        return (left_a @ frame).permute(0, 2, 1, 3).reshape(self.units * self.block_dim, self.dim)

    def _fused_decode_matrix(self, c_rot: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        left_c = _cd_left_matrix(c_rot, self.outer_xor, self.outer_signs)  # (U, B, d, d)
        return (frame.T @ left_c).permute(1, 2, 0, 3).reshape(self.dim, self.units * self.block_dim)

    def _compute_structured_core(
        self, x: torch.Tensor, y: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Match Sed15 effective parameter scaling for legacy arms; clean 1.0/0.012/0.20 scaling for v2 arms
        c_scale = 0.012
        angle_scale = 0.20
        frame = _cayley_orthogonal(self.angles * angle_scale, self.block_dim)
        a_rot = self.a @ frame.T
        c_rot = (self.c * c_scale) @ frame.T
        a_mat = self._fused_encode_matrix(a_rot, frame)
        c_mat = self._fused_decode_matrix(c_rot, frame)

        z = (F.linear(v, a_mat) / self.value_scale).unflatten(-1, (self.units, self.block_dim))

        if self.kind in ("static_legacy", "static"):
            m = z
        elif self.kind == "static_multidepth":
            ex = (F.linear(x, a_mat) / self.value_scale).unflatten(-1, (self.units, self.block_dim))
            ey = (F.linear(y, a_mat) / self.value_scale).unflatten(-1, (self.units, self.block_dim))
            w = self.depth_mix[None, :, :, None]  # (1, U, 3, 1)
            m = w[:, :, 0] * z + w[:, :, 1] * ex + w[:, :, 2] * ey
        else:
            key_mat = (
                self._fused_encode_matrix(self.a_key @ frame.T, frame) if self.kind == "split_decoupled" else a_mat
            )
            enc_x = F.linear(x, key_mat).unflatten(-1, (self.units, self.block_dim))
            enc_y = F.linear(y, key_mat).unflatten(-1, (self.units, self.block_dim))
            half = self.block_dim // 2

            if self.kind == "split_legacy":
                # Legacy Prop 2 bug: global 32D key norm across both 16D halves -> 0.25x energy
                p = _unit_vec(enc_x)
                q = _unit_vec(enc_y)
                m0 = _cd_mul(
                    q[..., :half],
                    _cd_mul(p[..., :half], z[..., :half], self.half_xor, self.half_signs),
                    self.half_xor,
                    self.half_signs,
                )
                m1 = _cd_mul(
                    q[..., half:],
                    _cd_mul(p[..., half:], z[..., half:], self.half_xor, self.half_signs),
                    self.half_xor,
                    self.half_signs,
                )
                m = torch.cat((m0, m1), dim=-1)
            elif self.kind in ("split_cal", "split_decoupled"):
                # Proposition 2 calibration: per-16D-block unit key normalization -> exact 1.0x isotropic energy
                p0, p1 = _unit_vec(enc_x[..., :half]), _unit_vec(enc_x[..., half:])
                q0, q1 = _unit_vec(enc_y[..., :half]), _unit_vec(enc_y[..., half:])
                m0 = _cd_mul(
                    q0,
                    _cd_mul(p0, z[..., :half], self.half_xor, self.half_signs),
                    self.half_xor,
                    self.half_signs,
                )
                m1 = _cd_mul(
                    q1,
                    _cd_mul(p1, z[..., half:], self.half_xor, self.half_signs),
                    self.half_xor,
                    self.half_signs,
                )
                m = torch.cat((m0, m1), dim=-1)
            else:
                # ordered_legacy, ordered_cal, random_inner, random_outer, random_both
                p = _unit_vec(enc_x)
                q = _unit_vec(enc_y)
                m = _cd_mul(q, _cd_mul(p, z, self.inner_xor, self.inner_signs), self.inner_xor, self.inner_signs)

        return z, m, c_mat

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        v: torch.Tensor,
        r30: torch.Tensor,
        h30: torch.Tensor,
        *,
        component_mode: str = "all",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return adapted final normalized state and lightweight diagnostics.

        ``component_mode`` supports ``"all"``, ``"scalar_only"`` (B0), and
        ``"imag_only"`` (B1) for Table 4 fixed-weight coordinate ablations.
        """
        if self.kind == "rank6":
            z0 = (v @ self.a_lin.T) / self.value_scale
            delta = z0 @ self.c_lin
            pre = h30 + r30 * delta
            pred = self.gamma * (pre / _rms(pre, self.rms_eps))
            return pred, {"energy_ratio": torch.ones((), device=x.device)}

        if self.kind == "mlp_v":
            depth_sim = (x * y).mean(dim=-1, keepdim=True)
            inp = torch.cat((v, depth_sim), dim=-1)
            delta = self.fc2(F.gelu(self.fc1(inp)))
            pre = h30 + r30 * delta
            pred = self.gamma * (pre / _rms(pre, self.rms_eps))
            return pred, {"energy_ratio": torch.ones((), device=x.device)}

        if self.kind == "mlp_multidepth":
            inp = torch.cat((x, y, v), dim=-1)
            delta = self.fc2(F.gelu(self.fc1(inp)))
            pre = h30 + r30 * delta
            pred = self.gamma * (pre / _rms(pre, self.rms_eps))
            return pred, {"energy_ratio": torch.ones((), device=x.device)}

        z, m_raw, c_mat = self._compute_structured_core(x, y, v)
        if self.is_legacy or self.kind == "static":
            m = m_raw
        else:
            # Dynamic per-token/unit energy matching (Prop 2 + Biss et al. zero-divisor/amplification immunity):
            # guarantees ||m_cal||_2 == ||z||_2 identically at every training step and inference token.
            en_eps = 1e-8
            s_z = z.square().sum(dim=-1, keepdim=True) + en_eps
            s_m = m_raw.square().sum(dim=-1, keepdim=True) + en_eps
            m = m_raw * torch.sqrt(s_z / s_m)
        raw_ratio = m_raw.square().sum() / z.square().sum().clamp_min(1e-12)
        cal_ratio = m.square().sum() / z.square().sum().clamp_min(1e-12)

        if self.is_legacy:
            scalar_part = z[..., :1]
            imag_part = (self.gains * 0.10) * m[..., 1:]
        else:
            scalar_part = self.gains[:, :1] * z[..., :1]
            imag_part = self.gains[:, 1:] * m[..., 1:]

        if component_mode == "scalar_only":
            hidden = torch.cat((scalar_part, torch.zeros_like(imag_part)), dim=-1)
        elif component_mode == "imag_only":
            hidden = torch.cat((torch.zeros_like(scalar_part), imag_part), dim=-1)
        elif component_mode == "all":
            hidden = torch.cat((scalar_part, imag_part), dim=-1)
        else:
            raise ValueError(f"invalid component_mode: {component_mode!r}")

        delta = F.linear(hidden.flatten(-2), c_mat)
        pre = h30 + r30 * delta
        pred = self.gamma * (pre / _rms(pre, self.rms_eps))
        return pred, {"energy_ratio": cal_ratio, "raw_energy_ratio": raw_ratio, "z": z}


def estimate_flops_per_token(kind: str, dim: int = 576, units: int = 6, block_dim: int = 32) -> int:
    """Analytical multiply-add FLOP count per token (excluding final RMSNorm)."""
    if kind == "rank6":
        return 2 * (2 * units * dim)
    if kind == "mlp_v":
        return 2 * ((dim + 1) * 6 + 6 * dim) + 2 * dim
    if kind == "mlp_multidepth":
        return 2 * ((3 * dim) * 3 + 3 * dim)
    u = 4 if kind == "split_decoupled" else units
    encode_one = 2 * u * dim * block_dim
    decode = 2 * u * dim * block_dim
    if kind in ("static_legacy", "static"):
        return encode_one + decode
    if kind == "static_multidepth":
        return 3 * encode_one + decode + 3 * u * block_dim
    if kind in ("split_legacy", "split_cal", "split_decoupled"):
        # Two 16x16 matvecs per chain, two chains per unit
        center = 2 * u * 2 * (2 * (block_dim // 2) ** 2)
        return 3 * encode_one + center + decode
    # Full 32D central products (ordered / random_inner / random_both)
    center = 2 * u * 2 * (block_dim**2)
    return 3 * encode_one + center + decode
