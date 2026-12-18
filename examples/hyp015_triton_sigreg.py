"""Fused Triton Epps-Pulley SIGReg kernel — single-load + angle-addition recurrence.

Implements the exact unwhitened sliced Epps-Pulley Gaussianity statistic used in
``event_jepa_cube.hyper_encoder.good_view_lejepa_loss`` (Balestriero & LeCun,
``arXiv:2610.39302v1`` §3 / Appendix B, ``K = 17`` uniformly spaced knots on ``[0, 3]``,
``M = 1024`` random unit slices):

1. **Zero ``(N, M, K)`` HBM allocation**: never materializes ``(N, M, K)`` in memory
   (saves ~800 MiB at ``N=2048, M=1024, K=17``).
2. **Single HBM read of ``proj`` + Split-N SM saturation**: loads each ``proj[n, m]``
   element ONCE and partitions ``N`` across SMs so every SM stays busy at all ``M``.
3. **Exact Chebyshev / angle-addition trig recurrence**: since ``t_k = k * dt`` is uniform,
   computes ``cos(p*dt), sin(p*dt)`` ONCE per element and steps ``k=1..K-1`` with 4 FMAs
   instead of 34 SFU trig instructions — in BOTH forward and backward!
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _epps_pulley_fwd_split_kernel(
        proj_ptr,  # (N, M) fp32 contiguous
        partial_r_ptr,  # (SPLIT_N, M, K) fp32
        partial_i_ptr,  # (SPLIT_N, M, K) fp32
        N,
        M,
        stride_pn,
        stride_pm,
        dt,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Each program reduces one (n-chunk, m-tile) across all K knots in ONE pass over proj."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M
        mask = mask_n[:, None] & mask_m[None, :]

        # Single coalesced HBM read of proj tile (BLOCK_N, BLOCK_M)
        p = tl.load(proj_ptr + offs_n[:, None] * stride_pn + offs_m[None, :] * stride_pm, mask=mask, other=0.0)
        ang1 = p * dt
        c1 = tl.cos(ang1)
        s1 = tl.sin(ang1)

        base_out = (pid_n * M + offs_m) * K

        # k = 0: cos(0) = 1, sin(0) = 0
        cnt_n = tl.sum(mask_n.to(tl.float32), axis=0)
        tl.store(partial_r_ptr + base_out + 0, tl.full((BLOCK_M,), cnt_n, dtype=tl.float32), mask=mask_m)
        tl.store(partial_i_ptr + base_out + 0, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)

        # k = 1: direct c1, s1
        ck = tl.where(mask_n[:, None], c1, 0.0)
        sk = tl.where(mask_n[:, None], s1, 0.0)
        tl.store(partial_r_ptr + base_out + 1, tl.sum(ck, axis=0), mask=mask_m)
        tl.store(partial_i_ptr + base_out + 1, tl.sum(sk, axis=0), mask=mask_m)

        # k = 2..K-1: angle addition in registers (4 FMAs/knot, zero SFU calls)
        for k in tl.static_range(2, K):
            ck_next = ck * c1 - sk * s1
            sk_next = sk * c1 + ck * s1
            ck = ck_next
            sk = sk_next
            tl.store(partial_r_ptr + base_out + k, tl.sum(ck, axis=0), mask=mask_m)
            tl.store(partial_i_ptr + base_out + k, tl.sum(sk, axis=0), mask=mask_m)

    @triton.jit
    def _epps_pulley_bwd_kernel(
        proj_ptr,  # (N, M) fp32
        d_er_ptr,  # (M, K) fp32: pre-scaled by t_k * (2 / M) * grad_out * trap_w * phi * (er - phi)
        d_ei_ptr,  # (M, K) fp32: pre-scaled by t_k * (2 / M) * grad_out * trap_w * phi * ei
        dproj_ptr,  # (N, M) fp32 output
        N,
        M,
        stride_pn,
        stride_pm,
        dt,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused backward: single read of proj, angle-addition recurrence over k=1..K-1."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M
        mask = mask_n[:, None] & mask_m[None, :]

        p = tl.load(proj_ptr + offs_n[:, None] * stride_pn + offs_m[None, :] * stride_pm, mask=mask, other=0.0)
        ang1 = p * dt
        c1 = tl.cos(ang1)
        s1 = tl.sin(ang1)

        # k = 0 has t_0 = 0, so zero contribution. Start at k = 1.
        ck = c1
        sk = s1
        g_r = tl.load(d_er_ptr + offs_m * K + 1, mask=mask_m, other=0.0)
        g_i = tl.load(d_ei_ptr + offs_m * K + 1, mask=mask_m, other=0.0)
        grad = g_i[None, :] * ck - g_r[None, :] * sk

        for k in tl.static_range(2, K):
            ck_next = ck * c1 - sk * s1
            sk_next = sk * c1 + ck * s1
            ck = ck_next
            sk = sk_next
            g_r = tl.load(d_er_ptr + offs_m * K + k, mask=mask_m, other=0.0)
            g_i = tl.load(d_ei_ptr + offs_m * K + k, mask=mask_m, other=0.0)
            grad += g_i[None, :] * ck - g_r[None, :] * sk

        tl.store(dproj_ptr + offs_n[:, None] * stride_pn + offs_m[None, :] * stride_pm, grad, mask=mask)


class _FusedEppsPulleyFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, proj: Tensor, t_grid: Tensor, phi: Tensor, trap_w: Tensor, dt: float
    ) -> Tensor:
        proj_c = proj.contiguous().float()
        n_pts, m_dirs = proj_c.shape
        k_knots = int(t_grid.shape[0])

        block_n = 128
        block_m = 64 if m_dirs >= 64 else 32
        split_n = triton.cdiv(n_pts, block_n)

        partial_r = torch.empty((split_n, m_dirs, k_knots), device=proj_c.device, dtype=torch.float32)
        partial_i = torch.empty((split_n, m_dirs, k_knots), device=proj_c.device, dtype=torch.float32)

        grid = (split_n, triton.cdiv(m_dirs, block_m))
        _epps_pulley_fwd_split_kernel[grid](
            proj_c,
            partial_r,
            partial_i,
            n_pts,
            m_dirs,
            proj_c.stride(0),
            proj_c.stride(1),
            dt,
            K=k_knots,
            BLOCK_N=block_n,
            BLOCK_M=block_m,
            num_warps=4,
        )
        inv_n = 1.0 / float(n_pts)
        ecf_r = partial_r.sum(dim=0) * inv_n  # (M, K)
        ecf_i = partial_i.sum(dim=0) * inv_n  # (M, K)

        err = (ecf_r - phi.unsqueeze(0)).pow(2) + ecf_i.pow(2)
        trap = (err * (phi * trap_w).unsqueeze(0)).sum(dim=-1)  # (M,)
        ctx.save_for_backward(proj_c, t_grid, phi, trap_w, ecf_r, ecf_i)
        ctx.k_knots = k_knots
        ctx.dt = dt
        return float(n_pts) * trap.mean()

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None, None, None]:  # type: ignore[override]
        proj_c, t_grid, phi, trap_w, ecf_r, ecf_i = ctx.saved_tensors
        n_pts, m_dirs = proj_c.shape
        k_knots = ctx.k_knots

        # Fold t_k right into d_er / d_ei so the backward kernel skips multiplying by t_k inside the loop
        scale = (2.0 / float(m_dirs)) * grad_out.float() * (t_grid * trap_w * phi).unsqueeze(0)  # (1, K)
        d_er = (scale * (ecf_r - phi.unsqueeze(0))).contiguous()  # (M, K)
        d_ei = (scale * ecf_i).contiguous()  # (M, K)

        dproj = torch.empty_like(proj_c)
        block_n = 64
        block_m = 64 if m_dirs >= 64 else 32
        grid = (triton.cdiv(n_pts, block_n), triton.cdiv(m_dirs, block_m))
        _epps_pulley_bwd_kernel[grid](
            proj_c,
            d_er,
            d_ei,
            dproj,
            n_pts,
            m_dirs,
            proj_c.stride(0),
            proj_c.stride(1),
            ctx.dt,
            K=k_knots,
            BLOCK_N=block_n,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return dproj, None, None, None, None


_GRID_CACHE: dict[tuple[torch.device, int, float], tuple[Tensor, Tensor, Tensor, float]] = {}


def _get_epps_pulley_tables(device: torch.device, num_knots: int, t_max: float) -> tuple[Tensor, Tensor, Tensor, float]:
    key = (device, num_knots, t_max)
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    t_grid = torch.linspace(0.0, float(t_max), int(num_knots), device=device, dtype=torch.float32)
    phi = torch.exp(-0.5 * t_grid.pow(2))
    dt = float(t_max) / float(max(int(num_knots) - 1, 1))
    trap_w = torch.full((int(num_knots),), 2.0 * dt, device=device, dtype=torch.float32)
    trap_w[0] = dt
    trap_w[-1] = dt
    tables = (t_grid.contiguous(), phi.contiguous(), trap_w.contiguous(), dt)
    _GRID_CACHE[key] = tables
    return tables


def fused_good_view_lejepa_loss(
    views: Tensor,
    *,
    global_view_count: int | None = None,
    sigreg_weight: float = 0.02,
    num_directions: int = 1024,
    num_knots: int = 17,
    t_max: float = 3.0,
    dirs: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused Good-View LeJEPA loss returning ``(total, inv_loss, sigreg_loss)`` tensors."""
    v_cnt, b_sz, dim = views.shape
    views_f = views.float()
    g_cnt = v_cnt if global_view_count is None else max(1, min(int(global_view_count), v_cnt))
    centroid = views_f[:g_cnt].mean(dim=0, keepdim=True)
    inv_loss = (views_f - centroid).pow(2).mean()

    flat = views_f.reshape(v_cnt * b_sz, dim)
    if dirs is None:
        dirs = torch.randn(dim, num_directions, device=flat.device, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)

    proj = flat @ dirs  # (N, M)

    t_grid, phi, trap_w, dt = _get_epps_pulley_tables(flat.device, num_knots, t_max)
    if TRITON_AVAILABLE and flat.is_cuda:
        sigreg_loss = _FusedEppsPulleyFn.apply(proj, t_grid, phi, trap_w, dt)
    else:
        angles = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
        er = torch.cos(angles).mean(dim=0)
        ei = torch.sin(angles).mean(dim=0)
        err = (er - phi.unsqueeze(0)).pow(2) + ei.pow(2)
        sigreg_loss = float(flat.shape[0]) * (err * phi.unsqueeze(0) * trap_w.unsqueeze(0)).sum(dim=-1).mean()

    lam = min(max(float(sigreg_weight), 0.0), 1.0)
    total = (1.0 - lam) * inv_loss + lam * sigreg_loss
    return total, inv_loss, sigreg_loss


if __name__ == "__main__":
    import sys
    import time
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from event_jepa_cube.hyper_encoder import good_view_lejepa_loss

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} triton={TRITON_AVAILABLE}")
    V, B, D = 8, 256, 512

    torch.manual_seed(0)
    z_ref = torch.randn(V, B, D, device=dev, requires_grad=True)
    z_tri = z_ref.detach().clone().requires_grad_(True)
    dirs = torch.randn(D, 1024, device=dev)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)

    flat_r = z_ref.reshape(V * B, D)
    proj_r = flat_r @ dirs
    t_grid = torch.linspace(0.0, 3.0, 17, device=dev)
    phi = torch.exp(-0.5 * t_grid.pow(2)).unsqueeze(0)
    ang = proj_r.unsqueeze(-1) * t_grid.view(1, 1, -1)
    er = torch.cos(ang).mean(0)
    ei = torch.sin(ang).mean(0)
    dt = 3.0 / 16.0
    tw = torch.full((17,), 2.0 * dt, device=dev)
    tw[0] = dt
    tw[-1] = dt
    inv_r = (z_ref - z_ref.mean(0, keepdim=True)).pow(2).mean()
    sig_r = float(V * B) * (((er - phi).pow(2) + ei.pow(2)) * phi * tw.unsqueeze(0)).sum(-1).mean()
    loss_r = 0.98 * inv_r + 0.02 * sig_r
    loss_r.backward()

    loss_t, _, _ = fused_good_view_lejepa_loss(z_tri, num_directions=1024, dirs=dirs)
    loss_t.backward()

    fwd_err = abs(float(loss_r.detach()) - float(loss_t.detach()))
    grad_err = float((z_ref.grad - z_tri.grad).abs().max())
    grad_rel = grad_err / max(float(z_ref.grad.abs().max()), 1e-12)
    print(f"PARITY (M=1024): fwd_abs_err={fwd_err:.2e}  grad_max_abs={grad_err:.2e}  grad_rel={grad_rel:.2e}")
    assert fwd_err < 1e-4 and grad_rel < 1e-4, f"parity failed: {fwd_err}, {grad_rel}"

    for M in (64, 256, 1024):
        z = torch.randn(V, B, D, device=dev, requires_grad=True)

        def bench(fn: Any, target: Tensor = z) -> tuple[float, float]:
            for _ in range(5):
                loss_val = fn()
                loss_val.backward()
                target.grad = None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(30):
                loss_val = fn()
                loss_val.backward()
                target.grad = None
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 30 * 1000.0, torch.cuda.max_memory_allocated() / 2**20

        ms_ref, mem_ref = bench(lambda m=M, t=z: good_view_lejepa_loss(t, num_directions=m)[0])
        ms_tri, mem_tri = bench(lambda m=M, t=z: fused_good_view_lejepa_loss(t, num_directions=m)[0])
        print(
            f"M={M:4d}  ref={ms_ref:6.2f} ms ({mem_ref:6.1f} MiB)  "
            f"triton={ms_tri:5.2f} ms ({mem_tri:5.1f} MiB)  "
            f"speedup={ms_ref / ms_tri:5.1f}x  mem_saved={mem_ref / max(mem_tri, 1e-6):5.1f}x"
        )
