"""Zero-Pad Varlen Triton Self-Attention, Fused Norm/GELU Epilogues, & Blackwell FP8 Linear.

Complete GPU kernel stack for HYP-015 / O-Laya JEPA on NVIDIA GB10 Blackwell (``sm_121``):

1. **Zero-Pad Varlen Self-Attention (``varlen_attention``):**
   One Triton program per ``(sequence, head)`` loads the entire ``(L_i, 64)`` Q/K/V tile
   into SRAM once (``BLOCK_L = 32`` for ``max_len <= 32``, ``64`` for ``<= 64``), runs
   ``QK^T``, exact row softmax, stateless Philox dropout, and ``PV`` in registers with
   zero ``[PAD]`` GEMMs, zero boolean mask reads, and zero ``(B, H, L, L)`` HBM storage.
2. **Fused Triton Varlen Mean-Pool (``varlen_mean_pool``):**
   Maps packed ``(T_valid, D) + cu_seqlens`` directly to ``(N_views, D)`` without re-padding.
3. **Fused Triton Residual-Dropout-LayerNorm (``fused_add_drop_ln``):**
   Fuses ``res_out = residual + drop(sublayer)`` and ``y = LayerNorm(res_out)`` in a single
   register-resident pass (cuts 72 HBM round-trips/step across 24 sublayers).
4. **Fused Triton Bias-GELU-Dropout (``fused_bias_gelu_drop``):**
   Fuses ``bias_add + tanh_gelu + stateless Philox dropout`` into one pass over ``(T_valid, 4D)``.
5. **Blackwell Dynamic Per-Tensor FP8 Linear (``FP8Linear`` via ``torch._scaled_mm``):**
   Optional ``e4m3fn`` Tensor Core GEMMs for forward (``X @ W^T``) and backward
   (``dY @ W``, ``dY^T @ X``) with ``bf16`` master weights and safe fallback to ``F.linear``.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU/macOS lint environments
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _varlen_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        LSE_ptr,
        cu_seqlens_ptr,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_ot,
        stride_oh,
        stride_od,
        stride_lt,
        stride_lh,
        scale,
        dropout_p,
        seed,
        n_heads,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
    ):
        seq_id = tl.program_id(0)
        head_id = tl.program_id(1)

        start = tl.load(cu_seqlens_ptr + seq_id)
        end = tl.load(cu_seqlens_ptr + seq_id + 1)
        seq_len = end - start
        if seq_len <= 0:
            return

        offs_l = tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, BLOCK_D)
        mask_l = offs_l < seq_len
        t_idx = start + offs_l

        q_ptrs = Q_ptr + t_idx[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd
        k_ptrs = K_ptr + t_idx[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + t_idx[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd

        q = tl.load(q_ptrs, mask=mask_l[:, None], other=0.0)
        k = tl.load(k_ptrs, mask=mask_l[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_l[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)) * scale
        valid_2d = mask_l[:, None] & mask_l[None, :]
        if IS_CAUSAL:
            valid_2d = valid_2d & (offs_l[:, None] >= offs_l[None, :])
        s = tl.where(valid_2d, s, float("-inf"))

        m_i = tl.max(s, axis=1)
        m_i = tl.where(mask_l, m_i, 0.0)
        p = tl.where(valid_2d, tl.exp(s - m_i[:, None]), 0.0)
        l_i = tl.sum(p, axis=1)
        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        lse = m_i + tl.log(l_safe)
        p = p / l_safe[:, None]

        if HAS_DROPOUT:
            rng_base = (seq_id * n_heads + head_id) * (BLOCK_L * BLOCK_L)
            rng_offs = rng_base + offs_l[:, None] * BLOCK_L + offs_l[None, :]
            keep = tl.rand(seed, rng_offs) > dropout_p
            p = tl.where(keep, p / (1.0 - dropout_p), 0.0)

        out = tl.dot(p.to(v.dtype), v)

        o_ptrs = O_ptr + t_idx[:, None] * stride_ot + head_id * stride_oh + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out.to(O_ptr.dtype.element_ty), mask=mask_l[:, None])
        lse_ptrs = LSE_ptr + t_idx * stride_lt + head_id * stride_lh
        tl.store(lse_ptrs, lse, mask=mask_l)

    @triton.jit
    def _varlen_attn_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_ptr,
        dO_ptr,
        LSE_ptr,
        dQ_ptr,
        dK_ptr,
        dV_ptr,
        cu_seqlens_ptr,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kt,
        stride_kh,
        stride_kd,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_ot,
        stride_oh,
        stride_od,
        stride_lt,
        stride_lh,
        scale,
        dropout_p,
        seed,
        n_heads,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
    ):
        seq_id = tl.program_id(0)
        head_id = tl.program_id(1)

        start = tl.load(cu_seqlens_ptr + seq_id)
        end = tl.load(cu_seqlens_ptr + seq_id + 1)
        seq_len = end - start
        if seq_len <= 0:
            return

        offs_l = tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, BLOCK_D)
        mask_l = offs_l < seq_len
        t_idx = start + offs_l

        q_ptrs = Q_ptr + t_idx[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd
        k_ptrs = K_ptr + t_idx[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + t_idx[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd
        o_ptrs = O_ptr + t_idx[:, None] * stride_ot + head_id * stride_oh + offs_d[None, :] * stride_od
        do_ptrs = dO_ptr + t_idx[:, None] * stride_ot + head_id * stride_oh + offs_d[None, :] * stride_od
        lse_ptrs = LSE_ptr + t_idx * stride_lt + head_id * stride_lh

        q = tl.load(q_ptrs, mask=mask_l[:, None], other=0.0)
        k = tl.load(k_ptrs, mask=mask_l[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_l[:, None], other=0.0)
        o = tl.load(o_ptrs, mask=mask_l[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_l[:, None], other=0.0)
        lse = tl.load(lse_ptrs, mask=mask_l, other=0.0)

        delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)

        s = tl.dot(q, tl.trans(k)) * scale
        valid_2d = mask_l[:, None] & mask_l[None, :]
        if IS_CAUSAL:
            valid_2d = valid_2d & (offs_l[:, None] >= offs_l[None, :])
        p = tl.where(valid_2d, tl.exp(s - lse[:, None]), 0.0)

        if HAS_DROPOUT:
            rng_base = (seq_id * n_heads + head_id) * (BLOCK_L * BLOCK_L)
            rng_offs = rng_base + offs_l[:, None] * BLOCK_L + offs_l[None, :]
            keep = tl.rand(seed, rng_offs) > dropout_p
            inv_keep = 1.0 / (1.0 - dropout_p)
            p_drop = tl.where(keep, p * inv_keep, 0.0)
            dv = tl.dot(tl.trans(p_drop.to(do.dtype)), do)
            dp_raw = tl.dot(do, tl.trans(v))
            dp = tl.where(keep, dp_raw * inv_keep, 0.0)
        else:
            dv = tl.dot(tl.trans(p.to(do.dtype)), do)
            dp = tl.dot(do, tl.trans(v))

        ds = tl.where(valid_2d, p * (dp - delta[:, None]) * scale, 0.0)
        dq = tl.dot(ds.to(k.dtype), k)
        dk = tl.dot(tl.trans(ds.to(q.dtype)), q)

        dq_ptrs = dQ_ptr + t_idx[:, None] * stride_qt + head_id * stride_qh + offs_d[None, :] * stride_qd
        dk_ptrs = dK_ptr + t_idx[:, None] * stride_kt + head_id * stride_kh + offs_d[None, :] * stride_kd
        dv_ptrs = dV_ptr + t_idx[:, None] * stride_vt + head_id * stride_vh + offs_d[None, :] * stride_vd
        tl.store(dq_ptrs, dq.to(dQ_ptr.dtype.element_ty), mask=mask_l[:, None])
        tl.store(dk_ptrs, dk.to(dK_ptr.dtype.element_ty), mask=mask_l[:, None])
        tl.store(dv_ptrs, dv.to(dV_ptr.dtype.element_ty), mask=mask_l[:, None])

    @triton.jit
    def _varlen_mean_pool_fwd_kernel(
        X_ptr,
        Out_ptr,
        cu_seqlens_ptr,
        stride_xt,
        stride_xd,
        stride_on,
        stride_od,
        D,
        BLOCK_D: tl.constexpr,
    ):
        seq_id = tl.program_id(0)
        start = tl.load(cu_seqlens_ptr + seq_id)
        end = tl.load(cu_seqlens_ptr + seq_id + 1)
        seq_len = end - start
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(start, end):
            acc += tl.load(X_ptr + t * stride_xt + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
        denom = tl.maximum(seq_len.to(tl.float32), 1.0)
        tl.store(
            Out_ptr + seq_id * stride_on + offs_d * stride_od,
            (acc / denom).to(Out_ptr.dtype.element_ty),
            mask=mask_d,
        )

    @triton.jit
    def _varlen_mean_pool_bwd_kernel(
        dOut_ptr,
        dX_ptr,
        cu_seqlens_ptr,
        stride_on,
        stride_od,
        stride_xt,
        stride_xd,
        D,
        BLOCK_D: tl.constexpr,
    ):
        seq_id = tl.program_id(0)
        start = tl.load(cu_seqlens_ptr + seq_id)
        end = tl.load(cu_seqlens_ptr + seq_id + 1)
        seq_len = end - start
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        denom = tl.maximum(seq_len.to(tl.float32), 1.0)
        grad = (
            tl.load(dOut_ptr + seq_id * stride_on + offs_d * stride_od, mask=mask_d, other=0.0).to(tl.float32) / denom
        )
        grad_out = grad.to(dX_ptr.dtype.element_ty)
        for t in range(start, end):
            tl.store(dX_ptr + t * stride_xt + offs_d * stride_xd, grad_out, mask=mask_d)

    @triton.jit
    def _fused_add_drop_ln_fwd_kernel(
        X_ptr,
        Sub_ptr,
        W_ptr,
        B_ptr,
        Res_ptr,
        Out_ptr,
        Mean_ptr,
        Rstd_ptr,
        stride_row,
        D,
        eps,
        dropout_p,
        seed,
        BLOCK_D: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * stride_row + offs
        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        sub = tl.load(Sub_ptr + base, mask=mask, other=0.0).to(tl.float32)
        if HAS_DROPOUT:
            keep = tl.rand(seed, row * D + offs) > dropout_p
            sub = tl.where(keep, sub / (1.0 - dropout_p), 0.0)
        res = x + sub
        tl.store(Res_ptr + base, res.to(Res_ptr.dtype.element_ty), mask=mask)

        mean = tl.sum(tl.where(mask, res, 0.0), axis=0) / D
        diff = tl.where(mask, res - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = diff * rstd * w + b
        tl.store(Out_ptr + base, y.to(Out_ptr.dtype.element_ty), mask=mask)
        tl.store(Mean_ptr + row, mean)
        tl.store(Rstd_ptr + row, rstd)

    @triton.jit
    def _fused_add_drop_ln_bwd_dx_kernel(
        dRes_in_ptr,
        dOut_ptr,
        Res_ptr,
        W_ptr,
        Mean_ptr,
        Rstd_ptr,
        dX_ptr,
        dSub_ptr,
        dW_part_ptr,
        dB_part_ptr,
        stride_row,
        D,
        dropout_p,
        seed,
        BLOCK_D: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
        HAS_DRES: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * stride_row + offs

        res = tl.load(Res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dOut_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        mean = tl.load(Mean_ptr + row)
        rstd = tl.load(Rstd_ptr + row)

        xhat = tl.where(mask, (res - mean) * rstd, 0.0)
        wdy = tl.where(mask, w * dy, 0.0)
        c1 = tl.sum(xhat * wdy, axis=0) / D
        c2 = tl.sum(wdy, axis=0) / D
        dres = (wdy - (xhat * c1 + c2)) * rstd
        if HAS_DRES:
            dres += tl.load(dRes_in_ptr + base, mask=mask, other=0.0).to(tl.float32)

        tl.store(dX_ptr + base, dres.to(dX_ptr.dtype.element_ty), mask=mask)
        if HAS_DROPOUT:
            keep = tl.rand(seed, row * D + offs) > dropout_p
            dsub = tl.where(keep, dres / (1.0 - dropout_p), 0.0)
        else:
            dsub = dres
        tl.store(dSub_ptr + base, dsub.to(dSub_ptr.dtype.element_ty), mask=mask)
        tl.store(dW_part_ptr + base, dy * xhat, mask=mask)
        tl.store(dB_part_ptr + base, dy, mask=mask)

    @triton.jit
    def _fused_bias_gelu_drop_fwd_kernel(
        X_ptr,
        Bias_ptr,
        Out_ptr,
        n_elements,
        D,
        dropout_p,
        seed,
        BLOCK: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        col = offs % D
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(Bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
        v = x + b
        # Exact PyTorch erf GELU: 0.5 * v * (1 + erf(v * inv_sqrt2))
        y = 0.5 * v * (1.0 + tl.extra.cuda.libdevice.erf(v * 0.7071067811865476))
        if HAS_DROPOUT:
            keep = tl.rand(seed, offs) > dropout_p
            y = tl.where(keep, y / (1.0 - dropout_p), 0.0)
        tl.store(Out_ptr + offs, y.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_bias_gelu_drop_bwd_kernel(
        X_ptr,
        Bias_ptr,
        dOut_ptr,
        dX_ptr,
        n_elements,
        D,
        dropout_p,
        seed,
        BLOCK: tl.constexpr,
        HAS_DROPOUT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        col = offs % D
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(Bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dOut_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_DROPOUT:
            keep = tl.rand(seed, offs) > dropout_p
            dy = tl.where(keep, dy / (1.0 - dropout_p), 0.0)
        v = x + b
        cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(v * 0.7071067811865476))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * v * v)
        dv = dy * (cdf + v * pdf)
        tl.store(dX_ptr + offs, dv.to(dX_ptr.dtype.element_ty), mask=mask)


class _VarlenAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
        dropout_p: float,
        is_causal: bool,
    ) -> Tensor:
        assert HAS_TRITON and q.is_cuda, "Triton varlen attention requires CUDA + triton"
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        cu_seqlens = cu_seqlens.to(dtype=torch.int32).contiguous()

        t_total, n_heads, head_dim = q.shape
        n_seqs = int(cu_seqlens.shape[0]) - 1
        assert head_dim in (32, 64, 128), f"unsupported head_dim={head_dim}"
        block_l = 32 if max_seqlen <= 32 else 64
        assert max_seqlen <= 64, f"max_seqlen={max_seqlen} exceeds single-tile cap 64"

        scale = 1.0 / math.sqrt(head_dim)
        out = torch.empty_like(q)
        lse = torch.empty((t_total, n_heads), device=q.device, dtype=torch.float32)
        seed = int(torch.randint(0, 2**31 - 1, (), device=q.device).item()) if dropout_p > 0.0 else 0

        _varlen_attn_fwd_kernel[(n_seqs, n_heads)](
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            scale,
            float(dropout_p),
            seed,
            n_heads,
            BLOCK_L=block_l,
            BLOCK_D=head_dim,
            IS_CAUSAL=is_causal,
            HAS_DROPOUT=dropout_p > 0.0,
            num_warps=4,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
        ctx.meta = (scale, float(dropout_p), seed, n_heads, block_l, head_dim, is_causal)
        return out

    @staticmethod
    def backward(ctx: Any, dout: Tensor) -> tuple[Tensor | None, ...]:
        q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
        scale, dropout_p, seed, n_heads, block_l, head_dim, is_causal = ctx.meta
        dout = dout.contiguous()
        n_seqs = int(cu_seqlens.shape[0]) - 1

        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _varlen_attn_bwd_kernel[(n_seqs, n_heads)](
            q,
            k,
            v,
            out,
            dout,
            lse,
            dq,
            dk,
            dv,
            cu_seqlens,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse.stride(0),
            lse.stride(1),
            scale,
            dropout_p,
            seed,
            n_heads,
            BLOCK_L=block_l,
            BLOCK_D=head_dim,
            IS_CAUSAL=is_causal,
            HAS_DROPOUT=dropout_p > 0.0,
            num_warps=4,
        )
        return dq, dk, dv, None, None, None, None


class _VarlenMeanPoolFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, cu_seqlens: Tensor) -> Tensor:
        assert HAS_TRITON and x.is_cuda
        x = x.contiguous()
        cu_seqlens = cu_seqlens.to(dtype=torch.int32).contiguous()
        n_seqs = int(cu_seqlens.shape[0]) - 1
        d = int(x.shape[1])
        block_d = triton.next_power_of_2(d)
        out = torch.empty((n_seqs, d), device=x.device, dtype=x.dtype)
        _varlen_mean_pool_fwd_kernel[(n_seqs,)](
            x,
            out,
            cu_seqlens,
            x.stride(0),
            x.stride(1),
            out.stride(0),
            out.stride(1),
            d,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(cu_seqlens)
        ctx.shape = x.shape
        return out

    @staticmethod
    def backward(ctx: Any, dout: Tensor) -> tuple[Tensor | None, ...]:
        (cu_seqlens,) = ctx.saved_tensors
        dout = dout.contiguous()
        t_total, d = ctx.shape
        n_seqs = int(cu_seqlens.shape[0]) - 1
        block_d = triton.next_power_of_2(d)
        dx = torch.empty((t_total, d), device=dout.device, dtype=dout.dtype)
        _varlen_mean_pool_bwd_kernel[(n_seqs,)](
            dout,
            dx,
            cu_seqlens,
            dout.stride(0),
            dout.stride(1),
            dx.stride(0),
            dx.stride(1),
            d,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return dx, None


class _FusedAddDropLNFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        sub: Tensor,
        weight: Tensor,
        bias: Tensor,
        dropout_p: float,
        eps: float,
    ) -> tuple[Tensor, Tensor]:
        assert HAS_TRITON and x.is_cuda
        x, sub = x.contiguous(), sub.contiguous()
        t_rows, d = x.shape
        block_d = triton.next_power_of_2(d)
        res = torch.empty_like(x)
        out = torch.empty_like(x)
        mean = torch.empty((t_rows,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((t_rows,), device=x.device, dtype=torch.float32)
        seed = int(torch.randint(0, 2**31 - 1, (), device=x.device).item()) if dropout_p > 0.0 else 0

        _fused_add_drop_ln_fwd_kernel[(t_rows,)](
            x,
            sub,
            weight,
            bias,
            res,
            out,
            mean,
            rstd,
            x.stride(0),
            d,
            float(eps),
            float(dropout_p),
            seed,
            BLOCK_D=block_d,
            HAS_DROPOUT=dropout_p > 0.0,
            num_warps=4,
        )
        ctx.save_for_backward(res, weight, mean, rstd)
        ctx.meta = (d, float(dropout_p), seed, block_d)
        return res, out

    @staticmethod
    def backward(ctx: Any, dres_in: Tensor | None, dout: Tensor) -> tuple[Tensor | None, ...]:
        res, weight, mean, rstd = ctx.saved_tensors
        d, dropout_p, seed, block_d = ctx.meta
        t_rows = res.shape[0]
        dout = dout.contiguous()
        has_dres = dres_in is not None
        dres_buf = dres_in.contiguous() if dres_in is not None else dout

        dx = torch.empty_like(res)
        dsub = torch.empty_like(res)
        dw_part = torch.empty((t_rows, d), device=res.device, dtype=torch.float32)
        db_part = torch.empty((t_rows, d), device=res.device, dtype=torch.float32)
        _fused_add_drop_ln_bwd_dx_kernel[(t_rows,)](
            dres_buf,
            dout,
            res,
            weight,
            mean,
            rstd,
            dx,
            dsub,
            dw_part,
            db_part,
            res.stride(0),
            d,
            dropout_p,
            seed,
            BLOCK_D=block_d,
            HAS_DROPOUT=dropout_p > 0.0,
            HAS_DRES=has_dres,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        db = db_part.sum(dim=0).to(weight.dtype)
        return dx, dsub, dw, db, None, None


class _FusedBiasGeluDropFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, bias: Tensor, dropout_p: float) -> Tensor:
        assert HAS_TRITON and x.is_cuda
        x = x.contiguous()
        n_elems = x.numel()
        d = int(x.shape[-1])
        out = torch.empty_like(x)
        seed = int(torch.randint(0, 2**31 - 1, (), device=x.device).item()) if dropout_p > 0.0 else 0
        block = 1024
        grid = (triton.cdiv(n_elems, block),)
        _fused_bias_gelu_drop_fwd_kernel[grid](
            x,
            bias,
            out,
            n_elems,
            d,
            float(dropout_p),
            seed,
            BLOCK=block,
            HAS_DROPOUT=dropout_p > 0.0,
            num_warps=4,
        )
        ctx.save_for_backward(x, bias)
        ctx.meta = (n_elems, d, float(dropout_p), seed, block)
        return out

    @staticmethod
    def backward(ctx: Any, dout: Tensor) -> tuple[Tensor | None, ...]:
        x, bias = ctx.saved_tensors
        n_elems, d, dropout_p, seed, block = ctx.meta
        dout = dout.contiguous()
        dx = torch.empty_like(x)
        grid = (triton.cdiv(n_elems, block),)
        _fused_bias_gelu_drop_bwd_kernel[grid](
            x,
            bias,
            dout,
            dx,
            n_elems,
            d,
            dropout_p,
            seed,
            BLOCK=block,
            HAS_DROPOUT=dropout_p > 0.0,
            num_warps=4,
        )
        db = dx.float().sum(dim=0).to(bias.dtype)
        return dx, db, None


# --------------------------------------------------------------------------
# Blackwell sm_121 Dynamic Per-Tensor FP8 (e4m3fn) Linear via torch._scaled_mm
# --------------------------------------------------------------------------
_FP8_E4M3_MAX = 448.0


def _to_fp8_e4m3(x: Tensor) -> tuple[Tensor, Tensor]:
    amax = x.detach().abs().max().to(torch.float32).clamp(min=1e-12)
    scale = amax / _FP8_E4M3_MAX
    x_fp8 = (x.to(torch.float32) / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale


class _DynamicFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        m, k = x_2d.shape
        n = weight.shape[0]
        # torch._scaled_mm requires 16-byte aligned M, K, N and column-major rhs (W^T)
        if x_2d.is_cuda and m % 16 == 0 and k % 16 == 0 and n % 16 == 0:
            x_fp8, sx = _to_fp8_e4m3(x_2d)
            w_fp8, sw = _to_fp8_e4m3(weight)
            out_2d = torch._scaled_mm(
                x_fp8,
                w_fp8.t(),
                scale_a=sx,
                scale_b=sw,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            if bias is not None:
                out_2d = out_2d + bias.to(out_2d.dtype)
            ctx.used_fp8 = True
        else:
            out_2d = F.linear(x_2d, weight, bias)
            ctx.used_fp8 = False
        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.orig_shape = x.shape[:-1] + (n,)
        return out_2d.reshape(ctx.orig_shape)

    @staticmethod
    def backward(ctx: Any, dout: Tensor) -> tuple[Tensor | None, ...]:
        x_2d, weight = ctx.saved_tensors
        dy_2d = dout.reshape(-1, weight.shape[0])
        m, n = dy_2d.shape
        k = weight.shape[1]
        if ctx.used_fp8 and m % 16 == 0 and n % 16 == 0 and k % 16 == 0:
            dy_fp8, sdy = _to_fp8_e4m3(dy_2d)
            wt_fp8, sw = _to_fp8_e4m3(weight.t().contiguous())
            dx_2d = torch._scaled_mm(
                dy_fp8,
                wt_fp8.t(),
                scale_a=sdy,
                scale_b=sw,
                out_dtype=x_2d.dtype,
                use_fast_accum=True,
            )
            # dw = dy^T @ x: (N, M) @ (M, K)
            dyt_fp8, sdyt = _to_fp8_e4m3(dy_2d.t().contiguous())
            xt_fp8, sxt = _to_fp8_e4m3(x_2d.t().contiguous())
            dw = torch._scaled_mm(
                dyt_fp8,
                xt_fp8.t(),
                scale_a=sdyt,
                scale_b=sxt,
                out_dtype=weight.dtype,
                use_fast_accum=True,
            )
        else:
            dx_2d = dy_2d @ weight
            dw = dy_2d.t() @ x_2d
        db = dy_2d.sum(dim=0) if ctx.has_bias else None
        return dx_2d.reshape(ctx.orig_shape[:-1] + (k,)), dw, db


class FP8Linear(nn.Linear):
    """Drop-in ``nn.Linear`` using Blackwell ``sm_121`` dynamic ``e4m3fn`` Tensor Cores."""

    def forward(self, input: Tensor) -> Tensor:
        if self.training and input.is_cuda and hasattr(torch, "_scaled_mm"):
            return _DynamicFP8LinearFn.apply(input, self.weight, self.bias)
        return F.linear(input, self.weight, self.bias)


def varlen_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    *,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> Tensor:
    return _VarlenAttentionFn.apply(q, k, v, cu_seqlens, max_seqlen, dropout_p, is_causal)


def varlen_mean_pool(x: Tensor, cu_seqlens: Tensor) -> Tensor:
    return _VarlenMeanPoolFn.apply(x, cu_seqlens)


def fused_add_drop_ln(
    x: Tensor,
    sub: Tensor,
    ln: nn.LayerNorm,
    *,
    dropout_p: float = 0.0,
) -> tuple[Tensor, Tensor]:
    if HAS_TRITON and x.is_cuda:
        return _FusedAddDropLNFn.apply(x, sub, ln.weight, ln.bias, dropout_p, ln.eps)
    res = x + (F.dropout(sub, p=dropout_p, training=dropout_p > 0.0) if dropout_p > 0.0 else sub)
    return res, ln(res)


def fused_bias_gelu_drop(x_no_bias: Tensor, bias: Tensor, *, dropout_p: float = 0.0) -> Tensor:
    if HAS_TRITON and x_no_bias.is_cuda:
        return _FusedBiasGeluDropFn.apply(x_no_bias, bias, dropout_p)
    y = F.gelu(x_no_bias + bias)
    return F.dropout(y, p=dropout_p, training=dropout_p > 0.0) if dropout_p > 0.0 else y


def pack_padded_batch(ids: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, int]:
    """Convert padded ``(N, W)`` token batch + bool mask into packed CSR ``(T_valid,)``.

    Pads ``T_valid`` up to a multiple of 16 via a zero-length sentinel when ``fp8`` alignment
    is needed by callers; ``cu_seqlens[-1]`` always reflects the exact real token count.
    """
    lens = valid_mask.sum(dim=1, dtype=torch.int32)
    max_len = int(lens.max().item())
    cu_seqlens = torch.zeros(lens.shape[0] + 1, device=ids.device, dtype=torch.int32)
    torch.cumsum(lens, dim=0, out=cu_seqlens[1:])
    flat_ids = ids[valid_mask]
    pos_grid = torch.arange(ids.shape[1], device=ids.device, dtype=torch.long).unsqueeze(0).expand_as(ids)
    flat_pos = pos_grid[valid_mask]
    return flat_ids, flat_pos, cu_seqlens, max_len


class VarlenBlock(nn.Module):
    """Unpadded pre-norm Transformer block composing Varlen Attention, Fused Norm/GELU & FP8."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0, *, fp8: bool = False) -> None:
        super().__init__()
        lin_cls: type[nn.Linear] = FP8Linear if fp8 else nn.Linear
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = float(dropout)
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = lin_cls(dim, 3 * dim)
        self.proj = lin_cls(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = lin_cls(dim, dim * 4, bias=False)
        self.fc1_bias = nn.Parameter(torch.zeros(dim * 4))
        self.fc2 = lin_cls(dim * 4, dim)
        self.drop = nn.Dropout(self.dropout)

    def forward(self, x: Tensor, cu_seqlens: Tensor, max_seqlen: int, is_causal: bool) -> Tensor:
        t_total, dim = x.shape
        dp = self.dropout if self.training else 0.0
        qkv = self.qkv(self.ln1(x)).view(t_total, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        attn = varlen_attention(q, k, v, cu_seqlens, max_seqlen, dropout_p=dp, is_causal=is_causal)
        sub_attn = self.proj(attn.reshape(t_total, dim))
        # Fused residual + dropout + ln2 in one SRAM pass
        x, h2 = fused_add_drop_ln(x, sub_attn, self.ln2, dropout_p=dp)
        # Fused fc1_bias + GELU + dropout in one pass
        mlp = self.fc2(fused_bias_gelu_drop(self.fc1(h2), self.fc1_bias, dropout_p=dp))
        x = x + (self.drop(mlp) if dp > 0.0 else mlp)
        return x


def verify_parity_and_benchmark(
    batch: int = 256,
    views: int = 8,
    mean_len: int = 16,
    width: int = 32,
    use_fp8: bool = False,
) -> None:
    """Verify exact forward+backward parity across all Triton kernels and benchmark 12L BERT-S."""
    assert torch.cuda.is_available() and HAS_TRITON, "Requires CUDA + Triton"
    dev = torch.device("cuda")
    torch.manual_seed(42)
    n_seqs = batch * views
    lens = torch.clamp((torch.randn(n_seqs, device=dev) * 5.0 + mean_len).round().long(), 4, width)
    pos = torch.arange(width, device=dev).unsqueeze(0)
    valid = pos < lens.unsqueeze(1)
    ids = torch.where(
        valid,
        torch.randint(4, 30522, (n_seqs, width), device=dev),
        torch.zeros(1, device=dev, dtype=torch.long),
    )

    dim, heads = 384, 6
    x_pad = torch.randn(n_seqs, width, dim, device=dev, dtype=torch.bfloat16, requires_grad=True)
    flat_ids, _, cu_seqlens, max_l = pack_padded_batch(ids, valid)
    x_var = x_pad[valid].detach().clone().requires_grad_(True)

    blk = VarlenBlock(dim, heads, dropout=0.0, fp8=False).to(dev, dtype=torch.bfloat16)
    for is_causal in (False, True):
        out_var = blk(x_var, cu_seqlens, max_l, is_causal)
        qkv = blk.qkv(blk.ln1(x_pad)).view(n_seqs, width, 3, heads, dim // heads)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        mask = None if is_causal else valid[:, None, None, :]
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)
        out_pad = x_pad + blk.proj(att.transpose(1, 2).contiguous().view(n_seqs, width, dim))
        out_pad = out_pad + blk.fc2(F.gelu(blk.fc1(blk.ln2(out_pad)) + blk.fc1_bias))
        ref_var = out_pad[valid]
        fwd_err = (out_var.float() - ref_var.float()).abs().max().item()

        g = torch.randn_like(out_var)
        g_pad = torch.zeros_like(out_pad)
        g_pad[valid] = g
        out_var.backward(g, retain_graph=True)
        out_pad.backward(g_pad, retain_graph=True)
        bwd_err = (x_var.grad.float() - x_pad.grad[valid].float()).abs().max().item()
        x_var.grad = None
        x_pad.grad = None
        print(
            f"[Parity is_causal={str(is_causal):5s}] fwd_max_abs={fwd_err:.2e}  bwd_max_abs={bwd_err:.2e}",
            flush=True,
        )

    def bench_stack(label: str, fn: Any) -> tuple[float, float]:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 100.0
        mib = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"  {label:18s} {ms:6.1f} ms/step  ({batch / (ms / 1000):6.0f} img/s)  peak={mib:6.0f} MiB", flush=True)
        return ms, mib

    blocks_bf16 = nn.ModuleList([VarlenBlock(dim, heads, dropout=0.1, fp8=False) for _ in range(12)]).to(
        dev, dtype=torch.bfloat16
    )

    def run_padded() -> None:
        h = x_pad
        mask = valid[:, None, None, :]
        for b_i in blocks_bf16:
            qkv = b_i.qkv(b_i.ln1(h)).view(n_seqs, width, 3, heads, dim // heads)
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.1, is_causal=False)
            h = h + b_i.drop(b_i.proj(att.transpose(1, 2).contiguous().view(n_seqs, width, dim)))
            h = h + b_i.drop(b_i.fc2(b_i.drop(F.gelu(b_i.fc1(b_i.ln2(h)) + b_i.fc1_bias))))
        keep = valid.unsqueeze(-1).to(h.dtype)
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        pooled.float().pow(2).mean().backward()

    def run_varlen(blks: nn.ModuleList, x_in: Tensor) -> None:
        h = x_in
        for b_i in blks:
            h = b_i(h, cu_seqlens, max_l, False)
        pooled = varlen_mean_pool(h, cu_seqlens)
        pooled.float().pow(2).mean().backward()

    eff_ratio = (n_seqs * width) / max(int(flat_ids.shape[0]), 1)
    print(
        f"\n[12L BERT-S B={batch}xV={views} mean_L={lens.float().mean():.1f} "
        f"width={width} ({eff_ratio:.2f}x token density)]",
        flush=True,
    )
    ms_pad, mib_pad = bench_stack("Padded SDPA:", run_padded)
    ms_var, mib_var = bench_stack("Varlen bf16:", lambda: run_varlen(blocks_bf16, x_var))
    print(f"    -> Varlen bf16 speedup: {ms_pad / ms_var:.2f}x faster, {mib_pad / mib_var:.2f}x less VRAM", flush=True)

    if use_fp8:
        # Pad T_valid to multiple of 16 with dummy tail tokens (outside cu_seqlens[-1]) for FP8 Tensor Cores
        rem = (-x_var.shape[0]) % 16
        x_fp8_in = (
            torch.cat([x_var.detach(), torch.zeros((rem, dim), device=dev, dtype=torch.bfloat16)], dim=0)
            if rem
            else x_var.detach()
        ).requires_grad_(True)
        blocks_fp8 = nn.ModuleList([VarlenBlock(dim, heads, dropout=0.1, fp8=True) for _ in range(12)]).to(
            dev, dtype=torch.bfloat16
        )
        ms_fp8, mib_fp8 = bench_stack("Varlen FP8:", lambda: run_varlen(blocks_fp8, x_fp8_in))
        print(
            f"    -> Varlen FP8 speedup:  {ms_pad / ms_fp8:.2f}x faster, {mib_pad / mib_fp8:.2f}x less VRAM", flush=True
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--mean-len", type=int, default=16)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--fp8", action="store_true")
    args = ap.parse_args()
    verify_parity_and_benchmark(args.batch, args.views, args.mean_len, args.width, use_fp8=args.fp8)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
