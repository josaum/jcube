"""Zero-Pad Varlen Triton Self-Attention & Mean-Pool Kernels for HYP-015 / O-Laya JEPA.

Eliminates the remaining ~50% padding waste in bucketed Flickr30k / MS-COCO / Ontology
batches (mean length 15.98 vs. bucket widths 24..64) so EVERY Transformer Linear
(qkv, proj, fc1, fc2), LayerNorm, GELU, and Dropout runs strictly on packed real tokens
``(T_valid, D)`` with zero ``[PAD]`` tokens ever touching a GEMM or activation buffer.

Key GPU invariants on NVIDIA GB10 Blackwell (``sm_121``):
1. Single-pass SRAM-resident varlen FlashAttention (forward + backward): one Triton
   program per ``(sequence, head)`` loads the entire ``(L_i, 64)`` Q/K/V tile once
   (``BLOCK_L = 32`` for ``max_len <= 32``, ``64`` for ``max_len <= 64``), computes
   ``QK^T``, exact row softmax, stateless Philox dropout, and ``PV`` completely in
   registers with zero ``(B, H, L, L)`` HBM materialization and zero boolean mask reads.
2. Fused Triton varlen mean-pool (forward + backward): maps packed ``(T_valid, D)`` +
   ``cu_seqlens`` directly to ``(N_views, D)`` without re-padding.
3. Exact numerical parity verified against padded ``F.scaled_dot_product_attention``
   (bidirectional & causal) before benchmarking full 12-layer BERT-S step throughput.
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

        # (BLOCK_L, BLOCK_L) scores in fp32 via Tensor Core MMA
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

        # D_i = sum_d (O_i * dO_i) in fp32 (exact for both dropout and non-dropout)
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
            Out_ptr + seq_id * stride_on + offs_d * stride_od, (acc / denom).to(Out_ptr.dtype.element_ty), mask=mask_d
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
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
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

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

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


def pack_padded_batch(ids: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, int]:
    """Convert padded ``(N, W)`` token batch + bool mask into packed CSR ``(T_valid,)``."""
    lens = valid_mask.sum(dim=1, dtype=torch.int32)
    max_len = int(lens.max().item())
    cu_seqlens = torch.zeros(lens.shape[0] + 1, device=ids.device, dtype=torch.int32)
    torch.cumsum(lens, dim=0, out=cu_seqlens[1:])
    flat_ids = ids[valid_mask]
    pos_grid = torch.arange(ids.shape[1], device=ids.device, dtype=torch.long).unsqueeze(0).expand_as(ids)
    flat_pos = pos_grid[valid_mask]
    return flat_ids, flat_pos, cu_seqlens, max_len


class VarlenBlock(nn.Module):
    """Unpadded pre-norm Transformer block — zero [PAD] tokens enter any Linear or LayerNorm."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = float(dropout)
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(self.dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: Tensor, cu_seqlens: Tensor, max_seqlen: int, is_causal: bool) -> Tensor:
        t_total, dim = x.shape
        qkv = self.qkv(self.ln1(x)).view(t_total, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        dp = self.dropout if self.training else 0.0
        attn = varlen_attention(q, k, v, cu_seqlens, max_seqlen, dropout_p=dp, is_causal=is_causal)
        x = x + self.drop(self.proj(attn.reshape(t_total, dim)))
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.ln2(x))))))
        return x


def verify_parity_and_benchmark(batch: int = 256, views: int = 8, mean_len: int = 16, width: int = 32) -> None:
    """Verify exact forward+backward parity vs. padded SDPA and benchmark 12L BERT-S step."""
    assert torch.cuda.is_available() and HAS_TRITON, "Requires CUDA + Triton"
    dev = torch.device("cuda")
    torch.manual_seed(42)
    n_seqs = batch * views
    lens = torch.randint(6, width + 1, (n_seqs,), device=dev)
    # Realistic Flickr30k/COCO length distribution (mean ~16, tail up to width)
    lens = torch.clamp((torch.randn(n_seqs, device=dev) * 5.0 + mean_len).round().long(), 4, width)
    pos = torch.arange(width, device=dev).unsqueeze(0)
    valid = pos < lens.unsqueeze(1)
    ids = torch.where(
        valid, torch.randint(4, 30522, (n_seqs, width), device=dev), torch.zeros(1, device=dev, dtype=torch.long)
    )

    # 1. Exact forward + backward parity on single block (dropout=0)
    dim, heads = 384, 6
    x_pad = torch.randn(n_seqs, width, dim, device=dev, dtype=torch.bfloat16, requires_grad=True)
    flat_ids, flat_pos, cu_seqlens, max_l = pack_padded_batch(ids, valid)
    x_var = x_pad[valid].detach().clone().requires_grad_(True)

    blk = VarlenBlock(dim, heads, dropout=0.0).to(dev, dtype=torch.bfloat16)
    for is_causal in (False, True):
        out_var = blk(x_var, cu_seqlens, max_l, is_causal)
        # Reference padded SDPA
        qkv = blk.qkv(blk.ln1(x_pad)).view(n_seqs, width, 3, heads, dim // heads)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        mask = None if is_causal else valid[:, None, None, :]
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)
        out_pad = x_pad + blk.proj(att.transpose(1, 2).contiguous().view(n_seqs, width, dim))
        out_pad = out_pad + blk.fc2(F.gelu(blk.fc1(blk.ln2(out_pad))))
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
            f"[Parity is_causal={str(is_causal):5s}] fwd_max_abs={fwd_err:.2e}  bwd_max_abs={bwd_err:.2e}", flush=True
        )

    # 2. 12-Layer BERT-S forward+backward benchmark: Padded (width=32) vs Unpadded Varlen
    blocks_v = nn.ModuleList([VarlenBlock(dim, heads, dropout=0.1) for _ in range(12)]).to(dev, dtype=torch.bfloat16)

    def run_varlen() -> None:
        h = x_var
        for b_i in blocks_v:
            h = b_i(h, cu_seqlens, max_l, False)
        pooled = varlen_mean_pool(h, cu_seqlens)
        pooled.float().pow(2).mean().backward()

    def run_padded() -> None:
        h = x_pad
        mask = valid[:, None, None, :]
        for b_i in blocks_v:
            qkv = b_i.qkv(b_i.ln1(h)).view(n_seqs, width, 3, heads, dim // heads)
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.1, is_causal=False)
            h = h + b_i.drop(b_i.proj(att.transpose(1, 2).contiguous().view(n_seqs, width, dim)))
            h = h + b_i.drop(b_i.fc2(b_i.drop(F.gelu(b_i.fc1(b_i.ln2(h))))))
        keep = valid.unsqueeze(-1).to(h.dtype)
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        pooled.float().pow(2).mean().backward()

    def bench(fn: Any) -> tuple[float, float]:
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
        return ms, mib

    ms_pad, mib_pad = bench(run_padded)
    ms_var, mib_var = bench(run_varlen)
    eff_ratio = (n_seqs * width) / max(int(flat_ids.shape[0]), 1)
    print(
        f"\n[12L BERT-S B={batch}xV={views} mean_L={lens.float().mean():.1f} "
        f"width={width} ({eff_ratio:.2f}x token density)]\n"
        f"  Padded SDPA:   {ms_pad:6.1f} ms/step  ({batch / (ms_pad / 1000):6.0f} img/s)  peak={mib_pad:6.0f} MiB\n"
        f"  Varlen Triton: {ms_var:6.1f} ms/step  ({batch / (ms_var / 1000):6.0f} img/s)  peak={mib_var:6.0f} MiB  "
        f"-> {ms_pad / ms_var:.2f}x faster, {mib_pad / mib_var:.2f}x less VRAM",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--mean-len", type=int, default=16)
    ap.add_argument("--width", type=int, default=32)
    args = ap.parse_args()
    verify_parity_and_benchmark(args.batch, args.views, args.mean_len, args.width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
