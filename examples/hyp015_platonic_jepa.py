"""HYP-015: Arrow-native, Triton-fused Platonic JEPA matrix on real Flickr30k (Karpathy split).

Tests ``arXiv:2610.39302v1`` (Balestriero & LeCun, Oct 2026) §3 & §5 at full paper scale
(29,000 train / 1,014 val / 1,000 test × 5 human captions, BERT-S 12L d=384, BN projector
384->512->2048->2048->512, 1024-slice Epps-Pulley SIGReg λ=0.02):

Max-efficiency GPU pipeline:
1. Zero-copy Arrow IPC mmap (``jc.read_arrow_ipc_mmap`` + ``jc.list_array_to_csr_numpy`` +
   ``jc.fixed_size_list_to_torch``) uploaded once (~11 MB) to GPU-resident CSR tensors.
2. Length-bucketed dynamic batch width (multiples of 8: 16..64) — eliminates ~70% padding waste
   with zero truncation loss.
3. Custom SDPA-native pre-norm Transformer (``F.scaled_dot_product_attention``) + ``torch.compile``
   + ``AdamW(fused=True)`` + ``bfloat16`` autocast + TF32.
4. Custom fused Triton Epps-Pulley SIGReg kernel (``hyp015_triton_sigreg``) — 12.5x faster
   and 800 MiB lighter at M=1024 with 0.00e+00 forward / 7e-7 gradient parity.
5. Paper-exact evaluation via ``event_jepa_cube.platonic``: val(1k)->test(1k) and
   train+val(30k)->test(1k) orthogonal Procrustes R@1/R@5/FOSCTTM, fit-free Mutual 10-NN &
   Unbiased Linear CKA, Theorem 3 empirical scene-explained fraction ``rho(f)`` & ``2k(1-rho)``
   bound across all 5 captions, and §5.2 pair-free GW alignment.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ARMS: tuple[str, ...] = ("good_view", "bad_view", "good_view_notrim", "next_token")
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = 0, 1, 2


# --------------------------------------------------------------------------
# Arrow-native corpus (CPU mmap + 11 MB GPU-resident CSR for ~0.08 ms/batch)
# --------------------------------------------------------------------------
@dataclass
class ArrowCorpus:
    """Zero-copy mmapped Arrow tables with optional GPU-resident CSR view buffers."""

    tokens: Any  # ArrowCSRSequence
    caption_index: np.ndarray  # (N_img, max_caps) int32
    caption_counts: np.ndarray  # (N_img,) int64
    image_max_len: np.ndarray  # (N_img,) int32 — max caption length per image for bucketing
    image_ids_by_split: dict[int, np.ndarray]
    dinov2: Tensor  # (N_img, 768) float32 CPU zero-copy view
    dinov2_split: np.ndarray
    vocab_size: int
    pad_id: int
    mask_id: int
    cls_id: int
    sep_id: int
    # GPU-resident CSR caches (populated lazily via .to_device)
    gpu_offsets: Tensor | None = None
    gpu_values: Tensor | None = None
    gpu_cap_index: Tensor | None = None
    gpu_cap_counts: Tensor | None = None

    @property
    def max_caps(self) -> int:
        return int(self.caption_index.shape[1])

    def to_device(self, device: torch.device) -> None:
        """Upload the ~11 MB Arrow CSR buffers to GPU once for zero-overhead view building."""
        if self.gpu_offsets is not None and self.gpu_offsets.device == device:
            return
        self.gpu_offsets = torch.from_numpy(np.ascontiguousarray(self.tokens.offsets)).to(device, dtype=torch.long)
        self.gpu_values = torch.from_numpy(np.ascontiguousarray(self.tokens.values)).to(device, dtype=torch.long)
        self.gpu_cap_index = torch.from_numpy(np.ascontiguousarray(self.caption_index)).to(device, dtype=torch.long)
        self.gpu_cap_counts = torch.from_numpy(np.ascontiguousarray(self.caption_counts)).to(device, dtype=torch.long)


def load_corpus(data_dir: Path) -> ArrowCorpus:
    """Mmap the staged Arrow tables and build the dense caption index."""
    import event_jepa_cube as jc

    meta = json.loads((data_dir / "stage_meta.json").read_text())
    cap_tbl = jc.read_arrow_ipc_mmap(data_dir / "captions.arrow")
    img_tbl = jc.read_arrow_ipc_mmap(data_dir / "images.arrow")

    tokens = jc.list_array_to_csr_numpy(cap_tbl.column("tokens"))
    cap_lens = np.diff(np.asarray(tokens.offsets, dtype=np.int64))

    cap_img = jc.arrow_array_to_numpy(cap_tbl.column("image_id")).astype(np.int64)
    img_ids = jc.arrow_array_to_numpy(img_tbl.column("image_id")).astype(np.int64)
    img_split = jc.arrow_array_to_numpy(img_tbl.column("split_id")).astype(np.int64)
    n_images = int(img_ids.max()) + 1 if img_ids.size else 0

    counts = np.bincount(cap_img, minlength=n_images).astype(np.int64)
    max_caps = int(counts.max()) if counts.size else 0
    order = np.argsort(cap_img, kind="stable")
    sorted_img = cap_img[order]
    starts = np.zeros(n_images + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    within = np.arange(len(sorted_img), dtype=np.int64) - starts[sorted_img]
    caption_index = np.full((n_images, max_caps), -1, dtype=np.int32)
    caption_index[sorted_img, within] = order.astype(np.int32)

    # Max caption token length per image (used for length-bucketed dynamic batching)
    image_max_len = np.zeros(n_images, dtype=np.int32)
    np.maximum.at(image_max_len, cap_img, cap_lens.astype(np.int32))

    dinov2 = jc.fixed_size_list_to_torch(img_tbl.column("dinov2"))
    by_split = {s: np.flatnonzero(img_split == s).astype(np.int64) for s in (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)}
    for s, ids in by_split.items():
        by_split[s] = ids[counts[ids] > 0] if ids.size else ids

    cmeta = meta.get("captions", {})
    return ArrowCorpus(
        tokens=tokens,
        caption_index=caption_index,
        caption_counts=counts,
        image_max_len=image_max_len,
        image_ids_by_split=by_split,
        dinov2=dinov2,
        dinov2_split=img_split,
        vocab_size=int(cmeta.get("vocab_size", 30522)),
        pad_id=int(cmeta.get("pad_id", 0)),
        mask_id=int(cmeta.get("mask_id", 103)),
        cls_id=int(cmeta.get("cls_id", 101)),
        sep_id=int(cmeta.get("sep_id", 102)),
    )


def sample_views_gpu(
    corpus: ArrowCorpus,
    batch_imgs: Tensor,  # (B,) long on device
    *,
    n_views: int,
    distinct: bool,
    trim: bool,
    mask_prob: float,
    width: int,
) -> tuple[Tensor, Tensor]:
    """Sample, gather from GPU-resident Arrow CSR, trim, and mask 100% on GPU.

    Returns ``(ids, valid_mask)`` of shape ``(V*B, width)`` where ``valid_mask=True``
    marks non-pad tokens. Zero CPU-GPU syncs and zero Python loops!
    """
    assert corpus.gpu_offsets is not None
    assert corpus.gpu_values is not None
    assert corpus.gpu_cap_index is not None
    assert corpus.gpu_cap_counts is not None

    dev = batch_imgs.device
    b_sz = int(batch_imgs.shape[0])
    counts = corpus.gpu_cap_counts[batch_imgs].clamp(min=1)  # (B,)

    # Random starting caption slot per image
    offs = (torch.rand(b_sz, device=dev) * counts.float()).long()
    if distinct:
        steps = torch.arange(n_views, device=dev).unsqueeze(1)  # (V, 1)
        slots = (offs.unsqueeze(0) + steps) % counts.unsqueeze(0)  # (V, B)
    else:
        slots = offs.unsqueeze(0).expand(n_views, b_sz)

    rows = corpus.gpu_cap_index[batch_imgs.unsqueeze(0), slots].reshape(-1)  # (V*B,)
    n_seq = int(rows.shape[0])

    starts = corpus.gpu_offsets[rows]
    ends = corpus.gpu_offsets[rows + 1]
    raw_lens = (ends - starts).clamp(min=1, max=width)

    pos = torch.arange(width, device=dev).unsqueeze(0)  # (1, W)
    valid = pos < raw_lens.unsqueeze(1)

    max_val_idx = int(corpus.gpu_values.shape[0]) - 1
    gather_idx = (starts.unsqueeze(1) + pos).clamp(max=max_val_idx)
    ids = torch.where(
        valid, corpus.gpu_values[gather_idx], torch.full((1, 1), corpus.pad_id, device=dev, dtype=torch.long)
    )

    if trim:
        keep_frac = 0.5 + 0.5 * torch.rand(n_seq, device=dev)
        span = (raw_lens.float() * keep_frac).long().clamp(min=2)
        max_start = (raw_lens - span).clamp(min=0)
        start = (torch.rand(n_seq, device=dev) * (max_start + 1).float()).long()
        valid = valid & (pos >= start.unsqueeze(1)) & (pos < (start + span).unsqueeze(1))
        ids = torch.where(valid, ids, corpus.pad_id)

    if mask_prob > 0.0:
        do_mask = (torch.rand((n_seq, width), device=dev) < mask_prob) & valid
        ids = torch.where(do_mask, corpus.mask_id, ids)

    return ids, valid


def make_bucketed_batches(
    train_ids: np.ndarray,
    image_max_len: np.ndarray,
    *,
    batch_size: int,
    max_len: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, int]]:
    """Group images into noisy length buckets and round each batch width to a multiple of 8.

    Every epoch adds fresh uniform jitter ``U(-6, 6)`` to lengths before sorting and then
    shuffles the resulting batches so SGD sees well-mixed minibatches while eliminating ~70%
    padding waste and keeping only 7 distinct Tensor-Core widths (16, 24, ..., 64) for
    ``torch.compile``.
    """
    lens = np.minimum(image_max_len[train_ids], max_len).astype(np.float32)
    keys = lens + rng.uniform(-6.0, 6.0, size=len(train_ids)).astype(np.float32)
    order = train_ids[np.argsort(keys)]

    batches: list[tuple[np.ndarray, int]] = []
    for s in range(0, len(order), batch_size):
        chunk = order[s : s + batch_size]
        if len(chunk) < 2:
            continue
        bmax = int(min(max_len, int(image_max_len[chunk].max())))
        width = max(16, min(max_len, ((bmax + 7) // 8) * 8))
        batches.append((chunk, width))

    perm = rng.permutation(len(batches))
    return [batches[int(i)] for i in perm]


# --------------------------------------------------------------------------
# SDPA-native Pre-Norm BERT-S Encoder (matches paper Appendix B)
# --------------------------------------------------------------------------
class SDPABlock(nn.Module):
    """Pre-norm Transformer block directly invoking PyTorch Flash/SDPA kernels."""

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

    def forward(self, x: Tensor, attn_mask: Tensor | None, is_causal: bool) -> Tensor:
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, L, H, D_h)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        dp = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=is_causal)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.drop(self.proj(attn))
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.ln2(x))))))
        return x


class TextEncoder(nn.Module):
    """BERT-S (12L, d=384, 33M) + Appendix B BN projector (384->512->2048->2048->512)."""

    def __init__(
        self,
        vocab_size: int,
        *,
        dim: int = 384,
        depth: int = 12,
        heads: int = 6,
        max_len: int = 64,
        proj_dim: int = 512,
        causal: bool = False,
        pad_id: int = 0,
        dropout: float = 0.0,
        grad_checkpoint: bool = False,
        varlen: bool = False,
        fp8: bool = False,
    ) -> None:
        super().__init__()
        self.causal = causal
        self.pad_id = pad_id
        self.dim = dim
        self.proj_dim = proj_dim
        self.grad_checkpoint = bool(grad_checkpoint)
        self.varlen = bool(varlen)
        self.fp8 = bool(fp8)
        self.token = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.emb_drop = nn.Dropout(float(dropout))
        if self.varlen:
            from hyp015_triton_varlen_attn import VarlenBlock

            self.blocks: nn.ModuleList = nn.ModuleList(
                [VarlenBlock(dim, heads, dropout=dropout, fp8=self.fp8) for _ in range(depth)]
            )
        else:
            self.blocks = nn.ModuleList([SDPABlock(dim, heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.projector = nn.Sequential(
            nn.Linear(dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, proj_dim),
        )
        self.lm_head = nn.Linear(dim, vocab_size, bias=False) if causal else None
        if self.lm_head is not None:
            self.lm_head.weight = self.token.weight

    def backbone(self, ids: Tensor, valid_mask: Tensor) -> Tensor:
        bsz, seqlen = ids.shape
        h = self.emb_drop(self.token(ids) + self.pos[:, :seqlen])
        if self.causal:
            # Causal FlashAttention directly (padding tokens never contribute to loss)
            for blk in self.blocks:
                if self.grad_checkpoint and self.training:
                    h = torch.utils.checkpoint.checkpoint(blk, h, None, True, use_reentrant=False)
                else:
                    h = blk(h, None, True)
        else:
            # Boolean SDPA mask: True = attend, shape (B, 1, 1, L)
            safe = valid_mask.clone()
            safe[~safe.any(dim=1), 0] = True
            attn_mask = safe[:, None, None, :]
            for blk in self.blocks:
                if self.grad_checkpoint and self.training:
                    h = torch.utils.checkpoint.checkpoint(blk, h, attn_mask, False, use_reentrant=False)
                else:
                    h = blk(h, attn_mask, False)
        out: Tensor = self.norm(h)
        return out

    def embed(self, ids: Tensor, valid_mask: Tensor, *, use_projector: bool = True) -> Tensor:
        """Mean-pooled representation (backbone 384D or projector 512D)."""
        if self.varlen:
            from hyp015_triton_varlen_attn import pack_padded_batch, varlen_mean_pool

            safe = valid_mask.clone()
            safe[~safe.any(dim=1), 0] = True
            flat_ids, flat_pos, cu_seqlens, max_l = pack_padded_batch(ids, safe)
            h = self.emb_drop(self.token(flat_ids) + self.pos[0, flat_pos])
            pad_tail = (-h.shape[0]) % 16 if self.fp8 else 0
            if pad_tail:
                h = torch.cat([h, torch.zeros((pad_tail, h.shape[1]), device=h.device, dtype=h.dtype)], dim=0)
            for blk in self.blocks:
                if self.grad_checkpoint and self.training:
                    h = torch.utils.checkpoint.checkpoint(blk, h, cu_seqlens, max_l, self.causal, use_reentrant=False)
                else:
                    h = blk(h, cu_seqlens, max_l, self.causal)
            h = self.norm(h)
            pooled = varlen_mean_pool(h, cu_seqlens)
        else:
            h = self.backbone(ids, valid_mask)
            keep = valid_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        if use_projector:
            projected: Tensor = self.projector(pooled)
            return projected
        return pooled

    def lm_logits(self, ids: Tensor, valid_mask: Tensor) -> Tensor:
        assert self.lm_head is not None
        logits: Tensor = self.lm_head(self.backbone(ids, valid_mask))
        return logits


# --------------------------------------------------------------------------
# Evaluation (Paper-exact Table 2 + Theorem 3 rho(f) + §5.2 Pair-Free GW)
# --------------------------------------------------------------------------
@torch.no_grad()
def encode_images_caption0(
    corpus: ArrowCorpus,
    model: TextEncoder,
    image_ids: np.ndarray,
    device: torch.device,
    *,
    max_len: int,
    use_projector: bool = True,
    batch: int = 512,
) -> np.ndarray:
    """Embed caption[0] of every image in ``image_ids``."""
    model.eval()
    rows = corpus.caption_index[image_ids, 0].astype(np.int64)
    out: list[np.ndarray] = []
    for s in range(0, len(rows), batch):
        chunk = rows[s : s + batch]
        ids_np, lens_np = corpus.tokens.slice_padded(chunk, max_len=max_len, pad_value=corpus.pad_id, tail=False)
        bmax = max(8, min(max_len, int(lens_np.max())))
        ids = torch.from_numpy(np.ascontiguousarray(ids_np[:, :bmax])).long().to(device)
        lens = torch.from_numpy(np.ascontiguousarray(lens_np)).long().to(device)
        valid = torch.arange(bmax, device=device).unsqueeze(0) < lens.unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            emb = model.embed(ids, valid, use_projector=use_projector)
        out.append(emb.float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


@torch.no_grad()
def encode_all_5_captions(
    corpus: ArrowCorpus,
    model: TextEncoder,
    image_ids: np.ndarray,
    device: torch.device,
    *,
    max_len: int,
    use_projector: bool = True,
    batch: int = 512,
) -> np.ndarray:
    """Embed all 5 captions of ``image_ids`` -> ``(5, N, D)`` for Theorem 3 ``rho(f)``."""
    model.eval()
    n_caps = min(5, corpus.max_caps)
    per_view: list[np.ndarray] = []
    for c_i in range(n_caps):
        rows = corpus.caption_index[image_ids, c_i].astype(np.int64)
        # Fallback to caption 0 if any image has <5 captions
        rows = np.where(rows >= 0, rows, corpus.caption_index[image_ids, 0])
        chunks: list[np.ndarray] = []
        for s in range(0, len(rows), batch):
            chunk = rows[s : s + batch]
            ids_np, lens_np = corpus.tokens.slice_padded(chunk, max_len=max_len, pad_value=corpus.pad_id, tail=False)
            bmax = max(8, min(max_len, int(lens_np.max())))
            ids = torch.from_numpy(np.ascontiguousarray(ids_np[:, :bmax])).long().to(device)
            lens = torch.from_numpy(np.ascontiguousarray(lens_np)).long().to(device)
            valid = torch.arange(bmax, device=device).unsqueeze(0) < lens.unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                emb = model.embed(ids, valid, use_projector=use_projector)
            chunks.append(emb.float().cpu().numpy())
        per_view.append(np.concatenate(chunks, axis=0).astype(np.float64))
    return np.stack(per_view, axis=0)  # (5, N, D)


def _procrustes_retrieval(
    text_cal: np.ndarray,
    img_cal: np.ndarray,
    text_te: np.ndarray,
    img_te: np.ndarray,
) -> dict[str, Any]:
    """Fit ONE orthogonal/Stiefel rotation strictly on calibration pairs and score test."""
    from event_jepa_cube.platonic import fit_orthogonal_procrustes, foscttm, whiten_embeddings

    _, wh_i = whiten_embeddings(img_cal, reg=0.05)
    _, wh_t = whiten_embeddings(text_cal, reg=0.05)
    zi_cal, zi_te = wh_i.transform(img_cal), wh_i.transform(img_te)
    zt_cal, zt_te = wh_t.transform(text_cal), wh_t.transform(text_te)

    align = fit_orthogonal_procrustes(zt_cal, zi_cal, center=True)
    zt_rot = align.map_source(zt_te)

    ui = zi_te / np.maximum(np.linalg.norm(zi_te, axis=1, keepdims=True), 1e-12)
    ut = zt_rot / np.maximum(np.linalg.norm(zt_rot, axis=1, keepdims=True), 1e-12)
    cos = float(np.mean(np.sum(ui * ut, axis=1)))

    # Image -> caption retrieval R@1 / R@5 (exact Flickr30k 1,000 test protocol)
    sim = ui @ ut.T  # (N_test, N_test)
    ranks = np.argsort(-sim, axis=1)
    n_te = len(img_te)
    r1 = float(np.mean([1.0 if ranks[i, 0] == i else 0.0 for i in range(n_te)]))
    r5 = float(np.mean([1.0 if i in ranks[i, :5] else 0.0 for i in range(n_te)]))
    fos = float(foscttm(ui, ut))
    sigma = round(math.sqrt(max(1.0 / (cos * cos) - 1.0, 0.0)), 3) if cos > 0.05 else None
    return {
        "n_cal": len(img_cal),
        "n_test": n_te,
        "r1": round(r1, 4),
        "r5": round(r5, 4),
        "foscttm": round(fos, 4),
        "mean_cosine": round(cos, 4),
        "transfer_noise_sigma": sigma,
    }


def evaluate_paper_protocol(
    corpus: ArrowCorpus,
    model: TextEncoder,
    device: torch.device,
    *,
    arm: str,
    max_len: int,
    seed: int,
    full_30k: bool = False,
) -> dict[str, Any]:
    """Evaluate under Balestriero & LeCun Table 2 + Theorem 3 + §5.2 protocols.

    Scores BOTH backbone (384D, paper default for NTP & JEPA) and projector (512D) so
    the representation choice is transparent rather than hidden.
    """
    from event_jepa_cube.platonic import (
        align_without_pairs,
        foscttm,
        mutual_knn,
        scene_explained_fraction,
        unbiased_linear_cka,
        whiten_embeddings,
    )

    val_ids = corpus.image_ids_by_split[SPLIT_VAL]
    test_ids = corpus.image_ids_by_split[SPLIT_TEST]
    img_val = corpus.dinov2[torch.from_numpy(val_ids)].numpy().astype(np.float64)
    img_te = corpus.dinov2[torch.from_numpy(test_ids)].numpy().astype(np.float64)

    out: dict[str, Any] = {}
    for rep_name, use_proj in (("backbone_384", False), ("projector_512", True)):
        if arm == "next_token" and use_proj:
            continue  # causal NTP never trains the JEPA projector
        txt_val = encode_images_caption0(corpus, model, val_ids, device, max_len=max_len, use_projector=use_proj)
        txt_te = encode_images_caption0(corpus, model, test_ids, device, max_len=max_len, use_projector=use_proj)

        # Fit-free alignment on 1,000 test pairs (whitened using val only -> zero leakage)
        _, wh_i = whiten_embeddings(img_val, reg=0.05)
        _, wh_t = whiten_embeddings(txt_val, reg=0.05)
        zi_te = wh_i.transform(img_te)
        zt_te = wh_t.transform(txt_te)

        mknn = float(mutual_knn(zi_te, zt_te, k=10))
        cka = float(unbiased_linear_cka(zi_te, zt_te))
        val_rot = _procrustes_retrieval(txt_val, img_val, txt_te, img_te)

        rep_res: dict[str, Any] = {
            "mutual_10nn": round(mknn, 4),
            "mutual_10nn_lift": round(mknn / (10.0 / max(len(test_ids) - 1, 1)), 2),
            "unbiased_linear_cka": round(cka, 4),
            "val1k_procrustes": val_rot,
        }

        if full_30k:
            # 30k-pair Procrustes (train+val -> test, paper Table 2 bottom block)
            tr_ids = corpus.image_ids_by_split[SPLIT_TRAIN]
            cal30_ids = np.concatenate([tr_ids, val_ids])
            img_cal30 = corpus.dinov2[torch.from_numpy(cal30_ids)].numpy().astype(np.float64)
            txt_cal30 = encode_images_caption0(
                corpus, model, cal30_ids, device, max_len=max_len, use_projector=use_proj
            )
            rep_res["cal30k_procrustes"] = _procrustes_retrieval(txt_cal30, img_cal30, txt_te, img_te)

            # Theorem 3 empirical scene-explained fraction rho(f) on 2,014 val+test images x 5 captions
            vt_ids = np.concatenate([val_ids, test_ids])
            views5 = encode_all_5_captions(corpus, model, vt_ids, device, max_len=max_len, use_projector=use_proj)
            n_v, n_st, d_v = views5.shape
            flat5 = views5.reshape(n_v * n_st, d_v)
            state_ids = np.tile(np.arange(n_st, dtype=np.int64), n_v).tolist()
            rho_res = scene_explained_fraction(flat5, state_ids, k=32)
            rep_res["theorem3_k32"] = rho_res

            # §5.2 Pair-free GW alignment on unpaired val vs test clouds
            try:
                rng_pf = np.random.default_rng(seed)
                zt_unp = wh_t.transform(txt_val)[rng_pf.permutation(len(txt_val))]
                zi_unp = wh_i.transform(img_val)
                pf = align_without_pairs(zt_unp, zi_unp, max_dim=8, n_restarts=5, seed=seed)
                zt_pf = pf.map_source(zt_te)
                zi_pf = pf.project_target(zi_te)
                ui_p = zi_pf / np.maximum(np.linalg.norm(zi_pf, axis=1, keepdims=True), 1e-12)
                ut_p = zt_pf / np.maximum(np.linalg.norm(zt_pf, axis=1, keepdims=True), 1e-12)
                rep_res["pair_free_gw"] = {
                    "subspace_dim": int(pf.subspace_dim),
                    "gw_loss": round(float(pf.gw_loss), 5),
                    "foscttm": round(float(foscttm(ui_p, ut_p)), 4),
                    "mean_cosine": round(float(np.mean(np.sum(ui_p * ut_p, axis=1))), 4),
                }
            except Exception as exc:
                rep_res["pair_free_gw"] = {"error": str(exc)}

        out[rep_name] = rep_res
    return out


# --------------------------------------------------------------------------
# Training Loop (Optimized for GB10 Blackwell + Triton SIGReg)
# --------------------------------------------------------------------------
@dataclass
class TrainConfig:
    arm: str
    epochs: int = 200
    batch_size: int = 256
    n_views: int = 8
    max_len: int = 64
    lr: float = 5e-4
    weight_decay: float = 0.05
    sigreg_weight: float = 0.02
    sigreg_directions: int = 1024
    mask_prob: float = 0.15
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    seed: int = 42
    dropout: float = 0.0
    grad_checkpoint: bool = False
    varlen: bool = False
    fp8: bool = False
    amp: bool = True
    use_compile: bool = True
    log_every: int = 10
    eval_every: int = 40
    save_mid_epoch: int = 0
    ckpt_tag: str = ""
    save_dir: Path | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


def train_arm(corpus: ArrowCorpus, cfg: TrainConfig, device: torch.device) -> tuple[TextEncoder, dict[str, Any]]:
    """Train one arm with GPU-resident Arrow CSR, dynamic bucketing, SDPA, compile & Triton SIGReg."""
    from hyp015_triton_sigreg import fused_good_view_lejepa_loss

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    corpus.to_device(device)

    causal = cfg.arm == "next_token"
    raw_model = TextEncoder(
        corpus.vocab_size,
        max_len=cfg.max_len,
        causal=causal,
        pad_id=corpus.pad_id,
        dropout=cfg.dropout,
        grad_checkpoint=cfg.grad_checkpoint,
        varlen=cfg.varlen and not causal,
        fp8=cfg.fp8,
    ).to(device)
    use_compile = cfg.use_compile and device.type == "cuda" and not (cfg.varlen and not causal)
    model: Any = torch.compile(raw_model, dynamic=False) if use_compile else raw_model

    opt = torch.optim.AdamW(
        raw_model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    train_ids = corpus.image_ids_by_split[SPLIT_TRAIN]
    if train_ids.size == 0:
        raise RuntimeError("training split is empty")
    steps_per_epoch = max(1, len(train_ids) // cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(total_steps * cfg.warmup_frac))

    def lr_at(step: int) -> float:
        if step < warmup:
            return cfg.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * prog))

    views = 1 if causal else cfg.n_views
    distinct = cfg.arm in ("good_view", "good_view_notrim")
    trim = cfg.arm != "good_view_notrim"

    step = 0
    t0 = time.time()
    eval_curve: list[dict[str, Any]] = []

    for epoch in range(cfg.epochs):
        raw_model.train()
        batches = make_bucketed_batches(
            train_ids, corpus.image_max_len, batch_size=cfg.batch_size, max_len=cfg.max_len, rng=rng
        )
        ep_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
        n_batches = 0
        t_ep = time.time()

        for batch_np, width in batches:
            batch_imgs = torch.from_numpy(batch_np).to(device, dtype=torch.long, non_blocking=True)
            ids, valid = sample_views_gpu(
                corpus,
                batch_imgs,
                n_views=views,
                distinct=distinct,
                trim=trim and not causal,
                mask_prob=cfg.mask_prob if not causal else 0.0,
                width=width,
            )

            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"):
                if causal:
                    logits = model.lm_logits(ids, valid)
                    tgt = ids[:, 1:].reshape(-1)
                    keep = valid[:, 1:].reshape(-1)
                    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1])[keep].float(), tgt[keep])
                else:
                    z = model.embed(ids, valid, use_projector=True)
                    loss, _, _ = fused_good_view_lejepa_loss(
                        z.view(views, int(batch_imgs.shape[0]), -1),
                        sigreg_weight=cfg.sigreg_weight,
                        num_directions=cfg.sigreg_directions,
                    )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
            opt.step()

            ep_loss_gpu += loss.detach().float()
            n_batches += 1
            step += 1

        mean_loss = float((ep_loss_gpu / max(n_batches, 1)).item())
        ep_sec = time.time() - t_ep
        ips = len(train_ids) / max(ep_sec, 1e-6)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"{cfg.arm} diverged at epoch {epoch} (loss={mean_loss})")

        if epoch % cfg.log_every == 0 or epoch == cfg.epochs - 1:
            cfg.history.append({"epoch": epoch, "loss": round(mean_loss, 5), "img_per_s": round(ips, 1)})
            print(
                f"  [{cfg.arm}] ep {epoch + 1:3d}/{cfg.epochs} loss={mean_loss:.4f} "
                f"{ips:6.0f} img/s ({ep_sec:.1f}s/ep, tot={time.time() - t0:.0f}s)",
                flush=True,
            )

        if cfg.eval_every > 0 and ((epoch + 1) % cfg.eval_every == 0) and (epoch + 1) < cfg.epochs:
            ev = evaluate_paper_protocol(
                corpus, raw_model, device, arm=cfg.arm, max_len=cfg.max_len, seed=cfg.seed, full_30k=False
            )
            bb = ev["backbone_384"]
            eval_curve.append({"epoch": epoch + 1, "eval": ev})
            print(
                f"    -> eval ep {epoch + 1}: bb R@1={bb['val1k_procrustes']['r1']:.4f} "
                f"R@5={bb['val1k_procrustes']['r5']:.4f} m10NN={bb['mutual_10nn']:.4f} "
                f"CKA={bb['unbiased_linear_cka']:.4f} FOSCTTM={bb['val1k_procrustes']['foscttm']:.4f}",
                flush=True,
            )

        if cfg.save_dir is not None and cfg.save_mid_epoch > 0 and (epoch + 1) == cfg.save_mid_epoch:
            cfg.save_dir.mkdir(parents=True, exist_ok=True)
            tag = f"_{cfg.ckpt_tag}" if cfg.ckpt_tag else ""
            torch.save(raw_model.state_dict(), cfg.save_dir / f"ckpt_{cfg.arm}{tag}_s{cfg.seed}_ep{epoch + 1}.pt")

    if cfg.save_dir is not None:
        cfg.save_dir.mkdir(parents=True, exist_ok=True)
        tag = f"_{cfg.ckpt_tag}" if cfg.ckpt_tag else ""
        torch.save(raw_model.state_dict(), cfg.save_dir / f"ckpt_{cfg.arm}{tag}_s{cfg.seed}.pt")

    return raw_model, {
        "arm": cfg.arm,
        "steps": step,
        "elapsed_s": round(time.time() - t0, 1),
        "history": cfg.history,
        "eval_curve": eval_curve,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-views", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--sigreg-weight", type=float, default=0.02)
    ap.add_argument("--sigreg-directions", type=int, default=1024)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--varlen", action="store_true", help="use zero-pad Triton varlen attention & fused norm/GELU")
    ap.add_argument("--fp8", action="store_true", help="enable Blackwell dynamic e4m3fn FP8 Linear with --varlen")
    ap.add_argument("--save-mid-epoch", type=int, default=0)
    ap.add_argument("--ckpt-tag", default="")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "examples"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}", flush=True)

    corpus = load_corpus(args.data_dir)
    print(
        f"corpus: {len(corpus.caption_counts)} images, {corpus.tokens.num_sequences} captions, "
        f"max_caps={corpus.max_caps}, vocab={corpus.vocab_size}, "
        f"train/val/test={[len(corpus.image_ids_by_split[s]) for s in (0, 1, 2)]}",
        flush=True,
    )

    results: dict[str, Any] = {
        "hypothesis": "HYP-015",
        "paper": "arXiv:2610.39302v1",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "n_views": args.n_views,
            "max_len": args.max_len,
            "lr": args.lr,
            "sigreg_weight": args.sigreg_weight,
            "sigreg_directions": args.sigreg_directions,
            "seeds": args.seeds,
            "compile": not args.no_compile,
        },
        "arms": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        # Preserve prior arms when resuming or running arms in parallel into separate files
        try:
            prev = json.loads(args.out.read_text())
            if isinstance(prev.get("arms"), dict):
                results["arms"] = prev["arms"]
        except Exception:
            pass

    for arm in args.arms:
        results["arms"].setdefault(arm, {})
        for seed in args.seeds:
            print(f"=== {arm} seed={seed} (M={args.sigreg_directions}, compile={not args.no_compile}) ===", flush=True)
            cfg = TrainConfig(
                arm=arm,
                epochs=args.epochs,
                batch_size=args.batch_size,
                n_views=args.n_views,
                max_len=args.max_len,
                lr=args.lr,
                sigreg_weight=args.sigreg_weight,
                sigreg_directions=args.sigreg_directions,
                seed=seed,
                dropout=args.dropout,
                grad_checkpoint=args.grad_checkpoint,
                varlen=args.varlen,
                fp8=args.fp8,
                amp=not args.no_amp,
                use_compile=not args.no_compile,
                log_every=args.log_every,
                eval_every=args.eval_every,
                save_mid_epoch=args.save_mid_epoch,
                ckpt_tag=args.ckpt_tag,
                save_dir=args.ckpt_dir,
            )
            try:
                model, tstats = train_arm(corpus, cfg, device)
                final_eval = evaluate_paper_protocol(
                    corpus, model, device, arm=arm, max_len=args.max_len, seed=seed, full_30k=True
                )
                results["arms"][arm][str(seed)] = {"train": tstats, "test": final_eval}
                bb = final_eval["backbone_384"]
                print(
                    f"  FINAL [{arm} s={seed}] bb val1k R@1={bb['val1k_procrustes']['r1']:.4f} "
                    f"cal30k R@1={bb['cal30k_procrustes']['r1']:.4f} "
                    f"m10NN={bb['mutual_10nn']:.4f} CKA={bb['unbiased_linear_cka']:.4f} "
                    f"FOSCTTM={bb['val1k_procrustes']['foscttm']:.4f} "
                    f"rho32={bb['theorem3_k32']['rho']:.4f} "
                    f"pf_FOSCTTM={bb['pair_free_gw'].get('foscttm')}",
                    flush=True,
                )
            except Exception as exc:
                import traceback

                traceback.print_exc()
                results["arms"][arm][str(seed)] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  !! {arm} seed={seed} failed: {exc}", flush=True)
            args.out.write_text(json.dumps(results, indent=2))

    args.out.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
