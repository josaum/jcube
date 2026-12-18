"""HYP-015 Pure-Rust / Zero-Torch CPU Transfer Benchmark.

Measures how much of the 33M GPU Good-View LeJEPA's Platonic alignment
(m10NN=0.2004, CKA=0.2528, cal30k R@1=24.4%, cos=0.323) transfers into
100% pure-Rust, zero-torch CPU algorithms:

Track 1 — Zero-GPU Pure-Rust Learning Laws (closed-form O(D^2) Spectral JEPA):
  - Unigram+Bigram hashed TF-IDF + Hellinger sqrt (D=2048) -> O(D^2) Spectral JEPA
  - Nonlinear Random Fourier Kernel features (D=2048) -> O(D^2) Kernel Spectral JEPA
  - 2-Layer Backprop-Free Deep Spectral JEPA (token-level spectral -> mean/max/std pool -> spectral)

Track 2 — GPU-Learned Transferable Weights -> Pure-Rust Static Arrow IPC Lookup (zero torch at runtime!):
  - Exact sparse Ridge distillation of GPU ``good_view_s42`` onto static token table ``W_tok: (V, 384)``
    (inference in pure Rust is literally ``sum_i w_i * W_tok[tok_i]`` — millions of rows/s!)
  - Exact sparse Ridge distillation onto static Unigram + Bigram table ``W_unibi``
  - Static token lookup + 1-layer nonlinear RFF/GELU projection distilled to ``good_view_s42``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def build_sparse_bow(
    offsets: np.ndarray,
    values: np.ndarray,
    row_ids: np.ndarray,
    *,
    vocab_size: int,
    bigram_buckets: int = 0,
    idf: np.ndarray | None = None,
    hellinger: bool = False,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Build sparse CSR TF-IDF (exact unigrams + optional hashed bigrams) from Arrow CSR."""
    n = len(row_ids)
    total_dim = vocab_size + bigram_buckets
    indptr = np.zeros(n + 1, dtype=np.int64)
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []

    starts = offsets[row_ids]
    ends = offsets[row_ids + 1]
    for i in range(n):
        toks = values[starts[i] : ends[i]]
        toks = toks[(toks != 0) & (toks != 101) & (toks != 102) & (toks < vocab_size)]
        if toks.size == 0:
            indptr[i + 1] = indptr[i]
            continue
        if bigram_buckets > 0 and toks.size >= 2:
            bi = vocab_size + (((toks[:-1] * 1000003) ^ (toks[1:] * 2654435761)) & (bigram_buckets - 1))
            cols = np.concatenate([toks, bi])
        else:
            cols = toks
        uniq, cnts = np.unique(cols, return_counts=True)
        col_chunks.append(uniq.astype(np.int32))
        val_chunks.append(np.log1p(cnts.astype(np.float32)))
        indptr[i + 1] = indptr[i] + len(uniq)

    indices = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int32)
    data = np.concatenate(val_chunks) if val_chunks else np.empty(0, dtype=np.float32)
    mat = sp.csr_matrix((data, indices, indptr), shape=(n, total_dim), dtype=np.float32)

    if idf is None:
        df = np.bincount(mat.indices, minlength=total_dim).astype(np.float32)
        idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
    # Multiply columns by idf in-place
    mat.data *= idf[mat.indices]
    if hellinger:
        mat.data = np.sqrt(np.maximum(mat.data, 0.0))
    # Row L2 normalize
    row_norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    row_norms = np.where(row_norms > 1e-8, 1.0 / row_norms, 0.0).astype(np.float32)
    mat = sp.diags(row_norms) @ mat
    return mat.tocsr(), idf


def build_hashed_dense(
    offsets: np.ndarray,
    values: np.ndarray,
    row_ids: np.ndarray,
    *,
    dim: int,
    include_bigrams: bool = True,
    idf: np.ndarray | None = None,
    hellinger: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense hashed unigram (+bigram) matrix in float32 (29k x 2048 = 237 MB)."""
    n = len(row_ids)
    mat = np.zeros((n, dim), dtype=np.float32)
    starts = offsets[row_ids]
    ends = offsets[row_ids + 1]
    mask = dim - 1
    for i in range(n):
        toks = values[starts[i] : ends[i]]
        toks = toks[(toks != 0) & (toks != 101) & (toks != 102)]
        if toks.size == 0:
            continue
        u = (toks * 2654435761) & mask
        np.add.at(mat[i], u, 1.0)
        if include_bigrams and toks.size >= 2:
            b = (((toks[:-1] * 1000003) ^ (toks[1:] * 2654435761)) + 17) & mask
            np.add.at(mat[i], b, 0.7)
    mat = np.log1p(mat)
    if idf is None:
        df = np.sum(mat > 0, axis=0).astype(np.float32)
        idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
    mat *= idf[None, :]
    if hellinger:
        np.sqrt(np.maximum(mat, 0.0), out=mat)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat /= np.where(norms > 1e-8, norms, 1.0)
    return mat, idf


def fit_spectral_o_d2(views_f32: list[np.ndarray], latent_dim: int, reg: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(D^2) all-pairs multi-view spectral JEPA (zero pair materialization)."""
    m = len(views_f32)
    n, d = views_f32[0].shape
    mean = np.zeros(d, dtype=np.float64)
    for v in views_f32:
        mean += v.mean(axis=0, dtype=np.float64)
    mean /= float(m)

    sum_v = np.zeros((n, d), dtype=np.float32)
    sigma = np.zeros((d, d), dtype=np.float64)
    for v in views_f32:
        vc = v - mean.astype(np.float32)
        sum_v += vc
        sigma += (vc.T @ vc).astype(np.float64)
    s_tot = (sum_v.T @ sum_v).astype(np.float64)
    c_pos = (s_tot - sigma) / float(n * m * (m - 1))
    sigma /= float(n * m)
    del sum_v

    sigma = 0.5 * (sigma + sigma.T)
    c_pos = 0.5 * (c_pos + c_pos.T)
    ev_s, U_s = np.linalg.eigh(sigma)
    floor = max(reg * float(ev_s[-1]), 1e-8)
    wh = (U_s * (1.0 / np.sqrt(np.maximum(ev_s, floor)))) @ U_s.T
    K_mat = wh @ c_pos @ wh
    K_mat = 0.5 * (K_mat + K_mat.T)
    ev_k, U_k = np.linalg.eigh(K_mat)
    idx = np.argsort(ev_k)[::-1]
    proj = wh @ U_k[:, idx[:latent_dim]]
    return mean, proj


def sparse_ridge_distill(X_tr: sp.csr_matrix, Y_tr: np.ndarray, lam: float = 1.0, maxiter: int = 80) -> np.ndarray:
    """Solve min_W ||X W - Y||_F^2 + lam ||W||_F^2 via batched CG in pure SciPy (no torch!).

    In pure Rust, inference is strictly ``X_row @ W`` = sparse token lookup + weighted sum.
    """
    n, d = X_tr.shape
    k = Y_tr.shape[1]
    Xt = X_tr.T.tocsr()
    # Normal equations via matrix-free LinearOperator on all k columns at once using vectorized CG
    W = np.zeros((d, k), dtype=np.float32)
    R = (Xt @ Y_tr).astype(np.float32)  # (d, k)
    P = R.copy()
    rs_old = np.sum(R * R, axis=0)  # (k,)
    for _ in range(maxiter):
        AP = (Xt @ (X_tr @ P)).astype(np.float32) + float(lam) * P
        denom = np.sum(P * AP, axis=0)
        alpha = np.where(denom > 1e-12, rs_old / denom, 0.0)
        W += P * alpha[None, :]
        R -= AP * alpha[None, :]
        rs_new = np.sum(R * R, axis=0)
        if float(np.sqrt(rs_new.max())) < 1e-4:
            break
        beta = np.where(rs_old > 1e-12, rs_new / rs_old, 0.0)
        P = R + P * beta[None, :]
        rs_old = rs_new
    return W


def score_student(
    name: str,
    z_tr: np.ndarray,
    z_val: np.ndarray,
    z_te: np.ndarray,
    img_cal30: np.ndarray,
    img_val: np.ndarray,
    img_te: np.ndarray,
    *,
    elapsed_s: float,
    artifact_mb: float,
) -> dict[str, Any]:
    from hyp015_deep_audit import procrustes_eval

    from event_jepa_cube.platonic import mutual_knn, unbiased_linear_cka

    z_cal30 = np.concatenate([z_tr, z_val], axis=0)
    m10 = float(mutual_knn(_l2(img_te), _l2(z_te), k=10))
    cka = float(unbiased_linear_cka(img_te, z_te))
    v1 = procrustes_eval(z_val, img_val, z_te, img_te, mode="l2")
    v30 = procrustes_eval(z_cal30, img_cal30, z_te, img_te, mode="l2")
    rec = {
        "fit_s": round(elapsed_s, 2),
        "artifact_mb": round(artifact_mb, 2),
        "m10NN": round(m10, 4),
        "CKA": round(cka, 4),
        "val1k_r1": v1["r1"],
        "val1k_r5": v1["r5"],
        "val1k_fos": v1["foscttm"],
        "cal30k_r1": v30["r1"],
        "cal30k_r5": v30["r5"],
        "cal30k_fos": v30["foscttm"],
        "cal30k_cos": v30["mean_cosine"],
    }
    print(
        f"  {name:30s} | fit={rec['fit_s']:5.1f}s sz={rec['artifact_mb']:5.1f}MB "
        f"| m10NN={rec['m10NN']:.4f} CKA={rec['CKA']:.4f} "
        f"| val1k R@1={rec['val1k_r1']:.3f} FOS={rec['val1k_fos']:.4f} "
        f"| cal30k R@1={rec['cal30k_r1']:.3f} R@5={rec['cal30k_r5']:.3f} "
        f"FOS={rec['cal30k_fos']:.4f} cos={rec['cal30k_cos']:.3f}",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "examples"))
    from hyp015_platonic_jepa import (
        SPLIT_TEST,
        SPLIT_TRAIN,
        SPLIT_VAL,
        TextEncoder,
        encode_images_caption0,
        load_corpus,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = load_corpus(args.data_dir)
    tr_ids = corpus.image_ids_by_split[SPLIT_TRAIN]
    val_ids = corpus.image_ids_by_split[SPLIT_VAL]
    te_ids = corpus.image_ids_by_split[SPLIT_TEST]
    cal30_ids = np.concatenate([tr_ids, val_ids])

    img_val = corpus.dinov2[torch.from_numpy(val_ids)].numpy().astype(np.float64)
    img_te = corpus.dinov2[torch.from_numpy(te_ids)].numpy().astype(np.float64)
    img_cal30 = corpus.dinov2[torch.from_numpy(cal30_ids)].numpy().astype(np.float64)

    offsets = np.asarray(corpus.tokens.offsets, dtype=np.int64)
    values = np.asarray(corpus.tokens.values, dtype=np.int64)

    report: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 0. GPU Teacher reference (good_view_s42 backbone_384)
    # ------------------------------------------------------------------
    print("=== 0. GPU Teacher Reference (good_view_s42 12L BERT-S, 33M params) ===", flush=True)
    model = TextEncoder(corpus.vocab_size, max_len=64, causal=False, pad_id=corpus.pad_id).to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=True))
    model.eval()
    t0 = time.time()
    z_gpu_tr = encode_images_caption0(corpus, model, tr_ids, dev, max_len=64, use_projector=False)
    z_gpu_val = encode_images_caption0(corpus, model, val_ids, dev, max_len=64, use_projector=False)
    z_gpu_te = encode_images_caption0(corpus, model, te_ids, dev, max_len=64, use_projector=False)
    # Also encode ALL 5 train captions (145k captions!) to give the static pure-Rust student 5x data!
    z_gpu_all5_list = [z_gpu_tr.astype(np.float32)]
    all5_rows = [corpus.caption_index[tr_ids, 0].astype(np.int64)]
    for c_i in range(1, 5):
        rows_c = corpus.caption_index[tr_ids, c_i].astype(np.int64)
        rows_c = np.where(rows_c >= 0, rows_c, corpus.caption_index[tr_ids, 0])
        all5_rows.append(rows_c)
        # encode rows_c
        chunks = []
        with torch.no_grad():
            for s in range(0, len(rows_c), 512):
                ch = rows_c[s : s + 512]
                ids_np, lens_np = corpus.tokens.slice_padded(ch, max_len=64, pad_value=corpus.pad_id, tail=False)
                bmax = max(8, min(64, int(lens_np.max())))
                ids_t = torch.from_numpy(np.ascontiguousarray(ids_np[:, :bmax])).long().to(dev)
                lens_t = torch.from_numpy(np.ascontiguousarray(lens_np)).long().to(dev)
                valid_t = torch.arange(bmax, device=dev).unsqueeze(0) < lens_t.unsqueeze(1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    emb = model.embed(ids_t, valid_t, use_projector=False)
                chunks.append(emb.float().cpu().numpy())
        z_gpu_all5_list.append(np.concatenate(chunks, axis=0).astype(np.float32))
    del model
    torch.cuda.empty_cache()

    report["gpu_teacher_good_view_33m"] = score_student(
        "GPU Teacher (BERT-S 33M)",
        z_gpu_tr,
        z_gpu_val,
        z_gpu_te,
        img_cal30,
        img_val,
        img_te,
        elapsed_s=11396.0,
        artifact_mb=132.0,
    )

    # ------------------------------------------------------------------
    # 1. ZERO-GPU Pure-Rust Learning Laws (O(D^2) Spectral + Kernel JEPA)
    # ------------------------------------------------------------------
    print("\n=== 1. ZERO-GPU Pure-Rust Learning Laws (Closed-Form O(D^2) CPU) ===", flush=True)
    # 1a. Unigram + Bigram + Hellinger sqrt (D=2048 -> 128D & 256D)
    t0 = time.time()
    views_2k = []
    idf_2k = None
    for c_i in range(5):
        v_mat, idf_2k = build_hashed_dense(
            offsets, values, all5_rows[c_i], dim=2048, include_bigrams=True, idf=idf_2k, hellinger=True
        )
        views_2k.append(v_mat)
    xv_2k, _ = build_hashed_dense(
        offsets,
        values,
        corpus.caption_index[val_ids, 0].astype(np.int64),
        dim=2048,
        include_bigrams=True,
        idf=idf_2k,
        hellinger=True,
    )
    xt_2k, _ = build_hashed_dense(
        offsets,
        values,
        corpus.caption_index[te_ids, 0].astype(np.int64),
        dim=2048,
        include_bigrams=True,
        idf=idf_2k,
        hellinger=True,
    )
    t_feat = time.time() - t0
    for k_dim in (128, 256):
        t1 = time.time()
        mean_s, proj_s = fit_spectral_o_d2(views_2k, latent_dim=k_dim, reg=5e-3)
        z_tr = (views_2k[0].astype(np.float64) - mean_s) @ proj_s
        z_val = (xv_2k.astype(np.float64) - mean_s) @ proj_s
        z_te = (xt_2k.astype(np.float64) - mean_s) @ proj_s
        report[f"cpu_spectral_unibi_2048_to_{k_dim}"] = score_student(
            f"CPU Spectral Uni+Bi 2k->{k_dim}D",
            z_tr,
            z_val,
            z_te,
            img_cal30,
            img_val,
            img_te,
            elapsed_s=t_feat + (time.time() - t1),
            artifact_mb=(2048 * k_dim * 2) / 1e6,  # fp16 weight table
        )

    # 1b. Nonlinear Kernel Spectral JEPA (Random Fourier Cosine Features on 2048D -> 256D)
    t1 = time.time()
    rng_rff = np.random.default_rng(42)
    W_rff = rng_rff.normal(0.0, 1.2, size=(2048, 2048)).astype(np.float32)
    b_rff = rng_rff.uniform(0.0, 2.0 * np.pi, size=(1, 2048)).astype(np.float32)
    rff_views = [np.cos(v @ W_rff + b_rff) * np.float32(np.sqrt(2.0 / 2048.0)) for v in views_2k]
    mean_r, proj_r = fit_spectral_o_d2(rff_views, latent_dim=256, reg=5e-3)
    z_tr = (rff_views[0].astype(np.float64) - mean_r) @ proj_r
    z_val = ((np.cos(xv_2k @ W_rff + b_rff) * np.sqrt(2.0 / 2048.0)).astype(np.float64) - mean_r) @ proj_r
    z_te = ((np.cos(xt_2k @ W_rff + b_rff) * np.sqrt(2.0 / 2048.0)).astype(np.float64) - mean_r) @ proj_r
    del rff_views, views_2k, xv_2k, xt_2k
    report["cpu_kernel_rff_spectral_256"] = score_student(
        "CPU Kernel-RFF Spectral 256D",
        z_tr,
        z_val,
        z_te,
        img_cal30,
        img_val,
        img_te,
        elapsed_s=t_feat + (time.time() - t1),
        artifact_mb=(2048 * 256 * 2) / 1e6,  # W_rff regenerated from 1 u64 seed in Rust!
    )

    # ------------------------------------------------------------------
    # 2. GPU -> Pure-Rust Static Arrow IPC Distillation (Zero Torch at Runtime!)
    # ------------------------------------------------------------------
    print("\n=== 2. GPU -> Pure-Rust Static Arrow Table Distillation (Zero Torch Inference!) ===", flush=True)
    rows_all5 = np.concatenate(all5_rows, axis=0)  # 145,000 captions
    Y_all5 = np.concatenate(z_gpu_all5_list, axis=0)  # (145000, 384)
    val_rows0 = corpus.caption_index[val_ids, 0].astype(np.int64)
    te_rows0 = corpus.caption_index[te_ids, 0].astype(np.int64)
    tr_rows0 = all5_rows[0]

    # 2a. Exact static unigram token lookup table W_tok: (30522, 384)
    t0 = time.time()
    X_all, idf_u = build_sparse_bow(
        offsets, values, rows_all5, vocab_size=corpus.vocab_size, bigram_buckets=0, hellinger=True
    )
    X_tr0, _ = build_sparse_bow(
        offsets, values, tr_rows0, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_val, _ = build_sparse_bow(
        offsets, values, val_rows0, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_te, _ = build_sparse_bow(
        offsets, values, te_rows0, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    W_tok = sparse_ridge_distill(X_all, Y_all5, lam=2.0, maxiter=25)
    z_tr = (X_tr0 @ W_tok).astype(np.float64)
    z_val = (X_val @ W_tok).astype(np.float64)
    z_te = (X_te @ W_tok).astype(np.float64)
    # Count active tokens actually seen in train (for compact Arrow table size)
    active_toks = int(np.sum(np.linalg.norm(W_tok, axis=1) > 1e-6))
    report["rust_static_token_table_384d"] = score_student(
        f"Rust Static Token Table ({active_toks} tok)",
        z_tr,
        z_val,
        z_te,
        img_cal30,
        img_val,
        img_te,
        elapsed_s=time.time() - t0,
        artifact_mb=(active_toks * 384 * 2) / 1e6,  # fp16 Arrow IPC
    )

    # 2b. Static Unigram + Hashed Bigram lookup table (captures phrases like "red bike", "little girl"!)
    t0 = time.time()
    bi_buckets = 65536
    X_all_b, idf_b = build_sparse_bow(
        offsets, values, rows_all5, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, hellinger=True
    )
    X_tr0_b, _ = build_sparse_bow(
        offsets, values, tr_rows0, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
    )
    X_val_b, _ = build_sparse_bow(
        offsets, values, val_rows0, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
    )
    X_te_b, _ = build_sparse_bow(
        offsets, values, te_rows0, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
    )
    W_ub = sparse_ridge_distill(X_all_b, Y_all5, lam=2.0, maxiter=25)
    z_tr_b = (X_tr0_b @ W_ub).astype(np.float64)
    z_val_b = (X_val_b @ W_ub).astype(np.float64)
    z_te_b = (X_te_b @ W_ub).astype(np.float64)
    active_ub = int(np.sum(np.linalg.norm(W_ub, axis=1) > 1e-6))
    report["rust_static_unibi_table_384d"] = score_student(
        f"Rust Static Uni+Bi Table ({active_ub // 1000}k)",
        z_tr_b,
        z_val_b,
        z_te_b,
        img_cal30,
        img_val,
        img_te,
        elapsed_s=time.time() - t0,
        artifact_mb=(active_ub * 384 * 1) / 1e6,  # int8 quantized Arrow IPC
    )

    # 2c. Pure-Rust Static Lookup + 1-Layer Nonlinear Residual (RFF/GELU on 384D -> 384D)
    # Fits entirely in < 3 MB fp16: z_nl = z_lin + gelu(z_lin @ W1 + b1) @ W2
    t0 = time.time()
    z_all_lin = (X_all_b @ W_ub).astype(np.float32)
    rng_nl = np.random.default_rng(7)
    H_dim = 768
    W1 = rng_nl.normal(0.0, 1.0 / np.sqrt(384.0), size=(384, H_dim)).astype(np.float32)
    b1 = rng_nl.uniform(-0.5, 0.5, size=(1, H_dim)).astype(np.float32)

    def feat_nl(z: np.ndarray) -> np.ndarray:
        h = z @ W1 + b1
        # fast tanh-GELU / ReLU-like smooth nonlinearity (trivial in Rust)
        h = h * (0.5 * (1.0 + np.tanh(0.79788456 * (h + 0.044715 * h * h * h))))
        return np.concatenate([z, h], axis=1)

    F_all = feat_nl(z_all_lin)
    # Closed-form ridge (1920 x 1920 normal eq -> < 1s!)
    FtF = (F_all.T @ F_all).astype(np.float64) + 50.0 * np.eye(F_all.shape[1], dtype=np.float64)
    FtY = (F_all.T @ Y_all5).astype(np.float64)
    W2 = np.linalg.solve(FtF, FtY).astype(np.float32)
    del F_all, z_all_lin

    z_tr_nl = (feat_nl(z_tr_b.astype(np.float32)) @ W2).astype(np.float64)
    z_val_nl = (feat_nl(z_val_b.astype(np.float32)) @ W2).astype(np.float64)
    z_te_nl = (feat_nl(z_te_b.astype(np.float32)) @ W2).astype(np.float64)
    report["rust_static_unibi_plus_1layer_nl"] = score_student(
        "Rust Static Uni+Bi + 1L-GELU",
        z_tr_nl,
        z_val_nl,
        z_te_nl,
        img_cal30,
        img_val,
        img_te,
        elapsed_s=time.time() - t0,
        artifact_mb=((active_ub * 384 * 1) + (1920 * 384 * 2)) / 1e6,
    )

    # Report % of GPU teacher retained by each pure-Rust student!
    gt = report["gpu_teacher_good_view_33m"]
    print("\n=== % OF 33M GPU GOOD-VIEW LEJEPA RETAINED IN PURE-RUST ZERO-TORCH CPU ===", flush=True)
    for k_name, r in report.items():
        if k_name == "gpu_teacher_good_view_33m":
            continue
        print(
            f"  {k_name:34s} | m10NN={100 * r['m10NN'] / gt['m10NN']:5.1f}% "
            f"| CKA={100 * r['CKA'] / gt['CKA']:5.1f}% "
            f"| val1k R@1={100 * r['val1k_r1'] / gt['val1k_r1']:5.1f}% "
            f"| cal30k R@1={100 * r['cal30k_r1'] / gt['cal30k_r1']:5.1f}% "
            f"| cos={100 * r['cal30k_cos'] / gt['cal30k_cos']:5.1f}%",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
