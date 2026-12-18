"""HYP-015 Deep Audit: unwhitened vs ZCA Procrustes, Theorem 3 exact bound check,
full-29k closed-form Spectral JEPA, and §5.2 15k/15k unpaired Flickr alignment.

Runs zero-retrain analysis on all saved ``ckpt_*.pt`` checkpoints plus zero-torch
``event_jepa_cube.platonic.fit_multi_view_spectral_jepa`` on the full 29k Karpathy split.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def procrustes_eval(
    text_cal: np.ndarray,
    img_cal: np.ndarray,
    text_te: np.ndarray,
    img_te: np.ndarray,
    *,
    mode: str = "l2",
    pca_dim: int | None = None,
) -> dict[str, Any]:
    """Compare single orthogonal Procrustes under ZCA, L2-normalized, and PCA-truncated modes."""
    from event_jepa_cube.platonic import fit_orthogonal_procrustes, foscttm, whiten_embeddings

    if mode == "zca":
        _, wh_i = whiten_embeddings(img_cal, reg=0.05)
        _, wh_t = whiten_embeddings(text_cal, reg=0.05)
        zi_cal, zi_te = wh_i.transform(img_cal), wh_i.transform(img_te)
        zt_cal, zt_te = wh_t.transform(text_cal), wh_t.transform(text_te)
    elif mode == "l2":
        # Center + L2-normalize (matches standard PRH / Balestriero & LeCun retrieval protocol)
        mi = img_cal.mean(axis=0, keepdims=True)
        mt = text_cal.mean(axis=0, keepdims=True)
        zi_cal, zi_te = _l2_normalize(img_cal - mi), _l2_normalize(img_te - mi)
        zt_cal, zt_te = _l2_normalize(text_cal - mt), _l2_normalize(text_te - mt)
    elif mode == "pca_l2":
        assert pca_dim is not None
        mi = img_cal.mean(axis=0, keepdims=True)
        mt = text_cal.mean(axis=0, keepdims=True)
        _, _, vi = np.linalg.svd(img_cal - mi, full_matrices=False)
        _, _, vt = np.linalg.svd(text_cal - mt, full_matrices=False)
        ki = min(pca_dim, vi.shape[0])
        kt = min(pca_dim, vt.shape[0])
        zi_cal, zi_te = _l2_normalize((img_cal - mi) @ vi[:ki].T), _l2_normalize((img_te - mi) @ vi[:ki].T)
        zt_cal, zt_te = _l2_normalize((text_cal - mt) @ vt[:kt].T), _l2_normalize((text_te - mt) @ vt[:kt].T)
    else:
        raise ValueError(f"unknown mode {mode}")

    align = fit_orthogonal_procrustes(zt_cal, zi_cal, center=True)
    zt_rot = align.map_source(zt_te)
    ui, ut = _l2_normalize(zi_te), _l2_normalize(zt_rot)
    cos = float(np.mean(np.sum(ui * ut, axis=1)))
    sim = ui @ ut.T
    ranks = np.argsort(-sim, axis=1)
    n_te = len(img_te)
    r1 = float(np.mean([1.0 if ranks[i, 0] == i else 0.0 for i in range(n_te)]))
    r5 = float(np.mean([1.0 if i in ranks[i, :5] else 0.0 for i in range(n_te)]))
    r10 = float(np.mean([1.0 if i in ranks[i, :10] else 0.0 for i in range(n_te)]))
    fos = float(foscttm(ui, ut))
    sigma = round(math.sqrt(max(1.0 / (cos * cos) - 1.0, 0.0)), 3) if cos > 0.05 else None
    return {
        "r1": round(r1, 4),
        "r5": round(r5, 4),
        "r10": round(r10, 4),
        "foscttm": round(fos, 4),
        "mean_cosine": round(cos, 4),
        "transfer_noise_sigma": sigma,
    }


def theorem3_exact_check(
    views5: np.ndarray,  # (5, N_vt, D_t)
    img_vt: np.ndarray,  # (N_vt, D_i)
    k: int = 32,
) -> dict[str, Any]:
    """Verify Theorem 3 inequality: measured best-rotation whitened squared error >= 2k(1 - rho).

    Follows arXiv:2610.39302v1 §3.1: project both modalities to top-k principal directions,
    ZCA-whiten each to unit covariance I_k, compute rho(f) from the 5 captions per image,
    and measure actual best-rotation error E[||Q z_t - z_i||^2] on held-out pairs.
    """
    from event_jepa_cube.platonic import fit_orthogonal_procrustes, scene_explained_fraction, whiten_embeddings

    n_v, n_st, d_t = views5.shape
    flat5 = views5.reshape(n_v * n_st, d_t)
    state_ids = np.tile(np.arange(n_st, dtype=np.int64), n_v).tolist()
    rho_info = scene_explained_fraction(flat5, state_ids, k=k, reg=1e-3)

    # Top-k PCA + ZCA whitening on both sides (fit on first half, evaluate on second half)
    mid = n_st // 2
    txt0 = views5[0]  # single caption[0] per image
    mt = txt0[:mid].mean(axis=0, keepdims=True)
    mi = img_vt[:mid].mean(axis=0, keepdims=True)
    _, _, vt_t = np.linalg.svd(txt0[:mid] - mt, full_matrices=False)
    _, _, vt_i = np.linalg.svd(img_vt[:mid] - mi, full_matrices=False)
    kk = min(k, vt_t.shape[0], vt_i.shape[0])

    t_cal_k = (txt0[:mid] - mt) @ vt_t[:kk].T
    t_te_k = (txt0[mid:] - mt) @ vt_t[:kk].T
    i_cal_k = (img_vt[:mid] - mi) @ vt_i[:kk].T
    i_te_k = (img_vt[mid:] - mi) @ vt_i[:kk].T

    _, wt = whiten_embeddings(t_cal_k, reg=1e-3)
    _, wi = whiten_embeddings(i_cal_k, reg=1e-3)
    zt_cal, zt_te = wt.transform(t_cal_k), wt.transform(t_te_k)
    zi_cal, zi_te = wi.transform(i_cal_k), wi.transform(i_te_k)

    rot = fit_orthogonal_procrustes(zt_cal, zi_cal, center=True)
    zt_rot = rot.map_source(zt_te)
    measured_err = float(np.mean(np.sum((zt_rot - zi_te) ** 2, axis=1)))

    # Leading per-direction correlations (Figure 6)
    corrs = []
    for d in range(min(16, kk)):
        a, b = zt_rot[:, d], zi_te[:, d]
        den = float(np.std(a) * np.std(b))
        corrs.append(round(abs(float(np.mean((a - a.mean()) * (b - b.mean())) / den)) if den > 1e-12 else 0.0, 3))

    bound = float(rho_info["theorem3_error_lower_bound"])
    return {
        "k": kk,
        "rho": rho_info["rho"],
        "theorem3_lower_bound": round(bound, 3),
        "measured_whitened_error": round(measured_err, 3),
        "inequality_holds": bool(measured_err >= bound - 1e-6),
        "headroom_gap": round(measured_err - bound, 3),
        "top16_dir_corrs": corrs,
    }


def run_closed_form_spectral_29k(corpus: Any) -> dict[str, Any]:
    """Closed-form zero-torch Good-View vs Bad-View Spectral JEPA on full 29k Flickr30k."""
    from event_jepa_cube.platonic import mutual_knn, unbiased_linear_cka

    t0 = time.time()
    tr_ids = corpus.image_ids_by_split[0]
    val_ids = corpus.image_ids_by_split[1]
    te_ids = corpus.image_ids_by_split[2]

    # 512D hashed TF-IDF features from Arrow CSR tokens (matches HYP-014)
    dim_bow = 512
    offsets = np.asarray(corpus.tokens.offsets, dtype=np.int64)
    values = np.asarray(corpus.tokens.values, dtype=np.int64)

    def csr_to_hashed_tfidf(row_ids: np.ndarray, idf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = len(row_ids)
        mat = np.zeros((n, dim_bow), dtype=np.float32)
        starts = offsets[row_ids]
        ends = offsets[row_ids + 1]
        for i in range(n):
            toks = values[starts[i] : ends[i]]
            toks = toks[(toks != 0) & (toks != 101) & (toks != 102)]
            if toks.size:
                buckets = (toks * 2654435761) & (dim_bow - 1)
                np.add.at(mat[i], buckets, 1.0)
        mat = np.log1p(mat)
        if idf is None:
            df = np.sum(mat > 0, axis=0).astype(np.float32)
            idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
        mat *= idf[None, :]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat /= np.where(norms > 1e-8, norms, 1.0)
        return mat, idf  # float32 (only 59 MB per 29k x 512 view!)

    def fit_multiview_spectral_exact_lowmem(
        views_f32: list[np.ndarray], latent_dim: int, reg: float = 1e-2
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact closed-form multi-view spectral JEPA in O(D^2) memory (~2 MB instead of 10 GB!).

        Mathematically identical to ``fit_multi_view_spectral_jepa`` over all unordered pairs
        ``(a < b)`` of the ``m`` views:
          mean = (1/m) sum_a mean(V_a)
          Sigma = (1/m) sum_a Cov(V_a)
          C_pos = (1 / (m*(m-1))) * ( (sum_a V_a)^T (sum_a V_a) - sum_a V_a^T V_a ) / N
        """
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
        # All unordered pairs a != b: (sum_a vc_a)^T (sum_a vc_a) - sum_a vc_a^T vc_a
        s_tot = (sum_v.T @ sum_v).astype(np.float64)
        c_pos = (s_tot - sigma) / float(n * m * (m - 1))
        sigma /= float(n * m)
        del sum_v

        sigma = 0.5 * (sigma + sigma.T)
        c_pos = 0.5 * (c_pos + c_pos.T)
        ev_s, U_s = np.linalg.eigh(sigma)
        floor = max(reg * float(ev_s[-1]), 1e-8)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(ev_s, floor))
        wh = (U_s * inv_sqrt) @ U_s.T
        K_mat = wh @ c_pos @ wh
        K_mat = 0.5 * (K_mat + K_mat.T)
        ev_k, U_k = np.linalg.eigh(K_mat)
        idx = np.argsort(ev_k)[::-1]
        ev_k = ev_k[idx]
        U_k = U_k[:, idx]
        proj = wh @ U_k[:, :latent_dim]
        egap = float(ev_k[latent_dim - 1] - ev_k[latent_dim]) if latent_dim < d else 0.0
        return mean, proj, egap

    # 5 independent caption views on train
    tr_views = []
    idf = None
    for c_i in range(5):
        rows = corpus.caption_index[tr_ids, c_i].astype(np.int64)
        rows = np.where(rows >= 0, rows, corpus.caption_index[tr_ids, 0])
        x_v, idf = csr_to_hashed_tfidf(rows, idf)
        tr_views.append(x_v)

    # Bad view: random contiguous half-spans of caption 0
    rng = np.random.default_rng(42)
    rows0 = corpus.caption_index[tr_ids, 0].astype(np.int64)
    bad_views = []
    for _ in range(2):
        mat = np.zeros((len(rows0), dim_bow), dtype=np.float32)
        starts = offsets[rows0]
        ends = offsets[rows0 + 1]
        for i in range(len(rows0)):
            toks = values[starts[i] : ends[i]]
            toks = toks[(toks != 0) & (toks != 101) & (toks != 102)]
            if toks.size >= 4:
                span = max(2, int(toks.size * rng.uniform(0.5, 0.9)))
                st = int(rng.integers(0, toks.size - span + 1))
                toks = toks[st : st + span]
            if toks.size:
                buckets = (toks * 2654435761) & (dim_bow - 1)
                np.add.at(mat[i], buckets, 1.0)
        mat = np.log1p(mat) * idf[None, :]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat /= np.where(norms > 1e-8, norms, 1.0)
        bad_views.append(mat)

    x_val, _ = csr_to_hashed_tfidf(corpus.caption_index[val_ids, 0].astype(np.int64), idf)
    x_te, _ = csr_to_hashed_tfidf(corpus.caption_index[te_ids, 0].astype(np.int64), idf)
    img_tr = corpus.dinov2[torch.from_numpy(tr_ids)].numpy().astype(np.float64)
    img_val = corpus.dinov2[torch.from_numpy(val_ids)].numpy().astype(np.float64)
    img_te = corpus.dinov2[torch.from_numpy(te_ids)].numpy().astype(np.float64)
    img_cal30 = np.concatenate([img_tr, img_val], axis=0)

    out: dict[str, Any] = {}
    for name, views_list, k_dim in [
        ("good_view_spectral_64d", tr_views, 64),
        ("good_view_spectral_128d", tr_views, 128),
        ("bad_view_spectral_128d", bad_views, 128),
        ("raw_tfidf_512d", None, 512),
    ]:
        t1 = time.time()
        if views_list is not None:
            mean, proj, egap_f = fit_multiview_spectral_exact_lowmem(views_list, latent_dim=k_dim, reg=1e-2)
            z_tr = (tr_views[0].astype(np.float64) - mean) @ proj
            z_val = (x_val.astype(np.float64) - mean) @ proj
            z_te = (x_te.astype(np.float64) - mean) @ proj
            egap = round(egap_f, 5)
        else:
            z_tr, z_val, z_te, egap = (
                tr_views[0].astype(np.float64),
                x_val.astype(np.float64),
                x_te.astype(np.float64),
                None,
            )
        z_cal30 = np.concatenate([z_tr, z_val], axis=0)
        mknn = float(mutual_knn(_l2_normalize(img_te), _l2_normalize(z_te), k=10))
        cka = float(unbiased_linear_cka(img_te, z_te))
        out[name] = {
            "elapsed_s": round(time.time() - t1, 2),
            "eigengap": egap,
            "mutual_10nn": round(mknn, 4),
            "unbiased_linear_cka": round(cka, 4),
            "val1k_l2": procrustes_eval(z_val, img_val, z_te, img_te, mode="l2"),
            "cal30k_l2": procrustes_eval(z_cal30, img_cal30, z_te, img_te, mode="l2"),
        }
    out["total_elapsed_s"] = round(time.time() - t0, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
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
        encode_all_5_captions,
        encode_images_caption0,
        load_corpus,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = load_corpus(args.data_dir)
    tr_ids = corpus.image_ids_by_split[SPLIT_TRAIN]
    val_ids = corpus.image_ids_by_split[SPLIT_VAL]
    te_ids = corpus.image_ids_by_split[SPLIT_TEST]
    cal30_ids = np.concatenate([tr_ids, val_ids])
    vt_ids = np.concatenate([val_ids, te_ids])

    img_val = corpus.dinov2[torch.from_numpy(val_ids)].numpy().astype(np.float64)
    img_te = corpus.dinov2[torch.from_numpy(te_ids)].numpy().astype(np.float64)
    img_cal30 = corpus.dinov2[torch.from_numpy(cal30_ids)].numpy().astype(np.float64)
    img_vt = corpus.dinov2[torch.from_numpy(vt_ids)].numpy().astype(np.float64)

    report: dict[str, Any] = {"checkpoints": {}, "closed_form_spectral_29k": {}}

    print("=== 1. Closed-form Zero-Torch Spectral JEPA on Full 29k Flickr30k ===", flush=True)
    spec = run_closed_form_spectral_29k(corpus)
    report["closed_form_spectral_29k"] = spec
    for k_name, v in spec.items():
        if isinstance(v, dict):
            print(
                f"  {k_name:24s} ({v['elapsed_s']}s) | m10NN={v['mutual_10nn']:.4f} CKA={v['unbiased_linear_cka']:.4f} "
                f"| val1k L2 R@1={v['val1k_l2']['r1']:.4f} FOS={v['val1k_l2']['foscttm']:.4f} "
                f"| cal30k L2 R@1={v['cal30k_l2']['r1']:.4f} R@5={v['cal30k_l2']['r5']:.4f} "
                f"cos={v['cal30k_l2']['mean_cosine']:.4f}",
                flush=True,
            )

    print("\n=== 2. Saved Checkpoints: L2 vs PCA-128 vs ZCA Procrustes + Exact Theorem 3 Check ===", flush=True)
    for ckpt in sorted(args.ckpt_dir.glob("ckpt_*.pt")):
        stem = ckpt.stem.replace("ckpt_", "")
        arm = stem.rsplit("_s", 1)[0]
        causal = arm == "next_token"
        model = TextEncoder(corpus.vocab_size, max_len=64, causal=causal, pad_id=corpus.pad_id).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        model.eval()

        ckpt_res: dict[str, Any] = {}
        for rep_name, use_proj in (("backbone_384", False), ("projector_512", True)):
            if causal and use_proj:
                continue
            txt_val = encode_images_caption0(corpus, model, val_ids, dev, max_len=64, use_projector=use_proj)
            txt_te = encode_images_caption0(corpus, model, te_ids, dev, max_len=64, use_projector=use_proj)
            txt_cal30 = encode_images_caption0(corpus, model, cal30_ids, dev, max_len=64, use_projector=use_proj)
            views5 = encode_all_5_captions(corpus, model, vt_ids, dev, max_len=64, use_projector=use_proj)

            from event_jepa_cube.platonic import mutual_knn, unbiased_linear_cka

            mknn_l2 = float(mutual_knn(_l2_normalize(img_te), _l2_normalize(txt_te), k=10))
            cka_raw = float(unbiased_linear_cka(img_te, txt_te))

            rep_out = {
                "mutual_10nn_l2": round(mknn_l2, 4),
                "unbiased_cka_raw": round(cka_raw, 4),
                "val1k_l2": procrustes_eval(txt_val, img_val, txt_te, img_te, mode="l2"),
                "val1k_pca128": procrustes_eval(txt_val, img_val, txt_te, img_te, mode="pca_l2", pca_dim=128),
                "val1k_zca": procrustes_eval(txt_val, img_val, txt_te, img_te, mode="zca"),
                "cal30k_l2": procrustes_eval(txt_cal30, img_cal30, txt_te, img_te, mode="l2"),
                "cal30k_pca128": procrustes_eval(txt_cal30, img_cal30, txt_te, img_te, mode="pca_l2", pca_dim=128),
                "cal30k_zca": procrustes_eval(txt_cal30, img_cal30, txt_te, img_te, mode="zca"),
                "theorem3_k32_exact": theorem3_exact_check(views5, img_vt, k=32),
            }
            ckpt_res[rep_name] = rep_out
            t3 = rep_out["theorem3_k32_exact"]
            r1_l2 = rep_out["val1k_l2"]["r1"]
            r1_p = rep_out["val1k_pca128"]["r1"]
            r1_z = rep_out["val1k_zca"]["r1"]
            c30 = rep_out["cal30k_l2"]
            print(
                f"  {stem:22s} {rep_name:13s} | m10NN(L2)={mknn_l2:.4f} CKA={cka_raw:.4f} "
                f"| val1k L2/PCA128/ZCA R@1={r1_l2:.3f}/{r1_p:.3f}/{r1_z:.3f} "
                f"| cal30k L2 R@1={c30['r1']:.3f} R@5={c30['r5']:.3f} cos={c30['mean_cosine']:.3f} "
                f"| Thm3: rho={t3['rho']:.3f} err={t3['measured_whitened_error']:.1f}>="
                f"{t3['theorem3_lower_bound']:.1f} ({t3['inequality_holds']})",
                flush=True,
            )
        report["checkpoints"][stem] = ckpt_res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
