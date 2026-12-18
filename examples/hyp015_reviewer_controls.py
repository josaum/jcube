"""HYP-015 Reviewer Controls:
1. Theorem 3 rho_32 mechanism proof on GPU teachers vs. distilled pure-Rust codecs
   across ALL 4 arms (good_view_notrim, good_view, bad_view, next_token) — rules out
   Ridge artifacts and directly tests the syntactic-nuisance-filtering hypothesis.
2. Zero-shot OOD MS-COCO Karpathy 5,000-image test (rotation Q fitted STRICTLY on
   Flickr30k pairs, zero COCO training/calibration), plus orthogonal Q vs. unconstrained
   linear Ridge map A (paper Table 10).
3. Second independent vision architecture control: supervised ImageNet ConvNeXt-Base
   (pure CNN, non-ViT, non-SSL) on Flickr30k val+test.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_and_eval_ood(
    text_cal_flickr: np.ndarray,
    img_cal_flickr: np.ndarray,
    text_ood: np.ndarray,
    img_ood: np.ndarray,
    *,
    sub_n: int = 1000,
) -> dict[str, Any]:
    """Fit orthogonal Q (and unconstrained Ridge A) STRICTLY on Flickr, score OOD on COCO."""
    from event_jepa_cube.platonic import fit_orthogonal_procrustes, foscttm, mutual_knn, unbiased_linear_cka

    mi = img_cal_flickr.mean(axis=0, keepdims=True)
    mt = text_cal_flickr.mean(axis=0, keepdims=True)
    zi_cal = _l2(img_cal_flickr - mi)
    zt_cal = _l2(text_cal_flickr - mt)
    zi_ood = _l2(img_ood - mi)
    zt_ood = _l2(text_ood - mt)

    # 1. Single orthogonal rotation Q (Theorem 1 / Table 10)
    align_q = fit_orthogonal_procrustes(zt_cal, zi_cal, center=True)
    zt_q = _l2(align_q.map_source(zt_ood))

    # 2. Unconstrained linear Ridge map A fitted on identical Flickr pairs (Table 10 ablation)
    ztc = zt_cal - zt_cal.mean(axis=0, keepdims=True)
    zic = zi_cal - zi_cal.mean(axis=0, keepdims=True)
    reg_mat = (ztc.T @ ztc) + 10.0 * np.eye(ztc.shape[1], dtype=np.float64)
    a_map = np.linalg.solve(reg_mat, ztc.T @ zic)
    zt_a = _l2((zt_ood - zt_cal.mean(axis=0, keepdims=True)) @ a_map + zi_cal.mean(axis=0, keepdims=True))

    def score_pair(ui: np.ndarray, ut: np.ndarray) -> dict[str, float]:
        cos = float(np.mean(np.sum(ui * ut, axis=1)))
        sim = ui @ ut.T
        ranks = np.argsort(-sim, axis=1)
        n = len(ui)
        r1 = float(np.mean([1.0 if ranks[i, 0] == i else 0.0 for i in range(n)]))
        r5 = float(np.mean([1.0 if i in ranks[i, :5] else 0.0 for i in range(n)]))
        r10 = float(np.mean([1.0 if i in ranks[i, :10] else 0.0 for i in range(n)]))
        fos = float(foscttm(ui, ut))
        return {
            "r1": round(r1, 4),
            "r5": round(r5, 4),
            "r10": round(r10, 4),
            "foscttm": round(fos, 4),
            "cos": round(cos, 4),
        }

    # Full 5,000-way retrieval + standardized first-1,000 retrieval (matches Flickr 1k chance)
    res_q_5k = score_pair(zi_ood, zt_q)
    res_a_5k = score_pair(zi_ood, zt_a)
    res_q_1k = score_pair(zi_ood[:sub_n], zt_q[:sub_n])
    res_a_1k = score_pair(zi_ood[:sub_n], zt_a[:sub_n])

    m10_1k = float(mutual_knn(zi_ood[:sub_n], zt_ood[:sub_n], k=10))
    cka_1k = float(unbiased_linear_cka(img_ood[:sub_n], text_ood[:sub_n]))
    return {
        "n_ood": len(img_ood),
        "m10NN_1k": round(m10_1k, 4),
        "CKA_1k": round(cka_1k, 4),
        "ortho_Q_5k": res_q_5k,
        "linear_A_5k": res_a_5k,
        "ortho_Q_1k": res_q_1k,
        "linear_A_1k": res_a_1k,
    }


def stage_coco_5k(cache_dir: Path, device: torch.device) -> tuple[np.ndarray, list[list[int]], list[str]]:
    """Load/cache frozen DINOv2 ViT-B/14 embeddings & BERT tokens for MS-COCO Karpathy 5k test."""
    from datasets import load_dataset
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    import event_jepa_cube as jc

    cache_path = cache_dir / "coco_karpathy_test5k_dinov2.arrow"
    tok_cache = cache_dir / "coco_karpathy_test5k_tokens.json"

    if cache_path.exists() and tok_cache.exists():
        tbl = jc.read_arrow_ipc_mmap(cache_path)
        dinov2 = jc.fixed_size_list_to_numpy(tbl.column("dinov2")).astype(np.float64)
        meta = json.loads(tok_cache.read_text())
        return dinov2, meta["tok_ids"], meta["caps0"]

    print("[COCO] Staging 5,000 MS-COCO Karpathy test images with frozen DINOv2...", flush=True)
    ds = load_dataset("Multimodal-Fatima/COCO_captions_test", split="test")
    tok = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)
    caps0 = [str(row["sentences_raw"][0]).strip() for row in ds]
    tok_ids = tok(caps0, add_special_tokens=True, truncation=True, max_length=64, padding=False)["input_ids"]

    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    dim = int(model.config.hidden_size)
    n = len(ds)
    out = np.empty((n, dim), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, 128):
            e = min(s + 128, n)
            imgs = [im.convert("RGB") for im in ds.select(range(s, e))["image"]]
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            out[s:e] = model(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    print(f"[COCO] Embedded {n} images in {time.time() - t0:.1f}s", flush=True)

    jc.write_arrow_ipc(pa.table({"dinov2": jc.numpy_to_fixed_size_list(out)}), cache_path)
    tok_cache.write_text(json.dumps({"tok_ids": tok_ids, "caps0": caps0}))
    return out.astype(np.float64), tok_ids, caps0


def stage_flickr_convnext(cache_dir: Path, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Extract supervised ImageNet ConvNeXt-Base (pure CNN) on Flickr30k val (1,014) + test (1,000)."""
    import timm
    from datasets import load_dataset
    from timm.data import create_transform, resolve_model_data_config

    import event_jepa_cube as jc

    val_p = cache_dir / "flickr_val_convnext.arrow"
    te_p = cache_dir / "flickr_test_convnext.arrow"
    if val_p.exists() and te_p.exists():
        v = jc.fixed_size_list_to_numpy(jc.read_arrow_ipc_mmap(val_p).column("feat")).astype(np.float64)
        t = jc.fixed_size_list_to_numpy(jc.read_arrow_ipc_mmap(te_p).column("feat")).astype(np.float64)
        return v, t

    print("[ConvNeXt] Extracting supervised ConvNeXt-Base on Flickr30k val+test (2,014 images)...", flush=True)
    model = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0).to(device).eval()
    cfg = resolve_model_data_config(model)
    tf = create_transform(**cfg, is_training=False)

    def embed_split(split_name: str, out_path: Path, net: Any = model) -> np.ndarray:
        ds = load_dataset("umaru97/flickr30k_train_val_test", split=split_name)
        feats: list[np.ndarray] = []
        with torch.inference_mode():
            for s in range(0, len(ds), 128):
                e = min(s + 128, len(ds))
                batch = torch.stack([tf(im.convert("RGB")) for im in ds.select(range(s, e))["image"]]).to(device)
                feats.append(net(batch).float().cpu().numpy())
        mat = np.concatenate(feats, axis=0).astype(np.float32)
        jc.write_arrow_ipc(pa.table({"feat": jc.numpy_to_fixed_size_list(mat)}), out_path)
        return mat.astype(np.float64)

    v = embed_split("val", val_p)
    t = embed_split("test", te_p)
    del model
    torch.cuda.empty_cache()
    return v, t


@torch.no_grad()
def encode_token_lists_gpu(model: Any, tok_lists: list[list[int]], device: torch.device, pad_id: int = 0) -> np.ndarray:
    """Encode arbitrary ragged token id lists with a GPU TextEncoder."""
    model.eval()
    out: list[np.ndarray] = []
    for s in range(0, len(tok_lists), 256):
        ch = tok_lists[s : s + 256]
        bmax = max(8, min(64, max(len(r) for r in ch)))
        ids = np.full((len(ch), bmax), pad_id, dtype=np.int64)
        lens = np.zeros(len(ch), dtype=np.int64)
        for i, r in enumerate(ch):
            k = min(len(r), bmax)
            ids[i, :k] = r[:k]
            lens[i] = k
        ids_t = torch.from_numpy(ids).to(device)
        valid_t = torch.arange(bmax, device=device).unsqueeze(0) < torch.from_numpy(lens).to(device).unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            emb = model.embed(ids_t, valid_t, use_projector=False)
        out.append(emb.float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "examples"))
    from hyp015_cpu_rust_transfer import build_sparse_bow, sparse_ridge_distill
    from hyp015_deep_audit import procrustes_eval, theorem3_exact_check
    from hyp015_platonic_jepa import (
        SPLIT_TEST,
        SPLIT_TRAIN,
        SPLIT_VAL,
        TextEncoder,
        encode_all_5_captions,
        encode_images_caption0,
        load_corpus,
    )

    from event_jepa_cube.platonic import mutual_knn, unbiased_linear_cka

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

    # Stage OOD COCO 5k + ConvNeXt-Base Flickr val/test
    coco_img, coco_toks, _ = stage_coco_5k(args.data_dir, dev)
    cnx_val, cnx_te = stage_flickr_convnext(args.data_dir, dev)

    offsets = np.asarray(corpus.tokens.offsets, dtype=np.int64)
    values = np.asarray(corpus.tokens.values, dtype=np.int64)

    # Build sparse matrices ONCE for all 4 arms (145k train captions, val, test, 5x vt captions, COCO 5k)
    all5_tr_rows = []
    for c_i in range(5):
        rc = corpus.caption_index[tr_ids, c_i].astype(np.int64)
        all5_tr_rows.append(np.where(rc >= 0, rc, corpus.caption_index[tr_ids, 0]))
    rows_all5 = np.concatenate(all5_tr_rows, axis=0)
    tr_rows0 = all5_tr_rows[0]
    val_rows0 = corpus.caption_index[val_ids, 0].astype(np.int64)
    te_rows0 = corpus.caption_index[te_ids, 0].astype(np.int64)
    vt_rows_all5 = []
    for c_i in range(5):
        rc = corpus.caption_index[vt_ids, c_i].astype(np.int64)
        vt_rows_all5.append(np.where(rc >= 0, rc, corpus.caption_index[vt_ids, 0]))

    # Pack COCO token lists into a synthetic CSR for build_sparse_bow
    coco_offs = np.zeros(len(coco_toks) + 1, dtype=np.int64)
    for i, r in enumerate(coco_toks):
        coco_offs[i + 1] = coco_offs[i] + len(r)
    coco_vals = np.array([t for r in coco_toks for t in r], dtype=np.int64)
    coco_row_ids = np.arange(len(coco_toks), dtype=np.int64)

    bi_buckets = 65536
    X_all_u, idf_u = build_sparse_bow(
        offsets, values, rows_all5, vocab_size=corpus.vocab_size, bigram_buckets=0, hellinger=True
    )
    X_tr0_u, _ = build_sparse_bow(
        offsets, values, tr_rows0, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_val_u, _ = build_sparse_bow(
        offsets, values, val_rows0, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_te_u, _ = build_sparse_bow(
        offsets, values, te_rows0, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_vt5_u = [
        build_sparse_bow(offsets, values, r, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True)[
            0
        ]
        for r in vt_rows_all5
    ]
    X_coco_u, _ = build_sparse_bow(
        coco_offs, coco_vals, coco_row_ids, vocab_size=corpus.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )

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
    X_vt5_b = [
        build_sparse_bow(
            offsets, values, r, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
        )[0]
        for r in vt_rows_all5
    ]
    X_coco_b, _ = build_sparse_bow(
        coco_offs,
        coco_vals,
        coco_row_ids,
        vocab_size=corpus.vocab_size,
        bigram_buckets=bi_buckets,
        idf=idf_b,
        hellinger=True,
    )

    rng_nl = np.random.default_rng(7)
    W1 = rng_nl.normal(0.0, 1.0 / np.sqrt(384.0), size=(384, 768)).astype(np.float32)
    b1 = rng_nl.uniform(-0.5, 0.5, size=(1, 768)).astype(np.float32)

    def feat_nl(z: np.ndarray) -> np.ndarray:
        h = z @ W1 + b1
        h = h * (0.5 * (1.0 + np.tanh(0.7978846 * (h + 0.044715 * h * h * h))))
        return np.concatenate([z, h], axis=1)

    report: dict[str, Any] = {"arms": {}}
    arms_to_audit = ["good_view_notrim_s42", "good_view_s42", "bad_view_s42", "next_token_s42"]

    for stem in arms_to_audit:
        ckpt = args.ckpt_dir / f"ckpt_{stem}.pt"
        if not ckpt.exists():
            continue
        causal = stem.startswith("next_token")
        print(f"\n================ {stem} ================", flush=True)
        model = TextEncoder(corpus.vocab_size, max_len=64, causal=causal, pad_id=corpus.pad_id).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        model.eval()

        # Encode Flickr train (all 5 captions), val, test, vt5, and COCO 5k with GPU teacher
        z_tr0 = encode_images_caption0(corpus, model, tr_ids, dev, max_len=64, use_projector=False)
        z_val = encode_images_caption0(corpus, model, val_ids, dev, max_len=64, use_projector=False)
        z_te = encode_images_caption0(corpus, model, te_ids, dev, max_len=64, use_projector=False)
        z_vt5 = encode_all_5_captions(corpus, model, vt_ids, dev, max_len=64, use_projector=False)
        z_coco = encode_token_lists_gpu(model, coco_toks, dev, pad_id=corpus.pad_id)

        y_all5_list = [z_tr0.astype(np.float32)]
        for c_i in range(1, 5):
            rc = all5_tr_rows[c_i]
            chunks = []
            with torch.no_grad():
                for s in range(0, len(rc), 512):
                    ch = rc[s : s + 512]
                    ids_np, lens_np = corpus.tokens.slice_padded(ch, max_len=64, pad_value=corpus.pad_id, tail=False)
                    bmax = max(8, min(64, int(lens_np.max())))
                    ids_t = torch.from_numpy(np.ascontiguousarray(ids_np[:, :bmax])).long().to(dev)
                    valid_t = torch.arange(bmax, device=dev).unsqueeze(0) < torch.from_numpy(
                        np.ascontiguousarray(lens_np)
                    ).long().to(dev).unsqueeze(1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        emb = model.embed(ids_t, valid_t, use_projector=False)
                    chunks.append(emb.float().cpu().numpy())
            y_all5_list.append(np.concatenate(chunks, axis=0).astype(np.float32))
        Y_all5 = np.concatenate(y_all5_list, axis=0)
        del model
        torch.cuda.empty_cache()

        # Distill B1 (static token table) and B3 (Uni+Bi + 1L-GELU)
        W_u = sparse_ridge_distill(X_all_u, Y_all5, lam=2.0, maxiter=25)
        b1_tr = (X_tr0_u @ W_u).astype(np.float64)
        b1_val = (X_val_u @ W_u).astype(np.float64)
        b1_te = (X_te_u @ W_u).astype(np.float64)
        b1_vt5 = np.stack([(x @ W_u).astype(np.float64) for x in X_vt5_u], axis=0)
        b1_coco = (X_coco_u @ W_u).astype(np.float64)

        W_b = sparse_ridge_distill(X_all_b, Y_all5, lam=2.0, maxiter=25)
        z_all_lin = (X_all_b @ W_b).astype(np.float32)
        F_all = feat_nl(z_all_lin)
        W2 = np.linalg.solve(
            (F_all.T @ F_all).astype(np.float64) + 50.0 * np.eye(F_all.shape[1]), (F_all.T @ Y_all5).astype(np.float64)
        ).astype(np.float32)
        del F_all, z_all_lin

        b3_tr = (feat_nl((X_tr0_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)
        b3_val = (feat_nl((X_val_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)
        b3_te = (feat_nl((X_te_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)
        b3_vt5 = np.stack([(feat_nl((x @ W_b).astype(np.float32)) @ W2).astype(np.float64) for x in X_vt5_b], axis=0)
        b3_coco = (feat_nl((X_coco_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)

        arm_out: dict[str, Any] = {}
        for variant, (vtr, vval, vte, vvt5, vcoco) in [
            ("gpu_teacher", (z_tr0, z_val, z_te, z_vt5, z_coco)),
            ("rust_B1_static_tok", (b1_tr, b1_val, b1_te, b1_vt5, b1_coco)),
            ("rust_B3_unibi_1lgelu", (b3_tr, b3_val, b3_te, b3_vt5, b3_coco)),
        ]:
            vcal30 = np.concatenate([vtr, vval], axis=0)
            m10 = float(mutual_knn(_l2(img_te), _l2(vte), k=10))
            cka = float(unbiased_linear_cka(img_te, vte))
            f_v1 = procrustes_eval(vval, img_val, vte, img_te, mode="l2")
            f_c30 = procrustes_eval(vcal30, img_cal30, vte, img_te, mode="l2")
            t3 = theorem3_exact_check(vvt5, img_vt, k=32)
            # Second vision architecture: ConvNeXt-Base CNN (Flickr val->test)
            cnx_m10 = float(mutual_knn(_l2(cnx_te), _l2(vte), k=10))
            cnx_v1 = procrustes_eval(vval, cnx_val, vte, cnx_te, mode="l2")
            # Zero-shot OOD MS-COCO 5k (Flickr-only Q vs unconstrained linear A!)
            coco_ood = fit_and_eval_ood(vcal30, img_cal30, vcoco, coco_img, sub_n=1000)

            arm_out[variant] = {
                "flickr_dinov2": {
                    "m10NN": round(m10, 4),
                    "CKA": round(cka, 4),
                    "val1k_l2": f_v1,
                    "cal30k_l2": f_c30,
                    "theorem3_k32": t3,
                },
                "flickr_convnext_cnn": {
                    "m10NN": round(cnx_m10, 4),
                    "val1k_l2": cnx_v1,
                },
                "coco_ood_zero_shot": coco_ood,
            }
            print(
                f"  {variant:21s} | Flickr: m10NN={m10:.4f} val1k={f_v1['r1']:.3f} "
                f"cal30k={f_c30['r1']:.3f} FOS={f_c30['foscttm']:.4f} "
                f"| Thm3: rho={t3['rho']:.3f} err={t3['measured_whitened_error']:.1f}"
                f">={t3['theorem3_lower_bound']:.1f} "
                f"| ConvNeXt(CNN): m10NN={cnx_m10:.4f} R@1={cnx_v1['r1']:.3f} "
                f"| COCO-OOD(5k): Q_R@1={coco_ood['ortho_Q_5k']['r1']:.3f}/FOS={coco_ood['ortho_Q_5k']['foscttm']:.4f} "
                f"vs LinA_R@1={coco_ood['linear_A_5k']['r1']:.3f}/FOS={coco_ood['linear_A_5k']['foscttm']:.4f} "
                f"(1k Q_R@1={coco_ood['ortho_Q_1k']['r1']:.3f})",
                flush=True,
            )
        report["arms"][stem] = arm_out
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))

    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
