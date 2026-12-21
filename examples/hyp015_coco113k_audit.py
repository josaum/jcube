"""HYP-015 MS-COCO 113k Scale-Up Deep Audit & Pure-Rust Capacity-Inversion Test.

Evaluates the three MS-COCO Karpathy 113k (113,287 train / 5,000 val / 5,000 test)
GPU teachers (good_view_notrim, bad_view, next_token) alongside their distilled
pure-Rust static codecs (B1 token table & B3 uni+bi+1L-GELU) on:
  1. In-distribution MS-COCO 5,000-way and standardized 1,000-way centered-L2 Procrustes
     (val5k -> test5k and cal118k -> test5k), plus jc.compute_isometry_ratio (Q vs. LinA).
  2. Exact Theorem 3 scene-explained fraction rho_32 across 10,000 x 5 val+test captions.
  3. Reverse Zero-Shot OOD Transfer (rotation Q fitted STRICTLY on MS-COCO 118k pairs,
     scored zero-shot on held-out Flickr30k 1,000 test images: Q vs. unconstrained LinA).

Directly tests Lean 4 Proposition 1 (capacity_inversion_iff: rho' > rho <-> beta < alpha)
at 4x training scale.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-dir", type=Path, required=True)
    ap.add_argument("--flickr-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="coco113k_drop01")
    ap.add_argument("--seed", type=int, default=42)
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
    from hyp015_reviewer_controls import fit_and_eval_ood

    from event_jepa_cube.platonic import compute_isometry_ratio, mutual_knn, unbiased_linear_cka

    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coco = load_corpus(args.coco_dir)
    flickr = load_corpus(args.flickr_dir)

    tr_ids = coco.image_ids_by_split[SPLIT_TRAIN]
    val_ids = coco.image_ids_by_split[SPLIT_VAL]
    te_ids = coco.image_ids_by_split[SPLIT_TEST]
    cal_ids = np.concatenate([tr_ids, val_ids])
    vt_ids = np.concatenate([val_ids, te_ids])

    img_val = coco.dinov2[torch.from_numpy(val_ids)].numpy().astype(np.float64)
    img_te = coco.dinov2[torch.from_numpy(te_ids)].numpy().astype(np.float64)
    img_cal = coco.dinov2[torch.from_numpy(cal_ids)].numpy().astype(np.float64)
    img_vt = coco.dinov2[torch.from_numpy(vt_ids)].numpy().astype(np.float64)

    fl_te_ids = flickr.image_ids_by_split[SPLIT_TEST]
    fl_img_te = flickr.dinov2[torch.from_numpy(fl_te_ids)].numpy().astype(np.float64)

    offsets = np.asarray(coco.tokens.offsets, dtype=np.int64)
    values = np.asarray(coco.tokens.values, dtype=np.int64)
    fl_offsets = np.asarray(flickr.tokens.offsets, dtype=np.int64)
    fl_values = np.asarray(flickr.tokens.values, dtype=np.int64)

    # Build sparse BoW matrices ONCE for MS-COCO (566k train captions, val, test, 5x vt, Flickr test 1k)
    all5_tr_rows = []
    for c_i in range(5):
        rc = coco.caption_index[tr_ids, c_i].astype(np.int64)
        all5_tr_rows.append(np.where(rc >= 0, rc, coco.caption_index[tr_ids, 0]))
    rows_all5 = np.concatenate(all5_tr_rows, axis=0)
    tr_rows0 = all5_tr_rows[0]
    val_rows0 = coco.caption_index[val_ids, 0].astype(np.int64)
    te_rows0 = coco.caption_index[te_ids, 0].astype(np.int64)
    vt_rows_all5 = [
        np.where(
            coco.caption_index[vt_ids, c_i] >= 0, coco.caption_index[vt_ids, c_i], coco.caption_index[vt_ids, 0]
        ).astype(np.int64)
        for c_i in range(5)
    ]
    fl_te_rows0 = flickr.caption_index[fl_te_ids, 0].astype(np.int64)

    print("[COCO-113k Audit] Building sparse Hellinger unigram & uni+bi matrices (566k train caps)...", flush=True)
    t0 = time.time()
    bi_buckets = 65536
    X_all_u, idf_u = build_sparse_bow(
        offsets, values, rows_all5, vocab_size=coco.vocab_size, bigram_buckets=0, hellinger=True
    )
    X_tr0_u, _ = build_sparse_bow(
        offsets, values, tr_rows0, vocab_size=coco.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_val_u, _ = build_sparse_bow(
        offsets, values, val_rows0, vocab_size=coco.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_te_u, _ = build_sparse_bow(
        offsets, values, te_rows0, vocab_size=coco.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )
    X_vt5_u = [
        build_sparse_bow(offsets, values, r, vocab_size=coco.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True)[0]
        for r in vt_rows_all5
    ]
    X_fl_u, _ = build_sparse_bow(
        fl_offsets, fl_values, fl_te_rows0, vocab_size=coco.vocab_size, bigram_buckets=0, idf=idf_u, hellinger=True
    )

    X_all_b, idf_b = build_sparse_bow(
        offsets, values, rows_all5, vocab_size=coco.vocab_size, bigram_buckets=bi_buckets, hellinger=True
    )
    X_tr0_b, _ = build_sparse_bow(
        offsets, values, tr_rows0, vocab_size=coco.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
    )
    X_val_b, _ = build_sparse_bow(
        offsets, values, val_rows0, vocab_size=coco.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
    )
    X_te_b, _ = build_sparse_bow(
        offsets, values, te_rows0, vocab_size=coco.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
    )
    X_vt5_b = [
        build_sparse_bow(
            offsets, values, r, vocab_size=coco.vocab_size, bigram_buckets=bi_buckets, idf=idf_b, hellinger=True
        )[0]
        for r in vt_rows_all5
    ]
    X_fl_b, _ = build_sparse_bow(
        fl_offsets,
        fl_values,
        fl_te_rows0,
        vocab_size=coco.vocab_size,
        bigram_buckets=bi_buckets,
        idf=idf_b,
        hellinger=True,
    )
    print(f"[COCO-113k Audit] Built sparse matrices in {time.time() - t0:.1f}s", flush=True)

    rng_nl = np.random.default_rng(7)
    W1 = rng_nl.normal(0.0, 1.0 / np.sqrt(384.0), size=(384, 768)).astype(np.float32)
    b1 = rng_nl.uniform(-0.5, 0.5, size=(1, 768)).astype(np.float32)

    def feat_nl(z: np.ndarray) -> np.ndarray:
        h = z @ W1 + b1
        h = h * (0.5 * (1.0 + np.tanh(0.7978846 * (h + 0.044715 * h * h * h))))
        return np.concatenate([z, h], axis=1)

    report: dict[str, Any] = {
        "dataset": "MS-COCO Karpathy 113k (113,287 train / 5,000 val / 5,000 test)",
        "ood_dataset": "Flickr30k Karpathy test (1,000 unseen images)",
        "arms": {},
    }

    for arm in ("good_view_notrim", "bad_view", "next_token"):
        ckpt = args.ckpt_dir / f"ckpt_{arm}_{args.tag}_s{args.seed}.pt"
        if not ckpt.exists():
            print(f"[SKIP] missing {ckpt}", flush=True)
            continue
        causal = arm == "next_token"
        print(f"\n================ MS-COCO 113k: {arm} ================", flush=True)
        model = TextEncoder(coco.vocab_size, max_len=64, causal=causal, pad_id=coco.pad_id).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        model.eval()

        z_tr0 = encode_images_caption0(coco, model, tr_ids, dev, max_len=64, use_projector=False)
        z_val = encode_images_caption0(coco, model, val_ids, dev, max_len=64, use_projector=False)
        z_te = encode_images_caption0(coco, model, te_ids, dev, max_len=64, use_projector=False)
        z_vt5 = encode_all_5_captions(coco, model, vt_ids, dev, max_len=64, use_projector=False)
        z_fl = encode_images_caption0(flickr, model, fl_te_ids, dev, max_len=64, use_projector=False)

        # Encode all 566,435 train captions as distillation targets
        y_all5_list = [z_tr0.astype(np.float32)]
        for c_i in range(1, 5):
            rc = all5_tr_rows[c_i]
            chunks = []
            with torch.no_grad():
                for s in range(0, len(rc), 512):
                    ch = rc[s : s + 512]
                    ids_np, lens_np = coco.tokens.slice_padded(ch, max_len=64, pad_value=coco.pad_id, tail=False)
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

        # Distill B1 & B3 on 566k COCO captions
        W_u = sparse_ridge_distill(X_all_u, Y_all5, lam=2.0, maxiter=25)
        b1_tr = (X_tr0_u @ W_u).astype(np.float64)
        b1_val = (X_val_u @ W_u).astype(np.float64)
        b1_te = (X_te_u @ W_u).astype(np.float64)
        b1_vt5 = np.stack([(x @ W_u).astype(np.float64) for x in X_vt5_u], axis=0)
        b1_fl = (X_fl_u @ W_u).astype(np.float64)

        W_b = sparse_ridge_distill(X_all_b, Y_all5, lam=2.0, maxiter=25)
        # Solve W2 via streaming Gram accumulation to stay lightweight on 566k x 1152
        d_feat = 384 + 768
        gram = np.zeros((d_feat, d_feat), dtype=np.float64)
        rhs = np.zeros((d_feat, 384), dtype=np.float64)
        for s in range(0, X_all_b.shape[0], 32768):
            e = min(s + 32768, X_all_b.shape[0])
            z_ch = (X_all_b[s:e] @ W_b).astype(np.float32)
            f_ch = feat_nl(z_ch).astype(np.float64)
            gram += f_ch.T @ f_ch
            rhs += f_ch.T @ Y_all5[s:e].astype(np.float64)
        W2 = np.linalg.solve(gram + 50.0 * np.eye(d_feat), rhs).astype(np.float32)

        b3_tr = (feat_nl((X_tr0_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)
        b3_val = (feat_nl((X_val_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)
        b3_te = (feat_nl((X_te_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)
        b3_vt5 = np.stack([(feat_nl((x @ W_b).astype(np.float32)) @ W2).astype(np.float64) for x in X_vt5_b], axis=0)
        b3_fl = (feat_nl((X_fl_b @ W_b).astype(np.float32)) @ W2).astype(np.float64)

        arm_out: dict[str, Any] = {}
        for variant, (vtr, vval, vte, vvt5, vfl) in [
            ("gpu_teacher", (z_tr0, z_val, z_te, z_vt5, z_fl)),
            ("rust_B1_static_tok", (b1_tr, b1_val, b1_te, b1_vt5, b1_fl)),
            ("rust_B3_unibi_1lgelu", (b3_tr, b3_val, b3_te, b3_vt5, b3_fl)),
        ]:
            vcal = np.concatenate([vtr, vval], axis=0)
            m10_5k = float(mutual_knn(_l2(img_te), _l2(vte), k=10))
            m10_1k = float(mutual_knn(_l2(img_te[:1000]), _l2(vte[:1000]), k=10))
            cka_1k = float(unbiased_linear_cka(img_te[:1000], vte[:1000]))
            v5_l2 = procrustes_eval(vval, img_val, vte, img_te, mode="l2")
            c118_l2 = procrustes_eval(vcal, img_cal, vte, img_te, mode="l2")
            c118_1k = procrustes_eval(vcal, img_cal, vte[:1000], img_te[:1000], mode="l2")
            iso_5k = compute_isometry_ratio(vcal, img_cal, vte, img_te, ridge_reg=10.0)
            t3 = theorem3_exact_check(vvt5, img_vt, k=32)
            fl_ood = fit_and_eval_ood(vcal, img_cal, vfl, fl_img_te, sub_n=1000)

            arm_out[variant] = {
                "coco_dinov2": {
                    "m10NN_5k": round(m10_5k, 4),
                    "m10NN_1k": round(m10_1k, 4),
                    "CKA_1k": round(cka_1k, 4),
                    "val5k_l2": v5_l2,
                    "cal118k_l2_5k": c118_l2,
                    "cal118k_l2_1k": c118_1k,
                    "isometry_5k": iso_5k,
                    "theorem3_k32": t3,
                },
                "flickr30k_ood_zero_shot": fl_ood,
            }
            print(
                f"  {variant:21s} | COCO-5k: m10NN={m10_5k:.4f} (1k:{m10_1k:.4f}) CKA={cka_1k:.4f} "
                f"cal118k R@1={c118_l2['r1']:.3f} (1k:{c118_1k['r1']:.3f}) FOS={c118_l2['foscttm']:.4f} "
                f"| Iso Q/A={iso_5k['isometry_ratio_r1']:.2f} "
                f"| Thm3 rho={t3['rho']:.3f} "
                f"| OOD-Flickr(1k): Q={fl_ood['ortho_Q_1k']['r1']:.3f}/FOS={fl_ood['ortho_Q_1k']['foscttm']:.4f} "
                f"LinA={fl_ood['linear_A_1k']['r1']:.3f}",
                flush=True,
            )
        report["arms"][arm] = arm_out
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nDONE! wrote {args.out} in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
