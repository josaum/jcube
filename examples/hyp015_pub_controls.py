"""HYP-015 Publication Controls (#1 Pretrained LM calibration, #2 Lexical TF-IDF+SVD baselines, #3 Pair-Free GW sweep).

Reuses the exact splits, cached Flickr30k/ConvNeXt/MS-COCO-5k Arrow embeddings, and
evaluation protocols from hyp015_platonic_jepa.py & hyp015_reviewer_controls.py.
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


def _decode_rows(offsets: np.ndarray, values: np.ndarray, row_ids: np.ndarray, tok: Any) -> list[str]:
    seqs = [values[offsets[int(r)] : offsets[int(r) + 1]].tolist() for r in row_ids]
    return tok.batch_decode(seqs, skip_special_tokens=True)


@torch.inference_mode()
def encode_hf_lm(
    model_name: str,
    texts: list[str],
    device: torch.device,
    *,
    pooling: str = "mean",
    batch_size: int = 256,
    max_length: int = 64,
) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    chunks: list[np.ndarray] = []
    for s in range(0, len(texts), batch_size):
        batch = texts[s : s + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hs = model(**enc).last_hidden_state  # (B, L, D)
        mask = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
        if pooling == "mean":
            emb = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        elif pooling == "cls":
            emb = hs[:, 0]
        elif pooling == "last":
            idx = (enc["attention_mask"].sum(dim=1) - 1).clamp(min=0)
            emb = hs[torch.arange(hs.size(0), device=device), idx]
        else:
            raise ValueError(f"unknown pooling {pooling}")
        chunks.append(emb.float().cpu().numpy())

    del model
    torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0).astype(np.float64)


def eval_full_suite(
    name: str,
    vtr: np.ndarray,
    vval: np.ndarray,
    vte: np.ndarray,
    vvt5: np.ndarray,
    vcoco: np.ndarray,
    img_val: np.ndarray,
    img_te: np.ndarray,
    img_cal30: np.ndarray,
    img_vt: np.ndarray,
    cnx_val: np.ndarray,
    cnx_te: np.ndarray,
    coco_img: np.ndarray,
) -> dict[str, Any]:
    from hyp015_deep_audit import procrustes_eval, theorem3_exact_check
    from hyp015_reviewer_controls import fit_and_eval_ood

    from event_jepa_cube.platonic import mutual_knn, unbiased_linear_cka

    vcal30 = np.concatenate([vtr, vval], axis=0)
    m10 = float(mutual_knn(_l2(img_te), _l2(vte), k=10))
    cka = float(unbiased_linear_cka(img_te, vte))
    f_v1_l2 = procrustes_eval(vval, img_val, vte, img_te, mode="l2")
    f_c30_l2 = procrustes_eval(vcal30, img_cal30, vte, img_te, mode="l2")
    f_v1_zca = procrustes_eval(vval, img_val, vte, img_te, mode="zca")
    f_c30_zca = procrustes_eval(vcal30, img_cal30, vte, img_te, mode="zca")
    t3 = theorem3_exact_check(vvt5, img_vt, k=32)

    cnx_m10 = float(mutual_knn(_l2(cnx_te), _l2(vte), k=10))
    cnx_v1 = procrustes_eval(vval, cnx_val, vte, cnx_te, mode="l2")
    coco_ood = fit_and_eval_ood(vcal30, img_cal30, vcoco, coco_img, sub_n=1000)

    print(
        f"  {name:24s} | Flickr: m10NN={m10:.4f} CKA={cka:.4f} "
        f"val1k_L2={f_v1_l2['r1']:.3f} cal30k_L2={f_c30_l2['r1']:.3f}/FOS={f_c30_l2['foscttm']:.4f} "
        f"val1k_ZCA={f_v1_zca['r1']:.3f} cal30k_ZCA={f_c30_zca['r1']:.3f} "
        f"| Thm3: rho={t3['rho']:.3f} err={t3['measured_whitened_error']:.1f}>={t3['theorem3_lower_bound']:.1f} "
        f"| ConvNeXt: m10NN={cnx_m10:.4f} R@1={cnx_v1['r1']:.3f} "
        f"| COCO-5k: Q={coco_ood['ortho_Q_5k']['r1']:.3f}/FOS={coco_ood['ortho_Q_5k']['foscttm']:.4f} "
        f"LinA={coco_ood['linear_A_5k']['r1']:.3f} (1k Q={coco_ood['ortho_Q_1k']['r1']:.3f})",
        flush=True,
    )
    return {
        "flickr_dinov2": {
            "m10NN": round(m10, 4),
            "CKA": round(cka, 4),
            "val1k_l2": f_v1_l2,
            "cal30k_l2": f_c30_l2,
            "val1k_zca": f_v1_zca,
            "cal30k_zca": f_c30_zca,
            "theorem3_k32": t3,
        },
        "flickr_convnext_cnn": {
            "m10NN": round(cnx_m10, 4),
            "val1k_l2": cnx_v1,
        },
        "coco_ood_zero_shot": coco_ood,
    }


def _rank1(ui: np.ndarray, ut: np.ndarray) -> float:
    sim = ui @ ut.T
    top1 = np.argmax(sim, axis=1)
    return float(np.mean(top1 == np.arange(len(ui))))


def run_gw_boundary_sweep(
    corpus: Any,
    ckpt_dir: Path,
    dev: torch.device,
) -> dict[str, Any]:
    from hyp015_platonic_jepa import (
        SPLIT_TEST,
        SPLIT_VAL,
        TextEncoder,
        encode_images_caption0,
    )

    from event_jepa_cube.platonic import (
        align_without_pairs,
        fit_orthogonal_procrustes,
        foscttm,
        whiten_embeddings,
    )

    val_ids = corpus.image_ids_by_split[SPLIT_VAL]
    te_ids = corpus.image_ids_by_split[SPLIT_TEST]
    img_val = corpus.dinov2[torch.from_numpy(val_ids)].numpy().astype(np.float64)
    img_te = corpus.dinov2[torch.from_numpy(te_ids)].numpy().astype(np.float64)

    stems = [
        ("good_view_notrim_s42", False),
        ("good_view_notrim_drop01_s42", False),
        ("good_view_s42", False),
        ("bad_view_s42", False),
        ("next_token_s42", True),
    ]

    results: dict[str, Any] = {}
    for stem, causal in stems:
        ckpt = ckpt_dir / f"ckpt_{stem}.pt"
        if not ckpt.exists():
            continue
        print(f"\n[GW Sweep] === {stem} ===", flush=True)
        model = TextEncoder(corpus.vocab_size, max_len=64, causal=causal, pad_id=corpus.pad_id).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        model.eval()
        txt_val = encode_images_caption0(corpus, model, val_ids, dev, max_len=64, use_projector=False)
        txt_te = encode_images_caption0(corpus, model, te_ids, dev, max_len=64, use_projector=False)
        del model
        torch.cuda.empty_cache()

        # Identical whitening to evaluate_paper_protocol
        _, wh_i = whiten_embeddings(img_val, reg=0.05)
        _, wh_t = whiten_embeddings(txt_val, reg=0.05)
        zi_val = wh_i.transform(img_val)
        zt_val = wh_t.transform(txt_val)
        zi_te = wh_i.transform(img_te)
        zt_te = wh_t.transform(txt_te)

        # Shared PCA bases matching align_without_pairs exactly
        s_mean = zt_val.mean(axis=0)
        t_mean = zi_val.mean(axis=0)
        _, _, s_vt = np.linalg.svd(zt_val - s_mean, full_matrices=False)
        _, _, t_vt = np.linalg.svd(zi_val - t_mean, full_matrices=False)

        rng = np.random.default_rng(42)
        zt_unp = zt_val[rng.permutation(len(zt_val))]

        arm_res: dict[str, Any] = {}
        for dim in (8, 16, 32, 64):
            # 1. Supervised orthogonal oracle restricted to the EXACT same top-k PCA subspace
            s_val_k = (zt_val - s_mean) @ s_vt[:dim].T
            t_val_k = (zi_val - t_mean) @ t_vt[:dim].T
            s_te_k = (zt_te - s_mean) @ s_vt[:dim].T
            t_te_k = (zi_te - t_mean) @ t_vt[:dim].T
            align_sup = fit_orthogonal_procrustes(s_val_k, t_val_k, center=False)
            ut_sup = _l2(align_sup.map_source(s_te_k))
            ui_sup = _l2(t_te_k)
            oracle = {
                "foscttm": round(float(foscttm(ui_sup, ut_sup)), 4),
                "r1": round(_rank1(ui_sup, ut_sup), 4),
                "mean_cosine": round(float(np.mean(np.sum(ui_sup * ut_sup, axis=1))), 4),
            }

            # 2. Pair-free GW across gw_eps (and landmarks=128 at dim=8,16)
            gw_runs: list[dict[str, Any]] = []
            configs = [(64, 0.01), (64, 0.04), (64, 0.10)]
            if dim in (8, 16):
                configs.append((128, 0.04))
            for n_lm, eps in configs:
                pf = align_without_pairs(
                    zt_unp, zi_val, max_dim=dim, max_landmarks=n_lm, gw_eps=eps, n_restarts=10, seed=42
                )
                ut_pf = _l2(pf.map_source(zt_te))
                ui_pf = _l2(pf.project_target(zi_te))
                gw_runs.append(
                    {
                        "landmarks": n_lm,
                        "gw_eps": eps,
                        "gw_loss": round(float(pf.gw_loss), 5),
                        "foscttm": round(float(foscttm(ui_pf, ut_pf)), 4),
                        "r1": round(_rank1(ui_pf, ut_pf), 4),
                        "mean_cosine": round(float(np.mean(np.sum(ui_pf * ut_pf, axis=1))), 4),
                    }
                )
            best_gw = min(gw_runs, key=lambda r: r["foscttm"])
            print(
                f"  dim={dim:2d} | Oracle(paired in R^{dim}): "
                f"FOS={oracle['foscttm']:.4f} R@1={oracle['r1']:.4f} cos={oracle['mean_cosine']:.3f} "
                f"| Best GW(pair-free): FOS={best_gw['foscttm']:.4f} R@1={best_gw['r1']:.4f} "
                f"(lm={best_gw['landmarks']}, eps={best_gw['gw_eps']})",
                flush=True,
            )
            arm_res[f"dim_{dim}"] = {"paired_subspace_oracle": oracle, "pair_free_gw_sweep": gw_runs}
        results[stem] = arm_res
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "examples"))
    from hyp015_cpu_rust_transfer import build_sparse_bow
    from hyp015_platonic_jepa import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL, load_corpus
    from hyp015_reviewer_controls import stage_coco_5k, stage_flickr_convnext
    from sklearn.decomposition import TruncatedSVD
    from transformers import AutoTokenizer

    t_start = time.time()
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

    coco_img, coco_toks, coco_caps0 = stage_coco_5k(args.data_dir, dev)
    cnx_val, cnx_te = stage_flickr_convnext(args.data_dir, dev)

    offsets = np.asarray(corpus.tokens.offsets, dtype=np.int64)
    values = np.asarray(corpus.tokens.values, dtype=np.int64)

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

    coco_offs = np.zeros(len(coco_toks) + 1, dtype=np.int64)
    for i, r in enumerate(coco_toks):
        coco_offs[i + 1] = coco_offs[i] + len(r)
    coco_vals = np.array([t for r in coco_toks for t in r], dtype=np.int64)
    coco_row_ids = np.arange(len(coco_toks), dtype=np.int64)

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "control2_lexical_tfidf_svd": {},
        "control1_pretrained_lms": {},
        "control3_pair_free_gw_sweep": {},
    }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))

    # =========================================================================
    # CONTROL #2: Pure Lexical TF-IDF + TruncatedSVD (ZERO JEPA training)
    # =========================================================================
    print("\n================ CONTROL #2: LEXICAL TF-IDF + SVD (NO JEPA) ================", flush=True)
    for tag, bi_buckets in (("tfidf_unigram_svd384", 0), ("tfidf_unibi_svd384", 65536)):
        t0 = time.time()
        X_all, idf = build_sparse_bow(
            offsets, values, rows_all5, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, hellinger=True
        )
        X_tr0, _ = build_sparse_bow(
            offsets, values, tr_rows0, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf, hellinger=True
        )
        X_val, _ = build_sparse_bow(
            offsets, values, val_rows0, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf, hellinger=True
        )
        X_te, _ = build_sparse_bow(
            offsets, values, te_rows0, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf, hellinger=True
        )
        X_vt5 = [
            build_sparse_bow(
                offsets, values, r, vocab_size=corpus.vocab_size, bigram_buckets=bi_buckets, idf=idf, hellinger=True
            )[0]
            for r in vt_rows_all5
        ]
        X_coco, _ = build_sparse_bow(
            coco_offs,
            coco_vals,
            coco_row_ids,
            vocab_size=corpus.vocab_size,
            bigram_buckets=bi_buckets,
            idf=idf,
            hellinger=True,
        )
        svd = TruncatedSVD(n_components=384, random_state=42)
        svd.fit(X_all)
        vtr = svd.transform(X_tr0).astype(np.float64)
        vval = svd.transform(X_val).astype(np.float64)
        vte = svd.transform(X_te).astype(np.float64)
        vvt5 = np.stack([svd.transform(x).astype(np.float64) for x in X_vt5], axis=0)
        vcoco = svd.transform(X_coco).astype(np.float64)
        res = eval_full_suite(
            tag, vtr, vval, vte, vvt5, vcoco, img_val, img_te, img_cal30, img_vt, cnx_val, cnx_te, coco_img
        )
        res["elapsed_s"] = round(time.time() - t0, 1)
        report["control2_lexical_tfidf_svd"][tag] = res
        save()

    # =========================================================================
    # CONTROL #1: Frozen Pretrained LM Calibration (bert-base-uncased, gpt2)
    # =========================================================================
    print("\n================ CONTROL #1: PRETRAINED LM CALIBRATION ================", flush=True)
    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)
    tr_txt0 = _decode_rows(offsets, values, tr_rows0, bert_tok)
    val_txt0 = _decode_rows(offsets, values, val_rows0, bert_tok)
    te_txt0 = _decode_rows(offsets, values, te_rows0, bert_tok)
    vt5_txt = [_decode_rows(offsets, values, r, bert_tok) for r in vt_rows_all5]

    for tag, model_name, pooling in (
        ("bert_base_mean", "bert-base-uncased", "mean"),
        ("bert_base_cls", "bert-base-uncased", "cls"),
        ("gpt2_mean", "gpt2", "mean"),
        ("gpt2_last", "gpt2", "last"),
    ):
        t0 = time.time()
        vtr = encode_hf_lm(model_name, tr_txt0, dev, pooling=pooling)
        vval = encode_hf_lm(model_name, val_txt0, dev, pooling=pooling)
        vte = encode_hf_lm(model_name, te_txt0, dev, pooling=pooling)
        vvt5 = np.stack([encode_hf_lm(model_name, txts, dev, pooling=pooling) for txts in vt5_txt], axis=0)
        vcoco = encode_hf_lm(model_name, coco_caps0, dev, pooling=pooling)
        res = eval_full_suite(
            tag, vtr, vval, vte, vvt5, vcoco, img_val, img_te, img_cal30, img_vt, cnx_val, cnx_te, coco_img
        )
        res["elapsed_s"] = round(time.time() - t0, 1)
        report["control1_pretrained_lms"][tag] = res
        save()

    # =========================================================================
    # CONTROL #3: Pair-Free GW Boundary Sweep (§5.2 Oracle vs Unpaired Sweep)
    # =========================================================================
    print("\n================ CONTROL #3: PAIR-FREE GW BOUNDARY SWEEP ================", flush=True)
    report["control3_pair_free_gw_sweep"] = run_gw_boundary_sweep(corpus, args.ckpt_dir, dev)
    report["total_elapsed_s"] = round(time.time() - t_start, 1)
    save()
    print(f"\nDONE: wrote {args.out} in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
