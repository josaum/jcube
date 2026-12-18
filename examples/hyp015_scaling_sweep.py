"""HYP-015 Track B: Sample-size phase-transition sweep (N = 2,825 -> 7,500 -> 15,000).

Reconciles HYP-014 (2,825 images x 20 epochs, where dense per-token ``next_token`` beat
CLS-only ``good_view``) with HYP-015 (29,000 images, where ``good_view`` beat ``next_token``
by 2.5-4.4x) by measuring the exact crossover sample size N* on identical Karpathy val/test.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[2825, 7500, 15000])
    ap.add_argument("--arms", nargs="+", default=["good_view", "bad_view", "next_token"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "examples"))
    from hyp015_deep_audit import procrustes_eval
    from hyp015_platonic_jepa import (
        SPLIT_TEST,
        SPLIT_TRAIN,
        SPLIT_VAL,
        TrainConfig,
        encode_images_caption0,
        evaluate_paper_protocol,
        load_corpus,
        train_arm,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_corpus = load_corpus(args.data_dir)
    full_train = base_corpus.image_ids_by_split[SPLIT_TRAIN].copy()
    val_ids = base_corpus.image_ids_by_split[SPLIT_VAL]
    te_ids = base_corpus.image_ids_by_split[SPLIT_TEST]
    img_val = base_corpus.dinov2[torch.from_numpy(val_ids)].numpy().astype(np.float64)
    img_te = base_corpus.dinov2[torch.from_numpy(te_ids)].numpy().astype(np.float64)

    results: dict[str, Any] = {
        "hypothesis": "HYP-015-TrackB-Scaling",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "sizes": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Nested deterministic subsets so N=2825 ⊂ N=7500 ⊂ N=15000 ⊂ N=29000
    rng_sub = np.random.default_rng(args.seed)
    perm_train = rng_sub.permutation(full_train)

    for n_tr in args.sizes:
        key = str(n_tr)
        results["sizes"][key] = {}
        sub_splits = dict(base_corpus.image_ids_by_split)
        sub_splits[SPLIT_TRAIN] = np.sort(perm_train[:n_tr])
        sub_corpus = replace(base_corpus, image_ids_by_split=sub_splits)

        for arm in args.arms:
            print(f"\n=== Track B: N={n_tr} arm={arm} ep={args.epochs} ===", flush=True)
            cfg = TrainConfig(
                arm=arm,
                epochs=args.epochs,
                batch_size=args.batch_size,
                n_views=8,
                max_len=64,
                sigreg_directions=1024,
                seed=args.seed,
                log_every=20,
                eval_every=20,
            )
            try:
                model, tstats = train_arm(sub_corpus, cfg, dev)
                ev = evaluate_paper_protocol(
                    sub_corpus, model, dev, arm=arm, max_len=64, seed=args.seed, full_30k=False
                )
                txt_val = encode_images_caption0(sub_corpus, model, val_ids, dev, max_len=64, use_projector=False)
                txt_te = encode_images_caption0(sub_corpus, model, te_ids, dev, max_len=64, use_projector=False)
                ev["backbone_384"]["val1k_l2"] = procrustes_eval(txt_val, img_val, txt_te, img_te, mode="l2")
                results["sizes"][key][arm] = {"train": tstats, "test": ev}
                bb = ev["backbone_384"]
                print(
                    f"  -> N={n_tr:5d} {arm:11s} | m10NN={bb['mutual_10nn']:.4f} CKA={bb['unbiased_linear_cka']:.4f} "
                    f"val1k_ZCA R@1={bb['val1k_procrustes']['r1']:.4f} val1k_L2 R@1={bb['val1k_l2']['r1']:.4f} "
                    f"FOS(L2)={bb['val1k_l2']['foscttm']:.4f}",
                    flush=True,
                )
            except Exception as exc:
                results["sizes"][key][arm] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"  !! N={n_tr} {arm} failed: {exc}", flush=True)
            args.out.write_text(json.dumps(results, indent=2))

    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
