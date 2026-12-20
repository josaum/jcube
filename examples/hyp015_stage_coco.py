"""Stage MS-COCO Karpathy (113k train / 5k val / 5k test) into zero-copy Arrow IPC
with the exact same schema as Flickr30k (hyp015_stage_arrow.py), so hyp015_platonic_jepa.py
runs unchanged via --data-dir.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", default="bert-base-uncased")
    ap.add_argument("--teacher", default="facebook/dinov2-base")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "examples"))

    import torch
    from datasets import load_dataset
    from hyp015_stage_arrow import (
        CAPTION_SCHEMA,
        SPLIT_IDS,
        _ragged_to_list_array,
        _validate_captions,
        _validate_images,
        image_schema,
    )
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    import event_jepa_cube as jc

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cap_path = out_dir / "captions.arrow"
    img_path = out_dir / "images.arrow"
    meta_path = out_dir / "stage_meta.json"

    if not args.force and meta_path.exists() and _validate_captions(cap_path) and _validate_images(img_path, 768):
        print(f"[COCO] Already staged and valid at {out_dir}", flush=True)
        return 0

    splits_spec = [
        ("train", "Multimodal-Fatima/COCO_captions_train", "train"),
        ("val", "Multimodal-Fatima/COCO_captions_validation", "validation"),
        ("test", "Multimodal-Fatima/COCO_captions_test", "test"),
    ]

    print("[1/3] Loading MS-COCO Karpathy train/val/test datasets...", flush=True)
    loaded: list[tuple[str, Any]] = []
    split_counts: dict[str, int] = {}
    seen_ids_by_split: dict[str, set[int]] = {}
    for split_name, repo_id, hf_split in splits_spec:
        ds = load_dataset(repo_id, split=hf_split)
        # Keep only needed columns to minimize memory overhead
        keep = [c for c in ("image", "sentences_raw", "cocoid") if c in ds.column_names]
        ds = ds.select_columns(keep)
        loaded.append((split_name, ds))
        split_counts[split_name] = len(ds)
        seen_ids_by_split[split_name] = set(int(x) for x in ds["cocoid"])
        print(f"  {split_name:5s}: {len(ds):6d} images ({repo_id})", flush=True)

    # Verify disjointness across Karpathy splits
    tr_val = seen_ids_by_split["train"] & seen_ids_by_split["val"]
    tr_te = seen_ids_by_split["train"] & seen_ids_by_split["test"]
    val_te = seen_ids_by_split["val"] & seen_ids_by_split["test"]
    if tr_val or tr_te or val_te:
        raise RuntimeError(f"Split overlap detected: tr&val={len(tr_val)}, tr&te={len(tr_te)}, val&te={len(val_te)}")
    print(f"  disjoint splits verified: {split_counts}", flush=True)

    print("[2/3] Staging captions.arrow...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    flat_text: list[str] = []
    image_ids: list[int] = []
    caption_idxs: list[int] = []
    split_ids_cap: list[int] = []
    coco_ids_cap: list[int] = []

    global_img_idx = 0
    for split_name, ds in loaded:
        sid = SPLIT_IDS[split_name]
        cocoids = ds["cocoid"]
        sents_col = ds["sentences_raw"]
        for local_i in range(len(ds)):
            cid = int(cocoids[local_i])
            caps = sents_col[local_i]
            if isinstance(caps, str):
                caps = [caps]
            for c_i, cap in enumerate(caps[:5]):  # cap at 5 views per image for uniformity with Flickr30k
                text = (cap or "").strip()
                if not text:
                    continue
                flat_text.append(text)
                image_ids.append(global_img_idx)
                caption_idxs.append(c_i)
                split_ids_cap.append(sid)
                coco_ids_cap.append(cid)
            global_img_idx += 1

    enc = tok(
        flat_text,
        add_special_tokens=True,
        truncation=True,
        max_length=args.max_tokens,
        padding=False,
    )
    tokens = _ragged_to_list_array(enc["input_ids"])
    cap_tbl = pa.Table.from_arrays(
        [
            pa.array(np.asarray(image_ids, dtype=np.int32)),
            pa.array(np.asarray(caption_idxs, dtype=np.int8)),
            pa.array(np.asarray(split_ids_cap, dtype=np.int8)),
            pa.array(np.asarray(coco_ids_cap, dtype=np.int64)),
            tokens,
        ],
        schema=CAPTION_SCHEMA,
    )
    jc.write_arrow_ipc(cap_tbl, cap_path)
    lens = np.diff(np.asarray(tokens.offsets))
    cap_meta = {
        "path": str(cap_path),
        "rows": cap_tbl.num_rows,
        "vocab_size": int(tok.vocab_size),
        "pad_id": int(tok.pad_token_id or 0),
        "mask_id": int(tok.mask_token_id or 0),
        "cls_id": int(tok.cls_token_id or 0),
        "sep_id": int(tok.sep_token_id or 0),
        "token_len_mean": float(lens.mean()) if lens.size else 0.0,
        "token_len_max": int(lens.max()) if lens.size else 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  captions.arrow: {cap_meta['rows']} rows in {cap_meta['elapsed_s']}s", flush=True)
    del flat_text, enc, tokens, cap_tbl

    print("[3/3] Staging frozen DINOv2 images.arrow...", flush=True)
    t1 = time.time()
    proc = AutoImageProcessor.from_pretrained(args.teacher)
    model = AutoModel.from_pretrained(args.teacher).to(args.device).eval()
    dim = int(model.config.hidden_size)
    total_imgs = sum(split_counts.values())

    out = np.empty((total_imgs, dim), dtype=np.float32)
    split_ids_img = np.empty(total_imgs, dtype=np.int8)
    coco_ids_img = np.empty(total_imgs, dtype=np.int64)

    offset = 0
    bs = args.batch_size
    with torch.inference_mode():
        for split_name, ds in loaded:
            sid = SPLIT_IDS[split_name]
            n = len(ds)
            for start in range(0, n, bs):
                stop = min(start + bs, n)
                rows = ds.select(range(start, stop))
                imgs = [im.convert("RGB") for im in rows["image"]]
                px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(args.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                    feats = model(pixel_values=px).last_hidden_state[:, 0]
                out[offset + start : offset + stop] = feats.float().cpu().numpy()
                split_ids_img[offset + start : offset + stop] = sid
                coco_ids_img[offset + start : offset + stop] = np.asarray(rows["cocoid"], dtype=np.int64)
                if start % (bs * 40) == 0:
                    done = (offset + stop) / max(total_imgs, 1)
                    print(f"  dinov2 {offset + stop}/{total_imgs} ({done:.1%}) {time.time() - t1:.0f}s", flush=True)
            offset += n

    del model
    torch.cuda.empty_cache()

    img_tbl = pa.Table.from_arrays(
        [
            pa.array(np.arange(total_imgs, dtype=np.int32)),
            pa.array(split_ids_img),
            pa.array(coco_ids_img),
            jc.numpy_to_fixed_size_list(out),
        ],
        schema=image_schema(dim),
    )
    jc.write_arrow_ipc(img_tbl, img_path)
    img_meta = {
        "path": str(img_path),
        "rows": total_imgs,
        "dim": dim,
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(f"  images.arrow: {total_imgs} rows x {dim} in {img_meta['elapsed_s']}s", flush=True)

    meta = {
        "dataset": "Multimodal-Fatima/COCO_captions_{train,validation,test}",
        "tokenizer": args.tokenizer,
        "teacher": args.teacher,
        "split_counts": split_counts,
        "split_disjoint": True,
        "captions": cap_meta,
        "images": img_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"staged -> {meta_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
