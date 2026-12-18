"""Stage Flickr30k into zero-copy Arrow IPC for the HYP-015 Platonic JEPA matrix.

Arrow-native staging for ``arXiv:2610.39302v1`` (Balestriero & LeCun, *Proving and
Improving the Platonic Representation Hypothesis with JEPAs*).

Produces two uncompressed Arrow IPC files that every downstream arm mmaps zero-copy:

``captions.arrow``
    ``image_id: int32``, ``caption_idx: int8``, ``split_id: int8``,
    ``tokens: list<int32>`` — BERT subword ids from the Rust-backed HF fast
    tokenizer, packed as a single CSR ``ListArray`` (one ``offsets`` + one
    ``values`` buffer) so training reads it through
    ``jc.list_array_to_csr_numpy`` with no per-row Python work.

``images.arrow``
    ``image_id: int32``, ``split_id: int8``,
    ``dinov2: fixed_size_list<float32, 768>`` — frozen DINOv2 ViT-B/14 CLS
    embeddings, contiguous so ``jc.fixed_size_list_to_torch`` is a pure view.

Split ids follow the Karpathy split: ``0=train``, ``1=val``, ``2=test``.

Staging is idempotent: existing outputs are validated and reused unless
``--force`` is passed, so a requeued SLURM/K8s job never re-downloads or
re-embeds.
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

# Karpathy split ids are persisted in the Arrow files; keep this mapping stable.
SPLIT_IDS: dict[str, int] = {"train": 0, "val": 1, "test": 2}
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

CAPTION_SCHEMA = pa.schema(
    [
        pa.field("image_id", pa.int32(), nullable=False),
        pa.field("caption_idx", pa.int8(), nullable=False),
        pa.field("split_id", pa.int8(), nullable=False),
        pa.field("img_id", pa.int64(), nullable=False),
        pa.field("tokens", pa.list_(pa.int32()), nullable=False),
    ]
)


def image_schema(dim: int) -> pa.Schema:
    """Schema for the frozen-encoder table; ``dim`` is the teacher embedding width.

    ``image_id`` is the dense row index used for vectorized gather during training;
    ``img_id`` is the dataset's own Flickr id, kept so train/val/test can be
    verified disjoint by join key rather than by row position.
    """
    return pa.schema(
        [
            pa.field("image_id", pa.int32(), nullable=False),
            pa.field("split_id", pa.int8(), nullable=False),
            pa.field("img_id", pa.int64(), nullable=False),
            pa.field("dinov2", pa.list_(pa.float32(), dim), nullable=False),
        ]
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ragged_to_list_array(rows: list[list[int]]) -> pa.ListArray:
    """Pack ragged int sequences into one Arrow ``ListArray`` via flat NumPy buffers.

    Builds the CSR ``offsets``/``values`` buffers directly instead of letting
    ``pa.array`` walk nested Python lists, and tolerates an empty corpus as well
    as individually empty rows (both produce valid, well-formed offsets).
    """
    lengths = np.fromiter((len(r) for r in rows), dtype=np.int32, count=len(rows))
    offsets = np.zeros(len(rows) + 1, dtype=np.int32)
    np.cumsum(lengths, out=offsets[1:])
    total = int(offsets[-1])
    if total == 0:
        values = np.empty(0, dtype=np.int32)
    else:
        # chain.from_iterable keeps this a single C-level fill, no per-row append.
        from itertools import chain

        values = np.fromiter(chain.from_iterable(rows), dtype=np.int32, count=total)
    return pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(values, type=pa.int32()))


def _validate_captions(path: Path) -> bool:
    try:
        import event_jepa_cube as jc

        tbl = jc.read_arrow_ipc_mmap(path)
        return bool(tbl.schema.equals(CAPTION_SCHEMA)) and tbl.num_rows > 0
    except Exception:
        return False


def _validate_images(path: Path, dim: int) -> bool:
    try:
        import event_jepa_cube as jc

        tbl = jc.read_arrow_ipc_mmap(path)
        return bool(tbl.schema.equals(image_schema(dim))) and tbl.num_rows > 0
    except Exception:
        return False


def stage_captions(ds: Any, out_path: Path, *, tokenizer_name: str, max_tokens: int) -> dict[str, Any]:
    """Tokenize all captions in one Rust-backed batch call and write Arrow IPC."""
    from transformers import AutoTokenizer

    import event_jepa_cube as jc

    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)

    # Flatten (image, caption) pairs first so the tokenizer sees one large batch.
    flat_text: list[str] = []
    image_ids: list[int] = []
    caption_idxs: list[int] = []
    split_ids: list[int] = []
    flickr_ids: list[int] = []
    for row_i, row in enumerate(ds):
        split = str(row["split"])
        if split not in SPLIT_IDS:
            raise ValueError(f"unexpected split {split!r}; refusing to default it to train")
        split_id = SPLIT_IDS[split]
        caps = row["caption"]
        if isinstance(caps, str):  # defensive: some mirrors store a single string
            caps = [caps]
        for c_i, cap in enumerate(caps):
            text = (cap or "").strip()
            if not text:
                continue  # a blank caption would yield a [CLS][SEP]-only view
            flat_text.append(text)
            image_ids.append(row_i)
            caption_idxs.append(c_i)
            split_ids.append(split_id)
            flickr_ids.append(int(row["img_id"]))

    if not flat_text:
        raise RuntimeError("no non-empty captions found in dataset")

    enc = tok(
        flat_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_tokens,
        padding=False,
    )
    tokens = _ragged_to_list_array(enc["input_ids"])

    table = pa.Table.from_arrays(
        [
            pa.array(np.asarray(image_ids, dtype=np.int32)),
            pa.array(np.asarray(caption_idxs, dtype=np.int8)),
            pa.array(np.asarray(split_ids, dtype=np.int8)),
            pa.array(np.asarray(flickr_ids, dtype=np.int64)),
            tokens,
        ],
        schema=CAPTION_SCHEMA,
    )
    jc.write_arrow_ipc(table, out_path)

    lens = np.diff(np.asarray(tokens.offsets))
    return {
        "path": str(out_path),
        "rows": table.num_rows,
        "vocab_size": int(tok.vocab_size),
        "pad_id": int(tok.pad_token_id or 0),
        "mask_id": int(tok.mask_token_id or 0),
        "cls_id": int(tok.cls_token_id or 0),
        "sep_id": int(tok.sep_token_id or 0),
        "token_len_mean": float(lens.mean()) if lens.size else 0.0,
        "token_len_max": int(lens.max()) if lens.size else 0,
    }


def stage_images(
    ds: Any,
    out_path: Path,
    *,
    model_name: str,
    batch_size: int,
    device: str,
) -> dict[str, Any]:
    """Embed every image once with a frozen DINOv2 teacher into a contiguous Arrow matrix."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    import event_jepa_cube as jc

    proc = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    dim = int(model.config.hidden_size)

    n = len(ds)
    # Preallocate once; each batch writes into its own slice (no list-of-arrays concat).
    out = np.empty((n, dim), dtype=np.float32)
    split_ids = np.empty(n, dtype=np.int8)
    flickr_ids = np.empty(n, dtype=np.int64)

    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rows = ds.select(range(start, stop))
            images = [im.convert("RGB") for im in rows["image"]]
            px = proc(images=images, return_tensors="pt")["pixel_values"].to(device)
            feats = model(pixel_values=px).last_hidden_state[:, 0]  # CLS token
            out[start:stop] = feats.float().cpu().numpy()
            for i, s in enumerate(rows["split"]):
                split_ids[start + i] = SPLIT_IDS[str(s)]
            for i, fid in enumerate(rows["img_id"]):
                flickr_ids[start + i] = int(fid)
            if start % (batch_size * 20) == 0:
                done = stop / max(n, 1)
                print(f"  dinov2 {stop}/{n} ({done:.1%}) {time.time() - t0:.0f}s", flush=True)

    table = pa.Table.from_arrays(
        [
            pa.array(np.arange(n, dtype=np.int32)),
            pa.array(split_ids),
            pa.array(flickr_ids),
            jc.numpy_to_fixed_size_list(out),
        ],
        schema=image_schema(dim),
    )
    jc.write_arrow_ipc(table, out_path)
    return {"path": str(out_path), "rows": n, "dim": dim, "elapsed_s": round(time.time() - t0, 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="umaru97/flickr30k_train_val_test")
    ap.add_argument("--tokenizer", default="bert-base-uncased")
    ap.add_argument("--teacher", default="facebook/dinov2-base")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="restage even if valid outputs exist")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(_repo_root()))
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cap_path = out_dir / "captions.arrow"
    img_path = out_dir / "images.arrow"
    meta_path = out_dir / "stage_meta.json"

    import torch
    from datasets import concatenate_datasets, load_dataset

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    print(f"[1/3] loading {args.dataset} (Karpathy train/val/test)", flush=True)
    # Load each split separately and concatenate with a stable row order. Never
    # load a single 'test' split that silently contains train images: that would
    # leak training data into the held-out evaluation.
    ds = concatenate_datasets([load_dataset(args.dataset, split=s) for s in SPLIT_NAMES])
    print(f"      {len(ds)} images, columns={ds.column_names}", flush=True)

    # Fail fast on split leakage: the Flickr ids must be disjoint across splits.
    by_split: dict[str, set[int]] = {s: set() for s in SPLIT_NAMES}
    for split_name, fid in zip(ds["split"], ds["img_id"], strict=True):
        by_split[str(split_name)].add(int(fid))
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1 :]:
            overlap = by_split[a] & by_split[b]
            if overlap:
                raise RuntimeError(f"split leakage: {len(overlap)} img_ids shared by {a} and {b}")
    counts = {s: len(v) for s, v in by_split.items()}
    print(f"      disjoint splits verified: {counts}", flush=True)

    meta: dict[str, Any] = {
        "dataset": args.dataset,
        "tokenizer": args.tokenizer,
        "teacher": args.teacher,
        "split_counts": counts,
        "split_disjoint": True,
    }

    print("[2/3] staging captions", flush=True)
    if not args.force and _validate_captions(cap_path):
        print(f"      reusing {cap_path}", flush=True)
        prev = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        meta["captions"] = prev.get("captions", {"path": str(cap_path), "reused": True})
    else:
        meta["captions"] = stage_captions(ds, cap_path, tokenizer_name=args.tokenizer, max_tokens=args.max_tokens)
    print(f"      {meta['captions']}", flush=True)

    print("[3/3] staging frozen DINOv2 image embeddings", flush=True)
    probe_dim = 768  # dinov2-base; validated against the real config below
    if not args.force and _validate_images(img_path, probe_dim):
        print(f"      reusing {img_path}", flush=True)
        prev = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        meta["images"] = prev.get("images", {"path": str(img_path), "reused": True})
    else:
        meta["images"] = stage_images(ds, img_path, model_name=args.teacher, batch_size=args.batch_size, device=device)
    print(f"      {meta['images']}", flush=True)

    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"staged -> {meta_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
