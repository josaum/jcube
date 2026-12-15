"""Fetch, hash-lock, and capture fresh mixed-domain Chat (UltraChat) and Prose (WikiText-2) cohorts."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .student import CompressionConfig, build_compressed_student, load_teacher_and_tokenizer

ULTRACHAT_TRAIN_URL = (
    "https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k/parquet/default/train_sft/0.parquet"
)
ULTRACHAT_TEST_URL = (
    "https://huggingface.co/api/datasets/HuggingFaceH4/ultrachat_200k/parquet/default/test_sft/0.parquet"
)
WIKI_URLS = {
    "train": ("https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/train/0.parquet"),
    "validation": (
        "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/validation/0.parquet"
    ),
    "test": ("https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/test/0.parquet"),
}
HEADING_RE = re.compile(r"^\s*=\s+([^=].*?[^=]|[^=])\s+=\s*$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest


def _extract_wiki_documents(rows: list[str]) -> list[tuple[int, int, str]]:
    heads: list[tuple[int, str]] = []
    for i, text in enumerate(rows):
        m = HEADING_RE.match(text)
        if m and not text.strip().startswith("= =") and i > 0 and i + 1 < len(rows):
            if not rows[i - 1].strip() and not rows[i + 1].strip():
                heads.append((i, m[1].strip().casefold()))
    return [
        (start, heads[i + 1][0] if i + 1 < len(heads) else len(rows), title) for i, (start, title) in enumerate(heads)
    ]


def build_locked_samples(
    cache_dir: Path,
    tokenizer,
    *,
    chat_counts: tuple[int, int, int] = (192, 48, 192),
    prose_counts: tuple[int, int, int] = (192, 48, 96),
    target_len: int = 48,
) -> dict[str, object]:
    """Build hash-verified, split-disjoint UltraChat and official WikiText-2 cohorts.

    Unlike Sed15 (where prose test was carved out of WikiText-2 train), this uses
    WikiText-2's official train / validation / test splits plus cross-split heading
    deduplication, and UltraChat's train_sft (fit/dev) vs test_sft (test) with
    strict request/prefix/answer SHA-256 exclusion across all splits.
    """
    sample_path = cache_dir / "samples_v2.json"
    if sample_path.exists():
        return json.loads(sample_path.read_text())

    raw_dir = cache_dir / "raw_parquet"
    chat_train_p = _download(ULTRACHAT_TRAIN_URL, raw_dir / "ultrachat_train_sft_0.parquet")
    chat_test_p = _download(ULTRACHAT_TEST_URL, raw_dir / "ultrachat_test_sft_0.parquet")
    wiki_paths = {split: _download(url, raw_dir / f"wikitext2_{split}.parquet") for split, url in WIKI_URLS.items()}

    source_hashes = {
        "ultrachat_train_sft_0": _sha256_file(chat_train_p),
        "ultrachat_test_sft_0": _sha256_file(chat_test_p),
        **{f"wikitext2_{k}": _sha256_file(v) for k, v in wiki_paths.items()},
    }

    # --- Prose (official splits + cross-split title deduplication) ---
    wiki_splits = {k: pq.read_table(v, columns=["text"]).column(0).to_pylist() for k, v in wiki_paths.items()}
    wiki_docs = {k: _extract_wiki_documents(rows) for k, rows in wiki_splits.items()}

    # Reserve test and val titles first so train never overlaps
    used_titles: set[str] = set()
    prose_groups: dict[str, list[dict[str, object]]] = {"prose_test": [], "prose_dev": [], "prose_fit": []}
    split_specs = [
        ("prose_test", "test", prose_counts[2]),
        ("prose_dev", "validation", prose_counts[1]),
        ("prose_fit", "train", prose_counts[0]),
    ]
    for group_name, split_name, limit in split_specs:
        rows = wiki_splits[split_name]
        docs = wiki_docs[split_name]
        # If official val/test has fewer long headings than requested, take multiple non-overlapping windows
        # from distinct headings first, then strictly disjoint paragraphs within that SAME official split.
        ordered = sorted(
            (_sha256_bytes(f"v2-wiki-{split_name}/{title}".encode()), start, end, title) for start, end, title in docs
        )
        # Pass 1: at most 1 window per distinct title
        title_tokens: list[tuple[str, str, list[int]]] = []
        used_offsets: dict[str, list[int]] = {}
        for rank, start, end, title in ordered:
            if title in used_titles:
                continue
            text = "\n".join(rows[start + 1 : end])
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < 2 * target_len + 16:
                continue
            used_titles.add(title)
            title_tokens.append((rank, title, ids))
            offset = int(rank[-16:], 16) % (len(ids) - 2 * target_len + 1)
            used_offsets[title] = [offset]
            chosen = ids[offset : offset + 2 * target_len]
            prose_groups[group_name].append(
                {
                    "id": _sha256_bytes(f"{split_name}:{title}:0".encode()),
                    "title": title,
                    "split": split_name,
                    "window_idx": 0,
                    "tokens": chosen,
                }
            )
            if len(prose_groups[group_name]) == limit:
                break
        # Pass 2: if an official split has fewer titles than limit (e.g., WikiText-2
        # validation/test have ~60 articles), sample strictly non-overlapping windows
        # within that same official split (100% document-disjoint across splits and
        # zero token overlap with Pass 1 or earlier Pass 2 windows).
        stride = 2 * target_len + 32
        window_idx = 0
        while len(prose_groups[group_name]) < limit and title_tokens:
            any_in_bounds = False
            for rank, title, ids in title_tokens:
                if len(prose_groups[group_name]) >= limit:
                    break
                base_off = (int(rank[-16:], 16) % stride) + window_idx * stride
                if base_off + 2 * target_len <= len(ids):
                    any_in_bounds = True
                    if any(abs(base_off - prev_off) < 2 * target_len for prev_off in used_offsets[title]):
                        continue
                    used_offsets[title].append(base_off)
                    chosen = ids[base_off : base_off + 2 * target_len]
                    w_num = len(used_offsets[title]) - 1
                    prose_groups[group_name].append(
                        {
                            "id": _sha256_bytes(f"{split_name}:{title}:{w_num}".encode()),
                            "title": title,
                            "split": split_name,
                            "window_idx": w_num,
                            "tokens": chosen,
                        }
                    )
            if not any_in_bounds:
                break
            window_idx += 1
        assert len(prose_groups[group_name]) == limit, (group_name, len(prose_groups[group_name]), limit)

    # Verify zero title overlap across fit / dev / test!
    fit_t = {r["title"] for r in prose_groups["prose_fit"]}
    dev_t = {r["title"] for r in prose_groups["prose_dev"]}
    test_t = {r["title"] for r in prose_groups["prose_test"]}
    assert not (fit_t & dev_t) and not (fit_t & test_t) and not (dev_t & test_t)

    # --- Chat (UltraChat train_sft for fit/dev, test_sft for test, hash-disjoint) ---
    seen_req: set[str] = set()
    seen_pref: set[str] = set()
    seen_ans: set[str] = set()

    def sample_chat(parquet_path: Path, tag: str, limit: int) -> list[dict[str, object]]:
        col = pq.read_table(parquet_path, columns=["messages"]).column(0)
        # Deterministically rank first 8,000 rows for fast reproducible sampling
        n_scan = min(len(col), 8000)
        ranked = sorted((_sha256_bytes(f"{tag}/{i}".encode()), i) for i in range(n_scan))
        out: list[dict[str, object]] = []
        for _rank, idx in ranked:
            msg = col[idx].as_py()
            if not msg or len(msg) < 2 or [m["role"] for m in msg[:2]] != ["user", "assistant"]:
                continue
            user_text = msg[0]["content"]
            asst_text = msg[1]["content"]
            if not user_text or not asst_text:
                continue
            req_h = _sha256_bytes(user_text.strip().encode())
            if req_h in seen_req:
                continue
            stem = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}], add_generation_prompt=True, tokenize=False
            )
            p = tokenizer.encode(stem, add_special_tokens=False)
            if not 17 <= len(p) <= 128:
                continue
            joined = tokenizer.encode(stem + asst_text, add_special_tokens=False)
            if joined[: len(p)] != p or len(joined) < len(p) + target_len:
                continue
            y = joined[len(p) : len(p) + target_len]
            ph = _sha256_bytes(np.asarray(p, dtype="<i4").tobytes())
            yh = _sha256_bytes(np.asarray(y, dtype="<i4").tobytes())
            if ph in seen_pref or yh in seen_ans:
                continue
            seen_req.add(req_h)
            seen_pref.add(ph)
            seen_ans.add(yh)
            out.append(
                {
                    "id": req_h,
                    "prefix": ph,
                    "answer": yh,
                    "prompt_len": len(p),
                    "tokens": p + y,
                }
            )
            if len(out) == limit:
                break
        assert len(out) == limit, (tag, len(out), limit)
        return out

    chat_test = sample_chat(chat_test_p, "v2-chat-test", chat_counts[2])
    chat_fit_dev = sample_chat(chat_train_p, "v2-chat-train", chat_counts[0] + chat_counts[1])
    chat_fit = chat_fit_dev[: chat_counts[0]]
    chat_dev = chat_fit_dev[chat_counts[0] :]

    payload = {
        "target_len": target_len,
        "source_hashes": source_hashes,
        "groups": {
            "chat_fit": chat_fit,
            "chat_dev": chat_dev,
            "chat_test": chat_test,
            "prose_fit": prose_groups["prose_fit"],
            "prose_dev": prose_groups["prose_dev"],
            "prose_test": prose_groups["prose_test"],
        },
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    sample_path.write_text(json.dumps(payload))
    return payload


@torch.inference_mode()
def capture_hidden_states(
    model: torch.nn.Module,
    records: list[dict[str, object]],
    *,
    is_teacher: bool,
    target_len: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Capture teacher target or parent (h10, h20, h30, base) at exact next-token positions."""
    n = len(records)
    hidden_size = int(model.config.hidden_size)
    if is_teacher:
        out = {"target": np.empty((n, target_len, hidden_size), dtype=np.float32)}
    else:
        out = {
            "h10": np.empty((n, target_len, hidden_size), dtype=np.float32),
            "h20": np.empty((n, target_len, hidden_size), dtype=np.float32),
            "h30": np.empty((n, target_len, hidden_size), dtype=np.float32),
            "base": np.empty((n, target_len, hidden_size), dtype=np.float32),
        }

    # Group by sequence length or pad right with attention mask
    pad_id = 0
    for start in range(0, n, batch_size):
        chunk = records[start : start + batch_size]
        seqs = [r["tokens"] for r in chunk]
        max_len = max(len(s) for s in seqs)
        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        # Position j predicts token at index len(s) - target_len + j using prefix ending at len(s) - target_len + j - 1
        pos_idx = torch.empty((bsz, target_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            seq_len = len(s)
            input_ids[bi, :seq_len] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[bi, :seq_len] = 1
            start_pos = seq_len - target_len - 1
            pos_idx[bi] = torch.arange(start_pos, start_pos + target_len, device=device)

        captured_layers: dict[int, torch.Tensor] = {}
        hooks = []
        if not is_teacher:
            for depth in (10, 20, 30):

                def _hook(_mod, _args, output, d=depth, store=captured_layers):
                    hs = output[0] if isinstance(output, tuple) else output
                    store[d] = hs.detach()

                hooks.append(model.model.layers[depth - 1].register_forward_hook(_hook))
        try:
            res = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            final_hs = res.last_hidden_state.detach()
        finally:
            for hk in hooks:
                hk.remove()

        gather_idx = pos_idx.unsqueeze(-1).expand(bsz, target_len, hidden_size)
        if is_teacher:
            out["target"][start : start + bsz] = torch.gather(final_hs, 1, gather_idx).cpu().numpy()
        else:
            out["base"][start : start + bsz] = torch.gather(final_hs, 1, gather_idx).cpu().numpy()
            for depth in (10, 20, 30):
                gathered = torch.gather(captured_layers[depth], 1, gather_idx)
                out[f"h{depth}"][start : start + bsz] = gathered.cpu().numpy()

    return out


def prepare_captured_dataset(
    cache_dir: Path,
    *,
    compression: CompressionConfig | None = None,
    device: torch.device | None = None,
    chat_counts: tuple[int, int, int] = (192, 48, 192),
    prose_counts: tuple[int, int, int] = (192, 48, 96),
) -> tuple[Path, dict[str, object]]:
    """Download corpora/model if needed and cache locked hidden-state captures + frozen heads."""
    cfg = compression or CompressionConfig()
    tag = f"p{cfg.proj_bits}_v{cfg.vocab_bits}_h{int(cfg.compress_head)}_s{cfg.seed}"
    run_dir = cache_dir / tag
    meta_path = run_dir / "capture_meta.json"
    if meta_path.exists():
        return run_dir, json.loads(meta_path.read_text())

    dev = device or (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    teacher_model, tokenizer = load_teacher_and_tokenizer(device=torch.device("cpu"))
    samples = build_locked_samples(cache_dir, tokenizer, chat_counts=chat_counts, prose_counts=prose_counts)
    target_len = int(samples["target_len"])

    student_model, student_meta = build_compressed_student(teacher_model, cfg)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save frozen heads & final RMSNorm gamma
    np.save(run_dir / "teacher_head.npy", teacher_model.lm_head.weight.detach().cpu().numpy().astype(np.float32))
    np.save(run_dir / "student_head.npy", student_model.lm_head.weight.detach().cpu().numpy().astype(np.float32))
    np.save(run_dir / "gamma.npy", student_model.model.norm.weight.detach().cpu().numpy().astype(np.float32))

    # Capture teacher states (shared across compression configs if saved at cache_dir/teacher_captures)
    teacher_dir = cache_dir / "teacher_captures"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    need_teacher = any(not (teacher_dir / f"{g}_target.npy").exists() for g in samples["groups"])
    if need_teacher:
        teacher_model.to(dev)
        for group_name, records in samples["groups"].items():
            t_path = teacher_dir / f"{group_name}_target.npy"
            if not t_path.exists():
                caps = capture_hidden_states(teacher_model, records, is_teacher=True, target_len=target_len, device=dev)
                np.save(t_path, caps["target"])
        teacher_model.cpu()
    del teacher_model

    # Capture student states
    student_model.to(dev)
    for group_name, records in samples["groups"].items():
        caps = capture_hidden_states(student_model, records, is_teacher=False, target_len=target_len, device=dev)
        for key, arr in caps.items():
            np.save(run_dir / f"{group_name}_{key}.npy", arr)
    student_model.cpu()
    del student_model

    if dev.type == "mps":
        torch.mps.empty_cache()

    meta = {
        "tag": tag,
        "teacher_dir": str(teacher_dir),
        "samples_sha256": _sha256_file(cache_dir / "samples_v2.json"),
        "student_meta": student_meta,
        "counts": {k: len(v) for k, v in samples["groups"].items()},
        "target_len": target_len,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return run_dir, meta
