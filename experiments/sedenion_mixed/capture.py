"""Freeze fresh chat and title-separated prose samples and capture latent states."""

import re
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from sed11.common import PIN, ROOT, SOURCE, digest, key, load, lock, put, sha
from sed11.data import batches, student, teacher
from sed13.capture import excluded
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
S = ROOT / "scratch/sed15"
PATTERN = re.compile(r"^\s*=\s+([^=].*?[^=]|[^=])\s+=\s*$")


def documents(rows):
    """Recognize top-level headings surrounded by blank lines."""
    heads = []
    for i, text in enumerate(rows):
        match = PATTERN.match(text)
        if match and not text.strip().startswith("= =") and i > 0 and i + 1 < len(rows):
            if not rows[i - 1].strip() and not rows[i + 1].strip():
                heads.append((i, match[1].strip().casefold()))
    return [
        (start, heads[i + 1][0] if i + 1 < len(heads) else len(rows), title) for i, (start, title) in enumerate(heads)
    ]


def sample():
    spec = load(HERE / "protocol.json")
    for name in ("train", "validation", "test"):
        assert sha(SOURCE / f"{name}.parquet") == spec[f"wiki_{name}_sha256"]
    tokenizer = AutoTokenizer.from_pretrained(SOURCE / "teacher", local_files_only=True)

    def read(name):
        return pq.read_table(SOURCE / f"{name}.parquet", columns=["text"]).column(0).to_pylist()

    other = {title for name in ("validation", "test") for _, _, title in documents(read(name))}
    prior = load(ROOT / "scratch/sed5/windows.json")
    other.update(title for records in prior.values() for title, _ in records)
    rows = read("train")
    candidates = documents(rows)
    order = sorted(
        (digest(("sed15-wiki/" + title).encode()), start, end, title)
        for start, end, title in candidates
        if title not in other
    )
    groups = {"wiki_fit": [], "wiki_dev": [], "wiki_test": []}
    limits = {"wiki_fit": 256, "wiki_dev": 64, "wiki_test": 96}
    seen = set(other)
    for rank, start, end, title in order:
        if title in seen:
            continue
        text = "\n".join(rows[start + 1 : end])
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if len(ids) < 128:
            continue
        offset = int(rank[-16:], 16) % (len(ids) - 95)
        chosen = ids[offset : offset + 96]
        assert len(chosen) == 96
        group = next((k for k in groups if len(groups[k]) < limits[k]), None)
        if group is None:
            break
        groups[group].append(
            {"id": digest(title.encode()), "row": start, "end": end, "offset": offset, "title": title, "tokens": chosen}
        )
        seen.add(title)
    assert all(len(groups[k]) == n for k, n in limits.items()), {k: len(v) for k, v in groups.items()}
    sets = [{r["id"] for r in groups[name]} for name in limits]
    assert not any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3))

    requests, prefixes, answers = excluded()
    for old in ("scratch/sed13/D.json", "scratch/sed14/E.json"):
        for r in load(ROOT / old):
            requests.add(r[0])
            prefixes.add(r[4])
            answers.add(r[5])
    path = SOURCE / "chat.parquet"
    assert sha(path) == load(ROOT / "sed8/inputs.json")[path.name]["sha256"]
    source = pq.read_table(path, columns=["messages"]).column(0)
    ranker = sorted((digest(("sed15-chat-F/" + row[0]["content"].as_py()).encode()), i) for i, row in enumerate(source))
    groups["chat_F"] = []
    for rank, index in ranker:
        msg = source[index].as_py()
        if len(msg) < 2 or [m["role"] for m in msg[:2]] != ["user", "assistant"]:
            continue
        text = msg[0]["content"]
        if not text or key(text) in requests:
            continue
        stem = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
        )
        p = tokenizer.encode(stem, add_special_tokens=False, verbose=False)
        if not 17 <= len(p) <= 128:
            continue
        joined = tokenizer.encode(stem + msg[1]["content"], add_special_tokens=False, verbose=False)
        if joined[: len(p)] != p or len(joined) < len(p) + 48:
            continue
        y = joined[len(p) : len(p) + 48]
        ph, yh = (digest(np.asarray(v, "<i4").tobytes()) for v in (p, y))
        if ph in prefixes or yh in answers:
            continue
        requests.add(key(text))
        prefixes.add(ph)
        answers.add(yh)
        groups["chat_F"].append(
            {"id": key(text), "row": index, "rank": rank, "prefix": ph, "answer": yh, "tokens": p + y}
        )
        if len(groups["chat_F"]) == 192:
            break
    assert len(groups["chat_F"]) == 192
    lock(S / "samples.json", groups)
    print("Locked samples", {k: len(v) for k, v in groups.items()}, sha(S / "samples.json"), flush=True)


@torch.inference_mode()
def capture(group, who, net):
    path = S / f"{group}-{who}.json"
    if path.exists():
        meta = load(path)
        assert meta["samples"] == sha(S / "samples.json") and meta["code"] == sha(__file__)
        assert all(sha(S / name) == checksum for name, checksum in meta["hashes"].items())
        return
    records = load(S / "samples.json")[group]
    names = ["target"] if who == "teacher" else ["h10", "h20", "h30", "base"]
    tensors = {name: torch.empty(len(records), 48, 576) for name in names}
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    start = monotonic()
    for step, (ix, ids, pos) in enumerate(batches([r["tokens"] for r in records])):
        hooks = []
        if who == "parent":
            for depth in (10, 20, 30):

                def store(_module, _args, output, depth=depth, ix=ix, pos=pos):
                    tensors[f"h{depth}"][ix] = output[pos]

                hooks.append(net.model.layers[depth - 1].register_forward_hook(store))
        try:
            tensors[names[-1]][ix] = net.model(ids, use_cache=False).last_hidden_state[pos]
        finally:
            for handle in hooks:
                handle.remove()
        if step % 10 == 0:
            print(group, who, step, round(monotonic() - start, 1), flush=True)
    if who == "parent":
        assert torch.equal(net.model.norm(tensors["h30"]), tensors["base"])
    hashes = {}
    for name, value in tensors.items():
        assert torch.isfinite(value).all()
        f = S / f"{group}-{name}.npy"
        np.save(f, value.numpy())
        hashes[f.name] = sha(f)
    put(
        path,
        {
            "samples": sha(S / "samples.json"),
            "code": sha(__file__),
            "protocol": sha(HERE / "protocol.json"),
            "parent": PIN,
            "hashes": hashes,
        },
    )
    print("Captured", group, who, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    S.mkdir(parents=True, exist_ok=True)
    sample()
    parent = student()[0]
    for group in ("wiki_fit", "wiki_dev", "wiki_test", "chat_F"):
        capture(group, "parent", parent)
    del parent
    dense = teacher()
    for group in ("wiki_fit", "wiki_dev", "wiki_test", "chat_F"):
        capture(group, "teacher", dense)
