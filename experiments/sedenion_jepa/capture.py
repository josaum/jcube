"""Capture fresh teacher and student states for an uninspected held-out chat sample."""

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
S = ROOT / "scratch/sed14"
SIZE = 192


def sample():
    old = load(ROOT / "scratch/sed13/D.json")
    requests, prefixes, answers = excluded()
    requests.update(r[0] for r in old)
    prefixes.update(r[4] for r in old)
    answers.update(r[5] for r in old)
    path = SOURCE / "chat.parquet"
    assert sha(path) == load(ROOT / "sed8/inputs.json")[path.name]["sha256"]
    tokenizer = AutoTokenizer.from_pretrained(SOURCE / "teacher", local_files_only=True)
    rows = pq.read_table(path, columns=["messages"]).column(0)
    order = sorted((digest(("sed14-jcube-E/" + r[0]["content"].as_py()).encode()), i) for i, r in enumerate(rows))
    records = []
    for rank, index in order:
        msg = rows[index].as_py()
        if len(msg) < 2 or [m["role"] for m in msg[:2]] != ["user", "assistant"]:
            continue
        request = msg[0]["content"]
        if not request or key(request) in requests:
            continue
        stem = tokenizer.apply_chat_template(
            [{"role": "user", "content": request}], add_generation_prompt=True, tokenize=False
        )
        prefix = tokenizer.encode(stem, add_special_tokens=False, verbose=False)
        if not 17 <= len(prefix) <= 128:
            continue
        joined = tokenizer.encode(stem + msg[1]["content"], add_special_tokens=False, verbose=False)
        if joined[: len(prefix)] != prefix or len(joined) < len(prefix) + 48:
            continue
        answer = joined[len(prefix) : len(prefix) + 48]
        ph = digest(np.asarray(prefix, "<i4").tobytes())
        ah = digest(np.asarray(answer, "<i4").tobytes())
        if ph in prefixes or ah in answers:
            continue
        requests.add(key(request))
        prefixes.add(ph)
        answers.add(ah)
        records.append([key(request), index, len(prefix), rank, ph, ah, prefix + answer])
        if len(records) == SIZE:
            break
    assert len(records) == SIZE
    lock(S / "E.json", records)
    print("Sample E", len(records), sha(S / "E.json"), flush=True)


@torch.inference_mode()
def capture(who, net):
    names = ["target"] if who == "teacher" else ["h10", "h20", "h30", "base"]
    path = S / (who + "-E.json")
    if path.exists():
        info = load(path)
        assert info["sample"] == sha(S / "E.json")
        assert all(sha(S / name) == h for name, h in info["hashes"].items())
        return
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    states = {k: torch.empty(SIZE, 48, 576) for k in names}
    seq = [r[-1] for r in load(S / "E.json")]
    start = monotonic()
    for step, (ix, ids, pos) in enumerate(batches(seq)):
        hooks = []
        if who == "parent":
            for depth in (10, 20, 30):

                def store(_module, _args, out, depth=depth, ix=ix, pos=pos):
                    states[f"h{depth}"][ix] = out[pos]

                hooks.append(net.model.layers[depth - 1].register_forward_hook(store))
        try:
            states[names[-1]][ix] = net.model(ids, use_cache=False).last_hidden_state[pos]
        finally:
            for hook in hooks:
                hook.remove()
        if step % 5 == 0:
            print(who, step, round(monotonic() - start, 1), flush=True)
    if who == "parent":
        assert torch.equal(net.model.norm(states["h30"]), states["base"])
    hashes = {}
    for name, data in states.items():
        assert torch.isfinite(data).all()
        file = S / f"E-{name}.npy"
        np.save(file, data.numpy())
        hashes[file.name] = sha(file)
    put(
        path,
        {
            "sample": sha(S / "E.json"),
            "source_code": sha(__file__),
            "protocol": sha(HERE / "protocol.json"),
            "parent": PIN,
            "hashes": hashes,
        },
    )
    print("Captured", who, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    S.mkdir(parents=True, exist_ok=True)
    sample()
    model = student()[0]
    capture("parent", model)
    del model
    capture("teacher", teacher())
