"""Evaluate selected checkpoints with the unchanged teacher and student heads."""

from collections import defaultdict
from time import monotonic

import numpy as np
import torch
from evaluate import decision
from sed11.common import load, put, sha
from sed11.data import student, teacher
from train import S


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    d = decision()
    scores = load(S / "E-scores.json")
    assert scores["decision"] == sha(S / "decision.json")
    target = torch.from_numpy(np.load(S / "E-target.npy")).reshape(-1, 576)
    rows = load(S / "E.json")
    labels = torch.tensor([r[-1][-48:] for r in rows], dtype=torch.long).flatten()
    picked = {"base": "base"}
    picked.update({t: f"{t}-{v['regularizer']}-{v['seed']}" for t, v in d["choices"].items()})
    temporal = load(S / "temporal-scores.json")
    assert temporal["decision"] == sha(S / "temporal-decision.json")
    picked["temporal"] = temporal["picked"]
    regularizers = load(S / "regularizer-heads.json")
    assert regularizers["decision"] == sha(S / "decision.json")
    picked.update({f"ordered_{reg}_0": f"ordered-{reg}-0" for reg in ("norm", "weak", "sac")})
    states = {}
    for name, file in picked.items():
        path = S / f"picked-{file}.npy"
        if name == "temporal":
            expected = temporal["picked_hash"]
        elif name.startswith("ordered_"):
            expected = regularizers["files"][name.split("_")[1]]
        else:
            expected = scores["picked"][file]
        assert expected == sha(path)
        states[name] = torch.from_numpy(np.load(path, mmap_mode="c"))
    teacher_head = teacher().lm_head.weight
    student_head = student()[0].lm_head.weight
    assert teacher_head.shape == student_head.shape == (49152, 576)
    indices = np.linspace(0, len(labels) - 1, 8, dtype=int)
    examples = {"ids": indices}
    examples.update({k: np.empty((len(indices), 49152), np.float32) for k in ("teacher", *states)})
    values = defaultdict(list)
    start = monotonic()
    for offset in range(0, len(labels), 192):
        sl = slice(offset, offset + 192)
        subset = np.flatnonzero((indices >= offset) & (indices < offset + 192))
        gold = labels[sl, None]
        t = target[sl] @ teacher_head.T
        if len(subset):
            examples["teacher"][subset] = t[indices[subset] - offset].numpy()
        reference = torch.log_softmax(t, 1, dtype=torch.float64)
        probability = reference.exp()
        values["teacher__nll"].append(-reference.gather(1, gold).squeeze(-1).numpy())
        values["teacher__top"].append(reference.argmax(1).numpy().astype("<i4"))
        for name, hidden in states.items():
            logits = hidden[sl] @ student_head.T
            if len(subset):
                examples[name][subset] = logits[indices[subset] - offset].numpy()
            logq = torch.log_softmax(logits, 1, dtype=torch.float64)
            values[name + "__kl"].append((probability * (reference - logq)).sum(1).numpy())
            values[name + "__nll"].append(-logq.gather(1, gold).squeeze(-1).numpy())
            values[name + "__top"].append(logq.argmax(1).numpy().astype("<i4"))
        if offset % 3072 == 0:
            print(offset, round(monotonic() - start, 1), flush=True)
    arrays = {k: np.concatenate(v).reshape(len(rows), 48) for k, v in values.items()}
    assert all(np.isfinite(x).all() for x in arrays.values())
    np.savez_compressed(S / "language.npz", **arrays)
    np.savez_compressed(S / "logits.npz", **examples)
    put(
        S / "language.json",
        {
            "decision": sha(S / "decision.json"),
            "sample": sha(S / "E.json"),
            "picked": picked,
            "scores": sha(S / "language.npz"),
            "logits": sha(S / "logits.npz"),
            "script": sha(__file__),
            "temporal_scores": sha(S / "temporal-scores.json"),
            "regularizer_heads": sha(S / "regularizer-heads.json"),
        },
    )
    print("Language diagnostics completed", round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
