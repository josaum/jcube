"""Score frozen heads after the latent-only decision is locked."""

from collections import defaultdict
from time import monotonic

import numpy as np
import torch
from evaluate import decision
from sed11.common import load, put, sha
from sed11.data import student, teacher

from data import S


@torch.inference_mode()
def evaluate(group, d, teacher_head, student_head):
    meta = load(S / f"{group}-scores.json")
    assert meta["decision"] == sha(S / "decision.json")
    records = load(S / "samples.json")[group]
    target = torch.from_numpy(np.load(S / f"{group}-target.npy")).reshape(-1, 576)
    labels = torch.tensor([r["tokens"][-48:] for r in records], dtype=torch.long).flatten()
    names = {"base": "base"}
    names.update({t: f"{t}-{v['loss']}-{v['seed']}" for t, v in d["choices"].items()})
    states = {}
    for name, label in names.items():
        path = S / f"{group}-picked-{label}.npy"
        assert meta["picked"][label] == sha(path)
        states[name] = torch.from_numpy(np.load(path, mmap_mode="c"))
    ids = np.linspace(0, len(labels) - 1, 8, dtype=int)
    samples = {"ids": ids}
    samples.update({k: np.empty((len(ids), 49152), np.float32) for k in ("teacher", *states)})
    values = defaultdict(list)
    start = monotonic()
    for offset in range(0, len(labels), 192):
        sl = slice(offset, offset + 192)
        found = np.flatnonzero((ids >= offset) & (ids < offset + 192))
        reference_logits = target[sl] @ teacher_head.T
        if len(found):
            samples["teacher"][found] = reference_logits[ids[found] - offset].numpy()
        ref = torch.log_softmax(reference_logits, 1, dtype=torch.float64)
        probabilities = ref.exp()
        gold = labels[sl, None]
        values["teacher__nll"].append(-ref.gather(1, gold).squeeze(-1).numpy())
        values["teacher__top"].append(ref.argmax(1).numpy().astype("<i4"))
        for name, hidden in states.items():
            logits = hidden[sl] @ student_head.T
            if len(found):
                samples[name][found] = logits[ids[found] - offset].numpy()
            logq = torch.log_softmax(logits, 1, dtype=torch.float64)
            values[name + "__nll"].append(-logq.gather(1, gold).squeeze(-1).numpy())
            values[name + "__top"].append(logq.argmax(1).numpy().astype("<i4"))
            values[name + "__kl"].append((probabilities * (ref - logq)).sum(1).numpy())
        if offset % 3072 == 0:
            print(group, offset, round(monotonic() - start, 1), flush=True)
    arrays = {k: np.concatenate(v).reshape(len(records), 48) for k, v in values.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez_compressed(S / f"{group}-language.npz", **arrays)
    np.savez_compressed(S / f"{group}-logits.npz", **samples)
    put(
        S / f"{group}-language.json",
        {
            "decision": sha(S / "decision.json"),
            "names": names,
            "samples": sha(S / "samples.json"),
            "data": sha(S / f"{group}-language.npz"),
            "logits": sha(S / f"{group}-logits.npz"),
            "code": sha(__file__),
        },
    )
    print("Language complete", group, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    d = decision()
    teacher_head = teacher().lm_head.weight
    student_head = student()[0].lm_head.weight
    assert teacher_head.shape == student_head.shape == (49152, 576)
    for group in ("chat_F", "wiki_test"):
        evaluate(group, d, teacher_head, student_head)
