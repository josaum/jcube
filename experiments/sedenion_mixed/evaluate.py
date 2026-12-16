"""Evaluate every locked candidate on fresh chat and recognized prose titles."""

import argparse
from time import monotonic

import numpy as np
import torch
from sed11.common import load, put, sha
from sed11.trial import error
from sed13.fit import BATCH
from train import JOBS, pins

from data import S, captured
from experiments.sedenion_jepa.model import correction, last


def decision():
    d = load(S / "decision.json")
    assert d["pins"] == pins() and d["sample"] == sha(S / "samples.json")
    for name, checksum in d["weights"].items():
        assert sha(S / "fits" / f"{name}.npz") == checksum
    return d


@torch.inference_mode()
def run(group, worker, total):
    if group not in ("chat_F", "wiki_test") or not 0 <= worker < total:
        raise ValueError("invalid group or worker")
    torch.set_num_threads(1)
    d = decision()
    data = captured(group)
    size = len(data[-1]) // 48
    folder = S / f"{group}-scores"
    folder.mkdir(exist_ok=True, parents=True)
    start = monotonic()

    def score(name, forward, chosen=False):
        losses, outputs = [], []
        for batch in zip(*(x.split(BATCH) for x in data), strict=True):
            predicted = forward(batch)
            losses.append(error(predicted, batch[-1]).cpu())
            if chosen:
                outputs.append(predicted.cpu())
        values = torch.cat(losses).reshape(size, 48).numpy()
        assert np.isfinite(values).all()
        np.save(folder / f"{name}.npy", values)
        if outputs:
            np.save(S / f"{group}-picked-{name}.npy", torch.cat(outputs).numpy())

    if worker == 0:
        score("base", lambda b: last(b[-2]), chosen=True)
    for top, loss_kind, seed in JOBS[worker::total]:
        name = f"{top}-{loss_kind}-{seed}"
        with np.load(S / "fits" / f"{name}.npz") as f:
            weights = torch.from_numpy(f["weights"].astype("float32"))
        selected = d["choices"][top]
        chosen = (loss_kind, seed) == (selected["loss"], selected["seed"])
        score(name, lambda b, w=weights, t=top, s=seed: correction(b, w, t, s)[0], chosen)
        print(group, name, round(monotonic() - start, 1), flush=True)
    put(
        folder / f"worker-{worker}.json",
        {
            "decision": sha(S / "decision.json"),
            "code": sha(__file__),
            "names": [f"{t}-{loss}-{seed}" for t, loss, seed in JOBS[worker::total]],
        },
    )


def collect(group, total):
    d = decision()
    folder = S / f"{group}-scores"
    for worker in range(total):
        assert load(folder / f"worker-{worker}.json") == {
            "decision": sha(S / "decision.json"),
            "code": sha(__file__),
            "names": [f"{t}-{loss}-{seed}" for t, loss, seed in JOBS[worker::total]],
        }
    scores = {"base": sha(folder / "base.npy")}
    scores.update({f"{t}-{loss}-{seed}": sha(folder / f"{t}-{loss}-{seed}.npy") for t, loss, seed in JOBS})
    names = ["base", *[f"{top}-{v['loss']}-{v['seed']}" for top, v in d["choices"].items()]]
    picked = {name: sha(S / f"{group}-picked-{name}.npy") for name in names}
    put(S / f"{group}-scores.json", {"decision": sha(S / "decision.json"), "scores": scores, "picked": picked})
    print("Collected", group, len(scores), "score files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("chat_F", "wiki_test"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    collect(args.group, args.total) if args.collect else run(args.group, args.worker, args.total)
