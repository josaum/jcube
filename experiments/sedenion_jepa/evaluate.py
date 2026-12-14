"""Score all locked arms, retaining per-conversation errors and picked states."""

import argparse
from time import monotonic

import numpy as np
import torch
from model import correction, last, mlp_forward
from sed11.common import load, put, sha
from sed11.trial import error
from sed13.fit import BATCH, data
from sed13.operator import operands
from train import JOBS, S, load_mlp, provenance


def decision():
    result = load(S / "decision.json")
    assert result["pins"] == provenance() and result["sample"] == sha(S / "E.json")
    for name, checksum in result["files"].items():
        assert sha(S / "fits" / f"{name}.npz") == checksum
    return result


def dataset(group):
    if group == "wiki":
        return data("wiki")
    if group != "E":
        raise ValueError(group)
    for who in ("parent", "teacher"):
        rec = load(S / f"{who}-E.json")
        assert rec["sample"] == sha(S / "E.json")
        assert all(sha(S / name) == checksum for name, checksum in rec["hashes"].items())

    def read(name):
        return torch.from_numpy(np.load(S / f"E-{name}.npy")).reshape(-1, 576)

    h10, h20, h30, base, target = (read(k) for k in ("h10", "h20", "h30", "base", "target"))
    assert torch.equal(last(h30), base)
    return (*operands(h10, h20, h30), h30, target)


@torch.inference_mode()
def run(group, worker, total):
    assert 0 <= worker < total
    torch.set_num_threads(1)
    d = decision()
    samples = dataset(group)
    folder = S / f"{group}-scores"
    folder.mkdir(exist_ok=True)
    start = monotonic()

    def score(name, fn, picked=False):
        losses, predictions = [], []
        for chunk in zip(*(x.split(BATCH) for x in samples), strict=True):
            pred = fn(chunk)
            losses.append(error(pred, chunk[-1]).cpu())
            if picked and group == "E":
                predictions.append(pred.cpu())
        vals = torch.cat(losses).view(192, 48).numpy()
        assert np.isfinite(vals).all()
        np.save(folder / f"{name}.npy", vals)
        if predictions:
            np.save(S / f"picked-{name}.npy", torch.cat(predictions).numpy())

    if worker == 0:
        score("base", lambda batch: last(batch[-2]), picked=True)
    for topology, reg, seed in JOBS[worker::total]:
        name = f"{topology}-{reg}-{seed}"
        with np.load(S / "fits" / f"{name}.npz") as f:
            arrays = {k: f[k] for k in f}
        choice = d["choices"][topology]
        picked = (reg, seed) == (choice["regularizer"], choice["seed"])
        if topology == "mlp":
            net = load_mlp(arrays)
            score(name, lambda batch, current=net: mlp_forward(batch, current), picked)
        else:
            w = torch.from_numpy(arrays["weights"].astype("float32"))
            score(
                name, lambda batch, current=w, kind=topology, sd=seed: correction(batch, current, kind, sd)[0], picked
            )
        print(group, name, round(monotonic() - start, 2), flush=True)
    put(
        folder / f"worker-{worker}.json",
        {
            "decision": sha(S / "decision.json"),
            "script": sha(__file__),
            "names": [f"{t}-{r}-{seed}" for t, r, seed in JOBS[worker::total]],
        },
    )


def collect(group, total):
    d = decision()
    folder = S / f"{group}-scores"
    for worker in range(total):
        assert load(folder / f"worker-{worker}.json") == {
            "decision": sha(S / "decision.json"),
            "script": sha(__file__),
            "names": [f"{t}-{r}-{seed}" for t, r, seed in JOBS[worker::total]],
        }
    files = {"base": sha(folder / "base.npy")}
    files.update({f"{t}-{r}-{s}": sha(folder / f"{t}-{r}-{s}.npy") for t, r, s in JOBS})
    picked = {}
    if group == "E":
        for name in ("base", *[f"{t}-{v['regularizer']}-{v['seed']}" for t, v in d["choices"].items()]):
            picked[name] = sha(S / f"picked-{name}.npy")
    put(S / f"{group}-scores.json", {"decision": sha(S / "decision.json"), "files": files, "picked": picked})
    print(group, "collected", len(files), "score arrays", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("E", "wiki"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    collect(args.group, args.total) if args.collect else run(args.group, args.worker, args.total)
