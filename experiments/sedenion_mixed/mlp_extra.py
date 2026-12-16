"""Fit a matched-budget JCube MLP as a clearly labeled exploratory control."""

import argparse
import math
from time import monotonic

import numpy as np
import torch
from sed11.common import load, lock, put, sha
from sed11.trial import error, last
from sed13.fit import BATCH
from train import SEEDS, pins, score

from data import HERE, S, mixed
from event_jepa_cube.hyper_encoder import TemporalJEPAPredictor
from experiments.sedenion_jepa.model import mlp_forward
from experiments.sedenion_jepa.temporal import normalized_pair_change

LOSSES = ("state", "motion")
JOBS = [(loss, seed) for seed in SEEDS for loss in LOSSES]
EPOCHS = 8


def fingerprint():
    return {
        "main": sha(S / "decision.json"),
        "main_pins": pins(),
        "code": sha(__file__),
        "protocol": sha(HERE / "protocol_mlp.json"),
        "jcube_model": sha(HERE.parents[1] / "event_jepa_cube/hyper_encoder.py"),
    }


def model_from_arrays(arrays):
    net = TemporalJEPAPredictor(latent_dim=576, hidden_dim=6)
    net.load_state_dict({k: torch.from_numpy(v.astype("float32")) for k, v in arrays.items()})
    net.eval()
    return net


def fit(train, dev, baseline, loss_kind, seed):
    with torch.random.fork_rng():
        torch.manual_seed(112700 + seed)
        net = TemporalJEPAPredictor(latent_dim=576, hidden_dim=6)
        with torch.no_grad():
            net.net[-1].weight.mul_(0.01)
            net.net[-1].bias.zero_()
    assert sum(p.numel() for p in net.parameters()) == 7500
    rng = torch.Generator().manual_seed(98731 + seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, betas=(0.9, 0.995), eps=1e-9, weight_decay=0.01)
    history, states = [], []
    for epoch in range(EPOCHS):
        opt.param_groups[0]["lr"] = 0.00015 + 0.00085 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
        for ids in torch.randperm(len(train[-1]), generator=rng).split(BATCH):
            batch = tuple(x.index_select(0, ids) for x in train)
            opt.zero_grad(set_to_none=True)
            predicted = mlp_forward(batch, net)
            objective = error(predicted, batch[-1]).mean()
            if loss_kind == "motion":
                mask = ids.remainder(48) != 47
                next_batch = tuple(x.index_select(0, ids[mask] + 1) for x in train)
                next_predicted = mlp_forward(next_batch, net)
                objective = (
                    objective
                    + 0.1
                    * normalized_pair_change(predicted[mask], next_predicted, batch[-1][mask], next_batch[-1]).mean()
                )
            if not torch.isfinite(objective):
                raise ValueError("non-finite MLP objective")
            objective.backward()
            opt.step()
        state = {k: v.detach().half().numpy().copy() for k, v in net.state_dict().items()}
        rounded = model_from_arrays(state)
        scores = [score(ds, lambda batch, model=rounded: mlp_forward(batch, model)) for ds in dev]
        ratios = [value / base for value, base in zip(scores, baseline, strict=True)]
        history.append({"chat": scores[0], "prose": scores[1], "worst_ratio": max(ratios)})
        states.append(state)
    epoch = min(range(EPOCHS), key=lambda k: history[k]["worst_ratio"])
    return states[epoch], history, epoch + 1


def run(worker, total):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not 0 <= worker < total:
        raise ValueError("invalid worker")
    folder = S / "mlp-fits"
    folder.mkdir(exist_ok=True, parents=True)
    fingerprint_now = fingerprint()
    domains, dev = mixed("fit"), mixed("dev")
    train = tuple(torch.cat((a, b), 0) for a, b in zip(*domains, strict=True))
    baseline = [score(ds, lambda b: last(b[-2])) for ds in dev]
    for loss_kind, seed in JOBS[worker::total]:
        key = f"{loss_kind}-{seed}"
        info, path = folder / f"{key}.json", folder / f"{key}.npz"
        if info.exists():
            rec = load(info)
            assert rec["fingerprint"] == fingerprint_now and rec["weights"] == sha(path)
            continue
        start = monotonic()
        params, history, epoch = fit(train, dev, baseline, loss_kind, seed)
        np.savez(path, **params)
        put(
            info,
            {
                "loss": loss_kind,
                "seed": seed,
                "history": history,
                "epoch": epoch,
                "baseline": baseline,
                "fingerprint": fingerprint_now,
                "weights": sha(path),
            },
        )
        print(key, history[epoch - 1], round(monotonic() - start, 1), flush=True)


def select():
    records = {}
    for loss, seed in JOBS:
        key = f"{loss}-{seed}"
        rec = load(S / "mlp-fits" / f"{key}.json")
        assert rec["fingerprint"] == fingerprint() and rec["weights"] == sha(S / "mlp-fits" / f"{key}.npz")
        records[key] = rec
    mean = {
        loss: float(np.mean([min(h["worst_ratio"] for h in records[f"{loss}-{s}"]["history"]) for s in SEEDS]))
        for loss in LOSSES
    }
    best = min(LOSSES, key=lambda k: mean[k])
    seed = min(SEEDS, key=lambda s: min(h["worst_ratio"] for h in records[f"{best}-{s}"]["history"]))
    lock(
        S / "mlp-decision.json",
        {
            "loss": best,
            "seed": seed,
            "scores": mean,
            "fingerprint": fingerprint(),
            "weights": {k: v["weights"] for k, v in records.items()},
        },
    )
    print("Locked exploratory MLP", best, seed, mean, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    select() if args.select else run(args.worker, args.total)
