"""Fit and lock balanced chat/prose candidates using latent development errors."""

import argparse
import math
from time import monotonic

import numpy as np
import torch
from sed11.common import ROOT, load, lock, put, sha
from sed11.trial import error, last
from sed13.fit import BASE, BATCH
from sed13.operator import count

from data import HERE, S, get_covariance, mixed
from experiments.sedenion_jepa.model import build_regularizer, correction, penalty
from experiments.sedenion_jepa.temporal import normalized_pair_change

TOPOLOGIES = ("ordered", "split", "random", "static")
LOSSES = ("state", "motion", "cov", "sac")
SEEDS = tuple(range(5))
EPOCHS = 8
JOBS = [(top, loss, seed) for seed in SEEDS for top in TOPOLOGIES for loss in LOSSES]


def pins():
    files = [HERE / n for n in ("protocol.json", "capture.py", "data.py", "train.py")]
    files += [ROOT / "jcube/experiments/sedenion_jepa" / n for n in ("model.py", "temporal.py")]
    files += [ROOT / "jcube/event_jepa_cube/regularizers.py"]
    files += [ROOT / "sed13" / n for n in ("operator.py", "fit.py", "capture.py")]
    files += [ROOT / "scratch/sed11" / n for n in ("teacher-fit.json", "teacher-dev.json", "gamma.npy")]
    files += [ROOT / "scratch/sed13" / n for n in ("fit-parent.json", "dev-parent.json")]
    files += [
        S / n
        for n in (
            "samples.json",
            "covariance.json",
            "covariance.npz",
            "wiki_fit-parent.json",
            "wiki_fit-teacher.json",
            "wiki_dev-parent.json",
            "wiki_dev-teacher.json",
        )
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


@torch.no_grad()
def score(ds, forward):
    values = []
    for batch in zip(*(x.split(BATCH) for x in ds), strict=True):
        values.append(error(forward(batch), batch[-1]).double())
    return float(torch.cat(values).mean())


def optimize(train, devs, baseline, basis, eig_weights, top, loss_kind, seed):
    rng = torch.Generator().manual_seed(112700 + seed)
    raw = torch.zeros(count("chain_32"))
    raw[:BASE] = torch.randn(BASE, generator=rng)
    raw[BASE // 2 : BASE] *= 0.01
    scale = torch.ones_like(raw)
    scale[BASE // 2 : BASE] = 0.012
    scale[BASE : BASE + 6 * 31] = 0.10
    scale[BASE + 6 * 31 :] = 0.20
    raw.requires_grad_()
    opt = torch.optim.AdamW([raw], lr=0.04, betas=(0.9, 0.995), eps=1e-9, weight_decay=0.01)
    regularizer = build_regularizer("sac", seed) if loss_kind == "sac" else None
    history, choices, auxiliary = [], [], []
    for epoch in range(EPOCHS):
        opt.param_groups[0]["lr"] = 0.006 + 0.034 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
        penalties = []
        for ids in torch.randperm(len(train[-1]), generator=rng).split(BATCH):
            batch = tuple(v.index_select(0, ids) for v in train)
            opt.zero_grad(set_to_none=True)
            predicted, z = correction(batch, raw * scale, top, seed)
            base = error(predicted, batch[-1]).mean()
            if loss_kind == "motion":
                valid = ids.remainder(48) != 47
                next_batch = tuple(v.index_select(0, ids[valid] + 1) for v in train)
                next_predicted, _ = correction(next_batch, raw * scale, top, seed)
                extra = normalized_pair_change(
                    predicted[valid], next_predicted, batch[-1][valid], next_batch[-1]
                ).mean()
                objective = base + 0.1 * extra
            elif loss_kind == "cov":
                residual = predicted - batch[-1]
                weighted = ((residual @ basis).square() * eig_weights).sum(-1)
                extra = (weighted / batch[-1].square().sum(-1).clamp_min(1e-12)).mean()
                objective = base + 0.5 * extra
            elif loss_kind == "sac":
                extra = penalty(regularizer, z)
                objective = base + 1e-5 * extra
            else:
                extra, objective = base.new_zeros(()), base
            if not torch.isfinite(objective):
                raise ValueError(f"non-finite objective: {top}/{loss_kind}/{seed}")
            objective.backward()
            opt.step()
            penalties.append(float(extra.detach()))
        w = (raw.detach() * scale).half()
        dev_values = [score(ds, lambda b, current=w: correction(b, current.float(), top, seed)[0]) for ds in devs]
        ratios = [value / base for value, base in zip(dev_values, baseline, strict=True)]
        history.append({"chat": dev_values[0], "prose": dev_values[1], "worst_ratio": max(ratios)})
        choices.append(w.numpy().copy())
        auxiliary.append(float(np.mean(penalties)))
    chosen = min(range(EPOCHS), key=lambda i: history[i]["worst_ratio"])
    return choices[chosen], history, auxiliary, chosen + 1


def run(worker, total):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not 0 <= worker < total:
        raise ValueError("invalid worker")
    (S / "fits").mkdir(exist_ok=True, parents=True)
    current_pins = pins()
    train_domains, devs = mixed("fit"), mixed("dev")
    train = tuple(torch.cat((a, b), dim=0) for a, b in zip(*train_domains, strict=True))
    baseline = [score(ds, lambda b: last(b[-2])) for ds in devs]
    basis, eig_weights = get_covariance()
    for top, loss_kind, seed in JOBS[worker::total]:
        name = f"{top}-{loss_kind}-{seed}"
        info, path = S / "fits" / f"{name}.json", S / "fits" / f"{name}.npz"
        if info.exists():
            obj = load(info)
            assert obj["pins"] == current_pins and obj["weights"] == sha(path)
            continue
        start = monotonic()
        weights, history, auxiliary, chosen = optimize(train, devs, baseline, basis, eig_weights, top, loss_kind, seed)
        np.savez(path, weights=weights)
        put(
            info,
            {
                "topology": top,
                "loss": loss_kind,
                "seed": seed,
                "baseline": baseline,
                "history": history,
                "auxiliary": auxiliary,
                "epoch": chosen,
                "weights": sha(path),
                "pins": current_pins,
            },
        )
        print(name, history[chosen - 1], round(monotonic() - start, 1), flush=True)


def select():
    records = {}
    current_pins = pins()
    for top, loss_kind, seed in JOBS:
        name = f"{top}-{loss_kind}-{seed}"
        rec = load(S / "fits" / f"{name}.json")
        assert rec["pins"] == current_pins and rec["weights"] == sha(S / "fits" / f"{name}.npz")
        records[name] = rec
    choices = {}
    for top in TOPOLOGIES:
        values = {
            kind: float(
                np.mean([min(x["worst_ratio"] for x in records[f"{top}-{kind}-{s}"]["history"]) for s in SEEDS])
            )
            for kind in LOSSES
        }
        chosen_loss = min(LOSSES, key=lambda k: values[k])
        chosen_seed = min(
            SEEDS, key=lambda s: min(x["worst_ratio"] for x in records[f"{top}-{chosen_loss}-{s}"]["history"])
        )
        choices[top] = {"loss": chosen_loss, "seed": chosen_seed, "scores": values}
    best = min(TOPOLOGIES, key=lambda t: choices[t]["scores"][choices[t]["loss"]])
    if choices[best]["scores"][choices[best]["loss"]] >= 1:
        best = "base"
    record = {
        "selected": best,
        "choices": choices,
        "pins": current_pins,
        "weights": {name: rec["weights"] for name, rec in records.items()},
        "baseline": records["ordered-state-0"]["baseline"],
        "sample": sha(S / "samples.json"),
    }
    lock(S / "decision.json", record)
    print("Locked", best, choices.get(best), sha(S / "decision.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    select() if args.select else run(args.worker, args.total)
