"""Fit the locally locked Sed14 grid on the existing hidden-state training set."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from model import REGULARIZERS, TOPOLOGIES, build_regularizer, correction, mlp_forward, penalty
from sed11.common import ROOT, lock, put, sha
from sed11.trial import error, last
from sed13.fit import BASE, BATCH, data
from sed13.operator import count

from event_jepa_cube.hyper_encoder import TemporalJEPAPredictor

HERE = Path(__file__).resolve().parent
S = ROOT / "scratch/sed14"
SEEDS = (0, 1, 2)
EPOCHS = 8
JOBS = [(t, r, seed) for seed in SEEDS for t in TOPOLOGIES for r in REGULARIZERS]
JOBS += [("mlp", "none", seed) for seed in SEEDS]


def provenance():
    paths = [HERE / n for n in ("protocol.json", "model.py", "train.py")]
    paths += [ROOT / "jcube/event_jepa_cube" / n for n in ("regularizers.py", "hyper_encoder.py")]
    paths += [ROOT / "sed13" / n for n in ("operator.py", "fit.py", "capture.py")]
    paths += [ROOT / "scratch/sed13" / n for n in ("fit-parent.json", "dev-parent.json")]
    paths += [ROOT / "scratch/sed11" / n for n in ("teacher-fit.json", "teacher-dev.json", "gamma.npy")]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


@torch.no_grad()
def validation(dataset, fn):
    errors = []
    for chunk in zip(*(x.split(BATCH) for x in dataset), strict=True):
        errors.append(error(fn(chunk), chunk[-1]).double())
    return float(torch.cat(errors).mean())


def structured(train, dev, topology, reg, seed):
    rng = torch.Generator().manual_seed(112700 + seed)
    n = count("chain_32")
    raw = torch.zeros(n)
    raw[:BASE] = torch.randn(BASE, generator=rng)
    raw[BASE // 2 : BASE] *= 0.01
    scale = torch.ones_like(raw)
    scale[BASE // 2 : BASE] = 0.012
    scale[BASE : BASE + 6 * 31] = 0.10
    scale[BASE + 6 * 31 :] = 0.20
    raw.requires_grad_()
    opt = torch.optim.AdamW([raw], lr=0.04, betas=(0.9, 0.995), eps=1e-9, weight_decay=0.01)
    regularizer = build_regularizer(reg, seed)
    history, choices, mean_penalties = [], [], []
    for epoch in range(EPOCHS):
        opt.param_groups[0]["lr"] = 0.006 + 0.034 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
        penalties = []
        for ids in torch.randperm(len(train[-1]), generator=rng).split(BATCH):
            batch = tuple(v.index_select(0, ids) for v in train)
            opt.zero_grad(set_to_none=True)
            prediction, z = correction(batch, raw * scale, topology, seed)
            reg_loss = penalty(regularizer, z)
            loss = error(prediction, batch[-1]).mean() + REGULARIZERS[reg] * reg_loss
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite training loss in {topology}/{reg}/{seed}")
            loss.backward()
            opt.step()
            penalties.append(float(reg_loss.detach()))
        w = (raw.detach() * scale).half()
        val = validation(dev, lambda b, current=w: correction(b, current.float(), topology, seed)[0])
        if not math.isfinite(val):
            raise ValueError("non-finite validation loss")
        history.append(val)
        choices.append(w.numpy().copy())
        mean_penalties.append(float(np.mean(penalties)))
    return {"weights": choices[int(np.argmin(history))]}, history, mean_penalties


def mlp(train, dev, seed):
    with torch.random.fork_rng():
        torch.manual_seed(112700 + seed)
        model = TemporalJEPAPredictor(latent_dim=576, hidden_dim=6)
        with torch.no_grad():
            model.net[-1].weight.mul_(0.01)
            model.net[-1].bias.zero_()
    assert sum(p.numel() for p in model.parameters()) == 7500
    rng = torch.Generator().manual_seed(98731 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.995), eps=1e-9, weight_decay=0.01)
    history, choices = [], []
    for epoch in range(EPOCHS):
        opt.param_groups[0]["lr"] = 0.00015 + 0.00085 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
        for ids in torch.randperm(len(train[-1]), generator=rng).split(BATCH):
            batch = tuple(v.index_select(0, ids) for v in train)
            opt.zero_grad(set_to_none=True)
            loss = error(mlp_forward(batch, model), batch[-1]).mean()
            if not torch.isfinite(loss):
                raise ValueError("non-finite MLP loss")
            loss.backward()
            opt.step()
        state = {k: v.detach().half().numpy().copy() for k, v in model.state_dict().items()}
        rounded = load_mlp(state)
        history.append(validation(dev, lambda b, current=rounded: mlp_forward(b, current)))
        choices.append(state)
    return choices[int(np.argmin(history))], history, []


def load_mlp(arrays):
    model = TemporalJEPAPredictor(latent_dim=576, hidden_dim=6)
    model.load_state_dict({k: torch.from_numpy(np.asarray(v).astype("float32")) for k, v in arrays.items()})
    model.eval()
    return model


def run(worker, total):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert 0 <= worker < total
    folder = S / "fits"
    folder.mkdir(exist_ok=True, parents=True)
    pins = provenance()
    train_data, dev = data("fit"), data("dev")
    for topology, reg, seed in JOBS[worker::total]:
        name = f"{topology}-{reg}-{seed}"
        info, checkpoint = folder / (name + ".json"), folder / (name + ".npz")
        if info.exists():
            rec = json.loads(info.read_text())
            assert rec["pins"] == pins and rec["weights"] == sha(checkpoint)
            continue
        start = monotonic()
        values, hist, penalties = (
            mlp(train_data, dev, seed) if topology == "mlp" else structured(train_data, dev, topology, reg, seed)
        )
        np.savez(checkpoint, **values)
        put(
            info,
            {
                "topology": topology,
                "regularizer": reg,
                "seed": seed,
                "history": hist,
                "mean_penalties": penalties,
                "epoch": int(np.argmin(hist)) + 1,
                "weights": sha(checkpoint),
                "pins": pins,
            },
        )
        print(name, min(hist), round(monotonic() - start, 2), flush=True)


def select():
    pins = provenance()
    records = {}
    for t, r, seed in JOBS:
        name = f"{t}-{r}-{seed}"
        obj = json.loads((S / "fits" / (name + ".json")).read_text())
        assert obj["pins"] == pins and obj["weights"] == sha(S / "fits" / (name + ".npz"))
        records[name] = obj
    choices = {}
    for topology in TOPOLOGIES:
        mean_dev = {
            reg: float(np.mean([min(records[f"{topology}-{reg}-{seed}"]["history"]) for seed in SEEDS]))
            for reg in REGULARIZERS
        }
        reg = min(mean_dev, key=mean_dev.get)
        seed = min(SEEDS, key=lambda s: min(records[f"{topology}-{reg}-{s}"]["history"]))
        choices[topology] = {"regularizer": reg, "seed": seed, "mean_development": mean_dev}
    selected = min(choices, key=lambda t: choices[t]["mean_development"][choices[t]["regularizer"]])
    dev = data("dev")
    baseline_development = validation(dev, lambda b: last(b[-2]))
    if baseline_development <= choices[selected]["mean_development"][choices[selected]["regularizer"]]:
        selected = "base"
    choices["mlp"] = {"regularizer": "none", "seed": min(SEEDS, key=lambda s: min(records[f"mlp-none-{s}"]["history"]))}
    frozen = {
        "choices": choices,
        "selected_structured": selected,
        "baseline_development": baseline_development,
        "pins": pins,
        "sample": sha(S / "E.json"),
        "files": {k: v["weights"] for k, v in records.items()},
    }
    lock(S / "decision.json", frozen)
    print("Locked selection", selected, choices.get(selected), sha(S / "decision.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    select() if args.select else run(args.worker, args.total)
