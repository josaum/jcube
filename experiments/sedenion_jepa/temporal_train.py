"""Train a position-local adapter with genuine consecutive-change matching."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from model import correction
from sed11.common import ROOT, lock, put, sha
from sed11.trial import error
from sed13.fit import BASE, BATCH, data
from sed13.operator import count
from temporal import normalized_pair_change
from train import EPOCHS, SEEDS, S, provenance, validation

HERE = Path(__file__).resolve().parent


def pins():
    return {
        **provenance(),
        **{
            str(p.relative_to(ROOT)): sha(p)
            for p in (HERE / "protocol_temporal.json", HERE / "temporal.py", HERE / "temporal_train.py")
        },
    }


def run(seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = S / "temporal"
    folder.mkdir(exist_ok=True, parents=True)
    info, path = folder / f"{seed}.json", folder / f"{seed}.npz"
    if info.exists():
        import json

        old = json.loads(info.read_text())
        assert old["pins"] == pins() and old["weights"] == sha(path)
        return
    train, dev = data("fit"), data("dev")
    rng = torch.Generator().manual_seed(112700 + seed)
    raw = torch.zeros(count("chain_32"))
    raw[:BASE] = torch.randn(BASE, generator=rng)
    raw[BASE // 2 : BASE] *= 0.01
    scale = torch.ones_like(raw)
    scale[BASE // 2 : BASE] = 0.012
    scale[BASE : BASE + 6 * 31] = 0.1
    scale[BASE + 6 * 31 :] = 0.2
    raw.requires_grad_()
    opt = torch.optim.AdamW([raw], lr=0.04, betas=(0.9, 0.995), eps=1e-9, weight_decay=0.01)
    history, changes, choices = [], [], []
    for epoch in range(EPOCHS):
        opt.param_groups[0]["lr"] = 0.006 + 0.034 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
        penalties = []
        for ids in torch.randperm(len(train[-1]), generator=rng).split(BATCH):
            batch = tuple(v.index_select(0, ids) for v in train)
            keep = ids.remainder(48) != 47
            next_batch = tuple(v.index_select(0, ids[keep] + 1) for v in train)
            opt.zero_grad(set_to_none=True)
            pred, _ = correction(batch, raw * scale, "ordered", seed)
            next_pred, _ = correction(next_batch, raw * scale, "ordered", seed)
            change = normalized_pair_change(pred[keep], next_pred, batch[-1][keep], next_batch[-1]).mean()
            loss = error(pred, batch[-1]).mean() + 0.1 * change
            if not torch.isfinite(loss):
                raise ValueError("non-finite temporal loss")
            loss.backward()
            opt.step()
            penalties.append(float(change.detach()))
        w = (raw.detach() * scale).half()
        history.append(validation(dev, lambda b, current=w: correction(b, current.float(), "ordered", seed)[0]))
        changes.append(float(np.mean(penalties)))
        choices.append(w.numpy().copy())
    np.savez(path, weights=choices[int(np.argmin(history))])
    put(
        info,
        {
            "seed": seed,
            "history": history,
            "pair_losses": changes,
            "epoch": int(np.argmin(history)) + 1,
            "weights": sha(path),
            "pins": pins(),
        },
    )
    print("temporal", seed, min(history), flush=True)


def select():
    import json

    records = [json.loads((S / "temporal" / f"{seed}.json").read_text()) for seed in SEEDS]
    for seed, r in enumerate(records):
        assert r["pins"] == pins() and r["weights"] == sha(S / "temporal" / f"{seed}.npz")
    chosen = min(SEEDS, key=lambda s: min(records[s]["history"]))
    lock(
        S / "temporal-decision.json",
        {
            "seed": chosen,
            "weights": [r["weights"] for r in records],
            "sample": sha(S / "E.json"),
            "main_decision": sha(S / "decision.json"),
            "pins": pins(),
        },
    )
    print("Temporal selected", chosen, sha(S / "temporal-decision.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    select() if args.select else run(args.seed)
