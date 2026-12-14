"""Score the separately locked temporal-loss follow-up."""

import numpy as np
import torch
from evaluate import dataset, decision
from model import correction
from sed11.common import load, put, sha
from sed11.trial import error
from sed13.fit import BATCH
from temporal_train import pins
from train import SEEDS, S


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    decision()
    locked = load(S / "temporal-decision.json")
    assert locked["pins"] == pins() and locked["main_decision"] == sha(S / "decision.json")
    assert locked["sample"] == sha(S / "E.json")
    for group in ("E", "wiki"):
        data = dataset(group)
        (S / f"{group}-scores").mkdir(exist_ok=True, parents=True)
        for seed in SEEDS:
            path = S / "temporal" / f"{seed}.npz"
            assert sha(path) == locked["weights"][seed]
            with np.load(path) as f:
                w = torch.from_numpy(f["weights"].astype("float32"))
            losses, outputs = [], []
            for batch in zip(*(x.split(BATCH) for x in data), strict=True):
                pred, _ = correction(batch, w, "ordered", seed)
                losses.append(error(pred, batch[-1]).cpu())
                if group == "E" and seed == locked["seed"]:
                    outputs.append(pred.cpu())
            out = torch.cat(losses).reshape(192, 48).numpy()
            assert np.isfinite(out).all()
            np.save(S / f"{group}-scores" / f"temporal-{seed}.npy", out)
            if outputs:
                np.save(S / f"picked-temporal-{seed}.npy", torch.cat(outputs).numpy())
            print(group, "temporal", seed, float(out.mean()), flush=True)
    files = {
        f"{group}-{seed}": sha(S / f"{group}-scores" / f"temporal-{seed}.npy")
        for group in ("E", "wiki")
        for seed in SEEDS
    }
    picked = f"temporal-{locked['seed']}"
    put(
        S / "temporal-scores.json",
        {
            "decision": sha(S / "temporal-decision.json"),
            "files": files,
            "picked": picked,
            "picked_hash": sha(S / f"picked-{picked}.npy"),
        },
    )


if __name__ == "__main__":
    main()
