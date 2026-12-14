"""Prepare same-seed ordered states for an exploratory language diagnostic."""

import numpy as np
import torch
from evaluate import dataset, decision
from model import correction
from sed11.common import put, sha
from sed11.trial import error
from sed13.fit import BATCH
from train import S


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    d = decision()
    assert d["choices"]["ordered"]["seed"] == 0 and d["choices"]["ordered"]["regularizer"] == "none"
    batch_data = dataset("E")
    files = {}
    for reg in ("norm", "weak", "sac"):
        with np.load(S / "fits" / f"ordered-{reg}-0.npz") as f:
            weights = torch.from_numpy(f["weights"].astype("float32"))
        output, losses = [], []
        for chunk in zip(*(x.split(BATCH) for x in batch_data), strict=True):
            pred, _ = correction(chunk, weights, "ordered", 0)
            output.append(pred.cpu())
            losses.append(error(pred, chunk[-1]).cpu())
        recorded = np.load(S / "E-scores" / f"ordered-{reg}-0.npy")
        np.testing.assert_allclose(torch.cat(losses).reshape(192, 48).numpy(), recorded, atol=1e-7, rtol=1e-6)
        path = S / f"picked-ordered-{reg}-0.npy"
        np.save(path, torch.cat(output).numpy())
        files[reg] = sha(path)
    put(
        S / "regularizer-heads.json",
        {
            "decision": sha(S / "decision.json"),
            "files": files,
            "scope": "Exploratory comparison, all ordered products with matched seed zero.",
        },
    )
    print("Prepared matched-seed regularizer states", flush=True)


if __name__ == "__main__":
    main()
