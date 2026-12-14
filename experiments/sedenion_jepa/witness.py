"""Create and independently replay a small held-out numerical witness."""

import json

import numpy as np
from evaluate import decision
from reference import corrected
from sed11.common import ROOT
from train import S


def make():
    d = decision()
    witness = {k: np.load(S / f"E-{k}.npy").reshape(-1, 576)[:12].copy() for k in ("h10", "h20", "h30")}
    witness["gamma"] = np.load(ROOT / "scratch/sed11/gamma.npy").copy()
    for topology in ("ordered", "split", "random", "static"):
        choice = d["choices"][topology]
        seed, reg = choice["seed"], choice["regularizer"]
        name = f"{topology}-{reg}-{seed}"
        with np.load(S / "fits" / f"{name}.npz") as f:
            witness[f"{topology}_weights"] = f["weights"].copy()
        witness[f"{topology}_expected"] = np.load(S / f"picked-{name}.npy")[:12].copy()
        witness[f"{topology}_seed"] = np.asarray(seed)
    np.savez_compressed(S / "witness.npz", **witness)
    print(json.dumps(replay(S / "witness.npz"), indent=2))


def replay(path):
    errors = {}
    with np.load(path) as witness:
        for topology in ("ordered", "split", "random", "static"):
            expected = witness[f"{topology}_expected"]
            got = corrected(
                witness[f"{topology}_weights"],
                topology,
                int(witness[f"{topology}_seed"]),
                witness["h10"],
                witness["h20"],
                witness["h30"],
                witness["gamma"],
            )
            np.testing.assert_allclose(got, expected, atol=1e-5, rtol=2e-5)
            errors[topology] = float(np.max(np.abs(got - expected)))
    return errors


if __name__ == "__main__":
    make()
