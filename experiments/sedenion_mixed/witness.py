"""Independently replay selected topologies on both held-out domains."""

import json

import numpy as np
from data import S
from evaluate import decision
from sed11.common import ROOT

from experiments.sedenion_jepa.reference import corrected


def make():
    d = decision()
    saved = {"gamma": np.load(ROOT / "scratch/sed11/gamma.npy").copy()}
    for group in ("chat_F", "wiki_test"):
        for key in ("h10", "h20", "h30"):
            saved[f"{group}_{key}"] = np.load(S / f"{group}-{key}.npy").reshape(-1, 576)[:8].copy()
        for topology, choice in d["choices"].items():
            name = f"{topology}-{choice['loss']}-{choice['seed']}"
            with np.load(S / "fits" / f"{name}.npz") as f:
                saved[f"{topology}_weights"] = f["weights"].copy()
            saved[f"{topology}_seed"] = np.asarray(choice["seed"])
            saved[f"{group}_{topology}_expected"] = np.load(S / f"{group}-picked-{name}.npy")[:8].copy()
    np.savez_compressed(S / "witness.npz", **saved)
    print(json.dumps(replay(S / "witness.npz"), indent=2), flush=True)


def replay(path):
    result = {}
    with np.load(path) as w:
        for group in ("chat_F", "wiki_test"):
            for topology in ("ordered", "split", "random", "static"):
                y = corrected(
                    w[f"{topology}_weights"],
                    topology,
                    int(w[f"{topology}_seed"]),
                    w[f"{group}_h10"],
                    w[f"{group}_h20"],
                    w[f"{group}_h30"],
                    w["gamma"],
                )
                target = w[f"{group}_{topology}_expected"]
                np.testing.assert_allclose(y, target, rtol=2e-5, atol=1e-5)
                result[f"{group}_{topology}"] = float(np.max(np.abs(y - target)))
    return result


if __name__ == "__main__":
    make()
