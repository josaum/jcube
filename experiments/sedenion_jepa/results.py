"""Regenerate paired summaries from saved per-token errors and language scores."""

import json
import platform
from math import exp

import numpy as np
from evaluate import decision
from model import REGULARIZERS, TOPOLOGIES
from sed11.common import ROOT, put, sha
from sed11.stats import compare
from train import SEEDS, S

OUT = ROOT / "deliverables/Sed14"


def latent(group, d):
    folder = S / f"{group}-scores"
    meta = json.loads((S / f"{group}-scores.json").read_text())
    assert meta["decision"] == sha(S / "decision.json")
    for name, checksum in meta["files"].items():
        assert sha(folder / f"{name}.npy") == checksum
    scores = {"base": np.load(folder / "base.npy").astype("float64").mean(-1)[None]}
    for topology in (*TOPOLOGIES, "mlp"):
        for reg in REGULARIZERS if topology != "mlp" else ("none",):
            name = f"{topology}-{reg}"
            scores[name] = np.stack(
                [np.load(folder / f"{name}-{seed}.npy").astype("float64").mean(-1) for seed in SEEDS]
            )
    temporal_meta = json.loads((S / "temporal-scores.json").read_text())
    assert temporal_meta["decision"] == sha(S / "temporal-decision.json")
    for seed in SEEDS:
        assert sha(folder / f"temporal-{seed}.npy") == temporal_meta["files"][f"{group}-{seed}"]
    scores["temporal"] = np.stack(
        [np.load(folder / f"temporal-{seed}.npy").astype("float64").mean(-1) for seed in SEEDS]
    )
    assert all(value.shape == ((1 if name == "base" else 3), 192) for name, value in scores.items())
    baseline = scores["base"].mean()
    model = {
        name: {
            "mean": float(value.mean()),
            "vs_base_pct": float(100 * (value.mean() / baseline - 1)),
            "per_seed": value.mean(-1).tolist(),
        }
        for name, value in scores.items()
    }
    diffs = {
        "ordered-none_vs_split-none": scores["ordered-none"] - scores["split-none"],
        "ordered-none_vs_random-none": scores["ordered-none"] - scores["random-none"],
        "ordered-none_vs_static-none": scores["ordered-none"] - scores["static-none"],
    }
    for topology in TOPOLOGIES:
        for reg in ("norm", "weak", "sac"):
            diffs[f"{topology}-{reg}_vs_none"] = scores[f"{topology}-{reg}"] - scores[f"{topology}-none"]
        winner = d["choices"][topology]["regularizer"]
        diffs[f"{topology}-selected_vs_base"] = scores[f"{topology}-{winner}"] - scores["base"]
    diffs["mlp_vs_base"] = scores["mlp-none"] - scores["base"]
    diffs["temporal_vs_ordered-none"] = scores["temporal"] - scores["ordered-none"]
    diffs["temporal_vs_base"] = scores["temporal"] - scores["base"]
    return {"rows": 192, "positions_per_row": 48, "models": model, "paired": compare(diffs, 14023)}


def language():
    meta = json.loads((S / "language.json").read_text())
    assert meta["decision"] == sha(S / "decision.json") and meta["scores"] == sha(S / "language.npz")
    y = np.array([r[-1][-48:] for r in json.loads((S / "E.json").read_text())])
    models = {}
    with np.load(S / "language.npz") as a:
        for name in ("teacher", *meta["picked"]):
            top = a[f"{name}__top"]
            nll = a[f"{name}__nll"]
            kl = np.zeros_like(nll) if name == "teacher" else a[f"{name}__kl"]
            assert top.shape == nll.shape == kl.shape == (192, 48)
            models[name] = {
                "nll": nll.mean(-1),
                "kl": kl.mean(-1),
                "agreement_pp": 100 * (top == a["teacher__top"]).mean(-1),
                "hit_pp": 100 * (top == y).mean(-1),
            }
    summary = {name: {key: float(val.mean()) for key, val in values.items()} for name, values in models.items()}
    for value in summary.values():
        value["perplexity"] = exp(value["nll"])
    diffs = {
        f"{name}_vs_base_{metric}": (values[metric] - models["base"][metric])[None]
        for name, values in models.items()
        if name not in ("teacher", "base")
        for metric in ("nll", "kl", "agreement_pp", "hit_pp")
    }
    for reg in ("norm", "weak", "sac"):
        name = f"ordered_{reg}_0"
        for metric in ("nll", "kl", "agreement_pp", "hit_pp"):
            diffs[f"{name}_vs_ordered_{metric}"] = (models[name][metric] - models["ordered"][metric])[None]
    return {"models": summary, "paired": compare(diffs, 14024), "picked": meta["picked"]}


def main():
    d = decision()
    result = {
        "protocol": sha(ROOT / "jcube/experiments/sedenion_jepa/protocol.json"),
        "jcube_revision": "6995123bfbfaae32d47dbcb87ce6023d82c393d7",
        "decision": d,
        "sample": sha(S / "E.json"),
        "system": platform.platform(),
        "E": latent("E", d),
        "wiki": latent("wiki", d),
        "language": language(),
    }
    OUT.mkdir(exist_ok=True, parents=True)
    put(OUT / "results.json", result)
    print("Wrote", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
