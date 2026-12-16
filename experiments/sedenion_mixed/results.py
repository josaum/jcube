"""Recompute paired latent and language metrics from the locked score arrays."""

from math import exp

import numpy as np
from evaluate import decision
from sed11.common import put, sha
from sed11.stats import compare
from train import LOSSES, SEEDS, TOPOLOGIES

from data import OUT, S


def latent(group, d):
    folder = S / f"{group}-scores"
    from sed11.common import load

    meta = load(S / f"{group}-scores.json")
    assert meta["decision"] == sha(S / "decision.json")
    for name, checksum in meta["scores"].items():
        assert sha(folder / f"{name}.npy") == checksum
    values = {"base": np.load(folder / "base.npy").astype("float64").mean(-1)[None]}
    for topology in TOPOLOGIES:
        for loss in LOSSES:
            name = f"{topology}-{loss}"
            values[name] = np.stack(
                [np.load(folder / f"{name}-{seed}.npy").astype("float64").mean(-1) for seed in SEEDS]
            )
    rows = 192 if group == "chat_F" else 96
    assert all(v.shape == ((1 if k == "base" else 5), rows) for k, v in values.items())
    baseline = values["base"].mean()
    models = {
        name: {"mean": float(v.mean()), "relative_to_base": float(v.mean() / baseline), "per_seed": v.mean(-1).tolist()}
        for name, v in values.items()
    }
    differences = {"ordered-state_vs_split-state": values["ordered-state"] - values["split-state"]}
    for loss in LOSSES:
        for control in ("split", "random", "static"):
            differences[f"ordered-{loss}_vs_{control}-{loss}"] = values[f"ordered-{loss}"] - values[f"{control}-{loss}"]
    for t in TOPOLOGIES:
        for loss in ("motion", "cov", "sac"):
            differences[f"{t}-{loss}_vs_state"] = values[f"{t}-{loss}"] - values[f"{t}-state"]
        chosen = d["choices"][t]["loss"]
        differences[f"{t}-chosen_vs_base"] = values[f"{t}-{chosen}"] - values["base"]
    chosen = d["selected"]
    if chosen != "base":
        loss = d["choices"][chosen]["loss"]
        differences["selected_vs_base"] = values[f"{chosen}-{loss}"] - values["base"]
    return {"rows": rows, "positions": rows * 48, "models": models, "paired": compare(differences, 15001 + rows)}


def language(group):
    from sed11.common import load

    meta = load(S / f"{group}-language.json")
    assert meta["decision"] == sha(S / "decision.json") and meta["data"] == sha(S / f"{group}-language.npz")
    target = np.asarray([r["tokens"][-48:] for r in load(S / "samples.json")[group]])
    models = {}
    with np.load(S / f"{group}-language.npz") as values:
        for name in ("teacher", *meta["names"]):
            nll = values[name + "__nll"]
            top = values[name + "__top"]
            kl = np.zeros_like(nll) if name == "teacher" else values[name + "__kl"]
            assert nll.shape == top.shape == kl.shape == target.shape and np.isfinite(nll).all()
            models[name] = {
                "nll": nll.mean(-1),
                "kl": kl.mean(-1),
                "teacher_agreement_pp": 100 * (top == values["teacher__top"]).mean(-1),
                "target_hit_pp": 100 * (top == target).mean(-1),
            }
    summary = {k: {n: float(v.mean()) for n, v in row.items()} for k, row in models.items()}
    for row in summary.values():
        row["perplexity"] = exp(row["nll"])
    differences = {
        f"{name}_vs_base_{metric}": (row[metric] - models["base"][metric])[None]
        for name, row in models.items()
        if name not in ("teacher", "base")
        for metric in ("nll", "kl", "teacher_agreement_pp", "target_hit_pp")
    }
    return {"models": summary, "paired": compare(differences, 15033 + len(target)), "names": meta["names"]}


def generation():
    from sed11.common import load

    meta = load(S / "generation.json")
    assert meta["decision"] == sha(S / "decision.json") and meta["samples"] == sha(S / "samples.json")

    def prefix(a, b):
        matches = 0
        for x, y in zip(a, b, strict=False):
            if x != y:
                break
            matches += 1
        return matches

    out = {}
    for group in ("chat_F", "wiki_test"):
        reference = meta["traces"]["teacher"][group]
        values = {
            name: np.asarray(
                [prefix(a, b) for a, b in zip(meta["traces"][name][group], reference, strict=True)], dtype="float64"
            )[None]
            for name in ("base", "selected")
        }
        assert values["base"].shape == values["selected"].shape == (1, 16)
        delta = values["selected"] - values["base"]
        out[group] = {
            "base_mean_prefix": float(values["base"].mean()),
            "selected_mean_prefix": float(values["selected"].mean()),
            "paired_difference": compare({"selected_vs_base": delta}, 15079)["selected_vs_base"],
            "base_full_trace_matches": sum(
                a == b for a, b in zip(meta["traces"]["base"][group], reference, strict=True)
            ),
            "selected_full_trace_matches": sum(
                a == b for a, b in zip(meta["traces"]["selected"][group], reference, strict=True)
            ),
        }
    return {
        "domains": out,
        "future_max_abs": meta["future_max_abs"],
        "cache_max_abs": meta["cache_max_abs"],
        "full_forward": meta["full_forward"],
        "prompts_per_domain": 16,
        "max_new_tokens": 32,
    }


def main():
    d = decision()
    output = {"decision": d, "decision_sha256": sha(S / "decision.json"), "sample_sha256": sha(S / "samples.json")}
    for group in ("chat_F", "wiki_test"):
        output[group] = {"latent": latent(group, d), "language": language(group)}
    selected = d["selected"]
    if selected == "base":
        gate = {"passed": True, "reason": "The frozen parent was selected on development states.", "selected": "base"}
    else:
        highs = {
            g: output[g]["language"]["paired"][f"{selected}_vs_base_nll"]["ci95"][1] for g in ("chat_F", "wiki_test")
        }
        gate = {
            "passed": all(v < 0.001 for v in highs.values()),
            "upper95_nll_increase": highs,
            "limit_nats": 0.001,
            "selected": selected,
        }
    output["language_gate"] = gate
    output["generation"] = generation()
    OUT.mkdir(parents=True, exist_ok=True)
    put(OUT / "results.json", output)
    print("Results", gate, flush=True)


if __name__ == "__main__":
    main()
