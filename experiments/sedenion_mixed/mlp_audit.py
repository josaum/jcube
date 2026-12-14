"""Recheck the post-hoc control using only the archived NumPy artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sed11.stats import compare

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "scratch/sed15"
OUT = ROOT / "deliverables/Sed15"
HERE = ROOT / "jcube/experiments/sedenion_mixed"
LOSSES = ("state", "motion")
SEEDS = range(5)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def logsoftmax(x):
    x = x.astype("float64")
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def main():
    choice = read(S / "mlp-decision.json")
    result = read(OUT / "mlp-exploratory.json")
    assert result["choice"] == choice and result["decision_sha256"] == sha(S / "mlp-decision.json")
    assert result["code_sha256"] == sha(HERE / "mlp_evaluate.py")
    fingerprints = choice["fingerprint"]
    assert fingerprints["main"] == sha(S / "decision.json")
    main_decision = read(S / "decision.json")
    assert fingerprints["main_pins"] == main_decision["pins"]
    assert fingerprints["code"] == sha(HERE / "mlp_extra.py")
    assert fingerprints["protocol"] == sha(HERE / "protocol_mlp.json")
    assert fingerprints["jcube_model"] == sha(ROOT / "jcube/event_jepa_cube/hyper_encoder.py")
    records = {}
    for loss in LOSSES:
        for seed in SEEDS:
            key = f"{loss}-{seed}"
            rec = read(S / "mlp-fits" / f"{key}.json")
            assert rec["fingerprint"] == fingerprints
            assert rec["weights"] == choice["weights"][key] == sha(S / "mlp-fits" / f"{key}.npz")
            assert rec["epoch"] == 1 + min(range(8), key=lambda k: rec["history"][k]["worst_ratio"])
            for h in rec["history"]:
                assert (
                    abs(h["worst_ratio"] - max(h["chat"] / rec["baseline"][0], h["prose"] / rec["baseline"][1])) < 1e-12
                )
            records[key] = rec
    scores = {
        loss: float(np.mean([min(h["worst_ratio"] for h in records[f"{loss}-{s}"]["history"]) for s in SEEDS]))
        for loss in LOSSES
    }
    assert scores == choice["scores"]
    loss = min(LOSSES, key=lambda x: scores[x])
    seed = min(SEEDS, key=lambda s: min(h["worst_ratio"] for h in records[f"{loss}-{s}"]["history"]))
    assert (loss, seed) == (choice["loss"], choice["seed"])
    samples = read(S / "samples.json")
    for group, rows in (("chat_F", 192), ("wiki_test", 96)):
        saved = result[group]
        assert saved["scores_sha256"] == sha(S / f"{group}-mlp-scores.npz")
        assert saved["language_sha256"] == sha(S / f"{group}-mlp-language.npz")
        with np.load(S / f"{group}-mlp-scores.npz") as f:
            states = f[loss].astype("float64").mean(-1)
            assert states.shape == (5, rows)
        base = np.load(S / f"{group}-scores/base.npy").astype("float64").mean(-1)[None]
        np.testing.assert_allclose(states.mean(), saved["latent_mean"], atol=1e-13)
        differences = {"mlp_vs_base": states - base}
        for top in ("ordered", "split", "random", "static"):
            top_loss = main_decision["choices"][top]["loss"]
            control = np.stack(
                [
                    np.load(S / f"{group}-scores/{top}-{top_loss}-{seed}.npy").astype("float64").mean(-1)
                    for seed in SEEDS
                ]
            )
            differences[f"mlp_vs_{top}"] = states - control
        for key, rec in compare(differences, 15771 + rows).items():
            np.testing.assert_allclose(rec["ci95"], saved["latent_paired"][key]["ci95"], atol=1e-13)
        labels = np.asarray([r["tokens"][-48:] for r in samples[group]]).ravel()
        with (
            np.load(S / f"{group}-mlp-language.npz") as actual,
            np.load(S / f"{group}-language.npz") as baseline,
            np.load(S / f"{group}-logits.npz") as refs,
        ):
            ids = actual["ids"]
            np.testing.assert_array_equal(ids, refs["ids"])
            ref, pred = logsoftmax(refs["teacher"]), logsoftmax(actual["logits"])
            np.testing.assert_array_equal(pred.argmax(1), actual["top"].ravel()[ids])
            np.testing.assert_allclose(-pred[np.arange(len(ids)), labels[ids]], actual["nll"].ravel()[ids], atol=1e-10)
            np.testing.assert_allclose((np.exp(ref) * (ref - pred)).sum(1), actual["kl"].ravel()[ids], atol=1e-10)
            np.testing.assert_allclose(actual["nll"].mean(), saved["nll"], atol=1e-13)
            changes = {
                f"mlp_vs_{name}_{metric}": (actual[metric].mean(1) - baseline[f"{name}__{metric}"].mean(1))[None]
                for name in ("base", "static", "ordered")
                for metric in ("nll", "kl")
            }
            recomputed = compare(changes, 15821 + rows)
            for key, val in recomputed.items():
                np.testing.assert_allclose(val["ci95"], saved["language_paired"][key]["ci95"], atol=1e-13)
    print("Verified ten exploratory MLP fits, development selection, state scores and full-vocabulary witnesses.")


if __name__ == "__main__":
    main()
