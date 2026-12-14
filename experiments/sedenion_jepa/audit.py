"""Offline NumPy audit of selected scores, paired intervals and recursive witnesses."""

import hashlib
import json
from pathlib import Path

import numpy as np
from reference import corrected

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "scratch/sed14"
OUT = ROOT / "deliverables/Sed14"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def counts(rng, n, draws):
    values = rng.integers(n, size=(draws, n))
    return np.bincount((values + n * np.arange(draws)[:, None]).ravel(), minlength=n * draws).reshape(draws, n) / n


def interval(values, seed):
    seeds, rows = values.shape
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(40):
        fseed, frows = counts(rng, seeds, 500), counts(rng, rows, 500)
        per_seed = frows @ values.T
        samples.extend(np.einsum("bs,bs->b", per_seed, fseed))
    return np.quantile(samples, (0.025, 0.975))


def main():
    result = read(OUT / "results.json")
    d = read(S / "decision.json")
    assert result["decision"] == d and result["decision"]["sample"] == sha(S / "E.json")
    for path, expected in d["pins"].items():
        assert sha(ROOT / path) == expected, path
    for name, expected in d["files"].items():
        assert sha(S / "fits" / f"{name}.npz") == expected, name
    td = read(S / "temporal-decision.json")
    assert td["main_decision"] == sha(S / "decision.json") and td["sample"] == sha(S / "E.json")
    for path, expected in td["pins"].items():
        assert sha(ROOT / path) == expected, path
    for seed, expected in enumerate(td["weights"]):
        assert sha(S / "temporal" / f"{seed}.npz") == expected
    rows = read(S / "E.json")
    assert len(rows) == len({r[0] for r in rows}) == len({r[4] for r in rows}) == len({r[5] for r in rows}) == 192
    for group in ("E", "wiki"):
        meta = read(S / f"{group}-scores.json")
        assert meta["decision"] == sha(S / "decision.json")
        for name, expected in meta["files"].items():
            assert sha(S / f"{group}-scores" / f"{name}.npy") == expected
        for name, model in result[group]["models"].items():
            seeds = (None,) if name == "base" else range(3)
            vals = [
                np.load(S / f"{group}-scores" / ("base.npy" if seed is None else f"{name}-{seed}.npy"))
                for seed in seeds
            ]
            measured = np.stack(vals).astype("float64").mean()
            np.testing.assert_allclose(measured, model["mean"], atol=1e-13)

        def seed_rows(name, current_group=group):
            return np.stack(
                [
                    np.load(S / f"{current_group}-scores" / f"{name}-{seed}.npy").astype("float64").mean(-1)
                    for seed in range(3)
                ]
            )

        for key, change in {
            "ordered-none_vs_split-none": seed_rows("ordered-none") - seed_rows("split-none"),
            "temporal_vs_ordered-none": seed_rows("temporal") - seed_rows("ordered-none"),
        }.items():
            expected = result[group]["paired"][key]
            np.testing.assert_allclose(change.mean(), expected["mean"], atol=1e-13)
            np.testing.assert_allclose(interval(change, 14023), expected["ci95"], atol=1e-13)
    lang_meta = read(S / "language.json")
    assert lang_meta["scores"] == sha(S / "language.npz") and lang_meta["logits"] == sha(S / "logits.npz")
    targets = np.array([r[-1][-48:] for r in rows]).reshape(-1)
    with np.load(S / "language.npz") as metrics, np.load(S / "logits.npz") as logits:
        ids = logits["ids"]

        def logsoftmax(a):
            a = a.astype("float64")
            a -= a.max(1, keepdims=True)
            return a - np.log(np.exp(a).sum(1, keepdims=True))

        ref = logsoftmax(logits["teacher"])
        gold = targets[ids]
        np.testing.assert_allclose(-ref[np.arange(len(ids)), gold], metrics["teacher__nll"].ravel()[ids], atol=1e-10)
        for name in lang_meta["picked"]:
            probabilities = logsoftmax(logits[name])
            np.testing.assert_array_equal(probabilities.argmax(1), metrics[name + "__top"].ravel()[ids])
            np.testing.assert_allclose(
                -probabilities[np.arange(len(ids)), gold], metrics[name + "__nll"].ravel()[ids], atol=1e-10
            )
            kl = (np.exp(ref) * (ref - probabilities)).sum(1)
            np.testing.assert_allclose(kl, metrics[name + "__kl"].ravel()[ids], atol=1e-10)
            np.testing.assert_allclose(
                metrics[name + "__nll"].mean(), result["language"]["models"][name]["nll"], atol=1e-12
            )
        change = (metrics["static__nll"] - metrics["base__nll"]).mean(-1)[None]
        np.testing.assert_allclose(
            interval(change, 14024), result["language"]["paired"]["static_vs_base_nll"]["ci95"], atol=1e-12
        )
    with np.load(S / "witness.npz") as witness:
        for topology in ("ordered", "split", "random", "static"):
            output = corrected(
                witness[f"{topology}_weights"],
                topology,
                int(witness[f"{topology}_seed"]),
                witness["h10"],
                witness["h20"],
                witness["h30"],
                witness["gamma"],
            )
            np.testing.assert_allclose(output, witness[f"{topology}_expected"], atol=1e-5, rtol=2e-5)
    arrow = read(OUT / "arrow-validation.json")
    assert arrow["output_sha256"] == sha(OUT / "keyed-latents.arrow")
    print(
        "Audited source pins, 54 fits, all score means, paired intervals, eight logits per head, "
        "four recursive witnesses and Arrow artifact hash."
    )


if __name__ == "__main__":
    main()
