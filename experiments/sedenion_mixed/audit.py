"""Recheck stored samples, fit selection, scores, logits and independent witnesses."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sed11.stats import compare

from experiments.sedenion_jepa.reference import corrected

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "scratch/sed15"
OUT = ROOT / "deliverables/Sed15"
TOPS = ("ordered", "split", "random", "static")
LOSSES = ("state", "motion", "cov", "sac")
SEEDS = range(5)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    d, result = read(S / "decision.json"), read(OUT / "results.json")
    assert d == result["decision"] and d["sample"] == sha(S / "samples.json")
    for name, checksum in d["pins"].items():
        assert sha(ROOT / name) == checksum, name
    samples = read(S / "samples.json")
    assert [len(samples[g]) for g in ("wiki_fit", "wiki_dev", "wiki_test", "chat_F")] == [256, 64, 96, 192]
    titles = [x["id"] for g in ("wiki_fit", "wiki_dev", "wiki_test") for x in samples[g]]
    assert len(titles) == len(set(titles))
    spans = sorted((x["row"], x["end"]) for g in ("wiki_fit", "wiki_dev", "wiki_test") for x in samples[g])
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    for group in ("wiki_fit", "wiki_dev", "wiki_test"):
        for record in samples[group]:
            assert hashlib.sha256(record["title"].encode()).hexdigest() == record["id"]
            assert len(record["tokens"]) == 96
    for field in ("id", "prefix", "answer"):
        values = [x[field] for x in samples["chat_F"]]
        assert len(values) == len(set(values))
    exclusions = read(ROOT / "sed11/exclude.json")
    requests, answers, prefixes = set(exclusions["requests"]), set(exclusions["answers"]), set()
    earlier = [*read(ROOT / "scratch/sed11/sample.json").values()]
    earlier += [
        read(ROOT / name)
        for name in (
            "scratch/sed11/confirm-sample.json",
            "scratch/sed12/fresh-sample.json",
            "scratch/sed13/D.json",
            "scratch/sed14/E.json",
        )
    ]
    for rows in earlier:
        for row in rows:
            requests.add(row[0])
            prefixes.add(row[4])
            answers.add(row[5])
    for row in samples["chat_F"]:
        assert row["id"] not in requests and row["prefix"] not in prefixes and row["answer"] not in answers
        requests.add(row["id"])
        prefixes.add(row["prefix"])
        answers.add(row["answer"])
        assert hashlib.sha256(np.asarray(row["tokens"][:-48], "<i4").tobytes()).hexdigest() == row["prefix"]
        assert hashlib.sha256(np.asarray(row["tokens"][-48:], "<i4").tobytes()).hexdigest() == row["answer"]
    with np.load(S / "covariance.npz") as c:
        np.testing.assert_allclose(c["directions"].T @ c["directions"], np.eye(32), atol=2e-6, rtol=0)
        np.testing.assert_allclose(c["weights"].sum(), 32, atol=1e-5)
        assert np.min(c["weights"]) > 0 and np.all(np.diff(c["values"]) <= 0)
    records = {}
    for top in TOPS:
        for loss in LOSSES:
            for seed in SEEDS:
                name = f"{top}-{loss}-{seed}"
                path = S / "fits" / f"{name}.npz"
                rec = read(S / "fits" / f"{name}.json")
                assert sha(path) == d["weights"][name] == rec["weights"] and rec["pins"] == d["pins"]
                assert rec["epoch"] == 1 + min(range(8), key=lambda k: rec["history"][k]["worst_ratio"])
                for h in rec["history"]:
                    assert (
                        abs(h["worst_ratio"] - max(h["chat"] / rec["baseline"][0], h["prose"] / rec["baseline"][1]))
                        < 1e-12
                    )
                records[name] = rec
    choices = {}
    for top in TOPS:
        scores = {
            loss: float(
                np.mean([min(h["worst_ratio"] for h in records[f"{top}-{loss}-{seed}"]["history"]) for seed in SEEDS])
            )
            for loss in LOSSES
        }
        best_loss = min(LOSSES, key=lambda loss: scores[loss])
        best_seed = min(
            SEEDS, key=lambda seed: min(h["worst_ratio"] for h in records[f"{top}-{best_loss}-{seed}"]["history"])
        )
        assert d["choices"][top] == {"loss": best_loss, "seed": best_seed, "scores": scores}
        choices[top] = scores[best_loss]
    best = min(TOPS, key=lambda t: choices[t])
    assert d["selected"] == (best if choices[best] < 1.0 else "base")
    for group, rows in (("chat_F", 192), ("wiki_test", 96)):
        meta = read(S / f"{group}-scores.json")
        assert meta["decision"] == sha(S / "decision.json")
        for name, checksum in meta["scores"].items():
            assert sha(S / f"{group}-scores" / f"{name}.npy") == checksum
        base_mean = np.load(S / f"{group}-scores/base.npy").astype("float64").mean()
        np.testing.assert_allclose(base_mean, result[group]["latent"]["models"]["base"]["mean"], atol=1e-13)

        def vals(name, current_group=group):
            return np.stack(
                [
                    np.load(S / f"{current_group}-scores" / f"{name}-{seed}.npy").astype("float64").mean(-1)
                    for seed in SEEDS
                ]
            )

        for top in TOPS:
            for loss in LOSSES:
                np.testing.assert_allclose(
                    vals(f"{top}-{loss}").mean(), result[group]["latent"]["models"][f"{top}-{loss}"]["mean"], atol=1e-13
                )
        difference = vals("ordered-state") - vals("split-state")
        interval = compare({"difference": difference}, 15001 + rows)["difference"]
        saved = result[group]["latent"]["paired"]["ordered-state_vs_split-state"]
        np.testing.assert_allclose(interval["ci95"], saved["ci95"], atol=1e-13)
        lm = read(S / f"{group}-language.json")
        assert lm["decision"] == sha(S / "decision.json") and lm["data"] == sha(S / f"{group}-language.npz")
        assert lm["logits"] == sha(S / f"{group}-logits.npz")
        labels = np.asarray([r["tokens"][-48:] for r in samples[group]]).ravel()
        with np.load(S / f"{group}-language.npz") as metrics, np.load(S / f"{group}-logits.npz") as logits:
            ids = logits["ids"]

            def logsoftmax(x):
                x = x.astype("float64")
                x -= x.max(1, keepdims=True)
                return x - np.log(np.exp(x).sum(1, keepdims=True))

            ref = logsoftmax(logits["teacher"])
            gold = labels[ids]
            np.testing.assert_allclose(
                -ref[np.arange(len(ids)), gold], metrics["teacher__nll"].ravel()[ids], atol=1e-10
            )
            for name in lm["names"]:
                p = logsoftmax(logits[name])
                np.testing.assert_array_equal(p.argmax(1), metrics[name + "__top"].ravel()[ids])
                np.testing.assert_allclose(
                    -p[np.arange(len(ids)), gold], metrics[name + "__nll"].ravel()[ids], atol=1e-10
                )
                np.testing.assert_allclose(
                    (np.exp(ref) * (ref - p)).sum(1), metrics[name + "__kl"].ravel()[ids], atol=1e-10
                )
                np.testing.assert_allclose(
                    metrics[name + "__nll"].mean(), result[group]["language"]["models"][name]["nll"], atol=1e-12
                )
            if d["selected"] != "base":
                difference = (metrics[d["selected"] + "__nll"] - metrics["base__nll"]).mean(-1)[None]
                rec = compare({"difference": difference}, 15033 + rows)["difference"]
                saved = result[group]["language"]["paired"][f"{d['selected']}_vs_base_nll"]
                np.testing.assert_allclose(rec["ci95"], saved["ci95"], atol=1e-12)
    if d["selected"] == "base":
        assert result["language_gate"]["passed"] and result["language_gate"]["selected"] == "base"
    else:
        highs = {
            group: result[group]["language"]["paired"][f"{d['selected']}_vs_base_nll"]["ci95"][1]
            for group in ("chat_F", "wiki_test")
        }
        assert result["language_gate"]["upper95_nll_increase"] == highs
        assert result["language_gate"]["passed"] == all(v < 0.001 for v in highs.values())
    with np.load(S / "witness.npz") as w:
        for group in ("chat_F", "wiki_test"):
            for top in TOPS:
                out = corrected(
                    w[f"{top}_weights"],
                    top,
                    int(w[f"{top}_seed"]),
                    w[f"{group}_h10"],
                    w[f"{group}_h20"],
                    w[f"{group}_h30"],
                    w["gamma"],
                )
                np.testing.assert_allclose(out, w[f"{group}_{top}_expected"], atol=1e-5, rtol=2e-5)
    generation = read(S / "generation.json")
    assert generation["decision"] == sha(S / "decision.json") and generation["samples"] == sha(S / "samples.json")

    def prefix(a, b):
        matches = 0
        for x, y in zip(a, b, strict=False):
            if x != y:
                break
            matches += 1
        return matches

    for group in ("chat_F", "wiki_test"):
        reference = generation["traces"]["teacher"][group]
        lengths = {
            name: np.asarray(
                [prefix(a, b) for a, b in zip(generation["traces"][name][group], reference, strict=True)],
                dtype="float64",
            )[None]
            for name in ("base", "selected")
        }
        entry = result["generation"]["domains"][group]
        np.testing.assert_allclose(lengths["base"].mean(), entry["base_mean_prefix"], atol=1e-13)
        np.testing.assert_allclose(lengths["selected"].mean(), entry["selected_mean_prefix"], atol=1e-13)
        change = compare({"x": lengths["selected"] - lengths["base"]}, 15079)["x"]
        np.testing.assert_allclose(change["ci95"], entry["paired_difference"]["ci95"], atol=1e-13)
    assert max(generation["future_max_abs"], generation["cache_max_abs"]) < 0.001
    arrow = read(OUT / "arrow-validation.json")
    assert arrow["sha256"] == sha(OUT / "keyed-latents.arrow")
    arrow_train = read(OUT / "arrow-training-validation.json")
    assert arrow_train["shared_pointers"] and arrow_train["max_abs_gradient_difference"] < 2e-7
    print(
        "Verified 80 fits, selection, score means, paired intervals, logits and eight recursive model/domain witnesses."
    )


if __name__ == "__main__":
    main()
