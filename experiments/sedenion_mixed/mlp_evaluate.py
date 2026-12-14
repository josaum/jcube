"""Post-hoc matched-budget real JCube control; never changes the Sed15 decision."""

import numpy as np
import torch
from data import OUT, S, captured
from evaluate import decision
from mlp_extra import JOBS, LOSSES, SEEDS, fingerprint, model_from_arrays
from sed11.common import load, put, sha
from sed11.data import student, teacher
from sed11.stats import compare
from sed11.trial import error
from sed13.fit import BATCH

from experiments.sedenion_jepa.model import mlp_forward


@torch.inference_mode()
def evaluate(group, chosen, heads):
    data = captured(group)
    rows = len(data[-1]) // 48
    label = f"{chosen['loss']}-{chosen['seed']}"
    scores = {name: [] for name in LOSSES}
    selected_states = None
    for loss, seed in JOBS:
        key = f"{loss}-{seed}"
        weights = S / "mlp-fits" / f"{key}.npz"
        assert sha(weights) == chosen["weights"][key]
        with np.load(weights) as arrays:
            model = model_from_arrays(arrays)
        losses, hidden = [], []
        for batch in zip(*(x.split(BATCH) for x in data), strict=True):
            pred = mlp_forward(batch, model)
            losses.append(error(pred, batch[-1]).cpu())
            if key == label:
                hidden.append(pred.cpu())
        scores[loss].append(torch.cat(losses).reshape(rows, 48).numpy())
        if hidden:
            selected_states = torch.cat(hidden)
    scores = {name: np.stack(values) for name, values in scores.items()}
    assert selected_states is not None
    score_path = S / f"{group}-mlp-scores.npz"
    np.savez_compressed(score_path, **scores)
    main_decision = decision()
    base = np.load(S / f"{group}-scores/base.npy").astype("float64").mean(-1)[None]
    actual = scores[chosen["loss"]].astype("float64").mean(-1)
    differences = {"mlp_vs_base": actual - base}
    for top in ("ordered", "split", "random", "static"):
        loss = main_decision["choices"][top]["loss"]
        control = np.stack(
            [np.load(S / f"{group}-scores/{top}-{loss}-{seed}.npy").astype("float64").mean(-1) for seed in SEEDS]
        )
        differences[f"mlp_vs_{top}"] = actual - control
    rows_summary = compare(differences, 15771 + rows)

    labels = torch.tensor([r["tokens"][-48:] for r in load(S / "samples.json")[group]], dtype=torch.long).flatten()
    target = data[-1]
    teacher_head, student_head = heads
    nll, kl, top = [], [], []
    ids = np.linspace(0, len(labels) - 1, 8, dtype=int)
    logits_witness = np.empty((len(ids), student_head.shape[0]), np.float32)
    for offset in range(0, len(labels), 192):
        sl = slice(offset, offset + 192)
        ref = torch.log_softmax(target[sl] @ teacher_head.T, 1, dtype=torch.float64)
        logits = selected_states[sl] @ student_head.T
        found = np.flatnonzero((ids >= offset) & (ids < offset + 192))
        if len(found):
            logits_witness[found] = logits[ids[found] - offset].numpy()
        logq = torch.log_softmax(logits, 1, dtype=torch.float64)
        nll.append(-logq.gather(1, labels[sl, None]).squeeze(1).numpy())
        kl.append((ref.exp() * (ref - logq)).sum(1).numpy())
        top.append(logits.argmax(1).numpy().astype("<i4"))
    language = {
        "nll": np.concatenate(nll).reshape(rows, 48),
        "kl": np.concatenate(kl).reshape(rows, 48),
        "top": np.concatenate(top).reshape(rows, 48),
        "ids": ids,
        "logits": logits_witness,
    }
    assert np.isfinite(language["nll"]).all() and np.isfinite(language["kl"]).all()
    language_path = S / f"{group}-mlp-language.npz"
    np.savez_compressed(language_path, **language)
    with np.load(S / f"{group}-language.npz") as baseline:
        changes = {
            f"mlp_vs_{name}_{metric}": (language[metric].mean(1) - baseline[f"{name}__{metric}"].mean(1))[None]
            for name in ("base", "static", "ordered")
            for metric in ("nll", "kl")
        }
        agreement = 100 * (language["top"] == baseline["teacher__top"]).mean()
    return {
        "rows": rows,
        "latent_mean": float(actual.mean()),
        "latent_relative_to_base": float(actual.mean() / base.mean()),
        "latent_per_seed": actual.mean(-1).tolist(),
        "latent_paired": rows_summary,
        "nll": float(language["nll"].mean()),
        "kl": float(language["kl"].mean()),
        "teacher_top1_agreement_percent": float(agreement),
        "language_paired": compare(changes, 15821 + rows),
        "scores_sha256": sha(score_path),
        "language_sha256": sha(language_path),
    }


def main():
    torch.set_num_threads(4)
    choice = load(S / "mlp-decision.json")
    assert choice["fingerprint"] == fingerprint()
    heads = teacher().lm_head.weight, student()[0].lm_head.weight
    result = {
        "status": "post-hoc exploratory control; not part of the original selection or language gate",
        "choice": choice,
        "decision_sha256": sha(S / "mlp-decision.json"),
        "code_sha256": sha(__file__),
    }
    for group in ("chat_F", "wiki_test"):
        result[group] = evaluate(group, choice, heads)
        print(group, result[group]["latent_mean"], result[group]["nll"], flush=True)
    put(OUT / "mlp-exploratory.json", result)


if __name__ == "__main__":
    main()
