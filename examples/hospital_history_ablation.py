"""Compare eight-token and two-token histories with the same hospital GRU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from examples.hospital_next_token import (
    BATCH_SIZE,
    CONTEXT,
    EPOCHS,
    SOURCE,
    Score,
    TokenGRU,
    build_vocabulary,
    examples,
    load_sequences,
    split_admissions,
    train_gru,
)
from examples.platonic_views import IntArray

SEEDS = (42, 43, 44)
SHORT_CONTEXT = 2


def keep_suffix(tokens: IntArray, pad: int) -> IntArray:
    """Replace older history with padding without changing input shape or recent tokens."""
    masked = tokens.copy()
    masked[:, :-SHORT_CONTEXT] = pad
    return masked


def reverse_older(tokens: IntArray, pad: int) -> IntArray:
    """Reverse older observed tokens while retaining left padding and the last two tokens."""
    older = tokens[:, :-SHORT_CONTEXT]
    cols = np.arange(older.shape[1])
    first = (older == pad).sum(axis=1, keepdims=True)
    index = np.where(cols < first, cols, first + older.shape[1] - 1 - cols)
    reversed_older = np.take_along_axis(older, index, axis=1)
    result: IntArray = np.concatenate((reversed_older, tokens[:, -SHORT_CONTEXT:]), axis=1)
    return result


def evaluate(model: TokenGRU, tokens: IntArray, targets: IntArray, exact_limit: int) -> dict[str, float | None]:
    """Score token predictions using the original hospital benchmark metrics."""
    result = Score()
    with torch.inference_mode():
        for start in range(0, len(targets), BATCH_SIZE):
            end = start + BATCH_SIZE
            x, y = tokens[start:end], targets[start:end]
            probabilities = model(torch.from_numpy(x)).softmax(dim=1).double().numpy()
            result.add(x, y, exact_limit, guesses=probabilities.argmax(axis=1), probabilities=probabilities)
    return result.report()


def benchmark(db_path: Path) -> dict[str, object]:
    cohorts = split_admissions(load_sequences(db_path))
    vocabulary, exact_limit = build_vocabulary(cohorts[0])
    train, validation, (test_x, test_y) = (examples(cohort, vocabulary) for cohort in cohorts)
    classes = len(vocabulary)
    short_train = (keep_suffix(train[0], classes), train[1])
    short_validation = (keep_suffix(validation[0], classes), validation[1])
    short_x = keep_suffix(test_x, classes)
    reversed_x = reverse_older(test_x, classes)
    has_older = test_x[:, -SHORT_CONTEXT - 1] != classes
    reorderable = (reversed_x != test_x).any(axis=1)
    if not has_older.any() or not reorderable.any():
        raise ValueError("Insufficient older context to measure history length and ordering")

    runs: list[dict[str, object]] = []
    gains: list[float] = []
    for seed in SEEDS:
        models: dict[str, dict[str, object]] = {}
        heldout_losses: dict[str, float] = {}
        for name, splits, test_features in (
            ("two_tokens", (short_train, short_validation), short_x),
            ("eight_tokens", (train, validation), test_x),
        ):
            print(f"Training {name}, seed {seed}", file=sys.stderr, flush=True)
            model, losses = train_gru(*splits, classes, seed=seed)
            heldout = evaluate(model, test_features, test_y, exact_limit)
            log_loss = heldout["log_loss"]
            assert log_loss is not None
            heldout_losses[name] = log_loss
            metrics: dict[str, object] = {
                "selection_epoch": losses.index(min(losses)) + 1,
                "validation_log_loss_by_epoch": losses,
                "test": heldout,
                "test_with_older_context": evaluate(model, test_features[has_older], test_y[has_older], exact_limit),
            }
            if name == "eight_tokens":
                metrics["order_check"] = {
                    "observed": evaluate(model, test_x[reorderable], test_y[reorderable], exact_limit),
                    "older_reversed": evaluate(model, reversed_x[reorderable], test_y[reorderable], exact_limit),
                }
            models[name] = metrics
        gains.append(heldout_losses["two_tokens"] - heldout_losses["eight_tokens"])
        runs.append({"seed": seed, "runs": models, "test_log_loss_gain": gains[-1]})
    return {
        "dataset": db_path.name,
        "source": SOURCE,
        "torch": str(torch.__version__),
        "exact_training_tokens": exact_limit,
        "vocabulary_size": classes,
        "contexts": [SHORT_CONTEXT, CONTEXT],
        "epochs_per_arm": EPOCHS,
        "train_targets": len(train[1]),
        "validation_targets": len(validation[1]),
        "test_targets": len(test_y),
        "test_admissions": len(cohorts[2]),
        "test_targets_with_older_context": int(has_older.sum()),
        "test_targets_with_reorderable_older_context": int(reorderable.sum()),
        "mean_test_log_loss_gain": mean(gains),
        "sd_test_log_loss_gain": stdev(gains),
        "consistently_improved_log_loss": all(gain > 0 for gain in gains),
        "seeds": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/aggregated_fixed_union.db"))
    db_path: Path = parser.parse_args().db
    print(json.dumps(benchmark(db_path), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
