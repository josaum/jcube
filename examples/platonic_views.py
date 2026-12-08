"""Controlled test of separately trained JEPA encoders. Run with python -m examples.platonic_views."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Pairing = Literal["matched_state", "same_observation", "wrong_checkpoint", "shuffled_state"]
PAIRINGS: tuple[Pairing, ...] = ("matched_state", "same_observation", "wrong_checkpoint", "shuffled_state")
SEEDS = (42, 43, 44, 45, 46)
LABEL_BUDGETS = (16, 64, 256)
N_FACTORS = 4
N_NUISANCE = 12
N_CHECKPOINTS = 2
ENCODER_ADMISSIONS = 1200
ALIGNMENT_ADMISSIONS = 200
PROBE_ADMISSIONS = 300
TEST_ADMISSIONS = 400
RIDGE_PENALTY = 1.0


@dataclass(frozen=True)
class ObservationViews:
    clean: FloatArray
    left: FloatArray
    right: FloatArray


@dataclass(frozen=True)
class SpectralEncoder:
    mean: FloatArray
    projection: FloatArray
    eigengap: float

    def encode(self, observations: FloatArray) -> FloatArray:
        return observations @ self.projection - self.mean @ self.projection


def fit_spectral_encoder(left: FloatArray, right: FloatArray, latent_dim: int) -> SpectralEncoder:
    """Minimize squared pair distance under a unit covariance constraint."""
    if left.ndim != 2 or left.shape != right.shape or not len(left):
        raise ValueError("positive endpoints must be nonempty matrices with matching shapes")
    if not 0 < latent_dim < left.shape[1]:
        raise ValueError("latent dimension must be positive and smaller than the input dimension")
    endpoints = np.concatenate((left, right))
    mean = endpoints.mean(axis=0)
    centered = endpoints - mean
    scale, axes = np.linalg.eigh(centered.T @ centered / len(endpoints))
    if scale[0] <= np.finfo(np.float64).eps * scale[-1] * left.shape[1]:
        raise ValueError("training endpoints must have full-rank covariance")
    whitener = axes / np.sqrt(scale)
    difference = (left - right) @ whitener
    eigenvalues, directions = np.linalg.eigh(difference.T @ difference / len(difference))
    return SpectralEncoder(
        mean,
        whitener @ directions[:, :latent_dim],
        float(eigenvalues[latent_dim] - eigenvalues[latent_dim - 1]),
    )


def fit_rotation(source: FloatArray, target: FloatArray) -> FloatArray:
    """Fit one orthogonal map using unlabeled calibration anchors."""
    left, _, right = np.linalg.svd(source.T @ target, full_matrices=False)
    rotation: FloatArray = left @ right
    return rotation


def _render_views(states: FloatArray, rng: np.random.Generator) -> ObservationViews:
    n_states = len(states)
    width = N_FACTORS + N_NUISANCE
    rotation, _ = np.linalg.qr(rng.normal(size=(width, width)))
    strength = rng.uniform(0.7, 1.3, size=N_FACTORS)

    def render() -> FloatArray:
        nuisance = rng.normal(0, 3.0, size=(n_states, N_NUISANCE))
        features = np.column_stack((states * strength, nuisance))
        rendered: FloatArray = features @ rotation + rng.normal(0, 0.20, size=(n_states, width))
        return rendered

    clean = np.stack((render(), render()))
    left_noise, right_noise = rng.normal(0, 0.35, size=(2, *clean.shape))
    return ObservationViews(clean[0], clean + left_noise, clean + right_noise)


def _synthetic_admissions(rng: np.random.Generator) -> tuple[ObservationViews, ObservationViews, FloatArray]:
    n = ENCODER_ADMISSIONS + ALIGNMENT_ADMISSIONS + PROBE_ADMISSIONS + TEST_ADMISSIONS
    stable = rng.normal(size=(n, 1, 2)).repeat(N_CHECKPOINTS, axis=1)
    start = rng.normal(size=(n, 2))
    later = 0.20 * start + np.sqrt(1.0 - 0.20**2) * rng.normal(size=(n, 2))
    dynamic = np.stack((start, later), axis=1)
    states = np.concatenate((stable, dynamic), axis=2).reshape(-1, N_FACTORS)
    latent_stay = states @ np.array([0.45, -0.35, 1.4, -1.0])
    label = np.asarray(np.maximum(0.5, 6.0 + latent_stay + rng.normal(0, 0.35, size=len(states))), dtype=np.float64)
    return _render_views(states, rng), _render_views(states, rng), label


def _training_pairs(
    views: ObservationViews, pairing: Pairing, encoder_end: int, shuffled: IntArray
) -> tuple[FloatArray, FloatArray]:
    left = views.left[:, :encoder_end]
    right = views.right[:, :encoder_end]
    if pairing != "same_observation":
        right = right[::-1]
    if pairing == "wrong_checkpoint":
        other_checkpoint = np.arange(encoder_end).reshape(-1, N_CHECKPOINTS)[:, ::-1].ravel()
        right = right[:, other_checkpoint]
    elif pairing == "shuffled_state":
        right = right[:, shuffled]
    width = left.shape[-1]
    return left.reshape(-1, width), right.reshape(-1, width)


def _ridge_head(features: FloatArray, labels: FloatArray) -> tuple[FloatArray, float]:
    mean = features.mean(axis=0)
    centered = features - mean
    gram = centered.T @ centered + RIDGE_PENALTY * np.eye(features.shape[1])
    weights = np.linalg.solve(gram, centered.T @ (labels - labels.mean()))
    return weights, float(labels.mean() - mean @ weights)


def _mae(features: FloatArray, labels: FloatArray, head: tuple[FloatArray, float]) -> float:
    weights, intercept = head
    return float(np.abs(features @ weights + intercept - labels).mean())


def _checkpoint_accuracy(a: FloatArray, aligned_b: FloatArray) -> float:
    """Force the retrieval choice between two checkpoints of the same admission."""
    wrong = a.reshape(-1, N_CHECKPOINTS, a.shape[1])[:, ::-1].reshape(a.shape)
    correct_distance = np.square(a - aligned_b).sum(axis=1)
    other_distance = np.square(wrong - aligned_b).sum(axis=1)
    return float(np.mean((correct_distance < other_distance) + 0.5 * (correct_distance == other_distance)))


def run_seed(seed: int) -> dict[Pairing, dict[str, float]]:
    """Compare the four policies on identical synthetic cohorts and supervision."""
    rng = np.random.default_rng(seed)
    a, b, labels = _synthetic_admissions(rng)
    encoder_end = ENCODER_ADMISSIONS * N_CHECKPOINTS
    alignment_end = encoder_end + ALIGNMENT_ADMISSIONS * N_CHECKPOINTS
    probe_end = alignment_end + PROBE_ADMISSIONS * N_CHECKPOINTS
    calibration = slice(encoder_end, alignment_end)
    heldout = slice(probe_end, None)

    # A single random cycle shuffles admissions without fixed points, preserving
    # every view and the distribution of checkpoint indices exactly.
    order = rng.permutation(ENCODER_ADMISSIONS)
    next_admission = np.empty_like(order)
    next_admission[order] = np.roll(order, 1)
    shuffled = (next_admission[:, None] * N_CHECKPOINTS + np.arange(N_CHECKPOINTS)).ravel()

    # Label budgets are nested, using only one checkpoint of each sampled admission.
    admissions = rng.permutation(PROBE_ADMISSIONS)[: max(LABEL_BUDGETS)]
    checkpoints = rng.integers(N_CHECKPOINTS, size=len(admissions))
    probe_order = alignment_end + N_CHECKPOINTS * admissions + checkpoints
    results: dict[Pairing, dict[str, float]] = {}
    for pairing in PAIRINGS:
        encoder_a = fit_spectral_encoder(*_training_pairs(a, pairing, encoder_end, shuffled), N_FACTORS)
        encoder_b = fit_spectral_encoder(*_training_pairs(b, pairing, encoder_end, shuffled), N_FACTORS)
        za, zb = encoder_a.encode(a.clean), encoder_b.encode(b.clean)
        rotation = fit_rotation(zb[calibration], za[calibration])
        test_a, test_b = za[heldout], zb[heldout]
        aligned_b = test_b @ rotation
        metrics = {
            "alignment_rmse": float(np.sqrt(np.square(test_a - aligned_b).mean())),
            "checkpoint_accuracy": _checkpoint_accuracy(test_a, aligned_b),
            "min_encoder_eigengap": min(encoder_a.eigengap, encoder_b.eigengap),
        }
        for budget in LABEL_BUDGETS:
            labeled = probe_order[:budget]
            head_a = _ridge_head(za[labeled], labels[labeled])
            head_b = _ridge_head(zb[labeled], labels[labeled])
            metrics[f"a_to_b_mae_{budget}"] = _mae(aligned_b, labels[heldout], head_a)
            metrics[f"a_to_a_mae_{budget}"] = _mae(test_a, labels[heldout], head_a)
            metrics[f"b_to_b_mae_{budget}"] = _mae(test_b, labels[heldout], head_b)
        results[pairing] = metrics
    return results


def main() -> None:
    """Print seeds, configuration, per-seed scores and aggregate scores as JSON."""
    runs = {seed: run_seed(seed) for seed in SEEDS}
    summary: dict[Pairing, dict[str, dict[str, float]]] = {}
    for pairing in PAIRINGS:
        rows = [run[pairing] for run in runs.values()]
        summary[pairing] = {}
        for metric in rows[0]:
            values = np.array([row[metric] for row in rows])
            summary[pairing][metric] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}
    matched = summary["matched_state"]
    controls = (summary[pairing] for pairing in PAIRINGS if pairing != "matched_state")
    mae_key = f"a_to_b_mae_{min(LABEL_BUDGETS)}"
    passed = all(
        matched["alignment_rmse"]["mean"] < control["alignment_rmse"]["mean"]
        and matched["checkpoint_accuracy"]["mean"] > control["checkpoint_accuracy"]["mean"]
        and matched[mae_key]["mean"] < control[mae_key]["mean"]
        for control in controls
    )
    print(
        json.dumps(
            {
                "dataset": "synthetic_admissions",
                "numpy": np.__version__,
                "seeds": SEEDS,
                "latent_dim": N_FACTORS,
                "checkpoints_per_admission": N_CHECKPOINTS,
                "admissions": {
                    "encoder": ENCODER_ADMISSIONS,
                    "alignment": ALIGNMENT_ADMISSIONS,
                    "probe": PROBE_ADMISSIONS,
                    "test": TEST_ADMISSIONS,
                },
                "label_budgets": LABEL_BUDGETS,
                "ridge_penalty": RIDGE_PENALTY,
                "directional_check_passed": passed,
                "summary": summary,
                "runs": runs,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
