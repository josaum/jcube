"""Geometry and generalized Shannon diagnostics over typed measures.

Mixed Dirac / continuous / missing / bounded / future / computable values are
made commensurable in bits by discretizing samples on a shared support, while
geometry monitors reuse JCube's Platonic CKA and mutual-kNN primitives.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .measure_algebra import Measure, MeasureKind, Morphism, SpaceMismatchError, ValueKind
from .platonic import mutual_knn, unbiased_linear_cka

FloatArray = NDArray[np.float64]


def _samples(measure: Measure, *, n: int = 64, seed: int = 42) -> FloatArray:
    if measure.kind is MeasureKind.DIRAC:
        return np.repeat(measure.as_matrix()[:1], max(n, 1), axis=0)
    return np.asarray(measure.sample(n, seed=seed), dtype=np.float64)


def _aligned_samples(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None,
    n: int,
    seed: int,
) -> tuple[FloatArray, FloatArray]:
    transported = right if morphism is None else right.transport(morphism)
    left.space.require_compatible(transported.space, context="measure diagnostics")
    same_support = left is right or (morphism is None and left.particles == transported.particles)
    right_seed = seed if same_support else seed + 1
    return _samples(left, n=n, seed=seed), _samples(transported, n=n, seed=right_seed)


def _paired_particles(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None,
) -> tuple[FloatArray, FloatArray]:
    transported = right if morphism is None else right.transport(morphism)
    left.space.require_compatible(transported.space, context="paired measure diagnostics")
    a = left.as_matrix()
    b = transported.as_matrix()
    n = min(len(a), len(b))
    if n < 1:
        raise ValueError("paired diagnostics require at least one particle on each side")
    return np.asarray(a[:n], dtype=np.float64), np.asarray(b[:n], dtype=np.float64)


def _histogram_masses(
    samples: FloatArray, *, bins: int, low: FloatArray, high: FloatArray
) -> dict[tuple[int, ...], float]:
    # Shared-grid discretization so Dirac, uniform, and heavy-tailed draws are comparable in bits.
    clipped_high = np.where(high > low, high, low + 1.0)
    scaled = (samples - low) / (clipped_high - low)
    scaled = np.clip(scaled, 0.0, 0.999999)
    codes = np.floor(scaled * bins).astype(np.int64)
    uniq, counts = np.unique(codes, axis=0, return_counts=True)
    total = float(len(codes))
    return {tuple(int(x) for x in row): float(count) / total for row, count in zip(uniq, counts, strict=True)}


def _histogram_probs(samples: FloatArray, *, bins: int, low: FloatArray, high: FloatArray) -> FloatArray:
    masses = _histogram_masses(samples, bins=bins, low=low, high=high)
    return np.asarray(list(masses.values()), dtype=np.float64)


def _support_box(measure: Measure, samples: FloatArray) -> tuple[FloatArray, FloatArray]:
    if measure.low is not None and measure.high is not None:
        return np.asarray(measure.low, dtype=np.float64), np.asarray(measure.high, dtype=np.float64)
    lo = samples.min(axis=0)
    hi = samples.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    return lo - 0.05 * span, hi + 0.05 * span


def shannon_entropy_bits(probs: Sequence[float] | FloatArray) -> float:
    total = 0.0
    for p in probs:
        if p > 0.0:
            total -= float(p) * math.log2(float(p))
    return total


def generalized_entropy_bits(measure: Measure, *, bins: int = 16, n: int = 128, seed: int = 42) -> float:
    """Generalized Shannon entropy in bits over mixed point-mass and density measures."""
    if measure.kind is MeasureKind.DIRAC:
        return 0.0
    samples = _samples(measure, n=n, seed=seed)
    low, high = _support_box(measure, samples)
    probs = _histogram_probs(samples, bins=bins, low=low, high=high)
    entropy = shannon_entropy_bits(probs)
    if measure.value_kind is ValueKind.MISSING:
        # Uninformative missingness cannot report less uncertainty than a bounded observation.
        entropy = max(entropy, math.log2(float(bins)))
    return float(entropy)


def kl_divergence_bits(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    bins: int = 16,
    n: int = 128,
    seed: int = 42,
) -> float:
    a, b = _aligned_samples(left, right, morphism=morphism, n=n, seed=seed)
    lo = np.minimum(a.min(axis=0), b.min(axis=0))
    hi = np.maximum(a.max(axis=0), b.max(axis=0))
    pa = _histogram_masses(a, bins=bins, low=lo, high=hi)
    pb = _histogram_masses(b, bins=bins, low=lo, high=hi)
    keys = sorted(set(pa) | set(pb))
    p = np.asarray([pa.get(key, 0.0) + 1e-12 for key in keys], dtype=np.float64)
    q = np.asarray([pb.get(key, 0.0) + 1e-12 for key in keys], dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log2(p / q)))


def mutual_information_bits(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    bins: int = 12,
    n: int = 128,
    seed: int = 42,
) -> float:
    """Histogram MI after optional transport into a common space."""
    del n, seed
    a, b = _paired_particles(left, right, morphism=morphism)
    if a.shape[1] != 1 or b.shape[1] != 1:
        a = np.linalg.norm(a, axis=1, keepdims=True)
        b = np.linalg.norm(b, axis=1, keepdims=True)
    lo_a, hi_a = float(np.min(a)), float(np.max(a))
    lo_b, hi_b = float(np.min(b)), float(np.max(b))

    def _codes(x: FloatArray, lo: float, hi: float) -> NDArray[np.int64]:
        span = hi - lo if hi > lo else 1.0
        scaled = np.clip((x[:, 0] - lo) / span, 0.0, 0.999999)
        return np.floor(scaled * bins).astype(np.int64)

    ca = _codes(a, lo_a, hi_a)
    cb = _codes(b, lo_b, hi_b)
    joint = np.zeros((bins, bins), dtype=np.float64)
    for i, j in zip(ca, cb, strict=True):
        joint[int(i), int(j)] += 1.0
    joint /= joint.sum()
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    mi = 0.0
    for i in range(bins):
        for j in range(bins):
            if joint[i, j] > 0.0 and px[i] > 0.0 and py[j] > 0.0:
                mi += float(joint[i, j] * math.log2(joint[i, j] / (px[i] * py[j])))
    return float(max(mi, 0.0))


def sliced_wasserstein(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    n_projections: int = 32,
    n: int = 64,
    seed: int = 42,
) -> float:
    a, b = _aligned_samples(left, right, morphism=morphism, n=n, seed=seed)
    rng = np.random.default_rng(seed)
    dim = a.shape[1]
    total = 0.0
    for _ in range(n_projections):
        direction = rng.normal(size=dim)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            continue
        direction = direction / norm
        pa = np.sort(a @ direction)
        pb = np.sort(b @ direction)
        total += float(np.mean(np.abs(pa - pb)))
    return total / float(n_projections)


def rbf_mmd(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    n: int = 64,
    seed: int = 42,
    gamma: float | None = None,
) -> float:
    a, b = _aligned_samples(left, right, morphism=morphism, n=n, seed=seed)
    stacked = np.vstack([a, b])
    if gamma is None:
        diffs = stacked[: min(len(stacked), 32), None, :] - stacked[None, : min(len(stacked), 32), :]
        med = float(np.median(np.sum(diffs * diffs, axis=-1)))
        gamma = 1.0 / max(med, 1e-6)

    def _kernel(x: FloatArray, y: FloatArray) -> FloatArray:
        d = x[:, None, :] - y[None, :, :]
        return np.asarray(np.exp(-gamma * np.sum(d * d, axis=-1)), dtype=np.float64)

    kaa = _kernel(a, a)
    kbb = _kernel(b, b)
    kab = _kernel(a, b)
    n_a = float(len(a))
    n_b = float(len(b))
    mmd2 = (kaa.sum() - np.trace(kaa)) / (n_a * (n_a - 1.0))
    mmd2 += (kbb.sum() - np.trace(kbb)) / (n_b * (n_b - 1.0))
    mmd2 -= 2.0 * float(kab.mean())
    return float(max(mmd2, 0.0))


def knn_overlap(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    k: int = 5,
    n: int = 32,
    seed: int = 42,
) -> float:
    del n, seed
    a, b = _paired_particles(left, right, morphism=morphism)
    return float(mutual_knn(a, b, k=k))


def linear_cka(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    n: int = 32,
    seed: int = 42,
) -> float:
    del n, seed
    a, b = _paired_particles(left, right, morphism=morphism)
    return float(unbiased_linear_cka(a, b))


def embedding_drift(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    seed: int = 42,
) -> dict[str, float]:
    return {
        "sliced_wasserstein": sliced_wasserstein(left, right, morphism=morphism, seed=seed),
        "mmd": rbf_mmd(left, right, morphism=morphism, seed=seed),
        "entropy_delta_bits": generalized_entropy_bits(right) - generalized_entropy_bits(left),
    }


def geometry_report(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    seed: int = 42,
) -> dict[str, float]:
    try:
        drift = embedding_drift(left, right, morphism=morphism, seed=seed)
        return {
            **drift,
            "knn_overlap": knn_overlap(left, right, morphism=morphism, seed=seed),
            "cka": linear_cka(left, right, morphism=morphism, seed=seed),
            "kl_bits": kl_divergence_bits(left, right, morphism=morphism, seed=seed),
            "entropy_left_bits": generalized_entropy_bits(left, seed=seed),
            "entropy_right_bits": generalized_entropy_bits(right, seed=seed),
        }
    except SpaceMismatchError:
        raise
