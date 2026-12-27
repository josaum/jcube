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

from .measure_algebra import Measure, MeasureKind, Morphism, SpaceMismatchError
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
    n: int | None = None,
    seed: int = 42,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    transported = right if morphism is None else right.transport(morphism)
    left.space.require_compatible(transported.space, context="paired measure diagnostics")
    a = left.as_matrix()
    b = transported.as_matrix()
    weights = left.weight_array()
    count = min(len(a), len(b), len(weights))
    if count < 1:
        raise ValueError("paired diagnostics require at least one particle on each side")
    if n is not None and count > n:
        positive = np.flatnonzero(weights[:count] > 0.0)
        if positive.size == 0:
            idx = np.arange(min(n, count), dtype=np.int64)
            chosen = np.full(idx.shape[0], 1.0 / float(idx.shape[0]), dtype=np.float64)
        elif positive.size <= n:
            idx = np.asarray(positive, dtype=np.int64)
            chosen = np.asarray(weights[idx], dtype=np.float64)
            chosen = chosen / chosen.sum()
        else:
            # Geometry monitors ignore weights; keep a uniform particle sample for CKA / kNN.
            idx = np.random.default_rng(seed).choice(positive, size=n, replace=False)
            idx.sort()
            chosen = np.full(idx.shape[0], 1.0 / float(idx.shape[0]), dtype=np.float64)
        return np.asarray(a[idx], dtype=np.float64), np.asarray(b[idx], dtype=np.float64), chosen
    chosen = np.asarray(weights[:count], dtype=np.float64)
    chosen = chosen / chosen.sum()
    return np.asarray(a[:count], dtype=np.float64), np.asarray(b[:count], dtype=np.float64), chosen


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
    if measure.space.geometry == "discrete":
        masses: dict[tuple[int, ...], float] = {}
        for particle, weight in zip(measure.particles, measure.weights, strict=True):
            key = tuple(int(round(x)) for x in particle)
            masses[key] = masses.get(key, 0.0) + float(weight)
        return shannon_entropy_bits(list(masses.values()))
    samples = _samples(measure, n=n, seed=seed)
    if measure.low is not None and measure.high is not None and np.array_equal(measure.low, measure.high):
        return 0.0
    if np.array_equal(samples, np.broadcast_to(samples[:1], samples.shape)):
        return 0.0
    low, high = _support_box(measure, samples)
    probs = _histogram_probs(samples, bins=bins, low=low, high=high)
    return float(shannon_entropy_bits(probs))


def _discrete_masses(measure: Measure) -> dict[tuple[int, ...], float]:
    masses: dict[tuple[int, ...], float] = {}
    for particle, weight in zip(measure.particles, measure.weights, strict=True):
        key = tuple(int(round(x)) for x in particle)
        masses[key] = masses.get(key, 0.0) + float(weight)
    return masses


def entropy_on_support(
    measure: Measure,
    low: FloatArray,
    high: FloatArray,
    *,
    bins: int = 16,
    n: int = 128,
    seed: int = 42,
) -> float:
    if measure.kind is MeasureKind.DIRAC:
        return 0.0
    if measure.space.geometry == "discrete":
        return shannon_entropy_bits(list(_discrete_masses(measure).values()))
    samples = _samples(measure, n=n, seed=seed)
    probs = _histogram_probs(samples, bins=bins, low=low, high=high)
    return shannon_entropy_bits(probs)


def kl_divergence_bits(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    bins: int = 16,
    n: int = 128,
    seed: int = 42,
) -> float:
    transported = right if morphism is None else right.transport(morphism)
    left.space.require_compatible(transported.space, context="kl_divergence_bits")
    if left.space.geometry == "discrete":
        pa = _discrete_masses(left)
        pb = _discrete_masses(transported)
        keys = sorted(set(pa) | set(pb))
        p = np.asarray([pa.get(key, 0.0) + 1e-12 for key in keys], dtype=np.float64)
        q = np.asarray([pb.get(key, 0.0) + 1e-12 for key in keys], dtype=np.float64)
        p = p / p.sum()
        q = q / q.sum()
        return float(np.sum(p * np.log2(p / q)))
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
    # MI is linear in particle count, so aggregate the full weighted pairing.
    del n, seed
    transported = right if morphism is None else right.transport(morphism)
    left.space.require_compatible(transported.space, context="mutual_information_bits")
    if left.as_matrix().shape[0] != transported.as_matrix().shape[0]:
        raise ValueError("mutual information requires paired particles of equal count")
    if not np.array_equal(left.weight_array(), transported.weight_array()):
        raise ValueError("mutual information requires matching particle masses")
    a, b, weights = _paired_particles(left, right, morphism=morphism, n=None)

    def _keys(x: FloatArray) -> list[tuple[int, ...]]:
        if left.space.geometry == "discrete":
            return [tuple(int(round(v)) for v in row) for row in x]
        positive = weights > 0.0
        support = x[positive] if np.any(positive) else x
        lo = support.min(axis=0)
        hi = support.max(axis=0)
        clipped_high = np.where(hi > lo, hi, lo + 1.0)
        scaled = np.clip((x - lo) / (clipped_high - lo), 0.0, 0.999999)
        codes = np.floor(scaled * bins).astype(np.int64)
        return [tuple(int(v) for v in row) for row in codes]

    keys_a = _keys(a)
    keys_b = _keys(b)
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    px: dict[tuple[int, ...], float] = {}
    py: dict[tuple[int, ...], float] = {}
    for key_a, key_b, weight in zip(keys_a, keys_b, weights, strict=True):
        mass = float(weight)
        joint[(key_a, key_b)] = joint.get((key_a, key_b), 0.0) + mass
        px[key_a] = px.get(key_a, 0.0) + mass
        py[key_b] = py.get(key_b, 0.0) + mass
    mi = 0.0
    for (key_a, key_b), pxy in joint.items():
        if pxy > 0.0 and px[key_a] > 0.0 and py[key_b] > 0.0:
            mi += pxy * math.log2(pxy / (px[key_a] * py[key_b]))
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
    if gamma is None:
        k = min(16, len(a), len(b))
        subset = np.vstack([a[:k], b[:k]])
        diffs = subset[:, None, :] - subset[None, :, :]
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
    a, b, _weights = _paired_particles(left, right, morphism=morphism, n=max(n, k + 2), seed=seed)
    return float(mutual_knn(a, b, k=k))


def linear_cka(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    n: int = 32,
    seed: int = 42,
) -> float:
    a, b, _weights = _paired_particles(left, right, morphism=morphism, n=max(n, 4), seed=seed)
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
        "entropy_delta_bits": generalized_entropy_bits(right if morphism is None else right.transport(morphism))
        - generalized_entropy_bits(left),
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
            "entropy_right_bits": generalized_entropy_bits(
                right if morphism is None else right.transport(morphism), seed=seed
            ),
        }
    except SpaceMismatchError:
        raise
