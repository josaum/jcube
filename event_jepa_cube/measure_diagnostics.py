"""Geometry and generalized Shannon diagnostics over typed measures.

Mixed Dirac / continuous / missing / bounded / future / computable values are
made commensurable in bits by discretizing samples on a shared support, while
geometry monitors reuse JCube's Platonic CKA and mutual-kNN primitives.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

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


def _digamma(x: float) -> float:
    value = float(x)
    result = 0.0
    while value < 6.0:
        result -= 1.0 / value
        value += 1.0
    inv = 1.0 / value
    inv2 = inv * inv
    return result + math.log(value) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))


def _continuous_component_records(measure: Measure) -> list[dict[str, Any]] | None:
    records = measure.params.get("continuous_components") if measure.params else None
    if not records:
        return None
    return [dict(record) for record in records]


def _law_record(measure: Measure) -> dict[str, Any] | None:
    kind = measure.continuous_kind or measure.kind
    if kind not in {
        MeasureKind.UNIFORM,
        MeasureKind.UNINFORMATIVE,
        MeasureKind.GAUSSIAN,
        MeasureKind.PREDICTIVE,
        MeasureKind.COMPUTABLE,
        MeasureKind.STUDENT_T,
    }:
        return None
    return {
        "kind": kind.value,
        "mean": list(measure.mean or measure.mean_vector()),
        "scale": list(measure.scale) if measure.scale is not None else None,
        "low": list(measure.low) if measure.low is not None else None,
        "high": list(measure.high) if measure.high is not None else None,
        "df": measure.df,
        "weight": 1.0,
    }


def _density_records(measure: Measure) -> list[dict[str, Any]] | None:
    records = _continuous_component_records(measure)
    if records is not None:
        return records
    record = _law_record(measure)
    return None if record is None else [record]


def _std_normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _component_density(record: Mapping[str, Any], point: FloatArray) -> float:
    kind = MeasureKind(str(record["kind"]))
    coords = np.asarray(point, dtype=np.float64)
    low = record.get("low")
    high = record.get("high")
    if low is not None and high is not None:
        lo = np.asarray(low, dtype=np.float64)
        hi = np.asarray(high, dtype=np.float64)
        if np.any(coords < lo) or np.any(coords > hi):
            return 0.0
    if kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}:
        if low is None or high is None:
            return 0.0
        density = 1.0
        for lo_i, hi_i in zip(low, high, strict=True):
            width = float(hi_i) - float(lo_i)
            if width <= 0.0:
                return 0.0
            density /= width
        return float(density)
    mean = np.asarray(record["mean"], dtype=np.float64)
    scale = np.asarray(record.get("scale") or np.ones(coords.shape[0]), dtype=np.float64)
    density = 1.0
    if kind in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE}:
        for x, mu, sig, lo_i, hi_i in zip(
            coords,
            mean,
            scale,
            low if low is not None else [None] * coords.shape[0],
            high if high is not None else [None] * coords.shape[0],
            strict=True,
        ):
            sigma = max(float(sig), 1e-12)
            z = (float(x) - float(mu)) / sigma
            axis = math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))
            if lo_i is not None and hi_i is not None:
                mass = _std_normal_cdf((float(hi_i) - float(mu)) / sigma) - _std_normal_cdf(
                    (float(lo_i) - float(mu)) / sigma
                )
                if mass <= 0.0:
                    return 0.0
                axis /= mass
            density *= axis
        return float(density)
    if kind is MeasureKind.STUDENT_T:
        if low is not None and high is not None:
            return math.nan
        nu = float(record.get("df") or 4.0)
        log_norm = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
        for x, mu, sig in zip(coords, mean, scale, strict=True):
            sigma = max(float(sig), 1e-12)
            z = (float(x) - float(mu)) / sigma
            density *= math.exp(log_norm - math.log(sigma) - 0.5 * (nu + 1.0) * math.log(1.0 + (z * z) / nu))
        return float(density)
    return math.nan


def _log_density(measure: Measure, point: FloatArray) -> float | None:
    records = _density_records(measure)
    if records is None:
        return None
    total = 0.0
    for record in records:
        density = _component_density(record, point)
        if math.isnan(density):
            return None
        total += float(record["weight"]) * density
    if total <= 0.0:
        return -math.inf
    return math.log(total)


def _mixture_entropy_bits(measure: Measure, *, n: int, seed: int) -> float | None:
    if _continuous_component_records(measure) is None:
        return None
    samples = _samples(measure, n=n, seed=seed)
    total = 0.0
    for row in samples:
        log_p = _log_density(measure, row)
        if log_p is None:
            return None
        if not math.isfinite(log_p):
            return 0.0
        total -= log_p
    return float((total / float(len(samples))) / math.log(2.0))


def _mixture_kl_bits(left: Measure, right: Measure, *, n: int, seed: int) -> float | None:
    if _continuous_component_records(left) is None and _continuous_component_records(right) is None:
        return None
    if _density_records(left) is None or _density_records(right) is None:
        return None
    samples = _samples(left, n=n, seed=seed)
    total = 0.0
    for row in samples:
        log_p = _log_density(left, row)
        log_q = _log_density(right, row)
        if log_p is None or log_q is None:
            return None
        if not math.isfinite(log_q):
            return math.inf
        if math.isfinite(log_p):
            total += log_p - log_q
    return float((total / float(len(samples))) / math.log(2.0))


def _analytic_continuous_entropy_bits(measure: Measure) -> float | None:
    if _continuous_component_records(measure) is not None:
        return None
    kind = measure.continuous_kind or measure.kind
    uniform_kinds = {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}
    if kind in uniform_kinds and measure.low is not None and measure.high is not None:
        total = 0.0
        for lo, hi in zip(measure.low, measure.high, strict=True):
            width = float(hi) - float(lo)
            if width <= 0.0:
                return 0.0
            total += math.log2(width)
        return total
    if kind in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE} and measure.scale is not None:
        if measure.low is not None and measure.high is not None:
            return None
        total = 0.0
        for sig in measure.scale:
            total += 0.5 * math.log2(2.0 * math.pi * math.e * max(float(sig), 1e-12) ** 2)
        return total
    if kind is MeasureKind.STUDENT_T and measure.scale is not None:
        if measure.low is not None and measure.high is not None:
            return None
        nu = float(measure.df if measure.df is not None else 4.0)
        total = 0.0
        for sig in measure.scale:
            beta = math.exp(math.lgamma(0.5) + math.lgamma(0.5 * nu) - math.lgamma(0.5 * (nu + 1.0)))
            nats = math.log(math.sqrt(nu) * max(float(sig), 1e-12) * beta) + 0.5 * (nu + 1.0) * (
                _digamma(0.5 * (nu + 1.0)) - _digamma(0.5 * nu)
            )
            total += nats / math.log(2.0)
        return total
    return None


def generalized_entropy_bits(measure: Measure, *, bins: int = 16, n: int = 128, seed: int = 42) -> float:
    """Generalized Shannon entropy in bits over mixed point-mass and density measures.

    Dirac laws return 0. Atomic / categorical laws use exact discrete Shannon
    entropy. Analytic Uniform, Gaussian, and Student-t laws use closed-form
    differential entropy. Empirical continuous particles fall back to a
    bin-dependent histogram estimator. Mixed measures report the convex
    combination of the atomic Shannon term and the continuous differential term.
    """
    if measure.kind is MeasureKind.DIRAC:
        return 0.0
    atom_weight = 1.0 if measure.atom_weight is None else float(measure.atom_weight)
    if measure.space.geometry == "discrete" or (atom_weight >= 1.0 and measure.kind is MeasureKind.EMPIRICAL):
        if measure.space.geometry == "discrete":
            masses: dict[tuple[int, ...], float] = {}
            for particle, weight in zip(measure.particles, measure.weights, strict=True):
                key = tuple(int(round(x)) for x in particle)
                masses[key] = masses.get(key, 0.0) + float(weight)
            return shannon_entropy_bits(list(masses.values()))
    if measure.kind is MeasureKind.MIXTURE and 0.0 < atom_weight < 1.0:
        atomic = measure.atomic_component()
        continuous = measure.continuous_component()
        atomic_h = 0.0 if atomic is None else generalized_entropy_bits(atomic, bins=bins, n=n, seed=seed)
        cont_h = 0.0 if continuous is None else generalized_entropy_bits(continuous, bins=bins, n=n, seed=seed)
        return float(atom_weight * atomic_h + (1.0 - atom_weight) * cont_h)
    mixture_entropy = _mixture_entropy_bits(measure, n=n, seed=seed)
    if mixture_entropy is not None:
        return float(mixture_entropy)
    analytic = _analytic_continuous_entropy_bits(measure)
    if analytic is not None:
        return float(analytic)
    samples = _samples(measure, n=n, seed=seed)
    if measure.low is not None and measure.high is not None and np.array_equal(measure.low, measure.high):
        return 0.0
    if np.array_equal(samples, np.broadcast_to(samples[:1], samples.shape)):
        return 0.0
    low, high = _support_box(measure, samples)
    probs = _histogram_probs(samples, bins=bins, low=low, high=high)
    entropy = float(shannon_entropy_bits(probs))
    kind = measure.continuous_kind or measure.kind
    bounded_density = {
        MeasureKind.GAUSSIAN,
        MeasureKind.PREDICTIVE,
        MeasureKind.COMPUTABLE,
        MeasureKind.STUDENT_T,
    }
    if kind in bounded_density and measure.low is not None and measure.high is not None:
        for lo, hi in zip(measure.low, measure.high, strict=True):
            width = max(float(hi) - float(lo), 1e-12) / float(bins)
            entropy += math.log2(width)
    return entropy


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
    mixture_entropy = _mixture_entropy_bits(measure, n=n, seed=seed)
    if mixture_entropy is not None:
        return float(mixture_entropy)
    analytic = _analytic_continuous_entropy_bits(measure)
    if analytic is not None:
        return float(analytic)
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
    if left is transported:
        return 0.0
    return _mixed_kl_bits(left, transported, bins=bins, n=n, seed=seed)


def _atomic_mass(measure: Measure) -> float:
    return 1.0 if measure.atom_weight is None else float(measure.atom_weight)


def _kl_from_masses(pa: dict[Any, float], pb: dict[Any, float]) -> float:
    total = 0.0
    for key, mass in pa.items():
        if mass <= 0.0:
            continue
        ref = pb.get(key, 0.0)
        if ref <= 0.0:
            return math.inf
        total += mass * math.log2(mass / ref)
    return float(total)


def _discrete_kl_bits(left: Measure, right: Measure) -> float:
    if left.space.geometry == "discrete" or right.space.geometry == "discrete":
        return _kl_from_masses(_discrete_masses(left), _discrete_masses(right))
    return _kl_from_masses(_particle_masses(left), _particle_masses(right))


def _particle_masses(measure: Measure) -> dict[tuple[float, ...], float]:
    masses: dict[tuple[float, ...], float] = {}
    for particle, weight in zip(measure.particles, measure.weights, strict=True):
        key = tuple(float(x) for x in particle)
        masses[key] = masses.get(key, 0.0) + float(weight)
    total = sum(masses.values())
    if total <= 0.0:
        return masses
    return {key: value / total for key, value in masses.items()}


def _uniform_kl_bits(left: Measure, right: Measure) -> float | None:
    if left.low is None or left.high is None or right.low is None or right.high is None:
        return None
    total = 0.0
    for l0, l1, r0, r1 in zip(left.low, left.high, right.low, right.high, strict=True):
        if l0 < r0 or l1 > r1:
            return math.inf
        left_w = float(l1) - float(l0)
        right_w = float(r1) - float(r0)
        if left_w <= 0.0 or right_w <= 0.0:
            if left_w <= 0.0 and right_w <= 0.0 and left_w == right_w and l0 == r0:
                continue
            return math.inf
        total += math.log2(right_w / left_w)
    return total


def _gaussian_kl_bits(left: Measure, right: Measure) -> float | None:
    if left.mean is None or right.mean is None or left.scale is None or right.scale is None:
        return None
    total = 0.0
    for mu_p, sig_p, mu_q, sig_q in zip(left.mean, left.scale, right.mean, right.scale, strict=True):
        sp = max(float(sig_p), 1e-12)
        sq = max(float(sig_q), 1e-12)
        total += math.log2(sq / sp) + ((sp * sp + (float(mu_p) - float(mu_q)) ** 2) / (2.0 * sq * sq) - 0.5) / math.log(
            2.0
        )
    return float(total)


def _mixed_kl_bits(left: Measure, right: Measure, *, bins: int, n: int, seed: int) -> float:
    left_atom = _atomic_mass(left)
    right_atom = _atomic_mass(right)
    left_cont = 1.0 - left_atom
    right_cont = 1.0 - right_atom
    mixed_atomic = (left.kind is MeasureKind.MIXTURE and 0.0 < left_atom < 1.0) or (
        right.kind is MeasureKind.MIXTURE and 0.0 < right_atom < 1.0
    )
    if mixed_atomic:
        atomic_kl = 0.0
        cont_kl = 0.0
        if left_atom > 0.0:
            if right_atom <= 0.0:
                return math.inf
            left_atomic = left.atomic_component() or left
            right_atomic = right.atomic_component() or right
            atomic_kl = _discrete_kl_bits(left_atomic, right_atomic)
        if left_cont > 0.0:
            if right_cont <= 0.0:
                return math.inf
            left_c = left.continuous_component() or left
            right_c = right.continuous_component() or right
            cont_kl = _mixed_kl_bits(left_c, right_c, bins=bins, n=n, seed=seed)
        mix_kl = 0.0
        if left_atom > 0.0:
            if right_atom <= 0.0:
                return math.inf
            mix_kl += left_atom * math.log2(left_atom / right_atom)
        if left_cont > 0.0:
            if right_cont <= 0.0:
                return math.inf
            mix_kl += left_cont * math.log2(left_cont / right_cont)
        return float(mix_kl + left_atom * atomic_kl + left_cont * cont_kl)
    if left_atom > 0.0 and right_atom <= 0.0 and left.space.geometry != "discrete":
        return math.inf
    if left.space.geometry == "discrete" or (left_atom >= 1.0 and right_atom >= 1.0):
        return _discrete_kl_bits(left, right)
    if left.kind is MeasureKind.DIRAC and right.kind is MeasureKind.DIRAC:
        return 0.0 if left.particles == right.particles else math.inf
    if left_cont > 0.0 and right_cont <= 0.0:
        return math.inf
    mixture_kl = _mixture_kl_bits(left, right, n=n, seed=seed)
    if mixture_kl is not None:
        return float(mixture_kl)
    left_kind = left.continuous_kind or left.kind
    right_kind = right.continuous_kind or right.kind
    if left_kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE} and right_kind in {
        MeasureKind.UNIFORM,
        MeasureKind.UNINFORMATIVE,
    }:
        analytic = _uniform_kl_bits(left, right)
        if analytic is not None:
            return float(analytic)
    if left_kind is MeasureKind.GAUSSIAN and right_kind is MeasureKind.GAUSSIAN:
        if left.low is None and left.high is None and right.low is None and right.high is None:
            analytic = _gaussian_kl_bits(left, right)
            if analytic is not None:
                return float(analytic)
        if (
            left.low is not None
            and left.high is not None
            and right.low is not None
            and right.high is not None
            and any(
                l0 > r1 or l1 < r0 for l0, l1, r0, r1 in zip(left.low, left.high, right.low, right.high, strict=True)
            )
        ):
            return math.inf
    a, b = _aligned_samples(left, right, morphism=None, n=n, seed=seed)
    lo = np.minimum(a.min(axis=0), b.min(axis=0))
    hi = np.maximum(a.max(axis=0), b.max(axis=0))
    pa = _histogram_masses(a, bins=bins, low=lo, high=hi)
    pb = _histogram_masses(b, bins=bins, low=lo, high=hi)
    total = 0.0
    for key, mass in pa.items():
        ref = pb.get(key, 0.0)
        if mass > 0.0 and ref <= 0.0:
            return math.inf
        if mass > 0.0:
            total += mass * math.log2(mass / ref)
    return float(total)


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
        "entropy_delta_bits": generalized_entropy_bits(
            right if morphism is None else right.transport(morphism), seed=seed
        )
        - generalized_entropy_bits(left, seed=seed),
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
