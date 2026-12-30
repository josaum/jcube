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

from .measure_algebra import (
    Measure,
    MeasureKind,
    Morphism,
    SpaceMismatchError,
    _continuous_component_record,
    _interval_log_mass,
)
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
    return _continuous_component_record(measure, 1.0)


def _density_records(measure: Measure) -> list[dict[str, Any]] | None:
    records = _continuous_component_records(measure)
    if records is not None:
        return records
    record = _law_record(measure)
    return None if record is None else [record]


def _component_log_density(record: Mapping[str, Any], point: FloatArray) -> float | None:
    if "particles" in record:
        # Empirical laws have no analytic density. Use the histogram estimator.
        return None
    kind = MeasureKind(str(record["kind"]))
    low, high = record.get("low"), record.get("high")
    if low is not None and high is not None:
        lo = np.asarray(low, dtype=np.float64)
        hi = np.asarray(high, dtype=np.float64)
        if np.any(point < lo) or np.any(point > hi):
            return -math.inf
        if kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}:
            widths = hi - lo
            if np.any(widths <= 0.0):
                return -math.inf
            return -float(np.log(widths).sum())

    mean = np.asarray(record["mean"], dtype=np.float64)
    scale = np.asarray(record.get("scale") or np.ones_like(point), dtype=np.float64)
    scale = np.abs(scale) if kind is MeasureKind.STUDENT_T else np.maximum(scale, 1e-12)
    if np.any(scale == 0.0):
        return None
    z = (point - mean) / scale
    if kind is MeasureKind.STUDENT_T:
        nu = float(record.get("df") or 4.0)
        log_norm = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
        axes = log_norm - np.log(scale) - 0.5 * (nu + 1.0) * np.log1p(z * z / nu)
    elif kind in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE}:
        axes = -0.5 * math.log(2.0 * math.pi) - np.log(scale) - 0.5 * z * z
    else:
        return None

    log_density = float(axes.sum())
    if low is not None and high is not None:
        for alpha, beta in zip((lo - mean) / scale, (hi - mean) / scale, strict=True):
            log_mass = _interval_log_mass(kind, float(alpha), float(beta), record.get("df"))
            if log_mass == -math.inf:
                return -math.inf
            log_density -= log_mass
    return log_density


def _log_density(records: Sequence[Mapping[str, Any]], point: FloatArray) -> float | None:
    total = -math.inf
    for record in records:
        weight = float(record["weight"])
        if weight <= 0.0:
            continue
        log_density = _component_log_density(record, point)
        if log_density is None:
            return None
        total = float(np.logaddexp(total, math.log(weight) + log_density))
    return total


def _mixture_entropy_bits(measure: Measure, *, n: int, seed: int) -> float | None:
    records = _density_records(measure)
    if records is None or any("particles" in record for record in records):
        return None
    samples = _samples(measure, n=n, seed=seed)
    total = 0.0
    for row in samples:
        log_p = _log_density(records, row)
        if log_p is None:
            return None
        if not math.isfinite(log_p):
            return None
        total -= log_p
    return float((total / float(len(samples))) / math.log(2.0))


def _is_degenerate_uniform_record(record: Mapping[str, Any]) -> bool:
    kind = MeasureKind(str(record["kind"]))
    low, high = record.get("low"), record.get("high")
    if kind not in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE} or low is None or high is None:
        return False
    return all(float(lo) == float(hi) for lo, hi in zip(low, high, strict=True))


def _split_degenerate_uniforms(measure: Measure) -> Measure:
    """Promote point-mass Uniform(x, x) components inside a mixture to explicit atomic mass."""
    records = _continuous_component_records(measure)
    if not records or not any(_is_degenerate_uniform_record(r) for r in records):
        return measure
    atom_mass = _atomic_mass(measure)
    cont_scale = 1.0 - atom_mass
    atomic_particles: list[tuple[float, ...]] = []
    atomic_weights: list[float] = []
    if atom_mass > 0.0:
        atomic = measure.atomic_component() or measure
        atomic_particles.extend(atomic.particles)
        atomic_weights.extend(atom_mass * float(w) for w in atomic.weights)
    kept_continuous: list[dict[str, Any]] = []
    for record in records:
        w = cont_scale * float(record["weight"])
        if w <= 0.0:
            continue
        if _is_degenerate_uniform_record(record):
            atomic_particles.append(tuple(float(x) for x in record["low"]))
            atomic_weights.append(w)
        else:
            item = dict(record)
            item["weight"] = w
            kept_continuous.append(item)
    new_atom_weight = sum(atomic_weights)
    if not kept_continuous:
        return Measure.empirical(
            measure.space,
            atomic_particles,
            atomic_weights,
            value_kind=measure.value_kind,
            provenance=measure.provenance,
        )
    cont_total = sum(float(r["weight"]) for r in kept_continuous)
    for item in kept_continuous:
        item["weight"] = float(item["weight"]) / cont_total
    continuous = Measure(
        space=measure.space,
        kind=MeasureKind.MIXTURE,
        value_kind=measure.value_kind,
        particles=measure.particles,
        weights=measure.weights,
        mean=measure.mean,
        scale=measure.scale,
        low=measure.low,
        high=measure.high,
        df=measure.df,
        provenance=measure.provenance,
        atom_weight=0.0,
        continuous_kind=MeasureKind(str(kept_continuous[0]["kind"])),
        params={"continuous_components": tuple(kept_continuous)},
    )
    if new_atom_weight <= 0.0:
        return continuous
    atomic_m = Measure.empirical(
        measure.space,
        atomic_particles,
        atomic_weights,
        value_kind=measure.value_kind,
        provenance=measure.provenance,
    )
    return Measure.mixture(
        measure.space,
        atomic_m,
        continuous,
        atom_weight=new_atom_weight,
        value_kind=measure.value_kind,
        provenance=measure.provenance,
    )


def _density_kl_bits(left: Measure, right: Measure, *, n: int, seed: int) -> float | None:
    """Estimate E_left[log2(p/q)] using both densities at the same draws."""
    p, q = _density_records(left), _density_records(right)
    if p is None or q is None or any("particles" in record for record in (*p, *q)):
        return None
    active_q = [r for r in q if float(r["weight"]) > 0.0]
    if not active_q:
        return math.inf
    # Transformed mixtures can carry bounds only on their component records.
    # Check known support mismatches even when a small sample misses the tails.
    if all(r["low"] is not None and r["high"] is not None for r in active_q):
        low = np.min([r["low"] for r in active_q], axis=0)
        high = np.max([r["high"] for r in active_q], axis=0)
        for r in p:
            if r["weight"] <= 0.0:
                continue
            if r["low"] is None or r["high"] is None or np.any(r["low"] < low) or np.any(r["high"] > high):
                return math.inf
    # Gaussian cross-entropy requires a finite second moment of the source.
    gaussian_kinds = {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE}
    if all(r["kind"] in gaussian_kinds or r["low"] is not None for r in active_q) and any(
        r["kind"] == MeasureKind.STUDENT_T and r["weight"] > 0.0 and r["low"] is None and (r["df"] or 4.0) <= 2.0
        for r in p
    ):
        return math.inf
    samples = _samples(left, n=n, seed=seed)
    total = 0.0
    for row in samples:
        log_p = _log_density(p, row)
        log_q = _log_density(active_q, row)
        if log_p is None or log_q is None:
            return None
        if not math.isfinite(log_p) or not math.isfinite(log_q):
            return math.inf
        total += log_p - log_q
    return max(0.0, total / (len(samples) * math.log(2.0)))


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
        log_beta = math.lgamma(0.5) + math.lgamma(0.5 * nu) - math.lgamma(0.5 * (nu + 1.0))
        unit_nats = 0.5 * math.log(nu) + log_beta + 0.5 * (nu + 1.0) * (_digamma(0.5 * (nu + 1.0)) - _digamma(0.5 * nu))
        # Reflection preserves entropy. Only a zero scale needs the degenerate fallback.
        return sum(unit_nats + math.log(abs(sig) or 1e-12) for sig in measure.scale) / math.log(2.0)
    return None


def generalized_entropy_bits(measure: Measure, *, bins: int = 16, n: int = 128, seed: int = 42) -> float:
    """Generalized Shannon entropy in bits over mixed point-mass and density measures.

    Dirac laws return 0. Atomic / categorical laws use exact discrete Shannon
    entropy. Analytic Uniform, Gaussian, and Student-t laws use closed-form
    differential entropy; bounded analytic laws and continuous mixtures use
    exact log-density evaluation in O(n * d). Empirical continuous particles
    fall back to a bin-dependent histogram estimator. Mixed atomic+continuous
    measures satisfy Radon-Nikodym additivity:
    ``H(μ) = H_2(α) + α H(μ_atom) + (1 - α) h(μ_cont)``.
    """
    if measure.kind is MeasureKind.DIRAC:
        return 0.0
    measure = _split_degenerate_uniforms(measure)
    atom_weight = 1.0 if measure.atom_weight is None else float(measure.atom_weight)
    if measure.space.geometry == "discrete":
        return shannon_entropy_bits(list(_discrete_masses(measure).values()))
    if measure.kind is MeasureKind.MIXTURE and 0.0 < atom_weight < 1.0:
        atomic = measure.atomic_component()
        continuous = measure.continuous_component()
        atomic_h = 0.0 if atomic is None else generalized_entropy_bits(atomic, bins=bins, n=n, seed=seed)
        cont_h = 0.0 if continuous is None else generalized_entropy_bits(continuous, bins=bins, n=n, seed=seed)
        mix_h = shannon_entropy_bits([atom_weight, 1.0 - atom_weight])
        return float(mix_h + atom_weight * atomic_h + (1.0 - atom_weight) * cont_h)
    analytic = _analytic_continuous_entropy_bits(measure)
    if analytic is not None:
        return float(analytic)
    mixture_entropy = _mixture_entropy_bits(measure, n=n, seed=seed)
    if mixture_entropy is not None:
        return float(mixture_entropy)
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
    """Commensurable non-negative Shannon entropy in bits on a shared support grid."""
    if measure.kind is MeasureKind.DIRAC:
        return 0.0
    if measure.space.geometry == "discrete":
        return shannon_entropy_bits(list(_discrete_masses(measure).values()))
    if measure.low is not None and measure.high is not None and np.array_equal(measure.low, measure.high):
        return 0.0
    samples = _samples(measure, n=n, seed=seed)
    if np.array_equal(samples, np.broadcast_to(samples[:1], samples.shape)):
        return 0.0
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
    left = _split_degenerate_uniforms(left)
    right = _split_degenerate_uniforms(right)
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
    # Closed forms apply to standalone laws, never a mixture's first component.
    uniform_kinds = {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}
    if left.kind in uniform_kinds and right.kind in uniform_kinds:
        analytic = _uniform_kl_bits(left, right)
        if analytic is not None:
            return float(analytic)
    gaussian_kinds = {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE}
    if (
        left.kind in gaussian_kinds
        and right.kind in gaussian_kinds
        and left.mean is not None
        and left.scale is not None
        and right.mean is not None
        and right.scale is not None
    ):
        if left.low is None and left.high is None and right.low is None and right.high is None:
            analytic = _gaussian_kl_bits(left, right)
            if analytic is not None:
                return float(analytic)
    density_kl = _density_kl_bits(left, right, n=n, seed=seed)
    if density_kl is not None:
        return density_kl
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
    if n_projections < 1:
        raise ValueError("n_projections must be a positive integer")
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


def _pairwise_sq_dists(x: FloatArray, y: FloatArray) -> FloatArray:
    """Compute O(n_x * n_y) squared Euclidean distances with large-offset stability."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size == 0 or y_arr.size == 0:
        return np.zeros((x_arr.shape[0], y_arr.shape[0]), dtype=np.float64)
    # Direct differences avoid Gram-matrix cancellation when coordinates share a large offset.
    block = 256
    out = np.empty((x_arr.shape[0], y_arr.shape[0]), dtype=np.float64)
    for start in range(0, y_arr.shape[0], block):
        stop = min(start + block, y_arr.shape[0])
        delta = x_arr[:, None, :] - y_arr[None, start:stop, :]
        out[:, start:stop] = np.sum(delta * delta, axis=2)
    return out


def rbf_mmd(
    left: Measure,
    right: Measure,
    *,
    morphism: Morphism | None = None,
    n: int = 64,
    seed: int = 42,
    gamma: float | None = None,
) -> float:
    if n < 2:
        raise ValueError("rbf_mmd requires n >= 2 samples for unbiased estimation")
    a, b = _aligned_samples(left, right, morphism=morphism, n=n, seed=seed)
    if gamma is None:
        k = min(16, len(a), len(b))
        subset = np.vstack([a[:k], b[:k]])
        med = float(np.median(_pairwise_sq_dists(subset, subset)))
        gamma = 1.0 / max(med, 1e-6)

    def _kernel(x: FloatArray, y: FloatArray) -> FloatArray:
        return np.asarray(np.exp(-gamma * _pairwise_sq_dists(x, y)), dtype=np.float64)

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
