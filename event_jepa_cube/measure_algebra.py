"""Typed embedding spaces, Dirac atoms, mixed measures, and composable morphisms.

Every embedding lives in a named ``Space``. Comparing or combining objects from
incompatible spaces without an explicit ``Morphism`` raises ``SpaceMismatchError``.
Runtime is Arrow-first and zero-``torch`` (``INV-002``).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from statistics import NormalDist
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

WIRE_VERSION = "jcube-measure-v1"

FloatArray = NDArray[np.float64]


class SpaceMismatchError(TypeError):
    """Raised when typed spaces cannot be compared, combined, or transported."""


class MeasureKind(StrEnum):
    """Representation family of a generalized measure."""

    DIRAC = "dirac"
    EMPIRICAL = "empirical"
    GAUSSIAN = "gaussian"
    STUDENT_T = "student_t"
    UNIFORM = "uniform"
    MIXTURE = "mixture"
    UNINFORMATIVE = "uninformative"
    PREDICTIVE = "predictive"
    COMPUTABLE = "computable"


class ValueKind(StrEnum):
    """Semantic role of a field value inside the generalized measure framework."""

    OBSERVED = "observed"
    DISTRIBUTION = "distribution"
    BOUNDED = "bounded"
    MISSING = "missing"
    FUTURE = "future"
    COMPUTABLE = "computable"


def _finite_tuple(values: Sequence[float], *, dim: int, name: str) -> tuple[float, ...]:
    coords = tuple(float(v) for v in values)
    if len(coords) != dim:
        raise ValueError(f"{name} dimension {len(coords)} != space dimension {dim}")
    if not all(math.isfinite(v) for v in coords):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")
    return coords


def _as_matrix(rows: Sequence[Sequence[float]] | FloatArray, *, dim: int, name: str) -> FloatArray:
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(f"{name} must be a 2D array with {dim} columns")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one particle")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")
    return arr


def _native_required() -> bool:
    return os.environ.get("JCUBE_REQUIRE_NATIVE") == "1"


def _beta_lower(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta on the fast branch x <= (a + 1) / (a + b + 2)."""
    if x == 0.0:
        return 0.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    prefactor = math.exp(a * math.log(x) + b * math.log1p(-x) - log_beta) / a
    # Evaluate the continued fraction (DLMF 8.17.22) by modified Lentz iteration.
    c = 1.0
    d = 1.0 / (1.0 - (a + b) * x / (a + 1.0))
    fraction = d
    for m in range(1, 201):
        k = a + 2 * m
        even = m * (b - m) * x / ((k - 1.0) * k)
        odd = -(a + m) * (a + b + m) * x / (k * (k + 1.0))
        for coefficient in (even, odd):
            d = 1.0 / ((1.0 + coefficient * d) or 1e-300)
            c = (1.0 + coefficient / c) or 1e-300
            delta = c * d
            fraction *= delta
        if abs(delta - 1.0) < 1e-14:
            return prefactor * fraction
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _student_t_interval_mass(low: float, high: float, df: float) -> float:
    """Probability of a standardized Student-t interval, using symmetry in either tail."""
    if high <= low:
        return 0.0
    # At very large df the normal limit is more accurate than subtracting nearly equal lgammas.
    if df >= 1e8:
        return math.exp(_normal_interval_stats(low, high)[0])

    def half_masses(x: float) -> tuple[float, float]:
        # Compute P(0 < T < |x|) and P(T > |x|), choosing the faster beta expansion.
        square = x * x
        if square < 3.0 * df / (df + 2.0):
            center = 0.5 * _beta_lower(0.5, df / 2.0, square / (df + square))
            return center, 0.5 - center
        tail = 0.5 * _beta_lower(df / 2.0, 0.5, df / (df + square))
        return 0.5 - tail, tail

    left_center, left_tail = half_masses(low)
    right_center, right_tail = half_masses(high)
    if low < 0.0 < high:
        return left_center + right_center
    if max(left_center, right_center) < 0.25:
        return abs(right_center - left_center)
    return abs(right_tail - left_tail)


def _standard_normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _normal_interval_stats(low: float, high: float) -> tuple[float, float]:
    """Log mass and conditional mean of a standard normal on a nonempty interval."""
    if high <= low:
        raise ValueError("Gaussian truncation has empty probability mass on the requested support")
    if high <= 0.0:
        log_mass, mean = _normal_interval_stats(-high, -low)
        return log_mass, -mean

    width = high - low
    if width * max(1.0, high) < 1e-3:
        # Midpoint expansions avoid subtracting nearly equal CDFs and PDFs.
        mid = low + width / 2.0
        correction = (mid * mid - 1.0) * width * width / 24.0
        log_mass = math.log(width) - 0.5 * (math.log(2.0 * math.pi) + mid * mid) + math.log1p(correction)
        return log_mass, mid - mid * width * width / 12.0

    if low >= 30.0:
        # Factor out the density at low before it underflows. Laplace's continued
        # fraction evaluates the Mills ratio Q(x)/phi(x) in the far tail.
        def mills(x: float) -> float:
            fraction = 0.0
            for i in range(8, 0, -1):
                fraction = i / (x + fraction)
            return 1.0 / (x + fraction)

        delta = -0.5 * width * (high + low)
        area = mills(low) - math.exp(delta) * mills(high)
        return math.log(area) - 0.5 * (math.log(2.0 * math.pi) + low * low), -math.expm1(delta) / area

    if low >= 0.0:
        mass = _standard_normal_cdf(-low) - _standard_normal_cdf(-high)
    else:
        mass = 0.5 * (math.erf(high / math.sqrt(2.0)) - math.erf(low / math.sqrt(2.0)))
    return math.log(mass), (_standard_normal_pdf(low) - _standard_normal_pdf(high)) / mass


def _interval_log_mass(kind: MeasureKind, low: float, high: float, df: float | None) -> float:
    if high <= low:
        return -math.inf
    if kind is MeasureKind.STUDENT_T:
        mass = _student_t_interval_mass(low, high, df or 4.0)
        return math.log(mass) if mass > 0.0 else -math.inf
    return _normal_interval_stats(low, high)[0]


def _standard_normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _truncated_mean(mu: float, sigma: float, low: float, high: float, df: float | None) -> float:
    """Conditional mean of a Gaussian or Student-t coordinate on [low, high]."""
    if high < low:
        raise ValueError("truncated support high must be >= low")
    if high == low:
        return float(low)
    scale = abs(sigma) if df is not None and sigma != 0.0 else max(sigma, 1e-12)
    a, b = (low - mu) / scale, (high - mu) / scale
    if df is None or df >= 1e8:
        return mu + scale * _normal_interval_stats(a, b)[1]

    # Integrate x times the standard t density. At df=1 the primitive is logarithmic.
    mass = _student_t_interval_mass(a, b, df)
    if mass <= 0.0:
        raise ValueError("Student-t truncation has empty probability mass on the requested support")
    left, right = math.log1p(a * a / df), math.log1p(b * b / df)
    exponent = 0.5 * (1.0 - df)
    integral = right - left
    if exponent != 0.0:
        largest = max(exponent * left, exponent * right)
        difference = -math.expm1(-abs(exponent * (right - left)))
        integral = math.copysign(math.exp(largest) * difference / abs(exponent), right - left)
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
    return mu + scale * 0.5 * df * math.exp(log_norm) * integral / mass


def _truncated_normal_draws(
    rng: np.random.Generator,
    mean: FloatArray,
    scale: FloatArray,
    low: FloatArray,
    high: FloatArray,
    n: int,
) -> FloatArray:
    draws = np.empty((n, mean.shape[0]), dtype=np.float64)
    normal = NormalDist()
    for axis in range(mean.shape[0]):
        sig = max(float(scale[axis]), 1e-12)
        alpha = (float(low[axis]) - float(mean[axis])) / sig
        beta = (float(high[axis]) - float(mean[axis])) / sig
        if beta <= alpha:
            raise ValueError("Gaussian truncation has empty probability mass on the requested support")
        sign = -1.0 if beta <= 0.0 else 1.0
        if sign < 0.0:
            alpha, beta = -beta, -alpha
        width = beta - alpha
        if alpha >= 1.0 or width <= 1.0:
            # At the nearest point to zero the log-density tangent gives a
            # truncated exponential envelope (uniform when the slope is zero).
            rate = max(alpha, 0.0)
            z = np.empty(n, dtype=np.float64)
            count = 0
            while count < n:
                u = rng.random(n - count)
                if rate > 0.0:
                    offsets = -np.log1p(u * math.expm1(-rate * width)) / rate
                else:
                    offsets = alpha + width * u
                accepted = offsets[rng.random(len(u)) < np.exp(-0.5 * offsets**2)]
                z[count : count + len(accepted)] = rate + accepted
                count += len(accepted)
        else:
            probabilities = rng.uniform(_standard_normal_cdf(alpha), _standard_normal_cdf(beta), size=n)
            probabilities = np.clip(probabilities, math.nextafter(0.0, 1.0), math.nextafter(1.0, 0.0))
            z = np.fromiter(map(normal.inv_cdf, probabilities), dtype=np.float64, count=n)
        draws[:, axis] = np.clip(mean[axis] + sign * sig * z, low[axis], high[axis])
    return draws


def _sample_1d_pos_student_t(
    rng: np.random.Generator,
    a: float,
    b: float,
    df: float,
    n: int,
) -> FloatArray:
    """Exact 1D draws from standardized Student-t(df) conditioned on [a, b] with 0 <= a < b."""
    if n == 0:
        return np.empty(0, dtype=np.float64)
    log_g_a = -0.5 * (df + 1.0) * math.log1p(a * a / df)
    log_g_b = -0.5 * (df + 1.0) * math.log1p(b * b / df)
    if log_g_a - log_g_b <= 2.0:
        out = np.empty(n, dtype=np.float64)
        count = 0
        while count < n:
            need = max(n - count, 16)
            u = rng.uniform(a, b, size=need)
            log_ratio = -0.5 * (df + 1.0) * np.log1p(u * u / df) - log_g_a
            accepted = u[np.log(rng.random(need)) < log_ratio]
            take = min(len(accepted), n - count)
            if take:
                out[count : count + take] = accepted[:take]
                count += take
        return out
    if a == 0.0:
        split = min(b, math.sqrt(df * math.expm1(4.0 / (df + 1.0))))
        if split <= 0.0 or split >= b:
            split = 0.5 * b
        mass_left = _student_t_interval_mass(0.0, split, df)
        mass_right = _student_t_interval_mass(split, b, df)
        total = mass_left + mass_right
        if total <= 0.0:
            raise ValueError("Student-t truncation has empty probability mass on the requested support")
        n_left = int(rng.binomial(n, mass_left / total))
        left_draws = _sample_1d_pos_student_t(rng, 0.0, split, df, n_left)
        right_draws = _sample_1d_pos_student_t(rng, split, b, df, n - n_left)
        combined = np.concatenate([left_draws, right_draws])
        rng.shuffle(combined)
        return combined
    # Log-convex power-law envelope on [a, b] (0 < a < b):
    # (1 + t^2 / df)^(-(df+1)/2) <= (1 + a^2 / df)^(-(df+1)/2) * (t / a)^(-gamma)
    # where gamma = (df + 1) * a^2 / (df + a^2) > 0 (proved in TailFlow.MeasureAlgebra).
    gamma = (df + 1.0) * (a * a) / (df + a * a)
    log_r = math.log(b / a)
    p = 1.0 - gamma
    out = np.empty(n, dtype=np.float64)
    count = 0
    while count < n:
        need = max(n - count, 16)
        u = rng.random(need)
        if abs(p) < 1e-8:
            t = a * np.exp(u * log_r)
        elif p > 0.0:
            t = a * np.exp(np.log1p(u * math.expm1(p * log_r)) / p)
        else:
            q = -p
            t = a * np.exp(-np.log1p(u * math.expm1(-q * log_r)) / q)
        log_ratio = (-0.5 * (df + 1.0) * np.log1p(t * t / df) - log_g_a) + gamma * np.log(t / a)
        accepted = t[np.log(rng.random(need)) < log_ratio]
        take = min(len(accepted), n - count)
        if take:
            out[count : count + take] = accepted[:take]
            count += take
    return out


def _truncated_student_t_draws(
    rng: np.random.Generator,
    mean: FloatArray,
    scale: FloatArray,
    df: float,
    low: FloatArray,
    high: FloatArray,
    n: int,
) -> FloatArray:
    """Per-axis independent draws from a product Student-t conditioned on [low, high]."""
    if df >= 1e8:
        return _truncated_normal_draws(rng, mean, np.abs(scale), low, high, n)
    draws = np.empty((n, mean.shape[0]), dtype=np.float64)
    for axis in range(mean.shape[0]):
        lo = float(low[axis])
        hi = float(high[axis])
        mu = float(mean[axis])
        if hi < lo:
            raise ValueError("Student-t truncation has empty probability mass on the requested support")
        sig = abs(float(scale[axis]))
        if sig == 0.0:
            if lo <= mu <= hi:
                draws[:, axis] = mu
                continue
            raise ValueError("Student-t truncation has empty probability mass on the requested support")
        if hi == lo:
            draws[:, axis] = lo
            continue
        a = (lo - mu) / sig
        b = (hi - mu) / sig
        if b <= a:
            raise ValueError("Student-t truncation has empty probability mass on the requested support")
        if a >= 0.0:
            z = _sample_1d_pos_student_t(rng, a, b, df, n)
        elif b <= 0.0:
            z = -_sample_1d_pos_student_t(rng, -b, -a, df, n)
        else:
            mass_neg = _student_t_interval_mass(a, 0.0, df)
            mass_pos = _student_t_interval_mass(0.0, b, df)
            total = mass_neg + mass_pos
            if total <= 0.0:
                raise ValueError("Student-t truncation has empty probability mass on the requested support")
            n_neg = int(rng.binomial(n, mass_neg / total))
            neg_draws = -_sample_1d_pos_student_t(rng, 0.0, -a, df, n_neg)
            pos_draws = _sample_1d_pos_student_t(rng, 0.0, b, df, n - n_neg)
            z = np.concatenate([neg_draws, pos_draws])
            rng.shuffle(z)
        draws[:, axis] = np.clip(mu + sig * z, lo, hi)
    return draws


def _component_measure(space: Space, component: Mapping[str, Any]) -> Measure:
    kind = MeasureKind(str(component["kind"]))
    if "particles" in component:
        value_kind = (
            ValueKind.FUTURE
            if kind is MeasureKind.PREDICTIVE
            else ValueKind.COMPUTABLE
            if kind is MeasureKind.COMPUTABLE
            else ValueKind.DISTRIBUTION
        )
        return Measure(
            space=space,
            kind=kind,
            value_kind=value_kind,
            particles=component["particles"],
            weights=component["weights"],
            low=component.get("low"),
            high=component.get("high"),
            atom_weight=0.0,
        )
    mean = tuple(float(x) for x in component["mean"])
    scale = tuple(float(x) for x in component.get("scale") or (1.0,) * space.dimension)
    if kind is MeasureKind.STUDENT_T:
        base = Measure.student_t(space, mean, scale, df=float(component.get("df") or 4.0), n_particles=8)
    elif kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}:
        base = Measure.uniform(space, component["low"], component["high"], kind=kind)
    else:
        base = Measure.gaussian(space, mean, scale, n_particles=8, kind=kind)
    low = component.get("low")
    high = component.get("high")
    if low is None or high is None or kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}:
        return base
    return _condition_bounds(base, tuple(low), tuple(high), value_kind=base.value_kind, provenance=base.provenance)


def _continuous_component_record(measure: Measure, weight: float) -> dict[str, Any]:
    record: dict[str, Any] = {
        "kind": (measure.continuous_kind or measure.kind).value,
        "mean": list(measure.mean or measure.mean_vector()),
        "scale": list(measure.scale) if measure.scale is not None else None,
        "low": list(measure.low) if measure.low is not None else None,
        "high": list(measure.high) if measure.high is not None else None,
        "df": measure.df,
        "weight": float(weight),
    }
    # A derived or predicted cloud has no analytic location. Its mean is only a summary.
    if measure.mean is None:
        record.update(particles=measure.particles, weights=measure.weights)
    return record


def _continuous_kinds() -> set[MeasureKind]:
    return {
        MeasureKind.GAUSSIAN,
        MeasureKind.STUDENT_T,
        MeasureKind.UNIFORM,
        MeasureKind.UNINFORMATIVE,
        MeasureKind.PREDICTIVE,
        MeasureKind.COMPUTABLE,
    }


def _normalize_weights(weights: Sequence[float] | None, n: int) -> tuple[float, ...]:
    if weights is None:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError("weights must match the number of particles")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be finite and non-negative")
        total = float(w.sum())
        if total <= 0.0:
            raise ValueError("weights must sum to a positive value")
        w = w / total
    return tuple(float(x) for x in w)


@dataclass(frozen=True)
class Space:
    """Named embedding / value space with geometry and provenance."""

    space_id: str
    version: str
    dimension: int
    geometry: str = "euclidean"
    metric: str = "l2"
    provenance: str = ""

    def __post_init__(self) -> None:
        if not self.space_id or not self.version:
            raise ValueError("space_id and version must be non-empty")
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError("dimension must be a positive integer")
        if not self.geometry or not self.metric:
            raise ValueError("geometry and metric must be non-empty")

    def compatible_with(self, other: Space) -> bool:
        return (
            self.space_id == other.space_id
            and self.version == other.version
            and self.dimension == other.dimension
            and self.geometry == other.geometry
            and self.metric == other.metric
        )

    def require_compatible(self, other: Space, *, context: str) -> None:
        if not self.compatible_with(other):
            raise SpaceMismatchError(
                f"{context}: incompatible spaces "
                f"{self.space_id}@{self.version}/{self.geometry}/{self.metric}/d{self.dimension} vs "
                f"{other.space_id}@{other.version}/{other.geometry}/{other.metric}/d{other.dimension}; "
                "provide an explicit Morphism"
            )

    def to_record(self) -> dict[str, Any]:
        return {
            "space_id": self.space_id,
            "version": self.version,
            "dimension": self.dimension,
            "geometry": self.geometry,
            "metric": self.metric,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class Atom:
    """Immutable Dirac point mass ``δ_e`` in a typed ``Space``."""

    space: Space
    coordinates: tuple[float, ...]
    atom_id: str = ""
    provenance: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "coordinates",
            _finite_tuple(self.coordinates, dim=self.space.dimension, name="atom coordinates"),
        )

    def as_array(self) -> FloatArray:
        return np.asarray(self.coordinates, dtype=np.float64)

    def as_measure(self) -> Measure:
        return Measure.dirac(self.space, self.coordinates, atom_id=self.atom_id, provenance=self.provenance)

    def distance(self, other: Atom, *, morphism: Morphism | None = None) -> float:
        left = self
        right = other if morphism is None else morphism.apply_atom(other)
        left.space.require_compatible(right.space, context="Atom.distance")
        delta = left.as_array() - right.as_array()
        if left.space.metric == "hamming" or left.space.geometry == "discrete":
            return float(np.sum(left.as_array() != right.as_array()))
        if left.space.metric == "cosine":
            ln = float(np.linalg.norm(left.as_array()))
            rn = float(np.linalg.norm(right.as_array()))
            if ln <= 1e-12 or rn <= 1e-12:
                return 1.0
            cosine = float(np.dot(left.as_array(), right.as_array()) / (ln * rn))
            return float(1.0 - max(-1.0, min(1.0, cosine)))
        return float(np.linalg.norm(delta))


@dataclass(frozen=True)
class Measure:
    """Mixed atomic + continuous measure on a typed ``Space``."""

    space: Space
    kind: MeasureKind
    value_kind: ValueKind
    particles: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]
    mean: tuple[float, ...] | None = None
    scale: tuple[float, ...] | None = None
    low: tuple[float, ...] | None = None
    high: tuple[float, ...] | None = None
    df: float | None = None
    provenance: str = ""
    operator_id: str = ""
    params: Mapping[str, Any] = field(default_factory=dict)
    atom_weight: float | None = None
    continuous_kind: MeasureKind | None = None

    def __post_init__(self) -> None:
        if not self.particles:
            raise ValueError("measure must contain at least one particle")
        dim = self.space.dimension
        cleaned = tuple(_finite_tuple(row, dim=dim, name="measure particle") for row in self.particles)
        object.__setattr__(self, "particles", cleaned)
        object.__setattr__(self, "weights", _normalize_weights(self.weights, len(cleaned)))
        if self.mean is not None:
            object.__setattr__(self, "mean", _finite_tuple(self.mean, dim=dim, name="measure mean"))
        if self.scale is not None:
            object.__setattr__(self, "scale", _finite_tuple(self.scale, dim=dim, name="measure scale"))
        if self.low is not None:
            object.__setattr__(self, "low", _finite_tuple(self.low, dim=dim, name="measure low"))
        if self.high is not None:
            object.__setattr__(self, "high", _finite_tuple(self.high, dim=dim, name="measure high"))
        if (self.low is None) != (self.high is None):
            raise ValueError("measure low and high must either both be set or both be None")
        if self.low is not None and self.high is not None:
            if any(hi < lo for lo, hi in zip(self.low, self.high, strict=True)):
                raise ValueError("measure high must be >= low on every axis")
        if self.df is not None and (not math.isfinite(self.df) or self.df <= 0.0):
            raise ValueError("Student-t degrees of freedom must be positive and finite")
        atom_weight = self.atom_weight
        continuous_kind = self.continuous_kind
        if atom_weight is None:
            if self.kind is MeasureKind.MIXTURE:
                raise ValueError("mixture measures require an explicit atom_weight")
            atom_weight = 0.0 if self.kind in _continuous_kinds() else 1.0
        if not math.isfinite(atom_weight) or atom_weight < 0.0 or atom_weight > 1.0:
            raise ValueError("atom_weight must be a finite value in [0, 1]")
        if continuous_kind is None and atom_weight < 1.0:
            continuous_kind = self.kind if self.kind is not MeasureKind.MIXTURE else MeasureKind.GAUSSIAN
        if atom_weight < 1.0 and continuous_kind is None:
            raise ValueError("continuous component metadata is required when atom_weight < 1")
        if self.kind is MeasureKind.MIXTURE and atom_weight >= 1.0:
            raise ValueError("mixture measures must keep a continuous component")
        object.__setattr__(self, "atom_weight", float(atom_weight))
        object.__setattr__(self, "continuous_kind", continuous_kind)

    def as_matrix(self) -> FloatArray:
        return np.asarray(self.particles, dtype=np.float64)

    def weight_array(self) -> FloatArray:
        return np.asarray(self.weights, dtype=np.float64)

    def atomic_component(self) -> Measure | None:
        if self.atom_weight is None or self.atom_weight <= 0.0:
            return None
        if self.kind is MeasureKind.DIRAC:
            return self
        return Measure.empirical(
            self.space,
            self.particles,
            self.weights,
            value_kind=self.value_kind,
            provenance=self.provenance,
            kind=MeasureKind.EMPIRICAL,
        )

    def continuous_component(self) -> Measure | None:
        if self.atom_weight is None or self.atom_weight >= 1.0:
            return None
        components = self.params.get("continuous_components") if self.params else None
        if components:
            if self.atom_weight == 0.0:
                return self
            # The enclosing mixture stores only its atoms in particles and weights.
            return _continuous_measure_from_records(
                self.space, components, value_kind=self.value_kind, provenance=self.provenance
            )
        kind = self.continuous_kind or self.kind
        if kind is MeasureKind.MIXTURE:
            kind = MeasureKind.GAUSSIAN
        return Measure(
            space=self.space,
            kind=kind,
            value_kind=self.value_kind,
            particles=self.particles,
            weights=self.weights,
            mean=self.mean,
            scale=self.scale,
            low=self.low,
            high=self.high,
            df=self.df,
            provenance=self.provenance,
            operator_id=self.operator_id,
            params=self.params,
            atom_weight=0.0,
            continuous_kind=kind,
        )

    def mean_vector(self) -> FloatArray:
        atom_weight = 1.0 if self.atom_weight is None else float(self.atom_weight)
        continuous = self.continuous_component() if atom_weight > 0.0 else None
        atomic_mean = np.asarray(self.weight_array() @ self.as_matrix(), dtype=np.float64)
        if continuous is None:
            components = self.params.get("continuous_components")
            if components:
                total = np.zeros(self.space.dimension, dtype=np.float64)
                mass = 0.0
                for component in components:
                    weight = float(component["weight"])
                    total += weight * _component_measure(self.space, component).mean_vector()
                    mass += weight
                return total / mass
            kind = self.continuous_kind or self.kind
            if (
                self.mean is not None
                and self.low is not None
                and self.high is not None
                and kind
                in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE, MeasureKind.STUDENT_T}
            ):
                scale = self.scale if self.scale is not None else tuple(1.0 for _ in self.mean)
                df = (self.df or 4.0) if kind is MeasureKind.STUDENT_T else None
                return np.asarray(
                    [
                        _truncated_mean(mu, sig, lo, hi, df)
                        for mu, sig, lo, hi in zip(self.mean, scale, self.low, self.high, strict=True)
                    ],
                    dtype=np.float64,
                )
            if self.mean is not None:
                return np.asarray(self.mean, dtype=np.float64)
            return atomic_mean
        cont_mean = continuous.mean_vector()
        if atom_weight <= 0.0:
            return cont_mean
        return np.asarray(atom_weight * atomic_mean + (1.0 - atom_weight) * cont_mean, dtype=np.float64)

    def sample(self, n: int, *, seed: int = 42) -> FloatArray:
        if n < 1:
            raise ValueError("sample count must be positive")
        rng = np.random.default_rng(seed)
        atom_weight = 1.0 if self.atom_weight is None else float(self.atom_weight)
        if self.kind is MeasureKind.MIXTURE and 0.0 < atom_weight < 1.0:
            choose_atom = rng.random(n) < atom_weight
            draws = np.empty((n, self.space.dimension), dtype=np.float64)
            n_atom = int(np.sum(choose_atom))
            n_cont = n - n_atom
            if n_atom:
                idx = rng.choice(len(self.particles), size=n_atom, replace=True, p=self.weight_array())
                draws[choose_atom] = self.as_matrix()[idx]
            if n_cont:
                continuous = self.continuous_component()
                assert continuous is not None
                draws[~choose_atom] = continuous.sample(n_cont, seed=seed + 1)
            return draws
        components = self.params.get("continuous_components") if self.params else None
        if self.kind is MeasureKind.MIXTURE and atom_weight <= 0.0 and components:
            weights = np.asarray([float(component["weight"]) for component in components], dtype=np.float64)
            weights = weights / weights.sum()
            choice = rng.choice(len(components), size=n, p=weights)
            draws = np.empty((n, self.space.dimension), dtype=np.float64)
            for index, component in enumerate(components):
                mask = choice == index
                count = int(np.sum(mask))
                if count == 0:
                    continue
                draws[mask] = _component_measure(self.space, component).sample(count, seed=seed + index + 1)
            return draws
        law = self.continuous_kind if self.kind is MeasureKind.MIXTURE else self.kind
        if law is MeasureKind.DIRAC or self.kind is MeasureKind.DIRAC:
            return np.repeat(self.as_matrix()[:1], n, axis=0)
        if law in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE} and self.mean is not None:
            mean = np.asarray(self.mean, dtype=np.float64)
            scale = np.asarray(
                self.scale if self.scale is not None else np.ones(self.space.dimension), dtype=np.float64
            )
            if self.low is not None and self.high is not None:
                return _truncated_normal_draws(
                    rng,
                    mean,
                    scale,
                    np.asarray(self.low, dtype=np.float64),
                    np.asarray(self.high, dtype=np.float64),
                    n,
                )
            return np.asarray(
                rng.normal(mean, np.maximum(scale, 1e-12), size=(n, self.space.dimension)), dtype=np.float64
            )
        if law is MeasureKind.STUDENT_T and self.mean is not None:
            mean = np.asarray(self.mean, dtype=np.float64)
            scale = np.asarray(
                self.scale if self.scale is not None else np.ones(self.space.dimension), dtype=np.float64
            )
            df = float(self.df if self.df is not None else 4.0)
            if self.low is None or self.high is None:
                return np.asarray(mean + scale * rng.standard_t(df, size=(n, self.space.dimension)), dtype=np.float64)
            return _truncated_student_t_draws(
                rng,
                mean,
                scale,
                df,
                np.asarray(self.low, dtype=np.float64),
                np.asarray(self.high, dtype=np.float64),
                n,
            )
        if law in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE} and self.low is not None and self.high is not None:
            low = np.asarray(self.low, dtype=np.float64)
            high = np.asarray(self.high, dtype=np.float64)
            if np.array_equal(low, high):
                return np.repeat(low[None, :], n, axis=0)
            return np.asarray(rng.uniform(low, high, size=(n, self.space.dimension)), dtype=np.float64)
        idx = rng.choice(len(self.particles), size=n, replace=True, p=self.weight_array())
        return np.asarray(self.as_matrix()[idx], dtype=np.float64)

    def transport(self, morphism: Morphism) -> Measure:
        return morphism.apply(self)

    @classmethod
    def dirac(
        cls,
        space: Space,
        coordinates: Sequence[float],
        *,
        atom_id: str = "",
        provenance: str = "",
        value_kind: ValueKind = ValueKind.OBSERVED,
    ) -> Measure:
        coords = _finite_tuple(coordinates, dim=space.dimension, name="dirac coordinates")
        return cls(
            space=space,
            kind=MeasureKind.DIRAC,
            value_kind=value_kind,
            particles=(coords,),
            weights=(1.0,),
            mean=coords,
            provenance=provenance or atom_id,
            atom_weight=1.0,
        )

    @classmethod
    def empirical(
        cls,
        space: Space,
        particles: Sequence[Sequence[float]] | FloatArray,
        weights: Sequence[float] | None = None,
        *,
        value_kind: ValueKind = ValueKind.DISTRIBUTION,
        provenance: str = "",
        kind: MeasureKind = MeasureKind.EMPIRICAL,
        operator_id: str = "",
    ) -> Measure:
        matrix = _as_matrix(particles, dim=space.dimension, name="empirical particles")
        rows = tuple(tuple(float(x) for x in row) for row in matrix)
        return cls(
            space=space,
            kind=kind,
            value_kind=value_kind,
            particles=rows,
            weights=_normalize_weights(weights, len(rows)),
            provenance=provenance,
            operator_id=operator_id,
            atom_weight=1.0 if kind in {MeasureKind.EMPIRICAL, MeasureKind.DIRAC, MeasureKind.UNINFORMATIVE} else 0.0,
            continuous_kind=None if kind in {MeasureKind.EMPIRICAL, MeasureKind.DIRAC} else kind,
        )

    @classmethod
    def gaussian(
        cls,
        space: Space,
        mean: Sequence[float],
        scale: Sequence[float],
        *,
        value_kind: ValueKind = ValueKind.DISTRIBUTION,
        provenance: str = "",
        kind: MeasureKind = MeasureKind.GAUSSIAN,
        operator_id: str = "",
        n_particles: int = 32,
        seed: int = 42,
    ) -> Measure:
        mu = _finite_tuple(mean, dim=space.dimension, name="gaussian mean")
        sig = _finite_tuple(scale, dim=space.dimension, name="gaussian scale")
        rng = np.random.default_rng(seed)
        draws = rng.normal(mu, np.maximum(sig, 1e-12), size=(max(n_particles, 2), space.dimension))
        rows = tuple(tuple(float(x) for x in row) for row in draws)
        return cls(
            space=space,
            kind=kind,
            value_kind=value_kind,
            particles=rows,
            weights=_normalize_weights(None, len(rows)),
            mean=mu,
            scale=sig,
            provenance=provenance,
            operator_id=operator_id,
            atom_weight=0.0,
            continuous_kind=kind,
        )

    @classmethod
    def student_t(
        cls,
        space: Space,
        mean: Sequence[float],
        scale: Sequence[float],
        *,
        df: float = 4.0,
        value_kind: ValueKind = ValueKind.DISTRIBUTION,
        provenance: str = "",
        n_particles: int = 32,
        seed: int = 42,
    ) -> Measure:
        mu = _finite_tuple(mean, dim=space.dimension, name="student-t mean")
        sig = _finite_tuple(scale, dim=space.dimension, name="student-t scale")
        rng = np.random.default_rng(seed)
        draws = np.asarray(mu) + np.asarray(sig) * rng.standard_t(df, size=(max(n_particles, 2), space.dimension))
        rows = tuple(tuple(float(x) for x in row) for row in draws)
        return cls(
            space=space,
            kind=MeasureKind.STUDENT_T,
            value_kind=value_kind,
            particles=rows,
            weights=_normalize_weights(None, len(rows)),
            mean=mu,
            scale=sig,
            df=float(df),
            provenance=provenance,
            atom_weight=0.0,
            continuous_kind=MeasureKind.STUDENT_T,
        )

    @classmethod
    def uniform(
        cls,
        space: Space,
        low: Sequence[float],
        high: Sequence[float],
        *,
        value_kind: ValueKind = ValueKind.BOUNDED,
        provenance: str = "",
        kind: MeasureKind = MeasureKind.UNIFORM,
        n_particles: int = 32,
        seed: int = 42,
    ) -> Measure:
        lo = _finite_tuple(low, dim=space.dimension, name="uniform low")
        hi = _finite_tuple(high, dim=space.dimension, name="uniform high")
        if any(high_i < low_i for low_i, high_i in zip(lo, hi, strict=True)):
            raise ValueError("uniform high must be >= low on every axis")
        rng = np.random.default_rng(seed)
        draws = rng.uniform(lo, hi, size=(max(n_particles, 2), space.dimension))
        rows = tuple(tuple(float(x) for x in row) for row in draws)
        return cls(
            space=space,
            kind=kind,
            value_kind=value_kind,
            particles=rows,
            weights=_normalize_weights(None, len(rows)),
            mean=tuple(0.5 * (a + b) for a, b in zip(lo, hi, strict=True)),
            low=lo,
            high=hi,
            provenance=provenance,
            atom_weight=0.0,
            continuous_kind=kind,
        )

    @classmethod
    def mixture(
        cls,
        space: Space,
        atomic: Measure,
        continuous: Measure,
        *,
        atom_weight: float,
        value_kind: ValueKind | None = None,
        provenance: str = "mixture",
    ) -> Measure:
        space.require_compatible(atomic.space, context="Measure.mixture atomic")
        space.require_compatible(continuous.space, context="Measure.mixture continuous")
        if not (0.0 < atom_weight < 1.0):
            raise ValueError("mixture atom_weight must lie in (0, 1)")
        if atomic.kind is MeasureKind.MIXTURE or _measure_atom_weight(atomic) < 1.0:
            raise ValueError("mixture atomic component must be purely atomic")
        if _measure_atom_weight(continuous) > 0.0:
            raise ValueError("mixture continuous component must be purely continuous")
        cont_kind = continuous.continuous_kind or continuous.kind
        params = dict(continuous.params)
        # The outer particles belong to the atoms, even for a single continuous cloud.
        if continuous.mean is None and not params.get("continuous_components"):
            params["continuous_components"] = (_continuous_component_record(continuous, 1.0),)
        return cls(
            space=space,
            kind=MeasureKind.MIXTURE,
            value_kind=value_kind or atomic.value_kind,
            particles=atomic.particles,
            weights=atomic.weights,
            mean=continuous.mean,
            scale=continuous.scale,
            low=continuous.low,
            high=continuous.high,
            df=continuous.df,
            provenance=provenance,
            atom_weight=float(atom_weight),
            continuous_kind=cont_kind,
            params=params,
        )

    @classmethod
    def missing(
        cls,
        space: Space,
        *,
        low: Sequence[float] | None = None,
        high: Sequence[float] | None = None,
        provenance: str = "uninformative-prior",
    ) -> Measure:
        lo = tuple(low) if low is not None else tuple(-1.0 for _ in range(space.dimension))
        hi = tuple(high) if high is not None else tuple(1.0 for _ in range(space.dimension))
        return cls.uniform(
            space,
            lo,
            hi,
            value_kind=ValueKind.MISSING,
            provenance=provenance,
            kind=MeasureKind.UNINFORMATIVE,
        )


class Morphism:
    """Composable typed map between spaces. Data and operators share one substrate."""

    morphism_id: str
    kind: str
    source: Space
    target: Space
    provenance: str

    def apply_atom(self, atom: Atom) -> Atom:
        self.source.require_compatible(atom.space, context=f"{self.kind}.apply_atom")
        mapped = self._map_points(atom.as_array()[None, :])[0]
        return Atom(
            space=self.target,
            coordinates=tuple(float(x) for x in mapped),
            atom_id=atom.atom_id,
            provenance=self.morphism_id,
        )

    def apply(self, measure: Measure) -> Measure:
        self.source.require_compatible(measure.space, context=f"{self.kind}.apply")
        value_kind = measure.value_kind
        is_continuous = _measure_atom_weight(measure) <= 0.0 and self.target.geometry != "discrete"
        if measure.kind is MeasureKind.MIXTURE:
            draws = measure.sample(max(len(measure.particles), 64), seed=42)
            mapped = np.asarray(self._map_points(draws), dtype=np.float64)
            rows = tuple(tuple(float(x) for x in row) for row in mapped)
            if is_continuous and not _mapped_support_collapsed(mapped):
                return Measure(
                    space=self.target,
                    kind=MeasureKind.EMPIRICAL,
                    value_kind=value_kind,
                    particles=rows,
                    weights=_normalize_weights(None, len(rows)),
                    provenance=self.morphism_id,
                    operator_id=self.morphism_id,
                    atom_weight=0.0,
                    continuous_kind=MeasureKind.EMPIRICAL,
                )
            if is_continuous and _mapped_support_collapsed(mapped):
                return Measure.dirac(
                    self.target,
                    mapped[0],
                    provenance=self.morphism_id,
                    value_kind=value_kind,
                )
            return Measure.empirical(
                self.target,
                mapped,
                value_kind=value_kind,
                provenance=self.morphism_id,
                kind=MeasureKind.EMPIRICAL,
                operator_id=self.morphism_id,
            )
        mapped = np.asarray(self._map_points(measure.as_matrix()), dtype=np.float64)
        kind = MeasureKind.EMPIRICAL if measure.kind is not MeasureKind.DIRAC else MeasureKind.DIRAC
        if measure.kind is MeasureKind.DIRAC and mapped.shape[0] == 1:
            return Measure.dirac(
                self.target,
                mapped[0],
                provenance=self.morphism_id,
                value_kind=value_kind,
            )
        weights = measure.weights if mapped.shape[0] == len(measure.weights) else None
        if is_continuous and _mapped_support_collapsed(mapped):
            return Measure.dirac(
                self.target,
                mapped[0],
                provenance=self.morphism_id,
                value_kind=value_kind,
            )
        if is_continuous:
            rows = tuple(tuple(float(x) for x in row) for row in mapped)
            return Measure(
                space=self.target,
                kind=MeasureKind.EMPIRICAL,
                value_kind=value_kind,
                particles=rows,
                weights=_normalize_weights(weights, len(rows)),
                provenance=self.morphism_id,
                operator_id=self.morphism_id,
                atom_weight=0.0,
                continuous_kind=MeasureKind.EMPIRICAL,
            )
        return Measure.empirical(
            self.target,
            mapped,
            weights,
            value_kind=value_kind,
            provenance=self.morphism_id,
            kind=kind if mapped.shape[0] == 1 else MeasureKind.EMPIRICAL,
            operator_id=self.morphism_id,
        )

    def log_det_jacobian(self, points: FloatArray | None = None) -> FloatArray:
        raise NotImplementedError(f"{self.kind} is not an invertible density morphism")

    def inverse(self) -> Morphism:
        raise NotImplementedError(f"{self.kind} is not invertible")

    def then(self, other: Morphism) -> ComposeMorphism:
        self.target.require_compatible(other.source, context="Morphism.then")
        return ComposeMorphism(first=self, second=other)

    def _map_points(self, points: FloatArray) -> FloatArray:
        raise NotImplementedError

    def to_record(self) -> dict[str, Any]:
        return {
            "morphism_id": self.morphism_id,
            "kind": self.kind,
            "source_space_id": self.source.space_id,
            "source_version": self.source.version,
            "target_space_id": self.target.space_id,
            "target_version": self.target.version,
            "provenance": self.provenance,
            "params_json": json.dumps(self._params(), sort_keys=True),
        }

    def _params(self) -> dict[str, Any]:
        return {}


@dataclass(frozen=True)
class IdentityMorphism(Morphism):
    space: Space
    morphism_id: str = "identity"
    provenance: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", "identity")
        object.__setattr__(self, "source", self.space)
        object.__setattr__(self, "target", self.space)

    def apply(self, measure: Measure) -> Measure:
        self.source.require_compatible(measure.space, context="identity.apply")
        return measure

    def _map_points(self, points: FloatArray) -> FloatArray:
        return np.asarray(points, dtype=np.float64)

    def log_det_jacobian(self, points: FloatArray | None = None) -> FloatArray:
        n = 1 if points is None else int(np.asarray(points).shape[0])
        return np.zeros(n, dtype=np.float64)

    def inverse(self) -> IdentityMorphism:
        return IdentityMorphism(self.space, morphism_id=f"{self.morphism_id}:inverse")


def _weight_matrix(weight: tuple[tuple[float, ...], ...]) -> FloatArray:
    return np.asarray(weight, dtype=np.float64)


def _affine_log_abs_det(weight: FloatArray) -> float:
    sign, logdet = np.linalg.slogdet(weight)
    if sign == 0.0 or not np.isfinite(logdet):
        raise ValueError("affine morphism is singular")
    return float(logdet)


def _is_scaled_permutation(matrix: FloatArray) -> bool:
    """Each output uses exactly one input, and every input is used once."""
    return bool(np.all(np.count_nonzero(matrix, axis=0) == 1) and np.all(np.count_nonzero(matrix, axis=1) == 1))


def _transform_scale(scale: tuple[float, ...], weight: FloatArray, kind: MeasureKind) -> tuple[float, ...]:
    sig = np.asarray(scale, dtype=np.float64)
    # Match the scale used to generate particles in Measure.sample.
    sig = np.abs(sig) if kind is MeasureKind.STUDENT_T else np.maximum(sig, 1e-12)
    if _is_scaled_permutation(weight):
        return tuple(float(x) for x in sig @ np.abs(weight))
    # The Gram matrix of normalized columns gives correlations at any output scale.
    columns = sig[:, None] * weight
    transformed = np.atleast_1d(np.hypot.reduce(columns, axis=0))
    if np.any(transformed == 0.0) or not np.all(np.isfinite(transformed)):
        raise ValueError("transformed Gaussian scale must be positive and finite")
    unit = columns / transformed
    if not np.allclose(unit.T @ unit, np.eye(weight.shape[1]), rtol=0.0, atol=1e-8):
        raise ValueError("transformed Gaussian covariance is not diagonal")
    return tuple(float(x) for x in transformed)


def _transform_bounds(
    low: tuple[float, ...] | None,
    high: tuple[float, ...] | None,
    weight: FloatArray,
    bias: FloatArray,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    if low is None or high is None:
        return low, high
    if not _is_scaled_permutation(weight):
        raise ValueError("transformed bounds are not an axis-aligned product law")
    first = np.asarray(low) @ weight + bias
    second = np.asarray(high) @ weight + bias
    return tuple(float(x) for x in np.minimum(first, second)), tuple(float(x) for x in np.maximum(first, second))


def _push_component_record(
    component: Mapping[str, Any],
    weight: FloatArray,
    bias: FloatArray,
) -> dict[str, Any]:
    mean = tuple(float(x) for x in (np.asarray(component["mean"], dtype=np.float64) @ weight + bias))
    scale = None
    if component.get("scale") is not None:
        scale = list(_transform_scale(tuple(component["scale"]), weight, MeasureKind(component["kind"])))
    low = high = None
    if component.get("low") is not None and component.get("high") is not None:
        mapped_low, mapped_high = _transform_bounds(
            tuple(float(x) for x in component["low"]),
            tuple(float(x) for x in component["high"]),
            weight,
            bias,
        )
        low = None if mapped_low is None else list(mapped_low)
        high = None if mapped_high is None else list(mapped_high)
    pushed = dict(component, mean=list(mean), scale=scale, low=low, high=high)
    if "particles" in component:
        pushed["particles"] = (np.asarray(component["particles"]) @ weight + bias).tolist()
    return pushed


def _push_analytic(measure: Measure, morphism: Morphism) -> Measure | None:
    """Push an analytic or mixed law through an invertible morphism when possible."""
    try:
        morphism.inverse()
    except (NotImplementedError, ValueError):
        return None
    atom_weight = 1.0 if measure.atom_weight is None else float(measure.atom_weight)
    mapped_atoms = np.asarray(morphism._map_points(measure.as_matrix()), dtype=np.float64)
    atom_rows = tuple(tuple(float(x) for x in row) for row in mapped_atoms)
    if measure.kind is MeasureKind.DIRAC or (atom_weight >= 1.0 and measure.kind is not MeasureKind.MIXTURE):
        if measure.kind is MeasureKind.DIRAC:
            return Measure.dirac(
                morphism.target,
                mapped_atoms[0],
                provenance=morphism.morphism_id,
                value_kind=measure.value_kind,
            )
        return Measure.empirical(
            morphism.target,
            atom_rows,
            measure.weights,
            value_kind=measure.value_kind,
            provenance=morphism.morphism_id,
            operator_id=morphism.morphism_id,
        )
    continuous = measure.continuous_component() if measure.kind is MeasureKind.MIXTURE else measure
    if continuous is None:
        return None
    weight = None
    bias = np.zeros(morphism.target.dimension, dtype=np.float64)
    if isinstance(morphism, AffineMorphism):
        weight = _weight_matrix(morphism.weight)
        bias = np.asarray(morphism.bias, dtype=np.float64)
    elif isinstance(morphism, OrthogonalMorphism):
        weight = _weight_matrix(morphism.rotation)
        bias = np.asarray(morphism.target_mean, dtype=np.float64) - np.asarray(morphism.source_mean) @ weight
    elif isinstance(morphism, IdentityMorphism):
        weight = np.eye(morphism.source.dimension)
    components = measure.params.get("continuous_components") if measure.params else None
    # Independent univariate Student-t draws are not invariant under rotations.
    has_student_t = (continuous.continuous_kind or continuous.kind) is MeasureKind.STUDENT_T or any(
        record["kind"] == MeasureKind.STUDENT_T for record in components or ()
    )
    if has_student_t and weight is not None and not _is_scaled_permutation(weight):
        return None
    if components and weight is not None:
        try:
            pushed_components = tuple(_push_component_record(component, weight, bias) for component in components)
        except ValueError:
            return None
        mean = tuple(float(x) for x in continuous.mean_vector() @ weight + bias)
        first = pushed_components[0]
        pushed_low = pushed_high = None
        if all(record.get("low") is not None and record.get("high") is not None for record in pushed_components):
            dim = len(first["low"])
            pushed_low = tuple(min(float(record["low"][axis]) for record in pushed_components) for axis in range(dim))
            pushed_high = tuple(max(float(record["high"][axis]) for record in pushed_components) for axis in range(dim))
        return Measure(
            space=morphism.target,
            kind=MeasureKind.MIXTURE,
            value_kind=measure.value_kind,
            particles=atom_rows,
            weights=measure.weights,
            mean=mean,
            scale=tuple(float(x) for x in first["scale"]) if first.get("scale") is not None else None,
            low=pushed_low,
            high=pushed_high,
            df=first.get("df"),
            provenance=morphism.morphism_id,
            operator_id=morphism.morphism_id,
            atom_weight=atom_weight,
            continuous_kind=measure.continuous_kind or MeasureKind.GAUSSIAN,
            params={"continuous_components": pushed_components},
        )
    if weight is None or continuous.mean is None:
        return None
    mean = tuple(float(x) for x in (np.asarray(continuous.mean) @ weight + bias))
    cont_kind = continuous.continuous_kind or continuous.kind
    try:
        scale = _transform_scale(continuous.scale, weight, cont_kind) if continuous.scale is not None else None
        low, high = _transform_bounds(continuous.low, continuous.high, weight, bias)
    except ValueError:
        return None
    pushed_cont = Measure(
        space=morphism.target,
        kind=cont_kind,
        value_kind=measure.value_kind,
        particles=tuple(tuple(float(x) for x in row) for row in morphism._map_points(continuous.as_matrix())),
        weights=continuous.weights,
        mean=mean,
        scale=scale,
        low=low,
        high=high,
        df=continuous.df,
        provenance=morphism.morphism_id,
        operator_id=morphism.morphism_id,
        atom_weight=0.0,
        continuous_kind=cont_kind,
    )
    if measure.kind is MeasureKind.MIXTURE and 0.0 < atom_weight < 1.0:
        atomic = Measure.empirical(morphism.target, atom_rows, measure.weights, value_kind=measure.value_kind)
        return Measure.mixture(
            morphism.target,
            atomic,
            pushed_cont,
            atom_weight=atom_weight,
            value_kind=measure.value_kind,
            provenance=morphism.morphism_id,
        )
    return pushed_cont


@dataclass(frozen=True)
class AffineMorphism(Morphism):
    morphism_id: str
    source: Space
    target: Space
    weight: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]
    provenance: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", "affine")
        w = np.asarray(self.weight, dtype=np.float64)
        if w.shape != (self.source.dimension, self.target.dimension):
            raise ValueError("affine weight must have shape (source.dimension, target.dimension)")
        if not np.all(np.isfinite(w)):
            raise ValueError("affine weight must be finite")
        object.__setattr__(self, "bias", _finite_tuple(self.bias, dim=self.target.dimension, name="affine bias"))

    def _map_points(self, points: FloatArray) -> FloatArray:
        return np.asarray(points @ np.asarray(self.weight, dtype=np.float64) + np.asarray(self.bias), dtype=np.float64)

    def apply(self, measure: Measure) -> Measure:
        self.source.require_compatible(measure.space, context="affine.apply")
        pushed = _push_analytic(measure, self)
        if pushed is not None:
            return pushed
        return super().apply(measure)

    def log_det_jacobian(self, points: FloatArray | None = None) -> FloatArray:
        weight = _weight_matrix(self.weight)
        if weight.shape[0] != weight.shape[1]:
            raise NotImplementedError("non-square affine morphisms are not invertible")
        logdet = _affine_log_abs_det(weight)
        n = 1 if points is None else int(np.asarray(points).shape[0])
        return np.full(n, logdet, dtype=np.float64)

    def inverse(self) -> AffineMorphism:
        weight = _weight_matrix(self.weight)
        if weight.shape[0] != weight.shape[1]:
            raise NotImplementedError("non-square affine morphisms are not invertible")
        _affine_log_abs_det(weight)
        inv = np.linalg.inv(weight)
        bias = -np.asarray(self.bias, dtype=np.float64) @ inv
        return AffineMorphism(
            morphism_id=f"{self.morphism_id}:inverse",
            source=self.target,
            target=self.source,
            weight=tuple(tuple(float(x) for x in row) for row in inv),
            bias=tuple(float(x) for x in bias),
            provenance=self.provenance,
        )

    def _params(self) -> dict[str, Any]:
        return {"weight": self.weight, "bias": self.bias}


@dataclass(frozen=True)
class OrthogonalMorphism(Morphism):
    morphism_id: str
    source: Space
    target: Space
    rotation: tuple[tuple[float, ...], ...]
    source_mean: tuple[float, ...]
    target_mean: tuple[float, ...]
    provenance: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", "orthogonal")
        rot = np.asarray(self.rotation, dtype=np.float64)
        if rot.shape != (self.source.dimension, self.target.dimension):
            raise ValueError("orthogonal rotation must have shape (source.dimension, target.dimension)")
        if self.source.dimension != self.target.dimension:
            raise ValueError("orthogonal morphisms require matching source and target dimensions")
        gram = rot.T @ rot
        if not np.allclose(gram, np.eye(self.source.dimension), atol=1e-8):
            raise ValueError("orthogonal rotation must satisfy Q^T Q ≈ I")
        object.__setattr__(
            self, "source_mean", _finite_tuple(self.source_mean, dim=self.source.dimension, name="source_mean")
        )
        object.__setattr__(
            self, "target_mean", _finite_tuple(self.target_mean, dim=self.target.dimension, name="target_mean")
        )

    def _map_points(self, points: FloatArray) -> FloatArray:
        centered = points - np.asarray(self.source_mean, dtype=np.float64)
        return np.asarray(
            centered @ np.asarray(self.rotation, dtype=np.float64) + np.asarray(self.target_mean), dtype=np.float64
        )

    def apply(self, measure: Measure) -> Measure:
        self.source.require_compatible(measure.space, context="orthogonal.apply")
        pushed = _push_analytic(measure, self)
        if pushed is not None:
            return pushed
        return super().apply(measure)

    def log_det_jacobian(self, points: FloatArray | None = None) -> FloatArray:
        n = 1 if points is None else int(np.asarray(points).shape[0])
        return np.zeros(n, dtype=np.float64)

    def inverse(self) -> OrthogonalMorphism:
        rot = _weight_matrix(self.rotation)
        inv = rot.T
        return OrthogonalMorphism(
            morphism_id=f"{self.morphism_id}:inverse",
            source=self.target,
            target=self.source,
            rotation=tuple(tuple(float(x) for x in row) for row in inv),
            source_mean=self.target_mean,
            target_mean=self.source_mean,
            provenance=self.provenance,
        )

    def _params(self) -> dict[str, Any]:
        return {"rotation": self.rotation, "source_mean": self.source_mean, "target_mean": self.target_mean}

    @classmethod
    def from_pairs(
        cls,
        source_space: Space,
        target_space: Space,
        source: Sequence[Sequence[float]],
        target: Sequence[Sequence[float]],
        *,
        morphism_id: str = "orthogonal",
    ) -> OrthogonalMorphism:
        from .platonic import fit_orthogonal_procrustes

        fitted = fit_orthogonal_procrustes(source, target)
        return cls(
            morphism_id=morphism_id,
            source=source_space,
            target=target_space,
            rotation=tuple(tuple(float(x) for x in row) for row in fitted.rotation),
            source_mean=tuple(float(x) for x in fitted.source_mean),
            target_mean=tuple(float(x) for x in fitted.target_mean),
            provenance="platonic.fit_orthogonal_procrustes",
        )


def _student_t_scores(table: pa.Table, *, nu: float) -> FloatArray:
    cols = []
    for name in table.column_names:
        cols.append(np.asarray(table.column(name).cast(pa.float64()).to_numpy(), dtype=np.float64))
    matrix = np.column_stack(cols)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("TailFlow features must be finite")
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    cov = (centered.T @ centered) / max(len(matrix) - 1, 1)
    cov = cov + 1e-6 * np.eye(cov.shape[0])
    try:
        precision = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        precision = np.linalg.pinv(cov)
    quad = np.einsum("ij,jk,ik->i", centered, precision, centered)
    dim = float(matrix.shape[1])
    # Monotone Student-t surprise surrogate used only when the native kernel is absent.
    return np.asarray(0.5 * (nu + dim) * np.log1p(quad / nu), dtype=np.float64)


@dataclass(frozen=True)
class TailFlowMorphism(Morphism):
    """Score numeric feature rows with native TailFlow (NumPy Student-t fallback).

    This is a many-to-one density / tail scoring morphism, not an invertible
    transport map. It does not expose ``inverse`` or a density Jacobian.
    """

    morphism_id: str
    source: Space
    target: Space
    feature_names: tuple[str, ...]
    nu: float = 4.0
    provenance: str = "tailflow"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", "tailflow")
        if self.target.dimension != 1:
            raise ValueError("TailFlow morphism target space must be 1-dimensional")
        if len(self.feature_names) != self.source.dimension:
            raise ValueError("feature_names must match source dimension")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique")
        if not math.isfinite(self.nu) or self.nu <= 0.0:
            raise ValueError("nu must be positive and finite")

    def _map_points(self, points: FloatArray) -> FloatArray:
        from .native_graph import tailflow_score_table

        table = pa.table({name: points[:, i] for i, name in enumerate(self.feature_names)})
        native = tailflow_score_table(table, nu=self.nu)
        if native is not None:
            scores = np.asarray(native.to_numpy(), dtype=np.float64)
        elif _native_required():
            raise RuntimeError(
                "JCUBE_REQUIRE_NATIVE=1 is set, but jcube_tailflow_score_table native library is unavailable"
            )
        else:
            scores = _student_t_scores(table, nu=self.nu)
        return scores.reshape(-1, 1)

    def _params(self) -> dict[str, Any]:
        return {"feature_names": self.feature_names, "nu": self.nu}


@dataclass(frozen=True)
class JEPAPredictMorphism(Morphism):
    """Temporal predictor morphism: native ``predict_sequence`` with a causal NumPy fallback."""

    morphism_id: str
    source: Space
    target: Space
    context_length: int = 4
    num_steps: int = 1
    provenance: str = "jepa"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", "jepa")
        self.source.require_compatible(self.target, context="JEPAPredictMorphism")
        if self.context_length < 1 or self.num_steps < 1:
            raise ValueError("context_length and num_steps must be positive")

    def _map_points(self, points: FloatArray) -> FloatArray:
        if points.shape[0] < 2:
            return np.asarray(points[-1:], dtype=np.float64)
        table = pa.table({f"d{i}": points[:, i] for i in range(points.shape[1])})
        try:
            from .native_learning import predict_sequence

            predicted = predict_sequence(
                table,
                context_length=min(self.context_length, max(int(points.shape[0]) - 1, 1)),
                num_steps=self.num_steps,
            )
            cols = [np.asarray(predicted.column(name).to_numpy(), dtype=np.float64) for name in predicted.column_names]
            return np.asarray(np.column_stack(cols), dtype=np.float64)
        except ValueError:
            raise
        except (RuntimeError, ImportError):
            if _native_required():
                raise
            # Causal AR(1) fallback: last state plus mean successive difference.
            delta = np.diff(points, axis=0).mean(axis=0)
            future = [points[-1] + (step + 1) * delta for step in range(self.num_steps)]
            return np.asarray(future, dtype=np.float64)

    def apply(self, measure: Measure) -> Measure:
        self.source.require_compatible(measure.space, context="jepa.apply")
        history = (
            measure.as_matrix() if measure.as_matrix().shape[0] >= 2 else measure.sample(max(self.context_length, 4))
        )
        mapped = np.asarray(self._map_points(history), dtype=np.float64)
        return Measure.empirical(
            self.target,
            mapped,
            value_kind=ValueKind.FUTURE,
            provenance=self.morphism_id,
            kind=MeasureKind.PREDICTIVE,
            operator_id=self.morphism_id,
        )

    def _params(self) -> dict[str, Any]:
        return {"context_length": self.context_length, "num_steps": self.num_steps}


@dataclass(frozen=True)
class ConstraintMorphism(Morphism):
    """Project a measure onto box / vocabulary constraints (idempotent on feasible atoms)."""

    morphism_id: str
    space: Space
    low: tuple[float, ...] | None = None
    high: tuple[float, ...] | None = None
    allowed: tuple[float, ...] | None = None
    provenance: str = "constraint"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", "constraint")
        object.__setattr__(self, "source", self.space)
        object.__setattr__(self, "target", self.space)
        if self.low is not None:
            object.__setattr__(self, "low", _finite_tuple(self.low, dim=self.space.dimension, name="constraint low"))
        if self.high is not None:
            object.__setattr__(self, "high", _finite_tuple(self.high, dim=self.space.dimension, name="constraint high"))

    def _map_points(self, points: FloatArray) -> FloatArray:
        # Conditioning is applied in ``apply``; point maps keep feasible atoms unchanged.
        return np.asarray(points, dtype=np.float64)

    def apply_atom(self, atom: Atom) -> Atom:
        conditioned = self.apply(atom.as_measure())
        coords = tuple(float(x) for x in conditioned.mean_vector())
        return Atom(space=self.target, coordinates=coords, atom_id=atom.atom_id, provenance=self.morphism_id)

    def apply(self, measure: Measure) -> Measure:
        self.source.require_compatible(measure.space, context="constraint.apply")
        value_kind = (
            measure.value_kind if measure.value_kind in {ValueKind.OBSERVED, ValueKind.MISSING} else ValueKind.BOUNDED
        )
        if self.allowed is not None:
            return _condition_vocabulary(measure, self.allowed, value_kind=value_kind, provenance=self.morphism_id)
        if self.low is None or self.high is None:
            raise ValueError("constraint requires bounds or an allowed vocabulary")
        return _condition_bounds(
            measure,
            self.low,
            self.high,
            value_kind=value_kind,
            provenance=self.morphism_id,
        )

    def _params(self) -> dict[str, Any]:
        return {"low": self.low, "high": self.high, "allowed": self.allowed}


@dataclass(frozen=True)
class DerivationMorphism(Morphism):
    """Named functional derivation (computable values as first-class operators)."""

    morphism_id: str
    source: Space
    target: Space
    operator: str
    provenance: str = "derivation"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", "derivation")
        if self.operator not in {"identity", "sum", "mean", "bmi", "ratio", "l2"}:
            raise ValueError(f"unsupported derivation operator {self.operator!r}")

    def _map_points(self, points: FloatArray) -> FloatArray:
        if self.operator == "identity":
            if points.shape[1] != self.target.dimension:
                raise ValueError("identity derivation requires matching dimensions")
            return np.asarray(points, dtype=np.float64)
        if self.operator == "sum":
            return np.asarray(points.sum(axis=1, keepdims=True), dtype=np.float64)
        if self.operator == "mean":
            return np.asarray(points.mean(axis=1, keepdims=True), dtype=np.float64)
        if self.operator == "l2":
            return np.asarray(np.linalg.norm(points, axis=1, keepdims=True), dtype=np.float64)
        if self.operator == "ratio":
            if points.shape[1] < 2:
                raise ValueError("ratio derivation requires at least 2 source dimensions")
            raw_denom = points[:, 1]
            if np.any(raw_denom == 0.0):
                raise ValueError("ratio derivation encountered zero denominator")
            denom = np.where(np.abs(raw_denom) < 1e-12, np.copysign(1e-12, raw_denom), raw_denom)
            return np.asarray((points[:, 0] / denom).reshape(-1, 1), dtype=np.float64)
        if self.operator == "bmi":
            if points.shape[1] < 2:
                raise ValueError("bmi derivation requires weight and height dimensions")
            raw_height = points[:, 1]
            if np.any(raw_height <= 0.0):
                raise ValueError("bmi derivation requires positive height")
            height = np.maximum(raw_height, 1e-12)
            return np.asarray((points[:, 0] / (height * height)).reshape(-1, 1), dtype=np.float64)
        raise ValueError(f"unsupported derivation operator {self.operator!r}")

    def apply(self, measure: Measure) -> Measure:
        pushed = super().apply(measure)
        return Measure.empirical(
            self.target,
            pushed.particles,
            pushed.weights,
            value_kind=ValueKind.COMPUTABLE,
            provenance=self.morphism_id,
            kind=MeasureKind.COMPUTABLE,
            operator_id=self.morphism_id,
        )

    def _params(self) -> dict[str, Any]:
        return {"operator": self.operator}


@dataclass(frozen=True)
class ComposeMorphism(Morphism):
    first: Morphism
    second: Morphism
    morphism_id: str = ""
    provenance: str = ""

    def __post_init__(self) -> None:
        self.first.target.require_compatible(self.second.source, context="ComposeMorphism")
        object.__setattr__(self, "kind", "compose")
        object.__setattr__(self, "source", self.first.source)
        object.__setattr__(self, "target", self.second.target)
        if not self.morphism_id:
            object.__setattr__(self, "morphism_id", f"{self.first.morphism_id}->{self.second.morphism_id}")

    def _map_points(self, points: FloatArray) -> FloatArray:
        return self.second._map_points(self.first._map_points(points))

    def apply_atom(self, atom: Atom) -> Atom:
        return self.second.apply_atom(self.first.apply_atom(atom))

    def apply(self, measure: Measure) -> Measure:
        return self.second.apply(self.first.apply(measure))

    def log_det_jacobian(self, points: FloatArray | None = None) -> FloatArray:
        if points is None:
            return np.asarray(self.first.log_det_jacobian(None) + self.second.log_det_jacobian(None), dtype=np.float64)
        pts = np.asarray(points, dtype=np.float64)
        mid = self.first._map_points(pts)
        return np.asarray(self.first.log_det_jacobian(pts) + self.second.log_det_jacobian(mid), dtype=np.float64)

    def inverse(self) -> ComposeMorphism:
        return self.second.inverse().then(self.first.inverse())

    def _params(self) -> dict[str, Any]:
        return {"first": self.first.to_record(), "second": self.second.to_record()}


def require_same_space(left: Space, right: Space, *, context: str, morphism: Morphism | None = None) -> None:
    if morphism is None:
        left.require_compatible(right, context=context)
        return
    morphism.source.require_compatible(right, context=f"{context} morphism source")
    left.require_compatible(morphism.target, context=f"{context} morphism target")


def compare_atoms(left: Atom, right: Atom, *, morphism: Morphism | None = None) -> float:
    return left.distance(right, morphism=morphism)


def _inside_box(point: Sequence[float], low: Sequence[float], high: Sequence[float]) -> bool:
    return all(lo <= float(x) <= hi for x, lo, hi in zip(point, low, high, strict=True))


def _condition_bounds(
    measure: Measure,
    low: tuple[float, ...],
    high: tuple[float, ...],
    *,
    value_kind: ValueKind,
    provenance: str,
) -> Measure:
    if any(hi < lo for lo, hi in zip(low, high, strict=True)):
        raise ValueError("constraint high must be >= low")
    atom_weight = 1.0 if measure.atom_weight is None else float(measure.atom_weight)
    if measure.kind is MeasureKind.DIRAC or (atom_weight >= 1.0 and measure.kind is not MeasureKind.MIXTURE):
        kept_particles: list[tuple[float, ...]] = []
        kept_weights: list[float] = []
        for particle, weight in zip(measure.particles, measure.weights, strict=True):
            if _inside_box(particle, low, high):
                kept_particles.append(particle)
                kept_weights.append(float(weight))
        if not kept_particles or sum(kept_weights) <= 0.0:
            raise ValueError("constraint support intersection is empty")
        if measure.kind is MeasureKind.DIRAC:
            return Measure(
                space=measure.space,
                kind=MeasureKind.DIRAC,
                value_kind=value_kind,
                particles=(kept_particles[0],),
                weights=(1.0,),
                mean=kept_particles[0],
                low=low,
                high=high,
                provenance=provenance,
                operator_id=provenance,
                atom_weight=1.0,
            )
        return Measure.empirical(
            measure.space,
            kept_particles,
            kept_weights,
            value_kind=value_kind,
            provenance=provenance,
            operator_id=provenance,
        )
    if measure.kind is MeasureKind.MIXTURE:
        return _condition_mixture(measure, low, high, value_kind=value_kind, provenance=provenance)

    cont_low = tuple(max(lo, measure_lo) for lo, measure_lo in zip(low, measure.low or low, strict=True))
    cont_high = tuple(min(hi, measure_hi) for hi, measure_hi in zip(high, measure.high or high, strict=True))
    if any(hi < lo for lo, hi in zip(cont_low, cont_high, strict=True)):
        raise ValueError("constraint support intersection is empty")
    kind = measure.continuous_kind or measure.kind
    if kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}:
        conditioned = Measure.uniform(
            measure.space,
            cont_low,
            cont_high,
            value_kind=value_kind,
            provenance=provenance,
            kind=kind,
        )
    elif (
        kind in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE, MeasureKind.STUDENT_T}
        and measure.mean is not None
    ):
        scale = measure.scale if measure.scale is not None else tuple(1.0 for _ in measure.mean)
        if any(lo >= hi for lo, hi in zip(cont_low, cont_high, strict=True)):
            raise ValueError("constraint support intersection is empty")
        bounded = replace(
            measure,
            value_kind=value_kind,
            scale=scale,
            low=cont_low,
            high=cont_high,
            provenance=provenance,
            operator_id=provenance,
        )
        draws = bounded.sample(max(len(measure.particles), 16), seed=42)
        conditioned = replace(
            bounded,
            particles=tuple(tuple(float(x) for x in row) for row in draws),
            weights=_normalize_weights(None, len(draws)),
        )
    else:
        kept_particles = []
        kept_weights = []
        for particle, weight in zip(measure.particles, measure.weights, strict=True):
            if _inside_box(particle, cont_low, cont_high):
                kept_particles.append(particle)
                kept_weights.append(float(weight))
        if not kept_particles or sum(kept_weights) <= 0.0:
            raise ValueError("constraint support intersection is empty")
        conditioned = Measure(
            space=measure.space,
            kind=kind,
            value_kind=value_kind,
            particles=tuple(kept_particles),
            weights=_normalize_weights(kept_weights, len(kept_particles)),
            low=cont_low,
            high=cont_high,
            provenance=provenance,
            operator_id=provenance,
            atom_weight=0.0,
        )
    return conditioned


def _condition_mixture(
    measure: Measure,
    low: tuple[float, ...],
    high: tuple[float, ...],
    *,
    value_kind: ValueKind,
    provenance: str,
) -> Measure:
    # Condition each law exactly once. Keep relative probabilities in log space
    # until after rescaling, even when every component is deep in the tail.
    kept: list[dict[str, Any]] = []
    log_weights: list[float] = []
    for record in _pooled_continuous_records(measure, 1.0):
        if record["weight"] <= 0.0:
            continue
        component = _component_measure(measure.space, record)
        survival = _log_survival(component, low, high)
        if survival == -math.inf:
            continue
        conditioned = _condition_bounds(component, low, high, value_kind=value_kind, provenance=provenance)
        kept.append(_continuous_component_record(conditioned, 1.0))
        log_weights.append(math.log(record["weight"]) + survival)

    particles, weights = _pooled_atomic_support(measure, 1.0)
    atoms = [(p, w) for p, w in zip(particles, weights, strict=True) if w > 0.0 and _inside_box(p, low, high)]
    atomic = None
    if atoms:
        atomic = Measure.empirical(
            measure.space, [p for p, _ in atoms], [w for _, w in atoms], value_kind=value_kind, provenance=provenance
        )
    if not kept:
        if atomic is None:
            raise ValueError("constraint support intersection is empty")
        return atomic

    maximum = max(log_weights)
    for record, log_weight in zip(kept, log_weights, strict=True):
        record["weight"] = math.exp(log_weight - maximum)
    continuous = _continuous_measure_from_records(measure.space, kept, value_kind=value_kind, provenance=provenance)
    if atomic is None:
        return continuous
    log_atomic = math.log(sum(w for _, w in atoms))
    log_continuous = maximum + math.log(sum(record["weight"] for record in kept))
    new_atom = math.exp(log_atomic - float(np.logaddexp(log_atomic, log_continuous)))
    if new_atom >= 1.0:
        return atomic
    if new_atom <= 0.0:
        return continuous
    return Measure.mixture(
        measure.space, atomic, continuous, atom_weight=new_atom, value_kind=value_kind, provenance=provenance
    )


def _log_survival(measure: Measure, low: tuple[float, ...], high: tuple[float, ...]) -> float:
    """Log probability of a box under one component, relative to any previous truncation."""
    kind = measure.continuous_kind or measure.kind
    if (
        kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}
        and measure.low is not None
        and measure.high is not None
    ):
        total = 0.0
        for lo, hi, src_lo, src_hi in zip(low, high, measure.low, measure.high, strict=True):
            # A fixed coordinate has unit mass at its value, including on a boundary.
            if src_lo == src_hi and lo <= src_lo <= hi:
                continue
            width = src_hi - src_lo
            overlap = min(hi, src_hi) - max(lo, src_lo)
            if width <= 0.0 or overlap <= 0.0:
                return -math.inf
            total += math.log(overlap) - math.log(width)
        return total
    if measure.mean is not None and measure.scale is not None:
        total = 0.0
        for axis, (mu, sig, lo, hi) in enumerate(zip(measure.mean, measure.scale, low, high, strict=True)):
            scale = abs(sig) if kind is MeasureKind.STUDENT_T and sig != 0.0 else max(sig, 1e-12)
            left = (measure.low[axis] - mu) / scale if measure.low is not None else -math.inf
            right = (measure.high[axis] - mu) / scale if measure.high is not None else math.inf
            a = max((lo - mu) / scale, left)
            b = min((hi - mu) / scale, right)
            if b <= a:
                return -math.inf
            current = _interval_log_mass(kind, left, right, measure.df)
            if current == -math.inf:
                return -math.inf
            total += _interval_log_mass(kind, a, b, measure.df) - current
        return total
    particles = measure.as_matrix()
    inside = np.all((particles >= np.asarray(low)) & (particles <= np.asarray(high)), axis=1)
    mass = float(measure.weight_array()[inside].sum())
    return math.log(mass) if mass > 0.0 else -math.inf


def _condition_vocabulary(
    measure: Measure,
    allowed: tuple[float, ...],
    *,
    value_kind: ValueKind,
    provenance: str,
) -> Measure:
    allowed_codes = {float(code) for code in allowed}
    kept_particles: list[tuple[float, ...]] = []
    kept_weights: list[float] = []
    for particle, weight in zip(measure.particles, measure.weights, strict=True):
        code = float(round(particle[0]))
        if code in allowed_codes:
            kept_particles.append((code,) + tuple(float(x) for x in particle[1:]))
            kept_weights.append(float(weight))
    if not kept_particles or sum(kept_weights) <= 0.0:
        raise ValueError("vocabulary constraint has zero remaining mass")
    if len(kept_particles) == 1 and measure.kind is MeasureKind.DIRAC:
        return Measure.dirac(
            measure.space,
            kept_particles[0],
            provenance=provenance,
            value_kind=value_kind,
        )
    return Measure.empirical(
        measure.space,
        kept_particles,
        kept_weights,
        value_kind=value_kind,
        provenance=provenance,
        operator_id=provenance,
    )


def _mapped_support_collapsed(mapped: FloatArray) -> bool:
    """True when a pushforward image occupies a single point (constant maps)."""
    if mapped.size == 0:
        return False
    return bool(np.allclose(mapped, mapped[:1], rtol=0.0, atol=1e-12))


def _measure_atom_weight(measure: Measure) -> float:
    return 1.0 if measure.atom_weight is None else float(measure.atom_weight)


def _pooled_atomic_support(measure: Measure, share: float) -> tuple[list[tuple[float, ...]], list[float]]:
    atom = _measure_atom_weight(measure)
    if atom <= 0.0 or share <= 0.0:
        return [], []
    atomic = measure.atomic_component() or measure
    return list(atomic.particles), [share * atom * float(weight) for weight in atomic.weights]


def _pooled_continuous_records(measure: Measure, share: float) -> list[dict[str, Any]]:
    atom = _measure_atom_weight(measure)
    cont_mass = share * (1.0 - atom)
    if cont_mass <= 0.0:
        return []
    components = measure.params.get("continuous_components") if measure.params else None
    if components:
        records: list[dict[str, Any]] = []
        for component in components:
            record = dict(component)
            record["weight"] = cont_mass * float(component["weight"])
            records.append(record)
        return records
    continuous = measure if atom <= 0.0 else (measure.continuous_component() or measure)
    return [_continuous_component_record(continuous, cont_mass)]


def _continuous_measure_from_records(
    space: Space,
    records: Sequence[Mapping[str, Any]],
    *,
    value_kind: ValueKind,
    provenance: str,
) -> Measure:
    if not records:
        raise ValueError("continuous combination requires at least one component")
    total = sum(float(record["weight"]) for record in records)
    if total <= 0.0:
        raise ValueError("continuous combination requires positive mass")
    normalized: list[dict[str, Any]] = []
    for record in records:
        item = dict(record)
        item["weight"] = float(record["weight"]) / total
        normalized.append(item)
    if len(normalized) == 1:
        reconstructed = _component_measure(space, normalized[0])
        return replace(reconstructed, value_kind=value_kind, provenance=provenance)
    expectation = np.zeros(space.dimension, dtype=np.float64)
    particles: list[tuple[float, ...]] = []
    weights: list[float] = []
    for record in normalized:
        component = _component_measure(space, record)
        expectation += float(record["weight"]) * component.mean_vector()
        particles.extend(component.particles)
        weights.extend(float(record["weight"]) * float(weight) for weight in component.weights)
    first = normalized[0]
    low = high = None
    if all(record.get("low") is not None and record.get("high") is not None for record in normalized):
        dim = len(first["low"])
        low = tuple(min(float(record["low"][axis]) for record in normalized) for axis in range(dim))
        high = tuple(max(float(record["high"][axis]) for record in normalized) for axis in range(dim))
    return Measure(
        space=space,
        kind=MeasureKind.MIXTURE,
        value_kind=value_kind,
        particles=tuple(particles),
        weights=tuple(weights),
        mean=tuple(float(x) for x in expectation),
        scale=tuple(float(x) for x in first["scale"]) if first.get("scale") is not None else None,
        low=low,
        high=high,
        df=first.get("df"),
        provenance=provenance,
        atom_weight=0.0,
        continuous_kind=MeasureKind(str(first["kind"])),
        params={"continuous_components": tuple(normalized)},
    )


def combine_measures(left: Measure, right: Measure, *, morphism: Morphism | None = None) -> Measure:
    transported = right if morphism is None else right.transport(morphism)
    left.space.require_compatible(transported.space, context="combine_measures")
    left_atom = _measure_atom_weight(left)
    right_atom = _measure_atom_weight(transported)
    left_atomic = left_atom >= 1.0 and left.kind is not MeasureKind.MIXTURE
    right_atomic = right_atom >= 1.0 and transported.kind is not MeasureKind.MIXTURE
    if left_atomic and right_atomic:
        particles = left.particles + transported.particles
        weights = tuple(0.5 * w for w in left.weights) + tuple(0.5 * w for w in transported.weights)
        return Measure.empirical(left.space, particles, weights, value_kind=left.value_kind, provenance="mixture")
    atomic_particles, atomic_weights = _pooled_atomic_support(left, 0.5)
    right_particles, right_weights = _pooled_atomic_support(transported, 0.5)
    atomic_particles.extend(right_particles)
    atomic_weights.extend(right_weights)
    atom_weight = 0.5 * left_atom + 0.5 * right_atom
    records = _pooled_continuous_records(left, 0.5) + _pooled_continuous_records(transported, 0.5)
    if atom_weight >= 1.0:
        return Measure.empirical(
            left.space, atomic_particles, atomic_weights, value_kind=left.value_kind, provenance="mixture"
        )
    if not records:
        raise ValueError("mixture combination requires a continuous component")
    continuous = _continuous_measure_from_records(
        left.space,
        records,
        value_kind=left.value_kind,
        provenance="mixture",
    )
    if atom_weight <= 0.0 or not atomic_particles:
        return continuous
    atomic = Measure.empirical(left.space, atomic_particles, atomic_weights, value_kind=left.value_kind)
    return Measure.mixture(
        left.space,
        atomic,
        continuous,
        atom_weight=atom_weight,
        value_kind=left.value_kind,
        provenance="mixture",
    )


def spaces_to_arrow(spaces: Sequence[Space]) -> pa.Table:
    records = [space.to_record() for space in spaces]
    table = (
        pa.Table.from_pylist(records)
        if records
        else pa.table(
            {
                "space_id": pa.array([], type=pa.string()),
                "version": pa.array([], type=pa.string()),
                "dimension": pa.array([], type=pa.int32()),
                "geometry": pa.array([], type=pa.string()),
                "metric": pa.array([], type=pa.string()),
                "provenance": pa.array([], type=pa.string()),
            }
        )
    )
    return table.replace_schema_metadata({b"jcube.measure": WIRE_VERSION, b"jcube.kind": b"spaces"})


def atoms_to_arrow(atoms: Sequence[Atom]) -> pa.Table:
    rows = [
        {
            "atom_id": atom.atom_id,
            "space_id": atom.space.space_id,
            "version": atom.space.version,
            "dimension": atom.space.dimension,
            "coordinates": list(atom.coordinates),
            "provenance": atom.provenance,
        }
        for atom in atoms
    ]
    table = (
        pa.Table.from_pylist(rows)
        if rows
        else pa.table(
            {
                "atom_id": pa.array([], type=pa.string()),
                "space_id": pa.array([], type=pa.string()),
                "version": pa.array([], type=pa.string()),
                "dimension": pa.array([], type=pa.int32()),
                "coordinates": pa.array([], type=pa.list_(pa.float64())),
                "provenance": pa.array([], type=pa.string()),
            }
        )
    )
    return table.replace_schema_metadata({b"jcube.measure": WIRE_VERSION, b"jcube.kind": b"atoms"})


def measures_to_arrow(measures: Sequence[Measure], *, ids: Sequence[str] | None = None) -> pa.Table:
    if ids is not None and len(ids) != len(measures):
        raise ValueError("ids length must match measures length")
    rows = []
    for i, measure in enumerate(measures):
        rows.append(
            {
                "measure_id": ids[i] if ids is not None else f"m{i}",
                "space_id": measure.space.space_id,
                "version": measure.space.version,
                "kind": measure.kind.value,
                "value_kind": measure.value_kind.value,
                "particles": [list(row) for row in measure.particles],
                "weights": list(measure.weights),
                "mean": list(measure.mean) if measure.mean is not None else None,
                "scale": list(measure.scale) if measure.scale is not None else None,
                "low": list(measure.low) if measure.low is not None else None,
                "high": list(measure.high) if measure.high is not None else None,
                "df": measure.df,
                "provenance": measure.provenance,
                "operator_id": measure.operator_id,
                "atom_weight": measure.atom_weight,
                "continuous_kind": None if measure.continuous_kind is None else measure.continuous_kind.value,
                "params_json": json.dumps(dict(measure.params), sort_keys=True, default=str),
            }
        )
    table = (
        pa.Table.from_pylist(rows)
        if rows
        else pa.table(
            {
                "measure_id": pa.array([], type=pa.string()),
                "space_id": pa.array([], type=pa.string()),
                "version": pa.array([], type=pa.string()),
                "kind": pa.array([], type=pa.string()),
                "value_kind": pa.array([], type=pa.string()),
                "particles": pa.array([], type=pa.list_(pa.list_(pa.float64()))),
                "weights": pa.array([], type=pa.list_(pa.float64())),
                "mean": pa.array([], type=pa.list_(pa.float64())),
                "scale": pa.array([], type=pa.list_(pa.float64())),
                "low": pa.array([], type=pa.list_(pa.float64())),
                "high": pa.array([], type=pa.list_(pa.float64())),
                "df": pa.array([], type=pa.float64()),
                "provenance": pa.array([], type=pa.string()),
                "operator_id": pa.array([], type=pa.string()),
                "atom_weight": pa.array([], type=pa.float64()),
                "continuous_kind": pa.array([], type=pa.string()),
                "params_json": pa.array([], type=pa.string()),
            }
        )
    )
    return table.replace_schema_metadata({b"jcube.measure": WIRE_VERSION, b"jcube.kind": b"measures"})


def morphisms_to_arrow(morphisms: Sequence[Morphism]) -> pa.Table:
    rows = [morphism.to_record() for morphism in morphisms]
    table = (
        pa.Table.from_pylist(rows)
        if rows
        else pa.table(
            {
                "morphism_id": pa.array([], type=pa.string()),
                "kind": pa.array([], type=pa.string()),
                "source_space_id": pa.array([], type=pa.string()),
                "source_version": pa.array([], type=pa.string()),
                "target_space_id": pa.array([], type=pa.string()),
                "target_version": pa.array([], type=pa.string()),
                "provenance": pa.array([], type=pa.string()),
                "params_json": pa.array([], type=pa.string()),
            }
        )
    )
    return table.replace_schema_metadata({b"jcube.measure": WIRE_VERSION, b"jcube.kind": b"morphisms"})


def spaces_from_arrow(table: pa.Table) -> list[Space]:
    return [
        Space(
            space_id=str(row["space_id"]),
            version=str(row["version"]),
            dimension=int(row["dimension"]),
            geometry=str(row["geometry"]),
            metric=str(row["metric"]),
            provenance=str(row.get("provenance") or ""),
        )
        for row in table.to_pylist()
    ]


def atoms_from_arrow(table: pa.Table, spaces: Mapping[tuple[str, str], Space]) -> list[Atom]:
    atoms: list[Atom] = []
    for row in table.to_pylist():
        key = (str(row["space_id"]), str(row["version"]))
        if key not in spaces:
            raise SpaceMismatchError(f"atom references unknown space {key}")
        atoms.append(
            Atom(
                space=spaces[key],
                coordinates=tuple(float(x) for x in row["coordinates"]),
                atom_id=str(row.get("atom_id") or ""),
                provenance=str(row.get("provenance") or ""),
            )
        )
    return atoms


def measures_from_arrow(table: pa.Table, spaces: Mapping[tuple[str, str], Space]) -> list[Measure]:
    measures: list[Measure] = []
    for row in table.to_pylist():
        key = (str(row["space_id"]), str(row["version"]))
        if key not in spaces:
            raise SpaceMismatchError(f"measure references unknown space {key}")
        space = spaces[key]
        particles = tuple(tuple(float(x) for x in particle) for particle in row["particles"])
        measures.append(
            Measure(
                space=space,
                kind=MeasureKind(str(row["kind"])),
                value_kind=ValueKind(str(row["value_kind"])),
                particles=particles,
                weights=tuple(float(w) for w in row["weights"]),
                mean=tuple(float(x) for x in row["mean"]) if row.get("mean") is not None else None,
                scale=tuple(float(x) for x in row["scale"]) if row.get("scale") is not None else None,
                low=tuple(float(x) for x in row["low"]) if row.get("low") is not None else None,
                high=tuple(float(x) for x in row["high"]) if row.get("high") is not None else None,
                df=float(row["df"]) if row.get("df") is not None else None,
                provenance=str(row.get("provenance") or ""),
                operator_id=str(row.get("operator_id") or ""),
                atom_weight=float(row["atom_weight"]) if row.get("atom_weight") is not None else None,
                continuous_kind=(
                    MeasureKind(str(row["continuous_kind"])) if row.get("continuous_kind") is not None else None
                ),
                params=json.loads(row["params_json"]) if row.get("params_json") else {},
            )
        )
    return measures
