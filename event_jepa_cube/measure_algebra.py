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
from dataclasses import dataclass, field
from enum import StrEnum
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


def _standard_normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _standard_normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _clipped_normal_mean(mu: float, sigma: float, low: float, high: float) -> float:
    """Expectation of ``clip(N(mu, sigma^2), low, high)``."""
    if high < low:
        raise ValueError("clipped support high must be >= low")
    scale = max(float(sigma), 1e-12)
    alpha = (low - mu) / scale
    beta = (high - mu) / scale
    cdf_low = _standard_normal_cdf(alpha)
    cdf_high = _standard_normal_cdf(beta)
    return (
        low * cdf_low
        + high * (1.0 - cdf_high)
        + mu * (cdf_high - cdf_low)
        + scale * (_standard_normal_pdf(alpha) - _standard_normal_pdf(beta))
    )


def _truncated_normal_mean(mu: float, sigma: float, low: float, high: float) -> float:
    """Expectation of ``N(mu, sigma^2)`` conditioned on ``[low, high]``."""
    if high < low:
        raise ValueError("truncated support high must be >= low")
    if high == low:
        return float(low)
    scale = max(float(sigma), 1e-12)
    alpha = (low - mu) / scale
    beta = (high - mu) / scale
    mass = _standard_normal_cdf(beta) - _standard_normal_cdf(alpha)
    if mass <= 1e-15:
        raise ValueError("Gaussian truncation has empty probability mass on the requested support")
    return mu + scale * (_standard_normal_pdf(alpha) - _standard_normal_pdf(beta)) / mass


def _norm_ppf(p: float) -> float:
    lo, hi = -12.0, 12.0
    target = min(max(float(p), 1e-15), 1.0 - 1e-15)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _standard_normal_cdf(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _truncated_normal_draws(
    rng: np.random.Generator,
    mean: FloatArray,
    scale: FloatArray,
    low: FloatArray,
    high: FloatArray,
    n: int,
) -> FloatArray:
    draws = np.empty((n, mean.shape[0]), dtype=np.float64)
    for axis in range(mean.shape[0]):
        sig = max(float(scale[axis]), 1e-12)
        alpha = (float(low[axis]) - float(mean[axis])) / sig
        beta = (float(high[axis]) - float(mean[axis])) / sig
        cdf_low = _standard_normal_cdf(alpha)
        cdf_high = _standard_normal_cdf(beta)
        mass = cdf_high - cdf_low
        if mass <= 1e-15:
            raise ValueError("Gaussian truncation has empty probability mass on the requested support")
        uniforms = rng.uniform(cdf_low, cdf_high, size=n)
        draws[:, axis] = float(mean[axis]) + sig * np.asarray([_norm_ppf(float(u)) for u in uniforms], dtype=np.float64)
    return draws


def _component_measure(space: Space, component: Mapping[str, Any]) -> Measure:
    kind = MeasureKind(str(component["kind"]))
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
    bounded = Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=base.particles,
        weights=base.weights,
        mean=base.mean,
        scale=base.scale,
        low=tuple(float(x) for x in low),
        high=tuple(float(x) for x in high),
        df=base.df,
        atom_weight=0.0,
        continuous_kind=base.kind,
    )
    draws = bounded.sample(max(len(base.particles), 16), seed=42)
    return Measure(
        space=space,
        kind=base.kind,
        value_kind=base.value_kind,
        particles=tuple(tuple(float(x) for x in row) for row in draws),
        weights=tuple(1.0 / float(len(draws)) for _ in draws),
        mean=base.mean,
        scale=base.scale,
        low=bounded.low,
        high=bounded.high,
        df=base.df,
        atom_weight=0.0,
        continuous_kind=base.kind,
    )


def _continuous_component_record(measure: Measure, weight: float) -> dict[str, Any]:
    return {
        "kind": (measure.continuous_kind or measure.kind).value,
        "mean": list(measure.mean or measure.mean_vector()),
        "scale": list(measure.scale) if measure.scale is not None else None,
        "low": list(measure.low) if measure.low is not None else None,
        "high": list(measure.high) if measure.high is not None else None,
        "df": measure.df,
        "weight": float(weight),
    }


def _atomic_kinds() -> set[MeasureKind]:
    return {MeasureKind.DIRAC, MeasureKind.EMPIRICAL}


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

    def _clip_to_support(self, draws: FloatArray) -> FloatArray:
        if self.low is None or self.high is None:
            return draws
        return np.asarray(
            np.clip(draws, np.asarray(self.low, dtype=np.float64), np.asarray(self.high, dtype=np.float64)),
            dtype=np.float64,
        )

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
            return Measure(
                space=self.space,
                kind=MeasureKind.MIXTURE,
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
                continuous_kind=self.continuous_kind or MeasureKind.GAUSSIAN,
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
            if (
                self.mean is not None
                and self.low is not None
                and self.high is not None
                and self.kind in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE}
            ):
                scale = self.scale if self.scale is not None else tuple(1.0 for _ in self.mean)
                return np.asarray(
                    [
                        _truncated_normal_mean(mu, sig, lo, hi)
                        for mu, sig, lo, hi in zip(self.mean, scale, self.low, self.high, strict=True)
                    ],
                    dtype=np.float64,
                )
            if (
                self.mean is not None
                and self.low is not None
                and self.high is not None
                and (self.continuous_kind or self.kind) is MeasureKind.STUDENT_T
            ):
                particles = self.as_matrix()
                low = np.asarray(self.low, dtype=np.float64)
                high = np.asarray(self.high, dtype=np.float64)
                inside = np.all((particles >= low) & (particles <= high), axis=1)
                if np.any(inside):
                    return np.asarray(particles[inside].mean(axis=0), dtype=np.float64)
                return np.asarray(self.sample(256, seed=42).mean(axis=0), dtype=np.float64)
            components = self.params.get("continuous_components") if self.params else None
            if components:
                total = np.zeros(self.space.dimension, dtype=np.float64)
                mass = 0.0
                for component in components:
                    weight = float(component["weight"])
                    total += weight * np.asarray(component["mean"], dtype=np.float64)
                    mass += weight
                return total / max(mass, 1e-15)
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
            draws = np.asarray(mean + scale * rng.standard_t(df, size=(n, self.space.dimension)), dtype=np.float64)
            if self.low is None or self.high is None:
                return draws
            low = np.asarray(self.low, dtype=np.float64)
            high = np.asarray(self.high, dtype=np.float64)
            kept: list[FloatArray] = []
            proposals = 0
            batch_size = max(n, 256)
            max_proposals = max(100_000, n * 10_000)
            while len(kept) < n and proposals < max_proposals:
                batch = np.asarray(
                    mean + scale * rng.standard_t(df, size=(batch_size, self.space.dimension)), dtype=np.float64
                )
                inside = np.all((batch >= low) & (batch <= high), axis=1)
                kept.extend(batch[inside])
                proposals += batch_size
            if not kept:
                raise ValueError("Student-t truncation has empty probability mass on the requested support")
            if len(kept) < n:
                extra = rng.choice(len(kept), size=n - len(kept), replace=True)
                kept.extend(kept[int(i)] for i in extra)
            return np.asarray(kept[:n], dtype=np.float64)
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
        cont_kind = continuous.continuous_kind or continuous.kind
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
            params=dict(continuous.params) if continuous.params else {},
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
        mapped = np.asarray(self._map_points(measure.as_matrix()), dtype=np.float64)
        value_kind = measure.value_kind
        kind = MeasureKind.EMPIRICAL if measure.kind is not MeasureKind.DIRAC else MeasureKind.DIRAC
        if measure.kind is MeasureKind.DIRAC and mapped.shape[0] == 1:
            return Measure.dirac(
                self.target,
                mapped[0],
                provenance=self.morphism_id,
                value_kind=value_kind,
            )
        return Measure.empirical(
            self.target,
            mapped,
            measure.weights if mapped.shape[0] == len(measure.weights) else None,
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


def _is_diagonal(matrix: FloatArray) -> bool:
    return matrix.shape[0] == matrix.shape[1] and np.allclose(matrix, np.diag(np.diag(matrix)))


def _transform_scale(scale: tuple[float, ...], weight: FloatArray) -> tuple[float, ...]:
    sig = np.asarray(scale, dtype=np.float64)
    if weight.shape[0] != weight.shape[1]:
        transformed = np.sqrt(np.maximum((sig[:, None] * weight) ** 2, 0.0).sum(axis=0))
        return tuple(float(x) for x in transformed)
    if _is_diagonal(weight):
        return tuple(float(abs(weight[i, i]) * sig[i]) for i in range(sig.shape[0]))
    cov = weight.T @ np.diag(sig * sig) @ weight
    off = cov - np.diag(np.diag(cov))
    if np.max(np.abs(off)) > 1e-8:
        raise ValueError("transformed Gaussian covariance is not diagonal")
    return tuple(float(math.sqrt(max(cov[i, i], 0.0))) for i in range(cov.shape[0]))


def _transform_bounds(
    low: tuple[float, ...] | None,
    high: tuple[float, ...] | None,
    weight: FloatArray,
    bias: FloatArray,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    if low is None or high is None:
        return low, high
    lo = np.asarray(low, dtype=np.float64)
    hi = np.asarray(high, dtype=np.float64)
    if weight.shape[0] == 1 and weight.shape[1] == 1:
        mapped = np.asarray([lo[0] * weight[0, 0] + bias[0], hi[0] * weight[0, 0] + bias[0]], dtype=np.float64)
        return (float(mapped.min()),), (float(mapped.max()),)
    signed = np.abs(weight)
    if (
        weight.shape[0] == weight.shape[1]
        and np.allclose(signed.sum(axis=0), 1.0)
        and np.allclose(signed.sum(axis=1), 1.0)
        and np.all((signed == 0.0) | np.isclose(signed, 1.0))
    ):
        mapped_low = np.empty(weight.shape[1], dtype=np.float64)
        mapped_high = np.empty(weight.shape[1], dtype=np.float64)
        for axis in range(weight.shape[1]):
            source_axis = int(np.argmax(signed[:, axis]))
            scale = float(weight[source_axis, axis])
            first = scale * float(lo[source_axis]) + float(bias[axis])
            second = scale * float(hi[source_axis]) + float(bias[axis])
            mapped_low[axis] = min(first, second)
            mapped_high[axis] = max(first, second)
        return tuple(float(x) for x in mapped_low), tuple(float(x) for x in mapped_high)
    if _is_diagonal(weight):
        mapped_low = lo * np.diag(weight) + bias
        mapped_high = hi * np.diag(weight) + bias
        return (
            tuple(float(min(a, b)) for a, b in zip(mapped_low, mapped_high, strict=True)),
            tuple(float(max(a, b)) for a, b in zip(mapped_low, mapped_high, strict=True)),
        )
    raise ValueError("transformed bounds are not an axis-aligned product law")


def _push_component_record(
    component: Mapping[str, Any],
    weight: FloatArray,
    bias: FloatArray,
    dimension: int,
) -> dict[str, Any]:
    mean = tuple(float(x) for x in (np.asarray(component["mean"], dtype=np.float64) @ weight + bias))
    scale = None
    if component.get("scale") is not None:
        scale = list(_transform_scale(tuple(float(x) for x in component["scale"]), weight))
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
    return {
        "kind": component["kind"],
        "mean": list(mean),
        "scale": scale,
        "low": low,
        "high": high,
        "df": component.get("df"),
        "weight": float(component["weight"]),
    }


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
    if components and atom_weight <= 0.0 and weight is not None:
        pushed_components = []
        for component in components:
            pushed_components.append(_push_component_record(component, weight, bias, morphism.target.dimension))
        mean = tuple(
            float(x)
            for x in sum(
                (float(component["weight"]) * np.asarray(component["mean"]) for component in pushed_components),
                np.zeros(morphism.target.dimension),
            )
        )
        return Measure(
            space=morphism.target,
            kind=MeasureKind.MIXTURE,
            value_kind=measure.value_kind,
            particles=tuple(tuple(float(x) for x in row) for row in morphism._map_points(measure.as_matrix())),
            weights=measure.weights,
            mean=mean,
            provenance=morphism.morphism_id,
            operator_id=morphism.morphism_id,
            atom_weight=0.0,
            continuous_kind=measure.continuous_kind or MeasureKind.GAUSSIAN,
            params={"continuous_components": tuple(pushed_components)},
        )
    if weight is None or continuous.mean is None:
        return None
    mean = tuple(float(x) for x in (np.asarray(continuous.mean) @ weight + bias))
    try:
        scale = _transform_scale(continuous.scale, weight) if continuous.scale is not None else None
        low, high = _transform_bounds(continuous.low, continuous.high, weight, bias)
    except ValueError:
        return None
    cont_kind = continuous.continuous_kind or continuous.kind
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
        if self.nu <= 0.0:
            raise ValueError("nu must be positive")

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
            denom = np.where(np.abs(points[:, 1]) < 1e-12, 1e-12, points[:, 1])
            return np.asarray((points[:, 0] / denom).reshape(-1, 1), dtype=np.float64)
        if self.operator == "bmi":
            if points.shape[1] < 2:
                raise ValueError("bmi derivation requires weight and height dimensions")
            height = np.where(np.abs(points[:, 1]) < 1e-12, 1e-12, points[:, 1])
            return np.asarray((points[:, 0] / (height * height)).reshape(-1, 1), dtype=np.float64)
        raise ValueError(f"unsupported derivation operator {self.operator!r}")

    def apply(self, measure: Measure) -> Measure:
        self.source.require_compatible(measure.space, context="derivation.apply")
        atom_weight = 1.0 if measure.atom_weight is None else float(measure.atom_weight)
        if measure.kind is MeasureKind.MIXTURE or atom_weight < 1.0:
            draws = measure.sample(max(len(measure.particles), 64), seed=42)
            mapped = np.asarray(self._map_points(draws), dtype=np.float64)
            return Measure.empirical(
                self.target,
                mapped,
                value_kind=ValueKind.COMPUTABLE,
                provenance=self.morphism_id,
                kind=MeasureKind.COMPUTABLE,
                operator_id=self.morphism_id,
            )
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
    continuous = measure.continuous_component() if measure.kind is MeasureKind.MIXTURE else measure
    if continuous is None:
        raise ValueError("constraint support intersection is empty")
    records = continuous.params.get("continuous_components") if continuous.params else None
    if records:
        conditioned = _condition_continuous_components(
            continuous,
            records,
            low,
            high,
            value_kind=value_kind,
            provenance=provenance,
        )
        if measure.kind is MeasureKind.MIXTURE and 0.0 < atom_weight < 1.0:
            return _renormalize_conditioned_mixture(
                measure,
                conditioned,
                low,
                high,
                atom_weight=atom_weight,
                value_kind=value_kind,
                provenance=provenance,
            )
        return conditioned
    cont_low = tuple(max(lo, measure_lo) for lo, measure_lo in zip(low, continuous.low or low, strict=True))
    cont_high = tuple(min(hi, measure_hi) for hi, measure_hi in zip(high, continuous.high or high, strict=True))
    mixture_continuous_empty = any(hi < lo for lo, hi in zip(cont_low, cont_high, strict=True))
    if mixture_continuous_empty and measure.kind is not MeasureKind.MIXTURE:
        raise ValueError("constraint support intersection is empty")
    kind = continuous.continuous_kind or continuous.kind
    if mixture_continuous_empty:
        conditioned = measure
        # Continuous support vanished; mixture renormalization below may keep the atomic component.
    elif kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}:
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
        and continuous.mean is not None
    ):
        scale = continuous.scale if continuous.scale is not None else tuple(1.0 for _ in continuous.mean)
        if kind is not MeasureKind.STUDENT_T:
            for mu, sig, lo, hi in zip(continuous.mean, scale, cont_low, cont_high, strict=True):
                mass = _standard_normal_cdf((hi - mu) / max(sig, 1e-12)) - _standard_normal_cdf(
                    (lo - mu) / max(sig, 1e-12)
                )
                if mass <= 1e-15:
                    raise ValueError("constraint support intersection is empty")
        draws = Measure(
            space=measure.space,
            kind=kind,
            value_kind=value_kind,
            particles=continuous.particles,
            weights=continuous.weights,
            mean=continuous.mean,
            scale=scale,
            low=cont_low,
            high=cont_high,
            df=continuous.df,
            provenance=provenance,
            operator_id=provenance,
            atom_weight=0.0,
            continuous_kind=kind,
        ).sample(max(len(continuous.particles), 16), seed=42)
        conditioned = Measure(
            space=measure.space,
            kind=kind,
            value_kind=value_kind,
            particles=tuple(tuple(float(x) for x in row) for row in draws),
            weights=_normalize_weights(None, len(draws)),
            mean=continuous.mean,
            scale=scale,
            low=cont_low,
            high=cont_high,
            df=continuous.df,
            provenance=provenance,
            operator_id=provenance,
            atom_weight=0.0,
            continuous_kind=kind,
        )
    else:
        kept_particles = []
        kept_weights = []
        source = continuous
        for particle, weight in zip(source.particles, source.weights, strict=True):
            if _inside_box(particle, cont_low, cont_high):
                kept_particles.append(particle)
                kept_weights.append(float(weight))
        if not kept_particles:
            raise ValueError("constraint support intersection is empty")
        conditioned = Measure(
            space=measure.space,
            kind=MeasureKind.EMPIRICAL,
            value_kind=value_kind,
            particles=tuple(kept_particles),
            weights=_normalize_weights(kept_weights, len(kept_particles)),
            low=cont_low,
            high=cont_high,
            provenance=provenance,
            operator_id=provenance,
            atom_weight=1.0,
        )
    if measure.kind is MeasureKind.MIXTURE and 0.0 < atom_weight < 1.0:
        return _renormalize_conditioned_mixture(
            measure,
            conditioned,
            low,
            high,
            atom_weight=atom_weight,
            value_kind=value_kind,
            provenance=provenance,
        )
    return conditioned


def _condition_continuous_components(
    measure: Measure,
    records: Sequence[Mapping[str, Any]],
    low: tuple[float, ...],
    high: tuple[float, ...],
    *,
    value_kind: ValueKind,
    provenance: str,
) -> Measure:
    kept: list[dict[str, Any]] = []
    for record in records:
        component = _component_measure(measure.space, record)
        survival = _continuous_survival(component, low, high)
        if survival <= 0.0:
            continue
        conditioned = _condition_bounds(component, low, high, value_kind=value_kind, provenance=provenance)
        kept.append(_continuous_component_record(conditioned, float(record["weight"]) * survival))
    if not kept:
        raise ValueError("constraint support intersection is empty")
    return _continuous_measure_from_records(
        measure.space,
        kept,
        value_kind=value_kind,
        provenance=provenance,
    )


def _renormalize_conditioned_mixture(
    measure: Measure,
    conditioned: Measure,
    low: tuple[float, ...],
    high: tuple[float, ...],
    *,
    atom_weight: float,
    value_kind: ValueKind,
    provenance: str,
) -> Measure:
    kept_particles: list[tuple[float, ...]] = []
    kept_weights: list[float] = []
    for particle, weight in zip(measure.particles, measure.weights, strict=True):
        if _inside_box(particle, low, high):
            kept_particles.append(particle)
            kept_weights.append(float(weight))
    atomic_surv = float(sum(kept_weights))
    cont_surv = _continuous_survival(measure.continuous_component() or measure, low, high)
    total = atom_weight * atomic_surv + (1.0 - atom_weight) * cont_surv
    if total <= 0.0:
        raise ValueError("constraint support intersection is empty")
    new_atom = (atom_weight * atomic_surv) / total
    if new_atom >= 1.0 - 1e-15:
        return Measure.empirical(
            measure.space, kept_particles, kept_weights, value_kind=value_kind, provenance=provenance
        )
    if new_atom <= 1e-15:
        return conditioned
    atomic = Measure.empirical(measure.space, kept_particles, kept_weights, value_kind=value_kind)
    return Measure.mixture(
        measure.space,
        atomic,
        conditioned,
        atom_weight=new_atom,
        value_kind=value_kind,
        provenance=provenance,
    )


def _continuous_survival(measure: Measure, low: tuple[float, ...], high: tuple[float, ...]) -> float:
    records = measure.params.get("continuous_components") if measure.params else None
    if records:
        total = 0.0
        mass = 0.0
        for record in records:
            weight = float(record["weight"])
            total += weight * _continuous_survival(_component_measure(measure.space, record), low, high)
            mass += weight
        return total / max(mass, 1e-15)
    kind = measure.continuous_kind or measure.kind
    uniform_kinds = {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}
    if kind in uniform_kinds and measure.low is not None and measure.high is not None:
        surv = 1.0
        for lo, hi, src_lo, src_hi in zip(low, high, measure.low, measure.high, strict=True):
            width = float(src_hi) - float(src_lo)
            overlap = min(float(hi), float(src_hi)) - max(float(lo), float(src_lo))
            if width <= 0.0 or overlap <= 0.0:
                return 0.0
            surv *= overlap / width
        return surv
    if measure.mean is not None and measure.scale is not None:
        surv = 1.0
        for axis, (mu, sig, lo, hi) in enumerate(zip(measure.mean, measure.scale, low, high, strict=True)):
            scale = max(float(sig), 1e-12)
            current_lo = float(measure.low[axis]) if measure.low is not None else float("-inf")
            current_hi = float(measure.high[axis]) if measure.high is not None else float("inf")
            next_lo = max(float(lo), current_lo)
            next_hi = min(float(hi), current_hi)
            if next_hi < next_lo:
                return 0.0

            def _mass(left: float, right: float, *, mu: float = float(mu), scale: float = scale) -> float:
                left_cdf = 0.0 if left == float("-inf") else _standard_normal_cdf((left - mu) / scale)
                right_cdf = 1.0 if right == float("inf") else _standard_normal_cdf((right - mu) / scale)
                return max(right_cdf - left_cdf, 0.0)

            current = _mass(current_lo, current_hi)
            if current <= 0.0:
                return 0.0
            surv *= _mass(next_lo, next_hi) / current
        return surv
    particles = measure.as_matrix()
    inside = np.all((particles >= np.asarray(low)) & (particles <= np.asarray(high)), axis=1)
    return float(np.mean(inside))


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
    normalized: list[dict[str, Any]] = []
    for record in records:
        item = dict(record)
        item["weight"] = float(record["weight"]) / max(total, 1e-15)
        normalized.append(item)
    if len(normalized) == 1:
        reconstructed = _component_measure(space, normalized[0])
        return Measure(
            space=reconstructed.space,
            kind=reconstructed.kind,
            value_kind=value_kind,
            particles=reconstructed.particles,
            weights=reconstructed.weights,
            mean=reconstructed.mean,
            scale=reconstructed.scale,
            low=reconstructed.low,
            high=reconstructed.high,
            df=reconstructed.df,
            provenance=provenance,
            atom_weight=0.0,
            continuous_kind=reconstructed.continuous_kind or reconstructed.kind,
            params=reconstructed.params,
        )
    mean = tuple(
        float(x)
        for x in sum(
            (float(record["weight"]) * np.asarray(record["mean"], dtype=np.float64) for record in normalized),
            np.zeros(space.dimension),
        )
    )
    particles: list[tuple[float, ...]] = []
    weights: list[float] = []
    for record in normalized:
        component = _component_measure(space, record)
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
        mean=mean,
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
    if atom_weight >= 1.0 - 1e-15:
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
    if atom_weight <= 1e-15 or not atomic_particles:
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
    table = pa.Table.from_pylist(rows) if rows else pa.table({"measure_id": pa.array([], type=pa.string())})
    return table.replace_schema_metadata({b"jcube.measure": WIRE_VERSION, b"jcube.kind": b"measures"})


def morphisms_to_arrow(morphisms: Sequence[Morphism]) -> pa.Table:
    rows = [morphism.to_record() for morphism in morphisms]
    table = pa.Table.from_pylist(rows) if rows else pa.table({"morphism_id": pa.array([], type=pa.string())})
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
