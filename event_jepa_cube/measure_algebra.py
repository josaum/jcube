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

    def mean_vector(self) -> FloatArray:
        if (
            self.mean is not None
            and self.low is not None
            and self.high is not None
            and self.kind in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE}
        ):
            scale = self.scale if self.scale is not None else tuple(1.0 for _ in self.mean)
            return np.asarray(
                [
                    _clipped_normal_mean(mu, sig, lo, hi)
                    for mu, sig, lo, hi in zip(self.mean, scale, self.low, self.high, strict=True)
                ],
                dtype=np.float64,
            )
        if self.mean is not None:
            return np.asarray(self.mean, dtype=np.float64)
        return np.asarray(self.weight_array() @ self.as_matrix(), dtype=np.float64)

    def sample(self, n: int, *, seed: int = 42) -> FloatArray:
        if n < 1:
            raise ValueError("sample count must be positive")
        rng = np.random.default_rng(seed)
        if self.kind is MeasureKind.DIRAC:
            return np.repeat(self.as_matrix()[:1], n, axis=0)
        if (
            self.kind in {MeasureKind.GAUSSIAN, MeasureKind.PREDICTIVE, MeasureKind.COMPUTABLE}
            and self.mean is not None
        ):
            mean = np.asarray(self.mean, dtype=np.float64)
            scale = np.asarray(
                self.scale if self.scale is not None else np.ones(self.space.dimension), dtype=np.float64
            )
            draws = np.asarray(
                rng.normal(mean, np.maximum(scale, 1e-12), size=(n, self.space.dimension)), dtype=np.float64
            )
            return self._clip_to_support(draws)
        if self.kind is MeasureKind.STUDENT_T and self.mean is not None:
            mean = np.asarray(self.mean, dtype=np.float64)
            scale = np.asarray(
                self.scale if self.scale is not None else np.ones(self.space.dimension), dtype=np.float64
            )
            df = float(self.df if self.df is not None else 4.0)
            draws = rng.standard_t(df, size=(n, self.space.dimension))
            return self._clip_to_support(np.asarray(mean + scale * draws, dtype=np.float64))
        if (
            self.kind in {MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}
            and self.low is not None
            and self.high is not None
        ):
            low = np.asarray(self.low, dtype=np.float64)
            high = np.asarray(self.high, dtype=np.float64)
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
    """Push numeric feature rows through native TailFlow (NumPy Student-t fallback)."""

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
        out = np.array(points, dtype=np.float64, copy=True)
        if self.low is not None:
            out = np.maximum(out, np.asarray(self.low, dtype=np.float64))
        if self.high is not None:
            out = np.minimum(out, np.asarray(self.high, dtype=np.float64))
        if self.allowed is not None and self.space.dimension == 1:
            allowed = np.asarray(self.allowed, dtype=np.float64)
            idx = np.abs(out[:, :1] - allowed[None, :]).argmin(axis=1)
            out[:, 0] = allowed[idx]
        return out

    def apply(self, measure: Measure) -> Measure:
        pushed = super().apply(measure)
        return Measure(
            space=pushed.space,
            kind=pushed.kind,
            value_kind=(
                measure.value_kind
                if measure.value_kind in {ValueKind.OBSERVED, ValueKind.MISSING}
                else ValueKind.BOUNDED
            ),
            particles=pushed.particles,
            weights=pushed.weights,
            mean=tuple(float(x) for x in pushed.mean_vector()),
            low=self.low,
            high=self.high,
            provenance=self.morphism_id,
            operator_id=self.morphism_id,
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


def combine_measures(left: Measure, right: Measure, *, morphism: Morphism | None = None) -> Measure:
    transported = right if morphism is None else right.transport(morphism)
    left.space.require_compatible(transported.space, context="combine_measures")
    particles = left.particles + transported.particles
    weights = tuple(0.5 * w for w in left.weights) + tuple(0.5 * w for w in transported.weights)
    return Measure.empirical(left.space, particles, weights, value_kind=left.value_kind, provenance="mixture")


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
            )
        )
    return measures
