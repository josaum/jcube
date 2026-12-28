"""Generalized relational tables whose every field value is a typed measure.

Observed cells become Dirac point masses. Nulls become explicit missing priors.
Bounds, distributions, JEPA futures, and computable derivations share the same
measure algebra rather than opaque sentinels.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa

from .measure_algebra import (
    ConstraintMorphism,
    DerivationMorphism,
    JEPAPredictMorphism,
    Measure,
    MeasureKind,
    Space,
    SpaceMismatchError,
    ValueKind,
)
from .ontology import TBoxContract


def scalar_space(space_id: str, *, geometry: str = "interval", provenance: str = "") -> Space:
    metric = "hamming" if geometry == "discrete" else "l2"
    return Space(space_id=space_id, version="1", dimension=1, geometry=geometry, metric=metric, provenance=provenance)


def _vocabulary_tag(vocab: tuple[str, ...]) -> str:
    payload = json.dumps(list(vocab), ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _bind_vocabulary(spec: FieldSpec, vocab: tuple[str, ...]) -> FieldSpec:
    """Bind an ordered categorical vocabulary into the field's discrete space identity."""
    if spec.space.geometry != "discrete" or not vocab:
        if vocab == spec.vocabulary:
            return spec
        return FieldSpec(
            name=spec.name,
            space=spec.space,
            value_kind=spec.value_kind,
            bounds=spec.bounds,
            vocabulary=vocab,
            derivation=spec.derivation,
            source_fields=spec.source_fields,
            predictor=spec.predictor,
            missing_prior=spec.missing_prior,
        )
    tag = _vocabulary_tag(vocab)
    version = spec.space.version if spec.space.version.endswith(f":{tag}") else f"{spec.space.version}:{tag}"
    space = Space(
        space_id=spec.space.space_id,
        version=version,
        dimension=spec.space.dimension,
        geometry=spec.space.geometry,
        metric=spec.space.metric,
        provenance=spec.space.provenance,
    )
    if space == spec.space and vocab == spec.vocabulary:
        return spec
    return FieldSpec(
        name=spec.name,
        space=space,
        value_kind=spec.value_kind,
        bounds=spec.bounds,
        vocabulary=vocab,
        derivation=spec.derivation,
        source_fields=spec.source_fields,
        predictor=spec.predictor,
        missing_prior=spec.missing_prior,
    )


@dataclass(frozen=True)
class FieldSpec:
    """Typed field contract: space, value kind, bounds, vocabulary, and operators."""

    name: str
    space: Space
    value_kind: ValueKind = ValueKind.OBSERVED
    bounds: tuple[float, float] | None = None
    vocabulary: tuple[str, ...] = ()
    derivation: str | None = None
    source_fields: tuple[str, ...] = ()
    predictor: str | None = None
    missing_prior: str = "uninformative"


@dataclass(frozen=True)
class ConstraintSpec:
    constraint_id: str
    kind: str
    fields: tuple[str, ...]
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RelationSpec:
    relation_id: str
    from_table: str
    from_fields: tuple[str, ...]
    to_table: str
    to_fields: tuple[str, ...]


@dataclass(frozen=True)
class GeneralizedColumn:
    spec: FieldSpec
    measures: tuple[Measure, ...]

    def entropy_bits(self) -> float:
        from .measure_diagnostics import generalized_entropy_bits

        if not self.measures:
            return 0.0
        return float(sum(generalized_entropy_bits(m) for m in self.measures) / float(len(self.measures)))


@dataclass
class GeneralizedTable:
    """Arrow-compiled table whose cells are typed measures."""

    name: str
    columns: dict[str, GeneralizedColumn]
    constraints: tuple[ConstraintSpec, ...] = ()
    n_rows: int = 0

    def field_names(self) -> tuple[str, ...]:
        return tuple(self.columns)

    def measure(self, field_name: str, row: int) -> Measure:
        return self.columns[field_name].measures[row]

    def to_arrow(self) -> pa.Table:
        rows: list[dict[str, Any]] = []
        for i in range(self.n_rows):
            record: dict[str, Any] = {"table": self.name, "row": i}
            for name, column in self.columns.items():
                measure = column.measures[i]
                record[f"{name}__kind"] = measure.kind.value
                record[f"{name}__value_kind"] = measure.value_kind.value
                record[f"{name}__mean"] = float(measure.mean_vector()[0]) if measure.space.dimension == 1 else None
                record[f"{name}__space"] = measure.space.space_id
            rows.append(record)
        table = pa.Table.from_pylist(rows) if rows else pa.table({"table": pa.array([], type=pa.string())})
        return table.replace_schema_metadata(
            {b"jcube.measure": b"jcube-measure-v1", b"jcube.kind": b"generalized_table"}
        )


@dataclass
class GeneralizedSchema:
    tables: dict[str, tuple[FieldSpec, ...]]
    constraints: tuple[ConstraintSpec, ...] = ()
    relations: tuple[RelationSpec, ...] = ()


def _numeric_values(column: pa.ChunkedArray | pa.Array) -> list[float | None]:
    values: list[float | None] = []
    for raw in column.to_pylist():
        if raw is None:
            values.append(None)
        else:
            values.append(float(raw))
    return values


def _categorical_missing(space: Space, vocabulary: tuple[str, ...], *, provenance: str) -> Measure:
    codes = tuple((float(i),) for i in range(max(len(vocabulary), 1)))
    return Measure.empirical(
        space,
        codes,
        value_kind=ValueKind.MISSING,
        provenance=provenance,
        kind=MeasureKind.UNINFORMATIVE,
    )


def _missing_for_spec(spec: FieldSpec, *, provenance: str) -> Measure:
    if spec.space.geometry == "discrete" and spec.vocabulary:
        return _categorical_missing(spec.space, spec.vocabulary, provenance=provenance)
    if spec.bounds is not None:
        lo, hi = spec.bounds
        return Measure.missing(
            spec.space,
            low=(lo,) * spec.space.dimension,
            high=(hi,) * spec.space.dimension,
            provenance=provenance,
        )
    return Measure.missing(spec.space, provenance=provenance)


def _category_index(vocabulary: tuple[str, ...], value: str) -> float:
    if value in vocabulary:
        return float(vocabulary.index(value))
    raise ValueError(f"label {value!r} is outside the declared vocabulary {vocabulary}")


def _column_bounds(values: Sequence[float | None], spec: FieldSpec) -> tuple[float, float]:
    if spec.bounds is not None:
        return spec.bounds
    observed = [v for v in values if v is not None and np.isfinite(v)]
    if not observed:
        return (-1.0, 1.0)
    lo = float(min(observed))
    hi = float(max(observed))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)


def lift_scalar(
    spec: FieldSpec,
    value: float | str | None,
    *,
    bounds: tuple[float, float],
    vocabulary: tuple[str, ...] = (),
) -> Measure:
    """Lift one Arrow cell into a typed measure of the declared value kind."""
    space = spec.space
    if spec.value_kind is ValueKind.COMPUTABLE:
        raise ValueError("computable fields are produced by derivation morphisms, not raw cells")
    if value is None:
        if space.geometry == "discrete":
            return _categorical_missing(space, vocabulary or spec.vocabulary, provenance=f"{spec.name}:missing")
        return Measure.missing(space, low=(bounds[0],), high=(bounds[1],), provenance=f"{spec.name}:missing")
    if space.geometry == "discrete":
        code = _category_index(vocabulary or spec.vocabulary, str(value))
        return Measure.dirac(space, (code,), provenance=f"{spec.name}:observed")
    numeric = float(value)
    if spec.value_kind is ValueKind.DISTRIBUTION:
        width = max(bounds[1] - bounds[0], 1e-6)
        gaussian = Measure.gaussian(space, (numeric,), (0.05 * width,), provenance=f"{spec.name}:distribution")
        if spec.bounds is None:
            return gaussian
        lo, hi = spec.bounds
        bounded = Measure(
            space=gaussian.space,
            kind=gaussian.kind,
            value_kind=ValueKind.DISTRIBUTION,
            particles=gaussian.particles,
            weights=gaussian.weights,
            mean=gaussian.mean,
            scale=gaussian.scale,
            low=(lo,),
            high=(hi,),
            provenance=gaussian.provenance,
            atom_weight=0.0,
            continuous_kind=gaussian.kind,
        )
        draws = bounded.sample(max(len(gaussian.particles), 16), seed=42)
        return Measure(
            space=gaussian.space,
            kind=gaussian.kind,
            value_kind=ValueKind.DISTRIBUTION,
            particles=tuple(tuple(float(x) for x in row) for row in draws),
            weights=tuple(1.0 / float(len(draws)) for _ in draws),
            mean=gaussian.mean,
            scale=gaussian.scale,
            low=(lo,),
            high=(hi,),
            provenance=gaussian.provenance,
            atom_weight=0.0,
            continuous_kind=gaussian.kind,
        )
    if spec.bounds is not None:
        lo, hi = spec.bounds
        violated = numeric < lo or numeric > hi
        atom = Measure.dirac(
            space,
            (numeric,),
            provenance=f"{spec.name}:out-of-bounds" if violated else f"{spec.name}:observed",
        )
        return Measure(
            space=atom.space,
            kind=atom.kind,
            value_kind=ValueKind.BOUNDED,
            particles=atom.particles,
            weights=atom.weights,
            mean=atom.mean,
            low=(lo,),
            high=(hi,),
            provenance=atom.provenance,
            params={"bounds_violation": violated, "observed": numeric},
            atom_weight=1.0,
        )
    return Measure.dirac(space, (numeric,), provenance=f"{spec.name}:observed")


def infer_field_specs(table: pa.Table, *, table_name: str, tbox: TBoxContract | None = None) -> tuple[FieldSpec, ...]:
    specs: list[FieldSpec] = []
    for name in table.column_names:
        arrow_type = table.schema.field(name).type
        prop = tbox.properties.get(name) if tbox is not None else None
        vocab = tuple(prop.allowed_values) if prop is not None and prop.allowed_values else ()
        if pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
            specs.append(FieldSpec(name=name, space=scalar_space(f"{table_name}.{name}", provenance="arrow-numeric")))
        elif vocab or pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
            specs.append(
                FieldSpec(
                    name=name,
                    space=scalar_space(f"{table_name}.{name}", geometry="discrete", provenance="arrow-categorical"),
                    vocabulary=vocab,
                )
            )
        else:
            specs.append(
                FieldSpec(
                    name=name,
                    space=scalar_space(f"{table_name}.{name}", geometry="discrete", provenance="arrow-other"),
                )
            )
    return tuple(specs)


def compile_arrow_table(
    table: pa.Table,
    *,
    table_name: str,
    specs: Sequence[FieldSpec] | None = None,
    constraints: Sequence[ConstraintSpec] = (),
    tbox: TBoxContract | None = None,
) -> GeneralizedTable:
    """Compile an Arrow table into per-cell typed measures."""
    resolved = tuple(specs) if specs is not None else infer_field_specs(table, table_name=table_name, tbox=tbox)
    resolved = tuple(_bind_vocabulary(spec, spec.vocabulary) for spec in resolved)
    by_name = {spec.name: spec for spec in resolved}
    columns: dict[str, GeneralizedColumn] = {}
    n_rows = int(table.num_rows)
    raw_numeric: dict[str, list[float | None]] = {}

    for spec in resolved:
        if spec.name not in table.column_names:
            continue
        column = table.column(spec.name)
        if spec.space.geometry != "discrete":
            raw_numeric[spec.name] = _numeric_values(column)

    for spec in resolved:
        if spec.value_kind in {ValueKind.COMPUTABLE, ValueKind.FUTURE}:
            continue
        if spec.name not in table.column_names:
            if spec.space.geometry == "discrete":
                spec = _bind_vocabulary(spec, spec.vocabulary)
                by_name[spec.name] = spec
                measures = tuple(
                    _categorical_missing(spec.space, spec.vocabulary, provenance=f"{spec.name}:absent-column")
                    for _ in range(n_rows)
                )
            else:
                low = (spec.bounds[0],) * spec.space.dimension if spec.bounds is not None else None
                high = (spec.bounds[1],) * spec.space.dimension if spec.bounds is not None else None
                measures = tuple(
                    Measure.missing(spec.space, low=low, high=high, provenance=f"{spec.name}:absent-column")
                    for _ in range(n_rows)
                )
            columns[spec.name] = GeneralizedColumn(spec=spec, measures=measures)
            continue
        pylist = table.column(spec.name).to_pylist()
        bounds = _column_bounds(raw_numeric.get(spec.name, []), spec)
        vocab = spec.vocabulary
        if spec.space.geometry == "discrete" and not vocab:
            vocab = tuple(sorted({str(v) for v in pylist if v is not None}))
        if spec.space.geometry == "discrete":
            spec = _bind_vocabulary(spec, vocab)
            by_name[spec.name] = spec
        measures = tuple(lift_scalar(spec, value, bounds=bounds, vocabulary=vocab) for value in pylist)
        columns[spec.name] = GeneralizedColumn(spec=spec, measures=measures)

    compiled = GeneralizedTable(name=table_name, columns=columns, constraints=tuple(constraints), n_rows=n_rows)
    _apply_constraints(compiled)
    _attach_computable_and_future(compiled, by_name, raw_numeric)
    _apply_constraints(compiled)
    return compiled


def _attach_computable_and_future(
    table: GeneralizedTable,
    specs: Mapping[str, FieldSpec],
    raw_numeric: Mapping[str, list[float | None]],
) -> None:
    pending = [
        spec
        for spec in specs.values()
        if (spec.value_kind is ValueKind.COMPUTABLE and spec.derivation and spec.source_fields)
        or (spec.value_kind is ValueKind.FUTURE and spec.predictor)
    ]
    draw_cache: dict[tuple[int, str], np.ndarray] = {}
    while pending:
        progressed = False
        deferred: list[FieldSpec] = []
        pending_names = {spec.name for spec in pending}
        for spec in pending:
            unresolved = [
                src
                for src in _derived_dependencies(spec)
                if src in pending_names or (src not in table.columns and src not in raw_numeric)
            ]
            if unresolved:
                deferred.append(spec)
                continue
            _attach_one_derived_field(table, spec, raw_numeric, draw_cache)
            _apply_constraints(table)
            _sync_draw_cache(table, draw_cache)
            progressed = True
        if not progressed:
            for spec in deferred:
                table.columns[spec.name] = GeneralizedColumn(
                    spec=spec,
                    measures=tuple(
                        _project_categorical_support(
                            _project_field_bounds(
                                _missing_for_spec(spec, provenance=f"{spec.name}:unresolved-dependency"),
                                spec,
                            ),
                            spec,
                        )
                        for _ in range(table.n_rows)
                    ),
                )
            break
        pending = deferred


def _derived_dependencies(spec: FieldSpec) -> tuple[str, ...]:
    if spec.value_kind is ValueKind.FUTURE and spec.predictor:
        return spec.source_fields if spec.source_fields else (spec.predictor,)
    return spec.source_fields


def _sync_draw_cache(table: GeneralizedTable, draw_cache: dict[tuple[int, str], np.ndarray]) -> None:
    parametric = {MeasureKind.GAUSSIAN, MeasureKind.STUDENT_T, MeasureKind.UNIFORM, MeasureKind.UNINFORMATIVE}
    for name, column in table.columns.items():
        for row, measure in enumerate(column.measures):
            key = (row, name)
            if key not in draw_cache:
                continue
            if measure.value_kind is ValueKind.MISSING:
                draw_cache.pop(key, None)
                continue
            if measure.kind in parametric and measure.value_kind not in {ValueKind.COMPUTABLE, ValueKind.FUTURE}:
                continue
            cached = draw_cache[key]
            if measure.low is not None and measure.high is not None:
                lo = float(measure.low[0])
                hi = float(measure.high[0])
                if np.all((cached >= lo) & (cached <= hi)):
                    continue
            elif measure.kind in parametric and measure.value_kind not in {ValueKind.COMPUTABLE, ValueKind.FUTURE}:
                continue
            current = np.asarray(measure.as_matrix()[:, 0], dtype=np.float64)
            if current.shape[0] == cached.shape[0]:
                draw_cache[key] = current
            else:
                draw_cache[key] = np.asarray(current[np.arange(cached.shape[0]) % current.shape[0]], dtype=np.float64)


def _resize_draws(draws: np.ndarray, n: int) -> np.ndarray:
    column = np.asarray(draws, dtype=np.float64).reshape(-1)
    if column.shape[0] == n:
        return column
    return np.asarray(column[np.arange(n) % column.shape[0]], dtype=np.float64)


def _aligned_source_draws(measure: Measure, *, n: int, seed: int) -> np.ndarray:
    derived_kinds = {ValueKind.COMPUTABLE, ValueKind.FUTURE}
    if measure.value_kind in derived_kinds:
        column = np.asarray(measure.as_matrix()[:, 0], dtype=np.float64)
        if column.shape[0] == n:
            return column
        return np.asarray(column[np.arange(n) % column.shape[0]], dtype=np.float64)
    drawn = measure.sample(n, seed=seed)
    return np.asarray(drawn[:, 0], dtype=np.float64)


def _source_field_seed(field_name: str, row: int) -> int:
    digest = hashlib.sha256(field_name.encode("utf-8")).digest()
    name_hash = int.from_bytes(digest[:4], "little")
    return int((42 + row * 1009 + name_hash) % (2**32))


def _same_declared_space(declared: Space, resolved: Space) -> bool:
    return (
        declared.space_id == resolved.space_id
        and declared.geometry == resolved.geometry
        and declared.dimension == resolved.dimension
        and declared.metric == resolved.metric
        and (declared.version == resolved.version or resolved.version.startswith(f"{declared.version}:"))
    )


def _project_categorical_support(measure: Measure, spec: FieldSpec) -> Measure:
    if measure.value_kind is ValueKind.MISSING or spec.space.geometry != "discrete" or not spec.vocabulary:
        return measure
    last = float(max(len(spec.vocabulary) - 1, 0))
    matrix = np.asarray(measure.as_matrix(), dtype=np.float64).copy()
    matrix[:, 0] = np.clip(np.rint(matrix[:, 0]), 0.0, last)
    particles = tuple(tuple(float(x) for x in row) for row in matrix)
    return Measure.empirical(
        spec.space,
        particles,
        weights=measure.weights,
        value_kind=measure.value_kind,
        provenance=measure.provenance,
        kind=MeasureKind.EMPIRICAL,
        operator_id=measure.operator_id,
    )


def _project_field_bounds(measure: Measure, spec: FieldSpec) -> Measure:
    if spec.bounds is None:
        return measure
    lo, hi = spec.bounds
    if measure.value_kind is ValueKind.MISSING:
        return Measure.missing(spec.space, low=(lo,), high=(hi,), provenance=measure.provenance)
    projected = ConstraintMorphism(
        morphism_id=f"{spec.name}:field-bounds",
        space=spec.space,
        low=(lo,),
        high=(hi,),
    ).apply(measure)
    if projected.value_kind is measure.value_kind:
        return projected
    return Measure(
        space=projected.space,
        kind=projected.kind,
        value_kind=measure.value_kind,
        particles=projected.particles,
        weights=projected.weights,
        mean=projected.mean,
        scale=projected.scale,
        low=projected.low,
        high=projected.high,
        df=projected.df,
        provenance=projected.provenance,
        operator_id=projected.operator_id,
        params=projected.params,
    )


def _attach_one_derived_field(
    table: GeneralizedTable,
    spec: FieldSpec,
    raw_numeric: Mapping[str, list[float | None]],
    draw_cache: dict[tuple[int, str], np.ndarray],
) -> None:
    if spec.value_kind is ValueKind.COMPUTABLE and spec.derivation and spec.source_fields:
        source_dim = len(spec.source_fields)
        source_space = Space(
            space_id=f"{table.name}.{spec.name}.inputs",
            version="1",
            dimension=source_dim,
            geometry="euclidean",
            metric="l2",
            provenance="computable-inputs",
        )
        morphism = DerivationMorphism(
            morphism_id=f"{table.name}.{spec.name}:{spec.derivation}",
            source=source_space,
            target=spec.space,
            operator=spec.derivation,
        )
        measures: list[Measure] = []
        n_particles = 16
        for row in range(table.n_rows):
            missing = False
            columns_samples: list[np.ndarray] = []
            cached_draws: dict[str, np.ndarray] = {}
            for src in spec.source_fields:
                if src in cached_draws:
                    columns_samples.append(cached_draws[src])
                    continue
                if src in table.columns:
                    source_measure = table.columns[src].measures[row]
                    if source_measure.value_kind is ValueKind.MISSING:
                        missing = True
                        break
                    cache_key = (row, src)
                    if cache_key in draw_cache:
                        cached_draws[src] = _resize_draws(draw_cache[cache_key], n_particles)
                    else:
                        field_seed = _source_field_seed(src, row)
                        cached_draws[src] = _aligned_source_draws(source_measure, n=n_particles, seed=field_seed)
                        draw_cache[cache_key] = cached_draws[src]
                    columns_samples.append(cached_draws[src])
                elif src in raw_numeric:
                    value = raw_numeric[src][row]
                    if value is None:
                        missing = True
                        break
                    cached_draws[src] = np.full(n_particles, float(value), dtype=np.float64)
                    columns_samples.append(cached_draws[src])
                else:
                    missing = True
                    break
            if missing:
                measures.append(_missing_for_spec(spec, provenance=f"{spec.name}:computable-missing-input"))
                continue
            stacked = np.column_stack(columns_samples)
            source_measure = Measure.empirical(source_space, stacked, value_kind=ValueKind.DISTRIBUTION)
            measures.append(morphism.apply(source_measure))
        projected = tuple(
            _project_categorical_support(_project_field_bounds(measure, spec), spec) for measure in measures
        )
        table.columns[spec.name] = GeneralizedColumn(spec=spec, measures=projected)
        for row, measure in enumerate(projected):
            if measure.value_kind is ValueKind.MISSING:
                continue
            draw_cache[(row, spec.name)] = np.asarray(measure.as_matrix()[:, 0], dtype=np.float64)
        return
    if spec.value_kind is ValueKind.FUTURE and spec.predictor:
        source_name = spec.source_fields[0] if spec.source_fields else spec.predictor
        if source_name not in table.columns:
            return
        source_column = table.columns[source_name]
        source_space = source_column.spec.space
        if not spec.vocabulary and _same_declared_space(spec.space, source_space):
            spec = _bind_vocabulary(
                FieldSpec(
                    name=spec.name,
                    space=source_space,
                    value_kind=spec.value_kind,
                    bounds=spec.bounds,
                    vocabulary=source_column.spec.vocabulary,
                    derivation=spec.derivation,
                    source_fields=spec.source_fields,
                    predictor=spec.predictor,
                    missing_prior=spec.missing_prior,
                ),
                source_column.spec.vocabulary,
            )
        if not source_space.compatible_with(spec.space):
            raise SpaceMismatchError(
                f"future field {spec.name} cannot forecast {source_name} from "
                f"{source_space.space_id} into {spec.space.space_id} without an explicit Morphism"
            )
        history = []
        for measure in table.columns[source_name].measures:
            history.append(measure.mean_vector())
        points = np.vstack(history) if history else np.zeros((1, spec.space.dimension))
        predictor = JEPAPredictMorphism(
            morphism_id=f"{table.name}.{spec.name}:jepa",
            source=spec.space,
            target=spec.space,
        )
        empirical = Measure.empirical(
            spec.space,
            np.asarray(points, dtype=np.float64),
            value_kind=ValueKind.OBSERVED,
        )
        future = _project_categorical_support(_project_field_bounds(predictor.apply(empirical), spec), spec)
        # Broadcast the predictive measure onto each row as a future value kind.
        table.columns[spec.name] = GeneralizedColumn(
            spec=spec,
            measures=tuple(future for _ in range(table.n_rows)),
        )
        future_draws = np.asarray(future.as_matrix()[:, 0], dtype=np.float64)
        for row in range(table.n_rows):
            draw_cache[(row, spec.name)] = future_draws


def _apply_constraints(table: GeneralizedTable) -> None:
    for constraint in table.constraints:
        if constraint.kind == "bounds":
            lo = float(constraint.params["low"])
            hi = float(constraint.params["high"])
            for field_name in constraint.fields:
                if field_name not in table.columns:
                    continue
                column = table.columns[field_name]
                morphism = ConstraintMorphism(
                    morphism_id=constraint.constraint_id,
                    space=column.spec.space,
                    low=(lo,),
                    high=(hi,),
                )
                table.columns[field_name] = GeneralizedColumn(
                    spec=column.spec,
                    measures=tuple(morphism.apply(m) for m in column.measures),
                )
        elif constraint.kind == "vocabulary":
            allowed_labels = tuple(str(v) for v in constraint.params.get("allowed", ()))
            for field_name in constraint.fields:
                if field_name not in table.columns:
                    continue
                column = table.columns[field_name]
                vocab = column.spec.vocabulary
                allowed = tuple(float(vocab.index(label)) for label in allowed_labels if label in vocab)
                if allowed_labels and not allowed:
                    raise ValueError(
                        f"vocabulary constraint {constraint.constraint_id} has no allowed labels in {field_name}"
                    )
                morphism = ConstraintMorphism(
                    morphism_id=constraint.constraint_id,
                    space=column.spec.space,
                    allowed=allowed or None,
                )
                table.columns[field_name] = GeneralizedColumn(
                    spec=column.spec,
                    measures=tuple(morphism.apply(m) for m in column.measures),
                )


def evaluate_foreign_keys(
    tables: Mapping[str, pa.Table],
    relations: Sequence[RelationSpec],
) -> list[dict[str, Any]]:
    """Return FK containment findings without inventing matches for missing keys."""
    findings: list[dict[str, Any]] = []
    for rel in relations:
        child = tables[rel.from_table]
        parent = tables[rel.to_table]
        child_keys = list(zip(*[child.column(c).to_pylist() for c in rel.from_fields], strict=True))
        parent_keys = set(zip(*[parent.column(c).to_pylist() for c in rel.to_fields], strict=True))
        missing = 0
        unmatched = 0
        for key in child_keys:
            if any(v is None for v in key):
                missing += 1
            elif key not in parent_keys:
                unmatched += 1
        findings.append(
            {
                "relation_id": rel.relation_id,
                "from_table": rel.from_table,
                "to_table": rel.to_table,
                "n_rows": len(child_keys),
                "missing_keys": missing,
                "unmatched_keys": unmatched,
                "preserved": unmatched == 0,
            }
        )
    return findings


def column_measure_matrix(column: GeneralizedColumn) -> np.ndarray:
    """Stack per-row mean vectors for geometry diagnostics."""
    return np.vstack([measure.mean_vector() for measure in column.measures])
