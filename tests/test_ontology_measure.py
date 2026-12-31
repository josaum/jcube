"""Integration tests for generalized tables, ontology graphs, and diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pyarrow as pa
import pytest

from event_jepa_cube.generalized_table import (
    ConstraintSpec,
    FieldSpec,
    GeneralizedSchema,
    RelationSpec,
    compile_arrow_table,
    evaluate_foreign_keys,
    scalar_space,
)
from event_jepa_cube.measure_algebra import Measure, Space, SpaceMismatchError, TailFlowMorphism, ValueKind
from event_jepa_cube.measure_diagnostics import generalized_entropy_bits, geometry_report, sliced_wasserstein
from event_jepa_cube.ontology_measure import compile_ontology_graph, overlapping_facets


def _clinic_tables() -> dict[str, pa.Table]:
    return {
        "patients": pa.table(
            {
                "patient_id": ["P1", "P2", "P3"],
                "sex": ["F", "M", "F"],
                "age": [34.0, 51.0, 29.0],
                "weight_kg": [62.0, 81.0, 55.0],
                "height_m": [1.64, 1.78, 1.70],
            }
        ),
        "encounters": pa.table(
            {
                "encounter_id": ["E1", "E2", "E3"],
                "patient_id": ["P1", "P2", "P9"],
                "los_days": [2.0, 5.0, 1.0],
            }
        ),
        "labs": pa.table(
            {
                "lab_id": ["L1", "L2", "L3", "L4"],
                "encounter_id": ["E1", "E1", "E2", "E3"],
                "glucose": [5.4, None, 6.1, 11.8],
                "sodium": [140.0, 139.0, 141.0, 138.5],
            }
        ),
    }


def _schema() -> GeneralizedSchema:
    return GeneralizedSchema(
        tables={
            "patients": (
                FieldSpec("patient_id", scalar_space("patients.patient_id", geometry="discrete")),
                FieldSpec("sex", scalar_space("patients.sex", geometry="discrete"), vocabulary=("F", "M")),
                FieldSpec("age", scalar_space("patients.age"), value_kind=ValueKind.BOUNDED, bounds=(0.0, 120.0)),
                FieldSpec("weight_kg", scalar_space("patients.weight_kg")),
                FieldSpec("height_m", scalar_space("patients.height_m")),
                FieldSpec(
                    "bmi",
                    scalar_space("patients.bmi"),
                    value_kind=ValueKind.COMPUTABLE,
                    derivation="bmi",
                    source_fields=("weight_kg", "height_m"),
                ),
            ),
            "encounters": (
                FieldSpec("encounter_id", scalar_space("encounters.encounter_id", geometry="discrete")),
                FieldSpec("patient_id", scalar_space("encounters.patient_id", geometry="discrete")),
                FieldSpec(
                    "los_days", scalar_space("encounters.los_days"), value_kind=ValueKind.BOUNDED, bounds=(0.0, 60.0)
                ),
            ),
            "labs": (
                FieldSpec("lab_id", scalar_space("labs.lab_id", geometry="discrete")),
                FieldSpec("encounter_id", scalar_space("labs.encounter_id", geometry="discrete")),
                FieldSpec("glucose", scalar_space("labs.glucose")),
                FieldSpec("sodium", scalar_space("labs.sodium")),
                FieldSpec(
                    "glucose_future",
                    scalar_space("labs.glucose"),
                    value_kind=ValueKind.FUTURE,
                    predictor="glucose",
                    source_fields=("glucose",),
                ),
            ),
        },
        constraints=(
            ConstraintSpec("age-bounds", "bounds", ("age",), {"table": "patients", "low": 0.0, "high": 120.0}),
            ConstraintSpec("glucose-bounds", "bounds", ("glucose",), {"table": "labs", "low": 2.0, "high": 30.0}),
        ),
        relations=(
            RelationSpec("enc-patient", "encounters", ("patient_id",), "patients", ("patient_id",)),
            RelationSpec("lab-enc", "labs", ("encounter_id",), "encounters", ("encounter_id",)),
        ),
    )


def test_missing_values_are_explicit_priors_not_nulls() -> None:
    table = compile_arrow_table(_clinic_tables()["labs"], table_name="labs", specs=_schema().tables["labs"])
    observed = table.measure("glucose", 0)
    missing = table.measure("glucose", 1)
    assert observed.kind.value == "dirac"
    assert observed.value_kind is ValueKind.OBSERVED
    assert missing.value_kind is ValueKind.MISSING
    assert generalized_entropy_bits(missing) > generalized_entropy_bits(observed)


def test_bounded_and_computable_and_future_fields() -> None:
    patients = compile_arrow_table(
        _clinic_tables()["patients"],
        table_name="patients",
        specs=_schema().tables["patients"],
        constraints=(
            ConstraintSpec("age-bounds", "bounds", ("age",), {"table": "patients", "low": 0.0, "high": 120.0}),
        ),
    )
    age = patients.measure("age", 0)
    bmi = patients.measure("bmi", 1)
    assert age.value_kind is ValueKind.BOUNDED
    assert bmi.value_kind is ValueKind.COMPUTABLE
    assert bmi.mean_vector()[0] == pytest.approx(81.0 / (1.78 * 1.78), rel=1e-6)

    labs = compile_arrow_table(_clinic_tables()["labs"], table_name="labs", specs=_schema().tables["labs"])
    future = labs.measure("glucose_future", 0)
    assert future.value_kind is ValueKind.FUTURE
    assert future.space.space_id == "labs.glucose"


def test_foreign_key_audit_detects_unmatched_parent() -> None:
    findings = evaluate_foreign_keys(_clinic_tables(), _schema().relations)
    enc = next(item for item in findings if item["relation_id"] == "enc-patient")
    lab = next(item for item in findings if item["relation_id"] == "lab-enc")
    assert enc["unmatched_keys"] == 1
    assert enc["preserved"] is False
    assert lab["preserved"] is True


def test_ontology_graph_schema_blocks_and_parallel_gain() -> None:
    graph = compile_ontology_graph(_clinic_tables(), schema=_schema())
    assert "table:labs" in graph.nodes
    assert "field:labs::glucose" in graph.nodes
    neighbors = {node.node_id for node in graph.neighbors("table:labs", predicate="has_field")}
    assert "field:labs::glucose" in neighbors
    facets = overlapping_facets(graph, "field:labs::glucose")
    assert "table:labs" in facets
    observed = graph.tables["labs"].measure("glucose", 0)
    gain = graph.parallel_information_gain("field:labs::glucose", observed)
    with pytest.raises(SpaceMismatchError):
        graph.parallel_information_gain(
            "field:labs::glucose",
            Measure.dirac(scalar_space("patients.age"), (40.0,)),
        )
    assert gain["n_schema_blocks"] >= 1.0
    assert gain["local_gain_bits"] > 0.0
    assert generalized_entropy_bits(graph.measures["field:labs::glucose"]) > 0.0
    assert gain["n_overlapping_fields"] >= 1.0
    assert "field:labs::sodium" in overlapping_facets(graph, "field:labs::glucose")
    arrow = graph.to_arrow()
    assert arrow["nodes"].num_rows == len(graph.nodes)
    assert arrow["edges"].num_rows == len(graph.edges)


def test_geometry_diagnostics_require_shared_space_or_morphism() -> None:
    left = Measure.gaussian(Space("a", "1", 2), (0.0, 0.0), (1.0, 1.0), seed=1)
    right = Measure.gaussian(Space("b", "1", 2), (0.0, 0.0), (1.0, 1.0), seed=2)
    with pytest.raises(SpaceMismatchError):
        sliced_wasserstein(left, right)
    source = Space("panel", "1", 2)
    target = Space("score", "1", 1, geometry="interval")
    morphism = TailFlowMorphism("tf", source, target, ("glucose", "sodium"))
    panel = Measure.empirical(source, [(5.4, 140.0), (6.1, 141.0), (11.8, 138.5), (5.9, 140.2)])
    scores = morphism.apply(panel)
    report = geometry_report(scores, scores)
    assert report["sliced_wasserstein"] == pytest.approx(0.0, abs=1e-9)
    drifted = Measure.empirical(target, [(0.1,), (0.2,), (0.0,), (0.3,)])
    assert sliced_wasserstein(scores, drifted) >= 0.0


def test_absent_bounded_column_uses_declared_prior() -> None:
    table = pa.table({"patient_id": ["P1", "P2"]})
    compiled = compile_arrow_table(
        table,
        table_name="patients",
        specs=(
            FieldSpec("patient_id", scalar_space("patients.patient_id", geometry="discrete")),
            FieldSpec("age", scalar_space("patients.age"), value_kind=ValueKind.BOUNDED, bounds=(0.0, 120.0)),
        ),
    )
    missing = compiled.measure("age", 0)
    assert missing.value_kind is ValueKind.MISSING
    assert missing.low == (0.0,)
    assert missing.high == (120.0,)
    assert float(missing.as_matrix().min()) >= 0.0


def test_vocabulary_constraint_uses_column_codes() -> None:
    table = pa.table({"grade": ["A", "B", "C"]})
    with pytest.raises(ValueError, match="zero remaining mass"):
        compile_arrow_table(
            table,
            table_name="items",
            specs=(FieldSpec("grade", scalar_space("items.grade", geometry="discrete"), vocabulary=("A", "B", "C")),),
            constraints=(ConstraintSpec("grade-vocab", "vocabulary", ("grade",), {"allowed": ("B", "C")}),),
        )
    kept = compile_arrow_table(
        pa.table({"grade": ["B", "C"]}),
        table_name="items",
        specs=(FieldSpec("grade", scalar_space("items.grade", geometry="discrete"), vocabulary=("A", "B", "C")),),
        constraints=(ConstraintSpec("grade-vocab", "vocabulary", ("grade",), {"allowed": ("B", "C")}),),
    )
    codes = [kept.measure("grade", i).mean_vector()[0] for i in range(2)]
    assert codes[0] == pytest.approx(1.0)
    assert codes[1] == pytest.approx(2.0)


def test_computable_identity_preserves_distribution_uncertainty() -> None:
    table = pa.table({"glucose": [5.4, 6.1, 7.2]})
    compiled = compile_arrow_table(
        table,
        table_name="labs",
        specs=(
            FieldSpec("glucose", scalar_space("labs.glucose"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "glucose_copy",
                scalar_space("labs.glucose_copy"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("glucose",),
            ),
        ),
    )
    source = compiled.measure("glucose", 0)
    derived = compiled.measure("glucose_copy", 0)
    assert source.value_kind is ValueKind.DISTRIBUTION
    assert derived.value_kind is ValueKind.COMPUTABLE
    assert generalized_entropy_bits(derived) > 0.0


def test_bounded_distribution_samples_stay_inside_support() -> None:
    compiled = compile_arrow_table(
        pa.table({"score": [0.0]}),
        table_name="labs",
        specs=(
            FieldSpec(
                "score",
                scalar_space("labs.score"),
                value_kind=ValueKind.DISTRIBUTION,
                bounds=(0.0, 100.0),
            ),
        ),
    )
    measure = compiled.measure("score", 0)
    draws = measure.sample(256, seed=3)
    assert float(draws.min()) >= 0.0
    assert float(draws.max()) <= 100.0
    assert float(measure.as_matrix().min()) >= 0.0
    # N(0, 5^2) conditioned on [0, 100] has expectation ≈ 3.989, not the sampling location 0.
    assert measure.mean_vector()[0] == pytest.approx(3.989423, abs=1e-5)
    exported = compiled.to_arrow()
    assert float(exported.column("score__mean")[0].as_py()) == pytest.approx(3.989423, abs=1e-5)


def test_unknown_vocabulary_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside the declared vocabulary"):
        compile_arrow_table(
            pa.table({"grade": ["C"]}),
            table_name="items",
            specs=(FieldSpec("grade", scalar_space("items.grade", geometry="discrete"), vocabulary=("A", "B")),),
        )


def test_repeated_source_field_reuses_draws() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [2.0, 2.0, 2.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "ratio",
                scalar_space("calc.ratio"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="ratio",
                source_fields=("x", "x"),
            ),
        ),
    )
    ratio = compiled.measure("ratio", 0)
    assert np.allclose(ratio.as_matrix(), 1.0)


def test_bounded_distribution_keeps_uncertainty() -> None:
    compiled = compile_arrow_table(
        pa.table({"score": [50.0]}),
        table_name="labs",
        specs=(
            FieldSpec(
                "score",
                scalar_space("labs.score"),
                value_kind=ValueKind.DISTRIBUTION,
                bounds=(0.0, 100.0),
            ),
        ),
    )
    measure = compiled.measure("score", 0)
    assert measure.value_kind is ValueKind.DISTRIBUTION
    assert measure.kind.value == "gaussian"
    assert generalized_entropy_bits(measure) > 0.0


def test_discrete_kl_uses_exact_categories() -> None:
    from event_jepa_cube.measure_diagnostics import kl_divergence_bits

    space = scalar_space("items.grade", geometry="discrete")
    left = Measure.empirical(space, [(0.0,), (1.0,), (63.0,)])
    right = Measure.empirical(space, [(0.0,), (2.0,), (63.0,)])
    assert math.isinf(kl_divergence_bits(left, right))


def test_information_gain_uses_shared_support() -> None:
    space = scalar_space("labs.score")
    prior = Measure.uniform(space, (0.0,), (100.0,), value_kind=ValueKind.MISSING)
    observed = Measure.uniform(space, (49.0,), (51.0,), value_kind=ValueKind.BOUNDED)
    graph = compile_ontology_graph({"labs": pa.table({"score": [50.0]})})
    graph.measures["field:labs::score"] = prior
    gain = graph.parallel_information_gain("field:labs::score", observed)
    assert gain["local_gain_bits"] > 1.0


def test_unchanged_prior_has_zero_parallel_gain() -> None:
    space = scalar_space("bits.shared", geometry="discrete")
    graph = compile_ontology_graph(
        {"bits": pa.table({"a": ["0", "1", "0", "1"], "b": ["0", "1", "0", "1"]})},
        schema=GeneralizedSchema(
            tables={
                "bits": (
                    FieldSpec("a", space, vocabulary=("0", "1")),
                    FieldSpec("b", space, vocabulary=("0", "1")),
                )
            }
        ),
    )
    prior = graph.measures["field:bits::a"]
    gain = graph.parallel_information_gain("field:bits::a", prior)
    assert gain["local_gain_bits"] == pytest.approx(0.0)
    assert gain["overlap_mi_bits"] == pytest.approx(1.0)
    assert gain["overlap_gain_bits"] == pytest.approx(0.0)
    assert gain["parallel_gain_bits"] == pytest.approx(0.0)


def test_pooled_categorical_prior_keeps_vocabulary_mass() -> None:
    vocab = tuple(f"L{i}" for i in range(32))
    graph = compile_ontology_graph(
        {"items": pa.table({"grade": [None]})},
        schema=GeneralizedSchema(
            tables={"items": (FieldSpec("grade", scalar_space("items.grade", geometry="discrete"), vocabulary=vocab),)}
        ),
    )
    cell = graph.tables["items"].measure("grade", 0)
    representative = graph.measures["field:items::grade"]
    observed = Measure.dirac(cell.space, (0.0,))
    gain = graph.parallel_information_gain("field:items::grade", observed)
    assert generalized_entropy_bits(cell) == pytest.approx(5.0)
    assert generalized_entropy_bits(representative) == pytest.approx(5.0)
    assert gain["local_gain_bits"] == pytest.approx(5.0)


def test_combining_missing_and_observed_categories_preserves_atomic_mass() -> None:
    from event_jepa_cube.measure_algebra import combine_measures
    from event_jepa_cube.measure_diagnostics import kl_divergence_bits, shannon_entropy_bits

    compiled = compile_arrow_table(
        pa.table({"grade": [None, "A", "B"]}),
        table_name="items",
        specs=(FieldSpec("grade", scalar_space("items.grade", geometry="discrete"), vocabulary=("A", "B")),),
    )
    missing, observed_a, observed_b = compiled.columns["grade"].measures
    pooled = combine_measures(missing, observed_a)
    assert missing.atom_weight == 1.0
    assert pooled.atom_weight == 1.0
    assert generalized_entropy_bits(pooled) == pytest.approx(shannon_entropy_bits([0.75, 0.25]))
    assert kl_divergence_bits(observed_b, pooled) == pytest.approx(2.0)


def test_independent_field_summaries_do_not_share_pooling_seeds() -> None:
    from event_jepa_cube.measure_diagnostics import mutual_information_bits

    space = scalar_space("labs.shared")
    graph = compile_ontology_graph(
        {"labs": pa.table({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})},
        schema=GeneralizedSchema(
            tables={
                "labs": (
                    FieldSpec("a", space, value_kind=ValueKind.DISTRIBUTION),
                    FieldSpec("b", space, value_kind=ValueKind.DISTRIBUTION),
                )
            }
        ),
    )
    left = graph.measures["field:labs::a"]
    right = graph.measures["field:labs::b"]
    assert left.particles != right.particles
    assert mutual_information_bits(left, right) < mutual_information_bits(left, left)


def test_independent_missing_categoricals_have_zero_overlap_mi() -> None:
    space = scalar_space("items.shared", geometry="discrete")
    graph = compile_ontology_graph(
        {"items": pa.table({"a": [None], "b": [None]})},
        schema=GeneralizedSchema(
            tables={
                "items": (
                    FieldSpec("a", space, vocabulary=("A", "B")),
                    FieldSpec("b", space, vocabulary=("A", "B")),
                )
            }
        ),
    )
    prior = graph.measures["field:items::a"]
    gain = graph.parallel_information_gain("field:items::a", prior)
    observed = Measure.dirac(prior.space, (0.0,))
    observed_gain = graph.parallel_information_gain("field:items::a", observed)
    assert gain["overlap_mi_bits"] == pytest.approx(0.0)
    assert observed_gain["overlap_gain_bits"] == pytest.approx(0.0)
    assert observed_gain["local_gain_bits"] == pytest.approx(1.0)
    assert observed_gain["parallel_gain_bits"] == pytest.approx(1.0)


def test_cross_table_categorical_summaries_have_zero_overlap_mi() -> None:
    space = scalar_space("shared.cat", geometry="discrete")
    graph = compile_ontology_graph(
        {
            "left": pa.table({"a": [None]}),
            "right": pa.table({"b": [None]}),
        },
        schema=GeneralizedSchema(
            tables={
                "left": (FieldSpec("a", space, vocabulary=("A", "B")),),
                "right": (FieldSpec("b", space, vocabulary=("A", "B")),),
            }
        ),
    )
    prior = graph.measures["field:left::a"]
    gain = graph.parallel_information_gain("field:left::a", prior)
    observed_gain = graph.parallel_information_gain("field:left::a", Measure.dirac(prior.space, (0.0,)))
    assert gain["overlap_mi_bits"] == pytest.approx(0.0)
    assert observed_gain["overlap_gain_bits"] == pytest.approx(0.0)
    assert observed_gain["parallel_gain_bits"] == pytest.approx(1.0)


def test_unchanged_mixed_categorical_prior_has_zero_parallel_gain() -> None:
    space = scalar_space("items.shared", geometry="discrete")
    graph = compile_ontology_graph(
        {"items": pa.table({"a": ["A", "B", None], "b": ["A", "B", "A"]})},
        schema=GeneralizedSchema(
            tables={
                "items": (
                    FieldSpec("a", space, vocabulary=("A", "B")),
                    FieldSpec("b", space, vocabulary=("A", "B")),
                )
            }
        ),
    )
    prior = graph.measures["field:items::a"]
    gain = graph.parallel_information_gain("field:items::a", prior)
    assert gain["local_gain_bits"] == pytest.approx(0.0)
    assert gain["overlap_gain_bits"] == pytest.approx(0.0)
    assert gain["parallel_gain_bits"] == pytest.approx(0.0)


def test_reencoded_prior_has_zero_parallel_gain() -> None:
    space = scalar_space("bits.shared", geometry="discrete")
    graph = compile_ontology_graph(
        {"bits": pa.table({"a": ["A", "B"], "b": ["A", "B"]})},
        schema=GeneralizedSchema(
            tables={
                "bits": (
                    FieldSpec("a", space, vocabulary=("A", "B")),
                    FieldSpec("b", space, vocabulary=("A", "B")),
                )
            }
        ),
    )
    prior = graph.measures["field:bits::a"]
    reencoded = Measure.empirical(prior.space, [(0.0,), (0.0,), (1.0,), (1.0,)], weights=(0.25, 0.25, 0.25, 0.25))
    gain = graph.parallel_information_gain("field:bits::a", reencoded)
    assert gain["local_gain_bits"] == pytest.approx(0.0)
    assert gain["overlap_mi_bits"] == pytest.approx(1.0)
    assert gain["overlap_gain_bits"] == pytest.approx(0.0)
    assert gain["parallel_gain_bits"] == pytest.approx(0.0)


def test_reordered_observations_change_overlap_with_unchanged_marginal() -> None:
    rows = ["0", "1", "0", "1"]
    graph = compile_ontology_graph({"bits": pa.table({"x": rows, "y": rows})})
    prior = graph.measures["field:bits::x"]
    observed = Measure.empirical(prior.space, [(0.0,), (0.0,), (1.0,), (1.0,)])

    gain = graph.parallel_information_gain("field:bits::x", observed)

    assert gain["local_gain_bits"] == pytest.approx(0.0)
    assert gain["overlap_mi_bits"] == pytest.approx(1.0)
    assert gain["overlap_gain_bits"] == pytest.approx(1.0)
    assert gain["parallel_gain_bits"] == pytest.approx(1.0)


def test_independent_missing_continuous_fields_have_zero_overlap_mi() -> None:
    space = scalar_space("labs.shared")
    graph = compile_ontology_graph(
        {"labs": pa.table({"a": [None, None], "b": [None, None]})},
        schema=GeneralizedSchema(
            tables={
                "labs": (
                    FieldSpec("a", space, bounds=(0.0, 1.0)),
                    FieldSpec("b", space, bounds=(0.0, 1.0)),
                )
            }
        ),
    )
    prior = graph.measures["field:labs::a"]
    gain = graph.parallel_information_gain("field:labs::a", prior)
    observed_gain = graph.parallel_information_gain("field:labs::a", Measure.dirac(prior.space, (0.25,)))
    assert gain["overlap_mi_bits"] == pytest.approx(0.0)
    assert observed_gain["overlap_gain_bits"] == pytest.approx(0.0)


def test_discrete_entropy_counts_all_categories() -> None:
    space = scalar_space("items.grade", geometry="discrete")
    particles = [(float(i),) for i in range(32)]
    measure = Measure.empirical(space, particles, value_kind=ValueKind.MISSING)
    assert generalized_entropy_bits(measure) == pytest.approx(5.0, abs=1e-9)


def test_empty_vocabulary_constraint_is_rejected() -> None:
    with pytest.raises(ValueError, match="no allowed labels"):
        compile_arrow_table(
            pa.table({"grade": ["A"]}),
            table_name="items",
            specs=(FieldSpec("grade", scalar_space("items.grade", geometry="discrete"), vocabulary=("A",)),),
            constraints=(ConstraintSpec("grade-b", "vocabulary", ("grade",), {"allowed": ("B",)}),),
        )


def test_dotted_table_and_column_names_do_not_collide() -> None:
    tables = {
        "public.patients": pa.table({"age": [40.0]}),
        "public": pa.table({"patients.age": [41.0]}),
    }
    graph = compile_ontology_graph(tables)
    assert "field:public.patients::age" in graph.nodes
    assert "field:public::patients.age" in graph.nodes


def test_explicit_vocabularies_are_part_of_space_identity() -> None:
    space = scalar_space("shared.cat", geometry="discrete")
    left = compile_arrow_table(
        pa.table({"x": ["A"]}),
        table_name="left",
        specs=(FieldSpec("x", space, vocabulary=("A", "B")),),
    )
    right = compile_arrow_table(
        pa.table({"x": ["B"]}),
        table_name="right",
        specs=(FieldSpec("x", space, vocabulary=("B", "A")),),
    )
    same = compile_arrow_table(
        pa.table({"x": ["A"]}),
        table_name="same",
        specs=(FieldSpec("x", space, vocabulary=("A", "B")),),
    )
    assert left.measure("x", 0).space.version != right.measure("x", 0).space.version
    with pytest.raises(SpaceMismatchError):
        left.measure("x", 0).space.require_compatible(right.measure("x", 0).space, context="explicit-vocab")
    left.measure("x", 0).space.require_compatible(same.measure("x", 0).space, context="shared-vocab")


def test_inferred_vocabularies_make_spaces_incompatible() -> None:
    left = compile_arrow_table(
        pa.table({"grade": ["A"]}),
        table_name="items",
        specs=(FieldSpec("grade", scalar_space("items.grade", geometry="discrete")),),
    )
    right = compile_arrow_table(
        pa.table({"grade": ["B"]}),
        table_name="items",
        specs=(FieldSpec("grade", scalar_space("items.grade", geometry="discrete")),),
    )
    assert left.measure("grade", 0).space.version != right.measure("grade", 0).space.version
    with pytest.raises(SpaceMismatchError):
        left.measure("grade", 0).space.require_compatible(right.measure("grade", 0).space, context="vocab")


def test_inferred_vocabularies_with_commas_do_not_collide() -> None:
    left = compile_arrow_table(pa.table({"grade": ["A", "B,C"]}), table_name="items")
    right = compile_arrow_table(pa.table({"grade": ["A,B", "C"]}), table_name="items")
    assert left.measure("grade", 0).space.version != right.measure("grade", 0).space.version
    with pytest.raises(SpaceMismatchError):
        left.measure("grade", 0).space.require_compatible(right.measure("grade", 0).space, context="comma-vocab")


def test_missing_discrete_entropy_respects_vocabulary_size() -> None:
    table = pa.table({"sex": [None, None]})
    compiled = compile_arrow_table(
        table,
        table_name="patients",
        specs=(FieldSpec("sex", scalar_space("patients.sex", geometry="discrete"), vocabulary=("F", "M")),),
    )
    entropy = generalized_entropy_bits(compiled.measure("sex", 0))
    assert entropy == pytest.approx(1.0, abs=0.15)


def test_missing_discrete_prior_stays_on_vocabulary() -> None:
    table = pa.table({"sex": ["F", None, "M"]})
    compiled = compile_arrow_table(
        table,
        table_name="patients",
        specs=(FieldSpec("sex", scalar_space("patients.sex", geometry="discrete"), vocabulary=("F", "M")),),
    )
    missing = compiled.measure("sex", 1)
    assert missing.value_kind is ValueKind.MISSING
    codes = set(float(x) for x in missing.as_matrix()[:, 0])
    assert codes <= {0.0, 1.0}


def test_computable_fields_follow_dependency_order() -> None:
    table = pa.table({"x": [3.0]})
    compiled = compile_arrow_table(
        table,
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x")),
            FieldSpec(
                "z",
                scalar_space("calc.z"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("y",),
            ),
            FieldSpec(
                "y",
                scalar_space("calc.y"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("x",),
            ),
        ),
    )
    assert compiled.measure("y", 0).mean_vector()[0] == pytest.approx(3.0)
    assert compiled.measure("z", 0).mean_vector()[0] == pytest.approx(3.0)
    assert compiled.measure("z", 0).value_kind is ValueKind.COMPUTABLE


def test_computable_fields_wait_for_later_future_fields() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [1.0, 2.0, 3.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x")),
            FieldSpec(
                "z",
                scalar_space("calc.z"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("forecast",),
            ),
            FieldSpec(
                "forecast",
                scalar_space("calc.x"),
                value_kind=ValueKind.FUTURE,
                predictor="x",
                source_fields=("x",),
            ),
        ),
    )
    forecast = compiled.measure("forecast", 0)
    derived = compiled.measure("z", 0)
    assert forecast.value_kind is ValueKind.FUTURE
    assert derived.value_kind is ValueKind.COMPUTABLE
    assert derived.mean_vector()[0] == pytest.approx(forecast.mean_vector()[0])


def test_predictor_only_future_fields_schedule_in_dependency_order() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [1.0, 2.0, 3.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x")),
            FieldSpec("forecast", scalar_space("calc.x"), value_kind=ValueKind.FUTURE, predictor="copy"),
            FieldSpec("copy", scalar_space("calc.x"), value_kind=ValueKind.FUTURE, predictor="x"),
        ),
    )
    assert "forecast" in compiled.columns
    assert compiled.measure("copy", 0).value_kind is ValueKind.FUTURE
    assert compiled.measure("forecast", 0).value_kind is ValueKind.FUTURE
    forecast_mean = compiled.measure("forecast", 0).mean_vector()[0]
    copy_mean = compiled.measure("copy", 0).mean_vector()[0]
    assert forecast_mean == pytest.approx(copy_mean)


def test_unscoped_constraint_edges_cover_every_matching_field() -> None:
    tables = {
        "patients": pa.table({"age": [40.0]}),
        "archived_patients": pa.table({"age": [50.0]}),
    }
    schema = GeneralizedSchema(
        tables={
            "patients": (FieldSpec("age", scalar_space("patients.age")),),
            "archived_patients": (FieldSpec("age", scalar_space("archived_patients.age")),),
        },
        constraints=(ConstraintSpec("age-bounds", "bounds", ("age",), {"low": 0.0, "high": 120.0}),),
    )
    graph = compile_ontology_graph(tables, schema=schema)
    constrained = {edge.target for edge in graph.edges if edge.predicate == "constrains"}
    assert "field:patients::age" in constrained
    assert "field:archived_patients::age" in constrained


def test_constraints_apply_before_computable_fields() -> None:
    table = pa.table({"weight_kg": [80.0], "height_m": [2.0]})
    compiled = compile_arrow_table(
        table,
        table_name="patients",
        specs=(
            FieldSpec("weight_kg", scalar_space("patients.weight_kg")),
            FieldSpec("height_m", scalar_space("patients.height_m")),
            FieldSpec(
                "bmi",
                scalar_space("patients.bmi"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="bmi",
                source_fields=("weight_kg", "height_m"),
            ),
        ),
        constraints=(ConstraintSpec("weight-cap", "bounds", ("weight_kg",), {"low": 0.0, "high": 80.0}),),
    )
    assert compiled.measure("weight_kg", 0).mean_vector()[0] == pytest.approx(80.0)
    assert compiled.measure("bmi", 0).mean_vector()[0] == pytest.approx(20.0)
    with pytest.raises(ValueError, match="empty"):
        compile_arrow_table(
            pa.table({"weight_kg": [100.0], "height_m": [2.0]}),
            table_name="patients",
            specs=(
                FieldSpec("weight_kg", scalar_space("patients.weight_kg")),
                FieldSpec("height_m", scalar_space("patients.height_m")),
                FieldSpec(
                    "bmi",
                    scalar_space("patients.bmi"),
                    value_kind=ValueKind.COMPUTABLE,
                    derivation="bmi",
                    source_fields=("weight_kg", "height_m"),
                ),
            ),
            constraints=(ConstraintSpec("weight-cap", "bounds", ("weight_kg",), {"low": 0.0, "high": 80.0}),),
        )


def test_derived_constraints_apply_before_dependents() -> None:
    with pytest.raises(ValueError, match="empty"):
        compile_arrow_table(
            pa.table({"x": [10.0]}),
            table_name="calc",
            specs=(
                FieldSpec("x", scalar_space("calc.x")),
                FieldSpec(
                    "y",
                    scalar_space("calc.y"),
                    value_kind=ValueKind.COMPUTABLE,
                    derivation="identity",
                    source_fields=("x",),
                ),
                FieldSpec(
                    "z",
                    scalar_space("calc.z"),
                    value_kind=ValueKind.COMPUTABLE,
                    derivation="identity",
                    source_fields=("y",),
                ),
            ),
            constraints=(ConstraintSpec("y-bounds", "bounds", ("y",), {"low": 0.0, "high": 1.0}),),
        )
    compiled = compile_arrow_table(
        pa.table({"x": [0.5]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x")),
            FieldSpec(
                "y",
                scalar_space("calc.y"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("x",),
            ),
            FieldSpec(
                "z",
                scalar_space("calc.z"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("y",),
            ),
        ),
        constraints=(ConstraintSpec("y-bounds", "bounds", ("y",), {"low": 0.0, "high": 1.0}),),
    )
    assert compiled.measure("y", 0).mean_vector()[0] == pytest.approx(0.5)
    assert compiled.measure("z", 0).mean_vector()[0] == pytest.approx(0.5)


def test_missing_computable_categorical_keeps_vocabulary_prior() -> None:
    space = scalar_space("items.grade", geometry="discrete")
    compiled = compile_arrow_table(
        pa.table({"x": [None]}),
        table_name="items",
        specs=(
            FieldSpec("x", space, vocabulary=("A", "B", "C")),
            FieldSpec(
                "y",
                space,
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("x",),
                vocabulary=("A", "B", "C"),
            ),
        ),
    )
    source = compiled.measure("x", 0)
    derived = compiled.measure("y", 0)
    assert derived.value_kind is ValueKind.MISSING
    assert derived.particles == source.particles
    assert derived.weights == source.weights
    assert generalized_entropy_bits(derived) == pytest.approx(generalized_entropy_bits(source))


def test_constrained_independent_sources_keep_separate_draws() -> None:
    table = pa.table({"x": [2.0], "y": [2.0]})
    compiled = compile_arrow_table(
        table,
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec("y", scalar_space("calc.y"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "ratio",
                scalar_space("calc.ratio"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="ratio",
                source_fields=("x", "y"),
            ),
        ),
        constraints=(
            ConstraintSpec("x-bounds", "bounds", ("x",), {"low": 0.0, "high": 10.0}),
            ConstraintSpec("y-bounds", "bounds", ("y",), {"low": 0.0, "high": 10.0}),
        ),
    )
    ratio = compiled.measure("ratio", 0)
    assert ratio.as_matrix().std() > 1e-6


def test_ratio_of_independent_distributions_is_not_identically_one() -> None:
    table = pa.table({"num": [2.0, 2.0, 2.0], "den": [2.0, 2.0, 2.0]})
    compiled = compile_arrow_table(
        table,
        table_name="labs",
        specs=(
            FieldSpec("num", scalar_space("labs.num"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec("den", scalar_space("labs.den"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "ratio",
                scalar_space("labs.ratio"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="ratio",
                source_fields=("num", "den"),
            ),
        ),
    )
    ratio = compiled.measure("ratio", 0)
    assert ratio.as_matrix().std() > 1e-6


def test_chained_identity_preserves_shared_uncertainty() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [2.0, 2.0, 2.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "y",
                scalar_space("calc.y"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("x",),
            ),
            FieldSpec(
                "z",
                scalar_space("calc.z"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="ratio",
                source_fields=("x", "y"),
            ),
        ),
    )
    assert np.allclose(compiled.measure("z", 0).as_matrix(), 1.0)


@pytest.mark.parametrize("explicit", [False, True], ids=["field-bounds", "constraint"])
def test_filtered_identity_keeps_shared_draws(explicit: bool) -> None:
    bounds = (2.0, 3.0)
    constraint = ConstraintSpec("y-bounds", "bounds", ("y",), {"low": bounds[0], "high": bounds[1]})
    space = scalar_space("calc.x")
    compiled = compile_arrow_table(
        pa.table({"x": [2.0, 2.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", space, ValueKind.DISTRIBUTION),
            FieldSpec("copy", space, ValueKind.COMPUTABLE, derivation="identity", source_fields=("x",)),
            FieldSpec(
                "y",
                space,
                ValueKind.COMPUTABLE,
                bounds=None if explicit else bounds,
                derivation="identity",
                source_fields=("x",),
            ),
            FieldSpec("z", space, ValueKind.COMPUTABLE, derivation="ratio", source_fields=("x", "y")),
            FieldSpec("sibling", space, ValueKind.COMPUTABLE, derivation="ratio", source_fields=("copy", "y")),
        ),
        constraints=(constraint,) if explicit else (),
    )
    for row in range(compiled.n_rows):
        original = compiled.measure("copy", row).as_matrix()
        survivors = original[(original[:, 0] >= bounds[0]) & (original[:, 0] <= bounds[1])]
        assert 1 < len(survivors) < len(original)
        np.testing.assert_array_equal(compiled.measure("y", row).as_matrix(), survivors)
        for name in ("z", "sibling"):
            np.testing.assert_array_equal(compiled.measure(name, row).as_matrix(), np.ones_like(survivors))


def test_filtered_draws_join_independent_sources_without_losing_pairing() -> None:
    space = scalar_space("calc.x")
    compiled = compile_arrow_table(
        pa.table({"x": [2.0], "a": [5.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", space, ValueKind.DISTRIBUTION),
            FieldSpec("a", space, ValueKind.DISTRIBUTION),
            FieldSpec("before", space, ValueKind.COMPUTABLE, derivation="identity", source_fields=("a",)),
            FieldSpec("y", space, ValueKind.COMPUTABLE, bounds=(2.0, 3.0), derivation="identity", source_fields=("x",)),
            FieldSpec("after", space, ValueKind.COMPUTABLE, derivation="identity", source_fields=("a",)),
            FieldSpec("total", space, ValueKind.COMPUTABLE, derivation="sum", source_fields=("x", "a")),
            FieldSpec("bounded", space, ValueKind.COMPUTABLE, derivation="sum", source_fields=("y", "a")),
            FieldSpec("ratio", space, ValueKind.COMPUTABLE, derivation="ratio", source_fields=("total", "bounded")),
        ),
        constraints=(ConstraintSpec("total-bounds", "bounds", ("bounded",), {"low": 7.0, "high": 8.0}),),
    )
    np.testing.assert_array_equal(compiled.measure("before", 0).as_matrix(), compiled.measure("after", 0).as_matrix())
    total = compiled.measure("total", 0).as_matrix()
    survivors = total[(total[:, 0] >= 7.0) & (total[:, 0] <= 8.0)]
    assert 1 < len(survivors) < len(total)
    np.testing.assert_array_equal(compiled.measure("bounded", 0).as_matrix(), survivors)
    np.testing.assert_array_equal(compiled.measure("ratio", 0).as_matrix(), np.ones_like(survivors))


def test_computable_fields_can_combine_forecast_and_source() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [1.0, 2.0, 3.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "forecast",
                scalar_space("calc.x"),
                value_kind=ValueKind.FUTURE,
                predictor="x",
                source_fields=("x",),
            ),
            FieldSpec(
                "z",
                scalar_space("calc.z"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="sum",
                source_fields=("x", "forecast"),
            ),
        ),
    )
    combined = compiled.measure("z", 0)
    assert combined.value_kind is ValueKind.COMPUTABLE
    assert combined.as_matrix().shape[0] == 16
    assert np.all(np.isfinite(combined.as_matrix()))


def test_anagram_source_fields_keep_independent_draws() -> None:
    compiled = compile_arrow_table(
        pa.table({"ab": [2.0, 2.0, 2.0], "ba": [2.0, 2.0, 2.0]}),
        table_name="labs",
        specs=(
            FieldSpec("ab", scalar_space("labs.ab"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec("ba", scalar_space("labs.ba"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "ratio",
                scalar_space("labs.ratio"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="ratio",
                source_fields=("ab", "ba"),
            ),
        ),
    )
    ratio = compiled.measure("ratio", 0)
    assert ratio.as_matrix().std() > 1e-6


def test_computable_fieldspec_bounds_are_enforced() -> None:
    with pytest.raises(ValueError, match="empty"):
        compile_arrow_table(
            pa.table({"x": [10.0]}),
            table_name="calc",
            specs=(
                FieldSpec("x", scalar_space("calc.x")),
                FieldSpec(
                    "y",
                    scalar_space("calc.y"),
                    value_kind=ValueKind.COMPUTABLE,
                    derivation="identity",
                    source_fields=("x",),
                    bounds=(0.0, 1.0),
                ),
            ),
        )
    compiled = compile_arrow_table(
        pa.table({"x": [0.25]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x")),
            FieldSpec(
                "y",
                scalar_space("calc.y"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("x",),
                bounds=(0.0, 1.0),
            ),
        ),
    )
    y = compiled.measure("y", 0)
    assert y.value_kind is ValueKind.COMPUTABLE
    assert y.mean_vector()[0] == pytest.approx(0.25)
    assert float(y.as_matrix().max()) <= 1.0
    assert y.low == (0.0,)
    assert y.high == (1.0,)


def test_computable_categorical_results_stay_on_vocabulary() -> None:
    space = scalar_space("items.grade", geometry="discrete")
    compiled = compile_arrow_table(
        pa.table({"x": ["B"]}),
        table_name="items",
        specs=(
            FieldSpec("x", space, vocabulary=("A", "B")),
            FieldSpec(
                "y",
                space,
                value_kind=ValueKind.COMPUTABLE,
                derivation="sum",
                source_fields=("x", "x"),
                vocabulary=("A", "B"),
            ),
        ),
    )
    result = compiled.measure("y", 0)
    assert result.value_kind is ValueKind.COMPUTABLE
    assert result.space.compatible_with(compiled.measure("x", 0).space)
    assert np.all(np.isin(result.as_matrix()[:, 0], (0.0, 1.0)))


def test_future_fields_keep_declared_space_versions() -> None:
    with pytest.raises(SpaceMismatchError):
        compile_arrow_table(
            pa.table({"x": [1.0, 2.0, 3.0]}),
            table_name="series",
            specs=(
                FieldSpec("x", Space("series", "1", 1)),
                FieldSpec(
                    "x_future",
                    Space("series", "2", 1),
                    value_kind=ValueKind.FUTURE,
                    predictor="x",
                    source_fields=("x",),
                ),
            ),
        )


def test_discrete_future_predictions_stay_on_vocabulary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JCUBE_REQUIRE_NATIVE", raising=False)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("JCube learning kernel unavailable")

    monkeypatch.setattr("event_jepa_cube.native_learning.predict_sequence", _boom)
    space = scalar_space("items.grade", geometry="discrete")
    compiled = compile_arrow_table(
        pa.table({"grade": ["A", "B"]}),
        table_name="items",
        specs=(
            FieldSpec("grade", space, vocabulary=("A", "B")),
            FieldSpec(
                "grade_future",
                space,
                value_kind=ValueKind.FUTURE,
                predictor="grade",
                source_fields=("grade",),
                vocabulary=("A", "B"),
            ),
        ),
    )
    future = compiled.measure("grade_future", 0)
    codes = future.as_matrix()[:, 0]
    assert future.value_kind is ValueKind.FUTURE
    assert future.space.compatible_with(compiled.measure("grade", 0).space)
    assert np.all(np.isin(codes, (0.0, 1.0)))


def test_future_fieldspec_bounds_are_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JCUBE_REQUIRE_NATIVE", raising=False)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("JCube learning kernel unavailable")

    monkeypatch.setattr("event_jepa_cube.native_learning.predict_sequence", _boom)
    compiled = compile_arrow_table(
        pa.table({"x": [0.2, 0.4]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x")),
            FieldSpec(
                "forecast",
                scalar_space("calc.x"),
                value_kind=ValueKind.FUTURE,
                predictor="x",
                source_fields=("x",),
                bounds=(0.0, 1.0),
            ),
        ),
    )
    future = compiled.measure("forecast", 0)
    assert future.value_kind is ValueKind.FUTURE
    assert float(future.as_matrix().min()) >= 0.0
    assert float(future.as_matrix().max()) <= 1.0
    assert future.low == (0.0,)
    assert future.high == (1.0,)


def test_constraint_table_scope_is_exact() -> None:
    tables = {
        "patients": pa.table({"age": [150.0]}),
        "archived_patients": pa.table({"age": [150.0]}),
    }
    schema = GeneralizedSchema(
        tables={
            "patients": (FieldSpec("age", scalar_space("patients.age")),),
            "archived_patients": (FieldSpec("age", scalar_space("archived_patients.age")),),
        },
        constraints=(
            ConstraintSpec(
                "archive-age", "bounds", ("age",), {"table": "archived_patients", "low": 0.0, "high": 120.0}
            ),
        ),
    )
    with pytest.raises(ValueError, match="empty"):
        compile_ontology_graph(tables, schema=schema)
    patients_only = compile_ontology_graph(
        {"patients": tables["patients"]},
        schema=GeneralizedSchema(tables={"patients": schema.tables["patients"]}),
    )
    assert patients_only.tables["patients"].measure("age", 0).mean_vector()[0] == pytest.approx(150.0)


def test_example_script_runs(capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "ontology_measure_algebra.py"
    spec = importlib.util.spec_from_file_location("ontology_measure_algebra", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
    captured = capsys.readouterr()
    assert "missing_glucose_kind" in captured.out
    assert "tailflow_receipt" in captured.out


def test_out_of_bounds_observation_is_preserved_and_flagged() -> None:
    compiled = compile_arrow_table(
        pa.table({"age": [150.0]}),
        table_name="patients",
        specs=(FieldSpec("age", scalar_space("patients.age"), value_kind=ValueKind.BOUNDED, bounds=(0.0, 120.0)),),
    )
    measure = compiled.measure("age", 0)
    assert measure.kind.value == "dirac"
    assert measure.mean_vector()[0] == pytest.approx(150.0)
    assert measure.params["bounds_violation"] is True


def test_cross_space_siblings_compute_row_aligned_overlap_mi() -> None:
    graph = compile_ontology_graph(
        {"bits": pa.table({"a": ["0", "1", "0", "1"], "b": ["0", "1", "0", "1"]})},
        schema=GeneralizedSchema(
            tables={
                "bits": (
                    FieldSpec("a", scalar_space("bits.a", geometry="discrete"), vocabulary=("0", "1")),
                    FieldSpec("b", scalar_space("bits.b", geometry="discrete"), vocabulary=("0", "1")),
                )
            }
        ),
    )
    prior = graph.measures["field:bits::a"]
    gain = graph.parallel_information_gain("field:bits::a", prior)
    assert gain["overlap_mi_bits"] == pytest.approx(1.0)
    observed = Measure.dirac(prior.space, (0.0,))
    observed_gain = graph.parallel_information_gain("field:bits::a", observed)
    assert observed_gain["overlap_gain_bits"] == pytest.approx(0.0)


def test_constrained_identity_lineage_keeps_ratio_one() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [2.0]}),
        table_name="calc",
        specs=(
            FieldSpec("x", scalar_space("calc.x"), value_kind=ValueKind.DISTRIBUTION),
            FieldSpec(
                "y",
                scalar_space("calc.y"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="identity",
                source_fields=("x",),
            ),
            FieldSpec(
                "z",
                scalar_space("calc.z"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="ratio",
                source_fields=("x", "y"),
            ),
        ),
        constraints=(ConstraintSpec("x-bounds", "bounds", ("x",), {"low": 0.0, "high": 10.0}),),
    )
    ratio = compiled.measure("z", 0).as_matrix()[:, 0]
    assert np.allclose(ratio, 1.0)


def test_unresolved_derived_fields_apply_table_constraints() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [1.0, 2.0]}),
        table_name="t",
        specs=(
            FieldSpec("x", scalar_space("t.x")),
            FieldSpec(
                "z",
                scalar_space("t.z"),
                value_kind=ValueKind.COMPUTABLE,
                derivation="sum",
                source_fields=("missing_src",),
            ),
        ),
        constraints=(ConstraintSpec("z-bounds", "bounds", ("z",), {"low": 0.0, "high": 1.0}),),
    )
    missing = compiled.measure("z", 0)
    assert missing.low == (0.0,)
    assert missing.high == (1.0,)


def test_unresolved_derived_fields_keep_declared_bounds() -> None:
    compiled = compile_arrow_table(
        pa.table({"x": [1.0, 2.0]}),
        table_name="t",
        specs=(
            FieldSpec("x", scalar_space("t.x")),
            FieldSpec(
                "z",
                scalar_space("t.z"),
                value_kind=ValueKind.COMPUTABLE,
                bounds=(10.0, 20.0),
                derivation="sum",
                source_fields=("missing_src",),
            ),
        ),
    )
    missing = compiled.measure("z", 0)
    assert missing.low == (10.0,)
    assert missing.high == (20.0,)
    assert missing.mean_vector()[0] == pytest.approx(15.0)


def test_cross_geometry_overlap_mi_is_symmetric() -> None:
    graph = compile_ontology_graph(
        {"t": pa.table({"cat": ["A", "B"], "num": [0.1, 0.2]})},
        schema=GeneralizedSchema(
            tables={
                "t": (
                    FieldSpec("cat", scalar_space("t.cat", geometry="discrete"), vocabulary=("A", "B")),
                    FieldSpec("num", scalar_space("t.num")),
                )
            }
        ),
    )
    cat_mi = graph.parallel_information_gain("field:t::cat", graph.measures["field:t::cat"])["overlap_mi_bits"]
    num_mi = graph.parallel_information_gain("field:t::num", graph.measures["field:t::num"])["overlap_mi_bits"]
    assert cat_mi == pytest.approx(num_mi)
    assert cat_mi == pytest.approx(1.0)


def test_future_field_is_causal_zero_lookahead() -> None:
    specs = (
        FieldSpec("x", scalar_space("s.x")),
        FieldSpec("x_future", scalar_space("s.x"), value_kind=ValueKind.FUTURE, predictor="x", source_fields=("x",)),
    )
    t1 = compile_arrow_table(pa.table({"x": [1.0, 2.0, 3.0]}), table_name="s", specs=specs)
    t2 = compile_arrow_table(pa.table({"x": [1.0, 2.0, 999.0]}), table_name="s", specs=specs)
    # INV-007: modifying future row 2 must never change rows 0 or 1.
    for row in (0, 1):
        np.testing.assert_array_equal(t1.measure("x_future", row).as_matrix(), t2.measure("x_future", row).as_matrix())
    assert t1.measure("x_future", 2).mean_vector()[0] != t2.measure("x_future", 2).mean_vector()[0]


def test_bounds_constraint_preserves_computable_and_future_value_kind() -> None:
    tbl = pa.table({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    specs = (
        FieldSpec("a", scalar_space("t.a")),
        FieldSpec("b", scalar_space("t.b")),
        FieldSpec(
            "s",
            scalar_space("t.s"),
            value_kind=ValueKind.COMPUTABLE,
            derivation="sum",
            source_fields=("a", "b"),
        ),
        FieldSpec(
            "a_future",
            scalar_space("t.a"),
            value_kind=ValueKind.FUTURE,
            predictor="a",
            source_fields=("a",),
        ),
    )
    constraints = (
        ConstraintSpec("s-bounds", "bounds", ("s",), {"table": "t", "low": 0.0, "high": 20.0}),
        ConstraintSpec("f-bounds", "bounds", ("a_future",), {"table": "t", "low": 0.0, "high": 20.0}),
    )
    compiled = compile_arrow_table(tbl, table_name="t", specs=specs, constraints=constraints)
    assert compiled.measure("s", 0).value_kind is ValueKind.COMPUTABLE
    assert compiled.measure("a_future", 0).value_kind is ValueKind.FUTURE


def test_schema_blocks_do_not_falsely_overlap_across_tables_via_value_kind() -> None:
    graph = compile_ontology_graph(_clinic_tables(), schema=_schema())
    facets = overlapping_facets(graph, "field:labs::glucose")
    assert "field:labs::sodium" in facets
    assert "field:patients::age" not in facets
    observed = graph.tables["labs"].measure("glucose", 0)
    gain = graph.parallel_information_gain("field:labs::glucose", observed)
    # Only labs siblings (4 other columns) overlap with labs::glucose.
    assert gain["n_overlapping_fields"] == 4.0


def test_entropy_on_support_mixed_and_narrow_prior_information_gain() -> None:
    from event_jepa_cube.measure_algebra import combine_measures
    from event_jepa_cube.measure_diagnostics import entropy_on_support
    from event_jepa_cube.ontology_measure import OntologyGraph, OntologyNode

    s1 = Space("s1", "1", 1, geometry="interval")
    cmix = combine_measures(Measure.gaussian(s1, (0.0,), (1.0,)), Measure.gaussian(s1, (2.0,), (1.0,)))
    mixed = combine_measures(Measure.dirac(s1, (100.0,)), cmix)
    h = entropy_on_support(mixed, np.array([-5.0]), np.array([105.0]), bins=16)
    assert 0.0 <= h <= math.log2(16)

    graph = OntologyGraph()
    graph.add_node(OntologyNode("field:t::x", "field", "x"))
    graph.measures["field:t::x"] = Measure.uniform(s1, (0.0,), (0.5,))
    gain = graph.parallel_information_gain("field:t::x", Measure.dirac(s1, (0.25,)))
    assert gain["local_gain_bits"] > 1.0


def test_zero_row_table_and_empty_graph_arrow_schemas() -> None:
    from event_jepa_cube.ontology_measure import OntologyGraph

    empty = pa.table({"x": pa.array([], type=pa.float64())})
    nonempty = pa.table({"x": pa.array([1.0], type=pa.float64())})
    gt_empty = compile_arrow_table(empty, table_name="t")
    gt_nonempty = compile_arrow_table(nonempty, table_name="t")
    assert gt_empty.to_arrow().column_names == gt_nonempty.to_arrow().column_names
    assert pa.concat_tables([gt_empty.to_arrow(), gt_nonempty.to_arrow()]).num_rows == 1

    graph = compile_ontology_graph({"t": empty})
    assert "field:t::x" in graph.measures
    gain = graph.parallel_information_gain("field:t::x", Measure.dirac(graph.measures["field:t::x"].space, (0.0,)))
    assert gain["local_gain_bits"] > 0.0

    empty_graph_arrow = OntologyGraph().to_arrow()
    full_graph_arrow = graph.to_arrow()
    assert empty_graph_arrow["nodes"].column_names == full_graph_arrow["nodes"].column_names
    assert empty_graph_arrow["edges"].column_names == full_graph_arrow["edges"].column_names


def test_non_finite_arrow_numeric_values_rejected() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            compile_arrow_table(pa.table({"x": [1.0, bad]}), table_name="t")
