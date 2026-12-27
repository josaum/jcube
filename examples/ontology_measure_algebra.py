#!/usr/bin/env python3
"""Typed measure / ontology algebra quickstart on a multi-table clinic schema.

Demonstrates:
- Arrow tables compiled into Dirac, missing, bounded, future, and computable measures
- TailFlow and JEPA morphisms as first-class typed maps
- Ontology graph compilation, Holland schema blocks, and information diagnostics

Usage:
    python examples/ontology_measure_algebra.py
"""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa

import event_jepa_cube as jc

TBOX = """
@prefix clinic: <https://jcube.dev/ontologies/clinic#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

clinic:Patient a rdfs:Class .
clinic:Encounter a rdfs:Class .
clinic:Lab a rdfs:Class .

clinic:sex a rdfs:Property ;
    rdfs:domain clinic:Patient ;
    rdfs:range xsd:string ;
    clinic:allowedValue "F", "M" .

clinic:age a rdfs:Property ;
    rdfs:domain clinic:Patient ;
    rdfs:range xsd:decimal .

clinic:glucose a rdfs:Property ;
    rdfs:domain clinic:Lab ;
    rdfs:range xsd:decimal .
"""


def build_tables() -> dict[str, pa.Table]:
    rng = np.random.default_rng(42)
    patients = pa.table(
        {
            "patient_id": ["P1", "P2", "P3", "P4"],
            "sex": ["F", "M", "F", "M"],
            "age": [34.0, 51.0, 29.0, 67.0],
            "weight_kg": [62.0, 81.0, 55.0, 90.0],
            "height_m": [1.64, 1.78, 1.70, 1.75],
        }
    )
    encounters = pa.table(
        {
            "encounter_id": ["E1", "E2", "E3", "E4", "E5"],
            "patient_id": ["P1", "P2", "P3", "P4", "P1"],
            "los_days": [2.0, 5.0, 1.0, 8.0, 3.0],
        }
    )
    glucose = [5.4, None, 6.1, 11.8, 5.9, None, 7.2, 6.4]
    labs = pa.table(
        {
            "lab_id": [f"L{i}" for i in range(8)],
            "encounter_id": ["E1", "E1", "E2", "E2", "E3", "E4", "E5", "E5"],
            "glucose": glucose,
            "sodium": rng.normal(140.0, 2.0, size=8).tolist(),
        }
    )
    return {"patients": patients, "encounters": encounters, "labs": labs}


def main() -> None:
    tables = build_tables()
    age = jc.scalar_space("patients.age")
    sex = jc.scalar_space("patients.sex", geometry="discrete")
    weight = jc.scalar_space("patients.weight_kg")
    height = jc.scalar_space("patients.height_m")
    bmi = jc.scalar_space("patients.bmi")
    glucose = jc.scalar_space("labs.glucose")
    sodium = jc.scalar_space("labs.sodium")
    los = jc.scalar_space("encounters.los_days")

    schema = jc.GeneralizedSchema(
        tables={
            "patients": (
                jc.FieldSpec("patient_id", jc.scalar_space("patients.patient_id", geometry="discrete")),
                jc.FieldSpec("sex", sex, vocabulary=("F", "M")),
                jc.FieldSpec("age", age, value_kind=jc.ValueKind.BOUNDED, bounds=(0.0, 120.0)),
                jc.FieldSpec("weight_kg", weight),
                jc.FieldSpec("height_m", height),
                jc.FieldSpec(
                    "bmi",
                    bmi,
                    value_kind=jc.ValueKind.COMPUTABLE,
                    derivation="bmi",
                    source_fields=("weight_kg", "height_m"),
                ),
            ),
            "encounters": (
                jc.FieldSpec("encounter_id", jc.scalar_space("encounters.encounter_id", geometry="discrete")),
                jc.FieldSpec("patient_id", jc.scalar_space("encounters.patient_id", geometry="discrete")),
                jc.FieldSpec("los_days", los, value_kind=jc.ValueKind.BOUNDED, bounds=(0.0, 60.0)),
            ),
            "labs": (
                jc.FieldSpec("lab_id", jc.scalar_space("labs.lab_id", geometry="discrete")),
                jc.FieldSpec("encounter_id", jc.scalar_space("labs.encounter_id", geometry="discrete")),
                jc.FieldSpec("glucose", glucose),
                jc.FieldSpec("sodium", sodium),
                jc.FieldSpec(
                    "glucose_future",
                    glucose,
                    value_kind=jc.ValueKind.FUTURE,
                    predictor="glucose",
                    source_fields=("glucose",),
                ),
            ),
        },
        constraints=(
            jc.ConstraintSpec("age-bounds", "bounds", ("age",), {"table": "patients", "low": 0.0, "high": 120.0}),
            jc.ConstraintSpec("sex-vocab", "vocabulary", ("sex",), {"table": "patients", "allowed": ("F", "M")}),
            jc.ConstraintSpec("glucose-bounds", "bounds", ("glucose",), {"table": "labs", "low": 2.0, "high": 30.0}),
        ),
        relations=(
            jc.RelationSpec("enc-patient", "encounters", ("patient_id",), "patients", ("patient_id",)),
            jc.RelationSpec("lab-enc", "labs", ("encounter_id",), "encounters", ("encounter_id",)),
        ),
    )

    feature_space = jc.Space("labs.panel", "1", 2, geometry="euclidean", metric="l2", provenance="glucose+sodium")
    score_space = jc.Space("labs.tailflow", "1", 1, geometry="interval", metric="l2", provenance="tailflow-score")
    tailflow = jc.TailFlowMorphism(
        morphism_id="labs.tailflow",
        source=feature_space,
        target=score_space,
        feature_names=("glucose", "sodium"),
    )
    jepa = jc.JEPAPredictMorphism(morphism_id="labs.glucose.jepa", source=glucose, target=glucose)

    graph = jc.compile_ontology_graph(tables, schema=schema, tbox=TBOX, morphisms=(tailflow, jepa))

    labs = graph.tables["labs"]
    patients = graph.tables["patients"]
    missing = labs.measure("glucose", 1)
    observed = labs.measure("glucose", 0)
    future = labs.measure("glucose_future", 0)
    computable = patients.measure("bmi", 0)

    filled = []
    for i in range(labs.n_rows):
        g = labs.measure("glucose", i).mean_vector()[0]
        s = labs.measure("sodium", i).mean_vector()[0]
        filled.append((float(g), float(s)))
    panel = jc.Measure.empirical(feature_space, filled)
    scores, receipt = graph.execute("labs.tailflow", panel)
    future_push, jepa_receipt = graph.execute(
        "labs.glucose.jepa",
        jc.Measure.empirical(glucose, [(labs.measure("glucose", i).mean_vector()[0],) for i in range(labs.n_rows)]),
    )

    gain = graph.parallel_information_gain("field:labs::glucose", observed)
    report = jc.geometry_report(observed, missing)
    blocks = graph.schema_blocks()

    payload = {
        "n_nodes": len(graph.nodes),
        "n_edges": len(graph.edges),
        "n_schema_blocks": len(blocks),
        "missing_glucose_kind": missing.value_kind.value,
        "missing_entropy_bits": jc.generalized_entropy_bits(missing),
        "observed_entropy_bits": jc.generalized_entropy_bits(observed),
        "future_kind": future.value_kind.value,
        "bmi": float(computable.mean_vector()[0]),
        "bmi_kind": computable.value_kind.value,
        "tailflow_receipt": receipt,
        "jepa_receipt": jepa_receipt,
        "tailflow_score_mean": float(scores.mean_vector()[0]),
        "future_glucose_mean": float(future_push.mean_vector()[0]),
        "parallel_gain": gain,
        "observed_vs_missing": report,
        "fk_audit": graph.nodes["audit:foreign_keys"].payload,
        "arrow_tables": {name: tbl.num_rows for name, tbl in graph.to_arrow().items()},
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
