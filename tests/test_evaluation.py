"""Tests for leakage-aware probes, causal graph truncation, and shared graph storage."""

import math
import uuid
from pathlib import Path

import pyarrow as pa
import pytest

from event_jepa_cube.evaluation import (
    SharedGraphStore,
    chronological_entity_split,
    temporal_probe_split,
    truncate_graph_at_cutoffs,
    truncate_sequence_at_time,
)
from event_jepa_cube.sequence import EventSequence


def _sequence(offset: int = 0) -> EventSequence:
    return EventSequence(
        embeddings=[[float(offset + 1), 0.0], [float(offset + 2), 0.0], [999.0, 999.0]],
        timestamps=[1.0 + offset, 2.0 + offset, 3.0 + offset],
    )


def test_truncation_removes_outcome_and_future_events():
    truncated = truncate_sequence_at_time(_sequence(), cutoff=2.5)

    assert truncated.timestamps == [1.0, 2.0]
    assert truncated.embeddings == [[1.0, 0.0], [2.0, 0.0]]
    assert 999.0 not in truncated.embeddings


def test_temporal_probe_split_is_chronological_and_leakage_free():
    records = [(_sequence(2), "later", 4.5), (_sequence(0), "earlier", 2.5), (_sequence(1), "middle", 3.5)]

    train, test = temporal_probe_split(records, train_fraction=0.5)

    assert [label for _, label in train] == ["earlier"]
    assert [label for _, label in test] == ["middle", "later"]
    for sequence, _ in train + test:
        assert 999.0 not in sequence.embeddings
    assert max(sequence.timestamps[-1] for sequence, _ in train) < min(sequence.timestamps[-1] for sequence, _ in test)


def test_temporal_probe_split_validates_inputs():
    with pytest.raises(ValueError, match="At least two"):
        temporal_probe_split([])
    with pytest.raises(ValueError, match="train_fraction"):
        temporal_probe_split([(_sequence(), 1, 2.0), (_sequence(), 2, 3.0)], train_fraction=1.0)


def test_chronological_entity_split_orders_respects_ties_and_validates():
    train_ids, test_ids, split_ts = chronological_entity_split(
        ["e4", "e1", "e3", "e2", "e5"],
        [40.0, 10.0, 20.0, 20.0, 50.0],
        train_fraction=0.6,
    )
    assert train_ids == ["e1", "e2", "e3"]
    assert test_ids == ["e4", "e5"]
    assert split_ts == 40.0

    # Tied boundary timestamps stay together on the test side when an earlier clean split exists
    tr2, te2, ts2 = chronological_entity_split(["a", "b", "c", "d"], [1.0, 2.0, 2.0, 3.0], train_fraction=0.5)
    assert tr2 == ["a"]
    assert te2 == ["b", "c", "d"]
    assert ts2 == 2.0

    with pytest.raises(ValueError, match="Duplicate entity_id"):
        chronological_entity_split(["a", "a"], [1.0, 2.0])
    with pytest.raises(ValueError, match="Non-finite timestamp"):
        chronological_entity_split(["a", "b"], [1.0, float("nan")])
    with pytest.raises(ValueError, match="Length mismatch"):
        chronological_entity_split(["a", "b"], [1.0])


def test_truncate_graph_at_cutoffs_blocks_direct_sibling_predicate_and_nonfinite_leaks():
    edges = pa.table(
        {
            "subject_id": [
                "adm1",  # kept: <= cutoff 100
                "adm1",  # dropped: > cutoff 100
                "adm1",  # dropped: excluded discharge predicate even at t <= 100
                "dev9",  # dropped via scope_col=adm1: 2-hop sibling leak at t=150 > 100
                "adm1",  # dropped: dual-tracked min(100, 200) = 100 < 120
                "adm2",  # kept: <= cutoff 200
                "adm2",  # dropped: NaN timestamp
                "hosp1",  # kept: untracked background edge within max_global_time
                "hosp1",  # dropped: exceeds max_global_time=250
            ],
            "predicate": [
                "ADMISSION_T0_PACIENTE",
                "HAS_EVOLUCAO",
                "HAS_FINAL_MONITORAMENTO_VIA_agg_tb_capta_internacao_cain",
                "HAS_PACIENTE_VIA_dispositivos",
                "LINKS_TO",
                "ADMISSION_T0_PACIENTE",
                "HAS_EXAME",
                "HOSPITAL_REGION",
                "HOSPITAL_FUTURE_EVENT",
            ],
            "object_id": [
                "pac1",
                "evo1",
                "final_5",
                "pac1",
                "adm2",
                "pac2",
                "ex1",
                "reg1",
                "reg2",
            ],
            "t_epoch": [100.0, 101.0, 100.0, 150.0, 120.0, 190.0, math.nan, 50.0, 300.0],
            "scope_id": ["adm1", "adm1", "adm1", "adm1", "adm1", "adm2", "adm2", None, None],
        }
    )

    cutoffs = {"adm1": 100.0, "adm2": 200.0}
    out = truncate_graph_at_cutoffs(
        edges,
        cutoffs,
        scope_col="scope_id",
        excluded_predicates={"HAS_FINAL_MONITORAMENTO_VIA_agg_tb_capta_internacao_cain"},
        max_global_time=250.0,
        inclusive=True,
    )
    assert out.to_pylist() == [
        {
            "subject_id": "adm1",
            "predicate": "ADMISSION_T0_PACIENTE",
            "object_id": "pac1",
            "t_epoch": 100.0,
            "scope_id": "adm1",
        },
        {
            "subject_id": "adm2",
            "predicate": "ADMISSION_T0_PACIENTE",
            "object_id": "pac2",
            "t_epoch": 190.0,
            "scope_id": "adm2",
        },
        {
            "subject_id": "hosp1",
            "predicate": "HOSPITAL_REGION",
            "object_id": "reg1",
            "t_epoch": 50.0,
            "scope_id": None,
        },
    ]

    # Exclusive cutoff rejects t == 100.0
    out_strict = truncate_graph_at_cutoffs(
        edges,
        cutoffs,
        scope_col="scope_id",
        excluded_predicates={"HAS_FINAL_MONITORAMENTO_VIA_agg_tb_capta_internacao_cain"},
        max_global_time=250.0,
        inclusive=False,
    )
    assert [r["subject_id"] for r in out_strict.to_pylist()] == ["adm2", "hosp1"]

    with pytest.raises(ValueError, match="Non-finite cutoff"):
        truncate_graph_at_cutoffs(edges, {"adm1": float("inf")})
    with pytest.raises(ValueError, match="Missing required edge columns"):
        truncate_graph_at_cutoffs(edges.drop(["t_epoch"]), cutoffs)


def test_shared_graph_store_attach_and_mutate():
    name = f"test-{uuid.uuid4().hex}"
    owner = SharedGraphStore(name, (2, 3), create=True)
    owner.edges[:] = [[1, 2, 3], [4, 5, 6]]
    owner.edges.flush()

    worker = SharedGraphStore(name, (2, 3))
    assert worker.edges.tolist() == [[1, 2, 3], [4, 5, 6]]
    worker.edges[0, 0] = 42
    worker.edges.flush()
    assert owner.edges[0, 0] == 42

    worker.close()
    assert worker.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        _ = worker.to_numpy()

    owner.unlink()
    with pytest.raises(FileNotFoundError):
        SharedGraphStore(name, (2, 3))


def test_shared_graph_store_custom_directory_and_zero_copy_numpy_view(tmp_path: Path):
    import numpy as np

    name = f"dir-{uuid.uuid4().hex[:8]}"
    owner = SharedGraphStore(name, (2, 4), dtype="float32", create=True, directory=tmp_path)
    worker = SharedGraphStore(name, (2, 4), dtype="float32", create=False, directory=tmp_path)

    owner_np = owner.to_numpy()
    worker_np = worker.to_numpy()
    owner_np[:] = np.arange(8, dtype=np.float32).reshape(2, 4)
    owner.flush()
    assert np.array_equal(worker_np, owner_np)

    worker_np[1, 2] = 99.5
    worker.flush()
    assert float(owner_np[1, 2]) == pytest.approx(99.5)

    del owner_np, worker_np
    worker.close()
    owner.unlink()
    assert not (tmp_path / f"jcube_graph_{name}.arrow").exists()


def test_shared_graph_store_readonly_worker_prevents_mutation_and_rejects_create_readonly(tmp_path: Path):
    import numpy as np

    name = f"ro-{uuid.uuid4().hex[:8]}"
    with pytest.raises(ValueError, match="readonly"):
        SharedGraphStore(name, (4,), dtype="int64", create=True, directory=tmp_path, readonly=True)

    owner = SharedGraphStore(name, (4,), dtype="int64", create=True, directory=tmp_path)
    owner_np = owner.to_numpy()
    owner_np[:] = np.array([10, 20, 30, 40], dtype=np.int64)
    owner.flush()

    worker = SharedGraphStore(name, (4,), dtype="int64", create=False, directory=tmp_path, readonly=True)
    worker_np = worker.to_numpy()
    assert worker.readonly is True
    assert worker_np.flags.writeable is False
    assert np.array_equal(worker_np, owner_np)
    with pytest.raises(ValueError, match="read-only"):
        worker_np[0] = 999

    owner_np[2] = 300
    owner.flush()
    assert int(worker_np[2]) == 300

    del owner_np, worker_np
    worker.close()
    assert worker.closed is True
    assert (tmp_path / f"jcube_graph_{name}.arrow").exists()
    owner.unlink()
    assert not (tmp_path / f"jcube_graph_{name}.arrow").exists()
