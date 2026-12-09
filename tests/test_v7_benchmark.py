"""Scientific protocol regressions: partition leakage, ranks and resume."""

from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube import v7_benchmark as benchmark  # noqa: E402
from event_jepa_cube.scale_pipeline_v7 import GraphTensors, V7Config, V7Trainer  # noqa: E402
from event_jepa_cube.v7_benchmark import (  # noqa: E402
    completion_split,
    configure_benchmark,
    ranking_metrics,
    run_benchmark,
)


def graph(src, dst):
    return GraphTensors([str(i) for i in range(8)], torch.tensor(src), torch.tensor(dst), torch.tensor([]).long(), None)


def test_split_keeps_duplicates_and_reciprocals_together():
    source = graph([0, 1, 0, 2, 3, 4, 5, 6], [1, 0, 1, 3, 4, 5, 6, 7])
    indices = completion_split(source, 42)
    sets = []
    for rows in indices:
        sets.append({tuple(sorted((int(source.edge_src[i]), int(source.edge_dst[i])))) for i in rows})
    assert all(sets)
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert sorted(torch.cat(indices).tolist()) == list(range(source.n_edges))
    shuffled = graph(source.edge_src.flip(0).tolist(), source.edge_dst.flip(0).tolist())
    for expected, rows in zip(sets, completion_split(shuffled, 42), strict=True):
        assert expected == {tuple(sorted((int(shuffled.edge_src[i]), int(shuffled.edge_dst[i])))) for i in rows}


def test_split_rejects_insufficient_pair_groups():
    with pytest.raises(ValueError, match="distinct endpoint pairs"):
        completion_split(graph([0, 1, 0], [1, 0, 1]), 42)


def test_ranking_uses_average_tie_rank_and_rejects_nonfinite():
    result = ranking_metrics(torch.tensor([1.0, 1.0]), torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
    assert result["mrr"] == pytest.approx(0.75)
    assert result["hits_at_1"] == 0.5
    with pytest.raises(ValueError, match="non-finite"):
        ranking_metrics(torch.tensor([float("nan")]), torch.zeros(1, 2))


def inputs(root):
    edge_path, ontology_path = root / "edges.parquet", root / "ontology.parquet"
    src = [i for i in range(18) for _ in range(2)]
    dst = [(i + offset) % 18 for i in range(18) for offset in (1, 3)]
    pq.write_table(
        pa.table(
            {
                "subject_id": [str(i) for i in src],
                "object_id": [str(i) for i in dst],
                "predicate": ["R"] * len(src),
                "t_epoch": list(range(len(src))),
            }
        ),
        edge_path,
    )
    pq.write_table(
        pa.table({"node_id": pa.array([], type=pa.string()), "text_payload": pa.array([], type=pa.string())}),
        ontology_path,
    )
    cfg = V7Config(
        latent_dim=8,
        codebook_size=32,
        n_hashes=2,
        relation_buckets=16,
        time_frequencies=2,
        epochs=2,
        batch_size=16,
        negatives=3,
        artifact_dir=str(root / "run"),
    )
    return cfg, str(edge_path), str(ontology_path)


def test_training_filter_never_sees_validation_or_test(tmp_path):
    cfg, edges, ontology = inputs(tmp_path)
    trainer = V7Trainer(cfg, edges, ontology)
    full, validation, test = configure_benchmark(trainer)
    assert trainer.observed is trainer.graph
    assert full.n_edges == trainer.graph.n_edges + validation.n_edges + test.n_edges
    for held in (validation, test):
        assert not trainer.observed.are_neighbors(held.edge_src, held.edge_dst).any()


def test_direct_pair_partition_avoids_discarded_csrs_and_preserves_training(tmp_path, monkeypatch):
    cfg, edges, ontology = inputs(tmp_path)
    original_init = GraphTensors.__init__
    builds = []

    def counted_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        builds.append(self.n_edges)

    monkeypatch.setattr(GraphTensors, "__init__", counted_init)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        reference = V7Trainer(cfg, edges, ontology)
        reference_full, reference_val, reference_test = configure_benchmark(reference)
        assert len(builds) == 6
        reference_rng = torch.get_rng_state()
        builds.clear()

        def forbidden_legacy_split(*args, **kwargs):
            raise AssertionError("completion setup must not construct the discarded legacy split")

        monkeypatch.setattr("event_jepa_cube.scale_pipeline_v7.holdout_edge_index", forbidden_legacy_split)
        direct = V7Trainer(
            replace(cfg, artifact_dir=str(tmp_path / "direct"), compact_graph_tensors=True),
            edges,
            ontology,
            completion_split=completion_split,
        )
        full, validation, test = configure_benchmark(direct)
        assert len(builds) == 4
        assert torch.equal(torch.get_rng_state(), reference_rng)
        assert direct.observed is direct.graph
        assert configure_benchmark(direct) == (full, validation, test)
        assert len(builds) == 4
        assert direct.graph.edge_src.dtype == direct.graph.indices.dtype == torch.int32
        assert direct.graph.pair_keys.dtype == torch.int64
        for edge_only in (full, validation, test):
            assert edge_only.edge_src.device.type == "cpu"
            assert "_adjacency" not in vars(edge_only)
            assert "pair_keys" not in vars(edge_only)
        for expected, actual in zip(
            (reference_full, reference.graph, reference_val, reference_test),
            (full, direct.graph, validation, test),
            strict=True,
        ):
            for name in (
                "edge_src",
                "edge_dst",
                "edge_rel",
                "edge_time",
                "identity_keys",
                "indptr",
                "indices",
                "nbr_rel",
                "nbr_time",
                "pair_keys",
            ):
                assert torch.equal(getattr(expected, name), getattr(actual, name)), name
        for name, value in reference.model.state_dict().items():
            assert torch.equal(value, direct.model.state_dict()[name]), name
        for step in range(4):
            batch = torch.arange(step * 4, (step + 1) * 4)
            assert reference._edge_step(batch) == direct._edge_step(batch)
        for name, value in reference.model.state_dict().items():
            assert torch.equal(value, direct.model.state_dict()[name]), name
    finally:
        torch.set_num_threads(previous)


def test_compact_edge_storage_keeps_pair_keys_wide_and_lazy():
    size = 50_000
    src = torch.tensor([size - 1], dtype=torch.int32)
    dst = torch.tensor([size - 2], dtype=torch.int32)
    edge_only = GraphTensors(
        [""] * size,
        src,
        dst,
        torch.empty(0, dtype=torch.long),
        None,
        identity_keys=torch.arange(size),
        build_csr=False,
        compact=True,
    )
    assert "pair_keys" not in vars(edge_only)
    assert edge_only.are_neighbors(src, dst).item()
    assert edge_only.pair_keys[-1].item() == (size - 1) * size + size - 2
    assert "_adjacency" not in vars(edge_only)


def test_resume_matches_uninterrupted_parameters_and_rejects_changed_data(tmp_path):
    cfg, edges, ontology = inputs(tmp_path)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        options = {"negatives": 5, "max_edges": 8, "patience": 5}
        full = run_benchmark(cfg, edges, ontology, **options)
        partial_cfg = replace(cfg, artifact_dir=str(tmp_path / "resumed"), epochs=1)
        run_benchmark(partial_cfg, edges, ontology, **options)
        resumed = run_benchmark(replace(partial_cfg, epochs=2), edges, ontology, resume=True, **options)
        assert full["history"] == resumed["history"]
        assert full["test"] == resumed["test"]
        a = torch.load(tmp_path / "run/benchmark_latest.pt", weights_only=True)
        b = torch.load(tmp_path / "resumed/benchmark_latest.pt", weights_only=True)
        assert full["hash_embedding_backend"] == a["contract"]["hash_embedding_backend"] == "gather-sign-sum"
        for name in a["model"]:
            assert torch.equal(a["model"][name], b["model"][name]), name
        with pytest.raises(FileExistsError, match="already exist"):
            run_benchmark(cfg, edges, ontology, **options)
        with pytest.raises(ValueError, match="mismatch"):
            run_benchmark(replace(partial_cfg, lr=0.002), edges, ontology, resume=True, **options)
        table = pq.read_table(edges)
        pq.write_table(table.slice(1), edges)
        with pytest.raises(ValueError, match="mismatch"):
            run_benchmark(partial_cfg, edges, ontology, resume=True, **options)
    finally:
        torch.set_num_threads(previous_threads)


def test_rejects_unsynchronized_multigpu(tmp_path, monkeypatch):
    cfg, edges, ontology = inputs(tmp_path)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="single-process"):
        run_benchmark(cfg, edges, ontology)


def test_resume_validates_selected_checkpoint_and_epoch_budget(tmp_path):
    cfg, edges, ontology = inputs(tmp_path)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        options = {"negatives": 5, "max_edges": 8}
        run_benchmark(cfg, edges, ontology, **options)
        with pytest.raises(ValueError, match="epoch budget"):
            run_benchmark(replace(cfg, epochs=1), edges, ontology, resume=True, **options)
        best = tmp_path / "run/benchmark_best.pt"
        selected = torch.load(best, weights_only=True)
        selected["contract"]["negatives"] = 99
        torch.save(selected, best)
        with pytest.raises(ValueError, match="benchmark_best.pt.*mismatch"):
            run_benchmark(cfg, edges, ontology, resume=True, **options)
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("interrupted_epoch", [1, 2])
def test_resume_recovers_best_published_before_latest(tmp_path, monkeypatch, interrupted_epoch):
    cfg, edges, ontology = inputs(tmp_path)
    cfg = replace(cfg, epochs=3)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    original_save = benchmark.atomic_save

    def improving_ranking(trainer, partition, full, **kwargs):
        return {"mrr": trainer.total_steps / 100}

    def interrupt_latest(state, target):
        if target.name == "benchmark_latest.pt" and state["epoch"] == interrupted_epoch:
            raise InterruptedError("simulated interruption between best and latest publication")
        original_save(state, target)

    monkeypatch.setattr(benchmark, "evaluate_ranking", improving_ranking)
    try:
        expected = run_benchmark(cfg, edges, ontology)
        resumed_cfg = replace(cfg, artifact_dir=str(tmp_path / "resumed"))
        monkeypatch.setattr(benchmark, "atomic_save", interrupt_latest)
        with pytest.raises(InterruptedError):
            run_benchmark(resumed_cfg, edges, ontology)
        monkeypatch.setattr(benchmark, "atomic_save", original_save)
        actual = run_benchmark(resumed_cfg, edges, ontology, resume=True)
        assert actual["history"] == expected["history"]
        assert actual["test"] == expected["test"]
        reference = torch.load(tmp_path / "run/benchmark_latest.pt", weights_only=True)
        recovered = torch.load(tmp_path / "resumed/benchmark_latest.pt", weights_only=True)
        assert recovered["total_steps"] == reference["total_steps"]
        for name, value in reference["model"].items():
            assert torch.equal(value, recovered["model"][name])
    finally:
        torch.set_num_threads(previous)


def test_resume_rejects_divergent_selected_history(tmp_path):
    cfg, edges, ontology = inputs(tmp_path)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        run_benchmark(cfg, edges, ontology, negatives=5, max_edges=8)
        best = tmp_path / "run/benchmark_best.pt"
        selected = torch.load(best, weights_only=True)
        selected["history"][0]["loss"] += 1
        torch.save(selected, best)
        with pytest.raises(ValueError, match="histories mismatch"):
            run_benchmark(cfg, edges, ontology, resume=True, negatives=5, max_edges=8)
    finally:
        torch.set_num_threads(previous)


def test_bounded_pilot_limits_batches_and_pins_budget_on_resume(tmp_path):
    cfg, edges, ontology = inputs(tmp_path)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        report = run_benchmark(cfg, edges, ontology, max_steps_per_epoch=1, negatives=5, max_edges=8)
        assert report["edge_exposures"] == cfg.epochs * cfg.batch_size
        assert all(row["steps"] == 1 for row in report["history"])
        assert "initial_validation" in report
        with pytest.raises(ValueError, match="mismatch"):
            run_benchmark(cfg, edges, ontology, resume=True, max_steps_per_epoch=2, negatives=5, max_edges=8)
    finally:
        torch.set_num_threads(previous)


def test_test_is_scored_once_after_restoring_validation_best(tmp_path, monkeypatch):
    cfg, edges, ontology = inputs(tmp_path)
    validations = []
    tested = []

    def controlled_ranking(trainer, partition, full, **kwargs):
        if partition is trainer.holdout:
            if trainer.total_steps == 0:
                return {"mrr": 0.2}
            validations.append(trainer.total_steps)
            return {"mrr": 0.9 if len(validations) == 1 else 0.1}
        tested.append({k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()})
        return {"mrr": 0.5}

    monkeypatch.setattr("event_jepa_cube.v7_benchmark.evaluate_ranking", controlled_ranking)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        report = run_benchmark(replace(cfg, epochs=10), edges, ontology, patience=2)
    finally:
        torch.set_num_threads(previous)
    assert len(validations) == 3 and len(tested) == 1
    assert report["best_epoch"] == 1 and report["completed_epochs"] == 3
    best = torch.load(tmp_path / "run/benchmark_best.pt", weights_only=True)
    latest = torch.load(tmp_path / "run/benchmark_latest.pt", weights_only=True)
    assert any(not torch.equal(best["model"][key], latest["model"][key]) for key in tested[0])
    assert all(torch.equal(value, best["model"][key]) for key, value in tested[0].items())
