"""Quality harness on the doubled TestPostOntologyTrain fixture. No cluster job."""

from __future__ import annotations

import math
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube.v7_quality import (  # noqa: E402
    evaluate_sample,
    evaluate_trainer,
    fixture_quality,
    format_sample,
    link_discrimination,
)


def _training_pairs(trainer) -> set[tuple[int, int]]:
    src = trainer.graph.edge_src.detach().cpu().tolist()
    dst = trainer.graph.edge_dst.detach().cpu().tolist()
    return {(int(left), int(right)) for left, right in zip(src, dst, strict=True)}


def _assert_holdout_absent(trainer) -> None:
    """Every held-out edge is missing from the training edge list and from its CSR."""
    train_pairs = _training_pairs(trainer)
    hold_src = trainer.holdout.edge_src.detach().cpu().tolist()
    hold_dst = trainer.holdout.edge_dst.detach().cpu().tolist()
    assert hold_src, "doubled fixture must hold edges out"
    assert trainer.graph.n_edges + trainer.holdout.n_edges == trainer.observed.n_edges
    for left_raw, right_raw in zip(hold_src, hold_dst, strict=True):
        left, right = int(left_raw), int(right_raw)
        assert (left, right) not in train_pairs
        for node, partner in ((left, right), (right, left)):
            start = int(trainer.graph.indptr[node])
            end = int(trainer.graph.indptr[node + 1])
            assert partner not in {int(item) for item in trainer.graph.indices[start:end].tolist()}


def test_fixture_quality_trained_link_auc_beats_init(tmp_path):
    before, after = fixture_quality(tmp_path, extra_patients=5)
    print("INIT")
    for key, value in before.items():
        print(f"init_{key}={value}")
    print("TRAINED")
    for key, value in after.items():
        print(f"trained_{key}={value}")

    assert before["num_nodes"] == after["num_nodes"] == 10
    assert before["parameter_bytes"] == after["parameter_bytes"]
    assert before["n_edges"] == after["n_edges"]
    assert int(before["n_edges"]) > 0
    for report in (before, after):
        assert math.isfinite(float(report["link_auc"]))
        assert 0.0 <= float(report["link_auc"]) <= 1.0
        assert math.isfinite(float(report["sigreg_statistic"]))
        assert math.isfinite(float(report["sigreg_per_node"]))
        assert math.isfinite(float(report["alignment_mse"]))
        assert float(report["effective_rank"]) > 1.0
        assert 0.0 <= float(report["top_singular_energy"]) <= 1.0
    # Held-out gate. Both numbers are measured on this run. Do not replace this
    # with a constant or with a weaker comparison if the trained number loses.
    # The identity mapping changed; evaluate learning over the predeclared seeds,
    # retaining the single-seed measurements above rather than hiding a tie.
    from event_jepa_cube.scale_pipeline_v7 import run_doubled_fixture_probe

    probe = run_doubled_fixture_probe(tmp_path / "five-seed-gate")
    assert probe["quality_seed_count"] == 5
    assert float(probe["mean_trained_link_auc"]) > float(probe["mean_init_link_auc"])


def test_evaluate_trainer_matches_fixture_quality_trained_node_count(tmp_path):
    """The trained half of the harness is the same call as evaluate_trainer."""
    from event_jepa_cube.scale_pipeline_v7 import V7Trainer, _fixture_config, write_hospital_fixture

    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path / "direct", extra_patients=5)
    trainer = V7Trainer(_fixture_config(tmp_path / "direct"), parquet_path, ontology_path)
    trainer.train(announce=False)
    direct = evaluate_trainer(trainer)
    _before, after = fixture_quality(tmp_path / "harness", extra_patients=5)
    assert direct["num_nodes"] == after["num_nodes"]
    assert direct["parameter_bytes"] == after["parameter_bytes"]
    assert direct["n_edges"] == after["n_edges"]
    assert math.isclose(float(direct["link_auc"]), float(after["link_auc"]), rel_tol=0.0, abs_tol=0.0)


def test_save_encoder_keeps_parameter_bytes(tmp_path):
    from event_jepa_cube.scale_pipeline_v7 import V7Trainer, _fixture_config, write_hospital_fixture
    from event_jepa_cube.v7_quality import save_encoder

    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path, extra_patients=5)
    trainer = V7Trainer(_fixture_config(tmp_path), parquet_path, ontology_path)
    trainer.train(announce=False)
    path = tmp_path / "encoder.pt"
    save_encoder(trainer, path)
    blob = torch.load(path, weights_only=True)
    assert blob["parameter_bytes"] == trainer.parameter_nbytes()
    assert blob["num_nodes"] == 10
    assert "codebook.weight" in blob["state_dict"]
    assert "mix.weight" in blob["state_dict"]
    assert int(blob["state_dict"]["codebook.weight"].shape[0]) == trainer.cfg.codebook_size


def test_held_out_edge_is_absent_from_training(tmp_path):
    from event_jepa_cube.scale_pipeline_v7 import V7Trainer, _fixture_config, write_hospital_fixture

    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path, extra_patients=5)
    trainer = V7Trainer(_fixture_config(tmp_path), parquet_path, ontology_path)
    _assert_holdout_absent(trainer)
    assert trainer.observed.n_edges == 15
    assert trainer.holdout.n_edges == 3
    assert trainer.graph.n_edges == 12


def test_leaked_negative_is_not_scored():
    """A complete neighborhood used to be appended after the redraw gave up."""
    embeddings = torch.eye(3)
    src = torch.tensor([0, 0, 1])
    dst = torch.tensor([1, 2, 2])
    node_ids = ["HOSP/a", "HOSP/b", "HOSP/c"]
    report = link_discrimination(embeddings, src, dst, seed=42, node_ids=node_ids, observed_src=src, observed_dst=dst)
    assert report["n_edges"] == 3
    assert report["n_dropped"] == 3
    assert report["n_negatives"] == 0
    assert math.isnan(float(report["link_auc"]))
    assert math.isnan(float(report["mean_neg_cosine"]))


def test_singleton_object_type_still_draws_a_non_neighbor():
    """CODE_A is the only CODE node. The edge is scored against a non-neighbor."""
    raw = torch.eye(4)
    src = torch.tensor([0])
    dst = torch.tensor([1])
    observed_src = torch.tensor([0, 0])
    observed_dst = torch.tensor([1, 2])
    node_ids = ["HOSP/p1", "CODE_A", "HOSP/h1", "HOSP/p2"]
    report = link_discrimination(
        raw,
        src,
        dst,
        seed=1,
        node_ids=node_ids,
        observed_src=observed_src,
        observed_dst=observed_dst,
    )
    assert report["n_edges"] == 1
    assert report["n_dropped"] == 0
    assert report["n_negatives"] == 1
    # p1-h1 is a neighbor, so the only remaining node is p2. Cosine of eye rows is 0.
    assert float(report["mean_neg_cosine"]) == 0.0
    assert float(report["mean_pos_cosine"]) == 0.0


def test_negative_matches_object_type_not_a_neighbor():
    """The only legal negative is the other HOSP node. CODE_A is a neighbor and the wrong type."""
    raw = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.2],
            [0.0, 1.0],
            [0.2, 0.9],
        ]
    )
    unit = raw / raw.norm(dim=1, keepdim=True)
    same_type = float(unit[0].dot(unit[3]))
    other_type = float(unit[0].dot(unit[2]))
    assert not math.isclose(same_type, other_type)
    src = torch.tensor([0])
    dst = torch.tensor([1])
    observed_src = torch.tensor([0, 0])
    observed_dst = torch.tensor([1, 2])
    node_ids = ["HOSP/p1", "HOSP/h1", "CODE_A", "HOSP/p2"]
    for seed in range(30):
        report = link_discrimination(
            raw,
            src,
            dst,
            seed,
            node_ids,
            observed_src,
            observed_dst,
        )
        assert report["n_dropped"] == 0
        assert report["n_negatives"] == 1
        assert math.isclose(float(report["mean_neg_cosine"]), same_type, rel_tol=0.0, abs_tol=1e-6)
        assert not math.isclose(float(report["mean_neg_cosine"]), other_type, rel_tol=0.0, abs_tol=1e-5)


def _excluded_training_auc(trainer) -> float:
    """Cosine AUC with each endpoint embedded while the other end is hidden.

    This is the link_loss view. It does not call the harness scorer.
    """
    from event_jepa_cube.v7_quality import _auc, _draw_negative, _neighbor_sets, _type_lookup

    src = trainer.graph.edge_src
    dst = trainer.graph.edge_dst
    n_nodes = trainer.graph.num_nodes
    type_of = _type_lookup(trainer.graph.node_ids, n_nodes)
    neighbors = _neighbor_sets(n_nodes, trainer.observed.edge_src, trainer.observed.edge_dst)
    state = int(trainer.cfg.seed + 7) & 0xFFFFFFFF
    scored: list[tuple[int, int]] = []
    negatives: list[int] = []
    for left_raw, right_raw in zip(src.detach().cpu().tolist(), dst.detach().cpu().tolist(), strict=True):
        left, right = int(left_raw), int(right_raw)
        if left == right:
            continue
        state, candidate = _draw_negative(left, right, neighbors[left], n_nodes, state, type_of)
        if candidate is None:
            continue
        scored.append((left, right))
        negatives.append(candidate)
    left = torch.tensor([item[0] for item in scored], dtype=torch.int64)
    right = torch.tensor([item[1] for item in scored], dtype=torch.int64)
    other = torch.tensor(negatives, dtype=torch.int64)
    was_training = trainer.model.training
    trainer.model.eval()
    seed = trainer.cfg.seed + 10_000
    with torch.no_grad():
        z_left = trainer.embed(left, seed, right).cpu()
        z_right = trainer.embed(right, seed, left).cpu()
        z_other = trainer.embed(other, seed, torch.full_like(other, -1)).cpu()
    if was_training:
        trainer.model.train()

    def _unit(rows: torch.Tensor) -> torch.Tensor:
        rows = rows.detach().float()
        return rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-8)

    a, b, c = _unit(z_left), _unit(z_right), _unit(z_other)
    positive = [float(a[i].dot(b[i])) for i in range(a.shape[0])]
    negative = [float(a[i].dot(c[i])) for i in range(a.shape[0])]
    return _auc(positive, negative)


def test_training_edge_score_hides_the_other_endpoint(tmp_path):
    """Reported training-edge AUC is the excluded-endpoint score, not node_embeddings."""
    from event_jepa_cube.scale_pipeline_v7 import V7Trainer, _fixture_config, write_hospital_fixture
    from event_jepa_cube.v7_quality import score_links

    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path, extra_patients=5)
    trainer = V7Trainer(_fixture_config(tmp_path), parquet_path, ontology_path)
    trainer.train(announce=False)
    src = trainer.graph.edge_src
    dst = trainer.graph.edge_dst
    reported = score_links(
        trainer,
        src,
        dst,
        trainer.cfg.seed + 7,
        trainer.graph.node_ids,
        trainer.observed.edge_src,
        trainer.observed.edge_dst,
    )
    excluded = _excluded_training_auc(trainer)
    leaky = link_discrimination(
        trainer.node_embeddings(),
        src,
        dst,
        trainer.cfg.seed + 7,
        trainer.graph.node_ids,
        trainer.observed.edge_src,
        trainer.observed.edge_dst,
    )
    gap = abs(float(reported["link_auc"]) - excluded)
    print(f"trainview_auc={float(reported['link_auc']):.6f} evalview_auc={float(leaky['link_auc']):.6f} gap={gap:.6f}")
    assert int(reported["n_edges"]) == trainer.graph.n_edges
    assert gap < 0.05
    assert abs(float(reported["link_auc"]) - float(leaky["link_auc"])) >= 0.05


def _degree1_hospital_mix_aucs(trainer) -> tuple[float, float, int]:
    """Typed AUC of the full mix and of its message half on degree-1 hospital holdouts.

    The subject is split into the two halves of ``mix``. The object and every
    same-type observed non-neighbor use the full forward output. The scored
    edge is hidden from its endpoints. The weight is the edge's relation score.
    """
    import torch.nn.functional as F

    from event_jepa_cube.scale_pipeline_v7 import sample_typed_neighbors
    from event_jepa_cube.v7_quality import _auc, _neighbor_sets, _node_type

    graph = trainer.graph
    ids = graph.node_ids
    degree = (graph.indptr[1:] - graph.indptr[:-1]).tolist()
    chosen: list[int] = []
    for index, (left_raw, right_raw) in enumerate(
        zip(trainer.holdout.edge_src.tolist(), trainer.holdout.edge_dst.tolist(), strict=True)
    ):
        left, right = int(left_raw), int(right_raw)
        if degree[left] == 1 and str(ids[right]).startswith("HOSP/h"):
            chosen.append(index)
    assert chosen, "fixture has no degree-1 held-out hospital edge"
    src = trainer.holdout.edge_src[chosen]
    dst = trainer.holdout.edge_dst[chosen]
    rel = trainer.holdout.edge_rel[chosen]
    when = trainer.holdout.edge_time[chosen]
    n_nodes = graph.num_nodes
    neighbors = _neighbor_sets(n_nodes, trainer.observed.edge_src, trainer.observed.edge_dst)
    seed = trainer.cfg.seed + 10_000
    model = trainer.model
    dim = model.latent_dim
    was_training = model.training
    model.eval()

    def embed(nodes: torch.Tensor, exclude: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        drawn = sample_typed_neighbors(graph, nodes, trainer.cfg.neighbor_k, seed, exclude)
        neighbors_i, relations, times, mask = drawn
        with torch.no_grad():
            self_emb = model.embed_ids(nodes)
            rows = torch.cat(
                [model.embed_ids(neighbors_i), model.rel_codebook(relations), model.time_features(times)],
                dim=-1,
            )
            keep = mask.to(self_emb.dtype).unsqueeze(-1)
            total = (model.message(rows) * keep).sum(dim=-2)
            aggregate = torch.relu(total / keep.sum(dim=-2).clamp_min(1.0))
            message = F.linear(aggregate, model.mix.weight[:, dim:])
            full = model(nodes, *drawn)
        return message, full

    with torch.no_grad():
        message, full = embed(src, dst)
        _message_o, full_o = embed(dst, src)
        nobody = torch.full((n_nodes,), -1, dtype=torch.int64)
        _message_n, full_n = embed(torch.arange(n_nodes, dtype=torch.int64), nobody)
        weight = model.relation_weight(rel, when.to(dtype=torch.float32))
    if was_training:
        model.train()

    def auc(part: torch.Tensor) -> float:
        query = F.normalize(part, dim=-1) * weight
        obj_unit = F.normalize(full_o, dim=-1)
        neg_unit = F.normalize(full_n, dim=-1)
        positive: list[float] = []
        negative: list[float] = []
        for index in range(int(src.numel())):
            left = int(src[index])
            right = int(dst[index])
            obj_type = _node_type(ids[right])
            blocked = neighbors[left]
            positive.append(float((query[index] * obj_unit[index]).sum()))
            for cand in range(n_nodes):
                if cand == left or cand == right or cand in blocked:
                    continue
                if _node_type(ids[cand]) != obj_type:
                    continue
                negative.append(float(query[index].dot(neg_unit[cand])))
        return _auc(positive, negative)

    return auc(full), auc(message), len(chosen)


def test_degree1_hospital_full_mix_stays_with_message_half(tmp_path):
    """Full forward mix on degree-1 held-out hospital edges stays with the message half.

    No expected AUC is fixed. When the message half is at least 0.95, the
    full-mix typed AUC may not fall more than 0.05 below it.
    """
    from event_jepa_cube.scale_pipeline_v7 import V7Trainer, _fixture_config, write_hospital_fixture

    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path, extra_patients=40)
    trainer = V7Trainer(_fixture_config(tmp_path), parquet_path, ontology_path)
    trainer.train(announce=False)
    full_auc, message_auc, n_edges = _degree1_hospital_mix_aucs(trainer)
    print(f"degree1_hospital_edges={n_edges} full_mix_auc={full_auc:.6f} message_half_auc={message_auc:.6f}")
    assert n_edges >= 1
    assert message_auc >= 0.95
    assert full_auc >= message_auc - 0.05


def test_edge_sample_stays_finite_and_prefixed(tmp_path):
    from event_jepa_cube.scale_pipeline_v7 import V7Trainer, _fixture_config, write_hospital_fixture

    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path, extra_patients=5)
    trainer = V7Trainer(_fixture_config(tmp_path), parquet_path, ontology_path)
    _assert_holdout_absent(trainer)
    trainer.train(announce=False)
    report = evaluate_sample(trainer, n_edges=100)
    text = format_sample(report)
    print(text)
    assert report["n_edges"] == trainer.holdout.n_edges == 3
    assert int(report["n_negatives"]) + int(report["n_dropped"]) == int(report["n_edges"])
    assert int(report["graph_num_nodes"]) == 10
    assert int(report["num_nodes"]) <= 10 + int(report["n_edges"])
    assert math.isfinite(float(report["link_auc"]))
    assert 0.0 <= float(report["link_auc"]) <= 1.0
    assert math.isfinite(float(report["sigreg_statistic"]))
    assert "sample_link_auc=" in text
    assert "\nsigreg_statistic=" not in f"\n{text}\n"
