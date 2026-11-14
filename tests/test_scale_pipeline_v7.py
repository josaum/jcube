"""Fixture tests for the inductive v7 temporal link encoder.

Same tiny hospital graph as ``TestPostOntologyTrain``: five edges, one matched
ontology code, a precomputed BGE cache. No cluster job. No expected AUC or
SIGReg value is written here: quality assertions compare numbers measured in
the same run.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path

# V6 and v7 both accept CPU. Hide GPUs before torch is imported so the A/B
# column is the CPU path the goal allows.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest

torch = pytest.importorskip("torch")

from event_jepa_cube.scale_pipeline_v7 import (  # noqa: E402
    V7Config,
    V7Trainer,
    _fixture_config,
    run_doubled_fixture_probe,
    sample_typed_neighbors,
    write_hospital_fixture,
)


def write_post_ontology_fixture(tmp_path, extra_patients: int = 0):
    """The TestPostOntologyTrain tables, plus extra instance nodes when asked.

    The writer lives in the v7 module so the cluster smoke runs the same
    tables as this test. Extra patients connect to the existing hospital and
    CODE_A, so the ontology match count stays 1 while the node count grows.
    """
    from pathlib import Path

    parquet_path, ontology_path, hospital = write_hospital_fixture(tmp_path, extra_patients)
    return Path(parquet_path), Path(ontology_path), hospital


def _trainer(tmp_path, extra_patients: int) -> V7Trainer:
    parquet_path, ontology_path, hospital = write_post_ontology_fixture(tmp_path, extra_patients)
    cfg = V7Config(
        bge_model="fixture",
        latent_dim=32,
        bge_hidden_dim=8,
        batch_size=4,
        epochs=1,
        hospital_filter=hospital,
        artifact_dir=str(tmp_path / "art"),
        device="cpu",
        seed=42,
    )
    return V7Trainer(cfg, str(parquet_path), str(ontology_path))


class TestPostOntologyTrainV7:
    def test_one_epoch_finite_loss_and_flat_parameter_bytes(self, tmp_path):
        base = _trainer(tmp_path / "base", extra_patients=0)
        doubled = _trainer(tmp_path / "doubled", extra_patients=base.graph.num_nodes)
        assert doubled.graph.num_nodes == base.graph.num_nodes * 2

        assert base.parameter_nbytes() == doubled.parameter_nbytes()
        assert base.model.codebook.num_embeddings == base.cfg.codebook_size
        for trainer in (base, doubled):
            for name, param in trainer.model.named_parameters():
                assert trainer.graph.num_nodes not in tuple(param.shape), name

        base_result = base.train()
        doubled_result = doubled.train()
        assert base_result["parameter_bytes"] == doubled_result["parameter_bytes"]
        for result in (base_result, doubled_result):
            assert result["final_loss"] is not None and math.isfinite(result["final_loss"])
            assert math.isfinite(result["sigreg_diagnostic"])
            assert result["total_steps"] > 0

    def test_shipped_probe_beats_its_own_init(self, tmp_path):
        probe = run_doubled_fixture_probe(tmp_path / "probe")
        assert probe["num_nodes"] == 10
        assert math.isfinite(probe["final_loss"])
        assert 0.0 <= probe["init_link_auc"] <= 1.0
        # Both numbers are measured on this run. If this fails, the objective failed.
        assert probe["quality_seed_count"] == 5
        assert probe["mean_trained_link_auc"] > probe["mean_init_link_auc"]

    def test_holdout_edges_are_absent_from_the_training_graph(self, tmp_path):
        trainer = _trainer(tmp_path, extra_patients=5)
        assert trainer.observed.n_edges == 15
        assert trainer.holdout.n_edges == 3
        assert trainer.graph.n_edges == 12
        train_pairs = set(
            zip(
                trainer.graph.edge_src.tolist(),
                trainer.graph.edge_dst.tolist(),
                strict=True,
            )
        )
        for left, right in zip(trainer.holdout.edge_src.tolist(), trainer.holdout.edge_dst.tolist(), strict=True):
            assert (int(left), int(right)) not in train_pairs
            for node, partner in ((int(left), int(right)), (int(right), int(left))):
                start = int(trainer.graph.indptr[node])
                end = int(trainer.graph.indptr[node + 1])
                assert int(partner) not in set(trainer.graph.indices[start:end].tolist())
        # The loss indexes this tensor, not the observed edge list.
        assert int(trainer.graph.edge_src.shape[0]) == trainer.graph.n_edges

    def test_scored_edge_is_hidden_from_its_endpoints(self, tmp_path):
        trainer = _trainer(tmp_path, extra_patients=5)
        graph = trainer.graph
        k = 8
        open_ids, open_rel, open_when, open_mask = sample_typed_neighbors(graph, graph.edge_src, k, seed=0)
        assert bool(open_mask.all())
        assert bool(((open_when >= 0.0) & (open_when <= 1.0)).all())
        # Subject-side messages use the forward relation rows, object-side the inverse rows.
        assert bool((open_rel < graph.relation_buckets).all())
        _ids, object_rel, _when, _mask = sample_typed_neighbors(graph, graph.edge_dst, k, seed=0)
        assert bool((object_rel >= graph.relation_buckets).all())

        partner = graph.edge_dst.unsqueeze(1).expand(-1, k)
        assert bool((open_ids == partner).any())
        ids, _rel, _when, mask = sample_typed_neighbors(graph, graph.edge_src, k, seed=0, exclude=graph.edge_dst)
        assert not bool((ids[mask] == partner[mask]).any())
        assert int(mask.sum()) < int(open_mask.sum())

    def test_predicate_and_time_reach_the_loss(self, tmp_path):
        trainer = _trainer(tmp_path, extra_patients=5)
        graph = trainer.graph
        assert int(graph.edge_rel.unique().numel()) == 2
        assert int(graph.edge_time.unique().numel()) > 2
        edges = torch.arange(graph.n_edges)
        loss, _anchors = trainer.link_loss(edges)
        assert math.isfinite(float(loss.detach()))
        loss.backward()
        model = trainer.model
        used = graph.edge_rel.unique()
        assert float(model.score_static.weight.grad[used].abs().sum()) > 0.0
        assert float(model.score_temporal.weight.grad[used].abs().sum()) > 0.0
        assert float(model.rel_codebook.weight.grad.abs().sum()) > 0.0
        assert float(model.time_freq.grad.abs().sum()) > 0.0
        assert float(model.codebook.weight.grad.abs().sum()) > 0.0

        with torch.no_grad():
            base = float(trainer.link_loss(edges)[0])
            kept = graph.edge_rel.clone()
            graph.edge_rel.copy_(kept.flip(0))
            swapped = float(trainer.link_loss(edges)[0])
            graph.edge_rel.copy_(kept)
            model.score_temporal.weight.fill_(0.5)
            early = float(trainer.link_loss(edges)[0])
            times = graph.edge_time.clone()
            graph.edge_time.copy_(times.flip(0))
            late = float(trainer.link_loss(edges)[0])
            graph.edge_time.copy_(times)
        # After one backward the weights have not moved, so only the inputs differ.
        assert swapped == base  # relation weights start equal: softplus(static) = 1 for every row
        assert early != late


def _v6_parameter_nbytes(trainer) -> int:
    import torch.nn as nn

    seen: set[int] = set()
    total = 0
    modules: list[nn.Module] = []
    for value in trainer.__dict__.values():
        if isinstance(value, nn.Module):
            modules.append(value)
        elif isinstance(value, nn.Parameter) and id(value) not in seen:
            seen.add(id(value))
            total += int(value.numel()) * int(value.element_size())
    for module in modules:
        for param in module.parameters():
            if id(param) not in seen:
                seen.add(id(param))
                total += int(param.numel()) * int(param.element_size())
    return total


def _train_v6(tmp_path, extra_patients: int):
    import sys

    from event_jepa_cube.train_local import _install_modal_stub, _LocalVolume  # noqa: I001

    if "modal" not in sys.modules:
        _install_modal_stub()
    from event_jepa_cube import scale_pipeline_v6 as spv
    from event_jepa_cube.scale_pipeline_v7 import isotropic_gaussian_distance

    parquet_path, ontology_path, hospital = write_post_ontology_fixture(tmp_path, extra_patients)
    for attr in ("jepa_cache", "data_vol", "hf_cache"):
        setattr(spv, attr, _LocalVolume())
    cfg = spv.V6Config(
        latent_dim=32,
        time_dim=8,
        numeric_dim=8,
        pred_emb_dim=8,
        edge_feat_dim=16,
        numeric_n_frequencies=4,
        rwse_dim=0,
        gps_layers=1,
        gps_heads=4,
        gps_ffn_mult=2,
        gps_dropout=0.0,
        gcn_bn=False,
        batch_size=4,
        epochs=1,
        num_workers=0,
        use_compile=False,
        use_amp=False,
        tgn_on_gpu=False,
        tgn_from_epoch=99,
        hospital_filter=hospital,
        bge_hidden_dim=8,
        bge_model="fixture",
        artifact_dir=str(tmp_path / "art"),
        v5_artifact_dir=str(tmp_path / "v5"),
        v6_artifact_dir=str(tmp_path / "v6"),
        log_every=10_000,
        lookahead_steps=1,
        disable_warm_start=True,
        use_ddp=False,
    )
    torch.manual_seed(42)
    trainer = spv.V6Trainer(cfg, spv._build_nn_modules(), str(parquet_path), str(ontology_path), rank=0, world_size=1)
    nbytes = _v6_parameter_nbytes(trainer)
    result = trainer.train()
    embeddings = trainer.node_emb.weight.detach().float().cpu()
    statistic = float(isotropic_gaussian_distance(embeddings, seed=42).item())
    return nbytes, statistic, float(result["final_loss"]), int(trainer.num_nodes)


class TestV7FlatBytesAgainstV6:
    def test_v7_bytes_flat_and_v6_bytes_grow(self, tmp_path):
        v7_base = _trainer(tmp_path / "v7-base", extra_patients=0)
        v7_double = _trainer(tmp_path / "v7-double", extra_patients=v7_base.graph.num_nodes)
        v7_base_result = v7_base.train()
        v7_double_result = v7_double.train()
        v6_base = _train_v6(tmp_path / "v6-base", extra_patients=0)
        v6_double = _train_v6(tmp_path / "v6-double", extra_patients=v7_base.graph.num_nodes)

        assert v7_base_result["parameter_bytes"] == v7_double_result["parameter_bytes"]
        assert v6_double[0] > v6_base[0]
        assert math.isfinite(v7_double_result["final_loss"])
        assert math.isfinite(v6_double[2])
        # The two models train different objectives. Their losses and SIGReg
        # diagnostics are not compared.
        assert math.isfinite(v6_double[1])


def test_wall_clock_run_saves_encoder(tmp_path):
    """A short wall-clock run writes encoder.pt and keeps parameter bytes flat in N."""
    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path, extra_patients=60)
    cfg = V7Config(
        latent_dim=32,
        bge_hidden_dim=8,
        batch_size=32,
        epochs=1,
        hospital_filter="HOSP",
        artifact_dir=str(tmp_path / "art"),
        device="cpu",
        seed=42,
        bge_model="fixture",
        train_seconds=1,
        checkpoint_seconds=3600,
    )
    trainer = V7Trainer(cfg, parquet_path, ontology_path)
    wider_parquet, wider_ontology, _hospital = write_hospital_fixture(tmp_path / "wide", extra_patients=80)
    wider = V7Trainer(replace(cfg, artifact_dir=str(tmp_path / "wide" / "art")), wider_parquet, wider_ontology)
    plain_parquet, plain_ontology, _hospital = write_hospital_fixture(tmp_path / "plain", extra_patients=0)
    plain = V7Trainer(_fixture_config(tmp_path / "plain"), plain_parquet, plain_ontology)

    assert trainer.graph.num_nodes > 64
    assert trainer.graph.edge_rel.shape[0] == trainer.graph.n_edges
    assert int(trainer.graph.edge_rel.unique().numel()) >= 2
    assert trainer.parameter_nbytes() == wider.parameter_nbytes() == plain.parameter_nbytes()

    result = trainer.train(announce=False)
    assert result["total_steps"] > 0
    assert math.isfinite(float(result["final_loss"]))
    path = Path(cfg.artifact_dir) / "encoder.pt"
    assert path.is_file()
    blob = torch.load(path, weights_only=True)
    assert blob["parameter_bytes"] == trainer.parameter_nbytes()
    for key in ("codebook.weight", "rel_codebook.weight", "score_static.weight", "score_temporal.weight"):
        assert key in blob["state_dict"]
    assert int(blob["state_dict"]["codebook.weight"].shape[0]) == cfg.codebook_size


def test_sigreg_hybrid_uses_the_unwhitened_statistic(tmp_path):
    """``sigreg_lambda > 0`` adds the paper statistic, which sees scale. A whitened one would not."""
    from event_jepa_cube.scale_pipeline_v7 import _sigreg_torch

    generator = torch.Generator().manual_seed(0)
    cloud = torch.randn(256, 32, generator=generator)
    assert float(_sigreg_torch(cloud * 4.0, seed=1)) > float(_sigreg_torch(cloud, seed=1))

    parquet_path, ontology_path, _hospital = write_hospital_fixture(tmp_path, extra_patients=5)
    cfg = replace(_fixture_config(tmp_path), epochs=1, sigreg_lambda=0.05)
    result = V7Trainer(cfg, parquet_path, ontology_path).train(announce=False)
    assert math.isfinite(float(result["final_loss"]))
    assert float(result["final_loss"]) != float(result["final_link_loss"])
