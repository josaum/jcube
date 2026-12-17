"""Tests for the pure (non-Modal, non-GPU) logic of scale_pipeline_v6.

Uses the lightweight Modal stub when the modal SDK is not installed locally.
GPU/Modal behavior is validated by `--action smoke` and the single-hospital
run — see docs/V63_PREFLIGHT.md.
"""

import json
import sys
from pathlib import Path

import pytest

from event_jepa_cube.train_local import _install_modal_stub

if "modal" not in sys.modules:
    _install_modal_stub()

from event_jepa_cube.scale_pipeline_v6 import (  # noqa: E402
    CURRICULUM_PHASES_V6,
    NUMERIC_PRIORITY,
    V6Config,
    _clean_state_dict,
    _pick_numeric_column,
    _retain_latest_epoch_checkpoint,
)


class TestNumericColumnPriority:
    """The numeric column a table contributes must be deterministic.

    The original implementation iterated a Python set ("first match wins"),
    so hash randomization could silently switch a table between VL_TOTAL and
    VL_GLOSA across runs — different graph, same filename, no signal.
    """

    def test_totals_win_over_components(self):
        cols = ["ID_CD_FATURA", "VL_GLOSA", "VL_TOTAL", "NR_QTD"]
        assert _pick_numeric_column(cols) == "VL_TOTAL"

    def test_values_win_over_quantities(self):
        cols = ["NR_QTD", "VL_GLOSA"]
        assert _pick_numeric_column(cols) == "VL_GLOSA"

    def test_quantity_only_table(self):
        assert _pick_numeric_column(["NR_QTD", "DS_X"]) == "NR_QTD"

    def test_no_numeric_column(self):
        assert _pick_numeric_column(["ID_CD_X", "DS_Y"]) is None

    def test_priority_is_ordered_not_a_set(self):
        assert isinstance(NUMERIC_PRIORITY, tuple)
        assert NUMERIC_PRIORITY[0] == "VL_TOTAL"


class TestV6Config:
    def test_json_round_trip_preserves_lookahead_mode(self):
        cfg = V6Config(lookahead_mode="same_entity")
        restored = V6Config.from_json(cfg.to_json())
        assert restored.lookahead_mode == "same_entity"

    def test_default_mode_is_legacy_cross_entity(self):
        # Default must stay cross_entity so existing V6.2 checkpoints/configs
        # keep their behavior; same_entity is opted into for the A/B.
        assert V6Config().lookahead_mode == "cross_entity"

    def test_sparse_embedding_prereqs(self):
        # node_emb uses sparse grads: SGD supports them only with zero
        # momentum and zero weight decay. Guard the defaults.
        cfg = V6Config()
        assert cfg.emb_momentum == 0.0
        assert cfg.emb_weight_decay == 0.0


class TestCleanStateDict:
    """Legacy V6.2 checkpoints carry torch.compile ("_orig_mod.") prefixes;
    current checkpoints save bare-module keys. Resume must accept both."""

    def test_strips_compile_and_ddp_prefixes(self):
        state = {
            "_orig_mod.pred_emb.weight": 1,
            "module._orig_mod.edge_proj.weight": 2,
            "final_norm.bias": 3,
        }
        cleaned = _clean_state_dict(state)
        assert set(cleaned) == {"pred_emb.weight", "edge_proj.weight", "final_norm.bias"}
        assert cleaned["pred_emb.weight"] == 1
        assert cleaned["edge_proj.weight"] == 2

    def test_bare_keys_pass_through(self):
        state = {"a.b": 1}
        assert _clean_state_dict(state) == {"a.b": 1}


class TestCurriculum:
    def test_phases_cover_epochs_contiguously(self):
        # The entrypoint's cost/time messaging derives from these bounds;
        # they must tile [0, epochs) without gaps or overlap.
        cfg = V6Config()
        bounds = [(p.epoch_start, p.epoch_end) for p in CURRICULUM_PHASES_V6]
        assert bounds[0][0] == 0
        for (_, prev_end), (start, _) in zip(bounds, bounds[1:], strict=False):
            assert start == prev_end
        assert bounds[-1][1] == cfg.epochs


class TestPostOntologyTrain:
    """The GHO-BRADESCO job died after writing the BGE cache and before any
    checkpoint. This drives the same methods the Job calls next: embedding
    init (including the ontology-row write), graph build, model create, and
    one real epoch. A precomputed embedding cache stands in for the download.
    """

    def test_init_writes_ontology_rows_and_one_epoch_has_finite_loss(self, tmp_path):
        import math

        import pyarrow as pa
        import pyarrow.parquet as pq

        torch = pytest.importorskip("torch")

        from event_jepa_cube import scale_pipeline_v6 as spv
        from event_jepa_cube.train_local import _LocalVolume

        for attr in ("jepa_cache", "data_vol", "hf_cache"):
            setattr(spv, attr, _LocalVolume())

        hospital = "HOSP"
        edges = pa.table(
            {
                "subject_id": ["HOSP/p1", "HOSP/p1", "HOSP/p2", "HOSP/p2", "HOSP/p3"],
                "predicate": ["HAS_H", "HAS_CODE", "HAS_H", "HAS_CODE", "HAS_CODE"],
                "object_id": ["HOSP/h1", "CODE_A", "HOSP/h1", "CODE_A", "CODE_A"],
                "t_epoch": [1_700_000_000.0, 1_700_000_100.0, 1_700_000_200.0, 1_700_000_300.0, 1_700_000_400.0],
                "numeric_value": [1.5, 0.0, 2.5, 0.0, 3.0],
            }
        )
        parquet_path = tmp_path / "graph.parquet"
        pq.write_table(edges, parquet_path)

        onto = pa.table(
            {
                "node_id": ["CODE_A", "CODE_ABSENT"],
                "entity_type": ["CODE", "CODE"],
                "text_payload": ["<CODE> DS=alpha", "<CODE> DS=missing"],
            }
        )
        ontology_path = tmp_path / "ontology.parquet"
        pq.write_table(onto, ontology_path)

        bge_dim = 8
        # Only CODE_A is in the graph, so the cache key is n_matched=1.
        cache_emb = torch.randn(1, bge_dim)
        art = tmp_path / f"art-{hospital}"
        art.mkdir()
        torch.save(cache_emb, art / "ontology_bge_embeddings.pt")
        (art / "ontology_bge_meta.json").write_text('{"n_matched": 1, "bge_model": "fixture"}')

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
            bge_hidden_dim=bge_dim,
            bge_model="fixture",
            artifact_dir=str(tmp_path / "art"),
            v5_artifact_dir=str(tmp_path / "v5"),
            v6_artifact_dir=str(tmp_path / "v6"),
            log_every=10_000,
            lookahead_steps=1,
        )
        nn_modules = spv._build_nn_modules()
        trainer = spv.V6Trainer(cfg, nn_modules, str(parquet_path), str(ontology_path), rank=0, world_size=1)

        onto_row = trainer.node_vocab["CODE_A"]
        with torch.no_grad():
            expected = trainer.onto_projection(cache_emb.to(trainer.device)).float()
            written = trainer.node_emb.weight.data[onto_row].detach().cpu()
        assert torch.allclose(written, expected.cpu().squeeze(0), atol=1e-5)

        art_dir = Path(trainer.cfg.artifact_dir)
        (art_dir / "checkpoint_epoch_0.pt").write_bytes(b"old")
        (art_dir / "checkpoint_latest.pt").write_bytes(b"legacy")
        (art_dir / "node_emb_epoch_9.pt").write_bytes(b"historical")

        result = trainer.train()
        names = {path.name for path in art_dir.iterdir() if path.is_file()}
        assert "checkpoint_epoch_1.pt" in names
        assert "checkpoint_epoch_0.pt" not in names
        assert "checkpoint_latest.pt" in names
        assert "node_emb_epoch_9.pt" in names
        assert "node_embeddings.pt" in names
        assert not any(name.startswith("node_emb_epoch_") and name != "node_emb_epoch_9.pt" for name in names)
        pointer = json.loads((art_dir / "checkpoint_latest.json").read_text())
        assert pointer["checkpoint"] == "checkpoint_epoch_1.pt"
        assert pointer["epoch"] == 0
        print(f"total_loss={result['final_loss']}")
        assert result["total_steps"] > 0
        assert result["final_loss"] is not None
        assert math.isfinite(result["final_loss"])


class TestCheckpointRetention:
    def test_keeps_latest_epoch_file_and_leaves_probe_files(self, tmp_path: Path):
        (tmp_path / "checkpoint_epoch_1.pt").write_bytes(b"a")
        (tmp_path / "checkpoint_epoch_2.pt").write_bytes(b"b")
        (tmp_path / "checkpoint_epoch_3.pt").write_bytes(b"c")
        (tmp_path / "checkpoint_latest.pt").write_bytes(b"legacy")
        (tmp_path / "node_emb_epoch_3.pt").write_bytes(b"probe")
        (tmp_path / "node_embeddings.pt").write_bytes(b"final")
        (tmp_path / "checkpoint_epoch_notes.txt").write_text("notes")

        removed = _retain_latest_epoch_checkpoint(str(tmp_path), "checkpoint_epoch_3.pt")

        assert removed == 2
        names = {path.name for path in tmp_path.iterdir()}
        assert names == {
            "checkpoint_epoch_3.pt",
            "checkpoint_latest.pt",
            "node_emb_epoch_3.pt",
            "node_embeddings.pt",
            "checkpoint_epoch_notes.txt",
        }

    def test_missing_keep_file_removes_nothing(self, tmp_path: Path):
        (tmp_path / "checkpoint_epoch_1.pt").write_bytes(b"a")
        removed = _retain_latest_epoch_checkpoint(str(tmp_path), "checkpoint_epoch_2.pt")
        assert removed == 0
        assert (tmp_path / "checkpoint_epoch_1.pt").is_file()


class TestFullGraphCap:
    """A missing sampler may copy a fixture graph. A hospital-scale graph stops."""

    def test_large_graph_without_sampler_raises(self, monkeypatch):
        import event_jepa_cube.scale_pipeline_v6 as spv

        monkeypatch.setattr(spv, "neighbor_sampler_ready", lambda: False)
        nodes = spv._FULL_GRAPH_LOADER_MAX_NODES + 1
        with pytest.raises(RuntimeError) as exc:
            spv.require_neighbor_sampler(nodes, 1)
        message = str(exc.value)
        assert f"{nodes:,}" in message
        assert f"{spv._FULL_GRAPH_LOADER_MAX_NODES:,}" in message
        assert "pyg-lib" in message
        assert "copy the whole graph" in message
        assert "--check-image" in message

    def test_edge_cap_without_sampler_raises(self, monkeypatch):
        import event_jepa_cube.scale_pipeline_v6 as spv

        monkeypatch.setattr(spv, "neighbor_sampler_ready", lambda: False)
        edges = spv._FULL_GRAPH_LOADER_MAX_EDGES + 1
        with pytest.raises(RuntimeError) as exc:
            spv.require_neighbor_sampler(8, edges)
        assert f"{edges:,}" in str(exc.value)

    def test_fixture_graph_without_sampler_is_allowed(self, monkeypatch):
        import event_jepa_cube.scale_pipeline_v6 as spv

        monkeypatch.setattr(spv, "neighbor_sampler_ready", lambda: False)
        spv.require_neighbor_sampler(8, 5)
        spv.require_neighbor_sampler(
            spv._FULL_GRAPH_LOADER_MAX_NODES,
            spv._FULL_GRAPH_LOADER_MAX_EDGES,
        )

    def test_large_graph_with_sampler_is_allowed(self, monkeypatch):
        import event_jepa_cube.scale_pipeline_v6 as spv

        monkeypatch.setattr(spv, "neighbor_sampler_ready", lambda: True)
        spv.require_neighbor_sampler(35_200_000, 165_000_000)

    def test_train_refuses_before_the_epoch_snapshot(self, monkeypatch):
        import event_jepa_cube.scale_pipeline_v6 as spv

        monkeypatch.setattr(spv, "neighbor_sampler_ready", lambda: False)
        trainer = object.__new__(spv.V6Trainer)
        trainer.num_nodes = spv._FULL_GRAPH_LOADER_MAX_NODES + 1
        trainer.n_edges = 1
        seen = {"snapshot": False}

        def snapshot() -> None:
            seen["snapshot"] = True

        trainer._save_epoch_start_emb = snapshot
        with pytest.raises(RuntimeError):
            spv.V6Trainer.train(trainer)
        assert seen["snapshot"] is False

    def test_create_loader_refuses_before_building_a_loader(self, monkeypatch):
        pytest.importorskip("torch")
        import event_jepa_cube.scale_pipeline_v6 as spv

        monkeypatch.setattr(spv, "neighbor_sampler_ready", lambda: False)
        trainer = object.__new__(spv.V6Trainer)
        trainer.num_nodes = spv._FULL_GRAPH_LOADER_MAX_NODES + 1
        trainer.n_edges = 1
        with pytest.raises(RuntimeError):
            spv.V6Trainer._create_loader(trainer, None)


class TestLocalMaterializeCli:
    """Verify V6 local CLI materialization routes through train_local.materialize_local (TD-001)."""

    @staticmethod
    def _seed_mini_warehouse(base_dir: Path) -> tuple[Path, Path]:
        import duckdb

        data_dir = base_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        db_path = data_dir / "aggregated_fixed_union.db"
        con = duckdb.connect(str(db_path))
        try:
            con.execute(
                """
                CREATE TABLE T_ADMISSION (
                    source_db VARCHAR,
                    ID_CD_INTERNACAO BIGINT,
                    ID_CD_CID BIGINT,
                    DH_INICIO TIMESTAMP,
                    VL_GLOSA DOUBLE,
                    VL_TOTAL DOUBLE
                );
                INSERT INTO T_ADMISSION VALUES
                    ('HOSP1', 101, 50, TIMESTAMP '2026-01-10 08:00:00', 12.0, 250.5),
                    ('HOSP2', 202, 50, TIMESTAMP '2026-01-11 09:00:00', 30.0, 999.0);
                CREATE TABLE D_CID (
                    ID_CD_CID BIGINT,
                    DS_CID VARCHAR
                );
                INSERT INTO D_CID VALUES (50, 'Sepsis');
                """
            )
        finally:
            con.close()

        catalog = {
            "tables": [
                {
                    "name": "T_ADMISSION",
                    "row_count": 2,
                    "columns": [
                        {"name": "source_db", "data_type": "VARCHAR"},
                        {"name": "ID_CD_INTERNACAO", "data_type": "BIGINT"},
                        {"name": "ID_CD_CID", "data_type": "BIGINT"},
                        {"name": "DH_INICIO", "data_type": "TIMESTAMP"},
                        {"name": "VL_GLOSA", "data_type": "DOUBLE"},
                        {"name": "VL_TOTAL", "data_type": "DOUBLE"},
                    ],
                },
                {
                    "name": "D_CID",
                    "row_count": 1,
                    "columns": [
                        {"name": "ID_CD_CID", "data_type": "BIGINT"},
                        {"name": "DS_CID", "data_type": "VARCHAR"},
                    ],
                },
                # Extra catalog references so D_CID passes fk_usage >= 3 ontology filter
                {"name": "REF_A", "row_count": 0, "columns": [{"name": "ID_CD_CID", "data_type": "BIGINT"}]},
            ]
        }
        catalog_path = data_dir / "ai_friendly_catalog.json"
        catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
        return db_path, catalog_path

    def test_materialize_cli_uses_local_default_paths_and_hospital_filter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import pyarrow.parquet as pq

        from event_jepa_cube.scale_pipeline_v6 import _run_local_cli

        self._seed_mini_warehouse(tmp_path)
        monkeypatch.chdir(tmp_path)

        rc = _run_local_cli(["--action", "materialize", "--hospital-filter", "HOSP1"])
        assert rc == 0

        parquet_path = tmp_path / "data" / "jcube_graph_v6.parquet"
        ontology_path = tmp_path / "data" / "ontology_nodes.parquet"
        edges = pq.read_table(parquet_path).to_pylist()
        assert len(edges) == 1
        assert edges[0]["subject_id"] == "HOSP1/ID_CD_INTERNACAO_101"
        assert edges[0]["predicate"] == "HAS_CID_VIA_T_ADMISSION"
        assert edges[0]["object_id"] == "ID_CD_CID_50"
        # INV-015: VL_TOTAL wins deterministically over VL_GLOSA
        assert edges[0]["numeric_value"] == pytest.approx(250.5)

        onto = pq.read_table(ontology_path).to_pylist()
        assert onto == [
            {
                "node_id": "ID_CD_CID_50",
                "entity_type": "CID",
                "text_payload": "<CID> DS_CID=Sepsis",
            }
        ]

    def test_materialize_rejects_unsupported_config_flag(self, capsys: pytest.CaptureFixture[str]):
        from event_jepa_cube.scale_pipeline_v6 import _run_local_cli

        rc = _run_local_cli(["--action", "materialize", "--config", '{"hospital_filter": "HOSP1"}'])
        assert rc == 2
        err = capsys.readouterr().err
        assert "--config" in err
        assert "--hospital-filter" in err

    def test_non_materialize_action_exits_nonzero_with_guidance(self, capsys: pytest.CaptureFixture[str]):
        from event_jepa_cube.scale_pipeline_v6 import _run_local_cli

        rc = _run_local_cli(["--action", "train"])
        assert rc == 2
        err = capsys.readouterr().err
        assert "train_local" in err
        assert "modal run" in err


class TestSharedGraphStoreDDP:
    """Verify multi-rank V6Trainer shares graph tensors zero-copy via SharedGraphStore (TD-010)."""

    def test_v6_config_round_trip_preserves_shared_graph_settings(self):
        cfg = V6Config(use_shared_graph_store=False, shared_graph_dir="/tmp/custom_shared")
        restored = V6Config.from_json(cfg.to_json())
        assert restored.use_shared_graph_store is False
        assert restored.shared_graph_dir == "/tmp/custom_shared"

    def test_rank0_publishes_and_worker_rank_attaches_zero_copy_without_reading_parquet(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import pyarrow as pa
        import pyarrow.parquet as pq

        torch = pytest.importorskip("torch")
        from event_jepa_cube import scale_pipeline_v6 as spv

        edges = pa.table(
            {
                "subject_id": ["HOSP/p1", "HOSP/p1", "HOSP/p2", "HOSP/p3"],
                "predicate": ["HAS_H", "HAS_CODE", "HAS_H", "HAS_CODE"],
                "object_id": ["HOSP/h1", "CODE_A", "HOSP/h1", "CODE_A"],
                "t_epoch": [1_700_000_000, 1_700_000_100, 1_700_000_200, 1_700_000_300],
                "numeric_value": [10.5, 0.0, 22.25, 3.75],
            }
        )
        parquet_path = tmp_path / "graph_v6.parquet"
        pq.write_table(edges, parquet_path)
        shared_dir = tmp_path / "shared_ipc"

        def _make_stub_trainer(rank: int) -> spv.V6Trainer:
            trainer = object.__new__(spv.V6Trainer)
            trainer.cfg = V6Config(use_shared_graph_store=True, shared_graph_dir=str(shared_dir))
            trainer.rank = rank
            trainer.local_rank = rank
            trainer.world_size = 2
            trainer.is_main = rank == 0
            trainer._shared_graph_stores = {}
            trainer._shared_graph_aux_paths = []
            trainer._shared_graph_is_owner = False
            return trainer

        rank0 = _make_stub_trainer(rank=0)
        rank1 = _make_stub_trainer(rank=1)

        # Rank 0 publishes once from Parquet into Arrow IPC SharedGraphStore files
        rank0._load_graph(str(parquet_path))
        assert rank0._shared_graph_is_owner is True
        assert set(rank0._shared_graph_stores) == {"edge_index", "edge_attr", "edge_time", "edge_numeric"}
        # Node vocabulary is persisted in compact Arrow IPC (not multi-GB JSON)
        meta_files = list(shared_dir.glob("*_meta.json"))
        nodes_files = list(shared_dir.glob("*_nodes.arrow"))
        assert len(meta_files) == 1 and len(nodes_files) == 1
        meta_json = json.loads(meta_files[0].read_text(encoding="utf-8"))
        assert meta_json["schema_version"] == 2
        assert "node_list" not in meta_json

        # Worker rank MUST NOT open or read Parquet at all
        def _forbid_parquet_read(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("Worker rank must attach to SharedGraphStore without reading Parquet")

        monkeypatch.setattr(pq, "read_table", _forbid_parquet_read)
        rank1._load_graph(str(parquet_path))

        assert rank1._shared_graph_is_owner is False
        assert all(st.readonly is True for st in rank1._shared_graph_stores.values())
        assert rank1.num_nodes == rank0.num_nodes
        assert rank1.n_edges == rank0.n_edges == 4
        assert rank1.node_vocab == rank0.node_vocab
        assert rank1.pred_list == rank0.pred_list
        assert torch.equal(rank0.edge_index, rank1.edge_index)
        assert torch.equal(rank0.edge_attr, rank1.edge_attr)
        assert torch.equal(rank0.edge_time, rank1.edge_time)
        assert torch.equal(rank0.edge_numeric, rank1.edge_numeric)

        # Prove zero-copy OS page sharing: mutating rank 0's mmap tensor is immediately visible in rank 1
        rank0.edge_numeric[0] = 777.5
        rank0._shared_graph_stores["edge_numeric"].flush()
        assert float(rank1.edge_numeric[0].item()) == pytest.approx(777.5)

        # Clean detach on worker rank, then owner unlink removes all backing Arrow IPC + meta files
        rank1.close_shared_graph_stores()
        rank0.close_shared_graph_stores()
        assert list(shared_dir.iterdir()) == []
        # Idempotent second close
        rank0.close_shared_graph_stores()

    def test_exception_unwinding_skips_barrier_handles_exported_buffer_and_unlinks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pytest.importorskip("torch")
        from event_jepa_cube import scale_pipeline_v6 as spv

        edges = pa.table(
            {
                "subject_id": ["H/p1", "H/p2"],
                "predicate": ["P1", "P2"],
                "object_id": ["H/o1", "H/o2"],
                "t_epoch": [100, 200],
                "numeric_value": [1.0, 2.0],
            }
        )
        parquet_path = tmp_path / "err_graph.parquet"
        pq.write_table(edges, parquet_path)
        shared_dir = tmp_path / "err_shared"

        trainer = object.__new__(spv.V6Trainer)
        trainer.cfg = V6Config(use_shared_graph_store=True, shared_graph_dir=str(shared_dir))
        trainer.rank = 0
        trainer.local_rank = 0
        trainer.world_size = 2
        trainer.is_main = True
        trainer._shared_graph_stores = {}
        trainer._shared_graph_aux_paths = []
        trainer._shared_graph_is_owner = False
        trainer._load_graph(str(parquet_path))
        assert list(shared_dir.iterdir())

        def _forbid_barrier() -> None:
            raise AssertionError("dist.barrier() must NOT run while unwinding an exception")

        monkeypatch.setattr(trainer, "_barrier_if_distributed", _forbid_barrier)

        # Simulate a live traceback frame still holding an exported mmap tensor view during OOM.
        leaked_tensor_ref = trainer.edge_numeric
        with pytest.raises(RuntimeError, match="simulated CUDA OOM"):
            try:
                assert leaked_tensor_ref is not None
                raise RuntimeError("simulated CUDA OOM")
            finally:
                trainer.close_shared_graph_stores()

        # Original exception propagated unmasked and all backing files were unlinked on POSIX.
        assert list(shared_dir.iterdir()) == []
        del leaked_tensor_ref

    def test_init_failure_after_load_graph_cleans_up_shared_stores(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pytest.importorskip("torch")
        from event_jepa_cube import scale_pipeline_v6 as spv

        edges = pa.table(
            {
                "subject_id": ["H/p1", "H/p2"],
                "predicate": ["P1", "P2"],
                "object_id": ["H/o1", "H/o2"],
                "t_epoch": [100, 200],
                "numeric_value": [1.0, 2.0],
            }
        )
        parquet_path = tmp_path / "init_fail.parquet"
        pq.write_table(edges, parquet_path)
        shared_dir = tmp_path / "init_fail_shared"

        def _boom(_self: object) -> None:
            raise RuntimeError("simulated init failure")

        monkeypatch.setattr(spv.V6Trainer, "_build_vocab_cached", _boom)

        cfg = V6Config(
            use_shared_graph_store=True,
            shared_graph_dir=str(shared_dir),
            artifact_dir=str(tmp_path / "art"),
        )
        with pytest.raises(RuntimeError, match="simulated init failure"):
            spv.V6Trainer(cfg, {}, str(parquet_path), str(tmp_path / "onto.parquet"), rank=0, world_size=1)

        assert list(shared_dir.iterdir()) == []

    def test_multi_node_global_rank_publisher_avoids_write_race(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        from event_jepa_cube import scale_pipeline_v6 as spv

        monkeypatch.setenv("LOCAL_RANK", "0")
        shared_dir = str(tmp_path / "nfs_shared")
        parquet_path = str(tmp_path / "graph.parquet")

        def _spec(rank: int, shared: str) -> tuple[str, str, bool]:
            t = object.__new__(spv.V6Trainer)
            t.cfg = V6Config(use_shared_graph_store=True, shared_graph_dir=shared, artifact_dir="/art/job1")
            t.rank = rank
            t.local_rank = 0
            t.world_size = 8
            t.is_main = rank == 0
            return t._shared_graph_spec(parquet_path)

        # Shared filesystem (shared_graph_dir set): ONLY global rank 0 publishes, even when node 1 has LOCAL_RANK=0
        dir0, pref0, pub0 = _spec(rank=0, shared=shared_dir)
        dir4, pref4, pub4 = _spec(rank=4, shared=shared_dir)
        assert dir0 == dir4
        assert pref0 == pref4
        assert pub0 is True and pub4 is False

        # Node-local /tmp (shared_graph_dir empty): each node's LOCAL_RANK=0 publishes locally
        _, _, local_pub4 = _spec(rank=4, shared="")
        assert local_pub4 is True
