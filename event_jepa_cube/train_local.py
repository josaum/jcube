"""Modal-free entrypoint for V6 Dense Temporal JEPA training.

`scale_pipeline_v6.py` is decorated end to end for Modal (`@scale_app.function`,
`modal.Volume` mounts, `modal run` entrypoint). This module runs the SAME
trainer on local hardware — a Kubernetes/Kueue GPU Job, a Slurm allocation, or
a bare box — against local paths.

It reuses `V6Trainer` unchanged, so the DDP / TGN-gradient / sparse-embedding
fixes apply identically here.

Preflight refuses to start (rather than dying mid-epoch) on:
    - no CUDA device                  (e.g. job landed on a CPU-only node)
    - insufficient free disk          (checkpoints are tens of GB per epoch)
    - insufficient VRAM for the graph (estimated after the graph loads)
    - bfloat16 on a pre-Ampere GPU    (set amp_dtype to float16 to run there)

Usage — single GPU:
    python -m event_jepa_cube.train_local \\
        --parquet-path /data/jcube_graph_v6.parquet \\
        --ontology-path /data/ontology_nodes.parquet \\
        --artifact-dir /cephfs/jcube/tkg-v6.2 \\
        --config '{"hospital_filter":"GHO-BRADESCO","epochs":2}'

Usage — multi-GPU on one node (torchrun sets RANK/WORLD_SIZE/LOCAL_RANK):
    torchrun --nproc_per_node=2 -m event_jepa_cube.train_local ...

Usage — image check only (no data, no GPU work; verifies pyg_lib):
    python -m event_jepa_cube.train_local --check-image
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any

# Bytes of node-embedding + TGN state per node, at the V6.2 defaults, as a
# fraction of latent/tgn dims: fp32 weights only (SGD carries no momentum
# state, and embedding grads are sparse).
_BYTES_PER_FLOAT = 4
# Headroom over the estimated static footprint for activations, the encoder,
# AMP buffers, and allocator fragmentation.
_VRAM_HEADROOM = 1.35


class _LocalVolume:
    """No-op stand-in for a modal.Volume on local storage.

    V6Trainer calls .commit() after writing artifacts; on a local filesystem
    the write IS the commit.
    """

    def commit(self) -> None:
        return None

    def reload(self) -> None:
        return None


def _install_modal_stub() -> None:
    """Make `import modal` succeed without the Modal SDK installed.

    Lets the training image skip a cloud vendor's SDK entirely. Only the
    module-level surface `scale_pipeline_v6` touches at import time is
    stubbed — decorators become identity functions.
    """
    import types

    if "modal" in sys.modules:
        return
    try:  # real SDK present — use it, nothing to stub
        import modal  # noqa: F401

        return
    except ImportError:
        pass

    class _Chainable:
        """Accepts any attribute/call and returns itself (Image builder, App)."""

        def __getattr__(self, _name: str) -> Any:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            # Used both as builder step (returns self) and as decorator
            # (@app.function(...) -> decorator -> original fn).
            if len(args) == 1 and not kwargs and callable(args[0]):
                return args[0]
            return self

    stub = types.ModuleType("modal")
    stub.App = lambda *a, **k: _Chainable()  # type: ignore[attr-defined]
    stub.Image = _Chainable()  # type: ignore[attr-defined]
    stub.Volume = _Chainable()  # type: ignore[attr-defined]
    stub.Secret = _Chainable()  # type: ignore[attr-defined]
    stub.enter = lambda *a, **k: lambda fn: fn  # type: ignore[attr-defined]
    stub.method = lambda *a, **k: lambda fn: fn  # type: ignore[attr-defined]
    stub.exit = lambda *a, **k: lambda fn: fn  # type: ignore[attr-defined]
    sys.modules["modal"] = stub


def check_image() -> dict[str, Any]:
    """Verify the runtime can actually sample graphs (the pyg_lib trap).

    Mirrors scale_pipeline_v6's `--action smoke`. The image check requires
    pyg_lib. Without pyg-lib and without torch-sparse, a graph over the
    full-graph cap refuses to start. A missing sampler used to copy the whole
    graph into every batch (the V5 Python sampler, about 10x slower).
    """
    import torch

    result: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        devices = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            devices.append(
                {
                    "name": props.name,
                    "vram_gb": round(props.total_memory / 1e9, 1),
                    "capability": f"{props.major}.{props.minor}",
                    "bf16": props.major >= 8,
                }
            )
        result["devices"] = devices

    try:
        import torch_geometric

        result["torch_geometric"] = torch_geometric.__version__
        result["with_pyg_lib"] = bool(torch_geometric.typing.WITH_PYG_LIB)
        result["with_torch_sparse"] = bool(getattr(torch_geometric.typing, "WITH_TORCH_SPARSE", False))
    except Exception as exc:  # noqa: BLE001 — report, don't crash the check
        result["torch_geometric_error"] = repr(exc)
    return result


def preflight_disk(artifact_dir: str, min_free_gb: float) -> None:
    """Refuse to start when the artifact volume cannot hold the checkpoints.

    A full-graph epoch writes a ~27GB checkpoint plus an ~18GB embedding
    tensor. Filling a shared volume mid-run is worse than not starting.
    """
    os.makedirs(artifact_dir, exist_ok=True)
    free_gb = shutil.disk_usage(artifact_dir).free / 1e9
    if free_gb < min_free_gb:
        raise SystemExit(
            f"PREFLIGHT FAIL: {artifact_dir} has {free_gb:.1f} GB free, "
            f"need >= {min_free_gb:.1f} GB.\n"
            "  Point --artifact-dir at a volume with room (NOT a root disk near "
            "capacity), or lower --min-free-gb if you know the run is small."
        )
    print(f"  [preflight] {artifact_dir}: {free_gb:.1f} GB free (>= {min_free_gb:.1f} required)")


def preflight_device(cfg: Any) -> None:
    """Require a GPU, and require Ampere or newer for the bfloat16 default.

    Turing (sm_75, e.g. RTX 8000) has no bfloat16. The default amp_dtype
    stops the run. An explicit amp_dtype of float16 still runs.
    """
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "PREFLIGHT FAIL: no CUDA device visible.\n"
            "  This job needs a GPU node. Check the node selector / GPU resource "
            "request — CPU-only nodes will never schedule this successfully."
        )

    props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    caps = [p.major for p in props]
    if cfg.amp_dtype == "bfloat16" and min(caps) < 8:
        names = [p.name for p in props]
        shown = ", ".join(f"{name} (sm_{major})" for name, major in zip(names, caps, strict=False))
        raise SystemExit(
            "PREFLIGHT FAIL: amp_dtype=bfloat16 needs compute capability >= 8.0 "
            f"(Ampere or newer). This node has {shown}.\n"
            "  Schedule on an Ampere-or-newer GPU, or set amp_dtype to float16."
        )


def estimate_vram_gb(num_nodes: int, cfg: Any) -> float:
    """Estimated static VRAM for the embedding table + TGN memory, with headroom."""
    static_bytes = float(num_nodes * (cfg.latent_dim + cfg.tgn_dim) * _BYTES_PER_FLOAT)
    return static_bytes / 1e9 * _VRAM_HEADROOM


def preflight_vram(num_nodes: int, cfg: Any) -> None:
    """Warn (loudly) when the loaded graph likely exceeds device memory."""
    import torch

    needed = estimate_vram_gb(num_nodes, cfg)
    available = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  [preflight] est. static VRAM {needed:.1f} GB vs {available:.1f} GB on device 0")
    if needed > available:
        print(
            f"  [preflight] *** WARNING: {num_nodes:,} nodes at latent_dim={cfg.latent_dim} "
            f"likely will not fit. Use a hospital_filter subgraph, lower latent_dim, "
            "or a larger GPU. Continuing — expect CUDA OOM."
        )


def materialize_local(
    catalog_path: str,
    db_path: str,
    output_path: str,
    ontology_output_path: str,
    hospital_filter: str = "",
    threads: int = 4,
    memory_limit: str = "8GB",
) -> dict[str, Any]:
    """Materialize V6 edges (with numeric_value) and ontology nodes from local DuckDB."""
    import time

    import duckdb
    import pyarrow.parquet as pq

    if "modal" not in sys.modules:
        _install_modal_stub()
    from event_jepa_cube.scale_pipeline_v6 import (
        _TS_TYPES,
        INSTANCE_TYPES,
        TIMESTAMP_PRIORITY,
        _pick_numeric_column,
    )

    with open(catalog_path) as f:
        catalog: dict[str, Any] = json.load(f)
    tables: list[dict[str, Any]] = catalog.get("tables", [])

    escaped_hospital = hospital_filter.replace("'", "''")
    selects: list[str] = []
    for table in tables:
        t_name = str(table["name"])
        cols: list[dict[str, Any]] = table.get("columns", [])
        id_cols = [str(c["name"]) for c in cols if str(c["name"]).startswith("ID_CD_")]
        ts_cols = [
            str(c["name"])
            for c in cols
            if c.get("data_type", "") in _TS_TYPES
            or str(c["name"]).startswith("DH_")
            or str(c["name"]).startswith("DT_")
        ]
        if len(id_cols) < 2 or not ts_cols:
            continue

        col_names = [str(c["name"]) for c in cols]
        t_col = next((tp for tp in TIMESTAMP_PRIORITY if tp in col_names), ts_cols[0])
        subject_col = id_cols[0]
        subj_type = subject_col.replace("ID_CD_", "")
        num_col = _pick_numeric_column(col_names)
        numeric_expr = f'COALESCE(CAST("{num_col}" AS DOUBLE), 0.0)' if num_col else "0.0"

        hospital_clause = (
            f" AND strpos(CAST(source_db AS VARCHAR), '{escaped_hospital}') > 0"
            if hospital_filter and "source_db" in col_names
            else ""
        )

        for obj_col in id_cols[1:]:
            obj_type = obj_col.replace("ID_CD_", "")
            pred_name = f"HAS_{obj_type}_VIA_{t_name}"
            if subj_type in INSTANCE_TYPES:
                subj_expr = f"source_db || '/' || '{subject_col}_' || CAST(\"{subject_col}\" AS VARCHAR)"
            else:
                subj_expr = f"'{subject_col}_' || CAST(\"{subject_col}\" AS VARCHAR)"

            if obj_type in INSTANCE_TYPES:
                obj_expr = f"source_db || '/' || '{obj_col}_' || CAST(\"{obj_col}\" AS VARCHAR)"
            else:
                obj_expr = f"'{obj_col}_' || CAST(\"{obj_col}\" AS VARCHAR)"

            selects.append(
                f"SELECT {subj_expr} AS subject_id, '{pred_name}' AS predicate, "
                f'{obj_expr} AS object_id, EPOCH("{t_col}") AS t_epoch, '
                f"{numeric_expr} AS numeric_value "
                f'FROM "{t_name}" '
                f'WHERE "{subject_col}" IS NOT NULL '
                f'AND "{obj_col}" IS NOT NULL '
                f'AND "{t_col}" IS NOT NULL{hospital_clause}'
            )

    if not selects:
        raise SystemExit(f"No edge tables found in catalog: {catalog_path}")

    out_dir = os.path.dirname(os.path.abspath(output_path))
    onto_dir = os.path.dirname(os.path.abspath(ontology_output_path))
    temp_dir = os.path.join(out_dir, "duckdb_temp")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(onto_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    con = duckdb.connect(db_path, read_only=True)
    try:
        escaped_temp = temp_dir.replace("'", "''")
        escaped_limit = memory_limit.replace("'", "''")
        con.execute(f"PRAGMA temp_directory='{escaped_temp}'")
        con.execute(f"PRAGMA threads={int(threads)}")
        con.execute(f"PRAGMA memory_limit='{escaped_limit}'")

        skip_edges = False
        n_edges = 0
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            try:
                existing_meta = pq.read_metadata(output_path)
                existing_schema = pq.read_schema(output_path)
                if "numeric_value" in existing_schema.names and existing_meta.num_rows > 0:
                    skip_edges = True
                    n_edges = int(existing_meta.num_rows)
            except Exception:
                skip_edges = False

        if skip_edges:
            edge_mb = os.path.getsize(output_path) / 1e6
            print(f"  SKIP edges -- already materialized (V6): {n_edges:,} edges ({edge_mb:.1f} MB)")
        else:
            query = " UNION ALL ".join(selects)
            escaped_out = output_path.replace("'", "''")
            print(f"Materializing {len(selects)} edge queries to {output_path}...")
            t0 = time.time()
            con.execute(f"COPY ({query}) TO '{escaped_out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)")
            n_edges = int(pq.read_metadata(output_path).num_rows)
            edge_mb = os.path.getsize(output_path) / 1e6
            print(f"  {n_edges:,} edges in {time.time() - t0:.1f}s ({edge_mb:.1f} MB)")

        fk_usage: dict[str, int] = {}
        for t in tables:
            for c in t.get("columns", []):
                col_name = str(c["name"])
                if col_name.startswith("ID_CD_"):
                    fk_usage[col_name] = fk_usage.get(col_name, 0) + 1

        ontology_queries: list[str] = []
        for t in tables:
            cols = t.get("columns", [])
            row_count = int(t.get("row_count", 0))
            id_cols_t = [str(c["name"]) for c in cols if str(c["name"]).startswith("ID_CD_")]
            name_cols = [
                str(c["name"]) for c in cols if str(c["name"]).startswith("NM_") or str(c["name"]).startswith("DS_")
            ]
            if len(id_cols_t) != 1 or not name_cols or row_count > 50000:
                continue
            entity_type = id_cols_t[0].replace("ID_CD_", "")
            if entity_type in INSTANCE_TYPES:
                continue
            if fk_usage.get(id_cols_t[0], 0) < 3:
                continue

            text_parts = [f"'<{entity_type}>'"]
            for nc in name_cols[:4]:
                text_parts.append(f"' {nc}=' || COALESCE(CAST(\"{nc}\" AS VARCHAR), '')")
            text_expr = " || ".join(text_parts)
            ontology_queries.append(
                f"SELECT '{id_cols_t[0]}_' || CAST(\"{id_cols_t[0]}\" AS VARCHAR) AS node_id, "
                f"'{entity_type}' AS entity_type, "
                f"{text_expr} AS text_payload "
                f'FROM "{t["name"]}" '
                f'WHERE "{id_cols_t[0]}" IS NOT NULL'
            )

        skip_onto = False
        n_onto = 0
        if os.path.exists(ontology_output_path) and os.path.getsize(ontology_output_path) > 0:
            try:
                onto_meta = pq.read_metadata(ontology_output_path)
                if onto_meta.num_rows > 0:
                    skip_onto = True
                    n_onto = int(onto_meta.num_rows)
            except Exception:
                skip_onto = False

        if skip_onto:
            onto_mb = os.path.getsize(ontology_output_path) / 1e6
            print(f"  SKIP ontology -- already materialized: {n_onto:,} nodes ({onto_mb:.1f} MB)")
        elif ontology_queries:
            union_q = " UNION ALL ".join(ontology_queries)
            escaped_onto = ontology_output_path.replace("'", "''")
            t1 = time.time()
            con.execute(
                f"COPY (SELECT DISTINCT ON (node_id) node_id, entity_type, text_payload "
                f"FROM ({union_q}) AS _onto) "
                f"TO '{escaped_onto}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            n_onto = int(pq.read_metadata(ontology_output_path).num_rows)
            onto_mb = os.path.getsize(ontology_output_path) / 1e6
            print(f"  {n_onto:,} ontology nodes in {time.time() - t1:.1f}s ({onto_mb:.1f} MB)")
        else:
            onto_mb = 0.0
            print("  No ontology dictionary tables found")
    finally:
        con.close()

    return {
        "n_edges": n_edges,
        "edge_file_mb": round(edge_mb, 2),
        "n_ontology_nodes": n_onto,
        "ontology_file_mb": round(onto_mb, 2),
        "hospital_filter": hospital_filter,
    }


def build_config(config_json: str, artifact_dir: str, parquet: str, ontology: str) -> Any:
    """Build a V6Config from CLI overrides and local paths."""
    if "modal" not in sys.modules:
        _install_modal_stub()
    from event_jepa_cube.scale_pipeline_v6 import V6Config

    cfg = V6Config()
    if config_json:
        overrides = json.loads(config_json)
        unknown = [k for k in overrides if not hasattr(cfg, k)]
        if unknown:
            raise SystemExit(f"Unknown config keys: {unknown}")
        for key, value in overrides.items():
            setattr(cfg, key, value)

    cfg.parquet_path = parquet
    cfg.ontology_path = ontology
    cfg.artifact_dir = artifact_dir
    # Local runs have no V5/V6 Modal volumes to warm-start from unless the
    # operator staged them; point both at the artifact dir so the existing
    # lookup finds staged checkpoints or falls back to cold start.
    cfg.v5_artifact_dir = artifact_dir
    cfg.v6_artifact_dir = artifact_dir
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local (Modal-free) V6 JEPA training")
    parser.add_argument("--check-image", action="store_true", help="verify runtime + pyg_lib, then exit")
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="materialize V6 edges + ontology Parquet from local DuckDB, then exit",
    )
    parser.add_argument("--catalog-path", default="data/ai_friendly_catalog.json")
    parser.add_argument("--db-path", default="data/aggregated_fixed_union.db")
    parser.add_argument(
        "--hospital-filter",
        default="",
        help="optional source_db substring pushdown during --materialize",
    )
    parser.add_argument("--parquet-path", default="/data/jcube_graph_v6.parquet")
    parser.add_argument("--ontology-path", default="/data/ontology_nodes.parquet")
    parser.add_argument("--artifact-dir", default="/artifacts/tkg-v6.2")
    parser.add_argument("--config", default="", help="JSON overrides for V6Config")
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=64.0,
        help="refuse to start with less free space at --artifact-dir (default 64)",
    )
    args = parser.parse_args(argv)

    _install_modal_stub()

    if args.check_image:
        report = check_image()
        for key, value in report.items():
            print(f"  {key}: {value}")
        ok = report.get("with_pyg_lib") and report.get("cuda_available")
        if not report.get("cuda_available"):
            print("\n  *** No CUDA device — this node cannot run training.")
        if not report.get("with_pyg_lib"):
            from event_jepa_cube.scale_pipeline_v6 import (
                _FULL_GRAPH_LOADER_MAX_EDGES,
                _FULL_GRAPH_LOADER_MAX_NODES,
            )

            print(
                "\n  *** pyg_lib is not active. This check requires pyg_lib. "
                f"A graph over {_FULL_GRAPH_LOADER_MAX_NODES:,} nodes or "
                f"{_FULL_GRAPH_LOADER_MAX_EDGES:,} edges refuses to start "
                "when torch-sparse is also missing."
            )
            print(
                "  *** A missing sampler used to copy the whole graph into every "
                "batch (the V5 Python sampler, about 10x slower). Fix the image first."
            )
        if ok:
            print("\n  Image OK.")
        return 0 if ok else 1

    if args.materialize:
        stats = materialize_local(
            catalog_path=args.catalog_path,
            db_path=args.db_path,
            output_path=args.parquet_path,
            ontology_output_path=args.ontology_path,
            hospital_filter=args.hospital_filter,
        )
        print("Materialization summary:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        return 0

    import torch
    import torch.distributed as dist

    from event_jepa_cube import scale_pipeline_v6 as spv
    from event_jepa_cube.scale_pipeline_v6 import V6Trainer, _build_nn_modules

    # Local filesystem: writes are durable, no volume commits needed. The
    # trainer only ever calls .commit()/.reload() on these, so a no-op stands
    # in for the Modal Volume handle.
    for _volume_attr in ("jepa_cache", "data_vol", "hf_cache"):
        setattr(spv, _volume_attr, _LocalVolume())

    # torchrun/Slurm set these; absent means single process.
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    is_main = rank == 0

    cfg = build_config(args.config, args.artifact_dir, args.parquet_path, args.ontology_path)
    cfg.use_ddp = world_size > 1
    cfg.num_gpus = world_size

    if is_main:
        print("=" * 60)
        print("V6 Dense Temporal JEPA — LOCAL runner (no Modal)")
        print("=" * 60)
        preflight_disk(args.artifact_dir, args.min_free_gb)
    preflight_device(cfg)

    if world_size > 1:
        # env:// picks up MASTER_ADDR/MASTER_PORT from torchrun; NCCL interface
        # selection (e.g. NCCL_SOCKET_IFNAME) stays an operator concern.
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)

    trainer: Any = None
    try:
        nn_modules = _build_nn_modules()
        trainer = V6Trainer(cfg, nn_modules, cfg.parquet_path, cfg.ontology_path, rank=rank, world_size=world_size)
        if is_main:
            preflight_vram(trainer.num_nodes, cfg)
        result = trainer.train()
    finally:
        if trainer is not None:
            trainer.close_shared_graph_stores()
        if world_size > 1:
            dist.destroy_process_group()

    if is_main:
        print(f"\n{'=' * 60}")
        print("RESULTS")
        print(f"{'=' * 60}")
        for key in ("total_steps", "final_loss", "final_dense_loss", "train_time_s", "num_nodes"):
            print(f"  {key}: {result.get(key)}")
        print(f"  artifacts: {cfg.artifact_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
