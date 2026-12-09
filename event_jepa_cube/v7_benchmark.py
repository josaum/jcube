"""Validation-selected V7 completion experiments; deliberately not forecasting.

Run with ``python -m event_jepa_cube.v7_benchmark --help``. The existing V7
experiment remains available. This protocol isolates unordered endpoint pairs,
uses only training positives in the training negative filter, and reserves test
edges until the validation-selected state has been restored. Ranking uses the
same relation/time score as the loss, in both directions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .native_graph import backend_info as native_graph_info
from .scale_pipeline_v7 import GraphTensors, V7Config, V7Trainer, subset_graph

PROTOCOL = "v7-pair-disjoint-completion-v2"


def completion_split(graph: GraphTensors, seed: int) -> tuple[torch.Tensor, ...]:
    """70/15/15 split by unordered pair; duplicates/reciprocals stay together.

    Stable node IDs are assumed (the loader sorts them). Sorting unique pair
    keys before seeded shuffling makes the partition invariant to edge order.
    This uses O(E) CPU space and rejects fewer than three distinct pairs.
    """
    src = graph.edge_src.cpu().to(torch.int64)
    dst = graph.edge_dst.cpu().to(torch.int64)
    keys = torch.minimum(src, dst) * graph.num_nodes + torch.maximum(src, dst)
    pairs, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    count = pairs.numel()
    if count < 3:
        raise ValueError("benchmark requires at least three distinct endpoint pairs")
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    hold = max(1, int(count * 0.15))
    assignment = torch.zeros(count, dtype=torch.int64)
    assignment[order[:hold]] = 1
    assignment[order[hold : 2 * hold]] = 2
    return tuple(torch.where(assignment[inverse] == part)[0] for part in range(3))


def configure_benchmark(trainer: V7Trainer) -> tuple[GraphTensors, GraphTensors, GraphTensors]:
    """Use the pair partition, leaving the frozen ontology/model intact.

    A benchmark-aware constructor prepares only the training CSR and keeps
    full/validation/test lightweight on CPU so large graphs fit in 24 GiB VRAM.
    The fallback retains compatibility with existing callers that initialized a
    legacy trainer before requesting the completion benchmark.
    """
    if trainer.completion_partitions is None:
        full = trainer.observed
        train_idx, val_idx, test_idx = completion_split(full, trainer.cfg.seed)
        train = subset_graph(full, train_idx, build_csr=True).to(trainer.device)
        validation = subset_graph(full, val_idx, build_csr=False)
        test = subset_graph(full, test_idx, build_csr=False)
    else:
        full, validation, test = trainer.completion_partitions
        train = trainer.graph
    trainer.graph = train
    trainer.holdout = validation
    # V7 link_loss uses observed to reject negatives. Never expose held-out labels.
    trainer.observed = train
    return full, validation, test


def ranking_metrics(positive: torch.Tensor, negative: torch.Tensor) -> dict[str, float]:
    """Tie-aware sampled ranks (average optimistic/pessimistic rank)."""
    if negative.ndim != 2 or positive.numel() != negative.shape[0] or negative.shape[1] < 1:
        raise ValueError("need one positive and at least one negative per query")
    if not torch.isfinite(positive).all() or not torch.isfinite(negative).all():
        raise ValueError("non-finite ranking scores")
    ranks = 1 + 0.5 * ((negative > positive[:, None]).sum(1) + (negative >= positive[:, None]).sum(1))
    return {
        "mrr": float((1.0 / ranks).mean()),
        "hits_at_1": float((ranks <= 1).float().mean()),
        "hits_at_3": float((ranks <= 3).float().mean()),
        "hits_at_10": float((ranks <= 10).float().mean()),
    }


def evaluate_ranking(
    trainer: V7Trainer,
    edges: GraphTensors,
    full: GraphTensors,
    *,
    negatives: int = 100,
    max_edges: int = 512,
    eval_cache: dict[str, dict[tuple[int, bool], torch.Tensor]] | None = None,
) -> dict[str, float | int]:
    """Fixed, unique negatives from training relation-role pools, both sides.

    Evaluation filters other known positives of the query relation (any time).
    Full positives are used here only, never for gradients. Pools are empirical
    relation-role domains, not asserted ontology types. Small/exhausted pools
    are reported; varying candidate counts make cross-dataset MRR incomparable.
    """
    if negatives < 1 or max_edges < 1:
        raise ValueError("negatives and max_edges must be positive")
    if eval_cache is None:
        pools: dict[tuple[int, bool], torch.Tensor] = {}
        popularity: dict[tuple[int, bool], torch.Tensor] = {}
        blocked: dict[tuple[int, bool], torch.Tensor] = {}
    else:
        pools = eval_cache.setdefault("pools", {})
        popularity = eval_cache.setdefault("popularity", {})
        blocked = eval_cache.setdefault("blocked", {})
    train = trainer.graph
    was_training = trainer.model.training
    trainer.model.eval()
    totals = dict.fromkeys(("mrr", "hits_at_1", "hits_at_3", "hits_at_10"), 0.0)
    baseline_mrr = 0.0
    queries = dropped = candidate_count = 0
    rng = torch.Generator().manual_seed(trainer.cfg.seed + 12345)
    selected = torch.randperm(edges.n_edges, generator=rng)[:max_edges].tolist()
    try:
        with torch.no_grad():
            for index in selected:
                relation = int(edges.edge_rel[index])
                timestamp = edges.edge_time[index].reshape(1)
                for reverse in (False, True):
                    source = edges.edge_dst if reverse else edges.edge_src
                    destination = edges.edge_src if reverse else edges.edge_dst
                    anchor, truth = int(source[index]), int(destination[index])
                    key = (relation, reverse)
                    if key not in pools:
                        role = train.edge_src if reverse else train.edge_dst
                        pool, counts = torch.unique(
                            role[train.edge_rel == relation].to(torch.int64), return_counts=True
                        )
                        pools[key], popularity[key] = pool.cpu(), counts.cpu()
                        full_src = full.edge_dst if reverse else full.edge_src
                        full_dst = full.edge_src if reverse else full.edge_dst
                        mask = full.edge_rel == relation
                        blocked[key] = torch.unique(
                            full_src[mask].to(torch.int64) * full.num_nodes + full_dst[mask].to(torch.int64)
                        ).cpu()
                    candidates = pools[key]
                    # Bound draws by the requested evaluation budget, not graph N.
                    # Small pools are exhaustive; large pools use unique proposals.
                    if candidates.numel() > negatives * 8:
                        proposals = torch.randint(candidates.numel(), (negatives * 8,), generator=rng)
                        candidates = candidates[torch.unique(proposals)]
                    pair_keys = anchor * full.num_nodes + candidates
                    known = blocked[key]
                    slots = torch.searchsorted(known, pair_keys).clamp(max=known.numel() - 1)
                    forbidden = (known[slots] == pair_keys) | (candidates == anchor) | (candidates == truth)
                    candidates = candidates[~forbidden]
                    if not candidates.numel():
                        dropped += 1
                        continue
                    draw = torch.randperm(candidates.numel(), generator=rng)[:negatives]
                    candidates = candidates[draw].to(trainer.device)
                    ids = torch.tensor([anchor, truth], device=trainer.device)
                    z = F.normalize(trainer.embed(ids, trainer.cfg.seed + 10000, ids.flip(0)), dim=-1)
                    other = F.normalize(trainer.embed(candidates, trainer.cfg.seed + 10000), dim=-1)
                    weight = trainer.model.relation_weight(
                        torch.tensor([relation], device=trainer.device), timestamp.to(trainer.device)
                    )[0]
                    query = z[0] * weight
                    metrics = ranking_metrics((query * z[1]).sum().reshape(1), (other @ query).reshape(1, -1))
                    # Train-only endpoint frequency baseline, with identical candidates.
                    scored_ids = torch.cat([torch.tensor([truth]), candidates.cpu()])
                    pool = pools[key]
                    positions = torch.searchsorted(pool, scored_ids).clamp(max=pool.numel() - 1)
                    frequencies = torch.where(pool[positions] == scored_ids, popularity[key][positions], 0).float()
                    baseline_mrr += ranking_metrics(frequencies[:1], frequencies[1:].reshape(1, -1))["mrr"]
                    for name, value in metrics.items():
                        totals[name] += value
                    queries += 1
                    candidate_count += candidates.numel()
    finally:
        trainer.model.train(was_training)
    if queries == 0:
        raise ValueError("no evaluable ranking queries: relation-role candidate pools are exhausted")
    return {
        **{key: value / queries for key, value in totals.items()},
        "queries": queries,
        "dropped_queries": dropped,
        "mean_negatives": candidate_count / queries,
        "requested_negatives": negatives,
        "popularity_baseline_mrr": baseline_mrr / queries,
    }


def atomic_save(payload: object, target: Path) -> None:
    """Atomic replacement on the destination filesystem; preserve last good file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.name + ".", dir=target.parent)
    os.close(fd)
    try:
        torch.save(payload, name)
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)


def file_digest(path: str) -> str:
    """Streaming SHA256; checkpoint identity includes exact input bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint(path: Path, contract: dict[str, Any]) -> dict[str, Any]:
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    if state["contract"] != contract:
        raise ValueError(f"{path.name} data, configuration or evaluation protocol mismatch")
    history = state["history"]
    if (
        not history
        or state["epoch"] != len(history)
        or [row["epoch"] for row in history] != list(range(1, state["epoch"] + 1))
        or state["total_steps"] != sum(row["steps"] for row in history)
        or any(not math.isfinite(row["validation"]["mrr"]) for row in history)
    ):
        raise ValueError(f"{path.name} has inconsistent training history")
    winner = max(history, key=lambda row: row["validation"]["mrr"])
    if state["best_mrr"] != winner["validation"]["mrr"] or state["stale"] != state["epoch"] - winner["epoch"]:
        raise ValueError(f"{path.name} has inconsistent validation selection")
    return state


def _resume_checkpoint(latest: Path, best: Path, contract: dict[str, Any], epochs: int) -> dict[str, Any]:
    if not best.is_file():
        raise ValueError("resume requires the validation-selected benchmark_best.pt")
    selected = _load_checkpoint(best, contract)
    if selected["stale"] != 0:
        raise ValueError("benchmark_best.pt is not a validation-selected checkpoint")
    state = _load_checkpoint(latest, contract) if latest.is_file() else selected
    older, newer = sorted((state, selected), key=lambda item: item["epoch"])
    if (
        older["history"] != newer["history"][: older["epoch"]]
        or older["initial_validation"] != newer["initial_validation"]
    ):
        raise ValueError("latest and selected-best checkpoint histories mismatch")
    # Best is published first. A complete newer best can survive interruption
    # before latest is replaced, including the first epoch of a fresh run.
    if selected["epoch"] > state["epoch"]:
        state = selected
    winner = max(state["history"], key=lambda row: row["validation"]["mrr"])
    if selected["epoch"] != winner["epoch"]:
        raise ValueError("benchmark_best.pt does not match the latest validation selection")
    if epochs < state["epoch"]:
        raise ValueError("resume epoch budget is smaller than the completed checkpoint epoch")
    if not latest.is_file() or selected["epoch"] > older["epoch"]:
        atomic_save(state, latest)
    return state


def run_benchmark(
    cfg: V7Config,
    parquet_path: str,
    ontology_path: str,
    *,
    negatives: int = 100,
    max_edges: int = 512,
    patience: int = 5,
    resume: bool = False,
    max_steps_per_epoch: int = 0,
) -> dict[str, object]:
    """Train, select by validation MRR, then score the test set once.

    Checkpoints are at epoch boundaries: optimizer, epoch, step and config are
    saved. Epoch shuffles derive from (seed, epoch); V7 draws derive from step.
    Resuming extends the epoch budget but requires matching data/hyperparameters.
    Single-process only: V7 has no DDP synchronization.
    """
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("V7 benchmark is single-process; torchrun would duplicate unsynchronized training")
    if cfg.epochs < 1 or cfg.batch_size < 1 or patience < 1 or negatives < 1 or max_edges < 1:
        raise ValueError("epochs, batch_size, patience and evaluation sizes must be positive")
    if max_steps_per_epoch < 0:
        raise ValueError("max_steps_per_epoch must be nonnegative")
    run_started = time.monotonic()
    cfg = replace(cfg)
    identity = {"edges_sha256": file_digest(parquet_path), "ontology_sha256": file_digest(ontology_path)}
    trainer = V7Trainer(cfg, parquet_path, ontology_path, completion_split=completion_split)
    full, validation, test = configure_benchmark(trainer)
    directory = Path(cfg.artifact_dir)
    latest, best = directory / "benchmark_latest.pt", directory / "benchmark_best.pt"
    config = asdict(cfg)
    config.pop("epochs")
    config.pop("device")
    config.pop("artifact_dir")
    contract = {
        "protocol": PROTOCOL,
        "source_sha256": {
            name: file_digest(str(Path(__file__).with_name(name)))
            for name in ("identity.py", "native_graph.py", "scale_pipeline_v7.py", "v7_benchmark.py")
        },
        **identity,
        "config": config,
        "torch_version": str(torch.__version__),
        "negatives": negatives,
        "max_edges": max_edges,
        "patience": patience,
        "max_steps_per_epoch": max_steps_per_epoch,
        "native_graph": native_graph_info(),
        "hash_embedding_backend": "weighted-bag" if trainer.model.uses_fused_hash_embedding else "gather-sign-sum",
    }
    epoch = stale = 0
    best_mrr = -math.inf
    history = []
    initial_validation = None
    if resume:
        state = _resume_checkpoint(latest, best, contract, cfg.epochs)
        trainer.model.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.total_steps = state["total_steps"]
        epoch, stale, best_mrr = state["epoch"], state["stale"], state["best_mrr"]
        history = state["history"]
        initial_validation = state["initial_validation"]
    elif latest.exists() or best.exists():
        raise FileExistsError("benchmark artifacts already exist; choose a new artifact directory or --resume")
    eval_cache: dict[str, dict[tuple[int, bool], torch.Tensor]] = {}
    if initial_validation is None:
        initial_validation = evaluate_ranking(
            trainer, validation, full, negatives=negatives, max_edges=max_edges, eval_cache=eval_cache
        )
    print(
        json.dumps({"phase": "ready", "train_edges": trainer.graph.n_edges, "initial_validation": initial_validation}),
        flush=True,
    )
    started = time.monotonic()
    while epoch < cfg.epochs and stale < patience:
        trainer.model.train()
        order = torch.randperm(trainer.graph.n_edges, generator=torch.Generator().manual_seed(cfg.seed + epoch))
        if max_steps_per_epoch:
            order = order[: max_steps_per_epoch * cfg.batch_size]
        losses = []
        for start in range(0, order.numel(), cfg.batch_size):
            stats = trainer._edge_step(order[start : start + cfg.batch_size])
            if not math.isfinite(stats["loss"]):
                raise FloatingPointError("non-finite training loss")
            losses.append(stats["loss"])
        epoch += 1
        metrics = evaluate_ranking(
            trainer, validation, full, negatives=negatives, max_edges=max_edges, eval_cache=eval_cache
        )
        row = {
            "epoch": epoch,
            "loss": sum(losses) / len(losses),
            "validation": metrics,
            "edge_exposures": int(order.numel()),
            "steps": len(losses),
        }
        history.append(row)
        improved = metrics["mrr"] > best_mrr
        stale = 0 if improved else stale + 1
        best_mrr = max(best_mrr, float(metrics["mrr"]))
        state = {
            "contract": contract,
            "model": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "epoch": epoch,
            "total_steps": trainer.total_steps,
            "best_mrr": best_mrr,
            "stale": stale,
            "history": history,
            "initial_validation": initial_validation,
            "torch_version": str(torch.__version__),
        }
        if improved:
            atomic_save(state, best)
        atomic_save(state, latest)
        print(json.dumps(row, allow_nan=False), flush=True)
    selected = _load_checkpoint(best, contract)
    winner = max(history, key=lambda row: row["validation"]["mrr"])
    if selected["epoch"] != winner["epoch"] or selected["history"] != history[: selected["epoch"]]:
        raise ValueError("selected-best checkpoint does not match the completed training history")
    trainer.model.load_state_dict(selected["model"])
    result = {
        "protocol": PROTOCOL,
        "task": "completion_not_forecasting",
        "identity": identity,
        "train_edges": trainer.graph.n_edges,
        "validation_edges": validation.n_edges,
        "test_edges": test.n_edges,
        "best_epoch": selected["epoch"],
        "best_validation_mrr": best_mrr,
        "completed_epochs": epoch,
        "test": evaluate_ranking(trainer, test, full, negatives=negatives, max_edges=max_edges),
        "elapsed_seconds": time.monotonic() - started,
        "device": str(trainer.device),
        "parameter_bytes": trainer.parameter_nbytes(),
        "history": history,
        "initial_validation": initial_validation,
        "native_graph": native_graph_info(),
        "hash_embedding_backend": "weighted-bag" if trainer.model.uses_fused_hash_embedding else "gather-sign-sum",
        "max_steps_per_epoch": max_steps_per_epoch,
        "edge_exposures": sum(row["edge_exposures"] for row in history),
        "total_elapsed_seconds": time.monotonic() - run_started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(trainer.device)
        if trainer.device.type == "cuda"
        else 0,
    }
    (directory / "benchmark_report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    """CLI for the validation-selected lab experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-path", required=True)
    parser.add_argument("--ontology-path", required=True)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--hospital-filter", default="")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", default="{}")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    blob = json.loads(args.config)
    options = {
        name: blob.pop(name)
        for name in ("eval_negatives", "eval_max_edges", "patience", "max_steps_per_epoch")
        if name in blob
    }
    for name in ("pipeline", "benchmark"):
        blob.pop(name, None)
    cfg = V7Config(
        **{
            "batch_size": 512,
            **blob,
            "artifact_dir": args.artifact_dir,
            "hospital_filter": args.hospital_filter,
            "epochs": args.epochs,
            "device": args.device,
        }
    )
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu only for local verification")
    if cfg.train_seconds:
        parser.error("benchmark uses epoch-boundary checkpoints; set train_seconds=0")
    result = run_benchmark(
        cfg,
        args.parquet_path,
        args.ontology_path,
        negatives=options.get("eval_negatives", 100),
        max_edges=options.get("eval_max_edges", 512),
        patience=options.get("patience", 5),
        resume=args.resume,
        max_steps_per_epoch=options.get("max_steps_per_epoch", 0),
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
