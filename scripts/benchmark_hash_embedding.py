#!/usr/bin/env python3
"""Compare reference and fused hash lookups from immutable full-run checkpoints.

CUDA and the Rust graph library are required. Both variants restore the same
CPU-owned checkpoint before each trial. Warmup/profiling is excluded from
reported step timings. --full-pass measures every training edge once per
variant; the default uses three alternating-order 256-step trials.
"""

import argparse
import copy
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from event_jepa_cube.scale_pipeline_v7 import V7Config, V7Trainer
from event_jepa_cube.v7_benchmark import completion_split, configure_benchmark, evaluate_ranking


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--full-pass", action="store_true")
    p.add_argument("--baseline-root", default="/baseline")
    p.add_argument("--output-dir", default="/workspace")
    a = p.parse_args()
    r = Path(a.output_dir)
    baseline = Path(a.baseline_root)
    r.mkdir(parents=True, exist_ok=True)
    blob = json.loads((baseline / "full-config.json").read_text())
    for k in ("pipeline", "benchmark", "patience", "max_steps_per_epoch", "eval_max_edges", "eval_negatives"):
        blob.pop(k, None)
    cfg = V7Config(
        **{
            **blob,
            "artifact_dir": str(r / "artifacts/compare"),
            "device": "cuda",
            "seed": 42,
            "bge_cache_dir": str(baseline / "features"),
            "require_native_graph": True,
        }
    )
    torch.set_num_threads(4)
    t = V7Trainer(
        cfg,
        str(baseline / "data/jcube_graph_v6_gho_bradesco.parquet"),
        str(baseline / "data/ontology_nodes.parquet"),
        completion_split=completion_split,
    )
    full, val, test = configure_benchmark(t)
    latest = torch.load(
        baseline / "artifacts/full-seed42-GHO-BRADESCO/benchmark_latest.pt", map_location="cpu", weights_only=True
    )
    best = torch.load(
        baseline / "artifacts/full-seed42-GHO-BRADESCO/benchmark_best.pt", map_location="cpu", weights_only=True
    )
    metrics = {}
    for mode in (False, True):
        t.model.fused_hash_embedding = mode
        t.model.load_state_dict(best["model"])
        metrics[str(mode)] = evaluate_ranking(t, test, full, negatives=100, max_edges=256)
    print(json.dumps({"phase": "selected_test_parity", "metrics": metrics}), flush=True)
    count = t.graph.n_edges if a.full_pass else 512 * (256 + 8)
    order = torch.randperm(t.graph.n_edges, generator=torch.Generator().manual_seed(56))[:count].to("cuda")
    rows = []
    states = {}
    saved_steps = {k: v["step"].clone() for k, v in latest["optimizer"]["state"].items()}
    for rep in range(1 if a.full_pass else 3):
        for mode in [False, True] if rep % 2 == 0 else [True, False]:
            t.model.fused_hash_embedding = mode
            t.model.load_state_dict(latest["model"])
            # load_state_dict may retain CPU step tensors by reference. Clone
            # the whole state so one trial cannot advance the next trial's clock.
            t.optimizer.load_state_dict(copy.deepcopy(latest["optimizer"]))
            start_steps = sorted({float(v["step"]) for v in t.optimizer.state.values()})
            t.total_steps = latest["total_steps"]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if not a.full_pass:
                for start in range(0, 512 * 8, 512):
                    t._edge_step(order[start : start + 512])
            torch.cuda.synchronize()
            s = time.perf_counter()
            losses = []
            for start in range(0 if a.full_pass else 512 * 8, count, 512):
                losses.append(t._edge_step(order[start : start + 512])["loss"])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - s
            assert all(torch.equal(v, latest["optimizer"]["state"][k]["step"]) for k, v in saved_steps.items())
            optimizer_hash = hashlib.sha256()
            for key, value in sorted(t.optimizer.state_dict()["state"].items()):
                for name, tensor in sorted(value.items()):
                    optimizer_hash.update(str((key, name)).encode())
                    optimizer_hash.update(tensor.detach().cpu().numpy().tobytes())
            state = {k: v.detach().cpu().clone() for k, v in t.model.state_dict().items()}
            states[str(mode)] = state
            h = hashlib.sha256()
            for k, v in sorted(state.items()):
                h.update(k.encode())
                h.update(v.numpy().tobytes())
            row = {
                "repeat": rep,
                "fused": mode,
                "seconds": elapsed,
                "steps": len(losses),
                "edge_exposures": count if a.full_pass else 512 * 256,
                "first_loss": losses[0],
                "last_loss": losses[-1],
                "mean_loss": statistics.mean(losses),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "model_sha256": h.hexdigest(),
                "optimizer_start_steps": start_steps,
                "optimizer_sha256": optimizer_hash.hexdigest(),
            }
            if a.full_pass:
                row["validation"] = evaluate_ranking(t, val, full, negatives=100, max_edges=256)
            rows.append(row)
            print(json.dumps({"phase": "timed_block", **row}), flush=True)
    diff = {
        k: float((v - states["True"][k]).abs().max())
        for k, v in states["False"].items()
        if v.is_floating_point() and v.numel()
    }
    result = {
        "full_pass": a.full_pass,
        "rows": rows,
        "selected_test": metrics,
        "max_parameter_abs_difference": max(diff.values()),
        "state_exact": all(torch.equal(v, states["True"][k]) for k, v in states["False"].items()),
        "checkpoint_optimizer_pristine": True,
        "optimizer_state_exact": rows[-1]["optimizer_sha256"] == rows[-2]["optimizer_sha256"],
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
    }
    (r / ("full-pass-comparison.json" if a.full_pass else "step-comparison.json")).write_text(
        json.dumps(result, indent=2)
    )
    if not a.full_pass:
        t.model.fused_hash_embedding = True
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True
        ) as prof:
            for start in range(0, 512 * 8, 512):
                t._edge_step(order[start : start + 512])
                prof.step()
        (r / "fused-operators.txt").write_text(
            prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=35)
        )
    print(
        json.dumps(
            {
                "phase": "comparison_complete",
                "exact": result["state_exact"],
                "max_difference": result["max_parameter_abs_difference"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
