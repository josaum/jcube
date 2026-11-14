#!/usr/bin/env python3
"""One isolated, timed hospital pilot; use identical arguments for each backend.

The benchmark's objective, sampling, evaluation and checkpoint protocol are
unchanged. A separate process per trial includes native-library startup. Cache
warming and profiled trials must be excluded from matched speed summaries.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import io
import json
import os
import pstats
import statistics
import time
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("python", "rust"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--ontology", required=True)
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.backend == "python":
        os.environ["JCUBE_NO_RUST"] = "1"
    else:
        os.environ.pop("JCUBE_NO_RUST", None)
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)

    import torch

    from event_jepa_cube import native_graph
    from event_jepa_cube import scale_pipeline_v7 as pipeline
    from event_jepa_cube import v7_benchmark as benchmark

    torch.set_num_threads(args.threads)
    if not torch.cuda.is_available():
        raise RuntimeError("this experiment requires the lab CUDA device")
    torch.cuda.reset_peak_memory_stats()
    backend = native_graph.backend_info()
    expected = "rust-graph-v1" if args.backend == "rust" else "python-reference"
    if backend["engine"] != expected:
        raise RuntimeError(f"requested {expected}, loaded {backend}")
    blob = json.loads(Path(args.config).read_text())
    for name in ("pipeline", "benchmark", "max_steps_per_epoch"):
        blob.pop(name, None)
    options = {name: blob.pop(name) for name in ("eval_negatives", "eval_max_edges", "patience")}
    cfg = pipeline.V7Config(
        **{
            **blob,
            "seed": args.seed,
            "epochs": args.epochs,
            "device": "cuda",
            "artifact_dir": args.artifacts,
            "bge_cache_dir": args.feature_cache,
            "require_native_graph": args.backend == "rust",
        }
    )
    samples: dict[str, list[float]] = defaultdict(list)
    originals = []
    initial = {}

    def state_hash(state: dict) -> str:
        digest = hashlib.sha256()
        for name, value in sorted(state.items()):
            digest.update(str((name, tuple(value.shape), value.dtype)).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def instrument(owner, name, category, *, after=None):
        original = getattr(owner, name)
        originals.append((owner, name, original))

        def measured(*pos, **kw):
            start = time.perf_counter()
            try:
                result = original(*pos, **kw)
            finally:
                samples[category].append(time.perf_counter() - start)
            if after is not None:
                after(*pos)
            return result

        setattr(owner, name, measured)

    def initialized(trainer, *_):
        start = time.perf_counter()
        initial["model_sha256"] = state_hash(trainer.model.state_dict())
        initial["artifact_dir"] = trainer.cfg.artifact_dir
        samples["audit_initial_state_hash"].append(time.perf_counter() - start)

    instrument(pipeline.V7Trainer, "__init__", "trainer_init", after=initialized)
    instrument(pipeline, "load_graph", "load_graph_nested")
    instrument(pipeline, "project_frozen_bge", "project_ontology_nested")
    instrument(benchmark, "configure_benchmark", "partition")
    instrument(benchmark, "evaluate_ranking", "evaluation")
    instrument(pipeline.V7Trainer, "_edge_step", "optimizer_steps")
    instrument(benchmark, "atomic_save", "checkpoint_write")
    instrument(benchmark, "file_digest", "input_and_source_hashes")
    profiler = cProfile.Profile() if args.profile else None
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        if profiler:
            profiler.enable()
        result = benchmark.run_benchmark(
            cfg,
            args.parquet,
            args.ontology,
            negatives=options["eval_negatives"],
            max_edges=options["eval_max_edges"],
            patience=options["patience"],
            max_steps_per_epoch=args.steps,
        )
        torch.cuda.synchronize()
        benchmark_wall = time.perf_counter() - start
    finally:
        if profiler:
            profiler.disable()
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    if profiler:
        profiler.dump_stats(str(target.with_suffix(".prof")))
        text = io.StringIO()
        pstats.Stats(profiler, stream=text).sort_stats("cumulative").print_stats(60)
        target.with_suffix(".profile.txt").write_text(text.getvalue())
    selected_path = Path(initial["artifact_dir"]) / "benchmark_best.pt"
    selected = torch.load(selected_path, map_location="cpu", weights_only=True)
    phases = {
        name: {
            "calls": len(values),
            "total_s": sum(values),
            "median_s": statistics.median(values),
        }
        for name, values in samples.items()
    }
    report = {
        "schema": "jcube.hospital-backend-pilot.v1",
        "backend": backend,
        "seed": args.seed,
        "profiled": args.profile,
        "threads": args.threads,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "benchmark_wall_s": benchmark_wall,
        "timing_scope": (
            "run_benchmark including hashing, setup, cache reads, training, evaluation, "
            "checkpoint IO and report write; excludes interpreter/imports and final audit hash"
        ),
        "phases": phases,
        "phase_note": "nested load_graph/projection are part of trainer_init; do not sum nested and parent times",
        "initial_model_sha256": initial["model_sha256"],
        "selected_model_sha256": state_hash(selected["model"]),
        "selected_checkpoint": str(selected_path),
        "config": selected["contract"]["config"],
        "source_sha256": selected["contract"]["source_sha256"],
        "result": result,
    }
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "phase": "timed_pilot_complete",
                "seed": args.seed,
                "backend": backend["engine"],
                "wall_s": benchmark_wall,
                "test_mrr": result["test"]["mrr"],
                "phase_totals_s": {name: value["total_s"] for name, value in phases.items()},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
