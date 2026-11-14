#!/usr/bin/env python3
"""Measure native setup including Arrow transfers; never runs hospital training.

Example: PYTHONPATH=. .venv/bin/python scripts/benchmark_native_graph.py \
  --hospital-parquet data/jcube_graph_v6_gho_bradesco.parquet --output /tmp/native.json
The optional real-data slice is private and deleted when the benchmark exits.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from event_jepa_cube import native_graph
from event_jepa_cube.scale_pipeline_v7 import (
    GraphTensors,
    V7Config,
    V7Trainer,
    lcg_normal,
    lcg_uniform_signed,
)
from event_jepa_cube.v7_benchmark import configure_benchmark


def mode(native: bool) -> None:
    """Select the implementation, leaving all algorithm settings untouched."""
    if native:
        os.environ.pop("JCUBE_NO_RUST", None)
    else:
        os.environ["JCUBE_NO_RUST"] = "1"


def digest(*tensors: torch.Tensor) -> str:
    result = hashlib.sha256()
    for tensor in tensors:
        result.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def compare(name, operation, signature, repeats):
    """Alternate order between repeats; conversion and validation are timed."""
    times = {"python": [], "rust": []}
    signatures = {"python": [], "rust": []}
    for repeat in range(repeats):
        for native in [False, True] if repeat % 2 == 0 else [True, False]:
            mode(native)
            gc.collect()
            started = time.perf_counter()
            value = operation()
            elapsed = time.perf_counter() - started
            key = "rust" if native else "python"
            times[key].append(elapsed)
            signatures[key].append(signature(value))
            del value
    if len({value for group in signatures.values() for value in group}) != 1:
        raise AssertionError(f"{name}: native and reference output bytes differ")
    result = {
        "name": name,
        "seconds": times,
        "python_median_s": statistics.median(times["python"]),
        "rust_median_s": statistics.median(times["rust"]),
        "output_sha256": signatures["rust"][0],
        "trial_output_sha256": signatures,
    }
    result["speedup"] = result["python_median_s"] / result["rust_median_s"]
    print(json.dumps(result), flush=True)
    return result


def setup_signature(value) -> str:
    trainer, full, validation, test = value
    return digest(
        *trainer.model.state_dict().values(),
        trainer.graph.identity_keys,
        trainer.graph.indptr,
        trainer.graph.indices,
        trainer.graph.nbr_rel,
        trainer.graph.nbr_time,
        full.edge_src,
        validation.edge_src,
        test.edge_src,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=65536 * 64)
    parser.add_argument("--identities", type=int, default=500000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hospital-parquet", default="")
    parser.add_argument("--rows", type=int, default=1000000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if min(args.samples, args.identities, args.repeats, args.threads, args.rows) < 1:
        parser.error("benchmark sizes and thread counts must be positive")
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)
    mode(True)
    backend = native_graph.backend_info()
    if backend["engine"] != "rust-graph-v1":
        parser.error("build the pinned release Rust library before benchmarking")
    lcg_normal(64, 42)  # resolve library/Rayon/Arrow startup outside measured trials
    rows = []
    for normal in (True, False):
        operation = lcg_normal if normal else lcg_uniform_signed
        rows.append(
            compare(
                "normal_init" if normal else "uniform_init",
                lambda operation=operation: operation(args.samples, 42),
                lambda tensor: digest(tensor),
                args.repeats,
            )
        )
    ids = [f"benchmark-source/patient/{index}" for index in range(args.identities)]
    empty = torch.zeros(0, dtype=torch.int64)
    rows.append(
        compare(
            "stable_identity_keys",
            lambda: GraphTensors(ids, empty, empty, empty, None).identity_keys,
            lambda tensor: digest(tensor),
            args.repeats,
        )
    )
    with tempfile.TemporaryDirectory(prefix="jcube-setup-benchmark-") as scratch:
        scratch = Path(scratch)
        warm = scratch / "warm.parquet"
        pq.write_table(pa.table({"subject_id": ["a", "b", "c"], "object_id": ["b", "c", "a"]}), warm)
        cfg = V7Config(latent_dim=64, codebook_size=65536, device="cpu", artifact_dir=str(scratch / "art"))
        mode(True)
        V7Trainer(V7Config(artifact_dir=str(scratch / "warm")), str(warm), "")
        if args.hospital_parquet:
            batch = next(pq.ParquetFile(args.hospital_parquet).iter_batches(batch_size=args.rows))
            data = scratch / "hospital-slice.parquet"
            pq.write_table(pa.Table.from_batches([batch]), data)
            del batch
        else:
            data = warm

        def setup():
            trainer = V7Trainer(cfg, str(data), "")
            full, validation, test = configure_benchmark(trainer)
            return trainer, full, validation, test

        rows.append(compare("benchmark_setup_no_feature_encoding", setup, setup_signature, args.repeats))
    mode(True)
    report = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": str(torch.__version__),
        "backend": backend,
        "threads": args.threads,
        "samples": args.samples,
        "identities": args.identities,
        "setup_input_rows": args.rows if args.hospital_parquet else 3,
        "repeats": args.repeats,
        "feature_encoding": "excluded",
        "results": rows,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
