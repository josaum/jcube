"""Small single-thread CPU timing of identical 32-coordinate latent inputs."""

import platform
import time

import numpy as np
import pyarrow as pa
import torch
from arrow_adapter import predict_arrow
from evaluate import decision
from model import correction
from sed11.common import ROOT, put
from sed13.operator import operands
from train import S


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    d = decision()
    choice = d["choices"]["ordered"]
    with np.load(S / "fits" / f"ordered-{choice['regularizer']}-{choice['seed']}.npz") as f:
        weights = torch.from_numpy(f["weights"].astype("float32"))
    size = 512
    states = [torch.from_numpy(np.load(S / f"E-{n}.npy").reshape(-1, 576)[:size].copy()) for n in ("h10", "h20", "h30")]
    prepared = (*operands(*states), states[2], None)
    columns = {"node_id": [f"sample-{i}" for i in range(size)]}
    for name, value in zip(("h10", "h20", "h30"), states, strict=True):
        columns[name] = pa.FixedSizeListArray.from_arrays(pa.array(value.numpy().reshape(-1)), 576)
    arrow = pa.table(columns)

    def compute(topology):
        return correction(prepared, weights, topology, choice["seed"])[0]

    def arrow_compute():
        return predict_arrow(arrow, weights, "ordered", choice["seed"])

    operations = {
        "ordered": lambda: compute("ordered"),
        "split": lambda: compute("split"),
        "static": lambda: compute("static"),
        "arrow_ordered": arrow_compute,
    }
    for operation in operations.values():
        for _ in range(3):
            operation()
    durations = {key: [] for key in operations}
    random = np.random.default_rng(1429)
    for _ in range(31):
        for key in random.permutation(list(operations)):
            start = time.perf_counter_ns()
            operations[key]()
            durations[key].append((time.perf_counter_ns() - start) / size / 1000)
    summary = {
        name: {"median_us_per_position": float(np.median(values)), "runs_us_per_position": values}
        for name, values in durations.items()
    }
    put(
        ROOT / "deliverables/Sed14/benchmark.json",
        {
            "rows": size,
            "threads": 1,
            "runs": 31,
            "machine": platform.platform(),
            "selected_ordered_weights": choice,
            "timings": summary,
            "scope": (
                "FP32 eager PyTorch adapter only. Ordered/split/static share precomputed normalized inputs. "
                "Arrow includes buffer validation and normalization; no Rust kernel or full-model timing."
            ),
        },
    )
    print({name: round(value["median_us_per_position"], 3) for name, value in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
