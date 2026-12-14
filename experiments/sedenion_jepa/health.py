"""Measure JCube representation health on held-out value features."""

import numpy as np
import torch
from evaluate import dataset, decision
from model import REGULARIZERS, build_regularizer, correction, penalty
from sed11.common import ROOT, put
from sed13.fit import BATCH
from train import SEEDS, S

from event_jepa_cube.regularizers import effective_rank


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    decision()
    data = tuple(x[: 64 * 48] for x in dataset("E"))
    records = {}
    for reg in REGULARIZERS:
        rows = []
        for seed in SEEDS:
            with np.load(S / "fits" / f"ordered-{reg}-{seed}.npz") as f:
                weights = torch.from_numpy(f["weights"].astype("float32"))
            blocks = []
            for chunk in zip(*(x.split(BATCH) for x in data), strict=True):
                _, z = correction(chunk, weights, "ordered", seed)
                blocks.append(z.reshape(-1, 32))
            z = torch.cat(blocks)
            rows.append(
                {
                    "effective_rank": float(effective_rank(z)),
                    "mean_squared_norm_per_component": float(z.square().mean()),
                    "mean_vector_norm": float(z.mean(0).norm()),
                    "norm_penalty": float(penalty(build_regularizer("norm", 0), z)),
                    "weak_penalty_common_sketch": float(penalty(build_regularizer("weak", 0), z)),
                    "sac_penalty": float(penalty(build_regularizer("sac", 0), z)),
                }
            )
        records[reg] = {"per_seed": rows, "mean": {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}}
    put(
        ROOT / "deliverables/Sed14/representation-health.json",
        {
            "conversation_count": 64,
            "positions_each": 48,
            "units_pooled": 6,
            "width": 32,
            "topology": "ordered",
            "records": records,
            "scope": "Value features pooled across units. This is not output-space or per-unit rank.",
        },
    )
    print({name: row["mean"] for name, row in records.items()}, flush=True)


if __name__ == "__main__":
    main()
