"""Apply one direct Arrow gradient step to saved training latent predictions.

This is a numerical smoke check, not model-parameter training or a language evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from event_jepa_cube import temporal_difference_loss


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_verified(directory: Path, producer: str, name: str) -> np.ndarray:
    metadata = json.loads((directory / f"wiki_fit-{producer}.json").read_text())
    path = directory / f"wiki_fit-{name}.npy"
    if metadata["samples"] != sha256(directory / "samples.json") or metadata["hashes"][path.name] != sha256(path):
        raise ValueError(f"saved {name} data do not match their metadata")
    return np.load(path, allow_pickle=False, mmap_mode="r")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="directory containing the saved wiki_fit training captures")
    parser.add_argument("--sequences", type=int, default=32)
    args = parser.parse_args()
    p = read_verified(args.source_dir, "parent", "base")
    t = read_verified(args.source_dir, "teacher", "target")
    if p.ndim != 3 or p.shape != t.shape or min(p.shape[1:]) <= 0 or not 1 <= args.sequences <= p.shape[0]:
        raise ValueError("expected matching nonempty [sequence, time, latent] arrays")
    count, steps, width = args.sequences, p.shape[1], p.shape[2]
    predicted = pa.FixedSizeListArray.from_arrays(pa.array(p[:count].reshape(-1)), width)
    target = pa.FixedSizeListArray.from_arrays(pa.array(t[:count].reshape(-1)), width)
    offsets = list(range(0, count * steps + 1, steps))
    before = temporal_difference_loss(predicted, target, sequence_offsets=offsets, delta_weight=0.1)
    scale = 0.05 * count * steps * width
    new_values = pc.subtract(pc.cast(predicted.flatten(), pa.float64()), pc.multiply(before.gradient.flatten(), scale))
    updated = pa.FixedSizeListArray.from_arrays(new_values, width)
    after = temporal_difference_loss(updated, target, sequence_offsets=offsets, delta_weight=0.1)
    if after.loss > before.loss:
        raise RuntimeError("direct latent gradient step increased the loss")
    print(
        json.dumps(
            {
                "scope": "direct update to latent predictions, not model weights or language quality",
                "sequences": count,
                "positions": count * steps,
                "width": width,
                "pairs": before.pair_count,
                "delta_weight": 0.1,
                "loss_before": before.loss,
                "loss_after": after.loss,
                "state_before": before.state_loss,
                "state_after": after.state_loss,
                "change_before": before.change_loss,
                "change_after": after.change_loss,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
