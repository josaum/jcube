"""Load hash-checked latent datasets and training-only covariance directions."""

from pathlib import Path

import numpy as np
import torch
from sed11.common import ROOT, load, put, sha
from sed11.trial import last
from sed13.fit import data as chat_data
from sed13.operator import operands

HERE = Path(__file__).resolve().parent
S = ROOT / "scratch/sed15"
OUT = ROOT / "deliverables/Sed15"


def captured(group):
    for who in ("parent", "teacher"):
        meta = load(S / f"{group}-{who}.json")
        assert meta["samples"] == sha(S / "samples.json")
        assert meta["code"] == sha(HERE / "capture.py") and meta["protocol"] == sha(HERE / "protocol.json")
        assert all(sha(S / name) == expected for name, expected in meta["hashes"].items())

    def read(name):
        return torch.from_numpy(np.load(S / f"{group}-{name}.npy")).reshape(-1, 576)

    h10, h20, h30, base, target = (read(name) for name in ("h10", "h20", "h30", "base", "target"))
    assert torch.equal(last(h30), base)
    return (*operands(h10, h20, h30), h30, target)


def mixed(group):
    if group == "fit":
        n = 256 * 48
        old = tuple(x[:n] for x in chat_data("fit"))
        new = captured("wiki_fit")
    elif group == "dev":
        n = 64 * 48
        old = tuple(x[:n] for x in chat_data("dev"))
        new = captured("wiki_dev")
    else:
        raise ValueError(group)
    assert len(old[-1]) == len(new[-1]) == n
    return old, new


@torch.no_grad()
def covariance():
    """Save 32 leading teacher-state covariance directions from training only."""
    if (S / "covariance.json").exists():
        get_covariance()
        print("Existing training covariance verified", flush=True)
        return
    old, new = mixed("fit")
    target = torch.cat((old[-1], new[-1]), dim=0).to(torch.float64)
    target -= target.mean(dim=0, keepdim=True)
    cov = target.T @ target / len(target)
    values, vectors = torch.linalg.eigh(cov)
    values, vectors = values[-32:].flip(0), vectors[:, -32:].flip(1)
    assert torch.isfinite(values).all() and values.min() > 0
    weights = 32 * values / values.sum()
    path = S / "covariance.npz"
    np.savez(path, directions=vectors.float().numpy(), weights=weights.float().numpy(), values=values.numpy())
    put(
        S / "covariance.json",
        {
            "array": sha(path),
            "samples": sha(S / "samples.json"),
            "code": sha(__file__),
            "wiki_teacher": sha(S / "wiki_fit-teacher.json"),
            "chat_teacher": sha(ROOT / "scratch/sed11/teacher-fit.json"),
            "rows_per_domain": 256 * 48,
            "components": 32,
        },
    )
    print("Saved training covariance", sha(path), flush=True)


def get_covariance():
    meta = load(S / "covariance.json")
    assert meta["array"] == sha(S / "covariance.npz") and meta["samples"] == sha(S / "samples.json")
    assert meta["code"] == sha(__file__) and meta["wiki_teacher"] == sha(S / "wiki_fit-teacher.json")
    with np.load(S / "covariance.npz") as f:
        return torch.from_numpy(f["directions"].copy()), torch.from_numpy(f["weights"].copy())


if __name__ == "__main__":
    torch.set_num_threads(4)
    covariance()
