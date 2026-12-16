"""Compare one Arrow-backed training batch with its ordinary tensor equivalent."""

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from evaluate import decision
from sed11.common import put
from sed11.trial import error

from data import OUT, S, captured
from event_jepa_cube.arrow_bridge import ArrowBatchLoader, torch_to_fixed_size_list
from experiments.sedenion_jepa.model import correction


def main():
    torch.set_num_threads(1)
    d = decision()
    topology = d["selected"] if d["selected"] != "base" else "ordered"
    choice = d["choices"][topology]
    name = f"{topology}-{choice['loss']}-{choice['seed']}"
    with np.load(S / "fits" / f"{name}.npz") as f:
        initial = torch.from_numpy(f["weights"].astype("float32"))
    names = ("x", "y", "v", "scale", "post", "target")
    tensors = tuple(x[:32].clone() for x in captured("wiki_fit"))
    table = pa.table({name: torch_to_fixed_size_list(value) for name, value in zip(names, tensors, strict=True)})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "training.arrow"
        with path.open("xb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
        with pa.memory_map(str(path), "r") as mapped:
            loaded = pa.ipc.open_file(mapped).read_all()
            batches = list(ArrowBatchLoader(loaded, batch_size=32, columns=names, backend="torch"))
            assert len(batches) == 1
            batch = batches[0]
            for name in names:
                source = loaded[name].chunk(0)
                assert batch[name].data_ptr() == source.values.buffers()[1].address
            arrow = tuple(batch[name] for name in names)

            def gradient(data):
                weights = initial.clone().requires_grad_()
                prediction, _ = correction(data, weights, topology, choice["seed"])
                loss = error(prediction, data[-1]).mean()
                return loss.detach(), torch.autograd.grad(loss, weights)[0]

            loss_ref, grad_ref = gradient(tensors)
            loss_arrow, grad_arrow = gradient(arrow)
            torch.testing.assert_close(loss_arrow, loss_ref, atol=1e-8, rtol=1e-6)
            torch.testing.assert_close(grad_arrow, grad_ref, atol=2e-7, rtol=2e-5)
            discrepancy = float((grad_ref - grad_arrow).abs().max())
    put(
        OUT / "arrow-training-validation.json",
        {
            "topology": topology,
            "choice": choice,
            "rows": 32,
            "input": "memory-mapped Arrow IPC fixed-size float32 lists",
            "shared_pointers": True,
            "loss": float(loss_ref),
            "max_abs_gradient_difference": discrepancy,
            "scope": "One CPU batch through JCube ArrowBatchLoader. No Rust autograd or full-training benchmark.",
        },
    )
    print("Arrow training batch gradient parity", discrepancy, flush=True)


if __name__ == "__main__":
    main()
