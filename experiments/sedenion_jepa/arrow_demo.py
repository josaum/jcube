"""Exercise JCube's keyed Arrow IPC artifact on actual held-out latent states."""

import json

import numpy as np
import pyarrow as pa
import torch
from arrow_adapter import predict_arrow
from evaluate import decision
from sed11.common import ROOT, put, sha
from train import S

from event_jepa_cube.arrow_bridge import fixed_size_list_to_torch
from event_jepa_cube.embedding_artifact import load_embedding_matrix, save_embeddings


def main():
    d = decision()
    topology = d["selected_structured"]
    if topology == "base":
        topology = "ordered"
    chosen = d["choices"][topology]
    name = f"{topology}-{chosen['regularizer']}-{chosen['seed']}"
    with np.load(S / "fits" / f"{name}.npz") as f:
        w = torch.from_numpy(f["weights"].astype("float32"))
    rows = json.loads((S / "E.json").read_text())
    ids = [f"{r[0]}:{position}" for r in rows[:2] for position in range(12)]
    take = np.concatenate([np.arange(12), np.arange(48, 60)])
    columns = {"node_id": pa.array(ids)}
    for key in ("h10", "h20", "h30"):
        x = np.load(S / f"E-{key}.npy").reshape(-1, 576)[take].copy()
        columns[key] = pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), 576)
    arrow_input = pa.table(columns)
    input_arr = arrow_input["h10"].chunk(0)
    input_view = fixed_size_list_to_torch(input_arr, allow_chunk_combine=False)
    assert input_view.data_ptr() == input_arr.values.buffers()[1].address
    result = predict_arrow(arrow_input, w, topology, chosen["seed"])
    expected = np.load(S / f"picked-{name}.npy")[take]
    got = np.asarray(result["embedding"].to_pylist(), dtype=np.float32)
    error = float(np.max(np.abs(expected - got)))
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)
    path = ROOT / "deliverables/Sed14/keyed-latents.arrow"
    if path.exists():
        # Preserve any existing artifact and verify it instead of overwriting.
        with pa.ipc.open_file(str(path)) as reader:
            assert reader.read_all().equals(result)
    else:
        save_embeddings(result, path)
    reloaded = load_embedding_matrix(path, node_vocab=list(reversed(ids)))
    np.testing.assert_array_equal(reloaded, got[::-1])
    put(
        ROOT / "deliverables/Sed14/arrow-validation.json",
        {
            "topology": topology,
            "regularizer": chosen["regularizer"],
            "seed": chosen["seed"],
            "rows": len(ids),
            "width": 576,
            "input": "Arrow fixed_size_list<float32>[576]",
            "input_zero_copy_pointer_verified": True,
            "output": "keyed Arrow IPC fixed_size_list<float32>[576]",
            "output_sha256": sha(path),
            "roundtrip_with_reversed_vocabulary": True,
            "max_error_against_cached_evaluation": error,
            "scope": "CPU PyArrow plus JCube bridge. No Rust or Flight operator was exercised.",
        },
    )
    print("Arrow IPC verified", len(ids), "rows, maximum difference", error, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
