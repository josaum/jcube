"""Round-trip a chosen Sed15 adapter through the existing JCube Arrow bridge."""

import numpy as np
import pyarrow as pa
import torch
from data import OUT, S
from evaluate import decision
from sed11.common import put, sha

from event_jepa_cube.arrow_bridge import fixed_size_list_to_torch
from event_jepa_cube.embedding_artifact import load_embedding_matrix, save_embeddings
from experiments.sedenion_jepa.arrow_adapter import predict_arrow


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    d = decision()
    top = d["selected"] if d["selected"] != "base" else "ordered"
    choice = d["choices"][top]
    name = f"{top}-{choice['loss']}-{choice['seed']}"
    with np.load(S / "fits" / f"{name}.npz") as f:
        w = torch.from_numpy(f["weights"].astype("float32"))
    outputs, ids, maximum = [], [], 0.0
    for group in ("chat_F", "wiki_test"):
        columns = {"node_id": [f"{group}-{i}" for i in range(16)]}
        for key in ("h10", "h20", "h30"):
            arr = np.load(S / f"{group}-{key}.npy").reshape(-1, 576)[:16].copy()
            columns[key] = pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1)), 576)
        table = pa.table(columns)
        source = table["h10"].chunk(0)
        assert (
            fixed_size_list_to_torch(source, allow_chunk_combine=False).data_ptr() == source.values.buffers()[1].address
        )
        result = predict_arrow(table, w, top, choice["seed"])
        got = np.asarray(result["embedding"].to_pylist(), dtype="float32")
        expected = np.load(S / f"{group}-picked-{name}.npy")[:16]
        np.testing.assert_allclose(got, expected, atol=2e-5, rtol=2e-5)
        maximum = max(maximum, float(np.max(np.abs(got - expected))))
        outputs.append(result)
        ids.extend(columns["node_id"])
    combined = pa.concat_tables(outputs)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "keyed-latents.arrow"
    if path.exists():
        with pa.ipc.open_file(str(path)) as reader:
            assert reader.read_all().equals(combined)
    else:
        save_embeddings(combined, path)
    expected = np.asarray(combined["embedding"].to_pylist(), dtype="float32")
    np.testing.assert_array_equal(load_embedding_matrix(path, node_vocab=ids[::-1]), expected[::-1])
    put(
        OUT / "arrow-validation.json",
        {
            "topology": top,
            "selected_parent": d["selected"] == "base",
            "choice": choice,
            "rows": len(ids),
            "input_pointer_shared": True,
            "reverse_ids_ok": True,
            "max_abs_error": maximum,
            "sha256": sha(path),
            "scope": "PyArrow and PyTorch CPU only. Output is newly allocated; no Rust C Data kernel.",
        },
    )
    print("Validated Arrow IPC", len(ids), "rows; max error", maximum, flush=True)


if __name__ == "__main__":
    main()
