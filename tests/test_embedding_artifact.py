from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import event_jepa_cube as jc
from event_jepa_cube import jcube_bridge, twin_api
from event_jepa_cube.exploit_twin import load_digital_twin
from event_jepa_cube.native_graph import _graph_lib

NAMES = ["z", "β", "d", "c", "a", "b"]
EDGES = pa.table({"subject_id": NAMES[:3], "object_id": NAMES[3:]})


def _write(path, table, stream=False):
    with path.open("wb") as f, (pa.ipc.new_stream if stream else pa.ipc.new_file)(f, table.schema) as writer:
        writer.write_table(table, max_chunksize=2)


@pytest.mark.skipif(_graph_lib() is None, reason="requires Rust training")
def test_trained_graph_vectors_follow_node_ids_in_every_consumer(tmp_path: Path, monkeypatch):
    model = jc.train_graph(EDGES.take([2, 1, 0]), dim=6)
    path = tmp_path / "embeddings.arrow"
    model.save(path)
    with pytest.raises(FileExistsError):
        model.save(path)
    with pa.ipc.open_file(str(path)) as reader:
        assert reader.read_all().equals(model.embeddings, check_metadata=True)
    by_id = {row["node_id"]: row["embedding"] for row in model.embeddings.to_pylist()}
    expected = np.array([by_id[n] for n in NAMES], dtype="float32")
    graph = tmp_path / "graph.parquet"
    pq.write_table(EDGES, graph)
    vocab = {n: NAMES.index(n) for n in sorted(NAMES)}
    np.testing.assert_array_equal(jc.load_embedding_matrix(path, node_vocab=vocab), expected)
    assert jc.build_embeddings_by_symbol_from_vocab(vocab, model.embeddings) == by_id
    np.testing.assert_array_equal(load_digital_twin(str(graph), str(path)).embeddings, expected)
    twin_api.reset_runtime_state()
    try:
        twin_api._load_embeddings(str(graph), str(path))
        info = twin_api._state().emb_data
        assert info["node_names"].tolist() == NAMES
        np.testing.assert_array_equal(info["embeddings"], expected)
    finally:
        twin_api.reset_runtime_state()
    from dataclasses import replace

    from event_jepa_cube import mycelia_store

    monkeypatch.setenv("MYCELIA_API_KEY", "offline-fixture")
    config = replace(jcube_bridge.load_bridge_config(), graph_path=str(graph), weights_path=str(path))
    monkeypatch.setattr(jcube_bridge, "load_bridge_config", lambda: config)
    monkeypatch.setattr(mycelia_store, "MyceliaStore", lambda *a, **k: object())

    def capture(store, cfg, names, embeddings):
        assert names == NAMES
        np.testing.assert_array_equal(embeddings, expected)
        return {"rows": len(names)}

    monkeypatch.setattr(jcube_bridge, "push_embeddings_to_mycelia", capture)
    assert jcube_bridge._push_embeddings_impl() == {"rows": len(NAMES)}


@pytest.mark.parametrize("stream", [True, False])
def test_ipc_keeps_identity_across_batches_and_rejects_wrong_vocab(tmp_path, stream):
    path = tmp_path / "data.ipc"
    vec = pa.array([[1], [2], [3]], type=pa.list_(pa.float64(), 1))
    _write(path, pa.table({"embedding": vec, "node_id": ["α", "a", "b"]}), stream)
    matrix = jc.load_embedding_matrix(path, node_vocab=["a", "b", "α"])
    assert matrix.tolist() == [[2], [3], [1]]
    for vocab in (None, ["a", "a", "α"], ["a", "b", "c"], ["α"], {"a": 0, "b": 1, "α": 1}):
        with pytest.raises(ValueError):
            jc.load_embedding_matrix(path, node_vocab=vocab)


@pytest.mark.parametrize("names", [["a", "a"], ["a", ""], ["a", None], [1, 2]])
def test_rejects_invalid_ids(tmp_path, names):
    path = tmp_path / "graph.arrow"
    vec = pa.array([[1], [2]], type=pa.list_(pa.float32(), 1))
    _write(path, pa.table({"node_id": names, "embedding": vec}))
    with pytest.raises(ValueError, match="node"):
        jc.load_embedding_matrix(path, node_vocab=["a", "b"])


@pytest.mark.parametrize("entry", [None, [None], [float("nan")], [float("inf")], [1e45]])
def test_rejects_invalid_or_unrepresentable_vectors(tmp_path, entry):
    path = tmp_path / "graph.arrow"
    vec = pa.array([[1], entry], type=pa.list_(pa.float64(), 1))
    _write(path, pa.table({"node_id": ["a", "b"], "embedding": vec}))
    with pytest.raises(ValueError):
        jc.load_embedding_matrix(path, node_vocab=["a", "b"])


def test_legacy_positional_stream_requires_exact_size(tmp_path):
    graph = tmp_path / "graph.arrow"
    _write(graph, EDGES, stream=True)
    path = tmp_path / "embeddings.arrow"
    path.write_bytes(jc.arrow_ipc.matrix_to_ipc_stream([[1.0], [2.0]]))
    twin_api.reset_runtime_state()
    with pytest.raises(ValueError, match="rows"):
        twin_api._load_embeddings(str(graph), str(path))
    assert not twin_api._state().emb_data.get("loaded")


def test_invalid_keyed_input_cannot_fall_back_to_position(tmp_path):
    path = tmp_path / "graph.arrow"
    vec = pa.array([[1], [2]], type=pa.list_(pa.float32(), 1))
    _write(path, pa.table({"embedding": vec}).replace_schema_metadata({b"jcube.training": b"{}"}))
    with pytest.raises(ValueError, match="node_id"):
        jc.load_embedding_matrix(path, node_vocab=["a", "b"])
    path.write_bytes(b"PK\x03\x04")
    with pytest.raises(pa.ArrowInvalid):
        jc.load_embedding_matrix(path, node_vocab=["a", "b"])


def test_historical_zip_tensor_without_training_runtime(tmp_path):
    from zipfile import ZipFile

    metadata = (
        b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\nq\x00((X\x07\x00\x00\x00storageq\x01ctorch\nFloatStorage\nq\x02"
        b"X\x01\x00\x00\x000q\x03X\x03\x00\x00\x00cpuq\x04K\x04tq\x05QK\x00K\x02K\x02\x86q\x06K\x02K\x01\x86q\x07"
        b"\x89ccollections\nOrderedDict\nq\x08)Rq\ttq\nRq\x0b."
    )
    matrix = np.array([[0.25, 0.75], [0.5, -1]], dtype=">f4")
    path = tmp_path / "old.pt"

    def save(meta, data):
        with ZipFile(path, "w") as z:
            z.writestr("old/data.pkl", meta)
            z.writestr("old/byteorder", "big")
            z.writestr("old/data/0", data)

    save(metadata, matrix.tobytes())
    np.testing.assert_array_equal(jc.load_embedding_matrix(path), matrix)
    with pytest.raises(ValueError, match="rows"):
        jc.load_embedding_matrix(path, node_vocab=["a"])
    for invalid in (
        metadata + b".",
        metadata.replace(b"_rebuild_tensor_v2", b"other"),
        metadata[:-1],
        metadata.replace(b"K\x02K\x01\x86", b"K\x01K\x02\x86"),
    ):
        save(invalid, matrix.tobytes())
        with pytest.raises(ValueError):
            jc.load_embedding_matrix(path)
    save(metadata, b"short")
    with pytest.raises(ValueError):
        jc.load_embedding_matrix(path)


def test_reference_writer_matches_importer(tmp_path):
    torch = pytest.importorskip("torch")
    layer = torch.nn.Embedding(4, 3)
    matrix = layer.weight.detach()
    path = tmp_path / "test.pt"
    for state in [matrix, {"weight": matrix}, layer.state_dict(), matrix.to(torch.float64)]:
        torch.save(state, path)
        np.testing.assert_array_equal(jc.load_embedding_matrix(path), matrix.numpy())
    for state in [matrix.T, {"a": matrix, "b": matrix}, matrix.half().fill_(float("inf"))]:
        torch.save(state, path)
        with pytest.raises(ValueError):
            jc.load_embedding_matrix(path)


def test_legacy_column_input_and_explicit_reload_are_atomic(tmp_path):
    graph = tmp_path / "graph.arrow"
    _write(graph, EDGES)
    path = tmp_path / "embeddings.arrow"
    _write(path, pa.table({"x": range(6), "y": range(6, 12)}))
    twin_api.reset_runtime_state()
    try:
        twin_api._load_embeddings(str(graph), str(path))
        assert twin_api._state().emb_data["embeddings"].tolist()[0] == [0.0, 6.0]
        path2 = tmp_path / "changed.arrow"
        _write(path2, pa.table({"x": range(5)}))
        with pytest.raises(ValueError, match="rows"):
            twin_api._load_embeddings(str(graph), str(path2))
        assert twin_api._state().emb_data["dim"] == 2
        _write(path2, pa.table({"x": range(6)}))
        twin_api._load_embeddings(str(graph), str(path2))
        assert twin_api._state().emb_data["dim"] == 1
    finally:
        twin_api.reset_runtime_state()
