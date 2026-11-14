"""Differential ABI, identity, random-stream and training semantics tests."""

import gc
import math
import os

import numpy as np
import pyarrow as pa
import pytest

from event_jepa_cube import native_graph
from event_jepa_cube.identity import stable_node_key


@pytest.fixture
def native(monkeypatch):
    monkeypatch.delenv("JCUBE_NO_RUST", raising=False)
    if native_graph._graph_lib() is None:
        if os.environ.get("JCUBE_REQUIRE_NATIVE") == "1":
            pytest.fail("required Rust graph kernels were not built")
        pytest.skip("build the pinned Rust library to exercise native graph kernels")
    return native_graph


@pytest.mark.parametrize("large", [False, True])
def test_identity_matches_reference_including_arrow_offsets_and_chunks(native, large):
    values = ["", "tenant/a", "tenant/b", "零", "é", "e\u0301", "a\0b"]
    dtype = pa.large_string() if large else pa.string()
    padded = pa.array(["padding", *values, "end"], type=dtype).slice(1, len(values))
    ids = pa.chunked_array([padded.slice(0, 3), padded.slice(3)])
    assert native.identity_keys(ids).to_pylist() == [stable_node_key(item) for item in values]
    assert native.identity_keys(pa.array([], type=dtype)).to_pylist() == []


def test_invalid_identity_never_silently_falls_back(native):
    with pytest.raises(ValueError, match="collision"):
        native.identity_keys(pa.chunked_array([["a"], ["a"]]))
    with pytest.raises(ValueError, match="null"):
        native.identity_keys(pa.array(["a", None]))
    with pytest.raises(ValueError, match="strings"):
        native.identity_keys(pa.array([1, 2]))


def _reference(count, seed, normal):
    state = seed & 0xFFFFFFFF
    rows = []
    if normal:
        while len(rows) < count:
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            u = ((state >> 8) + 1) / 16777216.0
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            v = (state >> 8) / 16777216.0
            radius = math.sqrt(-2.0 * math.log(u))
            angle = 2.0 * math.pi * v
            rows.extend([radius * math.cos(angle), radius * math.sin(angle)])
    else:
        for _ in range(count):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            value = ((state >> 9) & 0x7FFFFF) / 8388608.0
            rows.append(-value if state & 1 else value)
    return np.asarray(rows[:count], dtype=np.float32)


@pytest.mark.parametrize("normal", [False, True])
@pytest.mark.parametrize("count", [0, 1, 2, 16383, 16384, 16385, 32771])
@pytest.mark.parametrize("seed", [0, 42, -1, 2**40 + 37])
def test_random_stream_exact_bits_across_chunk_boundaries(native, normal, count, seed):
    actual = native.lcg_samples(count, seed, normal=normal).to_numpy()
    expected = _reference(count, seed, normal)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_full_hospital_codebook_matches_reference_bits(native):
    actual = native.lcg_samples(65536 * 64, 42, normal=True).to_numpy()
    expected = _reference(65536 * 64, 42, True)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_returned_arrays_own_their_bytes_after_native_allocations(native):
    first = native.lcg_samples(32771, 42, normal=True)
    expected = first.to_numpy().tobytes()
    for seed in range(8):
        native.lcg_samples(32771, seed, normal=True)
    gc.collect()
    assert first.to_numpy().tobytes() == expected


def test_disabled_or_older_library_selects_reference(monkeypatch):
    monkeypatch.setenv("JCUBE_NO_RUST", "1")
    assert native_graph.identity_keys(["a"]) is None
    assert native_graph.lcg_samples(32, 42, normal=True) is None
    assert native_graph.backend_info()["engine"] == "python-reference"
    monkeypatch.delenv("JCUBE_NO_RUST")
    monkeypatch.setattr(native_graph.arrow_ipc, "_get_rust_lib", lambda: object())
    assert native_graph.lcg_samples(32, 42, normal=True) is None
    with pytest.raises(ValueError, match="count"):
        native_graph.lcg_samples(-1, 42, normal=True)


def test_native_initialization_and_training_match_torch_reference(native, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from event_jepa_cube.scale_pipeline_v7 import V7Trainer, _fixture_config, write_hospital_fixture

    parquet, ontology, _ = write_hospital_fixture(tmp_path, extra_patients=5)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with monkeypatch.context() as fallback:
            fallback.setenv("JCUBE_NO_RUST", "1")
            reference = V7Trainer(_fixture_config(tmp_path), parquet, ontology)
            initial = {key: value.clone() for key, value in reference.model.state_dict().items()}
            after_init_rng = torch.get_rng_state()
            reference_result = reference.train(announce=False)
        fast = V7Trainer(_fixture_config(tmp_path), parquet, ontology)
        assert torch.equal(torch.get_rng_state(), after_init_rng)
        assert torch.equal(reference.graph.identity_keys, fast.graph.identity_keys)
        for key, value in fast.model.state_dict().items():
            assert torch.equal(value, initial[key]), key
        assert fast.train(announce=False) == reference_result
        for key, value in reference.model.state_dict().items():
            assert torch.equal(value, fast.model.state_dict()[key]), key
    finally:
        torch.set_num_threads(previous)


def test_training_can_require_native_instead_of_silent_fallback(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from event_jepa_cube.scale_pipeline_v7 import V7Config, V7Trainer

    monkeypatch.setenv("JCUBE_NO_RUST", "1")
    cfg = V7Config(require_native_graph=True, artifact_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="kernels required"):
        V7Trainer(cfg, "unused.parquet", "unused.parquet")
