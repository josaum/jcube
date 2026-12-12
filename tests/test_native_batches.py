import numpy as np
import pyarrow as pa
import pytest

import event_jepa_cube as jc


@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("large", [False, True])
def test_batch_views_respect_slices_widths_and_size(monkeypatch, reader, large):
    import event_jepa_cube.arrow_bridge as bridge

    monkeypatch.setattr(bridge, "_require_torch", lambda: pytest.fail("unexpected torch request"))
    typ = pa.large_list(pa.int64()) if large else pa.list_(pa.int64())
    ragged = pa.array([[None], [2, 3, 4], [], [5], [None]], typ)
    vec = pa.array([[None, 1], [2, 3], [4, 5], [6, 7], [None, 9]], pa.list_(pa.float32(), 2))
    ids = pa.array([0, 1, 2, 3, 4])
    table = pa.table({"id": ids, "vec": vec, "seq": ragged}).slice(1, 3)
    batches = list(jc.ArrowBatchLoader(table.to_reader() if reader else table, batch_size=2))
    assert [b["id"].tolist() for b in batches] == [[1, 2], [3]]
    first, second = batches
    assert first["id"].ctypes.data == ids.buffers()[1].address + 8
    assert first["vec"].ctypes.data == vec.values.buffers()[1].address + 8
    assert first["seq"].values.ctypes.data == ragged.values.buffers()[1].address + 8
    assert not first["seq"].values.flags.writeable
    assert first["seq"].values.tolist() == [2, 3, 4]
    assert first["seq"].offsets.tolist() == [0, 3, 3]
    assert second["seq"].values.tolist() == [5]
    assert second["seq"].lengths.tolist() == [1]
    assert second["vec"].tolist() == [[6, 7]]
    assert first["seq"].slice_padded(max_len=2, pad_value=-1)[0].tolist() == [[3, 4], [-1, -1]]


def test_writable_batches_copy_all_views_and_do_not_repack_input_chunks():
    t = pa.table({"id": [1, 2], "vec": pa.array([[1], [2]], type=pa.list_(pa.int64(), 1)), "seq": [[1, 2], [3]]})
    table = pa.concat_tables([t, t])
    batches = list(jc.ArrowBatchLoader(table, batch_size=3, writable=True))
    assert [len(b["id"]) for b in batches] == [2, 2]
    batch = batches[0]
    batch["seq"].values[0] = 99
    batch["seq"].offsets[1] = 0
    batch["vec"][0, 0] = 99
    batch["id"][0] = 99
    assert table.slice(0, 2).to_pydict() == {"id": [1, 2], "vec": [[1], [2]], "seq": [[1, 2], [3]]}
    assert batches[1]["seq"].values.tolist() == [1, 2, 3]


def test_padded_selection_bounds_empty_rows_and_order():
    a = pa.array([[0, 1, 2], [], [4, 5, 6, 7]], pa.list_(pa.int32()))
    csr = jc.list_array_to_csr_numpy(a)
    assert csr.lengths.tolist() == [3, 0, 4]
    for tail in [True, False]:
        out, kept = csr.slice_padded([2, 0, 1, 2], max_len=3, pad_value=-1, tail=tail)
        ref = [5, 6, 7] if tail else [4, 5, 6]
        assert out.tolist() == [ref, [0, 1, 2], [-1, -1, -1], ref]
        assert kept.tolist() == [3, 3, 0, 3]
        assert out.dtype == np.int32
    assert csr.slice_padded([], max_len=1, pad_value=0)[0].shape == (0, 1)
    empty = jc.list_array_to_csr_numpy(pa.array([[], []], type=a.type))
    assert empty.slice_padded(max_len=1, pad_value=-3)[0].tolist() == [[-3], [-3]]
    for bad in [[-1], [3], [0.5], [[1]], [True]]:
        with pytest.raises((ValueError, IndexError)):
            csr.slice_padded(bad, max_len=3, pad_value=0)
    with pytest.raises(ValueError):
        csr.slice_padded(max_len=0, pad_value=0)


def test_nulls_backend_and_chunk_guards():
    for a in (pa.array([None, [1]]), pa.array([[None, 1]])):
        with pytest.raises(ValueError, match="null"):
            jc.list_array_to_csr_numpy(a)
    chunked = pa.chunked_array([[[1]], [[2]]])
    with pytest.raises(ValueError, match="single-chunk"):
        jc.list_array_to_csr_numpy(chunked, allow_chunk_combine=False)
    t = pa.table({"seq": chunked})
    with pytest.raises(ValueError, match="backend"):
        jc.ArrowBatchLoader(t, backend="other")
    assert all("seq" in b for b in jc.ArrowBatchLoader(t, columns=["seq"]))


def test_reference_and_native_batch_agree():
    pytest.importorskip("torch")
    tbl = pa.table({"seq": [[1, 2, 3], [], [3], [4, 5]], "n": [1, 2, 3, 4]})
    native = list(jc.ArrowBatchLoader(tbl, batch_size=2))
    reference = list(jc.ArrowBatchLoader(tbl, batch_size=2, backend="torch"))
    for cpu, ref in zip(native, reference, strict=True):
        assert cpu["n"].tolist() == ref["n"].tolist()
        for tail in [True, False]:
            a = cpu["seq"].slice_padded(max_len=2, pad_value=-1, tail=tail)
            b = ref["seq"].slice_padded(max_len=2, pad_value=-1, tail=tail)
            assert [x.tolist() for x in a] == [x.tolist() for x in b]
