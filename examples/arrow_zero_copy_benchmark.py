"""Benchmark and verify Arrow-first zero-copy data movement across DuckDB, IPC, NumPy, and PyTorch."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import torch

from event_jepa_cube.arrow_bridge import (
    ArrowBatchLoader,
    arrow_array_to_torch,
    encode_string_list_arrow,
    fixed_size_list_to_torch,
    list_array_to_csr_torch,
    query_arrow,
    read_arrow_ipc_mmap,
    stream_arrow,
    torch_to_fixed_size_list,
    transform_arrow_sql,
    write_arrow_ipc,
)
from event_jepa_cube.arrow_ipc import ArrowIpcSharedTensor
from examples.hyper_platonic_hospital import (
    arrow_view_to_padded_tensors,
    build_schema_tensors,
    embed_code_cards,
    load_code_descriptions,
    load_dual_view_arrow,
)
from examples.platonic_hospital_jepa import MAX_LEN, SOURCE, load_dual_view_admissions, split_four_way


def verify_zero_copy_contracts() -> dict[str, bool]:
    """Prove exact memory-pointer sharing across every Arrow-first boundary."""
    checks: dict[str, bool] = {}

    # 1. DuckDB 2.0 -> Arrow Table / RecordBatch -> NumPy -> PyTorch
    with duckdb.connect(":memory:") as con:
        tbl = query_arrow(
            con,
            "SELECT range::INT64 AS id, (range * 0.25)::FLOAT4 AS val, "
            "[range::FLOAT4, (range + 1)::FLOAT4, (range + 2)::FLOAT4]::FLOAT4[3] AS vec "
            "FROM range(512)",
        )
        t_id = arrow_array_to_torch(tbl["id"])
        arr_id = tbl["id"].chunk(0)
        checks["duckdb_arrow_to_torch_1d_ptr_equal"] = arr_id.buffers()[1].address == t_id.data_ptr()

        t_vec = fixed_size_list_to_torch(tbl["vec"])
        fsl_vec = tbl["vec"].chunk(0)
        assert isinstance(fsl_vec, pa.FixedSizeListArray)
        checks["duckdb_arrow_to_torch_2d_ptr_equal"] = fsl_vec.values.buffers()[1].address == t_vec.data_ptr()

        reader = stream_arrow(con, "SELECT range::INT32 AS x FROM range(256)", batch_size=128)
        batch = reader.read_next_batch()
        t_stream = arrow_array_to_torch(batch.column("x"))
        checks["duckdb_stream_batch_to_torch_ptr_equal"] = (
            batch.column("x").buffers()[1].address == t_stream.data_ptr()
        )

    # 2. PyTorch -> FixedSizeListArray -> DuckDB SQL transform -> Arrow -> PyTorch
    src_tensor = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    fsl = torch_to_fixed_size_list(src_tensor)
    checks["torch_to_arrow_2d_ptr_equal"] = src_tensor.data_ptr() == fsl.values.buffers()[1].address
    arrow_in = pa.table({"id": pa.array(np.arange(8, dtype=np.int64)), "vec": fsl})
    arrow_out = transform_arrow_sql({"emb": arrow_in}, "SELECT id, vec FROM emb WHERE id >= 4 ORDER BY id")
    checks["arrow_sql_transform_roundtrip"] = arrow_out.num_rows == 4 and arrow_out["id"].to_pylist() == [4, 5, 6, 7]

    # 3. Uncompressed .arrow mmap IPC -> PyTorch zero-copy + writable ArrowIpcSharedTensor
    with tempfile.TemporaryDirectory() as tmpdir:
        ipc_path = Path(tmpdir) / "zero_copy.arrow"
        write_arrow_ipc(arrow_in, ipc_path)
        mmap_tbl = read_arrow_ipc_mmap(ipc_path)
        t_mmap = arrow_array_to_torch(mmap_tbl["id"])
        checks["mmap_ipc_arrow_to_torch_ptr_equal"] = (
            mmap_tbl["id"].chunk(0).buffers()[1].address == t_mmap.data_ptr()
        )

        shared_path = Path(tmpdir) / "shared.arrow"
        shared = ArrowIpcSharedTensor(shared_path, shape=(4, 2), dtype="float32", create=True)
        t_shared = shared.to_torch()
        np_shared = shared.to_numpy()
        try:
            t_shared[2, 1] = 42.5
            shared.flush()
            reloaded = shared.read_arrow()
            reloaded_vals = reloaded.column("values").chunk(0).to_numpy(zero_copy_only=True).reshape(4, 2)
            checks["shared_tensor_writable_torch_ptr_equal"] = t_shared.data_ptr() == np_shared.ctypes.data
            checks["shared_tensor_in_place_mutation_persisted"] = float(reloaded_vals[2, 1]) == 42.5
        finally:
            del t_shared, np_shared
            shared.unlink()

    return checks


def benchmark_hospital_pipeline(db_path: Path, source: str = SOURCE) -> dict[str, object]:
    """Compare legacy Python fetchall+pack vs. Arrow-first zero-copy extraction & tensorization."""
    # Warm cache metadata once outside extraction timing
    legacy_preview = load_dual_view_admissions(db_path, source=source)
    sp = split_four_way(legacy_preview)
    toks = [tok for r in legacy_preview for _, tok in r.view_a + r.view_b]
    cards, _ = load_code_descriptions(db_path, source, toks)
    vecs, _ = embed_code_cards(cards)
    vocab_a, _, _ = build_schema_tensors([r.view_a for r in sp.encoder], [r.view_a for r in legacy_preview], vecs)
    vocab_b, _, _ = build_schema_tensors([r.view_b for r in sp.encoder], [r.view_b for r in legacy_preview], vecs)
    del legacy_preview, sp

    # --- Legacy path: DuckDB fetchall -> Python structs -> Python loops -> Torch tensors ---
    tracemalloc.start()
    t0 = time.perf_counter()
    admissions = load_dual_view_admissions(db_path, source=source)
    t_legacy_query = time.perf_counter() - t0

    t1 = time.perf_counter()
    from examples.hyper_platonic_hospital import _collate_packed, _pack_events

    pad_a, pad_b = len(vocab_a), len(vocab_b)
    packed_a = [_pack_events(row.view_a, vocab_a, pad_a, max_len=MAX_LEN) for row in admissions]
    packed_b = [_pack_events(row.view_b, vocab_b, pad_b, max_len=MAX_LEN) for row in admissions]
    tok_a_leg, dt_a_leg, span_a_leg, len_a_leg = _collate_packed(packed_a, pad_a, max_len=MAX_LEN)
    tok_b_leg, dt_b_leg, span_b_leg, len_b_leg = _collate_packed(packed_b, pad_b, max_len=MAX_LEN)
    t_legacy_pack = time.perf_counter() - t1
    _, legacy_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # --- Arrow-first path: DuckDB con.sql().to_arrow_table() -> C++ index_in -> CSR zero-copy Torch ---
    tracemalloc.start()
    t2 = time.perf_counter()
    arrow_tbl = load_dual_view_arrow(db_path, source=source, cache_dir=None)
    t_arrow_query = time.perf_counter() - t2

    t3 = time.perf_counter()
    tok_a_arr, dt_a_arr, span_a_arr, len_a_arr = arrow_view_to_padded_tensors(
        arrow_tbl["va_tokens"], arrow_tbl["va_hours"], vocab_a, max_len=MAX_LEN
    )
    tok_b_arr, dt_b_arr, span_b_arr, len_b_arr = arrow_view_to_padded_tensors(
        arrow_tbl["vb_tokens"], arrow_tbl["vb_hours"], vocab_b, max_len=MAX_LEN
    )
    t_arrow_pack = time.perf_counter() - t3
    _, arrow_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # --- Uncompressed .arrow mmap IPC reload + streaming ArrowBatchLoader ---
    with tempfile.TemporaryDirectory() as tmpdir:
        ipc_file = Path(tmpdir) / "hospital_dual_view.arrow"
        t4 = time.perf_counter()
        write_arrow_ipc(arrow_tbl, ipc_file)
        t_ipc_write = time.perf_counter() - t4

        t5 = time.perf_counter()
        mmap_tbl = read_arrow_ipc_mmap(ipc_file)
        ordered_vb = [tok for tok, _ in sorted(vocab_b.items(), key=lambda kv: kv[1])]
        encoded_vb = encode_string_list_arrow(mmap_tbl["vb_tokens"], ordered_vb, unknown_id=pad_b)
        csr_tbl = pa.table(
            {
                "rem_days": mmap_tbl["rem_days"],
                "vb_toks": encoded_vb,
                "vb_hours": mmap_tbl["vb_hours"],
            }
        )
        batches = list(ArrowBatchLoader(csr_tbl, batch_size=2048))
        t_mmap_stream = time.perf_counter() - t5

        # Pointer check on mmap column
        mmap_ptr = mmap_tbl["rem_days"].chunk(0).buffers()[1].address
        batch0_ptr = batches[0]["rem_days"].data_ptr()  # type: ignore[union-attr]
        mmap_batch_ptr_match = mmap_ptr == batch0_ptr

    # Verify exact numerical parity between legacy and Arrow-first tensors!
    parity = {
        "row_count_equal": len(admissions) == arrow_tbl.num_rows,
        "tok_a_equal": bool(torch.equal(tok_a_leg, tok_a_arr)),
        "tok_b_equal": bool(torch.equal(tok_b_leg, tok_b_arr)),
        "len_a_equal": bool(torch.equal(len_a_leg, len_a_arr)),
        "len_b_equal": bool(torch.equal(len_b_leg, len_b_arr)),
        "dt_a_max_abs_diff": float((dt_a_leg - dt_a_arr).abs().max().item()),
        "dt_b_max_abs_diff": float((dt_b_leg - dt_b_arr).abs().max().item()),
        "span_a_max_abs_diff": float((span_a_leg - span_a_arr).abs().max().item()),
        "span_b_max_abs_diff": float((span_b_leg - span_b_arr).abs().max().item()),
        "mmap_batch_ptr_equal": mmap_batch_ptr_match,
    }

    # Verify CSR zero-copy pointers directly on encoded Arrow column
    csr_direct = list_array_to_csr_torch(encoded_vb)
    parity["csr_values_ptr_equal"] = encoded_vb.values.buffers()[1].address == csr_direct.values.data_ptr()

    total_legacy = t_legacy_query + t_legacy_pack
    total_arrow = t_arrow_query + t_arrow_pack
    return {
        "dataset": db_path.name,
        "source": source,
        "admissions": arrow_tbl.num_rows,
        "zero_copy_contracts": verify_zero_copy_contracts(),
        "parity": parity,
        "timings_seconds": {
            "legacy_query_fetchall": t_legacy_query,
            "legacy_python_pack": t_legacy_pack,
            "legacy_total": total_legacy,
            "arrow_query_to_table": t_arrow_query,
            "arrow_cpp_tokenize_and_csr_pack": t_arrow_pack,
            "arrow_total": total_arrow,
            "ipc_write": t_ipc_write,
            "mmap_reload_and_stream_batches": t_mmap_stream,
            "pack_speedup_x": t_legacy_pack / max(t_arrow_pack, 1e-9),
            "total_speedup_x": total_legacy / max(total_arrow, 1e-9),
        },
        "python_traced_peak_mib": {
            "legacy_mib": legacy_peak_bytes / (1024.0 * 1024.0),
            "arrow_mib": arrow_peak_bytes / (1024.0 * 1024.0),
            "python_heap_reduction_x": legacy_peak_bytes / max(arrow_peak_bytes, 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/aggregated_fixed_union.db"))
    db_path: Path = parser.parse_args().db
    print(json.dumps(benchmark_hospital_pipeline(db_path), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
