# Arrow-First Zero-Copy Pipeline

Implemented across [`event_jepa_cube/arrow_bridge.py`](../event_jepa_cube/arrow_bridge.py),
[`event_jepa_cube/arrow_ipc.py`](../event_jepa_cube/arrow_ipc.py),
[`event_jepa_cube/duckdb_connector.py`](../event_jepa_cube/duckdb_connector.py),
and [`examples/hyper_platonic_hospital.py`](../examples/hyper_platonic_hospital.py),
with pointer-level contracts and real-DB benchmarks in
[`examples/arrow_zero_copy_benchmark.py`](../examples/arrow_zero_copy_benchmark.py).

## Architecture

1. **DuckDB 2.0 Relation Zero-Copy (`query_arrow`, `stream_arrow`, `transform_arrow_sql`):**
   Uses `conn.sql(sql, params=...).to_arrow_table()` and `.to_arrow_reader(batch_size=...)`
   via DuckDB 2.0's Arrow C Stream (`__arrow_c_stream__`) instead of DB-API
   `execute().fetchall()` row deserialization, and registers Arrow tables back
   into DuckDB zero-copy for SQL transformations.
2. **Strict Zero-Copy Buffer Bridges (`arrow_array_to_torch`, `fixed_size_list_to_torch`, `list_array_to_csr_torch`):**
   Converts 1D arrays, 2D `(N, D)` `FixedSizeListArray` embeddings, and ragged
   `ListArray` CSR `(offsets, values)` sequences directly into PyTorch tensors
   via `to_numpy(zero_copy_only=True)` + `torch.from_numpy`, sharing exact
   memory addresses (`buffer.address == tensor.data_ptr()`).
3. **C++ Vectorized Tokenization (`encode_string_list_arrow`) & Padded CSR Slicing (`ArrowCSRSequence.slice_padded`):**
   Maps ragged string sequences to integer IDs inside PyArrow C++ via
   `pyarrow.compute.index_in` and slices tail/head padded `(B, max_len)`
   training tensors in vectorized PyTorch with zero Python item loops.
4. **Uncompressed Mmap IPC & Writable Shared Tensors (`write_arrow_ipc`, `read_arrow_ipc_mmap`, `ArrowIpcSharedTensor.to_torch()`):**
   Streams batches via `ArrowBatchLoader` directly from OS-mapped `.arrow` IPC
   files and exposes writable zero-copy NumPy/PyTorch views over
   `ArrowIpcSharedTensor`.

## Measured Benchmark (`GOHOSP-CNU`, `22,342` admissions)

```sh
.venv/bin/python -m examples.arrow_zero_copy_benchmark --db data/aggregated_fixed_union.db > docs/benchmarks/arrow-zero-copy-hospital.json
.venv/bin/pytest tests/test_arrow_bridge.py -v
```

| Stage / Metric | Legacy (`fetchall` + Python loops) | Arrow-First Zero-Copy | Ratio |
| --- | ---: | ---: | ---: |
| DuckDB extraction | 1.2439 s | **0.5152 s** | 2.41× |
| Tokenize + pack to PyTorch | 1.3462 s | **0.0122 s** | **110.1×** |
| End-to-end query → tensors | 2.5902 s | **0.5274 s** | **4.91×** |
| Uncompressed `.arrow` mmap reload + batch stream | — | **0.0024 s** | — |
| Python traced heap peak | 61.01 MiB | **0.142 MiB** | **428.7×** smaller |

All 8 zero-copy memory-pointer contracts and exact tensor parity checks passed
(`tok_a_equal = true`, `tok_b_equal = true`, `csr_values_ptr_equal = true`,
`mmap_batch_ptr_equal = true`; float32 `dt` max abs diff `7.63e-6`). See
[arrow-zero-copy-hospital.json](benchmarks/arrow-zero-copy-hospital.json).

## Downstream Integration

This Arrow-first layer directly powers:
- **Universal Arrow-First Database Connectors & Databricks Integration:** [`db_connectors.py`](../event_jepa_cube/db_connectors.py) ([database-connectors.md](database-connectors.md)) and [`databricks.py`](../event_jepa_cube/databricks.py) ([databricks.md](databricks.md)) streaming zero-copy Arrow directly into `TailFlow` / `HyperTailFlow` ([tailflow-guide.md](tailflow-guide.md)) with automatic ODBC fallback.
- **HyperPlatonic POT-JEPA & Fat-Tail Telemetry:** `HyperPlatonicEncoder.encode_arrow(...)`, [`tail_analytics.py`](../event_jepa_cube/tail_analytics.py), [`examples/hospital_fat_tail_audit.py`](../examples/hospital_fat_tail_audit.py), and Flight-first vector ingestion via `push_hyper_encodings_to_mycelia(...)` ([fat-tail-multidimensional-audit.md](fat-tail-multidimensional-audit.md)).
