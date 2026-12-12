"""Arrow-first zero-copy bridge across DuckDB 2.0, Apache Arrow IPC, NumPy, and PyTorch.

Provides:
1. Strict zero-copy conversions (`zero_copy_only=True`) from Arrow arrays,
   `FixedSizeListArray` matrices, and `ListArray`/`LargeListArray` CSR ragged
   sequences into NumPy arrays and PyTorch tensors sharing exact memory pointers.
2. Vectorized C++ PyArrow tokenization (`pyarrow.compute.index_in`) over ragged
   string sequences without Python element loops.
3. Zero-copy DuckDB 2.0 relation queries (`con.sql(...).to_arrow_table()`,
   `to_arrow_reader(...)`) and SQL transforms directly over registered Arrow tables.
4. Uncompressed memory-mapped `.arrow` IPC persistence and `ArrowBatchLoader`
   for streaming zero-copy batches into training loops.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as pa_ipc

try:
    import numpy as np
    from numpy.typing import NDArray

    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False
    np = None  # type: ignore[assignment]
    NDArray = Any  # type: ignore[assignment,misc]

_TORCH_AVAILABLE = False
torch: Any = None
Tensor: Any = Any

try:
    import duckdb

    _DUCKDB_AVAILABLE = True
except ImportError:
    _DUCKDB_AVAILABLE = False
    duckdb = None  # type: ignore[assignment]


def _require_numpy() -> None:
    if not _NUMPY_AVAILABLE:
        raise ImportError("NumPy is required for zero-copy buffer views")


def _require_torch() -> None:
    global _TORCH_AVAILABLE, torch, Tensor
    if not _TORCH_AVAILABLE:
        try:
            import torch as _torch
            from torch import Tensor as _Tensor

            torch = _torch  # type: ignore[assignment]
            Tensor = _Tensor  # type: ignore[assignment,misc]
            _TORCH_AVAILABLE = True
        except ImportError as exc:
            raise ImportError("PyTorch is required for zero-copy tensor views") from exc


def _require_duckdb() -> None:
    if not _DUCKDB_AVAILABLE:
        raise ImportError("DuckDB 2.0+ is required for Arrow-first SQL execution")


def _single_chunk(arr: pa.Array | pa.ChunkedArray, *, allow_chunk_combine: bool = True) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks == 0:
            return pa.array([], type=arr.type)
        if arr.num_chunks == 1:
            return arr.chunk(0)
        if not allow_chunk_combine:
            raise ValueError(f"Expected single-chunk Arrow array for strict zero-copy, got {arr.num_chunks} chunks")
        return arr.combine_chunks()
    return arr


def arrow_array_to_numpy(
    arr: pa.Array | pa.ChunkedArray,
    *,
    allow_chunk_combine: bool = True,
) -> NDArray[Any]:
    """Convert a primitive non-null Arrow array to a zero-copy NumPy view."""
    _require_numpy()
    if arr.null_count:
        raise ValueError(f"Zero-copy numeric view does not support nulls (null_count={arr.null_count})")
    flat = _single_chunk(arr, allow_chunk_combine=allow_chunk_combine)
    out: NDArray[Any] = flat.to_numpy(zero_copy_only=True)
    return out


def arrow_array_to_torch(
    arr: pa.Array | pa.ChunkedArray,
    *,
    writable: bool = False,
    allow_chunk_combine: bool = True,
) -> Tensor:
    """Convert a primitive non-null Arrow array into a PyTorch tensor (zero-copy when ``writable=False``)."""
    _require_torch()
    np_view = arrow_array_to_numpy(arr, allow_chunk_combine=allow_chunk_combine)
    if writable:
        return torch.from_numpy(np_view.copy())
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The given NumPy array is not writable",
            category=UserWarning,
        )
        return torch.from_numpy(np_view)


def fixed_size_list_to_numpy(
    arr: pa.Array | pa.ChunkedArray,
    *,
    allow_chunk_combine: bool = True,
) -> NDArray[Any]:
    """Convert a ``FixedSizeListArray`` of shape ``(N, D)`` into a zero-copy 2D NumPy view."""
    _require_numpy()
    if arr.null_count:
        raise ValueError(f"Zero-copy FixedSizeList view does not support outer nulls (null_count={arr.null_count})")
    flat = _single_chunk(arr, allow_chunk_combine=allow_chunk_combine)
    if not isinstance(flat, pa.FixedSizeListArray):
        raise TypeError(f"Expected FixedSizeListArray, got {type(flat).__name__}")
    width = flat.type.list_size
    values_np = arrow_array_to_numpy(flat.flatten(), allow_chunk_combine=False)
    return values_np.reshape(len(flat), width)


def fixed_size_list_to_torch(
    arr: pa.Array | pa.ChunkedArray,
    *,
    writable: bool = False,
    allow_chunk_combine: bool = True,
) -> Tensor:
    """Convert a ``FixedSizeListArray`` into a 2D ``(N, D)`` PyTorch tensor (zero-copy when ``writable=False``)."""
    _require_torch()
    np_view = fixed_size_list_to_numpy(arr, allow_chunk_combine=allow_chunk_combine)
    if writable:
        return torch.from_numpy(np_view.copy())
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The given NumPy array is not writable",
            category=UserWarning,
        )
        return torch.from_numpy(np_view)


def numpy_to_fixed_size_list(matrix: NDArray[Any]) -> pa.FixedSizeListArray:
    """Wrap a 2D contiguous NumPy matrix ``(N, D)`` into an Arrow ``FixedSizeListArray`` without copying."""
    _require_numpy()
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {matrix.shape}")
    contig = matrix if matrix.flags["C_CONTIGUOUS"] else np.ascontiguousarray(matrix)
    flat_arrow = pa.array(contig.reshape(-1))
    return pa.FixedSizeListArray.from_arrays(flat_arrow, int(contig.shape[1]))


def torch_to_fixed_size_list(tensor: Tensor) -> pa.FixedSizeListArray:
    """Wrap a 2D CPU PyTorch tensor ``(N, D)`` into an Arrow ``FixedSizeListArray`` without copying."""
    _require_torch()
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(tensor.shape)}")
    cpu_contig = tensor.detach().cpu().contiguous()
    return numpy_to_fixed_size_list(cpu_contig.numpy())


@dataclass(frozen=True)
class ArrowCSRSequence:
    """CSR representation of ragged sequences using compiled CPU arrays or explicit tensor views."""

    offsets: Tensor
    values: Tensor

    @property
    def num_sequences(self) -> int:
        return max(0, int(self.offsets.shape[0]) - 1)

    @property
    def lengths(self) -> Tensor:
        return self.offsets[1:] - self.offsets[:-1]

    def slice_padded(
        self,
        indices: Tensor | Sequence[int] | None = None,
        *,
        max_len: int,
        pad_value: int | float,
        tail: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Vectorized extraction of padded ``(B, max_len)`` tensor and lengths ``(B,)`` without Python item loops."""
        if max_len < 1:
            raise ValueError("max_len must be >= 1")
        if _NUMPY_AVAILABLE and isinstance(self.values, np.ndarray):
            return self._padded_cpu(indices, max_len, pad_value, tail)
        _require_torch()
        if indices is None:
            idx = torch.arange(self.num_sequences, dtype=torch.long)
        elif isinstance(indices, torch.Tensor):
            idx = indices.to(dtype=torch.long)
        else:
            idx = torch.tensor(list(indices), dtype=torch.long)

        starts = self.offsets[idx].to(dtype=torch.long)
        ends = self.offsets[idx + 1].to(dtype=torch.long)
        raw_lens = (ends - starts).clamp(min=0)
        kept_lens = raw_lens.clamp(max=max_len)
        read_starts = torch.where(tail & (raw_lens > max_len), ends - kept_lens, starts)

        batch_size = int(idx.shape[0])
        positions = torch.arange(max_len, dtype=torch.long).unsqueeze(0)  # (1, max_len)
        valid = positions < kept_lens.unsqueeze(1)
        gather_idx = (read_starts.unsqueeze(1) + positions).clamp(max=max(0, int(self.values.shape[0]) - 1))

        out = torch.full((batch_size, max_len), pad_value, dtype=self.values.dtype)
        if self.values.numel() > 0:
            gathered = self.values[gather_idx]
            out[valid] = gathered[valid]
        return out, kept_lens

    def _padded_cpu(self, indices: Any, width: int, pad: int | float, tail: bool) -> tuple[NDArray[Any], NDArray[Any]]:
        if indices is None:
            ids = np.arange(self.num_sequences, dtype=np.intp)
        else:
            ids = np.asarray(indices)
            if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
                raise ValueError("expected one-dimensional integer sequence indices")
            if np.any(ids < 0) or np.any(ids >= self.num_sequences):
                raise IndexError("sequence index out of bounds")
            ids = ids.astype(np.intp, copy=False)
        starts = self.offsets[ids].astype(np.int64, copy=False)
        ends = self.offsets[ids + 1].astype(np.int64, copy=False)
        kept = np.minimum(ends - starts, width)
        if tail:
            starts = ends - kept
        out = np.full((len(ids), width), pad, dtype=self.values.dtype)
        if self.values.size and len(ids):
            positions = np.arange(width, dtype=np.int64)
            indices = starts[:, None] + positions
            valid = positions < kept[:, None]
            out[valid] = self.values[indices[valid]]
        return out, kept


def list_array_to_csr_numpy(
    arr: pa.Array | pa.ChunkedArray,
    *,
    writable: bool = False,
    allow_chunk_combine: bool = True,
) -> ArrowCSRSequence:
    """Borrow only the values belonging to this slice and rebase offsets when needed."""
    if arr.null_count:
        raise ValueError(f"Zero-copy CSR view does not support outer nulls (null_count={arr.null_count})")
    flat = _single_chunk(arr, allow_chunk_combine=allow_chunk_combine)
    if not isinstance(flat, (pa.ListArray, pa.LargeListArray)):
        raise TypeError(f"Expected ListArray or LargeListArray, got {type(flat).__name__}")
    offsets = arrow_array_to_numpy(flat.offsets)
    values = arrow_array_to_numpy(flat.flatten())
    if offsets[0] != 0:
        offsets = offsets - offsets[0]
        offsets.flags.writeable = writable
    elif writable:
        offsets = offsets.copy()
    return ArrowCSRSequence(offsets, values.copy() if writable else values)


def list_array_to_csr_torch(
    arr: pa.Array | pa.ChunkedArray,
    *,
    writable: bool = False,
    allow_chunk_combine: bool = True,
) -> ArrowCSRSequence:
    """Convert an Arrow ``ListArray`` or ``LargeListArray`` to zero-copy CSR PyTorch tensors."""
    _require_torch()
    if arr.null_count:
        raise ValueError(f"Zero-copy CSR view does not support outer nulls (null_count={arr.null_count})")
    flat = _single_chunk(arr, allow_chunk_combine=allow_chunk_combine)
    if not isinstance(flat, (pa.ListArray, pa.LargeListArray)):
        raise TypeError(f"Expected ListArray or LargeListArray, got {type(flat).__name__}")
    offsets_t = arrow_array_to_torch(flat.offsets, writable=writable, allow_chunk_combine=False)
    values_t = arrow_array_to_torch(flat.values, writable=writable, allow_chunk_combine=False)
    return ArrowCSRSequence(offsets=offsets_t, values=values_t)


def encode_string_list_arrow(
    list_arr: pa.Array | pa.ChunkedArray,
    vocab: pa.Array | Sequence[str],
    *,
    unknown_id: int = -1,
    allow_chunk_combine: bool = True,
) -> pa.ListArray:
    """Tokenize ragged string sequences entirely in C++ PyArrow without Python loops."""
    if list_arr.null_count:
        raise ValueError(f"Cannot tokenize ListArray with outer nulls (null_count={list_arr.null_count})")
    flat = _single_chunk(list_arr, allow_chunk_combine=allow_chunk_combine)
    if not isinstance(flat, (pa.ListArray, pa.LargeListArray)):
        raise TypeError(f"Expected ListArray or LargeListArray, got {type(flat).__name__}")
    vocab_arr = vocab if isinstance(vocab, pa.Array) else pa.array(vocab, type=flat.values.type)
    if flat.values.type != vocab_arr.type:
        vocab_arr = pc.cast(vocab_arr, flat.values.type)
    # Trim offsets/values cleanly when list_arr is a slice of a larger ListArray.
    if len(flat) == 0:
        return pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))
    start_off = int(flat.offsets[0].as_py())
    end_off = int(flat.offsets[len(flat)].as_py())
    raw_offsets = pc.subtract(flat.offsets, start_off) if start_off != 0 else flat.offsets
    raw_values = flat.values.slice(start_off, end_off - start_off)

    mapped = pc.index_in(raw_values, value_set=vocab_arr)
    filled = pc.fill_null(mapped, unknown_id)
    casted = pc.cast(filled, pa.int32())
    return pa.ListArray.from_arrays(pc.cast(raw_offsets, pa.int32()), casted)


def query_arrow(conn: Any, sql: str, params: Any = None) -> pa.Table:
    """Execute a DuckDB 2.0 query via ``conn.sql`` and return a zero-copy ``pyarrow.Table``."""
    _require_duckdb()
    rel = conn.sql(sql, params=params) if params is not None else conn.sql(sql)
    return cast(pa.Table, rel.to_arrow_table())


def stream_arrow(conn: Any, sql: str, params: Any = None, *, batch_size: int = 65_536) -> pa.RecordBatchReader:
    """Stream a DuckDB 2.0 query via the Arrow C Stream interface without full materialization."""
    _require_duckdb()
    rel = conn.sql(sql, params=params) if params is not None else conn.sql(sql)
    return cast(pa.RecordBatchReader, rel.to_arrow_reader(batch_size=batch_size))


def transform_arrow_sql(
    tables: dict[str, pa.Table | pa.RecordBatchReader],
    sql: str,
    params: Any = None,
    *,
    memory_limit: str = "1400MB",
    threads: int = 3,
) -> pa.Table:
    """Run vectorized SQL transformations directly over registered Arrow tables zero-copy."""
    _require_duckdb()
    with duckdb.connect(":memory:", config={"threads": threads, "memory_limit": memory_limit}) as con:
        for name, data in tables.items():
            con.register(name, data)
        return query_arrow(con, sql, params=params)


def write_arrow_ipc(table: pa.Table, path: Path) -> Path:
    """Atomically write an uncompressed ``.arrow`` IPC file suitable for zero-copy mmap reads."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f"{out_path.suffix}.tmp")
    options = pa_ipc.IpcWriteOptions(compression=None)
    with pa.OSFile(str(tmp_path), "wb") as sink:
        with pa_ipc.new_file(sink, table.schema, options=options) as writer:
            writer.write_table(table)
    os.replace(tmp_path, out_path)
    return out_path


def mmap_arrow_ipc(path: Path) -> tuple[pa.MemoryMappedFile, pa_ipc.RecordBatchFileReader]:
    """Open an uncompressed ``.arrow`` IPC file via OS mmap for zero-copy batch access."""
    source = pa.memory_map(str(path), "r")
    reader = pa_ipc.open_file(source)
    return source, reader


def read_arrow_ipc_mmap(path: Path) -> pa.Table:
    """Read an uncompressed ``.arrow`` IPC file zero-copy via OS memory mapping."""
    source, reader = mmap_arrow_ipc(path)
    try:
        return cast(pa.Table, reader.read_all())
    finally:
        source.close()


class ArrowBatchLoader:
    """Stream bounded column views. A source chunk boundary can end a batch early."""

    def __init__(
        self,
        source: pa.Table | pa.RecordBatchReader,
        *,
        batch_size: int = 512,
        columns: Sequence[str] | None = None,
        writable: bool = False,
        backend: str = "numpy",
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if backend == "numpy":
            _require_numpy()
        elif backend == "torch":
            _require_torch()
        else:
            raise ValueError("backend must be numpy or torch")
        self.backend = backend
        self.source = source
        self.batch_size = int(batch_size)
        self.columns = list(columns) if columns is not None else None
        self.writable = writable

    def _convert_column(self, col: pa.Array) -> Tensor | ArrowCSRSequence:
        if isinstance(col.type, (pa.ListType, pa.LargeListType)):
            csr = list_array_to_csr_numpy if self.backend == "numpy" else list_array_to_csr_torch
            return csr(col, writable=self.writable)
        fixed = isinstance(col.type, pa.FixedSizeListType)
        if self.backend == "torch":
            tensor = fixed_size_list_to_torch if fixed else arrow_array_to_torch
            return tensor(col, writable=self.writable)
        view = fixed_size_list_to_numpy(col) if fixed else arrow_array_to_numpy(col)
        return view.copy() if self.writable else view

    def __iter__(self) -> Iterator[dict[str, Tensor | ArrowCSRSequence]]:
        batches = self.source.to_reader() if isinstance(self.source, pa.Table) else self.source
        for batch in batches:
            cols = self.columns if self.columns is not None else batch.schema.names
            for start in range(0, batch.num_rows, self.batch_size):
                chunk = batch.slice(start, self.batch_size)
                yield {name: self._convert_column(chunk.column(name)) for name in cols}
