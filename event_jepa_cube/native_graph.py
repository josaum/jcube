"""Optional Rust setup kernels through JCUBE's existing Arrow IPC C ABI.

No PyO3, NumPy C ABI, compiler-on-import or CUDA dependency. Arrow IPC owns
the boundary: private input buffers remain alive and immutable for each
synchronous call; Rust output is copied into Python-owned bytes and freed.
These transfers are intentionally included in the performance measurements.
``JCUBE_NO_RUST=1`` selects the unchanged Python reference implementation.
"""

from __future__ import annotations

import ctypes
import hashlib
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, cast

import pyarrow as pa
import pyarrow.ipc as ipc

from . import arrow_ipc

_CONFIGURED: ctypes.CDLL | None = None


def _graph_lib() -> ctypes.CDLL | None:
    global _CONFIGURED
    lib = cast(ctypes.CDLL | None, arrow_ipc._get_rust_lib())
    if lib is None or not hasattr(lib, "jcube_graph_abi_version"):
        return None  # Existing pre-kernel IPC libraries remain supported.
    if lib is not _CONFIGURED:
        lib.jcube_graph_abi_version.argtypes = []
        lib.jcube_graph_abi_version.restype = ctypes.c_uint32
        if lib.jcube_graph_abi_version() != 1:
            raise RuntimeError("unsupported native graph ABI; rebuild the pinned JCUBE Rust crate")
        lib.jcube_graph_identity_keys.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.jcube_graph_identity_keys.restype = arrow_ipc._IpcBuffer
        lib.jcube_graph_lcg_samples.argtypes = [ctypes.c_uint32, ctypes.c_size_t, ctypes.c_uint32]
        lib.jcube_graph_lcg_samples.restype = arrow_ipc._IpcBuffer
        _CONFIGURED = lib
    return lib


@lru_cache(maxsize=4)
def _library_digest(path: str, modified_ns: int, size: int) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def backend_info() -> dict[str, Any]:
    """Record the actual binary in training receipts and resume contracts."""
    lib = _graph_lib()
    path = arrow_ipc._RUST_LIB_PATH if lib is not None else None
    digest = None
    if path is not None:
        stat = path.stat()
        digest = _library_digest(str(path), stat.st_mtime_ns, stat.st_size)
    return {
        "engine": "rust-graph-v1" if lib is not None else "python-reference",
        "abi_version": 1 if lib is not None else None,
        "library_sha256": digest,
    }


def _output(lib: ctypes.CDLL, result: arrow_ipc._IpcBuffer) -> pa.Array:
    payload = arrow_ipc._consume_ipc_buffer(lib, result)
    table = ipc.open_stream(pa.BufferReader(payload)).read_all()
    return table.column("values").combine_chunks()


def identity_keys(node_ids: Sequence[str] | pa.Array | pa.ChunkedArray) -> pa.Array | None:
    """Return exact external-sha256-v1 keys, or None when native is disabled.

    A collision or duplicate is an input error, never a reason to fall back.
    Nulls and unsupported column types are rejected before crossing the ABI.
    """
    lib = _graph_lib()
    if lib is None:
        return None
    ids = node_ids if isinstance(node_ids, (pa.Array, pa.ChunkedArray)) else pa.array(node_ids, type=pa.large_string())
    if not (pa.types.is_string(ids.type) or pa.types.is_large_string(ids.type)):
        raise ValueError("external node IDs must be Arrow strings")
    if ids.null_count:
        raise ValueError("external node IDs must not be null")
    table = pa.Table.from_arrays([ids], names=["node_id"])
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=4_000_000)
    packed = sink.getvalue()
    try:
        # packed is private to this call; no concurrent writer can access it.
        return _output(lib, lib.jcube_graph_identity_keys(packed.address, packed.size))
    except RuntimeError as error:
        if "duplicate external IDs or stable identity hash collision" in str(error):
            raise ValueError(str(error)) from error
        raise


def lcg_samples(numel: int, seed: int, *, normal: bool) -> pa.Array | None:
    """Return the reference LCG/Box-Muller stream in float32, with no Torch RNG."""
    if numel < 0 or numel > (2**63 - 1) // 4:
        raise ValueError("invalid random sample count")
    lib = _graph_lib()
    if lib is None:
        return None
    return _output(lib, lib.jcube_graph_lcg_samples(0 if normal else 1, numel, int(seed) & 0xFFFFFFFF))
