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
from collections.abc import Mapping, Sequence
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
        if hasattr(lib, "jcube_tailflow_score_table"):
            lib.jcube_tailflow_score_table.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_double,
            ]
            lib.jcube_tailflow_score_table.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_column_signature"):
            lib.jcube_column_signature.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            lib.jcube_column_signature.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_table_column_signatures"):
            lib.jcube_table_column_signatures.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            lib.jcube_table_column_signatures.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_evt_calibrate"):
            lib.jcube_evt_calibrate.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_double,
            ]
            lib.jcube_evt_calibrate.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_rolling_evt_calibrate"):
            lib.jcube_rolling_evt_calibrate.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_uint32,
                ctypes.c_double,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_size_t,
            ]
            lib.jcube_rolling_evt_calibrate.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_parse_tbox"):
            lib.jcube_parse_tbox.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
            ]
            lib.jcube_parse_tbox.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_cdata_column_signature"):
            lib.jcube_cdata_column_signature.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.jcube_cdata_column_signature.restype = ctypes.c_int32
        if hasattr(lib, "jcube_cdata_tail_profile"):
            lib.jcube_cdata_tail_profile.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_double,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
            ]
            lib.jcube_cdata_tail_profile.restype = ctypes.c_int32
        if hasattr(lib, "jcube_tail_profile"):
            lib.jcube_tail_profile.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            lib.jcube_tail_profile.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_score_edge_ipc"):
            lib.jcube_score_edge_ipc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
            lib.jcube_score_edge_ipc.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_level_split_ipc"):
            lib.jcube_level_split_ipc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_double,
                ctypes.c_double,
            ]
            lib.jcube_level_split_ipc.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_detect_placeholders_ipc"):
            lib.jcube_detect_placeholders_ipc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_double,
                ctypes.c_double,
            ]
            lib.jcube_detect_placeholders_ipc.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_inherited_walk_ipc"):
            lib.jcube_inherited_walk_ipc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
            ]
            lib.jcube_inherited_walk_ipc.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_decision_audit_ipc"):
            lib.jcube_decision_audit_ipc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
            ]
            lib.jcube_decision_audit_ipc.restype = arrow_ipc._IpcBuffer
        if hasattr(lib, "jcube_relation_encode_ipc"):
            lib.jcube_relation_encode_ipc.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.jcube_relation_encode_ipc.restype = arrow_ipc._IpcBuffer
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


def tailflow_score_table(table: pa.Table, *, nu: float = 4.0) -> pa.Array | None:
    """Zero-shot heavy-tailed anomaly scoring for any numeric Arrow table in pure Rust (zero torch)."""
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_tailflow_score_table"):
        return None
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    packed = sink.getvalue()
    payload = arrow_ipc._consume_ipc_buffer(
        lib,
        lib.jcube_tailflow_score_table(packed.address, packed.size, float(nu)),
    )
    out = ipc.open_stream(pa.BufferReader(payload)).read_all()
    return out.column("anomaly_score").combine_chunks()


class _ArrowSchema(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("metadata", ctypes.c_char_p),
        ("flags", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class _ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.c_void_p),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


def column_signature(column: pa.Array | pa.ChunkedArray, *, seed: int = 42) -> list[float] | None:
    """Compute the 12-feature Atlas binder column signature in pure Rust.

    Uses zero-copy Arrow C Data Interface (pointer handoff, zero IPC serialization)
    whenever available; falls back to Arrow IPC stream for multi-chunk arrays.
    """
    lib = _graph_lib()
    if lib is None:
        return None
    if pa.types.is_dictionary(column.type):
        column = column.cast(column.type.value_type)
    if hasattr(lib, "jcube_cdata_column_signature"):
        single = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
        c_arr = _ArrowArray()
        c_sch = _ArrowSchema()
        single._export_to_c(ctypes.addressof(c_arr), ctypes.addressof(c_sch))
        out_buf = (ctypes.c_double * 12)()
        rc = lib.jcube_cdata_column_signature(
            ctypes.addressof(c_arr),
            ctypes.addressof(c_sch),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            out_buf,
        )
        # Release schema (Rust took ownership of c_arr via from_ffi; c_sch was borrowed)
        if c_sch.release:
            release_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(c_sch.release)
            release_fn(ctypes.addressof(c_sch))
        if rc == 0:
            return [float(out_buf[i]) for i in range(12)]
    if not hasattr(lib, "jcube_column_signature"):
        return None
    table = pa.table({"v": column})
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    packed = sink.getvalue()
    arr = _output(lib, lib.jcube_column_signature(packed.address, packed.size, int(seed) & 0xFFFFFFFFFFFFFFFF))
    return [float(x) for x in arr.to_pylist()]


def table_column_signatures(table: pa.Table, *, seed: int = 42) -> dict[str, list[float]] | None:
    """Compute 12-feature signatures for all columns of an Arrow table in parallel (Rayon)."""
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_table_column_signatures"):
        return None
    cols = []
    for name in table.column_names:
        col = table.column(name)
        cols.append(col.cast(col.type.value_type) if pa.types.is_dictionary(col.type) else col)
    decoded = pa.table(cols, names=table.column_names)
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, decoded.schema) as writer:
        writer.write_table(decoded)
    packed = sink.getvalue()
    raw = _output(
        lib,
        lib.jcube_table_column_signatures(packed.address, packed.size, int(seed) & 0xFFFFFFFFFFFFFFFF),
    )
    flat = [float(x) for x in raw.to_pylist()]
    return {name: flat[i * 12 : (i + 1) * 12] for i, name in enumerate(decoded.column_names)}


def evt_calibrate_native(
    cal_scores: Sequence[float] | pa.Array | pa.ChunkedArray,
    test_scores: Sequence[float] | pa.Array | pa.ChunkedArray,
    *,
    threshold_quantile: float = 0.95,
) -> dict[str, Any] | None:
    """Pure-Rust Grimshaw GPD EVT calibration returning exceedance probs, surprise bits & alarm thresholds."""
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_evt_calibrate"):
        return None

    def _pack(vals: Sequence[float] | pa.Array | pa.ChunkedArray) -> pa.Buffer:
        arr = (
            vals.cast(pa.float64())
            if isinstance(vals, (pa.Array, pa.ChunkedArray))
            else pa.array(vals, type=pa.float64())
        )
        t = pa.table({"v": arr})
        s = pa.BufferOutputStream()
        with ipc.new_stream(s, t.schema) as w:
            w.write_table(t)
        return s.getvalue()

    cal_buf = _pack(cal_scores)
    test_buf = _pack(test_scores)
    raw = _output(
        lib,
        lib.jcube_evt_calibrate(
            cal_buf.address,
            cal_buf.size,
            test_buf.address,
            test_buf.size,
            float(threshold_quantile),
        ),
    )
    v = [float(x) for x in raw.to_pylist()]
    m = int(v[7])
    return {
        "threshold": v[0],
        "xi": v[1],
        "sigma": v[2],
        "alarm_thresholds": {0.10: v[3], 0.05: v[4], 0.01: v[5], 0.001: v[6]},
        "exceedance_probs": v[8 : 8 + m],
        "surprise_bits": v[8 + m : 8 + 2 * m],
    }


def rolling_evt_calibrate_native(
    warmup_scores: Sequence[float] | pa.Array | pa.ChunkedArray,
    stream_scores: Sequence[float] | pa.Array | pa.ChunkedArray,
    *,
    threshold_quantile: float = 0.95,
    window_size: int = 500,
    refit_stride: int = 64,
    alarm_alpha: float = 0.05,
    exclude_anomalies: bool = False,
    exclude_alpha: float | None = None,
    min_consecutive_to_exclude: int = 1,
    winsorize_alpha: float | None = None,
    max_consecutive_exclusions: int | None = None,
) -> dict[str, Any] | None:
    """Pure-Rust causal rolling / burst-SPOT EVT calibration over Arrow IPC (zero torch/NumPy)."""
    max_size_t = (1 << 63) - 1
    if window_size < 20 or window_size > 32_000_000:
        raise ValueError("window_size must lie in [20, 32_000_000]")
    if refit_stride < 1 or refit_stride > max_size_t:
        raise ValueError("refit_stride must lie in [1, 2**63 - 1]")
    if not (0.5 <= threshold_quantile < 1.0):
        raise ValueError("threshold_quantile must lie in [0.5, 1.0)")
    if not (0.0 < alarm_alpha <= 1.0):
        raise ValueError("alarm_alpha must lie in (0.0, 1.0]")
    if exclude_alpha is not None and not (0.0 < exclude_alpha <= 1.0):
        raise ValueError("exclude_alpha must lie in (0.0, 1.0]")
    if min_consecutive_to_exclude < 1 or min_consecutive_to_exclude > max_size_t:
        raise ValueError("min_consecutive_to_exclude must lie in [1, 2**63 - 1]")
    if winsorize_alpha is not None and not (0.0 < winsorize_alpha <= 1.0):
        raise ValueError("winsorize_alpha must lie in (0.0, 1.0]")
    if max_consecutive_exclusions is not None and (
        max_consecutive_exclusions < 1 or max_consecutive_exclusions > max_size_t
    ):
        raise ValueError("max_consecutive_exclusions must lie in [1, 2**63 - 1]")

    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_rolling_evt_calibrate"):
        return None

    def _pack(vals: Sequence[float] | pa.Array | pa.ChunkedArray) -> pa.Buffer:
        arr = (
            vals.cast(pa.float64())
            if isinstance(vals, (pa.Array, pa.ChunkedArray))
            else pa.array(vals, type=pa.float64())
        )
        t = pa.table({"v": arr})
        s = pa.BufferOutputStream()
        with ipc.new_stream(s, t.schema) as w:
            w.write_table(t)
        return s.getvalue()

    warm_buf = _pack(warmup_scores)
    stream_buf = _pack(stream_scores)
    raw = _output(
        lib,
        lib.jcube_rolling_evt_calibrate(
            warm_buf.address,
            warm_buf.size,
            stream_buf.address,
            stream_buf.size,
            float(threshold_quantile),
            int(window_size),
            int(refit_stride),
            float(alarm_alpha),
            1 if exclude_anomalies else 0,
            0.0 if exclude_alpha is None else float(exclude_alpha),
            int(min_consecutive_to_exclude),
            0.0 if winsorize_alpha is None else float(winsorize_alpha),
            0 if max_consecutive_exclusions is None else int(max_consecutive_exclusions),
        ),
    )
    v = [float(x) for x in raw.to_pylist()]
    m = int(v[7])
    return {
        "threshold": v[0],
        "xi": v[1],
        "sigma": v[2],
        "alarm_thresholds": {0.10: v[3], 0.05: v[4], 0.01: v[5], 0.001: v[6]},
        "exceedance_probs": v[8 : 8 + m],
        "surprise_bits": v[8 + m : 8 + 2 * m],
    }


_TBOX_FORMAT_CODE: dict[str, int] = {
    "nq": 0,
    "nt": 0,
    "nquads": 0,
    "ntriples": 0,
    "ttl": 1,
    "turtle": 1,
    "jsonld": 2,
    "json-ld": 2,
    "json": 2,
}


def parse_tbox_native(content: str | bytes, *, fmt: str = "turtle") -> pa.Table | None:
    """Parse Turtle (.ttl), N-Quads/N-Triples (.nq/.nt), or JSON-LD (.jsonld) in pure Rust."""
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_parse_tbox"):
        return None
    code = _TBOX_FORMAT_CODE.get(fmt.lower().lstrip("."))
    if code is None:
        raise ValueError(f"Unsupported TBox format: {fmt!r}")
    raw_bytes = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    payload = arrow_ipc._consume_ipc_buffer(
        lib,
        lib.jcube_parse_tbox(ctypes.addressof(buf), len(raw_bytes), code),
    )
    return ipc.open_stream(pa.BufferReader(payload)).read_all()


_REGIME_CODE_MAP: dict[int, str] = {
    0: "insufficient_tail_sample",
    1: "extremistan_infinite_mean",
    2: "extremistan_infinite_variance",
    3: "subexponential_fat_tail",
    4: "bounded_concentrated_tail",
    5: "mediocristan_thin_tail",
}


def tail_profile_native(
    values: Sequence[float] | pa.Array | pa.ChunkedArray,
    *,
    gpd_quantile: float = 0.95,
    kappa_n: int = 100,
    min_tail_exceedances: int = 20,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Run full SCFT + Grimshaw GPD MLE tail profile in pure Rust over Arrow IPC."""
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_tail_profile"):
        return None
    arr_in = (
        values.cast(pa.float64())
        if isinstance(values, (pa.Array, pa.ChunkedArray))
        else pa.array(values, type=pa.float64())
    )
    table = pa.table({"v": arr_in})
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    packed = sink.getvalue()
    raw = _output(
        lib,
        lib.jcube_tail_profile(
            packed.address,
            packed.size,
            float(gpd_quantile),
            int(kappa_n),
            int(min_tail_exceedances),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
        ),
    )
    v = [float(x) for x in raw.to_pylist()]
    n_hills = int(v[21])
    hills = []
    for i in range(n_hills):
        base = 22 + i * 4
        hills.append(
            {
                "quantile": v[base],
                "threshold": v[base + 1],
                "k": int(v[base + 2]),
                "alpha": v[base + 3],
            }
        )
    return {
        "n": int(v[0]),
        "median": v[1],
        "mean": v[2],
        "iqr": v[3],
        "p95": v[4],
        "p99": v[5],
        "max_val": v[6],
        "top_1pct_empirical_share": v[7],
        "top_10pct_empirical_share": v[8],
        "max_to_sum": {1: v[9], 2: v[10], 3: v[11], 4: v[12]},
        "kappa_100": v[13],
        "equivalent_gaussian_n30": v[14],
        "regime": _REGIME_CODE_MAP.get(int(v[15]), "mediocristan_thin_tail"),
        "gpd_p95": {
            "threshold": v[16],
            "xi": v[17],
            "sigma": v[18],
            "tail_fraction": v[19],
            "n_exceedances": int(v[20]),
        },
        "hill_estimates": hills,
    }


def _pack_table_ipc(table: pa.Table) -> pa.Buffer:
    cols = []
    for name in table.column_names:
        col = table.column(name)
        cols.append(col.cast(col.type.value_type) if pa.types.is_dictionary(col.type) else col)
    decoded = pa.table(cols, names=table.column_names)
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, decoded.schema) as writer:
        writer.write_table(decoded)
    return sink.getvalue()


def _pack_placeholders_ipc(
    placeholders: Sequence[str] | Mapping[str, Sequence[str]] | pa.Table | None,
) -> pa.Buffer | None:
    if placeholders is None:
        return None
    if isinstance(placeholders, pa.Table):
        return _pack_table_ipc(placeholders) if placeholders.num_rows > 0 else None
    cols: list[str] = []
    vals: list[str] = []
    if isinstance(placeholders, Mapping):
        for col_name, items in placeholders.items():
            for item in items:
                cols.append(str(col_name))
                vals.append(str(item))
    else:
        for item in placeholders:
            cols.append("")
            vals.append(str(item))
    if not vals:
        return None
    tbl = pa.table(
        {
            "column": pa.array(cols, type=pa.string()),
            "value": pa.array(vals, type=pa.string()),
        }
    )
    return _pack_table_ipc(tbl)


def score_edge_native(
    from_table: pa.Table,
    to_table: pa.Table,
    *,
    is_self_ref: bool = False,
    max_depth: int = 16,
    placeholders: Sequence[str] | Mapping[str, Sequence[str]] | pa.Table | None = None,
) -> dict[str, Any] | None:
    """Score a candidate many-to-one edge (containment, uniqueness, loops, cycles, partition purity) in pure Rust.

    Column layout contract:
    - ``from_table``: ``[ref_col, self_key_col_or_null, part_0, part_1, ...]``
    - ``to_table``: ``[key_col, part_0, part_1, ...]``
    """
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_score_edge_ipc"):
        return None
    from_buf = _pack_table_ipc(from_table)
    to_buf = _pack_table_ipc(to_table)
    pl_buf = _pack_placeholders_ipc(placeholders)
    payload = arrow_ipc._consume_ipc_buffer(
        lib,
        lib.jcube_score_edge_ipc(
            from_buf.address,
            from_buf.size,
            to_buf.address,
            to_buf.size,
            pl_buf.address if pl_buf is not None else 0,
            pl_buf.size if pl_buf is not None else 0,
            1 if is_self_ref else 0,
            int(max_depth),
        ),
    )
    out = ipc.open_stream(pa.BufferReader(payload)).read_all()
    return {name: out.column(name)[0].as_py() for name in out.column_names}


def level_split_native(
    child_table: pa.Table,
    parent_table: pa.Table,
    *,
    low_bound: float = 0.10,
    high_bound: float = 0.70,
    placeholders: Sequence[str] | Mapping[str, Sequence[str]] | pa.Table | None = None,
) -> pa.Table | None:
    """Compute complementary fill rates across child and parent sides in parallel pure Rust (Rayon)."""
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_level_split_ipc"):
        return None
    c_buf = _pack_table_ipc(child_table)
    p_buf = _pack_table_ipc(parent_table)
    pl_buf = _pack_placeholders_ipc(placeholders)
    payload = arrow_ipc._consume_ipc_buffer(
        lib,
        lib.jcube_level_split_ipc(
            c_buf.address,
            c_buf.size,
            p_buf.address,
            p_buf.size,
            pl_buf.address if pl_buf is not None else 0,
            pl_buf.size if pl_buf is not None else 0,
            float(low_bound),
            float(high_bound),
        ),
    )
    return ipc.open_stream(pa.BufferReader(payload)).read_all()


def detect_placeholders_native(
    group_col: pa.Array | pa.ChunkedArray | Sequence[Any],
    target_col: pa.Array | pa.ChunkedArray | Sequence[Any],
    *,
    min_groups: int = 3,
    min_group_share: float = 0.5,
    max_edit_ratio: float = 0.35,
) -> pa.Table | None:
    """Detect recurring cross-group placeholder values and lexical variants in pure Rust."""
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_detect_placeholders_ipc"):
        return None
    g_arr = group_col if isinstance(group_col, (pa.Array, pa.ChunkedArray)) else pa.array(group_col)
    t_arr = target_col if isinstance(target_col, (pa.Array, pa.ChunkedArray)) else pa.array(target_col)
    packed = _pack_table_ipc(pa.table({"group": g_arr, "target": t_arr}))
    payload = arrow_ipc._consume_ipc_buffer(
        lib,
        lib.jcube_detect_placeholders_ipc(
            packed.address,
            packed.size,
            int(min_groups),
            float(min_group_share),
            float(max_edit_ratio),
        ),
    )
    return ipc.open_stream(pa.BufferReader(payload)).read_all()


def inherited_walk_native(
    child_table: pa.Table,
    parent_table: pa.Table,
    *,
    max_depth: int = 1,
    placeholders: Sequence[str] | Mapping[str, Sequence[str]] | pa.Table | None = None,
) -> pa.Table | None:
    """Execute a multi-hop inherited read over child and parent Arrow tables in pure Rust.

    Column layout contract:
    - ``child_table``: ``[ref_col, self_key_col_or_null, field_0, field_1, ...]``
    - ``parent_table``: ``[key_col, next_ref_col_or_null, field_0, field_1, ...]``

    Raises ``ValueError`` if ``parent_table`` has duplicate non-blank keys (fan-out guard).
    """
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_inherited_walk_ipc"):
        return None
    c_buf = _pack_table_ipc(child_table)
    p_buf = _pack_table_ipc(parent_table)
    pl_buf = _pack_placeholders_ipc(placeholders)
    try:
        payload = arrow_ipc._consume_ipc_buffer(
            lib,
            lib.jcube_inherited_walk_ipc(
                c_buf.address,
                c_buf.size,
                p_buf.address,
                p_buf.size,
                pl_buf.address if pl_buf is not None else 0,
                pl_buf.size if pl_buf is not None else 0,
                int(max_depth),
            ),
        )
    except RuntimeError as exc:
        if "referenced key is not unique" in str(exc):
            raise ValueError(str(exc)) from exc
        raise
    return ipc.open_stream(pa.BufferReader(payload)).read_all()


def decision_audit_native(
    required: pa.Table,
    observed: pa.Table,
    *,
    support_complete: bool = True,
) -> dict[str, Any] | None:
    """Verify finite-support decision preservation in pure Rust (`jcube_decision_audit_ipc`).

    ``required`` must have non-null UInt64 columns ``(origin, required)`` and ``observed``
    must have non-null UInt64 columns ``(origin, projection)``. Returns ``None`` when the
    native library is disabled (``JCUBE_NO_RUST=1``) or older than this symbol.
    """
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_decision_audit_ipc"):
        return None
    req_tbl = pa.table(
        {
            "origin": required.column("origin").cast(pa.uint64()),
            "required": required.column("required").cast(pa.uint64()),
        }
    )
    obs_tbl = pa.table(
        {
            "origin": observed.column("origin").cast(pa.uint64()),
            "projection": observed.column("projection").cast(pa.uint64()),
        }
    )
    req_buf = _pack_table_ipc(req_tbl)
    obs_buf = _pack_table_ipc(obs_tbl)
    payload = arrow_ipc._consume_ipc_buffer(
        lib,
        lib.jcube_decision_audit_ipc(
            req_buf.address,
            req_buf.size,
            obs_buf.address,
            obs_buf.size,
            1 if support_complete else 0,
        ),
    )
    out = ipc.open_stream(pa.BufferReader(payload)).read_all()
    row = {name: out.column(name)[0].as_py() for name in out.column_names}
    witness: dict[str, Any] | None = None
    if row["has_witness"]:
        witness = {
            "projection": int(row["witness_projection"]),
            "origins": [int(row["witness_origin_a"]), int(row["witness_origin_b"])],
            "required": [int(row["witness_required_a"]), int(row["witness_required_b"])],
        }
    return {
        "finding": str(row["finding"]),
        "required": int(row["required"]),
        "paired": int(row["paired"]),
        "extra": int(row["extra"]),
        "complete": bool(row["complete"]),
        "witness": witness,
    }


def relation_encode_native(
    train_anchors: Sequence[int],
    query_anchors: Sequence[int],
    observations: pa.Table,
) -> tuple[pa.Table, dict[str, Any]] | None:
    """Fit renaming-invariant conditional path embeddings in pure Rust (`jcube_relation_encode_ipc`).

    ``observations`` must contain columns ``(anchor, path, value)`` castable to UInt64
    (``value`` may contain nulls). Returns ``(embeddings_table, metadata)`` or ``None`` when
    the native library is unavailable.
    """
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_relation_encode_ipc"):
        return None

    def _validate_u64_ids(vals: Sequence[int], label: str) -> list[int]:
        out_ids: list[int] = []
        for x in vals:
            if isinstance(x, bool) or not isinstance(x, int) or x < 0 or x > 0xFFFFFFFFFFFFFFFF:
                raise ValueError(f"{label} must contain integers in [0, 2^64 - 1], got {x!r}")
            out_ids.append(x)
        return out_ids

    clean_train = _validate_u64_ids(train_anchors, "train_anchors")
    clean_query = _validate_u64_ids(query_anchors, "query_anchors")
    obs_tbl = pa.table(
        {
            "anchor": observations.column("anchor").cast(pa.uint64()),
            "path": observations.column("path").cast(pa.uint64()),
            "value": observations.column("value").cast(pa.uint64()),
        }
    )
    obs_buf = _pack_table_ipc(obs_tbl)
    train_arr = (ctypes.c_uint64 * len(clean_train))(*clean_train)
    query_arr = (ctypes.c_uint64 * len(clean_query))(*clean_query)
    payload = arrow_ipc._consume_ipc_buffer(
        lib,
        lib.jcube_relation_encode_ipc(
            train_arr if len(train_anchors) else None,
            len(train_anchors),
            query_arr if len(query_anchors) else None,
            len(query_anchors),
            obs_buf.address,
            obs_buf.size,
        ),
    )
    out = ipc.open_stream(pa.BufferReader(payload)).read_all()
    meta_raw = out.schema.metadata or {}

    def _m(k: bytes, default: str = "") -> str:
        raw = meta_raw.get(k)
        return raw.decode("utf-8") if raw is not None else default

    meta = {
        "training_sha256": _m(b"jcube.training_sha256"),
        "features": int(_m(b"jcube.features", "0")),
        "paths": int(_m(b"jcube.paths", "0")),
        "train_anchors": int(_m(b"jcube.train_anchors", "0")),
    }
    return out, meta
