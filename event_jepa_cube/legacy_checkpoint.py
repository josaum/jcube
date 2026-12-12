"""Read a single contiguous historical matrix. Metadata is disassembled, never unpickled."""

from __future__ import annotations

import pickletools
from pathlib import Path
from typing import Any
from zipfile import ZIP_STORED, ZipFile

_STORAGE = {"torch FloatStorage": "f4", "torch DoubleStorage": "f8", "torch HalfStorage": "f2"}


def _layout(metadata: bytes) -> tuple[str, int, int]:
    ops = ((op.name, arg, i) for op, arg, i in pickletools.genops(metadata) if op.name not in {"BINPUT", "LONG_BINPUT"})

    def read(kind: str, value: Any = None) -> Any:
        name, arg, _ = next(ops)
        if name != kind or (value is not None and value != arg):
            raise ValueError("unsupported embedding checkpoint layout")
        return arg

    def integer() -> int:
        name, arg, _ = next(ops)
        if name not in {"BININT", "BININT1", "BININT2", "LONG1"} or type(arg) is not int:
            raise ValueError("expected a tensor dimension")
        return int(arg)

    read("PROTO", 2)
    kind, arg, _ = next(ops)
    ordered = (kind, arg) == ("GLOBAL", "collections OrderedDict")
    wrapped = ordered or kind == "EMPTY_DICT"
    if ordered:
        read("EMPTY_TUPLE")
        read("REDUCE")
    if wrapped:
        read("BINUNICODE")
        read("GLOBAL", "torch._utils _rebuild_tensor_v2")
    elif (kind, arg) != ("GLOBAL", "torch._utils _rebuild_tensor_v2"):
        raise ValueError("expected one historical embedding tensor")
    read("MARK")
    read("MARK")
    read("BINUNICODE", "storage")
    storage = read("GLOBAL")
    if storage not in _STORAGE:
        raise ValueError("expected floating-point storage")
    read("BINUNICODE", "0")
    read("BINUNICODE")
    size = integer()
    read("TUPLE")
    read("BINPERSID")
    offset, rows, width = integer(), integer(), integer()
    read("TUPLE2")
    strides = (integer(), integer())
    read("TUPLE2")
    if offset != 0 or min(rows, width) <= 0 or size != rows * width or strides != (width, 1):
        raise ValueError("expected a complete contiguous embedding matrix")
    read("NEWFALSE")
    if ordered:
        read("BINGET", 0)
    else:
        read("GLOBAL", "collections OrderedDict")
    read("EMPTY_TUPLE")
    read("REDUCE")
    read("TUPLE")
    read("REDUCE")
    if wrapped:
        read("SETITEM")
    end, _, pos = next(ops)
    if ordered and end == "EMPTY_DICT":
        read("BINUNICODE", "_metadata")
        read("BINGET", 0)
        read("EMPTY_TUPLE")
        read("REDUCE")
        read("BINUNICODE", "")
        read("EMPTY_DICT")
        read("BINUNICODE", "version")
        integer()
        read("SETITEM")
        read("SETITEM")
        read("SETITEM")
        read("BUILD")
        end, _, pos = next(ops)
    if end != "STOP" or pos != len(metadata) - 1:
        raise ValueError("ambiguous embedding checkpoint")
    return _STORAGE[storage], rows, width


def load_legacy_matrix(path: Path, rows: int | None) -> Any:
    import numpy as np

    with ZipFile(path) as archive:
        names = archive.namelist()
        meta = [k for k in names if k.endswith("/data.pkl")]
        if len(set(names)) != len(names) or len(meta) != 1 or archive.getinfo(meta[0]).file_size > 65536:
            raise ValueError("expected one tensor metadata record")
        prefix = meta[0].removesuffix("data.pkl")
        try:
            fmt, count, dim = _layout(archive.read(meta[0]))
        except (StopIteration, OverflowError, IndexError) as exc:
            raise ValueError("incomplete embedding checkpoint") from exc
        if rows is not None and count != rows:
            raise ValueError("node vocabulary and embeddings have different numbers of rows")
        byteorder = prefix + "byteorder"
        order = b"little"
        if byteorder in names:
            if archive.getinfo(byteorder).file_size > 6:
                raise ValueError("invalid tensor byte order")
            order = archive.read(byteorder)
        if order not in (b"little", b"big"):
            raise ValueError("invalid tensor byte order")
        dtype = np.dtype(("<" if order == b"little" else ">") + fmt)
        key = prefix + "data/0"
        if [k for k in names if k.startswith(prefix + "data/")] != [key]:
            raise ValueError("expected exactly one embedding storage")
        info = archive.getinfo(key)
        if (
            info.compress_type != ZIP_STORED
            or info.file_size != info.compress_size
            or info.file_size != count * dim * dtype.itemsize
        ):
            raise ValueError("invalid embedding storage size or compression")
        matrix = np.frombuffer(archive.read(info), dtype=dtype).reshape(count, dim)
    with np.errstate(over="ignore"):
        matrix = matrix.astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError("expected finite float32 embeddings")
    return matrix
