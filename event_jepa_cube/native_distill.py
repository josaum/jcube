"""Pure-Rust C-ABI bindings for calibrated latent distillation, trust-region scaling, and Eq. (4) loss.

Zero PyO3, zero NumPy C ABI, zero CUDA, and zero PyTorch (`INV-002`, `INV-003`).
Uses ``libjcube_arrow_ipc`` via ``ctypes`` (preserving ``jcube_graph_abi_version() == 1``)
and respects ``JCUBE_NO_RUST=1`` for transparent NumPy fallback parity.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc

from . import arrow_ipc
from .native_graph import _graph_lib, _pack_table_ipc

_DISTILL_CONFIGURED: ctypes.CDLL | None = None

TOPOLOGY_TO_CODE: dict[str, int] = {
    "rank6": 0,
    "static": 1,
    "ordered": 2,
    "random_inner": 2,
    "random_outer": 2,
    "random_both": 2,
    "split": 3,
}

FLAG_CALIBRATED_SPLIT = 1 << 0
FLAG_SYMMETRIC_GATES = 1 << 1
FLAG_DYNAMIC_ENERGY_NORM = 1 << 2
FLAG_PARAMS_VALIDATED = 1 << 3

_F64_PTR = ctypes.POINTER(ctypes.c_double)
_USIZE_PTR = ctypes.POINTER(ctypes.c_size_t)


def _distill_lib() -> ctypes.CDLL | None:
    """Return configured ``libjcube_arrow_ipc`` if distill C-ABI exports are present."""
    global _DISTILL_CONFIGURED
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_distill_forward_fused_f64"):
        return None
    if lib is not _DISTILL_CONFIGURED:
        lib.jcube_distill_bake_fused_f64.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
        ]
        lib.jcube_distill_bake_fused_f64.restype = ctypes.c_int32

        lib.jcube_distill_forward_fused_f64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            _F64_PTR,
        ]
        lib.jcube_distill_forward_fused_f64.restype = ctypes.c_int32

        lib.jcube_distill_arrow_forward_ipc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
        ]
        lib.jcube_distill_arrow_forward_ipc.restype = arrow_ipc._IpcBuffer

        lib.jcube_distill_trust_region_latent_f64.argtypes = [
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
        ]
        lib.jcube_distill_trust_region_latent_f64.restype = ctypes.c_int32

        lib.jcube_distill_trust_region_head_f64.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
        ]
        lib.jcube_distill_trust_region_head_f64.restype = ctypes.c_int32

        lib.jcube_distill_temporal_loss_f64.argtypes = [
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _USIZE_PTR,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
        ]
        lib.jcube_distill_temporal_loss_f64.restype = ctypes.c_int32

        _DISTILL_CONFIGURED = lib
    return lib


def has_rust_distill() -> bool:
    """Return ``True`` when the pure-Rust latent distillation kernels are active."""
    return _distill_lib() is not None


def _as_c_f64(arr: np.ndarray) -> np.ndarray:
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ptr_f64(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return ctypes.cast(0, _F64_PTR)
    return arr.ctypes.data_as(_F64_PTR)


def bake_fused_matrices_native(
    *,
    dim: int,
    units: int,
    block_dim: int,
    a: np.ndarray,
    c: np.ndarray,
    angles: np.ndarray,
    outer_left_signs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bake fused ``(U*d, D)`` encode and ``(D, U*d)`` decode matrices in pure Rust."""
    lib = _distill_lib()
    if lib is None:
        raise RuntimeError("JCube native distill library unavailable; rebuild rust/Cargo.toml")
    a_c = _as_c_f64(a.reshape(-1))
    c_c = _as_c_f64(c.reshape(-1))
    ang_c = _as_c_f64(angles.reshape(-1))
    outer_c = None if outer_left_signs is None else _as_c_f64(outer_left_signs.reshape(-1))
    ud = units * block_dim
    out_a = np.empty((ud, dim), dtype=np.float64)
    out_c = np.empty((dim, ud), dtype=np.float64)
    rc = lib.jcube_distill_bake_fused_f64(
        dim,
        units,
        block_dim,
        _ptr_f64(a_c),
        _ptr_f64(c_c),
        _ptr_f64(ang_c),
        _ptr_f64(outer_c),
        _ptr_f64(out_a),
        _ptr_f64(out_c),
    )
    if rc != 0:
        raise ValueError("native jcube_distill_bake_fused_f64 rejected parameters")
    return out_a, out_c


def apply_latent_trust_region_native(
    parent: np.ndarray,
    adapted: np.ndarray,
    *,
    row_contrast_bound: float,
    max_logit_range: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Theorem 6 pure-latent $O(D)$ trust-region scaling in pure Rust."""
    lib = _distill_lib()
    if lib is None:
        raise RuntimeError("JCube native distill library unavailable; rebuild rust/Cargo.toml")
    p_c = _as_c_f64(parent)
    a_c = _as_c_f64(adapted)
    if p_c.ndim != 2 or a_c.shape != p_c.shape:
        raise ValueError("parent and adapted must be matching 2D arrays")
    n_rows, dim = p_c.shape
    out_bounded = np.empty_like(p_c)
    out_scales = np.empty(n_rows, dtype=np.float64)
    rc = lib.jcube_distill_trust_region_latent_f64(
        _ptr_f64(p_c),
        _ptr_f64(a_c),
        n_rows,
        dim,
        float(row_contrast_bound),
        float(max_logit_range),
        float(eps),
        _ptr_f64(out_bounded),
        _ptr_f64(out_scales),
    )
    if rc != 0:
        raise ValueError("native jcube_distill_trust_region_latent_f64 rejected inputs")
    return out_bounded, out_scales


def apply_head_trust_region_native(
    parent: np.ndarray,
    adapted: np.ndarray,
    student_head: np.ndarray,
    *,
    max_logit_range: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Theorem 6 streaming exact-head $O(VD)$ trust-region scaling in pure Rust (zero N x V allocation)."""
    lib = _distill_lib()
    if lib is None:
        raise RuntimeError("JCube native distill library unavailable; rebuild rust/Cargo.toml")
    p_c = _as_c_f64(parent)
    a_c = _as_c_f64(adapted)
    w_c = _as_c_f64(student_head)
    if p_c.ndim != 2 or a_c.shape != p_c.shape or w_c.ndim != 2 or w_c.shape[1] != p_c.shape[1]:
        raise ValueError("invalid shapes for head trust region")
    n_rows, dim = p_c.shape
    vocab = w_c.shape[0]
    out_bounded = np.empty_like(p_c)
    out_scales = np.empty(n_rows, dtype=np.float64)
    rc = lib.jcube_distill_trust_region_head_f64(
        _ptr_f64(p_c),
        _ptr_f64(a_c),
        _ptr_f64(w_c),
        n_rows,
        vocab,
        dim,
        float(max_logit_range),
        float(eps),
        _ptr_f64(out_bounded),
        _ptr_f64(out_scales),
    )
    if rc != 0:
        raise ValueError("native jcube_distill_trust_region_head_f64 rejected inputs")
    return out_bounded, out_scales


@dataclass(frozen=True)
class NativeTemporalLossResult:
    """Result from the pure-Rust Eq. (4) temporal-difference loss kernel."""

    loss: float
    state_loss: float
    change_loss: float
    pair_count: int
    gradient: np.ndarray


def temporal_difference_loss_native(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    sequence_offsets: Sequence[int],
    delta_weight: float = 0.1,
    normalize_by_target: bool = True,
    eps: float = 1e-12,
) -> NativeTemporalLossResult:
    """Compute exact Eq. (4) temporal-difference loss and prediction gradient in pure Rust."""
    lib = _distill_lib()
    if lib is None:
        raise RuntimeError("JCube native distill library unavailable; rebuild rust/Cargo.toml")
    if not isinstance(normalize_by_target, bool):
        raise TypeError("normalize_by_target must be a bool")
    if isinstance(delta_weight, bool) or not isinstance(delta_weight, (int, float)):
        raise TypeError("delta_weight must be a finite non-negative number")
    if not math.isfinite(delta_weight) or delta_weight < 0.0:
        raise ValueError("delta_weight must be finite and non-negative")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")

    p_c = _as_c_f64(predicted)
    t_c = _as_c_f64(target)
    if p_c.ndim != 2 or t_c.shape != p_c.shape:
        raise ValueError("predicted and target must be matching 2D arrays")
    n_rows, dim = p_c.shape
    if any(type(v) is not int or v < 0 for v in sequence_offsets):
        raise TypeError("sequence_offsets must contain non-negative integers")
    offsets_c = np.ascontiguousarray(sequence_offsets, dtype=np.uintp)
    out_grad = np.empty_like(p_c)
    out_metrics = np.empty(4, dtype=np.float64)
    rc = lib.jcube_distill_temporal_loss_f64(
        _ptr_f64(p_c),
        _ptr_f64(t_c),
        n_rows,
        dim,
        offsets_c.ctypes.data_as(_USIZE_PTR),
        offsets_c.size,
        float(delta_weight),
        1 if normalize_by_target else 0,
        float(eps),
        _ptr_f64(out_grad),
        _ptr_f64(out_metrics),
    )
    if rc != 0:
        raise ValueError("native jcube_distill_temporal_loss_f64 rejected inputs or overflowed")
    return NativeTemporalLossResult(
        loss=float(out_metrics[0]),
        state_loss=float(out_metrics[1]),
        change_loss=float(out_metrics[2]),
        pair_count=int(out_metrics[3]),
        gradient=out_grad,
    )


class NativeDistillAdapter:
    """Frozen, pre-baked pure-Rust inference adapter with zero per-call matrix setup overhead.

    Create via ``CalibratedLatentAdapter.compile_native()``. Holds contiguous C-order
    ``float64`` buffers owned by Python/NumPy so there are zero Rust heap handles across FFI.
    """

    def __init__(
        self,
        *,
        topology: str,
        dim: int,
        units: int,
        block_dim: int,
        calibrated_split: bool,
        symmetric_gates: bool,
        dynamic_energy_norm: bool,
        rms_eps: float,
        a_mat: np.ndarray,
        c_mat: np.ndarray,
        gains: np.ndarray,
        gamma: np.ndarray,
        inner_left_signs: np.ndarray | None,
        half_left_signs: np.ndarray | None,
    ) -> None:
        if topology not in TOPOLOGY_TO_CODE:
            raise ValueError(f"unsupported topology: {topology!r}")
        self.topology = topology
        self.topology_code = TOPOLOGY_TO_CODE[topology]
        self.dim = int(dim)
        self.units = int(units)
        self.block_dim = int(block_dim)
        self.flags = (
            (FLAG_CALIBRATED_SPLIT if calibrated_split else 0)
            | (FLAG_SYMMETRIC_GATES if symmetric_gates else 0)
            | (FLAG_DYNAMIC_ENERGY_NORM if dynamic_energy_norm else 0)
        )
        self.rms_eps = float(rms_eps)
        self._a_mat = np.ascontiguousarray(a_mat, dtype=np.float64).copy()
        self._c_mat = np.ascontiguousarray(c_mat, dtype=np.float64).copy()
        self._gains = np.ascontiguousarray(gains, dtype=np.float64).copy()
        self._gamma = np.ascontiguousarray(gamma, dtype=np.float64).copy()
        self._inner_ls = (
            None if inner_left_signs is None else np.ascontiguousarray(inner_left_signs, dtype=np.float64).copy()
        )
        self._half_ls = (
            None if half_left_signs is None else np.ascontiguousarray(half_left_signs, dtype=np.float64).copy()
        )
        if (
            not np.isfinite(self._a_mat).all()
            or not np.isfinite(self._c_mat).all()
            or not np.isfinite(self._gains).all()
            or not np.isfinite(self._gamma).all()
        ):
            raise ValueError("NativeDistillAdapter parameters must be finite")
        if self._inner_ls is not None and not np.all(np.isin(self._inner_ls, (-1.0, 1.0))):
            raise ValueError("inner_left_signs must contain only -1 or +1")
        if self._half_ls is not None and not np.all(np.isin(self._half_ls, (-1.0, 1.0))):
            raise ValueError("half_left_signs must contain only -1 or +1")
        for buf in (self._a_mat, self._c_mat, self._gains, self._gamma, self._inner_ls, self._half_ls):
            if buf is not None:
                buf.flags.writeable = False
        self.flags |= FLAG_PARAMS_VALIDATED
        self._a_ptr = _ptr_f64(self._a_mat)
        self._c_ptr = _ptr_f64(self._c_mat)
        self._gains_ptr = _ptr_f64(self._gains)
        self._gamma_ptr = _ptr_f64(self._gamma)
        self._inner_ptr = _ptr_f64(self._inner_ls)
        self._half_ptr = _ptr_f64(self._half_ls)

    def forward(
        self,
        h10: np.ndarray,
        h20: np.ndarray,
        h30: np.ndarray,
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run zero-copy pure-Rust inference directly into ``out`` (or a fresh contiguous array)."""
        lib = _distill_lib()
        if lib is None:
            raise RuntimeError("JCube native distill library unavailable; rebuild rust/Cargo.toml")
        h10_c = _as_c_f64(h10)
        h20_c = _as_c_f64(h20)
        h30_c = _as_c_f64(h30)
        if h10_c.ndim != 2 or h20_c.shape != h10_c.shape or h30_c.shape != h10_c.shape or h30_c.shape[1] != self.dim:
            raise ValueError(f"h10, h20, h30 must have matching shape (N, {self.dim})")
        n_rows = h30_c.shape[0]
        if out is None:
            out_c = np.empty((n_rows, self.dim), dtype=np.float64)
        else:
            if out.shape != (n_rows, self.dim) or out.dtype != np.float64 or not out.flags["C_CONTIGUOUS"]:
                raise ValueError(f"out must be C-contiguous float64 with shape ({n_rows}, {self.dim})")
            out_c = out

        rc = lib.jcube_distill_forward_fused_f64(
            self.topology_code,
            self.dim,
            self.units,
            self.block_dim,
            self.flags,
            self.rms_eps,
            self._a_ptr,
            self._c_ptr,
            self._gains_ptr,
            self._gamma_ptr,
            self._inner_ptr,
            self._half_ptr,
            _ptr_f64(h10_c),
            _ptr_f64(h20_c),
            _ptr_f64(h30_c),
            n_rows,
            _ptr_f64(out_c),
        )
        if rc != 0:
            raise ValueError("native jcube_distill_forward_fused_f64 rejected inputs")
        return out_c

    def arrow_forward(self, table: pa.Table) -> pa.Table:
        """Run pure-Rust keyed Arrow IPC inference enforcing strict ``node_id`` invariants (`INV-005`/`INV-013`)."""
        lib = _distill_lib()
        if lib is None:
            raise RuntimeError("JCube native distill library unavailable; rebuild rust/Cargo.toml")
        required = ("node_id", "h10", "h20", "h30")
        if any(col not in table.schema.names for col in required):
            raise ValueError(f"Arrow table must contain columns {required}")
        raw = _pack_table_ipc(table.select(list(required)))
        buf = lib.jcube_distill_arrow_forward_ipc(
            raw.address,
            raw.size,
            self.topology_code,
            self.dim,
            self.units,
            self.block_dim,
            self.flags,
            self.rms_eps,
            self._a_ptr,
            self._c_ptr,
            self._gains_ptr,
            self._gamma_ptr,
            self._inner_ptr,
            self._half_ptr,
        )
        payload = arrow_ipc._consume_ipc_buffer(lib, buf)
        return cast(pa.Table, pa_ipc.open_stream(pa.BufferReader(payload)).read_all())
