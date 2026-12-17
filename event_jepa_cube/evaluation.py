"""Leakage-aware evaluation, causal graph truncation, and shared graph storage utilities."""

from __future__ import annotations

import math
import re
import tempfile
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from .arrow_ipc import ArrowIpcSharedTensor, ArrowIpcTensorView
from .sequence import EventSequence


def truncate_sequence_at_time(sequence: EventSequence, cutoff: float, *, inclusive: bool = True) -> EventSequence:
    """Return only events strictly before (or at) a label/outcome timestamp.

    Use this before fitting a downstream probe so outcome information cannot
    leak into the representation used as a feature.
    """
    embeddings: list[list[float]] = []
    timestamps: list[float] = []
    for embedding, timestamp in zip(sequence.embeddings, sequence.timestamps, strict=False):
        if (inclusive and timestamp <= cutoff) or (not inclusive and timestamp < cutoff):
            embeddings.append(list(embedding))
            timestamps.append(timestamp)
    return EventSequence(embeddings=embeddings, timestamps=timestamps, modality=sequence.modality)


def temporal_probe_split(
    records: list[tuple[EventSequence, Any, float]],
    train_fraction: float = 0.8,
) -> tuple[list[tuple[EventSequence, Any]], list[tuple[EventSequence, Any]]]:
    """Build chronological, time-truncated train/test probe datasets.

    Each record is ``(sequence, label, label_time)``. Records are sorted by
    label time before splitting. Every sequence is truncated at its own label
    time, ensuring no post-outcome event becomes a probe feature.
    """
    if len(records) < 2:
        raise ValueError("At least two probe records are required")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")

    ordered = sorted(records, key=lambda record: record[2])
    split = int(len(ordered) * train_fraction)
    split = min(max(split, 1), len(ordered) - 1)

    def build(subset: list[tuple[EventSequence, Any, float]]) -> list[tuple[EventSequence, Any]]:
        return [(truncate_sequence_at_time(sequence, label_time), label) for sequence, label, label_time in subset]

    return build(ordered[:split]), build(ordered[split:])


def chronological_entity_split(
    entity_ids: Sequence[str],
    timestamps: Sequence[float],
    *,
    train_fraction: float = 0.8,
) -> tuple[list[str], list[str], float]:
    """Split unique entities chronologically by landmark timestamp with zero future leakage.

    Entities are sorted deterministically by ``(timestamp, entity_id)``. Any entities
    sharing the exact boundary timestamp stay on the test side unless all timestamps are
    identical, ensuring ``max(train_time) < min(test_time)`` whenever distinct timestamps
    permit.

    Returns:
        ``(train_ids, test_ids, split_timestamp)`` where ``split_timestamp`` is the
        earliest test timestamp.
    """
    if len(entity_ids) != len(timestamps):
        raise ValueError(f"Length mismatch: {len(entity_ids)} entity_ids vs {len(timestamps)} timestamps")
    if len(entity_ids) < 2:
        raise ValueError("At least two entities are required for a chronological split")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")

    seen: set[str] = set()
    ordered: list[tuple[float, str]] = []
    for raw_id, raw_ts in zip(entity_ids, timestamps, strict=True):
        eid = str(raw_id)
        if not eid:
            raise ValueError("entity_ids must be non-empty strings")
        if eid in seen:
            raise ValueError(f"Duplicate entity_id in chronological split: {eid!r}")
        seen.add(eid)
        ts = float(raw_ts)
        if not math.isfinite(ts):
            raise ValueError(f"Non-finite timestamp for entity {eid!r}: {raw_ts!r}")
        ordered.append((ts, eid))

    ordered.sort(key=lambda item: (item[0], item[1]))
    split = min(max(int(len(ordered) * train_fraction), 1), len(ordered) - 1)

    # Avoid splitting tied timestamps across train and test when a clean boundary exists.
    boundary_ts = ordered[split][0]
    if ordered[split - 1][0] == boundary_ts:
        left = split
        while left > 0 and ordered[left - 1][0] == boundary_ts:
            left -= 1
        right = split
        while right < len(ordered) and ordered[right][0] == boundary_ts:
            right += 1
        if left > 0:
            split = left
        elif right < len(ordered):
            split = right

    train_ids = [eid for _, eid in ordered[:split]]
    test_ids = [eid for _, eid in ordered[split:]]
    return train_ids, test_ids, ordered[split][0]


def truncate_graph_at_cutoffs(
    edges: pa.Table,
    entity_cutoffs: Mapping[str, float],
    *,
    subject_col: str = "subject_id",
    object_col: str = "object_id",
    time_col: str = "t_epoch",
    predicate_col: str | None = "predicate",
    scope_col: str | None = None,
    excluded_predicates: Collection[str] | None = None,
    max_global_time: float | None = None,
    inclusive: bool = True,
    require_finite_time: bool = True,
) -> pa.Table:
    """Filter a temporal edge Arrow table to enforce per-entity causal cutoffs (INV-007).

    For every edge ``(subject_id, object_id, t_epoch)`` (and optional owning ``scope_col``):
    - Any edge whose ``predicate`` is in ``excluded_predicates`` (e.g., mutable
      post-discharge outcome columns) is removed.
    - When ``require_finite_time=True``, edges with null, ``NaN``, or infinite
      timestamps are removed.
    - When ``max_global_time`` is set, edges after the global cutoff are removed.
    - If ``subject_id``, ``object_id``, and/or ``scope_col`` (e.g. an owning
      ``admission_id`` foreign key on child event tables) appears in ``entity_cutoffs``,
      the edge is kept only when ``t_epoch <= min(applicable cutoffs)`` (or strict ``<``
      when ``inclusive=False``). Providing ``scope_col`` blocks 2-hop sibling-edge leakage
      from post-admission child rows (such as ``device -> patient`` edges emitted by a
      post-admission row whose foreign key points to an admission).
    - ``time_col`` must hold numeric timestamps castable to ``float64`` (e.g., epoch
      seconds); Arrow ``timestamp`` columns should be converted to numeric epoch values
      before calling this function.
    """
    required = [subject_col, object_col, time_col]
    if scope_col is not None:
        required.append(scope_col)
    if excluded_predicates:
        if predicate_col is None:
            raise ValueError("predicate_col cannot be None when excluded_predicates is provided")
        required.append(predicate_col)
    missing = [col for col in required if col not in edges.column_names]
    if missing:
        raise ValueError(f"Missing required edge columns: {missing}")

    if max_global_time is not None and not math.isfinite(float(max_global_time)):
        raise ValueError(f"max_global_time must be finite, got {max_global_time!r}")

    clean_keys: list[str] = []
    clean_cutoffs: list[float] = []
    for raw_key, raw_cutoff in entity_cutoffs.items():
        key = str(raw_key)
        if not key:
            raise ValueError("entity_cutoffs keys must be non-empty strings")
        val = float(raw_cutoff)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite cutoff for entity {key!r}: {raw_cutoff!r}")
        clean_keys.append(key)
        clean_cutoffs.append(val)

    if edges.num_rows == 0:
        return edges

    keep_mask: pa.ChunkedArray | pa.Array = pa.array([True] * edges.num_rows, type=pa.bool_())
    t_f64 = pc.cast(edges.column(time_col), pa.float64())

    if require_finite_time:
        finite_mask = pc.and_kleene(pc.is_valid(t_f64), pc.is_finite(t_f64))
        keep_mask = pc.and_kleene(keep_mask, pc.fill_null(finite_mask, False))

    if excluded_predicates and predicate_col is not None:
        excl_arr = pa.array([str(p) for p in excluded_predicates], type=pa.string())
        pred_str = pc.cast(edges.column(predicate_col), pa.string())
        is_excluded = pc.fill_null(pc.is_in(pred_str, value_set=excl_arr), False)
        keep_mask = pc.and_kleene(keep_mask, pc.invert(is_excluded))

    if max_global_time is not None:
        cmp_global = pc.less_equal if inclusive else pc.less
        global_ok = pc.fill_null(cmp_global(t_f64, pa.scalar(float(max_global_time), type=pa.float64())), False)
        keep_mask = pc.and_kleene(keep_mask, global_ok)

    if clean_keys:
        key_arr = pa.array(clean_keys, type=pa.string())
        val_arr = pa.array(clean_cutoffs, type=pa.float64())
        subj_str = pc.cast(edges.column(subject_col), pa.string())
        obj_str = pc.cast(edges.column(object_col), pa.string())

        subj_cut = pc.take(val_arr, pc.index_in(subj_str, value_set=key_arr))
        obj_cut = pc.take(val_arr, pc.index_in(obj_str, value_set=key_arr))
        eff_cut = pc.min_element_wise(subj_cut, obj_cut)
        if scope_col is not None:
            scope_str = pc.cast(edges.column(scope_col), pa.string())
            scope_cut = pc.take(val_arr, pc.index_in(scope_str, value_set=key_arr))
            eff_cut = pc.min_element_wise(eff_cut, scope_cut)

        cmp_entity = pc.less_equal if inclusive else pc.less
        entity_ok = pc.if_else(
            pc.is_null(eff_cut),
            pa.scalar(True, type=pa.bool_()),
            pc.fill_null(cmp_entity(t_f64, eff_cut), False),
        )
        keep_mask = pc.and_kleene(keep_mask, entity_ok)

    return edges.filter(keep_mask)


class SharedGraphStore:
    """Zero-copy Arrow IPC file-backed graph tensor shared across DDP worker processes.

    Rank 0 creates and populates the uncompressed `.arrow` IPC file; other ranks
    attach by name and map the same physical Arrow data buffer pages in-place
    without deserializing separate graph copies or requiring `numpy`.
    """

    def __init__(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: str = "int64",
        *,
        create: bool = False,
        directory: str | Path | None = None,
        readonly: bool = False,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("name must contain only letters, numbers, dots, underscores, and hyphens")
        if not shape or any(size <= 0 for size in shape):
            raise ValueError("shape must contain positive dimensions")
        if create and readonly:
            raise ValueError("cannot create SharedGraphStore in readonly mode")

        self.name = name
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.readonly = bool(readonly)
        base_dir = Path(directory) if directory is not None else Path(tempfile.gettempdir())
        if create:
            base_dir.mkdir(parents=True, exist_ok=True)
        self.path = base_dir / f"jcube_graph_{name}.arrow"
        if not create and not self.path.exists():
            raise FileNotFoundError(f"Shared graph does not exist: {self.path}")
        self._tensor: ArrowIpcSharedTensor | None = ArrowIpcSharedTensor(
            self.path,
            self.shape,
            dtype=dtype,
            create=create,
            readonly=self.readonly,
        )

    @property
    def closed(self) -> bool:
        """Return whether this store handle has been closed."""
        return self._tensor is None

    @property
    def edges(self) -> ArrowIpcTensorView:
        """Return the zero-copy shared Arrow IPC tensor view; mutations are visible to every rank."""
        if self._tensor is None:
            raise RuntimeError("SharedGraphStore is closed")
        return self._tensor.view

    def to_numpy(self) -> Any:
        """Return a writable zero-copy NumPy view over the memory-mapped `.arrow` payload."""
        if self._tensor is None:
            raise RuntimeError("SharedGraphStore is closed")
        return self._tensor.to_numpy()

    def to_torch(self) -> Any:
        """Return a writable zero-copy PyTorch tensor backed directly by the `.arrow` mmap."""
        if self._tensor is None:
            raise RuntimeError("SharedGraphStore is closed")
        return self._tensor.to_torch()

    def flush(self) -> None:
        """Flush dirty memory-mapped pages to the underlying `.arrow` IPC file."""
        if self._tensor is not None:
            self._tensor.flush()

    def read_arrow(self) -> pa.Table:
        """Read the backing `.arrow` file zero-copy as a `pyarrow.Table`."""
        if self._tensor is None:
            raise RuntimeError("SharedGraphStore is closed")
        return self._tensor.read_arrow()

    def to_ipc_bytes(self) -> bytes:
        """Return the raw `.arrow` IPC file bytes."""
        if self._tensor is None:
            raise RuntimeError("SharedGraphStore is closed")
        return self._tensor.to_ipc_bytes()

    def close(self) -> None:
        """Flush (when writable) and release this rank's view without deleting shared data."""
        if self._tensor is not None:
            if not self.readonly:
                self._tensor.flush()
            self._tensor.close()
            self._tensor = None

    def unlink(self) -> None:
        """Close views and remove the backing `.arrow` file (called by the owner only)."""
        self.close()
        if self.path.exists():
            self.path.unlink()

    def __enter__(self) -> SharedGraphStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
