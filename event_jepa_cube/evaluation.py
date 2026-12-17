"""Leakage-aware evaluation, causal graph truncation, and shared graph storage utilities."""

from __future__ import annotations

import math
import re
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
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
        """Return a zero-copy NumPy view over the memory-mapped `.arrow` payload (read-only if ``readonly=True``)."""
        if self._tensor is None:
            raise RuntimeError("SharedGraphStore is closed")
        return self._tensor.to_numpy()

    def to_torch(self) -> Any:
        """Return a zero-copy PyTorch tensor backed by the `.arrow` mmap (read-only if ``readonly=True``)."""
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


# ---------------------------------------------------------------------------
# Domain-agnostic ranking metrics & chronological probe evaluation (INV-007)
# ---------------------------------------------------------------------------


def roc_auc_exact(y_true: Any, scores: Any) -> float:
    """Compute exact Mann-Whitney / rank-based ROC-AUC with tie handling (zero sklearn)."""
    import numpy as np

    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(s):
        raise ValueError(f"y_true and scores must have equal length, got {len(y)} vs {len(s)}")
    if len(y) == 0 or not (bool(np.all(np.isfinite(y))) and bool(np.all(np.isfinite(s)))):
        return float("nan")
    pos = y > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def pr_auc_exact(y_true: Any, scores: Any) -> float:
    """Compute exact step-wise average precision (PR-AUC) with tie handling (zero sklearn)."""
    import numpy as np

    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(y) != len(s):
        raise ValueError(f"y_true and scores must have equal length, got {len(y)} vs {len(s)}")
    if len(y) == 0 or not (bool(np.all(np.isfinite(y))) and bool(np.all(np.isfinite(s)))):
        return float("nan")
    pos_total = int(np.sum(y > 0.5))
    if pos_total == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_ord = (y[order] > 0.5).astype(np.float64)
    s_ord = s[order]
    change_idx = np.flatnonzero(s_ord[1:] != s_ord[:-1]) + 1
    group_ends = np.append(change_idx, len(s_ord))
    tp = np.cumsum(y_ord)[group_ends - 1]
    fp = group_ends - tp
    recall = tp / float(pos_total)
    precision = tp / np.maximum(tp + fp, 1.0)
    prev_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - prev_recall) * precision))


def paired_bootstrap_ci(
    y_true: Any,
    pred_a: Any,
    pred_b: Any | None,
    metric_fn: Callable[[Any, Any], float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point estimate and paired percentile 95% CI (for ``metric(a)`` or ``metric(a) - metric(b)``)."""
    import numpy as np

    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    a = np.asarray(pred_a, dtype=np.float64).reshape(-1)
    b = np.asarray(pred_b, dtype=np.float64).reshape(-1) if pred_b is not None else None
    n = len(y)
    point_a = float(metric_fn(y, a))
    point = point_a if b is None else float(point_a - float(metric_fn(y, b)))

    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        va = float(metric_fn(y[idx], a[idx]))
        if not math.isfinite(va):
            continue
        if b is None:
            draws.append(va)
        else:
            vb = float(metric_fn(y[idx], b[idx]))
            if math.isfinite(vb):
                draws.append(va - vb)

    if not draws:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_valid_draws": 0.0}
    arr = np.asarray(draws, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_valid_draws": float(len(draws)),
    }


def _fit_predict_linear_cls(x_tr: Any, y_tr: Any, x_te: Any, *, l2: float = 1.0, max_iter: int = 50) -> Any:
    """Deterministic L2-regularized Newton-IRLS logistic regression (zero sklearn/lightgbm)."""
    import numpy as np

    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.where(np.std(x_tr, axis=0, keepdims=True) > 1e-8, np.std(x_tr, axis=0, keepdims=True), 1.0)
    z_tr = np.hstack([np.ones((len(x_tr), 1), dtype=np.float64), (x_tr - mu) / sd])
    z_te = np.hstack([np.ones((len(x_te), 1), dtype=np.float64), (x_te - mu) / sd])
    d = z_tr.shape[1]
    w = np.zeros(d, dtype=np.float64)
    reg = np.diag([0.0] + [l2] * (d - 1))
    for _ in range(max_iter):
        logits = np.clip(z_tr @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = z_tr.T @ (p - y_tr) + reg @ w
        weights = np.clip(p * (1.0 - p), 1e-6, 0.25)
        hess = (z_tr.T * weights) @ z_tr + reg + 1e-6 * np.eye(d)
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z_te @ w, -30.0, 30.0))), dtype=np.float64)


def _fit_predict_linear_reg(x_tr: Any, y_tr: Any, x_te: Any, *, l2: float = 1.0, log_target: bool = True) -> Any:
    """Deterministic L2-regularized Ridge regression (zero sklearn/lightgbm)."""
    import numpy as np

    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.where(np.std(x_tr, axis=0, keepdims=True) > 1e-8, np.std(x_tr, axis=0, keepdims=True), 1.0)
    z_tr = np.hstack([np.ones((len(x_tr), 1), dtype=np.float64), (x_tr - mu) / sd])
    z_te = np.hstack([np.ones((len(x_te), 1), dtype=np.float64), (x_te - mu) / sd])
    d = z_tr.shape[1]
    reg = np.diag([0.0] + [l2] * (d - 1))
    target = np.log1p(np.maximum(y_tr, 0.0)) if log_target else y_tr
    w = np.linalg.solve(z_tr.T @ z_tr + reg + 1e-6 * np.eye(d), z_tr.T @ target)
    raw = z_te @ w
    if log_target:
        return np.asarray(np.expm1(np.clip(raw, -10.0, 15.0)), dtype=np.float64)
    return np.asarray(raw, dtype=np.float64)


def evaluate_temporal_probe(
    entity_ids: Sequence[str],
    event_times: Sequence[float],
    labels: Sequence[float],
    embeddings_by_id: Mapping[str, Any],
    *,
    task: str = "classification",
    backend: str = "auto",
    train_fraction: float = 0.8,
    n_bootstrap: int = 1000,
    seed: int = 42,
    log_target: bool = True,
) -> dict[str, Any]:
    """Run a domain-agnostic chronological probe over keyed embeddings with bootstrap 95% CIs."""
    import numpy as np

    if backend not in ("auto", "lightgbm", "linear"):
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'auto', 'lightgbm', or 'linear')")

    use_lgb = False
    lgb_mod: Any = None
    if backend in ("auto", "lightgbm"):
        try:
            import lightgbm as lgb_imported

            lgb_mod = lgb_imported
            use_lgb = True
        except ImportError:
            if backend == "lightgbm":
                raise

    matched_ids: list[str] = []
    matched_times: list[float] = []
    matched_labels: dict[str, float] = {}
    matched_embs: dict[str, Any] = {}
    for eid, ts, y in zip(entity_ids, event_times, labels, strict=True):
        if eid in embeddings_by_id and math.isfinite(float(ts)) and math.isfinite(float(y)):
            vec = np.asarray(embeddings_by_id[eid], dtype=np.float64)
            if vec.ndim != 1 or vec.size == 0 or not bool(np.all(np.isfinite(vec))):
                raise ValueError(f"Non-finite or invalid embedding vector for entity {eid!r}")
            matched_ids.append(eid)
            matched_times.append(float(ts))
            matched_labels[eid] = float(y)
            matched_embs[eid] = vec

    if len(matched_ids) < 20:
        raise ValueError(f"Need at least 20 matched entities for causal probe, got {len(matched_ids)}")

    train_ids, test_ids, split_time = chronological_entity_split(
        matched_ids, matched_times, train_fraction=train_fraction
    )
    x_tr = np.vstack([matched_embs[eid] for eid in train_ids]).astype(np.float64)
    y_tr = np.asarray([matched_labels[eid] for eid in train_ids], dtype=np.float64)
    x_te = np.vstack([matched_embs[eid] for eid in test_ids]).astype(np.float64)
    y_te = np.asarray([matched_labels[eid] for eid in test_ids], dtype=np.float64)

    if task == "classification":
        if use_lgb:
            dtrain = lgb_mod.Dataset(x_tr, label=y_tr.astype(np.float64))
            booster = lgb_mod.train(
                {
                    "objective": "binary",
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "num_leaves": 31,
                    "is_unbalance": True,
                    "seed": seed,
                    "verbosity": -1,
                    "n_jobs": -1,
                },
                dtrain,
                num_boost_round=250,
            )
            preds = np.asarray(booster.predict(x_te), dtype=np.float64)
        else:
            preds = _fit_predict_linear_cls(x_tr, y_tr, x_te)
        return {
            "task": "classification",
            "backend": "lightgbm" if use_lgb else "linear",
            "n_train": len(train_ids),
            "n_test": len(test_ids),
            "split_time": split_time,
            "pos_rate_test": float(np.mean(y_te > 0.5)),
            "roc_auc": paired_bootstrap_ci(y_te, preds, None, roc_auc_exact, n_bootstrap=n_bootstrap, seed=seed),
            "pr_auc": paired_bootstrap_ci(y_te, preds, None, pr_auc_exact, n_bootstrap=n_bootstrap, seed=seed),
            "test_ids": test_ids,
            "y_test": y_te,
            "preds": preds,
        }

    if task == "regression":
        if use_lgb:
            y_fit = np.log1p(np.maximum(y_tr, 0.0)) if log_target else y_tr
            dtrain = lgb_mod.Dataset(x_tr, label=y_fit)
            booster = lgb_mod.train(
                {
                    "objective": "regression",
                    "learning_rate": 0.05,
                    "max_depth": 6,
                    "num_leaves": 31,
                    "seed": seed,
                    "verbosity": -1,
                    "n_jobs": -1,
                },
                dtrain,
                num_boost_round=250,
            )
            raw_pred = np.asarray(booster.predict(x_te), dtype=np.float64)
            preds = np.expm1(raw_pred) if log_target else raw_pred
        else:
            preds = _fit_predict_linear_reg(x_tr, y_tr, x_te, log_target=log_target)
        mae_fn = lambda yt, yp: float(np.mean(np.abs(yt - yp)))  # noqa: E731
        r2_fn = lambda yt, yp: float(1.0 - np.sum((yt - yp) ** 2) / max(float(np.sum((yt - np.mean(yt)) ** 2)), 1e-12))  # noqa: E731
        p90_thr = float(np.quantile(y_tr, 0.90))
        y_te_p90 = (y_te > p90_thr).astype(np.float64)
        return {
            "task": "regression",
            "backend": "lightgbm" if use_lgb else "linear",
            "n_train": len(train_ids),
            "n_test": len(test_ids),
            "split_time": split_time,
            "p90_threshold_train": p90_thr,
            "mae": paired_bootstrap_ci(y_te, preds, None, mae_fn, n_bootstrap=n_bootstrap, seed=seed),
            "r2": paired_bootstrap_ci(y_te, preds, None, r2_fn, n_bootstrap=n_bootstrap, seed=seed),
            "extreme_p90_auc": paired_bootstrap_ci(
                y_te_p90, preds, None, roc_auc_exact, n_bootstrap=n_bootstrap, seed=seed
            ),
            "test_ids": test_ids,
            "y_test": y_te,
            "preds": preds,
        }

    raise ValueError(f"Unsupported probe task: {task!r} (expected 'classification' or 'regression')")
