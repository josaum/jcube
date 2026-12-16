"""NumPy-accelerated operations with pure-Python fallback.

When numpy is available, all heavy operations use vectorized BLAS-backed
routines.  When numpy is absent, the module falls back to equivalent
pure-Python implementations so the core package stays zero-dependency.

Also provides mmap-backed array storage for large sequences.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, cast

import pyarrow as pa

from .arrow_ipc import (
    ArrowIpcSharedTensor,
    batch_cosine_similarity_arrow_ipc,
    compute_trend_arrow_ipc,
    ema_state_from_ipc_stream,
    ema_state_to_ipc_stream,
    has_rust_arrow_ipc,
    matrix_from_ipc_stream,
    matrix_to_ipc_stream,
    sequence_from_ipc_stream,
    sequence_to_ipc_stream,
    streaming_ema_batch_arrow_ipc,
    vector_from_ipc_stream,
    weighted_aggregate_arrow_ipc,
)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False


# -----------------------------------------------------------------------
# Type aliases
# -----------------------------------------------------------------------
# When numpy is available we work with ndarrays internally.
# The public API still accepts/returns List[float] for compatibility.


def to_array(data: list[Any] | object) -> object:
    """Convert list(s) to ndarray if numpy is available, else passthrough."""
    if HAS_NUMPY:
        return np.asarray(data, dtype=np.float64)
    return data


def to_list(data: Any) -> list[Any]:
    """Convert ndarray back to nested Python list."""
    if HAS_NUMPY and isinstance(data, np.ndarray):
        return cast(list[Any], data.tolist())
    return list(data)


# -----------------------------------------------------------------------
# Weighted aggregation
# -----------------------------------------------------------------------


def weighted_aggregate(
    embeddings: list[list[float]],
    timestamps: list[float],
    alpha: float = 1.0,
) -> list[float]:
    """Exponential-decay weighted average across embeddings (Arrow IPC / Rust accelerated)."""
    if not embeddings:
        return []
    if has_rust_arrow_ipc():
        ipc_in = sequence_to_ipc_stream(embeddings, timestamps)
        ipc_out = weighted_aggregate_arrow_ipc(ipc_in, alpha=alpha)
        return vector_from_ipc_stream(ipc_out)
    if HAS_NUMPY:
        emb_arr = np.asarray(embeddings, dtype=np.float64)  # (N, D)
        ts_arr = np.asarray(timestamps, dtype=np.float64)  # (N,)
        t_max_np = float(np.max(ts_arr))
        weights_arr = np.exp(-alpha * (t_max_np - ts_arr))  # (N,)
        total_w_np = float(weights_arr.sum())
        if total_w_np == 0.0:
            total_w_np = 1.0
        agg_arr = (weights_arr[:, None] * emb_arr).sum(axis=0) / total_w_np  # (D,)
        return cast(list[float], agg_arr.tolist())
    # Fallback: pure Python
    import math

    dim = len(embeddings[0])
    t_max = max(timestamps)
    weights = [math.exp(-alpha * (t_max - t)) for t in timestamps]
    total_w = sum(weights)
    if total_w == 0.0:
        total_w = 1.0
    agg = [0.0] * dim
    for emb, w in zip(embeddings, weights, strict=False):
        for i, v in enumerate(emb):
            agg[i] += v * w
    return [v / total_w for v in agg]


# -----------------------------------------------------------------------
# Fuse multilevel
# -----------------------------------------------------------------------


def fuse_multilevel(level_representations: list[list[float]]) -> list[float]:
    """Element-wise mean of non-empty level representations."""
    if not level_representations:
        return []
    non_empty = [r for r in level_representations if r]
    if not non_empty:
        return []
    if HAS_NUMPY:
        arr = np.asarray(non_empty, dtype=np.float64)
        return cast(list[float], arr.mean(axis=0).tolist())
    dim = len(non_empty[0])
    n = len(non_empty)
    fused = [0.0] * dim
    for rep in non_empty:
        for i, v in enumerate(rep):
            fused[i] += v
    return [v / n for v in fused]


# -----------------------------------------------------------------------
# Dense loss
# -----------------------------------------------------------------------


def compute_temporal_distances(
    context_timestamps: list[float],
    mask_timestamps: list[float],
) -> list[float]:
    """Min temporal distance from each context timestamp to nearest mask timestamp."""
    if HAS_NUMPY:
        ct = np.asarray(context_timestamps, dtype=np.float64)[:, None]  # (C, 1)
        mt = np.asarray(mask_timestamps, dtype=np.float64)[None, :]  # (1, M)
        dists = np.abs(ct - mt).min(axis=1)  # (C,)
        return cast(list[float], dists.tolist())
    distances: list[float] = []
    for c in context_timestamps:
        min_dist = min((abs(c - m) for m in mask_timestamps), default=0.0)
        distances.append(min_dist)
    return distances


def dense_context_loss(
    context_embeddings: list[list[float]],
    target_embeddings: list[list[float]],
    distances: list[float],
    lambda_coeff: float,
    distance_floor: float,
) -> float:
    """Compute lambda-scaled, distance-weighted mean context L1 loss.

    Normalizing by the distance weights keeps the loss independent of the
    number of context tokens. Lambda is applied after normalization so it
    actually controls the strength of the context supervision.
    """
    if HAS_NUMPY:
        pred_arr = np.asarray(context_embeddings, dtype=np.float64)  # (C, D)
        tgt_arr = np.asarray(target_embeddings, dtype=np.float64)  # (C, D)
        d_arr = np.asarray(distances, dtype=np.float64)  # (C,)
        d_arr = np.maximum(d_arr, distance_floor)
        weights_arr = 1.0 / np.sqrt(d_arr)  # (C,)
        token_loss_arr = np.abs(pred_arr - tgt_arr).mean(axis=1)  # (C,)
        total_weight_np = float(weights_arr.sum())
        if total_weight_np == 0.0 or lambda_coeff == 0.0:
            return 0.0
        weighted_mean = float((weights_arr * token_loss_arr).sum()) / total_weight_np
        return float(lambda_coeff * weighted_mean)
    # Fallback
    import math

    dim = len(context_embeddings[0])
    total_ctx_loss = 0.0
    total_weight = 0.0
    for i, (pred, target) in enumerate(zip(context_embeddings, target_embeddings, strict=False)):
        d = max(distances[i], distance_floor)
        weight = 1.0 / math.sqrt(d)
        token_loss = sum(abs(pred[d_] - target[d_]) for d_ in range(dim)) / dim
        total_ctx_loss += weight * token_loss
        total_weight += weight
    if total_weight == 0.0 or lambda_coeff == 0.0:
        return 0.0
    return lambda_coeff * total_ctx_loss / total_weight


# -----------------------------------------------------------------------
# Predict next (trend extrapolation)
# -----------------------------------------------------------------------


def compute_trend(
    embeddings: list[list[float]],
    timestamps: list[float],
    alpha: float = 1.0,
) -> list[float]:
    """Compute exponentially-weighted trend from consecutive deltas (Arrow IPC / Rust accelerated)."""
    if has_rust_arrow_ipc():
        ipc_in = sequence_to_ipc_stream(embeddings, timestamps)
        ipc_out = compute_trend_arrow_ipc(ipc_in, alpha=alpha)
        return vector_from_ipc_stream(ipc_out)
    if HAS_NUMPY:
        emb_arr = np.asarray(embeddings, dtype=np.float64)  # (N, D)
        ts_arr = np.asarray(timestamps, dtype=np.float64)  # (N,)
        deltas_arr = np.diff(emb_arr, axis=0)  # (N-1, D)
        delta_times_arr = ts_arr[1:]  # (N-1,)
        t_max_np = float(np.max(delta_times_arr))
        weights_arr = np.exp(-alpha * (t_max_np - delta_times_arr))  # (N-1,)
        total_w_np = float(weights_arr.sum())
        if total_w_np == 0.0:
            total_w_np = 1.0
        trend_arr = (weights_arr[:, None] * deltas_arr).sum(axis=0) / total_w_np  # (D,)
        return cast(list[float], trend_arr.tolist())
    # Fallback
    import math

    dim = len(embeddings[0])
    deltas: list[list[float]] = []
    delta_times: list[float] = []
    for j in range(1, len(embeddings)):
        delta = [embeddings[j][d] - embeddings[j - 1][d] for d in range(dim)]
        deltas.append(delta)
        delta_times.append(timestamps[j])
    t_max = max(delta_times)
    weights = [math.exp(-alpha * (t_max - t)) for t in delta_times]
    total_w = sum(weights)
    if total_w == 0.0:
        total_w = 1.0
    trend = [0.0] * dim
    for delta, w in zip(deltas, weights, strict=False):
        for d in range(dim):
            trend[d] += delta[d] * w
    return [v / total_w for v in trend]


def extrapolate(last: list[float], trend: list[float], num_steps: int) -> list[list[float]]:
    """Extrapolate from last embedding along trend."""
    if HAS_NUMPY:
        last_arr = np.asarray(last, dtype=np.float64)  # (D,)
        trend_arr = np.asarray(trend, dtype=np.float64)  # (D,)
        steps = np.arange(1, num_steps + 1, dtype=np.float64)[:, None]  # (S, 1)
        preds = last_arr[None, :] + trend_arr[None, :] * steps  # (S, D)
        return cast(list[list[float]], preds.tolist())
    dim = len(last)
    predictions = []
    for step in range(1, num_steps + 1):
        pred = [last[d] + trend[d] * step for d in range(dim)]
        predictions.append(pred)
    return predictions


# -----------------------------------------------------------------------
# Positional encoding
# -----------------------------------------------------------------------


def temporal_position_encoding(timestamp: float, dim: int) -> list[float]:
    """Sinusoidal position encoding."""
    if HAS_NUMPY:
        indices = np.arange(dim, dtype=np.float64)
        # For even: sin(t / 10000^(i/dim)), for odd: cos(t / 10000^((i-1)/dim))
        freqs = np.where(
            indices % 2 == 0,
            indices / dim,
            (indices - 1) / dim,
        )
        angles = timestamp / (10000.0**freqs)
        enc_arr = np.where(indices % 2 == 0, np.sin(angles), np.cos(angles))
        return cast(list[float], enc_arr.tolist())
    import math

    encoding = [0.0] * dim
    for i in range(dim):
        if i % 2 == 0:
            encoding[i] = math.sin(timestamp / (10000.0 ** (i / dim)))
        else:
            encoding[i] = math.cos(timestamp / (10000.0 ** ((i - 1) / dim)))
    return encoding


# -----------------------------------------------------------------------
# Cosine similarity (single pair and batched)
# -----------------------------------------------------------------------


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    if HAS_NUMPY:
        va = np.asarray(a, dtype=np.float64)
        vb = np.asarray(b, dtype=np.float64)
        na = np.linalg.norm(va)
        nb = np.linalg.norm(vb)
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))
    import math

    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def batch_cosine_similarity(
    matrix_a: list[list[float]],
    matrix_b: list[list[float]],
) -> list[list[float]]:
    """Pairwise cosine similarity between rows of two matrices (Arrow IPC / Rust accelerated).

    Returns an (N_a, N_b) similarity matrix.
    """
    if not matrix_a or not matrix_b:
        return []
    if has_rust_arrow_ipc():
        ipc_a = matrix_to_ipc_stream(matrix_a, field_name="matrix_a")
        ipc_b = matrix_to_ipc_stream(matrix_b, field_name="matrix_b")
        ipc_sim = batch_cosine_similarity_arrow_ipc(ipc_a, ipc_b)
        return matrix_from_ipc_stream(ipc_sim)
    if HAS_NUMPY:
        a = np.asarray(matrix_a, dtype=np.float64)  # (Na, D)
        b = np.asarray(matrix_b, dtype=np.float64)  # (Nb, D)
        norms_a = np.linalg.norm(a, axis=1, keepdims=True)  # (Na, 1)
        norms_b = np.linalg.norm(b, axis=1, keepdims=True)  # (Nb, 1)
        # Avoid division by zero
        norms_a = np.maximum(norms_a, 1e-30)
        norms_b = np.maximum(norms_b, 1e-30)
        a_normed = a / norms_a
        b_normed = b / norms_b
        sim = a_normed @ b_normed.T  # (Na, Nb)
        return cast(list[list[float]], sim.tolist())
    # Fallback: O(Na * Nb * D)
    result = []
    for row_a in matrix_a:
        sims = [cosine_similarity(row_a, row_b) for row_b in matrix_b]
        result.append(sims)
    return result


# -----------------------------------------------------------------------
# Streaming EMA (vectorized batch)
# -----------------------------------------------------------------------


def streaming_ema_batch(
    representation: list[float],
    embeddings: list[list[float]],
    timestamps: list[float],
    alpha: float,
    last_timestamp: float | None,
    count: int,
    running_mean: list[float],
    running_m2: list[float],
) -> tuple[list[float], float, int, list[float], list[float]]:
    """Process a batch of events through streaming EMA + Welford stats.

    Returns (new_repr, last_ts, new_count, new_mean, new_m2).
    """
    if not embeddings:
        return representation, last_timestamp or 0.0, count, running_mean, running_m2

    if has_rust_arrow_ipc():
        seq_ipc = sequence_to_ipc_stream(embeddings, timestamps)
        state_ipc = ema_state_to_ipc_stream(representation, running_mean, running_m2)
        out_state_ipc, new_last_ts, new_count = streaming_ema_batch_arrow_ipc(
            seq_ipc,
            state_ipc_bytes=state_ipc,
            alpha=alpha,
            last_ts=last_timestamp,
            count=count,
        )
        new_repr, new_mean, new_m2 = ema_state_from_ipc_stream(out_state_ipc)
        return (
            new_repr,
            float(new_last_ts) if new_last_ts is not None else 0.0,
            new_count,
            new_mean,
            new_m2,
        )

    if HAS_NUMPY:
        emb_arr = np.asarray(embeddings, dtype=np.float64)  # (N, D)
        ts_arr = np.asarray(timestamps, dtype=np.float64)  # (N,)
        n = len(timestamps)

        repr_arr = np.asarray(representation, dtype=np.float64)  # (D,)
        mean_arr = np.asarray(running_mean, dtype=np.float64)  # (D,)
        m2_arr = np.asarray(running_m2, dtype=np.float64)  # (D,)

        current_count = count
        prev_ts = last_timestamp

        for i in range(n):
            e_row = emb_arr[i]
            t_val = float(ts_arr[i])
            if current_count == 0:
                repr_arr = e_row.copy()
            else:
                dt = t_val - prev_ts if prev_ts is not None else 0.0
                decay = float(np.exp(-alpha * dt))
                repr_arr = decay * repr_arr + (1.0 - decay) * e_row

            current_count += 1
            prev_ts = t_val

            # Welford update (vectorized per-event)
            delta_arr = e_row - mean_arr
            mean_arr = mean_arr + delta_arr / current_count
            delta2_arr = e_row - mean_arr
            m2_arr = m2_arr + delta_arr * delta2_arr

        return (
            cast(list[float], repr_arr.tolist()),
            float(prev_ts) if prev_ts is not None else 0.0,
            current_count,
            cast(list[float], mean_arr.tolist()),
            cast(list[float], m2_arr.tolist()),
        )

    # Fallback: pure Python
    import math

    dim = len(representation)
    repr_list = list(representation)
    mean_list = list(running_mean)
    m2_list = list(running_m2)
    current_count = count
    prev_ts = last_timestamp

    for emb_item, t in zip(embeddings, timestamps, strict=False):
        if current_count == 0:
            repr_list = list(emb_item)
        else:
            dt = t - prev_ts if prev_ts is not None else 0.0
            decay = math.exp(-alpha * dt)
            repr_list = [decay * r + (1.0 - decay) * e for r, e in zip(repr_list, emb_item, strict=False)]

        current_count += 1
        prev_ts = t

        for d in range(dim):
            delta = emb_item[d] - mean_list[d]
            mean_list[d] += delta / current_count
            delta2 = emb_item[d] - mean_list[d]
            m2_list[d] += delta * delta2

    return repr_list, prev_ts if prev_ts is not None else 0.0, current_count, mean_list, m2_list


# -----------------------------------------------------------------------
# Detect patterns (z-score thresholding)
# -----------------------------------------------------------------------


def detect_patterns_zscore(
    values: list[float],
    z_threshold: float = 1.5,
    fallback_k: int = 5,
) -> list[int]:
    """Return indices of salient dimensions via z-score thresholding."""
    if len(values) < 2:
        return list(range(len(values)))

    if HAS_NUMPY:
        vals = np.asarray(values, dtype=np.float64)
        mean_np = float(vals.mean())
        std_np = float(vals.std())  # population std
        if std_np == 0.0:
            return list(range(min(fallback_k, len(values))))
        z_arr = np.abs((vals - mean_np) / std_np)
        salient_np = cast(list[int], np.where(z_arr > z_threshold)[0].tolist())
        if len(salient_np) < 2:
            sorted_idx_arr = np.argsort(-np.abs(vals))[: min(fallback_k, len(values))]
            return cast(list[int], sorted_idx_arr.tolist())
        return sorted(salient_np)

    import statistics

    mean = statistics.mean(values)
    stdev = statistics.pstdev(values)
    if stdev == 0.0:
        return list(range(min(fallback_k, len(values))))
    z_scores = [(abs((v - mean) / stdev), i) for i, v in enumerate(values)]
    salient = [i for z, i in z_scores if z > z_threshold]
    if len(salient) < 2:
        sorted_idx = sorted(range(len(values)), key=lambda i: abs(values[i]), reverse=True)
        return sorted_idx[: min(fallback_k, len(sorted_idx))]
    return sorted(salient)


# -----------------------------------------------------------------------
# Modality offset
# -----------------------------------------------------------------------


def apply_offset(
    embeddings: list[list[float]],
    offset: list[float],
) -> list[list[float]]:
    """Add offset vector to each embedding."""
    if HAS_NUMPY:
        emb_arr = np.asarray(embeddings, dtype=np.float64)
        off_arr = np.asarray(offset, dtype=np.float64)
        return cast(list[list[float]], (emb_arr + off_arr).tolist())
    return [[v + o for v, o in zip(emb, offset, strict=False)] for emb in embeddings]


# -----------------------------------------------------------------------
# Mmap-backed embedding storage
# -----------------------------------------------------------------------


class MmapEmbeddingStore:
    """Zero-copy Arrow IPC file-backed storage for large embedding sequences.

    Stores embeddings inside an uncompressed Apache Arrow IPC file (`.arrow`)
    via `ArrowIpcSharedTensor`, accessible via zero-copy `memoryview`, `numpy`,
    or Arrow IPC streams (`to_ipc_bytes` / `from_ipc_bytes` / `to_arrow`).
    """

    FLOAT64_SIZE = 8

    def __init__(self, embedding_dim: int, capacity: int = 0) -> None:
        self.embedding_dim = embedding_dim
        self._count = 0
        self._capacity = max(capacity, 256)
        self._path: Path | None = None
        self._tensor: ArrowIpcSharedTensor | None = None
        self._np_mmap: Any = None
        self._timestamps: list[float] = []

        if embedding_dim > 0:
            self._allocate(self._capacity)

    def _allocate(self, capacity: int) -> None:
        """Allocate (or grow) the backing `.arrow` IPC tensor file."""
        existing_rows: list[list[float]] = []
        if self._tensor is not None:
            if self._count > 0:
                existing_rows = self.get_embeddings(0, self._count)
            self._np_mmap = None
            self._tensor.unlink()
            self._tensor = None

        fd, raw_path = tempfile.mkstemp(suffix=".arrow", prefix="jcube_emb_")
        os.close(fd)
        self._path = Path(raw_path)
        self._capacity = capacity
        self._tensor = ArrowIpcSharedTensor(
            self._path,
            (capacity, self.embedding_dim),
            dtype="float64",
            create=True,
        )

        if HAS_NUMPY:
            self._np_mmap = np.ndarray(
                (capacity, self.embedding_dim),
                dtype=np.float64,
                buffer=self._tensor._typed_view,
            )

        if existing_rows:
            if HAS_NUMPY and self._np_mmap is not None:
                self._np_mmap[: len(existing_rows)] = existing_rows
            else:
                self._tensor.view[: len(existing_rows)] = existing_rows

    def _ensure_capacity(self, needed: int) -> None:
        if needed > self._capacity:
            new_cap = max(needed, self._capacity * 2)
            self._allocate(new_cap)

    def append(self, embedding: list[float], timestamp: float) -> None:
        """Append a single embedding."""
        self._ensure_capacity(self._count + 1)
        if HAS_NUMPY and self._np_mmap is not None:
            self._np_mmap[self._count] = embedding
        elif self._tensor is not None:
            self._tensor.view[self._count] = embedding
        self._timestamps.append(timestamp)
        self._count += 1

    def append_batch(self, embeddings: list[list[float]], timestamps: list[float]) -> None:
        """Append multiple embeddings at once."""
        n = len(embeddings)
        if n == 0:
            return
        self._ensure_capacity(self._count + n)
        if HAS_NUMPY and self._np_mmap is not None:
            self._np_mmap[self._count : self._count + n] = embeddings
        elif self._tensor is not None:
            self._tensor.view[self._count : self._count + n] = embeddings
        self._timestamps.extend(timestamps)
        self._count += n

    def get_embeddings(self, start: int = 0, end: int | None = None) -> list[list[float]]:
        """Read embeddings as nested lists."""
        if end is None:
            end = self._count
        end = min(end, self._count)
        if start >= end:
            return []
        if HAS_NUMPY and self._np_mmap is not None:
            return cast(list[list[float]], self._np_mmap[start:end].tolist())
        if self._tensor is not None:
            return cast(list[list[float]], self._tensor.view[start:end].tolist())
        return []

    def get_numpy(self, start: int = 0, end: int | None = None) -> object:
        """Return numpy view of stored embeddings (zero-copy if numpy available)."""
        if end is None:
            end = self._count
        end = min(end, self._count)
        if HAS_NUMPY and self._np_mmap is not None:
            return self._np_mmap[start:end]
        return self.get_embeddings(start, end)

    def get_timestamps(self, start: int = 0, end: int | None = None) -> list[float]:
        if end is None:
            end = self._count
        return self._timestamps[start:end]

    def to_ipc_bytes(self, start: int = 0, end: int | None = None) -> bytes:
        """Serialize stored `(timestamps, embeddings)` slice as an Arrow IPC stream."""
        embs = self.get_embeddings(start, end)
        ts = self.get_timestamps(start, end)
        return sequence_to_ipc_stream(embs, ts)

    def to_arrow(self, start: int = 0, end: int | None = None) -> pa.Table:
        """Return stored `(timestamps, embeddings)` slice as a `pyarrow.Table`."""
        ipc_bytes = self.to_ipc_bytes(start, end)
        return cast(pa.Table, pa.ipc.open_stream(pa.py_buffer(ipc_bytes)).read_all())

    @classmethod
    def from_ipc_bytes(cls, ipc_bytes: bytes) -> MmapEmbeddingStore:
        """Construct an `MmapEmbeddingStore` from an Arrow IPC sequence stream or file."""
        embs, ts = sequence_from_ipc_stream(ipc_bytes)
        dim = len(embs[0]) if embs else 0
        store = cls(embedding_dim=dim, capacity=max(len(embs), 16))
        if embs:
            store.append_batch(embs, ts)
        return store

    @property
    def count(self) -> int:
        return self._count

    @property
    def path(self) -> Path | None:
        return self._path

    def clear(self) -> None:
        self._count = 0
        self._timestamps.clear()

    def close(self) -> None:
        """Release resources and remove the temporary `.arrow` file."""
        self._np_mmap = None
        if self._tensor is not None:
            try:
                self._tensor.unlink()
            except OSError:
                pass
            self._tensor = None
        self._path = None

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return self._count
