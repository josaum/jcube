"""Online/incremental EventJEPA processing with streaming support.

Uses numpy-accelerated operations when available, with pure-Python fallback.
Includes mmap-backed storage for large sliding windows.
"""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING, cast

from . import numpy_ops as npo
from .sequence import EventSequence

if TYPE_CHECKING:
    from .tail_analytics import StreamingEVTAlert, StreamingEVTDetector


class StreamingJEPA:
    """Incremental EventJEPA that processes events one-at-a-time.

    Maintains a running representation that updates with O(1) per event
    instead of O(n) full reprocessing. Uses exponential moving averages
    and online statistics for pattern detection.

    When numpy is available, update_batch() uses vectorized operations
    for significant speedups on batches.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        alpha: float = 1.0,
        window_size: int | None = None,
        evt_detector: StreamingEVTDetector | None = None,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.alpha = alpha
        self.window_size = window_size
        self._evt_detector = evt_detector

        self._representation: list[float] = [0.0] * embedding_dim
        self._count: int = 0
        self._last_timestamp: float | None = None
        self._last_surprise: float = 0.0
        self._last_evt_alert: StreamingEVTAlert | None = None
        # Welford's online algorithm state (per dimension)
        self._running_mean: list[float] = [0.0] * embedding_dim
        self._running_m2: list[float] = [0.0] * embedding_dim
        # Sliding window for predict_next
        maxlen = window_size if window_size is not None else None
        self._recent_embeddings: deque[list[float]] = deque(maxlen=maxlen)
        self._recent_timestamps: deque[float] = deque(maxlen=maxlen)

    @property
    def last_surprise(self) -> float:
        """L2 innovation distance between the latest event and prior state."""
        return self._last_surprise

    @property
    def last_evt_alert(self) -> StreamingEVTAlert | None:
        """Latest causal EVT alert produced by the attached detector, if any."""
        return self._last_evt_alert

    def _validate_event(self, embedding: list[float], timestamp: float) -> None:
        if len(embedding) != self.embedding_dim:
            raise ValueError(f"Expected embedding dimension {self.embedding_dim}, got {len(embedding)}")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("Streaming timestamps must be non-decreasing")

    def update(self, embedding: list[float], timestamp: float) -> list[float]:
        """Process a single new event and return updated representation."""
        self._validate_event(embedding, timestamp)
        if self._count == 0:
            surprise = math.sqrt(sum(e * e for e in embedding))
            self._representation = list(embedding)
        else:
            surprise = math.sqrt(sum((e - r) * (e - r) for e, r in zip(embedding, self._representation, strict=False)))
            dt = timestamp - self._last_timestamp if self._last_timestamp is not None else 0.0
            decay = math.exp(-self.alpha * dt)
            self._representation = [
                decay * r + (1.0 - decay) * e for r, e in zip(self._representation, embedding, strict=False)
            ]

        self._last_surprise = float(surprise)
        self._count += 1
        self._last_timestamp = timestamp
        if self._evt_detector is not None:
            self._last_evt_alert = self._evt_detector.update(
                surprise,
                trigger_step=self._count - 1,
                context={"timestamp": float(timestamp)},
            )

        # Welford's online update for each dimension
        for d in range(len(embedding)):
            delta = embedding[d] - self._running_mean[d]
            self._running_mean[d] += delta / self._count
            delta2 = embedding[d] - self._running_mean[d]
            self._running_m2[d] += delta * delta2

        # Store in sliding window
        self._recent_embeddings.append(list(embedding))
        self._recent_timestamps.append(timestamp)

        return list(self._representation)

    def update_batch(self, embeddings: list[list[float]], timestamps: list[float]) -> list[float]:
        """Process multiple events with vectorized EMA + Welford stats.

        Unlike sequential update(), this uses numpy (when available) to
        vectorize the per-dimension operations within each event.
        """
        if len(embeddings) != len(timestamps):
            raise ValueError("Embeddings and timestamps must have the same length")
        if not embeddings:
            return []

        previous_timestamp = self._last_timestamp
        for embedding, timestamp in zip(embeddings, timestamps, strict=False):
            self._validate_event(embedding, timestamp)
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError("Streaming timestamps must be non-decreasing")
            previous_timestamp = timestamp

        if self._evt_detector is not None:
            rep_state = list(self._representation)
            cnt_state = self._count
            last_ts_state = self._last_timestamp
            for idx, (emb, ts) in enumerate(zip(embeddings, timestamps, strict=False)):
                if cnt_state == 0:
                    surp = math.sqrt(sum(e * e for e in emb))
                    rep_state = list(emb)
                else:
                    surp = math.sqrt(sum((e - r) * (e - r) for e, r in zip(emb, rep_state, strict=False)))
                    dt = ts - last_ts_state if last_ts_state is not None else 0.0
                    decay = math.exp(-self.alpha * dt)
                    rep_state = [decay * r + (1.0 - decay) * e for r, e in zip(rep_state, emb, strict=False)]
                self._last_surprise = float(surp)
                self._last_evt_alert = self._evt_detector.update(
                    surp,
                    trigger_step=cnt_state,
                    context={"timestamp": float(ts), "batch_index": idx},
                )
                cnt_state += 1
                last_ts_state = ts
        elif self._count > 0 or len(embeddings) > 1:
            last_emb = embeddings[-1]
            ref = embeddings[-2] if len(embeddings) > 1 else self._representation
            self._last_surprise = math.sqrt(sum((e - r) * (e - r) for e, r in zip(last_emb, ref, strict=False)))
        else:
            self._last_surprise = math.sqrt(sum(e * e for e in embeddings[-1]))

        repr_out, last_ts, new_count, new_mean, new_m2 = npo.streaming_ema_batch(
            self._representation,
            embeddings,
            timestamps,
            self.alpha,
            self._last_timestamp,
            self._count,
            self._running_mean,
            self._running_m2,
        )

        self._representation = repr_out
        self._last_timestamp = last_ts
        self._count = new_count
        self._running_mean = new_mean
        self._running_m2 = new_m2

        # Update sliding window
        for emb, ts in zip(embeddings, timestamps, strict=False):
            self._recent_embeddings.append(list(emb))
            self._recent_timestamps.append(ts)

        return list(self._representation)

    def get_representation(self) -> list[float]:
        """Return current representation without processing new events."""
        return list(self._representation)

    def detect_patterns(self) -> list[int]:
        """Detect salient dimensions using online statistics."""
        if self._count < 2:
            return list(range(min(5, self.embedding_dim)))

        rep = self._representation
        # Compute per-dimension variance from Welford state
        variances = [self._running_m2[d] / (self._count - 1) for d in range(self.embedding_dim)]

        # Compute z-scores of representation relative to running stats
        z_scores: list[float] = []
        for d in range(self.embedding_dim):
            stdev = math.sqrt(variances[d]) if variances[d] > 0.0 else 0.0
            if stdev > 0.0:
                z_scores.append(abs((rep[d] - self._running_mean[d]) / stdev))
            else:
                z_scores.append(0.0)

        salient = [d for d in range(self.embedding_dim) if z_scores[d] > 1.5]

        if len(salient) < 2:
            sorted_idx = sorted(range(self.embedding_dim), key=lambda d: abs(rep[d]), reverse=True)
            return sorted_idx[: min(5, len(sorted_idx))]

        return sorted(salient)

    def predict_next(self, num_steps: int = 1) -> list[list[float]]:
        """Predict next embeddings using recent trend."""
        recent = list(self._recent_embeddings)
        if not recent:
            return []
        if len(recent) < 2:
            return [list(recent[-1]) for _ in range(num_steps)]

        recent_ts = list(self._recent_timestamps)
        trend = npo.compute_trend(recent, recent_ts, alpha=self.alpha)
        return npo.extrapolate(recent[-1], trend, num_steps)

    def reset(self) -> None:
        """Reset all internal state."""
        self._representation = [0.0] * self.embedding_dim
        self._count = 0
        self._last_timestamp = None
        self._last_surprise = 0.0
        self._last_evt_alert = None
        self._running_mean = [0.0] * self.embedding_dim
        self._running_m2 = [0.0] * self.embedding_dim
        maxlen = self.window_size if self.window_size is not None else None
        self._recent_embeddings = deque(maxlen=maxlen)
        self._recent_timestamps = deque(maxlen=maxlen)

    @property
    def count(self) -> int:
        """Number of events processed."""
        return self._count

    @property
    def last_timestamp(self) -> float | None:
        """Most recent event timestamp."""
        return self._last_timestamp

    def snapshot(self) -> dict[str, object]:
        """Capture current state as a serializable dict."""
        return {
            "embedding_dim": self.embedding_dim,
            "alpha": self.alpha,
            "window_size": self.window_size,
            "representation": list(self._representation),
            "count": self._count,
            "last_timestamp": self._last_timestamp,
            "running_mean": list(self._running_mean),
            "running_m2": list(self._running_m2),
            "recent_embeddings": [list(e) for e in self._recent_embeddings],
            "recent_timestamps": list(self._recent_timestamps),
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, object]) -> StreamingJEPA:
        """Restore from a previously captured snapshot."""
        embedding_dim = int(cast(int | float | str, snapshot["embedding_dim"]))
        alpha = float(cast(int | float | str, snapshot["alpha"]))
        window_size_raw = snapshot["window_size"]
        window_size = int(cast(int | float | str, window_size_raw)) if window_size_raw is not None else None

        instance = cls(embedding_dim=embedding_dim, alpha=alpha, window_size=window_size)
        instance._representation = list(cast(list[float], snapshot["representation"]))
        instance._count = int(cast(int | float | str, snapshot["count"]))
        ts_raw = snapshot["last_timestamp"]
        instance._last_timestamp = float(cast(int | float | str, ts_raw)) if ts_raw is not None else None
        instance._running_mean = list(cast(list[float], snapshot["running_mean"]))
        instance._running_m2 = list(cast(list[float], snapshot["running_m2"]))

        maxlen = window_size if window_size is not None else None
        recent_embs = cast(list[list[float]], snapshot["recent_embeddings"])
        recent_ts = cast(list[float], snapshot["recent_timestamps"])
        instance._recent_embeddings = deque([list(e) for e in recent_embs], maxlen=maxlen)
        instance._recent_timestamps = deque(list(recent_ts), maxlen=maxlen)

        return instance

    @classmethod
    def from_sequence(
        cls,
        sequence: EventSequence,
        embedding_dim: int = 768,
        alpha: float = 1.0,
        window_size: int | None = None,
    ) -> StreamingJEPA:
        """Initialize from an existing EventSequence (warm start)."""
        if sequence.embeddings:
            embedding_dim = len(sequence.embeddings[0])

        instance = cls(embedding_dim=embedding_dim, alpha=alpha, window_size=window_size)

        if not sequence.embeddings:
            return instance

        # Sort by timestamp and process as batch
        order = sorted(range(len(sequence.timestamps)), key=lambda i: sequence.timestamps[i])
        sorted_embs = [sequence.embeddings[i] for i in order]
        sorted_ts = [sequence.timestamps[i] for i in order]
        instance.update_batch(sorted_embs, sorted_ts)

        return instance


class StreamBuffer:
    """Accumulates streaming events and periodically flushes to batch processing."""

    def __init__(
        self,
        flush_count: int = 100,
        flush_interval: float | None = None,
    ) -> None:
        self.flush_count = flush_count
        self.flush_interval = flush_interval

        self._embeddings: list[list[float]] = []
        self._timestamps: list[float] = []
        self._modality: str = "text"
        self._last_flush_time: float | None = None

    def add(
        self,
        embedding: list[float],
        timestamp: float,
        modality: str = "text",
    ) -> EventSequence | None:
        """Add event. Returns EventSequence if flush triggered, else None."""
        self._embeddings.append(list(embedding))
        self._timestamps.append(timestamp)
        self._modality = modality

        if len(self._embeddings) >= self.flush_count:
            return self._do_flush()

        if self.flush_interval is not None:
            if self._last_flush_time is None:
                self._last_flush_time = timestamp
            if (timestamp - self._last_flush_time) >= self.flush_interval:
                return self._do_flush()

        return None

    def flush(self) -> EventSequence | None:
        """Force flush. Returns EventSequence if buffer non-empty, else None."""
        if not self._embeddings:
            return None
        return self._do_flush()

    def _do_flush(self) -> EventSequence:
        """Internal: create EventSequence from buffer and clear."""
        seq = EventSequence(
            embeddings=self._embeddings,
            timestamps=self._timestamps,
            modality=self._modality,
        )
        self._embeddings = []
        self._timestamps = []
        self._last_flush_time = None
        return seq

    @property
    def pending(self) -> int:
        """Number of events in buffer."""
        return len(self._embeddings)
