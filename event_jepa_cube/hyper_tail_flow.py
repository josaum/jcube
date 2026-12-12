"""Native synthetic calibration and Arrow anomaly scoring, with a separate neural reference API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

from .db_connectors import coerce_to_arrow
from .native_learning import CalibratedTailFlow


@dataclass(frozen=True)
class HyperTailFlowConfig:
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed <= 0xFFFFFFFF:
            raise ValueError("expected a uint32 seed")
        if self.device != "cpu":
            raise ValueError("the native TailFlow backend requires cpu")


class HyperTailFlow:
    """CPU replacement for the synthetic-fit, checkpoint and anomaly scoring interface."""

    def __init__(self, config: HyperTailFlowConfig | None = None, **options: Any) -> None:
        if config is not None and options:
            raise TypeError("pass a configuration or keyword options, not both")
        self.config = config if config is not None else HyperTailFlowConfig(**options)
        if not isinstance(self.config, HyperTailFlowConfig):
            raise TypeError("expected a native HyperTailFlowConfig")
        self._fitted: CalibratedTailFlow | None = None

    def meta_fit(self, *, synthetic_steps: int = 200, seed: int | None = None) -> HyperTailFlow:
        self._fitted = CalibratedTailFlow.meta_fit(
            synthetic_steps=synthetic_steps, seed=self.config.seed if seed is None else seed
        )
        return self

    def _model(self) -> CalibratedTailFlow:
        if self._fitted is None:
            raise RuntimeError("call meta_fit before scoring or saving")
        return self._fitted

    @property
    def backend(self) -> str:
        return self._model().backend

    def score_table(self, table: pa.Table) -> pa.Array:
        return self._model().score_table(table)

    def predict_arrow(self, table: Any) -> pa.Table:
        return pa.table({"anomaly_score": self.score_table(coerce_to_arrow(table))})

    def save(self, path: str | Path) -> None:
        self._model().save(path)

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> HyperTailFlow:
        fitted = CalibratedTailFlow.load(path)
        engine = cls(seed=fitted.seed, device=device if device is not None else "cpu")
        engine._fitted = fitted
        return engine
