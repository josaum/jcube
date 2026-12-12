"""CPU models over JCube's versioned native Arrow interface. No Python model fallback."""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from . import arrow_ipc
from .native_graph import _graph_lib, _output, _pack_table_ipc, backend_info, tailflow_score_table


def _run(table: pa.Table, operation: int, a: int, b: int, c: int) -> pa.Array:
    if any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in (a, b, c)):
        raise ValueError("learning configuration requires uint32 integers")
    lib = _graph_lib()
    if lib is None or not hasattr(lib, "jcube_learning_ipc"):
        raise RuntimeError("JCube learning kernel unavailable. Install the native wheel or rebuild rust/Cargo.toml.")
    fn = lib.jcube_learning_ipc
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, *([ctypes.c_uint32] * 4)]
    fn.restype = arrow_ipc._IpcBuffer
    raw = _pack_table_ipc(table)
    return _output(lib, fn(raw.address, raw.size, operation, a, b, c))


def _numeric(table: pa.Table) -> pa.Table:
    if not table.num_columns or len(set(table.column_names)) != table.num_columns:
        raise ValueError("expected distinct numeric columns")
    columns = {}
    for name, column in zip(table.column_names, table.columns, strict=True):
        if not (pa.types.is_integer(column.type) or pa.types.is_floating(column.type)) or column.null_count:
            raise ValueError(f"expected complete numeric column {name}")
        columns[name] = column.cast(pa.float64())
    return pa.table(columns)


@dataclass(frozen=True)
class GraphFit:
    embeddings: pa.Table
    before: dict[str, float]
    after: dict[str, float]
    comparisons: int

    def save(self, path: str | Path) -> None:
        from .embedding_artifact import save_embeddings

        save_embeddings(self.embeddings, path)


def train_graph(edges: pa.Table, *, dim: int = 64, epochs: int = 3, seed: int = 42) -> GraphFit:
    """Fit unit vectors to undirected edges. Diagnostics use the same training triples before and after."""
    endpoints = edges.select(["subject_id", "object_id"])
    ids = pc.unique(pa.concat_arrays([col.cast(pa.large_string()).combine_chunks() for col in endpoints.columns]))
    if not 1 <= dim <= 4096 or not 0 <= epochs <= 10_000 or len(ids) * dim > 32_000_000:
        raise ValueError("invalid graph dimensions or epochs")
    ids = pc.take(ids, pc.sort_indices(ids))
    values = _run(endpoints, 1, dim, epochs, seed)
    if len(values) != 9 + len(ids) * dim:
        raise RuntimeError("inconsistent graph result")
    fields = ("pair_accuracy", "positive_cosine", "negative_cosine", "ranking_loss")
    initial = dict(zip(fields, values.slice(1, 4).to_pylist(), strict=True))
    fitted = dict(zip(fields, values.slice(5, 4).to_pylist(), strict=True))
    vectors = pa.FixedSizeListArray.from_arrays(values.slice(9).cast(pa.float32()), dim)
    table = pa.table({"node_id": ids, "embedding": vectors})
    receipt = {
        "model": "jcube-rust-pairwise-v1",
        "epochs": epochs,
        "seed": seed,
        "dim": dim,
        "metrics_on": "training_pairs",
        "backend": backend_info(),
    }
    return GraphFit(
        table.replace_schema_metadata({"jcube.training": json.dumps(receipt, sort_keys=True)}),
        initial,
        fitted,
        int(values[0].as_py()),
    )


def predict_sequence(table: pa.Table, *, context_length: int = 4, num_steps: int = 1, epochs: int = 8) -> pa.Table:
    """Fit a normalized autoregression per column and recursively predict future rows in input order."""
    values = _run(_numeric(table), 2, context_length, num_steps, epochs)
    if len(values) != num_steps * table.num_columns:
        raise RuntimeError("inconsistent prediction shape")
    return pa.table(
        {
            name: pc.take(values, pa.array(range(j, len(values), table.num_columns)))
            for j, name in enumerate(table.column_names)
        }
    )


def _embeddings(table: pa.Table | pa.FixedSizeListArray | pa.ChunkedArray) -> pa.Table:
    if isinstance(table, pa.Table):
        return _numeric(table)
    if not pa.types.is_fixed_size_list(table.type) or table.type.value_type not in (pa.float32(), pa.float64()):
        raise TypeError("expected fixed-size float vectors")
    return pa.table({"embedding": table})


def project_embeddings(
    table: pa.Table | pa.FixedSizeListArray | pa.ChunkedArray, *, dim: int, seed: int = 42
) -> pa.FixedSizeListArray:
    """Seeded Gaussian projection followed by L2 normalization, preserving row order."""
    values = _run(_embeddings(table), 3, dim, 0, seed)
    return pa.FixedSizeListArray.from_arrays(values, dim)


_GRID = (2.5, 4.0, 8.0, 16.0)


@dataclass(frozen=True)
class CalibratedTailFlow:
    """A synthetic-task calibrated Rust Student-t scorer, distinct from a neural flow checkpoint."""

    nu: float
    synthetic_steps: int
    seed: int
    backend: str = "rust-tailflow-calibrated-v1"

    def __post_init__(self) -> None:
        if (
            self.backend != "rust-tailflow-calibrated-v1"
            or self.nu not in _GRID
            or type(self.synthetic_steps) is not int
            or not 1 <= self.synthetic_steps <= 1024
            or type(self.seed) is not int
            or not 0 <= self.seed <= 0xFFFFFFFF
        ):
            raise ValueError("invalid native TailFlow checkpoint")

    @classmethod
    def meta_fit(cls, *, synthetic_steps: int = 40, seed: int = 42) -> CalibratedTailFlow:
        cls(_GRID[0], synthetic_steps, seed)
        result = _run(pa.table({"nu": _GRID}), 5, synthetic_steps, 0, seed)
        if len(result) != 1:
            raise RuntimeError("inconsistent calibration result")
        return cls(result[0].as_py(), synthetic_steps, seed)

    def score_table(self, table: pa.Table) -> pa.Array:
        features = _numeric(table)
        if not table.num_rows or any(not pc.all(pc.is_finite(c)).as_py() for c in features.columns):
            raise ValueError("expected nonempty finite features")
        scores = tailflow_score_table(features, nu=self.nu)
        if scores is None:
            raise RuntimeError("JCube native TailFlow kernel unavailable")
        if len(scores) != table.num_rows or not all(map(math.isfinite, scores.to_pylist())):
            raise ValueError("invalid native scores")
        return scores

    def save(self, path: str | Path) -> None:
        with Path(path).open("x", encoding="utf-8") as stream:
            json.dump(asdict(self), stream, sort_keys=True)

    @classmethod
    def load(cls, path: str | Path) -> CalibratedTailFlow:
        try:
            obj = json.loads(Path(path).read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("expected a native TailFlow JSON checkpoint") from exc
        if not isinstance(obj, dict) or set(obj) != {"nu", "synthetic_steps", "seed", "backend"}:
            raise ValueError("invalid native TailFlow checkpoint")
        return cls(**obj)


def representation_health(
    table: pa.Table | pa.FixedSizeListArray | pa.ChunkedArray, *, directions: int = 64, seed: int = 42
) -> dict[str, float]:
    """Evaluate the covariance spectrum, norm, SAC and projected Epps-Pulley diagnostics."""
    values = _run(_embeddings(table), 4, directions, 0, seed)
    return dict(zip(("effective_rank", "norm", "sac", "sigreg"), values.to_pylist(), strict=True))
