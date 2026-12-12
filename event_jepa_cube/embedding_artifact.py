"""Identity-preserving Arrow exchange between training, graph serving, and code ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

IPC_SUFFIXES = {".arrow", ".ipc", ".feather"}


def _read_ipc(path: Path) -> pa.Table:
    with pa.memory_map(str(path), "r") as source:
        opener = pa.ipc.open_file if source.read_at(6, 0) == b"ARROW1" else pa.ipc.open_stream
        return opener(source).read_all()


def _flat(values: pa.ChunkedArray) -> pa.Array:
    return values.chunk(0) if values.num_chunks == 1 else values.combine_chunks()


def _node_ids(values: Any) -> pa.Array:
    if isinstance(values, dict):
        if any(type(i) is not int for i in values.values()) or set(values.values()) != set(range(len(values))):
            raise ValueError("node vocabulary must assign each row exactly once")
        values = sorted(values, key=values.__getitem__)
    ids = pa.array(values) if not isinstance(values, (pa.Array, pa.ChunkedArray)) else values
    if not (pa.types.is_string(ids.type) or pa.types.is_large_string(ids.type)):
        raise ValueError("expected string node IDs")
    if isinstance(ids, pa.ChunkedArray):
        ids = _flat(ids)
    if not len(ids) or ids.null_count or pc.any(pc.equal(ids, "")).as_py():
        raise ValueError("empty or null node ID")
    if pc.count_distinct(ids).as_py() != len(ids):
        raise ValueError("duplicate node ID")
    return ids.cast(pa.large_string())


def graph_vocabulary(path: str | Path) -> pa.Array:
    import pyarrow.parquet as pq

    source = Path(path)
    names = ["subject_id", "object_id"]
    table = (
        _read_ipc(source).select(names)
        if source.suffix.lower() in IPC_SUFFIXES
        else pq.read_table(source, columns=names)
    )
    columns = [col.cast(pa.large_string()) for col in table.columns]
    return pc.unique(pa.chunked_array([chunk for col in columns for chunk in col.chunks], type=pa.large_string()))


def save_embeddings(table: pa.Table, path: str | Path) -> None:
    dest = Path(path)
    if dest.suffix.lower() not in IPC_SUFFIXES:
        raise ValueError("use .arrow, .ipc or .feather for graph embeddings")
    with dest.open("xb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def _vectors(table: pa.Table, expected: pa.Array | None) -> pa.Array:
    metadata = table.schema.metadata or {}
    if "node_id" in table.column_names or b"jcube.training" in metadata:
        if sorted(table.column_names) != ["embedding", "node_id"]:
            raise ValueError("keyed embeddings require node_id and embedding columns")
        if expected is None:
            raise ValueError("provide node_vocab to align keyed embeddings before removing node IDs")
        actual = _node_ids(table["node_id"])
        if len(actual) != len(expected):
            raise ValueError("node vocabulary and embeddings have different numbers of rows")
        vectors = table["embedding"]
        if not actual.equals(expected):
            indices = pc.index_in(expected, value_set=actual)
            if indices.null_count:
                raise ValueError("embedding node IDs differ from the graph vocabulary")
            vectors = pc.take(vectors, indices)
    elif (
        table.num_columns
        and b"jcube.shape" not in metadata
        and all(pa.types.is_floating(col.type) or pa.types.is_integer(col.type) for col in table.columns)
    ):
        import numpy as np

        if any(col.null_count for col in table.columns):
            raise ValueError("null positional embedding")
        flat = np.column_stack([_flat(col).cast(pa.float32()).to_numpy() for col in table.columns])
        vectors = pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel()), table.num_columns)
    elif table.num_columns == 1:
        vectors = table.column(0)
        if b"jcube.shape" in metadata and not pa.types.is_fixed_size_list(vectors.type):
            rows, width = (int(x) for x in metadata[b"jcube.shape"].split(b","))
            if min(rows, width) <= 0 or rows * width != len(vectors):
                raise ValueError("invalid shared tensor shape")
            vectors = pa.FixedSizeListArray.from_arrays(_flat(vectors), width)
    else:
        raise ValueError("expected a keyed embedding table or a positional vector column")
    if not pa.types.is_fixed_size_list(vectors.type) or vectors.type.list_size <= 0:
        raise ValueError("expected fixed-size embedding vectors")
    if vectors.type.value_type not in (pa.float32(), pa.float64()):
        raise ValueError("expected float32 or float64 vectors")
    if not len(vectors) or vectors.null_count:
        raise ValueError("empty or null embedding rows")
    if expected is not None and len(vectors) != len(expected):
        raise ValueError("node vocabulary and embeddings have different numbers of rows")
    return _flat(vectors) if isinstance(vectors, pa.ChunkedArray) else vectors


def load_embedding_matrix(path: str | Path | pa.Table, *, node_vocab: Any = None) -> Any:
    """Return a dense float32 matrix in vocabulary order. Only explicit legacy files can load positional weights."""
    expected = _node_ids(node_vocab) if node_vocab is not None else None
    if isinstance(path, pa.Table):
        table = path
    else:
        source = Path(path)
        if source.suffix.lower() in {".pt", ".pth"}:
            from .legacy_checkpoint import load_legacy_matrix

            return load_legacy_matrix(source, len(expected) if expected is not None else None)
        if source.suffix.lower() not in IPC_SUFFIXES:
            raise ValueError("unsupported embedding artifact format")
        table = _read_ipc(source)
    vectors = _vectors(table, expected)
    values = vectors.flatten().cast(pa.float32())
    if values.null_count or not pc.all(pc.is_finite(values)).as_py():
        raise ValueError("expected complete finite float32 embeddings")
    return values.to_numpy(zero_copy_only=True).reshape(len(vectors), vectors.type.list_size)


def load_graph_embeddings(graph: str | Path, weights: str | Path, *, node_vocab: Any = None) -> tuple[Any, Any]:
    names = graph_vocabulary(graph) if node_vocab is None else _node_ids(node_vocab)
    matrix = load_embedding_matrix(weights, node_vocab=names)
    return names.to_numpy(zero_copy_only=False), matrix
