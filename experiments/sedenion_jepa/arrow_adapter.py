"""Arrow record-batch interface for the Sed14 research operator on CPU."""

import pyarrow as pa
import pyarrow.compute as pc
import torch

if __package__:
    from .model import correction
else:
    from model import correction
from sed13.operator import operands

from event_jepa_cube.arrow_bridge import fixed_size_list_to_torch, torch_to_fixed_size_list


@torch.inference_mode()
def predict_arrow(data, weights, topology, seed, *, allow_chunk_combine=False):
    """Return keyed predictions from read-only Arrow buffers.

    The input has ``node_id``, ``h10``, ``h20`` and ``h30`` columns. The three
    states must be fixed-size lists of 576 float32 values on CPU. Single-chunk
    numeric input shares its Arrow memory with the tensors. The output is a new
    allocation, wrapped by Arrow. Combining input chunks can allocate a copy.
    """
    if not isinstance(data, (pa.Table, pa.RecordBatch)):
        raise TypeError("expected an Arrow Table or RecordBatch")
    if len(set(data.schema.names)) != len(data.schema.names):
        raise ValueError("duplicate Arrow field names")
    if any(name not in data.schema.names for name in ("node_id", "h10", "h20", "h30")):
        raise ValueError("node_id, h10, h20 and h30 are required")
    ids = data.column(data.schema.get_field_index("node_id"))
    if not (pa.types.is_string(ids.type) or pa.types.is_large_string(ids.type)):
        raise ValueError("node_id must contain strings")
    if len(ids) == 0 or ids.null_count or pc.any(pc.equal(ids, "")).as_py():
        raise ValueError("node_id must be nonempty and have no null or empty values")
    if pc.count_distinct(ids).as_py() != len(ids):
        raise ValueError("node_id must be unique")
    views = []
    for name in ("h10", "h20", "h30"):
        col = data.column(data.schema.get_field_index(name))
        if not pa.types.is_fixed_size_list(col.type) or col.type.list_size != 576:
            raise ValueError(f"{name} must be a fixed-size list of 576 float32 values")
        if col.type.value_type != pa.float32():
            raise ValueError(f"{name} must contain float32 values")
        view = fixed_size_list_to_torch(col, allow_chunk_combine=allow_chunk_combine)
        if not torch.isfinite(view).all():
            raise ValueError(f"{name} must contain finite values")
        views.append(view)
    h10, h20, h30 = views
    if weights.device.type != "cpu" or weights.dtype != torch.float32:
        raise ValueError("weights must be a CPU float32 tensor")
    x, y, value, scale = operands(h10, h20, h30)
    predicted, _ = correction((x, y, value, scale, h30, None), weights, topology, seed)
    embedding = torch_to_fixed_size_list(predicted)
    return pa.table({"node_id": ids, "embedding": embedding})
