"""Arrow-native temporal loss and its gradient for ordered latent sequences."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import pyarrow as pa
import pyarrow.compute as pc

_MAX_ELEMENTS = 4_000_000


@dataclass(frozen=True)
class TemporalDifferenceResult:
    """Loss components and float64 gradient with respect to predicted vectors."""

    loss: float
    state_loss: float
    change_loss: float
    gradient: pa.FixedSizeListArray
    pair_count: int


def _vectors(value: pa.FixedSizeListArray | pa.ChunkedArray, name: str) -> pa.FixedSizeListArray:
    if (
        not isinstance(value, (pa.FixedSizeListArray, pa.ChunkedArray))
        or not pa.types.is_fixed_size_list(value.type)
        or value.type.value_type not in (pa.float32(), pa.float64())
    ):
        raise TypeError(f"{name} must contain fixed-size float vectors")
    if value.type.list_size <= 0 or len(value) == 0:
        raise ValueError(f"{name} must have nonempty rows and vectors")
    if len(value) * value.type.list_size > _MAX_ELEMENTS:
        raise ValueError(f"{name} exceeds the latent element limit of {_MAX_ELEMENTS}")
    if value.null_count:
        raise ValueError(f"{name} cannot contain nulls")
    if isinstance(value, pa.ChunkedArray):
        value = value.chunk(0) if value.num_chunks == 1 else value.combine_chunks()
    if value.flatten().null_count:
        raise ValueError(f"{name} cannot contain nulls")
    return value


def _offsets(offsets: Sequence[int], rows: int) -> tuple[int, ...]:
    if len(offsets) < 2 or len(offsets) > rows + 1:
        raise ValueError("sequence_offsets must contain nonempty sequence boundaries")
    result = tuple(offsets)
    if any(type(value) is not int for value in result):
        raise TypeError("sequence_offsets must contain integers")
    if result[0] != 0 or result[-1] != rows or any(a >= b for a, b in zip(result, result[1:], strict=False)):
        raise ValueError("sequence_offsets must start at zero, end at the row count, and increase strictly")
    return result


def _finite(values: pa.Array, name: str) -> None:
    if not pc.all(pc.is_finite(values)).as_py():
        raise ValueError(f"{name} must be finite")


def _mean_square(values: pa.Array, count: int) -> float:
    maximum = pc.max(pc.abs(values)).as_py()
    if maximum is None or not math.isfinite(maximum):
        raise ValueError("temporal loss overflowed")
    if maximum == 0:
        return 0.0
    scaled = pc.divide(values, maximum)
    total = pc.sum(pc.multiply(scaled, scaled)).as_py()
    if total is None:
        raise ValueError("temporal loss overflowed")
    magnitude = maximum * math.sqrt(total / count)
    result = magnitude * magnitude
    if not math.isfinite(result):
        raise ValueError("temporal loss overflowed")
    return float(result)


def _mask_pairs(values: pa.Array, offsets: tuple[int, ...], width: int) -> pa.Array:
    """Zero the differences that cross sequence boundaries."""
    if len(offsets) == 2:
        return values
    bitmap = bytearray(b"\xff") * ((len(values) + 7) // 8)
    for boundary in offsets[1:-1]:
        start = (boundary - 1) * width
        for index in range(start, start + width):
            bitmap[index // 8] &= ~(1 << (index % 8))
    valid = pa.Array.from_buffers(pa.bool_(), len(values), [None, pa.py_buffer(bitmap)])
    return pc.if_else(valid, values, 0.0)


def temporal_difference_loss(
    predicted: pa.FixedSizeListArray | pa.ChunkedArray,
    target: pa.FixedSizeListArray | pa.ChunkedArray,
    *,
    sequence_offsets: Sequence[int],
    delta_weight: float = 1.0,
) -> TemporalDifferenceResult:
    """Compute state MSE plus weighted consecutive-change MSE and its prediction gradient.

    Inputs are ordered fixed-size float vectors, one row per time position. Offsets
    start at zero and end at the row count, with strictly nonempty sequences.
    State MSE averages all vector elements; change MSE averages all adjacent pairs
    within sequences and their vector elements. When no pairs exist it is zero.
    Computation and the returned fixed-size-list gradient use float64. Arrow
    compute allocates intermediates; combining multiple chunks may also copy.
    """
    if isinstance(delta_weight, bool) or not isinstance(delta_weight, Real):
        raise TypeError("delta_weight must be a finite nonnegative number")
    try:
        weight = float(delta_weight)
    except OverflowError as exc:
        raise ValueError("delta_weight must be a finite nonnegative number") from exc
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("delta_weight must be a finite nonnegative number")
    predictions = _vectors(predicted, "predicted")
    targets = _vectors(target, "target")
    if len(predictions) != len(targets) or predictions.type.list_size != targets.type.list_size:
        raise ValueError("predicted and target vector shapes must match")
    rows, width = len(predictions), predictions.type.list_size
    boundaries = _offsets(sequence_offsets, rows)
    p = pc.cast(predictions.flatten(), pa.float64())
    t = pc.cast(targets.flatten(), pa.float64())
    _finite(p, "predicted")
    _finite(t, "target")
    residual = pc.subtract(p, t)
    _finite(residual, "prediction residual")
    elements = rows * width
    state_loss = _mean_square(residual, elements)
    gradient = pc.multiply(residual, 2.0 / elements)
    pair_count = rows - len(boundaries) + 1
    change_loss = 0.0
    if pair_count:
        differences = pc.subtract(residual.slice(width), residual.slice(0, elements - width))
        differences = _mask_pairs(differences, boundaries, width)
        _finite(differences, "consecutive difference")
        change_loss = _mean_square(differences, pair_count * width)
        contribution = pc.multiply(pc.multiply(differences, weight / (pair_count * width)), 2.0)
        zero = pa.repeat(pa.scalar(0.0, type=pa.float64()), width)
        incoming = pa.concat_arrays([zero, contribution])
        outgoing = pa.concat_arrays([contribution, zero])
        gradient = pc.add(gradient, pc.subtract(incoming, outgoing))
    loss = state_loss + weight * change_loss
    if not math.isfinite(loss):
        raise ValueError("temporal loss overflowed")
    _finite(gradient, "temporal gradient")
    return TemporalDifferenceResult(
        loss=loss,
        state_loss=state_loss,
        change_loss=change_loss,
        gradient=pa.FixedSizeListArray.from_arrays(gradient, width),
        pair_count=pair_count,
    )
