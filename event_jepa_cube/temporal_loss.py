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


def _row_l2_norms(values: pa.FixedSizeListArray) -> pa.Array:
    """Compute overflow-safe per-row Euclidean L2 norms in pure PyArrow."""
    flat = pc.cast(values.flatten(), pa.float64())
    row_ids = pc.list_parent_indices(values)
    abs_flat = pc.abs(flat)
    max_tbl = pa.table({"r": row_ids, "a": abs_flat}).group_by("r", use_threads=False).aggregate([("a", "max")])
    row_max = max_tbl.sort_by("r")["a_max"].combine_chunks()
    safe_max = pc.if_else(pc.equal(row_max, 0.0), 1.0, row_max)
    expanded_max = pc.take(safe_max, row_ids)
    scaled = pc.divide(flat, expanded_max)
    sq_scaled = pc.multiply(scaled, scaled)
    sum_tbl = pa.table({"r": row_ids, "s": sq_scaled}).group_by("r", use_threads=False).aggregate([("s", "sum")])
    sq_sum = sum_tbl.sort_by("r")["s_sum"].combine_chunks()
    norms = pc.multiply(row_max, pc.sqrt(sq_sum))
    if not pc.all(pc.is_finite(norms)).as_py():
        raise ValueError("temporal loss overflowed")
    return norms


def _row_normalized_mean_square(values: pa.FixedSizeListArray, denom_norms: pa.Array) -> float:
    """Compute mean_i ((||values[i]||_2 / denom_norms[i])^2) safely without squaring huge norms first."""
    row_norms = _row_l2_norms(values)
    ratios = pc.divide(row_norms, denom_norms)
    sq_ratios = pc.multiply(ratios, ratios)
    if not pc.all(pc.is_finite(sq_ratios)).as_py():
        raise ValueError("temporal loss overflowed")
    mean_val = pc.mean(sq_ratios).as_py()
    if mean_val is None or not math.isfinite(mean_val):
        raise ValueError("temporal loss overflowed")
    return float(mean_val)


def temporal_difference_loss(
    predicted: pa.FixedSizeListArray | pa.ChunkedArray,
    target: pa.FixedSizeListArray | pa.ChunkedArray,
    *,
    sequence_offsets: Sequence[int],
    delta_weight: float = 1.0,
    normalize_by_target: bool = False,
    eps: float = 1e-12,
) -> TemporalDifferenceResult:
    """Compute state MSE plus weighted consecutive-change MSE and its prediction gradient.

    Inputs are ordered fixed-size float vectors, one row per time position. Offsets
    start at zero and end at the row count, with strictly nonempty sequences.
    By default (``normalize_by_target=False``), state MSE averages all vector
    elements and change MSE averages all adjacent within-sequence pairs and their
    vector elements. When ``normalize_by_target=True``, matches Eq. (4) of the
    Sedenion Latent Distillation protocol by dividing each row's squared residual
    by ``max(||target[j]||^2, eps)`` and each valid pair's squared difference by
    ``max(||target[j+1]||^2, eps)``. When no pairs exist, ``change_loss`` is zero.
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
    if isinstance(eps, bool) or not isinstance(eps, Real):
        raise TypeError("eps must be a finite positive number")
    try:
        eps_val = float(eps)
    except OverflowError as exc:
        raise ValueError("eps must be a finite positive number") from exc
    if not math.isfinite(eps_val) or eps_val <= 0:
        raise ValueError("eps must be a finite positive number")
    if not isinstance(normalize_by_target, bool):
        raise TypeError("normalize_by_target must be a bool")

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
    pair_count = rows - len(boundaries) + 1
    change_loss = 0.0

    if not normalize_by_target:
        state_loss = _mean_square(residual, elements)
        gradient = pc.multiply(residual, 2.0 / elements)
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
    else:
        target_fsl = pa.FixedSizeListArray.from_arrays(t, width)
        residual_fsl = pa.FixedSizeListArray.from_arrays(residual, width)
        target_l2 = _row_l2_norms(target_fsl)
        denom_norms = pc.max_element_wise(target_l2, math.sqrt(eps_val))
        state_loss = _row_normalized_mean_square(residual_fsl, denom_norms)
        row_ids = pc.list_parent_indices(residual_fsl)
        expanded_denom_norm = pc.take(denom_norms, row_ids)
        # Divide twice by denom_norm instead of once by denom_norm^2 to prevent huge-norm overflow
        res_scaled = pc.divide(pc.divide(residual, expanded_denom_norm), expanded_denom_norm)
        gradient = pc.multiply(res_scaled, 2.0 / rows)
        if pair_count:
            differences = pc.subtract(residual.slice(width), residual.slice(0, elements - width))
            differences = _mask_pairs(differences, boundaries, width)
            _finite(differences, "consecutive difference")
            diff_fsl = pa.FixedSizeListArray.from_arrays(differences, width)
            pair_l2 = _row_l2_norms(diff_fsl)
            next_denom_norms = denom_norms.slice(1)
            pair_ratios = pc.divide(pair_l2, next_denom_norms)
            pair_sq = pc.multiply(pair_ratios, pair_ratios)
            if not pc.all(pc.is_finite(pair_sq)).as_py():
                raise ValueError("temporal loss overflowed")
            pair_total = pc.sum(pair_sq).as_py()
            if pair_total is None or not math.isfinite(pair_total):
                raise ValueError("temporal loss overflowed")
            change_loss = float(pair_total / pair_count)
            pair_row_ids = pc.list_parent_indices(diff_fsl)
            expanded_next_norm = pc.take(next_denom_norms, pair_row_ids)
            # Scale by (weight / pair_count) before multiplying by 2.0 to avoid 2*weight overflow
            diff_div = pc.divide(pc.divide(differences, expanded_next_norm), expanded_next_norm)
            contribution = pc.multiply(pc.multiply(diff_div, weight / pair_count), 2.0)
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
