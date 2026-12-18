import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from event_jepa_cube import temporal_difference_loss


def vectors(rows, width, dtype=None):
    dtype = pa.float64() if dtype is None else dtype
    return pa.array(rows, type=pa.list_(dtype, width))


def reference(predicted, target, offsets, weight):
    residual = np.asarray(predicted, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    state = np.mean(residual**2)
    pairs = [np.diff(residual[a:b], axis=0) for a, b in zip(offsets, offsets[1:], strict=False) if b - a > 1]
    change = np.mean(np.concatenate(pairs) ** 2) if pairs else 0.0
    return state + weight * change, state, change


def test_sequences_do_not_share_temporal_pairs():
    predicted = vectors([[0.0], [1.0], [100.0], [101.0]], 1)
    target = vectors([[0.0]] * 4, 1)
    result = temporal_difference_loss(predicted, target, sequence_offsets=[0, 2, 4])
    assert result.state_loss == pytest.approx(5050.5)
    assert result.change_loss == pytest.approx(1.0)
    assert result.loss == pytest.approx(5051.5)
    assert result.pair_count == 2
    assert result.gradient.to_pylist() == [[-1.0], [1.5], [49.0], [51.5]]


@pytest.mark.parametrize("width", [1, 3, 8, 9, 16, 17])
@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
def test_loss_matches_independent_reference_across_boundaries(width, dtype):
    rng = np.random.default_rng(23 + width)
    predicted = rng.normal(size=(7, width)).astype(np.float32 if dtype == pa.float32() else np.float64)
    target = rng.normal(size=(7, width)).astype(predicted.dtype)
    offsets = [0, 1, 3, 4, 7]
    result = temporal_difference_loss(
        vectors(predicted.tolist(), width, dtype),
        vectors(target.tolist(), width, dtype),
        sequence_offsets=offsets,
        delta_weight=0.4,
    )
    loss, state, change = reference(predicted, target, offsets, 0.4)
    assert result.loss == pytest.approx(loss, rel=1e-12, abs=1e-12)
    assert result.state_loss == pytest.approx(state, rel=1e-12, abs=1e-12)
    assert result.change_loss == pytest.approx(change, rel=1e-12, abs=1e-12)
    assert result.pair_count == 3
    assert result.gradient.type == pa.list_(pa.float64(), width)


@pytest.mark.parametrize("width", [1, 3, 9, 17])
def test_gradient_matches_finite_differences_for_ragged_sequences(width):
    rng = np.random.default_rng(42)
    predicted = rng.normal(size=(5, width))
    target = rng.normal(size=(5, width))
    offsets = [0, 2, 3, 5]
    weight = 0.7
    result = temporal_difference_loss(
        vectors(predicted.tolist(), width),
        vectors(target.tolist(), width),
        sequence_offsets=offsets,
        delta_weight=weight,
    )
    finite_difference = np.empty_like(predicted)
    epsilon = 1e-6
    for row in range(5):
        for column in range(width):
            before = predicted[row, column]
            predicted[row, column] = before + epsilon
            plus = reference(predicted, target, offsets, weight)[0]
            predicted[row, column] = before - epsilon
            minus = reference(predicted, target, offsets, weight)[0]
            predicted[row, column] = before
            finite_difference[row, column] = (plus - minus) / (2 * epsilon)
    np.testing.assert_allclose(result.gradient.to_pylist(), finite_difference, rtol=2e-8, atol=2e-9)


def test_slices_and_chunked_arrays_respect_visible_rows():
    predicted = vectors([[999.0, 999.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [-999.0, -999.0]], 2)
    target = vectors([[99.0, 99.0], [0.0, 1.0], [2.0, 1.0], [4.0, 3.0], [-99.0, -99.0]], 2)
    expected = temporal_difference_loss(predicted.slice(1, 3), target.slice(1, 3), sequence_offsets=[0, 1, 3])
    chunks = pa.chunked_array([predicted.slice(1, 1), predicted.slice(2, 2)])
    result = temporal_difference_loss(chunks, pa.chunked_array([target.slice(1, 3)]), sequence_offsets=[0, 1, 3])
    assert result.loss == expected.loss
    assert result.gradient.equals(expected.gradient)


def test_slices_ignore_nulls_outside_the_visible_region():
    wrapped = vectors([None, [1.0, 2.0], [3.0, 4.0], [None, 0.0]], 2)
    visible = wrapped.slice(1, 2)
    target = vectors([[0.0, 0.0], [0.0, 0.0]], 2)
    result = temporal_difference_loss(visible, target, sequence_offsets=[0, 2])
    direct = temporal_difference_loss(vectors([[1.0, 2.0], [3.0, 4.0]], 2), target, sequence_offsets=[0, 2])
    assert result.loss == direct.loss
    assert result.gradient.equals(direct.gradient)


def test_arrow_ipc_roundtrip_preserves_loss_and_gradient(tmp_path):
    predicted = vectors([[0.0, 1.0], [1.0, 2.0], [7.0, 3.0]], 2, pa.float32())
    target = vectors([[0.0, 0.0], [0.0, 1.0], [6.0, 3.0]], 2, pa.float32())
    table = pa.table({"predicted": predicted, "target": target})
    path = tmp_path / "latents.arrow"
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    expected = temporal_difference_loss(predicted, target, sequence_offsets=[0, 2, 3], delta_weight=0.5)
    with pa.memory_map(str(path), "r") as source:
        restored = pa.ipc.open_file(source).read_all()
        actual = temporal_difference_loss(
            restored["predicted"], restored["target"], sequence_offsets=[0, 2, 3], delta_weight=0.5
        )
    assert actual.loss == expected.loss
    assert actual.gradient.equals(expected.gradient)


def test_single_positions_and_zero_weight():
    predicted = vectors([[1.0, -1.0], [2.0, 3.0]], 2)
    target = vectors([[0.0, 0.0], [0.0, 0.0]], 2)
    single = temporal_difference_loss(predicted, target, sequence_offsets=[0, 1, 2], delta_weight=2.0)
    assert single.change_loss == 0.0
    assert single.pair_count == 0
    assert single.loss == pytest.approx(3.75)
    np.testing.assert_allclose(single.gradient.to_pylist(), [[0.5, -0.5], [1.0, 1.5]])
    unweighted = temporal_difference_loss(predicted, target, sequence_offsets=[0, 2], delta_weight=0.0)
    assert unweighted.loss == single.loss
    assert unweighted.pair_count == 1
    assert unweighted.gradient.equals(single.gradient)


@pytest.mark.parametrize("offsets", [[], [0], [0, 0, 2], [0, 1], [1, 2], [0, 3, 2], [0, 1, 1, 2]])
def test_invalid_sequence_boundaries_are_rejected(offsets):
    value = vectors([[1.0], [2.0]], 1)
    with pytest.raises(ValueError, match="sequence_offsets"):
        temporal_difference_loss(value, value, sequence_offsets=offsets)


def test_invalid_types_nulls_and_nonfinite_values_are_rejected():
    value = vectors([[1.0], [2.0]], 1)
    with pytest.raises(TypeError, match="integers"):
        temporal_difference_loss(value, value, sequence_offsets=[0, True, 2])
    with pytest.raises(TypeError, match="fixed-size float"):
        temporal_difference_loss(pa.array([[1], [2]]), value, sequence_offsets=[0, 2])
    with pytest.raises(ValueError, match="shapes"):
        temporal_difference_loss(value, vectors([[1.0, 2.0]] * 2, 2), sequence_offsets=[0, 2])
    with pytest.raises(ValueError, match="nonempty"):
        temporal_difference_loss(vectors([], 1), vectors([], 1), sequence_offsets=[0, 0])
    for rows in ([[1.0], None], [[1.0], [None]]):
        with pytest.raises(ValueError, match="nulls"):
            temporal_difference_loss(vectors(rows, 1), value, sequence_offsets=[0, 2])
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="finite"):
            temporal_difference_loss(vectors([[bad], [1.0]], 1), value, sequence_offsets=[0, 2])
    for bad_weight in (-1.0, float("nan"), float("inf"), 10**1000):
        with pytest.raises(ValueError, match="delta_weight"):
            temporal_difference_loss(value, value, sequence_offsets=[0, 2], delta_weight=bad_weight)
    for bad_weight in (True, "1"):
        with pytest.raises(TypeError, match="delta_weight"):
            temporal_difference_loss(value, value, sequence_offsets=[0, 2], delta_weight=bad_weight)
    with pytest.raises(ValueError, match="overflowed"):
        temporal_difference_loss(vectors([[1e308], [1.0]], 1), value, sequence_offsets=[0, 2])


def test_no_torch_import_is_needed():
    code = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft'}:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, Guard())
import pyarrow as pa
import event_jepa_cube as j
p = pa.array([[0.0], [1.0]], type=pa.list_(pa.float32(), 1))
t = pa.array([[0.0], [0.0]], type=pa.list_(pa.float32(), 1))
result = j.temporal_difference_loss(p, t, sequence_offsets=[0, 2])
assert result.loss == 1.5
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_minimal_runtime_does_not_require_numpy_or_torch():
    code = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch'}:
            raise ModuleNotFoundError('blocked ' + fullname, name=fullname.split('.')[0])
sys.meta_path.insert(0, Guard())
import pyarrow as pa
import event_jepa_cube as j
from event_jepa_cube import *
p = pa.array([[0.0], [1.0]], type=pa.list_(pa.float64(), 1))
t = pa.array([[0.0], [0.0]], type=pa.list_(pa.float64(), 1))
assert abs(j.temporal_difference_loss(p, t, sequence_offsets=[0, 2]).loss - 1.5) < 1e-12
assert callable(temporal_difference_loss)
assert 'numpy' not in sys.modules and 'torch' not in sys.modules
assert 'tail_profile' not in j.__all__
assert 'fit_spectral_jepa' not in j.__all__
assert 'decode_media_rgb' not in j.__all__
for name in ('tail_profile', 'fit_spectral_jepa', 'decode_media_rgb'):
    try:
        getattr(j, name)
    except ImportError as exc:
        assert 'event-jepa-cube[numpy]' in str(exc)
    else:
        raise AssertionError(f'missing optional dependency was not reported for {name}')
res = j.materialize_database_graph({'items': pa.table({'id': [1, 2], 'val': [10.0, 20.0]})})
assert res.n_nodes >= 2
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_numpy_tail_exports_remain_available_when_installed():
    import event_jepa_cube as j

    assert "tail_profile" in j.__all__
    assert callable(j.tail_profile)


def test_latent_element_limit_is_enforced():
    elements = 4_000_001
    flat = pa.repeat(pa.scalar(0.0, type=pa.float32()), elements)
    value = pa.FixedSizeListArray.from_arrays(flat, 1)
    with pytest.raises(ValueError, match="element limit"):
        temporal_difference_loss(value, value, sequence_offsets=[0, elements])


def test_saved_latent_smoke_verifies_hashes_and_descends(tmp_path):
    predicted = np.array([[[0.0], [1.0]], [[2.0], [3.0]]], dtype=np.float32)
    target = np.zeros_like(predicted)
    np.save(tmp_path / "wiki_fit-base.npy", predicted)
    np.save(tmp_path / "wiki_fit-target.npy", target)
    (tmp_path / "samples.json").write_text("{}")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    for producer, name in (("parent", "base"), ("teacher", "target")):
        filename = f"wiki_fit-{name}.npy"
        metadata = {"samples": digest(tmp_path / "samples.json"), "hashes": {filename: digest(tmp_path / filename)}}
        (tmp_path / f"wiki_fit-{producer}.json").write_text(json.dumps(metadata))
    script = Path(__file__).parents[1] / "experiments/sedenion_mixed/arrow_temporal_smoke.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path), "--sequences", "2"], check=True, capture_output=True, text=True
    )
    output = json.loads(result.stdout)
    assert output["sequences"] == 2 and output["pairs"] == 2
    assert output["loss_after"] < output["loss_before"]
    (tmp_path / "samples.json").write_text('{"changed": true}')
    invalid = subprocess.run(
        [sys.executable, str(script), str(tmp_path), "--sequences", "2"], capture_output=True, text=True
    )
    assert invalid.returncode != 0 and "do not match their metadata" in invalid.stderr


def test_large_finite_value_can_overflow_only_the_loss():
    value = vectors([[1e155], [0.0]], 1)
    zero = vectors([[0.0], [0.0]], 1)
    assert math.isfinite(value[0].as_py()[0])
    with pytest.raises(ValueError, match="overflowed"):
        temporal_difference_loss(value, zero, sequence_offsets=[0, 2])


def test_large_representable_mean_and_weight_do_not_overflow_intermediates():
    zero = vectors([[0.0], [0.0]], 1)
    large = vectors([[1e154], [1e154]], 1)
    result = temporal_difference_loss(large, zero, sequence_offsets=[0, 2])
    assert result.state_loss == pytest.approx(1e308)
    small = vectors([[0.0], [1e-150]], 1)
    result = temporal_difference_loss(small, zero, sequence_offsets=[0, 2], delta_weight=1e308)
    assert result.loss == pytest.approx(1e8)
    np.testing.assert_allclose(result.gradient.to_pylist(), [[-2e158], [2e158]], rtol=1e-15)


@pytest.mark.parametrize("width", [1, 4, 9])
def test_normalize_by_target_matches_eq4_reference_and_finite_differences(width):
    rng = np.random.default_rng(91 + width)
    predicted = rng.normal(size=(6, width))
    target = rng.normal(size=(6, width))
    target[2] = 0.0  # Exercises eps floor cleanly while staying within float64 FD dynamic range
    offsets = [0, 2, 3, 6]
    weight = 0.1
    eps = 0.25

    def eq4_ref(p, t):
        e = p - t
        d = np.maximum(np.sum(t**2, axis=1), eps)
        state = float(np.mean(np.sum(e**2, axis=1) / d))
        pair_terms = []
        for a, b in zip(offsets, offsets[1:], strict=False):
            for j in range(a, b - 1):
                de = e[j + 1] - e[j]
                pair_terms.append(float(np.sum(de**2) / d[j + 1]))
        change = float(np.mean(pair_terms)) if pair_terms else 0.0
        return state + weight * change, state, change

    result = temporal_difference_loss(
        vectors(predicted.tolist(), width),
        vectors(target.tolist(), width),
        sequence_offsets=offsets,
        delta_weight=weight,
        normalize_by_target=True,
        eps=eps,
    )
    loss, state, change = eq4_ref(predicted, target)
    assert result.loss == pytest.approx(loss, rel=1e-12, abs=1e-12)
    assert result.state_loss == pytest.approx(state, rel=1e-12, abs=1e-12)
    assert result.change_loss == pytest.approx(change, rel=1e-12, abs=1e-12)
    assert result.pair_count == 3

    fd = np.empty_like(predicted)
    step = 1e-6
    for i in range(6):
        for j in range(width):
            orig = predicted[i, j]
            predicted[i, j] = orig + step
            plus = eq4_ref(predicted, target)[0]
            predicted[i, j] = orig - step
            minus = eq4_ref(predicted, target)[0]
            predicted[i, j] = orig
            fd[i, j] = (plus - minus) / (2.0 * step)
    np.testing.assert_allclose(result.gradient.to_pylist(), fd, rtol=1e-7, atol=1e-8)


def test_normalize_by_target_rejects_invalid_args():
    value = vectors([[1.0], [2.0]], 1)
    with pytest.raises(TypeError, match="normalize_by_target"):
        temporal_difference_loss(value, value, sequence_offsets=[0, 2], normalize_by_target="yes")  # type: ignore[arg-type]
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            temporal_difference_loss(value, value, sequence_offsets=[0, 2], normalize_by_target=True, eps=bad_eps)
    with pytest.raises(TypeError, match="eps"):
        temporal_difference_loss(value, value, sequence_offsets=[0, 2], normalize_by_target=True, eps=True)


def test_normalize_by_target_handles_large_norms_and_extreme_delta_weight():
    large_pred = vectors([[2e155], [0.0]], 1)
    large_targ = vectors([[1e155], [1e155]], 1)
    res_large = temporal_difference_loss(
        large_pred, large_targ, sequence_offsets=[0, 2], delta_weight=1.0, normalize_by_target=True
    )
    assert math.isfinite(res_large.loss)
    assert res_large.state_loss == pytest.approx(1.0, rel=1e-12)
    assert res_large.change_loss == pytest.approx(4.0, rel=1e-12)
    assert res_large.loss == pytest.approx(5.0, rel=1e-12)

    tiny_pred = vectors([[1.0, 0.0], [1.0, 1e-150]], 2)
    unit_targ = vectors([[1.0, 0.0], [1.0, 0.0]], 2)
    res_wt = temporal_difference_loss(
        tiny_pred, unit_targ, sequence_offsets=[0, 2], delta_weight=1e308, normalize_by_target=True
    )
    assert math.isfinite(res_wt.loss)
    assert res_wt.loss == pytest.approx(1e8, rel=1e-12)
    grad = res_wt.gradient.to_pylist()
    assert all(math.isfinite(val) for row in grad for val in row)
    np.testing.assert_allclose(grad, [[0.0, -2e158], [0.0, 2e158]], rtol=1e-12)
