"""Differential Python<->Rust parity, FFI safety, zero-torch, and fallback tests for native distillation."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest

from event_jepa_cube import (
    CalibratedLatentAdapter,
    VocabularyMetric,
    apply_margin_trust_region,
    has_rust_distill,
    temporal_difference_loss,
    temporal_difference_loss_native,
)
from event_jepa_cube.arrow_bridge import fixed_size_list_to_numpy, numpy_to_fixed_size_list
from event_jepa_cube.native_graph import _graph_lib

if os.environ.get("JCUBE_REQUIRE_NATIVE", "").strip().lower() in {"1", "true", "yes"}:
    assert has_rust_distill(), "JCUBE_REQUIRE_NATIVE=1 set but native Rust distill kernels are unavailable"


def _require_rust() -> None:
    if not has_rust_distill():
        pytest.skip("native Rust distill library not built")


def test_graph_abi_version_remains_v1() -> None:
    _require_rust()
    lib = _graph_lib()
    assert lib is not None
    assert int(lib.jcube_graph_abi_version()) == 1


def test_native_distill_does_not_load_torch() -> None:
    _require_rust()
    code = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft'}:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, Guard())
import numpy as np
import event_jepa_cube as jc

assert jc.has_rust_distill() is True
rng = np.random.default_rng(11)
ad = jc.CalibratedLatentAdapter(dim=32, units=2, block_dim=16, topology='split', seed=1)
native = ad.compile_native()
h10 = rng.normal(size=(8, 32))
h20 = rng.normal(size=(8, 32))
h30 = rng.normal(size=(8, 32))
out = native.forward(h10, h20, h30)
assert out.shape == (8, 32) and np.isfinite(out).all()
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_jcube_no_rust_fallback_preserves_functionality() -> None:
    code = """
import numpy as np
import event_jepa_cube as jc

assert jc.has_rust_distill() is False
rng = np.random.default_rng(12)
ad = jc.CalibratedLatentAdapter(dim=32, units=2, block_dim=16, topology='split', seed=2)
h = rng.normal(size=(4, 32))
out = ad.forward(h, h, h, backend='auto')
assert out.shape == (4, 32)
try:
    ad.forward(h, h, h, backend='rust')
except RuntimeError:
    pass
else:
    raise AssertionError('expected RuntimeError for backend=rust when JCUBE_NO_RUST=1')

w_s = rng.normal(size=(16, 32))
bounded, scales = jc.apply_margin_trust_region(h, out, max_logit_range=0.1, student_head=w_s, backend='auto')
assert bounded.shape == h.shape and scales.shape == (4,)
"""
    env = dict(os.environ, JCUBE_NO_RUST="1")
    env.pop("JCUBE_REQUIRE_NATIVE", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_minimal_runtime_without_numpy_guards_native_distill_exports() -> None:
    code = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch'}:
            raise ModuleNotFoundError('blocked ' + fullname, name=fullname.split('.')[0])
sys.meta_path.insert(0, Guard())
import event_jepa_cube as jc

assert 'has_rust_distill' not in jc.__all__
assert 'NativeDistillAdapter' not in jc.__all__
for name in ('has_rust_distill', 'NativeDistillAdapter', 'temporal_difference_loss_native'):
    try:
        getattr(jc, name)
    except ImportError as exc:
        assert 'event-jepa-cube[numpy]' in str(exc)
    else:
        raise AssertionError(f'expected ImportError for {name} without numpy')
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    ("topology", "calibrated_split", "symmetric_gates"),
    [
        ("rank6", True, True),
        ("static", True, True),
        ("ordered", True, True),
        ("split", True, True),
        ("split", False, False),
        ("random_inner", True, True),
        ("random_outer", True, True),
        ("random_both", True, True),
    ],
)
@pytest.mark.parametrize("n_rows", [5, 80])
def test_rust_vs_numpy_forward_parity_all_topologies_small_and_parallel_batches(
    topology: str, calibrated_split: bool, symmetric_gates: bool, n_rows: int
) -> None:
    _require_rust()
    rng = np.random.default_rng(1200 + n_rows)
    dim, units, block_dim = 64, 3, 16
    gamma = rng.uniform(0.7, 1.3, size=dim)
    ad = CalibratedLatentAdapter(
        dim=dim,
        units=units,
        block_dim=block_dim,
        topology=topology,
        seed=7,
        calibrated_split=calibrated_split,
        symmetric_gates=symmetric_gates,
        gamma=gamma,
    )
    ad.angles = rng.normal(0.0, 0.22, size=ad.angles.shape)
    ad.gains = rng.normal(0.6, 0.25, size=ad.gains.shape)
    if not symmetric_gates:
        ad.gains[:, 0] = 1.0

    h10 = rng.normal(size=(n_rows, dim))
    h20 = rng.normal(size=(n_rows, dim))
    h30 = rng.normal(size=(n_rows, dim))

    out_np = ad.forward(h10, h20, h30, backend="numpy")
    out_rs = ad.forward(h10, h20, h30, backend="rust")
    native = ad.compile_native()
    out_compiled = native.forward(h10, h20, h30)
    out_prealloc = np.empty_like(out_np)
    native.forward(h10, h20, h30, out=out_prealloc)

    assert isinstance(out_np, np.ndarray)
    assert isinstance(out_rs, np.ndarray)
    np.testing.assert_allclose(out_rs, out_np, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_compiled, out_np, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(out_prealloc, out_np, rtol=1e-11, atol=1e-11)


def test_in_place_parameter_mutation_invalidates_native_cache() -> None:
    _require_rust()
    rng = np.random.default_rng(1300)
    ad = CalibratedLatentAdapter(dim=32, units=2, block_dim=16, topology="split", seed=3)
    h10, h20, h30 = rng.normal(size=(4, 32)), rng.normal(size=(4, 32)), rng.normal(size=(4, 32))

    y0 = ad.forward(h10, h20, h30, backend="rust")
    np.testing.assert_allclose(y0, ad.forward(h10, h20, h30, backend="numpy"), rtol=1e-12, atol=1e-12)

    ad.a[0, 0, 0] += 0.5
    y1 = ad.forward(h10, h20, h30, backend="rust")
    assert not np.allclose(y1, y0)
    np.testing.assert_allclose(y1, ad.forward(h10, h20, h30, backend="numpy"), rtol=1e-12, atol=1e-12)

    ad.angles[0] += 0.15
    y2 = ad.forward(h10, h20, h30, backend="rust")
    np.testing.assert_allclose(y2, ad.forward(h10, h20, h30, backend="numpy"), rtol=1e-12, atol=1e-12)

    ad.gains[0, 1] += 0.3
    y3 = ad.forward(h10, h20, h30, backend="rust")
    np.testing.assert_allclose(y3, ad.forward(h10, h20, h30, backend="numpy"), rtol=1e-12, atol=1e-12)

    ad.gamma[0] += 0.25
    y4 = ad.forward(h10, h20, h30, backend="rust")
    np.testing.assert_allclose(y4, ad.forward(h10, h20, h30, backend="numpy"), rtol=1e-12, atol=1e-12)


def test_rust_arrow_ipc_forward_parity_and_node_id_invariants() -> None:
    _require_rust()
    rng = np.random.default_rng(1400)
    ad = CalibratedLatentAdapter(dim=32, units=2, block_dim=16, topology="split", seed=5)
    ad.angles = rng.normal(0.0, 0.15, size=ad.angles.shape)
    h10 = rng.normal(size=(12, 32)).astype(np.float32)
    h20 = rng.normal(size=(12, 32)).astype(np.float32)
    h30 = rng.normal(size=(12, 32)).astype(np.float32)
    tbl = pa.table(
        {
            "node_id": pa.array([f"tok-{i}" for i in range(12)]),
            "h10": numpy_to_fixed_size_list(h10),
            "h20": numpy_to_fixed_size_list(h20),
            "h30": numpy_to_fixed_size_list(h30),
        }
    )

    out_np = ad.arrow_forward(tbl, backend="numpy")
    out_rs = ad.arrow_forward(tbl, backend="rust")
    assert out_rs.schema.names == ["node_id", "embedding"]
    assert out_rs["node_id"].to_pylist() == out_np["node_id"].to_pylist()
    np.testing.assert_allclose(
        fixed_size_list_to_numpy(out_rs["embedding"]),
        fixed_size_list_to_numpy(out_np["embedding"]),
        rtol=1e-6,
        atol=1e-6,
    )

    # Direct NativeDistillAdapter.arrow_forward must ALSO reject bad node_id in Rust
    native = ad.compile_native()
    fsl = numpy_to_fixed_size_list(h10[:3])
    for bad_ids in (
        pa.array(["a", None, "c"]),
        pa.array(["a", "", "c"]),
        pa.array(["dup", "dup", "c"]),
        pa.array([1, 2, 3]),
    ):
        bad_tbl = pa.table({"node_id": bad_ids, "h10": fsl, "h20": fsl, "h30": fsl})
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            native.arrow_forward(bad_tbl)


@pytest.mark.parametrize("n_rows", [5, 80])
def test_rust_trust_region_latent_and_streaming_head_parity(n_rows: int) -> None:
    _require_rust()
    rng = np.random.default_rng(1500 + n_rows)
    dim, vocab = 32, 128
    w_s = rng.normal(size=(vocab, dim))
    parent = rng.normal(size=(n_rows, dim))
    adapted = parent + 0.35 * rng.normal(size=(n_rows, dim))
    vm = VocabularyMetric.from_heads(w_s)

    b_lat_np, s_lat_np = apply_margin_trust_region(parent, adapted, max_logit_range=0.05, metric=vm, backend="numpy")
    b_lat_rs, s_lat_rs = apply_margin_trust_region(parent, adapted, max_logit_range=0.05, metric=vm, backend="rust")
    np.testing.assert_allclose(b_lat_rs, b_lat_np, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_lat_rs, s_lat_np, rtol=1e-12, atol=1e-12)

    b_hd_np, s_hd_np = apply_margin_trust_region(
        parent, adapted, max_logit_range=0.05, student_head=w_s, backend="numpy"
    )
    b_hd_rs, s_hd_rs = apply_margin_trust_region(
        parent, adapted, max_logit_range=0.05, student_head=w_s, backend="rust"
    )
    np.testing.assert_allclose(b_hd_rs, b_hd_np, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s_hd_rs, s_hd_np, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("normalize_by_target", [False, True])
def test_rust_temporal_difference_loss_parity_and_overflow_safety(normalize_by_target: bool) -> None:
    _require_rust()
    rng = np.random.default_rng(1600 + int(normalize_by_target))
    pred = rng.normal(size=(7, 9))
    targ = rng.normal(size=(7, 9))
    targ[3] = 0.0
    offsets = [0, 1, 3, 4, 7]

    ref = temporal_difference_loss(
        numpy_to_fixed_size_list(pred),
        numpy_to_fixed_size_list(targ),
        sequence_offsets=offsets,
        delta_weight=0.25,
        normalize_by_target=normalize_by_target,
        eps=0.1,
    )
    rs = temporal_difference_loss_native(
        pred,
        targ,
        sequence_offsets=offsets,
        delta_weight=0.25,
        normalize_by_target=normalize_by_target,
        eps=0.1,
    )
    assert rs.pair_count == ref.pair_count
    assert rs.loss == pytest.approx(ref.loss, rel=1e-12, abs=1e-12)
    assert rs.state_loss == pytest.approx(ref.state_loss, rel=1e-12, abs=1e-12)
    assert rs.change_loss == pytest.approx(ref.change_loss, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(rs.gradient, fixed_size_list_to_numpy(ref.gradient), rtol=1e-12, atol=1e-12)

    if normalize_by_target:
        large = temporal_difference_loss_native(
            np.array([[2e155], [0.0]]),
            np.array([[1e155], [1e155]]),
            sequence_offsets=[0, 2],
            delta_weight=1.0,
            normalize_by_target=True,
        )
        assert large.loss == pytest.approx(5.0, rel=1e-12)
        wt = temporal_difference_loss_native(
            np.array([[1.0, 0.0], [1.0, 1e-150]]),
            np.array([[1.0, 0.0], [1.0, 0.0]]),
            sequence_offsets=[0, 2],
            delta_weight=1e308,
            normalize_by_target=True,
        )
        assert wt.loss == pytest.approx(1e8, rel=1e-12)
        np.testing.assert_allclose(wt.gradient, [[0.0, -2e158], [0.0, 2e158]], rtol=1e-12)
