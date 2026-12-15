"""Unit, mathematical-identity, gradient-parity, and zero-torch tests for latent distillation."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest

from event_jepa_cube import (
    CalibratedLatentAdapter,
    CayleyDicksonAlgebra,
    VocabularyMetric,
    apply_margin_trust_region,
    certify_logit_margin,
)
from event_jepa_cube.arrow_bridge import numpy_to_fixed_size_list


def test_zero_torch_import_and_execution() -> None:
    code = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'peft'}:
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, Guard())
import numpy as np
import pyarrow as pa
import event_jepa_cube as jc

rng = np.random.default_rng(7)
w_s = rng.normal(size=(32, 16))
w_t = w_s + 0.1 * rng.normal(size=(32, 16))
vm = jc.VocabularyMetric.from_heads(w_s, w_t, ridge=1e-6)
adapter = jc.CalibratedLatentAdapter(dim=16, units=2, block_dim=8, topology='split', seed=1)
h10 = rng.normal(size=(6, 16))
h20 = rng.normal(size=(6, 16))
h30 = rng.normal(size=(6, 16))
target = rng.normal(size=(6, 16))
step1 = adapter.step_arrow_temporal_loss(h10, h20, h30, target, sequence_offsets=[0, 3, 6], metric=vm, lr=0.02)
step2 = adapter.step_arrow_temporal_loss(h10, h20, h30, target, sequence_offsets=[0, 3, 6], metric=vm, lr=0.02)
assert step2['loss'] < step1['loss']
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_minimal_runtime_without_numpy_allows_eq4_arrow_loss_and_guards_distill_exports() -> None:
    code = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch'}:
            raise ModuleNotFoundError('blocked ' + fullname, name=fullname.split('.')[0])
sys.meta_path.insert(0, Guard())
import pyarrow as pa
import event_jepa_cube as jc

p = pa.array([[1.0, 2.0], [3.0, 4.0], [0.0, 1.0]], type=pa.list_(pa.float64(), 2))
t = pa.array([[1.0, 0.0], [1.0, 2.0], [0.0, 2.0]], type=pa.list_(pa.float64(), 2))
res = jc.temporal_difference_loss(p, t, sequence_offsets=[0, 2, 3], delta_weight=0.1, normalize_by_target=True)
assert res.loss > 0.0 and res.pair_count == 1
assert 'numpy' not in sys.modules and 'torch' not in sys.modules
try:
    jc.VocabularyMetric
except ImportError as exc:
    assert 'event-jepa-cube[numpy]' in str(exc)
else:
    raise AssertionError('expected ImportError for VocabularyMetric without numpy')
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_theorem5_vocabulary_metric_pythagorean_equivalence_and_gradient() -> None:
    rng = np.random.default_rng(101)
    w_s = rng.normal(size=(96, 24))
    w_t = w_s + 0.25 * rng.normal(size=(96, 24))
    token_weights = rng.uniform(0.5, 2.0, size=96)
    token_weights /= token_weights.sum()

    metric = VocabularyMetric.from_heads(w_s, w_t, token_weights=token_weights, ridge=0.0)
    assert metric.head_aligned is True

    u = rng.normal(size=(8, 24))
    t = rng.normal(size=(8, 24))
    w_sc = w_s - (token_weights @ w_s)[None, :]
    w_tc = w_t - (token_weights @ w_t)[None, :]
    full_mse = np.sum(((u @ w_sc.T - t @ w_tc.T) ** 2) * token_weights[None, :], axis=1)
    t_star = metric.align_targets(t)
    irreducible = np.sum(((t_star @ w_sc.T - t @ w_tc.T) ** 2) * token_weights[None, :], axis=1)
    latent_term = np.sum(((u - t_star) @ metric.factor.T) ** 2, axis=1)
    np.testing.assert_allclose(full_mse, latent_term + irreducible, rtol=1e-10, atol=1e-11)

    # Finite-difference gradient check with sequence boundaries, Eq. 8 trust region, and Arrow input
    offsets = [0, 3, 4, 8]
    parent = rng.normal(size=(8, 24))
    res_np = metric.loss_and_grad(
        u,
        t,
        parent_states=parent,
        sequence_offsets=offsets,
        delta_weight=0.25,
        trust_region_weight=0.30,
        normalize_by_target=True,
    )
    res_pa = metric.loss_and_grad(
        numpy_to_fixed_size_list(u),
        numpy_to_fixed_size_list(t),
        parent_states=numpy_to_fixed_size_list(parent),
        sequence_offsets=offsets,
        delta_weight=0.25,
        trust_region_weight=0.30,
        normalize_by_target=True,
    )
    assert res_np.trust_region_loss > 0.0
    assert res_pa.loss == pytest.approx(res_np.loss, rel=1e-12)
    np.testing.assert_allclose(res_pa.gradient, res_np.gradient, rtol=1e-12, atol=1e-12)

    eps = 1e-6
    grad_fd = np.zeros_like(u)
    for i in range(u.shape[0]):
        for j in range(u.shape[1]):
            u2 = u.copy()
            u2[i, j] += eps
            lp = metric.loss_and_grad(
                u2,
                t,
                parent_states=parent,
                sequence_offsets=offsets,
                delta_weight=0.25,
                trust_region_weight=0.30,
                normalize_by_target=True,
            ).loss
            u2[i, j] -= 2 * eps
            lm = metric.loss_and_grad(
                u2,
                t,
                parent_states=parent,
                sequence_offsets=offsets,
                delta_weight=0.25,
                trust_region_weight=0.30,
                normalize_by_target=True,
            ).loss
            grad_fd[i, j] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(res_np.gradient, grad_fd, rtol=1e-7, atol=1e-8)


def test_fisher_matrix_identity_matches_exact_per_sample_covariance() -> None:
    rng = np.random.default_rng(202)
    w_s = rng.normal(size=(40, 12))
    w_t = w_s + 0.2 * rng.normal(size=(40, 12))
    t_states = rng.normal(size=(15, 12))

    # Direct per-sample Fisher average
    logits = t_states @ w_t.T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    direct_s = np.zeros((12, 12))
    direct_st = np.zeros((12, 12))
    for p in probs:
        cov = np.diag(p) - np.outer(p, p)
        direct_s += w_s.T @ cov @ w_s
        direct_st += w_s.T @ cov @ w_t
    direct_s /= len(probs)
    direct_st /= len(probs)

    # Fast exact O(V d^2 + N d^2) algebraic identity
    p_bar = probs.mean(axis=0)
    mu_s = probs @ w_s
    mu_t = probs @ w_t
    fast_s = (w_s * p_bar[:, None]).T @ w_s - (mu_s.T @ mu_s) / len(probs)
    fast_st = (w_s * p_bar[:, None]).T @ w_t - (mu_s.T @ mu_t) / len(probs)
    np.testing.assert_allclose(fast_s, direct_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fast_st, direct_st, rtol=1e-12, atol=1e-12)

    fm = VocabularyMetric.from_fisher_matrices(fast_s, fast_st, row_contrast_bound=5.0, ridge=1e-6)
    assert fm.dim == 12
    assert fm.head_aligned is True


def test_equations_8_and_9_margin_certificate_and_trust_region() -> None:
    rng = np.random.default_rng(303)
    w_s = rng.normal(size=(128, 16))
    parent = rng.normal(size=(25, 16))
    adapted = parent + 0.15 * rng.normal(size=(25, 16))
    ref_tokens = rng.integers(0, 128, size=25)

    cert = certify_logit_margin(parent, adapted, w_s, reference_tokens=ref_tokens, max_nll_tolerance=0.05)
    assert cert.bound_verified is True
    assert cert.delta_nll is not None
    # Exact Eq. (9) preservation check matches argmax comparison
    p_top = (parent @ w_s.T).argmax(axis=1)
    a_top = (adapted @ w_s.T).argmax(axis=1)
    np.testing.assert_array_equal(cert.argmax_preserved, p_top == a_top)
    # Sufficient condition (logit_range < top2_margin) always implies preservation
    assert np.all(cert.argmax_preserved[cert.sufficient_margin_certified])

    # Theorem 6: exact head trust-region strictly caps logit range and |Delta NLL|
    tau = 0.02
    bounded, scales = apply_margin_trust_region(parent, adapted, max_logit_range=tau, student_head=w_s)
    assert np.all((scales > 0.0) & (scales <= 1.0))
    cert_b = certify_logit_margin(parent, bounded, w_s, reference_tokens=ref_tokens, max_nll_tolerance=tau + 1e-12)
    assert cert_b.passes_nll_tolerance is True
    assert cert_b.delta_nll is not None
    assert float(np.max(np.abs(cert_b.delta_nll))) <= tau + 1e-10

    # Theorem 6 pure-latent trust-region (zero V-dim matmul!) also guarantees |Delta NLL| <= tau
    vm = VocabularyMetric.from_heads(w_s)
    bounded_lat, _ = apply_margin_trust_region(parent, adapted, max_logit_range=tau, metric=vm)
    cert_lat = certify_logit_margin(
        parent, bounded_lat, w_s, reference_tokens=ref_tokens, max_nll_tolerance=tau + 1e-12
    )
    assert cert_lat.passes_nll_tolerance is True


def test_cayley_dickson_algebra_properties_zero_divisors_and_randomization() -> None:
    # Octonions (dim 8) are normed; sedenions (dim 16) have nonzero zero-divisors (Biss et al. [5])
    oct_alg = CayleyDicksonAlgebra.canonical(8)
    rng = np.random.default_rng(404)
    a8, b8 = rng.normal(size=8), rng.normal(size=8)
    assert np.linalg.norm(oct_alg.multiply(a8, b8)) == pytest.approx(np.linalg.norm(a8) * np.linalg.norm(b8), rel=1e-12)

    sed = CayleyDicksonAlgebra.canonical(16)
    # Classic sedenion zero-divisor pair: (e_3 + e_10)(e_6 - e_15) = 0 under Biss et al. convention?
    # Verify existence of an exact zero divisor directly via singular values of L(e_i + e_j)
    found_zd = False
    for i in range(1, 8):
        for j in range(9, 16):
            if i == (j ^ 8):
                continue
            v = np.zeros(16)
            v[i] = 1.0
            v[j] = 1.0
            svals = np.linalg.svd(sed.left_matrix(v), compute_uv=False)
            if svals[-1] < 1e-10:
                found_zd = True
                break
        if found_zd:
            break
    assert found_zd, "sedenions A_4 must admit nonzero zero-divisors"

    # Randomizing XOR triples preserves identity e_0, basis squares e_i^2 = -1, and changes signs
    a32 = CayleyDicksonAlgebra.canonical(32)
    r32 = a32.randomize_triples(seed=130939)
    assert np.all(r32.signs[0, :] == 1.0)
    assert np.all(r32.signs[:, 0] == 1.0)
    assert np.all(np.diag(r32.signs)[1:] == -1.0)
    assert not np.array_equal(a32.signs, r32.signs)


def test_proposition1_scalar_frame_invariance_and_proposition2_isotropic_scale() -> None:
    rng = np.random.default_rng(505)
    # Proposition 1: static scalar component (gains[:, 1:] = 0) is invariant to orthogonal frame Q
    ad = CalibratedLatentAdapter(dim=64, units=3, block_dim=32, topology="static", seed=0, symmetric_gates=False)
    ad.gains[:, 1:] = 0.0
    h10, h20, h30 = rng.normal(size=(8, 64)), rng.normal(size=(8, 64)), rng.normal(size=(8, 64))
    out_eye = ad.forward(h10, h20, h30)
    ad.angles = rng.normal(0.0, 0.35, size=ad.angles.shape)
    out_rot = ad.forward(h10, h20, h30)
    np.testing.assert_allclose(out_eye, out_rot, rtol=1e-12, atol=1e-12)

    # Proposition 2: isotropic keys give energy ratio ~0.25 for legacy split vs ~1.00 for calibrated split & ordered
    n = 512
    alg32 = CayleyDicksonAlgebra.canonical(32)
    alg16 = CayleyDicksonAlgebra.canonical(16)
    z = rng.normal(size=(n, 32))
    px = rng.normal(size=(n, 32))
    qy = rng.normal(size=(n, 32))
    p_glob = px / np.linalg.norm(px, axis=-1, keepdims=True)
    q_glob = qy / np.linalg.norm(qy, axis=-1, keepdims=True)
    m_ord = alg32.multiply(q_glob, alg32.multiply(p_glob, z))
    m_split_legacy = np.concatenate(
        (
            alg16.multiply(q_glob[:, :16], alg16.multiply(p_glob[:, :16], z[:, :16])),
            alg16.multiply(q_glob[:, 16:], alg16.multiply(p_glob[:, 16:], z[:, 16:])),
        ),
        axis=-1,
    )
    p0 = px[:, :16] / np.linalg.norm(px[:, :16], axis=-1, keepdims=True)
    p1 = px[:, 16:] / np.linalg.norm(px[:, 16:], axis=-1, keepdims=True)
    q0 = qy[:, :16] / np.linalg.norm(qy[:, :16], axis=-1, keepdims=True)
    q1 = qy[:, 16:] / np.linalg.norm(qy[:, 16:], axis=-1, keepdims=True)
    m_split_cal = np.concatenate(
        (
            alg16.multiply(q0, alg16.multiply(p0, z[:, :16])),
            alg16.multiply(q1, alg16.multiply(p1, z[:, 16:])),
        ),
        axis=-1,
    )
    z_en = float(np.sum(z * z))
    assert abs(float(np.sum(m_ord**2)) / z_en - 1.0) < 0.08
    assert abs(float(np.sum(m_split_legacy**2)) / z_en - 0.25) < 0.04
    assert abs(float(np.sum(m_split_cal**2)) / z_en - 1.0) < 0.08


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
def test_calibrated_adapter_backprop_matches_finite_differences(
    topology: str, calibrated_split: bool, symmetric_gates: bool
) -> None:
    rng = np.random.default_rng(606)
    ad = CalibratedLatentAdapter(
        dim=16,
        units=2,
        block_dim=8,
        topology=topology,
        seed=4,
        calibrated_split=calibrated_split,
        symmetric_gates=symmetric_gates,
        dynamic_energy_norm=calibrated_split,
    )
    ad.angles = rng.normal(0.0, 0.12, size=ad.angles.shape)
    ad.gains = rng.normal(0.6, 0.2, size=ad.gains.shape)
    if not symmetric_gates:
        ad.gains[:, 0] = 1.0

    h10 = rng.normal(size=(4, 16))
    h20 = rng.normal(size=(4, 16))
    h30 = rng.normal(size=(4, 16))
    target = rng.normal(size=(4, 16))

    diag, cache = ad.forward_with_cache(h10, h20, h30)
    diff = diag.predicted - target
    g_pred = (2.0 / diff.size) * diff
    grads = ad.backward(g_pred, cache)

    eps = 1e-6
    for name in ("a", "c", "gains", "angles"):
        if topology == "rank6" and name in ("gains", "angles"):
            continue
        arr = getattr(ad, name)
        sample_indices = sorted({int(i) for i in np.linspace(0, arr.size - 1, min(arr.size, 8))})
        for idx in sample_indices:
            if not symmetric_gates and name == "gains" and (idx % ad.block_dim) == 0:
                continue
            orig = arr.flat[idx]
            arr.flat[idx] = orig + eps
            lp = float(np.mean((ad.forward(h10, h20, h30) - target) ** 2))
            arr.flat[idx] = orig - eps
            lm = float(np.mean((ad.forward(h10, h20, h30) - target) ** 2))
            arr.flat[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            assert grads[name].flat[idx] == pytest.approx(fd, rel=1e-5, abs=1e-7)


def test_zero_torch_arrow_forward_and_parameter_update_descend() -> None:
    rng = np.random.default_rng(707)
    ad = CalibratedLatentAdapter(dim=32, units=2, block_dim=16, topology="split", seed=2)
    h10 = rng.normal(size=(8, 32)).astype(np.float32)
    h20 = rng.normal(size=(8, 32)).astype(np.float32)
    h30 = rng.normal(size=(8, 32)).astype(np.float32)
    target = (h30 / np.sqrt(np.mean(h30**2, axis=-1, keepdims=True) + 1e-5)) + 0.05 * rng.normal(size=(8, 32))

    table = pa.table(
        {
            "node_id": pa.array([f"pos-{i}" for i in range(8)]),
            "h10": numpy_to_fixed_size_list(h10),
            "h20": numpy_to_fixed_size_list(h20),
            "h30": numpy_to_fixed_size_list(h30),
        }
    )
    out = ad.arrow_forward(table)
    assert out.schema.names == ["node_id", "embedding"]
    assert out["node_id"].to_pylist() == [f"pos-{i}" for i in range(8)]

    c_before = ad.c.copy()
    losses = [
        ad.step_arrow_temporal_loss(
            h10,
            h20,
            h30,
            target,
            sequence_offsets=[0, 4, 8],
            delta_weight=0.1,
            normalize_by_target=True,
            lr=0.002,
        )["loss"]
        for _ in range(12)
    ]
    assert losses[-1] < losses[0]
    assert float(np.linalg.norm(ad.c - c_before)) > 0.0


def test_torch_and_zero_torch_calibrated_adapters_match_numerically() -> None:
    torch = pytest.importorskip("torch")
    from experiments.sedenion_distill.models import DistillationAdapter

    rng = np.random.default_rng(808)
    dim, units, block_dim = 64, 2, 32
    gamma = rng.uniform(0.8, 1.2, size=dim).astype(np.float64)
    h10 = rng.normal(size=(5, dim)).astype(np.float64)
    h20 = rng.normal(size=(5, dim)).astype(np.float64)
    h30 = rng.normal(size=(5, dim)).astype(np.float64)

    for topo_np, topo_pt in [
        ("rank6", "rank6"),
        ("static", "static"),
        ("ordered", "ordered_cal"),
        ("split", "split_cal"),
        ("random_inner", "random_inner"),
        ("random_outer", "random_outer"),
        ("random_both", "random_both"),
    ]:
        np_ad = CalibratedLatentAdapter(
            dim=dim, units=units, block_dim=block_dim, topology=topo_np, seed=5, gamma=gamma
        )
        pt_ad = DistillationAdapter(
            topo_pt,
            dim=dim,
            units=units,
            block_dim=block_dim,
            seed=5,
            gamma=torch.from_numpy(gamma.astype(np.float32)),
        ).eval()
        with torch.no_grad():
            if topo_np == "rank6":
                np_ad.a = pt_ad.a_lin.detach().numpy().astype(np.float64).reshape(units, dim // block_dim, block_dim)
                np_ad.c = pt_ad.c_lin.detach().numpy().astype(np.float64).reshape(units, dim // block_dim, block_dim)
            else:
                pt_ad.angles.copy_(torch.from_numpy(rng.normal(0.0, 0.2, size=pt_ad.angles.shape).astype(np.float32)))
                pt_ad.gains.copy_(torch.from_numpy(rng.normal(0.8, 0.2, size=pt_ad.gains.shape).astype(np.float32)))
                np_ad.a = pt_ad.a.detach().numpy().astype(np.float64)
                np_ad.c = (pt_ad.c.detach().numpy().astype(np.float64)) * 0.012
                np_ad.gains = pt_ad.gains.detach().numpy().astype(np.float64)
                np_ad.angles = (pt_ad.angles.detach().numpy().astype(np.float64)) * 0.20

        def _rms(a: np.ndarray) -> np.ndarray:
            return np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-5)

        out_np = np_ad.forward(h10, h20, h30)
        r30 = _rms(h30)
        with torch.no_grad():
            out_pt, _ = pt_ad(
                torch.from_numpy((h10 / _rms(h10)).astype(np.float32)),
                torch.from_numpy(((h20 - h10) / _rms(h20 - h10)).astype(np.float32)),
                torch.from_numpy((h30 / r30).astype(np.float32)),
                torch.from_numpy(r30.astype(np.float32)),
                torch.from_numpy(h30.astype(np.float32)),
            )
        np.testing.assert_allclose(out_pt.numpy(), out_np, atol=2e-5, rtol=2e-5)


def test_vocabulary_metric_rank_deficient_zero_ridge_and_unnormalized_loss() -> None:
    rng = np.random.default_rng(909)
    # Rank-deficient head: vocab (8) < dim (16), ridge=0.0 must not fail with LinAlgError
    w_s = rng.normal(size=(8, 16))
    w_t = w_s + 0.15 * rng.normal(size=(8, 16))
    vm_head = VocabularyMetric.from_heads(w_s, w_t, ridge=0.0)
    assert vm_head.factor.shape[0] <= 8
    t = rng.normal(size=(5, 16))
    t_star = vm_head.align_targets(t)
    w_sc = w_s - w_s.mean(axis=0, keepdims=True)
    w_tc = w_t - w_t.mean(axis=0, keepdims=True)
    # Normal equations: W_S^T (W_S t* - W_T t) == 0
    normal_resid = (t_star @ w_sc.T - t @ w_tc.T) @ w_sc
    np.testing.assert_allclose(normal_resid, 0.0, atol=1e-10)

    # Also verify from_fisher_matrices with rank-deficient Gram and ridge=0.0
    g_s = (w_sc.T @ w_sc) / 8.0
    g_st = (w_sc.T @ w_tc) / 8.0
    vm_fish = VocabularyMetric.from_fisher_matrices(g_s, g_st, ridge=0.0)
    np.testing.assert_allclose(vm_fish.align_targets(t), t_star, rtol=1e-10, atol=1e-10)

    # Unnormalized loss_and_grad must match exact Theorem 5 row-summed squared norm + finite differences
    u = rng.normal(size=(5, 16))
    parent = rng.normal(size=(5, 16))
    offsets = [0, 3, 5]
    res = vm_head.loss_and_grad(
        u,
        t,
        parent_states=parent,
        sequence_offsets=offsets,
        delta_weight=0.25,
        trust_region_weight=0.30,
        normalize_by_target=False,
    )
    expected_state = float(np.mean(np.sum(((u - t_star) @ vm_head.factor.T) ** 2, axis=1)))
    expected_tr = float(np.mean(np.sum(((u - parent) @ vm_head.factor.T) ** 2, axis=1)))
    assert res.state_loss == pytest.approx(expected_state, rel=1e-12)
    assert res.trust_region_loss == pytest.approx(expected_tr, rel=1e-12)

    eps = 1e-6
    grad_fd = np.zeros_like(u)
    for i in range(u.shape[0]):
        for j in range(u.shape[1]):
            u2 = u.copy()
            u2[i, j] += eps
            lp = vm_head.loss_and_grad(
                u2,
                t,
                parent_states=parent,
                sequence_offsets=offsets,
                delta_weight=0.25,
                trust_region_weight=0.30,
                normalize_by_target=False,
            ).loss
            u2[i, j] -= 2 * eps
            lm = vm_head.loss_and_grad(
                u2,
                t,
                parent_states=parent,
                sequence_offsets=offsets,
                delta_weight=0.25,
                trust_region_weight=0.30,
                normalize_by_target=False,
            ).loss
            grad_fd[i, j] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(res.gradient, grad_fd, rtol=1e-7, atol=1e-8)


def test_step_arrow_temporal_loss_euclidean_trust_region_and_frozen_weight_decay() -> None:
    rng = np.random.default_rng(910)
    ad = CalibratedLatentAdapter(dim=16, units=2, block_dim=8, topology="split", seed=3)
    h10 = rng.normal(size=(6, 16))
    h20 = rng.normal(size=(6, 16))
    h30 = rng.normal(size=(6, 16))
    target = rng.normal(size=(6, 16))

    # Verify trust_region_weight > 0 works with metric=None (pure Arrow Euclidean path) and descends
    info1 = ad.step_arrow_temporal_loss(
        h10,
        h20,
        h30,
        target,
        sequence_offsets=[0, 3, 6],
        delta_weight=0.1,
        trust_region_weight=0.30,
        normalize_by_target=True,
        metric=None,
        lr=0.002,
    )
    info2 = ad.step_arrow_temporal_loss(
        h10,
        h20,
        h30,
        target,
        sequence_offsets=[0, 3, 6],
        delta_weight=0.1,
        trust_region_weight=0.30,
        normalize_by_target=True,
        metric=None,
        lr=0.002,
    )
    assert info1["trust_region_loss"] >= 0.0
    assert info2["loss"] < info1["loss"]

    # Frozen gains[:, 0] when symmetric_gates=False must not decay under weight_decay
    ad_legacy = CalibratedLatentAdapter(
        dim=16, units=2, block_dim=8, topology="split", seed=3, calibrated_split=False, symmetric_gates=False
    )
    assert ad_legacy.dynamic_energy_norm is False
    ad_legacy.step_arrow_temporal_loss(h10, h20, h30, target, sequence_offsets=[0, 3, 6], lr=0.01, weight_decay=0.5)
    np.testing.assert_array_equal(ad_legacy.gains[:, 0], np.ones(2))

    # Rank-6 unused gains & angles must stay strictly untouched under weight_decay
    ad_r6 = CalibratedLatentAdapter(dim=16, units=2, block_dim=8, topology="rank6", seed=3)
    gains_before = ad_r6.gains.copy()
    angles_before = ad_r6.angles.copy()
    ad_r6.step_arrow_temporal_loss(h10, h20, h30, target, sequence_offsets=[0, 3, 6], lr=0.01, weight_decay=0.5)
    np.testing.assert_array_equal(ad_r6.gains, gains_before)
    np.testing.assert_array_equal(ad_r6.angles, angles_before)


def test_latent_distillation_boundary_guards() -> None:
    rng = np.random.default_rng(911)
    w_s = rng.normal(size=(16, 8))
    parent = rng.normal(size=(4, 8))
    adapted = parent + 0.1 * rng.normal(size=(4, 8))

    # certify_logit_margin rejects non-integer / boolean reference_tokens
    with pytest.raises(TypeError, match="integer"):
        certify_logit_margin(parent, adapted, w_s, reference_tokens=np.array([0.0, 1.0, 2.0, 3.0]))
    with pytest.raises(TypeError, match="integer"):
        certify_logit_margin(parent, adapted, w_s, reference_tokens=np.array([True, False, True, False]))

    # apply_margin_trust_region validates eps and metric.dim
    with pytest.raises(ValueError, match="eps"):
        apply_margin_trust_region(parent, adapted, max_logit_range=0.1, student_head=w_s, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        apply_margin_trust_region(parent, adapted, max_logit_range=0.1, student_head=w_s, eps=float("nan"))
    vm_wrong = VocabularyMetric.from_heads(rng.normal(size=(16, 4)))
    with pytest.raises(ValueError, match="metric.dim"):
        apply_margin_trust_region(parent, adapted, max_logit_range=0.1, metric=vm_wrong)

    # CalibratedLatentAdapter validates rms_eps and grad_pred shape
    with pytest.raises(ValueError, match="rms_eps"):
        CalibratedLatentAdapter(dim=16, units=2, block_dim=8, rms_eps=0.0)
    with pytest.raises(ValueError, match="rms_eps"):
        CalibratedLatentAdapter(dim=16, units=2, block_dim=8, rms_eps=float("inf"))

    ad = CalibratedLatentAdapter(dim=16, units=2, block_dim=8, topology="split", seed=0)
    h = rng.normal(size=(3, 16))
    _, cache = ad.forward_with_cache(h, h, h)
    with pytest.raises(ValueError, match="grad_predicted shape"):
        ad.backward(np.zeros((2, 16)), cache)

    # arrow_forward enforces INV-005 / INV-013 strict node_id hygiene and float32 finiteness
    fsl = numpy_to_fixed_size_list(h.astype(np.float32))
    for bad_ids, pattern in [
        (pa.array(["a", None, "c"]), "null"),
        (pa.array(["a", "", "c"]), "empty"),
        (pa.array(["a", "a", "c"]), "unique"),
        (pa.array([1, 2, 3]), "string"),
    ]:
        bad_tbl = pa.table({"node_id": bad_ids, "h10": fsl, "h20": fsl, "h30": fsl})
        with pytest.raises((TypeError, ValueError), match=pattern):
            ad.arrow_forward(bad_tbl)

    ad_overflow = CalibratedLatentAdapter(
        dim=16, units=2, block_dim=8, topology="static", gamma=np.full(16, 1e39, dtype=np.float64)
    )
    ok_tbl = pa.table({"node_id": pa.array(["p0", "p1", "p2"]), "h10": fsl, "h20": fsl, "h30": fsl})
    with pytest.raises(ValueError, match="float32"):
        ad_overflow.arrow_forward(ok_tbl)
