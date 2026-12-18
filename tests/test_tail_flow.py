"""Mathematical & functional verification tests for TailFlow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from event_jepa_cube.tail_flow import (  # noqa: E402
    GPDMarginalPIT,
    TailFlow,
    TailFlowConfig,
    _ActNorm,
    _LULinear,
    _RQSCouplingLayer,
    _StudentTMixtureBase,
)
from examples.platonic_hospital_jepa import roc_auc  # noqa: E402


def _crps_from_samples(samples: np.ndarray, target: np.ndarray) -> float:
    """Empirical Continuous Ranked Probability Score: E|X-y| - 0.5 E|X-X'|."""
    # samples: (S, N) or (S, ...)
    s_flat = samples.reshape(samples.shape[0], -1)
    y_flat = target.reshape(-1)
    term1 = np.mean(np.abs(s_flat - y_flat[None, :]), axis=0)
    # exact O(S log S) identity for 0.5 E|X-X'|: sorted differences
    s_sorted = np.sort(s_flat, axis=0)
    s_cnt = s_sorted.shape[0]
    weights = (2 * np.arange(s_cnt) - s_cnt + 1).astype(np.float64)[:, None]
    gini = np.sum(weights * s_sorted, axis=0) / float(s_cnt * s_cnt)
    return float(np.mean(term1 - gini))


def test_gpd_marginal_pit_normalization_invertibility_and_jacobian() -> None:
    rng = np.random.default_rng(123)
    # Mix heavy-tailed Pareto and skewed Student-t columns
    x0 = (rng.pareto(2.5, size=2000) - 0.5) * rng.choice([-1.0, 1.0], size=2000, p=[0.2, 0.8])
    x1 = rng.standard_t(df=3.5, size=2000) * 2.0 + 3.0
    x = np.column_stack((x0, x1))

    pit = GPDMarginalPIT(mode="gpd_pit", pit_df=8.0, tail_quantile=0.05).fit(x)

    # 1. Numerical quadrature integral int f_d(x) dx == 1.0
    for d in range(2):
        lo = float(np.min(x[:, d])) - 80.0
        hi = float(np.max(x[:, d])) + 80.0
        # Fine grid near body + dense exponential tails
        grid_core = np.linspace(np.quantile(x[:, d], 0.01) - 5.0, np.quantile(x[:, d], 0.99) + 5.0, 20000)
        grid_lo = -np.geomspace(1e-3, abs(lo) + 100.0, 2000)[::-1] + grid_core[0]
        grid_hi = np.geomspace(1e-3, abs(hi) + 100.0, 2000) + grid_core[-1]
        grid = np.unique(np.concatenate((grid_lo, grid_core, grid_hi)))
        probe = np.column_stack([grid if j == d else np.zeros_like(grid) for j in range(2)])
        dens = np.exp(pit.marginal_log_prob_np(probe)[:, d])
        integral = float(np.trapezoid(dens, grid))
        assert abs(integral - 1.0) < 2e-3

    # 2. Exact round-trip invertibility including extreme tail outliers
    extremes = np.array([[-45.0, -30.0], [0.2, 3.1], [25.0, 42.0], [120.0, -90.0]])
    test_pts = np.vstack((x[:100], extremes))
    z, ld_fwd = pit.forward_np(test_pts)
    x_rec, ld_inv = pit.inverse_np(z)
    assert np.all(np.isfinite(z))
    assert np.all(np.isfinite(ld_fwd))
    assert np.allclose(x_rec, test_pts, atol=1e-5, rtol=1e-5)
    assert np.allclose(ld_fwd + ld_inv, 0.0, atol=1e-5)

    # 3. Finite-difference Jacobian matches analytic log_det_per_dim
    eps = 1e-5
    probe = x[:25].copy()
    _, ld_analytic = pit.forward_np(probe)
    for d in range(2):
        p_plus = probe.copy()
        p_minus = probe.copy()
        p_plus[:, d] += eps
        p_minus[:, d] -= eps
        z_plus, _ = pit.forward_np(p_plus)
        z_minus, _ = pit.forward_np(p_minus)
        fd_deriv = (z_plus[:, d] - z_minus[:, d]) / (2.0 * eps)
        assert np.allclose(np.log(np.abs(fd_deriv)), ld_analytic[:, d], atol=1e-3)

    # 4. Constant (zero-std) column plus test jump stays finite and invertible
    x_const = np.column_stack((np.zeros(64), rng.normal(0.0, 1.0, size=64)))
    pit_c = GPDMarginalPIT(mode="gpd_pit", pit_df=8.0).fit(x_const)
    z_c, ld_c = pit_c.forward_np(np.array([[1.0, 0.5], [1e4, -3.0]]))
    assert np.all(np.isfinite(z_c))
    assert np.all(np.isfinite(ld_c))


def test_rqs_actnorm_lu_and_flow_exact_invertibility_and_jacobian() -> None:
    torch.manual_seed(9)
    dim = 5
    act = _ActNorm(dim).double()
    lin = _LULinear(dim, seed=11).double()
    cpl = _RQSCouplingLayer(dim, hidden_dim=32, num_bins=8, tail_bound=5.0, context_dim=4).double()
    # Initialize RQS weights to non-zero so spline bends strictly away from identity
    with torch.no_grad():
        for p in cpl.parameters():
            p.add_(0.15 * torch.randn_like(p))

    x = torch.cat((torch.randn(16, dim, dtype=torch.float64), torch.full((2, dim), 7.5, dtype=torch.float64)), dim=0)
    ctx = torch.randn(x.shape[0], 4, dtype=torch.float64)

    # Trigger ActNorm init
    act.train()
    _ = act(x)
    act.eval()
    cpl.eval()

    # Check individual layer round-trip and autograd Jacobian
    for name, fn, inv_fn in [
        ("ActNorm", lambda v: act(v), lambda v: act.inverse(v)),
        ("LULinear", lambda v: lin(v), lambda v: lin.inverse(v)),
        ("RQS", lambda v: cpl(v, context=ctx[: v.shape[0]]), lambda v: cpl.inverse(v, context=ctx[: v.shape[0]])),
    ]:
        y, ld_f = fn(x)
        x_rec, ld_i = inv_fn(y)
        assert torch.allclose(x_rec, x, atol=1e-6, rtol=1e-5), f"{name} invertibility drift"
        assert torch.allclose(ld_f + ld_i, torch.zeros_like(ld_f), atol=1e-6), f"{name} logdet mismatch"

        # Autograd Jacobian determinant check on batch subset
        x_sub = x[:4].clone().requires_grad_(True)
        for i in range(4):
            xi = x_sub[i : i + 1]
            jac = torch.autograd.functional.jacobian(
                lambda v, _fn=fn: _fn(v.unsqueeze(0))[0].squeeze(0),
                xi.squeeze(0),
            )
            sign, abs_logdet = torch.linalg.slogdet(jac)
            assert sign.item() != 0.0
            _, ld_row = fn(xi)
            assert torch.allclose(abs_logdet, ld_row.squeeze(0), atol=1e-5), f"{name} autograd jac mismatch"


def test_student_t_mixture_importance_sampling_normalization() -> None:
    torch.manual_seed(21)
    cfg_unsup = TailFlowConfig(
        in_dim=4,
        num_classes=0,
        num_components=3,
        num_blocks=3,
        hidden_dim=32,
        marginal_mode="gpd_pit",
        max_epochs=15,
        seed=21,
    )
    rng = np.random.default_rng(21)
    x_train = rng.standard_t(df=4.0, size=(300, 4))
    flow = TailFlow(cfg_unsup).fit(x_train)

    # Proposal q: isotropic Student-t with df=3.0 (heavier than model's df=8 so IS variance is finite)
    q_base = _StudentTMixtureBase(dim=4, num_classes=0, num_components=1, base_mode="student_t", init_df=3.0)
    with torch.no_grad():
        q_base.means.zero_()
        q_base.raw_diag.fill_(np.log(np.exp(0.65) - 1.0))  # wider scale ~ 1.5
        q_base.raw_tril.zero_()
        q_base.raw_df.fill_(np.log(np.exp(3.0 - 2.05) - 1.0))

    n_is = 25000
    x_prop = q_base.sample(1, n_is, torch.device("cpu"), torch.float32).squeeze(0)
    log_q = q_base.log_prob(x_prop).detach().numpy()
    log_p = flow.log_prob(x_prop.numpy())
    weights = np.exp(np.clip(log_p - log_q, -50.0, 20.0))
    z_hat = float(np.mean(weights))
    z_se = float(np.std(weights) / np.sqrt(n_is))
    assert 0.85 <= z_hat <= 1.15, f"Importance sampling Z={z_hat:.4f} +/- {z_se:.4f}"


def test_tail_flow_unified_four_pillars_and_roundtrip_save(tmp_path: Path) -> None:
    rng = np.random.default_rng(31415)

    # Pillar 1 + 2 + 4: Non-linear XOR/crescent Student-t mixture classification + OOD AD
    n_tr = 900
    n_te = 400
    d = 4

    def gen_xor_t(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, 2, size=n)
        quad = rng.choice([-1.0, 1.0], size=n)
        mu0 = quad * 1.6
        mu1 = np.where(y == 1, -quad, quad) * 1.6
        noise = rng.standard_t(df=4.0, size=(n, d)) * 0.45
        noise[:, 0] += mu0
        noise[:, 1] += mu1
        noise[:, 2] += 0.5 * mu0 * mu1
        return noise, y

    x_tr, y_tr = gen_xor_t(n_tr)
    x_te, y_te = gen_xor_t(n_te)
    # Anomalies: broken correlation + extreme heavy-tail bursts
    x_anom = np.column_stack(
        (
            rng.normal(0.0, 0.3, size=100),
            rng.normal(0.0, 0.3, size=100),
            rng.uniform(4.0, 7.0, size=100) * rng.choice([-1.0, 1.0], size=100),
            rng.standard_t(df=2.5, size=100) * 3.5,
        )
    )

    cfg_cls = TailFlowConfig(
        in_dim=d,
        num_classes=2,
        components_per_class=2,
        num_blocks=4,
        hidden_dim=64,
        num_bins=8,
        max_epochs=45,
        batch_size=128,
        lr=3e-3,
        seed=314,
    )
    model = TailFlow(cfg_cls).fit(x_tr, y_tr)
    model.fit_evt(x_tr[:150])
    assert model.evt_detector is not None
    assert model.evt_detector.exclude_anomalies is False
    out = model.predict_all(np.vstack((x_te, x_anom)))
    assert out.class_probs is not None
    assert out.evt_p_value is not None
    assert out.evt_surprise_bits is not None

    probs_te = out.class_probs[:n_te, 1].numpy()
    cls_auc = roc_auc(y_te.astype(np.float64), probs_te)
    assert cls_auc > 0.90, f"Expected non-linear classification AUC > 0.90, got {cls_auc:.4f}"
    assert np.all(np.isfinite(out.log_prob.numpy()))

    ad_y = np.concatenate((np.zeros(n_te), np.ones(len(x_anom))))
    ad_auc = roc_auc(ad_y, out.anomaly_score.numpy())
    assert ad_auc > 0.90, f"Expected correlation/tail AD AUC > 0.90, got {ad_auc:.4f}"
    assert out.latent_anomaly_score is not None
    assert np.all(np.isfinite(out.latent_anomaly_score.numpy()))
    assert roc_auc(ad_y, out.latent_anomaly_score.numpy()) > 0.90
    all_ad_pts = np.vstack((x_te, x_anom))
    assert np.allclose(model.score_anomalies(all_ad_pts, mode="latent"), out.latent_anomaly_score.numpy(), atol=1e-5)
    assert np.allclose(model.score_anomalies(all_ad_pts, mode="nll"), -out.log_prob.numpy(), atol=1e-5)

    # Save / Load round-trip
    ckpt = tmp_path / "tailflow.pt"
    model.save(ckpt)
    loaded = TailFlow.load(ckpt)
    out2 = loaded.predict_all(x_te[:20])
    assert np.allclose(out.log_prob[:20].numpy(), out2.log_prob.numpy(), atol=1e-4)

    # Pillar 3: Multivariate seasonal + AR(1) Student-t forecasting
    t_idx = np.arange(800, dtype=np.float64)
    s0 = np.sin(2.0 * np.pi * t_idx / 24.0) + 0.002 * t_idx
    s1 = np.cos(2.0 * np.pi * t_idx / 24.0) + 0.5 * s0
    series = np.column_stack((s0, s1)) + 0.15 * rng.standard_t(df=4.0, size=(800, 2))

    cfg_ts = TailFlowConfig(
        in_dim=2,
        num_classes=0,
        num_components=2,
        num_blocks=3,
        hidden_dim=48,
        lookback=48,
        horizon=6,
        ma_kernel=13,
        max_epochs=35,
        batch_size=128,
        lr=4e-3,
        seed=7,
    )
    ts_model = TailFlow(cfg_ts).fit(series[:600])
    xh_te, xf_te = TailFlow.build_temporal_windows(series[550:], lookback=48, horizon=6)
    out_ts = ts_model.predict_all(xf_te, x_hist=xh_te, num_samples=64)
    assert out_ts.forecast_q10 is not None
    assert out_ts.forecast_q50 is not None
    assert out_ts.forecast_q90 is not None
    q10 = out_ts.forecast_q10.numpy()
    q50 = out_ts.forecast_q50.numpy()
    q90 = out_ts.forecast_q90.numpy()
    assert np.all(q10 <= q50 + 1e-4)
    assert np.all(q50 <= q90 + 1e-4)
    mae = float(np.mean(np.abs(out_ts.forecast_mean.numpy() - xf_te)))
    assert mae < 0.45, f"Forecast MAE unexpectedly high: {mae:.4f}"
    # Verify sequence anomaly scoring causally (default exclude_anomalies=False & HYP-012 burst-SPOT kwargs)
    seq_res = ts_model.score_sequence_anomalies(series[600:], history_seed=series[500:600])
    seq_noex = ts_model.score_sequence_anomalies(
        series[600:],
        history_seed=series[500:600],
        exclude_anomalies=False,
    )
    assert seq_res["evt_bits"].shape == (200,)
    assert np.all(np.isfinite(seq_res["raw_nll"]))
    assert np.array_equal(seq_res["evt_p_value"], seq_noex["evt_p_value"])
    assert np.array_equal(seq_res["evt_bits"], seq_noex["evt_bits"])
    seq_burst = ts_model.score_sequence_anomalies(
        series[600:],
        history_seed=series[500:600],
        exclude_anomalies=True,
        exclude_alpha=0.02,
        min_consecutive_to_exclude=3,
        winsorize_alpha=0.01,
        max_consecutive_exclusions=200,
    )
    assert seq_burst["evt_bits"].shape == (200,)
    assert np.all(np.isfinite(seq_burst["evt_p_value"]))

    # Conditional temporal importance sampling normalization: int p(x_t | X_{<t}) dx_t == 1.0
    n_tis = 15000
    xh_cond = np.broadcast_to(xh_te[:1], (n_tis, 48, 2)).copy()
    assert ts_model.locator is not None
    with torch.no_grad():
        mu0_c = ts_model.locator(torch.as_tensor(xh_te[:1], dtype=torch.float32))[:, 0, :]
    q_ts = _StudentTMixtureBase(dim=2, num_classes=0, num_components=1, base_mode="student_t", init_df=3.0)
    with torch.no_grad():
        q_ts.means.copy_(mu0_c)
        q_ts.raw_diag.fill_(np.log(np.exp(0.8) - 1.0))
        q_ts.raw_tril.zero_()
        q_ts.raw_df.fill_(np.log(np.exp(3.0 - 2.05) - 1.0))
    x_t_prop = q_ts.sample(1, n_tis, torch.device("cpu"), torch.float32).squeeze(0)
    log_qt = q_ts.log_prob(x_t_prop).detach().numpy()
    # Evaluate horizon=0 step density p(x_t | X_{<t}) via (N, 2) target + (N, L, 2) history
    log_pt = ts_model.log_prob(x_t_prop.numpy(), x_hist=xh_cond)
    w_ts = np.exp(np.clip(log_pt - log_qt, -50.0, 20.0))
    z_ts_hat = float(np.mean(w_ts))
    assert 0.85 <= z_ts_hat <= 1.15, f"Temporal conditional IS Z={z_ts_hat:.4f}"


def test_theorem2_asymptotic_tail_index_preservation() -> None:
    """Empirical check of Theorem 2: GPDMarginalPIT + linear-tail RQS + Student-t preserves polynomial tails."""
    rng = np.random.default_rng(123)
    d = 4
    # Student-t(df=2.0) has regularly varying tail index alpha=2.0 (GPD shape xi = 0.5)
    mix = np.array(
        [
            [1.0, 0.35, 0.0, 0.0],
            [0.35, 1.0, 0.25, 0.0],
            [0.0, 0.25, 1.0, 0.2],
            [0.0, 0.0, 0.2, 1.0],
        ],
        dtype=np.float64,
    )
    x_tr = np.clip(rng.standard_t(df=2.0, size=(1200, d)) @ mix.T, -500.0, 500.0)
    x_te = np.clip(rng.standard_t(df=2.0, size=(1000, d)) @ mix.T, -500.0, 500.0)

    tf_heavy = TailFlow(
        TailFlowConfig(
            in_dim=d,
            num_classes=0,
            num_components=1,
            num_blocks=3,
            hidden_dim=48,
            marginal_mode="gpd_pit",
            base_mode="student_t",
            tail_bound=5.0,
            pit_df=8.0,
            max_epochs=25,
            batch_size=256,
            lr=3e-3,
            seed=42,
        )
    ).fit(x_tr)
    tf_gauss = TailFlow(
        TailFlowConfig(
            in_dim=d,
            num_classes=0,
            num_components=1,
            num_blocks=3,
            hidden_dim=48,
            marginal_mode="standard",
            base_mode="gaussian",
            tail_bound=5.0,
            max_epochs=25,
            batch_size=256,
            lr=3e-3,
            seed=42,
        )
    ).fit(x_tr)

    lp_heavy = tf_heavy.log_prob(x_te)
    lp_gauss = tf_gauss.log_prob(x_te)
    norms = np.linalg.norm(x_te, axis=1)
    ext_mask = norms >= np.quantile(norms, 0.98)
    assert float(np.mean(lp_heavy[ext_mask]) - np.mean(lp_gauss[ext_mask])) > 1.5

    # Extreme ray x_0 in [100, 10000]: verify exact Theorem 2 polynomial ray slope vs Gaussian quadratic collapse
    p0 = tf_heavy.pit._params[0]
    xi_u0 = max(float(p0["xi_u"]), 1e-4)
    nu_min = float(2.05 + np.log1p(np.exp(tf_heavy.base.raw_df.detach().numpy().min())))
    pred_slope = -(1.0 + (nu_min + d - 1.0) / (tf_heavy.config.pit_df * xi_u0))

    ray = np.zeros((10, d), dtype=np.float64)
    ray_x = np.geomspace(100.0, 10000.0, 10)
    ray[:, 0] = ray_x
    lp_ray_heavy = tf_heavy.log_prob(ray)
    lp_ray_gauss = tf_gauss.log_prob(ray)
    slope_heavy = float(np.polyfit(np.log(ray_x), lp_ray_heavy, 1)[0])
    assert abs(slope_heavy - pred_slope) < 0.6, (
        f"Expected Theorem 2 polynomial slope ~ {pred_slope:.3f}, got {slope_heavy:.3f}"
    )
    assert float(lp_ray_heavy[-1] - lp_ray_gauss[-1]) > 100.0


def test_tailflow_evt_defaults_avoid_finite_window_ratchet() -> None:
    """TD-012 regression: TailFlow EVT methods default to exclude_anomalies=False and stay calibrated."""
    import inspect

    assert inspect.signature(TailFlow.fit_evt).parameters["exclude_anomalies"].default is False
    assert inspect.signature(TailFlow.score_sequence_anomalies).parameters["exclude_anomalies"].default is False

    rng = np.random.default_rng(2026)
    x_train = rng.standard_normal((400, 2))
    x_stream = rng.standard_normal((2500, 2))

    model = TailFlow(
        TailFlowConfig(
            in_dim=2,
            num_classes=0,
            num_components=1,
            num_blocks=2,
            hidden_dim=16,
            num_bins=6,
            max_epochs=10,
            batch_size=128,
            lr=3e-3,
            seed=19,
        )
    ).fit(x_train)

    model.fit_evt(x_train[:200], window_size=200, refit_stride=32)
    assert model.evt_detector is not None
    assert model.evt_detector.exclude_anomalies is False

    default_out = model.score_sequence_anomalies(
        x_stream,
        history_seed=x_train[:200],
        window_size=200,
        refit_stride=32,
        alarm_alpha=0.05,
    )
    explicit_noex = model.score_sequence_anomalies(
        x_stream,
        history_seed=x_train[:200],
        window_size=200,
        refit_stride=32,
        alarm_alpha=0.05,
        exclude_anomalies=False,
    )
    legacy_hard = model.score_sequence_anomalies(
        x_stream,
        history_seed=x_train[:200],
        window_size=200,
        refit_stride=32,
        alarm_alpha=0.05,
        exclude_anomalies=True,
        min_consecutive_to_exclude=1,
    )

    assert np.array_equal(default_out["evt_p_value"], explicit_noex["evt_p_value"])
    default_flag_rate = float(np.mean(default_out["evt_p_value"] < 0.05))
    legacy_flag_rate = float(np.mean(legacy_hard["evt_p_value"] < 0.05))
    assert default_flag_rate < 0.12, f"Default EVT alarm rate drifted: {default_flag_rate:.3f}"
    assert legacy_flag_rate > 0.30, f"Expected legacy hard-SPOT ratchet > 0.30, got {legacy_flag_rate:.3f}"
