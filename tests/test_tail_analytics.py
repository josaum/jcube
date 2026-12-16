"""Unit tests for event_jepa_cube.tail_analytics (Taleb SCFT, EVT, and POT-JEPA)."""

from __future__ import annotations

import importlib.util
import math
import os

import numpy as np
import pyarrow as pa
import pytest

from event_jepa_cube import (
    EVTEnsembleResult,
    MultiChannelEVTDetector,
    StreamingEVTAlert,
    StreamingEVTDetector,
    compute_surprise_trajectory,
    dual_log_transform,
    evt_calibrate_scores,
    fit_conditional_gpd_head,
    fit_evt_ensemble,
    fit_gpd_mle,
    inverse_dual_log_transform,
    max_to_sum_ratios,
    multivariate_angular_archetypes,
    residualize_against_covariate,
    rolling_evt_calibrate_native,
    rolling_evt_calibrate_scores,
    spherical_knn_anomaly_scores,
    tail_profile,
    taleb_kappa,
    upper_tail_dependence_matrix,
)


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with average-rank tie handling."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[i:j] = 0.5 * ((i + 1) + j)
        i = j
    pos_rank_sum = float(ranks[sorted_y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def test_pareto_vs_gaussian_taleb_diagnostics_and_arrow_input() -> None:
    rng = np.random.default_rng(42)
    n = 15_000
    pareto_15 = (1.0 - rng.random(n)) ** (-1.0 / 1.5)
    pareto_30 = (1.0 - rng.random(n)) ** (-1.0 / 3.0)
    gauss = np.abs(rng.normal(loc=10.0, scale=1.0, size=n))

    p_arrow = pa.array(pareto_15, type=pa.float64())
    prof_15 = tail_profile(p_arrow, seed=42)
    prof_30 = tail_profile(pareto_30, seed=42)
    prof_g = tail_profile(gauss, seed=42)

    assert prof_15.regime == "extremistan_infinite_variance"
    assert prof_g.regime == "mediocristan_thin_tail"
    assert prof_15.kappa_100 > 0.35
    assert prof_g.kappa_100 < 0.12
    assert prof_15.kappa_100 > prof_30.kappa_100 > prof_g.kappa_100
    assert prof_15.equivalent_gaussian_n30 > prof_30.equivalent_gaussian_n30 > prof_g.equivalent_gaussian_n30

    h95_15 = next(h for h in prof_15.hill_estimates if abs(h.quantile - 0.95) < 1e-6)
    h95_30 = next(h for h in prof_30.hill_estimates if abs(h.quantile - 0.95) < 1e-6)
    assert abs(h95_15.alpha - 1.5) < 0.20
    assert abs(h95_30.alpha - 3.0) < 0.35

    r_15 = max_to_sum_ratios(p_arrow)
    r_g = max_to_sum_ratios(gauss)
    assert r_15[2] > r_g[2]
    assert r_15[4] > r_g[4]
    assert taleb_kappa(np.sort(pareto_15), n=100, seed=42) == pytest.approx(prof_15.kappa_100)


def test_fit_gpd_mle_and_dual_log_transform() -> None:
    rng = np.random.default_rng(7)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=4000)
    xi_true, sigma_true = 0.5, 2.0
    y_gpd = (sigma_true / xi_true) * (np.power(1.0 - u, -xi_true) - 1.0)
    fit = fit_gpd_mle(y_gpd, threshold=10.0)
    assert abs(fit.xi - xi_true) < 0.08
    assert abs(fit.sigma - sigma_true) < 0.20
    assert fit.shadow_mean_excess == pytest.approx(10.0 + fit.sigma / (1.0 - fit.xi))

    y_exp = rng.exponential(scale=3.0, size=4000)
    fit_exp = fit_gpd_mle(y_exp, threshold=0.0)
    assert abs(fit_exp.xi) < 0.08
    assert abs(fit_exp.sigma - 3.0) < 0.25

    x_bounded = np.array([0.0, 2.5, 10.0, 29.9])
    z = dual_log_transform(x_bounded, lower=0.0, upper=30.0)
    x_back = inverse_dual_log_transform(z, lower=0.0, upper=30.0)
    np.testing.assert_allclose(x_back, x_bounded, atol=1e-6)


def test_upper_tail_dependence_and_angular_archetypes() -> None:
    rng = np.random.default_rng(11)
    n = 4000
    # Independent columns -> low tail dependence
    indep = rng.normal(size=(n, 3))
    dep_ind = upper_tail_dependence_matrix(indep, ["a", "b", "c"], quantile=0.95)
    assert dep_ind.upper_tail_dependence[0, 1] < 0.12

    # Shared Pareto shock -> strong upper-tail dependence
    shock = (1.0 - rng.random(n)) ** (-1.0 / 1.5)
    coupled = np.column_stack(
        [
            shock + rng.normal(0, 0.1, size=n),
            shock + rng.normal(0, 0.1, size=n),
            rng.normal(size=n),
        ]
    )
    dep_cpl = upper_tail_dependence_matrix(coupled, ["s1", "s2", "noise"], quantile=0.95)
    assert dep_cpl.upper_tail_dependence[0, 1] > 0.75
    assert dep_cpl.upper_tail_dependence[0, 2] < 0.15

    # Three planted extreme angular rays in 3D positive orthant
    base = rng.uniform(0.1, 1.0, size=(3000, 3))
    ext_1 = np.column_stack([rng.uniform(40, 80, 100), np.ones(100), np.ones(100)])
    ext_2 = np.column_stack([np.ones(100), rng.uniform(40, 80, 100), np.ones(100)])
    ext_3 = np.column_stack([np.ones(100), np.ones(100), rng.uniform(40, 80, 100)])
    all_x = np.vstack([base, ext_1, ext_2, ext_3])
    arch = multivariate_angular_archetypes(all_x, ["los", "mat", "med"], quantile=0.92, n_archetypes=3, seed=42)
    dominant = {a.dominant_feature for a in arch.archetypes}
    assert dominant == {"los", "mat", "med"}
    assert arch.extreme_count >= 250


def test_evt_calibration_surprise_trajectory_and_spherical_knn() -> None:
    rng = np.random.default_rng(19)
    train_s = (1.0 - rng.random(3000)) ** (-1.0 / 2.0)
    test_s = (1.0 - rng.random(3000)) ** (-1.0 / 2.0)
    evt = evt_calibrate_scores(train_s, test_s, threshold_quantile=0.95)
    assert evt.alarm_thresholds["p_0.001"] > evt.alarm_thresholds["p_0.01"] > evt.alarm_thresholds["p_0.05"]
    frac_01 = float(np.mean(evt.exceedance_probs < 0.01))
    assert 0.004 < frac_01 < 0.02

    # Surprise trajectory detects injected novel token at step 3
    torch = pytest.importorskip("torch")
    from event_jepa_cube import HyperPlatonicEncoder

    torch.manual_seed(42)
    enc = HyperPlatonicEncoder(
        text_dim=8,
        embed_dim=6,
        key_dim=6,
        val_dim=6,
        num_probes=2,
        lora_rank=2,
        hidden_dim=16,
        latent_dim=4,
    )
    cards = torch.eye(8)[:6]
    # Make token 5 orthogonal to token 0
    cards[0] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cards[5] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    schema = enc.compile_schema(cards, torch.ones(6))
    toks = torch.tensor([[0, 0, 0, 5, 0], [0, 0, 0, 0, 0]], dtype=torch.long)
    dts = torch.ones(2, 5, dtype=torch.float32) * 0.2
    dts[:, 0] = 0.0
    max_s, mean_s, spike = compute_surprise_trajectory(enc, schema, toks, dts, pad_id=6)
    assert int(spike[0].item()) == 3
    assert float(max_s[0].item()) > float(max_s[1].item())
    assert float(mean_s[0].item()) > 0.0

    # Spherical kNN flags distant direction
    tr_z = np.vstack([np.tile([1.0, 0.0, 0.0], (50, 1)), np.tile([0.0, 1.0, 0.0], (50, 1))])
    te_z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    _, te_knn = spherical_knn_anomaly_scores(tr_z, te_z, k=5)
    assert te_knn[1] > 0.9 and te_knn[0] < 0.05


def test_conditional_gpd_head_learns_tail_risk() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(23)
    n = 1200
    x = rng.normal(size=(n, 4))
    risk = x[:, 0] > 0.3
    y = np.where(
        risk,
        5.0 + 4.0 * ((1.0 - rng.random(n) * 0.99) ** (-0.5) - 1.0),
        1.0 + rng.exponential(1.0, size=n),
    )
    head = fit_conditional_gpd_head(x[:800], y[:800], threshold_quantile=0.85, epochs=100, seed=42)
    preds = head.predict(x[800:])
    auc = _roc_auc((y[800:] > head.threshold).astype(np.int64), preds["exceed_prob"])
    assert auc > 0.85
    assert np.all(np.isfinite(preds["conditional_shadow_mean"]))
    assert np.all(preds["q99"] >= preds["q90"]) and np.all(preds["q90"] >= preds["q50"])


def test_conditional_gpd_head_high_dim_shrinkage_prevents_nll_overfit() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(101)
    n_train, n_test, d = 600, 600, 64
    x = rng.normal(size=(n_train + n_test, d))
    sig_latent = 3.0 * x[:, 0]
    p_exc = 1.0 / (1.0 + np.exp(-sig_latent + 2.5))
    is_exc = rng.random(n_train + n_test) < p_exc
    # Heteroscedastic GPD exceedances correlated with x[:, 1]
    scale_true = np.where(x[:, 1] > 0.0, 6.0, 2.0)
    gpd_draw = (scale_true / 0.35) * ((1.0 - rng.random(n_train + n_test) * 0.99) ** (-0.35) - 1.0)
    y = np.where(is_exc, 20.0 + gpd_draw, 1.0 + rng.uniform(0.0, 8.0, size=n_train + n_test))

    x_tr, y_tr = x[:n_train], y[:n_train]
    x_te, y_te = x[n_train:], y[n_train:]

    head = fit_conditional_gpd_head(x_tr, y_tr, threshold_quantile=0.90, epochs=120, seed=42)
    preds = head.predict(x_te)
    u = head.threshold
    auc = _roc_auc((y_te > u).astype(np.int64), preds["exceed_prob"])
    assert auc > 0.78

    marg = fit_gpd_mle(y_tr[y_tr > u] - u, threshold=u, tail_fraction=float(np.mean(y_tr > u)))
    te_mask = y_te > u
    assert np.any(te_mask)
    exc = y_te[te_mask] - u
    cond_nll = float(
        np.mean(
            np.log(preds["sigma"][te_mask])
            + (1.0 + 1.0 / preds["xi"][te_mask]) * np.log1p(preds["xi"][te_mask] * exc / preds["sigma"][te_mask])
        )
    )
    marg_nll = float(np.mean(math.log(marg.sigma) + (1.0 + 1.0 / marg.xi) * np.log1p(marg.xi * exc / marg.sigma)))
    # Empirical-Bayes shrinkage prevents overfitting GPD NLL in d=64
    assert cond_nll <= marg_nll + 0.05


def test_evt_ensemble_routes_away_from_noise_and_anti_correlated_channels() -> None:
    rng = np.random.default_rng(77)
    n = 1500
    base_y = np.exp(rng.normal(size=2 * n))
    y_ext = base_y > np.quantile(base_y[:n], 0.95)

    inf = np.where(y_ext, 10.0 + rng.exponential(3.0, size=2 * n), rng.exponential(1.0, size=2 * n))
    noise = rng.uniform(0.0, 1.0, size=2 * n)
    anti = -inf

    res = fit_evt_ensemble(
        {"informative": inf[:n], "noise": noise[:n], "anti": anti[:n]},
        {"informative": inf[n:], "noise": noise[n:], "anti": anti[n:]},
        y_ext[:n].astype(np.float64),
        threshold_quantile=0.95,
    )
    assert isinstance(res, EVTEnsembleResult)
    assert res.weights["informative"] > 0.90
    assert res.weights["noise"] < 0.05
    assert res.weights["anti"] < 0.05
    flagged = res.evt.exceedance_probs <= 0.05
    assert np.any(flagged)
    lift = float(np.mean(y_ext[n:][flagged])) / max(float(np.mean(y_ext[n:])), 1e-9)
    assert lift > 5.0


def test_lgbm_tail_and_binary_baseline_helpers() -> None:
    if importlib.util.find_spec("lightgbm") is None:
        pytest.skip("lightgbm not installed")
    pytest.importorskip("torch")
    from examples.hospital_fat_tail_audit import _score_lgbm_binary_auc, _score_lgbm_tail_baseline

    rng = np.random.default_rng(123)
    n, d = 500, 12
    x = rng.normal(size=(n, d))
    sig = 2.5 * x[:, 0] - 1.5 * x[:, 1]
    y_bin = (1.0 / (1.0 + np.exp(-sig)) > rng.random(n)).astype(np.int64)
    y_cont = np.where(sig > 1.2, 18.0 + rng.pareto(2.0, size=n) * 6.0, 2.0 + rng.uniform(0.0, 6.0, size=n))

    lgbm_bin = _score_lgbm_binary_auc(x[:300], y_bin[:300], x[300:], y_bin[300:], seed=42)
    assert lgbm_bin is not None
    auc_bin, auc_ci = lgbm_bin
    assert auc_bin > 0.78
    assert 0.0 <= auc_ci[0] <= auc_ci[1] <= 1.0

    tail_res = _score_lgbm_tail_baseline(x[:300], y_cont[:300], x[300:], y_cont[300:], seed=42)
    assert tail_res is not None
    assert tail_res["gpd_nll"] is None
    assert float(tail_res["exceed_p90_auc"]) > 0.78
    assert float(tail_res["top5pct_lift"]) > 1.5


def test_rolling_evt_calibrate_scores_adapts_to_drift_without_lookahead() -> None:
    rng = np.random.default_rng(2026)
    warmup = rng.normal(0.0, 1.0, size=400)
    n_stream = 1200
    drift = np.linspace(0.0, 4.0, n_stream)
    is_spike = rng.random(n_stream) < 0.02
    stream = drift + rng.normal(0.0, 1.0, size=n_stream) + np.where(is_spike, 6.0, 0.0)

    static_res = evt_calibrate_scores(warmup, stream, threshold_quantile=0.95)
    assert float(np.mean(static_res.exceedance_probs <= 0.05)) > 0.40

    roll_res = rolling_evt_calibrate_scores(warmup, stream, threshold_quantile=0.95, window_size=250, refit_stride=32)
    flagged = roll_res.exceedance_probs <= 0.05
    flag_rate = float(np.mean(flagged))
    assert 0.02 <= flag_rate <= 0.14
    lift = float(np.mean(is_spike[flagged])) / max(float(np.mean(is_spike)), 1e-9)
    assert lift > 4.0

    # Strict causality: perturbing future elements stream[600:] cannot change prefix probabilities [:600]
    stream_perturbed = stream.copy()
    stream_perturbed[600:] += 50.0
    roll_pert = rolling_evt_calibrate_scores(
        warmup, stream_perturbed, threshold_quantile=0.95, window_size=250, refit_stride=32
    )
    assert np.allclose(roll_res.exceedance_probs[:600], roll_pert.exceedance_probs[:600], atol=0.0, rtol=0.0)


def test_trivial_zeroshot_baselines_and_bootstrap_ci_helpers() -> None:
    torch = pytest.importorskip("torch")
    from examples.hospital_fat_tail_audit import (
        _bootstrap_auc_ci,
        _bootstrap_auc_delta_ci,
        _bootstrap_auc_samples,
        _bootstrap_evt_lift_ci,
        _bootstrap_indices,
        _compute_trivial_zeroshot_baselines_arrow,
    )
    from examples.platonic_hospital_jepa import roc_auc

    vecs = {f"TOK:{i}": torch.randn(16) for i in range(6)}
    cal_tbl = pa.table(
        {
            "va_tokens": pa.array([[f"TOK:{i % 3}", "TOK:0"] for i in range(30)]),
            "vb_tokens": pa.array([[f"TOK:{3 + (i % 3)}"] * (1 + i % 4) for i in range(30)]),
        }
    )
    eval_tbl = pa.table(
        {
            "va_tokens": pa.array([[f"TOK:{i % 3}"] for i in range(25)]),
            "vb_tokens": pa.array([[f"TOK:{3 + (i % 3)}"] * (1 + i % 3) for i in range(25)]),
        }
    )
    cal_b, eval_b = _compute_trivial_zeroshot_baselines_arrow(cal_tbl, eval_tbl, vecs)
    assert set(cal_b.keys()) == {
        "baseline_raw_event_count",
        "baseline_e5_mean_pool_knn",
        "baseline_e5_view_disagreement",
    }
    for k in cal_b:
        assert cal_b[k].shape == (30,) and np.all(np.isfinite(cal_b[k]))
        assert eval_b[k].shape == (25,) and np.all(np.isfinite(eval_b[k]))

    rng = np.random.default_rng(7)
    y_bin = (rng.random(120) > 0.7).astype(np.int64)
    scores = y_bin * 1.2 + rng.normal(0.0, 0.5, size=120)
    b_idx = _bootstrap_indices(120, n_boot=100, seed=7)
    lo, hi = _bootstrap_auc_ci(y_bin, scores, b_idx)
    assert 0.0 <= lo <= hi <= 1.0
    l_lo, l_hi = _bootstrap_evt_lift_ci(y_bin.astype(np.float64), scores > np.quantile(scores, 0.90), b_idx)
    assert 0.0 <= l_lo <= l_hi

    # Fast exact Mann-Whitney bootstrap must match roc_auc on every draw even with heavy ties
    tied_scores = np.round(scores * 2.0) / 2.0
    fast_samples = _bootstrap_auc_samples(y_bin, tied_scores, b_idx)
    for k in range(20):
        idx = b_idx[k]
        assert math.isclose(float(fast_samples[k]), roc_auc(y_bin[idx], tied_scores[idx]), abs_tol=1e-12)

    stronger = scores + 0.8 * y_bin
    delta = _bootstrap_auc_delta_ci(y_bin, stronger, scores, b_idx)
    assert float(delta["delta_auc"]) > 0.0
    assert float(delta["p_le_zero"]) < 0.05


def test_residualize_against_covariate_orthogonality_and_no_leak() -> None:
    rng = np.random.default_rng(99)
    cov_tr = rng.normal(3.0, 1.5, size=300)
    s_tr = 2.2 * cov_tr + rng.normal(0.0, 0.8, size=300)
    cov_te = rng.normal(4.0, 2.0, size=150)
    s_te = 2.2 * cov_te + rng.normal(0.0, 0.8, size=150)

    r_tr, r_te = residualize_against_covariate(s_tr, cov_tr, s_te, cov_te)
    assert abs(float(np.corrcoef(r_tr, cov_tr)[0, 1])) < 1e-10
    assert math.isclose(float(np.std(r_tr)), 1.0, abs_tol=1e-6)

    # Zero leakage: mutating test inputs does not alter train residuals
    r_tr2, _ = residualize_against_covariate(s_tr, cov_tr, s_te + 100.0, cov_te - 50.0)
    assert np.allclose(r_tr, r_tr2, atol=0.0, rtol=0.0)


def test_streaming_evt_detector_exact_rolling_parity_and_state_roundtrip() -> None:
    rng = np.random.default_rng(123)
    warmup = rng.exponential(scale=1.0, size=120)
    stream = np.concatenate(
        [
            rng.exponential(scale=1.0, size=100),
            rng.exponential(scale=1.0, size=100) + 6.0,
        ]
    )
    ref = rolling_evt_calibrate_scores(
        warmup,
        stream,
        threshold_quantile=0.95,
        window_size=80,
        refit_stride=16,
    )

    det = StreamingEVTDetector(
        window_size=80,
        refit_stride=16,
        threshold_quantile=0.95,
        alarm_alpha=0.05,
        min_warmup=50,
    )
    det.warmup(warmup)
    alerts = det.score_batch(stream)
    assert len(alerts) == len(stream)
    assert all(isinstance(a, StreamingEVTAlert) and not a.in_warmup for a in alerts)

    p_online = np.array([a.exceedance_prob for a in alerts], dtype=np.float64)
    b_online = np.array([a.surprise_bits for a in alerts], dtype=np.float64)
    assert np.allclose(p_online, ref.exceedance_probs, atol=1e-12, rtol=0.0)
    assert np.allclose(b_online, ref.surprise_bits, atol=1e-12, rtol=0.0)

    # JSON state_dict round-trip matches live detector identically on subsequent updates
    saved = det.state_dict()
    det2 = StreamingEVTDetector()
    det2.load_state_dict(saved)
    for val in [0.5, 2.5, 18.0, 1.2]:
        a1 = det.update(val)
        a2 = det2.update(val)
        assert math.isclose(a1.exceedance_prob, a2.exceedance_prob, abs_tol=1e-12)
        assert math.isclose(a1.surprise_bits, a2.surprise_bits, abs_tol=1e-12)


def test_streaming_evt_covariate_residualization_and_multichannel_attribution() -> None:
    rng = np.random.default_rng(2026)
    n_warm = 80
    cov_w = rng.uniform(1.0, 20.0, size=n_warm)
    ch_a_w = 0.8 * cov_w + rng.normal(0.0, 0.4, size=n_warm)
    ch_b_w = rng.normal(0.0, 0.5, size=n_warm)

    det = MultiChannelEVTDetector(
        channels=["ch_a", "ch_b"],
        weights={"ch_a": 0.5, "ch_b": 0.5},
        residualize_channels=["ch_a"],
        window_size=80,
        refit_stride=16,
        alarm_alpha=0.05,
        min_warmup=50,
    )
    det.warmup({"ch_a": ch_a_w, "ch_b": ch_b_w}, covariates=cov_w)

    # Pure high covariate explained by OLS slope should NOT alarm strongly on ch_a
    benign = det.update({"ch_a": 0.8 * 50.0, "ch_b": 0.1}, covariate=50.0, trigger_step=3)
    assert benign.exceedance_prob > 0.10

    # Spike in ch_b should attribute top_channel="ch_b" and preserve trigger_step
    spike = det.update({"ch_a": 0.8 * 5.0, "ch_b": 12.0}, covariate=5.0, trigger_step=7, context={"tok": "LAB:K"})
    assert spike.is_anomaly
    assert spike.top_channel == "ch_b"
    assert spike.trigger_step == 7
    assert spike.trigger_context["tok"] == "LAB:K"
    assert spike.channel_bits["ch_b"] > spike.channel_bits["ch_a"]


def test_streaming_evt_spot_anomaly_exclusion_and_drift_cap() -> None:
    rng = np.random.default_rng(77)
    warm = rng.normal(0.0, 1.0, size=120)
    plateau = np.concatenate((rng.normal(0.0, 1.0, size=40), rng.normal(6.0, 0.8, size=300)))

    det_std = StreamingEVTDetector(window_size=120, refit_stride=16, alarm_alpha=0.05, exclude_anomalies=False)
    det_std.warmup(warm)
    alerts_std = det_std.score_batch(plateau)

    det_spot = StreamingEVTDetector(
        window_size=120,
        refit_stride=16,
        alarm_alpha=0.05,
        exclude_anomalies=True,
        max_consecutive_exclusions=None,
    )
    det_spot.warmup(warm)
    alerts_spot = det_spot.score_batch(plateau)

    # Without exclusion, sustained plateau contaminates buffer and drops tail alarms after ~150 steps
    late_flag_std = np.mean([a.is_anomaly for a in alerts_std[-100:]])
    late_flag_spot = np.mean([a.is_anomaly for a in alerts_spot[-100:]])
    assert late_flag_spot >= 0.99
    assert late_flag_std < 0.25

    # state_dict preserves exclusion counter and settings
    saved = det_spot.state_dict()
    det_restored = StreamingEVTDetector()
    det_restored.load_state_dict(saved)
    assert det_restored.exclude_anomalies is True
    assert det_restored.update(6.0).is_anomaly

    # With max_consecutive_exclusions cap, a permanent benign shift eventually adapts
    det_cap = StreamingEVTDetector(
        window_size=100,
        refit_stride=16,
        alarm_alpha=0.05,
        exclude_anomalies=True,
        max_consecutive_exclusions=60,
    )
    det_cap.warmup(warm)
    shifted = rng.normal(6.0, 1.0, size=300)
    alerts_cap = det_cap.score_batch(shifted)
    assert all(a.is_anomaly for a in alerts_cap[:40])
    assert np.mean([a.is_anomaly for a in alerts_cap[-50:]]) < 0.20


def test_tail_profile_small_sample_and_negative_gpd_shape_guard() -> None:
    rng = np.random.default_rng(2026)

    # Monotonicity across small sample sizes: n=40..381 all have < 20 exceedances above p95
    for n in (40, 41, 60, 86, 100, 200, 381):
        small = rng.lognormal(mean=2.0, sigma=1.5, size=n)
        prof_small = tail_profile(small, gpd_quantile=0.95, min_tail_exceedances=20)
        assert prof_small.regime == "insufficient_tail_sample", f"failed monotonicity at n={n}"
        assert prof_small.gpd_p95.tail_count < 20

    # Bounded distribution (Uniform) with enough tail exceedances -> negative GPD xi, never infinite variance
    bounded = rng.uniform(1.0, 100.0, size=1000)
    prof_bounded = tail_profile(bounded)
    assert prof_bounded.gpd_p95.xi < 0.0
    assert prof_bounded.regime in {"mediocristan_thin_tail", "bounded_concentrated_tail"}


def test_burst_spot_prevents_stationary_censoring_ratchet_and_preserves_plateau_and_shift() -> None:
    rng = np.random.default_rng(2026)
    warm_g = rng.normal(0.0, 1.0, size=400)
    stream_g = rng.normal(0.0, 1.0, size=3000)

    # Legacy hard-exclusion SPOT ratchets on stationary Gaussian stream
    det_legacy = StreamingEVTDetector(
        window_size=400,
        refit_stride=64,
        alarm_alpha=0.05,
        exclude_anomalies=True,
        exclude_alpha=0.05,
        min_consecutive_to_exclude=1,
        max_consecutive_exclusions=None,
    )
    det_legacy.warmup(warm_g)
    alerts_legacy = det_legacy.score_batch(stream_g)
    legacy_late_flag = float(np.mean([a.is_anomaly for a in alerts_legacy[-1500:]]))
    assert legacy_late_flag > 0.30

    # Burst-gated + winsorized SPOT remains calibrated on stationary Gaussian and heavy-tailed Student-t3
    det_burst = StreamingEVTDetector.burst_spot(window_size=400, refit_stride=64)
    det_burst.warmup(warm_g)
    alerts_burst = det_burst.score_batch(stream_g)
    burst_late_flag = float(np.mean([a.is_anomaly for a in alerts_burst[-1500:]]))
    assert 0.02 <= burst_late_flag <= 0.10

    warm_t3 = rng.standard_t(df=3.0, size=400)
    stream_t3 = rng.standard_t(df=3.0, size=3000)
    det_burst_t3 = StreamingEVTDetector.burst_spot(window_size=400, refit_stride=64)
    det_burst_t3.warmup(warm_t3)
    alerts_t3 = det_burst_t3.score_batch(stream_t3)
    t3_late_flag = float(np.mean([a.is_anomaly for a in alerts_t3[-1500:]]))
    assert 0.02 <= t3_late_flag <= 0.10

    # 350-step +5.5 sigma anomaly plateau: burst_spot maintains recall while baseline contaminates
    plateau = np.concatenate((rng.normal(0.0, 1.0, size=80), rng.normal(5.5, 0.8, size=350)))
    det_base_p = StreamingEVTDetector(window_size=400, refit_stride=64, exclude_anomalies=False)
    det_base_p.warmup(warm_g)
    al_base_p = det_base_p.score_batch(plateau)
    det_burst_p = StreamingEVTDetector.burst_spot(window_size=400, refit_stride=64)
    det_burst_p.warmup(warm_g)
    al_burst_p = det_burst_p.score_batch(plateau)
    assert float(np.mean([a.is_anomaly for a in al_burst_p[-150:]])) >= 0.95
    assert float(np.mean([a.is_anomaly for a in al_base_p[-150:]])) < 0.35

    # Permanent +6 sigma shift recovers once max_consecutive_exclusions triggers adaptation
    shift = np.concatenate((rng.normal(0.0, 1.0, size=80), rng.normal(6.0, 1.0, size=1200)))
    det_shift = StreamingEVTDetector.burst_spot(window_size=400, refit_stride=64)
    det_shift.warmup(warm_g)
    al_shift = det_shift.score_batch(shift)
    assert float(np.mean([a.is_anomaly for a in al_shift[80:230]])) >= 0.95
    assert float(np.mean([a.is_anomaly for a in al_shift[-200:]])) <= 0.12

    # state_dict round-trip (new keys + legacy state dict without new keys)
    saved = det_burst_p.state_dict()
    assert saved["min_consecutive_to_exclude"] == 3
    assert saved["winsorize_alpha"] == pytest.approx(0.01)
    assert saved["consecutive_anomalies"] >= 3
    restored = StreamingEVTDetector()
    restored.load_state_dict(saved)
    assert restored.min_consecutive_to_exclude == 3
    assert restored.winsorize_alpha == pytest.approx(0.01)
    assert restored.update(5.5).is_anomaly

    legacy_state = dict(saved)
    legacy_state.pop("min_consecutive_to_exclude")
    legacy_state.pop("winsorize_alpha")
    legacy_state.pop("consecutive_anomalies")
    restored_legacy = StreamingEVTDetector()
    restored_legacy.load_state_dict(legacy_state)
    assert restored_legacy.min_consecutive_to_exclude == 1
    assert restored_legacy.winsorize_alpha is None

    # Covariate-residualized burst_spot winsorizes safely in raw space
    cov_w = rng.normal(0.0, 1.0, size=200)
    sc_w = 1.5 * cov_w + rng.normal(0.0, 0.5, size=200)
    det_cov = StreamingEVTDetector.burst_spot(window_size=200, refit_stride=32, residualize_covariate=True)
    det_cov.warmup(sc_w, covariates=cov_w)
    cov_spike = det_cov.update(10.0, covariate=0.0)
    assert cov_spike.is_anomaly
    assert math.isfinite(det_cov._scores[-1])

    # MultiChannelEVTDetector.burst_spot warms up and flags multi-channel plateaus
    mc = MultiChannelEVTDetector.burst_spot(["ch_a", "ch_b"], window_size=200, refit_stride=32, min_warmup=40)
    mc.warmup({"ch_a": rng.normal(0.0, 1.0, size=200), "ch_b": rng.normal(0.0, 1.0, size=200)})
    mc_alerts = [mc.update({"ch_a": float(v), "ch_b": float(v)}) for v in plateau[:220]]
    assert float(np.mean([a.is_anomaly for a in mc_alerts[-100:]])) >= 0.90

    # Small window burst_spot defaults min_warmup safely (<= window_size) and warmup() resets burst state
    det_small = StreamingEVTDetector.burst_spot(window_size=30, refit_stride=8)
    assert det_small.min_warmup == 30
    det_small.warmup(warm_g[:30])
    for _ in range(5):
        det_small.update(8.0)
    assert det_small._consecutive_anomalies >= 3
    det_small.warmup(warm_g[:30])
    assert det_small._consecutive_anomalies == 0
    assert det_small._consecutive_exclusions == 0
    assert det_small._adaptation_remaining == 0

    # Invalid min_warmup > window_size and corrupted state_dict fail closed
    with pytest.raises(ValueError, match="min_warmup"):
        StreamingEVTDetector(window_size=30, min_warmup=40)
    bad_state = dict(saved)
    bad_state["min_consecutive_to_exclude"] = 0
    with pytest.raises(ValueError, match="min_consecutive_to_exclude"):
        StreamingEVTDetector().load_state_dict(bad_state)
    bad_state2 = dict(saved)
    bad_state2["winsorize_alpha"] = -0.05
    with pytest.raises(ValueError, match="winsorize_alpha"):
        StreamingEVTDetector().load_state_dict(bad_state2)


def test_rolling_evt_native_matches_python_reference_and_respects_causality(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1234)
    warm = rng.normal(0.0, 1.0, size=300)
    # Include a 320-step shift (> max_consecutive_exclusions=120) and NaN/Inf to exercise adaptation + finite parity
    stream = np.concatenate(
        (
            rng.normal(0.0, 1.0, size=140),
            np.array([float("nan"), float("inf")]),
            rng.normal(5.5, 0.7, size=320),
            rng.normal(0.0, 1.0, size=180),
        )
    )

    configs: list[dict[str, object]] = [
        {"exclude_anomalies": False, "winsorize_alpha": None},
        {"exclude_anomalies": False, "winsorize_alpha": 0.01},
        {
            "exclude_anomalies": True,
            "exclude_alpha": 0.02,
            "min_consecutive_to_exclude": 3,
            "winsorize_alpha": 0.01,
            "max_consecutive_exclusions": 120,
        },
    ]

    for cfg in configs:
        res_rust = rolling_evt_calibrate_scores(
            warm,
            stream,
            window_size=250,
            refit_stride=32,
            use_native=True,
            **cfg,  # type: ignore[arg-type]
        )
        res_py = rolling_evt_calibrate_scores(
            warm,
            stream,
            window_size=250,
            refit_stride=32,
            use_native=False,
            **cfg,  # type: ignore[arg-type]
        )
        assert res_rust.exceedance_probs.shape == stream.shape
        assert res_py.exceedance_probs.shape == stream.shape
        assert res_rust.exceedance_probs[140] == 1.0 and res_py.exceedance_probs[140] == 1.0
        assert res_rust.surprise_bits[141] == 0.0 and res_py.surprise_bits[141] == 0.0
        assert np.allclose(res_rust.exceedance_probs, res_py.exceedance_probs, atol=1e-6, rtol=1e-5)
        assert np.allclose(res_rust.surprise_bits, res_py.surprise_bits, atol=1e-4, rtol=1e-5)
        assert math.isclose(res_rust.threshold, res_py.threshold, abs_tol=1e-12)
        assert math.isclose(res_rust.xi, res_py.xi, abs_tol=1e-4)
        assert math.isclose(res_rust.sigma, res_py.sigma, abs_tol=2e-3)
        for k_alm in ("p_0.05", "p_0.01", "p_0.001"):
            assert math.isclose(
                res_rust.alarm_thresholds[k_alm],
                res_py.alarm_thresholds[k_alm],
                rel_tol=1e-3,
                abs_tol=1e-3,
            )
        alarm_agree = float(np.mean((res_rust.exceedance_probs <= 0.05) == (res_py.exceedance_probs <= 0.05)))
        assert alarm_agree == 1.0

    # Quantized / tied values + bounded Uniform (xi < 0, Smith 1985 pole guard) parity between Rust & Python
    tied_warm = np.round(rng.uniform(0.0, 1.0, size=300), 2)
    tied_stream = np.round(rng.uniform(0.0, 1.2, size=240), 2)
    r_tied_rs = rolling_evt_calibrate_scores(
        tied_warm,
        tied_stream,
        window_size=250,
        refit_stride=32,
        exclude_anomalies=True,
        exclude_alpha=0.02,
        min_consecutive_to_exclude=3,
        winsorize_alpha=0.01,
        max_consecutive_exclusions=250,
        use_native=True,
    )
    r_tied_py = rolling_evt_calibrate_scores(
        tied_warm,
        tied_stream,
        window_size=250,
        refit_stride=32,
        exclude_anomalies=True,
        exclude_alpha=0.02,
        min_consecutive_to_exclude=3,
        winsorize_alpha=0.01,
        max_consecutive_exclusions=250,
        use_native=False,
    )
    assert r_tied_rs.xi > -0.95 and r_tied_py.xi > -0.95
    assert math.isclose(r_tied_rs.threshold, r_tied_py.threshold, abs_tol=1e-12)
    assert np.allclose(r_tied_rs.exceedance_probs, r_tied_py.exceedance_probs, atol=1e-5, rtol=1e-4)

    # Strict zero-lookahead causality in pure Rust
    perturbed = stream.copy()
    perturbed[300:] += 50.0
    r1 = rolling_evt_calibrate_native(
        warm.tolist(),
        stream.tolist(),
        window_size=250,
        refit_stride=32,
        exclude_anomalies=True,
        exclude_alpha=0.02,
        min_consecutive_to_exclude=3,
        winsorize_alpha=0.01,
        max_consecutive_exclusions=120,
    )
    r2 = rolling_evt_calibrate_native(
        warm.tolist(),
        perturbed.tolist(),
        window_size=250,
        refit_stride=32,
        exclude_anomalies=True,
        exclude_alpha=0.02,
        min_consecutive_to_exclude=3,
        winsorize_alpha=0.01,
        max_consecutive_exclusions=120,
    )
    if os.environ.get("JCUBE_NO_RUST") == "1":
        assert r1 is None and r2 is None
    elif r1 is None:
        if os.environ.get("JCUBE_REQUIRE_NATIVE") == "1":
            pytest.fail("JCUBE_REQUIRE_NATIVE=1 set, but jcube_rolling_evt_calibrate returned None")
    else:
        assert r2 is not None
        assert r1["exceedance_probs"][:300] == r2["exceedance_probs"][:300]
        assert r1["surprise_bits"][:300] == r2["surprise_bits"][:300]

    # Fail-closed parameter validation & c_size_t wraparound guard
    with pytest.raises(ValueError, match="min_consecutive_to_exclude"):
        StreamingEVTDetector(min_consecutive_to_exclude=0)
    with pytest.raises(ValueError, match="winsorize_alpha"):
        StreamingEVTDetector(winsorize_alpha=0.0)
    with pytest.raises(ValueError, match="winsorize_alpha"):
        rolling_evt_calibrate_native(warm.tolist(), stream.tolist(), winsorize_alpha=-0.1)
    with pytest.raises(ValueError, match="max_consecutive_exclusions"):
        rolling_evt_calibrate_native(warm.tolist(), stream.tolist(), max_consecutive_exclusions=1 << 64)

    # JCUBE_REQUIRE_NATIVE=1 must raise rather than silently falling back when native returns None
    monkeypatch.setenv("JCUBE_REQUIRE_NATIVE", "1")
    monkeypatch.setattr("event_jepa_cube.tail_analytics.rolling_evt_calibrate_native", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="JCUBE_REQUIRE_NATIVE=1"):
        rolling_evt_calibrate_scores(warm, stream[:40], window_size=250, use_native=True)
