"""Taleb SCFT fat-tail analytics, multivariate extremes, EVT anomalies, and POT-JEPA heads.

Implements Arrow-first statistical diagnostics grounded in Nassim Nicholas Taleb's
*Statistical Consequences of Fat Tails* (SCFT) and Extreme Value Theory (EVT):
1. 1D Extremistan diagnostics: Hill estimator, Pareto shadow tail mean,
   maximum-to-sum moment ratios ``R_n(p)``, Taleb ``kappa(n0, n)``, equivalent
   Gaussian sample size ``N_eq``, bounded dual log-transform, and pure-NumPy
   profile-likelihood Generalized Pareto Distribution (GPD) MLE.
2. Multidimensional extremes: empirical Upper Tail Dependence matrix ``lambda_U``,
   Spearman rank correlations, and Multivariate Regular Variation angular simplex
   archetypes.
3. EVT-calibrated anomaly scoring & POT-JEPA conditional tail heads:
   ``compute_surprise_trajectory`` (online fast-weight prediction residual),
   ``spherical_knn_anomaly_scores``, ``evt_calibrate_scores``, and
   ``ConditionalGPDHead`` (joint exceedance probability, conditional GPD scale/shape,
   and quantile pinball regression).
"""

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from .arrow_bridge import arrow_array_to_numpy
from .native_graph import rolling_evt_calibrate_native

_TORCH_AVAILABLE = False
torch: Any = None
Tensor: Any = Any
nn: Any = None
F: Any = None


def _require_torch() -> None:
    global _TORCH_AVAILABLE, torch, Tensor, nn, F
    if not _TORCH_AVAILABLE:
        try:
            import torch as _torch
            from torch import Tensor as _Tensor
            from torch import nn as _nn
            from torch.nn import functional as _F

            torch = _torch  # type: ignore[assignment]
            Tensor = _Tensor  # type: ignore[assignment,misc]
            nn = _nn  # type: ignore[assignment]
            F = _F  # type: ignore[assignment]
            _TORCH_AVAILABLE = True
        except ImportError as exc:
            raise ImportError("PyTorch is required for neural tail heads and surprise trajectories") from exc


def _to_1d_float64(values: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any]) -> NDArray[np.float64]:
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        arr = arrow_array_to_numpy(values).astype(np.float64, copy=False)
    else:
        arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return arr[np.isfinite(arr)]


@dataclass(frozen=True)
class HillEstimate:
    """Upper-tail Pareto index estimate above an empirical quantile threshold."""

    quantile: float
    threshold: float
    tail_count: int
    alpha: float
    alpha_se: float
    empirical_tail_mean: float
    shadow_tail_mean: float
    top_1pct_pareto_share: float
    top_10pct_pareto_share: float


@dataclass(frozen=True)
class GPDFit:
    """Generalized Pareto Distribution (GPD) MLE fit over threshold exceedances."""

    threshold: float
    tail_count: int
    xi: float
    sigma: float
    alpha_equiv: float
    shadow_mean_excess: float
    expected_shortfall_99: float
    neg_log_likelihood: float


@dataclass(frozen=True)
class TailProfile:
    """Complete Taleb SCFT 1D fat-tail diagnostic summary."""

    n: int
    median: float
    mean: float
    iqr: float
    p95: float
    p99: float
    max_val: float
    top_1pct_empirical_share: float
    top_10pct_empirical_share: float
    max_to_sum: dict[int, float]
    kappa_100: float
    equivalent_gaussian_n30: float
    hill_estimates: list[HillEstimate]
    gpd_p95: GPDFit
    regime: str


@dataclass(frozen=True)
class TailDependenceResult:
    """Pairwise upper-tail dependence and Spearman rank correlation matrices."""

    names: list[str]
    quantile: float
    upper_tail_dependence: NDArray[np.float64]
    spearman_correlation: NDArray[np.float64]


@dataclass(frozen=True)
class AngularArchetype:
    """One extreme simplex cluster in Multivariate Regular Variation space."""

    cluster_id: int
    count: int
    share_of_extremes: float
    dominant_feature: str
    simplex_weights: dict[str, float]
    mean_raw: dict[str, float]
    median_raw: dict[str, float]


@dataclass(frozen=True)
class AngularArchetypeResult:
    """Multivariate angular simplex decomposition over extreme joint events."""

    names: list[str]
    quantile: float
    radial_threshold: float
    radial_hill_alpha: float
    extreme_count: int
    archetypes: list[AngularArchetype]


@dataclass(frozen=True)
class EVTAnomalyResult:
    """GPD-calibrated exceedance probabilities and surprise bits for anomaly scores."""

    threshold: float
    xi: float
    sigma: float
    exceedance_probs: NDArray[np.float64]
    surprise_bits: NDArray[np.float64]
    alarm_thresholds: dict[str, float]


@dataclass(frozen=True)
class EVTEnsembleResult:
    """Outcome-aware non-negative EVT anomaly ensemble across multiple surprise channels."""

    weights: dict[str, float]
    evt: EVTAnomalyResult
    channel_evts: dict[str, EVTAnomalyResult]
    train_combined_bits: NDArray[np.float64]
    test_combined_bits: NDArray[np.float64]


def max_to_sum_ratios(
    values: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any],
    powers: Sequence[int] = (1, 2, 3, 4),
) -> dict[int, float]:
    """Compute Taleb's maximum-to-sum diagnostic ``max |x|^p / sum |x|^p`` stably."""
    arr = np.abs(_to_1d_float64(values))
    if arr.size == 0:
        return {int(p): 0.0 for p in powers}
    max_val = float(arr.max())
    if max_val <= 0.0:
        return {int(p): 0.0 for p in powers}
    scaled = arr / max_val
    return {int(p): float(1.0 / np.sum(np.power(scaled, p))) for p in powers}


def taleb_kappa(
    values: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any],
    *,
    n: int = 100,
    n0: int = 1,
    draws: int = 2000,
    seed: int = 42,
) -> float:
    """Compute Taleb's convergence-speed metric ``kappa(n0, n)`` in ``[0, 1]`` (0=Gaussian, 1=Cauchy)."""
    if n <= n0 or n0 < 1:
        raise ValueError("Require n > n0 >= 1")
    arr = _to_1d_float64(values)
    if arr.size < 2:
        return 0.0
    mu = float(np.mean(arr))
    rng = np.random.default_rng(seed)

    if n0 == 1:
        m_n0 = float(np.mean(np.abs(arr - mu)))
    else:
        s_n0 = rng.choice(arr, size=(draws, n0), replace=True).sum(axis=1)
        m_n0 = float(np.mean(np.abs(s_n0 - float(n0) * mu)))

    s_n = rng.choice(arr, size=(draws, n), replace=True).sum(axis=1)
    m_n = float(np.mean(np.abs(s_n - float(n) * mu)))
    if m_n0 <= 0.0 or m_n <= 0.0:
        return 0.0
    ratio = m_n / m_n0
    if ratio <= 1.0:
        return 0.0
    kappa = 2.0 - math.log(float(n) / float(n0)) / math.log(ratio)
    return float(max(0.0, min(1.0, kappa)))


def equivalent_gaussian_n(kappa: float, *, n0: int = 30) -> float:
    """Sample size needed under a fat-tailed law for the MAD precision of ``n0`` Gaussian draws."""
    if kappa >= 0.999:
        return 1e12
    exponent = 1.0 / max(1.0 - max(0.0, kappa), 1e-3)
    return float(min(1e12, float(n0) ** exponent))


def dual_log_transform(
    values: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any],
    lower: float,
    upper: float,
) -> NDArray[np.float64]:
    """Taleb SCFT Ch. 10-11 smooth dual-log transform for bounded variables in ``[lower, upper)``."""
    if upper <= lower:
        raise ValueError("upper must exceed lower")
    arr = _to_1d_float64(values)
    span = upper - lower
    clipped = np.clip(arr, lower, upper - 1e-9 * span)
    return lower - span * np.log((upper - clipped) / span)


def inverse_dual_log_transform(
    z: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any],
    lower: float,
    upper: float,
) -> NDArray[np.float64]:
    """Inverse of :func:`dual_log_transform`, mapping ``[lower, inf)`` back to ``[lower, upper)``."""
    if upper <= lower:
        raise ValueError("upper must exceed lower")
    arr = _to_1d_float64(z)
    span = upper - lower
    return upper - span * np.exp(-(arr - lower) / span)


def hill_estimator(
    values: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any],
    quantiles: Sequence[float] = (0.90, 0.95, 0.98, 0.99),
) -> list[HillEstimate]:
    """Compute Hill tail index estimates and Pareto shadow tail means across upper quantiles."""
    arr = _to_1d_float64(values)
    pos = np.sort(arr[arr > 0.0])
    n = pos.size
    if n < 20:
        raise ValueError("At least 20 positive observations are required for Hill estimation")

    out: list[HillEstimate] = []
    for q in quantiles:
        if not 0.0 < q < 1.0:
            raise ValueError(f"Quantile must be in (0, 1), got {q}")
        k = max(10, min(n - 1, int(round((1.0 - q) * n))))
        u = float(pos[-k - 1])
        tail = pos[-k:]
        logs = np.log(np.maximum(tail / u, 1.0 + 1e-12))
        mean_log = float(np.mean(logs))
        alpha = float(1.0 / max(mean_log, 1e-9))
        alpha_se = float(alpha / math.sqrt(float(k)))
        emp_tail_mean = float(np.mean(tail))
        shadow_mean = float(u * alpha / (alpha - 1.0)) if alpha > 1.01 else float("inf")
        share_1pct = float(0.01 ** (1.0 - 1.0 / alpha)) if alpha > 1.01 else 1.0
        share_10pct = float(0.10 ** (1.0 - 1.0 / alpha)) if alpha > 1.01 else 1.0
        out.append(
            HillEstimate(
                quantile=float(q),
                threshold=u,
                tail_count=k,
                alpha=alpha,
                alpha_se=alpha_se,
                empirical_tail_mean=emp_tail_mean,
                shadow_tail_mean=shadow_mean,
                top_1pct_pareto_share=share_1pct,
                top_10pct_pareto_share=share_10pct,
            )
        )
    return out


def fit_gpd_mle(
    exceedances: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any],
    *,
    threshold: float = 0.0,
    tail_fraction: float = 0.05,
) -> GPDFit:
    """Exact pure-NumPy profile-likelihood MLE for the Generalized Pareto Distribution (Grimshaw 1993)."""
    y = _to_1d_float64(exceedances)
    y = y[y > 0.0]
    k = int(y.size)
    if k < 5:
        raise ValueError("At least 5 positive exceedances are required for GPD MLE")

    max_y = max(float(np.max(y)), 1e-12)
    med_y = max(float(np.median(y)), 1e-9)
    mean_y = float(np.mean(y))

    def profile_ll(theta: float) -> tuple[float, float, float]:
        if abs(theta) < 1e-12 / max(max_y, 1.0):
            return -float(k) * (math.log(mean_y) + 1.0), 0.0, mean_y
        arg = 1.0 + theta * y
        if np.any(arg <= 1e-12):
            return -float("inf"), 0.0, mean_y
        xi_hat = float(np.mean(np.log(arg)))
        sigma_hat = xi_hat / theta
        if sigma_hat <= 1e-12 or xi_hat <= -0.95:
            return -float("inf"), xi_hat, max(sigma_hat, 1e-12)
        ll = -float(k) * math.log(sigma_hat) - float(k) * (1.0 + xi_hat)
        return ll, xi_hat, sigma_hat

    neg_thetas = -np.geomspace(1e-6 / max_y, 0.95 / max_y, 64)[::-1]
    pos_thetas = np.geomspace(1e-6 / med_y, 100.0 / med_y, 96)
    grid = np.concatenate((neg_thetas, np.array([0.0]), pos_thetas))

    best_idx = 0
    best_ll = -float("inf")
    for idx, th in enumerate(grid):
        ll_val, _, _ = profile_ll(float(th))
        if ll_val > best_ll:
            best_ll = ll_val
            best_idx = idx

    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = profile_ll(c)[0]
    fd = profile_ll(d)[0]
    for _ in range(40):
        if fc < fd:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = profile_ll(d)[0]
        else:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = profile_ll(c)[0]

    best_theta = 0.5 * (lo + hi)
    ll_opt, xi_opt, sigma_opt = profile_ll(best_theta)
    if best_ll > ll_opt:
        ll_opt, xi_opt, sigma_opt = profile_ll(float(grid[best_idx]))

    alpha_eq = float(1.0 / xi_opt) if xi_opt > 1e-6 else float("inf")
    shadow_excess = float(threshold + sigma_opt / (1.0 - xi_opt)) if xi_opt < 0.999 else float("inf")

    # Conditional 99% Expected Shortfall under GPD
    p_ratio = max(1e-9, 0.01 / max(tail_fraction, 1e-9))
    if abs(xi_opt) < 1e-6:
        var_99 = threshold + sigma_opt * (-math.log(min(p_ratio, 1.0)))
    else:
        var_99 = threshold + (sigma_opt / xi_opt) * (p_ratio ** (-xi_opt) - 1.0)
    if xi_opt < 0.999:
        es_99 = float((var_99 + sigma_opt - xi_opt * threshold) / (1.0 - xi_opt))
    else:
        es_99 = float("inf")

    return GPDFit(
        threshold=float(threshold),
        tail_count=k,
        xi=float(xi_opt),
        sigma=float(sigma_opt),
        alpha_equiv=alpha_eq,
        shadow_mean_excess=shadow_excess,
        expected_shortfall_99=es_99,
        neg_log_likelihood=float(-ll_opt / float(k)),
    )


def tail_profile(
    values: pa.Array | pa.ChunkedArray | Sequence[float] | NDArray[Any],
    *,
    gpd_quantile: float = 0.95,
    kappa_n: int = 100,
    seed: int = 42,
    min_tail_exceedances: int = 20,
) -> TailProfile:
    """Compute full Taleb SCFT 1D diagnostic profile and classify statistical regime."""
    arr = _to_1d_float64(values)
    pos = np.sort(arr[arr > 0.0])
    n = int(pos.size)
    if n < 30:
        raise ValueError("At least 30 positive observations are required for tail_profile")

    total = float(np.sum(pos))
    top1_idx = max(0, int(0.99 * n))
    top10_idx = max(0, int(0.90 * n))
    top1_share = float(np.sum(pos[top1_idx:]) / max(total, 1e-12))
    top10_share = float(np.sum(pos[top10_idx:]) / max(total, 1e-12))

    hills = hill_estimator(pos)
    u_gpd = float(np.quantile(pos, gpd_quantile))
    exc = pos[pos > u_gpd] - u_gpd
    raw_exceedances = int(exc.size)
    if raw_exceedances >= 5:
        gpd_fit = fit_gpd_mle(exc, threshold=u_gpd, tail_fraction=1.0 - gpd_quantile)
    else:
        mean_exc = float(np.mean(exc)) if raw_exceedances > 0 else 1.0
        gpd_fit = GPDFit(
            threshold=u_gpd,
            tail_count=raw_exceedances,
            xi=0.0,
            sigma=max(mean_exc, 1e-6),
            alpha_equiv=float("inf"),
            shadow_mean_excess=max(mean_exc, 1e-6),
            expected_shortfall_99=u_gpd + max(mean_exc, 1e-6),
            neg_log_likelihood=float("nan"),
        )

    kap = taleb_kappa(pos, n=kappa_n, seed=seed)
    n_eq = equivalent_gaussian_n(kap, n0=30)
    r_ratios = max_to_sum_ratios(pos)

    hill_95 = next((h for h in hills if abs(h.quantile - 0.95) < 1e-6), hills[-1])
    if raw_exceedances < min_tail_exceedances:
        regime = "insufficient_tail_sample"
    elif gpd_fit.xi < 0.0:
        # Negative GPD shape indicates a bounded upper tail (finite variance).
        regime = "bounded_concentrated_tail" if (kap > 0.15 or hill_95.alpha <= 4.0) else "mediocristan_thin_tail"
    elif hill_95.alpha <= 1.0 and gpd_fit.xi >= 1.0:
        regime = "extremistan_infinite_mean"
    elif hill_95.alpha <= 2.0 and gpd_fit.xi >= 0.5:
        regime = "extremistan_infinite_variance"
    elif hill_95.alpha <= 4.0 or gpd_fit.xi > 0.25 or kap > 0.15:
        regime = "subexponential_fat_tail"
    else:
        regime = "mediocristan_thin_tail"

    return TailProfile(
        n=n,
        median=float(np.median(pos)),
        mean=float(np.mean(pos)),
        iqr=float(np.quantile(pos, 0.75) - np.quantile(pos, 0.25)),
        p95=float(np.quantile(pos, 0.95)),
        p99=float(np.quantile(pos, 0.99)),
        max_val=float(pos[-1]),
        top_1pct_empirical_share=top1_share,
        top_10pct_empirical_share=top10_share,
        max_to_sum=r_ratios,
        kappa_100=kap,
        equivalent_gaussian_n30=n_eq,
        hill_estimates=hills,
        gpd_p95=gpd_fit,
        regime=regime,
    )


def _average_ranks(col: NDArray[np.float64]) -> NDArray[np.float64]:
    n = col.size
    order = np.argsort(col, kind="mergesort")
    sorted_vals = col[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def upper_tail_dependence_matrix(
    matrix: NDArray[np.float64],
    names: Sequence[str],
    *,
    quantile: float = 0.95,
) -> TailDependenceResult:
    """Compute empirical upper-tail dependence ``P(U_i > q | U_j > q)`` and Spearman rank matrix."""
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(names):
        raise ValueError("Matrix columns must match names length")
    n, d = x.shape
    if n < 20:
        raise ValueError("Need at least 20 rows for tail dependence estimation")

    u = np.empty_like(x)
    for j in range(d):
        u[:, j] = _average_ranks(x[:, j]) / float(n + 1)

    exceed = (u > quantile).astype(np.float64)  # (N, D)
    counts = np.maximum(exceed.sum(axis=0), 1.0)
    joint = exceed.T @ exceed
    lambda_u = joint / counts[None, :]

    u_centered = u - u.mean(axis=0, keepdims=True)
    stds = np.maximum(u_centered.std(axis=0, keepdims=True), 1e-12)
    u_norm = u_centered / stds
    spearman = (u_norm.T @ u_norm) / float(n)

    return TailDependenceResult(
        names=list(names),
        quantile=float(quantile),
        upper_tail_dependence=lambda_u,
        spearman_correlation=spearman,
    )


def multivariate_angular_archetypes(
    matrix: NDArray[np.float64],
    names: Sequence[str],
    *,
    quantile: float = 0.95,
    n_archetypes: int = 4,
    seed: int = 42,
) -> AngularArchetypeResult:
    """Decompose joint extreme events ``||X/scale||_1 > u`` into angular simplex archetypes."""
    x = np.maximum(np.asarray(matrix, dtype=np.float64), 0.0)
    if x.ndim != 2 or x.shape[1] != len(names):
        raise ValueError("Matrix columns must match names length")
    n, d = x.shape
    if n < 30:
        raise ValueError("Need at least 30 rows for angular archetype decomposition")

    scales = np.empty(d, dtype=np.float64)
    for j in range(d):
        col = x[:, j]
        pos = col[col > 0.0]
        if pos.size > 0:
            scales[j] = max(float(np.median(pos)), 1e-6)
        else:
            scales[j] = 1.0

    x_scaled = x / scales[None, :]
    radii = x_scaled.sum(axis=1)
    u_rad = float(np.quantile(radii, quantile))
    ext_mask = radii > max(u_rad, 1e-9)
    ext_raw = x[ext_mask]
    ext_rad = radii[ext_mask]
    if ext_rad.size < max(n_archetypes, 10):
        raise ValueError("Insufficient extreme observations above radial threshold")

    angles = x_scaled[ext_mask] / ext_rad[:, None]
    rad_hill = hill_estimator(radii, quantiles=(quantile,))[0].alpha

    k = min(n_archetypes, int(angles.shape[0]))
    rng = np.random.default_rng(seed)
    # Deterministic k-means++ initialization on the unit simplex
    centroids = np.empty((k, d), dtype=np.float64)
    centroids[0] = angles[int(rng.integers(angles.shape[0]))]
    for c_idx in range(1, k):
        dists = np.min(((angles[:, None, :] - centroids[None, :c_idx, :]) ** 2).sum(axis=-1), axis=1)
        probs = dists / max(float(dists.sum()), 1e-12)
        centroids[c_idx] = angles[int(rng.choice(angles.shape[0], p=probs))]

    labels = np.zeros(angles.shape[0], dtype=np.int64)
    for _ in range(30):
        dists = ((angles[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=-1)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for c_idx in range(k):
            members = angles[labels == c_idx]
            if members.size > 0:
                mean_c = members.mean(axis=0)
                centroids[c_idx] = mean_c / max(float(mean_c.sum()), 1e-12)

    archetypes: list[AngularArchetype] = []
    for c_idx in range(k):
        mask_c = labels == c_idx
        cnt = int(mask_c.sum())
        if cnt == 0:
            continue
        c_weights = centroids[c_idx]
        dom_idx = int(np.argmax(c_weights))
        raw_c = ext_raw[mask_c]
        archetypes.append(
            AngularArchetype(
                cluster_id=c_idx,
                count=cnt,
                share_of_extremes=float(cnt / float(angles.shape[0])),
                dominant_feature=str(names[dom_idx]),
                simplex_weights={str(names[j]): float(c_weights[j]) for j in range(d)},
                mean_raw={str(names[j]): float(raw_c[:, j].mean()) for j in range(d)},
                median_raw={str(names[j]): float(np.median(raw_c[:, j])) for j in range(d)},
            )
        )
    archetypes.sort(key=lambda item: -item.count)
    return AngularArchetypeResult(
        names=list(names),
        quantile=float(quantile),
        radial_threshold=u_rad,
        radial_hill_alpha=float(rad_hill),
        extreme_count=int(angles.shape[0]),
        archetypes=archetypes,
    )


def _fit_evt_window(
    train_scores: NDArray[np.float64],
    threshold_quantile: float,
) -> tuple[NDArray[np.float64], float, float, float, float]:
    """Fit sorted window GPD parameters cleanly for batch and streaming EVT."""
    tr = np.sort(_to_1d_float64(train_scores))
    if tr.size < 20:
        raise ValueError("Need at least 20 training scores for EVT calibration")
    u = float(np.quantile(tr, threshold_quantile))
    exc = tr[tr > u] - u
    if exc.size < 5:
        u = float(tr[-min(15, tr.size // 2) - 1])
        exc = tr[tr > u] - u
    tail_frac = max(float(exc.size / float(tr.size)), 1.0 / float(tr.size))
    if exc.size < 5:
        sigma_fb = max(float(np.mean(exc)) if exc.size > 0 else float(np.std(tr)), 1e-6)
        return tr, u, 0.0, sigma_fb, tail_frac
    gpd = fit_gpd_mle(exc, threshold=u, tail_fraction=tail_frac)
    return tr, u, float(gpd.xi), float(gpd.sigma), tail_frac


def _score_evt_array(
    sorted_tr: NDArray[np.float64],
    threshold: float,
    xi: float,
    sigma: float,
    tail_frac: float,
    test_scores: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Map an array of scores to calibrated tail exceedance p-values and surprise bits."""
    te = np.asarray(test_scores, dtype=np.float64)
    probs = np.ones(te.shape[0], dtype=np.float64)
    finite_mask = np.isfinite(te)
    bulk_mask = finite_mask & (te <= threshold)
    if np.any(bulk_mask):
        ranks = np.searchsorted(sorted_tr, te[bulk_mask], side="right")
        probs[bulk_mask] = np.clip(1.0 - ranks / float(sorted_tr.size + 1), tail_frac, 1.0)

    tail_mask = finite_mask & (te > threshold)
    if np.any(tail_mask):
        y_te = te[tail_mask] - threshold
        if abs(xi) < 1e-6:
            surv = np.exp(-y_te / sigma)
        else:
            inner = np.maximum(1.0 + xi * y_te / sigma, 1e-12)
            surv = np.power(inner, -1.0 / xi)
        probs[tail_mask] = np.clip(tail_frac * surv, 1e-12, 1.0)

    bits = np.where(finite_mask, -np.log2(np.maximum(probs, 1e-12)), 0.0)
    return probs, bits


def _evt_inv_prob(
    sorted_tr: NDArray[np.float64],
    threshold: float,
    xi: float,
    sigma: float,
    tail_frac: float,
    p_target: float,
) -> float:
    """Invert the calibrated EVT survival function ``P(X > z) = p_target``."""
    if p_target >= tail_frac:
        return float(np.quantile(sorted_tr, 1.0 - p_target))
    ratio = max(p_target / max(tail_frac, 1e-12), 1e-12)
    if abs(xi) < 1e-6:
        return float(threshold - sigma * math.log(ratio))
    return float(threshold + (sigma / xi) * (ratio ** (-xi) - 1.0))


def evt_calibrate_scores(
    train_scores: NDArray[np.float64],
    test_scores: NDArray[np.float64],
    *,
    threshold_quantile: float = 0.95,
) -> EVTAnomalyResult:
    """Fit a GPD tail to training anomaly scores and map test scores to calibrated p-values."""
    tr, u, xi, sigma, tail_frac = _fit_evt_window(train_scores, threshold_quantile)
    te = np.asarray(test_scores, dtype=np.float64)
    probs, bits = _score_evt_array(tr, u, xi, sigma, tail_frac, te)

    thresholds = {
        "p_0.05": _evt_inv_prob(tr, u, xi, sigma, tail_frac, 0.05),
        "p_0.01": _evt_inv_prob(tr, u, xi, sigma, tail_frac, 0.01),
        "p_0.001": _evt_inv_prob(tr, u, xi, sigma, tail_frac, 0.001),
    }
    return EVTAnomalyResult(
        threshold=u,
        xi=xi,
        sigma=sigma,
        exceedance_probs=probs,
        surprise_bits=bits,
        alarm_thresholds=thresholds,
    )


def rolling_evt_calibrate_scores(
    warmup_scores: NDArray[np.float64],
    stream_scores: NDArray[np.float64],
    *,
    threshold_quantile: float = 0.95,
    window_size: int = 500,
    refit_stride: int = 64,
    alarm_alpha: float = 0.05,
    exclude_anomalies: bool = False,
    exclude_alpha: float | None = None,
    min_consecutive_to_exclude: int = 1,
    winsorize_alpha: float | None = None,
    max_consecutive_exclusions: int | None = None,
    use_native: bool = False,
) -> EVTAnomalyResult:
    """Strictly causal rolling-window EVT calibration with optional burst-SPOT shielding."""
    warmup = _to_1d_float64(warmup_scores)
    if isinstance(stream_scores, (pa.Array, pa.ChunkedArray)):
        stream = arrow_array_to_numpy(stream_scores).astype(np.float64, copy=False).reshape(-1)
    else:
        stream = np.asarray(stream_scores, dtype=np.float64).reshape(-1)
    if warmup.size < 20:
        raise ValueError("Need at least 20 warmup scores for rolling EVT calibration")
    if window_size < 20:
        raise ValueError("window_size must be at least 20")
    if refit_stride < 1:
        raise ValueError("refit_stride must be at least 1")
    if not (0.5 <= threshold_quantile < 1.0):
        raise ValueError("threshold_quantile must lie in [0.5, 1.0)")
    if not (0.0 < alarm_alpha <= 1.0):
        raise ValueError("alarm_alpha must lie in (0.0, 1.0]")
    if exclude_alpha is not None and not (0.0 < exclude_alpha <= 1.0):
        raise ValueError("exclude_alpha must lie in (0.0, 1.0]")
    if min_consecutive_to_exclude < 1:
        raise ValueError("min_consecutive_to_exclude must be at least 1")
    if winsorize_alpha is not None and not (0.0 < winsorize_alpha <= 1.0):
        raise ValueError("winsorize_alpha must lie in (0.0, 1.0]")
    if max_consecutive_exclusions is not None and max_consecutive_exclusions < 1:
        raise ValueError("max_consecutive_exclusions must be at least 1")

    if stream.size == 0:
        return evt_calibrate_scores(warmup[-window_size:], stream, threshold_quantile=threshold_quantile)

    if use_native:
        native = rolling_evt_calibrate_native(
            pa.array(warmup, type=pa.float64()),
            pa.array(stream, type=pa.float64()),
            threshold_quantile=threshold_quantile,
            window_size=window_size,
            refit_stride=refit_stride,
            alarm_alpha=alarm_alpha,
            exclude_anomalies=exclude_anomalies,
            exclude_alpha=exclude_alpha,
            min_consecutive_to_exclude=min_consecutive_to_exclude,
            winsorize_alpha=winsorize_alpha,
            max_consecutive_exclusions=max_consecutive_exclusions,
        )
        if native is None:
            if os.environ.get("JCUBE_REQUIRE_NATIVE") == "1":
                raise RuntimeError(
                    "JCUBE_REQUIRE_NATIVE=1 is set, but jcube_rolling_evt_calibrate native library is unavailable"
                )
        else:
            alm = native["alarm_thresholds"]
            return EVTAnomalyResult(
                threshold=float(native["threshold"]),
                xi=float(native["xi"]),
                sigma=float(native["sigma"]),
                exceedance_probs=np.asarray(native["exceedance_probs"], dtype=np.float64),
                surprise_bits=np.asarray(native["surprise_bits"], dtype=np.float64),
                alarm_thresholds={
                    "p_0.05": float(alm[0.05]),
                    "p_0.01": float(alm[0.01]),
                    "p_0.001": float(alm[0.001]),
                },
            )

    has_nonfinite_stream = bool(not np.all(np.isfinite(stream)))
    if exclude_anomalies or winsorize_alpha is not None or has_nonfinite_stream:
        det = StreamingEVTDetector(
            window_size=window_size,
            refit_stride=refit_stride,
            threshold_quantile=threshold_quantile,
            alarm_alpha=alarm_alpha,
            min_warmup=20,
            exclude_anomalies=exclude_anomalies,
            exclude_alpha=exclude_alpha,
            min_consecutive_to_exclude=min_consecutive_to_exclude,
            winsorize_alpha=winsorize_alpha,
            max_consecutive_exclusions=max_consecutive_exclusions,
        )
        det.warmup(warmup)
        alerts = det.score_batch(stream)
        probs = np.fromiter((a.exceedance_prob for a in alerts), dtype=np.float64, count=len(alerts))
        bits = np.fromiter((a.surprise_bits for a in alerts), dtype=np.float64, count=len(alerts))
        if det._sorted_tr is None:
            det._fit_from_buffer()
        assert det._sorted_tr is not None
        thresholds = {
            "p_0.05": _evt_inv_prob(det._sorted_tr, det._threshold, det._xi, det._sigma, det._tail_frac, 0.05),
            "p_0.01": _evt_inv_prob(det._sorted_tr, det._threshold, det._xi, det._sigma, det._tail_frac, 0.01),
            "p_0.001": _evt_inv_prob(det._sorted_tr, det._threshold, det._xi, det._sigma, det._tail_frac, 0.001),
        }
        return EVTAnomalyResult(
            threshold=det._threshold,
            xi=det._xi,
            sigma=det._sigma,
            exceedance_probs=probs,
            surprise_bits=bits,
            alarm_thresholds=thresholds,
        )

    history = np.concatenate((warmup, stream))
    m = int(warmup.size)
    n = int(stream.size)
    probs = np.empty(n, dtype=np.float64)
    bits = np.empty(n, dtype=np.float64)
    last_res: EVTAnomalyResult | None = None

    for start in range(0, n, refit_stride):
        end = min(n, start + refit_stride)
        hi = m + start
        lo = max(0, hi - window_size)
        win = history[lo:hi]
        blk = evt_calibrate_scores(win, stream[start:end], threshold_quantile=threshold_quantile)
        probs[start:end] = blk.exceedance_probs
        bits[start:end] = blk.surprise_bits
        last_res = blk

    assert last_res is not None
    return EVTAnomalyResult(
        threshold=last_res.threshold,
        xi=last_res.xi,
        sigma=last_res.sigma,
        exceedance_probs=probs,
        surprise_bits=bits,
        alarm_thresholds=last_res.alarm_thresholds,
    )


def residualize_against_covariate(
    scores_train: NDArray[np.float64],
    covariate_train: NDArray[np.float64],
    scores_test: NDArray[np.float64],
    covariate_test: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Regress out a baseline covariate strictly on train and standardize residuals."""
    s_tr = _to_1d_float64(scores_train)
    c_tr = _to_1d_float64(covariate_train)
    s_te = _to_1d_float64(scores_test)
    c_te = _to_1d_float64(covariate_test)
    if s_tr.size != c_tr.size or s_te.size != c_te.size:
        raise ValueError("scores and covariate must have identical lengths within train and test splits")
    if s_tr.size == 0:
        raise ValueError("residualize_against_covariate requires non-empty training arrays")

    c_mean = float(np.mean(c_tr))
    s_mean = float(np.mean(s_tr))
    c_centered = c_tr - c_mean
    c_var = float(np.mean(c_centered * c_centered))
    if c_var < 1e-12:
        slope = 0.0
    else:
        slope = float(np.mean(c_centered * (s_tr - s_mean)) / c_var)
    intercept = s_mean - slope * c_mean

    r_tr = s_tr - (intercept + slope * c_tr)
    r_te = s_te - (intercept + slope * c_te)
    scale = max(float(np.std(r_tr)), 1e-9)
    return r_tr / scale, r_te / scale


@dataclass(frozen=True)
class StreamingEVTAlert:
    """Per-event online causal EVT anomaly verdict with channel and step attribution."""

    score: float
    exceedance_prob: float
    surprise_bits: float
    is_anomaly: bool
    threshold: float
    xi: float
    sigma: float
    in_warmup: bool
    n_seen: int
    channel_bits: dict[str, float] = field(default_factory=dict)
    top_channel: str | None = None
    trigger_step: int | None = None
    trigger_context: dict[str, Any] = field(default_factory=dict)


class StreamingEVTDetector:
    """Stateful online causal rolling-window EVT anomaly detector (zero lookahead)."""

    def __init__(
        self,
        *,
        window_size: int = 500,
        refit_stride: int = 64,
        threshold_quantile: float = 0.95,
        alarm_alpha: float = 0.05,
        min_warmup: int = 50,
        residualize_covariate: bool = False,
        exclude_anomalies: bool = False,
        exclude_alpha: float | None = None,
        min_consecutive_to_exclude: int = 1,
        winsorize_alpha: float | None = None,
        max_consecutive_exclusions: int | None = None,
    ) -> None:
        if window_size < 20:
            raise ValueError("window_size must be at least 20")
        if refit_stride < 1:
            raise ValueError("refit_stride must be at least 1")
        if min_warmup < 20:
            raise ValueError("min_warmup must be at least 20")
        if min_warmup > window_size:
            raise ValueError("min_warmup cannot exceed window_size")
        if not (0.5 <= threshold_quantile < 1.0):
            raise ValueError("threshold_quantile must lie in [0.5, 1.0)")
        if not (0.0 < alarm_alpha <= 1.0):
            raise ValueError("alarm_alpha must lie in (0.0, 1.0]")
        if exclude_alpha is not None and not (0.0 < exclude_alpha <= 1.0):
            raise ValueError("exclude_alpha must lie in (0.0, 1.0]")
        if min_consecutive_to_exclude < 1:
            raise ValueError("min_consecutive_to_exclude must be at least 1")
        if winsorize_alpha is not None and not (0.0 < winsorize_alpha <= 1.0):
            raise ValueError("winsorize_alpha must lie in (0.0, 1.0]")
        if max_consecutive_exclusions is not None and max_consecutive_exclusions < 1:
            raise ValueError("max_consecutive_exclusions must be at least 1")

        self.window_size = int(window_size)
        self.refit_stride = int(refit_stride)
        self.threshold_quantile = float(threshold_quantile)
        self.alarm_alpha = float(alarm_alpha)
        self.min_warmup = int(min_warmup)
        self.residualize_covariate = bool(residualize_covariate)
        self.exclude_anomalies = bool(exclude_anomalies)
        self.exclude_alpha: float | None = float(exclude_alpha) if exclude_alpha is not None else None
        self.min_consecutive_to_exclude: int = int(min_consecutive_to_exclude)
        self.winsorize_alpha: float | None = float(winsorize_alpha) if winsorize_alpha is not None else None
        self.max_consecutive_exclusions: int | None = (
            int(max_consecutive_exclusions) if max_consecutive_exclusions is not None else None
        )

        self._scores: deque[float] = deque(maxlen=self.window_size)
        self._covariates: deque[float] | None = deque(maxlen=self.window_size) if self.residualize_covariate else None
        self._n_seen: int = 0
        self._steps_since_refit: int = self.refit_stride
        self._consecutive_anomalies: int = 0
        self._consecutive_exclusions: int = 0
        self._adaptation_remaining: int = 0

        self._sorted_tr: NDArray[np.float64] | None = None
        self._threshold: float = 0.0
        self._xi: float = 0.0
        self._sigma: float = 1.0
        self._tail_frac: float = 1.0 - self.threshold_quantile
        self._cov_intercept: float = 0.0
        self._cov_slope: float = 0.0
        self._cov_scale: float = 1.0

    @classmethod
    def burst_spot(
        cls,
        *,
        window_size: int = 500,
        refit_stride: int = 64,
        threshold_quantile: float = 0.95,
        alarm_alpha: float = 0.05,
        min_warmup: int | None = None,
        residualize_covariate: bool = False,
        exclude_alpha: float = 0.02,
        min_consecutive_to_exclude: int = 3,
        winsorize_alpha: float | None = 0.01,
        max_consecutive_exclusions: int | None = None,
    ) -> StreamingEVTDetector:
        """Construct a burst-gated + winsorized SPOT detector (HYP-012).

        Avoids the finite-window hard-exclusion right-tail censoring ratchet on
        stationary streams while shielding the rolling window from multi-step
        anomaly plateaus and adapting to permanent shifts after
        ``max_consecutive_exclusions`` (defaults to ``window_size``).
        """
        cap = window_size if max_consecutive_exclusions is None else max_consecutive_exclusions
        eff_warmup = min(50, window_size) if min_warmup is None else min_warmup
        return cls(
            window_size=window_size,
            refit_stride=refit_stride,
            threshold_quantile=threshold_quantile,
            alarm_alpha=alarm_alpha,
            min_warmup=eff_warmup,
            residualize_covariate=residualize_covariate,
            exclude_anomalies=True,
            exclude_alpha=exclude_alpha,
            min_consecutive_to_exclude=min_consecutive_to_exclude,
            winsorize_alpha=winsorize_alpha,
            max_consecutive_exclusions=cap,
        )

    def _fit_from_buffer(self) -> None:
        raw = np.fromiter(self._scores, dtype=np.float64)
        if self.residualize_covariate and self._covariates is not None:
            cov = np.fromiter(self._covariates, dtype=np.float64)
            c_mean = float(np.mean(cov))
            s_mean = float(np.mean(raw))
            c_centered = cov - c_mean
            c_var = float(np.mean(c_centered * c_centered))
            slope = 0.0 if c_var < 1e-12 else float(np.mean(c_centered * (raw - s_mean)) / c_var)
            intercept = s_mean - slope * c_mean
            res = raw - (intercept + slope * cov)
            scale = max(float(np.std(res)), 1e-9)
            self._cov_intercept = intercept
            self._cov_slope = slope
            self._cov_scale = scale
            fit_arr = res / scale
        else:
            fit_arr = raw

        tr, u, xi, sigma, tail_frac = _fit_evt_window(fit_arr, self.threshold_quantile)
        self._sorted_tr = tr
        self._threshold = u
        self._xi = xi
        self._sigma = sigma
        self._tail_frac = tail_frac
        self._steps_since_refit = 0

    def warmup(
        self,
        scores: Sequence[float] | NDArray[Any],
        covariates: Sequence[float] | NDArray[Any] | None = None,
    ) -> None:
        """Load initial warmup history cleanly into the rolling ring buffer."""
        arr = np.asarray(scores, dtype=np.float64).reshape(-1)
        if self.residualize_covariate:
            if covariates is None:
                raise ValueError("covariates required during warmup when residualize_covariate=True")
            cov_arr = np.asarray(covariates, dtype=np.float64).reshape(-1)
            if cov_arr.shape[0] != arr.shape[0]:
                raise ValueError("scores and covariates must have equal length")
            for s_val, c_val in zip(arr.tolist(), cov_arr.tolist(), strict=True):
                if math.isfinite(s_val) and math.isfinite(c_val):
                    self._scores.append(float(s_val))
                    assert self._covariates is not None
                    self._covariates.append(float(c_val))
                    self._n_seen += 1
        else:
            for s_val in arr.tolist():
                if math.isfinite(s_val):
                    self._scores.append(float(s_val))
                    self._n_seen += 1

        self._steps_since_refit = self.refit_stride
        self._sorted_tr = None
        self._consecutive_anomalies = 0
        self._consecutive_exclusions = 0
        self._adaptation_remaining = 0

    def update(
        self,
        score: float,
        *,
        covariate: float | None = None,
        trigger_step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> StreamingEVTAlert:
        """Score a single event causally before pushing it into the rolling history buffer."""
        s_val = float(score)
        if self.residualize_covariate:
            if covariate is None:
                raise ValueError("covariate is required when residualize_covariate=True")
            c_val = float(covariate)
        else:
            c_val = 0.0

        ctx = dict(context) if context is not None else {}
        if not math.isfinite(s_val) or (self.residualize_covariate and not math.isfinite(c_val)):
            return StreamingEVTAlert(
                score=s_val,
                exceedance_prob=1.0,
                surprise_bits=0.0,
                is_anomaly=False,
                threshold=self._threshold,
                xi=self._xi,
                sigma=self._sigma,
                in_warmup=len(self._scores) < self.min_warmup,
                n_seen=self._n_seen,
                trigger_step=trigger_step,
                trigger_context=ctx,
            )

        if len(self._scores) < self.min_warmup:
            self._scores.append(s_val)
            if self._covariates is not None:
                self._covariates.append(c_val)
            self._n_seen += 1
            return StreamingEVTAlert(
                score=s_val,
                exceedance_prob=1.0,
                surprise_bits=0.0,
                is_anomaly=False,
                threshold=0.0,
                xi=0.0,
                sigma=1.0,
                in_warmup=True,
                n_seen=self._n_seen,
                trigger_step=trigger_step,
                trigger_context=ctx,
            )

        if self._sorted_tr is None or self._steps_since_refit >= self.refit_stride:
            self._fit_from_buffer()

        assert self._sorted_tr is not None
        eval_val = (
            (s_val - (self._cov_intercept + self._cov_slope * c_val)) / self._cov_scale
            if self.residualize_covariate
            else s_val
        )
        probs, bits = _score_evt_array(
            self._sorted_tr,
            self._threshold,
            self._xi,
            self._sigma,
            self._tail_frac,
            np.array([eval_val], dtype=np.float64),
        )
        p_val = float(probs[0])
        b_val = float(bits[0])
        is_anom = bool(p_val <= self.alarm_alpha)

        skip_push = False
        in_adaptation = False
        if self.exclude_anomalies:
            eff_alpha = self.alarm_alpha if self.exclude_alpha is None else self.exclude_alpha
            if self._adaptation_remaining > 0:
                in_adaptation = True
                skip_push = False
                self._adaptation_remaining -= 1
                self._consecutive_anomalies = 0
                self._consecutive_exclusions = 0
            elif p_val <= eff_alpha:
                self._consecutive_anomalies += 1
                if self._consecutive_anomalies >= self.min_consecutive_to_exclude:
                    if (
                        self.max_consecutive_exclusions is None
                        or self._consecutive_exclusions < self.max_consecutive_exclusions
                    ):
                        skip_push = True
                        self._consecutive_exclusions += 1
                    else:
                        in_adaptation = True
                        self._adaptation_remaining = self.window_size
                        self._consecutive_anomalies = 0
                        self._consecutive_exclusions = 0
                        skip_push = False
            else:
                self._consecutive_anomalies = 0
                self._consecutive_exclusions = 0

        self._n_seen += 1
        if not skip_push:
            push_val = s_val
            if not in_adaptation and self.winsorize_alpha is not None and p_val <= self.winsorize_alpha:
                cap_eval = _evt_inv_prob(
                    self._sorted_tr,
                    self._threshold,
                    self._xi,
                    self._sigma,
                    self._tail_frac,
                    self.winsorize_alpha,
                )
                if self.residualize_covariate:
                    cap_raw = self._cov_intercept + self._cov_slope * c_val + cap_eval * self._cov_scale
                    push_val = min(s_val, cap_raw)
                else:
                    push_val = min(s_val, cap_eval)
            self._scores.append(push_val)
            if self._covariates is not None:
                self._covariates.append(c_val)
            self._steps_since_refit += 1

        return StreamingEVTAlert(
            score=eval_val,
            exceedance_prob=p_val,
            surprise_bits=b_val,
            is_anomaly=is_anom,
            threshold=self._threshold,
            xi=self._xi,
            sigma=self._sigma,
            in_warmup=False,
            n_seen=self._n_seen,
            trigger_step=trigger_step,
            trigger_context=ctx,
        )

    def score_batch(
        self,
        scores: Sequence[float] | NDArray[Any],
        covariates: Sequence[float] | NDArray[Any] | None = None,
    ) -> list[StreamingEVTAlert]:
        """Sequentially score a stream chunk while maintaining causal order."""
        arr = np.asarray(scores, dtype=np.float64).reshape(-1)
        if self.residualize_covariate:
            if covariates is None:
                raise ValueError("covariates required when residualize_covariate=True")
            cov_arr = np.asarray(covariates, dtype=np.float64).reshape(-1)
            if cov_arr.shape[0] != arr.shape[0]:
                raise ValueError("scores and covariates must have equal length")
            return [
                self.update(s_val, covariate=c_val, trigger_step=idx)
                for idx, (s_val, c_val) in enumerate(zip(arr.tolist(), cov_arr.tolist(), strict=True))
            ]
        return [self.update(s_val, trigger_step=idx) for idx, s_val in enumerate(arr.tolist())]

    def state_dict(self) -> dict[str, Any]:
        """Serialize detector ring buffers and active fit parameters to JSON-safe state."""
        return {
            "window_size": self.window_size,
            "refit_stride": self.refit_stride,
            "threshold_quantile": self.threshold_quantile,
            "alarm_alpha": self.alarm_alpha,
            "min_warmup": self.min_warmup,
            "residualize_covariate": self.residualize_covariate,
            "exclude_anomalies": self.exclude_anomalies,
            "exclude_alpha": self.exclude_alpha,
            "min_consecutive_to_exclude": self.min_consecutive_to_exclude,
            "winsorize_alpha": self.winsorize_alpha,
            "max_consecutive_exclusions": self.max_consecutive_exclusions,
            "consecutive_anomalies": self._consecutive_anomalies,
            "consecutive_exclusions": self._consecutive_exclusions,
            "adaptation_remaining": self._adaptation_remaining,
            "scores": list(self._scores),
            "covariates": list(self._covariates) if self._covariates is not None else None,
            "sorted_tr": self._sorted_tr.tolist() if self._sorted_tr is not None else None,
            "n_seen": self._n_seen,
            "steps_since_refit": self._steps_since_refit,
            "threshold": self._threshold,
            "xi": self._xi,
            "sigma": self._sigma,
            "tail_frac": self._tail_frac,
            "cov_intercept": self._cov_intercept,
            "cov_slope": self._cov_slope,
            "cov_scale": self._cov_scale,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore detector ring buffers and exact fitted window cache."""
        window_size = int(state["window_size"])
        refit_stride = int(state["refit_stride"])
        threshold_quantile = float(state["threshold_quantile"])
        alarm_alpha = float(state["alarm_alpha"])
        min_warmup = int(state["min_warmup"])
        saved_ex_alpha = state.get("exclude_alpha")
        exclude_alpha = float(saved_ex_alpha) if saved_ex_alpha is not None else None
        min_consec = int(state.get("min_consecutive_to_exclude", 1))
        saved_win_alpha = state.get("winsorize_alpha")
        winsorize_alpha = float(saved_win_alpha) if saved_win_alpha is not None else None
        saved_max_ex = state.get("max_consecutive_exclusions")
        max_consec = int(saved_max_ex) if saved_max_ex is not None else None

        if window_size < 20:
            raise ValueError("window_size must be at least 20")
        if refit_stride < 1:
            raise ValueError("refit_stride must be at least 1")
        if min_warmup < 20 or min_warmup > window_size:
            raise ValueError("min_warmup must lie in [20, window_size]")
        if not (0.5 <= threshold_quantile < 1.0):
            raise ValueError("threshold_quantile must lie in [0.5, 1.0)")
        if not (0.0 < alarm_alpha <= 1.0):
            raise ValueError("alarm_alpha must lie in (0.0, 1.0]")
        if exclude_alpha is not None and not (0.0 < exclude_alpha <= 1.0):
            raise ValueError("exclude_alpha must lie in (0.0, 1.0]")
        if min_consec < 1:
            raise ValueError("min_consecutive_to_exclude must be at least 1")
        if winsorize_alpha is not None and not (0.0 < winsorize_alpha <= 1.0):
            raise ValueError("winsorize_alpha must lie in (0.0, 1.0]")
        if max_consec is not None and max_consec < 1:
            raise ValueError("max_consecutive_exclusions must be at least 1")

        self.window_size = window_size
        self.refit_stride = refit_stride
        self.threshold_quantile = threshold_quantile
        self.alarm_alpha = alarm_alpha
        self.min_warmup = min_warmup
        self.residualize_covariate = bool(state["residualize_covariate"])
        self.exclude_anomalies = bool(state.get("exclude_anomalies", False))
        self.exclude_alpha = exclude_alpha
        self.min_consecutive_to_exclude = min_consec
        self.winsorize_alpha = winsorize_alpha
        self.max_consecutive_exclusions = max_consec
        self._consecutive_exclusions = max(0, int(state.get("consecutive_exclusions", 0)))
        self._consecutive_anomalies = max(0, int(state.get("consecutive_anomalies", self._consecutive_exclusions)))
        self._adaptation_remaining = max(0, int(state.get("adaptation_remaining", 0)))

        self._scores = deque((float(v) for v in state["scores"]), maxlen=self.window_size)
        covs = state.get("covariates")
        self._covariates = (
            deque((float(v) for v in covs), maxlen=self.window_size)
            if self.residualize_covariate and covs is not None
            else (deque(maxlen=self.window_size) if self.residualize_covariate else None)
        )
        saved_sorted_tr = state.get("sorted_tr")
        self._sorted_tr = np.asarray(saved_sorted_tr, dtype=np.float64) if saved_sorted_tr is not None else None
        self._n_seen = int(state["n_seen"])
        self._steps_since_refit = int(state["steps_since_refit"])
        self._threshold = float(state["threshold"])
        self._xi = float(state["xi"])
        self._sigma = float(state["sigma"])
        self._tail_frac = float(state["tail_frac"])
        self._cov_intercept = float(state["cov_intercept"])
        self._cov_slope = float(state["cov_slope"])
        self._cov_scale = float(state["cov_scale"])


class MultiChannelEVTDetector:
    """Multi-channel causal rolling EVT detector with weighted routing and attribution."""

    def __init__(
        self,
        channels: Sequence[str],
        *,
        weights: dict[str, float] | None = None,
        residualize_channels: Sequence[str] = (),
        window_size: int = 500,
        refit_stride: int = 64,
        threshold_quantile: float = 0.95,
        alarm_alpha: float = 0.05,
        min_warmup: int = 50,
        exclude_anomalies: bool = False,
        exclude_alpha: float | None = None,
        min_consecutive_to_exclude: int = 1,
        winsorize_alpha: float | None = None,
        max_consecutive_exclusions: int | None = None,
    ) -> None:
        if not channels:
            raise ValueError("MultiChannelEVTDetector requires at least one channel")
        self.channels = [str(ch) for ch in channels]
        raw_w = {ch: float(weights.get(ch, 1.0)) if weights is not None else 1.0 for ch in self.channels}
        w_sum = sum(max(v, 0.0) for v in raw_w.values())
        if w_sum <= 0.0:
            self.weights = {ch: 1.0 / float(len(self.channels)) for ch in self.channels}
        else:
            self.weights = {ch: max(raw_w[ch], 0.0) / w_sum for ch in self.channels}

        resid_set = set(residualize_channels)
        self._detectors: dict[str, StreamingEVTDetector] = {
            ch: StreamingEVTDetector(
                window_size=window_size,
                refit_stride=refit_stride,
                threshold_quantile=threshold_quantile,
                alarm_alpha=alarm_alpha,
                min_warmup=min_warmup,
                residualize_covariate=(ch in resid_set),
                exclude_anomalies=exclude_anomalies,
                exclude_alpha=exclude_alpha,
                min_consecutive_to_exclude=min_consecutive_to_exclude,
                winsorize_alpha=winsorize_alpha,
                max_consecutive_exclusions=max_consecutive_exclusions,
            )
            for ch in self.channels
        }
        self._composite = StreamingEVTDetector(
            window_size=window_size,
            refit_stride=refit_stride,
            threshold_quantile=threshold_quantile,
            alarm_alpha=alarm_alpha,
            min_warmup=min_warmup,
            residualize_covariate=False,
            exclude_anomalies=exclude_anomalies,
            exclude_alpha=exclude_alpha,
            min_consecutive_to_exclude=min_consecutive_to_exclude,
            winsorize_alpha=winsorize_alpha,
            max_consecutive_exclusions=max_consecutive_exclusions,
        )

    @classmethod
    def burst_spot(
        cls,
        channels: Sequence[str],
        *,
        weights: dict[str, float] | None = None,
        residualize_channels: Sequence[str] = (),
        window_size: int = 500,
        refit_stride: int = 64,
        threshold_quantile: float = 0.95,
        alarm_alpha: float = 0.05,
        min_warmup: int | None = None,
        exclude_alpha: float = 0.02,
        min_consecutive_to_exclude: int = 3,
        winsorize_alpha: float | None = 0.01,
        max_consecutive_exclusions: int | None = None,
    ) -> MultiChannelEVTDetector:
        """Construct a multi-channel burst-gated + winsorized SPOT detector (HYP-012)."""
        cap = window_size if max_consecutive_exclusions is None else max_consecutive_exclusions
        eff_warmup = min(50, window_size) if min_warmup is None else min_warmup
        return cls(
            channels=channels,
            weights=weights,
            residualize_channels=residualize_channels,
            window_size=window_size,
            refit_stride=refit_stride,
            threshold_quantile=threshold_quantile,
            alarm_alpha=alarm_alpha,
            min_warmup=eff_warmup,
            exclude_anomalies=True,
            exclude_alpha=exclude_alpha,
            min_consecutive_to_exclude=min_consecutive_to_exclude,
            winsorize_alpha=winsorize_alpha,
            max_consecutive_exclusions=cap,
        )

    def warmup(
        self,
        channel_scores: dict[str, Sequence[float] | NDArray[Any]],
        covariates: Sequence[float] | NDArray[Any] | None = None,
    ) -> None:
        """Warm up per-channel and composite causal EVT ring buffers cleanly."""
        missing = [ch for ch in self.channels if ch not in channel_scores]
        if missing:
            raise ValueError(f"Missing warmup channels: {missing}")
        n = len(channel_scores[self.channels[0]])
        for ch in self.channels[1:]:
            if len(channel_scores[ch]) != n:
                raise ValueError("All channels must have identical warmup length")
        for ch in self.channels:
            det = self._detectors[ch]
            det.warmup(channel_scores[ch], covariates=covariates if det.residualize_covariate else None)

        # Replay within warmup window to populate composite surprise buffer strictly causally once past min_warmup
        comp_warmup: list[float] = []
        min_w = self._composite.min_warmup
        if n >= min_w:
            # Fit initial channel stats on first min_w points to seed composite buffer
            tmp_dets = {
                ch: StreamingEVTDetector(
                    window_size=self._detectors[ch].window_size,
                    refit_stride=self._detectors[ch].refit_stride,
                    threshold_quantile=self._detectors[ch].threshold_quantile,
                    alarm_alpha=self._detectors[ch].alarm_alpha,
                    min_warmup=min_w,
                    residualize_covariate=self._detectors[ch].residualize_covariate,
                    exclude_anomalies=self._detectors[ch].exclude_anomalies,
                    exclude_alpha=self._detectors[ch].exclude_alpha,
                    min_consecutive_to_exclude=self._detectors[ch].min_consecutive_to_exclude,
                    winsorize_alpha=self._detectors[ch].winsorize_alpha,
                    max_consecutive_exclusions=self._detectors[ch].max_consecutive_exclusions,
                )
                for ch in self.channels
            }
            for ch in self.channels:
                d_tmp = tmp_dets[ch]
                d_tmp.warmup(
                    np.asarray(channel_scores[ch], dtype=np.float64)[:min_w],
                    covariates=np.asarray(covariates, dtype=np.float64)[:min_w]
                    if (d_tmp.residualize_covariate and covariates is not None)
                    else None,
                )
            for idx in range(min_w, n):
                c_val = float(covariates[idx]) if covariates is not None else None
                w_sum = 0.0
                for ch in self.channels:
                    al = tmp_dets[ch].update(float(channel_scores[ch][idx]), covariate=c_val)
                    w_sum += self.weights[ch] * al.surprise_bits
                comp_warmup.append(w_sum)
        if len(comp_warmup) >= min_w:
            self._composite.warmup(comp_warmup)

    def update(
        self,
        channel_scores: dict[str, float],
        *,
        covariate: float | None = None,
        trigger_step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> StreamingEVTAlert:
        """Score a multi-channel observation causally and identify the dominant channel."""
        channel_bits: dict[str, float] = {}
        weighted_sum = 0.0
        any_warmup = False
        top_ch: str | None = None
        top_contrib = -1.0
        for ch in self.channels:
            val = float(channel_scores[ch])
            det = self._detectors[ch]
            al = det.update(
                val,
                covariate=covariate if det.residualize_covariate else None,
                trigger_step=trigger_step,
                context=context,
            )
            channel_bits[ch] = al.surprise_bits
            contrib = self.weights[ch] * al.surprise_bits
            weighted_sum += contrib
            if al.in_warmup:
                any_warmup = True
            if contrib > top_contrib:
                top_contrib = contrib
                top_ch = ch

        ctx = dict(context) if context is not None else {}
        if any_warmup:
            return StreamingEVTAlert(
                score=weighted_sum,
                exceedance_prob=1.0,
                surprise_bits=0.0,
                is_anomaly=False,
                threshold=0.0,
                xi=0.0,
                sigma=1.0,
                in_warmup=True,
                n_seen=self._detectors[self.channels[0]]._n_seen,
                channel_bits=channel_bits,
                top_channel=top_ch,
                trigger_step=trigger_step,
                trigger_context=ctx,
            )

        comp_alert = self._composite.update(weighted_sum, trigger_step=trigger_step, context=ctx)
        if comp_alert.in_warmup:
            # Cold-start composite: use max weighted channel bits and Bonferroni-bounded prob until composite matures
            n_ch = float(len(self.channels))
            probs_est = []
            for ch in self.channels:
                det = self._detectors[ch]
                if det._sorted_tr is not None:
                    # recover approx p from bits
                    probs_est.append(min(1.0, 2.0 ** (-channel_bits[ch])))
            min_p = min(probs_est) if probs_est else 1.0
            p_fallback = float(min(1.0, max(1e-12, min_p * n_ch)))
            b_fallback = float(-math.log2(max(p_fallback, 1e-12)))
            return StreamingEVTAlert(
                score=weighted_sum,
                exceedance_prob=p_fallback,
                surprise_bits=b_fallback,
                is_anomaly=bool(p_fallback <= self._composite.alarm_alpha),
                threshold=comp_alert.threshold,
                xi=comp_alert.xi,
                sigma=comp_alert.sigma,
                in_warmup=False,
                n_seen=self._detectors[self.channels[0]]._n_seen,
                channel_bits=channel_bits,
                top_channel=top_ch,
                trigger_step=trigger_step,
                trigger_context=ctx,
            )

        return StreamingEVTAlert(
            score=weighted_sum,
            exceedance_prob=comp_alert.exceedance_prob,
            surprise_bits=comp_alert.surprise_bits,
            is_anomaly=comp_alert.is_anomaly,
            threshold=comp_alert.threshold,
            xi=comp_alert.xi,
            sigma=comp_alert.sigma,
            in_warmup=False,
            n_seen=self._detectors[self.channels[0]]._n_seen,
            channel_bits=channel_bits,
            top_channel=top_ch,
            trigger_step=trigger_step,
            trigger_context=ctx,
        )


def fit_evt_ensemble(
    channel_scores_train: dict[str, NDArray[np.float64]],
    channel_scores_test: dict[str, NDArray[np.float64]],
    y_train_extreme: NDArray[Any] | Sequence[float] | None = None,
    *,
    threshold_quantile: float = 0.95,
    l2: float = 1.0,
) -> EVTEnsembleResult:
    """Calibrate per-channel EVT surprise bits and learn non-negative outcome weights on the probe split."""
    if not channel_scores_train:
        raise ValueError("channel_scores_train must contain at least one channel")
    names = list(channel_scores_train.keys())
    if set(channel_scores_test.keys()) != set(names):
        raise ValueError("channel_scores_train and channel_scores_test must have identical channel keys")

    channel_evts: dict[str, EVTAnomalyResult] = {}
    tr_cols: list[NDArray[np.float64]] = []
    te_cols: list[NDArray[np.float64]] = []
    for name in names:
        tr_s = np.asarray(channel_scores_train[name], dtype=np.float64)
        te_s = np.asarray(channel_scores_test[name], dtype=np.float64)
        evt_tr = evt_calibrate_scores(tr_s, tr_s, threshold_quantile=threshold_quantile)
        evt_te = evt_calibrate_scores(tr_s, te_s, threshold_quantile=threshold_quantile)
        channel_evts[name] = evt_te
        tr_cols.append(evt_tr.surprise_bits)
        te_cols.append(evt_te.surprise_bits)

    x_tr = np.column_stack(tr_cols)
    x_te = np.column_stack(te_cols)
    k = len(names)
    weights = np.full(k, 1.0 / float(k), dtype=np.float64)

    if y_train_extreme is not None:
        y_bin = (np.asarray(y_train_extreme, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
        if y_bin.shape[0] != x_tr.shape[0]:
            raise ValueError(f"y_train_extreme length ({y_bin.shape[0]}) != train scores ({x_tr.shape[0]})")
        pos_rate = float(y_bin.mean())
        if 0.0 < pos_rate < 1.0:
            mu = x_tr.mean(axis=0)
            sd = np.maximum(x_tr.std(axis=0), 1e-6)
            z_tr = (x_tr - mu) / sd
            pos_w = min(20.0, (1.0 - pos_rate) / pos_rate)
            sample_w = np.where(y_bin > 0.5, pos_w, 1.0)
            sample_w = sample_w / float(sample_w.mean())

            w = np.zeros(k, dtype=np.float64)
            b = math.log(0.5 / 0.5)
            step = 0.15
            for _ in range(400):
                logits = np.clip(z_tr @ w + b, -25.0, 25.0)
                probs = 1.0 / (1.0 + np.exp(-logits))
                err = sample_w * (probs - y_bin)
                grad_w = (z_tr.T @ err) / float(z_tr.shape[0]) + l2 * w
                grad_b = float(err.mean())
                w = np.maximum(0.0, w - step * grad_w)
                b -= step * grad_b
            w_sum = float(w.sum())
            if w_sum > 1e-9:
                weights = w / w_sum

    train_comb = x_tr @ weights
    test_comb = x_te @ weights
    evt_comb = evt_calibrate_scores(train_comb, test_comb, threshold_quantile=threshold_quantile)
    return EVTEnsembleResult(
        weights={name: float(w) for name, w in zip(names, weights, strict=True)},
        evt=evt_comb,
        channel_evts=channel_evts,
        train_combined_bits=train_comb,
        test_combined_bits=test_comb,
    )


def compute_surprise_trajectory(
    encoder: Any,
    schema: Any,
    tokens: Tensor,
    dts: Tensor,
    pad_id: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute per-admission max surprise, mean surprise, and spike step from fast-weight residuals."""
    _require_torch()
    mask = tokens != pad_id
    vocab_size = int(schema.codebook.token_emb.shape[0])
    safe_tokens = tokens.clamp(min=0, max=vocab_size - 1)
    valid_f = mask.unsqueeze(-1).float()

    e = schema.codebook.token_emb[safe_tokens] * valid_f
    k = schema.codebook.keys[safe_tokens] * valid_f
    v = schema.codebook.values[safe_tokens] * valid_f
    dt_eff = dts * schema.codebook.decay_rates[safe_tokens]

    batch_size, seq_len = tokens.shape
    state = encoder.memory.init_state(batch_size, tokens.device, e.dtype)
    rates = F.softplus(encoder.memory.log_decay).unsqueeze(0)

    surprises = torch.zeros(batch_size, seq_len, device=tokens.device, dtype=e.dtype)
    with torch.inference_mode():
        for t in range(seq_len):
            valid_t = mask[:, t]
            decay = torch.exp(-dt_eff[:, t].clamp(min=0.0).unsqueeze(-1) * rates)
            decayed = state * decay.unsqueeze(-1)
            pred_v = torch.einsum("bkv,bk->bv", decayed, k[:, t])
            res_norm = (v[:, t] - pred_v).norm(dim=-1)
            surprises[:, t] = torch.where(valid_t, res_norm, torch.zeros_like(res_norm))
            state = encoder.memory.step(state, e[:, t], k[:, t], v[:, t], dt_eff[:, t], valid_t)

    # Ignore step 0 when computing post-init surprise if sequence has >=2 events; fallback to step 0 if length==1.
    if seq_len > 1:
        post_mask = mask.clone()
        has_later = mask[:, 1:].any(dim=1)
        post_mask[:, 0] = ~has_later & mask[:, 0]
    else:
        post_mask = mask

    masked_surprises = torch.where(post_mask, surprises, torch.full_like(surprises, -1.0))
    max_surprise, spike_step = masked_surprises.max(dim=1)
    max_surprise = max_surprise.clamp(min=0.0)
    mean_surprise = (surprises * post_mask.float()).sum(dim=1) / post_mask.float().sum(dim=1).clamp(min=1.0)
    return max_surprise, mean_surprise, spike_step


def spherical_knn_anomaly_scores(
    train_z: NDArray[np.float64],
    test_z: NDArray[np.float64],
    *,
    k: int = 15,
    chunk_size: int = 1024,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute mean top-k cosine distance on normalized embeddings ``(N, D)`` in bounded-memory chunks."""
    tr = np.asarray(train_z, dtype=np.float64)
    te = np.asarray(test_z, dtype=np.float64)
    tr_norm = tr / np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-12)
    te_norm = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-12)
    k_eff = max(1, min(k, tr_norm.shape[0] - 1))

    def score_against(queries: NDArray[np.float64], *, exclude_self: bool) -> NDArray[np.float64]:
        out = np.empty(queries.shape[0], dtype=np.float64)
        for start in range(0, queries.shape[0], chunk_size):
            end = min(queries.shape[0], start + chunk_size)
            sims = queries[start:end] @ tr_norm.T  # (B, N_train)
            if exclude_self:
                rows = np.arange(end - start)
                cols = np.arange(start, end)
                sims[rows, cols] = -2.0
            top_k = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
            out[start:end] = 1.0 - top_k.mean(axis=1)
        return out

    return score_against(tr_norm, exclude_self=True), score_against(te_norm, exclude_self=False)


class ConditionalGPDHead:
    """Empirical-Bayes shrunk POT-JEPA tail head anchored to marginal Grimshaw GPD MLE."""

    def __init__(
        self,
        in_dim: int,
        threshold: float,
        y_scale: float,
        center: NDArray[np.float64],
        scale: NDArray[np.float64],
        hidden_dim: int = 32,
        *,
        base_logit: float = 0.0,
        base_sigma: float | None = None,
        base_xi: float = 0.25,
        base_quantiles: tuple[float, float, float] | None = None,
        max_log_sigma_delta: float = 0.75,
        max_xi_delta: float = 0.08,
        dropout: float = 0.25,
    ) -> None:
        _require_torch()
        self.threshold = float(threshold)
        self.y_scale = float(max(y_scale, 1.0))
        self.center = center.astype(np.float64)
        self.scale = scale.astype(np.float64)
        self.base_logit = float(base_logit)
        self.base_sigma = float(max(base_sigma if base_sigma is not None else self.y_scale, 1e-6))
        self.base_xi = float(np.clip(base_xi, 0.02, 0.90))
        self.base_quantiles = (
            base_quantiles
            if base_quantiles is not None
            else (
                0.5 * self.y_scale,
                max(self.threshold, self.y_scale),
                max(2.0 * self.threshold, 2.0 * self.y_scale),
            )
        )
        self.max_log_sigma_delta = float(max_log_sigma_delta)
        self.max_xi_delta = float(max_xi_delta)
        self.exceed_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        exc_out = self.exceed_net[-1]
        if isinstance(exc_out, nn.Linear):
            nn.init.zeros_(exc_out.weight)
            nn.init.zeros_(exc_out.bias)

        self.tail_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        tail_out = self.tail_net[-1]
        if isinstance(tail_out, nn.Linear):
            nn.init.zeros_(tail_out.weight)
            nn.init.zeros_(tail_out.bias)

        self.gpd_net = nn.Linear(in_dim, 2)
        nn.init.zeros_(self.gpd_net.weight)
        nn.init.zeros_(self.gpd_net.bias)
        self.tail_alpha: float = 1.0

    def _transform_x(self, x: NDArray[np.float64]) -> Tensor:
        clipped = np.clip((np.asarray(x, dtype=np.float64) - self.center) / self.scale, -10.0, 10.0)
        return torch.from_numpy(clipped.astype(np.float32))

    def predict(self, x: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        """Return exceedance prob, GPD shape/scale, conditional shadow mean, quantiles, and expected tail excess."""
        _require_torch()
        self.exceed_net.eval()
        self.tail_net.eval()
        self.gpd_net.eval()
        xt = self._transform_x(x)
        with torch.inference_mode():
            raw_logit = self.exceed_net(xt).squeeze(-1).double().numpy()
            raw_q = self.tail_net(xt).double().numpy()
            raw_gpd = self.gpd_net(xt).double().numpy()

        exceed_prob = 1.0 / (1.0 + np.exp(-np.clip(self.base_logit + raw_logit, -30.0, 30.0)))
        log_sigma_delta = self.max_log_sigma_delta * np.tanh(self.tail_alpha * raw_gpd[:, 0])
        sigma = self.base_sigma * np.exp(log_sigma_delta)
        xi = np.clip(self.base_xi + self.max_xi_delta * np.tanh(self.tail_alpha * raw_gpd[:, 1]), 0.02, 0.90)
        shadow_mean = self.threshold + sigma / (1.0 - xi)
        expected_tail_excess = exceed_prob * (shadow_mean - self.threshold)

        bq50, bq90, bq99 = self.base_quantiles
        q50 = np.maximum(bq50 + raw_q[:, 0] * self.y_scale, 0.0)
        q90 = np.maximum(bq90 + raw_q[:, 1] * self.y_scale, q50)
        q99 = np.maximum(bq99 + raw_q[:, 2] * self.y_scale, q90)
        return {
            "exceed_prob": exceed_prob,
            "sigma": sigma,
            "xi": xi,
            "conditional_shadow_mean": shadow_mean,
            "expected_tail_excess": expected_tail_excess,
            "q50": q50,
            "q90": q90,
            "q99": q99,
        }


def fit_conditional_gpd_head(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    *,
    threshold_quantile: float = 0.90,
    hidden_dim: int = 32,
    epochs: int = 120,
    lr: float = 1e-2,
    l2: float = 0.1,
    tail_shrinkage: float = 1.5,
    quantile_shrinkage: float = 0.25,
    max_log_sigma_delta: float = 0.75,
    max_xi_delta: float = 0.08,
    dropout: float = 0.25,
    seed: int = 42,
) -> ConditionalGPDHead:
    """Fit an Empirical-Bayes ConditionalGPDHead anchored to marginal Grimshaw GPD MLE."""
    _require_torch()
    torch.manual_seed(seed)
    x_arr = np.asarray(x_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    u = float(np.quantile(y_arr, threshold_quantile))
    y_scale = max(float(np.median(y_arr[y_arr > 0.0])) if np.any(y_arr > 0.0) else 1.0, 1.0)

    center = np.median(x_arr, axis=0)
    iqr = np.quantile(x_arr, 0.75, axis=0) - np.quantile(x_arr, 0.25, axis=0)
    std = np.std(x_arr, axis=0)
    scale = np.where(iqr > 1e-6, iqr, np.where(std > 1e-6, std, 1.0))

    exc_mask = y_arr > u
    exc_raw = y_arr[exc_mask] - u
    pos_rate = float(np.clip(np.mean(exc_mask), 1e-3, 1.0 - 1e-3))
    base_logit = float(math.log(pos_rate / (1.0 - pos_rate)))
    if exc_raw.size >= 5:
        marg = fit_gpd_mle(exc_raw, threshold=u, tail_fraction=pos_rate)
        base_xi = float(np.clip(marg.xi, 0.02, 0.85))
        base_sigma = float(max(marg.sigma, 1e-3 * y_scale))
    else:
        base_xi = 0.25
        base_sigma = float(y_scale)
    base_quantiles = (
        float(np.quantile(y_arr, 0.50)),
        float(np.quantile(y_arr, 0.90)),
        float(np.quantile(y_arr, 0.99)),
    )

    head = ConditionalGPDHead(
        in_dim=x_arr.shape[1],
        threshold=u,
        y_scale=y_scale,
        center=center,
        scale=scale,
        hidden_dim=hidden_dim,
        base_logit=base_logit,
        base_sigma=base_sigma,
        base_xi=base_xi,
        base_quantiles=base_quantiles,
        max_log_sigma_delta=max_log_sigma_delta,
        max_xi_delta=max_xi_delta,
        dropout=dropout,
    )
    xt = head._transform_x(x_arr)
    y_scaled = torch.from_numpy((y_arr / y_scale).astype(np.float32))
    bq_scaled = torch.tensor([q / y_scale for q in base_quantiles], dtype=torch.float32).unsqueeze(0)
    exceed_t = torch.from_numpy(exc_mask.astype(np.float32))
    exc_y_ratio = torch.from_numpy((exc_raw / base_sigma).astype(np.float32))
    exc_idx = torch.from_numpy(np.flatnonzero(exc_mask).astype(np.int64))

    exceed_params = list(head.exceed_net.parameters())
    tail_params = list(head.tail_net.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": exceed_params, "lr": lr, "weight_decay": 0.25},
            {"params": tail_params, "lr": lr, "weight_decay": l2},
        ]
    )
    taus = (0.50, 0.90, 0.99)
    log_base_sigma = math.log(base_sigma)
    n_obs = float(max(x_arr.shape[0], 1))

    head.exceed_net.train()
    head.tail_net.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        raw_logit = head.exceed_net(xt).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(head.base_logit + raw_logit, exceed_t)
        exc_l2 = (0.05 / n_obs) * sum(p.pow(2).sum() for p in exceed_params)

        raw_q = head.tail_net(xt)
        q_pred = bq_scaled + raw_q
        pinball = raw_q.new_tensor(0.0)
        for q_idx, tau in enumerate(taus):
            err = y_scaled - q_pred[:, q_idx]
            pinball = pinball + torch.maximum(tau * err, (tau - 1.0) * err).mean()

        q_pen = quantile_shrinkage * raw_q.pow(2).mean()
        loss = 2.0 * bce + exc_l2 + 0.5 * pinball + q_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(exceed_params + tail_params, 2.0)
        optimizer.step()

    def _fit_gpd_linear(layer: nn.Linear, x_sub: Tensor, y_sub: Tensor, l2_weight: float) -> None:
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        gpd_opt = torch.optim.AdamW(layer.parameters(), lr=lr, weight_decay=0.0)
        layer.train()
        n_sub = float(max(int(x_sub.shape[0]), 1))
        for _ in range(epochs):
            gpd_opt.zero_grad()
            raw = layer(x_sub)
            ls_delta = max_log_sigma_delta * torch.tanh(raw[:, 0])
            sigma_rel = torch.exp(ls_delta)
            xi_val = (base_xi + max_xi_delta * torch.tanh(raw[:, 1])).clamp(0.02, 0.90)
            nll = (log_base_sigma + ls_delta + (1.0 + 1.0 / xi_val) * torch.log1p(xi_val * y_sub / sigma_rel)).mean()
            reg = (l2_weight / n_sub) * layer.weight.pow(2).sum() + 0.5 * tail_shrinkage * raw.pow(2).mean()
            (nll + reg).backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters(), 2.0)
            gpd_opt.step()
        layer.eval()

    n_exc = int(exc_y_ratio.numel())
    dof = float(x_arr.shape[1]) / float(max(n_exc, 1))
    gpd_l2 = 0.5 + 2.0 * dof
    if n_exc >= 12:
        x_exc = xt[exc_idx]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_exc)
        cut = min(n_exc - 2, max(8, int(0.8 * n_exc)))
        tr_idx = torch.from_numpy(perm[:cut].astype(np.int64))
        va_np = perm[cut:]

        probe_lin = nn.Linear(x_arr.shape[1], 2)
        _fit_gpd_linear(probe_lin, x_exc[tr_idx], exc_y_ratio[tr_idx], gpd_l2)
        with torch.inference_mode():
            raw_va = probe_lin(x_exc[torch.from_numpy(va_np.astype(np.int64))]).double().numpy()
        y_va = exc_y_ratio[torch.from_numpy(va_np.astype(np.int64))].double().numpy()

        best_alpha = 0.0
        best_nll = float("inf")
        for alpha in (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
            ls_va = max_log_sigma_delta * np.tanh(alpha * raw_va[:, 0])
            sr_va = np.exp(ls_va)
            xi_va = np.clip(base_xi + max_xi_delta * np.tanh(alpha * raw_va[:, 1]), 0.02, 0.90)
            nll_va = float(np.mean(log_base_sigma + ls_va + (1.0 + 1.0 / xi_va) * np.log1p(xi_va * y_va / sr_va)))
            if nll_va < best_nll - 1e-6:
                best_nll = nll_va
                best_alpha = float(alpha)

        _fit_gpd_linear(head.gpd_net, x_exc, exc_y_ratio, gpd_l2)
        head.tail_alpha = best_alpha
    else:
        head.tail_alpha = 0.0

    head.exceed_net.eval()
    head.tail_net.eval()
    head.gpd_net.eval()
    return head
