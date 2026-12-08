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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from .arrow_bridge import arrow_array_to_numpy

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment,misc]
    F = None  # type: ignore[assignment,misc]


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for neural tail heads and surprise trajectories")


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

    max_y = float(np.max(y))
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
    if exc.size < 5:
        u_gpd = float(pos[-min(20, n // 2) - 1])
        exc = pos[pos > u_gpd] - u_gpd
    gpd_fit = fit_gpd_mle(exc, threshold=u_gpd, tail_fraction=1.0 - gpd_quantile)

    kap = taleb_kappa(pos, n=kappa_n, seed=seed)
    n_eq = equivalent_gaussian_n(kap, n0=30)
    r_ratios = max_to_sum_ratios(pos)

    hill_95 = next((h for h in hills if abs(h.quantile - 0.95) < 1e-6), hills[-1])
    if hill_95.alpha <= 1.0:
        regime = "extremistan_infinite_mean"
    elif hill_95.alpha <= 2.0:
        regime = "extremistan_infinite_variance"
    elif hill_95.alpha <= 4.0 or kap > 0.15:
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


def evt_calibrate_scores(
    train_scores: NDArray[np.float64],
    test_scores: NDArray[np.float64],
    *,
    threshold_quantile: float = 0.95,
) -> EVTAnomalyResult:
    """Fit a GPD tail to training anomaly scores and map test scores to calibrated p-values."""
    tr = np.sort(_to_1d_float64(train_scores))
    te = np.asarray(test_scores, dtype=np.float64)
    if tr.size < 20:
        raise ValueError("Need at least 20 training scores for EVT calibration")

    u = float(np.quantile(tr, threshold_quantile))
    exc = tr[tr > u] - u
    if exc.size < 5:
        u = float(tr[-min(15, tr.size // 2) - 1])
        exc = tr[tr > u] - u
    tail_frac = float(exc.size / float(tr.size))
    gpd = fit_gpd_mle(exc, threshold=u, tail_fraction=tail_frac)

    probs = np.empty(te.shape[0], dtype=np.float64)
    bulk_mask = te <= u
    if np.any(bulk_mask):
        ranks = np.searchsorted(tr, te[bulk_mask], side="right")
        probs[bulk_mask] = np.clip(1.0 - ranks / float(tr.size + 1), tail_frac, 1.0)

    tail_mask = ~bulk_mask
    if np.any(tail_mask):
        y_te = te[tail_mask] - u
        if abs(gpd.xi) < 1e-6:
            surv = np.exp(-y_te / gpd.sigma)
        else:
            inner = np.maximum(1.0 + gpd.xi * y_te / gpd.sigma, 1e-12)
            surv = np.power(inner, -1.0 / gpd.xi)
        probs[tail_mask] = np.clip(tail_frac * surv, 1e-12, 1.0)

    bits = -np.log2(np.maximum(probs, 1e-12))

    def inv_p(p_target: float) -> float:
        if p_target >= tail_frac:
            return float(np.quantile(tr, 1.0 - p_target))
        ratio = max(p_target / max(tail_frac, 1e-12), 1e-12)
        if abs(gpd.xi) < 1e-6:
            return float(u - gpd.sigma * math.log(ratio))
        return float(u + (gpd.sigma / gpd.xi) * (ratio ** (-gpd.xi) - 1.0))

    thresholds = {
        "p_0.05": inv_p(0.05),
        "p_0.01": inv_p(0.01),
        "p_0.001": inv_p(0.001),
    }
    return EVTAnomalyResult(
        threshold=u,
        xi=gpd.xi,
        sigma=gpd.sigma,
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
) -> EVTAnomalyResult:
    """Strictly causal rolling-window EVT calibration adapting to non-stationary covariate drift."""
    warmup = _to_1d_float64(warmup_scores)
    stream = _to_1d_float64(stream_scores)
    if warmup.size < 20:
        raise ValueError("Need at least 20 warmup scores for rolling EVT calibration")
    if window_size < 20:
        raise ValueError("window_size must be at least 20")
    if refit_stride < 1:
        raise ValueError("refit_stride must be at least 1")

    if stream.size == 0:
        return evt_calibrate_scores(warmup, stream, threshold_quantile=threshold_quantile)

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
            nll = (
                log_base_sigma
                + ls_delta
                + (1.0 + 1.0 / xi_val) * torch.log1p(xi_val * y_sub / sigma_rel)
            ).mean()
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
            nll_va = float(
                np.mean(log_base_sigma + ls_va + (1.0 + 1.0 / xi_va) * np.log1p(xi_va * y_va / sr_va))
            )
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
