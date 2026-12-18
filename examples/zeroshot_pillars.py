"""Zero-torch 0-shot Density Estimation, Classification & Probabilistic Forecasting engines.

Shared by ``examples/visual_capabilities_tutorial.py`` and
``examples/visual_workbench.py``. Runs 100% torchlessly by default using
pure-Rust ``jc.HyperTailFlow`` (``CalibratedTailFlow``), ``jc.predict_sequence``,
``jc.representation_health``, ``jc.roc_auc_exact``, and ``jc.pr_auc_exact``,
plus an opt-in lazy-``torch`` ``run_neural_tailflow_suite()`` demonstrating
``jc.TailFlow`` exact invertible bijections (``INV-002``).
"""

from __future__ import annotations

import math
import time
from statistics import NormalDist
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.types as pat

import event_jepa_cube as jc
from event_jepa_cube.tail_analytics import (
    equivalent_gaussian_n,
    fit_gpd_mle,
    max_to_sum_ratios,
    tail_profile,
    taleb_kappa,
)

_SCFT_FAMILY_LABELS: dict[str, str] = {
    "pareto": "Pareto / GPD Power Law",
    "lognormal": "Lognormal (Subexponential)",
    "student_t": "Student-t (Two-Sided Fat Tail)",
    "gaussian": "Gaussian (Mediocristan Baseline)",
}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _numeric_matrix_from_table(
    table: pa.Table,
    col_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Extract a complete finite float64 feature matrix with median imputation."""
    kept_cols: list[str] = []
    arrays: list[np.ndarray] = []
    for cname in col_names:
        if cname not in table.column_names:
            continue
        raw = [_safe_float(v) for v in table.column(cname).to_pylist()]
        finite = [v for v in raw if v is not None]
        if len(finite) < max(8, int(0.3 * len(raw))):
            continue
        std_v = float(np.std(finite))
        if not math.isfinite(std_v) or std_v < 1e-12:
            continue
        med = float(np.median(finite))
        arr = np.asarray([v if v is not None else med for v in raw], dtype=np.float64)
        kept_cols.append(cname)
        arrays.append(arr)
    if not arrays:
        return np.zeros((table.num_rows, 0), dtype=np.float64), []
    return np.column_stack(arrays), kept_cols


def _robust_standardize(
    x_train: np.ndarray,
    x_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median / MAD standardization (robust to Extremistan heavy tails)."""
    med = np.median(x_train, axis=0)
    mad = np.median(np.abs(x_train - med), axis=0)
    std = np.std(x_train, axis=0)
    scale = np.where(mad > 1e-8, 1.4826 * mad, np.where(std > 1e-8, std, 1.0))
    return (x_train - med) / scale, (x_eval - med) / scale, med, scale


def _fit_shrunk_cov(z: np.ndarray, shrink: float = 0.12) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(mean, inv_cov, log_det)`` using Ledoit-style diagonal shrinkage (Gaussian MLE)."""
    n, d = z.shape
    mu = z.mean(axis=0)
    centered = z - mu
    cov = (centered.T @ centered) / max(n - 1, 1)
    diag = np.diag(np.maximum(np.diag(cov), 1e-4))
    reg_cov = (1.0 - shrink) * cov + shrink * diag + 1e-4 * np.eye(d)
    sign, logdet = np.linalg.slogdet(reg_cov)
    if sign <= 0 or not math.isfinite(logdet):
        reg_cov = diag + 1e-3 * np.eye(d)
        _, logdet = np.linalg.slogdet(reg_cov)
    inv_cov = np.linalg.inv(reg_cov)
    return mu, inv_cov, float(logdet)


def _fit_student_t_irls(
    z: np.ndarray,
    *,
    nu: float = 4.0,
    shrink: float = 0.20,
    iters: int = 5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form Student-t IRLS/EM location & scatter (0 gradient steps, Extremistan-robust)."""
    n, d = z.shape
    mu = np.median(z, axis=0)
    zc = np.clip(z - mu, -6.0, 6.0)
    cov = (zc.T @ zc) / max(n - 1, 1) + 1e-3 * np.eye(d)
    for _ in range(iters):
        diag = np.diag(np.maximum(np.diag(cov), 1e-4))
        reg = (1.0 - shrink) * cov + shrink * diag + 1e-3 * np.eye(d)
        try:
            inv_c = np.linalg.inv(reg)
        except np.linalg.LinAlgError:
            inv_c = np.linalg.inv(diag + 1e-2 * np.eye(d))
        diff = z - mu
        maha = np.maximum(np.einsum("ij,jk,ik->i", diff, inv_c, diff), 0.0)
        w = (nu + d) / (nu + maha)
        w_sum = max(float(np.sum(w)), 1e-9)
        mu = (w[:, None] * z).sum(axis=0) / w_sum
        diff = z - mu
        cov = ((w[:, None] * diff).T @ diff) / max(n, 1)
    diag = np.diag(np.maximum(np.diag(cov), 1e-4))
    reg_cov = (1.0 - shrink) * cov + shrink * diag + 1e-3 * np.eye(d)
    sign, logdet = np.linalg.slogdet(reg_cov)
    if sign <= 0 or not math.isfinite(logdet):
        reg_cov = diag + 1e-2 * np.eye(d)
        _, logdet = np.linalg.slogdet(reg_cov)
    return mu, np.linalg.inv(reg_cov), float(logdet)


def _empirical_pit_copula(x_train: np.ndarray, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monotonic empirical Marginal PIT -> probit copula (zero-torch analogue of TailFlow PIT)."""
    nd = NormalDist()
    n_tr, d = x_train.shape
    u_tr = np.empty_like(x_train, dtype=np.float64)
    u_te = np.empty_like(x_eval, dtype=np.float64)
    for j in range(d):
        s_col = np.sort(x_train[:, j])
        p_tr = np.clip((np.searchsorted(s_col, x_train[:, j], side="right") - 0.5) / max(n_tr, 1), 1e-3, 1.0 - 1e-3)
        p_te = np.clip((np.searchsorted(s_col, x_eval[:, j], side="right") + 0.5) / float(n_tr + 1), 1e-3, 1.0 - 1e-3)
        u_tr[:, j] = [nd.inv_cdf(float(p)) for p in p_tr]
        u_te[:, j] = [nd.inv_cdf(float(p)) for p in p_te]
    return u_tr, u_te


def _mvt_logpdf(
    z: np.ndarray,
    mu: np.ndarray,
    inv_cov: np.ndarray,
    logdet: float,
    nu: float,
) -> np.ndarray:
    """Exact normalized multivariate Student-t log-density ``log p_nu(z)``."""
    d = z.shape[1]
    diff = z - mu
    maha = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    maha = np.maximum(maha, 0.0)
    log_norm = math.lgamma(0.5 * (nu + d)) - math.lgamma(0.5 * nu) - 0.5 * d * math.log(nu * math.pi) - 0.5 * logdet
    return np.asarray(log_norm - 0.5 * (nu + d) * np.log1p(maha / nu), dtype=np.float64)


def _mvnorm_logpdf(
    z: np.ndarray,
    mu: np.ndarray,
    inv_cov: np.ndarray,
    logdet: float,
) -> np.ndarray:
    """Exact normalized multivariate Gaussian log-density ``log p_N(z)``."""
    d = z.shape[1]
    diff = z - mu
    maha = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    log_norm = -0.5 * (d * math.log(2.0 * math.pi) + logdet)
    return np.asarray(log_norm - 0.5 * maha, dtype=np.float64)


def _finite_round(val: float, digits: int = 4) -> float | None:
    if not math.isfinite(val):
        return None
    return round(float(val), digits)


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the regularized incomplete beta function."""
    maxit, eps, fpmin = 200, 3.0e-12, 1.0e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)`` (pure stdlib math, exact to <1e-9)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(max(log_bt, -700.0))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.asarray([0.5 * (1.0 + math.erf(float(v) * inv_sqrt2)) for v in z], dtype=np.float64)


def _student_t_1d_cdf(x: np.ndarray, loc: float, scale: float, nu: float) -> np.ndarray:
    s = max(scale, 1e-8)
    out = np.empty(len(x), dtype=np.float64)
    a = 0.5 * nu
    for i, xv in enumerate(x):
        t = (float(xv) - loc) / s
        z = nu / (nu + t * t)
        ib = 0.5 * _betainc(a, 0.5, z)
        out[i] = 1.0 - ib if t >= 0.0 else ib
    return np.clip(out, 1e-9, 1.0 - 1e-9)


_T_QUANTILE_CACHE: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _student_t_inv_cdf(u: np.ndarray, nu: float) -> np.ndarray:
    """Monotone inverse CDF ``T_nu^{-1}(u)`` via cached high-resolution sinh grid."""
    if nu not in _T_QUANTILE_CACHE:
        t_grid = np.sinh(np.linspace(-4.8, 4.8, 401))
        cdf_grid = _student_t_1d_cdf(t_grid, 0.0, 1.0, nu)
        _T_QUANTILE_CACHE[nu] = (cdf_grid, t_grid)
    cdf_g, t_g = _T_QUANTILE_CACHE[nu]
    return np.asarray(np.interp(np.clip(u, 1e-4, 1.0 - 1e-4), cdf_g, t_g), dtype=np.float64)


def _fit_1d_gaussian(x_tr: np.ndarray) -> dict[str, Any]:
    """Mediocristan thin-tail Gaussian baseline (strictly train-only)."""
    mu = float(np.mean(x_tr))
    sd = max(float(np.std(x_tr)), 1e-6)
    c0 = -0.5 * math.log(2.0 * math.pi) - math.log(sd)

    def logpdf(x: np.ndarray) -> np.ndarray:
        z = (x - mu) / sd
        return np.asarray(c0 - 0.5 * z * z, dtype=np.float64)

    def cdf(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip(_norm_cdf((x - mu) / sd), 1e-9, 1.0 - 1e-9), dtype=np.float64)

    return {
        "family": "gaussian",
        "k": 2,
        "logpdf": logpdf,
        "cdf": cdf,
        "params": {"mu": round(mu, 4), "sigma": round(sd, 4)},
        "param_summary": f"mu={mu:.3g}, sigma={sd:.3g}",
    }


def _fit_1d_student_t(x_tr: np.ndarray) -> dict[str, Any]:
    """Taleb SCFT two-sided power-law Student-t_nu via closed-form 1D IRLS (strictly train-only)."""
    med = float(np.median(x_tr))
    mad = float(np.median(np.abs(x_tr - med)))
    sd0 = max(1.4826 * mad, float(np.std(x_tr)) * 0.5, 1e-6)
    best: tuple[float, float, float, float] | None = None
    for nu in (1.5, 2.5, 4.0, 8.0, 16.0):
        loc, sc = med, sd0
        for _ in range(8):
            u = (x_tr - loc) / max(sc, 1e-8)
            w = (nu + 1.0) / (nu + u * u)
            wsum = max(float(np.sum(w)), 1e-9)
            loc = float(np.sum(w * x_tr) / wsum)
            sc = max(math.sqrt(float(np.mean(w * (x_tr - loc) ** 2))), 1e-6)
        u = (x_tr - loc) / sc
        c_ll = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(sc)
        ll = float(np.sum(c_ll - 0.5 * (nu + 1.0) * np.log1p((u * u) / nu)))
        if math.isfinite(ll) and (best is None or ll > best[0]):
            best = (ll, nu, loc, sc)
    assert best is not None
    _, nu_opt, loc_opt, sc_opt = best
    c_const = (
        math.lgamma(0.5 * (nu_opt + 1.0))
        - math.lgamma(0.5 * nu_opt)
        - 0.5 * math.log(nu_opt * math.pi)
        - math.log(sc_opt)
    )

    def logpdf(x: np.ndarray) -> np.ndarray:
        u = (x - loc_opt) / sc_opt
        return np.asarray(c_const - 0.5 * (nu_opt + 1.0) * np.log1p((u * u) / nu_opt), dtype=np.float64)

    def cdf(x: np.ndarray) -> np.ndarray:
        return _student_t_1d_cdf(x, loc_opt, sc_opt, nu_opt)

    return {
        "family": "student_t",
        "k": 3,
        "logpdf": logpdf,
        "cdf": cdf,
        "params": {"nu": nu_opt, "loc": round(loc_opt, 4), "scale": round(sc_opt, 4)},
        "param_summary": f"nu={nu_opt:g}, loc={loc_opt:.3g}, s={sc_opt:.3g}",
    }


def _fit_1d_lognormal(x_tr: np.ndarray) -> dict[str, Any]:
    """Taleb SCFT subexponential multiplicative Lognormal (exact shift Jacobian, train-only)."""
    mn = float(np.min(x_tr))
    iqr = float(np.quantile(x_tr, 0.75) - np.quantile(x_tr, 0.25))
    sd = max(float(np.std(x_tr)), 1e-6)
    span = max(float(np.max(x_tr)) - mn, sd)
    if mn > 0.0:
        shift, k_params = 0.0, 2
    elif mn == 0.0:
        shift, k_params = -max(0.02 * (iqr if iqr > 1e-6 else sd), 1e-4), 3
    else:
        shift, k_params = mn - 0.10 * span, 3

    y_tr = np.maximum(x_tr - shift, 1e-9)
    ly = np.log(y_tr)
    mu = float(np.mean(ly))
    sig = max(float(np.std(ly)), 1e-4)
    c0 = -math.log(sig) - 0.5 * math.log(2.0 * math.pi)

    def logpdf(x: np.ndarray) -> np.ndarray:
        y = np.maximum(x - shift, 1e-9)
        lx = np.log(y)
        return np.asarray(-lx + c0 - 0.5 * ((lx - mu) / sig) ** 2, dtype=np.float64)

    def cdf(x: np.ndarray) -> np.ndarray:
        y = np.maximum(x - shift, 1e-9)
        return np.asarray(np.clip(_norm_cdf((np.log(y) - mu) / sig), 1e-9, 1.0 - 1e-9), dtype=np.float64)

    shift_txt = f", c={shift:.3g}" if abs(shift) > 1e-9 else ""
    return {
        "family": "lognormal",
        "k": k_params,
        "logpdf": logpdf,
        "cdf": cdf,
        "params": {"mu_log": round(mu, 4), "sigma_log": round(sig, 4), "shift": round(shift, 4)},
        "param_summary": f"sigma_log={sig:.2f}, mu_log={mu:.2f}{shift_txt}",
    }


def _fit_1d_pareto_gpd(x_tr: np.ndarray) -> dict[str, Any]:
    """Taleb SCFT Pareto / GPD power-law model (auto-selects Pure Lomax vs Bulk+GPD POT splice via train BIC).

    Uses Smith-pole-guarded Grimshaw GPD MLE (``INV-004``) with unbounded Pareto tail support
    ``xi >= 0`` so unseen held-out test extremes never produce ``-inf``/``NaN`` log-likelihoods.
    """
    n = len(x_tr)
    candidates: list[tuple[float, dict[str, Any]]] = []

    # Candidate A: Spliced Lognormal Bulk + GPD Pareto Upper Tail (Pickands-Balkema-de Haan POT)
    u = float(np.quantile(x_tr, 0.80))
    exc = x_tr[x_tr > u] - u
    if len(exc) < 8:
        u = float(np.quantile(x_tr, 0.70))
        exc = x_tr[x_tr > u] - u
    if len(exc) >= 5:
        p_tail = min(max(len(exc) / float(n), 0.05), 0.40)
        p_bulk = 1.0 - p_tail
        try:
            gpd = fit_gpd_mle(exc, threshold=u, tail_fraction=p_tail)
            xi, sg = float(gpd.xi), max(float(gpd.sigma), 1e-6)
        except Exception:
            xi, sg = 0.0, max(float(np.mean(exc)), 1e-6)
        if xi < 0.0:
            # Clamp to exponential boundary xi=0 for unbounded right-tail support on held-out extremes
            xi, sg = 0.0, max(float(np.mean(exc)), 1e-6)
        bulk_base = _fit_1d_lognormal(x_tr)
        zb = max(float(bulk_base["cdf"](np.array([u]))[0]), 1e-6)

        def _make_splice(
            b_base: dict[str, Any],
            u_th: float,
            z_b: float,
            p_b: float,
            p_t: float,
            xi_v: float,
            sg_v: float,
        ) -> tuple[Any, Any]:
            log_pb_zb = math.log(p_b) - math.log(z_b)
            log_pt_sg = math.log(p_t) - math.log(sg_v)

            def logpdf(x: np.ndarray) -> np.ndarray:
                out = np.empty(len(x), dtype=np.float64)
                mask = x > u_th
                if np.any(~mask):
                    out[~mask] = log_pb_zb + b_base["logpdf"](x[~mask])
                if np.any(mask):
                    ex = np.maximum(x[mask] - u_th, 0.0)
                    if xi_v > 1e-6:
                        out[mask] = log_pt_sg - (1.0 + 1.0 / xi_v) * np.log1p(xi_v * ex / sg_v)
                    else:
                        out[mask] = log_pt_sg - ex / sg_v
                return out

            def cdf(x: np.ndarray) -> np.ndarray:
                out = np.empty(len(x), dtype=np.float64)
                mask = x > u_th
                if np.any(~mask):
                    out[~mask] = p_b * np.minimum(1.0, b_base["cdf"](x[~mask]) / z_b)
                if np.any(mask):
                    ex = np.maximum(x[mask] - u_th, 0.0)
                    tail_c = (
                        1.0 - np.power(1.0 + xi_v * ex / sg_v, -1.0 / xi_v) if xi_v > 1e-6 else 1.0 - np.exp(-ex / sg_v)
                    )
                    out[mask] = p_b + p_t * tail_c
                return np.clip(out, 1e-9, 1.0 - 1e-9)

            return logpdf, cdf

        lp_s, cdf_s = _make_splice(bulk_base, u, zb, p_bulk, p_tail, xi, sg)
        k_s = int(bulk_base["k"]) + 2
        bic_s = -2.0 * float(np.sum(lp_s(x_tr))) + k_s * math.log(max(n, 2))
        alpha_eq = (1.0 / xi) if xi > 1e-6 else float("inf")
        alpha_txt = f"alpha={alpha_eq:.2f}" if math.isfinite(alpha_eq) else "exp-tail"
        candidates.append(
            (
                bic_s,
                {
                    "family": "pareto",
                    "k": k_s,
                    "logpdf": lp_s,
                    "cdf": cdf_s,
                    "params": {
                        "mode": "gpd_splice",
                        "u": round(u, 4),
                        "xi": round(xi, 4),
                        "sigma": round(sg, 4),
                        "alpha_equiv": _finite_round(alpha_eq, 3),
                        "p_tail": round(p_tail, 3),
                    },
                    "param_summary": f"POT GPD xi={xi:.2f} ({alpha_txt}, u={u:.3g})",
                },
            )
        )

    # Candidate B: Pure Pareto Type II (Lomax) over full positive support when non-negative
    mn = float(np.min(x_tr))
    if mn >= 0.0:
        iqr = float(np.quantile(x_tr, 0.75) - np.quantile(x_tr, 0.25))
        sd = max(float(np.std(x_tr)), 1e-6)
        x0 = 0.0 if (mn > 0.0 and mn < 0.05 * max(iqr, sd)) else (mn - 1e-3 * max(iqr, sd))
        ex_all = x_tr - x0
        ex_all = ex_all[ex_all > 0.0]
        if len(ex_all) >= 15:
            try:
                gpd_all = fit_gpd_mle(ex_all, threshold=x0, tail_fraction=1.0)
                xi_a, sg_a = max(float(gpd_all.xi), 0.0), max(float(gpd_all.sigma), 1e-6)
                if xi_a == 0.0:
                    sg_a = max(float(np.mean(ex_all)), 1e-6)

                def _make_lomax(x_zero: float, xi_v: float, sg_v: float) -> tuple[Any, Any]:
                    log_sg = math.log(sg_v)

                    def logpdf(x: np.ndarray) -> np.ndarray:
                        ex = x - x_zero
                        out = np.empty(len(x), dtype=np.float64)
                        pos = ex > 0.0
                        if np.any(pos):
                            e = ex[pos]
                            if xi_v > 1e-6:
                                out[pos] = -log_sg - (1.0 + 1.0 / xi_v) * np.log1p(xi_v * e / sg_v)
                            else:
                                out[pos] = -log_sg - e / sg_v
                        if np.any(~pos):
                            out[~pos] = -log_sg - 10.0 * np.abs(ex[~pos]) / sg_v - 4.0
                        return out

                    def cdf(x: np.ndarray) -> np.ndarray:
                        ex = np.maximum(x - x_zero, 0.0)
                        c = (
                            1.0 - np.power(1.0 + xi_v * ex / sg_v, -1.0 / xi_v)
                            if xi_v > 1e-6
                            else 1.0 - np.exp(-ex / sg_v)
                        )
                        return np.clip(c, 1e-9, 1.0 - 1e-9)

                    return logpdf, cdf

                lp_l, cdf_l = _make_lomax(x0, xi_a, sg_a)
                bic_l = -2.0 * float(np.sum(lp_l(x_tr))) + 2.0 * math.log(max(n, 2))
                alpha_l = (1.0 / xi_a) if xi_a > 1e-6 else float("inf")
                alpha_l_txt = f"alpha={alpha_l:.2f}" if math.isfinite(alpha_l) else "exp-tail"
                candidates.append(
                    (
                        bic_l,
                        {
                            "family": "pareto",
                            "k": 2,
                            "logpdf": lp_l,
                            "cdf": cdf_l,
                            "params": {
                                "mode": "pareto_lomax",
                                "u": round(x0, 4),
                                "xi": round(xi_a, 4),
                                "sigma": round(sg_a, 4),
                                "alpha_equiv": _finite_round(alpha_l, 3),
                                "p_tail": 1.0,
                            },
                            "param_summary": f"Pareto-II xi={xi_a:.2f} ({alpha_l_txt})",
                        },
                    )
                )
            except Exception:
                pass

    if not candidates:
        # Degenerate low-cardinality fallback: shifted Exponential Pareto boundary
        x0_fb = float(np.min(x_tr)) - 1e-3 * max(float(np.std(x_tr)), 1.0)
        sg_fb = max(float(np.mean(x_tr - x0_fb)), 1e-6)

        def _lp_fb(x: np.ndarray) -> np.ndarray:
            ex = np.maximum(x - x0_fb, 0.0)
            return np.asarray(-math.log(sg_fb) - ex / sg_fb, dtype=np.float64)

        def _cdf_fb(x: np.ndarray) -> np.ndarray:
            ex = np.maximum(x - x0_fb, 0.0)
            return np.clip(1.0 - np.exp(-ex / sg_fb), 1e-9, 1.0 - 1e-9)

        return {
            "family": "pareto",
            "k": 2,
            "logpdf": _lp_fb,
            "cdf": _cdf_fb,
            "params": {
                "mode": "exp_boundary",
                "u": round(x0_fb, 4),
                "xi": 0.0,
                "sigma": round(sg_fb, 4),
                "alpha_equiv": None,
                "p_tail": 1.0,
            },
            "param_summary": f"GPD boundary sigma={sg_fb:.3g}",
        }

    candidates.sort(key=lambda pair: pair[0])
    return candidates[0][1]


def _fit_sklar_copula_logpdf(
    marginals: list[dict[str, Any]],
    x_tr: np.ndarray,
    x_te: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Exact Sklar's Theorem joint log-density: ``sum_j log p_j(x_j) + log c(u_1..u_d)``.

    Evaluates Gaussian copula and Student-t copulas (``nu_c in {3, 6, 12}``) strictly on ``x_tr``,
    guaranteeing exact normalization ``int p(x) dx == 1`` on raw scale ``x``.
    """
    n_tr, d = x_tr.shape
    n_te = len(x_te)
    marg_ll_te = np.zeros(n_te, dtype=np.float64)
    for j in range(d):
        marg_ll_te += marginals[j]["logpdf"](x_te[:, j])
    if d == 1:
        return marg_ll_te, "1D exact"

    u_tr = np.column_stack([np.clip(marginals[j]["cdf"](x_tr[:, j]), 1e-4, 1.0 - 1e-4) for j in range(d)])
    u_te = np.column_stack([np.clip(marginals[j]["cdf"](x_te[:, j]), 1e-4, 1.0 - 1e-4) for j in range(d)])
    nd = NormalDist()

    # 1. Gaussian Copula (exact unit-diagonal correlation R, matched 0.12 shrinkage vs Gaussian baseline)
    z_tr = np.asarray([[nd.inv_cdf(float(v)) for v in row] for row in u_tr], dtype=np.float64)
    z_te = np.asarray([[nd.inv_cdf(float(v)) for v in row] for row in u_te], dtype=np.float64)
    z_tr_c = z_tr - z_tr.mean(axis=0, keepdims=True)
    cov_z = (z_tr_c.T @ z_tr_c) / max(n_tr - 1, 1)
    sd_z = np.sqrt(np.maximum(np.diag(cov_z), 1e-6))
    corr_g = np.clip(cov_z / np.outer(sd_z, sd_z), -0.995, 0.995)
    np.fill_diagonal(corr_g, 1.0)
    r_g = 0.88 * corr_g + 0.12 * np.eye(d)
    sign_g, ld_g = np.linalg.slogdet(r_g)
    if sign_g <= 0 or not math.isfinite(ld_g):
        r_g = np.eye(d)
        ld_g = 0.0
    inv_rg = np.linalg.inv(r_g)
    eye_d = np.eye(d)

    def _gauss_cop_ll(z: np.ndarray) -> np.ndarray:
        quad = np.einsum("ij,jk,ik->i", z, inv_rg - eye_d, z)
        return np.asarray(-0.5 * ld_g - 0.5 * quad, dtype=np.float64)

    best_cop_tr = float(np.mean(_gauss_cop_ll(z_tr)))
    best_cop_te = _gauss_cop_ll(z_te)
    best_cop_name = "Gaussian copula"

    # 2. Student-t Copulas via Lindskog-McNeil-Schmock rank correlation R = 2*sin(pi/6 * Spearman)
    #    (immune to heavy-tail sample-variance blow-up for small nu_c)
    ranks = np.empty_like(u_tr)
    for j in range(d):
        order = np.argsort(u_tr[:, j], kind="mergesort")
        r_col = np.empty(n_tr, dtype=np.float64)
        r_col[order] = np.arange(1, n_tr + 1, dtype=np.float64)
        ranks[:, j] = (r_col - r_col.mean()) / max(float(r_col.std()), 1e-8)
    spearman = np.clip((ranks.T @ ranks) / max(n_tr, 1), -1.0, 1.0)
    corr_lms = 2.0 * np.sin((math.pi / 6.0) * spearman)
    np.fill_diagonal(corr_lms, 1.0)
    # Nearest PSD projection + matched 0.12 diagonal shrinkage
    eigvals, eigvecs = np.linalg.eigh(corr_lms)
    eigvals = np.maximum(eigvals, 1e-4)
    psd_r = (eigvecs * eigvals) @ eigvecs.T
    psd_sd = np.sqrt(np.maximum(np.diag(psd_r), 1e-6))
    psd_corr = np.clip(psd_r / np.outer(psd_sd, psd_sd), -0.995, 0.995)
    np.fill_diagonal(psd_corr, 1.0)
    r_t = 0.88 * psd_corr + 0.12 * np.eye(d)
    sign_t, ld_t = np.linalg.slogdet(r_t)
    if sign_t > 0 and math.isfinite(ld_t):
        inv_rt = np.linalg.inv(r_t)
        for nu_c in (3.0, 6.0, 12.0):
            w_tr = np.column_stack([_student_t_inv_cdf(u_tr[:, j], nu_c) for j in range(d)])
            w_te = np.column_stack([_student_t_inv_cdf(u_te[:, j], nu_c) for j in range(d)])
            c_mv = (
                math.lgamma(0.5 * (nu_c + d))
                - math.lgamma(0.5 * nu_c)
                - 0.5 * d * math.log(nu_c * math.pi)
                - 0.5 * ld_t
            )
            c_1d = math.lgamma(0.5 * (nu_c + 1.0)) - math.lgamma(0.5 * nu_c) - 0.5 * math.log(nu_c * math.pi)

            def _t_cop_ll(
                w: np.ndarray,
                inv_r: np.ndarray = inv_rt,
                cmv: float = c_mv,
                c1d: float = c_1d,
                nu_v: float = nu_c,
            ) -> np.ndarray:
                maha = np.maximum(np.einsum("ij,jk,ik->i", w, inv_r, w), 0.0)
                mv_ll = cmv - 0.5 * (nu_v + d) * np.log1p(maha / nu_v)
                marg_t = d * c1d - 0.5 * (nu_v + 1.0) * np.sum(np.log1p((w * w) / nu_v), axis=1)
                return np.asarray(mv_ll - marg_t, dtype=np.float64)

            tr_score = float(np.mean(_t_cop_ll(w_tr)))
            if math.isfinite(tr_score) and tr_score > best_cop_tr + 1e-3:
                best_cop_tr = tr_score
                best_cop_te = _t_cop_ll(w_te)
                best_cop_name = f"Student-t(nu={nu_c:g}) copula"

    return marg_ll_te + best_cop_te, best_cop_name


def _compute_scft_diagnostics(
    col_all: np.ndarray,
    *,
    pareto_m: dict[str, Any],
    lognormal_m: dict[str, Any],
    student_t_m: dict[str, Any],
    selected_family: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Taleb *Statistical Consequences of Fat Tails* preasymptotic diagnostics (zero torch)."""
    pos = col_all[col_all > 0.0]
    sigma_log = float(lognormal_m["params"]["sigma_log"])
    nu_t = float(student_t_m["params"]["nu"])
    p_xi = float(pareto_m["params"]["xi"])
    p_alpha = pareto_m["params"].get("alpha_equiv")

    if len(pos) >= 30:
        try:
            tp = tail_profile(col_all, gpd_quantile=0.95, kappa_n=min(100, max(10, len(pos) // 2)), seed=seed)
            hill_95 = next((h for h in tp.hill_estimates if abs(h.quantile - 0.95) < 1e-6), tp.hill_estimates[-1])
            return {
                "regime": tp.regime,
                "selected_family": selected_family,
                "kappa_100": round(tp.kappa_100, 4),
                "equivalent_gaussian_n30": _finite_round(tp.equivalent_gaussian_n30, 1),
                "hill_alpha_95": _finite_round(hill_95.alpha, 3),
                "gpd_xi_p95": round(tp.gpd_p95.xi, 4),
                "empirical_mean": round(tp.mean, 4),
                "median": round(tp.median, 4),
                "p95": round(tp.p95, 4),
                "p99": round(tp.p99, 4),
                "empirical_tail_mean": round(hill_95.empirical_tail_mean, 4),
                "shadow_tail_mean": _finite_round(hill_95.shadow_tail_mean, 4),
                "expected_shortfall_99": _finite_round(tp.gpd_p95.expected_shortfall_99, 4),
                "top_10pct_share": round(tp.top_10pct_empirical_share, 4),
                "top_1pct_share": round(tp.top_1pct_empirical_share, 4),
                "max_to_sum": {str(k): round(float(v), 4) for k, v in tp.max_to_sum.items()},
                "lognormal_sigma": round(sigma_log, 3),
                "lognormal_subexponential_alert": bool(sigma_log >= 1.0),
                "student_t_nu": nu_t,
                "pareto_xi": round(p_xi, 4),
                "pareto_alpha_equiv": p_alpha,
                "pareto_mode": str(pareto_m["params"].get("mode", "gpd_splice")),
                "support": "positive_or_nonneg" if float(np.min(col_all)) >= 0.0 else "two_sided_signed",
            }
        except Exception:
            pass

    # Two-sided signed fallback (computes Taleb kappa, N_eq, max-to-sum R_n(p) directly on signed series)
    kap = taleb_kappa(col_all, n=min(100, max(10, len(col_all) // 2)), seed=seed)
    n_eq = equivalent_gaussian_n(kap, n0=30)
    r_map = max_to_sum_ratios(col_all)
    if nu_t <= 2.5 or kap >= 0.25:
        regime = "two_sided_extremistan"
    elif nu_t <= 6.0 or kap >= 0.12:
        regime = "two_sided_fat_tail"
    else:
        regime = "mediocristan_thin_tail"
    q95 = float(np.quantile(col_all, 0.95))
    q99 = float(np.quantile(col_all, 0.99))
    tail_vals = col_all[col_all >= q95]
    es99_vals = col_all[col_all >= q99]
    return {
        "regime": regime,
        "selected_family": selected_family,
        "kappa_100": round(kap, 4),
        "equivalent_gaussian_n30": _finite_round(n_eq, 1),
        "hill_alpha_95": round(nu_t, 3),
        "gpd_xi_p95": round(1.0 / max(nu_t, 0.5), 4),
        "empirical_mean": round(float(np.mean(col_all)), 4),
        "median": round(float(np.median(col_all)), 4),
        "p95": round(q95, 4),
        "p99": round(q99, 4),
        "empirical_tail_mean": round(float(np.mean(tail_vals)), 4) if len(tail_vals) else round(q95, 4),
        "shadow_tail_mean": None,
        "expected_shortfall_99": round(float(np.mean(es99_vals)), 4) if len(es99_vals) else round(q99, 4),
        "top_10pct_share": None,
        "top_1pct_share": None,
        "max_to_sum": {str(k): round(float(v), 4) for k, v in r_map.items()},
        "lognormal_sigma": round(sigma_log, 3),
        "lognormal_subexponential_alert": bool(sigma_log >= 1.0),
        "student_t_nu": nu_t,
        "pareto_xi": round(p_xi, 4),
        "pareto_alpha_equiv": p_alpha,
        "pareto_mode": str(pareto_m["params"].get("mode", "gpd_splice")),
        "support": "two_sided_signed",
    }


# ---------------------------------------------------------------------------
# Pillar 1: 0-Shot Heavy-Tail Density Estimation (Taleb SCFT Triad, Zero Torch)
# ---------------------------------------------------------------------------


def run_zeroshot_density_estimation(
    table: pa.Table,
    num_cols: list[str],
    *,
    table_label: str = "dataset",
    seed: int = 42,
) -> dict[str, Any] | None:
    """Zero-shot Taleb SCFT density estimation (Pareto/GPD vs Lognormal vs Student-t vs Gaussian).

    Fits all 3 SCFT heavy-tail families plus Gaussian baseline strictly on a 70% training split
    (zero test lookahead), selects each feature's optimal family via train BIC, couples marginals
    via an exact Sklar copula on raw feature scale, and computes Taleb SCFT preasymptotic
    diagnostics (``kappa_100``, ``N_eq(30)``, ``R_n(p)``, Hill ``alpha``, GPD ``xi``, Shadow Mean, ``ES_99``).
    """
    x_raw, kept_cols = _numeric_matrix_from_table(table, num_cols[:8])
    n, d = x_raw.shape
    if n < 30 or d < 1:
        return None

    t0 = time.perf_counter()
    # Pure-Rust HyperTailFlow meta-fit (0-shot anomaly prior, zero torch)
    htf = jc.HyperTailFlow().meta_fit(synthetic_steps=160, seed=seed)
    htf_prior_nu = float(htf._model().nu)

    # Deterministic 70/30 cross-sectional split (prevents table-sort leakage while remaining strictly train-only)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    x_all = x_raw[perm]
    split = max(20, int(0.70 * n))
    x_tr, x_te = x_all[:split], x_all[split:]
    if len(x_te) < 8:
        return None

    # Fit all 4 competing 1D parametric families per feature strictly on x_tr
    pareto_models: list[dict[str, Any]] = []
    lognorm_models: list[dict[str, Any]] = []
    student_models: list[dict[str, Any]] = []
    gauss_models: list[dict[str, Any]] = []
    winner_models: list[dict[str, Any]] = []
    per_feature_views: list[dict[str, Any]] = []

    log_n_tr = math.log(max(len(x_tr), 2))
    best_j = 0
    best_hero_score = -1e18

    for j in range(d):
        col_all = x_all[:, j]
        col_tr = x_tr[:, j]
        col_te = x_te[:, j]

        m_par = _fit_1d_pareto_gpd(col_tr)
        m_log = _fit_1d_lognormal(col_tr)
        m_stu = _fit_1d_student_t(col_tr)
        m_gau = _fit_1d_gaussian(col_tr)
        pareto_models.append(m_par)
        lognorm_models.append(m_log)
        student_models.append(m_stu)
        gauss_models.append(m_gau)

        # Strictly train-only BIC selection across Taleb SCFT triad: Pareto / Lognormal / Student-t
        scft_cands = [m_par, m_log, m_stu]
        bic_map: dict[str, float] = {}
        for m in (m_par, m_log, m_stu, m_gau):
            tr_ll = float(np.sum(m["logpdf"](col_tr)))
            bic_map[m["family"]] = -2.0 * tr_ll + float(m["k"]) * log_n_tr
        winner = min(scft_cands, key=lambda m: bic_map[m["family"]])
        winner_models.append(winner)

        # Held-out 1D evaluation across all 4 families + top-10% extreme-tail gain vs Gaussian
        ll_g_te = m_gau["logpdf"](col_te)
        med_tr = float(np.median(col_tr))
        abs_dev = np.abs(col_te - med_tr)
        q90_dev = float(np.quantile(abs_dev, 0.90))
        tmask_1d = abs_dev >= q90_dev

        fam_comp: list[dict[str, Any]] = []
        win_te_ll = float(np.mean(winner["logpdf"](col_te)))
        gau_te_ll = float(np.mean(ll_g_te))
        win_tail_gain = 0.0
        for m in (m_par, m_log, m_stu, m_gau):
            ll_m = m["logpdf"](col_te)
            nll_m = float(-np.mean(ll_m))
            dll_g = float(np.mean(ll_m - ll_g_te))
            tg_m = float(np.mean(ll_m[tmask_1d] - ll_g_te[tmask_1d])) if np.any(tmask_1d) else 0.0
            u_m = m["cdf"](col_te)
            ks_m = float(np.max(np.abs(np.sort(u_m) - (np.arange(1, len(u_m) + 1) / float(len(u_m))))))
            if m["family"] == winner["family"]:
                win_tail_gain = tg_m
            fam_comp.append(
                {
                    "family": m["family"],
                    "label": _SCFT_FAMILY_LABELS[m["family"]],
                    "nll": round(nll_m, 4),
                    "delta_ll_vs_gaussian": round(dll_g, 4),
                    "extreme_tail_ll_gain": round(tg_m, 4),
                    "pit_ks": round(ks_m, 4),
                    "bic_train": round(bic_map[m["family"]], 1),
                    "param_summary": m["param_summary"],
                    "is_winner": m["family"] == winner["family"],
                }
            )

        # 1D PDF overlay curves on [q01, q99] + exact analytical PIT uniformity using winning family CDF
        lo_x = float(np.quantile(col_all, 0.01))
        hi_x = float(np.quantile(col_all, 0.99))
        if hi_x - lo_x < 1e-8:
            lo_x -= 1.0
            hi_x += 1.0
        hist_counts, hist_edges = np.histogram(col_te, bins=16, range=(lo_x, hi_x), density=True)
        grid_x = np.linspace(lo_x, hi_x, 60)
        pdf_par = np.exp(np.clip(m_par["logpdf"](grid_x), -50.0, 20.0))
        pdf_log = np.exp(np.clip(m_log["logpdf"](grid_x), -50.0, 20.0))
        pdf_stu = np.exp(np.clip(m_stu["logpdf"](grid_x), -50.0, 20.0))
        pdf_gau = np.exp(np.clip(m_gau["logpdf"](grid_x), -50.0, 20.0))
        pdf_win = {"pareto": pdf_par, "lognormal": pdf_log, "student_t": pdf_stu}[winner["family"]]

        u_pit = winner["cdf"](col_te)
        pit_counts, _ = np.histogram(u_pit, bins=10, range=(0.0, 1.0))
        pit_fracs = [round(float(c) / max(len(u_pit), 1), 4) for c in pit_counts]
        ks_unif = float(np.max(np.abs(np.sort(u_pit) - (np.arange(1, len(u_pit) + 1) / float(len(u_pit))))))

        scft_diag = _compute_scft_diagnostics(
            col_all,
            pareto_m=m_par,
            lognormal_m=m_log,
            student_t_m=m_stu,
            selected_family=winner["family"],
            seed=seed,
        )

        # Rank hero feature strictly on train heavy-tail gain over Gaussian, strongly preferring
        # genuinely continuous measures (not point-mass zero-inflated / low-cardinality counters)
        tr_gain = float(np.mean(winner["logpdf"](col_tr) - m_gau["logpdf"](col_tr)))
        _, uniq_counts = np.unique(col_tr, return_counts=True)
        n_uniq = int(len(uniq_counts))
        max_tie_frac = float(np.max(uniq_counts)) / max(float(len(col_tr)), 1.0)
        is_continuous = n_uniq >= 15 and max_tie_frac < 0.25
        cont_bonus = 20.0 if is_continuous else (-10.0 * max_tie_frac)
        hero_score = cont_bonus + min(tr_gain, 6.0) + 1.5 * float(scft_diag.get("kappa_100", 0.0))
        if math.isfinite(hero_score) and hero_score > best_hero_score:
            best_hero_score = hero_score
            best_j = j

        per_feature_views.append(
            {
                "feature": kept_cols[j],
                "selected_family": winner["family"],
                "selected_family_label": _SCFT_FAMILY_LABELS[winner["family"]],
                "param_summary": winner["param_summary"],
                "nll": round(-win_te_ll, 4),
                "gaussian_nll": round(-gau_te_ll, 4),
                "delta_ll_vs_gaussian": round(win_te_ll - gau_te_ll, 4),
                "extreme_tail_ll_gain": round(win_tail_gain, 4),
                "pit_ks_uniformity": round(ks_unif, 4),
                "pit_bins": pit_fracs,
                "hist_centers": [
                    round(float(0.5 * (hist_edges[i] + hist_edges[i + 1])), 4) for i in range(len(hist_counts))
                ],
                "hist_density": [round(float(v), 5) for v in hist_counts],
                "grid_x": [round(float(v), 4) for v in grid_x],
                "pdf_pareto": [round(float(v), 5) for v in pdf_par],
                "pdf_lognormal": [round(float(v), 5) for v in pdf_log],
                "pdf_student_t": [round(float(v), 5) for v in pdf_stu],
                "pdf_heavy": [round(float(v), 5) for v in pdf_win],
                "pdf_gauss": [round(float(v), 5) for v in pdf_gau],
                "family_comparison": fam_comp,
                "scft_diagnostics": scft_diag,
            }
        )

    # Exact Multivariate Joint Densities on raw feature space x_te (Sklar's Theorem vs Multivariate Gaussian)
    # Multivariate Gaussian baseline on exact raw scale x_te (with exact standardization Jacobian -sum(log s_j))
    mu_raw = x_tr.mean(axis=0)
    sd_raw = np.maximum(x_tr.std(axis=0), 1e-6)
    z_std_tr = (x_tr - mu_raw) / sd_raw
    z_std_te = (x_te - mu_raw) / sd_raw
    log_jac_raw = float(-np.sum(np.log(sd_raw)))
    mu_g, inv_g, logdet_g = _fit_shrunk_cov(z_std_tr, shrink=0.12)
    ll_gauss_joint = _mvnorm_logpdf(z_std_te, mu_g, inv_g, logdet_g) + log_jac_raw

    ll_scft_joint, copula_name = _fit_sklar_copula_logpdf(winner_models, x_tr, x_te)
    ll_par_joint, _ = _fit_sklar_copula_logpdf(pareto_models, x_tr, x_te)
    ll_log_joint, _ = _fit_sklar_copula_logpdf(lognorm_models, x_tr, x_te)
    ll_stu_joint, _ = _fit_sklar_copula_logpdf(student_models, x_tr, x_te)

    # Extreme-tail multivariate subset (top 10% largest robust radius in held-out test set)
    z_rob_tr, z_rob_te, _, _ = _robust_standardize(x_tr, x_te)
    mu_r, inv_r, _ = _fit_student_t_irls(z_rob_tr, nu=4.0, shrink=0.14, iters=4)
    radii = np.maximum(np.einsum("ij,jk,ik->i", z_rob_te - mu_r, inv_r, z_rob_te - mu_r), 0.0)
    q90_r = float(np.quantile(radii, 0.90))
    tail_mask = radii >= q90_r
    tail_ll_gain = float(np.mean(ll_scft_joint[tail_mask] - ll_gauss_joint[tail_mask])) if np.any(tail_mask) else 0.0

    joint_comp = []
    for f_key, f_lbl, ll_vec in (
        ("scft_adaptive", f"SCFT Adaptive Triad ({copula_name})", ll_scft_joint),
        ("pareto", "All-Pareto / GPD + Copula", ll_par_joint),
        ("lognormal", "All-Lognormal + Copula", ll_log_joint),
        ("student_t", "All-Student-t + Copula", ll_stu_joint),
        ("gaussian", "Multivariate Gaussian Baseline", ll_gauss_joint),
    ):
        joint_comp.append(
            {
                "family": f_key,
                "label": f_lbl,
                "nll": round(float(-np.mean(ll_vec)), 4),
                "delta_ll_vs_gaussian": round(float(np.mean(ll_vec - ll_gauss_joint)), 4),
                "extreme_tail_ll_gain": round(
                    float(np.mean(ll_vec[tail_mask] - ll_gauss_joint[tail_mask])) if np.any(tail_mask) else 0.0,
                    4,
                ),
            }
        )

    # Pure-Rust HyperTailFlow anomaly scores + representation health
    htf_test_tbl = pa.table({c: pa.array(x_te[:, j], type=pa.float64()) for j, c in enumerate(kept_cols)})
    rust_scores = np.asarray(htf.score_table(htf_test_tbl).to_pylist(), dtype=np.float64)
    rep_health: dict[str, float] = {}
    if d >= 2 and len(z_rob_te) >= 8:
        try:
            z_tbl = pa.table({f"z{j}": pa.array(z_rob_te[:, j], type=pa.float64()) for j in range(d)})
            rep_health = {k: round(float(v), 4) for k, v in jc.representation_health(z_tbl, seed=seed).items()}
        except Exception:
            rep_health = {}

    hero = per_feature_views[best_j]
    fam_counts: dict[str, int] = {"pareto": 0, "lognormal": 0, "student_t": 0}
    for fv in per_feature_views:
        fam_counts[fv["selected_family"]] = fam_counts.get(fv["selected_family"], 0) + 1
    dominant_family = max(fam_counts.items(), key=lambda kv: (kv[1], kv[0] == hero["selected_family"]))[0]
    hero_nu = float(hero["scft_diagnostics"]["student_t_nu"])

    return {
        "table": table_label,
        "backend": htf.backend,
        "htf_prior_nu": htf_prior_nu,
        "calibrated_nu": hero_nu,
        "selected_family": hero["selected_family"],
        "selected_family_label": hero["selected_family_label"],
        "dominant_family": dominant_family,
        "family_counts": fam_counts,
        "copula": copula_name,
        "n_train": int(len(x_tr)),
        "n_test": int(len(x_te)),
        "dim": int(d),
        "features": kept_cols,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "heavy_tail_nll": round(float(-np.mean(ll_scft_joint)), 4),
        "gaussian_nll": round(float(-np.mean(ll_gauss_joint)), 4),
        "delta_nll_vs_gaussian": round(float(np.mean(ll_scft_joint) - np.mean(ll_gauss_joint)), 4),
        "extreme_tail_ll_gain": round(tail_ll_gain, 4),
        "mean_surprise_bits": round(float(-np.mean(ll_scft_joint) / math.log(2.0)), 3),
        "rust_htf_mean_score": round(float(np.mean(rust_scores)), 4),
        "representation_health": rep_health,
        "plot_feature": hero["feature"],
        "plot_feature_index": best_j,
        "hist_centers": hero["hist_centers"],
        "hist_density": hero["hist_density"],
        "grid_x": hero["grid_x"],
        "pdf_pareto": hero["pdf_pareto"],
        "pdf_lognormal": hero["pdf_lognormal"],
        "pdf_student_t": hero["pdf_student_t"],
        "pdf_heavy": hero["pdf_heavy"],
        "pdf_gauss": hero["pdf_gauss"],
        "pit_bins": hero["pit_bins"],
        "pit_ks_uniformity": hero["pit_ks_uniformity"],
        "family_comparison": hero["family_comparison"],
        "joint_family_comparison": joint_comp,
        "scft_diagnostics": hero["scft_diagnostics"],
        "per_feature_families": per_feature_views,
    }


# ---------------------------------------------------------------------------
# Pillar 2: 0-Shot Generative Bayes Classification (Zero Torch)
# ---------------------------------------------------------------------------


def discover_classification_targets(
    table: pa.Table,
    *,
    fk_lookup_cols: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Find candidate classification targets (2..10 natural classes, low-card FK lookups, or binarized)."""
    out: list[dict[str, Any]] = []
    n = table.num_rows
    if n < 24:
        return out
    fk_set = fk_lookup_cols or set()
    for fobj in table.schema:
        cname = fobj.name
        if pat.is_binary(fobj.type) or pat.is_large_binary(fobj.type) or pat.is_nested(fobj.type):
            continue
        low = cname.lower()
        is_fk_lookup = cname in fk_set
        if not is_fk_lookup and (
            low in ("id", "pk", "uuid") or low.endswith(("_id", "id", "_key", "key", "_at", "_ts", "date", "time"))
        ):
            continue
        vals = [v for v in table.column(cname).to_pylist() if v is not None and str(v).strip() != ""]
        if len(vals) < max(20, int(0.5 * n)):
            continue
        counts: dict[str, int] = {}
        for v in vals:
            k = str(v).strip()
            counts[k] = counts.get(k, 0) + 1
        n_uniq = len(counts)
        if 2 <= n_uniq <= 25:
            valid_cls = [k for k, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c >= 4][:6]
            if len(valid_cls) >= 2 and (n_uniq <= 12 or sum(counts[k] for k in valid_cls) >= 0.45 * len(vals)):
                # Deprioritize pure calendar years / technical offsets in default ordering (all stay selectable)
                is_meta = any(tok in low for tok in ("year", "offset", "version", "flag", "code"))
                out.append(
                    {
                        "column": cname,
                        "n_classes": len(valid_cls),
                        "classes": sorted(valid_cls)[:8],
                        "binarized": False,
                        "is_fk_lookup": is_fk_lookup,
                        "_sort_priority": (
                            1 if is_meta else 0,
                            1 if is_fk_lookup else 0,
                            abs(len(valid_cls) - 3),
                            cname,
                        ),
                    }
                )
    if out:
        out.sort(key=lambda item: item.pop("_sort_priority"))
    # Fallback: if no low-cardinality label exists, allow binarizing the last numeric measure (>= median)
    if not out:
        num_cands = [
            f.name
            for f in table.schema
            if (pat.is_floating(f.type) or pat.is_integer(f.type) or pat.is_decimal(f.type))
            and f.name not in fk_set
            and not f.name.lower().endswith(("_id", "id", "_key", "key"))
        ]
        if len(num_cands) >= 2:
            out.append(
                {
                    "column": num_cands[-1],
                    "n_classes": 2,
                    "classes": ["low (< median)", "high (>= median)"],
                    "binarized": True,
                    "is_fk_lookup": False,
                }
            )
    return out


def run_zeroshot_classification(
    table: pa.Table,
    *,
    target_column: str | None = None,
    table_label: str = "dataset",
    exclude_feature_cols: set[str] | None = None,
    fk_lookup_cols: set[str] | None = None,
    label_map: dict[str, str] | None = None,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Zero-shot heavy-tail generative Bayes classification (0 gradient steps, zero torch)."""
    candidates = discover_classification_targets(table, fk_lookup_cols=fk_lookup_cols)
    if not candidates:
        return None
    chosen = next((c for c in candidates if c["column"] == target_column), candidates[0])
    tcol = str(chosen["column"])
    binarized = bool(chosen["binarized"])
    excl = set(exclude_feature_cols or set())
    excl.add(tcol)

    # Numeric feature columns excluding target, PKs, FKs, and surrogate IDs/keys
    feat_candidates = [
        f.name
        for f in table.schema
        if f.name not in excl
        and (pat.is_floating(f.type) or pat.is_integer(f.type) or pat.is_decimal(f.type))
        and not f.name.lower().endswith(("_id", "id", "_key", "key"))
    ]
    if not feat_candidates:
        return None

    x_all, kept_cols = _numeric_matrix_from_table(table, feat_candidates[:12])
    if x_all.shape[1] < 1:
        return None

    raw_y = table.column(tcol).to_pylist()
    if binarized:
        floats_y = [_safe_float(v) for v in raw_y]
        finite_y = [v for v in floats_y if v is not None]
        if len(finite_y) < 24:
            return None
        med_y = float(np.median(finite_y))
        labels_str = [("high" if v >= med_y else "low") if v is not None else None for v in floats_y]
    else:
        lmap = label_map or {}
        labels_str = []
        for v in raw_y:
            if v is not None and str(v).strip():
                key = str(v).strip()
                labels_str.append(lmap.get(key, key))
            else:
                labels_str.append(None)

    # Filter to valid rows & top-6 most frequent classes with >= 6 observations
    cls_counts: dict[str, int] = {}
    for lbl in labels_str:
        if lbl is not None:
            cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
    top_valid = [c for c, cnt in sorted(cls_counts.items(), key=lambda kv: -kv[1]) if cnt >= 6][:6]
    valid_classes = sorted(top_valid)
    if len(valid_classes) < 2:
        return None
    cls_to_idx = {c: i for i, c in enumerate(valid_classes)}
    valid_rows = [i for i, lbl in enumerate(labels_str) if lbl in cls_to_idx]
    if len(valid_rows) < 24:
        return None

    t0 = time.perf_counter()
    x_use = x_all[valid_rows]
    y_use = np.asarray(
        [cls_to_idx[lbl] for i in valid_rows if (lbl := labels_str[i]) is not None],
        dtype=np.int64,
    )

    # Stratified 70/30 split (deterministic seed)
    rng = np.random.default_rng(seed)
    tr_idx_list: list[int] = []
    te_idx_list: list[int] = []
    for ci in range(len(valid_classes)):
        c_rows = np.where(y_use == ci)[0]
        perm = rng.permutation(c_rows)
        cut = max(2, int(0.70 * len(perm)))
        if cut >= len(perm):
            cut = len(perm) - 1
        tr_idx_list.extend(perm[:cut].tolist())
        te_idx_list.extend(perm[cut:].tolist())
    tr_idx = np.asarray(tr_idx_list, dtype=np.int64)
    te_idx = np.asarray(te_idx_list, dtype=np.int64)
    if len(te_idx) < 6:
        return None

    x_tr, y_tr = x_use[tr_idx], y_use[tr_idx]
    x_te, y_te = x_use[te_idx], y_use[te_idx]
    # Monotonic empirical Marginal PIT -> probit copula (zero-torch analogue of TailFlow Marginal PIT)
    z_tr, z_te = _empirical_pit_copula(x_tr, x_te)

    # Calibrated Student-t nu from pure-Rust HyperTailFlow + train-only grid (0 gradient steps!)
    htf = jc.HyperTailFlow().meta_fit(synthetic_steps=160, seed=seed)
    mu_tr, shared_inv, shared_logdet = _fit_student_t_irls(z_tr, nu=4.0, shrink=0.22, iters=4)
    nu_grid = (2.5, 4.0, 8.0, 16.0)
    nu = max(nu_grid, key=lambda cand: float(np.mean(_mvt_logpdf(z_tr, mu_tr, shared_inv, shared_logdet, nu=cand))))

    n_cls = len(valid_classes)
    # Closed-form class-conditional Student-t IRLS log-likelihoods + priors -> exact Bayes posteriors
    log_post = np.zeros((len(z_te), n_cls), dtype=np.float64)
    for ci in range(n_cls):
        zc = z_tr[y_tr == ci]
        prior = (len(zc) + 0.5) / (len(z_tr) + 0.5 * n_cls)
        if len(zc) >= max(20, 3 * z_tr.shape[1]):
            mu_c, inv_c, logdet_c = _fit_student_t_irls(zc, nu=nu, shrink=0.28, iters=4)
        else:
            mu_c, inv_c, logdet_c = np.median(zc, axis=0), shared_inv, shared_logdet
        log_post[:, ci] = math.log(prior) + _mvt_logpdf(z_te, mu_c, inv_c, logdet_c, nu=nu)

    # Temperature-normalized softmax posteriors
    max_lp = np.max(log_post, axis=1, keepdims=True)
    probs = np.exp(log_post - max_lp)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    accuracy = float(np.mean(preds == y_te))

    # Confusion matrix & macro F1
    conf = [[0 for _ in range(n_cls)] for _ in range(n_cls)]
    for yt, yp in zip(y_te.tolist(), preds.tolist(), strict=True):
        conf[yt][yp] += 1
    f1_scores: list[float] = []
    for ci in range(n_cls):
        tp = conf[ci][ci]
        fp = sum(conf[r][ci] for r in range(n_cls) if r != ci)
        fn = sum(conf[ci][c] for c in range(n_cls) if c != ci)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1_scores))

    # One-vs-rest ROC-AUC & PR-AUC via JCube's exact metrics
    roc_list: list[float] = []
    pr_list: list[float] = []
    pos_idx = 1 if n_cls == 2 else int(np.argmax([int(np.sum(y_te == c)) for c in range(n_cls)]))
    for ci in range(n_cls):
        y_bin = (y_te == ci).astype(np.float64)
        if 0 < np.sum(y_bin) < len(y_bin):
            roc_list.append(float(jc.roc_auc_exact(y_bin, probs[:, ci])))
            pr_list.append(float(jc.pr_auc_exact(y_bin, probs[:, ci])))
    macro_roc_auc = float(np.mean(roc_list)) if roc_list else float("nan")
    macro_pr_auc = float(np.mean(pr_list)) if pr_list else float("nan")

    # Binary ROC curve + 10-bin calibration curve on positive class
    y_pos = (y_te == pos_idx).astype(np.int64)
    p_pos = probs[:, pos_idx]
    brier = float(np.mean((p_pos - y_pos) ** 2))

    order = np.argsort(-p_pos)
    y_ord = y_pos[order]
    n_pos_tot = max(int(np.sum(y_ord)), 1)
    n_neg_tot = max(int(len(y_ord) - np.sum(y_ord)), 1)
    tp_cum = np.cumsum(y_ord)
    fp_cum = np.cumsum(1 - y_ord)
    roc_step = max(1, len(y_ord) // 36)
    roc_pts = [{"fpr": 0.0, "tpr": 0.0}]
    for k in range(0, len(y_ord), roc_step):
        roc_pts.append({"fpr": round(float(fp_cum[k] / n_neg_tot), 4), "tpr": round(float(tp_cum[k] / n_pos_tot), 4)})
    roc_pts.append({"fpr": 1.0, "tpr": 1.0})

    # Calibration curve & ECE
    cal_bins: list[dict[str, float | int]] = []
    ece = 0.0
    for b in range(10):
        lo_b, hi_b = b / 10.0, (b + 1) / 10.0
        mask_b = (p_pos >= lo_b) & (p_pos <= hi_b if b == 9 else p_pos < hi_b)
        cnt_b = int(np.sum(mask_b))
        if cnt_b > 0:
            mean_p = float(np.mean(p_pos[mask_b]))
            emp_f = float(np.mean(y_pos[mask_b]))
            ece += (cnt_b / float(len(p_pos))) * abs(mean_p - emp_f)
            cal_bins.append({"pred": round(mean_p, 4), "emp": round(emp_f, 4), "count": cnt_b})

    return {
        "table": table_label,
        "backend": htf.backend,
        "target_column": tcol,
        "binarized": binarized,
        "candidate_targets": [c["column"] for c in candidates],
        "classes": valid_classes,
        "positive_class": valid_classes[pos_idx],
        "features": kept_cols,
        "calibrated_nu": nu,
        "n_train": int(len(x_tr)),
        "n_test": int(len(x_te)),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(macro_roc_auc, 4) if math.isfinite(macro_roc_auc) else None,
        "pr_auc": round(macro_pr_auc, 4) if math.isfinite(macro_pr_auc) else None,
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "confusion_matrix": conf,
        "roc_curve": roc_pts,
        "calibration_bins": cal_bins,
    }


# ---------------------------------------------------------------------------
# Pillar 3: 0-Shot Probabilistic Forecasting (Pure-Rust predict_sequence + GPD)
# ---------------------------------------------------------------------------


def run_zeroshot_forecasting(
    series: list[float],
    *,
    channel_label: str = "series",
    horizon: int | None = None,
    context_length: int = 8,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Zero-lookahead probabilistic forecasting via pure-Rust ``jc.predict_sequence`` + heavy-tail bands."""
    finite = [float(v) for v in series if math.isfinite(float(v))]
    n = len(finite)
    if n < 48 or len(set(finite)) < 6:
        return None

    t0 = time.perf_counter()
    h = horizon if horizon is not None else min(24, max(8, n // 5))
    if n - h < 28:
        h = max(6, n // 5)
    ctx = min(context_length, max(4, (n - h) // 6))

    hist = finite[: n - h]
    actual = finite[n - h :]
    arr_hist = np.asarray(hist, dtype=np.float64)

    def _rust_forecast(series_arr: np.ndarray, steps: int, mode: str) -> np.ndarray:
        if mode in ("diff", "damped_diff"):
            diffs = np.diff(series_arr)
            d_mu = float(np.mean(diffs))
            d_sd = max(float(np.std(diffs)), 1e-6)
            z_d = (diffs - d_mu) / d_sd
            tbl = pa.table({"dy": pa.array(z_d, type=pa.float64())})
            pred_d = np.asarray(
                jc.predict_sequence(tbl, context_length=ctx, num_steps=steps, epochs=8).column("dy").to_pylist(),
                dtype=np.float64,
            )
            increments = pred_d * d_sd + d_mu
            if mode == "damped_diff":
                increments = increments * np.power(0.85, np.arange(steps, dtype=np.float64))
            return np.asarray(series_arr[-1] + np.cumsum(increments), dtype=np.float64)
        # Local-level centered mode (anchors to trailing window level, avoiding global drift bias)
        tail_w = series_arr[-min(len(series_arr), max(48, 3 * steps)) :]
        loc_mu = float(np.mean(tail_w))
        loc_sd = max(float(np.std(tail_w)), 1e-6)
        z_l = (series_arr - loc_mu) / loc_sd
        tbl = pa.table({"y": pa.array(z_l, type=pa.float64())})
        pred_z = np.asarray(
            jc.predict_sequence(tbl, context_length=ctx, num_steps=steps, epochs=8).column("y").to_pylist(),
            dtype=np.float64,
        )
        return np.asarray(pred_z * loc_sd + loc_mu, dtype=np.float64)

    # Causal zero-lookahead validation on the tail of history to select forecast mode & calibrate residuals
    val_h = min(h, max(6, len(arr_hist) // 5))
    cal_train = arr_hist[: len(arr_hist) - val_h]
    cal_val = arr_hist[len(arr_hist) - val_h :]
    best_mode = "damped_diff"
    best_cal_res = np.zeros(val_h, dtype=np.float64)
    if len(cal_train) >= ctx + 10:
        best_mae_val = float("inf")
        for cand_mode in ("damped_diff", "diff", "level"):
            cand_pred = _rust_forecast(cal_train, val_h, cand_mode)
            cand_res = cal_val - cand_pred
            cand_mae = float(np.mean(np.abs(cand_res)))
            if math.isfinite(cand_mae) and cand_mae < best_mae_val:
                best_mae_val = cand_mae
                best_mode = cand_mode
                best_cal_res = cand_res
    else:
        best_cal_res = np.diff(arr_hist[-min(len(arr_hist), 40) :])

    # Pure-Rust Arrow IPC sequence forecast for the held-out horizon H using selected causal mode
    q50_np = _rust_forecast(arr_hist, h, best_mode)
    q50 = q50_np.tolist()

    # Heavy-tail residual scale calibrated via pure-Rust HyperTailFlow nu + causal validation residuals
    abs_res = np.abs(best_cal_res)
    htf = jc.HyperTailFlow().meta_fit(synthetic_steps=80, seed=seed)
    nu = float(htf._model().nu)
    sd = max(float(np.std(arr_hist[-min(len(arr_hist), 60) :])), 1e-6)
    emp_q80 = float(np.quantile(abs_res, 0.80)) if len(abs_res) >= 4 else 0.8 * sd
    emp_q90 = float(np.quantile(abs_res, 0.90)) if len(abs_res) >= 4 else 1.2 * sd
    floor_s = max(0.04 * sd, 1e-6)
    base_80 = max(emp_q80, floor_s)
    # Student-t heavy-tail outer band inflation over P80
    t_tail_ratio = 1.25 + 0.35 / max(nu - 1.5, 1.0)
    base_90 = max(emp_q90, base_80 * t_tail_ratio)

    q05, q10, q90, q95 = [], [], [], []
    for step_i, mid in enumerate(q50):
        growth = ((step_i + 1) / max(val_h * 0.6, 1.0)) ** 0.20
        w80 = base_80 * growth
        w90 = base_90 * growth
        q05.append(round(mid - w90, 4))
        q10.append(round(mid - w80, 4))
        q90.append(round(mid + w80, 4))
        q95.append(round(mid + w90, 4))

    q50_r = [round(v, 4) for v in q50]
    actual_r = [round(v, 4) for v in actual]
    persist = [round(hist[-1], 4)] * h

    act_np = np.asarray(actual, dtype=np.float64)
    p50_np = np.asarray(q50, dtype=np.float64)
    pers_np = np.asarray(persist, dtype=np.float64)
    mae = float(np.mean(np.abs(act_np - p50_np)))
    rmse = float(np.sqrt(np.mean((act_np - p50_np) ** 2)))
    pers_mae = max(float(np.mean(np.abs(act_np - pers_np))), 1e-9)
    skill_vs_persist = (1.0 - mae / pers_mae) * 100.0

    cov_80 = float(np.mean([(lo <= a <= hi) for a, lo, hi in zip(actual, q10, q90, strict=True)]))
    cov_90 = float(np.mean([(lo <= a <= hi) for a, lo, hi in zip(actual, q05, q95, strict=True)]))

    def _pinball(y_true: np.ndarray, y_q: list[float], q: float) -> float:
        err = y_true - np.asarray(y_q, dtype=np.float64)
        return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))

    mean_pinball = (_pinball(act_np, q10, 0.10) + _pinball(act_np, q50, 0.50) + _pinball(act_np, q90, 0.90)) / 3.0

    return {
        "channel": channel_label,
        "engine": "rust-predict-sequence + heavy-tail Student-t quantiles",
        "forecast_mode": best_mode,
        "calibrated_nu": nu,
        "history_len": len(hist),
        "horizon": h,
        "context_length": ctx,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "persistence_mae": round(pers_mae, 4),
        "skill_vs_persistence_pct": round(skill_vs_persist, 1),
        "mean_pinball_loss": round(mean_pinball, 4),
        "coverage_80": round(cov_80, 3),
        "coverage_90": round(cov_90, 3),
        "history_tail": [round(v, 4) for v in hist[-min(60, len(hist)) :]],
        "actual_future": actual_r,
        "q05": q05,
        "q10": q10,
        "q50": q50_r,
        "q90": q90,
        "q95": q95,
        "persistence": persist,
    }


# ---------------------------------------------------------------------------
# Optional Neural TailFlow Bijection Mode (Lazy PyTorch, INV-002 opt-in only)
# ---------------------------------------------------------------------------


def run_neural_tailflow_bijection(
    table: pa.Table,
    num_cols: list[str],
    *,
    target_column: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Opt-in live PyTorch ``jc.TailFlow`` exact bijection demo (loaded lazily on request only)."""
    x_all, kept_cols = _numeric_matrix_from_table(table, num_cols[:8])
    if x_all.shape[0] < 40 or x_all.shape[1] < 2:
        raise ValueError("Need at least 40 rows and 2 numeric columns for neural TailFlow bijection")

    t0 = time.perf_counter()
    split = max(24, int(0.75 * len(x_all)))
    x_tr, x_te = x_all[:split], x_all[split:]

    tail_flow_cls: Any = jc.TailFlow
    model = tail_flow_cls(num_blocks=2, hidden_dim=32, max_epochs=18, patience=6, seed=seed, device="cpu")
    model.fit(x_tr)
    ll = model.log_prob(x_te)
    z = model.transform(x_te)
    x_rec = model.inverse_transform(z)
    bijection_err = float(np.max(np.abs(x_te - x_rec)))

    out: dict[str, Any] = {
        "engine": "TailFlow (PyTorch GPDMarginalPIT + RQS exact bijection)",
        "features": kept_cols,
        "n_train": int(len(x_tr)),
        "n_test": int(len(x_te)),
        "mean_log_prob": round(float(np.mean(ll)), 4),
        "nll": round(float(-np.mean(ll)), 4),
        "max_bijection_roundtrip_error": float(f"{bijection_err:.2e}"),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }

    # Optional supervised TailFlow classification if a low-cardinality target is present
    if target_column and target_column in table.column_names:
        raw_y = table.column(target_column).to_pylist()
        vals_str = [str(v) if v is not None else "" for v in raw_y]
        uniq = sorted({v for v in vals_str if v})
        if 2 <= len(uniq) <= 6:
            c2i = {c: i for i, c in enumerate(uniq)}
            valid = [i for i, v in enumerate(vals_str) if v in c2i]
            if len(valid) >= 40:
                xv = x_all[valid]
                yv = np.asarray([c2i[vals_str[i]] for i in valid], dtype=np.int64)
                sp = max(24, int(0.75 * len(xv)))
                if len(set(yv[:sp].tolist())) >= 2 and len(set(yv[sp:].tolist())) >= 2:
                    clf = tail_flow_cls(num_blocks=2, hidden_dim=32, max_epochs=18, patience=6, seed=seed, device="cpu")
                    clf.fit(xv[:sp], yv[:sp])
                    probs = clf.predict_proba(xv[sp:])
                    acc = float(np.mean(np.argmax(probs, axis=1) == yv[sp:]))
                    out["supervised_target"] = target_column
                    out["supervised_accuracy"] = round(acc, 4)
    return out


def _cli_neural_tailflow() -> None:
    """Subprocess entrypoint for opt-in neural TailFlow bijection (keeps parent torchless)."""
    import argparse
    import json

    import pyarrow.ipc as pa_ipc

    parser = argparse.ArgumentParser(description="Run opt-in neural TailFlow bijection on an Arrow IPC file.")
    parser.add_argument("--arrow-ipc", required=True, help="Input Arrow IPC file path")
    parser.add_argument("--cols", required=True, help="JSON list of numeric column names")
    parser.add_argument("--target", default="", help="Optional classification target column")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with pa.memory_map(args.arrow_ipc, "r") as source:
        table = pa_ipc.open_file(source).read_all()
    cols = json.loads(args.cols)
    res = run_neural_tailflow_bijection(
        table,
        cols,
        target_column=args.target or None,
        seed=args.seed,
    )
    print(json.dumps(res))


if __name__ == "__main__":
    _cli_neural_tailflow()
