# MINIMAL_PYTORCH_REQUIRED: Optional PyTorch model; core package imports safely without torch.
"""TailFlow: Single-Pass Unified Heavy-Tailed Normalizing Flow for Tabular & Temporal Data.

Combines four exact probabilistic building blocks in a single forward/inverse pass:
1. ``GPDMarginalPIT`` — Semiparametric marginal CDF combining piecewise-linear smoothed KDE bulk
   with Grimshaw (1993) Generalized Pareto Distribution (GPD) tails, mapped via Probability Integral
   Transform (PIT) to a heavy-tailed Student-t_nu0 latent marginal with exact normalized Jacobian.
2. Invertible Neural Spline Flow stack (``_ActNorm`` -> ``_LULinear`` -> ``_RQSCouplingLayer``)
   using Durkan et al. monotonic rational-quadratic splines with linear identity tails outside
   ``[-tail_bound, tail_bound]``, preserving power-law tail behavior.
3. ``_StudentTMixtureBase`` — Exact multivariate Student-t Mixture (with learnable Cholesky precision
   factors and degrees of freedom nu_c > 2) enabling unconditional density estimation, exact Bayes
   posterior classification P(y=c | x), and multimodal tail covariance modeling.
4. ``_CausalTemporalContext`` — Optional zero-lookahead DLinear-style trend/seasonal + cross-channel
   location-scale conditioner for probabilistic multivariate time-series forecasting and streaming
   conditional anomaly detection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy import linalg as sp_linalg
from scipy import special as sp_special
from scipy.stats import gaussian_kde
from torch import Tensor

from .db_connectors import (
    DatabaseConnector,
    TabularArrowAdapter,
    coerce_to_arrow,
    connect,
    is_tabular_arrow_like,
)
from .tail_analytics import StreamingEVTDetector, fit_gpd_mle

FloatArray = NDArray[np.float64]


def _fit_1d_marginal(
    values: FloatArray,
    *,
    tail_quantile: float = 0.05,
    num_grid: int = 257,
) -> dict[str, Any]:
    """Fit an exact normalized 1D semiparametric KDE-bulk + GPD-tail distribution."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        v = np.zeros(8, dtype=np.float64)

    shift = float(np.mean(v))
    raw_std = float(np.std(v))
    scale = 1.0 if raw_std < 1e-12 else raw_std
    w = (v - shift) / scale

    n_unique = int(np.unique(np.round(w, 6)).size)
    w_std = float(np.std(w))

    u_l = float(np.quantile(w, tail_quantile))
    u_u = float(np.quantile(w, 1.0 - tail_quantile))
    if u_u - u_l < 1e-3:
        center = float(np.median(w))
        spread = max(float(np.std(w)), 0.5)
        u_l = center - 0.5 * spread
        u_u = center + 0.5 * spread

    # Fit upper GPD tail on positive exceedances above u_u (clamp xi >= 0 for unbounded positive density)
    exc_u = w[w > u_u] - u_u
    q_u = max(float(np.mean(w > u_u)), tail_quantile, 1e-3)
    if exc_u.size >= 8 and float(np.max(exc_u)) > 1e-6:
        try:
            gpd_u = fit_gpd_mle(exc_u, threshold=u_u, tail_fraction=q_u)
            if gpd_u.xi >= 0.0:
                xi_u = float(min(gpd_u.xi, 1.25))
                sigma_u = max(float(gpd_u.sigma), 1e-3)
            else:
                xi_u = 0.0
                sigma_u = max(float(np.mean(exc_u)), 1e-3)
        except ValueError:
            xi_u = 0.0
            sigma_u = max(float(np.mean(exc_u)), 0.1)
    else:
        xi_u = 0.0
        sigma_u = max(0.5 * w_std, 0.1)

    # Fit lower GPD tail on positive exceedances below u_l
    exc_l = u_l - w[w < u_l]
    q_l = max(float(np.mean(w < u_l)), tail_quantile, 1e-3)
    if exc_l.size >= 8 and float(np.max(exc_l)) > 1e-6:
        try:
            gpd_l = fit_gpd_mle(exc_l, threshold=0.0, tail_fraction=q_l)
            if gpd_l.xi >= 0.0:
                xi_l = float(min(gpd_l.xi, 1.25))
                sigma_l = max(float(gpd_l.sigma), 1e-3)
            else:
                xi_l = 0.0
                sigma_l = max(float(np.mean(exc_l)), 1e-3)
        except ValueError:
            xi_l = 0.0
            sigma_l = max(float(np.mean(exc_l)), 0.1)
    else:
        xi_l = 0.0
        sigma_l = max(0.5 * w_std, 0.1)

    grid_x = np.linspace(u_l, u_u, num_grid, dtype=np.float64)
    grid_p: FloatArray | None = None
    if w.size >= 8 and w_std > 1e-4 and n_unique >= 4:
        rng = np.random.default_rng(0)
        w_sub = w if w.size <= 8192 else rng.choice(w, size=8192, replace=False)
        if n_unique < 25:
            # Discrete or coarse integer column: apply adaptive smoothing bandwidth
            bw_floor = 0.18
            w_sub = w_sub + rng.normal(0.0, 0.05, size=w_sub.shape[0])
        else:
            bw_floor = 0.05
        try:
            kde = gaussian_kde(w_sub, bw_method="silverman")
            kde_bw = max(float(kde.factor), bw_floor)
            kde.set_bandwidth(bw_method=kde_bw)
            grid_p = np.asarray(kde.evaluate(grid_x), dtype=np.float64)
        except Exception:
            grid_p = None

    if grid_p is None or not np.all(np.isfinite(grid_p)):
        s_fb = max(w_std, 0.25)
        grid_p = np.exp(-0.5 * (grid_x / s_fb) ** 2) / (math.sqrt(2.0 * math.pi) * s_fb)

    grid_p = np.maximum(grid_p, 1e-6)
    dx = np.diff(grid_x)
    seg_areas = 0.5 * (grid_p[:-1] + grid_p[1:]) * dx
    z_bulk = float(np.sum(seg_areas))

    z_tot = q_l + z_bulk + q_u
    p_l = q_l / z_tot
    p_u = q_u / z_tot
    grid_f = grid_p / z_tot
    norm_seg_areas = seg_areas / z_tot
    cum_f = np.concatenate((np.array([p_l], dtype=np.float64), p_l + np.cumsum(norm_seg_areas)))
    # Enforce exact boundary alignment p_l + Z_bulk/Z_tot == 1 - p_u
    cum_f[-1] = 1.0 - p_u

    return {
        "shift": shift,
        "scale": scale,
        "u_l": u_l,
        "u_u": u_u,
        "p_l": p_l,
        "p_u": p_u,
        "xi_l": xi_l,
        "sigma_l": sigma_l,
        "xi_u": xi_u,
        "sigma_u": sigma_u,
        "grid_x": grid_x,
        "grid_f": grid_f,
        "cum_f": cum_f,
    }


def _student_t_log_const(df: float) -> float:
    """Compute log(Gamma((df+1)/2) / (sqrt(df*pi) * Gamma(df/2)))."""
    return float(math.lgamma(0.5 * (df + 1.0)) - 0.5 * math.log(df * math.pi) - math.lgamma(0.5 * df))


def _student_t_log_pdf(z: FloatArray, df: float) -> FloatArray:
    c = _student_t_log_const(df)
    return c - 0.5 * (df + 1.0) * np.log1p((z * z) / df)


def _eval_1d_marginal_cdf_logpdf(
    x_col: FloatArray,
    p: dict[str, Any],
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Evaluate exact CDF u, survival 1-u, log_u, log_1mu, and log_pdf_x for 1D input."""
    w = (x_col - float(p["shift"])) / float(p["scale"])
    log_scale = math.log(float(p["scale"]))

    u_l = float(p["u_l"])
    u_u = float(p["u_u"])
    p_l = float(p["p_l"])
    p_u = float(p["p_u"])
    xi_l = float(p["xi_l"])
    sigma_l = float(p["sigma_l"])
    xi_u = float(p["xi_u"])
    sigma_u = float(p["sigma_u"])
    grid_x: FloatArray = p["grid_x"]
    grid_f: FloatArray = p["grid_f"]
    cum_f: FloatArray = p["cum_f"]

    n = w.shape[0]
    u = np.empty(n, dtype=np.float64)
    log_u = np.empty(n, dtype=np.float64)
    log_1mu = np.empty(n, dtype=np.float64)
    log_f_w = np.empty(n, dtype=np.float64)

    lower_mask = w < u_l
    upper_mask = w > u_u
    bulk_mask = ~(lower_mask | upper_mask)

    if np.any(lower_mask):
        y_l = np.maximum(u_l - w[lower_mask], 0.0)
        if xi_l > 1e-6:
            log_base = np.log1p((xi_l / sigma_l) * y_l)
            log_surv = -(1.0 / xi_l) * log_base
            log_g = -math.log(sigma_l) - (1.0 + 1.0 / xi_l) * log_base
        else:
            log_surv = -y_l / sigma_l
            log_g = -math.log(sigma_l) - y_l / sigma_l
        lu = math.log(p_l) + log_surv
        uv = np.exp(np.maximum(lu, -700.0))
        u[lower_mask] = uv
        log_u[lower_mask] = lu
        log_1mu[lower_mask] = np.log1p(-np.minimum(uv, 1.0 - 1e-15))
        log_f_w[lower_mask] = math.log(p_l) + log_g

    if np.any(upper_mask):
        y_u = np.maximum(w[upper_mask] - u_u, 0.0)
        if xi_u > 1e-6:
            log_base = np.log1p((xi_u / sigma_u) * y_u)
            log_surv = -(1.0 / xi_u) * log_base
            log_g = -math.log(sigma_u) - (1.0 + 1.0 / xi_u) * log_base
        else:
            log_surv = -y_u / sigma_u
            log_g = -math.log(sigma_u) - y_u / sigma_u
        l1mu = math.log(p_u) + log_surv
        surv_tot = np.exp(np.maximum(l1mu, -700.0))
        uv = 1.0 - surv_tot
        u[upper_mask] = uv
        log_1mu[upper_mask] = l1mu
        log_u[upper_mask] = np.log1p(-np.minimum(surv_tot, 1.0 - 1e-15))
        log_f_w[upper_mask] = math.log(p_u) + log_g

    if np.any(bulk_mask):
        wb = np.clip(w[bulk_mask], u_l, u_u)
        idx = np.searchsorted(grid_x, wb, side="right") - 1
        idx = np.clip(idx, 0, grid_x.shape[0] - 2)
        dx = grid_x[idx + 1] - grid_x[idx]
        t = wb - grid_x[idx]
        f0 = grid_f[idx]
        f1 = grid_f[idx + 1]
        slope = (f1 - f0) / np.maximum(dx, 1e-12)
        fb = np.maximum(f0 + slope * t, 1e-12)
        ub = cum_f[idx] + f0 * t + 0.5 * slope * t * t
        ub = np.clip(ub, 1e-12, 1.0 - 1e-12)
        u[bulk_mask] = ub
        log_u[bulk_mask] = np.log(ub)
        log_1mu[bulk_mask] = np.log1p(-ub)
        log_f_w[bulk_mask] = np.log(fb)

    return u, log_u, log_1mu, log_f_w - log_scale


def _invert_1d_marginal_cdf(
    u_col: FloatArray,
    log_u_col: FloatArray | None,
    log_1mu_col: FloatArray | None,
    p: dict[str, Any],
) -> tuple[FloatArray, FloatArray]:
    """Invert exact 1D marginal CDF u -> (x, log_pdf_x)."""
    u = np.asarray(u_col, dtype=np.float64)
    u_l = float(p["u_l"])
    u_u = float(p["u_u"])
    p_l = float(p["p_l"])
    p_u = float(p["p_u"])
    xi_l = float(p["xi_l"])
    sigma_l = float(p["sigma_l"])
    xi_u = float(p["xi_u"])
    sigma_u = float(p["sigma_u"])
    grid_x: FloatArray = p["grid_x"]
    grid_f: FloatArray = p["grid_f"]
    cum_f: FloatArray = p["cum_f"]
    log_scale = math.log(float(p["scale"]))

    n = u.shape[0]
    w = np.empty(n, dtype=np.float64)
    log_f_w = np.empty(n, dtype=np.float64)

    lower_mask = u < p_l
    upper_mask = u > (1.0 - p_u)
    bulk_mask = ~(lower_mask | upper_mask)

    if np.any(lower_mask):
        if log_u_col is not None:
            lu = log_u_col[lower_mask]
        else:
            lu = np.log(np.maximum(u[lower_mask], 1e-300))
        log_q = np.minimum(lu - math.log(p_l), 0.0)
        if xi_l > 1e-6:
            y_l = (sigma_l / xi_l) * np.expm1(-xi_l * np.maximum(log_q, -50.0 / xi_l))
            log_g = -math.log(sigma_l) + (1.0 + xi_l) * log_q
        else:
            y_l = -sigma_l * log_q
            log_g = -math.log(sigma_l) + log_q
        w[lower_mask] = u_l - y_l
        log_f_w[lower_mask] = math.log(p_l) + log_g

    if np.any(upper_mask):
        if log_1mu_col is not None:
            l1mu = log_1mu_col[upper_mask]
        else:
            l1mu = np.log(np.maximum(1.0 - u[upper_mask], 1e-300))
        log_q = np.minimum(l1mu - math.log(p_u), 0.0)
        if xi_u > 1e-6:
            y_u = (sigma_u / xi_u) * np.expm1(-xi_u * np.maximum(log_q, -50.0 / xi_u))
            log_g = -math.log(sigma_u) + (1.0 + xi_u) * log_q
        else:
            y_u = -sigma_u * log_q
            log_g = -math.log(sigma_u) + log_q
        w[upper_mask] = u_u + y_u
        log_f_w[upper_mask] = math.log(p_u) + log_g

    if np.any(bulk_mask):
        ub = np.clip(u[bulk_mask], cum_f[0], cum_f[-1])
        idx = np.searchsorted(cum_f, ub, side="right") - 1
        idx = np.clip(idx, 0, cum_f.shape[0] - 2)
        dx = grid_x[idx + 1] - grid_x[idx]
        f0 = grid_f[idx]
        f1 = grid_f[idx + 1]
        slope = (f1 - f0) / np.maximum(dx, 1e-12)
        du = np.maximum(ub - cum_f[idx], 0.0)
        disc = np.sqrt(np.maximum(f0 * f0 + 2.0 * slope * du, 0.0))
        t = (2.0 * du) / np.maximum(f0 + disc, 1e-12)
        t = np.clip(t, 0.0, dx)
        w[bulk_mask] = grid_x[idx] + t
        log_f_w[bulk_mask] = np.log(np.maximum(f0 + slope * t, 1e-12))

    x_out = float(p["shift"]) + float(p["scale"]) * w
    return x_out, log_f_w - log_scale


class _PITForwardAutograd(torch.autograd.Function):
    """Differentiable bridge for GPDMarginalPIT supporting autograd Jacobian checks."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        pit: GPDMarginalPIT,
    ) -> tuple[Tensor, Tensor]:
        x_np = x.detach().cpu().numpy().astype(np.float64)
        z_np, ld_per_dim_np = pit.forward_np(x_np)
        jac_diag_np = np.exp(np.clip(ld_per_dim_np, -40.0, 40.0))
        ctx.save_for_backward(torch.as_tensor(jac_diag_np, dtype=x.dtype, device=x.device))
        z_t = torch.as_tensor(z_np, dtype=x.dtype, device=x.device)
        ld_sum_t = torch.as_tensor(ld_per_dim_np.sum(axis=-1), dtype=x.dtype, device=x.device)
        return z_t, ld_sum_t

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_z: Tensor,
        grad_ld: Tensor,
    ) -> tuple[Tensor | None, None]:
        (jac_diag,) = ctx.saved_tensors
        grad_x = grad_z * jac_diag if grad_z is not None else None
        return grad_x, None


class GPDMarginalPIT:
    """Semiparametric marginal bijection combining KDE bulk, GPD tails, and Student-t PIT."""

    def __init__(
        self,
        *,
        mode: Literal["gpd_pit", "standard"] = "gpd_pit",
        pit_df: float = 8.0,
        tail_quantile: float = 0.05,
        num_grid: int = 257,
    ) -> None:
        if mode not in ("gpd_pit", "standard"):
            raise ValueError("mode must be 'gpd_pit' or 'standard'")
        if pit_df <= 2.0:
            raise ValueError("pit_df must be > 2.0")
        if not (0.01 <= tail_quantile <= 0.25):
            raise ValueError("tail_quantile must lie in [0.01, 0.25]")
        self.mode: Literal["gpd_pit", "standard"] = mode
        self.pit_df = float(pit_df)
        self.tail_quantile = float(tail_quantile)
        self.num_grid = int(num_grid)
        self.dim: int = 0
        self._params: list[dict[str, Any]] = []
        self._std_shift: FloatArray | None = None
        self._std_scale: FloatArray | None = None

    def fit(self, x: NDArray[Any] | Tensor) -> GPDMarginalPIT:
        """Fit marginal CDF + GPD tail models independently per column on training data."""
        arr = x.detach().cpu().numpy() if isinstance(x, Tensor) else np.asarray(x)
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.ndim > 2:
            arr = arr.reshape(-1, arr.shape[-1])
        self.dim = int(arr.shape[-1])

        if self.mode == "standard":
            mu = np.nanmean(arr, axis=0)
            sd = np.maximum(np.nanstd(arr, axis=0), 1e-6)
            self._std_shift = np.where(np.isfinite(mu), mu, 0.0)
            self._std_scale = np.where(np.isfinite(sd), sd, 1.0)
            self._params = []
        else:
            self._params = [
                _fit_1d_marginal(arr[:, d], tail_quantile=self.tail_quantile, num_grid=self.num_grid)
                for d in range(self.dim)
            ]
            self._std_shift = None
            self._std_scale = None
        return self

    def _u_to_student_t(
        self,
        u: FloatArray,
        log_u: FloatArray,
        log_1mu: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Exact Student-t_nu inverse CDF with underflow-safe asymptotic extreme tail branch."""
        df = self.pit_df
        u_clip = np.clip(u, 1e-9, 1.0 - 1e-9)
        z = np.asarray(sp_special.stdtrit(df, u_clip), dtype=np.float64)

        # Asymptotic extreme tail for p < 1e-9: F_bar(z) ~ (c_nu / nu) * nu^(nu/2) * z^(-nu)
        # Note c_nu = Gamma((nu+1)/2) / (sqrt(nu*pi)*Gamma(nu/2)), so tail pref C = c_nu * nu^(nu/2 - 1)
        log_tail_pref = _student_t_log_const(df) + 0.5 * (df - 1.0) * math.log(df)

        extreme_lo = log_u < math.log(1e-9)
        if np.any(extreme_lo):
            exp_lo = np.clip((log_tail_pref - log_u[extreme_lo]) / df, -50.0, 14.0)
            z[extreme_lo] = -np.exp(exp_lo)

        extreme_hi = log_1mu < math.log(1e-9)
        if np.any(extreme_hi):
            exp_hi = np.clip((log_tail_pref - log_1mu[extreme_hi]) / df, -50.0, 14.0)
            z[extreme_hi] = np.exp(exp_hi)

        log_ft = _student_t_log_pdf(z, df)
        return z, log_ft

    def _student_t_to_u(self, z: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Exact Student-t_nu CDF with underflow-safe asymptotic extreme tail branch."""
        df = self.pit_df
        u = np.asarray(sp_special.stdtr(df, z), dtype=np.float64)
        log_u = np.log(np.clip(u, 1e-15, 1.0))
        log_1mu = np.log1p(-np.clip(u, 0.0, 1.0 - 1e-15))

        log_tail_pref = _student_t_log_const(df) + 0.5 * (df - 1.0) * math.log(df)
        z_thresh = math.exp((log_tail_pref - math.log(1e-9)) / df)

        ext_lo = z < -z_thresh
        if np.any(ext_lo):
            log_u_ext = log_tail_pref - df * np.log(np.maximum(-z[ext_lo], 1.0))
            log_u[ext_lo] = log_u_ext
            u[ext_lo] = np.exp(np.maximum(log_u_ext, -700.0))
            log_1mu[ext_lo] = 0.0

        ext_hi = z > z_thresh
        if np.any(ext_hi):
            log_1mu_ext = log_tail_pref - df * np.log(np.maximum(z[ext_hi], 1.0))
            log_1mu[ext_hi] = log_1mu_ext
            u[ext_hi] = 1.0 - np.exp(np.maximum(log_1mu_ext, -700.0))
            log_u[ext_hi] = 0.0

        log_ft = _student_t_log_pdf(z, df)
        return u, log_u, log_1mu, log_ft

    def forward_np(self, x: NDArray[Any]) -> tuple[FloatArray, FloatArray]:
        """Map data x -> (z, log_det_per_dim) preserving any leading batch dimensions."""
        arr = np.asarray(x, dtype=np.float64)
        orig_shape = arr.shape
        flat = arr.reshape(-1, self.dim)
        if self.mode == "standard":
            assert self._std_shift is not None and self._std_scale is not None
            z = (flat - self._std_shift) / self._std_scale
            ld = np.broadcast_to(-np.log(self._std_scale)[None, :], flat.shape).copy()
            return z.reshape(orig_shape), ld.reshape(orig_shape)

        z_out = np.empty_like(flat)
        ld_out = np.empty_like(flat)
        for d, p in enumerate(self._params):
            u, log_u, log_1mu, log_fx = _eval_1d_marginal_cdf_logpdf(flat[:, d], p)
            zd, log_ft = self._u_to_student_t(u, log_u, log_1mu)
            z_out[:, d] = zd
            ld_out[:, d] = log_fx - log_ft
        return z_out.reshape(orig_shape), ld_out.reshape(orig_shape)

    def inverse_np(self, z: NDArray[Any]) -> tuple[FloatArray, FloatArray]:
        """Map latent z -> (x, log_det_dx_dz_per_dim) preserving any leading batch dimensions."""
        arr = np.asarray(z, dtype=np.float64)
        orig_shape = arr.shape
        flat = arr.reshape(-1, self.dim)
        if self.mode == "standard":
            assert self._std_shift is not None and self._std_scale is not None
            x = self._std_shift + self._std_scale * flat
            ld = np.broadcast_to(np.log(self._std_scale)[None, :], flat.shape).copy()
            return x.reshape(orig_shape), ld.reshape(orig_shape)

        x_out = np.empty_like(flat)
        ld_out = np.empty_like(flat)
        for d, p in enumerate(self._params):
            u, log_u, log_1mu, log_ft = self._student_t_to_u(flat[:, d])
            xd, log_fx = _invert_1d_marginal_cdf(u, log_u, log_1mu, p)
            x_out[:, d] = xd
            ld_out[:, d] = log_ft - log_fx
        return x_out.reshape(orig_shape), ld_out.reshape(orig_shape)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Torch wrapper returning (z, sum_log_det_jacobian)."""
        if x.requires_grad:
            return cast(tuple[Tensor, Tensor], _PITForwardAutograd.apply(x, self))
        z_np, ld_per_dim_np = self.forward_np(x.detach().cpu().numpy())
        z_t = torch.as_tensor(z_np, dtype=x.dtype, device=x.device)
        ld_t = torch.as_tensor(ld_per_dim_np.sum(axis=-1), dtype=x.dtype, device=x.device)
        return z_t, ld_t

    def inverse(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Torch wrapper returning (x, sum_log_det_dx_dz)."""
        x_np, ld_per_dim_np = self.inverse_np(z.detach().cpu().numpy())
        x_t = torch.as_tensor(x_np, dtype=z.dtype, device=z.device)
        ld_t = torch.as_tensor(ld_per_dim_np.sum(axis=-1), dtype=z.dtype, device=z.device)
        return x_t, ld_t

    def marginal_log_prob_np(self, x: NDArray[Any]) -> FloatArray:
        """Evaluate exact per-feature marginal log density log f_d(x_d) in data units."""
        arr = np.asarray(x, dtype=np.float64)
        orig_shape = arr.shape
        flat = arr.reshape(-1, self.dim)
        if self.mode == "standard":
            assert self._std_shift is not None and self._std_scale is not None
            w = (flat - self._std_shift) / self._std_scale
            lp = -0.5 * math.log(2.0 * math.pi) - np.log(self._std_scale)[None, :] - 0.5 * w * w
            return lp.reshape(orig_shape)
        lp = np.empty_like(flat)
        for d, p in enumerate(self._params):
            _, _, _, log_fx = _eval_1d_marginal_cdf_logpdf(flat[:, d], p)
            lp[:, d] = log_fx
        return lp.reshape(orig_shape)

    def state_dict(self) -> dict[str, Any]:
        """Serialize PIT parameters to Python/NumPy state dict."""
        return {
            "mode": self.mode,
            "pit_df": self.pit_df,
            "tail_quantile": self.tail_quantile,
            "num_grid": self.num_grid,
            "dim": self.dim,
            "params": self._params,
            "std_shift": self._std_shift,
            "std_scale": self._std_scale,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore PIT parameters from serialized state dict."""
        self.mode = state["mode"]
        self.pit_df = float(state["pit_df"])
        self.tail_quantile = float(state["tail_quantile"])
        self.num_grid = int(state["num_grid"])
        self.dim = int(state["dim"])
        self._params = state["params"]
        self._std_shift = state["std_shift"]
        self._std_scale = state["std_scale"]


class _ActNorm(nn.Module):
    """Data-dependent affine normalization layer with exact inverse and log-det."""

    initialized: Tensor

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.loc = nn.Parameter(torch.zeros(1, dim))
        self.log_scale = nn.Parameter(torch.zeros(1, dim))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if self.training and int(self.initialized.item()) == 0 and x.shape[0] > 1:
            with torch.no_grad():
                mean = x.mean(dim=0, keepdim=True)
                std = x.std(dim=0, unbiased=False, keepdim=True).clamp(min=0.25)
                self.loc.copy_(-mean / std)
                self.log_scale.copy_(-torch.log(std))
                self.initialized.fill_(1)
        log_s = self.log_scale.clamp(-3.5, 3.5)
        y = x * torch.exp(log_s) + self.loc
        ld = log_s.sum().expand(x.shape[0])
        return y, ld

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        log_s = self.log_scale.clamp(-3.5, 3.5)
        x = (y - self.loc) * torch.exp(-log_s)
        ld = (-log_s.sum()).expand(y.shape[0])
        return x, ld


class _LULinear(nn.Module):
    """Invertible LU-parameterized linear mixing layer (Kingma & Dhariwal 2018)."""

    p: Tensor
    sign_s: Tensor
    l_mask: Tensor
    u_mask: Tensor
    eye: Tensor

    def __init__(self, dim: int, seed: int = 0) -> None:
        super().__init__()
        self.dim = dim
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        p_mat, l_mat, u_mat = self._lu_decomp(q)
        diag_u = np.diag(u_mat)
        sign_s = np.sign(diag_u)
        sign_s[sign_s == 0.0] = 1.0
        log_s = np.log(np.maximum(np.abs(diag_u), 1e-6))
        u_strict = np.triu(u_mat, k=1)

        self.register_buffer("p", torch.tensor(p_mat, dtype=torch.float32))
        self.register_buffer("sign_s", torch.tensor(sign_s, dtype=torch.float32))
        self.register_buffer("l_mask", torch.tril(torch.ones(dim, dim), diagonal=-1))
        self.register_buffer("u_mask", torch.triu(torch.ones(dim, dim), diagonal=1))
        self.register_buffer("eye", torch.eye(dim))

        self.l_params = nn.Parameter(torch.tensor(np.tril(l_mat, k=-1), dtype=torch.float32))
        self.u_params = nn.Parameter(torch.tensor(u_strict, dtype=torch.float32))
        self.log_s = nn.Parameter(torch.tensor(log_s, dtype=torch.float32))

    @staticmethod
    def _lu_decomp(w: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        p_m, l_m, u_m = sp_linalg.lu(w)
        return (
            np.asarray(p_m, dtype=np.float64),
            np.asarray(l_m, dtype=np.float64),
            np.asarray(u_m, dtype=np.float64),
        )

    def _lu_matrices(self) -> tuple[Tensor, Tensor, Tensor]:
        log_s = self.log_s.clamp(-6.0, 6.0)
        l_mat = self.l_params * self.l_mask + self.eye
        u_mat = self.u_params * self.u_mask + torch.diag(self.sign_s * torch.exp(log_s))
        return l_mat, u_mat, log_s

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        l_mat, u_mat, log_s = self._lu_matrices()
        w = self.p @ l_mat @ u_mat
        y = F.linear(x, w)
        ld = log_s.sum().expand(x.shape[0])
        return y, ld

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        l_mat, u_mat, log_s = self._lu_matrices()
        y_perm = (y @ self.p).T  # (D, B) since P^T = P^{-1}
        z_t = torch.linalg.solve_triangular(l_mat, y_perm, upper=False, unitriangular=True)
        x_t = torch.linalg.solve_triangular(u_mat, z_t, upper=True, unitriangular=False)
        ld = (-log_s.sum()).expand(y.shape[0])
        return x_t.T, ld


def _rqs_forward_and_inverse(
    inputs: Tensor,
    unnorm_widths: Tensor,
    unnorm_heights: Tensor,
    unnorm_derivs: Tensor,
    *,
    inverse: bool = False,
    tail_bound: float = 5.0,
    min_bin_width: float = 1e-3,
    min_bin_height: float = 1e-3,
    min_derivative: float = 1e-3,
) -> tuple[Tensor, Tensor]:
    """Durkan et al. (2019) Monotonic Rational-Quadratic Spline with linear tails."""
    num_bins = unnorm_widths.shape[-1]
    widths = F.softmax(unnorm_widths, dim=-1)
    widths = min_bin_width + (1.0 - num_bins * min_bin_width) * widths
    cumwidths = F.pad(torch.cumsum(widths, dim=-1), (1, 0), value=0.0)
    cumwidths = (2.0 * tail_bound) * cumwidths - tail_bound
    cumwidths[..., 0] = -tail_bound
    cumwidths[..., -1] = tail_bound
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    heights = F.softmax(unnorm_heights, dim=-1)
    heights = min_bin_height + (1.0 - num_bins * min_bin_height) * heights
    cumheights = F.pad(torch.cumsum(heights, dim=-1), (1, 0), value=0.0)
    cumheights = (2.0 * tail_bound) * cumheights - tail_bound
    cumheights[..., 0] = -tail_bound
    cumheights[..., -1] = tail_bound
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    const = math.log(math.exp(1.0 - min_derivative) - 1.0)
    derivs = min_derivative + F.softplus(unnorm_derivs + const)
    derivs = F.pad(derivs, (1, 1), value=1.0)

    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    safe_in = torch.where(inside, inputs, torch.zeros_like(inputs))

    if inverse:
        bin_idx = (torch.sum(safe_in.unsqueeze(-1) >= cumheights[..., :-1], dim=-1) - 1).clamp(0, num_bins - 1)
    else:
        bin_idx = (torch.sum(safe_in.unsqueeze(-1) >= cumwidths[..., :-1], dim=-1) - 1).clamp(0, num_bins - 1)

    idx_uns = bin_idx.unsqueeze(-1)
    w_k = torch.gather(cumwidths[..., :-1], -1, idx_uns).squeeze(-1)
    bw_k = torch.gather(widths, -1, idx_uns).squeeze(-1)
    h_k = torch.gather(cumheights[..., :-1], -1, idx_uns).squeeze(-1)
    bh_k = torch.gather(heights, -1, idx_uns).squeeze(-1)
    d_k = torch.gather(derivs[..., :-1], -1, idx_uns).squeeze(-1)
    d_kp1 = torch.gather(derivs[..., 1:], -1, idx_uns).squeeze(-1)
    s_k = bh_k / bw_k.clamp(min=1e-12)
    sum_d_2s = d_kp1 + d_k - 2.0 * s_k

    if inverse:
        y_rel = safe_in - h_k
        a = bh_k * (s_k - d_k) + y_rel * sum_d_2s
        b = bh_k * d_k - y_rel * sum_d_2s
        c = -s_k * y_rel
        disc = torch.sqrt((b * b - 4.0 * a * c).clamp(min=0.0))
        xi = ((-2.0 * c) / (b + disc).clamp(min=1e-12)).clamp(0.0, 1.0)
        out_in = w_k + xi * bw_k
        one_m_xi = 1.0 - xi
        theta = xi * one_m_xi
        den = s_k + sum_d_2s * theta
        deriv_num = s_k * s_k * (d_kp1 * xi * xi + 2.0 * s_k * theta + d_k * one_m_xi * one_m_xi)
        log_deriv_in = -(torch.log(deriv_num.clamp(min=1e-12)) - 2.0 * torch.log(den.abs().clamp(min=1e-12)))
    else:
        xi = ((safe_in - w_k) / bw_k.clamp(min=1e-12)).clamp(0.0, 1.0)
        one_m_xi = 1.0 - xi
        theta = xi * one_m_xi
        num = bh_k * (s_k * xi * xi + d_k * theta)
        den = s_k + sum_d_2s * theta
        out_in = h_k + num / den.clamp(min=1e-12)
        deriv_num = s_k * s_k * (d_kp1 * xi * xi + 2.0 * s_k * theta + d_k * one_m_xi * one_m_xi)
        log_deriv_in = torch.log(deriv_num.clamp(min=1e-12)) - 2.0 * torch.log(den.abs().clamp(min=1e-12))

    out = torch.where(inside, out_in, inputs)
    log_det_el = torch.where(inside, log_deriv_in, torch.zeros_like(inputs))
    return out, log_det_el.sum(dim=-1)


class _RQSCouplingLayer(nn.Module):
    """Affine-free Rational-Quadratic Spline coupling layer with optional context vector."""

    def __init__(
        self,
        dim: int,
        *,
        hidden_dim: int = 64,
        num_bins: int = 8,
        tail_bound: float = 5.0,
        context_dim: int = 0,
        mask_parity: int = 0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_bins = num_bins
        self.tail_bound = float(tail_bound)
        self.context_dim = int(context_dim)

        if dim == 1:
            self.split_mode = "scalar"
            self.cond_idx = torch.tensor([], dtype=torch.long)
            self.trans_idx = torch.tensor([0], dtype=torch.long)
            d_in = max(1, context_dim)
            d_trans = 1
        else:
            self.split_mode = "coupling"
            idx_a = [i for i in range(dim) if (i + mask_parity) % 2 == 0]
            idx_b = [i for i in range(dim) if (i + mask_parity) % 2 == 1]
            if not idx_a or not idx_b:
                idx_a = list(range(dim // 2))
                idx_b = list(range(dim // 2, dim))
            self.register_buffer("cond_idx", torch.tensor(idx_a, dtype=torch.long))
            self.register_buffer("trans_idx", torch.tensor(idx_b, dtype=torch.long))
            d_in = len(idx_a) + context_dim
            d_trans = len(idx_b)

        self.d_trans = d_trans
        out_dim = d_trans * (3 * num_bins - 1)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # Start exactly at identity transform (zeros -> uniform bins, unit interior derivatives)
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def _spline_params(
        self,
        x_a: Tensor,
        context: Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.split_mode == "scalar":
            inp = (
                context
                if (context is not None and self.context_dim > 0)
                else torch.zeros(batch_size, 1, device=device, dtype=dtype)
            )
        else:
            inp = torch.cat((x_a, context), dim=-1) if (context is not None and self.context_dim > 0) else x_a
        raw = self.net(inp).view(batch_size, self.d_trans, 3 * self.num_bins - 1)
        k = self.num_bins
        return raw[..., :k], raw[..., k : 2 * k], raw[..., 2 * k :]

    def forward(self, x: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        b = x.shape[0]
        if self.split_mode == "scalar":
            w, h, d = self._spline_params(x, context, b, x.device, x.dtype)
            return _rqs_forward_and_inverse(x, w, h, d, inverse=False, tail_bound=self.tail_bound)

        x_a = x[:, self.cond_idx]
        x_b = x[:, self.trans_idx]
        w, h, d = self._spline_params(x_a, context, b, x.device, x.dtype)
        y_b, ld = _rqs_forward_and_inverse(x_b, w, h, d, inverse=False, tail_bound=self.tail_bound)
        y = x.clone()
        y[:, self.trans_idx] = y_b
        return y, ld

    def inverse(self, y: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        b = y.shape[0]
        if self.split_mode == "scalar":
            w, h, d = self._spline_params(y, context, b, y.device, y.dtype)
            return _rqs_forward_and_inverse(y, w, h, d, inverse=True, tail_bound=self.tail_bound)

        y_a = y[:, self.cond_idx]
        y_b = y[:, self.trans_idx]
        w, h, d = self._spline_params(y_a, context, b, y.device, y.dtype)
        x_b, ld = _rqs_forward_and_inverse(y_b, w, h, d, inverse=True, tail_bound=self.tail_bound)
        x = y.clone()
        x[:, self.trans_idx] = x_b
        return x, ld


class _StudentTMixtureBase(nn.Module):
    """Exact multivariate Student-t Mixture (or Gaussian ablation) with precision Cholesky factors."""

    tril_mask: Tensor

    def __init__(
        self,
        dim: int,
        num_classes: int = 0,
        num_components: int = 4,
        components_per_class: int = 2,
        *,
        base_mode: Literal["student_t", "gaussian"] = "student_t",
        init_df: float = 8.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.base_mode: Literal["student_t", "gaussian"] = base_mode
        if self.num_classes >= 2:
            self.components_per_class = int(components_per_class)
            self.total_components = self.num_classes * self.components_per_class
        else:
            self.components_per_class = int(num_components)
            self.total_components = int(num_components)

        k = self.total_components
        self.means = nn.Parameter(0.15 * torch.randn(k, dim))
        # Precision Cholesky factor L_c: Sigma_c^-1 = L_c^T L_c
        diag_init = math.log(math.exp(1.0) - 1.0)
        self.raw_diag = nn.Parameter(torch.full((k, dim), diag_init))
        self.raw_tril = nn.Parameter(torch.zeros(k, dim, dim))
        self.register_buffer("tril_mask", torch.tril(torch.ones(dim, dim), diagonal=-1))

        df_init = math.log(math.exp(max(init_df - 2.05, 0.5)) - 1.0)
        self.raw_df = nn.Parameter(torch.full((k,), df_init))

        if self.num_classes >= 2:
            self.class_logits = nn.Parameter(torch.zeros(self.num_classes))
            self.sub_logits = nn.Parameter(torch.zeros(self.num_classes, self.components_per_class))
        else:
            self.mix_logits = nn.Parameter(torch.zeros(k))

    def _precision_cholesky(self) -> tuple[Tensor, Tensor]:
        diag = F.softplus(self.raw_diag).clamp(0.05, 8.0)
        l_mat = torch.diag_embed(diag) + self.raw_tril * self.tril_mask.unsqueeze(0)
        log_det_half = torch.log(diag).sum(dim=-1)  # (K,)
        return l_mat, log_det_half

    def component_log_probs(self, u: Tensor) -> Tensor:
        """Return (B, K) exact log density log p(u | component c)."""
        l_mat, log_det_half = self._precision_cholesky()
        # diff: (B, K, D), whitened: (B, K, D) = L_c @ (u - mu_c)
        diff = u.unsqueeze(1) - self.means.unsqueeze(0)
        whitened = torch.einsum("kij,bkj->bki", l_mat, diff)
        quad = (whitened * whitened).sum(dim=-1)  # (B, K)
        d_f = float(self.dim)

        if self.base_mode == "gaussian":
            log_norm = -0.5 * d_f * math.log(2.0 * math.pi) + log_det_half
            return log_norm.unsqueeze(0) - 0.5 * quad

        df = 2.05 + F.softplus(self.raw_df)  # (K,)
        log_norm = (
            torch.lgamma(0.5 * (df + d_f)) - torch.lgamma(0.5 * df) - 0.5 * d_f * torch.log(df * math.pi) + log_det_half
        )
        return log_norm.unsqueeze(0) - 0.5 * (df + d_f).unsqueeze(0) * torch.log1p(quad / df.unsqueeze(0))

    def log_prob(self, u: Tensor) -> Tensor:
        """Marginal log density log p(u) of shape (B,)."""
        comp_lp = self.component_log_probs(u)
        if self.num_classes >= 2:
            class_lp = self.class_marginal_log_probs(comp_lp)
            log_pi = F.log_softmax(self.class_logits, dim=-1).unsqueeze(0)
            return torch.logsumexp(class_lp + log_pi, dim=-1)
        log_w = F.log_softmax(self.mix_logits, dim=-1).unsqueeze(0)
        return torch.logsumexp(comp_lp + log_w, dim=-1)

    def class_marginal_log_probs(self, comp_lp: Tensor) -> Tensor:
        """Return (B, C) class-conditional log densities log p(u | y=c)."""
        b = comp_lp.shape[0]
        grouped = comp_lp.view(b, self.num_classes, self.components_per_class)
        sub_lw = F.log_softmax(self.sub_logits, dim=-1).unsqueeze(0)
        return torch.logsumexp(grouped + sub_lw, dim=-1)

    def class_posterior_log_probs(self, u: Tensor) -> tuple[Tensor, Tensor]:
        """Return (marginal_log_p_u (B,), log_posterior_y (B, C)) in a single pass."""
        comp_lp = self.component_log_probs(u)
        class_lp = self.class_marginal_log_probs(comp_lp)
        log_pi = F.log_softmax(self.class_logits, dim=-1).unsqueeze(0)
        joint_lp = class_lp + log_pi
        marg_lp = torch.logsumexp(joint_lp, dim=-1)
        return marg_lp, joint_lp - marg_lp.unsqueeze(-1)

    @torch.no_grad()
    def sample(self, num_samples: int, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Antithetic exact Student-t / Gaussian mixture sampling -> shape (S, B, D)."""
        half_s = max(1, (num_samples + 1) // 2)
        n_draw = half_s * batch_size
        k = self.total_components

        if self.num_classes >= 2:
            pi = F.softmax(self.class_logits, dim=-1)
            sub_w = F.softmax(self.sub_logits, dim=-1)
            weights = (pi.unsqueeze(-1) * sub_w).reshape(k)
        else:
            weights = F.softmax(self.mix_logits, dim=-1)

        comp_idx = torch.multinomial(weights, num_samples=n_draw, replacement=True)
        l_mat, _ = self._precision_cholesky()
        l_sel = l_mat[comp_idx]  # (n_draw, D, D)
        mu_sel = self.means[comp_idx]  # (n_draw, D)

        eps = torch.randn(n_draw, self.dim, device=device, dtype=dtype)
        if self.base_mode == "gaussian":
            eta = eps
        else:
            df_sel = (2.05 + F.softplus(self.raw_df))[comp_idx]  # (n_draw,)
            gamma_dist = torch.distributions.Gamma(0.5 * df_sel, torch.full_like(df_sel, 0.5))
            g = gamma_dist.sample().clamp(min=1e-6)
            eta = eps * torch.sqrt(df_sel / g).unsqueeze(-1)

        # Solve L_c @ d = eta; antithetic pair gives (mu + d, mu - d) preserving exact marginal!
        d_pos = torch.linalg.solve_triangular(l_sel, eta.unsqueeze(-1), upper=False).squeeze(-1)
        pos = (mu_sel + d_pos).view(half_s, batch_size, self.dim)
        neg = (mu_sel - d_pos).view(half_s, batch_size, self.dim)
        both = torch.cat((pos, neg), dim=0)
        return both[:num_samples]


class _LinearTrendSeasonalLocator(nn.Module):
    """Causal DLinear trend/seasonal linear projector operating in raw input units."""

    def __init__(self, dim: int, lookback: int, horizon: int, ma_kernel: int = 25) -> None:
        super().__init__()
        self.dim = int(dim)
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.ma_kernel = int(max(3, min(ma_kernel, lookback)))

        self.trend_w = nn.Parameter(torch.full((dim, horizon, lookback), 1.0 / float(lookback)))
        self.trend_b = nn.Parameter(torch.zeros(dim, horizon))
        self.seas_w = nn.Parameter(torch.zeros(dim, horizon, lookback))
        self.seas_b = nn.Parameter(torch.zeros(dim, horizon))

    def forward(self, x_hist: Tensor) -> Tensor:
        """Return causal DLinear mean forecast ``(B, H, D)`` in input units."""
        x_ch = x_hist.transpose(1, 2)  # (B, D, L)
        x_pad = F.pad(x_ch, (self.ma_kernel - 1, 0), mode="replicate")
        trend = F.avg_pool1d(x_pad, kernel_size=self.ma_kernel, stride=1)
        seasonal = x_ch - trend
        mu_trend = torch.einsum("dhl,bdl->bdh", self.trend_w, trend) + self.trend_b.unsqueeze(0)
        mu_seas = torch.einsum("dhl,bdl->bdh", self.seas_w, seasonal) + self.seas_b.unsqueeze(0)
        return (mu_trend + mu_seas).transpose(1, 2)


class _CausalTemporalContext(nn.Module):
    """Cross-channel causal summary network predicting PIT residual location, scale, & flow context."""

    def __init__(
        self,
        dim: int,
        lookback: int,
        horizon: int,
        context_dim: int = 32,
        ma_kernel: int = 25,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.context_dim = int(context_dim)
        self.ma_kernel = int(max(3, min(ma_kernel, lookback)))

        summary_dim = 4 * dim
        hid = max(64, context_dim * 2)
        self.horizon_emb = nn.Embedding(horizon, 8)
        self.ctx_net = nn.Sequential(
            nn.Linear(summary_dim + 8, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
        )
        self.delta_mu = nn.Linear(hid, dim)
        self.log_scale_head = nn.Linear(hid, dim)
        self.ctx_proj = nn.Linear(hid, context_dim)
        nn.init.zeros_(self.delta_mu.weight)
        nn.init.zeros_(self.delta_mu.bias)
        nn.init.zeros_(self.log_scale_head.weight)
        nn.init.zeros_(self.log_scale_head.bias)

    def forward(self, x_hist_norm: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Given normalized lookback (B, L, D), return (delta_mu_z (B, H, D), log_scale (B, H, D), ctx (B, H, C))."""
        b, l_len, _ = x_hist_norm.shape
        last_val = x_hist_norm[:, -1, :]
        recent_mean = x_hist_norm[:, -min(8, l_len) :, :].mean(dim=1)
        win_mean = x_hist_norm.mean(dim=1)
        win_std = x_hist_norm.std(dim=1, unbiased=False)
        summary = torch.cat((last_val, recent_mean, win_mean, win_std), dim=-1)  # (B, 4*D)

        h_ids = torch.arange(self.horizon, device=x_hist_norm.device)
        h_e = self.horizon_emb(h_ids).unsqueeze(0).expand(b, self.horizon, -1)
        sum_exp = summary.unsqueeze(1).expand(b, self.horizon, -1)
        feat = self.ctx_net(torch.cat((sum_exp, h_e), dim=-1))

        delta_mu_z = 0.25 * self.delta_mu(feat)
        log_scale = self.log_scale_head(feat).clamp(-3.5, 3.0)
        ctx = self.ctx_proj(feat)
        return delta_mu_z, log_scale, ctx


@dataclass
class TailFlowConfig:
    """Hyperparameters for the unified single-pass TailFlow model.

    Set ``in_dim=0`` (default) to infer feature dimensionality automatically on
    the first call to :meth:`TailFlow.fit`.
    """

    in_dim: int = 0
    num_classes: int = 0
    num_components: int = 4
    components_per_class: int = 2
    num_blocks: int = 4
    hidden_dim: int = 64
    num_bins: int = 8
    tail_bound: float = 5.0
    marginal_mode: Literal["gpd_pit", "standard"] = "gpd_pit"
    pit_df: float = 8.0
    tail_quantile: float = 0.05
    base_mode: Literal["student_t", "gaussian"] = "student_t"
    lookback: int = 0
    horizon: int = 1
    temporal_context_dim: int = 32
    ma_kernel: int = 25
    dropout: float = 0.05
    max_epochs: int = 80
    locator_epochs: int = 30
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    cls_weight: float = 2.0
    forecast_l1_weight: float = 0.0
    patience: int = 12
    val_fraction: float = 0.15
    seed: int = 42
    device: str = "cpu"


@dataclass
class TailFlowOutput:
    """Complete single-pass outputs spanning density, classification, forecasting, and AD."""

    log_prob: Tensor
    marginal_log_prob: Tensor
    anomaly_score: Tensor
    class_probs: Tensor | None = None
    forecast_mean: Tensor | None = None
    forecast_q10: Tensor | None = None
    forecast_q50: Tensor | None = None
    forecast_q90: Tensor | None = None
    step_log_prob: Tensor | None = None
    latent_anomaly_score: Tensor | None = None
    evt_p_value: FloatArray | None = None
    evt_surprise_bits: FloatArray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class TailFlow(nn.Module):
    """Unified single-pass generative, discriminative, forecasting, and anomaly flow.

    Supports zero-boilerplate initialization and scikit-learn verbs directly over
    Arrow tables, database ``TableRef`` handles, Pandas/Polars DataFrames, NumPy
    arrays, or PyTorch tensors::

        with jc.connect("prod.duckdb") as db:
            model = jc.TailFlow().fit(db.table("telemetry"), target="fault")
            preds = model.predict(db.table("telemetry_live"))
            z = model.transform(db.table("telemetry_live"))
            out = model.predict_arrow(db.table("telemetry_live"))
            db.write("telemetry_scored", out)
    """

    hist_mean: Tensor
    hist_std: Tensor
    cls_temperature: Tensor

    def __init__(self, config: TailFlowConfig | None = None, **config_kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = TailFlowConfig(**config_kwargs)
        elif config_kwargs:
            raise TypeError("Pass either a TailFlowConfig instance or keyword arguments, not both")
        self.config = config
        torch.manual_seed(config.seed)
        self.pit = GPDMarginalPIT(
            mode=config.marginal_mode,
            pit_df=config.pit_df,
            tail_quantile=config.tail_quantile,
        )
        self.locator: _LinearTrendSeasonalLocator | None = None
        self.temporal_ctx: _CausalTemporalContext | None = None
        self.actnorms = nn.ModuleList()
        self.linears = nn.ModuleList()
        self.couplings = nn.ModuleList()
        self.base: _StudentTMixtureBase = None  # type: ignore[assignment]
        self.register_buffer("hist_mean", torch.zeros(1, 1, max(1, config.in_dim)))
        self.register_buffer("hist_std", torch.ones(1, 1, max(1, config.in_dim)))
        self.register_buffer("cls_temperature", torch.tensor(1.0, dtype=torch.float32))
        self.evt_detector: StreamingEVTDetector | None = None
        self._classes: NDArray[Any] | None = None
        self._tabular_adapter: TabularArrowAdapter | None = None
        self._modules_built = False
        if config.in_dim > 0:
            self._build_modules(config.in_dim, config.num_classes)

    def _build_modules(self, in_dim: int, num_classes: int) -> None:
        """Instantiate flow layers and Student-t base for ``(in_dim, num_classes)``."""
        cfg = self.config
        cfg.in_dim = int(in_dim)
        cfg.num_classes = int(num_classes)
        torch.manual_seed(cfg.seed)

        ctx_dim = cfg.temporal_context_dim if cfg.lookback > 0 else 0
        self.locator = (
            _LinearTrendSeasonalLocator(
                dim=cfg.in_dim,
                lookback=cfg.lookback,
                horizon=cfg.horizon,
                ma_kernel=cfg.ma_kernel,
            )
            if cfg.lookback > 0
            else None
        )
        self.temporal_ctx = (
            _CausalTemporalContext(
                dim=cfg.in_dim,
                lookback=cfg.lookback,
                horizon=cfg.horizon,
                context_dim=cfg.temporal_context_dim,
                ma_kernel=cfg.ma_kernel,
            )
            if cfg.lookback > 0
            else None
        )
        self.register_buffer("hist_mean", torch.zeros(1, 1, cfg.in_dim))
        self.register_buffer("hist_std", torch.ones(1, 1, cfg.in_dim))
        self.register_buffer("cls_temperature", torch.tensor(1.0, dtype=torch.float32))

        self.actnorms = nn.ModuleList([_ActNorm(cfg.in_dim) for _ in range(cfg.num_blocks)])
        self.linears = nn.ModuleList([_LULinear(cfg.in_dim, seed=cfg.seed + 101 * b) for b in range(cfg.num_blocks)])
        self.couplings = nn.ModuleList(
            [
                _RQSCouplingLayer(
                    cfg.in_dim,
                    hidden_dim=cfg.hidden_dim,
                    num_bins=cfg.num_bins,
                    tail_bound=cfg.tail_bound,
                    context_dim=ctx_dim,
                    mask_parity=b % 2,
                    dropout=cfg.dropout,
                )
                for b in range(cfg.num_blocks)
            ]
        )
        self.base = _StudentTMixtureBase(
            dim=cfg.in_dim,
            num_classes=cfg.num_classes,
            num_components=cfg.num_components,
            components_per_class=cfg.components_per_class,
            base_mode=cfg.base_mode,
            init_df=cfg.pit_df,
        )
        self._modules_built = True
        self.to(torch.device(cfg.device))

    def _ensure_built(self) -> _StudentTMixtureBase:
        if not self._modules_built or self.base is None:
            raise RuntimeError("TailFlow has not been fitted yet. Call .fit(X, ...) first.")
        return self.base

    def _coerce_x(
        self,
        x: Any,
        *,
        fit: bool = False,
        target: str | None = None,
        features: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        time_col: str | None = None,
        table: str | None = None,
        query: str | None = None,
    ) -> tuple[FloatArray, NDArray[Any] | None, pa.Table | None]:
        """Resolve DB connectors, TableRefs, Arrow tables, DataFrames, NumPy, or Tensors."""
        if isinstance(x, DatabaseConnector):
            if query is not None:
                x = x.sql(query)
            elif table is not None:
                x = x.table(table)
            else:
                raise ValueError("When passing a DatabaseConnector directly, specify table='...' or query='...'.")

        if is_tabular_arrow_like(x):
            if fit:
                adapter = TabularArrowAdapter()
                x_np, y_np, tbl = adapter.fit_extract(
                    x,
                    target=target,
                    features=features,
                    exclude=exclude,
                    time_col=time_col,
                )
                self._tabular_adapter = adapter
                return x_np, y_np, tbl
            if self._tabular_adapter is not None and self._tabular_adapter.is_fitted:
                x_np, tbl = self._tabular_adapter.transform_extract(x)
                return x_np, None, tbl
            tmp_adapter = TabularArrowAdapter()
            x_np, _, tbl = tmp_adapter.fit_extract(x, target=target, features=features, exclude=exclude)
            return x_np, None, tbl

        arr = x.detach().cpu().numpy() if isinstance(x, Tensor) else np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr.astype(np.float64, copy=False), None, None

    @property
    def feature_names_(self) -> tuple[str, ...] | None:
        """Feature column names when fitted on a database table, Arrow table, or DataFrame."""
        if self._tabular_adapter is not None and self._tabular_adapter.is_fitted:
            return self._tabular_adapter.feature_names
        return None

    @property
    def classes_(self) -> NDArray[Any] | None:
        """Unique class labels learned during supervised fitting."""
        return self._classes

    def _flow_forward(self, eps: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        h = eps
        ld_sum = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)
        for act, lin, cpl in zip(self.actnorms, self.linears, self.couplings, strict=True):
            h, ld_a = act(h)
            h, ld_l = lin(h)
            h, ld_c = cpl(h, context=context)
            ld_sum = ld_sum + ld_a + ld_l + ld_c
        return h, ld_sum

    def _flow_inverse(self, u: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        h = u
        ld_sum = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)
        pairs = list(zip(reversed(self.actnorms), reversed(self.linears), reversed(self.couplings), strict=True))
        for act, lin, cpl in pairs:
            assert isinstance(act, _ActNorm)
            assert isinstance(lin, _LULinear)
            assert isinstance(cpl, _RQSCouplingLayer)
            h, ld_c = cpl.inverse(h, context=context)
            h, ld_l = lin.inverse(h)
            h, ld_a = act.inverse(h)
            ld_sum = ld_sum + ld_c + ld_l + ld_a
        return h, ld_sum

    def _eval_z(
        self,
        z_target: Tensor,
        log_det_pit: Tensor,
        *,
        x_hist_norm: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None, Tensor]:
        """Core single forward pass on pre-PIT or residual-PIT latents.

        Returns ``(log_prob_total, log_posterior_y, delta_mu_z, step_log_prob, base_log_prob)``.
        """
        if self.temporal_ctx is not None and x_hist_norm is not None:
            b = x_hist_norm.shape[0]
            if z_target.ndim == 2:
                zt = z_target.unsqueeze(1)
                ldp = log_det_pit.unsqueeze(1)
                h_eval = 1
            else:
                zt = z_target
                ldp = log_det_pit
                h_eval = zt.shape[1]

            delta_mu, log_scale, ctx = self.temporal_ctx(x_hist_norm)
            mu_e = delta_mu[:, :h_eval, :]
            ls_e = log_scale[:, :h_eval, :]
            ctx_e = ctx[:, :h_eval, :]

            eps = (zt - mu_e) * torch.exp(-ls_e)
            eps_flat = eps.reshape(b * h_eval, self.config.in_dim)
            ctx_flat = ctx_e.reshape(b * h_eval, -1)
            u_flat, ld_flow = self._flow_forward(eps_flat, context=ctx_flat)
            lp_u_flat = self.base.log_prob(u_flat)
            step_lp = (lp_u_flat + ld_flow).view(b, h_eval) - ls_e.sum(dim=-1) + ldp
            base_lp = lp_u_flat.view(b, h_eval).mean(dim=1)
            return step_lp.mean(dim=1), None, delta_mu, step_lp, base_lp

        u, ld_flow = self._flow_forward(z_target, context=None)
        if self.config.num_classes >= 2:
            lp_u, log_post = self.base.class_posterior_log_probs(u)
            return lp_u + ld_flow + log_det_pit, log_post, None, None, lp_u
        lp_u = self.base.log_prob(u)
        return lp_u + ld_flow + log_det_pit, None, None, None, lp_u

    def log_prob_from_tensor(self, x: Tensor, *, x_hist: Tensor | None = None) -> Tensor:
        """Differentiable exact log_prob(x) tensor suitable for autograd Jacobian verification."""
        if self.locator is not None and x_hist is not None:
            mu0 = self.locator(x_hist)
            mu0_e = mu0[:, 0, :] if x.ndim == 2 else mu0[:, : x.shape[1], :]
            r = x - mu0_e
            z_r, ld_pit = self.pit.forward(r)
            xh_norm = (x_hist - self.hist_mean) / self.hist_std
            lp, _, _, _, _ = self._eval_z(z_r, ld_pit, x_hist_norm=xh_norm)
            return lp
        z_t, ld_pit = self.pit.forward(x)
        lp, _, _, _, _ = self._eval_z(z_t, ld_pit, x_hist_norm=None)
        return lp

    def _to_device(self, arr: NDArray[Any] | Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
        dev = torch.device(self.config.device)
        if isinstance(arr, Tensor):
            return arr.to(device=dev, dtype=dtype)
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), dtype=dtype, device=dev)

    @staticmethod
    def build_temporal_windows(
        series: NDArray[Any],
        lookback: int,
        horizon: int = 1,
        *,
        stride: int = 1,
    ) -> tuple[FloatArray, FloatArray]:
        """Build causal sliding windows (X_hist: (N, L, D), X_target: (N, H, D))."""
        arr = np.asarray(series, dtype=np.float64)
        total = arr.shape[0]
        max_start = total - lookback - horizon + 1
        if max_start <= 0:
            raise ValueError(f"Series length {total} too short for lookback={lookback}, horizon={horizon}")
        starts = range(0, max_start, stride)
        x_hist = np.stack([arr[s : s + lookback] for s in starts], axis=0)
        x_fut = np.stack([arr[s + lookback : s + lookback + horizon] for s in starts], axis=0)
        return x_hist, x_fut

    def fit(
        self,
        x: Any,
        y: NDArray[Any] | Tensor | None = None,
        *,
        target: str | None = None,
        features: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        time_col: str | None = None,
        table: str | None = None,
        query: str | None = None,
        x_hist: Any = None,
        x_val: Any = None,
        y_val: NDArray[Any] | Tensor | None = None,
        x_hist_val: Any = None,
    ) -> TailFlow:
        """Fit GPDMarginals + Normalizing Flow + Student-t Base + optional Temporal Context.

        Accepts NumPy arrays, PyTorch tensors, ``pyarrow.Table`` / ``RecordBatchReader``,
        Polars/Pandas DataFrames, database ``TableRef`` (``db.table("...")`` / ``db.sql("...")``),
        or a ``DatabaseConnector`` with ``table=...`` / ``query=...``.
        """
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)

        x_np, y_from_table, _ = self._coerce_x(
            x,
            fit=True,
            target=target,
            features=features,
            exclude=exclude,
            time_col=time_col,
            table=table,
            query=query,
        )
        if y is None and y_from_table is not None:
            y = y_from_table

        inferred_dim = int(x_np.shape[-1])
        inferred_classes = cfg.num_classes
        if y is not None and inferred_classes == 0:
            y_check = y.detach().cpu().numpy() if isinstance(y, Tensor) else np.asarray(y)
            n_uniq = int(len(np.unique(y_check)))
            if n_uniq >= 2:
                inferred_classes = n_uniq

        if not self._modules_built or cfg.in_dim != inferred_dim or cfg.num_classes != inferred_classes:
            self._build_modules(inferred_dim, inferred_classes)

        x_hist_np: FloatArray | None = None
        x_fut_np: FloatArray
        x_hv_np: FloatArray | None = None
        x_fv_np: FloatArray | None = None
        y_np: NDArray[Any] | None = None
        y_val_np: NDArray[Any] | None = None

        if cfg.lookback > 0 and x_hist is None:
            if x_np.ndim != 2:
                raise ValueError("Pass x_hist explicitly for pre-windowed targets, or 2D (T, D) series")
            n_t = x_np.shape[0]
            if x_val is None and cfg.val_fraction > 0.0 and n_t >= cfg.lookback + cfg.horizon + 64:
                val_steps = max(cfg.lookback + cfg.horizon + 16, int(n_t * cfg.val_fraction))
                tr_series = x_np[:-val_steps]
                va_series = x_np[-val_steps - cfg.lookback :]
                x_hist_np, x_fut_np = self.build_temporal_windows(tr_series, cfg.lookback, cfg.horizon)
                x_hv_np, x_fv_np = self.build_temporal_windows(va_series, cfg.lookback, cfg.horizon)
            else:
                x_hist_np, x_fut_np = self.build_temporal_windows(x_np, cfg.lookback, cfg.horizon)
                x_hv_np, x_fv_np = None, None
        else:
            if x_hist is not None:
                x_hist_np = (
                    x_hist.detach().cpu().numpy()
                    if isinstance(x_hist, Tensor)
                    else np.asarray(x_hist, dtype=np.float64)
                )
            y_np = y.detach().cpu().numpy() if isinstance(y, Tensor) else (np.asarray(y) if y is not None else None)
            if y_np is not None:
                classes, y_idx = np.unique(y_np, return_inverse=True)
                self._classes = classes
                y_np = y_idx.astype(np.int64)
            n = x_np.shape[0]
            if x_val is not None:
                x_val_np, y_val_from_tbl, _ = self._coerce_x(x_val, fit=False)
                if y_val is None and y_val_from_tbl is not None:
                    y_val = y_val_from_tbl
                elif (
                    y_val is None
                    and self._tabular_adapter is not None
                    and self._tabular_adapter.target_name is not None
                    and is_tabular_arrow_like(x_val)
                ):
                    val_tbl = coerce_to_arrow(x_val)
                    if self._tabular_adapter.target_name in val_tbl.schema.names:
                        y_val = val_tbl.column(self._tabular_adapter.target_name).to_numpy(zero_copy_only=False)
                x_hv_np = (
                    x_hist_val.detach().cpu().numpy()
                    if isinstance(x_hist_val, Tensor)
                    else (np.asarray(x_hist_val, dtype=np.float64) if x_hist_val is not None else None)
                )
                if y_val is not None:
                    yv_raw = y_val.detach().cpu().numpy() if isinstance(y_val, Tensor) else np.asarray(y_val)
                    assert self._classes is not None
                    cls_map = {c: i for i, c in enumerate(self._classes.tolist())}
                    y_val_np = np.array([cls_map[v] for v in yv_raw.tolist()], dtype=np.int64)
                else:
                    y_val_np = None
                x_fut_np, x_fv_np = x_np, x_val_np
            elif cfg.val_fraction > 0.0 and n >= 120:
                perm = rng.permutation(n)
                n_val = max(32, int(n * cfg.val_fraction))
                val_idx = perm[:n_val]
                tr_idx = perm[n_val:]
                x_fut_np = x_np[tr_idx]
                x_fv_np = x_np[val_idx]
                x_hv_np = x_hist_np[val_idx] if x_hist_np is not None else None
                x_hist_np = x_hist_np[tr_idx] if x_hist_np is not None else None
                y_val_np = y_np[val_idx] if y_np is not None else None
                y_np = y_np[tr_idx] if y_np is not None else None
            else:
                x_fut_np = x_np
                x_fv_np, x_hv_np, y_val_np = None, None, None

            # Fit tabular marginal PIT strictly on training split (never val or test)
            if self.locator is None:
                self.pit.fit(x_fut_np)

        if self.locator is not None and x_hist_np is not None:
            # Stage A: Fit causal DLinear locator directly in raw input units, then model PIT residuals
            h_mean = x_hist_np.mean(axis=(0, 1), keepdims=False)
            h_std = np.maximum(x_hist_np.std(axis=(0, 1), keepdims=False), 1e-6)
            with torch.no_grad():
                self.hist_mean.copy_(self._to_device(h_mean).view(1, 1, cfg.in_dim))
                self.hist_std.copy_(self._to_device(h_std).view(1, 1, cfg.in_dim))

            xh_tr_raw_t = self._to_device(x_hist_np)
            xf_tr_raw_t = self._to_device(x_fut_np)
            xh_va_raw_t = self._to_device(x_hv_np) if x_hv_np is not None else None
            xf_va_raw_t = self._to_device(x_fv_np) if x_fv_np is not None else None

            loc_opt = torch.optim.AdamW(self.locator.parameters(), lr=5e-3, weight_decay=1e-4)
            loc_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                loc_opt, T_max=max(1, cfg.locator_epochs), eta_min=2e-4
            )
            loc_bs = min(cfg.batch_size, max(32, xh_tr_raw_t.shape[0] // 8))
            best_loc_val = float("inf")
            best_loc_state: dict[str, Tensor] | None = None
            n_loc = xh_tr_raw_t.shape[0]
            for _ in range(cfg.locator_epochs):
                self.locator.train()
                perm_l = torch.randperm(n_loc, device=xh_tr_raw_t.device)
                for s in range(0, n_loc, loc_bs):
                    idx = perm_l[s : s + loc_bs]
                    mu_hat = self.locator(xh_tr_raw_t[idx])
                    tgt = xf_tr_raw_t[idx].unsqueeze(1) if xf_tr_raw_t.ndim == 2 else xf_tr_raw_t[idx]
                    l_loss = F.mse_loss(mu_hat[:, : tgt.shape[1], :], tgt)
                    loc_opt.zero_grad(set_to_none=True)
                    l_loss.backward()
                    loc_opt.step()
                loc_sched.step()
                if xh_va_raw_t is not None and xf_va_raw_t is not None:
                    self.locator.eval()
                    with torch.no_grad():
                        nv = min(4096, xh_va_raw_t.shape[0])
                        va_mu0 = self.locator(xh_va_raw_t[:nv])
                        va_tgt = xf_va_raw_t[:nv].unsqueeze(1) if xf_va_raw_t.ndim == 2 else xf_va_raw_t[:nv]
                        vm = float(F.mse_loss(va_mu0[:, : va_tgt.shape[1], :], va_tgt).item())
                    if vm < best_loc_val - 1e-6:
                        best_loc_val = vm
                        best_loc_state = {k: v.detach().clone() for k, v in self.locator.state_dict().items()}
            if best_loc_state is not None:
                self.locator.load_state_dict(best_loc_state)
            self.locator.eval()
            self.locator.requires_grad_(False)

            with torch.no_grad():
                mu0_tr_list = [
                    self.locator(xh_tr_raw_t[s : s + 512]).cpu().numpy().astype(np.float64)
                    for s in range(0, n_loc, 512)
                ]
                mu0_tr_np = np.concatenate(mu0_tr_list, axis=0)
            mu0_tr_eval = mu0_tr_np[:, 0, :] if x_fut_np.ndim == 2 else mu0_tr_np[:, : x_fut_np.shape[1], :]
            r_tr_np = x_fut_np - mu0_tr_eval
            self.pit.fit(r_tr_np.reshape(-1, cfg.in_dim))

            z_tr_np, ld_tr_np = self.pit.forward_np(r_tr_np)
            z_tr_t = self._to_device(z_tr_np)
            ld_tr_t = self._to_device(ld_tr_np.sum(axis=-1))
            z_hist_t: Tensor | None = (xh_tr_raw_t - self.hist_mean) / self.hist_std
            y_tr_t = None

            if xh_va_raw_t is not None and xf_va_raw_t is not None and x_fv_np is not None:
                with torch.no_grad():
                    mu0_va_list = [
                        self.locator(xh_va_raw_t[s : s + 512]).cpu().numpy().astype(np.float64)
                        for s in range(0, xh_va_raw_t.shape[0], 512)
                    ]
                    mu0_va_np = np.concatenate(mu0_va_list, axis=0)
                mu0_va_eval = mu0_va_np[:, 0, :] if x_fv_np.ndim == 2 else mu0_va_np[:, : x_fv_np.shape[1], :]
                r_va_np = x_fv_np - mu0_va_eval
                z_va_np, ld_va_np = self.pit.forward_np(r_va_np)
                z_va_t: Tensor | None = self._to_device(z_va_np)
                ld_va_t: Tensor | None = self._to_device(ld_va_np.sum(axis=-1))
                z_hv_t: Tensor | None = (xh_va_raw_t - self.hist_mean) / self.hist_std
                y_va_t: Tensor | None = None
            else:
                z_va_t = None
                ld_va_t = None
                z_hv_t = None
                y_va_t = None
        else:
            # Precompute PIT latents and exact marginal log-Jacobian once
            z_tr_np, ld_tr_np = self.pit.forward_np(x_fut_np)
            ld_tr_sum = ld_tr_np.sum(axis=-1)
            z_tr_t = self._to_device(z_tr_np)
            ld_tr_t = self._to_device(ld_tr_sum)
            z_hist_t = None
            y_tr_t = self._to_device(y_np, dtype=torch.long) if y_np is not None else None

            if x_fv_np is not None:
                z_va_np, ld_va_np = self.pit.forward_np(x_fv_np)
                z_va_t = self._to_device(z_va_np)
                ld_va_t = self._to_device(ld_va_np.sum(axis=-1))
                z_hv_t = None
                y_va_t = self._to_device(y_val_np, dtype=torch.long) if y_val_np is not None else None
            else:
                z_va_t = None
                ld_va_t = None
                z_hv_t = None
                y_va_t = None

        # Run a single dummy forward pass to trigger ActNorm init + initialize class mixture centroids
        self.train()
        with torch.no_grad():
            n_init = min(512, z_tr_t.shape[0])
            _ = self._eval_z(
                z_tr_t[:n_init],
                ld_tr_t[:n_init],
                x_hist_norm=z_hist_t[:n_init] if z_hist_t is not None else None,
            )
            if y_tr_t is not None and cfg.num_classes >= 2:
                n_cls_init = min(2048, z_tr_t.shape[0])
                u_init, _ = self._flow_forward(z_tr_t[:n_cls_init], context=None)
                y_sub = y_tr_t[:n_cls_init]
                m_cnt = self.base.components_per_class
                counts = torch.bincount(y_sub, minlength=cfg.num_classes).float()
                priors = counts / counts.sum().clamp(min=1.0)
                self.base.class_logits.copy_(torch.log(priors.clamp(min=1e-4)))
                for c in range(cfg.num_classes):
                    mask_c = y_sub == c
                    if bool(mask_c.any()):
                        mu_c = u_init[mask_c].mean(dim=0, keepdim=True)
                        jitter = 0.05 * torch.randn(m_cnt, cfg.in_dim, device=u_init.device, dtype=u_init.dtype)
                        self.base.means[c * m_cnt : (c + 1) * m_cnt].copy_(mu_c + jitter)

        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.max_epochs), eta_min=cfg.lr * 0.05
        )

        n_tr = z_tr_t.shape[0]
        eff_bs = min(cfg.batch_size, max(32, n_tr // 16))
        shrink_w = 1e-2 if n_tr < 40 * cfg.in_dim else 1e-3

        # Standard flow dequantization jitter (Theis et al. 2016) prevents Dirac spikes on discrete columns
        z_tr_flat = z_tr_t.reshape(-1, cfg.in_dim)
        z_col_std = z_tr_flat.std(dim=0, unbiased=False)
        deq_vals: list[float] = []
        if self.locator is None:
            x_flat_np = x_fut_np.reshape(-1, cfg.in_dim)
            for d_i in range(cfg.in_dim):
                n_u = int(np.unique(np.round(x_flat_np[:, d_i], 6)).size)
                is_deg = n_u < 15 or float(z_col_std[d_i].item()) < 0.20
                deq_vals.append(0.08 if is_deg else 0.01)
        else:
            for d_i in range(cfg.in_dim):
                deq_vals.append(0.05 if float(z_col_std[d_i].item()) < 0.15 else 0.0)
        deq_shape = (1, cfg.in_dim) if z_tr_t.ndim == 2 else (1, 1, cfg.in_dim)
        deq_scale = torch.tensor(deq_vals, dtype=z_tr_t.dtype, device=z_tr_t.device).view(*deq_shape)

        best_val = float("inf")
        best_state: dict[str, Tensor] | None = None
        stale_epochs = 0

        for _epoch in range(cfg.max_epochs):
            self.train()
            perm_t = torch.randperm(n_tr, device=z_tr_t.device)
            for start in range(0, n_tr, eff_bs):
                idx = perm_t[start : start + eff_bs]
                zb = z_tr_t[idx]
                zb_in = zb + deq_scale * torch.randn_like(zb) if float(deq_scale.max().item()) > 0.0 else zb
                ldb = ld_tr_t[idx]
                zhb = z_hist_t[idx] if z_hist_t is not None else None
                lp, log_post, mu_pred, _, _ = self._eval_z(zb_in, ldb, x_hist_norm=zhb)
                loss = -lp.mean() / float(cfg.in_dim)
                prec_reg = shrink_w * (self.base.raw_tril * self.base.tril_mask.unsqueeze(0)).pow(2).mean()
                loss = loss + prec_reg

                if y_tr_t is not None and log_post is not None:
                    loss = loss + cfg.cls_weight * F.nll_loss(log_post, y_tr_t[idx])

                if mu_pred is not None and cfg.forecast_l1_weight > 0.0:
                    zt_cmp = zb.unsqueeze(1) if zb.ndim == 2 else zb
                    loss = loss + cfg.forecast_l1_weight * F.smooth_l1_loss(mu_pred[:, : zt_cmp.shape[1], :], zt_cmp)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
                optimizer.step()
            scheduler.step()

            if z_va_t is not None and ld_va_t is not None:
                self.eval()
                with torch.no_grad():
                    nv_eval = min(4096, z_va_t.shape[0])
                    va_lp, va_log_post, va_mu, _, _ = self._eval_z(
                        z_va_t[:nv_eval],
                        ld_va_t[:nv_eval],
                        x_hist_norm=z_hv_t[:nv_eval] if z_hv_t is not None else None,
                    )
                    val_metric = float((-va_lp).mean().item()) / float(cfg.in_dim)
                    if y_va_t is not None and va_log_post is not None:
                        val_metric += float((cfg.cls_weight * F.nll_loss(va_log_post, y_va_t[:nv_eval])).item())
                    if va_mu is not None and cfg.forecast_l1_weight > 0.0:
                        zt_cmp = z_va_t[:nv_eval].unsqueeze(1) if z_va_t.ndim == 2 else z_va_t[:nv_eval]
                        l1_val = F.smooth_l1_loss(va_mu[:, : zt_cmp.shape[1], :], zt_cmp)
                        val_metric += float((cfg.forecast_l1_weight * l1_val).item())

                if val_metric < best_val - 1e-4:
                    best_val = val_metric
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= cfg.patience:
                        break

        if best_state is not None:
            self.load_state_dict(best_state)

        # Post-hoc validation temperature calibration (does not alter exact generative log_prob)
        if y_va_t is not None and z_va_t is not None and ld_va_t is not None and cfg.num_classes >= 2:
            self.eval()
            with torch.no_grad():
                _, va_log_post, _, _, _ = self._eval_z(z_va_t, ld_va_t, x_hist_norm=None)
            if va_log_post is not None:
                log_t = nn.Parameter(torch.zeros(1, device=va_log_post.device, dtype=va_log_post.dtype))
                t_opt = torch.optim.Adam([log_t], lr=0.05)
                for _ in range(80):
                    t_opt.zero_grad(set_to_none=True)
                    temp = torch.exp(log_t.clamp(-2.0, 3.0))
                    t_loss = F.nll_loss(F.log_softmax(va_log_post / temp, dim=-1), y_va_t)
                    t_loss.backward()
                    t_opt.step()
                with torch.no_grad():
                    self.cls_temperature.fill_(float(torch.exp(log_t.clamp(-2.0, 3.0)).item()))

        self.eval()
        return self

    @torch.no_grad()
    def predict_all(
        self,
        x: Any = None,
        *,
        x_hist: Any = None,
        num_samples: int = 48,
        batch_size: int = 512,
    ) -> TailFlowOutput:
        """Single unified inference pass returning density, class_probs, forecast quantiles, & AD scores."""
        self._ensure_built()
        self.eval()
        if x is None and x_hist is None:
            raise ValueError("Provide at least one of x or x_hist")

        dev = torch.device(self.config.device)

        # Forecasts in batched chunks to bound memory when num_samples * H is large
        f_mean_list: list[Tensor] = []
        f_q10_list: list[Tensor] = []
        f_q50_list: list[Tensor] = []
        f_q90_list: list[Tensor] = []

        xh_all_t: Tensor | None = None
        xh_norm_all: Tensor | None = None
        mu0_all_t: Tensor | None = None
        if self.locator is not None and self.temporal_ctx is not None and x_hist is not None:
            xh_np = (
                x_hist.detach().cpu().numpy() if isinstance(x_hist, Tensor) else np.asarray(x_hist, dtype=np.float64)
            )
            xh_all_t = self._to_device(xh_np)
            xh_norm_all = (xh_all_t - self.hist_mean) / self.hist_std
            mu0_all_t = torch.cat(
                [self.locator(xh_all_t[s : s + 512]) for s in range(0, xh_all_t.shape[0], 512)],
                dim=0,
            )

        if self.temporal_ctx is not None and xh_norm_all is not None and mu0_all_t is not None and num_samples > 0:
            n_h = xh_norm_all.shape[0]
            h_len = self.config.horizon
            chunk_f = max(1, min(batch_size, 128))
            for start in range(0, n_h, chunk_f):
                xhn_b = xh_norm_all[start : start + chunk_f]
                mu0_b = mu0_all_t[start : start + chunk_f]
                bs = xhn_b.shape[0]
                delta_mu, log_scale, ctx = self.temporal_ctx(xhn_b)
                ctx_flat = ctx.reshape(bs * h_len, -1)
                u_samp = self.base.sample(num_samples, bs * h_len, dev, xhn_b.dtype)
                u_flat = u_samp.reshape(num_samples * bs * h_len, self.config.in_dim)
                ctx_rep = (
                    ctx_flat.unsqueeze(0).expand(num_samples, bs * h_len, -1).reshape(num_samples * bs * h_len, -1)
                )
                eps_flat, _ = self._flow_inverse(u_flat, context=ctx_rep)
                eps_s = eps_flat.view(num_samples, bs, h_len, self.config.in_dim)
                z_r_s = delta_mu.unsqueeze(0) + torch.exp(log_scale).unsqueeze(0) * eps_s
                r_s, _ = self.pit.inverse(z_r_s)
                x_s = mu0_b.unsqueeze(0) + r_s
                if num_samples >= 8:
                    trim = max(1, num_samples // 10)
                    x_sorted = torch.sort(x_s, dim=0).values
                    f_mean_b = x_sorted[trim:-trim].mean(dim=0)
                else:
                    f_mean_b = x_s.mean(dim=0)
                f_mean_list.append(f_mean_b.cpu())
                f_q10_list.append(torch.quantile(x_s, 0.10, dim=0).cpu())
                f_q50_list.append(torch.quantile(x_s, 0.50, dim=0).cpu())
                f_q90_list.append(torch.quantile(x_s, 0.90, dim=0).cpu())

        if x is not None:
            x_np, _, _ = self._coerce_x(x, fit=False)
            if mu0_all_t is not None:
                mu0_np = mu0_all_t.cpu().numpy().astype(np.float64)
                mu0_eval = mu0_np[:, 0, :] if x_np.ndim == 2 else mu0_np[:, : x_np.shape[1], :]
                r_np = x_np - mu0_eval
            else:
                r_np = x_np
            marg_lp_np = self.pit.marginal_log_prob_np(r_np)
            z_np, ld_np = self.pit.forward_np(r_np)
            z_all = self._to_device(z_np)
            ld_all = self._to_device(ld_np.sum(axis=-1))

            lp_chunks: list[Tensor] = []
            post_chunks: list[Tensor] = []
            step_chunks: list[Tensor] = []
            base_lp_chunks: list[Tensor] = []
            n = z_all.shape[0]
            for start in range(0, n, batch_size):
                zb = z_all[start : start + batch_size]
                ldb = ld_all[start : start + batch_size]
                zhb = xh_norm_all[start : start + batch_size] if xh_norm_all is not None else None
                lp_b, lpost_b, _, slp_b, base_lp_b = self._eval_z(zb, ldb, x_hist_norm=zhb)
                lp_chunks.append(lp_b.cpu())
                base_lp_chunks.append(base_lp_b.cpu())
                if lpost_b is not None:
                    temp = self.cls_temperature.cpu().clamp(min=1e-2)
                    post_chunks.append(F.softmax(lpost_b.cpu() / temp, dim=-1))
                if slp_b is not None:
                    step_chunks.append(slp_b.cpu())

            log_prob = torch.cat(lp_chunks, dim=0)
            class_probs = torch.cat(post_chunks, dim=0) if post_chunks else None
            step_lp = torch.cat(step_chunks, dim=0) if step_chunks else None
            marg_lp_t = torch.as_tensor(marg_lp_np, dtype=torch.float32)
            latent_anom_t = -torch.cat(base_lp_chunks, dim=0)
            latent_anom: Tensor | None = latent_anom_t
            anom_score = latent_anom_t if self.locator is None else -log_prob
        else:
            assert f_mean_list
            f_mean_cat = torch.cat(f_mean_list, dim=0)
            n = f_mean_cat.shape[0]
            log_prob = torch.zeros(n, dtype=torch.float32)
            marg_lp_t = torch.zeros((n, self.config.in_dim), dtype=torch.float32)
            anom_score = torch.zeros(n, dtype=torch.float32)
            latent_anom = None
            class_probs = None
            step_lp = None

        evt_p: FloatArray | None = None
        evt_b: FloatArray | None = None
        if x is not None and self.evt_detector is not None:
            alerts = self.evt_detector.score_batch(anom_score.numpy().astype(np.float64))
            evt_p = np.array([a.exceedance_prob for a in alerts], dtype=np.float64)
            evt_b = np.array([a.surprise_bits for a in alerts], dtype=np.float64)

        return TailFlowOutput(
            log_prob=log_prob,
            marginal_log_prob=marg_lp_t,
            anomaly_score=anom_score,
            class_probs=class_probs,
            forecast_mean=torch.cat(f_mean_list, dim=0) if f_mean_list else None,
            forecast_q10=torch.cat(f_q10_list, dim=0) if f_q10_list else None,
            forecast_q50=torch.cat(f_q50_list, dim=0) if f_q50_list else None,
            forecast_q90=torch.cat(f_q90_list, dim=0) if f_q90_list else None,
            step_log_prob=step_lp,
            latent_anomaly_score=latent_anom,
            evt_p_value=evt_p,
            evt_surprise_bits=evt_b,
        )

    def fit_evt(
        self,
        x_calib: NDArray[Any] | Tensor,
        *,
        x_hist_calib: NDArray[Any] | Tensor | None = None,
        window_size: int = 500,
        refit_stride: int = 64,
        threshold_quantile: float = 0.95,
        alarm_alpha: float = 0.05,
        exclude_anomalies: bool = True,
        exclude_alpha: float | None = None,
        min_consecutive_to_exclude: int = 1,
        winsorize_alpha: float | None = None,
        max_consecutive_exclusions: int | None = None,
    ) -> TailFlow:
        """Fit an internal causal StreamingEVTDetector over validation anomaly NLL scores.

        Note:
            Legacy ``exclude_anomalies=True, min_consecutive_to_exclude=1`` defaults are
            retained for pre-``v0.8.0`` backwards compatibility (``TODO(TD-012)``). On long
            streaming deployments, pass ``exclude_anomalies=False`` for strict alarm-budget
            calibration or ``exclude_alpha=0.02, min_consecutive_to_exclude=3,
            winsorize_alpha=0.01, max_consecutive_exclusions=window_size`` (``HYP-012``
            burst-SPOT) to avoid the finite-window hard-exclusion right-tail censoring ratchet.
        """
        out = self.predict_all(x_calib, x_hist=x_hist_calib, num_samples=0)
        det = StreamingEVTDetector(
            window_size=window_size,
            refit_stride=refit_stride,
            threshold_quantile=threshold_quantile,
            alarm_alpha=alarm_alpha,
            min_warmup=min(50, max(20, len(out.anomaly_score) // 2)),
            exclude_anomalies=exclude_anomalies,
            exclude_alpha=exclude_alpha,
            min_consecutive_to_exclude=min_consecutive_to_exclude,
            winsorize_alpha=winsorize_alpha,
            max_consecutive_exclusions=max_consecutive_exclusions,
        )
        det.warmup(out.anomaly_score.numpy().astype(np.float64))
        self.evt_detector = det
        return self

    def log_prob(self, x: Any, *, x_hist: Any = None) -> FloatArray:
        """Convenience density query returning NumPy (B,) exact log p(x)."""
        return cast(FloatArray, self.predict_all(x, x_hist=x_hist, num_samples=0).log_prob.numpy().astype(np.float64))

    def predict_proba(self, x: Any) -> FloatArray:
        """Convenience classifier query returning NumPy (B, C) calibrated Bayes posteriors."""
        out = self.predict_all(x, num_samples=0)
        if out.class_probs is None:
            raise ValueError("TailFlow was not fitted with num_classes >= 2")
        return cast(FloatArray, out.class_probs.numpy().astype(np.float64))

    def predict(
        self,
        x: Any = None,
        *,
        x_hist: Any = None,
        num_samples: int = 64,
    ) -> NDArray[Any]:
        """Scikit-learn style unified ``.predict()`` across classification, forecasting, and AD.

        - If fitted with class labels (``num_classes >= 2``): returns predicted class labels
          in their original label dtype/values.
        - Else if temporal forecasting (``lookback > 0`` and ``x_hist`` given without ``x``):
          returns ``(B, H, D)`` trimmed forecast means.
        - Else if EVT calibration is attached: returns boolean anomaly flags (``p < alpha``).
        - Else (unsupervised tabular/density): returns ``(B,)`` anomaly scores.
        """
        self._ensure_built()
        if self.config.num_classes >= 2 and x is not None:
            probs = self.predict_proba(x)
            idx = np.argmax(probs, axis=-1)
            if self._classes is not None:
                return np.asarray(self._classes[idx])
            return np.asarray(idx)
        if self.locator is not None and x_hist is not None and x is None:
            return self.forecast(x_hist, num_samples=num_samples)["mean"]
        out = self.predict_all(x, x_hist=x_hist, num_samples=0)
        if out.evt_p_value is not None and self.evt_detector is not None:
            return np.asarray(out.evt_p_value < self.evt_detector.alarm_alpha, dtype=bool)
        return cast(NDArray[Any], out.anomaly_score.numpy().astype(np.float64))

    @torch.no_grad()
    def transform(
        self,
        x: Any,
        *,
        x_hist: Any = None,
        batch_size: int = 512,
    ) -> FloatArray:
        """Exact forward bijective mapping ``x -> u = f_theta(PIT(x))`` into latent Student-t space."""
        self._ensure_built()
        self.eval()
        x_np, _, _ = self._coerce_x(x, fit=False)

        if self.locator is not None and self.temporal_ctx is not None and x_hist is not None:
            xh_np = (
                x_hist.detach().cpu().numpy() if isinstance(x_hist, Tensor) else np.asarray(x_hist, dtype=np.float64)
            )
            xh_t = self._to_device(xh_np)
            xh_norm = (xh_t - self.hist_mean) / self.hist_std
            mu0 = self.locator(xh_t)
            mu0_np = mu0.cpu().numpy().astype(np.float64)
            mu0_e = mu0_np[:, 0, :] if x_np.ndim == 2 else mu0_np[:, : x_np.shape[1], :]
            r_np = x_np - mu0_e
            z_np, _ = self.pit.forward_np(r_np)
            z_all = self._to_device(z_np)
            if z_all.ndim == 2:
                z_all = z_all.unsqueeze(1)
            b, h_eval, d = z_all.shape
            delta_mu, log_scale, ctx = self.temporal_ctx(xh_norm)
            eps = (z_all - delta_mu[:, :h_eval, :]) * torch.exp(-log_scale[:, :h_eval, :])
            u_flat, _ = self._flow_forward(
                eps.reshape(b * h_eval, d),
                context=ctx[:, :h_eval, :].reshape(b * h_eval, -1),
            )
            u_out = u_flat.view(b, h_eval, d).cpu().numpy().astype(np.float64)
            return cast(FloatArray, u_out[:, 0, :] if x_np.ndim == 2 else u_out)

        z_np, _ = self.pit.forward_np(x_np)
        z_all = self._to_device(z_np)
        chunks: list[NDArray[Any]] = []
        for start in range(0, z_all.shape[0], batch_size):
            u_b, _ = self._flow_forward(z_all[start : start + batch_size], context=None)
            chunks.append(u_b.cpu().numpy().astype(np.float64))
        return cast(FloatArray, np.concatenate(chunks, axis=0))

    @torch.no_grad()
    def inverse_transform(
        self,
        u: NDArray[Any] | Tensor,
        *,
        x_hist: Any = None,
        batch_size: int = 512,
    ) -> FloatArray:
        """Exact inverse bijective mapping ``u -> x = PIT^-1(f_theta^-1(u))`` back to input space."""
        self._ensure_built()
        self.eval()
        u_np = u.detach().cpu().numpy() if isinstance(u, Tensor) else np.asarray(u, dtype=np.float64)
        if u_np.ndim == 1:
            u_np = u_np[:, None]
        u_all = self._to_device(u_np)

        if self.locator is not None and self.temporal_ctx is not None and x_hist is not None:
            xh_np = (
                x_hist.detach().cpu().numpy() if isinstance(x_hist, Tensor) else np.asarray(x_hist, dtype=np.float64)
            )
            xh_t = self._to_device(xh_np)
            xh_norm = (xh_t - self.hist_mean) / self.hist_std
            mu0 = self.locator(xh_t)
            was_2d = u_all.ndim == 2
            u_3d = u_all.unsqueeze(1) if was_2d else u_all
            b, h_eval, d = u_3d.shape
            delta_mu, log_scale, ctx = self.temporal_ctx(xh_norm)
            eps_flat, _ = self._flow_inverse(
                u_3d.reshape(b * h_eval, d),
                context=ctx[:, :h_eval, :].reshape(b * h_eval, -1),
            )
            z_r = delta_mu[:, :h_eval, :] + torch.exp(log_scale[:, :h_eval, :]) * eps_flat.view(b, h_eval, d)
            r_rec, _ = self.pit.inverse_np(z_r.cpu().numpy().astype(np.float64))
            mu0_np = mu0[:, :h_eval, :].cpu().numpy().astype(np.float64)
            x_rec = mu0_np + r_rec
            return cast(FloatArray, x_rec[:, 0, :] if was_2d else x_rec)

        z_chunks: list[NDArray[Any]] = []
        for start in range(0, u_all.shape[0], batch_size):
            z_b, _ = self._flow_inverse(u_all[start : start + batch_size], context=None)
            z_chunks.append(z_b.cpu().numpy().astype(np.float64))
        z_rec = np.concatenate(z_chunks, axis=0)
        x_rec, _ = self.pit.inverse_np(z_rec)
        return cast(FloatArray, x_rec.astype(np.float64, copy=False))

    def fit_transform(self, x: Any, y: Any = None, **fit_kwargs: Any) -> FloatArray:
        """Fit on *x* (and optional *y* / *target*) and return exact latent coordinates ``u``."""
        self.fit(x, y, **fit_kwargs)
        return cast(FloatArray, self.transform(x, x_hist=fit_kwargs.get("x_hist")))

    def score(self, x: Any, y: Any = None, *, x_hist: Any = None) -> float:
        """Scikit-learn compatible scalar score: accuracy when labeled, mean exact log-likelihood otherwise."""
        self._ensure_built()
        if y is None and self.config.num_classes >= 2 and self._tabular_adapter is not None:
            tgt = self._tabular_adapter.target_name
            if tgt is not None and is_tabular_arrow_like(x):
                tbl = coerce_to_arrow(x)
                if tgt in tbl.schema.names:
                    y = tbl.column(tgt).to_numpy(zero_copy_only=False)
        if y is not None and self.config.num_classes >= 2:
            y_np = y.detach().cpu().numpy() if isinstance(y, Tensor) else np.asarray(y)
            preds = self.predict(x)
            return float(np.mean(preds == y_np))
        return float(np.mean(self.log_prob(x, x_hist=x_hist)))

    def predict_arrow(
        self,
        x: Any,
        *,
        x_hist: Any = None,
        keep_columns: bool = True,
        num_samples: int = 0,
    ) -> pa.Table:
        """Run a single unified pass and return a typed ``pyarrow.Table`` ready for ``db.write()``."""
        self._ensure_built()
        x_np, _, src_tbl = self._coerce_x(x, fit=False)
        out = self.predict_all(x_np, x_hist=x_hist, num_samples=num_samples)
        preds: NDArray[Any] | None = None
        probs_np: NDArray[Any] | None = None
        if out.class_probs is not None:
            probs_np = out.class_probs.numpy().astype(np.float64)
            idx = np.argmax(probs_np, axis=-1)
            preds = np.asarray(self._classes[idx]) if self._classes is not None else idx
        elif out.evt_p_value is not None and self.evt_detector is not None:
            preds = np.asarray(out.evt_p_value < self.evt_detector.alarm_alpha, dtype=bool)
        adapter = self._tabular_adapter or TabularArrowAdapter()
        return adapter.attach_predictions(
            src_tbl,
            prediction=preds,
            log_prob=out.log_prob.numpy().astype(np.float64),
            anomaly_score=out.anomaly_score.numpy().astype(np.float64),
            class_probs=probs_np,
            classes=self._classes,
            evt_p_value=out.evt_p_value,
            evt_surprise_bits=out.evt_surprise_bits,
            keep_columns=keep_columns,
        )

    @classmethod
    def from_db(
        cls,
        db_or_uri: DatabaseConnector | str | Path,
        table_or_query: str,
        *,
        target: str | None = None,
        features: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        time_col: str | None = None,
        connect_kwargs: dict[str, Any] | None = None,
        **config_kwargs: Any,
    ) -> TailFlow:
        """One-liner: connect via Arrow-native (or ODBC fallback), load table/SQL, and fit ``TailFlow``."""
        if isinstance(db_or_uri, DatabaseConnector):
            owns = False
            db = db_or_uri
        else:
            owns = True
            db = connect(db_or_uri, **(connect_kwargs or {}))
        try:
            stripped = table_or_query.strip()
            ref = (
                db.sql(stripped)
                if (" " in stripped or stripped.lower().startswith(("select ", "with ")))
                else db.table(stripped)
            )
            model = cls(**config_kwargs)
            return model.fit(ref, target=target, features=features, exclude=exclude, time_col=time_col)
        finally:
            if owns:
                db.close()

    def forecast(
        self,
        x_hist: Any,
        *,
        num_samples: int = 64,
    ) -> dict[str, FloatArray]:
        """Convenience multi-horizon probabilistic forecast dictionary (mean, q10, q50, q90)."""
        out = self.predict_all(x=None, x_hist=x_hist, num_samples=num_samples)
        assert out.forecast_mean is not None
        assert out.forecast_q10 is not None and out.forecast_q50 is not None and out.forecast_q90 is not None
        return {
            "mean": out.forecast_mean.numpy().astype(np.float64),
            "q10": out.forecast_q10.numpy().astype(np.float64),
            "q50": out.forecast_q50.numpy().astype(np.float64),
            "q90": out.forecast_q90.numpy().astype(np.float64),
        }

    def score_anomalies(
        self,
        x: Any,
        *,
        x_hist: Any = None,
        mode: Literal["auto", "latent", "nll"] = "auto",
    ) -> FloatArray:
        """Return (B,) anomaly scores ('auto': latent for tabular, nll for temporal)."""
        out = self.predict_all(x, x_hist=x_hist, num_samples=0)
        if mode == "latent":
            assert out.latent_anomaly_score is not None
            return cast(FloatArray, out.latent_anomaly_score.numpy().astype(np.float64))
        if mode == "nll":
            return cast(FloatArray, (-out.log_prob).numpy().astype(np.float64))
        if mode == "auto":
            return cast(FloatArray, out.anomaly_score.numpy().astype(np.float64))
        raise ValueError(f"Unsupported anomaly scoring mode: {mode!r}")

    def score_sequence_anomalies(
        self,
        series: NDArray[Any],
        *,
        history_seed: NDArray[Any] | None = None,
        window_size: int = 500,
        refit_stride: int = 64,
        threshold_quantile: float = 0.95,
        alarm_alpha: float = 0.05,
        exclude_anomalies: bool = True,
        exclude_alpha: float | None = None,
        min_consecutive_to_exclude: int = 1,
        winsorize_alpha: float | None = None,
        max_consecutive_exclusions: int | None = None,
    ) -> dict[str, FloatArray]:
        """Score a continuous (T, D) stream strictly causally (one step ahead, zero lookahead).

        Note:
            Legacy ``exclude_anomalies=True, min_consecutive_to_exclude=1`` defaults are
            retained for pre-``v0.8.0`` backwards compatibility (``TODO(TD-012)``). On long
            streaming deployments, pass ``exclude_anomalies=False`` for strict alarm-budget
            calibration or ``exclude_alpha=0.02, min_consecutive_to_exclude=3,
            winsorize_alpha=0.01, max_consecutive_exclusions=window_size`` (``HYP-012``
            burst-SPOT) to avoid the finite-window hard-exclusion right-tail censoring ratchet.
        """
        arr = np.asarray(series, dtype=np.float64)
        n_t, d = arr.shape
        raw_nll = np.zeros(n_t, dtype=np.float64)

        if self.temporal_ctx is not None:
            l_len = self.config.lookback
            seed = (
                np.asarray(history_seed[-l_len:], dtype=np.float64)
                if history_seed is not None and len(history_seed) >= l_len
                else np.repeat(arr[:1], l_len, axis=0)
            )
            full = np.concatenate((seed, arr), axis=0)
            x_hist = np.stack([full[i : i + l_len] for i in range(n_t)], axis=0)
            x_tgt = arr[:, None, :]  # horizon index 0
            raw_nll = self.score_anomalies(x_tgt, x_hist=x_hist)
        else:
            raw_nll = self.score_anomalies(arr)

        det = StreamingEVTDetector(
            window_size=window_size,
            refit_stride=refit_stride,
            threshold_quantile=threshold_quantile,
            alarm_alpha=alarm_alpha,
            min_warmup=min(100, max(20, window_size // 4)),
            exclude_anomalies=exclude_anomalies,
            exclude_alpha=exclude_alpha,
            min_consecutive_to_exclude=min_consecutive_to_exclude,
            winsorize_alpha=winsorize_alpha,
            max_consecutive_exclusions=max_consecutive_exclusions,
        )
        min_seed = self.config.lookback + 20 if self.temporal_ctx is not None else 20
        if history_seed is not None and len(history_seed) > min_seed:
            if self.temporal_ctx is not None:
                xh_seed, xf_seed = self.build_temporal_windows(history_seed, self.config.lookback, 1)
                det.warmup(self.score_anomalies(xf_seed, x_hist=xh_seed)[-window_size:])
            else:
                det.warmup(self.score_anomalies(history_seed)[-window_size:])

        alerts = det.score_batch(raw_nll)
        return {
            "raw_nll": raw_nll,
            "evt_bits": np.array([a.surprise_bits for a in alerts], dtype=np.float64),
            "evt_p_value": np.array([a.exceedance_prob for a in alerts], dtype=np.float64),
        }

    def save(self, path: str | Path) -> None:
        """Persist model configuration, PIT state, PyTorch weights, EVT state, and Arrow schema adapter."""
        self._ensure_built()
        payload = {
            "config": self.config,
            "pit": self.pit.state_dict(),
            "model_state": self.state_dict(),
            "evt": self.evt_detector.state_dict() if self.evt_detector is not None else None,
            "classes": self._classes,
            "tabular_adapter": self._tabular_adapter.state_dict() if self._tabular_adapter is not None else None,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> TailFlow:
        """Load a persisted TailFlow model checkpoint cleanly."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg: TailFlowConfig = payload["config"]
        if device is not None:
            cfg.device = device
        model = cls(cfg)
        model.pit.load_state_dict(payload["pit"])
        model.load_state_dict(payload["model_state"])
        model._classes = payload.get("classes")
        adapter_state = payload.get("tabular_adapter")
        if adapter_state is not None:
            model._tabular_adapter = TabularArrowAdapter.from_state_dict(adapter_state)
        evt_state = payload.get("evt")
        if evt_state is not None:
            det = StreamingEVTDetector()
            det.load_state_dict(evt_state)
            model.evt_detector = det
        model.to(torch.device(cfg.device))
        model.eval()
        return model


__all__ = [
    "GPDMarginalPIT",
    "TailFlow",
    "TailFlowConfig",
    "TailFlowOutput",
]
