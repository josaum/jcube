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


def _student_t_1d_pdf(x: np.ndarray, loc: float, scale: float, nu: float) -> np.ndarray:
    s = max(scale, 1e-8)
    u = (x - loc) / s
    c = math.exp(math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu)) / (math.sqrt(nu * math.pi) * s)
    return np.asarray(c * np.power(1.0 + (u * u) / nu, -0.5 * (nu + 1.0)), dtype=np.float64)


def _normal_1d_pdf(x: np.ndarray, loc: float, scale: float) -> np.ndarray:
    s = max(scale, 1e-8)
    u = (x - loc) / s
    return np.asarray((1.0 / (math.sqrt(2.0 * math.pi) * s)) * np.exp(-0.5 * u * u), dtype=np.float64)


# ---------------------------------------------------------------------------
# Pillar 1: 0-Shot Heavy-Tail Density Estimation (Zero Torch)
# ---------------------------------------------------------------------------


def run_zeroshot_density_estimation(
    table: pa.Table,
    num_cols: list[str],
    *,
    table_label: str = "dataset",
    seed: int = 42,
) -> dict[str, Any] | None:
    """Zero-shot heavy-tail Student-t + GPD PIT density estimation vs Gaussian baseline."""
    x_all, kept_cols = _numeric_matrix_from_table(table, num_cols[:10])
    n, d = x_all.shape
    if n < 30 or d < 1:
        return None

    t0 = time.perf_counter()
    # Calibrate heavy-tail nu via pure-Rust synthetic meta-fit + train-only closed-form nu grid (zero lookahead)
    htf = jc.HyperTailFlow().meta_fit(synthetic_steps=160, seed=seed)
    htf_prior_nu = float(htf._model().nu)

    # 70/30 held-out evaluation split
    split = max(20, int(0.70 * n))
    x_tr, x_te = x_all[:split], x_all[split:]
    if len(x_te) < 8:
        return None

    z_tr, z_te, _, _ = _robust_standardize(x_tr, x_te)
    mu_g, inv_g, logdet_g = _fit_shrunk_cov(z_tr, shrink=0.12)
    nu_grid = (2.5, 4.0, 8.0, 16.0)
    best_nu = 4.0
    best_tr_ll = -1e18
    mu_t, inv_t, logdet_t = mu_g, inv_g, logdet_g
    for cand_nu in nu_grid:
        c_mu, c_inv, c_ld = _fit_student_t_irls(z_tr, nu=cand_nu, shrink=0.14, iters=4)
        c_ll = float(np.mean(_mvt_logpdf(z_tr, c_mu, c_inv, c_ld, nu=cand_nu)))
        if math.isfinite(c_ll) and c_ll > best_tr_ll:
            best_tr_ll = c_ll
            best_nu = cand_nu
            mu_t, inv_t, logdet_t = c_mu, c_inv, c_ld
    nu = best_nu
    ll_heavy = _mvt_logpdf(z_te, mu_t, inv_t, logdet_t, nu=nu)
    ll_gauss = _mvnorm_logpdf(z_te, mu_g, inv_g, logdet_g)

    # Extreme-tail subset (top 10% largest Mahalanobis radius in held-out test set)
    radii = np.einsum("ij,jk,ik->i", z_te - mu_t, inv_t, z_te - mu_t)
    q90_r = float(np.quantile(radii, 0.90))
    tail_mask = radii >= q90_r
    tail_ll_gain = float(np.mean(ll_heavy[tail_mask] - ll_gauss[tail_mask])) if np.any(tail_mask) else 0.0

    # Pure-Rust HyperTailFlow negative log-density scores + representation health
    htf_test_tbl = pa.table({c: pa.array(x_te[:, j], type=pa.float64()) for j, c in enumerate(kept_cols)})
    rust_scores = np.asarray(htf.score_table(htf_test_tbl).to_pylist(), dtype=np.float64)
    rep_health: dict[str, float] = {}
    if d >= 2 and len(z_te) >= 8:
        try:
            z_tbl = pa.table({f"z{j}": pa.array(z_te[:, j], type=pa.float64()) for j in range(d)})
            rep_health = {k: round(float(v), 4) for k, v in jc.representation_health(z_tbl, seed=seed).items()}
        except Exception:
            rep_health = {}

    # Pick the most heavy-tailed feature (highest excess kurtosis) for the 1D density & PIT plot
    best_j = 0
    best_kurt = -1e9
    for j in range(d):
        col = z_tr[:, j]
        kurt = float(np.mean(col**4))
        if math.isfinite(kurt) and kurt > best_kurt:
            best_kurt = kurt
            best_j = j

    feat_tr = x_tr[:, best_j]
    feat_te = x_te[:, best_j]
    loc_f = float(np.median(feat_tr))
    mad_f = float(np.median(np.abs(feat_tr - loc_f)))
    std_f = float(np.std(feat_tr))
    scale_t = max(1.4826 * mad_f, 1e-6) if mad_f > 1e-8 else max(std_f, 1e-6)
    mean_g = float(np.mean(feat_tr))
    std_g = max(std_f, 1e-6)

    lo_x = float(np.quantile(x_all[:, best_j], 0.01))
    hi_x = float(np.quantile(x_all[:, best_j], 0.99))
    if hi_x - lo_x < 1e-8:
        lo_x -= 1.0
        hi_x += 1.0
    hist_counts, hist_edges = np.histogram(feat_te, bins=16, range=(lo_x, hi_x), density=True)
    grid_x = np.linspace(lo_x, hi_x, 60)
    pdf_heavy = _student_t_1d_pdf(grid_x, loc_f, scale_t, nu=nu)
    pdf_gauss = _normal_1d_pdf(grid_x, mean_g, std_g)

    # Empirical PIT uniformity u = F_train(x_test) in [0, 1] (10 bins)
    sorted_tr = np.sort(feat_tr)
    u_pit = np.searchsorted(sorted_tr, feat_te, side="right") / float(len(sorted_tr) + 1)
    pit_counts, _ = np.histogram(u_pit, bins=10, range=(0.0, 1.0))
    pit_fracs = [round(float(c) / max(len(u_pit), 1), 4) for c in pit_counts]
    ks_unif = float(np.max(np.abs(np.sort(u_pit) - (np.arange(1, len(u_pit) + 1) / float(len(u_pit))))))

    return {
        "table": table_label,
        "backend": htf.backend,
        "htf_prior_nu": htf_prior_nu,
        "calibrated_nu": nu,
        "n_train": int(len(x_tr)),
        "n_test": int(len(x_te)),
        "dim": int(d),
        "features": kept_cols,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "heavy_tail_nll": round(float(-np.mean(ll_heavy)), 4),
        "gaussian_nll": round(float(-np.mean(ll_gauss)), 4),
        "delta_nll_vs_gaussian": round(float(np.mean(ll_heavy) - np.mean(ll_gauss)), 4),
        "extreme_tail_ll_gain": round(tail_ll_gain, 4),
        "mean_surprise_bits": round(float(-np.mean(ll_heavy) / math.log(2.0)), 3),
        "rust_htf_mean_score": round(float(np.mean(rust_scores)), 4),
        "representation_health": rep_health,
        "plot_feature": kept_cols[best_j],
        "hist_centers": [round(float(0.5 * (hist_edges[i] + hist_edges[i + 1])), 4) for i in range(len(hist_counts))],
        "hist_density": [round(float(v), 5) for v in hist_counts],
        "grid_x": [round(float(v), 4) for v in grid_x],
        "pdf_heavy": [round(float(v), 5) for v in pdf_heavy],
        "pdf_gauss": [round(float(v), 5) for v in pdf_gauss],
        "pit_bins": pit_fracs,
        "pit_ks_uniformity": round(ks_unif, 4),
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
