"""Zero-torch Platonic Representation alignment, spectral JEPA, and cross-modal Procrustes tools.

Implements the core mathematical primitives of Balestriero & LeCun (Oct 2026),
*Proving and Improving the Platonic Representation Hypothesis with JEPAs*
(``arXiv:2610.39302v1``), strictly without PyTorch (``INV-002``):

- **Proposition 1 (`whiten_embeddings`, `fit_spectral_jepa`)**: Centered, unit-covariance
  ZCA whitening and closed-form whitened spectral JEPA minimizing
  ``E[||f(x) - f(x')||^2]`` subject to ``Cov(f) = I_k``, returning spectral eigengap
  ``delta = mu_k - mu_{k+1}`` (Theorem 2).
- **Proposition 2 & Section 5.1 (`fit_orthogonal_procrustes`)**: Single orthogonal
  rotation ``Q in O(k)`` (or Stiefel orthonormal-row map when ``d_a != d_b``) fitted on
  unlabeled cross-modal anchor pairs, plus theoretical transfer noise scale
  ``sigma = sqrt(c^{-2} - 1)``.
- **Theorem 3 (`scene_explained_fraction`)**: World-state explained fraction
  ``rho(f) = tr(C_f^{1/2}) / k`` and irreducible alignment-error lower bound
  ``2k * (1 - rho)``.
- **Sections 3 & 4.3 (`mutual_knn`, `unbiased_linear_cka`, `audit_platonic_alignment`)**:
  Fit-free Mutual k-NN, unbiased linear CKA (Song et al. 2012), held-out single-rotation
  retrieval R@1/R@5, and leading spectral-direction alignment (Figure 6).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _require_finite(arr: FloatArray, name: str) -> None:
    """Reject non-finite (NaN / Inf) inputs cleanly at public API boundaries (INV-014)."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")


@dataclass(frozen=True)
class Whitener:
    """Zero-mean, regularized ZCA whitening transform (``E[h]=0, Cov(h)=I``)."""

    mean: FloatArray
    matrix: FloatArray
    reg: float

    def transform(self, x: FloatArray) -> FloatArray:
        arr = np.asarray(x, dtype=np.float64)
        return np.asarray((arr - self.mean) @ self.matrix, dtype=np.float64)


@dataclass(frozen=True)
class SpectralJEPAEncoder:
    """Closed-form whitened spectral JEPA encoder (``arXiv:2610.39302v1`` Prop. 1)."""

    mean: FloatArray
    projection: FloatArray
    eigengap: float
    eigenvalues: tuple[float, ...]

    def encode(self, observations: FloatArray) -> FloatArray:
        arr = np.asarray(observations, dtype=np.float64)
        return np.asarray((arr - self.mean) @ self.projection, dtype=np.float64)


@dataclass(frozen=True)
class OrthogonalAlignment:
    """Single orthogonal/Stiefel cross-modal map ``source -> target`` (``arXiv:2610.39302v1`` Prop. 2)."""

    source_mean: FloatArray
    target_mean: FloatArray
    rotation: FloatArray  # shape (d_src, d_tgt) with orthonormal columns/rows
    source_dim: int
    target_dim: int
    n_pairs: int

    def map_source(self, source: FloatArray) -> FloatArray:
        arr = np.asarray(source, dtype=np.float64)
        return np.asarray((arr - self.source_mean) @ self.rotation + self.target_mean, dtype=np.float64)


def whiten_embeddings(
    x: FloatArray | Sequence[Sequence[float]],
    *,
    reg: float = 1e-2,
) -> tuple[FloatArray, Whitener]:
    """Center and ZCA-whiten embeddings to ``E[h] = 0, Cov(h) ≈ I`` (Prop. 1)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("whiten_embeddings requires a 2D array with at least 2 rows")
    _require_finite(arr, "x")
    mean = arr.mean(axis=0)
    centered = arr - mean
    cov = (centered.T @ centered) / max(len(arr) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    max_ev = max(float(eigvals[-1]), 1e-12)
    floor = max(float(reg) * max_ev, 1e-8)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, floor))
    zca = (eigvecs * inv_sqrt) @ eigvecs.T
    whitener = Whitener(mean=mean, matrix=zca, reg=float(reg))
    return whitener.transform(arr), whitener


def fit_spectral_jepa(
    left: FloatArray | Sequence[Sequence[float]],
    right: FloatArray | Sequence[Sequence[float]],
    *,
    latent_dim: int,
    reg: float = 1e-4,
) -> SpectralJEPAEncoder:
    """Fit exact closed-form whitened spectral JEPA on positive pairs ``(left, right)`` (Prop. 1).

    Minimizes ``E[||f(left) - f(right)||^2]`` subject to zero mean and unit covariance over
    training endpoints, returning the top-``latent_dim`` eigenvectors of the positive-pair kernel
    and the Theorem 2 spectral gap ``delta = mu_k - mu_{k+1}``.
    """
    xl = np.asarray(left, dtype=np.float64)
    xr = np.asarray(right, dtype=np.float64)
    if xl.ndim != 2 or xl.shape != xr.shape or len(xl) < 2:
        raise ValueError("left and right must be matching nonempty 2D matrices")
    _require_finite(xl, "left")
    _require_finite(xr, "right")
    d_in = xl.shape[1]
    k = int(latent_dim)
    if not 1 <= k <= d_in:
        raise ValueError(f"latent_dim must be in [1, {d_in}], got {k}")

    endpoints = np.concatenate((xl, xr), axis=0)
    mean = endpoints.mean(axis=0)
    centered = endpoints - mean
    cov = (centered.T @ centered) / float(len(endpoints))
    scale, axes = np.linalg.eigh(cov)
    floor = max(float(reg) * max(float(scale[-1]), 1e-12), 1e-10)
    whitener = axes / np.sqrt(np.maximum(scale, floor))

    diff = (xl - xr) @ whitener
    # Minimizing E[||diff||^2] corresponds to smallest eigenvalues of diff^T diff / N,
    # equivalently largest kernel eigenvalues mu_i = 1 - 0.5 * lambda_i.
    diff_eigs, dirs = np.linalg.eigh((diff.T @ diff) / float(len(diff)))
    kernel_eigs = np.clip(1.0 - 0.5 * diff_eigs, -1.0, 1.0)
    eigengap = float(kernel_eigs[k - 1] - kernel_eigs[k]) if k < d_in else float(kernel_eigs[k - 1])
    return SpectralJEPAEncoder(
        mean=mean,
        projection=np.asarray(whitener @ dirs[:, :k], dtype=np.float64),
        eigengap=max(eigengap, 0.0),
        eigenvalues=tuple(round(float(v), 6) for v in kernel_eigs[: min(d_in, k + 2)]),
    )


def fit_orthogonal_procrustes(
    source: FloatArray | Sequence[Sequence[float]],
    target: FloatArray | Sequence[Sequence[float]],
    *,
    center: bool = True,
) -> OrthogonalAlignment:
    """Fit one orthogonal rotation ``Q in O(k)`` (or Stiefel orthonormal map when ``d_s != d_t``).

    Matches ``arXiv:2610.39302v1`` Proposition 2 & §5.1: solves
    ``argmin_R ||(X_s - mu_s) R - (X_t - mu_t)||_F^2`` s.t. ``R^T R = I`` (or ``R R^T = I``).
    """
    xs = np.asarray(source, dtype=np.float64)
    xt = np.asarray(target, dtype=np.float64)
    if xs.ndim != 2 or xt.ndim != 2 or len(xs) != len(xt) or len(xs) < 2:
        raise ValueError("source and target must be 2D arrays with equal row count >= 2")
    _require_finite(xs, "source")
    _require_finite(xt, "target")
    src_mean = xs.mean(axis=0) if center else np.zeros(xs.shape[1], dtype=np.float64)
    tgt_mean = xt.mean(axis=0) if center else np.zeros(xt.shape[1], dtype=np.float64)
    xc_s = xs - src_mean
    xc_t = xt - tgt_mean
    u, _, vt = np.linalg.svd(xc_s.T @ xc_t, full_matrices=False)
    rot = np.asarray(u @ vt, dtype=np.float64)
    return OrthogonalAlignment(
        source_mean=src_mean,
        target_mean=tgt_mean,
        rotation=rot,
        source_dim=int(xs.shape[1]),
        target_dim=int(xt.shape[1]),
        n_pairs=int(len(xs)),
    )


def mutual_knn(
    x: FloatArray | Sequence[Sequence[float]],
    y: FloatArray | Sequence[Sequence[float]],
    *,
    k: int = 10,
) -> float:
    """Fit-free Mutual k-NN cross-modal alignment (Huh et al. 2024; ``arXiv:2610.39302v1`` §3).

    Returns mean overlap fraction ``|NN_k^X(i) ∩ NN_k^Y(i)| / k`` in ``[0, 1]`` (chance ``k/(N-1)``).
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or len(xa) != len(ya):
        raise ValueError("x and y must be 2D arrays with equal number of rows")
    _require_finite(xa, "x")
    _require_finite(ya, "y")
    n = len(xa)
    if n < 3:
        return 0.0
    k_eff = max(1, min(int(k), n - 1))

    def _cosine_nn(mat: FloatArray) -> list[set[int]]:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        unit = mat / norms
        sim = unit @ unit.T
        np.fill_diagonal(sim, -np.inf)
        top_idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        return [set(int(j) for j in row) for row in top_idx]

    nn_x = _cosine_nn(xa)
    nn_y = _cosine_nn(ya)
    overlaps = [len(a & b) / float(k_eff) for a, b in zip(nn_x, nn_y, strict=True)]
    return float(sum(overlaps) / float(n))


def unbiased_linear_cka(
    x: FloatArray | Sequence[Sequence[float]],
    y: FloatArray | Sequence[Sequence[float]],
) -> float:
    """Unbiased Linear CKA (Song et al. 2012; ``arXiv:2610.39302v1`` Table 3)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or len(xa) != len(ya):
        raise ValueError("x and y must be 2D arrays with equal number of rows")
    _require_finite(xa, "x")
    _require_finite(ya, "y")
    n = len(xa)
    if n < 4:
        return 0.0
    xc = xa - xa.mean(axis=0, keepdims=True)
    yc = ya - ya.mean(axis=0, keepdims=True)
    k_mat = xc @ xc.T
    l_mat = yc @ yc.T
    np.fill_diagonal(k_mat, 0.0)
    np.fill_diagonal(l_mat, 0.0)

    def _unbiased_hsic(a: FloatArray, b: FloatArray) -> float:
        sum_ab = float(np.sum(a * b))
        sum_a = float(np.sum(a))
        sum_b = float(np.sum(b))
        row_a = a.sum(axis=1)
        row_b = b.sum(axis=1)
        term1 = sum_ab
        term2 = (sum_a * sum_b) / float((n - 1) * (n - 2))
        term3 = (2.0 * float(np.dot(row_a, row_b))) / float(n - 2)
        return (term1 + term2 - term3) / float(n * (n - 3))

    hsic_xy = _unbiased_hsic(k_mat, l_mat)
    hsic_xx = _unbiased_hsic(k_mat, k_mat)
    hsic_yy = _unbiased_hsic(l_mat, l_mat)
    denom = math.sqrt(max(hsic_xx, 0.0) * max(hsic_yy, 0.0))
    if denom <= 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, hsic_xy / denom)))


def _top_k_principal_axes(centered: FloatArray, k: int) -> FloatArray:
    """Return top-``k`` orthonormal right singular vectors (shape ``(d, k)``) in ``O(N d^2 + d^3)``.

    Uses Gram eigendecomposition ``eigh(X^T X)`` when ``N > 2 d`` (identical principal subspace to
    ``svd(X)``, orders of magnitude faster on ``N >= 10k`` corpora), falling back to ``svd(X)``
    when ``N <= 2 d``.
    """
    n, d = centered.shape
    if n > 2 * d:
        gram = centered.T @ centered
        _, eigvecs = np.linalg.eigh(gram)
        return np.asarray(eigvecs[:, -k:][:, ::-1], dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return np.asarray(vt[:k].T, dtype=np.float64)


def scene_explained_fraction(
    embeddings: FloatArray | Sequence[Sequence[float]],
    state_ids: Sequence[Any],
    *,
    k: int | None = None,
    reg: float = 1e-3,
) -> dict[str, float]:
    """Compute Theorem 3 scene-explained fraction ``rho(f) = tr(C_f^{1/2}) / k`` (``arXiv:2610.39302v1`` §2.3).

    Measures how much of a whitened encoder's variance is explained by underlying world state
    (``state_ids`` with >= 2 repeated observations per state) vs modality-specific nuisance,
    and returns the Theorem 3 irreducible alignment error lower bound ``2k * (1 - rho)``.
    """
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or len(arr) != len(state_ids) or len(arr) < 4:
        raise ValueError("embeddings and state_ids must match with at least 4 rows")
    _require_finite(arr, "embeddings")
    d = arr.shape[1]
    k_eff = d if k is None else max(1, min(int(k), d))
    # Project to top-k principal directions BEFORE whitening so k_eff < d is deterministic
    # rather than selecting an arbitrary roundoff-dependent subspace of isotropic vectors.
    if k_eff < d:
        centered_arr = arr - arr.mean(axis=0, keepdims=True)
        arr = centered_arr @ _top_k_principal_axes(centered_arr, k_eff)
    w_emb, _ = whiten_embeddings(arr, reg=reg)

    groups: dict[Any, list[int]] = {}
    for idx, sid in enumerate(state_ids):
        groups.setdefault(sid, []).append(idx)

    multi_groups = [idxs for idxs in groups.values() if len(idxs) >= 2]
    if len(multi_groups) < 2:
        raise ValueError("Need at least 2 world states with >= 2 observations each to estimate rho(f)")

    # Unbiased within-state-variance corrected between-state covariance C_f = Cov(E[f(x) | z])
    n_states = len(multi_groups)
    means = np.vstack([w_emb[idxs].mean(axis=0) for idxs in multi_groups])
    m_centered = means - means.mean(axis=0, keepdims=True)
    cov_means = (m_centered.T @ m_centered) / max(n_states - 1, 1)
    within_corr = np.zeros((k_eff, k_eff), dtype=np.float64)
    for idxs in multi_groups:
        sub = w_emb[idxs]
        sub_c = sub - sub.mean(axis=0, keepdims=True)
        m_i = len(idxs)
        within_corr += (sub_c.T @ sub_c) / float(m_i * (m_i - 1))
    within_corr /= float(n_states)
    c_f = cov_means - within_corr
    c_f = 0.5 * (c_f + c_f.T)
    eigs = np.clip(np.linalg.eigvalsh(c_f), 0.0, 1.0)
    rho = float(np.sum(np.sqrt(eigs)) / float(k_eff))
    rho = max(0.0, min(1.0, rho))
    return {
        "rho": round(rho, 4),
        "k": float(k_eff),
        "n_multi_view_states": float(n_states),
        "theorem3_error_lower_bound": round(2.0 * float(k_eff) * (1.0 - rho), 4),
    }


def audit_platonic_alignment(
    mod_a: FloatArray | Sequence[Sequence[float]],
    mod_b: FloatArray | Sequence[Sequence[float]],
    *,
    modality_a_name: str = "modality_a",
    modality_b_name: str = "modality_b",
    k_nn: int = 10,
    cal_fraction: float = 0.60,
    seed: int = 42,
    normalization: str = "zca",
) -> dict[str, Any] | None:
    """Run a zero-torch Platonic Representation alignment audit (``arXiv:2610.39302v1`` §2–5).

    Fits one single Orthogonal Procrustes / Stiefel rotation strictly on calibration pairs
    (zero leakage) and scores held-out pairs on Mutual k-NN (vs chance), Unbiased Linear CKA,
    post-rotation cosine ``c``, theoretical transfer noise ``sigma = sqrt(c^{-2}-1)``,
    held-out retrieval R@1 / R@5, and top-direction spectral correlation (Figure 6).

    ``normalization`` selects either ``"zca"`` (regularized ZCA whitening, best when
    ``N_cal >> D``) or ``"l2"`` (centered L2 unit-sphere normalization, avoiding small-sample
    tail-noise amplification when ``N_cal ~ D``, matching ``HYP-015`` / Table 2).
    """
    if normalization not in {"zca", "l2"}:
        raise ValueError(f"normalization must be 'zca' or 'l2', got {normalization!r}")
    xa = np.asarray(mod_a, dtype=np.float64)
    xb = np.asarray(mod_b, dtype=np.float64)
    if xa.ndim != 2 or xb.ndim != 2 or len(xa) != len(xb) or len(xa) < 10:
        return None
    n = len(xa)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_cal = max(5, min(n - 5, int(round(cal_fraction * n))))
    cal_idx = perm[:n_cal]
    test_idx = perm[n_cal:]
    n_test = len(test_idx)
    if n_test < 5:
        return None

    # Normalize each modality independently using calibration split only (zero leakage)
    if normalization == "zca":
        _, wh_a = whiten_embeddings(xa[cal_idx], reg=0.05)
        _, wh_b = whiten_embeddings(xb[cal_idx], reg=0.05)
        za_cal, za_te = wh_a.transform(xa[cal_idx]), wh_a.transform(xa[test_idx])
        zb_cal, zb_te = wh_b.transform(xb[cal_idx]), wh_b.transform(xb[test_idx])
    else:
        ma = xa[cal_idx].mean(axis=0, keepdims=True)
        mb = xb[cal_idx].mean(axis=0, keepdims=True)
        za_cal = xa[cal_idx] - ma
        za_te = xa[test_idx] - ma
        zb_cal = xb[cal_idx] - mb
        zb_te = xb[test_idx] - mb
        za_cal = za_cal / np.maximum(np.linalg.norm(za_cal, axis=1, keepdims=True), 1e-12)
        za_te = za_te / np.maximum(np.linalg.norm(za_te, axis=1, keepdims=True), 1e-12)
        zb_cal = zb_cal / np.maximum(np.linalg.norm(zb_cal, axis=1, keepdims=True), 1e-12)
        zb_te = zb_te / np.maximum(np.linalg.norm(zb_te, axis=1, keepdims=True), 1e-12)

    # Fit-free alignment on held-out pairs (no fitted map at all)
    k_eff = max(2, min(int(k_nn), n_test - 1))
    m_knn = mutual_knn(za_te, zb_te, k=k_eff)
    chance_knn = float(k_eff) / float(max(n_test - 1, 1))
    cka = unbiased_linear_cka(za_te, zb_te)

    # Single orthogonal rotation B -> A fitted strictly on calibration pairs (Prop. 2 & §5.1)
    align_b2a = fit_orthogonal_procrustes(zb_cal, za_cal, center=True)
    zb_te_rot = align_b2a.map_source(zb_te)

    # Normalize rows for cosine / retrieval evaluation
    na = np.linalg.norm(za_te, axis=1, keepdims=True)
    nb = np.linalg.norm(zb_te_rot, axis=1, keepdims=True)
    ua = za_te / np.where(na > 1e-12, na, 1.0)
    ub = zb_te_rot / np.where(nb > 1e-12, nb, 1.0)
    pair_cos = np.sum(ua * ub, axis=1)
    mean_cos = float(np.mean(pair_cos))
    rmse_unit = float(np.sqrt(np.mean(np.sum((ua - ub) ** 2, axis=1))))

    # Held-out cross-modal retrieval R@1 and R@5 (chance 1/N_test and min(5, N_test)/N_test)
    sim_mat = ub @ ua.T
    ranks = np.argsort(-sim_mat, axis=1)
    r1 = float(np.mean([1.0 if ranks[i, 0] == i else 0.0 for i in range(n_test)]))
    top5_k = min(5, n_test)
    r5 = float(np.mean([1.0 if i in ranks[i, :top5_k] else 0.0 for i in range(n_test)]))
    chance_r1 = 1.0 / float(n_test)

    # Leading spectral-direction correlation (Figure 6: alignment concentrates in top PCs)
    _, _, vt_a = np.linalg.svd(za_te - za_te.mean(axis=0, keepdims=True), full_matrices=False)
    top_dirs = min(6, vt_a.shape[0])
    dir_corrs: list[float] = []
    for d_i in range(top_dirs):
        pa_d = (za_te - za_te.mean(axis=0)) @ vt_a[d_i]
        pb_d = (zb_te_rot - zb_te_rot.mean(axis=0)) @ vt_a[d_i]
        denom = float(np.std(pa_d) * np.std(pb_d))
        c_d = abs(float(np.mean((pa_d - pa_d.mean()) * (pb_d - pb_d.mean())) / denom)) if denom > 1e-12 else 0.0
        dir_corrs.append(round(c_d, 3))

    # Section 5.1 theoretical noise scale sigma = sqrt(c^{-2} - 1) for noise-matched decoding
    sigma_transfer = round(math.sqrt(max(1.0 / (mean_cos * mean_cos) - 1.0, 0.0)), 3) if mean_cos > 0.05 else None
    foscttm_paired = foscttm(ua, ub)

    # Section 5.2 Pair-Free Geometric Alignment (explicitly shuffled unpaired clouds, scored on held-out test!)
    pf_summary: dict[str, Any] | None = None
    if n_test >= 8:
        try:
            zb_cal_unpaired = zb_cal[rng.permutation(len(zb_cal))]
            pf_res = align_without_pairs(
                zb_cal_unpaired,
                za_cal,
                max_dim=min(6, za_cal.shape[1], zb_cal.shape[1]),
                n_restarts=5,
                seed=seed,
            )
            zb_pf = pf_res.map_source(zb_te)
            za_pf = pf_res.project_target(za_te)
            na_p = np.linalg.norm(za_pf, axis=1, keepdims=True)
            nb_p = np.linalg.norm(zb_pf, axis=1, keepdims=True)
            ua_p = za_pf / np.where(na_p > 1e-12, na_p, 1.0)
            ub_p = zb_pf / np.where(nb_p > 1e-12, nb_p, 1.0)
            pf_fos = foscttm(ua_p, ub_p)
            pf_cos = float(np.mean(np.sum(ua_p * ub_p, axis=1)))
            sim_pf = ub_p @ ua_p.T
            rk_pf = np.argsort(-sim_pf, axis=1)
            pf_r1 = float(np.mean([1.0 if rk_pf[i, 0] == i else 0.0 for i in range(n_test)]))
            pf_r5 = float(np.mean([1.0 if i in rk_pf[i, :top5_k] else 0.0 for i in range(n_test)]))
            pf_summary = {
                "subspace_dim": pf_res.subspace_dim,
                "gw_loss": round(pf_res.gw_loss, 5),
                "foscttm": round(pf_fos, 4),
                "mean_cosine": round(pf_cos, 4),
                "retrieval_r1": round(pf_r1, 4),
                "retrieval_r5": round(pf_r5, 4),
            }
        except Exception:
            pf_summary = None

    return {
        "modality_a": modality_a_name,
        "modality_b": modality_b_name,
        "dim_a": int(xa.shape[1]),
        "dim_b": int(xb.shape[1]),
        "n_calibration_pairs": int(n_cal),
        "n_test_pairs": int(n_test),
        "k_nn": int(k_eff),
        "mutual_knn": round(m_knn, 4),
        "mutual_knn_chance": round(chance_knn, 4),
        "mutual_knn_lift": round(m_knn / max(chance_knn, 1e-9), 2),
        "unbiased_linear_cka": round(cka, 4),
        "procrustes_mean_cosine": round(mean_cos, 4),
        "procrustes_rmse_unit": round(rmse_unit, 4),
        "foscttm": round(foscttm_paired, 4),
        "retrieval_r1": round(r1, 4),
        "retrieval_r1_chance": round(chance_r1, 4),
        "retrieval_r1_lift": round(r1 / max(chance_r1, 1e-9), 2),
        "retrieval_r5": round(r5, 4),
        "leading_spectral_corrs": dir_corrs,
        "transfer_noise_sigma": sigma_transfer,
        "pair_free_alignment": pf_summary,
    }


def foscttm(
    x: FloatArray | Sequence[Sequence[float]],
    y: FloatArray | Sequence[Sequence[float]],
) -> float:
    """Fraction Of Samples Closer Than The True Match (``arXiv:2610.39302v1`` Table 4).

    Symmetric average over both directions ``x -> y`` and ``y -> x``. ``0.0`` is perfect, ``0.5`` is chance.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or xa.shape != ya.shape or len(xa) < 2:
        raise ValueError("x and y must be matching 2D arrays with at least 2 rows")
    _require_finite(xa, "x")
    _require_finite(ya, "y")
    n = len(xa)
    # Squared Euclidean distance matrix
    sq_x = np.sum(xa * xa, axis=1, keepdims=True)
    sq_y = np.sum(ya * ya, axis=1, keepdims=True)
    dists = np.maximum(sq_x + sq_y.T - 2.0 * (xa @ ya.T), 0.0)
    diag = np.diag(dists)
    closer_xy = np.sum(dists < diag[:, None], axis=1) / float(n - 1)
    closer_yx = np.sum(dists < diag[None, :], axis=0) / float(n - 1)
    return float(0.5 * (np.mean(closer_xy) + np.mean(closer_yx)))


def fit_multi_view_spectral_jepa(
    views_by_state: Sequence[FloatArray | Sequence[Sequence[float]]],
    *,
    latent_dim: int,
    reg: float = 1e-4,
    use_native: bool = True,
) -> SpectralJEPAEncoder:
    """Multi-view good-view spectral JEPA across ``m >= 2`` observations per world state (Thm. 1 & 4).

    Uses the exact ``O(D^2)`` algebraic identity
    ``sum_{a != b} v_a^T v_b = (sum_a v_a)^T (sum_a v_a) - sum_a v_a^T v_a``
    so memory remains ``O(D^2)`` regardless of the number of observations or views per state
    (mathematically identical to materializing all unordered within-state pairs ``(a < b)``).
    Dispatches to the pure-Rust ``jcube_platonic_spectral_fit_ipc`` kernel when available.
    """
    valid_states: list[FloatArray] = []
    dim: int | None = None
    for state_views in views_by_state:
        arr = np.asarray(state_views, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        _require_finite(arr, "views_by_state")
        if dim is None:
            dim = int(arr.shape[1])
        elif int(arr.shape[1]) != dim:
            raise ValueError(f"Inconsistent feature dim across states: expected {dim}, got {arr.shape[1]}")
        valid_states.append(arr)

    if len(valid_states) < 2 or dim is None:
        raise ValueError("Need at least 2 within-state multi-view groups to fit multi-view spectral JEPA")

    k = max(1, min(int(latent_dim), dim))

    if use_native and dim <= 2048:
        native_enc = _try_fit_multiview_spectral_rust(valid_states, latent_dim=k, reg=reg)
        if native_enc is not None:
            return native_enc

    # Exact O(D^2) NumPy fallback (matches Rust & all-pairs fit_spectral_jepa identically)
    total_w = 0.0
    mean = np.zeros(dim, dtype=np.float64)
    for arr in valid_states:
        w = float(len(arr) - 1)
        mean += w * arr.sum(axis=0)
        total_w += w * float(len(arr))
    mean /= total_w

    s_tot = np.zeros((dim, dim), dtype=np.float64)
    s_cross = np.zeros((dim, dim), dtype=np.float64)
    for arr in valid_states:
        vc = arr - mean
        w = float(len(arr) - 1)
        vtv = vc.T @ vc
        sv = vc.sum(axis=0, keepdims=True)
        s_tot += w * vtv
        s_cross += (sv.T @ sv) - vtv

    sigma = 0.5 * (s_tot + s_tot.T) / total_w
    c_pos = 0.5 * (s_cross + s_cross.T) / total_w

    ev_s, u_s = np.linalg.eigh(sigma)
    max_ev = max(float(ev_s[-1]), 1e-12)
    floor = max(float(reg) * max_ev, 1e-8)
    wh = (u_s * (1.0 / np.sqrt(np.maximum(ev_s, floor)))) @ u_s.T

    k_mat = wh @ c_pos @ wh
    k_mat = 0.5 * (k_mat + k_mat.T)
    ev_k, u_k = np.linalg.eigh(k_mat)
    order = np.argsort(ev_k)[::-1]
    ev_k = ev_k[order]
    u_k = u_k[:, order]

    proj = wh @ u_k[:, :k]
    egap = float(ev_k[k - 1] - ev_k[k]) if k < dim else 0.0
    return SpectralJEPAEncoder(
        mean=mean,
        projection=np.asarray(proj, dtype=np.float64),
        eigengap=egap,
        eigenvalues=tuple(float(e) for e in ev_k[: min(dim, k + 2)]),
    )


def _table_to_ipc_stream_bytes(table: Any) -> bytes:
    import pyarrow as pa
    import pyarrow.ipc as pa_ipc

    sink = pa.BufferOutputStream()
    with pa_ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return bytes(sink.getvalue().to_pybytes())


def _ipc_stream_bytes_to_table(ipc_bytes: bytes) -> Any:
    import pyarrow as pa
    import pyarrow.ipc as pa_ipc

    return pa_ipc.open_stream(pa.py_buffer(ipc_bytes)).read_all()


def _try_fit_multiview_spectral_rust(
    valid_states: list[FloatArray],
    *,
    latent_dim: int,
    reg: float,
) -> SpectralJEPAEncoder | None:
    """Invoke pure-Rust ``jcube_platonic_spectral_fit_ipc`` if available."""
    import ctypes

    import pyarrow as pa

    from .arrow_ipc import _consume_ipc_buffer, _get_rust_lib

    lib = _get_rust_lib()
    if lib is None or not hasattr(lib, "jcube_platonic_spectral_fit_ipc"):
        return None
    flat = np.vstack(valid_states).astype(np.float64, copy=False)
    dim = int(flat.shape[1])
    if flat.size > 32_000_000:
        return None
    state_ids = np.concatenate([np.full(len(arr), s_i, dtype=np.int64) for s_i, arr in enumerate(valid_states)])
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(flat.reshape(-1), type=pa.float64()), dim)
    tbl = pa.table({"state_id": pa.array(state_ids, type=pa.int64()), "features": fsl})
    ipc_in = _table_to_ipc_stream_bytes(tbl)
    buf = lib.jcube_platonic_spectral_fit_ipc(
        ctypes.c_char_p(ipc_in),
        ctypes.c_size_t(len(ipc_in)),
        ctypes.c_size_t(latent_dim),
        ctypes.c_double(float(reg)),
    )
    ipc_out = _consume_ipc_buffer(lib, buf)
    out_tbl = _ipc_stream_bytes_to_table(ipc_out)
    mean = out_tbl.column("mean").to_numpy(zero_copy_only=False).astype(np.float64)
    evals = tuple(
        float(x) for x in out_tbl.column("eigenvalue").to_numpy(zero_copy_only=False)[: min(dim, latent_dim + 2)]
    )
    egap = float(out_tbl.column("eigengap")[0].as_py())
    proj_col = out_tbl.column("projection").combine_chunks()
    proj = proj_col.flatten().to_numpy(zero_copy_only=False).reshape(dim, latent_dim).astype(np.float64)
    return SpectralJEPAEncoder(mean=mean, projection=proj, eigengap=egap, eigenvalues=evals)


def noise_matched_cross_modal_transfer(
    source_cal: FloatArray | Sequence[Sequence[float]],
    target_cal: FloatArray | Sequence[Sequence[float]],
    target_train: FloatArray | Sequence[Sequence[float]],
    y_train: FloatArray | Sequence[float],
    source_test: FloatArray | Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Section 5.1 noise-matched cross-modal linear transfer via one orthogonal rotation ``Q``.

    1. Fits one orthogonal map ``Q`` on unlabeled ``(source_cal, target_cal)`` (zero target labels).
    2. Estimates residual alignment cosine ``c`` on calibration anchors and derives the exact
       Section 5.1 noise scale ``sigma = sqrt(c^{-2} - 1)``.
    3. Trains a target-only linear head with exact expected-noise Tikhonov regularization
       ``lambda_prh = sigma^2 * tr(Cov(target_train)) / d`` (matching isotropic noise injection
       ``eps ~ N(0, sigma^2 ||z||^2 / d * I)`` in closed form) and transfers zero-shot to ``source_test``.
    """
    xsc = np.asarray(source_cal, dtype=np.float64)
    xtc = np.asarray(target_cal, dtype=np.float64)
    xtt = np.asarray(target_train, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64).reshape(-1)
    xst = np.asarray(source_test, dtype=np.float64)
    for _arr, _nm in (
        (xsc, "source_cal"),
        (xtc, "target_cal"),
        (xtt, "target_train"),
        (yt, "y_train"),
        (xst, "source_test"),
    ):
        _require_finite(_arr, _nm)

    align = fit_orthogonal_procrustes(xsc, xtc, center=True)

    def _pair_cosines(src_eval: FloatArray, tgt_eval: FloatArray, q_map: OrthogonalAlignment) -> FloatArray:
        mapped = q_map.map_source(src_eval)
        nc = np.linalg.norm(tgt_eval, axis=1, keepdims=True)
        nm = np.linalg.norm(mapped, axis=1, keepdims=True)
        return np.asarray(
            np.sum((tgt_eval / np.where(nc > 1e-12, nc, 1.0)) * (mapped / np.where(nm > 1e-12, nm, 1.0)), axis=1),
            dtype=np.float64,
        )

    # Estimate out-of-sample alignment cosine via 2-fold CV on calibration anchors to avoid
    # optimistic in-sample Procrustes cosine inflation when N_cal ~ max(d_s, d_t) (INV-007).
    if len(xsc) >= 6:
        mid = len(xsc) // 2
        q_a = fit_orthogonal_procrustes(xsc[:mid], xtc[:mid], center=True)
        q_b = fit_orthogonal_procrustes(xsc[mid:], xtc[mid:], center=True)
        cos_vals = np.concatenate((_pair_cosines(xsc[mid:], xtc[mid:], q_a), _pair_cosines(xsc[:mid], xtc[:mid], q_b)))
    else:
        cos_vals = _pair_cosines(xsc, xtc, align)
    mean_c = max(float(np.mean(cos_vals)), 0.05)
    sigma = math.sqrt(max(1.0 / (mean_c * mean_c) - 1.0, 0.0))

    d = xtt.shape[1]
    t_mean = xtt.mean(axis=0)
    xc = xtt - t_mean
    cov_t = (xc.T @ xc) / max(len(xtt), 1)
    avg_var = max(float(np.trace(cov_t)) / float(max(d, 1)), 1e-6)
    ridge_prh = max((sigma * sigma) * avg_var, 1e-4)

    y_mean = float(yt.mean())
    gram = cov_t + ridge_prh * np.eye(d)
    rhs = (xc.T @ (yt - y_mean)) / max(len(xtt), 1)
    weights = np.linalg.solve(gram, rhs)
    intercept = y_mean - float(t_mean @ weights)

    mapped_test = align.map_source(xst)
    preds = mapped_test @ weights + intercept
    return {
        "alignment": align,
        "calibration_cosine": round(mean_c, 4),
        "noise_sigma": round(sigma, 4),
        "noise_matched_ridge": round(ridge_prh, 5),
        "predictions": np.asarray(preds, dtype=np.float64),
    }


@dataclass(frozen=True)
class PairFreeAlignmentResult:
    """Pair-free geometric cross-modal alignment (``arXiv:2610.39302v1`` §5.2; Gromov-Wasserstein + Sinkhorn)."""

    source_mean: FloatArray
    source_basis: FloatArray  # (d_src, k)
    target_mean: FloatArray
    target_basis: FloatArray  # (d_tgt, k)
    rotation: FloatArray  # (k, k) orthogonal Q in O(k)
    subspace_dim: int
    gw_loss: float
    ot_cost: float
    n_restarts: int

    def project_source(self, source: FloatArray) -> FloatArray:
        arr = np.asarray(source, dtype=np.float64)
        return np.asarray((arr - self.source_mean) @ self.source_basis, dtype=np.float64)

    def project_target(self, target: FloatArray) -> FloatArray:
        arr = np.asarray(target, dtype=np.float64)
        return np.asarray((arr - self.target_mean) @ self.target_basis, dtype=np.float64)

    def map_source(self, source: FloatArray) -> FloatArray:
        """Map *source* points into the *target* shared k-dim subspace using the zero-pair rotation ``Q``."""
        return np.asarray(self.project_source(source) @ self.rotation, dtype=np.float64)

    def map_source_to_target_ambient(self, source: FloatArray) -> FloatArray:
        """Map *source* points all the way into the ambient *target* coordinate space."""
        return np.asarray(self.map_source(source) @ self.target_basis.T + self.target_mean, dtype=np.float64)


def _sinkhorn_log(cost: FloatArray, p: FloatArray, q: FloatArray, eps: float, n_iters: int = 40) -> FloatArray:
    """Stabilized log-domain Sinkhorn-Knopp optimal transport solver."""
    eps_eff = max(float(eps), 1e-3)
    log_p = np.log(np.maximum(p, 1e-15))
    log_q = np.log(np.maximum(q, 1e-15))
    k_log = -cost / eps_eff
    u = np.zeros_like(log_p)
    v = np.zeros_like(log_q)
    for _ in range(n_iters):
        # Row logsumexp
        m_u = k_log + v[None, :]
        max_u = np.max(m_u, axis=1)
        u = log_p - (max_u + np.log(np.maximum(np.sum(np.exp(m_u - max_u[:, None]), axis=1), 1e-30)))
        # Col logsumexp
        m_v = k_log + u[:, None]
        max_v = np.max(m_v, axis=0)
        v = log_q - (max_v + np.log(np.maximum(np.sum(np.exp(m_v - max_v[None, :]), axis=0), 1e-30)))
    log_t = k_log + u[:, None] + v[None, :]
    t_mat = np.exp(np.clip(log_t, -60.0, 0.0))
    tot = float(np.sum(t_mat))
    return np.asarray(t_mat / max(tot, 1e-15), dtype=np.float64)


def _kmeans_landmarks(x: FloatArray, n_clusters: int, seed: int) -> tuple[FloatArray, FloatArray]:
    """Deterministic k-means++ cluster landmarks & empirical weights for scalable Gromov-Wasserstein."""
    n = len(x)
    if n <= n_clusters:
        return x.copy(), np.full(n, 1.0 / float(n), dtype=np.float64)
    rng = np.random.default_rng(seed)
    k = int(n_clusters)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    centers[0] = x[int(rng.integers(n))]
    for c_i in range(1, k):
        d2 = np.min(np.sum((x[:, None, :] - centers[None, :c_i, :]) ** 2, axis=-1), axis=1)
        total_d2 = float(d2.sum())
        if total_d2 <= 1e-12:
            centers = centers[:c_i]
            k = c_i
            break
        probs = d2 / total_d2
        centers[c_i] = x[int(rng.choice(n, p=probs))]
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(15):
        d2 = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        new_lbl = np.argmin(d2, axis=1)
        if np.array_equal(new_lbl, labels):
            break
        labels = new_lbl
        for c_i in range(k):
            mask = labels == c_i
            if np.any(mask):
                centers[c_i] = x[mask].mean(axis=0)
    weights = np.array([float(np.sum(labels == c_i)) for c_i in range(k)], dtype=np.float64)
    keep = weights > 0.0
    centers = centers[keep]
    weights = weights[keep]
    weights /= float(weights.sum())
    return centers, weights


def _weighted_flb_cost(
    ds: FloatArray,
    ps: FloatArray,
    dt: FloatArray,
    pt: FloatArray,
    *,
    n_quantiles: int = 64,
) -> FloatArray:
    """Exact Memoli (2011) weighted 1D Wasserstein-2 First Lower Bound (FLB) cost matrix.

    For each landmark ``i`` in source and ``j`` in target, computes the squared 1D ``W_2``
    distance between the weighted distance distribution ``ds[i, :]_# ps`` and ``dt[j, :]_# pt``.
    This cost is **100% invariant** to every orthogonal rotation and reflection ``Q in O(k)``
    and supports unequal landmark counts and non-uniform cluster weights.
    """
    grid = (np.arange(n_quantiles, dtype=np.float64) + 0.5) / float(n_quantiles)
    qs = np.empty((len(ds), n_quantiles), dtype=np.float64)
    qt = np.empty((len(dt), n_quantiles), dtype=np.float64)
    for i in range(len(ds)):
        order = np.argsort(ds[i])
        w = ps[order]
        cdf = np.cumsum(w) - 0.5 * w
        qs[i] = np.interp(grid, cdf, ds[i, order])
    for j in range(len(dt)):
        order = np.argsort(dt[j])
        w = pt[order]
        cdf = np.cumsum(w) - 0.5 * w
        qt[j] = np.interp(grid, cdf, dt[j, order])
    return np.asarray(np.mean((qs[:, None, :] - qt[None, :, :]) ** 2, axis=-1), dtype=np.float64)


def align_without_pairs(
    source_cloud: FloatArray | Sequence[Sequence[float]],
    target_cloud: FloatArray | Sequence[Sequence[float]],
    *,
    max_dim: int = 8,
    max_landmarks: int = 64,
    gw_eps: float = 0.04,
    n_restarts: int = 5,
    seed: int = 42,
) -> PairFreeAlignmentResult:
    """Align two **unpaired** modality point clouds with zero paired data (``arXiv:2610.39302v1`` §5.2).

    Implements a 3-stage purely geometric pipeline with zero paired data or labels:

    1. **Rotation-invariant Memoli (2011) FLB initialization** (weighted 1D ``W_2`` distance
       between per-point distance quantiles, 100% invariant to any ``Q in O(k)``) plus optional
       higher-order skewness-sign & random orthogonal restarts.
    2. **Annealed Entropic Gromov-Wasserstein Optimal Transport** (Peyré et al. 2016) over
       weighted k-means++ landmarks using scale-normalized pairwise Euclidean geometry.
    3. **Annealed Entropic Sinkhorn-Procrustes refinement** (Schnaus et al. 2026), selecting
       the global orthogonal rotation ``Q in O(k)`` strictly by the post-refinement
       unsupervised geometric objective ``GW(T_Q) + 0.5 * W_2^2(C_s Q, C_t)``.
    """
    xs = np.asarray(source_cloud, dtype=np.float64)
    xt = np.asarray(target_cloud, dtype=np.float64)
    if xs.ndim != 2 or xt.ndim != 2 or len(xs) < 4 or len(xt) < 4:
        raise ValueError("source_cloud and target_cloud must be 2D arrays with >= 4 rows")
    _require_finite(xs, "source_cloud")
    _require_finite(xt, "target_cloud")

    k = max(1, min(int(max_dim), xs.shape[1], xt.shape[1], len(xs) - 1, len(xt) - 1))

    # 1. Center & project onto top-k orthonormal principal axes with isotropic global RMS scale
    #    (preserves both eigenvalue ratios and radial norms, exact invariants under Q in O(k))
    s_mean = xs.mean(axis=0)
    t_mean = xt.mean(axis=0)
    xs_c = xs - s_mean
    xt_c = xt - t_mean
    s_axes = _top_k_principal_axes(xs_c, k)
    t_axes = _top_k_principal_axes(xt_c, k)
    zs_raw = xs_c @ s_axes
    zt_raw = xt_c @ t_axes
    s_rms = max(float(np.sqrt(np.mean(np.sum(zs_raw * zs_raw, axis=1)))), 1e-6)
    t_rms = max(float(np.sqrt(np.mean(np.sum(zt_raw * zt_raw, axis=1)))), 1e-6)
    s_basis = s_axes / s_rms
    t_basis = t_axes / t_rms

    zs = zs_raw / s_rms
    zt = zt_raw / t_rms

    cs, ps = _kmeans_landmarks(zs, max_landmarks, seed=seed)
    ct, pt = _kmeans_landmarks(zt, max_landmarks, seed=seed + 17)

    # Scale-normalized intra-modality pairwise Euclidean distance matrices
    ds_sq = np.maximum(
        np.sum(cs * cs, axis=1, keepdims=True) + np.sum(cs * cs, axis=1, keepdims=True).T - 2.0 * (cs @ cs.T),
        0.0,
    )
    dt_sq = np.maximum(
        np.sum(ct * ct, axis=1, keepdims=True) + np.sum(ct * ct, axis=1, keepdims=True).T - 2.0 * (ct @ ct.T),
        0.0,
    )
    ds = np.sqrt(ds_sq)
    dt = np.sqrt(dt_sq)
    ds /= max(float(ps @ ds @ ps), 1e-8)
    dt /= max(float(pt @ dt @ pt), 1e-8)
    const_c = ((ds * ds) @ ps)[:, None] + ((dt * dt) @ pt)[None, :]

    def _gw_eval(t_plan: FloatArray) -> tuple[float, FloatArray]:
        grad = const_c - 2.0 * (ds @ t_plan @ dt.T)
        loss = float(np.sum(grad * t_plan))
        return max(loss, 0.0), grad

    def _refine_procrustes(q_start: FloatArray, eps_sched: tuple[float, ...]) -> tuple[FloatArray, FloatArray, float]:
        q_cur = q_start
        t_w = ps[:, None] * pt[None, :]
        ot_cost = float("inf")
        for eps_sp in eps_sched:
            for _ in range(10):
                cs_r = cs @ q_cur
                cost_w = np.maximum(
                    np.sum(cs_r * cs_r, axis=1, keepdims=True)
                    + np.sum(ct * ct, axis=1, keepdims=True).T
                    - 2.0 * (cs_r @ ct.T),
                    0.0,
                )
                t_w = _sinkhorn_log(cost_w, ps, pt, eps=eps_sp, n_iters=30)
                ot_cost = float(np.sum(cost_w * t_w))
                u_n, _, vt_n = np.linalg.svd(cs.T @ t_w @ ct, full_matrices=False)
                q_next = np.asarray(u_n @ vt_n, dtype=np.float64)
                if float(np.linalg.norm(q_next - q_cur)) < 1e-5:
                    q_cur = q_next
                    break
                q_cur = q_next
        return q_cur, t_w, ot_cost

    # Candidate 0: Rotation-invariant Memoli (2011) FLB -> Annealed Entropic GW -> Sinkhorn-Procrustes
    c_flb = _weighted_flb_cost(ds, ps, dt, pt, n_quantiles=64)
    flb_scale = max(float(np.mean(c_flb)), 1e-4)
    t_flb = _sinkhorn_log(c_flb / flb_scale, ps, pt, eps=0.05, n_iters=40)

    eps_floor = max(float(gw_eps), 0.02)
    gw_sched_full = (max(eps_floor * 4.0, 0.15), max(eps_floor * 2.0, 0.08), eps_floor, max(eps_floor * 0.5, 0.02))
    sp_sched_full = (0.10, 0.04, 0.015)

    t_plan = t_flb
    for eps_stage in gw_sched_full:
        for _ in range(15):
            _, grad_gw = _gw_eval(t_plan)
            t_next = _sinkhorn_log(grad_gw, ps, pt, eps=eps_stage, n_iters=30)
            if float(np.max(np.abs(t_next - t_plan))) < 1e-5:
                t_plan = t_next
                break
            t_plan = t_next
    u_0, _, vt_0 = np.linalg.svd(cs.T @ t_plan @ ct, full_matrices=False)
    best_q, best_t, best_ot = _refine_procrustes(np.asarray(u_0 @ vt_0, dtype=np.float64), sp_sched_full)
    best_gw, _ = _gw_eval(best_t)
    best_score = best_gw + 0.5 * best_ot

    # Candidates 1..n_restarts-1: 3rd-moment skewness-aligned orthant + random O(k) restarts
    n_total = max(1, int(n_restarts))
    if n_total > 1:
        rng = np.random.default_rng(seed)
        skew_s = np.where(np.mean(zs**3, axis=0) >= 0.0, 1.0, -1.0)
        skew_t = np.where(np.mean(zt**3, axis=0) >= 0.0, 1.0, -1.0)
        init_rots: list[FloatArray] = [np.diag(skew_s * skew_t)]
        while len(init_rots) < n_total - 1:
            q_rand, _ = np.linalg.qr(rng.standard_normal((k, k)))
            init_rots.append(np.asarray(q_rand, dtype=np.float64))

        gw_sched_fast = (max(eps_floor * 2.5, 0.10), eps_floor)
        sp_sched_fast = (0.06, 0.015)
        for q_init in init_rots[: n_total - 1]:
            cs_rot0 = cs @ q_init
            c_init = np.maximum(
                np.sum(cs_rot0 * cs_rot0, axis=1, keepdims=True)
                + np.sum(ct * ct, axis=1, keepdims=True).T
                - 2.0 * (cs_rot0 @ ct.T),
                0.0,
            )
            t_r = _sinkhorn_log(c_init, ps, pt, eps=0.06, n_iters=25)
            for eps_stage in gw_sched_fast:
                for _ in range(10):
                    _, grad_gw = _gw_eval(t_r)
                    t_next = _sinkhorn_log(grad_gw, ps, pt, eps=eps_stage, n_iters=25)
                    if float(np.max(np.abs(t_next - t_r))) < 1e-4:
                        t_r = t_next
                        break
                    t_r = t_next
            u_q, _, vt_q = np.linalg.svd(cs.T @ t_r @ ct, full_matrices=False)
            q_cur, t_post, ot_post = _refine_procrustes(np.asarray(u_q @ vt_q, dtype=np.float64), sp_sched_fast)
            gw_post, _ = _gw_eval(t_post)
            unsup_obj = gw_post + 0.5 * ot_post
            if unsup_obj < best_score:
                best_score = unsup_obj
                best_q = q_cur
                best_gw = gw_post
                best_ot = ot_post

    return PairFreeAlignmentResult(
        source_mean=s_mean,
        source_basis=s_basis,
        target_mean=t_mean,
        target_basis=t_basis,
        rotation=best_q,
        subspace_dim=k,
        gw_loss=best_gw,
        ot_cost=best_ot,
        n_restarts=n_total,
    )


def fit_multiview_graph_embeddings(
    edges: Any,
    *,
    dim: int = 16,
    n_views: int = 3,
    keep_frac: float = 0.80,
    epochs: int = 3,
    seed: int = 42,
    reg: float = 1e-2,
) -> tuple[list[str], FloatArray, float]:
    """Fit zero-torch Multi-View Good-View Spectral JEPA over pure-Rust relational graph views.

    Generates ``n_views >= 2`` independent edge-subsampled graph views (dropping ``1 - keep_frac``
    of edges per view with distinct seeds), fits each view independently with ``train_graph``
    (pure-Rust ``jcube-arrow-ipc``), aligns each view's raw coordinates into one shared orthogonal
    gauge via ``fit_orthogonal_procrustes``, and extracts the multi-view invariant subspace via
    ``fit_multi_view_spectral_jepa`` (``arXiv:2610.39302v1`` Prop. 1 & Thm. 1).

    Returns ``(node_ids, embeddings, eigengap)``.
    """
    import pyarrow as pa

    from .native_learning import train_graph

    if not isinstance(edges, pa.Table) or edges.num_rows < 4:
        raise ValueError("edges must be a non-empty PyArrow Table with >= 4 rows")

    v_cnt = max(2, int(n_views))
    n_edges = edges.num_rows
    keep_n = max(4, int(round(n_edges * min(max(float(keep_frac), 0.5), 0.98))))
    rng = np.random.default_rng(seed)

    # Full-graph anchor guarantees 100% node retention (zero silent degree-1 leaf attrition)
    fit_full = train_graph(edges, dim=dim, epochs=epochs, seed=seed)
    full_ids = [str(x) for x in fit_full.embeddings.column("node_id").to_pylist()]
    full_mat = np.asarray(fit_full.embeddings.column("embedding").to_pylist(), dtype=np.float64)
    full_map = {nid: full_mat[i] for i, nid in enumerate(full_ids)}

    view_maps: list[dict[str, FloatArray]] = []
    common_ids: set[str] | None = None
    for v_i in range(v_cnt):
        idx = np.sort(rng.choice(n_edges, size=keep_n, replace=False))
        sub_edges = edges.take(pa.array(idx, type=pa.int64()))
        fit = train_graph(sub_edges, dim=dim, epochs=epochs, seed=seed + 101 * (v_i + 1))
        nids = fit.embeddings.column("node_id").to_pylist()
        mat = np.asarray(fit.embeddings.column("embedding").to_pylist(), dtype=np.float64)
        vmap = {str(nid): mat[i] for i, nid in enumerate(nids)}
        view_maps.append(vmap)
        nid_set = set(vmap.keys())
        common_ids = nid_set if common_ids is None else (common_ids & nid_set)

    anchor_ids = sorted((common_ids or set()) & set(full_map.keys()))
    if len(anchor_ids) < max(4, int(dim) + 1):
        return full_ids, full_mat, 0.0

    # Align every subsampled view into full-graph anchor gauge (removes SGD seed rotation)
    anchor_base = np.vstack([full_map[nid] for nid in anchor_ids])
    aligned_view_maps: list[dict[str, FloatArray]] = []
    for v_i in range(v_cnt):
        v_anchor = np.vstack([view_maps[v_i][nid] for nid in anchor_ids])
        q_align = fit_orthogonal_procrustes(v_anchor, anchor_base, center=True)
        all_v_ids = list(view_maps[v_i].keys())
        all_v_mat = q_align.map_source(np.vstack([view_maps[v_i][nid] for nid in all_v_ids]))
        aligned_view_maps.append({nid: all_v_mat[i] for i, nid in enumerate(all_v_ids)})

    # Fit closed-form multi-view spectral JEPA on all nodes present across >= 2 views
    per_node_views: list[FloatArray] = []
    for nid in full_ids:
        vecs = [vm[nid] for vm in aligned_view_maps if nid in vm]
        if len(vecs) >= 2:
            per_node_views.append(np.vstack(vecs))
    if len(per_node_views) < max(4, int(dim) + 1):
        return full_ids, full_mat, 0.0

    k_eff = max(1, min(int(dim), full_mat.shape[1], len(per_node_views) - 2))
    enc = fit_multi_view_spectral_jepa(per_node_views, latent_dim=k_eff, reg=reg)

    # Encode ALL full_ids (zero leaf drop: average available aligned views, fallback to full_map)
    mean_rows = []
    for nid in full_ids:
        vecs = [vm[nid] for vm in aligned_view_maps if nid in vm]
        mean_rows.append(np.mean(np.vstack(vecs), axis=0) if vecs else full_map[nid])
    out = enc.encode(np.vstack(mean_rows))
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.where(norms > 1e-8, norms, 1.0)
    return full_ids, np.asarray(out, dtype=np.float64), float(enc.eigengap)


# ============================================================================
# Pure-Rust Distilled Platonic Static Codec & Angle-Addition Epps-Pulley SIGReg
# ============================================================================


def _validate_static_encoder_params(
    vocab_size: int,
    bigram_buckets: int,
    *,
    n_rows: int | None = None,
) -> tuple[int, int]:
    """Validate non-negative, overflow-safe static encoder dimensions before C-ABI dispatch."""
    max_size_t = (1 << 63) - 1
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, (int, np.integer)):
        raise ValueError("vocab_size must be a positive integer")
    if isinstance(bigram_buckets, bool) or not isinstance(bigram_buckets, (int, np.integer)):
        raise ValueError("bigram_buckets must be a non-negative integer")
    v = int(vocab_size)
    b = int(bigram_buckets)
    if v <= 0 or v > max_size_t:
        raise ValueError(f"vocab_size must lie in [1, {max_size_t}], got {v}")
    if b < 0 or b > max_size_t:
        raise ValueError(f"bigram_buckets must lie in [0, {max_size_t}], got {b}")
    if b > 0 and (b & (b - 1)) != 0:
        raise ValueError(f"bigram_buckets must be 0 or a power of two, got {b}")
    if v + b > max_size_t:
        raise ValueError("vocab_size + bigram_buckets exceeds 2**63 - 1")
    if n_rows is not None and v + b > n_rows:
        raise ValueError(f"vocab_size ({v}) + bigram_buckets ({b}) exceeds table rows ({n_rows})")
    return v, b


def _csr_table_with_ignore_metadata(tokens_arr: Any, ignore_token_ids: Sequence[int]) -> Any:
    """Attach optional ``jcube.ignore_token_ids`` schema metadata for pure-Rust dispatch."""
    import pyarrow as pa

    tbl = pa.table({"tokens": tokens_arr})
    cleaned: list[int] = []
    for tok in ignore_token_ids:
        if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
            raise ValueError(f"ignore_token_ids entries must be integers, got {tok!r}")
        iv = int(tok)
        if iv < -(1 << 31) or iv >= (1 << 31):
            raise ValueError(f"ignore_token_ids entry {iv} out of int32 range")
        cleaned.append(iv)
    if cleaned:
        meta = dict(tbl.schema.metadata or {})
        meta[b"jcube.ignore_token_ids"] = ",".join(str(x) for x in sorted(set(cleaned))).encode("utf-8")
        tbl = tbl.replace_schema_metadata(meta)
    return tbl


@dataclass
class PlatonicStaticEncoder:
    """Zero-torch, pure-Rust distilled Platonic encoder (``HYP-015``).

    Executes sparse TF-IDF + optional Hellinger ``sqrt`` + optional hashed bigrams +
    row-L2 weighted lookup into ``token_weights``, followed by an optional 1-layer
    ``tanh``-GELU residual head ``[z_lin, gelu(z_lin @ w1 + b1)] @ w2``.
    Dispatches directly to ``jcube_platonic_static_encode_ipc`` in pure Rust (Rayon)
    with an exact NumPy fallback.

    Token IDs ``<= 0`` (padding/negative), ``>= vocab_size``, or explicitly listed in
    ``ignore_token_ids`` are skipped. For BERT WordPiece vocabularies where ``[CLS]``
    and ``[SEP]`` should be stripped, pass ``ignore_token_ids=(101, 102)`` explicitly.
    """

    token_weights: NDArray[np.float32]  # (vocab_size + bigram_buckets, d_lin)
    vocab_size: int
    bigram_buckets: int = 0
    idf: NDArray[np.float32] | None = None
    hellinger: bool = True
    w1: NDArray[np.float32] | None = None  # (d_lin, h)
    b1: NDArray[np.float32] | None = None  # (h,)
    w2: NDArray[np.float32] | None = None  # (d_lin + h, d_out)
    ignore_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        w_tok = np.asarray(self.token_weights, dtype=np.float32)
        if w_tok.ndim != 2 or w_tok.shape[0] == 0 or w_tok.shape[1] == 0:
            raise ValueError("token_weights must be a non-empty 2D array")
        v, b = _validate_static_encoder_params(self.vocab_size, self.bigram_buckets, n_rows=int(w_tok.shape[0]))
        self.vocab_size = v
        self.bigram_buckets = b
        self.ignore_token_ids = tuple(int(t) for t in self.ignore_token_ids)
        if self.w2 is not None:
            w2_arr = np.asarray(self.w2, dtype=np.float32)
            if w2_arr.ndim != 2 or w2_arr.shape[1] <= 0:
                raise ValueError("w2 must be a 2D array with output_dim > 0")

    @property
    def output_dim(self) -> int:
        if self.w2 is not None:
            return int(self.w2.shape[1])
        return int(self.token_weights.shape[1])

    def _build_table_and_nl_ipc(self) -> tuple[bytes, bytes]:
        import pyarrow as pa

        w_tok = np.ascontiguousarray(self.token_weights, dtype=np.float32)
        n_rows, d_lin = w_tok.shape
        fsl = pa.FixedSizeListArray.from_arrays(pa.array(w_tok.reshape(-1), type=pa.float32()), d_lin)
        cols: dict[str, Any] = {"token_weights": fsl}
        if self.idf is not None:
            idf_arr = np.ascontiguousarray(self.idf, dtype=np.float32)
            if len(idf_arr) != n_rows:
                raise ValueError(f"idf length {len(idf_arr)} != token_weights rows {n_rows}")
            cols["idf"] = pa.array(idf_arr, type=pa.float32())
        table_ipc = _table_to_ipc_stream_bytes(pa.table(cols))

        nl_ipc = b""
        if self.w1 is not None and self.b1 is not None and self.w2 is not None:
            w1 = np.ascontiguousarray(self.w1, dtype=np.float32)
            b1 = np.ascontiguousarray(self.b1, dtype=np.float32).reshape(1, -1)
            w2 = np.ascontiguousarray(self.w2, dtype=np.float32)
            if w2.ndim != 2 or w2.shape[1] <= 0:
                raise ValueError("w2 must be a 2D array with output_dim > 0")
            rows_col = pa.array([w1.shape[0], b1.shape[0], w2.shape[0]], type=pa.int32())
            cols_col = pa.array([w1.shape[1], b1.shape[1], w2.shape[1]], type=pa.int32())
            vals_list = pa.array(
                [w1.reshape(-1).tolist(), b1.reshape(-1).tolist(), w2.reshape(-1).tolist()],
                type=pa.list_(pa.float32()),
            )
            nl_ipc = _table_to_ipc_stream_bytes(pa.table({"rows": rows_col, "cols": cols_col, "values": vals_list}))
        return table_ipc, nl_ipc

    def encode_csr_arrow(
        self,
        tokens_list: Any,
        *,
        l2_normalize: bool = False,
        use_native: bool = True,
    ) -> NDArray[np.float32]:
        """Encode an Arrow ``List<Int32>`` column (or sequence of int sequences) zero-torch."""
        import ctypes

        import pyarrow as pa

        from .arrow_ipc import _consume_ipc_buffer, _get_rust_lib

        w_tok = np.asarray(self.token_weights, dtype=np.float32)
        if w_tok.ndim != 2 or w_tok.shape[0] == 0 or w_tok.shape[1] == 0:
            raise ValueError("token_weights must be a non-empty 2D array")
        vocab_size, bigram_buckets = _validate_static_encoder_params(
            self.vocab_size,
            self.bigram_buckets,
            n_rows=int(w_tok.shape[0]),
        )
        if not isinstance(tokens_list, (pa.Array, pa.ChunkedArray)):
            tokens_arr = pa.array([list(row) for row in tokens_list], type=pa.list_(pa.int32()))
        else:
            tokens_arr = tokens_list.combine_chunks() if isinstance(tokens_list, pa.ChunkedArray) else tokens_list
            if tokens_arr.type != pa.list_(pa.int32()):
                tokens_arr = tokens_arr.cast(pa.list_(pa.int32()))

        if use_native:
            lib = _get_rust_lib()
            if lib is not None and hasattr(lib, "jcube_platonic_static_encode_ipc"):
                csr_tbl = _csr_table_with_ignore_metadata(tokens_arr, self.ignore_token_ids)
                csr_ipc = _table_to_ipc_stream_bytes(csr_tbl)
                table_ipc, nl_ipc = self._build_table_and_nl_ipc()
                nl_ptr = ctypes.c_char_p(nl_ipc) if nl_ipc else None
                buf = lib.jcube_platonic_static_encode_ipc(
                    ctypes.c_char_p(csr_ipc),
                    ctypes.c_size_t(len(csr_ipc)),
                    ctypes.c_char_p(table_ipc),
                    ctypes.c_size_t(len(table_ipc)),
                    nl_ptr,
                    ctypes.c_size_t(len(nl_ipc)),
                    ctypes.c_size_t(vocab_size),
                    ctypes.c_size_t(bigram_buckets),
                    ctypes.c_int32(1 if self.hellinger else 0),
                    ctypes.c_int32(1 if l2_normalize else 0),
                )
                ipc_out = _consume_ipc_buffer(lib, buf)
                out_tbl = _ipc_stream_bytes_to_table(ipc_out)
                emb_col = out_tbl.column("embedding").combine_chunks()
                return np.asarray(
                    emb_col.flatten().to_numpy(zero_copy_only=False).reshape(len(tokens_arr), self.output_dim),
                    dtype=np.float32,
                )

        # Exact NumPy fallback matching the pure-Rust kernel bit-for-bit
        n_seq = len(tokens_arr)
        d_lin = int(w_tok.shape[1])
        z_lin = np.zeros((n_seq, d_lin), dtype=np.float32)
        non_empty = np.zeros(n_seq, dtype=bool)
        bi_mask = (bigram_buckets - 1) if bigram_buckets > 0 else 0
        ignored = {int(t) for t in self.ignore_token_ids}
        for i in range(n_seq):
            raw = tokens_arr[i].as_py() or []
            clean = [int(t) for t in raw if 0 < int(t) < vocab_size and int(t) not in ignored]
            if not clean:
                continue
            non_empty[i] = True
            buckets = list(clean)
            if bigram_buckets > 0 and len(clean) >= 2:
                for a, b in zip(clean[:-1], clean[1:], strict=False):
                    h = (((a * 1_000_003) & 0xFFFFFFFFFFFFFFFF) ^ ((b * 2_654_435_761) & 0xFFFFFFFFFFFFFFFF)) & bi_mask
                    buckets.append(vocab_size + int(h))
            uniq, cnts = np.unique(np.asarray(buckets, dtype=np.int64), return_counts=True)
            w = np.log1p(cnts.astype(np.float32))
            if self.idf is not None:
                w = w * self.idf[uniq]
            if self.hellinger:
                w = np.sqrt(np.maximum(w, 0.0))
            norm = float(np.linalg.norm(w))
            if norm > 1e-8:
                w = w / norm
            z_lin[i] = w @ self.token_weights[uniq]

        if self.w1 is not None and self.b1 is not None and self.w2 is not None:
            out = np.zeros((n_seq, int(self.w2.shape[1])), dtype=np.float32)
            if np.any(non_empty):
                z_ne = z_lin[non_empty]
                h_pre = z_ne @ self.w1 + self.b1.reshape(1, -1)
                h_act = h_pre * (0.5 * (1.0 + np.tanh(0.7978846 * (h_pre + 0.044715 * h_pre * h_pre * h_pre))))
                out[non_empty] = (np.concatenate([z_ne, h_act], axis=1) @ self.w2).astype(np.float32, copy=False)
        else:
            out = z_lin

        if l2_normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = (out / np.where(norms > 1e-8, norms, 1.0)).astype(np.float32, copy=False)
        return np.asarray(out, dtype=np.float32)

    def save_arrow(self, directory: Any) -> Any:
        """Persist weights as zero-copy Arrow IPC files + JSON metadata."""
        import json
        from pathlib import Path

        import pyarrow as pa

        from .arrow_bridge import numpy_to_fixed_size_list, write_arrow_ipc

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        w_tok = np.ascontiguousarray(self.token_weights, dtype=np.float32)
        cols: dict[str, Any] = {"token_weights": numpy_to_fixed_size_list(w_tok)}
        if self.idf is not None:
            cols["idf"] = pa.array(np.ascontiguousarray(self.idf, dtype=np.float32), type=pa.float32())
        write_arrow_ipc(pa.table(cols), out_dir / "table.arrow")

        has_nl = self.w1 is not None and self.b1 is not None and self.w2 is not None
        if has_nl:
            assert self.w1 is not None and self.b1 is not None and self.w2 is not None
            w1 = np.ascontiguousarray(self.w1, dtype=np.float32)
            b1 = np.ascontiguousarray(self.b1, dtype=np.float32).reshape(1, -1)
            w2 = np.ascontiguousarray(self.w2, dtype=np.float32)
            nl_tbl = pa.table(
                {
                    "rows": pa.array([w1.shape[0], b1.shape[0], w2.shape[0]], type=pa.int32()),
                    "cols": pa.array([w1.shape[1], b1.shape[1], w2.shape[1]], type=pa.int32()),
                    "values": pa.array(
                        [w1.reshape(-1).tolist(), b1.reshape(-1).tolist(), w2.reshape(-1).tolist()],
                        type=pa.list_(pa.float32()),
                    ),
                }
            )
            write_arrow_ipc(nl_tbl, out_dir / "nl_head.arrow")

        meta = {
            "vocab_size": int(self.vocab_size),
            "bigram_buckets": int(self.bigram_buckets),
            "hellinger": bool(self.hellinger),
            "has_nl": bool(has_nl),
            "d_lin": int(w_tok.shape[1]),
            "output_dim": int(self.output_dim),
            "ignore_token_ids": [int(t) for t in self.ignore_token_ids],
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return out_dir

    @classmethod
    def load_arrow(cls, directory: Any) -> PlatonicStaticEncoder:
        """Load a persisted ``PlatonicStaticEncoder`` via zero-copy Arrow IPC mmap."""
        import json
        from pathlib import Path

        from .arrow_bridge import fixed_size_list_to_numpy, read_arrow_ipc_mmap

        in_dir = Path(directory)
        meta = json.loads((in_dir / "meta.json").read_text())
        tab = read_arrow_ipc_mmap(in_dir / "table.arrow")
        w_tok = np.array(fixed_size_list_to_numpy(tab.column("token_weights")), dtype=np.float32, copy=True)
        idf = (
            np.array(tab.column("idf").to_numpy(zero_copy_only=False), dtype=np.float32, copy=True)
            if "idf" in tab.schema.names
            else None
        )
        w1 = b1 = w2 = None
        if meta.get("has_nl") and (in_dir / "nl_head.arrow").exists():
            nl = read_arrow_ipc_mmap(in_dir / "nl_head.arrow")
            rows_c = nl.column("rows").to_pylist()
            cols_c = nl.column("cols").to_pylist()
            vals_c = nl.column("values").to_pylist()
            w1 = np.asarray(vals_c[0], dtype=np.float32).reshape(rows_c[0], cols_c[0])
            b1 = np.asarray(vals_c[1], dtype=np.float32).reshape(cols_c[1])
            w2 = np.asarray(vals_c[2], dtype=np.float32).reshape(rows_c[2], cols_c[2])
        return cls(
            token_weights=w_tok,
            vocab_size=int(meta["vocab_size"]),
            bigram_buckets=int(meta["bigram_buckets"]),
            idf=idf,
            hellinger=bool(meta["hellinger"]),
            w1=w1,
            b1=b1,
            w2=w2,
            ignore_token_ids=tuple(int(t) for t in meta.get("ignore_token_ids", ())),
        )

    @classmethod
    def fit_distill(
        cls,
        tokens_list: Any,
        teacher_embeddings: FloatArray | NDArray[np.float32] | Sequence[Sequence[float]],
        *,
        vocab_size: int,
        bigram_buckets: int = 0,
        hellinger: bool = True,
        ridge_lambda: float = 2.0,
        max_iter: int = 25,
        hidden_dim: int = 0,
        nl_ridge: float = 50.0,
        seed: int = 7,
        ignore_token_ids: Sequence[int] = (),
        use_native: bool = True,
    ) -> PlatonicStaticEncoder:
        """Distill teacher embeddings into a zero-torch pure-Rust ``PlatonicStaticEncoder``.

        1. Solves ``min_W ||X W - Y||_F^2 + ridge_lambda ||W||_F^2`` via pure-Rust Rayon
           batched Conjugate Gradient (``jcube_platonic_static_distill_ipc``) with exact
           NumPy fallback.
        2. When ``hidden_dim > 0``, fits a 1-layer fixed-seed ``tanh``-GELU residual head
           ``[z_lin, gelu(z_lin @ W1 + b1)] @ W2`` in closed form via normal equations.
        """
        import ctypes

        import pyarrow as pa

        from .arrow_ipc import _consume_ipc_buffer, _get_rust_lib

        y_arr = np.asarray(teacher_embeddings, dtype=np.float32)
        if y_arr.ndim != 2 or len(y_arr) < 2:
            raise ValueError("teacher_embeddings must be a 2D array with at least 2 rows")
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("teacher_embeddings must contain only finite values")

        if not isinstance(tokens_list, (pa.Array, pa.ChunkedArray)):
            tokens_arr = pa.array([list(row) for row in tokens_list], type=pa.list_(pa.int32()))
        else:
            tokens_arr = tokens_list.combine_chunks() if isinstance(tokens_list, pa.ChunkedArray) else tokens_list
            if tokens_arr.type != pa.list_(pa.int32()):
                tokens_arr = tokens_arr.cast(pa.list_(pa.int32()))

        vocab_size, bigram_buckets = _validate_static_encoder_params(vocab_size, bigram_buckets)
        if not math.isfinite(float(ridge_lambda)) or float(ridge_lambda) <= 0.0:
            raise ValueError("ridge_lambda must be finite and > 0")
        if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
            raise ValueError("max_iter must be an integer >= 1")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, (int, np.integer)) or int(hidden_dim) < 0:
            raise ValueError("hidden_dim must be an integer >= 0")
        if not math.isfinite(float(nl_ridge)) or float(nl_ridge) < 0.0:
            raise ValueError("nl_ridge must be finite and >= 0")
        ignored_tuple = tuple(int(t) for t in ignore_token_ids)

        n_seq, dim = y_arr.shape
        if len(tokens_arr) != n_seq:
            raise ValueError(f"tokens_list length {len(tokens_arr)} != teacher_embeddings rows {n_seq}")

        n_cols = vocab_size + bigram_buckets
        w_tok: NDArray[np.float32] | None = None
        idf: NDArray[np.float32] | None = None

        if use_native:
            lib = _get_rust_lib()
            if lib is not None and hasattr(lib, "jcube_platonic_static_distill_ipc"):
                csr_tbl = _csr_table_with_ignore_metadata(tokens_arr, ignored_tuple)
                csr_ipc = _table_to_ipc_stream_bytes(csr_tbl)
                y_contig = np.ascontiguousarray(y_arr, dtype=np.float32)
                fsl_y = pa.FixedSizeListArray.from_arrays(pa.array(y_contig.reshape(-1), type=pa.float32()), int(dim))
                tgt_ipc = _table_to_ipc_stream_bytes(pa.table({"embeddings": fsl_y}))
                buf = lib.jcube_platonic_static_distill_ipc(
                    ctypes.c_char_p(csr_ipc),
                    ctypes.c_size_t(len(csr_ipc)),
                    ctypes.c_char_p(tgt_ipc),
                    ctypes.c_size_t(len(tgt_ipc)),
                    ctypes.c_size_t(vocab_size),
                    ctypes.c_size_t(bigram_buckets),
                    ctypes.c_int32(1 if hellinger else 0),
                    ctypes.c_double(float(ridge_lambda)),
                    ctypes.c_size_t(int(max_iter)),
                )
                ipc_out = _consume_ipc_buffer(lib, buf)
                out_tbl = _ipc_stream_bytes_to_table(ipc_out)
                tw_col = out_tbl.column("token_weights").combine_chunks()
                w_tok = np.asarray(
                    tw_col.flatten().to_numpy(zero_copy_only=False).reshape(n_cols, dim),
                    dtype=np.float32,
                )
                idf = np.asarray(out_tbl.column("idf").to_numpy(zero_copy_only=False), dtype=np.float32)

        if w_tok is None or idf is None:
            # Pure-NumPy exact fallback (matching Rust CG bit-for-bit)
            bi_mask = (bigram_buckets - 1) if bigram_buckets > 0 else 0
            ignored_set = set(ignored_tuple)
            raw_rows: list[tuple[NDArray[np.int64], NDArray[np.float32]]] = []
            df = np.zeros(n_cols, dtype=np.float32)
            for i in range(n_seq):
                raw = tokens_arr[i].as_py() or []
                clean = [int(t) for t in raw if 0 < int(t) < vocab_size and int(t) not in ignored_set]
                if not clean:
                    raw_rows.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)))
                    continue
                buckets = list(clean)
                if bigram_buckets > 0 and len(clean) >= 2:
                    for a, b in zip(clean[:-1], clean[1:], strict=False):
                        h = (
                            ((a * 1_000_003) & 0xFFFFFFFFFFFFFFFF) ^ ((b * 2_654_435_761) & 0xFFFFFFFFFFFFFFFF)
                        ) & bi_mask
                        buckets.append(vocab_size + int(h))
                uniq, cnts = np.unique(np.asarray(buckets, dtype=np.int64), return_counts=True)
                df[uniq] += 1.0
                raw_rows.append((uniq, np.log1p(cnts.astype(np.float32))))
            idf = (np.log((float(n_seq) + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
            # Assemble dense-or-sparse matvec for CG
            x_rows: list[tuple[NDArray[np.int64], NDArray[np.float32]]] = []
            for uniq, tf in raw_rows:
                if uniq.size == 0:
                    x_rows.append((uniq, tf))
                    continue
                w = tf * idf[uniq]
                if hellinger:
                    w = np.sqrt(np.maximum(w, 0.0))
                norm = float(np.linalg.norm(w))
                if norm > 1e-8:
                    w = w / norm
                x_rows.append((uniq, w.astype(np.float32)))

            def x_mul(mat: NDArray[np.float32]) -> NDArray[np.float32]:
                res = np.zeros((n_seq, dim), dtype=np.float32)
                for r_i, (u, w) in enumerate(x_rows):
                    if u.size:
                        res[r_i] = w @ mat[u]
                return res

            def xt_mul(mat: NDArray[np.float32]) -> NDArray[np.float32]:
                res = np.zeros((n_cols, dim), dtype=np.float32)
                for r_i, (u, w) in enumerate(x_rows):
                    if u.size:
                        res[u] += np.outer(w, mat[r_i])
                return res

            w_tok = np.zeros((n_cols, dim), dtype=np.float32)
            r_mat = xt_mul(y_arr)
            p_mat = r_mat.copy()
            rs_old = np.sum(r_mat.astype(np.float64) ** 2, axis=0)
            for _ in range(int(max_iter)):
                ap = xt_mul(x_mul(p_mat)) + np.float32(ridge_lambda) * p_mat
                denom = np.sum(p_mat.astype(np.float64) * ap.astype(np.float64), axis=0)
                alpha = np.where(denom > 1e-14, rs_old / denom, 0.0).astype(np.float32)
                w_tok += p_mat * alpha[None, :]
                r_mat -= ap * alpha[None, :]
                rs_new = np.sum(r_mat.astype(np.float64) ** 2, axis=0)
                if float(np.sqrt(np.max(rs_new))) < 1e-4:
                    break
                beta = np.where(rs_old > 1e-14, rs_new / rs_old, 0.0).astype(np.float32)
                p_mat = r_mat + p_mat * beta[None, :]
                rs_old = rs_new

        codec = cls(
            token_weights=w_tok,
            vocab_size=vocab_size,
            bigram_buckets=bigram_buckets,
            idf=idf,
            hellinger=bool(hellinger),
            ignore_token_ids=ignored_tuple,
        )

        if int(hidden_dim) > 0:
            z_lin = codec.encode_csr_arrow(tokens_arr, l2_normalize=False, use_native=use_native)
            rng = np.random.default_rng(int(seed))
            h_d = int(hidden_dim)
            w1 = rng.normal(0.0, 1.0 / math.sqrt(float(dim)), size=(dim, h_d)).astype(np.float32)
            b1 = rng.uniform(-0.5, 0.5, size=(h_d,)).astype(np.float32)
            h_pre = z_lin @ w1 + b1.reshape(1, -1)
            h_act = h_pre * (0.5 * (1.0 + np.tanh(0.7978846 * (h_pre + 0.044715 * h_pre * h_pre * h_pre))))
            feat = np.concatenate([z_lin, h_act], axis=1)
            ftf = (feat.T @ feat).astype(np.float64) + float(nl_ridge) * np.eye(feat.shape[1], dtype=np.float64)
            fty = (feat.T @ y_arr).astype(np.float64)
            w2 = np.linalg.solve(ftf, fty).astype(np.float32)
            codec.w1 = w1
            codec.b1 = b1
            codec.w2 = w2

        return codec


def epps_pulley_sigreg_native(
    embeddings: FloatArray | Sequence[Sequence[float]],
    *,
    num_directions: int = 1024,
    num_knots: int = 17,
    t_max: float = 3.0,
    seed: int = 42,
    use_native: bool = True,
) -> float:
    """Compute exact unwhitened sliced Epps-Pulley SIGReg zero-torch (pure Rust when available).

    Uses the uniform-knot angle-addition trig recurrence (1 ``cos``/``sin`` + ``K-2`` FMAs)
    with zero ``(N, M, K)`` memory allocation.
    """
    import ctypes

    import pyarrow as pa

    from .arrow_ipc import _consume_ipc_buffer, _get_rust_lib

    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 2 or arr.shape[1] == 0:
        raise ValueError("embeddings must be a 2D array with at least 2 rows and 1 column")
    _require_finite(arr, "embeddings")
    if isinstance(num_directions, bool) or not isinstance(num_directions, (int, np.integer)) or int(num_directions) < 1:
        raise ValueError("num_directions must be an integer >= 1")
    if isinstance(num_knots, bool) or not isinstance(num_knots, (int, np.integer)) or int(num_knots) < 2:
        raise ValueError("num_knots must be an integer >= 2")
    if int(num_knots) > 65_536:
        raise ValueError("num_knots exceeds 65_536 limit")
    t_max_f = float(t_max)
    if not math.isfinite(t_max_f) or t_max_f <= 0.0:
        raise ValueError("t_max must be finite and > 0")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0 or int(seed) >= (1 << 64):
        raise ValueError("seed must be an integer in [0, 2**64 - 1]")
    n_pts, dim = arr.shape
    n_dir = int(num_directions)
    n_knots = int(num_knots)
    seed_u64 = int(seed)
    if n_dir * int(dim) > 32_000_000:
        raise ValueError(f"num_directions * dim ({n_dir * int(dim)}) exceeds 32_000_000 element cap")

    if use_native:
        lib = _get_rust_lib()
        if lib is not None and hasattr(lib, "jcube_platonic_epps_pulley_sigreg_ipc"):
            fsl = pa.FixedSizeListArray.from_arrays(
                pa.array(np.ascontiguousarray(arr).reshape(-1), type=pa.float64()), dim
            )
            ipc_in = _table_to_ipc_stream_bytes(pa.table({"embeddings": fsl}))
            buf = lib.jcube_platonic_epps_pulley_sigreg_ipc(
                ctypes.c_char_p(ipc_in),
                ctypes.c_size_t(len(ipc_in)),
                ctypes.c_size_t(n_dir),
                ctypes.c_size_t(n_knots),
                ctypes.c_double(t_max_f),
                ctypes.c_uint64(seed_u64),
            )
            ipc_out = _consume_ipc_buffer(lib, buf)
            out_tbl = _ipc_stream_bytes_to_table(ipc_out)
            return float(out_tbl.column("sigreg")[0].as_py())

    # Exact NumPy fallback using the same symmetric trapezoid formula
    rng = np.random.default_rng(seed_u64)
    dirs = rng.standard_normal((dim, n_dir))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-12)
    proj = arr @ dirs  # (N, M)
    t_grid = np.linspace(0.0, t_max_f, n_knots)
    phi = np.exp(-0.5 * t_grid * t_grid)
    dt = t_max_f / float(n_knots - 1)
    trap_w = np.full(n_knots, 2.0 * dt)
    trap_w[0] = dt
    trap_w[-1] = dt
    angles = proj[:, :, None] * t_grid[None, None, :]
    er = np.cos(angles).mean(axis=0)
    ei = np.sin(angles).mean(axis=0)
    err = (er - phi[None, :]) ** 2 + ei**2
    trap = np.sum(err * (phi * trap_w)[None, :], axis=-1)
    return float(n_pts * np.mean(trap))


def compute_isometry_ratio(
    source_cal: FloatArray | Sequence[Sequence[float]],
    target_cal: FloatArray | Sequence[Sequence[float]],
    source_test: FloatArray | Sequence[Sequence[float]],
    target_test: FloatArray | Sequence[Sequence[float]],
    *,
    ridge_reg: float = 10.0,
) -> dict[str, float]:
    """Quantify orthogonal isometry vs. unconstrained affine warping (The Affine Illusion test).

    Directly implements the empirical diagnostic derived from Lean 4 theorem
    ``TailFlow.anisotropic_orthogonal_error_lower_bound``: fits both a rigid orthogonal
    Procrustes map ``Q in O(d)`` and an unconstrained Ridge map ``A`` on identical
    calibration pairs ``(source_cal, target_cal)``, then evaluates both on held-out
    ``(source_test, target_test)``.

    Returns:
      - ``ortho_q_r1``, ``ortho_q_foscttm``, ``ortho_q_cosine``
      - ``linear_a_r1``, ``linear_a_foscttm``, ``linear_a_cosine``
      - ``isometry_ratio_r1 = ortho_q_r1 / max(linear_a_r1, 1e-12)`` (``>= 1.0`` isotropic; ``<< 1`` affine warp)
      - ``isometry_ratio_foscttm = linear_a_foscttm / max(ortho_q_foscttm, 1e-12)``
      - ``source_spectral_anisotropy_gap``: ``mean((sigma_i / mean(sigma) - 1)^2)`` on ``source_cal``
    """
    sc = np.asarray(source_cal, dtype=np.float64)
    tc = np.asarray(target_cal, dtype=np.float64)
    st = np.asarray(source_test, dtype=np.float64)
    tt = np.asarray(target_test, dtype=np.float64)
    for arr, name in ((sc, "source_cal"), (tc, "target_cal"), (st, "source_test"), (tt, "target_test")):
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"{name} must be a 2D array with >= 2 rows")
        _require_finite(arr, name)
    if sc.shape[0] != tc.shape[0] or st.shape[0] != tt.shape[0]:
        raise ValueError("calibration and test pair counts must match")
    if sc.shape[1] != st.shape[1] or tc.shape[1] != tt.shape[1]:
        raise ValueError("calibration and test feature dimensions must match")

    def _l2_rows(x: FloatArray) -> FloatArray:
        return np.asarray(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12), dtype=np.float64)

    ms = sc.mean(axis=0, keepdims=True)
    mt = tc.mean(axis=0, keepdims=True)
    sc_c = sc - ms
    # Normalized singular value dispersion sum((sigma_i / mean(sigma) - 1)^2) / d
    cov_s = (sc_c.T @ sc_c) / max(len(sc_c) - 1, 1)
    svals = np.sqrt(np.maximum(np.linalg.eigvalsh(cov_s), 0.0))
    s_mean = max(float(svals.mean()), 1e-12)
    anisotropy_gap = float(np.mean((svals / s_mean - 1.0) ** 2))

    zs_cal = _l2_rows(sc - ms)
    zt_cal = _l2_rows(tc - mt)
    zs_te = _l2_rows(st - ms)
    zt_te = _l2_rows(tt - mt)

    # 1. Rigid orthogonal Procrustes map Q
    align_q = fit_orthogonal_procrustes(zs_cal, zt_cal, center=True)
    pred_q = _l2_rows(align_q.map_source(zs_te))

    # 2. Unconstrained linear Ridge map A on identical centered L2 calibration pairs
    zs_c = zs_cal - zs_cal.mean(axis=0, keepdims=True)
    zt_c = zt_cal - zt_cal.mean(axis=0, keepdims=True)
    reg_mat = (zs_c.T @ zs_c) + float(ridge_reg) * np.eye(zs_c.shape[1], dtype=np.float64)
    a_map = np.linalg.solve(reg_mat, zs_c.T @ zt_c)
    pred_a = _l2_rows((zs_te - zs_cal.mean(axis=0, keepdims=True)) @ a_map + zt_cal.mean(axis=0, keepdims=True))

    def _score(pred: FloatArray, tgt: FloatArray) -> tuple[float, float, float]:
        cos = float(np.mean(np.sum(pred * tgt, axis=1)))
        sim = tgt @ pred.T
        top1 = np.argmax(sim, axis=1)
        r1 = float(np.mean(top1 == np.arange(len(tgt))))
        fos = float(foscttm(tgt, pred))
        return r1, fos, cos

    q_r1, q_fos, q_cos = _score(pred_q, zt_te)
    a_r1, a_fos, a_cos = _score(pred_a, zt_te)
    return {
        "ortho_q_r1": round(q_r1, 4),
        "ortho_q_foscttm": round(q_fos, 4),
        "ortho_q_cosine": round(q_cos, 4),
        "linear_a_r1": round(a_r1, 4),
        "linear_a_foscttm": round(a_fos, 4),
        "linear_a_cosine": round(a_cos, 4),
        "isometry_ratio_r1": round(q_r1 / max(a_r1, 1e-12), 4),
        "isometry_ratio_foscttm": round(a_fos / max(q_fos, 1e-12), 4),
        "source_spectral_anisotropy_gap": round(anisotropy_gap, 4),
    }
