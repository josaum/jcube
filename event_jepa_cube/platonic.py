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
        _, _, vt = np.linalg.svd(centered_arr, full_matrices=False)
        arr = centered_arr @ vt[:k_eff].T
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
) -> dict[str, Any] | None:
    """Run a zero-torch Platonic Representation alignment audit (``arXiv:2610.39302v1`` §2–5).

    Fits one single Orthogonal Procrustes / Stiefel rotation strictly on calibration pairs
    (zero leakage) and scores held-out pairs on Mutual k-NN (vs chance), Unbiased Linear CKA,
    post-rotation cosine ``c``, theoretical transfer noise ``sigma = sqrt(c^{-2}-1)``,
    held-out retrieval R@1 / R@5, and top-direction spectral correlation (Figure 6).
    """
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

    # Center & whiten each modality independently using calibration split only (Prop. 1, zero leakage)
    _, wh_a = whiten_embeddings(xa[cal_idx], reg=0.05)
    _, wh_b = whiten_embeddings(xb[cal_idx], reg=0.05)
    za_cal, za_te = wh_a.transform(xa[cal_idx]), wh_a.transform(xa[test_idx])
    zb_cal, zb_te = wh_b.transform(xb[cal_idx]), wh_b.transform(xb[test_idx])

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
) -> SpectralJEPAEncoder:
    """Multi-view good-view spectral JEPA across ``m >= 2`` observations per world state (Thm. 1 & 4).

    Constructs all unordered within-state good-view pairs ``(x_z^{(a)}, x_z^{(b)})`` for ``a != b``
    so the induced world kernel is the exact scene kernel ``pi`` with zero modality-nuisance bias.
    """
    left_rows: list[FloatArray] = []
    right_rows: list[FloatArray] = []
    for state_views in views_by_state:
        arr = np.asarray(state_views, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        m = len(arr)
        for a_i in range(m):
            for b_i in range(a_i + 1, m):
                left_rows.append(arr[a_i])
                right_rows.append(arr[b_i])
    if len(left_rows) < 2:
        raise ValueError("Need at least 2 within-state multi-view pairs to fit multi-view spectral JEPA")
    return fit_spectral_jepa(np.vstack(left_rows), np.vstack(right_rows), latent_dim=latent_dim, reg=reg)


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
    _, _, s_vt = np.linalg.svd(xs_c, full_matrices=False)
    _, _, t_vt = np.linalg.svd(xt_c, full_matrices=False)
    zs_raw = xs_c @ s_vt[:k].T
    zt_raw = xt_c @ t_vt[:k].T
    s_rms = max(float(np.sqrt(np.mean(np.sum(zs_raw * zs_raw, axis=1)))), 1e-6)
    t_rms = max(float(np.sqrt(np.mean(np.sum(zt_raw * zt_raw, axis=1)))), 1e-6)
    s_basis = s_vt[:k].T / s_rms
    t_basis = t_vt[:k].T / t_rms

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
