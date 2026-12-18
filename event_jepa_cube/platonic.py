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
    w_emb, _ = whiten_embeddings(arr, reg=reg)
    d = w_emb.shape[1]
    k_eff = d if k is None else max(1, min(int(k), d))
    if k_eff < d:
        _, _, vt = np.linalg.svd(w_emb, full_matrices=False)
        w_emb = w_emb @ vt[:k_eff].T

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
        "retrieval_r1": round(r1, 4),
        "retrieval_r1_chance": round(chance_r1, 4),
        "retrieval_r1_lift": round(r1 / max(chance_r1, 1e-9), 2),
        "retrieval_r5": round(r5, 4),
        "leading_spectral_corrs": dir_corrs,
        "transfer_noise_sigma": sigma_transfer,
    }
