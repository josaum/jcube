"""Zero-torch vocabulary-metric latent distillation, margin bounds, and calibrated Cayley-Dickson adapters.

Implements the mathematical and algorithmic fixes derived from the Sedenion
Latent Distillation analysis:

1. **Head-aligned vocabulary-metric latent loss** (Theorem 5): minimizes exact
   full-vocabulary centered logit MSE ``||W_S_c t_hat - W_T_c t||^2 / V`` in
   latent space ``R^d`` via the ``d x d`` Gram factor ``R_S`` and cross-head
   alignment ``t* = (G_S + lambda I)^(-1) C_ST t``, avoiding ``V``-dimensional
   projections and reference token labels during training.
2. **Equations (8)-(9) logit-margin certification and trust-region guard**:
   computes exact NLL perturbation bounds ``|Delta l_y| <= max(b) - min(b)``,
   top-1 greedy preservation checks, and margin-safe residual scaling.
3. **Calibrated Cayley-Dickson latent adapters** (Propositions 1 & 2):
   recursive Biss et al. multiplication tables with inner and outer XOR-triple
   sign randomization controls, per-block 16D key normalization restoring unit
   isotropic second moment for split sedenion chains, non-starving symmetric
   initialization, and pure NumPy/Arrow forward + analytical backward updates.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .native_distill import NativeDistillAdapter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .arrow_bridge import fixed_size_list_to_numpy, numpy_to_fixed_size_list

VALID_TOPOLOGIES = (
    "rank6",
    "static",
    "ordered",
    "split",
    "random_inner",
    "random_outer",
    "random_both",
)


def _as_2d_float64(value: np.ndarray | pa.FixedSizeListArray | pa.ChunkedArray, name: str) -> np.ndarray:
    if isinstance(value, (pa.FixedSizeListArray, pa.ChunkedArray)):
        arr = np.asarray(fixed_size_list_to_numpy(value, allow_chunk_combine=True), dtype=np.float64)
    else:
        arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a nonempty 2D float array")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_offsets(sequence_offsets: Sequence[int] | None, rows: int) -> tuple[int, ...]:
    if sequence_offsets is None:
        return (0, rows)
    result = tuple(sequence_offsets)
    if len(result) < 2 or len(result) > rows + 1:
        raise ValueError("sequence_offsets must contain nonempty sequence boundaries")
    if any(type(v) is not int for v in result):
        raise TypeError("sequence_offsets must contain integers")
    if result[0] != 0 or result[-1] != rows or any(a >= b for a, b in zip(result, result[1:], strict=False)):
        raise ValueError("sequence_offsets must start at zero, end at the row count, and increase strictly")
    return result


@dataclass(frozen=True)
class VocabularyMetricLossResult:
    """Loss breakdown and float64 gradient in latent space ``R^d``."""

    loss: float
    state_loss: float
    change_loss: float
    trust_region_loss: float
    gradient: np.ndarray
    pair_count: int


@dataclass(frozen=True)
class VocabularyMetric:
    """Compact ``d x d`` vocabulary-head metric for logit-aligned latent distillation.

    For mean-centered vocabulary heads ``W_S_c`` (student) and ``W_T_c`` (teacher)
    with token prior ``pi`` (uniform ``1/V`` by default):

    - ``G_S = W_S_c^T diag(pi) W_S_c = factor^T factor``
    - ``C_ST = W_S_c^T diag(pi) W_T_c``
    - ``target_align = (G_S + ridge * I)^(-1) C_ST``

    For any hidden state ``t_hat`` and teacher state ``t``, setting
    ``t* = target_align @ t`` satisfies the exact Pythagorean equivalence:

        ||W_S_c t_hat - W_T_c t||_pi^2 = ||factor @ (t_hat - t*)||_2^2 + const(t)

    up to ridge regularization.
    """

    dim: int
    factor: np.ndarray
    target_align: np.ndarray
    row_contrast_bound: float
    ridge: float
    head_aligned: bool

    @classmethod
    def from_heads(
        cls,
        student_head: np.ndarray,
        teacher_head: np.ndarray | None = None,
        *,
        token_weights: np.ndarray | None = None,
        ridge: float = 1e-6,
        rank_tol: float = 1e-12,
    ) -> VocabularyMetric:
        """Build a latent-space metric from frozen vocabulary projection matrices."""
        if not math.isfinite(ridge) or ridge < 0.0:
            raise ValueError("ridge must be finite and nonnegative")
        if not math.isfinite(rank_tol) or rank_tol < 0.0:
            raise ValueError("rank_tol must be finite and nonnegative")

        w_s = _as_2d_float64(student_head, "student_head")
        vocab, dim = w_s.shape
        if vocab < 2:
            raise ValueError("vocabulary head must have at least 2 rows")

        if token_weights is None:
            weights = np.full(vocab, 1.0 / vocab, dtype=np.float64)
        else:
            weights = np.asarray(token_weights, dtype=np.float64)
            if weights.ndim != 1 or weights.shape[0] != vocab:
                raise ValueError("token_weights must be a 1D array matching vocabulary size")
            if not np.isfinite(weights).all() or np.any(weights < 0.0) or float(weights.sum()) <= 0.0:
                raise ValueError("token_weights must be finite, nonnegative, and have positive sum")
            weights = weights / float(weights.sum())

        mean_s = weights @ w_s
        centered_s = w_s - mean_s[None, :]
        sqrt_w = np.sqrt(weights)[:, None]
        ws_scaled = centered_s * sqrt_w
        gram_s = ws_scaled.T @ ws_scaled
        gram_s = 0.5 * (gram_s + gram_s.T)

        eigvals, eigvecs = np.linalg.eigh(gram_s)
        max_eig = float(np.max(eigvals)) if eigvals.size else 0.0
        keep = eigvals > max(rank_tol * max(max_eig, 1.0), 0.0)
        if not np.any(keep):
            raise ValueError("student_head has zero centered variance")
        factor = (np.sqrt(eigvals[keep])[:, None]) * eigvecs[:, keep].T

        if teacher_head is None:
            target_align = np.eye(dim, dtype=np.float64)
            head_aligned = False
        else:
            w_t = _as_2d_float64(teacher_head, "teacher_head")
            if w_t.shape != w_s.shape:
                raise ValueError("teacher_head shape must match student_head shape")
            mean_t = weights @ w_t
            centered_t = w_t - mean_t[None, :]
            wt_scaled = centered_t * sqrt_w
            cross_st = ws_scaled.T @ wt_scaled
            if ridge > 0.0:
                denom_eig = np.maximum(eigvals, 0.0) + ridge
                target_align = eigvecs @ ((eigvecs.T @ cross_st) / denom_eig[:, None])
            else:
                # Exact Moore-Penrose pseudoinverse on the retained eigenbasis (safe for rank-deficient heads)
                u_keep = eigvecs[:, keep]
                target_align = u_keep @ ((u_keep.T @ cross_st) / eigvals[keep][:, None])
            head_aligned = not np.array_equal(w_s, w_t)

        # For any delta, max_j (w_j^T delta) - min_j (w_j^T delta) <= 2 max_j ||w_j - w_bar||_2 ||delta||_2.
        row_norms = np.linalg.norm(centered_s, axis=1)
        row_contrast_bound = float(2.0 * np.max(row_norms))
        return cls(
            dim=dim,
            factor=np.ascontiguousarray(factor, dtype=np.float64),
            target_align=np.ascontiguousarray(target_align, dtype=np.float64),
            row_contrast_bound=row_contrast_bound,
            ridge=float(ridge),
            head_aligned=head_aligned,
        )

    @classmethod
    def from_fisher_matrices(
        cls,
        fisher_student: np.ndarray,
        fisher_cross: np.ndarray | None = None,
        *,
        row_contrast_bound: float = 0.0,
        ridge: float = 1e-6,
        rank_tol: float = 1e-12,
    ) -> VocabularyMetric:
        """Build a latent-space metric from expected teacher-Fisher ``d x d`` matrices."""
        if not math.isfinite(ridge) or ridge < 0.0:
            raise ValueError("ridge must be finite and nonnegative")
        if not math.isfinite(row_contrast_bound) or row_contrast_bound < 0.0:
            raise ValueError("row_contrast_bound must be finite and nonnegative")
        gram = _as_2d_float64(fisher_student, "fisher_student")
        if gram.shape[0] != gram.shape[1]:
            raise ValueError("fisher_student must be square")
        dim = gram.shape[0]
        gram = 0.5 * (gram + gram.T)
        eigvals, eigvecs = np.linalg.eigh(gram)
        max_eig = float(np.max(eigvals))
        keep = eigvals > max(rank_tol * max(max_eig, 1.0), 0.0)
        if not np.any(keep):
            raise ValueError("fisher_student must have at least one positive eigenvalue")
        factor = (np.sqrt(eigvals[keep])[:, None]) * eigvecs[:, keep].T
        if fisher_cross is None:
            target_align = np.eye(dim, dtype=np.float64)
            head_aligned = False
        else:
            cross = _as_2d_float64(fisher_cross, "fisher_cross")
            if cross.shape != (dim, dim):
                raise ValueError("fisher_cross shape must match fisher_student")
            if ridge > 0.0:
                denom_eig = np.maximum(eigvals, 0.0) + ridge
                target_align = eigvecs @ ((eigvecs.T @ cross) / denom_eig[:, None])
            else:
                u_keep = eigvecs[:, keep]
                target_align = u_keep @ ((u_keep.T @ cross) / eigvals[keep][:, None])
            head_aligned = not np.allclose(gram, cross, atol=1e-12, rtol=1e-12)
        return cls(
            dim=dim,
            factor=np.ascontiguousarray(factor, dtype=np.float64),
            target_align=np.ascontiguousarray(target_align, dtype=np.float64),
            row_contrast_bound=float(row_contrast_bound),
            ridge=float(ridge),
            head_aligned=head_aligned,
        )

    def align_targets(self, teacher_states: np.ndarray) -> np.ndarray:
        """Map teacher states ``t`` to student-head-aligned latent targets ``t*``."""
        t = _as_2d_float64(teacher_states, "teacher_states")
        if t.shape[1] != self.dim:
            raise ValueError(f"expected teacher_states width {self.dim}, got {t.shape[1]}")
        return np.asarray(t @ self.target_align.T, dtype=np.float64)

    def project(self, states: np.ndarray) -> np.ndarray:
        """Project latent states into the whitened vocabulary-metric coordinates ``R_S u``."""
        u = _as_2d_float64(states, "states")
        if u.shape[1] != self.dim:
            raise ValueError(f"expected states width {self.dim}, got {u.shape[1]}")
        return np.asarray(u @ self.factor.T, dtype=np.float64)

    def loss_and_grad(
        self,
        predicted: np.ndarray | pa.FixedSizeListArray | pa.ChunkedArray,
        teacher_states: np.ndarray | pa.FixedSizeListArray | pa.ChunkedArray,
        *,
        parent_states: np.ndarray | pa.FixedSizeListArray | pa.ChunkedArray | None = None,
        sequence_offsets: Sequence[int] | None = None,
        delta_weight: float = 0.0,
        trust_region_weight: float = 0.0,
        normalize_by_target: bool = True,
        eps: float = 1e-12,
    ) -> VocabularyMetricLossResult:
        """Compute head-aligned vocabulary-metric state, motion, and Eq. (8) trust-region loss + gradient."""
        if not math.isfinite(delta_weight) or delta_weight < 0.0:
            raise ValueError("delta_weight must be finite and nonnegative")
        if not math.isfinite(trust_region_weight) or trust_region_weight < 0.0:
            raise ValueError("trust_region_weight must be finite and nonnegative")
        if trust_region_weight > 0.0 and parent_states is None:
            raise ValueError("parent_states must be provided when trust_region_weight > 0")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and positive")

        pred = _as_2d_float64(predicted, "predicted")
        targ = _as_2d_float64(teacher_states, "teacher_states")
        if pred.shape != targ.shape or pred.shape[1] != self.dim:
            raise ValueError(f"predicted and teacher_states must have shape (N, {self.dim})")

        rows = pred.shape[0]
        boundaries = _validate_offsets(sequence_offsets, rows)
        aligned_target = self.align_targets(targ)
        proj_pred = pred @ self.factor.T
        proj_target = aligned_target @ self.factor.T
        residual = proj_pred - proj_target

        if normalize_by_target:
            denom = np.maximum(np.sum(proj_target * proj_target, axis=1), eps)
            state_loss = float(np.mean(np.sum(residual * residual, axis=1) / denom))
            grad_proj = (2.0 / rows) * (residual / denom[:, None])
        else:
            # Matches Theorem 5 exact identity:
            # mean_n ||R_S (t_hat_n - t*_n)||_2^2 == mean_n ||W_S_c t_hat_n - W_T_c t_n||_pi^2 - const
            state_loss = float(np.mean(np.sum(residual * residual, axis=1)))
            grad_proj = (2.0 / rows) * residual

        pair_count = rows - len(boundaries) + 1
        change_loss = 0.0
        if pair_count > 0 and delta_weight >= 0.0:
            valid = np.ones(rows - 1, dtype=bool)
            for boundary in boundaries[1:-1]:
                valid[boundary - 1] = False
            diffs = residual[1:] - residual[:-1]
            valid_diffs = diffs[valid]
            if normalize_by_target:
                next_denom = denom[1:][valid]
                change_loss = float(np.sum(np.sum(valid_diffs * valid_diffs, axis=1) / next_denom) / pair_count)
                contrib = ((2.0 * delta_weight) / pair_count) * (valid_diffs / next_denom[:, None])
            else:
                change_loss = float(np.mean(np.sum(valid_diffs * valid_diffs, axis=1)))
                contrib = ((2.0 * delta_weight) / pair_count) * valid_diffs
            if delta_weight > 0.0:
                valid_indices = np.flatnonzero(valid)
                np.add.at(grad_proj, valid_indices + 1, contrib)
                np.add.at(grad_proj, valid_indices, -contrib)

        trust_region_loss = 0.0
        if parent_states is not None and trust_region_weight > 0.0:
            parent = _as_2d_float64(parent_states, "parent_states")
            if parent.shape != pred.shape:
                raise ValueError("parent_states shape must match predicted shape")
            step_proj = proj_pred - (parent @ self.factor.T)
            if normalize_by_target:
                trust_region_loss = float(np.mean(np.sum(step_proj * step_proj, axis=1) / denom))
                grad_proj = grad_proj + ((2.0 * trust_region_weight) / rows) * (step_proj / denom[:, None])
            else:
                trust_region_loss = float(np.mean(np.sum(step_proj * step_proj, axis=1)))
                grad_proj = grad_proj + ((2.0 * trust_region_weight) / rows) * step_proj

        grad_latent = grad_proj @ self.factor
        loss = state_loss + delta_weight * change_loss + trust_region_weight * trust_region_loss
        if not math.isfinite(loss) or not np.isfinite(grad_latent).all():
            raise ValueError("vocabulary-metric loss overflowed")
        return VocabularyMetricLossResult(
            loss=loss,
            state_loss=state_loss,
            change_loss=change_loss,
            trust_region_loss=trust_region_loss,
            gradient=grad_latent,
            pair_count=pair_count,
        )


@dataclass(frozen=True)
class LogitMarginCertificate:
    """Per-position certification under Equations (8) and (9) of the paper."""

    logit_range: np.ndarray
    top2_margin: np.ndarray
    argmax_preserved: np.ndarray
    sufficient_margin_certified: np.ndarray
    mean_logit_range: float
    max_logit_range: float
    preserved_fraction: float
    certified_fraction: float
    delta_nll: np.ndarray | None
    bound_verified: bool
    passes_nll_tolerance: bool


def certify_logit_margin(
    parent_states: np.ndarray,
    adapted_states: np.ndarray,
    student_head: np.ndarray,
    *,
    reference_tokens: np.ndarray | Sequence[int] | None = None,
    max_nll_tolerance: float = 0.001,
) -> LogitMarginCertificate:
    """Verify Equations (8)-(9) logit-range and top-1 decision preservation bounds."""
    u = _as_2d_float64(parent_states, "parent_states")
    t_hat = _as_2d_float64(adapted_states, "adapted_states")
    w_s = _as_2d_float64(student_head, "student_head")
    if u.shape != t_hat.shape:
        raise ValueError("parent_states and adapted_states must have identical shapes")
    if w_s.shape[1] != u.shape[1] or w_s.shape[0] < 2:
        raise ValueError("student_head must have shape (V >= 2, D)")
    if not math.isfinite(max_nll_tolerance) or max_nll_tolerance < 0.0:
        raise ValueError("max_nll_tolerance must be finite and nonnegative")

    delta = t_hat - u
    logits_parent = u @ w_s.T
    logit_shift = delta @ w_s.T
    logit_range = np.max(logit_shift, axis=1) - np.min(logit_shift, axis=1)

    # Top-two margin a_(1) - a_(2)
    part = np.partition(logits_parent, -2, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    top2_margin = top1 - top2
    sufficient = logit_range < top2_margin

    # Exact Equation (9): for unique maximizer k, (w_j - w_k)^T delta < a_k - a_j for all j != k.
    k = np.argmax(logits_parent, axis=1)
    rows = np.arange(u.shape[0])
    a_k = logits_parent[rows, k]
    b_k = logit_shift[rows, k]
    # Check unique parent maximizer and exact inequality across all j != k
    rhs = a_k[:, None] - logits_parent
    lhs = logit_shift - b_k[:, None]
    is_other = np.ones_like(logits_parent, dtype=bool)
    is_other[rows, k] = False
    unique_parent_max = np.all((rhs > 0.0) | (~is_other), axis=1)
    argmax_preserved = unique_parent_max & np.all((lhs < rhs) | (~is_other), axis=1)

    delta_nll: np.ndarray | None = None
    bound_verified = True
    if reference_tokens is not None:
        raw_tok = np.asarray(reference_tokens)
        if raw_tok.dtype == np.bool_ or not np.issubdtype(raw_tok.dtype, np.integer):
            raise TypeError("reference_tokens must contain integers")
        tok = raw_tok.astype(np.int64, copy=False)
        if tok.ndim != 1 or tok.shape[0] != u.shape[0]:
            raise ValueError("reference_tokens must be a 1D integer array matching row count")
        if np.any(tok < 0) or np.any(tok >= w_s.shape[0]):
            raise ValueError("reference_tokens contains out-of-range token IDs")
        # Exact Eq. (8): Delta l_y = log(sum_j p_j exp(b_j)) - b_y
        a_centered = logits_parent - np.max(logits_parent, axis=1, keepdims=True)
        log_z_parent = np.log(np.sum(np.exp(a_centered), axis=1))
        log_p = a_centered - log_z_parent[:, None]
        b_max = np.max(logit_shift, axis=1, keepdims=True)
        log_mean_exp = b_max[:, 0] + np.log(np.sum(np.exp(log_p + (logit_shift - b_max)), axis=1))
        delta_nll = log_mean_exp - logit_shift[rows, tok]
        bound_verified = bool(np.all(np.abs(delta_nll) <= logit_range + 1e-10))

    max_range = float(np.max(logit_range))
    return LogitMarginCertificate(
        logit_range=logit_range,
        top2_margin=top2_margin,
        argmax_preserved=argmax_preserved,
        sufficient_margin_certified=sufficient,
        mean_logit_range=float(np.mean(logit_range)),
        max_logit_range=max_range,
        preserved_fraction=float(np.mean(argmax_preserved)),
        certified_fraction=float(np.mean(sufficient)),
        delta_nll=delta_nll,
        bound_verified=bound_verified,
        passes_nll_tolerance=max_range <= max_nll_tolerance + 1e-12,
    )


def apply_margin_trust_region(
    parent_states: np.ndarray,
    adapted_states: np.ndarray,
    *,
    max_logit_range: float,
    student_head: np.ndarray | None = None,
    metric: VocabularyMetric | None = None,
    eps: float = 1e-12,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Scale per-position latent residuals so Eq. (8) logit range never exceeds ``max_logit_range``.

    Supply ``student_head`` for exact logit-range bounding ``max(W_S delta) - min(W_S delta)``,
    or ``metric`` for pure latent-space bounding ``metric.row_contrast_bound * ||delta||_2``
    without touching the vocabulary matrix. ``backend`` may be ``"auto"`` (uses pure-Rust
    streaming kernels when ``libjcube_arrow_ipc`` is loaded), ``"rust"``, or ``"numpy"``.
    """
    if backend not in ("auto", "rust", "numpy"):
        raise ValueError(f"backend must be 'auto', 'rust', or 'numpy', got {backend!r}")
    if not math.isfinite(max_logit_range) or max_logit_range <= 0.0:
        raise ValueError("max_logit_range must be finite and positive")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    if (student_head is None) == (metric is None):
        raise ValueError("provide exactly one of student_head or metric")

    u = _as_2d_float64(parent_states, "parent_states")
    t_hat = _as_2d_float64(adapted_states, "adapted_states")
    if u.shape != t_hat.shape:
        raise ValueError("parent_states and adapted_states must have identical shapes")

    from .native_distill import (
        apply_head_trust_region_native,
        apply_latent_trust_region_native,
        has_rust_distill,
    )

    use_rust = backend == "rust" or (backend == "auto" and has_rust_distill())

    if student_head is not None:
        w_s = _as_2d_float64(student_head, "student_head")
        if w_s.shape[1] != u.shape[1]:
            raise ValueError("student_head width must match state dimension")
        if use_rust:
            return apply_head_trust_region_native(u, t_hat, w_s, max_logit_range=max_logit_range, eps=eps)
        delta = t_hat - u
        b = delta @ w_s.T
        ranges = np.max(b, axis=1) - np.min(b, axis=1)
    else:
        assert metric is not None
        if metric.dim != u.shape[1]:
            raise ValueError(f"metric.dim ({metric.dim}) must match state dimension ({u.shape[1]})")
        if metric.row_contrast_bound <= 0.0:
            raise ValueError("metric.row_contrast_bound must be positive for latent trust-region scaling")
        if use_rust:
            return apply_latent_trust_region_native(
                u,
                t_hat,
                row_contrast_bound=metric.row_contrast_bound,
                max_logit_range=max_logit_range,
                eps=eps,
            )
        delta = t_hat - u
        ranges = metric.row_contrast_bound * np.linalg.norm(delta, axis=1)

    scales = np.minimum(1.0, max_logit_range / np.maximum(ranges, eps))
    bounded = u + scales[:, None] * delta
    return bounded, scales


def _recursive_cd_conjugate(a: np.ndarray) -> np.ndarray:
    d = a.shape[-1]
    if d == 1:
        return a.copy()
    half = d // 2
    return np.concatenate((_recursive_cd_conjugate(a[..., :half]), -a[..., half:]), axis=-1)


def _recursive_cd_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Biss et al. [4] Cayley-Dickson multiplication: (a,b)(c,d) = (ac - d_bar b, da + b c_bar)."""
    d = a.shape[-1]
    if d == 1:
        return np.asarray(a * b, dtype=np.float64)
    half = d // 2
    a0, a1 = a[..., :half], a[..., half:]
    b0, b1 = b[..., :half], b[..., half:]
    first = _recursive_cd_product(a0, b0) - _recursive_cd_product(_recursive_cd_conjugate(b1), a1)
    second = _recursive_cd_product(b1, a0) + _recursive_cd_product(a1, _recursive_cd_conjugate(b0))
    return np.asarray(np.concatenate((first, second), axis=-1), dtype=np.float64)


class CayleyDicksonAlgebra:
    """Cayley-Dickson algebra ``A_n`` (dimension ``2^n``) with sign-table randomization."""

    def __init__(self, dim: int, *, signs: np.ndarray | None = None) -> None:
        if dim <= 0 or (dim & (dim - 1)) != 0:
            raise ValueError("Cayley-Dickson dimension must be a positive power of two")
        self.dim = dim
        if signs is None:
            basis = np.eye(dim, dtype=np.float64)
            table = np.empty((dim, dim), dtype=np.float64)
            for i in range(dim):
                for j in range(dim):
                    table[i, j] = round(float(_recursive_cd_product(basis[i], basis[j])[i ^ j]))
            self.signs = table
        else:
            s = np.asarray(signs, dtype=np.float64)
            if s.shape != (dim, dim) or not np.all(np.isin(s, (-1.0, 1.0))):
                raise ValueError("signs must be a (dim, dim) array with entries in {-1, +1}")
            self.signs = s.copy()

        idx = np.arange(dim, dtype=np.int64)
        self.xor_idx = idx[:, None] ^ idx[None, :]
        # For (L(x) @ y)_k = sum_j left_signs[k, j] * x[k ^ j] * y[j]
        self.left_signs = self.signs[self.xor_idx, idx[None, :]]
        # For grad_x_i = sum_k grad_w_k * signs[i, i ^ k] * y[i ^ k]
        self.grad_x_signs = self.signs[idx[:, None], self.xor_idx]

    @classmethod
    def canonical(cls, dim: int) -> CayleyDicksonAlgebra:
        """Return the standard Biss et al. Cayley-Dickson algebra of dimension ``dim``."""
        return cls(dim)

    def randomize_triples(self, seed: int) -> CayleyDicksonAlgebra:
        """Reverse orientation of each unordered nonzero XOR triple with probability 1/2.

        Preserves basis routing ``e_i e_j = +- e_{i xor j}``, identity ``e_0``,
        and basis squares ``e_i^2 = -1`` for ``i > 0``.
        """
        signs = self.signs.copy()
        rng = np.random.default_rng(int(seed))
        for i in range(1, self.dim):
            for j in range(i + 1, self.dim):
                k = i ^ j
                if k > j and int(rng.integers(2)):
                    for x, y in ((i, j), (j, k), (k, i)):
                        signs[x, y] *= -1.0
                        signs[y, x] *= -1.0
        return CayleyDicksonAlgebra(self.dim, signs=signs)

    @staticmethod
    def conjugate(x: np.ndarray) -> np.ndarray:
        """Cayley-Dickson conjugation: keep coordinate 0, negate coordinates 1..d-1."""
        out = np.array(x, dtype=np.float64, copy=True)
        out[..., 1:] *= -1.0
        return out

    def left_matrix(self, x: np.ndarray) -> np.ndarray:
        """Build left-multiplication matrix ``L(x)`` satisfying ``L(x) @ y == mul(x, y)``."""
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.shape[-1] != self.dim:
            raise ValueError(f"expected trailing dim {self.dim}, got {x_arr.shape[-1]}")
        return np.asarray(x_arr[..., self.xor_idx] * self.left_signs, dtype=np.float64)

    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute Cayley-Dickson product ``a * b`` over arbitrary leading batch shapes."""
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        if a_arr.shape[-1] != self.dim or b_arr.shape[-1] != self.dim:
            raise ValueError(f"expected trailing dim {self.dim}")
        left = self.left_matrix(a_arr)
        return np.asarray(np.einsum("...kj,...j->...k", left, b_arr), dtype=np.float64)

    def multiply_backward(self, a: np.ndarray, b: np.ndarray, grad_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical gradients ``(grad_a, grad_b)`` for ``out = multiply(a, b)``."""
        left = self.left_matrix(a)
        grad_b = np.einsum("...kj,...k->...j", left, grad_out)
        # grad_a[..., i] = sum_k grad_out[..., k] * signs[i, i ^ k] * b[..., i ^ k]
        b_perm = b[..., self.xor_idx]  # (..., i, k) since xor_idx[i, k] = i ^ k
        grad_a = np.einsum("...k,...ik,ik->...i", grad_out, b_perm, self.grad_x_signs)
        return grad_a, grad_b

    @staticmethod
    def isotropic_second_moment_factor(topology: str, *, calibrated: bool = True) -> float:
        """Proposition 2 reference factor ``E||m||^2 / ||z||^2`` under isotropic keys."""
        if topology == "split":
            return 1.0 if calibrated else 0.25
        if topology in ("ordered", "random_inner", "random_outer", "random_both", "static", "rank6"):
            return 1.0
        raise ValueError(f"unknown topology: {topology}")


def _rms(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return np.asarray(np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps), dtype=np.float64)


def _unit_vec(b: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sq = np.sum(b * b, axis=-1, keepdims=True)
    active = sq > eps
    norm = np.sqrt(np.maximum(sq, eps))
    return np.asarray(b / norm, dtype=np.float64), np.asarray(norm, dtype=np.float64), np.asarray(active, dtype=bool)


def _unit_vec_backward(grad_u: np.ndarray, u: np.ndarray, norm: np.ndarray, active: np.ndarray) -> np.ndarray:
    dot = np.sum(grad_u * u, axis=-1, keepdims=True)
    proj = grad_u - np.where(active, dot * u, 0.0)
    return np.asarray(proj / norm, dtype=np.float64)


def _cayley_frame(angles: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    skew = np.zeros((dim, dim), dtype=np.float64)
    tri_i, tri_j = np.triu_indices(dim, 1)
    skew[tri_i, tri_j] = angles
    skew[tri_j, tri_i] = -angles
    eye = np.eye(dim, dtype=np.float64)
    inv_minus = np.linalg.inv(eye - skew)
    frame = inv_minus @ (eye + skew)
    return frame, inv_minus


@dataclass
class AdapterForwardDiagnostics:
    """Diagnostics returned alongside adapter predictions."""

    predicted: np.ndarray
    pre_gain_energy_ratio: float
    residual_rms: float


class CalibratedLatentAdapter:
    """Zero-torch calibrated Cayley-Dickson latent adapter with exact analytical backprop.

    Applies all structural feedback from the Sedenion Latent Distillation study:
    - Proposition 2 calibration: per-block 16D key unit normalization for ``split``
      restoring exact isotropic second moment ``1.0`` (versus legacy ``0.25``).
    - Proposition 1 anti-starvation: symmetric nonzero gain initialization with
      small/zero decoder output init so coordinates ``1..31`` receive gradient
      from step 0 instead of being starved by an ungated scalar bypass.
    - Outer algebra control: supports ``random_outer`` and ``random_both`` sign
      randomization as well as a standalone refitted ``rank6`` baseline.
    """

    def __init__(
        self,
        *,
        dim: int = 576,
        units: int = 6,
        block_dim: int = 32,
        topology: str = "split",
        seed: int = 0,
        calibrated_split: bool = True,
        symmetric_gates: bool = True,
        dynamic_energy_norm: bool | None = None,
        gamma: np.ndarray | None = None,
        rms_eps: float = 1e-5,
    ) -> None:
        if topology not in VALID_TOPOLOGIES:
            raise ValueError(f"topology must be one of {VALID_TOPOLOGIES}, got {topology!r}")
        if dim <= 0 or block_dim <= 0 or dim % block_dim != 0:
            raise ValueError("dim must be a positive multiple of block_dim")
        if (block_dim & (block_dim - 1)) != 0 or block_dim < 4:
            raise ValueError("block_dim must be a power of two >= 4")
        if units <= 0:
            raise ValueError("units must be positive")
        if not math.isfinite(rms_eps) or rms_eps <= 0.0:
            raise ValueError("rms_eps must be finite and positive")

        self.dim = dim
        self.units = units
        self.block_dim = block_dim
        self.num_blocks = dim // block_dim
        self.topology = topology
        self.seed = int(seed)
        self.calibrated_split = bool(calibrated_split)
        self.symmetric_gates = bool(symmetric_gates)
        self.dynamic_energy_norm = self.calibrated_split if dynamic_energy_norm is None else bool(dynamic_energy_norm)
        self.rms_eps = float(rms_eps)
        self.value_scale = math.sqrt(float(dim))

        if gamma is None:
            self.gamma = np.ones(dim, dtype=np.float64)
        else:
            g = np.asarray(gamma, dtype=np.float64)
            if g.shape != (dim,) or not np.isfinite(g).all():
                raise ValueError(f"gamma must be a finite 1D array of length {dim}")
            self.gamma = g.copy()

        canonical_outer = CayleyDicksonAlgebra.canonical(block_dim)
        if topology in ("random_outer", "random_both"):
            self.outer_alg = canonical_outer.randomize_triples(230939 + self.seed)
        else:
            self.outer_alg = canonical_outer

        if topology in ("random_inner", "random_both"):
            self.inner_alg = canonical_outer.randomize_triples(130939 + self.seed)
        else:
            self.inner_alg = canonical_outer
        self.half_alg = CayleyDicksonAlgebra.canonical(block_dim // 2)

        rng = np.random.default_rng(112700 + self.seed)
        self.a = rng.normal(0.0, 1.0, size=(units, self.num_blocks, block_dim))
        # Decoder starts tiny/symmetric so step 0 stays near identity while passing nonzero grad to all coords
        self.c = rng.normal(0.0, 0.01, size=(units, self.num_blocks, block_dim)) * 0.012
        if symmetric_gates:
            self.gains = np.full((units, block_dim), 0.25, dtype=np.float64)
            self.gains[:, 0] = 1.0
        else:
            self.gains = np.zeros((units, block_dim), dtype=np.float64)
            self.gains[:, 0] = 1.0
        self.angles = np.zeros(block_dim * (block_dim - 1) // 2, dtype=np.float64)

        # AdamW state for zero-torch training
        self._adam_step = 0
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._native_cache: tuple[tuple[bytes, ...], NativeDistillAdapter] | None = None

    def parameter_count(self) -> int:
        if self.topology == "rank6":
            return 2 * self.units * self.dim
        gain_count = self.units * self.block_dim if self.symmetric_gates else self.units * (self.block_dim - 1)
        return 2 * self.units * self.dim + gain_count + self.angles.size

    def _encode_with_cache(
        self, u: np.ndarray, a_rot: np.ndarray, frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # u: (N, D) -> blocks (N, B, d)
        blocks = u.reshape(u.shape[0], self.num_blocks, self.block_dim)
        u_rot = blocks @ frame.T  # (N, B, d)
        a_bar = CayleyDicksonAlgebra.conjugate(a_rot)  # (U, B, d)
        # Encoded: sum_b mul_outer(a_bar[u, b], u_rot[n, b]) -> (N, U, d)
        left_a = self.outer_alg.left_matrix(a_bar)  # (U, B, d, d)
        out = np.einsum("ubkj,nbj->nuk", left_a, u_rot)
        return out, u_rot, a_bar

    def forward_with_cache(
        self, h10: np.ndarray, h20: np.ndarray, h30: np.ndarray
    ) -> tuple[AdapterForwardDiagnostics, dict[str, Any]]:
        """Run forward pass and return prediction diagnostics plus backprop cache."""
        h10_a = _as_2d_float64(h10, "h10")
        h20_a = _as_2d_float64(h20, "h20")
        h30_a = _as_2d_float64(h30, "h30")
        if not (h10_a.shape == h20_a.shape == h30_a.shape) or h30_a.shape[1] != self.dim:
            raise ValueError(f"h10, h20, h30 must have matching shape (N, {self.dim})")

        r30 = _rms(h30_a, self.rms_eps)
        v = h30_a / r30

        if self.topology == "rank6":
            a_flat = self.a.reshape(self.units, self.dim)
            c_flat = self.c.reshape(self.units, self.dim)
            z0 = (v @ a_flat.T) / self.value_scale  # (N, U)
            delta_out = z0 @ c_flat  # (N, D)
            pre = h30_a + r30 * delta_out
            r_pre = _rms(pre, self.rms_eps)
            normed = pre / r_pre
            pred = normed * self.gamma[None, :]
            diag = AdapterForwardDiagnostics(
                predicted=pred,
                pre_gain_energy_ratio=1.0,
                residual_rms=float(np.sqrt(np.mean((r30 * delta_out) ** 2))),
            )
            cache: dict[str, Any] = {
                "mode": "rank6",
                "v": v,
                "r30": r30,
                "z0": z0,
                "r_pre": r_pre,
                "normed": normed,
            }
            return diag, cache

        frame, inv_minus = _cayley_frame(self.angles, self.block_dim)
        a_rot = self.a @ frame.T  # (U, B, d)
        c_rot = self.c @ frame.T  # (U, B, d)

        enc_v, v_rot, a_bar = self._encode_with_cache(v, a_rot, frame)
        z = enc_v / self.value_scale  # (N, U, d)

        cache = {
            "mode": "structured",
            "frame": frame,
            "inv_minus": inv_minus,
            "a_rot": a_rot,
            "c_rot": c_rot,
            "a_bar": a_bar,
            "v": v,
            "v_rot": v_rot,
            "r30": r30,
            "z": z,
        }

        if self.topology == "static":
            m = z
        else:
            x = h10_a / _rms(h10_a, self.rms_eps)
            diff = h20_a - h10_a
            y = diff / _rms(diff, self.rms_eps)
            enc_x, x_rot, _ = self._encode_with_cache(x, a_rot, frame)
            enc_y, y_rot, _ = self._encode_with_cache(y, a_rot, frame)
            cache["x_rot"] = x_rot
            cache["y_rot"] = y_rot

            if self.topology == "split" and self.calibrated_split:
                half = self.block_dim // 2
                p0, pn0, pa0 = _unit_vec(enc_x[..., :half])
                p1, pn1, pa1 = _unit_vec(enc_x[..., half:])
                q0, qn0, qa0 = _unit_vec(enc_y[..., :half])
                q1, qn1, qa1 = _unit_vec(enc_y[..., half:])
                pz0 = self.half_alg.multiply(p0, z[..., :half])
                pz1 = self.half_alg.multiply(p1, z[..., half:])
                m0 = self.half_alg.multiply(q0, pz0)
                m1 = self.half_alg.multiply(q1, pz1)
                m = np.concatenate((m0, m1), axis=-1)
                cache["split_cal"] = (p0, pn0, pa0, p1, pn1, pa1, q0, qn0, qa0, q1, qn1, qa1, pz0, pz1)
            else:
                p, pn, pa_act = _unit_vec(enc_x)
                q, qn, qa_act = _unit_vec(enc_y)
                if self.topology == "split":
                    half = self.block_dim // 2
                    pz0 = self.half_alg.multiply(p[..., :half], z[..., :half])
                    pz1 = self.half_alg.multiply(p[..., half:], z[..., half:])
                    m0 = self.half_alg.multiply(q[..., :half], pz0)
                    m1 = self.half_alg.multiply(q[..., half:], pz1)
                    m = np.concatenate((m0, m1), axis=-1)
                    cache["split_legacy"] = (p, pn, pa_act, q, qn, qa_act, pz0, pz1)
                else:
                    pz = self.inner_alg.multiply(p, z)
                    m = self.inner_alg.multiply(q, pz)
                    cache["full_prod"] = (p, pn, pa_act, q, qn, qa_act, pz)

        m_raw = m
        if self.dynamic_energy_norm and self.topology not in ("static", "rank6"):
            en_eps = 1e-8
            s_z = np.sum(z * z, axis=-1, keepdims=True) + en_eps
            s_m = np.sum(m_raw * m_raw, axis=-1, keepdims=True) + en_eps
            alpha_en = np.sqrt(s_z / s_m)
            m = alpha_en * m_raw
            cache["dyn_energy"] = (m_raw, s_z, s_m, alpha_en)

        z_energy = float(np.sum(z * z))
        m_energy = float(np.sum(m * m))
        energy_ratio = m_energy / max(z_energy, 1e-12)

        # Combine scalar z[..., :1] and gated central result m[..., 1:]
        if self.symmetric_gates:
            hidden = np.empty_like(m)
            hidden[..., :1] = self.gains[None, :, :1] * z[..., :1]
            hidden[..., 1:] = self.gains[None, :, 1:] * m[..., 1:]
        else:
            hidden = np.concatenate((z[..., :1], self.gains[None, :, 1:] * m[..., 1:]), axis=-1)

        left_c = self.outer_alg.left_matrix(c_rot)  # (U, B, d, d)
        out_rot = np.einsum("ubkj,nuj->nbk", left_c, hidden)  # (N, B, d)
        out_blocks = out_rot @ frame  # (N, B, d)
        delta_out = out_blocks.reshape(h30_a.shape[0], self.dim)
        pre = h30_a + r30 * delta_out
        r_pre = _rms(pre, self.rms_eps)
        normed = pre / r_pre
        pred = normed * self.gamma[None, :]

        cache["m"] = m
        cache["hidden"] = hidden
        cache["out_rot"] = out_rot
        cache["r_pre"] = r_pre
        cache["normed"] = normed

        diag = AdapterForwardDiagnostics(
            predicted=pred,
            pre_gain_energy_ratio=energy_ratio,
            residual_rms=float(np.sqrt(np.mean((r30 * delta_out) ** 2))),
        )
        return diag, cache

    def compile_native(self) -> NativeDistillAdapter:
        """Bake current parameters into a frozen, zero-overhead pure-Rust :class:`NativeDistillAdapter`."""
        from .native_distill import NativeDistillAdapter, bake_fused_matrices_native

        if self.topology == "rank6":
            a_mat = np.ascontiguousarray(self.a.reshape(self.units, self.dim), dtype=np.float64)
            c_mat = np.ascontiguousarray(self.c.reshape(self.units, self.dim), dtype=np.float64)
            gains = np.empty(0, dtype=np.float64)
            inner_ls = None
            half_ls = None
        else:
            a_mat, c_mat = bake_fused_matrices_native(
                dim=self.dim,
                units=self.units,
                block_dim=self.block_dim,
                a=self.a,
                c=self.c,
                angles=self.angles,
                outer_left_signs=self.outer_alg.left_signs,
            )
            gains = np.ascontiguousarray(self.gains, dtype=np.float64)
            inner_ls = (
                np.ascontiguousarray(self.inner_alg.left_signs, dtype=np.float64)
                if self.topology in ("ordered", "random_inner", "random_outer", "random_both")
                else None
            )
            half_ls = (
                np.ascontiguousarray(self.half_alg.left_signs, dtype=np.float64) if self.topology == "split" else None
            )

        return NativeDistillAdapter(
            topology=self.topology,
            dim=self.dim,
            units=self.units,
            block_dim=self.block_dim,
            calibrated_split=self.calibrated_split,
            symmetric_gates=self.symmetric_gates,
            dynamic_energy_norm=self.dynamic_energy_norm,
            rms_eps=self.rms_eps,
            a_mat=a_mat,
            c_mat=c_mat,
            gains=gains,
            gamma=self.gamma,
            inner_left_signs=inner_ls,
            half_left_signs=half_ls,
        )

    def _get_cached_native(self) -> NativeDistillAdapter:
        sig = (
            np.ascontiguousarray(self.a, dtype=np.float64).tobytes(),
            np.ascontiguousarray(self.c, dtype=np.float64).tobytes(),
            np.ascontiguousarray(self.angles, dtype=np.float64).tobytes(),
            np.ascontiguousarray(self.gains, dtype=np.float64).tobytes(),
            np.ascontiguousarray(self.gamma, dtype=np.float64).tobytes(),
        )
        if self._native_cache is not None and self._native_cache[0] == sig:
            return self._native_cache[1]
        compiled = self.compile_native()
        self._native_cache = (sig, compiled)
        return compiled

    def forward(
        self,
        h10: np.ndarray,
        h20: np.ndarray,
        h30: np.ndarray,
        *,
        return_diagnostics: bool = False,
        backend: str = "auto",
    ) -> np.ndarray | AdapterForwardDiagnostics:
        """Compute adapted final hidden states.

        ``backend`` may be ``"auto"`` (uses pure-Rust fused inference when available and
        ``return_diagnostics=False``), ``"rust"``, or ``"numpy"``. For repeated production
        inference without parameter-change checks, call :meth:`compile_native` once.
        """
        if backend not in ("auto", "rust", "numpy"):
            raise ValueError(f"backend must be 'auto', 'rust', or 'numpy', got {backend!r}")
        if not return_diagnostics:
            from .native_distill import has_rust_distill

            if backend == "rust" or (backend == "auto" and has_rust_distill()):
                return cast(np.ndarray, self._get_cached_native().forward(h10, h20, h30))
        diag, _ = self.forward_with_cache(h10, h20, h30)
        return diag if return_diagnostics else diag.predicted

    def backward(self, grad_predicted: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        """Exact analytical parameter gradients from upstream ``dL/d(predicted)``."""
        grad_pred = _as_2d_float64(grad_predicted, "grad_predicted")
        r_pre = cache["r_pre"]
        normed = cache["normed"]
        if grad_pred.shape != normed.shape:
            raise ValueError(
                f"grad_predicted shape {grad_pred.shape} must match cached prediction shape {normed.shape}"
            )
        r30 = cache["r30"]

        # Backprop through gamma * N(pre)
        g_normed = grad_pred * self.gamma[None, :]
        dot = np.sum(g_normed * normed, axis=-1, keepdims=True)
        g_pre = (g_normed - (dot / self.dim) * normed) / r_pre
        g_delta_out = g_pre * r30  # (N, D)

        if cache["mode"] == "rank6":
            v = cache["v"]
            z0 = cache["z0"]
            c_flat = self.c.reshape(self.units, self.dim)
            grad_c = (z0.T @ g_delta_out).reshape(self.c.shape)
            grad_z0 = g_delta_out @ c_flat.T
            grad_a = ((grad_z0.T @ v) / self.value_scale).reshape(self.a.shape)
            return {
                "a": grad_a,
                "c": grad_c,
                "gains": np.zeros_like(self.gains),
                "angles": np.zeros_like(self.angles),
            }

        frame = cache["frame"]
        inv_minus = cache["inv_minus"]
        c_rot = cache["c_rot"]
        a_bar = cache["a_bar"]
        hidden = cache["hidden"]
        out_rot = cache["out_rot"]
        m = cache["m"]
        z = cache["z"]

        g_out_blocks = g_delta_out.reshape(grad_pred.shape[0], self.num_blocks, self.block_dim)
        # out_blocks = out_rot @ frame
        grad_frame = np.einsum("nbk,nbj->kj", out_rot, g_out_blocks)
        g_out_rot = g_out_blocks @ frame.T  # (N, B, d)

        # out_rot[n, b, k] = sum_{u, j} left_c[u, b, k, j] * hidden[n, u, j]
        left_c = self.outer_alg.left_matrix(c_rot)
        g_hidden = np.einsum("ubkj,nbk->nuj", left_c, g_out_rot)
        # grad wrt c_rot[u, b, i] = sum_{n, k} g_out_rot[n, b, k] * signs[i, i^k] * hidden[n, u, i^k]
        hidden_perm = hidden[..., self.outer_alg.xor_idx]  # (N, U, i, k)
        grad_c_rot = np.einsum("nbk,nuik,ik->ubi", g_out_rot, hidden_perm, self.outer_alg.grad_x_signs)

        grad_gains = np.zeros_like(self.gains)
        grad_m = np.zeros_like(m)
        grad_z = np.zeros_like(z)
        if self.symmetric_gates:
            grad_gains[:, :1] = np.sum(g_hidden[..., :1] * z[..., :1], axis=0)
            grad_z[..., :1] += g_hidden[..., :1] * self.gains[None, :, :1]
        else:
            grad_z[..., :1] += g_hidden[..., :1]
        grad_gains[:, 1:] = np.sum(g_hidden[..., 1:] * m[..., 1:], axis=0)
        grad_m[..., 1:] = g_hidden[..., 1:] * self.gains[None, :, 1:]

        if "dyn_energy" in cache:
            m_raw, s_z, s_m, alpha_en = cache["dyn_energy"]
            gm_dot = np.sum(grad_m * m_raw, axis=-1, keepdims=True)
            grad_z += (alpha_en * gm_dot / s_z) * z
            grad_m = alpha_en * (grad_m - (gm_dot / s_m) * m_raw)

        grad_enc_x: np.ndarray | None = None
        grad_enc_y: np.ndarray | None = None

        if self.topology == "static":
            grad_z += grad_m
        elif "split_cal" in cache:
            p0, pn0, pa0, p1, pn1, pa1, q0, qn0, qa0, q1, qn1, qa1, pz0, pz1 = cache["split_cal"]
            half = self.block_dim // 2
            gq0, gpz0 = self.half_alg.multiply_backward(q0, pz0, grad_m[..., :half])
            gq1, gpz1 = self.half_alg.multiply_backward(q1, pz1, grad_m[..., half:])
            gp0, gz0 = self.half_alg.multiply_backward(p0, z[..., :half], gpz0)
            gp1, gz1 = self.half_alg.multiply_backward(p1, z[..., half:], gpz1)
            grad_z[..., :half] += gz0
            grad_z[..., half:] += gz1
            grad_enc_x = np.concatenate(
                (_unit_vec_backward(gp0, p0, pn0, pa0), _unit_vec_backward(gp1, p1, pn1, pa1)), axis=-1
            )
            grad_enc_y = np.concatenate(
                (_unit_vec_backward(gq0, q0, qn0, qa0), _unit_vec_backward(gq1, q1, qn1, qa1)), axis=-1
            )
        elif "split_legacy" in cache:
            p, pn, pa_act, q, qn, qa_act, pz0, pz1 = cache["split_legacy"]
            half = self.block_dim // 2
            gq0, gpz0 = self.half_alg.multiply_backward(q[..., :half], pz0, grad_m[..., :half])
            gq1, gpz1 = self.half_alg.multiply_backward(q[..., half:], pz1, grad_m[..., half:])
            gp0, gz0 = self.half_alg.multiply_backward(p[..., :half], z[..., :half], gpz0)
            gp1, gz1 = self.half_alg.multiply_backward(p[..., half:], z[..., half:], gpz1)
            grad_z[..., :half] += gz0
            grad_z[..., half:] += gz1
            grad_enc_x = _unit_vec_backward(np.concatenate((gp0, gp1), axis=-1), p, pn, pa_act)
            grad_enc_y = _unit_vec_backward(np.concatenate((gq0, gq1), axis=-1), q, qn, qa_act)
        else:
            p, pn, pa_act, q, qn, qa_act, pz = cache["full_prod"]
            gq, gpz = self.inner_alg.multiply_backward(q, pz, grad_m)
            gp, gz = self.inner_alg.multiply_backward(p, z, gpz)
            grad_z += gz
            grad_enc_x = _unit_vec_backward(gp, p, pn, pa_act)
            grad_enc_y = _unit_vec_backward(gq, q, qn, qa_act)

        # Backprop through encode(u) = sum_b mul_outer(bar(a_rot[u, b]), u_blocks[n, b] @ frame.T)
        left_a = self.outer_alg.left_matrix(a_bar)
        grad_a_bar = np.zeros_like(a_bar)

        def accum_encode(g_enc: np.ndarray, u_rot: np.ndarray, raw_u: np.ndarray) -> None:
            nonlocal grad_a_bar, grad_frame
            u_perm = u_rot[..., self.outer_alg.xor_idx]  # (N, B, i, k)
            grad_a_bar += np.einsum("nuk,nbik,ik->ubi", g_enc, u_perm, self.outer_alg.grad_x_signs)
            g_u_rot = np.einsum("ubkj,nuk->nbj", left_a, g_enc)
            raw_blocks = raw_u.reshape(raw_u.shape[0], self.num_blocks, self.block_dim)
            grad_frame += np.einsum("nbk,nbj->kj", g_u_rot, raw_blocks)

        accum_encode(grad_z / self.value_scale, cache["v_rot"], cache["v"])
        if grad_enc_x is not None and grad_enc_y is not None:
            # Recover normalized x and y from x_rot @ frame and y_rot @ frame (since frame^T frame = I)
            x_raw = (cache["x_rot"] @ frame).reshape(grad_pred.shape[0], self.dim)
            y_raw = (cache["y_rot"] @ frame).reshape(grad_pred.shape[0], self.dim)
            accum_encode(grad_enc_x, cache["x_rot"], x_raw)
            accum_encode(grad_enc_y, cache["y_rot"], y_raw)

        grad_a_rot = CayleyDicksonAlgebra.conjugate(grad_a_bar)
        # a_rot = a @ frame.T, c_rot = c @ frame.T
        grad_a = grad_a_rot @ frame
        grad_c = grad_c_rot @ frame
        grad_frame += np.einsum("ubk,ubj->kj", grad_a_rot, self.a)
        grad_frame += np.einsum("ubk,ubj->kj", grad_c_rot, self.c)

        # Cayley transform backward: Q = (I - S)^(-1)(I + S) -> G_S = M^T G_Q (I + Q)^T
        g_skew = inv_minus.T @ grad_frame @ (np.eye(self.block_dim) + frame).T
        tri_i, tri_j = np.triu_indices(self.block_dim, 1)
        grad_angles = (g_skew - g_skew.T)[tri_i, tri_j]

        return {"a": grad_a, "c": grad_c, "gains": grad_gains, "angles": grad_angles}

    def adamw_step(
        self,
        grads: dict[str, np.ndarray],
        *,
        lr: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.995),
        eps: float = 1e-9,
        weight_decay: float = 0.01,
    ) -> None:
        """Apply one deterministic zero-torch AdamW step to all active parameters."""
        self._native_cache = None
        self._adam_step += 1
        beta1, beta2 = betas
        bc1 = 1.0 - beta1**self._adam_step
        bc2 = 1.0 - beta2**self._adam_step
        params: dict[str, np.ndarray] = {"a": self.a, "c": self.c}
        if self.topology != "rank6":
            params["gains"] = self.gains
            params["angles"] = self.angles
        for name, param in params.items():
            g = grads[name]
            if name not in self._m:
                self._m[name] = np.zeros_like(param)
                self._v[name] = np.zeros_like(param)
            if name == "gains" and not self.symmetric_gates:
                # Keep ungated scalar bypass gains[:, 0] == 1.0 untouched by weight decay or updates
                g_active = g[:, 1:]
                m_sub = self._m[name][:, 1:]
                v_sub = self._v[name][:, 1:]
                if weight_decay > 0.0:
                    param[:, 1:] *= 1.0 - lr * weight_decay
                m_sub = beta1 * m_sub + (1.0 - beta1) * g_active
                v_sub = beta2 * v_sub + (1.0 - beta2) * (g_active * g_active)
                self._m[name][:, 1:] = m_sub
                self._v[name][:, 1:] = v_sub
                param[:, 1:] -= lr * (m_sub / bc1) / (np.sqrt(v_sub / bc2) + eps)
                continue
            if weight_decay > 0.0:
                param *= 1.0 - lr * weight_decay
            self._m[name] = beta1 * self._m[name] + (1.0 - beta1) * g
            self._v[name] = beta2 * self._v[name] + (1.0 - beta2) * (g * g)
            m_hat = self._m[name] / bc1
            v_hat = self._v[name] / bc2
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def arrow_forward(self, table: pa.Table, *, backend: str = "auto") -> pa.Table:
        """Run zero-torch keyed Arrow inference enforcing strict ``node_id`` invariants (INV-005/013)."""
        if backend not in ("auto", "rust", "numpy"):
            raise ValueError(f"backend must be 'auto', 'rust', or 'numpy', got {backend!r}")
        required = ("node_id", "h10", "h20", "h30")
        if any(col not in table.schema.names for col in required):
            raise ValueError(f"Arrow table must contain columns {required}")
        ids = table["node_id"]
        if not (pa.types.is_string(ids.type) or pa.types.is_large_string(ids.type)):
            raise TypeError("node_id must contain strings")
        if len(ids) == 0 or ids.null_count or pc.any(pc.equal(ids, "")).as_py():
            raise ValueError("node_id must be nonempty and contain no nulls or empty strings")
        if pc.count_distinct(ids).as_py() != len(ids):
            raise ValueError("node_id must contain unique values")

        from .native_distill import has_rust_distill

        if backend == "rust" or (backend == "auto" and has_rust_distill()):
            try:
                return cast(pa.Table, self._get_cached_native().arrow_forward(table))
            except RuntimeError as exc:
                if "float32" in str(exc) or "node_id" in str(exc) or "column" in str(exc):
                    raise ValueError(str(exc)) from exc
                raise

        h10 = fixed_size_list_to_numpy(table["h10"], allow_chunk_combine=True)
        h20 = fixed_size_list_to_numpy(table["h20"], allow_chunk_combine=True)
        h30 = fixed_size_list_to_numpy(table["h30"], allow_chunk_combine=True)
        pred = self.forward(h10, h20, h30, backend="numpy")
        assert isinstance(pred, np.ndarray)
        f32_max = float(np.finfo(np.float32).max)
        if not np.isfinite(pred).all() or (pred.size > 0 and float(np.max(np.abs(pred))) > f32_max):
            raise ValueError("adapted embedding overflowed float32 representation")
        out_f32 = pred.astype(np.float32)
        out_col = numpy_to_fixed_size_list(out_f32)
        return pa.table({"node_id": ids, "embedding": out_col})

    def step_arrow_temporal_loss(
        self,
        h10: np.ndarray | pa.FixedSizeListArray,
        h20: np.ndarray | pa.FixedSizeListArray,
        h30: np.ndarray | pa.FixedSizeListArray,
        target: np.ndarray | pa.FixedSizeListArray,
        *,
        sequence_offsets: Sequence[int],
        delta_weight: float = 0.1,
        trust_region_weight: float = 0.0,
        normalize_by_target: bool = True,
        metric: VocabularyMetric | None = None,
        lr: float = 0.002,
        weight_decay: float = 0.01,
    ) -> dict[str, float]:
        """Run one end-to-end zero-torch forward, Arrow/metric loss, backward, and AdamW step."""
        from .temporal_loss import temporal_difference_loss

        if not math.isfinite(trust_region_weight) or trust_region_weight < 0.0:
            raise ValueError("trust_region_weight must be finite and nonnegative")

        h10_a = _as_2d_float64(h10, "h10")
        h20_a = _as_2d_float64(h20, "h20")
        h30_a = _as_2d_float64(h30, "h30")
        targ_a = _as_2d_float64(target, "target")
        diag, cache = self.forward_with_cache(h10_a, h20_a, h30_a)
        parent_normed = (h30_a / _rms(h30_a, self.rms_eps)) * self.gamma[None, :] if trust_region_weight > 0.0 else None
        trust_val = 0.0

        if metric is not None:
            res = metric.loss_and_grad(
                diag.predicted,
                targ_a,
                parent_states=parent_normed,
                sequence_offsets=sequence_offsets,
                delta_weight=delta_weight,
                trust_region_weight=trust_region_weight,
                normalize_by_target=normalize_by_target,
            )
            loss_val, state_val, change_val = res.loss, res.state_loss, res.change_loss
            trust_val, grad_pred = res.trust_region_loss, res.gradient
        else:
            pred_arrow = numpy_to_fixed_size_list(diag.predicted)
            targ_arrow = numpy_to_fixed_size_list(targ_a)
            t_res = temporal_difference_loss(
                pred_arrow,
                targ_arrow,
                sequence_offsets=sequence_offsets,
                delta_weight=delta_weight,
                normalize_by_target=normalize_by_target,
            )
            loss_val, state_val, change_val = t_res.loss, t_res.state_loss, t_res.change_loss
            grad_pred = fixed_size_list_to_numpy(t_res.gradient).copy()
            if parent_normed is not None and trust_region_weight > 0.0:
                step_err = diag.predicted - parent_normed
                rows, width = step_err.shape
                if normalize_by_target:
                    denom = np.maximum(np.sum(targ_a * targ_a, axis=1), 1e-12)
                    trust_val = float(np.mean(np.sum(step_err * step_err, axis=1) / denom))
                    grad_pred = grad_pred + ((2.0 * trust_region_weight) / rows) * (step_err / denom[:, None])
                else:
                    trust_val = float(np.mean(step_err * step_err))
                    grad_pred = grad_pred + ((2.0 * trust_region_weight) / (rows * width)) * step_err
                loss_val = loss_val + trust_region_weight * trust_val

        grads = self.backward(grad_pred, cache)
        self.adamw_step(grads, lr=lr, weight_decay=weight_decay)
        return {
            "loss": loss_val,
            "state_loss": state_val,
            "change_loss": change_val,
            "trust_region_loss": trust_val,
            "pre_gain_energy_ratio": diag.pre_gain_energy_ratio,
            "residual_rms": diag.residual_rms,
        }
