"""End-to-end Sedenion Latent Distillation v2 study applying every feedback item from the paper.

Runs four strictly separated, reproducible stages:
  1. Objective & Calibration Ablation on real SmolLM2-135M-Instruct (rev 12fd25f)
     compressed student vs teacher across fresh split-disjoint UltraChat & WikiText-2
     cohorts: compares legacy Sed15 Euclidean state+motion against our head-aligned
     Vocabulary-Gram (zero-logit weight geometry), unlabeled Expected-Fisher Gram,
     and Eq. (8)-(9) Margin Trust-Region guard (for both compressed head W_S != W_T
     and shared head W_S == W_T diagnostics).
  2. Controlled Architecture Comparison ("A test of the remaining hypothesis", Section 8):
     compares rank6, static, static_multidepth, split_legacy, split_cal, ordered_cal,
     split_decoupled, random_inner, random_outer, random_both, mlp_v, and mlp_multidepth
     across 5 matched seeds under locked latent-only dev selection, measuring held-out
     NLL, Teacher KL, Top-1 Agreement, Greedy Decoding prefix length, Eq. (8)-(9)
     certificates, Table 4 B0/B1 ablations, Figure 3 energy ratios, per-example
     correlation r(Delta metric, Delta NLL), FLOPs/token, and wall-clock us/token.
  3. Zero-Torch Arrow Operator End-to-End Parameter Training Verification:
     trains CalibratedLatentAdapter purely in NumPy + PyArrow (zero torch!) using
     VocabularyMetric & Arrow temporal_difference_loss, confirming parameter updates
     reduce both latent loss and held-out language NLL.
  4. Controlled Synthetic Algebraic Composition Benchmark (NEXT.md section 2):
     tests whether calibrated split-16D and ordered-32D Cayley-Dickson operators beat
     rank6, static, static_multidepth, random_inner, random_outer, and matched MLP
     when ground-truth depth-conditioned algebraic interactions exist.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from event_jepa_cube.latent_distillation import (
    CalibratedLatentAdapter,
    VocabularyMetric,
    apply_margin_trust_region,
    certify_logit_margin,
)
from experiments.sedenion_distill.data import prepare_captured_dataset
from experiments.sedenion_distill.models import (
    DistillationAdapter,
    estimate_flops_per_token,
)
from experiments.sedenion_distill.student import (
    CompressionConfig,
    build_compressed_student,
    load_teacher_and_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = REPO_ROOT / ".cache" / "sedenion_distill"
DEFAULT_OUT = REPO_ROOT / "docs" / "benchmarks" / "sedenion-distill-v2.json"


def _rms_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def _prepare_operands(
    h10: np.ndarray, h20: np.ndarray, h30: np.ndarray, target: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Flatten (N, T, D) captures to normalized operands (x, y, v, r30, h30, target)."""
    d = h30.shape[-1]
    h10_f = h10.reshape(-1, d).astype(np.float32)
    h20_f = h20.reshape(-1, d).astype(np.float32)
    h30_f = h30.reshape(-1, d).astype(np.float32)
    t_f = target.reshape(-1, d).astype(np.float32)
    x = h10_f / _rms_np(h10_f)
    diff = h20_f - h10_f
    y = diff / _rms_np(diff)
    r30 = _rms_np(h30_f)
    v = h30_f / r30
    return tuple(torch.from_numpy(a).to(device=device, dtype=torch.float32) for a in (x, y, v, r30, h30_f, t_f))


def paired_bootstrap_ci(diffs: np.ndarray, *, seed: int = 15001, draws: int = 20_000) -> dict[str, float | list[float]]:
    """Owen-Eckles paired percentile 95% CI.

    ``diffs`` has shape ``(n_examples,)`` for single-checkpoint contrasts or
    ``(n_seeds, n_examples)`` for multi-seed contrasts (resampling seeds and
    examples independently to preserve shared examples across seeds).
    """
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if arr.ndim == 1:
        n = arr.shape[0]
        idx = rng.integers(0, n, size=(draws, n))
        samples = arr[idx].mean(axis=1)
        mean = float(arr.mean())
    elif arr.ndim == 2:
        s, n = arr.shape
        ex_idx = rng.integers(0, n, size=(draws, n))
        if s == 1:
            samples = arr[0, ex_idx].mean(axis=1)
        else:
            s_idx = rng.integers(0, s, size=(draws, s))
            # Mean over resampled seeds and resampled examples
            samples = np.empty(draws, dtype=np.float64)
            chunk = 2000
            for start in range(0, draws, chunk):
                end = min(start + chunk, draws)
                # (chunk, s, n)
                sub = arr[s_idx[start:end, :, None], ex_idx[start:end, None, :]]
                samples[start:end] = sub.mean(axis=(1, 2))
        mean = float(arr.mean())
    else:
        raise ValueError("diffs must be 1D or 2D")
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": mean, "ci95": [float(lo), float(hi)]}


@torch.inference_mode()
def compute_training_fisher_metric(
    teacher_train_states: np.ndarray,
    student_head: np.ndarray,
    teacher_head: np.ndarray,
    *,
    device: torch.device,
    ridge: float = 1e-5,
    batch_size: int = 512,
) -> VocabularyMetric:
    """Compute exact expected teacher-Fisher ``d x d`` metric on training states ONLY.

    Strictly unlabeled: uses ONLY teacher hidden states and frozen head matrices
    (ZERO reference token labels, ZERO development/test data). Uses the exact
    algebraic identity:
        E[W_S^T (diag(p_T) - p_T p_T^T) W_T]
        = W_S^T diag(p_bar) W_T - (1/N) sum_n (W_S^T p_{T,n})(W_T^T p_{T,n})^T.
    """
    t_flat = teacher_train_states.reshape(-1, teacher_train_states.shape[-1])
    n, d = t_flat.shape
    v = student_head.shape[0]
    w_s_dev = torch.from_numpy(student_head).to(device=device, dtype=torch.float32)
    w_t_dev = torch.from_numpy(teacher_head).to(device=device, dtype=torch.float32)

    p_sum = torch.zeros(v, device=device, dtype=torch.float32)
    mu_ss = torch.zeros((d, d), device=torch.device("cpu"), dtype=torch.float64)
    mu_st = torch.zeros((d, d), device=torch.device("cpu"), dtype=torch.float64)

    for start in range(0, n, batch_size):
        tb = torch.from_numpy(t_flat[start : start + batch_size]).to(device=device, dtype=torch.float32)
        logits = tb @ w_t_dev.T  # (B, V)
        probs = torch.softmax(logits, dim=-1)  # (B, V)
        p_sum += probs.sum(dim=0)
        mu_s = (probs @ w_s_dev).cpu().to(torch.float64)  # (B, D)
        mu_t = (probs @ w_t_dev).cpu().to(torch.float64)  # (B, D)
        mu_ss += mu_s.T @ mu_s
        mu_st += mu_s.T @ mu_t

    p_bar = (p_sum / float(n)).cpu().numpy().astype(np.float64)
    w_s_64 = student_head.astype(np.float64)
    w_t_64 = teacher_head.astype(np.float64)
    # Exact W_S^T diag(p_bar) W_S - (1/N) sum mu_s mu_s^T
    ws_p = w_s_64 * p_bar[:, None]
    fisher_s = (ws_p.T @ w_s_64) - (mu_ss.cpu().numpy() / float(n))
    fisher_st = (ws_p.T @ w_t_64) - (mu_st.cpu().numpy() / float(n))
    fisher_s = 0.5 * (fisher_s + fisher_s.T)

    # Row contrast bound for latent trust-region scaling
    mean_s = w_s_64.mean(axis=0, keepdims=True)
    row_contrast_bound = float(2.0 * np.max(np.linalg.norm(w_s_64 - mean_s, axis=1)))
    return VocabularyMetric.from_fisher_matrices(
        fisher_s,
        fisher_st,
        row_contrast_bound=row_contrast_bound,
        ridge=ridge,
    )


def _metric_loss_tensors(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    factor_t: torch.Tensor | None,
    align_t: torch.Tensor | None,
) -> torch.Tensor:
    """Per-position normalized state error in either raw Euclidean or Vocabulary/Fisher metric."""
    if factor_t is None:
        e = pred - target
        denom = target.square().sum(dim=-1).clamp_min(1e-12)
        return e.square().sum(dim=-1) / denom
    t_star = target if align_t is None else (target @ align_t.T)
    p_proj = pred @ factor_t.T
    t_proj = t_star @ factor_t.T
    e = p_proj - t_proj
    denom = t_proj.square().sum(dim=-1).clamp_min(1e-12)
    return e.square().sum(dim=-1) / denom


@torch.no_grad()
def eval_latent_error(
    model: DistillationAdapter | None,
    ds: tuple[torch.Tensor, ...],
    *,
    gamma: torch.Tensor,
    factor_t: torch.Tensor | None,
    align_t: torch.Tensor | None,
    batch_size: int = 1024,
    component_mode: str = "all",
) -> tuple[np.ndarray, float]:
    """Return per-position latent error (N,) and mean pre-gain energy ratio."""
    x, y, v, r30, h30, target = ds
    n = x.shape[0]
    errs = np.empty(n, dtype=np.float64)
    ratios: list[float] = []
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        if model is None:
            pred = gamma * (h30[sl] / torch.sqrt(h30[sl].square().mean(dim=-1, keepdim=True) + 1e-5))
        else:
            pred, diag = model(x[sl], y[sl], v[sl], r30[sl], h30[sl], component_mode=component_mode)
            ratios.append(float(diag["energy_ratio"].detach().cpu()))
        errs[sl] = _metric_loss_tensors(pred, target[sl], factor_t=factor_t, align_t=align_t).cpu().double().numpy()
    return errs, (float(np.mean(ratios)) if ratios else 1.0)


def fit_adapter(
    kind: str,
    seed: int,
    train_ds: tuple[torch.Tensor, ...],
    dev_chat: tuple[torch.Tensor, ...],
    dev_prose: tuple[torch.Tensor, ...],
    *,
    gamma: torch.Tensor,
    metric: VocabularyMetric | None,
    delta_weight: float = 0.1,
    trust_region_weight: float = 0.0,
    epochs: int = 8,
    seqs_per_batch: int = 12,
    target_len: int = 48,
    device: torch.device,
) -> tuple[DistillationAdapter, dict[str, Any]]:
    """Train one adapter seed using single-pass contiguous sequence batches and pick best dev epoch."""
    model = DistillationAdapter(kind, seed=seed, gamma=gamma).to(device)
    factor_t = None if metric is None else torch.from_numpy(metric.factor.astype(np.float32)).to(device)
    align_t = None if metric is None else torch.from_numpy(metric.target_align.astype(np.float32)).to(device)

    # Baseline parent dev error under the SAME latent-only metric (parent eligible with ratio 1.0)
    base_chat = float(eval_latent_error(None, dev_chat, gamma=gamma, factor_t=factor_t, align_t=align_t)[0].mean())
    base_prose = float(eval_latent_error(None, dev_prose, gamma=gamma, factor_t=factor_t, align_t=align_t)[0].mean())

    # Precompute projected training targets, parent baseline projections & denominators ONCE
    with torch.no_grad():
        t_raw = train_ds[5]
        u_raw = gamma * (train_ds[4] / torch.sqrt(train_ds[4].square().mean(dim=-1, keepdim=True) + 1e-5))
        if factor_t is None:
            t_proj_all = t_raw
            u_proj_all = u_raw
        else:
            t_aligned = t_raw if align_t is None else (t_raw @ align_t.T)
            t_proj_all = t_aligned @ factor_t.T
            u_proj_all = u_raw @ factor_t.T
        t_denom_all = t_proj_all.square().sum(dim=-1).clamp_min(1e-12)

    # Reshape training operands to (n_seq, target_len, ...) so every batch contains complete sequences
    n_seq = train_ds[0].shape[0] // target_len
    tr_seq = tuple(t.reshape(n_seq, target_len, -1) for t in train_ds[:5])
    t_proj_seq = t_proj_all.reshape(n_seq, target_len, -1)
    u_proj_seq = u_proj_all.reshape(n_seq, target_len, -1)
    t_denom_seq = t_denom_all.reshape(n_seq, target_len)

    # Unified matched LR schedule scaled cleanly to parameter family
    if kind in ("mlp_v", "mlp_multidepth"):
        lr_max, lr_min = 0.004, 0.0004
    elif kind == "rank6":
        lr_max, lr_min = 0.02, 0.002
    else:
        lr_max, lr_min = 0.03, 0.003

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.995), eps=1e-9, weight_decay=0.01)
    rng = torch.Generator(device="cpu").manual_seed(112700 + seed)

    best_ratio = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []

    for ep in range(epochs):
        lr = lr_min + (lr_max - lr_min) * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs - 1, 1)))
        opt.param_groups[0]["lr"] = lr
        model.train()
        perm = torch.randperm(n_seq, generator=rng)
        for seq_ids in perm.split(seqs_per_batch):
            bsz = int(seq_ids.shape[0])
            sids = seq_ids.to(device)
            xb = tr_seq[0].index_select(0, sids).reshape(bsz * target_len, -1)
            yb = tr_seq[1].index_select(0, sids).reshape(bsz * target_len, -1)
            vb = tr_seq[2].index_select(0, sids).reshape(bsz * target_len, -1)
            r30b = tr_seq[3].index_select(0, sids).reshape(bsz * target_len, 1)
            h30b = tr_seq[4].index_select(0, sids).reshape(bsz * target_len, -1)
            tp = t_proj_seq.index_select(0, sids)  # (B, T, P)
            up = u_proj_seq.index_select(0, sids)  # (B, T, P)
            td = t_denom_seq.index_select(0, sids)  # (B, T)

            opt.zero_grad(set_to_none=True)
            pred, _ = model(xb, yb, vb, r30b, h30b)
            p_proj = (pred if factor_t is None else (pred @ factor_t.T)).reshape(bsz, target_len, -1)
            err = p_proj - tp
            loss = (err.square().sum(dim=-1) / td).mean()
            if delta_weight > 0.0 and target_len > 1:
                diff = err[:, 1:, :] - err[:, :-1, :]
                motion = (diff.square().sum(dim=-1) / td[:, 1:]).mean()
                loss = loss + delta_weight * motion
            if trust_region_weight > 0.0:
                # Eq. (8) Fisher trust-region penalty bounding vocabulary-contrast displacement W_S delta
                step_err = p_proj - up
                loss = loss + trust_region_weight * (step_err.square().sum(dim=-1) / td).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite loss for {kind}/seed={seed}/ep={ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        c_err, _ = eval_latent_error(model, dev_chat, gamma=gamma, factor_t=factor_t, align_t=align_t)
        p_err, _ = eval_latent_error(model, dev_prose, gamma=gamma, factor_t=factor_t, align_t=align_t)
        c_mean, p_mean = float(c_err.mean()), float(p_err.mean())
        ratio = max(c_mean / base_chat, p_mean / base_prose)
        history.append({"epoch": ep + 1, "dev_chat": c_mean, "dev_prose": p_mean, "worst_ratio": ratio})
        if ratio < best_ratio:
            best_ratio = ratio
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {
        "kind": kind,
        "seed": seed,
        "params": model.param_count(),
        "flops_per_token": estimate_flops_per_token(kind),
        "best_epoch": best_epoch,
        "best_worst_ratio": best_ratio,
        "history": history,
    }


@torch.inference_mode()
def evaluate_language_cohort(
    parent_states: np.ndarray,
    adapted_states: np.ndarray,
    teacher_states: np.ndarray,
    tokens_2d: np.ndarray,
    student_head: np.ndarray,
    teacher_head: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluate NLL, Teacher KL, Top-1 Teacher Agreement, Hit Rate, and Eq. (8)-(9) bounds."""
    n_seq, t_len, d = parent_states.shape
    u = parent_states.reshape(-1, d)
    a = adapted_states.reshape(-1, d)
    t = teacher_states.reshape(-1, d)
    gold = tokens_2d.reshape(-1)
    total = u.shape[0]

    w_s = torch.from_numpy(student_head).to(device=device, dtype=torch.float32)
    w_t = torch.from_numpy(teacher_head).to(device=device, dtype=torch.float32)

    out_arrays = {
        k: np.empty(total, dtype=np.float64)
        for k in (
            "teacher_nll",
            "parent_nll",
            "adapter_nll",
            "parent_kl",
            "adapter_kl",
            "parent_agree",
            "adapter_agree",
            "parent_hit",
            "adapter_hit",
            "logit_range",
            "top2_margin",
            "argmax_preserved",
        )
    }

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        sl = slice(start, end)
        ut = torch.from_numpy(u[sl]).to(device=device, dtype=torch.float32)
        at = torch.from_numpy(a[sl]).to(device=device, dtype=torch.float32)
        tt = torch.from_numpy(t[sl]).to(device=device, dtype=torch.float32)
        gb = torch.from_numpy(gold[sl]).to(device=device, dtype=torch.long)
        idx = torch.arange(end - start, device=device)

        log_t = torch.log_softmax(tt @ w_t.T, dim=-1)
        p_t = log_t.exp()
        t_top = log_t.argmax(dim=-1)

        logits_p = ut @ w_s.T
        logits_a = at @ w_s.T
        log_p = torch.log_softmax(logits_p, dim=-1)
        log_a = torch.log_softmax(logits_a, dim=-1)

        out_arrays["teacher_nll"][sl] = (-log_t[idx, gb]).cpu().double().numpy()
        out_arrays["parent_nll"][sl] = (-log_p[idx, gb]).cpu().double().numpy()
        out_arrays["adapter_nll"][sl] = (-log_a[idx, gb]).cpu().double().numpy()
        out_arrays["parent_kl"][sl] = (p_t * (log_t - log_p)).sum(dim=-1).cpu().double().numpy()
        out_arrays["adapter_kl"][sl] = (p_t * (log_t - log_a)).sum(dim=-1).cpu().double().numpy()

        p_top = logits_p.argmax(dim=-1)
        a_top = logits_a.argmax(dim=-1)
        out_arrays["parent_agree"][sl] = (p_top == t_top).cpu().double().numpy() * 100.0
        out_arrays["adapter_agree"][sl] = (a_top == t_top).cpu().double().numpy() * 100.0
        out_arrays["parent_hit"][sl] = (p_top == gb).cpu().double().numpy() * 100.0
        out_arrays["adapter_hit"][sl] = (a_top == gb).cpu().double().numpy() * 100.0

        # Eq. (8)-(9) logit range & top-2 margin
        shift = logits_a - logits_p
        lrange = shift.max(dim=-1).values - shift.min(dim=-1).values
        top2 = torch.topk(logits_p, k=2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        out_arrays["logit_range"][sl] = lrange.cpu().double().numpy()
        out_arrays["top2_margin"][sl] = margin.cpu().double().numpy()
        out_arrays["argmax_preserved"][sl] = (p_top == a_top).cpu().double().numpy()

    # Reshape to per-example averages (n_seq,)
    per_ex = {k: v.reshape(n_seq, t_len).mean(axis=1) for k, v in out_arrays.items()}
    delta_nll_ex = per_ex["adapter_nll"] - per_ex["parent_nll"]
    delta_kl_ex = per_ex["adapter_kl"] - per_ex["parent_kl"]
    delta_agree_ex = per_ex["adapter_agree"] - per_ex["parent_agree"]
    delta_hit_ex = per_ex["adapter_hit"] - per_ex["parent_hit"]

    nll_ci = paired_bootstrap_ci(delta_nll_ex, seed=15033 + n_seq)
    kl_ci = paired_bootstrap_ci(delta_kl_ex, seed=15044 + n_seq)
    agree_ci = paired_bootstrap_ci(delta_agree_ex, seed=15055 + n_seq)
    hit_ci = paired_bootstrap_ci(delta_hit_ex, seed=15066 + n_seq)

    return {
        "teacher_nll": float(per_ex["teacher_nll"].mean()),
        "parent_nll": float(per_ex["parent_nll"].mean()),
        "adapter_nll": float(per_ex["adapter_nll"].mean()),
        "parent_kl": float(per_ex["parent_kl"].mean()),
        "adapter_kl": float(per_ex["adapter_kl"].mean()),
        "parent_agree_pp": float(per_ex["parent_agree"].mean()),
        "adapter_agree_pp": float(per_ex["adapter_agree"].mean()),
        "delta_nll": nll_ci,
        "delta_kl": kl_ci,
        "delta_agree_pp": agree_ci,
        "delta_hit_pp": hit_ci,
        "per_example_delta_nll": delta_nll_ex,
        "eq8_mean_logit_range": float(out_arrays["logit_range"].mean()),
        "eq8_p95_logit_range": float(np.percentile(out_arrays["logit_range"], 95)),
        "eq8_bound_holds_all": bool(
            np.all(np.abs(out_arrays["adapter_nll"] - out_arrays["parent_nll"]) <= out_arrays["logit_range"] + 1e-5)
        ),
        "eq9_preserved_frac": float(out_arrays["argmax_preserved"].mean()),
        "eq9_sufficient_frac": float(np.mean(out_arrays["logit_range"] < out_arrays["top2_margin"])),
        "passes_gate_001": bool(nll_ci["ci95"][1] < 0.001),
        "strictly_improves_nll": bool(nll_ci["ci95"][1] < 0.0),
    }


@torch.inference_mode()
def evaluate_greedy_decoding(
    teacher_model: torch.nn.Module,
    student_model: torch.nn.Module,
    adapter: DistillationAdapter,
    prompts: list[list[int]],
    *,
    device: torch.device,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Compare exact teacher-prefix match length in autoregressive greedy decoding."""

    def rollout_teacher(prompt: list[int]) -> list[int]:
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        gen: list[int] = []
        past = None
        for _ in range(max_new_tokens):
            inp = ids if past is None else ids[:, -1:]
            out = teacher_model(input_ids=inp, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax().item())
            gen.append(nxt)
            ids = torch.cat((ids, torch.tensor([[nxt]], device=device)), dim=1)
        return gen

    def rollout_student(prompt: list[int], use_adapter: bool) -> list[int]:
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        gen: list[int] = []
        past = None
        for _ in range(max_new_tokens):
            inp = ids if past is None else ids[:, -1:]
            captured: dict[int, torch.Tensor] = {}
            hooks = []
            if use_adapter:
                for depth in (10, 20, 30):

                    def _hk(_m, _a, output, d=depth, store=captured):
                        hs = output[0] if isinstance(output, tuple) else output
                        store[d] = hs[:, -1:, :].detach()

                    hooks.append(student_model.model.layers[depth - 1].register_forward_hook(_hk))
            try:
                out = student_model.model(input_ids=inp, past_key_values=past, use_cache=True)
            finally:
                for hk in hooks:
                    hk.remove()
            past = out.past_key_values
            if use_adapter:
                h10 = captured[10][:, 0, :]
                h20 = captured[20][:, 0, :]
                h30 = captured[30][:, 0, :]
                x = h10 / torch.sqrt(h10.square().mean(dim=-1, keepdim=True) + 1e-5)
                diff = h20 - h10
                y = diff / torch.sqrt(diff.square().mean(dim=-1, keepdim=True) + 1e-5)
                r30 = torch.sqrt(h30.square().mean(dim=-1, keepdim=True) + 1e-5)
                v = h30 / r30
                hs_final, _ = adapter(x, y, v, r30, h30)
            else:
                hs_final = out.last_hidden_state[:, -1, :]
            logits = hs_final @ student_model.lm_head.weight.T
            nxt = int(logits[0].argmax().item())
            gen.append(nxt)
            ids = torch.cat((ids, torch.tensor([[nxt]], device=device)), dim=1)
        return gen

    def prefix_match(a: list[int], b: list[int]) -> int:
        m = 0
        for x, y in zip(a, b, strict=False):
            if x != y:
                break
            m += 1
        return m

    base_lens: list[int] = []
    adapt_lens: list[int] = []
    for p in prompts:
        t_gen = rollout_teacher(p)
        b_gen = rollout_student(p, use_adapter=False)
        a_gen = rollout_student(p, use_adapter=True)
        base_lens.append(prefix_match(b_gen, t_gen))
        adapt_lens.append(prefix_match(a_gen, t_gen))

    base_arr = np.asarray(base_lens, dtype=np.float64)
    adapt_arr = np.asarray(adapt_lens, dtype=np.float64)
    return {
        "n_prompts": len(prompts),
        "max_new_tokens": max_new_tokens,
        "parent_mean_prefix": float(base_arr.mean()),
        "adapter_mean_prefix": float(adapt_arr.mean()),
        "paired_difference": paired_bootstrap_ci(adapt_arr - base_arr, seed=15079),
    }


def benchmark_adapter_latency_us(
    model: DistillationAdapter,
    sample_batch: tuple[torch.Tensor, ...],
    *,
    repeats: int = 30,
) -> float:
    """Measure CPU single-thread median batch-512 amortized wall-clock latency in microseconds per token."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        m_cpu = DistillationAdapter(model.kind, seed=model.seed, gamma=model.gamma.cpu()).eval()
        m_cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
        x, y, v, r30, h30 = [t[:512].cpu() for t in sample_batch[:5]]
        with torch.inference_mode():
            for _ in range(5):
                m_cpu(x, y, v, r30, h30)
            times: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                m_cpu(x, y, v, r30, h30)
                times.append((time.perf_counter() - t0) * 1e6 / 512.0)
        return float(np.median(times))
    finally:
        torch.set_num_threads(prev_threads)


def run_zero_torch_arrow_verification(
    h10_fit: np.ndarray,
    h20_fit: np.ndarray,
    h30_fit: np.ndarray,
    target_fit: np.ndarray,
    h10_test: np.ndarray,
    h20_test: np.ndarray,
    h30_test: np.ndarray,
    target_test: np.ndarray,
    tokens_test: np.ndarray,
    gamma: np.ndarray,
    student_head: np.ndarray,
    teacher_head: np.ndarray,
    metric: VocabularyMetric,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Close SESSION_LOG.md:64 & Appendix A: train CalibratedLatentAdapter purely in zero-torch NumPy/Arrow."""
    adapter = CalibratedLatentAdapter(
        dim=576,
        units=6,
        block_dim=32,
        topology="split",
        seed=0,
        calibrated_split=True,
        symmetric_gates=True,
        gamma=gamma,
    )
    n_seq, t_len, d = h30_fit[:32].shape
    offsets = list(range(0, n_seq * t_len + 1, t_len))
    h10_f = h10_fit[:32].reshape(-1, d).astype(np.float64)
    h20_f = h20_fit[:32].reshape(-1, d).astype(np.float64)
    h30_f = h30_fit[:32].reshape(-1, d).astype(np.float64)
    t_f = target_fit[:32].reshape(-1, d).astype(np.float64)

    # Evaluate before any update
    w_before = adapter.c.copy()
    init_diag = adapter.forward(h10_f, h20_f, h30_f, return_diagnostics=True)
    loss_before = metric.loss_and_grad(
        init_diag.predicted, t_f, sequence_offsets=offsets, delta_weight=0.1, normalize_by_target=True
    ).loss

    # 20 zero-torch analytical-backprop AdamW steps on real captured sequences (with Eq. 8 trust region)
    for _ in range(20):
        adapter.step_arrow_temporal_loss(
            h10_f,
            h20_f,
            h30_f,
            t_f,
            sequence_offsets=offsets,
            delta_weight=0.1,
            trust_region_weight=0.30,
            normalize_by_target=True,
            metric=metric,
            lr=0.002,
            weight_decay=0.01,
        )

    after_diag = adapter.forward(h10_f, h20_f, h30_f, return_diagnostics=True)
    loss_after = metric.loss_and_grad(
        after_diag.predicted, t_f, sequence_offsets=offsets, delta_weight=0.1, normalize_by_target=True
    ).loss
    weight_delta_norm = float(np.linalg.norm(adapter.c - w_before))

    # Held-out test evaluation (first 32 test windows)
    nt, tt_len, _ = h30_test[:32].shape
    pred_test = adapter.forward(
        h10_test[:32].reshape(-1, d),
        h20_test[:32].reshape(-1, d),
        h30_test[:32].reshape(-1, d),
    ).reshape(nt, tt_len, d)
    parent_test = (h30_test[:32] / _rms_np(h30_test[:32]) * gamma[None, None, :]).astype(np.float32)
    lang = evaluate_language_cohort(
        parent_test,
        pred_test.astype(np.float32),
        target_test[:32],
        tokens_test[:32],
        student_head,
        teacher_head,
        device=device,
    )
    # Also verify exact Eq. (8)-(9) certification via zero-torch certify_logit_margin on a 64-token slice
    cert = certify_logit_margin(
        parent_test.reshape(-1, d)[:64],
        pred_test.reshape(-1, d)[:64],
        student_head,
        reference_tokens=tokens_test[:32].reshape(-1)[:64],
    )
    # And trust-region enforcement check
    bounded, scales = apply_margin_trust_region(
        parent_test.reshape(-1, d)[:64],
        pred_test.reshape(-1, d)[:64],
        max_logit_range=0.05,
        student_head=student_head,
    )
    cert_bounded = certify_logit_margin(
        parent_test.reshape(-1, d)[:64],
        bounded,
        student_head,
        reference_tokens=tokens_test[:32].reshape(-1)[:64],
        max_nll_tolerance=0.05,
    )
    return {
        "steps": 20,
        "sequences": n_seq,
        "positions": n_seq * t_len,
        "loss_before": float(loss_before),
        "loss_after": float(loss_after),
        "parameter_delta_l2": weight_delta_norm,
        "pre_gain_energy_ratio": float(after_diag.pre_gain_energy_ratio),
        "heldout_32seq_parent_nll": lang["parent_nll"],
        "heldout_32seq_adapter_nll": lang["adapter_nll"],
        "heldout_32seq_delta_nll": lang["delta_nll"],
        "heldout_32seq_delta_kl": lang["delta_kl"],
        "eq8_cert_bound_verified": cert.bound_verified,
        "eq8_trust_region_max_range": cert_bounded.max_logit_range,
        "eq8_trust_region_passes": cert_bounded.passes_nll_tolerance,
        "trust_region_mean_scale": float(np.mean(scales)),
    }


def run_synthetic_algebraic_benchmark(device: torch.device, seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> dict[str, Any]:
    """Isolated synthetic composition test (NEXT.md section 2).

    Tests whether calibrated split 16+16 and ordered 32D Cayley-Dickson adapters beat
    rank6, static, static_multidepth, random_inner, random_outer, and matched MLP when
    the ground-truth hidden-state correction IS generated by depth-conditioned
    split-sedenion (A4 + A4) or 32D (A5) algebraic multiplication.
    """
    dim = 128  # 4 blocks of 32D for crisp fast 5-seed evaluation
    units = 4
    block_dim = 32
    n_train, n_dev, n_test = 2048, 512, 1024

    results: dict[str, Any] = {}
    for target_kind in ("split_sedenion_gt", "ordered_32d_gt"):
        rng = np.random.default_rng(7001 if target_kind == "split_sedenion_gt" else 7002)
        h10 = rng.normal(0.0, 1.0, size=(n_train + n_dev + n_test, dim)).astype(np.float32)
        h20 = h10 + 0.8 * rng.normal(0.0, 1.0, size=(n_train + n_dev + n_test, dim)).astype(np.float32)
        h30 = h20 + 0.8 * rng.normal(0.0, 1.0, size=(n_train + n_dev + n_test, dim)).astype(np.float32)
        gamma_np = np.ones(dim, dtype=np.float32)
        gamma_t = torch.from_numpy(gamma_np).to(device)

        # Ground-truth teacher generated by a fixed clean split-16D or ordered-32D operator (pure non-scalar signal!)
        gt_kind = "split_cal" if target_kind == "split_sedenion_gt" else "ordered_cal"
        gt = DistillationAdapter(gt_kind, dim=dim, units=units, block_dim=block_dim, seed=999, gamma=gamma_t).to(device)
        with torch.no_grad():
            gt.c.mul_(12.0)  # Clear ~0.04 normalized state error residual
            gt.gains[:, 0].zero_()  # Pure depth-dependent multiplicative signal (zero static scalar shortcut!)
            gt.gains[:, 1:].fill_(1.0)
        x_all, y_all, v_all, r30_all, h30_all, _ = _prepare_operands(
            h10[:, None, :], h20[:, None, :], h30[:, None, :], h30[:, None, :], device
        )
        noise_gen = torch.Generator(device="cpu").manual_seed(7101 if target_kind == "split_sedenion_gt" else 7102)
        with torch.no_grad():
            t_all, _ = gt(x_all, y_all, v_all, r30_all, h30_all)
            noise = torch.randn(t_all.shape, generator=noise_gen, dtype=t_all.dtype).to(t_all.device)
            t_all = t_all + 0.01 * noise

        all_tensors = (x_all, y_all, v_all, r30_all, h30_all, t_all)
        tr = tuple(t[:n_train] for t in all_tensors)
        dv = tuple(t[n_train : n_train + n_dev] for t in all_tensors)
        te = tuple(t[n_train + n_dev : n_train + n_dev + n_test] for t in all_tensors)
        base_err = float(eval_latent_error(None, te, gamma=gamma_t, factor_t=None, align_t=None)[0].mean())

        arms = (
            "rank6",
            "static",
            "static_multidepth",
            "split_legacy",
            "split_cal",
            "ordered_cal",
            "random_inner",
            "random_outer",
            "mlp_multidepth",
        )
        arm_scores: dict[str, list[float]] = {a: [] for a in arms}
        arm_energy: dict[str, list[float]] = {a: [] for a in arms}

        for arm in arms:
            for s in seeds:
                m = DistillationAdapter(arm, dim=dim, units=units, block_dim=block_dim, seed=s, gamma=gamma_t).to(
                    device
                )
                lr = 0.01 if arm in ("mlp_multidepth", "rank6") else 0.03
                opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
                best_dv = float("inf")
                best_sd = None
                gen = torch.Generator().manual_seed(8000 + s)
                for ep in range(20):
                    opt.param_groups[0]["lr"] = lr * 0.5 * (1.0 + math.cos(math.pi * ep / 19.0)) + lr * 0.05
                    m.train()
                    for idx_cpu in torch.randperm(n_train, generator=gen).split(256):
                        idx = idx_cpu.to(device)
                        opt.zero_grad(set_to_none=True)
                        pred, _ = m(
                            tr[0].index_select(0, idx),
                            tr[1].index_select(0, idx),
                            tr[2].index_select(0, idx),
                            tr[3].index_select(0, idx),
                            tr[4].index_select(0, idx),
                        )
                        loss = _metric_loss_tensors(
                            pred, tr[5].index_select(0, idx), factor_t=None, align_t=None
                        ).mean()
                        loss.backward()
                        opt.step()
                    m.eval()
                    dv_e = float(eval_latent_error(m, dv, gamma=gamma_t, factor_t=None, align_t=None)[0].mean())
                    if dv_e < best_dv:
                        best_dv = dv_e
                        best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                assert best_sd is not None
                m.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                te_e, te_en = eval_latent_error(m, te, gamma=gamma_t, factor_t=None, align_t=None)
                arm_scores[arm].append(float(te_e.mean()))
                arm_energy[arm].append(te_en)

        results[target_kind] = {
            "parent_error": base_err,
            "arms": {
                arm: {
                    "mean_test_error": float(np.mean(arm_scores[arm])),
                    "std_test_error": float(np.std(arm_scores[arm])),
                    "reduction_pct": float(100.0 * (base_err - np.mean(arm_scores[arm])) / base_err),
                    "mean_energy_ratio": float(np.mean(arm_energy[arm])),
                }
                for arm in arms
            },
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--greedy-prompts", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    train_device = torch.device("cpu")
    print(
        f"[SedenionDistill v2] Running llm_device={device}, train_device={train_device}, "
        f"seeds={args.seeds}, epochs={args.epochs}",
        flush=True,
    )
    t_start = time.perf_counter()

    # --- 1. Capture compressed-head (Sed10-faithful: W_S != W_T) AND shared-head (W_S == W_T) cohorts ---
    cfg_comp = CompressionConfig(proj_bits=3, vocab_bits=4, group_size=32, seed=20261215, compress_head=True)
    run_dir, cap_meta = prepare_captured_dataset(args.cache_dir, compression=cfg_comp, device=device)
    teacher_dir = Path(cap_meta["teacher_dir"])
    samples = json.loads((args.cache_dir / "samples_v2.json").read_text())
    target_len = int(samples["target_len"])

    gamma_np = np.load(run_dir / "gamma.npy")
    gamma_t = torch.from_numpy(gamma_np).to(device=train_device, dtype=torch.float32)
    student_head = np.load(run_dir / "student_head.npy")
    teacher_head = np.load(run_dir / "teacher_head.npy")

    def load_split(group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h10 = np.load(run_dir / f"{group}_h10.npy")
        h20 = np.load(run_dir / f"{group}_h20.npy")
        h30 = np.load(run_dir / f"{group}_h30.npy")
        base = np.load(run_dir / f"{group}_base.npy")
        targ = np.load(teacher_dir / f"{group}_target.npy")
        toks = np.asarray([r["tokens"][-target_len:] for r in samples["groups"][group]], dtype=np.int64)
        return h10, h20, h30, base, targ, toks

    splits = {g: load_split(g) for g in ("chat_fit", "chat_dev", "chat_test", "prose_fit", "prose_dev", "prose_test")}
    print(f"[Capture ready] {cap_meta['counts']} student_meta={cap_meta['student_meta']}", flush=True)

    # Prepare balanced mixed training tensors and domain dev/test tensors
    train_h10 = np.concatenate((splits["chat_fit"][0], splits["prose_fit"][0]), axis=0)
    train_h20 = np.concatenate((splits["chat_fit"][1], splits["prose_fit"][1]), axis=0)
    train_h30 = np.concatenate((splits["chat_fit"][2], splits["prose_fit"][2]), axis=0)
    train_targ = np.concatenate((splits["chat_fit"][4], splits["prose_fit"][4]), axis=0)

    train_ds = _prepare_operands(train_h10, train_h20, train_h30, train_targ, train_device)
    dev_chat = _prepare_operands(*splits["chat_dev"][:3], splits["chat_dev"][4], train_device)
    dev_prose = _prepare_operands(*splits["prose_dev"][:3], splits["prose_dev"][4], train_device)
    test_chat = _prepare_operands(*splits["chat_test"][:3], splits["chat_test"][4], train_device)
    test_prose = _prepare_operands(*splits["prose_test"][:3], splits["prose_test"][4], train_device)

    # Precompute our two latent-only metrics (ZERO reference token labels!)
    t_m = time.perf_counter()
    vocab_metric = VocabularyMetric.from_heads(student_head, teacher_head, ridge=1e-5)
    fisher_metric = compute_training_fisher_metric(train_targ, student_head, teacher_head, device=device, ridge=1e-5)
    print(
        f"[Metrics built in {time.perf_counter() - t_m:.2f}s] "
        f"vocab_factor={vocab_metric.factor.shape}, fisher_factor={fisher_metric.factor.shape}, "
        f"row_contrast_bound={vocab_metric.row_contrast_bound:.3f}",
        flush=True,
    )

    seeds = tuple(range(args.seeds))

    # --- PART 1: Objective & Calibration Ablation (Why Sed15 failed -> What makes it work!) ---
    print("\n=== PART 1: Objective & Calibration Ablation (5 seeds) ===", flush=True)
    ablation_specs = [
        ("sed15_legacy_static_euclidean", "static_legacy", None, 0.0),
        ("sed15_legacy_split_euclidean", "split_legacy", None, 0.0),
        ("fix1_vocab_gram_split_cal", "split_cal", vocab_metric, 0.0),
        ("fix2_fisher_dynnorm_split_cal", "split_cal", fisher_metric, 0.0),
        ("fix3_fisher_tr030_split_cal", "split_cal", fisher_metric, 0.30),
        ("fix3_fisher_tr030_rank6", "rank6", fisher_metric, 0.30),
    ]
    part1_results: dict[str, Any] = {}
    for label, kind, met, tr_w in ablation_specs:
        models_s: list[DistillationAdapter] = []
        infos: list[dict[str, Any]] = []
        for s in seeds:
            m, info = fit_adapter(
                kind,
                s,
                train_ds,
                dev_chat,
                dev_prose,
                gamma=gamma_t,
                metric=met,
                delta_weight=0.1,
                trust_region_weight=tr_w,
                epochs=args.epochs,
                target_len=target_len,
                device=train_device,
            )
            models_s.append(m)
            infos.append(info)
        best_idx = min(range(len(seeds)), key=lambda i: infos[i]["best_worst_ratio"])
        best_model = models_s[best_idx]
        mean_dev_ratio = float(np.mean([i["best_worst_ratio"] for i in infos]))

        # Evaluate raw Euclidean error AND Fisher-metric error across 5 seeds
        f_t = torch.from_numpy(fisher_metric.factor.astype(np.float32)).to(train_device)
        a_t = torch.from_numpy(fisher_metric.target_align.astype(np.float32)).to(train_device)
        chat_euc_5, prose_euc_5, chat_fish_5, prose_fish_5 = [], [], [], []
        chat_en_5, prose_en_5 = [], []
        for m in models_s:
            ce, cen = eval_latent_error(m, test_chat, gamma=gamma_t, factor_t=None, align_t=None)
            pe, pen = eval_latent_error(m, test_prose, gamma=gamma_t, factor_t=None, align_t=None)
            cf, _ = eval_latent_error(m, test_chat, gamma=gamma_t, factor_t=f_t, align_t=a_t)
            pf, _ = eval_latent_error(m, test_prose, gamma=gamma_t, factor_t=f_t, align_t=a_t)
            chat_euc_5.append(ce.mean())
            prose_euc_5.append(pe.mean())
            chat_fish_5.append(cf.mean())
            prose_fish_5.append(pf.mean())
            chat_en_5.append(cen)
            prose_en_5.append(pen)

        # Evaluate language on development-selected checkpoint
        with torch.no_grad():
            pred_c, _ = best_model(*test_chat[:5])
            pred_p, _ = best_model(*test_prose[:5])
        pred_c_np = pred_c.cpu().numpy().reshape(splits["chat_test"][3].shape)
        pred_p_np = pred_p.cpu().numpy().reshape(splits["prose_test"][3].shape)
        lang_c = evaluate_language_cohort(
            splits["chat_test"][3],
            pred_c_np,
            splits["chat_test"][4],
            splits["chat_test"][5],
            student_head,
            teacher_head,
            device=device,
        )
        lang_p = evaluate_language_cohort(
            splits["prose_test"][3],
            pred_p_np,
            splits["prose_test"][4],
            splits["prose_test"][5],
            student_head,
            teacher_head,
            device=device,
        )

        # Per-example correlation between delta_metric_error and delta_nll (cf. Sed15 r = +0.036 / -0.056!)
        m_f = None if met is None else torch.from_numpy(met.factor.astype(np.float32)).to(train_device)
        m_a = None if met is None else torch.from_numpy(met.target_align.astype(np.float32)).to(train_device)
        base_c_m = (
            eval_latent_error(None, test_chat, gamma=gamma_t, factor_t=m_f, align_t=m_a)[0]
            .reshape(-1, target_len)
            .mean(1)
        )
        ad_c_m = (
            eval_latent_error(best_model, test_chat, gamma=gamma_t, factor_t=m_f, align_t=m_a)[0]
            .reshape(-1, target_len)
            .mean(1)
        )
        base_p_m = (
            eval_latent_error(None, test_prose, gamma=gamma_t, factor_t=m_f, align_t=m_a)[0]
            .reshape(-1, target_len)
            .mean(1)
        )
        ad_p_m = (
            eval_latent_error(best_model, test_prose, gamma=gamma_t, factor_t=m_f, align_t=m_a)[0]
            .reshape(-1, target_len)
            .mean(1)
        )
        corr_c = float(np.corrcoef(ad_c_m - base_c_m, lang_c["per_example_delta_nll"])[0, 1])
        corr_p = float(np.corrcoef(ad_p_m - base_p_m, lang_p["per_example_delta_nll"])[0, 1])

        # Drop raw per-example arrays from JSON
        lang_c_clean = {k: v for k, v in lang_c.items() if k != "per_example_delta_nll"}
        lang_p_clean = {k: v for k, v in lang_p.items() if k != "per_example_delta_nll"}

        part1_results[label] = {
            "kind": kind,
            "mean_dev_ratio": mean_dev_ratio,
            "selected_seed": best_idx,
            "mean_chat_euc_error": float(np.mean(chat_euc_5)),
            "mean_prose_euc_error": float(np.mean(prose_euc_5)),
            "mean_chat_fisher_error": float(np.mean(chat_fish_5)),
            "mean_prose_fisher_error": float(np.mean(prose_fish_5)),
            "mean_chat_energy_ratio": float(np.mean(chat_en_5)),
            "mean_prose_energy_ratio": float(np.mean(prose_en_5)),
            "pearson_r_metric_vs_nll_chat": corr_c,
            "pearson_r_metric_vs_nll_prose": corr_p,
            "chat": lang_c_clean,
            "prose": lang_p_clean,
            "passes_both_gates": bool(lang_c_clean["passes_gate_001"] and lang_p_clean["passes_gate_001"]),
            "strictly_improves_both_nll": bool(
                lang_c_clean["strictly_improves_nll"] and lang_p_clean["strictly_improves_nll"]
            ),
        }
        c_ci = np.round(lang_c_clean["delta_nll"]["ci95"], 5).tolist()
        p_ci = np.round(lang_p_clean["delta_nll"]["ci95"], 5).tolist()
        print(
            f"  {label:32s} | dev={mean_dev_ratio:.5f} | "
            f"chat ΔNLL={lang_c_clean['delta_nll']['mean']:+.5f} {c_ci} "
            f"ΔKL={lang_c_clean['delta_kl']['mean']:+.5f} | "
            f"prose ΔNLL={lang_p_clean['delta_nll']['mean']:+.5f} {p_ci} "
            f"ΔKL={lang_p_clean['delta_kl']['mean']:+.5f} | gate={part1_results[label]['passes_both_gates']}",
            flush=True,
        )

    # --- PART 2: Full Controlled Architecture Comparison under Fisher-Gram Motion (Section 8) ---
    print("\n=== PART 2: Full Controlled Architecture Comparison (Section 8, 5 seeds each) ===", flush=True)
    controlled_arms = (
        "rank6",
        "static",
        "static_multidepth",
        "split_legacy",
        "split_cal",
        "ordered_cal",
        "split_decoupled",
        "random_inner",
        "random_outer",
        "random_both",
        "mlp_v",
        "mlp_multidepth",
    )
    f_t = torch.from_numpy(fisher_metric.factor.astype(np.float32)).to(train_device)
    a_t = torch.from_numpy(fisher_metric.target_align.astype(np.float32)).to(train_device)
    parent_chat_fish_ex = (
        eval_latent_error(None, test_chat, gamma=gamma_t, factor_t=f_t, align_t=a_t)[0].reshape(-1, target_len).mean(1)
    )
    parent_prose_fish_ex = (
        eval_latent_error(None, test_prose, gamma=gamma_t, factor_t=f_t, align_t=a_t)[0].reshape(-1, target_len).mean(1)
    )
    parent_chat_euc_ex = (
        eval_latent_error(None, test_chat, gamma=gamma_t, factor_t=None, align_t=None)[0]
        .reshape(-1, target_len)
        .mean(1)
    )
    parent_prose_euc_ex = (
        eval_latent_error(None, test_prose, gamma=gamma_t, factor_t=None, align_t=None)[0]
        .reshape(-1, target_len)
        .mean(1)
    )

    part2_arms: dict[str, Any] = {}
    arm_seed_models: dict[str, list[DistillationAdapter]] = {}
    arm_chat_fish_mat: dict[str, np.ndarray] = {}
    arm_prose_fish_mat: dict[str, np.ndarray] = {}

    for arm in controlled_arms:
        models_s = []
        infos = []
        c_mat = np.empty((len(seeds), splits["chat_test"][3].shape[0]), dtype=np.float64)
        p_mat = np.empty((len(seeds), splits["prose_test"][3].shape[0]), dtype=np.float64)
        c_euc_s, p_euc_s, c_en_s, p_en_s = [], [], [], []
        b0_c_s, b1_c_s, b0_p_s, b1_p_s = [], [], [], []

        for si, s in enumerate(seeds):
            m, info = fit_adapter(
                arm,
                s,
                train_ds,
                dev_chat,
                dev_prose,
                gamma=gamma_t,
                metric=fisher_metric,
                delta_weight=0.1,
                trust_region_weight=0.30,
                epochs=args.epochs,
                target_len=target_len,
                device=train_device,
            )
            models_s.append(m)
            infos.append(info)
            cf, cen = eval_latent_error(m, test_chat, gamma=gamma_t, factor_t=f_t, align_t=a_t)
            pf, pen = eval_latent_error(m, test_prose, gamma=gamma_t, factor_t=f_t, align_t=a_t)
            ce, _ = eval_latent_error(m, test_chat, gamma=gamma_t, factor_t=None, align_t=None)
            pe, _ = eval_latent_error(m, test_prose, gamma=gamma_t, factor_t=None, align_t=None)
            c_mat[si] = cf.reshape(-1, target_len).mean(1)
            p_mat[si] = pf.reshape(-1, target_len).mean(1)
            c_euc_s.append(float(ce.mean()))
            p_euc_s.append(float(pe.mean()))
            c_en_s.append(cen)
            p_en_s.append(pen)
            # Table 4 fixed-weight B0 (scalar only) vs B1 (imag only) ablation for structured arms
            if arm not in ("rank6", "mlp_v", "mlp_multidepth"):
                b0c, _ = eval_latent_error(
                    m, test_chat, gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="scalar_only"
                )
                b1c, _ = eval_latent_error(
                    m, test_chat, gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="imag_only"
                )
                b0p, _ = eval_latent_error(
                    m, test_prose, gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="scalar_only"
                )
                b1p, _ = eval_latent_error(
                    m, test_prose, gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="imag_only"
                )
                b0_c_s.append(float(b0c.mean()))
                b1_c_s.append(float(b1c.mean()))
                b0_p_s.append(float(b0p.mean()))
                b1_p_s.append(float(b1p.mean()))

        arm_seed_models[arm] = models_s
        arm_chat_fish_mat[arm] = c_mat
        arm_prose_fish_mat[arm] = p_mat

        best_idx = min(range(len(seeds)), key=lambda i: infos[i]["best_worst_ratio"])
        best_model = models_s[best_idx]
        mean_dev = float(np.mean([i["best_worst_ratio"] for i in infos]))
        lat_us = benchmark_adapter_latency_us(best_model, test_chat)

        with torch.no_grad():
            pred_c, _ = best_model(*test_chat[:5])
            pred_p, _ = best_model(*test_prose[:5])
        pred_c_np = pred_c.cpu().numpy().reshape(splits["chat_test"][3].shape)
        pred_p_np = pred_p.cpu().numpy().reshape(splits["prose_test"][3].shape)
        lang_c = evaluate_language_cohort(
            splits["chat_test"][3],
            pred_c_np,
            splits["chat_test"][4],
            splits["chat_test"][5],
            student_head,
            teacher_head,
            device=device,
        )
        lang_p = evaluate_language_cohort(
            splits["prose_test"][3],
            pred_p_np,
            splits["prose_test"][4],
            splits["prose_test"][5],
            student_head,
            teacher_head,
            device=device,
        )
        lang_c_clean = {k: v for k, v in lang_c.items() if k != "per_example_delta_nll"}
        lang_p_clean = {k: v for k, v in lang_p.items() if k != "per_example_delta_nll"}

        table4: dict[str, float] | None = None
        if b0_c_s:
            e0_c = float(parent_chat_fish_ex.mean())
            e0_p = float(parent_prose_fish_ex.mean())
            e_all_c = float(c_mat.mean())
            e_all_p = float(p_mat.mean())
            table4 = {
                "scalar_only_chat": float(np.mean(b0_c_s)),
                "imag_only_chat": float(np.mean(b1_c_s)),
                "scalar_share_chat_pct": float(100.0 * (e0_c - np.mean(b0_c_s)) / max(e0_c - e_all_c, 1e-12)),
                "imag_share_chat_pct": float(100.0 * (e0_c - np.mean(b1_c_s)) / max(e0_c - e_all_c, 1e-12)),
                "scalar_only_prose": float(np.mean(b0_p_s)),
                "imag_only_prose": float(np.mean(b1_p_s)),
                "scalar_share_prose_pct": float(100.0 * (e0_p - np.mean(b0_p_s)) / max(e0_p - e_all_p, 1e-12)),
                "imag_share_prose_pct": float(100.0 * (e0_p - np.mean(b1_p_s)) / max(e0_p - e_all_p, 1e-12)),
            }

        part2_arms[arm] = {
            "params": infos[0]["params"],
            "flops_per_token": infos[0]["flops_per_token"],
            "cpu_median_us_per_token": lat_us,
            "mean_dev_ratio": mean_dev,
            "selected_seed": best_idx,
            "chat_fisher_error": float(c_mat.mean()),
            "prose_fisher_error": float(p_mat.mean()),
            "chat_fisher_reduction_pct": float(
                100.0 * (parent_chat_fish_ex.mean() - c_mat.mean()) / parent_chat_fish_ex.mean()
            ),
            "prose_fisher_reduction_pct": float(
                100.0 * (parent_prose_fish_ex.mean() - p_mat.mean()) / parent_prose_fish_ex.mean()
            ),
            "chat_euc_error": float(np.mean(c_euc_s)),
            "prose_euc_error": float(np.mean(p_euc_s)),
            "mean_energy_ratio_chat": float(np.mean(c_en_s)),
            "mean_energy_ratio_prose": float(np.mean(p_en_s)),
            "table4_ablation": table4,
            "chat": lang_c_clean,
            "prose": lang_p_clean,
            "passes_both_gates": bool(lang_c_clean["passes_gate_001"] and lang_p_clean["passes_gate_001"]),
            "strictly_improves_both_nll": bool(
                lang_c_clean["strictly_improves_nll"] and lang_p_clean["strictly_improves_nll"]
            ),
        }
        print(
            f"  {arm:18s} | p={infos[0]['params']:5d} | dev={mean_dev:.5f} | "
            f"en={np.mean(c_en_s):.3f} | "
            f"chat ΔNLL={lang_c_clean['delta_nll']['mean']:+.5f} ΔKL={lang_c_clean['delta_kl']['mean']:+.5f} | "
            f"prose ΔNLL={lang_p_clean['delta_nll']['mean']:+.5f} ΔKL={lang_p_clean['delta_kl']['mean']:+.5f} | "
            f"us/tok={lat_us:.2f} | gate={part2_arms[arm]['passes_both_gates']}",
            flush=True,
        )

    # Development selection (parent eligible with score 1.0)
    selected_arm = min(controlled_arms, key=lambda a: part2_arms[a]["mean_dev_ratio"])
    if part2_arms[selected_arm]["mean_dev_ratio"] >= 1.0:
        selected_arm = "parent"
    print(f"\n[Development-selected arm under Fisher-Gram Motion]: {selected_arm}", flush=True)

    # Key prespecified 5-seed paired contrasts (Section 8)
    contrast_pairs = [
        ("ordered_cal", "split_cal"),
        ("split_cal", "split_legacy"),
        ("split_cal", "rank6"),
        ("split_cal", "static"),
        ("split_cal", "static_multidepth"),
        ("split_cal", "random_inner"),
        ("split_cal", "random_outer"),
        ("split_cal", "random_both"),
        ("split_cal", "mlp_multidepth"),
        ("split_decoupled", "rank6"),
        ("split_decoupled", "static"),
        ("split_decoupled", "split_cal"),
        ("selected", "rank6"),
        ("selected", "static"),
    ]
    paired_contrasts: dict[str, Any] = {}
    for a, b in contrast_pairs:
        a_key = selected_arm if a == "selected" else a
        if a_key == "parent" or a_key == b:
            continue
        name = f"{a}_minus_{b}"
        paired_contrasts[name] = {
            "chat_fisher_x1e6": {
                k: (v * 1e6 if isinstance(v, float) else [x * 1e6 for x in v])
                for k, v in paired_bootstrap_ci(arm_chat_fish_mat[a_key] - arm_chat_fish_mat[b], seed=16001).items()
            },
            "prose_fisher_x1e6": {
                k: (v * 1e6 if isinstance(v, float) else [x * 1e6 for x in v])
                for k, v in paired_bootstrap_ci(arm_prose_fish_mat[a_key] - arm_prose_fish_mat[b], seed=16002).items()
            },
        }

    # --- Greedy decoding evaluation on development-selected arm AND split_cal ---
    print("\n=== Evaluating Real Autoregressive Greedy Decoding ===", flush=True)
    teacher_model, _ = load_teacher_and_tokenizer(device=torch.device("cpu"))
    student_model, _ = build_compressed_student(teacher_model, cfg_comp)
    teacher_model.to(device)
    student_model.to(device)

    chat_prompts = [r["tokens"][: r["prompt_len"]] for r in samples["groups"]["chat_test"][: args.greedy_prompts]]
    prose_prompts = [r["tokens"][:target_len] for r in samples["groups"]["prose_test"][: args.greedy_prompts]]

    greedy_results: dict[str, Any] = {}
    eval_greedy_arms = list(dict.fromkeys([selected_arm, "split_cal", "rank6"]))
    for g_arm in eval_greedy_arms:
        if g_arm == "parent":
            continue
        m_sel = arm_seed_models[g_arm][part2_arms[g_arm]["selected_seed"]].to(device)
        gc = evaluate_greedy_decoding(teacher_model, student_model, m_sel, chat_prompts, device=device)
        gp = evaluate_greedy_decoding(teacher_model, student_model, m_sel, prose_prompts, device=device)
        m_sel.to(train_device)
        greedy_results[g_arm] = {"chat": gc, "prose": gp}
        print(
            f"  Greedy [{g_arm:16s}] | chat prefix: {gc['parent_mean_prefix']:.2f} -> {gc['adapter_mean_prefix']:.2f} "
            f"({gc['paired_difference']['mean']:+.2f}) | "
            f"prose prefix: {gp['parent_mean_prefix']:.2f} -> {gp['adapter_mean_prefix']:.2f} "
            f"({gp['paired_difference']['mean']:+.2f})",
            flush=True,
        )
    del teacher_model, student_model
    if device.type == "mps":
        torch.mps.empty_cache()

    # --- Shared-Head Diagnostic (W_S == W_T) to separate cross-head alignment vs anisotropy ---
    print("\n=== Shared-Head Diagnostic (W_S == W_T, 3 seeds) ===", flush=True)
    cfg_shared = CompressionConfig(proj_bits=3, vocab_bits=4, group_size=32, seed=20261215, compress_head=False)
    sh_dir, _ = prepare_captured_dataset(args.cache_dir, compression=cfg_shared, device=device)
    sh_head = np.load(sh_dir / "student_head.npy")
    sh_tr_h10 = np.concatenate((np.load(sh_dir / "chat_fit_h10.npy"), np.load(sh_dir / "prose_fit_h10.npy")), axis=0)
    sh_tr_h20 = np.concatenate((np.load(sh_dir / "chat_fit_h20.npy"), np.load(sh_dir / "prose_fit_h20.npy")), axis=0)
    sh_tr_h30 = np.concatenate((np.load(sh_dir / "chat_fit_h30.npy"), np.load(sh_dir / "prose_fit_h30.npy")), axis=0)
    sh_train = _prepare_operands(sh_tr_h10, sh_tr_h20, sh_tr_h30, train_targ, train_device)
    sh_dev_c = _prepare_operands(
        np.load(sh_dir / "chat_dev_h10.npy"),
        np.load(sh_dir / "chat_dev_h20.npy"),
        np.load(sh_dir / "chat_dev_h30.npy"),
        splits["chat_dev"][4],
        train_device,
    )
    sh_dev_p = _prepare_operands(
        np.load(sh_dir / "prose_dev_h10.npy"),
        np.load(sh_dir / "prose_dev_h20.npy"),
        np.load(sh_dir / "prose_dev_h30.npy"),
        splits["prose_dev"][4],
        train_device,
    )
    sh_test_c = _prepare_operands(
        np.load(sh_dir / "chat_test_h10.npy"),
        np.load(sh_dir / "chat_test_h20.npy"),
        np.load(sh_dir / "chat_test_h30.npy"),
        splits["chat_test"][4],
        train_device,
    )
    sh_test_p = _prepare_operands(
        np.load(sh_dir / "prose_test_h10.npy"),
        np.load(sh_dir / "prose_test_h20.npy"),
        np.load(sh_dir / "prose_test_h30.npy"),
        splits["prose_test"][4],
        train_device,
    )
    sh_base_c = np.load(sh_dir / "chat_test_base.npy")
    sh_base_p = np.load(sh_dir / "prose_test_base.npy")
    sh_fisher = compute_training_fisher_metric(train_targ, sh_head, teacher_head, device=device, ridge=1e-5)

    shared_head_diag: dict[str, Any] = {}
    for sh_label, sh_kind, sh_met, sh_tr in [
        ("shared_head_legacy_euclidean", "split_legacy", None, 0.0),
        ("shared_head_fisher_tr030_split_cal", "split_cal", sh_fisher, 0.30),
        ("shared_head_fisher_tr030_rank6", "rank6", sh_fisher, 0.30),
    ]:
        ms, infos = [], []
        for s in range(3):
            m, info = fit_adapter(
                sh_kind,
                s,
                sh_train,
                sh_dev_c,
                sh_dev_p,
                gamma=gamma_t,
                metric=sh_met,
                delta_weight=0.1,
                trust_region_weight=sh_tr,
                epochs=args.epochs,
                target_len=target_len,
                device=train_device,
            )
            ms.append(m)
            infos.append(info)
        best_i = min(range(3), key=lambda i: infos[i]["best_worst_ratio"])
        with torch.no_grad():
            pc, _ = ms[best_i](*sh_test_c[:5])
            pp, _ = ms[best_i](*sh_test_p[:5])
        lc = evaluate_language_cohort(
            sh_base_c,
            pc.cpu().numpy().reshape(sh_base_c.shape),
            splits["chat_test"][4],
            splits["chat_test"][5],
            sh_head,
            teacher_head,
            device=device,
        )
        lp = evaluate_language_cohort(
            sh_base_p,
            pp.cpu().numpy().reshape(sh_base_p.shape),
            splits["prose_test"][4],
            splits["prose_test"][5],
            sh_head,
            teacher_head,
            device=device,
        )
        shared_head_diag[sh_label] = {
            "chat": {k: v for k, v in lc.items() if k != "per_example_delta_nll"},
            "prose": {k: v for k, v in lp.items() if k != "per_example_delta_nll"},
        }
        print(
            f"  {sh_label:32s} | chat ΔNLL={lc['delta_nll']['mean']:+.5f} ΔKL={lc['delta_kl']['mean']:+.5f} | "
            f"prose ΔNLL={lp['delta_nll']['mean']:+.5f} ΔKL={lp['delta_kl']['mean']:+.5f}",
            flush=True,
        )

    # --- Sed10-Regime 4-bit Mild Compression Check (proj_bits=4, vocab_bits=4, 3 seeds) ---
    print("\n=== Sed10-Regime 4-bit Compression Check (proj_bits=4, vocab_bits=4, 3 seeds) ===", flush=True)
    cfg_4b = CompressionConfig(proj_bits=4, vocab_bits=4, group_size=32, seed=20261215, compress_head=True)
    b4_dir, b4_meta = prepare_captured_dataset(args.cache_dir, compression=cfg_4b, device=device)
    b4_head = np.load(b4_dir / "student_head.npy")
    b4_tr_h10 = np.concatenate((np.load(b4_dir / "chat_fit_h10.npy"), np.load(b4_dir / "prose_fit_h10.npy")), axis=0)
    b4_tr_h20 = np.concatenate((np.load(b4_dir / "chat_fit_h20.npy"), np.load(b4_dir / "prose_fit_h20.npy")), axis=0)
    b4_tr_h30 = np.concatenate((np.load(b4_dir / "chat_fit_h30.npy"), np.load(b4_dir / "prose_fit_h30.npy")), axis=0)
    b4_train = _prepare_operands(b4_tr_h10, b4_tr_h20, b4_tr_h30, train_targ, train_device)
    b4_dev_c = _prepare_operands(
        np.load(b4_dir / "chat_dev_h10.npy"),
        np.load(b4_dir / "chat_dev_h20.npy"),
        np.load(b4_dir / "chat_dev_h30.npy"),
        splits["chat_dev"][4],
        train_device,
    )
    b4_dev_p = _prepare_operands(
        np.load(b4_dir / "prose_dev_h10.npy"),
        np.load(b4_dir / "prose_dev_h20.npy"),
        np.load(b4_dir / "prose_dev_h30.npy"),
        splits["prose_dev"][4],
        train_device,
    )
    b4_test_c = _prepare_operands(
        np.load(b4_dir / "chat_test_h10.npy"),
        np.load(b4_dir / "chat_test_h20.npy"),
        np.load(b4_dir / "chat_test_h30.npy"),
        splits["chat_test"][4],
        train_device,
    )
    b4_test_p = _prepare_operands(
        np.load(b4_dir / "prose_test_h10.npy"),
        np.load(b4_dir / "prose_test_h20.npy"),
        np.load(b4_dir / "prose_test_h30.npy"),
        splits["prose_test"][4],
        train_device,
    )
    b4_base_c = np.load(b4_dir / "chat_test_base.npy")
    b4_base_p = np.load(b4_dir / "prose_test_base.npy")
    b4_fisher = compute_training_fisher_metric(train_targ, b4_head, teacher_head, device=device, ridge=1e-5)

    sed10_4bit_diag: dict[str, Any] = {"student_meta": b4_meta["student_meta"], "arms": {}}
    for b4_label, b4_kind, b4_met, b4_tr in [
        ("4bit_legacy_static_euclidean", "static_legacy", None, 0.0),
        ("4bit_legacy_split_euclidean", "split_legacy", None, 0.0),
        ("4bit_fisher_tr030_split_cal", "split_cal", b4_fisher, 0.30),
        ("4bit_fisher_tr030_rank6", "rank6", b4_fisher, 0.30),
    ]:
        ms, infos = [], []
        for s in range(3):
            m, info = fit_adapter(
                b4_kind,
                s,
                b4_train,
                b4_dev_c,
                b4_dev_p,
                gamma=gamma_t,
                metric=b4_met,
                delta_weight=0.1,
                trust_region_weight=b4_tr,
                epochs=args.epochs,
                target_len=target_len,
                device=train_device,
            )
            ms.append(m)
            infos.append(info)
        best_i = min(range(3), key=lambda i: infos[i]["best_worst_ratio"])
        with torch.no_grad():
            pc, _ = ms[best_i](*b4_test_c[:5])
            pp, _ = ms[best_i](*b4_test_p[:5])
        lc = evaluate_language_cohort(
            b4_base_c,
            pc.cpu().numpy().reshape(b4_base_c.shape),
            splits["chat_test"][4],
            splits["chat_test"][5],
            b4_head,
            teacher_head,
            device=device,
        )
        lp = evaluate_language_cohort(
            b4_base_p,
            pp.cpu().numpy().reshape(b4_base_p.shape),
            splits["prose_test"][4],
            splits["prose_test"][5],
            b4_head,
            teacher_head,
            device=device,
        )
        sed10_4bit_diag["arms"][b4_label] = {
            "mean_dev_ratio": float(np.mean([i["best_worst_ratio"] for i in infos])),
            "chat": {k: v for k, v in lc.items() if k != "per_example_delta_nll"},
            "prose": {k: v for k, v in lp.items() if k != "per_example_delta_nll"},
            "passes_both_gates": bool(lc["passes_gate_001"] and lp["passes_gate_001"]),
            "strictly_improves_both_nll": bool(lc["strictly_improves_nll"] and lp["strictly_improves_nll"]),
        }
        print(
            f"  {b4_label:32s} | parent_nll=({lc['parent_nll']:.3f},{lp['parent_nll']:.3f}) | "
            f"chat ΔNLL={lc['delta_nll']['mean']:+.5f} ΔKL={lc['delta_kl']['mean']:+.5f} | "
            f"prose ΔNLL={lp['delta_nll']['mean']:+.5f} ΔKL={lp['delta_kl']['mean']:+.5f} | "
            f"gate={sed10_4bit_diag['arms'][b4_label]['passes_both_gates']}",
            flush=True,
        )

    # --- PART 3: Zero-Torch Arrow Operator End-to-End Parameter Update Check ---
    print("\n=== PART 3: Zero-Torch Arrow/NumPy Parameter Training Verification ===", flush=True)
    zero_torch_res = run_zero_torch_arrow_verification(
        splits["prose_fit"][0],
        splits["prose_fit"][1],
        splits["prose_fit"][2],
        splits["prose_fit"][4],
        splits["prose_test"][0],
        splits["prose_test"][1],
        splits["prose_test"][2],
        splits["prose_test"][4],
        splits["prose_test"][5],
        gamma_np,
        student_head,
        teacher_head,
        fisher_metric,
        device=device,
    )
    print(
        f"  Zero-torch 20 steps: loss {zero_torch_res['loss_before']:.5f} -> {zero_torch_res['loss_after']:.5f} "
        f"(||Δc||={zero_torch_res['parameter_delta_l2']:.4f}), "
        f"32-seq heldout ΔNLL={zero_torch_res['heldout_32seq_delta_nll']['mean']:+.5f}, "
        f"ΔKL={zero_torch_res['heldout_32seq_delta_kl']['mean']:+.5f}, "
        f"Eq.8 trust-region max range={zero_torch_res['eq8_trust_region_max_range']:.5f}",
        flush=True,
    )

    # --- PART 4: Controlled Synthetic Algebraic Composition Benchmark ---
    print("\n=== PART 4: Controlled Synthetic Algebraic Composition Benchmark (5 seeds) ===", flush=True)
    synth_res = run_synthetic_algebraic_benchmark(device=train_device, seeds=seeds)
    for gt_name, block in synth_res.items():
        print(f"  Ground truth: {gt_name} (parent err={block['parent_error']:.6f})", flush=True)
        for arm, stats in block["arms"].items():
            print(
                f"    {arm:18s}: err={stats['mean_test_error']:.6f} ± {stats['std_test_error']:.6f} "
                f"({stats['reduction_pct']:+6.2f}%) en={stats['mean_energy_ratio']:.3f}",
                flush=True,
            )

    # Save complete audited JSON
    elapsed = time.perf_counter() - t_start
    payload = {
        "study": "Sedenion Latent Distillation v2 (Feedback Applied)",
        "device": str(device),
        "elapsed_seconds": elapsed,
        "seeds": len(seeds),
        "epochs": args.epochs,
        "capture_meta": cap_meta,
        "parent_baseline": {
            "chat_fisher_error": float(parent_chat_fish_ex.mean()),
            "prose_fisher_error": float(parent_prose_fish_ex.mean()),
            "chat_euc_error": float(parent_chat_euc_ex.mean()),
            "prose_euc_error": float(parent_prose_euc_ex.mean()),
        },
        "part1_objective_ablation": part1_results,
        "part2_controlled_comparison": {
            "selected_arm": selected_arm,
            "arms": part2_arms,
            "paired_contrasts": paired_contrasts,
        },
        "greedy_decoding": greedy_results,
        "shared_head_diagnostic": shared_head_diag,
        "sed10_regime_4bit_diagnostic": sed10_4bit_diag,
        "part3_zero_torch_arrow_training": zero_torch_res,
        "part4_synthetic_algebraic_benchmark": synth_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE in {elapsed:.1f}s] Saved complete results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
