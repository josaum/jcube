"""Follow-up study closing the two open scientific questions from Sedenion Distillation v2:

1. **Part A — 3-Bit Fisher Trust-Region Sweep (lambda_tr in {0.30, 0.75, 1.50, 3.00, 6.00}, 5 seeds):**
   Tests whether stronger Eq. (8) Fisher trust-region damping closes the logit-range overshoot
   observed at lambda_tr=0.30 (12.1-13.1 nats vs split_legacy's implicit 10.7 nats) and lets
   calibrated adapters (split_cal, ordered_cal, static, rank6, mlp_v) match or beat split_legacy
   on held-out 3-bit language under full 5-seed x example Owen-Eckles paired bootstrap CIs.

2. **Part B — Full 12-Arm 5-Seed 4-Bit (Sed10-Regime) Controlled Comparison (proj_bits=4, vocab_bits=4):**
   Replaces the exploratory 3-seed 4-bit check with the full prespecified 12-arm 5-seed protocol
   (including static, static_multidepth, random_inner, random_outer, random_both, mlp_v,
   mlp_multidepth, split_decoupled, Table 4 B0/B1 ablations, full 5-seed x example Owen-Eckles
   language & latent paired cross-arm contrasts, greedy decoding, and a 4-bit lambda_tr check).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.sedenion_distill.data import prepare_captured_dataset
from experiments.sedenion_distill.models import DistillationAdapter
from experiments.sedenion_distill.run_study import (
    DEFAULT_CACHE,
    REPO_ROOT,
    _prepare_operands,
    compute_training_fisher_metric,
    eval_latent_error,
    evaluate_greedy_decoding,
    fit_adapter,
    paired_bootstrap_ci,
)
from experiments.sedenion_distill.student import (
    CompressionConfig,
    build_compressed_student,
    load_teacher_and_tokenizer,
)

DEFAULT_OUT = REPO_ROOT / "docs" / "benchmarks" / "sedenion-distill-v2-followup.json"

CONTROLLED_ARMS = (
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

SWEEP_ARMS = ("rank6", "static", "split_legacy", "split_cal", "ordered_cal", "mlp_v")


class CachedCohortScorer:
    """Precomputes teacher & parent distributions once per cohort so 5-seed scoring is 3x faster."""

    def __init__(
        self,
        parent_states: np.ndarray,
        teacher_states: np.ndarray,
        tokens_2d: np.ndarray,
        student_head: np.ndarray,
        teacher_head: np.ndarray,
        *,
        device: torch.device,
        batch_size: int = 256,
    ) -> None:
        self.n_seq, self.t_len, self.dim = parent_states.shape
        self.total = self.n_seq * self.t_len
        self.device = device
        self.batch_size = batch_size
        self.w_s = torch.from_numpy(student_head).to(device=device, dtype=torch.float32)
        self.gold = tokens_2d.reshape(-1).astype(np.int64)
        self.parent_flat = parent_states.reshape(-1, self.dim).astype(np.float32)

        w_t = torch.from_numpy(teacher_head).to(device=device, dtype=torch.float32)
        t_flat = teacher_states.reshape(-1, self.dim).astype(np.float32)

        self.teacher_nll = np.empty(self.total, dtype=np.float64)
        self.parent_nll = np.empty(self.total, dtype=np.float64)
        self.parent_kl = np.empty(self.total, dtype=np.float64)
        self.parent_agree = np.empty(self.total, dtype=np.float64)
        self.parent_hit = np.empty(self.total, dtype=np.float64)
        self.top2_margin = np.empty(self.total, dtype=np.float64)
        self.t_top = np.empty(self.total, dtype=np.int64)
        self.p_top = np.empty(self.total, dtype=np.int64)
        # Keep teacher distributions & parent logits on CPU float16/float32 only per-batch?
        # Even cleaner: store compact teacher_entropy (-sum p_t log p_t) + p_t in float16 on CPU
        # Wait: 9216 * 49152 * 2 bytes = 905 MB (fine on Apple Silicon unified RAM, or recompute log_t in fp32?
        # Better: cache exact teacher cross-entropy helper by keeping teacher_states on CPU and running
        # p_t / logits_p only for teacher_entropy + p_t in chunks, OR store float16 p_t? No, keep EXACT float32!)
        self.teacher_states_flat = t_flat
        self.w_t = w_t

        with torch.inference_mode():
            for start in range(0, self.total, batch_size):
                end = min(start + batch_size, self.total)
                sl = slice(start, end)
                ut = torch.from_numpy(self.parent_flat[sl]).to(device=device, dtype=torch.float32)
                tt = torch.from_numpy(t_flat[sl]).to(device=device, dtype=torch.float32)
                gb = torch.from_numpy(self.gold[sl]).to(device=device, dtype=torch.long)
                idx = torch.arange(end - start, device=device)

                log_t = torch.log_softmax(tt @ w_t.T, dim=-1)
                p_t = log_t.exp()
                t_top_b = log_t.argmax(dim=-1)

                logits_p = ut @ self.w_s.T
                log_p = torch.log_softmax(logits_p, dim=-1)
                p_top_b = logits_p.argmax(dim=-1)
                top2 = torch.topk(logits_p, k=2, dim=-1).values

                self.teacher_nll[sl] = (-log_t[idx, gb]).cpu().double().numpy()
                self.parent_nll[sl] = (-log_p[idx, gb]).cpu().double().numpy()
                self.parent_kl[sl] = (p_t * (log_t - log_p)).sum(dim=-1).cpu().double().numpy()
                self.parent_agree[sl] = (p_top_b == t_top_b).cpu().double().numpy() * 100.0
                self.parent_hit[sl] = (p_top_b == gb).cpu().double().numpy() * 100.0
                self.top2_margin[sl] = (top2[:, 0] - top2[:, 1]).cpu().double().numpy()
                self.t_top[sl] = t_top_b.cpu().numpy()
                self.p_top[sl] = p_top_b.cpu().numpy()

        # Precompute per-example parent baselines
        self.parent_nll_ex = self.parent_nll.reshape(self.n_seq, self.t_len).mean(axis=1)
        self.parent_kl_ex = self.parent_kl.reshape(self.n_seq, self.t_len).mean(axis=1)
        self.parent_agree_ex = self.parent_agree.reshape(self.n_seq, self.t_len).mean(axis=1)
        self.parent_hit_ex = self.parent_hit.reshape(self.n_seq, self.t_len).mean(axis=1)
        self.teacher_nll_mean = float(self.teacher_nll.mean())
        self.parent_nll_mean = float(self.parent_nll_ex.mean())
        self.parent_kl_mean = float(self.parent_kl_ex.mean())
        self.parent_agree_mean = float(self.parent_agree_ex.mean())

    @torch.inference_mode()
    def score_models_batch(self, adapted_list: list[np.ndarray]) -> list[dict[str, Any]]:
        """Score a list of (n_seq, t_len, dim) adapted arrays sharing a single teacher/parent pass."""
        n_models = len(adapted_list)
        flats = [arr.reshape(-1, self.dim).astype(np.float32) for arr in adapted_list]
        out_nll = [np.empty(self.total, dtype=np.float64) for _ in range(n_models)]
        out_kl = [np.empty(self.total, dtype=np.float64) for _ in range(n_models)]
        out_agree = [np.empty(self.total, dtype=np.float64) for _ in range(n_models)]
        out_hit = [np.empty(self.total, dtype=np.float64) for _ in range(n_models)]
        out_range = [np.empty(self.total, dtype=np.float64) for _ in range(n_models)]
        out_pres = [np.empty(self.total, dtype=np.float64) for _ in range(n_models)]

        for start in range(0, self.total, self.batch_size):
            end = min(start + self.batch_size, self.total)
            sl = slice(start, end)
            ut = torch.from_numpy(self.parent_flat[sl]).to(device=self.device, dtype=torch.float32)
            tt = torch.from_numpy(self.teacher_states_flat[sl]).to(device=self.device, dtype=torch.float32)
            gb = torch.from_numpy(self.gold[sl]).to(device=self.device, dtype=torch.long)
            idx = torch.arange(end - start, device=self.device)

            # Compute teacher log_t, p_t, and parent logits_p ONCE for all models in this batch!
            log_t = torch.log_softmax(tt @ self.w_t.T, dim=-1)
            p_t = log_t.exp()
            t_top_b = log_t.argmax(dim=-1)
            logits_p = ut @ self.w_s.T
            p_top_b = logits_p.argmax(dim=-1)

            for mi in range(n_models):
                at = torch.from_numpy(flats[mi][sl]).to(device=self.device, dtype=torch.float32)
                logits_a = at @ self.w_s.T
                log_a = torch.log_softmax(logits_a, dim=-1)
                a_top_b = logits_a.argmax(dim=-1)
                shift = logits_a - logits_p
                lrange = shift.max(dim=-1).values - shift.min(dim=-1).values

                out_nll[mi][sl] = (-log_a[idx, gb]).cpu().double().numpy()
                out_kl[mi][sl] = (p_t * (log_t - log_a)).sum(dim=-1).cpu().double().numpy()
                out_agree[mi][sl] = (a_top_b == t_top_b).cpu().double().numpy() * 100.0
                out_hit[mi][sl] = (a_top_b == gb).cpu().double().numpy() * 100.0
                out_range[mi][sl] = lrange.cpu().double().numpy()
                out_pres[mi][sl] = (a_top_b == p_top_b).cpu().double().numpy()

        results: list[dict[str, Any]] = []
        for mi in range(n_models):
            nll_ex = out_nll[mi].reshape(self.n_seq, self.t_len).mean(axis=1)
            kl_ex = out_kl[mi].reshape(self.n_seq, self.t_len).mean(axis=1)
            agr_ex = out_agree[mi].reshape(self.n_seq, self.t_len).mean(axis=1)
            hit_ex = out_hit[mi].reshape(self.n_seq, self.t_len).mean(axis=1)
            results.append(
                {
                    "delta_nll_ex": nll_ex - self.parent_nll_ex,
                    "delta_kl_ex": kl_ex - self.parent_kl_ex,
                    "delta_agree_ex": agr_ex - self.parent_agree_ex,
                    "delta_hit_ex": hit_ex - self.parent_hit_ex,
                    "adapter_nll": float(nll_ex.mean()),
                    "adapter_kl": float(kl_ex.mean()),
                    "adapter_agree_pp": float(agr_ex.mean()),
                    "eq8_mean_logit_range": float(out_range[mi].mean()),
                    "eq8_p95_logit_range": float(np.percentile(out_range[mi], 95)),
                    "eq8_bound_holds_all": bool(np.all(np.abs(out_nll[mi] - self.parent_nll) <= out_range[mi] + 1e-5)),
                    "eq9_preserved_frac": float(out_pres[mi].mean()),
                    "eq9_sufficient_frac": float(np.mean(out_range[mi] < self.top2_margin)),
                }
            )
        return results


def summarize_multiseed_language(
    scorer: CachedCohortScorer,
    seed_results: list[dict[str, Any]],
    selected_idx: int,
    *,
    seed_base: int,
) -> dict[str, Any]:
    """Build both full 5-seed Owen-Eckles CIs and selected-seed diagnostics."""
    dnll_mat = np.stack([r["delta_nll_ex"] for r in seed_results], axis=0)
    dkl_mat = np.stack([r["delta_kl_ex"] for r in seed_results], axis=0)
    dagr_mat = np.stack([r["delta_agree_ex"] for r in seed_results], axis=0)
    dhit_mat = np.stack([r["delta_hit_ex"] for r in seed_results], axis=0)

    nll_5s = paired_bootstrap_ci(dnll_mat, seed=seed_base + 1)
    kl_5s = paired_bootstrap_ci(dkl_mat, seed=seed_base + 2)
    agr_5s = paired_bootstrap_ci(dagr_mat, seed=seed_base + 3)
    hit_5s = paired_bootstrap_ci(dhit_mat, seed=seed_base + 4)

    sel = seed_results[selected_idx]
    nll_sel = paired_bootstrap_ci(sel["delta_nll_ex"], seed=seed_base + 11)
    kl_sel = paired_bootstrap_ci(sel["delta_kl_ex"], seed=seed_base + 12)
    agr_sel = paired_bootstrap_ci(sel["delta_agree_ex"], seed=seed_base + 13)
    hit_sel = paired_bootstrap_ci(sel["delta_hit_ex"], seed=seed_base + 14)

    return {
        "teacher_nll": scorer.teacher_nll_mean,
        "parent_nll": scorer.parent_nll_mean,
        "parent_kl": scorer.parent_kl_mean,
        "parent_agree_pp": scorer.parent_agree_mean,
        "multiseed_5s": {
            "delta_nll": nll_5s,
            "delta_kl": kl_5s,
            "delta_agree_pp": agr_5s,
            "delta_hit_pp": hit_5s,
            "eq8_mean_logit_range": float(np.mean([r["eq8_mean_logit_range"] for r in seed_results])),
            "eq8_p95_logit_range": float(np.mean([r["eq8_p95_logit_range"] for r in seed_results])),
            "eq8_bound_holds_all": bool(all(r["eq8_bound_holds_all"] for r in seed_results)),
            "eq9_preserved_frac": float(np.mean([r["eq9_preserved_frac"] for r in seed_results])),
            "eq9_sufficient_frac": float(np.mean([r["eq9_sufficient_frac"] for r in seed_results])),
            "passes_gate_001": bool(nll_5s["ci95"][1] < 0.001),
            "strictly_improves_nll": bool(nll_5s["ci95"][1] < 0.0),
        },
        "selected_seed": {
            "seed_index": selected_idx,
            "adapter_nll": sel["adapter_nll"],
            "adapter_kl": sel["adapter_kl"],
            "adapter_agree_pp": sel["adapter_agree_pp"],
            "delta_nll": nll_sel,
            "delta_kl": kl_sel,
            "delta_agree_pp": agr_sel,
            "delta_hit_pp": hit_sel,
            "eq8_mean_logit_range": sel["eq8_mean_logit_range"],
            "eq9_sufficient_frac": sel["eq9_sufficient_frac"],
            "passes_gate_001": bool(nll_sel["ci95"][1] < 0.001),
        },
        "_dnll_mat": dnll_mat,
        "_dkl_mat": dkl_mat,
        "_dagr_mat": dagr_mat,
        "_dhit_mat": dhit_mat,
    }


def strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def load_regime_bundle(
    cache_dir: Path,
    cfg: CompressionConfig,
    *,
    llm_device: torch.device,
    train_device: torch.device,
) -> dict[str, Any]:
    run_dir, cap_meta = prepare_captured_dataset(cache_dir, compression=cfg, device=llm_device)
    teacher_dir = Path(cap_meta["teacher_dir"])
    samples = json.loads((cache_dir / "samples_v2.json").read_text())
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
    train_h10 = np.concatenate((splits["chat_fit"][0], splits["prose_fit"][0]), axis=0)
    train_h20 = np.concatenate((splits["chat_fit"][1], splits["prose_fit"][1]), axis=0)
    train_h30 = np.concatenate((splits["chat_fit"][2], splits["prose_fit"][2]), axis=0)
    train_targ = np.concatenate((splits["chat_fit"][4], splits["prose_fit"][4]), axis=0)

    train_ds = _prepare_operands(train_h10, train_h20, train_h30, train_targ, train_device)
    dev_chat = _prepare_operands(*splits["chat_dev"][:3], splits["chat_dev"][4], train_device)
    dev_prose = _prepare_operands(*splits["prose_dev"][:3], splits["prose_dev"][4], train_device)
    test_chat = _prepare_operands(*splits["chat_test"][:3], splits["chat_test"][4], train_device)
    test_prose = _prepare_operands(*splits["prose_test"][:3], splits["prose_test"][4], train_device)

    fisher_metric = compute_training_fisher_metric(
        train_targ, student_head, teacher_head, device=llm_device, ridge=1e-5
    )
    f_t = torch.from_numpy(fisher_metric.factor.astype(np.float32)).to(train_device)
    a_t = torch.from_numpy(fisher_metric.target_align.astype(np.float32)).to(train_device)

    parent_chat_fish_ex = (
        eval_latent_error(None, test_chat, gamma=gamma_t, factor_t=f_t, align_t=a_t)[0].reshape(-1, target_len).mean(1)
    )
    parent_prose_fish_ex = (
        eval_latent_error(None, test_prose, gamma=gamma_t, factor_t=f_t, align_t=a_t)[0].reshape(-1, target_len).mean(1)
    )

    chat_scorer = CachedCohortScorer(
        splits["chat_test"][3],
        splits["chat_test"][4],
        splits["chat_test"][5],
        student_head,
        teacher_head,
        device=llm_device,
    )
    prose_scorer = CachedCohortScorer(
        splits["prose_test"][3],
        splits["prose_test"][4],
        splits["prose_test"][5],
        student_head,
        teacher_head,
        device=llm_device,
    )

    return {
        "cap_meta": cap_meta,
        "samples": samples,
        "target_len": target_len,
        "gamma_t": gamma_t,
        "splits": splits,
        "train_ds": train_ds,
        "dev_chat": dev_chat,
        "dev_prose": dev_prose,
        "test_chat": test_chat,
        "test_prose": test_prose,
        "fisher_metric": fisher_metric,
        "f_t": f_t,
        "a_t": a_t,
        "parent_chat_fish_ex": parent_chat_fish_ex,
        "parent_prose_fish_ex": parent_prose_fish_ex,
        "chat_scorer": chat_scorer,
        "prose_scorer": prose_scorer,
    }


def evaluate_arms_multiseed(
    bundle: dict[str, Any],
    arms: tuple[str, ...],
    *,
    trust_region_weight: float,
    seeds: tuple[int, ...],
    epochs: int,
    train_device: torch.device,
    compute_table4: bool = False,
    seed_offset: int = 20000,
) -> tuple[dict[str, Any], dict[str, list[DistillationAdapter]], dict[str, dict[str, np.ndarray]]]:
    """Train all arms x seeds under Fisher-Gram + Motion + trust_region_weight, score all seeds jointly."""
    target_len = bundle["target_len"]
    gamma_t = bundle["gamma_t"]
    f_t = bundle["f_t"]
    a_t = bundle["a_t"]
    chat_shape = bundle["splits"]["chat_test"][3].shape
    prose_shape = bundle["splits"]["prose_test"][3].shape
    parent_c_f = float(bundle["parent_chat_fish_ex"].mean())
    parent_p_f = float(bundle["parent_prose_fish_ex"].mean())

    arm_models: dict[str, list[DistillationAdapter]] = {}
    arm_infos: dict[str, list[dict[str, Any]]] = {}
    arm_preds_c: dict[str, list[np.ndarray]] = {}
    arm_preds_p: dict[str, list[np.ndarray]] = {}
    arm_mats: dict[str, dict[str, np.ndarray]] = {}
    arm_extra: dict[str, dict[str, Any]] = {}

    for arm in arms:
        models_s: list[DistillationAdapter] = []
        infos: list[dict[str, Any]] = []
        c_fish_mat = np.empty((len(seeds), chat_shape[0]), dtype=np.float64)
        p_fish_mat = np.empty((len(seeds), prose_shape[0]), dtype=np.float64)
        c_en_s, p_en_s = [], []
        b0_c_s, b1_c_s, b0_p_s, b1_p_s = [], [], [], []
        preds_c: list[np.ndarray] = []
        preds_p: list[np.ndarray] = []

        for si, s in enumerate(seeds):
            m, info = fit_adapter(
                arm,
                s,
                bundle["train_ds"],
                bundle["dev_chat"],
                bundle["dev_prose"],
                gamma=gamma_t,
                metric=bundle["fisher_metric"],
                delta_weight=0.1,
                trust_region_weight=trust_region_weight,
                epochs=epochs,
                target_len=target_len,
                device=train_device,
            )
            models_s.append(m)
            infos.append(info)
            cf, cen = eval_latent_error(m, bundle["test_chat"], gamma=gamma_t, factor_t=f_t, align_t=a_t)
            pf, pen = eval_latent_error(m, bundle["test_prose"], gamma=gamma_t, factor_t=f_t, align_t=a_t)
            c_fish_mat[si] = cf.reshape(-1, target_len).mean(1)
            p_fish_mat[si] = pf.reshape(-1, target_len).mean(1)
            c_en_s.append(cen)
            p_en_s.append(pen)
            if compute_table4 and arm not in ("rank6", "mlp_v", "mlp_multidepth"):
                b0c, _ = eval_latent_error(
                    m, bundle["test_chat"], gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="scalar_only"
                )
                b1c, _ = eval_latent_error(
                    m, bundle["test_chat"], gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="imag_only"
                )
                b0p, _ = eval_latent_error(
                    m, bundle["test_prose"], gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="scalar_only"
                )
                b1p, _ = eval_latent_error(
                    m, bundle["test_prose"], gamma=gamma_t, factor_t=f_t, align_t=a_t, component_mode="imag_only"
                )
                b0_c_s.append(float(b0c.mean()))
                b1_c_s.append(float(b1c.mean()))
                b0_p_s.append(float(b0p.mean()))
                b1_p_s.append(float(b1p.mean()))

            with torch.no_grad():
                pc, _ = m(*bundle["test_chat"][:5])
                pp, _ = m(*bundle["test_prose"][:5])
            preds_c.append(pc.cpu().numpy().reshape(chat_shape))
            preds_p.append(pp.cpu().numpy().reshape(prose_shape))

        arm_models[arm] = models_s
        arm_infos[arm] = infos
        arm_preds_c[arm] = preds_c
        arm_preds_p[arm] = preds_p
        arm_mats[arm] = {"chat_fish": c_fish_mat, "prose_fish": p_fish_mat}

        table4: dict[str, float] | None = None
        if b0_c_s:
            e_all_c = float(c_fish_mat.mean())
            e_all_p = float(p_fish_mat.mean())
            table4 = {
                "scalar_share_chat_pct": float(
                    100.0 * (parent_c_f - np.mean(b0_c_s)) / max(parent_c_f - e_all_c, 1e-12)
                ),
                "imag_share_chat_pct": float(100.0 * (parent_c_f - np.mean(b1_c_s)) / max(parent_c_f - e_all_c, 1e-12)),
                "scalar_share_prose_pct": float(
                    100.0 * (parent_p_f - np.mean(b0_p_s)) / max(parent_p_f - e_all_p, 1e-12)
                ),
                "imag_share_prose_pct": float(
                    100.0 * (parent_p_f - np.mean(b1_p_s)) / max(parent_p_f - e_all_p, 1e-12)
                ),
            }
        arm_extra[arm] = {
            "mean_energy_ratio_chat": float(np.mean(c_en_s)),
            "mean_energy_ratio_prose": float(np.mean(p_en_s)),
            "table4_ablation": table4,
        }

    # Score ALL (arm x seed) predictions in shared batched teacher/parent passes on MPS!
    flat_c: list[np.ndarray] = []
    flat_p: list[np.ndarray] = []
    for arm in arms:
        flat_c.extend(arm_preds_c[arm])
        flat_p.extend(arm_preds_p[arm])

    # Score in chunks of 15 models to keep peak MPS/CPU buffers modest
    scored_c: list[dict[str, Any]] = []
    scored_p: list[dict[str, Any]] = []
    chunk = 15
    for start in range(0, len(flat_c), chunk):
        scored_c.extend(bundle["chat_scorer"].score_models_batch(flat_c[start : start + chunk]))
        scored_p.extend(bundle["prose_scorer"].score_models_batch(flat_p[start : start + chunk]))

    n_s = len(seeds)
    out_arms: dict[str, Any] = {}
    for ai, arm in enumerate(arms):
        infos = arm_infos[arm]
        best_idx = min(range(n_s), key=lambda i: infos[i]["best_worst_ratio"])
        mean_dev = float(np.mean([i["best_worst_ratio"] for i in infos]))
        lang_c = summarize_multiseed_language(
            bundle["chat_scorer"],
            scored_c[ai * n_s : (ai + 1) * n_s],
            best_idx,
            seed_base=seed_offset + ai * 50,
        )
        lang_p = summarize_multiseed_language(
            bundle["prose_scorer"],
            scored_p[ai * n_s : (ai + 1) * n_s],
            best_idx,
            seed_base=seed_offset + ai * 50 + 25,
        )
        arm_mats[arm]["chat_dnll"] = lang_c["_dnll_mat"]
        arm_mats[arm]["prose_dnll"] = lang_p["_dnll_mat"]
        arm_mats[arm]["chat_dkl"] = lang_c["_dkl_mat"]
        arm_mats[arm]["prose_dkl"] = lang_p["_dkl_mat"]
        arm_mats[arm]["chat_dagr"] = lang_c["_dagr_mat"]
        arm_mats[arm]["prose_dagr"] = lang_p["_dagr_mat"]
        arm_mats[arm]["chat_dhit"] = lang_c["_dhit_mat"]
        arm_mats[arm]["prose_dhit"] = lang_p["_dhit_mat"]

        c_clean = strip_private(lang_c)
        p_clean = strip_private(lang_p)
        out_arms[arm] = {
            "params": infos[0]["params"],
            "flops_per_token": infos[0]["flops_per_token"],
            "mean_dev_ratio": mean_dev,
            "selected_seed": best_idx,
            "chat_fisher_error": float(arm_mats[arm]["chat_fish"].mean()),
            "prose_fisher_error": float(arm_mats[arm]["prose_fish"].mean()),
            "chat_fisher_reduction_pct": float(100.0 * (parent_c_f - arm_mats[arm]["chat_fish"].mean()) / parent_c_f),
            "prose_fisher_reduction_pct": float(100.0 * (parent_p_f - arm_mats[arm]["prose_fish"].mean()) / parent_p_f),
            **arm_extra[arm],
            "chat": c_clean,
            "prose": p_clean,
            "passes_both_gates_5s": bool(
                c_clean["multiseed_5s"]["passes_gate_001"] and p_clean["multiseed_5s"]["passes_gate_001"]
            ),
            "strictly_improves_both_nll_5s": bool(
                c_clean["multiseed_5s"]["strictly_improves_nll"] and p_clean["multiseed_5s"]["strictly_improves_nll"]
            ),
        }
        c5 = c_clean["multiseed_5s"]
        p5 = p_clean["multiseed_5s"]
        en_c = arm_extra[arm]["mean_energy_ratio_chat"]
        g5 = out_arms[arm]["passes_both_gates_5s"]
        print(
            f"  [tr={trust_region_weight:4.2f}] {arm:17s} | dev={mean_dev:.5f} | en={en_c:.3f} | "
            f"5s-chat ΔNLL={c5['delta_nll']['mean']:+.5f} ΔAgr={c5['delta_agree_pp']['mean']:+.2f}pp "
            f"rng={c5['eq8_mean_logit_range']:5.2f} | "
            f"5s-prose ΔNLL={p5['delta_nll']['mean']:+.5f} ΔAgr={p5['delta_agree_pp']['mean']:+.2f}pp | gate5s={g5}",
            flush=True,
        )

    return out_arms, arm_models, arm_mats


def compute_paired_contrasts(
    arm_mats: dict[str, dict[str, np.ndarray]],
    pairs: list[tuple[str, str]],
    *,
    selected_arm: str,
    seed_base: int = 30000,
) -> dict[str, Any]:
    contrasts: dict[str, Any] = {}
    for pi, (a, b) in enumerate(pairs):
        a_key = selected_arm if a == "selected" else a
        if a_key not in arm_mats or b not in arm_mats or a_key == b:
            continue
        name = f"{a}_minus_{b}"
        sb = seed_base + pi * 20
        contrasts[name] = {
            "chat_fisher_x1e6": {
                k: (v * 1e6 if isinstance(v, float) else [x * 1e6 for x in v])
                for k, v in paired_bootstrap_ci(
                    arm_mats[a_key]["chat_fish"] - arm_mats[b]["chat_fish"], seed=sb + 1
                ).items()
            },
            "prose_fisher_x1e6": {
                k: (v * 1e6 if isinstance(v, float) else [x * 1e6 for x in v])
                for k, v in paired_bootstrap_ci(
                    arm_mats[a_key]["prose_fish"] - arm_mats[b]["prose_fish"], seed=sb + 2
                ).items()
            },
            "chat_delta_nll_5s": paired_bootstrap_ci(
                arm_mats[a_key]["chat_dnll"] - arm_mats[b]["chat_dnll"], seed=sb + 3
            ),
            "prose_delta_nll_5s": paired_bootstrap_ci(
                arm_mats[a_key]["prose_dnll"] - arm_mats[b]["prose_dnll"], seed=sb + 4
            ),
            "chat_delta_kl_5s": paired_bootstrap_ci(arm_mats[a_key]["chat_dkl"] - arm_mats[b]["chat_dkl"], seed=sb + 5),
            "prose_delta_kl_5s": paired_bootstrap_ci(
                arm_mats[a_key]["prose_dkl"] - arm_mats[b]["prose_dkl"], seed=sb + 6
            ),
            "chat_delta_agree_pp_5s": paired_bootstrap_ci(
                arm_mats[a_key]["chat_dagr"] - arm_mats[b]["chat_dagr"], seed=sb + 7
            ),
            "prose_delta_agree_pp_5s": paired_bootstrap_ci(
                arm_mats[a_key]["prose_dagr"] - arm_mats[b]["prose_dagr"], seed=sb + 8
            ),
            "chat_delta_hit_pp_5s": paired_bootstrap_ci(
                arm_mats[a_key]["chat_dhit"] - arm_mats[b]["chat_dhit"], seed=sb + 9
            ),
            "prose_delta_hit_pp_5s": paired_bootstrap_ci(
                arm_mats[a_key]["prose_dhit"] - arm_mats[b]["prose_dhit"], seed=sb + 10
            ),
        }
    return contrasts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--greedy-prompts", type=int, default=16)
    args = parser.parse_args()

    llm_device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    train_device = torch.device("cpu")
    seeds = tuple(range(args.seeds))
    t0 = time.perf_counter()
    print(
        f"[SedenionDistill v2 Follow-up] llm_device={llm_device}, train_device={train_device}, "
        f"seeds={args.seeds}, epochs={args.epochs}",
        flush=True,
    )

    # =========================================================================
    # PART A: 3-Bit Fisher Trust-Region Sweep (lambda_tr in {0.30, 0.75, 1.50, 3.00, 6.00})
    # =========================================================================
    print("\n=== PART A: 3-Bit Trust-Region Sweep (5 seeds, full 5-seed Owen-Eckles CIs) ===", flush=True)
    cfg_3b = CompressionConfig(proj_bits=3, vocab_bits=4, group_size=32, seed=20261215, compress_head=True)
    b3 = load_regime_bundle(args.cache_dir, cfg_3b, llm_device=llm_device, train_device=train_device)
    sweep_lambdas = (0.30, 0.75, 1.50, 3.00, 6.00)
    sweep_contrast_pairs = [
        ("split_cal", "split_legacy"),
        ("split_cal", "rank6"),
        ("split_cal", "static"),
        ("split_cal", "mlp_v"),
        ("rank6", "split_legacy"),
        ("mlp_v", "split_legacy"),
        ("ordered_cal", "split_cal"),
    ]
    part_a: dict[str, Any] = {
        "compression_meta": b3["cap_meta"]["student_meta"],
        "parent_baseline": {
            "chat_fisher_error": float(b3["parent_chat_fish_ex"].mean()),
            "prose_fisher_error": float(b3["parent_prose_fish_ex"].mean()),
            "chat_nll": b3["chat_scorer"].parent_nll_mean,
            "prose_nll": b3["prose_scorer"].parent_nll_mean,
        },
        "lambdas": {},
    }
    for li, lam in enumerate(sweep_lambdas):
        print(f"\n--- 3-Bit Sweep: lambda_tr = {lam:.2f} ---", flush=True)
        arms_res, _, arm_mats = evaluate_arms_multiseed(
            b3,
            SWEEP_ARMS,
            trust_region_weight=lam,
            seeds=seeds,
            epochs=args.epochs,
            train_device=train_device,
            compute_table4=False,
            seed_offset=20000 + li * 1000,
        )
        selected = min(SWEEP_ARMS, key=lambda a: arms_res[a]["mean_dev_ratio"])
        contrasts = compute_paired_contrasts(
            arm_mats, sweep_contrast_pairs, selected_arm=selected, seed_base=30000 + li * 500
        )
        part_a["lambdas"][f"{lam:.2f}"] = {
            "trust_region_weight": lam,
            "selected_arm": selected,
            "arms": arms_res,
            "paired_contrasts": contrasts,
        }

    # Free 3-bit tensors before 4-bit run
    del b3
    if llm_device.type == "mps":
        torch.mps.empty_cache()

    # =========================================================================
    # PART B: Full 12-Arm 5-Seed 4-Bit (Sed10-Regime) Controlled Comparison
    # =========================================================================
    print("\n=== PART B: Full 12-Arm 5-Seed 4-Bit Controlled Comparison (lambda_tr=0.30) ===", flush=True)
    cfg_4b = CompressionConfig(proj_bits=4, vocab_bits=4, group_size=32, seed=20261215, compress_head=True)
    b4 = load_regime_bundle(args.cache_dir, cfg_4b, llm_device=llm_device, train_device=train_device)

    arms_4b, models_4b, mats_4b = evaluate_arms_multiseed(
        b4,
        CONTROLLED_ARMS,
        trust_region_weight=0.30,
        seeds=seeds,
        epochs=args.epochs,
        train_device=train_device,
        compute_table4=True,
        seed_offset=40000,
    )
    selected_4b = min(CONTROLLED_ARMS, key=lambda a: arms_4b[a]["mean_dev_ratio"])
    if arms_4b[selected_4b]["mean_dev_ratio"] >= 1.0:
        selected_4b = "parent"
    print(f"\n[4-Bit Development-selected arm (lambda_tr=0.30)]: {selected_4b}", flush=True)

    pairs_4b = [
        ("ordered_cal", "split_cal"),
        ("split_cal", "split_legacy"),
        ("split_cal", "rank6"),
        ("split_cal", "static"),
        ("split_cal", "static_multidepth"),
        ("split_cal", "random_inner"),
        ("split_cal", "random_outer"),
        ("split_cal", "random_both"),
        ("split_cal", "mlp_v"),
        ("split_cal", "mlp_multidepth"),
        ("split_decoupled", "rank6"),
        ("split_decoupled", "static"),
        ("split_decoupled", "split_cal"),
        ("selected", "rank6"),
        ("selected", "static"),
        ("selected", "split_cal"),
        ("selected", "random_inner"),
    ]
    contrasts_4b = compute_paired_contrasts(mats_4b, pairs_4b, selected_arm=selected_4b, seed_base=50000)

    # Also check 4-bit trust-region sensitivity (lambda_tr=1.00) on key arms
    print("\n=== PART B2: 4-Bit Stronger Trust-Region Check (lambda_tr=1.00, 5 seeds) ===", flush=True)
    key_4b_arms = ("rank6", "static", "split_legacy", "split_cal", "random_inner", "mlp_v")
    arms_4b_tr1, _, mats_4b_tr1 = evaluate_arms_multiseed(
        b4,
        key_4b_arms,
        trust_region_weight=1.00,
        seeds=seeds,
        epochs=args.epochs,
        train_device=train_device,
        compute_table4=False,
        seed_offset=60000,
    )
    sel_4b_tr1 = min(key_4b_arms, key=lambda a: arms_4b_tr1[a]["mean_dev_ratio"])
    contrasts_4b_tr1 = compute_paired_contrasts(
        mats_4b_tr1,
        [
            ("split_cal", "rank6"),
            ("split_cal", "static"),
            ("split_cal", "random_inner"),
            ("split_cal", "mlp_v"),
            ("split_cal", "split_legacy"),
        ],
        selected_arm=sel_4b_tr1,
        seed_base=65000,
    )

    # 4-Bit Autoregressive Greedy Decoding Evaluation (16 chat + 16 prose prompts, 32 tokens)
    print("\n=== PART B3: 4-Bit Real Autoregressive Greedy Decoding ===", flush=True)
    teacher_model, _ = load_teacher_and_tokenizer(device=torch.device("cpu"))
    student_model_4b, _ = build_compressed_student(teacher_model, cfg_4b)
    teacher_model.to(llm_device)
    student_model_4b.to(llm_device)

    target_len = b4["target_len"]
    chat_prompts = [r["tokens"][: r["prompt_len"]] for r in b4["samples"]["groups"]["chat_test"][: args.greedy_prompts]]
    prose_prompts = [r["tokens"][:target_len] for r in b4["samples"]["groups"]["prose_test"][: args.greedy_prompts]]

    greedy_4b: dict[str, Any] = {}
    greedy_arms = list(dict.fromkeys([selected_4b, "split_cal", "rank6", "static", "random_inner"]))
    for g_arm in greedy_arms:
        if g_arm == "parent" or g_arm not in models_4b:
            continue
        m_sel = models_4b[g_arm][arms_4b[g_arm]["selected_seed"]].to(llm_device)
        gc = evaluate_greedy_decoding(teacher_model, student_model_4b, m_sel, chat_prompts, device=llm_device)
        gp = evaluate_greedy_decoding(teacher_model, student_model_4b, m_sel, prose_prompts, device=llm_device)
        m_sel.to(train_device)
        greedy_4b[g_arm] = {"chat": gc, "prose": gp}
        print(
            f"  4-bit Greedy [{g_arm:14s}] | chat: {gc['parent_mean_prefix']:.2f} -> {gc['adapter_mean_prefix']:.2f} "
            f"({gc['paired_difference']['mean']:+.2f}) | "
            f"prose: {gp['parent_mean_prefix']:.2f} -> {gp['adapter_mean_prefix']:.2f} "
            f"({gp['paired_difference']['mean']:+.2f})",
            flush=True,
        )
    del teacher_model, student_model_4b
    if llm_device.type == "mps":
        torch.mps.empty_cache()

    elapsed = time.perf_counter() - t0
    payload = {
        "study": "Sedenion Latent Distillation v2 Follow-up (3-bit TR Sweep + Full 12-Arm 5-Seed 4-bit Controls)",
        "device": str(llm_device),
        "elapsed_seconds": elapsed,
        "seeds": len(seeds),
        "epochs": args.epochs,
        "part_a_3bit_trust_region_sweep": part_a,
        "part_b_4bit_full_12arm_controls": {
            "compression_meta": b4["cap_meta"]["student_meta"],
            "parent_baseline": {
                "chat_fisher_error": float(b4["parent_chat_fish_ex"].mean()),
                "prose_fisher_error": float(b4["parent_prose_fish_ex"].mean()),
                "chat_nll": b4["chat_scorer"].parent_nll_mean,
                "prose_nll": b4["prose_scorer"].parent_nll_mean,
                "teacher_chat_nll": b4["chat_scorer"].teacher_nll_mean,
                "teacher_prose_nll": b4["prose_scorer"].teacher_nll_mean,
            },
            "selected_arm": selected_4b,
            "arms": arms_4b,
            "paired_contrasts": contrasts_4b,
            "greedy_decoding": greedy_4b,
        },
        "part_b2_4bit_tr100_check": {
            "trust_region_weight": 1.00,
            "selected_arm": sel_4b_tr1,
            "arms": arms_4b_tr1,
            "paired_contrasts": contrasts_4b_tr1,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE in {elapsed:.1f}s] Saved complete follow-up results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
