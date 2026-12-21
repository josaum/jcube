#!/usr/bin/env python3
"""Refresh embedded audited data in docs/research/hyp015-platonic-jepa-visual.html.

Reads docs/benchmarks/hyp015-platonic-jepa-gpu-to-rust.json and updates the JSON
payload between /* __HYP015_DATA_START__ */ and /* __HYP015_DATA_END__ */ markers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def extract_payload(bench: dict[str, Any]) -> dict[str, Any]:
    """Extract verified JSON payload directly from the audited receipt."""
    p2 = bench["phase2_multiseed_200ep_flickr30k_zca"]["backbone_384"]
    arms_order = ["good_view_notrim", "good_view", "bad_view", "next_token"]
    multiseed = {arm: {"per_seed": p2[arm]["per_seed"], "mean_sd": p2[arm]["mean_sd"]} for arm in arms_order}

    tb_sizes = bench["track_b_scaling_sweep_complete"]["sizes"]
    deep_ckpts = bench["deep_audit_l2_procrustes_and_theorem3"]["checkpoints"]
    scaling: dict[str, list[dict[str, Any]]] = {
        "good_view": [],
        "bad_view": [],
        "next_token": [],
    }
    for n_str in ("2825", "7500", "15000"):
        n_int = int(n_str)
        for arm in ("good_view", "bad_view", "next_token"):
            bb = tb_sizes[n_str][arm]["test"]["backbone_384"]
            l2 = bb["val1k_l2"]
            scaling[arm].append(
                {
                    "n": n_int,
                    "m10nn": bb["mutual_10nn"],
                    "val1k_l2_r1": l2["r1"],
                    "foscttm": l2["foscttm"],
                    "cosine": l2["mean_cosine"],
                }
            )

    ckpt_map = {
        "good_view": "good_view_s42",
        "bad_view": "bad_view_s42",
        "next_token": "next_token_s42",
    }
    for arm, ck in ckpt_map.items():
        if ck in deep_ckpts:
            bb = deep_ckpts[ck].get("backbone_384", deep_ckpts[ck])
            v1 = bb["val1k_l2"]
            scaling[arm].append(
                {
                    "n": 29000,
                    "m10nn": bb["mutual_10nn_l2"],
                    "val1k_l2_r1": v1["r1"],
                    "foscttm": v1["foscttm"],
                    "cosine": v1["mean_cosine"],
                }
            )

    pub = bench["publication_controls_lm_lexical_gw_sweep"]
    rev = bench["reviewer_controls_rho32_convnext_coco_ood"]["arms"]
    d01 = bench["priority3_regularized_dropout01_ep80_ep200_audit"]

    def _pack_ctrl(label: str, group: str, data_tag: str, rec: dict[str, Any]) -> dict[str, Any]:
        fd = rec["flickr_dinov2"]
        cx = rec["flickr_convnext_cnn"]
        co = rec["coco_ood_zero_shot"]
        return {
            "label": label,
            "group": group,
            "data": data_tag,
            "m10nn": fd["m10NN"],
            "cka": fd["CKA"],
            "val1k_r1": fd["val1k_l2"]["r1"],
            "cal30k_r1": fd["cal30k_l2"]["r1"],
            "cal30k_fos": fd["cal30k_l2"]["foscttm"],
            "rho32": fd["theorem3_k32"]["rho"],
            "convnext_r1": cx["val1k_l2"]["r1"],
            "coco5k_q_r1": co["ortho_Q_5k"]["r1"],
            "coco5k_q_fos": co["ortho_Q_5k"]["foscttm"],
            "coco5k_a_r1": co["linear_A_5k"]["r1"],
            "coco1k_q_r1": co["ortho_Q_1k"]["r1"],
        }

    def _pack_d01(label: str, group: str, data_tag: str, rec: dict[str, Any]) -> dict[str, Any]:
        co = rec["coco_ood"]
        return {
            "label": label,
            "group": group,
            "data": data_tag,
            "m10nn": rec["m10NN"],
            "cka": rec["CKA"],
            "val1k_r1": rec["val1k"]["r1"],
            "cal30k_r1": rec["cal30k"]["r1"],
            "cal30k_fos": rec["cal30k"]["foscttm"],
            "rho32": rec["thm3"]["rho"],
            "convnext_r1": rec["convnext_r1"],
            "coco5k_q_r1": co["ortho_Q_5k"]["r1"],
            "coco5k_q_fos": co["ortho_Q_5k"]["foscttm"],
            "coco5k_a_r1": co["linear_A_5k"]["r1"],
            "coco1k_q_r1": co["ortho_Q_1k"]["r1"],
        }

    controls_rows = [
        _pack_d01(
            "Pure-Rust B3 (notrim, drop=0.1)",
            "rust",
            "2.5M tok · 31 MB CPU",
            d01["drop01_ep200"]["rust_B3"],
        ),
        _pack_d01(
            "GPU notrim (drop=0.1, ep80)",
            "jepa",
            "2.5M tok · 33M GPU",
            d01["drop01_ep80"]["gpu_teacher"],
        ),
        _pack_ctrl(
            "Pure-Rust B3 (notrim, s42)",
            "rust",
            "2.5M tok · 31 MB CPU",
            rev["good_view_notrim_s42"]["rust_B3_unibi_1lgelu"],
        ),
        _pack_ctrl(
            "GPU notrim (s42, ep200)",
            "jepa",
            "2.5M tok · 33M GPU",
            rev["good_view_notrim_s42"]["gpu_teacher"],
        ),
        _pack_ctrl(
            "BERT-base (mean pool)",
            "lm",
            "3.3B tok · 110M frozen",
            pub["control1_pretrained_lms"]["bert_base_mean"],
        ),
        _pack_ctrl(
            "BERT-base (CLS pool)",
            "lm",
            "3.3B tok · 110M frozen",
            pub["control1_pretrained_lms"]["bert_base_cls"],
        ),
        _pack_ctrl(
            "GPT-2 (mean pool)",
            "lm",
            "~8B tok · 124M frozen",
            pub["control1_pretrained_lms"]["gpt2_mean"],
        ),
        _pack_ctrl(
            "GPT-2 (last token)",
            "lm",
            "~8B tok · 124M frozen",
            pub["control1_pretrained_lms"]["gpt2_last"],
        ),
        _pack_ctrl(
            "TF-IDF + SVD(384) unigram",
            "lexical",
            "29k cap · 0 JEPA",
            pub["control2_lexical_tfidf_svd"]["tfidf_unigram_svd384"],
        ),
        _pack_ctrl(
            "TF-IDF + SVD(384) uni+bi",
            "lexical",
            "29k cap · 0 JEPA",
            pub["control2_lexical_tfidf_svd"]["tfidf_unibi_svd384"],
        ),
        _pack_ctrl(
            "GPU bad_view (s42)",
            "bad",
            "2.5M tok · 33M GPU",
            rev["bad_view_s42"]["gpu_teacher"],
        ),
        _pack_ctrl(
            "GPU next_token (s42)",
            "bad",
            "2.5M tok · 33M GPU",
            rev["next_token_s42"]["gpu_teacher"],
        ),
    ]

    gw_raw = pub["control3_pair_free_gw_sweep"]
    gw_sweep: dict[str, list[dict[str, Any]]] = {}
    for stem, dims in gw_raw.items():
        pts = []
        for d_val in (8, 16, 32, 64):
            blk = dims[f"dim_{d_val}"]
            orc = blk["paired_subspace_oracle"]
            best = min(blk["pair_free_gw_sweep"], key=lambda r: r["foscttm"])
            pts.append(
                {
                    "dim": d_val,
                    "oracle_fos": orc["foscttm"],
                    "oracle_r1": orc["r1"],
                    "oracle_cos": orc["mean_cosine"],
                    "gw_fos": best["foscttm"],
                    "gw_r1": best["r1"],
                    "gw_lm": best["landmarks"],
                    "gw_eps": best["gw_eps"],
                }
            )
        gw_sweep[stem] = pts

    coco_cks = bench.get("coco113k_deep_audit", {}).get("arms", {})
    coco_runs = bench.get("coco113k_scaleup_80ep_drop01", {}).get("arms", {})
    train_bb = {}
    for arm, seeds in coco_runs.items():
        bb = seeds.get("42", {})
        train_bb[arm] = {
            "val5k_r1": bb.get("val_r1"),
            "cal118k_r1": bb.get("cal_r1"),
            "m10nn": bb.get("mutual_10nn"),
            "cka": bb.get("unbiased_linear_cka"),
            "fos": bb.get("cal_foscttm"),
            "rho32": bb.get("theorem3_rho_k32"),
            "pf_fos": bb.get("pair_free_gw_foscttm"),
        }

    coco_model_names = {
        "gpu_teacher": "GPU Teacher (33M)",
        "rust_B1_static_tok": "Pure-Rust B1",
        "rust_B3_unibi_1lgelu": "Pure-Rust B3",
    }
    coco_rows = []
    for arm, models in coco_cks.items():
        for mname, r in models.items():
            c = r["coco_dinov2"]
            f = r["flickr30k_ood_zero_shot"]
            iso = c.get("isometry_5k", {})
            coco_rows.append(
                {
                    "arm": arm,
                    "model": coco_model_names.get(mname, mname),
                    "m10nn_5k": c["m10NN_5k"],
                    "m10nn_1k": c["m10NN_1k"],
                    "cka_1k": c["CKA_1k"],
                    "calq_5k": c["cal118k_l2_5k"]["r1"],
                    "calq_1k": c["cal118k_l2_1k"]["r1"],
                    "fos_5k": c["cal118k_l2_5k"]["foscttm"],
                    "iso": iso.get("isometry_ratio_r1"),
                    "rho32": c["theorem3_k32"]["rho"],
                    "ood_q_r1": f["ortho_Q_5k"]["r1"],
                    "ood_q_fos": f["ortho_Q_5k"]["foscttm"],
                    "ood_a_r1": f["linear_A_5k"]["r1"],
                }
            )

    gb10 = bench.get("gb10_varlen_fp8_benchmark", {})
    bf16 = gb10.get("varlen_bf16", {})
    fp8 = gb10.get("varlen_fp8_eager_per_tensor", {})
    gb10_rows = [
        {"label": "Padded SDPA (baseline)", **gb10.get("padded_sdpa", {}), "speedup": 1.0},
        {"label": "Varlen bf16 (Triton)", **bf16, "speedup": bf16.get("speedup_vs_padded")},
        {"label": "Varlen FP8 (eager per-tensor)", **fp8, "speedup": fp8.get("speedup_vs_padded")},
    ]

    lean_theorems = [
        (
            "injective_rendering_world_reduction",
            "World Reduction",
            "Injective g lifts world optimizer h to f with f(g(z))=h(z) and equal L_inv",
        ),
        (
            "jepa_invariance_loss_orthogonal",
            "Invariance",
            "L_inv(pi, Q h) = L_inv(pi, h) for all Q^T Q = I_k",
        ),
        (
            "platonic_single_rotation_alignment",
            "Theorem 1",
            "f_A = Q_A h*, f_B = Q_B h* => f_B = (Q_B Q_A^T) f_A with Q in O(k)",
        ),
        (
            "jepa_spectral_decomposition",
            "Spectral JEPA",
            "L_inv(pi, h) = 2k - 2 sum pi(z,z') <h(z), h(z')>",
        ),
        (
            "orthogonal_preserves_isotropic_cov",
            "SIGReg",
            "Q in O(k) preserves isotropic covariance Sigma = I_k",
        ),
        (
            "unit_procrustes_error_eq",
            "Procrustes",
            "||a - Q b||^2 = 2(1 - <a, Q b>) on unit sphere S^(k-1)",
        ),
        (
            "noise_matched_sigma_identity",
            "Section 5.1",
            "sigma = sqrt(c^-2 - 1) => (1 + sigma^2)^(-1/2) = c",
        ),
        (
            "noise_matched_tikhonov_equivalence",
            "Section 5.1",
            "Isotropic noise tau^2 I_d equals Ridge penalty tau^2 ||w||^2",
        ),
        (
            "nuisance_pythagorean_energy",
            "Theorem 3",
            "E||f_bar + r||^2 = E||f_bar||^2 + E||r||^2 when f_bar perp r",
        ),
        (
            "cross_modal_irreducible_error_bound",
            "Theorem 3",
            "Exact lower bound E||f_A - Q f_B||^2 >= 2k(1 - rho)",
        ),
        (
            "gw_objective_orthogonal_invariant",
            "Section 5.2",
            "Pair-free GW objective is invariant to independent Q_A, Q_B in O(d)",
        ),
        (
            "distillation_improves_scene_fraction",
            "Capacity Inv.",
            "0 <= beta < alpha => rho' > rho and 2k(1-rho') < 2k(1-rho)",
        ),
        (
            "streaming_multiview_cross_gram_identity",
            "Rust O(D^2)",
            "sum_{a!=b} V_a^T V_b = (sum V_a)^T(sum V_a) - sum V_a^T V_a",
        ),
        (
            "epps_pulley_angle_addition_recurrence",
            "Triton/Rust",
            "4-FMA register recurrence equals (cos k*theta, sin k*theta) for all k",
        ),
        (
            "subspace_truncation_energy_monotone",
            "Control #3",
            "d1 <= d2 => sum_{i<d1} v_i^2 <= sum_{i<d2} v_i^2 <= ||v||^2",
        ),
        (
            "gw_antipodal_reflection_blindness",
            "GW Barrier",
            "GW(-X,Y,T) = GW(X,Y,T) while ||-x-y||^2 - ||x-y||^2 = 4<x,y> > 0",
        ),
        (
            "platonic_transitive_rotation_bound",
            "Transitivity",
            "Q_AC = Q_AB Q_BC in O(k) obeys E||f_A - Q_AC f_C||^2 <= 2 E_AB + 2 E_BC",
        ),
        (
            "anisotropic_orthogonal_error_lower_bound",
            "Affine Illusion",
            "diag(sigma^-1) gets 0 error while every Q in O(k) suffers >= sum(sigma_i - 1)^2",
        ),
        (
            "sigreg_gw_paradox_sign_flip_group",
            "SIGReg-GW Paradox",
            "All 2^d sign flips S preserve N(0,I_d) and GW(S X,Y,T) yet cancel cosine to 0",
        ),
        (
            "single_anchor_breaks_all_sign_flips",
            "Anchor Law",
            "Any anchor a_{r0} != 0 strictly separates I from every sign flip with s_{r0} = -1",
        ),
        (
            "capacity_inversion_iff",
            "Exact iff",
            "rho' > rho <-> beta < alpha for 0 < rho < 1 (necessary and sufficient)",
        ),
    ]

    return {
        "updated": bench.get("date_updated", bench.get("date")),
        "multiseed": multiseed,
        "scaling": scaling,
        "controls": controls_rows,
        "gw_sweep": gw_sweep,
        "lean_theorems": lean_theorems,
        "coco_train": train_bb,
        "coco": coco_rows,
        "gb10": gb10_rows,
        "gb10_parity": gb10.get("parity_bf16_vs_sdpa", {}),
    }


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    bench_path = repo / "docs" / "benchmarks" / "hyp015-platonic-jepa-gpu-to-rust.json"
    out_path = repo / "docs" / "research" / "hyp015-platonic-jepa-visual.html"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    payload = extract_payload(bench)
    html = out_path.read_text(encoding="utf-8")
    replacement = (
        "/* __HYP015_DATA_START__ */\n"
        f"const DATA = {json.dumps(payload, separators=(',', ':'))};\n"
        "/* __HYP015_DATA_END__ */"
    )
    updated, n = re.subn(
        r"/\* __HYP015_DATA_START__ \*/.*?/\* __HYP015_DATA_END__ \*/",
        lambda _: replacement,
        html,
        flags=re.DOTALL,
    )
    if n != 1:
        raise RuntimeError(f"Expected 1 data marker block in {out_path}, found {n}")
    out_path.write_text(updated, encoding="utf-8")
    print(f"Updated {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
