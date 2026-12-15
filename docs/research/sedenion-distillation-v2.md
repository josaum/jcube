# Sedenion Latent Distillation v2 — Applying the Working-Paper Feedback

**Summary:** Applying the mathematical, calibration, and control feedback from *What Do Sedenion Products Add to Latent Distillation?* (`Sedenion-Latent-Distillation.pdf`, Preprint v1, 13 December 2026) fixes the latent-to-language transfer failure on compressed `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f`) using **zero reference token labels** and **zero per-step vocabulary projections** during training, while cleanly resolving both the Proposition 2 feature-scale confound and Proposition 1 scalar-bypass starvation.

- **Audited raw results:** [`docs/benchmarks/sedenion-distill-v2.json`](../benchmarks/sedenion-distill-v2.json) & [`docs/benchmarks/sedenion-distill-v2-followup.json`](../benchmarks/sedenion-distill-v2-followup.json)
- **Zero-torch core API:** [`event_jepa_cube/latent_distillation.py`](../../event_jepa_cube/latent_distillation.py), [`event_jepa_cube/native_distill.py`](../../event_jepa_cube/native_distill.py), [`event_jepa_cube/temporal_loss.py`](../../event_jepa_cube/temporal_loss.py)
- **Pure-Rust C-ABI & `rlib` kernels (`ABI v1` preserved):** [`rust/src/latent_distill.rs`](../../rust/src/latent_distill.rs)
- **Lean 4 formal proofs (`0 sorry`, `v4.36.0`):** [`lean/TailFlow/LatentDistillation.lean`](../../lean/TailFlow/LatentDistillation.lean)
- **Self-contained reproduction harness:** [`experiments/sedenion_distill/`](../../experiments/sedenion_distill/)

---

## 1. Point-by-Point Mapping of Paper Feedback → Applied Fixes

| Paper Critique / Failure Mode | Root Cause Diagnosed | Applied Fix (Code + Proof) |
| :--- | :--- | :--- |
| **Latent MSE failed language gate (`Sed15`: 191/192 chats lower state error, 99/192 worse NLL, KL strictly worsened; Sec. 1, 7, 8 Eq. 8–9)** | Unweighted Euclidean state MSE ignores vocabulary-head anisotropy ($\max_j b_j - \min_j b_j$) and cross-head mismatch ($W_S \neq W_T$ under compressed tied vocab), and unconstrained residuals overshoot logit ranges. | **Theorem 5 (`VocabularyMetric`):** Precompute $d \times d$ centered Gram or unlabeled Expected-Teacher-Fisher factor $R_F$ and cross-head alignment $t^* = (G_F + \lambda I)^{-1} C_{F,ST} t$ once from frozen heads & training states (zero token labels, $O(d^2)$ training step). **Eq. (8) Fisher Trust-Region Penalty** ($\lambda_{\text{tr}} = 0.30$) + **Theorem 6** `apply_margin_trust_region`. |
| **Proposition 2 scale confound (Sec. 3, 6 Fig. 3: `split` energy `0.298–0.326×` vs `ordered` `1.352–1.409×`)** | Global 32D key normalization leaves each 16D split branch with $(16/32)^2 = 1/4$ isotropic energy; non-associative $\mathcal{A}_4/\mathcal{A}_5$ products also drift/amplify during training (`en → 1.9–3.9×`). | Per-16D-block unit key normalization (exact isotropic factor `1.0`) + **dynamic per-token/unit energy matching** $m_{\text{cal}} = m \sqrt{(\|z\|_2^2 + \epsilon)/(\|m\|_2^2 + \epsilon)}$, locking `pre_gain_energy_ratio == 1.000` identically at every step and preventing zero-divisor collapse or amplification. |
| **Proposition 1 scalar-bypass starvation (Sec. 3, 6 Table 4: scalar $B_0$ carried `80.8%–82.3%`, $B_1$ hurt prose)** | Initializing `gains = 0` (`scale = 0.10`) while keeping scalar $z_{i,0}$ ungated at `1.0` gave coordinates `1:31` identically zero step-0 gradient into encoder $A_i$ and frame $Q$. | Nonzero balanced gain initialization (`gains[:, 0] = 1.0`, `gains[:, 1:] = 0.25`) with small decoder init (`0.012`), passing immediate gradient through all 32 coordinates while starting near identity. |
| **Incomplete controls (Sec. 8: outer table unrandomized, no refitted `rank6`, mismatched MLP inputs & schedule, missing latency/FLOPs)** | Only inner signs were randomized; Table 4 ablated static weights without refitting rank-6; static read depth 30 only; MLP had different LR schedule and did not read $(x, y, v)$. | Full 12-arm controlled comparison: refitted `rank6`, `static`, `static_multidepth`, `split_legacy`, `split_cal`, `ordered_cal`, `split_decoupled`, `random_inner`, `random_outer`, `random_both`, `mlp_v`, and `mlp_multidepth` with matched parameter budgets (`6.9k–7.6k`), unified cosine decay (`0.1×` floor from per-family peaks `0.03` structured / `0.02` `rank6` / `0.004` MLP), FLOPs/token, and single-thread batch-512 amortized CPU median $\mu\text{s/token}$. |
| **Arrow temporal loss mismatch & no parameter update (Appendix A; `SESSION_LOG.md:64`)** | `temporal_difference_loss` used unweighted global MSE and only stepped directly on predictions (no parameter update); `TemporalDifferenceReg` canceled shared `current`. | Added pure-PyArrow `normalize_by_target=True` (exact Eq. 4) to `temporal_difference_loss`, backwards-compatible `TemporalDifferenceReg(consecutive=True)`, and pure zero-`torch` `CalibratedLatentAdapter.step_arrow_temporal_loss` with finite-difference-verified analytical backprop. |
| **Formal-verification gap (Appendix A: only 2 tiny standalone Lean 4.22 lemmas)** | Paper Propositions 1–2 and Equations (8)–(9) were proved only on paper. | Mechanized 6 theorem families (`15` `#print axioms`-checked theorems, `0 sorry`, standard axioms only, zero-axiom `greedy_prefix_preserved`) in [`lean/TailFlow/LatentDistillation.lean`](../../lean/TailFlow/LatentDistillation.lean), including orthogonal-basis left-multiplication second-moment sums for Proposition 2 (`isotropic_left_mul_second_moment`, `isotropic_two_step_block_ratio`, `split16_branch_second_moment`), general `static_scalar_rms_cancel`, Theorem 5, and Theorem 6, verified via `cd lean && lake build` (`v4.36.0`). |

---

## 2. Part 1 — Progressive Objective & Calibration Ablation (SmolLM2-135M-Instruct, 3-bit / 4-bit Student)

Frozen teacher: `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f`, 30 layers, $d = 576$, $V = 49,152$).
Frozen compressed student: all 210 decoder linear projections quantized with deterministic signed 16-channel rotated 3-bit group-32 quantization (`mean_proj_rel_error = 0.202`) + 4-bit rotated tied vocabulary (`vocab_rel_error = 0.094`, $W_S \neq W_T$).
Splits: UltraChat `train_sft` (`192` fit / `48` dev) vs `test_sft` (`192` test, `9,216` positions, SHA-256 hash-disjoint) and official WikiText-2 `train` (`192` fit) / `validation` (`48` dev) / `test` (`96` test, `4,608` positions, heading-disjoint across all splits). Baseline parent NLL: `3.7736` chat (`teacher = 1.6595`), `5.5412` prose (`teacher = 3.3261`). Dev ratios are 5-seed means under each arm's training metric; held-out language columns evaluate the single development-selected checkpoint per arm (paired per-example 95% bootstrap CIs, omitting cross-seed variance).

| Ablation Arm (5 seeds, 8 epochs, zero labels) | Dev Ratio ↓ | Chat $\Delta\text{NLL}$ [95% CI] ↓ | Chat $\Delta\text{KL}$ ↓ | Prose $\Delta\text{NLL}$ [95% CI] ↓ | Prose $\Delta\text{KL}$ ↓ | $r(\Delta\text{metric}, \Delta\text{NLL})$ (Chat / Prose) | Gate (`< +0.001`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sed15_legacy_static_euclidean` | 0.73372 | +0.30057 [+0.2612, +0.3413] | +0.32396 | +0.12208 [+0.0722, +0.1730] | +0.10522 | +0.142 / +0.429 | **FAIL** |
| `sed15_legacy_split_euclidean` | 0.73466 | +0.37793 [+0.3382, +0.4189] | +0.40100 | +0.06698 [+0.0183, +0.1155] | +0.04808 | +0.059 / +0.435 | **FAIL** |
| `+ Fix 1: vocab_gram` (`split_cal`, incl. dyn `||m||=||z||`) | 0.64664 | +0.06421 [+0.0277, +0.1012] | +0.06625 | -0.10802 [-0.1712, -0.0475] | -0.09549 | +0.226 / +0.416 | FAIL |
| `+ Fix 2: fisher_gram` (`split_cal`, unlabeled Fisher) | 0.68050 | +0.00056 [-0.0387, +0.0399] | +0.00572 | -0.22655 [-0.2827, -0.1717] | -0.22742 | +0.289 / +0.432 | FAIL |
| **`+ Fix 3: + Eq. 8 trust-region (split_cal)`** | 0.69856 | **-0.17687 [-0.2072, -0.1471]** | **-0.17562** | **-0.34875 [-0.3947, -0.3039]** | **-0.34773** | **+0.293 / +0.482** | **PASS** |
| **`+ Fix 3: + Eq. 8 trust-region (rank6)`** | 0.69269 | **-0.17844 [-0.2101, -0.1469]** | **-0.17594** | **-0.37513 [-0.4226, -0.3290]** | **-0.36631** | **+0.320 / +0.526** | **PASS** |

- **Shared-head diagnostic ($W_S = W_T$, 3 seeds):** Even when the student and teacher share the exact same uncompressed LM head, legacy Euclidean fitting still worsened language (`+0.33412` chat / `+0.12909` prose $\Delta\text{NLL}$), whereas Expected-Teacher-Fisher + Eq. (8) trust-region (`λ_tr = 0.30`) flipped $\Delta\text{NLL}$ to `-0.15490` chat / `-0.29586` prose (`split_cal`) and `-0.18467` chat / `-0.28023` prose (`rank6`). This isolates **vocabulary-head Fisher anisotropy and Eq. (8) logit-range regularization** as decisive even with zero cross-head mismatch.

---

## 3. Part 2 — Full 12-Arm Controlled Architecture Comparison (Section 8)

All 12 arms were trained under the same `Fisher-Gram + 0.1 Motion + 0.30 Eq. (8) Trust-Region` objective (5 matched seeds, 8 epochs, worst-domain latent dev selection, parent eligible at `1.0`). Latent errors, energy ratios, and paired contrasts aggregate all 5 seeds; held-out language columns evaluate the 1 development-selected checkpoint per arm (example-only paired bootstrap CIs), and CPU $\mu\text{s/tok}$ reports single-thread batch-512 amortized latency. **All 12/12 arms passed both held-out NLL gates (`< +0.001`) and strictly improved NLL and Teacher KL on both domains (all 95% CIs `< 0`); 12/12 improved Prose Top-1 Agreement (`CI > 0`), and 10/12 had strictly positive Chat Top-1 Agreement CIs** (`mlp_v` `[ -0.141, +1.660 ]` and `random_both` `[ -0.000, +1.769 ]` had positive means whose CIs crossed/touched zero).

| Model Arm | Params | FLOPs/tok | CPU $\mu$s/tok | Dev Ratio ↓ | Energy Ratio | Chat $\Delta\text{NLL}$ ↓ | Prose $\Delta\text{NLL}$ ↓ | Chat / Prose $\Delta\text{Agr}$ (pp) | Table 4 $B_0 / B_1$ Chat Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank6` (refitted) | 6,912 | 13,824 | **0.60** | 0.69269 | 1.000 | -0.17844 | -0.37513 | +1.68 / +5.06 | — |
| `static` | 7,600 | 442,368 | 3.16 | 0.70065 | 1.000 | -0.17630 | -0.37880 | +1.94 / +5.40 | 27.4% / 69.1% |
| `static_multidepth` | 7,618 | 885,312 | 4.16 | 0.69886 | 1.000 | -0.16860 | -0.37263 | +1.57 / +5.38 | 27.1% / 69.7% |
| `split_legacy` | 7,594 | 897,024 | 17.70 | 0.72353 | 0.647 | **-0.27835** | **-0.38171** | **+3.54 / +5.64** | 89.3% / -0.0% |
| `split_cal` | 7,600 | 897,024 | 18.64 | 0.69856 | **1.000** | -0.17687 | -0.34875 | +1.60 / +4.71 | 57.2% / 43.6% |
| `ordered_cal` | 7,600 | 909,312 | 36.49 | 0.69818 | **1.000** | -0.14378 | -0.32959 | +1.07 / +4.49 | 55.7% / 49.2% |
| `split_decoupled` | 7,536 | 598,016 | 12.93 | 0.69956 | **1.000** | -0.13420 | -0.31385 | +0.95 / +3.54 | 32.2% / 49.9% |
| `random_inner` | 7,600 | 909,312 | 36.12 | 0.69612 | **1.000** | -0.15451 | -0.34219 | +1.04 / +4.82 | 50.8% / 49.9% |
| `random_outer` | 7,600 | 909,312 | 37.38 | 0.69826 | **1.000** | -0.15701 | -0.33402 | +1.14 / +4.64 | 48.5% / 47.8% |
| `random_both` | 7,600 | 909,312 | 37.37 | 0.69574 | **1.000** | -0.15174 | -0.31647 | +0.87 / +4.47 | 47.8% / 48.7% |
| `mlp_v` *(dev selected)* | 7,500 | 14,988 | 1.02 | **0.67025** | 1.000 | -0.15808 | -0.37206 | +0.76 / +4.56 | — |
| `mlp_multidepth` | 7,491 | 13,824 | 1.96 | 0.77865 | 1.000 | -0.19917 | -0.34868 | +2.09 / +2.45 | — |

### Key Prespecified 5-Seed Paired Contrasts (Fisher Error $\times 10^{-6}$, negative favors first arm)
- **`split_cal - split_legacy`:** Chat `-8,401.2 [-9,259.6, -7,559.1]`, Prose `-18,915.1 [-20,385.8, -17,432.5]` (dynamic calibration & non-starving init decisively improve latent Fisher fit and reverse Table 4 $B_1$ starvation from `0% → 43.6%/48.6%`).
- **`split_cal - static`:** Chat `-969.0 [-1,522.5, -404.3]`, Prose `+35.0 [-720.5, +682.2]`.
- **`ordered_cal - split_cal`:** Chat `-100.0 [-1,021.3, +974.9]`, Prose `+226.0 [-1,144.9, +1,876.1]` (once scale-calibrated to `en = 1.000`, the legacy scale-confounded gap disappears!).
- **`split_cal - random_inner` / `random_outer` / `random_both`:** `+887.6` / `-174.0` / `+726.7` on chat and `+1,087.1` / `+136.3` / `+1,050.5` on prose — **no algebra-specific advantage over randomized sign tables or refitted `rank6` (`+2,663` chat, `+5,718` prose) on 3-bit compressed LLM states**.
- **Crucial 3-bit language nuance (`split_legacy` vs `mlp_v` / `split_cal`):** Under Fisher+TR0.30, unfixed `split_legacy` had worse dev Fisher ratio (`0.72353`) and starved $B_1$ (`0%`), yet achieved the best 3-bit held-out language NLL (`-0.27835` chat, `-0.38171` prose) and Top-1 Agreement (`+3.54 / +5.64 pp`), whereas dev-winner `mlp_v` (`0.67025`) had the lowest Chat $\Delta\text{Agr}$ (`+0.76 pp [-0.141, +1.660]`). Equation (8) diagnostics explain why directly: at $\lambda_{\text{tr}} = 0.30$, 3-bit adapters still moved logits by `12.1–13.1` nats (`mlp_v = 13.13`, `rank6 = 12.82`, `split_cal = 12.13`; `eq9_sufficient_frac ≤ 0.04%`), whereas `split_legacy`'s zero-initialized imaginary gains acted as stronger implicit step-size regularization and kept the lowest mean logit range (`10.73` chat / `10.23` prose). Thus $\lambda_{\text{tr}} = 0.30$ remains under-regularized on heavy 3-bit compression, and sweeping stronger trust-region weights ($\lambda_{\text{tr}} > 0.30$) is a direct next experiment.
- **Greedy decoding (16 prompts, 32 tokens, 3-bit parent):** Prose exact teacher-prefix match improved for all evaluated adapters (`0.12 → 0.50` `rank6`, `0.12 → 0.44` `mlp_v`, `0.12 → 0.38` `split_cal`), while 3-bit chat stayed near the floor (`0.12 → 0.00`).

---

## 3b. Follow-Up Part A — 3-Bit Fisher Trust-Region Sweep ($\lambda_{\text{tr}} \in \{0.30, 0.75, 1.50, 3.00, 6.00\}$, 5-Seed Owen–Eckles CIs)

To test our Equation (8) diagnosis that $\lambda_{\text{tr}} = 0.30$ was still under-regularized on 3-bit states (allowing `12.1–12.8` nat logit ranges vs `split_legacy`'s `10.74` nats), we swept $\lambda_{\text{tr}} \in \{0.30, 0.75, 1.50, 3.00, 6.00\}$ across 6 arms × 5 seeds (`300` checkpoints) in [`experiments/sedenion_distill/run_followup.py`](../../experiments/sedenion_distill/run_followup.py) and evaluated **full 5-seed × example Owen–Eckles paired bootstrap CIs** on held-out Chat and Prose language ([`sedenion-distill-v2-followup.json`](../benchmarks/sedenion-distill-v2-followup.json)):

| $\lambda_{\text{tr}}$ | `rank6` (Chat / Prose $\Delta\text{NLL}$, rng) | `static` (Chat / Prose $\Delta\text{NLL}$, rng) | `split_legacy` (Chat / Prose $\Delta\text{NLL}$, rng) | `split_cal` (Chat / Prose $\Delta\text{NLL}$, rng) | `mlp_v` (Chat / Prose $\Delta\text{NLL}$, rng) | 5-Seed Paired Contrast `split_cal − split_legacy` (Chat / Prose) |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **0.30** | -0.1947 / -0.3696 (12.6) | -0.1707 / -0.3618 (12.0) | **-0.2827 / -0.3929** (10.7) | -0.1632 / -0.3418 (12.1) | -0.1513 / -0.3639 (12.8) | `+0.1195 [+0.106, +0.134]` / `+0.0512 [+0.032, +0.070]` |
| **0.75** | **-0.2315** / -0.3665 (9.2) | -0.2212 / -0.3753 (8.9) | -0.2765 / -0.3671 (8.0) | -0.2200 / -0.3617 (9.0) | -0.2212 / **-0.3892** (9.6) | `+0.0565 [+0.047, +0.066]` / `+0.0054 [-0.009, +0.019]` |
| **1.50** | -0.2086 / -0.3124 (6.3) | -0.2106 / -0.3269 (6.3) | -0.2339 / -0.3073 (5.7) | -0.2131 / -0.3176 (6.3) | -0.2247 / -0.3352 (6.5) | `+0.0208 [+0.015, +0.027]` / **`-0.0103 [-0.019, -0.002]`** |
| **3.00** | -0.1507 / -0.2204 (3.8) | -0.1600 / -0.2343 (3.9) | -0.1703 / -0.2265 (3.7) | -0.1659 / -0.2349 (4.0) | -0.1556 / -0.2281 (3.6) | `+0.0044 [+0.001, +0.008]` / **`-0.0084 [-0.013, -0.003]`** |
| **6.00** | -0.0914 / -0.1308 (2.1) | -0.1053 / -0.1496 (2.2) | -0.1083 / -0.1473 (2.2) | -0.1080 / -0.1503 (2.3) | -0.0916 / -0.1079 (1.6) | `+0.0003 [-0.001, +0.002]` / **`-0.0030 [-0.005, -0.001]`** |

- **Eq. (8) bias–variance sweet spot confirmed:** Raising $\lambda_{\text{tr}}$ from `0.30 → 0.75` cuts mean logit range (`12.1–12.8 → 8.9–9.6` nats) and lifts every calibrated arm's 5-seed Chat NLL (`mlp_v` `-0.151 → -0.221`, `split_cal` `-0.163 → -0.220`, `rank6` `-0.195 → -0.232`) and Chat Top-1 Agreement (`mlp_v` `+0.79 → +2.26 pp`, `split_cal` `+1.25 → +2.47 pp`), with `mlp_v` beating `split_legacy` on Prose (`-0.0221 [-0.040, -0.004]`).
- **`split_legacy` mystery resolved:** Its `λ_tr = 0.30` chat lead (`+0.1195`) shrinks monotonically to `+0.0565 → +0.0208 → +0.0044 → +0.0003` (statistically indistinguishable on Chat at `6.00`, while `split_cal` beats `split_legacy` on Prose for all $\lambda_{\text{tr}} \ge 1.50$ and beats `rank6` & `mlp_v` on both domains at $\lambda_{\text{tr}} \ge 3.00$). Thus the `λ_tr = 0.30` gap was implicit zero-gain step-size shrinkage rather than a mathematical advantage of uncalibrated split sedenions.

---

## 4. Sed10-Regime 4-Bit Mild Compression — Legacy Ablation & Full 12-Arm 5-Seed Controls (`proj_bits=4, vocab_bits=4`)

First, comparing legacy Euclidean fitting against Fisher+TR0.30 in the milder 4-bit regime (`parent_nll = 1.987` chat / `3.747` prose vs `teacher_nll = 1.660` / `3.326`; 3-seed Part 1 diagnostic, dev-selected checkpoint; note Euclidean vs Fisher dev ratios are only comparable within the same metric):

| Arm (3 seeds, 8 epochs) | Dev Ratio ↓ *(own metric)* | Chat $\Delta\text{NLL}$ [95% CI] ↓ | Chat $\Delta\text{KL}$ ↓ | Chat $\Delta\text{Agr}$ / $\Delta\text{Hit}$ | Prose $\Delta\text{NLL}$ [95% CI] ↓ | Prose $\Delta\text{KL}$ ↓ | Prose $\Delta\text{Agr}$ / $\Delta\text{Hit}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4bit_legacy_static_euclidean` | 0.72614 | -0.01001 [-0.0207, +0.0010] | -0.01089 | -0.07 / +0.20 pp | -0.02685 [-0.0388, -0.0149] | -0.03044 | +2.15 / +0.24 pp |
| `4bit_legacy_split_euclidean` | 0.73163 | -0.01281 [-0.0232, -0.0022] | -0.00942 | -0.25 / +0.17 pp | -0.02230 [-0.0344, -0.0102] | -0.02796 | +1.37 / -0.24 pp |
| **`4bit_fisher_tr030_split_cal`** | **0.76681** | **-0.05023 [-0.0582, -0.0422]** | **-0.05527** | **+2.43** / +0.94 pp | **-0.07122 [-0.0813, -0.0613]** | **-0.07135** | **+5.60** / +1.35 pp |
| `4bit_fisher_tr030_rank6` | 0.81171 | -0.04815 [-0.0548, -0.0414] | -0.04908 | +1.73 / **+1.02** pp | -0.06251 [-0.0719, -0.0531] | -0.06219 | +5.43 / **+1.43** pp |

Fisher + Eq. (8) Trust-Region + Dynamic Norm multiplied NLL recovery **`3.9×` on chat / `3.2×` on prose** over `4bit_legacy_split_euclidean` (`5.0×` / `2.7×` over `4bit_legacy_static_euclidean`) and flipped Chat Top-1 Agreement from `-0.25 pp` to `+2.43 pp`.

### 4b. Follow-Up Part B — Full 12-Arm 5-Seed 4-Bit Controlled Comparison ($\lambda_{\text{tr}} = 0.30$, Full 5-Seed Owen–Eckles CIs)

To test whether the exploratory 4-bit lead of `split_cal` over `rank6` reflects genuine sedenion-algebra structure or simply higher expressive capacity than rank-6, we ran the **full 12-arm 5-seed protocol** on 4-bit captures ([`sedenion-distill-v2-followup.json`](../benchmarks/sedenion-distill-v2-followup.json)). **All 12/12 arms passed both 5-seed held-out language gates (`gate5s = True`) with strictly negative NLL and KL CIs:**

| Model Arm (4-bit, 5 seeds, $\lambda_{\text{tr}}=0.30$) | Dev Ratio ↓ | 5s Chat $\Delta\text{NLL}$ ↓ | 5s Chat $\Delta\text{KL}$ ↓ | 5s Chat $\Delta\text{Agr}$ / $\Delta\text{Hit}$ | 5s Prose $\Delta\text{NLL}$ ↓ | 5s Prose $\Delta\text{KL}$ ↓ | 5s Prose $\Delta\text{Agr}$ | Table 4 $B_0 / B_1$ Chat |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank6` | 0.80979 | -0.04502 | -0.04777 | +1.89 / +0.87 pp | -0.05684 | -0.05757 | +4.72 pp | — |
| `static` | 0.76708 | -0.05138 | -0.05622 | +2.25 / +1.06 pp | -0.07317 | -0.07347 | **+5.99 pp** | 49.4% / 61.5% |
| `static_multidepth` | 0.76647 | -0.05172 | -0.05629 | +2.21 / +1.03 pp | -0.07319 | -0.07309 | +5.87 pp | 46.5% / 64.7% |
| `split_legacy` *(en=0.381)* | 0.76846 | -0.05188 | -0.05749 | +2.33 / +1.06 pp | -0.07521 | -0.07379 | +5.98 pp | 96.5% / -0.7% |
| `split_cal` *(en=1.000)* | 0.76602 | -0.04968 | -0.05642 | +2.32 / +0.99 pp | -0.07466 | -0.07220 | +5.68 pp | 79.8% / 19.7% |
| `ordered_cal` *(en=1.000)* | 0.76633 | -0.04977 | -0.05637 | +2.31 / +0.94 pp | -0.07444 | -0.07268 | +5.64 pp | 78.1% / 22.1% |
| `split_decoupled` *(en=1.000)* | 0.77132 | -0.04861 | -0.05405 | +2.19 / +0.95 pp | -0.07191 | -0.07056 | +5.68 pp | 70.9% / 26.8% |
| `random_inner` *(en=1.000)* | 0.76612 | -0.04962 | -0.05639 | +2.34 / +0.97 pp | -0.07423 | -0.07187 | +5.84 pp | 74.0% / 25.5% |
| `random_outer` *(en=1.000)* | 0.76465 | -0.05191 | -0.05737 | +2.28 / +1.01 pp | -0.07403 | -0.07261 | +5.67 pp | 80.2% / 20.8% |
| `random_both` *(en=1.000)* | 0.76628 | -0.05062 | -0.05624 | +2.20 / +1.00 pp | -0.07410 | -0.07189 | +5.71 pp | 76.8% / 25.0% |
| **`mlp_v`** *(dev selected)* | **0.76085** | **-0.05221** | **-0.05968** | **+2.48** / +0.98 pp | **-0.07642** | **-0.07453** | +5.80 pp | — |
| `mlp_multidepth` | 0.80197 | -0.04469 | -0.04895 | +1.99 / +0.94 pp | -0.06325 | -0.06436 | +4.69 pp | — |

**Key 5-Seed Paired Cross-Arm Contrasts on 4-Bit (negative favors first arm):**
- **`split_cal − rank6`:** Fisher `-3,910.9 [-4,385, -3,493]` chat / `-3,687.4 [-4,149, -3,258]` prose; **5-seed NLL `-0.00466 [-0.0085, -0.0012]` chat / `-0.01781 [-0.0237, -0.0123]` prose** (confirmed decisively; also beat `mlp_multidepth` by `-0.00499 / -0.01141`).
- **`split_cal − random_inner` / `random_outer` / `random_both` / `static` / `mlp_v`:**
  - vs `random_inner`: NLL `-0.00006 [-0.0022, +0.0022]` chat / `-0.00043 [-0.0033, +0.0023]` prose (**null language difference**; tiny `-87.6 × 10⁻⁶` prose Fisher edge vanishes to `-16.4 [-71.6, +36.0]` at $\lambda_{\text{tr}} = 1.00$).
  - vs `random_outer`: NLL `+0.00223 [+0.0003, +0.0044]` chat / `-0.00062 [-0.0052, +0.0037]` prose (`random_outer` edges Chat!).
  - vs `static`: NLL `+0.00170 [-0.0004, +0.0039]` chat / `-0.00148 [-0.0049, +0.0018]` prose (statistically tied, without depth-10/20 products).
  - vs `mlp_v` *(dev selected)*: `mlp_v` won dev ratio (`0.76085`), 5-seed Chat NLL (`-0.05221`), Chat KL (`-0.05968`), Chat Agr (`+2.48 pp`), Prose NLL (`-0.07642`), and Prose KL (`-0.07453`), beating `rank6` by `-0.00719 / -0.01958` NLL and leading `split_cal` numerically (`-0.00253 / -0.00177`) at `18×` lower latency.
  - vs `ordered_cal`: NLL `-0.00009 [-0.0019, +0.0017]` chat / `+0.00022 [-0.0026, +0.0030]` prose (identical once scale-calibrated).
- **4-Bit Autoregressive Greedy Decoding (16 prompts, 32 tokens):** Every evaluated arm improved exact teacher-prefix match on **both** domains — **Chat nearly tripled** (`0.56 → 1.75` `static`, `1.62` `split_cal` & `random_inner`, `1.50` `mlp_v`, vs `0.62` `rank6`) and **Prose strictly improved with 95% CIs > 0 for all 5 arms** (`0.94 → 1.62 [+0.12, +1.44]` for `mlp_v`/`split_cal`/`static`/`random_inner`, and `0.94 → 3.31 [+0.06, +6.56]` for `rank6`).
- **4-Bit $\lambda_{\text{tr}} = 1.00$ sensitivity check (5 seeds):** Over-damped overall recovery slightly (`split_cal` `-0.04803 / -0.06488` vs `-0.04968 / -0.07466` at `0.30`), confirming $\lambda_{\text{tr}} = 0.30$ is well-tuned for milder 4-bit compression (logit range already `~4.0` nats), while `split_cal` remained statistically tied with `random_inner` and `static`.

---

## 5. Part 3 — Zero-`torch` Arrow/NumPy End-to-End Parameter Training

Using [`CalibratedLatentAdapter.step_arrow_temporal_loss`](../../event_jepa_cube/latent_distillation.py) (zero `torch`, analytical backprop + AdamW) on 32 real SmolLM2 prose sequences (`1,536` positions):
- **Fisher+motion loss:** `0.40437 → 0.32440` (`20` steps, `||Δc||₂ = 1.2224`, `pre_gain_energy_ratio = 1.000000`).
- **Held-out 32-sequence Prose transfer:** $\Delta\text{NLL} = \mathbf{-0.20690\;[-0.23854, -0.17539]}$, $\Delta\text{KL} = \mathbf{-0.23859\;[-0.26579, -0.21213]}$.
- **Eq. (8)–(9) certificate & Theorem 6 trust region:** `eq8_cert_bound_verified = True`; applying `apply_margin_trust_region(max_logit_range=0.05)` strictly capped max logit range at `0.05000` (`passes = True`).

### 5b. Pure-Rust C-ABI & Arrow IPC Production Promotion (`rust/src/latent_distill.rs`)

Promoted forward inference, Theorem 6 margin trust-region enforcement (both $O(D)$ pure-latent and zero-`N×V`-allocation streaming exact-head $O(VD)$), and Eq. (4) temporal-difference loss to pure Rust (`jcube-arrow-ipc`, zero new Cargo dependencies, `jcube_graph_abi_version() == 1` preserved per `ADR-0001`). Python callers get automatic Rust dispatch on `CalibratedLatentAdapter.forward` / `arrow_forward` and `apply_margin_trust_region` (respecting `JCUBE_NO_RUST=1` fallback), plus zero-overhead frozen `adapter.compile_native()` (`NativeDistillAdapter`), verified to `≤ 1e-11` float64 parity against NumPy across all 8 topology/flag configurations on both small (`5`) and Rayon parallel (`80`) batches.

Measured median CPU latency on exact `SmolLM2-135M-Instruct` dimensions (`dim = 576`, `U = 6`, `d = 32`, `V = 49,152`, Apple Silicon arm64, release `--locked`):

| Kernel / Workload | Pure-Rust (`NativeDistillAdapter` / C ABI) | NumPy `float64` (Speedup) | PyTorch CPU `float32` (Speedup) |
| :--- | ---: | ---: | ---: |
| **Batch = 1 (`rank6`)** *(online decoding)* | **13.04 µs/tok** | 26.83 µs/tok (`2.1×`) | 17.54 µs/tok (`1.3×`) |
| **Batch = 1 (`static`)** *(online decoding)* | **85.17 µs/tok** | 426.08 µs/tok (`5.0×`) | 487.21 µs/tok (`5.7×`) |
| **Batch = 1 (`split`)** *(online decoding)* | **156.54 µs/tok** | 917.79 µs/tok (`5.9×`) | 575.00 µs/tok (`3.7×`) |
| **Batch = 1 (`ordered`)** *(online decoding)* | **155.62 µs/tok** | 915.42 µs/tok (`5.9×`) | 596.19 µs/tok (`3.8×`) |
| **Batch = 512 (`rank6`)** *(amortized)* | **1.25 µs/tok** | 2.60 µs/tok (`2.1×`) | 0.47 µs/tok *(AMX f32)* |
| **Batch = 512 (`static`)** *(amortized)* | **18.88 µs/tok** | 145.35 µs/tok (`7.7×`) | 2.25 µs/tok *(AMX f32)* |
| **Batch = 512 (`split`)** *(amortized)* | **35.94 µs/tok** | 392.36 µs/tok (`10.9×`) | 7.84 µs/tok *(AMX f32)* |
| **Batch = 512 (`ordered`)** *(amortized)* | **41.27 µs/tok** | 410.41 µs/tok (`9.9×`) | 18.46 µs/tok *(AMX f32)* |
| **Theorem 6 Latent $O(D)$ Trust Region** (`N=64`) | **0.706 µs/tok** | 0.981 µs/tok (`1.4×`) | — |
| **Theorem 6 Exact-Head $O(VD)$ Trust Region** (`N=64, V=49k`) | **2,642.9 µs/tok** *(0 B `N×V` alloc)* | 408.3 µs/tok *(25 MB alloc)* | — |

---

## 6. Part 4 — Controlled Synthetic Algebraic Composition Benchmark (5 seeds)

Testing whether calibrated Cayley–Dickson multiplication captures genuine depth-conditioned bilinear structure when present in the ground truth (`dim=128`, `4` units, `2048` fit / `512` dev / `1024` test):

| Arm | `split_sedenion_gt` Reduction ↑ (Energy) | `ordered_32d_gt` Reduction ↑ (Energy) |
| :--- | ---: | ---: |
| `rank6` | -0.18% (1.000) | -0.21% (1.000) |
| `static` | -0.21% (1.000) | -0.19% (1.000) |
| `static_multidepth` | +26.86% (1.000) | +31.98% (1.000) |
| `split_legacy` *(uncalibrated + zero gains)* | +3.31% (0.287) | +0.16% (0.286) |
| **`split_cal`** *(Prop. 1+2 fixed)* | **+59.73% (1.000)** | +29.08% (1.000) |
| **`ordered_cal`** *(Prop. 1+2 fixed)* | +27.28% (1.000) | **+62.31% (1.000)** |
| `random_inner` | +17.01% (1.000) | +20.18% (1.000) |
| `random_outer` | +2.80% (1.000) | +3.49% (1.000) |
| `mlp_multidepth` | +2.29% (1.000) | +3.02% (1.000) |

---

## 7. Honest Scope & Scientific Takeaway

1. **Latent distillation now works reliably without token labels:** Aligning hidden-state distillation to the frozen vocabulary head's Expected-Teacher-Fisher geometry (Theorem 5) and penalizing Eq. (8) logit-contrast displacement (`trust_region_weight = 0.30`) resolves the latent-vs-language divergence across 3-bit, 4-bit, compressed-head, and shared-head SmolLM2-135M-Instruct settings.
2. **Sedenion calibration & anti-starvation work as designed:** Dynamic energy matching (`||m_cal|| == ||z||`) and balanced gain initialization turn a nearly inert operator (`+3.3% / +0.2%` on algebraic tasks) into a `+59.7% / +62.3%` operator that beats `rank6`, `static`, `random_inner`, `random_outer`, and `mlp_multidepth` by 2×–25× whenever genuine depth-conditioned Cayley–Dickson interactions exist.
3. **Definitive LLM architecture takeaway (both 3-bit and 4-bit settled with 5-seed Owen–Eckles CIs):** Across BOTH 3-bit and 4-bit `SmolLM2-135M-Instruct` hidden states, **no sedenion-algebra-specific advantage emerges over `static`, randomized sign tables (`random_inner`/`random_outer`/`random_both`), or `mlp_v`**: on 4-bit, `split_cal` decisively beats `rank6` (`-0.00466 / -0.01781` NLL), but `mlp_v` wins dev selection (`0.76085`) and matches/beats `split_cal` (`-0.05221 / -0.07642` vs `-0.04968 / -0.07466`) at `18×` lower latency, while `static` and randomized sign tables are statistically indistinguishable from `split_cal`. For practical compressed-LLM adaptation, pair **Expected-Teacher-Fisher + Eq. (8) Trust-Region** ($\lambda_{\text{tr}} \approx 0.30$ for 4-bit, `0.75` for 3-bit) with `mlp_v` or pure-Rust `rank6`/`static` (`13–85 µs/tok` Batch-1 CPU), and reserve calibrated Cayley–Dickson products (`156 µs/tok` in pure Rust) for domains with genuine bilinear/algebraic multi-stream composition. These results cover one 135M backbone and two 48-token evaluation cohorts and do not establish general downstream task benchmarks or end-to-end inference speedups.
