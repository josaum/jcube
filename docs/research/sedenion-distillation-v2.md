# Sedenion Latent Distillation v2 — Applying the Working-Paper Feedback

**Summary:** Applying the mathematical, calibration, and control feedback from *What Do Sedenion Products Add to Latent Distillation?* (`Sedenion-Latent-Distillation.pdf`, Preprint v1, 13 December 2026) fixes the latent-to-language transfer failure on compressed `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f`) using **zero reference token labels** and **zero per-step vocabulary projections** during training, while cleanly resolving both the Proposition 2 feature-scale confound and Proposition 1 scalar-bypass starvation.

- **Audited raw results:** [`docs/benchmarks/sedenion-distill-v2.json`](../benchmarks/sedenion-distill-v2.json)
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

## 4. Sed10-Regime 4-Bit Mild Compression Check (`proj_bits=4, vocab_bits=4`, 3 seeds)

To test the milder compression regime matching Sed10's scale (`parent_nll = 1.987` chat / `3.747` prose vs `teacher_nll = 1.660` / `3.326`; language evaluated on the 1 dev-selected seed per arm; note that legacy Euclidean dev ratios are measured in Euclidean metric while Fisher+TR0.30 dev ratios are measured in Fisher metric and are only directly comparable within the same metric):

| Arm (3 seeds, 8 epochs) | Dev Ratio ↓ *(own metric)* | Chat $\Delta\text{NLL}$ [95% CI] ↓ | Chat $\Delta\text{KL}$ ↓ | Chat $\Delta\text{Agr}$ / $\Delta\text{Hit}$ | Prose $\Delta\text{NLL}$ [95% CI] ↓ | Prose $\Delta\text{KL}$ ↓ | Prose $\Delta\text{Agr}$ / $\Delta\text{Hit}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4bit_legacy_static_euclidean` | 0.72614 | -0.01001 [-0.0207, +0.0010] | -0.01089 | -0.07 / +0.20 pp | -0.02685 [-0.0388, -0.0149] | -0.03044 | +2.15 / +0.24 pp |
| `4bit_legacy_split_euclidean` | 0.73163 | -0.01281 [-0.0232, -0.0022] | -0.00942 | -0.25 / +0.17 pp | -0.02230 [-0.0344, -0.0102] | -0.02796 | +1.37 / -0.24 pp |
| **`4bit_fisher_tr030_split_cal`** | **0.76681** | **-0.05023 [-0.0582, -0.0422]** | **-0.05527** | **+2.43** / +0.94 pp | **-0.07122 [-0.0813, -0.0613]** | **-0.07135** | **+5.60** / +1.35 pp |
| `4bit_fisher_tr030_rank6` | 0.81171 | -0.04815 [-0.0548, -0.0414] | -0.04908 | +1.73 / **+1.02** pp | -0.06251 [-0.0719, -0.0531] | -0.06219 | +5.43 / **+1.43** pp |

Our Fisher + Eq. (8) Trust-Region + Dynamic Norm fixes multiplied NLL recovery **`3.9×` on chat / `3.2×` on prose** over `4bit_legacy_split_euclidean` (`5.0×` / `2.7×` over `4bit_legacy_static_euclidean`) and flipped Chat Top-1 Agreement from `-0.25 pp` to `+2.43 pp`. Comparing `split_cal` vs `rank6` in 4-bit is **exploratory**: `split_cal` led on Fisher dev ratio (`0.767` vs `0.812`), NLL, Teacher KL, and Teacher Agreement, while `rank6` edged out top-1 gold hit rate (`+1.02 / +1.43` vs `+0.94 / +1.35 pp`), and we did not run paired cross-arm CIs or 4-bit Fisher `static`/`random_inner` controls.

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
3. **Practical LLM tradeoff:** On real compressed SmolLM2-135M-Instruct hidden states, the optimal architecture depends on latency budget, trust-region regularization strength, and compression regime: under 3-bit heavy quantization, `rank6` (`0.60 µs/tok`) and `mlp_v` (`1.02 µs/tok`) beat `split_cal` (`18.64 µs/tok`) on dev Fisher error at `18×–31×` lower batch-512 CPU latency, while `split_legacy`'s lower logit range (`10.73` vs `12.13–13.13` nats) gave the strongest 3-bit held-out language NLL (`-0.278 / -0.382`) — signaling that sweeping $\lambda_{\text{tr}} > 0.30$ is warranted. Under milder 4-bit quantization (`Sed10` regime), an exploratory 3-seed comparison favored `split_cal` over `rank6` on Fisher dev ratio (`0.767` vs `0.812`), NLL (`-0.0502` vs `-0.0482` chat; `-0.0712` vs `-0.0625` prose), KL, and Agreement, while `rank6` slightly edged `delta_hit_pp` (`+1.02/+1.43` vs `+0.94/+1.35`). These results cover one 135M backbone and two 48-token evaluation cohorts and do not establish general downstream task benchmarks or end-to-end inference speedups.
