# First-Principles Formal Verification in Lean 4 (`0 sorry`)

> **Navigation:** [Docs Hub](README.md) · [TailFlow Guide](tailflow-guide.md) · [Database Connectors](database-connectors.md) · [Databricks Integration](databricks.md)

All core mathematical guarantees of **TailFlow** and **HyperTailFlow** are machine-verified from first principles in **Lean `v4.36.0` + Mathlib `v4.36.0`** under [`lean/`](../lean/).

- **Zero `sorry`**, **zero `admit`**, **zero custom axioms**
- **Standard Lean axioms only:** `[propext, Classical.choice, Quot.sound]`
- **Pure constructive causality & greedy induction:** `causal_fold_zero_lookahead` (`TemporalMemory.lean`) and `greedy_prefix_preserved` (`LatentDistillation.lean`) depend on **no axioms at all**

---

## Reproducing the Proof Audit Locally

1. Install [elan](https://github.com/leanprover/elan) (the Lean toolchain manager). `lean/lean-toolchain` pins `leanprover/lean4:v4.36.0`.
2. Build and verify all 8 modules + `#print axioms` checks:

```bash
cd lean
lake build
```

A clean build exits with code `0` and verifies all `TailFlow` modules via [`lean/TailFlow/Theorems.lean`](../lean/TailFlow/Theorems.lean). Run `python3 scripts/audit_lean_proofs.py` to enforce zero `sorry`/`admit`/custom axioms and live `#print axioms` checks across all 7 `TailFlow` modules (`29` headline theorems, including zero-axiom `causal_fold_zero_lookahead` and `greedy_prefix_preserved`); this audit runs automatically in CI via [`.github/workflows/lean.yml`](../.github/workflows/lean.yml) whenever `lean/` changes (`TD-005` repaid in `v0.7.0`).

---

## Theorem-to-Code-to-Paper Map

| Lean Module | Paper Result | Implementation Module | Machine-Verified Guarantees |
| :--- | :--- | :--- | :--- |
| [`lean/TailFlow/Calculus.lean`](../lean/TailFlow/Calculus.lean) | Foundations | — | Self-contained `HasDeriv1`, Carathéodory chain rule, `exp` / `log` / `rpow` derivatives from first principles. |
| [`lean/TailFlow/MarginalPIT.lean`](../lean/TailFlow/MarginalPIT.lean) | **Proposition 1** | `GPDMarginalPIT` in [`tail_flow.py`](../event_jepa_cube/tail_flow.py) | GPD PDF positivity & CDF limit `1`, exponential fallback (`ξ = 0`), trapezoidal KDE bulk normalization, full 3-piece `MarginalPITSpec` continuity, global `StrictMono`, and two-sided global bijection on `ℝ`. |
| [`lean/TailFlow/Bijections.lean`](../lean/TailFlow/Bijections.lean) | **Theorem 1** | `_RQSCouplingLayer`, `_ActNorm`, `_LULinear`, `_HyperHouseholderMix` | Durkan RQS derivative positivity, $C^1$ boundary matching at `±B_tail`, closed-form quadratic inverse, `_ActNorm` & `_LULinear` (`P L U`) exact invertibility, variable-$D$ Householder norm preservation & `log|det| = 0`, block-triangular coupling Jacobian, Stage A residual shift invariance, and post-hoc Bayes temperature calibration invariance of `log p(x)`. |
| [`lean/TailFlow/RegularVariation.lean`](../lean/TailFlow/RegularVariation.lean) | **Theorem 2** | `GPDMarginalPIT` + RQS + `_StudentTMixtureBase` | Primitive GPD→Student-$t_{\nu_0}$ asymptotic derivative, `LogSumExp` mixture dominance, end-to-end single-coordinate ray exponent `-(1 + (ν_min + D - 1)/(ν_0 ξ))` and diagonal ray exponent `-(D + 1/ξ)`, bi-Lipschitz Gaussian tail collapse, infinite KL divergence ($D_{\mathrm{KL}} = +\infty$ for $\xi \ge 1/2$), and super-exponential $\chi^2$ integrand explosion for every $\xi > 0$. |
| [`lean/TailFlow/TemporalMemory.lean`](../lean/TailFlow/TemporalMemory.lean) | **Theorem 3** | `FastWeightTemporalMemory` / `IrregularFastWeightContext` | Continuous-time exponential decay semigroup, exact closed-form kernel unrolling, BIBO bounded-entry stability, and **zero-axiom** zero-lookahead causality (`causal_fold_zero_lookahead`). |
| [`lean/TailFlow/LatentDistillation.lean`](../lean/TailFlow/LatentDistillation.lean) | **Sedenion Distillation Eq. (8)–(9), Prop. 1–2, Thm. 5–6** | `VocabularyMetric`, `certify_logit_margin`, `apply_margin_trust_region`, `CalibratedLatentAdapter` in [`latent_distillation.py`](../event_jepa_cube/latent_distillation.py) | Exact NLL perturbation identity & shift invariance (`nll_diff_eq_deltaNLL`, `deltaNLL_shift_invariant`), Eq. (8) logit-range bound `\|Δℓ_y\| ≤ b_max - b_min` (`abs_deltaNLL_le_range`), Eq. (9) exact & sufficient top-1 preservation (`argmax_preserved_iff`, `argmax_preserved_of_range_lt_margin`), **zero-axiom** inductive greedy prefix preservation (`greedy_prefix_preserved`), Prop. 1 scalar-path frame invariance & general RMS cancellation (`orthogonal_dot_invariant`, `sqNorm_orthogonal_mulVec`, `static_scalar_rms_cancel`), Prop. 2 orthogonal-basis left-multiplication second-moment scaling & split calibration recovery (`isotropic_left_mul_second_moment`, `isotropic_two_step_block_ratio`, `split16_branch_second_moment`, `calibrated_split_isotropic_scale`), Thm. 5 head-aligned vocabulary-metric Pythagorean equivalence (`vocab_metric_pythagorean`), and Thm. 6 margin trust-region bound (`abs_deltaNLL_trust_region_le`). Includes 15 live `#print axioms` audits. |
| [`lean/TailFlow/Platonic.lean`](../lean/TailFlow/Platonic.lean) | **Platonic PRH `arXiv:2610.39302v1` Thm. 1 & 3, Prop. 1–2, §5.1–§5.2** | `fit_spectral_jepa`, `fit_orthogonal_procrustes`, `noise_matched_cross_modal_transfer`, `scene_explained_fraction`, `align_without_pairs` in [`platonic.py`](../event_jepa_cube/platonic.py) | Injective-rendering world-state factorization (`injective_rendering_world_reduction`), orthogonal invariance of JEPA loss (`jepa_invariance_loss_orthogonal`), single orthogonal cross-modal alignment `Q = Q_B Q_Aᵀ` (`platonic_single_rotation_alignment`), exact spectral JEPA trace identity (`jepa_spectral_decomposition`) & isotropic covariance invariance (`orthogonal_preserves_isotropic_cov`), unit Procrustes error identity (`unit_procrustes_error_eq`), Section 5.1 exact noise-matched scale `σ = √(c⁻² - 1)` (`noise_matched_sigma_identity`) & expected-noise Tikhonov equivalence (`noise_matched_tikhonov_equivalence`), Theorem 3 Pythagorean world-signal/nuisance energy split (`nuisance_pythagorean_energy`) & irreducible lower bound `2k(1 - ρ)` (`cross_modal_irreducible_error_bound`), and exact orthogonal invariance of pair-free Gromov-Wasserstein alignment (`gw_objective_orthogonal_invariant`). Includes 11 live `#print axioms` audits. |
| [`lean/TailFlow/Theorems.lean`](../lean/TailFlow/Theorems.lean) & [`lean/TailFlow.lean`](../lean/TailFlow.lean) | Umbrella Audit | All above | Re-exports all verified theorem modules in a single `lake build` target. |
