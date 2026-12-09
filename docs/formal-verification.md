# First-Principles Formal Verification in Lean 4 (`0 sorry`)

> **Navigation:** [Docs Hub](README.md) · [TailFlow Guide](tailflow-guide.md) · [Database Connectors](database-connectors.md) · [Databricks Integration](databricks.md)

All core mathematical guarantees of **TailFlow** and **HyperTailFlow** are machine-verified from first principles in **Lean `v4.36.0` + Mathlib `v4.36.0`** under [`lean/`](../lean/).

- **Zero `sorry`**, **zero `admit`**, **zero custom axioms**
- **Standard Lean axioms only:** `[propext, Classical.choice, Quot.sound]`
- **Pure constructive causality:** `causal_fold_zero_lookahead` depends on **no axioms at all**

---

## Reproducing the Proof Audit Locally

1. Install [elan](https://github.com/leanprover/elan) (the Lean toolchain manager). `lean/lean-toolchain` pins `leanprover/lean4:v4.36.0`.
2. Build and verify all 7 modules + `#print axioms` checks:

```bash
cd lean
lake build
```

A clean build exits with code `0`, emits zero warnings, and prints the exact axiom set for every headline theorem via [`lean/TailFlow/Theorems.lean`](../lean/TailFlow/Theorems.lean).

---

## Theorem-to-Code-to-Paper Map

| Lean Module | Paper Result | Implementation Module | Machine-Verified Guarantees |
| :--- | :--- | :--- | :--- |
| [`lean/TailFlow/Calculus.lean`](../lean/TailFlow/Calculus.lean) | Foundations | — | Self-contained `HasDeriv1`, Carathéodory chain rule, `exp` / `log` / `rpow` derivatives from first principles. |
| [`lean/TailFlow/MarginalPIT.lean`](../lean/TailFlow/MarginalPIT.lean) | **Proposition 1** | `GPDMarginalPIT` in [`tail_flow.py`](../event_jepa_cube/tail_flow.py) | GPD PDF positivity & CDF limit `1`, exponential fallback (`ξ = 0`), trapezoidal KDE bulk normalization, full 3-piece `MarginalPITSpec` continuity, global `StrictMono`, and two-sided global bijection on `ℝ`. |
| [`lean/TailFlow/Bijections.lean`](../lean/TailFlow/Bijections.lean) | **Theorem 1** | `_RQSCouplingLayer`, `_ActNorm`, `_LULinear`, `_HyperHouseholderMix` | Durkan RQS derivative positivity, $C^1$ boundary matching at `±B_tail`, closed-form quadratic inverse, `_ActNorm` & `_LULinear` (`P L U`) exact invertibility, variable-$D$ Householder norm preservation & `log|det| = 0`, block-triangular coupling Jacobian, Stage A residual shift invariance, and post-hoc Bayes temperature calibration invariance of `log p(x)`. |
| [`lean/TailFlow/RegularVariation.lean`](../lean/TailFlow/RegularVariation.lean) | **Theorem 2** | `GPDMarginalPIT` + RQS + `_StudentTMixtureBase` | Primitive GPD→Student-$t_{\nu_0}$ asymptotic derivative, `LogSumExp` mixture dominance, end-to-end single-coordinate ray exponent `-(1 + (ν_min + D - 1)/(ν_0 ξ))` and diagonal ray exponent `-(D + 1/ξ)`, bi-Lipschitz Gaussian tail collapse, infinite KL divergence ($D_{\mathrm{KL}} = +\infty$ for $\xi \ge 1/2$), and super-exponential $\chi^2$ integrand explosion for every $\xi > 0$. |
| [`lean/TailFlow/TemporalMemory.lean`](../lean/TailFlow/TemporalMemory.lean) | **Theorem 3** | `FastWeightTemporalMemory` / `IrregularFastWeightContext` | Continuous-time exponential decay semigroup, exact closed-form kernel unrolling, BIBO bounded-entry stability, and **zero-axiom** zero-lookahead causality (`causal_fold_zero_lookahead`). |
| [`lean/TailFlow/Theorems.lean`](../lean/TailFlow/Theorems.lean) & [`lean/TailFlow.lean`](../lean/TailFlow.lean) | Umbrella Audit | All above | Exports all verified theorems and runs `#print axioms` verification. |
