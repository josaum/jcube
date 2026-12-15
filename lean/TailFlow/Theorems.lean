import TailFlow.Calculus
import TailFlow.MarginalPIT
import TailFlow.Bijections
import TailFlow.RegularVariation
import TailFlow.TemporalMemory
import TailFlow.LatentDistillation

/-!
# Formal First-Principles Lean 4 Verification of TailFlow & HyperTailFlow

Umbrella module re-exporting all machine-checked, first-principles proofs (zero `sorry`, zero
`admit`, standard Lean axioms only):

- `TailFlow.Calculus`: difference-quotient derivative `HasDeriv1`, linearity, product, reciprocal,
  quotient, Carathéodory chain rule, `exp`, `log`, and real `rpow` derivatives from first principles.
- `TailFlow.MarginalPIT` (**Proposition 1**): GPD tail density/CDF/limit/bijection, exponential
  limit fallback, trapezoidal KDE bulk derivative/strict monotonicity/quadratic inversion, multi-bin
  positive mass, and full 3-piece `MarginalPITSpec` continuity, limits `0`/`1`, global `StrictMono`,
  global two-sided inverse, and tail derivatives.
- `TailFlow.Bijections` (**Theorem 1 & Flow Layers**): Durkan et al. (2019) Rational-Quadratic
  Spline derivative (`HasDeriv1`), $C^1$ boundary matching, sum-of-squares positive discriminant, and
  closed-form quadratic two-sided inverse; `_ActNorm` diagonal log-det; `_LULinear` (`P L U`)
  determinant & log-det; variable-`D` Householder reflections and arbitrary-depth stacks (`|det|=1`,
  `log|det|=0`, norm preservation); half-split block-triangular coupling determinants; Stage A causal
  shift bijection; and Theorem 1B Bayes posterior normalization + temperature calibration invariance.
- `TailFlow.RegularVariation` (**Theorem 2**): end-to-end composed density asymptotics along single-
  coordinate rays (`-(1 + (ν_min + D - 1)/(ν_0 ξ))`) and diagonal rays (`-(D + 1/ξ)`), primitive
  GPD→Student-`t` derivative, `LogSumExp` mixture dominance, bi-Lipschitz Gaussian flow collapse,
  KL divergence (`+∞` for infinite-variance Pareto `ξ ≥ 1/2`), and super-exponential `χ²` divergence
  explosion for every `ξ > 0`.
- `TailFlow.TemporalMemory` (**Theorem 3**): continuous-time `FastWeightTemporalMemory` decay
  semigroup, exact closed-form kernel unrolling, uniform BIBO stability bound under irregular time
  gaps `Δt_n ≥ δ > 0`, and constructive zero-axiom zero-lookahead causality.
- `TailFlow.LatentDistillation` (**Eq. 8–9, Prop. 1–2, Thm. 5–6**): exact NLL perturbation
  identity, shift invariance, logit-range bound `|Δℓ_y| ≤ b_max - b_min`, top-1 preservation,
  zero-axiom inductive greedy prefix preservation, static scalar-path frame invariance & general
  RMS cancellation, orthogonal-basis left-multiplication second-moment scaling & split calibration
  recovery, head-aligned vocabulary-metric Pythagorean equivalence, and margin-safe trust-region
  scaling guarantee.
-/
