import TailFlow.Calculus
import TailFlow.MarginalPIT
import TailFlow.Bijections
import TailFlow.RegularVariation
import TailFlow.TemporalMemory
import TailFlow.LatentDistillation
import TailFlow.Platonic
import TailFlow.MeasureAlgebra
import TailFlow.JsonLd
import TailFlow.Alignment
import TailFlow.RollingEVT
import TailFlow.GraphDiscovery
import TailFlow.EndToEnd

/-!
# Formal First-Principles Lean 4 Verification of JCube (`TailFlow` End-to-End Suite)

Umbrella module re-exporting all 13 machine-checked, first-principles proof modules (zero `sorry`,
zero `admit`, standard Lean axioms only, plus strictly zero-axiom constructive proofs):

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
- `TailFlow.Platonic` (**PRH `arXiv:2610.39302v1` Thm. 1 & 3, Prop. 1–2, §5.1–§5.2**): orthogonal
  invariance of JEPA loss, single-rotation cross-modal alignment `Q = Q_B Q_Aᵀ`, spectral JEPA
  trace decomposition & isotropic covariance preservation, exact noise-matched transfer scale
  `σ = √(c⁻² - 1)` and expected-noise Tikhonov equivalence, Pythagorean world-signal vs. nuisance
  split & irreducible cross-modal alignment-error lower bound `2k (1 - ρ)`, exact orthogonal
  invariance of pair-free Gromov-Wasserstein alignment, and 10 deductive `HYP-015` laws (Affine
  Illusion, SIGReg–GW Paradox, Transitivity, Anchor Breaking, Capacity Inversion iff).
- `TailFlow.MeasureAlgebra` (**Typed Measure Algebra & Ontology Graph**): zero-axiom typed space
  equivalence and morphism category/inverse laws (`measure_category_laws_zero_axiom`), affine/
  orthogonal transport & chain-rule log-det Jacobian (`compose_log_abs_det_add`,
  `orthogonal_log_abs_det_zero`), Bayes mixture conditioning normalization & log-shift invariance,
  weighted AM-GM Student-`t` power-law rejection envelope (`student_t_log_convex_envelope`), Gibbs'
  inequality, discrete/binary/mixed-measure Shannon entropy & KL additivity, closed-form Gaussian
  & Uniform KL non-negativity, discrete mutual-information non-negativity, zero-axiom causal
  prefix forecasting (`causal_prefix_forecast_zero_lookahead`), and pairwise squared-distance
  Gram identity (`rbf_mmd_sq_dist_identity`).
- `TailFlow.JsonLd` (**W3C JSON-LD 1.1 API & Recommended Context**): pure constructive **zero-axiom**
  proofs of `@protected` term fail-closed semantics (`protected_term_conflict_fails_closed`,
  `context_reset_rejects_when_protected`), `@context` array fold composition (`context_fold_append`),
  IRI expansion fixed-point/roundtrip/idempotence (`expandIri_prefix_compact_roundtrip`,
  `expandIri_vocab_compact_roundtrip`), W3C Recommended Context (`w3c/json-ld-rc`) absolute-IRI
  and pairwise-distinct-key validity (`w3c_rc_all_absolute_iris`, `w3c_rc_keys_pairwise_distinct`),
  `@reverse` quad involution (`reverse_quad_involution`), value expansion idempotence, and
  flattening quad additivity (`flatten_quads_append`, bundled in `jsonld_api_laws_zero_axiom`).
- `TailFlow.Alignment` (**`DecisionAudit`, `owl:disjointWith` & `RelationEncoder`**): zero-axiom
  collision witness refutation, partial-support fail-closedness, collision priority, symmetric
  `owl:disjointWith` conflict blocking, and `RelationEncoder` disjoint-fold query isolation; plus
  exact factorization iff zero collisions, centered unit-norm training basis, dual cross-covariance
  inner product, and held-out pair swap difference identity.
- `TailFlow.RollingEVT` (**Burst-SPOT & Causal Rolling EVT**): exact GPD tail-probability ↔ inverse
  quantile bijection (heavy-tail & exponential regimes), tie-preserving quantile interpolation,
  Smith (1985) boundary-pole guard (`1 + θ y ≥ 0.05`), Grimshaw profile-likelihood scale positivity,
  and zero-axiom default ratchet elimination, isolated-spike admission, cap-triggered regime
  adaptation, and strict zero-lookahead prefix invariance.
- `TailFlow.GraphDiscovery` (**Edge Discovery, Causal Truncation & `node_id` Alignment**): unit-interval
  edge ratios, symmetric level-split classification, zero-axiom F6 duplicate-parent fan-out guard,
  self-loop cycle flagging, causal graph truncation with mutable-header exclusion & 2-hop sibling
  cutoffs, chronological split ordering, and permutation-invariant fail-closed `node_id` gather.
- `TailFlow.EndToEnd` (**Unified End-to-End Composition**): zero-axiom 4-stage composed causal
  pipeline invariance (`end_to_end_causal_stream_zero_lookahead`), unified 7-layer constructive
  contract (`jcube_end_to_end_constructive_contract_zero_axiom`), and unified quantitative
  probabilistic/geometric contract (`jcube_end_to_end_probabilistic_contract`).
-/
