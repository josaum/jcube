import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic

/-!
# Formal Verification of Latent Distillation Bounds & Calibrated Cayley-Dickson Operators
(`TailFlow.LatentDistillation`)

First-principles Lean 4 (`v4.36.0`) proofs closing the formal-verification gaps noted in
*What Do Sedenion Products Add to Latent Distillation?* (Appendix A) and verifying the
mathematical fixes applied in `event_jepa_cube/latent_distillation.py`:

1. **Equation (8) — Exact NLL Change, Shift Invariance & Logit-Range Bound:**
   `nll_diff_eq_deltaNLL`, `deltaNLL_shift_invariant`, `log_sum_exp_weighted_bounds`, and
   `abs_deltaNLL_le_range` proving `|Δℓ_y| ≤ max_j b_j - min_j b_j`.
2. **Equation (9) — Exact Top-1 Decision Preservation & Zero-Axiom Greedy Prefix Induction:**
   `argmax_preserved_iff`, `argmax_preserved_of_range_lt_margin`, and pure constructive
   zero-axiom `greedy_prefix_preserved`.
3. **Proposition 1 — Static Scalar-Path Frame Invariance & RMS Cancellation:**
   `orthogonal_dot_invariant`, `sqNorm_orthogonal_mulVec`, and general `static_scalar_rms_cancel`.
4. **Proposition 2 — Orthogonal Basis Left-Multiplication Second-Moment Scaling & Split Calibration:**
   `isotropic_left_mul_second_moment`, `isotropic_two_step_second_moment`,
   `isotropic_two_step_block_ratio`, `ordered_isotropic_scale`,
   `uncalibrated_split_isotropic_scale`, and `calibrated_split_isotropic_scale`.
5. **Theorem 5 — Head-Aligned Vocabulary-Metric Pythagorean Equivalence:**
   `vocab_metric_pythagorean` proving that minimizing full-vocabulary centered logit MSE
   `‖W_S t̂ - W_T t‖₂²` is algebraically equivalent to minimizing the `D × D` latent Gram
   quadratic form `‖W_S (t̂ - t*)‖₂²` whenever `t*` satisfies the normal equations
   `W_Sᵀ (W_S t* - W_T t) = 0`.
6. **Theorem 6 — Margin-Safe Trust-Region Scaling Bound:**
   `trust_region_scale_bounds` and `abs_deltaNLL_trust_region_le` guaranteeing `|Δℓ_y| ≤ τ`.
-/

noncomputable section

open Matrix
open scoped BigOperators

namespace TailFlow

/-! ## Section 1: Equation (8) — Exact NLL Change, Shift Invariance & Logit-Range Bound -/

/-- Exact softmax partition function `Z(a) = ∑_j exp(a_j)`. -/
def softmaxPartition {V : ℕ} (a : Fin V → ℝ) : ℝ :=
  ∑ j : Fin V, Real.exp (a j)

/-- Exact softmax probability `p_j(a) = exp(a_j) / ∑_i exp(a_i)`. -/
def softmaxProb {V : ℕ} (a : Fin V → ℝ) (j : Fin V) : ℝ :=
  Real.exp (a j) / softmaxPartition a

/-- Exact negative log-likelihood `ℓ_y(a) = log(∑_j exp(a_j)) - a_y`. -/
def tokenNLL {V : ℕ} (a : Fin V → ℝ) (y : Fin V) : ℝ :=
  Real.log (softmaxPartition a) - a y

/-- Equation (8) perturbation formula `Δℓ_y = log(∑_j p_j exp(b_j)) - b_y`. -/
def deltaNLL {V : ℕ} (p b : Fin V → ℝ) (y : Fin V) : ℝ :=
  Real.log (∑ j : Fin V, p j * Real.exp (b j)) - b y

theorem softmaxPartition_pos {V : ℕ} [NeZero V] (a : Fin V → ℝ) :
    0 < softmaxPartition a := by
  unfold softmaxPartition
  refine Finset.sum_pos (fun j _ => Real.exp_pos (a j)) ?_
  exact Finset.univ_nonempty

theorem softmaxProb_nonneg {V : ℕ} [NeZero V] (a : Fin V → ℝ) (j : Fin V) :
    0 ≤ softmaxProb a j :=
  div_nonneg (le_of_lt (Real.exp_pos (a j))) (le_of_lt (softmaxPartition_pos a))

theorem softmaxProb_sum_one {V : ℕ} [NeZero V] (a : Fin V → ℝ) :
    ∑ j : Fin V, softmaxProb a j = 1 := by
  unfold softmaxProb
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (softmaxPartition_pos a))

/-- Equation (8) exact identity: `tokenNLL (a + b) y - tokenNLL a y = deltaNLL (softmaxProb a) b y`. -/
theorem nll_diff_eq_deltaNLL {V : ℕ} [NeZero V] (a b : Fin V → ℝ) (y : Fin V) :
    tokenNLL (fun j => a j + b j) y - tokenNLL a y = deltaNLL (softmaxProb a) b y := by
  have hZa : 0 < softmaxPartition a := softmaxPartition_pos a
  have hZab : 0 < softmaxPartition (fun j => a j + b j) := softmaxPartition_pos _
  have hsum :
      ∑ j : Fin V, softmaxProb a j * Real.exp (b j) =
        softmaxPartition (fun j => a j + b j) / softmaxPartition a := by
    unfold softmaxProb softmaxPartition
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Real.exp_add, div_mul_eq_mul_div]
  unfold tokenNLL deltaNLL
  rw [hsum, Real.log_div (ne_of_gt hZab) (ne_of_gt hZa)]
  ring

/-- Constant logit shifts leave Equation (8) NLL change invariant. -/
theorem deltaNLL_shift_invariant {V : ℕ} (p b : Fin V → ℝ) (y : Fin V) (c : ℝ)
    (hsum_pos : 0 < ∑ j : Fin V, p j * Real.exp (b j)) :
    deltaNLL p (fun j => b j + c) y = deltaNLL p b y := by
  unfold deltaNLL
  have hfactor :
      ∑ j : Fin V, p j * Real.exp (b j + c) =
        (∑ j : Fin V, p j * Real.exp (b j)) * Real.exp c := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Real.exp_add]
    ring
  rw [hfactor, Real.log_mul (ne_of_gt hsum_pos) (ne_of_gt (Real.exp_pos c)), Real.log_exp]
  ring

/-- Weighted log-mean-exp lies strictly between any lower and upper bounds on `b`. -/
theorem log_sum_exp_weighted_bounds {V : ℕ} (p b : Fin V → ℝ) (b_min b_max : ℝ)
    (hp_nonneg : ∀ j, 0 ≤ p j) (hp_sum : ∑ j : Fin V, p j = 1)
    (hb_lo : ∀ j, b_min ≤ b j) (hb_hi : ∀ j, b j ≤ b_max) :
    b_min ≤ Real.log (∑ j : Fin V, p j * Real.exp (b j)) ∧
      Real.log (∑ j : Fin V, p j * Real.exp (b j)) ≤ b_max := by
  have hlo_sum : Real.exp b_min ≤ ∑ j : Fin V, p j * Real.exp (b j) := by
    calc
      Real.exp b_min = (∑ j : Fin V, p j) * Real.exp b_min := by rw [hp_sum, one_mul]
      _ = ∑ j : Fin V, p j * Real.exp b_min := Finset.sum_mul _ _ _
      _ ≤ ∑ j : Fin V, p j * Real.exp (b j) := by
        refine Finset.sum_le_sum fun j _ => ?_
        exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (hb_lo j)) (hp_nonneg j)
  have hhi_sum : ∑ j : Fin V, p j * Real.exp (b j) ≤ Real.exp b_max := by
    calc
      ∑ j : Fin V, p j * Real.exp (b j) ≤ ∑ j : Fin V, p j * Real.exp b_max := by
        refine Finset.sum_le_sum fun j _ => ?_
        exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (hb_hi j)) (hp_nonneg j)
      _ = (∑ j : Fin V, p j) * Real.exp b_max := (Finset.sum_mul _ _ _).symm
      _ = Real.exp b_max := by rw [hp_sum, one_mul]
  have hpos : 0 < ∑ j : Fin V, p j * Real.exp (b j) := lt_of_lt_of_le (Real.exp_pos b_min) hlo_sum
  constructor
  · rw [← Real.log_exp b_min]
    exact Real.log_le_log (Real.exp_pos b_min) hlo_sum
  · rw [← Real.log_exp b_max]
    exact Real.log_le_log hpos hhi_sum

/-- **Equation (8) Main Bound:** `|Δℓ_y| ≤ b_max - b_min` for any reference token `y`. -/
theorem abs_deltaNLL_le_range {V : ℕ} (p b : Fin V → ℝ) (y : Fin V) (b_min b_max : ℝ)
    (hp_nonneg : ∀ j, 0 ≤ p j) (hp_sum : ∑ j : Fin V, p j = 1)
    (hb_lo : ∀ j, b_min ≤ b j) (hb_hi : ∀ j, b j ≤ b_max) :
    |deltaNLL p b y| ≤ b_max - b_min := by
  have ⟨hlo, hhi⟩ := log_sum_exp_weighted_bounds p b b_min b_max hp_nonneg hp_sum hb_lo hb_hi
  have hy_lo : b_min ≤ b y := hb_lo y
  have hy_hi : b y ≤ b_max := hb_hi y
  unfold deltaNLL
  rw [abs_le]
  constructor <;> linarith

/-! ## Section 2: Equation (9) — Top-1 Decision Preservation & Zero-Axiom Greedy Induction -/

/-- **Equation (9) Exact Criterion:** `k` remains the unique maximizer of `a + b` iff
    `b_j - b_k < a_k - a_j` for every `j ≠ k`. -/
theorem argmax_preserved_iff {V : ℕ} (a b : Fin V → ℝ) (k : Fin V) :
    (∀ j : Fin V, j ≠ k → a j + b j < a k + b k) ↔
      (∀ j : Fin V, j ≠ k → b j - b k < a k - a j) := by
  constructor <;> intro h j hj
  · linarith [h j hj]
  · linarith [h j hj]

/-- **Equation (9) Sufficient Condition:** keeping `b_max - b_min` below the top-two margin `m`
    preserves the unique top-1 token `k`. -/
theorem argmax_preserved_of_range_lt_margin {V : ℕ} (a b : Fin V → ℝ) (k : Fin V)
    (b_min b_max margin : ℝ)
    (hb_lo : ∀ j, b_min ≤ b j) (hb_hi : ∀ j, b j ≤ b_max)
    (hmargin : ∀ j : Fin V, j ≠ k → margin ≤ a k - a j)
    (hrange : b_max - b_min < margin) :
    ∀ j : Fin V, j ≠ k → a j + b j < a k + b k := by
  rw [argmax_preserved_iff]
  intro j hj
  have h1 : b j ≤ b_max := hb_hi j
  have h2 : b_min ≤ b k := hb_lo k
  have h3 : margin ≤ a k - a j := hmargin j hj
  linarith

/-- Autoregressive greedy rollout of length `n` starting from `prefix_tokens`. -/
def greedyRollout {Tok : Type} (nextTok : List Tok → Tok) : List Tok → ℕ → List Tok
  | pref, 0 => pref
  | pref, n + 1 => greedyRollout nextTok (pref ++ [nextTok pref]) n

/-- **Constructive Zero-Axiom Greedy Induction (Section 8):** if two decoders select the same
    next token at every visited common prefix, their greedy rollouts of length `n` are equal. -/
theorem greedy_prefix_preserved {Tok : Type} (step₁ step₂ : List Tok → Tok)
    (pref : List Tok) (n : ℕ)
    (hagree : ∀ k < n, step₁ (greedyRollout step₁ pref k) = step₂ (greedyRollout step₁ pref k)) :
    greedyRollout step₁ pref n = greedyRollout step₂ pref n := by
  induction n generalizing pref with
  | zero => rfl
  | succ m ih =>
    have h0 : step₁ pref = step₂ pref := hagree 0 (Nat.zero_lt_succ m)
    simp only [greedyRollout, h0]
    exact ih (pref ++ [step₂ pref]) (fun k hk => by
      have hk' := hagree (k + 1) (Nat.succ_lt_succ hk)
      simpa only [greedyRollout, h0] using hk')

/-! ## Section 3: Proposition 1 — Static Scalar-Path Frame Invariance & Linearity -/

/-- Squared Euclidean norm `‖v‖₂² = ∑_i v_i²`. -/
def sqNorm {n : ℕ} (v : Fin n → ℝ) : ℝ :=
  dotProduct v v

/-- Orthogonal frames `Qᵀ Q = I` preserve real inner products `(Q a)ᵀ (Q u) = aᵀ u`. -/
theorem orthogonal_dot_invariant {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) (a u : Fin d → ℝ) :
    dotProduct (Q.mulVec a) (Q.mulVec u) = dotProduct a u := by
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, hQ, one_mulVec]

/-- Orthogonal matrices preserve squared Euclidean norms `‖Q z‖₂² = ‖z‖₂²`. -/
theorem sqNorm_orthogonal_mulVec {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) (z : Fin d → ℝ) :
    sqNorm (Q.mulVec z) = sqNorm z :=
  orthogonal_dot_invariant Q hQ z z

/-- **Proposition 1 Scalar Cancellation:** dividing by RMS `r ≠ 0` at input and multiplying by
    `r` at output cancels `r` identically for any nonzero normalization scale `scale` (e.g.
    `scale = √D = 24` for `D = 576`), leaving the rank-`U` linear scalar update `B₀ h`. -/
theorem static_scalar_rms_cancel {U D : ℕ} (a c : Fin U → Fin D → ℝ) (h : Fin D → ℝ)
    (r scale : ℝ) (hr : r ≠ 0) (k : Fin D) :
    r * (∑ i : Fin U, c i k * (dotProduct (a i) (fun j => h j / r) / scale)) =
      ∑ i : Fin U, c i k * (dotProduct (a i) h / scale) := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hdot : dotProduct (a i) (fun j => h j / r) = dotProduct (a i) h / r := by
    unfold dotProduct
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hdot, div_div, mul_comm r scale, ← div_div]
  have hmul : r * (c i k * (dotProduct (a i) h / scale / r)) =
      c i k * (dotProduct (a i) h / scale) * (r / r) := by ring
  rw [hmul, div_self hr, mul_one]

/-! ## Section 4: Proposition 2 — Orthogonal Basis Left-Mul Second-Moment Scaling & Calibration -/

/-- Exact isotropic two-key energy ratio `(d / D)^2` for block width `d` inside `D`-dim key norm. -/
def isotropicTwoKeyScale (d D : ℝ) : ℝ :=
  (d / D) * (d / D)

/-- **Proposition 2 (Single-Step Orthogonal-Basis Second Moment):**
    Every Cayley-Dickson basis left-multiplication matrix `L(e_j)` is a signed permutation matrix,
    hence orthogonal (`L_jᵀ L_j = I`). Under uncorrelated zero-mean isotropic key coordinates
    (`E[p_i p_j] = w · δ_ij`, where `w = 1 / D` for a unit vector in `ℝ^D`), cross-terms vanish and
    the exact second-moment diagonal sum equals `(d · w) · ‖z‖₂²`. -/
theorem isotropic_left_mul_second_moment {d : ℕ}
    (L : Fin d → Matrix (Fin d) (Fin d) ℝ) (hL : ∀ j, (L j)ᵀ * L j = 1)
    (w : ℝ) (z : Fin d → ℝ) :
    ∑ j : Fin d, w * sqNorm ((L j).mulVec z) = ((d : ℝ) * w) * sqNorm z := by
  have hterm : ∀ j : Fin d, w * sqNorm ((L j).mulVec z) = w * sqNorm z := fun j => by
    rw [sqNorm_orthogonal_mulVec (L j) (hL j) z]
  simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- **Proposition 2 (Two-Step Product Second Moment):**
    Composing two independent uncorrelated isotropic basis multiplications `L₂(q) (L₁(p) z)` with
    per-coordinate variances `w₁, w₂` scales squared norm by `(d · w₂) · (d · w₁)`. -/
theorem isotropic_two_step_second_moment {d : ℕ}
    (L₁ L₂ : Fin d → Matrix (Fin d) (Fin d) ℝ)
    (hL₁ : ∀ i, (L₁ i)ᵀ * L₁ i = 1) (hL₂ : ∀ j, (L₂ j)ᵀ * L₂ j = 1)
    (w₁ w₂ : ℝ) (z : Fin d → ℝ) :
    ∑ j : Fin d, ∑ i : Fin d, (w₂ * w₁) * sqNorm ((L₂ j).mulVec ((L₁ i).mulVec z)) =
      (((d : ℝ) * w₂) * ((d : ℝ) * w₁)) * sqNorm z := by
  have hterm : ∀ j i : Fin d,
      (w₂ * w₁) * sqNorm ((L₂ j).mulVec ((L₁ i).mulVec z)) = (w₂ * w₁) * sqNorm z := fun j i => by
    rw [sqNorm_orthogonal_mulVec (L₂ j) (hL₂ j), sqNorm_orthogonal_mulVec (L₁ i) (hL₁ i)]
  simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- Specializing `w₁ = w₂ = 1 / D` gives the exact block-to-key-dimension ratio `(d / D)^2`. -/
theorem isotropic_two_step_block_ratio {d : ℕ}
    (L₁ L₂ : Fin d → Matrix (Fin d) (Fin d) ℝ)
    (hL₁ : ∀ i, (L₁ i)ᵀ * L₁ i = 1) (hL₂ : ∀ j, (L₂ j)ᵀ * L₂ j = 1)
    (D : ℝ) (z : Fin d → ℝ) :
    ∑ j : Fin d, ∑ i : Fin d, ((1 / D) * (1 / D)) * sqNorm ((L₂ j).mulVec ((L₁ i).mulVec z)) =
      isotropicTwoKeyScale (d : ℝ) D * sqNorm z := by
  rw [isotropic_two_step_second_moment L₁ L₂ hL₁ hL₂ (1 / D) (1 / D) z]
  unfold isotropicTwoKeyScale
  ring

/-- Ordered 32D product (`d = D = 32`) has exact unit isotropic second moment (`1`). -/
theorem ordered_isotropic_scale : isotropicTwoKeyScale 32 32 = 1 := by
  norm_num [isotropicTwoKeyScale]

/-- Uncalibrated split `16 + 16` product under a global 32D key norm (`d = 16, D = 32`) has `1/4`
    isotropic second moment. -/
theorem uncalibrated_split_isotropic_scale : isotropicTwoKeyScale 16 32 = 1 / 4 := by
  norm_num [isotropicTwoKeyScale]

/-- Multiplying split output by `2` (or normalizing each 16D half-key independently, `D = 16`)
    restores exact unit second moment (`1`). -/
theorem calibrated_split_isotropic_scale :
    (2 : ℝ) ^ 2 * isotropicTwoKeyScale 16 32 = 1 ∧ isotropicTwoKeyScale 16 16 = 1 := by
  norm_num [isotropicTwoKeyScale]

/-- Concrete 16D split-branch energy corollary: normalizing each 16D half-key (`D = 16`) preserves
    `‖z‖₂²` identically across all 256 basis pairs, whereas global 32D normalization shrinks it to
    `(1 / 4) ‖z‖₂²`. -/
theorem split16_branch_second_moment
    (L₁ L₂ : Fin 16 → Matrix (Fin 16) (Fin 16) ℝ)
    (hL₁ : ∀ i, (L₁ i)ᵀ * L₁ i = 1) (hL₂ : ∀ j, (L₂ j)ᵀ * L₂ j = 1)
    (z : Fin 16 → ℝ) :
    (∑ j : Fin 16, ∑ i : Fin 16, ((1 / (32 : ℝ)) * (1 / 32)) * sqNorm ((L₂ j).mulVec ((L₁ i).mulVec z)) =
        (1 / 4 : ℝ) * sqNorm z) ∧
      (∑ j : Fin 16, ∑ i : Fin 16, ((1 / (16 : ℝ)) * (1 / 16)) * sqNorm ((L₂ j).mulVec ((L₁ i).mulVec z)) =
        sqNorm z) := by
  constructor
  · rw [isotropic_two_step_block_ratio L₁ L₂ hL₁ hL₂ 32 z]
    norm_num [isotropicTwoKeyScale]
  · rw [isotropic_two_step_block_ratio L₁ L₂ hL₁ hL₂ 16 z]
    norm_num [isotropicTwoKeyScale]

/-! ## Section 5: Theorem 5 — Head-Aligned Vocabulary-Metric Pythagorean Equivalence -/

/-- **Theorem 5 (Head-Aligned Vocabulary-Metric Equivalence):**
    Given centered student head `W_S`, centered teacher head `W_T`, and aligned latent target
    `t_star` satisfying the normal equations `W_Sᵀ (W_S t_star - W_T t) = 0`, the full-vocabulary
    centered logit squared error splits orthogonally into the latent-space Gram error plus an
    irreducible `t_hat`-independent constant. -/
theorem vocab_metric_pythagorean {V D : ℕ}
    (W_S W_T : Matrix (Fin V) (Fin D) ℝ) (t_hat t t_star : Fin D → ℝ)
    (hnormal : W_Sᵀ.mulVec (W_S.mulVec t_star - W_T.mulVec t) = 0) :
    sqNorm (W_S.mulVec t_hat - W_T.mulVec t) =
      sqNorm (W_S.mulVec (t_hat - t_star)) + sqNorm (W_S.mulVec t_star - W_T.mulVec t) := by
  set u : Fin V → ℝ := W_S.mulVec (t_hat - t_star)
  set r : Fin V → ℝ := W_S.mulVec t_star - W_T.mulVec t
  have hdecomp : W_S.mulVec t_hat - W_T.mulVec t = u + r := by
    ext j
    have hlin : W_S.mulVec (t_hat - t_star) j = W_S.mulVec t_hat j - W_S.mulVec t_star j := by
      rw [Matrix.mulVec_sub]
      rfl
    change W_S.mulVec t_hat j - W_T.mulVec t j = u j + r j
    dsimp [u, r]
    rw [hlin]
    ring
  have horth : dotProduct u r = 0 := by
    dsimp [u]
    rw [dotProduct_comm, dotProduct_mulVec, ← mulVec_transpose, hnormal, zero_dotProduct]
  unfold sqNorm
  rw [hdecomp, dotProduct_add, add_dotProduct, add_dotProduct, horth, dotProduct_comm r u, horth]
  ring

/-- Immediate optimality corollary: minimizing latent-space Gram error `‖W_S (t̂ - t*)‖₂²`
    achieves the exact global minimum of full-vocabulary centered logit MSE `‖W_S t̂ - W_T t‖₂²`. -/
theorem vocab_metric_minimizer_ge {V D : ℕ}
    (W_S W_T : Matrix (Fin V) (Fin D) ℝ) (t_hat t t_star : Fin D → ℝ)
    (hnormal : W_Sᵀ.mulVec (W_S.mulVec t_star - W_T.mulVec t) = 0) :
    sqNorm (W_S.mulVec t_star - W_T.mulVec t) ≤ sqNorm (W_S.mulVec t_hat - W_T.mulVec t) := by
  rw [vocab_metric_pythagorean W_S W_T t_hat t t_star hnormal]
  have hnn : 0 ≤ sqNorm (W_S.mulVec (t_hat - t_star)) := by
    unfold sqNorm dotProduct
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg _
  linarith

/-! ## Section 6: Theorem 6 — Margin-Safe Trust-Region Scaling Bound -/

/-- Trust-region scale `α = min(1, τ / max(ρ, ε))`. -/
def trustRegionScale (tau rho eps : ℝ) : ℝ :=
  min 1 (tau / max rho eps)

theorem trust_region_scale_bounds {tau rho eps : ℝ}
    (htau : 0 < tau) (hrho : 0 ≤ rho) (heps : 0 < eps) :
    0 < trustRegionScale tau rho eps ∧
      trustRegionScale tau rho eps ≤ 1 ∧
      trustRegionScale tau rho eps * rho ≤ tau := by
  have hden : 0 < max rho eps := lt_of_lt_of_le heps (le_max_right rho eps)
  have hdiv_pos : 0 < tau / max rho eps := div_pos htau hden
  unfold trustRegionScale
  refine ⟨lt_min zero_lt_one hdiv_pos, min_le_left _ _, ?_⟩
  have hle : min 1 (tau / max rho eps) ≤ tau / max rho eps := min_le_right _ _
  calc
    min 1 (tau / max rho eps) * rho ≤ (tau / max rho eps) * rho :=
      mul_le_mul_of_nonneg_right hle hrho
    _ ≤ (tau / max rho eps) * max rho eps :=
      mul_le_mul_of_nonneg_left (le_max_left rho eps) (le_of_lt hdiv_pos)
    _ = tau := div_mul_cancel₀ tau (ne_of_gt hden)

/-- **Theorem 6:** scaling logit perturbations by `α = trustRegionScale τ (b_max - b_min) ε`
    guarantees `|Δℓ_y| ≤ τ` for every reference token `y`. -/
theorem abs_deltaNLL_trust_region_le {V : ℕ} (p b : Fin V → ℝ) (y : Fin V)
    (b_min b_max tau eps : ℝ)
    (hp_nonneg : ∀ j, 0 ≤ p j) (hp_sum : ∑ j : Fin V, p j = 1)
    (hb_lo : ∀ j, b_min ≤ b j) (hb_hi : ∀ j, b j ≤ b_max)
    (hmin_le_max : b_min ≤ b_max) (htau : 0 < tau) (heps : 0 < eps) :
    let α := trustRegionScale tau (b_max - b_min) eps
    |deltaNLL p (fun j => α * b j) y| ≤ tau := by
  intro α
  have hrho : 0 ≤ b_max - b_min := sub_nonneg.mpr hmin_le_max
  have ⟨hα_pos, _, hα_rho⟩ := trust_region_scale_bounds htau hrho heps
  have hα_nonneg : 0 ≤ α := le_of_lt hα_pos
  have hscaled_lo : ∀ j, α * b_min ≤ α * b j := fun j => mul_le_mul_of_nonneg_left (hb_lo j) hα_nonneg
  have hscaled_hi : ∀ j, α * b j ≤ α * b_max := fun j => mul_le_mul_of_nonneg_left (hb_hi j) hα_nonneg
  have hbound := abs_deltaNLL_le_range p (fun j => α * b j) y (α * b_min) (α * b_max)
    hp_nonneg hp_sum hscaled_lo hscaled_hi
  have hrhs : α * b_max - α * b_min = α * (b_max - b_min) := by ring
  linarith

#print axioms nll_diff_eq_deltaNLL
#print axioms deltaNLL_shift_invariant
#print axioms abs_deltaNLL_le_range
#print axioms argmax_preserved_iff
#print axioms argmax_preserved_of_range_lt_margin
#print axioms greedy_prefix_preserved
#print axioms orthogonal_dot_invariant
#print axioms sqNorm_orthogonal_mulVec
#print axioms static_scalar_rms_cancel
#print axioms isotropic_left_mul_second_moment
#print axioms isotropic_two_step_block_ratio
#print axioms split16_branch_second_moment
#print axioms calibrated_split_isotropic_scale
#print axioms vocab_metric_pythagorean
#print axioms abs_deltaNLL_trust_region_le

end TailFlow
