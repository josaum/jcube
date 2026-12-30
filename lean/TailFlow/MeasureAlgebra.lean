import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic
import TailFlow.LatentDistillation

/-!
# Formal First-Principles Lean 4 Verification of Typed Measure Algebra & Ontology Graphs
(`TailFlow.MeasureAlgebra`)

Machine-checked Lean 4 (`v4.36.0`, zero `sorry`, zero `admit`, standard axioms only, with
constructive **zero-axiom** category and causal-prefix theorems) formalizing the mathematical
foundations of `event_jepa_cube/{measure_algebra,measure_diagnostics,generalized_table,
ontology_measure}.py`:

1. **Section 1 — Typed Space Equivalence & Morphism Category Laws (Zero Axioms):**
   - `spaceCompatible_refl`, `spaceCompatible_symm`, `spaceCompatible_trans`: compatibility of
     typed embedding spaces `(spaceId, version, dimension, geometry, metric)` is an equivalence.
   - `morphism_id_left`, `morphism_id_right`, `morphism_comp_assoc`: typed morphisms form a
     category with identity and associative composition (`Morphism.then`).
   - `compose_inverse_left`, `compose_inverse_right`: for invertible morphisms `f, g`,
     `(f.then g)⁻¹ = g⁻¹.then f⁻¹` is an exact two-sided inverse (`ComposeMorphism.inverse`).
   - `measure_category_laws_zero_axiom`: bundled zero-axiom category & inverse certification.
2. **Section 2 — Invertible Affine / Orthogonal Transport & Chain-Rule Log-Det Jacobian:**
   - `affine_inverse_left`, `affine_inverse_right`: two-sided inverse of `x ↦ A x + b`.
   - `compose_log_abs_det_add`: `log |det (B * A)| = log |det B| + log |det A|`.
   - `orthogonal_log_abs_det_zero`: for `Qᵀ Q = I`, `|det Q| = 1` and `log |det Q| = 0`.
   - `affine_mean_linearity`: empirical mean commutes with affine transport `x ↦ A x + b`.
   - `scaled_axis_bounds_width`: axis-wise interval transport scales width by `|a|`.
3. **Section 3 — Conditioning, Bayes Renormalization, Idempotence & Student-`t` Envelope:**
   - `mixture_conditioning_weights_sum_one`: renormalized mixture weights lie in `[0, 1]` and sum to `1`.
   - `mixture_conditioning_log_shift_invariant`: log-max stabilization `ℓ_i - M` preserves weights.
   - `box_conditioning_idempotent`: box constraint intersection is idempotent.
   - `student_t_log_convex_envelope`: weighted AM-GM proof of the exact power-law rejection envelope
     `(1 + t² / ν)^(-(ν + 1) / 2) ≤ (1 + a² / ν)^(-(ν + 1) / 2) * (t / a)^(-((ν + 1) a² / (ν + a²)))`
     for all `ν > 0` and `0 < a ≤ t`, certifying per-axis bounded Student-`t` sampling.
4. **Section 4 — Generalized Shannon Information, Gibbs' Inequality & Mixed-Measure Additivity:**
   - `kl_bits_discrete_nonneg`, `kl_bits_discrete_self_zero`: Gibbs' inequality `D_KL(p ‖ q) ≥ 0`.
   - `shannon_entropy_bits_nonneg`, `shannon_entropy_bits_le_log2_card`, `shannon_entropy_dirac_zero`.
   - `binary_entropy_bits_pos`, `binary_entropy_bits_le_one`, `mixed_measure_kl_nonneg`,
     `mixed_measure_entropy_strictly_gt_convex_comb`: Radon–Nikodym additivity for mixed measures.
   - `uniform_entropy_translation_invariant`, `uniform_kl_nonneg`.
   - `gaussian_kl_bits_nonneg`, `gaussian_kl_bits_self_zero`.
   - `student_t_scale_reflection_invariant`: reflection `σ ↦ -σ` preserves Student-`t` entropy.
   - `mutual_information_bits_nonneg`: non-negativity of discrete mutual information `I(X; Y) ≥ 0`.
5. **Section 5 — Causal Prefix Forecasting Zero-Lookahead (`INV-007`, Zero Axioms):**
   - `causal_prefix_forecast_zero_lookahead`: row `i` of `causalPrefixForecast F rows` depends
     strictly on `rows.take (i + 1)` — completely independent of future rows `> i`, with zero axioms.
6. **Section 6 — Memory-Safe Pairwise Distance Identity (`INV-014`):**
   - `rbf_mmd_sq_dist_identity`: `‖x - y‖₂² = ‖x‖₂² + ‖y‖₂² - 2 ⟨x, y⟩ ≥ 0`.
-/

open Matrix
open scoped BigOperators

namespace TailFlow

/-! ## Section 1: Typed Space Compatibility & Morphism Category Laws (Constructive, Zero Axioms) -/

/-- Typed embedding / value space metadata matching `event_jepa_cube.measure_algebra.Space`. -/
structure TypedSpace where
  spaceId : String
  version : String
  dimension : Nat
  geometry : String
  metric : String
  deriving DecidableEq

/-- Two typed spaces are compatible iff their identity, version, dimension, geometry, and metric match. -/
def spaceCompatible (s₁ s₂ : TypedSpace) : Prop :=
  s₁.spaceId = s₂.spaceId ∧
    s₁.version = s₂.version ∧
    s₁.dimension = s₂.dimension ∧
    s₁.geometry = s₂.geometry ∧
    s₁.metric = s₂.metric

theorem spaceCompatible_refl (s : TypedSpace) : spaceCompatible s s :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem spaceCompatible_symm {s₁ s₂ : TypedSpace} (h : spaceCompatible s₁ s₂) :
    spaceCompatible s₂ s₁ :=
  ⟨h.1.symm, h.2.1.symm, h.2.2.1.symm, h.2.2.2.1.symm, h.2.2.2.2.symm⟩

theorem spaceCompatible_trans {s₁ s₂ s₃ : TypedSpace}
    (h₁₂ : spaceCompatible s₁ s₂) (h₂₃ : spaceCompatible s₂ s₃) :
    spaceCompatible s₁ s₃ :=
  ⟨h₁₂.1.trans h₂₃.1, h₁₂.2.1.trans h₂₃.2.1, h₁₂.2.2.1.trans h₂₃.2.2.1,
    h₁₂.2.2.2.1.trans h₂₃.2.2.2.1, h₁₂.2.2.2.2.trans h₂₃.2.2.2.2⟩

/-- A typed point morphism between two carrier types tagged with `TypedSpace`s. -/
structure TypedMorphism (α β : Type*) where
  source : TypedSpace
  target : TypedSpace
  apply : α → β

/-- Identity morphism on a typed space. -/
def idMorphism (s : TypedSpace) (α : Type*) : TypedMorphism α α :=
  ⟨s, s, fun x => x⟩

/-- Sequential composition `f.then g` matching `Morphism.then`. -/
def compMorphism {α β γ : Type*} (f : TypedMorphism α β) (g : TypedMorphism β γ) :
    TypedMorphism α γ :=
  ⟨f.source, g.target, fun x => g.apply (f.apply x)⟩

theorem morphism_id_left {α β : Type*} (f : TypedMorphism α β) :
    compMorphism (idMorphism f.source α) f = f := rfl

theorem morphism_id_right {α β : Type*} (f : TypedMorphism α β) :
    compMorphism f (idMorphism f.target β) = f := rfl

theorem morphism_comp_assoc {α β γ δ : Type*}
    (f : TypedMorphism α β) (g : TypedMorphism β γ) (h : TypedMorphism γ δ) :
    compMorphism (compMorphism f g) h = compMorphism f (compMorphism g h) := rfl

/-- An invertible typed morphism carrying an explicit two-sided inverse. -/
structure InvertibleMorphism (α β : Type*) where
  fwd : TypedMorphism α β
  inv : TypedMorphism β α
  left_inv : ∀ x : α, inv.apply (fwd.apply x) = x
  right_inv : ∀ y : β, fwd.apply (inv.apply y) = y

/-- Composition of invertible morphisms `(f.then g)⁻¹ = g⁻¹.then f⁻¹` (`ComposeMorphism.inverse`). -/
def compInvertible {α β γ : Type*}
    (f : InvertibleMorphism α β) (g : InvertibleMorphism β γ) :
    InvertibleMorphism α γ where
  fwd := compMorphism f.fwd g.fwd
  inv := compMorphism g.inv f.inv
  left_inv x := by
    change f.inv.apply (g.inv.apply (g.fwd.apply (f.fwd.apply x))) = x
    rw [g.left_inv, f.left_inv]
  right_inv z := by
    change g.fwd.apply (f.fwd.apply (f.inv.apply (g.inv.apply z))) = z
    rw [f.right_inv, g.right_inv]

theorem compose_inverse_left {α β γ : Type*}
    (f : InvertibleMorphism α β) (g : InvertibleMorphism β γ) (x : α) :
    (compInvertible f g).inv.apply ((compInvertible f g).fwd.apply x) = x :=
  (compInvertible f g).left_inv x

theorem compose_inverse_right {α β γ : Type*}
    (f : InvertibleMorphism α β) (g : InvertibleMorphism β γ) (z : γ) :
    (compInvertible f g).fwd.apply ((compInvertible f g).inv.apply z) = z :=
  (compInvertible f g).right_inv z

/-- **Zero-Axiom Category Certification:** typed space compatibility is an equivalence, morphism
    composition is associative with two-sided identity, and composed inverses reverse order. -/
theorem measure_category_laws_zero_axiom {α β γ δ : Type*}
    (s : TypedSpace)
    (f : InvertibleMorphism α β) (g : InvertibleMorphism β γ) (h : TypedMorphism γ δ) :
    spaceCompatible s s ∧
      compMorphism (compMorphism f.fwd g.fwd) h = compMorphism f.fwd (compMorphism g.fwd h) ∧
      (∀ x : α, (compInvertible f g).inv.apply ((compInvertible f g).fwd.apply x) = x) ∧
      (∀ z : γ, (compInvertible f g).fwd.apply ((compInvertible f g).inv.apply z) = z) :=
  ⟨spaceCompatible_refl s, morphism_comp_assoc f.fwd g.fwd h,
    compose_inverse_left f g, compose_inverse_right f g⟩

/-! ## Section 2: Invertible Affine / Orthogonal Transport & Chain-Rule Log-Det Jacobian -/

noncomputable section

/-- Affine map `x ↦ A x + b`. -/
def affineMap {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (b : Fin d → ℝ) (x : Fin d → ℝ) :
    Fin d → ℝ :=
  A.mulVec x + b

theorem affine_inverse_left {d : ℕ} (A Ainv : Matrix (Fin d) (Fin d) ℝ) (b : Fin d → ℝ)
    (hL : Ainv * A = 1) (x : Fin d → ℝ) :
    affineMap Ainv (-(Ainv.mulVec b)) (affineMap A b x) = x := by
  unfold affineMap
  rw [mulVec_add, mulVec_mulVec, hL, one_mulVec]
  ext i
  simp

theorem affine_inverse_right {d : ℕ} (A Ainv : Matrix (Fin d) (Fin d) ℝ) (b : Fin d → ℝ)
    (hR : A * Ainv = 1) (y : Fin d → ℝ) :
    affineMap A b (affineMap Ainv (-(Ainv.mulVec b)) y) = y := by
  unfold affineMap
  rw [mulVec_add, mulVec_neg, mulVec_mulVec, mulVec_mulVec, hR, one_mulVec, one_mulVec]
  ext i
  simp

/-- **Chain Rule for Invertible Morphism Log-Det Jacobians (`ComposeMorphism.log_det_jacobian`):**
    `log |det (B * A)| = log |det B| + log |det A|` whenever `det A ≠ 0` and `det B ≠ 0`. -/
theorem compose_log_abs_det_add {d : ℕ} (A B : Matrix (Fin d) (Fin d) ℝ)
    (hA : A.det ≠ 0) (hB : B.det ≠ 0) :
    Real.log |(B * A).det| = Real.log |B.det| + Real.log |A.det| := by
  rw [Matrix.det_mul, abs_mul]
  exact Real.log_mul (abs_ne_zero.mpr hB) (abs_ne_zero.mpr hA)

/-- **Orthogonal Jacobian Preservation (`OrthogonalMorphism.log_det_jacobian`):**
    for any orthogonal matrix `Qᵀ Q = I`, `|det Q| = 1` and `log |det Q| = 0`. -/
theorem orthogonal_log_abs_det_zero {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) :
    |Q.det| = 1 ∧ Real.log |Q.det| = 0 := by
  have hsq : Q.det * Q.det = 1 := by
    have hdet := congrArg Matrix.det hQ
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at hdet
    exact hdet
  have habs : |Q.det| = 1 := by
    have h1 : |Q.det| * |Q.det| = 1 := by rw [← abs_mul, hsq, abs_one]
    have hnn : 0 ≤ |Q.det| := abs_nonneg Q.det
    nlinarith
  exact ⟨habs, by rw [habs, Real.log_one]⟩

/-- Empirical mean commutes with affine pushforward when particle weights sum to `1`. -/
theorem affine_mean_linearity {N d : ℕ}
    (w : Fin N → ℝ) (hw : ∑ i : Fin N, w i = 1)
    (x : Fin N → Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (b : Fin d → ℝ) :
    (fun j => ∑ i : Fin N, w i * affineMap A b (x i) j) =
      affineMap A b (fun k => ∑ i : Fin N, w i * x i k) := by
  ext j
  unfold affineMap
  simp only [Pi.add_apply, mulVec, dotProduct]
  calc
    ∑ i : Fin N, w i * ((∑ k : Fin d, A j k * x i k) + b j)
        = (∑ i : Fin N, w i * ∑ k : Fin d, A j k * x i k) + (∑ i : Fin N, w i * b j) := by
          simp only [mul_add, Finset.sum_add_distrib]
    _ = (∑ i : Fin N, ∑ k : Fin d, A j k * (w i * x i k)) + (∑ i : Fin N, w i) * b j := by
          congr 1
          · refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun k _ => by ring
          · rw [← Finset.sum_mul]
    _ = (∑ k : Fin d, A j k * ∑ i : Fin N, w i * x i k) + b j := by
          rw [hw, one_mul, Finset.sum_comm]
          congr 1
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [← Finset.mul_sum]

/-- Axis-wise interval transport scales interval width by `|a|` regardless of sign or translation. -/
theorem scaled_axis_bounds_width (l h a b : ℝ) (hlh : l ≤ h) :
    max (a * l + b) (a * h + b) - min (a * l + b) (a * h + b) = |a| * (h - l) := by
  rcases le_total 0 a with ha | ha
  · have hle : a * l + b ≤ a * h + b := by nlinarith
    rw [max_eq_right hle, min_eq_left hle, abs_of_nonneg ha]
    ring
  · have hle : a * h + b ≤ a * l + b := by nlinarith
    rw [max_eq_left hle, min_eq_right hle, abs_of_nonpos ha]
    ring

/-! ## Section 3: Conditioning, Bayes Renormalization, Idempotence & Student-`t` Envelope -/

/-- Renormalized mixture conditioning weights lie in `[0, 1]` and sum to `1`. -/
theorem mixture_conditioning_weights_sum_one {K : ℕ}
    (w s : Fin K → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hs : ∀ i, 0 ≤ s i)
    (hZ : 0 < ∑ i : Fin K, w i * s i) :
    (∀ i, 0 ≤ (w i * s i) / (∑ j : Fin K, w j * s j)) ∧
      (∀ i, (w i * s i) / (∑ j : Fin K, w j * s j) ≤ 1) ∧
      (∑ i : Fin K, (w i * s i) / (∑ j : Fin K, w j * s j) = 1) := by
  set Z := ∑ j : Fin K, w j * s j
  have hterm : ∀ i, 0 ≤ w i * s i := fun i => mul_nonneg (hw i) (hs i)
  refine ⟨fun i => div_nonneg (hterm i) hZ.le, fun i => ?_, ?_⟩
  · rw [div_le_one hZ]
    exact Finset.single_le_sum (f := fun j => w j * s j) (fun j _ => hterm j) (Finset.mem_univ i)
  · rw [← Finset.sum_div, div_self hZ.ne']

/-- Log-max shift stabilization (`ℓ_i - M` in `_condition_mixture`) leaves normalized softmax
    conditioning weights identically invariant. -/
theorem mixture_conditioning_log_shift_invariant {K : ℕ}
    (ℓ : Fin K → ℝ) (M : ℝ) (i : Fin K) :
    Real.exp (ℓ i - M) / (∑ j : Fin K, Real.exp (ℓ j - M)) =
      Real.exp (ℓ i) / (∑ j : Fin K, Real.exp (ℓ j)) := by
  have hexp : ∀ j : Fin K, Real.exp (ℓ j - M) = Real.exp (-M) * Real.exp (ℓ j) := fun j => by
    rw [sub_eq_add_neg, add_comm, Real.exp_add]
  simp only [hexp, ← Finset.mul_sum]
  exact mul_div_mul_left _ _ (Real.exp_ne_zero (-M))

/-- Intersecting a support box `[l, h]` with `[a, b]` twice is idempotent. -/
theorem box_conditioning_idempotent (l h a b : ℝ) :
    max a (max a l) = max a l ∧ min b (min b h) = min b h :=
  ⟨by rw [← max_assoc, max_self], by rw [← min_assoc, min_self]⟩

/-- **Exact Student-`t` Log-Convex Power-Law Rejection Envelope (`_sample_1d_pos_student_t`):**
    For every `ν > 0` and every `0 < a ≤ t`, letting `γ = (ν + 1) * a² / (ν + a²)`,
    the unnormalized Student-`t` density is globally upper-bounded by the power-law envelope
    `(1 + t² / ν)^(-(ν + 1) / 2) ≤ (1 + a² / ν)^(-(ν + 1) / 2) * (t / a)^(-γ)`,
    with exact equality at `t = a`. Proved from weighted AM-GM. -/
theorem student_t_log_convex_envelope (ν a t : ℝ) (hν : 0 < ν) (ha : 0 < a) (hat : a ≤ t) :
    (1 + t ^ 2 / ν) ^ (-((ν + 1) / 2)) ≤
      (1 + a ^ 2 / ν) ^ (-((ν + 1) / 2)) * (t / a) ^ (-((ν + 1) * a ^ 2 / (ν + a ^ 2))) := by
  have ht : 0 < t := lt_of_lt_of_le ha hat
  have hu : 0 < a ^ 2 / ν := div_pos (sq_pos_of_pos ha) hν
  have h1u : 0 < 1 + a ^ 2 / ν := by linarith
  have h1t : 0 < 1 + t ^ 2 / ν := by positivity
  have hta : 0 < t / a := div_pos ht ha
  have hx : 0 < (t / a) ^ 2 := sq_pos_of_pos hta
  have hνa : 0 < ν + a ^ 2 := by positivity
  set w₁ : ℝ := 1 / (1 + a ^ 2 / ν)
  set w₂ : ℝ := (a ^ 2 / ν) / (1 + a ^ 2 / ν)
  have hw₁ : 0 ≤ w₁ := by positivity
  have hw₂ : 0 ≤ w₂ := by positivity
  have hsum : w₁ + w₂ = 1 := by
    dsimp only [w₁, w₂]
    field_simp [h1u.ne']
  -- Weighted AM-GM: 1^w₁ * ((t/a)^2)^w₂ ≤ w₁ * 1 + w₂ * (t/a)^2 = (1 + t^2/ν) / (1 + a^2/ν)
  have hamgm : (1 : ℝ) ^ w₁ * ((t / a) ^ 2) ^ w₂ ≤ w₁ * 1 + w₂ * (t / a) ^ 2 :=
    Real.geom_mean_le_arith_mean2_weighted hw₁ hw₂ zero_le_one hx.le hsum
  have hrhs_eq : w₁ * 1 + w₂ * (t / a) ^ 2 = (1 + t ^ 2 / ν) / (1 + a ^ 2 / ν) := by
    dsimp only [w₁, w₂]
    field_simp [h1u.ne', hν.ne', ha.ne']
  have hlhs_eq : (1 : ℝ) ^ w₁ * ((t / a) ^ 2) ^ w₂ = (t / a) ^ (2 * w₂) := by
    rw [Real.one_rpow, one_mul, ← Real.rpow_natCast (t / a) 2, ← Real.rpow_mul hta.le]
    norm_num
  have hcore : (t / a) ^ (2 * w₂) ≤ (1 + t ^ 2 / ν) / (1 + a ^ 2 / ν) := by
    rwa [hlhs_eq, hrhs_eq] at hamgm
  -- Raise both positive sides to the negative power -((ν + 1) / 2)
  have hexp_pos : 0 < (ν + 1) / 2 := by linarith
  have hcore_pos : 0 < (t / a) ^ (2 * w₂) := Real.rpow_pos_of_pos hta _
  have hratio_pos : 0 < (1 + t ^ 2 / ν) / (1 + a ^ 2 / ν) := div_pos h1t h1u
  have hpow : ((1 + t ^ 2 / ν) / (1 + a ^ 2 / ν)) ^ (-((ν + 1) / 2)) ≤
      ((t / a) ^ (2 * w₂)) ^ (-((ν + 1) / 2)) := by
    rw [Real.rpow_neg hratio_pos.le, Real.rpow_neg hcore_pos.le]
    exact inv_anti₀ (Real.rpow_pos_of_pos hcore_pos _)
      (Real.rpow_le_rpow hcore_pos.le hcore hexp_pos.le)
  have hdiv_rpow :
      ((1 + t ^ 2 / ν) / (1 + a ^ 2 / ν)) ^ (-((ν + 1) / 2)) =
        (1 + t ^ 2 / ν) ^ (-((ν + 1) / 2)) / (1 + a ^ 2 / ν) ^ (-((ν + 1) / 2)) :=
    Real.div_rpow h1t.le h1u.le _
  have hgamma_eq : 2 * w₂ * (-((ν + 1) / 2)) = -((ν + 1) * a ^ 2 / (ν + a ^ 2)) := by
    dsimp only [w₂]
    field_simp [hν.ne', h1u.ne', hνa.ne']
  rw [hdiv_rpow, ← Real.rpow_mul hta.le, hgamma_eq] at hpow
  have hden_pos : 0 < (1 + a ^ 2 / ν) ^ (-((ν + 1) / 2)) := Real.rpow_pos_of_pos h1u _
  have hmul := (div_le_iff₀ hden_pos).mp hpow
  linarith [hmul, mul_comm ((t / a) ^ (-((ν + 1) * a ^ 2 / (ν + a ^ 2))))
    ((1 + a ^ 2 / ν) ^ (-((ν + 1) / 2)))]

/-! ## Section 4: Generalized Shannon Information, Gibbs' Inequality & Mixed-Measure Additivity -/

/-- Base-2 logarithm `log₂(x) = ln(x) / ln(2)`. -/
def log2 (x : ℝ) : ℝ := Real.log x / Real.log 2

/-- Discrete Shannon entropy in bits: `-∑_i p_i log₂(p_i)` (with `0 * log₂ 0 = 0`). -/
def shannonEntropyBits {n : ℕ} (p : Fin n → ℝ) : ℝ :=
  -∑ i : Fin n, p i * log2 (p i)

/-- Discrete KL divergence in bits: `∑_i p_i log₂(p_i / q_i)`. -/
def klBitsDiscrete {n : ℕ} (p q : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, p i * log2 (p i / q i)

/-- Binary Shannon entropy `H₂(α) = -α log₂ α - (1 - α) log₂(1 - α)`. -/
def binaryEntropyBits (α : ℝ) : ℝ :=
  -(α * log2 α + (1 - α) * log2 (1 - α))

/-- Bernoulli KL divergence `D_KL(Bern(α) ‖ Bern(β))` in bits. -/
def bernoulliKLBits (α β : ℝ) : ℝ :=
  α * log2 (α / β) + (1 - α) * log2 ((1 - α) / (1 - β))

private theorem log2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)

/-- **Gibbs' Inequality (`kl_divergence_bits`):** for any finite distributions `p, q` (`p_i ≥ 0`,
    `q_i > 0`, `∑ p_i = ∑ q_i = 1`), `D_KL(p ‖ q) ≥ 0`. -/
theorem kl_bits_discrete_nonneg {n : ℕ} (p q : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 < q i)
    (hsum_p : ∑ i : Fin n, p i = 1) (hsum_q : ∑ i : Fin n, q i = 1) :
    0 ≤ klBitsDiscrete p q := by
  unfold klBitsDiscrete log2
  simp only [← mul_div_assoc]
  rw [← Finset.sum_div]
  have hnum : 0 ≤ ∑ i : Fin n, p i * Real.log (p i / q i) := by
    have hterm : ∀ i : Fin n, p i - q i ≤ p i * Real.log (p i / q i) := by
      intro i
      rcases eq_or_lt_of_le (hp i) with h0 | hpos
      · rw [← h0, zero_mul, zero_sub]
        linarith [hq i]
      · have hlog : Real.log (q i / p i) ≤ q i / p i - 1 :=
          Real.log_le_sub_one_of_pos (div_pos (hq i) hpos)
        have hneg : Real.log (q i / p i) = -Real.log (p i / q i) := by
          rw [Real.log_div (hq i).ne' hpos.ne', Real.log_div hpos.ne' (hq i).ne']
          ring
        rw [hneg] at hlog
        have hmul := mul_le_mul_of_nonneg_left hlog hpos.le
        have hcancel : p i * (q i / p i - 1) = q i - p i := by field_simp [hpos.ne']
        linarith
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hterm i)
    rw [Finset.sum_sub_distrib, hsum_p, hsum_q, sub_self] at hsum
    exact hsum
  exact div_nonneg hnum log2_pos.le

/-- Self-KL divergence of any discrete distribution is identically `0`. -/
theorem kl_bits_discrete_self_zero {n : ℕ} (p : Fin n → ℝ) :
    klBitsDiscrete p p = 0 := by
  unfold klBitsDiscrete log2
  refine Finset.sum_eq_zero fun i _ => ?_
  by_cases h : p i = 0
  · simp [h]
  · rw [div_self h, Real.log_one, zero_div, mul_zero]

/-- Discrete Shannon entropy is non-negative (`H(p) ≥ 0`). -/
theorem shannon_entropy_bits_nonneg {n : ℕ} (p : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : Fin n, p i = 1) :
    0 ≤ shannonEntropyBits p := by
  unfold shannonEntropyBits log2
  have hle1 : ∀ i : Fin n, p i ≤ 1 := fun i => by
    have := Finset.single_le_sum (f := p) (fun j _ => hp j) (Finset.mem_univ i)
    linarith
  have hsum_nonpos : ∑ i : Fin n, p i * (Real.log (p i) / Real.log 2) ≤ 0 := by
    refine Finset.sum_nonpos fun i _ => ?_
    rcases eq_or_lt_of_le (hp i) with h0 | hpos
    · rw [← h0, zero_mul]
    · have hlog : Real.log (p i) ≤ 0 := Real.log_nonpos hpos.le (hle1 i)
      exact mul_nonpos_of_nonneg_of_nonpos hpos.le (div_nonpos_of_nonpos_of_nonneg hlog log2_pos.le)
  linarith

/-- Discrete Shannon entropy is upper-bounded by `log₂ n` (via Gibbs against Uniform). -/
theorem shannon_entropy_bits_le_log2_card {n : ℕ} (hn : 0 < n) (p : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : Fin n, p i = 1) :
    shannonEntropyBits p ≤ log2 (n : ℝ) := by
  have hnR : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  let u : Fin n → ℝ := fun _ => (1 : ℝ) / (n : ℝ)
  have hu_pos : ∀ i, 0 < u i := fun _ => div_pos one_pos hnR
  have hu_sum : ∑ i : Fin n, u i = 1 := by
    simp [u, hnR.ne']
  have hkl : 0 ≤ klBitsDiscrete p u := kl_bits_discrete_nonneg p u hp hu_pos hsum hu_sum
  have hident : klBitsDiscrete p u = log2 (n : ℝ) - shannonEntropyBits p := by
    unfold klBitsDiscrete shannonEntropyBits log2 u
    have hterm : ∀ i : Fin n,
        p i * (Real.log (p i / (1 / (n : ℝ))) / Real.log 2) =
          p i * (Real.log (p i) / Real.log 2) + p i * (Real.log (n : ℝ) / Real.log 2) := by
      intro i
      rcases eq_or_lt_of_le (hp i) with h0 | hpos
      · simp [← h0]
      · have hdiv : p i / (1 / (n : ℝ)) = p i * (n : ℝ) := by field_simp [hnR.ne']
        rw [hdiv, Real.log_mul hpos.ne' hnR.ne']
        ring
    simp only [hterm, Finset.sum_add_distrib, ← Finset.sum_mul, hsum, one_mul]
    ring
  linarith

/-- Dirac point masses have exactly `0` bits of Shannon entropy. -/
theorem shannon_entropy_dirac_zero {n : ℕ} (k : Fin n) :
    shannonEntropyBits (fun i : Fin n => if i = k then (1 : ℝ) else 0) = 0 := by
  unfold shannonEntropyBits log2
  have hterm : ∀ i : Fin n,
      (if i = k then (1 : ℝ) else 0) * (Real.log (if i = k then (1 : ℝ) else 0) / Real.log 2) = 0 := by
    intro i
    by_cases h : i = k <;> simp [h]
  simp [hterm]

/-- Binary mixing entropy `H₂(α)` is strictly positive on `(0, 1)` and bounded above by `1`. -/
theorem binary_entropy_bits_pos_and_le_one (α : ℝ) (h0 : 0 < α) (h1 : α < 1) :
    0 < binaryEntropyBits α ∧ binaryEntropyBits α ≤ 1 := by
  have h1α : 0 < 1 - α := by linarith
  constructor
  · unfold binaryEntropyBits log2
    have hlogα : Real.log α < 0 := Real.log_neg h0 h1
    have hlog1α : Real.log (1 - α) < 0 := Real.log_neg h1α (by linarith)
    have ht1 : α * (Real.log α / Real.log 2) < 0 :=
      mul_neg_of_pos_of_neg h0 (div_neg_of_neg_of_pos hlogα log2_pos)
    have ht2 : (1 - α) * (Real.log (1 - α) / Real.log 2) < 0 :=
      mul_neg_of_pos_of_neg h1α (div_neg_of_neg_of_pos hlog1α log2_pos)
    linarith
  · let p : Fin 2 → ℝ := ![α, 1 - α]
    have hp : ∀ i, 0 ≤ p i := fun i => by fin_cases i <;> simp [p] <;> linarith
    have hsum : ∑ i : Fin 2, p i = 1 := by simp [Fin.sum_univ_two, p]
    have hle := shannon_entropy_bits_le_log2_card (by norm_num : 0 < 2) p hp hsum
    have hpeq : shannonEntropyBits p = binaryEntropyBits α := by
      unfold shannonEntropyBits binaryEntropyBits
      simp [Fin.sum_univ_two, p]
    have hlog2 : log2 ((2 : ℕ) : ℝ) = 1 := by
      unfold log2
      norm_num [div_self log2_pos.ne']
    linarith

/-- **Mixed-Measure Radon–Nikodym Entropy Strictly Exceeds the Naive Convex Combination:**
    for `α ∈ (0, 1)`, adding `H₂(α)` strictly increases `α H_atom + (1 - α) h_cont`. -/
theorem mixed_measure_entropy_strictly_gt_convex_comb (α h_atom h_cont : ℝ)
    (h0 : 0 < α) (h1 : α < 1) :
    α * h_atom + (1 - α) * h_cont <
      binaryEntropyBits α + α * h_atom + (1 - α) * h_cont := by
  linarith [(binary_entropy_bits_pos_and_le_one α h0 h1).1]

/-- **Mixed-Measure Radon–Nikodym KL Non-Negativity (`_mixed_kl_bits`):**
    for `α, β ∈ (0, 1)` and non-negative component divergences `kl_atom, kl_cont ≥ 0`,
    `D_KL(μ ‖ ν) = D_KL(Bern(α) ‖ Bern(β)) + α kl_atom + (1 - α) kl_cont ≥ 0`. -/
theorem mixed_measure_kl_nonneg (α β kl_atom kl_cont : ℝ)
    (hα0 : 0 < α) (hα1 : α < 1) (hβ0 : 0 < β) (hβ1 : β < 1)
    (ha : 0 ≤ kl_atom) (hc : 0 ≤ kl_cont) :
    0 ≤ bernoulliKLBits α β + α * kl_atom + (1 - α) * kl_cont := by
  let p : Fin 2 → ℝ := ![α, 1 - α]
  let q : Fin 2 → ℝ := ![β, 1 - β]
  have hp : ∀ i, 0 ≤ p i := fun i => by fin_cases i <;> simp [p] <;> linarith
  have hq : ∀ i, 0 < q i := fun i => by fin_cases i <;> simp [q] <;> linarith
  have hsp : ∑ i : Fin 2, p i = 1 := by simp [Fin.sum_univ_two, p]
  have hsq : ∑ i : Fin 2, q i = 1 := by simp [Fin.sum_univ_two, q]
  have hbern : 0 ≤ bernoulliKLBits α β := by
    have hkl := kl_bits_discrete_nonneg p q hp hq hsp hsq
    have heq : klBitsDiscrete p q = bernoulliKLBits α β := by
      unfold klBitsDiscrete bernoulliKLBits
      simp [Fin.sum_univ_two, p, q]
    linarith
  have h1 : 0 ≤ α * kl_atom := mul_nonneg hα0.le ha
  have h2 : 0 ≤ (1 - α) * kl_cont := mul_nonneg (by linarith) hc
  linarith

/-- Uniform differential entropy is invariant under translation `[a, b] ↦ [a + c, b + c]`. -/
theorem uniform_entropy_translation_invariant (a b c : ℝ) :
    log2 ((b + c) - (a + c)) = log2 (b - a) := by
  congr 1
  ring

/-- Uniform KL divergence `log₂((r₁ - r₀) / (l₁ - l₀))` is non-negative when `[l₀, l₁] ⊆ [r₀, r₁]`. -/
theorem uniform_kl_nonneg (l₀ l₁ r₀ r₁ : ℝ)
    (hl : l₀ < l₁) (hlo : r₀ ≤ l₀) (hhi : l₁ ≤ r₁) :
    0 ≤ log2 ((r₁ - r₀) / (l₁ - l₀)) := by
  unfold log2
  have hlw : 0 < l₁ - l₀ := by linarith
  have hrw : l₁ - l₀ ≤ r₁ - r₀ := by linarith
  have hge1 : 1 ≤ (r₁ - r₀) / (l₁ - l₀) := (one_le_div hlw).mpr hrw
  exact div_nonneg (Real.log_nonneg hge1) log2_pos.le

/-- Closed-form 1D Gaussian KL divergence in bits matching `_gaussian_kl_bits`. -/
def gaussianKLBits (μ_p σ_p μ_q σ_q : ℝ) : ℝ :=
  log2 (σ_q / σ_p) + ((σ_p ^ 2 + (μ_p - μ_q) ^ 2) / (2 * σ_q ^ 2) - 1 / 2) / Real.log 2

/-- **Closed-Form Gaussian KL Non-Negativity (`_gaussian_kl_bits`):**
    for all `σ_p > 0, σ_q > 0`, `D_KL(N(μ_p, σ_p²) ‖ N(μ_q, σ_q²)) ≥ 0`. -/
theorem gaussian_kl_bits_nonneg (μ_p σ_p μ_q σ_q : ℝ) (hp : 0 < σ_p) (hq : 0 < σ_q) :
    0 ≤ gaussianKLBits μ_p σ_p μ_q σ_q := by
  unfold gaussianKLBits log2
  have hratio : 0 < (σ_p / σ_q) ^ 2 := sq_pos_of_pos (div_pos hp hq)
  have hlog : Real.log ((σ_p / σ_q) ^ 2) ≤ (σ_p / σ_q) ^ 2 - 1 :=
    Real.log_le_sub_one_of_pos hratio
  have hlog_eq : Real.log ((σ_p / σ_q) ^ 2) = -(2 * Real.log (σ_q / σ_p)) := by
    rw [Real.log_pow, Real.log_div hp.ne' hq.ne', Real.log_div hq.ne' hp.ne']
    push_cast
    ring
  rw [hlog_eq] at hlog
  have hnum : 0 ≤ Real.log (σ_q / σ_p) + ((σ_p ^ 2 + (μ_p - μ_q) ^ 2) / (2 * σ_q ^ 2) - 1 / 2) := by
    have hmean : 0 ≤ (μ_p - μ_q) ^ 2 / (2 * σ_q ^ 2) := by positivity
    have hvar : (σ_p / σ_q) ^ 2 - 1 = 2 * (σ_p ^ 2 / (2 * σ_q ^ 2) - 1 / 2) := by
      field_simp [hq.ne']
    have hsplit : (σ_p ^ 2 + (μ_p - μ_q) ^ 2) / (2 * σ_q ^ 2) - 1 / 2 =
        (σ_p ^ 2 / (2 * σ_q ^ 2) - 1 / 2) + (μ_p - μ_q) ^ 2 / (2 * σ_q ^ 2) := by
      field_simp [hq.ne']
      ring
    linarith
  have hcombine :
      Real.log (σ_q / σ_p) / Real.log 2 +
          ((σ_p ^ 2 + (μ_p - μ_q) ^ 2) / (2 * σ_q ^ 2) - 1 / 2) / Real.log 2 =
        (Real.log (σ_q / σ_p) + ((σ_p ^ 2 + (μ_p - μ_q) ^ 2) / (2 * σ_q ^ 2) - 1 / 2)) / Real.log 2 := by
    ring
  rw [hcombine]
  exact div_nonneg hnum log2_pos.le

/-- Self-KL divergence of any Gaussian is identically `0`. -/
theorem gaussian_kl_bits_self_zero (μ σ : ℝ) (hσ : 0 < σ) :
    gaussianKLBits μ σ μ σ = 0 := by
  unfold gaussianKLBits log2
  rw [div_self hσ.ne', Real.log_one, zero_div, zero_add, sub_self]
  have hne : 2 * σ ^ 2 ≠ 0 := by positivity
  have hhalf : (σ ^ 2 + 0 ^ 2) / (2 * σ ^ 2) = 1 / 2 := by
    field_simp [hne]
    ring
  rw [hhalf, sub_self, zero_div]

/-- Student-`t` scale reflection `σ ↦ -σ` preserves `log |σ|` and differential entropy. -/
theorem student_t_scale_reflection_invariant (σ : ℝ) :
    Real.log |-σ| = Real.log |σ| := by
  rw [abs_neg]

/-- Discrete mutual information in bits: `I(X; Y) = ∑_{x,y} p(x,y) log₂(p(x,y) / (p_X(x) p_Y(y)))`. -/
def mutualInfoBits {m n : ℕ} (p : Fin m → Fin n → ℝ) : ℝ :=
  ∑ x : Fin m, ∑ y : Fin n,
    p x y * log2 (p x y / ((∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y)))

/-- **Non-Negativity of Discrete Mutual Information (`mutual_information_bits` / `_row_mutual_information`):**
    for any joint probability table `p(x, y) ≥ 0` with strictly positive marginals and total mass `1`,
    `I(X; Y) ≥ 0`. -/
theorem mutual_information_bits_nonneg {m n : ℕ} (p : Fin m → Fin n → ℝ)
    (hp : ∀ x y, 0 ≤ p x y)
    (hsum : ∑ x : Fin m, ∑ y : Fin n, p x y = 1)
    (hmx : ∀ x, 0 < ∑ y : Fin n, p x y)
    (hmy : ∀ y, 0 < ∑ x : Fin m, p x y) :
    0 ≤ mutualInfoBits p := by
  unfold mutualInfoBits log2
  have hterm : ∀ x : Fin m, ∀ y : Fin n,
      p x y - (∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y) ≤
        p x y * Real.log (p x y / ((∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y))) := by
    intro x y
    set qxy := (∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y)
    have hq : 0 < qxy := mul_pos (hmx x) (hmy y)
    rcases eq_or_lt_of_le (hp x y) with h0 | hpos
    · rw [← h0, zero_mul, zero_sub]
      linarith
    · have hlog : Real.log (qxy / p x y) ≤ qxy / p x y - 1 :=
        Real.log_le_sub_one_of_pos (div_pos hq hpos)
      have hneg : Real.log (qxy / p x y) = -Real.log (p x y / qxy) := by
        rw [Real.log_div hq.ne' hpos.ne', Real.log_div hpos.ne' hq.ne']
        ring
      rw [hneg] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog hpos.le
      have hcancel : p x y * (qxy / p x y - 1) = qxy - p x y := by field_simp [hpos.ne']
      linarith
  have hprod_sum :
      ∑ x : Fin m, ∑ y : Fin n, (∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y) = 1 := by
    calc
      ∑ x : Fin m, ∑ y : Fin n, (∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y)
          = (∑ x : Fin m, ∑ y' : Fin n, p x y') * (∑ y : Fin n, ∑ x' : Fin m, p x' y) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun x _ => ?_
            rw [← Finset.mul_sum]
      _ = 1 * 1 := by rw [hsum, Finset.sum_comm, hsum]
      _ = 1 := one_mul 1
  have hsum_num :
      0 ≤ ∑ x : Fin m, ∑ y : Fin n,
        p x y * Real.log (p x y / ((∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y))) := by
    have hle := Finset.sum_le_sum (s := Finset.univ) fun x _ =>
      Finset.sum_le_sum (s := Finset.univ) fun y _ => hterm x y
    simp only [Finset.sum_sub_distrib] at hle
    rw [hsum, hprod_sum, sub_self] at hle
    exact hle
  have hpull :
      (∑ x : Fin m, ∑ y : Fin n,
        p x y * (Real.log (p x y / ((∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y))) / Real.log 2)) =
      (∑ x : Fin m, ∑ y : Fin n,
        p x y * Real.log (p x y / ((∑ y' : Fin n, p x y') * (∑ x' : Fin m, p x' y)))) / Real.log 2 := by
    simp only [← mul_div_assoc]
    simp_rw [← Finset.sum_div]
  rw [hpull]
  exact div_nonneg hsum_num log2_pos.le

end

/-! ## Section 5: Causal Prefix Forecasting Zero-Lookahead (`INV-007`, Constructive Zero Axioms) -/

/-- Structural helper for causal per-row prefix forecasting: accumulates the past prefix `acc`
    so row `i` sees strictly `rows.take (i + 1)`. -/
def causalPrefixForecastAux {α β : Type*} (F : List α → β) : List α → List α → List β
  | _, [] => []
  | acc, x :: xs =>
      let next := acc ++ [x]
      F next :: causalPrefixForecastAux F next xs

/-- Causal per-row prefix forecaster matching `generalized_table.py`'s `ValueKind.FUTURE`:
    row `i` receives `F (rows.take (i + 1))`. -/
def causalPrefixForecast {α β : Type*} (F : List α → β) (rows : List α) : List β :=
  causalPrefixForecastAux F [] rows

/-- Total constructive list indexing (`0`-based) without `Decidable`/`propext`. -/
def listAt? {β : Type*} : List β → Nat → Option β
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, i + 1 => listAt? xs i

private theorem causalPrefixForecastAux_zero_lookahead {α β : Type*}
    (F : List α → β) :
    ∀ (i : Nat) (acc rows₁ rows₂ : List α),
      rows₁.take (i + 1) = rows₂.take (i + 1) →
      listAt? (causalPrefixForecastAux F acc rows₁) i =
        listAt? (causalPrefixForecastAux F acc rows₂) i
  | 0, _, [], [], _ => rfl
  | 0, acc, _ :: _, _ :: _, h => by
      injection h with hxy _
      exact congrArg (fun v => Option.some (F (acc ++ [v]))) hxy
  | 0, _, [], _ :: _, h => by cases h
  | 0, _, _ :: _, [], h => by cases h
  | _ + 1, _, [], [], _ => rfl
  | i + 1, acc, x :: xs, _ :: ys, h => by
      injection h with hxy htail
      subst hxy
      exact causalPrefixForecastAux_zero_lookahead F i (acc ++ [x]) xs ys htail
  | _ + 1, _, [], _ :: _, h => by cases h
  | _ + 1, _, _ :: _, [], h => by cases h

/-- **Zero-Axiom Causal Prefix Forecasting (`INV-007`):**
    If two tables agree on their first `i + 1` rows (`rows₁.take (i + 1) = rows₂.take (i + 1)`),
    then row `i` of `causalPrefixForecast F` is identically equal — completely independent of any
    future rows `> i`. Depends on **zero axioms**. -/
theorem causal_prefix_forecast_zero_lookahead {α β : Type*}
    (F : List α → β) (rows₁ rows₂ : List α) (i : Nat)
    (hprefix : rows₁.take (i + 1) = rows₂.take (i + 1)) :
    listAt? (causalPrefixForecast F rows₁) i = listAt? (causalPrefixForecast F rows₂) i :=
  causalPrefixForecastAux_zero_lookahead F i [] rows₁ rows₂ hprefix

/-! ## Section 6: Memory-Safe Pairwise Distance Identity (`INV-014`) -/

noncomputable section

/-- **Pairwise Squared Distance Identity (`_pairwise_sq_dists` in `rbf_mmd`):**
    `‖x - y‖₂² = ‖x‖₂² + ‖y‖₂² - 2 ⟨x, y⟩ ≥ 0`, enabling `O(n²)` Gram computation without
    materializing an `(n, n, d)` 3D difference tensor. -/
theorem rbf_mmd_sq_dist_identity {d : ℕ} (x y : Fin d → ℝ) :
    sqNorm (x - y) = sqNorm x + sqNorm y - 2 * dotProduct x y ∧ 0 ≤ sqNorm (x - y) := by
  refine ⟨?_, ?_⟩
  · unfold sqNorm dotProduct
    have hpt : ∀ i : Fin d, (x i - y i) * (x i - y i) = x i * x i + y i * y i - 2 * (x i * y i) := by
      intro i; ring
    simp only [Pi.sub_apply, hpt]
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  · unfold sqNorm dotProduct
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i - y i)

end

end TailFlow
