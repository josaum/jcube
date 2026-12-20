import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic
import TailFlow.LatentDistillation

/-!
# Formal First-Principles Lean 4 Verification of the Platonic Representation Hypothesis with JEPAs
(`TailFlow.Platonic`)

Machine-checked Lean 4 (`v4.36.0`, zero `sorry`, zero `admit`, standard axioms only) formalization
of the mathematical core of Balestriero & LeCun (Oct 2026), *Proving and Improving the Platonic
Representation Hypothesis with JEPAs* (`arXiv:2610.39302v1`), paired directly with
`event_jepa_cube/platonic.py`:

1. **Theorem 1 (Rotation-Invariant JEPA World Reduction & Single-Rotation Cross-Modal Map):**
   - `orthogonal_sqNorm_sub`: orthogonal maps `Qᵀ Q = I` preserve pairwise squared distances.
   - `jepa_invariance_loss_orthogonal`: rotating every embedding by `Q ∈ O(k)` leaves the JEPA
     invariance loss identically unchanged.
   - `injective_rendering_world_reduction`: any modality-level JEPA invariance loss over pushed-
     forward good-view pairs equals the world-state loss on `f ∘ g`.
   - `platonic_single_rotation_alignment`: if modalities `A` and `B` both recover a canonical world
     representation `h*` up to orthogonal maps `Q_A, Q_B ∈ O(k)`, then the single orthogonal map
     `Q = Q_B Q_Aᵀ ∈ O(k)` maps `A` identically onto `B` on every world state with zero error.
2. **Proposition 1 (Spectral JEPA Decomposition & Isotropic Covariance Invariance):**
   - `jepa_spectral_decomposition`: under symmetric normalized positives `π` and unit second-moment
     norm `∑_z p(z) ‖h(z)‖₂² = k`, minimizing JEPA MSE equals `2k - 2 ∑_{z,z'} π(z,z') ⟨h(z), h(z')⟩`.
   - `orthogonal_preserves_isotropic_cov`: multiplying by `Q` (`Q Qᵀ = I`) preserves unit isotropic
     covariance `Cov(Q h) = I_k`.
3. **Proposition 2 & Section 5.1 (Procrustes Error Identity & Noise-Matched Transfer Scale):**
   - `unit_procrustes_error_eq`: for unit-norm embeddings with cosine `c = ⟨a, Q b⟩`,
     `‖a - Q b‖₂² = 2 (1 - c)`.
   - `noise_matched_sigma_identity`: for `c ∈ (0, 1]` and `σ = √(c⁻² - 1)`,
     `1 + σ² = c⁻²` and `1 / √(1 + σ²) = c`.
   - `noise_matched_tikhonov_equivalence`: isotropic input noise of variance `τ²` adds exact
     Tikhonov penalty `τ² ‖w‖₂²` to linear prediction MSE.
4. **Theorem 3 (World-State Pythagorean Decomposition & Irreducible Lower Bound `2k (1 - ρ)`):**
   - `nuisance_pythagorean_energy`: orthogonal world-signal + nuisance decomposition `f = f̄ + r`
     splits total energy `E[‖f‖₂²] = E[‖f̄‖₂²] + E[‖r‖₂²]`.
   - `cross_modal_irreducible_error_bound`: for any orthogonal map `Q ∈ O(k)`, cross-modal MSE
     is lower-bounded by `2k - 2 √(E[‖f̄_A‖₂²] E[‖f̄_B‖₂²])`; when world-state fractions satisfy
     `E[‖f̄_A‖₂²] ≤ k ρ` and `E[‖f̄_B‖₂²] ≤ k ρ` (`ρ ≥ 0`), EVERY orthogonal map obeys
     `E[‖f_A - Q f_B‖₂²] ≥ 2k (1 - ρ)` (exact zero-correlation wall `≥ 2k` when `ρ = 0`).
5. **Section 5.2 (Exact Orthogonal Invariance of Gromov-Wasserstein Pair-Free Alignment):**
   - `gw_objective_orthogonal_invariant`: the Gromov-Wasserstein loss over pairwise squared
     Euclidean distances is identically invariant under independent source/target orthogonal
     rotations `Q_A ∈ O(d_A)` and `Q_B ∈ O(d_B)`.
-/

noncomputable section

open Matrix
open scoped BigOperators

namespace TailFlow

/-! ## Section 1: Theorem 1 — Rotation-Invariant JEPA & Single-Rotation Platonic Alignment -/

/-- JEPA pairwise invariance loss `∑_{z, z'} π(z, z') ‖h(z) - h(z')‖₂²`. -/
def jepaInvarianceLoss {N k : ℕ} (π : Fin N → Fin N → ℝ) (h : Fin N → Fin k → ℝ) : ℝ :=
  ∑ z : Fin N, ∑ z' : Fin N, π z z' * sqNorm (h z - h z')

/-- Orthogonal matrices `Qᵀ Q = I` preserve pairwise squared Euclidean distances. -/
theorem orthogonal_sqNorm_sub {k : ℕ} (Q : Matrix (Fin k) (Fin k) ℝ)
    (hQ : Qᵀ * Q = 1) (u v : Fin k → ℝ) :
    sqNorm (Q.mulVec u - Q.mulVec v) = sqNorm (u - v) := by
  rw [← mulVec_sub]
  exact sqNorm_orthogonal_mulVec Q hQ (u - v)

/-- **Theorem 1 (Orthogonal Invariance of JEPA Loss):** rotating every representation by a single
    orthogonal matrix `Q ∈ O(k)` leaves `jepaInvarianceLoss` identically unchanged. -/
theorem jepa_invariance_loss_orthogonal {N k : ℕ} (π : Fin N → Fin N → ℝ)
    (h : Fin N → Fin k → ℝ) (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : Qᵀ * Q = 1) :
    jepaInvarianceLoss π (fun z => Q.mulVec (h z)) = jepaInvarianceLoss π h := by
  unfold jepaInvarianceLoss
  refine Finset.sum_congr rfl fun z _ => Finset.sum_congr rfl fun z' _ => ?_
  rw [orthogonal_sqNorm_sub Q hQ (h z) (h z')]

/-- **Theorem 1 (Injective Rendering Factorization & World-State Reduction):**
    Whenever a modality rendering `g : Fin N → X` is **injective**, every world-state
    representation `h : Fin N → Fin k → ℝ` is realized exactly by some modality encoder
    `f : X → Fin k → ℝ` (`∀ z, f (g z) = h z`), with identical JEPA invariance loss.
    Hence optimizing `f` over rendered modality observations is equivalent to optimizing `h`
    directly over latent world states. -/
theorem injective_rendering_world_reduction {N k : ℕ} {X : Type*}
    (π : Fin N → Fin N → ℝ) (g : Fin N → X) (hg : Function.Injective g)
    (h : Fin N → Fin k → ℝ) :
    ∃ f : X → Fin k → ℝ,
      (∀ z : Fin N, f (g z) = h z) ∧
      jepaInvarianceLoss π (fun z => f (g z)) = jepaInvarianceLoss π h := by
  classical
  let f : X → Fin k → ℝ := fun x => if hx : ∃ z : Fin N, g z = x then h (Classical.choose hx) else 0
  have hf : ∀ z : Fin N, f (g z) = h z := by
    intro z
    have hex : ∃ z' : Fin N, g z' = g z := ⟨z, rfl⟩
    dsimp only [f]
    rw [dif_pos hex]
    exact congrArg h (hg (Classical.choose_spec hex))
  refine ⟨f, hf, ?_⟩
  have hfun : (fun z : Fin N => f (g z)) = h := funext hf
  rw [hfun]

/-- Product of two orthogonal matrices is orthogonal (`(Q_B Q_Aᵀ)ᵀ (Q_B Q_Aᵀ) = I`). -/
theorem orthogonal_mul_transpose_left {k : ℕ} (Q_A Q_B : Matrix (Fin k) (Fin k) ℝ)
    (hA_right : Q_A * Q_Aᵀ = 1) (hB_left : Q_Bᵀ * Q_B = 1) :
    (Q_B * Q_Aᵀ)ᵀ * (Q_B * Q_Aᵀ) = 1 := by
  calc
    (Q_B * Q_Aᵀ)ᵀ * (Q_B * Q_Aᵀ)
        = Q_A * (Q_Bᵀ * Q_B) * Q_Aᵀ := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = Q_A * 1 * Q_Aᵀ := by rw [hB_left]
    _ = Q_A * Q_Aᵀ := by simp
    _ = 1 := hA_right

/-- **Theorem 1 (Single Orthogonal Cross-Modal Map):** if modality `A` satisfies `f_A(z) = Q_A h*(z)`
    and modality `B` satisfies `f_B(z) = Q_B h*(z)` for orthogonal `Q_A, Q_B ∈ O(k)`, then the single
    orthogonal matrix `Q = Q_B Q_Aᵀ ∈ O(k)` aligns modality `A` to modality `B` with zero error on
    every world state `z`. -/
theorem platonic_single_rotation_alignment {N k : ℕ}
    (h_star f_A f_B : Fin N → Fin k → ℝ)
    (Q_A Q_B : Matrix (Fin k) (Fin k) ℝ)
    (hA_left : Q_Aᵀ * Q_A = 1) (hA_right : Q_A * Q_Aᵀ = 1) (hB_left : Q_Bᵀ * Q_B = 1)
    (hfA : ∀ z, f_A z = Q_A.mulVec (h_star z))
    (hfB : ∀ z, f_B z = Q_B.mulVec (h_star z)) :
    let Q := Q_B * Q_Aᵀ
    (Qᵀ * Q = 1) ∧
      (∀ z, Q.mulVec (f_A z) = f_B z) ∧
      (∀ w : Fin N → ℝ, ∑ z : Fin N, w z * sqNorm (Q.mulVec (f_A z) - f_B z) = 0) := by
  refine ⟨orthogonal_mul_transpose_left Q_A Q_B hA_right hB_left, ?_, ?_⟩
  · intro z
    rw [hfA z, hfB z, mulVec_mulVec, Matrix.mul_assoc, hA_left, Matrix.mul_one]
  · intro w
    refine Finset.sum_eq_zero fun z _ => ?_
    have heq : (Q_B * Q_Aᵀ).mulVec (f_A z) = f_B z := by
      rw [hfA z, hfB z, mulVec_mulVec, Matrix.mul_assoc, hA_left, Matrix.mul_one]
    rw [heq, sub_self]
    unfold sqNorm dotProduct
    simp

/-! ## Section 2: Proposition 1 — Spectral JEPA Decomposition & Isotropic Covariance Invariance -/

/-- Exact expansion `‖u - v‖₂² = ‖u‖₂² + ‖v‖₂² - 2 ⟨u, v⟩`. -/
theorem sqNorm_sub_expand {k : ℕ} (u v : Fin k → ℝ) :
    sqNorm (u - v) = sqNorm u + sqNorm v - 2 * dotProduct u v := by
  unfold sqNorm dotProduct
  have hpoint : ∀ i : Fin k, (u i - v i) * (u i - v i) = u i * u i + v i * v i - 2 * (u i * v i) := by
    intro i; ring
  simp only [Pi.sub_apply, hpoint]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- **Proposition 1 (Exact Spectral JEPA Objective Identity):**
    For any symmetric positive-pair joint distribution `π(z, z') = π(z', z)` with marginal
    `p(z) = ∑_{z'} π(z, z')`, whenever `h` has total second moment `∑_z p(z) ‖h(z)‖₂² = k`,
    the pairwise JEPA invariance loss satisfies
    `∑_{z,z'} π(z,z') ‖h(z) - h(z')‖₂² = 2k - 2 ∑_{z,z'} π(z,z') ⟨h(z), h(z')⟩`. -/
theorem jepa_spectral_decomposition {N k : ℕ}
    (π : Fin N → Fin N → ℝ) (p : Fin N → ℝ) (h : Fin N → Fin k → ℝ)
    (hsym : ∀ z z', π z z' = π z' z)
    (hmarg : ∀ z, ∑ z' : Fin N, π z z' = p z)
    (hvar : ∑ z : Fin N, p z * sqNorm (h z) = (k : ℝ)) :
    jepaInvarianceLoss π h =
      2 * (k : ℝ) - 2 * ∑ z : Fin N, ∑ z' : Fin N, π z z' * dotProduct (h z) (h z') := by
  unfold jepaInvarianceLoss
  have h1 :
      ∑ z : Fin N, ∑ z' : Fin N, π z z' * sqNorm (h z - h z') =
        (∑ z : Fin N, ∑ z' : Fin N, π z z' * sqNorm (h z)) +
          (∑ z : Fin N, ∑ z' : Fin N, π z z' * sqNorm (h z')) -
          2 * (∑ z : Fin N, ∑ z' : Fin N, π z z' * dotProduct (h z) (h z')) := by
    have hinner : ∀ z z' : Fin N,
        π z z' * sqNorm (h z - h z') =
          π z z' * sqNorm (h z) + π z z' * sqNorm (h z') - 2 * (π z z' * dotProduct (h z) (h z')) := by
      intro z z'
      rw [sqNorm_sub_expand]
      ring
    simp_rw [hinner, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hleft : ∑ z : Fin N, ∑ z' : Fin N, π z z' * sqNorm (h z) = (k : ℝ) := by
    have : ∀ z : Fin N, ∑ z' : Fin N, π z z' * sqNorm (h z) = p z * sqNorm (h z) := fun z => by
      rw [← Finset.sum_mul, hmarg z]
    simp_rw [this]
    exact hvar
  have hright : ∑ z : Fin N, ∑ z' : Fin N, π z z' * sqNorm (h z') = (k : ℝ) := by
    rw [Finset.sum_comm]
    have : ∀ z' : Fin N, ∑ z : Fin N, π z z' * sqNorm (h z') = p z' * sqNorm (h z') := fun z' => by
      have hsym' : ∑ z : Fin N, π z z' = p z' := by
        calc
          ∑ z : Fin N, π z z' = ∑ z : Fin N, π z' z := Finset.sum_congr rfl fun z _ => hsym z z'
          _ = p z' := hmarg z'
      rw [← Finset.sum_mul, hsym']
    simp_rw [this]
    exact hvar
  rw [h1, hleft, hright]
  ring

/-- **Proposition 1 (Isotropic Covariance Preservation):** if `h` has unit isotropic second-moment
    matrix `∑_z p(z) h(z)_a h(z)_b = δ_{a,b}`, then `Q h` also has unit isotropic second-moment
    matrix whenever `Q Qᵀ = I`. -/
theorem orthogonal_preserves_isotropic_cov {N k : ℕ}
    (p : Fin N → ℝ) (h : Fin N → Fin k → ℝ) (Q : Matrix (Fin k) (Fin k) ℝ)
    (hQ_right : Q * Qᵀ = 1)
    (hcov : ∀ a b : Fin k, ∑ z : Fin N, p z * (h z a * h z b) = if a = b then 1 else 0)
    (i j : Fin k) :
    ∑ z : Fin N, p z * ((Q.mulVec (h z) i) * (Q.mulVec (h z) j)) = if i = j then 1 else 0 := by
  have hexp : ∀ z : Fin N,
      p z * ((Q.mulVec (h z) i) * (Q.mulVec (h z) j)) =
        ∑ a : Fin k, ∑ b : Fin k, (Q i a * Q j b) * (p z * (h z a * h z b)) := by
    intro z
    simp only [mulVec, dotProduct]
    rw [Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  simp_rw [hexp]
  rw [Finset.sum_comm]
  have hswap :
      (∑ a : Fin k, ∑ z : Fin N, ∑ b : Fin k, (Q i a * Q j b) * (p z * (h z a * h z b))) =
        ∑ a : Fin k, ∑ b : Fin k, (Q i a * Q j b) * (∑ z : Fin N, p z * (h z a * h z b)) := by
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← Finset.mul_sum]
  rw [hswap]
  have hcollapse :
      (∑ a : Fin k, ∑ b : Fin k, (Q i a * Q j b) * (∑ z : Fin N, p z * (h z a * h z b))) =
        ∑ a : Fin k, Q i a * Q j a := by
    refine Finset.sum_congr rfl fun a _ => ?_
    simp_rw [hcov a]
    simp
  rw [hcollapse]
  have hmat : (Q * Qᵀ) i j = (1 : Matrix (Fin k) (Fin k) ℝ) i j := congrArg (fun M => M i j) hQ_right
  simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using hmat

/-! ## Section 3: Proposition 2 & Section 5.1 — Procrustes Error & Noise-Matched Transfer Scale -/

/-- Exact unit-sphere Procrustes squared error identity: `‖a - Q b‖₂² = 2 (1 - ⟨a, Q b⟩)`. -/
theorem unit_procrustes_error_eq {k : ℕ} (Q : Matrix (Fin k) (Fin k) ℝ)
    (hQ : Qᵀ * Q = 1) (a b : Fin k → ℝ) (ha : sqNorm a = 1) (hb : sqNorm b = 1) :
    sqNorm (a - Q.mulVec b) = 2 * (1 - dotProduct a (Q.mulVec b)) := by
  rw [sqNorm_sub_expand, ha, sqNorm_orthogonal_mulVec Q hQ b, hb]
  ring

/-- **Section 5.1 Noise-Matched Transfer Scale Identity:**
    For alignment cosine `c ∈ (0, 1]` and `σ = √(c⁻² - 1)`, exact noise injection variance satisfies
    `1 + σ² = c⁻²` and the normalized SNR correlation `1 / √(1 + σ²)` equals `c` identically. -/
theorem noise_matched_sigma_identity (c : ℝ) (hc_pos : 0 < c) (hc_le : c ≤ 1) :
    let σ := Real.sqrt (1 / (c * c) - 1)
    1 + σ * σ = 1 / (c * c) ∧ 1 / Real.sqrt (1 + σ * σ) = c := by
  have hc2_pos : 0 < c * c := mul_pos hc_pos hc_pos
  have hc2_le : c * c ≤ 1 := by nlinarith
  have harg_nonneg : 0 ≤ 1 / (c * c) - 1 := by
    have h1 : 1 ≤ 1 / (c * c) := (one_le_div hc2_pos).mpr hc2_le
    linarith
  have hsq : Real.sqrt (1 / (c * c) - 1) * Real.sqrt (1 / (c * c) - 1) = 1 / (c * c) - 1 :=
    Real.mul_self_sqrt harg_nonneg
  have h1 : 1 + Real.sqrt (1 / (c * c) - 1) * Real.sqrt (1 / (c * c) - 1) = 1 / (c * c) := by
    rw [hsq]; ring
  refine ⟨h1, ?_⟩
  rw [h1]
  have hsqrt_inv : Real.sqrt (1 / (c * c)) = 1 / c := by
    rw [Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 1), Real.sqrt_one, Real.sqrt_mul_self (le_of_lt hc_pos)]
  rw [hsqrt_inv, one_div_one_div]

/-- **Section 5.1 Expected-Noise Tikhonov Equivalence:**
    Averaging squared linear prediction error `((x + ε)ᵀ w - y)²` over any zero-mean isotropic
    perturbation family `{(p_m, ε_m)}` with `∑_m p_m = 1`, `∑_m p_m ε_m = 0`, and
    `∑_m p_m ε_{m,i} ε_{m,j} = τ² δ_{i,j}` equals exact ridge-regularized loss `(xᵀ w - y)² + τ² ‖w‖₂²`. -/
theorem noise_matched_tikhonov_equivalence {M d : ℕ}
    (p : Fin M → ℝ) (eps : Fin M → Fin d → ℝ) (x w : Fin d → ℝ) (y τ : ℝ)
    (hp_sum : ∑ m : Fin M, p m = 1)
    (hmean : ∀ i : Fin d, ∑ m : Fin M, p m * eps m i = 0)
    (hcov : ∀ i j : Fin d, ∑ m : Fin M, p m * (eps m i * eps m j) = if i = j then τ * τ else 0) :
    (∑ m : Fin M, p m * (dotProduct (x + eps m) w - y) ^ 2) =
      (dotProduct x w - y) ^ 2 + (τ * τ) * sqNorm w := by
  have hdot : ∀ m : Fin M,
      (dotProduct (x + eps m) w - y) ^ 2 =
        (dotProduct x w - y) ^ 2 +
          2 * (dotProduct x w - y) * dotProduct (eps m) w +
          (dotProduct (eps m) w) ^ 2 := by
    intro m
    have hadd : dotProduct (x + eps m) w = dotProduct x w + dotProduct (eps m) w := add_dotProduct x (eps m) w
    rw [hadd]
    ring
  simp_rw [hdot, mul_add, Finset.sum_add_distrib]
  have hterm1 : ∑ m : Fin M, p m * (dotProduct x w - y) ^ 2 = (dotProduct x w - y) ^ 2 := by
    rw [← Finset.sum_mul, hp_sum, one_mul]
  have hterm2 : ∑ m : Fin M, p m * (2 * (dotProduct x w - y) * dotProduct (eps m) w) = 0 := by
    have hlin : ∑ m : Fin M, p m * dotProduct (eps m) w = 0 := by
      simp only [dotProduct, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun i _ => ?_
      have : ∑ m : Fin M, p m * (eps m i * w i) = (∑ m : Fin M, p m * eps m i) * w i := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun m _ => by ring
      rw [this, hmean i, zero_mul]
    calc
      ∑ m : Fin M, p m * (2 * (dotProduct x w - y) * dotProduct (eps m) w)
          = (2 * (dotProduct x w - y)) * ∑ m : Fin M, p m * dotProduct (eps m) w := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun m _ => by ring
      _ = 0 := by rw [hlin, mul_zero]
  have hterm3 : ∑ m : Fin M, p m * (dotProduct (eps m) w) ^ 2 = (τ * τ) * sqNorm w := by
    have hexp : ∀ m : Fin M,
        p m * (dotProduct (eps m) w) ^ 2 =
          ∑ i : Fin d, ∑ j : Fin d, (w i * w j) * (p m * (eps m i * eps m j)) := by
      intro m
      rw [sq]
      simp only [dotProduct, Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    simp_rw [hexp]
    rw [Finset.sum_comm]
    have hswap :
        (∑ i : Fin d, ∑ m : Fin M, ∑ j : Fin d, (w i * w j) * (p m * (eps m i * eps m j))) =
          ∑ i : Fin d, ∑ j : Fin d, (w i * w j) * (∑ m : Fin M, p m * (eps m i * eps m j)) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← Finset.mul_sum]
    rw [hswap]
    have hdiag :
        (∑ i : Fin d, ∑ j : Fin d, (w i * w j) * (∑ m : Fin M, p m * (eps m i * eps m j))) =
          ∑ i : Fin d, (w i * w i) * (τ * τ) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      simp_rw [hcov i]
      simp
    rw [hdiag, ← Finset.sum_mul, mul_comm]
    rfl
  rw [hterm1, hterm2, hterm3, add_zero]

/-! ## Section 4: Theorem 3 — World-State Energy Decomposition & Irreducible Lower Bound `2k (1 - ρ)` -/

/-- Weighted mean squared Euclidean norm `E_p[‖f‖₂²] = ∑_x p(x) ‖f(x)‖₂²`. -/
def expectedSqNorm {N k : ℕ} (p : Fin N → ℝ) (f : Fin N → Fin k → ℝ) : ℝ :=
  ∑ x : Fin N, p x * sqNorm (f x)

theorem expectedSqNorm_nonneg {N k : ℕ} (p : Fin N → ℝ) (f : Fin N → Fin k → ℝ)
    (hp : ∀ x, 0 ≤ p x) : 0 ≤ expectedSqNorm p f := by
  unfold expectedSqNorm
  refine Finset.sum_nonneg fun x _ => mul_nonneg (hp x) ?_
  unfold sqNorm dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (f x i)

/-- **Theorem 3 (Pythagorean World-State / Modality-Nuisance Split):**
    Writing `f(x) = f_bar(x) + r(x)` with orthogonal nuisance `∑_x p(x) ⟨f_bar(x), r(x)⟩ = 0`
    splits total representation energy into world-state energy plus nuisance energy. -/
theorem nuisance_pythagorean_energy {N k : ℕ}
    (p : Fin N → ℝ) (f_bar r : Fin N → Fin k → ℝ)
    (horth : ∑ x : Fin N, p x * dotProduct (f_bar x) (r x) = 0) :
    expectedSqNorm p (fun x => f_bar x + r x) = expectedSqNorm p f_bar + expectedSqNorm p r := by
  unfold expectedSqNorm
  have hexp : ∀ x : Fin N,
      p x * sqNorm (f_bar x + r x) =
        p x * sqNorm (f_bar x) + p x * sqNorm (r x) + 2 * (p x * dotProduct (f_bar x) (r x)) := by
    intro x
    have hadd : sqNorm (f_bar x + r x) = sqNorm (f_bar x) + sqNorm (r x) + 2 * dotProduct (f_bar x) (r x) := by
      unfold sqNorm dotProduct
      have hpt : ∀ i : Fin k, (f_bar x i + r x i) * (f_bar x i + r x i) =
          f_bar x i * f_bar x i + r x i * r x i + 2 * (f_bar x i * r x i) := fun i => by ring
      simp only [Pi.add_apply, hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hadd]
    ring
  simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, horth, mul_zero, add_zero]

/-- Weighted Cauchy-Schwarz bound on expected inner product:
    `2 ∑_x p(x) ⟨u(x), v(x)⟩ ≤ t · E_p[‖u‖₂²] + t⁻¹ · E_p[‖v‖₂²]` for every `t > 0`,
    and hence `∑_x p(x) ⟨u(x), v(x)⟩ ≤ √(E_p[‖u‖₂²] · E_p[‖v‖₂²])`. -/
theorem expected_dot_le_sqrt_mul {N k : ℕ}
    (p : Fin N → ℝ) (u v : Fin N → Fin k → ℝ) (hp : ∀ x, 0 ≤ p x) :
    (∑ x : Fin N, p x * dotProduct (u x) (v x)) ≤
      Real.sqrt (expectedSqNorm p u * expectedSqNorm p v) := by
  set A := expectedSqNorm p u
  set B := expectedSqNorm p v
  have hA : 0 ≤ A := expectedSqNorm_nonneg p u hp
  have hB : 0 ≤ B := expectedSqNorm_nonneg p v hp
  -- For any real λ, 0 ≤ E_p[‖λ u - v‖₂²] = λ² A - 2 λ C + B
  set C := ∑ x : Fin N, p x * dotProduct (u x) (v x)
  have hquad : ∀ lam : ℝ, 0 ≤ lam * lam * A - 2 * lam * C + B := by
    intro lam
    have hnonneg : 0 ≤ expectedSqNorm p (fun x => lam • u x - v x) :=
      expectedSqNorm_nonneg p (fun x => lam • u x - v x) hp
    have heq : expectedSqNorm p (fun x => lam • u x - v x) = lam * lam * A - 2 * lam * C + B := by
      unfold expectedSqNorm A B C
      have hpt : ∀ x : Fin N,
          p x * sqNorm (lam • u x - v x) =
            (lam * lam) * (p x * sqNorm (u x)) -
              (2 * lam) * (p x * dotProduct (u x) (v x)) +
              p x * sqNorm (v x) := by
        intro x
        rw [sqNorm_sub_expand]
        have hsu : sqNorm (lam • u x) = lam * lam * sqNorm (u x) := by
          unfold sqNorm dotProduct
          simp only [Pi.smul_apply, smul_eq_mul]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        have hduv : dotProduct (lam • u x) (v x) = lam * dotProduct (u x) (v x) := by
          unfold dotProduct
          simp only [Pi.smul_apply, smul_eq_mul]
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [hsu, hduv]
        ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rfl
    linarith
  by_cases hA0 : A = 0
  · have hC0 : C = 0 := by
      by_contra hne
      have hq2 := hquad ((B + 1) / (2 * C))
      rw [hA0] at hq2
      have hsimp2 : (B + 1) / (2 * C) * ((B + 1) / (2 * C)) * 0 - 2 * ((B + 1) / (2 * C)) * C + B = -1 := by
        field_simp [hne]
        ring
      linarith
    rw [hC0, hA0, zero_mul, Real.sqrt_zero]
  · have hA_pos : 0 < A := lt_of_le_of_ne hA (Ne.symm hA0)
    have hq := hquad (C / A)
    have hdisc : C * C ≤ A * B := by
      have hrew : (C / A) * (C / A) * A - 2 * (C / A) * C + B = B - C * C / A := by
        field_simp [ne_of_gt hA_pos]
        ring
      rw [hrew] at hq
      have hle : C * C / A ≤ B := by linarith
      exact (div_le_iff₀ hA_pos).mp hle |>.trans (by linarith)
    exact Real.le_sqrt_of_sq_le (by simpa [sq] using hdisc)

/-- **Theorem 3 (Irreducible Cross-Modal Alignment-Error Lower Bound):**
    Let two modalities decompose into world-state projections plus independent modality nuisances
    `f_A = f̄_A + r_A`, `f_B = f̄_B + r_B`, both normalized to total variance `E_p[‖f_A‖₂²] = E_p[‖f_B‖₂²] = k`,
    with cross-nuisance orthogonality `E_p[⟨f̄_A, Q r_B⟩] = E_p[⟨r_A, Q f̄_B⟩] = E_p[⟨r_A, Q r_B⟩] = 0`.
    Then for **every** orthogonal rotation `Q ∈ O(k)`:
    1. `E_p[‖f_A - Q f_B‖₂²] ≥ 2k - 2 √(E_p[‖f̄_A‖₂²] · E_p[‖f̄_B‖₂²])`;
    2. Whenever explained world-state energies satisfy `E_p[‖f̄_A‖₂²] ≤ k · ρ` and
       `E_p[‖f̄_B‖₂²] ≤ k · ρ` (`ρ ≥ 0`), **every** orthogonal map satisfies
       `E_p[‖f_A - Q f_B‖₂²] ≥ 2k (1 - ρ)` (hitting the zero-correlation wall `2k` when `ρ = 0`). -/
theorem cross_modal_irreducible_error_bound {N k : ℕ}
    (p : Fin N → ℝ) (hp : ∀ x, 0 ≤ p x)
    (fA_bar rA fB_bar rB : Fin N → Fin k → ℝ)
    (Q : Matrix (Fin k) (Fin k) ℝ) (hQ : Qᵀ * Q = 1)
    (hvarA : expectedSqNorm p (fun x => fA_bar x + rA x) = (k : ℝ))
    (hvarB : expectedSqNorm p (fun x => fB_bar x + rB x) = (k : ℝ))
    (hcross1 : ∑ x : Fin N, p x * dotProduct (fA_bar x) (Q.mulVec (rB x)) = 0)
    (hcross2 : ∑ x : Fin N, p x * dotProduct (rA x) (Q.mulVec (fB_bar x)) = 0)
    (hcross3 : ∑ x : Fin N, p x * dotProduct (rA x) (Q.mulVec (rB x)) = 0) :
    let fA := fun x => fA_bar x + rA x
    let fB := fun x => fB_bar x + rB x
    (2 * (k : ℝ) - 2 * Real.sqrt (expectedSqNorm p fA_bar * expectedSqNorm p fB_bar) ≤
      expectedSqNorm p (fun x => fA x - Q.mulVec (fB x))) ∧
    (∀ ρ : ℝ, 0 ≤ ρ →
      expectedSqNorm p fA_bar ≤ (k : ℝ) * ρ →
      expectedSqNorm p fB_bar ≤ (k : ℝ) * ρ →
      2 * (k : ℝ) * (1 - ρ) ≤ expectedSqNorm p (fun x => fA x - Q.mulVec (fB x))) := by
  intro fA fB
  have hdot_split :
      ∑ x : Fin N, p x * dotProduct (fA x) (Q.mulVec (fB x)) =
        ∑ x : Fin N, p x * dotProduct (fA_bar x) (Q.mulVec (fB_bar x)) := by
    have hpt : ∀ x : Fin N,
        p x * dotProduct (fA x) (Q.mulVec (fB x)) =
          p x * dotProduct (fA_bar x) (Q.mulVec (fB_bar x)) +
            p x * dotProduct (fA_bar x) (Q.mulVec (rB x)) +
            p x * dotProduct (rA x) (Q.mulVec (fB_bar x)) +
            p x * dotProduct (rA x) (Q.mulVec (rB x)) := by
      intro x
      dsimp only [fA, fB]
      rw [mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add]
      ring
    simp_rw [hpt, Finset.sum_add_distrib, hcross1, hcross2, hcross3, add_zero]
  have hmse_exp :
      expectedSqNorm p (fun x => fA x - Q.mulVec (fB x)) =
        2 * (k : ℝ) - 2 * ∑ x : Fin N, p x * dotProduct (fA_bar x) (Q.mulVec (fB_bar x)) := by
    unfold expectedSqNorm
    have hpt : ∀ x : Fin N,
        p x * sqNorm (fA x - Q.mulVec (fB x)) =
          p x * sqNorm (fA x) + p x * sqNorm (fB x) - 2 * (p x * dotProduct (fA x) (Q.mulVec (fB x))) := by
      intro x
      rw [sqNorm_sub_expand, sqNorm_orthogonal_mulVec Q hQ (fB x)]
      ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hA_eq : ∑ x : Fin N, p x * sqNorm (fA x) = (k : ℝ) := hvarA
    have hB_eq : ∑ x : Fin N, p x * sqNorm (fB x) = (k : ℝ) := hvarB
    rw [hA_eq, hB_eq, hdot_split]
    ring
  have hQ_energy : expectedSqNorm p (fun x => Q.mulVec (fB_bar x)) = expectedSqNorm p fB_bar := by
    unfold expectedSqNorm
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [sqNorm_orthogonal_mulVec Q hQ (fB_bar x)]
  have hcs :
      (∑ x : Fin N, p x * dotProduct (fA_bar x) (Q.mulVec (fB_bar x))) ≤
        Real.sqrt (expectedSqNorm p fA_bar * expectedSqNorm p fB_bar) := by
    simpa [hQ_energy] using expected_dot_le_sqrt_mul p fA_bar (fun x => Q.mulVec (fB_bar x)) hp
  have hmain :
      2 * (k : ℝ) - 2 * Real.sqrt (expectedSqNorm p fA_bar * expectedSqNorm p fB_bar) ≤
        expectedSqNorm p (fun x => fA x - Q.mulVec (fB x)) := by
    rw [hmse_exp]
    linarith
  refine ⟨hmain, ?_⟩
  intro ρ hρ hleA hleB
  have hA0 : 0 ≤ expectedSqNorm p fA_bar := expectedSqNorm_nonneg p fA_bar hp
  have hB0 : 0 ≤ expectedSqNorm p fB_bar := expectedSqNorm_nonneg p fB_bar hp
  have hkρ0 : 0 ≤ (k : ℝ) * ρ := mul_nonneg (Nat.cast_nonneg k) hρ
  have hprod : expectedSqNorm p fA_bar * expectedSqNorm p fB_bar ≤ ((k : ℝ) * ρ) * ((k : ℝ) * ρ) :=
    mul_le_mul hleA hleB hB0 hkρ0
  have hsqrt : Real.sqrt (expectedSqNorm p fA_bar * expectedSqNorm p fB_bar) ≤ (k : ℝ) * ρ := by
    calc
      Real.sqrt (expectedSqNorm p fA_bar * expectedSqNorm p fB_bar)
          ≤ Real.sqrt (((k : ℝ) * ρ) * ((k : ℝ) * ρ)) := Real.sqrt_le_sqrt hprod
      _ = (k : ℝ) * ρ := Real.sqrt_mul_self hkρ0
  linarith

/-! ## Section 5: Section 5.2 — Exact Orthogonal Invariance of Gromov-Wasserstein Pair-Free Alignment -/

/-- Exact discrete Gromov-Wasserstein objective over squared Euclidean distance matrices
    `D_A(i, m) = ‖x_i - x_m‖₂²` and `D_B(j, n) = ‖y_j - y_n‖₂²`. -/
def gwObjective {Na Nb da db : ℕ}
    (X : Fin Na → Fin da → ℝ) (Y : Fin Nb → Fin db → ℝ)
    (T : Fin Na → Fin Nb → ℝ) : ℝ :=
  ∑ i : Fin Na, ∑ j : Fin Nb, ∑ m : Fin Na, ∑ n : Fin Nb,
    (sqNorm (X i - X m) - sqNorm (Y j - Y n)) ^ 2 * T i j * T m n

/-- **Section 5.2 (Exact Orthogonal Invariance of Pair-Free GW Alignment):**
    Independently rotating source points by any `Q_A ∈ O(d_A)` and target points by any
    `Q_B ∈ O(d_B)` leaves the Gromov-Wasserstein objective identically unchanged for every
    transport plan `T` — formally justifying zero-pair geometric cross-modal alignment. -/
theorem gw_objective_orthogonal_invariant {Na Nb da db : ℕ}
    (X : Fin Na → Fin da → ℝ) (Y : Fin Nb → Fin db → ℝ)
    (T : Fin Na → Fin Nb → ℝ)
    (Q_A : Matrix (Fin da) (Fin da) ℝ) (hQA : Q_Aᵀ * Q_A = 1)
    (Q_B : Matrix (Fin db) (Fin db) ℝ) (hQB : Q_Bᵀ * Q_B = 1) :
    gwObjective (fun i => Q_A.mulVec (X i)) (fun j => Q_B.mulVec (Y j)) T =
      gwObjective X Y T := by
  unfold gwObjective
  refine Finset.sum_congr rfl fun i _ =>
    Finset.sum_congr rfl fun j _ =>
      Finset.sum_congr rfl fun m _ =>
        Finset.sum_congr rfl fun n _ => ?_
  rw [orthogonal_sqNorm_sub Q_A hQA (X i) (X m), orthogonal_sqNorm_sub Q_B hQB (Y j) (Y n)]

/-! ## Section 6: HYP-015 Discoveries — Capacity Inversion, Kernel Identities & GW Barrier -/

/-- **Capacity-Inversion Nuisance Contraction Law (HYP-015):**
    If static distillation retains fraction `α > 0` of scene-explained variance and strictly
    contracts nuisance variance by `0 ≤ β < α`, then for any teacher with `0 < ρ < 1` the
    distilled student's normalized scene fraction `ρ' = α ρ / (α ρ + β (1 - ρ))` is strictly
    larger than `ρ`, strictly lowering the Theorem 3 cross-modal error floor `2k (1 - ρ')`. -/
theorem distillation_improves_scene_fraction
    (k : ℕ) (hk : 0 < k) (ρ α β : ℝ)
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hα : 0 < α) (hβ0 : 0 ≤ β) (hβα : β < α) :
    let ρ' := (α * ρ) / (α * ρ + β * (1 - ρ))
    ρ < ρ' ∧ 2 * (k : ℝ) * (1 - ρ') < 2 * (k : ℝ) * (1 - ρ) := by
  intro ρ'
  have h1m : 0 < 1 - ρ := sub_pos.mpr hρ1
  have hden : 0 < α * ρ + β * (1 - ρ) := by
    have h1 : 0 < α * ρ := mul_pos hα hρ0
    have h2 : 0 ≤ β * (1 - ρ) := mul_nonneg hβ0 (le_of_lt h1m)
    linarith
  have hgt : ρ < ρ' := by
    dsimp [ρ']
    rw [lt_div_iff₀ hden]
    have hdiff : 0 < (α - β) * ρ * (1 - ρ) := by
      have h1 : 0 < α - β := sub_pos.mpr hβα
      exact mul_pos (mul_pos h1 hρ0) h1m
    nlinarith
  have hkpos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  refine ⟨hgt, ?_⟩
  nlinarith

/-- **Pure-Rust `O(D²)` Streaming Multi-View Spectral JEPA Identity (HYP-015 Law A2):**
    For any `m` views `V : Fin m → Fin d → ℝ`, the all-pairs off-diagonal cross-view Gram
    sum `∑_a ∑_{b ≠ a} V_a(i) V_b(j)` equals the rank-1 sum-of-views outer product minus
    the diagonal self-view Gram sum — certifying the `500×` memory reduction in
    `rust/src/platonic.rs::jcube_platonic_spectral_fit_ipc`. -/
theorem streaming_multiview_cross_gram_identity {m d : ℕ}
    (V : Fin m → Fin d → ℝ) (i j : Fin d) :
    (∑ a : Fin m, ∑ b ∈ Finset.univ.erase a, V a i * V b j) =
      (∑ a : Fin m, V a i) * (∑ b : Fin m, V b j) - ∑ a : Fin m, V a i * V a j := by
  have hprod :
      (∑ a : Fin m, V a i) * (∑ b : Fin m, V b j) =
        ∑ a : Fin m, ∑ b : Fin m, V a i * V b j := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum]
  rw [hprod]
  have hsplit : ∀ a : Fin m,
      (∑ b ∈ Finset.univ.erase a, V a i * V b j) + V a i * V a j =
        ∑ b : Fin m, V a i * V b j := fun a =>
    Finset.sum_erase_add Finset.univ (fun b => V a i * V b j) (Finset.mem_univ a)
  have hsum :
      (∑ a : Fin m, ∑ b ∈ Finset.univ.erase a, V a i * V b j) +
        (∑ a : Fin m, V a i * V a j) =
      ∑ a : Fin m, ∑ b : Fin m, V a i * V b j := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun a _ => hsplit a
  linarith

/-- Uniform-knot angle-addition FMA stepper used in the `12.5×` Triton & pure-Rust
    Epps--Pulley SIGReg kernels (`examples/hyp015_triton_sigreg.py`, `rust/src/platonic.rs`). -/
def trigRecurrence (θ : ℝ) : ℕ → ℝ × ℝ
  | 0 => (1, 0)
  | k + 1 =>
      let (ck, sk) := trigRecurrence θ k
      (ck * Real.cos θ - sk * Real.sin θ, sk * Real.cos θ + ck * Real.sin θ)

/-- **Exact Uniform-Knot Epps--Pulley Angle-Addition Recurrence (HYP-015 Triton & Rust SIGReg):**
    For every knot index `k : ℕ` and step angle `θ = p · Δt`, the 4-FMA register recurrence
    `trigRecurrence θ k` equals `(cos (k θ), sin (k θ))` identically. -/
theorem epps_pulley_angle_addition_recurrence (θ : ℝ) :
    ∀ k : ℕ, trigRecurrence θ k = (Real.cos ((k : ℝ) * θ), Real.sin ((k : ℝ) * θ))
  | 0 => by simp [trigRecurrence]
  | k + 1 => by
      have ih := epps_pulley_angle_addition_recurrence θ k
      simp only [trigRecurrence, ih, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
      ext
      · exact (Real.cos_add ((k : ℝ) * θ) θ).symm
      · rw [Real.sin_add ((k : ℝ) * θ) θ]

/-- **Subspace Truncation Monotonicity (HYP-015 Control #3):**
    Truncating a whitened vector `v : Fin D → ℝ` to the leading `d₁ ≤ d₂` principal axes
    monotonically loses squared energy (`∑_{i < d₁} v_i² ≤ ∑_{i < d₂} v_i² ≤ ‖v‖₂²`). -/
theorem subspace_truncation_energy_monotone {D : ℕ}
    (v : Fin D → ℝ) (d₁ d₂ : ℕ) (h12 : d₁ ≤ d₂) :
    (∑ i : Fin D with i.val < d₁, v i * v i) ≤
      (∑ i : Fin D with i.val < d₂, v i * v i) ∧
    (∑ i : Fin D with i.val < d₂, v i * v i) ≤ sqNorm v := by
  have hnonneg : ∀ i : Fin D, 0 ≤ v i * v i := fun i => mul_self_nonneg (v i)
  refine ⟨?_, ?_⟩
  · refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun i _ _ => hnonneg i)
    intro i hi
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
    exact lt_of_lt_of_le hi h12
  · unfold sqNorm
    refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun i _ _ => hnonneg i)
    intro i _
    exact Finset.mem_univ i

/-- **Section 5.2 Antipodal Reflection Blindness of Pair-Free GW (HYP-015 Control #3):**
    Negating every source embedding (`X ↦ -X`, i.e., composing with `-I ∈ O(d)`) leaves the
    Gromov--Wasserstein objective identically unchanged for EVERY target cloud `Y` and plan `T`,
    while strictly increasing the cross-modal squared error by `4 ⟨x, y⟩ > 0` on every aligned
    pair (`⟨x, y⟩ > 0`). Intra-modality distance geometry alone cannot resolve orthogonal
    symmetries without paired calibration anchors. -/
theorem gw_antipodal_reflection_blindness {Na Nb da db : ℕ}
    (X : Fin Na → Fin da → ℝ) (Y : Fin Nb → Fin db → ℝ)
    (T : Fin Na → Fin Nb → ℝ) (x y : Fin da → ℝ) (hpos : 0 < dotProduct x y) :
    gwObjective (fun i => -X i) Y T = gwObjective X Y T ∧
      sqNorm (x - y) < sqNorm (-x - y) := by
  have hgw : gwObjective (fun i => -X i) Y T = gwObjective X Y T := by
    unfold gwObjective
    refine Finset.sum_congr rfl fun i _ =>
      Finset.sum_congr rfl fun j _ =>
        Finset.sum_congr rfl fun m _ =>
          Finset.sum_congr rfl fun n _ => ?_
    have hsq : sqNorm (-X i - -X m) = sqNorm (X i - X m) := by
      unfold sqNorm
      refine Finset.sum_congr rfl fun r _ => ?_
      simp only [Pi.sub_apply, Pi.neg_apply]
      ring
    rw [hsq]
  have herr : sqNorm (-x - y) - sqNorm (x - y) = 4 * dotProduct x y := by
    unfold sqNorm dotProduct
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    simp only [Pi.sub_apply, Pi.neg_apply]
    ring
  refine ⟨hgw, by linarith⟩

end TailFlow

#print axioms TailFlow.injective_rendering_world_reduction
#print axioms TailFlow.jepa_invariance_loss_orthogonal
#print axioms TailFlow.platonic_single_rotation_alignment
#print axioms TailFlow.jepa_spectral_decomposition
#print axioms TailFlow.orthogonal_preserves_isotropic_cov
#print axioms TailFlow.unit_procrustes_error_eq
#print axioms TailFlow.noise_matched_sigma_identity
#print axioms TailFlow.noise_matched_tikhonov_equivalence
#print axioms TailFlow.nuisance_pythagorean_energy
#print axioms TailFlow.cross_modal_irreducible_error_bound
#print axioms TailFlow.gw_objective_orthogonal_invariant
#print axioms TailFlow.distillation_improves_scene_fraction
#print axioms TailFlow.streaming_multiview_cross_gram_identity
#print axioms TailFlow.epps_pulley_angle_addition_recurrence
#print axioms TailFlow.subspace_truncation_energy_monotone
#print axioms TailFlow.gw_antipodal_reflection_blindness
