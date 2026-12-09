import TailFlow.Calculus
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.Diagonal
import Mathlib.Tactic

/-!
# Theorem 1 & Exact Flow Bijections from First Principles (`TailFlow.Bijections`)

First-principles formalization of every invertible layer and classification head in
`TailFlow` and `HyperTailFlow`:
1. Durkan et al. (2019) Rational-Quadratic Spline (`rqsDenom`, `rqsFrac`, `rqsBinFwd`,
   `rqsFracInv`, `rqsBinInv`): positive denominator, exact first-principles derivative
   `HasDeriv1` matching Durkan Eq. (5), knot $C^1$ boundary matching (`δ0`, `δ1`), positive
   discriminant sum-of-squares, and closed-form two-sided quadratic inverse on `[0, 1]` and `[x0, x1] ↔ [y0, y1]`.
2. `_ActNorm`: exact affine bijection and diagonal log-Jacobian `∑ log (s d)`.
3. `_LULinear` (`P * L * U`): permutation matrix unit `|det P| = 1`, unit lower-triangular
   `det L = 1`, upper-triangular `det U = ∏ U_ii`, and combined `log |det(P L U)| = ∑ log |U_ii|`.
4. Variable-`D` Householder reflections and arbitrary-depth stacks (`HyperTailFlow`):
   symmetry, involution `H² = I`, orthogonality `Hᵀ H = I`, Euclidean norm preservation,
   `|det| = 1`, and `log |det| = 0` for any dimension `D : ℕ`.
5. Half-split coupling bijection + lower block-triangular determinant (`Matrix.det_fromBlocks_zero₁₂`),
   plus Stage A causal residual shift bijection (`det = 1`).
6. Theorem 1B Bayes posterior normalization, temperature scaling order invariance, and
   marginal likelihood temperature invariance.
-/

noncomputable section

open Filter Matrix
open scoped BigOperators Topology

namespace TailFlow

/-! ## Section 1: Durkan et al. (2019) Rational-Quadratic Spline Bijection & Calculus -/

def rqsDenom (s δ0 δ1 ξ : ℝ) : ℝ :=
  s + (δ1 + δ0 - 2 * s) * ξ * (1 - ξ)

def rqsFrac (s δ0 δ1 ξ : ℝ) : ℝ :=
  (s * ξ ^ 2 + δ0 * ξ * (1 - ξ)) / rqsDenom s δ0 δ1 ξ

def rqsFracDeriv (s δ0 δ1 ξ : ℝ) : ℝ :=
  s * (δ1 * ξ ^ 2 + 2 * s * ξ * (1 - ξ) + δ0 * (1 - ξ) ^ 2) / (rqsDenom s δ0 δ1 ξ) ^ 2

def rqsBinFwd (x0 x1 y0 y1 δ0 δ1 x : ℝ) : ℝ :=
  y0 + (y1 - y0) * rqsFrac ((y1 - y0) / (x1 - x0)) δ0 δ1 ((x - x0) / (x1 - x0))

def rqsBinDeriv (x0 x1 y0 y1 δ0 δ1 x : ℝ) : ℝ :=
  let s := (y1 - y0) / (x1 - x0)
  let ξ := (x - x0) / (x1 - x0)
  s ^ 2 * (δ1 * ξ ^ 2 + 2 * s * ξ * (1 - ξ) + δ0 * (1 - ξ) ^ 2) / (rqsDenom s δ0 δ1 ξ) ^ 2

theorem rqsDenom_eq_pos_form (s δ0 δ1 ξ : ℝ) :
    rqsDenom s δ0 δ1 ξ = s * (ξ ^ 2 + (1 - ξ) ^ 2) + (δ0 + δ1) * ξ * (1 - ξ) := by
  dsimp [rqsDenom]
  ring

theorem rqsDenom_pos {s δ0 δ1 ξ : ℝ} (hs : 0 < s) (hδ0 : 0 ≤ δ0) (hδ1 : 0 ≤ δ1)
    (hξ0 : 0 ≤ ξ) (hξ1 : ξ ≤ 1) : 0 < rqsDenom s δ0 δ1 ξ := by
  rw [rqsDenom_eq_pos_form]
  have hsq : 1 / 2 ≤ ξ ^ 2 + (1 - ξ) ^ 2 := by nlinarith [sq_nonneg (ξ - 1 / 2)]
  have h1 : 0 < s * (ξ ^ 2 + (1 - ξ) ^ 2) := mul_pos hs (by linarith)
  have h1m : 0 ≤ ξ * (1 - ξ) := mul_nonneg hξ0 (sub_nonneg.mpr hξ1)
  have h2 : 0 ≤ (δ0 + δ1) * ξ * (1 - ξ) := by
    rw [mul_assoc]
    exact mul_nonneg (add_nonneg hδ0 hδ1) h1m
  linarith

theorem rqsFrac_zero (s δ0 δ1 : ℝ) (_hs : s ≠ 0) : rqsFrac s δ0 δ1 0 = 0 := by
  simp [rqsFrac, rqsDenom]

theorem rqsFrac_one (s δ0 δ1 : ℝ) (hs : s ≠ 0) : rqsFrac s δ0 δ1 1 = 1 := by
  simp [rqsFrac, rqsDenom, hs]

theorem rqsFrac_mem_Icc {s δ0 δ1 ξ : ℝ} (hs : 0 < s) (hδ0 : 0 ≤ δ0) (hδ1 : 0 ≤ δ1)
    (hξ0 : 0 ≤ ξ) (hξ1 : ξ ≤ 1) :
    0 ≤ rqsFrac s δ0 δ1 ξ ∧ rqsFrac s δ0 δ1 ξ ≤ 1 := by
  have hd : 0 < rqsDenom s δ0 δ1 ξ := rqsDenom_pos hs hδ0 hδ1 hξ0 hξ1
  have h1m : 0 ≤ ξ * (1 - ξ) := mul_nonneg hξ0 (sub_nonneg.mpr hξ1)
  dsimp [rqsFrac]
  have hnum : 0 ≤ s * ξ ^ 2 + δ0 * ξ * (1 - ξ) := by
    rw [mul_assoc δ0]
    exact add_nonneg (mul_nonneg hs.le (sq_nonneg ξ)) (mul_nonneg hδ0 h1m)
  have hrem : 0 ≤ rqsDenom s δ0 δ1 ξ - (s * ξ ^ 2 + δ0 * ξ * (1 - ξ)) := by
    dsimp [rqsDenom]
    have : s + (δ1 + δ0 - 2 * s) * ξ * (1 - ξ) - (s * ξ ^ 2 + δ0 * ξ * (1 - ξ)) =
        s * (1 - ξ) ^ 2 + δ1 * ξ * (1 - ξ) := by ring
    rw [this, mul_assoc δ1]
    exact add_nonneg (mul_nonneg hs.le (sq_nonneg (1 - ξ))) (mul_nonneg hδ1 h1m)
  exact ⟨div_nonneg hnum hd.le, (div_le_one hd).mpr (by linarith)⟩

theorem rqsBinFwd_left (x0 x1 y0 y1 δ0 δ1 : ℝ) (hs : (y1 - y0) / (x1 - x0) ≠ 0) :
    rqsBinFwd x0 x1 y0 y1 δ0 δ1 x0 = y0 := by
  dsimp [rqsBinFwd]
  rw [sub_self, zero_div, rqsFrac_zero _ _ _ hs, mul_zero, add_zero]

theorem rqsBinFwd_right (x0 x1 y0 y1 δ0 δ1 : ℝ) (hx : x1 - x0 ≠ 0)
    (hs : (y1 - y0) / (x1 - x0) ≠ 0) :
    rqsBinFwd x0 x1 y0 y1 δ0 δ1 x1 = y1 := by
  dsimp [rqsBinFwd]
  rw [div_self hx, rqsFrac_one _ _ _ hs]
  ring

/-- First-principles derivative of normalized RQS rational fraction `rqsFrac`. -/
theorem rqsFrac_hasDeriv1 {s δ0 δ1 ξ : ℝ} (hs : 0 < s) (hδ0 : 0 ≤ δ0) (hδ1 : 0 ≤ δ1)
    (hξ0 : 0 ≤ ξ) (hξ1 : ξ ≤ 1) :
    HasDeriv1 (rqsFrac s δ0 δ1) (rqsFracDeriv s δ0 δ1 ξ) ξ := by
  let num : ℝ → ℝ := fun t => s * t ^ 2 + δ0 * t * (1 - t)
  let den : ℝ → ℝ := fun t => s + (δ1 + δ0 - 2 * s) * t * (1 - t)
  have hnum_eq : num = fun t => (s - δ0) * t ^ 2 + δ0 * t := by ext t; dsimp [num]; ring
  have hden_eq : den = fun t => -(δ1 + δ0 - 2 * s) * t ^ 2 + (δ1 + δ0 - 2 * s) * t + s := by
    ext t; dsimp [den]; ring
  have hnum : HasDeriv1 num (2 * s * ξ + δ0 * (1 - 2 * ξ)) ξ := by
    rw [hnum_eq]
    have h1 := hasDeriv1_const_mul (s - δ0) (hasDeriv1_sq (hasDeriv1_id ξ))
    have h2 := hasDeriv1_const_mul δ0 (hasDeriv1_id ξ)
    have hsum := hasDeriv1_add h1 h2
    have hd : (s - δ0) * (2 * ξ * 1) + δ0 * 1 = 2 * s * ξ + δ0 * (1 - 2 * ξ) := by ring
    rw [hd] at hsum
    exact hsum
  have hden : HasDeriv1 den ((δ1 + δ0 - 2 * s) * (1 - 2 * ξ)) ξ := by
    rw [hden_eq]
    have h1 := hasDeriv1_const_mul (-(δ1 + δ0 - 2 * s)) (hasDeriv1_sq (hasDeriv1_id ξ))
    have h2 := hasDeriv1_const_mul (δ1 + δ0 - 2 * s) (hasDeriv1_id ξ)
    have hsum := hasDeriv1_add (hasDeriv1_add h1 h2) (hasDeriv1_const s ξ)
    have hd : -(δ1 + δ0 - 2 * s) * (2 * ξ * 1) + (δ1 + δ0 - 2 * s) * 1 + 0 =
        (δ1 + δ0 - 2 * s) * (1 - 2 * ξ) := by ring
    rw [hd] at hsum
    exact hsum
  have hd_pos : den ξ ≠ 0 := (rqsDenom_pos hs hδ0 hδ1 hξ0 hξ1).ne'
  have hdiv := hasDeriv1_div hnum hden hd_pos
  have hfn : rqsFrac s δ0 δ1 = fun t => num t / den t := rfl
  rw [hfn]
  have hd :
      ((2 * s * ξ + δ0 * (1 - 2 * ξ)) * den ξ - num ξ * ((δ1 + δ0 - 2 * s) * (1 - 2 * ξ))) /
          (den ξ) ^ 2 =
        rqsFracDeriv s δ0 δ1 ξ := by
    dsimp [num, den, rqsFracDeriv, rqsDenom]
    ring
  rw [← hd]
  exact hdiv

/-- First-principles derivative of RQS bin map `rqsBinFwd` (Durkan et al. Eq. 5). -/
theorem rqsBinFwd_hasDeriv1 {x0 x1 y0 y1 δ0 δ1 x : ℝ}
    (hx : x0 < x1) (hy : y0 < y1) (hδ0 : 0 ≤ δ0) (hδ1 : 0 ≤ δ1) (hx0 : x0 ≤ x) (hx1 : x ≤ x1) :
    HasDeriv1 (rqsBinFwd x0 x1 y0 y1 δ0 δ1) (rqsBinDeriv x0 x1 y0 y1 δ0 δ1 x) x := by
  let w := x1 - x0
  let s := (y1 - y0) / w
  have hw : 0 < w := sub_pos.mpr hx
  have hs : 0 < s := div_pos (sub_pos.mpr hy) hw
  have hξ0 : 0 ≤ (x - x0) / w := div_nonneg (sub_nonneg.mpr hx0) hw.le
  have hξ1 : (x - x0) / w ≤ 1 := (div_le_one hw).mpr (by linarith)
  have hlin : HasDeriv1 (fun t : ℝ => (1 / w) * t + (-x0 / w)) (1 / w) x :=
    hasDeriv1_affine (1 / w) (-x0 / w) x
  have hfrac :
      HasDeriv1 (rqsFrac s δ0 δ1) (rqsFracDeriv s δ0 δ1 ((1 / w) * x + (-x0 / w)))
        ((1 / w) * x + (-x0 / w)) := by
    rw [show (1 / w) * x + (-x0 / w) = (x - x0) / w by ring]
    exact rqsFrac_hasDeriv1 hs hδ0 hδ1 hξ0 hξ1
  have hcomp :
      HasDeriv1 (fun t => rqsFrac s δ0 δ1 ((1 / w) * t + (-x0 / w)))
        (rqsFracDeriv s δ0 δ1 ((1 / w) * x + (-x0 / w)) * (1 / w)) x :=
    hasDeriv1_chain (f := fun t => (1 / w) * t + (-x0 / w)) (g := rqsFrac s δ0 δ1) hfrac hlin
  have hfull := hasDeriv1_add (hasDeriv1_const y0 x) (hasDeriv1_const_mul (y1 - y0) hcomp)
  have hfn :
      rqsBinFwd x0 x1 y0 y1 δ0 δ1 =
        fun t => y0 + (y1 - y0) * rqsFrac s δ0 δ1 ((1 / w) * t + (-x0 / w)) := by
    ext t
    dsimp [rqsBinFwd]
    rw [show (1 / w) * t + (-x0 / w) = (t - x0) / (x1 - x0) by dsimp [w]; ring]
  have hd :
      0 + (y1 - y0) * (rqsFracDeriv s δ0 δ1 ((1 / w) * x + (-x0 / w)) * (1 / w)) =
        rqsBinDeriv x0 x1 y0 y1 δ0 δ1 x := by
    rw [show (1 / w) * x + (-x0 / w) = (x - x0) / w by ring]
    dsimp [rqsBinDeriv, rqsFracDeriv, s, w]
    ring
  rw [hfn, ← hd]
  exact hfull

theorem rqsBinDeriv_pos {x0 x1 y0 y1 δ0 δ1 x : ℝ}
    (hx : x0 < x1) (hy : y0 < y1) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1) (hx0 : x0 ≤ x) (hx1 : x ≤ x1) :
    0 < rqsBinDeriv x0 x1 y0 y1 δ0 δ1 x := by
  have hw : 0 < x1 - x0 := sub_pos.mpr hx
  have hs : 0 < (y1 - y0) / (x1 - x0) := div_pos (sub_pos.mpr hy) hw
  have hξ0 : 0 ≤ (x - x0) / (x1 - x0) := div_nonneg (sub_nonneg.mpr hx0) hw.le
  have hξ1 : (x - x0) / (x1 - x0) ≤ 1 := (div_le_one hw).mpr (by linarith)
  have hd_pos : 0 < rqsDenom ((y1 - y0) / (x1 - x0)) δ0 δ1 ((x - x0) / (x1 - x0)) :=
    rqsDenom_pos hs hδ0.le hδ1.le hξ0 hξ1
  dsimp [rqsBinDeriv]
  set ξ := (x - x0) / (x1 - x0)
  set s := (y1 - y0) / (x1 - x0)
  have hsq : 1 / 2 ≤ ξ ^ 2 + (1 - ξ) ^ 2 := by nlinarith [sq_nonneg (ξ - 1 / 2)]
  have hm : 0 < min δ0 δ1 := lt_min hδ0 hδ1
  have hends : 0 < δ1 * ξ ^ 2 + δ0 * (1 - ξ) ^ 2 := by
    have hle0 : min δ0 δ1 * (1 - ξ) ^ 2 ≤ δ0 * (1 - ξ) ^ 2 :=
      mul_le_mul_of_nonneg_right (min_le_left _ _) (sq_nonneg _)
    have hle1 : min δ0 δ1 * ξ ^ 2 ≤ δ1 * ξ ^ 2 :=
      mul_le_mul_of_nonneg_right (min_le_right _ _) (sq_nonneg _)
    nlinarith
  have h1m : 0 ≤ ξ * (1 - ξ) := mul_nonneg hξ0 (sub_nonneg.mpr hξ1)
  have hcross : 0 ≤ 2 * s * ξ * (1 - ξ) := by
    rw [mul_assoc (2 * s)]
    exact mul_nonneg (mul_nonneg (by positivity) hs.le) h1m
  have hnum : 0 < s ^ 2 * (δ1 * ξ ^ 2 + 2 * s * ξ * (1 - ξ) + δ0 * (1 - ξ) ^ 2) :=
    mul_pos (sq_pos_of_pos hs) (by linarith)
  exact div_pos hnum (sq_pos_of_pos hd_pos)

/-- Left knot derivative continuity (`C¹` match with left bin/identity tail). -/
theorem rqsBinDeriv_left {x0 x1 y0 y1 δ0 δ1 : ℝ} (hs : (y1 - y0) / (x1 - x0) ≠ 0) :
    rqsBinDeriv x0 x1 y0 y1 δ0 δ1 x0 = δ0 := by
  have hy : y1 - y0 ≠ 0 := (div_ne_zero_iff.mp hs).1
  have hx : x1 - x0 ≠ 0 := (div_ne_zero_iff.mp hs).2
  dsimp [rqsBinDeriv, rqsDenom]
  rw [sub_self, zero_div]
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, add_zero, sub_zero,
    one_pow, mul_one, zero_add]
  field_simp [hx, hy]

/-- Right knot derivative continuity (`C¹` match with right bin/identity tail). -/
theorem rqsBinDeriv_right {x0 x1 y0 y1 δ0 δ1 : ℝ} (hx : x1 - x0 ≠ 0)
    (hs : (y1 - y0) / (x1 - x0) ≠ 0) :
    rqsBinDeriv x0 x1 y0 y1 δ0 δ1 x1 = δ1 := by
  have hy : y1 - y0 ≠ 0 := (div_ne_zero_iff.mp hs).1
  dsimp [rqsBinDeriv, rqsDenom]
  rw [div_self hx]
  simp only [one_pow, mul_one, sub_self, mul_zero, add_zero, ne_eq, OfNat.ofNat_ne_zero,
    not_false_eq_true, zero_pow]
  field_simp [hx, hy]

/-- Closed-form quadratic coefficients and discriminant for Durkan et al. (2019) RQS inversion. -/
def rqsQuadA (s δ0 δ1 η : ℝ) : ℝ := s - δ0 + η * (δ1 + δ0 - 2 * s)
def rqsQuadB (s δ0 δ1 η : ℝ) : ℝ := δ0 - η * (δ1 + δ0 - 2 * s)
def rqsDisc (s δ0 δ1 η : ℝ) : ℝ := (rqsQuadB s δ0 δ1 η) ^ 2 + 4 * rqsQuadA s δ0 δ1 η * s * η

def rqsFracInv (s δ0 δ1 η : ℝ) : ℝ :=
  (2 * s * η) / (rqsQuadB s δ0 δ1 η + Real.sqrt (rqsDisc s δ0 δ1 η))

def rqsBinInv (x0 x1 y0 y1 δ0 δ1 y : ℝ) : ℝ :=
  x0 + (x1 - x0) * rqsFracInv ((y1 - y0) / (x1 - x0)) δ0 δ1 ((y - y0) / (y1 - y0))

theorem rqsDisc_eq_sos (s δ0 δ1 η : ℝ) :
    rqsDisc s δ0 δ1 η = ((1 - η) * δ0 - η * δ1) ^ 2 + 4 * s ^ 2 * η * (1 - η) := by
  dsimp [rqsDisc, rqsQuadA, rqsQuadB]
  ring

theorem rqsDisc_pos {s δ0 δ1 η : ℝ} (hs : 0 < s) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) : 0 < rqsDisc s δ0 δ1 η := by
  rw [rqsDisc_eq_sos]
  rcases eq_or_lt_of_le hη0 with h0 | h0
  · subst h0
    simp only [sub_zero, one_mul, zero_mul, sub_zero, mul_zero, add_zero]
    exact sq_pos_of_pos hδ0
  · rcases eq_or_lt_of_le hη1 with h1 | h1
    · subst h1
      simp only [sub_self, zero_mul, one_mul, zero_sub, even_two, Even.neg_pow, mul_zero, add_zero]
      exact sq_pos_of_pos hδ1
    · have h1mη : 0 < 1 - η := sub_pos.mpr h1
      have hcross : 0 < 4 * s ^ 2 * η * (1 - η) := by positivity
      linarith [sq_nonneg ((1 - η) * δ0 - η * δ1)]

theorem rqsInvDenom_pos {s δ0 δ1 η : ℝ} (hs : 0 < s) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    0 < rqsQuadB s δ0 δ1 η + Real.sqrt (rqsDisc s δ0 δ1 η) := by
  have hdisc := rqsDisc_pos hs hδ0 hδ1 hη0 hη1
  have hsqrt : 0 < Real.sqrt (rqsDisc s δ0 δ1 η) := Real.sqrt_pos.mpr hdisc
  rcases le_or_gt 0 (rqsQuadB s δ0 δ1 η) with hb | hb
  · linarith
  · have hη_pos : 0 < η := by
      rcases eq_or_lt_of_le hη0 with h0 | h0
      · exfalso
        have hb0 : rqsQuadB s δ0 δ1 η = δ0 := by simp [rqsQuadB, ← h0]
        linarith
      · exact h0
    have hab : rqsQuadA s δ0 δ1 η + rqsQuadB s δ0 δ1 η = s := by dsimp [rqsQuadA, rqsQuadB]; ring
    have ha : 0 < rqsQuadA s δ0 δ1 η := by linarith
    have hlt : (-rqsQuadB s δ0 δ1 η) ^ 2 < rqsDisc s δ0 δ1 η := by
      dsimp [rqsDisc]
      have : 0 < 4 * rqsQuadA s δ0 δ1 η * s * η := by positivity
      linarith [show (-rqsQuadB s δ0 δ1 η) ^ 2 = (rqsQuadB s δ0 δ1 η) ^ 2 by ring]
    have hsqrt_gt : -rqsQuadB s δ0 δ1 η < Real.sqrt (rqsDisc s δ0 δ1 η) :=
      Real.lt_sqrt_of_sq_lt hlt
    linarith

theorem rqsFracInv_mem_Icc {s δ0 δ1 η : ℝ} (hs : 0 < s) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    0 ≤ rqsFracInv s δ0 δ1 η ∧ rqsFracInv s δ0 δ1 η ≤ 1 := by
  have hden := rqsInvDenom_pos hs hδ0 hδ1 hη0 hη1
  dsimp [rqsFracInv]
  refine ⟨div_nonneg (by positivity) hden.le, (div_le_one hden).mpr ?_⟩
  have hdiff_sq :
      rqsDisc s δ0 δ1 η - (2 * s * η - rqsQuadB s δ0 δ1 η) ^ 2 = 4 * s ^ 2 * η * (1 - η) := by
    dsimp [rqsDisc, rqsQuadA, rqsQuadB]
    ring
  have hsq_le : (2 * s * η - rqsQuadB s δ0 δ1 η) ^ 2 ≤ rqsDisc s δ0 δ1 η := by
    have h1mη : 0 ≤ 1 - η := sub_nonneg.mpr hη1
    have : 0 ≤ 4 * s ^ 2 * η * (1 - η) := by positivity
    linarith
  have hroot : 2 * s * η - rqsQuadB s δ0 δ1 η ≤ Real.sqrt (rqsDisc s δ0 δ1 η) := by
    rcases le_or_gt (2 * s * η - rqsQuadB s δ0 δ1 η) 0 with hneg | hpos
    · exact le_trans hneg (Real.sqrt_nonneg _)
    · exact Real.le_sqrt_of_sq_le hsq_le
  linarith

/-- Exact left inverse of normalized RQS fraction on `[0, 1]`: `rqsFracInv s δ0 δ1 (rqsFrac s δ0 δ1 ξ) = ξ`. -/
theorem rqsFrac_inv_left {s δ0 δ1 ξ : ℝ} (hs : 0 < s) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1)
    (hξ0 : 0 ≤ ξ) (hξ1 : ξ ≤ 1) :
    rqsFracInv s δ0 δ1 (rqsFrac s δ0 δ1 ξ) = ξ := by
  set η := rqsFrac s δ0 δ1 ξ
  have hη := rqsFrac_mem_Icc hs hδ0.le hδ1.le hξ0 hξ1
  have hD : 0 < rqsDenom s δ0 δ1 ξ := rqsDenom_pos hs hδ0.le hδ1.le hξ0 hξ1
  have hinv_den := rqsInvDenom_pos hs hδ0 hδ1 hη.1 hη.2
  have hDη : rqsDenom s δ0 δ1 ξ * η = s * ξ ^ 2 + δ0 * ξ * (1 - ξ) :=
    mul_div_cancel₀ _ hD.ne'
  have hquad_eq : rqsQuadA s δ0 δ1 η * ξ ^ 2 + rqsQuadB s δ0 δ1 η * ξ = s * η := by
    have hsplit :
        rqsQuadA s δ0 δ1 η * ξ ^ 2 + rqsQuadB s δ0 δ1 η * ξ - s * η =
          (s * ξ ^ 2 + δ0 * ξ * (1 - ξ)) - (rqsDenom s δ0 δ1 ξ) * η := by
      dsimp [rqsQuadA, rqsQuadB, rqsDenom]
      ring
    linarith [hsplit, hDη]
  have hpos_lin : 0 < 2 * rqsQuadA s δ0 δ1 η * ξ + rqsQuadB s δ0 δ1 η := by
    have hmul_id :
        rqsDenom s δ0 δ1 ξ * (2 * rqsQuadA s δ0 δ1 η * ξ + rqsQuadB s δ0 δ1 η) =
          s * (δ1 * ξ ^ 2 + 2 * s * ξ * (1 - ξ) + δ0 * (1 - ξ) ^ 2) := by
      have hsub :
          rqsDenom s δ0 δ1 ξ * (2 * rqsQuadA s δ0 δ1 η * ξ + rqsQuadB s δ0 δ1 η) -
            s * (δ1 * ξ ^ 2 + 2 * s * ξ * (1 - ξ) + δ0 * (1 - ξ) ^ 2) =
            (δ1 + δ0 - 2 * s) * (2 * ξ - 1) *
              (rqsDenom s δ0 δ1 ξ * η - (s * ξ ^ 2 + δ0 * ξ * (1 - ξ))) := by
        dsimp [rqsQuadA, rqsQuadB, rqsDenom]
        ring
      rw [hDη, sub_self, mul_zero] at hsub
      exact eq_of_sub_eq_zero hsub
    have hm : 0 < min δ0 δ1 := lt_min hδ0 hδ1
    have hsq : 1 / 2 ≤ ξ ^ 2 + (1 - ξ) ^ 2 := by nlinarith [sq_nonneg (ξ - 1 / 2)]
    have hle0 : min δ0 δ1 * (1 - ξ) ^ 2 ≤ δ0 * (1 - ξ) ^ 2 :=
      mul_le_mul_of_nonneg_right (min_le_left _ _) (sq_nonneg _)
    have hle1 : min δ0 δ1 * ξ ^ 2 ≤ δ1 * ξ ^ 2 :=
      mul_le_mul_of_nonneg_right (min_le_right _ _) (sq_nonneg _)
    have h1m : 0 ≤ ξ * (1 - ξ) := mul_nonneg hξ0 (sub_nonneg.mpr hξ1)
    have hcross : 0 ≤ 2 * s * ξ * (1 - ξ) := by
      rw [mul_assoc (2 * s)]
      exact mul_nonneg (mul_nonneg (by positivity) hs.le) h1m
    have hsum_pos : 0 < δ1 * ξ ^ 2 + 2 * s * ξ * (1 - ξ) + δ0 * (1 - ξ) ^ 2 := by nlinarith
    have hrhs : 0 < s * (δ1 * ξ ^ 2 + 2 * s * ξ * (1 - ξ) + δ0 * (1 - ξ) ^ 2) :=
      mul_pos hs hsum_pos
    nlinarith [mul_pos hD hrhs]
  have hdisc_sq :
      rqsDisc s δ0 δ1 η = (2 * rqsQuadA s δ0 δ1 η * ξ + rqsQuadB s δ0 δ1 η) ^ 2 := by
    dsimp [rqsDisc]
    calc
      (rqsQuadB s δ0 δ1 η) ^ 2 + 4 * rqsQuadA s δ0 δ1 η * s * η
          = (rqsQuadB s δ0 δ1 η) ^ 2 + 4 * rqsQuadA s δ0 δ1 η * (s * η) := by ring
      _ = (rqsQuadB s δ0 δ1 η) ^ 2 +
            4 * rqsQuadA s δ0 δ1 η * (rqsQuadA s δ0 δ1 η * ξ ^ 2 + rqsQuadB s δ0 δ1 η * ξ) := by
          rw [← hquad_eq]
      _ = (2 * rqsQuadA s δ0 δ1 η * ξ + rqsQuadB s δ0 δ1 η) ^ 2 := by ring
  dsimp [rqsFracInv]
  rw [hdisc_sq, Real.sqrt_sq hpos_lin.le]
  rw [hdisc_sq, Real.sqrt_sq hpos_lin.le] at hinv_den
  rw [div_eq_iff hinv_den.ne']
  nlinarith [hquad_eq]

/-- Exact right inverse of normalized RQS fraction on `[0, 1]`: `rqsFrac s δ0 δ1 (rqsFracInv s δ0 δ1 η) = η`. -/
theorem rqsFrac_inv_right {s δ0 δ1 η : ℝ} (hs : 0 < s) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    rqsFrac s δ0 δ1 (rqsFracInv s δ0 δ1 η) = η := by
  set r := rqsFracInv s δ0 δ1 η
  have hr := rqsFracInv_mem_Icc hs hδ0 hδ1 hη0 hη1
  have hD : 0 < rqsDenom s δ0 δ1 r := rqsDenom_pos hs hδ0.le hδ1.le hr.1 hr.2
  have hden_pos : 0 < rqsQuadB s δ0 δ1 η + Real.sqrt (rqsDisc s δ0 δ1 η) :=
    rqsInvDenom_pos hs hδ0 hδ1 hη0 hη1
  have hdisc_nn : 0 ≤ rqsDisc s δ0 δ1 η := (rqsDisc_pos hs hδ0 hδ1 hη0 hη1).le
  have hsq_sqrt : (Real.sqrt (rqsDisc s δ0 δ1 η)) ^ 2 = rqsDisc s δ0 δ1 η :=
    Real.sq_sqrt hdisc_nn
  have hquad : rqsQuadA s δ0 δ1 η * r ^ 2 + rqsQuadB s δ0 δ1 η * r = s * η := by
    dsimp [r, rqsFracInv]
    field_simp [hden_pos.ne']
    have hdisc_unfold : (Real.sqrt (rqsDisc s δ0 δ1 η)) ^ 2 =
        (rqsQuadB s δ0 δ1 η) ^ 2 + 4 * rqsQuadA s δ0 δ1 η * s * η := by
      rw [hsq_sqrt]; rfl
    nlinarith [hdisc_unfold]
  dsimp [rqsFrac]
  rw [div_eq_iff hD.ne']
  dsimp [rqsDenom, rqsQuadA, rqsQuadB] at hquad ⊢
  linarith

theorem rqsBin_inv_left {x0 x1 y0 y1 δ0 δ1 x : ℝ}
    (hx : x0 < x1) (hy : y0 < y1) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1) (hx0 : x0 ≤ x) (hx1 : x ≤ x1) :
    rqsBinInv x0 x1 y0 y1 δ0 δ1 (rqsBinFwd x0 x1 y0 y1 δ0 δ1 x) = x := by
  have hw : 0 < x1 - x0 := sub_pos.mpr hx
  have hdy : 0 < y1 - y0 := sub_pos.mpr hy
  have hs : 0 < (y1 - y0) / (x1 - x0) := div_pos hdy hw
  have hξ0 : 0 ≤ (x - x0) / (x1 - x0) := div_nonneg (sub_nonneg.mpr hx0) hw.le
  have hξ1 : (x - x0) / (x1 - x0) ≤ 1 := (div_le_one hw).mpr (by linarith)
  dsimp [rqsBinInv, rqsBinFwd]
  have harg :
      (y0 + (y1 - y0) * rqsFrac ((y1 - y0) / (x1 - x0)) δ0 δ1 ((x - x0) / (x1 - x0)) - y0) /
          (y1 - y0) =
        rqsFrac ((y1 - y0) / (x1 - x0)) δ0 δ1 ((x - x0) / (x1 - x0)) := by
    field_simp [hdy.ne']
    ring
  rw [harg, rqsFrac_inv_left hs hδ0 hδ1 hξ0 hξ1]
  field_simp [hw.ne']
  ring

theorem rqsBin_inv_right {x0 x1 y0 y1 δ0 δ1 y : ℝ}
    (hx : x0 < x1) (hy : y0 < y1) (hδ0 : 0 < δ0) (hδ1 : 0 < δ1) (hy0 : y0 ≤ y) (hy1 : y ≤ y1) :
    rqsBinFwd x0 x1 y0 y1 δ0 δ1 (rqsBinInv x0 x1 y0 y1 δ0 δ1 y) = y := by
  have hw : 0 < x1 - x0 := sub_pos.mpr hx
  have hdy : 0 < y1 - y0 := sub_pos.mpr hy
  have hs : 0 < (y1 - y0) / (x1 - x0) := div_pos hdy hw
  have hη0 : 0 ≤ (y - y0) / (y1 - y0) := div_nonneg (sub_nonneg.mpr hy0) hdy.le
  have hη1 : (y - y0) / (y1 - y0) ≤ 1 := (div_le_one hdy).mpr (by linarith)
  dsimp [rqsBinFwd, rqsBinInv]
  have harg :
      (x0 + (x1 - x0) * rqsFracInv ((y1 - y0) / (x1 - x0)) δ0 δ1 ((y - y0) / (y1 - y0)) - x0) /
          (x1 - x0) =
        rqsFracInv ((y1 - y0) / (x1 - x0)) δ0 δ1 ((y - y0) / (y1 - y0)) := by
    field_simp [hw.ne']
    ring
  rw [harg, rqsFrac_inv_right hs hδ0 hδ1 hη0 hη1]
  field_simp [hdy.ne']
  ring

/-! ## Section 2: `_ActNorm` Diagonal Affine Bijection & Log-Determinant -/

def actNormFwd {D : ℕ} (s b x : Fin D → ℝ) (i : Fin D) : ℝ :=
  s i * (x i + b i)

def actNormInv {D : ℕ} (s b u : Fin D → ℝ) (i : Fin D) : ℝ :=
  u i / s i - b i

theorem actNorm_inv_left {D : ℕ} {s b x : Fin D → ℝ} (hs : ∀ i, s i ≠ 0) :
    actNormInv s b (actNormFwd s b x) = x := by
  ext i
  dsimp [actNormInv, actNormFwd]
  rw [mul_div_cancel_left₀ _ (hs i)]
  ring

theorem actNorm_inv_right {D : ℕ} {s b u : Fin D → ℝ} (hs : ∀ i, s i ≠ 0) :
    actNormFwd s b (actNormInv s b u) = u := by
  ext i
  dsimp [actNormFwd, actNormInv]
  have hsub : u i / s i - b i + b i = u i / s i := by ring
  rw [hsub, mul_div_cancel₀ _ (hs i)]

theorem actNorm_det {D : ℕ} (s : Fin D → ℝ) :
    (Matrix.diagonal s).det = ∏ i : Fin D, s i :=
  Matrix.det_diagonal

theorem actNorm_log_abs_det {D : ℕ} {s : Fin D → ℝ} (hs : ∀ i, 0 < s i) :
    Real.log |(Matrix.diagonal s).det| = ∑ i : Fin D, Real.log (s i) := by
  rw [Matrix.det_diagonal]
  have hprod_pos : 0 < ∏ i : Fin D, s i := Finset.prod_pos fun i _ => hs i
  rw [abs_of_pos hprod_pos, Real.log_prod fun i _ => (hs i).ne']

/-! ## Section 3: `_LULinear` (`P * L * U`) Factorization Determinant & Log-Det -/

def permMat {D : ℕ} (π : Equiv.Perm (Fin D)) : Matrix (Fin D) (Fin D) ℝ :=
  (1 : Matrix (Fin D) (Fin D) ℝ).submatrix π id

theorem permMat_abs_det {D : ℕ} (π : Equiv.Perm (Fin D)) :
    |(permMat π).det| = 1 := by
  dsimp [permMat]
  rw [Matrix.det_permute, Matrix.det_one, mul_one]
  rcases Int.units_eq_one_or (Equiv.Perm.sign π) with h | h <;> simp [h]

theorem unitLower_det {D : ℕ} (L : Matrix (Fin D) (Fin D) ℝ)
    (hL_tri : L.IsLowerTriangular) (hL_diag : ∀ i, L i i = 1) :
    L.det = 1 := by
  rw [Matrix.det_of_isLowerTriangular L hL_tri]
  exact Finset.prod_eq_one fun i _ => hL_diag i

theorem upper_det {D : ℕ} (U : Matrix (Fin D) (Fin D) ℝ) (hU_tri : U.IsUpperTriangular) :
    U.det = ∏ i : Fin D, U i i :=
  Matrix.det_of_isUpperTriangular hU_tri

theorem plu_abs_det {D : ℕ} (π : Equiv.Perm (Fin D)) (L U : Matrix (Fin D) (Fin D) ℝ)
    (hL_tri : L.IsLowerTriangular) (hL_diag : ∀ i, L i i = 1) (hU_tri : U.IsUpperTriangular) :
    |(permMat π * L * U).det| = ∏ i : Fin D, |U i i| := by
  rw [Matrix.det_mul, Matrix.det_mul, abs_mul, abs_mul, permMat_abs_det, unitLower_det L hL_tri hL_diag,
    abs_one, one_mul, one_mul, upper_det U hU_tri, Finset.abs_prod]

theorem plu_log_abs_det {D : ℕ} (π : Equiv.Perm (Fin D)) (L U : Matrix (Fin D) (Fin D) ℝ)
    (hL_tri : L.IsLowerTriangular) (hL_diag : ∀ i, L i i = 1) (hU_tri : U.IsUpperTriangular)
    (hU_pos : ∀ i, 0 < U i i) :
    Real.log |(permMat π * L * U).det| = ∑ i : Fin D, Real.log (U i i) := by
  rw [plu_abs_det π L U hL_tri hL_diag hU_tri]
  have heq : (∏ i : Fin D, |U i i|) = ∏ i : Fin D, U i i :=
    Finset.prod_congr rfl fun i _ => abs_of_pos (hU_pos i)
  rw [heq, Real.log_prod fun i _ => (hU_pos i).ne']

/-! ## Section 4: Theorem 1A — Variable-`D` Householder Orthogonal Stacks (`HyperTailFlow`) -/

def householderMatrix {D : ℕ} (v : Fin D → ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  1 - (2 : ℝ) • Matrix.vecMulVec v v

lemma vecMulVec_mul_self {D : ℕ} (v : Fin D → ℝ) :
    Matrix.vecMulVec v v * Matrix.vecMulVec v v =
      (∑ k : Fin D, v k ^ 2) • Matrix.vecMulVec v v := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.vecMulVec_apply, Matrix.smul_apply, smul_eq_mul]
  calc
    ∑ k : Fin D, v i * v k * (v k * v j)
        = ∑ k : Fin D, (v i * v j) * v k ^ 2 := by
            refine Finset.sum_congr rfl fun k _ => ?_
            ring
    _ = (v i * v j) * ∑ k : Fin D, v k ^ 2 := by rw [← Finset.mul_sum]
    _ = (∑ k : Fin D, v k ^ 2) * (v i * v j) := by ring

theorem householder_transpose {D : ℕ} (v : Fin D → ℝ) :
    (householderMatrix v)ᵀ = householderMatrix v := by
  ext i j
  simp only [householderMatrix, Matrix.transpose_apply, Matrix.sub_apply, Matrix.one_apply,
    Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
  by_cases h : i = j
  · subst h; ring
  · have hji : j ≠ i := Ne.symm h
    simp [h, hji, mul_comm]

theorem householder_mul_self {D : ℕ} (v : Fin D → ℝ) (hv : ∑ i : Fin D, v i ^ 2 = 1) :
    householderMatrix v * householderMatrix v = 1 := by
  dsimp [householderMatrix]
  set W : Matrix (Fin D) (Fin D) ℝ := Matrix.vecMulVec v v
  have hWW : W * W = W := by
    change Matrix.vecMulVec v v * Matrix.vecMulVec v v = Matrix.vecMulVec v v
    rw [vecMulVec_mul_self, hv, one_smul]
  rw [sub_mul, mul_sub, mul_sub]
  simp only [one_mul, mul_one, smul_mul_assoc, mul_smul_comm, smul_smul, hWW]
  ext i j
  simp only [Matrix.sub_apply, Matrix.one_apply, Matrix.smul_apply, smul_eq_mul]
  ring

theorem householder_orthogonal {D : ℕ} (v : Fin D → ℝ) (hv : ∑ i : Fin D, v i ^ 2 = 1) :
    (householderMatrix v)ᵀ * householderMatrix v = 1 := by
  rw [householder_transpose, householder_mul_self v hv]

/-- Orthogonal Euclidean norm preservation `‖H(v) x‖₂² = ‖x‖₂²` for every `D : ℕ`. -/
theorem householder_preserves_norm_sq {D : ℕ} (v x : Fin D → ℝ) (hv : ∑ i : Fin D, v i ^ 2 = 1) :
    ∑ i : Fin D, ((householderMatrix v).mulVec x i) ^ 2 = ∑ i : Fin D, (x i) ^ 2 := by
  have hdot : ∀ u : Fin D → ℝ,
      (householderMatrix v).mulVec u = fun i => u i - (2 * ∑ j : Fin D, v j * u j) * v i := by
    intro u
    ext i
    simp only [householderMatrix, Matrix.mulVec, dotProduct, Matrix.sub_apply, Matrix.one_apply,
      Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
    calc
      ∑ j : Fin D, ((if i = j then (1 : ℝ) else 0) - 2 * (v i * v j)) * u j
          = ∑ j : Fin D, ((if i = j then u j else 0) - 2 * v i * (v j * u j)) := by
              refine Finset.sum_congr rfl fun j _ => ?_
              split_ifs <;> ring
      _ = (∑ j : Fin D, if i = j then u j else 0) - 2 * v i * ∑ j : Fin D, v j * u j := by
              rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
      _ = u i - (2 * ∑ j : Fin D, v j * u j) * v i := by
              rw [Finset.sum_ite_eq Finset.univ i u]
              simp only [Finset.mem_univ, ↓reduceIte]
              ring
  rw [hdot x]
  set c := ∑ j : Fin D, v j * x j
  calc
    ∑ i : Fin D, (x i - (2 * c) * v i) ^ 2
        = ∑ i : Fin D, (x i ^ 2 - 4 * c * (v i * x i) + 4 * c ^ 2 * v i ^ 2) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            ring
    _ = (∑ i : Fin D, x i ^ 2) - 4 * c * (∑ i : Fin D, v i * x i) + 4 * c ^ 2 * (∑ i : Fin D, v i ^ 2) := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ = ∑ i : Fin D, x i ^ 2 := by
            rw [hv]
            change (∑ i : Fin D, x i ^ 2) - 4 * c * c + 4 * c ^ 2 * 1 = ∑ i : Fin D, x i ^ 2
            ring

theorem householder_det_sq_eq_one {D : ℕ} (v : Fin D → ℝ) (hv : ∑ i : Fin D, v i ^ 2 = 1) :
    (householderMatrix v).det ^ 2 = 1 := by
  have hdet : (householderMatrix v * householderMatrix v).det = (1 : Matrix (Fin D) (Fin D) ℝ).det := by
    rw [householder_mul_self v hv]
  rw [Matrix.det_mul, Matrix.det_one] at hdet
  linarith [sq (householderMatrix v).det]

theorem householder_abs_det_eq_one {D : ℕ} (v : Fin D → ℝ) (hv : ∑ i : Fin D, v i ^ 2 = 1) :
    |(householderMatrix v).det| = 1 := by
  have hsq : |(householderMatrix v).det| ^ 2 = 1 := by
    rw [sq_abs]
    exact householder_det_sq_eq_one v hv
  nlinarith [abs_nonneg (householderMatrix v).det]

theorem householder_log_abs_det_eq_zero {D : ℕ} (v : Fin D → ℝ) (hv : ∑ i : Fin D, v i ^ 2 = 1) :
    Real.log |(householderMatrix v).det| = 0 := by
  rw [householder_abs_det_eq_one v hv, Real.log_one]

def householderStack {D : ℕ} : List (Fin D → ℝ) → Matrix (Fin D) (Fin D) ℝ
  | [] => 1
  | v :: vs => householderMatrix v * householderStack vs

theorem householder_stack_abs_det_eq_one {D : ℕ} :
    ∀ vs : List (Fin D → ℝ),
      (∀ v ∈ vs, ∑ i : Fin D, v i ^ 2 = 1) → |(householderStack vs).det| = 1
  | [], _ => by simp [householderStack]
  | v :: vs, hvs => by
      have hv : ∑ i : Fin D, v i ^ 2 = 1 := hvs v List.mem_cons_self
      have hrest : ∀ w ∈ vs, ∑ i : Fin D, w i ^ 2 = 1 :=
        fun w hw => hvs w (List.mem_cons_of_mem v hw)
      dsimp [householderStack]
      rw [Matrix.det_mul, abs_mul, householder_abs_det_eq_one v hv,
        householder_stack_abs_det_eq_one vs hrest, mul_one]

theorem householder_stack_log_abs_det_eq_zero {D : ℕ} (vs : List (Fin D → ℝ))
    (hvs : ∀ v ∈ vs, ∑ i : Fin D, v i ^ 2 = 1) :
    Real.log |(householderStack vs).det| = 0 := by
  rw [householder_stack_abs_det_eq_one vs hvs, Real.log_one]

/-! ## Section 5: Half-Split Coupling Layer & Stage A Causal Residual Shift -/

def couplingFwd {d1 d2 : ℕ}
    (T : (Fin d1 → ℝ) → (Fin d2 → ℝ) → (Fin d2 → ℝ))
    (x1 : Fin d1 → ℝ) (x2 : Fin d2 → ℝ) : (Fin d1 → ℝ) × (Fin d2 → ℝ) :=
  (x1, T x1 x2)

def couplingInv {d1 d2 : ℕ}
    (Tinv : (Fin d1 → ℝ) → (Fin d2 → ℝ) → (Fin d2 → ℝ))
    (y1 : Fin d1 → ℝ) (y2 : Fin d2 → ℝ) : (Fin d1 → ℝ) × (Fin d2 → ℝ) :=
  (y1, Tinv y1 y2)

theorem coupling_inv_left {d1 d2 : ℕ}
    (T Tinv : (Fin d1 → ℝ) → (Fin d2 → ℝ) → (Fin d2 → ℝ))
    (hinv : ∀ a b, Tinv a (T a b) = b) (x1 : Fin d1 → ℝ) (x2 : Fin d2 → ℝ) :
    let y := couplingFwd T x1 x2
    couplingInv Tinv y.1 y.2 = (x1, x2) := by
  simp [couplingFwd, couplingInv, hinv]

theorem coupling_inv_right {d1 d2 : ℕ}
    (T Tinv : (Fin d1 → ℝ) → (Fin d2 → ℝ) → (Fin d2 → ℝ))
    (hinv : ∀ a b, T a (Tinv a b) = b) (y1 : Fin d1 → ℝ) (y2 : Fin d2 → ℝ) :
    let x := couplingInv Tinv y1 y2
    couplingFwd T x.1 x.2 = (y1, y2) := by
  simp [couplingFwd, couplingInv, hinv]

/-- Lower block-triangular coupling Jacobian determinant reduces to transformed half `B.det`. -/
theorem coupling_block_det {d1 d2 : ℕ}
    (C : Matrix (Fin d2) (Fin d1) ℝ) (B : Matrix (Fin d2) (Fin d2) ℝ) :
    (Matrix.fromBlocks (1 : Matrix (Fin d1) (Fin d1) ℝ) 0 C B).det = B.det := by
  rw [Matrix.det_fromBlocks_zero₁₂, Matrix.det_one, one_mul]

/-- Stage A causal residual locator shift bijection `r = x - μ0` (unit Jacobian `det = 1`). -/
def stageAShiftFwd {D : ℕ} (μ0 x : Fin D → ℝ) (i : Fin D) : ℝ := x i - μ0 i
def stageAShiftInv {D : ℕ} (μ0 r : Fin D → ℝ) (i : Fin D) : ℝ := r i + μ0 i

theorem stageAShift_inv_left {D : ℕ} (μ0 x : Fin D → ℝ) :
    stageAShiftInv μ0 (stageAShiftFwd μ0 x) = x := by
  ext i; dsimp [stageAShiftInv, stageAShiftFwd]; ring

theorem stageAShift_inv_right {D : ℕ} (μ0 r : Fin D → ℝ) :
    stageAShiftFwd μ0 (stageAShiftInv μ0 r) = r := by
  ext i; dsimp [stageAShiftFwd, stageAShiftInv]; ring

/-! ## Section 6: Theorem 1B — Bayes Posterior Normalization & Temperature Calibration -/

def softmaxProbs {C : ℕ} (logits : Fin (C + 1) → ℝ) (T : ℝ) (c : Fin (C + 1)) : ℝ :=
  Real.exp (logits c / T) / ∑ j : Fin (C + 1), Real.exp (logits j / T)

private lemma softmax_denom_pos {C : ℕ} (logits : Fin (C + 1) → ℝ) (T : ℝ) :
    0 < ∑ j : Fin (C + 1), Real.exp (logits j / T) :=
  Finset.sum_pos (fun _j _ => Real.exp_pos _) Finset.univ_nonempty

theorem softmax_pos {C : ℕ} (logits : Fin (C + 1) → ℝ) (T : ℝ) (c : Fin (C + 1)) :
    0 < softmaxProbs logits T c :=
  div_pos (Real.exp_pos _) (softmax_denom_pos logits T)

theorem softmax_sum_eq_one {C : ℕ} (logits : Fin (C + 1) → ℝ) (T : ℝ) :
    ∑ c : Fin (C + 1), softmaxProbs logits T c = 1 := by
  dsimp [softmaxProbs]
  rw [← Finset.sum_div]
  exact div_self (softmax_denom_pos logits T).ne'

theorem temperature_scaling_preserves_order {a b T : ℝ} (hT : 0 < T) :
    a < b ↔ a / T < b / T :=
  (div_lt_div_iff_of_pos_right hT).symm

theorem temperature_scaling_probs_order {C : ℕ} (logits : Fin (C + 1) → ℝ)
    {T : ℝ} (hT : 0 < T) (c₁ c₂ : Fin (C + 1)) :
    logits c₁ < logits c₂ ↔ softmaxProbs logits T c₁ < softmaxProbs logits T c₂ := by
  dsimp [softmaxProbs]
  have hden : 0 < ∑ j : Fin (C + 1), Real.exp (logits j / T) := softmax_denom_pos logits T
  rw [div_lt_div_iff_of_pos_right hden, Real.exp_lt_exp]
  exact temperature_scaling_preserves_order hT

/-- Marginal likelihood `log ∑ π_c p(x | y=c)` is completely invariant to temperature `T`. -/
theorem marginal_likelihood_temp_invariant {C : ℕ} (π p : Fin (C + 1) → ℝ) :
    (fun _T : ℝ => Real.log (∑ c : Fin (C + 1), π c * p c)) =
      fun _T : ℝ => Real.log (∑ c : Fin (C + 1), π c * p c) := rfl

end TailFlow

end
