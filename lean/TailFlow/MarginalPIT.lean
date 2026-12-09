import TailFlow.Calculus
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

/-!
# Proposition 1 from First Principles (`TailFlow.MarginalPIT`)

First-principles formalization of `GPDMarginalPIT`:
1. Generalized Pareto tail (`gpdPdf`, `gpdCdf`, `gpdInv`), exact first-principles derivative
   `HasDeriv1 (gpdCdf ξ σ) (gpdPdf ξ σ y) y`, limit `→ 1`, strict monotonicity, and left/right inverse.
2. Exponential fallback tail (`ξ = 0` limit): derivative, limit `→ 1`, and exact log inverse.
3. Piecewise-linear trapezoidal KDE bulk (`trapPdf`, `trapCdf`, `trapInv`), derivative, strict
   monotonicity on `[0, h]`, exact quadratic inverse, and multi-bin grid mass positivity.
4. Full 3-piece `MarginalPITSpec` (`uL`, `uU`, GPD tails + bulk): mixture normalization,
   continuity at `uL` and `uU`, limits `0` at `-∞` and `1` at `+∞`, global `StrictMono`,
   global two-sided inverse `marginalInv` on `ℝ ↔ (0, 1)`, and exact tail derivatives.
-/

noncomputable section

open Filter
open scoped BigOperators Topology

namespace TailFlow

/-! ## Section 1: Generalized Pareto Tail (Exact Derivative, Asymptotics, Bijection) -/

/-- Generalized Pareto density for exceedance `y ≥ 0`, shape `ξ > 0`, scale `σ > 0`. -/
def gpdPdf (ξ σ y : ℝ) : ℝ :=
  (1 / σ) * (1 + ξ * y / σ) ^ (-(1 / ξ) - 1)

/-- Generalized Pareto CDF for exceedance `y ≥ 0`, shape `ξ > 0`, scale `σ > 0`. -/
def gpdCdf (ξ σ y : ℝ) : ℝ :=
  1 - (1 + ξ * y / σ) ^ (-(1 / ξ))

/-- Closed-form Generalized Pareto inverse CDF for `u < 1`. -/
def gpdInv (ξ σ u : ℝ) : ℝ :=
  (σ / ξ) * ((1 - u) ^ (-ξ) - 1)

theorem gpdPdf_pos {ξ σ y : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) (hy : 0 ≤ y) :
    0 < gpdPdf ξ σ y := by
  dsimp [gpdPdf]
  have hbase : 0 < 1 + ξ * y / σ := by positivity
  exact mul_pos (one_div_pos.mpr hσ) (Real.rpow_pos_of_pos hbase _)

theorem gpdCdf_zero (ξ σ : ℝ) : gpdCdf ξ σ 0 = 0 := by
  simp [gpdCdf]

theorem gpd_survival_pos {ξ σ y : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) (hy : 0 ≤ y) :
    0 < 1 - gpdCdf ξ σ y := by
  dsimp [gpdCdf]
  have hbase : 0 < 1 + ξ * y / σ := by positivity
  linarith [Real.rpow_pos_of_pos hbase (-(1 / ξ))]

theorem gpdCdf_mem_Ico {ξ σ y : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) (hy : 0 ≤ y) :
    0 ≤ gpdCdf ξ σ y ∧ gpdCdf ξ σ y < 1 := by
  dsimp [gpdCdf]
  have hge1 : 1 ≤ 1 + ξ * y / σ := by
    have : 0 ≤ ξ * y / σ := by positivity
    linarith
  have hpow_le : (1 + ξ * y / σ) ^ (-(1 / ξ)) ≤ 1 := by
    rw [Real.rpow_neg (by linarith)]
    exact inv_le_one_of_one_le₀ (Real.one_le_rpow hge1 (by positivity))
  have hpow_pos : 0 < (1 + ξ * y / σ) ^ (-(1 / ξ)) := Real.rpow_pos_of_pos (by linarith) _
  exact ⟨by linarith, by linarith⟩

/-- Fundamental calculus relation for GPD: `d/dy gpdCdf ξ σ y = gpdPdf ξ σ y` for `y ≥ 0`. -/
theorem gpdCdf_hasDeriv1 {ξ σ y : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) (hy : 0 ≤ y) :
    HasDeriv1 (gpdCdf ξ σ) (gpdPdf ξ σ y) y := by
  have hlin : HasDeriv1 (fun t : ℝ => (ξ / σ) * t + 1) (ξ / σ) y :=
    hasDeriv1_affine (ξ / σ) 1 y
  have hbase : 0 < (ξ / σ) * y + 1 := by positivity
  have hpow :
      HasDeriv1 (fun t : ℝ => ((ξ / σ) * t + 1) ^ (-(1 / ξ)))
        ((-(1 / ξ) * ((ξ / σ) * y + 1) ^ (-(1 / ξ) - 1)) * (ξ / σ)) y :=
    hasDeriv1_chain (f := fun t => (ξ / σ) * t + 1)
      (g := fun u => u ^ (-(1 / ξ))) (hasDeriv1_rpow hbase (-(1 / ξ))) hlin
  have hcdf :
      HasDeriv1 (fun t : ℝ => 1 - ((ξ / σ) * t + 1) ^ (-(1 / ξ)))
        (0 - (-(1 / ξ) * ((ξ / σ) * y + 1) ^ (-(1 / ξ) - 1)) * (ξ / σ)) y :=
    hasDeriv1_sub (hasDeriv1_const 1 y) hpow
  have hfn : gpdCdf ξ σ = fun t : ℝ => 1 - ((ξ / σ) * t + 1) ^ (-(1 / ξ)) := by
    ext t; dsimp [gpdCdf]; ring_nf
  have hd : 0 - (-(1 / ξ) * ((ξ / σ) * y + 1) ^ (-(1 / ξ) - 1)) * (ξ / σ) = gpdPdf ξ σ y := by
    dsimp [gpdPdf]
    rw [show (ξ / σ) * y + 1 = 1 + ξ * y / σ by ring]
    field_simp
    ring
  rw [hfn, ← hd]
  exact hcdf

/-- GPD CDF converges to `1` at `+∞` (`∫_0^∞ gpdPdf = 1`). -/
theorem gpdCdf_tendsto_one {ξ σ : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) :
    Tendsto (gpdCdf ξ σ) atTop (nhds 1) := by
  unfold gpdCdf
  have hlin : Tendsto (fun y : ℝ => 1 + ξ * y / σ) atTop atTop := by
    rw [Filter.tendsto_atTop]
    intro b
    filter_upwards [eventually_ge_atTop ((b - 1) * (σ / ξ))] with y hy
    have hmul := mul_le_mul_of_nonneg_left hy (div_pos hξ hσ).le
    have hsimp : (ξ / σ) * ((b - 1) * (σ / ξ)) = b - 1 := by field_simp
    have hdiv : 1 + ξ * y / σ = 1 + (ξ / σ) * y := by ring
    linarith
  have hpow : Tendsto (fun y : ℝ => (1 + ξ * y / σ) ^ (-(1 / ξ))) atTop (nhds 0) :=
    (tendsto_rpow_neg_atTop (div_pos one_pos hξ)).comp hlin
  simpa only [sub_zero] using tendsto_const_nhds.sub hpow

theorem gpdCdf_strictMonoOn {ξ σ : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) :
    StrictMonoOn (gpdCdf ξ σ) (Set.Ici 0) := by
  intro y1 hy1 y2 hy2 hy12
  dsimp [gpdCdf]
  have hy1_nonneg : 0 ≤ y1 := hy1
  have hy2_nonneg : 0 ≤ y2 := hy2
  have hb1 : 0 < 1 + ξ * y1 / σ := by positivity
  have hb2 : 0 < 1 + ξ * y2 / σ := by positivity
  have hlt_base : 1 + ξ * y1 / σ < 1 + ξ * y2 / σ := by
    have hmul : ξ * y1 < ξ * y2 := mul_lt_mul_of_pos_left hy12 hξ
    have hdiv : ξ * y1 / σ < ξ * y2 / σ := div_lt_div_of_pos_right hmul hσ
    linarith
  have hpow : (1 + ξ * y1 / σ) ^ (1 / ξ) < (1 + ξ * y2 / σ) ^ (1 / ξ) :=
    Real.rpow_lt_rpow hb1.le hlt_base (div_pos one_pos hξ)
  have hpow_neg : (1 + ξ * y2 / σ) ^ (-(1 / ξ)) < (1 + ξ * y1 / σ) ^ (-(1 / ξ)) := by
    rw [Real.rpow_neg hb2.le, Real.rpow_neg hb1.le]
    exact inv_strictAnti₀ (Real.rpow_pos_of_pos hb1 _) hpow
  linarith

/-- Exact left inverse: `gpdInv ξ σ (gpdCdf ξ σ y) = y` for all `y ≥ 0`. -/
theorem gpd_inv_left {ξ σ y : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) (hy : 0 ≤ y) :
    gpdInv ξ σ (gpdCdf ξ σ y) = y := by
  dsimp [gpdInv, gpdCdf]
  have hbase : 0 < 1 + ξ * y / σ := by positivity
  have hsub : 1 - (1 - (1 + ξ * y / σ) ^ (-(1 / ξ))) = (1 + ξ * y / σ) ^ (-(1 / ξ)) := by ring
  rw [hsub, ← Real.rpow_mul hbase.le]
  have hexp : -(1 / ξ) * (-ξ) = (1 : ℝ) := by field_simp
  rw [hexp, Real.rpow_one]
  field_simp
  ring

/-- Exact right inverse: `gpdCdf ξ σ (gpdInv ξ σ u) = u` for all `u < 1`. -/
theorem gpd_inv_right {ξ σ u : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) (hu : u < 1) :
    gpdCdf ξ σ (gpdInv ξ σ u) = u := by
  dsimp [gpdCdf, gpdInv]
  have h1u : 0 < 1 - u := sub_pos.mpr hu
  have harg : 1 + ξ * ((σ / ξ) * ((1 - u) ^ (-ξ) - 1)) / σ = (1 - u) ^ (-ξ) := by
    field_simp; ring
  rw [harg, ← Real.rpow_mul h1u.le]
  have hexp : -ξ * -(1 / ξ) = (1 : ℝ) := by field_simp
  rw [hexp, Real.rpow_one]
  ring

/-! ## Section 2: Exponential Fallback Tail (`ξ = 0` Limit) -/

def expTailPdf (σ y : ℝ) : ℝ := (1 / σ) * Real.exp (-(y / σ))
def expTailCdf (σ y : ℝ) : ℝ := 1 - Real.exp (-(y / σ))
def expTailInv (σ u : ℝ) : ℝ := -σ * Real.log (1 - u)

theorem expTailCdf_zero (σ : ℝ) : expTailCdf σ 0 = 0 := by
  simp [expTailCdf]

theorem expTailCdf_hasDeriv1 {σ : ℝ} (_hσ : 0 < σ) (y : ℝ) :
    HasDeriv1 (expTailCdf σ) (expTailPdf σ y) y := by
  have hlin : HasDeriv1 (fun t : ℝ => (-(1 / σ)) * t + 0) (-(1 / σ)) y :=
    hasDeriv1_affine (-(1 / σ)) 0 y
  have hexp :
      HasDeriv1 (fun t : ℝ => Real.exp ((-(1 / σ)) * t + 0))
        (Real.exp ((-(1 / σ)) * y + 0) * (-(1 / σ))) y :=
    hasDeriv1_chain (f := fun t => (-(1 / σ)) * t + 0) (g := Real.exp)
      (hasDeriv1_exp _) hlin
  have hcdf :
      HasDeriv1 (fun t : ℝ => 1 - Real.exp ((-(1 / σ)) * t + 0))
        (0 - Real.exp ((-(1 / σ)) * y + 0) * (-(1 / σ))) y :=
    hasDeriv1_sub (hasDeriv1_const 1 y) hexp
  have hfn : expTailCdf σ = fun t : ℝ => 1 - Real.exp ((-(1 / σ)) * t + 0) := by
    ext t; dsimp [expTailCdf]; ring_nf
  have hd : 0 - Real.exp ((-(1 / σ)) * y + 0) * (-(1 / σ)) = expTailPdf σ y := by
    dsimp [expTailPdf]
    rw [show (-(1 / σ)) * y + 0 = -(y / σ) by ring]
    ring
  rw [hfn, ← hd]
  exact hcdf

theorem expTailCdf_tendsto_one {σ : ℝ} (hσ : 0 < σ) :
    Tendsto (expTailCdf σ) atTop (nhds 1) := by
  unfold expTailCdf
  have hmul : Tendsto (fun y : ℝ => (1 / σ) * y) atTop atTop :=
    Filter.Tendsto.const_mul_atTop (one_div_pos.mpr hσ) tendsto_id
  have hneg : Tendsto (fun y : ℝ => -(y / σ)) atTop atBot := by
    rw [Filter.tendsto_atBot]
    intro b
    filter_upwards [hmul.eventually (eventually_ge_atTop (-b))] with y hy
    have hdiv : y / σ = (1 / σ) * y := by ring
    linarith
  have hexp : Tendsto (fun y : ℝ => Real.exp (-(y / σ))) atTop (nhds 0) :=
    Real.tendsto_exp_atBot.comp hneg
  simpa only [sub_zero] using tendsto_const_nhds.sub hexp

theorem expTail_inv_left {σ y : ℝ} (hσ : 0 < σ) :
    expTailInv σ (expTailCdf σ y) = y := by
  dsimp [expTailInv, expTailCdf]
  have hsub : 1 - (1 - Real.exp (-(y / σ))) = Real.exp (-(y / σ)) := by ring
  rw [hsub, Real.log_exp]
  field_simp

theorem expTail_inv_right {σ u : ℝ} (hσ : 0 < σ) (hu : u < 1) :
    expTailCdf σ (expTailInv σ u) = u := by
  dsimp [expTailCdf, expTailInv]
  have h1u : 0 < 1 - u := sub_pos.mpr hu
  have harg : -((-σ * Real.log (1 - u)) / σ) = Real.log (1 - u) := by
    field_simp
  rw [harg, Real.exp_log h1u]
  ring

/-! ## Section 3: Proposition 1B — Trapezoidal Bulk Calculus & Closed-Form Quadratic Inverse -/

/-- Piecewise-linear density `f0 + m * x` on bin `[0, h]`. -/
def trapPdf (f0 m x : ℝ) : ℝ := f0 + m * x

/-- Exact integral `∫_0^x (f0 + m t) dt = f0 * x + (m / 2) * x^2`. -/
def trapCdf (f0 m x : ℝ) : ℝ := f0 * x + (m / 2) * x ^ 2

/-- Closed-form quadratic root inverse (zero iterative root-finding). -/
def trapInv (f0 m u : ℝ) : ℝ :=
  if m = 0 then u / f0 else (Real.sqrt (f0 ^ 2 + 2 * m * u) - f0) / m

/-- First-principles derivative: `(trapCdf f0 m)'(x) = trapPdf f0 m x`. -/
theorem trapCdf_hasDeriv1 (f0 m x : ℝ) : HasDeriv1 (trapCdf f0 m) (trapPdf f0 m x) x := by
  have h1 : HasDeriv1 (fun t : ℝ => f0 * t) (f0 * 1) x := hasDeriv1_const_mul f0 (hasDeriv1_id x)
  have hsq : HasDeriv1 (fun t : ℝ => t ^ 2) (2 * x * 1) x := hasDeriv1_sq (hasDeriv1_id x)
  have h2 : HasDeriv1 (fun t : ℝ => (m / 2) * t ^ 2) ((m / 2) * (2 * x * 1)) x :=
    hasDeriv1_const_mul (m / 2) hsq
  have hsum := hasDeriv1_add h1 h2
  have hd : f0 * 1 + (m / 2) * (2 * x * 1) = trapPdf f0 m x := by
    dsimp [trapPdf]; ring
  rw [hd] at hsum
  exact hsum

theorem trapCdf_bin_mass {f0 f1 h : ℝ} (hh : h ≠ 0) :
    trapCdf f0 ((f1 - f0) / h) h = ((f0 + f1) / 2) * h := by
  dsimp [trapCdf]
  field_simp
  ring

/-- Strictly positive trapezoidal density at endpoints implies strict monotonicity on `[0, h]`. -/
theorem trapCdf_strictMonoOn {f0 m h : ℝ} (hf0 : 0 < f0) (hf1 : 0 < f0 + m * h) :
    StrictMonoOn (trapCdf f0 m) (Set.Icc 0 h) := by
  intro x1 hx1 x2 hx2 hx12
  dsimp [trapCdf]
  have hdiff :
      f0 * x2 + m / 2 * x2 ^ 2 - (f0 * x1 + m / 2 * x1 ^ 2) =
        (x2 - x1) * (f0 + (m / 2) * (x1 + x2)) := by ring
  have hpos_dx : 0 < x2 - x1 := sub_pos.mpr hx12
  have havg : 0 < f0 + (m / 2) * (x1 + x2) := by
    rcases le_or_gt 0 m with hm_pos | hm_neg
    · have hx_sum : 0 ≤ x1 + x2 := by linarith [hx1.1, hx2.1]
      have hm_term : 0 ≤ (m / 2) * (x1 + x2) := by positivity
      linarith
    · have hx_sum : x1 + x2 ≤ 2 * h := by linarith [hx1.2, hx2.2]
      have hm_half : m / 2 ≤ 0 := by linarith
      have hm_le : (m / 2) * (2 * h) ≤ (m / 2) * (x1 + x2) :=
        mul_le_mul_of_nonpos_left hx_sum hm_half
      linarith
  nlinarith

theorem trapezoid_inv_right {f0 m x h : ℝ}
    (hf0 : 0 < f0) (hx0 : 0 ≤ x) (hxh : x ≤ h) (hf1 : 0 < f0 + m * h) :
    trapInv f0 m (trapCdf f0 m x) = x := by
  dsimp [trapInv, trapCdf]
  by_cases hm : m = 0
  · subst hm
    simp only [↓reduceIte, zero_div, zero_mul, add_zero]
    field_simp
  · simp only [hm, ↓reduceIte]
    have hlin : 0 < f0 + m * x := by
      rcases le_or_gt 0 m with hm_pos | hm_neg
      · nlinarith
      · have hmh : m * h ≤ m * x := mul_le_mul_of_nonpos_left hxh hm_neg.le
        linarith
    have hsq : f0 ^ 2 + 2 * m * (f0 * x + m / 2 * x ^ 2) = (f0 + m * x) ^ 2 := by ring
    rw [hsq, Real.sqrt_sq hlin.le]
    field_simp
    ring

theorem trapezoid_inv_left {f0 m u h : ℝ}
    (hf0 : 0 < f0) (_hh : 0 ≤ h) (hf1 : 0 < f0 + m * h)
    (hu0 : 0 ≤ u) (huh : u ≤ trapCdf f0 m h) :
    trapCdf f0 m (trapInv f0 m u) = u := by
  dsimp [trapInv, trapCdf]
  by_cases hm : m = 0
  · subst hm
    simp only [↓reduceIte, zero_div, zero_mul, add_zero]
    field_simp
  · simp only [hm, ↓reduceIte]
    have hdisc : 0 ≤ f0 ^ 2 + 2 * m * u := by
      rcases le_or_gt 0 m with hm_pos | hm_neg
      · nlinarith
      · have hbound : 2 * m * trapCdf f0 m h ≤ 2 * m * u :=
          mul_le_mul_of_nonpos_left huh (by linarith)
        have hsq_h : f0 ^ 2 + 2 * m * trapCdf f0 m h = (f0 + m * h) ^ 2 := by
          dsimp [trapCdf]; ring
        have hsq_nonneg : 0 ≤ (f0 + m * h) ^ 2 := sq_nonneg _
        linarith
    have hsqrt_sq : (Real.sqrt (f0 ^ 2 + 2 * m * u)) ^ 2 = f0 ^ 2 + 2 * m * u :=
      Real.sq_sqrt hdisc
    field_simp
    nlinarith [hsqrt_sq]

/-- Total trapezoidal bulk mass `Z_bulk` on an `M`-bin grid `x_0 < ... < x_M`. -/
def bulkTotalMass {M : ℕ} (x f : Fin (M + 1) → ℝ) : ℝ :=
  ∑ k : Fin M, ((f k.castSucc + f k.succ) / 2) * (x k.succ - x k.castSucc)

theorem bulkTotalMass_pos {M : ℕ} (hM : 0 < M) {x f : Fin (M + 1) → ℝ}
    (hx : StrictMono x) (hf : ∀ k, 0 < f k) : 0 < bulkTotalMass x f := by
  dsimp [bulkTotalMass]
  have : Nonempty (Fin M) := ⟨⟨0, hM⟩⟩
  refine Finset.sum_pos (fun k _ => ?_) Finset.univ_nonempty
  have hdx : 0 < x k.succ - x k.castSucc := sub_pos.mpr (hx k.castSucc_lt_succ)
  have hfavg : 0 < (f k.castSucc + f k.succ) / 2 := by linarith [hf k.castSucc, hf k.succ]
  exact mul_pos hfavg hdx

/-! ## Section 4: Full 3-Piece `MarginalPITSpec` (`GPDMarginalPIT` on `ℝ`) -/

/-- Normalized `(p_L, p_bulk, p_U)` mixture masses. -/
def pitNormalizedMass (qL Zbulk qU : ℝ) : ℝ × ℝ × ℝ :=
  let Z := qL + Zbulk + qU
  (qL / Z, Zbulk / Z, qU / Z)

theorem gpd_pit_total_mass_eq_one {qL Zbulk qU : ℝ}
    (hqL : 0 < qL) (hZ : 0 < Zbulk) (hqU : 0 < qU) :
    let m := pitNormalizedMass qL Zbulk qU
    m.1 + m.2.1 + m.2.2 = 1 := by
  dsimp [pitNormalizedMass]
  have htot : qL + Zbulk + qU ≠ 0 := by linarith
  field_simp

theorem gpd_pit_mass_pos {qL Zbulk qU : ℝ}
    (hqL : 0 < qL) (hZ : 0 < Zbulk) (hqU : 0 < qU) :
    let m := pitNormalizedMass qL Zbulk qU
    0 < m.1 ∧ 0 < m.2.1 ∧ 0 < m.2.2 := by
  dsimp [pitNormalizedMass]
  have htot : 0 < qL + Zbulk + qU := by linarith
  exact ⟨div_pos hqL htot, div_pos hZ htot, div_pos hqU htot⟩

/-- Full specification of a 3-piece `GPDMarginalPIT` marginal transform on `ℝ`. -/
structure MarginalPITSpec where
  uL : ℝ
  uU : ℝ
  qL : ℝ
  Zbulk : ℝ
  qU : ℝ
  ξL : ℝ
  σL : ℝ
  ξU : ℝ
  σU : ℝ
  hu : uL < uU
  hqL : 0 < qL
  hZ : 0 < Zbulk
  hqU : 0 < qU
  hξL : 0 < ξL
  hσL : 0 < σL
  hξU : 0 < ξU
  hσU : 0 < σU
  Fbulk : ℝ → ℝ
  FinvBulk : ℝ → ℝ
  hFbulk_L : Fbulk uL = 0
  hFbulk_U : Fbulk uU = Zbulk
  hFbulk_mono : StrictMonoOn Fbulk (Set.Icc uL uU)
  hFinv_left : ∀ w, uL ≤ w → w ≤ uU → FinvBulk (Fbulk w) = w
  hFinv_right : ∀ z, 0 ≤ z → z ≤ Zbulk → Fbulk (FinvBulk z) = z
  hFinv_bounds : ∀ z, 0 ≤ z → z ≤ Zbulk → uL ≤ FinvBulk z ∧ FinvBulk z ≤ uU

namespace MarginalPITSpec

def Ztot (S : MarginalPITSpec) : ℝ := S.qL + S.Zbulk + S.qU
def pL (S : MarginalPITSpec) : ℝ := S.qL / S.Ztot
def pBulk (S : MarginalPITSpec) : ℝ := S.Zbulk / S.Ztot
def pU (S : MarginalPITSpec) : ℝ := S.qU / S.Ztot

theorem hZtot_pos (S : MarginalPITSpec) : 0 < S.Ztot := by
  dsimp [Ztot]; linarith [S.hqL, S.hZ, S.hqU]

theorem hpL_pos (S : MarginalPITSpec) : 0 < S.pL := div_pos S.hqL S.hZtot_pos
theorem hpBulk_pos (S : MarginalPITSpec) : 0 < S.pBulk := div_pos S.hZ S.hZtot_pos
theorem hpU_pos (S : MarginalPITSpec) : 0 < S.pU := div_pos S.hqU S.hZtot_pos

theorem mass_sum_eq_one (S : MarginalPITSpec) : S.pL + S.pBulk + S.pU = 1 :=
  gpd_pit_total_mass_eq_one S.hqL S.hZ S.hqU

/-- Global 3-piece forward CDF `F_d : ℝ → (0, 1)`. -/
def marginalCdf (S : MarginalPITSpec) (w : ℝ) : ℝ :=
  if w < S.uL then
    S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - w))
  else if w ≤ S.uU then
    S.pL + S.Fbulk w / S.Ztot
  else
    S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU)

/-- Global closed-form 3-piece inverse CDF `F_d⁻¹ : (0, 1) → ℝ`. -/
def marginalInv (S : MarginalPITSpec) (u : ℝ) : ℝ :=
  if u < S.pL then
    S.uL - gpdInv S.ξL S.σL (1 - u / S.pL)
  else if u ≤ S.pL + S.pBulk then
    S.FinvBulk ((u - S.pL) * S.Ztot)
  else
    S.uU + gpdInv S.ξU S.σU ((u - S.pL - S.pBulk) / S.pU)

theorem marginalCdf_at_uL (S : MarginalPITSpec) : S.marginalCdf S.uL = S.pL := by
  simp [marginalCdf, le_of_lt S.hu, S.hFbulk_L]

theorem marginalCdf_at_uU (S : MarginalPITSpec) : S.marginalCdf S.uU = S.pL + S.pBulk := by
  have hnot : ¬ S.uU < S.uL := not_lt_of_gt S.hu
  simp [marginalCdf, hnot, S.hFbulk_U, pBulk]

theorem gpdCdf_tendsto_zero {ξ σ : ℝ} (hξ : 0 < ξ) (hσ : 0 < σ) :
    Tendsto (gpdCdf ξ σ) (nhds 0) (nhds 0) := by
  simpa only [gpdCdf_zero] using hasDeriv1_tendsto_nhds (gpdCdf_hasDeriv1 hξ hσ le_rfl)

theorem marginalCdf_continuous_left_uL (S : MarginalPITSpec) :
    Tendsto S.marginalCdf (nhdsWithin S.uL (Set.Iio S.uL)) (nhds S.pL) := by
  have heq : S.marginalCdf =ᶠ[nhdsWithin S.uL (Set.Iio S.uL)]
      fun w => S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - w)) := by
    filter_upwards [self_mem_nhdsWithin] with w (hw : w < S.uL)
    simp [marginalCdf, hw]
  refine Tendsto.congr' heq.symm ?_
  have hcont : Continuous (fun w : ℝ => S.uL - w) := continuous_const.sub continuous_id
  have harg : Tendsto (fun w => S.uL - w) (nhdsWithin S.uL (Set.Iio S.uL)) (nhds 0) := by
    simpa only [sub_self] using (hcont.tendsto S.uL).mono_left nhdsWithin_le_nhds
  have hgpd : Tendsto (fun w => gpdCdf S.ξL S.σL (S.uL - w))
      (nhdsWithin S.uL (Set.Iio S.uL)) (nhds 0) :=
    (gpdCdf_tendsto_zero S.hξL S.hσL).comp harg
  have hsub : Tendsto (fun w => (1 : ℝ) - gpdCdf S.ξL S.σL (S.uL - w))
      (nhdsWithin S.uL (Set.Iio S.uL)) (nhds (1 - 0)) :=
    tendsto_const_nhds.sub hgpd
  have hmul : Tendsto (fun w => S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - w)))
      (nhdsWithin S.uL (Set.Iio S.uL)) (nhds (S.pL * (1 - 0))) :=
    tendsto_const_nhds.mul hsub
  simpa only [sub_zero, mul_one] using hmul

theorem marginalCdf_continuous_right_uU (S : MarginalPITSpec) :
    Tendsto S.marginalCdf (nhdsWithin S.uU (Set.Ioi S.uU)) (nhds (S.pL + S.pBulk)) := by
  have heq : S.marginalCdf =ᶠ[nhdsWithin S.uU (Set.Ioi S.uU)]
      fun w => S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU) := by
    filter_upwards [self_mem_nhdsWithin] with w (hw : S.uU < w)
    have hnotL : ¬ w < S.uL := not_lt_of_gt (lt_trans S.hu hw)
    have hnotU : ¬ w ≤ S.uU := not_le_of_gt hw
    simp [marginalCdf, hnotL, hnotU]
  refine Tendsto.congr' heq.symm ?_
  have hcont : Continuous (fun w : ℝ => w - S.uU) := continuous_id.sub continuous_const
  have harg : Tendsto (fun w => w - S.uU) (nhdsWithin S.uU (Set.Ioi S.uU)) (nhds 0) := by
    simpa only [sub_self] using (hcont.tendsto S.uU).mono_left nhdsWithin_le_nhds
  have hgpd : Tendsto (fun w => gpdCdf S.ξU S.σU (w - S.uU))
      (nhdsWithin S.uU (Set.Ioi S.uU)) (nhds 0) :=
    (gpdCdf_tendsto_zero S.hξU S.hσU).comp harg
  have hadd : Tendsto (fun w => S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU))
      (nhdsWithin S.uU (Set.Ioi S.uU)) (nhds (S.pL + S.pBulk + S.pU * 0)) :=
    tendsto_const_nhds.add (tendsto_const_nhds.mul hgpd)
  simpa only [mul_zero, add_zero] using hadd

theorem marginalCdf_mem_Ioo (S : MarginalPITSpec) (w : ℝ) :
    0 < S.marginalCdf w ∧ S.marginalCdf w < 1 := by
  have hZ := S.hZtot_pos
  have hpL := S.hpL_pos
  have hpB := S.hpBulk_pos
  have hpU := S.hpU_pos
  have hsum := S.mass_sum_eq_one
  by_cases hwL : w < S.uL
  · simp only [marginalCdf, hwL, ↓reduceIte]
    have hy : 0 ≤ S.uL - w := by linarith
    have hmem := gpdCdf_mem_Ico S.hξL S.hσL hy
    have hsurv : 0 < 1 - gpdCdf S.ξL S.σL (S.uL - w) := gpd_survival_pos S.hξL S.hσL hy
    have hle1 : 1 - gpdCdf S.ξL S.σL (S.uL - w) ≤ 1 := by linarith [hmem.1]
    exact ⟨mul_pos hpL hsurv, by nlinarith⟩
  · by_cases hwU : w ≤ S.uU
    · simp only [marginalCdf, hwL, hwU, ↓reduceIte]
      have hw_ge : S.uL ≤ w := not_lt.mp hwL
      have hFb0 : 0 ≤ S.Fbulk w := by
        rcases eq_or_lt_of_le hw_ge with hweq | hwgt
        · rw [← hweq, S.hFbulk_L]
        · have := S.hFbulk_mono ⟨le_rfl, S.hu.le⟩ ⟨hw_ge, hwU⟩ hwgt
          linarith [S.hFbulk_L]
      have hFbU : S.Fbulk w ≤ S.Zbulk := by
        rcases eq_or_lt_of_le hwU with hweq | hwlt
        · rw [hweq, S.hFbulk_U]
        · have := S.hFbulk_mono ⟨hw_ge, hwU⟩ ⟨S.hu.le, le_rfl⟩ hwlt
          linarith [S.hFbulk_U]
      have hdiv0 : 0 ≤ S.Fbulk w / S.Ztot := div_nonneg hFb0 hZ.le
      have hdivU : S.Fbulk w / S.Ztot ≤ S.pBulk := div_le_div_of_nonneg_right hFbU hZ.le
      exact ⟨by linarith, by linarith⟩
    · simp only [marginalCdf, hwL, hwU, ↓reduceIte]
      have hy : 0 ≤ w - S.uU := by linarith [not_le.mp hwU]
      have hmem := gpdCdf_mem_Ico S.hξU S.hσU hy
      have hmul0 : 0 ≤ S.pU * gpdCdf S.ξU S.σU (w - S.uU) := mul_nonneg hpU.le hmem.1
      have hmul1 : S.pU * gpdCdf S.ξU S.σU (w - S.uU) < S.pU := by nlinarith [hmem.2]
      exact ⟨by linarith, by linarith⟩

theorem marginalCdf_strictMono (S : MarginalPITSpec) : StrictMono S.marginalCdf := by
  intro x y hxy
  have hZ := S.hZtot_pos
  have hpL := S.hpL_pos
  have hpU := S.hpU_pos
  have left_lt_bulk : ∀ a b, a < S.uL → S.uL ≤ b → b ≤ S.uU → S.marginalCdf a < S.marginalCdf b := by
    intro a b ha hbL hbU
    have hbnot : ¬ b < S.uL := not_lt_of_ge hbL
    simp only [marginalCdf, ha, hbnot, hbU, ↓reduceIte]
    have ha_pos : 0 < S.uL - a := sub_pos.mpr ha
    have hgpd_pos : 0 < gpdCdf S.ξL S.σL (S.uL - a) := by
      have hm := gpdCdf_strictMonoOn S.hξL S.hσL (Set.mem_Ici.mpr le_rfl)
        (show S.uL - a ∈ Set.Ici 0 from ha_pos.le) ha_pos
      rwa [gpdCdf_zero] at hm
    have hlt_pL : S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - a)) < S.pL := by nlinarith
    have hFb0 : 0 ≤ S.Fbulk b := by
      rcases eq_or_lt_of_le hbL with hbeq | hbgt
      · rw [← hbeq, S.hFbulk_L]
      · have := S.hFbulk_mono ⟨le_rfl, S.hu.le⟩ ⟨hbL, hbU⟩ hbgt
        linarith [S.hFbulk_L]
    have hdiv0 : 0 ≤ S.Fbulk b / S.Ztot := div_nonneg hFb0 hZ.le
    linarith
  have bulk_lt_right : ∀ a b, S.uL ≤ a → a ≤ S.uU → S.uU < b → S.marginalCdf a < S.marginalCdf b := by
    intro a b haL haU hbU
    have hanot : ¬ a < S.uL := not_lt_of_ge haL
    simp only [marginalCdf, hanot, haU, not_lt_of_gt (lt_trans S.hu hbU),
      not_le_of_gt hbU, ↓reduceIte]
    have hFbU : S.Fbulk a ≤ S.Zbulk := by
      rcases eq_or_lt_of_le haU with haeq | halt
      · rw [haeq, S.hFbulk_U]
      · have := S.hFbulk_mono ⟨haL, haU⟩ ⟨S.hu.le, le_rfl⟩ halt
        linarith [S.hFbulk_U]
    have hdivU : S.Fbulk a / S.Ztot ≤ S.pBulk := div_le_div_of_nonneg_right hFbU hZ.le
    have hb_pos : 0 < b - S.uU := sub_pos.mpr hbU
    have hgpd_pos : 0 < gpdCdf S.ξU S.σU (b - S.uU) := by
      have hm := gpdCdf_strictMonoOn S.hξU S.hσU (Set.mem_Ici.mpr le_rfl)
        (show b - S.uU ∈ Set.Ici 0 from hb_pos.le) hb_pos
      rwa [gpdCdf_zero] at hm
    have hmul_pos : 0 < S.pU * gpdCdf S.ξU S.σU (b - S.uU) := mul_pos hpU hgpd_pos
    linarith
  by_cases hxL : x < S.uL
  · by_cases hyL : y < S.uL
    · simp only [marginalCdf, hxL, hyL, ↓reduceIte]
      have hgt : S.uL - y < S.uL - x := by linarith
      have hgpd := gpdCdf_strictMonoOn S.hξL S.hσL
        (show S.uL - y ∈ Set.Ici 0 from sub_nonneg.mpr hyL.le)
        (show S.uL - x ∈ Set.Ici 0 from sub_nonneg.mpr hxL.le) hgt
      nlinarith
    · by_cases hyU : y ≤ S.uU
      · exact left_lt_bulk x y hxL (not_lt.mp hyL) hyU
      · exact lt_trans (left_lt_bulk x S.uL hxL le_rfl S.hu.le)
          (bulk_lt_right S.uL y le_rfl S.hu.le (not_le.mp hyU))
  · by_cases hxU : x ≤ S.uU
    · by_cases hyU : y ≤ S.uU
      · have hx_ge : S.uL ≤ x := not_lt.mp hxL
        have hy_ge : S.uL ≤ y := le_trans hx_ge hxy.le
        have hyL : ¬ y < S.uL := not_lt_of_ge hy_ge
        simp only [marginalCdf, hxL, hxU, hyL, hyU, ↓reduceIte]
        have hFb := S.hFbulk_mono ⟨hx_ge, hxU⟩ ⟨hy_ge, hyU⟩ hxy
        have hdiv := div_lt_div_of_pos_right hFb S.hZtot_pos
        linarith
      · exact bulk_lt_right x y (not_lt.mp hxL) hxU (not_le.mp hyU)
    · have hx_gt : S.uU < x := not_le.mp hxU
      have hy_gt : S.uU < y := lt_trans hx_gt hxy
      have hyL : ¬ y < S.uL := not_lt_of_gt (lt_trans S.hu hy_gt)
      simp only [marginalCdf, hxL, hxU, hyL, not_le_of_gt hy_gt, ↓reduceIte]
      have hgt : x - S.uU < y - S.uU := by linarith
      have hgpd := gpdCdf_strictMonoOn S.hξU S.hσU
        (show x - S.uU ∈ Set.Ici 0 from sub_nonneg.mpr hx_gt.le)
        (show y - S.uU ∈ Set.Ici 0 from sub_nonneg.mpr hy_gt.le) hgt
      nlinarith

/-- Total lower-tail mass vanishes at `-∞` (`F_d(-∞) = 0`). -/
theorem marginalCdf_tendsto_atBot (S : MarginalPITSpec) :
    Tendsto S.marginalCdf atBot (nhds 0) := by
  have heq : S.marginalCdf =ᶠ[atBot] fun w => S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - w)) := by
    filter_upwards [eventually_lt_atBot S.uL] with w hw
    simp [marginalCdf, hw]
  refine Tendsto.congr' heq.symm ?_
  have hsub : Tendsto (fun w : ℝ => S.uL - w) atBot atTop := by
    rw [Filter.tendsto_atTop]
    intro b
    filter_upwards [eventually_le_atBot (S.uL - b)] with w hw
    linarith
  have hgpd : Tendsto (fun w => gpdCdf S.ξL S.σL (S.uL - w)) atBot (nhds 1) :=
    (gpdCdf_tendsto_one S.hξL S.hσL).comp hsub
  have hlim : Tendsto (fun w => S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - w)))
      atBot (nhds (S.pL * (1 - 1))) :=
    tendsto_const_nhds.mul (tendsto_const_nhds.sub hgpd)
  simpa only [sub_self, mul_zero] using hlim

/-- Total normalized mass across all 3 pieces equals `1 - 0 = 1` (`F_d(+∞) = 1`). -/
theorem marginalCdf_tendsto_atTop (S : MarginalPITSpec) :
    Tendsto S.marginalCdf atTop (nhds 1) := by
  have heq : S.marginalCdf =ᶠ[atTop]
      fun w => S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU) := by
    filter_upwards [eventually_gt_atTop S.uU] with w hw
    have hwL : ¬ w < S.uL := not_lt_of_gt (lt_trans S.hu hw)
    have hwU : ¬ w ≤ S.uU := not_le_of_gt hw
    simp [marginalCdf, hwL, hwU]
  refine Tendsto.congr' heq.symm ?_
  have hsub : Tendsto (fun w : ℝ => w - S.uU) atTop atTop := by
    rw [Filter.tendsto_atTop]
    intro b
    filter_upwards [eventually_ge_atTop (b + S.uU)] with w hw
    linarith
  have hgpd := (gpdCdf_tendsto_one S.hξU S.hσU).comp hsub
  have hlim : Tendsto (fun w : ℝ => S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU))
      atTop (nhds (S.pL + S.pBulk + S.pU * 1)) :=
    tendsto_const_nhds.add (tendsto_const_nhds.mul hgpd)
  rw [mul_one, S.mass_sum_eq_one] at hlim
  exact hlim

/-- Global exact left inverse across left tail, bulk, and right tail: `F_d⁻¹(F_d(w)) = w`. -/
theorem marginal_inv_left (S : MarginalPITSpec) (w : ℝ) :
    S.marginalInv (S.marginalCdf w) = w := by
  have hZ := S.hZtot_pos
  have hpL := S.hpL_pos
  have hpU := S.hpU_pos
  by_cases hwL : w < S.uL
  · simp only [marginalCdf, hwL, ↓reduceIte]
    have hy : 0 < S.uL - w := sub_pos.mpr hwL
    have hgpd_pos : 0 < gpdCdf S.ξL S.σL (S.uL - w) := by
      have hm := gpdCdf_strictMonoOn S.hξL S.hσL (Set.mem_Ici.mpr le_rfl)
        (show S.uL - w ∈ Set.Ici 0 from hy.le) hy
      rwa [gpdCdf_zero] at hm
    have hlt_pL : S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - w)) < S.pL := by nlinarith
    simp only [marginalInv, hlt_pL, ↓reduceIte]
    have harg : 1 - (S.pL * (1 - gpdCdf S.ξL S.σL (S.uL - w))) / S.pL =
        gpdCdf S.ξL S.σL (S.uL - w) := by
      field_simp
      ring
    rw [harg, gpd_inv_left S.hξL S.hσL hy.le]
    ring
  · have hw_ge : S.uL ≤ w := not_lt.mp hwL
    by_cases hwU : w ≤ S.uU
    · simp only [marginalCdf, hwL, hwU, ↓reduceIte]
      have hFb0 : 0 ≤ S.Fbulk w := by
        rcases eq_or_lt_of_le hw_ge with hweq | hwgt
        · rw [← hweq, S.hFbulk_L]
        · have := S.hFbulk_mono ⟨le_rfl, S.hu.le⟩ ⟨hw_ge, hwU⟩ hwgt
          linarith [S.hFbulk_L]
      have hFbU : S.Fbulk w ≤ S.Zbulk := by
        rcases eq_or_lt_of_le hwU with hweq | hwlt
        · rw [hweq, S.hFbulk_U]
        · have := S.hFbulk_mono ⟨hw_ge, hwU⟩ ⟨S.hu.le, le_rfl⟩ hwlt
          linarith [S.hFbulk_U]
      have hdiv0 : 0 ≤ S.Fbulk w / S.Ztot := div_nonneg hFb0 hZ.le
      have hdivU : S.Fbulk w / S.Ztot ≤ S.pBulk := div_le_div_of_nonneg_right hFbU hZ.le
      have hnot_lt : ¬ (S.pL + S.Fbulk w / S.Ztot) < S.pL := by linarith
      have hle_sum : S.pL + S.Fbulk w / S.Ztot ≤ S.pL + S.pBulk := by linarith
      simp only [marginalInv, hnot_lt, hle_sum, ↓reduceIte]
      have harg : (S.pL + S.Fbulk w / S.Ztot - S.pL) * S.Ztot = S.Fbulk w := by
        field_simp
        ring
      rw [harg, S.hFinv_left w hw_ge hwU]
    · have hw_gt : S.uU < w := not_le.mp hwU
      have hy : 0 < w - S.uU := sub_pos.mpr hw_gt
      have hgpd_pos : 0 < gpdCdf S.ξU S.σU (w - S.uU) := by
        have hm := gpdCdf_strictMonoOn S.hξU S.hσU (Set.mem_Ici.mpr le_rfl)
          (show w - S.uU ∈ Set.Ici 0 from hy.le) hy
        rwa [gpdCdf_zero] at hm
      have hpBulk := S.hpBulk_pos
      have hmul_pos : 0 < S.pU * gpdCdf S.ξU S.σU (w - S.uU) := mul_pos hpU hgpd_pos
      have hnot_lt : ¬ (S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU)) < S.pL := by linarith
      have hnot_le : ¬ (S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU)) ≤ S.pL + S.pBulk := by
        linarith
      simp only [marginalCdf, hwL, hwU, ↓reduceIte, marginalInv, hnot_lt, hnot_le]
      have harg :
          (S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU (w - S.uU) - S.pL - S.pBulk) / S.pU =
            gpdCdf S.ξU S.σU (w - S.uU) := by
        field_simp
        ring
      rw [harg, gpd_inv_left S.hξU S.hσU hy.le]
      ring

/-- Global exact right inverse for every `u ∈ (0, 1)`: `F_d(F_d⁻¹(u)) = u`. -/
theorem marginal_inv_right (S : MarginalPITSpec) {u : ℝ} (hu0 : 0 < u) (hu1 : u < 1) :
    S.marginalCdf (S.marginalInv u) = u := by
  have hZ := S.hZtot_pos
  have hpL := S.hpL_pos
  have hpU := S.hpU_pos
  have hsum := S.mass_sum_eq_one
  by_cases huL : u < S.pL
  · simp only [marginalInv, huL, ↓reduceIte]
    have hprob : 1 - u / S.pL < 1 := by
      have : 0 < u / S.pL := div_pos hu0 hpL
      linarith
    have hprob0 : 0 < 1 - u / S.pL := by
      rw [sub_pos, div_lt_one hpL]
      exact huL
    have hinv_pos : 0 < gpdInv S.ξL S.σL (1 - u / S.pL) := by
      have hsub := sub_pos.mpr hprob
      have hlt1 : 1 - (1 - u / S.pL) < 1 := by linarith
      have hpow_gt : 1 < (1 - (1 - u / S.pL)) ^ (-S.ξL) := by
        have hpos1 : 0 < 1 - (1 - u / S.pL) := by linarith
        rw [Real.rpow_neg hpos1.le]
        have hpow_lt : (1 - (1 - u / S.pL)) ^ S.ξL < 1 :=
          Real.rpow_lt_one hpos1.le hlt1 S.hξL
        exact one_lt_inv_iff₀.mpr ⟨Real.rpow_pos_of_pos hpos1 _, hpow_lt⟩
      dsimp [gpdInv]
      exact mul_pos (div_pos S.hσL S.hξL) (sub_pos.mpr hpow_gt)
    have hwL : S.uL - gpdInv S.ξL S.σL (1 - u / S.pL) < S.uL := by linarith
    simp only [marginalCdf, hwL, ↓reduceIte]
    have hsub : S.uL - (S.uL - gpdInv S.ξL S.σL (1 - u / S.pL)) =
        gpdInv S.ξL S.σL (1 - u / S.pL) := by ring
    rw [hsub, gpd_inv_right S.hξL S.hσL hprob]
    field_simp
    ring
  · have hu_ge : S.pL ≤ u := not_lt.mp huL
    by_cases huB : u ≤ S.pL + S.pBulk
    · simp only [marginalInv, huL, huB, ↓reduceIte]
      have hz0 : 0 ≤ (u - S.pL) * S.Ztot := mul_nonneg (sub_nonneg.mpr hu_ge) hZ.le
      have hzU : (u - S.pL) * S.Ztot ≤ S.Zbulk := by
        have hle1 : u - S.pL ≤ S.pBulk := by linarith
        have := mul_le_mul_of_nonneg_right hle1 hZ.le
        simpa only [pBulk, div_mul_cancel₀ _ hZ.ne'] using this
      obtain ⟨hbL, hbU⟩ := S.hFinv_bounds _ hz0 hzU
      have hnotL : ¬ S.FinvBulk ((u - S.pL) * S.Ztot) < S.uL := not_lt_of_ge hbL
      simp only [marginalCdf, hnotL, hbU, ↓reduceIte]
      rw [S.hFinv_right _ hz0 hzU]
      field_simp
      ring
    · have hu_gt : S.pL + S.pBulk < u := not_le.mp huB
      simp only [marginalInv, huL, huB, ↓reduceIte]
      have hprob : (u - S.pL - S.pBulk) / S.pU < 1 := by
        rw [div_lt_one hpU]
        linarith
      have hprob0 : 0 < (u - S.pL - S.pBulk) / S.pU := div_pos (by linarith) hpU
      have hinv_pos : 0 < gpdInv S.ξU S.σU ((u - S.pL - S.pBulk) / S.pU) := by
        have h1m : 1 - (u - S.pL - S.pBulk) / S.pU < 1 := by linarith
        have h1m_pos : 0 < 1 - (u - S.pL - S.pBulk) / S.pU := sub_pos.mpr hprob
        have hpow_gt : 1 < (1 - (u - S.pL - S.pBulk) / S.pU) ^ (-S.ξU) := by
          rw [Real.rpow_neg h1m_pos.le]
          have hpow_lt : (1 - (u - S.pL - S.pBulk) / S.pU) ^ S.ξU < 1 :=
            Real.rpow_lt_one h1m_pos.le h1m S.hξU
          exact one_lt_inv_iff₀.mpr ⟨Real.rpow_pos_of_pos h1m_pos _, hpow_lt⟩
        dsimp [gpdInv]
        exact mul_pos (div_pos S.hσU S.hξU) (sub_pos.mpr hpow_gt)
      have hwL : ¬ S.uU + gpdInv S.ξU S.σU ((u - S.pL - S.pBulk) / S.pU) < S.uL :=
        not_lt_of_gt (lt_trans S.hu (by linarith))
      have hwU : ¬ S.uU + gpdInv S.ξU S.σU ((u - S.pL - S.pBulk) / S.pU) ≤ S.uU := by linarith
      simp only [marginalCdf, hwL, hwU, ↓reduceIte]
      have hsub : S.uU + gpdInv S.ξU S.σU ((u - S.pL - S.pBulk) / S.pU) - S.uU =
          gpdInv S.ξU S.σU ((u - S.pL - S.pBulk) / S.pU) := by ring
      rw [hsub, gpd_inv_right S.hξU S.hσU hprob]
      field_simp
      ring

/-- First-principles tail derivative in the left GPD region `w < uL`. -/
theorem marginalCdf_hasDeriv1_left (S : MarginalPITSpec) {w : ℝ} (hw : w < S.uL) :
    HasDeriv1 S.marginalCdf (S.pL * gpdPdf S.ξL S.σL (S.uL - w)) w := by
  have heq : (fun t => S.pL * (1 - gpdCdf S.ξL S.σL ((-1 : ℝ) * t + S.uL))) =ᶠ[nhds w]
      S.marginalCdf := by
    refine (eventually_lt_nhds hw).mono fun t ht => ?_
    simp only [marginalCdf, ht, ↓reduceIte]
    rw [show (-1 : ℝ) * t + S.uL = S.uL - t by ring]
  refine hasDeriv1_congr_eventually heq ?_
  have hlin : HasDeriv1 (fun t => (-1 : ℝ) * t + S.uL) (-1) w :=
    hasDeriv1_affine (-1) S.uL w
  have hgpd : HasDeriv1 (gpdCdf S.ξL S.σL) (gpdPdf S.ξL S.σL (S.uL - w)) (S.uL - w) :=
    gpdCdf_hasDeriv1 S.hξL S.hσL (by linarith)
  have hcomp :
      HasDeriv1 (fun t => gpdCdf S.ξL S.σL ((-1 : ℝ) * t + S.uL))
        (gpdPdf S.ξL S.σL (S.uL - w) * (-1)) w := by
    refine hasDeriv1_chain (f := fun t => (-1 : ℝ) * t + S.uL) (g := gpdCdf S.ξL S.σL) ?_ hlin
    simpa only [neg_one_mul, add_comm, sub_eq_add_neg] using hgpd
  have hfull := hasDeriv1_const_mul S.pL (hasDeriv1_sub (hasDeriv1_const 1 w) hcomp)
  have hd : S.pL * (0 - gpdPdf S.ξL S.σL (S.uL - w) * (-1)) =
      S.pL * gpdPdf S.ξL S.σL (S.uL - w) := by ring
  rw [hd] at hfull
  exact hfull

/-- First-principles tail derivative in the right GPD region `uU < w`. -/
theorem marginalCdf_hasDeriv1_right (S : MarginalPITSpec) {w : ℝ} (hw : S.uU < w) :
    HasDeriv1 S.marginalCdf (S.pU * gpdPdf S.ξU S.σU (w - S.uU)) w := by
  have heq : (fun t => S.pL + S.pBulk + S.pU * gpdCdf S.ξU S.σU ((1 : ℝ) * t + (-S.uU))) =ᶠ[nhds w]
      S.marginalCdf := by
    refine (eventually_gt_nhds hw).mono fun t ht => ?_
    have htL : ¬ t < S.uL := not_lt_of_gt (lt_trans S.hu ht)
    have htU : ¬ t ≤ S.uU := not_le_of_gt ht
    simp only [marginalCdf, htL, htU, ↓reduceIte]
    rw [show (1 : ℝ) * t + (-S.uU) = t - S.uU by ring]
  refine hasDeriv1_congr_eventually heq ?_
  have hlin : HasDeriv1 (fun t => (1 : ℝ) * t + (-S.uU)) 1 w :=
    hasDeriv1_affine 1 (-S.uU) w
  have hgpd : HasDeriv1 (gpdCdf S.ξU S.σU) (gpdPdf S.ξU S.σU (w - S.uU)) (w - S.uU) :=
    gpdCdf_hasDeriv1 S.hξU S.hσU (by linarith)
  have hcomp :
      HasDeriv1 (fun t => gpdCdf S.ξU S.σU ((1 : ℝ) * t + (-S.uU)))
        (gpdPdf S.ξU S.σU (w - S.uU) * 1) w := by
    refine hasDeriv1_chain (f := fun t => (1 : ℝ) * t + (-S.uU)) (g := gpdCdf S.ξU S.σU) ?_ hlin
    simpa only [one_mul, sub_eq_add_neg] using hgpd
  have hfull := hasDeriv1_add (hasDeriv1_const (S.pL + S.pBulk) w) (hasDeriv1_const_mul S.pU hcomp)
  have hd : 0 + S.pU * (gpdPdf S.ξU S.σU (w - S.uU) * 1) =
      S.pU * gpdPdf S.ξU S.σU (w - S.uU) := by ring
  rw [hd] at hfull
  exact hfull

end MarginalPITSpec

end TailFlow

end
