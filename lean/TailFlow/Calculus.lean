import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic

/-!
# First-Principles 1D Differential Calculus (`TailFlow.Calculus`)

Self-contained difference-quotient derivative predicate `HasDeriv1` and formal proofs of:
- Congruence on neighborhoods, linearity, product, reciprocal, and quotient rules
- Carathéodory composition / chain rule (`hasDeriv1_chain`)
- Exponential derivative `HasDeriv1 Real.exp (Real.exp x) x` from `1 + t ≤ exp t`
- Logarithm derivative `HasDeriv1 Real.log x⁻¹ x` for `x > 0`
- Real power rule `HasDeriv1 (fun t => t ^ p) (p * x ^ (p - 1)) x` for `x > 0`
-/

noncomputable section

open Filter
open scoped Topology

namespace TailFlow

/-- First-principles 1D derivative via the punctured difference quotient at `0`. -/
def HasDeriv1 (f : ℝ → ℝ) (f' x : ℝ) : Prop :=
  Tendsto (fun h : ℝ => (f (x + h) - f x) / h) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds f')

/-- Derivative depends only on local equality in a neighborhood of `x`. -/
theorem hasDeriv1_congr_eventually {f g : ℝ → ℝ} {f' x : ℝ}
    (hfg : f =ᶠ[nhds x] g) (hf : HasDeriv1 f f' x) : HasDeriv1 g f' x := by
  have hcont : Continuous (fun h : ℝ => x + h) := continuous_const.add continuous_id
  have hshift : Tendsto (fun h : ℝ => x + h) (nhds 0) (nhds x) := by
    simpa only [add_zero] using hcont.tendsto (0 : ℝ)
  have hev0 : ∀ᶠ h in nhds 0, f (x + h) = g (x + h) := hshift.eventually hfg
  have hev : ∀ᶠ h in nhdsWithin 0 ({0} : Set ℝ)ᶜ, f (x + h) = g (x + h) :=
    hev0.filter_mono nhdsWithin_le_nhds
  have hx : f x = g x := hfg.eq_of_nhds
  refine hf.congr' ?_
  filter_upwards [hev] with h hh
  rw [hh, hx]

theorem hasDeriv1_const (c x : ℝ) : HasDeriv1 (fun _ => c) 0 x := by
  dsimp [HasDeriv1]
  have hz : (fun h : ℝ => (c - c) / h) = fun _ => (0 : ℝ) := by
    ext h; simp
  rw [hz]
  exact tendsto_const_nhds

theorem hasDeriv1_id (x : ℝ) : HasDeriv1 (fun t => t) 1 x := by
  dsimp [HasDeriv1]
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with h (hh : h ≠ 0)
  have hnum : (x + h - x) / h = 1 := by
    have : x + h - x = h := by ring
    rw [this, div_self hh]
  exact hnum.symm

theorem hasDeriv1_add {f g : ℝ → ℝ} {f' g' x : ℝ}
    (hf : HasDeriv1 f f' x) (hg : HasDeriv1 g g' x) :
    HasDeriv1 (fun t => f t + g t) (f' + g') x := by
  dsimp [HasDeriv1]
  refine (hf.add hg).congr' ?_
  filter_upwards with h
  ring

theorem hasDeriv1_sub {f g : ℝ → ℝ} {f' g' x : ℝ}
    (hf : HasDeriv1 f f' x) (hg : HasDeriv1 g g' x) :
    HasDeriv1 (fun t => f t - g t) (f' - g') x := by
  dsimp [HasDeriv1]
  refine (hf.sub hg).congr' ?_
  filter_upwards with h
  ring

theorem hasDeriv1_neg {f : ℝ → ℝ} {f' x : ℝ} (hf : HasDeriv1 f f' x) :
    HasDeriv1 (fun t => -f t) (-f') x := by
  dsimp [HasDeriv1]
  refine hf.neg.congr' ?_
  filter_upwards with h
  ring

theorem hasDeriv1_const_mul (c : ℝ) {f : ℝ → ℝ} {f' x : ℝ} (hf : HasDeriv1 f f' x) :
    HasDeriv1 (fun t => c * f t) (c * f') x := by
  dsimp [HasDeriv1]
  refine (tendsto_const_nhds.mul hf).congr' ?_
  filter_upwards with h
  ring

theorem hasDeriv1_affine (a b x : ℝ) : HasDeriv1 (fun t => a * t + b) a x := by
  have h := hasDeriv1_add (hasDeriv1_const_mul a (hasDeriv1_id x)) (hasDeriv1_const b x)
  rw [mul_one, add_zero] at h
  exact h

/-- Differentiability at `x` implies shift continuity `f (x + h) → f x` as `h → 0`. -/
theorem hasDeriv1_tendsto_zero_shift {f : ℝ → ℝ} {f' x : ℝ} (hf : HasDeriv1 f f' x) :
    Tendsto (fun h : ℝ => f (x + h)) (nhds 0) (nhds (f x)) := by
  have hid : Tendsto (fun h : ℝ => h) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) :=
    tendsto_id.mono_left nhdsWithin_le_nhds
  have hdiff_within :
      Tendsto (fun h : ℝ => f (x + h) - f x) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) := by
    have hmul : Tendsto (fun h : ℝ => h * ((f (x + h) - f x) / h))
        (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (0 * f')) := hid.mul hf
    rw [zero_mul] at hmul
    refine hmul.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with h (hh : h ≠ 0)
    exact mul_div_cancel₀ _ hh
  rw [Metric.tendsto_nhds]
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.tendsto_nhdsWithin_nhds.mp hdiff_within ε hε
  refine Metric.eventually_nhds_iff.mpr ⟨δ, hδ, fun {h} hh => ?_⟩
  by_cases h0 : h = 0
  · subst h0
    simpa only [add_zero, dist_self] using hε
  · have hmem : h ∈ ({0} : Set ℝ)ᶜ := h0
    have hdist := hball hmem (by simpa only [dist_zero_right] using hh)
    simpa only [Real.dist_eq, sub_zero] using hdist

theorem hasDeriv1_tendsto_nhds {f : ℝ → ℝ} {f' x : ℝ} (hf : HasDeriv1 f f' x) :
    Tendsto f (nhds x) (nhds (f x)) := by
  have hshift := hasDeriv1_tendsto_zero_shift hf
  have hcont : Continuous (fun y : ℝ => y - x) := continuous_id.sub continuous_const
  have hsub : Tendsto (fun y : ℝ => y - x) (nhds x) (nhds 0) := by
    simpa only [sub_self] using hcont.tendsto x
  refine (hshift.comp hsub).congr fun y => ?_
  simp [add_sub_cancel]

theorem hasDeriv1_mul {f g : ℝ → ℝ} {f' g' x : ℝ}
    (hf : HasDeriv1 f f' x) (hg : HasDeriv1 g g' x) :
    HasDeriv1 (fun t => f t * g t) (f' * g x + f x * g') x := by
  dsimp [HasDeriv1]
  have hg_shift : Tendsto (fun h : ℝ => g (x + h)) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (g x)) :=
    (hasDeriv1_tendsto_zero_shift hg).mono_left nhdsWithin_le_nhds
  have hcomb :
      Tendsto (fun h : ℝ => ((f (x + h) - f x) / h) * g (x + h) + f x * ((g (x + h) - g x) / h))
        (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (f' * g x + f x * g')) :=
    (hf.mul hg_shift).add (tendsto_const_nhds.mul hg)
  refine hcomb.congr' ?_
  filter_upwards with h
  ring

theorem hasDeriv1_sq {f : ℝ → ℝ} {f' x : ℝ} (hf : HasDeriv1 f f' x) :
    HasDeriv1 (fun t => f t ^ 2) (2 * f x * f') x := by
  have hm := hasDeriv1_mul hf hf
  have heq : (fun t => f t ^ 2) = fun t => f t * f t := by ext t; ring
  rw [heq]
  convert hm using 1
  ring

theorem hasDeriv1_inv {g : ℝ → ℝ} {g' x : ℝ} (hg : HasDeriv1 g g' x) (hgx : g x ≠ 0) :
    HasDeriv1 (fun t => (g t)⁻¹) (-g' / (g x) ^ 2) x := by
  dsimp [HasDeriv1]
  have hg_cont : Tendsto (fun h : ℝ => g (x + h)) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (g x)) :=
    (hasDeriv1_tendsto_zero_shift hg).mono_left nhdsWithin_le_nhds
  have hg_nz : ∀ᶠ h in nhdsWithin 0 ({0} : Set ℝ)ᶜ, g (x + h) ≠ 0 :=
    hg_cont.eventually_ne hgx
  have hlim :
      Tendsto (fun h : ℝ => -((g (x + h) - g x) / h) / (g (x + h) * g x))
        (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (-g' / (g x * g x))) :=
    (hg.neg).div (hg_cont.mul tendsto_const_nhds) (mul_ne_zero hgx hgx)
  rw [show -g' / (g x * g x) = -g' / (g x) ^ 2 by ring] at hlim
  refine hlim.congr' ?_
  filter_upwards [hg_nz, self_mem_nhdsWithin] with h hgh (hh : h ≠ 0)
  field_simp
  ring

theorem hasDeriv1_div {f g : ℝ → ℝ} {f' g' x : ℝ}
    (hf : HasDeriv1 f f' x) (hg : HasDeriv1 g g' x) (hgx : g x ≠ 0) :
    HasDeriv1 (fun t => f t / g t) ((f' * g x - f x * g') / (g x) ^ 2) x := by
  have hm := hasDeriv1_mul hf (hasDeriv1_inv hg hgx)
  have heq : (fun t => f t / g t) = fun t => f t * (g t)⁻¹ := by ext t; rw [div_eq_mul_inv]
  rw [heq]
  convert hm using 1
  field_simp
  ring

/-- Carathéodory chain rule from first principles: `HasDeriv1 (g ∘ f) (g' * f') x`. -/
theorem hasDeriv1_chain {f g : ℝ → ℝ} {f' g' x : ℝ}
    (hg : HasDeriv1 g g' (f x)) (hf : HasDeriv1 f f' x) :
    HasDeriv1 (fun t => g (f t)) (g' * f') x := by
  let φ : ℝ → ℝ := fun y => if y = f x then g' else (g y - g (f x)) / (y - f x)
  have hφ : Tendsto φ (nhds (f x)) (nhds g') := by
    rw [Metric.tendsto_nhds]
    intro ε hε
    obtain ⟨δ, hδ, hball⟩ := Metric.tendsto_nhdsWithin_nhds.mp hg ε hε
    refine Metric.eventually_nhds_iff.mpr ⟨δ, hδ, fun {y} hy => ?_⟩
    by_cases hy0 : y = f x
    · simp only [φ, hy0, ↓reduceIte, dist_self]
      exact hε
    · simp only [φ, hy0, ↓reduceIte]
      have hk0 : y - f x ≠ 0 := sub_ne_zero.mpr hy0
      have hkmem : y - f x ∈ ({0} : Set ℝ)ᶜ := hk0
      have hkdist : dist (y - f x) 0 < δ := by
        simpa only [dist_zero_right, Real.dist_eq, Real.norm_eq_abs] using hy
      have hsub := hball hkmem hkdist
      simpa only [add_sub_cancel] using hsub
  have hf_shift : Tendsto (fun h : ℝ => f (x + h)) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (f x)) :=
    (hasDeriv1_tendsto_zero_shift hf).mono_left nhdsWithin_le_nhds
  have hcomp : Tendsto (fun h : ℝ => φ (f (x + h))) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds g') :=
    hφ.comp hf_shift
  dsimp [HasDeriv1]
  refine (hcomp.mul hf).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with h (hh : h ≠ 0)
  by_cases hfx : f (x + h) = f x
  · simp [φ, hfx]
  · simp only [φ, hfx, ↓reduceIte]
    have hne : f (x + h) - f x ≠ 0 := sub_ne_zero.mpr hfx
    field_simp

/-- Exponential derivative at `0`, proved directly from `1 + t ≤ exp t`. -/
theorem hasDeriv1_exp_zero : HasDeriv1 Real.exp 1 0 := by
  dsimp [HasDeriv1]
  rw [Metric.tendsto_nhdsWithin_nhds]
  intro ε hε
  refine ⟨min (1 / 2) (ε / 3), lt_min (by norm_num) (by linarith), fun {h} hh hdist => ?_⟩
  have hh0 : h ≠ 0 := hh
  have habs_half : |h| < 1 / 2 :=
    lt_of_lt_of_le
      (by simpa only [dist_zero_right, Real.dist_eq, sub_zero, Real.norm_eq_abs] using hdist)
      (min_le_left _ _)
  have habs_eps : |h| < ε / 3 :=
    lt_of_lt_of_le
      (by simpa only [dist_zero_right, Real.dist_eq, sub_zero, Real.norm_eq_abs] using hdist)
      (min_le_right _ _)
  have h1m : 0 < 1 - h := by linarith [(abs_lt.mp habs_half).2]
  have hlow : h ≤ Real.exp h - 1 := by linarith [Real.add_one_le_exp h]
  have hexp_neg : 1 - h ≤ Real.exp (-h) := by linarith [Real.add_one_le_exp (-h)]
  have hmul : (1 - h) * Real.exp h ≤ 1 := by
    have h1 := mul_le_mul_of_nonneg_right hexp_neg (Real.exp_pos h).le
    rwa [Real.exp_neg, inv_mul_cancel₀ (Real.exp_pos h).ne'] at h1
  have hupp_mul : (1 - h) * (Real.exp h - 1) ≤ h := by linarith
  have hupp : Real.exp h - 1 ≤ h / (1 - h) := (le_div_iff₀ h1m).mpr (by linarith)
  have hbound : |(Real.exp (0 + h) - Real.exp 0) / h - 1| ≤ 2 * |h| := by
    rw [zero_add, Real.exp_zero]
    rcases lt_or_gt_of_ne hh0 with hneg | hpos
    · have hle1 : (Real.exp h - 1) / h ≤ 1 := (div_le_iff_of_neg hneg).mpr (by linarith)
      have hge : 1 / (1 - h) ≤ (Real.exp h - 1) / h := by
        rw [le_div_iff_of_neg hneg]
        have hmul1 := mul_le_mul_of_nonpos_left hupp hneg.le
        have hmul_div : 1 / (1 - h) * h = h / (1 - h) := by ring
        linarith
      rw [abs_of_nonpos (sub_nonpos.mpr hle1)]
      have hpos1m : 1 < 1 - h := by linarith
      have habs_h : |h| = -h := abs_of_neg hneg
      have hrem : 1 - 1 / (1 - h) = -h / (1 - h) := by field_simp; ring
      have hstep : -h / (1 - h) ≤ -h := div_le_self (by linarith) (by linarith)
      linarith
    · have hge1 : 1 ≤ (Real.exp h - 1) / h := (le_div_iff₀ hpos).mpr (by linarith)
      have hle : (Real.exp h - 1) / h ≤ 1 / (1 - h) := by
        rw [div_le_iff₀ hpos]
        have heq : 1 / (1 - h) * h = h / (1 - h) := by ring
        linarith
      rw [abs_of_nonneg (sub_nonneg.mpr hge1)]
      have hhalf : 1 / 2 ≤ 1 - h := by linarith [(abs_lt.mp habs_half).2]
      have hrem : 1 / (1 - h) - 1 = h / (1 - h) := by field_simp; ring
      have hstep : h / (1 - h) ≤ 2 * h := by
        rw [div_le_iff₀ h1m]
        nlinarith
      rw [abs_of_pos hpos]
      linarith
  rw [Real.dist_eq]
  linarith

/-- Exponential derivative at every `x : ℝ`. -/
theorem hasDeriv1_exp (x : ℝ) : HasDeriv1 Real.exp (Real.exp x) x := by
  have hexp0 : Tendsto (fun h : ℝ => (Real.exp h - 1) / h)
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 1) := by
    have h := hasDeriv1_exp_zero
    dsimp [HasDeriv1] at h
    simpa only [zero_add, Real.exp_zero] using h
  dsimp [HasDeriv1]
  have hlim : Tendsto (fun h : ℝ => Real.exp x * ((Real.exp h - 1) / h))
      (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds (Real.exp x * 1)) :=
    tendsto_const_nhds.mul hexp0
  rw [mul_one] at hlim
  refine hlim.congr' ?_
  filter_upwards with h
  rw [Real.exp_add]
  ring

/-- Natural logarithm derivative at `1`, proved directly from `Real.log_le_sub_one_of_pos`. -/
theorem hasDeriv1_log_one : HasDeriv1 Real.log 1 1 := by
  dsimp [HasDeriv1]
  rw [Metric.tendsto_nhdsWithin_nhds]
  intro ε hε
  refine ⟨min (1 / 2) (ε / 3), lt_min (by norm_num) (by linarith), fun {h} hh hdist => ?_⟩
  have hh0 : h ≠ 0 := hh
  have habs_half : |h| < 1 / 2 :=
    lt_of_lt_of_le
      (by simpa only [dist_zero_right, Real.dist_eq, sub_zero, Real.norm_eq_abs] using hdist)
      (min_le_left _ _)
  have habs_eps : |h| < ε / 3 :=
    lt_of_lt_of_le
      (by simpa only [dist_zero_right, Real.dist_eq, sub_zero, Real.norm_eq_abs] using hdist)
      (min_le_right _ _)
  have h1h : 1 / 2 < 1 + h := by linarith [(abs_lt.mp habs_half).1]
  have h1h_pos : 0 < 1 + h := by linarith
  have hupp : Real.log (1 + h) ≤ h := by
    linarith [Real.log_le_sub_one_of_pos h1h_pos]
  have hlow_inv : -Real.log (1 + h) ≤ (1 + h)⁻¹ - 1 := by
    rw [← Real.log_inv]
    exact Real.log_le_sub_one_of_pos (inv_pos.mpr h1h_pos)
  have hlow : h / (1 + h) ≤ Real.log (1 + h) := by
    have heq : 1 - (1 + h)⁻¹ = h / (1 + h) := by field_simp; ring
    linarith
  have hbound : |(Real.log (1 + h) - Real.log 1) / h - 1| ≤ 2 * |h| := by
    rw [Real.log_one, sub_zero]
    rcases lt_or_gt_of_ne hh0 with hneg | hpos
    · have hge1 : 1 ≤ Real.log (1 + h) / h := (le_div_iff_of_neg hneg).mpr (by simpa only [one_mul] using hupp)
      have hle : Real.log (1 + h) / h ≤ 1 / (1 + h) := by
        rw [div_le_iff_of_neg hneg]
        have heq : 1 / (1 + h) * h = h / (1 + h) := by ring
        linarith
      rw [abs_of_nonneg (sub_nonneg.mpr hge1), abs_of_neg hneg]
      have hrem : 1 / (1 + h) - 1 = (-h) / (1 + h) := by field_simp; ring
      have hstep : (-h) / (1 + h) ≤ 2 * (-h) := by
        rw [div_le_iff₀ h1h_pos]
        nlinarith
      linarith
    · have hle1 : Real.log (1 + h) / h ≤ 1 := (div_le_iff₀ hpos).mpr (by simpa only [one_mul] using hupp)
      have hge : 1 / (1 + h) ≤ Real.log (1 + h) / h := by
        rw [le_div_iff₀ hpos]
        have heq : 1 / (1 + h) * h = h / (1 + h) := by ring
        linarith
      rw [abs_of_nonpos (sub_nonpos.mpr hle1), abs_of_pos hpos]
      have hrem : 1 - 1 / (1 + h) = h / (1 + h) := by field_simp; ring
      have hstep : h / (1 + h) ≤ 2 * h := by
        rw [div_le_iff₀ h1h_pos]
        nlinarith
      linarith
  rw [Real.dist_eq]
  linarith

/-- Natural logarithm derivative `HasDeriv1 Real.log x⁻¹ x` for all `x > 0`. -/
theorem hasDeriv1_log {x : ℝ} (hx : 0 < x) : HasDeriv1 Real.log x⁻¹ x := by
  have hscale : (fun t => Real.log t) =ᶠ[nhds x] (fun t => Real.log x + Real.log (x⁻¹ * t)) := by
    refine (eventually_gt_nhds hx).mono fun t ht => ?_
    dsimp only
    rw [← Real.log_mul hx.ne' (mul_pos (inv_pos.mpr hx) ht).ne']
    have hmul : x * (x⁻¹ * t) = t := by field_simp
    rw [hmul]
  refine hasDeriv1_congr_eventually hscale.symm ?_
  have hlin : HasDeriv1 (fun t => x⁻¹ * t) x⁻¹ x := by
    convert hasDeriv1_const_mul x⁻¹ (hasDeriv1_id x) using 1
    ring
  have hlog_comp : HasDeriv1 (fun t => Real.log (x⁻¹ * t)) (1 * x⁻¹) x := by
    refine hasDeriv1_chain (f := fun t => x⁻¹ * t) (g := Real.log) ?_ hlin
    have hxinv : x⁻¹ * x = 1 := inv_mul_cancel₀ hx.ne'
    simpa only [hxinv] using hasDeriv1_log_one
  have h := hasDeriv1_add (hasDeriv1_const (Real.log x) x) hlog_comp
  rw [zero_add, one_mul] at h
  exact h

/-- Real power derivative `HasDeriv1 (fun t => t ^ p) (p * x ^ (p - 1)) x` for all `x > 0`. -/
theorem hasDeriv1_rpow {x : ℝ} (hx : 0 < x) (p : ℝ) :
    HasDeriv1 (fun t : ℝ => t ^ p) (p * x ^ (p - 1)) x := by
  have hrpow : (fun t : ℝ => t ^ p) =ᶠ[nhds x] (fun t : ℝ => Real.exp (p * Real.log t)) := by
    refine (eventually_gt_nhds hx).mono fun t ht => ?_
    dsimp only
    rw [Real.rpow_def_of_pos ht p, mul_comm p (Real.log t)]
  refine hasDeriv1_congr_eventually hrpow.symm ?_
  have hmul : HasDeriv1 (fun t => p * Real.log t) (p * x⁻¹) x :=
    hasDeriv1_const_mul p (hasDeriv1_log hx)
  have hchain : HasDeriv1 (fun t => Real.exp (p * Real.log t)) (Real.exp (p * Real.log x) * (p * x⁻¹)) x :=
    hasDeriv1_chain (f := fun t => p * Real.log t) (g := Real.exp) (hasDeriv1_exp (p * Real.log x)) hmul
  convert hchain using 1
  rw [mul_comm p (Real.log x), ← Real.rpow_def_of_pos hx p]
  have hx1 : x ^ (p - 1) = x ^ p * x⁻¹ := by
    rw [Real.rpow_sub hx, Real.rpow_one, div_eq_mul_inv]
  rw [hx1]
  ring

end TailFlow

end
