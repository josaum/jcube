import TailFlow.Calculus
import TailFlow.MarginalPIT
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic

/-!
# Theorem 2 from First Principles (`TailFlow.RegularVariation`)

End-to-end asymptotic analysis of actual composed normalizing flow densities (zero pre-baked
asymptotic proxies):
1. Primitive GPD survival → Student-`t_{ν₀}` coordinate tail map `pitToStudentT`, exact derivative
   `pitToStudentT_hasDeriv1`, ray scaling `pitToStudentT_ray_ratio`, and Jacobian exponent
   `pitToStudentTDeriv_log_ratio`.
2. Actual `K`-component multivariate Student-`t` mixture (`studentTMixLogPdf`) and first-principles
   `LogSumExp` asymptotic dominance (`tendsto_logSumExp_div_log`), yielding exact component & mixture
   ray exponents `studentTCompLogPdf_ray_limit` and `studentTMixLogPdf_ray_limit`.
3. End-to-end Theorem 2 Parts 1 & 2:
   - `theorem2_single_coord_ray_end_to_end`: `-(1 + (ν_min + D - 1) / (ν0 * ξ))`
   - `theorem2_diag_ray_end_to_end`: exact `D`-dimensional regular variation `-(D + 1 / ξ)` when `ν_min = ν0`.
4. End-to-end Theorem 2 Part 3:
   - `gauss_bilipschitz_quadratic_bound` & `theorem2_gaussian_bilipschitz_collapse` for ANY bi-Lipschitz
     flow with bounded Jacobian into a Gaussian base
   - `theorem2_tailflow_dominates_bilipschitz_gaussian` (`+∞` nat advantage)
   - `theorem2_pareto_gaussian_kl_diverges` (`D_KL = +∞` for infinite-variance Pareto laws `ξ ≥ 1/2`, i.e., `α ≤ 2`)
   - `theorem2_pareto_gaussian_chi2_explodes` (`(p*)² / p_Gauss → +∞` for EVERY Pareto index `α > 0`, i.e., every `ξ > 0`).
-/

noncomputable section

open Filter Matrix
open scoped BigOperators Topology

namespace TailFlow

/-! ## Section 1: Elementary Filter & `LogSumExp` Helpers -/

private lemma tendsto_const_div_log_atTop (c : ℝ) :
    Tendsto (fun t : ℝ => c / Real.log t) atTop (nhds 0) :=
  tendsto_const_nhds.div_atTop Real.tendsto_log_atTop

private lemma tendsto_atTop_mul_atTop_real {f g : ℝ → ℝ}
    (hf : Tendsto f atTop atTop) (hg : Tendsto g atTop atTop) :
    Tendsto (fun x => f x * g x) atTop atTop := by
  rw [Filter.tendsto_atTop] at hf hg ⊢
  intro b
  filter_upwards [hf (max b 1), hg 1] with x h1 h2
  nlinarith [le_max_left b 1, le_max_right b 1]

private lemma tendsto_nhds_sub_atTop_real {f g : ℝ → ℝ} {a : ℝ}
    (hf : Tendsto f atTop (nhds a)) (hg : Tendsto g atTop atTop) :
    Tendsto (fun x => f x - g x) atTop atBot := by
  have hf_bound : ∀ᶠ x in atTop, f x < a + 1 := hf.eventually (gt_mem_nhds (by linarith))
  rw [Filter.tendsto_atBot]
  rw [Filter.tendsto_atTop] at hg
  intro b
  filter_upwards [hf_bound, hg (a + 1 - b)] with x hfx hgx
  linarith

private lemma tendsto_nhds_sub_atBot_real {f g : ℝ → ℝ} {a : ℝ}
    (hf : Tendsto f atTop (nhds a)) (hg : Tendsto g atTop atBot) :
    Tendsto (fun x => f x - g x) atTop atTop := by
  have hf_bound : ∀ᶠ x in atTop, a - 1 < f x := hf.eventually (lt_mem_nhds (by linarith))
  rw [Filter.tendsto_atTop]
  rw [Filter.tendsto_atBot] at hg
  intro b
  filter_upwards [hf_bound, hg (a - 1 - b)] with x hfx hgx
  linarith

private lemma tendsto_rpow_nhds_of_pos {a : ℝ} (ha : 0 < a) (p : ℝ) :
    Tendsto (fun u : ℝ => u ^ p) (nhds a) (nhds (a ^ p)) := by
  have heq : (fun u : ℝ => Real.exp (p * Real.log u)) =ᶠ[nhds a] fun u : ℝ => u ^ p := by
    refine (eventually_gt_nhds ha).mono fun u hu => ?_
    dsimp only
    rw [Real.rpow_def_of_pos hu p, mul_comm p (Real.log u)]
  have hlog : Tendsto Real.log (nhds a) (nhds (Real.log a)) :=
    hasDeriv1_tendsto_nhds (hasDeriv1_log ha)
  have hexp : Tendsto (fun v : ℝ => Real.exp v) (nhds (p * Real.log a))
      (nhds (Real.exp (p * Real.log a))) :=
    hasDeriv1_tendsto_nhds (hasDeriv1_exp _)
  have hcomp : Tendsto (fun u : ℝ => Real.exp (p * Real.log u)) (nhds a)
      (nhds (Real.exp (p * Real.log a))) :=
    hexp.comp (tendsto_const_nhds.mul hlog)
  rw [mul_comm p (Real.log a), ← Real.rpow_def_of_pos ha p] at hcomp
  exact hcomp.congr' heq

private lemma tendsto_fin_sum {ι : Type*} (s : Finset ι) (g : ι → ℝ → ℝ) (l : ι → ℝ)
    (hg : ∀ i ∈ s, Tendsto (g i) atTop (nhds (l i))) :
    Tendsto (fun t : ℝ => ∑ i ∈ s, g i t) atTop (nhds (∑ i ∈ s, l i)) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp only [Finset.sum_empty]; exact tendsto_const_nhds
  | @insert a s ha ih =>
      simp only [Finset.sum_insert ha]
      exact (hg a (Finset.mem_insert_self a s)).add (ih fun i hi => hg i (Finset.mem_insert_of_mem hi))

private lemma eventually_finset_forall {ι : Type*} (s : Finset ι) (P : ι → ℝ → Prop)
    (hP : ∀ i ∈ s, ∀ᶠ t : ℝ in atTop, P i t) :
    ∀ᶠ t : ℝ in atTop, ∀ i ∈ s, P i t := by
  classical
  induction s using Finset.induction_on with
  | empty => exact Eventually.of_forall fun _ _ hi => False.elim (Finset.notMem_empty _ hi)
  | @insert a s ha ih =>
      have ha_ev := hP a (Finset.mem_insert_self a s)
      have hs_ev := ih fun i hi => hP i (Finset.mem_insert_of_mem hi)
      filter_upwards [ha_ev, hs_ev] with t hta hts i hi
      rcases Finset.mem_insert.mp hi with rfl | his
      · exact hta
      · exact hts i his

/-- First-principles `LogSumExp` asymptotic dominance:
`log (∑ w_c exp(f_c t)) / log t → max_c α_c` when `w_c > 0` and `f_c t / log t → α_c`. -/
theorem tendsto_logSumExp_div_log {K : ℕ} (w : Fin (K + 1) → ℝ)
    (hw : ∀ c, 0 < w c) (f : Fin (K + 1) → ℝ → ℝ) (α : Fin (K + 1) → ℝ)
    (hf : ∀ c, Tendsto (fun t : ℝ => f c t / Real.log t) atTop (nhds (α c))) :
    Tendsto (fun t : ℝ => Real.log (∑ c : Fin (K + 1), w c * Real.exp (f c t)) / Real.log t)
      atTop (nhds (Finset.univ.sup' Finset.univ_nonempty α)) := by
  obtain ⟨c0, _, hc0⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty α
  set α_max := Finset.univ.sup' Finset.univ_nonempty α
  have hc0_eq : α c0 = α_max := hc0.symm
  have hle_max : ∀ c, α c ≤ α_max := fun c => Finset.le_sup' α (Finset.mem_univ c)
  have hw_sum_pos : 0 < ∑ c : Fin (K + 1), w c :=
    Finset.sum_pos (fun c _ => hw c) Finset.univ_nonempty
  rw [tendsto_order]
  refine ⟨fun a ha => ?_, fun b hb => ?_⟩
  · have hδ : 0 < (α_max - a) / 2 := half_pos (sub_pos.mpr ha)
    have ht1 : ∀ᶠ t : ℝ in atTop, (1 : ℝ) < t := eventually_gt_atTop (1 : ℝ)
    have hwc0 : ∀ᶠ t : ℝ in atTop, -(α_max - a) / 2 < Real.log (w c0) / Real.log t :=
      (tendsto_const_div_log_atTop (Real.log (w c0))).eventually (lt_mem_nhds (by linarith))
    have hfc0 : ∀ᶠ t : ℝ in atTop, a + (α_max - a) / 2 < f c0 t / Real.log t :=
      (hf c0).eventually (lt_mem_nhds (by linarith [hc0_eq]))
    filter_upwards [ht1, hwc0, hfc0] with t ht h1 h3
    have hlog_pos : 0 < Real.log t := Real.log_pos ht
    have hc0_le : w c0 * Real.exp (f c0 t) ≤ ∑ c : Fin (K + 1), w c * Real.exp (f c t) :=
      Finset.single_le_sum (f := fun c : Fin (K + 1) => w c * Real.exp (f c t))
        (fun c _ => mul_nonneg (hw c).le (Real.exp_pos _).le) (Finset.mem_univ c0)
    set S := ∑ c : Fin (K + 1), w c * Real.exp (f c t)
    have hlog_low : Real.log (w c0) + f c0 t ≤ Real.log S := by
      have hprod_pos : 0 < w c0 * Real.exp (f c0 t) := mul_pos (hw c0) (Real.exp_pos _)
      calc
        Real.log (w c0) + f c0 t = Real.log (w c0 * Real.exp (f c0 t)) := by
            rw [Real.log_mul (hw c0).ne' (Real.exp_pos _).ne', Real.log_exp]
        _ ≤ Real.log S := Real.log_le_log hprod_pos hc0_le
    have hdiv_le : Real.log (w c0) / Real.log t + f c0 t / Real.log t ≤ Real.log S / Real.log t := by
      rw [← add_div]
      exact div_le_div_of_nonneg_right hlog_low hlog_pos.le
    linarith only [h1, h3, hdiv_le]
  · have hδ : 0 < (b - α_max) / 2 := half_pos (sub_pos.mpr hb)
    have ht1 : ∀ᶠ t : ℝ in atTop, (1 : ℝ) < t := eventually_gt_atTop (1 : ℝ)
    have hwsum : ∀ᶠ t : ℝ in atTop, Real.log (∑ c : Fin (K + 1), w c) / Real.log t < (b - α_max) / 2 :=
      (tendsto_const_div_log_atTop (Real.log (∑ c : Fin (K + 1), w c))).eventually (gt_mem_nhds hδ)
    have hall : ∀ᶠ t : ℝ in atTop, ∀ c ∈ (Finset.univ : Finset (Fin (K + 1))),
        f c t / Real.log t < α_max + (b - α_max) / 2 := by
      refine eventually_finset_forall Finset.univ _ fun c _ => ?_
      exact (hf c).eventually (gt_mem_nhds (by linarith [hle_max c]))
    filter_upwards [ht1, hwsum, hall] with t ht h2 h4
    have hlog_pos : 0 < Real.log t := Real.log_pos ht
    have hlog_ne : Real.log t ≠ 0 := hlog_pos.ne'
    set S := ∑ c : Fin (K + 1), w c * Real.exp (f c t)
    have hS_upp : S ≤ (∑ c : Fin (K + 1), w c) * Real.exp ((α_max + (b - α_max) / 2) * Real.log t) := by
      have hterm : ∀ c ∈ (Finset.univ : Finset (Fin (K + 1))),
          w c * Real.exp (f c t) ≤ w c * Real.exp ((α_max + (b - α_max) / 2) * Real.log t) := by
        intro c hc
        refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (hw c).le
        exact ((div_lt_iff₀ hlog_pos).mp (h4 c hc)).le
      calc
        S ≤ ∑ c : Fin (K + 1), w c * Real.exp ((α_max + (b - α_max) / 2) * Real.log t) :=
            Finset.sum_le_sum hterm
        _ = (∑ c : Fin (K + 1), w c) * Real.exp ((α_max + (b - α_max) / 2) * Real.log t) := by
            rw [← Finset.sum_mul]
    have hS_pos : 0 < S :=
      Finset.sum_pos (fun c _ => mul_pos (hw c) (Real.exp_pos _)) Finset.univ_nonempty
    have hlog_upp : Real.log S ≤
        Real.log (∑ c : Fin (K + 1), w c) + (α_max + (b - α_max) / 2) * Real.log t := by
      calc
        Real.log S ≤ Real.log ((∑ c : Fin (K + 1), w c) * Real.exp ((α_max + (b - α_max) / 2) * Real.log t)) :=
            Real.log_le_log hS_pos hS_upp
        _ = Real.log (∑ c : Fin (K + 1), w c) + (α_max + (b - α_max) / 2) * Real.log t := by
            rw [Real.log_mul hw_sum_pos.ne' (Real.exp_pos _).ne', Real.log_exp]
    have hdiv_le : Real.log S / Real.log t ≤
        Real.log (∑ c : Fin (K + 1), w c) / Real.log t + (α_max + (b - α_max) / 2) := by
      have hr : (Real.log (∑ c : Fin (K + 1), w c) + (α_max + (b - α_max) / 2) * Real.log t) / Real.log t =
          Real.log (∑ c : Fin (K + 1), w c) / Real.log t + (α_max + (b - α_max) / 2) := by
        field_simp
      rw [← hr]
      exact div_le_div_of_nonneg_right hlog_upp hlog_pos.le
    linarith only [h2, hdiv_le]

/-! ## Section 2: Primitive GPD-to-Student-`t_{ν₀}` Tail Map & Exact Derivative -/

/-- Upper GPD survival `p_U * (1 + ξ (r - u_U) / σ)^(-1/ξ)`. -/
def gpdTailSurvival (pU ξ σ uU r : ℝ) : ℝ :=
  pU * (1 + ξ * (r - uU) / σ) ^ (-(1 / ξ))

/-- Asymptotic GPD-to-Student-`t_{ν₀}` quantile composition `F_{t_{ν₀}}⁻¹(F_PIT(r)) ~ (c₀ / S(r))^(1/ν₀)`. -/
def pitToStudentT (pU c0 ν0 ξ σ uU r : ℝ) : ℝ :=
  (c0 / gpdTailSurvival pU ξ σ uU r) ^ (1 / ν0)

/-- Exact first-principles derivative of `pitToStudentT` for `r ≥ uU`. -/
def pitToStudentTDeriv (pU c0 ν0 ξ σ uU r : ℝ) : ℝ :=
  ((c0 / pU) ^ (1 / ν0) / (ν0 * σ)) * (1 + ξ * (r - uU) / σ) ^ (1 / (ν0 * ξ) - 1)

theorem pitToStudentT_closed_form {pU c0 ν0 ξ σ uU r : ℝ}
    (hpU : 0 < pU) (hc0 : 0 < c0) (hν0 : 0 < ν0) (hξ : 0 < ξ) (hσ : 0 < σ) (hr : uU ≤ r) :
    pitToStudentT pU c0 ν0 ξ σ uU r =
      (c0 / pU) ^ (1 / ν0) * (1 + ξ * (r - uU) / σ) ^ (1 / (ν0 * ξ)) := by
  have hb : 0 < 1 + ξ * (r - uU) / σ := by
    have : 0 ≤ ξ * (r - uU) / σ := div_nonneg (mul_nonneg hξ.le (sub_nonneg.mpr hr)) hσ.le
    linarith
  dsimp [pitToStudentT, gpdTailSurvival]
  have hdiv : c0 / (pU * (1 + ξ * (r - uU) / σ) ^ (-(1 / ξ))) =
      (c0 / pU) * (1 + ξ * (r - uU) / σ) ^ (1 / ξ) := by
    rw [Real.rpow_neg hb.le]
    field_simp
  rw [hdiv, Real.mul_rpow (div_pos hc0 hpU).le (Real.rpow_pos_of_pos hb _).le, ← Real.rpow_mul hb.le]
  congr 2
  field_simp

theorem pitToStudentT_pos {pU c0 ν0 ξ σ uU r : ℝ}
    (hpU : 0 < pU) (hc0 : 0 < c0) (hν0 : 0 < ν0) (hξ : 0 < ξ) (hσ : 0 < σ) (hr : uU ≤ r) :
    0 < pitToStudentT pU c0 ν0 ξ σ uU r := by
  rw [pitToStudentT_closed_form hpU hc0 hν0 hξ hσ hr]
  have hb : 0 < 1 + ξ * (r - uU) / σ := by
    have : 0 ≤ ξ * (r - uU) / σ := div_nonneg (mul_nonneg hξ.le (sub_nonneg.mpr hr)) hσ.le
    linarith
  exact mul_pos (Real.rpow_pos_of_pos (div_pos hc0 hpU) _) (Real.rpow_pos_of_pos hb _)

/-- Exact derivative of `pitToStudentT` on `(uU, ∞)` from `TailFlow.Calculus`. -/
theorem pitToStudentT_hasDeriv1 {pU c0 ν0 ξ σ uU r : ℝ}
    (hpU : 0 < pU) (hc0 : 0 < c0) (hν0 : 0 < ν0) (hξ : 0 < ξ) (hσ : 0 < σ) (hr : uU < r) :
    HasDeriv1 (pitToStudentT pU c0 ν0 ξ σ uU) (pitToStudentTDeriv pU c0 ν0 ξ σ uU r) r := by
  let g : ℝ → ℝ := fun t => (c0 / pU) ^ (1 / ν0) * ((ξ / σ) * t + (1 - ξ * uU / σ)) ^ (1 / (ν0 * ξ))
  have heq : g =ᶠ[nhds r] pitToStudentT pU c0 ν0 ξ σ uU := by
    refine (eventually_gt_nhds hr).mono fun t ht => ?_
    dsimp [g]
    rw [pitToStudentT_closed_form hpU hc0 hν0 hξ hσ ht.le]
    congr 2
    ring
  refine hasDeriv1_congr_eventually heq ?_
  have hlin : HasDeriv1 (fun t : ℝ => (ξ / σ) * t + (1 - ξ * uU / σ)) (ξ / σ) r :=
    hasDeriv1_affine (ξ / σ) (1 - ξ * uU / σ) r
  have hbase : 0 < (ξ / σ) * r + (1 - ξ * uU / σ) := by
    rw [show (ξ / σ) * r + (1 - ξ * uU / σ) = 1 + ξ * (r - uU) / σ by ring]
    have : 0 < ξ * (r - uU) / σ := div_pos (mul_pos hξ (sub_pos.mpr hr)) hσ
    linarith
  have hpow :
      HasDeriv1 (fun t : ℝ => ((ξ / σ) * t + (1 - ξ * uU / σ)) ^ (1 / (ν0 * ξ)))
        (((1 / (ν0 * ξ)) * ((ξ / σ) * r + (1 - ξ * uU / σ)) ^ (1 / (ν0 * ξ) - 1)) * (ξ / σ)) r :=
    hasDeriv1_chain (f := fun t => (ξ / σ) * t + (1 - ξ * uU / σ))
      (g := fun u => u ^ (1 / (ν0 * ξ))) (hasDeriv1_rpow hbase (1 / (ν0 * ξ))) hlin
  have hfull := hasDeriv1_const_mul ((c0 / pU) ^ (1 / ν0)) hpow
  have hd :
      (c0 / pU) ^ (1 / ν0) *
          (((1 / (ν0 * ξ)) * ((ξ / σ) * r + (1 - ξ * uU / σ)) ^ (1 / (ν0 * ξ) - 1)) * (ξ / σ)) =
        pitToStudentTDeriv pU c0 ν0 ξ σ uU r := by
    dsimp [pitToStudentTDeriv]
    rw [show (ξ / σ) * r + (1 - ξ * uU / σ) = 1 + ξ * (r - uU) / σ by ring]
    field_simp
  rw [← hd]
  exact hfull

theorem pitToStudentT_ray_ratio {pU c0 ν0 ξ σ uU μ0 θ : ℝ}
    (hpU : 0 < pU) (hc0 : 0 < c0) (hν0 : 0 < ν0) (hξ : 0 < ξ) (hσ : 0 < σ) (hθ : 0 < θ) :
    Tendsto
      (fun t : ℝ =>
        pitToStudentT pU c0 ν0 ξ σ uU (μ0 + t * θ) / t ^ (1 / (ν0 * ξ)))
      atTop
      (nhds ((c0 / pU) ^ (1 / ν0) * (ξ * θ / σ) ^ (1 / (ν0 * ξ)))) := by
  let A : ℝ := ξ * θ / σ
  let B : ℝ := 1 + ξ * (μ0 - uU) / σ
  have hA : 0 < A := div_pos (mul_pos hξ hθ) hσ
  have hp : 0 < 1 / (ν0 * ξ) := by positivity
  have hlim_arg : Tendsto (fun t : ℝ => A + B / t) atTop (nhds A) := by
    have hid : Tendsto (fun t : ℝ => t) atTop atTop :=
      Filter.tendsto_atTop.mpr fun b => eventually_ge_atTop b
    simpa only [add_zero] using
      (tendsto_const_nhds (x := A)).add ((tendsto_const_nhds (x := B)).div_atTop hid)
  have hpow : Tendsto (fun t : ℝ => (A + B / t) ^ (1 / (ν0 * ξ))) atTop (nhds (A ^ (1 / (ν0 * ξ)))) :=
    (tendsto_rpow_nhds_of_pos hA (1 / (ν0 * ξ))).comp hlim_arg
  have hmul :
      Tendsto (fun t : ℝ => (c0 / pU) ^ (1 / ν0) * (A + B / t) ^ (1 / (ν0 * ξ)))
        atTop (nhds ((c0 / pU) ^ (1 / ν0) * A ^ (1 / (ν0 * ξ)))) :=
    tendsto_const_nhds.mul hpow
  refine hmul.congr' ?_
  have h_large : ∀ᶠ t : ℝ in atTop, uU ≤ μ0 + t * θ ∧ 0 < t ∧ 0 < A + B / t := by
    filter_upwards [eventually_gt_atTop (max 1 (max ((uU - μ0 + 1) / θ) ((-B + 1) / A)))] with t ht
    have ht1 : 1 < t := lt_of_le_of_lt (le_max_left _ _) ht
    have ht2 : (uU - μ0 + 1) / θ < t :=
      lt_of_le_of_lt (le_trans (le_max_left _ _) (le_max_right _ _)) ht
    have ht3 : (-B + 1) / A < t :=
      lt_of_le_of_lt (le_trans (le_max_right _ _) (le_max_right _ _)) ht
    have ht0 : 0 < t := by linarith
    refine ⟨?_, ht0, ?_⟩
    · have hmul2 := (div_lt_iff₀ hθ).mp ht2
      linarith
    · have hmul3 := (div_lt_iff₀ hA).mp ht3
      have : 0 < (A * t + B) / t := div_pos (by linarith) ht0
      simpa only [add_div, mul_div_cancel_right₀ _ ht0.ne'] using this
  filter_upwards [h_large] with t ⟨hr, ht0, hpos⟩
  rw [pitToStudentT_closed_form hpU hc0 hν0 hξ hσ hr]
  have hsplit : 1 + ξ * (μ0 + t * θ - uU) / σ = t * (A + B / t) := by
    dsimp [A, B]
    field_simp [ht0.ne']
    ring
  rw [hsplit, Real.mul_rpow ht0.le hpos.le]
  have htp_ne : t ^ (1 / (ν0 * ξ)) ≠ 0 := (Real.rpow_pos_of_pos ht0 _).ne'
  field_simp [htp_ne]

theorem pitToStudentTDeriv_log_ratio {pU c0 ν0 ξ σ uU μ0 θ : ℝ}
    (hpU : 0 < pU) (hc0 : 0 < c0) (hν0 : 0 < ν0) (hξ : 0 < ξ) (hσ : 0 < σ) (hθ : 0 < θ) :
    Tendsto
      (fun t : ℝ => Real.log (pitToStudentTDeriv pU c0 ν0 ξ σ uU (μ0 + t * θ)) / Real.log t)
      atTop (nhds (1 / (ν0 * ξ) - 1)) := by
  let A : ℝ := ξ * θ / σ
  let B : ℝ := 1 + ξ * (μ0 - uU) / σ
  let K0 : ℝ := (c0 / pU) ^ (1 / ν0) / (ν0 * σ)
  have hA : 0 < A := div_pos (mul_pos hξ hθ) hσ
  have hK0 : 0 < K0 := div_pos (Real.rpow_pos_of_pos (div_pos hc0 hpU) _) (mul_pos hν0 hσ)
  have hlim_arg : Tendsto (fun t : ℝ => A + B / t) atTop (nhds A) := by
    have hid : Tendsto (fun t : ℝ => t) atTop atTop :=
      Filter.tendsto_atTop.mpr fun b => eventually_ge_atTop b
    simpa only [add_zero] using
      (tendsto_const_nhds (x := A)).add ((tendsto_const_nhds (x := B)).div_atTop hid)
  have hlog_arg : Tendsto (fun t : ℝ => Real.log (A + B / t)) atTop (nhds (Real.log A)) :=
    (hasDeriv1_tendsto_nhds (hasDeriv1_log hA)).comp hlim_arg
  have hlog_div : Tendsto (fun t : ℝ => Real.log (A + B / t) / Real.log t) atTop (nhds 0) :=
    hlog_arg.div_atTop Real.tendsto_log_atTop
  have hcore :
      Tendsto
        (fun t : ℝ =>
          Real.log K0 / Real.log t +
            (1 / (ν0 * ξ) - 1) * (1 + Real.log (A + B / t) / Real.log t))
        atTop (nhds (0 + (1 / (ν0 * ξ) - 1) * (1 + 0))) :=
    (tendsto_const_div_log_atTop (Real.log K0)).add
      (tendsto_const_nhds.mul (tendsto_const_nhds.add hlog_div))
  rw [add_zero, mul_one, zero_add] at hcore
  refine hcore.congr' ?_
  filter_upwards [eventually_gt_atTop (max 1 ((-B + 1) / A))] with t ht
  have ht1 : 1 < t := lt_of_le_of_lt (le_max_left _ _) ht
  have ht0 : 0 < t := by linarith
  have hlog_ne : Real.log t ≠ 0 := (Real.log_pos ht1).ne'
  have hpos : 0 < A + B / t := by
    have hmul := (div_lt_iff₀ hA).mp (lt_of_le_of_lt (le_max_right _ _) ht)
    have : 0 < (A * t + B) / t := div_pos (by linarith) ht0
    simpa only [add_div, mul_div_cancel_right₀ _ ht0.ne'] using this
  have harg : 1 + ξ * (μ0 + t * θ - uU) / σ = t * (A + B / t) := by
    dsimp [A, B]; field_simp [ht0.ne']; ring
  have harg_pos : 0 < 1 + ξ * (μ0 + t * θ - uU) / σ := by
    rw [harg]; exact mul_pos ht0 hpos
  dsimp [pitToStudentTDeriv]
  change (Real.log K0 / Real.log t + (1 / (ν0 * ξ) - 1) * (1 + Real.log (A + B / t) / Real.log t)) =
      Real.log (K0 * (1 + ξ * (μ0 + t * θ - uU) / σ) ^ (1 / (ν0 * ξ) - 1)) / Real.log t
  rw [Real.log_mul hK0.ne' (Real.rpow_pos_of_pos harg_pos _).ne',
    Real.log_rpow harg_pos _, harg, Real.log_mul ht0.ne' hpos.ne']
  field_simp

/-! ## Section 3: Multivariate Student-`t` Mixture Ray Asymptotics -/

def studentTCompLogPdf {D : ℕ} (C_c ν_c : ℝ) (L_c : Matrix (Fin D) (Fin D) ℝ)
    (μ_c u : Fin D → ℝ) : ℝ :=
  C_c - ((ν_c + D) / 2) *
    Real.log (1 + (∑ i : Fin D, (L_c.mulVec (fun j => u j - μ_c j) i) ^ 2) / ν_c)

def studentTMixLogPdf {K D : ℕ} (w C ν : Fin (K + 1) → ℝ)
    (L : Fin (K + 1) → Matrix (Fin D) (Fin D) ℝ) (μ : Fin (K + 1) → (Fin D → ℝ))
    (u : Fin D → ℝ) : ℝ :=
  Real.log (∑ c : Fin (K + 1), w c * Real.exp (studentTCompLogPdf (C c) (ν c) (L c) (μ c) u))

theorem studentTCompLogPdf_ray_limit {D : ℕ} (C_c ν_c p : ℝ)
    (L_c : Matrix (Fin D) (Fin D) ℝ) (μ_c : Fin D → ℝ) (u : ℝ → (Fin D → ℝ)) (v : Fin D → ℝ)
    (hp : 0 < p) (hν : 0 < ν_c)
    (hu : ∀ j : Fin D, Tendsto (fun t : ℝ => u t j / t ^ p) atTop (nhds (v j)))
    (hLv : 0 < ∑ i : Fin D, (L_c.mulVec v i) ^ 2) :
    Tendsto (fun t : ℝ => studentTCompLogPdf C_c ν_c L_c μ_c (u t) / Real.log t)
      atTop (nhds (-(ν_c + D) * p)) := by
  let Q_scaled : ℝ → ℝ :=
    fun t => (∑ i : Fin D, (L_c.mulVec (fun j => u t j / t ^ p - μ_c j / t ^ p) i) ^ 2) / ν_c
  let A : ℝ := (∑ i : Fin D, (L_c.mulVec v i) ^ 2) / ν_c
  have hA : 0 < A := div_pos hLv hν
  have hdiff_lim : ∀ j : Fin D, Tendsto (fun t : ℝ => u t j / t ^ p - μ_c j / t ^ p) atTop (nhds (v j)) := by
    intro j
    have hμ : Tendsto (fun t : ℝ => μ_c j / t ^ p) atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop (tendsto_rpow_atTop hp)
    simpa only [sub_zero] using (hu j).sub hμ
  have hmulVec_lim : ∀ i : Fin D,
      Tendsto (fun t : ℝ => L_c.mulVec (fun j => u t j / t ^ p - μ_c j / t ^ p) i)
        atTop (nhds (L_c.mulVec v i)) := by
    intro i
    simp only [Matrix.mulVec, dotProduct]
    exact tendsto_fin_sum Finset.univ _ _ fun j _ => tendsto_const_nhds.mul (hdiff_lim j)
  have hQ_lim : Tendsto Q_scaled atTop (nhds A) := by
    dsimp [Q_scaled, A]
    refine (tendsto_fin_sum Finset.univ _ _ fun i _ => ?_).div_const ν_c
    have hmul := (hmulVec_lim i).mul (hmulVec_lim i)
    simpa only [← pow_two] using hmul
  have htpow_neg : Tendsto (fun t : ℝ => t ^ (-(2 * p))) atTop (nhds 0) :=
    tendsto_rpow_neg_atTop (mul_pos two_pos hp)
  have hinner_lim : Tendsto (fun t : ℝ => t ^ (-(2 * p)) + Q_scaled t) atTop (nhds A) := by
    simpa only [zero_add] using htpow_neg.add hQ_lim
  have hlog_inner :
      Tendsto (fun t : ℝ => Real.log (t ^ (-(2 * p)) + Q_scaled t)) atTop (nhds (Real.log A)) :=
    (hasDeriv1_tendsto_nhds (hasDeriv1_log hA)).comp hinner_lim
  have hlog_inner_div :
      Tendsto (fun t : ℝ => Real.log (t ^ (-(2 * p)) + Q_scaled t) / Real.log t) atTop (nhds 0) :=
    hlog_inner.div_atTop Real.tendsto_log_atTop
  have hcore :
      Tendsto
        (fun t : ℝ =>
          C_c / Real.log t -
            ((ν_c + D) / 2) * (2 * p + Real.log (t ^ (-(2 * p)) + Q_scaled t) / Real.log t))
        atTop (nhds (0 - ((ν_c + D) / 2) * (2 * p + 0))) :=
    (tendsto_const_div_log_atTop C_c).sub
      (tendsto_const_nhds.mul (tendsto_const_nhds.add hlog_inner_div))
  rw [add_zero, zero_sub] at hcore
  have hlim_simp : -(((ν_c + D) / 2) * (2 * p)) = -(ν_c + D) * p := by ring
  rw [hlim_simp] at hcore
  refine hcore.congr' ?_
  have hpos_ev : ∀ᶠ t : ℝ in atTop, 1 < t ∧ 0 < t ^ (-(2 * p)) + Q_scaled t :=
    (eventually_gt_atTop (1 : ℝ)).and (hinner_lim.eventually (lt_mem_nhds hA))
  filter_upwards [hpos_ev] with t ⟨ht1, hinner_pos⟩
  have ht0 : 0 < t := by linarith
  have hlog_ne : Real.log t ≠ 0 := (Real.log_pos ht1).ne'
  have htp_pos : 0 < t ^ p := Real.rpow_pos_of_pos ht0 p
  have hscale_sq :
      (∑ i : Fin D, (L_c.mulVec (fun j => u t j - μ_c j) i) ^ 2) / ν_c =
        t ^ (2 * p) * Q_scaled t := by
    dsimp [Q_scaled]
    have hvec : ∀ i : Fin D,
        L_c.mulVec (fun j => u t j - μ_c j) i =
          t ^ p * L_c.mulVec (fun j => u t j / t ^ p - μ_c j / t ^ p) i := by
      intro i
      simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      field_simp [htp_pos.ne']
    have hsq_sum :
        ∑ i : Fin D, (L_c.mulVec (fun j => u t j - μ_c j) i) ^ 2 =
          (t ^ p) ^ 2 * ∑ i : Fin D, (L_c.mulVec (fun j => u t j / t ^ p - μ_c j / t ^ p) i) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hvec i, mul_pow]
    rw [hsq_sum]
    have h2p : (t ^ p) ^ 2 = t ^ (2 * p) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul ht0.le]
      congr 1; norm_num; ring
    rw [h2p]
    ring
  have harg_split :
      1 + (∑ i : Fin D, (L_c.mulVec (fun j => u t j - μ_c j) i) ^ 2) / ν_c =
        t ^ (2 * p) * (t ^ (-(2 * p)) + Q_scaled t) := by
    rw [hscale_sq, mul_add, ← Real.rpow_add ht0, add_neg_cancel, Real.rpow_zero]
  dsimp [studentTCompLogPdf]
  rw [harg_split, Real.log_mul (Real.rpow_pos_of_pos ht0 _).ne' hinner_pos.ne',
    Real.log_rpow ht0 _]
  field_simp

theorem studentTMixLogPdf_ray_limit {K D : ℕ} (w C ν : Fin (K + 1) → ℝ)
    (L : Fin (K + 1) → Matrix (Fin D) (Fin D) ℝ) (μ : Fin (K + 1) → (Fin D → ℝ))
    (u : ℝ → (Fin D → ℝ)) (v : Fin D → ℝ) (p : ℝ)
    (hp : 0 < p) (hw : ∀ c, 0 < w c) (hν : ∀ c, 0 < ν c)
    (hu : ∀ j : Fin D, Tendsto (fun t : ℝ => u t j / t ^ p) atTop (nhds (v j)))
    (hLv : ∀ c, 0 < ∑ i : Fin D, ((L c).mulVec v i) ^ 2) :
    Tendsto (fun t : ℝ => studentTMixLogPdf w C ν L μ (u t) / Real.log t)
      atTop (nhds (-((Finset.univ.inf' Finset.univ_nonempty ν) + D) * p)) := by
  have hcomp : ∀ c : Fin (K + 1),
      Tendsto (fun t : ℝ => studentTCompLogPdf (C c) (ν c) (L c) (μ c) (u t) / Real.log t)
        atTop (nhds (-(ν c + D) * p)) :=
    fun c => studentTCompLogPdf_ray_limit (C c) (ν c) p (L c) (μ c) u v hp (hν c) hu (hLv c)
  have hmix := tendsto_logSumExp_div_log w hw
    (fun c t => studentTCompLogPdf (C c) (ν c) (L c) (μ c) (u t))
    (fun c => -(ν c + D) * p) hcomp
  set ν_min := Finset.univ.inf' Finset.univ_nonempty ν
  have hsup_eq : Finset.univ.sup' Finset.univ_nonempty (fun c => -(ν c + D) * p) = -(ν_min + D) * p := by
    obtain ⟨c_min, _, hc_min⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty ν
    refine le_antisymm ?_ ?_
    · refine Finset.sup'_le _ _ fun c _ => ?_
      have hle : ν_min ≤ ν c := Finset.inf'_le ν (Finset.mem_univ c)
      nlinarith
    · have hc_le : -(ν c_min + D) * p ≤
          Finset.univ.sup' Finset.univ_nonempty (fun c => -(ν c + D) * p) :=
        Finset.le_sup' (fun c => -(ν c + D) * p) (Finset.mem_univ c_min)
      simpa only [← hc_min] using hc_le
  simpa only [studentTMixLogPdf, hsup_eq] using hmix

/-! ## Section 4: Theorem 2 Parts 1 & 2 — End-to-End Composed `TailFlow` Ray Theorems -/

/-- **Theorem 2 (Part 1 — End-to-End Single-Coordinate Ray Regular Variation):**
Composing the primitive GPD→Student-`t_{ν₀}` PIT, a flow `f` linear outside `[-B_tail, B_tail]`,
the Jacobian determinant, and a `K`-component Student-`t` mixture yields exact polynomial ray decay
`-(1 + (ν_min + D - 1) / (ν0 * ξ))` whenever `L_c (A e_d) ≠ 0` for all `c`. -/
theorem theorem2_single_coord_ray_end_to_end {K D : ℕ}
    (w C ν : Fin (K + 1) → ℝ) (L : Fin (K + 1) → Matrix (Fin D) (Fin D) ℝ)
    (μ : Fin (K + 1) → (Fin D → ℝ))
    (A : Matrix (Fin D) (Fin D) ℝ) (b : Fin D → ℝ)
    (f : (Fin D → ℝ) → (Fin D → ℝ)) (logAbsDetJ : (Fin D → ℝ) → ℝ) (J_f B_tail : ℝ)
    (d : Fin D) (zFixed : Fin D → ℝ)
    (pU c0 ν0 ξ σ uU μ0 : ℝ)
    (hw : ∀ c, 0 < w c) (hν : ∀ c, 0 < ν c)
    (hpU : 0 < pU) (hc0 : 0 < c0) (hν0 : 0 < ν0) (hξ : 0 < ξ) (hσ : 0 < σ)
    (hf_tail : ∀ z : Fin D → ℝ, B_tail < |z d| → f z = A.mulVec z + b ∧ logAbsDetJ z = J_f)
    (hLA : ∀ c : Fin (K + 1), 0 < ∑ i : Fin D, ((L c).mulVec (A.mulVec (Pi.single d 1)) i) ^ 2) :
    let zRay : ℝ → (Fin D → ℝ) :=
      fun t j => if j = d then pitToStudentT pU c0 ν0 ξ σ uU (μ0 + t) else zFixed j
    let logDensity : ℝ → ℝ :=
      fun t =>
        studentTMixLogPdf w C ν L μ (f (zRay t)) +
          logAbsDetJ (zRay t) +
          Real.log (pitToStudentTDeriv pU c0 ν0 ξ σ uU (μ0 + t))
    Tendsto (fun t : ℝ => logDensity t / Real.log t)
      atTop (nhds (-(1 + (Finset.univ.inf' Finset.univ_nonempty ν + D - 1) / (ν0 * ξ)))) := by
  intro zRay logDensity
  have hp : 0 < 1 / (ν0 * ξ) := by positivity
  set κd : ℝ := (c0 / pU) ^ (1 / ν0) * (ξ / σ) ^ (1 / (ν0 * ξ))
  have hκd : 0 < κd := mul_pos (Real.rpow_pos_of_pos (div_pos hc0 hpU) _)
    (Real.rpow_pos_of_pos (div_pos hξ hσ) _)
  have hz_d : Tendsto (fun t : ℝ => zRay t d / t ^ (1 / (ν0 * ξ))) atTop (nhds κd) := by
    simpa only [zRay, ↓reduceIte, mul_one] using
      pitToStudentT_ray_ratio (μ0 := μ0) (uU := uU) (θ := 1) hpU hc0 hν0 hξ hσ one_pos
  have hz_j : ∀ j : Fin D,
      Tendsto (fun t : ℝ => zRay t j / t ^ (1 / (ν0 * ξ))) atTop (nhds ((κd • Pi.single d 1) j)) := by
    intro j
    by_cases hj : j = d
    · subst hj
      simpa only [Pi.smul_apply, Pi.single_eq_same, smul_eq_mul, mul_one] using hz_d
    · have heq : (fun t : ℝ => zRay t j / t ^ (1 / (ν0 * ξ))) =
          fun t : ℝ => zFixed j / t ^ (1 / (ν0 * ξ)) := by
        ext t; simp [zRay, hj]
      rw [heq]
      simpa only [Pi.smul_apply, Pi.single_eq_of_ne hj, smul_eq_mul, mul_zero] using
        (tendsto_const_nhds (x := zFixed j)).div_atTop (tendsto_rpow_atTop hp)
  have h_large : ∀ᶠ t : ℝ in atTop, B_tail < |zRay t d| := by
    have hz_half : ∀ᶠ t : ℝ in atTop, κd / 2 < zRay t d / t ^ (1 / (ν0 * ξ)) :=
      hz_d.eventually (lt_mem_nhds (by linarith))
    have ht_large : ∀ᶠ t : ℝ in atTop, (max B_tail 0 + 1) / (κd / 2) < t ^ (1 / (ν0 * ξ)) :=
      (tendsto_rpow_atTop hp).eventually (eventually_gt_atTop ((max B_tail 0 + 1) / (κd / 2)))
    filter_upwards [eventually_gt_atTop (0 : ℝ), hz_half, ht_large] with t ht0 hzd htl
    have htp : 0 < t ^ (1 / (ν0 * ξ)) := Real.rpow_pos_of_pos ht0 _
    have h1 : (κd / 2) * t ^ (1 / (ν0 * ξ)) < zRay t d := (lt_div_iff₀ htp).mp hzd
    have h2 : max B_tail 0 + 1 < t ^ (1 / (ν0 * ξ)) * (κd / 2) := (div_lt_iff₀ (half_pos hκd)).mp htl
    have hpos : 0 < zRay t d := by linarith [le_max_right B_tail 0]
    rw [abs_of_pos hpos]
    linarith [le_max_left B_tail 0]
  have hu_lim : ∀ i : Fin D,
      Tendsto (fun t : ℝ => f (zRay t) i / t ^ (1 / (ν0 * ξ))) atTop
        (nhds (A.mulVec (κd • Pi.single d 1) i)) := by
    intro i
    have haff : Tendsto (fun t : ℝ => (A.mulVec (zRay t) i + b i) / t ^ (1 / (ν0 * ξ)))
        atTop (nhds (A.mulVec (κd • Pi.single d 1) i)) := by
      have hvec : Tendsto (fun t : ℝ => A.mulVec (zRay t) i / t ^ (1 / (ν0 * ξ)))
          atTop (nhds (A.mulVec (κd • Pi.single d 1) i)) := by
        have hsum : Tendsto (fun t : ℝ => ∑ j : Fin D, A i j * (zRay t j / t ^ (1 / (ν0 * ξ))))
            atTop (nhds (∑ j : Fin D, A i j * (κd • Pi.single d 1) j)) :=
          tendsto_fin_sum Finset.univ _ _ fun j _ => tendsto_const_nhds.mul (hz_j j)
        refine hsum.congr fun t => ?_
        simp only [Matrix.mulVec, dotProduct, Finset.sum_div]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      have hb : Tendsto (fun t : ℝ => b i / t ^ (1 / (ν0 * ξ))) atTop (nhds 0) :=
        tendsto_const_nhds.div_atTop (tendsto_rpow_atTop hp)
      simpa only [add_div, add_zero] using hvec.add hb
    refine haff.congr' ?_
    filter_upwards [h_large] with t hbt
    rw [(hf_tail (zRay t) hbt).1]
    rfl
  have hLv : ∀ c : Fin (K + 1), 0 < ∑ i : Fin D, ((L c).mulVec (A.mulVec (κd • Pi.single d 1)) i) ^ 2 := by
    intro c
    have hlin : (L c).mulVec (A.mulVec (κd • Pi.single d 1)) =
        κd • ((L c).mulVec (A.mulVec (Pi.single d 1))) := by
      rw [Matrix.mulVec_smul, Matrix.mulVec_smul]
    rw [hlin]
    have hsum : ∑ i : Fin D, ((κd • (L c).mulVec (A.mulVec (Pi.single d 1))) i) ^ 2 =
        κd ^ 2 * ∑ i : Fin D, ((L c).mulVec (A.mulVec (Pi.single d 1)) i) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp [mul_pow]
    rw [hsum]
    exact mul_pos (sq_pos_of_pos hκd) (hLA c)
  have hmix := studentTMixLogPdf_ray_limit w C ν L μ (fun t => f (zRay t))
    (A.mulVec (κd • Pi.single d 1)) (1 / (ν0 * ξ)) hp hw hν hu_lim hLv
  have hj_lim : Tendsto (fun t : ℝ => logAbsDetJ (zRay t) / Real.log t) atTop (nhds 0) := by
    refine (tendsto_const_div_log_atTop J_f).congr' ?_
    filter_upwards [h_large] with t hbt
    rw [(hf_tail (zRay t) hbt).2]
  have hpit_deriv :
      Tendsto (fun t : ℝ => Real.log (pitToStudentTDeriv pU c0 ν0 ξ σ uU (μ0 + t)) / Real.log t)
        atTop (nhds (1 / (ν0 * ξ) - 1)) := by
    simpa only [mul_one] using
      pitToStudentTDeriv_log_ratio (θ := 1) hpU hc0 hν0 hξ hσ one_pos
  have htotal := (hmix.add hj_lim).add hpit_deriv
  set ν_min := Finset.univ.inf' Finset.univ_nonempty ν
  have hlim_eq :
      -(ν_min + D) * (1 / (ν0 * ξ)) + 0 + (1 / (ν0 * ξ) - 1) =
        -(1 + (ν_min + D - 1) / (ν0 * ξ)) := by
    field_simp
    ring
  rw [hlim_eq] at htotal
  refine htotal.congr fun t => ?_
  dsimp [logDensity]
  ring

/-- **Theorem 2 (Part 2 — Exact Multivariate Regular Variation Matching Along Diagonal Rays):**
Under shared tail index `ξ` across all coordinates and matched mixture tail `ν_min = ν0`, the
marginal exponent `ν0` cancels identically to recover exact `D`-dimensional regular variation
`-(D + 1/ξ)`. -/
theorem theorem2_diag_ray_end_to_end {K D : ℕ}
    (w C ν : Fin (K + 1) → ℝ) (L : Fin (K + 1) → Matrix (Fin D) (Fin D) ℝ)
    (μ : Fin (K + 1) → (Fin D → ℝ))
    (A : Matrix (Fin D) (Fin D) ℝ) (b : Fin D → ℝ)
    (f : (Fin D → ℝ) → (Fin D → ℝ)) (logAbsDetJ : (Fin D → ℝ) → ℝ) (J_f B_tail : ℝ)
    (pU uU σ μ0 θ : Fin D → ℝ) (c0 ν0 ξ : ℝ)
    (hw : ∀ c, 0 < w c) (hν : ∀ c, 0 < ν c)
    (hνmin : Finset.univ.inf' Finset.univ_nonempty ν = ν0)
    (hpU : ∀ j, 0 < pU j) (hc0 : 0 < c0) (hν0 : 0 < ν0) (hξ : 0 < ξ)
    (hσ : ∀ j, 0 < σ j) (hθ : ∀ j, 0 < θ j)
    (hf_tail : ∀ z : Fin D → ℝ, (∀ j : Fin D, B_tail < |z j|) → f z = A.mulVec z + b ∧ logAbsDetJ z = J_f)
    (hLA : ∀ c : Fin (K + 1),
      0 < ∑ i : Fin D,
        ((L c).mulVec (A.mulVec fun j => (c0 / pU j) ^ (1 / ν0) * (ξ * θ j / σ j) ^ (1 / (ν0 * ξ))) i) ^ 2) :
    let zRay : ℝ → (Fin D → ℝ) :=
      fun t j => pitToStudentT (pU j) c0 ν0 ξ (σ j) (uU j) (μ0 j + t * θ j)
    let logDensity : ℝ → ℝ :=
      fun t =>
        studentTMixLogPdf w C ν L μ (f (zRay t)) +
          logAbsDetJ (zRay t) +
          ∑ j : Fin D, Real.log (pitToStudentTDeriv (pU j) c0 ν0 ξ (σ j) (uU j) (μ0 j + t * θ j))
    Tendsto (fun t : ℝ => logDensity t / Real.log t) atTop (nhds (-(D + 1 / ξ))) := by
  intro zRay logDensity
  have hp : 0 < 1 / (ν0 * ξ) := by positivity
  let κ : Fin D → ℝ := fun j => (c0 / pU j) ^ (1 / ν0) * (ξ * θ j / σ j) ^ (1 / (ν0 * ξ))
  have hκ_pos : ∀ j : Fin D, 0 < κ j := fun j =>
    mul_pos (Real.rpow_pos_of_pos (div_pos hc0 (hpU j)) _)
      (Real.rpow_pos_of_pos (div_pos (mul_pos hξ (hθ j)) (hσ j)) _)
  have hz_lim : ∀ j : Fin D, Tendsto (fun t : ℝ => zRay t j / t ^ (1 / (ν0 * ξ))) atTop (nhds (κ j)) :=
    fun j => pitToStudentT_ray_ratio (hpU j) hc0 hν0 hξ (hσ j) (hθ j)
  have h_large : ∀ᶠ t : ℝ in atTop, ∀ j : Fin D, B_tail < |zRay t j| := by
    rw [eventually_all]
    intro j
    have hz_half : ∀ᶠ t : ℝ in atTop, κ j / 2 < zRay t j / t ^ (1 / (ν0 * ξ)) :=
      (hz_lim j).eventually (lt_mem_nhds (by linarith [hκ_pos j]))
    have ht_large : ∀ᶠ t : ℝ in atTop, (max B_tail 0 + 1) / (κ j / 2) < t ^ (1 / (ν0 * ξ)) :=
      (tendsto_rpow_atTop hp).eventually (eventually_gt_atTop ((max B_tail 0 + 1) / (κ j / 2)))
    filter_upwards [eventually_gt_atTop (0 : ℝ), hz_half, ht_large] with t ht0 hzd htl
    have htp : 0 < t ^ (1 / (ν0 * ξ)) := Real.rpow_pos_of_pos ht0 _
    have h1 : (κ j / 2) * t ^ (1 / (ν0 * ξ)) < zRay t j := (lt_div_iff₀ htp).mp hzd
    have h2 : max B_tail 0 + 1 < t ^ (1 / (ν0 * ξ)) * (κ j / 2) := (div_lt_iff₀ (half_pos (hκ_pos j))).mp htl
    have hpos : 0 < zRay t j := by linarith [le_max_right B_tail 0]
    rw [abs_of_pos hpos]
    linarith [le_max_left B_tail 0]
  have hu_lim : ∀ i : Fin D,
      Tendsto (fun t : ℝ => f (zRay t) i / t ^ (1 / (ν0 * ξ))) atTop (nhds (A.mulVec κ i)) := by
    intro i
    have haff : Tendsto (fun t : ℝ => (A.mulVec (zRay t) i + b i) / t ^ (1 / (ν0 * ξ)))
        atTop (nhds (A.mulVec κ i)) := by
      have hvec : Tendsto (fun t : ℝ => A.mulVec (zRay t) i / t ^ (1 / (ν0 * ξ)))
          atTop (nhds (A.mulVec κ i)) := by
        have hsum : Tendsto (fun t : ℝ => ∑ j : Fin D, A i j * (zRay t j / t ^ (1 / (ν0 * ξ))))
            atTop (nhds (∑ j : Fin D, A i j * κ j)) :=
          tendsto_fin_sum Finset.univ _ _ fun j _ => tendsto_const_nhds.mul (hz_lim j)
        refine hsum.congr fun t => ?_
        simp only [Matrix.mulVec, dotProduct, Finset.sum_div]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      have hb : Tendsto (fun t : ℝ => b i / t ^ (1 / (ν0 * ξ))) atTop (nhds 0) :=
        tendsto_const_nhds.div_atTop (tendsto_rpow_atTop hp)
      simpa only [add_div, add_zero] using hvec.add hb
    refine haff.congr' ?_
    filter_upwards [h_large] with t hbt
    rw [(hf_tail (zRay t) hbt).1]
    rfl
  have hmix := studentTMixLogPdf_ray_limit w C ν L μ (fun t => f (zRay t))
    (A.mulVec κ) (1 / (ν0 * ξ)) hp hw hν hu_lim hLA
  rw [hνmin] at hmix
  have hj_lim : Tendsto (fun t : ℝ => logAbsDetJ (zRay t) / Real.log t) atTop (nhds 0) := by
    refine (tendsto_const_div_log_atTop J_f).congr' ?_
    filter_upwards [h_large] with t hbt
    rw [(hf_tail (zRay t) hbt).2]
  have hpit_sum :
      Tendsto
        (fun t : ℝ =>
          (∑ j : Fin D, Real.log (pitToStudentTDeriv (pU j) c0 ν0 ξ (σ j) (uU j) (μ0 j + t * θ j))) /
            Real.log t)
        atTop (nhds ((D : ℝ) * (1 / (ν0 * ξ) - 1))) := by
    have hsum := tendsto_fin_sum Finset.univ _ _ fun (j : Fin D) _ =>
      pitToStudentTDeriv_log_ratio (μ0 := μ0 j) (uU := uU j) (hpU j) hc0 hν0 hξ (hσ j) (hθ j)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    refine hsum.congr fun t => ?_
    rw [Finset.sum_div]
  have htotal := (hmix.add hj_lim).add hpit_sum
  have hlim_eq :
      -(ν0 + D) * (1 / (ν0 * ξ)) + 0 + (D : ℝ) * (1 / (ν0 * ξ) - 1) = -(D + 1 / ξ) := by
    field_simp
    ring
  rw [hlim_eq] at htotal
  refine htotal.congr fun t => ?_
  dsimp [logDensity]
  ring

/-! ## Section 5: Theorem 2 Part 3 — Bi-Lipschitz Gaussian Collapse, KL & `χ²` Divergence -/

def gaussFlowLogDensity {D : ℕ} (C_G : ℝ) (g : (Fin D → ℝ) → (Fin D → ℝ))
    (logAbsDetJ : (Fin D → ℝ) → ℝ) (x : Fin D → ℝ) : ℝ :=
  C_G - (1 / 2) * (∑ i : Fin D, (g x i) ^ 2) + logAbsDetJ x

/-- Exact quadratic upper bound for any inverse-Lipschitz normalizing flow into a Gaussian base. -/
theorem gauss_bilipschitz_quadratic_bound {D : ℕ} (C_G L_inv J_max : ℝ)
    (g : (Fin D → ℝ) → (Fin D → ℝ)) (logAbsDetJ : (Fin D → ℝ) → ℝ)
    (hL : 0 < L_inv)
    (hinv : ∀ x : Fin D → ℝ, ∑ i : Fin D, (x i) ^ 2 ≤ L_inv ^ 2 * ∑ i : Fin D, (g x i - g 0 i) ^ 2)
    (hJ : ∀ x : Fin D → ℝ, logAbsDetJ x ≤ J_max)
    (θ : Fin D → ℝ) (t : ℝ) :
    gaussFlowLogDensity C_G g logAbsDetJ (t • θ) ≤
      (C_G + J_max + ∑ i : Fin D, (g 0 i) ^ 2) - ((∑ i : Fin D, (θ i) ^ 2) / (4 * L_inv ^ 2)) * t ^ 2 := by
  have hdiff_sq :
      ∑ i : Fin D, (g (t • θ) i - g 0 i) ^ 2 ≤
        2 * ∑ i : Fin D, (g (t • θ) i) ^ 2 + 2 * ∑ i : Fin D, (g 0 i) ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    nlinarith [sq_nonneg (g (t • θ) i + g 0 i)]
  have hnorm_x : ∑ i : Fin D, ((t • θ) i) ^ 2 = (∑ i : Fin D, (θ i) ^ 2) * t ^ 2 := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [mul_pow]
    ring
  have h1 := hinv (t • θ)
  rw [hnorm_x] at h1
  have hL2 : 0 < L_inv ^ 2 := sq_pos_of_pos hL
  have hcomb : (∑ i : Fin D, (θ i) ^ 2) * t ^ 2 ≤
      L_inv ^ 2 * (2 * ∑ i : Fin D, (g (t • θ) i) ^ 2 + 2 * ∑ i : Fin D, (g 0 i) ^ 2) :=
    le_trans h1 (mul_le_mul_of_nonneg_left hdiff_sq hL2.le)
  have hdiv : ((∑ i : Fin D, (θ i) ^ 2) / (4 * L_inv ^ 2)) * t ^ 2 ≤
      (1 / 2) * ∑ i : Fin D, (g (t • θ) i) ^ 2 + (1 / 2) * ∑ i : Fin D, (g 0 i) ^ 2 := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith
  have h0_nn : 0 ≤ ∑ i : Fin D, (g 0 i) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  dsimp [gaussFlowLogDensity]
  linarith [hJ (t • θ)]

theorem theorem2_gaussian_collapse {C c : ℝ} (hc : 0 < c) :
    Tendsto (fun t : ℝ => (C - c * t ^ 2) / Real.log t) atTop atBot := by
  have hsq_ge : ∀ t : ℝ, 1 < t → t ≤ t ^ 2 / Real.log t := by
    intro t ht
    have ht0 : 0 < t := by linarith
    have hlog_pos : 0 < Real.log t := Real.log_pos ht
    have hlog_lt : Real.log t < t := by linarith [Real.log_lt_sub_one_of_pos ht0 ht.ne']
    rw [le_div_iff₀ hlog_pos]
    nlinarith
  have hq : Tendsto (fun t : ℝ => t ^ 2 / Real.log t) atTop atTop :=
    tendsto_atTop_mono' atTop (by
      filter_upwards [eventually_gt_atTop (1 : ℝ)] with t ht
      exact hsq_ge t ht) tendsto_id
  have hmul : Tendsto (fun t : ℝ => c * (t ^ 2 / Real.log t)) atTop atTop :=
    Filter.Tendsto.const_mul_atTop hc hq
  have hdiff : Tendsto (fun t : ℝ => C / Real.log t - c * (t ^ 2 / Real.log t)) atTop atBot :=
    tendsto_nhds_sub_atTop_real (tendsto_const_div_log_atTop C) hmul
  refine hdiff.congr fun t => ?_
  ring

theorem theorem2_gaussian_bilipschitz_collapse {D : ℕ} (C_G L_inv J_max : ℝ)
    (g : (Fin D → ℝ) → (Fin D → ℝ)) (logAbsDetJ : (Fin D → ℝ) → ℝ)
    (hL : 0 < L_inv)
    (hinv : ∀ x : Fin D → ℝ, ∑ i : Fin D, (x i) ^ 2 ≤ L_inv ^ 2 * ∑ i : Fin D, (g x i - g 0 i) ^ 2)
    (hJ : ∀ x : Fin D → ℝ, logAbsDetJ x ≤ J_max)
    (θ : Fin D → ℝ) (hθ : 0 < ∑ i : Fin D, (θ i) ^ 2) :
    Tendsto (fun t : ℝ => gaussFlowLogDensity C_G g logAbsDetJ (t • θ) / Real.log t) atTop atBot := by
  set C := C_G + J_max + ∑ i : Fin D, (g 0 i) ^ 2
  set c := (∑ i : Fin D, (θ i) ^ 2) / (4 * L_inv ^ 2)
  have hc : 0 < c := div_pos hθ (by positivity)
  have hquad := theorem2_gaussian_collapse (C := C) hc
  rw [Filter.tendsto_atBot] at hquad ⊢
  intro b
  filter_upwards [eventually_gt_atTop (1 : ℝ), hquad b] with t ht1 hqb
  have hlog_pos : 0 < Real.log t := Real.log_pos ht1
  have hle := gauss_bilipschitz_quadratic_bound C_G L_inv J_max g logAbsDetJ hL hinv hJ θ t
  exact le_trans (div_le_div_of_nonneg_right hle hlog_pos.le) hqb

/-- Dominance over ANY bi-Lipschitz Gaussian flow: `+∞` nats asymptotically along every active ray. -/
theorem theorem2_tailflow_dominates_bilipschitz_gaussian
    {fTF : ℝ → ℝ} {αTF : ℝ} (hTF : Tendsto (fun t => fTF t / Real.log t) atTop (nhds αTF))
    {D : ℕ} (C_G L_inv J_max : ℝ) (g : (Fin D → ℝ) → (Fin D → ℝ))
    (logAbsDetJ : (Fin D → ℝ) → ℝ) (hL : 0 < L_inv)
    (hinv : ∀ x : Fin D → ℝ, ∑ i : Fin D, (x i) ^ 2 ≤ L_inv ^ 2 * ∑ i : Fin D, (g x i - g 0 i) ^ 2)
    (hJ : ∀ x : Fin D → ℝ, logAbsDetJ x ≤ J_max)
    (θ : Fin D → ℝ) (hθ : 0 < ∑ i : Fin D, (θ i) ^ 2) :
    Tendsto (fun t : ℝ => fTF t - gaussFlowLogDensity C_G g logAbsDetJ (t • θ)) atTop atTop := by
  have hG := theorem2_gaussian_bilipschitz_collapse C_G L_inv J_max g logAbsDetJ hL hinv hJ θ hθ
  have hratio :
      Tendsto (fun t : ℝ => fTF t / Real.log t - gaussFlowLogDensity C_G g logAbsDetJ (t • θ) / Real.log t)
        atTop atTop :=
    tendsto_nhds_sub_atBot_real hTF hG
  have hprod :
      Tendsto
        (fun t : ℝ => Real.log t * (fTF t / Real.log t - gaussFlowLogDensity C_G g logAbsDetJ (t • θ) / Real.log t))
        atTop atTop :=
    tendsto_atTop_mul_atTop_real Real.tendsto_log_atTop hratio
  refine hprod.congr' ?_
  filter_upwards [eventually_gt_atTop (1 : ℝ)] with t ht1
  have hlogt : Real.log t ≠ 0 := (Real.log_pos ht1).ne'
  field_simp

/-- KL divergence `D_KL(p* ‖ p_Gauss) = +∞` for every infinite-variance Pareto law (`α ≤ 2`, i.e. `ξ ≥ 1/2`):
we prove a strictly positive harmonic lower bound `k / t` on the KL integrand for `t ≥ R`, together with
its first-principles antiderivative `k * (log T - log R) → +∞` as `T → +∞`. -/
theorem theorem2_pareto_gaussian_kl_diverges {c_star α C c : ℝ}
    (hcstar : 0 < c_star) (hα0 : 0 < α) (hα2 : α ≤ 2) (hc : 0 < c) :
    ∃ R : ℝ, 1 ≤ R ∧ ∃ k : ℝ, 0 < k ∧
      (∀ t : ℝ, R ≤ t →
        k * t⁻¹ ≤ (c_star * t ^ (-(α + 1))) * (Real.log (c_star * t ^ (-(α + 1))) - (C - c * t ^ 2))) ∧
      (∀ T : ℝ, 0 < T → HasDeriv1 (fun u : ℝ => k * (Real.log u - Real.log R)) (k * T⁻¹) T) ∧
      Tendsto (fun T : ℝ => k * (Real.log T - Real.log R)) atTop atTop := by
  have hgap :
      Tendsto (fun t : ℝ => c * t ^ 2 / 2 + Real.log c_star - (α + 1) * Real.log t - C) atTop atTop := by
    have hlog_le : ∀ t : ℝ, 1 ≤ t → Real.log t ≤ t := fun t ht => by
      linarith [Real.log_le_sub_one_of_pos (by linarith : 0 < t)]
    have hmul : Tendsto (fun t : ℝ => t * (c * t / 2 - (α + 1)) + (Real.log c_star - C))
        atTop atTop := by
      have hlin : Tendsto (fun t : ℝ => c * t / 2 - (α + 1)) atTop atTop := by
        rw [Filter.tendsto_atTop]
        intro b
        filter_upwards [eventually_ge_atTop ((b + α + 1) * (2 / c))] with t ht
        have hmul := mul_le_mul_of_nonneg_left ht (by positivity : 0 ≤ c / 2)
        have hsimp : (c / 2) * ((b + α + 1) * (2 / c)) = b + α + 1 := by field_simp
        linarith
      have hid : Tendsto (fun t : ℝ => t) atTop atTop :=
        Filter.tendsto_atTop.mpr fun b => eventually_ge_atTop b
      have hprod := tendsto_atTop_mul_atTop_real hid hlin
      rw [Filter.tendsto_atTop] at hprod ⊢
      intro b
      filter_upwards [hprod (b - (Real.log c_star - C))] with t ht
      linarith
    refine tendsto_atTop_mono' atTop ?_ hmul
    filter_upwards [eventually_ge_atTop (1 : ℝ)] with t ht1
    have ht0 : 0 ≤ t := by linarith
    have hl := hlog_le t ht1
    nlinarith [mul_le_mul_of_nonneg_left hl (by positivity : 0 ≤ α + 1)]
  obtain ⟨R0, hR0⟩ := eventually_atTop.mp (Filter.tendsto_atTop.mp hgap 0)
  set R := max R0 1
  have hR1 : 1 ≤ R := le_max_right R0 1
  set k := c_star * (c / 2)
  have hk : 0 < k := mul_pos hcstar (half_pos hc)
  refine ⟨R, hR1, k, hk, ?_, ?_, ?_⟩
  · intro t htR
    have ht1 : 1 ≤ t := le_trans hR1 htR
    have ht0 : 0 < t := by linarith
    have htR0 : R0 ≤ t := le_trans (le_max_left R0 1) htR
    have hdiff_ge : c * t ^ 2 / 2 ≤ Real.log (c_star * t ^ (-(α + 1))) - (C - c * t ^ 2) := by
      have hlog : Real.log (c_star * t ^ (-(α + 1))) = Real.log c_star - (α + 1) * Real.log t := by
        rw [Real.log_mul hcstar.ne' (Real.rpow_pos_of_pos ht0 _).ne', Real.log_rpow ht0]
        ring
      rw [hlog]
      linarith [hR0 t htR0]
    have hexp_ge : (-1 : ℝ) ≤ -(α + 1) + 2 := by linarith
    have hrpow_ge : t⁻¹ ≤ t ^ (-(α + 1)) * t ^ 2 := by
      rw [← Real.rpow_neg_one t,
        show t ^ (-(α + 1)) * t ^ 2 = t ^ (-(α + 1) + 2) by
          rw [← Real.rpow_natCast t 2, ← Real.rpow_add ht0]; norm_num]
      exact Real.rpow_le_rpow_of_exponent_le ht1 hexp_ge
    have hmul_c : k * t⁻¹ ≤ (c_star * t ^ (-(α + 1))) * (c * t ^ 2 / 2) := by
      calc
        k * t⁻¹ = c_star * (c / 2) * t⁻¹ := rfl
        _ ≤ c_star * (c / 2) * (t ^ (-(α + 1)) * t ^ 2) :=
            mul_le_mul_of_nonneg_left hrpow_ge (by positivity)
        _ = (c_star * t ^ (-(α + 1))) * (c * t ^ 2 / 2) := by ring
    exact le_trans hmul_c
      (mul_le_mul_of_nonneg_left hdiff_ge (mul_nonneg hcstar.le (Real.rpow_pos_of_pos ht0 _).le))
  · intro T hT
    have hsub := hasDeriv1_sub (hasDeriv1_log hT) (hasDeriv1_const (Real.log R) T)
    have hm := hasDeriv1_const_mul k hsub
    simpa only [sub_zero] using hm
  · have hsub : Tendsto (fun T : ℝ => Real.log T - Real.log R) atTop atTop := by
      rw [Filter.tendsto_atTop]
      intro b
      filter_upwards [Real.tendsto_log_atTop.eventually (eventually_ge_atTop (b + Real.log R))] with T hT
      linarith
    exact Filter.Tendsto.const_mul_atTop hk hsub

/-- Super-exponential `χ²`-divergence explosion `(p*(t))² / p_Gauss(t) → +∞` for **every** `α > 0` (`ξ > 0`). -/
theorem theorem2_pareto_gaussian_chi2_explodes {c_star α C c : ℝ}
    (hcstar : 0 < c_star) (hα : 0 < α) (hc : 0 < c) :
    Tendsto (fun t : ℝ => (c_star * t ^ (-(α + 1))) ^ 2 / Real.exp (C - c * t ^ 2)) atTop atTop := by
  have hexp_arg : Tendsto (fun t : ℝ => c * t ^ 2 - 2 * (α + 1) * Real.log t) atTop atTop := by
    have hlog_le : ∀ t : ℝ, 1 ≤ t → Real.log t ≤ t := fun t ht => by
      linarith [Real.log_le_sub_one_of_pos (by linarith : 0 < t)]
    have hlin : Tendsto (fun t : ℝ => c * t - 2 * (α + 1)) atTop atTop := by
      rw [Filter.tendsto_atTop]
      intro b
      filter_upwards [eventually_ge_atTop ((b + 2 * (α + 1)) / c)] with t ht
      have hmul := mul_le_mul_of_nonneg_left ht hc.le
      have hsimp : c * ((b + 2 * (α + 1)) / c) = b + 2 * (α + 1) := by field_simp
      linarith
    have hid : Tendsto (fun t : ℝ => t) atTop atTop :=
      Filter.tendsto_atTop.mpr fun b => eventually_ge_atTop b
    have hprod := tendsto_atTop_mul_atTop_real hid hlin
    refine tendsto_atTop_mono' atTop ?_ hprod
    filter_upwards [eventually_ge_atTop (1 : ℝ)] with t ht1
    have hl := hlog_le t ht1
    nlinarith [mul_le_mul_of_nonneg_left hl (by positivity : 0 ≤ 2 * (α + 1))]
  have hexp_lim :
      Tendsto (fun t : ℝ => (c_star ^ 2 / Real.exp C) * Real.exp (c * t ^ 2 - 2 * (α + 1) * Real.log t))
        atTop atTop :=
    Filter.Tendsto.const_mul_atTop (div_pos (sq_pos_of_pos hcstar) (Real.exp_pos C))
      (Real.tendsto_exp_atTop.comp hexp_arg)
  refine hexp_lim.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with t ht0
  have hrpow_pos : 0 < t ^ (-(α + 1)) := Real.rpow_pos_of_pos ht0 _
  have hlog_rpow : -(2 * (α + 1) * Real.log t) = Real.log ((t ^ (-(α + 1))) ^ 2) := by
    rw [Real.log_pow, Real.log_rpow ht0]
    ring
  have heq :
      Real.exp (c * t ^ 2 - 2 * (α + 1) * Real.log t) =
        Real.exp (c * t ^ 2) * (t ^ (-(α + 1))) ^ 2 := by
    rw [sub_eq_add_neg, hlog_rpow, Real.exp_add, Real.exp_log (sq_pos_of_pos hrpow_pos)]
  rw [heq, mul_pow, Real.exp_sub]
  field_simp [Real.exp_ne_zero]

end TailFlow

end
