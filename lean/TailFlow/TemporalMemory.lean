import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.LinearAlgebra.Matrix.Defs
import Mathlib.Tactic

/-!
# Theorem 3 from First Principles (`TailFlow.TemporalMemory`)

First-principles formalization of continuous-time `FastWeightTemporalMemory` and
`IrregularFastWeightContext`:
1. Exponential time-gap decay `γ(Δt) = exp(-λ Δt)`: `γ(0) = 1`, strict positivity,
   `(0, 1]` contraction, anti-monotonicity, continuous-time semigroup law `exp_decay_semigroup`,
   and asymptotic forgetting `γ(Δt) → 0` as `Δt → +∞`.
2. Actual `FastWeightTemporalMemory` matrix recurrence `S_{n+1} = γ(Δt_n) S_n + α_n (v_n k_nᵀ)`:
   exact closed-form continuous-time kernel unrolling `fastWeightState_closed_form`, plus
   uniform BIBO stability bound `|S_n a b| ≤ A * B / (1 - exp(-λ δ))` for irregular step gaps `Δt_n ≥ δ > 0`.
3. Zero-axiom strict causality: `causal_state_zero_lookahead`, `causal_fold_zero_lookahead`,
   and `fastWeightState_zero_lookahead` proving exact invariance to arbitrary perturbations at indices `≥ t`.
-/

noncomputable section

open Filter Matrix
open scoped BigOperators

namespace TailFlow

/-! ## Section 1: Continuous-Time Exponential Decay Semigroup -/

/-- Continuous-time exponential decay `γ(Δt) = exp(-λ Δt)`. -/
def expDecay (lam dt : ℝ) : ℝ :=
  Real.exp (-(lam * dt))

theorem exp_decay_zero (lam : ℝ) : expDecay lam 0 = 1 := by
  simp [expDecay]

theorem exp_decay_pos (lam dt : ℝ) : 0 < expDecay lam dt :=
  Real.exp_pos _

theorem exp_decay_le_one {lam dt : ℝ} (hlam : 0 ≤ lam) (hdt : 0 ≤ dt) :
    expDecay lam dt ≤ 1 := by
  dsimp [expDecay]
  exact Real.exp_le_one_iff.mpr (by nlinarith)

theorem exp_decay_lt_one {lam dt : ℝ} (hlam : 0 < lam) (hdt : 0 < dt) :
    expDecay lam dt < 1 := by
  dsimp [expDecay]
  exact Real.exp_lt_one_iff.mpr (by nlinarith)

theorem exp_decay_anti {lam dt1 dt2 : ℝ} (hlam : 0 ≤ lam) (hdt : dt1 ≤ dt2) :
    expDecay lam dt2 ≤ expDecay lam dt1 := by
  dsimp [expDecay]
  exact Real.exp_le_exp.mpr (by nlinarith)

theorem exp_decay_semigroup (lam dt1 dt2 : ℝ) :
    expDecay lam (dt1 + dt2) = expDecay lam dt1 * expDecay lam dt2 := by
  dsimp [expDecay]
  rw [show -(lam * (dt1 + dt2)) = -(lam * dt1) + -(lam * dt2) by ring, Real.exp_add]

theorem exp_decay_tendsto_zero {lam : ℝ} (hlam : 0 < lam) :
    Tendsto (fun dt : ℝ => expDecay lam dt) atTop (nhds 0) := by
  dsimp [expDecay]
  have hmul : Tendsto (fun dt : ℝ => lam * dt) atTop atTop :=
    Filter.Tendsto.const_mul_atTop hlam (Filter.tendsto_atTop.mpr fun b => eventually_ge_atTop b)
  have hneg : Tendsto (fun dt : ℝ => -(lam * dt)) atTop atBot := by
    rw [Filter.tendsto_atBot]
    intro b
    filter_upwards [hmul.eventually (eventually_ge_atTop (-b))] with x hx
    linarith
  exact Real.tendsto_exp_atBot.comp hneg

/-! ## Section 2: `FastWeightTemporalMemory` Matrix Recurrence & BIBO Stability -/

/-- Single step of `FastWeightTemporalMemory`: `γ(Δt) M + α (v kᵀ)`. -/
def fastWeightStep {dv dk : ℕ} (lam : ℝ) (M : Matrix (Fin dv) (Fin dk) ℝ)
    (dt α : ℝ) (v : Fin dv → ℝ) (k : Fin dk → ℝ) : Matrix (Fin dv) (Fin dk) ℝ :=
  expDecay lam dt • M + α • Matrix.vecMulVec v k

/-- Causal matrix state fold after processing steps `0, ..., n - 1`. -/
def fastWeightState {dv dk : ℕ} (lam : ℝ) (alphas : ℕ → ℝ)
    (vs : ℕ → (Fin dv → ℝ)) (ks : ℕ → (Fin dk → ℝ)) (dts : ℕ → ℝ) :
    ℕ → Matrix (Fin dv) (Fin dk) ℝ
  | 0 => 0
  | n + 1 =>
      fastWeightStep lam (fastWeightState lam alphas vs ks dts n)
        (dts n) (alphas n) (vs n) (ks n)

/-- Total elapsed continuous time between token `j` and horizon `n`: `∑_{r=j+1}^{n-1} Δt_r`. -/
def elapsedBetween (dts : ℕ → ℝ) (j n : ℕ) : ℝ :=
  ∑ r ∈ Finset.Ico (j + 1) n, dts r

/-- Exact unrolling of the `FastWeightTemporalMemory` ODE recurrence into an exponential kernel sum. -/
theorem fastWeightState_closed_form {dv dk : ℕ} (lam : ℝ) (alphas : ℕ → ℝ)
    (vs : ℕ → (Fin dv → ℝ)) (ks : ℕ → (Fin dk → ℝ)) (dts : ℕ → ℝ) :
    ∀ n : ℕ,
      fastWeightState lam alphas vs ks dts n =
        ∑ j ∈ Finset.range n,
          (expDecay lam (elapsedBetween dts j n) * alphas j) • Matrix.vecMulVec (vs j) (ks j)
  | 0 => by simp [fastWeightState]
  | n + 1 => by
      have ih := fastWeightState_closed_form lam alphas vs ks dts n
      dsimp only [fastWeightState, fastWeightStep]
      rw [ih, Finset.smul_sum, Finset.sum_range_succ]
      have hprefix :
          (∑ j ∈ Finset.range n,
              expDecay lam (dts n) •
                ((expDecay lam (elapsedBetween dts j n) * alphas j) • Matrix.vecMulVec (vs j) (ks j))) =
            ∑ j ∈ Finset.range n,
              (expDecay lam (elapsedBetween dts j (n + 1)) * alphas j) • Matrix.vecMulVec (vs j) (ks j) := by
        refine Finset.sum_congr rfl fun j hj => ?_
        have hjn : j + 1 ≤ n := Finset.mem_range.mp hj
        have helapsed : elapsedBetween dts j (n + 1) = dts n + elapsedBetween dts j n := by
          dsimp [elapsedBetween]
          have hs_eq : Finset.Ico (j + 1) (n + 1) = insert n (Finset.Ico (j + 1) n) := by
            ext m
            simp only [Finset.mem_Ico, Finset.mem_insert]
            omega
          have hn_not : n ∉ Finset.Ico (j + 1) n := by simp
          rw [hs_eq, Finset.sum_insert hn_not]
        rw [smul_smul, helapsed, exp_decay_semigroup, mul_assoc]
      have hlast :
          (expDecay lam (elapsedBetween dts n (n + 1)) * alphas n) • Matrix.vecMulVec (vs n) (ks n) =
            alphas n • Matrix.vecMulVec (vs n) (ks n) := by
        have h0 : elapsedBetween dts n (n + 1) = 0 := by
          simp [elapsedBetween]
        rw [h0, exp_decay_zero, one_mul]
      rw [hprefix, hlast]

/-- Uniform BIBO stability of `FastWeightTemporalMemory` under arbitrary irregular gaps `Δt_n ≥ δ > 0`:
every memory entry satisfies `|S_n a b| ≤ A * B / (1 - exp(-λ δ))` for all `n : ℕ`. -/
theorem fastWeightState_bibo_bounded {dv dk : ℕ} (lam δ A B : ℝ)
    (alphas : ℕ → ℝ) (vs : ℕ → (Fin dv → ℝ)) (ks : ℕ → (Fin dk → ℝ)) (dts : ℕ → ℝ)
    (hlam : 0 < lam) (hδ : 0 < δ) (hdts : ∀ j, δ ≤ dts j)
    (hA : 0 ≤ A) (halphas : ∀ j, |alphas j| ≤ A)
    (hB : 0 ≤ B) (hvk : ∀ j a b, |vs j a * ks j b| ≤ B) :
    ∀ n : ℕ, ∀ (a : Fin dv) (b : Fin dk),
      |(fastWeightState lam alphas vs ks dts n) a b| ≤ A * B / (1 - expDecay lam δ) := by
  set ρ := expDecay lam δ
  have hρ_pos : 0 < ρ := exp_decay_pos lam δ
  have hρ_lt : ρ < 1 := exp_decay_lt_one hlam hδ
  have hden_pos : 0 < 1 - ρ := sub_pos.mpr hρ_lt
  set M_bound := A * B / (1 - ρ)
  have hM_nn : 0 ≤ M_bound := div_nonneg (mul_nonneg hA hB) hden_pos.le
  have hrec : ρ * M_bound + A * B = M_bound := by
    dsimp [M_bound]
    field_simp [hden_pos.ne']
    ring
  intro n
  induction n with
  | zero =>
      intro a b
      simp [fastWeightState, hM_nn]
  | succ k ih =>
      intro a b
      have hstep :
          |(fastWeightState lam alphas vs ks dts (k + 1)) a b| ≤
            expDecay lam (dts k) * |(fastWeightState lam alphas vs ks dts k) a b| +
              |alphas k| * |vs k a * ks k b| := by
        dsimp [fastWeightState, fastWeightStep]
        simp only [Matrix.vecMulVec_apply]
        have htri := abs_add_le
          (expDecay lam (dts k) * (fastWeightState lam alphas vs ks dts k) a b)
          (alphas k * (vs k a * ks k b))
        rw [abs_mul, abs_mul, abs_of_pos (exp_decay_pos lam (dts k))] at htri
        exact htri
      have hdecay : expDecay lam (dts k) ≤ ρ := exp_decay_anti hlam.le (hdts k)
      have hterm1 : expDecay lam (dts k) * |(fastWeightState lam alphas vs ks dts k) a b| ≤ ρ * M_bound :=
        mul_le_mul hdecay (ih a b) (abs_nonneg _) hρ_pos.le
      have hterm2 : |alphas k| * |vs k a * ks k b| ≤ A * B :=
        mul_le_mul (halphas k) (hvk k a b) (abs_nonneg _) hA
      linarith

/-! ## Section 3: Strict Zero-Lookahead Causality (Constructive, Zero Axioms) -/

/-- Causal state just BEFORE processing step `t` (depends strictly on indices `0 .. t - 1`). -/
def causalStateBefore {σ α τ : Type*} (s0 : σ) (step : σ → α → τ → σ)
    (xs : ℕ → α) (dts : ℕ → τ) : ℕ → σ
  | 0 => s0
  | k + 1 => step (causalStateBefore s0 step xs dts k) (xs k) (dts k)

/-- Causal readout at step `t` produced by reading memory BEFORE updating with `(xs t, dts t)`. -/
def causalReadoutAt {σ α τ β : Type*} (s0 : σ) (step : σ → α → τ → σ) (readout : σ → β)
    (xs : ℕ → α) (dts : ℕ → τ) (t : ℕ) : β :=
  readout (causalStateBefore s0 step xs dts t)

theorem causal_state_zero_lookahead {σ α τ : Type*} (s0 : σ) (step : σ → α → τ → σ)
    (xs ys : ℕ → α) (dts dts' : ℕ → τ) (t : ℕ)
    (hagree : ∀ k < t, xs k = ys k ∧ dts k = dts' k) :
    ∀ i ≤ t, causalStateBefore s0 step xs dts i = causalStateBefore s0 step ys dts' i := by
  intro i hi
  induction i with
  | zero => rfl
  | succ k ih =>
      have hk_lt : k < t := Nat.lt_of_lt_of_le (Nat.lt_succ_self k) hi
      have hstate : causalStateBefore s0 step xs dts k = causalStateBefore s0 step ys dts' k :=
        ih hk_lt.le
      obtain ⟨hx, hdt⟩ := hagree k hk_lt
      dsimp [causalStateBefore]
      rw [hstate, hx, hdt]

theorem causal_fold_zero_lookahead {σ α τ β : Type*} (s0 : σ) (step : σ → α → τ → σ)
    (readout : σ → β) (xs ys : ℕ → α) (dts dts' : ℕ → τ) (t : ℕ)
    (hagree : ∀ k < t, xs k = ys k ∧ dts k = dts' k) :
    ∀ i ≤ t, causalReadoutAt s0 step readout xs dts i =
      causalReadoutAt s0 step readout ys dts' i := by
  intro i hi
  dsimp [causalReadoutAt]
  rw [causal_state_zero_lookahead s0 step xs ys dts dts' t hagree i hi]

/-- Concrete specialization: `FastWeightTemporalMemory` up to step `t` is invariant to all indices `≥ t`. -/
theorem fastWeightState_zero_lookahead {dv dk : ℕ} (lam : ℝ)
    (alphas1 alphas2 : ℕ → ℝ) (vs1 vs2 : ℕ → (Fin dv → ℝ))
    (ks1 ks2 : ℕ → (Fin dk → ℝ)) (dts1 dts2 : ℕ → ℝ) (t : ℕ)
    (hagree : ∀ k < t, alphas1 k = alphas2 k ∧ vs1 k = vs2 k ∧ ks1 k = ks2 k ∧ dts1 k = dts2 k) :
    ∀ i ≤ t,
      fastWeightState lam alphas1 vs1 ks1 dts1 i =
        fastWeightState lam alphas2 vs2 ks2 dts2 i := by
  intro i hi
  induction i with
  | zero => rfl
  | succ k ih =>
      have hk_lt : k < t := Nat.lt_of_lt_of_le (Nat.lt_succ_self k) hi
      have hstate := ih hk_lt.le
      obtain ⟨ha, hv, hk, hdt⟩ := hagree k hk_lt
      dsimp [fastWeightState]
      rw [hstate, ha, hv, hk, hdt]

end TailFlow

end
