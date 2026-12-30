import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Formal First-Principles Lean 4 Verification of Burst-SPOT & Causal Rolling EVT
(`TailFlow.RollingEVT`)

Machine-checked Lean 4 (`v4.36.0`, zero `sorry`, zero `admit`, standard axioms only, with
constructive **zero-axiom** Burst-SPOT state-machine and causality theorems) formalizing the
pure-Rust and Python rolling EVT kernels:
- `rust/src/tail_analytics.rs` (`quantile_sorted`, `fit_gpd_mle_rs`, `score_evt_scalar_rs`,
  `evt_inv_prob_rs`, `rolling_evt_calibrate_rs`)
- `event_jepa_cube/tail_analytics.py` (`StreamingEVTDetector.burst_spot`, `rolling_evt_calibrate_scores`)
- `event_jepa_cube/tail_flow.py` (`exclude_anomalies=False` default per `Y-010`, `TD-012`, `HYP-012`)

1. **Section 1 — GPD Tail Calibration, Exact Inverse Quantile Bijection & Tie-Preserving Quantiles:**
   - `evt_tail_prob_inv_left_pos` & `evt_tail_prob_inv_right_pos`: exact two-sided bijection between
     calibrated GPD tail probability `p ∈ (0, tailFrac]` and alarm threshold `s ≥ u` for `ξ > 0`.
   - `evt_tail_prob_inv_left_exp` & `evt_tail_prob_inv_right_exp`: exact two-sided bijection in the
     exponential limit (`ξ = 0`).
   - `evt_tail_prob_antitone_pos`: higher anomaly score strictly lowers/preserves tail p-value.
   - `evt_quantile_interp_bounds`: linear quantile interpolation stays inside `[v_lo, v_hi]` and
     preserves exact ties (`v_lo = v_hi → v_lo`).
2. **Section 2 — Smith (1985) Boundary-Pole Guard & Grimshaw Profile Likelihood (`INV-004`):**
   - `smith_boundary_pole_guard`: for `-0.95 / y_max ≤ θ` and `0 < y ≤ y_max`, `0.05 ≤ 1 + θ y`,
     guaranteeing every `log(1 + θ y_i)` stays strictly bounded away from the `θ → -1 / y_max` pole.
   - `grimshaw_sigma_hat_pos`: for any `θ ≠ 0` with `1 + θ y_i > 0` across positive exceedances,
     `ξ_hat = (1/n) ∑ log(1 + θ y_i)` has the exact sign of `θ`, hence `σ_hat = ξ_hat / θ > 0`.
3. **Section 3 — Burst-SPOT State Machine, Winsorization & Zero-Lookahead Causality (Zero Axioms):**
   - `rolling_evt_default_never_excludes`: under `excludeAnomalies = false` (`Y-010`/`TD-012`),
     every finite score enters the rolling window (`skipPush = false`), eliminating the finite-window
     censoring ratchet (`HYP-012`).
   - `burst_spot_single_spike_admitted`: with `minConsecutiveToExclude ≥ 2`, an isolated single-step
     spike never skips window admission (`skipPush = false`).
   - `burst_spot_cap_triggers_adaptation`: hitting `maxConsecutiveExclusions = some cap` enters
     adaptation mode (`inAdaptation = true`, `skipPush = false`, `adaptationRemaining = windowSize`).
   - `rolling_evt_winsorize_le_cap`: conditional GPD-quantile Winsorization (`winsorizeAdmittedReal`,
     mirroring `rust/src/tail_analytics.rs:1248-1256`) caps admitted scores by `min s capVal`
     when `inAdaptation = false`, `winsorizeAlpha = some w`, and `pVal ≤ w`, while leaving non-tail
     scores (`w < pVal`) unaltered.
   - `rolling_evt_winsorize_bypassed_in_adaptation` (**zero axioms**): during regime-adaptation
     mode (`inAdaptation = true`), Winsorization (`winsorizeAdmitted`) is completely bypassed so
     admitted scores enter uncapped (`= s`) to let the rolling window adapt to a permanent shift.
   - `rolling_evt_prefix_zero_lookahead`: causal rolling EVT outputs at steps `i ≤ t` depend
     strictly on `stream[0..t]` and are identically invariant to arbitrary perturbations at `> t`.
   - `rolling_evt_laws_zero_axiom`: bundled **zero-axiom** constructive certification theorem.
-/

open scoped BigOperators

namespace TailFlow

/-! ## Section 1: GPD Tail Probability, Exact Alarm Quantile Bijection & Quantile Interpolation -/

/-- Calibrated GPD tail probability `p(s) = tailFrac * (1 + ξ (s - u) / σ)^(-1/ξ)` for `ξ > 0`. -/
noncomputable def evtTailProbPos (u xi sigma tailFrac s : ℝ) : ℝ :=
  tailFrac * (1 + xi * (s - u) / sigma) ^ (-(1 / xi))

/-- Exact inverse GPD alarm threshold `u + (σ / ξ) * ((p / tailFrac)^(-ξ) - 1)` for `ξ > 0`. -/
noncomputable def evtInvProbPos (u xi sigma tailFrac p : ℝ) : ℝ :=
  u + (sigma / xi) * ((p / tailFrac) ^ (-xi) - 1)

/-- Calibrated exponential-limit tail probability `p(s) = tailFrac * exp(-(s - u) / σ)` (`ξ = 0`). -/
noncomputable def evtTailProbExp (u sigma tailFrac s : ℝ) : ℝ :=
  tailFrac * Real.exp (-((s - u) / sigma))

/-- Exact inverse exponential-limit alarm threshold `u - σ * log (p / tailFrac)` (`ξ = 0`). -/
noncomputable def evtInvProbExp (u sigma tailFrac p : ℝ) : ℝ :=
  u - sigma * Real.log (p / tailFrac)

/-- Left inverse (`evtInvProbPos ∘ evtTailProbPos = id`) for `ξ > 0`, `σ > 0`, `tailFrac > 0`, `s ≥ u`. -/
theorem evt_tail_prob_inv_left_pos {u xi sigma tailFrac s : ℝ}
    (hxi : 0 < xi) (hsigma : 0 < sigma) (htf : 0 < tailFrac) (hs : u ≤ s) :
    evtInvProbPos u xi sigma tailFrac (evtTailProbPos u xi sigma tailFrac s) = s := by
  unfold evtInvProbPos evtTailProbPos
  have hinner_pos : 0 < 1 + xi * (s - u) / sigma := by
    have hnum : 0 ≤ xi * (s - u) / sigma :=
      div_nonneg (mul_nonneg hxi.le (sub_nonneg.mpr hs)) hsigma.le
    linarith
  have hdiv :
      tailFrac * (1 + xi * (s - u) / sigma) ^ (-(1 / xi)) / tailFrac =
        (1 + xi * (s - u) / sigma) ^ (-(1 / xi)) := by
    field_simp [htf.ne']
  rw [hdiv, ← Real.rpow_mul hinner_pos.le]
  have hexp : -(1 / xi) * -xi = 1 := by
    field_simp [hxi.ne']
  rw [hexp, Real.rpow_one]
  field_simp [hxi.ne', hsigma.ne']
  ring

/-- Right inverse (`evtTailProbPos ∘ evtInvProbPos = id`) for `ξ > 0`, `σ > 0`, `tailFrac > 0`, `p > 0`
    (applied in the GPD tail branch `0 < p < tailFrac` of `evt_inv_prob_rs`; algebraically valid for all `p > 0`). -/
theorem evt_tail_prob_inv_right_pos {u xi sigma tailFrac p : ℝ}
    (hxi : 0 < xi) (hsigma : 0 < sigma) (htf : 0 < tailFrac) (hp : 0 < p) :
    evtTailProbPos u xi sigma tailFrac (evtInvProbPos u xi sigma tailFrac p) = p := by
  unfold evtTailProbPos evtInvProbPos
  have hratio_pos : 0 < p / tailFrac := div_pos hp htf
  have hsimp :
      1 + xi * (u + sigma / xi * ((p / tailFrac) ^ (-xi) - 1) - u) / sigma =
        (p / tailFrac) ^ (-xi) := by
    field_simp [hxi.ne', hsigma.ne']
    ring
  rw [hsimp, ← Real.rpow_mul hratio_pos.le]
  have hexp : -xi * -(1 / xi) = 1 := by
    field_simp [hxi.ne']
  rw [hexp, Real.rpow_one]
  field_simp [htf.ne']

/-- Left inverse in the exponential (`ξ = 0`) fallback regime. -/
theorem evt_tail_prob_inv_left_exp {u sigma tailFrac s : ℝ}
    (hsigma : 0 < sigma) (htf : 0 < tailFrac) :
    evtInvProbExp u sigma tailFrac (evtTailProbExp u sigma tailFrac s) = s := by
  unfold evtInvProbExp evtTailProbExp
  have hdiv :
      tailFrac * Real.exp (-((s - u) / sigma)) / tailFrac =
        Real.exp (-((s - u) / sigma)) := by
    field_simp [htf.ne']
  rw [hdiv, Real.log_exp]
  field_simp [hsigma.ne']
  ring

/-- Right inverse in the exponential (`ξ = 0`) fallback regime. -/
theorem evt_tail_prob_inv_right_exp {u sigma tailFrac p : ℝ}
    (hsigma : 0 < sigma) (htf : 0 < tailFrac) (hp : 0 < p) :
    evtTailProbExp u sigma tailFrac (evtInvProbExp u sigma tailFrac p) = p := by
  unfold evtTailProbExp evtInvProbExp
  have hratio_pos : 0 < p / tailFrac := div_pos hp htf
  have hsimp : -((u - sigma * Real.log (p / tailFrac) - u) / sigma) = Real.log (p / tailFrac) := by
    field_simp [hsigma.ne']
    ring
  rw [hsimp, Real.exp_log hratio_pos]
  field_simp [htf.ne']

/-- Higher anomaly score `s₁ ≤ s₂` implies smaller calibrated tail p-value (`evtTailProbPos` is antitone). -/
theorem evt_tail_prob_antitone_pos {u xi sigma tailFrac s₁ s₂ : ℝ}
    (hxi : 0 < xi) (hsigma : 0 < sigma) (htf : 0 ≤ tailFrac)
    (hs₁ : u ≤ s₁) (hle : s₁ ≤ s₂) :
    evtTailProbPos u xi sigma tailFrac s₂ ≤ evtTailProbPos u xi sigma tailFrac s₁ := by
  unfold evtTailProbPos
  have ha_pos : 0 < 1 + xi * (s₁ - u) / sigma := by
    have hnn : 0 ≤ xi * (s₁ - u) / sigma :=
      div_nonneg (mul_nonneg hxi.le (sub_nonneg.mpr hs₁)) hsigma.le
    linarith
  have hab : 1 + xi * (s₁ - u) / sigma ≤ 1 + xi * (s₂ - u) / sigma := by
    have hsub : s₁ - u ≤ s₂ - u := by linarith
    have hmul : xi * (s₁ - u) ≤ xi * (s₂ - u) := mul_le_mul_of_nonneg_left hsub hxi.le
    have hdiv : xi * (s₁ - u) / sigma ≤ xi * (s₂ - u) / sigma :=
      div_le_div_of_nonneg_right hmul hsigma.le
    linarith
  have hb_pos : 0 < 1 + xi * (s₂ - u) / sigma := lt_of_lt_of_le ha_pos hab
  have hrpow :
      (1 + xi * (s₂ - u) / sigma) ^ (-(1 / xi)) ≤
        (1 + xi * (s₁ - u) / sigma) ^ (-(1 / xi)) := by
    rw [Real.rpow_neg hb_pos.le, Real.rpow_neg ha_pos.le]
    have hpos_pow : 0 < (1 + xi * (s₁ - u) / sigma) ^ (1 / xi) :=
      Real.rpow_pos_of_pos ha_pos (1 / xi)
    have hmono :
        (1 + xi * (s₁ - u) / sigma) ^ (1 / xi) ≤
          (1 + xi * (s₂ - u) / sigma) ^ (1 / xi) :=
      Real.rpow_le_rpow ha_pos.le hab (div_nonneg zero_le_one hxi.le)
    exact (inv_le_inv₀ (lt_of_lt_of_le hpos_pow hmono) hpos_pow).mpr hmono
  exact mul_le_mul_of_nonneg_left hrpow htf

/-- Linear quantile interpolation matching `quantile_sorted` (`rust/src/tail_analytics.rs:85`):
    always lies in `[vLo, vHi]` and preserves exact ties (`vLo = vHi`). -/
theorem evt_quantile_interp_bounds {vLo vHi frac : ℝ}
    (hv : vLo ≤ vHi) (hf0 : 0 ≤ frac) (hf1 : frac ≤ 1) :
    vLo ≤ vLo + frac * (vHi - vLo) ∧
      vLo + frac * (vHi - vLo) ≤ vHi ∧
      (vLo = vHi → vLo + frac * (vHi - vLo) = vLo) := by
  have hdiff : 0 ≤ vHi - vLo := sub_nonneg.mpr hv
  refine ⟨by nlinarith, by nlinarith, fun heq => by rw [heq]; ring⟩

/-! ## Section 2: Smith (1985) Boundary-Pole Guard & Grimshaw Profile Likelihood (`INV-004`) -/

/-- **Smith (1985) Boundary-Pole Safety (`rust/src/tail_analytics.rs:146-147`):**
    constraining `θ ≥ -0.95 / y_max` guarantees `1 + θ y ≥ 0.05 > 0` for every exceedance
    `0 < y ≤ y_max`, strictly separating the Grimshaw profile-likelihood search from the
    unbounded boundary pole at `θ = -1 / y_max`. -/
theorem smith_boundary_pole_guard {y yMax theta : ℝ}
    (hy_pos : 0 < y) (hy_le : y ≤ yMax) (hth : -(95 / 100 : ℝ) / yMax ≤ theta) :
    (5 / 100 : ℝ) ≤ 1 + theta * y := by
  have hyMax_pos : 0 < yMax := lt_of_lt_of_le hy_pos hy_le
  have h1 : (-(95 / 100 : ℝ) / yMax) * y ≤ theta * y :=
    mul_le_mul_of_nonneg_right hth hy_pos.le
  have h2 : -(95 / 100 : ℝ) ≤ (-(95 / 100 : ℝ) / yMax) * y := by
    have hy_ratio : y / yMax ≤ 1 := (div_le_one hyMax_pos).mpr hy_le
    have hrew : (-(95 / 100 : ℝ) / yMax) * y = -(95 / 100 : ℝ) * (y / yMax) := by ring
    rw [hrew]
    nlinarith
  linarith

/-- **Grimshaw Profile-Likelihood Scale Positivity (`rust/src/tail_analytics.rs:131-132`):**
    for any non-zero `θ ≠ 0` such that `1 + θ y_i > 0` for all `n ≥ 1` positive exceedances `y_i > 0`,
    `ξ_hat = (1/n) ∑ log(1 + θ y_i)` shares the exact strict sign of `θ`, so `σ_hat = ξ_hat / θ > 0`. -/
theorem grimshaw_sigma_hat_pos {n : ℕ} (hn : 0 < n) (y : Fin n → ℝ) (theta : ℝ)
    (hy : ∀ i : Fin n, 0 < y i) (hth : theta ≠ 0)
    (harg : ∀ i : Fin n, 0 < 1 + theta * y i) :
    0 < ((∑ i : Fin n, Real.log (1 + theta * y i)) / (n : ℝ)) / theta := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hne_univ : (Finset.univ : Finset (Fin n)).Nonempty :=
    ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  rcases lt_or_gt_of_ne hth with hneg | hpos
  · have hsum_neg : ∑ i : Fin n, Real.log (1 + theta * y i) < 0 := by
      have hterm : ∀ i ∈ (Finset.univ : Finset (Fin n)), Real.log (1 + theta * y i) < 0 := by
        intro i _
        have hlt1 : 1 + theta * y i < 1 := by nlinarith [hy i]
        exact Real.log_neg (harg i) hlt1
      exact Finset.sum_neg hterm hne_univ
    have hxi_neg : (∑ i : Fin n, Real.log (1 + theta * y i)) / (n : ℝ) < 0 :=
      div_neg_of_neg_of_pos hsum_neg hn_pos
    exact div_pos_of_neg_of_neg hxi_neg hneg
  · have hsum_pos : 0 < ∑ i : Fin n, Real.log (1 + theta * y i) := by
      have hterm : ∀ i ∈ (Finset.univ : Finset (Fin n)), 0 < Real.log (1 + theta * y i) := by
        intro i _
        have hgt1 : 1 < 1 + theta * y i := by nlinarith [hy i]
        exact Real.log_pos hgt1
      exact Finset.sum_pos hterm hne_univ
    have hxi_pos : 0 < (∑ i : Fin n, Real.log (1 + theta * y i)) / (n : ℝ) :=
      div_pos hsum_pos hn_pos
    exact div_pos hxi_pos hpos

/-! ## Section 3: Burst-SPOT State Machine, Winsorization & Zero-Lookahead Causality (Zero Axioms) -/

/-- Exact configuration subset governing Burst-SPOT exclusion & regime adaptation
    (`rust/src/tail_analytics.rs:1216-1245`). -/
structure BurstSpotPolicy where
  excludeAnomalies : Bool
  minConsecutiveToExclude : Nat
  maxConsecutiveExclusions : Option Nat
  windowSize : Nat

/-- Exact counter state inside `rolling_evt_calibrate_rs`. -/
structure BurstSpotCounters where
  consecutiveAnomalies : Nat
  consecutiveExclusions : Nat
  adaptationRemaining : Nat

/-- Output of a single Burst-SPOT admission/exclusion gate decision. -/
structure BurstSpotStepResult where
  skipPush : Bool
  inAdaptation : Bool
  nextCounters : BurstSpotCounters

/-- Exact pure transition mirroring `rust/src/tail_analytics.rs:1216-1245`. -/
def burstSpotGate (cfg : BurstSpotPolicy) (st : BurstSpotCounters) (isAnomaly : Bool) :
    BurstSpotStepResult :=
  match cfg.excludeAnomalies with
  | false =>
      { skipPush := false, inAdaptation := false, nextCounters := st }
  | true =>
      match st.adaptationRemaining with
      | r + 1 =>
          { skipPush := false,
            inAdaptation := true,
            nextCounters := { consecutiveAnomalies := 0,
                              consecutiveExclusions := 0,
                              adaptationRemaining := r } }
      | 0 =>
          match isAnomaly with
          | false =>
              { skipPush := false,
                inAdaptation := false,
                nextCounters := { consecutiveAnomalies := 0,
                                  consecutiveExclusions := 0,
                                  adaptationRemaining := 0 } }
          | true =>
              let ca := st.consecutiveAnomalies + 1
              match Nat.ble cfg.minConsecutiveToExclude ca with
              | false =>
                  { skipPush := false,
                    inAdaptation := false,
                    nextCounters := { consecutiveAnomalies := ca,
                                      consecutiveExclusions := st.consecutiveExclusions,
                                      adaptationRemaining := 0 } }
              | true =>
                  let underCap : Bool :=
                    match cfg.maxConsecutiveExclusions with
                    | none => true
                    | some cap => Nat.blt st.consecutiveExclusions cap
                  match underCap with
                  | true =>
                      { skipPush := true,
                        inAdaptation := false,
                        nextCounters := { consecutiveAnomalies := ca,
                                          consecutiveExclusions := st.consecutiveExclusions + 1,
                                          adaptationRemaining := 0 } }
                  | false =>
                      { skipPush := false,
                        inAdaptation := true,
                        nextCounters := { consecutiveAnomalies := 0,
                                          consecutiveExclusions := 0,
                                          adaptationRemaining := cfg.windowSize } }

/-- **Zero-axiom default ratchet elimination (`Y-010`, `TD-012`, `HYP-012`):**
    when `excludeAnomalies = false`, every finite score enters the rolling window
    (`skipPush = false`), eliminating the finite-window right-tail censoring ratchet. -/
theorem rolling_evt_default_never_excludes (cfg : BurstSpotPolicy) (st : BurstSpotCounters)
    (isAnomaly : Bool) (hdef : cfg.excludeAnomalies = false) :
    (burstSpotGate cfg st isAnomaly).skipPush = false := by
  unfold burstSpotGate
  rw [hdef]

/-- **Zero-axiom isolated-spike admission (`HYP-012`):**
    under Burst-SPOT (`minConsecutiveToExclude = m + 2 ≥ 2`), an isolated single-step spike
    starting from `consecutiveAnomalies = 0` and `adaptationRemaining = 0` is NEVER excluded
    from the rolling window (`skipPush = false`) and advances `consecutiveAnomalies` to `1`. -/
theorem burst_spot_single_spike_admitted (cfg : BurstSpotPolicy) (st : BurstSpotCounters) (m : Nat)
    (hexcl : cfg.excludeAnomalies = true)
    (hmin : cfg.minConsecutiveToExclude = m + 2)
    (hadapt : st.adaptationRemaining = 0)
    (hca : st.consecutiveAnomalies = 0) :
    (burstSpotGate cfg st true).skipPush = false ∧
      (burstSpotGate cfg st true).nextCounters.consecutiveAnomalies = 1 := by
  unfold burstSpotGate
  rw [hexcl, hadapt, hca, hmin]
  exact ⟨rfl, rfl⟩

private theorem nat_ble_succ_false_of_le : ∀ (a b : Nat), b ≤ a → Nat.ble (a + 1) b = false
  | _, 0, _ => rfl
  | 0, _ + 1, h => nomatch h
  | a + 1, b + 1, h => nat_ble_succ_false_of_le a b (Nat.le_of_succ_le_succ h)

private theorem nat_blt_false_of_le {a b : Nat} (h : b ≤ a) : Nat.blt a b = false :=
  nat_ble_succ_false_of_le a b h

/-- **Zero-axiom permanent-shift recovery:**
    once `consecutiveExclusions ≥ cap` under `maxConsecutiveExclusions = some cap`, the next
    burst-eligible anomaly triggers adaptation mode (`skipPush = false`, `inAdaptation = true`,
    `adaptationRemaining = windowSize`) and resets exclusion counters to `0`. -/
theorem burst_spot_cap_triggers_adaptation (cfg : BurstSpotPolicy) (st : BurstSpotCounters)
    (cap : Nat)
    (hexcl : cfg.excludeAnomalies = true)
    (hadapt : st.adaptationRemaining = 0)
    (hmin : Nat.ble cfg.minConsecutiveToExclude (st.consecutiveAnomalies + 1) = true)
    (hcap_cfg : cfg.maxConsecutiveExclusions = some cap)
    (hcap_reached : cap ≤ st.consecutiveExclusions) :
    (burstSpotGate cfg st true).skipPush = false ∧
      (burstSpotGate cfg st true).inAdaptation = true ∧
      (burstSpotGate cfg st true).nextCounters.adaptationRemaining = cfg.windowSize ∧
      (burstSpotGate cfg st true).nextCounters.consecutiveExclusions = 0 := by
  unfold burstSpotGate
  rw [hexcl, hadapt]
  dsimp only
  rw [hmin, hcap_cfg]
  dsimp only
  rw [nat_blt_false_of_le hcap_reached]
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- Constructive Burst-SPOT Winsorization gate (`rust/src/tail_analytics.rs:1248-1256`):
    applies `capFn s capVal` strictly when NOT in adaptation mode (`inAdaptation = false`) AND
    the tail trigger fired (`winsorizeTriggered = true`); otherwise passes `s` through uncapped. -/
def winsorizeAdmitted {α : Type*} (inAdaptation winsorizeTriggered : Bool)
    (capFn : α → α → α) (s capVal : α) : α :=
  match inAdaptation with
  | true => s
  | false =>
      match winsorizeTriggered with
      | true => capFn s capVal
      | false => s

/-- **Zero-axiom regime-adaptation Winsorization bypass (`rust/src/tail_analytics.rs:1248`):**
    while `inAdaptation = true`, admitted scores are NEVER Winsorized (`= s`), allowing the
    rolling window to absorb a permanent level shift without artificially suppressing the new mean. -/
theorem rolling_evt_winsorize_bypassed_in_adaptation {α : Type*}
    (winsorizeTriggered : Bool) (capFn : α → α → α) (s capVal : α) :
    winsorizeAdmitted true winsorizeTriggered capFn s capVal = s :=
  rfl

/-- Real-valued GPD-quantile Winsorization rule mirroring `rust/src/tail_analytics.rs:1248-1256`. -/
noncomputable def winsorizeAdmittedReal (inAdaptation : Bool) (winsorizeAlpha : Option ℝ)
    (pVal s capVal : ℝ) : ℝ :=
  match inAdaptation, winsorizeAlpha with
  | false, some w => if pVal ≤ w then min s capVal else s
  | _, _ => s

/-- Conditional GPD-quantile Winsorization contract (`rust/src/tail_analytics.rs:1248-1256`):
    outside adaptation mode (`inAdaptation = false`) with `winsorizeAlpha = some w`:
    1. When `pVal ≤ w`, the admitted score is bounded above by both `s` and `capVal`.
    2. When `w < pVal`, the admitted score is left completely unaltered (`= s`). -/
theorem rolling_evt_winsorize_le_cap (w pVal s capVal : ℝ) :
    (pVal ≤ w →
      winsorizeAdmittedReal false (some w) pVal s capVal ≤ s ∧
        winsorizeAdmittedReal false (some w) pVal s capVal ≤ capVal) ∧
    (w < pVal →
      winsorizeAdmittedReal false (some w) pVal s capVal = s) := by
  constructor
  · intro hle
    unfold winsorizeAdmittedReal
    simp only [hle, ↓reduceIte]
    exact ⟨min_le_left s capVal, min_le_right s capVal⟩
  · intro hgt
    have hnle : ¬ (pVal ≤ w) := not_le.mpr hgt
    unfold winsorizeAdmittedReal
    simp only [hnle, ↓reduceIte]

/-- Causal rolling EVT state before scoring step `t` (depends strictly on `0 .. t - 1`). -/
def rollingEvtStateBefore {State Input : Type*}
    (s0 : State) (advance : State → Input → State) (stream : Nat → Input) : Nat → State
  | 0 => s0
  | k + 1 => advance (rollingEvtStateBefore s0 advance stream k) (stream k)

/-- Causal rolling EVT score at step `t`: evaluates `scoreFn` on pre-step state and `stream t`. -/
def rollingEvtOutputAt {State Input Output : Type*}
    (s0 : State) (advance : State → Input → State) (scoreFn : State → Input → Output)
    (stream : Nat → Input) (t : Nat) : Output :=
  scoreFn (rollingEvtStateBefore s0 advance stream t) (stream t)

private theorem rolling_evt_state_prefix_eq {State Input : Type*}
    (s0 : State) (advance : State → Input → State)
    (xs ys : Nat → Input) (t : Nat)
    (hagree : ∀ k, k < t → xs k = ys k) :
    ∀ i, i ≤ t →
      rollingEvtStateBefore s0 advance xs i = rollingEvtStateBefore s0 advance ys i := by
  intro i
  induction i with
  | zero =>
      intro _
      rfl
  | succ k ih =>
      intro hi
      have hk_lt : k < t := Nat.lt_of_lt_of_le (Nat.lt_succ_self k) hi
      have hst := ih (Nat.le_of_lt hk_lt)
      have hx := hagree k hk_lt
      unfold rollingEvtStateBefore
      rw [hst, hx]

/-- **Zero-axiom strict zero-lookahead causality (`INV-007`):**
    rolling EVT output at every index `i ≤ t` depends strictly on warmup state `s0` and
    `stream[0 .. t]`, completely invariant to arbitrary future perturbations at indices `> t`. -/
theorem rolling_evt_prefix_zero_lookahead {State Input Output : Type*}
    (s0 : State) (advance : State → Input → State) (scoreFn : State → Input → Output)
    (xs ys : Nat → Input) (t : Nat)
    (hagree : ∀ k, k ≤ t → xs k = ys k) :
    ∀ i, i ≤ t →
      rollingEvtOutputAt s0 advance scoreFn xs i =
        rollingEvtOutputAt s0 advance scoreFn ys i := by
  intro i hi
  unfold rollingEvtOutputAt
  have hst := rolling_evt_state_prefix_eq s0 advance xs ys t
    (fun k hk => hagree k (Nat.le_of_lt hk)) i hi
  have hx := hagree i hi
  rw [hst, hx]

/-- Bundled **zero-axiom** constructive certification of Burst-SPOT and rolling EVT causality. -/
theorem rolling_evt_laws_zero_axiom :
    (∀ (cfg : BurstSpotPolicy) (st : BurstSpotCounters) (isAnomaly : Bool),
      cfg.excludeAnomalies = false → (burstSpotGate cfg st isAnomaly).skipPush = false) ∧
    (∀ (cfg : BurstSpotPolicy) (st : BurstSpotCounters) (m : Nat),
      cfg.excludeAnomalies = true →
      cfg.minConsecutiveToExclude = m + 2 →
      st.adaptationRemaining = 0 →
      st.consecutiveAnomalies = 0 →
        (burstSpotGate cfg st true).skipPush = false ∧
          (burstSpotGate cfg st true).nextCounters.consecutiveAnomalies = 1) ∧
    (∀ (cfg : BurstSpotPolicy) (st : BurstSpotCounters) (cap : Nat),
      cfg.excludeAnomalies = true →
      st.adaptationRemaining = 0 →
      Nat.ble cfg.minConsecutiveToExclude (st.consecutiveAnomalies + 1) = true →
      cfg.maxConsecutiveExclusions = some cap →
      cap ≤ st.consecutiveExclusions →
        (burstSpotGate cfg st true).skipPush = false ∧
          (burstSpotGate cfg st true).inAdaptation = true ∧
          (burstSpotGate cfg st true).nextCounters.adaptationRemaining = cfg.windowSize ∧
          (burstSpotGate cfg st true).nextCounters.consecutiveExclusions = 0) ∧
    (∀ {State Input Output : Type*}
        (s0 : State) (advance : State → Input → State) (scoreFn : State → Input → Output)
        (xs ys : Nat → Input) (t : Nat),
      (∀ k, k ≤ t → xs k = ys k) →
        ∀ i, i ≤ t →
          rollingEvtOutputAt s0 advance scoreFn xs i =
            rollingEvtOutputAt s0 advance scoreFn ys i) :=
  ⟨fun cfg st a h => rolling_evt_default_never_excludes cfg st a h,
   fun cfg st m h1 h2 h3 h4 => burst_spot_single_spike_admitted cfg st m h1 h2 h3 h4,
   fun cfg st cap h1 h2 h3 h4 h5 => burst_spot_cap_triggers_adaptation cfg st cap h1 h2 h3 h4 h5,
   fun s0 adv sc xs ys t h i hi => rolling_evt_prefix_zero_lookahead s0 adv sc xs ys t h i hi⟩

end TailFlow
