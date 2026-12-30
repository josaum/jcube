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

/-!
# End-to-End Formal Composition of JCube (`TailFlow.EndToEnd`)

Machine-checked Lean 4 (`v4.36.0`, zero `sorry`, zero `admit`, standard axioms only, with
strictly **zero-axiom** constructive end-to-end pipeline theorems) composing all 12 core
`TailFlow` verification modules into unified pipeline contracts:

1. **`end_to_end_causal_stream_zero_lookahead` (Zero Axioms):**
   Sequentially composes:
   - Stage 1 (`GraphDiscovery.truncateEdges`): filters raw temporal edges under `policy`
     (blocking mutable headers and post-cutoff subject/object/scope 2-hop sibling edges),
   - Stage 2 (`TemporalMemory.causalStateBefore`): folds Stage 1's truncated graph stream into
     memory state `mem(k)` prior to step `k`,
   - Stage 3 (`RollingEVT.rollingEvtOutputAt`): consumes Stage 1 + Stage 2 `(cleanEdges(k), mem(k))`
     to emit the causal streaming EVT score `evtOut(k)`,
   - Stage 4 (`MeasureAlgebra.causalPrefixForecast`): constructs the causal table prefix
     `[buildRow (cleanEdges k) (mem k) (evtOut k) | k = 0 .. t]` from Stages 1–3 and computes
     the causal forecast at every step `i ≤ t`.
   Proves that at **every** index `i ≤ t`, ALL 4 sequentially composed pipeline stages are
   identically invariant to future perturbations at indices `> t` AND rejected post-cutoff /
   excluded-predicate edges injected anywhere in the input batches — with **zero axioms**.
2. **`jcube_end_to_end_constructive_contract_zero_axiom` (Zero Axioms):**
   Simultaneously certifies all 7 constructive zero-axiom JCube layers (`GraphDiscovery`,
   `JsonLd`, `Alignment`, `MeasureAlgebra`, `TemporalMemory`, `RollingEVT`, `LatentDistillation`)
   by composing their full module-level zero-axiom bundles — with **zero axioms**.
3. **`jcube_end_to_end_probabilistic_contract` (Standard Axioms Only):**
   Simultaneously certifies all quantitative guarantees across `MarginalPIT` (two-sided bijection),
   `RollingEVT` (two-sided GPD bijection + Smith boundary-pole guard + Grimshaw scale positivity),
   `TemporalMemory` (`FastWeightTemporalMemory` BIBO stability), `LatentDistillation` (margin
   trust-region NLL bound), `Platonic` (single-rotation alignment `Q = Q_B Q_Aᵀ`),
   `MeasureAlgebra` (chain-rule log-det Jacobian), and `Alignment` (exact factorization iff zero
   collisions + centered unit-norm `RelationEncoder` basis).
-/

open Matrix
open scoped BigOperators

namespace TailFlow

/-! ## Section 1: Sequential 4-Stage End-to-End Causal Pipeline (Zero Axioms) -/

/-- Build the causal list `[f 0, f 1, ..., f (n - 1)]` structurally with zero axioms. -/
def causalPrefixList {α : Type*} (f : Nat → α) : Nat → List α
  | 0 => []
  | k + 1 => causalPrefixList f k ++ [f k]

private theorem causalPrefixList_eq_of_lt {α : Type*} (f₁ f₂ : Nat → α) :
    ∀ (n : Nat), (∀ k, k < n → f₁ k = f₂ k) →
      causalPrefixList f₁ n = causalPrefixList f₂ n
  | 0, _ => rfl
  | m + 1, h => by
      have hprev := causalPrefixList_eq_of_lt f₁ f₂ m (fun k hk => h k (Nat.lt_succ_of_lt hk))
      have hlast := h m (Nat.lt_succ_self m)
      unfold causalPrefixList
      rw [hprev, hlast]

private theorem causalPrefixList_take_eq {α : Type*} (f₁ f₂ : Nat → α) (t i : Nat)
    (hagree : ∀ k, k ≤ t → f₁ k = f₂ k) :
    (causalPrefixList f₁ (t + 1)).take (i + 1) = (causalPrefixList f₂ (t + 1)).take (i + 1) := by
  have hfull : causalPrefixList f₁ (t + 1) = causalPrefixList f₂ (t + 1) :=
    causalPrefixList_eq_of_lt f₁ f₂ (t + 1) (fun k hk => hagree k (Nat.le_of_lt_succ hk))
  rw [hfull]

/-- Output of the 4-stage sequentially composed causal JCube pipeline at step `i ≤ t`:
    1. **Stage 1 (`GraphDiscovery`):** `cleanEdges(i) = truncateEdges policy (rawEdges i)`.
    2. **Stage 2 (`TemporalMemory`):** `mem(i) = causalStateBefore m0 memStep cleanEdges dts i`.
    3. **Stage 3 (`RollingEVT`):** `evt(i) = rollingEvtOutputAt e0 evtAdvance evtScoreFn (fun k => (cleanEdges k, mem k)) i`.
    4. **Stage 4 (`MeasureAlgebra`):** `forecast(i) = listAt? (causalPrefixForecast forecastFn rows) i`
       where `rows = [buildRow (cleanEdges k) (mem k) (evt k) | k = 0 .. t]`. -/
structure EndToEndCausalOutput (MemState EvtOut ForecastOut : Type*) where
  memoryBefore : MemState
  evtScore : EvtOut
  forecastAt : Option ForecastOut

/-- Execute the 4-stage sequentially composed causal pipeline at step `i` within horizon `t`. -/
def runEndToEndCausalPipeline
    {Node Pred Time MemState EvtState EvtOut Row ForecastOut : Type*}
    (policy : CausalCutoffPolicy Node Pred Time)
    (m0 : MemState)
    (memStep : MemState → List (TemporalEdge Node Pred Time) → Time → MemState)
    (e0 : EvtState)
    (evtAdvance : EvtState → (List (TemporalEdge Node Pred Time) × MemState) → EvtState)
    (evtScoreFn : EvtState → (List (TemporalEdge Node Pred Time) × MemState) → EvtOut)
    (buildRow : List (TemporalEdge Node Pred Time) → MemState → EvtOut → Row)
    (forecastFn : List Row → ForecastOut)
    (rawEdges : Nat → List (TemporalEdge Node Pred Time))
    (dts : Nat → Time)
    (t i : Nat) : EndToEndCausalOutput MemState EvtOut ForecastOut :=
  let cleanEdges : Nat → List (TemporalEdge Node Pred Time) :=
    fun k => truncateEdges policy (rawEdges k)
  let mem : Nat → MemState :=
    fun k => causalStateBefore m0 memStep cleanEdges dts k
  let stage2Out : Nat → (List (TemporalEdge Node Pred Time) × MemState) :=
    fun k => (cleanEdges k, mem k)
  let evtOut : Nat → EvtOut :=
    fun k => rollingEvtOutputAt e0 evtAdvance evtScoreFn stage2Out k
  let rows : List Row :=
    causalPrefixList (fun k => buildRow (cleanEdges k) (mem k) (evtOut k)) (t + 1)
  { memoryBefore := mem i,
    evtScore := evtOut i,
    forecastAt := listAt? (causalPrefixForecast forecastFn rows) i }

/-- **Zero-axiom End-to-End 4-Stage Sequential Causal Pipeline Theorem (`INV-007`):**
    If two raw graph/time streams agree on `dts k` for `k < t` and have equal truncated batches
    `truncateEdges policy (rawEdges₁ k) = truncateEdges policy (rawEdges₂ k)` for all `k ≤ t`
    (e.g. differing arbitrarily at steps `> t` or by injected post-cutoff / excluded-predicate
    edges anywhere in `rawEdges k`), then at **every** index `i ≤ t`, ALL 4 sequentially coupled
    stages (`GraphDiscovery → TemporalMemory → RollingEVT → MeasureAlgebra`) produce identically
    equal outputs — proved constructively with **zero axioms**. -/
theorem end_to_end_causal_stream_zero_lookahead
    {Node Pred Time MemState EvtState EvtOut Row ForecastOut : Type*}
    (policy : CausalCutoffPolicy Node Pred Time)
    (m0 : MemState)
    (memStep : MemState → List (TemporalEdge Node Pred Time) → Time → MemState)
    (e0 : EvtState)
    (evtAdvance : EvtState → (List (TemporalEdge Node Pred Time) × MemState) → EvtState)
    (evtScoreFn : EvtState → (List (TemporalEdge Node Pred Time) × MemState) → EvtOut)
    (buildRow : List (TemporalEdge Node Pred Time) → MemState → EvtOut → Row)
    (forecastFn : List Row → ForecastOut)
    (rawEdges₁ rawEdges₂ : Nat → List (TemporalEdge Node Pred Time))
    (dts₁ dts₂ : Nat → Time)
    (t : Nat)
    (hClean : ∀ k, k ≤ t → truncateEdges policy (rawEdges₁ k) = truncateEdges policy (rawEdges₂ k))
    (hDts : ∀ k, k < t → dts₁ k = dts₂ k) :
    ∀ i, i ≤ t →
      runEndToEndCausalPipeline policy m0 memStep e0 evtAdvance evtScoreFn buildRow forecastFn
          rawEdges₁ dts₁ t i =
        runEndToEndCausalPipeline policy m0 memStep e0 evtAdvance evtScoreFn buildRow forecastFn
          rawEdges₂ dts₂ t i := by
  intro i hi
  unfold runEndToEndCausalPipeline
  have hMemAll :
      ∀ k, k ≤ t →
        causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₁ j)) dts₁ k =
          causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₂ j)) dts₂ k :=
    fun k hk =>
      causal_state_zero_lookahead m0 memStep
        (fun j => truncateEdges policy (rawEdges₁ j))
        (fun j => truncateEdges policy (rawEdges₂ j))
        dts₁ dts₂ t
        (fun j hj => ⟨hClean j (Nat.le_of_lt hj), hDts j hj⟩)
        k hk
  have hStage2All :
      ∀ k, k ≤ t →
        (truncateEdges policy (rawEdges₁ k),
          causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₁ j)) dts₁ k) =
        (truncateEdges policy (rawEdges₂ k),
          causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₂ j)) dts₂ k) := by
    intro k hk
    rw [hClean k hk, hMemAll k hk]
  have hEvtAll :
      ∀ k, k ≤ t →
        rollingEvtOutputAt e0 evtAdvance evtScoreFn
            (fun j => (truncateEdges policy (rawEdges₁ j),
              causalStateBefore m0 memStep (fun r => truncateEdges policy (rawEdges₁ r)) dts₁ j)) k =
          rollingEvtOutputAt e0 evtAdvance evtScoreFn
            (fun j => (truncateEdges policy (rawEdges₂ j),
              causalStateBefore m0 memStep (fun r => truncateEdges policy (rawEdges₂ r)) dts₂ j)) k :=
    fun k hk =>
      rolling_evt_prefix_zero_lookahead e0 evtAdvance evtScoreFn _ _ t hStage2All k hk
  have hRowAll :
      ∀ k, k ≤ t →
        buildRow (truncateEdges policy (rawEdges₁ k))
            (causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₁ j)) dts₁ k)
            (rollingEvtOutputAt e0 evtAdvance evtScoreFn
              (fun j => (truncateEdges policy (rawEdges₁ j),
                causalStateBefore m0 memStep (fun r => truncateEdges policy (rawEdges₁ r)) dts₁ j)) k) =
          buildRow (truncateEdges policy (rawEdges₂ k))
            (causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₂ j)) dts₂ k)
            (rollingEvtOutputAt e0 evtAdvance evtScoreFn
              (fun j => (truncateEdges policy (rawEdges₂ j),
                causalStateBefore m0 memStep (fun r => truncateEdges policy (rawEdges₂ r)) dts₂ j)) k) := by
    intro k hk
    rw [hClean k hk, hMemAll k hk, hEvtAll k hk]
  have hRowsTake :=
    causalPrefixList_take_eq
      (fun k => buildRow (truncateEdges policy (rawEdges₁ k))
        (causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₁ j)) dts₁ k)
        (rollingEvtOutputAt e0 evtAdvance evtScoreFn
          (fun j => (truncateEdges policy (rawEdges₁ j),
            causalStateBefore m0 memStep (fun r => truncateEdges policy (rawEdges₁ r)) dts₁ j)) k))
      (fun k => buildRow (truncateEdges policy (rawEdges₂ k))
        (causalStateBefore m0 memStep (fun j => truncateEdges policy (rawEdges₂ j)) dts₂ k)
        (rollingEvtOutputAt e0 evtAdvance evtScoreFn
          (fun j => (truncateEdges policy (rawEdges₂ j),
            causalStateBefore m0 memStep (fun r => truncateEdges policy (rawEdges₂ r)) dts₂ j)) k))
      t i hRowAll
  have hFore := causal_prefix_forecast_zero_lookahead forecastFn _ _ i hRowsTake
  dsimp only
  rw [hMemAll i hi, hEvtAll i hi, hFore]

/-- **Zero-axiom Unified Constructive Contract Across All 7 Constructive JCube Layers:**
    Composes the complete module-level zero-axiom bundles across:
    1. `GraphDiscovery` (`graph_discovery_laws_zero_axiom` + `truncate_graph_respects_all_cutoffs`),
    2. `JsonLd` (`jsonld_api_laws_zero_axiom`),
    3. `Alignment` (`alignment_laws_zero_axiom` + `owl_disjoint_conflict_fails_closed`),
    4. `MeasureAlgebra` (`measure_category_laws_zero_axiom` + `causal_prefix_forecast_zero_lookahead`),
    5. `TemporalMemory` (`causal_fold_zero_lookahead`),
    6. `RollingEVT` (`rolling_evt_laws_zero_axiom`),
    7. `LatentDistillation` (`greedy_prefix_preserved`). -/
theorem jcube_end_to_end_constructive_contract_zero_axiom :
    -- 1. GraphDiscovery: level-split, F6 fan-out, excluded predicates, 2-hop sibling cutoffs, idempotence, keyed gather
    ((∀ (cHigh pHigh cLow pLow : Bool),
        ((classifyLevelSplit cHigh pHigh cLow pLow).2 = true →
          (classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.child ∨
            (classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.parent) ∧
        (((classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.child ∨
            (classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.parent) →
          (classifyLevelSplit cHigh pHigh cLow pLow).2 = true)) ∧
      (∀ {K V : Type*} [BEq K] (tbl : List (K × V)) (key : K) (prev val : V),
        assocLookup tbl key = some prev →
          insertUniqueKey tbl key val = Except.error "duplicate parent key: fan-out prevented") ∧
      (∀ {Node Pred Time : Type*} (p : CausalCutoffPolicy Node Pred Time)
          (es : List (TemporalEdge Node Pred Time)) (e : TemporalEdge Node Pred Time),
        e ∈ truncateEdges p es → p.isExcludedPred e.pred = false) ∧
      (∀ {Node Pred Time : Type*} (p : CausalCutoffPolicy Node Pred Time)
          (es : List (TemporalEdge Node Pred Time)),
        truncateEdges p (truncateEdges p es) = truncateEdges p es) ∧
      (∀ {K V : Type*} [BEq K] (tbl₁ tbl₂ : List (K × V)),
        (∀ k : K, assocLookup tbl₁ k = assocLookup tbl₂ k) →
          ∀ ks : List K, gatherByNodeIds tbl₁ ks = gatherByNodeIds tbl₂ ks)) ∧
    (∀ {Node Pred Time : Type*} (p : CausalCutoffPolicy Node Pred Time)
        (es : List (TemporalEdge Node Pred Time)) (e : TemporalEdge Node Pred Time),
      e ∈ truncateEdges p es →
        ∃ t : Time,
          e.time = some t ∧
          satisfiesOptCutoff p.timeAllowed t p.maxGlobalTime = true ∧
          satisfiesOptCutoff p.timeAllowed t (p.cutoffOf e.subj) = true ∧
          satisfiesOptCutoff p.timeAllowed t (p.cutoffOf e.obj) = true ∧
          (∀ sc : Node, e.scope = some sc →
            satisfiesOptCutoff p.timeAllowed t (p.cutoffOf sc) = true)) ∧
    -- 2. JsonLd: @reverse involution, value expansion, @protected reset, flattening, @context fold
    (∀ {Node E α : Type} (emit : Node → List RdfQuad) (a b : List Node) (q : RdfQuad)
        (v : ExpandedValue) (ctx : JsonLdContext),
      hasProtectedTerm ctx.terms = true →
        ∀ (step : α → E → Except String α) (c₁ c₂ : List E) (acc : α),
          reverseQuad (reverseQuad q) = q ∧
          reExpandValue (reExpandValue v) = reExpandValue v ∧
          resetContext ctx false = Except.error "invalid context nullification" ∧
          emitAllQuads emit (a ++ b) = emitAllQuads emit a ++ emitAllQuads emit b ∧
          foldContextEntries step acc (c₁ ++ c₂) =
            (match foldContextEntries step acc c₁ with
             | Except.error err => Except.error err
             | Except.ok mid => foldContextEntries step mid c₂)) ∧
    -- 3. Alignment: witness refutation, partial-support fail-closed, collision priority, owl:disjointWith, query isolation
    ((∀ {O P D : Type*} (S : O → Prop) (proj : O → P) (req : O → D) (w : DecisionWitness O P D),
        ValidCollisionWitness S proj req w →
          ¬ ∃ dec : P → D, ∀ o, S o → dec (proj o) = req o) ∧
      (∀ {O P D : Type*} (witness : Option (DecisionWitness O P D))
          (supportComplete : Bool) (required paired extra : Nat),
        decisionSupportComplete supportComplete required paired extra = false →
          decisionAuditFinding witness supportComplete required paired extra ≠
            DecisionFinding.preservedOnSupport) ∧
      (∀ {O P D : Type*} (w : DecisionWitness O P D)
          (supportComplete : Bool) (required paired extra : Nat),
        decisionAuditFinding (some w) supportComplete required paired extra =
          DecisionFinding.collision w) ∧
      (∀ {C : Type*} (rawDisjoint : C → C → Bool) (a b : C),
        owlDisjointSym rawDisjoint a b = owlDisjointSym rawDisjoint b a) ∧
      (∀ {α : Type*} (n : Nat) (p₁ p₂ : Nat → α),
        (∀ k, k < n → p₁ k = p₂ k) →
          trainProfilePrefix p₁ n = trainProfilePrefix p₂ n)) ∧
    (∀ {C T : Type*} [BEq T] (rawDisjoint : C → C → Bool) (a b : C) (t : T),
      owlDisjointSym rawDisjoint a b = true → (t == t) = true →
        alignmentCheckDisjoint rawDisjoint a b t t = Except.error "owl:disjointWith collision") ∧
    -- 4. MeasureAlgebra: typed Space/Morphism category laws + causal prefix forecasting
    (∀ {α β γ δ : Type*} (s : TypedSpace) (f : InvertibleMorphism α β)
        (g : InvertibleMorphism β γ) (h : TypedMorphism γ δ),
      spaceCompatible s s ∧
        compMorphism (compMorphism f.fwd g.fwd) h = compMorphism f.fwd (compMorphism g.fwd h) ∧
        (∀ x : α, (compInvertible f g).inv.apply ((compInvertible f g).fwd.apply x) = x) ∧
        (∀ z : γ, (compInvertible f g).fwd.apply ((compInvertible f g).inv.apply z) = z)) ∧
    (∀ {α β : Type*} (F : List α → β) (rows₁ rows₂ : List α) (i : Nat),
      rows₁.take (i + 1) = rows₂.take (i + 1) →
        listAt? (causalPrefixForecast F rows₁) i = listAt? (causalPrefixForecast F rows₂) i) ∧
    -- 5. TemporalMemory: zero-lookahead causal fold
    (∀ {σ α τ β : Type*} (s0 : σ) (step : σ → α → τ → σ) (readout : σ → β)
        (xs ys : ℕ → α) (dts dts' : ℕ → τ) (t : ℕ),
      (∀ k < t, xs k = ys k ∧ dts k = dts' k) →
        ∀ i ≤ t, causalReadoutAt s0 step readout xs dts i =
          causalReadoutAt s0 step readout ys dts' i) ∧
    -- 6. RollingEVT: default no-ratchet, Burst-SPOT spike admission, cap adaptation, zero-lookahead prefix
    ((∀ (cfg : BurstSpotPolicy) (st : BurstSpotCounters) (isAnomaly : Bool),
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
              rollingEvtOutputAt s0 advance scoreFn ys i)) ∧
    -- 7. LatentDistillation: inductive greedy decoding prefix preservation
    (∀ {Tok : Type} (step₁ step₂ : List Tok → Tok) (pref : List Tok) (n : ℕ),
      (∀ k < n, step₁ (greedyRollout step₁ pref k) = step₂ (greedyRollout step₁ pref k)) →
        greedyRollout step₁ pref n = greedyRollout step₂ pref n) :=
  ⟨graph_discovery_laws_zero_axiom,
   fun p es e hmem => truncate_graph_respects_all_cutoffs p es e hmem,
   fun emit a b q v ctx hprot step c₁ c₂ acc =>
      jsonld_api_laws_zero_axiom emit a b q v ctx hprot step c₁ c₂ acc,
   alignment_laws_zero_axiom,
   fun raw a b t hdisj hrefl => owl_disjoint_conflict_fails_closed raw a b t hdisj hrefl,
   fun s f g h => measure_category_laws_zero_axiom s f g h,
   fun F r1 r2 i h => causal_prefix_forecast_zero_lookahead F r1 r2 i h,
   fun s0 step readout xs ys dts dts' t hagree i hi =>
      causal_fold_zero_lookahead s0 step readout xs ys dts dts' t hagree i hi,
   rolling_evt_laws_zero_axiom,
   fun step₁ step₂ pref n hagree => greedy_prefix_preserved step₁ step₂ pref n hagree⟩

/-! ## Section 2: Quantitative End-to-End Probabilistic & Geometric Contract (Standard Axioms) -/

/-- **End-to-End Quantitative JCube Contract (Standard Lean Axioms Only):**
    Unifies the core real-analytic, probabilistic, geometric, and algebraic guarantees across
    all 7 quantitative JCube subsystems in one verified theorem:
    - `MarginalPIT` (exact two-sided heavy-tail marginal PIT bijection on `ℝ` ↔ `(0, 1)`)
    - `RollingEVT` (exact two-sided GPD tail-probability ↔ inverse quantile bijection + Smith boundary-pole guard + Grimshaw scale positivity)
    - `TemporalMemory` (continuous-time `FastWeightTemporalMemory` uniform BIBO stability bound)
    - `LatentDistillation` (Theorem 6 margin trust-region NLL perturbation bound)
    - `Platonic` (single orthogonal cross-modal alignment `Q = Q_B Q_Aᵀ` with zero error)
    - `MeasureAlgebra` (chain-rule log-det Jacobian `log |det(B A)| = log |det B| + log |det A|`)
    - `Alignment` (exact `DecisionAudit` factorization iff zero collisions + centered unit `RelationEncoder` basis). -/
theorem jcube_end_to_end_probabilistic_contract :
    -- 1. MarginalPIT: two-sided global bijection
    (∀ (S : MarginalPITSpec),
      (∀ x : ℝ, S.marginalInv (S.marginalCdf x) = x) ∧
      (∀ u : ℝ, 0 < u → u < 1 → S.marginalCdf (S.marginalInv u) = u)) ∧
    -- 2. RollingEVT: two-sided GPD bijection + Smith boundary-pole guard + Grimshaw scale positivity
    (∀ (u xi sigma tailFrac s p : ℝ), 0 < xi → 0 < sigma → 0 < tailFrac → u ≤ s → 0 < p →
      evtInvProbPos u xi sigma tailFrac (evtTailProbPos u xi sigma tailFrac s) = s ∧
      evtTailProbPos u xi sigma tailFrac (evtInvProbPos u xi sigma tailFrac p) = p) ∧
    (∀ (y yMax theta : ℝ), 0 < y → y ≤ yMax → -(95 / 100 : ℝ) / yMax ≤ theta →
      (5 / 100 : ℝ) ≤ 1 + theta * y) ∧
    (∀ {n : ℕ}, 0 < n → ∀ (y : Fin n → ℝ) (theta : ℝ),
      (∀ i, 0 < y i) → theta ≠ 0 → (∀ i, 0 < 1 + theta * y i) →
        0 < ((∑ i : Fin n, Real.log (1 + theta * y i)) / (n : ℝ)) / theta) ∧
    -- 3. TemporalMemory: uniform BIBO stability under irregular time gaps Δt_j ≥ δ > 0
    (∀ {dv dk : ℕ} (lam δ A B : ℝ)
        (alphas : ℕ → ℝ) (vs : ℕ → (Fin dv → ℝ)) (ks : ℕ → (Fin dk → ℝ)) (dts : ℕ → ℝ),
      0 < lam → 0 < δ → (∀ j, δ ≤ dts j) →
      0 ≤ A → (∀ j, |alphas j| ≤ A) →
      0 ≤ B → (∀ j a b, |vs j a * ks j b| ≤ B) →
        ∀ n a b, |(fastWeightState lam alphas vs ks dts n) a b| ≤ A * B / (1 - expDecay lam δ)) ∧
    -- 4. LatentDistillation: Theorem 6 margin trust-region NLL perturbation bound
    (∀ {V : ℕ} (p b : Fin V → ℝ) (y : Fin V) (b_min b_max tau eps : ℝ),
      (∀ j, 0 ≤ p j) → (∑ j : Fin V, p j = 1) →
      (∀ j, b_min ≤ b j) → (∀ j, b j ≤ b_max) →
      b_min ≤ b_max → 0 < tau → 0 < eps →
        let α := trustRegionScale tau (b_max - b_min) eps
        |deltaNLL p (fun j => α * b j) y| ≤ tau) ∧
    -- 5. Platonic: single orthogonal cross-modal alignment Q = Q_B Q_Aᵀ
    (∀ {N k : ℕ} (h_star f_A f_B : Fin N → Fin k → ℝ) (Q_A Q_B : Matrix (Fin k) (Fin k) ℝ),
      Q_Aᵀ * Q_A = 1 → Q_A * Q_Aᵀ = 1 → Q_Bᵀ * Q_B = 1 →
      (∀ z, f_A z = Q_A.mulVec (h_star z)) →
      (∀ z, f_B z = Q_B.mulVec (h_star z)) →
        let Q := Q_B * Q_Aᵀ
        (Qᵀ * Q = 1) ∧ (∀ z, Q.mulVec (f_A z) = f_B z) ∧
          (∀ w : Fin N → ℝ, ∑ z : Fin N, w z * sqNorm (Q.mulVec (f_A z) - f_B z) = 0)) ∧
    -- 6. MeasureAlgebra: chain-rule log-det Jacobian
    (∀ {d : ℕ} (A B : Matrix (Fin d) (Fin d) ℝ),
      A.det ≠ 0 → B.det ≠ 0 →
        Real.log |(B * A).det| = Real.log |B.det| + Real.log |A.det|) ∧
    -- 7. Alignment: exact DecisionAudit factorization iff no collision + centered unit RelationEncoder basis
    (∀ {O P D : Type*} [Nonempty D] (S : O → Prop) (proj : O → P) (req : O → D),
      (∃ dec : P → D, ∀ o, S o → dec (proj o) = req o) ↔
        ∀ o₁ o₂, S o₁ → S o₂ → proj o₁ = proj o₂ → req o₁ = req o₂) ∧
    (∀ {n : ℕ}, 0 < n → ∀ (v : Fin n → ℝ),
      0 < ∑ k : Fin n, (v k - (∑ j : Fin n, v j) / (n : ℝ)) ^ 2 →
        (∑ k : Fin n, relationBasis v k = 0) ∧
          (∑ k : Fin n, (relationBasis v k) ^ 2 = 1)) :=
  ⟨fun S => ⟨fun x => S.marginal_inv_left x, fun _ hu0 hu1 => S.marginal_inv_right hu0 hu1⟩,
   fun _ _ _ _ _ _ hxi hsig htf hs hp =>
      ⟨evt_tail_prob_inv_left_pos hxi hsig htf hs, evt_tail_prob_inv_right_pos hxi hsig htf hp⟩,
   fun _ _ _ hy hle hth => smith_boundary_pole_guard hy hle hth,
   fun hn y th hy hth harg => grimshaw_sigma_hat_pos hn y th hy hth harg,
   fun lam δ A B al vs ks dts hlam hδ hdts hA hal hB hvk =>
      fastWeightState_bibo_bounded lam δ A B al vs ks dts hlam hδ hdts hA hal hB hvk,
   fun p b y bmin bmax tau eps hp hsum hlo hhi hle htau heps =>
      abs_deltaNLL_trust_region_le p b y bmin bmax tau eps hp hsum hlo hhi hle htau heps,
   fun h_star f_A f_B Q_A Q_B hAl hAr hBl hfA hfB =>
      platonic_single_rotation_alignment h_star f_A f_B Q_A Q_B hAl hAr hBl hfA hfB,
   fun A B hA hB => compose_log_abs_det_add A B hA hB,
   fun S proj req => decision_factorizes_iff_no_collision S proj req,
   fun hn v hvar => relation_basis_centered_unit hn v hvar⟩

end TailFlow
