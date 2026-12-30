import Mathlib.Tactic

/-!
# Formal First-Principles Lean 4 Verification of Edge Discovery, Causal Graph Truncation
& Canonical Identity Alignment (`TailFlow.GraphDiscovery`)

Machine-checked Lean 4 (`v4.36.0`, zero `sorry`, zero `admit`, standard axioms only, with
constructive **zero-axiom** fan-out, causal-truncation, and node-ID alignment theorems)
formalizing the mathematical and structural contracts of:
- `rust/src/edges.rs` (`score_edge_rs`, `jcube_level_split_ipc`, `jcube_inherited_walk_ipc`)
- `event_jepa_cube/evaluation.py` (`truncate_graph_at_cutoffs`, `chronological_entity_split`)
- `event_jepa_cube/embedding_artifact.py` & `event_jepa_cube/identity.py` (`INV-005`, `INV-013`)

1. **Section 1 — Edge Scoring, Level-Split Classification & Inherited-Walk Fan-Out Guard:**
   - `edge_ratio_mem_unit_interval`: containment, self-loop, and cycle rates always lie in `[0, 1]`.
   - `level_split_exclusive_and_iff` (**zero axioms**): the 4-way classification
     (`child | parent | both | neither`) in `jcube_level_split_ipc` marks `isLevelSplit = true`
     if and only if `side = child ∨ side = parent`.
   - `level_split_symmetric_swap`: for `lowBound < highBound`, swapping `(childFill, parentFill)`
     swaps `child ↔ parent` and preserves `both`, `neither`, and `isLevelSplit`.
   - `parent_index_duplicate_fails_closed` (**zero axioms**): formalizing the F6 fan-out guard
     (`rust/src/edges.rs:1402-1415`), inserting any duplicate non-blank key via `insertUniqueKey`
     fails closed (`Except.error "duplicate parent key: fan-out prevented"`).
   - `parent_index_insert_lookup` (**zero axioms**): whenever `insertUniqueKey` succeeds, looking
     up the inserted key retrieves `some val` while all distinct keys keep their prior mappings.
   - `inherited_walk_self_loop_flagged` (**zero axioms**): any immediate self-loop (`selfKey = refKey`)
     is flagged as a cycle and never resolved (`resolved = false, isCycle = true`).
2. **Section 2 — Causal Graph Truncation & 2-Hop Sibling Zero-Leakage (`INV-007`, Zero Axioms):**
   - `truncate_graph_blocks_excluded_predicates`: no edge surviving `truncateEdges` carries an
     excluded mutable post-discharge predicate (`POST_ADMISSION_LEAK_PREDICATES`).
   - `truncate_graph_respects_all_cutoffs`: every surviving edge satisfies its `subject`, `object`,
     `scope` (blocking 2-hop sibling child-row leaks `device -> patient`), and `maxGlobalTime` cutoffs.
   - `truncate_graph_idempotent`: `truncateEdges policy (truncateEdges policy es) = truncateEdges policy es`.
   - `truncate_graph_future_edge_invariance`: inserting any post-cutoff or excluded-predicate edge
     at **any** position (`es₁ ++ e :: es₂`) leaves the truncated graph identically unchanged.
   - `chronological_split_strictly_ordered`: whenever a sorted entity list is split at a strict
     timestamp boundary `t(k - 1) < t(k)`, every training entity strictly precedes every test entity.
3. **Section 3 — Exact `node_id` Embedding Alignment & Fail-Closed Gather (`INV-005`, `INV-013`, Zero Axioms):**
   - `node_id_gather_missing_fails_closed`: requesting any unindexed `node_id` returns `Except.error`.
   - `node_id_gather_permutation_invariant`: any two keyed embedding tables with identical key lookups
     (e.g. arbitrary row permutations of a unique-key Arrow embedding artifact built via `insertUniqueKey`)
     yield the exact same gathered vector sequence.
   - `graph_discovery_laws_zero_axiom`: bundled **zero-axiom** constructive certification theorem.
-/

namespace TailFlow

/-! ## Section 1: Edge Scoring Ratios, Level Split & Inherited-Walk Fan-Out Guard -/

/-- Exact ratio computation used for `value_containment`, `row_containment`, `self_loop_rate`,
    and `cycle_rate` in `rust/src/edges.rs:641-727`. -/
noncomputable def edgeRatio (matched total : ℕ) : ℝ :=
  if total = 0 then 0 else (matched : ℝ) / (total : ℝ)

/-- Every edge-scoring ratio with `matched ≤ total` lies in `[0, 1]`. -/
theorem edge_ratio_mem_unit_interval {matched total : ℕ} (hle : matched ≤ total) :
    0 ≤ edgeRatio matched total ∧ edgeRatio matched total ≤ 1 := by
  unfold edgeRatio
  split_ifs with h0
  · exact ⟨le_rfl, zero_le_one⟩
  · have hpos : (0 : ℝ) < (total : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero h0)
    have hm_nn : (0 : ℝ) ≤ (matched : ℝ) := Nat.cast_nonneg matched
    have hm_le : (matched : ℝ) ≤ (total : ℝ) := Nat.cast_le.mpr hle
    exact ⟨div_nonneg hm_nn hpos.le, (div_le_one hpos).mpr hm_le⟩

/-- Four-way level-split side classification mirroring `rust/src/edges.rs:1069-1077`. -/
inductive LevelSplitSide where
  | child
  | parent
  | both
  | neither
  deriving DecidableEq

/-- Constructive boolean-parameterized level-split classifier (`cHigh = (c_fill ≥ high_bound)`,
    `pHigh = (p_fill ≥ high_bound)`, `cLow = (c_fill ≤ low_bound)`, `pLow = (p_fill ≤ low_bound)`). -/
def classifyLevelSplit (cHigh pHigh cLow pLow : Bool) : LevelSplitSide × Bool :=
  match cHigh && pLow with
  | true => (LevelSplitSide.child, true)
  | false =>
      match pHigh && cLow with
      | true => (LevelSplitSide.parent, true)
      | false =>
          match !cLow && !pLow with
          | true => (LevelSplitSide.both, false)
          | false => (LevelSplitSide.neither, false)

/-- **Zero-axiom exact classification equivalence:**
    `isLevelSplit = true` holds if and only if `side = child` or `side = parent`. -/
theorem level_split_exclusive_and_iff (cHigh pHigh cLow pLow : Bool) :
    ((classifyLevelSplit cHigh pHigh cLow pLow).2 = true →
      (classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.child ∨
        (classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.parent) ∧
    (((classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.child ∨
        (classifyLevelSplit cHigh pHigh cLow pLow).1 = LevelSplitSide.parent) →
      (classifyLevelSplit cHigh pHigh cLow pLow).2 = true) := by
  unfold classifyLevelSplit
  cases cHigh <;> cases pHigh <;> cases cLow <;> cases pLow <;>
    constructor <;>
    intro h <;>
    first
      | exact Or.inl rfl
      | exact Or.inr rfl
      | exact rfl
      | exact nomatch h

/-- Real-valued level-split classifier matching `rust/src/edges.rs:1069-1077`. -/
noncomputable def classifyLevelSplitReal (lowBound highBound cFill pFill : ℝ) :
    LevelSplitSide × Bool :=
  if cFill ≥ highBound ∧ pFill ≤ lowBound then (LevelSplitSide.child, true)
  else if pFill ≥ highBound ∧ cFill ≤ lowBound then (LevelSplitSide.parent, true)
  else if cFill > lowBound ∧ pFill > lowBound then (LevelSplitSide.both, false)
  else (LevelSplitSide.neither, false)

/-- Swap `child ↔ parent` while leaving `both` and `neither` fixed. -/
def swapLevelSplitSide : LevelSplitSide → LevelSplitSide
  | LevelSplitSide.child => LevelSplitSide.parent
  | LevelSplitSide.parent => LevelSplitSide.child
  | LevelSplitSide.both => LevelSplitSide.both
  | LevelSplitSide.neither => LevelSplitSide.neither

/-- Under `lowBound < highBound`, swapping `(cFill, pFill)` swaps `child ↔ parent`
    and preserves `both`, `neither`, and `isLevelSplit`. -/
theorem level_split_symmetric_swap {lowBound highBound cFill pFill : ℝ}
    (hbounds : lowBound < highBound) :
    classifyLevelSplitReal lowBound highBound pFill cFill =
      (swapLevelSplitSide (classifyLevelSplitReal lowBound highBound cFill pFill).1,
       (classifyLevelSplitReal lowBound highBound cFill pFill).2) := by
  unfold classifyLevelSplitReal
  by_cases h1 : cFill ≥ highBound ∧ pFill ≤ lowBound
  · have h2 : ¬ (pFill ≥ highBound ∧ cFill ≤ lowBound) := by
      intro ⟨hp, _⟩; linarith
    simp only [h1, h2, and_self, ↓reduceIte, swapLevelSplitSide]
  · by_cases h2 : pFill ≥ highBound ∧ cFill ≤ lowBound
    · simp only [h1, h2, and_self, ↓reduceIte, swapLevelSplitSide]
    · by_cases h3 : cFill > lowBound ∧ pFill > lowBound
      · simp only [h1, h2, h3, and_self, ↓reduceIte, swapLevelSplitSide]
      · have h3' : ¬ (pFill > lowBound ∧ cFill > lowBound) := fun ⟨hp, hc⟩ => h3 ⟨hc, hp⟩
        simp only [h1, h2, h3, h3', ↓reduceIte, swapLevelSplitSide]

/-- Deterministic association-list lookup (zero axioms). -/
def assocLookup {K V : Type*} [BEq K] : List (K × V) → K → Option V
  | [], _ => none
  | (k, v) :: rest, key =>
      match k == key with
      | true => some v
      | false => assocLookup rest key

/-- Fail-closed unique-key index builder matching the F6 fan-out guard in
    `rust/src/edges.rs:1402-1415` (`dup_count > 0 → Err`). -/
def insertUniqueKey {K V : Type*} [BEq K] (tbl : List (K × V)) (key : K) (val : V) :
    Except String (List (K × V)) :=
  match assocLookup tbl key with
  | some _ => Except.error "duplicate parent key: fan-out prevented"
  | none => Except.ok ((key, val) :: tbl)

/-- **Zero-axiom F6 fan-out guard:** inserting a key already present in the parent index always
    fails closed (`Except.error`). -/
theorem parent_index_duplicate_fails_closed {K V : Type*} [BEq K]
    (tbl : List (K × V)) (key : K) (prev val : V)
    (hdup : assocLookup tbl key = some prev) :
    insertUniqueKey tbl key val = Except.error "duplicate parent key: fan-out prevented" := by
  unfold insertUniqueKey
  rw [hdup]

/-- **Zero-axiom unique-key insertion retrieval:** when `insertUniqueKey` succeeds, looking up
    `key` retrieves `some val`, while any distinct key (`(key == other) = false`) keeps its
    prior mapping unchanged. -/
theorem parent_index_insert_lookup {K V : Type*} [BEq K]
    (tbl : List (K × V)) (key : K) (val : V)
    (hfresh : assocLookup tbl key = none)
    (hbeq_refl : (key == key) = true) :
    insertUniqueKey tbl key val = Except.ok ((key, val) :: tbl) ∧
      assocLookup ((key, val) :: tbl) key = some val ∧
      (∀ other : K, (key == other) = false →
        assocLookup ((key, val) :: tbl) other = assocLookup tbl other) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold insertUniqueKey; rw [hfresh]
  · have hstep :
        assocLookup ((key, val) :: tbl) key =
          match key == key with
          | true => some val
          | false => assocLookup tbl key := rfl
    rw [hstep, hbeq_refl]
  · intro other hne
    have hstep :
        assocLookup ((key, val) :: tbl) other =
          match key == other with
          | true => some val
          | false => assocLookup tbl other := rfl
    rw [hstep, hne]

/-- Exact single-row reference resolution from `jcube_inherited_walk_ipc`
    (`rust/src/edges.rs:1456-1474`). Returns `(hasRef, resolved, isCycle)`. -/
def resolveChildRef {K : Type*} [BEq K]
    (hasParent : K → Bool) (refKey selfKey : Option K) : Bool × Bool × Bool :=
  match refKey with
  | none => (false, false, false)
  | some r =>
      let cyc : Bool :=
        match selfKey with
        | some sk => sk == r
        | none => false
      let resolved : Bool := !cyc && hasParent r
      (true, resolved, cyc)

/-- **Zero-axiom self-loop cycle guard (`rust/src/edges.rs:1466-1471`):**
    any child row whose `selfKey == refKey` is flagged `isCycle = true` and NEVER resolved
    (`resolved = false`), preventing infinite self-inheritance loops. -/
theorem inherited_walk_self_loop_flagged {K : Type*} [BEq K]
    (hasParent : K → Bool) (r : K) (hrefl : (r == r) = true) :
    resolveChildRef hasParent (some r) (some r) = (true, false, true) := by
  unfold resolveChildRef
  dsimp only
  rw [hrefl]
  rfl

/-! ## Section 2: Causal Graph Truncation & 2-Hop Sibling Zero-Leakage (`INV-007`, Zero Axioms) -/

/-- Temporal graph edge matching `truncate_graph_at_cutoffs` (`event_jepa_cube/evaluation.py:119`). -/
structure TemporalEdge (Node Pred Time : Type*) where
  subj : Node
  obj : Node
  pred : Pred
  scope : Option Node
  time : Option Time

/-- Causal truncation policy mirroring `truncate_graph_at_cutoffs` parameters. -/
structure CausalCutoffPolicy (Node Pred Time : Type*) where
  cutoffOf : Node → Option Time
  isExcludedPred : Pred → Bool
  maxGlobalTime : Option Time
  timeAllowed : Time → Time → Bool

/-- Check whether timestamp `t` satisfies an optional cutoff `c`. -/
def satisfiesOptCutoff {Time : Type*} (timeAllowed : Time → Time → Bool)
    (t : Time) : Option Time → Bool
  | none => true
  | some c => timeAllowed t c

/-- Exact per-edge keep predicate mirroring `event_jepa_cube/evaluation.py:180-220`:
    1. Finite / present timestamp (`require_finite_time = true`).
    2. Predicate not in `excluded_predicates` (blocks mutable post-discharge headers).
    3. Satisfies `max_global_time`.
    4. Satisfies `subject`, `object`, and owning `scope` cutoffs (blocking 2-hop sibling leaks). -/
def keepTemporalEdge {Node Pred Time : Type*}
    (p : CausalCutoffPolicy Node Pred Time) (e : TemporalEdge Node Pred Time) : Bool :=
  match e.time with
  | none => false
  | some t =>
      !(p.isExcludedPred e.pred) &&
        satisfiesOptCutoff p.timeAllowed t p.maxGlobalTime &&
        satisfiesOptCutoff p.timeAllowed t (p.cutoffOf e.subj) &&
        satisfiesOptCutoff p.timeAllowed t (p.cutoffOf e.obj) &&
        match e.scope with
        | none => true
        | some sc => satisfiesOptCutoff p.timeAllowed t (p.cutoffOf sc)

/-- Filter a temporal edge list under `CausalCutoffPolicy`. -/
def truncateEdges {Node Pred Time : Type*}
    (p : CausalCutoffPolicy Node Pred Time) :
    List (TemporalEdge Node Pred Time) → List (TemporalEdge Node Pred Time)
  | [] => []
  | e :: es =>
      match keepTemporalEdge p e with
      | true => e :: truncateEdges p es
      | false => truncateEdges p es

private theorem bool_and_true_left {a b : Bool} (h : (a && b) = true) : a = true := by
  cases a with
  | true => rfl
  | false => cases h

private theorem bool_and_true_right {a b : Bool} (h : (a && b) = true) : b = true := by
  cases a with
  | true => exact h
  | false => cases h

private theorem mem_truncateEdges_keep {Node Pred Time : Type*}
    (p : CausalCutoffPolicy Node Pred Time) (e : TemporalEdge Node Pred Time) :
    ∀ es : List (TemporalEdge Node Pred Time),
      e ∈ truncateEdges p es → keepTemporalEdge p e = true
  | [], h => nomatch h
  | x :: xs, h => by
      unfold truncateEdges at h
      cases hx : keepTemporalEdge p x with
      | false =>
          rw [hx] at h
          exact mem_truncateEdges_keep p e xs h
      | true =>
          rw [hx] at h
          cases h with
          | head => exact hx
          | tail _ htail => exact mem_truncateEdges_keep p e xs htail

/-- **Zero-axiom mutable-header exclusion (`INV-007`, `TD-009`):**
    no edge surviving `truncateEdges` has an excluded predicate (`isExcludedPred = true`). -/
theorem truncate_graph_blocks_excluded_predicates {Node Pred Time : Type*}
    (p : CausalCutoffPolicy Node Pred Time) (es : List (TemporalEdge Node Pred Time))
    (e : TemporalEdge Node Pred Time) (hmem : e ∈ truncateEdges p es) :
    p.isExcludedPred e.pred = false := by
  have hk := mem_truncateEdges_keep p e es hmem
  unfold keepTemporalEdge at hk
  cases ht : e.time with
  | none =>
      rw [ht] at hk
      cases hk
  | some t =>
      rw [ht] at hk
      dsimp only at hk
      have h1 := bool_and_true_left (bool_and_true_left (bool_and_true_left (bool_and_true_left hk)))
      cases hexcl : p.isExcludedPred e.pred with
      | false => rfl
      | true =>
          rw [hexcl] at h1
          cases h1

/-- **Zero-axiom complete causal cutoff & 2-hop sibling safety (`INV-007`, `HYP-013`):**
    every edge surviving `truncateEdges` has a valid timestamp `some t` that simultaneously
    satisfies `maxGlobalTime`, `subject`, `object`, and owning `scope` cutoffs (eliminating
    2-hop `device -> patient` sibling-row leakage). -/
theorem truncate_graph_respects_all_cutoffs {Node Pred Time : Type*}
    (p : CausalCutoffPolicy Node Pred Time) (es : List (TemporalEdge Node Pred Time))
    (e : TemporalEdge Node Pred Time) (hmem : e ∈ truncateEdges p es) :
    ∃ t : Time,
      e.time = some t ∧
      satisfiesOptCutoff p.timeAllowed t p.maxGlobalTime = true ∧
      satisfiesOptCutoff p.timeAllowed t (p.cutoffOf e.subj) = true ∧
      satisfiesOptCutoff p.timeAllowed t (p.cutoffOf e.obj) = true ∧
      (∀ sc : Node, e.scope = some sc →
        satisfiesOptCutoff p.timeAllowed t (p.cutoffOf sc) = true) := by
  have hk := mem_truncateEdges_keep p e es hmem
  unfold keepTemporalEdge at hk
  cases ht : e.time with
  | none =>
      rw [ht] at hk
      cases hk
  | some t =>
      rw [ht] at hk
      dsimp only at hk
      have hscope := bool_and_true_right hk
      have h4 := bool_and_true_left hk
      have hobj := bool_and_true_right h4
      have h3 := bool_and_true_left h4
      have hsubj := bool_and_true_right h3
      have h2 := bool_and_true_left h3
      have hglob := bool_and_true_right h2
      refine ⟨t, rfl, hglob, hsubj, hobj, fun sc hsc => ?_⟩
      rw [hsc] at hscope
      exact hscope

/-- **Zero-axiom idempotence of causal truncation:**
    applying `truncateEdges p` twice yields the exact same edge list. -/
theorem truncate_graph_idempotent {Node Pred Time : Type*}
    (p : CausalCutoffPolicy Node Pred Time) :
    ∀ es : List (TemporalEdge Node Pred Time),
      truncateEdges p (truncateEdges p es) = truncateEdges p es
  | [] => rfl
  | e :: es => by
      have hstep :
          truncateEdges p (e :: es) =
            match keepTemporalEdge p e with
            | true => e :: truncateEdges p es
            | false => truncateEdges p es := rfl
      rw [hstep]
      cases hk : keepTemporalEdge p e with
      | false =>
          dsimp only
          exact truncate_graph_idempotent p es
      | true =>
          dsimp only
          have hstep2 :
              truncateEdges p (e :: truncateEdges p es) =
                match keepTemporalEdge p e with
                | true => e :: truncateEdges p (truncateEdges p es)
                | false => truncateEdges p (truncateEdges p es) := rfl
          rw [hstep2, hk]
          dsimp only
          exact congrArg (fun rest => e :: rest) (truncate_graph_idempotent p es)

/-- **Zero-axiom future-edge invariance:**
    inserting any rejected edge (`keepTemporalEdge p e = false` — e.g. post-cutoff on subject,
    object, scope, or global time, missing timestamp, or excluded predicate) at **any** position
    `es₁ ++ e :: es₂` leaves the truncated graph identically unchanged. -/
theorem truncate_graph_future_edge_invariance {Node Pred Time : Type*}
    (p : CausalCutoffPolicy Node Pred Time)
    (e : TemporalEdge Node Pred Time)
    (hrej : keepTemporalEdge p e = false) :
    ∀ es₁ es₂ : List (TemporalEdge Node Pred Time),
      truncateEdges p (es₁ ++ e :: es₂) = truncateEdges p (es₁ ++ es₂)
  | [], es₂ => by
      change truncateEdges p (e :: es₂) = truncateEdges p es₂
      have hstep :
          truncateEdges p (e :: es₂) =
            match keepTemporalEdge p e with
            | true => e :: truncateEdges p es₂
            | false => truncateEdges p es₂ := rfl
      rw [hstep, hrej]
  | x :: xs, es₂ => by
      have hstep1 :
          truncateEdges p (x :: (xs ++ e :: es₂)) =
            match keepTemporalEdge p x with
            | true => x :: truncateEdges p (xs ++ e :: es₂)
            | false => truncateEdges p (xs ++ e :: es₂) := rfl
      have hstep2 :
          truncateEdges p (x :: (xs ++ es₂)) =
            match keepTemporalEdge p x with
            | true => x :: truncateEdges p (xs ++ es₂)
            | false => truncateEdges p (xs ++ es₂) := rfl
      change truncateEdges p (x :: (xs ++ e :: es₂)) = truncateEdges p (x :: (xs ++ es₂))
      rw [hstep1, hstep2]
      cases keepTemporalEdge p x with
      | true =>
          dsimp only
          exact congrArg (fun rest => x :: rest)
            (truncate_graph_future_edge_invariance p e hrej xs es₂)
      | false =>
          dsimp only
          exact truncate_graph_future_edge_invariance p e hrej xs es₂

/-- **Zero-axiom chronological entity split ordering (`event_jepa_cube/evaluation.py:59-116`):**
    given a monotonically sorted timestamp sequence `ts` and a tie-free boundary `split` where
    `ts (split - 1) < ts split` (`split = k + 1`), every train index `i < split` strictly
    precedes every test index `j ≥ split` (`ts i < ts j`). -/
theorem chronological_split_strictly_ordered (ts : Nat → Nat) (k : Nat)
    (hmono : ∀ a b, a ≤ b → ts a ≤ ts b)
    (hboundary : ts k < ts (k + 1)) :
    ∀ i j, i < k + 1 → k + 1 ≤ j → ts i < ts j := by
  intro i j hi hj
  have hik : i ≤ k := Nat.le_of_lt_succ hi
  have h1 : ts i ≤ ts k := hmono i k hik
  have h2 : ts (k + 1) ≤ ts j := hmono (k + 1) j hj
  exact Nat.lt_of_le_of_lt h1 (Nat.lt_of_lt_of_le hboundary h2)

/-! ## Section 3: Exact `node_id` Embedding Gather & Alignment (`INV-005`, `INV-013`, Zero Axioms) -/

/-- Exact keyed gather matching `load_embedding_matrix` (`event_jepa_cube/embedding_artifact.py`):
    resolves every requested `node_id` by exact key lookup and fails closed (`Except.error`) on
    any missing key instead of silently falling back to positional slicing. -/
def gatherByNodeIds {K V : Type*} [BEq K] (tbl : List (K × V)) : List K → Except String (List V)
  | [] => Except.ok []
  | k :: ks =>
      match assocLookup tbl k with
      | none => Except.error "missing node_id in keyed embedding artifact"
      | some v =>
          match gatherByNodeIds tbl ks with
          | Except.error err => Except.error err
          | Except.ok rest => Except.ok (v :: rest)

/-- **Zero-axiom fail-closed missing-key rejection (`INV-005`, `INV-013`):**
    requesting a `node_id` absent from the keyed table always returns `Except.error`. -/
theorem node_id_gather_missing_fails_closed {K V : Type*} [BEq K]
    (tbl : List (K × V)) (k : K) (ks : List K)
    (hmiss : assocLookup tbl k = none) :
    gatherByNodeIds tbl (k :: ks) = Except.error "missing node_id in keyed embedding artifact" := by
  unfold gatherByNodeIds
  rw [hmiss]

/-- **Zero-axiom row-reordering invariance (`INV-005`, `INV-013`):**
    any two keyed embedding tables with identical key lookups (e.g. arbitrary row permutations of
    a unique-key Arrow embedding artifact) yield the **exact** same gathered vector sequence. -/
theorem node_id_gather_permutation_invariant {K V : Type*} [BEq K]
    (tbl₁ tbl₂ : List (K × V))
    (heq : ∀ k : K, assocLookup tbl₁ k = assocLookup tbl₂ k) :
    ∀ ks : List K, gatherByNodeIds tbl₁ ks = gatherByNodeIds tbl₂ ks
  | [] => rfl
  | k :: ks => by
      unfold gatherByNodeIds
      rw [heq k, node_id_gather_permutation_invariant tbl₁ tbl₂ heq ks]

/-- Bundled **zero-axiom** constructive certification of edge discovery, fan-out safety,
    causal graph truncation, chronological splits, and keyed `node_id` alignment. -/
theorem graph_discovery_laws_zero_axiom :
    (∀ (cHigh pHigh cLow pLow : Bool),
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
        ∀ ks : List K, gatherByNodeIds tbl₁ ks = gatherByNodeIds tbl₂ ks) :=
  ⟨fun cH pH cL pL => level_split_exclusive_and_iff cH pH cL pL,
   fun tbl key prev val h => parent_index_duplicate_fails_closed tbl key prev val h,
   fun p es e h => truncate_graph_blocks_excluded_predicates p es e h,
   fun p es => truncate_graph_idempotent p es,
   fun t1 t2 h ks => node_id_gather_permutation_invariant t1 t2 h ks⟩

end TailFlow
