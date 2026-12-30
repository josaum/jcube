import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# Formal First-Principles Lean 4 Verification of Extensional Ontology Alignment,
`DecisionAudit` & `RelationEncoder` (`TailFlow.Alignment`)

Machine-checked Lean 4 (`v4.36.0`, zero `sorry`, zero `admit`, standard axioms only, with
constructive **zero-axiom** decision-audit and query-isolation theorems) formalizing the
mathematical and structural contracts of:
- `rust/src/decision.rs` (`DecisionAudit`, `Witness`, `Finding`, `Report`, `jcube_decision_audit_ipc`)
- `rust/src/composition.rs` (`RelationEncoder`, `RelationEmbedding`, `swaps`, `jcube_relation_encode_ipc`)
- `event_jepa_cube/ontology.py` (`TBoxContract` symmetric `owl:disjointWith` parsing in `load_tbox`) &
  `event_jepa_cube/alignment.py` (`audit_alignment_decisions`, `olaya-align-v1` merged OWL 2 RL bridge)

1. **Section 1 — `DecisionAudit` Exact Factorization, Witness Refutation & Verdict Dispatch (Zero Axioms):**
   - `decision_witness_refutes_factorization`: any collision witness (`proj o₁ = proj o₂`, `req o₁ ≠ req o₂`)
     constructively refutes every candidate factoring decoder `dec : P → D`.
   - `decision_factorizes_iff_no_collision`: exact equivalence between factorization on support `S`
     and absence of colliding origin pairs.
   - `decision_audit_partial_support_never_preserves`: models the 3-way verdict dispatch of
     `DecisionAudit::finish` (`rust/src/decision.rs:111-116`) — when `supportComplete = false` or
     `required = 0` or `paired ≠ required` or `extra ≠ 0`, `decisionAuditFinding` never returns
     `DecisionFinding.preservedOnSupport`.
   - `decision_audit_collision_survives_partial_support`: a witnessed collision always produces
     `DecisionFinding.collision w`, even when `supportComplete = false`.
   - `decision_audit_witness_monotone_support`: any collision witness on a subset support remains
     valid on any superset support.
   - `decision_audit_composition_preserves_factorization`: factorization composes transitively
     through downstream projections.
   - `owl_disjoint_sym_symmetric` & `owl_disjoint_conflict_fails_closed`: symmetric
     `owl:disjointWith` closure (`ontology.py::load_tbox`) is symmetric, and the merged OWL 2 RL
     alignment contract (`olaya-align-v1`) blocks mapping two disjoint classes to the same target.
2. **Section 2 — `RelationEncoder` Disjoint-Fold Isolation, Dual Embeddings & Swap Identity:**
   - `relation_query_zero_training_leakage` (**zero axioms**): perturbing query-only anchor rows
     (`i ≥ n_train`) leaves every training basis profile identically unchanged.
   - `relation_basis_centered_unit`: standardizing any non-constant training profile yields exact
     zero mean (`∑ k, b k = 0`) and exact unit Euclidean norm (`∑ k, (b k)^2 = 1`).
   - `relation_dual_inner_product`: anchor embedding inner product equals the feature-weighted
     bilinear form over centered unit training bases.
   - `relation_swap_difference_identity`: held-out pair swap score
     `∑ k, (Z i k - Z j k) * (W i k - W j k)` equals
     `⟨Z i, W i⟩ + ⟨Z j, W j⟩ - (⟨Z i, W j⟩ + ⟨Z j, W i⟩)`.
   - `relation_swap_antisymmetric` & `relation_swap_self_nonneg`: crossing a pair negates its
     swap score, and identical views always have non-negative swap score.
   - `alignment_laws_zero_axiom`: bundled **zero-axiom** constructive certification theorem.
-/

open scoped BigOperators

namespace TailFlow

/-! ## Section 1: `DecisionAudit` Exact Factorization & Collision Witnesses (Zero Axioms) -/

/-- Exact collision witness matching `rust/src/decision.rs::Witness`. -/
structure DecisionWitness (O P D : Type*) where
  projection : P
  originA : O
  originB : O
  reqA : D
  reqB : D

/-- Decision audit verdict matching `rust/src/decision.rs::Finding`. -/
inductive DecisionFinding (O P D : Type*) where
  | collision (w : DecisionWitness O P D)
  | incomplete
  | preservedOnSupport

/-- Validity predicate for a collision witness under maps `proj : O → P` and `req : O → D`
    on support predicate `S : O → Prop`. -/
def ValidCollisionWitness {O P D : Type*} (S : O → Prop) (proj : O → P) (req : O → D)
    (w : DecisionWitness O P D) : Prop :=
  S w.originA ∧ S w.originB ∧
    proj w.originA = w.projection ∧ proj w.originB = w.projection ∧
    req w.originA = w.reqA ∧ req w.originB = w.reqB ∧
    w.reqA ≠ w.reqB

/-- Constructive (**zero-axiom**) refutation: any valid collision witness proves no decoder
    `dec : P → D` can recover `req` from `proj` on support `S`. -/
theorem decision_witness_refutes_factorization {O P D : Type*}
    (S : O → Prop) (proj : O → P) (req : O → D) (w : DecisionWitness O P D)
    (hw : ValidCollisionWitness S proj req w) :
    ¬ ∃ dec : P → D, ∀ o, S o → dec (proj o) = req o := by
  intro hfac
  cases hfac with
  | intro dec hdec =>
    cases hw with
    | intro hSa hw1 =>
      cases hw1 with
      | intro hSb hw2 =>
        cases hw2 with
        | intro hpa hw3 =>
          cases hw3 with
          | intro hpb hw4 =>
            cases hw4 with
            | intro hra hw5 =>
              cases hw5 with
              | intro hrb hne =>
                have ha : dec w.projection = w.reqA := by
                  rw [← hpa, ← hra]
                  exact hdec w.originA hSa
                have hb : dec w.projection = w.reqB := by
                  rw [← hpb, ← hrb]
                  exact hdec w.originB hSb
                exact hne (Eq.trans (Eq.symm ha) hb)

/-- Exact completeness flag mirroring `rust/src/decision.rs:111`:
    `support_complete && required != 0 && paired == required && extra == 0`. -/
def decisionSupportComplete (supportComplete : Bool) (required paired extra : Nat) : Bool :=
  supportComplete && (required != 0) && (paired == required) && (extra == 0)

/-- Exact verdict dispatch mirroring `rust/src/decision.rs:112-116`. -/
def decisionAuditFinding {O P D : Type*} (witness : Option (DecisionWitness O P D))
    (supportComplete : Bool) (required paired extra : Nat) : DecisionFinding O P D :=
  match witness with
  | some w => DecisionFinding.collision w
  | none =>
      match decisionSupportComplete supportComplete required paired extra with
      | true => DecisionFinding.preservedOnSupport
      | false => DecisionFinding.incomplete

/-- **Zero-axiom fail-closedness on partial support:**
    whenever `decisionSupportComplete = false` (e.g. `supportComplete = false`, `required = 0`,
    `paired ≠ required`, or `extra ≠ 0`), `decisionAuditFinding` NEVER returns `preservedOnSupport`. -/
theorem decision_audit_partial_support_never_preserves {O P D : Type*}
    (witness : Option (DecisionWitness O P D))
    (supportComplete : Bool) (required paired extra : Nat)
    (hincomplete : decisionSupportComplete supportComplete required paired extra = false) :
    decisionAuditFinding witness supportComplete required paired extra ≠
      DecisionFinding.preservedOnSupport := by
  unfold decisionAuditFinding
  cases witness with
  | some w =>
      intro h
      cases h
  | none =>
      rw [hincomplete]
      intro h
      cases h

/-- **Zero-axiom collision priority:** a real counterexample witness ALWAYS produces
    `DecisionFinding.collision w`, surviving missing rows (`supportComplete = false`). -/
theorem decision_audit_collision_survives_partial_support {O P D : Type*}
    (w : DecisionWitness O P D) (supportComplete : Bool) (required paired extra : Nat) :
    decisionAuditFinding (some w) supportComplete required paired extra =
      DecisionFinding.collision w :=
  rfl

/-- **Zero-axiom monotonicity of counterexamples:** a collision witness on subset support `S₁`
    remains a valid collision witness on any superset support `S₂`. -/
theorem decision_audit_witness_monotone_support {O P D : Type*}
    (S₁ S₂ : O → Prop) (hsub : ∀ o, S₁ o → S₂ o)
    (proj : O → P) (req : O → D) (w : DecisionWitness O P D)
    (hw : ValidCollisionWitness S₁ proj req w) :
    ValidCollisionWitness S₂ proj req w := by
  cases hw with
  | intro hSa hw1 =>
    cases hw1 with
    | intro hSb hw2 =>
      exact ⟨hsub w.originA hSa, hsub w.originB hSb, hw2⟩

/-- **Zero-axiom compositionality:** if `req` factors through `proj₁` and `proj₁` factors through
    `proj₂` on support `S`, then `req` factors through `proj₂` on support `S`. -/
theorem decision_audit_composition_preserves_factorization {O P₁ P₂ D : Type*}
    (S : O → Prop) (proj₁ : O → P₁) (proj₂ : O → P₂) (req : O → D)
    (h1 : ∃ dec₁ : P₁ → D, ∀ o, S o → dec₁ (proj₁ o) = req o)
    (h2 : ∃ lift : P₂ → P₁, ∀ o, S o → lift (proj₂ o) = proj₁ o) :
    ∃ dec₂ : P₂ → D, ∀ o, S o → dec₂ (proj₂ o) = req o := by
  cases h1 with
  | intro dec₁ hdec₁ =>
    cases h2 with
    | intro lift hlift =>
      refine ⟨fun p₂ => dec₁ (lift p₂), fun o ho => ?_⟩
      dsimp only
      rw [hlift o ho]
      exact hdec₁ o ho

/-- Exact factorization theorem (standard classical axioms for witness-free decoder construction):
    on non-empty decision codomain `D`, `req` factors through `proj` on support `S` if and only if
    no two supported origins collide (`proj o₁ = proj o₂ ∧ req o₁ ≠ req o₂`). -/
theorem decision_factorizes_iff_no_collision {O P D : Type*} [Nonempty D]
    (S : O → Prop) (proj : O → P) (req : O → D) :
    (∃ dec : P → D, ∀ o, S o → dec (proj o) = req o) ↔
      ∀ o₁ o₂, S o₁ → S o₂ → proj o₁ = proj o₂ → req o₁ = req o₂ := by
  constructor
  · rintro ⟨dec, hdec⟩ o₁ o₂ ho₁ ho₂ hp
    rw [← hdec o₁ ho₁, ← hdec o₂ ho₂, hp]
  · intro hnocoll
    classical
    let d0 : D := Classical.arbitrary D
    refine ⟨fun p => if h : ∃ o, S o ∧ proj o = p then req (Classical.choose h) else d0, ?_⟩
    intro o ho
    have hex : ∃ o', S o' ∧ proj o' = proj o := ⟨o, ho, rfl⟩
    simp only [hex, ↓reduceDIte]
    obtain ⟨ho', hp'⟩ := Classical.choose_spec hex
    exact hnocoll (Classical.choose hex) o ho' ho hp'

/-- Symmetrized `owl:disjointWith` predicate mirroring `TBoxContract` (`event_jepa_cube/ontology.py`). -/
def owlDisjointSym {C : Type*} (rawDisjoint : C → C → Bool) (a b : C) : Bool :=
  rawDisjoint a b || rawDisjoint b a

/-- **Zero-axiom symmetry** of symmetrized `owl:disjointWith`. -/
theorem owl_disjoint_sym_symmetric {C : Type*} (rawDisjoint : C → C → Bool) (a b : C) :
    owlDisjointSym rawDisjoint a b = owlDisjointSym rawDisjoint b a := by
  unfold owlDisjointSym
  cases rawDisjoint a b <;> cases rawDisjoint b a <;> rfl

/-- Fail-closed alignment merge check for two source classes `a, b` mapped to targets `ta, tb`. -/
def alignmentCheckDisjoint {C T : Type*} [BEq T]
    (rawDisjoint : C → C → Bool) (a b : C) (ta tb : T) : Except String Unit :=
  match owlDisjointSym rawDisjoint a b with
  | true =>
      match ta == tb with
      | true => Except.error "owl:disjointWith collision"
      | false => Except.ok ()
  | false => Except.ok ()

/-- **Zero-axiom fail-closedness:** mapping two `owl:disjointWith` classes to the same target
    always returns `Except.error "owl:disjointWith collision"`. -/
theorem owl_disjoint_conflict_fails_closed {C T : Type*} [BEq T]
    (rawDisjoint : C → C → Bool) (a b : C) (t : T)
    (hdisj : owlDisjointSym rawDisjoint a b = true)
    (hrefl : (t == t) = true) :
    alignmentCheckDisjoint rawDisjoint a b t t = Except.error "owl:disjointWith collision" := by
  unfold alignmentCheckDisjoint
  rw [hdisj]
  dsimp only
  rw [hrefl]

/-! ## Section 2: `RelationEncoder` Disjoint-Fold Isolation, Dual Embeddings & Swap Identity -/

/-- Extract the training-anchor prefix `[p 0, ..., p (n - 1)]` of a feature frequency function
    `p : Nat → α` for `n` training anchors (mirroring `rust/src/composition.rs:163-166`). -/
def trainProfilePrefix {α : Type*} (p : Nat → α) : Nat → List α
  | 0 => []
  | k + 1 => trainProfilePrefix p k ++ [p k]

/-- **Zero-axiom disjoint-fold training isolation (`rust/src/composition.rs:159-160`):**
    perturbing any query anchor (`k ≥ n_train`) leaves the extracted training profile — and hence
    every learned basis vector and SHA-256 training fingerprint — identically unchanged. -/
theorem relation_query_zero_training_leakage {α : Type*} (n : Nat) (p₁ p₂ : Nat → α)
    (htrain : ∀ k, k < n → p₁ k = p₂ k) :
    trainProfilePrefix p₁ n = trainProfilePrefix p₂ n := by
  induction n with
  | zero => rfl
  | succ m ih =>
      have hprev : trainProfilePrefix p₁ m = trainProfilePrefix p₂ m :=
        ih (fun k hk => htrain k (Nat.lt_succ_of_lt hk))
      have hlast : p₁ m = p₂ m := htrain m (Nat.lt_succ_self m)
      unfold trainProfilePrefix
      rw [hprev, hlast]

/-- Centered unit-norm training basis vector for `RelationEncoder::fit`
    (`rust/src/composition.rs:167-176`). -/
noncomputable def relationBasis {n : ℕ} (v : Fin n → ℝ) : Fin n → ℝ :=
  let μ : ℝ := (∑ k : Fin n, v k) / (n : ℝ)
  let c : Fin n → ℝ := fun k => v k - μ
  let norm : ℝ := Real.sqrt (∑ k : Fin n, (c k) ^ 2)
  fun k => c k / norm

/-- Standardizing any non-constant training profile (`∑ (v_k - μ)^2 > 0`, `n ≥ 1`) yields
    exact zero mean (`∑ b_k = 0`) and exact unit Euclidean norm (`∑ b_k^2 = 1`). -/
theorem relation_basis_centered_unit {n : ℕ} (hn : 0 < n) (v : Fin n → ℝ)
    (hvar : 0 < ∑ k : Fin n, (v k - (∑ j : Fin n, v j) / (n : ℝ)) ^ 2) :
    (∑ k : Fin n, relationBasis v k = 0) ∧
      (∑ k : Fin n, (relationBasis v k) ^ 2 = 1) := by
  set μ : ℝ := (∑ j : Fin n, v j) / (n : ℝ)
  set c : Fin n → ℝ := fun k => v k - μ
  set S : ℝ := ∑ k : Fin n, (c k) ^ 2
  have hS : 0 < S := hvar
  have hnorm_pos : 0 < Real.sqrt S := Real.sqrt_pos.mpr hS
  have hnorm_ne : Real.sqrt S ≠ 0 := hnorm_pos.ne'
  have hn_ne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hn)
  have hsum_c : ∑ k : Fin n, c k = 0 := by
    dsimp [c]
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp [μ]
    field_simp [hn_ne]
    ring
  constructor
  · change ∑ k : Fin n, c k / Real.sqrt S = 0
    rw [← Finset.sum_div, hsum_c, zero_div]
  · change ∑ k : Fin n, (c k / Real.sqrt S) ^ 2 = 1
    have hsq : ∀ k : Fin n, (c k / Real.sqrt S) ^ 2 = (c k) ^ 2 / S := by
      intro k
      rw [div_pow, Real.sq_sqrt hS.le]
    simp_rw [hsq]
    rw [← Finset.sum_div]
    exact div_self hS.ne'

/-- Anchor embedding produced by `RelationEncoder::fit`: weighted sum `z_i(k) = ∑_f p_{i,f} b_f(k)`. -/
def relationEmbed {F n : ℕ} (p : Fin F → ℝ) (B : Fin F → Fin n → ℝ) : Fin n → ℝ :=
  fun k => ∑ f : Fin F, p f * B f k

/-- **Dual Cross-Covariance Inner Product (`rust/src/composition.rs:111-114`):**
    the inner product of two anchor embeddings `⟨z_i, z_j⟩` equals the feature-weighted bilinear
    form `∑_{f,g} p_{i,f} p_{j,g} ⟨b_f, b_g⟩` without materializing a vocabulary cross-product. -/
theorem relation_dual_inner_product {F n : ℕ}
    (p₁ p₂ : Fin F → ℝ) (B : Fin F → Fin n → ℝ) :
    (∑ k : Fin n, relationEmbed p₁ B k * relationEmbed p₂ B k) =
      ∑ f : Fin F, ∑ g : Fin F, p₁ f * p₂ g * (∑ k : Fin n, B f k * B g k) := by
  unfold relationEmbed
  calc
    ∑ k : Fin n, (∑ f : Fin F, p₁ f * B f k) * (∑ g : Fin F, p₂ g * B g k)
        = ∑ k : Fin n, ∑ f : Fin F, ∑ g : Fin F, (p₁ f * B f k) * (p₂ g * B g k) := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun f _ => ?_
          rw [Finset.mul_sum]
    _ = ∑ f : Fin F, ∑ k : Fin n, ∑ g : Fin F, (p₁ f * B f k) * (p₂ g * B g k) :=
          Finset.sum_comm
    _ = ∑ f : Fin F, ∑ g : Fin F, ∑ k : Fin n, (p₁ f * B f k) * (p₂ g * B g k) := by
          refine Finset.sum_congr rfl fun f _ => Finset.sum_comm
    _ = ∑ f : Fin F, ∑ g : Fin F, p₁ f * p₂ g * (∑ k : Fin n, B f k * B g k) := by
          refine Finset.sum_congr rfl fun f _ => Finset.sum_congr rfl fun g _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => by ring

/-- Exact held-out pair swap statistic from `RelationEmbedding::swaps`
    (`rust/src/composition.rs:223-228`). -/
def relationSwapScore {n : ℕ} (zᵢ zⱼ wᵢ wⱼ : Fin n → ℝ) : ℝ :=
  ∑ k : Fin n, (zᵢ k - zⱼ k) * (wᵢ k - wⱼ k)

/-- **Exact Swap-Difference Identity:** comparing correct `(i↔i, j↔j)` vs. crossed `(i↔j, j↔i)`
    pairings equals `(⟨zᵢ, wᵢ⟩ + ⟨zⱼ, wⱼ⟩) - (⟨zᵢ, wⱼ⟩ + ⟨zⱼ, wᵢ⟩)`. -/
theorem relation_swap_difference_identity {n : ℕ} (zᵢ zⱼ wᵢ wⱼ : Fin n → ℝ) :
    relationSwapScore zᵢ zⱼ wᵢ wⱼ =
      ((∑ k : Fin n, zᵢ k * wᵢ k) + (∑ k : Fin n, zⱼ k * wⱼ k)) -
        ((∑ k : Fin n, zᵢ k * wⱼ k) + (∑ k : Fin n, zⱼ k * wᵢ k)) := by
  unfold relationSwapScore
  have hterm : ∀ k : Fin n,
      (zᵢ k - zⱼ k) * (wᵢ k - wⱼ k) =
        (zᵢ k * wᵢ k + zⱼ k * wⱼ k) - (zᵢ k * wⱼ k + zⱼ k * wᵢ k) := fun k => by ring
  simp_rw [hterm]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]

/-- Swapping `(i, j)` in one view negates the swap statistic identically. -/
theorem relation_swap_antisymmetric {n : ℕ} (zᵢ zⱼ wᵢ wⱼ : Fin n → ℝ) :
    relationSwapScore zᵢ zⱼ wⱼ wᵢ = -relationSwapScore zᵢ zⱼ wᵢ wⱼ := by
  unfold relationSwapScore
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun k _ => by ring

/-- Identical views always produce a non-negative swap statistic (`∑ (zᵢ - zⱼ)^2 ≥ 0`). -/
theorem relation_swap_self_nonneg {n : ℕ} (zᵢ zⱼ : Fin n → ℝ) :
    0 ≤ relationSwapScore zᵢ zⱼ zᵢ zⱼ := by
  unfold relationSwapScore
  exact Finset.sum_nonneg fun k _ => mul_self_nonneg (zᵢ k - zⱼ k)

/-- Bundled **zero-axiom** certification of `DecisionAudit`, `owl:disjointWith`, and
    `RelationEncoder` disjoint-fold isolation. -/
theorem alignment_laws_zero_axiom :
    (∀ {O P D : Type*} (S : O → Prop) (proj : O → P) (req : O → D) (w : DecisionWitness O P D),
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
        trainProfilePrefix p₁ n = trainProfilePrefix p₂ n) :=
  ⟨fun S proj req w hw => decision_witness_refutes_factorization S proj req w hw,
   fun witness sc req p ex h => decision_audit_partial_support_never_preserves witness sc req p ex h,
   fun w sc req p ex => decision_audit_collision_survives_partial_support w sc req p ex,
   fun raw a b => owl_disjoint_sym_symmetric raw a b,
   fun n p₁ p₂ h => relation_query_zero_training_leakage n p₁ p₂ h⟩

end TailFlow
