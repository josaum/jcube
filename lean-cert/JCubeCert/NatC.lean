/-!
  # ZeroAxiom.NatC — Shared Constructive Zero-Axiom Natural Arithmetic & Partitioning

  Zero-import, zero-Mathlib, **zero-axiom** (`0 propext`, `0 Classical.choice`,
  `0 Quot.sound`, `0 Lean.ofReduceBool`, no unfinished proofs) core library shared across:
  - `sedenion-opt` (`SedenionCert.Core.NatC`)
  - `olaya` (`OlayaAxioms.NatC`)
  - `jcube` (`JCubeCert.NatC`)

  Avoids stdlib lemmas that silently pull classical axioms (`Nat.div_eq`, `Nat.mod_eq`,
  `Nat.div_le_div_right`, `Nat.add_left_cancel`, `Nat.pow`, `Nat.testBit`, `omega`).
-/

namespace ZeroAxiom.NatC

-- ===========================================================================
-- 1. Constructive Subtraction & Cancellation
-- ===========================================================================

theorem nat_sub_add_cancel : ∀ {a b : Nat}, b ≤ a → (a - b) + b = a
  | a, 0, _ => rfl
  | 0, _ + 1, h => absurd h (Nat.not_succ_le_zero _)
  | a + 1, b + 1, h => by
    have h' : b ≤ a := Nat.le_of_succ_le_succ h
    rw [Nat.succ_sub_succ_eq_sub, Nat.add_succ]
    exact congrArg Nat.succ (nat_sub_add_cancel h')

theorem nat_add_sub_cancel (a b : Nat) : (a + b) - b = a := by
  induction b with
  | zero => rfl
  | succ b ih =>
    rw [Nat.add_succ, Nat.succ_sub_succ_eq_sub]
    exact ih

theorem nat_sub_eq_zero : ∀ {a b : Nat}, a ≤ b → a - b = 0
  | 0, _, _ => Nat.zero_sub _
  | _ + 1, 0, h => absurd h (Nat.not_succ_le_zero _)
  | a + 1, b + 1, h => by
    rw [Nat.succ_sub_succ_eq_sub]
    exact nat_sub_eq_zero (Nat.le_of_succ_le_succ h)

theorem nat_add_left_cancel : ∀ {k a b : Nat}, k + a = k + b → a = b
  | 0, _, _, h => by rw [Nat.zero_add, Nat.zero_add] at h; exact h
  | k + 1, a, b, h => by
    rw [Nat.succ_add, Nat.succ_add] at h
    exact nat_add_left_cancel (Nat.succ.inj h)

theorem nat_mul_assoc (a b c : Nat) : (a * b) * c = a * (b * c) := by
  induction c with
  | zero => rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero]
  | succ c ih => rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_add, ih]

-- ===========================================================================
-- 2. Constructive Euclidean Division (`cDiv`, `cMod`)
-- ===========================================================================

/-- Structural subtraction helper returning `(q, r)` with `a = b * q + r` and `r < b`. -/
def cDivModAux : Nat → Nat → Nat → Nat → Nat × Nat
  | 0, _, _, acc => (acc, 0)
  | fuel + 1, a, b, acc =>
    if a < b then (acc, a)
    else cDivModAux fuel (a - b) b (acc + 1)

def cDiv (a b : Nat) : Nat := (cDivModAux (a + 1) a b 0).1
def cMod (a b : Nat) : Nat := (cDivModAux (a + 1) a b 0).2

private theorem cDivModAux_spec :
    ∀ (fuel a b acc : Nat), 0 < b → a < fuel →
      b * (cDivModAux fuel a b acc).1 + (cDivModAux fuel a b acc).2 = b * acc + a ∧
      (cDivModAux fuel a b acc).2 < b
  | 0, a, _, _, _, ha => absurd ha (Nat.not_lt_zero a)
  | fuel + 1, a, b, acc, hb, ha => by
    have hstep : cDivModAux (fuel + 1) a b acc =
        if a < b then (acc, a) else cDivModAux fuel (a - b) b (acc + 1) := rfl
    rw [hstep]
    split
    next hlt =>
      exact ⟨rfl, hlt⟩
    next hlt =>
      have hba : b ≤ a := Nat.le_of_not_lt hlt
      have hapos : 0 < a := Nat.lt_of_lt_of_le hb hba
      have hdec : a - b < fuel := by
        have hlt_sub : a - b < a := Nat.sub_lt hapos hb
        exact Nat.lt_of_lt_of_le hlt_sub (Nat.le_of_lt_succ ha)
      have ⟨heq, hrem⟩ := cDivModAux_spec fuel (a - b) b (acc + 1) hb hdec
      refine ⟨?_, hrem⟩
      calc
        b * (cDivModAux fuel (a - b) b (acc + 1)).1 +
          (cDivModAux fuel (a - b) b (acc + 1)).2
          = b * (acc + 1) + (a - b) := heq
        _ = (b * acc + b) + (a - b) := by rw [Nat.mul_succ]
        _ = b * acc + ((a - b) + b) := by rw [Nat.add_assoc, Nat.add_comm b (a - b)]
        _ = b * acc + a := by rw [nat_sub_add_cancel hba]

theorem cDivMod_spec (a b : Nat) (hb : 0 < b) :
    b * cDiv a b + cMod a b = a ∧ cMod a b < b := by
  unfold cDiv cMod
  have ⟨heq, hrem⟩ := cDivModAux_spec (a + 1) a b 0 hb (Nat.lt_succ_self a)
  rw [Nat.mul_zero, Nat.zero_add] at heq
  exact ⟨heq, hrem⟩

theorem eucl_unique {a b q1 r1 q2 r2 : Nat}
    (h1 : b * q1 + r1 = a) (hr1 : r1 < b)
    (h2 : b * q2 + r2 = a) (hr2 : r2 < b) : q1 = q2 ∧ r1 = r2 := by
  match Nat.lt_trichotomy q1 q2 with
  | Or.inl hlt =>
    have hstep : b * (q1 + 1) ≤ b * q2 := Nat.mul_le_mul_left b hlt
    rw [Nat.mul_succ] at hstep
    have : a < a := by
      calc
        a = b * q1 + r1 := h1.symm
        _ < b * q1 + b := Nat.add_lt_add_left hr1 (b * q1)
        _ ≤ b * q2 := hstep
        _ ≤ b * q2 + r2 := Nat.le_add_right _ _
        _ = a := h2
    exact absurd this (Nat.lt_irrefl a)
  | Or.inr (Or.inl hq) =>
    subst hq
    have hr : r1 = r2 := nat_add_left_cancel (h1.trans h2.symm)
    exact ⟨rfl, hr⟩
  | Or.inr (Or.inr hgt) =>
    have hstep : b * (q2 + 1) ≤ b * q1 := Nat.mul_le_mul_left b hgt
    rw [Nat.mul_succ] at hstep
    have : a < a := by
      calc
        a = b * q2 + r2 := h2.symm
        _ < b * q2 + b := Nat.add_lt_add_left hr2 (b * q2)
        _ ≤ b * q1 := hstep
        _ ≤ b * q1 + r1 := Nat.le_add_right _ _
        _ = a := h1
    exact absurd this (Nat.lt_irrefl a)

theorem cDiv_mono {a1 a2 b : Nat} (hb : 0 < b) (h : a1 ≤ a2) :
    cDiv a1 b ≤ cDiv a2 b := by
  have ⟨e1, r1⟩ := cDivMod_spec a1 b hb
  have ⟨e2, r2⟩ := cDivMod_spec a2 b hb
  match Nat.lt_or_ge (cDiv a1 b) (cDiv a2 b + 1) with
  | Or.inl hlt => exact Nat.le_of_lt_succ hlt
  | Or.inr hge =>
    have hs : b * (cDiv a2 b + 1) ≤ b * cDiv a1 b := Nat.mul_le_mul_left b hge
    rw [Nat.mul_succ] at hs
    have hbad : a2 < a1 := by
      calc
        a2 = b * cDiv a2 b + cMod a2 b := e2.symm
        _ < b * cDiv a2 b + b := Nat.add_lt_add_left r2 _
        _ ≤ b * cDiv a1 b := hs
        _ ≤ b * cDiv a1 b + cMod a1 b := Nat.le_add_right _ _
        _ = a1 := e1
    exact absurd (Nat.lt_of_lt_of_le hbad h) (Nat.lt_irrefl a2)

theorem cDiv_mul_cancel (a b : Nat) (hb : 0 < b) : cDiv (a * b) b = a := by
  have ⟨e, r⟩ := cDivMod_spec (a * b) b hb
  have h0 : b * a + 0 = a * b := by rw [Nat.add_zero, Nat.mul_comm]
  exact (eucl_unique e r h0 hb).1

theorem cDiv_mul_cancel_left (b a : Nat) (hb : 0 < b) : cDiv (b * a) b = a := by
  rw [Nat.mul_comm]; exact cDiv_mul_cancel a b hb

theorem cDiv_lt_of_lt_mul {a b c : Nat} (hb : 0 < b) (h : a < b * c) : cDiv a b < c := by
  have ⟨e, _⟩ := cDivMod_spec a b hb
  match Nat.lt_or_ge (cDiv a b) c with
  | Or.inl hlt => exact hlt
  | Or.inr hge =>
    have h1 : b * c ≤ b * cDiv a b := Nat.mul_le_mul_left b hge
    have h2 : b * cDiv a b ≤ a := by
      calc
        b * cDiv a b ≤ b * cDiv a b + cMod a b := Nat.le_add_right _ _
        _ = a := e
    exact absurd (Nat.lt_of_le_of_lt (Nat.le_trans h1 h2) h) (Nat.lt_irrefl _)

theorem cDiv_le_of_mul_le {a b c : Nat} (hb : 0 < b) (h : b * c ≤ a) : c ≤ cDiv a b := by
  have h1 := cDiv_mono hb h
  rw [cDiv_mul_cancel_left b c hb] at h1
  exact h1

theorem cMul_cDiv_le (a b : Nat) (hb : 0 < b) : b * cDiv a b ≤ a := by
  have ⟨e, _⟩ := cDivMod_spec a b hb
  calc
    b * cDiv a b ≤ b * cDiv a b + cMod a b := Nat.le_add_right _ _
    _ = a := e

theorem cDiv_eq_zero_of_lt {a b : Nat} (h : a < b) : cDiv a b = 0 := by
  have hb : 0 < b := Nat.lt_of_le_of_lt (Nat.zero_le a) h
  have ⟨e, r⟩ := cDivMod_spec a b hb
  have h0 : b * 0 + a = a := by rw [Nat.mul_zero, Nat.zero_add]
  exact (eucl_unique e r h0 h).1

-- ===========================================================================
-- 3. Constructive Powers of Two & Bit Extraction
-- ===========================================================================

def pow2 : Nat → Nat
  | 0 => 1
  | k + 1 => pow2 k + pow2 k

/-- Extract bit `target` of `x` in `rem` MSB-down subtraction steps (`O(rem)`, zero axioms). -/
def testBitDown : (rem : Nat) → Nat → Nat → Bool
  | 0, x, 0 => x == 1
  | 0, _, _ + 1 => false
  | b + 1, x, target =>
    let p := pow2 (b + 1)
    let x' := if p ≤ x then x - p else x
    if target == b + 1 then p ≤ x else testBitDown b x' target

-- ===========================================================================
-- 4. Constructive List Sums & Fixed-Point Error Bracketing
-- ===========================================================================

def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

theorem sumNat_bound (xs : List Nat) (M : Nat) (h : ∀ x ∈ xs, x ≤ M) :
    sumNat xs ≤ xs.length * M := by
  induction xs with
  | nil =>
    show 0 ≤ 0 * M
    rw [Nat.zero_mul]
    exact Nat.le_refl 0
  | cons x rest ih =>
    have hx : x ≤ M := h x (List.Mem.head rest)
    have hr : sumNat rest ≤ rest.length * M := ih (fun y hy => h y (List.Mem.tail x hy))
    show x + sumNat rest ≤ (rest.length + 1) * M
    rw [Nat.succ_mul, Nat.add_comm (rest.length * M) M]
    exact Nat.add_le_add hx hr

theorem sumNat_le_of_pointwise :
    ∀ {xs ys : List Nat}, xs.length = ys.length →
      (∀ p ∈ List.zip xs ys, p.1 ≤ p.2) → sumNat xs ≤ sumNat ys
  | [], [], _, _ => Nat.le_refl 0
  | _ :: _, [], h, _ => absurd h (by intro heq; cases heq)
  | [], _ :: _, h, _ => absurd h (by intro heq; cases heq)
  | x :: xs, y :: ys, hlen, hp => by
    have hxy : x ≤ y := hp (x, y) (List.Mem.head _)
    have hrest : sumNat xs ≤ sumNat ys :=
      sumNat_le_of_pointwise (Nat.succ.inj hlen) (fun p hmem => hp p (List.Mem.tail _ hmem))
    exact Nat.add_le_add hxy hrest

/-- Fixed-point symmetric error bracket: `|exact - approx| ≤ err` in `Nat`. -/
def InBracket (exact approx err : Nat) : Prop :=
  exact ≤ approx + err ∧ approx ≤ exact + err

theorem inBracket_refl (x : Nat) : InBracket x x 0 :=
  ⟨Nat.le_refl x, Nat.le_refl x⟩

theorem inBracket_add {a1 b1 e1 a2 b2 e2 : Nat}
    (h1 : InBracket a1 b1 e1) (h2 : InBracket a2 b2 e2) :
    InBracket (a1 + a2) (b1 + b2) (e1 + e2) := by
  constructor
  · have hsum : a1 + a2 ≤ (b1 + e1) + (b2 + e2) := Nat.add_le_add h1.1 h2.1
    calc
      a1 + a2 ≤ (b1 + e1) + (b2 + e2) := hsum
      _ = b1 + (e1 + (b2 + e2)) := Nat.add_assoc b1 e1 (b2 + e2)
      _ = b1 + ((e1 + b2) + e2) := congrArg (fun t => b1 + t) (Nat.add_assoc e1 b2 e2).symm
      _ = b1 + ((b2 + e1) + e2) := congrArg (fun t => b1 + (t + e2)) (Nat.add_comm e1 b2)
      _ = b1 + (b2 + (e1 + e2)) := congrArg (fun t => b1 + t) (Nat.add_assoc b2 e1 e2)
      _ = (b1 + b2) + (e1 + e2) := (Nat.add_assoc b1 b2 (e1 + e2)).symm
  · have hsum : b1 + b2 ≤ (a1 + e1) + (a2 + e2) := Nat.add_le_add h1.2 h2.2
    calc
      b1 + b2 ≤ (a1 + e1) + (a2 + e2) := hsum
      _ = a1 + (e1 + (a2 + e2)) := Nat.add_assoc a1 e1 (a2 + e2)
      _ = a1 + ((e1 + a2) + e2) := congrArg (fun t => a1 + t) (Nat.add_assoc e1 a2 e2).symm
      _ = a1 + ((a2 + e1) + e2) := congrArg (fun t => a1 + (t + e2)) (Nat.add_comm e1 a2)
      _ = a1 + (a2 + (e1 + e2)) := congrArg (fun t => a1 + t) (Nat.add_assoc a2 e1 e2)
      _ = (a1 + a2) + (e1 + e2) := (Nat.add_assoc a1 a2 (e1 + e2)).symm

def sumFst : List (Nat × Nat) → Nat
  | [] => 0
  | p :: ps => p.1 + sumFst ps

def sumSnd : List (Nat × Nat) → Nat
  | [] => 0
  | p :: ps => p.2 + sumSnd ps

def bracketLo (approx err : Nat) : Nat := approx - err
def bracketHi (approx err : Nat) : Nat := approx + err

theorem nat_sub_le_of_le_add (a b c : Nat) (h : a ≤ b + c) : a - c ≤ b := by
  have hzs : ∀ k, 0 - k = 0 := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih => change Nat.pred (0 - k) = 0; rw [ih]; rfl
  have hss : ∀ x k, (x + 1) - (k + 1) = x - k := by
    intro x k
    induction k with
    | zero => rfl
    | succ k ih => change Nat.pred ((x + 1) - (k + 1)) = Nat.pred (x - k); rw [ih]
  induction c generalizing a with
  | zero => exact h
  | succ c ih =>
    cases a with
    | zero => rw [hzs]; exact Nat.zero_le b
    | succ a =>
      rw [hss]
      exact ih a (Nat.le_of_succ_le_succ h)

theorem inBracket_bounds {exact approx err : Nat} (h : InBracket exact approx err) :
    bracketLo approx err ≤ exact ∧ exact ≤ bracketHi approx err :=
  ⟨nat_sub_le_of_le_add approx exact err h.2, h.1⟩

theorem inBracket_mono {a b e1 e2 : Nat} (h : InBracket a b e1) (hle : e1 ≤ e2) :
    InBracket a b e2 :=
  ⟨Nat.le_trans h.1 (Nat.add_le_add_left hle b),
   Nat.le_trans h.2 (Nat.add_le_add_left hle a)⟩

theorem inBracket_symm {a b e : Nat} (h : InBracket a b e) : InBracket b a e :=
  ⟨h.2, h.1⟩

theorem inBracket_trans {a b c e1 e2 : Nat}
    (h1 : InBracket a b e1) (h2 : InBracket b c e2) :
    InBracket a c (e1 + e2) := by
  constructor
  · calc
      a ≤ b + e1 := h1.1
      _ ≤ (c + e2) + e1 := Nat.add_le_add_right h2.1 e1
      _ = c + (e2 + e1) := Nat.add_assoc c e2 e1
      _ = c + (e1 + e2) := congrArg (fun t => c + t) (Nat.add_comm e2 e1)
  · calc
      c ≤ b + e2 := h2.2
      _ ≤ (a + e1) + e2 := Nat.add_le_add_right h1.2 e2
      _ = a + (e1 + e2) := Nat.add_assoc a e1 e2

theorem inBracket_mul_left (k : Nat) {a b e : Nat} (h : InBracket a b e) :
    InBracket (k * a) (k * b) (k * e) := by
  have hma : ∀ x y, k * (x + y) = k * x + k * y := by
    intro x y
    induction y with
    | zero => rfl
    | succ y ih =>
      calc
        k * (x + (y + 1)) = k * (x + y) + k := rfl
        _ = (k * x + k * y) + k := congrArg (fun t => t + k) ih
        _ = k * x + (k * y + k) := Nat.add_assoc _ _ _
  constructor
  · exact Nat.le_trans (Nat.mul_le_mul_left k h.1) (by rw [hma]; exact Nat.le_refl _)
  · exact Nat.le_trans (Nat.mul_le_mul_left k h.2) (by rw [hma]; exact Nat.le_refl _)

theorem inBracket_mul_right (k : Nat) {a b e : Nat} (h : InBracket a b e) :
    InBracket (a * k) (b * k) (e * k) := by
  have h1 := inBracket_mul_left k h
  constructor
  · calc
      a * k = k * a := Nat.mul_comm a k
      _ ≤ k * b + k * e := h1.1
      _ = b * k + e * k := by rw [Nat.mul_comm k b, Nat.mul_comm k e]
  · calc
      b * k = k * b := Nat.mul_comm b k
      _ ≤ k * a + k * e := h1.2
      _ = a * k + e * k := by rw [Nat.mul_comm k a, Nat.mul_comm k e]

theorem inBracket_mul_bilinear {a a' b b' ea eb : Nat}
    (ha : InBracket a a' ea) (hb : InBracket b b' eb) :
    InBracket (a * b) (a' * b') (ea * b + a' * eb) :=
  inBracket_trans (inBracket_mul_right b ha) (inBracket_mul_left a' hb)

theorem inBracket_list_sum (gs : List (Nat × Nat)) (E : Nat)
    (h : ∀ p ∈ gs, InBracket p.1 p.2 E) :
    InBracket (sumFst gs) (sumSnd gs) (gs.length * E) := by
  induction gs with
  | nil =>
    show InBracket 0 0 (0 * E)
    rw [Nat.zero_mul]
    exact inBracket_refl 0
  | cons p rest ih =>
    have hp : InBracket p.1 p.2 E := h p (List.Mem.head rest)
    have hr : InBracket (sumFst rest) (sumSnd rest) (rest.length * E) :=
      ih (fun q hq => h q (List.Mem.tail p hq))
    have hadd := inBracket_add hp hr
    show InBracket (p.1 + sumFst rest) (p.2 + sumSnd rest) ((rest.length + 1) * E)
    rw [Nat.succ_mul, Nat.add_comm (rest.length * E) E]
    exact hadd

-- ===========================================================================
-- 5. Balanced CSR Worker Partition Safety (sedenion-opt / olaya / jcube)
-- ===========================================================================

def workerStart (N W w : Nat) : Nat := cDiv (N * w) W
def workerEnd   (N W w : Nat) : Nat := cDiv (N * (w + 1)) W

theorem csr_partition_bounds (N W w : Nat) (hW : 0 < W) (hw : w < W) :
    workerStart N W w ≤ workerEnd N W w ∧ workerEnd N W w ≤ N := by
  unfold workerStart workerEnd
  constructor
  · exact cDiv_mono hW (Nat.mul_le_mul_left N (Nat.le_succ w))
  · have hle : N * (w + 1) ≤ N * W := Nat.mul_le_mul_left N hw
    calc
      cDiv (N * (w + 1)) W ≤ cDiv (N * W) W := cDiv_mono hW hle
      _ = N := cDiv_mul_cancel N W hW

theorem csr_partition_disjoint (N W w1 w2 : Nat) (hW : 0 < W) (h : w1 < w2) :
    workerEnd N W w1 ≤ workerStart N W w2 := by
  unfold workerEnd workerStart
  exact cDiv_mono hW (Nat.mul_le_mul_left N h)

theorem csr_partition_complete (N W r : Nat) (hW : 0 < W) (hr : r < N) :
    ∃ w, w < W ∧ workerStart N W w ≤ r ∧ r < workerEnd N W w := by
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le r) hr
  have hpos : 0 < (r + 1) * W := Nat.mul_pos (Nat.succ_pos r) hW
  let w := cDiv ((r + 1) * W - 1) N
  have ⟨heq, hrem⟩ := cDivMod_spec ((r + 1) * W - 1) N hN
  refine ⟨w, ?_, ?_, ?_⟩
  · have hlt : (r + 1) * W - 1 < N * W := by
      have hle : (r + 1) * W ≤ N * W := Nat.mul_le_mul_right W hr
      exact Nat.lt_of_lt_of_le (Nat.sub_lt hpos (by decide)) hle
    exact cDiv_lt_of_lt_mul hN hlt
  · unfold workerStart
    have hmul : N * w ≤ (r + 1) * W - 1 := by rw [← heq]; exact Nat.le_add_right _ _
    have hlt : N * w < W * (r + 1) := by
      rw [Nat.mul_comm W (r + 1)]
      exact Nat.lt_of_le_of_lt hmul (Nat.sub_lt hpos (by decide))
    exact Nat.le_of_lt_succ (cDiv_lt_of_lt_mul hW hlt)
  · unfold workerEnd
    have hgt : (r + 1) * W - 1 < N * (w + 1) := by
      have hstep : N * w + cMod ((r + 1) * W - 1) N < N * w + N :=
        Nat.add_lt_add_left hrem (N * w)
      rw [heq, ← Nat.mul_succ] at hstep
      exact hstep
    have hge : W * (r + 1) ≤ N * (w + 1) := by
      rw [Nat.mul_comm W (r + 1)]
      have h1 : ((r + 1) * W - 1) + 1 ≤ N * (w + 1) := Nat.succ_le_of_lt hgt
      rw [nat_sub_add_cancel hpos] at h1
      exact h1
    exact Nat.lt_of_succ_le (cDiv_le_of_mul_le hW hge)

theorem csr_partition_unique (N W r w1 w2 : Nat) (hW : 0 < W)
    (h1 : workerStart N W w1 ≤ r ∧ r < workerEnd N W w1)
    (h2 : workerStart N W w2 ≤ r ∧ r < workerEnd N W w2) :
    w1 = w2 := by
  match Nat.lt_trichotomy w1 w2 with
  | Or.inl hlt =>
    have hd := csr_partition_disjoint N W w1 w2 hW hlt
    exact absurd (Nat.lt_of_lt_of_le h1.2 (Nat.le_trans hd h2.1)) (Nat.lt_irrefl r)
  | Or.inr (Or.inl heq) => exact heq
  | Or.inr (Or.inr hgt) =>
    have hd := csr_partition_disjoint N W w2 w1 hW hgt
    exact absurd (Nat.lt_of_lt_of_le h2.2 (Nat.le_trans hd h1.1)) (Nat.lt_irrefl r)

-- ===========================================================================
-- 6. Tail-Remainder DDP Shard Partition Safety (jcube V6Trainer)
-- ===========================================================================

/-- Matches `start = r * (N // W)` in `jcube`'s `V6Trainer`. -/
def ddpStart (N W r : Nat) : Nat := r * cDiv N W

/-- Matches `end = start + (N // W) if r < W - 1 else N` in `jcube`'s `V6Trainer`. -/
def ddpEnd (N W r : Nat) : Nat :=
  if r + 1 < W then (r + 1) * cDiv N W else N

theorem ddp_partition_bounds (N W r : Nat) (hW : 0 < W) (hr : r < W) :
    ddpStart N W r ≤ ddpEnd N W r ∧ ddpEnd N W r ≤ N := by
  have hWq : W * cDiv N W ≤ N := cMul_cDiv_le N W hW
  unfold ddpStart
  match Nat.decLt (r + 1) W with
  | isTrue hlt =>
    have he : ddpEnd N W r = (r + 1) * cDiv N W := by
      unfold ddpEnd
      cases Nat.decLt (r + 1) W with
      | isTrue _ => rfl
      | isFalse hn => exact absurd hlt hn
    rw [he]
    constructor
    · exact Nat.mul_le_mul_right (cDiv N W) (Nat.le_succ r)
    · have h1 : (r + 1) * cDiv N W ≤ W * cDiv N W := Nat.mul_le_mul_right (cDiv N W) (Nat.le_of_lt hlt)
      exact Nat.le_trans h1 hWq
  | isFalse hge =>
    have he : ddpEnd N W r = N := by
      unfold ddpEnd
      cases Nat.decLt (r + 1) W with
      | isTrue hp => exact absurd hp hge
      | isFalse _ => rfl
    rw [he]
    constructor
    · have h1 : r * cDiv N W ≤ W * cDiv N W := Nat.mul_le_mul_right (cDiv N W) (Nat.le_of_lt hr)
      exact Nat.le_trans h1 hWq
    · exact Nat.le_refl N

theorem ddp_partition_disjoint (N W r1 r2 : Nat) (h : r1 < r2) (hr2 : r2 < W) :
    ddpEnd N W r1 ≤ ddpStart N W r2 := by
  have hlt : r1 + 1 < W := Nat.lt_of_le_of_lt h hr2
  have he : ddpEnd N W r1 = (r1 + 1) * cDiv N W := by
    unfold ddpEnd
    cases Nat.decLt (r1 + 1) W with
    | isTrue _ => rfl
    | isFalse hn => exact absurd hlt hn
  rw [he]
  unfold ddpStart
  exact Nat.mul_le_mul_right (cDiv N W) h

private theorem ddpEnd_of_last {N W : Nat} (hW : 0 < W) :
    ddpEnd N W (W - 1) = N := by
  have hlast : ¬ ((W - 1) + 1 < W) := by
    rw [nat_sub_add_cancel hW]
    exact Nat.lt_irrefl W
  unfold ddpEnd
  cases Nat.decLt ((W - 1) + 1) W with
  | isTrue hp => exact absurd hp hlast
  | isFalse _ => rfl

private theorem ddpEnd_of_lt {N W r : Nat} (hlt : r + 1 < W) :
    ddpEnd N W r = (r + 1) * cDiv N W := by
  unfold ddpEnd
  cases Nat.decLt (r + 1) W with
  | isTrue _ => rfl
  | isFalse hn => exact absurd hlt hn

theorem ddp_partition_complete (N W idx : Nat) (hW : 0 < W) (hidx : idx < N) :
    ∃ r, r < W ∧ ddpStart N W r ≤ idx ∧ idx < ddpEnd N W r := by
  have hlast_lt : W - 1 < W := Nat.sub_lt hW (by decide)
  cases hq : cDiv N W with
  | zero =>
    refine ⟨W - 1, hlast_lt, ?_, ?_⟩
    · unfold ddpStart; rw [hq, Nat.mul_zero]; exact Nat.zero_le idx
    · rw [ddpEnd_of_last hW]; exact hidx
  | succ q' =>
    have hq_pos : 0 < cDiv N W := by rw [hq]; exact Nat.succ_pos q'
    let r0 := cDiv idx (cDiv N W)
    match Nat.lt_or_ge r0 W with
    | Or.inl hr0 =>
      refine ⟨r0, hr0, ?_, ?_⟩
      · unfold ddpStart
        rw [Nat.mul_comm]
        exact cMul_cDiv_le idx (cDiv N W) hq_pos
      · match Nat.decLt (r0 + 1) W with
        | isTrue hlt =>
          rw [ddpEnd_of_lt hlt]
          have ⟨heq, hrem⟩ := cDivMod_spec idx (cDiv N W) hq_pos
          have hstep : cDiv N W * r0 + cMod idx (cDiv N W) < cDiv N W * r0 + cDiv N W :=
            Nat.add_lt_add_left hrem (cDiv N W * r0)
          rw [heq, ← Nat.mul_succ, Nat.mul_comm] at hstep
          exact hstep
        | isFalse hge =>
          have h_eq : r0 = W - 1 := by
            have hle1 : r0 + 1 ≤ W := hr0
            have hle2 : W ≤ r0 + 1 := Nat.le_of_not_lt hge
            have hsum : r0 + 1 = W := Nat.le_antisymm hle1 hle2
            rw [← hsum, nat_add_sub_cancel]
          rw [h_eq, ddpEnd_of_last hW]
          exact hidx
    | Or.inr hge =>
      refine ⟨W - 1, hlast_lt, ?_, ?_⟩
      · unfold ddpStart
        have h1 : (W - 1) * cDiv N W ≤ r0 * cDiv N W :=
          Nat.mul_le_mul_right (cDiv N W) (Nat.le_trans (Nat.le_of_lt hlast_lt) hge)
        have h2 : r0 * cDiv N W ≤ idx := by
          rw [Nat.mul_comm]
          exact cMul_cDiv_le idx (cDiv N W) hq_pos
        exact Nat.le_trans h1 h2
      · rw [ddpEnd_of_last hW]; exact hidx

theorem ddp_partition_unique (N W idx r1 r2 : Nat) (_hW : 0 < W)
    (hr1 : r1 < W) (hr2 : r2 < W)
    (h1 : ddpStart N W r1 ≤ idx ∧ idx < ddpEnd N W r1)
    (h2 : ddpStart N W r2 ≤ idx ∧ idx < ddpEnd N W r2) :
    r1 = r2 := by
  match Nat.lt_trichotomy r1 r2 with
  | Or.inl hlt =>
    have hd := ddp_partition_disjoint N W r1 r2 hlt hr2
    exact absurd (Nat.lt_of_lt_of_le h1.2 (Nat.le_trans hd h2.1)) (Nat.lt_irrefl idx)
  | Or.inr (Or.inl heq) => exact heq
  | Or.inr (Or.inr hgt) =>
    have hd := ddp_partition_disjoint N W r2 r1 hgt hr1
    exact absurd (Nat.lt_of_lt_of_le h2.2 (Nat.le_trans hd h1.1)) (Nat.lt_irrefl idx)

/-- When `total < world_size`, ranks `0..W-2` receive empty slices `[0, 0)` and rank `W-1`
    receives the entire range `[0, total)`. -/
theorem ddp_small_total_tail (N W r : Nat) (_hW : 0 < W) (hNW : N < W) (_hr : r < W) :
    ddpStart N W r = 0 ∧ (if r + 1 < W then ddpEnd N W r = 0 else ddpEnd N W r = N) := by
  have hq0 : cDiv N W = 0 := cDiv_eq_zero_of_lt hNW
  constructor
  · unfold ddpStart; rw [hq0, Nat.mul_zero]
  · cases Nat.decLt (r + 1) W with
    | isTrue hlt =>
      show ddpEnd N W r = 0
      rw [ddpEnd_of_lt hlt, hq0, Nat.mul_zero]
    | isFalse hge =>
      show ddpEnd N W r = N
      unfold ddpEnd
      cases Nat.decLt (r + 1) W with
      | isTrue hp => exact absurd hp hge
      | isFalse _ => rfl

end ZeroAxiom.NatC
