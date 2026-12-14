/-!
Core Lean proofs for the position-local prototype. These results describe a
generic pointwise operator and the two-component product. They do not prove
the causality of the upstream network or floating-point execution.
-/
namespace SedenionJepa

def pointwise {A B C D : Type} (f : A → B → C → D)
    (x : Nat → A) (y : Nat → B) (z : Nat → C) (t : Nat) : D :=
  f (x t) (y t) (z t)

theorem pointwise_no_lookahead {A B C D : Type} (f : A → B → C → D)
    (x x' : Nat → A) (y y' : Nat → B) (z z' : Nat → C) (n : Nat)
    (hx : ∀ t, t < n → x t = x' t)
    (hy : ∀ t, t < n → y t = y' t)
    (hz : ∀ t, t < n → z t = z' t) :
    ∀ t, t < n → pointwise f x y z t = pointwise f x' y' z' t := by
  intro t ht
  simp only [pointwise, hx t ht, hy t ht, hz t ht]

def direct {A : Type} (mul : A → A → A) (a b : A × A) : A × A :=
  (mul a.1 b.1, mul a.2 b.2)

def nested {A : Type} (mul : A → A → A) (q p z : A × A) : A × A :=
  direct mul q (direct mul p z)

theorem first_component_independent {A : Type} (mul : A → A → A)
    (q p z q' p' z' : A × A)
    (hq : q.1 = q'.1) (hp : p.1 = p'.1) (hz : z.1 = z'.1) :
    (nested mul q p z).1 = (nested mul q' p' z').1 := by
  simp only [nested, direct, hq, hp, hz]

theorem second_component_independent {A : Type} (mul : A → A → A)
    (q p z q' p' z' : A × A)
    (hq : q.2 = q'.2) (hp : p.2 = p'.2) (hz : z.2 = z'.2) :
    (nested mul q p z).2 = (nested mul q' p' z').2 := by
  simp only [nested, direct, hq, hp, hz]

/-- The common current state cancels in JCube's current difference residual. -/
theorem shared_reference_cancels (prediction target current : Int) :
    (prediction - current) - (target - current) = prediction - target := by
  omega

#print axioms pointwise_no_lookahead
#print axioms first_component_independent
#print axioms second_component_independent
#print axioms shared_reference_cancels
end SedenionJepa
