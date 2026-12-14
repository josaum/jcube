/-!
An order-theoretic check of the two-domain selection rule on integer scores.
It does not model the floating-point optimizer, sampling, or language quality.
-/
namespace MixedSelection

theorem worst_below_baseline (chat prose baseline : Int)
    (h : max chat prose < baseline) : chat < baseline ∧ prose < baseline := by
  exact ⟨Int.lt_of_le_of_lt (Int.le_max_left chat prose) h,
         Int.lt_of_le_of_lt (Int.le_max_right chat prose) h⟩

theorem baseline_is_available (baseline : Int) : max baseline baseline = baseline := by
  exact Int.max_self baseline

#print axioms worst_below_baseline
#print axioms baseline_is_available
end MixedSelection
