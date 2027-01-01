import Claim
import Model.Tools

open ComputeProofs Rounding

/-- The row is the single number `max (-2) 0`. Its exact value is 0 but its `size` is 2. With `least = 1` the
largest number is 1, so the `size` after dividing is 2, and the known fact says it is at most 1. -/
theorem broken : ¬ Claim := by
  intro h
  have h1 := h half half 0 1 1 1 (.max (.const (-2)) (.const 0)) ⟨fun _ _ => 0, fun _ => 1⟩ (fun _ => 0)
    (by norm_num) rfl (by norm_num) (fun _ _ => ⟨trivial, trivial⟩) rfl
  have h2 := h1.1
  simp only [scaledRowSize, Fits] at h2
  have h3 := h2.2.1.1.1.2 0 (by norm_num)
  have h4 := h3.2.2.2
  norm_num [size, exact] at h4
