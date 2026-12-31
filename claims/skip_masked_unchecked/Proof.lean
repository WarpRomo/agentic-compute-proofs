import Claim
import Model.Tools

open ComputeProofs Masked

/-- A hidden key whose weight, 0, is multiplied with infinity. -/
noncomputable def badKey : Key Num := ⟨true, .real 0, [], [.mul .inf]⟩

theorem zero_mul_inf : Num.mul (.real 0) .inf = .nan := by
  simp [Num.mul, Num.infTimes]

theorem sum_bad : exact.sum [badKey] = .nan := by
  change Num.add (.real 0) (Num.mul (.real 0) .inf) = .nan
  rw [zero_mul_inf]
  rfl

theorem broken : ¬ Claim := by
  intro h
  have h1 := h [badKey] (fun _ => false)
    (by
      intro k hk _
      rw [List.mem_singleton.mp hk]
      exact ⟨rfl, fun s hs => nomatch hs⟩)
    (by
      intro k hk s hs
      rw [List.mem_singleton.mp hk] at hs
      exact ⟨.inf, List.mem_singleton.mp hs⟩)
  rw [sum_bad] at h1
  have h2 : Num.real 0 = Num.nan := h1
  cases h2
