import Claim
import Model.Tools

open ComputeProofs Masked

/-- A NaN score, then a hidden key. The hidden key's minus infinity replaces the NaN. -/
theorem broken : ¬ Claim := by
  intro h
  have h := h [⟨false, .nan, [], []⟩, ⟨true, .nan, [], []⟩] (fun k => !k.hidden) (by
    intro k hk hn
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl
    · simp at hn
    · simp)
  simp [Chip.maximumRight, Chip.score, Chip.max, exact, Num.less] at h
