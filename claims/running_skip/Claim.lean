import Model.OneKernel

open ComputeProofs OneKernel

/-- Skipping blocks in which every key is hidden and every value is finite gives the same answer,
whatever the other scores and values are. The kernel doesn't have to test the largest score or the
total for infinity and NaN. "The same" doesn't tell 0 from -0, or one NaN from another. -/
def Claim : Prop :=
  ∀ {F : Type} (c : Chip F) (lanes : ℕ) (start : State F) (blocks : List (List (Key F)))
    (runs : List (Key F) → Bool),
    c.finite start.top →
    (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ lanes) →
    (∀ keys ∈ blocks, runs keys = false →
      ∀ k ∈ keys, k.score = c.minusInf ∧ ∀ column, c.finite (k.value column)) →
    ∀ column, c.same (c.answer lanes ((blocks.filter runs).foldl c.step start) column)
      (c.answer lanes (blocks.foldl c.step start) column)
