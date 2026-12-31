import Model.Blocks

open ComputeProofs Blocks

/-- If `possible` says that a mask can't be `want` anywhere in a block, then it isn't `want` at any
place in the block, for every mask, whatever is in memory. -/
def Claim : Prop :=
  ∀ (memory : String → ℤ → Bool) (block : List ℕ) (want : Bool) (m : Mask) (outside inside : Spot),
    (∀ i, i ∉ block → inside.loop i = outside.loop i) → inside.unknown = outside.unknown →
    m.fine inside →
    (possible block want m).holds memory outside = false → m.holds memory inside ≠ want
