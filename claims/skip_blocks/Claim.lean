import Model.SkipBlocks

open ComputeProofs Blocks Masked SkipBlocks

/-- Skipping every group of blocks that the pass's formula calls masked changes neither the row's
sum nor its maximum, whatever the scores are. For the sum, the pass first looks for an infinity or
NaN in what hidden keys are combined with (`odd`), and skips nothing if there is one. -/
def Claim : Prop :=
  ∀ {F : Type} (c : Chip F) (memory : String → ℤ → Bool) (l : Loops) (mask : Mask)
    (key : ℕ → ℕ → ℕ → Key F),
    (∀ g < l.groups, ∀ i < l.inners, ∀ n < l.lanes,
      mask.fine (l.spot g i n) ∧ (key g i n).hidden = !mask.holds memory (l.spot g i n)) →
    -- the maximum: scores are only scaled and converted before it
    ((∀ g < l.groups, ∀ i < l.inners, ∀ n < l.lanes, (key g i n).hidden →
        ∀ s ∈ (key g i n).before, c.fineBefore s) →
      c.maximum (l.walk (fun g _ => l.needed memory mask g) key) =
        c.maximum (l.walk (fun _ _ => true) key)) ∧
    -- the sum
    ((memory "odd" 0 = false → ∀ g < l.groups, ∀ i < l.inners, ∀ n < l.lanes, (key g i n).hidden →
        (∀ s ∈ (key g i n).before, c.fineBefore s) ∧ ∀ s ∈ (key g i n).after, c.fineAfter s) →
      c.sum (l.walk (fun g _ => l.needed memory (.or mask (.memory "odd" (.num 0))) g) key) =
        c.sum (l.walk (fun _ _ => true) key))
