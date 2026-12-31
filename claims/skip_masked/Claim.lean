import Model.Masked

open ComputeProofs Masked

/-- A pass may leave out hidden keys and get the very same answer, whatever the scores are, if
everything the hidden keys are combined with is finite. `needed` is the pass's choice. It may keep
more keys than it has to. -/
def Claim : Prop :=
  ∀ (F : Type) (c : Chip F) (keys : List (Key F)) (needed : Key F → Bool),
    (∀ k ∈ keys, needed k = false →
      k.hidden = true ∧ (∀ s ∈ k.before, c.fineBefore s) ∧ ∀ s ∈ k.after, c.fineAfter s) →
    c.sum (keys.filter needed) = c.sum keys
