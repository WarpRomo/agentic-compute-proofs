import Model.Masked

open ComputeProofs Masked

/-- A pass may leave out hidden keys when it looks for the row's maximum, whatever the scores are, if
the running maximum is on the left in `(a < b) ? b : a`. -/
def Claim : Prop :=
  ∀ (F : Type) (c : Chip F) (keys : List (Key F)) (needed : Key F → Bool),
    (∀ k ∈ keys, needed k = false → k.hidden = true ∧ ∀ s ∈ k.before, c.fineBefore s) →
    c.maximum (keys.filter needed) = c.maximum keys
