import Model.Masked

open ComputeProofs Masked

/-- A pass may leave out hidden keys when it looks for the row's maximum, whatever the scores are, if
the running maximum is on the right in `(a < b) ? b : a`. -/
def Claim : Prop :=
  ∀ (keys : List (Key Num)) (needed : Key Num → Bool),
    (∀ k ∈ keys, needed k = false → k.hidden = true ∧ ∀ s ∈ k.before, exact.fineBefore s) →
    exact.maximumRight (keys.filter needed) = exact.maximumRight keys
