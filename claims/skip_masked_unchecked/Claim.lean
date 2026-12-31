import Model.Masked

open ComputeProofs Masked

/-- A pass may leave out hidden keys and get the very same answer, whatever the scores are, if what
is added and multiplied before the exp is fine. After the exp there are only multiplications. -/
def Claim : Prop :=
  ∀ (keys : List (Key Num)) (needed : Key Num → Bool),
    (∀ k ∈ keys, needed k = false → k.hidden = true ∧ ∀ s ∈ k.before, exact.fineBefore s) →
    (∀ k ∈ keys, ∀ s ∈ k.after, ∃ a, s = .mul a) →
    exact.sum (keys.filter needed) = exact.sum keys
