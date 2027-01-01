import Model.RoundedKernels

open ComputeProofs Rounding

/-- What `softmax` says is known is true, for any programs that make the scores and values, and any number of keys
from 1 to `n`: the weights add up to at least 1, and the answer is never further from 0 than the values can be. -/
def Claim : Prop :=
  ∀ (r e s : Rule) (loop n deep : ℕ) (score value : Program) (g : Given) (at_ : ℕ → ℕ),
    0 < g.count loop → g.count loop ≤ n →
    (∀ i < g.count loop, Fits g score (Function.update at_ loop i)) →
    (∀ i < g.count loop, Fits g value (Function.update at_ loop i)) →
    (limits score).isSome → (limits value).isSome →
    Fits g (softmax r e s loop n deep score value) at_
