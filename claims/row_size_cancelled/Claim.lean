import Model.RoundedKernels

open ComputeProofs Rounding

/-- Dividing a row by its largest number first gives the same size. And what `scaledRowSize` says is known is
true, for any program that makes the row, and exactly `n` numbers. -/
def Claim : Prop :=
  ∀ (r s : Rule) (loop n deep : ℕ) (least : ℚ) (x : Program) (g : Given) (at_ : ℕ → ℕ),
    0 < n → g.count loop = n → 0 < least →
    (∀ i < n, Fits g x (Function.update at_ loop i)) → (limits x).isSome →
    Fits g (scaledRowSize r s loop n deep least x) at_ ∧
    exact g (scaledRowSize r s loop n deep least x) at_ = exact g (rowSize r s loop n deep least x) at_
