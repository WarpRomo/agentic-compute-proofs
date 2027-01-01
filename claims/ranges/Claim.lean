import Model.RoundedKernels

open ComputeProofs Rounding

/-- The range and the size that `limits` finds are right for the exact value of every program. -/
def Claim : Prop :=
  ∀ (g : Given) (p : Program) (at_ : ℕ → ℕ), Fits g p at_ → (limits p).isSome →
    lowOf p ≤ exact g p at_ ∧ exact g p at_ ≤ highOf p ∧ |exact g p at_| ≤ size g p at_ ∧ size g p at_ ≤ Rounding.sizeOf p
