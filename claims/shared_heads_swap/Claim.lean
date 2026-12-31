import Model.Loops

open ComputeProofs Loops

/-- Whenever the swap is allowed, the graph with the new loop numbers works out exactly the same
results in the same order, if its loops run in the order in which the graph lists them. -/
def Claim : Prop :=
  ∀ (swaps : List (ℕ × ℕ)) (g new : Graph), swap swaps g = some new →
    ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
      run m known place new = run m known place g
