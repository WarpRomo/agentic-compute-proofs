import Model.Loops

open ComputeProofs Loops

/-- Whenever the split changes a graph, the new graph works out exactly the same results in the same
order: for every graph, every choice of loops to split, every meaning of the operations, and whatever
the unknown lengths turn out to be. -/
def Claim : Prop :=
  ∀ (cuts : List (ℕ × ℕ × ℕ)) (g new : Graph), pass cuts g = some new →
    ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
      run m known place new = run m known place g
