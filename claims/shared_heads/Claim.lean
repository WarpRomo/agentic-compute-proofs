import Model.Loops

open ComputeProofs Loops

/-- Whenever the pass changes a graph, the new graph works out exactly the same results in the same
order: for every graph, every choice of loops to split, and every meaning of the operations. -/
def Claim : Prop :=
  ∀ (cuts : List (ℕ × ℕ × ℕ)) (g new : Graph), pass cuts g = some new →
    ∀ (V : Type) (m : Meaning V) (place : ℕ → ℤ), run m place new = run m place g
