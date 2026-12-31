import Model.Loops

open ComputeProofs Loops

/-- Putting the same loops inside each other in another order gives the same results, each exactly as
often, but maybe in another order. No two of the loops may have the same number. -/
def Claim : Prop :=
  ∀ (loops others : List (ℕ × Length)) (body : Graph),
    (loops.map Prod.fst).Nodup → others.Perm loops →
      ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
        (run m known place (nest others body)).Perm (run m known place (nest loops body))
