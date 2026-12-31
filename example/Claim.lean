import Model.Tools

/-- Reading a table after two changes doesn't need the changed table. -/
def Claim : Prop :=
  ∀ (m n : ℕ) (old : Matrix (Fin m) (Fin n) ℝ) (c₁ c₂ : Fin m → ℝ) (r₁ r₂ q : Fin n → ℝ),
    (old + Matrix.vecMulVec c₁ r₁ + Matrix.vecMulVec c₂ r₂).mulVec q =
      old.mulVec q + (r₁ ⬝ᵥ q) • c₁ + (r₂ ⬝ᵥ q) • c₂
