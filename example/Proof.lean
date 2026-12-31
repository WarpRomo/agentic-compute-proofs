import Claim

theorem proof : Claim := by
  intro m n old c₁ c₂ r₁ r₂ q
  ext i
  simp [Matrix.add_mulVec, Matrix.vecMulVec_mulVec, mul_comm]
