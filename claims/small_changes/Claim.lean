import Model.SmallChanges
import Mathlib.Basic.Real.Basic

open ComputeProofs SmallChanges Matrix

/-- The program that keeps the old memory and a list of changes gives the same answers as the one
that rewrites the memory for every token: every reading made along the way, the memory at the end,
and any later reading `q` of it. What a token writes may depend on everything read so far. -/
def Claim : Prop :=
  ∀ (m n : ℕ) (p : Program ℝ (Fin m) (Fin n)) (t : ℕ),
    (plain p t).2 = (short p t).2 ∧ (plain p t).1 = finalMemory p t ∧
      ∀ q, (plain p t).1 *ᵥ q = shortReading p.old p.fade (short p t).1 p.row t q
