import Claim
import Model.Tools

open ComputeProofs SmallChanges Matrix Finset

/-- A memory with one number, 1 at the start. Every token doubles it, reads it, and adds what it read plus 1. -/
def program : Program ℝ (Fin 1) (Fin 1) where
  old := !![1]
  fade _ := 2
  ask _ _ := 1
  row _ _ := 1
  column t readings i := readings t i + 1

/-- The claim has no conditions. Here the two tokens read 2 and 10, so what is written depends on what was read, and the
memory is 21 at the end. -/
theorem not_empty :
    (plain program 2).2 0 0 = 2 ∧ (plain program 2).2 1 0 = 10 ∧ (plain program 2).1 0 0 = 21 := by
  norm_num [plain, program, note, mulVec, dotProduct, vecMulVec]

/-- Wrong: in the memory at the end, a change is also faded by the token that wrote it. -/
def wrongMemory {m n : ℕ} (p : Program ℝ (Fin m) (Fin n)) (t : ℕ) : Matrix (Fin m) (Fin n) ℝ :=
  left p.fade 0 t • p.old + ∑ s ∈ range t, left p.fade s t • vecMulVec ((short p t).1 s) (p.row s)

def WrongClaim : Prop :=
  ∀ (m n : ℕ) (p : Program ℝ (Fin m) (Fin n)) (t : ℕ),
    (plain p t).2 = (short p t).2 ∧ (plain p t).1 = wrongMemory p t ∧
      ∀ q, (plain p t).1 *ᵥ q = shortReading p.old p.fade (short p t).1 p.row t q

/-- After one token the memory is 2 * 1 + 3, and it says 2 * 1 + 2 * 3. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := congrFun (congrFun (h 1 1 program 1).2.1 0) 0
  norm_num [plain, short, wrongMemory, program, note, left, mulVec, dotProduct, vecMulVec] at h
