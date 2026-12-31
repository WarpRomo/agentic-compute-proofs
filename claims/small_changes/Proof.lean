import Claim
import Model.Tools

open ComputeProofs SmallChanges Matrix Finset

theorem left_succ (f : ℕ → ℝ) {s t : ℕ} (h : s ≤ t) : left f s (t + 1) = f t * left f s t := by
  unfold left
  rw [Finset.prod_Ico_succ_top h, mul_comm]

theorem left_self (f : ℕ → ℝ) (t : ℕ) : left f t t = 1 := by
  simp [left]

/-- Reading the final memory is the short reading. -/
theorem read_final {m n : ℕ} (p : Program ℝ (Fin m) (Fin n)) (t : ℕ) (q : Fin n → ℝ) :
    finalMemory p t *ᵥ q = shortReading p.old p.fade (short p t).1 p.row t q := by
  unfold finalMemory shortReading
  rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.sum_mulVec]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Matrix.smul_mulVec, Matrix.vecMulVec_mulVec]
  ext i
  simp
  ring

/-- The reading `short` makes at token `t` is the reading of the faded final memory. -/
theorem read_faded {m n : ℕ} (p : Program ℝ (Fin m) (Fin n)) (t : ℕ) (q : Fin n → ℝ) :
    (p.fade t • finalMemory p t) *ᵥ q = left p.fade 0 (t + 1) • (p.old *ᵥ q) +
      ∑ s ∈ range t, (left p.fade (s + 1) (t + 1) * (p.row s ⬝ᵥ q)) • (short p t).1 s := by
  rw [Matrix.smul_mulVec, read_final, shortReading, smul_add, Finset.smul_sum, smul_smul,
    left_succ _ (Nat.zero_le t)]
  congr 1
  refine Finset.sum_congr rfl fun s hs => ?_
  rw [smul_smul, left_succ _ (Finset.mem_range.mp hs), mul_assoc]

/-- The final memory follows the same step as the plain program. -/
theorem final_succ {m n : ℕ} (p : Program ℝ (Fin m) (Fin n)) (t : ℕ) :
    finalMemory p (t + 1) =
      p.fade t • finalMemory p t + vecMulVec ((short p (t + 1)).1 t) (p.row t) := by
  unfold finalMemory
  rw [Finset.sum_range_succ, left_self, one_smul, smul_add, Finset.smul_sum, smul_smul,
    left_succ _ (Nat.zero_le t), ← add_assoc]
  congr 2
  refine Finset.sum_congr rfl fun s hs => ?_
  have hs := Finset.mem_range.mp hs
  have h : (short p (t + 1)).1 s = (short p t).1 s := by
    simp [short, note, hs.ne]
  rw [smul_smul, left_succ _ hs, h]

theorem same {m n : ℕ} (p : Program ℝ (Fin m) (Fin n)) (t : ℕ) :
    (plain p t).2 = (short p t).2 ∧ (plain p t).1 = finalMemory p t := by
  induction t with
  | zero => simp [plain, short, finalMemory, left]
  | succ t ih =>
    obtain ⟨h2, h1⟩ := ih
    have r : (plain p (t + 1)).2 = (short p (t + 1)).2 := by
      simp only [plain, short]
      rw [h1, h2, read_faded]
    refine ⟨r, ?_⟩
    have c : (short p (t + 1)).1 t = p.column t (short p (t + 1)).2 := by
      simp [short, note]
    rw [final_succ, c, ← r, ← h1]
    rfl

theorem proof : Claim := by
  intro m n p t
  obtain ⟨h2, h1⟩ := same p t
  exact ⟨h2, h1, fun q => by rw [h1, read_final]⟩
