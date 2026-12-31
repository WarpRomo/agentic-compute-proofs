import ComputeProofs.General.Table
import Model.SmallChanges

/-!
# `small_changes`: old memory plus a list of changes

The pass `small_changes` in agentic-attention replaces a program that rewrites a memory table for
every token by one that keeps the old table and a short list of changes.

The catch: what a token writes can depend on what it and earlier tokens read. So it isn't enough
that one table is equal to one formula. Here are both programs, token by token, each using its own
earlier answers, and a proof that all their answers are the same.
-/

open Matrix Finset

namespace ComputeProofs.SmallChanges

variable {R m n : Type*} [CommRing R] [Fintype n]

/-- Both programs read the same, and the memory made at the end is the plain program's memory. -/
theorem same (p : Program R m n) (t : ℕ) :
    (plain p t).2 = (short p t).2 ∧ (plain p t).1 = finalMemory p t := by
  induction t with
  | zero => simp [plain, short, finalMemory]
  | succ t ih =>
    obtain ⟨readings, memory⟩ := ih
    have faded : p.fade t • (plain p t).1 = left p.fade 0 (t + 1) • p.old +
        ∑ s ∈ range t, left p.fade (s + 1) (t + 1) •
          vecMulVec ((short p t).1 s) (p.row s) := by
      rw [memory, finalMemory, smul_add, smul_smul, smul_sum, left_succ _ (Nat.zero_le t)]
      congr 1
      refine sum_congr rfl fun s hs => ?_
      rw [smul_smul, left_succ _ (mem_range.1 hs)]
    have reading : (p.fade t • (plain p t).1) *ᵥ p.ask t =
        left p.fade 0 (t + 1) • (p.old *ᵥ p.ask t) +
          ∑ s ∈ range t, (left p.fade (s + 1) (t + 1) * (p.row s ⬝ᵥ p.ask t)) •
            (short p t).1 s := by
      rw [faded, add_mulVec, smul_mulVec, sum_mulVec]
      congr 1
      refine sum_congr rfl fun s _ => ?_
      ext i
      simp [smul_mulVec, vecMulVec_mulVec, mul_assoc]
    have all : (plain p (t + 1)).2 = (short p (t + 1)).2 := by
      simp only [plain, short, reading, readings]
    refine ⟨all, ?_⟩
    have last : (plain p (t + 1)).1 = p.fade t • (plain p t).1 +
        vecMulVec (p.column t (plain p (t + 1)).2) (p.row t) := rfl
    rw [last, all, faded, finalMemory, sum_range_succ, left_self, one_smul, ← add_assoc]
    congr 1
    · congr 1
      refine sum_congr rfl fun s hs => ?_
      have : s ≠ t := (mem_range.1 hs).ne
      simp [short, note, this]
    · simp [short, note]

/-- **Main result.** Whatever is read from the memory after `t` tokens, with any row `q`, the short
way gives the same answer: old memory times `q`, plus a few products of short vectors. -/
theorem later_reading (p : Program R m n) (t : ℕ) (q : n → R) :
    (plain p t).1 *ᵥ q = shortReading p.old p.fade (short p t).1 p.row t q := by
  rw [(same p t).2, finalMemory, ← table_eq, reading_eq]

end ComputeProofs.SmallChanges
