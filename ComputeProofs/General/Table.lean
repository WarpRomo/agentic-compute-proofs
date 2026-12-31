import Model.Table
import Mathlib.Tactic.Ring

/-!
# A table that fades and gets small changes

Recurrent attention keeps a table. Every token fades it and adds a column times a row:

    table (t + 1) = fade t * table t + column t * row t

This file proves what the table looks like after `t` tokens, and what reading it gives, without
ever building the tables in between. Nothing here belongs to one project.

`R` is any commutative ring, for example the real numbers. It is **not** 16-bit or 32-bit floats:
those round, and rounding breaks the rules used here.
-/

open Matrix Finset

namespace ComputeProofs

variable {R m n : Type*} [CommRing R]

@[simp] lemma left_self (fade : ℕ → R) (t : ℕ) : left fade t t = 1 := by simp [left]

lemma left_succ (fade : ℕ → R) {s t : ℕ} (h : s ≤ t) :
    left fade s (t + 1) = fade t * left fade s t := by
  rw [left, prod_Ico_succ_top h, mul_comm, left]

/-- After `t` tokens the table is the faded old table plus a list of faded changes. -/
theorem table_eq (old : Matrix m n R) (fade : ℕ → R) (column : ℕ → m → R) (row : ℕ → n → R)
    (t : ℕ) :
    table old fade column row t =
      left fade 0 t • old +
        ∑ s ∈ range t, left fade (s + 1) t • vecMulVec (column s) (row s) := by
  induction t with
  | zero => simp [table]
  | succ t ih =>
    rw [table, ih, sum_range_succ, left_self, one_smul, left_succ fade (Nat.zero_le t), smul_add,
      smul_smul, smul_sum, ← add_assoc]
    congr 2
    refine sum_congr rfl fun s hs => ?_
    rw [smul_smul, left_succ fade (mem_range.1 hs)]

/-- Reading the table (`sum (table * q)` along every row) gives the same as the short way. -/
theorem reading_eq [Fintype n] (old : Matrix m n R) (fade : ℕ → R) (column : ℕ → m → R)
    (row : ℕ → n → R) (t : ℕ) (q : n → R) :
    table old fade column row t *ᵥ q = shortReading old fade column row t q := by
  rw [table_eq, shortReading, add_mulVec, smul_mulVec, sum_mulVec]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  rw [smul_mulVec, vecMulVec_mulVec, mul_smul]
  congr 1
  ext i
  simp [mul_comm]

end ComputeProofs
