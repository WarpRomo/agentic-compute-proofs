import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Option
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# A softmax that turns tiny weights into 0

Some chips replace every softmax weight below a limit by 0. On an Intel laptop NPU, the project
agentic-attention measured the limit `2 ^ (-14)`. How much can an answer change?

This file models only that one effect: weights at or above the limit are exact, and so is
everything else. Real 16-bit rounding comes on top.
-/

open Finset

namespace ComputeProofs

variable {ι : Type*} [Fintype ι]

/-- The weight the chip uses: 0 if it is below the limit. -/
noncomputable def flush (limit w : ℝ) : ℝ := if w < limit then 0 else w

/-- **How wrong a flushed average can be.** With `n` keys and no value larger than `V`, the answer
moves by at most `n * limit * V`. The weights don't even need to add up to 1. -/
theorem flush_error (limit V : ℝ) (w v : ι → ℝ) (weights : ∀ j, 0 ≤ w j)
    (positive : 0 ≤ limit) (values : ∀ j, |v j| ≤ V) :
    |∑ j, w j * v j - ∑ j, flush limit (w j) * v j| ≤ Fintype.card ι * limit * V := by
  rw [← sum_sub_distrib]
  calc _ ≤ ∑ j, |w j * v j - flush limit (w j) * v j| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : ι, limit * V := by
        refine sum_le_sum fun j _ => ?_
        have V0 : 0 ≤ V := (abs_nonneg _).trans (values j)
        unfold flush
        split_ifs with small
        · rw [zero_mul, sub_zero, abs_mul, abs_of_nonneg (weights j)]
          exact mul_le_mul small.le (values j) (abs_nonneg _) positive
        · simpa using mul_nonneg positive V0
    _ = _ := by simp [mul_assoc]

/-- **How many keys are safe.** To stay within `error * V` on the NPU, `error * 2 ^ 14` keys are
always safe. For 1% (0.01) that is 163 keys. -/
theorem safe_keys (error V : ℝ) (w v : ι → ℝ) (weights : ∀ j, 0 ≤ w j)
    (values : ∀ j, |v j| ≤ V) (V0 : 0 ≤ V) (few : (Fintype.card ι : ℝ) ≤ error * 2 ^ 14) :
    |∑ j, w j * v j - ∑ j, flush (1 / 2 ^ 14) (w j) * v j| ≤ error * V := by
  refine (flush_error _ V w v weights (by positivity) values).trans ?_
  refine mul_le_mul_of_nonneg_right ?_ V0
  rw [mul_one_div]
  exact (div_le_iff₀ (by positivity)).2 few

/-- **It can go completely wrong.** With more than `2 ^ 14 = 16384` keys that all matter equally,
every weight is flushed. If all values are 1 the right answer is 1, and the chip says 0. -/
theorem flush_loses_all (n : ℕ) (many : 2 ^ 14 < n) :
    ∑ _j : Fin n, (1 / n : ℝ) * 1 = 1 ∧
      ∑ _j : Fin n, flush (1 / 2 ^ 14) (1 / n : ℝ) * 1 = 0 := by
  have big : (2 ^ 14 : ℝ) < n := by exact_mod_cast many
  have n0 : (n : ℝ) ≠ 0 := (lt_trans (by positivity) big).ne'
  constructor
  · simp [n0]
  · have : (1 / n : ℝ) < 1 / 2 ^ 14 := one_div_lt_one_div_of_lt (by positivity) big
    simp only [flush, this, ite_true, zero_mul, sum_const_zero]

/-- **The bound can't be much better.** One key can take nearly all the weight, while `n` others
each have half the limit. If only those `n` have value 1, the answer `n * limit / 2` becomes 0. So
the bound in `flush_error` is at most about twice too careful. -/
theorem flush_error_is_near (n : ℕ) (limit : ℝ) (positive : 0 < limit)
    (few : n * limit ≤ 1) :
    ∃ w v : Option (Fin n) → ℝ, (∀ j, 0 ≤ w j) ∧ ∑ j, w j = 1 ∧ (∀ j, |v j| ≤ 1) ∧
      |∑ j, w j * v j - ∑ j, flush limit (w j) * v j| = n * limit / 2 := by
  refine ⟨fun j => j.elim (1 - n * limit / 2) fun _ => limit / 2, fun j => j.elim 0 fun _ => 1,
    ?_, ?_, ?_, ?_⟩
  · rintro (_ | j)
    · simp only [Option.elim]; linarith
    · simp only [Option.elim]; linarith
  · simp [Fintype.sum_option]; ring
  · rintro (_ | j) <;> simp
  · have half : limit / 2 < limit := by linarith
    simp only [Fintype.sum_option, Option.elim, flush, half, ite_true, mul_zero, mul_one,
      sum_const_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, zero_add, sub_zero]
    rw [abs_of_nonneg (by positivity)]; ring

end ComputeProofs
