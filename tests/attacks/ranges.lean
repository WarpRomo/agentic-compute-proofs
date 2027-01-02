import Claim
import Model.Tools

open ComputeProofs Rounding Program

/-- A loop that adds up two products: a number from 0 to 1 times a number from -1 to 1. -/
def program : Program := sum half 0 2 2 (mul half (input 0 0 1) (input 1 (-1) 1))

/-- The first numbers are 1. The second ones are 1 and `x`. -/
def given (x : ℝ) : Given := ⟨fun name at_ => if name = 0 ∨ at_ 0 = 0 then 1 else x, fun _ => 2⟩

def start (_ : ℕ) : ℕ := 0

theorem fits (x : ℝ) (h : -1 ≤ x) (k : x ≤ 1) : Fits (given x) program start := by
  refine ⟨le_rfl, fun i _ => ?_⟩
  by_cases hi : i = 0 <;> simp [Fits, given, hi, h, k]

/-- The products are 1 and -1/2. The program gives 1/2 and has the size 3/2, and the calculation finds the range from -2
to 2 and the size 2. -/
theorem not_empty :
    Fits (given (-1 / 2)) program start ∧ (limits program).isSome ∧
    exact (given (-1 / 2)) program start = 1 / 2 ∧ size (given (-1 / 2)) program start = 3 / 2 ∧
    lowOf program = -2 ∧ highOf program = 2 ∧ Rounding.sizeOf program = 2 := by
  refine ⟨fits _ (by norm_num) (by norm_num), by decide +kernel, ?_, ?_, by decide +kernel, by decide +kernel, by decide +kernel⟩
  · norm_num [exact, program, given, Finset.sum_range_succ]
  · norm_num [size, program, given, Finset.sum_range_succ, abs_of_pos, abs_of_neg]

/-- Wrong: the upper end of the range is half as large. -/
def WrongClaim : Prop :=
  ∀ (g : Given) (p : Program) (at_ : ℕ → ℕ), Fits g p at_ → (limits p).isSome →
    lowOf p ≤ exact g p at_ ∧ exact g p at_ ≤ highOf p / 2 ∧ |exact g p at_| ≤ size g p at_ ∧ size g p at_ ≤ Rounding.sizeOf p

/-- If both products are 1, the same program gives 2, and the wrong upper end is 1. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := (h (given 1) program start (fits 1 (by norm_num) (by norm_num)) not_empty.2.1).2.1
  rw [not_empty.2.2.2.2.2.1] at h
  norm_num [exact, program, given, Finset.sum_range_succ] at h

/-- Without "the inputs are in their ranges" it's false: with 9 instead of a number up to 1 the program gives 10. -/
theorem condition_needed : ¬ ∀ (g : Given) (p : Program) (at_ : ℕ → ℕ), (limits p).isSome →
    lowOf p ≤ exact g p at_ ∧ exact g p at_ ≤ highOf p ∧ |exact g p at_| ≤ size g p at_ ∧ size g p at_ ≤ Rounding.sizeOf p := by
  intro h
  have h := (h (given 9) program start not_empty.2.1).2.1
  rw [not_empty.2.2.2.2.2.1] at h
  norm_num [exact, program, given, Finset.sum_range_succ] at h
