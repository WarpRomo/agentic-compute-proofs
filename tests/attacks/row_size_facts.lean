import Claim
import Model.Tools

open ComputeProofs Rounding Program

/-- A row of two numbers from -1000 to 1000. Here they are 300 and -400. -/
def row : Program := input 0 (-1000) 1000
def given : Given := ⟨fun _ at_ => if at_ 0 = 0 then 300 else -400, fun _ => 2⟩
def start (_ : ℕ) : ℕ := 0

theorem fits : ∀ i < 2, Fits given row (Function.update start 0 i) := by
  intro i _
  by_cases hi : i = 0 <;> norm_num [Fits, row, given, hi]

theorem exact_row : exact given (rowSize half single 0 2 1 1 (afresh row)) start = √125001 := by
  norm_num [rowSize, exact, row, given, Finset.sum_range_succ]

/-- All conditions hold, for a program that stores 16-bit numbers. The size is the root of (300^2 + 400^2) / 2 + 1. Those squares
are too large for 16 bits, so `limits` refuses the plain way, and accepts the scaled one. -/
theorem not_empty :
    (0 < 2 ∧ given.count 0 = 2 ∧ 0 < (1 : ℚ) ∧ (∀ i < 2, Fits given row (Function.update start 0 i)) ∧
      (limits row).isSome) ∧
    exact given (rowSize half single 0 2 1 1 (afresh row)) start = √125001 ∧
    limits (rowSize half single 0 2 1 1 (afresh row)) = none ∧
    (limits (scaledRowSize half single 0 2 1 1 (afresh row))).isSome :=
  ⟨⟨by norm_num, rfl, by norm_num, fits, rfl⟩, exact_row, by decide +kernel, by decide +kernel⟩

/-- Wrong: at the end it isn't multiplied with the largest number again. -/
def wrongRowSize (r s : Rule) (loop n deep : ℕ) (least : ℚ) (x : Program) : Program :=
  let largest := max (top loop (abs x)) (const least)
  let small := round r (known (-1) 1 1 (div unrounded x largest))
  let rest := round r (known 0 1 1 (div unrounded (const least) largest))
  let squares := div r (round r (sum s loop n deep (square r small))) (const n)
  let mean := round r (known (1 / n) 2 2 (add unrounded squares (square r rest)))
  sqrt r mean

def WrongClaim : Prop :=
  ∀ (r s : Rule) (loop n deep : ℕ) (least : ℚ) (x : Program) (g : Given) (at_ : ℕ → ℕ),
    0 < n → g.count loop = n → 0 < least →
    (∀ i < n, Fits g x (Function.update at_ loop i)) → (limits x).isSome →
    Fits g (wrongRowSize r s loop n deep least (afresh x)) at_ ∧
    exact g (wrongRowSize r s loop n deep least (afresh x)) at_ = exact g (rowSize r s loop n deep least (afresh x)) at_

theorem largest (j : ℕ) : (⨆ i : Fin (given.count 0),
    |given.value 0 (Function.update (Function.update start 0 j) 0 i)|) = 400 := by
  change (⨆ i : Fin 2, |given.value 0 (Function.update (Function.update start 0 j) 0 i)|) = 400
  apply le_antisymm
  · refine ciSup_le fun i => ?_
    by_cases hi : (i : ℕ) = 0 <;> norm_num [given, hi, abs_of_neg]
  · refine le_trans ?_ (le_ciSup (Set.finite_range _).bddAbove (1 : Fin 2))
    norm_num [given]

/-- With the same row it gives the root of (0.75^2 + 1^2) / 2 + 1 / 400^2. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := (h half single 0 2 1 1 row given start (by norm_num) rfl (by norm_num) fits rfl).2
  have l := largest (start 0)
  rw [Function.update_eq_self] at l
  rw [exact_row] at h
  simp only [wrongRowSize, exact, row, largest, l] at h
  have h := (Real.sqrt_inj (by positivity) (by norm_num)).mp h
  norm_num [given, Finset.sum_range_succ] at h
