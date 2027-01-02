import Claim
import Model.Tools

open ComputeProofs Asked

/-- Two keys with the scores 2 * log 2 and 0 and the values 50 and 100. -/
noncomputable def score (i : ℕ) : Ieee ℝ := .real (if i = 0 then 2 * Real.log 2 else 0)
noncomputable def value (i : ℕ) : Ieee ℝ := .real (if i = 0 then 50 else 100)

theorem rat_real (q : ℚ) : (Calc.rat q : Ieee ℝ) = .real q := rfl
theorem exp_real (a : ℝ) : Calc.exp (Ieee.real a) = .real (Real.exp a) := rfl
theorem abs_real (a : ℝ) : Calc.abs (Ieee.real a) = .real |a| := rfl
theorem less_real (a b : ℝ) : Calc.less (Ieee.real a) (Ieee.real b) = decide (a < b) := rfl
theorem add_real (a b : ℝ) : (Ieee.real a + Ieee.real b : Ieee ℝ) = .real (a + b) := rfl
theorem sub_real (a b : ℝ) : (Ieee.real a - Ieee.real b : Ieee ℝ) = .real (a - b) := by
  change Ieee.add _ (Ieee.neg _) = _
  by_cases h : b = 0 <;> simp [Ieee.neg, h, Ieee.add, Ieee.val, sub_eq_add_neg]
theorem mul_real (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) : (Ieee.real a * Ieee.real b : Ieee ℝ) = .real (a * b) := by
  change Ieee.mul _ _ = _
  simp only [Ieee.mul, Ieee.minus, Ieee.val, Ieee.finiteWith, not_lt.mpr ha, not_lt.mpr hb]
  split_ifs with h <;> simp_all
theorem div_real (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : (Ieee.real a / Ieee.real b : Ieee ℝ) = .real (a / b) := by
  change Ieee.div _ _ = _
  simp [Ieee.div, Ieee.val, Ieee.finiteWith, ha.ne', hb.ne']
theorem larger_real (a b : ℝ) : larger (Ieee.real a) (Ieee.real b) = .real (if a < b then b else a) := by
  by_cases h : a < b <;> simp [larger, isNaN, Calc.equal, Ieee.equal, less_real, h]
theorem smaller_real (a b : ℝ) : smaller (Ieee.real a) (Ieee.real b) = .real (if b < a then b else a) := by
  by_cases h : b < a <;> simp [smaller, isNaN, Calc.equal, Ieee.equal, less_real, h]
theorem sum_2 (f : ℕ → Ieee ℝ) : Asked.sum 2 f = .real 0 + f 0 + f 1 := by simp [Asked.sum, List.range_succ, rat_real]
theorem largest_2 (f : ℕ → Ieee ℝ) : largest 2 f = larger (larger (f 0) (f 0)) (f 1) := rfl

theorem log_2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
theorem exp_log_2 : Real.exp (-Real.log 2) = 1 / 2 := by rw [Real.exp_neg, Real.exp_log (by norm_num)]; norm_num
theorem exp_2_log_2 : Real.exp (-(2 * Real.log 2)) = 1 / 4 := by
  rw [show -(2 * Real.log 2) = -Real.log 2 + -Real.log 2 by ring, Real.exp_add, exp_log_2]; norm_num

theorem fine : 1 ≤ 2 ∧ 2 ≤ 2048 ∧ (∀ i0 < 2, (score i0).Fits 65504) ∧ ∀ i0 < 2, (value i0).Fits 65504 := by
  refine ⟨by norm_num, by norm_num, fun i _ => ?_, fun i _ => ?_⟩
  · have h : Real.log 2 ≤ 2 - 1 := Real.log_le_sub_one_of_pos (by norm_num)
    have l := log_2
    by_cases hi : i = 0 <;> simp only [Ieee.Fits, Ieee.val, score, hi, ite_true, ite_false, abs_zero,
      abs_of_pos (mul_pos two_pos l)] <;> linarith
  · by_cases hi : i = 0 <;> norm_num [Ieee.Fits, Ieee.val, value, hi]

/-- The weights are 1 and 1/4. -/
theorem weight (i : ℕ) : Calc.exp (score i - largest 2 fun k => score k) = Ieee.real (if i = 0 then 1 else 1 / 4) := by
  have l := log_2
  have m : (largest 2 fun k => score k) = .real (2 * Real.log 2) := by simp [largest_2, score, larger_real, l.le]
  rw [m]
  by_cases h : i = 0
  · simp [score, h, sub_real, exp_real]
  · simp only [score, h, ite_false, sub_real, exp_real, zero_sub, exp_2_log_2]

/-- With half the scores they are 1 and 1/2. -/
theorem half (i : ℕ) : score i * Calc.rat (1 / 2) = Ieee.real (if i = 0 then Real.log 2 else 0) := by
  have l := log_2
  rw [rat_real, score, mul_real _ _ (by split_ifs <;> positivity) (by norm_num)]
  by_cases h : i = 0 <;> simp [h]
  ring

theorem half_weight (i : ℕ) : Calc.exp (score i * Calc.rat (1 / 2) - largest 2 fun k => score k * Calc.rat (1 / 2)) =
    Ieee.real (if i = 0 then 1 else 1 / 2) := by
  have l := log_2
  simp only [half]
  have m : (largest 2 fun k => Ieee.real (if k = 0 then Real.log 2 else 0)) = .real (Real.log 2) := by
    simp [largest_2, larger_real, l.le]
  rw [m, sub_real, exp_real]
  by_cases h : i = 0 <;> simp [h, exp_log_2]

theorem before_60 : before 2 score value = .real 60 := by
  norm_num [before, weight, sum_2, value, add_real, mul_real, div_real]

/-- All conditions hold, the two keys have different weights, and both versions give 60. -/
theorem not_empty :
    (1 ≤ 2 ∧ 2 ≤ 2048 ∧ (∀ i0 < 2, (score i0).Fits 65504) ∧ ∀ i0 < 2, (value i0).Fits 65504) ∧
    before 2 score value = .real 60 ∧ after 2 score value = .real 60 := by
  refine ⟨fine, before_60, ?_⟩
  simp only [after, half_weight]
  norm_num [sum_2, value, add_real, mul_real, div_real, rat_real, abs_real, less_real, larger_real, smaller_real, abs_of_pos]

/-- Wrong: the weights of half the scores aren't squared. -/
def wrongAfter {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let half : ℕ → F := fun i => ((score i) * (Calc.rat (1 / 2)))
  let e : ℕ → F := fun i1 => (Calc.exp ((half i1) - (largest n fun k => (half k))))
  let p : ℕ → F := fun i2 => (((e i2) / (sum n fun k3 => (e k3))) * (Calc.rat (64)))
  let w : ℕ → F := fun i4 => (p i4)
  let share : F := ((Calc.rat (1)) / (sum n fun k5 => (w k5)))
  let plain : F := (sum n fun k6 => ((w k6) * (v k6)))
  let small : F := ((sum n fun k7 => ((w k7) * ((v k7) / (Calc.rat (4096))))) * share)
  let small8 : F := (if (Calc.less (Calc.abs small) (Calc.rat (4548635623644201 / 281474976710656))) then (smaller (larger small (Calc.rat (-2047 / 128))) (Calc.rat (2047 / 128))) else small)
  (if (Calc.less (Calc.abs plain) (Calc.rat (65000))) then (plain * share) else (small8 * (Calc.rat (4096))))

def WrongClaim : Prop :=
  ∀ (n : ℕ) (score : ℕ → Ieee ℝ) (v : ℕ → Ieee ℝ),
    1 ≤ n → n ≤ 2048 →
    (∀ i0 < n, (score i0).Fits 65504) →
    (∀ i0 < n, (v i0).Fits 65504) →
    Ieee.Same (before n score v) (wrongAfter n score v)

/-- With the same two keys it gives 200 / 3 and not 60. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  obtain ⟨h1, h2, h3, h4⟩ := fine
  have h := h 2 score value h1 h2 h3 h4
  have w : wrongAfter 2 score value = .real (200 / 3) := by
    simp only [wrongAfter, half_weight]
    norm_num [sum_2, value, add_real, mul_real, div_real, rat_real, abs_real, less_real, abs_of_pos]
  rw [before_60, w] at h
  have h := h.2.2
  norm_num [Ieee.val] at h
