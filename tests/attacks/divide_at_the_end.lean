import Claim
import Model.Tools

open ComputeProofs Asked

/-- Two keys with the scores log 3 and 0 and the values 60000 and 20000. -/
noncomputable def score (i : ℕ) : Ieee ℝ := .real (if i = 0 then Real.log 3 else 0)
noncomputable def value (i : ℕ) : Ieee ℝ := .real (if i = 0 then 60000 else 20000)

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

theorem log_3 : 0 < Real.log 3 := Real.log_pos (by norm_num)
theorem exp_log_3 : Real.exp (-Real.log 3) = 1 / 3 := by rw [Real.exp_neg, Real.exp_log (by norm_num)]; norm_num

theorem fine : 1 ≤ 2 ∧ 2 ≤ 2048 ∧ (∀ i0 < 2, (score i0).Fits 65504) ∧ ∀ i0 < 2, (value i0).Fits 65504 := by
  refine ⟨by norm_num, by norm_num, fun i _ => ?_, fun i _ => ?_⟩
  · have h : Real.log 3 ≤ 3 - 1 := Real.log_le_sub_one_of_pos (by norm_num)
    by_cases hi : i = 0 <;> simp only [Ieee.Fits, Ieee.val, score, hi, ite_true, ite_false, abs_zero, abs_of_pos log_3] <;>
      linarith
  · by_cases hi : i = 0 <;> norm_num [Ieee.Fits, Ieee.val, value, hi]

/-- The weights are 1 and 1/3. -/
theorem weight (i : ℕ) : Calc.exp (score i - largest 2 fun k => score k) = Ieee.real (if i = 0 then 1 else 1 / 3) := by
  have l := log_3
  have m : (largest 2 fun k => score k) = .real (Real.log 3) := by simp [largest_2, score, larger_real, l.le]
  rw [m]
  by_cases h : i = 0 <;> simp [score, h, sub_real, exp_real, exp_log_3]

theorem before_50000 : before 2 score value = .real 50000 := by
  norm_num [before, weight, sum_2, value, add_real, mul_real, div_real]

/-- All conditions hold. The plain sum is 66666.7, too large for 16 bits, so the new version goes its second way, with values
divided by 2048. Both versions give 50000. -/
theorem not_empty :
    (1 ≤ 2 ∧ 2 ≤ 2048 ∧ (∀ i0 < 2, (score i0).Fits 65504) ∧ ∀ i0 < 2, (value i0).Fits 65504) ∧
    (Asked.sum 2 fun k => Calc.exp (score k - largest 2 fun k => score k) * value k) = .real (200000 / 3) ∧
    before 2 score value = .real 50000 ∧ after 2 score value = .real 50000 := by
  refine ⟨fine, ?_, before_50000, ?_⟩
  · norm_num [weight, sum_2, value, add_real, mul_real]
  · norm_num [after, weight, sum_2, value, add_real, mul_real, div_real, rat_real, abs_real, less_real, larger_real,
      smaller_real, abs_of_pos]

/-- Wrong: on the second way, the result isn't multiplied with 2048 again. -/
def wrongAfter {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let e : ℕ → F := fun i => (Calc.exp ((score i) - (largest n fun k => (score k))))
  let total : F := (sum n fun k1 => (e k1))
  let plain : F := (sum n fun k2 => ((e k2) * (v k2)))
  let small : F := (sum n fun k3 => ((e k3) * ((v k3) / (Calc.rat (2048)))))
  (if (Calc.less (Calc.abs plain) (Calc.rat (65000))) then (plain / total) else (if (Calc.less (Calc.abs (small / total)) (Calc.rat (2272910436938547 / 70368744177664))) then (smaller (larger (small / total) (Calc.rat (-2047 / 64))) (Calc.rat (2047 / 64))) else (small / total)))

def WrongClaim : Prop :=
  ∀ (n : ℕ) (score : ℕ → Ieee ℝ) (v : ℕ → Ieee ℝ),
    1 ≤ n → n ≤ 2048 →
    (∀ i0 < n, (score i0).Fits 65504) →
    (∀ i0 < n, (v i0).Fits 65504) →
    Ieee.Same (before n score v) (wrongAfter n score v)

/-- With the same two keys it gives 24.4 and not 50000. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  obtain ⟨h1, h2, h3, h4⟩ := fine
  have h := h 2 score value h1 h2 h3 h4
  have w : wrongAfter 2 score value = .real (50000 / 2048) := by
    norm_num [wrongAfter, weight, sum_2, value, add_real, mul_real, div_real, rat_real, abs_real, less_real, larger_real,
      smaller_real, abs_of_pos]
  rw [before_50000, w] at h
  have h := h.2.2
  norm_num [Ieee.val] at h
