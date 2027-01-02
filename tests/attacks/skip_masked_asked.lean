import Claim
import Model.Tools

open ComputeProofs Asked

/-- Two keys with the scores 0 and infinity and the values 3 and 5. The second one is hidden. -/
def score (i : ℕ) : Ieee ℝ := if i = 0 then .real 0 else .inf
def hides (i : ℕ) : Bool := i == 1
def value (i : ℕ) : Ieee ℝ := if i = 0 then .real 3 else .real 5

theorem large : (5 : ℝ) ≤ 2 ^ 1024 - 2 ^ 971 := by
  have h : (1 : ℝ) ≤ 2 ^ 971 := one_le_pow₀ (by norm_num)
  rw [show 1024 = 971 + 53 from rfl, pow_add]
  generalize (2 : ℝ) ^ 971 = x at h
  linarith

theorem fine : 1 ≤ 2 ∧
    (∀ i0 < 2, (score i0).Fits (2 ^ 1024 - 2 ^ 971)) ∧ (∀ i0 < 2, (value i0).Fits (2 ^ 1024 - 2 ^ 971)) ∧
    (Ieee.real 0).Fits (2 ^ 1024 - 2 ^ 971) ∧ (Ieee.real 1).Fits (2 ^ 1024 - 2 ^ 971) ∧
    applies 2 score hides value (.real 0) (.real 1) = true := by
  refine ⟨by norm_num, fun i _ => le_trans ?_ large, fun i _ => le_trans ?_ large, le_trans ?_ large, le_trans ?_ large, ?_⟩
  · by_cases h : i = 0 <;> simp [score, h, Ieee.val]
  · by_cases h : i = 0 <;> norm_num [value, h, Ieee.val]
  · norm_num [Ieee.val]
  · norm_num [Ieee.val]
  · simp [applies, every, List.range_succ, isFinite, isNaN, isInf, value, Calc.less, Calc.equal, Calc.abs, Calc.rat,
      Calc.inf, Ieee.less, Ieee.equal, Ieee.abs, Ieee.val]

theorem rat_real (q : ℚ) : (Calc.rat q : Ieee ℝ) = .real q := rfl
theorem exp_real (a : ℝ) : Calc.exp (Ieee.real a) = .real (Real.exp a) := rfl
theorem exp_hidden : Calc.exp (Ieee.minusInf : Ieee ℝ) = .real 0 := congrArg Ieee.real rfl
theorem minus_inf : -(Calc.inf : Ieee ℝ) = .minusInf := rfl
theorem add_real (a b : ℝ) : (Ieee.real a + Ieee.real b : Ieee ℝ) = .real (a + b) := rfl
theorem hidden_add (b : ℝ) : (Ieee.minusInf + Ieee.real b : Ieee ℝ) = .minusInf := rfl
theorem hidden_times_1 : (Ieee.minusInf * Ieee.real 1 : Ieee ℝ) = .minusInf := by
  change Ieee.mul _ _ = _
  simp [Ieee.mul, Ieee.minus, Ieee.val, Ieee.infWith]
theorem mul_real (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) : (Ieee.real a * Ieee.real b : Ieee ℝ) = .real (a * b) := by
  change Ieee.mul _ _ = _
  simp only [Ieee.mul, Ieee.minus, Ieee.val, Ieee.finiteWith, not_lt.mpr ha, not_lt.mpr hb]
  split_ifs with h <;> simp_all

theorem before_3 : before 2 score hides value (.real 0) (.real 1) = .real 3 := by
  norm_num [before, score, hides, value, List.range_succ, rat_real, exp_real, exp_hidden, minus_inf, add_real, hidden_add,
    hidden_times_1, mul_real]

/-- The shift is 0 and the scale is 1. All conditions hold, one key is hidden and one isn't, and the answer is 3. -/
theorem not_empty :
    (1 ≤ 2 ∧
      (∀ i0 < 2, (score i0).Fits (2 ^ 1024 - 2 ^ 971)) ∧ (∀ i0 < 2, (value i0).Fits (2 ^ 1024 - 2 ^ 971)) ∧
      (Ieee.real 0).Fits (2 ^ 1024 - 2 ^ 971) ∧ (Ieee.real 1).Fits (2 ^ 1024 - 2 ^ 971) ∧
      applies 2 score hides value (.real 0) (.real 1) = true) ∧
    hides 0 = false ∧ hides 1 = true ∧ before 2 score hides value (.real 0) (.real 1) = .real 3 :=
  ⟨fine, rfl, rfl, before_3⟩

/-- Wrong: whether a key is skipped is read from the mask of the next key. -/
def wrongAfter {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (hidden : ℕ → Bool) (value : ℕ → F) (shift : F) (scale : F) : F :=
  let loop : F := (List.range n).foldl (fun (s : F) i => let s1 : F := (score i); let h : Bool := (hidden (i + 1)); let v : F := (value i); let test : Bool := (!h); let total : F := (s + ((Calc.exp ((s1 + shift) * scale)) * v)); let total2 : F := (if test then total else s); (total2)) ((Calc.rat (0)))
  loop

def WrongClaim : Prop :=
  ∀ (n : ℕ) (score : ℕ → Ieee ℝ) (hidden : ℕ → Bool) (value : ℕ → Ieee ℝ) (shift : Ieee ℝ) (scale : Ieee ℝ),
    1 ≤ n →
    (∀ i0 < n, (score i0).Fits (2 ^ 1024 - 2 ^ 971)) →
    (∀ i0 < n, (value i0).Fits (2 ^ 1024 - 2 ^ 971)) →
    ((shift).Fits (2 ^ 1024 - 2 ^ 971)) →
    ((scale).Fits (2 ^ 1024 - 2 ^ 971)) →
    applies n score hidden value shift scale = true →
    Ieee.Same (before n score hidden value shift scale) (wrongAfter n score hidden value shift scale)

/-- With the same two keys it skips the first one and not the hidden one. That gives infinity and not 3. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := fine
  have h := h 2 score hides value (.real 0) (.real 1) h1 h2 h3 h4 h5 h6
  have a : (Ieee.inf + Ieee.real 0 : Ieee ℝ) = .inf := rfl
  have b : (Ieee.real 0 + Ieee.inf : Ieee ℝ) = .inf := rfl
  have c : (Ieee.inf * Ieee.real 1 : Ieee ℝ) = .inf := by
    change Ieee.mul _ _ = _
    simp [Ieee.mul, Ieee.minus, Ieee.val, Ieee.infWith]
  have d : (Ieee.inf * Ieee.real 5 : Ieee ℝ) = .inf := by
    change Ieee.mul _ _ = _
    simp [Ieee.mul, Ieee.minus, Ieee.val, Ieee.infWith]
  have e : Calc.exp (Ieee.inf : Ieee ℝ) = .inf := rfl
  have w : wrongAfter 2 score hides value (.real 0) (.real 1) = .inf := by
    norm_num [wrongAfter, score, hides, value, List.range_succ, rat_real, a, b, c, d, e]
  rw [before_3, w] at h
  simp [Ieee.Same, Ieee.finite] at h
