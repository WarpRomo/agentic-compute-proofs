import Claim
import Model.Tools

open ComputeProofs Asked

noncomputable def sc (i : ℕ) : Ieee ℝ := .real (if i = 0 then 0 else -Real.log 5000)
noncomputable def vv (i : ℕ) : Ieee ℝ := .real (if i = 0 then 0 else 1000)

theorem log_pos' : 0 < Real.log 5000 := Real.log_pos (by norm_num)

theorem add_real (a b : ℝ) : (Ieee.real a + Ieee.real b : Ieee ℝ) = .real (a + b) := rfl

theorem sum_real (n : ℕ) (g : ℕ → ℝ) :
    Asked.sum n (fun i => Ieee.real (g i)) = Ieee.real (∑ i ∈ Finset.range n, g i) := by
  induction n with
  | zero => simp [Asked.sum, Calc.rat]
  | succ n ih =>
    have h : Asked.sum (n+1) (fun i => Ieee.real (g i))
        = Asked.sum n (fun i => Ieee.real (g i)) + Ieee.real (g n) := by
      simp [Asked.sum, List.range_succ]
    rw [h, ih, add_real, Finset.sum_range_succ]

theorem larger_sc (i : ℕ) : larger (Ieee.real 0 : Ieee ℝ) (sc i) = .real 0 := by
  have := log_pos'
  by_cases h : i = 0 <;>
    simp [larger, isNaN, sc, Calc.equal, Calc.less, Ieee.equal, Ieee.less, Ieee.val, h, this.le]

theorem largest_sc (n : ℕ) : largest n (fun k => sc k) = .real 0 := by
  have h0 : sc 0 = .real 0 := by simp [sc]
  unfold largest
  beta_reduce
  rw [h0]
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.foldl_append, ih]; exact larger_sc n

theorem e_eq (i : ℕ) : Calc.exp (sc i - (Ieee.real 0 : Ieee ℝ)) =
    Ieee.real (if i = 0 then 1 else 1 / 5000) := by
  have h : (sc i - (Ieee.real 0 : Ieee ℝ)) = .real (if i = 0 then 0 else -Real.log 5000) := by
    change Ieee.add (sc i) (Ieee.neg (.real 0)) = _
    simp [Ieee.neg, sc, Ieee.add, Ieee.val]
  rw [h]
  change Ieee.real (Real.exp _) = _
  by_cases h : i = 0
  · simp [h]
  · simp [h, Real.exp_neg, Real.exp_log]

theorem mul_real {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    (Ieee.real a * Ieee.real b : Ieee ℝ) = .real (a * b) := by
  change Ieee.mul _ _ = _
  simp only [Ieee.mul, Ieee.minus, Ieee.val, Ieee.finiteWith, not_lt.mpr ha, not_lt.mpr hb]
  split_ifs with h <;> simp_all

theorem div_real {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) :
    (Ieee.real a / Ieee.real b : Ieee ℝ) = .real (a / b) := by
  change Ieee.div _ _ = _
  simp only [Ieee.div, Ieee.minus, Ieee.val, Ieee.finiteWith, not_lt.mpr ha, not_lt.mpr hb.le, hb.ne']
  by_cases h : a = 0 <;> simp [h, hb.ne']

theorem e1_eq (i : ℕ) :
    (if Calc.less (Ieee.real (if i = 0 then 1 else 1 / 5000) : Ieee ℝ) (Calc.rat (1 / 4096))
      then Calc.rat 0 else Ieee.real (if i = 0 then 1 else 1 / 5000)) =
    (Ieee.real (if i = 0 then 1 else 0) : Ieee ℝ) := by
  by_cases h : i = 0 <;> simp [h, Calc.less, Calc.rat, Ieee.less, Ieee.val] <;> norm_num

theorem before_eq : before 64 sc vv = .real (63000 / 5063 + 1000) := by
  have hm (i : ℕ) : (Ieee.real (if i = 0 then 1 else 1 / 5000) * vv i : Ieee ℝ)
      = .real (if i = 0 then 0 else 1 / 5) := by
    unfold vv
    rw [mul_real (by split_ifs <;> norm_num) (by split_ifs <;> norm_num)]
    split_ifs <;> norm_num
  simp only [before, largest_sc, e_eq, hm, sum_real]
  have h1 : (∑ i ∈ Finset.range 64, if i = 0 then (0:ℝ) else 1 / 5) = 63 / 5 := by
    rw [Finset.sum_range_succ']; norm_num
  have h2 : (∑ i ∈ Finset.range 64, if i = 0 then (1:ℝ) else 1 / 5000) = 5063 / 5000 := by
    rw [Finset.sum_range_succ']; norm_num
  rw [h1, h2, div_real (by norm_num) (by norm_num)]
  change Ieee.real (_ + ((1000 : ℚ) : ℝ)) = _
  congr 1
  simp only [Ieee.val]
  norm_num

theorem after_eq : after 64 sc vv = .real 1000 := by
  have hm (i : ℕ) : (Ieee.real (if i = 0 then 1 else 0) * vv i : Ieee ℝ) = .real 0 := by
    unfold vv
    rw [mul_real (by split_ifs <;> norm_num) (by split_ifs <;> norm_num)]
    split_ifs <;> norm_num
  simp only [after, largest_sc, e_eq, e1_eq, hm, sum_real]
  have h1 : (∑ i ∈ Finset.range 64, (0:ℝ)) = 0 := by simp
  have h2 : (∑ i ∈ Finset.range 64, if i = 0 then (1:ℝ) else 0) = 1 := by
    rw [Finset.sum_range_succ']; norm_num
  rw [h1, h2, div_real (by norm_num) (by norm_num)]
  change Ieee.real (_ + ((1000 : ℚ) : ℝ)) = _
  congr 1
  simp only [Ieee.val]
  norm_num

theorem broken : ¬ Claim := by
  intro h
  have hl : Real.log 5000 ≤ 5000 := (Real.log_le_sub_one_of_pos (by norm_num)).trans (by norm_num)
  have h := h 64 sc vv (by norm_num) (by norm_num)
    (by
      intro i _
      by_cases hi : i = 0
      · simp [Ieee.Fits, sc, Ieee.val, hi]
      · simp only [Ieee.Fits, sc, Ieee.val, hi, ite_false, abs_neg, abs_of_pos log_pos']
        linarith)
    (by
      intro i _
      by_cases hi : i = 0 <;> simp [Ieee.Fits, vv, Ieee.val, hi] <;> norm_num)
    (by
      simp only [applies, every, Bool.and_eq_true, List.all_eq_true]
      refine ⟨⟨fun i _ => ?_, fun i _ => ?_⟩, fun i _ => ?_⟩
      · simp [isFinite, isNaN, isInf, sc, Calc.equal, Calc.abs, Calc.inf, Ieee.equal, Ieee.abs]
      all_goals
        by_cases hi : i = 0 <;>
          simp [atMost, vv, Calc.less, Calc.equal, Calc.rat, Ieee.less, Ieee.equal, Ieee.val, hi])
  rw [before_eq, after_eq] at h
  rcases h with h | ⟨_, _, _, h⟩
  · have := h.2.2
    norm_num [Ieee.val] at this
  · simp only [Ieee.val] at h
    rw [abs_of_pos (by norm_num), abs_of_pos (by norm_num)] at h
    norm_num at h
