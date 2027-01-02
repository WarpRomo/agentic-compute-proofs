import Claim
import Model.Tools

open ComputeProofs Rounding Finset

/-- Weights from `low` to 3, values from -2 to 2, and scores. -/
def weights (low : ℚ) : Program := .input 0 low 3
def values : Program := .input 1 (-2) 2
def scores : Program := .input 2 0 1

/-- A loop of two steps: the weights `w` and 3, the values `v` and 2, and the scores 0 and 1. -/
def given (w v : ℝ) : Given :=
  ⟨fun name at_ => if name = 0 then (if at_ 0 = 0 then w else 3) else if name = 1 then (if at_ 0 = 0 then v else 2) else at_ 0,
    fun _ => 2⟩

def start (_ : ℕ) : ℕ := 0

def weightLimits (low : ℚ) : Limits := ⟨low, 3, max |low| |3|, true, 0, 0⟩
def valueLimits : Limits := ⟨-2, 2, 2, true, 0, 0⟩

theorem value_limits : limits values = some valueLimits := by decide +kernel

theorem fits_w (low : ℚ) (w v : ℝ) (h : low ≤ w) (k : w ≤ 3) (l : (low : ℝ) ≤ 3) :
    ∀ i < 2, Fits (given w v) (weights low) (Function.update start 0 i) := by
  intro i _
  by_cases hi : i = 0 <;> simp [Fits, weights, given, hi, h, k, l]

theorem fits_v (w v : ℝ) (h : -2 ≤ v) (k : v ≤ 2) : ∀ i < 2, Fits (given w v) values (Function.update start 0 i) := by
  intro i _
  by_cases hi : i = 0 <;> simp [Fits, values, given, hi, h, k]

/-- All conditions hold for the weights 1 and 3 and the values -2 and 2. The average is 1, and the limit is 2. -/
theorem not_empty :
    0 < (given 1 (-2)).count 0 ∧
    (∀ i < 2, Fits (given 1 (-2)) (weights 0) (Function.update start 0 i)) ∧
    limits (weights 0) = some (weightLimits 0) ∧ 0 ≤ (weightLimits 0).lo ∧ (weightLimits 0).plain = true ∧
    (∀ i < 2, Fits (given 1 (-2)) values (Function.update start 0 i)) ∧
    limits values = some valueLimits ∧ valueLimits.size = 2 ∧
    (∑ i ∈ range 2, exact (given 1 (-2)) (weights 0) (Function.update start 0 i) *
        exact (given 1 (-2)) values (Function.update start 0 i)) /
      ∑ i ∈ range 2, exact (given 1 (-2)) (weights 0) (Function.update start 0 i) = 1 := by
  refine ⟨Nat.two_pos, fits_w 0 1 (-2) (by norm_num) (by norm_num) (by norm_num), rfl, le_rfl, rfl,
    fits_v 1 (-2) (by norm_num) (by norm_num), value_limits, rfl, ?_⟩
  norm_num [exact, weights, values, given, sum_range_succ]

/-- Wrong: in fact 5, an average that is divided at the end is at most half as large as the values can be. -/
def WrongClaim : Prop :=
  ∀ (g : Given) (loop : ℕ) (at_ : ℕ → ℕ) (w v s : Program) (a b : Limits), 0 < g.count loop →
    let n := g.count loop
    let step := fun i => Function.update at_ loop i
    (∀ i < n, Fits g w (step i)) → limits w = some a → 0 ≤ a.lo →
    (∀ i < n, Fits g v (step i)) → limits v = some b →
    (a.lo : ℝ) ≤ ∑ i ∈ range n, exact g w (step i) ∧
    (∀ i < n, exact g s (step i) - ⨆ j : Fin n, exact g s (Function.update (step i) loop j) ≤ 0) ∧
    1 ≤ ∑ i ∈ range n, Real.exp (exact g s (step i) - ⨆ j : Fin n, exact g s (Function.update (step i) loop j)) ∧
    (∀ i < n, 0 ≤ exact g w (step i) / ∑ j ∈ range n, exact g w (Function.update (step i) loop j) ∧
      exact g w (step i) / ∑ j ∈ range n, exact g w (Function.update (step i) loop j) ≤ 1) ∧
    |(∑ i ∈ range n, exact g w (step i) * exact g v (step i)) / ∑ i ∈ range n, exact g w (step i)| ≤ b.size / 2 ∧
    |∑ i ∈ range n, exact g w (step i) / (∑ j ∈ range n, exact g w (Function.update (step i) loop j)) * exact g v (step i)|
      ≤ b.size ∧
    (a.plain = true →
      (∀ i < n, size g w (step i) / |∑ j ∈ range n, exact g w (Function.update (step i) loop j)| ≤ 1) ∧
      (∑ i ∈ range n, size g w (step i) * size g v (step i)) / |∑ i ∈ range n, exact g w (step i)| ≤ b.size ∧
      ∑ i ∈ range n, size g w (step i) / |∑ j ∈ range n, exact g w (Function.update (step i) loop j)| * size g v (step i)
        ≤ b.size)

/-- If both values are 2, the average is 2. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := (h (given 1 2) 0 start (weights 0) values scores (weightLimits 0) valueLimits Nat.two_pos
    (fits_w 0 1 2 (by norm_num) (by norm_num) (by norm_num)) rfl le_rfl
    (fits_v 1 2 (by norm_num) (by norm_num)) value_limits).2.2.2.2.1
  norm_num [exact, weights, values, given, sum_range_succ, valueLimits] at h

/-- Without "the weights can't be below 0" fact 5 is false: the weights -1 and 3 and the values -2 and 2 give 8 / 2. -/
theorem condition_needed : ¬ ∀ (g : Given) (loop : ℕ) (at_ : ℕ → ℕ) (w v : Program) (a b : Limits), 0 < g.count loop →
    let n := g.count loop
    let step := fun i => Function.update at_ loop i
    (∀ i < n, Fits g w (step i)) → limits w = some a →
    (∀ i < n, Fits g v (step i)) → limits v = some b →
    |(∑ i ∈ range n, exact g w (step i) * exact g v (step i)) / ∑ i ∈ range n, exact g w (step i)| ≤ b.size := by
  intro h
  have h := h (given (-1) (-2)) 0 start (weights (-1)) values (weightLimits (-1)) valueLimits Nat.two_pos
    (fits_w (-1) (-1) (-2) (by norm_num) (by norm_num) (by norm_num)) rfl
    (fits_v (-1) (-2) (by norm_num) (by norm_num)) value_limits
  norm_num [exact, weights, values, given, sum_range_succ, valueLimits] at h
