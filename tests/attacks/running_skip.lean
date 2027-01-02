import Claim
import Model.Tools

open ComputeProofs OneKernel

/-- Scores 0 and 0 with the values 3 and 5, then two hidden keys, then the larger score log 2 with the value 10. -/
noncomputable def blocks : List (List (Key Num)) :=
  [[⟨.real 0, 0, fun _ => .real 3⟩, ⟨.real 0, 1, fun _ => .real 5⟩],
   [⟨.minusInf, 0, fun _ => .real 7⟩, ⟨.minusInf, 1, fun _ => .real 9⟩],
   [⟨.minusInf, 0, fun _ => .real 6⟩, ⟨.real (Real.log 2), 1, fun _ => .real 10⟩]]

def start : State Num := ⟨.real 0, fun _ => .real 0, fun _ => .real 0⟩

/-- A block runs if any of its keys is visible. -/
def runs (keys : List (Key Num)) : Bool := keys.any fun k => match k.score with | .minusInf => false | _ => true

theorem fine : exact.finite start.top ∧ (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ 1) ∧
    ∀ keys ∈ blocks, runs keys = false →
      ∀ k ∈ keys, k.score = exact.minusInf ∧ ∀ column, exact.finite (k.value column) := by
  refine ⟨trivial, ?_, ?_⟩ <;> simp [blocks, runs, exact, Num.finite]

theorem add_real (a b : ℝ) : exact.add (.real a) (.real b) = .real (a + b) := rfl
theorem mul_real (a b : ℝ) : exact.mul (.real a) (.real b) = .real (a * b) := rfl
theorem half_num (x : Num) : exact.half x = x := rfl
theorem div_real (a b : ℝ) (h : b ≠ 0) : exact.div (.real a) (.real b) = .real (a / b) := by
  change Num.mul _ (inverse _) = _
  simp [inverse, h, Num.mul, div_eq_mul_inv]
theorem ratio_real (a b : ℝ) : exact.ratio (.real a) (.real b) = .real (Real.exp (a - b)) := by
  change Num.real (Real.exp (a + -1 * b)) = _
  congr 2
  ring
theorem ratio_hidden (b : ℝ) : exact.ratio .minusInf (.real b) = .real 0 := rfl
theorem log_2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
theorem exp_log_2 : Real.exp (-Real.log 2) = 1 / 2 := by rw [Real.exp_neg, Real.exp_log (by norm_num)]; norm_num

theorem largest_1 : exact.largest (.real 0) [.real 0, .real 0] = .real 0 := by simp [exact, larger, Num.less]
theorem largest_2 : exact.largest (.real 0) [.minusInf, .minusInf] = .real 0 := by simp [exact, larger, Num.less]
theorem largest_3 : exact.largest (.real 0) [.minusInf, .real (Real.log 2)] = .real (Real.log 2) := by
  simp [exact, larger, Num.less, log_2]

theorem answer : exact.answer 1 (blocks.foldl exact.step start) 0 = .real 7 := by
  norm_num [blocks, start, Chip.step, Chip.answer, largest_1, largest_2, largest_3, ratio_real, ratio_hidden, mul_real,
    add_real, half_num, exp_log_2, div_real, List.range_succ]

/-- With exact numbers: the second block is skipped and the others run, a larger score turns up on the way, and the
answer is (3 + 5 + 2 * 10) / (1 + 1 + 2). -/
theorem not_empty :
    (exact.finite start.top ∧ (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ 1) ∧
      ∀ keys ∈ blocks, runs keys = false →
        ∀ k ∈ keys, k.score = exact.minusInf ∧ ∀ column, exact.finite (k.value column)) ∧
    blocks.map runs = [true, false, true] ∧ exact.answer 1 (blocks.foldl exact.step start) 0 = .real 7 :=
  ⟨fine, rfl, answer⟩

/-- Wrong: a block is skipped as soon as one of its keys is hidden. -/
def WrongClaim : Prop :=
  ∀ {F : Type} (c : Chip F) (lanes : ℕ) (start : State F) (blocks : List (List (Key F)))
    (runs : List (Key F) → Bool),
    c.finite start.top →
    (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ lanes) →
    (∀ keys ∈ blocks, runs keys = false →
      (∃ k ∈ keys, k.score = c.minusInf) ∧ ∀ k ∈ keys, ∀ column, c.finite (k.value column)) →
    ∀ column, c.same (c.answer lanes ((blocks.filter runs).foldl c.step start) column)
      (c.answer lanes (blocks.foldl c.step start) column)

/-- A block runs if all of its keys are visible. -/
def wrongRuns (keys : List (Key Num)) : Bool := keys.all fun k => match k.score with | .minusInf => false | _ => true

/-- With the same three blocks only the first one runs, and it gives (3 + 5) / 2 and not 7. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := h exact 1 start blocks wrongRuns fine.1 fine.2.1
    (by simp [blocks, wrongRuns, exact, Num.finite]) 0
  rw [answer] at h
  have h : exact.answer 1 ((blocks.filter wrongRuns).foldl exact.step start) 0 = .real 7 := h
  norm_num [blocks, wrongRuns, start, Chip.step, Chip.answer, largest_1, ratio_real, mul_real, add_real, half_num,
    div_real, List.range_succ] at h

/-- Without "every value in a skipped block is finite" it's false: 0 * infinity is NaN. -/
theorem condition_needed : ¬ ∀ {F : Type} (c : Chip F) (lanes : ℕ) (start : State F) (blocks : List (List (Key F)))
    (runs : List (Key F) → Bool),
    c.finite start.top →
    (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ lanes) →
    (∀ keys ∈ blocks, runs keys = false → ∀ k ∈ keys, k.score = c.minusInf) →
    ∀ column, c.same (c.answer lanes ((blocks.filter runs).foldl c.step start) column)
      (c.answer lanes (blocks.foldl c.step start) column) := by
  intro h
  have h : exact.answer 0 ⟨.real 0, fun _ => .real 1, fun _ => .real 1⟩ 0 =
      exact.answer 0 (exact.step ⟨.real 0, fun _ => .real 1, fun _ => .real 1⟩ [⟨.minusInf, 0, fun _ => .inf⟩]) 0 :=
    h exact 0 ⟨.real 0, fun _ => .real 1, fun _ => .real 1⟩ [[⟨.minusInf, 0, fun _ => .inf⟩]] (fun _ => false) trivial
      (by simp) (by simp [exact]) 0
  have l : exact.largest (.real 0) [.minusInf] = .real 0 := by simp [exact, larger, Num.less]
  have e : exact.mul (.real 0) .inf = .nan := by simp [exact, HMul.hMul, Mul.mul, Num.mul, Num.infTimes]
  have n (x : ℝ) : exact.add (.real x) .nan = .nan := rfl
  have d (x : ℝ) : exact.div .nan (.real x) = .nan := rfl
  norm_num [Chip.step, Chip.answer, l, e, n, d, ratio_real, ratio_hidden, mul_real, add_real, half_num, div_real] at h
