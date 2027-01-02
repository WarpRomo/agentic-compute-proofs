import Claim
import Model.Asked
import Model.Tools

open ComputeProofs SignedKernel Asked

/-- 0 or -0 -/
def zeroOrMinus (x : Ieee ℝ) : Prop := x = .real 0 ∨ x = .minusZero

/-- Equal, or both are 0 or -0. -/
def sameNum (x y : Ieee ℝ) : Prop := x = y ∨ zeroOrMinus x ∧ zeroOrMinus y

noncomputable def bigger (a b : Ieee ℝ) : Ieee ℝ := if a.less b then b else a

theorem mem_largest (l : List (Ieee ℝ)) : ∀ a, l.foldl bigger a = a ∨ l.foldl bigger a ∈ l := by
  induction l with
  | nil => simp
  | cons x l ih =>
    intro a
    rcases ih (bigger a x) with h | h
    · rw [List.foldl_cons, h]
      by_cases hx : a.less x <;> simp [bigger, hx]
    · exact .inr (List.mem_cons_of_mem _ h)

theorem hidden_largest (l : List (Ieee ℝ)) (h : ∀ x ∈ l, x = .minusInf) (a : Ieee ℝ) : l.foldl bigger a = a := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    have hx : bigger a x = a := by
      rw [h x List.mem_cons_self]
      cases a <;> simp [bigger, Ieee.less]
    rw [List.foldl_cons, hx]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

/-- Exact numbers with infinity, NaN, 0 and -0 follow the rules. -/
noncomputable def chip : Chip (Ieee ℝ) where
  add := .add
  mul := .mul
  div := .div
  half x := x
  ratio score top := .exp (.add score (.neg top))
  largest a l := l.foldl bigger a
  one := .real 1
  minusInf := .minusInf
  finite x := x.finite = true
  zero := zeroOrMinus
  nan x := x = .nan
  plus x := x.minus = false
  same := sameNum
  same_equal := ⟨fun _ => .inl rfl, fun h => h.elim (.inl ·.symm) (.inr ·.symm), by
    rintro x y z (rfl | ⟨h, k⟩) (rfl | ⟨m, n⟩)
    · exact .inl rfl
    · exact .inr ⟨m, n⟩
    · exact .inr ⟨h, k⟩
    · exact .inr ⟨h, n⟩⟩
  same_add := by
    rintro a b x y (rfl | ⟨rfl | rfl, rfl | rfl⟩) (rfl | ⟨rfl | rfl, rfl | rfl⟩) <;>
      first
      | exact .inl rfl
      | (cases a <;> simp [sameNum, zeroOrMinus, Ieee.add, Ieee.val])
      | (cases x <;> simp [sameNum, zeroOrMinus, Ieee.add, Ieee.val])
      | simp [sameNum, zeroOrMinus, Ieee.add, Ieee.val]
  same_mul := by
    rintro a b x y (rfl | ⟨rfl | rfl, rfl | rfl⟩) (rfl | ⟨rfl | rfl, rfl | rfl⟩) <;>
      first
      | exact .inl rfl
      | (cases a <;> simp [sameNum, zeroOrMinus, Ieee.mul, Ieee.val, Ieee.finiteWith, Ieee.finite, em])
      | (cases x <;> simp [sameNum, zeroOrMinus, Ieee.mul, Ieee.val, Ieee.finiteWith, em])
      | simp [sameNum, zeroOrMinus, Ieee.mul, Ieee.val, Ieee.finiteWith, em]
  same_div := by
    rintro a b x y (rfl | ⟨h, k⟩) (rfl | ⟨rfl | rfl, rfl | rfl⟩) hx hy
    · exact .inl rfl
    · exact .inl rfl
    · simp [Ieee.minus] at hy
    · simp [Ieee.minus] at hx
    · exact .inl rfl
    · rcases h with rfl | rfl <;> rcases k with rfl | rfl <;> cases x <;>
        simp_all [sameNum, zeroOrMinus, Ieee.div, Ieee.val, Ieee.finiteWith, Ieee.minus] <;>
        split_ifs <;> simp_all
    · rcases h with rfl | rfl <;> rcases k with rfl | rfl <;> simp [sameNum, Ieee.div, Ieee.val]
    · simp [Ieee.minus] at hy
    · simp [Ieee.minus] at hx
    · simp [Ieee.minus] at hy
  same_nan h k := .inl (h.trans k.symm)
  nan_add {a b} h := by rcases h with rfl | rfl <;> first | rfl | (cases a <;> rfl)
  nan_mul {a b} h := by subst h; rfl
  nan_div {a b} h := by subst h; cases a <;> rfl
  mul_one a := by
    cases a <;> simp [sameNum, zeroOrMinus, Ieee.mul, Ieee.val, Ieee.finiteWith, Ieee.finite, Ieee.minus, Ieee.infWith]
    split_ifs <;> simp_all
  add_zero {a z} h := by rcases h with rfl | rfl <;> cases a <;> simp [sameNum, zeroOrMinus, Ieee.add, Ieee.val]
  zero_mul {z a} h k := by
    rcases h with rfl | rfl <;> cases a <;> simp_all [zeroOrMinus, Ieee.mul, Ieee.val, Ieee.finiteWith, Ieee.finite, em]
  zero_half h := h
  plus_add {a b} h k := by
    cases a <;> cases b <;> simp_all [Ieee.add, Ieee.minus, Ieee.val, add_nonneg]
  plus_mul {a b} h k := by
    cases a <;> cases b <;> simp only [Ieee.minus, decide_eq_false_iff_not, reduceCtorEq] at h k <;>
      simp only [Ieee.mul, Ieee.minus, Ieee.val, Ieee.finite, Ieee.finiteWith, Ieee.infWith, h, k] <;>
      split_ifs <;> simp_all [mul_nonneg]
  plus_ratio a b := by
    generalize Ieee.add a (Ieee.neg b) = x
    cases x <;> simp [Ieee.exp, Ieee.minus, Functions.exp, Real.exp_nonneg]
  largest_mem a l := mem_largest l a
  largest_hidden _ h := hidden_largest _ h _
  ratio_self {a} h := by
    cases a <;> simp_all [Ieee.neg, Ieee.add, Ieee.exp, Ieee.val, Ieee.finite, Functions.exp]
    split_ifs <;> simp_all
  ratio_hidden {a} h := by
    cases a <;> simp_all [zeroOrMinus, Ieee.neg, Ieee.add, Ieee.exp, Ieee.val, Ieee.finite, Functions.exp]
    split_ifs <;> simp_all
  ratio_bad {a} h := by
    cases a <;> simp_all [Ieee.neg, Ieee.add, Ieee.exp, Ieee.finite]

/-- Scores 0 and 0 with the values 3 and 5, then two hidden keys, then the larger score log 2 with the value 10. The
hidden values are below 0, so a hidden key adds -0. -/
noncomputable def blocks : List (List (Key (Ieee ℝ))) :=
  [[⟨.real 0, 0, fun _ => .real 3⟩, ⟨.real 0, 1, fun _ => .real 5⟩],
   [⟨.minusInf, 0, fun _ => .real (-7)⟩, ⟨.minusInf, 1, fun _ => .real (-9)⟩],
   [⟨.minusInf, 0, fun _ => .real (-6)⟩, ⟨.real (Real.log 2), 1, fun _ => .real 10⟩]]

def start : State (Ieee ℝ) := ⟨.real 0, fun _ => .real 0, fun _ => .real 0⟩

/-- A block runs if any of its keys is visible. -/
def runs (keys : List (Key (Ieee ℝ))) : Bool := keys.any fun k => match k.score with | .minusInf => false | _ => true

theorem fine : (chip.finite start.top ∧ ∀ lane, chip.plus (start.weight lane)) ∧
    (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ 1) ∧
    ∀ keys ∈ blocks, runs keys = false →
      ∀ k ∈ keys, k.score = chip.minusInf ∧ ∀ column, chip.finite (k.value column) := by
  refine ⟨⟨rfl, fun _ => ?_⟩, ?_, ?_⟩ <;> simp [blocks, runs, chip, start, Ieee.finite, Ieee.minus]

theorem add_real (a b : ℝ) : chip.add (.real a) (.real b) = .real (a + b) := rfl
theorem add_minusZero (a : ℝ) : chip.add (.real a) .minusZero = .real a := congrArg Ieee.real (add_zero a)
theorem mul_real (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) : chip.mul (.real a) (.real b) = .real (a * b) := by
  simp only [chip, Ieee.mul, Ieee.minus, Ieee.val, Ieee.finiteWith, not_lt.mpr ha, not_lt.mpr hb]
  split_ifs with h <;> simp_all
theorem mul_minus (b : ℝ) (hb : b < 0) : chip.mul (.real 0) (.real b) = .minusZero := by
  simp [chip, Ieee.mul, Ieee.minus, Ieee.val, Ieee.finiteWith, hb]
theorem half_num (x : Ieee ℝ) : chip.half x = x := rfl
theorem div_real (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : chip.div (.real a) (.real b) = .real (a / b) := by
  simp [chip, Ieee.div, Ieee.val, Ieee.finiteWith, ha.ne', hb.ne']
theorem ratio_real (a b : ℝ) : chip.ratio (.real a) (.real b) = .real (Real.exp (a - b)) := by
  by_cases h : b = 0 <;> simp [chip, Ieee.neg, h, Ieee.add, Ieee.exp, Ieee.val, Functions.exp, sub_eq_add_neg]
theorem ratio_hidden (b : ℝ) : chip.ratio .minusInf (.real b) = .real 0 := by
  by_cases h : b = 0 <;> simp [chip, Ieee.neg, h, Ieee.add, Ieee.exp]
theorem log_2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
theorem exp_log_2 : Real.exp (-Real.log 2) = 1 / 2 := by rw [Real.exp_neg, Real.exp_log (by norm_num)]; norm_num
theorem largest_1 : chip.largest (.real 0) [.real 0, .real 0] = .real 0 := by simp [chip, bigger, Ieee.less]
theorem largest_2 : chip.largest (.real 0) [.minusInf, .minusInf] = .real 0 := by simp [chip, bigger, Ieee.less]
theorem largest_3 : chip.largest (.real 0) [.minusInf, .real (Real.log 2)] = .real (Real.log 2) := by
  simp [chip, bigger, Ieee.less, Ieee.val, log_2]

theorem answer : chip.answer 1 (blocks.foldl chip.step start) 0 = .real 7 := by
  norm_num [blocks, start, Chip.step, Chip.answer, largest_1, largest_2, largest_3, ratio_real, ratio_hidden, mul_real,
    mul_minus, add_minusZero, add_real, half_num, exp_log_2, div_real, List.range_succ]

/-- With exact numbers and two zeros: the second block is skipped and the others run, a larger score turns up on the way,
and the answer is (3 + 5 + 2 * 10) / (1 + 1 + 2). -/
theorem not_empty :
    ((chip.finite start.top ∧ ∀ lane, chip.plus (start.weight lane)) ∧
      (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ 1) ∧
      ∀ keys ∈ blocks, runs keys = false →
        ∀ k ∈ keys, k.score = chip.minusInf ∧ ∀ column, chip.finite (k.value column)) ∧
    blocks.map runs = [true, false, true] ∧ chip.answer 1 (blocks.foldl chip.step start) 0 = .real 7 :=
  ⟨fine, rfl, answer⟩

/-- Wrong: a block is skipped as soon as one of its keys is hidden. -/
def WrongClaim : Prop :=
  ∀ {F : Type} (c : Chip F) (lanes : ℕ) (start : State F) (blocks : List (List (Key F)))
    (runs : List (Key F) → Bool),
    c.finite start.top → (∀ lane, c.plus (start.weight lane)) →
    (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ lanes) →
    (∀ keys ∈ blocks, runs keys = false →
      (∃ k ∈ keys, k.score = c.minusInf) ∧ ∀ k ∈ keys, ∀ column, c.finite (k.value column)) →
    ∀ column, c.same (c.answer lanes ((blocks.filter runs).foldl c.step start) column)
      (c.answer lanes (blocks.foldl c.step start) column)

/-- A block runs if all of its keys are visible. -/
def wrongRuns (keys : List (Key (Ieee ℝ))) : Bool :=
  keys.all fun k => match k.score with | .minusInf => false | _ => true

/-- With the same three blocks only the first one runs, and it gives (3 + 5) / 2 and not 7. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := h chip 1 start blocks wrongRuns fine.1.1 fine.1.2 fine.2.1
    (by simp [blocks, wrongRuns, chip, Ieee.finite]) 0
  rw [answer] at h
  have h : sameNum (chip.answer 1 ((blocks.filter wrongRuns).foldl chip.step start) 0) (.real 7) := h
  norm_num [blocks, wrongRuns, start, Chip.step, Chip.answer, largest_1, ratio_real, mul_real, add_real, half_num,
    div_real, List.range_succ, sameNum, zeroOrMinus] at h

/-- Without "the total starts without a minus sign" it's false: a total of -0 gives 1 / -0, minus infinity, and a hidden
key turns it into 1 / 0, infinity. -/
theorem condition_needed : ¬ ∀ {F : Type} (c : Chip F) (lanes : ℕ) (start : State F) (blocks : List (List (Key F)))
    (runs : List (Key F) → Bool),
    c.finite start.top →
    (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ lanes) →
    (∀ keys ∈ blocks, runs keys = false →
      ∀ k ∈ keys, k.score = c.minusInf ∧ ∀ column, c.finite (k.value column)) →
    ∀ column, c.same (c.answer lanes ((blocks.filter runs).foldl c.step start) column)
      (c.answer lanes (blocks.foldl c.step start) column) := by
  intro h
  let s : State (Ieee ℝ) := ⟨.real 0, fun _ => .minusZero, fun _ => .real 1⟩
  have h : sameNum (chip.answer 0 s 0) (chip.answer 0 (chip.step s [⟨.minusInf, 0, fun _ => .real 1⟩]) 0) :=
    h chip 0 s [[⟨.minusInf, 0, fun _ => .real 1⟩]] (fun _ => false) rfl (by simp) (by simp [chip, Ieee.finite]) 0
  have l : chip.largest (.real 0) [.minusInf] = .real 0 := by simp [chip, bigger, Ieee.less]
  have m : chip.mul .minusZero (.real 1) = .minusZero := by simp [chip, Ieee.mul, Ieee.minus, Ieee.val, Ieee.finiteWith]
  have a : chip.add .minusZero (.real 0) = .real 0 := congrArg Ieee.real (add_zero 0)
  have d : chip.div (.real 1) (.real 0) = .inf := by simp [chip, Ieee.div, Ieee.minus, Ieee.val, Ieee.infWith]
  have e : chip.div (.real 1) .minusZero = .minusInf := by simp [chip, Ieee.div, Ieee.minus, Ieee.val, Ieee.infWith]
  simp [s, Chip.step, Chip.answer, l, m, a, d, e, ratio_real, ratio_hidden, mul_real, add_real, half_num, sameNum,
    zeroOrMinus] at h
