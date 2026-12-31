import Model.Numbers
import Model.Tools

/-!
# Softmax attention in one walk, as in agentic-attention's `passes/one_kernel.py`

The largest score of a row isn't known until the end. So the kernel divides by the largest score so
far, and when a larger one turns up, it scales down what it has summed already. Several lanes share
a row: each has its own part of the total, and they compare to agree on the largest score.
-/

namespace ComputeProofs.OneKernel

/-- Numbers as a chip has them, rounded or not. These are the only rules we ask for. -/
structure Chip (F : Type) where
  add : F → F → F
  mul : F → F → F
  div : F → F → F
  /-- to 16 bits -/
  half : F → F
  /-- `exp (score - top)` -/
  ratio : F → F → F
  /-- The largest of a number and a list. Lanes may compare in any order, and NaN may get lost. -/
  largest : F → List F → F
  one : F
  minusInf : F
  finite : F → Prop
  zero : F → Prop
  nan : F → Prop
  /-- Equal, or both are 0 or -0, or both are NaN. -/
  same : F → F → Prop
  same_equal : Equivalence same
  same_add {a b x y} : same a b → same x y → same (add a x) (add b y)
  same_mul {a b x y} : same a b → same x y → same (mul a x) (mul b y)
  same_div {a b x y} : same a b → same x y → same (div a x) (div b y)
  same_nan {a b} : nan a → nan b → same a b
  nan_add {a b} : nan a ∨ nan b → nan (add a b)
  nan_mul {a b} : nan a → nan (mul a b)
  nan_div {a b} : nan b → nan (div a b)
  mul_one (a) : same (mul a one) a
  add_zero {a z} : zero z → same (add a z) a
  zero_mul {z a} : zero z → finite a → zero (mul z a)
  zero_half {z} : zero z → zero (half z)
  /-- The largest number is one of those that were compared. -/
  largest_mem (a l) : largest a l = a ∨ largest a l ∈ l
  largest_hidden {a l} : finite a → (∀ x ∈ l, x = minusInf) → largest a l = a
  ratio_self {a} : finite a → ratio a a = one
  ratio_hidden {a} : finite a → zero (ratio minusInf a)
  /-- infinity - infinity is NaN, and so is everything with NaN. -/
  ratio_bad {a} : ¬ finite a → nan (ratio a a)

/-- One key: its score (minus infinity if it's hidden), which lane works on it, and its values. -/
structure Key (F : Type) where
  score : F
  lane : ℕ
  value : ℕ → F

/-- What the kernel remembers for one row. -/
structure State (F : Type) where
  top : F
  /-- each lane's part of the total -/
  weight : ℕ → F
  /-- the mixed values, one per column -/
  sums : ℕ → F

variable {F : Type} (c : Chip F)

/-- One block of keys. -/
def Chip.step (s : State F) (keys : List (Key F)) : State F :=
  let best := c.largest s.top (keys.map Key.score)
  let shrink := c.ratio s.top best
  { top := best
    weight := fun lane =>
      ((keys.filter (·.lane = lane)).map fun k => c.ratio k.score best).foldl c.add
        (c.mul (s.weight lane) shrink)
    sums := fun column =>
      (keys.map fun k => c.mul (c.half (c.ratio k.score best)) (k.value column)).foldl c.add
        (c.mul (s.sums column) shrink) }

/-- One number of the answer: the lanes join their parts of the total, and the sum is divided by it. -/
def Chip.answer (lanes : ℕ) (s : State F) (column : ℕ) : F :=
  c.div (s.sums column) (((List.range lanes).map s.weight).foldl c.add (s.weight lanes))

open Classical in
/-- `(a < b) ? b : a` -/
noncomputable def larger (a b : Num) : Num := if a.less b then b else a

/-- `1 / a` -/
noncomputable def inverse : Num → Num
  | .real x => if x = 0 then .inf else .real x⁻¹
  | .inf | .minusInf => .real 0
  | .nan => .nan

theorem largest_mem (l : List Num) : ∀ a, l.foldl larger a = a ∨ l.foldl larger a ∈ l := by
  induction l with
  | nil => simp
  | cons x l ih =>
    intro a
    rcases ih (larger a x) with h | h
    · rw [List.foldl_cons, h]
      by_cases hx : a.less x <;> simp [larger, hx]
    · exact .inr (List.mem_cons_of_mem _ h)

theorem largest_hidden (l : List Num) (h : ∀ x ∈ l, x = .minusInf) (a : Num) :
    l.foldl larger a = a := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    have hx : larger a x = a := by
      rw [h x List.mem_cons_self]
      cases a <;> simp [larger, Num.less]
    rw [List.foldl_cons, hx]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

/-- Exact numbers with infinity and NaN follow the rules, so the rules don't contradict each other. -/
noncomputable def exact : Chip Num where
  add := (· + ·)
  mul := (· * ·)
  div a b := a * inverse b
  half x := x
  ratio s top := Num.exp (s + .real (-1) * top)
  largest a l := l.foldl larger a
  one := .real 1
  minusInf := .minusInf
  finite := Num.finite
  zero x := x = .real 0
  nan x := x = .nan
  same := Eq
  same_equal := eq_equivalence
  same_add h k := by rw [h, k]
  same_mul h k := by rw [h, k]
  same_div h k := by rw [h, k]
  same_nan h k := h.trans k.symm
  nan_add {a b} h := by rcases h with rfl | rfl <;> first | rfl | (cases a <;> rfl)
  nan_mul {a b} h := by subst h; rfl
  nan_div {a b} h := by subst h; cases a <;> rfl
  mul_one a := by
    cases a with
    | real x => exact congrArg Num.real (_root_.mul_one x)
    | nan => rfl
    | _ => simp [HMul.hMul, Mul.mul, Num.mul, Num.infTimes]
  add_zero {a z} h := by
    subst h
    cases a with
    | real x => exact congrArg Num.real (_root_.add_zero x)
    | _ => rfl
  zero_mul {z a} h k := by
    subst h
    cases a with
    | real x => exact congrArg Num.real (MulZeroClass.zero_mul x)
    | _ => exact k.elim
  zero_half h := h
  largest_mem a l := OneKernel.largest_mem l a
  largest_hidden _ h := OneKernel.largest_hidden _ h _
  ratio_self {a} h := by
    cases a with
    | real x =>
      change Num.real (Real.exp (x + -1 * x)) = _
      simp
    | _ => exact h.elim
  ratio_hidden {a} h := by
    cases a with
    | real x => rfl
    | _ => exact h.elim
  ratio_bad {a} h := by
    cases a with
    | real x => exact (h trivial).elim
    | nan => rfl
    | _ =>
      change Num.exp (Num.add _ (Num.infTimes _)) = _
      norm_num [Num.infTimes, Num.add, Num.exp]

end ComputeProofs.OneKernel
