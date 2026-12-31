import Model.Numbers

/-! Skipping keys that a mask hides, as in agentic-attention's `passes/skip_masked.py`. -/

namespace ComputeProofs.Masked

/-- Numbers as a chip has them, rounded or not. We only ask for the few rules that skipping needs,
and don't ask that sums may be reordered. There may be more than one zero, such as 0 and -0. -/
structure Chip (F : Type) where
  add : F → F → F
  mul : F → F → F
  exp : F → F
  /-- to 16 bits (`true`) or to 32 bits (`false`) -/
  convert : Bool → F → F
  /-- `a < b` -/
  less : F → F → Prop
  start : F
  minusInf : F
  finite : F → Prop
  positive : F → Prop
  zero : F → Prop
  /-- What a running total can be: anything but -0. -/
  total : F → Prop
  minusInf_add {a} : finite a → add minusInf a = minusInf
  minusInf_mul {a} : positive a → mul minusInf a = minusInf
  minusInf_convert (b) : convert b minusInf = minusInf
  exp_minusInf : zero (exp minusInf)
  zero_mul {z a} : zero z → finite a → zero (mul z a)
  zero_convert {z} (b) : zero z → zero (convert b z)
  total_start : total start
  total_add {t} (x) : total t → total (add t x)
  add_zero {t z} : total t → zero z → add t z = t
  /-- Nothing is below minus infinity. A comparison with NaN is false too. -/
  not_less_minusInf (a) : ¬ less a minusInf

/-- What can happen to a number on its way: `+ a`, `* a`, or a conversion. -/
inductive Step (F : Type)
  | add (a : F)
  | mul (a : F)
  | convert (to16 : Bool)

/-- One key. `before` is what happens to its score before the exp, in any order: scaling, and
taking away the row's maximum. `after` is what the weight is multiplied with: 1 / the row's sum, the
value, and so on. -/
structure Key (F : Type) where
  hidden : Bool
  score : F
  before : List (Step F)
  after : List (Step F)

variable {F : Type} (c : Chip F)

def Chip.step (x : F) : Step F → F
  | .add a => c.add x a
  | .mul a => c.mul x a
  | .convert b => c.convert b x

/-- The score that goes into the exp, or into the maximum. A mask turns it into minus infinity. -/
def Chip.score (k : Key F) : F := k.before.foldl c.step (if k.hidden then c.minusInf else k.score)

/-- What one key adds to one number of the answer. -/
def Chip.term (k : Key F) : F := k.after.foldl c.step (c.exp (c.score k))

/-- One key after the other. -/
def Chip.sum (keys : List (Key F)) : F := (keys.map c.term).foldl c.add c.start

/-- `(a < b) ? b : a`, the way the maximum is written on OpenCL. With NaN the order matters. -/
noncomputable def Chip.max (a b : F) : F := open Classical in if c.less a b then b else a

/-- The row's maximum, with the running maximum on the left. -/
noncomputable def Chip.maximum (keys : List (Key F)) : F := (keys.map c.score).foldl c.max c.minusInf

/-- The same with the running maximum on the right. -/
noncomputable def Chip.maximumRight (keys : List (Key F)) : F :=
  (keys.map c.score).foldl (fun m x => c.max x m) c.minusInf

/-- Before the exp: only add finite numbers, and only multiply with positive ones. -/
def Chip.fineBefore : Step F → Prop
  | .add a => c.finite a
  | .mul a => c.positive a
  | .convert _ => True

/-- After the exp: only multiply, and only with finite numbers. -/
def Chip.fineAfter : Step F → Prop
  | .add _ => False
  | .mul a => c.finite a
  | .convert _ => True

/-- Exact numbers with infinity and NaN follow the rules, so the rules don't contradict each other. -/
noncomputable def exact : Chip Num where
  add := (· + ·)
  mul := (· * ·)
  exp := Num.exp
  convert _ x := x
  less := Num.less
  start := 0
  minusInf := .minusInf
  finite := Num.finite
  positive | .real x => 0 < x | _ => False
  zero x := x = .real 0
  total _ := True
  minusInf_add {a} h := by cases a <;> first | rfl | exact h.elim
  minusInf_mul {a} h := by
    cases a with
    | real x =>
      change Num.infTimes (-x) = _
      have h : 0 < x := h
      simp [Num.infTimes, h, h.le]
    | _ => exact h.elim
  minusInf_convert _ := rfl
  exp_minusInf := rfl
  zero_mul {z a} hz h := by
    subst hz
    cases a with
    | real x => exact congrArg Num.real (MulZeroClass.zero_mul x)
    | _ => exact h.elim
  zero_convert _ h := h
  total_start := trivial
  total_add _ _ := trivial
  add_zero {t z} _ h := by
    subst h
    cases t with
    | real x => exact congrArg Num.real (_root_.add_zero x)
    | _ => rfl
  not_less_minusInf a := by cases a <;> exact id

end ComputeProofs.Masked
