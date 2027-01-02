import Model.Numbers
import Model.Tools

/-!
# Softmax attention in one walk, for numbers that have two zeros

The same kernel as in `Model/OneKernel.lean`. The rules there say that dividing by 0 and by -0 gives the same. Real
chips give infinity and minus infinity. Here that isn't asked. Instead the rules say which numbers have no minus
sign, and that weights never get one.
-/

namespace ComputeProofs.SignedKernel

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
  /-- No minus sign: not below 0, and not -0. NaN counts as well. -/
  plus : F → Prop
  /-- Equal, or both are 0 or -0, or both are NaN. -/
  same : F → F → Prop
  same_equal : Equivalence same
  same_add {a b x y} : same a b → same x y → same (add a x) (add b y)
  same_mul {a b x y} : same a b → same x y → same (mul a x) (mul b y)
  /-- Only for divisors without a minus sign: 1 / 0 is infinity, and 1 / -0 is minus infinity. -/
  same_div {a b x y} : same a b → same x y → plus x → plus y → same (div a x) (div b y)
  same_nan {a b} : nan a → nan b → same a b
  nan_add {a b} : nan a ∨ nan b → nan (add a b)
  nan_mul {a b} : nan a → nan (mul a b)
  nan_div {a b} : nan b → nan (div a b)
  mul_one (a) : same (mul a one) a
  add_zero {a z} : zero z → same (add a z) a
  zero_mul {z a} : zero z → finite a → zero (mul z a)
  zero_half {z} : zero z → zero (half z)
  plus_add {a b} : plus a → plus b → plus (add a b)
  plus_mul {a b} : plus a → plus b → plus (mul a b)
  plus_ratio (a b) : plus (ratio a b)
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

end ComputeProofs.SignedKernel
