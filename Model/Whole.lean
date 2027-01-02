import Mathlib.Data.Int.Bitwise
import Model.Asked

/-!
# Whole numbers, as chips have them

For questions about whole numbers of 8 to 64 bits, translated by `tools/translate.py`. The rules:

- A result that is too large or too small wraps around. Or it has no answer, if the question says so. In C that's the rule for
  numbers with a sign, and compilers may count on it.
- Dividing by 0, a quotient that doesn't fit, and shifting by less than 0 or by all bits or more have no answer. Chips and
  programming languages do different things there. Whatever calculates with "no answer" has no answer either.
- True and false are the numbers 1 and 0 here, so that a comparison can have no answer too: `x // 0 > 3` has none. Only
  `choose`, which is Python's `where`, may ignore a missing answer: the one on the side that it doesn't take.
- `keep` is what numbers of another kind keep of a result: Python's `cast(x, "int8")`, which wraps around, or `must_fit`, which
  has no answer if `x` doesn't fit. So a question without a limit can use several kinds of numbers.
- `//` and `%` round down, as in Python. `divide_toward_0` and `rest_toward_0` are the ones of C.

Nothing is rounded, so Lean can run the same definitions that a proof is about.
-/

namespace ComputeProofs.Asked

/-- How many bits, or none if numbers never get too large. Whether there are numbers below 0. And whether a number that
doesn't fit wraps around, or is no answer. -/
structure Kind where
  bits : Option ℕ
  signed : Bool
  wraps : Bool := true

namespace Kind

/-- Wraps around, if `x` doesn't fit. -/
def wrap (k : Kind) (x : ℤ) : ℤ :=
  match k with
  | ⟨.none, _, _⟩ => x
  | ⟨.some b, true, _⟩ => (x + 2 ^ (b - 1)) % 2 ^ b - 2 ^ (b - 1)
  | ⟨.some b, false, _⟩ => x % 2 ^ b

/-- What is kept of a result. -/
def store (k : Kind) (x : ℤ) : Option ℤ := if k.wraps || decide (k.wrap x = x) then .some (k.wrap x) else .none

abbrev int8 : Kind := { bits := .some 8, signed := true }
abbrev int16 : Kind := { bits := .some 16, signed := true }
abbrev int32 : Kind := { bits := .some 32, signed := true }
abbrev uint8 : Kind := { bits := .some 8, signed := false }
abbrev uint16 : Kind := { bits := .some 16, signed := false }
abbrev uint32 : Kind := { bits := .some 32, signed := false }
abbrev int64 : Kind := { bits := .some 64, signed := true }
abbrev uint64 : Kind := { bits := .some 64, signed := false }
/-- The same kind, but a result that doesn't fit is no answer. -/
abbrev strict (k : Kind) : Kind := { k with wraps := false }
/-- Numbers that never get too large. `applies` is always worked out in these. -/
abbrev whole : Kind := { bits := .none, signed := true }

end Kind

/-- A whole number of this kind, or no answer. -/
@[ext] structure Whole (k : Kind) where
  value : Option ℤ

namespace Whole
variable {k : Kind}

def of (x : ℤ) : Whole k := ⟨.some x⟩

def noAnswer : Whole k := ⟨.none⟩

/-- One step that has an answer for all numbers. -/
def one (f : ℤ → ℤ) (a : Whole k) : Whole k := ⟨a.value.bind fun x => k.store (f x)⟩

def two (f : ℤ → ℤ → ℤ) (a b : Whole k) : Whole k :=
  ⟨a.value.bind fun x => b.value.bind fun y => k.store (f x y)⟩

/-- A step that only has an answer if `ok`. -/
def only (ok : ℤ → ℤ → Bool) (f : ℤ → ℤ → ℤ) (a b : Whole k) : Whole k :=
  ⟨a.value.bind fun x => b.value.bind fun y => if ok x y then k.store (f x y) else .none⟩

/-- A question about two numbers: 1 for yes, 0 for no. -/
def ask (f : ℤ → ℤ → Bool) (a b : Whole k) : Whole k :=
  ⟨a.value.bind fun x => b.value.bind fun y => .some (if f x y then 1 else 0)⟩

/-- `a` where `c` is true, and `b` where it's 0. -/
def choose (c a b : Whole k) : Whole k := ⟨c.value.bind fun x => if x = 0 then b.value else a.value⟩

/-- Does the quotient `q` of a division by `y` exist, and fit? -/
def divides (k : Kind) (y q : ℤ) : Bool := decide (y ≠ 0) && decide (k.wrap q = q)

def shifts (k : Kind) (by_ : ℤ) : Bool :=
  decide (0 ≤ by_) && match k.bits with
    | .none => true
    | .some b => decide (by_ < b)

/-- Where the old version has an answer, the new one has the same. -/
def Agree (before after : Whole k) : Prop := before.value = .none ∨ after.value = before.value

instance (a b : Whole k) : Decidable (Agree a b) := inferInstanceAs (Decidable (_ ∨ _))

end Whole

/-- Whole numbers have everything of `Calc` that makes sense for them. The rest has no answer, or is false, and the
translation refuses it. -/
instance {k : Kind} : Calc (Whole k) where
  rat q := if q.den = 1 then ⟨k.store q.num⟩ else .noAnswer
  inf := .noAnswer
  nan := .noAnswer
  add := .two (· + ·)
  sub := .two (· - ·)
  mul := .two (· * ·)
  div _ _ := .noAnswer
  neg := .one (- ·)
  abs := .one fun x => |x|
  exp _ := .noAnswer
  exp2 _ := .noAnswer
  log _ := .noAnswer
  log2 _ := .noAnswer
  sqrt _ := .noAnswer
  pow _ _ := .noAnswer
  less _ _ := false
  equal _ _ := false

/-- What only whole numbers can do. -/
class WholeCalc (F : Type) extends Calc F where
  /-- `a // b` -/
  divide : F → F → F
  /-- `a % b` -/
  rest : F → F → F
  divideToward0 : F → F → F
  restToward0 : F → F → F
  left : F → F → F
  right : F → F → F
  both : F → F → F
  either : F → F → F
  oneOf : F → F → F
  flip : F → F
  /-- true and false as numbers -/
  truth : Bool → F
  below : F → F → F
  atMost : F → F → F
  same : F → F → F
  differ : F → F → F
  /-- `a & b` for true and false -/
  also : F → F → F
  /-- `a | b` for true and false -/
  orElse : F → F → F
  /-- `~a` for true and false -/
  opposite : F → F
  choose : F → F → F → F
  /-- What numbers of this kind keep of it. -/
  keep : Kind → F → F
  larger : F → F → F
  smaller : F → F → F

instance {k : Kind} : WholeCalc (Whole k) where
  divide := .only (fun x y => Whole.divides k y (x.fdiv y)) Int.fdiv
  rest := .only (fun x y => Whole.divides k y (x.fdiv y)) Int.fmod
  divideToward0 := .only (fun x y => Whole.divides k y (x.tdiv y)) Int.tdiv
  restToward0 := .only (fun x y => Whole.divides k y (x.tdiv y)) Int.tmod
  left := .only (fun _ y => Whole.shifts k y) fun x y => x * 2 ^ y.toNat
  right := .only (fun _ y => Whole.shifts k y) fun x y => x / 2 ^ y.toNat
  both := .two Int.land
  either := .two Int.lor
  oneOf := .two Int.xor
  flip a := ⟨a.value.map fun x => k.wrap (-x - 1)⟩
  truth x := ⟨.some (if x then 1 else 0)⟩
  below := .ask fun x y => decide (x < y)
  atMost := .ask fun x y => decide (x ≤ y)
  same := .ask fun x y => decide (x = y)
  differ := .ask fun x y => decide (x ≠ y)
  also := .ask fun x y => decide (x ≠ 0) && decide (y ≠ 0)
  orElse := .ask fun x y => decide (x ≠ 0) || decide (y ≠ 0)
  opposite a := ⟨a.value.map fun x => if x = 0 then 1 else 0⟩
  choose := .choose
  keep other a := ⟨a.value.bind fun x => (other.store x).bind k.store⟩
  larger a b := ⟨a.value.bind fun x => b.value.map fun y => max x y⟩
  smaller a b := ⟨a.value.bind fun x => b.value.map fun y => min x y⟩

namespace WholeCalc
variable {F : Type} [WholeCalc F]

/-- The largest of `f 0`, `f 1`, ..., `n` numbers. -/
def largest (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => larger t (f i)) (f 0)
def smallest (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => smaller t (f i)) (f 0)
/-- Are all of them true? -/
def every (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => also t (f i)) (truth true)
def some (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => orElse t (f i)) (truth false)

end WholeCalc

/-! For proofs: what the signs and words of a question are for whole numbers. -/

namespace Whole
variable {k : Kind} (a b c : Whole k)

theorem add_eq : a + b = two (· + ·) a b := rfl
theorem sub_eq : a - b = two (· - ·) a b := rfl
theorem mul_eq : a * b = two (· * ·) a b := rfl
theorem neg_eq : -a = one (- ·) a := rfl
theorem abs_eq : Calc.abs a = one (fun x => |x|) a := rfl
theorem truth_eq (x : Bool) : (WholeCalc.truth x : Whole k) = ⟨.some (if x then 1 else 0)⟩ := rfl
theorem below_eq : WholeCalc.below a b = ask (fun x y => decide (x < y)) a b := rfl
theorem atMost_eq : WholeCalc.atMost a b = ask (fun x y => decide (x ≤ y)) a b := rfl
theorem same_eq : WholeCalc.same a b = ask (fun x y => decide (x = y)) a b := rfl
theorem differ_eq : WholeCalc.differ a b = ask (fun x y => decide (x ≠ y)) a b := rfl
theorem also_eq : WholeCalc.also a b = ask (fun x y => decide (x ≠ 0) && decide (y ≠ 0)) a b := rfl
theorem orElse_eq : WholeCalc.orElse a b = ask (fun x y => decide (x ≠ 0) || decide (y ≠ 0)) a b := rfl
theorem opposite_eq : WholeCalc.opposite a = ⟨a.value.map fun x => if x = 0 then 1 else 0⟩ := rfl
theorem choose_eq : WholeCalc.choose c a b = choose c a b := rfl
theorem keep_eq (other : Kind) : WholeCalc.keep other a = ⟨a.value.bind fun x => (other.store x).bind k.store⟩ := rfl
theorem larger_eq : WholeCalc.larger a b = ⟨a.value.bind fun x => b.value.map fun y => max x y⟩ := rfl
theorem smaller_eq : WholeCalc.smaller a b = ⟨a.value.bind fun x => b.value.map fun y => min x y⟩ := rfl
theorem rat_eq (q : ℚ) : (Calc.rat q : Whole k) = if q.den = 1 then ⟨k.store q.num⟩ else noAnswer := rfl
theorem divide_eq : WholeCalc.divide a b = only (fun x y => divides k y (x.fdiv y)) Int.fdiv a b := rfl
theorem rest_eq : WholeCalc.rest a b = only (fun x y => divides k y (x.fdiv y)) Int.fmod a b := rfl
theorem divideToward0_eq : WholeCalc.divideToward0 a b = only (fun x y => divides k y (x.tdiv y)) Int.tdiv a b := rfl
theorem restToward0_eq : WholeCalc.restToward0 a b = only (fun x y => divides k y (x.tdiv y)) Int.tmod a b := rfl
theorem left_eq : WholeCalc.left a b = only (fun _ y => shifts k y) (fun x y => x * 2 ^ y.toNat) a b := rfl
theorem right_eq : WholeCalc.right a b = only (fun _ y => shifts k y) (fun x y => x / 2 ^ y.toNat) a b := rfl
theorem both_eq : WholeCalc.both a b = two Int.land a b := rfl
theorem either_eq : WholeCalc.either a b = two Int.lor a b := rfl
theorem oneOf_eq : WholeCalc.oneOf a b = two Int.xor a b := rfl
theorem flip_eq : WholeCalc.flip a = ⟨a.value.map fun x => k.wrap (-x - 1)⟩ := rfl

end Whole

end ComputeProofs.Asked
