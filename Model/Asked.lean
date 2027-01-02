import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Questions, translated from Python

`tools/translate.py` turns a question's `before` and `after` into Lean, in the words of this file. They
are written for any kind of number `F` that can calculate (`Calc F`), and we use two:

- `Ieee ℝ`, for proofs: exact numbers with infinity, NaN and -0, by the rules of IEEE 754. The only
  thing left out is rounding, so nothing overflows and nothing gets too small by itself.
- `Float`, for tests: 64-bit numbers. Here the translation can run, and is compared with the Python.

Tables are functions: `x i j` is the number in row `i` and column `j`, counted from 0.
-/

namespace ComputeProofs.Asked

/-- Functions that the real numbers have and that `Ieee` needs. -/
class Functions (K : Type) where
  exp : K → K
  exp2 : K → K
  log : K → K
  log2 : K → K
  sqrt : K → K
  /-- `x ^ y` for `x` above 0 -/
  pow : K → K → K
  /-- Is it a whole number? -/
  whole : K → Bool
  /-- Is it an odd whole number? -/
  odd : K → Bool

open Classical in
noncomputable instance : Functions ℝ :=
  ⟨Real.exp, fun x => (2 : ℝ) ^ x, Real.log, Real.logb 2, Real.sqrt, fun x y => x ^ y,
    fun x => decide (∃ n : ℤ, x = n), fun x => decide (∃ n : ℤ, x = 2 * n + 1)⟩

/-- Exact numbers as IEEE 754 has them. `real 0` is +0. -/
inductive Ieee (K : Type)
  | real (x : K)
  | minusZero
  | inf
  | minusInf
  | nan

namespace Ieee

section
variable {K : Type} [Field K] [LinearOrder K] [Functions K]

/-- The number itself. Infinity and NaN have none, and get 0. -/
def val : Ieee K → K
  | real x => x
  | _ => 0

def finite : Ieee K → Bool
  | real _ | minusZero => true
  | _ => false

/-- Is there a minus in front? -0 has one. -/
def minus : Ieee K → Bool
  | real x => decide (x < 0)
  | minusZero | minusInf => true
  | _ => false

def infWith (minus : Bool) : Ieee K := if minus then minusInf else inf

/-- `x`, or the zero with this sign. -/
def finiteWith (minus : Bool) (x : K) : Ieee K :=
  if x = 0 then (if minus then minusZero else real 0) else real x

def neg : Ieee K → Ieee K
  | real x => if x = 0 then minusZero else real (-x)
  | minusZero => real 0
  | inf => minusInf
  | minusInf => inf
  | nan => nan

def add : Ieee K → Ieee K → Ieee K
  | nan, _ | _, nan | inf, minusInf | minusInf, inf => nan
  | inf, _ | _, inf => inf
  | minusInf, _ | _, minusInf => minusInf
  | minusZero, minusZero => minusZero
  | a, b => real (a.val + b.val)

def mul (a b : Ieee K) : Ieee K :=
  let minus := a.minus ^^ b.minus
  match a, b with
  | nan, _ | _, nan => nan
  | inf, _ | minusInf, _ => if b.finite && decide (b.val = 0) then nan else infWith minus
  | _, inf | _, minusInf => if decide (a.val = 0) then nan else infWith minus
  | _, _ => finiteWith minus (a.val * b.val)

def div (a b : Ieee K) : Ieee K :=
  let minus := a.minus ^^ b.minus
  match a, b with
  | nan, _ | _, nan => nan
  | inf, _ | minusInf, _ => if b.finite then infWith minus else nan
  | _, inf | _, minusInf => finiteWith minus 0
  | _, _ =>
    if b.val = 0 then (if a.val = 0 then nan else infWith minus) else finiteWith minus (a.val / b.val)

def abs : Ieee K → Ieee K
  | real x => real |x|
  | minusZero => real 0
  | inf | minusInf => inf
  | nan => nan

/-- `a < b`. Every comparison with NaN is false. -/
def less : Ieee K → Ieee K → Bool
  | nan, _ | _, nan => false
  | inf, _ | _, minusInf => false
  | minusInf, _ | _, inf => true
  | a, b => decide (a.val < b.val)

/-- `a == b`. NaN isn't even equal to itself, and 0 is equal to -0. -/
def equal : Ieee K → Ieee K → Bool
  | nan, _ | _, nan => false
  | inf, inf | minusInf, minusInf => true
  | inf, _ | _, inf | minusInf, _ | _, minusInf => false
  | a, b => decide (a.val = b.val)

def exp : Ieee K → Ieee K
  | real x => real (Functions.exp x)
  | minusZero => real 1
  | inf => inf
  | minusInf => real 0
  | nan => nan

def exp2 : Ieee K → Ieee K
  | real x => real (Functions.exp2 x)
  | minusZero => real 1
  | inf => inf
  | minusInf => real 0
  | nan => nan

/-- A logarithm. Of 0 it's minus infinity, and below 0 there is none. -/
def logarithm (f : K → K) : Ieee K → Ieee K
  | real x => if x < 0 then nan else if x = 0 then minusInf else real (f x)
  | minusZero => minusInf
  | inf => inf
  | minusInf | nan => nan

def sqrt : Ieee K → Ieee K
  | real x => if x < 0 then nan else real (Functions.sqrt x)
  | minusZero => minusZero
  | inf => inf
  | minusInf | nan => nan

/-- `a ** b`, with the special cases of C's `pow`: `x ** 0` and `1 ** x` are 1, even for NaN. A number below 0 has only
whole powers, and the odd ones keep its sign. -/
def pow (a b : Ieee K) : Ieee K :=
  if b.finite && decide (b.val = 0) || a.finite && decide (a.val = 1) then real 1
  else
    let odd := b.finite && Functions.odd b.val
    let sign := a.minus && odd
    match a, b with
    | nan, _ | _, nan => nan
    | inf, inf | minusInf, inf => inf
    | inf, minusInf | minusInf, minusInf => real 0
    | inf, _ | minusInf, _ => if b.minus then finiteWith sign 0 else infWith sign
    | _, inf => if |a.val| = 1 then real 1 else if |a.val| < 1 then real 0 else inf
    | _, minusInf => if |a.val| = 1 then real 1 else if |a.val| < 1 then inf else real 0
    | _, _ =>
      if a.val = 0 then (if b.minus then infWith sign else finiteWith sign 0)
      else if a.val < 0 && !Functions.whole b.val then nan
      else real (if sign then -Functions.pow |a.val| b.val else Functions.pow |a.val| b.val)

end

/-- The same number. 0 and -0 count as the same, and NaN is the same as NaN. -/
def Same (a b : Ieee ℝ) : Prop :=
  match a, b with
  | nan, nan | inf, inf | minusInf, minusInf => True
  | a, b => a.finite = true ∧ b.finite = true ∧ a.val = b.val

/-- Not too large for the number type, if it is a number at all. -/
def Fits (most : ℝ) (a : Ieee ℝ) : Prop := |a.val| ≤ most

end Ieee

/-- Numbers that can calculate. -/
class Calc (F : Type) where
  rat : ℚ → F
  inf : F
  nan : F
  add : F → F → F
  sub : F → F → F
  mul : F → F → F
  div : F → F → F
  neg : F → F
  abs : F → F
  exp : F → F
  exp2 : F → F
  log : F → F
  log2 : F → F
  sqrt : F → F
  pow : F → F → F
  /-- `a < b` -/
  less : F → F → Bool
  /-- `a == b` -/
  equal : F → F → Bool

instance {K : Type} [Field K] [LinearOrder K] [Functions K] : Calc (Ieee K) where
  rat q := .real (q : K)
  inf := .inf
  nan := .nan
  add := .add
  sub a b := .add a (.neg b)
  mul := .mul
  div := .div
  neg := .neg
  abs := .abs
  exp := .exp
  exp2 := .exp2
  log := .logarithm Functions.log
  log2 := .logarithm Functions.log2
  sqrt := .sqrt
  pow := .pow
  less := Ieee.less
  equal := Ieee.equal

instance : Calc Float where
  rat q := Float.ofInt q.num / Float.ofNat q.den
  inf := 1 / 0
  nan := 0 / 0
  add := (· + ·)
  sub := (· - ·)
  mul := (· * ·)
  div := (· / ·)
  neg := (- ·)
  abs := Float.abs
  exp := Float.exp
  exp2 := Float.exp2
  log := Float.log
  log2 := Float.log2
  sqrt := Float.sqrt
  pow := Float.pow
  less a b := decide (a < b)
  equal a b := a == b

section
variable {F : Type} [Calc F]
open Calc

scoped instance : Add F := ⟨add⟩
scoped instance : Sub F := ⟨sub⟩
scoped instance : Mul F := ⟨mul⟩
scoped instance : Div F := ⟨div⟩
scoped instance : Neg F := ⟨neg⟩

/-- `a <= b`. With NaN it is false. -/
def atMost (a b : F) : Bool := less a b || equal a b

def isNaN (a : F) : Bool := !equal a a
def isInf (a : F) : Bool := equal (abs a) inf
def isFinite (a : F) : Bool := !isNaN a && !isInf a

/-- The larger one. If one is NaN, the answer is NaN. -/
def larger (a b : F) : F := if isNaN a then a else if isNaN b then b else if less a b then b else a

/-- The smaller one. If one is NaN, the answer is NaN. -/
def smaller (a b : F) : F := if isNaN a then a else if isNaN b then b else if less b a then b else a

/-- `f 0 + f 1 + ...`, one after the other, `n` numbers. -/
def sum (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => t + f i) (rat 0)

/-- `f 0 * f 1 * ...`, `n` numbers. -/
def product (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => t * f i) (rat 1)

/-- The largest of `f 0`, `f 1`, ..., `n` numbers. NaN if one of them is. -/
def largest (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => larger t (f i)) (f 0)

/-- The smallest of `f 0`, `f 1`, ..., `n` numbers. NaN if one of them is. -/
def smallest (n : ℕ) (f : ℕ → F) : F := (List.range n).foldl (fun t i => smaller t (f i)) (f 0)

def every (n : ℕ) (f : ℕ → Bool) : Bool := (List.range n).all f
def some (n : ℕ) (f : ℕ → Bool) : Bool := (List.range n).any f

end
end ComputeProofs.Asked
