import Mathlib.Analysis.Complex.Exponential
import Mathlib.Data.Fintype.BigOperators

/-!
# Numbers with infinity and NaN

What a chip computes with, except for rounding: a real number, plus or minus infinity, or NaN ("not
a number"). The rules are those of IEEE 754. Two things are left out: rounding, so nothing ever
overflows to infinity by itself, and the difference between 0 and -0.
-/

namespace ComputeProofs

inductive Num
  | real (x : ℝ)
  | inf
  | minusInf
  | nan

namespace Num

/-- Infinity minus infinity is NaN, and NaN stays NaN. -/
noncomputable def add : Num → Num → Num
  | real x, real y => real (x + y)
  | nan, _ | _, nan => nan
  | inf, minusInf | minusInf, inf => nan
  | inf, _ | _, inf => inf
  | minusInf, _ | _, minusInf => minusInf

/-- An infinity with the sign of `x`. 0 times infinity is NaN. -/
noncomputable def infTimes (x : ℝ) : Num := if 0 < x then inf else if x < 0 then minusInf else nan

noncomputable def mul : Num → Num → Num
  | real x, real y => real (x * y)
  | nan, _ | _, nan => nan
  | inf, inf | minusInf, minusInf => inf
  | inf, minusInf | minusInf, inf => minusInf
  | inf, real x | real x, inf => infTimes x
  | minusInf, real x | real x, minusInf => infTimes (-x)

noncomputable instance : Add Num := ⟨add⟩
noncomputable instance : Mul Num := ⟨mul⟩
noncomputable instance : Zero Num := ⟨real 0⟩

/-- `e ^ x`. For minus infinity it is 0. -/
noncomputable def exp : Num → Num
  | real x => real (Real.exp x)
  | inf => inf
  | minusInf => real 0
  | nan => nan

/-- Neither an infinity nor NaN. -/
def finite : Num → Prop
  | real _ => True
  | _ => False

/-- `a < b`. Every comparison with NaN is false. -/
def less : Num → Num → Prop
  | nan, _ | _, nan => False
  | real x, real y => x < y
  | minusInf, minusInf | inf, _ | _, minusInf => False
  | minusInf, _ | _, inf => True

/-- Add up a list from the left, starting with 0, as a loop does. -/
noncomputable def sum (xs : List Num) : Num := xs.foldl (· + ·) 0

end Num
end ComputeProofs
