import Model.Rounding

/-! The size of a row, written as a program whose rounding can be worked out. What goes into it may be any program.
Each `known` is a fact that has to be proved: `limits` only looks at ranges, and can't see it by itself. A step with
such a fact is written as: work it out exactly, state the fact, round once. Otherwise `limits` would refuse the step
before it hears the fact. -/

namespace ComputeProofs.Rounding
open Program

/-- The largest size that `limits` finds for a program. -/
def sizeOf (p : Program) : ℚ := match limits p with
  | some a => a.size
  | none => 0

/-- The smallest and the largest exact value that `limits` finds. -/
def lowOf (p : Program) : ℚ := match limits p with
  | some a => a.lo
  | none => 0
@[inherit_doc lowOf]
def highOf (p : Program) : ℚ := match limits p with
  | some a => a.hi
  | none => 0

/-- The size of a row, `sqrt(mean(x * x) + least * least)`, for `n` numbers. -/
def rowSize (r s : Rule) (loop n deep : ℕ) (least : ℚ) (x : Program) : Program :=
  sqrt r (add r (div r (round r (sum s loop n deep (square r x))) (const n)) (const (least ^ 2)))

/-- The same size, but everything is divided by the largest number first, so that no square is too large or
too small for 16 bits. -/
def scaledRowSize (r s : Rule) (loop n deep : ℕ) (least : ℚ) (x : Program) : Program :=
  let largest := max (top loop (abs x)) (const least)
  let small := round r (known (-1) 1 1 (div unrounded x largest))
  let rest := round r (known 0 1 1 (div unrounded (const least) largest))
  let squares := div r (round r (sum s loop n deep (square r small))) (const n)
  let mean := round r (known (1 / n) 2 2 (add unrounded squares (square r rest)))
  mul r largest (sqrt r mean)

end ComputeProofs.Rounding
