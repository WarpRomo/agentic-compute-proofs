import Model.Rounding

/-! Two pieces of real kernels, written as programs whose rounding can be worked out. What goes into them may be
any program. Each `known` is a fact that has to be proved: `limits` only looks at ranges, and can't see it by
itself. A step with such a fact is written as: work it out exactly, state the fact, round once. Otherwise `limits`
would refuse the step before it hears the fact. -/

namespace ComputeProofs.Rounding
open Program

/-- The largest size that `limits` finds for a program. -/
def sizeOf (p : Program) : ℚ := match limits p with
  | some a => a.size
  | none => 0

/-- Softmax attention for one query, over a loop of at most `n` keys. It takes the largest score off first. `r` is
how the chip rounds, `e` how it rounds `exp`, and `s` how it rounds while it adds up. -/
def softmax (r e s : Rule) (loop n deep : ℕ) (score value : Program) : Program :=
  let R := sizeOf score
  let V := sizeOf value
  let weight := exp e (round r (known (-(2 * R)) 0 (2 * R) (sub unrounded score (top loop score))))
  let total := known 1 n n (round r (sum s loop n deep weight))
  round r (known (-V) V V (div unrounded (round r (sum s loop n deep (mul unrounded weight value))) total))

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
