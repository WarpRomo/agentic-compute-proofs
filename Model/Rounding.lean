import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.List.Perm.Basic
import Mathlib.Data.Rat.Floor

/-!
# How far off can a program be because of rounding?

`Program` is the arithmetic of a kernel: each step says how the chip rounds there. `exact` is the answer
without rounding. `Runs` says which answers the chip may give. `limits` works out a limit on the difference.

An error has two parts, `rel * size + abs`. `size` is what the program would give if nothing ever
cancelled: it adds up `|x|` where the program adds up `x`.
-/

open Finset

namespace ComputeProofs.Rounding

/-- How one kind of step rounds: off by at most `part` of the result plus `tiny`, as long as the exact
result is at most `most`. Above that it may become infinite, so then we promise nothing. -/
structure Rule where
  part : ℚ
  tiny : ℚ
  most : ℚ

/-- `v` is what the chip may store for `x`. -/
def Rule.Stores (r : Rule) (x v : ℝ) : Prop := |x| ≤ r.most → |v - x| ≤ r.part * |x| + r.tiny

/-- 16-bit numbers, rounded to the nearest. -/
def half : Rule := ⟨1 / 2 ^ 11, 1 / 2 ^ 25, 65504⟩
/-- 16-bit numbers on a chip that turns everything below 2^-14 into 0. -/
def halfFlush : Rule := ⟨1 / 2 ^ 11, 1 / 2 ^ 14, 65504⟩
/-- 32-bit numbers. Results below 2^-126 may become 0. -/
def single : Rule := ⟨1 / 2 ^ 24, 1 / 2 ^ 126, 2 ^ 127⟩
/-- A step that isn't rounded, such as a product of two 16-bit numbers kept in 32 bits. -/
def unrounded : Rule := ⟨0, 0, 2 ^ 127⟩

/-- The arithmetic of a kernel. Loops have numbers, and inputs may depend on all loops around them. -/
inductive Program
  /-- a stored number between `lo` and `hi` -/
  | input (name : ℕ) (lo hi : ℚ)
  /-- a constant that the chip stores exactly -/
  | const (q : ℚ)
  /-- store a number in another format -/
  | round (r : Rule) (a : Program)
  | add (r : Rule) (a b : Program)
  | sub (r : Rule) (a b : Program)
  | mul (r : Rule) (a b : Program)
  | div (r : Rule) (a b : Program)
  /-- a number times itself -/
  | square (r : Rule) (a : Program)
  | exp (r : Rule) (a : Program)
  | sqrt (r : Rule) (a : Program)
  | abs (a : Program)
  /-- the larger of two numbers -/
  | max (a b : Program)
  /-- add up over a loop of at most `most` steps, in any order. No number goes through more than `deep` additions -/
  | sum (r : Rule) (loop most deep : ℕ) (a : Program)
  /-- the largest over a loop -/
  | top (loop : ℕ) (a : Program)
  /-- a fact about the exact value and its size that somebody has to prove, such as "softmax divides by at least 1" -/
  | known (lo hi size : ℚ) (a : Program)
  /-- the same number. From here on, its error counts as a part of the number itself, and no longer of the larger
  numbers that it may come from -/
  | afresh (a : Program)

/-- What the program is given: its inputs, and how many steps each loop has. -/
structure Given where
  value : ℕ → (ℕ → ℕ) → ℝ
  count : ℕ → ℕ

variable (g : Given)

/-- The answer without rounding. `at_` says where each loop is. -/
noncomputable def exact : Program → (ℕ → ℕ) → ℝ
  | .input name _ _, at_ => g.value name at_
  | .const q, _ => q
  | .round _ a, at_ => exact a at_
  | .add _ a b, at_ => exact a at_ + exact b at_
  | .sub _ a b, at_ => exact a at_ - exact b at_
  | .mul _ a b, at_ => exact a at_ * exact b at_
  | .div _ a b, at_ => exact a at_ / exact b at_
  | .square _ a, at_ => exact a at_ ^ 2
  | .exp _ a, at_ => Real.exp (exact a at_)
  | .sqrt _ a, at_ => √(exact a at_)
  | .abs a, at_ => |exact a at_|
  | .max a b, at_ => Max.max (exact a at_) (exact b at_)
  | .sum _ loop _ _ a, at_ => ∑ i ∈ range (g.count loop), exact a (Function.update at_ loop i)
  | .top loop a, at_ => ⨆ i : Fin (g.count loop), exact a (Function.update at_ loop i)
  | .known _ _ _ a, at_ | .afresh a, at_ => exact a at_

/-- The same if nothing cancelled. Never below `|exact|`. -/
noncomputable def size : Program → (ℕ → ℕ) → ℝ
  | .input name _ _, at_ => |g.value name at_|
  | .const q, _ => |(q : ℝ)|
  | .round _ a, at_ => size a at_
  | .add _ a b, at_ => size a at_ + size b at_
  | .sub _ a b, at_ => size a at_ + size b at_
  | .mul _ a b, at_ => size a at_ * size b at_
  | .div _ a b, at_ => size a at_ / |exact g b at_|
  | .square _ a, at_ => size a at_ ^ 2
  | .exp _ a, at_ => Real.exp (exact g a at_)
  | .sqrt _ a, at_ => √(exact g a at_)
  | .abs a, at_ => size a at_
  | .max a b, at_ => Max.max (size a at_) (size b at_)
  | .sum _ loop _ _ a, at_ => ∑ i ∈ range (g.count loop), size a (Function.update at_ loop i)
  | .top loop a, at_ => ⨆ i : Fin (g.count loop), size a (Function.update at_ loop i)
  | .known _ _ _ a, at_ => size a at_
  | .afresh a, at_ => |exact g a at_|

/-- `total` is what the chip may get when it adds up this list: in any order, in any groups, and maybe
starting from 0. `deep` is the most additions one number goes through, `adds` how many there are. -/
inductive Adds (r : Rule) : (deep adds : ℕ) → List ℝ → ℝ → Prop
  | none : Adds r 0 0 [] 0
  | one (x : ℝ) : Adds r 0 0 [x] x
  | both {d e j k : ℕ} {xs ys zs : List ℝ} {a b v : ℝ} : Adds r d j xs a → Adds r e k ys b →
      zs.Perm (xs ++ ys) → r.Stores (a + b) v → Adds r (Max.max d e + 1) (j + k + 1) zs v

/-- The chip may answer `v`. Dividing by 0 and the root of a negative number promise nothing: a chip gives infinity
or NaN there. -/
def Runs : Program → (ℕ → ℕ) → ℝ → Prop
  | .input name _ _, at_, v => v = g.value name at_
  | .const q, _, v => v = q
  | .round r a, at_, v => ∃ x, Runs a at_ x ∧ r.Stores x v
  | .add r a b, at_, v => ∃ x y, Runs a at_ x ∧ Runs b at_ y ∧ r.Stores (x + y) v
  | .sub r a b, at_, v => ∃ x y, Runs a at_ x ∧ Runs b at_ y ∧ r.Stores (x - y) v
  | .mul r a b, at_, v => ∃ x y, Runs a at_ x ∧ Runs b at_ y ∧ r.Stores (x * y) v
  | .div r a b, at_, v => ∃ x y, Runs a at_ x ∧ Runs b at_ y ∧ (y ≠ 0 → r.Stores (x / y) v)
  | .square r a, at_, v => ∃ x, Runs a at_ x ∧ r.Stores (x ^ 2) v
  | .exp r a, at_, v => ∃ x, Runs a at_ x ∧ r.Stores (Real.exp x) v
  | .sqrt r a, at_, v => ∃ x, Runs a at_ x ∧ (0 ≤ x → r.Stores (√x) v)
  | .abs a, at_, v => ∃ x, Runs a at_ x ∧ v = |x|
  | .max a b, at_, v => ∃ x y, Runs a at_ x ∧ Runs b at_ y ∧ v = Max.max x y
  | .sum r loop most deep a, at_, v => ∃ (x : ℕ → ℝ) (d k : ℕ),
      (∀ i < g.count loop, Runs a (Function.update at_ loop i) (x i)) ∧ d ≤ deep ∧ k ≤ most ∧
      Adds r d k ((List.range (g.count loop)).map x) v
  | .top loop a, at_, v => ∃ x : ℕ → ℝ,
      (∀ i < g.count loop, Runs a (Function.update at_ loop i) (x i)) ∧ v = ⨆ i : Fin (g.count loop), x i
  | .known _ _ _ a, at_, v | .afresh a, at_, v => Runs a at_ v

/-- The inputs are in their ranges, the loops are not too long, and the known facts are true. -/
def Fits : Program → (ℕ → ℕ) → Prop
  | .input name lo hi, at_ => lo ≤ g.value name at_ ∧ g.value name at_ ≤ hi
  | .const _, _ => True
  | .round _ a, at_ | .square _ a, at_ | .exp _ a, at_ | .sqrt _ a, at_ | .abs a, at_ | .afresh a, at_ => Fits a at_
  | .add _ a b, at_ | .sub _ a b, at_ | .mul _ a b, at_ | .div _ a b, at_ | .max a b, at_ =>
      Fits a at_ ∧ Fits b at_
  | .sum _ loop most _ a, at_ =>
      g.count loop ≤ most ∧ ∀ i < g.count loop, Fits a (Function.update at_ loop i)
  | .top loop a, at_ => 0 < g.count loop ∧ ∀ i < g.count loop, Fits a (Function.update at_ loop i)
  | .known lo hi most a, at_ => Fits a at_ ∧ lo ≤ exact g a at_ ∧ exact g a at_ ≤ hi ∧ size g a at_ ≤ most

/-! ## Working out the limit -/

/-- What `limits` finds out about a step. The exact value is between `lo` and `hi`, its size is at most
`size`, and the chip is off by at most `rel * size + abs`. `plain`: the size is just `|exact|`. -/
structure Limits where
  lo : ℚ
  hi : ℚ
  size : ℚ
  plain : Bool
  rel : ℚ
  abs : ℚ
  deriving DecidableEq, Repr

/-- The most the answer can be off. -/
def Limits.off (a : Limits) : ℚ := a.rel * a.size + a.abs

/-- For a value that is at least `lo > 0`: how far off the chip can be, as a part of the value itself. -/
def Limits.part (a : Limits) : ℚ := (if a.plain then a.rel else a.rel * a.size / a.lo) + a.abs / a.lo

/-- Round up, to keep the numbers short. -/
def up (q : ℚ) : ℚ := (⌈q * 2 ^ 80⌉ : ℚ) / 2 ^ 80

/-- Use what we know: a plain size is at most the largest `|exact|`, and a small `abs` can move to `rel`
if the value can't be near 0. -/
def tidy (a : Limits) : Limits :=
  let size := if a.plain then min a.size (max |a.lo| |a.hi|) else a.size
  if 0 < a.lo ∧ 16 * a.abs ≤ a.lo then { a with size, rel := up (a.rel + a.abs / a.lo), abs := 0 }
  else { a with size, rel := up a.rel, abs := up a.abs }

/-- Add the rounding of the step itself, if its result surely isn't too large for the format. -/
def stored (r : Rule) (a : Limits) : Option Limits :=
  if 0 ≤ r.part ∧ 0 ≤ r.tiny ∧ a.size * (1 + a.rel) + a.abs ≤ r.most then
    some (tidy { a with rel := a.rel * (1 + r.part) + r.part, abs := a.abs * (1 + r.part) + r.tiny })
  else none

def least4 (a b c d : ℚ) : ℚ := min (min a b) (min c d)
def most4 (a b c d : ℚ) : ℚ := max (max a b) (max c d)

/-- A number whose square is at most `q`, found by halving. -/
def rootBelow (q : ℚ) : ℚ :=
  let step := fun (x : ℚ × ℚ) (_ : ℕ) =>
    let middle := (x.1 + x.2) / 2
    if middle * middle ≤ q then (middle, x.2) else (x.1, middle)
  let found := ((List.range 40).foldl step (0, max 1 q)).1
  if 0 ≤ found ∧ found * found ≤ q then found else 0

/-- **The limit for a program,** or nothing if a result may be too large, a divisor may be 0, or the like. -/
def limits : Program → Option Limits
  | .input _ lo hi => some ⟨lo, hi, max |lo| |hi|, true, 0, 0⟩
  | .const q => some ⟨q, q, |q|, true, 0, 0⟩
  | .round r a => do stored r (← limits a)
  | .add r a b => do
    let a ← limits a
    let b ← limits b
    stored r ⟨a.lo + b.lo, a.hi + b.hi, a.size + b.size, a.plain && b.plain && 0 ≤ a.lo && 0 ≤ b.lo,
      max a.rel b.rel, a.abs + b.abs⟩
  | .sub r a b => do
    let a ← limits a
    let b ← limits b
    stored r ⟨a.lo - b.hi, a.hi - b.lo, a.size + b.size, false, max a.rel b.rel, a.abs + b.abs⟩
  | .mul r a b => do
    let a ← limits a
    let b ← limits b
    stored r ⟨least4 (a.lo * b.lo) (a.lo * b.hi) (a.hi * b.lo) (a.hi * b.hi),
      most4 (a.lo * b.lo) (a.lo * b.hi) (a.hi * b.lo) (a.hi * b.hi), a.size * b.size, a.plain && b.plain,
      a.rel + b.rel + a.rel * b.rel,
      a.abs * b.size * (1 + b.rel) + b.abs * a.size * (1 + a.rel) + a.abs * b.abs⟩
  | .div r a b => do
    let a ← limits a
    let b ← limits b
    if b.lo ≤ 0 then none
    let part := b.part
    if 1 ≤ part then none
    stored r ⟨least4 (a.lo / b.lo) (a.lo / b.hi) (a.hi / b.lo) (a.hi / b.hi),
      most4 (a.lo / b.lo) (a.lo / b.hi) (a.hi / b.lo) (a.hi / b.hi), a.size / b.lo, a.plain,
      (a.rel + part) / (1 - part), a.abs / (b.lo * (1 - part))⟩
  | .square r a => do
    let a ← limits a
    let most := max (a.lo ^ 2) (a.hi ^ 2)
    stored r ⟨if 0 ≤ a.lo then a.lo ^ 2 else if a.hi ≤ 0 then a.hi ^ 2 else 0, most, a.size ^ 2, a.plain,
      2 * a.rel + a.rel ^ 2, 2 * a.abs * a.size * (1 + a.rel) + a.abs ^ 2⟩
  | .exp r a => do
    let a ← limits a
    if 1 < a.off then none
    let most : ℚ := if a.hi ≤ 0 then 1 else 3 ^ ⌈a.hi⌉₊
    stored r ⟨if 0 ≤ a.lo then 1 else 1 / 3 ^ ⌈-a.lo⌉₊, most, most, true, a.off + a.off ^ 2, 0⟩
  | .sqrt r a => do
    let a ← limits a
    let least := rootBelow a.lo
    let below := rootBelow a.hi
    if least ≤ 0 ∨ below ≤ 0 ∨ 1 < a.part then none
    let most := a.hi / below
    -- the error of a root is about half as large, as a part of it
    stored r ⟨least, most, most, true, a.part / (2 - a.part), 0⟩
  | .abs a => do
    let a ← limits a
    some ⟨if 0 ≤ a.lo then a.lo else if a.hi ≤ 0 then -a.hi else 0, max |a.lo| |a.hi|, a.size, a.plain,
      a.rel, a.abs⟩
  | .max a b => do
    let a ← limits a
    let b ← limits b
    some ⟨max a.lo b.lo, max a.hi b.hi, max a.size b.size, a.plain && b.plain && 0 ≤ a.lo && 0 ≤ b.lo,
      max a.rel b.rel, max a.abs b.abs⟩
  | .sum r _ most deep a => do
    let a ← limits a
    if r.part < 0 ∨ r.tiny < 0 ∨ a.size < 0 ∨ a.rel < 0 ∨ a.abs < 0 then none
    let grow := up ((1 + r.part) ^ deep)
    let size := most * a.size
    let rel := (1 + a.rel) * grow - 1
    let abs := most * (a.abs + r.tiny) * grow
    if r.most < size * (1 + rel) + abs then none
    some (tidy ⟨if 0 ≤ a.lo then 0 else most * a.lo, if a.hi ≤ 0 then 0 else most * a.hi, size,
      a.plain && 0 ≤ a.lo, rel, abs⟩)
  | .top _ a => do
    let a ← limits a
    some { a with plain := a.plain && 0 ≤ a.lo }
  | .known lo hi most a => do
    let a ← limits a
    some (tidy { a with lo := max lo a.lo, hi := min hi a.hi, size := min most a.size })
  | .afresh a => do
    let a ← limits a
    some (if a.plain then a else tidy { a with size := max |a.lo| |a.hi|, plain := true, rel := 0, abs := a.off })

/-- Whatever the chip answers, it is within the limit. -/
def Right (p : Program) : Prop :=
  ∀ (g : Given) (at_ : ℕ → ℕ) (v : ℝ) (a : Limits), Fits g p at_ → Runs g p at_ v → limits p = some a →
    (a.lo ≤ exact g p at_ ∧ exact g p at_ ≤ a.hi) ∧
    |v - exact g p at_| ≤ a.rel * size g p at_ + a.abs ∧ |v - exact g p at_| ≤ a.off

end ComputeProofs.Rounding
