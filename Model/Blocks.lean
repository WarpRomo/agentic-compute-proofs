import Mathlib.Data.Int.Notation
import Mathlib.Data.Nat.Notation

/-!
# Is a whole block masked? The question `possible` answers in agentic-attention

A GPU works on a block of numbers at once. If a mask hides all of them, the block can be skipped. The
passes `skip_masked` and `one_kernel` work that out from the mask's own formula, before the program
runs. This is a copy of their functions `possible` and `edge`.
-/

namespace ComputeProofs.Blocks

/-- Whole numbers that say where we are. -/
inductive Place
  | num (z : ℤ)
  /-- which step loop `id` is at. The loop has `length` steps: 0, 1, ..., length - 1 -/
  | loop (id length : ℕ)
  /-- a number that is only known when the program runs, between `low` and `high` -/
  | unknown (name : String) (low high : ℤ)
  | add (a b : Place)
  | mul (a b : Place)
  /-- divide by a number above 0 and round down -/
  | div (a : Place) (by_ : ℕ)
  /-- what is left over from that -/
  | mod (a : Place) (by_ : ℕ)
  deriving DecidableEq, Repr

/-- Where every loop is, and what the unknown numbers are. -/
structure Spot where
  loop : ℕ → ℤ
  unknown : String → ℤ

def Place.value (s : Spot) : Place → ℤ
  | .num z => z
  | .loop id _ => s.loop id
  | .unknown name _ _ => s.unknown name
  | .add a b => a.value s + b.value s
  | .mul a b => a.value s * b.value s
  | .div a n => a.value s / n
  | .mod a n => a.value s % n

/-- Every loop is at one of its steps, and every unknown number is in its limits. -/
def Place.fine (s : Spot) : Place → Prop
  | .num _ => True
  | .loop id length => 0 ≤ s.loop id ∧ s.loop id < length
  | .unknown name low high => low ≤ s.unknown name ∧ s.unknown name ≤ high
  | .add a b | .mul a b => a.fine s ∧ b.fine s
  | .div a n | .mod a n => a.fine s ∧ 0 < n

/-- A mask. -/
inductive Mask
  | less (a b : Place)
  | and (a b : Mask)
  | or (a b : Mask)
  | not (a : Mask)
  /-- `if c then a else b` -/
  | choose (c a b : Mask)
  /-- read from memory, so not known ahead of time. `where_` names the place it is read from -/
  | memory (name : String) (where_ : Place)
  | always (b : Bool)
  deriving DecidableEq, Repr

/-- Is it true here? `memory` says what is stored. -/
def Mask.holds (memory : String → ℤ → Bool) (s : Spot) : Mask → Bool
  | .less a b => a.value s < b.value s
  | .and a b => a.holds memory s && b.holds memory s
  | .or a b => a.holds memory s || b.holds memory s
  | .not a => !a.holds memory s
  | .choose c a b => if c.holds memory s then a.holds memory s else b.holds memory s
  | .memory name p => memory name (p.value s)
  | .always b => b

def Mask.fine (s : Spot) : Mask → Prop
  | .less a b => a.fine s ∧ b.fine s
  | .and a b | .or a b => a.fine s ∧ b.fine s
  | .not a => a.fine s
  | .choose c a b => c.fine s ∧ a.fine s ∧ b.fine s
  | .memory _ p => p.fine s
  | .always _ => True

def Place.loops : Place → List ℕ
  | .num _ | .unknown .. => []
  | .loop id _ => [id]
  | .add a b | .mul a b => a.loops ++ b.loops
  | .div a _ | .mod a _ => a.loops

/-- The smallest and largest value something can take. -/
def Place.limits : Place → ℤ × ℤ
  | .num z => (z, z)
  | .loop _ length => (0, length - 1)
  | .unknown _ low high => (low, high)
  | .add a b => (a.limits.1 + b.limits.1, a.limits.2 + b.limits.2)
  | .mul a b =>
    let (p, q) := a.limits
    let (r, t) := b.limits
    (min (min (p * r) (p * t)) (min (q * r) (q * t)), max (max (p * r) (p * t)) (max (q * r) (q * t)))
  | .div a n => (a.limits.1 / n, a.limits.2 / n)
  | .mod _ n => (0, n - 1)

/-- A position times a number, multiplied out: `(a + b) * z` becomes `a * z + b * z`. -/
def Place.times (z : ℤ) : Place → Place
  | .num a => .num (a * z)
  | .add a b => .add (a.times z) (b.times z)
  | .mul a (.num y) => .mul a (.num (y * z))
  | p => .mul p (.num z)

/-- Multiplied out everywhere, so that a sum shows all of its parts. -/
def Place.spread : Place → Place
  | .add a b => .add a.spread b.spread
  | .mul a b =>
    match a.spread, b.spread with
    | x, .num z => x.times z
    | .num z, y => y.times z
    | x, y => .mul x y
  | .div a n => .div a.spread n
  | .mod a n => .mod a.spread n
  | p => p

/-- The parts of a sum. -/
def Place.parts : Place → List Place
  | .add a b => a.parts ++ b.parts
  | p => [p]

/-- The smallest (or largest) value of a sum in the block, as a formula of the loops outside it.
It gives up if one part depends on loops inside and outside the block. -/
def edge (block : List ℕ) (largest : Bool) (p : Place) : Option Place :=
  let inside (x : Place) := x.loops.any block.contains
  let parts := p.spread.parts
  if parts.any fun x => inside x && x.loops.any fun i => !block.contains i then none
  else
    let fixed := parts.map fun x =>
      if inside x then .num (if largest then x.limits.2 else x.limits.1) else x
    some (fixed.foldr .add (.num 0))

/-- Could `m` be `want` anywhere in the block? A formula of the loops outside it. It says yes when it
can't tell. -/
def possible (block : List ℕ) (want : Bool) : Mask → Mask
  | .and a b =>
    let a := possible block want a
    let b := possible block want b
    if want then .and a b else .or a b
  | .or a b =>
    let a := possible block want a
    let b := possible block want b
    if want then .or a b else .and a b
  | .not a => possible block (!want) a
  | .choose c a b =>
    let yes := possible block want a
    let no := possible block want b
    let c1 := possible block true c
    let c0 := possible block false c
    if want then .or (.and c1 yes) (.and c0 no)
    else .and (.or c0 yes) (.or c1 no)
  | .less a b =>
    if !(a.loops ++ b.loops).any block.contains then
      if want then .less a b else .not (.less a b)
    else
      -- "not a < b" is the same as b < a + 1
      let (x, y) := if want then (a, b) else (b, .add a (.num 1))
      match edge block false x, edge block true y with
      | some low, some high => .less low high
      | _, _ => .always true
  | .memory name p =>
    -- One fixed number, such as "is there an infinity or NaN?", can be read before the block starts.
    if p.loops = [] then (if want then .memory name p else .not (.memory name p)) else .always true
  | .always b => .always (b == want)

end ComputeProofs.Blocks
