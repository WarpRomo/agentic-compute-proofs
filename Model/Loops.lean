import Mathlib.Data.Int.Notation
import Mathlib.Data.Nat.Notation
import Mathlib.Logic.Function.Basic

/-!
# Kernels as graphs with loops, and the rewrite of agentic-attention's `passes/shared_heads.py`

A small copy of what tinygrad's graphs look like before their loops are cut up. An operation may mean
anything at all, so this also covers rounding, infinity and NaN. We only ask that adding and
multiplying whole numbers, which is how tinygrad works out positions, does what it says.
-/

namespace ComputeProofs.Loops

/-- How many steps a loop has. It may depend on numbers that are only known when the program runs,
such as how many tokens a language model has read so far. -/
inductive Length
  | num (n : ℤ)
  | unknown (name : String)
  | add (a b : Length)
  | mul (a b : Length)
  deriving DecidableEq, Repr

/-- The length once the program runs, when `known` gives every unknown its number. -/
def Length.value (known : String → ℤ) : Length → ℤ
  | .num n => n
  | .unknown name => known name
  | .add a b => a.value known + b.value known
  | .mul a b => a.value known * b.value known

/-- The length divided by `size`, if it surely comes out even. The same steps as tinygrad's `divides`. -/
def Length.over (size : ℕ) : Length → Option Length
  | .num n => if n % size = 0 then some (.num (n / size)) else none
  | .unknown _ => none
  | .add a b => do return .add (← a.over size) (← b.over size)
  | .mul a b => match a.over size with
    | some a' => some (.mul a' b)
    | none => (b.over size).map (.mul a)

inductive Graph
  /-- a whole number -/
  | num (z : ℤ)
  /-- where loop `id` is right now -/
  | at (id : ℕ)
  /-- any operation with up to two inputs. More inputs are chained with `","` -/
  | op (name : String) (a b : Graph)
  /-- no input -/
  | none
  /-- `body` for every step 0, 1, ..., length - 1 of loop `id`, one after the other -/
  | loop (id : ℕ) (length : Length) (body : Graph)
  deriving DecidableEq, Repr

/-- What the operations of a chip mean. A loop gives a list of results. An operation gets the lists
of its inputs, so a sum is an operation on the list that a loop gives. -/
structure Meaning (V : Type) where
  whole : ℤ → V
  op : String → List V → List V → V
  add (x y : ℤ) : op "ADD" [whole x] [whole y] = whole (x + y)
  mul (x y : ℤ) : op "MUL" [whole x] [whole y] = whole (x * y)

/-- Everything a graph works out, in order, when loop `id` is at step `place id`. -/
def run {V : Type} (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ) : Graph → List V
  | .num z => [m.whole z]
  | .at id => [m.whole (place id)]
  | .op name a b => [m.op name (run m known place a) (run m known place b)]
  | .none => []
  | .loop id length body =>
    (List.range (length.value known).toNat).flatMap fun (step : ℕ) =>
      run m known (Function.update place id (step : ℤ)) body

/-! ## The pass, first step: splitting loops -/

/-- Loop `id`, `n` steps long, becomes a loop over `n / size` pieces with a loop `new` of `size`
steps inside. `id` is then the number of the piece, so the old step is `id * size + new`. -/
def split (id size new : ℕ) : Graph → Graph
  | .num z => .num z
  | .at i => if i = id then .op "ADD" (.op "MUL" (.at id) (.num size)) (.at new) else .at i
  | .op name a b => .op name (split id size new a) (split id size new b)
  | .none => .none
  | .loop i n body =>
    if i = id then
      .loop id ((n.over size).getD n) (.loop new (.num size) (split id size new body))
    else .loop i n (split id size new body)

/-- Loop number `new` isn't used yet. -/
def unused (new : ℕ) : Graph → Bool
  | .num _ | .none => true
  | .at i => i != new
  | .op _ a b => unused new a && unused new b
  | .loop i _ body => i != new && unused new body

/-- Every loop `id` can be cut into pieces of `size` steps, and `id` is only used inside such a loop. -/
def fits (id size : ℕ) (inside : Bool) : Graph → Bool
  | .num _ | .none => true
  | .at i => i != id || inside
  | .op _ a b => fits id size inside a && fits id size inside b
  | .loop i n body => if i = id then (n.over size).isSome && fits id size true body
    else fits id size inside body

/-- Split loops one after the other. Each cut is (loop, size, new loop). It gives up if a cut isn't
allowed. The pass chooses the cuts, and any choice is fine here. -/
def pass : List (ℕ × ℕ × ℕ) → Graph → Option Graph
  | [], g => some g
  | (id, size, new) :: cuts, g =>
    if 0 < size ∧ id ≠ new ∧ unused new g ∧ fits id size false g then
      pass cuts (split id size new g)
    else Option.none

/-! ## The pass, second step: swapping the numbers of loops

tinygrad puts loops inside each other by their number, so this decides which loop is outside. -/

/-- The new number of loop `i`. A loop that isn't listed keeps its number. -/
def newNumber (swaps : List (ℕ × ℕ)) (i : ℕ) : ℕ := (swaps.lookup i).getD i

def renumber (swaps : List (ℕ × ℕ)) : Graph → Graph
  | .num z => .num z
  | .at i => .at (newNumber swaps i)
  | .op name a b => .op name (renumber swaps a) (renumber swaps b)
  | .none => .none
  | .loop i n body => .loop (newNumber swaps i) n (renumber swaps body)

/-- Every loop is only used inside itself. -/
def closed (inside : List ℕ) : Graph → Bool
  | .num _ | .none => true
  | .at i => inside.contains i
  | .op _ a b => closed inside a && closed inside b
  | .loop i _ body => closed (i :: inside) body

/-- Give loops each other's numbers. Each swap is (old number, new number). It gives up if two loops
would get the same number. -/
def swap (swaps : List (ℕ × ℕ)) (g : Graph) : Option Graph :=
  if (swaps.map Prod.fst).Nodup ∧ (swaps.map Prod.snd).Perm (swaps.map Prod.fst) ∧ closed [] g then
    some (renumber swaps g)
  else Option.none

/-- Loops inside each other, the first one outside. -/
def nest (loops : List (ℕ × Length)) (body : Graph) : Graph :=
  loops.foldr (fun l inner => .loop l.1 l.2 inner) body

end ComputeProofs.Loops
