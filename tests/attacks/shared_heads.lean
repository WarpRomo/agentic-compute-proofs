import Claim
import Model.Tools

open ComputeProofs Loops

/-- Whole numbers. ADD and MUL do what they say, and any other operation makes one number of two: 10 * a + b. -/
def numbers : Meaning ℤ where
  whole z := z
  op name a b := if name = "ADD" then a.sum + b.sum else if name = "MUL" then a.sum * b.sum else 10 * a.sum + b.sum
  add _ _ := by simp
  mul _ _ := by simp

/-- Loop 0 goes over n * 4 numbers, and n is only known when the program runs. -/
def graph : Graph := .loop 0 (.mul (.unknown "n") (.num 4)) (.at 0)

/-- Cut into n * 2 pieces of 2. The loop inside a piece is loop 1. -/
def new : Graph :=
  .loop 0 (.mul (.unknown "n") (.num 2)) (.loop 1 (.num 2) (.op "ADD" (.op "MUL" (.at 0) (.num 2)) (.at 1)))

/-- The split is allowed and changes the graph. With n = 2, both graphs work out 0 to 7. -/
theorem not_empty :
    pass [(0, 2, 1)] graph = some new ∧ new ≠ graph ∧
    run numbers (fun _ => 2) (fun _ => 0) graph = [0, 1, 2, 3, 4, 5, 6, 7] ∧
    run numbers (fun _ => 2) (fun _ => 0) new = [0, 1, 2, 3, 4, 5, 6, 7] := by
  decide

/-- Wrong: the old step is `new * size + id`, so the piece and the step inside it are mixed up. -/
def wrongSplit (id size new : ℕ) : Graph → Graph
  | .num z => .num z
  | .at i => if i = id then .op "ADD" (.op "MUL" (.at new) (.num size)) (.at id) else .at i
  | .op name a b => .op name (wrongSplit id size new a) (wrongSplit id size new b)
  | .none => .none
  | .loop i n body =>
    if i = id then
      .loop id ((n.over size).getD n) (.loop new (.num size) (wrongSplit id size new body))
    else .loop i n (wrongSplit id size new body)

def wrongPass : List (ℕ × ℕ × ℕ) → Graph → Option Graph
  | [], g => some g
  | (id, size, new) :: cuts, g =>
    if 0 < size ∧ id ≠ new ∧ unused new g ∧ fits id size false g then
      wrongPass cuts (wrongSplit id size new g)
    else Option.none

def WrongClaim : Prop :=
  ∀ (cuts : List (ℕ × ℕ × ℕ)) (g new : Graph), wrongPass cuts g = some new →
    ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
      run m known place new = run m known place g

/-- With the same graph it starts with 0, 2, 1, 3 and not with 0, 1, 2, 3. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := h [(0, 2, 1)] graph (wrongSplit 0 2 1 graph) (by decide) ℤ numbers (fun _ => 2) (fun _ => 0)
  revert h
  decide
