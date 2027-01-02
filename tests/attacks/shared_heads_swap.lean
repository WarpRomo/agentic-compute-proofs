import Claim
import Model.Tools

open ComputeProofs Loops

/-- Whole numbers. ADD and MUL do what they say, and any other operation makes one number of two: 10 * a + b. -/
def numbers : Meaning ℤ where
  whole z := z
  op name a b := if name = "ADD" then a.sum + b.sum else if name = "MUL" then a.sum * b.sum else 10 * a.sum + b.sum
  add _ _ := by simp
  mul _ _ := by simp

/-- Loop 0 has 2 steps, and loop 1 inside it has 3. -/
def graph : Graph := .loop 0 (.num 2) (.loop 1 (.num 3) (.op "PAIR" (.at 0) (.at 1)))

/-- The same with each other's numbers. -/
def new : Graph := .loop 1 (.num 2) (.loop 0 (.num 3) (.op "PAIR" (.at 1) (.at 0)))

/-- The swap is allowed and changes the graph, and both graphs work out the same six numbers in the same order. -/
theorem not_empty :
    swap [(0, 1), (1, 0)] graph = some new ∧ new ≠ graph ∧
    run numbers (fun _ => 0) (fun _ => 0) graph = [0, 1, 2, 10, 11, 12] ∧
    run numbers (fun _ => 0) (fun _ => 0) new = [0, 1, 2, 10, 11, 12] := by
  decide

/-- Wrong: the loops get new numbers, but the places that use them keep the old ones. -/
def wrongRenumber (swaps : List (ℕ × ℕ)) : Graph → Graph
  | .num z => .num z
  | .at i => .at i
  | .op name a b => .op name (wrongRenumber swaps a) (wrongRenumber swaps b)
  | .none => .none
  | .loop i n body => .loop (newNumber swaps i) n (wrongRenumber swaps body)

def wrongSwap (swaps : List (ℕ × ℕ)) (g : Graph) : Option Graph :=
  if (swaps.map Prod.fst).Nodup ∧ (swaps.map Prod.snd).Perm (swaps.map Prod.fst) ∧ closed [] g then
    some (wrongRenumber swaps g)
  else Option.none

def WrongClaim : Prop :=
  ∀ (swaps : List (ℕ × ℕ)) (g new : Graph), wrongSwap swaps g = some new →
    ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
      run m known place new = run m known place g

/-- With the same graph the second number is 10 and not 1. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := h [(0, 1), (1, 0)] graph (wrongRenumber [(0, 1), (1, 0)] graph) (by decide) ℤ numbers (fun _ => 0) (fun _ => 0)
  revert h
  decide
