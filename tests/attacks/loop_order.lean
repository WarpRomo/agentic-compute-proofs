import Claim
import Model.Tools

open ComputeProofs Loops

/-- Whole numbers. ADD and MUL do what they say, and any other operation makes one number of two: 10 * a + b. -/
def numbers : Meaning ℤ where
  whole z := z
  op name a b := if name = "ADD" then a.sum + b.sum else if name = "MUL" then a.sum * b.sum else 10 * a.sum + b.sum
  add _ _ := by simp
  mul _ _ := by simp

/-- Loop 0 has 2 steps, loop 1 has 3. -/
def loops : List (ℕ × Length) := [(0, .num 2), (1, .num 3)]
def others : List (ℕ × Length) := [(1, .num 3), (0, .num 2)]
def body : Graph := .op "PAIR" (.at 0) (.at 1)

/-- All conditions hold, and the results are the same six numbers in another order. -/
theorem not_empty :
    (loops.map Prod.fst).Nodup ∧ others.Perm loops ∧
    run numbers (fun _ => 0) (fun _ => 0) (nest loops body) = [0, 1, 2, 10, 11, 12] ∧
    run numbers (fun _ => 0) (fun _ => 0) (nest others body) = [0, 10, 1, 11, 2, 12] := by
  refine ⟨by decide, .swap _ _ _, ?_, ?_⟩ <;> decide

/-- Wrong: the loops change places, but each place keeps its length. -/
def WrongClaim : Prop :=
  ∀ (loops others : List (ℕ × Length)) (body : Graph),
    (loops.map Prod.fst).Nodup → others.Perm loops →
      ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
        (run m known place (nest ((others.map Prod.fst).zip (loops.map Prod.snd)) body)).Perm
          (run m known place (nest loops body))

/-- With the same loops it works out 20, and 2 is missing. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := h loops others body not_empty.1 not_empty.2.1 ℤ numbers (fun _ => 0) (fun _ => 0)
  revert h
  decide

/-- Without "no two loops have the same number" it's false: the inner loop hides the outer one, and they have 2 and 3 steps. -/
theorem condition_needed : ¬ ∀ (loops others : List (ℕ × Length)) (body : Graph), others.Perm loops →
    ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
      (run m known place (nest others body)).Perm (run m known place (nest loops body)) := by
  intro h
  have h := h [(0, .num 2), (0, .num 3)] [(0, .num 3), (0, .num 2)] (.at 0) (.swap _ _ _) ℤ numbers (fun _ => 0) (fun _ => 0)
  revert h
  decide
