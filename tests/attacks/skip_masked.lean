import Claim
import Model.Tools

open ComputeProofs Masked

/-- Three keys with the values 3, 5 and 4. The second one is hidden, and its score is NaN. -/
noncomputable def keys : List (Key Num) :=
  [⟨false, .real 0, [.mul (.real 2), .convert true], [.mul (.real 3)]⟩,
   ⟨true, .nan, [.mul (.real 2), .convert true], [.mul (.real 5)]⟩,
   ⟨false, .real 0, [.mul (.real 2), .convert true], [.mul (.real 4)]⟩]

def needed (k : Key Num) : Bool := !k.hidden

theorem fine : ∀ k ∈ keys, needed k = false →
    k.hidden = true ∧ (∀ s ∈ k.before, exact.fineBefore s) ∧ ∀ s ∈ k.after, exact.fineAfter s := by
  simp [keys, needed, Chip.fineBefore, Chip.fineAfter, exact, Num.finite]

theorem start_real : exact.start = .real 0 := rfl
theorem minusInf_num : exact.minusInf = .minusInf := rfl
theorem convert_num (b : Bool) (x : Num) : exact.convert b x = x := rfl
theorem add_real (a b : ℝ) : exact.add (.real a) (.real b) = .real (a + b) := rfl
theorem mul_real (a b : ℝ) : exact.mul (.real a) (.real b) = .real (a * b) := rfl
theorem exp_real (a : ℝ) : exact.exp (.real a) = .real (Real.exp a) := rfl
theorem exp_hidden : exact.exp .minusInf = .real 0 := rfl
theorem hidden_times_2 : exact.mul .minusInf (.real 2) = .minusInf := exact.minusInf_mul (show (0 : ℝ) < 2 by norm_num)

theorem sum_keys : exact.sum keys = .real 7 := by
  norm_num [Chip.sum, Chip.term, Chip.score, Chip.step, keys, start_real, minusInf_num, convert_num, add_real, mul_real,
    exp_real, exp_hidden, hidden_times_2]

/-- With exact numbers: the second key is skipped, the other two aren't, and the answer is 3 + 4. -/
theorem not_empty :
    (∀ k ∈ keys, needed k = false →
      k.hidden = true ∧ (∀ s ∈ k.before, exact.fineBefore s) ∧ ∀ s ∈ k.after, exact.fineAfter s) ∧
    keys.length = 3 ∧ (keys.filter needed).length = 2 ∧ exact.sum keys = .real 7 :=
  ⟨fine, rfl, rfl, sum_keys⟩

/-- Wrong: the loop over the needed keys stops one key too early. -/
def WrongClaim : Prop :=
  ∀ (F : Type) (c : Chip F) (keys : List (Key F)) (needed : Key F → Bool),
    (∀ k ∈ keys, needed k = false →
      k.hidden = true ∧ (∀ s ∈ k.before, c.fineBefore s) ∧ ∀ s ∈ k.after, c.fineAfter s) →
    c.sum (keys.filter needed).dropLast = c.sum keys

/-- With the same three keys it gives 3 and not 7. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := h Num exact keys needed fine
  rw [sum_keys] at h
  norm_num [Chip.sum, Chip.term, Chip.score, Chip.step, keys, needed, start_real, convert_num, add_real, mul_real,
    exp_real] at h

/-- Without "only finite numbers after the exp" it's false: a hidden key with the value infinity gives 0 * infinity, NaN. -/
theorem condition_needed : ¬ ∀ (F : Type) (c : Chip F) (keys : List (Key F)) (needed : Key F → Bool),
    (∀ k ∈ keys, needed k = false → k.hidden = true ∧ (∀ s ∈ k.before, c.fineBefore s)) →
    c.sum (keys.filter needed) = c.sum keys := by
  intro h
  have h := h Num exact [⟨true, .real 0, [], [.mul .inf]⟩] (fun _ => false) (by simp)
  have e : exact.mul (.real 0) .inf = .nan := by simp [exact, HMul.hMul, Mul.mul, Num.mul, Num.infTimes]
  have n : exact.add (.real 0) .nan = .nan := rfl
  simp [Chip.sum, Chip.term, Chip.score, Chip.step, start_real, minusInf_num, exp_hidden, e, n] at h
