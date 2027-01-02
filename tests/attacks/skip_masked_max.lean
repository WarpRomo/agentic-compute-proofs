import Claim
import Model.Tools

open ComputeProofs Masked

/-- Three keys with the scores 1, NaN and 4, all doubled. The second one is hidden. -/
noncomputable def keys : List (Key Num) :=
  [⟨false, .real 1, [.mul (.real 2)], []⟩, ⟨true, .nan, [.mul (.real 2)], []⟩, ⟨false, .real 4, [.mul (.real 2)], []⟩]

def needed (k : Key Num) : Bool := !k.hidden

theorem fine : ∀ k ∈ keys, needed k = false → k.hidden = true ∧ ∀ s ∈ k.before, exact.fineBefore s := by
  simp [keys, needed, Chip.fineBefore, exact]

theorem minusInf_num : exact.minusInf = .minusInf := rfl
theorem mul_real (a b : ℝ) : exact.mul (.real a) (.real b) = .real (a * b) := rfl
theorem hidden_times_2 : exact.mul .minusInf (.real 2) = .minusInf := exact.minusInf_mul (show (0 : ℝ) < 2 by norm_num)
theorem less_real (a b : ℝ) : exact.less (.real a) (.real b) ↔ a < b := Iff.rfl
theorem above_minusInf (a : ℝ) : exact.less .minusInf (.real a) := trivial
theorem below_minusInf (a : Num) : ¬ exact.less a .minusInf := exact.not_less_minusInf a

theorem max_keys : exact.maximum keys = .real 8 := by
  norm_num [Chip.maximum, Chip.max, Chip.score, Chip.step, keys, minusInf_num, mul_real, hidden_times_2, less_real,
    above_minusInf, below_minusInf]

/-- With exact numbers: the second key is skipped, the other two aren't, and the maximum is 2 * 4. -/
theorem not_empty :
    (∀ k ∈ keys, needed k = false → k.hidden = true ∧ ∀ s ∈ k.before, exact.fineBefore s) ∧
    keys.length = 3 ∧ (keys.filter needed).length = 2 ∧ exact.maximum keys = .real 8 :=
  ⟨fine, rfl, rfl, max_keys⟩

/-- Wrong: the loop over the needed keys stops one key too early. -/
def WrongClaim : Prop :=
  ∀ (F : Type) (c : Chip F) (keys : List (Key F)) (needed : Key F → Bool),
    (∀ k ∈ keys, needed k = false → k.hidden = true ∧ ∀ s ∈ k.before, c.fineBefore s) →
    c.maximum (keys.filter needed).dropLast = c.maximum keys

/-- With the same three keys it gives 2 and not 8. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := h Num exact keys needed fine
  rw [max_keys] at h
  norm_num [Chip.maximum, Chip.max, Chip.score, Chip.step, keys, needed, minusInf_num, mul_real, above_minusInf] at h

/-- Without "only positive factors before the exp" it's false: minus infinity times -1 is infinity, the new maximum. -/
theorem condition_needed : ¬ ∀ (F : Type) (c : Chip F) (keys : List (Key F)) (needed : Key F → Bool),
    (∀ k ∈ keys, needed k = false → k.hidden = true) → c.maximum (keys.filter needed) = c.maximum keys := by
  intro h
  have h := h Num exact [⟨true, .real 0, [.mul (.real (-1))], []⟩] (fun _ => false) (by simp)
  have e : exact.mul .minusInf (.real (-1)) = .inf := by simp [exact, HMul.hMul, Mul.mul, Num.mul, Num.infTimes]
  have l : exact.less .minusInf .inf := trivial
  simp [Chip.maximum, Chip.max, Chip.score, Chip.step, minusInf_num, e, l] at h
