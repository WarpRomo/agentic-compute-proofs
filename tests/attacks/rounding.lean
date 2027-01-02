import Claim
import Model.Tools

open ComputeProofs Rounding Program

/-- A loop that adds up two numbers from 1 to 2, in 16 bits. -/
def program : Program := sum half 0 2 1 (input 0 1 2)

/-- Both numbers are 2. -/
def given : Given := ⟨fun _ _ => 2, fun _ => 2⟩

def start (_ : ℕ) : ℕ := 0

/-- The worst answer that the rule for 16 bits allows for 2 + 2. -/
noncomputable def answer : ℝ := 4 + (4 / 2 ^ 11 + 1 / 2 ^ 25)

theorem fits : Fits given program start := ⟨le_rfl, fun i _ => by norm_num [Fits, given]⟩

theorem exact_4 : exact given program start = 4 := by norm_num [exact, program, given]

theorem size_4 : size given program start = 4 := by norm_num [size, program, given]

theorem runs : Runs given program start answer := by
  refine ⟨fun _ => 2, 1, 1, fun i _ => rfl, le_rfl, by norm_num, ?_⟩
  refine .both (.one 2) (.one 2) (List.Perm.refl _) fun _ => ?_
  norm_num [answer, half, abs_of_pos]

/-- What `limits` finds: more than half of it is really reached, and it's below 0.002. -/
theorem limit : ∃ a, limits program = some a ∧ a.size = 4 ∧ a.off ≤ 2 / 1000 ∧ a.off / 2 < 4 / 2 ^ 11 := by
  have h : (limits program).any (fun a => decide (a.size = 4 ∧ a.off ≤ 2 / 1000 ∧ a.off / 2 < 4 / 2 ^ 11)) = true := by
    decide +kernel
  obtain ⟨a, h, k⟩ := Option.any_eq_true _ _ |>.mp h
  exact ⟨a, h, of_decide_eq_true k⟩

/-- All conditions hold, the chip's answer isn't the exact one, and the limit is small. -/
theorem not_empty :
    Fits given program start ∧ Runs given program start answer ∧ (∃ a, limits program = some a ∧ a.off ≤ 2 / 1000) ∧
    exact given program start = 4 ∧ answer ≠ 4 := by
  obtain ⟨a, h, _, k, _⟩ := limit
  exact ⟨fits, runs, ⟨a, h, k⟩, exact_4, by norm_num [answer]⟩

/-- Wrong: both limits are half as large. -/
def WrongClaim : Prop :=
  ∀ (p : Program) (g : Given) (at_ : ℕ → ℕ) (v : ℝ) (a : Limits), Fits g p at_ → Runs g p at_ v → limits p = some a →
    (a.lo ≤ exact g p at_ ∧ exact g p at_ ≤ a.hi) ∧
    |v - exact g p at_| ≤ (a.rel * size g p at_ + a.abs) / 2 ∧ |v - exact g p at_| ≤ a.off / 2

/-- The worst answer of the same program is off by more. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  obtain ⟨a, e, _, _, k⟩ := limit
  have h := (h program given start answer a fits runs e).2.2
  have k : ((a.off / 2 : ℚ) : ℝ) < ((4 / 2 ^ 11 : ℚ) : ℝ) := Rat.cast_lt.mpr k
  push_cast at k
  rw [exact_4, answer, add_sub_cancel_left, abs_of_pos (by norm_num)] at h
  have := h.trans_lt k
  norm_num at this
