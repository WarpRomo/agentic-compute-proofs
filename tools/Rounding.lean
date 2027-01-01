import Proof_average_facts
import Proof_ranges

/-! What tools/rounding.py uses to turn proved facts into proofs about the steps of a kernel. `p` is the step that the
fact is about. It may have roundings in between, which change nothing about the exact value. -/

open Finset

namespace ComputeProofs.Rounding
open Program

variable {g : Given} {loop : ℕ} {at_ : ℕ → ℕ} {p w v s : Program}

theorem got (h : (limits p).isSome) :
    ∃ a, limits p = some a ∧ lowOf p = a.lo ∧ highOf p = a.hi ∧ Rounding.sizeOf p = a.size := by
  obtain ⟨a, h⟩ := Option.isSome_iff_exists.mp h
  exact ⟨a, h, by simp [lowOf, h], by simp [highOf, h], by simp [Rounding.sizeOf, h]⟩

/-- Weights: never below 0, and their size is just their value. -/
def weights (p : Program) : Bool := match limits p with
  | some a => decide (0 ≤ a.lo) && a.plain
  | none => false

theorem weights_got (h : weights w = true) : ∃ a, limits w = some a ∧ 0 ≤ a.lo ∧ a.plain = true ∧ lowOf w = a.lo := by
  cases h' : limits w <;> simp_all [weights, lowOf]

/-- A score minus the largest one. -/
theorem below (fits : Fits g p at_) (found : (limits p).isSome) (inside : at_ loop < g.count loop)
    (e : exact g p at_ = exact g s at_ - ⨆ j : Fin (g.count loop), exact g s (Function.update at_ loop j)) :
    Fits g (known (lowOf p) 0 (Rounding.sizeOf p) p) at_ := by
  obtain ⟨h1, -, -, h4⟩ := proof_ranges g p at_ fits found
  have h := (proof_average_facts g loop at_ (const 0) (const 0) s _ _ (by omega) (fun _ _ => trivial) rfl le_rfl
    (fun _ _ => trivial) rfl).2.1 (at_ loop) inside
  simp only [Function.update_eq_self] at h
  exact ⟨fits, h1, by rw [e]; simpa using h, h4⟩

/-- The sum of `e ^ (score - largest score)`. -/
theorem from_one (fits : Fits g p at_) (found : (limits p).isSome) (some_step : 0 < g.count loop)
    (e : exact g p at_ = ∑ i ∈ range (g.count loop), Real.exp (exact g s (Function.update at_ loop i) -
      ⨆ j : Fin (g.count loop), exact g s (Function.update (Function.update at_ loop i) loop j))) :
    Fits g (known 1 (highOf p) (Rounding.sizeOf p) p) at_ := by
  obtain ⟨-, h2, -, h4⟩ := proof_ranges g p at_ fits found
  have h := (proof_average_facts g loop at_ (const 0) (const 0) s _ _ some_step (fun _ _ => trivial) rfl le_rfl
    (fun _ _ => trivial) rfl).2.2.1
  exact ⟨fits, by rw [e]; simpa using h, h2, h4⟩

/-- The sum of any weights. -/
theorem from_least (fits : Fits g p at_) (found : (limits p).isSome) (some_step : 0 < g.count loop)
    (fits_w : ∀ i < g.count loop, Fits g w (Function.update at_ loop i)) (good : weights w = true)
    (e : exact g p at_ = ∑ i ∈ range (g.count loop), exact g w (Function.update at_ loop i)) :
    Fits g (known (lowOf w) (highOf p) (Rounding.sizeOf p) p) at_ := by
  obtain ⟨-, h2, -, h4⟩ := proof_ranges g p at_ fits found
  obtain ⟨a, h5, h6, -, h7⟩ := weights_got good
  have h := (proof_average_facts g loop at_ w (const 0) (const 0) _ _ some_step fits_w h5 h6
    (fun _ _ => trivial) rfl).1
  exact ⟨fits, by rw [e, h7]; exact h, h2, h4⟩

/-- One weight divided by the sum of all. -/
theorem share (fits : Fits g p at_) (inside : at_ loop < g.count loop)
    (fits_w : ∀ i < g.count loop, Fits g w (Function.update at_ loop i)) (good : weights w = true)
    (e : exact g p at_ = exact g w at_ / ∑ j ∈ range (g.count loop), exact g w (Function.update at_ loop j))
    (e' : size g p at_ = size g w at_ / |∑ j ∈ range (g.count loop), exact g w (Function.update at_ loop j)|) :
    Fits g (known 0 1 1 p) at_ := by
  obtain ⟨a, h5, h6, h7, -⟩ := weights_got good
  have h := proof_average_facts g loop at_ w (const 0) (const 0) _ _ (by omega) fits_w h5 h6 (fun _ _ => trivial) rfl
  have h1 := h.2.2.2.1 (at_ loop) inside
  have h2 := (h.2.2.2.2.2.2 h7).1 (at_ loop) inside
  simp only [Function.update_eq_self] at h1 h2
  exact ⟨fits, by rw [e]; simpa using h1.1, by rw [e]; simpa using h1.2, by rw [e']; simpa using h2⟩

/-- An average, divided by the sum of the weights at the end. -/
theorem average (fits : Fits g p at_) (some_step : 0 < g.count loop)
    (fits_w : ∀ i < g.count loop, Fits g w (Function.update at_ loop i)) (good : weights w = true)
    (fits_v : ∀ i < g.count loop, Fits g v (Function.update at_ loop i)) (found : (limits v).isSome)
    (e : exact g p at_ = (∑ i ∈ range (g.count loop), exact g w (Function.update at_ loop i) *
      exact g v (Function.update at_ loop i)) / ∑ i ∈ range (g.count loop), exact g w (Function.update at_ loop i))
    (e' : size g p at_ = (∑ i ∈ range (g.count loop), size g w (Function.update at_ loop i) *
      size g v (Function.update at_ loop i)) / |∑ i ∈ range (g.count loop), exact g w (Function.update at_ loop i)|) :
    Fits g (known (-Rounding.sizeOf v) (Rounding.sizeOf v) (Rounding.sizeOf v) p) at_ := by
  obtain ⟨a, h5, h6, h7, -⟩ := weights_got good
  obtain ⟨b, h8, -, -, h9⟩ := got found
  have h := proof_average_facts g loop at_ w v (const 0) _ _ some_step fits_w h5 h6 fits_v h8
  have h1 := abs_le.mp h.2.2.2.2.1
  exact ⟨fits, by rw [e, h9]; push_cast; exact h1.1, by rw [e, h9]; exact h1.2, by
    rw [e', h9]; exact (h.2.2.2.2.2.2 h7).2.1⟩

/-- An average whose weights were divided by their sum first. -/
theorem average_of_shares (fits : Fits g p at_) (some_step : 0 < g.count loop)
    (fits_w : ∀ i < g.count loop, Fits g w (Function.update at_ loop i)) (good : weights w = true)
    (fits_v : ∀ i < g.count loop, Fits g v (Function.update at_ loop i)) (found : (limits v).isSome)
    (e : exact g p at_ = ∑ i ∈ range (g.count loop), exact g w (Function.update at_ loop i) /
      (∑ j ∈ range (g.count loop), exact g w (Function.update (Function.update at_ loop i) loop j)) *
      exact g v (Function.update at_ loop i))
    (e' : size g p at_ = ∑ i ∈ range (g.count loop), size g w (Function.update at_ loop i) /
      |∑ j ∈ range (g.count loop), exact g w (Function.update (Function.update at_ loop i) loop j)| *
      size g v (Function.update at_ loop i)) :
    Fits g (known (-Rounding.sizeOf v) (Rounding.sizeOf v) (Rounding.sizeOf v) p) at_ := by
  obtain ⟨a, h5, h6, h7, -⟩ := weights_got good
  obtain ⟨b, h8, -, -, h9⟩ := got found
  have h := proof_average_facts g loop at_ w v (const 0) _ _ some_step fits_w h5 h6 fits_v h8
  have h1 := abs_le.mp h.2.2.2.2.2.1
  exact ⟨fits, by rw [e, h9]; push_cast; exact h1.1, by rw [e, h9]; exact h1.2, by
    rw [e', h9]; exact (h.2.2.2.2.2.2 h7).2.2⟩

/-- Compilers often write `x / y` as `x * (1 / y)`. -/
theorem times (x y : ℝ) : x * (((1 : ℚ) : ℝ) / y) = x / y := by simp [div_eq_mul_inv]

theorem times_size (x y : ℝ) : x * (|((1 : ℚ) : ℝ)| / |y|) = x / |y| := by simp [div_eq_mul_inv]

theorem average_of_shares_times (fits : Fits g p at_) (some_step : 0 < g.count loop)
    (fits_w : ∀ i < g.count loop, Fits g w (Function.update at_ loop i)) (good : weights w = true)
    (fits_v : ∀ i < g.count loop, Fits g v (Function.update at_ loop i)) (found : (limits v).isSome)
    (e : exact g p at_ = ∑ i ∈ range (g.count loop), exact g w (Function.update at_ loop i) * (((1 : ℚ) : ℝ) /
      (∑ j ∈ range (g.count loop), exact g w (Function.update (Function.update at_ loop i) loop j))) *
      exact g v (Function.update at_ loop i))
    (e' : size g p at_ = ∑ i ∈ range (g.count loop), size g w (Function.update at_ loop i) * (|((1 : ℚ) : ℝ)| /
      |∑ j ∈ range (g.count loop), exact g w (Function.update (Function.update at_ loop i) loop j)|) *
      size g v (Function.update at_ loop i)) :
    Fits g (known (-Rounding.sizeOf v) (Rounding.sizeOf v) (Rounding.sizeOf v) p) at_ :=
  average_of_shares fits some_step fits_w good fits_v found (by simpa only [times] using e)
    (by simpa only [times_size] using e')

end ComputeProofs.Rounding
