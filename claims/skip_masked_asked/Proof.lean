import Claim
import Model.Tools

open ComputeProofs Asked

theorem same_refl (a : Ieee ℝ) : Ieee.Same a a := by
  cases a <;> simp [Ieee.Same, Ieee.finite]

theorem add_ne (s t : Ieee ℝ) (h : s ≠ .minusZero) : Ieee.add s t ≠ .minusZero := by
  cases s <;> cases t <;> simp_all [Ieee.add]

theorem minusInf_mul (x : ℝ) (hx : 0 < x) : Ieee.mul .minusInf (.real x) = .minusInf := by
  change (if (true && decide (x = 0)) = true then Ieee.nan
    else Ieee.infWith (true ^^ decide (x < 0))) = Ieee.minusInf
  simp [hx.ne', not_lt.mpr hx.le, Ieee.infWith]

/-- A hidden term is 0 or -0. -/
theorem hidden_term (shift scale v : Ieee ℝ) (h1 : shift.finite = true)
    (h2 : Ieee.less (.real 0) scale = true) (h3 : Ieee.less scale .inf = true)
    (h4 : v.finite = true) :
    Ieee.mul (Ieee.exp (Ieee.mul (Ieee.add .minusInf shift) scale)) v = .real 0 ∨
    Ieee.mul (Ieee.exp (Ieee.mul (Ieee.add .minusInf shift) scale)) v = .minusZero := by
  have h : Ieee.mul (Ieee.add .minusInf shift) scale = .minusInf := by
    have e : Ieee.add .minusInf shift = .minusInf := by
      cases shift <;> simp_all [Ieee.finite, Ieee.add]
    rw [e]
    cases scale with
    | real x => exact minusInf_mul x (of_decide_eq_true h2)
    | _ => simp_all [Ieee.less, Ieee.val]
  rw [h]
  cases v <;> simp_all [Ieee.finite, Ieee.exp, Ieee.mul, Ieee.val, Ieee.finiteWith]
  all_goals exact em _

theorem add_zero' (s t : Ieee ℝ) (h : s ≠ .minusZero) (ht : t = .real 0 ∨ t = .minusZero) :
    Ieee.add s t = s := by
  rcases ht with rfl | rfl <;> cases s <;> simp_all [Ieee.add, Ieee.val]

theorem finite_of (a : Ieee ℝ) (h : isFinite a = true) : a.finite = true := by
  cases a <;> simp_all [isFinite, isNaN, isInf, Calc.equal, Calc.abs, Calc.inf, Ieee.equal,
    Ieee.abs, Ieee.finite]

theorem folds (f g : Ieee ℝ → ℕ → Ieee ℝ) (l : List ℕ)
    (h : ∀ i ∈ l, ∀ s, s ≠ .minusZero → f s i = g s i ∧ g s i ≠ .minusZero) :
    ∀ s, s ≠ .minusZero → l.foldl f s = l.foldl g s := by
  induction l with
  | nil => intro s _; rfl
  | cons a l ih =>
    intro s hs
    obtain ⟨e, ne⟩ := h a (by simp) s hs
    simp only [List.foldl_cons, e]
    exact ih (fun i hi => h i (by simp [hi])) _ ne

theorem proof : Claim := by
  intro n score hidden value shift scale _ _ _ _ _ ha
  simp only [applies, every, Bool.and_eq_true, List.all_eq_true, List.mem_range] at ha
  obtain ⟨⟨⟨h2, h3⟩, h1⟩, h4⟩ := ha
  have h2' : Ieee.less (.real 0) scale = true := by
    have e : (Calc.rat 0 : Ieee ℝ) = .real 0 := congrArg Ieee.real Rat.cast_zero
    rw [e] at h2
    exact h2
  have key : before n score hidden value shift scale = after n score hidden value shift scale := by
    apply folds
    · intro i hi s hs
      cases hh : hidden i
      · exact ⟨by simp, add_ne s _ hs⟩
      · simp only [ite_true, Bool.not_true, Bool.false_eq_true, ite_false]
        exact ⟨add_zero' s _ hs (hidden_term shift scale (value i) (finite_of _ h1) h2' h3
          (finite_of _ (h4 i (List.mem_range.mp hi)))), hs⟩
    · intro h; cases h
  rw [key]
  exact same_refl _
