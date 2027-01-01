import Claim
import Model.Tools
import Mathlib.Analysis.Complex.ExponentialBounds

open Finset

namespace ComputeProofs.Rounding

def Ok (a : Limits) (x s : ℝ) : Prop :=
  (a.lo : ℝ) ≤ x ∧ x ≤ a.hi ∧ |x| ≤ s ∧ s ≤ a.size ∧ (a.plain = true → s = |x|)

theorem abs_le_ends {l h x : ℝ} (h1 : l ≤ x) (h2 : x ≤ h) : |x| ≤ max |l| |h| := abs_le_max_abs_abs h1 h2

theorem tidy_ok {a : Limits} {x s : ℝ} (h : Ok a x s) : Ok (tidy a) x s := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  have key : s ≤ ((if a.plain then min a.size (max |a.lo| |a.hi|) else a.size : ℚ) : ℝ) := by
    split_ifs with hp
    · push_cast
      exact le_min h4 (by rw [h5 hp]; exact abs_le_ends h1 h2)
    · exact h4
  unfold tidy
  dsimp only
  split_ifs <;> first
    | exact ⟨h1, h2, h3, by simpa [*] using key, h5⟩
    | exact ⟨h1, h2, h3, h4, h5⟩

theorem stored_ok {r : Rule} {a b : Limits} {x s : ℝ} (e : stored r a = some b) (h : Ok a x s) : Ok b x s := by
  unfold stored at e
  split_ifs at e
  cases e
  exact tidy_ok h

theorem lin {l h x y : ℝ} (h1 : l ≤ x) (h2 : x ≤ h) :
    min (l * y) (h * y) ≤ x * y ∧ x * y ≤ max (l * y) (h * y) := by
  rcases le_total 0 y with hy | hy
  · exact ⟨min_le_of_left_le (by nlinarith), le_max_of_le_right (by nlinarith)⟩
  · exact ⟨min_le_of_right_le (by nlinarith), le_max_of_le_left (by nlinarith)⟩

theorem corners {l h c d x y : ℝ} (h1 : l ≤ x) (h2 : x ≤ h) (h3 : c ≤ y) (h4 : y ≤ d) :
    min (min (l * c) (l * d)) (min (h * c) (h * d)) ≤ x * y ∧
    x * y ≤ max (max (l * c) (l * d)) (max (h * c) (h * d)) := by
  have a := lin (y := y) h1 h2
  have b := lin (y := l) h3 h4
  have e := lin (y := h) h3 h4
  simp only [mul_comm _ l, mul_comm _ h] at a b e
  exact ⟨(min_le_min b.1 e.1).trans a.1, a.2.trans (max_le_max b.2 e.2)⟩

theorem root_ok {q : ℚ} {x : ℝ} (hx : (q : ℝ) ≤ x) : ((rootBelow q : ℚ) : ℝ) ≤ √x := by
  unfold rootBelow
  dsimp only
  split_ifs with h
  · apply Real.le_sqrt_of_sq_le
    have : ((_ : ℚ) : ℝ) ≤ q := Rat.cast_le.mpr h.2
    push_cast at this
    nlinarith
  · simp

theorem exp_up {h : ℚ} {x : ℝ} (hx : x ≤ h) : Real.exp x ≤ 3 ^ ⌈h⌉₊ := by
  have h1 : x ≤ (⌈h⌉₊ : ℝ) := hx.trans (by exact_mod_cast Nat.le_ceil h)
  calc Real.exp x ≤ Real.exp (⌈h⌉₊ : ℝ) := Real.exp_le_exp.mpr h1
    _ = Real.exp 1 ^ ⌈h⌉₊ := by rw [← Real.exp_nat_mul, mul_one]
    _ ≤ 3 ^ ⌈h⌉₊ := by
      gcongr
      exact Real.exp_one_lt_three.le

theorem none_bind {α β : Type} (f : α → Option β) : (none : Option α).bind f = none := rfl

theorem guard_iff {c : Prop} [Decidable c] {α : Type} {x : Option α} {b : α} :
    (if c then none else x) = some b ↔ ¬c ∧ x = some b := by
  split_ifs with h <;> simp [h]

theorem ranges (g : Given) (p : Program) : ∀ (at_ : ℕ → ℕ) (a : Limits), Fits g p at_ → limits p = some a →
    Ok a (exact g p at_) (size g p at_) := by
  induction p with
  | input name lo hi =>
    intro at_ a f e
    cases e
    exact ⟨f.1, f.2, le_rfl, by push_cast; exact abs_le_ends f.1 f.2, fun _ => rfl⟩
  | const q =>
    intro at_ a f e
    cases e
    exact ⟨le_rfl, le_rfl, le_rfl, by simp [size], fun _ => rfl⟩
  | round r p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, e⟩ := e
    exact stored_ok e (ih at_ a f ha)
  | add r p q ih jh =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, b, hb, e⟩ := e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f.1 ha
    obtain ⟨b1, b2, b3, b4, b5⟩ := jh at_ b f.2 hb
    refine stored_ok e ⟨?_, ?_, (abs_add_le _ _).trans (add_le_add a3 b3), ?_, ?_⟩
    · push_cast; exact add_le_add a1 b1
    · push_cast; exact add_le_add a2 b2
    · push_cast; exact add_le_add a4 b4
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have h1 : (0:ℝ) ≤ a.lo := by exact_mod_cast h.1.2
      have h2 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.2
      simp only [size, exact]
      rw [a5 h.1.1.1, b5 h.1.1.2, abs_of_nonneg (h1.trans a1), abs_of_nonneg (h2.trans b1),
        abs_of_nonneg (add_nonneg (h1.trans a1) (h2.trans b1))]
  | sub r p q ih jh =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, b, hb, e⟩ := e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f.1 ha
    obtain ⟨b1, b2, b3, b4, b5⟩ := jh at_ b f.2 hb
    refine stored_ok e ⟨?_, ?_, (abs_sub _ _).trans (add_le_add a3 b3), ?_, by simp⟩
    · push_cast; exact sub_le_sub a1 b2
    · push_cast; exact sub_le_sub a2 b1
    · push_cast; exact add_le_add a4 b4
  | mul r p q ih jh =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, b, hb, e⟩ := e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f.1 ha
    obtain ⟨b1, b2, b3, b4, b5⟩ := jh at_ b f.2 hb
    have k := corners a1 a2 b1 b2
    have sa := (abs_nonneg _).trans a3
    have sb := (abs_nonneg _).trans b3
    refine stored_ok e ⟨?_, ?_, ?_, ?_, ?_⟩
    · simp only [least4]; push_cast; exact k.1
    · simp only [most4]; push_cast; exact k.2
    · simp only [size, exact, abs_mul]; exact mul_le_mul a3 b3 (abs_nonneg _) sa
    · push_cast; exact mul_le_mul a4 b4 sb (sa.trans a4)
    · intro h
      simp only [Bool.and_eq_true] at h
      simp only [size, exact, abs_mul, a5 h.1, b5 h.2]
  | div r p q ih jh =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, b, hb, h0, h1, e⟩ := e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f.1 ha
    obtain ⟨b1, b2, b3, b4, b5⟩ := jh at_ b f.2 hb
    have l0 : (0:ℝ) < b.lo := by exact_mod_cast not_le.mp h0
    have y0 := l0.trans_le b1
    have k := corners a1 a2 (inv_anti₀ y0 b2) (inv_anti₀ l0 b1)
    have sa := (abs_nonneg _).trans a3
    refine stored_ok e ⟨?_, ?_, ?_, ?_, ?_⟩
    · simp only [least4]; push_cast; simp only [div_eq_mul_inv, exact]
      rw [min_comm (_ * _) (_ * _), min_comm ((a.hi:ℝ) * _) (_ * _)]; exact k.1
    · simp only [most4]; push_cast; simp only [div_eq_mul_inv, exact]
      rw [max_comm (_ * _) (_ * _), max_comm ((a.hi:ℝ) * _) (_ * _)]; exact k.2
    · simp only [size, exact, abs_div]; gcongr
    · simp only [size, abs_of_pos y0]; push_cast
      exact div_le_div₀ (sa.trans a4) a4 l0 b1
    · intro h
      simp only [size, exact, abs_div, a5 h]
  | square r p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, e⟩ := e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f ha
    have sa := (abs_nonneg _).trans a3
    refine stored_ok e ⟨?_, ?_, ?_, ?_, ?_⟩
    · simp only [exact]
      split_ifs with h h'
      · have : (0:ℝ) ≤ a.lo := by exact_mod_cast h
        push_cast; gcongr
      · have : (a.hi:ℝ) ≤ 0 := by exact_mod_cast h'
        push_cast; nlinarith
      · push_cast; positivity
    · simp only [exact]; push_cast
      rcases le_total 0 (exact g p at_) with h | h
      · exact le_max_of_le_right (by gcongr)
      · exact le_max_of_le_left (by nlinarith)
    · simp only [exact, size, abs_pow]; gcongr
    · simp only [size]; push_cast; gcongr
    · intro h
      simp only [size, exact, abs_pow, a5 h]
  | exp r p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, h0, e⟩ := e
    · obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f ha
      have hm : Real.exp (exact g p at_) ≤ ((if a.hi ≤ 0 then 1 else 3 ^ ⌈a.hi⌉₊ : ℚ) : ℝ) := by
        split_ifs with h
        · have : (a.hi:ℝ) ≤ 0 := by exact_mod_cast h
          simpa using a2.trans this
        · push_cast; exact exp_up a2
      have hl : ((if 0 ≤ a.lo then 1 else 1 / 3 ^ ⌈-a.lo⌉₊ : ℚ) : ℝ) ≤ Real.exp (exact g p at_) := by
        split_ifs with h
        · have : (0:ℝ) ≤ a.lo := by exact_mod_cast h
          simpa using this.trans a1
        · push_cast
          have := exp_up (h := -a.lo) (x := -exact g p at_) (by push_cast; linarith)
          rw [Real.exp_neg] at this
          rw [one_div]
          exact inv_le_of_inv_le₀ (Real.exp_pos _) this
      have hs : |Real.exp (exact g p at_)| = Real.exp (exact g p at_) := abs_of_pos (Real.exp_pos _)
      refine stored_ok e ⟨?_, ?_, hs.le, ?_, fun _ => hs.symm⟩
      · exact hl
      · exact hm
      · exact hm
  | sqrt r p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, h0, e⟩ := e
    push Not at h0
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f ha
    have hb : (0:ℝ) < rootBelow a.hi := by exact_mod_cast h0.2.1
    have hs : |√(exact g p at_)| = √(exact g p at_) := abs_of_nonneg (Real.sqrt_nonneg _)
    have hm : √(exact g p at_) ≤ ((a.hi / rootBelow a.hi : ℚ) : ℝ) := by
      push_cast
      have r1 := root_ok (le_refl (a.hi:ℝ))
      have hh : (0:ℝ) ≤ a.hi := by
        by_contra hn
        rw [Real.sqrt_eq_zero_of_nonpos (not_le.mp hn).le] at r1
        linarith
      rw [le_div_iff₀ hb]
      calc _ ≤ √(a.hi:ℝ) * √(a.hi:ℝ) := by gcongr
        _ = a.hi := Real.mul_self_sqrt hh
    exact stored_ok e ⟨root_ok a1, hm, hs.le, hm, fun _ => hs.symm⟩
  | abs p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, e⟩ := e
    cases e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f ha
    refine ⟨?_, ?_, ?_, a4, ?_⟩
    · simp only [exact]
      split_ifs with h h'
      · exact a1.trans (le_abs_self _)
      · push_cast; linarith [neg_le_abs (exact g p at_)]
      · simp
    · simp only [exact]; push_cast; exact abs_le_ends a1 a2
    · simpa only [exact, size, abs_abs] using a3
    · intro h
      simpa only [exact, size, abs_abs] using a5 h
  | max p q ih jh =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, b, hb, e⟩ := e
    cases e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f.1 ha
    obtain ⟨b1, b2, b3, b4, b5⟩ := jh at_ b f.2 hb
    refine ⟨?_, ?_, abs_max_le_max_abs_abs.trans (max_le_max a3 b3), ?_, ?_⟩
    · push_cast; exact max_le_max a1 b1
    · push_cast; exact max_le_max a2 b2
    · push_cast; exact max_le_max a4 b4
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have h1 : (0:ℝ) ≤ a.lo := by exact_mod_cast h.1.2
      have h2 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.2
      simp only [size, exact]
      rw [a5 h.1.1.1, b5 h.1.1.2, abs_of_nonneg (h1.trans a1), abs_of_nonneg (h2.trans b1),
        abs_of_nonneg (le_max_of_le_left (h1.trans a1))]
  | sum r loop most deep p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, h0, h1, e⟩ := e
    · push Not at h0
      cases e
      have k := fun i (hi : i ∈ range (g.count loop)) => ih _ a (f.2 i (mem_range.mp hi)) ha
      have hc : (g.count loop : ℝ) ≤ most := by exact_mod_cast f.1
      have hz : (0:ℝ) ≤ a.size := by exact_mod_cast h0.2.2.1
      apply tidy_ok
      refine ⟨?_, ?_, (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => (k i hi).2.2.1), ?_, ?_⟩
      · have t := card_nsmul_le_sum _ _ _ fun i hi => (k i hi).1
        simp only [card_range, nsmul_eq_mul] at t
        simp only [exact]
        by_cases h : 0 ≤ a.lo
        · have h' : (0:ℝ) ≤ a.lo := by exact_mod_cast h
          rw [if_pos h]; push_cast
          exact le_trans (by positivity) t
        · have h' : (a.lo:ℝ) ≤ 0 := by exact_mod_cast (not_le.mp h).le
          rw [if_neg h]; push_cast
          nlinarith
      · have t := sum_le_card_nsmul _ _ _ fun i hi => (k i hi).2.1
        simp only [card_range, nsmul_eq_mul] at t
        simp only [exact]
        by_cases h : a.hi ≤ 0
        · have h' : (a.hi:ℝ) ≤ 0 := by exact_mod_cast h
          rw [if_pos h]; push_cast
          exact t.trans (mul_nonpos_of_nonneg_of_nonpos (by positivity) h')
        · have h' : (0:ℝ) ≤ a.hi := by exact_mod_cast (not_le.mp h).le
          rw [if_neg h]; push_cast
          nlinarith
      · have t := sum_le_card_nsmul _ _ _ fun i hi => (k i hi).2.2.2.1
        simp only [card_range, nsmul_eq_mul] at t
        simp only [size]; push_cast
        nlinarith
      · intro h
        simp only [Bool.and_eq_true, decide_eq_true_eq] at h
        have h1 : (0:ℝ) ≤ a.lo := by exact_mod_cast h.2
        simp only [size, exact]
        rw [abs_of_nonneg (sum_nonneg fun i hi => h1.trans (k i hi).1)]
        refine sum_congr rfl fun i hi => ?_
        rw [(k i hi).2.2.2.2 h.1, abs_of_nonneg (h1.trans (k i hi).1)]
  | top loop p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, e⟩ := e
    cases e
    have k := fun i : Fin (g.count loop) => ih _ a (f.2 i i.2) ha
    haveI : Nonempty (Fin (g.count loop)) := ⟨⟨0, f.1⟩⟩
    have bx : BddAbove (Set.range fun i : Fin (g.count loop) => exact g p (Function.update at_ loop i)) :=
      Set.finite_range _ |>.bddAbove
    have bs : BddAbove (Set.range fun i : Fin (g.count loop) => size g p (Function.update at_ loop i)) :=
      Set.finite_range _ |>.bddAbove
    let z : Fin (g.count loop) := ⟨0, f.1⟩
    refine ⟨(k z).1.trans (le_ciSup bx z), ciSup_le fun i => (k i).2.1, ?_, ciSup_le fun i => (k i).2.2.2.1, ?_⟩
    · refine abs_le.mpr ⟨?_, ciSup_le fun i => ((le_abs_self _).trans (k i).2.2.1).trans (le_ciSup bs i)⟩
      have t1 := le_ciSup bx z
      have t2 := le_ciSup bs z
      have t3 := (neg_abs_le _).trans t1
      have t4 := (k z).2.2.1
      simp only [exact, size]
      linarith
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have h1 : (0:ℝ) ≤ a.lo := by exact_mod_cast h.2
      simp only [size, exact]
      rw [abs_of_nonneg ((h1.trans (k z).1).trans (le_ciSup bx z))]
      refine iSup_congr fun i => ?_
      rw [(k i).2.2.2.2 h.1, abs_of_nonneg (h1.trans (k i).1)]
  | known lo hi most p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, e⟩ := e
    cases e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f.1 ha
    refine tidy_ok ⟨?_, ?_, a3, ?_, a5⟩
    · push_cast; exact max_le f.2.1 a1
    · push_cast; exact le_min f.2.2.1 a2
    · push_cast; exact le_min f.2.2.2 a4
  | afresh p ih =>
    intro at_ c f e
    simp only [limits, Option.bind_eq_bind, none_bind, guard_iff, Option.bind_eq_some_iff] at e
    obtain ⟨a, ha, e⟩ := e
    obtain ⟨a1, a2, a3, a4, a5⟩ := ih at_ a f ha
    split_ifs at e with h
    · cases e
      exact ⟨a1, a2, le_rfl, a3.trans a4, fun _ => rfl⟩
    · cases e
      exact tidy_ok ⟨a1, a2, le_rfl, by push_cast; exact abs_le_ends a1 a2, fun _ => rfl⟩

theorem small (g : Given) (p : Program) (at_ : ℕ → ℕ) (f : Fits g p at_) (h : (limits p).isSome) :
    |exact g p at_| ≤ size g p at_ ∧ size g p at_ ≤ sizeOf p := by
  obtain ⟨a, ha⟩ := Option.isSome_iff_exists.mp h
  have k := ranges g p at_ a f ha
  simp only [sizeOf, ha]
  exact ⟨k.2.2.1, k.2.2.2.1⟩

end ComputeProofs.Rounding

open ComputeProofs Rounding

theorem proof : Claim := by
  intro r e s loop n deep score value g at_ h0 hn fs fv ls lv
  have ks := fun i hi => small g score _ (fs i hi) ls
  have kv := fun i hi => small g value _ (fv i hi) lv
  haveI : Nonempty (Fin (g.count loop)) := ⟨⟨0, h0⟩⟩
  have bx : BddAbove (Set.range fun i : Fin (g.count loop) => exact g score (Function.update at_ loop i)) :=
    Set.finite_range _ |>.bddAbove
  obtain ⟨m, hm⟩ := exists_eq_ciSup_of_finite
    (f := fun i : Fin (g.count loop) => exact g score (Function.update at_ loop i))
  have hS : (⨆ i : Fin (g.count loop), size g score (Function.update at_ loop i)) ≤ Rounding.sizeOf score :=
    ciSup_le fun i => (ks i i.2).2
  have hT : ∀ i < g.count loop, exact g score (Function.update at_ loop i) ≤
      ⨆ i : Fin (g.count loop), exact g score (Function.update at_ loop i) := fun i hi => le_ciSup bx ⟨i, hi⟩
  set T := ⨆ i : Fin (g.count loop), exact g score (Function.update at_ loop i) with hTd
  have hTl : |T| ≤ Rounding.sizeOf score := by rw [← hm]; exact (ks m m.2).1.trans (ks m m.2).2
  let w : ℕ → ℝ := fun i => Real.exp (exact g score (Function.update at_ loop i) - T)
  have w0 : ∀ i, 0 < w i := fun i => Real.exp_pos _
  have w1 : 1 ≤ ∑ i ∈ range (g.count loop), w i := by
    refine le_trans ?_ (single_le_sum (fun i _ => (w0 i).le) (mem_range.mpr m.2))
    simp only [w, hm, sub_self, Real.exp_zero, le_refl]
  have w2 : ∑ i ∈ range (g.count loop), w i ≤ n := by
    have t := sum_le_card_nsmul (range (g.count loop)) w 1 fun i hi => by
      simpa [w] using hT i (mem_range.mp hi)
    simp only [card_range, nsmul_eq_mul, mul_one] at t
    exact t.trans (by exact_mod_cast hn)
  have fw : ∀ i < g.count loop, Fits g (.known (-(2 * Rounding.sizeOf score)) 0 (2 * Rounding.sizeOf score)
      (.sub unrounded score (.top loop score))) (Function.update at_ loop i) := by
    intro i hi
    have a := ks i hi
    have b := abs_le.mp (a.1.trans a.2)
    have c := abs_le.mp hTl
    refine ⟨⟨fs i hi, h0, fun j hj => by simpa using fs j hj⟩, ?_, ?_, ?_⟩
    · simp only [exact, Function.update_idem]; push_cast; linarith
    · simp only [exact, Function.update_idem]; push_cast; linarith [hT i hi]
    · simp only [size, Function.update_idem]; push_cast; linarith
  have V1 : ∑ i ∈ range (g.count loop), w i * size g value (Function.update at_ loop i) ≤
      Rounding.sizeOf value * ∑ i ∈ range (g.count loop), w i := by
    rw [mul_sum]
    refine sum_le_sum fun i hi => ?_
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right (kv i (mem_range.mp hi)).2 (w0 i).le
  have V2 : |∑ i ∈ range (g.count loop), w i * exact g value (Function.update at_ loop i)| ≤
      ∑ i ∈ range (g.count loop), w i * size g value (Function.update at_ loop i) := by
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
    rw [abs_mul, abs_of_pos (w0 i)]
    exact mul_le_mul_of_nonneg_left (kv i (mem_range.mp hi)).1 (w0 i).le
  have W : 0 < ∑ i ∈ range (g.count loop), w i := by linarith
  have V3 := abs_le.mp (V2.trans V1)
  refine ⟨⟨⟨hn, fun i hi => ⟨fw i hi, fv i hi⟩⟩, ⟨hn, fw⟩, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  all_goals simp only [exact, size, Function.update_idem]
  all_goals push_cast
  · exact w1
  · exact w2
  · exact w2
  · exact (le_div_iff₀ W).mpr (by linarith [V3.1])
  · exact (div_le_iff₀ W).mpr V3.2
  · rw [abs_of_pos W]
    exact (div_le_iff₀ W).mpr V1
