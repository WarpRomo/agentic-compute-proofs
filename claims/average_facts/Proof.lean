import Claim
import Model.Tools
import Mathlib.Analysis.Complex.ExponentialBounds

open ComputeProofs Rounding Finset

/-- value `x` with size `s` is inside the limits -/
def Inside (x s : ℝ) (a : Limits) : Prop :=
  (a.lo : ℝ) ≤ x ∧ x ≤ a.hi ∧ |x| ≤ s ∧ s ≤ a.size ∧ (a.plain = true → s = |x|)

theorem abs_le_ends {x l h : ℝ} (h1 : l ≤ x) (h2 : x ≤ h) : |x| ≤ max |l| |h| :=
  abs_le_max_abs_abs h1 h2

theorem inside_tidy {x s : ℝ} {a : Limits} (h : Inside x s a) : Inside x s (tidy a) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  have key : s ≤ ((if a.plain then min a.size (max |a.lo| |a.hi|) else a.size : ℚ) : ℝ) := by
    split_ifs with hp
    · push_cast
      exact le_min h4 ((h5 hp).le.trans (abs_le_ends h1 h2))
    · exact h4
  unfold tidy
  dsimp only
  split_ifs <;> first | exact ⟨h1, h2, h3, by simp_all, h5⟩

theorem inside_stored {x s : ℝ} {r : Rule} {a b : Limits} (hb : stored r a = some b) (h : Inside x s a) :
    Inside x s b := by
  unfold stored at hb
  split_ifs at hb
  obtain rfl := Option.some.inj hb
  exact inside_tidy h

theorem low_mul {x y l h l' h' m : ℝ} (h1 : l ≤ x) (h2 : x ≤ h) (h3 : l' ≤ y) (h4 : y ≤ h')
    (a1 : m ≤ l * l') (a2 : m ≤ l * h') (a3 : m ≤ h * l') (a4 : m ≤ h * h') : m ≤ x * y := by
  rcases le_total 0 y with hy | hy
  · have := mul_le_mul_of_nonneg_right h1 hy
    rcases le_total 0 l with hl | hl
    · have := mul_le_mul_of_nonneg_left h3 hl; linarith
    · have := mul_le_mul_of_nonpos_left h4 hl; linarith
  · have := mul_le_mul_of_nonpos_right h2 hy
    rcases le_total 0 h with hl | hl
    · have := mul_le_mul_of_nonneg_left h3 hl; linarith
    · have := mul_le_mul_of_nonpos_left h4 hl; linarith

theorem high_mul {x y l h l' h' m : ℝ} (h1 : l ≤ x) (h2 : x ≤ h) (h3 : l' ≤ y) (h4 : y ≤ h')
    (a1 : l * l' ≤ m) (a2 : l * h' ≤ m) (a3 : h * l' ≤ m) (a4 : h * h' ≤ m) : x * y ≤ m := by
  have := low_mul (x := -x) (y := y) (l := -h) (h := -l) (m := -m) (by linarith) (by linarith) h3 h4
    (by linarith) (by linarith) (by linarith) (by linarith)
  linarith

theorem exp_le_three {x : ℝ} {k : ℕ} (h : x ≤ k) : Real.exp x ≤ 3 ^ k := by
  have h1 : Real.exp x ≤ Real.exp 1 ^ k := by
    rw [← Real.exp_natCast_mul, mul_one]
    exact Real.exp_le_exp.2 h
  exact h1.trans (pow_le_pow_left₀ (Real.exp_pos _).le (by linarith [Real.exp_one_lt_d9]) _)

theorem exp_high {x : ℝ} {q : ℚ} {k : ℕ} (h : x ≤ q) (hk : q ≤ k) :
    Real.exp x ≤ ((if q ≤ 0 then 1 else 3 ^ k : ℚ) : ℝ) := by
  have hk : (q:ℝ) ≤ k := by exact_mod_cast hk
  split_ifs with c1
  · have c1 : (q:ℝ) ≤ 0 := by exact_mod_cast c1
    push_cast; exact Real.exp_le_one_iff.2 (h.trans c1)
  · push_cast; exact exp_le_three (h.trans hk)

theorem exp_low {x : ℝ} {q : ℚ} {k : ℕ} (h : q ≤ x) (hk : -q ≤ k) :
    ((if 0 ≤ q then 1 else 1 / 3 ^ k : ℚ) : ℝ) ≤ Real.exp x := by
  have hk : -(q:ℝ) ≤ k := by exact_mod_cast hk
  split_ifs with c1
  · have c1 : (0:ℝ) ≤ q := by exact_mod_cast c1
    push_cast; exact Real.one_le_exp (c1.trans h)
  · have := exp_le_three (x := -x) (k := k) (by linarith)
    rw [Real.exp_neg] at this
    push_cast
    rw [one_div]
    exact inv_le_of_inv_le₀ (Real.exp_pos _) this

theorem rootBelow_sq {q : ℚ} (h : 0 < rootBelow q) : rootBelow q * rootBelow q ≤ q := by
  unfold rootBelow at h ⊢
  dsimp only at h ⊢
  split_ifs at h ⊢ with hc
  · exact hc.2
  · exact absurd h (lt_irrefl _)

theorem inside (g : Given) (p : Program) : ∀ (at_ : ℕ → ℕ) (a : Limits), Fits g p at_ → limits p = some a →
    Inside (exact g p at_) (size g p at_) a := by
  induction p with
  | input name lo hi =>
    intro at_ a hf ha
    obtain rfl := Option.some.inj ha
    exact ⟨hf.1, hf.2, le_rfl, by push_cast; exact abs_le_ends hf.1 hf.2, fun _ => rfl⟩
  | const q =>
    intro at_ a hf ha
    obtain rfl := Option.some.inj ha
    exact ⟨le_rfl, le_rfl, le_rfl, by simp [size], fun _ => rfl⟩
  | round r p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    exact inside_stored ha (ih at_ b hf hb)
  | add r p q ihp ihq =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, c, hc, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ihp at_ b hf.1 hb
    obtain ⟨k1, k2, k3, k4, k5⟩ := ihq at_ c hf.2 hc
    refine inside_stored ha ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · push_cast; linarith
    · push_cast; linarith
    · exact (abs_add_le _ _).trans (by linarith)
    · push_cast; linarith
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨p1, p2⟩, p3⟩, p4⟩ := h
      have p3 : (0:ℝ) ≤ b.lo := by exact_mod_cast p3
      have p4 : (0:ℝ) ≤ c.lo := by exact_mod_cast p4
      rw [h5 p1, k5 p2, abs_of_nonneg (p3.trans h1), abs_of_nonneg (p4.trans k1), abs_of_nonneg (by linarith)]
  | sub r p q ihp ihq =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, c, hc, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ihp at_ b hf.1 hb
    obtain ⟨k1, k2, k3, k4, k5⟩ := ihq at_ c hf.2 hc
    refine inside_stored ha ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · push_cast; linarith
    · push_cast; linarith
    · exact (abs_sub _ _).trans (by linarith)
    · push_cast; linarith
    · simp
  | mul r p q ihp ihq =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, c, hc, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ihp at_ b hf.1 hb
    obtain ⟨k1, k2, k3, k4, k5⟩ := ihq at_ c hf.2 hc
    have s1 := (abs_nonneg _).trans h3
    have s2 := (abs_nonneg _).trans k3
    refine inside_stored ha ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · apply low_mul h1 h2 k1 k2 <;> simp [least4]
    · apply high_mul h1 h2 k1 k2 <;> simp [most4]
    · rw [abs_mul]; exact mul_le_mul h3 k3 (abs_nonneg _) s1
    · push_cast; exact mul_le_mul h4 k4 s2 (s1.trans h4)
    · intro h
      simp only [Bool.and_eq_true] at h
      rw [h5 h.1, k5 h.2, abs_mul]
  | div r p q ihp ihq =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, c, hc, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ihp at_ b hf.1 hb
    obtain ⟨k1, k2, k3, k4, k5⟩ := ihq at_ c hf.2 hc
    have s1 := (abs_nonneg _).trans h3
    by_cases c1 : c.lo ≤ 0
    · simp [c1] at ha
    by_cases c2 : 1 ≤ c.part
    · simp [c2] at ha
    rw [ite_eq_right c1, ite_eq_right c2] at ha
    replace ha : stored r _ = some a := ha
    have c1 : (0:ℝ) < c.lo := by exact_mod_cast not_le.1 c1
    have y0 := c1.trans_le k1
    have i1 : (c.hi:ℝ)⁻¹ ≤ (exact g q at_)⁻¹ := inv_anti₀ y0 k2
    have i2 : (exact g q at_)⁻¹ ≤ (c.lo:ℝ)⁻¹ := inv_anti₀ c1 k1
    refine inside_stored ha ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · rw [div_eq_mul_inv]
      apply low_mul h1 h2 i1 i2 <;> simp [least4, div_eq_mul_inv]
    · rw [div_eq_mul_inv]
      apply high_mul h1 h2 i1 i2 <;> simp [most4, div_eq_mul_inv]
    · rw [abs_div]; gcongr
    · push_cast; rw [abs_of_pos y0]; exact div_le_div₀ (s1.trans h4) h4 c1 k1
    · intro h
      rw [h5 h, abs_div]
  | square r p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih at_ b hf hb
    have s1 := (abs_nonneg _).trans h3
    refine inside_stored ha ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · split_ifs with c1 c2
      · have c1 : (0:ℝ) ≤ b.lo := by exact_mod_cast c1
        push_cast; gcongr
      · have c2 : (b.hi:ℝ) ≤ 0 := by exact_mod_cast c2
        push_cast; nlinarith
      · push_cast; positivity
    · push_cast
      rcases le_total 0 (exact g p at_) with hx | hx
      · exact le_max_of_le_right (by gcongr)
      · exact le_max_of_le_left (by nlinarith)
    · rw [abs_pow]; gcongr
    · push_cast; gcongr
    · intro h
      rw [h5 h, abs_pow]
  | exp r p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih at_ b hf hb
    by_cases c0 : 1 < b.off
    · simp [c0] at ha
    rw [ite_eq_right c0] at ha
    replace ha : stored r _ = some a := ha
    have top := exp_high h2 (Nat.le_ceil b.hi)
    refine inside_stored ha ⟨exp_low h1 (Nat.le_ceil _), top, ?_, top, fun _ => ?_⟩
    · exact (Real.abs_exp _).le
    · exact (Real.abs_exp _).symm
  | sqrt r p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih at_ b hf hb
    by_cases c0 : rootBelow b.lo ≤ 0 ∨ rootBelow b.hi ≤ 0 ∨ 1 < b.part
    · simp [c0] at ha
    rw [ite_eq_right c0] at ha
    replace ha : stored r _ = some a := ha
    push Not at c0
    obtain ⟨c1, c2, c3⟩ := c0
    have d1 : (rootBelow b.lo * rootBelow b.lo : ℝ) ≤ b.lo := by exact_mod_cast rootBelow_sq c1
    have d2 : (rootBelow b.hi * rootBelow b.hi : ℝ) ≤ b.hi := by exact_mod_cast rootBelow_sq c2
    have c1 : (0:ℝ) < rootBelow b.lo := by exact_mod_cast c1
    have c2 : (0:ℝ) < rootBelow b.hi := by exact_mod_cast c2
    have top : √(exact g p at_) ≤ ((b.hi / rootBelow b.hi : ℚ) : ℝ) := by
      push_cast
      rw [le_div_iff₀ c2]
      have e1 : √(exact g p at_) ≤ √(b.hi:ℝ) := Real.sqrt_le_sqrt h2
      have e2 : (rootBelow b.hi : ℝ) ≤ √(b.hi:ℝ) := Real.le_sqrt_of_sq_le (by rw [sq]; exact d2)
      calc _ ≤ √(b.hi:ℝ) * √(b.hi:ℝ) := mul_le_mul e1 e2 c2.le (Real.sqrt_nonneg _)
        _ = b.hi := Real.mul_self_sqrt (by nlinarith)
    refine inside_stored ha ⟨?_, top, ?_, top, ?_⟩ <;> simp only [exact, size]
    · exact Real.le_sqrt_of_sq_le (by rw [sq]; linarith)
    · rw [abs_of_nonneg (Real.sqrt_nonneg _)]
    · intro _; rw [abs_of_nonneg (Real.sqrt_nonneg _)]
  | abs p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih at_ b hf hb
    obtain rfl := Option.some.inj ha
    refine ⟨?_, ?_, ?_, h4, ?_⟩ <;> simp only [exact, size]
    · split_ifs with c1 c2
      · exact h1.trans (le_abs_self _)
      · push_cast; exact le_trans (by linarith) (neg_le_abs _)
      · push_cast; positivity
    · push_cast; exact abs_le_ends h1 h2
    · rwa [abs_abs]
    · intro h; rw [abs_abs]; exact h5 h
  | max p q ihp ihq =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, c, hc, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ihp at_ b hf.1 hb
    obtain ⟨k1, k2, k3, k4, k5⟩ := ihq at_ c hf.2 hc
    obtain rfl := Option.some.inj ha
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · push_cast; exact max_le_max h1 k1
    · push_cast; exact max_le_max h2 k2
    · exact abs_max_le_max_abs_abs.trans (max_le_max h3 k3)
    · push_cast; exact max_le_max h4 k4
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨⟨⟨p1, p2⟩, p3⟩, p4⟩ := h
      have p3 : (0:ℝ) ≤ b.lo := by exact_mod_cast p3
      have p4 : (0:ℝ) ≤ c.lo := by exact_mod_cast p4
      rw [h5 p1, k5 p2, abs_of_nonneg (p3.trans h1), abs_of_nonneg (p4.trans k1),
        abs_of_nonneg (le_max_of_le_left (p3.trans h1))]
  | sum r loop most deep p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨hn, hf⟩ := hf
    have hh := fun i hi => ih (Function.update at_ loop i) b (hf i hi) hb
    by_cases c0 : r.part < 0 ∨ r.tiny < 0 ∨ b.size < 0 ∨ b.rel < 0 ∨ b.abs < 0
    · simp [c0] at ha
    rw [ite_eq_right c0] at ha
    by_cases c1 : r.most < most * b.size * (1 + ((1 + b.rel) * up ((1 + r.part) ^ deep) - 1)) +
        most * (b.abs + r.tiny) * up ((1 + r.part) ^ deep)
    · rw [ite_eq_left c1] at ha; simp at ha
    rw [ite_eq_right c1] at ha
    push Not at c0
    have hs : (0:ℝ) ≤ b.size := by exact_mod_cast c0.2.2.1
    have hn : (g.count loop : ℝ) ≤ most := by exact_mod_cast hn
    obtain rfl := Option.some.inj ha
    refine inside_tidy ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · split_ifs with c2
      · have c2 : (0:ℝ) ≤ b.lo := by exact_mod_cast c2
        push_cast
        exact sum_nonneg fun i hi => c2.trans (hh i (mem_range.1 hi)).1
      · have c2 : (b.lo:ℝ) ≤ 0 := by exact_mod_cast (not_le.1 c2).le
        have := card_nsmul_le_sum (range (g.count loop)) _ (b.lo:ℝ) fun i hi => (hh i (mem_range.1 hi)).1
        rw [card_range, nsmul_eq_mul] at this
        push_cast; nlinarith
    · split_ifs with c2
      · have c2 : (b.hi:ℝ) ≤ 0 := by exact_mod_cast c2
        push_cast
        exact sum_nonpos fun i hi => (hh i (mem_range.1 hi)).2.1.trans c2
      · have c2 : (0:ℝ) ≤ b.hi := by exact_mod_cast (not_le.1 c2).le
        have := sum_le_card_nsmul (range (g.count loop)) _ (b.hi:ℝ) fun i hi => (hh i (mem_range.1 hi)).2.1
        rw [card_range, nsmul_eq_mul] at this
        push_cast; nlinarith
    · exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => (hh i (mem_range.1 hi)).2.2.1)
    · have := sum_le_card_nsmul (range (g.count loop)) _ (b.size:ℝ) fun i hi => (hh i (mem_range.1 hi)).2.2.2.1
      rw [card_range, nsmul_eq_mul] at this
      push_cast; nlinarith
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have c2 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.2
      have pos := fun i hi => c2.trans (hh i (mem_range.1 hi)).1
      rw [abs_of_nonneg (sum_nonneg pos)]
      exact sum_congr rfl fun i hi => by
        rw [(hh i (mem_range.1 hi)).2.2.2.2 h.1, abs_of_nonneg (pos i hi)]
  | top loop p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨hn, hf⟩ := hf
    have hh := fun i : Fin (g.count loop) => ih (Function.update at_ loop i) b (hf i i.2) hb
    obtain rfl := Option.some.inj ha
    have : Nonempty (Fin (g.count loop)) := ⟨⟨0, hn⟩⟩
    have bd := fun f : Fin (g.count loop) → ℝ => (Set.finite_range f).bddAbove
    let z : Fin (g.count loop) := ⟨0, hn⟩
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [exact, size]
    · exact (hh z).1.trans (le_ciSup (bd fun i => exact g p (Function.update at_ loop i)) z)
    · exact ciSup_le fun i => (hh i).2.1
    · rw [abs_le]
      constructor
      · have e1 := le_ciSup (bd fun i => exact g p (Function.update at_ loop i)) z
        have e2 := le_ciSup (bd fun i => size g p (Function.update at_ loop i)) z
        have e3 := (abs_le.1 (hh z).2.2.1).1
        linarith
      · exact ciSup_le fun i => ((le_abs_self _).trans (hh i).2.2.1).trans
          (le_ciSup (bd fun i => size g p (Function.update at_ loop i)) i)
    · exact ciSup_le fun i => (hh i).2.2.2.1
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have c2 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.2
      rw [abs_of_nonneg ((c2.trans (hh z).1).trans (le_ciSup (bd fun i => exact g p (Function.update at_ loop i)) z))]
      exact iSup_congr fun i => by
        rw [(hh i).2.2.2.2 h.1, abs_of_nonneg (c2.trans (hh i).1)]
  | known lo hi most p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨hf, f1, f2, f3⟩ := hf
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih at_ b hf hb
    obtain rfl := Option.some.inj ha
    refine inside_tidy ⟨?_, ?_, h3, ?_, h5⟩ <;> simp only [exact, size]
    · push_cast; exact max_le f1 h1
    · push_cast; exact le_min f2 h2
    · push_cast; exact le_min f3 h4
  | afresh p ih =>
    intro at_ a hf ha
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at ha
    obtain ⟨b, hb, ha⟩ := ha
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih at_ b hf hb
    obtain rfl := Option.some.inj ha
    split_ifs with c
    · exact ⟨h1, h2, le_rfl, h3.trans h4, fun _ => rfl⟩
    · exact inside_tidy ⟨h1, h2, le_rfl, by push_cast; exact abs_le_ends h1 h2, fun _ => rfl⟩

/-- an average is no further from 0 than its values -/
theorem average_le {n : ℕ} {w v : ℕ → ℝ} {B : ℝ} (hB : 0 ≤ B) (hw : ∀ i ∈ range n, 0 ≤ w i)
    (hv : ∀ i ∈ range n, |v i| ≤ B) : |(∑ i ∈ range n, w i * v i) / ∑ i ∈ range n, w i| ≤ B := by
  have h0 := sum_nonneg hw
  rw [abs_div, abs_of_nonneg h0]
  refine div_le_of_le_mul₀ h0 hB ((abs_sum_le_sum_abs _ _).trans ?_)
  rw [mul_sum]
  exact sum_le_sum fun i hi => by
    rw [abs_mul, abs_of_nonneg (hw i hi), mul_comm]
    exact mul_le_mul_of_nonneg_right (hv i hi) (hw i hi)

theorem proof : Claim := by
  intro g loop at_ w v s a b hn n step hfw hlw ha hfv hlv
  have hW := fun i hi => inside g w (step i) a (hfw i hi) hlw
  have hV := fun i hi => inside g v (step i) b (hfv i hi) hlv
  have ha : (0:ℝ) ≤ a.lo := by exact_mod_cast ha
  have up (i j : ℕ) : Function.update (step i) loop j = step j := Function.update_idem ..
  simp only [up]
  have w0 : ∀ i ∈ range n, 0 ≤ exact g w (step i) := fun i hi => ha.trans (hW i (mem_range.1 hi)).1
  have W0 := sum_nonneg w0
  have v0 : ∀ i ∈ range n, |exact g v (step i)| ≤ b.size := fun i hi =>
    (hV i (mem_range.1 hi)).2.2.1.trans (hV i (mem_range.1 hi)).2.2.2.1
  have B0 : (0:ℝ) ≤ b.size := (abs_nonneg _).trans (v0 0 (mem_range.2 hn))
  have one : ∀ i < n, exact g w (step i) / ∑ j ∈ range n, exact g w (step j) ≤ 1 := fun i hi =>
    div_le_one_of_le₀ (single_le_sum w0 (mem_range.2 hi)) W0
  have avg := average_le B0 w0 v0
  have bd := (Set.finite_range fun j : Fin n => exact g s (step j)).bddAbove
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  refine ⟨?_, ?_, ?_, ?_, avg, ?_, ?_⟩
  · exact (hW 0 hn).1.trans (single_le_sum w0 (mem_range.2 hn))
  · intro i hi
    exact sub_nonpos.2 (le_ciSup bd ⟨i, hi⟩)
  · obtain ⟨k, hk⟩ := exists_eq_ciSup_of_finite (f := fun j : Fin n => exact g s (step j))
    have := single_le_sum (f := fun i => Real.exp (exact g s (step i) - ⨆ j : Fin n, exact g s (step j)))
      (fun i _ => (Real.exp_pos _).le) (mem_range.2 k.2)
    refine le_trans ?_ this
    simp [hk]
  · exact fun i hi => ⟨div_nonneg (w0 i (mem_range.2 hi)) W0, one i hi⟩
  · simpa only [div_mul_eq_mul_div, ← sum_div] using avg
  · intro hp
    have e : ∀ i ∈ range n, size g w (step i) = exact g w (step i) := fun i hi => by
      rw [(hW i (mem_range.1 hi)).2.2.2.2 hp, abs_of_nonneg (w0 i hi)]
    have s0 : ∀ i ∈ range n, |size g v (step i)| ≤ b.size := fun i hi => by
      have := hV i (mem_range.1 hi)
      rw [abs_of_nonneg ((abs_nonneg _).trans this.2.2.1)]
      exact this.2.2.2.1
    have avg2 := (le_abs_self _).trans (average_le B0 w0 s0)
    rw [abs_of_nonneg W0]
    refine ⟨fun i hi => by rw [e i (mem_range.2 hi)]; exact one i hi, ?_, ?_⟩
    · rw [sum_congr rfl fun i hi => by rw [e i hi]]
      exact avg2
    · rw [sum_congr rfl fun i hi => by rw [e i hi, div_mul_eq_mul_div], ← sum_div]
      exact avg2
