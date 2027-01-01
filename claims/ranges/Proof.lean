import Claim
import Model.Tools
import Mathlib.Analysis.Complex.ExponentialBounds

open ComputeProofs Rounding

structure Good (a : Limits) (x s : ℝ) : Prop where
  lo : (a.lo : ℝ) ≤ x
  hi : x ≤ (a.hi : ℝ)
  abs : |x| ≤ s
  size : s ≤ (a.size : ℝ)
  plain : a.plain = true → s = |x|

theorem good_tidy {a : Limits} {x s : ℝ} (h : Good a x s) : Good (tidy a) x s := by
  have key : s ≤ (((if a.plain then min a.size (max |a.lo| |a.hi|) else a.size : ℚ)) : ℝ) := by
    split_ifs with hp
    · push_cast
      refine le_min h.size ?_
      rw [h.plain hp]
      exact abs_le_max_abs_abs h.lo h.hi
    · exact h.size
  unfold tidy
  dsimp only
  split_ifs at key ⊢ <;> exact ⟨h.lo, h.hi, h.abs, key, h.plain⟩

theorem good_stored {r : Rule} {a b : Limits} {x s : ℝ} (e : stored r a = some b) (h : Good a x s) :
    Good b x s := by
  unfold stored at e
  split_ifs at e
  cases e
  exact good_tidy ⟨h.lo, h.hi, h.abs, h.size, h.plain⟩

theorem corner {al x ah y : ℝ} (h1 : al ≤ x) (h2 : x ≤ ah) :
    (al * y ≤ x * y ∨ ah * y ≤ x * y) ∧ (x * y ≤ al * y ∨ x * y ≤ ah * y) := by
  rcases le_total 0 y with hy | hy
  · exact ⟨.inl (mul_le_mul_of_nonneg_right h1 hy), .inr (mul_le_mul_of_nonneg_right h2 hy)⟩
  · exact ⟨.inr (mul_le_mul_of_nonpos_right h2 hy), .inl (mul_le_mul_of_nonpos_right h1 hy)⟩

theorem corners {al x ah bl y bh : ℝ} (h1 : al ≤ x) (h2 : x ≤ ah) (h3 : bl ≤ y) (h4 : y ≤ bh) :
    min (min (al * bl) (al * bh)) (min (ah * bl) (ah * bh)) ≤ x * y ∧
    x * y ≤ max (max (al * bl) (al * bh)) (max (ah * bl) (ah * bh)) := by
  have a := corner (y := y) h1 h2
  have b := corner (y := al) h3 h4
  have c := corner (y := ah) h3 h4
  simp only [mul_comm _ al, mul_comm _ ah] at a b c
  simp only [min_le_iff, le_max_iff]
  constructor
  · rcases a.1 with h | h
    · rcases b.1 with k | k
      · exact .inl (.inl (k.trans h))
      · exact .inl (.inr (k.trans h))
    · rcases c.1 with k | k
      · exact .inr (.inl (k.trans h))
      · exact .inr (.inr (k.trans h))
  · rcases a.2 with h | h
    · rcases b.2 with k | k
      · exact .inl (.inl (h.trans k))
      · exact .inl (.inr (h.trans k))
    · rcases c.2 with k | k
      · exact .inr (.inl (h.trans k))
      · exact .inr (.inr (h.trans k))

theorem root_ok {q : ℚ} (h : 0 < rootBelow q) : rootBelow q * rootBelow q ≤ q := by
  unfold rootBelow at h ⊢
  dsimp only at h ⊢
  split_ifs at h ⊢ with k
  · exact k.2
  · exact absurd h (lt_irrefl _)

theorem exp_le_three {x : ℝ} {n : ℕ} (h : x ≤ n) : Real.exp x ≤ 3 ^ n := by
  calc Real.exp x ≤ Real.exp n := Real.exp_le_exp.2 h
    _ = Real.exp 1 ^ n := by rw [← Real.exp_natCast_mul, mul_one]
    _ ≤ 3 ^ n := pow_le_pow_left₀ (Real.exp_pos 1).le (by linarith [Real.exp_one_lt_three]) n

set_option maxHeartbeats 1000000 in
theorem good_all (g : Given) (p : Program) : ∀ (at_ : ℕ → ℕ) (a : Limits), Fits g p at_ →
    limits p = some a → Good a (Rounding.exact g p at_) (Rounding.size g p at_) := by
  induction p with
  | input n lo hi =>
    intro at_ a f e
    simp only [limits, Option.some.injEq] at e
    subst e
    refine ⟨f.1, f.2, le_rfl, ?_, fun _ => rfl⟩
    push_cast
    exact abs_le_max_abs_abs f.1 f.2
  | const q =>
    intro at_ a f e
    simp only [limits, Option.some.injEq] at e
    subst e
    exact ⟨le_rfl, le_rfl, le_rfl, by push_cast; exact le_rfl, fun _ => rfl⟩
  | round r p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, e⟩ := e
    exact good_stored e (ih at_ b f hb)
  | add r p q ihp ihq =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, c, hc, e⟩ := e
    have B := ihp at_ b f.1 hb
    have C := ihq at_ c f.2 hc
    refine good_stored e ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · push_cast; exact add_le_add B.lo C.lo
    · push_cast; exact add_le_add B.hi C.hi
    · exact (abs_add_le _ _).trans (add_le_add B.abs C.abs)
    · push_cast; exact add_le_add B.size C.size
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have h1 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.1.2
      have h2 : (0:ℝ) ≤ c.lo := by exact_mod_cast h.2
      rw [B.plain h.1.1.1, C.plain h.1.1.2, abs_of_nonneg (h1.trans B.lo), abs_of_nonneg (h2.trans C.lo),
        abs_of_nonneg (add_nonneg (h1.trans B.lo) (h2.trans C.lo))]
  | sub r p q ihp ihq =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, c, hc, e⟩ := e
    have B := ihp at_ b f.1 hb
    have C := ihq at_ c f.2 hc
    refine good_stored e ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · push_cast; exact sub_le_sub B.lo C.hi
    · push_cast; exact sub_le_sub B.hi C.lo
    · exact (abs_sub _ _).trans (add_le_add B.abs C.abs)
    · push_cast; exact add_le_add B.size C.size
    · intro h; cases h
  | mul r p q ihp ihq =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, c, hc, e⟩ := e
    have B := ihp at_ b f.1 hb
    have C := ihq at_ c f.2 hc
    have K := corners B.lo B.hi C.lo C.hi
    have B0 := (abs_nonneg _).trans B.abs
    have C0 := (abs_nonneg _).trans C.abs
    refine good_stored e ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · unfold least4; push_cast; exact K.1
    · unfold most4; push_cast; exact K.2
    · rw [abs_mul]; exact mul_le_mul B.abs C.abs (abs_nonneg _) B0
    · push_cast; exact mul_le_mul B.size C.size C0 (B0.trans B.size)
    · intro h
      simp only [Bool.and_eq_true] at h
      rw [B.plain h.1, C.plain h.2, abs_mul]
  | div r p q ihp ihq =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, c, hc, e⟩ := e
    have B := ihp at_ b f.1 hb
    have C := ihq at_ c f.2 hc
    by_cases h1 : c.lo ≤ 0
    · simp [h1] at e
    by_cases h2 : 1 ≤ c.part
    · simp [h1, h2] at e
    simp only [ite_eq_right h1, ite_eq_right h2] at e
    have l0 : (0:ℝ) < c.lo := by exact_mod_cast not_le.1 h1
    have y0 := l0.trans_le C.lo
    have B0 := (abs_nonneg _).trans B.abs
    have K := corners B.lo B.hi (inv_anti₀ y0 C.hi) (inv_anti₀ l0 C.lo)
    simp only [← div_eq_mul_inv] at K
    refine good_stored e ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · unfold least4; push_cast
      rw [min_comm ((b.lo:ℝ) / _), min_comm ((b.hi:ℝ) / _)]; exact K.1
    · unfold most4; push_cast
      rw [max_comm ((b.lo:ℝ) / _), max_comm ((b.hi:ℝ) / _)]; exact K.2
    · rw [abs_div]; exact div_le_div_of_nonneg_right B.abs (abs_nonneg _)
    · push_cast; rw [abs_of_pos y0]
      exact div_le_div₀ (B0.trans B.size) B.size l0 C.lo
    · intro h
      rw [B.plain h, abs_div]
  | square r p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, e⟩ := e
    have B := ih at_ b f hb
    have B0 := (abs_nonneg _).trans B.abs
    have hl := B.lo
    have hh := B.hi
    refine good_stored e ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · split_ifs with h1 h2
      · have : (0:ℝ) ≤ b.lo := by exact_mod_cast h1
        push_cast; exact pow_le_pow_left₀ this hl 2
      · have : (b.hi:ℝ) ≤ 0 := by exact_mod_cast h2
        push_cast; nlinarith
      · push_cast; exact sq_nonneg _
    · push_cast
      have := abs_le_max_abs_abs hl hh
      rcases le_max_iff.1 this with k | k
      · exact le_max_of_le_left (sq_le_sq.2 k)
      · exact le_max_of_le_right (sq_le_sq.2 k)
    · rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) B.abs 2
    · push_cast; exact pow_le_pow_left₀ B0 B.size 2
    · intro h
      rw [B.plain h, abs_pow]
  | exp r p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, e⟩ := e
    have B := ih at_ b f hb
    have hl := B.lo
    have hh := B.hi
    by_cases h0 : 1 < b.off
    · simp [h0] at e
    simp only [ite_eq_right h0] at e
    have top : Real.exp (Rounding.exact g p at_) ≤ (((if b.hi ≤ 0 then 1 else 3 ^ ⌈b.hi⌉₊ : ℚ)) : ℝ) := by
      split_ifs with h
      · have : (b.hi:ℝ) ≤ 0 := by exact_mod_cast h
        push_cast; exact Real.exp_le_one_iff.2 (hh.trans this)
      · push_cast
        exact exp_le_three (hh.trans (by exact_mod_cast Nat.le_ceil b.hi))
    refine good_stored e ⟨?_, top, ?_, top, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · split_ifs with h
      · have : (0:ℝ) ≤ b.lo := by exact_mod_cast h
        push_cast; exact Real.one_le_exp (this.trans hl)
      · push_cast
        have k : -(Rounding.exact g p at_) ≤ (⌈-b.lo⌉₊ : ℝ) :=
          (neg_le_neg hl).trans (by exact_mod_cast Nat.le_ceil (-b.lo))
        have := exp_le_three k
        rw [Real.exp_neg] at this
        rw [one_div]
        exact inv_le_of_inv_le₀ (Real.exp_pos _) this
    · exact (abs_of_pos (Real.exp_pos _)).le
    · intro _; exact (abs_of_pos (Real.exp_pos _)).symm
  | sqrt r p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, e⟩ := e
    have B := ih at_ b f hb
    have hl := B.lo
    have hh := B.hi
    by_cases h0 : rootBelow b.lo ≤ 0 ∨ rootBelow b.hi ≤ 0 ∨ 1 < b.part
    · simp only [ite_eq_left h0, Option.bind_none, reduceCtorEq] at e
    simp only [ite_eq_right h0] at e
    simp only [not_or, not_le] at h0
    have r1 := root_ok h0.1
    have r2 := root_ok h0.2.1
    have p1 := h0.1
    have p2 := h0.2.1
    generalize rootBelow b.lo = u at *
    generalize rootBelow b.hi = w at *
    have p1' : (0:ℝ) < u := by exact_mod_cast p1
    have p2' : (0:ℝ) < w := by exact_mod_cast p2
    have r1' : (u:ℝ) * u ≤ b.lo := by exact_mod_cast r1
    have r2' : (w:ℝ) * w ≤ b.hi := by exact_mod_cast r2
    have top : √(Rounding.exact g p at_) ≤ ((b.hi / w : ℚ) : ℝ) := by
      push_cast
      refine Real.sqrt_le_iff.2 ⟨by nlinarith [div_nonneg ((mul_pos p2' p2').le.trans r2') p2'.le], ?_⟩
      rw [div_pow, le_div_iff₀ (by positivity)]
      nlinarith [mul_pos p2' p2']
    refine good_stored e ⟨?_, top, ?_, top, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · exact Real.le_sqrt_of_sq_le (by nlinarith)
    · exact (abs_of_nonneg (Real.sqrt_nonneg _)).le
    · intro _; exact (abs_of_nonneg (Real.sqrt_nonneg _)).symm
  | abs p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at e
    obtain ⟨b, hb, e⟩ := e
    have B := ih at_ b f hb
    have hl := B.lo
    have hh := B.hi
    subst e
    refine ⟨?_, ?_, ?_, B.size, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · split_ifs with h1 h2
      · exact hl.trans (le_abs_self _)
      · push_cast; exact (neg_le_neg hh).trans (neg_le_abs _)
      · push_cast; exact abs_nonneg _
    · push_cast; exact abs_le_max_abs_abs hl hh
    · rw [abs_abs]; exact B.abs
    · intro h; rw [abs_abs]; exact B.plain h
  | max p q ihp ihq =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at e
    obtain ⟨b, hb, c, hc, e⟩ := e
    have B := ihp at_ b f.1 hb
    have C := ihq at_ c f.2 hc
    subst e
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · push_cast; exact max_le_max B.lo C.lo
    · push_cast; exact max_le_max B.hi C.hi
    · exact abs_max_le_max_abs_abs.trans (max_le_max B.abs C.abs)
    · push_cast; exact max_le_max B.size C.size
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have h1 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.1.2
      have h2 : (0:ℝ) ≤ c.lo := by exact_mod_cast h.2
      rw [B.plain h.1.1.1, C.plain h.1.1.2, abs_of_nonneg (h1.trans B.lo), abs_of_nonneg (h2.trans C.lo),
        abs_of_nonneg (le_max_of_le_left (h1.trans B.lo))]
  | sum r loop most deep p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff] at e
    obtain ⟨b, hb, e⟩ := e
    have B := fun i (hi : i ∈ Finset.range (g.count loop)) =>
      ih (Function.update at_ loop i) b (f.2 i (Finset.mem_range.1 hi)) hb
    by_cases h0 : r.part < 0 ∨ r.tiny < 0 ∨ b.size < 0 ∨ b.rel < 0 ∨ b.abs < 0
    · simp only [ite_eq_left h0, Option.bind_none, reduceCtorEq] at e
    simp only [ite_eq_right h0] at e
    by_cases h1 : r.most < most * b.size * (1 + ((1 + b.rel) * up ((1 + r.part) ^ deep) - 1)) +
        most * (b.abs + r.tiny) * up ((1 + r.part) ^ deep)
    · simp only [ite_eq_left h1, Option.bind_none, reduceCtorEq] at e
    simp only [ite_eq_right h1, Option.some.injEq] at e
    simp only [not_or, not_lt] at h0
    have s0 : (0:ℝ) ≤ b.size := by exact_mod_cast h0.2.2.1
    have n0 : (g.count loop : ℝ) ≤ most := by exact_mod_cast f.1
    subst e
    refine good_tidy ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · split_ifs with h
      · have : (0:ℝ) ≤ b.lo := by exact_mod_cast h
        push_cast; exact Finset.sum_nonneg fun i hi => this.trans (B i hi).lo
      · have : (b.lo:ℝ) ≤ 0 := by exact_mod_cast (not_le.1 h).le
        have k := Finset.card_nsmul_le_sum _ _ _ fun i hi => (B i hi).lo
        rw [Finset.card_range, nsmul_eq_mul] at k
        push_cast; exact (mul_le_mul_of_nonpos_right n0 this).trans k
    · split_ifs with h
      · have : (b.hi:ℝ) ≤ 0 := by exact_mod_cast h
        push_cast; exact Finset.sum_nonpos fun i hi => (B i hi).hi.trans this
      · have : (0:ℝ) ≤ b.hi := by exact_mod_cast (not_le.1 h).le
        have k := Finset.sum_le_card_nsmul _ _ _ fun i hi => (B i hi).hi
        rw [Finset.card_range, nsmul_eq_mul] at k
        push_cast; exact k.trans (mul_le_mul_of_nonneg_right n0 this)
    · exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => (B i hi).abs)
    · have k := Finset.sum_le_card_nsmul _ _ _ fun i hi => (B i hi).size
      rw [Finset.card_range, nsmul_eq_mul] at k
      push_cast; exact k.trans (mul_le_mul_of_nonneg_right n0 s0)
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have h1 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.2
      rw [abs_of_nonneg (Finset.sum_nonneg fun i hi => h1.trans (B i hi).lo)]
      refine Finset.sum_congr rfl fun i hi => ?_
      rw [(B i hi).plain h.1, abs_of_nonneg (h1.trans (B i hi).lo)]
  | top loop p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at e
    obtain ⟨b, hb, e⟩ := e
    have B := fun i : Fin (g.count loop) => ih (Function.update at_ loop i) b (f.2 i i.2) hb
    have : Nonempty (Fin (g.count loop)) := ⟨⟨0, f.1⟩⟩
    have bd : ∀ F : Fin (g.count loop) → ℝ, BddAbove (Set.range F) := fun F => (Set.finite_range F).bddAbove
    let z : Fin (g.count loop) := ⟨0, f.1⟩
    subst e
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Rounding.exact, Rounding.size]
    · exact (B z).lo.trans (le_ciSup (bd fun i => Rounding.exact g p (Function.update at_ loop i)) z)
    · exact ciSup_le fun i => (B i).hi
    · refine abs_le.2 ⟨?_, ciSup_mono (bd _) fun i => (le_abs_self _).trans (B i).abs⟩
      have k1 := le_ciSup (bd fun i => Rounding.exact g p (Function.update at_ loop i)) z
      have k2 := le_ciSup (bd fun i => Rounding.size g p (Function.update at_ loop i)) z
      have k3 := (abs_le.1 (B z).abs).1
      linarith
    · exact ciSup_le fun i => (B i).size
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      have h1 : (0:ℝ) ≤ b.lo := by exact_mod_cast h.2
      rw [abs_of_nonneg ((h1.trans (B z).lo).trans
        (le_ciSup (bd fun i => Rounding.exact g p (Function.update at_ loop i)) z))]
      refine iSup_congr fun i => ?_
      rw [(B i).plain h.1, abs_of_nonneg (h1.trans (B i).lo)]
  | known lo hi most p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at e
    obtain ⟨b, hb, e⟩ := e
    obtain ⟨f, f1, f2, f3⟩ := f
    have B := ih at_ b f hb
    subst e
    refine good_tidy ⟨?_, ?_, B.abs, ?_, B.plain⟩ <;> simp only [Rounding.exact, Rounding.size]
    · push_cast; exact max_le f1 B.lo
    · push_cast; exact le_min f2 B.hi
    · push_cast; exact le_min f3 B.size
  | afresh p ih =>
    intro at_ a f e
    simp only [limits, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at e
    obtain ⟨b, hb, e⟩ := e
    have B := ih at_ b f hb
    subst e
    split_ifs with h
    · exact ⟨B.lo, B.hi, le_rfl, B.abs.trans B.size, fun _ => rfl⟩
    · refine good_tidy ⟨B.lo, B.hi, le_rfl, ?_, fun _ => rfl⟩
      push_cast; exact abs_le_max_abs_abs B.lo B.hi

theorem proof : Claim := by
  intro g p at_ f s
  obtain ⟨a, e⟩ := Option.isSome_iff_exists.1 s
  have G := good_all g p at_ a f e
  simp only [lowOf, highOf, Rounding.sizeOf, e]
  exact ⟨G.lo, G.hi, G.abs, G.size⟩
