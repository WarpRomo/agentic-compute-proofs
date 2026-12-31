import Claim
import Model.Tools

open ComputeProofs Blocks

theorem mul_one_side (p q x y : ℤ) (h1 : p ≤ x) (h2 : x ≤ q) :
    min (p * y) (q * y) ≤ x * y ∧ x * y ≤ max (p * y) (q * y) := by
  rcases le_total 0 y with h | h
  · exact ⟨le_trans (min_le_left _ _) (mul_le_mul_of_nonneg_right h1 h),
      le_trans (mul_le_mul_of_nonneg_right h2 h) (le_max_right _ _)⟩
  · exact ⟨le_trans (min_le_right _ _) (mul_le_mul_of_nonpos_right h2 h),
      le_trans (mul_le_mul_of_nonpos_right h1 h) (le_max_left _ _)⟩

theorem limits_ok (s : Spot) (p : Place) (h : p.fine s) :
    p.limits.1 ≤ p.value s ∧ p.value s ≤ p.limits.2 := by
  induction p with
  | num z => simp [Place.limits, Place.value]
  | loop i n =>
    simp only [Place.fine] at h
    simp only [Place.limits, Place.value]
    omega
  | unknown n l u => exact h
  | add a b iha ihb =>
    have h1 := iha h.1
    have h2 := ihb h.2
    simp only [Place.limits, Place.value]
    omega
  | mul a b iha ihb =>
    obtain ⟨h1, h2⟩ := iha h.1
    obtain ⟨h3, h4⟩ := ihb h.2
    simp only [Place.limits, Place.value]
    have k := mul_one_side _ _ _ (b.value s) h1 h2
    have k1 := mul_one_side _ _ _ a.limits.1 h3 h4
    have k2 := mul_one_side _ _ _ a.limits.2 h3 h4
    simp only [mul_comm _ a.limits.1, mul_comm _ a.limits.2] at k1 k2
    exact ⟨le_trans (min_le_min k1.1 k2.1) k.1, le_trans k.2 (max_le_max k1.2 k2.2)⟩
  | div a n ih =>
    have h1 := ih h.1
    have hn : (0 : ℤ) < n := by exact_mod_cast h.2
    exact ⟨Int.ediv_le_ediv hn h1.1, Int.ediv_le_ediv hn h1.2⟩
  | mod a n ih =>
    have hn : (0 : ℤ) < n := by exact_mod_cast h.2
    have h1 := Int.emod_nonneg (a.value s) hn.ne'
    have h2 := Int.emod_lt_of_pos (a.value s) hn
    simp only [Place.limits, Place.value]
    omega

theorem times_ok (s : Spot) (z : ℤ) (p : Place) (h : p.fine s) :
    (p.times z).fine s ∧ (p.times z).value s = p.value s * z := by
  fun_induction Place.times z p with
  | case1 a => simp [Place.fine, Place.value]
  | case2 a b iha ihb =>
    have h1 := iha h.1
    have h2 := ihb h.2
    exact ⟨⟨h1.1, h2.1⟩, by simp only [Place.value, h1.2, h2.2]; ring⟩
  | case3 a y => exact ⟨⟨h.1, trivial⟩, by simp only [Place.value]; ring⟩
  | case4 p => exact ⟨⟨h, trivial⟩, rfl⟩

theorem spread_ok (s : Spot) (p : Place) (h : p.fine s) :
    p.spread.fine s ∧ p.spread.value s = p.value s := by
  induction p with
  | num z => exact ⟨h, rfl⟩
  | loop i n => exact ⟨h, rfl⟩
  | unknown n l u => exact ⟨h, rfl⟩
  | add a b iha ihb =>
    have h1 := iha h.1
    have h2 := ihb h.2
    exact ⟨⟨h1.1, h2.1⟩, by simp only [Place.spread, Place.value, h1.2, h2.2]⟩
  | mul a b iha ihb =>
    obtain ⟨h1, h2⟩ := iha h.1
    obtain ⟨h3, h4⟩ := ihb h.2
    simp only [Place.spread, Place.value, ← h2, ← h4]
    split
    · next z e =>
      have := times_ok s z _ h1
      rw [e]
      exact this
    · next z e _ =>
      have := times_ok s z _ h3
      rw [e]
      exact ⟨this.1, by rw [this.2]; simp only [Place.value]; ring⟩
    · exact ⟨⟨h1, h3⟩, rfl⟩
  | div a n ih =>
    have h1 := ih h.1
    exact ⟨⟨h1.1, h.2⟩, by simp only [Place.spread, Place.value, h1.2]⟩
  | mod a n ih =>
    have h1 := ih h.1
    exact ⟨⟨h1.1, h.2⟩, by simp only [Place.spread, Place.value, h1.2]⟩

theorem parts_ok (s : Spot) (p : Place) (h : p.fine s) :
    (∀ x ∈ p.parts, x.fine s) ∧ (p.parts.map (Place.value s)).sum = p.value s := by
  induction p with
  | add a b iha ihb =>
    have h1 := iha h.1
    have h2 := ihb h.2
    refine ⟨fun x hx => ?_, by simp [Place.parts, Place.value, h1.2, h2.2]⟩
    rcases List.mem_append.1 hx with hx | hx
    · exact h1.1 x hx
    · exact h2.1 x hx
  | _ => simpa [Place.parts] using h

/-- A place that uses no loop of the block has the same value inside and outside. -/
theorem same_value (block : List ℕ) (outside inside : Spot)
    (hl : ∀ i, i ∉ block → inside.loop i = outside.loop i) (hu : inside.unknown = outside.unknown)
    (p : Place) (h : ∀ i ∈ p.loops, i ∉ block) : p.value inside = p.value outside := by
  induction p with
  | num z => rfl
  | loop i n => exact hl i (h i (by simp [Place.loops]))
  | unknown n l u => simp only [Place.value, hu]
  | add a b iha ihb | mul a b iha ihb =>
    simp only [Place.value]
    rw [iha fun i hi => h i (List.mem_append_left _ hi),
      ihb fun i hi => h i (List.mem_append_right _ hi)]
  | div a n ih | mod a n ih =>
    simp only [Place.value]
    rw [ih h]

theorem edge_ok (block : List ℕ) (outside inside : Spot)
    (hl : ∀ i, i ∉ block → inside.loop i = outside.loop i) (hu : inside.unknown = outside.unknown)
    (largest : Bool) (p e : Place) (h : p.fine inside) (he : edge block largest p = some e) :
    if largest then p.value inside ≤ e.value outside else e.value outside ≤ p.value inside := by
  obtain ⟨h1, h2⟩ := spread_ok inside p h
  obtain ⟨h3, h4⟩ := parts_ok inside _ h1
  rw [← h2, ← h4]
  simp only [edge] at he
  split at he
  · cases he
  · cases he
    clear h4
    generalize p.spread.parts = l at h3
    induction l with
    | nil => cases largest <;> simp [Place.value]
    | cons x l ih =>
      have ih := ih fun y hy => h3 y (List.mem_cons_of_mem _ hy)
      have hx := limits_ok inside x (h3 x List.mem_cons_self)
      simp only [List.map_cons, List.sum_cons, List.foldr_cons, Place.value]
      by_cases c : x.loops.any block.contains = true
      · rw [ite_eq_left c]
        cases largest <;> simp [Place.value] at ih ⊢ <;> omega
      · rw [ite_eq_right c]
        have := same_value block outside inside hl hu x (by simpa using c)
        cases largest <;> simp at ih ⊢ <;> omega

theorem possible_ok (memory : String → ℤ → Bool) (block : List ℕ) (outside inside : Spot)
    (hl : ∀ i, i ∉ block → inside.loop i = outside.loop i) (hu : inside.unknown = outside.unknown)
    (m : Mask) (want : Bool) (hf : m.fine inside) (h : m.holds memory inside = want) :
    (possible block want m).holds memory outside = true := by
  induction m generalizing want with
  | always b => subst h; simp [possible, Mask.holds]
  | not a ih =>
    exact ih (!want) hf (by simp only [Mask.holds] at h; simp [← h])
  | and a b iha ihb | or a b iha ihb =>
    have ha := iha want hf.1
    have hb := ihb want hf.2
    simp only [Mask.holds] at h
    cases want <;> cases h1 : a.holds memory inside <;> cases h2 : b.holds memory inside <;>
      simp_all [possible, Mask.holds]
  | choose c a b ihc iha ihb =>
    have hc := ihc _ hf.1 rfl
    have ha := iha want hf.2.1
    have hb := ihb want hf.2.2
    simp only [Mask.holds] at h
    cases want <;> cases h1 : c.holds memory inside <;> simp_all [possible, Mask.holds]
  | memory name p =>
    simp only [possible]
    split
    · next e =>
      have := same_value block outside inside hl hu p (by simp [e])
      simp only [Mask.holds, this] at h
      cases want <;> simp [Mask.holds, h]
    · rfl
  | less a b =>
    simp only [possible]
    split
    · next c =>
      have c' : ∀ i ∈ a.loops ++ b.loops, i ∉ block := by simpa only [List.any_eq_true, List.contains_iff_mem, Bool.not_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true, List.any_eq_false] using c
      have h1 := same_value block outside inside hl hu a
        fun i hi => c' i (List.mem_append_left _ hi)
      have h2 := same_value block outside inside hl hu b
        fun i hi => c' i (List.mem_append_right _ hi)
      simp only [Mask.holds, h1, h2] at h
      cases want <;> simpa [Mask.holds] using h
    · split
      · next low high e1 e2 =>
        cases want
        · have k1 := edge_ok block outside inside hl hu _ _ _ hf.2 e1
          have k2 := edge_ok block outside inside hl hu _ (.add a (.num 1)) _ ⟨hf.1, trivial⟩ e2
          simp [Mask.holds, Place.value] at k1 k2 h ⊢
          omega
        · have k1 := edge_ok block outside inside hl hu _ _ _ hf.1 e1
          have k2 := edge_ok block outside inside hl hu _ _ _ hf.2 e2
          simp [Mask.holds] at k1 k2 h ⊢
          omega
      · rfl

theorem proof : Claim := by
  intro memory block want m outside inside hl hu hf hp h
  rw [possible_ok memory block outside inside hl hu m want hf h] at hp
  cases hp
