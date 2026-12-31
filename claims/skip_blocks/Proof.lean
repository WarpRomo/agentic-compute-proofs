import Claim
import Model.Tools

open ComputeProofs Blocks Masked SkipBlocks

theorem times_ok (s : Spot) (z : ℤ) (p : Place) (h : p.fine s) :
    (p.times z).value s = p.value s * z ∧ (p.times z).fine s := by
  fun_induction Place.times z p with
  | case1 a => simp [Place.value, Place.fine]
  | case2 a b iha ihb =>
    obtain ⟨h1, h2⟩ := h
    simp only [Place.value, Place.fine, iha h1, ihb h2, and_self, and_true]
    ring
  | case3 a y =>
    obtain ⟨h1, h2⟩ := h
    simp only [Place.value, Place.fine, h1, and_self, and_true]
    ring
  | case4 p => simp [Place.value, Place.fine, h]

theorem spread_ok (s : Spot) (p : Place) (h : p.fine s) :
    p.spread.value s = p.value s ∧ p.spread.fine s := by
  induction p with
  | num z => simp [Place.spread, Place.fine]
  | loop i n => exact ⟨rfl, h⟩
  | unknown n l u => exact ⟨rfl, h⟩
  | add a b iha ihb =>
    obtain ⟨h1, h2⟩ := h
    simp [Place.spread, Place.value, Place.fine, iha h1, ihb h2]
  | mul a b iha ihb =>
    obtain ⟨h1, h2⟩ := h
    obtain ⟨va, fa⟩ := iha h1
    obtain ⟨vb, fb⟩ := ihb h2
    simp only [Place.spread, Place.value, ← va, ← vb]
    split
    · next z hz => rw [hz]; exact times_ok s z _ fa
    · next z hz _ =>
      rw [hz]
      have := times_ok s z _ fb
      exact ⟨by rw [this.1]; simp only [Place.value]; ring, this.2⟩
    · exact ⟨rfl, fa, fb⟩
  | div a n ih =>
    obtain ⟨h1, h2⟩ := h
    simp [Place.spread, Place.value, Place.fine, ih h1, h2]
  | mod a n ih =>
    obtain ⟨h1, h2⟩ := h
    simp [Place.spread, Place.value, Place.fine, ih h1, h2]

theorem parts_ok (s : Spot) (p : Place) (h : p.fine s) :
    (p.parts.map (Place.value s)).sum = p.value s ∧ ∀ x ∈ p.parts, x.fine s := by
  induction p with
  | add a b iha ihb =>
    obtain ⟨h1, h2⟩ := h
    refine ⟨by simp [Place.parts, Place.value, iha h1, ihb h2], fun x hx => ?_⟩
    rcases List.mem_append.1 hx with hx | hx
    · exact (iha h1).2 x hx
    · exact (ihb h2).2 x hx
  | _ => simpa [Place.parts] using h

theorem mul_between {x p q y : ℤ} (h1 : p ≤ x) (h2 : x ≤ q) :
    min (p * y) (q * y) ≤ x * y ∧ x * y ≤ max (p * y) (q * y) := by
  rcases le_total 0 y with h | h
  · exact ⟨(min_le_left _ _).trans (by nlinarith), le_trans (by nlinarith) (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (by nlinarith), le_trans (by nlinarith) (le_max_left _ _)⟩

theorem limits_ok (s : Spot) (p : Place) (h : p.fine s) :
    p.limits.1 ≤ p.value s ∧ p.value s ≤ p.limits.2 := by
  induction p with
  | num z => simp [Place.limits, Place.value]
  | loop i n =>
    obtain ⟨h1, h2⟩ := h
    simp only [Place.limits, Place.value]
    omega
  | unknown n l u => exact h
  | add a b iha ihb =>
    obtain ⟨h1, h2⟩ := h
    have := iha h1
    have := ihb h2
    simp only [Place.limits, Place.value]
    omega
  | mul a b iha ihb =>
    obtain ⟨h1, h2⟩ := h
    obtain ⟨a1, a2⟩ := iha h1
    obtain ⟨b1, b2⟩ := ihb h2
    simp only [Place.limits, Place.value]
    have k := mul_between (y := b.value s) a1 a2
    have k1 := mul_between (y := a.limits.1) b1 b2
    have k2 := mul_between (y := a.limits.2) b1 b2
    simp only [mul_comm _ a.limits.1, mul_comm _ a.limits.2] at k1 k2
    simp only [mul_comm _ (b.value s)] at k
    simp only [mul_comm (b.value s)] at k
    omega
  | div a n ih =>
    obtain ⟨h1, h2⟩ := h
    have h3 : (0 : ℤ) < n := by exact_mod_cast h2
    exact ⟨Int.ediv_le_ediv h3 (ih h1).1, Int.ediv_le_ediv h3 (ih h1).2⟩
  | mod a n ih =>
    have h3 : (0 : ℤ) < n := by exact_mod_cast h.2
    have := Int.emod_nonneg (a.value s) h3.ne'
    have := Int.emod_lt_of_pos (a.value s) h3
    simp only [Place.limits, Place.value]
    omega

/-- Two spots that differ only in the loops of the block. -/
def Same (block : List ℕ) (s o : Spot) : Prop :=
  s.unknown = o.unknown ∧ ∀ i, i ∉ block → s.loop i = o.loop i

theorem value_same {block : List ℕ} {s o : Spot} (e : Same block s o) (p : Place)
    (h : ∀ i ∈ p.loops, i ∉ block) : p.value s = p.value o := by
  induction p with
  | num z => rfl
  | loop i n => exact e.2 i (h i (by simp [Place.loops]))
  | unknown n l u => simp [Place.value, e.1]
  | add a b iha ihb | mul a b iha ihb =>
    simp only [Place.loops, List.mem_append] at h
    simp only [Place.value, iha fun i hi => h i (.inl hi), ihb fun i hi => h i (.inr hi)]
  | div a n ih | mod a n ih => simp only [Place.value, ih h]

theorem edge_ok {block : List ℕ} {s o : Spot} (e : Same block s o) (largest : Bool) (p q : Place)
    (h : p.fine s) (hq : edge block largest p = some q) :
    if largest then p.value s ≤ q.value o else q.value o ≤ p.value s := by
  obtain ⟨v, f⟩ := spread_ok s p h
  obtain ⟨v', f'⟩ := parts_ok s _ f
  rw [← v, ← v']
  unfold edge at hq
  simp only at hq
  split at hq
  · simp at hq
  rw [← Option.some.inj hq]
  clear hq v v' f
  revert f'
  induction p.spread.parts with
  | nil => intro _; cases largest <;> simp [Place.value]
  | cons x l ih =>
    intro f'
    have ih := ih (fun y hy => f' y (List.mem_cons_of_mem _ hy))
    have lx := limits_ok s x (f' x List.mem_cons_self)
    simp only [List.map_cons, List.sum_cons, List.foldr_cons, Place.value]
    by_cases hx : (x.loops.any block.contains) = true
    · rw [if_pos hx]
      cases largest <;> simp [Place.value] at ih ⊢ <;> omega
    · rw [if_neg hx]
      have := value_same e x (by simpa using hx)
      cases largest <;> simp at ih ⊢ <;> omega

theorem possible_ok (memory : String → ℤ → Bool) {block : List ℕ} {s o : Spot}
    (e : Same block s o) (m : Mask) (h : m.fine s) (want : Bool) (hw : m.holds memory s = want) :
    (possible block want m).holds memory o = true := by
  induction m generalizing want with
  | less a b =>
    obtain ⟨h1, h2⟩ := h
    unfold possible
    split
    · next hl =>
      simp only [List.any_append, Bool.not_eq_true', Bool.or_eq_false_iff] at hl
      have va := value_same e a (by simpa using hl.1)
      have vb := value_same e b (by simpa using hl.2)
      cases want <;> simp_all [Mask.holds]
    · cases want
      · simp only [Bool.false_eq_true, if_false]
        split
        · next low high hl hh =>
          have k1 := edge_ok e _ _ _ h2 hl
          have k2 := edge_ok e _ _ _ (show (Place.add a (.num 1)).fine s from ⟨h1, trivial⟩) hh
          simp [Mask.holds, Place.value] at *
          omega
        · rfl
      · simp only [if_true]
        split
        · next low high hl hh =>
          have k1 := edge_ok e _ _ _ h1 hl
          have k2 := edge_ok e _ _ _ h2 hh
          simp [Mask.holds] at *
          omega
        · rfl
  | and a b iha ihb | or a b iha ihb =>
    have iha := iha h.1
    have ihb := ihb h.2
    cases want <;> cases ha : a.holds memory s <;> cases hb : b.holds memory s <;>
      simp_all [Mask.holds, possible]
  | not a ih =>
    exact ih h _ (by simp [← hw, Mask.holds])
  | choose c a b ihc iha ihb =>
    have ihc := ihc h.1
    have iha := iha h.2.1
    have ihb := ihb h.2.2
    cases want <;> cases hc : c.holds memory s <;> cases ha : a.holds memory s <;>
      cases hb : b.holds memory s <;> simp_all [Mask.holds, possible]
  | memory name p =>
    unfold possible
    split
    · next hl =>
      have := value_same e p (by simp [hl])
      cases want <;> simp_all [Mask.holds]
    · rfl
  | always b => simp_all [Mask.holds, possible]

theorem needed_ok (memory : String → ℤ → Bool) (l : Loops) (m : Mask) (g i n : ℕ)
    (h : m.fine (l.spot g i n)) (hn : l.needed memory m g = false) :
    m.holds memory (l.spot g i n) = false := by
  by_contra hc
  have e : Same (l.inner :: l.block) (l.spot g i n) (l.outside g) := by
    refine ⟨rfl, fun j hj => ?_⟩
    simp only [List.mem_cons, not_or] at hj
    simp [Loops.spot, Loops.outside, hj.1, hj.2]
  have := possible_ok memory e m h true (by simpa using hc)
  simp [Loops.needed, this] at hn

theorem foldl_inv {α β : Type} (f : β → α → β) (P : β → Prop) (hP : ∀ b x, P b → P (f b x))
    (l : List α) (b : β) (h : P b) : P (l.foldl f b) := by
  induction l generalizing b with
  | nil => exact h
  | cons x l ih => exact ih _ (hP _ _ h)

theorem foldl_flatMap_same {α β ι : Type} (f : β → α → β) (P : β → Prop)
    (hP : ∀ b x, P b → P (f b x)) (u v : ι → List α) (l : List ι)
    (h : ∀ x ∈ l, ∀ b, P b → (u x).foldl f b = (v x).foldl f b) (b : β) (hb : P b) :
    (l.flatMap u).foldl f b = (l.flatMap v).foldl f b := by
  induction l generalizing b with
  | nil => rfl
  | cons x l ih =>
    simp only [List.flatMap_cons, List.foldl_append]
    rw [h x List.mem_cons_self b hb]
    exact ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) _ (foldl_inv f P hP _ _ hb)

theorem foldl_still {α β : Type} (f : β → α → β) (b : β) (l : List α)
    (h : ∀ x ∈ l, f b x = b) : l.foldl f b = b := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [List.foldl_cons, h x List.mem_cons_self]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

theorem walk_same {α β : Type} (l : Loops) (runs : ℕ → ℕ → Bool) (key : ℕ → ℕ → ℕ → α)
    (f : β → α → β) (P : β → Prop) (hP : ∀ b x, P b → P (f b x))
    (h : ∀ g < l.groups, ∀ i < l.inners, runs g i = false → ∀ n < l.lanes, ∀ b, P b →
      f b (key g i n) = b) (b : β) (hb : P b) :
    (l.walk runs key).foldl f b = (l.walk (fun _ _ => true) key).foldl f b := by
  refine foldl_flatMap_same f P hP _ _ _ (fun g hg b hb => ?_) b hb
  refine foldl_flatMap_same f P hP _ _ _ (fun i hi b hb => ?_) b hb
  cases hr : runs g i
  · simp only [Bool.false_eq_true, if_false, if_true, List.foldl_nil]
    refine (foldl_still f b _ fun x hx => ?_).symm
    obtain ⟨n, hn, rfl⟩ := List.mem_map.1 hx
    exact h g (List.mem_range.1 hg) i (List.mem_range.1 hi) hr n (List.mem_range.1 hn) b hb
  · rfl

theorem score_hidden {F : Type} (c : Chip F) (k : Key F) (hk : k.hidden)
    (h : ∀ s ∈ k.before, c.fineBefore s) : c.score k = c.minusInf := by
  unfold Chip.score
  rw [if_pos hk]
  refine foldl_still _ _ _ fun s hs => ?_
  have := h s hs
  cases s with
  | add a => exact c.minusInf_add this
  | mul a => exact c.minusInf_mul this
  | convert b => exact c.minusInf_convert b

theorem after_zero {F : Type} (c : Chip F) (l : List (Step F)) (h : ∀ s ∈ l, c.fineAfter s)
    (z : F) (hz : c.zero z) : c.zero (l.foldl c.step z) := by
  induction l generalizing z with
  | nil => exact hz
  | cons s l ih =>
    refine ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) _ ?_
    have := h s List.mem_cons_self
    cases s with
    | add a => exact this.elim
    | mul a => exact c.zero_mul hz this
    | convert b => exact c.zero_convert b hz

theorem proof : Claim := by
  intro F c memory l mask key hk
  constructor
  · intro hb
    simp only [Chip.maximum, List.foldl_map]
    refine walk_same l _ key _ (fun _ => True) (fun _ _ _ => trivial) ?_ _ trivial
    intro g hg i hi hr n hn b _
    obtain ⟨hf, hh⟩ := hk g hg i hi n hn
    have hh : (key g i n).hidden = true := by rw [hh, needed_ok memory l mask g i n hf hr]; rfl
    rw [score_hidden c _ hh (hb g hg i hi n hn hh)]
    simp [Chip.max, c.not_less_minusInf]
  · intro hb
    simp only [Chip.sum, List.foldl_map]
    refine walk_same l _ key _ c.total (fun _ _ h => c.total_add _ h) ?_ _ c.total_start
    intro g hg i hi hr n hn b ht
    obtain ⟨hf, hh⟩ := hk g hg i hi n hn
    have hm := needed_ok memory l (.or mask (.memory "odd" (.num 0))) g i n (by exact ⟨hf, trivial⟩) hr
    simp only [Mask.holds, Place.value, Bool.or_eq_false_iff] at hm
    have hh : (key g i n).hidden = true := by rw [hh, hm.1]; rfl
    obtain ⟨h1, h2⟩ := hb hm.2 g hg i hi n hn hh
    refine c.add_zero ht ?_
    unfold Chip.term
    rw [score_hidden c _ hh h1]
    exact after_zero c _ h2 _ c.exp_minusInf
