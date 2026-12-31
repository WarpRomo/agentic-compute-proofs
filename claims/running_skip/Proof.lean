import Claim
import Model.Tools

open ComputeProofs OneKernel

variable {F : Type} (c : Chip F)

theorem nan_foldl_init (l : List F) : ∀ a, c.nan a → c.nan (l.foldl c.add a) := by
  induction l with
  | nil => intro a h; exact h
  | cons x l ih => intro a h; exact ih _ (c.nan_add (.inl h))

theorem nan_foldl_mem (l : List F) : ∀ a, ∀ x ∈ l, c.nan x → c.nan (l.foldl c.add a) := by
  induction l with
  | nil => intro a x hx; simp at hx
  | cons y l ih =>
    intro a x hx h
    rcases List.mem_cons.1 hx with rfl | hx
    · exact nan_foldl_init c l _ (c.nan_add (.inr h))
    · exact ih _ x hx h

theorem same_foldl (l : List F) :
    ∀ a b, c.same a b → c.same (l.foldl c.add a) (l.foldl c.add b) := by
  induction l with
  | nil => intro a b h; exact h
  | cons x l ih => intro a b h; exact ih _ _ (c.same_add h (c.same_equal.refl x))

theorem same_foldl_map (f g : ℕ → F) (h : ∀ i, c.same (f i) (g i)) (l : List ℕ) :
    ∀ a b, c.same a b → c.same ((l.map f).foldl c.add a) ((l.map g).foldl c.add b) := by
  induction l with
  | nil => intro a b h; exact h
  | cons x l ih => intro a b hab; exact ih _ _ (c.same_add hab (h x))

theorem zeros_foldl (l : List F) (hl : ∀ x ∈ l, c.zero x) :
    ∀ a, c.same (l.foldl c.add a) a := by
  induction l with
  | nil => intro a; exact c.same_equal.refl a
  | cons x l ih =>
    intro a
    exact c.same_equal.trans (ih (fun y hy => hl y (List.mem_cons_of_mem _ hy)) _)
      (c.add_zero (hl x List.mem_cons_self))

/-- Some lane's part of the total is NaN. -/
def Bad (lanes : ℕ) (s : State F) : Prop := ∃ lane ≤ lanes, c.nan (s.weight lane)

/-- Both runs agree so far, and the largest score is finite. -/
def Good (s t : State F) : Prop :=
  s.top = t.top ∧ c.finite t.top ∧ (∀ i, c.same (s.weight i) (t.weight i)) ∧
    ∀ i, c.same (s.sums i) (t.sums i)

theorem bad_step {lanes : ℕ} {s : State F} (h : Bad c lanes s) (keys : List (Key F)) :
    Bad c lanes (c.step s keys) := by
  obtain ⟨lane, hl, hn⟩ := h
  exact ⟨lane, hl, nan_foldl_init c _ _ (c.nan_mul hn)⟩

theorem bad_answer {lanes : ℕ} {s : State F} (h : Bad c lanes s) (column : ℕ) :
    c.nan (c.answer lanes s column) := by
  obtain ⟨lane, hl, hn⟩ := h
  apply c.nan_div
  rcases Nat.lt_or_eq_of_le hl with hl | rfl
  · exact nan_foldl_mem c _ _ _ (List.mem_map.2 ⟨lane, List.mem_range.2 hl, rfl⟩) hn
  · exact nan_foldl_init c _ _ hn

/-- When the largest score stops being finite, the lane that found it gets NaN. -/
theorem becomes_bad {lanes : ℕ} {s : State F} {keys : List (Key F)} (hs : c.finite s.top)
    (hk : ∀ k ∈ keys, k.lane ≤ lanes) (hb : ¬ c.finite (c.step s keys).top) :
    Bad c lanes (c.step s keys) := by
  change ¬ c.finite (c.largest s.top (keys.map Key.score)) at hb
  rcases c.largest_mem s.top (keys.map Key.score) with h | h
  · rw [h] at hb; exact (hb hs).elim
  · obtain ⟨k, hkm, hke⟩ := List.mem_map.1 h
    refine ⟨k.lane, hk k hkm, nan_foldl_mem c _ _
      (c.ratio k.score (c.largest s.top (keys.map Key.score))) ?_ ?_⟩
    · exact List.mem_map.2 ⟨k, List.mem_filter.2 ⟨hkm, by simp⟩, rfl⟩
    · rw [hke]; exact c.ratio_bad hb

theorem run_step {lanes : ℕ} {s t : State F} {keys : List (Key F)} (h : Good c s t)
    (hk : ∀ k ∈ keys, k.lane ≤ lanes) :
    Good c (c.step s keys) (c.step t keys) ∨
      (Bad c lanes (c.step s keys) ∧ Bad c lanes (c.step t keys)) := by
  obtain ⟨ht, hf, hw, hv⟩ := h
  have htop : (c.step s keys).top = (c.step t keys).top := by simp only [Chip.step, ht]
  by_cases hb : c.finite (c.step t keys).top
  · refine .inl ⟨htop, hb, fun i => ?_, fun i => ?_⟩
    · simp only [Chip.step, ht]
      exact same_foldl c _ _ _ (c.same_mul (hw i) (c.same_equal.refl _))
    · simp only [Chip.step, ht]
      exact same_foldl c _ _ _ (c.same_mul (hv i) (c.same_equal.refl _))
  · exact .inr ⟨becomes_bad c (ht ▸ hf) hk (htop ▸ hb), becomes_bad c hf hk hb⟩

theorem skip_step {s t : State F} {keys : List (Key F)} (h : Good c s t)
    (hk : ∀ k ∈ keys, k.score = c.minusInf ∧ ∀ column, c.finite (k.value column)) :
    Good c s (c.step t keys) := by
  obtain ⟨ht, hf, hw, hv⟩ := h
  have hb : c.largest t.top (keys.map Key.score) = t.top := by
    apply c.largest_hidden hf
    intro x hx
    obtain ⟨k, hkm, rfl⟩ := List.mem_map.1 hx
    exact (hk k hkm).1
  have hz : ∀ k ∈ keys, c.zero (c.ratio k.score t.top) := fun k hkm => by
    rw [(hk k hkm).1]; exact c.ratio_hidden hf
  refine ⟨by simp only [Chip.step, hb, ht], by simpa only [Chip.step, hb] using hf,
    fun i => ?_, fun i => ?_⟩
  · simp only [Chip.step, hb, c.ratio_self hf]
    refine c.same_equal.trans (hw i) (c.same_equal.symm
      (c.same_equal.trans (zeros_foldl c _ ?_ _) (c.mul_one _)))
    intro x hx
    obtain ⟨k, hkm, rfl⟩ := List.mem_map.1 hx
    exact hz k (List.mem_filter.1 hkm).1
  · simp only [Chip.step, hb, c.ratio_self hf]
    refine c.same_equal.trans (hv i) (c.same_equal.symm
      (c.same_equal.trans (zeros_foldl c _ ?_ _) (c.mul_one _)))
    intro x hx
    obtain ⟨k, hkm, rfl⟩ := List.mem_map.1 hx
    exact c.zero_mul (c.zero_half (hz k hkm)) ((hk k hkm).2 i)

theorem walk (lanes : ℕ) (runs : List (Key F) → Bool) (blocks : List (List (Key F))) :
    ∀ s t : State F, (Good c s t ∨ (Bad c lanes s ∧ Bad c lanes t)) →
    (∀ keys ∈ blocks, ∀ k ∈ keys, k.lane ≤ lanes) →
    (∀ keys ∈ blocks, runs keys = false →
      ∀ k ∈ keys, k.score = c.minusInf ∧ ∀ column, c.finite (k.value column)) →
    (Good c ((blocks.filter runs).foldl c.step s) (blocks.foldl c.step t) ∨
      (Bad c lanes ((blocks.filter runs).foldl c.step s) ∧
        Bad c lanes (blocks.foldl c.step t))) := by
  induction blocks with
  | nil => intro s t h _ _; exact h
  | cons keys blocks ih =>
    intro s t h hl hr
    have hl' := fun ks hks => hl ks (List.mem_cons_of_mem _ hks)
    have hr' := fun ks hks => hr ks (List.mem_cons_of_mem _ hks)
    cases hrun : runs keys with
    | true =>
      rw [List.filter_cons_of_pos hrun, List.foldl_cons, List.foldl_cons]
      refine ih _ _ ?_ hl' hr'
      rcases h with h | ⟨h, h'⟩
      · exact run_step c h (hl keys List.mem_cons_self)
      · exact .inr ⟨bad_step c h keys, bad_step c h' keys⟩
    | false =>
      rw [List.filter_cons_of_neg (by simp [hrun]), List.foldl_cons]
      refine ih _ _ ?_ hl' hr'
      rcases h with h | ⟨h, h'⟩
      · exact .inl (skip_step c h (hr keys List.mem_cons_self hrun))
      · exact .inr ⟨h, bad_step c h' keys⟩

theorem proof : Claim := by
  intro F c lanes start blocks runs hf hl hr column
  rcases walk c lanes runs blocks start start
    (.inl ⟨rfl, hf, fun _ => c.same_equal.refl _, fun _ => c.same_equal.refl _⟩) hl hr with
    ⟨_, _, hw, hv⟩ | ⟨h, h'⟩
  · exact c.same_div (hv column) (same_foldl_map c _ _ hw _ _ _ (hw lanes))
  · exact c.same_nan (bad_answer c h column) (bad_answer c h' column)
