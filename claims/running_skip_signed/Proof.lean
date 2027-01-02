import Claim
import Model.Tools

open ComputeProofs SignedKernel

section
variable {F : Type} (c : Chip F)

theorem fold_nan_start (l : List F) : ∀ a, c.nan a → c.nan (l.foldl c.add a) := by
  induction l with
  | nil => intro a h; exact h
  | cons x l ih => intro a h; exact ih _ (c.nan_add (Or.inl h))

theorem fold_nan_mem (l : List F) : ∀ a, (∃ x ∈ l, c.nan x) → c.nan (l.foldl c.add a) := by
  induction l with
  | nil => rintro a ⟨x, hx, _⟩; cases hx
  | cons y l ih =>
    rintro a ⟨x, hx, hn⟩
    rcases List.mem_cons.1 hx with rfl | hx
    · exact fold_nan_start c l _ (c.nan_add (Or.inr hn))
    · exact ih _ ⟨x, hx, hn⟩

theorem fold_plus (l : List F) : ∀ a, c.plus a → (∀ x ∈ l, c.plus x) → c.plus (l.foldl c.add a) := by
  induction l with
  | nil => intro a h _; exact h
  | cons x l ih =>
    intro a h hl
    exact ih _ (c.plus_add h (hl x (by simp))) (fun y hy => hl y (by simp [hy]))

theorem fold_zero (l : List F) : ∀ a, (∀ x ∈ l, c.zero x) → c.same (l.foldl c.add a) a := by
  induction l with
  | nil => intro a _; exact c.same_equal.refl a
  | cons x l ih =>
    intro a hl
    exact c.same_equal.trans (ih _ (fun y hy => hl y (by simp [hy]))) (c.add_zero (hl x (by simp)))

theorem fold_same {α : Type} (f g : α → F) (h : ∀ x, c.same (f x) (g x)) (l : List α) :
    ∀ a b, c.same a b → c.same ((l.map f).foldl c.add a) ((l.map g).foldl c.add b) := by
  induction l with
  | nil => intro a b hab; exact hab
  | cons x l ih => intro a b hab; exact ih _ _ (c.same_add hab (h x))

/-- Both runs remember the same, with a finite largest score. -/
def Good (s t : State F) : Prop :=
  c.finite s.top ∧ s.top = t.top ∧ (∀ i, c.plus (s.weight i)) ∧ (∀ i, c.plus (t.weight i)) ∧
    (∀ i, c.same (s.weight i) (t.weight i)) ∧ ∀ j, c.same (s.sums j) (t.sums j)

/-- A lane that counts has NaN. -/
def Bad (lanes : ℕ) (s : State F) : Prop := ∃ i, i ≤ lanes ∧ c.nan (s.weight i)

theorem bad_step {lanes : ℕ} {s : State F} (keys : List (Key F)) (h : Bad c lanes s) :
    Bad c lanes (c.step s keys) := by
  obtain ⟨i, hi, hn⟩ := h
  exact ⟨i, hi, fold_nan_start c _ _ (c.nan_mul hn)⟩

theorem bad_new {lanes : ℕ} {s : State F} {keys : List (Key F)} (hs : c.finite s.top)
    (hl : ∀ k ∈ keys, k.lane ≤ lanes) (h : ¬ c.finite (c.step s keys).top) :
    Bad c lanes (c.step s keys) := by
  change ¬ c.finite (c.largest s.top (keys.map Key.score)) at h
  rcases c.largest_mem s.top (keys.map Key.score) with e | e
  · rw [e] at h; exact absurd hs h
  · obtain ⟨k, hk, hke⟩ := List.mem_map.1 e
    refine ⟨k.lane, hl k hk, fold_nan_mem c _ _ ⟨_, List.mem_map.2 ⟨k, ?_, rfl⟩, ?_⟩⟩
    · simp [hk]
    · rw [hke]; exact c.ratio_bad h

theorem plus_step {s : State F} (keys : List (Key F)) (h : ∀ i, c.plus (s.weight i)) (i : ℕ) :
    c.plus ((c.step s keys).weight i) := by
  refine fold_plus c _ _ (c.plus_mul (h i) (c.plus_ratio _ _)) ?_
  intro x hx
  obtain ⟨k, _, rfl⟩ := List.mem_map.1 hx
  exact c.plus_ratio _ _

theorem good_step {s t : State F} (keys : List (Key F)) (h : Good c s t)
    (hf : c.finite (c.step s keys).top) : Good c (c.step s keys) (c.step t keys) := by
  obtain ⟨_, ht, hp, hq, hw, hv⟩ := h
  refine ⟨hf, ?_, plus_step c keys hp, plus_step c keys hq, fun i => ?_, fun j => ?_⟩
  · simp only [Chip.step, ht]
  · simp only [Chip.step, ht]
    exact fold_same c _ _ (fun _ => c.same_equal.refl _) _ _ _
      (c.same_mul (hw i) (c.same_equal.refl _))
  · simp only [Chip.step, ht]
    exact fold_same c _ _ (fun _ => c.same_equal.refl _) _ _ _
      (c.same_mul (hv j) (c.same_equal.refl _))

theorem good_skip {s t : State F} (keys : List (Key F)) (h : Good c s t)
    (hk : ∀ k ∈ keys, k.score = c.minusInf ∧ ∀ column, c.finite (k.value column)) :
    Good c s (c.step t keys) := by
  obtain ⟨hf, ht, hp, hq, hw, hv⟩ := h
  have hft : c.finite t.top := ht ▸ hf
  have hb : c.largest t.top (keys.map Key.score) = t.top := by
    apply c.largest_hidden hft
    intro x hx
    obtain ⟨k, hkm, rfl⟩ := List.mem_map.1 hx
    exact (hk k hkm).1
  refine ⟨hf, ht.trans hb.symm, hp, plus_step c keys hq, fun i => ?_, fun j => ?_⟩
  · refine c.same_equal.trans (hw i) (c.same_equal.symm ?_)
    simp only [Chip.step, hb, c.ratio_self hft]
    refine c.same_equal.trans (fold_zero c _ _ ?_) (c.mul_one _)
    intro x hx
    obtain ⟨k, hkm, rfl⟩ := List.mem_map.1 hx
    rw [(hk k (List.mem_filter.1 hkm).1).1]
    exact c.ratio_hidden hft
  · refine c.same_equal.trans (hv j) (c.same_equal.symm ?_)
    simp only [Chip.step, hb, c.ratio_self hft]
    refine c.same_equal.trans (fold_zero c _ _ ?_) (c.mul_one _)
    intro x hx
    obtain ⟨k, hkm, rfl⟩ := List.mem_map.1 hx
    rw [(hk k hkm).1]
    exact c.zero_mul (c.zero_half (c.ratio_hidden hft)) ((hk k hkm).2 j)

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
    intro s t h hl hk
    have hl' := fun b hb => hl b (List.mem_cons_of_mem keys hb)
    have hk' := fun b hb => hk b (List.mem_cons_of_mem keys hb)
    have hl0 := hl keys (by simp)
    have hk0 := hk keys (by simp)
    cases hr : runs keys with
    | true =>
      rw [List.filter_cons_of_pos hr]
      refine ih _ _ ?_ hl' hk'
      rcases h with h | ⟨h1, h2⟩
      · by_cases hf : c.finite (c.step s keys).top
        · exact Or.inl (good_step c keys h hf)
        · refine Or.inr ⟨bad_new c h.1 hl0 hf, bad_new c (h.2.1 ▸ h.1) hl0 ?_⟩
          simpa only [Chip.step, h.2.1] using hf
      · exact Or.inr ⟨bad_step c keys h1, bad_step c keys h2⟩
    | false =>
      rw [List.filter_cons_of_neg (by simp [hr])]
      refine ih _ _ ?_ hl' hk'
      rcases h with h | ⟨h1, h2⟩
      · exact Or.inl (good_skip c keys h (hk0 hr))
      · exact Or.inr ⟨h1, bad_step c keys h2⟩

theorem bad_answer {lanes : ℕ} {s : State F} (h : Bad c lanes s) (j : ℕ) :
    c.nan (c.answer lanes s j) := by
  obtain ⟨i, hi, hn⟩ := h
  apply c.nan_div
  rcases Nat.lt_or_eq_of_le hi with hi | rfl
  · exact fold_nan_mem c _ _ ⟨_, List.mem_map.2 ⟨i, List.mem_range.2 hi, rfl⟩, hn⟩
  · exact fold_nan_start c _ _ hn

theorem plus_total {lanes : ℕ} {s : State F} (h : ∀ i, c.plus (s.weight i)) :
    c.plus (((List.range lanes).map s.weight).foldl c.add (s.weight lanes)) := by
  refine fold_plus c _ _ (h _) ?_
  intro x hx
  obtain ⟨i, _, rfl⟩ := List.mem_map.1 hx
  exact h i

end

theorem proof : Claim := by
  intro F c lanes start blocks runs hf hp hl hk column
  have r := c.same_equal.refl
  rcases walk c lanes runs blocks start start
    (Or.inl ⟨hf, rfl, hp, hp, fun _ => r _, fun _ => r _⟩) hl hk with h | ⟨h1, h2⟩
  · obtain ⟨_, _, hp, hq, hw, hv⟩ := h
    exact c.same_div (hv column) (fold_same c _ _ hw _ _ _ (hw lanes))
      (plus_total c hp) (plus_total c hq)
  · exact c.same_nan (bad_answer c h1 column) (bad_answer c h2 column)
