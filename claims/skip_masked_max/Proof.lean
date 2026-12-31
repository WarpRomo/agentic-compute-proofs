import Claim
import Model.Tools

open ComputeProofs Masked

theorem steps_minusInf {F : Type} (c : Chip F) (l : List (Step F))
    (h : ∀ s ∈ l, c.fineBefore s) : l.foldl c.step c.minusInf = c.minusInf := by
  induction l with
  | nil => rfl
  | cons s l ih =>
    have hs : c.step c.minusInf s = c.minusInf := by
      have h1 := h s (by simp)
      cases s with
      | add a => exact c.minusInf_add h1
      | mul a => exact c.minusInf_mul h1
      | convert b => exact c.minusInf_convert b
    rw [List.foldl_cons, hs]
    exact ih fun t ht => h t (List.mem_cons_of_mem _ ht)

theorem max_minusInf {F : Type} (c : Chip F) (a : F) : c.max a c.minusInf = a := by
  unfold Chip.max
  exact if_neg (c.not_less_minusInf a)

theorem skip_from {F : Type} (c : Chip F) (needed : Key F → Bool) (keys : List (Key F))
    (h : ∀ k ∈ keys, needed k = false → k.hidden = true ∧ ∀ s ∈ k.before, c.fineBefore s) (m : F) :
    ((keys.filter needed).map c.score).foldl c.max m = (keys.map c.score).foldl c.max m := by
  induction keys generalizing m with
  | nil => rfl
  | cons k keys ih =>
    have ih := ih fun t ht => h t (List.mem_cons_of_mem _ ht)
    cases hk : needed k with
    | true => simp only [List.filter_cons, hk, if_true, List.map_cons, List.foldl_cons, ih]
    | false =>
      obtain ⟨hh, hb⟩ := h k (by simp) hk
      have hscore : c.score k = c.minusInf := by
        unfold Chip.score
        rw [if_pos hh]
        exact steps_minusInf c _ hb
      rw [List.filter_cons_of_neg (by simp [hk]), List.map_cons, List.foldl_cons, hscore,
        max_minusInf, ih]

theorem proof : Claim := by
  intro F c keys needed h
  exact skip_from c needed keys h c.minusInf
