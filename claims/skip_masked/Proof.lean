import Claim
import Model.Tools

open ComputeProofs Masked

variable {F : Type} (c : Chip F)

/-- Minus infinity survives everything that happens before the exp. -/
theorem before_minusInf (l : List (Step F)) (h : ∀ s ∈ l, c.fineBefore s) :
    l.foldl c.step c.minusInf = c.minusInf := by
  induction l with
  | nil => rfl
  | cons s l ih =>
    have hs := h s (by simp)
    have e : c.step c.minusInf s = c.minusInf := by
      cases s with
      | add a => exact c.minusInf_add hs
      | mul a => exact c.minusInf_mul hs
      | convert b => exact c.minusInf_convert b
    rw [List.foldl_cons, e]
    exact ih fun s hs => h s (List.mem_cons_of_mem _ hs)

/-- A zero stays a zero through everything that happens after the exp. -/
theorem after_zero (l : List (Step F)) (h : ∀ s ∈ l, c.fineAfter s) (z : F) (hz : c.zero z) :
    c.zero (l.foldl c.step z) := by
  induction l generalizing z with
  | nil => exact hz
  | cons s l ih =>
    have hs := h s (by simp)
    refine ih (fun s hs => h s (List.mem_cons_of_mem _ hs)) _ ?_
    cases s with
    | add a => exact hs.elim
    | mul a => exact c.zero_mul hz hs
    | convert b => exact c.zero_convert b hz

theorem term_zero (k : Key F) (hk : k.hidden = true) (hb : ∀ s ∈ k.before, c.fineBefore s)
    (ha : ∀ s ∈ k.after, c.fineAfter s) : c.zero (c.term k) := by
  have e : c.score k = c.minusInf := by
    unfold Chip.score
    rw [if_pos hk]
    exact before_minusInf c _ hb
  unfold Chip.term
  rw [e]
  exact after_zero c _ ha _ c.exp_minusInf

/-- Leaving out zeros keeps the running total, from any total on. -/
theorem fold_filter (needed : Key F → Bool) (keys : List (Key F))
    (h : ∀ k ∈ keys, needed k = false → c.zero (c.term k)) (t : F) (ht : c.total t) :
    ((keys.filter needed).map c.term).foldl c.add t = (keys.map c.term).foldl c.add t := by
  induction keys generalizing t with
  | nil => rfl
  | cons k keys ih =>
    have ih := ih fun k hk => h k (List.mem_cons_of_mem _ hk)
    cases hn : needed k with
    | true =>
      rw [List.filter_cons_of_pos hn]
      exact ih _ (c.total_add _ ht)
    | false =>
      rw [List.filter_cons_of_neg (by simp [hn]), List.map_cons, List.foldl_cons,
        c.add_zero ht (h k (by simp) hn)]
      exact ih t ht

theorem proof : Claim := by
  intro F c keys needed h
  refine fold_filter c needed keys (fun k hk hn => ?_) _ c.total_start
  obtain ⟨h1, h2, h3⟩ := h k hk hn
  exact term_zero c k h1 h2 h3
