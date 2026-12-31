import Model.Pieces
import Mathlib.Algebra.BigOperators.Fin

/-!
# Softmax attention in pieces

A fast kernel can't keep all scores of a long text, so it takes the keys piece by piece. It keeps
three things: the largest score so far, the sum of weights, and the sum of weight times value. The
weights are measured against the largest score (`e ^ (score - top)`), because `e ^ score` alone
would be too large for a float. If a later piece has a larger score, the old sums are scaled down.
-/

open Finset

namespace ComputeProofs

variable {d : Type*}

lemma weight_eq_zero {s : WithBot ℝ} : weight s = 0 ↔ s = ⊥ := by
  induction s with
  | bot => simp
  | coe s => simp [(Real.exp_pos s).ne']

lemma weight_mono {s t : WithBot ℝ} (h : s ≤ t) : weight s ≤ weight t := by
  induction s with
  | bot => simpa using weight_nonneg t
  | coe s =>
    induction t with
    | bot => simp at h
    | coe t => simpa using WithBot.coe_le_coe.1 h

/-- For real scores this is what a kernel computes. -/
lemma against_coe (top score : ℝ) : against top score = Real.exp (score - top) := by
  simp [against, Real.exp_sub]

/-- No weight is above 1. This is why the kernel subtracts the largest score. -/
lemma against_le_one {top score : WithBot ℝ} (h : score ≤ top) : against top score ≤ 1 :=
  div_le_one_of_le₀ (weight_mono h) (weight_nonneg _)

lemma against_nonneg (top score : WithBot ℝ) : 0 ≤ against top score :=
  div_nonneg (weight_nonneg _) (weight_nonneg _)

lemma against_mul {top score : WithBot ℝ} (h : score ≤ top) :
    against top score * weight top = weight score := by
  by_cases zero : weight top = 0
  · have : weight score = 0 := le_antisymm (zero ▸ weight_mono h) (weight_nonneg _)
    simp [zero, this]
  · exact div_mul_cancel₀ _ zero

lemma le_topOf {piece : List (Key d)} {key : Key d} (h : key ∈ piece) : key.1 ≤ topOf piece := by
  induction piece with
  | nil => simp at h
  | cons first rest ih =>
    rcases List.mem_cons.1 h with rfl | h
    · exact le_max_left _ _
    · exact (ih h).trans (le_max_right _ _)

lemma piece_sum {top : WithBot ℝ} (piece : List (Key d)) (h : ∀ key ∈ piece, key.1 ≤ top) :
    (piece.map fun key => against top key.1).sum * weight top = totalOf piece := by
  rw [← List.sum_map_mul_right, totalOf]
  exact congrArg List.sum (List.map_congr_left fun key hk => against_mul (h key hk))

lemma piece_out {top : WithBot ℝ} (piece : List (Key d)) (h : ∀ key ∈ piece, key.1 ≤ top) :
    weight top • (piece.map fun key => against top key.1 • key.2).sum = weightedOf piece := by
  rw [List.smul_sum, List.map_map, weightedOf]
  refine congrArg List.sum (List.map_congr_left fun key hk => ?_)
  rw [Function.comp_apply, smul_smul, mul_comm, against_mul (h key hk)]

/-- What stays true after every piece: scaled back up, the kept sums are the true sums. -/
lemma running_invariant (pieces : List (List (Key d))) (r : Running d) (seen : List (Key d))
    (sum : r.sum * weight r.top = totalOf seen) (out : weight r.top • r.out = weightedOf seen)
    (top : ∀ key ∈ seen, key.1 ≤ r.top) :
    let e := pieces.foldl step r
    let all := seen ++ pieces.flatten
    e.sum * weight e.top = totalOf all ∧ weight e.top • e.out = weightedOf all ∧
      ∀ key ∈ all, key.1 ≤ e.top := by
  induction pieces generalizing r seen with
  | nil => simpa only [List.foldl_nil, List.flatten_nil, List.append_nil] using ⟨sum, out, top⟩
  | cons piece rest ih =>
    have above : ∀ key ∈ piece, key.1 ≤ max r.top (topOf piece) := fun key hk =>
      (le_topOf hk).trans (le_max_right _ _)
    have := ih (step r piece) (seen ++ piece) ?_ ?_ ?_
    · simpa [List.append_assoc] using this
    · simp only [step]
      rw [add_mul, piece_sum piece above, mul_assoc, against_mul (le_max_left _ _), sum]
      simp [totalOf]
    · simp only [step]
      rw [smul_add, piece_out piece above, smul_smul, mul_comm, against_mul (le_max_left _ _), out]
      simp [weightedOf]
    · intro key hk
      rcases List.mem_append.1 hk with hk | hk
      · exact (top key hk).trans (le_max_left _ _)
      · exact above key hk

/-- **Main result.** However the keys are cut into pieces, dividing the kept sums at the end gives
softmax attention over all keys at once. Pieces may have different lengths, and may be empty. -/
theorem running_eq (pieces : List (List (Key d))) (x : d) :
    (running pieces).out x / (running pieces).sum =
      weightedOf pieces.flatten x / totalOf pieces.flatten := by
  obtain ⟨sum, out, top⟩ := running_invariant pieces ⟨⊥, 0, 0⟩ [] (by simp [totalOf])
    (by simp [weightedOf]) (by simp)
  simp only [List.nil_append] at sum out top
  change (running pieces).sum * weight (running pieces).top = _ at sum
  change weight (running pieces).top • (running pieces).out = _ at out
  change ∀ key ∈ pieces.flatten, key.1 ≤ (running pieces).top at top
  rw [← sum, ← out]
  by_cases zero : weight (running pieces).top = 0
  · -- every key is masked, so nothing was ever added
    have none : (running pieces).sum = 0 := by
      have : ∀ (ps : List (List (Key d))) (r : Running d), r.sum = 0 →
          (∀ p ∈ ps, ∀ key ∈ p, key.1 = ⊥) → (ps.foldl step r).sum = 0 := by
        intro ps
        induction ps with
        | nil => intro r h _; simpa using h
        | cons p ps ih =>
          intro r h masked
          refine ih _ ?_ fun q hq => masked q (List.mem_cons_of_mem _ hq)
          have : (p.map fun key => against (max r.top (topOf p)) key.1) = p.map fun _ => 0 :=
            List.map_congr_left fun key hk => by
              simp [against, masked p List.mem_cons_self key hk]
          simp [step, h, this]
      refine this pieces _ rfl fun p hp key hk => ?_
      have := top key (List.mem_flatten.2 ⟨p, hp, hk⟩)
      rwa [weight_eq_zero.1 zero, le_bot_iff] at this
    simp [none]
  · rw [Pi.smul_apply, smul_eq_mul, mul_comm (weight _), mul_div_mul_right _ _ zero]

/-- The same, for `k` keys in a table, as `attention` in `Softmax.lean` describes them. -/
theorem running_eq_attention {k : ℕ} (score : Fin k → WithBot ℝ) (value : Fin k → d → ℝ)
    (pieces : List (List (Key d)))
    (cut : pieces.flatten = List.ofFn fun j => (score j, value j)) (x : d) :
    (running pieces).out x / (running pieces).sum = attention score value x := by
  rw [running_eq, cut, attention, totalOf, weightedOf, List.map_ofFn, List.map_ofFn,
    List.sum_ofFn, List.sum_ofFn]
  rfl

lemma topOf_mem (piece : List (Key d)) : topOf piece = ⊥ ∨ ∃ key ∈ piece, key.1 = topOf piece := by
  induction piece with
  | nil => exact Or.inl rfl
  | cons first rest ih =>
    rcases max_choice first.1 (topOf rest) with h | h
    · exact Or.inr ⟨first, List.mem_cons_self, h.symm⟩
    · rcases ih with bot | ⟨key, hk, e⟩
      · exact Or.inl (h.trans bot)
      · exact Or.inr ⟨key, List.mem_cons_of_mem _ hk, e.trans h.symm⟩

lemma top_mem (pieces : List (List (Key d))) (r : Running d) :
    (pieces.foldl step r).top = r.top ∨
      ∃ key ∈ pieces.flatten, key.1 = (pieces.foldl step r).top := by
  induction pieces generalizing r with
  | nil => exact Or.inl rfl
  | cons piece rest ih =>
    rw [List.foldl_cons, List.flatten_cons]
    rcases ih (step r piece) with h | ⟨key, hk, e⟩
    · rw [h]
      change max r.top (topOf piece) = _ ∨ ∃ key ∈ piece ++ rest.flatten, key.1 = max r.top (topOf piece)
      rcases max_choice r.top (topOf piece) with m | m
      · exact Or.inl m
      · rcases topOf_mem piece with bot | ⟨key, hk, e⟩
        · left; rw [bot]; exact max_bot_right _
        · exact Or.inr ⟨key, List.mem_append_left _ hk, e.trans m.symm⟩
    · exact Or.inr ⟨key, List.mem_append_right _ hk, e⟩

/-- **Why the largest score is subtracted.** If at least one key isn't masked, the number the
kernel divides by is between 1 and the number of keys, however large the scores are. So it never
overflows and is never 0. -/
theorem running_range (pieces : List (List (Key d))) (shown : ∃ key ∈ pieces.flatten, key.1 ≠ ⊥) :
    1 ≤ (running pieces).sum ∧ (running pieces).sum ≤ pieces.flatten.length := by
  obtain ⟨sum, -, top⟩ := running_invariant pieces ⟨⊥, 0, 0⟩ [] (by simp [totalOf])
    (by simp [weightedOf]) (by simp)
  simp only [List.nil_append] at sum top
  change (running pieces).sum * weight (running pieces).top = _ at sum
  change ∀ key ∈ pieces.flatten, key.1 ≤ (running pieces).top at top
  have notBot : (running pieces).top ≠ ⊥ := fun bot => by
    obtain ⟨key, hk, h⟩ := shown
    exact h (le_bot_iff.1 (bot ▸ top key hk))
  have positive : 0 < weight (running pieces).top :=
    lt_of_le_of_ne (weight_nonneg _) fun h => notBot (weight_eq_zero.1 h.symm)
  constructor
  · obtain ⟨key, hk, e⟩ := (top_mem pieces ⟨⊥, 0, 0⟩).resolve_left notBot
    refine le_of_mul_le_mul_right ?_ positive
    rw [one_mul, sum, totalOf]
    refine le_trans (le_of_eq (congrArg weight e.symm)) ?_
    exact List.single_le_sum (by
      intro w hw
      obtain ⟨key, -, rfl⟩ := List.mem_map.1 hw
      exact weight_nonneg _) _
      (List.mem_map_of_mem (f := fun key : Key d => weight key.1) hk)
  · refine le_of_mul_le_mul_right ?_ positive
    rw [sum, totalOf]
    calc _ ≤ (pieces.flatten.map fun key => weight key.1).length • weight (running pieces).top :=
          List.sum_le_length_nsmul _ _ (by
            intro w hw
            obtain ⟨key, hk, rfl⟩ := List.mem_map.1 hw
            exact weight_mono (top key hk))
      _ = _ := by rw [List.length_map, nsmul_eq_mul]

end ComputeProofs
