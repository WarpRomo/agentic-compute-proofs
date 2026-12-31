import Model.Pad
import Mathlib.Algebra.BigOperators.Fin

/-!
# Copy into a larger table, compute there, and cut the extra part off

`pad` puts a table in the top left corner of a larger one, with zeros in the rest. `cut` takes that
corner back out. Works for all sizes, not only multiples of 16.
-/

open Matrix Finset

namespace ComputeProofs

variable {R : Type*}

/-- A sum over more numbers is the same if all the extra ones are 0. -/
lemma sum_extra_zero [AddCommMonoid R] {a A : ℕ} (h : a ≤ A) (f : Fin a → R) (g : Fin A → R)
    (same : ∀ i, g (Fin.castLE h i) = f i) (zero : ∀ i : Fin A, a ≤ i.val → g i = 0) :
    ∑ i, g i = ∑ i, f i := by
  symm
  refine Fintype.sum_of_injective (Fin.castLE h) (Fin.castLE_injective h) f g ?_ ?_
  · intro i hi
    refine zero i (not_lt.1 fun lt => hi ⟨⟨i, lt⟩, ?_⟩)
    ext; rfl
  · intro i; exact (same i).symm

@[simp] lemma pad_castLE [Zero R] {a A b B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (x : Matrix (Fin a) (Fin b) R) (i : Fin a) (j : Fin b) :
    pad A B x (Fin.castLE ha i) (Fin.castLE hb j) = x i j := by
  simp [pad]

lemma pad_extra_column [Zero R] {a b A B : ℕ} (x : Matrix (Fin a) (Fin b) R) (i : Fin A)
    (j : Fin B) (h : b ≤ j.val) : pad A B x i j = 0 := by
  simp [pad, not_lt.2 h]

/-- **Padding a matrix multiply.** Pad both tables with zeros, multiply, and cut the extra answers
off: that is the same as multiplying the small tables. All three sizes may grow. -/
theorem cut_mul_pad [NonUnitalNonAssocSemiring R] {a k b A K B : ℕ}
    (ha : a ≤ A) (hk : k ≤ K) (hb : b ≤ B)
    (x : Matrix (Fin a) (Fin k) R) (y : Matrix (Fin k) (Fin b) R) :
    cut ha hb (pad A K x * pad K B y) = x * y := by
  ext i j
  simp only [cut, Matrix.mul_apply]
  refine sum_extra_zero hk _ _ (fun l => ?_) (fun l hl => ?_)
  · rw [pad_castLE ha hk, pad_castLE hk hb]
  · rw [pad_extra_column x _ l hl, zero_mul]

/-- **Extra keys in softmax.** Give extra keys a score of minus infinity. Then the sum of weights,
the weighted sum and the answer stay the same, whatever values the extra keys have. -/
theorem attention_extra_keys {k K : ℕ} {d : Type*} (h : k ≤ K)
    (score : Fin k → WithBot ℝ) (value : Fin k → d → ℝ)
    (score' : Fin K → WithBot ℝ) (value' : Fin K → d → ℝ)
    (scores : ∀ j, score' (Fin.castLE h j) = score j)
    (values : ∀ j, value' (Fin.castLE h j) = value j)
    (masked : ∀ j : Fin K, k ≤ j.val → score' j = ⊥) :
    total score' = total score ∧ weighted score' value' = weighted score value ∧
      attention score' value' = attention score value := by
  have t : total score' = total score :=
    sum_extra_zero h _ _ (fun j => by rw [scores]) (fun j hj => by rw [masked j hj, weight_bot])
  have w : weighted score' value' = weighted score value :=
    sum_extra_zero h _ _ (fun j => by rw [scores, values])
      (fun j hj => by rw [masked j hj, weight_bot, zero_smul])
  exact ⟨t, w, by unfold attention; rw [t, w]⟩

end ComputeProofs
