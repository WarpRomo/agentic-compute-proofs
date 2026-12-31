import Mathlib.Analysis.Complex.Exponential
import Mathlib.LinearAlgebra.Matrix.Notation

/-!
# Softmax attention, with masked keys

A score is a real number or minus infinity, written `⊥`. Minus infinity is how a mask hides a key.
Sums are exact: this is about real numbers, not about 16-bit or 32-bit floats.
-/

open Finset

namespace ComputeProofs

/-- `e ^ score`, where a masked key (minus infinity) counts 0. -/
noncomputable def weight : WithBot ℝ → ℝ
  | ⊥ => 0
  | (s : ℝ) => Real.exp s

@[simp] lemma weight_bot : weight ⊥ = 0 := rfl
@[simp] lemma weight_coe (s : ℝ) : weight (s : WithBot ℝ) = Real.exp s := rfl

lemma weight_nonneg (s : WithBot ℝ) : 0 ≤ weight s := by
  induction s with
  | bot => simp
  | coe s => simpa using (Real.exp_pos s).le

variable {ι d : Type*} [Fintype ι]

/-- The sum of all weights: what softmax divides by. -/
noncomputable def total (score : ι → WithBot ℝ) : ℝ := ∑ j, weight (score j)

/-- The sum of weight times value, before dividing. -/
noncomputable def weighted (score : ι → WithBot ℝ) (value : ι → d → ℝ) : d → ℝ :=
  ∑ j, weight (score j) • value j

/-- Softmax attention for one query: the average of the values, weighted by softmax.

If every key is masked, `total` is 0. A chip then works out 0 / 0 = NaN, while Lean's `0 / 0` is 0.
So theorems should also say that `total` is equal, and then both programs meet 0 / 0 together. -/
noncomputable def attention (score : ι → WithBot ℝ) (value : ι → d → ℝ) : d → ℝ :=
  fun x => weighted score value x / total score

end ComputeProofs
