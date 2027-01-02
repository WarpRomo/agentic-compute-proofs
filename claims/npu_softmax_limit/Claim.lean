import Model.Tools

open Finset

/-- `e ^ score`, and 0 for a key that a mask hides with a score of minus infinity. -/
noncomputable def part (hidden : ℕ → Bool) (score : ℕ → ℝ) (i : ℕ) : ℝ := if hidden i then 0 else Real.exp (score i)

/-- The exact softmax of `n` scores: the weight of key `i`. -/
noncomputable def softmax (n : ℕ) (hidden : ℕ → Bool) (score : ℕ → ℝ) (i : ℕ) : ℝ :=
  part hidden score i / ∑ j ∈ range n, part hidden score j

/-- What the formula should give: each value times its weight, added up. -/
noncomputable def right (n : ℕ) (hidden : ℕ → Bool) (score v : ℕ → ℝ) : ℝ :=
  ∑ i ∈ range n, softmax n hidden score i * v i

/-- Rounding to 16 bits: off by at most this part of the number, and by 1/2^14 more, because the chip turns some tiny results into 0. -/
def Rounds (rel x stored : ℝ) : Prop := |stored - x| ≤ rel * |x| + 1 / 2 ^ 14

/-- What we measured about Intel's own softmax. A weight is either 0, and then the exact one is at most 1/16000. Or it is
the exact one times a factor `c` that is the same for the whole row, up to 1/128 of it. The factor cancels, so it can be any
positive number, but the weights add up to between 0.9 and 1.03. -/
def IntelSoftmax (n : ℕ) (hidden : ℕ → Bool) (score p : ℕ → ℝ) : Prop :=
  9 / 10 ≤ ∑ i ∈ range n, p i ∧ ∑ i ∈ range n, p i ≤ 103 / 100 ∧ ∃ c : ℝ, 0 < c ∧ ∀ i < n,
    (p i = 0 ∧ softmax n hidden score i ≤ 1 / 16000) ∨
      |p i - c * softmax n hidden score i| ≤ 1 / 128 * (c * softmax n hidden score i)

/-- The steps of the formula on a chip, for values that aren't large: softmax of half the scores, times 64, squared, both
sums as a matrix multiply, and one divided by the sum. `p`, `w`, `total`, `plain`, `share` and `out` are what the chip stores. -/
structure Runs (n : ℕ) (hidden : ℕ → Bool) (score v p w : ℕ → ℝ) (total plain share out : ℝ) : Prop where
  weights : IntelSoftmax n hidden (fun i => score i / 2) p
  squares : ∀ i < n, Rounds (1 / 2 ^ 11) ((64 * p i) ^ 2) (w i)
  summed : |total - ∑ i ∈ range n, w i| ≤ 1 / 2 ^ 10 * ∑ i ∈ range n, |w i| + 1 / 2 ^ 14
  mixed : |plain - ∑ i ∈ range n, w i * v i| ≤ 1 / 2 ^ 10 * ∑ i ∈ range n, |w i * v i| + 1 / 2 ^ 14
  divided : |share - 1 / total| ≤ 1 / 2 ^ 11 * |1 / total|
  stored : Rounds (1 / 2 ^ 11) (plain * share) out

/-- With up to 1,024 keys and values from -14 to 14, the formula is off by at most 1/25 of the largest value (and 1/8192
more), and its sum stays below 65000, where the program would take another way. -/
def Claim : Prop :=
  ∀ (n : ℕ) (hidden : ℕ → Bool) (score v p w : ℕ → ℝ) (total plain share out most : ℝ),
    (∃ i < n, hidden i = false) → n ≤ 1024 → most ≤ 14 → (∀ i < n, |v i| ≤ most) →
    Runs n hidden score v p w total plain share out →
    |plain| < 65000 ∧ |out - right n hidden score v| ≤ most / 25 + 1 / 8192
