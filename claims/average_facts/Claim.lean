import Model.Rounding

open ComputeProofs Rounding Finset

/-- Facts about exact numbers that ranges don't show, for any programs `w` (weights), `v` (values) and `s` (scores):
1. a sum of numbers that are never below 0 is at least as large as the smallest one can be
2. a score minus the largest score is never above 0
3. `e ^ (score - largest score)` adds up to at least 1
4. a weight divided by the sum of all weights is at most 1
5. an average, where the weights are never below 0, is no further from 0 than the values can be. The sum of the
   weights may be divided by at the end, or for each weight.
5 also holds for `size`, which counts as if nothing cancelled. -/
def Claim : Prop :=
  ∀ (g : Given) (loop : ℕ) (at_ : ℕ → ℕ) (w v s : Program) (a b : Limits), 0 < g.count loop →
    let n := g.count loop
    let step := fun i => Function.update at_ loop i
    (∀ i < n, Fits g w (step i)) → limits w = some a → 0 ≤ a.lo →
    (∀ i < n, Fits g v (step i)) → limits v = some b →
    (a.lo : ℝ) ≤ ∑ i ∈ range n, exact g w (step i) ∧
    (∀ i < n, exact g s (step i) - ⨆ j : Fin n, exact g s (Function.update (step i) loop j) ≤ 0) ∧
    1 ≤ ∑ i ∈ range n, Real.exp (exact g s (step i) - ⨆ j : Fin n, exact g s (Function.update (step i) loop j)) ∧
    (∀ i < n, 0 ≤ exact g w (step i) / ∑ j ∈ range n, exact g w (Function.update (step i) loop j) ∧
      exact g w (step i) / ∑ j ∈ range n, exact g w (Function.update (step i) loop j) ≤ 1) ∧
    |(∑ i ∈ range n, exact g w (step i) * exact g v (step i)) / ∑ i ∈ range n, exact g w (step i)| ≤ b.size ∧
    |∑ i ∈ range n, exact g w (step i) / (∑ j ∈ range n, exact g w (Function.update (step i) loop j)) * exact g v (step i)|
      ≤ b.size ∧
    (a.plain = true →
      (∀ i < n, size g w (step i) / |∑ j ∈ range n, exact g w (Function.update (step i) loop j)| ≤ 1) ∧
      (∑ i ∈ range n, size g w (step i) * size g v (step i)) / |∑ i ∈ range n, exact g w (step i)| ≤ b.size ∧
      ∑ i ∈ range n, size g w (step i) / |∑ j ∈ range n, exact g w (Function.update (step i) loop j)| * size g v (step i)
        ≤ b.size)
