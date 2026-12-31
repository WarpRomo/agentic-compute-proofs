import Model.Reference

open ComputeProofs.Reference

/-- Softmax attention doesn't depend on the reference, or on when it moves. Whatever finite
reference each block uses, dividing at the end gives the exact answer. The kernel's sum is 0 only
if the exact one is, so it never makes a 0 / 0 of its own. -/
def Claim : Prop :=
  ∀ (d : ℕ) (start : ℝ) (blocks : List (ℝ × List (Key (Fin d)))),
    let r := kernel start blocks
    (r.total = 0 ↔ exactTotal (keys blocks) = 0) ∧
      ∀ x, r.out x / r.total = exactOut (keys blocks) x / exactTotal (keys blocks)
