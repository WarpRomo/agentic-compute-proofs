import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Matrix.Mul

/-!
# Softmax attention with a guessed maximum

Agentic-kernels' `flash-attention/kernels/nvidia/v3_less_waiting.cu`. The kernel measures scores
against a reference instead of the true maximum, and moves the reference only when numbers get too
large. Here the reference of every step is given, so this covers any rule for choosing it.
-/

namespace ComputeProofs.Reference

variable {d : Type*}

/-- One key for one query: is it visible, its score, and its value. -/
structure Key (d : Type*) where
  visible : Bool
  score : ℝ
  value : d → ℝ

/-- `2 ^ (score - reference)`, or 0 for a hidden key. -/
noncomputable def weight (reference : ℝ) (k : Key d) : ℝ :=
  if k.visible then 2 ^ (k.score - reference) else 0

/-- What the kernel keeps: the reference, the sum of weights, the sum of weight times value. -/
structure Kept (d : Type*) where
  reference : ℝ
  total : ℝ
  out : d → ℝ

/-- One step: move to a new reference, scale what was kept, and add a block of keys. -/
noncomputable def step (r : Kept d) (block : ℝ × List (Key d)) : Kept d :=
  let shrink : ℝ := 2 ^ (r.reference - block.1)
  { reference := block.1
    total := r.total * shrink + (block.2.map (weight block.1)).sum
    out := shrink • r.out + (block.2.map fun k => weight block.1 k • k.value).sum }

/-- All blocks, each with the reference used for it. `start` is the first reference. -/
noncomputable def kernel (start : ℝ) (blocks : List (ℝ × List (Key d))) : Kept d :=
  blocks.foldl step ⟨start, 0, 0⟩

/-- Every key of every block, in order. -/
def keys (blocks : List (ℝ × List (Key d))) : List (Key d) := (blocks.map (·.2)).flatten

/-- Softmax attention done at once: the sums of `2 ^ score` and of `2 ^ score * value`. -/
noncomputable def exactTotal (ks : List (Key d)) : ℝ := (ks.map (weight 0)).sum
noncomputable def exactOut (ks : List (Key d)) : d → ℝ := (ks.map fun k => weight 0 k • k.value).sum

end ComputeProofs.Reference
