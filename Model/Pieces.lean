import Model.Softmax

/-! Softmax attention piece by piece, with a running maximum and running sums. -/

open Finset

namespace ComputeProofs

/-- One key as one query sees it: its score and its value. -/
abbrev Key (d : Type*) := WithBot ℝ × (d → ℝ)

/-- What a kernel keeps between pieces. -/
structure Running (d : Type*) where
  /-- the largest score so far, minus infinity if there was none -/
  top : WithBot ℝ
  /-- the sum of `e ^ (score - top)` -/
  sum : ℝ
  /-- the sum of `e ^ (score - top) * value` -/
  out : d → ℝ

variable {d : Type*}

/-- `e ^ (score - top)`, and 0 for a masked key. If `top` is minus infinity then so are all scores,
and a kernel has to take care not to work out infinity - infinity. We say 0. -/
noncomputable def against (top : WithBot ℝ) (score : WithBot ℝ) : ℝ := weight score / weight top

/-- The largest score of a piece. -/
def topOf (piece : List (Key d)) : WithBot ℝ := piece.foldr (fun key top => max key.1 top) ⊥

/-- Take in one piece: find the new top, scale the old sums down to it, and add the piece. -/
noncomputable def step (r : Running d) (piece : List (Key d)) : Running d :=
  let top := max r.top (topOf piece)
  { top := top
    sum := r.sum * against top r.top + (piece.map fun key => against top key.1).sum
    out := against top r.top • r.out + (piece.map fun key => against top key.1 • key.2).sum }

/-- Go through all pieces, starting with nothing, and divide once at the end. -/
noncomputable def running (pieces : List (List (Key d))) : Running d :=
  pieces.foldl step ⟨⊥, 0, 0⟩

/-- All at once: the sum of `e ^ score`. -/
noncomputable def totalOf (keys : List (Key d)) : ℝ := (keys.map fun key => weight key.1).sum

/-- All at once: the sum of `e ^ score * value`. -/
noncomputable def weightedOf (keys : List (Key d)) : d → ℝ :=
  (keys.map fun key => weight key.1 • key.2).sum

end ComputeProofs
