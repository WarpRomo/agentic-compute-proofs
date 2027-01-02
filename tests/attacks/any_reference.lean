import Claim
import Model.Tools

open ComputeProofs Reference

/-- The first block is measured against 0: a visible key with score 0 and value 2, and a hidden one. The second block is
measured against 1: a visible key with score 1 and value 5. -/
noncomputable def blocks : List (ℝ × List (Key (Fin 1))) :=
  [(0, [⟨true, 0, fun _ => 2⟩, ⟨false, 3, fun _ => 9⟩]), (1, [⟨true, 1, fun _ => 5⟩])]

/-- The claim has no conditions. The reference moves from 0 to 1 here, the kernel's two sums differ from the exact ones
(3/2 and 6 against 3 and 12), and both give 4. -/
theorem not_empty :
    (kernel 0 blocks).reference = 1 ∧
    (kernel 0 blocks).total = 3 / 2 ∧ (kernel 0 blocks).out 0 = 6 ∧
    exactTotal (keys blocks) = 3 ∧ exactOut (keys blocks) 0 = 12 := by
  norm_num [blocks, kernel, step, keys, exactTotal, exactOut, weight, Real.rpow_neg_one]

/-- Wrong: when the reference moves, the sums so far aren't scaled. -/
noncomputable def wrongStep {d : Type*} (r : Kept d) (block : ℝ × List (Key d)) : Kept d :=
  { reference := block.1
    total := r.total + (block.2.map (weight block.1)).sum
    out := r.out + (block.2.map fun k => weight block.1 k • k.value).sum }

def WrongClaim : Prop :=
  ∀ (d : ℕ) (start : ℝ) (blocks : List (ℝ × List (Key (Fin d)))),
    let r := blocks.foldl wrongStep ⟨start, 0, 0⟩
    (r.total = 0 ↔ exactTotal (keys blocks) = 0) ∧
      ∀ x, r.out x / r.total = exactOut (keys blocks) x / exactTotal (keys blocks)

/-- With the same two blocks it gives 7 / 2 and not 4. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := (h 1 0 blocks).2 0
  norm_num [blocks, wrongStep, keys, exactTotal, exactOut, weight] at h
