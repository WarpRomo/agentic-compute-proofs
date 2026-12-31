import Model.Blocks
import Model.Masked

/-!
# Skipping whole blocks of a sum, as the pass `skip_masked` does

One thread adds up numbers block by block. Blocks go in groups of `inner` (2 in the pass), and in
each block it goes through a few lanes. Before a block, a formula says if anything in it is needed.
If not, the block is skipped.
-/

namespace ComputeProofs.SkipBlocks
open Blocks Masked

/-- The loops of one thread. Loops that aren't named here stay at one step, as `rest` says. -/
structure Loops where
  /-- the loop over groups of blocks, and how many there are -/
  group : ℕ
  groups : ℕ
  /-- the loop over the blocks in a group, and how many there are -/
  inner : ℕ
  inners : ℕ
  /-- the loops inside a block, how many lanes that makes, and where each lane is -/
  block : List ℕ
  lanes : ℕ
  lane : ℕ → ℕ → ℤ
  rest : Spot
  different : group ≠ inner ∧ group ∉ block ∧ inner ∉ block

/-- Before a block starts, only this much is known. -/
def Loops.outside (l : Loops) (g : ℕ) : Spot :=
  { l.rest with loop := fun id => if id = l.group then g else l.rest.loop id }

/-- Where one lane is. -/
def Loops.spot (l : Loops) (g i n : ℕ) : Spot :=
  { l.rest with
    loop := fun id =>
      if id = l.group then g else if id = l.inner then i
      else if l.block.contains id then l.lane n id else l.rest.loop id }

/-- All keys of the row, in the order in which the thread meets them. `runs g i` says if block `i`
of group `g` runs. -/
def Loops.walk {α : Type} (l : Loops) (runs : ℕ → ℕ → Bool) (key : ℕ → ℕ → ℕ → α) : List α :=
  (List.range l.groups).flatMap fun g =>
    (List.range l.inners).flatMap fun i =>
      if runs g i then (List.range l.lanes).map (key g i) else []

/-- With `inner` among the loops inside the block, the formula can't depend on it: a group is needed
as a whole. This is what the pass does: the loop over the blocks of a group has length 2 or 0. -/
def Loops.needed (l : Loops) (memory : String → ℤ → Bool) (m : Mask) (g : ℕ) : Bool :=
  (possible (l.inner :: l.block) true m).holds memory (l.outside g)

end ComputeProofs.SkipBlocks
