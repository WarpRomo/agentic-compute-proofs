import Claim
import Model.Tools

open ComputeProofs Blocks

/-- A word may only look at itself and at earlier words: 4 * loop 2 + loop 1 < loop 0 + 1. Loop 0 is the word that asks,
of 8. Loop 2 is the block of keys, of 2, and loop 1 is the key inside the block, of 4. -/
def mask : Mask := .less (.add (.mul (.loop 2 2) (.num 4)) (.loop 1 4)) (.add (.loop 0 8) (.num 1))

/-- Word 2 asks. This says which block of keys, and which key in it. -/
def spot (block key : ℤ) : Spot := ⟨fun i => if i = 0 then 2 else if i = 1 then key else block, fun _ => 0⟩

def memory (_ : String) (_ : ℤ) : Bool := true

/-- Word 2 asks. Key 3 in the second block meets all conditions, and the whole second block is found to be hidden. The
first block isn't, though one of its keys is hidden. -/
theorem not_empty :
    (∀ i, i ∉ [1] → (spot 1 3).loop i = (spot 1 0).loop i) ∧ (spot 1 3).unknown = (spot 1 0).unknown ∧
    mask.fine (spot 1 3) ∧
    (possible [1] true mask).holds memory (spot 1 0) = false ∧
    (possible [1] true mask).holds memory (spot 0 0) = true ∧
    mask.holds memory (spot 0 2) = true ∧ mask.holds memory (spot 0 3) = false := by
  refine ⟨?_, rfl, ?_, by decide, by decide, by decide, by decide⟩
  · intro i h
    have h : i ≠ 1 := by simpa using h
    simp [spot, h]
  · simp [mask, Mask.fine, Place.fine, spot]

/-- Wrong: the formula forgets the first loop of the block, as if the block were a single key. -/
def WrongClaim : Prop :=
  ∀ (memory : String → ℤ → Bool) (block : List ℕ) (want : Bool) (m : Mask) (outside inside : Spot),
    (∀ i, i ∉ block → inside.loop i = outside.loop i) → inside.unknown = outside.unknown →
    m.fine inside →
    (possible block.tail want m).holds memory outside = false → m.holds memory inside ≠ want

/-- Word 2 asks which keys of the first block are hidden. Key 0 isn't, so it says none is, but key 3 is. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  refine h memory [1] false mask (spot 0 0) (spot 0 3) ?_ rfl ?_ (by decide) (by decide)
  · intro i h
    have h : i ≠ 1 := by simpa using h
    simp [spot, h]
  · simp [mask, Mask.fine, Place.fine, spot]

/-- Without "every loop is at one of its steps" it's false: the formula trusts that key 7 isn't in a block of 4. -/
theorem condition_needed : ¬ ∀ (memory : String → ℤ → Bool) (block : List ℕ) (want : Bool) (m : Mask) (outside inside : Spot),
    (∀ i, i ∉ block → inside.loop i = outside.loop i) → inside.unknown = outside.unknown →
    (possible block want m).holds memory outside = false → m.holds memory inside ≠ want := by
  intro h
  refine h memory [1] true (.less (.num 5) (.loop 1 4)) (spot 0 0) (spot 0 7) ?_ rfl (by decide) (by decide)
  intro i h
  have h : i ≠ 1 := by simpa using h
  simp [spot, h]
