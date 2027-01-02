import Claim
import Model.Tools

open ComputeProofs Blocks Masked SkipBlocks

/-- 2 groups of 2 blocks with 2 lanes each: loop 0 goes over the groups, loop 1 over the blocks in one, loop 2 over the lanes. -/
def loops : Loops where
  group := 0
  groups := 2
  inner := 1
  inners := 2
  block := [2]
  lanes := 2
  lane n _ := n
  rest := ⟨fun _ => 0, fun _ => 0⟩
  different := by decide

/-- Keys have the numbers 4 * group + 2 * block + lane, from 0 to 7. Only 0, 1 and 2 are visible. -/
def mask : Mask :=
  .less (.add (.mul (.loop 0 2) (.num 4)) (.add (.mul (.loop 1 2) (.num 2)) (.loop 2 2))) (.num 3)

/-- There is no infinity or NaN. -/
def memory (_ : String) (_ : ℤ) : Bool := false

/-- Scores are 0 and values are 1. Before the exp the score is doubled. -/
noncomputable def key (g i n : ℕ) : Key Num :=
  ⟨!mask.holds memory (loops.spot g i n), .real 0, [.mul (.real 2)], [.mul (.real 1)]⟩

theorem fine : ∀ g < loops.groups, ∀ i < loops.inners, ∀ n < loops.lanes,
    mask.fine (loops.spot g i n) ∧ (key g i n).hidden = !mask.holds memory (loops.spot g i n) := by
  intro g hg i hi n hn
  refine ⟨?_, rfl⟩
  have hg : g < 2 := hg
  have hi : i < 2 := hi
  have hn : n < 2 := hn
  simp [mask, Mask.fine, Place.fine, Loops.spot, loops]
  omega

theorem fine_steps : ∀ g < loops.groups, ∀ i < loops.inners, ∀ n < loops.lanes, (key g i n).hidden →
    (∀ s ∈ (key g i n).before, exact.fineBefore s) ∧ ∀ s ∈ (key g i n).after, exact.fineAfter s := by
  intros
  simp [key, Chip.fineBefore, Chip.fineAfter, exact, Num.finite]

theorem start_real : exact.start = .real 0 := rfl
theorem minusInf_num : exact.minusInf = .minusInf := rfl
theorem add_real (a b : ℝ) : exact.add (.real a) (.real b) = .real (a + b) := rfl
theorem mul_real (a b : ℝ) : exact.mul (.real a) (.real b) = .real (a * b) := rfl
theorem exp_real (a : ℝ) : exact.exp (.real a) = .real (Real.exp a) := rfl
theorem exp_hidden : exact.exp .minusInf = .real 0 := rfl
theorem hidden_times_2 : exact.mul .minusInf (.real 2) = .minusInf := exact.minusInf_mul (show (0 : ℝ) < 2 by norm_num)

theorem term_key (g i n : ℕ) : exact.term (key g i n) = .real (if mask.holds memory (loops.spot g i n) then 1 else 0) := by
  cases h : mask.holds memory (loops.spot g i n) <;>
    simp [Chip.term, Chip.score, Chip.step, key, h, minusInf_num, hidden_times_2, exp_hidden, mul_real, exp_real]

/-- The keys' terms, whatever blocks run. -/
theorem sum_walk (runs : ℕ → ℕ → Bool) : exact.sum (loops.walk runs key) =
    ((loops.walk runs fun g i n => Num.real (if mask.holds memory (loops.spot g i n) then 1 else 0)).foldl exact.add
      (.real 0)) := by
  unfold Chip.sum Loops.walk
  simp only [List.map_flatMap, start_real]
  congr 1
  refine List.flatMap_congr fun g _ => List.flatMap_congr fun i _ => ?_
  split <;> simp [term_key]

theorem mask_at (g i n : ℕ) : mask.holds memory (loops.spot g i n) = decide (4 * g + 2 * i + n < 3) := by
  simp [mask, Mask.holds, Place.value, Loops.spot, loops]
  omega

theorem sum_all : exact.sum (loops.walk (fun _ _ => true) key) = .real 3 := by
  rw [sum_walk]
  simp only [mask_at]
  norm_num [Loops.walk, loops, List.range_succ, add_real]

/-- With exact numbers and 8 keys: key 3 is hidden in a group that runs, and the whole second group is skipped. All
conditions hold, also those of the sum, and the sum is 3. -/
theorem not_empty :
    (∀ g < loops.groups, ∀ i < loops.inners, ∀ n < loops.lanes,
      mask.fine (loops.spot g i n) ∧ (key g i n).hidden = !mask.holds memory (loops.spot g i n)) ∧
    (memory "odd" 0 = false ∧ ∀ g < loops.groups, ∀ i < loops.inners, ∀ n < loops.lanes, (key g i n).hidden →
      (∀ s ∈ (key g i n).before, exact.fineBefore s) ∧ ∀ s ∈ (key g i n).after, exact.fineAfter s) ∧
    (key 0 1 1).hidden = true ∧
    loops.needed memory mask 0 = true ∧ loops.needed memory mask 1 = false ∧
    loops.needed memory (.or mask (.memory "odd" (.num 0))) 0 = true ∧
    loops.needed memory (.or mask (.memory "odd" (.num 0))) 1 = false ∧
    exact.sum (loops.walk (fun _ _ => true) key) = .real 3 :=
  ⟨fine, ⟨rfl, fine_steps⟩, by decide, by decide, by decide, by decide, by decide, sum_all⟩

/-- Wrong: the formula forgets the loop over the blocks of a group, so it only looks at the first block. -/
def wrongNeeded (l : Loops) (memory : String → ℤ → Bool) (m : Mask) (g : ℕ) : Bool :=
  (possible l.block true m).holds memory (l.outside g)

def WrongClaim : Prop :=
  ∀ {F : Type} (c : Chip F) (memory : String → ℤ → Bool) (l : Loops) (mask : Mask)
    (key : ℕ → ℕ → ℕ → Key F),
    (∀ g < l.groups, ∀ i < l.inners, ∀ n < l.lanes,
      mask.fine (l.spot g i n) ∧ (key g i n).hidden = !mask.holds memory (l.spot g i n)) →
    ((∀ g < l.groups, ∀ i < l.inners, ∀ n < l.lanes, (key g i n).hidden →
        ∀ s ∈ (key g i n).before, c.fineBefore s) →
      c.maximum (l.walk (fun g _ => wrongNeeded l memory mask g) key) =
        c.maximum (l.walk (fun _ _ => true) key)) ∧
    ((memory "odd" 0 = false → ∀ g < l.groups, ∀ i < l.inners, ∀ n < l.lanes, (key g i n).hidden →
        (∀ s ∈ (key g i n).before, c.fineBefore s) ∧ ∀ s ∈ (key g i n).after, c.fineAfter s) →
      c.sum (l.walk (fun g _ => wrongNeeded l memory (.or mask (.memory "odd" (.num 0))) g) key) =
        c.sum (l.walk (fun _ _ => true) key))

/-- Only the second block of a group is visible. -/
def lateMask : Mask := .not (.less (.loop 1 2) (.num 1))

noncomputable def lateKey (g i n : ℕ) : Key Num := ⟨!lateMask.holds memory (loops.spot g i n), .real 0, [], []⟩

/-- If only the second block of every group is visible, everything is skipped, and the maximum is minus infinity, not 0. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  have h := (h exact memory loops lateMask lateKey (by
    intro g _ i hi n _
    have hi : i < 2 := hi
    refine ⟨?_, rfl⟩
    simp [lateMask, Mask.fine, Place.fine, Loops.spot, loops]
    omega)).1 (by simp [lateKey])
  have skipped : ∀ g, wrongNeeded loops memory lateMask g = false := fun _ => rfl
  have e (g i n : ℕ) : exact.score (lateKey g i n) = if i = 0 then .minusInf else .real 0 := by
    by_cases h : i = 0 <;> simp [lateKey, lateMask, Mask.holds, Place.value, Loops.spot, loops, Chip.score, h, minusInf_num]
  have a : exact.less .minusInf (.real 0) := trivial
  have b : ¬ exact.less .minusInf .minusInf := id
  have d : ¬ exact.less (.real 0) .minusInf := id
  have r : ¬ exact.less (.real 0) (.real 0) := lt_irrefl (0 : ℝ)
  simp only [skipped] at h
  simp [Chip.maximum, Chip.max, Loops.walk, loops, List.range_succ, e, a, b, d, r, minusInf_num] at h
