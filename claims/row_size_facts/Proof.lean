import Claim
import Model.Tools

open ComputeProofs Rounding Program Finset

/-- The facts about plain numbers. -/
theorem facts (n : ℕ) (hn : 0 < n) (X : ℕ → ℝ) (l L : ℝ) (hl : 0 < l)
    (hL : L = max (⨆ j : Fin n, |X j|) l) :
    0 < L ∧ l ≤ L ∧ (∀ i < n, |X i| ≤ L) ∧
    1 / (n : ℝ) ≤ (∑ i ∈ range n, (X i / L) ^ 2) / n + (l / L) ^ 2 ∧
    (∑ i ∈ range n, (X i / L) ^ 2) / n + (l / L) ^ 2 ≤ 2 ∧
    L * √((∑ i ∈ range n, (X i / L) ^ 2) / n + (l / L) ^ 2) = √((∑ i ∈ range n, X i ^ 2) / n + l ^ 2) := by
  have hlL : l ≤ L := hL ▸ le_max_right _ _
  have hpos : 0 < L := hl.trans_le hlL
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hX : ∀ i < n, |X i| ≤ L := fun i hi => by
    rw [hL]
    exact (le_ciSup (f := fun j : Fin n => |X j|) (Set.finite_range _).bddAbove ⟨i, hi⟩).trans (le_max_left _ _)
  have hsq : ∀ i < n, (X i / L) ^ 2 ≤ 1 := fun i hi => by
    rw [sq_le_one_iff_abs_le_one, abs_div, abs_of_pos hpos]
    exact (div_le_one hpos).2 (hX i hi)
  have hr : (l / L) ^ 2 ≤ 1 := by
    rw [sq_le_one_iff_abs_le_one, abs_div, abs_of_pos hpos, abs_of_pos hl]
    exact (div_le_one hpos).2 hlL
  have hS0 : 0 ≤ ∑ i ∈ range n, (X i / L) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  refine ⟨hpos, hlL, hX, ?_, ?_, ?_⟩
  · rcases le_total (⨆ j : Fin n, |X j|) l with h | h
    · rw [max_eq_right h] at hL
      have h1 : 1 / (n : ℝ) ≤ 1 := (div_le_one hn').2 (by exact_mod_cast hn)
      have h2 : (l / L) ^ 2 = 1 := by rw [hL, div_self hl.ne', one_pow]
      have h3 := div_nonneg hS0 hn'.le
      linarith
    · rw [max_eq_left h] at hL
      have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
      obtain ⟨j, hj⟩ := exists_eq_ciSup_of_finite (f := fun j : Fin n => |X j|)
      have h2 : (X j / L) ^ 2 = 1 := by
        rw [← sq_abs, abs_div, abs_of_pos hpos, hL, ← hj, div_self, one_pow]
        have : |X j| = L := by rw [hL]; exact hj
        simp only [this]; exact hpos.ne'
      have h1 : 1 ≤ ∑ i ∈ range n, (X i / L) ^ 2 := by
        rw [← h2]
        exact single_le_sum (f := fun i => (X i / L) ^ 2) (fun _ _ => sq_nonneg _) (mem_range.2 j.2)
      have h3 := div_le_div_of_nonneg_right h1 hn'.le
      have h4 := sq_nonneg (l / L)
      linarith
  · have h1 : ∑ i ∈ range n, (X i / L) ^ 2 ≤ n := by
      simpa using sum_le_sum fun i hi => hsq i (mem_range.1 hi)
    have h2 := (div_le_one hn').2 h1
    linarith
  · have h : (∑ i ∈ range n, X i ^ 2) / n + l ^ 2
        = L ^ 2 * ((∑ i ∈ range n, (X i / L) ^ 2) / n + (l / L) ^ 2) := by
      simp only [div_pow, ← sum_div]
      field_simp
    rw [h, Real.sqrt_mul (sq_nonneg L), Real.sqrt_sq hpos.le]

theorem proof : Claim := by
  intro r s loop n deep least x g at_ hn hc hl hx _
  have hl' : (0 : ℝ) < least := by exact_mod_cast hl
  obtain ⟨hpos, hlL, hX, h1, h2, h3⟩ :=
    facts n hn (fun i => exact g x (Function.update at_ loop i)) least _ hl' rfl
  have hc' : 0 < g.count loop := hc ▸ hn
  subst hc
  constructor
  · simp only [scaledRowSize, Fits, exact, size, Function.update_idem]
    generalize hL : max (⨆ j : Fin (g.count loop), |exact g x (Function.update at_ loop j)|) (least : ℝ) = L at *
    have a1 : ∀ i < g.count loop, |exact g x (Function.update at_ loop i) / L| ≤ 1 := fun i hi => by
      rw [abs_div, abs_of_pos hpos]; exact (div_le_one hpos).2 (hX i hi)
    have a2 : (least : ℝ) / L ≤ 1 := (div_le_one hpos).2 hlL
    have a3 : 0 ≤ (least : ℝ) / L := by positivity
    have a4 : ∀ y : ℝ, |y| / |L| = |y / L| := fun y => (abs_div _ _).symm
    push_cast
    simp only [a4, sq_abs, Nat.abs_cast]
    have a5 : |(least : ℝ) / L| ≤ 1 := by rwa [abs_of_nonneg a3]
    have a6 := fun i hi => abs_le.1 (a1 i hi)
    simp_all
  · simp only [scaledRowSize, rowSize, exact, Function.update_idem]
    push_cast
    exact h3
