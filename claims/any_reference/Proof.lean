import Claim
import Model.Tools

open ComputeProofs ComputeProofs.Reference

theorem weight_eq {d : Type*} (c : ℝ) (k : Key d) :
    weight c k = (2 : ℝ) ^ (-c) * weight 0 k := by
  unfold weight
  split
  · rw [← Real.rpow_add (by norm_num)]
    congr 1
    ring
  · simp

theorem total_block {d : Type*} (c : ℝ) (ks : List (Key d)) :
    (ks.map (weight c)).sum = (2 : ℝ) ^ (-c) * exactTotal ks := by
  unfold exactTotal
  induction ks with
  | nil => simp
  | cons k ks ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih, weight_eq c k, mul_add]

theorem out_block {d : Type*} (c : ℝ) (ks : List (Key d)) :
    (ks.map fun k => weight c k • k.value).sum = (2 : ℝ) ^ (-c) • exactOut ks := by
  unfold exactOut
  induction ks with
  | nil => simp
  | cons k ks ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih, weight_eq c k, smul_add, smul_smul]

/-- What is kept is always the exact sum, scaled by `2 ^ (-reference)`. -/
theorem kept {d : Type*} (start : ℝ) (blocks : List (ℝ × List (Key d))) :
    (kernel start blocks).total =
        (2 : ℝ) ^ (-(kernel start blocks).reference) * exactTotal (keys blocks) ∧
      (kernel start blocks).out =
        (2 : ℝ) ^ (-(kernel start blocks).reference) • exactOut (keys blocks) := by
  induction blocks using List.reverseRecOn with
  | nil => simp [kernel, keys, exactTotal, exactOut]
  | append_singleton bs b ih =>
    obtain ⟨h1, h2⟩ := ih
    have hk : kernel start (bs ++ [b]) = step (kernel start bs) b := by
      simp [kernel, List.foldl_append]
    have ht : exactTotal (keys (bs ++ [b])) = exactTotal (keys bs) + exactTotal b.2 := by
      simp [keys, exactTotal]
    have ho : exactOut (keys (bs ++ [b])) = exactOut (keys bs) + exactOut b.2 := by
      simp [keys, exactOut]
    have hp : (2 : ℝ) ^ ((kernel start bs).reference - b.1) *
        (2 : ℝ) ^ (-(kernel start bs).reference) = (2 : ℝ) ^ (-b.1) := by
      rw [← Real.rpow_add (by norm_num)]
      congr 1
      ring
    rw [hk, ht, ho]
    constructor
    · simp only [step]
      rw [total_block, h1, ← hp]
      ring
    · simp only [step]
      rw [out_block, h2, smul_smul, hp, smul_add]

theorem proof : Claim := by
  intro d start blocks
  obtain ⟨h1, h2⟩ := kept start blocks
  have hc : (2 : ℝ) ^ (-(kernel start blocks).reference) ≠ 0 :=
    (Real.rpow_pos_of_pos (by norm_num) _).ne'
  refine ⟨?_, fun x => ?_⟩
  · rw [h1]
    simp [hc]
  · rw [h1, h2, Pi.smul_apply, smul_eq_mul, mul_div_mul_left _ _ hc]
