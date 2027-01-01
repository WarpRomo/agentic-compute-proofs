import Claim
import Model.Tools

open ComputeProofs Asked

abbrev I := Ieee ℝ

theorem mul_def' (a b : I) : a * b = Ieee.mul a b := rfl
theorem div_def' (a b : I) : a / b = Ieee.div a b := rfl
theorem add_def' (a b : I) : a + b = Ieee.add a b := rfl
theorem sub_def' (a b : I) : a - b = Ieee.add a (Ieee.neg b) := rfl
theorem rat_def' (q : ℚ) : (Calc.rat q : I) = Ieee.real (q : ℝ) := rfl
theorem exp_def' (a : I) : Calc.exp a = Ieee.exp a := rfl
theorem less_def' (a b : I) : Calc.less a b = Ieee.less a b := rfl
theorem abs_def' (a : I) : Calc.abs a = Ieee.abs a := rfl
theorem equal_def' (a b : I) : Calc.equal a b = Ieee.equal a b := rfl

theorem finiteWith_fin (m : Bool) (x : ℝ) :
    (Ieee.finiteWith m x).finite = true ∧ (Ieee.finiteWith m x).val = x := by
  unfold Ieee.finiteWith
  split_ifs with h1 h2 <;> simp [Ieee.finite, Ieee.val, h1]

theorem finiteWith_false (x : ℝ) : Ieee.finiteWith false x = Ieee.real x := by
  unfold Ieee.finiteWith
  split_ifs with h1 h2 <;> simp_all

theorem mul_fin {a b : I} (ha : a.finite = true) (hb : b.finite = true) :
    (a * b).finite = true ∧ (a * b).val = a.val * b.val := by
  rw [mul_def']
  cases a <;> cases b <;> simp [Ieee.finite] at ha hb <;> exact finiteWith_fin _ _

theorem div_fin {a b : I} (ha : a.finite = true) (hb : b.finite = true) (h0 : b.val ≠ 0) :
    (a / b).finite = true ∧ (a / b).val = a.val / b.val := by
  rw [div_def']
  cases a <;> cases b <;> simp [Ieee.finite] at ha hb <;>
    simp only [Ieee.div, ite_eq_right h0] <;> exact finiteWith_fin _ _

theorem mul_real {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    (Ieee.real a : I) * Ieee.real b = Ieee.real (a * b) := by
  rw [mul_def']
  simp only [Ieee.mul, Ieee.minus, Ieee.val, not_lt.mpr ha, not_lt.mpr hb, decide_false,
    Bool.xor_false]
  exact finiteWith_false _

theorem div_real {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) :
    (Ieee.real a : I) / Ieee.real b = Ieee.real (a / b) := by
  rw [div_def']
  simp only [Ieee.div, Ieee.minus, Ieee.val, not_lt.mpr ha, not_lt.mpr hb.le, decide_false,
    Bool.xor_false, ite_eq_right hb.ne']
  exact finiteWith_false _

/-! sums -/
theorem sum_succ' (n : ℕ) (f : ℕ → I) : sum (n+1) f = sum n f + f n := by
  simp [sum, List.range_succ]

theorem sum_fin (n : ℕ) (f : ℕ → I) (h : ∀ i < n, (f i).finite = true) :
    sum n f = Ieee.real (∑ i ∈ Finset.range n, (f i).val) := by
  induction n with
  | zero => simp [sum, rat_def']
  | succ n ih =>
    rw [sum_succ', ih fun i hi => h i (by omega), Finset.sum_range_succ, add_def']
    have := h n (by omega)
    revert this
    cases f n <;> simp [Ieee.finite, Ieee.add, Ieee.val]

theorem sum_real (n : ℕ) (f : ℕ → I) (g : ℕ → ℝ) (h : ∀ i < n, f i = Ieee.real (g i)) :
    sum n f = Ieee.real (∑ i ∈ Finset.range n, g i) := by
  rw [sum_fin n f fun i hi => by rw [h i hi]; rfl]
  congr 1
  exact Finset.sum_congr rfl fun i hi => by rw [h i (Finset.mem_range.mp hi)]; rfl

theorem sum_nan (n : ℕ) (f : ℕ → I) (h : ∃ i < n, f i = Ieee.nan) : sum n f = Ieee.nan := by
  induction n with
  | zero => obtain ⟨i, hi, _⟩ := h; omega
  | succ n ih =>
    obtain ⟨i, hi, hf⟩ := h
    rw [sum_succ', add_def']
    by_cases hin : i = n
    · subst hin; rw [hf]; cases sum i f <;> rfl
    · rw [ih ⟨i, by omega, hf⟩]; rfl

/-- Both finite, or the same. -/
def Kin (a b : I) : Prop := (a.finite = true ∧ b.finite = true) ∨ a = b

theorem sum_kin (n : ℕ) (f g : ℕ → I) (h : ∀ i < n, Kin (f i) (g i)) :
    Kin (sum n f) (sum n g) := by
  induction n with
  | zero => right; rfl
  | succ n ih =>
    rw [sum_succ', sum_succ', add_def', add_def']
    have h1 := ih fun i hi => h i (by omega)
    have h2 := h n (by omega)
    revert h1 h2
    generalize sum n f = a
    generalize sum n g = b
    generalize f n = c
    generalize g n = d
    intro h1 h2
    cases a <;> cases b <;> simp [Kin, Ieee.finite] at h1 <;>
      cases c <;> cases d <;> simp [Kin, Ieee.finite] at h2 <;>
      simp [Kin, Ieee.finite, Ieee.add]

theorem sum_notfin (n : ℕ) (f : ℕ → I) (h : ∃ i < n, (f i).finite = false) :
    (sum n f).finite = false := by
  induction n with
  | zero => obtain ⟨i, hi, _⟩ := h; omega
  | succ n ih =>
    obtain ⟨i, hi, hf⟩ := h
    rw [sum_succ', add_def']
    by_cases hin : i = n
    · subst hin; revert hf; cases sum i f <;> cases f i <;> simp [Ieee.finite, Ieee.add]
    · have := ih ⟨i, by omega, hf⟩
      revert this; cases sum n f <;> cases f n <;> simp [Ieee.finite, Ieee.add]

/-! the largest -/
def Low (a : I) : Prop := a.finite = true ∨ a = Ieee.minusInf

theorem larger_cases (t x : I) :
    (larger t x = t ∨ larger t x = x) ∧
    ((larger t x).finite = true → Low t ∧ Low x) ∧
    (larger t x = Ieee.minusInf → t = Ieee.minusInf ∧ x = Ieee.minusInf) := by
  have h1 : larger t x = t ∨ larger t x = x := by
    unfold larger; split_ifs <;> simp
  refine ⟨h1, ?_, ?_⟩
  · unfold larger isNaN
    simp only [equal_def', less_def', Low]
    cases t <;> cases x <;> simp [Ieee.equal, Ieee.less, Ieee.finite, Ieee.val]
  · intro h
    rcases h1 with e | e
    · have ht : t = Ieee.minusInf := e.symm.trans h
      subst ht
      revert h
      unfold larger isNaN
      simp only [equal_def', less_def']
      cases x <;> simp [Ieee.equal, Ieee.less]
    · have hx : x = Ieee.minusInf := e.symm.trans h
      subst hx
      revert h
      unfold larger isNaN
      simp only [equal_def', less_def']
      cases t <;> simp [Ieee.equal, Ieee.less]

theorem largest_inv (n : ℕ) (f : ℕ → I) :
    (∃ j, (j < n ∨ j = 0) ∧ largest n f = f j) ∧
    ((largest n f).finite = true → ∀ i < n, Low (f i)) ∧
    (largest n f = Ieee.minusInf → ∀ i < n, f i = Ieee.minusInf) := by
  induction n with
  | zero => exact ⟨⟨0, by simp, rfl⟩, by simp, by simp⟩
  | succ n ih =>
    have hs : largest (n+1) f = larger (largest n f) (f n) := by
      simp [largest, List.range_succ]
    obtain ⟨⟨j, hj, hj'⟩, h2, h3⟩ := ih
    obtain ⟨c1, c2, c3⟩ := larger_cases (largest n f) (f n)
    rw [hs]
    refine ⟨?_, ?_, ?_⟩
    · rcases c1 with c | c
      · exact ⟨j, by omega, c.trans hj'⟩
      · exact ⟨n, by omega, c⟩
    · intro h i hi
      obtain ⟨a, b⟩ := c2 h
      by_cases hin : i = n
      · subst hin; exact b
      · rcases a with a | a
        · exact h2 a i (by omega)
        · exact Or.inr (h3 a i (by omega))
    · intro h i hi
      obtain ⟨a, b⟩ := c3 h
      by_cases hin : i = n
      · subst hin; exact b
      · exact h3 a i (by omega)

def Good (n : ℕ) (f : ℕ → I) : Prop := (∀ i < n, Low (f i)) ∧ ∃ i < n, (f i).finite = true

theorem good_fin {n : ℕ} {f : ℕ → I} (hn : 1 ≤ n) (h : Good n f) :
    (largest n f).finite = true := by
  obtain ⟨⟨j, hj, hj'⟩, -, h3⟩ := largest_inv n f
  obtain ⟨h1, i, hi, hf⟩ := h
  rcases h1 j (by omega) with a | a
  · rw [hj']; exact a
  · rw [h3 (hj'.trans a) i hi] at hf; simp [Ieee.finite] at hf

theorem bad_nan {n : ℕ} {f : ℕ → I} (hn : 1 ≤ n) (h : ¬ Good n f) :
    ∃ i < n, Calc.exp (f i - largest n f) = (Ieee.nan : I) := by
  obtain ⟨⟨j, hj, hj'⟩, h2, -⟩ := largest_inv n f
  have hjn : j < n := by omega
  refine ⟨j, hjn, ?_⟩
  have hnf : (f j).finite = false := by
    by_contra hc
    have hc : (f j).finite = true := by simpa using hc
    exact h ⟨h2 (by rw [hj']; exact hc), j, hjn, hc⟩
  rw [hj', exp_def', sub_def']
  revert hnf
  cases f j <;> simp [Ieee.finite, Ieee.neg, Ieee.add, Ieee.exp]

/-- What `exp (x - m)` is for a finite `m`. -/
noncomputable def ex (x : I) (m : ℝ) : ℝ := if x.finite then Real.exp (x.val - m) else 0

theorem exp_low {x m : I} (hx : Low x) (hm : m.finite = true) :
    Calc.exp (x - m) = Ieee.real (ex x m.val) := by
  rw [exp_def', sub_def']
  cases x <;> cases m <;> simp [Low, Ieee.finite] at hx hm <;>
    simp only [Ieee.neg] <;> (try split_ifs) <;>
    simp_all [Ieee.add, Ieee.exp, ex, Ieee.finite, Ieee.val, Functions.exp, sub_eq_add_neg]

theorem half_kind (x : I) : (x * Calc.rat (1/2)).finite = x.finite ∧
    (x * Calc.rat (1/2)).val = x.val / 2 ∧
    (x * Calc.rat (1/2) = Ieee.minusInf ↔ x = Ieee.minusInf) := by
  have hr : (Calc.rat (1/2) : I).finite = true := rfl
  have hv : (Calc.rat (1/2) : I).val = 1/2 := by simp [rat_def', Ieee.val]
  by_cases h : x.finite = true
  · obtain ⟨a, b⟩ := mul_fin h hr
    refine ⟨a.trans h.symm, by rw [b, hv]; ring, ?_⟩
    constructor
    · intro h'; rw [h'] at a; cases a
    · intro h'; rw [h'] at h; cases h
  · rw [mul_def', rat_def']
    cases x <;> simp_all [Ieee.finite, Ieee.mul, Ieee.minus, Ieee.val, Ieee.infWith] <;> norm_num

/-- A weight times something that isn't finite. -/
theorem mul_notfin {w c : ℝ} (hw : 0 ≤ w) (hc : 0 < c) {x : I} (hx : x.finite = false) :
    (Ieee.real w * x).finite = false ∧ Ieee.real w * x = Ieee.real (c * w) * x := by
  have hcw : 0 ≤ c * w := by positivity
  rw [mul_def', mul_def']
  cases x <;> simp_all [Ieee.finite, Ieee.mul, Ieee.minus, Ieee.val, Ieee.infWith, hc.ne'] <;>
    split_ifs <;> simp_all [not_lt.mpr]

theorem notfin_mul {c : ℝ} (hc : 0 < c) {x : I} (hx : x.finite = false) :
    x * Ieee.real c = x := by
  rw [mul_def']
  cases x <;> simp_all [Ieee.finite, Ieee.mul, Ieee.minus, Ieee.val, Ieee.infWith, hc.ne', hc.le]

theorem notfin_div {c : ℝ} (hc : 0 < c) {x : I} (hx : x.finite = false) :
    x / Ieee.real c = x := by
  rw [div_def']
  cases x <;> simp_all [Ieee.finite, Ieee.div, Ieee.minus, Ieee.val, Ieee.infWith, hc.ne', hc.le]

theorem notfin_less {x : I} (hx : x.finite = false) (c : ℚ) :
    Calc.less (Calc.abs x) (Calc.rat c) = false := by
  rw [less_def', abs_def', rat_def']
  cases x <;> simp_all [Ieee.finite, Ieee.abs, Ieee.less]

theorem same_refl (x : I) : Ieee.Same x x := by
  cases x <;> simp [Ieee.Same, Ieee.finite]

theorem same_fin {a b : I} (ha : a.finite = true) (hb : b.finite = true) (h : a.val = b.val) :
    Ieee.Same a b := by
  cases a <;> cases b <;> simp_all [Ieee.Same, Ieee.finite]

theorem clamp_fin {z : I} (hz : z.finite = true) {lo hi : ℚ} (h1 : (lo:ℝ) ≤ z.val)
    (h2 : z.val ≤ (hi:ℝ)) :
    (smaller (larger z (Calc.rat lo)) (Calc.rat hi)).finite = true ∧
    (smaller (larger z (Calc.rat lo)) (Calc.rat hi)).val = z.val := by
  have e1 : larger z (Calc.rat lo) = z := by
    unfold larger isNaN
    simp only [equal_def', less_def', rat_def']
    cases z <;> simp_all [Ieee.equal, Ieee.less, Ieee.finite, Ieee.val, not_lt.mpr]
  have e2 : smaller z (Calc.rat hi) = z := by
    unfold smaller isNaN
    simp only [equal_def', less_def', rat_def']
    cases z <;> simp_all [Ieee.equal, Ieee.less, Ieee.finite, Ieee.val, not_lt.mpr]
  rw [e1, e2]; exact ⟨hz, rfl⟩

/-- The end of the new version, for given weights. -/
theorem finish (n : ℕ) (a w : ℕ → I) (v : ℕ → I) (A : ℕ → ℝ) (C : ℝ) (hC : 0 < C)
    (hA : ∀ i < n, 0 ≤ A i) (hA1 : ∑ i ∈ Finset.range n, A i = 1)
    (ha : ∀ i < n, a i = Ieee.real (A i)) (hw : ∀ i < n, w i = Ieee.real (C * A i))
    (hv : ∀ i < n, (v i).Fits 65504) :
    Ieee.Same (sum n fun i => a i * v i)
     (let share : I := ((Calc.rat (1)) / (sum n fun k5 => (w k5)))
      let plain : I := (sum n fun k6 => ((w k6) * (v k6)))
      let small : I := ((sum n fun k7 => ((w k7) * ((v k7) / (Calc.rat (4096))))) * share)
      let small8 : I := (if (Calc.less (Calc.abs small) (Calc.rat (4548635623644201 / 281474976710656))) then (smaller (larger small (Calc.rat (-2047 / 128))) (Calc.rat (2047 / 128))) else small)
      (if (Calc.less (Calc.abs plain) (Calc.rat (65000))) then (plain * share) else (small8 * (Calc.rat (4096))))) := by
  have hshare : (Calc.rat 1 : I) / (sum n fun k5 => w k5) = Ieee.real (1 / C) := by
    rw [sum_real n _ _ hw, ← Finset.mul_sum, hA1, mul_one, rat_def', Rat.cast_one,
      div_real zero_le_one hC]
  have h4096 : (Calc.rat 4096 : I) = Ieee.real 4096 := by rw [rat_def']; norm_num
  have hC' : 0 < 1 / C := by positivity
  extract_lets share plain small small8
  have eshare : share = Ieee.real (1 / C) := hshare
  by_cases hf : ∀ i < n, (v i).finite = true
  · set R := ∑ i ∈ Finset.range n, A i * (v i).val with hR
    have hb : sum n (fun i => a i * v i) = Ieee.real R := by
      rw [sum_fin]
      · congr 1
        refine Finset.sum_congr rfl fun i hi => ?_
        have hi := Finset.mem_range.mp hi
        rw [ha i hi, (mul_fin rfl (hf i hi)).2]; rfl
      · intro i hi
        rw [ha i hi]; exact (mul_fin rfl (hf i hi)).1
    have hp : plain = Ieee.real (C * R) := by
      show sum n (fun i => w i * v i) = _
      rw [sum_fin]
      · congr 1
        rw [hR, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i hi => ?_
        have hi := Finset.mem_range.mp hi
        rw [hw i hi, (mul_fin rfl (hf i hi)).2]; simp only [Ieee.val]; ring
      · intro i hi
        rw [hw i hi]; exact (mul_fin rfl (hf i hi)).1
    have hq : ∀ i < n, (v i / Calc.rat 4096).finite = true ∧
        (v i / Calc.rat 4096).val = (v i).val / 4096 := by
      intro i hi
      rw [h4096]
      exact div_fin (hf i hi) rfl (by simp [Ieee.val])
    have hs0 : (sum n fun k7 => w k7 * (v k7 / Calc.rat 4096)) = Ieee.real (C * R / 4096) := by
      rw [sum_fin]
      · congr 1
        rw [hR, Finset.mul_sum, Finset.sum_div]
        refine Finset.sum_congr rfl fun i hi => ?_
        have hi := Finset.mem_range.mp hi
        rw [hw i hi, (mul_fin rfl (hq i hi).1).2, (hq i hi).2]; simp only [Ieee.val]; ring
      · intro i hi
        rw [hw i hi]; exact (mul_fin rfl (hq i hi).1).1
    have hs : small.finite = true ∧ small.val = R / 4096 := by
      show ((sum n fun k7 => w k7 * (v k7 / Calc.rat 4096)) * share).finite = true ∧
        ((sum n fun k7 => w k7 * (v k7 / Calc.rat 4096)) * share).val = _
      rw [hs0, eshare]
      refine ⟨(mul_fin rfl rfl).1, ?_⟩
      rw [(mul_fin rfl rfl).2]; simp only [Ieee.val]; field_simp
    have hRb : |R| ≤ 65504 := by
      calc |R| ≤ ∑ i ∈ Finset.range n, |A i * (v i).val| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i ∈ Finset.range n, A i * 65504 := by
          refine Finset.sum_le_sum fun i hi => ?_
          have hi := Finset.mem_range.mp hi
          rw [abs_mul, abs_of_nonneg (hA i hi)]
          exact mul_le_mul_of_nonneg_left (hv i hi) (hA i hi)
        _ = 65504 := by rw [← Finset.sum_mul, hA1, one_mul]
    obtain ⟨hR1, hR2⟩ := abs_le.mp hRb
    have hs8 : small8.finite = true ∧ small8.val = R / 4096 := by
      have hc := clamp_fin (lo := -2047/128) (hi := 2047/128) hs.1
        (by rw [hs.2]; push_cast; linarith) (by rw [hs.2]; push_cast; linarith)
      show (ite _ _ _ : I).finite = true ∧ (ite _ _ _ : I).val = _
      split_ifs
      · exact ⟨hc.1, hc.2.trans hs.2⟩
      · exact hs
    rw [hb]
    split_ifs
    · rw [hp, eshare]
      refine same_fin rfl (mul_fin rfl rfl).1 ?_
      rw [(mul_fin rfl rfl).2]; simp only [Ieee.val]; field_simp
    · rw [h4096]
      refine same_fin rfl (mul_fin hs8.1 rfl).1 ?_
      rw [(mul_fin hs8.1 rfl).2, hs8.2]; simp only [Ieee.val]; ring
  · push Not at hf
    obtain ⟨j, hj, hjf⟩ := hf
    have hjf : (v j).finite = false := by simpa using hjf
    have hbn : (sum n fun i => a i * v i).finite = false :=
      sum_notfin n _ ⟨j, hj, by
        show (a j * v j).finite = false
        rw [ha j hj]; exact (mul_notfin (hA j hj) hC hjf).1⟩
    have kin_eq : ∀ {x y : I}, Kin x y → x.finite = false → y = x := by
      intro x y h hx
      rcases h with h | h
      · rw [h.1] at hx; cases hx
      · exact h.symm
    have hp : plain = sum n fun i => a i * v i := by
      refine kin_eq (sum_kin n _ _ fun i hi => ?_) hbn
      show Kin (a i * v i) (w i * v i)
      rw [ha i hi, hw i hi]
      by_cases h : (v i).finite = true
      · exact Or.inl ⟨(mul_fin rfl h).1, (mul_fin rfl h).1⟩
      · exact Or.inr (mul_notfin (hA i hi) hC (by simpa using h)).2
    have hs0 : (sum n fun k7 => w k7 * (v k7 / Calc.rat 4096)) = sum n fun i => a i * v i := by
      refine kin_eq (sum_kin n _ _ fun i hi => ?_) hbn
      show Kin (a i * v i) (w i * (v i / Calc.rat 4096))
      rw [ha i hi, hw i hi, h4096]
      by_cases h : (v i).finite = true
      · exact Or.inl ⟨(mul_fin rfl h).1,
          (mul_fin rfl (div_fin h rfl (by simp [Ieee.val])).1).1⟩
      · have h : (v i).finite = false := by simpa using h
        rw [notfin_div (by norm_num) h]
        exact Or.inr (mul_notfin (hA i hi) hC h).2
    have hs : small = sum n fun i => a i * v i := by
      show (sum n fun k7 => w k7 * (v k7 / Calc.rat 4096)) * share = _
      rw [hs0, eshare, notfin_mul hC' hbn]
    have hs8 : small8 = sum n fun i => a i * v i := by
      show ite _ _ _ = _
      rw [hs, notfin_less hbn]; simp
    rw [hs8, hp, notfin_less hbn, h4096, notfin_mul (by norm_num) hbn]
    simpa using same_refl _

theorem nan_mul' (x : I) : (Ieee.nan : I) * x = Ieee.nan := rfl
theorem nan_div' (x : I) : (Ieee.nan : I) / x = Ieee.nan := rfl
theorem div_nan' (x : I) : x / (Ieee.nan : I) = Ieee.nan := by cases x <;> rfl
theorem mul_nan' (x : I) : x * (Ieee.nan : I) = Ieee.nan := by cases x <;> rfl

theorem ex_nonneg (x : I) (m : ℝ) : 0 ≤ ex x m := by unfold ex; split_ifs <;> positivity

theorem ex_sum_pos {n : ℕ} {f : ℕ → I} (h : Good n f) (m : ℝ) :
    0 < ∑ i ∈ Finset.range n, ex (f i) m := by
  obtain ⟨-, i, hi, hf⟩ := h
  refine Finset.sum_pos' (fun i _ => ex_nonneg _ _) ⟨i, Finset.mem_range.mpr hi, ?_⟩
  simp only [ex, hf, ite_true]; positivity

theorem proof : Claim := by
  intro n score v hn _ _ hv
  have hgood : Good n (fun i => score i * Calc.rat (1/2)) ↔ Good n score := by
    simp only [Good, Low, (half_kind _).1, (half_kind _).2.2]
  by_cases hg : Good n score
  · have hg' := hgood.mpr hg
    have hm := good_fin hn hg
    have hm' := good_fin hn hg'
    set m := (largest n score).val with hmdef
    set m' := (largest n fun i => score i * Calc.rat (1/2)).val with hmdef'
    have he : ∀ i < n, Calc.exp (score i - largest n score) = Ieee.real (ex (score i) m) :=
      fun i hi => exp_low (hg.1 i hi) hm
    have he' : ∀ i < n, Calc.exp (score i * Calc.rat (1/2) -
        largest n fun i => score i * Calc.rat (1/2)) =
        Ieee.real (ex (score i * Calc.rat (1/2)) m') :=
      fun i hi => exp_low (hg'.1 i hi) hm'
    have hS := ex_sum_pos hg m
    have hS' := ex_sum_pos hg' m'
    set S := ∑ i ∈ Finset.range n, ex (score i) m with hSd
    set S' := ∑ i ∈ Finset.range n, ex (score i * Calc.rat (1/2)) m' with hSd'
    have hsq : ∀ i, ex (score i * Calc.rat (1/2)) m' ^ 2 =
        Real.exp (m - 2 * m') * ex (score i) m := by
      intro i
      unfold ex
      rw [(half_kind _).1, (half_kind _).2.1]
      split_ifs
      · rw [← Real.exp_natCast_mul, ← Real.exp_add]; congr 1; push_cast; ring
      · simp
    refine finish n _ _ v (fun i => ex (score i) m / S)
      (4096 * Real.exp (m - 2 * m') * S / S' ^ 2) (by positivity) ?_ ?_ ?_ ?_ hv
    · exact fun i _ => div_nonneg (ex_nonneg _ _) hS.le
    · rw [← Finset.sum_div]; exact div_self hS.ne'
    · intro i hi
      show Calc.exp (score i - largest n score) / (sum n fun k => Calc.exp (score k - largest n score)) = _
      rw [sum_real n _ _ he, he i hi, div_real (ex_nonneg _ _) hS]
    · intro i hi
      have hp : Calc.exp (score i * Calc.rat (1/2) - largest n fun i => score i * Calc.rat (1/2)) /
          (sum n fun k => Calc.exp (score k * Calc.rat (1/2) -
            largest n fun i => score i * Calc.rat (1/2))) * Calc.rat 64 =
          (Ieee.real (ex (score i * Calc.rat (1/2)) m' / S' * 64) : I) := by
        have h64 : (Calc.rat 64 : I) = Ieee.real 64 := by rw [rat_def']; norm_num
        rw [sum_real n _ _ he', he' i hi, div_real (ex_nonneg _ _) hS', h64,
          mul_real (div_nonneg (ex_nonneg _ _) hS'.le) (by norm_num)]
      have hnn : 0 ≤ ex (score i * Calc.rat (1/2)) m' / S' * 64 :=
        mul_nonneg (div_nonneg (ex_nonneg _ _) hS'.le) (by norm_num)
      refine (congrArg₂ (· * ·) hp hp).trans ((mul_real hnn hnn).trans ?_)
      congr 1
      have := hsq i
      field_simp
      rw [this]; ring
  · have h1 := bad_nan hn hg
    have h2 := bad_nan hn (fun h => hg (hgood.mp h))
    have hb : before n score v = (Ieee.nan : I) := by
      refine sum_nan n _ ⟨0, by omega, ?_⟩
      show _ / (sum n fun k => Calc.exp (score k - largest n score)) * _ = _
      rw [sum_nan n _ h1, div_nan', nan_mul']
    have hw : ∀ i, Calc.exp (score i * Calc.rat (1/2) - largest n fun i => score i * Calc.rat (1/2)) /
          (sum n fun k => Calc.exp (score k * Calc.rat (1/2) -
            largest n fun i => score i * Calc.rat (1/2))) * Calc.rat 64 = (Ieee.nan : I) := by
      intro i
      rw [sum_nan n _ h2, div_nan', nan_mul']
    have ha : after n score v = (Ieee.nan : I) := by
      unfold after
      simp only [hw, nan_mul']
      rw [sum_nan n (fun _ => (Ieee.nan : I)) ⟨0, by omega, rfl⟩]
      simp only [div_nan', mul_nan']
      rfl
    rw [hb, ha]
    trivial
