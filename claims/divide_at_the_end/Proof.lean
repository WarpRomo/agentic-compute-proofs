import Claim
import Model.Tools

open ComputeProofs Asked

namespace Late
abbrev I := Ieee ℝ

/-- `b` is `a`, scaled by `c`. -/
def R (c : ℝ) (a b : I) : Prop :=
  (a = .nan ∧ b = .nan) ∨ (a = .inf ∧ b = .inf) ∨ (a = .minusInf ∧ b = .minusInf) ∨
    (a.finite = true ∧ b.finite = true ∧ b.val = c * a.val)

theorem sum_zero (f : ℕ → I) : sum 0 f = .real 0 := by
  show Ieee.real ((0 : ℚ) : ℝ) = _
  simp

theorem sum_succ (n : ℕ) (f : ℕ → I) : sum (n + 1) f = (sum n f).add (f n) := by
  simp only [sum, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
  rfl

theorem add_fin {a b : I} (ha : a.finite = true) (hb : b.finite = true) :
    (a.add b).finite = true ∧ (a.add b).val = a.val + b.val := by
  cases a <;> cases b <;> simp_all [Ieee.finite, Ieee.add, Ieee.val]

theorem fin_add {a b : I} (h : (a.add b).finite = true) : a.finite = true ∧ b.finite = true := by
  cases a <;> cases b <;> simp_all [Ieee.finite, Ieee.add]

theorem R_add {c : ℝ} {a b a' b' : I} (h : R c a b) (h' : R c a' b') :
    R c (a.add a') (b.add b') := by
  rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨h1, h2, h3⟩ <;>
  rcases h' with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨k1, k2, k3⟩
  case inr.inr.inr.inr.inr.inr =>
    obtain ⟨p, p'⟩ := add_fin h1 k1
    obtain ⟨q, q'⟩ := add_fin h2 k2
    exact Or.inr (Or.inr (Or.inr ⟨p, q, by rw [p', q', h3, k3]; ring⟩))
  all_goals first
    | simp [R, Ieee.add]; done
    | (cases a <;> cases b <;> simp_all [R, Ieee.add, Ieee.finite]; done)
    | (cases a' <;> cases b' <;> simp_all [R, Ieee.add, Ieee.finite]; done)

theorem R_sum {c : ℝ} {f g : ℕ → I} (n : ℕ) (h : ∀ i < n, R c (f i) (g i)) :
    R c (sum n f) (sum n g) := by
  induction n with
  | zero => simp [sum_zero, R, Ieee.finite, Ieee.val]
  | succ n ih =>
    rw [sum_succ, sum_succ]
    exact R_add (ih fun i hi => h i (by omega)) (h n (by omega))

theorem nan_sum {f : ℕ → I} (n j : ℕ) (hj : j < n) (h : f j = .nan) : sum n f = .nan := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [sum_succ]
    by_cases e : j = n
    · subst e; rw [h]; cases sum j f <;> rfl
    · rw [ih (by omega)]; rfl

theorem larger_or (a b : I) : larger a b = a ∨ larger a b = b := by
  unfold larger; split_ifs <;> simp

theorem larger_top (a b : I) (h : (a = .inf ∨ a = .nan) ∨ b = .inf) :
    larger a b = .inf ∨ larger a b = .nan := by
  rcases h with (rfl | rfl) | rfl
  · cases b <;> simp [larger, isNaN, Calc.equal, Calc.less, Ieee.equal, Ieee.less]
  · cases b <;> simp [larger, isNaN, Calc.equal, Calc.less, Ieee.equal, Ieee.less]
  · cases a <;> simp [larger, isNaN, Calc.equal, Calc.less, Ieee.equal, Ieee.less]

theorem largest_succ (n : ℕ) (f : ℕ → I) : largest (n + 1) f = larger (largest n f) (f n) := by
  simp only [largest, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

theorem largest_mem (n : ℕ) (f : ℕ → I) : ∃ i, (i < n ∨ i = 0) ∧ largest n f = f i := by
  induction n with
  | zero => exact ⟨0, Or.inr rfl, rfl⟩
  | succ n ih =>
    obtain ⟨i, hi, e⟩ := ih
    rw [largest_succ]
    rcases larger_or (largest n f) (f n) with h | h
    · exact ⟨i, by omega, h.trans e⟩
    · exact ⟨n, by omega, h⟩

theorem largest_top (n j : ℕ) (f : ℕ → I) (hj : j < n) (h : f j = .inf) :
    largest n f = .inf ∨ largest n f = .nan := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [largest_succ]
    apply larger_top
    by_cases e : j = n
    · subst e; exact Or.inr h
    · exact Or.inl (ih (by omega))

/-- The weights: one is NaN, or all are numbers from 0 on, and one is above 0. -/
theorem weights (n : ℕ) (hn : 1 ≤ n) (s : ℕ → I) (e : ℕ → I)
    (he : ∀ i, e i = ((s i).add (largest n s).neg).exp) :
    (∃ i < n, e i = .nan) ∨
    ∃ x : ℕ → ℝ, (∀ i < n, e i = .real (x i) ∧ 0 ≤ x i) ∧ ∃ i < n, 0 < x i := by
  by_cases hnan : ∃ i < n, e i = .nan
  · exact Or.inl hnan
  right
  push Not at hnan
  obtain ⟨i, hi, hm⟩ := largest_mem n s
  have hi : i < n := by omega
  have hpos (r : ℝ) : 0 < Real.exp r := Real.exp_pos r
  have hMf : (largest n s).finite = true := by
    have h := hnan i hi
    rw [he, hm] at h
    rw [hm]
    cases h' : s i <;> simp_all [Ieee.add, Ieee.neg, Ieee.exp, Ieee.finite]
  have key : ∀ j < n, ∃ y : ℝ, e j = .real y ∧ 0 ≤ y ∧ ((s j).finite = true → 0 < y) := by
    intro j hj
    have h := hnan j hj
    have ht := largest_top n j s hj
    rw [he] at h ⊢
    clear hnan hm he
    generalize largest n s = M at *
    generalize s j = a at *
    cases M <;> simp [Ieee.finite] at hMf ht <;> cases a <;>
      simp [Ieee.neg] at h ht ⊢ <;> (try split_ifs at h ⊢) <;>
      simp_all [Ieee.add, Ieee.exp, Ieee.finite, Ieee.val, Functions.exp, Real.exp_nonneg, Real.exp_pos]
  choose! x hx using key
  exact ⟨x, fun j hj => ⟨(hx j hj).1, (hx j hj).2.1⟩, i, hi, (hx i hi).2.2 (hm ▸ hMf)⟩

theorem total (n : ℕ) (e : ℕ → I) (x : ℕ → ℝ) (h : ∀ i < n, e i = .real (x i)) :
    sum n e = .real (∑ i ∈ Finset.range n, x i) := by
  induction n with
  | zero => simp [sum_zero]
  | succ n ih =>
    rw [sum_succ, ih fun i hi => h i (by omega), h n (by omega), Finset.sum_range_succ]; rfl

theorem finWith (m : Bool) (x : ℝ) :
    (Ieee.finiteWith m x).finite = true ∧ (Ieee.finiteWith m x).val = x := by
  unfold Ieee.finiteWith
  split_ifs <;> simp_all [Ieee.finite, Ieee.val]

theorem mul_fin {a b : I} (ha : a.finite = true) (hb : b.finite = true) :
    (a.mul b).finite = true ∧ (a.mul b).val = a.val * b.val := by
  cases a <;> cases b <;> first | exact finWith _ _ | simp [Ieee.finite] at ha hb

theorem div_fin {a : I} {t : ℝ} (ha : a.finite = true) (ht : 0 < t) :
    (a.div (.real t)).finite = true ∧ (a.div (.real t)).val = a.val / t := by
  cases a <;> simp [Ieee.finite] at ha <;> simp only [Ieee.div, Ieee.val, ht.ne', ite_false] <;>
    exact finWith _ _

theorem div_inf {t : ℝ} (ht : 0 < t) : (Ieee.inf : I).div (.real t) = .inf ∧
    (Ieee.minusInf : I).div (.real t) = .minusInf := by
  simp [Ieee.div, Ieee.minus, Ieee.finite, Ieee.infWith, ht.le]

theorem mul_inf {t : ℝ} (ht : 0 < t) : (Ieee.inf : I).mul (.real t) = .inf ∧
    (Ieee.minusInf : I).mul (.real t) = .minusInf := by
  simp [Ieee.mul, Ieee.minus, Ieee.finite, Ieee.infWith, Ieee.val, ht.le, ht.ne']

/-- Dividing the weight, or dividing the value: the product is scaled. -/
theorem R_weight {x t : ℝ} (hx : 0 ≤ x) (ht : 0 < t) (v : I) :
    R (1 / t) ((Ieee.real x).mul v) (((Ieee.real x).div (.real t)).mul v) := by
  rcases hx.eq_or_lt with rfl | hx
  · have hz : (Ieee.real (0:ℝ)).div (.real t) = .real 0 := by
      simp [Ieee.div, Ieee.val, ht.ne', Ieee.finiteWith, Ieee.minus, ht.le]
    rw [hz]
    cases v
    case real y => 
      have := mul_fin (a := .real 0) (b := .real y) rfl rfl
      exact Or.inr (Or.inr (Or.inr ⟨this.1, this.1, by rw [this.2]; simp [Ieee.val]⟩))
    all_goals simp [R, Ieee.mul, Ieee.val, Ieee.finite, Ieee.finiteWith, Ieee.minus]
  · have hq : 0 < x / t := div_pos hx ht
    have hz : (Ieee.real x).div (.real t) = .real (x / t) := by
      simp [Ieee.div, Ieee.val, ht.ne', hx.ne', Ieee.finiteWith]
    rw [hz]
    by_cases hv : v.finite = true
    · have p := mul_fin (a := .real x) rfl hv
      have q := mul_fin (a := .real (x / t)) rfl hv
      exact Or.inr (Or.inr (Or.inr ⟨p.1, q.1, by rw [p.2, q.2]; simp only [Ieee.val]; ring⟩))
    · cases v <;> simp_all [R, Ieee.mul, Ieee.val, Ieee.finite, Ieee.infWith, Ieee.minus, hx.ne', hx.le, hq.ne', hq.le, hx.not_gt, hq.not_gt, ht.ne']

theorem R_value {x t : ℝ} (ht : 0 < t) (v : I) :
    R (1 / t) ((Ieee.real x).mul v) ((Ieee.real x).mul (v.div (.real t))) := by
  by_cases hv : v.finite = true
  · have d := div_fin hv ht
    have p := mul_fin (a := .real x) rfl hv
    have q := mul_fin (a := .real x) rfl d.1
    exact Or.inr (Or.inr (Or.inr ⟨p.1, q.1, by rw [p.2, q.2, d.2]; ring⟩))
  · have hv' : v.div (.real t) = v := by
      cases v
      case inf => exact (div_inf ht).1
      case minusInf => exact (div_inf ht).2
      case nan => rfl
      all_goals simp [Ieee.finite] at hv
    rw [hv']
    have hp : ((Ieee.real x).mul v).finite = false := by
      cases v <;> simp [Ieee.finite] at hv <;> simp only [Ieee.mul, Ieee.infWith] <;>
        (try split_ifs) <;> rfl
    generalize (Ieee.real x).mul v = w at hp
    cases w <;> simp [Ieee.finite] at hp <;> simp [R]

theorem bound (n : ℕ) (x : ℕ → ℝ) (hx : ∀ i < n, 0 ≤ x i) (v : ℕ → I)
    (hv : ∀ i < n, (v i).Fits 65504) (e : ℕ → I) (he : ∀ i < n, e i = .real (x i))
    (hf : (sum n fun i => (e i).mul (v i)).finite = true) :
    |(sum n fun i => (e i).mul (v i)).val| ≤ 65504 * ∑ i ∈ Finset.range n, x i := by
  induction n with
  | zero => simp [sum_zero, Ieee.val]
  | succ n ih =>
    rw [sum_succ] at hf ⊢
    obtain ⟨h1, h2⟩ := fin_add hf
    rw [(add_fin h1 h2).2, Finset.sum_range_succ, mul_add]
    refine (abs_add_le _ _).trans (add_le_add
      (ih (fun i hi => hx i (by omega)) (fun i hi => hv i (by omega)) (fun i hi => he i (by omega)) h1) ?_)
    have hvn := hv n (by omega)
    have hxn := hx n (by omega)
    rw [he n (by omega)] at h2 ⊢
    have hvf : (v n).finite = true := by
      revert h2
      cases v n <;> simp only [Ieee.mul, Ieee.infWith] <;> (try split_ifs) <;> simp [Ieee.finite]
    rw [(mul_fin rfl hvf).2, abs_mul]
    simp only [Ieee.val, abs_of_nonneg hxn]
    unfold Ieee.Fits at hvn
    simp only [Ieee.val] at hvn
    nlinarith

/-- The clamp changes nothing. -/
theorem clamp {q : I} {b : ℝ} (hb : 0 < b) (hq : q.finite = true) (h : |q.val| ≤ b) :
    smaller (larger q (.real (-b))) (.real b) = q := by
  obtain ⟨h1, h2⟩ := abs_le.1 h
  cases q <;> simp [Ieee.finite] at hq <;> simp only [Ieee.val] at h1 h2 <;>
    simp [larger, smaller, isNaN, Calc.equal, Calc.less, Ieee.equal, Ieee.less, Ieee.val,
      not_lt.2 h1, not_lt.2 h2, hb.le, not_lt.2 hb.le]

theorem main (n : ℕ) (s v : ℕ → I) (hn : 1 ≤ n) (hv : ∀ i < n, (v i).Fits 65504) :
    Ieee.Same (before n s v) (after n s v) := by
  let e : ℕ → I := fun i => ((s i).add (largest n s).neg).exp
  let P : I := sum n fun i => (e i).mul (v i)
  let T : I := sum n e
  let S : I := sum n fun i => (e i).mul ((v i).div (.real ((2048 : ℚ) : ℝ)))
  let B : I := sum n fun i => ((e i).div T).mul (v i)
  have hB : before n s v = B := rfl
  have hA : after n s v = if Ieee.less P.abs (.real ((65000 : ℚ) : ℝ)) then P.div T else
      Ieee.mul (if Ieee.less (S.div T).abs (.real ((2272910436938547 / 70368744177664 : ℚ) : ℝ)) then
        smaller (larger (S.div T) (.real ((-2047 / 64 : ℚ) : ℝ))) (.real ((2047 / 64 : ℚ) : ℝ))
        else S.div T) (.real ((2048 : ℚ) : ℝ)) := rfl
  rw [hA, hB]
  have c1 : ((2048 : ℚ) : ℝ) = 2048 := by norm_num
  have c2 : ((-2047 / 64 : ℚ) : ℝ) = -(2047 / 64) := by norm_num
  have c3 : ((2047 / 64 : ℚ) : ℝ) = 2047 / 64 := by norm_num
  rw [c1, c2, c3]
  rcases weights n hn s e (fun _ => rfl) with ⟨j, hj, h⟩ | ⟨x, hx, j, hj, hpos⟩
  · have b1 : P = .nan := nan_sum n j hj (by simp only [h]; rfl)
    have b2 : S = .nan := nan_sum n j hj (by simp only [h]; rfl)
    have b3 : B = .nan := nan_sum n j hj (by simp only [h]; rfl)
    rw [b1, b2, b3]
    simp [Ieee.div, Ieee.abs, Ieee.less, Ieee.mul, Ieee.Same]
  · have hT : T = .real (∑ i ∈ Finset.range n, x i) := total n e x fun i hi => (hx i hi).1
    have ht : 0 < ∑ i ∈ Finset.range n, x i :=
      Finset.sum_pos' (fun i hi => (hx i (Finset.mem_range.1 hi)).2) ⟨j, Finset.mem_range.2 hj, hpos⟩
    have hbd : P.finite = true → |P.val| ≤ 65504 * ∑ i ∈ Finset.range n, x i :=
      bound n x (fun i hi => (hx i hi).2) v hv e fun i hi => (hx i hi).1
    have rB : R (1 / ∑ i ∈ Finset.range n, x i) P B := R_sum n fun i hi => by
      simp only [(hx i hi).1, hT]
      exact R_weight (hx i hi).2 ht _
    have rS : R (1 / 2048) P S := R_sum n fun i hi => by
      simp only [(hx i hi).1, c1]
      exact R_value (by norm_num) _
    rw [hT]
    clear_value P S B T
    generalize (∑ i ∈ Finset.range n, x i) = t at *
    have h2048 : (0 : ℝ) < 2048 := by norm_num
    rcases rB with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2, h3⟩ <;>
    rcases rS with ⟨k1, k2⟩ | ⟨k1, k2⟩ | ⟨k1, k2⟩ | ⟨k1, k2, k3⟩ <;>
    (try (rw [h1] at k1; simp [Ieee.finite] at k1; done)) <;>
    (try (rw [k1] at h1; simp [Ieee.finite] at h1; done))
    · rw [h1, h2, k2]; simp [Ieee.div, Ieee.abs, Ieee.less, Ieee.mul, Ieee.Same]
    · rw [h1, h2, k2, (div_inf ht).1]; simp [Ieee.abs, Ieee.less, (mul_inf h2048).1, Ieee.Same]
    · rw [h1, h2, k2, (div_inf ht).2]; simp [Ieee.abs, Ieee.less, (mul_inf h2048).2, Ieee.Same]
    · have same {a b : I} (ha : a.finite = true) (hb : b.finite = true) (h : a.val = b.val) :
          Ieee.Same a b := by
        cases a <;> cases b <;> simp_all [Ieee.Same, Ieee.finite]
      have d1 := div_fin h1 ht
      have d2 := div_fin k2 ht
      have hq : |(S.div (.real t)).val| ≤ 2047 / 64 := by
        rw [d2.2, k3, abs_div, abs_of_pos ht, div_le_iff₀ ht, abs_mul, abs_of_pos (by norm_num)]
        have := hbd h1
        linarith
      rw [clamp (by norm_num) d2.1 hq, ite_self]
      have m := mul_fin (b := .real 2048) d2.1 rfl
      split_ifs
      · exact same h2 d1.1 (by rw [h3, d1.2]; ring)
      · exact same h2 m.1 (by rw [h3, m.2, d2.2, k3]; simp only [Ieee.val]; ring)

end Late

theorem proof : Claim := fun n s v hn _ _ hv => Late.main n s v hn hv
