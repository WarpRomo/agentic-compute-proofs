import Claim
import Model.Tools
import Mathlib.Analysis.Complex.ExponentialBounds

open ComputeProofs Rounding

structure Ok (a : Limits) (e s v : ℝ) : Prop where
  lo : (a.lo : ℝ) ≤ e
  hi : e ≤ (a.hi : ℝ)
  size : s ≤ (a.size : ℝ)
  le : |e| ≤ s
  plain : a.plain = true → s = |e|
  rel : 0 ≤ (a.rel : ℝ)
  abs : 0 ≤ (a.abs : ℝ)
  err : |v - e| ≤ a.rel * s + a.abs

theorem le_up (q : ℚ) : (q : ℝ) ≤ (up q : ℚ) := by
  have h : q ≤ up q := by
    unfold up
    rw [le_div_iff₀ (by positivity)]
    exact Int.le_ceil _
  exact_mod_cast h

theorem abs_le_ends {lo hi e : ℝ} (h1 : lo ≤ e) (h2 : e ≤ hi) : |e| ≤ max |lo| |hi| := by
  rcases le_total 0 e with h | h
  · rw [abs_of_nonneg h]; exact le_max_of_le_right (h2.trans (le_abs_self _))
  · rw [abs_of_nonpos h]
    exact le_max_of_le_left (by have := neg_abs_le lo; linarith)

theorem Ok.s0 {a e s v} (h : Ok a e s v) : 0 ≤ s := (abs_nonneg _).trans h.le

theorem Ok.tidy {a e s v} (h : Ok a e s v) : Ok (tidy a) e s v := by
  have hs : s ≤ ((if a.plain then min a.size (max |a.lo| |a.hi|) else a.size : ℚ) : ℝ) := by
    split_ifs with hp
    · push_cast
      refine le_min h.size ?_
      rw [h.plain hp]
      exact abs_le_ends h.lo h.hi
    · exact h.size
  have hr := h.rel
  have ha := h.abs
  have he := h.err
  have h0 := h.s0
  unfold Rounding.tidy
  dsimp only
  generalize (if a.plain then min a.size (max |a.lo| |a.hi|) else a.size : ℚ) = z at hs ⊢
  split_ifs with c
  · have cl : (0 : ℝ) < a.lo := by exact_mod_cast c.1
    have hu := le_up (a.rel + a.abs / a.lo)
    push_cast at hu
    have hd : 0 ≤ (a.abs : ℝ) / a.lo := by positivity
    refine ⟨h.lo, h.hi, hs, h.le, h.plain, by dsimp only; linarith, by simp, ?_⟩
    have hls : (a.lo : ℝ) ≤ s := h.lo.trans ((le_abs_self _).trans h.le)
    have h1 : (a.abs : ℝ) ≤ a.abs / a.lo * s := by
      calc (a.abs : ℝ) = a.abs / a.lo * a.lo := by field_simp
        _ ≤ _ := by gcongr
    have h2 := mul_le_mul_of_nonneg_right hu h0
    dsimp only
    push_cast
    nlinarith
  · have h1 := le_up a.rel
    have h2 := le_up a.abs
    refine ⟨h.lo, h.hi, hs, h.le, h.plain, hr.trans h1, ha.trans h2, ?_⟩
    have h3 := mul_le_mul_of_nonneg_right h1 h0
    dsimp only
    linarith

theorem Ok.stored {r : Rule} {a b : Limits} {e s x v : ℝ} (h : Ok a e s x) (hb : stored r a = some b)
    (hv : r.Stores x v) : Ok b e s v := by
  unfold Rounding.stored at hb
  split_ifs at hb with c
  obtain ⟨hp, ht, hm⟩ := c
  have hp : (0 : ℝ) ≤ r.part := by exact_mod_cast hp
  have ht : (0 : ℝ) ≤ r.tiny := by exact_mod_cast ht
  have hm : (a.size : ℝ) * (1 + a.rel) + a.abs ≤ r.most := by exact_mod_cast hm
  cases hb
  apply Ok.tidy
  have hr := h.rel
  have ha := h.abs
  have he := h.err
  have h0 := h.s0
  have hx : |x| ≤ s * (1 + a.rel) + a.abs := by
    have h1 : |x| ≤ |x - e| + |e| := by simpa using abs_add_le (x - e) e
    have := h.le
    linarith
  have h2 : s * (1 + a.rel) ≤ a.size * (1 + a.rel) := by gcongr; exact h.size
  have hv := hv (by linarith)
  refine ⟨h.lo, h.hi, h.size, h.le, h.plain, by dsimp only; push_cast; positivity,
    by dsimp only; push_cast; positivity, ?_⟩
  have h3 : |v - e| ≤ |v - x| + |x - e| := abs_sub_le _ _ _
  have h4 := mul_le_mul_of_nonneg_left hx hp
  dsimp only
  push_cast
  linarith

theorem Ok.off {a e s v} (h : Ok a e s v) : |v - e| ≤ (a.off : ℝ) := by
  have := mul_le_mul_of_nonneg_left h.size h.rel
  have := h.err
  unfold Limits.off
  push_cast
  linarith

/-- the error as a part of the value -/
theorem Ok.part {a e s v} (h : Ok a e s v) (hl : 0 < a.lo) :
    0 ≤ (a.part : ℝ) ∧ |v - e| ≤ a.part * e := by
  have hl : (0 : ℝ) < a.lo := by exact_mod_cast hl
  have he : 0 < e := hl.trans_le h.lo
  have hr := h.rel
  have ha := h.abs
  have hs := h.s0.trans h.size
  have h1 : (a.abs : ℝ) ≤ a.abs / a.lo * e := by
    calc (a.abs : ℝ) = a.abs / a.lo * a.lo := by field_simp
      _ ≤ _ := by gcongr; exact h.lo
  have h3 := h.err
  unfold Limits.part
  split_ifs with hp
  · have := h.plain hp
    rw [abs_of_pos he] at this
    subst this
    push_cast
    exact ⟨by positivity, by linarith⟩
  · push_cast
    refine ⟨by positivity, ?_⟩
    have h2 : (a.rel : ℝ) * a.size ≤ a.rel * a.size / a.lo * e := by
      calc (a.rel : ℝ) * a.size = a.rel * a.size / a.lo * a.lo := by field_simp
        _ ≤ _ := by gcongr; exact h.lo
    have h4 := mul_le_mul_of_nonneg_left h.size hr
    linarith

theorem rootBelow_ok {q : ℚ} (h : 0 < rootBelow q) :
    0 < (q : ℝ) ∧ (rootBelow q : ℝ) ≤ √(q : ℝ) := by
  have h2 : rootBelow q * rootBelow q ≤ q := by
    unfold rootBelow at h ⊢
    dsimp only at h ⊢
    split_ifs at h ⊢ with c
    · exact c.2
    · exact absurd h (lt_irrefl _)
  have h3 : (rootBelow q : ℝ) * rootBelow q ≤ q := by exact_mod_cast h2
  have h4 : (0 : ℝ) < rootBelow q := by exact_mod_cast h
  refine ⟨by nlinarith, Real.le_sqrt_of_sq_le (by nlinarith)⟩

theorem adds_ok {r : Rule} (hp : (0 : ℝ) ≤ r.part) (ht : (0 : ℝ) ≤ r.tiny) {d k : ℕ} {xs : List ℝ} {v : ℝ}
    (h : Adds r d k xs v)
    (hm : ((xs.map (|·|)).sum + k * r.tiny) * (1 + (r.part : ℝ)) ^ d ≤ r.most) :
    |v - xs.sum| ≤ ((1 + (r.part : ℝ)) ^ d - 1) * (xs.map (|·|)).sum + k * r.tiny * (1 + (r.part : ℝ)) ^ d := by
  induction h with
  | none => simp
  | one x => simp
  | @both d e j k xs ys zs a b v ha hb hz hv iha ihb =>
    rw [(hz.map _).sum_eq] at hm ⊢
    rw [hz.sum_eq]
    simp only [List.map_append, List.sum_append] at hm ⊢
    have nn : ∀ l : List ℝ, 0 ≤ (l.map (|·|)).sum := fun l => List.sum_nonneg (by simp)
    have ab : ∀ l : List ℝ, |l.sum| ≤ (l.map (|·|)).sum := fun l => by
      induction l with
      | nil => simp
      | cons a l ih => simpa using (abs_add_le _ _).trans (by gcongr)
    have hX := nn xs
    have hY := nn ys
    have aX := ab xs
    have aY := ab ys
    set X := (xs.map (|·|)).sum
    set Y := (ys.map (|·|)).sum
    have q1 : (1 : ℝ) ≤ 1 + r.part := by linarith
    set G := (1 + (r.part : ℝ)) ^ max d e with hG
    have g1 : 1 ≤ G := one_le_pow₀ q1
    have gd : (1 + (r.part : ℝ)) ^ d ≤ G := pow_le_pow_right₀ q1 (le_max_left _ _)
    have ge : (1 + (r.part : ℝ)) ^ e ≤ G := pow_le_pow_right₀ q1 (le_max_right _ _)
    rw [pow_succ, ← hG] at hm ⊢
    push_cast at hm ⊢
    set t := (r.tiny : ℝ)
    set p := (r.part : ℝ)
    have hj : 0 ≤ (j : ℝ) * t := by positivity
    have hk : 0 ≤ (k : ℝ) * t := by positivity
    have big : (X + Y + (j + k) * t) * G ≤ r.most := by
      refine le_trans ?_ hm
      rw [← mul_assoc]
      have e1 : (X + Y + (j + k) * t) * G ≤ (X + Y + (j + k + 1) * t) * G :=
        mul_le_mul_of_nonneg_right (by linarith) (by linarith)
      have e2 : 0 ≤ (X + Y + (j + k + 1) * t) * G := by positivity
      nlinarith
    have iha := iha (by
      refine le_trans (mul_le_mul_of_nonneg_left gd (by positivity)) (le_trans ?_ big)
      exact mul_le_mul_of_nonneg_right (by linarith) (by linarith))
    have ihb := ihb (by
      refine le_trans (mul_le_mul_of_nonneg_left ge (by positivity)) (le_trans ?_ big)
      exact mul_le_mul_of_nonneg_right (by linarith) (by linarith))
    have iha : |a - xs.sum| ≤ (G - 1) * X + j * t * G := iha.trans (by gcongr)
    have ihb : |b - ys.sum| ≤ (G - 1) * Y + k * t * G := ihb.trans (by gcongr)
    have s1 : |a + b - (xs.sum + ys.sum)| ≤ (G - 1) * (X + Y) + (j + k) * t * G := by
      have := abs_add_le (a - xs.sum) (b - ys.sum)
      rw [show a + b - (xs.sum + ys.sum) = (a - xs.sum) + (b - ys.sum) by ring]
      linarith
    have s2 : |a + b| ≤ (X + Y + (j + k) * t) * G := by
      have h1 := abs_add_le (a + b - (xs.sum + ys.sum)) (xs.sum + ys.sum)
      have h2 := abs_add_le xs.sum ys.sum
      rw [sub_add_cancel] at h1
      linarith
    have s3 := hv (s2.trans big)
    have s4 := abs_sub_le v (a + b) (xs.sum + ys.sum)
    have s5 := mul_le_mul_of_nonneg_left s2 hp
    have s6 : t ≤ t * (G * (1 + p)) := le_mul_of_one_le_right ht (one_le_mul_of_one_le_of_one_le g1 q1)
    linarith


theorem bind_some {α β : Type} {x : Option α} {f : α → Option β} {b : β} (h : (x >>= f) = some b) :
    ∃ a, x = some a ∧ f a = some b := Option.bind_eq_some_iff.1 h

theorem guard_some {β : Type} {c : Prop} [Decidable c] {x y : Option β} {b : β}
    (h : (if c then y else x) = some b) (hy : y = none) : ¬ c ∧ x = some b := by
  split_ifs at h with hc
  · rw [hy] at h; cases h
  · exact ⟨hc, h⟩

theorem lin {a b x : ℝ} (y : ℝ) (h1 : a ≤ x) (h2 : x ≤ b) :
    min (a * y) (b * y) ≤ x * y ∧ x * y ≤ max (a * y) (b * y) := by
  rcases le_total 0 y with h | h
  · exact ⟨min_le_of_left_le (by nlinarith), le_max_of_le_right (by nlinarith)⟩
  · exact ⟨min_le_of_right_le (by nlinarith), le_max_of_le_left (by nlinarith)⟩

theorem box {a b c d x y : ℝ} (h1 : a ≤ x) (h2 : x ≤ b) (h3 : c ≤ y) (h4 : y ≤ d) :
    min (min (a * c) (a * d)) (min (b * c) (b * d)) ≤ x * y ∧
    x * y ≤ max (max (a * c) (a * d)) (max (b * c) (b * d)) := by
  have h := lin y h1 h2
  have ha := lin a h3 h4
  have hb := lin b h3 h4
  simp only [mul_comm _ a, mul_comm _ b] at ha hb
  exact ⟨(min_le_min ha.1 hb.1).trans h.1, h.2.trans (max_le_max ha.2 hb.2)⟩

theorem add_ok {a b : Limits} {e s v e' s' v' : ℝ} (h : Ok a e s v) (h' : Ok b e' s' v') :
    Ok ⟨a.lo + b.lo, a.hi + b.hi, a.size + b.size, a.plain && b.plain && 0 ≤ a.lo && 0 ≤ b.lo,
      max a.rel b.rel, a.abs + b.abs⟩ (e + e') (s + s') (v + v') := by
  obtain ⟨l, u, z, n, p, r, t, c⟩ := h
  obtain ⟨l', u', z', n', p', r', t', c'⟩ := h'
  have hs := (abs_nonneg _).trans n
  have hs' := (abs_nonneg _).trans n'
  constructor <;> try dsimp only <;> push_cast
  · linarith
  · linarith
  · linarith
  · exact (abs_add_le _ _).trans (by linarith)
  · intro q
    simp only [Bool.and_eq_true, decide_eq_true_eq] at q
    obtain ⟨⟨⟨q1, q2⟩, q3⟩, q4⟩ := q
    have q3 : (0 : ℝ) ≤ a.lo := by exact_mod_cast q3
    have q4 : (0 : ℝ) ≤ b.lo := by exact_mod_cast q4
    rw [p q1, p' q2, abs_of_nonneg (q3.trans l), abs_of_nonneg (q4.trans l'), abs_of_nonneg (by linarith)]
  · exact le_max_of_le_left r
  · linarith
  · have h1 := mul_le_mul_of_nonneg_right (le_max_left (a.rel : ℝ) b.rel) hs
    have h2 := mul_le_mul_of_nonneg_right (le_max_right (a.rel : ℝ) b.rel) hs'
    have h3 := abs_add_le (v - e) (v' - e')
    rw [show v + v' - (e + e') = v - e + (v' - e') by ring]
    linarith

theorem sub_ok {a b : Limits} {e s v e' s' v' : ℝ} (h : Ok a e s v) (h' : Ok b e' s' v') :
    Ok ⟨a.lo - b.hi, a.hi - b.lo, a.size + b.size, false,
      max a.rel b.rel, a.abs + b.abs⟩ (e - e') (s + s') (v - v') := by
  obtain ⟨l, u, z, n, p, r, t, c⟩ := h
  obtain ⟨l', u', z', n', p', r', t', c'⟩ := h'
  have hs := (abs_nonneg _).trans n
  have hs' := (abs_nonneg _).trans n'
  constructor <;> try dsimp only <;> push_cast
  · linarith
  · linarith
  · linarith
  · exact (abs_sub _ _).trans (by linarith)
  · intro q; cases q
  · exact le_max_of_le_left r
  · linarith
  · have h1 := mul_le_mul_of_nonneg_right (le_max_left (a.rel : ℝ) b.rel) hs
    have h2 := mul_le_mul_of_nonneg_right (le_max_right (a.rel : ℝ) b.rel) hs'
    have h3 := abs_sub (v - e) (v' - e')
    rw [show v - v' - (e - e') = v - e - (v' - e') by ring]
    linarith

theorem mul_ok {a b : Limits} {e s v e' s' v' : ℝ} (h : Ok a e s v) (h' : Ok b e' s' v') :
    Ok ⟨least4 (a.lo * b.lo) (a.lo * b.hi) (a.hi * b.lo) (a.hi * b.hi),
      most4 (a.lo * b.lo) (a.lo * b.hi) (a.hi * b.lo) (a.hi * b.hi), a.size * b.size, a.plain && b.plain,
      a.rel + b.rel + a.rel * b.rel,
      a.abs * b.size * (1 + b.rel) + b.abs * a.size * (1 + a.rel) + a.abs * b.abs⟩
      (e * e') (s * s') (v * v') := by
  have bx := box h.lo h.hi h'.lo h'.hi
  have hs := h.s0
  have hs' := h'.s0
  obtain ⟨l, u, z, n, p, r, t, c⟩ := h
  obtain ⟨l', u', z', n', p', r', t', c'⟩ := h'
  have hz := hs.trans z
  have hz' := hs'.trans z'
  constructor <;> try dsimp only [least4, most4] <;> push_cast
  · exact bx.1
  · exact bx.2
  · gcongr
  · rw [abs_mul]; gcongr
  · intro q
    simp only [Bool.and_eq_true] at q
    rw [p q.1, p' q.2, abs_mul]
  · positivity
  · positivity
  · rw [show v * v' - e * e' = (v - e) * e' + (v' - e') * e + (v - e) * (v' - e') by ring]
    have h3 := abs_add_le ((v - e) * e' + (v' - e') * e) ((v - e) * (v' - e'))
    have h4 := abs_add_le ((v - e) * e') ((v' - e') * e)
    rw [abs_mul, abs_mul] at h4
    rw [abs_mul (v - e) (v' - e')] at h3
    have k1 : |v - e| * |e'| ≤ (a.rel * s + a.abs) * s' := by gcongr
    have k2 : |v' - e'| * |e| ≤ (b.rel * s' + b.abs) * s := by gcongr
    have k3 : |v - e| * |v' - e'| ≤ (a.rel * s + a.abs) * (b.rel * s' + b.abs) := by gcongr
    have k4 : (a.abs * (1 + b.rel) : ℝ) * s' ≤ a.abs * (1 + b.rel) * b.size := by gcongr
    have k5 : (b.abs * (1 + a.rel) : ℝ) * s ≤ b.abs * (1 + a.rel) * a.size := by gcongr
    linarith

theorem square_ok {a : Limits} {e s v : ℝ} (h : Ok a e s v) :
    Ok ⟨if 0 ≤ a.lo then a.lo ^ 2 else if a.hi ≤ 0 then a.hi ^ 2 else 0, max (a.lo ^ 2) (a.hi ^ 2),
      a.size ^ 2, a.plain, 2 * a.rel + a.rel ^ 2, 2 * a.abs * a.size * (1 + a.rel) + a.abs ^ 2⟩
      (e ^ 2) (s ^ 2) (v ^ 2) := by
  have hs := h.s0
  obtain ⟨l, u, z, n, p, r, t, c⟩ := h
  have hz := hs.trans z
  constructor <;> try dsimp only
  · split_ifs with q q
    · have q : (0 : ℝ) ≤ a.lo := by exact_mod_cast q
      push_cast; gcongr
    · have q : (a.hi : ℝ) ≤ 0 := by exact_mod_cast q
      push_cast; nlinarith
    · push_cast; positivity
  · push_cast
    rcases le_total 0 e with q | q
    · exact le_max_of_le_right (by nlinarith)
    · exact le_max_of_le_left (by nlinarith)
  · push_cast; gcongr
  · rw [abs_pow]; gcongr
  · intro q; rw [p q, abs_pow]
  · push_cast; positivity
  · push_cast; positivity
  · push_cast
    rw [show v ^ 2 - e ^ 2 = 2 * ((v - e) * e) + (v - e) * (v - e) by ring]
    have h3 := abs_add_le (2 * ((v - e) * e)) ((v - e) * (v - e))
    rw [abs_mul 2, abs_mul, abs_mul, abs_two] at h3
    have k1 : |v - e| * |e| ≤ (a.rel * s + a.abs) * s := by gcongr
    have k3 : |v - e| * |v - e| ≤ (a.rel * s + a.abs) * (a.rel * s + a.abs) := by gcongr
    have k4 : (a.abs * (1 + a.rel) : ℝ) * s ≤ a.abs * (1 + a.rel) * a.size := by gcongr
    linarith

theorem div_ok {a b : Limits} {e s v e' s' v' : ℝ} (h : Ok a e s v) (h' : Ok b e' s' v')
    (hb : ¬ b.lo ≤ 0) (hp : ¬ 1 ≤ b.part) :
    v' ≠ 0 ∧ Ok ⟨least4 (a.lo / b.lo) (a.lo / b.hi) (a.hi / b.lo) (a.hi / b.hi),
      most4 (a.lo / b.lo) (a.lo / b.hi) (a.hi / b.lo) (a.hi / b.hi), a.size / b.lo, a.plain,
      (a.rel + b.part) / (1 - b.part), a.abs / (b.lo * (1 - b.part))⟩
      (e / e') (s / |e'|) (v / v') := by
  have hs := h.s0
  obtain ⟨p0, pe⟩ := h'.part (not_le.1 hb)
  have l' := h'.lo
  have u' := h'.hi
  obtain ⟨l, u, z, n, p, r, t, c⟩ := h
  have hb : (0 : ℝ) < b.lo := by exact_mod_cast not_le.1 hb
  have hp : (b.part : ℝ) < 1 := by exact_mod_cast not_le.1 hp
  have he : 0 < e' := hb.trans_le l'
  have hz := hs.trans z
  set P := (b.part : ℝ) with hP
  have hq : 0 < 1 - P := by linarith
  have hv : e' * (1 - P) ≤ v' := by have := (abs_le.1 pe).1; linarith
  have hv0 : 0 < v' := lt_of_lt_of_le (by positivity) hv
  have bx := box l u (inv_anti₀ he u') (inv_anti₀ hb l')
  simp only [← div_eq_mul_inv] at bx
  rw [min_comm ((a.lo : ℝ) / b.hi), min_comm ((a.hi : ℝ) / b.hi), max_comm ((a.lo : ℝ) / b.hi),
    max_comm ((a.hi : ℝ) / b.hi)] at bx
  refine ⟨hv0.ne', ?_⟩
  rw [abs_of_pos he]
  constructor <;> try dsimp only [least4, most4] <;> push_cast <;> try rw [← hP]
  · exact bx.1
  · exact bx.2
  · gcongr
  · rw [abs_div, abs_of_pos he]; gcongr
  · intro q; rw [p q, abs_div, abs_of_pos he]
  · positivity
  · positivity
  · have k0 : v / v' - e / e' = ((v - e) * e' - e * (v' - e')) / (v' * e') := by field_simp; ring
    have k1 : |(v - e) * e' - e * (v' - e')| ≤ (a.rel * s + a.abs) * e' + s * (P * e') := by
      refine (abs_sub _ _).trans ?_
      rw [abs_mul, abs_mul, abs_of_pos he]
      gcongr
    rw [k0, abs_div, abs_of_pos (mul_pos hv0 he)]
    have k2 : 0 < e' * (1 - P) := mul_pos he hq
    have k3 : |(v - e) * e' - e * (v' - e')| / (v' * e') ≤
        ((a.rel * s + a.abs) * e' + s * (P * e')) / (e' * (1 - P) * e') :=
      div_le_div₀ ((abs_nonneg _).trans k1) k1 (mul_pos k2 he) (mul_le_mul_of_nonneg_right hv he.le)
    have k4 : ((a.rel * s + a.abs) * e' + s * (P * e')) / (e' * (1 - P) * e') =
        (a.rel + P) / (1 - P) * (s / e') + a.abs / (e' * (1 - P)) := by
      clear_value P
      have := he.ne'
      have := hq.ne'
      field_simp
      ring
    have k5 : (a.abs : ℝ) / (e' * (1 - P)) ≤ a.abs / (b.lo * (1 - P)) :=
      div_le_div_of_nonneg_left t (mul_pos hb hq) (mul_le_mul_of_nonneg_right l' hq.le)
    linarith

theorem exp_ok {a : Limits} {e s v : ℝ} (h : Ok a e s v) (ho : ¬ 1 < a.off) :
    Ok ⟨if 0 ≤ a.lo then 1 else 1 / 3 ^ ⌈-a.lo⌉₊, if a.hi ≤ 0 then 1 else 3 ^ ⌈a.hi⌉₊,
      if a.hi ≤ 0 then 1 else 3 ^ ⌈a.hi⌉₊, true, a.off + a.off ^ 2, 0⟩
      (Real.exp e) (Real.exp e) (Real.exp v) := by
  have hoff := h.off
  have l := h.lo
  have u := h.hi
  have h0 := (abs_nonneg _).trans hoff
  have ho : (a.off : ℝ) ≤ 1 := by exact_mod_cast not_lt.1 ho
  have three : ∀ n : ℕ, Real.exp n ≤ 3 ^ n := fun n => by
    rw [← Real.exp_one_pow]
    have := Real.exp_one_lt_three
    exact pow_le_pow_left₀ (Real.exp_pos _).le (by linarith) _
  have top : Real.exp e ≤ ((if a.hi ≤ 0 then 1 else 3 ^ ⌈a.hi⌉₊ : ℚ) : ℝ) := by
    split_ifs with q
    · have q : (a.hi : ℝ) ≤ 0 := by exact_mod_cast q
      push_cast
      exact Real.exp_le_one_iff.2 (u.trans q)
    · push_cast
      refine le_trans (Real.exp_le_exp.2 (u.trans ?_)) (three _)
      exact_mod_cast Nat.le_ceil a.hi
  constructor <;> try dsimp only
  · split_ifs with q
    · have q : (0 : ℝ) ≤ a.lo := by exact_mod_cast q
      push_cast
      exact Real.one_le_exp (q.trans l)
    · push_cast
      have h1 : (-a.lo : ℝ) ≤ (⌈-a.lo⌉₊ : ℕ) := by exact_mod_cast Nat.le_ceil (-a.lo)
      have h2 : Real.exp (-e) ≤ 3 ^ ⌈-a.lo⌉₊ := (Real.exp_le_exp.2 (by linarith)).trans (three _)
      rw [Real.exp_neg] at h2
      rw [one_div]
      exact inv_le_of_inv_le₀ (Real.exp_pos _) h2
  · exact top
  · exact top
  · rw [abs_of_pos (Real.exp_pos _)]
  · intro _; rw [abs_of_pos (Real.exp_pos _)]
  · push_cast; positivity
  · simp
  · push_cast
    have k := Real.abs_exp_sub_one_sub_id_le (hoff.trans ho)
    have k2 := abs_add_le (Real.exp (v - e) - 1 - (v - e)) (v - e)
    rw [sub_add_cancel] at k2
    have k3 : (v - e) ^ 2 ≤ (a.off : ℝ) ^ 2 := by rw [← sq_abs]; gcongr
    rw [show Real.exp v - Real.exp e = (Real.exp (v - e) - 1) * Real.exp e by
      rw [sub_mul, ← Real.exp_add]; simp, abs_mul, abs_of_pos (Real.exp_pos e), add_zero]
    gcongr
    linarith

theorem sqrt_ok {a : Limits} {e s v : ℝ} (h : Ok a e s v)
    (hc : ¬ (rootBelow a.lo ≤ 0 ∨ rootBelow a.hi ≤ 0 ∨ 1 < a.part)) :
    0 ≤ v ∧ Ok ⟨rootBelow a.lo, a.hi / rootBelow a.hi, a.hi / rootBelow a.hi, true, a.part / (2 - a.part), 0⟩
      (√e) (√e) (√v) := by
  push Not at hc
  obtain ⟨c1, c2, c3⟩ := hc
  obtain ⟨l0, l1⟩ := rootBelow_ok c1
  obtain ⟨u0, u1⟩ := rootBelow_ok c2
  obtain ⟨p0, pe⟩ := h.part (by exact_mod_cast l0)
  have c2 : (0 : ℝ) < rootBelow a.hi := by exact_mod_cast c2
  have c3 : (a.part : ℝ) ≤ 1 := by exact_mod_cast c3
  have he : 0 < e := l0.trans_le h.lo
  have top : √e ≤ ((a.hi / rootBelow a.hi : ℚ) : ℝ) := by
    push_cast
    rw [le_div_iff₀ c2]
    calc √e * rootBelow a.hi ≤ √(a.hi : ℝ) * √(a.hi : ℝ) := by
          gcongr; exact h.hi
      _ = _ := Real.mul_self_sqrt u0.le
  set P := (a.part : ℝ) with hP
  have hv : 0 ≤ v := by have := (abs_le.1 pe).1; nlinarith
  refine ⟨hv, ?_⟩
  have re := Real.sqrt_pos.2 he
  constructor <;> try dsimp only
  · exact l1.trans (Real.sqrt_le_sqrt h.lo)
  · exact top
  · exact top
  · rw [abs_of_pos re]
  · intro _; rw [abs_of_pos re]
  · push_cast; rw [← hP]; exact div_nonneg p0 (by linarith)
  · simp
  · push_cast
    rw [← hP, add_zero]
    have rv := Real.sqrt_nonneg v
    have se := Real.sq_sqrt he.le
    have sv := Real.sq_sqrt hv
    have hd : 0 < 2 - P := by linarith
    set x := √e
    set y := √v
    rw [← se, ← sv] at pe
    obtain ⟨pl, pu⟩ := abs_le.1 pe
    rw [div_mul_eq_mul_div, le_div_iff₀ hd]
    rcases le_total x y with q | q
    · rw [abs_of_nonneg (by linarith)]
      have k : (y - x) * (2 * x) ≤ P * x * x := by nlinarith
      have k2 : (y - x) * 2 ≤ P * x := by
        refine le_of_mul_le_mul_right ?_ re
        linarith
      nlinarith
    · rw [abs_of_nonpos (by linarith)]
      have k0 : (1 - P) * x ≤ y := by
        by_contra hh
        push Not at hh
        have h1 : y * y ≤ (1 - P) * x * y := by nlinarith
        have h2 : (1 - P) * x * y ≤ (1 - P) * x * x := by
          apply mul_le_mul_of_nonneg_left q; exact mul_nonneg (by linarith) re.le
        have h3 : y * y < ((1 - P) * x) * ((1 - P) * x) := by nlinarith
        have h4 : ((1 - P) * x) * ((1 - P) * x) ≤ (1 - P) * (x * x) := by
          have : 0 ≤ P * (1 - P) * (x * x) := by
            have : 0 ≤ 1 - P := by linarith
            positivity
          nlinarith
        nlinarith
      have k : (x - y) * (x + y) ≤ P * x * x := by nlinarith
      have k2 : (x - y) * ((2 - P) * x) ≤ (x - y) * (x + y) :=
        mul_le_mul_of_nonneg_left (by linarith) (by linarith)
      refine le_of_mul_le_mul_right ?_ re
      linarith

theorem abs_ok {a : Limits} {e s v : ℝ} (h : Ok a e s v) :
    Ok ⟨if 0 ≤ a.lo then a.lo else if a.hi ≤ 0 then -a.hi else 0, max |a.lo| |a.hi|, a.size, a.plain,
      a.rel, a.abs⟩ |e| s |v| := by
  constructor <;> try dsimp only
  · split_ifs with q q
    · exact h.lo.trans (le_abs_self _)
    · push_cast; have := h.hi; have := neg_abs_le e; linarith
    · simp
  · push_cast; exact abs_le_ends h.lo h.hi
  · exact h.size
  · rw [abs_abs]; exact h.le
  · rw [abs_abs]; exact h.plain
  · exact h.rel
  · exact h.abs
  · exact (abs_abs_sub_abs_le_abs_sub _ _).trans h.err

theorem max_ok {a b : Limits} {e s v e' s' v' : ℝ} (h : Ok a e s v) (h' : Ok b e' s' v') :
    Ok ⟨max a.lo b.lo, max a.hi b.hi, max a.size b.size, a.plain && b.plain && 0 ≤ a.lo && 0 ≤ b.lo,
      max a.rel b.rel, max a.abs b.abs⟩ (max e e') (max s s') (max v v') := by
  obtain ⟨l, u, z, n, p, r, t, c⟩ := h
  obtain ⟨l', u', z', n', p', r', t', c'⟩ := h'
  have hs := (abs_nonneg _).trans n
  have hs' := (abs_nonneg _).trans n'
  constructor <;> try dsimp only <;> push_cast
  · exact max_le_max l l'
  · exact max_le_max u u'
  · exact max_le_max z z'
  · exact abs_max_le_max_abs_abs.trans (max_le_max n n')
  · intro q
    simp only [Bool.and_eq_true, decide_eq_true_eq] at q
    obtain ⟨⟨⟨q1, q2⟩, q3⟩, q4⟩ := q
    have q3 : (0 : ℝ) ≤ a.lo := by exact_mod_cast q3
    have q4 : (0 : ℝ) ≤ b.lo := by exact_mod_cast q4
    rw [p q1, p' q2, abs_of_nonneg (q3.trans l), abs_of_nonneg (q4.trans l'),
      abs_of_nonneg (le_max_of_le_left (q3.trans l))]
  · exact le_max_of_le_left r
  · exact le_max_of_le_left t
  · refine (abs_max_sub_max_le_max _ _ _ _).trans (max_le ?_ ?_)
    · refine c.trans ?_
      gcongr <;> exact le_max_left _ _
    · refine c'.trans ?_
      gcongr <;> exact le_max_right _ _

theorem top_ok {n : ℕ} (hn : 0 < n) {a : Limits} {e s v : ℕ → ℝ} (h : ∀ i < n, Ok a (e i) (s i) (v i)) :
    Ok { a with plain := a.plain && 0 ≤ a.lo } (⨆ i : Fin n, e i) (⨆ i : Fin n, s i) (⨆ i : Fin n, v i) := by
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have up : ∀ (f : ℕ → ℝ) (i : Fin n), f i ≤ ⨆ i : Fin n, f i := fun f i =>
    le_ciSup (f := fun i : Fin n => f i) (Set.finite_range _).bddAbove i
  have h := fun i : Fin n => h i i.2
  let o : Fin n := ⟨0, hn⟩
  constructor <;> try dsimp only
  · exact (h o).lo.trans (up e o)
  · exact ciSup_le fun i => (h i).hi
  · exact ciSup_le fun i => (h i).size
  · refine abs_le.2 ⟨?_, ciSup_le fun i => (le_abs_self _).trans ((h i).le.trans (up s i))⟩
    have := (h o).le
    have := neg_abs_le (e o)
    have := up s o
    have := up e o
    linarith
  · intro q
    simp only [Bool.and_eq_true, decide_eq_true_eq] at q
    have q2 : (0 : ℝ) ≤ a.lo := by exact_mod_cast q.2
    rw [abs_of_nonneg (q2.trans ((h o).lo.trans (up e o)))]
    congr 1
    funext i
    rw [(h i).plain q.1, abs_of_nonneg (q2.trans (h i).lo)]
  · exact (h o).rel
  · exact (h o).abs
  · have hs : ∀ i : Fin n, (a.rel : ℝ) * s i ≤ a.rel * ⨆ i : Fin n, s i := fun i =>
      mul_le_mul_of_nonneg_left (up s i) (h o).rel
    refine abs_sub_le_iff.2 ⟨?_, ?_⟩
    · rw [sub_le_iff_le_add]
      refine ciSup_le fun i => ?_
      have := (abs_le.1 (h i).err).2
      have := hs i
      have := up e i
      linarith
    · rw [sub_le_iff_le_add]
      refine ciSup_le fun i => ?_
      have := (abs_le.1 (h i).err).1
      have := hs i
      have := up v i
      linarith

theorem list_sum (f : ℕ → ℝ) (n : ℕ) : ((List.range n).map f).sum = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => simp
  | succ n ih => simp [List.range_succ, Finset.sum_range_succ, ih]

theorem sum_ok {r : Rule} {n m deep d k : ℕ} {a : Limits} {e s x : ℕ → ℝ} {v : ℝ}
    (h : ∀ i < n, Ok a (e i) (s i) (x i)) (hn : n ≤ m) (hd : d ≤ deep) (hk : k ≤ m)
    (hv : Adds r d k ((List.range n).map x) v)
    (c1 : ¬ (r.part < 0 ∨ r.tiny < 0 ∨ a.size < 0 ∨ a.rel < 0 ∨ a.abs < 0))
    (c2 : ¬ r.most < m * a.size * (1 + ((1 + a.rel) * up ((1 + r.part) ^ deep) - 1)) +
      m * (a.abs + r.tiny) * up ((1 + r.part) ^ deep)) :
    Ok ⟨if 0 ≤ a.lo then 0 else m * a.lo, if a.hi ≤ 0 then 0 else m * a.hi, m * a.size,
      a.plain && 0 ≤ a.lo, (1 + a.rel) * up ((1 + r.part) ^ deep) - 1,
      m * (a.abs + r.tiny) * up ((1 + r.part) ^ deep)⟩
      (∑ i ∈ Finset.range n, e i) (∑ i ∈ Finset.range n, s i) v := by
  push Not at c1 c2
  obtain ⟨hp, ht, hz, hr, ha⟩ := c1
  have hp : (0 : ℝ) ≤ r.part := by exact_mod_cast hp
  have ht : (0 : ℝ) ≤ r.tiny := by exact_mod_cast ht
  have hz : (0 : ℝ) ≤ a.size := by exact_mod_cast hz
  have hr : (0 : ℝ) ≤ a.rel := by exact_mod_cast hr
  have ha : (0 : ℝ) ≤ a.abs := by exact_mod_cast ha
  have hg := le_up ((1 + r.part) ^ deep)
  generalize up ((1 + r.part) ^ deep) = G at hg c2 ⊢
  push_cast at hg
  have c2 : (m : ℝ) * a.size * (1 + ((1 + a.rel) * G - 1)) + m * (a.abs + r.tiny) * G ≤ r.most := by
    exact_mod_cast c2
  have q1 : (1 : ℝ) ≤ 1 + r.part := by linarith
  have gd : (1 + (r.part : ℝ)) ^ d ≤ G := (pow_le_pow_right₀ q1 hd).trans hg
  have g1 : (1 : ℝ) ≤ G := (one_le_pow₀ q1).trans hg
  have hn : (n : ℝ) ≤ m := by exact_mod_cast hn
  have hk : (k : ℝ) ≤ m := by exact_mod_cast hk
  have mem : ∀ i ∈ Finset.range n, Ok a (e i) (s i) (x i) := fun i hi => h i (Finset.mem_range.1 hi)
  have add := adds_ok hp ht hv
  rw [List.map_map, list_sum, list_sum] at add
  simp only [Function.comp_apply] at add
  have S0 : 0 ≤ ∑ i ∈ Finset.range n, s i := Finset.sum_nonneg fun i hi => (mem i hi).s0
  have Sz : ∑ i ∈ Finset.range n, s i ≤ m * a.size := by
    refine (Finset.sum_le_card_nsmul _ _ _ fun i hi => (mem i hi).size).trans ?_
    rw [Finset.card_range, nsmul_eq_mul]; gcongr
  have D : ∑ i ∈ Finset.range n, |x i - e i| ≤ a.rel * ∑ i ∈ Finset.range n, s i + n * a.abs := by
    refine (Finset.sum_le_sum fun i hi => (mem i hi).err).trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum]; simp
  have E : |∑ i ∈ Finset.range n, e i| ≤ ∑ i ∈ Finset.range n, s i :=
    (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => (mem i hi).le)
  have X : ∑ i ∈ Finset.range n, |x i| ≤ (1 + a.rel) * ∑ i ∈ Finset.range n, s i + n * a.abs := by
    have : ∑ i ∈ Finset.range n, |x i| ≤ ∑ i ∈ Finset.range n, (|x i - e i| + s i) := by
      refine Finset.sum_le_sum fun i hi => ?_
      have h1 := abs_add_le (x i - e i) (e i)
      rw [sub_add_cancel] at h1
      have := (mem i hi).le
      linarith
    rw [Finset.sum_add_distrib] at this
    linarith
  have D2 : |∑ i ∈ Finset.range n, x i - ∑ i ∈ Finset.range n, e i| ≤
      a.rel * ∑ i ∈ Finset.range n, s i + n * a.abs := by
    rw [← Finset.sum_sub_distrib]
    exact (Finset.abs_sum_le_sum_abs _ _).trans D
  have X0 : 0 ≤ ∑ i ∈ Finset.range n, |x i| := Finset.sum_nonneg fun i _ => abs_nonneg _
  have cst : ∀ q : ℝ, ∑ _i ∈ Finset.range n, q = n * q := fun q => by simp
  have lo' : (n : ℝ) * a.lo ≤ ∑ i ∈ Finset.range n, e i := by
    rw [← cst]; exact Finset.sum_le_sum fun i hi => (mem i hi).lo
  have hi' : ∑ i ∈ Finset.range n, e i ≤ (n : ℝ) * a.hi := by
    rw [← cst]; exact Finset.sum_le_sum fun i hi => (mem i hi).hi
  have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  generalize hS : ∑ i ∈ Finset.range n, s i = S at *
  generalize hXX : ∑ i ∈ Finset.range n, |x i| = XX at *
  have na : (n : ℝ) * a.abs * G ≤ m * a.abs * G := by gcongr
  have kt : (k : ℝ) * r.tiny * G ≤ m * r.tiny * G := by gcongr
  have XG := mul_le_mul_of_nonneg_right X (show (0 : ℝ) ≤ G - 1 by linarith)
  have add := add (by
    have h1 : (XX + k * r.tiny) * (1 + (r.part : ℝ)) ^ d ≤ (XX + k * r.tiny) * G := by gcongr
    have h2 : S * ((1 + a.rel) * G) ≤ m * a.size * ((1 + a.rel) * G) := by gcongr
    linarith)
  constructor <;> try dsimp only
  · split_ifs with q
    · have q : (0 : ℝ) ≤ a.lo := by exact_mod_cast q
      push_cast; exact (mul_nonneg n0 q).trans lo'
    · have q : (a.lo : ℝ) ≤ 0 := by exact_mod_cast (not_le.1 q).le
      push_cast; nlinarith
  · split_ifs with q
    · have q : (a.hi : ℝ) ≤ 0 := by exact_mod_cast q
      push_cast; exact hi'.trans (mul_nonpos_of_nonneg_of_nonpos n0 q)
    · have q : (0 : ℝ) ≤ a.hi := by exact_mod_cast (not_le.1 q).le
      push_cast; nlinarith
  · push_cast; exact Sz
  · exact E
  · intro q
    simp only [Bool.and_eq_true, decide_eq_true_eq] at q
    have q2 : (0 : ℝ) ≤ a.lo := by exact_mod_cast q.2
    rw [abs_of_nonneg ((mul_nonneg n0 q2).trans lo'), ← hS]
    exact Finset.sum_congr rfl fun i hi => by
      rw [(mem i hi).plain q.1, abs_of_nonneg (q2.trans (mem i hi).lo)]
  · push_cast; nlinarith
  · push_cast; positivity
  · push_cast
    have t := abs_sub_le v (∑ i ∈ Finset.range n, x i) (∑ i ∈ Finset.range n, e i)
    have h1 : ((1 + (r.part : ℝ)) ^ d - 1) * XX ≤ (G - 1) * XX := by gcongr
    have h2 : (k : ℝ) * r.tiny * (1 + (r.part : ℝ)) ^ d ≤ k * r.tiny * G := by gcongr
    linarith

theorem main (g : Given) (p : Program) : ∀ (at_ : ℕ → ℕ) (v : ℝ) (a : Limits), Fits g p at_ →
    Runs g p at_ v → limits p = some a → Ok a (exact g p at_) (size g p at_) v := by
  induction p with
  | input name lo hi =>
    intro at_ v a hf hr h
    obtain ⟨f1, f2⟩ := hf
    cases hr
    cases h
    refine ⟨f1, f2, ?_, le_rfl, fun _ => rfl, by simp, by simp, ?_⟩
    · push_cast; exact abs_le_ends f1 f2
    · simp [exact]
  | const q =>
    intro at_ v a hf hr h
    cases hr
    cases h
    exact ⟨le_rfl, le_rfl, by simp [size], le_rfl, fun _ => rfl, by simp, by simp, by simp [exact]⟩
  | round r p ih =>
    intro at_ v a hf hr h
    obtain ⟨x, hx, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    exact (ih _ _ _ hf hx hb).stored h hv
  | add r p q ihp ihq =>
    intro at_ v a hf hr h
    obtain ⟨x, y, hx, hy, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    obtain ⟨c, hc, h⟩ := bind_some h
    exact (add_ok (ihp _ _ _ hf.1 hx hb) (ihq _ _ _ hf.2 hy hc)).stored h hv
  | sub r p q ihp ihq =>
    intro at_ v a hf hr h
    obtain ⟨x, y, hx, hy, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    obtain ⟨c, hc, h⟩ := bind_some h
    exact (sub_ok (ihp _ _ _ hf.1 hx hb) (ihq _ _ _ hf.2 hy hc)).stored h hv
  | mul r p q ihp ihq =>
    intro at_ v a hf hr h
    obtain ⟨x, y, hx, hy, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    obtain ⟨c, hc, h⟩ := bind_some h
    exact (mul_ok (ihp _ _ _ hf.1 hx hb) (ihq _ _ _ hf.2 hy hc)).stored h hv
  | div r p q ihp ihq =>
    intro at_ v a hf hr h
    obtain ⟨x, y, hx, hy, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    obtain ⟨c, hc, h⟩ := bind_some h
    try dsimp only at h
    obtain ⟨c1, h⟩ := guard_some h rfl
    try dsimp only at h
    obtain ⟨c2, h⟩ := guard_some h rfl
    obtain ⟨y0, k⟩ := div_ok (ihp _ _ _ hf.1 hx hb) (ihq _ _ _ hf.2 hy hc) c1 c2
    exact k.stored h (hv y0)
  | square r p ih =>
    intro at_ v a hf hr h
    obtain ⟨x, hx, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    exact (square_ok (ih _ _ _ hf hx hb)).stored h hv
  | exp r p ih =>
    intro at_ v a hf hr h
    obtain ⟨x, hx, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    try dsimp only at h
    obtain ⟨c, h⟩ := guard_some h rfl
    exact (exp_ok (ih _ _ _ hf hx hb) c).stored h hv
  | sqrt r p ih =>
    intro at_ v a hf hr h
    obtain ⟨x, hx, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    try dsimp only at h
    obtain ⟨c, h⟩ := guard_some h rfl
    obtain ⟨x0, k⟩ := sqrt_ok (ih _ _ _ hf hx hb) c
    exact k.stored h (hv x0)
  | abs p ih =>
    intro at_ v a hf hr h
    obtain ⟨x, hx, rfl⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    cases h
    exact abs_ok (ih _ _ _ hf hx hb)
  | max p q ihp ihq =>
    intro at_ v a hf hr h
    obtain ⟨x, y, hx, hy, rfl⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    obtain ⟨c, hc, h⟩ := bind_some h
    cases h
    exact max_ok (ihp _ _ _ hf.1 hx hb) (ihq _ _ _ hf.2 hy hc)
  | sum r loop most deep p ih =>
    intro at_ v a hf hr h
    obtain ⟨x, d, k, hx, hd, hk, hv⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    try dsimp only at h
    obtain ⟨c1, h⟩ := guard_some h rfl
    try dsimp only at h
    obtain ⟨c2, h⟩ := guard_some h rfl
    cases h
    exact (sum_ok (fun i hi => ih _ _ _ (hf.2 i hi) (hx i hi) hb) hf.1 hd hk hv c1 c2).tidy
  | top loop p ih =>
    intro at_ v a hf hr h
    obtain ⟨x, hx, rfl⟩ := hr
    obtain ⟨b, hb, h⟩ := bind_some h
    cases h
    exact top_ok (e := fun i => exact g p (Function.update at_ loop i))
      (s := fun i => size g p (Function.update at_ loop i)) hf.1
      (fun i hi => ih _ _ _ (hf.2 i hi) (hx i hi) hb)
  | known lo hi most p ih =>
    intro at_ v a hf hr h
    obtain ⟨hf, k1, k2, k3⟩ := hf
    obtain ⟨b, hb, h⟩ := bind_some h
    cases h
    have k := ih _ _ _ hf hr hb
    refine Ok.tidy ⟨?_, ?_, ?_, k.le, k.plain, k.rel, k.abs, k.err⟩ <;> dsimp only <;> push_cast
    · exact max_le k1 k.lo
    · exact le_min k2 k.hi
    · exact le_min k3 k.size
  | afresh p ih =>
    intro at_ v a hf hr h
    obtain ⟨b, hb, h⟩ := bind_some h
    have k := ih _ _ _ hf hr hb
    cases h
    split_ifs with q
    · have := k.plain q
      change Ok b (exact g p at_) |exact g p at_| v
      rwa [← this]
    · refine Ok.tidy ⟨k.lo, k.hi, ?_, le_rfl, fun _ => rfl, by simp, (abs_nonneg _).trans k.off, ?_⟩
      · push_cast; exact abs_le_ends k.lo k.hi
      · have := k.off
        simpa [exact] using this

theorem proof : Claim := by
  intro p g at_ v a hf hr h
  have k := main g p at_ v a hf hr h
  exact ⟨⟨k.lo, k.hi⟩, k.err, k.off⟩
