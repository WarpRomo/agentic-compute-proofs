import Claim
import Model.Tools

open ComputeProofs Rounded

namespace RoundedProof
open Single

theorem round_zero (f : Format) (b : ℕ) : f.round 0 b = 0 := by
  simp [Format.round, nearest]

theorem nearest_dvd {a b : ℕ} (hb : 0 < b) (h : b ∣ a) : nearest a b = a / b := by
  have h0 : a % b = 0 := Nat.mod_eq_zero_of_dvd h
  unfold nearest
  rw [h0, if_neg]
  omega

/-- A number of the format stays as it is. -/
theorem round_has (k c : ℕ) (hc : 0 < c) (h : bits32.Has k) : bits32.round (k * c) c = k := by
  obtain ⟨_, m, p, hp, hm, hk⟩ := h
  have hd : 2 ^ bits32.place (k * c) c ∣ k := by
    unfold Format.place
    rw [Nat.mul_div_cancel _ hc]
    have hl : bits32.low = 0 := rfl
    have hg : bits32.digits = 24 := rfl
    rw [hg] at hm
    rw [hl, hg, Nat.zero_max]
    rcases Nat.lt_or_ge m (2 ^ 24) with h1 | h1
    · have h2 : k.size ≤ 24 + p := by
        rw [Nat.size_le, hk, pow_add]
        exact Nat.mul_lt_mul_of_pos_right h1 (by positivity)
      have h3 : 2 ^ p ∣ k := ⟨m, by rw [hk, mul_comm]⟩
      exact (pow_dvd_pow 2 (by omega)).trans h3
    · have h4 : m = 2 ^ 24 := le_antisymm hm h1
      have h5 : k = 2 ^ (24 + p) := by rw [hk, h4, pow_add]
      have h6 : k.size ≤ 24 + p + 1 := by
        rw [Nat.size_le, h5]
        exact Nat.pow_lt_pow_right (by norm_num) (by omega)
      rw [h5] at h6 ⊢
      exact pow_dvd_pow 2 (by omega)
  have hP : 0 < 2 ^ bits32.place (k * c) c := by positivity
  unfold Format.round
  generalize 2 ^ bits32.place (k * c) c = P at hd hP
  obtain ⟨q, rfl⟩ := hd
  have e : P * q * c = q * (c * P) := by ring
  rw [nearest_dvd (by positivity) ⟨q, by ring⟩, e, Nat.mul_div_cancel _ (by positivity), mul_comm]

theorem round_has_one (k : ℕ) (h : bits32.Has k) : bits32.round k 1 = k := by
  simpa using round_has k 1 one_pos h

/-- Without a division nothing but 0 becomes 0. -/
theorem round_pos {k : ℕ} (hk : 0 < k) : bits32.round k 1 ≠ 0 := by
  have h1 : 2 ^ bits32.place k 1 ≤ k := by
    unfold Format.place
    have hl : bits32.low = 0 := rfl
    have hg : bits32.digits = 24 := rfl
    rw [hl, hg, Nat.zero_max, Nat.div_one]
    have h2 : 0 < k.size := Nat.size_pos.2 hk
    exact Nat.lt_size.1 (by omega)
  have hP : 0 < 2 ^ bits32.place k 1 := by positivity
  unfold Format.round
  generalize 2 ^ bits32.place k 1 = P at h1 hP
  have h3 : 0 < k / (1 * P) := by rw [one_mul]; exact Nat.div_pos h1 hP
  have h4 : 0 < nearest k (1 * P) := by unfold nearest; split <;> omega
  exact (Nat.mul_pos h4 hP).ne'

theorem round32_eq {s : Bool} {a b k : ℕ} {hb : 0 < b} (hr : bits32.round a b = k) (h : bits32.Has k) :
    round32 s a b hb = .finite s k h := by
  subst hr
  unfold round32 store
  rw [dif_pos h.1]

theorem store_zero (f : Format) (s : Bool) (b : ℕ) (hb : 0 < b) (small) :
    (store f s 0 b hb small).isZero := by
  unfold store
  rw [dif_pos (by rw [round_zero]; exact Nat.zero_le _)]
  exact round_zero f b

theorem store_plus (f : Format) (a b : ℕ) (hb : 0 < b) (small) : (store f false a b hb small).isPlus := by
  unfold store
  split <;> rfl

theorem add_finite (s t : Bool) (a b : ℕ) (ha hb) : Single.add (.finite s a ha) (.finite t b hb) =
    round32 (if signed s a + signed t b = 0 then s && t else decide (signed s a + signed t b < 0))
      (signed s a + signed t b).natAbs 1 one_pos := rfl

theorem signed_zero (s : Bool) : signed s 0 = 0 := by cases s <;> rfl

theorem add_zero_finite (s t : Bool) (a : ℕ) (ha hb) :
    Single.add (.finite s a ha) (.finite t 0 hb) = .finite (if a = 0 then s && t else s) a ha := by
  have h1 : (signed s a).natAbs = a := by cases s <;> simp [signed]
  have h2 : (if signed s a = 0 then s && t else decide (signed s a < 0)) = if a = 0 then s && t else s := by
    cases s <;> by_cases h : a = 0 <;> simp [signed, h]
    omega
  rw [add_finite, signed_zero, add_zero, h1, h2]
  exact round32_eq (round_has_one a ha) ha

theorem add_zero_same {a z : Single} (hz : z.isZero) : (a.add z).same a := by
  cases z with
  | finite t b hb =>
    have hz : b = 0 := hz
    subst hz
    cases a with
    | finite s a ha =>
      rw [add_zero_finite]
      by_cases h : a = 0
      · exact .inr ⟨h, h⟩
      · rw [if_neg h]; exact .inl rfl
    | _ => exact .inl rfl
  | _ => exact hz.elim

theorem add_zero_total {a z : Single} (ha : a ≠ zero true) (hz : z.isZero) : a.add z = a := by
  cases z with
  | finite t b hb =>
    have hz : b = 0 := hz
    subst hz
    cases a with
    | finite s a h =>
      rw [add_zero_finite]
      by_cases h0 : a = 0
      · subst h0
        cases s
        · rfl
        · exact (ha rfl).elim
      · rw [if_neg h0]
    | _ => rfl
  | _ => exact hz.elim

theorem add_total {a : Single} (x : Single) (ha : a ≠ zero true) : a.add x ≠ zero true := by
  cases a with
  | finite s a h =>
    cases x with
    | finite t b hb =>
      rw [add_finite]
      intro e
      unfold round32 store at e
      split at e
      · unfold zero at e
        injection e with e1 e2
        by_cases h0 : signed s a + signed t b = 0
        · rw [if_pos h0] at e1
          simp only [Bool.and_eq_true] at e1
          obtain ⟨rfl, rfl⟩ := e1
          have : a = 0 := by simp only [signed, if_true] at h0; omega
          subst this
          exact ha rfl
        · exact round_pos (Int.natAbs_pos.2 h0) e2
      · exact Single.noConfusion e
    | _ => intro e; exact Single.noConfusion e
  | inf s =>
    cases x with
    | inf t => cases s <;> cases t <;> intro e <;> exact Single.noConfusion e
    | _ => intro e; exact Single.noConfusion e
  | nan => intro e; exact Single.noConfusion e

theorem zero_mul' {z a : Single} (hz : z.isZero) (ha : a.isFinite) : (z.mul a).isZero := by
  cases z with
  | finite s k hk =>
    have hz : k = 0 := hz
    subst hz
    cases a with
    | finite t b hb =>
      show (round32 (s ^^ t) (0 * b) (2 ^ 149) _).isZero
      unfold round32
      simp only [Nat.zero_mul]
      exact store_zero ..
    | _ => exact ha.elim
  | _ => exact hz.elim

theorem mul_comm' (a b : Single) : a.mul b = b.mul a := by
  cases a <;> cases b <;> simp only [Single.mul, Bool.xor_comm, Nat.mul_comm]

theorem zero_convert' {z : Single} (b : Bool) (hz : z.isZero) : (z.convert b).isZero := by
  cases z with
  | finite s k hk =>
    have hz : k = 0 := hz
    subst hz
    cases b
    · exact rfl
    · exact store_zero bits16 s 1 one_pos wide
  | _ => exact hz.elim

theorem same_equal' : Equivalence Single.same where
  refl _ := .inl rfl
  symm h := h.elim (fun h => .inl h.symm) fun h => .inr ⟨h.2, h.1⟩
  trans {a b c} h g := by
    rcases h with rfl | h
    · exact g
    · rcases g with rfl | g
      · exact .inr h
      · exact .inr ⟨h.1, g.2⟩

/-- With a zero on one side, the sign of that zero makes no difference. -/
theorem same_add_left {a b : Single} (x : Single) (h : a.same b) : (a.add x).same (b.add x) := by
  rcases h with rfl | ⟨ha, hb⟩
  · exact .inl rfl
  cases a with
  | finite s a h1 =>
    have ha : a = 0 := ha
    subst ha
    cases b with
    | finite t b h2 =>
      have hb : b = 0 := hb
      subst hb
      cases x with
      | finite u c h3 =>
        rw [add_finite, add_finite, signed_zero, signed_zero]
        by_cases h0 : (0 : ℤ) + signed u c = 0
        · rw [h0]
          exact .inr ⟨store_zero .., store_zero ..⟩
        · rw [if_neg h0, if_neg h0]; exact .inl rfl
      | _ => exact .inl rfl
    | _ => exact hb.elim
  | _ => exact ha.elim

theorem add_comm' (a b : Single) : a.add b = b.add a := by
  cases a with
  | finite s a h1 =>
    cases b with
    | finite t b h2 => simp only [add_finite, Int.add_comm, Bool.and_comm]
    | _ => rfl
  | inf s =>
    cases b with
    | inf t => cases s <;> cases t <;> rfl
    | _ => rfl
  | nan => cases b <;> rfl

theorem same_mul_left {a b : Single} (x : Single) (h : a.same b) : (a.mul x).same (b.mul x) := by
  rcases h with rfl | ⟨ha, hb⟩
  · exact .inl rfl
  cases x with
  | finite u c h3 => exact .inr ⟨zero_mul' ha trivial, zero_mul' hb trivial⟩
  | inf u =>
    cases a with
    | finite s a h1 =>
      cases b with
      | finite t b h2 =>
        have ha : a = 0 := ha
        have hb : b = 0 := hb
        exact .inl (by simp only [Single.mul, ha, hb, if_true])
      | _ => exact hb.elim
    | _ => exact ha.elim
  | nan => cases a <;> cases b <;> exact .inl rfl

theorem same_plus {x y : Single} (h : x.same y) (hx : x.isPlus) (hy : y.isPlus) : x = y := by
  rcases h with h | ⟨h1, h2⟩
  · exact h
  cases x with
  | finite s a h3 =>
    cases y with
    | finite t b h4 =>
      have h1 : a = 0 := h1
      have h2 : b = 0 := h2
      have hx : s = false := hx
      have hy : t = false := hy
      subst h1 h2 hx hy
      rfl
    | _ => exact h2.elim
  | _ => exact h1.elim

theorem same_div_left {a b : Single} (x : Single) (h : a.same b) : (a.div x).same (b.div x) := by
  rcases h with rfl | ⟨ha, hb⟩
  · exact .inl rfl
  cases a with
  | finite s a h1 =>
    have ha : a = 0 := ha
    subst ha
    cases b with
    | finite t b h2 =>
      have hb : b = 0 := hb
      subst hb
      cases x with
      | finite u c h3 =>
        by_cases hc : 0 < c
        · simp only [Single.div, dif_pos hc, Nat.zero_mul]
          exact .inr ⟨store_zero .., store_zero ..⟩
        · simp only [Single.div, dif_neg hc, if_true]
          exact .inl rfl
      | inf u => exact .inr ⟨rfl, rfl⟩
      | nan => exact .inl rfl
    | _ => exact hb.elim
  | _ => exact ha.elim

theorem mul_one' (a : Single) : a.mul Single.one = a := by
  cases a with
  | finite s k h =>
    show round32 (s ^^ false) (k * 2 ^ 149) (2 ^ 149) _ = _
    rw [Bool.xor_false]
    exact round32_eq (round_has k _ (by positivity) h) h
  | inf s =>
    show (if 2 ^ 149 = 0 then Single.nan else .inf (s ^^ false)) = _
    rw [if_neg (by positivity), Bool.xor_false]
  | nan => rfl

theorem plus_add' {a b : Single} (ha : a.isPlus) (hb : b.isPlus) : (a.add b).isPlus := by
  cases a with
  | finite s a h1 =>
    have ha : s = false := ha
    subst ha
    cases b with
    | finite t b h2 =>
      have hb : t = false := hb
      subst hb
      have h : (if signed false a + signed false b = 0 then false && false
          else decide (signed false a + signed false b < 0)) = false := by
        have : ¬ signed false a + signed false b < 0 := by
          simp only [signed, Bool.false_eq_true, if_false]; omega
        simp [this]
      rw [add_finite, h]
      exact store_plus ..
    | _ => exact hb
  | inf s =>
    have ha : s = false := ha
    subst ha
    cases b with
    | inf t =>
      have hb : t = false := hb
      subst hb
      rfl
    | _ => first | rfl | trivial
  | nan => trivial

theorem plus_mul' {a b : Single} (ha : a.isPlus) (hb : b.isPlus) : (a.mul b).isPlus := by
  cases a with
  | finite s a h1 =>
    have ha : s = false := ha
    subst ha
    cases b with
    | finite t b h2 =>
      have hb : t = false := hb
      subst hb
      exact store_plus bits32 (a * b) (2 ^ 149) (by positivity) id
    | inf t =>
      have hb : t = false := hb
      subst hb
      simp only [Single.mul]
      split <;> first | trivial | rfl
    | nan => trivial
  | inf s =>
    have ha : s = false := ha
    subst ha
    cases b with
    | finite t b h2 =>
      have hb : t = false := hb
      subst hb
      simp only [Single.mul]
      split <;> first | trivial | rfl
    | inf t =>
      have hb : t = false := hb
      subst hb
      rfl
    | nan => trivial
  | nan => trivial

theorem not_less (a : Single) : a.less (.inf true) = false := by
  cases a with
  | inf s => cases s <;> rfl
  | _ => rfl

theorem sub_self' {a : Single} (h : a.isFinite) : a.sub a = zero false := by
  cases a with
  | finite s k hk =>
    show Single.add (.finite s k hk) (.finite (!s) k hk) = _
    have h0 : signed s k + signed (!s) k = 0 := by cases s <;> simp [signed]
    have h1 : (s && !s) = false := by cases s <;> rfl
    rw [add_finite, h0, if_pos rfl, h1]
    exact round32_eq (round_zero _ _) has_zero
  | _ => exact h.elim

theorem minusInf_add' {a : Single} (h : a.isFinite) : Single.add (.inf true) a = .inf true := by
  cases a with
  | finite => rfl
  | _ => exact h.elim

theorem largest_mem' (a : Single) (l : List Single) :
    l.foldl Single.larger a = a ∨ l.foldl Single.larger a ∈ l := by
  induction l generalizing a with
  | nil => exact .inl rfl
  | cons x l ih =>
    rw [List.foldl_cons]
    rcases ih (a.larger x) with h | h
    · rw [h]
      unfold Single.larger
      split
      · exact .inr List.mem_cons_self
      · exact .inl rfl
    · exact .inr (List.mem_cons_of_mem _ h)

theorem largest_hidden' (a : Single) (l : List Single) (h : ∀ x ∈ l, x = .inf true) :
    l.foldl Single.larger a = a := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    have hx : a.larger x = a := by
      rw [h x List.mem_cons_self, Single.larger, not_less]; rfl
    rw [List.foldl_cons, hx]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

def masked (exp : Single → Single) (he : Single.Exp exp) : Masked.Chip Single where
  add := Single.add
  mul := Single.mul
  exp := exp
  convert := Single.convert
  less a b := Single.less a b = true
  start := zero false
  minusInf := .inf true
  finite := Single.isFinite
  positive := Single.isPositive
  zero := Single.isZero
  total t := t ≠ zero true
  minusInf_add := minusInf_add'
  minusInf_mul {a} h := by
    cases a with
    | finite s k hk =>
      obtain ⟨rfl, h0⟩ : s = false ∧ 0 < k := h
      simp only [Single.mul, if_neg h0.ne']
      rfl
    | inf s =>
      have h : s = false := h
      subst h
      rfl
    | nan => exact h.elim
  minusInf_convert _ := rfl
  exp_minusInf := by rw [he.at_minus_inf]; rfl
  zero_mul := zero_mul'
  zero_convert := zero_convert'
  total_start := by
    intro e
    unfold zero at e
    injection e with e1
    exact Bool.noConfusion e1
  total_add := add_total
  add_zero := add_zero_total
  not_less_minusInf a := by rw [not_less]; exact Bool.noConfusion

def signedKernel (exp : Single → Single) (he : Single.Exp exp) : SignedKernel.Chip Single where
  add := Single.add
  mul := Single.mul
  div := Single.div
  half := Single.convert true
  ratio score top := exp (score.sub top)
  largest a l := l.foldl Single.larger a
  one := Single.one
  minusInf := .inf true
  finite := Single.isFinite
  zero := Single.isZero
  nan x := x = .nan
  plus := Single.isPlus
  same := Single.same
  same_equal := same_equal'
  same_add {a b x y} h g := by
    refine same_equal'.trans (same_add_left x h) ?_
    rw [add_comm' b x, add_comm' b y]
    exact same_add_left b g
  same_mul {a b x y} h g := by
    refine same_equal'.trans (same_mul_left x h) ?_
    rw [mul_comm' b x, mul_comm' b y]
    exact same_mul_left b g
  same_div {a b x y} h g hx hy := by
    rw [same_plus g hx hy]
    exact same_div_left y h
  same_nan h g := .inl (h.trans g.symm)
  nan_add {a b} h := by
    rcases h with rfl | rfl
    · rfl
    · cases a <;> rfl
  nan_mul h := by subst h; rfl
  nan_div {a b} h := by subst h; cases a <;> rfl
  mul_one a := .inl (mul_one' a)
  add_zero := add_zero_same
  zero_mul := zero_mul'
  zero_half := zero_convert' true
  plus_add := plus_add'
  plus_mul := plus_mul'
  plus_ratio _ _ := he.plus _
  largest_mem := largest_mem'
  largest_hidden {a l} _ h := largest_hidden' a l h
  ratio_self h := by rw [sub_self' h]; exact he.at_zero false
  ratio_hidden {a} h := by
    have : Single.sub (.inf true) a = .inf true := by
      cases a with
      | finite => rfl
      | _ => exact h.elim
    rw [this, he.at_minus_inf]; rfl
  ratio_bad {a} h := by
    have : a.sub a = .nan := by
      cases a with
      | finite => exact (h trivial).elim
      | inf s => cases s <;> rfl
      | nan => rfl
    rw [this]; exact he.at_nan

end RoundedProof

theorem proof : Claim := fun exp he =>
  ⟨⟨RoundedProof.masked exp he, rfl, rfl, rfl, rfl, fun _ _ => Iff.rfl, rfl, rfl, rfl, rfl, rfl⟩,
   ⟨RoundedProof.signedKernel exp he, rfl, rfl, rfl, rfl, fun _ _ => rfl, fun _ _ => rfl, rfl, rfl, rfl, rfl, rfl,
    rfl⟩⟩
