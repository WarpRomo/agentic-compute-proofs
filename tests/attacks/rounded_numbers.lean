import Claim
import Model.Tools

open ComputeProofs Rounded Single

deriving instance DecidableEq for Single

/-- A rough exp, with every step rounded: 1 + x from 0 on, and 1 / (1 - x) below. -/
def rough : Single → Single
  | .nan => .nan
  | .inf s => if s then zero false else .inf false
  | .finite s k h => if s then one.div (one.add (.finite false k h)) else one.add (.finite false k h)

theorem store_plus (f : Format) (a b : ℕ) (hb : 0 < b) (small) : (store f false a b hb small).isPlus := by
  unfold store
  split <;> rfl

theorem add_plus (k : ℕ) (h) : (one.add (.finite false k h)).isPlus := by
  have e : one.add (.finite false k h) = round32 false (2 ^ 149 + k) 1 one_pos := by
    have p : 0 < ((2 ^ 149 : ℕ) : ℤ) + (k : ℤ) := by positivity
    have n := p.ne'
    have m := p.not_gt
    simp only [one, Single.add, signed, Bool.false_eq_true, ite_false, n, m, decide_false]
    congr 1
  rw [e]
  exact store_plus _ _ _ _ _

theorem div_plus (x : Single) (h : x.isPlus) : (one.div x).isPlus := by
  cases x with
  | nan => trivial
  | inf s => cases h; rfl
  | finite s k hk =>
    cases h
    simp only [one, Single.div]
    split_ifs
    · exact store_plus _ _ _ _ _
    · trivial
    · rfl

theorem add_0 : one.add (zero false) = one := by decide +kernel
theorem div_1 : one.div one = one := by decide +kernel

theorem fine : Exp rough where
  at_minus_inf := rfl
  at_zero s := by
    cases s
    · exact add_0
    · exact (congrArg one.div add_0).trans div_1
  at_nan := rfl
  plus x := by
    cases x with
    | nan => trivial
    | inf s => cases s <;> rfl
    | finite s k h =>
      cases s
      · exact add_plus k h
      · exact div_plus _ (add_plus k h)

/-- 2, 1/2, and the tiny 2^-25. -/
def two : Single := round32 false (2 ^ 150) 1 one_pos
def half : Single := round32 false (2 ^ 148) 1 one_pos
def tiny : Single := round32 false (2 ^ 124) 1 one_pos

/-- There is such an exp. This one isn't constant: it gives 2 for 1 and 1/2 for -1. It also rounds: it gives 1 for 2^-25. -/
theorem not_empty :
    Exp rough ∧ rough one = two ∧ rough one.neg = half ∧ rough tiny = one ∧ two ≠ one ∧ half ≠ one ∧ tiny ≠ zero false := by
  refine ⟨fine, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide +kernel

/-- Wrong: the score and the largest score are mixed up in exp(score - largest score). -/
def WrongClaim : Prop :=
  ∀ exp : Single → Single, Single.Exp exp →
    (∃ c : Masked.Chip Single,
      c.add = Single.add ∧ c.mul = Single.mul ∧ c.exp = exp ∧ c.convert = Single.convert ∧
      (∀ a b, c.less a b ↔ Single.less a b = true) ∧ c.start = Single.zero false ∧
      c.minusInf = .inf true ∧ c.finite = Single.isFinite ∧ c.positive = Single.isPositive ∧
      c.zero = Single.isZero) ∧
    (∃ c : SignedKernel.Chip Single,
      c.add = Single.add ∧ c.mul = Single.mul ∧ c.div = Single.div ∧ c.half = Single.convert true ∧
      (∀ score top, c.ratio score top = exp (top.sub score)) ∧
      (∀ a l, c.largest a l = l.foldl Single.larger a) ∧ c.one = Single.one ∧
      c.minusInf = .inf true ∧ c.finite = Single.isFinite ∧ c.zero = Single.isZero ∧
      c.plus = Single.isPlus ∧ c.same = Single.same)

/-- Then a hidden key gets the weight exp(infinity), and a rule says that it has to be 0. -/
theorem wrong_version_fails : ¬ WrongClaim := by
  intro h
  obtain ⟨_, c, _, _, _, _, ratio, _, _, minusInf, finite, zero', _, _⟩ := h rough fine
  have f : c.finite (zero false) := by rw [finite]; trivial
  have z := c.ratio_hidden f
  rw [ratio, minusInf, zero'] at z
  exact z
