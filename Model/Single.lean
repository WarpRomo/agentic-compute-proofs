import Mathlib.Data.Nat.Size
import Mathlib.Tactic

/-!
# Rounded 32-bit numbers, as in IEEE 754

Numbers with 24 binary digits, infinity, NaN, and two zeros. Each step works out the exact result and
rounds it once, to the nearest number, and to the even one if two are equally near. All functions can
be run, and `tests/test_single.py` compares them with NumPy.

A finite number is a sign and a whole number of units of `2^-149`, the smallest 32-bit number. All NaNs
are one here. A 16-bit number is kept as the 32-bit number with the same value, and `convert` rounds to it.
-/

namespace ComputeProofs.Rounded

/-- A number format: how many binary digits, the smallest step (`2^low` units), and the largest number, in units. -/
structure Format where
  digits : ℕ
  low : ℕ
  most : ℕ

def bits32 : Format := ⟨24, 0, (2 ^ 24 - 1) * 2 ^ 253⟩
def bits16 : Format := ⟨11, 125, (2 ^ 11 - 1) * 2 ^ 154⟩

/-- `a / b` to the nearest whole number, and to the even one if two are equally near. -/
def nearest (a b : ℕ) : ℕ :=
  if b < 2 * (a % b) ∨ (2 * (a % b) = b ∧ (a / b) % 2 = 1) then a / b + 1 else a / b

/-- The distance between neighbours at `a / b` is `2 ^ place`. -/
def Format.place (f : Format) (a b : ℕ) : ℕ := max f.low ((a / b).size - f.digits)

/-- `a / b` units, rounded to this format as if it had no largest number. -/
def Format.round (f : Format) (a b : ℕ) : ℕ := nearest a (b * 2 ^ f.place a b) * 2 ^ f.place a b

/-- `k` units is a number of this format. -/
def Format.Has (f : Format) (k : ℕ) : Prop :=
  k ≤ f.most ∧ ∃ m place, f.low ≤ place ∧ m ≤ 2 ^ f.digits ∧ k = m * 2 ^ place

theorem nearest_le {a b n : ℕ} (hb : 0 < b) (h : a < n * b) : nearest a b ≤ n := by
  have : a / b < n := (Nat.div_lt_iff_lt_mul hb).2 h
  unfold nearest
  split <;> omega

theorem Format.has_round (f : Format) {a b : ℕ} (hb : 0 < b) (h : f.round a b ≤ f.most) :
    f.Has (f.round a b) := by
  refine ⟨h, _, _, le_max_left _ _, nearest_le (by positivity) ?_, rfl⟩
  have h1 : a / b < 2 ^ (a / b).size := Nat.lt_size_self _
  have h2 : (a / b).size ≤ f.digits + f.place a b := by unfold Format.place; omega
  have h3 : a / b < 2 ^ (f.digits + f.place a b) := h1.trans_le (Nat.pow_le_pow_right (by norm_num) h2)
  have h4 := (Nat.div_lt_iff_lt_mul hb).1 h3
  calc a < 2 ^ (f.digits + f.place a b) * b := h4
    _ = 2 ^ f.digits * (b * 2 ^ f.place a b) := by rw [pow_add]; ring

/-- A 32-bit number. `minus` is its sign, also for 0. -/
inductive Single
  | finite (minus : Bool) (units : ℕ) (has : bits32.Has units)
  | inf (minus : Bool)
  | nan

namespace Single

/-- `a / b` units with this sign, rounded. Too large becomes infinity. -/
def store (f : Format) (minus : Bool) (a b : ℕ) (hb : 0 < b)
    (small : f.Has (f.round a b) → bits32.Has (f.round a b)) : Single :=
  if h : f.round a b ≤ f.most then .finite minus (f.round a b) (small (f.has_round hb h)) else .inf minus

def round32 (minus : Bool) (a b : ℕ) (hb : 0 < b) : Single := store bits32 minus a b hb id

theorem wide {k : ℕ} (h : bits16.Has k) : bits32.Has k := by
  obtain ⟨h, m, place, _, hm, rfl⟩ := h
  refine ⟨h.trans (by norm_num [bits16, bits32]), m, place, Nat.zero_le _, hm.trans ?_, rfl⟩
  norm_num [bits16, bits32]

theorem has_zero : bits32.Has 0 := ⟨Nat.zero_le _, 0, 0, le_rfl, Nat.zero_le _, rfl⟩

def zero (minus : Bool) : Single := .finite minus 0 has_zero

/-- The value in units, with its sign. -/
def signed (minus : Bool) (units : ℕ) : ℤ := if minus then -units else units

/-- `a + b`. The result is -0 only if both are -0, or if it was. -/
def add : Single → Single → Single
  | .nan, _ | _, .nan => .nan
  | .inf s, .inf t => if s = t then .inf s else .nan
  | .inf s, _ | _, .inf s => .inf s
  | .finite s a _, .finite t b _ =>
    let sum := signed s a + signed t b
    round32 (if sum = 0 then s && t else decide (sum < 0)) sum.natAbs 1 one_pos

/-- `a * b`. 0 times infinity is NaN. -/
def mul : Single → Single → Single
  | .nan, _ | _, .nan => .nan
  | .inf s, .inf t => .inf (s ^^ t)
  | .inf s, .finite t k _ | .finite s k _, .inf t => if k = 0 then .nan else .inf (s ^^ t)
  | .finite s a _, .finite t b _ => round32 (s ^^ t) (a * b) (2 ^ 149) (by positivity)

/-- `a / b`. A number divided by 0 is infinity, 0 / 0 is NaN. -/
def div : Single → Single → Single
  | .nan, _ | _, .nan => .nan
  | .inf _, .inf _ => .nan
  | .inf s, .finite t _ _ => .inf (s ^^ t)
  | .finite s _ _, .inf t => zero (s ^^ t)
  | .finite s a _, .finite t b _ =>
    if hb : 0 < b then round32 (s ^^ t) (a * 2 ^ 149) b hb else if a = 0 then .nan else .inf (s ^^ t)

def neg : Single → Single
  | .finite s a h => .finite (!s) a h
  | .inf s => .inf (!s)
  | .nan => .nan

def sub (a b : Single) : Single := a.add b.neg

/-- To 16 bits, or to 32 bits, which changes nothing. -/
def convert (to16 : Bool) : Single → Single
  | .finite s a h => if to16 then store bits16 s a 1 one_pos wide else .finite s a h
  | x => x

/-- `a < b`. Every comparison with NaN is false, and 0 and -0 are equal. -/
def less : Single → Single → Bool
  | .nan, _ | _, .nan => false
  | .inf s, .inf t => s && !t
  | .inf s, _ => s
  | _, .inf t => !t
  | .finite s a _, .finite t b _ => decide (signed s a < signed t b)

/-- `(a < b) ? b : a` -/
def larger (a b : Single) : Single := if a.less b then b else a

theorem has_one : bits32.Has (2 ^ 149) :=
  ⟨by norm_num [bits32], 1, 149, Nat.zero_le _, by norm_num [bits32], by norm_num⟩

def one : Single := .finite false (2 ^ 149) has_one

def isFinite : Single → Prop
  | .finite .. => True
  | _ => False

def isZero : Single → Prop
  | .finite _ k _ => k = 0
  | _ => False

/-- Above 0, also infinity. -/
def isPositive : Single → Prop
  | .finite s k _ => s = false ∧ 0 < k
  | .inf s => s = false
  | .nan => False

/-- Without a minus sign: not below 0, and not -0. NaN has no sign here. -/
def isPlus : Single → Prop
  | .finite s .. | .inf s => s = false
  | .nan => True

/-- Equal, or both are 0 or -0, or both are NaN. -/
def same (a b : Single) : Prop := a = b ∨ (a.isZero ∧ b.isZero)

/-- What we ask of a chip's exp, which is only ever an approximation. -/
structure Exp (exp : Single → Single) : Prop where
  at_minus_inf : exp (.inf true) = zero false
  at_zero : ∀ s, exp (zero s) = one
  at_nan : exp .nan = .nan
  plus : ∀ x, (exp x).isPlus

end Single
end ComputeProofs.Rounded
