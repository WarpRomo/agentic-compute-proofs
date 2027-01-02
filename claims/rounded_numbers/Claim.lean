import Model.Masked
import Model.SignedKernel
import Model.Single

open ComputeProofs Rounded

/-- Rounded 32-bit numbers as in IEEE 754, with any approximation of exp that is right at minus infinity, 0 and NaN and
never negative, follow both lists of rules: the ones for skipping hidden keys, and the ones for attention in one walk. -/
def Claim : Prop :=
  ∀ exp : Single → Single, Single.Exp exp →
    (∃ c : Masked.Chip Single,
      c.add = Single.add ∧ c.mul = Single.mul ∧ c.exp = exp ∧ c.convert = Single.convert ∧
      (∀ a b, c.less a b ↔ Single.less a b = true) ∧ c.start = Single.zero false ∧
      c.minusInf = .inf true ∧ c.finite = Single.isFinite ∧ c.positive = Single.isPositive ∧
      c.zero = Single.isZero) ∧
    (∃ c : SignedKernel.Chip Single,
      c.add = Single.add ∧ c.mul = Single.mul ∧ c.div = Single.div ∧ c.half = Single.convert true ∧
      (∀ score top, c.ratio score top = exp (score.sub top)) ∧
      (∀ a l, c.largest a l = l.foldl Single.larger a) ∧ c.one = Single.one ∧
      c.minusInf = .inf true ∧ c.finite = Single.isFinite ∧ c.zero = Single.isZero ∧
      c.plus = Single.isPlus ∧ c.same = Single.same)
