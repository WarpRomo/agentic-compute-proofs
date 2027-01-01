import Model.Rounding

open ComputeProofs Rounding

/-- For every program in this small language, `limits` is right: however the chip rounds within its rules, its
answer is off by at most what `limits` says. -/
def Claim : Prop := ∀ p : Program, Right p
