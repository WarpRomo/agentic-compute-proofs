import Model.Asked

open ComputeProofs Asked

/-- The old version. -/
def before {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let e : ℕ → F := fun i => (Calc.exp ((score i) - (largest n fun k => (score k))))
  (sum n fun k1 => (((e k1) / (sum n fun k2 => (e k2))) * (v k1)))

/-- The new version. -/
def after {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let e : ℕ → F := fun i => (Calc.exp ((score i) - (largest n fun k => (score k))))
  let total : F := (sum n fun k1 => (e k1))
  let plain : F := (sum n fun k2 => ((e k2) * (v k2)))
  let small : F := (sum n fun k3 => ((e k3) * ((v k3) / (Calc.rat (2048)))))
  (if (Calc.less (Calc.abs plain) (Calc.rat (65000))) then (plain / total) else ((if (Calc.less (Calc.abs (small / total)) (Calc.rat (2272910436938547 / 70368744177664))) then (smaller (larger (small / total) (Calc.rat (-2047 / 64))) (Calc.rat (2047 / 64))) else (small / total)) * (Calc.rat (2048))))

/-- Without rounding, the new version gives the same numbers as the old one, for every input that the question allows, also with infinity and NaN. -/
def Claim : Prop :=
  ∀ (n : ℕ) (score : ℕ → Ieee ℝ) (v : ℕ → Ieee ℝ),
    1 ≤ n → n ≤ 2048 →
    (∀ i0 < n, (score i0).Fits 65504) →
    (∀ i0 < n, (v i0).Fits 65504) →
    Ieee.Same (before n score v) (after n score v)
