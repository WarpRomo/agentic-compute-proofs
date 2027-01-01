import Model.Asked

open ComputeProofs Asked

/-- The old version. -/
def before {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let e : ℕ → F := fun i => (Calc.exp ((score i) - (largest n fun k => (score k))))
  (sum n fun k1 => (((e k1) / (sum n fun k2 => (e k2))) * (v k1)))

/-- The new version. -/
def after {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let half : ℕ → F := fun i => ((score i) * (Calc.rat (1 / 2)))
  let e : ℕ → F := fun i1 => (Calc.exp ((half i1) - (largest n fun k => (half k))))
  let p : ℕ → F := fun i2 => (((e i2) / (sum n fun k3 => (e k3))) * (Calc.rat (64)))
  let w : ℕ → F := fun i4 => ((p i4) * (p i4))
  let share : F := ((Calc.rat (1)) / (sum n fun k5 => (w k5)))
  let plain : F := (sum n fun k6 => ((w k6) * (v k6)))
  let small : F := ((sum n fun k7 => ((w k7) * ((v k7) / (Calc.rat (4096))))) * share)
  let small8 : F := (if (Calc.less (Calc.abs small) (Calc.rat (4548635623644201 / 281474976710656))) then (smaller (larger small (Calc.rat (-2047 / 128))) (Calc.rat (2047 / 128))) else small)
  (if (Calc.less (Calc.abs plain) (Calc.rat (65000))) then (plain * share) else (small8 * (Calc.rat (4096))))

/-- Without rounding, the new version gives the same numbers as the old one, for every input that the question allows, also with infinity and NaN. -/
def Claim : Prop :=
  ∀ (n : ℕ) (score : ℕ → Ieee ℝ) (v : ℕ → Ieee ℝ),
    1 ≤ n → n ≤ 2048 →
    (∀ i0 < n, (score i0).Fits 65504) →
    (∀ i0 < n, (v i0).Fits 65504) →
    Ieee.Same (before n score v) (after n score v)
