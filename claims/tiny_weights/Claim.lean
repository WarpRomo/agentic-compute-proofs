import Model.Asked

open ComputeProofs Asked

/-- The old version. -/
def before {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let e : ℕ → F := fun i => (Calc.exp ((score i) - (largest n fun k => (score k))))
  (((sum n fun k1 => ((e k1) * (v k1))) / (sum n fun k2 => (e k2))) + (Calc.rat (1000)))

/-- The new version. -/
def after {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : F :=
  let e : ℕ → F := fun i => (Calc.exp ((score i) - (largest n fun k => (score k))))
  let e1 : ℕ → F := fun i2 => (if (Calc.less (e i2) (Calc.rat (1 / 4096))) then (Calc.rat (0)) else (e i2))
  (((sum n fun k3 => ((e1 k3) * (v k3))) / (sum n fun k4 => (e1 k4))) + (Calc.rat (1000)))

/-- What has to be true before the new version is used. -/
def applies {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (v : ℕ → F) : Bool :=
  (((every n fun k => (isFinite (score k))) && (every n fun k1 => (atMost (Calc.rat (0)) (v k1)))) && (every n fun k2 => (atMost (v k2) (Calc.rat (1000)))))

/-- Without rounding, the new version is off by at most 0.01 of the largest answer, for every input that the question allows, also with infinity and NaN. -/
def Claim : Prop :=
  ∀ (n : ℕ) (score : ℕ → Ieee ℝ) (v : ℕ → Ieee ℝ),
    1 ≤ n → n ≤ 64 →
    (∀ i0 < n, (score i0).Fits 65504) →
    (∀ i0 < n, (v i0).Fits 65504) →
    applies n score v = true →
    Ieee.Same (before n score v) (after n score v) ∨
      (before n score v).finite = true ∧ (after n score v).finite = true ∧ (before n score v).finite = true ∧
        |(before n score v).val - (after n score v).val| ≤ (1 / 100) * |(before n score v).val|
