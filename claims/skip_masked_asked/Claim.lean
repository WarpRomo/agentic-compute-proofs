import Model.Asked

open ComputeProofs Asked

/-- The old version. -/
def before {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (hidden : ℕ → Bool) (value : ℕ → F) (shift : F) (scale : F) : F :=
  let loop : F := (List.range n).foldl (fun (s : F) i => let s1 : F := (score i); let h : Bool := (hidden i); let v : F := (value i); let total : F := (s + ((Calc.exp (((if h then (-Calc.inf) else s1) + shift) * scale)) * v)); (total)) ((Calc.rat (0)))
  loop

/-- The new version. -/
def after {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (hidden : ℕ → Bool) (value : ℕ → F) (shift : F) (scale : F) : F :=
  let loop : F := (List.range n).foldl (fun (s : F) i => let s1 : F := (score i); let h : Bool := (hidden i); let v : F := (value i); let test : Bool := (!h); let total : F := (s + ((Calc.exp ((s1 + shift) * scale)) * v)); let total2 : F := (if test then total else s); (total2)) ((Calc.rat (0)))
  loop

/-- What has to be true before the new version is used. -/
def applies {F : Type} [Calc F] (n : ℕ) (score : ℕ → F) (hidden : ℕ → Bool) (value : ℕ → F) (shift : F) (scale : F) : Bool :=
  ((((Calc.less (Calc.rat (0)) scale) && (Calc.less scale Calc.inf)) && (isFinite shift)) && (every n fun k => (isFinite (value k))))

/-- Without rounding, the new version gives the same numbers as the old one, for every input that the question allows, also with infinity and NaN. -/
def Claim : Prop :=
  ∀ (n : ℕ) (score : ℕ → Ieee ℝ) (hidden : ℕ → Bool) (value : ℕ → Ieee ℝ) (shift : Ieee ℝ) (scale : Ieee ℝ),
    1 ≤ n →
    (∀ i0 < n, (score i0).Fits (2 ^ 1024 - 2 ^ 971)) →
    (∀ i0 < n, (value i0).Fits (2 ^ 1024 - 2 ^ 971)) →
    ((shift).Fits (2 ^ 1024 - 2 ^ 971)) →
    ((scale).Fits (2 ^ 1024 - 2 ^ 971)) →
    applies n score hidden value shift scale = true →
    Ieee.Same (before n score hidden value shift scale) (after n score hidden value shift scale)
