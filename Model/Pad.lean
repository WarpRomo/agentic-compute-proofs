import Model.Softmax

/-! Copying into a larger table, cutting the extra part off, and softmax attention on tables. -/

open Matrix Finset

namespace ComputeProofs

variable {R : Type*}

/-- `x` in a larger table, with zeros at the end of rows and columns. -/
def pad [Zero R] {a b : ℕ} (A B : ℕ) (x : Matrix (Fin a) (Fin b) R) : Matrix (Fin A) (Fin B) R :=
  fun i j => if h : i.val < a ∧ j.val < b then x ⟨i, h.1⟩ ⟨j, h.2⟩ else 0

/-- The first `a` rows and `b` columns. -/
def cut {a A b B : ℕ} (ha : a ≤ A) (hb : b ≤ B) (x : Matrix (Fin A) (Fin B) R) :
    Matrix (Fin a) (Fin b) R :=
  fun i j => x (Fin.castLE ha i) (Fin.castLE hb j)

end ComputeProofs

namespace ComputeProofs.EvenSizes

/-- Softmax attention, one row per query. `f` is what is done to each product of a query and a key,
such as dividing by the square root of the size. `shown i j` says if query `i` may see key `j`. -/
noncomputable def attend {a k n d : ℕ} (f : ℝ → ℝ) (shown : Fin a → Fin k → Prop)
    [∀ i j, Decidable (shown i j)] (q : Matrix (Fin a) (Fin n) ℝ) (keys : Matrix (Fin k) (Fin n) ℝ)
    (v : Matrix (Fin k) (Fin d) ℝ) : Matrix (Fin a) (Fin d) ℝ :=
  fun i => attention (fun j => if shown i j then ((f ((q * keysᵀ) i j) : ℝ) : WithBot ℝ) else ⊥) v

end ComputeProofs.EvenSizes
