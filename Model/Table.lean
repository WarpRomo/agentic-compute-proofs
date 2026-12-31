import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.LinearAlgebra.Matrix.Notation

/-! A table that fades and gets a column times a row added, once per token. -/

open Matrix Finset

namespace ComputeProofs

variable {R m n : Type*} [CommRing R]

/-- The table after `t` tokens, changed token by token. `vecMulVec c r` is column times row. -/
def table (old : Matrix m n R) (fade : ℕ → R) (column : ℕ → m → R) (row : ℕ → n → R) :
    ℕ → Matrix m n R
  | 0 => old
  | t + 1 => fade t • table old fade column row t + vecMulVec (column t) (row t)

/-- What is left at token `t` of something written before token `s`: the product of the fades
`s, s + 1, ..., t - 1`. It is 1 when there are none. -/
def left (fade : ℕ → R) (s t : ℕ) : R := ∏ i ∈ Ico s t, fade i

/-- The short way to read: the old table times the reading row, plus a few products of vectors.
`cols` only has to be known up to token `t`. -/
def shortReading [Fintype n] (old : Matrix m n R) (fade : ℕ → R) (cols : ℕ → m → R)
    (row : ℕ → n → R) (t : ℕ) (q : n → R) : m → R :=
  left fade 0 t • (old *ᵥ q) + ∑ s ∈ range t, (left fade (s + 1) t * (row s ⬝ᵥ q)) • cols s

end ComputeProofs
