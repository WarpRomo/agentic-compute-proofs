import Model.Table

/-! Two programs that keep a memory table: `plain` rewrites it for every token, `short` keeps the
old table and a list of changes. -/

open Matrix Finset

namespace ComputeProofs.SmallChanges

variable {R m n : Type*} [CommRing R] [Fintype n]

/-- What both programs are given. Fades and rows are known before the program starts, as the pass
requires. A column may be any function of what was read so far. -/
structure Program (R m n : Type*) where
  /-- the memory at the start -/
  old : Matrix m n R
  /-- how much token `t` keeps of the memory -/
  fade : ℕ → R
  /-- the row token `t` reads with before it writes -/
  ask : ℕ → n → R
  /-- the row token `t` writes with -/
  row : ℕ → n → R
  /-- the column token `t` writes. It gets all readings so far; those not made yet are 0. -/
  column : ℕ → (ℕ → m → R) → m → R

/-- `answers` with answer number `t` filled in. -/
def note (answers : ℕ → m → R) (t : ℕ) (x : m → R) : ℕ → m → R :=
  fun s => if s = t then x else answers s

/-- **The plain program.** It holds (memory, readings). Every token fades the whole memory, reads
it, and rewrites it. -/
def plain (p : Program R m n) : ℕ → Matrix m n R × (ℕ → m → R)
  | 0 => (p.old, fun _ => 0)
  | t + 1 =>
    let faded := p.fade t • (plain p t).1
    let readings := note (plain p t).2 t (faded *ᵥ p.ask t)
    (faded + vecMulVec (p.column t readings) (p.row t), readings)

/-- **The rewritten program.** It holds (columns, readings) and never builds a new memory. The only
thing it does with the old memory is multiply it with the reading rows. -/
def short (p : Program R m n) : ℕ → (ℕ → m → R) × (ℕ → m → R)
  | 0 => (fun _ => 0, fun _ => 0)
  | t + 1 =>
    let reading := left p.fade 0 (t + 1) • (p.old *ᵥ p.ask t) +
      ∑ s ∈ range t, (left p.fade (s + 1) (t + 1) * (p.row s ⬝ᵥ p.ask t)) • (short p t).1 s
    let readings := note (short p t).2 t reading
    (note (short p t).1 t (p.column t readings), readings)

/-- The memory the rewritten program makes once, at the end. -/
def finalMemory (p : Program R m n) (t : ℕ) : Matrix m n R :=
  left p.fade 0 t • p.old +
    ∑ s ∈ range t, left p.fade (s + 1) t • vecMulVec ((short p t).1 s) (p.row s)

end ComputeProofs.SmallChanges
