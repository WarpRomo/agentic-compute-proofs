import Claim
import Model.Tools

open ComputeProofs Loops

theorem flatMap_swap {α β γ : Type} (l : List α) (k : List β) (f : α → β → List γ) :
    (l.flatMap fun a => k.flatMap fun b => f a b).Perm
      (k.flatMap fun b => l.flatMap fun a => f a b) := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.flatMap_cons]
    exact (List.Perm.append_left _ ih).trans (List.flatMap_append_perm k _ _)

theorem nest_perm (body : Graph) {others loops : List (ℕ × Length)} (h : others.Perm loops) :
    (others.map Prod.fst).Nodup →
      ∀ (V : Type) (m : Meaning V) (known : String → ℤ) (place : ℕ → ℤ),
        (run m known place (nest others body)).Perm (run m known place (nest loops body)) := by
  induction h with
  | nil => intro _ V m known place; exact List.Perm.refl _
  | cons x _ ih =>
    intro hn V m known place
    rw [List.map_cons, List.nodup_cons] at hn
    exact List.Perm.flatMap_left _ fun step _ => ih hn.2 V m known _
  | swap x y l =>
    intro hn V m known place
    have hne : y.1 ≠ x.1 := by
      intro e
      simp [e] at hn
    simp only [nest, List.foldr_cons, run]
    refine (flatMap_swap _ _ _).trans (List.Perm.of_eq ?_)
    simp only [Function.update_comm hne]
  | trans h₁ _ ih₁ ih₂ =>
    intro hn V m known place
    exact (ih₁ hn V m known place).trans
      (ih₂ ((h₁.map Prod.fst).nodup_iff.mp hn) V m known place)

theorem proof : Claim := by
  intro loops others body hn h
  exact nest_perm body h ((h.map Prod.fst).nodup_iff.mpr hn)
