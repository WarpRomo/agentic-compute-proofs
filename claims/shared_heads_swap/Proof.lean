import Claim
import Model.Tools

open ComputeProofs Loops

theorem mem_of_lookup (l : List (ℕ × ℕ)) (i b : ℕ) (h : l.lookup i = some b) : (i, b) ∈ l := by
  induction l with
  | nil => simp at h
  | cons p l ih =>
    obtain ⟨x, y⟩ := p
    by_cases e : i = x
    · subst e
      simp at h
      simp [h]
    · have e' : (i == x) = false := by simpa using e
      rw [List.lookup_cons, e'] at h
      exact List.mem_cons_of_mem _ (ih h)

theorem not_mem_of_lookup (l : List (ℕ × ℕ)) (i : ℕ) (h : l.lookup i = none) :
    i ∉ l.map Prod.fst := by
  induction l with
  | nil => simp
  | cons p l ih =>
    obtain ⟨x, y⟩ := p
    by_cases e : i = x
    · subst e
      simp at h
    · have e' : (i == x) = false := by simpa using e
      rw [List.lookup_cons, e'] at h
      rw [List.map_cons, List.mem_cons, not_or]
      exact ⟨e, ih h⟩

theorem newNumber_inj (l : List (ℕ × ℕ)) (h1 : (l.map Prod.fst).Nodup)
    (h2 : (l.map Prod.snd).Perm (l.map Prod.fst)) : Function.Injective (newNumber l) := by
  have h3 : (l.map Prod.snd).Nodup := h2.nodup_iff.mpr h1
  have key : ∀ i b, l.lookup i = some b → b ∈ l.map Prod.fst := fun i b h =>
    h2.mem_iff.mp (List.mem_map.mpr ⟨_, mem_of_lookup l i b h, rfl⟩)
  intro i j h
  unfold newNumber at h
  cases hi : l.lookup i with
  | none =>
    cases hj : l.lookup j with
    | none => simpa [hi, hj] using h
    | some b =>
      simp only [hi, hj, Option.getD_none, Option.getD_some] at h
      exact absurd (h ▸ key j b hj) (not_mem_of_lookup l i hi)
  | some a =>
    cases hj : l.lookup j with
    | none =>
      simp only [hi, hj, Option.getD_none, Option.getD_some] at h
      exact absurd (h ▸ key i a hi) (not_mem_of_lookup l j hj)
    | some b =>
      simp only [hi, hj, Option.getD_some] at h
      exact congrArg Prod.fst (List.inj_on_of_nodup_map h3
        (mem_of_lookup l i a hi) (mem_of_lookup l j b hj) h)

theorem run_renumber {V : Type} (m : Meaning V) (known : String → ℤ) (l : List (ℕ × ℕ))
    (inj : Function.Injective (newNumber l)) (g : Graph) :
    ∀ (inside : List ℕ) (p q : ℕ → ℤ), closed inside g = true →
      (∀ i ∈ inside, p (newNumber l i) = q i) →
      run m known p (renumber l g) = run m known q g := by
  induction g with
  | num z => intros; rfl
  | none => intros; rfl
  | «at» i =>
    intro inside p q hc h
    simp only [closed, List.contains_iff_mem] at hc
    simp [renumber, run, h i hc]
  | op name a b iha ihb =>
    intro inside p q hc h
    simp only [closed, Bool.and_eq_true] at hc
    simp only [renumber, run, iha inside p q hc.1 h, ihb inside p q hc.2 h]
  | loop i n body ih =>
    intro inside p q hc h
    simp only [renumber, run]
    congr 1
    funext step
    refine ih (i :: inside) _ _ hc fun j hj => ?_
    by_cases e : j = i
    · subst e; simp
    · rw [Function.update_of_ne (fun he => e (inj he)), Function.update_of_ne e]
      exact h j ((List.mem_cons.mp hj).resolve_left e)

theorem proof : Claim := by
  intro swaps g new hs V m known place
  unfold swap at hs
  split_ifs at hs with hc
  obtain ⟨h1, h2, h3⟩ := hc
  cases hs
  exact run_renumber m known swaps (newNumber_inj swaps h1 h2) g [] place place h3 (by simp)
