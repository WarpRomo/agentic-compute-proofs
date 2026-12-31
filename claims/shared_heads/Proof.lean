import Claim
import Model.Tools

open ComputeProofs Loops

theorem over_value (known : String → ℤ) (size : ℕ) :
    ∀ n q : Length, n.over size = some q → n.value known = q.value known * size := by
  intro n
  induction n with
  | num n =>
    intro q h
    simp only [Length.over] at h
    split at h
    · rename_i h0
      cases h
      exact (Int.ediv_mul_cancel (Int.dvd_of_emod_eq_zero h0)).symm
    · cases h
  | unknown s => intro q h; cases h
  | add a b iha ihb =>
    intro q h
    cases ha : a.over size with
    | none => simp [Length.over, ha] at h
    | some a' =>
      cases hb : b.over size with
      | none => simp [Length.over, ha, hb] at h
      | some b' =>
        simp [Length.over, ha, hb] at h
        subst h
        simp only [Length.value, iha _ ha, ihb _ hb]
        ring
  | mul a b iha ihb =>
    intro q h
    cases ha : a.over size with
    | some a' =>
      simp [Length.over, ha] at h
      subst h
      simp only [Length.value, iha _ ha]
      ring
    | none =>
      cases hb : b.over size with
      | none => simp [Length.over, ha, hb] at h
      | some b' =>
        simp [Length.over, ha, hb] at h
        subst h
        simp only [Length.value, ihb _ hb]
        ring

theorem toNat_mul_size (z : ℤ) (size : ℕ) : (z * size).toNat = z.toNat * size := by
  rcases le_total 0 z with h | h
  · obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le h
    rw [← Int.natCast_mul, Int.toNat_natCast, Int.toNat_natCast]
  · rw [Int.toNat_of_nonpos h, Int.toNat_of_nonpos
      (mul_nonpos_of_nonpos_of_nonneg h (Int.natCast_nonneg size)), Nat.zero_mul]

theorem range_split {β : Type} (f : ℕ → List β) (size q : ℕ) :
    (List.range (q * size)).flatMap f =
      (List.range q).flatMap fun k => (List.range size).flatMap fun r => f (k * size + r) := by
  induction q with
  | zero => simp
  | succ q ih =>
    rw [Nat.succ_mul, List.range_add, List.flatMap_append, ih, List.range_succ,
      List.flatMap_append]
    simp [List.flatMap_map]

theorem split_run {V : Type} (m : Meaning V) (known : String → ℤ) (id size new : ℕ)
    (hne : id ≠ new) : ∀ (g : Graph) (inside : Bool) (p p' : ℕ → ℤ),
      unused new g = true → fits id size inside g = true →
      (∀ i, i ≠ id → i ≠ new → p' i = p i) →
      (inside = true → p' id * size + p' new = p id) →
      run m known p' (split id size new g) = run m known p g := by
  intro g
  induction g with
  | num z => intros; rfl
  | none => intros; rfl
  | «at» i =>
    intro inside p p' hu hf h1 h2
    simp only [unused, bne_iff_ne, ne_eq] at hu
    by_cases hi : i = id
    · subst hi
      have : inside = true := by simpa [fits] using hf
      simp [split, run, m.mul, m.add, h2 this]
    · simp [split, run, hi, h1 i hi hu]
  | op name a b iha ihb =>
    intro inside p p' hu hf h1 h2
    simp only [unused, fits, Bool.and_eq_true] at hu hf
    simp only [split, run]
    rw [iha inside p p' hu.1 hf.1 h1 h2, ihb inside p p' hu.2 hf.2 h1 h2]
  | loop i n body ih =>
    intro inside p p' hu hf h1 h2
    simp only [unused, Bool.and_eq_true, bne_iff_ne, ne_eq] at hu
    by_cases hi : i = id
    · subst hi
      simp only [fits, ite_true, Bool.and_eq_true] at hf
      obtain ⟨q, hq⟩ := Option.isSome_iff_exists.mp hf.1
      have hlen : (n.value known).toNat = (q.value known).toNat * size := by
        rw [over_value known size n q hq, toNat_mul_size]
      simp only [split, ite_true, hq, Option.getD_some, run, Length.value, Int.toNat_natCast]
      rw [hlen, range_split]
      congr 1; funext k
      congr 1; funext r
      apply ih true _ _ hu.2 hf.2
      · intro j hj hj'
        simp [Function.update_of_ne, hj, hj', h1 j hj hj']
      · intro _
        simp [Function.update_of_ne, hne]
    · simp only [fits, hi, ite_false] at hf
      simp only [split, hi, ite_false, run]
      congr 1; funext k
      apply ih inside _ _ hu.2 hf
      · intro j hj hj'
        by_cases hji : j = i
        · subst hji; simp
        · simp [Function.update_of_ne, hji, h1 j hj hj']
      · intro hin
        have := h2 hin
        rw [Function.update_of_ne (Ne.symm hi), Function.update_of_ne (Ne.symm hu.1),
          Function.update_of_ne (Ne.symm hi)]
        exact this

theorem proof : Claim := by
  intro cuts
  induction cuts with
  | nil => intro g new h V m known place; cases h; rfl
  | cons c cuts ih =>
    obtain ⟨id, size, nw⟩ := c
    intro g new h V m known place
    simp only [pass] at h
    split at h
    · rename_i hc
      rw [ih _ _ h V m known place]
      exact split_run m known id size nw hc.2.1 g false place place hc.2.2.1 hc.2.2.2
        (fun _ _ _ => rfl) (fun h => by cases h)
    · cases h
