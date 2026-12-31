import ComputeProofs.General.Pad

/-!
# `even_sizes`: round uneven sizes up

The pass `even_sizes` in agentic-attention copies inputs into slightly larger tables, multiplies
those, and drops the extra answers. For a plain matrix multiply that is `cut_mul_pad`. Here is all
of softmax attention at once: queries, keys, values and numbers per key may all grow.
-/

open Matrix

namespace ComputeProofs.EvenSizes

/-- **Main result.** Pad queries, keys and values with zeros, hide the extra keys, and drop the
extra answers: nothing changes. The larger mask must agree with the old one on the old queries and
keys (`mask`) and hide every extra key from them (`hidden`). What it does for extra queries doesn't
matter, since those answers are dropped. -/
theorem same {a k n d A K N D : ℕ} (ha : a ≤ A) (hk : k ≤ K) (hn : n ≤ N) (hd : d ≤ D)
    (f : ℝ → ℝ) (shown : Fin a → Fin k → Prop) (shown' : Fin A → Fin K → Prop)
    [∀ i j, Decidable (shown i j)] [∀ i j, Decidable (shown' i j)]
    (mask : ∀ i j, shown' (Fin.castLE ha i) (Fin.castLE hk j) ↔ shown i j)
    (hidden : ∀ i j, k ≤ j.val → ¬ shown' (Fin.castLE ha i) j)
    (q : Matrix (Fin a) (Fin n) ℝ) (keys : Matrix (Fin k) (Fin n) ℝ)
    (v : Matrix (Fin k) (Fin d) ℝ) :
    cut ha hd (attend f shown' (pad A N q) (pad K N keys) (pad K D v)) =
      attend f shown q keys v := by
  have turned : (pad K N keys)ᵀ = pad N K keysᵀ := by
    ext i j; simp [pad, and_comm]
  have product : ∀ i j, (pad A N q * (pad K N keys)ᵀ) (Fin.castLE ha i) (Fin.castLE hk j) =
      (q * keysᵀ) i j := fun i j => by
    rw [turned]; exact congrFun (congrFun (cut_mul_pad ha hn hk q keysᵀ) i) j
  ext i x
  have key := (attention_extra_keys (d := Fin d) hk
    (fun j => if shown i j then ((f ((q * keysᵀ) i j) : ℝ) : WithBot ℝ) else ⊥) v
    (fun j => if shown' (Fin.castLE ha i) j then
      ((f ((pad A N q * (pad K N keys)ᵀ) (Fin.castLE ha i) j) : ℝ) : WithBot ℝ) else ⊥)
    (fun j x => pad K D v j (Fin.castLE hd x))
    (fun j => by simp only [mask, product]) (fun j => by ext x; exact pad_castLE hk hd v j x)
    (fun j hj => ite_eq_right (hidden i j hj))).2.2
  have := congrFun key x
  simpa [cut, attend, attention, weighted, Finset.sum_apply] using this

end ComputeProofs.EvenSizes
