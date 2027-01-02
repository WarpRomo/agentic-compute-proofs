import Claim
import Model.Tools

open Finset

lemma term_bound (z u ρ l : ℝ) (hz : 0 ≤ z) (hu : |u| ≤ 1) (hρ : |ρ| ≤ 1)
    (hl : l = 0 ∨ (l = 1 ∧ z ≤ 8 / 125)) :
    (0.01619 * z ^ 2 + 0.0196 + l * z ^ 2) * (1 - ρ * u) ≤
      (0.03579 - ρ ^ 2 / 250) * z ^ 2 - (0.0392 + 0.06358 * ρ ^ 2) * (z - 1)
        - 0.03579 * ρ * (z ^ 2 * u - ρ * z ^ 2) := by
  obtain ⟨y, hy⟩ : ∃ y, y = ρ * u := ⟨_, rfl⟩
  have hy2 : y ^ 2 ≤ ρ ^ 2 := by
    have h1 : u ^ 2 ≤ 1 := by rw [← sq_abs]; nlinarith [abs_nonneg u]
    rw [hy, mul_pow]; nlinarith [sq_nonneg ρ]
  have hya : |y| ≤ 1 := by
    rw [hy, abs_mul]; nlinarith [abs_nonneg u, abs_nonneg ρ]
  have hy1 := abs_le.mp hya
  have hG : 0.03179 * y ^ 2 * (1 + (z - 1) ^ 2) ≤ 0.03179 * ρ ^ 2 * (1 + (z - 1) ^ 2) := by
    apply mul_le_mul_of_nonneg_right _ (by positivity); linarith
  have key : 0 ≤ 0.0196 * (z - 1) ^ 2 + 0.03179 * y ^ 2 * (1 + (z - 1) ^ 2)
      + 0.0196 * y * (1 - z ^ 2) - l * z ^ 2 * (1 - y) := by
    rcases hl with rfl | ⟨rfl, hz2⟩
    · have h1 : 0 ≤ (z - 1) ^ 2 * (1 / 3 - y + 1.6 * y ^ 2) :=
        mul_nonneg (sq_nonneg _) (by nlinarith [sq_nonneg (y - 1 / 3.2)])
      have h2 : 0 ≤ y ^ 2 * (z - 1) ^ 2 := by positivity
      nlinarith [sq_nonneg (z - 1 - 1.5 * y), sq_nonneg y]
    · have h1 : z ^ 2 ≤ 0.0041 := by nlinarith
      have h2 : 0.876 ≤ (z - 1) ^ 2 := by nlinarith
      have h3 : 0 ≤ z ^ 2 := sq_nonneg z
      have h4 : z ^ 2 * (1 - y) ≤ 0.0041 * (1 - y) :=
        mul_le_mul_of_nonneg_right h1 (by linarith)
      have h5 : 0 ≤ y ^ 2 * (z - 1) ^ 2 := by positivity
      have h6 : z ^ 2 * y ≤ 0.0041 := by nlinarith
      nlinarith [sq_nonneg (y + 0.2)]
  have e1 : ρ * u = y := hy.symm
  have e2 : (0.03579 - ρ ^ 2 / 250) * z ^ 2 - (0.0392 + 0.06358 * ρ ^ 2) * (z - 1)
        - 0.03579 * ρ * (z ^ 2 * u - ρ * z ^ 2) - (0.01619 * z ^ 2 + 0.0196 + l * z ^ 2) * (1 - ρ * u)
      = 0.0196 * (z - 1) ^ 2 + 0.03179 * ρ ^ 2 * (1 + (z - 1) ^ 2)
      + 0.0196 * (ρ * u) * (1 - z ^ 2) - l * z ^ 2 * (1 - ρ * u) := by ring
  rw [e1] at e2 ⊢
  linarith

lemma weight_bound (c s p w : ℝ) (hc : 0 < c) (hs : 0 ≤ s)
    (hp : (p = 0 ∧ s ≤ 1 / 16000) ∨ |p - c * s| ≤ 1 / 128 * (c * s))
    (hw : Rounds (1 / 2 ^ 11) ((64 * p) ^ 2) w) :
    ∃ l : ℝ, (l = 0 ∨ (l = 1 ∧ s ≤ 1 / 16000)) ∧
      |w - 4096 * c ^ 2 * s ^ 2| ≤ 0.01619 * (4096 * c ^ 2 * s ^ 2) + 1 / 2 ^ 14 + l * (4096 * c ^ 2 * s ^ 2) := by
  unfold Rounds at hw
  rw [abs_of_nonneg (sq_nonneg (64 * p))] at hw
  have hw' := abs_le.mp hw
  have hq : 0 ≤ 4096 * c ^ 2 * s ^ 2 := by positivity
  rcases hp with ⟨rfl, h⟩ | h
  · refine ⟨1, Or.inr ⟨rfl, h⟩, ?_⟩
    rw [abs_le]; constructor <;> norm_num at hw' ⊢ <;> linarith
  · refine ⟨0, Or.inl rfl, ?_⟩
    obtain ⟨a, ha⟩ : ∃ a, a = c * s := ⟨_, rfl⟩
    have ha0 : 0 ≤ a := by rw [ha]; positivity
    have e : 4096 * c ^ 2 * s ^ 2 = 4096 * a ^ 2 := by rw [ha]; ring
    rw [e]; rw [← ha] at h
    have h' := abs_le.mp h
    have h1 : p ^ 2 ≤ (129 / 128 * a) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
    have h2 : (127 / 128 * a) ^ 2 ≤ p ^ 2 := pow_le_pow_left₀ (by positivity) (by linarith) 2
    have h3 := sq_nonneg a
    rw [abs_le]; constructor <;> norm_num at hw' ⊢ <;> nlinarith

/-- The last steps, with plain numbers. `A` is the weighted error, `W` the sum of the weights. -/
lemma last_steps (Q m ρ A W B total plain share out : ℝ) (hQ : 3.18 ≤ Q) (hm : 0 ≤ m) (hρ : |ρ| ≤ 1)
    (hA : |A| ≤ (0.03579 - ρ ^ 2 / 250) * Q) (hW : |W - Q| ≤ 0.0399 * Q) (hB : B ≤ 1.0399 * Q)
    (ht : |total - W| ≤ 1 / 2 ^ 10 * B + 1 / 2 ^ 14)
    (hp : |plain - m * (A + ρ * W)| ≤ 1 / 2 ^ 10 * (m * B) + 1 / 2 ^ 14)
    (hs : |share - 1 / total| ≤ 1 / 2 ^ 11 * |1 / total|)
    (ho : Rounds (1 / 2 ^ 11) (plain * share) out) :
    |out - m * ρ| ≤ m / 25 + 1 / 8192 := by
  have hr0 := abs_nonneg ρ
  have ht1 : |total - W| ≤ 0.001036 * Q := by norm_num at ht ⊢; linarith
  have hW' := abs_le.mp hW
  have ht' := abs_le.mp ht1
  have tlo : 0.959 * Q ≤ total := by linarith
  have tpos : 0 < total := by linarith
  have hx : |plain / total - m * ρ| ≤ m * (0.0391 - 0.00098 * |ρ|) + 0.4 / 2 ^ 14 := by
    have e : plain / total - m * ρ =
        (m * A + (plain - m * (A + ρ * W)) - m * (ρ * (total - W))) / total := by
      field_simp; ring
    rw [e, abs_div, abs_of_pos tpos, div_le_iff₀ tpos]
    have h1 : |m * A| ≤ m * ((0.03579 - ρ ^ 2 / 250) * Q) := by
      rw [abs_mul, abs_of_nonneg hm]; exact mul_le_mul_of_nonneg_left hA hm
    have h2 : |m * (ρ * (total - W))| ≤ m * (|ρ| * (0.001036 * Q)) := by
      rw [abs_mul, abs_of_nonneg hm, abs_mul]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ht1 hr0) hm
    have h3 : |plain - m * (A + ρ * W)| ≤ m * (0.0010156 * Q) + 1 / 2 ^ 14 := by
      have := mul_le_mul_of_nonneg_left hB hm
      have h0 : 0 ≤ m * Q := by positivity
      refine hp.trans ?_
      norm_num at this ⊢; nlinarith
    have h4 : |m * A + (plain - m * (A + ρ * W)) - m * (ρ * (total - W))| ≤
        |m * A| + |plain - m * (A + ρ * W)| + |m * (ρ * (total - W))| :=
      (abs_sub _ _).trans (by linarith [abs_add_le (m * A) (plain - m * (A + ρ * W))])
    have h5 : (0.03579 - ρ ^ 2 / 250) + 0.0010156 + |ρ| * 0.001036 ≤ (0.0391 - 0.00098 * |ρ|) * 0.959 := by
      rw [← sq_abs ρ]; nlinarith [sq_nonneg (|ρ| - 0.25)]
    have h6 := mul_le_mul_of_nonneg_left h5 (show 0 ≤ m * Q by positivity)
    have h7 : (m * (0.0391 - 0.00098 * |ρ|) + 0.4 / 2 ^ 14) * (0.959 * Q) ≤
        (m * (0.0391 - 0.00098 * |ρ|) + 0.4 / 2 ^ 14) * total :=
      mul_le_mul_of_nonneg_left tlo (add_nonneg (mul_nonneg hm (by linarith)) (by positivity))
    have h8 : (1 : ℝ) / 2 ^ 14 ≤ 0.4 / 2 ^ 14 * (0.959 * Q) := by norm_num; linarith
    linarith
  obtain ⟨g, hg⟩ : ∃ g, g = plain / total := ⟨_, rfl⟩
  rw [← hg] at hx
  have hy : |plain * share - g| ≤ 1 / 2 ^ 11 * |g| := by
    have e : plain * share - g = plain * (share - 1 / total) := by rw [hg]; ring
    have e2 : |g| = |plain| * |1 / total| := by rw [hg, ← abs_mul]; congr 1; ring
    rw [e, abs_mul, e2]
    linarith [mul_le_mul_of_nonneg_left hs (abs_nonneg plain)]
  unfold Rounds at ho
  have hg1 : |g| ≤ m * |ρ| + |g - m * ρ| := by
    have := abs_add_le (m * ρ) (g - m * ρ)
    rw [abs_mul, abs_of_nonneg hm] at this
    simpa using this
  have hy1 : |plain * share| ≤ |g| + |plain * share - g| := by
    simpa using abs_add_le g (plain * share - g)
  have hf : |out - m * ρ| ≤ |out - plain * share| + |plain * share - g| + |g - m * ρ| := by
    have e : out - m * ρ = (out - plain * share) + (plain * share - g) + (g - m * ρ) := by ring
    rw [e]; exact abs_add_three _ _ _
  have hmr : 0 ≤ m * |ρ| := by positivity
  obtain ⟨y, hyy⟩ : ∃ y, y = plain * share := ⟨_, rfl⟩
  rw [← hyy] at ho hy hy1 hf
  norm_num at ho hy hx ⊢
  linarith

/-- Everything about the sums, before the last few roundings. -/
lemma core (n : ℕ) (s u w : ℕ → ℝ) (K S r : ℝ) (hn : 0 < n) (hn2 : n ≤ 1024)
    (hs0 : ∀ i < n, 0 ≤ s i) (hs1 : ∑ i ∈ range n, s i = 1) (hu : ∀ i < n, |u i| ≤ 1) (hK : 3266 ≤ K)
    (hw : ∀ i < n, ∃ l : ℝ, (l = 0 ∨ (l = 1 ∧ s i ≤ 1 / 16000)) ∧
      |w i - K * s i ^ 2| ≤ 0.01619 * (K * s i ^ 2) + 1 / 2 ^ 14 + l * (K * s i ^ 2))
    (hS : ∑ i ∈ range n, s i ^ 2 = S) (hr : ∑ i ∈ range n, s i ^ 2 * u i = r * S) (hr1 : |r| ≤ 1) :
    1 / 1024 ≤ S ∧
    |∑ i ∈ range n, (w i - K * s i ^ 2) * (u i - r)| ≤ (0.03579 - r ^ 2 / 250) * (K * S) ∧
    ∑ i ∈ range n, |w i - K * s i ^ 2| ≤ 0.0399 * (K * S) := by
  obtain ⟨N, hN⟩ : ∃ N : ℝ, N = (n : ℝ) := ⟨_, rfl⟩
  have hN1 : 1 ≤ N := by rw [hN]; exact_mod_cast hn
  have hN2 : N ≤ 1024 := by rw [hN]; exact_mod_cast hn2
  have hNpos : 0 < N := by linarith
  have hNS : 1 ≤ N * S := by
    have h : 0 ≤ ∑ i ∈ range n, (N * s i - 1) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
    have e : ∑ i ∈ range n, (N * s i - 1) ^ 2 = N ^ 2 * S - 2 * N * 1 + N := by
      have e0 : ∀ i ∈ range n, (N * s i - 1) ^ 2 = N ^ 2 * s i ^ 2 - 2 * N * s i + 1 :=
        fun i _ => by ring
      rw [sum_congr rfl e0]
      simp only [sum_add_distrib, sum_sub_distrib, ← mul_sum, hS, hs1, sum_const, card_range, nsmul_eq_mul, ← hN]
      ring
    rw [e] at h
    by_contra hc
    push Not at hc
    nlinarith
  have hS0 : 0 ≤ S := by rw [← hS]; exact sum_nonneg fun i _ => sq_nonneg _
  have hSlo : 1 / 1024 ≤ S := by nlinarith
  obtain ⟨k, hk⟩ : ∃ k, k = K / N ^ 2 := ⟨_, rfl⟩
  have hk0 : 0 ≤ k := by rw [hk]; exact div_nonneg (by linarith) (by positivity)
  have hkK : k * N ^ 2 = K := by rw [hk]; field_simp
  have hη : 1 / 2 ^ 14 ≤ k * 0.0196 := by
    have h1 : N ^ 2 ≤ 1048576 := by nlinarith
    have h2 : 3266 ≤ k * 1048576 := by
      have := mul_le_mul_of_nonneg_left h1 hk0
      linarith
    norm_num at h2 ⊢; linarith
  have one : ∀ i ∈ range n, ∃ l : ℝ, (l = 0 ∨ (l = 1 ∧ N * s i ≤ 8 / 125)) ∧
      |w i - K * s i ^ 2| ≤ k * (0.01619 * (N * s i) ^ 2 + 0.0196 + l * (N * s i) ^ 2) := by
    intro i hi
    have hi' := mem_range.mp hi
    obtain ⟨l, hl, h⟩ := hw i hi'
    refine ⟨l, ?_, ?_⟩
    · rcases hl with h0 | ⟨h1, h2⟩
      · exact Or.inl h0
      · exact Or.inr ⟨h1, by nlinarith [hs0 i hi']⟩
    · have e : k * (0.01619 * (N * s i) ^ 2 + 0.0196 + l * (N * s i) ^ 2) =
          0.01619 * (K * s i ^ 2) + k * 0.0196 + l * (K * s i ^ 2) := by rw [← hkK]; ring
      rw [e]; linarith
  refine ⟨hSlo, ?_, ?_⟩
  · refine (abs_sum_le_sum_abs _ _).trans ?_
    have step : ∀ i ∈ range n, |(w i - K * s i ^ 2) * (u i - r)| ≤
        k * ((0.03579 - r ^ 2 / 250) * (N ^ 2 * s i ^ 2) - (0.0392 + 0.06358 * r ^ 2) * (N * s i - 1)
        - 0.03579 * r * (N ^ 2 * (s i ^ 2 * u i) - r * (N ^ 2 * s i ^ 2))) := by
      intro i hi
      have hi' := mem_range.mp hi
      obtain ⟨l, hl, h⟩ := one i hi
      have ha := abs_le.mp (hu i hi')
      have hb := abs_le.mp hr1
      have hd : |u i - r| ≤ 1 - r * u i := by
        rw [abs_le]; constructor <;> nlinarith
      have ht := term_bound (N * s i) (u i) r l (mul_nonneg hNpos.le (hs0 i hi')) (hu i hi') hr1 hl
      rw [abs_mul]
      calc _ ≤ k * (0.01619 * (N * s i) ^ 2 + 0.0196 + l * (N * s i) ^ 2) * (1 - r * u i) :=
            mul_le_mul h hd (abs_nonneg _) ((abs_nonneg _).trans h)
        _ = k * ((0.01619 * (N * s i) ^ 2 + 0.0196 + l * (N * s i) ^ 2) * (1 - r * u i)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (ht.trans (le_of_eq (by ring))) hk0
    refine (sum_le_sum step).trans (le_of_eq ?_)
    rw [← mul_sum]
    simp only [sum_sub_distrib, ← mul_sum, hS, hr, hs1, sum_const, card_range, nsmul_eq_mul, ← hN]
    rw [← hkK]; ring
  · have step : ∀ i ∈ range n, |w i - K * s i ^ 2| ≤ k * (0.01619 * N ^ 2 * s i ^ 2 + 0.023696) := by
      intro i hi
      obtain ⟨l, hl, h⟩ := one i hi
      refine h.trans (mul_le_mul_of_nonneg_left ?_ hk0)
      have h0 : 0 ≤ N * s i := mul_nonneg hNpos.le (hs0 i (mem_range.mp hi))
      rcases hl with rfl | ⟨rfl, h1⟩ <;> nlinarith
    refine (sum_le_sum step).trans ?_
    rw [← mul_sum]
    simp only [sum_add_distrib, ← mul_sum, hS, sum_const, card_range, nsmul_eq_mul, ← hN]
    have h1 : N ≤ N ^ 2 * S := by nlinarith
    have h2 := mul_le_mul_of_nonneg_left h1 hk0
    have h3 : 0 ≤ k * (N ^ 2 * S) := by positivity
    rw [← hkK]; nlinarith

lemma plain_small (n : ℕ) (p w v : ℕ → ℝ) (m plain : ℝ) (hn2 : n ≤ 1024) (hm0 : 0 ≤ m) (hm : m ≤ 14)
    (hp0 : ∀ i < n, 0 ≤ p i) (hp : ∑ i ∈ range n, p i ≤ 103 / 100) (hv : ∀ i < n, |v i| ≤ m)
    (hw : ∀ i < n, Rounds (1 / 2 ^ 11) ((64 * p i) ^ 2) (w i))
    (hpl : |plain - ∑ i ∈ range n, w i * v i| ≤ 1 / 2 ^ 10 * ∑ i ∈ range n, |w i * v i| + 1 / 2 ^ 14) :
    |plain| < 65000 := by
  have h1 : ∀ i ∈ range n, |w i * v i| ≤ 14 * (4098 * (103 / 100 * p i) + 1 / 2 ^ 14) := by
    intro i hi
    have hi' := mem_range.mp hi
    have h2 : p i ≤ 103 / 100 :=
      (single_le_sum (fun j hj => hp0 j (mem_range.mp hj)) hi).trans hp
    have h3 := hp0 i hi'
    have h4 := hw i hi'
    unfold Rounds at h4
    rw [abs_of_nonneg (sq_nonneg (64 * p i))] at h4
    have h5 : |w i| ≤ 4098 * (103 / 100 * p i) + 1 / 2 ^ 14 := by
      have h6 := abs_le.mp h4
      have h7 : p i ^ 2 ≤ 103 / 100 * p i := by nlinarith
      have h8 := sq_nonneg (p i)
      rw [abs_le]; constructor <;> norm_num at h6 ⊢ <;> nlinarith
    rw [abs_mul, mul_comm]
    exact mul_le_mul ((hv i hi').trans hm) h5 (abs_nonneg _) (by norm_num)
  have h2 := sum_le_sum h1
  rw [← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum, sum_const, card_range, nsmul_eq_mul] at h2
  have h3 : (n : ℝ) ≤ 1024 := by exact_mod_cast hn2
  have h4 := abs_sum_le_sum_abs (fun i => w i * v i) (range n)
  have h5 : |plain| ≤ |∑ i ∈ range n, w i * v i| + |plain - ∑ i ∈ range n, w i * v i| := by
    simpa using abs_add_le (∑ i ∈ range n, w i * v i) (plain - ∑ i ∈ range n, w i * v i)
  obtain ⟨T, hT⟩ : ∃ T, T = ∑ i ∈ range n, |w i * v i| := ⟨_, rfl⟩
  rw [← hT] at h2 h4 hpl
  norm_num at h2 hpl ⊢
  linarith

theorem proof : Claim := by
  intro n hidden score v p w total plain share out m ⟨i0, hi0, hvis⟩ hn2 hm14 hv R
  have hn : 0 < n := by omega
  have hm0 : 0 ≤ m := (abs_nonneg _).trans (hv i0 hi0)
  obtain ⟨x, hx⟩ : ∃ x, x = part hidden (fun i => score i / 2) := ⟨_, rfl⟩
  obtain ⟨Z, hZ⟩ : ∃ Z, Z = ∑ i ∈ range n, x i := ⟨_, rfl⟩
  obtain ⟨s, hs⟩ : ∃ s, s = softmax n hidden (fun i => score i / 2) := ⟨_, rfl⟩
  have hx0 : ∀ i, 0 ≤ x i := by
    intro i; rw [hx]; unfold part; split_ifs <;> positivity
  have hZ0 : 0 < Z := by
    rw [hZ]
    refine sum_pos' (fun i _ => hx0 i) ⟨i0, mem_range.mpr hi0, ?_⟩
    rw [hx]; simp [part, hvis, Real.exp_pos]
  have hsx : ∀ i, s i = x i / Z := by intro i; rw [hs, hZ, hx]; rfl
  have hs0 : ∀ i, 0 ≤ s i := fun i => by rw [hsx]; exact div_nonneg (hx0 i) hZ0.le
  have hs1 : ∑ i ∈ range n, s i = 1 := by
    simp only [hsx]; rw [← sum_div, ← hZ]; exact div_self hZ0.ne'
  have hfull : ∀ i, part hidden score i = s i ^ 2 * Z ^ 2 := by
    intro i
    have e : s i ^ 2 * Z ^ 2 = x i ^ 2 := by rw [hsx]; field_simp
    rw [e, hx]; unfold part
    split_ifs
    · norm_num
    · rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
  obtain ⟨u, hu⟩ : ∃ u : ℕ → ℝ, u = fun i => v i / m := ⟨_, rfl⟩
  have hvu : ∀ i < n, v i = m * u i := by
    intro i hi
    rw [hu]
    rcases eq_or_lt_of_le hm0 with h | h
    · have := hv i hi
      rw [← h] at this ⊢
      simpa using this
    · show v i = m * (v i / m)
      field_simp
  have hu1 : ∀ i < n, |u i| ≤ 1 := by
    intro i hi
    rw [hu]
    show |v i / m| ≤ 1
    rw [abs_div, abs_of_nonneg hm0]
    exact div_le_one_of_le₀ (hv i hi) hm0
  obtain ⟨S, hS⟩ : ∃ S, S = ∑ i ∈ range n, s i ^ 2 := ⟨_, rfl⟩
  have hSpos : 0 < S := by
    rw [hS]
    refine sum_pos' (fun i _ => sq_nonneg _) ⟨i0, mem_range.mpr hi0, ?_⟩
    have : 0 < s i0 := by
      rw [hsx]; refine div_pos ?_ hZ0
      rw [hx]; simp [part, hvis, Real.exp_pos]
    positivity
  obtain ⟨r, hr⟩ : ∃ r, r = (∑ i ∈ range n, s i ^ 2 * u i) / S := ⟨_, rfl⟩
  have hrS : ∑ i ∈ range n, s i ^ 2 * u i = r * S := by rw [hr]; field_simp
  have hr1 : |r| ≤ 1 := by
    rw [hr, abs_div, abs_of_pos hSpos]
    refine div_le_one_of_le₀ ?_ hSpos.le
    rw [hS]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
    rw [abs_mul, abs_of_nonneg (sq_nonneg (s i))]
    exact mul_le_of_le_one_right (sq_nonneg _) (hu1 i (mem_range.mp hi))
  have hright : right n hidden score v = m * r := by
    have e1 : ∑ j ∈ range n, part hidden score j = S * Z ^ 2 := by
      rw [hS, sum_mul]; exact sum_congr rfl fun i _ => hfull i
    unfold right softmax
    rw [e1, hr, ← mul_div_assoc, mul_sum, sum_div]
    refine sum_congr rfl fun i hi => ?_
    rw [hfull, hvu i (mem_range.mp hi)]
    field_simp
  obtain ⟨hp1, hp2, c, hc, hp⟩ := R.weights
  rw [← hs] at hp
  have hcs : ∀ i, 0 ≤ c * s i := fun i => mul_nonneg hc.le (hs0 i)
  have hp0 : ∀ i < n, 0 ≤ p i := by
    intro i hi
    rcases hp i hi with h | h
    · exact h.1.ge
    · linarith [(abs_le.mp h).1, hcs i]
  have hple : ∑ i ∈ range n, p i ≤ 129 / 128 * c := by
    have : ∑ i ∈ range n, p i ≤ ∑ i ∈ range n, 129 / 128 * c * s i := by
      refine sum_le_sum fun i hi => ?_
      rcases hp i (mem_range.mp hi) with h | h
      · rw [h.1]; linarith [hcs i]
      · linarith [(abs_le.mp h).2]
    rwa [← mul_sum, hs1, mul_one] at this
  have hK : 3266 ≤ 4096 * c ^ 2 := by nlinarith
  refine ⟨plain_small n p w v m plain hn2 hm0 hm14 hp0 hp2 hv R.squares R.mixed, ?_⟩
  obtain ⟨K, hKe⟩ : ∃ K, K = 4096 * c ^ 2 := ⟨_, rfl⟩
  have hwb := fun i (hi : i < n) => weight_bound c (s i) (p i) (w i) hc (hs0 i) (hp i hi) (R.squares i hi)
  rw [← hKe] at hK hwb
  obtain ⟨h1, h2, h3⟩ := core n s u w K S r hn hn2 (fun i _ => hs0 i) hs1 hu1 hK hwb hS.symm hrS hr1
  have hQ : 3.18 ≤ K * S := by nlinarith
  have hKS : ∑ i ∈ range n, K * s i ^ 2 = K * S := by rw [hS, mul_sum]
  have hW : |∑ i ∈ range n, w i - K * S| ≤ 0.0399 * (K * S) := by
    rw [← hKS, ← sum_sub_distrib, hKS]
    exact (abs_sum_le_sum_abs _ _).trans h3
  have hB : ∑ i ∈ range n, |w i| ≤ 1.0399 * (K * S) := by
    have : ∑ i ∈ range n, |w i| ≤ ∑ i ∈ range n, (K * s i ^ 2 + |w i - K * s i ^ 2|) := by
      refine sum_le_sum fun i _ => ?_
      have h0 : 0 ≤ K * s i ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
      have := abs_add_le (K * s i ^ 2) (w i - K * s i ^ 2)
      rw [abs_of_nonneg h0] at this
      simpa using this
    rw [sum_add_distrib, hKS] at this
    linarith
  have hwv : ∑ i ∈ range n, w i * v i =
      m * (∑ i ∈ range n, (w i - K * s i ^ 2) * (u i - r) + r * ∑ i ∈ range n, w i) := by
    have e1 : ∑ i ∈ range n, (w i - K * s i ^ 2) * (u i - r) =
        ∑ i ∈ range n, w i * u i - r * ∑ i ∈ range n, w i - K * (r * S) + r * (K * S) := by
      rw [← hrS, ← hKS, mul_sum, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by ring
    have e2 : ∑ i ∈ range n, w i * v i = m * ∑ i ∈ range n, w i * u i := by
      rw [mul_sum]
      exact sum_congr rfl fun i hi => by rw [hvu i (mem_range.mp hi)]; ring
    rw [e1, e2]; ring
  have hab : ∑ i ∈ range n, |w i * v i| ≤ m * ∑ i ∈ range n, |w i| := by
    rw [mul_sum]
    refine sum_le_sum fun i hi => ?_
    rw [abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_right (hv i (mem_range.mp hi)) (abs_nonneg _)
  have hmix := R.mixed
  rw [hwv] at hmix
  rw [hright]
  refine last_steps (K * S) m r _ _ _ total plain share out hQ hm0 hr1 h2 hW hB R.summed ?_ R.divided R.stored
  refine hmix.trans ?_
  have := mul_le_mul_of_nonneg_left hab (show (0 : ℝ) ≤ 1 / 2 ^ 10 by positivity)
  linarith
