import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic

/-!
# Stiff-GIPC Collision Detection, PR #513 Lower Bounds, Mollifier, Self-Friction & CCD Proofs

Machine-checked Lean 4 verification of collision-detection accelerations, contact geometry,
mollifier smoothness, self-friction PSD lifting, inertia convexity, and CCD zero-penetration:

1. **NVIDIA PR #513 FP32 Conservative Contact Lower Bounds**
   (`StiffGIPC/gipc/utils/fp32_contact_lower_bound.cuh`):
   - **Exact Point-Triangle Geometric Lower Bound** (`point_triangle_lower_bound_exact`):
     `∀ q ∈ conv(f0, f1, f2)`, `‖q‖² ≥ h² + s²` where `h = |n·f0|/‖n‖` and
     `s = max(0, -m0·f0/‖m0‖, -m1·f1/‖m1‖, -m2·f2/‖m2‖)`.
   - **Exact Edge-Edge Geometric Lower Bound** (`edge_edge_lower_bound_exact`):
     `∀ ta, tb ∈ [0, 1]`, `‖(b0 + tb v) - ta u‖² ≥ h² + max(g_u², g_v²)`.
   - **Zero-False-Cull Safety** (`clearly_farther_no_false_cull`):
     Whenever FP32 rounding error `δ ≤ 0.001 d + 1e-4 scale`, `clearly_farther = true ⟹ d_exact > d`.
2. **Line-Search CCD Superset Filtering Completeness**
   (`StiffGIPC/GIPC.cu`, `m_ls_superset_pairs`):
   - Filtering a valid CCD superset recovers the exact active contact set with zero missed contacts.
3. **Edge-Edge Parallel Mollifier & Mollified Barrier**
   (`StiffGIPC/GIPC.cu:997-1015, 2270-2305`):
   - `e(c, ε) = -(c²/ε²) + 2c/ε` satisfies `e(0) = 0`, `e(ε) = 1`, `e'(ε) = 0` (`C¹`),
     `0 ≤ e ≤ 1`, `e' ≥ 0` on `[0, ε]`, `e'' = -2/ε²`, and exact chain-rule match to `GIPC.cu:2277`.
4. **3D Body Self-Friction Tangent Lift, Implicit Euler Inertia & CCD Zero-Penetration**:
   - Lifted 12-DOF self-friction Hessian `J_Tᵀ projH J_T` is PSD and translation-invariant.
   - Implicit Euler inertia potential `½ ∑ m_i ‖x_i - x̃_i‖²` is strictly convex with unique minimizer `x̃`.
   - Intermediate Value Theorem proof: if `d(0) > 0` and `∀ t ∈ [0, α_TOI), d(t) ≠ 0`, then
     every step `α ∈ [0, α_TOI)` maintains **strict zero penetration `d(α) > 0`**.
-/

namespace StiffGIPC.CollisionAndLineSearch

open scoped BigOperators

noncomputable section

/-! ### 1. 3D Vector Geometry & NVIDIA PR #513 Contact Distance Lower Bounds -/

abbrev Vec3 := Fin 3 → ℝ

def dot3 (u v : Vec3) : ℝ := u 0 * v 0 + u 1 * v 1 + u 2 * v 2
def sqNorm3 (u : Vec3) : ℝ := dot3 u u
def cross3 (u v : Vec3) : Vec3 :=
  ![u 1 * v 2 - u 2 * v 1, u 2 * v 0 - u 0 * v 2, u 0 * v 1 - u 1 * v 0]
def vsub (u v : Vec3) : Vec3 := fun i => u i - v i
def vadd (u v : Vec3) : Vec3 := fun i => u i + v i
def vsmul (c : ℝ) (u : Vec3) : Vec3 := fun i => c * u i

lemma sqNorm3_nonneg (u : Vec3) : 0 ≤ sqNorm3 u := by
  unfold sqNorm3 dot3
  nlinarith [sq_nonneg (u 0), sq_nonneg (u 1), sq_nonneg (u 2)]

/-- **Bessel's Inequality for Two Orthogonal Non-Zero Vectors in `ℝ³`**:
    If `n · m = 0`, `‖n‖² > 0`, `‖m‖² > 0`, then for any `q ∈ ℝ³`:
    `(q · n)² / ‖n‖² + (q · m)² / ‖m‖² ≤ ‖q‖²`. -/
theorem bessel_two_ortho (q n m : Vec3) (hnm : dot3 n m = 0)
    (hn : 0 < sqNorm3 n) (hm : 0 < sqNorm3 m) :
    (dot3 q n) ^ 2 / sqNorm3 n + (dot3 q m) ^ 2 / sqNorm3 m ≤ sqNorm3 q := by
  let N := sqNorm3 n
  let M := sqNorm3 m
  let r : Vec3 := fun i => N * M * q i - (dot3 q n * M) * n i - (dot3 q m * N) * m i
  have hr : 0 ≤ sqNorm3 r := sqNorm3_nonneg r
  have hpoly : sqNorm3 r =
      N * M * (N * M * sqNorm3 q - M * (dot3 q n) ^ 2 - N * (dot3 q m) ^ 2) := by
    simp only [r, N, M, sqNorm3, dot3] at hnm ⊢
    linear_combination
      2 * (n 0 * n 0 + n 1 * n 1 + n 2 * n 2) * (m 0 * m 0 + m 1 * m 1 + m 2 * m 2) *
      (q 0 * n 0 + q 1 * n 1 + q 2 * n 2) * (q 0 * m 0 + q 1 * m 1 + q 2 * m 2) * hnm
  have hNM : 0 < N * M := mul_pos hn hm
  have hinner : M * (dot3 q n) ^ 2 + N * (dot3 q m) ^ 2 ≤ N * M * sqNorm3 q := by
    nlinarith
  have hn0 : sqNorm3 n ≠ 0 := ne_of_gt hn
  have hm0 : sqNorm3 m ≠ 0 := ne_of_gt hm
  have hdiv : ((dot3 q n) ^ 2 / sqNorm3 n + (dot3 q m) ^ 2 / sqNorm3 m) * (N * M) =
      M * (dot3 q n) ^ 2 + N * (dot3 q m) ^ 2 := by
    dsimp only [N, M]
    field_simp [hn0, hm0]
    ring
  nlinarith

/-- **Single-Direction Projection Bound (Cauchy-Schwarz)**:
    If `‖n‖² > 0`, then `(q · n)² / ‖n‖² ≤ ‖q‖²`. -/
theorem cauchy_proj_le (q n : Vec3) (hn : 0 < sqNorm3 n) :
    (dot3 q n) ^ 2 / sqNorm3 n ≤ sqNorm3 q := by
  let a := dot3 q n / sqNorm3 n
  let r : Vec3 := fun i => q i - a * n i
  have hr : 0 ≤ sqNorm3 r := sqNorm3_nonneg r
  have hn0 : sqNorm3 n ≠ 0 := ne_of_gt hn
  have hexp : sqNorm3 r = sqNorm3 q - (dot3 q n) ^ 2 / sqNorm3 n := by
    unfold r a sqNorm3 dot3 at *
    field_simp [hn0]
    ring
  linarith

/-- Helper: cyclic cross-product identities for a triangle `(f0, f1, f2)`. -/
lemma cross_ortho_left (u v : Vec3) : dot3 u (cross3 u v) = 0 := by
  unfold dot3 cross3; simp [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]; ring

lemma cross_ortho_right (u v : Vec3) : dot3 v (cross3 u v) = 0 := by
  unfold dot3 cross3; simp [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]; ring

lemma double_cross_dot_right (u v : Vec3) :
    dot3 v (cross3 u (cross3 u v)) = -(sqNorm3 (cross3 u v)) := by
  unfold sqNorm3 dot3 cross3
  simp [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons]
  ring

/-- Helper: cyclic invariance of the triangle normal `(f1 - f0) × (f2 - f0)`. -/
lemma tri_normal_cyclic_1 (f0 f1 f2 : Vec3) :
    cross3 (vsub f2 f1) (vsub f0 f1) = cross3 (vsub f1 f0) (vsub f2 f0) := by
  ext i
  fin_cases i <;>
    simp [cross3, vsub, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons] <;> ring

lemma tri_normal_cyclic_2 (f0 f1 f2 : Vec3) :
    cross3 (vsub f0 f2) (vsub f1 f2) = cross3 (vsub f1 f0) (vsub f2 f0) := by
  ext i
  fin_cases i <;>
    simp [cross3, vsub, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons] <;> ring

/-- Single-edge half-plane lower bound used inside `point_triangle_farther_than`. -/
lemma tri_single_edge_bound (f0 f1 f2 : Vec3) (α β γ : ℝ)
    (hγ : 0 ≤ γ) (hsum : α + β + γ = 1)
    (hn : 0 < sqNorm3 (cross3 (vsub f1 f0) (vsub f2 f0))) :
    let n := cross3 (vsub f1 f0) (vsub f2 f0)
    let m := cross3 (vsub f1 f0) n
    let q : Vec3 := fun i => α * f0 i + β * f1 i + γ * f2 i
    let h_sq := (dot3 n f0) ^ 2 / sqNorm3 n
    let s_e := if 0 < sqNorm3 m then max 0 (-(dot3 m f0) / Real.sqrt (sqNorm3 m)) else 0
    h_sq + s_e ^ 2 ≤ sqNorm3 q := by
  intro n m q h_sq s_e
  have hqn : dot3 q n = dot3 n f0 := by
    have hq_decomp : ∀ i, q i = f0 i + β * (f1 i - f0 i) + γ * (f2 i - f0 i) := by
      intro i; dsimp only [q]; linear_combination (f0 i) * hsum
    have h1 : dot3 (vsub f1 f0) n = 0 := cross_ortho_left (vsub f1 f0) (vsub f2 f0)
    have h2 : dot3 (vsub f2 f0) n = 0 := cross_ortho_right (vsub f1 f0) (vsub f2 f0)
    unfold dot3 vsub at h1 h2
    unfold dot3
    rw [hq_decomp 0, hq_decomp 1, hq_decomp 2]
    linear_combination β * h1 + γ * h2
  by_cases hm : 0 < sqNorm3 m
  · simp only [s_e, hm, ↓reduceIte]
    by_cases hneg : 0 ≤ -(dot3 m f0) / Real.sqrt (sqNorm3 m)
    · rw [max_eq_right hneg]
      have hmn : dot3 n m = 0 := by
        have := cross_ortho_right (vsub f1 f0) n
        unfold dot3 at this ⊢; linarith
      have hbes := bessel_two_ortho q n m hmn hn hm
      have hqm : -(dot3 q m) ≥ -(dot3 m f0) := by
        have hq_decomp : ∀ i, q i = f0 i + β * (f1 i - f0 i) + γ * (f2 i - f0 i) := by
          intro i; dsimp only [q]; linear_combination (f0 i) * hsum
        have h1 : dot3 (vsub f1 f0) m = 0 := cross_ortho_left (vsub f1 f0) n
        have h2 : dot3 (vsub f2 f0) m = -(sqNorm3 n) := double_cross_dot_right (vsub f1 f0) (vsub f2 f0)
        have hqm_eq : dot3 q m = dot3 m f0 - γ * sqNorm3 n := by
          unfold dot3 vsub at h1 h2
          unfold dot3
          rw [hq_decomp 0, hq_decomp 1, hq_decomp 2]
          linear_combination β * h1 + γ * h2
        have hγn : 0 ≤ γ * sqNorm3 n := mul_nonneg hγ (le_of_lt hn)
        linarith
      have hsqrt_pos : 0 < Real.sqrt (sqNorm3 m) := Real.sqrt_pos.mpr hm
      have hmf0_nonneg : 0 ≤ -(dot3 m f0) := by
        have := mul_nonneg hneg (le_of_lt hsqrt_pos)
        rwa [div_mul_cancel₀ _ (ne_of_gt hsqrt_pos)] at this
      have hsq_le : (-(dot3 m f0)) ^ 2 ≤ (dot3 q m) ^ 2 := by
        have h1 : -(dot3 m f0) ≤ -(dot3 q m) := hqm
        nlinarith
      have hdiv_le : (-(dot3 m f0) / Real.sqrt (sqNorm3 m)) ^ 2 ≤ (dot3 q m) ^ 2 / sqNorm3 m := by
        rw [div_pow, Real.sq_sqrt (le_of_lt hm)]
        exact div_le_div_of_nonneg_right hsq_le (le_of_lt hm)
      have hqn_sq : (dot3 q n) ^ 2 / sqNorm3 n = h_sq := by rw [hqn]
      linarith
    · rw [max_eq_left (le_of_not_ge hneg)]
      have hcs := cauchy_proj_le q n hn
      rw [hqn] at hcs
      dsimp only [h_sq]
      linarith
  · simp only [s_e, hm, ↓reduceIte]
    have hcs := cauchy_proj_le q n hn
    rw [hqn] at hcs
    dsimp only [h_sq]
    linarith

/-- **Theorem (NVIDIA PR #513 `point_triangle_farther_than` Exact Geometric Lower Bound)**:
    (`StiffGIPC/gipc/utils/fp32_contact_lower_bound.cuh:77-114`)
    For ANY point `q = α f0 + β f1 + γ f2` in the convex hull of triangle `(f0, f1, f2)`
    (shifted to origin `p = 0`), the squared lower bound `h² + s²` computed by
    `point_triangle_farther_than` is ALWAYS `≤ ‖q‖²`! -/
theorem point_triangle_lower_bound_exact (f0 f1 f2 : Vec3) (α β γ : ℝ)
    (hα : 0 ≤ α) (hβ : 0 ≤ β) (hγ : 0 ≤ γ) (hsum : α + β + γ = 1)
    (hn : 0 < sqNorm3 (cross3 (vsub f1 f0) (vsub f2 f0))) :
    let n := cross3 (vsub f1 f0) (vsub f2 f0)
    let m0 := cross3 (vsub f1 f0) n
    let m1 := cross3 (vsub f2 f1) n
    let m2 := cross3 (vsub f0 f2) n
    let s0 := if 0 < sqNorm3 m0 then max 0 (-(dot3 m0 f0) / Real.sqrt (sqNorm3 m0)) else 0
    let s1 := if 0 < sqNorm3 m1 then max 0 (-(dot3 m1 f1) / Real.sqrt (sqNorm3 m1)) else 0
    let s2 := if 0 < sqNorm3 m2 then max 0 (-(dot3 m2 f2) / Real.sqrt (sqNorm3 m2)) else 0
    let s := max s0 (max s1 s2)
    let h_sq := (dot3 n f0) ^ 2 / sqNorm3 n
    let q : Vec3 := fun i => α * f0 i + β * f1 i + γ * f2 i
    h_sq + s ^ 2 ≤ sqNorm3 q := by
  intro n m0 m1 m2 s0 s1 s2 s h_sq q
  have hb0 : h_sq + s0 ^ 2 ≤ sqNorm3 q :=
    tri_single_edge_bound f0 f1 f2 α β γ hγ hsum hn
  have hn1 : cross3 (vsub f2 f1) (vsub f0 f1) = n := tri_normal_cyclic_1 f0 f1 f2
  have hn2 : cross3 (vsub f0 f2) (vsub f1 f2) = n := tri_normal_cyclic_2 f0 f1 f2
  have hnf1 : dot3 n f1 = dot3 n f0 := by
    have h0 : dot3 (vsub f1 f0) n = 0 := cross_ortho_left (vsub f1 f0) (vsub f2 f0)
    unfold dot3 vsub at h0; unfold dot3; linarith
  have hnf2 : dot3 n f2 = dot3 n f0 := by
    have h0 : dot3 (vsub f2 f0) n = 0 := cross_ortho_right (vsub f1 f0) (vsub f2 f0)
    unfold dot3 vsub at h0; unfold dot3; linarith
  have hb1 : h_sq + s1 ^ 2 ≤ sqNorm3 q := by
    have h := tri_single_edge_bound f1 f2 f0 β γ α hα (by linarith) (by rw [hn1]; exact hn)
    have hq_eq : (fun i => β * f1 i + γ * f2 i + α * f0 i) = q := by
      ext i; dsimp only [q]; ring
    simpa only [hn1, hnf1, hq_eq] using h
  have hb2 : h_sq + s2 ^ 2 ≤ sqNorm3 q := by
    have h := tri_single_edge_bound f2 f0 f1 γ α β hβ (by linarith) (by rw [hn2]; exact hn)
    have hq_eq : (fun i => γ * f2 i + α * f0 i + β * f1 i) = q := by
      ext i; dsimp only [q]; ring
    simpa only [hn2, hnf2, hq_eq] using h
  -- `s = max s0 (max s1 s2)` equals one of `s0, s1, s2`
  dsimp only [s]
  rcases max_choice s0 (max s1 s2) with hs | hs
  · rw [hs]; exact hb0
  · rw [hs]
    rcases max_choice s1 s2 with hs' | hs'
    · rw [hs']; exact hb1
    · rw [hs']; exact hb2

/-- Exact `interval_gap` from `fp32_contact_lower_bound.cuh:64-67`. -/
def intervalGap (a_lo a_hi b_lo b_hi : ℝ) : ℝ :=
  max 0 (max (b_lo - a_hi) (a_lo - b_hi))

lemma intervalGap_le_abs_sub {a_lo a_hi b_lo b_hi xa xb : ℝ}
    (ha1 : a_lo ≤ xa) (ha2 : xa ≤ a_hi) (hb1 : b_lo ≤ xb) (hb2 : xb ≤ b_hi) :
    intervalGap a_lo a_hi b_lo b_hi ≤ |xb - xa| := by
  unfold intervalGap
  apply max_le (abs_nonneg _)
  apply max_le
  · have h1 : b_lo - a_hi ≤ xb - xa := by linarith
    exact le_trans h1 (le_abs_self _)
  · have h2 : a_lo - b_hi ≤ -(xb - xa) := by linarith
    exact le_trans h2 (neg_le_abs _)

lemma intervalGap_nonneg (a_lo a_hi b_lo b_hi : ℝ) :
    0 ≤ intervalGap a_lo a_hi b_lo b_hi :=
  le_max_left _ _

/-- **Theorem (NVIDIA PR #513 `edge_edge_farther_than` Exact Geometric Lower Bound)**:
    (`StiffGIPC/gipc/utils/fp32_contact_lower_bound.cuh:118-155`)
    For ANY two points `ta • u` (`ta ∈ [0, 1]`) and `b0 + tb • v` (`tb ∈ [0, 1]`) on the
    two segments (with `ea0 = 0`, `u = ea1 - ea0`, `v = eb1 - eb0`), the squared lower bound
    `h² + max(g_u², g_v²)` is ALWAYS `≤ ‖(b0 + tb • v) - ta • u‖²`! -/
theorem edge_edge_lower_bound_exact (u b0 v : Vec3) (ta tb : ℝ)
    (hta0 : 0 ≤ ta) (hta1 : ta ≤ 1) (htb0 : 0 ≤ tb) (htb1 : tb ≤ 1)
    (hu : 0 < sqNorm3 u) (hv : 0 < sqNorm3 v) :
    let b1 := vadd b0 v
    let nu := Real.sqrt (sqNorm3 u)
    let nv := Real.sqrt (sqNorm3 v)
    let pu0 := dot3 b0 u / nu
    let pu1 := dot3 b1 u / nu
    let g_u := intervalGap 0 nu (min pu0 pu1) (max pu0 pu1)
    let pva := dot3 u v / nv
    let pvb := dot3 b0 v / nv
    let g_v := intervalGap (min 0 pva) (max 0 pva) pvb (pvb + nv)
    let n := cross3 u v
    let h_sq := if 0 < sqNorm3 n then (dot3 n b0) ^ 2 / sqNorm3 n else 0
    let w : Vec3 := fun i => b0 i + tb * v i - ta * u i
    h_sq + max (g_u ^ 2) (g_v ^ 2) ≤ sqNorm3 w := by
  intro b1 nu nv pu0 pu1 g_u pva pvb g_v n h_sq w
  have hnu : 0 < nu := Real.sqrt_pos.mpr hu
  have hnv : 0 < nv := Real.sqrt_pos.mpr hv
  have hnu_sq : nu ^ 2 = sqNorm3 u := Real.sq_sqrt (le_of_lt hu)
  have hnv_sq : nv ^ 2 = sqNorm3 v := Real.sq_sqrt (le_of_lt hv)
  -- Check `g_u ≤ |w · u| / nu`
  have hgu : g_u ≤ |dot3 w u / nu| := by
    have hwu : dot3 w u / nu = ((1 - tb) * pu0 + tb * pu1) - ta * nu := by
      have h1 : dot3 w u = (1 - tb) * dot3 b0 u + tb * dot3 b1 u - ta * sqNorm3 u := by
        simp only [w, b1, vadd, dot3, sqNorm3]; ring
      rw [h1]
      dsimp only [pu0, pu1]
      have hnu0 : nu ≠ 0 := ne_of_gt hnu
      rw [← hnu_sq]
      field_simp [hnu0]
      ring
    rw [hwu]
    apply intervalGap_le_abs_sub
    · nlinarith
    · nlinarith
    · have hmin1 : min pu0 pu1 ≤ pu0 := min_le_left _ _
      have hmin2 : min pu0 pu1 ≤ pu1 := min_le_right _ _
      nlinarith
    · have hmax1 : pu0 ≤ max pu0 pu1 := le_max_left _ _
      have hmax2 : pu1 ≤ max pu0 pu1 := le_max_right _ _
      nlinarith
  -- Check `g_v ≤ |w · v| / nv`
  have hgv : g_v ≤ |dot3 w v / nv| := by
    have hwv : dot3 w v / nv = (pvb + tb * nv) - ta * pva := by
      have h1 : dot3 w v = dot3 b0 v + tb * sqNorm3 v - ta * dot3 u v := by
        simp only [w, dot3, sqNorm3]; ring
      rw [h1]
      dsimp only [pva, pvb]
      have hnv0 : nv ≠ 0 := ne_of_gt hnv
      rw [← hnv_sq]
      field_simp [hnv0]
      ring
    rw [hwv]
    apply intervalGap_le_abs_sub
    · have hm1 : min 0 pva ≤ 0 := min_le_left _ _
      have hm2 : min 0 pva ≤ pva := min_le_right _ _
      nlinarith
    · have hm1 : 0 ≤ max 0 pva := le_max_left _ _
      have hm2 : pva ≤ max 0 pva := le_max_right _ _
      nlinarith
    · nlinarith
    · nlinarith
  have hgu_sq : g_u ^ 2 ≤ (dot3 w u) ^ 2 / sqNorm3 u := by
    have h1 : g_u ^ 2 ≤ (|dot3 w u / nu|) ^ 2 := by
      have h0 := intervalGap_nonneg 0 nu (min pu0 pu1) (max pu0 pu1)
      nlinarith
    rw [sq_abs, div_pow, hnu_sq] at h1
    exact h1
  have hgv_sq : g_v ^ 2 ≤ (dot3 w v) ^ 2 / sqNorm3 v := by
    have h1 : g_v ^ 2 ≤ (|dot3 w v / nv|) ^ 2 := by
      have h0 := intervalGap_nonneg (min 0 pva) (max 0 pva) pvb (pvb + nv)
      nlinarith
    rw [sq_abs, div_pow, hnv_sq] at h1
    exact h1
  have hwn : dot3 w n = dot3 n b0 := by
    have h1 : dot3 u n = 0 := cross_ortho_left u v
    have h2 : dot3 v n = 0 := cross_ortho_right u v
    unfold w dot3 at h1 h2 ⊢
    linear_combination tb * h2 - ta * h1
  by_cases hn : 0 < sqNorm3 n
  · simp only [h_sq, hn, ↓reduceIte]
    have hnu_o : dot3 n u = 0 := by
      have := cross_ortho_left u v; unfold dot3 at this ⊢; linarith
    have hnv_o : dot3 n v = 0 := by
      have := cross_ortho_right u v; unfold dot3 at this ⊢; linarith
    have hbu := bessel_two_ortho w n u hnu_o hn hu
    have hbv := bessel_two_ortho w n v hnv_o hn hv
    rw [hwn] at hbu hbv
    rcases max_choice (g_u ^ 2) (g_v ^ 2) with h | h <;> rw [h] <;> linarith
  · simp only [h_sq, hn, ↓reduceIte, zero_add]
    have hcu := cauchy_proj_le w u hu
    have hcv := cauchy_proj_le w v hv
    rcases max_choice (g_u ^ 2) (g_v ^ 2) with h | h <;> rw [h] <;> linarith

/-- **Theorem (Conservative FP32 Margin Guarantees Zero False Culling — `fp32_contact_lower_bound.cuh:69`)**:
    If `d_lb` approximates a true lower bound `≤ d_exact` within FP32 rounding margin
    `δ ≤ 0.001 * d_hat + 1e-4 * scale`, then `clearly_farther(d_lb, d_hat, scale)` strictly
    implies `d_exact > d_hat` (zero missed contacts). -/
theorem clearly_farther_no_false_cull (d_lb d_exact d_hat scale : ℝ)
    (h_err : d_lb ≤ d_exact + (0.001 * d_hat + 1e-4 * scale))
    (h_far : d_lb > d_hat * 1.001 + 1e-4 * scale) :
    d_exact > d_hat := by
  linarith

/-! ### 2. Line-Search CCD Superset Filtering Completeness (`m_ls_superset_pairs`) -/

/-- **Theorem (Line-Search CCD Superset Filter is Exact — Zero Missed Contacts)**:
    Whenever the CCD candidate superset `S ⊆ U` contains every active contact pair
    `{p ∈ U | d p < dHat}`, filtering `S` by `d p < dHat` produces the **EXACT** active set
    of the full universe `U`. -/
theorem superset_filter_exact {α : Type*} (S U : Set α) (d : α → ℝ) (dHat : ℝ)
    (hSU : S ⊆ U)
    (hcover : ∀ p ∈ U, d p < dHat → p ∈ S) :
    {p ∈ S | d p < dHat} = {p ∈ U | d p < dHat} := by
  ext p
  constructor
  · rintro ⟨hpS, hdp⟩
    exact ⟨hSU hpS, hdp⟩
  · rintro ⟨hpU, hdp⟩
    exact ⟨hcover p hpU hdp, hdp⟩

/-! ### 3. Edge-Edge Parallel Mollifier (`GIPC.cu:997-1015, 2270-2305`) -/

/-- Exact Edge-Edge mollifier `e(c, ε) = -(c²/ε²) + 2c/ε` (`GIPC.cu:1002`). -/
def mollifier (c ε : ℝ) : ℝ := -(1 / (ε * ε)) * c * c + (2 / ε) * c

def mollifier' (c ε : ℝ) : ℝ := 2 * (ε - c) / (ε * ε)

theorem mollifier_zero (ε : ℝ) : mollifier 0 ε = 0 := by
  unfold mollifier; ring

theorem mollifier_at_eps (ε : ℝ) (hε : ε ≠ 0) : mollifier ε ε = 1 := by
  unfold mollifier; field_simp [hε]; ring

theorem mollifier_deriv_at_eps (ε : ℝ) : mollifier' ε ε = 0 := by
  unfold mollifier'; ring

theorem hasDerivAt_mollifier (c ε : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (fun t => mollifier t ε) (mollifier' c ε) c := by
  unfold mollifier mollifier'
  have h1 : HasDerivAt (fun t : ℝ => -(1 / (ε * ε)) * t * t)
      (-(1 / (ε * ε)) * (2 * c)) c := by
    have hmul : (fun t : ℝ => -(1 / (ε * ε)) * t * t) = fun t => -(1 / (ε * ε)) * t ^ 2 := by
      funext t; ring
    rw [hmul]
    convert (hasDerivAt_pow 2 c).const_mul (-(1 / (ε * ε))) using 1
    ring
  have h2 : HasDerivAt (fun t : ℝ => (2 / ε) * t) (2 / ε) c := by
    simpa using (hasDerivAt_id c).const_mul (2 / ε)
  convert h1.add h2 using 1
  field_simp [hε]; ring

theorem hasDerivAt_mollifier_second (c ε : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (fun t => mollifier' t ε) (-(2 / (ε * ε))) c := by
  unfold mollifier'
  have h := (((hasDerivAt_const c ε).sub (hasDerivAt_id' c)).const_mul 2).div_const (ε * ε)
  convert h using 1
  field_simp [hε]

theorem mollifier_bounds_and_monotone (c ε : ℝ) (hε : 0 < ε) (hc0 : 0 ≤ c) (hcε : c ≤ ε) :
    0 ≤ mollifier c ε ∧ mollifier c ε ≤ 1 ∧ 0 ≤ mollifier' c ε := by
  have hε0 : ε ≠ 0 := ne_of_gt hε
  have hε2 : 0 < ε * ε := mul_pos hε hε
  refine ⟨?_, ?_, ?_⟩
  · unfold mollifier
    have heq : -(1 / (ε * ε)) * c * c + (2 / ε) * c = c * (2 * ε - c) / (ε * ε) := by
      field_simp [hε0]; ring
    rw [heq]
    exact div_nonneg (mul_nonneg hc0 (by linarith)) (le_of_lt hε2)
  · unfold mollifier
    have hdiff : 1 - (-(1 / (ε * ε)) * c * c + (2 / ε) * c) = (ε - c) ^ 2 / (ε * ε) := by
      field_simp [hε0]; ring
    have hpos : 0 ≤ (ε - c) ^ 2 / (ε * ε) := div_nonneg (sq_nonneg _) (le_of_lt hε2)
    linarith
  · unfold mollifier'
    exact div_nonneg (by linarith) (le_of_lt hε2)

/-- **Theorem (Mollifier × Barrier Exact `I1`-Derivative — `GIPC.cu:2277-2286`)**:
    For `E(I1, I2) = κ * mollifier(I1, ε_x) * (-(dHat² (I2 - 1)² ln I2))`, the `I1` derivative
    equals `κ * (-2 dHat² ln(I2) (I2 - 1)² (ε_x - I1) / ε_x²)`, matching `GIPC.cu:2281`! -/
theorem mollifier_barrier_deriv_I1 (κ dHat ε_x I1 I2 : ℝ) (hε : ε_x ≠ 0) :
    HasDerivAt
      (fun t => κ * mollifier t ε_x * (-(dHat ^ 2 * (I2 - 1) ^ 2 * Real.log I2)))
      (κ * (2 * dHat ^ 2 * Real.log I2 * (I1 - ε_x) * (I2 - 1) ^ 2) / (ε_x * ε_x)) I1 := by
  have h := ((hasDerivAt_mollifier I1 ε_x hε).const_mul κ).mul_const
    (-(dHat ^ 2 * (I2 - 1) ^ 2 * Real.log I2))
  convert h using 1
  unfold mollifier'
  field_simp [hε]; ring

/-! ### 4. Self-Friction Tangent Lift, Implicit Euler Inertia & CCD Zero-Penetration -/

/-- **Theorem (Self-Friction 12-DOF Lifted Hessian PSD & Rigid Translation Nullspace)**:
    For any 2×2 PSD tangent Hessian `projH` and 12-DOF contact sliding Jacobian `J_T`
    whose 4 nodal weights sum to `0` (`∑ w_k = 0`, e.g. PT `[1, -β0, -β1, -β2]` or EE `[1-s, s, -(1-t), -t]`):
    1. The lifted 12×12 Hessian `J_Tᵀ projH J_T` is strictly PSD;
    2. Any uniform 3D rigid translation `(d, d, d, d)` lies in its exact nullspace! -/
theorem self_friction_lifted_psd_and_translation_null
    (H00 H01 H11 : ℝ) (hPSD : ∀ vx vy : ℝ, 0 ≤ H00 * vx ^ 2 + 2 * H01 * vx * vy + H11 * vy ^ 2)
    (t1 t2 : Vec3) (w : Fin 4 → ℝ) (hw : ∑ k : Fin 4, w k = 0) :
    let relVec (x : Fin 4 → Vec3) : Vec3 := fun j => ∑ k : Fin 4, w k * x k j
    let quad12 (x : Fin 4 → Vec3) : ℝ :=
      let r := relVec x
      let vx := dot3 t1 r
      let vy := dot3 t2 r
      H00 * vx ^ 2 + 2 * H01 * vx * vy + H11 * vy ^ 2
    (∀ x, 0 ≤ quad12 x) ∧ (∀ d : Vec3, quad12 (fun _ => d) = 0) := by
  intro relVec quad12
  refine ⟨fun x => hPSD _ _, fun d => ?_⟩
  have hr : relVec (fun _ => d) = fun _ => 0 := by
    ext j
    dsimp only [relVec]
    rw [← Finset.sum_mul, hw, zero_mul]
  dsimp only [quad12]
  rw [hr]
  unfold dot3
  ring

/-- **Theorem (Implicit Euler Inertia Potential Strict Convexity)**:
    `E_inert(x) = ½ ∑_i m_i (x_i - x̃_i)²` with `m_i > 0` satisfies `E_inert(x) ≥ 0`,
    `E_inert(x) = 0 ↔ x = x̃`, and strictly positive second directional derivative
    `d²/dt² E_inert(x + t v) = ∑_i m_i v_i² > 0` for `v ≠ 0`. -/
theorem implicit_euler_inertia_strict_convex {n : ℕ} (m x_tilde : Fin n → ℝ)
    (hm : ∀ i, 0 < m i) :
    let E (x : Fin n → ℝ) : ℝ := (1 / 2 : ℝ) * ∑ i : Fin n, m i * (x i - x_tilde i) ^ 2
    (∀ x, 0 ≤ E x) ∧
    (∀ x, E x = 0 ↔ x = x_tilde) ∧
    (∀ (x v : Fin n → ℝ) (t : ℝ), E (fun i => x i + t * v i) =
      E x + t * (∑ i, m i * (x i - x_tilde i) * v i) +
      (1 / 2 : ℝ) * t ^ 2 * (∑ i, m i * (v i) ^ 2)) ∧
    (∀ v : Fin n → ℝ, v ≠ 0 → 0 < ∑ i : Fin n, m i * (v i) ^ 2) := by
  intro E
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x
    dsimp only [E]
    apply mul_nonneg (by norm_num)
    exact Finset.sum_nonneg fun i _ => mul_nonneg (le_of_lt (hm i)) (sq_nonneg _)
  · intro x
    constructor
    · intro hE
      have hsum0 : ∑ i : Fin n, m i * (x i - x_tilde i) ^ 2 = 0 := by
        dsimp only [E] at hE; linarith
      have hterm : ∀ i ∈ (Finset.univ : Finset (Fin n)), m i * (x i - x_tilde i) ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
          mul_nonneg (le_of_lt (hm i)) (sq_nonneg _)).mp hsum0
      ext i
      have hi := hterm i (Finset.mem_univ i)
      rcases mul_eq_zero.mp hi with hm0 | hsq0
      · exact absurd hm0 (ne_of_gt (hm i))
      · linarith [sq_eq_zero_iff.mp hsq0]
    · rintro rfl
      dsimp only [E]
      simp
  · intro x v t
    dsimp only [E]
    have h : ∑ i : Fin n, m i * (x i + t * v i - x_tilde i) ^ 2 =
        (∑ i, m i * (x i - x_tilde i) ^ 2) +
        2 * t * (∑ i, m i * (x i - x_tilde i) * v i) +
        t ^ 2 * (∑ i, m i * (v i) ^ 2) := by
      simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [h]; ring
  · intro v hv
    have hex : ∃ i, v i ≠ 0 := by
      by_contra h
      push_neg at h
      exact hv (funext h)
    rcases hex with ⟨i0, hi0⟩
    have hpos : 0 < m i0 * (v i0) ^ 2 := mul_pos (hm i0) (sq_pos_of_ne_zero hi0)
    have hle : m i0 * (v i0) ^ 2 ≤ ∑ i : Fin n, m i * (v i) ^ 2 :=
      Finset.single_le_sum (fun i _ => mul_nonneg (le_of_lt (hm i)) (sq_nonneg _)) (Finset.mem_univ i0)
    linarith

/-- **Theorem (CCD Line-Search Strictly Guarantees Zero Penetration — IVT)**:
    If a continuous contact gap function `d : ℝ → ℝ` starts strictly separated (`d 0 > 0`)
    and `α_TOI` is a valid conservative Time-Of-Impact (`∀ t ∈ [0, α_TOI), d t ≠ 0`),
    then EVERY backtracking step size `α ∈ [0, α_TOI)` (including `0.8 * α_TOI`) preserves
    **strict separation `d α > 0`** (impossible to tunnel/penetrate!). -/
theorem ccd_step_strictly_penetration_free (d : ℝ → ℝ) (α_TOI α : ℝ)
    (hcont : ContinuousOn d (Set.Icc 0 α))
    (hd0 : 0 < d 0)
    (hα0 : 0 ≤ α)
    (hα_lt : α < α_TOI)
    (hTOI : ∀ t, 0 ≤ t → t < α_TOI → d t ≠ 0) :
    0 < d α := by
  by_contra hle
  push_neg at hle
  have hmem : (0 : ℝ) ∈ Set.Icc (d α) (d 0) := ⟨hle, le_of_lt hd0⟩
  have hIVT := intermediate_value_Icc' hα0 hcont hmem
  rcases hIVT with ⟨t, ⟨ht0, htα⟩, hdt0⟩
  exact hTOI t ht0 (lt_of_le_of_lt htα hα_lt) hdt0

end

end StiffGIPC.CollisionAndLineSearch
