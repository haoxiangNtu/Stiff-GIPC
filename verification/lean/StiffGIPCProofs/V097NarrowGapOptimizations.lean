import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic
import StiffGIPCProofs.IPCBarrier

/-!
# Stiff-GIPC Narrow-Gap Accuracy-Preserving Optimizations (Lean 4 + Mathlib)

Machine-checked formal proofs (`0 sorry`, standard Lean axioms only) for all three
accuracy-preserving GPU optimizations closing the remaining narrow gaps against
`libuipc@40d9d4b1`:

1. **Precomputed Dihedral Bending Rest Constants & `9×9` Orthonormal Helmert Subspace
   SPD Projection** (`femEnergy.cu:PrepareDihedralRestInfo`, `_calculate_bending_gradient_hessian`):
   - Exact invariance of precomputed `(rest_theta, rest_len, l0² / (A1 + A2))`,
   - Exact zero-angle rank-1 PSD shortcut (`2 w g gᵀ`),
   - Exact column-sum zero (`U₄ᵀ 1₄ = 0`) and orthonormality (`U₄ᵀ U₄ = I₃`) of the `4×3`
     Helmert basis,
   - Exact completeness on the translation-orthogonal subspace (`v₀+v₁+v₂+v₃ = 0 ⟹ U₄ U₄ᵀ v = v`),
   - Exact `12×12` PSD preservation and rigid-translation nullspace of `(U₄ ⊗ I₃) S₉ (U₄ᵀ ⊗ I₃)`.

2. **Per-Body / Per-Pair Contact Barrier Stiffness Table (`contact_tabular` & Series-Compliance
   Variational Consistency)** (`GIPC.cu:_pair_kappa_scale`, `_gd_kappa_scale`, `updatePerBodyKappaScales`):
   - Strict positivity, symmetry, self-contact idempotence, homogeneous scalar identity,
     and compliant-body series-dominance (`s_b ≤ s_a ⟹ Φ(a, b) = s_b`),
   - Exact variational scaling consistency across barrier energy, gradient (`HasDerivAt`),
     second derivative / Hessian strict positivity, and lagged friction normal force `λ`,
   - Corridor safety of automatic mass-adaptive FEM scaling `auto_s ∈ [s_min, 1]`.

3. **Zero-Sync BCOO Conversion, Contiguous FEM Suffix MAS Slice, and Dynamic-Offset
   Assembly CUDA Graphs** (`converter.cu:_conv_finalize_copy_and_cut_k`,
   `fem_mas_preconditioner.cu`, `MASPreconditioner.cu:setPreconditioner_bcoo_dev`,
   `GIPC.cu:launchFemHessGraph`):
   - Exact equivalence `(offset ≤ row < N ∧ offset ≤ col < N) ↔ offset ≤ row` on any
     upper-triangular BCOO matrix (`0 ≤ row ≤ col < N`),
   - Exact equivalence between `ParallelFor + DeviceSelect::Flagged` and the contiguous
     binary-search suffix `[cut, nuniq)` on `(row, col)`-sorted BCOO triplets,
   - Exact device unique-count formula `nuniq = uid[L - 1] + 1 ≤ L` from exclusive scan,
   - Pairwise disjointness & exact partition of mapped dynamic offsets `[off_tet, off_bend, off_tri, off_soft]`
     for zero-recapture FEM Gradient/Hessian CUDA Graphs.
-/

namespace StiffGIPC
namespace V097NarrowGapOptimizations

open scoped BigOperators Matrix

noncomputable section

-- ============================================================================
-- SECTION 1: Precomputed Dihedral Rest Constants & 9x9 Helmert SPD Projection
-- ============================================================================

/-- Precomputed rest hinge constant `c_rest = l0^2 / (A1 + A2)` produces the exact
    same dihedral bending energy as per-step rest-geometry evaluation, and is non-negative. -/
def dihedralEnergyLive (k l0 A1 A2 theta theta0 theta_p : ℝ) : ℝ :=
  k * (l0 ^ 2 / (A1 + A2)) * (theta - theta0 - theta_p) ^ 2

def dihedralEnergyPrecomp (k c_rest theta0 theta theta_p : ℝ) : ℝ :=
  k * c_rest * (theta - theta0 - theta_p) ^ 2

theorem precomputed_dihedral_rest_exact
    (k l0 A1 A2 theta theta0 theta_p : ℝ)
    (hk : 0 ≤ k) (hA : 0 < A1 + A2) :
    let c_rest := l0 ^ 2 / (A1 + A2)
    dihedralEnergyPrecomp k c_rest theta0 theta theta_p =
      dihedralEnergyLive k l0 A1 A2 theta theta0 theta_p ∧
    0 ≤ dihedralEnergyPrecomp k c_rest theta0 theta theta_p := by
  dsimp [dihedralEnergyPrecomp, dihedralEnergyLive]
  refine ⟨by ring, ?_⟩
  have hdiv : 0 ≤ l0 ^ 2 / (A1 + A2) := div_nonneg (sq_nonneg l0) (le_of_lt hA)
  exact mul_nonneg (mul_nonneg hk hdiv) (sq_nonneg _)

/-- Exact zero-angle (`Δθ = 0`) rank-1 bending Hessian shortcut `M₁₂ = 2 w g gᵀ`:
    when `Δθ = 0`, the Gauss-Newton term `2 w g gᵀ` is exact (`2 w Δθ ∇²θ = 0`) and
    is already PSD without running any eigensolver sweeps. -/
theorem dihedral_rank1_zero_angle_psd
    (w : ℝ) (hw : 0 ≤ w) (g x : Fin 12 → ℝ) :
    (∑ i : Fin 12, ∑ j : Fin 12, x i * (2 * w * g i * g j) * x j) =
      2 * w * (∑ i : Fin 12, g i * x i) ^ 2 ∧
    0 ≤ (∑ i : Fin 12, ∑ j : Fin 12, x i * (2 * w * g i * g j) * x j) := by
  have hfact :
      (∑ i : Fin 12, ∑ j : Fin 12, x i * (2 * w * g i * g j) * x j) =
      2 * w * (∑ i : Fin 12, g i * x i) ^ 2 := by
    calc
      (∑ i : Fin 12, ∑ j : Fin 12, x i * (2 * w * g i * g j) * x j)
          = ∑ i : Fin 12, (2 * w * (g i * x i)) * (∑ j : Fin 12, g j * x j) := by
            apply Finset.sum_congr rfl
            intro i _
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro j _
            ring
      _ = (∑ i : Fin 12, 2 * w * (g i * x i)) * (∑ j : Fin 12, g j * x j) := by
            rw [← Finset.sum_mul]
      _ = (2 * w * (∑ i : Fin 12, g i * x i)) * (∑ j : Fin 12, g j * x j) := by
            rw [← Finset.mul_sum]
      _ = 2 * w * (∑ i : Fin 12, g i * x i) ^ 2 := by ring
  refine ⟨hfact, ?_⟩
  rw [hfact]
  exact mul_nonneg (by linarith) (sq_nonneg _)

/-- The 4x3 orthonormal Helmert basis `U₄` spanning `{v ∈ ℝ⁴ | v₀ + v₁ + v₂ + v₃ = 0}`. -/
def helmert4 : Matrix (Fin 4) (Fin 3) ℝ :=
  fun a c =>
    match a.val, c.val with
    | 0, 0 =>  1 / Real.sqrt 2
    | 1, 0 => -1 / Real.sqrt 2
    | 2, 0 =>  0
    | 3, 0 =>  0
    | 0, 1 =>  1 / Real.sqrt 6
    | 1, 1 =>  1 / Real.sqrt 6
    | 2, 1 => -2 / Real.sqrt 6
    | 3, 1 =>  0
    | 0, 2 =>  1 / Real.sqrt 12
    | 1, 2 =>  1 / Real.sqrt 12
    | 2, 2 =>  1 / Real.sqrt 12
    | 3, 2 => -3 / Real.sqrt 12
    | _, _ =>  0

/-- Every column of `helmert4` sums to zero (`U₄ᵀ 1₄ = 0`, annihilating rigid translations). -/
theorem helmert4_col_sum_zero (c : Fin 3) :
    (∑ a : Fin 4, helmert4 a c) = 0 := by
  fin_cases c <;>
  · simp [Fin.sum_univ_four, helmert4]
    ring

/-- `helmert4` has strictly orthonormal columns: `U₄ᵀ U₄ = I₃`. -/
theorem helmert4_orthonormal (c₁ c₂ : Fin 3) :
    (∑ a : Fin 4, helmert4 a c₁ * helmert4 a c₂) = if c₁ = c₂ then 1 else 0 := by
  have hs2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hs6 : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hs12 : Real.sqrt 12 ^ 2 = 12 := Real.sq_sqrt (by norm_num)
  have h2ne : Real.sqrt 2 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  have h6ne : Real.sqrt 6 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  have h12ne : Real.sqrt 12 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  fin_cases c₁ <;> fin_cases c₂ <;>
  · simp [Fin.sum_univ_four, helmert4]
    try field_simp [h2ne, h6ne, h12ne]
    try nlinarith [hs2, hs6, hs12]

/-- `U₄ U₄ᵀ` is the exact identity on every zero-sum vector `v₀ + v₁ + v₂ + v₃ = 0`:
    projecting `M₁₂` in the 9D Helmert subspace loses zero bending information! -/
theorem helmert4_projector_on_zero_sum
    (v : Fin 4 → ℝ) (hv : v 0 + v 1 + v 2 + v 3 = 0) (a : Fin 4) :
    (∑ c : Fin 3, helmert4 a c * (∑ b : Fin 4, helmert4 b c * v b)) = v a := by
  have hs2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hs6 : Real.sqrt 6 ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hs12 : Real.sqrt 12 ^ 2 = 12 := Real.sq_sqrt (by norm_num)
  have h2ne : Real.sqrt 2 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  have h6ne : Real.sqrt 6 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  have h12ne : Real.sqrt 12 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  fin_cases a <;>
  · simp [Fin.sum_univ_three, Fin.sum_univ_four, helmert4]
    field_simp [h2ne, h6ne, h12ne]
    nlinarith [hs2, hs6, hs12, hv]

private lemma helmert_quad_eq
    (S9 : (Fin 3 × Fin 3) → (Fin 3 × Fin 3) → ℝ)
    (x : (Fin 4 × Fin 3) → ℝ) :
    let z : (Fin 3 × Fin 3) → ℝ := fun cd => ∑ a : Fin 4, helmert4 a cd.1 * x (a, cd.2)
    (∑ u : (Fin 4 × Fin 3), ∑ v : (Fin 4 × Fin 3),
      x u * (∑ c₁ : Fin 3, ∑ c₂ : Fin 3,
        helmert4 u.1 c₁ * S9 (c₁, u.2) (c₂, v.2) * helmert4 v.1 c₂) * x v) =
    (∑ p : (Fin 3 × Fin 3), ∑ q : (Fin 3 × Fin 3), z p * S9 p q * z q) := by
  intro z
  have h1 : ∀ u : (Fin 4 × Fin 3),
      (∑ v : (Fin 4 × Fin 3),
        x u * (∑ c₁ : Fin 3, ∑ c₂ : Fin 3,
          helmert4 u.1 c₁ * S9 (c₁, u.2) (c₂, v.2) * helmert4 v.1 c₂) * x v) =
      ∑ c₁ : Fin 3, ∑ q : (Fin 3 × Fin 3),
        (helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) q * z q := by
    intro u
    calc
      (∑ v : (Fin 4 × Fin 3),
          x u * (∑ c₁ : Fin 3, ∑ c₂ : Fin 3,
            helmert4 u.1 c₁ * S9 (c₁, u.2) (c₂, v.2) * helmert4 v.1 c₂) * x v)
          = ∑ v : (Fin 4 × Fin 3), ∑ c₁ : Fin 3, ∑ c₂ : Fin 3,
              (helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) (c₂, v.2) * (helmert4 v.1 c₂ * x v) := by
            apply Finset.sum_congr rfl; intro v _
            rw [Finset.mul_sum, Finset.sum_mul]
            apply Finset.sum_congr rfl; intro c₁ _
            rw [Finset.mul_sum, Finset.sum_mul]
            apply Finset.sum_congr rfl; intro c₂ _
            ring
      _ = ∑ c₁ : Fin 3, ∑ v : (Fin 4 × Fin 3), ∑ c₂ : Fin 3,
            (helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) (c₂, v.2) * (helmert4 v.1 c₂ * x v) := by
            rw [Finset.sum_comm]
      _ = ∑ c₁ : Fin 3, ∑ q : (Fin 3 × Fin 3),
            (helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) q * z q := by
            apply Finset.sum_congr rfl; intro c₁ _
            simp only [Fintype.sum_prod_type, z]
            calc
              (∑ a₂ : Fin 4, ∑ d₂ : Fin 3, ∑ c₂ : Fin 3,
                  (helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) (c₂, d₂) * (helmert4 a₂ c₂ * x (a₂, d₂)))
                  = ∑ d₂ : Fin 3, ∑ a₂ : Fin 4, ∑ c₂ : Fin 3,
                      (helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) (c₂, d₂) * (helmert4 a₂ c₂ * x (a₂, d₂)) := by
                    rw [Finset.sum_comm]
              _ = ∑ d₂ : Fin 3, ∑ c₂ : Fin 3, ∑ a₂ : Fin 4,
                    ((helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) (c₂, d₂)) * (helmert4 a₂ c₂ * x (a₂, d₂)) := by
                    apply Finset.sum_congr rfl; intro d₂ _
                    rw [Finset.sum_comm]
              _ = ∑ c₂ : Fin 3, ∑ d₂ : Fin 3,
                    (helmert4 u.1 c₁ * x u) * S9 (c₁, u.2) (c₂, d₂) *
                    (∑ a₂ : Fin 4, helmert4 a₂ c₂ * x (a₂, d₂)) := by
                    rw [Finset.sum_comm]
                    apply Finset.sum_congr rfl; intro c₂ _
                    apply Finset.sum_congr rfl; intro d₂ _
                    rw [← Finset.mul_sum]
  simp_rw [h1]
  simp only [Fintype.sum_prod_type]
  calc
    (∑ a₁ : Fin 4, ∑ d₁ : Fin 3, ∑ c₁ : Fin 3, ∑ c₂ : Fin 3, ∑ d₂ : Fin 3,
        (helmert4 a₁ c₁ * x (a₁, d₁)) * S9 (c₁, d₁) (c₂, d₂) * z (c₂, d₂))
        = ∑ d₁ : Fin 3, ∑ a₁ : Fin 4, ∑ c₁ : Fin 3, ∑ c₂ : Fin 3, ∑ d₂ : Fin 3,
            (helmert4 a₁ c₁ * x (a₁, d₁)) * S9 (c₁, d₁) (c₂, d₂) * z (c₂, d₂) := by
          rw [Finset.sum_comm]
    _ = ∑ d₁ : Fin 3, ∑ c₁ : Fin 3, ∑ a₁ : Fin 4,
          (helmert4 a₁ c₁ * x (a₁, d₁)) *
          (∑ c₂ : Fin 3, ∑ d₂ : Fin 3, S9 (c₁, d₁) (c₂, d₂) * z (c₂, d₂)) := by
          apply Finset.sum_congr rfl; intro d₁ _
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl; intro c₁ _
          apply Finset.sum_congr rfl; intro a₁ _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro c₂ _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro d₂ _
          ring
    _ = ∑ c₁ : Fin 3, ∑ d₁ : Fin 3, ∑ c₂ : Fin 3, ∑ d₂ : Fin 3,
          z (c₁, d₁) * S9 (c₁, d₁) (c₂, d₂) * z (c₂, d₂) := by
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl; intro c₁ _
          apply Finset.sum_congr rfl; intro d₁ _
          rw [← Finset.sum_mul]
          dsimp [z]
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro c₂ _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl; intro d₂ _
          ring

/-- `12×9` Kronecker-lifted Helmert basis `(U₄ ⊗ I₃)` indexed on `(Fin 4 × Fin 3)` vs `(Fin 3 × Fin 3)`.
    Lifting any `9×9` symmetric PSD matrix `S₉` back to `12×12` preserves symmetry, PSD,
    and exact rigid-translation nullspace! -/
theorem helmert12x9_lift_preserves_psd_and_trans_null
    (S9 : (Fin 3 × Fin 3) → (Fin 3 × Fin 3) → ℝ)
    (hPSD : ∀ z : (Fin 3 × Fin 3) → ℝ,
      0 ≤ ∑ p : (Fin 3 × Fin 3), ∑ q : (Fin 3 × Fin 3), z p * S9 p q * z q)
    (x : (Fin 4 × Fin 3) → ℝ)
    (t : Fin 3 → ℝ) :
    let H12 : (Fin 4 × Fin 3) → (Fin 4 × Fin 3) → ℝ :=
      fun ad₁ ad₂ => ∑ c₁ : Fin 3, ∑ c₂ : Fin 3,
        helmert4 ad₁.1 c₁ * S9 (c₁, ad₁.2) (c₂, ad₂.2) * helmert4 ad₂.1 c₂
    0 ≤ (∑ u : (Fin 4 × Fin 3), ∑ v : (Fin 4 × Fin 3), x u * H12 u v * x v) ∧
    (∀ u : (Fin 4 × Fin 3), (∑ v : (Fin 4 × Fin 3), H12 u v * t v.2) = 0) := by
  intro H12
  refine ⟨?_, ?_⟩
  · dsimp [H12]
    rw [helmert_quad_eq S9 x]
    exact hPSD _
  · intro u
    dsimp [H12]
    rw [Fintype.sum_prod_type]
    calc
      (∑ a₂ : Fin 4, ∑ d₂ : Fin 3,
          (∑ c₁ : Fin 3, ∑ c₂ : Fin 3,
            helmert4 u.1 c₁ * S9 (c₁, u.2) (c₂, d₂) * helmert4 a₂ c₂) * t d₂)
          = ∑ d₂ : Fin 3, ∑ c₁ : Fin 3, ∑ c₂ : Fin 3,
              (helmert4 u.1 c₁ * S9 (c₁, u.2) (c₂, d₂) * t d₂) *
              (∑ a₂ : Fin 4, helmert4 a₂ c₂) := by
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro d₂ _
            simp_rw [Finset.sum_mul]
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro c₁ _
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro c₂ _
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl; intro a₂ _
            ring
      _ = 0 := by
            apply Finset.sum_eq_zero; intro d₂ _
            apply Finset.sum_eq_zero; intro c₁ _
            apply Finset.sum_eq_zero; intro c₂ _
            rw [helmert4_col_sum_zero c₂, mul_zero]


-- ============================================================================
-- SECTION 2: Per-Body / Per-Pair Contact Stiffness Table (`contact_tabular`)
-- ============================================================================

/-- Device `_pair_kappa_scale` law: explicit symmetric pair override `ov a b > 0` takes
    priority; otherwise two bodies in contact combine via series compliance `min (s a) (s b)`. -/
def pairKappaScale {n : ℕ} (s : Fin n → ℝ) (ov : Fin n → Fin n → ℝ)
    (a b : Fin n) : ℝ :=
  if 0 < ov a b then ov a b else min (s a) (s b)

/-- Strict positivity: positive per-body scales guarantee `pairKappaScale > 0` for all pairs. -/
theorem pairKappaScale_pos {n : ℕ} (s : Fin n → ℝ) (ov : Fin n → Fin n → ℝ)
    (hs : ∀ k : Fin n, 0 < s k) (a b : Fin n) :
    0 < pairKappaScale s ov a b := by
  unfold pairKappaScale
  split_ifs with h
  · exact h
  · exact lt_min (hs a) (hs b)

/-- Exact symmetry: symmetric override table yields symmetric pair stiffness `Φ(a,b) = Φ(b,a)`. -/
theorem pairKappaScale_symm {n : ℕ} (s : Fin n → ℝ) (ov : Fin n → Fin n → ℝ)
    (hov : ∀ i j : Fin n, ov i j = ov j i) (a b : Fin n) :
    pairKappaScale s ov a b = pairKappaScale s ov b a := by
  unfold pairKappaScale
  rw [hov a b, min_comm]

/-- Self-contact idempotence (`Φ(a, a) = s_a`) and homogeneous identity (`∀ k, s_k = 1 ⟹ Φ(a, b) = 1`). -/
theorem pairKappaScale_self_and_homogeneous {n : ℕ} (s : Fin n → ℝ) (ov : Fin n → Fin n → ℝ)
    (hno : ∀ i j : Fin n, ov i j ≤ 0) (a b : Fin n) :
    pairKappaScale s ov a a = s a ∧
    ((∀ k : Fin n, s k = 1) → pairKappaScale s ov a b = 1) := by
  refine ⟨?_, ?_⟩
  · unfold pairKappaScale
    rw [if_neg (not_lt.mpr (hno a a)), min_self]
  · intro h1
    unfold pairKappaScale
    rw [if_neg (not_lt.mpr (hno a b)), h1 a, h1 b, min_self]

/-- Series-compliance dominance (`libuipc` `contact_tabular` split stiffness parity):
    when a compliant cloth/FEM body (`s_b ≤ s_a`) contacts ANY stiffer body (Fixed OR Free ABD),
    both `(a, b)` and `(b, a)` adopt `s_b`. -/
theorem pairKappaScale_compliant_dominant {n : ℕ} (s : Fin n → ℝ) (ov : Fin n → Fin n → ℝ)
    (a b : Fin n) (hno_ab : ov a b ≤ 0) (hno_ba : ov b a ≤ 0) (hle : s b ≤ s a) :
    pairKappaScale s ov a b = s b ∧ pairKappaScale s ov b a = s b := by
  unfold pairKappaScale
  rw [if_neg (not_lt.mpr hno_ab), if_neg (not_lt.mpr hno_ba), min_eq_right hle, min_eq_left hle]
  exact ⟨rfl, rfl⟩

/-- Variational consistency of per-pair/per-body scaled IPC log-barrier:
    multiplying `κ` by `φ = Φ(a, b) > 0` across energy (`_getBarrierEnergy_Reduction_3D` AND
    line-search `_getBarrierEnergy_dev`), gradient, Hessian, and lagged friction normal force `λ`
    preserves exact `HasDerivAt` and strict convexity on `0 < x < dHat`. -/
theorem scaled_barrier_variational_consistency
    (kappa phi dHat x : ℝ)
    (hk : 0 < kappa) (hphi : 0 < phi) (hx : 0 < x) (hxd : x < dHat) :
    let keff := kappa * phi
    HasDerivAt (fun s => keff * IPCBarrier.barrier s dHat)
               (keff * IPCBarrier.g_b x dHat) x ∧
    HasDerivAt (fun s => keff * IPCBarrier.g_b s dHat)
               (keff * IPCBarrier.H_b x dHat) x ∧
    0 < keff * IPCBarrier.barrier x dHat ∧
    0 < keff * IPCBarrier.H_b x dHat ∧
    0 < -(keff) * 2 * Real.sqrt x * IPCBarrier.g_b x dHat := by
  intro keff
  have hkeff : 0 < keff := mul_pos hk hphi
  have hd : 0 < dHat := lt_trans hx hxd
  have hd1 := (IPCBarrier.hasDerivAt_barrier_x x dHat (ne_of_gt hx) (ne_of_gt hd)).const_mul keff
  have hd2 := (IPCBarrier.hasDerivAt_gb_x x dHat (ne_of_gt hx) (ne_of_gt hd)).const_mul keff
  have hb_pos : 0 < IPCBarrier.barrier x dHat := IPCBarrier.barrier_pos x dHat hx hxd
  have hgb_neg : IPCBarrier.g_b x dHat < 0 := IPCBarrier.gb_neg x dHat hx hxd
  have hHb_pos : 0 < IPCBarrier.H_b x dHat := IPCBarrier.Hb_pos x dHat hx hxd
  refine ⟨hd1, hd2, mul_pos hkeff hb_pos, mul_pos hkeff hHb_pos, ?_⟩
  have hsq : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx
  have h1 : 0 < keff * 2 * Real.sqrt x := mul_pos (mul_pos hkeff (by norm_num)) hsq
  have h2 : 0 < -IPCBarrier.g_b x dHat := neg_pos.mpr hgb_neg
  have h3 : 0 < (keff * 2 * Real.sqrt x) * (-IPCBarrier.g_b x dHat) := mul_pos h1 h2
  linarith

/-- Automatic mass-adaptive FEM scaling `auto_s = clamp(targ_b / kappa, s_min, 1)` stays
    strictly inside `[s_min, 1]`, guaranteeing `0 < s_min * kappa ≤ kappa_eff ≤ kappa`. -/
theorem auto_perbody_kappa_corridor
    (kappa targ_b s_min : ℝ)
    (hk : 0 < kappa) (hsmin_pos : 0 < s_min) (hsmin_le : s_min ≤ 1) :
    let auto_s := max s_min (min 1 (targ_b / kappa))
    s_min ≤ auto_s ∧ auto_s ≤ 1 ∧
    0 < kappa * auto_s ∧
    s_min * kappa ≤ kappa * auto_s ∧ kappa * auto_s ≤ kappa := by
  intro auto_s
  have h1 : s_min ≤ auto_s := le_max_left _ _
  have h2 : auto_s ≤ 1 := max_le hsmin_le (min_le_left _ _)
  have hpos : 0 < kappa * auto_s := mul_pos hk (lt_of_lt_of_le hsmin_pos h1)
  refine ⟨h1, h2, hpos, ?_, ?_⟩
  · nlinarith
  · nlinarith


-- ============================================================================
-- SECTION 3: Zero-Sync BCOO, Contiguous FEM Suffix MAS Slice & Dynamic-Offset Graphs
-- ============================================================================

/-- On any upper-triangular BCOO matrix (`0 ≤ row ≤ col < N`), the 2D FEM submatrix
    predicate `(offset ≤ row < N ∧ offset ≤ col < N)` simplifies to `offset ≤ row`. -/
theorem upper_bcoo_fem_submatrix_iff_row_ge
    (offset N r c : ℕ) (hrc : r ≤ c) (hcN : c < N) :
    ((offset ≤ r ∧ r < N) ∧ (offset ≤ c ∧ c < N)) ↔ offset ≤ r := by
  constructor
  · intro h
    exact h.1.1
  · intro hor
    refine ⟨⟨hor, lt_of_le_of_lt hrc hcN⟩, ⟨le_trans hor hrc, hcN⟩⟩

/-- Exactness of the zero-sync contiguous FEM suffix `[cut, nuniq)`:
    for any `(row, col)`-sorted upper-triangular BCOO array (`rows` monotone non-decreasing,
    `rows i ≤ cols i < N`) and binary-search lower bound `cut`, an index `i < nuniq` belongs
    to the FEM diagonal subsystem `[offset, N) × [offset, N)` iff `cut ≤ i`.
    This proves `MAS_Preconditioner::assemble` can read `[cut, nuniq)` directly without
    `ParallelFor + CUB DeviceSelect::Flagged + cudaEventSynchronize + indices[]` gather! -/
theorem sorted_rows_lower_bound_suffix_exact
    (nuniq offset N cut : ℕ)
    (rows cols : ℕ → ℕ)
    (hupper : ∀ i < nuniq, rows i ≤ cols i ∧ cols i < N)
    (hBelow : ∀ i < cut, rows i < offset)
    (hAbove : ∀ i, cut ≤ i → i < nuniq → offset ≤ rows i)
    (i : ℕ) (hi : i < nuniq) :
    (((offset ≤ rows i ∧ rows i < N) ∧ (offset ≤ cols i ∧ cols i < N)) ↔ cut ≤ i) := by
  have hu := hupper i hi
  rw [upper_bcoo_fem_submatrix_iff_row_ge offset N (rows i) (cols i) hu.1 hu.2]
  constructor
  · intro hor
    by_contra hlt
    push_neg at hlt
    exact absurd hor (not_le.mpr (hBelow i hlt))
  · intro hge
    exact hAbove i hge hi

/-- In `_conv_finalize_copy_and_cut_k`, `nuniq = uid[L - 1] + 1` where `uid` is the exclusive
    prefix sum of 0/1 segment-change flags `heads[0..L-2]` (`heads[i] ≤ 1`):
    `nuniq` equals `1 + ∑_{j < L-1} heads[j]` and satisfies `1 ≤ nuniq ∧ nuniq ≤ L`,
    guaranteeing a launch of `L` threads copies 100% of `[0, nuniq)` without host sync. -/
theorem exclusive_scan_last_uid_plus_one_bounds
    (L : ℕ) (hL : 1 ≤ L)
    (heads : ℕ → ℕ) (h01 : ∀ j < L - 1, heads j ≤ 1) :
    let uid_last := ∑ j ∈ Finset.range (L - 1), heads j
    let nuniq := uid_last + 1
    1 ≤ nuniq ∧ nuniq ≤ L := by
  intro uid_last nuniq
  refine ⟨Nat.le_add_left 1 uid_last, ?_⟩
  have hsum : uid_last ≤ ∑ _j ∈ Finset.range (L - 1), 1 := by
    apply Finset.sum_le_sum
    intro j hj
    exact h01 j (Finset.mem_range.mp hj)
  simp only [Finset.sum_const, Finset.card_range, smul_eq_mul, mul_one] at hsum
  omega

/-- Mapped dynamic triplet offsets `[off₀, off₁, off₂, off₃]` in `GIPC::launchFemHessGraph`
    partition `[start, start + 10*N_tet + 10*N_edge + 6*N_tri + N_soft)` into four
    pairwise-disjoint contiguous intervals for EVERY dynamic Newton `start : ℕ`,
    allowing one cached CUDA Graph to execute across arbitrary contact triplet counts. -/
theorem fem_graph_mapped_offsets_partition_exact
    (start nTet nEdge nTri nSoft idx : ℕ) :
    let off0 := start
    let off1 := off0 + 10 * nTet
    let off2 := off1 + 10 * nEdge
    let off3 := off2 + 6 * nTri
    let offEnd := off3 + nSoft
    (start ≤ idx ∧ idx < offEnd) ↔
      ((off0 ≤ idx ∧ idx < off1) ∨
       (off1 ≤ idx ∧ idx < off2) ∨
       (off2 ≤ idx ∧ idx < off3) ∨
       (off3 ≤ idx ∧ idx < offEnd)) := by
  dsimp
  omega

end
end V097NarrowGapOptimizations
end StiffGIPC
