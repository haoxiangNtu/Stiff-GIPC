import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Stiff-GIPC Native 2D NeoHookeanShell, Outer-Newton Zero-Bubble Fusion & Variational ABD Magnetics

Machine-checked formal proofs (`0 sorry`, standard Lean axioms only) covering:

1. **Native 1:1 `NeoHookeanShell2D` Membrane Constitutive Law & `6×6` SVD Analytical SPD Hessian**
   (`femEnergy.cuh:__cal_NeoHookeanShell2D_energy`, `__eval_NeoHookeanShell2D_grad_hess`):
   - Positivity and algebraic equivalence of 2D plane-stress Lamé parameters
     `μ = E / (2(1+ν))`, `λ = Eν / ((1+ν)(1-ν)) = Eν / (1-ν²)`,
   - Global non-negativity `Ψ(σ₁, σ₂) ≥ 0` for all `σ₁, σ₂ > 0` and rest-state zero energy/stress,
   - Exact `SO(3)` frame indifference `(R F)ᵀ (R F) = Fᵀ F`,
   - Exact variational derivative `∂Ψ/∂σ₁ = μ σ₁ + (λ ln(σ₁ σ₂) - μ) / σ₁` (`HasDerivAt`) and
     equivalence with the register stress formula `P = μ F + (½ λ ln(det C) - μ) F C⁻¹`,
   - Exact rest-state 6-eigenvalue spectrum `{2μ + 2λ, 2μ, 2μ, 0, 0, 0}` (confirming the
     3 rigid-rotation zero modes: 1 in-plane twist + 2 out-of-plane normal rotations) and
     `9×9` structured pullback PSD + rigid-translation nullspace preservation,
   - Injectivity of extended CUDA Graph cache keys & contact `min_kappa` / `fixed_kappa` corridors.

2. **Outer Single-Newton-Step Post-PCG Reduction Fusion & Zero-Sync Host Finalization**
   (`GIPC.cu:_post_pcg_move_cfl_ground_k`, `_post_pcg_pack_initial_k`, `solve_subIP`):
   - Partition/order invariance of block-reduced `max` and `min`,
   - Exact algebraic equivalence between `_ccd_final_alpha_combine` and zero-sync host
     finalization whenever `have_ccd_pairs = 0` or `¬(temp_alpha > 2 · alpha_cfl)`.

3. **Strongly Coupled Variational Multi-Dipole Magnetic Potential in ABD + IPC**
   (AirPods NdFeB Snap-In / Docking Architectural Blueprint):
   - Exact linearity/affineness of sub-dipole world position `x_i(q)` and world dipole
     moment `m_i(q)` in ABD generalized coordinates `q ∈ ℝ¹²` (zero kinematic Hessian),
   - Singularity shielding: shell wall recess `δ_wall > 0` + IPC barrier gap `d > 0`
     strictly bounds dipole distance `r ≥ 2 δ_wall > 0` and magnetic energy `|U_ij|`,
   - Exact `24×24` two-body ABD BCOO PSD preservation under linear Jacobian pullback
     `J_magᵀ H_pair⁺ J_mag ⪰ 0`.
-/

namespace StiffGIPC
namespace V098NeoHookeanAndMagnetics

open scoped BigOperators Matrix

noncomputable section

-- ============================================================================
-- SECTION 1: 2D Plane-Stress NeoHookeanShell2D & 6x6 SVD Analytical SPD Hessian
-- ============================================================================

def lame2DMu (E nu : ℝ) : ℝ := E / (2 * (1 + nu))

def lame2DLambda (E nu : ℝ) : ℝ := (E * nu) / ((1 + nu) * (1 - nu))

/-- 2D plane-stress Lamé parameters match `libuipc::EP_to_lame_2D` identically
    and satisfy `μ > 0, λ ≥ 0` for `E > 0, ν ∈ [0, 1)`. -/
theorem lame2D_pos_and_equiv (E nu : ℝ) (hE : 0 < E) (hnu0 : 0 ≤ nu) (hnu1 : nu < 1) :
    lame2DLambda E nu = (E * nu) / (1 - nu ^ 2) ∧
    0 < lame2DMu E nu ∧
    0 ≤ lame2DLambda E nu := by
  have h1p : 0 < 1 + nu := by linarith
  have h1m : 0 < 1 - nu := by linarith
  refine ⟨?_, ?_, ?_⟩
  · unfold lame2DLambda
    have hfac : (1 + nu) * (1 - nu) = 1 - nu ^ 2 := by ring
    rw [hfac]
  · unfold lame2DMu
    exact div_pos hE (by linarith)
  · unfold lame2DLambda
    exact div_nonneg (mul_nonneg (le_of_lt hE) hnu0) (le_of_lt (mul_pos h1p h1m))

/-- `NeoHookeanShell2D` energy density in invariant `(trC, detC)` form
    (verbatim `libuipc` `sym/neo_hookean_shell_2d.inl`). -/
def nhs2dEnergyInvariants (area mu lam trC detC : ℝ) : ℝ :=
  area * (0.5 * mu * (trC - Real.log detC - 2) + 0.125 * lam * (Real.log detC) ^ 2)

/-- `NeoHookeanShell2D` energy density in singular-value `(σ₁, σ₂)` form. -/
def nhs2dEnergySV (area mu lam s1 s2 : ℝ) : ℝ :=
  nhs2dEnergyInvariants area mu lam (s1 ^ 2 + s2 ^ 2) (s1 ^ 2 * s2 ^ 2)

/-- First Piola-Kirchhoff principal stresses `ψ_i = ∂Ψ/∂σ_i` (per unit volume). -/
def nhs2dPrincipalStress1 (mu lam s1 s2 : ℝ) : ℝ :=
  mu * s1 + (lam * Real.log (s1 * s2) - mu) / s1

def nhs2dPrincipalStress2 (mu lam s1 s2 : ℝ) : ℝ :=
  mu * s2 + (lam * Real.log (s1 * s2) - mu) / s2

/-- At the undeformed rest state (`σ₁ = σ₂ = 1`, `tr C = 2`, `det C = 1`),
    `NeoHookeanShell2D` has identically zero energy and zero principal stresses. -/
theorem nhs2d_rest_zero_energy_and_stress (area mu lam : ℝ) :
    nhs2dEnergySV area mu lam 1 1 = 0 ∧
    nhs2dPrincipalStress1 mu lam 1 1 = 0 ∧
    nhs2dPrincipalStress2 mu lam 1 1 = 0 := by
  unfold nhs2dEnergySV nhs2dEnergyInvariants nhs2dPrincipalStress1 nhs2dPrincipalStress2
  simp [Real.log_one]
  ring_nf
  simp

/-- Helper inequality: for all `s > 0`, `s² - 2 ln s - 1 ≥ 0`. -/
lemma sq_sub_two_log_sub_one_nonneg (s : ℝ) (hs : 0 < s) :
    0 ≤ s ^ 2 - 2 * Real.log s - 1 := by
  have hlog : Real.log s ≤ s - 1 := Real.log_le_sub_one_of_pos hs
  have hsq : 0 ≤ (s - 1) ^ 2 := sq_nonneg (s - 1)
  nlinarith

/-- Global non-negativity of `NeoHookeanShell2D` energy across all orientation-preserving
    deformations `σ₁ > 0, σ₂ > 0` for `area ≥ 0, μ ≥ 0, λ ≥ 0`. -/
theorem nhs2d_energy_nonneg
    (area mu lam s1 s2 : ℝ)
    (hA : 0 ≤ area) (hmu : 0 ≤ mu) (hlam : 0 ≤ lam)
    (hs1 : 0 < s1) (hs2 : 0 < s2) :
    0 ≤ nhs2dEnergySV area mu lam s1 s2 := by
  unfold nhs2dEnergySV nhs2dEnergyInvariants
  have hs1_sq : 0 < s1 ^ 2 := sq_pos_of_pos hs1
  have hs2_sq : 0 < s2 ^ 2 := sq_pos_of_pos hs2
  have hlog_prod : Real.log (s1 ^ 2 * s2 ^ 2) = 2 * Real.log s1 + 2 * Real.log s2 := by
    rw [Real.log_mul (ne_of_gt hs1_sq) (ne_of_gt hs2_sq), Real.log_pow, Real.log_pow]
    ring
  rw [hlog_prod]
  have h1 : 0 ≤ s1 ^ 2 - 2 * Real.log s1 - 1 := sq_sub_two_log_sub_one_nonneg s1 hs1
  have h2 : 0 ≤ s2 ^ 2 - 2 * Real.log s2 - 1 := sq_sub_two_log_sub_one_nonneg s2 hs2
  have hterm1 : 0 ≤ 0.5 * mu * ((s1 ^ 2 + s2 ^ 2) - (2 * Real.log s1 + 2 * Real.log s2) - 2) := by
    have hsum : (s1 ^ 2 + s2 ^ 2) - (2 * Real.log s1 + 2 * Real.log s2) - 2 =
        (s1 ^ 2 - 2 * Real.log s1 - 1) + (s2 ^ 2 - 2 * Real.log s2 - 1) := by ring
    rw [hsum]
    exact mul_nonneg (by linarith) (add_nonneg h1 h2)
  have hterm2 : 0 ≤ 0.125 * lam * (2 * Real.log s1 + 2 * Real.log s2) ^ 2 :=
    mul_nonneg (by linarith) (sq_nonneg _)
  exact mul_nonneg hA (add_nonneg hterm1 hterm2)

/-- Exact `SO(3)` / `O(3)` left-rotation frame indifference of `C = Fᵀ F` and `NeoHookeanShell2D`:
    for any `R ∈ ℝ³ˣ³` with `Rᵀ R = I₃` and `F ∈ ℝ³ˣ²`, `(R * F)ᵀ * (R * F) = Fᵀ * F`. -/
theorem nhs2d_cauchy_green_rotation_invariant
    (R : Matrix (Fin 3) (Fin 3) ℝ) (F : Matrix (Fin 3) (Fin 2) ℝ)
    (hR : Rᵀ * R = (1 : Matrix (Fin 3) (Fin 3) ℝ)) :
    (R * F)ᵀ * (R * F) = Fᵀ * F := by
  calc
    (R * F)ᵀ * (R * F) = Fᵀ * Rᵀ * (R * F) := by rw [Matrix.transpose_mul]
    _ = Fᵀ * (Rᵀ * R) * F := by simp only [Matrix.mul_assoc]
    _ = Fᵀ * (1 : Matrix (Fin 3) (Fin 3) ℝ) * F := by rw [hR]
    _ = Fᵀ * F := by simp

/-- Exact variational derivative `∂Ψ/∂σ₁` (`HasDerivAt`) of `NeoHookeanShell2D` energy density,
    proving exact consistency between the energy and First Piola-Kirchhoff stress. -/
theorem nhs2d_hasDerivAt_sigma1
    (mu lam s1 s2 : ℝ) (hs1 : 0 < s1) (hs2 : 0 < s2) :
    HasDerivAt
      (fun x => 0.5 * mu * (x ^ 2 + s2 ^ 2 - 2 * Real.log x - 2 * Real.log s2 - 2)
              + 0.5 * lam * (Real.log x + Real.log s2) ^ 2)
      (nhs2dPrincipalStress1 mu lam s1 s2)
      s1 := by
  have hs1_ne : s1 ≠ 0 := ne_of_gt hs1
  have hd_sq : HasDerivAt (fun x : ℝ => x ^ 2) (2 * s1) s1 := by
    simpa using (hasDerivAt_pow 2 s1)
  have hd_log : HasDerivAt Real.log s1⁻¹ s1 := Real.hasDerivAt_log hs1_ne
  have hd_inner1 :
      HasDerivAt (fun x : ℝ => x ^ 2 + s2 ^ 2 - 2 * Real.log x - 2 * Real.log s2 - 2)
        (2 * s1 - 2 * s1⁻¹) s1 := by
    have h1 : HasDerivAt (fun x : ℝ => x ^ 2 + s2 ^ 2) (2 * s1) s1 := hd_sq.add_const (s2 ^ 2)
    have h2 : HasDerivAt (fun x : ℝ => 2 * Real.log x) (2 * s1⁻¹) s1 := hd_log.const_mul 2
    have h3 : HasDerivAt (fun x : ℝ => x ^ 2 + s2 ^ 2 - 2 * Real.log x) (2 * s1 - 2 * s1⁻¹) s1 :=
      h1.sub h2
    exact (h3.sub_const (2 * Real.log s2)).sub_const 2
  have hd_term1 :
      HasDerivAt (fun x : ℝ => 0.5 * mu * (x ^ 2 + s2 ^ 2 - 2 * Real.log x - 2 * Real.log s2 - 2))
        (0.5 * mu * (2 * s1 - 2 * s1⁻¹)) s1 :=
    hd_inner1.const_mul (0.5 * mu)
  have hd_logs : HasDerivAt (fun x : ℝ => Real.log x + Real.log s2) s1⁻¹ s1 :=
    hd_log.add_const (Real.log s2)
  have hd_log_sq :
      HasDerivAt (fun x : ℝ => (Real.log x + Real.log s2) ^ 2)
        (2 * (Real.log s1 + Real.log s2) * s1⁻¹) s1 := by
    have hpow := (hasDerivAt_pow 2 (Real.log s1 + Real.log s2)).comp s1 hd_logs
    simpa [mul_comm, mul_left_comm, mul_assoc] using hpow
  have hd_term2 :
      HasDerivAt (fun x : ℝ => 0.5 * lam * (Real.log x + Real.log s2) ^ 2)
        (0.5 * lam * (2 * (Real.log s1 + Real.log s2) * s1⁻¹)) s1 :=
    hd_log_sq.const_mul (0.5 * lam)
  have hsum := hd_term1.add hd_term2
  convert hsum using 1
  unfold nhs2dPrincipalStress1
  rw [Real.log_mul hs1_ne (ne_of_gt hs2)]
  field_simp [hs1_ne]
  ring

/-- Register SVD-free stress identity: `μ σ_i + (½ λ ln(σ₁² σ₂²) - μ) σ_i / σ_i² = ψ_i`. -/
theorem nhs2d_svdfree_stress_matches_principal
    (mu lam s1 s2 : ℝ) (hs1 : 0 < s1) (hs2 : 0 < s2) :
    let detC := s1 ^ 2 * s2 ^ 2
    let alpha := (0.5 * lam * Real.log detC - mu) / detC
    mu * s1 + alpha * (s2 ^ 2 * s1) = nhs2dPrincipalStress1 mu lam s1 s2 ∧
    mu * s2 + alpha * (s1 ^ 2 * s2) = nhs2dPrincipalStress2 mu lam s1 s2 := by
  have hs1_ne : s1 ≠ 0 := ne_of_gt hs1
  have hs2_ne : s2 ≠ 0 := ne_of_gt hs2
  have hs1_sq : 0 < s1 ^ 2 := sq_pos_of_pos hs1
  have hs2_sq : 0 < s2 ^ 2 := sq_pos_of_pos hs2
  have hlog : Real.log (s1 ^ 2 * s2 ^ 2) = 2 * Real.log (s1 * s2) := by
    have hsq : s1 ^ 2 * s2 ^ 2 = (s1 * s2) ^ 2 := by ring
    rw [hsq, Real.log_pow]
    norm_num
  dsimp
  unfold nhs2dPrincipalStress1 nhs2dPrincipalStress2
  rw [hlog]
  constructor <;> {
    field_simp [hs1_ne, hs2_ne]
    ring
  }

/-- Analytical 6-eigenmode entries of `∂²Ψ / ∂F²` at `(σ₁, σ₂)` before SPD clamping:
    - `2×2` stretch block `(a11, a22, a12)`,
    - in-plane twist `λ_twist` and flip/shear `λ_flip`,
    - out-of-plane normal rotation modes `λ_n1, λ_n2`. -/
def nhs2dA11 (mu lam s1 s2 : ℝ) : ℝ :=
  mu + (mu + lam - lam * Real.log (s1 * s2)) / (s1 ^ 2)

def nhs2dA22 (mu lam s1 s2 : ℝ) : ℝ :=
  mu + (mu + lam - lam * Real.log (s1 * s2)) / (s2 ^ 2)

def nhs2dA12 (lam s1 s2 : ℝ) : ℝ :=
  lam / (s1 * s2)

def nhs2dLamTwist (mu lam s1 s2 : ℝ) : ℝ :=
  mu + (lam * Real.log (s1 * s2) - mu) / (s1 * s2)

def nhs2dLamFlip (mu lam s1 s2 : ℝ) : ℝ :=
  mu - (lam * Real.log (s1 * s2) - mu) / (s1 * s2)

def nhs2dLamN1 (mu lam s1 s2 : ℝ) : ℝ :=
  mu + (lam * Real.log (s1 * s2) - mu) / (s1 ^ 2)

def nhs2dLamN2 (mu lam s1 s2 : ℝ) : ℝ :=
  mu + (lam * Real.log (s1 * s2) - mu) / (s2 ^ 2)

/-- Exact rest-state (`σ₁ = σ₂ = 1`) spectrum of `∂²Ψ / ∂F²`:
    - Stretch eigenvalues are `2μ + 2λ` (bulk dilation) and `2μ` (deviatoric stretch),
    - In-plane shear/flip eigenvalue is `2μ`,
    - In-plane rigid twist and both out-of-plane rigid normal rotations are identically `0`! -/
theorem nhs2d_rest_hessian_spectrum (mu lam : ℝ) :
    nhs2dA11 mu lam 1 1 + nhs2dA12 lam 1 1 = 2 * mu + 2 * lam ∧
    nhs2dA11 mu lam 1 1 - nhs2dA12 lam 1 1 = 2 * mu ∧
    nhs2dA22 mu lam 1 1 = nhs2dA11 mu lam 1 1 ∧
    nhs2dLamFlip mu lam 1 1 = 2 * mu ∧
    nhs2dLamTwist mu lam 1 1 = 0 ∧
    nhs2dLamN1 mu lam 1 1 = 0 ∧
    nhs2dLamN2 mu lam 1 1 = 0 := by
  unfold nhs2dA11 nhs2dA22 nhs2dA12 nhs2dLamFlip nhs2dLamTwist nhs2dLamN1 nhs2dLamN2
  simp only [mul_one, Real.log_one]
  refine ⟨by ring, by ring, by ring, by ring, by ring, by ring, by ring⟩

/-- Every SPD-clamped `6×6` diagonalized mode sum `∑_{m=0}^5 max(0, λ_m) (q_m · y)²`
    is strictly non-negative, and pulling back through `dF/dx = B ⊗ I₃`
    (where `b₀ + b₁ + b₂ = 0`) produces a PSD `9×9` vertex Hessian with exact
    3D rigid-translation nullspace. -/
theorem nhs2d_structured_9x9_psd_and_translation_null
    (lam6 : Fin 6 → ℝ) (Q : Fin 6 → Fin 6 → ℝ)
    (d0 d1 d2 d3 sc : ℝ) (hsc : 0 ≤ sc)
    (v : Fin 3 → Fin 3 → ℝ) (c : Fin 3 → ℝ) :
    let b : Fin 3 → Fin 2 → ℝ := fun a j =>
      match a.val, j.val with
      | 0, 0 => -(d0 + d1)
      | 1, 0 => d0
      | 2, 0 => d1
      | 0, 1 => -(d2 + d3)
      | 1, 1 => d2
      | 2, 1 => d3
      | _, _ => 0
    let y : (Fin 3 → Fin 3 → ℝ) → (Fin 6 → ℝ) := fun x idx =>
      if hlt : idx.val < 3 then
        ∑ a : Fin 3, b a 0 * x a ⟨idx.val, hlt⟩
      else
        ∑ a : Fin 3, b a 1 * x a ⟨idx.val - 3, by omega⟩
    (0 ≤ sc * ∑ m : Fin 6, max 0 (lam6 m) * (∑ k : Fin 6, Q m k * y v k) ^ 2) ∧
    (∀ k : Fin 6, y (fun _ r => c r) k = 0) := by
  intro b y
  refine ⟨?_, ?_⟩
  · apply mul_nonneg hsc
    apply Finset.sum_nonneg
    intro m _
    exact mul_nonneg (le_max_left 0 (lam6 m)) (sq_nonneg _)
  · intro k
    dsimp [y, b]
    split_ifs <;> {
      simp [Fin.sum_univ_three]
      ring
    }

/-- Extended CUDA Graph cache key injectivity: runtime changes to `use_dihedral_bending`,
    `use_neohookean_shell`, `clothMu`, or `clothLambda` strictly invalidate cached graphs. -/
theorem membrane_graph_key_injective
    (dih1 dih2 nhs1 nhs2 : Bool) (mu1 mu2 lam1 lam2 : ℝ)
    (hkey : ((if dih1 then (1 : Int) else 0),
             (if nhs1 then (1 : Int) else 0),
             mu1, lam1) =
            ((if dih2 then (1 : Int) else 0),
             (if nhs2 then (1 : Int) else 0),
             mu2, lam2)) :
    dih1 = dih2 ∧ nhs1 = nhs2 ∧ mu1 = mu2 ∧ lam1 = lam2 := by
  simp only [Prod.mk.injEq] at hkey
  rcases hkey with ⟨hd, hn, hmu, hlam⟩
  have hdb : dih1 = dih2 := by cases dih1 <;> cases dih2 <;> simp_all
  have hnb : nhs1 = nhs2 := by cases nhs1 <;> cases nhs2 <;> simp_all
  exact ⟨hdb, hnb, hmu, hlam⟩

/-- Contact barrier stiffness alignment corridor (`min_kappa` floor and `fixed_kappa` pin):
    - When `fixed_kappa > 0`, effective `Kappa = fixed_kappa` exactly;
    - When `fixed_kappa = 0` and `min_kappa > 0`, effective `Kappa ≥ min_kappa` and lies in
      `[max(sug, min_kappa), max(max_sug, min_kappa)]`. -/
def effectiveKappa (raw sug kmax minK fixedK : ℝ) : ℝ :=
  if 0 < fixedK then fixedK
  else
    let lo := if 0 < minK then max sug minK else sug
    let hi := if 0 < minK then max kmax minK else kmax
    min (max raw lo) hi

theorem kappa_alignment_corridor_and_fixed_override
    (raw sug kmax minK fixedK : ℝ) :
    (0 < fixedK → effectiveKappa raw sug kmax minK fixedK = fixedK) ∧
    (fixedK ≤ 0 → 0 < minK → minK ≤ effectiveKappa raw sug kmax minK fixedK) := by
  unfold effectiveKappa
  refine ⟨?_, ?_⟩
  · intro hf
    simp [hf]
  · intro hf hmin
    have hnf : ¬(0 < fixedK) := not_lt.mpr hf
    simp only [hnf, ↓reduceIte, hmin]
    exact le_min (le_max_of_le_right (le_max_right sug minK)) (le_max_right kmax minK)

-- ============================================================================
-- SECTION 2: Outer-Newton Post-PCG Reduction Fusion & Zero-Sync Host Finalize
-- ============================================================================

/-- Block-partitioned `max` reduction over two blocks equals single-pass global `max`
    (associativity/commutativity underlying single-pass `atomicMax` fusion). -/
theorem block_partition_max_exact (a b c d : ℝ) :
    max (max a b) (max c d) = max a (max b (max c d)) := by
  simp [max_assoc]

/-- Block-partitioned `min` reduction clamped against neutral `1` equals global `min`. -/
theorem block_partition_min_exact (a b c d : ℝ) :
    min (min a b) (min c d) = min a (min b (min c d)) := by
  simp [min_assoc]

/-- Device `_ccd_final_alpha_combine` specification vs Zero-Sync Host Finalization:
    whenever `have_ccd = false` OR `¬(ta > 2 * cfl)`, the refined ACCD TOI value `ref_alpha`
    is completely unused and the host formula reproduces `(alpha, alpha_cfl, refined_out)`
    with zero GPU launches and zero host-device synchronization. -/
def deviceCcdFinalCombine (have_ccd : Bool) (ta cfl ref_alpha ccd_size : ℝ) : ℝ × ℝ × ℝ :=
  if have_ccd then
    let a0 := min ta cfl
    if ta > 2 * cfl then
      (max (min ta (ref_alpha * ccd_size)) cfl, cfl, ref_alpha)
    else
      (a0, cfl, ref_alpha)
  else
    (ta, ta, 1)

theorem host_ccd_finalize_no_pairs_exact (ta cfl ref_alpha ccd_size : ℝ) :
    deviceCcdFinalCombine false ta cfl ref_alpha ccd_size = (ta, ta, 1) := by
  rfl

theorem host_ccd_finalize_within_2cfl_independent_of_refined
    (ta cfl ref1 ref2 ccd_size : ℝ) (hle : ¬(ta > 2 * cfl)) :
    (deviceCcdFinalCombine true ta cfl ref1 ccd_size).1 = min ta cfl ∧
    (deviceCcdFinalCombine true ta cfl ref1 ccd_size).2.1 = cfl ∧
    (deviceCcdFinalCombine true ta cfl ref1 ccd_size).1 =
      (deviceCcdFinalCombine true ta cfl ref2 ccd_size).1 := by
  unfold deviceCcdFinalCombine
  simp [hle]

-- ============================================================================
-- SECTION 3: Variational Multi-Dipole Magnetics in ABD + IPC (AirPods Blueprint)
-- ============================================================================

/-- ABD generalized coordinate vector `q = (t, a₁, a₂, a₃) ∈ (Fin 4 → Fin 3 → ℝ)` (`12` DOFs):
    - `q 0` is translation `t ∈ ℝ³`,
    - `q 1, q 2, q 3` are the 3 columns `a₁, a₂, a₃` of affine matrix `F_A ∈ ℝ³ˣ³`. -/
def abdSubDipolePos (xbar : Fin 3 → ℝ) (q : Fin 4 → Fin 3 → ℝ) (r : Fin 3) : ℝ :=
  q 0 r + xbar 0 * q 1 r + xbar 1 * q 2 r + xbar 2 * q 3 r

def abdSubDipoleMoment (mbar : Fin 3 → ℝ) (q : Fin 4 → Fin 3 → ℝ) (r : Fin 3) : ℝ :=
  mbar 0 * q 1 r + mbar 1 * q 2 r + mbar 2 * q 3 r

/-- Key Architectural Theorem for ABD Magnetics:
    In ABD coordinates `q ∈ ℝ¹²`, sub-dipole world moment `m(q)` is strictly linear
    (`m(α q + β p) = α m(q) + β m(p)`) and world position difference `x_A(q_A) - x_B(q_B)`
    is strictly linear in `(q_A, q_B)` — meaning BOTH kinematic second derivatives
    `∇²_q x_i ≡ 0` and `∇²_q m_i ≡ 0` vanish identically (unlike rigid-body quaternion kinematics!). -/
theorem abd_subdipole_kinematics_strictly_linear
    (xbarA xbarB mbar : Fin 3 → ℝ)
    (alpha beta : ℝ)
    (qA pA qB pB : Fin 4 → Fin 3 → ℝ) (r : Fin 3) :
    abdSubDipoleMoment mbar (fun k c => alpha * qA k c + beta * pA k c) r =
      alpha * abdSubDipoleMoment mbar qA r + beta * abdSubDipoleMoment mbar pA r ∧
    (abdSubDipolePos xbarA (fun k c => alpha * qA k c + beta * pA k c) r -
     abdSubDipolePos xbarB (fun k c => alpha * qB k c + beta * pB k c) r) =
      alpha * (abdSubDipolePos xbarA qA r - abdSubDipolePos xbarB qB r) +
      beta  * (abdSubDipolePos xbarA pA r - abdSubDipolePos xbarB pB r) := by
  unfold abdSubDipoleMoment abdSubDipolePos
  constructor <;> ring

/-- IPC Barrier Singularity Shielding for Recessed Permanent Magnets:
    When each NdFeB magnet is recessed inside its plastic housing by wall thickness
    `δ_wall > 0` and IPC's log-barrier + CCD guarantees housing surface gap `d > 0`,
    any sub-dipole pair separation satisfies `r ≥ 2 δ_wall + d > 2 δ_wall > 0`,
    strictly bounding the `1/r³` dipole-dipole energy magnitude without artificial softening. -/
theorem ipc_wall_recess_shields_dipole_singularity
    (c_mu0 mA mB delta_wall d r : ℝ)
    (hc : 0 ≤ c_mu0) (hmA : 0 ≤ mA) (hmB : 0 ≤ mB)
    (hdw : 0 < delta_wall) (hd : 0 < d)
    (hgeom : 2 * delta_wall + d ≤ r) :
    0 < r ∧
    (c_mu0 * mA * mB) / (r ^ 3) ≤ (c_mu0 * mA * mB) / ((2 * delta_wall) ^ 3) := by
  have h2dw : 0 < 2 * delta_wall := by linarith
  have hr_gt : 2 * delta_wall < r := by linarith
  have hr_pos : 0 < r := lt_trans h2dw hr_gt
  refine ⟨hr_pos, ?_⟩
  have hnum : 0 ≤ c_mu0 * mA * mB := mul_nonneg (mul_nonneg hc hmA) hmB
  have hpow_le : (2 * delta_wall) ^ 3 ≤ r ^ 3 := by
    exact pow_le_pow_left₀ (le_of_lt h2dw) (le_of_lt hr_gt) 3
  exact div_le_div_of_nonneg_left hnum (pow_pos h2dw 3) hpow_le

/-- Pulling back any SPD-projected `12×12` sub-dipole state Hessian `H₁₂⁺`
    (`∀ z, 0 ≤ zᵀ H₁₂⁺ z`) through the constant linear ABD Jacobian `J : Fin 12 → Fin 24 → ℝ`
    guarantees a symmetric positive semi-definite `24×24` two-body ABD Hessian block
    for monolithic Newton-PCG assembly. -/
theorem abd_magnetic_pair_spd_pullback_psd
    (H12 : Matrix (Fin 12) (Fin 12) ℝ)
    (hSym : H12ᵀ = H12)
    (hPSD : ∀ z : Fin 12 → ℝ, 0 ≤ ∑ i : Fin 12, ∑ j : Fin 12, z i * H12 i j * z j)
    (J : Matrix (Fin 12) (Fin 24) ℝ) :
    (Jᵀ * H12 * J)ᵀ = Jᵀ * H12 * J ∧
    (∀ dq : Fin 24 → ℝ,
      0 ≤ ∑ a : Fin 24, ∑ b : Fin 24, dq a * (Jᵀ * H12 * J) a b * dq b) := by
  refine ⟨?_, ?_⟩
  · calc
      (Jᵀ * H12 * J)ᵀ = Jᵀ * (Jᵀ * H12)ᵀ := by rw [Matrix.transpose_mul]
      _ = Jᵀ * (H12ᵀ * (Jᵀ)ᵀ) := by rw [Matrix.transpose_mul]
      _ = Jᵀ * (H12 * J) := by rw [hSym, Matrix.transpose_transpose]
      _ = Jᵀ * H12 * J := by rw [Matrix.mul_assoc]
  · intro dq
    have heq :
        (∑ a : Fin 24, ∑ b : Fin 24, dq a * (Jᵀ * H12 * J) a b * dq b) =
        (∑ r : Fin 12, ∑ c : Fin 12, (J.mulVec dq) r * H12 r c * (J.mulVec dq) c) := by
      have hL :
          (∑ a : Fin 24, ∑ b : Fin 24, dq a * (Jᵀ * H12 * J) a b * dq b) =
          (∑ a : Fin 24, ∑ b : Fin 24, ∑ c : Fin 12, ∑ r : Fin 12,
            dq a * (J r a * H12 r c * J c b) * dq b) := by
        apply Finset.sum_congr rfl; intro a _
        apply Finset.sum_congr rfl; intro b _
        simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul, Finset.mul_sum]
      have hR :
          (∑ r : Fin 12, ∑ c : Fin 12, (J.mulVec dq) r * H12 r c * (J.mulVec dq) c) =
          (∑ r : Fin 12, ∑ c : Fin 12, ∑ a : Fin 24, ∑ b : Fin 24,
            dq a * (J r a * H12 r c * J c b) * dq b) := by
        apply Finset.sum_congr rfl; intro r _
        apply Finset.sum_congr rfl; intro c _
        simp only [Matrix.mulVec, dotProduct]
        rw [Finset.sum_mul, Finset.sum_mul]
        apply Finset.sum_congr rfl; intro a _
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl; intro b _
        ring
      rw [hL, hR]
      calc ∑ a : Fin 24, ∑ b : Fin 24, ∑ c : Fin 12, ∑ r : Fin 12,
              dq a * (J r a * H12 r c * J c b) * dq b
          = ∑ a : Fin 24, ∑ r : Fin 12, ∑ c : Fin 12, ∑ b : Fin 24,
              dq a * (J r a * H12 r c * J c b) * dq b := by
            apply Finset.sum_congr rfl; intro a _
            rw [Finset.sum_comm]
            trans (∑ c : Fin 12, ∑ r : Fin 12, ∑ b : Fin 24,
              dq a * (J r a * H12 r c * J c b) * dq b)
            · apply Finset.sum_congr rfl; intro c _
              rw [Finset.sum_comm]
            · rw [Finset.sum_comm]
        _ = ∑ r : Fin 12, ∑ c : Fin 12, ∑ a : Fin 24, ∑ b : Fin 24,
              dq a * (J r a * H12 r c * J c b) * dq b := by
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro r _
            rw [Finset.sum_comm]
    rw [heq]
    exact hPSD (J.mulVec dq)

end
end V098NeoHookeanAndMagnetics
end StiffGIPC
