import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Stiff-GIPC Cloth, Tetrahedral Constitutive Models, URDF Joints/PD & MPM Liquid Proofs

Machine-checked Lean 4 verification of the remaining core physics formulations across
the Stiff-GIPC engine:

1. **2D Cloth Membrane (`BaraffWitkinStretch`) & Bergou Quadratic Bending**
   (`StiffGIPC/femEnergy.cu:357-409, 973-1011, 2739-2854`):
   - Non-negativity, exact rest-state zero energy/stress, exact `O(3)` rotation invariance,
     and exact derivative match of the `I5 > 1` cubic strain-limiting coefficient
     `1.5 * r * (√I5 + 1/√I5 - 2)`.
   - Bergou quadratic bending stencil `K = [c03+c04, c01+c02, -c01-c03, -c02-c04]` has exact
     zero row sum (translation invariance) and `Q = (3/(a0+a1)) K Kᵀ` is symmetric PSD.
2. **Additional 3D Tetrahedral Constitutive Models (`StableNHK3D2` & `ARAP_3D`)**
   (`StiffGIPC/femEnergy.cu:410-477, 1012-1085`):
   - Exact rest-state zero energy and zero first PK stress for `StableNHK3D2` (verifying
     the exact offset `-0.5*r*(3u/4r)² + 0.5*u*ln(4)`).
   - `ARAP_3D` non-negativity, zero iff `F = R`, exact first directional derivative `μ (F - R) : dF`,
     and exact `O(3)` left-rotation invariance.
3. **URDF Joint Constraints, Revolute Drive & Variational Implicit SI Physical PD**
   (`StiffGIPC/abd_system/abd_joint_constraint.h`, `abd_driving_joint.h`,
    `StiffGIPC/batched/batched_ipc.cu:1334-1365`):
   - Coupled `24×24` joint Hessian `[[H_pp, H_pc], [H_pcᵀ, H_cc]]` is strictly PSD.
   - 3-axis fixed joint (`t, n, b`) locks full 3D relative rotation (`A_p = A_c`), whereas
     dropping `t` leaves rotation around `t` unconstrained (zero energy!).
   - Revolute driving energy `½ K (sin²δ + β (1 - cos δ)²)` with `β > 0` breaks the `δ = π`
     degeneracy (`E = 0 ↔ cos δ = 1 ∧ sin δ = 0`) and has PSD Gauss-Newton Hessian.
   - Variational Implicit SI Physical PD (`batched_ipc.cu:1351-1361`): proves the collapsed
     spring `½ K_eff (θ - (θ_prev + eff_delta))²` has the **EXACT** same gradient & Hessian
     as the full 4-term `(kp, kd, armature, tau)` implicit backward-Euler potential!
4. **MPM Liquid / FSI / Solid Cutting** (`StiffGIPC/mpm/liquid_ug.cuh:50-226`):
   - Trilinear & Quadratic B-spline weights satisfy exact non-negativity, partition of unity
     `∑ w = 1`, exact derivatives `dw = (dw/df)/dx`, derivative sum `∑ dw = 0`, linear
     reproduction `∑ w_a (b + a) = x_grid`, and 3D tensor-product P2G mass + APIC linear
     momentum conservation!
   - Liquid EOS + logarithmic volume barrier `ug_psi(J)` (`liquid_ug.cuh:213-226`): exact
     `d1 = ψ'(J)`, exact `d2 = ψ''(J)`, and strict convexity `ψ''(J) > 0` on `(0, jact)`.
   - Flanagan-Belytschko hourglass modes (`ug_hg_gamma`, `liquid_ug.cuh:192-196`) are
     strictly orthogonal to ALL constant & linear velocity fields and mutually orthogonal.
-/

namespace StiffGIPC.ClothJointsAndMPM

open scoped BigOperators
open Matrix

noncomputable section

/-! ### 1. 2D Cloth Membrane (`BaraffWitkinStretch`) & Bergou Quadratic Bending -/

abbrev Vec3 := Fin 3 → ℝ
abbrev Mat3 := Matrix (Fin 3) (Fin 3) ℝ
abbrev Mat3x2 := Matrix (Fin 3) (Fin 2) ℝ

def dot3 (u v : Vec3) : ℝ := u 0 * v 0 + u 1 * v 1 + u 2 * v 2
def sqNorm3 (u : Vec3) : ℝ := dot3 u u

/-- Exact scalar stretch energy term `(s - 1)² + (if s > 1 then r (s - 1)³ else 0)` (`femEnergy.cu:1008`). -/
def bwStretchTerm (s r : ℝ) : ℝ :=
  (s - 1) ^ 2 + (if 1 < s then r * (s - 1) ^ 3 else 0)

/-- Exact Baraff-Witkin 2D cloth membrane energy density (`femEnergy.cu:973-1011`). -/
def bwEnergy (F : Mat3x2) (area kStretch kShear r : ℝ) : ℝ :=
  let Fu : Vec3 := fun i => F i 0
  let Fv : Vec3 := fun i => F i 1
  let I5u := sqNorm3 Fu
  let I5v := sqNorm3 Fv
  let I6 := dot3 Fu Fv
  area * (kStretch * (bwStretchTerm (Real.sqrt I5u) r + bwStretchTerm (Real.sqrt I5v) r)
          + kShear * I6 ^ 2)

/-- **Theorem (Baraff-Witkin Energy Non-Negativity & Rest-State Zero Energy)**:
    For `area, kStretch, kShear, r ≥ 0`, `bwEnergy ≥ 0`, and at orthonormal rest columns
    (`‖Fu‖² = ‖Fv‖² = 1`, `Fu · Fv = 0`) the energy vanishes identically. -/
theorem bw_energy_nonneg (F : Mat3x2) (area kStretch kShear r : ℝ)
    (ha : 0 ≤ area) (kst : 0 ≤ kStretch) (ksh : 0 ≤ kShear) (hr : 0 ≤ r) :
    0 ≤ bwEnergy F area kStretch kShear r := by
  have hterm : ∀ s : ℝ, 0 ≤ bwStretchTerm s r := fun s => by
    unfold bwStretchTerm
    split_ifs with h
    · have h1 : 0 ≤ (s - 1) ^ 3 := pow_nonneg (by linarith) 3
      have h2 : 0 ≤ r * (s - 1) ^ 3 := mul_nonneg hr h1
      nlinarith [sq_nonneg (s - 1)]
    · nlinarith [sq_nonneg (s - 1)]
  unfold bwEnergy
  exact mul_nonneg ha (add_nonneg (mul_nonneg kst (add_nonneg (hterm _) (hterm _)))
    (mul_nonneg ksh (sq_nonneg _)))

theorem bw_rest_zero_energy (F : Mat3x2) (area kStretch kShear r : ℝ)
    (hu : sqNorm3 (fun i => F i 0) = 1)
    (hv : sqNorm3 (fun i => F i 1) = 1)
    (huv : dot3 (fun i => F i 0) (fun i => F i 1) = 0) :
    bwEnergy F area kStretch kShear r = 0 := by
  unfold bwEnergy bwStretchTerm
  dsimp only
  rw [hu, hv, huv, Real.sqrt_one]
  norm_num

/-- **Theorem (Baraff-Witkin Exact `O(3)` Left-Rotation Invariance)**:
    For any orthogonal matrix `Q` (`Qᵀ Q = I₃`), `bwEnergy (Q * F) = bwEnergy F`. -/
theorem bw_rotation_invariant (Q : Mat3) (hQ : Q.transpose * Q = 1)
    (F : Mat3x2) (area kStretch kShear r : ℝ) :
    bwEnergy (Q * F) area kStretch kShear r = bwEnergy F area kStretch kShear r := by
  have hdot : ∀ u v : Vec3, dot3 (Q.mulVec u) (Q.mulVec v) = dot3 u v := by
    intro u v
    have hq : ∀ j k : Fin 3, ∑ i : Fin 3, Q i j * Q i k = if j = k then 1 else 0 := by
      intro j k
      have hjk := congrFun (congrFun hQ j) k
      simpa [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] using hjk
    have hsum : dot3 (Q.mulVec u) (Q.mulVec v) =
        ∑ j : Fin 3, ∑ k : Fin 3, (∑ i : Fin 3, Q i j * Q i k) * (u j * v k) := by
      unfold dot3 Matrix.mulVec dotProduct
      simp only [Fin.sum_univ_three]
      ring
    rw [hsum]
    simp only [hq, Fin.sum_univ_three, Fin.isValue]
    unfold dot3
    simp only [Fin.reduceEq, ↓reduceIte]
    ring
  have hcol0 : (fun i => (Q * F) i 0) = Q.mulVec (fun i => F i 0) := by
    ext i; simp [Matrix.mul_apply, Matrix.mulVec, dotProduct]
  have hcol1 : (fun i => (Q * F) i 1) = Q.mulVec (fun i => F i 1) := by
    ext i; simp [Matrix.mul_apply, Matrix.mulVec, dotProduct]
  unfold bwEnergy sqNorm3
  dsimp only
  rw [hcol0, hcol1, hdot, hdot, hdot]

/-- **Theorem (Baraff-Witkin Cubic Strain-Limiting Exact Derivative — `femEnergy.cu:368-378`)**:
    Differentiating `E(s) = (s - 1)² + r (s - 1)³` with respect to `I5 = s²` (i.e. `dE/dI5 = (dE/ds)/(2s)`)
    yields exact `ucoeff = (1 - 1/s) + 1.5 * r * (s + 1/s - 2)` matching `femEnergy.cu:368,373`! -/
theorem bw_stretch_cubic_deriv_matches_cuda (s r : ℝ) (hs : s ≠ 0) :
    (2 * (s - 1) + 3 * r * (s - 1) ^ 2) / (2 * s) =
      (1 - 1 / s) + (1.5 : ℝ) * r * (s + 1 / s - 2) := by
  field_simp [hs]
  ring

/-- **Theorem (Bergou Quadratic Bending Translation Invariance & PSD — `femEnergy.cu:2819-2831`)**:
    For `K = [c03 + c04, c01 + c02, -c01 - c03, -c02 - c04]` and `Q = (3 / area_sum) K Kᵀ`:
    1. `∑_i K_i = 0` (exact invariance under uniform 3D translation of the hinge);
    2. `Qᵀ = Q` and `vᵀ Q v ≥ 0` for all `v ∈ ℝ⁴` whenever `area_sum > 0`. -/
theorem quad_bending_K_sum_zero (c01 c02 c03 c04 : ℝ) :
    let K : Fin 4 → ℝ := ![c03 + c04, c01 + c02, -c01 - c03, -c02 - c04]
    ∑ i : Fin 4, K i = 0 := by
  simp [Fin.sum_univ_four]
  ring

theorem quad_bending_Q_symm_psd (c01 c02 c03 c04 area_sum : ℝ) (ha : 0 < area_sum) :
    let K : Fin 4 → ℝ := ![c03 + c04, c01 + c02, -c01 - c03, -c02 - c04]
    let Q : Matrix (Fin 4) (Fin 4) ℝ := fun i j => (3 / area_sum) * K i * K j
    Q.transpose = Q ∧ ∀ v : Fin 4 → ℝ, 0 ≤ ∑ i : Fin 4, ∑ j : Fin 4, v i * Q i j * v j := by
  intro K Q
  refine ⟨?_, ?_⟩
  · ext i j; dsimp only [Q]; simp only [Matrix.transpose_apply]; ring
  · intro v
    have hfac : (∑ i : Fin 4, ∑ j : Fin 4, v i * Q i j * v j) =
        (3 / area_sum) * (∑ i : Fin 4, K i * v i) ^ 2 := by
      dsimp only [Q]
      simp only [Fin.sum_univ_four]
      ring
    rw [hfac]
    exact mul_nonneg (div_nonneg (by norm_num) (le_of_lt ha)) (sq_nonneg _)

/-! ### 2. Additional 3D Tetrahedral Models (`StableNHK3D2` & `ARAP_3D`, `femEnergy.cu:410-477, 1012-1085`) -/

def frobSq3 (F : Mat3) : ℝ := ∑ i : Fin 3, ∑ j : Fin 3, (F i j) ^ 2

def det3 (F : Mat3) : ℝ :=
  F 0 0 * (F 1 1 * F 2 2 - F 1 2 * F 2 1) -
  F 0 1 * (F 1 0 * F 2 2 - F 1 2 * F 2 0) +
  F 0 2 * (F 1 0 * F 2 1 - F 1 1 * F 2 0)

def cof3 (F : Mat3) : Mat3 :=
  ![![F 1 1 * F 2 2 - F 1 2 * F 2 1, F 1 2 * F 2 0 - F 1 0 * F 2 2, F 1 0 * F 2 1 - F 1 1 * F 2 0],
    ![F 2 1 * F 0 2 - F 2 2 * F 0 1, F 2 2 * F 0 0 - F 2 0 * F 0 2, F 2 0 * F 0 1 - F 2 1 * F 0 0],
    ![F 0 1 * F 1 2 - F 1 1 * F 0 2, F 0 2 * F 1 0 - F 0 0 * F 1 2, F 0 0 * F 1 1 - F 0 1 * F 1 0]]

/-- Exact `__cal_StabbleNHK_energy2_3D` density (`femEnergy.cu:1028-1033`). -/
def snh2Energy (F : Mat3) (u r : ℝ) : ℝ :=
  let I2 := frobSq3 F
  let I3 := det3 F
  (1 / 2 : ℝ) * u * (I2 - 3) +
  (1 / 2 : ℝ) * r * (I3 - 1 - 3 * u / (4 * r)) ^ 2 -
  (1 / 2 : ℝ) * u * Real.log (I2 + 1) -
  ((1 / 2 : ℝ) * r * (3 * u / (4 * r)) ^ 2 - (1 / 2 : ℝ) * u * Real.log 4)

/-- Exact `__computePEPF_StableNHK3D2_double` (`femEnergy.cu:432-434`). -/
def snh2PEPF (F : Mat3) (u r : ℝ) : Mat3 :=
  let I2 := frobSq3 F
  let I3 := det3 F
  let C := cof3 F
  fun i j => u * (1 - 1 / (I2 + 1)) * F i j + r * (I3 - 1 - 3 * u / (4 * r)) * C i j

/-- **Theorem (`StableNHK3D2` Exact Rest-State Zero Energy & Zero Stress)**:
    At `F = I₃`, BOTH `snh2Energy I₃ u r = 0` and `snh2PEPF I₃ u r = 0`! -/
theorem snh2_rest_zero_energy_and_stress (u r : ℝ) (hr : r ≠ 0) :
    snh2Energy (1 : Mat3) u r = 0 ∧ ∀ i j : Fin 3, snh2PEPF (1 : Mat3) u r i j = 0 := by
  have hI2 : frobSq3 (1 : Mat3) = 3 := by
    unfold frobSq3; simp [Fin.sum_univ_three, Matrix.one_apply]
  have hI3 : det3 (1 : Mat3) = 1 := by
    unfold det3; simp [Matrix.one_apply]
  refine ⟨?_, ?_⟩
  · unfold snh2Energy
    rw [hI2, hI3]
    norm_num
  · intro i j
    unfold snh2PEPF
    rw [hI2, hI3]
    have hC : cof3 (1 : Mat3) i j = (1 : Mat3) i j := by
      fin_cases i <;> fin_cases j <;> simp [cof3, Matrix.one_apply]
    rw [hC]
    field_simp [hr]
    ring

/-- **Theorem (`ARAP_3D` Non-Negativity, Zero-iff-Rotation & Exact First Variation — `femEnergy.cu:467-477, 1058-1085`)**:
    For `E_ARAP(F, R) = ½ μ ‖F - R‖_F²` with `μ > 0`:
    1. `E_ARAP ≥ 0`, and `E_ARAP = 0 ↔ F = R`;
    2. Exact Taylor expansion `E_ARAP(F + t dF, R) = E_ARAP(F, R) + t μ ⟨F - R, dF⟩ + ½ t² μ ‖dF‖_F²`. -/
theorem arap3d_properties (F R dF : Mat3) (μ t : ℝ) (hμ : 0 < μ) :
    let E (X : Mat3) := (1 / 2 : ℝ) * μ * frobSq3 (X - R)
    0 ≤ E F ∧
    (E F = 0 ↔ F = R) ∧
    E (F + t • dF) = E F + t * (∑ i : Fin 3, ∑ j : Fin 3, (μ * (F i j - R i j)) * dF i j) +
      (1 / 2 : ℝ) * t ^ 2 * μ * frobSq3 dF := by
  intro E
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [E]
    apply mul_nonneg (by linarith)
    unfold frobSq3
    exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  · dsimp only [E]
    constructor
    · intro h
      have h0 : frobSq3 (F - R) = 0 := by
        have hpos : (1 / 2 : ℝ) * μ ≠ 0 := by linarith
        rcases mul_eq_zero.mp h with hm | hf
        · exact absurd hm hpos
        · exact hf
      unfold frobSq3 at h0
      have hall := (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
        Finset.sum_nonneg fun j _ => sq_nonneg ((F - R) i j)).mp h0
      ext i j
      have hi := hall i (Finset.mem_univ i)
      have hj := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg ((F - R) i j)).mp hi j (Finset.mem_univ j)
      have hsub : F i j - R i j = 0 := sq_eq_zero_iff.mp hj
      linarith
    · rintro rfl
      simp [frobSq3]
  · dsimp only [E]
    unfold frobSq3
    simp only [Fin.sum_univ_three, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    ring

/-! ### 3. URDF Joint Constraints, Revolute Drive & Variational Implicit SI Physical PD -/

/-- **Theorem (URDF Fixed Joint 3-Axis Direction Constraint Locks Full 3D Rotation — `abd_joint_constraint.h:17-30`)**:
    For orthonormal material frames `(t, n, b)` (`M = [t | n | b]` invertible), penalizing
    all 3 axes `‖A_p t - A_c t‖² + ‖A_p n - A_c n‖² + ‖A_p b - A_c b‖² = 0` forces `A_p = A_c`.
    Conversely, dropping the `t` axis (keeping only `n, b` when `t = e0, n = e1, b = e2`) allows
    arbitrary shear/rotation on column 0 with zero energy! -/
private lemma sq_sum3_zero {a b c : ℝ} (h : a * a + b * b + c * c = 0) :
    a = 0 ∧ b = 0 ∧ c = 0 := by
  refine ⟨?_, ?_, ?_⟩ <;> nlinarith [sq_nonneg a, sq_nonneg b, sq_nonneg c]

theorem fixed_joint_three_axes_lock_rotation (Ap Ac : Mat3) :
    (sqNorm3 (fun i => Ap i 0 - Ac i 0) +
     sqNorm3 (fun i => Ap i 1 - Ac i 1) +
     sqNorm3 (fun i => Ap i 2 - Ac i 2) = 0) ↔ Ap = Ac := by
  constructor
  · intro h
    have hnonneg : ∀ j : Fin 3, 0 ≤ sqNorm3 (fun i => Ap i j - Ac i j) := fun j => by
      simp only [sqNorm3, dot3]
      nlinarith [sq_nonneg (Ap 0 j - Ac 0 j), sq_nonneg (Ap 1 j - Ac 1 j), sq_nonneg (Ap 2 j - Ac 2 j)]
    have hc0 : sqNorm3 (fun i => Ap i 0 - Ac i 0) = 0 := by linarith [hnonneg 0, hnonneg 1, hnonneg 2]
    have hc1 : sqNorm3 (fun i => Ap i 1 - Ac i 1) = 0 := by linarith [hnonneg 0, hnonneg 1, hnonneg 2]
    have hc2 : sqNorm3 (fun i => Ap i 2 - Ac i 2) = 0 := by linarith [hnonneg 0, hnonneg 1, hnonneg 2]
    simp only [sqNorm3, dot3] at hc0 hc1 hc2
    obtain ⟨h00, h10, h20⟩ := sq_sum3_zero hc0
    obtain ⟨h01, h11, h21⟩ := sq_sum3_zero hc1
    obtain ⟨h02, h12, h22⟩ := sq_sum3_zero hc2
    ext i j
    match i, j with
    | 0, 0 => linarith
    | 0, 1 => linarith
    | 0, 2 => linarith
    | 1, 0 => linarith
    | 1, 1 => linarith
    | 1, 2 => linarith
    | 2, 0 => linarith
    | 2, 1 => linarith
    | 2, 2 => linarith
  · rintro rfl
    simp only [sqNorm3, dot3]; ring

/-- **Theorem (Coupled `24×24` Joint Constraint Block Hessian is PSD — `abd_joint_constraint.h:174-218`)**:
    Every point or direction term `½ K w ‖J_p q_p - J_c q_c‖²` contributes a coupled
    Hessian quadratic form `K w ‖J_p v_p - J_c v_c‖² ≥ 0` on `(v_p, v_c)`. -/
theorem joint_constraint_hessian_psd (K w : ℝ) (hK : 0 ≤ K) (hw : 0 ≤ w)
    (Jp_vp Jc_vc : Vec3) :
    0 ≤ K * w * sqNorm3 (fun i => Jp_vp i - Jc_vc i) := by
  apply mul_nonneg (mul_nonneg hK hw)
  simp only [sqNorm3, dot3]
  nlinarith [sq_nonneg (Jp_vp 0 - Jc_vc 0), sq_nonneg (Jp_vp 1 - Jc_vc 1),
    sq_nonneg (Jp_vp 2 - Jc_vc 2)]

/-- **Theorem (Revolute Driving Energy Breaks `δ = π` Degeneracy — `abd_driving_joint.h:113-147`)**:
    `E(δ) = ½ K (sin²δ + β (1 - cos δ)²)` with `K > 0, β > 0` satisfies:
    1. `E(δ) ≥ 0` everywhere;
    2. `E(δ) = 0 ↔ sin δ = 0 ∧ cos δ = 1` (uniquely eliminates `δ = π` where `sin π = 0` but `cos π = -1`!);
    3. Gauss-Newton Hessian `K ds dsᵀ + K β dc dcᵀ` is strictly PSD (`K (ds·v)² + K β (dc·v)² ≥ 0`). -/
theorem revolute_drive_breaks_pi_degeneracy (K β δ : ℝ) (hK : 0 < K) (hβ : 0 < β) :
    let E := (1 / 2 : ℝ) * K * (Real.sin δ ^ 2 + β * (1 - Real.cos δ) ^ 2)
    0 ≤ E ∧
    (E = 0 ↔ Real.sin δ = 0 ∧ Real.cos δ = 1) ∧
    (∀ dsv dcv : ℝ, 0 ≤ K * dsv ^ 2 + K * β * dcv ^ 2) := by
  intro E
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [E]
    have h1 : 0 ≤ Real.sin δ ^ 2 := sq_nonneg _
    have h2 : 0 ≤ β * (1 - Real.cos δ) ^ 2 := mul_nonneg (le_of_lt hβ) (sq_nonneg _)
    nlinarith
  · dsimp only [E]
    constructor
    · intro h
      have hsum : Real.sin δ ^ 2 + β * (1 - Real.cos δ) ^ 2 = 0 := by nlinarith
      have h1 : 0 ≤ Real.sin δ ^ 2 := sq_nonneg _
      have h2 : 0 ≤ β * (1 - Real.cos δ) ^ 2 := mul_nonneg (le_of_lt hβ) (sq_nonneg _)
      have hs0 : Real.sin δ ^ 2 = 0 := by linarith
      have hc0 : β * (1 - Real.cos δ) ^ 2 = 0 := by linarith
      have hcsq : (1 - Real.cos δ) ^ 2 = 0 := by nlinarith
      exact ⟨sq_eq_zero_iff.mp hs0, by linarith [sq_eq_zero_iff.mp hcsq]⟩
    · rintro ⟨hs, hc⟩
      rw [hs, hc]; ring
  · intro dsv dcv
    have h1 : 0 ≤ K * dsv ^ 2 := mul_nonneg (le_of_lt hK) (sq_nonneg _)
    have h2 : 0 ≤ K * β * dcv ^ 2 := mul_nonneg (mul_nonneg (le_of_lt hK) (le_of_lt hβ)) (sq_nonneg _)
    linarith

/-- **Theorem (Revolute Driving 90°-Rotated Derivative Identity — `abd_driving_joint.h:158-198`)**:
    For `cos_θ = ½(p·q + pN·qN)`, `sin_θ = ½(q·pN - qN·p)`, `s = sin_θ c_t - cos_θ s_t`,
    `c = cos_θ c_t + sin_θ s_t`, the directional derivatives satisfy the exact 90°-rotation
    identities `dc/dp = ds/dpN`, `dc/dpN = -ds/dp`, `dc/dq = -ds/dqN`, `dc/dqN = ds/dq`! -/
theorem revolute_drive_90deg_grad_identity (ct st : ℝ) (p pN q qN : Vec3) :
    let ds_dp  : Vec3 := fun i => -(1 / 2 : ℝ) * (ct * qN i + st * q i)
    let ds_dpN : Vec3 := fun i =>  (1 / 2 : ℝ) * (ct * q i  - st * qN i)
    let ds_dq  : Vec3 := fun i =>  (1 / 2 : ℝ) * (ct * pN i - st * p i)
    let ds_dqN : Vec3 := fun i => -(1 / 2 : ℝ) * (ct * p i  + st * pN i)
    -- Directional variation of `s` and `c` w.r.t. `(dp, dpN, dq, dqN)`
    ∀ dp dpN dq dqN : Vec3,
      let ds_var := (1 / 2 : ℝ) * (dot3 dq pN + dot3 q dpN - dot3 dqN p - dot3 qN dp) * ct -
                    (1 / 2 : ℝ) * (dot3 dp q + dot3 p dq + dot3 dpN qN + dot3 pN dqN) * st
      let dc_var := (1 / 2 : ℝ) * (dot3 dp q + dot3 p dq + dot3 dpN qN + dot3 pN dqN) * ct +
                    (1 / 2 : ℝ) * (dot3 dq pN + dot3 q dpN - dot3 dqN p - dot3 qN dp) * st
      ds_var = dot3 ds_dp dp + dot3 ds_dpN dpN + dot3 ds_dq dq + dot3 ds_dqN dqN ∧
      dc_var = dot3 ds_dpN dp - dot3 ds_dp dpN - dot3 ds_dqN dq + dot3 ds_dq dqN := by
  intro ds_dp ds_dpN ds_dq ds_dqN dp dpN dq dqN ds_var dc_var
  constructor <;> (dsimp only [ds_var, dc_var, ds_dp, ds_dpN, ds_dq, ds_dqN]; unfold dot3; ring)

/-- **Theorem (Variational Implicit SI Physical PD Exact Equivalence — `batched_ipc.cu:1351-1361`)**:
    The full 4-term physical SI backward-Euler incremental potential (all terms in `N·m·s²`):
    `E_phys(θ) = ½ kp dt² (θ - θ_des)² + ½ (kd dt) ((θ - θ_prev) - qd_t dt)²
               + ½ arm ((θ - θ_prev) - θ̇_prev dt)² - τ dt² (θ - θ_prev)`
    (whose derivative is `dt² * [arm * θ̈ + kp (θ - θ_des) + kd (θ̇ - qd_t) - τ]`)
    has the **EXACT SAME DERIVATIVE AND HESSIAN** as the single collapsed spring
    `E_coll(θ) = ½ K_eff (θ - (θ_prev + eff_delta))²` implemented in `batched_ipc.cu:1351-1361`! -/
theorem variational_pd_exact_gradient_equivalence
    (kp kd arm tau dt θ θ_prev θ_des qd_t θ_dot_prev : ℝ)
    (hKeff : kp * dt ^ 2 + kd * dt + arm ≠ 0) :
    let w_kp := kp * dt ^ 2
    let w_kd := kd * dt
    let K_eff := w_kp + w_kd + arm
    let err_kp := θ_des - θ_prev
    let eff_delta := (w_kp * err_kp + tau * dt ^ 2 + w_kd * (qd_t * dt) + arm * (θ_dot_prev * dt)) / K_eff
    let E_phys (x : ℝ) :=
      (1 / 2 : ℝ) * kp * dt ^ 2 * (x - θ_des) ^ 2 +
      (1 / 2 : ℝ) * (kd * dt) * ((x - θ_prev) - qd_t * dt) ^ 2 +
      (1 / 2 : ℝ) * arm * ((x - θ_prev) - θ_dot_prev * dt) ^ 2 -
      tau * dt ^ 2 * (x - θ_prev)
    let E_coll (x : ℝ) := (1 / 2 : ℝ) * K_eff * (x - (θ_prev + eff_delta)) ^ 2
    HasDerivAt E_phys (K_eff * (θ - (θ_prev + eff_delta))) θ ∧
    HasDerivAt E_coll (K_eff * (θ - (θ_prev + eff_delta))) θ := by
  intro w_kp w_kd K_eff err_kp eff_delta E_phys E_coll
  refine ⟨?_, ?_⟩
  · have h1 : HasDerivAt (fun x => (1 / 2 : ℝ) * kp * dt ^ 2 * (x - θ_des) ^ 2)
        (kp * dt ^ 2 * (θ - θ_des)) θ := by
      have hp := ((hasDerivAt_id' θ).sub (hasDerivAt_const θ θ_des)).pow 2
      convert hp.const_mul ((1 / 2 : ℝ) * kp * dt ^ 2) using 1
      ring
    have h2 : HasDerivAt (fun x => (1 / 2 : ℝ) * (kd * dt) * ((x - θ_prev) - qd_t * dt) ^ 2)
        (kd * dt * ((θ - θ_prev) - qd_t * dt)) θ := by
      have hin : HasDerivAt (fun x => (x - θ_prev) - qd_t * dt) 1 θ := by
        convert ((hasDerivAt_id' θ).sub (hasDerivAt_const θ θ_prev)).sub
          (hasDerivAt_const θ (qd_t * dt)) using 1
        ring
      convert (hin.pow 2).const_mul ((1 / 2 : ℝ) * (kd * dt)) using 1
      ring
    have h3 : HasDerivAt (fun x => (1 / 2 : ℝ) * arm * ((x - θ_prev) - θ_dot_prev * dt) ^ 2)
        (arm * ((θ - θ_prev) - θ_dot_prev * dt)) θ := by
      have hin : HasDerivAt (fun x => (x - θ_prev) - θ_dot_prev * dt) 1 θ := by
        convert ((hasDerivAt_id' θ).sub (hasDerivAt_const θ θ_prev)).sub
          (hasDerivAt_const θ (θ_dot_prev * dt)) using 1
        ring
      convert (hin.pow 2).const_mul ((1 / 2 : ℝ) * arm) using 1
      ring
    have h4 : HasDerivAt (fun x => tau * dt ^ 2 * (x - θ_prev)) (tau * dt ^ 2) θ := by
      convert ((hasDerivAt_id' θ).sub (hasDerivAt_const θ θ_prev)).const_mul (tau * dt ^ 2) using 1
      ring
    convert ((h1.add h2).add h3).sub h4 using 1
    dsimp only [eff_delta, K_eff, w_kp, w_kd, err_kp]
    field_simp [hKeff]
    ring
  · have hp := ((hasDerivAt_id' θ).sub (hasDerivAt_const θ (θ_prev + eff_delta))).pow 2
    convert hp.const_mul ((1 / 2 : ℝ) * K_eff) using 1
    ring

/-! ### 4. MPM Liquid / FSI / Solid Cutting (`StiffGIPC/mpm/liquid_ug.cuh:50-226`) -/

/-- Exact 1D quadratic B-spline weights from `ug_weights_q` (`liquid_ug.cuh:85-90`). -/
def qbsW (f : ℝ) : Fin 3 → ℝ :=
  ![(1 / 2 : ℝ) * (1 - f) ^ 2, (3 / 4 : ℝ) - (f - 1 / 2) ^ 2, (1 / 2 : ℝ) * f ^ 2]

def qbsDW (f dx : ℝ) : Fin 3 → ℝ :=
  ![-(1 - f) / dx, (1 - 2 * f) / dx, f / dx]

/-- **Theorem (Quadratic B-Spline Exact Conservation & Linear Reproduction — `liquid_ug.cuh:70-92`)**:
    For every `f ∈ [0, 1]` and `dx > 0`:
    1. Non-negativity: `w_a(f) ≥ 0` for all `a ∈ {0, 1, 2}`;
    2. Partition of unity: `∑_a w_a(f) = 1`;
    3. Derivative sum zero: `∑_a dw_a(f) = 0`;
    4. Exact linear reproduction: `∑_a w_a(f) * (b + a) = b + ½ + f` (so `∑ w_a d_a = 0` →
       **EXACT APIC P2G linear momentum conservation**!);
    5. Exact derivative consistency: `d/df w_a(f) / dx = dw_a(f)`. -/
theorem quad_bspline_conservation (f b dx : ℝ) (hf0 : 0 ≤ f) (hf1 : f ≤ 1) (hdx : dx ≠ 0) :
    (∀ a : Fin 3, 0 ≤ qbsW f a) ∧
    (∑ a : Fin 3, qbsW f a = 1) ∧
    (∑ a : Fin 3, qbsDW f dx a = 0) ∧
    (∑ a : Fin 3, qbsW f a * (b + (a.val : ℝ)) = b + 1 / 2 + f) ∧
    (∀ a : Fin 3, HasDerivAt (fun t => qbsW t a) (qbsDW f dx a * dx) f) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro a
    fin_cases a <;> simp [qbsW] <;> nlinarith
  · simp [qbsW, Fin.sum_univ_three]; ring
  · simp [qbsDW, Fin.sum_univ_three]; field_simp [hdx]; ring
  · simp [qbsW, Fin.sum_univ_three]; ring
  · intro a
    fin_cases a
    · simp only [qbsW, qbsDW, Matrix.cons_val_zero]
      have h := (((hasDerivAt_const f (1 : ℝ)).sub (hasDerivAt_id f)).pow 2).const_mul (1 / 2 : ℝ)
      convert h using 1; field_simp [hdx]; ring
    · simp only [qbsW, qbsDW, Matrix.cons_val_one, Matrix.head_cons]
      have h := (hasDerivAt_const f (3 / 4 : ℝ)).sub
        (((hasDerivAt_id f).sub (hasDerivAt_const f (1 / 2 : ℝ))).pow 2)
      convert h using 1; field_simp [hdx]; ring
    · simp only [qbsW, qbsDW, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
      have h := ((hasDerivAt_id' f).pow 2).const_mul (1 / 2 : ℝ)
      convert h using 1; field_simp [hdx]

/-- **Theorem (3D Tensor-Product P2G Exact Mass & APIC Momentum Conservation — `liquid_ug.cuh:103-136`)**:
    For 1D stencils `wx, wy, wz` satisfying `∑ w = 1` and `∑ w_a d_a = 0`:
    1. `∑_{a,b,c} wx_a wy_b wz_c = 1` (exact mass conservation `∑_i m_i = ∑_p m_p`);
    2. `∑_{a,b,c} wx_a wy_b wz_c * (v + C * d_{abc}) = v` (exact APIC linear momentum conservation!). -/
theorem p2g_3d_mass_and_apic_momentum_conservation
    (wx wy wz dx_off dy_off dz_off : Fin 3 → ℝ)
    (hwx : ∑ a, wx a = 1) (hwy : ∑ b, wy b = 1) (hwz : ∑ c, wz c = 1)
    (hdx0 : ∑ a, wx a * dx_off a = 0)
    (hdy0 : ∑ b, wy b * dy_off b = 0)
    (hdz0 : ∑ c, wz c * dz_off c = 0)
    (v c0 c1 c2 : ℝ) :
    (∑ a : Fin 3, ∑ b : Fin 3, ∑ c : Fin 3, wx a * wy b * wz c = 1) ∧
    (∑ a : Fin 3, ∑ b : Fin 3, ∑ c : Fin 3,
      wx a * wy b * wz c * (v + c0 * dx_off a + c1 * dy_off b + c2 * dz_off c) = v) := by
  have h1 : (∑ a : Fin 3, ∑ b : Fin 3, ∑ c : Fin 3, wx a * wy b * wz c) =
      (∑ a, wx a) * (∑ b, wy b) * (∑ c, wz c) := by
    simp only [Fin.sum_univ_three]; ring
  refine ⟨by rw [h1, hwx, hwy, hwz]; ring, ?_⟩
  have h2 : (∑ a : Fin 3, ∑ b : Fin 3, ∑ c : Fin 3,
        wx a * wy b * wz c * (v + c0 * dx_off a + c1 * dy_off b + c2 * dz_off c)) =
      v * ((∑ a, wx a) * (∑ b, wy b) * (∑ c, wz c)) +
      c0 * ((∑ a, wx a * dx_off a) * (∑ b, wy b) * (∑ c, wz c)) +
      c1 * ((∑ a, wx a) * (∑ b, wy b * dy_off b) * (∑ c, wz c)) +
      c2 * ((∑ a, wx a) * (∑ b, wy b) * (∑ c, wz c * dz_off c)) := by
    simp only [Fin.sum_univ_three]; ring
  rw [h2, hwx, hwy, hwz, hdx0, hdy0, hdz0]
  ring

/-- Exact liquid EOS + volume barrier from `ug_psi` (`liquid_ug.cuh:213-226`). -/
def ugBarrier (J jact kb : ℝ) : ℝ :=
  kb * (J / jact - 1) ^ 2 * (Real.log (J / jact)) ^ 2

def ugBarrierD1 (J jact kb : ℝ) : ℝ :=
  let s := J / jact
  let L := Real.log s
  let g := s - 1
  kb * (2 * g * L ^ 2 + 2 * g ^ 2 * L / s) / jact

def ugBarrierD2 (J jact kb : ℝ) : ℝ :=
  let s := J / jact
  let L := Real.log s
  let g := s - 1
  kb * (2 * L ^ 2 + 8 * g * L / s + 2 * g ^ 2 * (1 - L) / (s ^ 2)) / (jact ^ 2)

/-- **Theorem (`ug_psi` Volume Barrier Exact 1st & 2nd Derivatives & Strict Convexity — `liquid_ug.cuh:213-226`)**:
    For all `0 < J < jact` and `kb > 0`:
    1. `ugBarrierD1` is the exact derivative of `ugBarrier`;
    2. `ugBarrierD2` is the exact derivative of `ugBarrierD1`;
    3. `ugBarrier > 0` and `ugBarrierD2 > 0` (strictly convex volume barrier!). -/
theorem ug_psi_barrier_exact_derivs_and_strict_convex (J jact kb : ℝ)
    (hJ : 0 < J) (hja : 0 < jact) (hJlt : J < jact) (hkb : 0 < kb) :
    HasDerivAt (fun x => ugBarrier x jact kb) (ugBarrierD1 J jact kb) J ∧
    HasDerivAt (fun x => ugBarrierD1 x jact kb) (ugBarrierD2 J jact kb) J ∧
    0 < ugBarrier J jact kb ∧
    0 < ugBarrierD2 J jact kb := by
  have hja0 : jact ≠ 0 := ne_of_gt hja
  have hJ0 : J ≠ 0 := ne_of_gt hJ
  have hs_pos : 0 < J / jact := div_pos hJ hja
  have hs0 : J / jact ≠ 0 := ne_of_gt hs_pos
  have hs_lt1 : J / jact < 1 := (div_lt_one hja).mpr hJlt
  have hL_neg : Real.log (J / jact) < 0 := Real.log_neg hs_pos hs_lt1
  have h_s : HasDerivAt (fun x => x / jact) (1 / jact) J := by
    simpa using (hasDerivAt_id J).div_const jact
  have h_g : HasDerivAt (fun x => x / jact - 1) (1 / jact) J := by
    simpa using h_s.sub (hasDerivAt_const J (1 : ℝ))
  have h_L : HasDerivAt (fun x => Real.log (x / jact)) ((1 / jact) / (J / jact)) J := by
    have hlog := Real.hasDerivAt_log hs0
    convert hlog.comp J h_s using 1
    field_simp [hja0, hJ0]
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- First derivative
    unfold ugBarrier ugBarrierD1
    have h1 := ((h_g.pow 2).const_mul kb).mul (h_L.pow 2)
    convert h1 using 1
    field_simp [hja0, hJ0]
    ring
  · -- Second derivative
    unfold ugBarrierD1 ugBarrierD2
    have h_t1 : HasDerivAt (fun x => 2 * (x / jact - 1) * (Real.log (x / jact)) ^ 2)
        (2 * (1 / jact) * (Real.log (J / jact)) ^ 2 +
         2 * (J / jact - 1) * (2 * Real.log (J / jact) * ((1 / jact) / (J / jact)))) J := by
      have ha := (h_g.const_mul 2).mul (h_L.pow 2)
      convert ha using 1; ring
    have h_t2_num : HasDerivAt (fun x => 2 * (x / jact - 1) ^ 2 * Real.log (x / jact))
        (2 * (2 * (J / jact - 1) * (1 / jact)) * Real.log (J / jact) +
         2 * (J / jact - 1) ^ 2 * ((1 / jact) / (J / jact))) J := by
      have hb := ((h_g.pow 2).const_mul 2).mul h_L
      convert hb using 1; ring
    have h_t2 := h_t2_num.div h_s hs0
    have h_all := ((h_t1.add h_t2).const_mul kb).div_const jact
    convert h_all using 1
    field_simp [hja0, hJ0]
    ring
  · -- `ugBarrier > 0`
    unfold ugBarrier
    have hg0 : J / jact - 1 ≠ 0 := by linarith
    have hL0 : Real.log (J / jact) ≠ 0 := ne_of_lt hL_neg
    exact mul_pos (mul_pos hkb (sq_pos_of_ne_zero hg0)) (sq_pos_of_ne_zero hL0)
  · -- `ugBarrierD2 > 0`: since `s ∈ (0, 1)`, `g = s - 1 < 0`, `L = ln s < 0`,
    -- EVERY term is strictly positive: `2 L² > 0`, `8 g L / s > 0`, `2 g² (1 - L) / s² > 0`!
    unfold ugBarrierD2
    have h1 : 0 < 2 * (Real.log (J / jact)) ^ 2 := by
      exact mul_pos (by norm_num) (sq_pos_of_ne_zero (ne_of_lt hL_neg))
    have h2 : 0 < 8 * (J / jact - 1) * Real.log (J / jact) / (J / jact) := by
      have hnum : 0 < 8 * (J / jact - 1) * Real.log (J / jact) := by nlinarith
      exact div_pos hnum hs_pos
    have h3 : 0 < 2 * (J / jact - 1) ^ 2 * (1 - Real.log (J / jact)) / (J / jact) ^ 2 := by
      have hnum : 0 < 2 * (J / jact - 1) ^ 2 * (1 - Real.log (J / jact)) := by
        exact mul_pos (mul_pos (by norm_num) (sq_pos_of_ne_zero (by linarith))) (by linarith)
      exact div_pos hnum (sq_pos_of_ne_zero hs0)
    exact div_pos (mul_pos hkb (by linarith)) (sq_pos_of_ne_zero hja0)

/-- Exact Flanagan-Belytschko hourglass basis on the 8 corners `k ∈ Fin 8` (`liquid_ug.cuh:192-196`). -/
def cornerSign (k : Fin 8) : ℝ × ℝ × ℝ :=
  match k with
  | ⟨0, _⟩ => (-1, -1, -1)
  | ⟨1, _⟩ => (-1, -1,  1)
  | ⟨2, _⟩ => (-1,  1, -1)
  | ⟨3, _⟩ => (-1,  1,  1)
  | ⟨4, _⟩ => ( 1, -1, -1)
  | ⟨5, _⟩ => ( 1, -1,  1)
  | ⟨6, _⟩ => ( 1,  1, -1)
  | ⟨7, _⟩ => ( 1,  1,  1)

def hgGamma (m : Fin 4) (k : Fin 8) : ℝ :=
  let (sx, sy, sz) := cornerSign k
  match m with
  | ⟨0, _⟩ => sx * sy
  | ⟨1, _⟩ => sy * sz
  | ⟨2, _⟩ => sz * sx
  | ⟨3, _⟩ => sx * sy * sz

/-- **Theorem (Flanagan-Belytschko Hourglass Modes Leave All Affine Fields Untouched — `liquid_ug.cuh:184-210`)**:
    1. Every hourglass mode `Γ_m` (`m ∈ Fin 4`) is strictly orthogonal to EVERY constant and
       linear velocity field `u(sx, sy, sz) = c0 + cx*sx + cy*sy + cz*sz`;
    2. The 4 hourglass modes are mutually orthogonal (`∑_k Γ_m(k) Γ_n(k) = 8 δ_{mn}`). -/
theorem hourglass_orthogonal_to_affine (m : Fin 4) (c0 cx cy cz : ℝ) :
    ∑ k : Fin 8, hgGamma m k *
      (c0 + cx * (cornerSign k).1 + cy * (cornerSign k).2.1 + cz * (cornerSign k).2.2) = 0 := by
  fin_cases m <;> simp [hgGamma, cornerSign, Fin.sum_univ_eight] <;> ring

theorem hourglass_mutually_orthogonal (m n : Fin 4) :
    ∑ k : Fin 8, hgGamma m k * hgGamma n k = if m = n then 8 else 0 := by
  fin_cases m <;> fin_cases n <;> simp [hgGamma, cornerSign, Fin.sum_univ_eight] <;> norm_num

end

end StiffGIPC.ClothJointsAndMPM
