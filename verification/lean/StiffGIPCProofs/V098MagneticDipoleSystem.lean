import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Stiff-GIPC Variational Multi-Dipole Permanent Magnet System (Complete Formal Verification)

Machine-checked formal proofs (`0 sorry`, standard Lean axioms only) verifying every formula
of the permanent-magnet simulation module (`StiffGIPC/magnetics/magnetic_dipole_system.{cuh,cu}`,
`GIPC.cu`, `batched_ipc.cu`, and `stiff_physics/engine.py`) prior to C++/CUDA implementation:

1. **Multi-Dipole Quadrature Moment & Quadrupole Conservation**
   - `2×2×2` Gauss-Legendre cuboid quadrature (`add_permanent_magnet_box`): exact conservation of
     total weight `1`, centroid `0`, total magnetic moment `(V / μ₀) B_r`, and all `3×3` second
     geometric (quadrupole) moments `∫ x_a x_b dV / V = (h_a² / 3) δ_{ab}`.
   - `2×4` ring-Gauss cylinder quadrature (`add_permanent_magnet_cylinder`): exact conservation of
     total weight `1`, centroid `0`, total magnetic moment, and all `3×3` cylinder second moments
     `(a² / 4, a² / 4, h_z² / 3)` with zero cross moments.

2. **Regularized Dipole-Dipole Potential `U_ij`, Exact 9D Gradient `g_9` & Exact `9×9` Hessian `H_9`**
   - Exact directional first derivative (`HasDerivAt`) of `U(r + t dr, m_i + t di, m_j + t dj)`
     verifying every sign and factor of `(g_r, g_{m_i}, g_{m_j})`.
   - Exact directional second derivative (`HasDerivAt`) of `⟨g_9(r + t dr, m_i + t di, m_j + t dj), v_9⟩`
     verifying every entry and coefficient (`-3`, `15`, `-105`) of the `9×9` Hessian `H_9`
     (`H_{rr}`, `H_{m_i r}`, `H_{m_j r}`, `H_{m_i m_j}`, `H_{m_i m_i} = 0`, `H_{m_j m_j} = 0`).
   - Exact matrix symmetry `H_9ᵀ = H_9`, swap symmetry `U(-r, m_j, m_i) = U(r, m_i, m_j)`,
     and exact **linear AND angular momentum conservation** (`f_i + f_j = 0` and
     `r × f_i + m_i × B_{j→i} + m_j × B_{i→j} = 0`) for all regularization `ε ≥ 0`.
   - Coaxial AirPods docking physics: co-aligned poles strictly attract with negative potential
     `U = -2 κ_m m² / z³ < 0`, attractive force `F_z = -6 κ_m m² / z⁴ < 0`, and negative axial
     stiffness `∂²_z U = -24 κ_m m² / z⁵ < 0` (proving why unprojected `H_9` is indefinite during
     snap-in), whereas wrong-well/flipped poles strictly repel (`U > 0`, `F_z > 0`, `∂²_z U > 0`).

3. **Exact Row-Major ABD 24-DOF Pullback (`ABDJacobi` Layout), Wrench, Fixed-Well `12×12`, `C²` Cutoff & B-IPC**
   - Exact 24-DOF ABD directional derivative (`HasDerivAt`) in `Stiff-GIPC`'s row-major `ABDJacobi`
     layout `q = [p (0..2), row_0(A) (3..5), row_1(A) (6..8), row_2(A) (9..11)]`.
   - Rigid-body virtual-work equivalence for `get_magnetic_wrench` (`force`, `torque` about `p_A`).
   - Spectral clamping `H_9⁺ = ∑ max(0, λ_k) v_k v_kᵀ` pulled back through `T_{9×24}` preserves
     symmetry and PSD, reduces to a single `12×12` diagonal ABD block (zero off-diagonal triplets)
     when the charging case is `Fixed`, and guarantees strict Newton descent `⟨g, d⟩ < 0` on the
     exact unprojected incremental potential when added to SPD mechanical Hessian `H_mech ≻ 0`.
   - `C²` quintic distance cutoff boundary conditions (`w(0)=1, w'(0)=w''(0)=0, w(1)=w'(1)=w''(1)=0`)
     and `0-ULP` per-environment Domain Randomization scale isolation in `BatchedEngine` (B-IPC).
-/

namespace StiffGIPC
namespace V098MagneticDipoleSystem

open scoped BigOperators Matrix

noncomputable section

-- ============================================================================
-- SECTION 1: 3D Vector Algebra & Multi-Dipole Quadrature Moment Conservation
-- ============================================================================

def dot3 (u v : Fin 3 → ℝ) : ℝ :=
  u 0 * v 0 + u 1 * v 1 + u 2 * v 2

def cross3 (u v : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun i =>
    match i.val with
    | 0 => u 1 * v 2 - u 2 * v 1
    | 1 => u 2 * v 0 - u 0 * v 2
    | _ => u 0 * v 1 - u 1 * v 0

/-- 8-point `2×2×2` Gauss-Legendre weights `w_k = 1/8` and nodes `(±h_x/√3, ±h_y/√3, ±h_z/√3)`
    for a cuboid permanent magnet of half-extents `(h_x, h_y, h_z)`. -/
def quad8Weight : Fin 8 → ℝ := fun _ => (1 : ℝ) / 8

def box8SignX (k : Fin 8) : ℝ :=
  match k.val with | 0 | 2 | 4 | 6 => -1 | _ => 1

def box8SignY (k : Fin 8) : ℝ :=
  match k.val with | 0 | 1 | 4 | 5 => -1 | _ => 1

def box8SignZ (k : Fin 8) : ℝ :=
  match k.val with | 0 | 1 | 2 | 3 => -1 | _ => 1

def box8Node (hx hy hz : ℝ) (k : Fin 8) : Fin 3 → ℝ :=
  let invSqrt3 := 1 / Real.sqrt 3
  fun c =>
    match c.val with
    | 0 => box8SignX k * hx * invSqrt3
    | 1 => box8SignY k * hy * invSqrt3
    | _ => box8SignZ k * hz * invSqrt3

/-- Exact conservation of total weight (`1`), dipole moment (`(V/μ₀) B_r`), centroid (`0`),
    and full `3×3` second geometric (quadrupole) moments `(h_x²/3, h_y²/3, h_z²/3)` for
    `2×2×2` Gauss-Legendre cuboid discretization. -/
theorem box8_quadrature_exact_moments (hx hy hz vol_over_mu0 : ℝ) (Br : Fin 3 → ℝ) :
    (∑ k : Fin 8, quad8Weight k = 1) ∧
    (∀ c : Fin 3, ∑ k : Fin 8, (quad8Weight k * vol_over_mu0 * Br c) = vol_over_mu0 * Br c) ∧
    (∀ c : Fin 3, ∑ k : Fin 8, quad8Weight k * box8Node hx hy hz k c = 0) ∧
    (∑ k : Fin 8, quad8Weight k * (box8Node hx hy hz k 0) ^ 2 = hx ^ 2 / 3) ∧
    (∑ k : Fin 8, quad8Weight k * (box8Node hx hy hz k 1) ^ 2 = hy ^ 2 / 3) ∧
    (∑ k : Fin 8, quad8Weight k * (box8Node hx hy hz k 2) ^ 2 = hz ^ 2 / 3) ∧
    (∑ k : Fin 8, quad8Weight k * (box8Node hx hy hz k 0 * box8Node hx hy hz k 1) = 0) ∧
    (∑ k : Fin 8, quad8Weight k * (box8Node hx hy hz k 0 * box8Node hx hy hz k 2) = 0) ∧
    (∑ k : Fin 8, quad8Weight k * (box8Node hx hy hz k 1 * box8Node hx hy hz k 2) = 0) := by
  have hsq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have h3ne : Real.sqrt 3 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  unfold quad8Weight box8Node
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · norm_num [Fin.sum_univ_eight]
  · intro c; simp [Fin.sum_univ_eight]; ring
  · intro c
    fin_cases c <;> simp [Fin.sum_univ_eight, box8SignX, box8SignY, box8SignZ]
  · simp [Fin.sum_univ_eight, box8SignX]; field_simp [h3ne]; linarith [hsq3]
  · simp [Fin.sum_univ_eight, box8SignY]; field_simp [h3ne]; linarith [hsq3]
  · simp [Fin.sum_univ_eight, box8SignZ]; field_simp [h3ne]; linarith [hsq3]
  · simp [Fin.sum_univ_eight, box8SignX, box8SignY]
  · simp [Fin.sum_univ_eight, box8SignX, box8SignZ]
  · simp [Fin.sum_univ_eight, box8SignY, box8SignZ]

def cyl8Cos (k : Fin 8) : ℝ :=
  match k.val with | 0 | 4 => 1 | 2 | 6 => -1 | _ => 0

def cyl8Sin (k : Fin 8) : ℝ :=
  match k.val with | 1 | 5 => 1 | 3 | 7 => -1 | _ => 0

/-- 8-point `2×4` ring-Gauss nodes `(±a/√2, 0, ±h_z/√3)` and `(0, ±a/√2, ±h_z/√3)` for a
    cylindrical permanent magnet of radius `a` and half-height `h_z`. -/
def cyl8Node (a hz : ℝ) (k : Fin 8) : Fin 3 → ℝ :=
  let rRing := a / Real.sqrt 2
  let zGauss := hz / Real.sqrt 3
  fun c =>
    match c.val with
    | 0 => cyl8Cos k * rRing
    | 1 => cyl8Sin k * rRing
    | _ => box8SignZ k * zGauss

/-- Exact conservation of total weight (`1`), centroid (`0`), and full `3×3` cylinder second
    geometric moments `(a²/4, a²/4, h_z²/3)` with zero off-diagonal moments. -/
theorem cyl8_quadrature_exact_moments (a hz : ℝ) :
    (∑ k : Fin 8, quad8Weight k = 1) ∧
    (∀ c : Fin 3, ∑ k : Fin 8, quad8Weight k * cyl8Node a hz k c = 0) ∧
    (∑ k : Fin 8, quad8Weight k * (cyl8Node a hz k 0) ^ 2 = a ^ 2 / 4) ∧
    (∑ k : Fin 8, quad8Weight k * (cyl8Node a hz k 1) ^ 2 = a ^ 2 / 4) ∧
    (∑ k : Fin 8, quad8Weight k * (cyl8Node a hz k 2) ^ 2 = hz ^ 2 / 3) ∧
    (∑ k : Fin 8, quad8Weight k * (cyl8Node a hz k 0 * cyl8Node a hz k 1) = 0) ∧
    (∑ k : Fin 8, quad8Weight k * (cyl8Node a hz k 0 * cyl8Node a hz k 2) = 0) ∧
    (∑ k : Fin 8, quad8Weight k * (cyl8Node a hz k 1 * cyl8Node a hz k 2) = 0) := by
  have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hsq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have h2ne : Real.sqrt 2 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  have h3ne : Real.sqrt 3 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  unfold quad8Weight cyl8Node
  refine ⟨by norm_num [Fin.sum_univ_eight], ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro c
    fin_cases c <;> simp [Fin.sum_univ_eight, cyl8Cos, cyl8Sin, box8SignZ]
  · simp [Fin.sum_univ_eight, cyl8Cos]; field_simp [h2ne]; linarith [hsq2]
  · simp [Fin.sum_univ_eight, cyl8Sin]; field_simp [h2ne]; linarith [hsq2]
  · simp [Fin.sum_univ_eight, box8SignZ]; field_simp [h3ne]; linarith [hsq3]
  · simp [Fin.sum_univ_eight, cyl8Cos, cyl8Sin]
  · simp [Fin.sum_univ_eight, cyl8Cos, box8SignZ]
  · simp [Fin.sum_univ_eight, cyl8Sin, box8SignZ]

-- ============================================================================
-- SECTION 2: Dipole Potential, Exact 9D Gradient, Exact 9x9 Hessian & Momentum
-- ============================================================================

def regSq (r : Fin 3 → ℝ) (eps : ℝ) : ℝ :=
  dot3 r r + eps ^ 2

def regR (r : Fin 3 → ℝ) (eps : ℝ) : ℝ :=
  Real.sqrt (regSq r eps)

def invRk (r : Fin 3 → ℝ) (eps : ℝ) (k : ℕ) : ℝ :=
  1 / (regR r eps) ^ k

/-- Regularized dipole-dipole interaction potential (`κ_m = μ₀ / (4π) = 10⁻⁷ N/A²`):
    `U(r, m_i, m_j) = κ_m [ (m_i · m_j) R⁻³ - 3 (m_i · r)(m_j · r) R⁻⁵ ]`. -/
def dipoleU (km : ℝ) (r mi mj : Fin 3 → ℝ) (eps : ℝ) : ℝ :=
  km * (dot3 mi mj * invRk r eps 3 - 3 * dot3 mi r * dot3 mj r * invRk r eps 5)

/-- Exact analytical gradient `∂U/∂r ∈ ℝ³` (matching CUDA `_eval_magnetic_dipole_pair`). -/
def dipoleGradR (km : ℝ) (r mi mj : Fin 3 → ℝ) (eps : ℝ) : Fin 3 → ℝ :=
  let dmm := dot3 mi mj
  let dir := dot3 mi r
  let djr := dot3 mj r
  let s5  := invRk r eps 5
  let s7  := invRk r eps 7
  fun a => km * ((-3 * dmm * s5 + 15 * dir * djr * s7) * r a - 3 * s5 * (djr * mi a + dir * mj a))

/-- Exact analytical gradient `∂U/∂m_i ∈ ℝ³` (`= -B_{j→i}`). -/
def dipoleGradMi (km : ℝ) (r _mi mj : Fin 3 → ℝ) (eps : ℝ) : Fin 3 → ℝ :=
  let djr := dot3 mj r
  let s3  := invRk r eps 3
  let s5  := invRk r eps 5
  fun a => km * (s3 * mj a - 3 * djr * s5 * r a)

/-- Exact analytical gradient `∂U/∂m_j ∈ ℝ³` (`= -B_{i→j}`). -/
def dipoleGradMj (km : ℝ) (r mi _mj : Fin 3 → ℝ) (eps : ℝ) : Fin 3 → ℝ :=
  let dir := dot3 mi r
  let s3  := invRk r eps 3
  let s5  := invRk r eps 5
  fun a => km * (s3 * mi a - 3 * dir * s5 * r a)

/-- Exact `3×3` block `H_{rr} = ∂²U / ∂r²`. -/
def dipoleHrr (km : ℝ) (r mi mj : Fin 3 → ℝ) (eps : ℝ) (a b : Fin 3) : ℝ :=
  let dmm := dot3 mi mj
  let dir := dot3 mi r
  let djr := dot3 mj r
  let s5  := invRk r eps 5
  let s7  := invRk r eps 7
  let s9  := invRk r eps 9
  let kron : ℝ := if a.val = b.val then 1 else 0
  km * ((-3 * dmm * s5 + 15 * dir * djr * s7) * kron
      + (15 * dmm * s7 - 105 * dir * djr * s9) * r a * r b
      - 3 * s5 * (mi a * mj b + mj a * mi b)
      + 15 * s7 * (djr * (r a * mi b + mi a * r b) + dir * (r a * mj b + mj a * r b)))

/-- Exact `3×3` cross block `H_{m_i r} = ∂²U / (∂m_i ∂r) = H_{r m_i}ᵀ`. -/
def dipoleHmiR (km : ℝ) (r _mi mj : Fin 3 → ℝ) (eps : ℝ) (a b : Fin 3) : ℝ :=
  let djr := dot3 mj r
  let s5  := invRk r eps 5
  let s7  := invRk r eps 7
  let kron : ℝ := if a.val = b.val then 1 else 0
  km * (-3 * s5 * (mj a * r b + r a * mj b + djr * kron) + 15 * djr * s7 * r a * r b)

/-- Exact `3×3` cross block `H_{m_j r} = ∂²U / (∂m_j ∂r) = H_{r m_j}ᵀ`. -/
def dipoleHmjR (km : ℝ) (r mi _mj : Fin 3 → ℝ) (eps : ℝ) (a b : Fin 3) : ℝ :=
  let dir := dot3 mi r
  let s5  := invRk r eps 5
  let s7  := invRk r eps 7
  let kron : ℝ := if a.val = b.val then 1 else 0
  km * (-3 * s5 * (mi a * r b + r a * mi b + dir * kron) + 15 * dir * s7 * r a * r b)

/-- Exact `3×3` moment-moment block `H_{m_i m_j} = ∂²U / (∂m_i ∂m_j)`. -/
def dipoleHmiMj (km : ℝ) (r : Fin 3 → ℝ) (eps : ℝ) (a b : Fin 3) : ℝ :=
  let s3 := invRk r eps 3
  let s5 := invRk r eps 5
  let kron : ℝ := if a.val = b.val then 1 else 0
  km * (s3 * kron - 3 * s5 * r a * r b)

/-- Full `9×9` Hessian `H_9` over `w = [r (0..2), m_i (3..5), m_j (6..8)] ∈ ℝ⁹`. -/
def dipoleH9 (km : ℝ) (r mi mj : Fin 3 → ℝ) (eps : ℝ) : Matrix (Fin 9) (Fin 9) ℝ :=
  fun row col =>
    let br := row.val / 3
    let bc := col.val / 3
    let ar : Fin 3 := ⟨row.val % 3, Nat.mod_lt _ (by decide)⟩
    let ac : Fin 3 := ⟨col.val % 3, Nat.mod_lt _ (by decide)⟩
    match br, bc with
    | 0, 0 => dipoleHrr km r mi mj eps ar ac
    | 0, 1 => dipoleHmiR km r mi mj eps ac ar
    | 0, 2 => dipoleHmjR km r mi mj eps ac ar
    | 1, 0 => dipoleHmiR km r mi mj eps ar ac
    | 1, 1 => 0
    | 1, 2 => dipoleHmiMj km r eps ar ac
    | 2, 0 => dipoleHmjR km r mi mj eps ar ac
    | 2, 1 => dipoleHmiMj km r eps ac ar
    | _, _ => 0

/-- Exact symmetry `H_9ᵀ = H_9` of the `9×9` analytical dipole Hessian. -/
theorem dipole_H9_symmetric (km : ℝ) (r mi mj : Fin 3 → ℝ) (eps : ℝ) :
    (dipoleH9 km r mi mj eps)ᵀ = dipoleH9 km r mi mj eps := by
  ext row col
  fin_cases row <;> fin_cases col <;> {
    dsimp [Matrix.transpose_apply, dipoleH9, dipoleHrr, dipoleHmiR, dipoleHmjR, dipoleHmiMj]
    try ring
  }

/-- Swap symmetry `U(-r, m_j, m_i) = U(r, m_i, m_j)`. -/
theorem dipole_potential_swap_symmetric (km : ℝ) (r mi mj : Fin 3 → ℝ) (eps : ℝ) :
    dipoleU km (fun c => -r c) mj mi eps = dipoleU km r mi mj eps := by
  have hsq : regSq (fun c => -r c) eps = regSq r eps := by
    unfold regSq dot3; ring
  unfold dipoleU invRk regR
  rw [hsq]
  unfold dot3
  ring

/-- Exact linear AND angular momentum conservation for an isolated sub-dipole pair
    for ANY regularization `ε ≥ 0`:
    1. `f_i + f_j = (-∂U/∂r) + (∂U/∂r) = 0` (Newton's 3rd law),
    2. `r × f_i + m_i × B_{j→i} + m_j × B_{i→j} = 0` (zero net internal torque!). -/
theorem dipole_pair_linear_and_angular_momentum_conserved
    (km : ℝ) (r mi mj : Fin 3 → ℝ) (eps : ℝ) :
    (∀ c : Fin 3, (-dipoleGradR km r mi mj eps c) + (dipoleGradR km r mi mj eps c) = 0) ∧
    (∀ c : Fin 3,
      cross3 r (fun a => -dipoleGradR km r mi mj eps a) c +
      cross3 mi (fun a => -dipoleGradMi km r mi mj eps a) c +
      cross3 mj (fun a => -dipoleGradMj km r mi mj eps a) c = 0) := by
  refine ⟨fun c => by ring, ?_⟩
  intro c
  fin_cases c <;> {
    unfold cross3 dipoleGradR dipoleGradMi dipoleGradMj dot3
    dsimp
    ring
  }

/-- AirPods Coaxial Docking vs Wrong-Well Rejection Physics (`r = (0, 0, z)`, `z > 0`, `ε = 0`):
    1. Co-aligned poles `m_i = m_j = (0, 0, m)` (`m > 0`, `km > 0`):
       - Attractive negative potential `U = -2 km m² / z³ < 0`,
       - Attractive inward force `F_{i,z} = -∂U/∂z = -6 km m² / z⁴ < 0`,
       - Negative axial stiffness `(H_{rr})_{2,2} = -24 km m² / z⁵ < 0` (snap-in instability!).
    2. Anti-aligned poles `m_i = (0, 0, m), m_j = (0, 0, -m)` (wrong-ear / flipped insertion):
       - Repulsive positive potential `U = +2 km m² / z³ > 0`,
       - Repulsive outward force `F_{i,z} = -∂U/∂z = +6 km m² / z⁴ > 0`,
       - Positive axial stiffness `(H_{rr})_{2,2} = +24 km m² / z⁵ > 0`. -/
theorem coaxial_airpods_attraction_vs_wrong_well_repulsion
    (km m z : ℝ) (hkm : 0 < km) (hm : 0 < m) (hz : 0 < z) :
    let r    : Fin 3 → ℝ := fun c => if c.val = 2 then z else 0
    let mPos : Fin 3 → ℝ := fun c => if c.val = 2 then m else 0
    let mNeg : Fin 3 → ℝ := fun c => if c.val = 2 then -m else 0
    (dipoleU km r mPos mPos 0 = -2 * km * m ^ 2 / z ^ 3 ∧
     dipoleU km r mPos mPos 0 < 0 ∧
     -dipoleGradR km r mPos mPos 0 2 = -6 * km * m ^ 2 / z ^ 4 ∧
     -dipoleGradR km r mPos mPos 0 2 < 0 ∧
     dipoleHrr km r mPos mPos 0 2 2 = -24 * km * m ^ 2 / z ^ 5 ∧
     dipoleHrr km r mPos mPos 0 2 2 < 0) ∧
    (dipoleU km r mPos mNeg 0 = 2 * km * m ^ 2 / z ^ 3 ∧
     0 < dipoleU km r mPos mNeg 0 ∧
     -dipoleGradR km r mPos mNeg 0 2 = 6 * km * m ^ 2 / z ^ 4 ∧
     0 < -dipoleGradR km r mPos mNeg 0 2 ∧
     dipoleHrr km r mPos mNeg 0 2 2 = 24 * km * m ^ 2 / z ^ 5 ∧
     0 < dipoleHrr km r mPos mNeg 0 2 2) := by
  intro r mPos mNeg
  have hreg : regR r 0 = z := by
    unfold regR regSq dot3
    dsimp [r]
    have hsq : (0 : ℝ) * 0 + 0 * 0 + z * z + 0 ^ 2 = z ^ 2 := by ring
    rw [hsq, Real.sqrt_sq (le_of_lt hz)]
  have hzne : z ≠ 0 := ne_of_gt hz
  have hz3 : 0 < z ^ 3 := pow_pos hz 3
  have hz4 : 0 < z ^ 4 := pow_pos hz 4
  have hz5 : 0 < z ^ 5 := pow_pos hz 5
  have hUpos : dipoleU km r mPos mPos 0 = -2 * km * m ^ 2 / z ^ 3 := by
    unfold dipoleU invRk; rw [hreg]; unfold dot3; dsimp [r, mPos]; field_simp [hzne]; ring
  have hFpos : -dipoleGradR km r mPos mPos 0 2 = -6 * km * m ^ 2 / z ^ 4 := by
    unfold dipoleGradR invRk; rw [hreg]; unfold dot3; dsimp [r, mPos]; field_simp [hzne]; ring
  have hHpos : dipoleHrr km r mPos mPos 0 2 2 = -24 * km * m ^ 2 / z ^ 5 := by
    unfold dipoleHrr invRk; rw [hreg]; unfold dot3; dsimp [r, mPos]; field_simp [hzne]; ring
  have hUneg : dipoleU km r mPos mNeg 0 = 2 * km * m ^ 2 / z ^ 3 := by
    unfold dipoleU invRk; rw [hreg]; unfold dot3; dsimp [r, mPos, mNeg]; field_simp [hzne]; ring
  have hFneg : -dipoleGradR km r mPos mNeg 0 2 = 6 * km * m ^ 2 / z ^ 4 := by
    unfold dipoleGradR invRk; rw [hreg]; unfold dot3; dsimp [r, mPos, mNeg]; field_simp [hzne]; ring
  have hHneg : dipoleHrr km r mPos mNeg 0 2 2 = 24 * km * m ^ 2 / z ^ 5 := by
    unfold dipoleHrr invRk; rw [hreg]; unfold dot3; dsimp [r, mPos, mNeg]; field_simp [hzne]; ring
  refine ⟨⟨hUpos, ?_, hFpos, ?_, hHpos, ?_⟩, ⟨hUneg, ?_, hFneg, ?_, hHneg, ?_⟩⟩
  · rw [hUpos]
    have : -2 * km * m ^ 2 / z ^ 3 = -(2 * km * m ^ 2 / z ^ 3) := by ring
    rw [this]; exact neg_lt_zero.mpr (div_pos (by positivity) hz3)
  · rw [hFpos]
    have : -6 * km * m ^ 2 / z ^ 4 = -(6 * km * m ^ 2 / z ^ 4) := by ring
    rw [this]; exact neg_lt_zero.mpr (div_pos (by positivity) hz4)
  · rw [hHpos]
    have : -24 * km * m ^ 2 / z ^ 5 = -(24 * km * m ^ 2 / z ^ 5) := by ring
    rw [this]; exact neg_lt_zero.mpr (div_pos (by positivity) hz5)
  · rw [hUneg]; exact div_pos (by positivity) hz3
  · rw [hFneg]; exact div_pos (by positivity) hz4
  · rw [hHneg]; exact div_pos (by positivity) hz5

/-- Directional derivative of bilinear 3D dot product `t ↦ dot3 (u + t du) (v + t dv)` at `t = 0`. -/
lemma hasDerivAt_dot3_dir (u du v dv : Fin 3 → ℝ) :
    HasDerivAt (fun t : ℝ => dot3 (fun c => u c + t * du c) (fun c => v c + t * dv c))
      (dot3 du v + dot3 u dv) 0 := by
  unfold dot3
  have hlin : ∀ a b : ℝ, HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
    intro a b
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a
  have h0 := (hlin (u 0) (du 0)).mul (hlin (v 0) (dv 0))
  have h1 := (hlin (u 1) (du 1)).mul (hlin (v 1) (dv 1))
  have h2 := (hlin (u 2) (du 2)).mul (hlin (v 2) (dv 2))
  convert (h0.add h1).add h2 using 1
  simp; ring

/-- Directional derivative of `R(t)^{-k} = (√(‖r + t dr‖² + ε²))^{-k}` at `t = 0`:
    `d/dt|_{t=0} R(t)^{-k} = -k (r · dr) R^{-(k+2)}` for every `k : ℕ`. -/
lemma hasDerivAt_invRk_dir (r dr : Fin 3 → ℝ) (eps : ℝ) (k : ℕ)
    (hq : 0 < regSq r eps) :
    HasDerivAt (fun t : ℝ => invRk (fun c => r c + t * dr c) eps k)
      (-(k : ℝ) * dot3 r dr * invRk r eps (k + 2)) 0 := by
  have hr0 : (fun c => r c + (0 : ℝ) * dr c) = r := by funext c; simp
  have hR_pos : 0 < regR r eps := Real.sqrt_pos.mpr hq
  have hR_ne : regR r eps ≠ 0 := ne_of_gt hR_pos
  have hq0 : regSq (fun c => r c + (0 : ℝ) * dr c) eps ≠ 0 := by
    rw [hr0]; exact ne_of_gt hq
  have hq_deriv : HasDerivAt (fun t : ℝ => regSq (fun c => r c + t * dr c) eps)
      (2 * dot3 r dr) 0 := by
    unfold regSq
    have hd := (hasDerivAt_dot3_dir r dr r dr).add_const (eps ^ 2)
    convert hd using 1
    unfold dot3; ring
  have hR_deriv : HasDerivAt (fun t : ℝ => regR (fun c => r c + t * dr c) eps)
      ((2 * dot3 r dr) / (2 * regR r eps)) 0 := by
    unfold regR
    have hs := hq_deriv.sqrt hq0
    simpa [regR, hr0] using hs
  have hpow : HasDerivAt (fun t : ℝ => (regR (fun c => r c + t * dr c) eps) ^ k)
      ((k : ℝ) * (regR r eps) ^ (k - 1) * ((2 * dot3 r dr) / (2 * regR r eps))) 0 := by
    have hp := hR_deriv.pow k
    simpa [hr0] using hp
  have hRk0_ne : (regR (fun c => r c + (0 : ℝ) * dr c) eps) ^ k ≠ 0 := by
    rw [hr0]; exact pow_ne_zero k hR_ne
  have hinv := hpow.inv hRk0_ne
  rw [hr0] at hinv
  unfold invRk
  simp only [one_div]
  convert hinv using 1
  cases k with
  | zero =>
    simp
  | succ m =>
    simp only [Nat.add_sub_cancel]
    field_simp [hR_ne]
    ring

/-- **Master First-Order Calculus Theorem**:
    For ANY state `(r, m_i, m_j) ∈ ℝ⁹` with `‖r‖² + ε² > 0` and ANY perturbation `(dr, di, dj) ∈ ℝ⁹`,
    the exact directional derivative of `U(r + t dr, m_i + t di, m_j + t dj)` at `t = 0` equals
    `⟨dipoleGradR, dr⟩ + ⟨dipoleGradMi, di⟩ + ⟨dipoleGradMj, dj⟩`. -/
theorem dipole_potential_hasDerivAt_first
    (km : ℝ) (r mi mj dr di dj : Fin 3 → ℝ) (eps : ℝ)
    (hq : 0 < regSq r eps) :
    HasDerivAt
      (fun t : ℝ =>
        dipoleU km
          (fun c => r c + t * dr c)
          (fun c => mi c + t * di c)
          (fun c => mj c + t * dj c) eps)
      (dot3 (dipoleGradR km r mi mj eps) dr +
       dot3 (dipoleGradMi km r mi mj eps) di +
       dot3 (dipoleGradMj km r mi mj eps) dj) 0 := by
  unfold dipoleU
  have hd_mm := hasDerivAt_dot3_dir mi di mj dj
  have hd_ir := hasDerivAt_dot3_dir mi di r dr
  have hd_jr := hasDerivAt_dot3_dir mj dj r dr
  have hs3 := hasDerivAt_invRk_dir r dr eps 3 hq
  have hs5 := hasDerivAt_invRk_dir r dr eps 5 hq
  have hterm1 := hd_mm.mul hs3
  have hterm2a := (hd_ir.const_mul 3).mul hd_jr
  have hterm2 := hterm2a.mul hs5
  have hfull := (hterm1.sub hterm2).const_mul km
  convert hfull using 1
  simp only [zero_mul, add_zero]
  unfold dipoleGradR dipoleGradMi dipoleGradMj dot3
  dsimp
  ring

/-- Pack three 3-vectors `(v_r, v_i, v_j)` into a single 9-vector `Fin 9 → ℝ`. -/
def pack9 (vr vi vj : Fin 3 → ℝ) (idx : Fin 9) : ℝ :=
  match idx.val / 3 with
  | 0 => vr ⟨idx.val % 3, Nat.mod_lt _ (by decide)⟩
  | 1 => vi ⟨idx.val % 3, Nat.mod_lt _ (by decide)⟩
  | _ => vj ⟨idx.val % 3, Nat.mod_lt _ (by decide)⟩

lemma sum_fin9 (f : Fin 9 → ℝ) :
    (∑ i : Fin 9, f i) = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 := by
  have h : (Finset.univ : Finset (Fin 9)) = {0, 1, 2, 3, 4, 5, 6, 7, 8} := by decide
  rw [h]
  repeat rw [Finset.sum_insert (by decide)]
  rw [Finset.sum_singleton]
  ring

lemma sum_fin9_split (f : Fin 9 → ℝ) :
    (∑ i : Fin 9, f i) =
    (∑ a : Fin 3, f ⟨a.val + 3 * 0, by omega⟩) +
    (∑ a : Fin 3, f ⟨a.val + 3 * 1, by omega⟩) +
    (∑ a : Fin 3, f ⟨a.val + 3 * 2, by omega⟩) := by
  rw [sum_fin9]
  simp only [Fin.sum_univ_three]
  dsimp
  ring

def bil3 (M : Fin 3 → Fin 3 → ℝ) (u v : Fin 3 → ℝ) : ℝ :=
  ∑ a : Fin 3, ∑ b : Fin 3, u a * M a b * v b

lemma dipoleH9_quad_eq (km : ℝ) (r mi mj vr vi vj dr di dj : Fin 3 → ℝ) (eps : ℝ) :
    (∑ a : Fin 9, ∑ b : Fin 9, pack9 vr vi vj a * dipoleH9 km r mi mj eps a b * pack9 dr di dj b) =
    bil3 (dipoleHrr km r mi mj eps) vr dr +
    bil3 (fun a b => dipoleHmiR km r mi mj eps b a) vr di +
    bil3 (fun a b => dipoleHmjR km r mi mj eps b a) vr dj +
    bil3 (dipoleHmiR km r mi mj eps) vi dr +
    bil3 (dipoleHmiMj km r eps) vi dj +
    bil3 (dipoleHmjR km r mi mj eps) vj dr +
    bil3 (fun a b => dipoleHmiMj km r eps b a) vj di := by
  have hblk : ∀ (br bc : ℕ) (hbr : br < 3) (hbc : bc < 3),
      (∑ a : Fin 3, ∑ b : Fin 3,
        pack9 vr vi vj ⟨a.val + 3 * br, by omega⟩ *
        dipoleH9 km r mi mj eps ⟨a.val + 3 * br, by omega⟩ ⟨b.val + 3 * bc, by omega⟩ *
        pack9 dr di dj ⟨b.val + 3 * bc, by omega⟩) =
      match br, bc with
      | 0, 0 => bil3 (dipoleHrr km r mi mj eps) vr dr
      | 0, 1 => bil3 (fun a b => dipoleHmiR km r mi mj eps b a) vr di
      | 0, 2 => bil3 (fun a b => dipoleHmjR km r mi mj eps b a) vr dj
      | 1, 0 => bil3 (dipoleHmiR km r mi mj eps) vi dr
      | 1, 1 => 0
      | 1, 2 => bil3 (dipoleHmiMj km r eps) vi dj
      | 2, 0 => bil3 (dipoleHmjR km r mi mj eps) vj dr
      | 2, 1 => bil3 (fun a b => dipoleHmiMj km r eps b a) vj di
      | _, _ => 0 := by
    intro br bc hbr hbc
    interval_cases br <;> interval_cases bc
    · unfold bil3; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · unfold bil3; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · unfold bil3; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · unfold bil3; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · apply Finset.sum_eq_zero; intro a _; apply Finset.sum_eq_zero; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · unfold bil3; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · unfold bil3; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · unfold bil3; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
    · apply Finset.sum_eq_zero; intro a _; apply Finset.sum_eq_zero; intro b _
      fin_cases a <;> fin_cases b <;> simp [pack9, dipoleH9]
  rw [sum_fin9_split]
  simp_rw [sum_fin9_split]
  have h00 := hblk 0 0 (by decide) (by decide)
  have h01 := hblk 0 1 (by decide) (by decide)
  have h02 := hblk 0 2 (by decide) (by decide)
  have h10 := hblk 1 0 (by decide) (by decide)
  have h11 := hblk 1 1 (by decide) (by decide)
  have h12 := hblk 1 2 (by decide) (by decide)
  have h20 := hblk 2 0 (by decide) (by decide)
  have h21 := hblk 2 1 (by decide) (by decide)
  have h22 := hblk 2 2 (by decide) (by decide)
  dsimp only [] at h00 h01 h02 h10 h11 h12 h20 h21 h22
  simp only [Finset.sum_add_distrib]
  rw [h00, h01, h02, h10, h11, h12, h20, h21, h22]
  ring

lemma bil3_kron (u v : Fin 3 → ℝ) :
    bil3 (fun a b => if a.val = b.val then (1 : ℝ) else 0) u v = dot3 u v := by
  unfold bil3 dot3
  simp [Fin.sum_univ_three]

lemma bil3_outer (p q u v : Fin 3 → ℝ) :
    bil3 (fun a b => p a * q b) u v = dot3 p u * dot3 q v := by
  unfold bil3 dot3
  simp only [Fin.sum_univ_three]
  ring

lemma bil3_dipoleHrr (km : ℝ) (r mi mj u v : Fin 3 → ℝ) (eps : ℝ) :
    bil3 (dipoleHrr km r mi mj eps) u v =
    km * ((-3 * dot3 mi mj * invRk r eps 5 + 15 * dot3 mi r * dot3 mj r * invRk r eps 7) * dot3 u v
        + (15 * dot3 mi mj * invRk r eps 7 - 105 * dot3 mi r * dot3 mj r * invRk r eps 9) * dot3 r u * dot3 r v
        - 3 * invRk r eps 5 * (dot3 mi u * dot3 mj v + dot3 mj u * dot3 mi v)
        + 15 * invRk r eps 7 * (dot3 mj r * (dot3 r u * dot3 mi v + dot3 mi u * dot3 r v)
                              + dot3 mi r * (dot3 r u * dot3 mj v + dot3 mj u * dot3 r v))) := by
  unfold bil3 dipoleHrr
  set dmm := dot3 mi mj
  set dir := dot3 mi r
  set djr := dot3 mj r
  set s5 := invRk r eps 5
  set s7 := invRk r eps 7
  set s9 := invRk r eps 9
  simp only [Fin.sum_univ_three]
  norm_num
  unfold dot3
  ring

lemma bil3_dipoleHmiR (km : ℝ) (r mi mj u v : Fin 3 → ℝ) (eps : ℝ) :
    bil3 (dipoleHmiR km r mi mj eps) u v =
    km * (-3 * invRk r eps 5 * (dot3 mj u * dot3 r v + dot3 r u * dot3 mj v + dot3 mj r * dot3 u v)
        + 15 * dot3 mj r * invRk r eps 7 * dot3 r u * dot3 r v) := by
  unfold bil3 dipoleHmiR
  set djr := dot3 mj r
  set s5 := invRk r eps 5
  set s7 := invRk r eps 7
  simp only [Fin.sum_univ_three]
  norm_num
  unfold dot3
  ring

lemma bil3_dipoleHmjR (km : ℝ) (r mi mj u v : Fin 3 → ℝ) (eps : ℝ) :
    bil3 (dipoleHmjR km r mi mj eps) u v =
    km * (-3 * invRk r eps 5 * (dot3 mi u * dot3 r v + dot3 r u * dot3 mi v + dot3 mi r * dot3 u v)
        + 15 * dot3 mi r * invRk r eps 7 * dot3 r u * dot3 r v) := by
  unfold bil3 dipoleHmjR
  set dir := dot3 mi r
  set s5 := invRk r eps 5
  set s7 := invRk r eps 7
  simp only [Fin.sum_univ_three]
  norm_num
  unfold dot3
  ring

lemma bil3_dipoleHmiMj (km : ℝ) (r u v : Fin 3 → ℝ) (eps : ℝ) :
    bil3 (dipoleHmiMj km r eps) u v =
    km * (invRk r eps 3 * dot3 u v - 3 * invRk r eps 5 * dot3 r u * dot3 r v) := by
  unfold bil3 dipoleHmiMj
  set s3 := invRk r eps 3
  set s5 := invRk r eps 5
  simp only [Fin.sum_univ_three]
  norm_num
  unfold dot3
  ring

/-- **Master Second-Order Calculus Theorem (`9×9` Hessian `H_9` Verification)**:
    For ANY state `(r, m_i, m_j) ∈ ℝ⁹` with `‖r‖² + ε² > 0`, ANY test vector `v = (vr, vi, vj) ∈ ℝ⁹`,
    and ANY perturbation `d = (dr, di, dj) ∈ ℝ⁹`, the exact directional derivative of
    `⟨g_9(r + t dr, m_i + t di, m_j + t dj), v_9⟩` at `t = 0` equals the quadratic bilinear form
    `v_9ᵀ H_9 d_9 = ∑_{a,b ∈ Fin 9} v_a (dipoleH9 km r mi mj eps a b) d_b`! -/
theorem dipole_grad_hasDerivAt_second
    (km : ℝ) (r mi mj dr di dj vr vi vj : Fin 3 → ℝ) (eps : ℝ)
    (hq : 0 < regSq r eps) :
    HasDerivAt
      (fun t : ℝ =>
        let rt  : Fin 3 → ℝ := fun c => r c + t * dr c
        let mit : Fin 3 → ℝ := fun c => mi c + t * di c
        let mjt : Fin 3 → ℝ := fun c => mj c + t * dj c
        dot3 (dipoleGradR km rt mit mjt eps) vr +
        dot3 (dipoleGradMi km rt mit mjt eps) vi +
        dot3 (dipoleGradMj km rt mit mjt eps) vj)
      (∑ a : Fin 9, ∑ b : Fin 9,
        pack9 vr vi vj a * dipoleH9 km r mi mj eps a b * pack9 dr di dj b) 0 := by
  have hrew :
      (fun t : ℝ =>
        let rt  : Fin 3 → ℝ := fun c => r c + t * dr c
        let mit : Fin 3 → ℝ := fun c => mi c + t * di c
        let mjt : Fin 3 → ℝ := fun c => mj c + t * dj c
        dot3 (dipoleGradR km rt mit mjt eps) vr +
        dot3 (dipoleGradMi km rt mit mjt eps) vi +
        dot3 (dipoleGradMj km rt mit mjt eps) vj) =
      (fun t : ℝ =>
        let rt  : Fin 3 → ℝ := fun c => r c + t * dr c
        let mit : Fin 3 → ℝ := fun c => mi c + t * di c
        let mjt : Fin 3 → ℝ := fun c => mj c + t * dj c
        km * (
          ((-3 * dot3 mit mjt * invRk rt eps 5) + (15 * (dot3 mit rt * dot3 mjt rt) * invRk rt eps 7)) * dot3 rt vr
          - 3 * invRk rt eps 5 * (dot3 mjt rt * dot3 mit vr + dot3 mit rt * dot3 mjt vr)
          + invRk rt eps 3 * (dot3 mjt vi + dot3 mit vj)
          - 3 * invRk rt eps 5 * (dot3 mjt rt * dot3 rt vi + dot3 mit rt * dot3 rt vj))) := by
    funext t
    unfold dipoleGradR dipoleGradMi dipoleGradMj dot3
    dsimp
    ring
  rw [hrew]
  have hd_mm := hasDerivAt_dot3_dir mi di mj dj
  have hd_ir := hasDerivAt_dot3_dir mi di r dr
  have hd_jr := hasDerivAt_dot3_dir mj dj r dr
  have hd_rvr : HasDerivAt (fun t : ℝ => dot3 (fun c => r c + t * dr c) vr) (dot3 dr vr) 0 := by
    simpa [dot3] using hasDerivAt_dot3_dir r dr vr (fun _ => 0)
  have hd_rvi : HasDerivAt (fun t : ℝ => dot3 (fun c => r c + t * dr c) vi) (dot3 dr vi) 0 := by
    simpa [dot3] using hasDerivAt_dot3_dir r dr vi (fun _ => 0)
  have hd_rvj : HasDerivAt (fun t : ℝ => dot3 (fun c => r c + t * dr c) vj) (dot3 dr vj) 0 := by
    simpa [dot3] using hasDerivAt_dot3_dir r dr vj (fun _ => 0)
  have hd_mivr : HasDerivAt (fun t : ℝ => dot3 (fun c => mi c + t * di c) vr) (dot3 di vr) 0 := by
    simpa [dot3] using hasDerivAt_dot3_dir mi di vr (fun _ => 0)
  have hd_mjvr : HasDerivAt (fun t : ℝ => dot3 (fun c => mj c + t * dj c) vr) (dot3 dj vr) 0 := by
    simpa [dot3] using hasDerivAt_dot3_dir mj dj vr (fun _ => 0)
  have hd_mjvi : HasDerivAt (fun t : ℝ => dot3 (fun c => mj c + t * dj c) vi) (dot3 dj vi) 0 := by
    simpa [dot3] using hasDerivAt_dot3_dir mj dj vi (fun _ => 0)
  have hd_mivj : HasDerivAt (fun t : ℝ => dot3 (fun c => mi c + t * di c) vj) (dot3 di vj) 0 := by
    simpa [dot3] using hasDerivAt_dot3_dir mi di vj (fun _ => 0)
  have hs3 := hasDerivAt_invRk_dir r dr eps 3 hq
  have hs5 := hasDerivAt_invRk_dir r dr eps 5 hq
  have hs7 := hasDerivAt_invRk_dir r dr eps 7 hq
  have hr0 : (fun c => r c + (0 : ℝ) * dr c) = r := by funext c; simp
  have hmi0 : (fun c => mi c + (0 : ℝ) * di c) = mi := by funext c; simp
  have hmj0 : (fun c => mj c + (0 : ℝ) * dj c) = mj := by funext c; simp
  have hA1 := (hd_mm.const_mul (-3)).mul hs5
  have hA2 := ((hd_ir.mul hd_jr).const_mul 15).mul hs7
  have hA := (hA1.add hA2).mul hd_rvr
  have hB := (hs5.const_mul 3).mul ((hd_jr.mul hd_mivr).add (hd_ir.mul hd_mjvr))
  have hC := hs3.mul (hd_mjvi.add hd_mivj)
  have hD := (hs5.const_mul 3).mul ((hd_jr.mul hd_rvi).add (hd_ir.mul hd_rvj))
  have hAll := (((hA.sub hB).add hC).sub hD).const_mul km
  convert hAll using 1
  rw [hr0, hmi0, hmj0]
  rw [dipoleH9_quad_eq]
  have hT1 : bil3 (fun a b => dipoleHmiR km r mi mj eps b a) vr di = bil3 (dipoleHmiR km r mi mj eps) di vr := by
    unfold bil3; rw [Finset.sum_comm]; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _; ring
  have hT2 : bil3 (fun a b => dipoleHmjR km r mi mj eps b a) vr dj = bil3 (dipoleHmjR km r mi mj eps) dj vr := by
    unfold bil3; rw [Finset.sum_comm]; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _; ring
  have hT3 : bil3 (fun a b => dipoleHmiMj km r eps b a) vj di = bil3 (dipoleHmiMj km r eps) di vj := by
    unfold bil3; rw [Finset.sum_comm]; apply Finset.sum_congr rfl; intro a _; apply Finset.sum_congr rfl; intro b _; ring
  rw [hT1, hT2, hT3]
  rw [bil3_dipoleHrr, bil3_dipoleHmiR, bil3_dipoleHmiR, bil3_dipoleHmjR, bil3_dipoleHmjR, bil3_dipoleHmiMj, bil3_dipoleHmiMj]
  have hd_uv : ∀ x y : Fin 3 → ℝ, dot3 x y = dot3 y x := fun x y => by unfold dot3; ring
  rw [hd_uv dr vr, hd_uv dr vi, hd_uv dr vj, hd_uv di vr, hd_uv dj vr, hd_uv dj vi, hd_uv di vj]
  rw [hd_uv mj di, hd_uv r di, hd_uv r dj]
  norm_num
  ring

-- ============================================================================
-- SECTION 3: Row-Major ABD 24-DOF Pullback, Wrench, Fixed-Well 12x12 & B-IPC
-- ============================================================================

/-- Exact `Stiff-GIPC` (`ABDJacobi`, `abd_sim_data.h:42-118`) **row-major** kinematics:
    `q = (p, row_0(A), row_1(A), row_2(A)) ∈ Fin 4 → Fin 3 → ℝ`, so
    - `x_world(c) = q 0 c + row_c(A) · x_bar`,
    - `m_world(c) = row_c(A) · m_bar`. -/
def abdRowIdx (c : Fin 3) : Fin 4 :=
  match c.val with
  | 0 => 1
  | 1 => 2
  | _ => 3

def abdPos (xbar : Fin 3 → ℝ) (q : Fin 4 → Fin 3 → ℝ) (c : Fin 3) : ℝ :=
  let r := abdRowIdx c
  q 0 c + q r 0 * xbar 0 + q r 1 * xbar 1 + q r 2 * xbar 2

def abdMom (mbar : Fin 3 → ℝ) (q : Fin 4 → Fin 3 → ℝ) (c : Fin 3) : ℝ :=
  let r := abdRowIdx c
  q r 0 * mbar 0 + q r 1 * mbar 1 + q r 2 * mbar 2

/-- Assembled 12-DOF ABD body-A gradient `∂(Δt² s_e U_ij) / ∂q_A` in row-major `ABDJacobi` layout:
    - `blk = 0` (`p`, DOFs `0..2`): `dt2_scale * g_r(k)`,
    - `blk = 1` (`row_0(A)`, DOFs `3..5`): `dt2_scale * (g_r(0) * xbar_A(k) + g_{m_i}(0) * mbar_A(k))`,
    - `blk = 2` (`row_1(A)`, DOFs `6..8`): `dt2_scale * (g_r(1) * xbar_A(k) + g_{m_i}(1) * mbar_A(k))`,
    - `blk = 3` (`row_2(A)`, DOFs `9..11`): `dt2_scale * (g_r(2) * xbar_A(k) + g_{m_i}(2) * mbar_A(k))`. -/
def abdMagGradA (dt2_scale : ℝ) (xbarA mbarA : Fin 3 → ℝ)
    (gr gmi : Fin 3 → ℝ) (blk : Fin 4) (k : Fin 3) : ℝ :=
  match blk.val with
  | 0 => dt2_scale * gr k
  | 1 => dt2_scale * (gr 0 * xbarA k + gmi 0 * mbarA k)
  | 2 => dt2_scale * (gr 1 * xbarA k + gmi 1 * mbarA k)
  | _ => dt2_scale * (gr 2 * xbarA k + gmi 2 * mbarA k)

/-- Assembled 12-DOF ABD body-B gradient `∂(Δt² s_e U_ij) / ∂q_B` in row-major `ABDJacobi` layout. -/
def abdMagGradB (dt2_scale : ℝ) (xbarB mbarB : Fin 3 → ℝ)
    (gr gmj : Fin 3 → ℝ) (blk : Fin 4) (k : Fin 3) : ℝ :=
  match blk.val with
  | 0 => -dt2_scale * gr k
  | 1 => dt2_scale * (-gr 0 * xbarB k + gmj 0 * mbarB k)
  | 2 => dt2_scale * (-gr 1 * xbarB k + gmj 1 * mbarB k)
  | _ => dt2_scale * (-gr 2 * xbarB k + gmj 2 * mbarB k)

/-- **Exact 24-DOF ABD Variational Gradient Assembly Theorem (Row-Major `ABDJacobi` Layout)**:
    Differentiating `Δt² s_e U_ij(x_A(q_A) - x_B(q_B), m_A(q_A), m_B(q_B))` along arbitrary
    24-DOF ABD perturbations `(dq_A, dq_B)` yields the exact inner product with
    `(abdMagGradA, abdMagGradB)`. -/
theorem abd_dipole_energy_hasDerivAt_q24
    (dt2_scale km : ℝ) (xbarA mbarA xbarB mbarB : Fin 3 → ℝ)
    (qA dqA qB dqB : Fin 4 → Fin 3 → ℝ) (eps : ℝ)
    (hq : 0 < regSq (fun c => abdPos xbarA qA c - abdPos xbarB qB c) eps) :
    let r0  : Fin 3 → ℝ := fun c => abdPos xbarA qA c - abdPos xbarB qB c
    let mi0 : Fin 3 → ℝ := abdMom mbarA qA
    let mj0 : Fin 3 → ℝ := abdMom mbarB qB
    let gr  := dipoleGradR km r0 mi0 mj0 eps
    let gmi := dipoleGradMi km r0 mi0 mj0 eps
    let gmj := dipoleGradMj km r0 mi0 mj0 eps
    HasDerivAt
      (fun t : ℝ =>
        let qAt : Fin 4 → Fin 3 → ℝ := fun b k => qA b k + t * dqA b k
        let qBt : Fin 4 → Fin 3 → ℝ := fun b k => qB b k + t * dqB b k
        dt2_scale * dipoleU km
          (fun c => abdPos xbarA qAt c - abdPos xbarB qBt c)
          (abdMom mbarA qAt) (abdMom mbarB qBt) eps)
      ((∑ b : Fin 4, ∑ k : Fin 3, abdMagGradA dt2_scale xbarA mbarA gr gmi b k * dqA b k) +
       (∑ b : Fin 4, ∑ k : Fin 3, abdMagGradB dt2_scale xbarB mbarB gr gmj b k * dqB b k)) 0 := by
  intro r0 mi0 mj0 gr gmi gmj
  let dr : Fin 3 → ℝ := fun c => abdPos xbarA dqA c - abdPos xbarB dqB c
  let di : Fin 3 → ℝ := abdMom mbarA dqA
  let dj : Fin 3 → ℝ := abdMom mbarB dqB
  have hfun_eq :
      (fun t : ℝ =>
        let qAt : Fin 4 → Fin 3 → ℝ := fun b k => qA b k + t * dqA b k
        let qBt : Fin 4 → Fin 3 → ℝ := fun b k => qB b k + t * dqB b k
        dt2_scale * dipoleU km
          (fun c => abdPos xbarA qAt c - abdPos xbarB qBt c)
          (abdMom mbarA qAt) (abdMom mbarB qBt) eps) =
      (fun t : ℝ =>
        dt2_scale * dipoleU km
          (fun c => r0 c + t * dr c)
          (fun c => mi0 c + t * di c)
          (fun c => mj0 c + t * dj c) eps) := by
    funext t
    have hr : (fun c => abdPos xbarA (fun b k => qA b k + t * dqA b k) c -
                        abdPos xbarB (fun b k => qB b k + t * dqB b k) c) =
              (fun c => r0 c + t * dr c) := by
      funext c; dsimp only [r0, dr]; unfold abdPos; ring
    have hi : abdMom mbarA (fun b k => qA b k + t * dqA b k) = (fun c => mi0 c + t * di c) := by
      funext c; dsimp only [mi0, di]; unfold abdMom; ring
    have hj : abdMom mbarB (fun b k => qB b k + t * dqB b k) = (fun c => mj0 c + t * dj c) := by
      funext c; dsimp only [mj0, dj]; unfold abdMom; ring
    dsimp only []
    rw [hr, hi, hj]
  rw [hfun_eq]
  have hd := (dipole_potential_hasDerivAt_first km r0 mi0 mj0 dr di dj eps hq).const_mul dt2_scale
  convert hd using 1
  simp only [Fin.sum_univ_four, Fin.sum_univ_three]
  dsimp only [dr, di, dj, gr, gmi, gmj]
  unfold abdMagGradA abdMagGradB dot3 abdPos abdMom abdRowIdx
  dsimp
  ring

/-- **Rigid-Body Virtual-Work Wrench Equivalence (`get_magnetic_wrench`, Row-Major `A`)**:
    Under an infinitesimal rigid motion of body `A` with linear velocity `v` and angular velocity `ω`
    about `p_A = q_A 0` (`Ȧ = [ω]_× A`, so `row_0(Ȧ) = ω₁ row_2(A) - ω₂ row_1(A)`, etc.),
    the negative rate of magnetic work `-⟨g_A(s_e), dq_A⟩` equals `f_A · v + τ_A · ω`, where:
    - `f_A = -s_e g_r`,
    - `τ_A = (x_i(q_A) - p_A) × (-s_e g_r) + m_i(q_A) × (-s_e g_{m_i})`. -/
theorem abd_rigid_virtual_work_wrench_exact
    (se : ℝ) (xbarA mbarA : Fin 3 → ℝ) (qA : Fin 4 → Fin 3 → ℝ)
    (gr gmi v omega : Fin 3 → ℝ) :
    let dqRigid : Fin 4 → Fin 3 → ℝ := fun b k =>
      match b.val with
      | 0 => v k
      | 1 => omega 1 * qA 3 k - omega 2 * qA 2 k
      | 2 => omega 2 * qA 1 k - omega 0 * qA 3 k
      | _ => omega 0 * qA 2 k - omega 1 * qA 1 k;
    let fA   : Fin 3 → ℝ := fun c => -se * gr c;
    let relX : Fin 3 → ℝ := fun c => abdPos xbarA qA c - qA 0 c;
    let mA   : Fin 3 → ℝ := abdMom mbarA qA;
    let tauA : Fin 3 → ℝ := fun c =>
      cross3 relX fA c + cross3 mA (fun a => -se * gmi a) c;
    (-(∑ b : Fin 4, ∑ k : Fin 3, abdMagGradA se xbarA mbarA gr gmi b k * dqRigid b k)) =
      dot3 fA v + dot3 tauA omega := by
  intro dqRigid fA relX mA tauA
  simp only [Fin.sum_univ_four, Fin.sum_univ_three]
  dsimp only [dqRigid, fA, relX, mA, tauA]
  unfold abdMagGradA abdPos abdMom abdRowIdx cross3 dot3
  dsimp
  ring

/-- Spectral SPD-clamped `9×9` Hessian `H_9⁺ = ∑_{k=0}^8 max(0, λ_k) v_k v_kᵀ` pulled back via
    `T_A : Fin 9 → Fin 12 → ℝ` and `T_B : Fin 9 → Fin 12 → ℝ` is symmetric PSD on `ℝ²⁴`, AND
    when body `B` is `Fixed` (`dq_B = 0`), reduces identically to the single `12×12` diagonal
    block `Δt² s_e T_Aᵀ H_9⁺ T_A ⪰ 0` with zero off-diagonal coupling. -/
theorem spd_clamped_H9_pullback_and_fixed_well_diagonal
    (dt2_scale : ℝ) (hscale : 0 ≤ dt2_scale)
    (lam : Fin 9 → ℝ) (V : Fin 9 → Fin 9 → ℝ)
    (TA TB : Fin 9 → Fin 12 → ℝ) :
    let H9plus : Fin 9 → Fin 9 → ℝ := fun i j =>
      ∑ m : Fin 9, max 0 (lam m) * V m i * V m j
    let quad24 : (Fin 12 → ℝ) → (Fin 12 → ℝ) → ℝ := fun dqA dqB =>
      dt2_scale * ∑ i : Fin 9, ∑ j : Fin 9,
        ((∑ a : Fin 12, TA i a * dqA a) + (∑ b : Fin 12, TB i b * dqB b)) *
        H9plus i j *
        ((∑ a : Fin 12, TA j a * dqA a) + (∑ b : Fin 12, TB j b * dqB b))
    (∀ i j : Fin 9, H9plus i j = H9plus j i) ∧
    (∀ dqA dqB : Fin 12 → ℝ, 0 ≤ quad24 dqA dqB) ∧
    (∀ dqA : Fin 12 → ℝ,
      quad24 dqA (fun _ => 0) =
        dt2_scale * ∑ a : Fin 12, ∑ c : Fin 12,
          dqA a * (∑ i : Fin 9, ∑ j : Fin 9, TA i a * H9plus i j * TA j c) * dqA c) := by
  intro H9plus quad24
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    unfold H9plus
    apply Finset.sum_congr rfl
    intro m _; ring
  · intro dqA dqB
    let w : Fin 9 → ℝ := fun i =>
      (∑ a : Fin 12, TA i a * dqA a) + (∑ b : Fin 12, TB i b * dqB b)
    have hsum :
        (∑ i : Fin 9, ∑ j : Fin 9, w i * H9plus i j * w j) =
        ∑ m : Fin 9, max 0 (lam m) * (∑ i : Fin 9, V m i * w i) ^ 2 := by
      calc
        ∑ i : Fin 9, ∑ j : Fin 9, w i * H9plus i j * w j
            = ∑ i : Fin 9, ∑ j : Fin 9, ∑ m : Fin 9,
                max 0 (lam m) * (V m i * w i) * (V m j * w j) := by
              apply Finset.sum_congr rfl; intro i _
              apply Finset.sum_congr rfl; intro j _
              dsimp only [H9plus]
              rw [Finset.mul_sum, Finset.sum_mul]
              apply Finset.sum_congr rfl; intro m _; ring
        _ = ∑ i : Fin 9, ∑ m : Fin 9, ∑ j : Fin 9,
              max 0 (lam m) * (V m i * w i) * (V m j * w j) := by
              apply Finset.sum_congr rfl; intro i _; rw [Finset.sum_comm]
        _ = ∑ m : Fin 9, ∑ i : Fin 9, ∑ j : Fin 9,
              max 0 (lam m) * (V m i * w i) * (V m j * w j) := by
              rw [Finset.sum_comm]
        _ = ∑ m : Fin 9, max 0 (lam m) * (∑ i : Fin 9, V m i * w i) ^ 2 := by
              apply Finset.sum_congr rfl; intro m _
              rw [sq, Finset.sum_mul, Finset.mul_sum]
              apply Finset.sum_congr rfl; intro i _
              rw [Finset.mul_sum, Finset.mul_sum]
              apply Finset.sum_congr rfl; intro j _; ring
    change 0 ≤ dt2_scale * (∑ i : Fin 9, ∑ j : Fin 9, w i * H9plus i j * w j)
    rw [hsum]
    apply mul_nonneg hscale
    apply Finset.sum_nonneg
    intro m _
    exact mul_nonneg (le_max_left 0 (lam m)) (sq_nonneg _)
  · intro dqA
    dsimp only [quad24]
    simp only [mul_zero, Finset.sum_const_zero, add_zero]
    congr 1
    calc
      ∑ i : Fin 9, ∑ j : Fin 9,
          (∑ a : Fin 12, TA i a * dqA a) * H9plus i j * (∑ c : Fin 12, TA j c * dqA c)
          = ∑ i : Fin 9, ∑ j : Fin 9, ∑ a : Fin 12, ∑ c : Fin 12,
              dqA a * (TA i a * H9plus i j * TA j c) * dqA c := by
            apply Finset.sum_congr rfl; intro i _
            apply Finset.sum_congr rfl; intro j _
            rw [Finset.sum_mul, Finset.sum_mul]
            apply Finset.sum_congr rfl; intro a _
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl; intro c _; ring
      _ = ∑ i : Fin 9, ∑ a : Fin 12, ∑ j : Fin 9, ∑ c : Fin 12,
            dqA a * (TA i a * H9plus i j * TA j c) * dqA c := by
            apply Finset.sum_congr rfl; intro i _; rw [Finset.sum_comm]
      _ = ∑ a : Fin 12, ∑ i : Fin 9, ∑ j : Fin 9, ∑ c : Fin 12,
            dqA a * (TA i a * H9plus i j * TA j c) * dqA c := by
            rw [Finset.sum_comm]
      _ = ∑ a : Fin 12, ∑ i : Fin 9, ∑ c : Fin 12, ∑ j : Fin 9,
            dqA a * (TA i a * H9plus i j * TA j c) * dqA c := by
            apply Finset.sum_congr rfl; intro a _
            apply Finset.sum_congr rfl; intro i _; rw [Finset.sum_comm]
      _ = ∑ a : Fin 12, ∑ c : Fin 12, ∑ i : Fin 9, ∑ j : Fin 9,
            dqA a * (TA i a * H9plus i j * TA j c) * dqA c := by
            apply Finset.sum_congr rfl; intro a _; rw [Finset.sum_comm]
      _ = ∑ a : Fin 12, ∑ c : Fin 12,
            dqA a * (∑ i : Fin 9, ∑ j : Fin 9, TA i a * H9plus i j * TA j c) * dqA c := by
            apply Finset.sum_congr rfl; intro a _
            apply Finset.sum_congr rfl; intro c _
            rw [Finset.mul_sum, Finset.sum_mul]
            apply Finset.sum_congr rfl; intro i _
            rw [Finset.mul_sum, Finset.sum_mul]

/-- **Monolithic Newton-PCG Strict Descent Guarantee under Indefinite Magnetic Snap-In**:
    When PSD-projected magnetic Hessian `ΔH_mag ⪰ 0` is added to strictly positive-definite
    mechanical ABD + IPC Hessian `H_mech ≻ 0`, the combined system `H_tot = H_mech + ΔH_mag` is
    strictly SPD, and any non-zero step `d ≠ 0` solving `(H_mech + ΔH_mag) d = -g_tot` satisfies
    `⟨g_tot, d⟩ < 0` — guaranteeing backtracking line search on the TRUE unprojected total
    incremental potential `E_mech + E_mag` strictly decreases total energy! -/
theorem newton_spd_modified_direction_strict_descent
    {n : ℕ} (Hmech Hmag : Matrix (Fin n) (Fin n) ℝ) (g d : Fin n → ℝ)
    (hMechPD : ∀ v : Fin n → ℝ, (∃ i, v i ≠ 0) →
      0 < ∑ i : Fin n, ∑ j : Fin n, v i * Hmech i j * v j)
    (hMagPSD : ∀ v : Fin n → ℝ,
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, v i * Hmag i j * v j)
    (hSolve : ∀ i : Fin n, ∑ j : Fin n, (Hmech i j + Hmag i j) * d j = -g i)
    (hd_nz : ∃ i : Fin n, d i ≠ 0) :
    ∑ i : Fin n, g i * d i < 0 := by
  have hneg :
      ∑ i : Fin n, g i * d i =
      -((∑ i : Fin n, ∑ j : Fin n, d i * Hmech i j * d j) +
        (∑ i : Fin n, ∑ j : Fin n, d i * Hmag i j * d j)) := by
    have hg : ∀ i : Fin n, g i = -(∑ j : Fin n, (Hmech i j + Hmag i j) * d j) := by
      intro i
      have h := hSolve i
      linarith
    calc
      ∑ i : Fin n, g i * d i
          = ∑ i : Fin n, (-(∑ j : Fin n, (Hmech i j + Hmag i j) * d j)) * d i := by
              apply Finset.sum_congr rfl; intro i _; rw [hg i]
      _ = -(∑ i : Fin n, ∑ j : Fin n, d i * (Hmech i j + Hmag i j) * d j) := by
              rw [← Finset.sum_neg_distrib]
              apply Finset.sum_congr rfl
              intro i _
              simp_rw [neg_mul, Finset.sum_mul]
              congr 1
              apply Finset.sum_congr rfl
              intro j _; ring
      _ = -((∑ i : Fin n, ∑ j : Fin n, d i * Hmech i j * d j) +
            (∑ i : Fin n, ∑ j : Fin n, d i * Hmag i j * d j)) := by
              congr 1
              rw [← Finset.sum_add_distrib]
              apply Finset.sum_congr rfl
              intro i _
              rw [← Finset.sum_add_distrib]
              apply Finset.sum_congr rfl
              intro j _; ring
  rw [hneg]
  have h1 : 0 < ∑ i : Fin n, ∑ j : Fin n, d i * Hmech i j * d j := hMechPD d hd_nz
  have h2 : 0 ≤ ∑ i : Fin n, ∑ j : Fin n, d i * Hmag i j * d j := hMagPSD d
  linarith

/-- Smooth `C²` quintic far-field distance cutoff window `w(u) = 1 - 10 u³ + 15 u⁴ - 6 u⁵`
    on normalized transition coordinate `u = (r - r_on) / (r_off - r_on) ∈ [0, 1]`:
    satisfies `w(0) = 1`, `w'(0) = 0`, `w''(0) = 0`, `w(1) = 0`, `w'(1) = 0`, `w''(1) = 0`. -/
def quinticCutoff (u : ℝ) : ℝ :=
  1 - 10 * u ^ 3 + 15 * u ^ 4 - 6 * u ^ 5

def quinticCutoffD1 (u : ℝ) : ℝ :=
  -30 * u ^ 2 + 60 * u ^ 3 - 30 * u ^ 4

def quinticCutoffD2 (u : ℝ) : ℝ :=
  -60 * u + 180 * u ^ 2 - 120 * u ^ 3

theorem quintic_cutoff_c2_boundary_conditions :
    quinticCutoff 0 = 1 ∧ quinticCutoffD1 0 = 0 ∧ quinticCutoffD2 0 = 0 ∧
    quinticCutoff 1 = 0 ∧ quinticCutoffD1 1 = 0 ∧ quinticCutoffD2 1 = 0 ∧
    (∀ u : ℝ, HasDerivAt quinticCutoff (quinticCutoffD1 u) u) ∧
    (∀ u : ℝ, HasDerivAt quinticCutoffD1 (quinticCutoffD2 u) u) := by
  refine ⟨by unfold quinticCutoff; norm_num,
          by unfold quinticCutoffD1; norm_num,
          by unfold quinticCutoffD2; norm_num,
          by unfold quinticCutoff; norm_num,
          by unfold quinticCutoffD1; norm_num,
          by unfold quinticCutoffD2; norm_num,
          ?_, ?_⟩
  · intro u
    unfold quinticCutoff quinticCutoffD1
    have h3 := ((hasDerivAt_id u).pow 3).const_mul 10
    have h4 := ((hasDerivAt_id u).pow 4).const_mul 15
    have h5 := ((hasDerivAt_id u).pow 5).const_mul 6
    have hc := hasDerivAt_const u (1 : ℝ)
    convert ((hc.sub h3).add h4).sub h5 using 1
    dsimp [id]; ring
  · intro u
    unfold quinticCutoffD1 quinticCutoffD2
    have h2 := ((hasDerivAt_id u).pow 2).const_mul (-30)
    have h3 := ((hasDerivAt_id u).pow 3).const_mul 60
    have h4 := ((hasDerivAt_id u).pow 4).const_mul 30
    convert (h2.add h3).sub h4 using 1
    dsimp [id]; ring

/-- **B-IPC Per-Environment Domain Randomization Batch Invariance**:
    In `BatchedEngine`, environment `e`'s magnetic potential `Δt² s_e ∑_{p} U_p(q^{(e)})`
    depends exclusively on `s_e` and `q^{(e)}`, so altering batch size `B` or any neighbor
    environment's state or magnetic scale `s_{e'}` (`e' ≠ e`) alters environment `e` by `0`. -/
theorem bipc_batched_magnetic_scale_env_invariance
    {B1 B2 P : ℕ} (e : ℕ) (he1 : e < B1) (he2 : e < B2)
    (dt2 km eps : ℝ)
    (s1 : Fin B1 → ℝ) (s2 : Fin B2 → ℝ)
    (r1 mi1 mj1 : Fin B1 → Fin P → Fin 3 → ℝ)
    (r2 mi2 mj2 : Fin B2 → Fin P → Fin 3 → ℝ)
    (hs : s1 ⟨e, he1⟩ = s2 ⟨e, he2⟩)
    (hr : r1 ⟨e, he1⟩ = r2 ⟨e, he2⟩)
    (hmi : mi1 ⟨e, he1⟩ = mi2 ⟨e, he2⟩)
    (hmj : mj1 ⟨e, he1⟩ = mj2 ⟨e, he2⟩) :
    dt2 * s1 ⟨e, he1⟩ *
      (∑ p : Fin P, dipoleU km (r1 ⟨e, he1⟩ p) (mi1 ⟨e, he1⟩ p) (mj1 ⟨e, he1⟩ p) eps) =
    dt2 * s2 ⟨e, he2⟩ *
      (∑ p : Fin P, dipoleU km (r2 ⟨e, he2⟩ p) (mi2 ⟨e, he2⟩ p) (mj2 ⟨e, he2⟩ p) eps) := by
  rw [hs, hr, hmi, hmj]

end

end V098MagneticDipoleSystem
end StiffGIPC
