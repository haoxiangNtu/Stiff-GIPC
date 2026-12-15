import Mathlib.Tactic

/-!
# Formal Verification of Stiff-GIPC v0.9.3 ABD Orthogonal Shape Energy, Analytical 3×3 SVD PSD Projection & Motor Projection
Source files verified:
- `StiffGIPC/abd_system/details/abd_energy.inl` (lines 9–95: `shape_energy`, `shape_energy_gradient`, `ddV_ddai`, `ddV_daidaj`)
- `StiffGIPC/abd_system/abd_system_function/setup_abd_system_gradient_and_hessian.cu` (lines 473–650: `make_pd_ortho_shape`)
- `StiffGIPC/abd_system/abd_system_function/cal_abd_energy.cu` (lines 106–118: `Rᵀ q_tilde` motor energy)
-/

namespace StiffGIPC.ABDOrthoSVD

abbrev Vec3 := Fin 3 → ℝ
abbrev Mat3 := Fin 3 → Fin 3 → ℝ

def dot3 (u v : Vec3) : ℝ :=
  u 0 * v 0 + u 1 * v 1 + u 2 * v 2

def sqNorm3 (u : Vec3) : ℝ := dot3 u u

/-- Exact transcription of `abd_energy.inl:9-27`: `shape_energy` on columns `(a0, a1, a2)`. -/
def shapeEnergy (a0 a1 a2 : Vec3) : ℝ :=
  (sqNorm3 a0 - 1) ^ 2 + (sqNorm3 a1 - 1) ^ 2 + (sqNorm3 a2 - 1) ^ 2 +
  2 * (dot3 a0 a1) ^ 2 + 2 * (dot3 a1 a2) ^ 2 + 2 * (dot3 a2 a0) ^ 2

def col (A : Mat3) (j : Fin 3) : Vec3 := fun i => A i j

def ataMinusI (A : Mat3) (i j : Fin 3) : ℝ :=
  dot3 (col A i) (col A j) - (if i = j then 1 else 0)

def frobSq (M : Mat3) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 3, (M i j) ^ 2

/-- **Theorem 1**: `shape_energy` in `abd_energy.inl` equals `‖Aᵀ A - I₃‖_F²` identically! -/
theorem shapeEnergy_eq_frobSq (A : Mat3) :
    shapeEnergy (col A 0) (col A 1) (col A 2) = frobSq (ataMinusI A) := by
  unfold shapeEnergy frobSq ataMinusI sqNorm3 dot3 col
  simp only [Fin.sum_univ_three, Fin.isValue, Fin.reduceEq, ↓reduceIte]
  ring

theorem shapeEnergy_nonneg (a0 a1 a2 : Vec3) : 0 ≤ shapeEnergy a0 a1 a2 := by
  unfold shapeEnergy
  positivity

/-- **Theorem 2**: `shape_energy(A) = 0` iff `Aᵀ A = I₃` (exact orthogonality). -/
theorem shapeEnergy_eq_zero_iff_ortho (A : Mat3) :
    shapeEnergy (col A 0) (col A 1) (col A 2) = 0 ↔
      (∀ i j : Fin 3, ataMinusI A i j = 0) := by
  rw [shapeEnergy_eq_frobSq]
  unfold frobSq
  constructor
  · intro h i j
    have hnonneg : ∀ a : Fin 3, 0 ≤ ∑ b : Fin 3, (ataMinusI A a b) ^ 2 :=
      fun a => Finset.sum_nonneg (fun b _ => sq_nonneg _)
    have hi : ∑ b : Fin 3, (ataMinusI A i b) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun a _ => hnonneg a)).mp h i (Finset.mem_univ i)
    have hij : (ataMinusI A i j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun b _ => sq_nonneg _)).mp hi j (Finset.mem_univ j)
    exact sq_eq_zero_iff.mp hij
  · intro h
    apply Finset.sum_eq_zero
    intro i _
    apply Finset.sum_eq_zero
    intro j _
    rw [h i j]; ring

/-! ### Exact Gradient & Hessian Consistency (`abd_energy.inl:33-85`) -/

def gradCol (ai aj ak : Vec3) : Vec3 := fun r =>
  4 * (sqNorm3 ai - 1) * ai r + 4 * dot3 aj ai * aj r + 4 * dot3 ak ai * ak r

def hessQuadDiagBlock (ai aj ak di : Vec3) : ℝ :=
  8 * (dot3 ai di) ^ 2 + 4 * (sqNorm3 ai - 1) * sqNorm3 di +
  4 * (dot3 aj di) ^ 2 + 4 * (dot3 ak di) ^ 2

def hessQuadOffBlock (ai aj di dj : Vec3) : ℝ :=
  4 * (dot3 aj di) * (dot3 ai dj) + 4 * (dot3 ai aj) * (dot3 di dj)

def shapeHessQuad (a0 a1 a2 d0 d1 d2 : Vec3) : ℝ :=
  hessQuadDiagBlock a0 a1 a2 d0 +
  hessQuadDiagBlock a1 a2 a0 d1 +
  hessQuadDiagBlock a2 a0 a1 d2 +
  2 * hessQuadOffBlock a0 a1 d0 d1 +
  2 * hessQuadOffBlock a0 a2 d0 d2 +
  2 * hessQuadOffBlock a1 a2 d1 d2

/-- **Theorem 3 & 4 (Taylor Expansion Identity)**:
    Exact 1st & 2nd directional derivatives of `shapeEnergy` match `shape_energy_gradient` and `shape_energy_hessian`! -/
theorem shapeEnergy_taylor_grad_and_hess (a0 a1 a2 d0 d1 d2 : Vec3) (t : ℝ) :
    let lin := dot3 (gradCol a0 a1 a2) d0 + dot3 (gradCol a1 a2 a0) d1 + dot3 (gradCol a2 a0 a1) d2
    let quad := shapeHessQuad a0 a1 a2 d0 d1 d2
    let a0t : Vec3 := fun r => a0 r + t * d0 r
    let a1t : Vec3 := fun r => a1 r + t * d1 r
    let a2t : Vec3 := fun r => a2 r + t * d2 r
    ∃ c3 c4 : ℝ, shapeEnergy a0t a1t a2t =
      shapeEnergy a0 a1 a2 + t * lin + (t ^ 2 / 2) * quad + t ^ 3 * c3 + t ^ 4 * c4 := by
  intro lin quad a0t a1t a2t
  refine ⟨
    4 * (dot3 a0 d0 * sqNorm3 d0 + dot3 a1 d1 * sqNorm3 d1 + dot3 a2 d2 * sqNorm3 d2 +
         (dot3 a0 d1 + dot3 d0 a1) * dot3 d0 d1 +
         (dot3 a1 d2 + dot3 d1 a2) * dot3 d1 d2 +
         (dot3 a2 d0 + dot3 d2 a0) * dot3 d2 d0),
    (sqNorm3 d0) ^ 2 + (sqNorm3 d1) ^ 2 + (sqNorm3 d2) ^ 2 +
    2 * (dot3 d0 d1) ^ 2 + 2 * (dot3 d1 d2) ^ 2 + 2 * (dot3 d2 d0) ^ 2,
    ?_⟩
  dsimp only [a0t, a1t, a2t, lin, quad]
  unfold shapeEnergy gradCol shapeHessQuad hessQuadDiagBlock hessQuadOffBlock sqNorm3 dot3
  ring

/-! ### Core `make_pd_ortho_shape` Analytical 9-Eigenvalue Theorem (`setup_abd_system_gradient_and_hessian.cu:535-645`) -/

def diagCol0 (s0 : ℝ) : Vec3 := fun i => if i = 0 then s0 else 0
def diagCol1 (s1 : ℝ) : Vec3 := fun i => if i = 1 then s1 else 0
def diagCol2 (s2 : ℝ) : Vec3 := fun i => if i = 2 then s2 else 0

def eig_ld (s : ℝ) : ℝ := 12 * s ^ 2 - 4
def eig_lp (si sj : ℝ) : ℝ := 4 * (si ^ 2 + sj ^ 2 + si * sj - 1)
def eig_lm (si sj : ℝ) : ℝ := 4 * (si ^ 2 + sj ^ 2 - si * sj - 1)

/-- **Theorem 5 (Exact 9-Mode Spectral Decomposition of `make_pd_ortho_shape`)**. -/
theorem ortho_hessian_diag_spectral_decomposition (s0 s1 s2 : ℝ) (d0 d1 d2 : Vec3) :
    shapeHessQuad (diagCol0 s0) (diagCol1 s1) (diagCol2 s2) d0 d1 d2 =
      eig_ld s0 * (d0 0) ^ 2 +
      eig_ld s1 * (d1 1) ^ 2 +
      eig_ld s2 * (d2 2) ^ 2 +
      eig_lp s0 s1 * ((d1 0 + d0 1) ^ 2 / 2) +
      eig_lm s0 s1 * ((d1 0 - d0 1) ^ 2 / 2) +
      eig_lp s0 s2 * ((d2 0 + d0 2) ^ 2 / 2) +
      eig_lm s0 s2 * ((d2 0 - d0 2) ^ 2 / 2) +
      eig_lp s1 s2 * ((d2 1 + d1 2) ^ 2 / 2) +
      eig_lm s1 s2 * ((d2 1 - d1 2) ^ 2 / 2) := by
  unfold shapeHessQuad hessQuadDiagBlock hessQuadOffBlock
    diagCol0 diagCol1 diagCol2 eig_ld eig_lp eig_lm sqNorm3 dot3
  simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte]
  ring

private lemma clamp_rank1_eq_max (lam w2 : ℝ) :
    lam * w2 + (if lam < 0 then -lam else 0) * w2 = max lam 0 * w2 := by
  by_cases h : lam < 0
  · rw [if_pos h, max_eq_right (le_of_lt h)]; ring
  · push_neg at h
    rw [if_neg (not_lt.mpr h), max_eq_left h]; ring

/-- **Theorem 6 (`make_pd_ortho_shape` Unconditional PSD Guarantee)**. -/
theorem make_pd_ortho_shape_psd (s0 s1 s2 kvt2 : ℝ) (hk : 0 ≤ kvt2) (d0 d1 d2 : Vec3) :
    let corr :=
      (if eig_ld s0 < 0 then -eig_ld s0 else 0) * (d0 0) ^ 2 +
      (if eig_ld s1 < 0 then -eig_ld s1 else 0) * (d1 1) ^ 2 +
      (if eig_ld s2 < 0 then -eig_ld s2 else 0) * (d2 2) ^ 2 +
      (if eig_lp s0 s1 < 0 then -eig_lp s0 s1 else 0) * ((d1 0 + d0 1) ^ 2 / 2) +
      (if eig_lm s0 s1 < 0 then -eig_lm s0 s1 else 0) * ((d1 0 - d0 1) ^ 2 / 2) +
      (if eig_lp s0 s2 < 0 then -eig_lp s0 s2 else 0) * ((d2 0 + d0 2) ^ 2 / 2) +
      (if eig_lm s0 s2 < 0 then -eig_lm s0 s2 else 0) * ((d2 0 - d0 2) ^ 2 / 2) +
      (if eig_lp s1 s2 < 0 then -eig_lp s1 s2 else 0) * ((d2 1 + d1 2) ^ 2 / 2) +
      (if eig_lm s1 s2 < 0 then -eig_lm s1 s2 else 0) * ((d2 1 - d1 2) ^ 2 / 2)
    0 ≤ kvt2 * (shapeHessQuad (diagCol0 s0) (diagCol1 s1) (diagCol2 s2) d0 d1 d2 + corr) := by
  intro corr
  apply mul_nonneg hk
  rw [ortho_hessian_diag_spectral_decomposition]
  have hre :
      (eig_ld s0 * (d0 0) ^ 2 + eig_ld s1 * (d1 1) ^ 2 + eig_ld s2 * (d2 2) ^ 2 +
       eig_lp s0 s1 * ((d1 0 + d0 1) ^ 2 / 2) + eig_lm s0 s1 * ((d1 0 - d0 1) ^ 2 / 2) +
       eig_lp s0 s2 * ((d2 0 + d0 2) ^ 2 / 2) + eig_lm s0 s2 * ((d2 0 - d0 2) ^ 2 / 2) +
       eig_lp s1 s2 * ((d2 1 + d1 2) ^ 2 / 2) + eig_lm s1 s2 * ((d2 1 - d1 2) ^ 2 / 2)) + corr =
      max (eig_ld s0) 0 * (d0 0) ^ 2 +
      max (eig_ld s1) 0 * (d1 1) ^ 2 +
      max (eig_ld s2) 0 * (d2 2) ^ 2 +
      max (eig_lp s0 s1) 0 * ((d1 0 + d0 1) ^ 2 / 2) +
      max (eig_lm s0 s1) 0 * ((d1 0 - d0 1) ^ 2 / 2) +
      max (eig_lp s0 s2) 0 * ((d2 0 + d0 2) ^ 2 / 2) +
      max (eig_lm s0 s2) 0 * ((d2 0 - d0 2) ^ 2 / 2) +
      max (eig_lp s1 s2) 0 * ((d2 1 + d1 2) ^ 2 / 2) +
      max (eig_lm s1 s2) 0 * ((d2 1 - d1 2) ^ 2 / 2) := by
    simp only [corr]
    linarith [
      clamp_rank1_eq_max (eig_ld s0) ((d0 0) ^ 2),
      clamp_rank1_eq_max (eig_ld s1) ((d1 1) ^ 2),
      clamp_rank1_eq_max (eig_ld s2) ((d2 2) ^ 2),
      clamp_rank1_eq_max (eig_lp s0 s1) ((d1 0 + d0 1) ^ 2 / 2),
      clamp_rank1_eq_max (eig_lm s0 s1) ((d1 0 - d0 1) ^ 2 / 2),
      clamp_rank1_eq_max (eig_lp s0 s2) ((d2 0 + d0 2) ^ 2 / 2),
      clamp_rank1_eq_max (eig_lm s0 s2) ((d2 0 - d0 2) ^ 2 / 2),
      clamp_rank1_eq_max (eig_lp s1 s2) ((d2 1 + d1 2) ^ 2 / 2),
      clamp_rank1_eq_max (eig_lm s1 s2) ((d2 1 - d1 2) ^ 2 / 2)
    ]
  rw [hre]
  have hnn : ∀ x y : ℝ, 0 ≤ y → 0 ≤ max x 0 * y := fun x y hy => mul_nonneg (le_max_right x 0) hy
  linarith [
    hnn (eig_ld s0) ((d0 0) ^ 2) (sq_nonneg _),
    hnn (eig_ld s1) ((d1 1) ^ 2) (sq_nonneg _),
    hnn (eig_ld s2) ((d2 2) ^ 2) (sq_nonneg _),
    hnn (eig_lp s0 s1) ((d1 0 + d0 1) ^ 2 / 2) (by positivity),
    hnn (eig_lm s0 s1) ((d1 0 - d0 1) ^ 2 / 2) (by positivity),
    hnn (eig_lp s0 s2) ((d2 0 + d0 2) ^ 2 / 2) (by positivity),
    hnn (eig_lm s0 s2) ((d2 0 - d0 2) ^ 2 / 2) (by positivity),
    hnn (eig_lp s1 s2) ((d2 1 + d1 2) ^ 2 / 2) (by positivity),
    hnn (eig_lm s1 s2) ((d2 1 - d1 2) ^ 2 / 2) (by positivity)
  ]

/-- **Theorem 7 (Near-Orthogonal Fast Path & Exact Rigid-Rotation Nullspace)**:
    At rigid rotation (`s0 = s1 = s2 = 1`), the 3 stretch & 3 symmetric-shear modes have
    strictly positive eigenvalue `8 > 0`, while the 3 skew/twist modes (`so(3)` infinitesimal
    rotations) have exact eigenvalue `0 ≥ 0` — confirming why `make_pd_ortho_shape` tests `≥ 0.0`! -/
theorem make_pd_ortho_shape_fast_path_at_ortho :
    eig_ld 1 = 8 ∧ eig_lp 1 1 = 8 ∧ eig_lm 1 1 = 0 := by
  unfold eig_ld eig_lp eig_lm
  refine ⟨by norm_num, by norm_num, by norm_num⟩

/-! ### 8. ABD Motor `Rᵀ q_tilde` Orthogonality Preservation (`cal_abd_energy.cu:106-117`) -/

def matVec3 (M : Mat3) (v : Vec3) : Vec3 := fun i =>
  M i 0 * v 0 + M i 1 * v 1 + M i 2 * v 2

/-- For any orthogonal matrix `R` (`Rᵀ R = I₃`), `‖R v‖² = ‖v‖²`. -/
theorem ortho_preserves_sqNorm (R : Mat3) (hR : ∀ i j : Fin 3, ataMinusI R i j = 0) (v : Vec3) :
    sqNorm3 (matVec3 R v) = sqNorm3 v := by
  have h00 := hR 0 0; have h11 := hR 1 1; have h22 := hR 2 2
  have h01 := hR 0 1; have h02 := hR 0 2; have h12 := hR 1 2
  unfold ataMinusI dot3 col at h00 h11 h22 h01 h02 h12
  simp only [Fin.isValue, ↓reduceIte, Fin.reduceEq] at h00 h11 h22 h01 h02 h12
  unfold sqNorm3 dot3 matVec3
  linear_combination
    (v 0) ^ 2 * h00 + (v 1) ^ 2 * h11 + (v 2) ^ 2 * h22 +
    2 * v 0 * v 1 * h01 + 2 * v 0 * v 2 * h02 + 2 * v 1 * v 2 * h12

end StiffGIPC.ABDOrthoSVD
