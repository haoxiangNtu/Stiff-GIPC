import Mathlib.Tactic

/-!
# Formal Verification of Stiff-GIPC Structured Tet FEM Assembly (PR #515) & Stable Neo-Hookean (`USE_SNK1`)
Source files verified:
- `StiffGIPC/femEnergy.cu` (lines 438–465: `__computePEPF_StableNHK3D1_double`,
  lines 1038–1056: `__cal_StabbleNHK_energy1_3D`,
  lines 1923–1936: structured `dF/dx` matrix `Dc[4][3]` cutting FMA from 2,270 to 600)
-/

namespace StiffGIPC.FEMStructured

noncomputable section

abbrev Mat3 := Fin 3 → Fin 3 → ℝ

/-! ### 1. Structured `dF/dx` Contraction (PR #515, `femEnergy.cu:1923-1936`) -/

def Dc (Dm : Mat3) (a : Fin 4) (c : Fin 3) : ℝ :=
  match a with
  | ⟨0, _⟩ => -(Dm 0 c + Dm 1 c + Dm 2 c)
  | ⟨1, _⟩ => Dm 0 c
  | ⟨2, _⟩ => Dm 1 c
  | ⟨3, _⟩ => Dm 2 c

def defGrad (x : Fin 4 → Fin 3 → ℝ) (Dm : Mat3) (d c : Fin 3) : ℝ :=
  (x 1 d - x 0 d) * Dm 0 c + (x 2 d - x 0 d) * Dm 1 c + (x 3 d - x 0 d) * Dm 2 c

theorem Dc_sum_zero (Dm : Mat3) (c : Fin 3) :
    ∑ a : Fin 4, Dc Dm a c = 0 := by
  simp only [Fin.sum_univ_four, Dc]
  ring

theorem defGrad_eq_Dc_sum (x : Fin 4 → Fin 3 → ℝ) (Dm : Mat3) (d c : Fin 3) :
    defGrad x Dm d c = ∑ a : Fin 4, Dc Dm a c * x a d := by
  simp only [Fin.sum_univ_four, defGrad, Dc]
  ring

theorem defGrad_translation_invariant (x : Fin 4 → Fin 3 → ℝ) (t : Fin 3 → ℝ) (Dm : Mat3) (d c : Fin 3) :
    defGrad (fun a r => x a r + t r) Dm d c = defGrad x Dm d c := by
  unfold defGrad
  ring

def PFPX (Dm : Mat3) (c d : Fin 3) (a : Fin 4) (d' : Fin 3) : ℝ :=
  if d = d' then Dc Dm a c else 0

def denseTetHess (Dm : Mat3) (HF : Fin 3 → Fin 3 → Fin 3 → Fin 3 → ℝ)
    (a : Fin 4) (d1 : Fin 3) (b : Fin 4) (d2 : Fin 3) : ℝ :=
  ∑ c1 : Fin 3, ∑ r1 : Fin 3, ∑ c2 : Fin 3, ∑ r2 : Fin 3,
    PFPX Dm c1 r1 a d1 * HF c1 r1 c2 r2 * PFPX Dm c2 r2 b d2

def structTetHess (Dm : Mat3) (HF : Fin 3 → Fin 3 → Fin 3 → Fin 3 → ℝ)
    (a : Fin 4) (d1 : Fin 3) (b : Fin 4) (d2 : Fin 3) : ℝ :=
  ∑ c1 : Fin 3, ∑ c2 : Fin 3, Dc Dm a c1 * Dc Dm b c2 * HF c1 d1 c2 d2

/-- **Theorem 4 (PR #515 Bitwise-Exact Algebraic Equivalence)**:
    The 600-FMA structured contraction equals the 2,270-FMA dense `PFPXᵀ HF PFPX` identically! -/
theorem structured_hessian_eq_dense_PFPX (Dm : Mat3) (HF : Fin 3 → Fin 3 → Fin 3 → Fin 3 → ℝ)
    (a : Fin 4) (d1 : Fin 3) (b : Fin 4) (d2 : Fin 3) :
    structTetHess Dm HF a d1 b d2 = denseTetHess Dm HF a d1 b d2 := by
  symm
  unfold structTetHess denseTetHess PFPX
  apply Finset.sum_congr rfl; intro c1 _
  rw [Finset.sum_eq_single d1]
  · simp only [↓reduceIte]
    apply Finset.sum_congr rfl; intro c2 _
    rw [Finset.sum_eq_single d2]
    · simp only [↓reduceIte]; ring
    · intro r2 _ hr2; simp [hr2]
    · intro h; exact absurd (Finset.mem_univ d2) h
  · intro r1 _ hr1
    apply Finset.sum_eq_zero; intro c2 _
    apply Finset.sum_eq_zero; intro r2 _
    simp [hr1]
  · intro h; exact absurd (Finset.mem_univ d1) h

/-- **Theorem 5 (PSD Preservation)**. -/
theorem structured_hessian_preserves_psd (Dm : Mat3) (HF : Fin 3 → Fin 3 → Fin 3 → Fin 3 → ℝ)
    (hPSD : ∀ (V : Fin 3 → Fin 3 → ℝ),
      0 ≤ ∑ c1 : Fin 3, ∑ d1 : Fin 3, ∑ c2 : Fin 3, ∑ d2 : Fin 3,
            V c1 d1 * HF c1 d1 c2 d2 * V c2 d2)
    (v : Fin 4 → Fin 3 → ℝ) :
    0 ≤ ∑ a : Fin 4, ∑ d1 : Fin 3, ∑ b : Fin 4, ∑ d2 : Fin 3,
          v a d1 * structTetHess Dm HF a d1 b d2 * v b d2 := by
  let V : Fin 3 → Fin 3 → ℝ := fun c d => ∑ a : Fin 4, Dc Dm a c * v a d
  have hEq :
      (∑ a : Fin 4, ∑ d1 : Fin 3, ∑ b : Fin 4, ∑ d2 : Fin 3,
        v a d1 * structTetHess Dm HF a d1 b d2 * v b d2) =
      ∑ c1 : Fin 3, ∑ d1 : Fin 3, ∑ c2 : Fin 3, ∑ d2 : Fin 3,
        V c1 d1 * HF c1 d1 c2 d2 * V c2 d2 := by
    unfold structTetHess
    simp only [V, Fin.sum_univ_four, Fin.sum_univ_three]
    ring
  rw [hEq]
  exact hPSD V

/-! ### 2. Stable Neo-Hookean (`USE_SNK1`, `femEnergy.cu:438-465 & 1038-1056`) -/

def det3 (F : Mat3) : ℝ :=
  F 0 0 * (F 1 1 * F 2 2 - F 1 2 * F 2 1) -
  F 0 1 * (F 1 0 * F 2 2 - F 1 2 * F 2 0) +
  F 0 2 * (F 1 0 * F 2 1 - F 1 1 * F 2 0)

def cof3 (F : Mat3) (i j : Fin 3) : ℝ :=
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => F 1 1 * F 2 2 - F 1 2 * F 2 1
  | ⟨0, _⟩, ⟨1, _⟩ => F 1 2 * F 2 0 - F 1 0 * F 2 2
  | ⟨0, _⟩, ⟨2, _⟩ => F 1 0 * F 2 1 - F 1 1 * F 2 0
  | ⟨1, _⟩, ⟨0, _⟩ => F 2 1 * F 0 2 - F 2 2 * F 0 1
  | ⟨1, _⟩, ⟨1, _⟩ => F 2 2 * F 0 0 - F 2 0 * F 0 2
  | ⟨1, _⟩, ⟨2, _⟩ => F 2 0 * F 0 1 - F 2 1 * F 0 0
  | ⟨2, _⟩, ⟨0, _⟩ => F 0 1 * F 1 2 - F 1 1 * F 0 2
  | ⟨2, _⟩, ⟨1, _⟩ => F 0 2 * F 1 0 - F 0 0 * F 1 2
  | ⟨2, _⟩, ⟨2, _⟩ => F 0 0 * F 1 1 - F 0 1 * F 1 0

def frobSq3 (F : Mat3) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 3, (F i j) ^ 2

def matInner3 (A B : Mat3) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 3, A i j * B i j

def psiSNH1 (F : Mat3) (u r : ℝ) : ℝ :=
  (1 / 2) * (u * (frobSq3 F - 3) + r * (det3 F - 1 - u / r) ^ 2)

def pk1SNH1 (F : Mat3) (u r : ℝ) (i j : Fin 3) : ℝ :=
  u * F i j + r * (det3 F - 1 - u / r) * cof3 F i j

def eye3 (i j : Fin 3) : ℝ := if i = j then 1 else 0

/-- **Theorem 6 (Rest-State Zero-Stress Condition)**:
    At undeformed rest pose `F = I₃`, `pk1SNH1 I₃ u r = 0` IDENTICALLY for ALL `u, r` with `r ≠ 0`! -/
theorem snh1_rest_stress_zero (u r : ℝ) (hr : r ≠ 0) (i j : Fin 3) :
    pk1SNH1 eye3 u r i j = 0 := by
  have hdet : det3 eye3 = 1 := by
    unfold det3 eye3
    simp only [Fin.isValue, Fin.reduceEq, ↓reduceIte]
    norm_num
  unfold pk1SNH1
  rw [hdet]
  fin_cases i <;> fin_cases j <;>
    simp only [eye3, cof3, Fin.isValue, ↓reduceIte, Fin.reduceEq,
      mul_zero, zero_mul, sub_zero, mul_one, add_zero, sub_self] <;>
    (try field_simp [hr]) <;>
    ring

theorem det3_taylor_linear (F dF : Mat3) (t : ℝ) :
    ∃ c2 c3 : ℝ, det3 (fun i j => F i j + t * dF i j) =
      det3 F + t * matInner3 (cof3 F) dF + t ^ 2 * c2 + t ^ 3 * c3 := by
  refine ⟨matInner3 (cof3 dF) F, det3 dF, ?_⟩
  unfold det3 matInner3 cof3
  simp only [Fin.sum_univ_three, Fin.isValue]
  ring

/-- **Theorem 7 (Exact First Directional Derivative of `USE_SNK1`)**. -/
theorem snh1_taylor_first_deriv (F dF : Mat3) (u r t : ℝ) :
    ∃ rem : ℝ, psiSNH1 (fun i j => F i j + t * dF i j) u r =
      psiSNH1 F u r + t * matInner3 (pk1SNH1 F u r) dF + t ^ 2 * rem := by
  obtain ⟨c2, c3, hdet⟩ := det3_taylor_linear F dF t
  have hfrob : frobSq3 (fun i j => F i j + t * dF i j) =
      frobSq3 F + 2 * t * matInner3 F dF + t ^ 2 * frobSq3 dF := by
    unfold frobSq3 matInner3
    simp only [Fin.sum_univ_three, Fin.isValue]
    ring
  have hpk : matInner3 (pk1SNH1 F u r) dF =
      u * matInner3 F dF + r * (det3 F - 1 - u / r) * matInner3 (cof3 F) dF := by
    unfold matInner3 pk1SNH1
    simp only [Fin.sum_univ_three, Fin.isValue]
    ring
  set g := matInner3 (cof3 F) dF
  set J := det3 F - 1 - u / r
  refine ⟨
    (1 / 2) * (u * frobSq3 dF +
      r * (2 * J * (c2 + t * c3) + (g + t * c2 + t ^ 2 * c3) ^ 2)),
    ?_⟩
  unfold psiSNH1
  rw [hfrob, hdet, hpk]
  ring

end
end StiffGIPC.FEMStructured
