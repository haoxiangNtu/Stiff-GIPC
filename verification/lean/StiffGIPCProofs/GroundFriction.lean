import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Tactic

/-!
# Formal Verification of Stiff-GIPC v0.9.4 Smooth Ground & Surface Friction
Source files verified:
- `StiffGIPC/FrictionUtils.cuh` (lines 419–518: `f0_SF_C0/C1/C2`, `f1_SF_div_relDXNorm_C0/C1/C2`, `f2_SF_C0/C1/C2`)
- `StiffGIPC/GIPC.cu` (lines 1505–1520, 1685–1725, 4197–4215: `__cal_Friction_gd_energy`, `_calFrictionHessian_gd`, `_calFrictionGradient_gd`)
- `StiffGIPC/batched/batched_ipc.cu` (lines 291–302, 3437–3480, 6501–6518)
-/

namespace StiffGIPC.GroundFriction

noncomputable section

/-! ### 1. Exact Transcriptions of `FrictionUtils.cuh` Clamping Functions -/

def f0_C1_rad (u ε : ℝ) : ℝ :=
  u ^ 2 * (-u / 3 + ε) / ε ^ 2 + ε / 3

def E_inner_C1 (u ε : ℝ) : ℝ :=
  f0_C1_rad u ε - f0_C1_rad 0 ε

def E_outer_C1 (u ε : ℝ) : ℝ :=
  u - f0_C1_rad 0 ε

def f1_div_C1 (u ε : ℝ) : ℝ :=
  (-u + 2 * ε) / ε ^ 2

def f2_C1 (u ε : ℝ) : ℝ :=
  2 * (ε - u) / ε ^ 2

def f0_C2_rad (u ε : ℝ) : ℝ :=
  u ^ 2 * (u ^ 2 / 4 - (u - 3 / 2 * ε) * ε) / ε ^ 3 + ε / 4

def f1_div_C2 (u ε : ℝ) : ℝ :=
  (u ^ 2 - (3 * u - 3 * ε) * ε) / ε ^ 3

def f2_C2 (u ε : ℝ) : ℝ :=
  3 * (u ^ 2 - (2 * u - ε) * ε) / ε ^ 3

/-! ### 2. Exact Radial Derivatives (`HasDerivAt`) for C1 & C2 Clamping -/

theorem hasDerivAt_E_inner_C1 (u ε : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (fun r => E_inner_C1 r ε) (u * f1_div_C1 u ε) u := by
  have h_eq : (fun r => E_inner_C1 r ε) =
      fun r => -(1 / (3 * ε ^ 2)) * r ^ 3 + (1 / ε) * r ^ 2 := by
    funext r
    unfold E_inner_C1 f0_C1_rad
    field_simp [hε]
    ring
  rw [h_eq]
  have h1 := (hasDerivAt_pow 3 u).const_mul (-(1 / (3 * ε ^ 2)))
  have h2 := (hasDerivAt_pow 2 u).const_mul (1 / ε)
  convert h1.add h2 using 1
  unfold f1_div_C1
  field_simp [hε]
  ring

theorem hasDerivAt_f1_C1 (u ε : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (fun r => r * f1_div_C1 r ε) (f2_C1 u ε) u := by
  have h_eq : (fun r => r * f1_div_C1 r ε) =
      fun r => -(1 / ε ^ 2) * r ^ 2 + (2 / ε) * r := by
    funext r
    unfold f1_div_C1
    field_simp [hε]
    ring
  rw [h_eq]
  have h1 := (hasDerivAt_pow 2 u).const_mul (-(1 / ε ^ 2))
  have h2 := (hasDerivAt_id u).const_mul (2 / ε)
  convert h1.add h2 using 1
  unfold f2_C1
  field_simp [hε]
  ring

theorem hasDerivAt_f0_C2 (u ε : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (fun r => f0_C2_rad r ε) (u * f1_div_C2 u ε) u := by
  have h_eq : (fun r => f0_C2_rad r ε) =
      fun r => (1 / (4 * ε ^ 3)) * r ^ 4 - (1 / ε ^ 2) * r ^ 3 + (3 / (2 * ε)) * r ^ 2 + ε / 4 := by
    funext r
    unfold f0_C2_rad
    field_simp [hε]
    ring
  rw [h_eq]
  have h1 := (hasDerivAt_pow 4 u).const_mul (1 / (4 * ε ^ 3))
  have h2 := (hasDerivAt_pow 3 u).const_mul (1 / ε ^ 2)
  have h3 := (hasDerivAt_pow 2 u).const_mul (3 / (2 * ε))
  have h4 := ((h1.sub h2).add h3).add (hasDerivAt_const u (ε / 4))
  convert h4 using 1
  unfold f1_div_C2
  field_simp [hε]
  ring

theorem hasDerivAt_f1_C2 (u ε : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (fun r => r * f1_div_C2 r ε) (f2_C2 u ε) u := by
  have h_eq : (fun r => r * f1_div_C2 r ε) =
      fun r => (1 / ε ^ 3) * r ^ 3 - (3 / ε ^ 2) * r ^ 2 + (3 / ε) * r := by
    funext r
    unfold f1_div_C2
    field_simp [hε]
    ring
  rw [h_eq]
  have h1 := (hasDerivAt_pow 3 u).const_mul (1 / ε ^ 3)
  have h2 := (hasDerivAt_pow 2 u).const_mul (3 / ε ^ 2)
  have h3 := (hasDerivAt_id u).const_mul (3 / ε)
  convert (h1.sub h2).add h3 using 1
  unfold f2_C2
  field_simp [hε]
  ring

/-! ### 3. Boundary Continuity (C⁰ Energy, C¹ Gradient, C² Hessian) at `u = ε` & Origin Properties -/

theorem E_inner_C1_zero (ε : ℝ) : E_inner_C1 0 ε = 0 := by
  unfold E_inner_C1; ring

theorem E_inner_C1_nonneg (u ε : ℝ) (huε : u ≤ ε) (hε : 0 < ε) :
    0 ≤ E_inner_C1 u ε := by
  unfold E_inner_C1 f0_C1_rad
  have hε0 : ε ≠ 0 := ne_of_gt hε
  have h_eq : u ^ 2 * (-u / 3 + ε) / ε ^ 2 + ε / 3 - (0 ^ 2 * (-0 / 3 + ε) / ε ^ 2 + ε / 3) =
      u ^ 2 * (3 * ε - u) / (3 * ε ^ 2) := by
    field_simp [hε0]
    ring
  rw [h_eq]
  have h1 : 0 ≤ u ^ 2 := sq_nonneg u
  have h2 : 0 ≤ 3 * ε - u := by linarith
  have h3 : 0 ≤ 3 * ε ^ 2 := by positivity
  exact div_nonneg (mul_nonneg h1 h2) h3

theorem E_C1_continuous_at_eps (ε : ℝ) (hε : ε ≠ 0) :
    E_inner_C1 ε ε = E_outer_C1 ε ε := by
  unfold E_inner_C1 E_outer_C1 f0_C1_rad
  field_simp [hε]
  ring

theorem grad_C1_continuous_at_eps (ε : ℝ) (hε : ε ≠ 0) :
    ε * f1_div_C1 ε ε = 1 := by
  unfold f1_div_C1
  field_simp [hε]
  ring

theorem f1_div_C1_at_eps (ε : ℝ) (hε : ε ≠ 0) :
    f1_div_C1 ε ε = 1 / ε := by
  unfold f1_div_C1
  field_simp [hε]
  ring

theorem f2_C1_at_eps (ε : ℝ) :
    f2_C1 ε ε = 0 := by
  unfold f2_C1; ring

theorem f2_C1_nonneg (u ε : ℝ) (huε : u ≤ ε) :
    0 ≤ f2_C1 u ε := by
  unfold f2_C1
  exact div_nonneg (by linarith) (sq_nonneg ε)

theorem f2_C1_le_f1_div_C1 (u ε : ℝ) (hu0 : 0 ≤ u) (hε : 0 < ε) :
    f2_C1 u ε ≤ f1_div_C1 u ε := by
  unfold f2_C1 f1_div_C1
  have hε2 : 0 < ε ^ 2 := sq_pos_of_pos hε
  rw [div_le_div_iff_of_pos_right hε2]
  linarith

theorem f1_div_C1_pos (u ε : ℝ) (huε : u ≤ ε) (hε : 0 < ε) :
    0 < f1_div_C1 u ε := by
  unfold f1_div_C1
  exact div_pos (by linarith) (sq_pos_of_pos hε)

/-! ### 4. Exact Analytical 2×2 Tangent Hessian (`GIPC.cu:1688-1725` & `batched_ipc.cu:3450-3480`) -/

def projH_outer (mult rx ry : ℝ) : ℝ × ℝ × ℝ :=
  let u := Real.sqrt (rx ^ 2 + ry ^ 2)
  let inv_u := 1 / u
  let ux := rx * inv_u
  let uy := ry * inv_u
  let c := mult * inv_u
  (c * (uy * uy), -c * (ux * uy), c * (ux * ux))

def projH_inner (mult ε rx ry : ℝ) : ℝ × ℝ × ℝ :=
  let u2 := rx ^ 2 + ry ^ 2
  let u := Real.sqrt u2
  let f1d := f1_div_C1 u ε
  let f2 := f2_C1 u ε
  if u2 = 0 then
    (mult * f1d, 0, mult * f1d)
  else
    let d_u2 := (f1d - f2) / u2
    (mult * (f1d - d_u2 * rx * rx),
     mult * (-d_u2 * rx * ry),
     mult * (f1d - d_u2 * ry * ry))

def quad2 (H : ℝ × ℝ × ℝ) (vx vy : ℝ) : ℝ :=
  H.1 * vx ^ 2 + 2 * H.2.1 * vx * vy + H.2.2 * vy ^ 2

theorem projH_outer_quad_eq (mult rx ry vx vy : ℝ) (hr : 0 < rx ^ 2 + ry ^ 2) :
    quad2 (projH_outer mult rx ry) vx vy =
      (mult / (Real.sqrt (rx ^ 2 + ry ^ 2)) ^ 3) * (ry * vx - rx * vy) ^ 2 := by
  unfold quad2 projH_outer
  set u := Real.sqrt (rx ^ 2 + ry ^ 2)
  have hu0 : u ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hr)
  dsimp only
  field_simp [hu0]
  ring

theorem projH_outer_psd (mult rx ry vx vy : ℝ) (hmult : 0 ≤ mult) (hr : 0 < rx ^ 2 + ry ^ 2) :
    0 ≤ quad2 (projH_outer mult rx ry) vx vy := by
  rw [projH_outer_quad_eq mult rx ry vx vy hr]
  have hu : 0 < Real.sqrt (rx ^ 2 + ry ^ 2) := Real.sqrt_pos.mpr hr
  exact mul_nonneg (div_nonneg hmult (pow_nonneg (le_of_lt hu) 3)) (sq_nonneg _)

theorem projH_inner_quad_decomp (mult ε rx ry vx vy : ℝ) (hr : 0 < rx ^ 2 + ry ^ 2) :
    let u2 := rx ^ 2 + ry ^ 2
    let u := Real.sqrt u2
    quad2 (projH_inner mult ε rx ry) vx vy =
      mult * (f2_C1 u ε * (rx * vx + ry * vy) ^ 2 / u2 +
              f1_div_C1 u ε * (rx * vy - ry * vx) ^ 2 / u2) := by
  intro u2 u
  unfold quad2 projH_inner
  have hu2ne : rx ^ 2 + ry ^ 2 ≠ 0 := ne_of_gt hr
  simp only [hu2ne, ↓reduceIte]
  change (mult * (f1_div_C1 u ε - (f1_div_C1 u ε - f2_C1 u ε) / u2 * rx * rx)) * vx ^ 2 +
      2 * (mult * (-((f1_div_C1 u ε - f2_C1 u ε) / u2) * rx * ry)) * vx * vy +
      (mult * (f1_div_C1 u ε - (f1_div_C1 u ε - f2_C1 u ε) / u2 * ry * ry)) * vy ^ 2 =
      mult * (f2_C1 u ε * (rx * vx + ry * vy) ^ 2 / u2 +
              f1_div_C1 u ε * (rx * vy - ry * vx) ^ 2 / u2)
  have hu2 : u2 ≠ 0 := hu2ne
  field_simp [hu2]
  have hlagrange : u2 = rx ^ 2 + ry ^ 2 := rfl
  rw [hlagrange]
  ring

theorem projH_inner_psd (mult ε rx ry vx vy : ℝ)
    (hmult : 0 ≤ mult) (hε : 0 < ε) (hball : rx ^ 2 + ry ^ 2 ≤ ε ^ 2) :
    0 ≤ quad2 (projH_inner mult ε rx ry) vx vy := by
  by_cases h0 : rx ^ 2 + ry ^ 2 = 0
  · unfold quad2 projH_inner
    simp only [h0, ↓reduceIte, Real.sqrt_zero]
    have hf1 : 0 ≤ f1_div_C1 0 ε := le_of_lt (f1_div_C1_pos 0 ε (le_of_lt hε) hε)
    have h_eq : mult * f1_div_C1 0 ε * vx ^ 2 + 2 * 0 * vx * vy + mult * f1_div_C1 0 ε * vy ^ 2 =
        mult * f1_div_C1 0 ε * (vx ^ 2 + vy ^ 2) := by ring
    rw [h_eq]
    exact mul_nonneg (mul_nonneg hmult hf1) (add_nonneg (sq_nonneg vx) (sq_nonneg vy))
  · have hr : 0 < rx ^ 2 + ry ^ 2 :=
      lt_of_le_of_ne (add_nonneg (sq_nonneg rx) (sq_nonneg ry)) (Ne.symm h0)
    rw [projH_inner_quad_decomp mult ε rx ry vx vy hr]
    have huε : Real.sqrt (rx ^ 2 + ry ^ 2) ≤ ε := by
      calc Real.sqrt (rx ^ 2 + ry ^ 2) ≤ Real.sqrt (ε ^ 2) := Real.sqrt_le_sqrt hball
        _ = ε := Real.sqrt_sq (le_of_lt hε)
    have hf2 : 0 ≤ f2_C1 (Real.sqrt (rx ^ 2 + ry ^ 2)) ε := f2_C1_nonneg _ ε huε
    have hf1 : 0 ≤ f1_div_C1 (Real.sqrt (rx ^ 2 + ry ^ 2)) ε :=
      le_of_lt (f1_div_C1_pos _ ε huε hε)
    apply mul_nonneg hmult
    apply add_nonneg
    · exact div_nonneg (mul_nonneg hf2 (sq_nonneg _)) (le_of_lt hr)
    · exact div_nonneg (mul_nonneg hf1 (sq_nonneg _)) (le_of_lt hr)

/-- **Theorem (Exact Matrix Continuity Across the Entire Boundary Circle `rx² + ry² = ε²`)**:
    All 3 entries `(H00, H01, H11)` of `projH_inner` and `projH_outer` agree IDENTICALLY on `‖r‖ = ε`! -/
theorem projH_continuous_on_circle (mult ε rx ry : ℝ) (hε : 0 < ε) (hcirc : rx ^ 2 + ry ^ 2 = ε ^ 2) :
    projH_inner mult ε rx ry = projH_outer mult rx ry := by
  unfold projH_inner projH_outer
  have hε0 : ε ≠ 0 := ne_of_gt hε
  have hε2ne : ε ^ 2 ≠ 0 := pow_ne_zero 2 hε0
  simp only [hcirc, hε2ne, ↓reduceIte, Real.sqrt_sq (le_of_lt hε)]
  rw [f1_div_C1_at_eps ε hε0, f2_C1_at_eps ε]
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · field_simp [hε0]
    linear_combination -mult * (ε ^ 3) * hcirc
  · field_simp [hε0]
    left; ring
  · field_simp [hε0]
    linear_combination -mult * (ε ^ 3) * hcirc

private lemma hasDerivAt_real_sqrt {x : ℝ} (hx : 0 < x) :
    HasDerivAt Real.sqrt (1 / (2 * Real.sqrt x)) x := by
  have h_eq : Real.sqrt = fun t : ℝ => t ^ ((1 : ℝ) / 2) := by
    funext t; exact Real.sqrt_eq_rpow t
  rw [h_eq]
  have h := Real.hasDerivAt_rpow_const (p := (1 : ℝ) / 2) (Or.inl (ne_of_gt hx))
  convert h using 1
  dsimp only
  have hpow : x ^ ((1 : ℝ) / 2 - 1) = (x ^ ((1 : ℝ) / 2))⁻¹ := by
    rw [show (1 : ℝ) / 2 - 1 = -((1 : ℝ) / 2) by ring, Real.rpow_neg (le_of_lt hx)]
  rw [hpow]
  have hxpos : x ^ ((1 : ℝ) / 2) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos hx _)
  field_simp [hxpos]

/-- **Theorem (Exact 2D Partial Derivative Verification — Inner Branch)**:
    The `(0, 0)` and `(0, 1)` entries of `projH_inner` are the exact partial derivatives
    `∂/∂rx (mult * f1_div(‖r‖) * rx)` and `∂/∂ry (mult * f1_div(‖r‖) * rx)` on `0 < ‖r‖`! -/
theorem projH_inner_is_exact_hessian_00 (mult ε rx ry : ℝ) (hε : ε ≠ 0) (hr : 0 < rx ^ 2 + ry ^ 2) :
    HasDerivAt (fun x => mult * f1_div_C1 (Real.sqrt (x ^ 2 + ry ^ 2)) ε * x)
      (projH_inner mult ε rx ry).1 rx := by
  have h_u2 : HasDerivAt (fun x : ℝ => x ^ 2 + ry ^ 2) (2 * rx) rx := by
    convert (hasDerivAt_pow 2 rx).add (hasDerivAt_const rx (ry ^ 2)) using 1
    ring
  have h_u : HasDerivAt (fun x : ℝ => Real.sqrt (x ^ 2 + ry ^ 2))
      (1 / (2 * Real.sqrt (rx ^ 2 + ry ^ 2)) * (2 * rx)) rx := by
    simpa only [Function.comp_def] using (hasDerivAt_real_sqrt hr).comp rx h_u2
  have h_f1 : HasDerivAt (fun x : ℝ => f1_div_C1 (Real.sqrt (x ^ 2 + ry ^ 2)) ε)
      ((-(1 / (2 * Real.sqrt (rx ^ 2 + ry ^ 2)) * (2 * rx))) / ε ^ 2) rx := by
    unfold f1_div_C1
    have h1 := (h_u.neg.add (hasDerivAt_const rx (2 * ε))).div_const (ε ^ 2)
    simpa using h1
  have h_prod := (h_f1.const_mul mult).mul (hasDerivAt_id rx)
  convert h_prod using 1
  unfold projH_inner f1_div_C1 f2_C1
  have hne : rx ^ 2 + ry ^ 2 ≠ 0 := ne_of_gt hr
  simp only [hne, ↓reduceIte, id_eq]
  set u := Real.sqrt (rx ^ 2 + ry ^ 2)
  have hsq : rx ^ 2 + ry ^ 2 = u ^ 2 := (Real.sq_sqrt (le_of_lt hr)).symm
  have hrt : u ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hr)
  rw [hsq]
  field_simp [hε, hrt]
  ring

theorem projH_inner_is_exact_hessian_01 (mult ε rx ry : ℝ) (hε : ε ≠ 0) (hr : 0 < rx ^ 2 + ry ^ 2) :
    HasDerivAt (fun y => mult * f1_div_C1 (Real.sqrt (rx ^ 2 + y ^ 2)) ε * rx)
      (projH_inner mult ε rx ry).2.1 ry := by
  have h_u2 : HasDerivAt (fun y : ℝ => rx ^ 2 + y ^ 2) (2 * ry) ry := by
    convert (hasDerivAt_const ry (rx ^ 2)).add (hasDerivAt_pow 2 ry) using 1
    ring
  have h_u : HasDerivAt (fun y : ℝ => Real.sqrt (rx ^ 2 + y ^ 2))
      (1 / (2 * Real.sqrt (rx ^ 2 + ry ^ 2)) * (2 * ry)) ry := by
    simpa only [Function.comp_def] using (hasDerivAt_real_sqrt hr).comp ry h_u2
  have h_f1 : HasDerivAt (fun y : ℝ => f1_div_C1 (Real.sqrt (rx ^ 2 + y ^ 2)) ε)
      ((-(1 / (2 * Real.sqrt (rx ^ 2 + ry ^ 2)) * (2 * ry))) / ε ^ 2) ry := by
    unfold f1_div_C1
    have h1 := (h_u.neg.add (hasDerivAt_const ry (2 * ε))).div_const (ε ^ 2)
    simpa using h1
  have h_prod := (h_f1.const_mul mult).mul_const rx
  convert h_prod using 1
  unfold projH_inner f1_div_C1 f2_C1
  have hne : rx ^ 2 + ry ^ 2 ≠ 0 := ne_of_gt hr
  simp only [hne, ↓reduceIte]
  set u := Real.sqrt (rx ^ 2 + ry ^ 2)
  have hsq : rx ^ 2 + ry ^ 2 = u ^ 2 := (Real.sq_sqrt (le_of_lt hr)).symm
  have hrt : u ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hr)
  rw [hsq]
  field_simp [hε, hrt]
  ring

/-! ### 5. Exact 3×3 Tangent Lift `H₃ = T * projH * Tᵀ` (`GIPC.cu:1728` & `batched_ipc.cu:3483`) -/

def lifted_quad3 (H : ℝ × ℝ × ℝ) (t1 t2 w : Fin 3 → ℝ) : ℝ :=
  let vx := t1 0 * w 0 + t1 1 * w 1 + t1 2 * w 2
  let vy := t2 0 * w 0 + t2 1 * w 1 + t2 2 * w 2
  quad2 H vx vy

theorem lifted_H3_psd (H : ℝ × ℝ × ℝ) (hPSD : ∀ vx vy, 0 ≤ quad2 H vx vy)
    (t1 t2 w : Fin 3 → ℝ) :
    0 ≤ lifted_quad3 H t1 t2 w :=
  hPSD _ _

theorem lifted_H3_normal_null (H : ℝ × ℝ × ℝ) (t1 t2 n : Fin 3 → ℝ)
    (ht1 : t1 0 * n 0 + t1 1 * n 1 + t1 2 * n 2 = 0)
    (ht2 : t2 0 * n 0 + t2 1 * n 1 + t2 2 * n 2 = 0) :
    lifted_quad3 H t1 t2 n = 0 := by
  unfold lifted_quad3 quad2
  rw [ht1, ht2]
  ring

end
end StiffGIPC.GroundFriction
