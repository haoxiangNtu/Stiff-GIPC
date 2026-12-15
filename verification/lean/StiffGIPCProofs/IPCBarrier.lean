import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic

/-!
# Formal Verification of Stiff-GIPC IPC Log-Barrier & v0.9.4 Gap-Guard Adaptive Kappa
Source files verified:
- `StiffGIPC/GIPC.cu` (lines 4951–4978, 5014–5020, 11755–11785, 17148–17185:
  IPC log-barrier `b`, `g_b`, `H_b`, ground Hessian `4*H_b*dist2 + 2*g_b`,
  `suggestKappa` / `upperBoundKappa`, and End-of-Frame Gap-Guard Adaptive `Kappa`)
- `StiffGIPC/batched/batched_ipc.cu` (lines 2168–2173: `lastH = -Kp * 2 * dist * g_b`)
-/

namespace StiffGIPC.IPCBarrier

noncomputable section

/-- IPC log-barrier energy in squared distance `x = d²` (`GIPC.cu`): `-(x - dHat)² * ln(x / dHat)`. -/
def barrier (x dHat : ℝ) : ℝ :=
  -(x - dHat) ^ 2 * Real.log (x / dHat)

/-- Exact C++ formula (`GIPC.cu:4952`): `g_b = -2*(x - dHat)*ln(x/dHat) - (x - dHat)² / x`. -/
def g_b (x dHat : ℝ) : ℝ :=
  -2 * (x - dHat) * Real.log (x / dHat) - (x - dHat) ^ 2 / x

/-- Exact C++ formula (`GIPC.cu:4954`): `H_b = -2*ln(x/dHat) - 4*(x - dHat)/x + (x - dHat)² / x²`. -/
def H_b (x dHat : ℝ) : ℝ :=
  -2 * Real.log (x / dHat) - 4 * (x - dHat) / x + (x - dHat) ^ 2 / x ^ 2

/-- Exact C++ ground-Hessian curvature coefficient (`GIPC.cu:4974`): `4 * x * H_b + 2 * g_b`. -/
def param_dist (x dHat : ℝ) : ℝ :=
  4 * x * H_b x dHat + 2 * g_b x dHat

/-! ### 1. Exact Derivatives in `x = d²` and in Distance `d` -/

theorem hasDerivAt_log_div (x dHat : ℝ) (hx : x ≠ 0) (hd : dHat ≠ 0) :
    HasDerivAt (fun t => Real.log (t / dHat)) (1 / x) x := by
  have h1 : HasDerivAt (fun t => t / dHat) (1 / dHat) x :=
    (hasDerivAt_id x).div_const dHat
  have hne : x / dHat ≠ 0 := div_ne_zero hx hd
  have h2 := h1.log hne
  convert h2 using 1
  field_simp [hx, hd]

theorem hasDerivAt_barrier_x (x dHat : ℝ) (hx : x ≠ 0) (hd : dHat ≠ 0) :
    HasDerivAt (fun t => barrier t dHat) (g_b x dHat) x := by
  unfold barrier
  have h_sub : HasDerivAt (fun t => t - dHat) 1 x :=
    (hasDerivAt_id x).sub_const dHat
  have h_sq : HasDerivAt (fun t => -((t - dHat) ^ 2)) (-(2 * (x - dHat))) x := by
    have hp := h_sub.pow 2
    have hneg := hp.neg
    convert hneg using 1
    ring
  have h_log : HasDerivAt (fun t => Real.log (t / dHat)) (1 / x) x :=
    hasDerivAt_log_div x dHat hx hd
  have h_mul := h_sq.mul h_log
  convert h_mul using 1
  unfold g_b
  field_simp [hx]
  ring

theorem hasDerivAt_gb_x (x dHat : ℝ) (hx : x ≠ 0) (hd : dHat ≠ 0) :
    HasDerivAt (fun t => g_b t dHat) (H_b x dHat) x := by
  unfold g_b
  have h_lin : HasDerivAt (fun t => -2 * (t - dHat)) (-2) x := by
    have h := ((hasDerivAt_id x).sub_const dHat).const_mul (-2 : ℝ)
    simpa using h
  have h_log := hasDerivAt_log_div x dHat hx hd
  have h_term1 := h_lin.mul h_log
  have h_num : HasDerivAt (fun t => (t - dHat) ^ 2) (2 * (x - dHat)) x := by
    have hp := ((hasDerivAt_id x).sub_const dHat).pow 2
    convert hp using 1
    simp only [id_eq]; ring
  have h_term2 := h_num.div (hasDerivAt_id x) hx
  have h_all := h_term1.sub h_term2
  convert h_all using 1
  unfold H_b
  field_simp [hx]
  ring

theorem hasDerivAt_barrier_dist (d dHat : ℝ) (hd0 : d ≠ 0) (hdHat : dHat ≠ 0) :
    HasDerivAt (fun r => barrier (r ^ 2) dHat) (2 * d * g_b (d ^ 2) dHat) d := by
  let sq : ℝ → ℝ := fun r => r ^ 2
  have hsq : HasDerivAt sq (2 * d) d := by
    convert hasDerivAt_pow 2 d using 1; ring
  have hb : HasDerivAt (fun t => barrier t dHat) (g_b (sq d) dHat) (sq d) :=
    hasDerivAt_barrier_x (d ^ 2) dHat (pow_ne_zero 2 hd0) hdHat
  have hc := hb.comp d hsq
  convert hc using 1
  ring

theorem hasDerivAt_barrier_dist_second (d dHat : ℝ) (hd0 : d ≠ 0) (hdHat : dHat ≠ 0) :
    HasDerivAt (fun r => 2 * r * g_b (r ^ 2) dHat) (param_dist (d ^ 2) dHat) d := by
  let sq : ℝ → ℝ := fun r => r ^ 2
  have h2r : HasDerivAt (fun r : ℝ => 2 * r) 2 d := by
    simpa using (hasDerivAt_id d).const_mul (2 : ℝ)
  have hsq : HasDerivAt sq (2 * d) d := by
    convert hasDerivAt_pow 2 d using 1; ring
  have hgb_at : HasDerivAt (fun t => g_b t dHat) (H_b (sq d) dHat) (sq d) :=
    hasDerivAt_gb_x (d ^ 2) dHat (pow_ne_zero 2 hd0) hdHat
  have hgb := hgb_at.comp d hsq
  have hmul := h2r.mul hgb
  convert hmul using 1
  unfold param_dist
  simp only [Function.comp_apply, sq]
  ring

/-! ### 2. Exact C² Boundary Vanishing at `x = dHat` -/

theorem barrier_at_dHat (dHat : ℝ) : barrier dHat dHat = 0 := by
  unfold barrier; ring

theorem gb_at_dHat (dHat : ℝ) : g_b dHat dHat = 0 := by
  unfold g_b; ring

theorem Hb_at_dHat (dHat : ℝ) (hd : dHat ≠ 0) : H_b dHat dHat = 0 := by
  unfold H_b
  rw [div_self hd, Real.log_one]
  ring

/-! ### 3. Fundamental Log Inequalities & Strict Positivity / Repulsion / Convexity on `0 < x < dHat` -/

private lemma neg_log_lt_inv_sub_one {s : ℝ} (hs0 : 0 < s) (hs1 : s < 1) :
    -Real.log s < (1 - s) / s := by
  have hinv_pos : 0 < s⁻¹ := inv_pos.mpr hs0
  have hinv_ne : s⁻¹ ≠ 1 := by
    intro h
    have : s = 1 := by
      have := congrArg Inv.inv h
      simpa using this
    linarith
  have h := Real.log_lt_sub_one_of_pos hinv_pos hinv_ne
  rw [Real.log_inv] at h
  have h_eq : s⁻¹ - 1 = (1 - s) / s := by field_simp [ne_of_gt hs0]
  linarith

theorem barrier_pos (x dHat : ℝ) (hx : 0 < x) (hxd : x < dHat) :
    0 < barrier x dHat := by
  unfold barrier
  have hd : 0 < dHat := lt_trans hx hxd
  have hs0 : 0 < x / dHat := div_pos hx hd
  have hs1 : x / dHat < 1 := (div_lt_one hd).mpr hxd
  have hlog : Real.log (x / dHat) < 0 := Real.log_neg hs0 hs1
  have hsq : 0 < (x - dHat) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_lt hxd))
  nlinarith

/-- **Repulsion Theorem**: `g_b(x, dHat) < 0` on `0 < x < dHat`. -/
theorem gb_neg (x dHat : ℝ) (hx : 0 < x) (hxd : x < dHat) :
    g_b x dHat < 0 := by
  unfold g_b
  have hd : 0 < dHat := lt_trans hx hxd
  set s := x / dHat with hs_def
  have hs0 : 0 < s := div_pos hx hd
  have hs1 : s < 1 := (div_lt_one hd).mpr hxd
  have hlog : Real.log s < 0 := Real.log_neg hs0 hs1
  have h1 : -2 * (x - dHat) * Real.log s < 0 := by
    have : 0 < -2 * (x - dHat) := by linarith
    exact mul_neg_of_pos_of_neg this hlog
  have h2 : 0 < (x - dHat) ^ 2 / x :=
    div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_lt hxd))) hx
  linarith

/-- **Ground Friction Normal Force Positivity (`batched_ipc.cu:2172`)**:
    `lastH = -κ * 2 * d * g_b(d², dHat) > 0` for `κ > 0`, `0 < d < √dHat`. -/
theorem ground_lastH_pos (κ d dHat : ℝ) (hκ : 0 < κ) (hd : 0 < d) (hdd : d ^ 2 < dHat) :
    0 < -κ * 2 * d * g_b (d ^ 2) dHat := by
  have hgb : g_b (d ^ 2) dHat < 0 := gb_neg (d ^ 2) dHat (sq_pos_of_pos hd) hdd
  have hpos : 0 < κ * 2 * d := by positivity
  nlinarith

/-- **Strict Convexity in `d²`**: `H_b(x, dHat) > 0` for all `0 < x < dHat`. -/
theorem Hb_pos (x dHat : ℝ) (hx : 0 < x) (hxd : x < dHat) :
    0 < H_b x dHat := by
  unfold H_b
  have hd : 0 < dHat := lt_trans hx hxd
  have hs0 : 0 < x / dHat := div_pos hx hd
  have hs1 : x / dHat < 1 := (div_lt_one hd).mpr hxd
  have hlog : Real.log (x / dHat) < 0 := Real.log_neg hs0 hs1
  have h1 : 0 < -2 * Real.log (x / dHat) := by linarith
  have h2 : 0 < -(4 * (x - dHat) / x) := by
    have : 4 * (x - dHat) / x < 0 := div_neg_of_neg_of_pos (by linarith) hx
    linarith
  have h3 : 0 < (x - dHat) ^ 2 / x ^ 2 :=
    div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_lt hxd))) (sq_pos_of_pos hx)
  linarith

/-- **Stronger Convexity Theorem (`GIPC.cu:4974`)**:
    `param_dist(x, dHat) = 4 * x * H_b(x, dHat) + 2 * g_b(x, dHat) > 0` for ALL `0 < x < dHat`! -/
theorem param_dist_pos (x dHat : ℝ) (hx : 0 < x) (hxd : x < dHat) :
    0 < param_dist x dHat := by
  have hd : 0 < dHat := lt_trans hx hxd
  have hd0 : dHat ≠ 0 := ne_of_gt hd
  set s := x / dHat with hs_def
  have hs0 : 0 < s := div_pos hx hd
  have hs1 : s < 1 := (div_lt_one hd).mpr hxd
  have hx_eq : x = s * dHat := by
    rw [hs_def]; field_simp [hd0]
  have h_alg : param_dist x dHat =
      dHat * (-4 * (3 * s - 1) * Real.log s - 16 * (s - 1) + 2 * (s - 1) ^ 2 / s) := by
    unfold param_dist H_b g_b
    rw [← hs_def, hx_eq]
    have hsne : s ≠ 0 := ne_of_gt hs0
    field_simp [hsne, hd0]
    ring
  rw [h_alg]
  apply mul_pos hd
  by_cases hthird : (1 : ℝ) / 3 ≤ s
  · have hlog : Real.log s < 0 := Real.log_neg hs0 hs1
    have h1 : 0 ≤ -4 * (3 * s - 1) * Real.log s := by
      have : 0 ≤ 4 * (3 * s - 1) := by linarith
      nlinarith
    have h2 : 0 < -16 * (s - 1) := by linarith
    have h3 : 0 < 2 * (s - 1) ^ 2 / s :=
      div_pos (mul_pos (by norm_num) (sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_lt hs1)))) hs0
    linarith
  · push_neg at hthird
    set q := Real.sqrt s with hq_def
    have hq0 : 0 < q := Real.sqrt_pos.mpr hs0
    have hqsq : q ^ 2 = s := Real.sq_sqrt (le_of_lt hs0)
    have hq1 : q < 1 := by nlinarith [hqsq, hs1]
    have hlog_s : Real.log s = 2 * Real.log q := by
      rw [← hqsq, Real.log_pow]; ring
    have hneg_log_q : -Real.log q < (1 - q) / q := neg_log_lt_inv_sub_one hq0 hq1
    have hbound : -8 * (1 - 3 * s) * ((1 - q) / q) < -4 * (3 * s - 1) * Real.log s := by
      rw [hlog_s]
      have hmul := mul_lt_mul_of_pos_left hneg_log_q (show (0 : ℝ) < 8 * (1 - 3 * s) by linarith)
      linarith
    have hpoly_pos : 0 < -8 * (1 - 3 * s) * ((1 - q) / q) - 16 * (s - 1) + 2 * (s - 1) ^ 2 / s := by
      rw [← hqsq]
      have hqne : q ≠ 0 := ne_of_gt hq0
      have hq2pos : 0 < q ^ 2 := sq_pos_of_pos hq0
      have h_id : -8 * (1 - 3 * q ^ 2) * ((1 - q) / q) - 16 * (q ^ 2 - 1) + 2 * (q ^ 2 - 1) ^ 2 / q ^ 2 =
          ((1 - q) / q ^ 2) * (2 * (1 - q) * (1 + q) ^ 2 + 16 * q ^ 2 * (1 + q) - 8 * q * (1 - 3 * q ^ 2)) := by
        field_simp [hqne]
        ring
      rw [h_id]
      apply mul_pos (div_pos (by linarith) hq2pos)
      have h_inner : 2 * (1 - q) * (1 + q) ^ 2 + 16 * q ^ 2 * (1 + q) - 8 * q * (1 - 3 * q ^ 2) =
          14 * (q - 3 / 14) ^ 2 + 19 / 14 + 38 * q ^ 3 := by
        ring
      rw [h_inner]
      have hsq_nn : 0 ≤ (q - 3 / 14) ^ 2 := sq_nonneg _
      have hq3_pos : 0 < q ^ 3 := pow_pos hq0 3
      linarith
    linarith

/-! ### 4. v0.9.4 Gap-Guard Blowup Lower Bound & Corridor Positivity -/

theorem gap_crush_Hb_lower_bound (r dHat : ℝ) (hr0 : 0 < r) (hr1 : r < 1) (hd : 0 < dHat) :
    (1 - r ^ 2) ^ 2 / r ^ 4 < H_b (r ^ 2 * dHat) dHat := by
  unfold H_b
  have hd0 : dHat ≠ 0 := ne_of_gt hd
  have hr20 : 0 < r ^ 2 := sq_pos_of_pos hr0
  have hr21 : r ^ 2 < 1 := by nlinarith
  have hdiv : r ^ 2 * dHat / dHat = r ^ 2 := by field_simp [hd0]
  rw [hdiv]
  have hlog : Real.log (r ^ 2) < 0 := Real.log_neg hr20 hr21
  have h1 : 0 < -2 * Real.log (r ^ 2) := by linarith
  have h2 : 0 < -(4 * (r ^ 2 * dHat - dHat) / (r ^ 2 * dHat)) := by
    have : 4 * (r ^ 2 * dHat - dHat) / (r ^ 2 * dHat) < 0 :=
      div_neg_of_neg_of_pos (by nlinarith) (mul_pos hr20 hd)
    linarith
  have h3 : (r ^ 2 * dHat - dHat) ^ 2 / (r ^ 2 * dHat) ^ 2 = (1 - r ^ 2) ^ 2 / r ^ 4 := by
    have hrne : r ≠ 0 := ne_of_gt hr0
    field_simp [hd0, hrne]
    ring
  rw [h3]
  linarith

theorem gap_guard_floor_in_corridor (floor κ mult κ_max : ℝ)
    (hκ : 0 < κ) (hκm : κ ≤ κ_max) (hmult : 1 < mult) :
    κ ≤ min (max floor κ * mult) κ_max ∧ min (max floor κ * mult) κ_max ≤ κ_max := by
  constructor
  · apply le_min _ hκm
    have h1 : κ ≤ max floor κ := le_max_right floor κ
    nlinarith
  · exact min_le_right _ _

end
end StiffGIPC.IPCBarrier
