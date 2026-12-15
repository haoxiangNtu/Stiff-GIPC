import Mathlib.Tactic

/-!
# Formal Verification of MAS Intra-Bank Upper-Triangle Indexing & Hybrid ABD-FEM Pin Invariants
Source files verified:
- `StiffGIPC/MASPreconditioner.cu` (lines 2448–2465: `PrepareHessian_bcoo` intra-bank upper-triangle packing & transpose safety)
- `StiffGIPC/sim_engine.cu` (lines 2186–2205: `add_fem_pins_with_local_pos` COM-local rest-pose sanity check)

Key theorems proved (0 `sorry`, standard axioms only):
1. `masUpperIdx_lt`: for `0 ≤ r ≤ c < 16`, `16 * r - r * (r + 1) / 2 + c < 136` (zero out-of-bounds!).
2. `masUpperIdx_injective`: no two distinct `(r, c)` with `r ≤ c < 16` collide on any slot!
3. `masUpperIdx_surjective`: every slot `k < 136` is covered by a unique `(r, c)` with `r ≤ c < 16`!
4. `masUpperIdx_transpose_valid`: when `c < r < 16`, the v0.9.4 transpose branch `masUpperIdx c r`
   writes into the exact symmetric upper-triangle slot `< 136`.
5. `pin_rest_pose_zero_err` & `pin_world_coord_bug_exact_err`: proves exact zero rest-pose error
   for body-COM local coords `x_fem - q_t` and exact offset error `q_t` when world coords are mistakenly passed.
-/

namespace StiffGIPC.MASIndexingAndPins

/-! ### 1. MAS Intra-Bank Upper-Triangle Indexing (`BANKSIZE = 16`, `136` slots) -/

/-- Exact formula from `MASPreconditioner.cu:2452`:
    `int index = BANKSIZE * bvRid - bvRid * (bvRid + 1) / 2 + bvCid;` -/
def masUpperIdx (r c : ℕ) : ℕ :=
  16 * r - r * (r + 1) / 2 + c

private theorem masUpperIdx_lt_fin :
    ∀ r c : Fin 16, r.val ≤ c.val → masUpperIdx r.val c.val < 136 := by
  decide

theorem masUpperIdx_lt (r c : ℕ) (hrc : r ≤ c) (hc : c < 16) :
    masUpperIdx r c < 136 :=
  masUpperIdx_lt_fin ⟨r, lt_of_le_of_lt hrc hc⟩ ⟨c, hc⟩ hrc

/-- Row-monotonicity step: the last entry of row `r` is strictly less than the first entry of row `r+1`. -/
private theorem masUpperIdx_row_step :
    ∀ r : Fin 15, masUpperIdx r.val 15 < masUpperIdx (r.val + 1) (r.val + 1) := by
  decide

private theorem masUpperIdx_row_mono (r1 r2 : ℕ) (h12 : r1 < r2) (hr2 : r2 < 16) :
    masUpperIdx r1 15 < masUpperIdx r2 r2 := by
  induction r2 with
  | zero => omega
  | succ k ih =>
    have hk15 : k < 15 := by omega
    have hstep := masUpperIdx_row_step ⟨k, hk15⟩
    dsimp only at hstep
    by_cases h : r1 = k
    · subst h; exact hstep
    · have hlt : r1 < k := by omega
      have hprev := ih hlt (by omega)
      have hkk : masUpperIdx k k ≤ masUpperIdx k 15 := by
        unfold masUpperIdx; omega
      omega

theorem masUpperIdx_injective (r1 c1 r2 c2 : ℕ)
    (h1 : r1 ≤ c1) (hc1 : c1 < 16)
    (h2 : r2 ≤ c2) (hc2 : c2 < 16)
    (heq : masUpperIdx r1 c1 = masUpperIdx r2 c2) :
    r1 = r2 ∧ c1 = c2 := by
  rcases lt_trichotomy r1 r2 with hlt | heqr | hgt
  · have hbound : masUpperIdx r1 c1 ≤ masUpperIdx r1 15 := by unfold masUpperIdx; omega
    have hlow : masUpperIdx r2 r2 ≤ masUpperIdx r2 c2 := by unfold masUpperIdx; omega
    have hmono := masUpperIdx_row_mono r1 r2 hlt (by omega)
    omega
  · subst heqr
    refine ⟨rfl, ?_⟩
    unfold masUpperIdx at heq
    omega
  · have hbound : masUpperIdx r2 c2 ≤ masUpperIdx r2 15 := by unfold masUpperIdx; omega
    have hlow : masUpperIdx r1 r1 ≤ masUpperIdx r1 c1 := by unfold masUpperIdx; omega
    have hmono := masUpperIdx_row_mono r2 r1 hgt (by omega)
    omega

private theorem masUpperIdx_surjective_fin :
    ∀ k : Fin 136, ∃ r c : Fin 16, r.val ≤ c.val ∧ masUpperIdx r.val c.val = k.val := by
  decide

theorem masUpperIdx_surjective (k : ℕ) (hk : k < 136) :
    ∃ r c : ℕ, r ≤ c ∧ c < 16 ∧ masUpperIdx r c = k := by
  obtain ⟨r, c, hrc, heq⟩ := masUpperIdx_surjective_fin ⟨k, hk⟩
  exact ⟨r.val, c.val, hrc, c.isLt, heq⟩

/-- v0.9.4 intra-bank transpose branch (`MASPreconditioner.cu:2456`):
    whenever `vertCid < vertRid` inside the same bank (`c < r < 16`),
    swapping `(r, c) ↦ (c, r)` lands in a valid upper-triangle slot `< 136`
    and matches the canonical symmetric partner `(c, r)`. -/
theorem masUpperIdx_transpose_valid (r c : ℕ) (hcr : c < r) (hr : r < 16) :
    masUpperIdx c r < 136 ∧
    (∀ r' c', r' ≤ c' → c' < 16 → masUpperIdx r' c' = masUpperIdx c r → r' = c ∧ c' = r) := by
  refine ⟨masUpperIdx_lt c r (Nat.le_of_lt hcr) hr, ?_⟩
  intro r' c' hr'c' hc' heq
  exact masUpperIdx_injective r' c' c r hr'c' hc' (Nat.le_of_lt hcr) hr heq

/-! ### 2. Hybrid ABD-FEM Pin Rest-Pose Affine Transform Invariant (`sim_engine.cu:2189`) -/

/-- Exact pin evaluation `_apply_fem_pins`: `p = q_t + A * local_pos`. -/
def pinEval (qt : Fin 3 → ℝ) (A : Fin 3 → Fin 3 → ℝ) (lp : Fin 3 → ℝ) (i : Fin 3) : ℝ :=
  qt i + (A i 0 * lp 0 + A i 1 * lp 1 + A i 2 * lp 2)

/-- Identity 3×3 matrix (rest-pose affine state `A = I₃`). -/
def idMat3 (i j : Fin 3) : ℝ := if i = j then 1 else 0

/-- **Theorem**: At rest pose (`A = I₃`), passing COM-local coords `lp = fem_world - qt`
    reproduces `fem_world` with EXACT zero residual (`err = 0`). -/
theorem pin_rest_pose_zero_err (qt fw : Fin 3 → ℝ) (i : Fin 3) :
    pinEval qt idMat3 (fun k => fw k - qt k) i - fw i = 0 := by
  fin_cases i <;> simp [pinEval, idMat3]

/-- **Theorem**: At rest pose (`A = I₃`), mistakenly passing world coords `lp = fw`
    (the M6 benchmark bug fixed in v0.9.4!) shifts every pinned vertex by EXACTLY `+qt`
    (error norm² = `‖qt‖²`), independent of `fw`! -/
theorem pin_world_coord_bug_exact_err (qt fw : Fin 3 → ℝ) (i : Fin 3) :
    pinEval qt idMat3 fw i - fw i = qt i := by
  fin_cases i <;> simp [pinEval, idMat3]

theorem pin_world_coord_bug_sq_norm (qt fw : Fin 3 → ℝ) :
    (pinEval qt idMat3 fw 0 - fw 0) ^ 2 +
    (pinEval qt idMat3 fw 1 - fw 1) ^ 2 +
    (pinEval qt idMat3 fw 2 - fw 2) ^ 2 =
    qt 0 ^ 2 + qt 1 ^ 2 + qt 2 ^ 2 := by
  rw [pin_world_coord_bug_exact_err qt fw 0,
      pin_world_coord_bug_exact_err qt fw 1,
      pin_world_coord_bug_exact_err qt fw 2]

end StiffGIPC.MASIndexingAndPins
