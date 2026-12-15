import StiffGIPCProofs.GroundFriction
import StiffGIPCProofs.IPCBarrier
import StiffGIPCProofs.ABDOrthoSVD
import StiffGIPCProofs.FEMStructured
import StiffGIPCProofs.MASIndexingAndPins

/-!
# Stiff-GIPC Formal Verification Master Suite (Lean 4 + Mathlib)

Imports all 5 formal verification modules covering the mathematical core of
Stiff-GIPC (`v0.9.0 → v0.9.4`) and audits axioms of headline theorems to prove
zero `sorryAx` and zero custom axioms.
-/

-- Axiom audit (every theorem depends ONLY on Lean's standard axioms: propext, Classical.choice, Quot.sound)
#print axioms StiffGIPC.GroundFriction.hasDerivAt_E_inner_C1
#print axioms StiffGIPC.GroundFriction.hasDerivAt_f1_C1
#print axioms StiffGIPC.GroundFriction.E_C1_continuous_at_eps
#print axioms StiffGIPC.GroundFriction.projH_continuous_on_circle
#print axioms StiffGIPC.GroundFriction.projH_inner_is_exact_hessian_00
#print axioms StiffGIPC.GroundFriction.projH_inner_is_exact_hessian_01
#print axioms StiffGIPC.GroundFriction.projH_inner_psd
#print axioms StiffGIPC.GroundFriction.projH_outer_psd
#print axioms StiffGIPC.GroundFriction.lifted_H3_psd
#print axioms StiffGIPC.GroundFriction.lifted_H3_normal_null

#print axioms StiffGIPC.IPCBarrier.hasDerivAt_barrier_x
#print axioms StiffGIPC.IPCBarrier.hasDerivAt_gb_x
#print axioms StiffGIPC.IPCBarrier.hasDerivAt_barrier_dist
#print axioms StiffGIPC.IPCBarrier.hasDerivAt_barrier_dist_second
#print axioms StiffGIPC.IPCBarrier.barrier_pos
#print axioms StiffGIPC.IPCBarrier.gb_neg
#print axioms StiffGIPC.IPCBarrier.Hb_pos
#print axioms StiffGIPC.IPCBarrier.param_dist_pos
#print axioms StiffGIPC.IPCBarrier.gap_crush_Hb_lower_bound
#print axioms StiffGIPC.IPCBarrier.gap_guard_floor_in_corridor

#print axioms StiffGIPC.ABDOrthoSVD.shapeEnergy_eq_frobSq
#print axioms StiffGIPC.ABDOrthoSVD.shapeEnergy_eq_zero_iff_ortho
#print axioms StiffGIPC.ABDOrthoSVD.shapeEnergy_taylor_grad_and_hess
#print axioms StiffGIPC.ABDOrthoSVD.ortho_hessian_diag_spectral_decomposition
#print axioms StiffGIPC.ABDOrthoSVD.make_pd_ortho_shape_psd
#print axioms StiffGIPC.ABDOrthoSVD.ortho_preserves_sqNorm

#print axioms StiffGIPC.FEMStructured.Dc_sum_zero
#print axioms StiffGIPC.FEMStructured.defGrad_eq_Dc_sum
#print axioms StiffGIPC.FEMStructured.structured_hessian_eq_dense_PFPX
#print axioms StiffGIPC.FEMStructured.structured_hessian_preserves_psd
#print axioms StiffGIPC.FEMStructured.snh1_rest_stress_zero
#print axioms StiffGIPC.FEMStructured.snh1_taylor_first_deriv

#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_lt
#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_injective
#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_surjective
#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_transpose_valid
#print axioms StiffGIPC.MASIndexingAndPins.pin_rest_pose_zero_err
#print axioms StiffGIPC.MASIndexingAndPins.pin_world_coord_bug_exact_err
