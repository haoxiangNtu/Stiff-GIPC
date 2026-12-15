import StiffGIPCProofs.GroundFriction
import StiffGIPCProofs.IPCBarrier
import StiffGIPCProofs.ABDOrthoSVD
import StiffGIPCProofs.FEMStructured
import StiffGIPCProofs.MASIndexingAndPins
import StiffGIPCProofs.SolverAndPreconditioners
import StiffGIPCProofs.CollisionAndLineSearch
import StiffGIPCProofs.ClothJointsAndMPM

/-!
# Stiff-GIPC Complete Formal Verification Master Suite (Lean 4 + Mathlib)

Imports all 8 formal verification modules covering the mathematical core of
Stiff-GIPC (`v0.8.5.5 → v0.9.4`, both acceleration operators and core physics
formulations) and audits axioms of headline theorems to prove zero `sorryAx`
and zero custom axioms.
-/

-- 1. Ground Friction (C1/C2 cubic clamping, analytical PSD 2x2 Hessian, 3x3 lift)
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

-- 2. IPC Log-Barrier, Ground Chain Hessian Strict Convexity & Gap-Guard Kappa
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

-- 3. ABD Orthogonal Shape Energy & Analytical 9x9 SVD Spectral PSD Projection
#print axioms StiffGIPC.ABDOrthoSVD.shapeEnergy_eq_frobSq
#print axioms StiffGIPC.ABDOrthoSVD.shapeEnergy_eq_zero_iff_ortho
#print axioms StiffGIPC.ABDOrthoSVD.shapeEnergy_taylor_grad_and_hess
#print axioms StiffGIPC.ABDOrthoSVD.ortho_hessian_diag_spectral_decomposition
#print axioms StiffGIPC.ABDOrthoSVD.make_pd_ortho_shape_psd
#print axioms StiffGIPC.ABDOrthoSVD.ortho_preserves_sqNorm

-- 4. PR #515 Structured dF/dx Tet FEM Assembly & USE_SNK1 Stable Neo-Hookean
#print axioms StiffGIPC.FEMStructured.Dc_sum_zero
#print axioms StiffGIPC.FEMStructured.defGrad_eq_Dc_sum
#print axioms StiffGIPC.FEMStructured.structured_hessian_eq_dense_PFPX
#print axioms StiffGIPC.FEMStructured.structured_hessian_preserves_psd
#print axioms StiffGIPC.FEMStructured.snh1_rest_stress_zero
#print axioms StiffGIPC.FEMStructured.snh1_taylor_first_deriv

-- 5. MAS Intra-Bank Upper-Triangle Bijection & FEM Pin COM-Local Consistency
#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_lt
#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_injective
#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_surjective
#print axioms StiffGIPC.MASIndexingAndPins.masUpperIdx_transpose_valid
#print axioms StiffGIPC.MASIndexingAndPins.pin_rest_pose_zero_err
#print axioms StiffGIPC.MASIndexingAndPins.pin_world_coord_bug_exact_err

-- 6. Solver, Preconditioner & Batched Acceleration (PCG, Sweep48, MAS, Schur, B-IPC)
#print axioms StiffGIPC.SolverAndPreconditioners.quadEnergy_line
#print axioms StiffGIPC.SolverAndPreconditioners.pcg_step_energy_decrease
#print axioms StiffGIPC.SolverAndPreconditioners.pcg_new_residual_ortho_p
#print axioms StiffGIPC.SolverAndPreconditioners.pcg_beta_A_conjugacy
#print axioms StiffGIPC.SolverAndPreconditioners.pcg_fp32_restart_guard_safe
#print axioms StiffGIPC.SolverAndPreconditioners.sweep48_upper_tri
#print axioms StiffGIPC.SolverAndPreconditioners.sweep48_total_slots
#print axioms StiffGIPC.SolverAndPreconditioners.sweep48_injective
#print axioms StiffGIPC.SolverAndPreconditioners.sweep48_surjective
#print axioms StiffGIPC.SolverAndPreconditioners.goodnightSweep_preserves_symm
#print axioms StiffGIPC.SolverAndPreconditioners.goodnight_block_sweep_produces_neg_inv
#print axioms StiffGIPC.SolverAndPreconditioners.galerkin_preserves_symm
#print axioms StiffGIPC.SolverAndPreconditioners.galerkin_preserves_psd
#print axioms StiffGIPC.SolverAndPreconditioners.galerkin_preserves_spd
#print axioms StiffGIPC.SolverAndPreconditioners.mas_additive_schwarz_spd
#print axioms StiffGIPC.SolverAndPreconditioners.schur_complement_symm_spd
#print axioms StiffGIPC.SolverAndPreconditioners.tree_block_schur_solve_exact
#print axioms StiffGIPC.SolverAndPreconditioners.bidx_injective
#print axioms StiffGIPC.SolverAndPreconditioners.bidx_distinct_envs_disjoint
#print axioms StiffGIPC.SolverAndPreconditioners.binned_combine_exact_sum

-- 7. Collision Detection, PR #513 Lower Bounds, Mollifier, Self-Friction & CCD
#print axioms StiffGIPC.CollisionAndLineSearch.point_triangle_lower_bound_exact
#print axioms StiffGIPC.CollisionAndLineSearch.edge_edge_lower_bound_exact
#print axioms StiffGIPC.CollisionAndLineSearch.clearly_farther_no_false_cull
#print axioms StiffGIPC.CollisionAndLineSearch.superset_filter_exact
#print axioms StiffGIPC.CollisionAndLineSearch.hasDerivAt_mollifier
#print axioms StiffGIPC.CollisionAndLineSearch.hasDerivAt_mollifier_second
#print axioms StiffGIPC.CollisionAndLineSearch.mollifier_bounds_and_monotone
#print axioms StiffGIPC.CollisionAndLineSearch.mollifier_barrier_deriv_I1
#print axioms StiffGIPC.CollisionAndLineSearch.self_friction_lifted_psd_and_translation_null
#print axioms StiffGIPC.CollisionAndLineSearch.implicit_euler_inertia_strict_convex
#print axioms StiffGIPC.CollisionAndLineSearch.ccd_step_strictly_penetration_free

-- 8. Cloth Membrane/Bending, SNH2/ARAP, URDF Joints/PD & MPM Liquid Conservation
#print axioms StiffGIPC.ClothJointsAndMPM.bw_energy_nonneg
#print axioms StiffGIPC.ClothJointsAndMPM.bw_rest_zero_energy
#print axioms StiffGIPC.ClothJointsAndMPM.bw_rotation_invariant
#print axioms StiffGIPC.ClothJointsAndMPM.bw_stretch_cubic_deriv_matches_cuda
#print axioms StiffGIPC.ClothJointsAndMPM.quad_bending_K_sum_zero
#print axioms StiffGIPC.ClothJointsAndMPM.quad_bending_Q_symm_psd
#print axioms StiffGIPC.ClothJointsAndMPM.snh2_rest_zero_energy_and_stress
#print axioms StiffGIPC.ClothJointsAndMPM.arap3d_properties
#print axioms StiffGIPC.ClothJointsAndMPM.fixed_joint_three_axes_lock_rotation
#print axioms StiffGIPC.ClothJointsAndMPM.joint_constraint_hessian_psd
#print axioms StiffGIPC.ClothJointsAndMPM.revolute_drive_breaks_pi_degeneracy
#print axioms StiffGIPC.ClothJointsAndMPM.revolute_drive_90deg_grad_identity
#print axioms StiffGIPC.ClothJointsAndMPM.variational_pd_exact_gradient_equivalence
#print axioms StiffGIPC.ClothJointsAndMPM.quad_bspline_conservation
#print axioms StiffGIPC.ClothJointsAndMPM.p2g_3d_mass_and_apic_momentum_conservation
#print axioms StiffGIPC.ClothJointsAndMPM.ug_psi_barrier_exact_derivs_and_strict_convex
#print axioms StiffGIPC.ClothJointsAndMPM.hourglass_orthogonal_to_affine
#print axioms StiffGIPC.ClothJointsAndMPM.hourglass_mutually_orthogonal
