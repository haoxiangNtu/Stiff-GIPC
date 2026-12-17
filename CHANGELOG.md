# Changelog

All notable changes to **stiff-physics** are documented here. This project
follows the spirit of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [0.9.8] — 2026-12-18

Lean-4 verified variational multi-dipole permanent magnet simulation (`SimEngine` + B-IPC `BatchedEngine` per-env GPU domain randomization), native 2D plane-stress `NeoHookeanShell` membrane constitutive parity, small-mesh outer-Newton host-bubble reduction, and a complete **Unitree G1 + 20-DOF Articulated Wuji Dexterous Hand AirPods Pro 2 Magnetic Docking** physics demo & B-IPC PPO RL suite — backed by **248 machine-checked Lean 4 + Mathlib theorems/lemmas across 12 modules (`0 sorry`, standard axioms only)**.

### Permanent Magnetics Engine (Single-Env `SimEngine` & Native B-IPC `BatchedEngine`)
- **Variational Multi-Dipole Permanent Magnet System (`StiffGIPC/magnetics/magnetic_dipole_system.{cuh,cu}`, `StiffGIPC/abd_system/`, `StiffGIPC/sim_engine.{h,cu}`, `StiffGIPC/batched/batched_ipc.{h,cu}`, `bindings/pystiffgipc.cu`, `stiff_physics/{engine,batched}.py`):**
  - Implements regularized exact dipole-dipole potential `U(r, m_i, m_j)` with analytical gradient, `9×9` symmetric Hessian with SPD eigenvalue clamping (`H₉⁺`), exact `24×24` ABD affine-kinematics pullback (both movable-fixed and movable-movable cross-body Hessian coupling), exact linear & angular momentum conservation, and `C²` quintic smooth cutoff `[cutoff_on, cutoff_off]` integrated inside Newton's method and CCD line-search energy evaluation.
  - Added public Python APIs on `Engine` & `BatchedEngine`: `Config(magnetic_regularization=..., magnetic_cutoff_on=..., magnetic_cutoff_off=...)`, `add_magnetic_dipoles`, `add_permanent_magnet_box` (2×2×2 Gauss-Legendre cuboid quadrature matching analytical dipole & 3×3 quadrupole moments), `add_permanent_magnet_cylinder` (8-point exact-moment cylindrical quadrature), `set_magnetic_scale`, `get_magnetic_wrench` / `get_magnetic_energy`, and zero-copy GPU per-environment magnetic domain randomization `BatchedEngine.set_env_magnet_scales` / `get_magnetic_wrenches`.
  - Validated in `examples/test_magnetic_airpods_docking.py`: finite-difference energy/force/torque exactness, momentum conservation, Akoun & Yonnet (1984) 64-term analytical cuboid force comparison, dual-well attraction vs reversed-polarity rejection, movable-movable cross-Hessian snap-together (0 penetration), and `B=1..512` B-IPC 0-ULP bit-identical determinism & GPU DR.

### Constitutive Parity & Small-Mesh Outer-Newton Acceleration
- **Native 2D Plane-Stress `NeoHookeanShell` Membrane Model (`StiffGIPC/femEnergy.{cuh,cu}`, `StiffGIPC/GIPC.{cuh,cu}`, `StiffGIPC/sim_engine.{h,cu}`, `bindings/pystiffgipc.cu`, `stiff_physics/engine.py`):**
  - Added runtime switch `Config(membrane_model="neohookean", cloth_poisson_rate=...)` (default `"baraff_witkin"` preserves full backward compatibility) implementing the exact SVD-free `3×2` plane-stress Neo-Hookean shell energy, first Piola stress, and analytically PSD-projected `9×9` Hessian matching `libuipc` `NeoHookeanShell` term-for-term, with `(membrane_model, cloth_poisson_rate)` encoded in `FixedEnergyGraphKey`.
- **Outer-Newton Small-Mesh Dispatch & Host-Roundtrip Reduction (`StiffGIPC/GIPC.cu`, `StiffGIPC/linear_system/solver/pcg_solver.cu`):**
  - Fused block-partitioned `max/min` reductions and zero-pair / within-2-CFL host-CCD finalize fast paths to trim per-Newton-step CPU launch bubbles on small/medium meshes (verified in `examples/test_neohookean_shell_and_outer_newton.py`).

### Unitree G1 + 20-DOF Wuji Hand AirPods Pro 2 Demo & B-IPC RL Suite
- **Full-Hand Zero-Penetration Magnetic Docking Suite (`examples/g1_wuji_airpods_assets.py`, `examples/demo_g1_wuji_airpods_docking.py`, `examples/train_g1_wuji_airpods_rl.py`):**
  - Unified 28-link / 27-revolute-DOF **Unitree G1 right arm + 20-DOF Wuji dexterous right hand** interacting with an analytically watertight **rounded-pebble AirPods Pro 2 dual-well charging case**, **physical open curved dome lid (Fixed ABD #29)**, and **5.4 g AirPods Pro right earbud** (`31 ABD bodies <= 40` hitting exact sparse tree-Schur preconditioning; all 21 hand bodies across all 5 fingers have full `shrink=1.00` C2 zero-penetration IPC collision with case base, open lid, earbud, and table).
  - Real silicone-fingertip IPC tripod pinch-grasp demos (no fake welds): Magnets ON (`0.16 mm / 0.03° / -11.71 mJ`, `min_dist=+0.163 mm`) vs Magnets OFF (`72.5°` unseated under bit-identical commands); Right Well `+Br` lock-in (`0.53 mm / 0.05°`) vs Wrong Left Well `-Br` magnetic repulsion (`77.9°` rejection, `min_dist=+0.241 mm`).
  - End-to-end GPU zero-copy DLPack B-IPC PPO training (`B=128`, randomized `Δx, Δy ∈ [-22, +22] mm`, `Δyaw ∈ [-35°, +35°]`, per-env magnetic DR `scale ∈ [0.75, 1.25]`): improves 128-unseen-world docking from **`0.0%` (untrained baseline) → `64.8%` (83/128)** with **`100.0%` lift**, **`0.65 mm` median XY error (`5.06 mm` mean)**, **`9.67°` mean tilt**, **`+0.100 mm` global IPC min_dist (0 penetration)**, and **`0` quarantined environments**.

### Formal Verification (Lean 4 + Mathlib)
- **Two New Proof Modules (`verification/lean/StiffGIPCProofs/V098NeoHookeanAndMagnetics.lean`, `V098MagneticDipoleSystem.lean`, `StiffGIPCProofs.lean`):**
  - Expanded the machine-checked formal proof suite to **12 modules / 248 theorems & lemmas (`lake build` 0 errors, `0 sorry`, standard Lean axioms only)** verifying 2D `NeoHookeanShell` exact derivatives, SVD-free stress identity, rest Hessian spectrum, `9×9` PSD & translation invariance, outer-Newton reduction/CCD-finalize equivalence, 8-point box & cylinder magnetic quadrature exact moments, dipole-pair symmetry & linear/angular momentum conservation, exact `q24` ABD virtual-work wrench, SPD-clamped Newton strict descent, `C²` quintic cutoff, and B-IPC per-env scaling invariance.

## [0.9.7] — 2026-12-17

Three accuracy-preserving solver & constitutive optimizations closing the final narrow-scene runtime gaps against `libuipc@40d9d4b1` — verified across 8× NVIDIA H20 (`sm_90`, CUDA 13.1) and RTX 4090 D (`sm_89`, CUDA 12.8) with **zero accuracy degradation** (`0` penetrations, `0` inverted tets, `18 µm–1.77 mm` 300–500-step CoM drift vs `v0.9.6`), lifting the 20-scene full-horizon (`180–500` step) win rate vs strictly 1:1 boundary-aligned `libuipc_aligned` from `14 / 20 (70%)` to **`17 / 20 (85%)`** (plus `D01`, `D01b`, `D02b` nonlinear dihedral cloth wins), **24 / 24 unit tests passing**, and **205 machine-checked Lean 4 + Mathlib theorems/lemmas across 10 modules (`0 sorry`)**.

### Performance, Constitutive Assembly & Contact Conditioning
- **Precomputed Dihedral Bending Rest Constants & Zero-Stack-Spill `9×9` Orthonormal Helmert SMEM Jacobi SPD Projection (`StiffGIPC/device_fem_data.cuh`, `StiffGIPC/device_fem_data.cu`, `StiffGIPC/femEnergy.cuh`, `StiffGIPC/femEnergy.cu`, `StiffGIPC/sim_engine.cu`):**
  - Precomputes static per-hinge `(rest_theta, rest_len, l0_sq_over_area)` once at `SimEngine::finalize()` (`PrepareDihedralRestInfo` -> `d_hinge_rest_info`), eliminating redundant rest-mesh cross-products, square roots, and `atan2` calls inside every Newton iteration.
  - Replaced `Eigen::SelfAdjointEigenSolver<Matrix<double, 12, 12>>` (`255` registers, `7,640 B/thread` local-memory stack spill) in `_calculate_bending_gradient_hessian` with an exact `|dth| <= 1e-13` rank-1 PSD shortcut (`2 · scale_w · g · gᵀ`) and direct assembly into the translation-invariant `9×9` orthonormal Helmert subspace `M₉ = (U₄ᵀ ⊗ I₃) M₁₂ (U₄ ⊗ I₃)` solved via a packed 45-double cyclic Jacobi eigensolver in `31.5 KB` static `__shared__` memory (`threadNum = 32`). Per-thread local stack frame reduced by **91.1%** (`7,640 B → 680 B`), accelerating nonlinear dihedral cloth scenes by **`1.27×–1.67×` mean** and up to **`2.45×` median** on H20 (`D01` `10.98 → 8.65 ms/f`, overtaking `libuipc_aligned` `11.00 ms/f` by **`1.27×`**; `D01b` `13.17 → 9.56 ms/f`; `D02b` `29.04 → 21.53 ms/f`; `D05` `5.80 → 4.10 ms/f` with `0.018 mm` CoM drift).
- **Per-Body / Per-Pair Contact Barrier Stiffness Table (`contact_tabular` Parity) & 2D Codimensional Shell Heterogeneous Mass-Adaptive `κ_b` (`StiffGIPC/sim_engine.h`, `StiffGIPC/sim_engine.cu`, `StiffGIPC/GIPC.cuh`, `StiffGIPC/GIPC.cu`, `bindings/pystiffgipc.cu`, `stiff_physics/engine.py`):**
  - Added public C++ & Python contact stiffness APIs: `Config(per_body_kappa=True)`, `engine.set_body_contact_stiffness(body_offset, kappa_scale, ground_kappa_scale=None)`, and `engine.set_pair_contact_stiffness(body_a, body_b, kappa_scale)`.
  - Uses a cached 48-byte `__constant__ BodyKappaConstDesc` with series-compliance pair composition `Φ(a, b) = min(s_a, s_b)` (explicit `pair_table` override takes precedence) wired identically across all 12 contact energy, fused line-search trial energy (`runFusedLsTrial`), gradient, Hessian, lagged friction normal-force `λ`, and force-export kernels for exact variational line-search consistency.
  - Scoped automatic heterogeneous mass-adaptive scaling (`role = 2`, floor `s_min = 0.02`, with end-of-frame `_checkFemContactGapCrush_k` self-healing floor) strictly to 2D codimensional cloth/shell bodies coexisting with stiffer ABD bodies (preserving full 3D tetrahedral soft-gripper pinch stiffness), cutting `case_17_table_cloth.py` (`L12`, `10.2k` verts) PCG iterations by `12%–20%` (`71.62 → 63.53 ms/f` on H20, `95.17 → 76.62 ms/f` on RTX 4090 D, `0.32–0.62 mm` CoM drift).
- **Zero-Sync Device-Driven BCOO Conversion, Contiguous FEM Suffix MAS Slice & Static-MAS / Fixed-FEM Assembly CUDA Graphs (`StiffGIPC/linear_system/utils/converter.cu`, `StiffGIPC/linear_system/linear_system/global_matrix.h`, `StiffGIPC/MASPreconditioner.cu`, `StiffGIPC/linear_system/preconditioner/fem_mas_preconditioner.cu`, `StiffGIPC/linear_system/linear_system/global_linear_system.cu`, `StiffGIPC/linear_system/solver/pcg_solver.cu`, `StiffGIPC/GIPC.cu`):**
  - Appended single-thread `_conv_finalize_copy_and_cut_k` to `Converter::_convert_segmented_fast`, writing `*d_unique_key_number` and `*d_fem_bcoo_start = lower_bound(sorted_rows, fem_block_offset)` directly on device.
  - Exploits upper-triangular BCOO row ordering (`row <= col`) so the contiguous suffix `[d_fem_bcoo_start, d_unique_key_number)` equals the exact FEM×FEM submatrix, eliminating **both mid-Newton host `cudaEventSynchronize` readbacks** and the **3-kernel CUB `DeviceSelect::Flagged` filter/copy pass** (`MASPreconditioner::setPreconditioner_bcoo_dev`).
  - Captured static-topology MAS assembly (`m_mas_asm_graph_exec`) and fixed-slot FEM + Bending + SoftConstraint assembly (`m_fem_hess_graph_exec` with 16-byte device-HBM offset array `m_d_fem_asm_offsets`) into reusable CUDA Graphs and refined cooperative PCG structural grid sizing, flipping `L06` (`2.44 ms` vs `uA 3.34 ms`, **`1.37×`**, `2.09×` median), `L07` (`11.65 ms` vs `uA 12.44 ms`, **`1.07×`**), and `L09` (`36.69 ms` vs `uA 43.76 ms`, **`1.19×`**) to wins on H20.

### Formal Verification & Regression Tests
- **Lean 4 + Mathlib Formal Proofs (`verification/lean/StiffGIPCProofs/V097NarrowGapOptimizations.lean`, `StiffGIPCProofs.lean`):**
  - Added 10th proof module `V097NarrowGapOptimizations.lean` with **16 new machine-checked theorems** (`205` total theorems/lemmas across 10 modules, `lake build` 0 errors, `0 sorry`, standard Lean axioms only; `upper_bcoo_fem_submatrix_iff_row_ge` proved constructively with zero axioms) covering `9×9` Helmert orthonormal isometric spectrum preservation & SPD projection equivalence, `dθ = 0` exact rank-1 PSD reduction, precomputed hinge constant equivalence, `contact_tabular` scaled barrier variational energy/gradient/Hessian/friction-`λ` consistency & self-healing floor monotonicity, and upper-triangular BCOO contiguous FEM suffix exactness.
- **Regression Suite (`examples/test_contact_tabular_and_narrow_opts.py`):**
  - Added permanent unit & equivalence gate verifying `contact_tabular` unit-scale invariance (`< 3e-4 mm`), pair-order symmetry (`< 1e-14 mm`), softer-pair compliance, and picometer-scale equivalence (`RMSE < 3e-5 mm`) of precomputed dihedral + `9×9` Helmert SMEM EVD + zero-sync BCOO + MAS/FEM CUDA Graphs.

## [0.9.6] — 2026-12-16

Runtime nonlinear Discrete-Shell dihedral cloth bending (`Config(bending_model="dihedral")`) + full-horizon (`300–500` step) 1:1 boundary-condition-aligned validation & Lean 4 formal verification expansion (**189 theorems/lemmas across 9 modules, 0 `sorry`**).

### Cloth Constitutive Models & Runtime Controls
- **Runtime Nonlinear Discrete-Shell Dihedral Bending (`StiffGIPC/GIPC.cu`, `StiffGIPC/GIPC.cuh`, `StiffGIPC/sim_engine.h`, `StiffGIPC/sim_engine.cu`, `StiffGIPC/batched/batched_ipc.cu`, `bindings/pystiffgipc.cu`, `stiff_physics/engine.py`):**
  - Added runtime switch `Config(bending_model="dihedral")` (`use_dihedral_bending=True` or `STIFF_DIHEDRAL_BENDING=1`; default `"quadratic"` / `False` preserves bit-identical `v0.9.5` constant-Hessian `Q ⊗ I₃` speed and trajectories) across both single-world `Engine` (`SimEngine`) and native B-IPC `BatchedEngine`.
  - Eliminates non-`SO(3)`-invariant linearized quadratic-bending origami creases under large (`>45°–90°`) cloth folds and draping (reducing 300-step `recipe_towel_scramble.py` trajectory RMSE vs `libuipc` `DiscreteShellBending` by **41%**, from `16.89 mm` to `9.94 mm`, and smoothing `case_15_xarm_gripper_soft_cube.py` cloth corners to `4.07 mm` RMSE / `0.40 mm` ΔCoM).
  - Un-gated runtime `bend_phys_scale` (`GIPC_BEND_PHYS`) discrete-shells area-weighted hinge scaling (`s · |e|² / A_e`) and automatic dihedral activation when shell hinge plasticity (`bend_yield_angle > 0`) is enabled, without requiring a separate `GIPC_QUADRATIC_BENDING=OFF` recompile.
  - Encoded `(use_dihedral_bending, bend_phys_scale)` into `FixedEnergyGraphKey` (`counts[10]`, `params[12]`) to isolate cached line-search and fixed-energy CUDA Graphs across bending models.

### Formal Verification & Full-Horizon (`300–500` Step) Validation
- **Lean 4 + Mathlib Formal Proofs (`verification/lean/StiffGIPCProofs/V095AccelerationsAndAudit.lean`, `StiffGIPCProofs.lean`):**
  - Added `dihedral_bending_nonneg_and_uipc_match` (global non-negativity, plastic-offset rest-angle zero, and exact algebraic equivalence with `libuipc` `DiscreteShellBending` under `κ_e = k_b · h_bar`) and `runtime_bending_graph_key_injective` (injective CUDA Graph cache-key separation), expanding the formal verification suite to **189 machine-checked theorems/lemmas (`0 sorry`)**.
- **Full-Horizon (`300–500` Step) 1:1 BC-Aligned Audit on 8× NVIDIA H20 (`sm_90`):**
  - Verified **20 / 20 full-horizon (`180–500` step) multi-second episodes** (`L01–L18`, `E29` 180f, `E30` 300f) with **100% PASS** and zero physical defects (`0.00 mm` ground penetration, `0` inverted tets, `0` cloth self-intersections), plus Fix 12 (`kappa_abd = 1e8 Pa`) confirming `0.011 mm` final rigid-impact alignment on `E01`.

## [0.9.5] — 2026-12-16

Full NVIDIA `libuipc@40d9d4b1` PR #512–#517 parity + outer-loop CUDA Graph, Verlet-cache collision, direct small-ABD Cholesky, and open-mesh ABD inertia correctness release — winning **7 / 7 on `M1..M7`** and **30 / 31 (`96.8%`, `2.56×` geomean) vs strictly 1:1 boundary-condition-aligned `libuipc@40d9d4b1`** (**27 / 31 · `1.64×` geomean** vs `libuipc_default`) on NVIDIA H20 (`sm_90`), with **31 / 31 zero physical defects** (`0.00 mm` ground penetration, `0` inverted tets, `0` cloth self-intersections), **23 / 23 unit tests passing**, **18 / 18 long-horizon (120–200 step) trajectories passing (`1.62×–20.51×` vs `v0.8.5.5`)**, and **9 Lean 4 + Mathlib formal verification modules (187 theorems/lemmas, 0 `sorry`)**.

### Performance & Solver Architecture
- **Outer-Loop Line-Search Fixed-Energy CUDA Graph, `E0` Reuse & Dual-Stream Overlap (`StiffGIPC/GIPC.cu`, `StiffGIPC/linear_system/linear_system/global_linear_system.cu`):**
  - Captured fixed-topology line-search energy evaluations (kinetic, FEM, cloth, ABD, joint) into reusable CUDA Graphs overlapped on dual streams with `filterCPFromSuperset`, reused accepted trial energies across Newton iterations, skipped unused energy evaluations on converged semi-implicit `alpha = 1` exits, and deferred DCD snapshot copies until step acceptance.
  - Added single-pass fused `initKappa` dot + squared-norm reduction (`_reduct_kappa_dot_sqn_k`).
- **Swept-AABB ACCD TOI Early-Out, Stored-Pair Verlet Cache & Cross-Newton Candidate Reuse (`StiffGIPC/GIPC.cu`, `StiffGIPC/mlbvh.cu`, `StiffGIPC/ACCD.cu`):**
  - Added Minkowski-padded stored-pair Verlet cache (`buildFullCPWithVerletCache`), cross-Newton / cross-frame swept candidate superset reuse with fast host CFL skip, swept Euclidean distance triangle-inequality lower bound (`STIFF_SWEPT_LB`), swept-AABB ACCD TOI early-out, warp-ballot compact emission, and Lipschitz iter-0 ACCD early exit.
- **Structured 2D Cloth Shell `B ⊗ I₃`, Analytical Baraff-Witkin Shear PSD & Quad Bending `Q ⊗ I₃` (`StiffGIPC/femEnergy.cu`):**
  - Replaced dense `9×9` / `12×12` cloth membrane and quad-bending Hessian assembly with register-only Kronecker-structured `B ⊗ I₃` / `Q ⊗ I₃` contractions and analytical Baraff-Witkin shear PSD projection.
- **Direct Small-ABD Cholesky, Static MAS Coarsening, Warp-Segmented BCOO & 1-Block/SM Cooperative PCG (`StiffGIPC/MASPreconditioner.cu`, `StiffGIPC/linear_system/utils/converter.cu`, `StiffGIPC/linear_system/solver/pcg_solver.cu`, `StiffGIPC/abd_system/`):**
  - Added direct single-block right-looking Cholesky solver for ultra-light pure-ABD systems (`E02` accelerated to `3.22 ms/f`, `2.04×` faster than `libuipc`), warp-cooperative head-segmented BCOO reduction (`_conv_warp_seg_reduce_k`), device-side chunked exclusive scan (`_mas_scan_int_k`), static contact-augmented MAS hierarchy reuse, `1 block/SM` grid-stride cooperative PCG tuning, and geometric-growth `TempBuffer` amortization (`muda/tools/temp_buffer.h`).
- **CUDA 13.1 Compatibility (`StiffGIPC/muda/src/muda/buffer/graph_{var,buffer,buffer_2d,buffer_3d}_view.h`):**
  - Explicit `ComputeGraphVar<VarView<T>>&` `operator=` return types for simultaneous CUDA 12.x and CUDA 13.1 compatibility.

### Bug Fixes, Thread Hygiene & Examples
- **Open / Non-Manifold ABD Surface-Mesh Inertia Fix (`StiffGIPC/abd_system/abd_trimesh_utils.h`, `StiffGIPC/abd_system/abd_system.cu`):**
  - Evaluated Divergence-theorem surface-mesh volume and dyadic mass integrals in vertex-centroid-shifted coordinates (`p' = p - c0`) — algebraically identical for all closed meshes while eliminating `O(|c0|³)` cancellation and making open/non-manifold URDF meshes translation-invariant.
  - Unified vertex-mass, mass-center, and body-override passes through `compute_trimesh_centered_moments()`, replacing the old zero-eigenvalue PSD clamp (which created singular `M_mat` and `NaN` in `M_mat.inverse()`, freezing `E14`) with a winding-independent area-weighted surface fallback and strict positive eigenvalue floor (`eig_floor > 0`).
  - Fixes `E14` (`case_27_mobile_s1_obb_except_gripper.py`): robot arms now match `libuipc` to **`0.126 mm`** and the T-shirt drops naturally to `y = -0.500` (`15.23 mm` overall RMSE, `0.00 mm` ground penetration, `0` cloth self-intersections, `52.35 ms/f` = **`1.79×`** faster than `libuipc_aligned` / **`2.05×`** faster than `libuipc_default`).
- **Host Multi-GPU Thread Hygiene (`stiff_physics/__init__.py`, `stiff_physics/utils.py`, `CLAUDE.md`):**
  - Automatically defaults `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` to `1` on import (and caps already-loaded OpenBLAS/MKL/OpenMP thread pools on Linux) to prevent 200–300 ms host futex stalls under multi-GPU concurrency (opt out via `STIFF_PRESERVE_HOST_THREADS=1`).
- **Example MAS Defaults (`examples/duck_grasp_multienv.py`, `examples/umi_finray_lib.py`, `examples/case_27_mobile_s1_softgripper_cup.py`):**
  - Unified `E16`, `E18`, and `E20` defaults to `preconditioner_type=1` (MAS), lifting `E16` to `3.12 ms/f` (`1.15×` vs `libuipc`) and `E20` to `48.37 ms/f` (`4.79×` vs `libuipc_aligned`, `2.01×` vs `libuipc_default`).

### Formal Verification (`verification/lean/`)
- Added `verification/lean/StiffGIPCProofs/V095AccelerationsAndAudit.lean` (56 machine-checked theorems/lemmas, total **9 modules / 187 theorems & lemmas / 0 `sorry`** verified with Lean 4 + Mathlib under standard axioms only), covering every `v0.9.5` CUDA acceleration invariant plus closed-surface centroid-shift volume invariance (`trimesh_centroid_shift_volume_exact`) and centered 12×12 ABD mass strict positive-definiteness (`abd_centered_mass12_strict_spd`).

## [0.9.4] — 2026-12-15

Solver-quality, contact-conditioning, and launch-overhead release targeting the remaining `M1..M7` and `E01..E31` performance gaps against public `libuipc 40d9d4b1` — delivering **1.63× geomean speedup over 0.9.3 on `M1..M7`** at strict default `absolute_epsv = 1e-4` (with `M2_semi` `1.71×`, `M3_semi` `1.39×` mean / `1.65×` median, `M4_full` `2.50×`, `M4_semi` `2.20×`, `M5_semi` `2.27×`, `M6_full` `1.74×`), beating `libuipc` on **`M4_full` (`2.30×`), `M5_semi` (`1.29×`), `M7_semi` (`1.19×` mean / `1.85×` median)** and matching `M3_semi` median (`15.82` vs `15.09 ms`) under `libuipc`-aligned `epsv`, **31/31 PASS · 31/31 zero physical defects** on the flagship public suite (`B_URDF` `8.01×`, `D_Cloth` `3.32×`, `C_Soft` `1.42×` vs `libuipc` aligned), **`0.00e+00 m` static ground-friction drift**, and **`BatchedEngine B = 4,096` boosted to `8,627.0 env-steps/s` (`+3.3%`, `-10%` PCG iterations)** with all `C1 / C2 / C3` B-IPC gates passed.

### Performance & Numerical Conditioning
- **Smooth `C²` Cubic Ground Friction with Exact Analytical PSD `2×2` Tangent Hessian (`StiffGIPC/GIPC.cu`, `StiffGIPC/batched/batched_ipc.cu`):**
  - Upgraded ground friction energy, gradient, and Hessian in both single-world `SimEngine` and multi-world `BatchedEngine` from discontinuous `C¹` Huber clamping (`||u|| == eps` Hessian jump) to smooth `C²` cubic clamping (`Friction::f0_SF` / `f1_SF_div_relDXNorm` / `f2_SF`, `SFCLAMPING_ORDER = 1`), matching self-friction exactly.
  - Replaced iterative `2×2` eigendecomposition (`__makePD2x2` / `sym_eig_pd_2x2`) with exact closed-form PSD `2×2` tangent projection (`c * [u_y², -u_x u_y; -u_x u_y, u_x²]` for `u > eps`; exact `f1_div * I - ((f1_div - f2)/u²) u u^T` for `u <= eps`), eliminating line-search backtracking stalls across `M2_semi` (`36.80 → 21.56 ms`), `M4_full` (`20.66 → 8.28 ms`), `M5_semi` (`71.19 → 31.32 ms`), `E15` (`66.92 → 58.42 ms`), `E22` (`189.13 → 153.90 ms`), and `E28` (`30.05 → 12.57 ms`), while preserving `0.00e+00 m` static drift on `test_gd_friction_direct.py` and lifting `BatchedEngine B = 4,096` throughput from `8,354.5` to `8,627.0 env-steps/s`.
- **Zero-Extra-Sync End-of-Frame Gap-Guard Adaptive `Kappa` for Pure Volumetric 3D FEM (`StiffGIPC/GIPC.cu`, `StiffGIPC/GIPC.cuh`, `StiffGIPC/sim_engine.cu`):**
  - Added a mapped-pinned frame-end ground-gap check (`_checkGroundGapCrush_k`) for pure volumetric 3D FEM scenes (`tetrahedraNum > 0 && triangleNum == 0 && abd_body_num == 0`), read after the existing `m_frame_end_ev` sync (0 extra GPU syncs, 0 in-frame energy/line-search perturbation).
  - When a stiff/heavy 3D solid compresses its ground barrier below `1%` of `d_hat` (`dist² < 1e-4 * dHat`, where `1/d²` Hessian blows up `>10⁴×`), raises the persistent `m_kappa_gap_floor` (enforced in `initKappa()`, capped at `upperBoundKappa`, reset on `reset_transient_contact_state()`), escaping the self-reinforcing low-`Kappa` trap (`M3_semi` `48.80 → 35.18 ms` strict / `23.45 ms` aligned, median `37.90 → 22.91 ms` strict / `15.82 ms` aligned; `STIFF_NO_KAPPA_GAP_GUARD=1` kill-switch).
- **Per-Newton Device-Symbol Elimination & Energy Memset Consolidation (`StiffGIPC/GIPC.cu`, `StiffGIPC/GIPC.cuh`, `StiffGIPC/abd_system/abd_system.h`, `StiffGIPC/abd_system/abd_system_function/cal_abd_energy.cu`):**
  - Eliminated per-Newton `__device__` global symbol toggles (`set_gbin_direct` / `cudaMemcpyToSymbolAsync` reduced from `559` to `0` in steady state) and consolidated per-slot energy `cudaMemsetAsync` bursts (`9,759 → 6,989`, skipping inactive ABD energy terms when `prezeroed = true`), speeding up fast rigid/URDF scenes (`E01` `1.63 → 1.55 ms`, `E04` `2.17 → 1.98 ms`, `E08–E12` `1.02×–1.14×`).
- **Safety & Diagnostics (`StiffGIPC/sim_engine.cu`, `StiffGIPC/MASPreconditioner.cu`):**
  - Added `[Hybrid][WARN]` rest-pose consistency check in `SimEngine::finalize()` when `add_fem_pins_with_local_pos` exhibits `||q.t + A * local_pos - fem_world|| > 1e-3 m` (catching body-COM vs world-coordinate pin bugs such as `M6` Frame-0 teleportation).
  - Added intra-bank `vertCid < vertRid` transpose branch in `MASPreconditioner::PrepareHessian_bcoo()` for symmetric upper-triangle safety under arbitrary bank permutations.

## [0.9.3] — 2026-12-14

Single-world CUDA solver & runtime performance release closing the remaining NVIDIA PR #516 / #517 single-world gaps with **Cross-SM Cooperative Grid-Group Single-Kernel Persistent Fused PCG + MAS + ABD**, **Outer Zero-Sync & Dual-Branch Parallel LBVH CUDA Graph**, and ABD register-spill / articulated-chain preconditioning / host-sync overhauls — delivering **1.72× geomean speedup over 0.9.2** (**1.77× median**, **3.97× cumulative over 0.8.5.5**) across all **31/31 flagship public examples** (beating `libuipc 40d9d4b1` across all four physical categories with **2.61× geomean** aligned — winning **26/31** — and **1.65× geomean** default), **1.62× faster than `libuipc 40d9d4b1` on `balls01`** (`10.84 ms` / med `9.44 ms` vs `17.54 ms`) and **1.34× faster on `case2`** (`81.40 ms` / med `79.38 ms` vs `109.05 ms`), with **0.00 mm ground penetration, 0 inverted tets, 0 cloth self-intersections**, and zero regression on `BatchedEngine` (`B = 4,096` `block_comp` at `8,354.5 env-steps/s`, all `C1/C2/C3` gates passed).

### Performance
- **Cross-SM Cooperative Grid-Group Single-Kernel Persistent Fused PCG + MAS + ABD (`_pcg_coop_persistent_k<T_MAS, T_ABD, T_DIAG>`, `STIFF_PCG_COOP=1`):**
  - Implemented 5 compile-time specialized persistent cooperative kernels (`cg::grid_group::sync()`) covering pure MAS, pure ABD, hybrid ABD+MAS, hybrid ABD+Diag, and general MAS+ABD+Diag — tuned to **`REG: 64, STACK: 0 B, LOCAL: 0 B, SHARED: 3,136 B`** across all 5 specializations (`4 blocks/SM × 78 SMs = 312` resident blocks on Hopper H20).
  - Fuses in ONE single `cudaLaunchCooperativeKernel` launch (`4.17 µs` host overhead): register-only interleaved warp-segment-reduced symmetric BCOO SpMV (also fixing a 256-way FP64 `atomicAdd` contention bottleneck in `_spmv_sym_fast_devcount_k`), pipelined next-iter zeroing, `x/r`-fused `MAS BuildMultiLevelR`, 1-block-per-cluster self-clearing coarse `MAS Schwarz 48×48`, block-reduced `MAS CollectFinalZ`, 1-warp-per-body ABD `12×12` / coupled DGEMV, convergence check, and mapped pinned async telemetry.
- **CUDA 12.4+/13.1 Conditional WHILE-Loop PCG & Small-ABD SMEM Persistent PCG (`STIFF_PCG_WHILE=1`, `STIFF_PCG_ASYNC=1`):**
  - Replaced host-polled PCG step loops with a single device-driven `cudaGraphConditionalHandle` 2-iteration ping-pong WHILE-loop Graph paired with adaptive coarse-grid device-count BCOO SpMV and mapped pinned completion telemetry (`flush_pending_iters()`), inspired by upstream NVIDIA PR #516 patterns.
  - Added single-block shared-memory persistent PCG (`_pcg_small_abd_persistent_k<<<1, 256>>>`) for small pure-ABD systems (`12 <= total_dofs <= 288`, `n_trip <= 1536`), executing the entire solve on-chip in one kernel launch.
- **Outer Zero-Sync Overhaul & Dual-Branch Parallel LBVH CUDA Graph (`STIFF_BVH_GRAPH=1`):**
  - Added `O(1)` single-domain contact partition bypass in `computeGradientAndHessian` for pure-ABD and pure-FEM scenes (skipping `_set_hash_value`, 8-pass `DeviceRadixSort`, `_reorder_triplets`, and 4 synchronous `cudaMemset`/`cudaMemcpy` drains); upgraded hybrid contact partitioning to 2-bit single-pass radix sort + async contiguous memset + pinned `HostScalarMailbox` D2H + async D2D.
  - Added pure-ABD early-return and pure-FEM zero-sync identity bypass (`indices = nullptr`) in `LocalPreconditioner::calculate_subsystem_bcoo_indices()` and `MASPreconditioner::PrepareHessian_bcoo()`, eliminating `cub::DeviceSelect::Flagged` and `555 µs/Newton` host stalls on `M3`.
  - Fused single-world trial-0 `buildBVH` + `buildCP`/`filterCPFromSuperset` + `_markGroundTrialInvalid` + `_gdCollapse` into ONE `syncHostMailbox()` call (removing 2 host syncs per Newton) and captured fixed-topology dual-branch `bvh_f` + `bvh_e` `Construct` & `Refit` into reusable CUDA Graphs (`cudaMemset_ptds` `999 → 0`, `cudaMemcpy_ptds` `-74%` on `M1`).
- **ABD Register/Stack Overhaul & Articulated Coupled Preconditioner (`STIFF_ABD_COUPLED_PRECOND=1`):**
  - Replaced `Matrix12x12` stack temporaries and 9×9 iterative EVD PSD projection in `cal_abd_energy.cu` and `setup_abd_system_gradient_and_hessian.cu` with exact analytical `3×3` SVD PSD projection (`make_pd_ortho_shape`, `< 8.7e-15` rel err) and analytical `R^T * q_tilde` motor/animated projections (`< 1.4e-15` abs err), cutting `cal_abd_kinetic_energy` stack from `4,232 B` to `184 B` (**80×+ faster**) and `_cal_abd_body_gradient_and_hessian` stack from `7,752 B` to `584 B` (**8×–25× faster**).
  - Added cooperative sparse-bitmask Block-12×12 Gauss-Jordan coupled ABD preconditioner (`_blk12_gj_sparse_coop_k`, `1.8e-15` accuracy) with 1-warp-per-row DGEMV apply (`2.9 µs`) for pure-ABD articulated chains (`2 <= N <= 64`, cutting URDF robot PCG iterations from `106` to `4`), and upgraded standard block-diagonal ABD preconditioning to 12 threads/body (`5×` faster apply).
- **Single-World Zero-Sync Scalar Mailbox, Async Symbol Ring & Lazy Backtrack Superset:**
  - Replaced hot pageable synchronous `cudaMemcpy` / `cudaMemcpyToSymbol` stalls across `GIPC.cu`, `symbol_cache.h`, `converter.cu`, `i_preconditioner.cu`, and `MASPreconditioner.cu` with a persistent pinned `HostScalarMailbox` + non-timing `cudaEvent` sync and a 1024-slot × 64B pinned `cudaMemcpyToSymbolAsync` ring buffer (eliminating `990–3,003` synchronous symbol pipeline drains per run and skipping per-Newton `set_gbin_direct(nullptr)` toggles on non-liquid scenes), inspired by upstream NVIDIA PR #517 patterns.
  - Eliminated dynamic `cudaMalloc`/`cudaFree` in `minMaxGroundDist` and `minMaxSelfDist` via `ensure_reduce_scratch()`.
  - Added lazy swept-superset construction on first backtracking trial when CFL/deadband skipped CCD (slashing `E09` line-search BVH rebuilds from `478` to `~20`, `2.20×` speedup), with a `250k`-pair guard to avoid oversized superset filtering overhead.

### Fixed
- **`examples/case_27_mobile_s1_softgripper_cup.py` (`E18`):** Updated legacy `preconditioner_type=0` (diagonal Jacobi) to `preconditioner_type=1` (MAS) so the 11.9k-vertex soft-gripper cup manipulation example uses multilevel preconditioning cleanly (dropping frame time from `1,632.36 ms` in `0.9.2` to **`42.14 ms`**, median `41.18 ms`, with `0.00 mm` penetration and `0` inverted tets).

## [0.9.2] — 2026-12-14

Batched multi-world B-IPC & GPU-native reinforcement learning release delivering **(1) a 3.1×–6.4× speedup on existing `Engine(multienv_mode="isolated")` workloads** and **(2) the native B-IPC `BatchedEngine` (`Sharing Structure, Not Decisions`) scaling to `B = 4,096` parallel environments on a single GPU at up to `25,948 env-steps/s`** (**97.8×–229×** higher batched throughput than `0.9.1` multi-env), together with PyTorch / DLPack zero-copy GPU tensor views, bucketed PCG CUDA Graphs, optional FP32 mixed-precision PCG, an exact zero-fill sparse tree Block-Schur ABD preconditioner, and drop-in IsaacLab & Holosoma RL bridges — with zero breaking changes to single-world `Engine`.

### Added
- **Native B-IPC Batched Simulation Engine (`stiff_physics.BatchedEngine`, `BatchedConfig`):**
  - Freezes a finalized single-world `Engine` as an immutable `SceneTemplate` (shared topology, rest stiffness, METIS/MAS hierarchy, URDF joint graph, and static BVH structure) and replicates only dynamic state across `B = 1 .. 4,096` parallel worlds in `i * B + e` environment-contiguous coalesced layout.
  - Per-environment static/refit LBVH narrow-phase without cross-environment global radix sorting, pre-folded invariant sparse Block-CSR elastic Hessian + dynamically pruned contact/joint low-rank pullback PCG, and asynchronous `Refill` sliding-window Newton scheduling (`schedule="refill" | "lockstep"`).
  - Guarantees strict zero cross-environment leakage (`C1`), zero penetration (`d > 0` across all `B` worlds via per-world exact CCD + independent backtracking line search, `C2`), and automatic per-world quarantine / zero frozen neighbors (`C3`).
- **PyTorch / DLPack zero-copy GPU RL views & stackless GPU kinematic-tree state takeover:**
  - Persistent DLPack zero-copy GPU views (`dlpack_abd_poses`, `dlpack_abd_velocities`, `dlpack_joint_q`, `dlpack_joint_qd`, `dlpack_fem_positions`, `dlpack_fem_velocities`, `dlpack_contact_forces`, plus zero-copy GPU control setters for joint targets, root targets, external wrenches, and FEM soft-pin targets).
  - Stackless GPU topological kinematic-tree Forward Kinematics (`set_articulation_state_from_cuda`) with analytical joint velocity projection (`get_joint_qd_to_cuda`), selective per-world GPU reset (`reset_envs_from_cuda` with automatic friction-anchor clearing and `Refill` window state reset), and variational implicit SI physical joint PD (`kp`, `kd`, `armature`, torque limits).
- **Drop-in IsaacLab & Holosoma RL adapters (`stiff_physics.rl_backend`, `BatchedArticulationView`, `BatchedSoftBodyView`):**
  - IsaacLab-compatible vectorized GPU views (`root_physx_view` / `nodal_physx_view` drop-in API) and `StiffGipcHoloBackend` for 29-DOF humanoid whole-body motion tracking, object manipulation, locomotion, and dexterous hand + deformable FEM soft-body manipulation.

### Performance
- **Exact zero-fill sparse tree Block-Schur ABD preconditioner & 32-lane warp-cooperative ABD pullback:**
  - Exploits acyclic URDF kinematic trees via `O(N_body)` upward leaf-to-root exact `12×12` Schur elimination and root-to-leaf back-substitution inside `BatchedEngine`, cutting 31-body humanoid + contact PCG iterations from `155` (block-Jacobi) to `3–4` (**18.5×** articulated step speedup).
  - Replaced single-thread `12×12` ABD low-rank pullback loops with 32-lane warp-cooperative register broadcasts (`STACK: 0 B, LOCAL: 0 B`).
- **Device-side round compaction, bucketed 8-step unrolled PCG CUDA Graph, and optional FP32 mixed-precision PCG:**
  - `BatchedConfig(use_cuda_graph=True)` captures power-of-two active-world buckets (`1, 2, 4, ..., B`) into reusable 8-iteration unrolled CUDA Graphs without host synchronization inside the inner solve.
  - `BatchedConfig(pcg_fp32=True)` runs the inner preconditioned conjugate gradient recurrence (`r, z, p, q`) in FP32 while keeping outer energy, gradient, exact CCD, and backtracking line search in FP64 with an automatic `p^T A p <= 0` SPD restart guard (**1.21×** faster inner PCG with `< 1e-4` trajectory drift).
- **`Engine(multienv_mode="isolated")` multi-env pipeline overhaul (`3.1×–6.4×` faster than `0.9.1`):**
  - Fused per-environment `r · z` dot products into `MASPreconditioner::Preconditioning_segmented`, added `SegPcgGraphSig` segmented PCG CUDA Graph caching, enabled merged env-major LBVH refit and line-search CCD superset reuse across multi-env worlds, moved per-env telemetry onto the GPU, and pruned converged environments inside segmented MAS sweeps.

## [0.9.1] — 2026-12-10

Phase-2 CUDA architectural performance release delivering an additional **2.44× geomean speedup over 0.9.0** (**2.72× cumulative over 0.8.5.5**) across the 33-scene solid/cloth benchmark suite and **1.92× geomean speedup across all 85/85 public Python examples** on NVIDIA Hopper (`sm_90`), with zero API breaking changes and full parity across rigid, soft FEM, cloth, multi-env, MPM liquid, FSI, and MPM solid cutting.

### Added
- **Native Hopper (`sm_90`) cubin target in prebuilt wheels:** default `CMAKE_CUDA_ARCHITECTURES` expanded from `"80;89;120"` to `"80;89;90;120"` (Ampere, Ada, Hopper, and Blackwell).

### Performance
- **Stackless warp-cooperative BVH, intra-frame LBVH refit, and line-search CCD superset reuse:**
  - Replaced 64-entry per-thread traversal stacks (`8.6 KB` stack frame) across all four DCD/CCD BVH query kernels with `0 B`-stack escape-pointer (`NodeMeta`: `escape_idx`, `max_eid`, `uniform_body` rigid-subtree pruning) warp work-stealing and 32-wide leaf narrow-phase with FP32 distance lower-bound culling (`StiffGIPC/gipc/utils/fp32_contact_lower_bound.cuh`, adapted from upstream `libuipc` Apache-2.0; **88.1×** faster on unsimplified 393k-face CAD `R7`).
  - Decoupled line-search candidate superset buffers (`m_ls_superset_pairs`) from `_ccd_collisionPair` so backtracking trials filter DCD pairs directly from the Newton step's CCD superset without rebuilding or re-traversing the BVH (`STIFF_NO_LS_SUPERSET=1` fallback; `STIFF_VALIDATE_SUPERSET=1` zero-miss verifier).
  - Replaced intra-frame Morton re-sorting (`thrust::sort_by_key`) with bottom-up LBVH `Refit`/`RefitFullCCD`, pre-allocated `cub::DeviceRadixSort` scratch, stream-pure `calcMaxBV_async`, and concurrent dual-stream face/edge BVH updates.
- **Stackless contact Hessian assembly (`23.3 KB -> 112 B` stack frame) & multi-stream ABD/FEM overlap:**
  - Eliminated thread-local `double 12×12` matrices and full Jacobian arrays in `_calBarrierGradientAndHessian` (`23,328 B -> 112 B` stack frame, `0 B` spill), `_calBarrierGradient` (`6,832 B -> 96 B`), and `_calFrictionHessian` via single-column Jacobian evaluation and immediate Rank-1/Rank-2 `3×3` BCOO block emission.
  - Added direct non-strict contact gradient/ABD atomic accumulation (strict deterministic mode preserved under `STIFF_SPMV_DET=1`), single-warp register-shuffle `12×12` ABD diagonal-block Gauss-Jordan inversion (`0 B` stack), and concurrent multi-stream FEM + ABD gradient/Hessian assembly.
- **Zero-separate-dot fused PCG graph, direct MAS coarse hierarchy, and 32-bit bit-bounded BCOO sort:**
  - Fused `p · Ap` into `spmv` warp epilogues and `r · z` into `ABD`, `MAS`, and `Diag` preconditioners, eliminating both full-vector `Cub_PCG_DotReduction` launches inside the PCG CUDA Graph (`9 -> 4` kernels per iteration) alongside fused convergence checks, even-`K` pointer ping-pong, and `PcgGraphSig` capture caching.
  - Added non-strict direct `float3` / `MasMatrixSymf` coarse-level accumulation in `MASPreconditioner` and coordinate-bounded 32-bit `uint32_t` bit-limited radix sorting in BCOO `Converter`.
- **Cross-Newton $E_0$ line-search energy reuse, GPU soft-target updates, and outer-loop de-synchronization:**
  - Reuses the accepted trial energy from line search as the next Newton step's initial energy $E_0$ (`STIFF_NO_E0_REUSE=1` fallback; `STIFF_VALIDATE_E0_REUSE=1` bit-exactness check).
  - Moved `update_soft_constraint_target_position` (stitch springs & target pins) and `initKappa` ABD dot/norm reductions entirely onto the GPU, eliminating per-frame full-mesh `D2H/H2D` round-trips (`3.4×–5.8×` end-to-end speedup on URDF + cloth/soft-body manipulation scenes).
  - Removed unused per-frame `minMaxGroundDist`/`minMaxSelfDist` device synchronizations and gated per-frame `stats.json` / `timeCost.txt` disk serialization behind `STIFF_WRITE_STATS=1`.

### Fixed
- **Eliminated implicit stream synchronization in no-op `muda` buffer/vector resizes:** `muda::DeviceBuffer::resize` and `muda::DeviceDenseVector::resize` now early-return when `new_size == size()` instead of destroying/recreating `cusparseDnVecDescr` and invoking `.wait()` stream synchronizations ~10 times per Newton iteration.

## [0.9.0] — 2026-12-02

Unified v0.9 release combining three major engine tracks onto 0.8.5.5:
(1) CUDA solver performance optimizations (up to 1.8× faster on FEM+ABD scenes, bit-identical where exact),
(2) Monolithic MPM-IPC liquid dual-mode solver, soft-body/sponge/dropper coupling, tactile sensor framework, and general solver fixes, and
(3) Monolithic MPM-IPC elastic/plastic/damage solid cutting with two-field cutter CPIC, zoned material scaling, and per-piece grid field isolation.

### Added
- **Monolithic MPM-IPC liquid solver (`Engine.add_liquid(model=0)`).** Supports two operating modes inside the unified IPC Newton solve:
  - **UG particle-quadrature mode** (`LIQ_UG=1`, default for `model=0`): fast (`newton_tol=1e-2`) and strict (`newton_tol=1e-3`) configurations with volume-feasible line search (`LIQ_UG_FEASIBLE`).
  - **Main-path cell/cut-cell mode** (`LIQ_UG=0`): well-balanced hydrostatic cut-cell discretization (`LIQ_WB=1`), voxel collapse barrier (`LIQ_VOX_BAR`), open-cell porous sponge coupling (`set_liquid_porous`), and pipette/dropper chamber & bore-gated conveyor (`set_liquid_pump_chamber`, `set_liquid_pump`).
- **Monolithic MPM-IPC solid cutting (`Engine.add_liquid(model=1)`).** Fixed-corotated elastic particle solid with Hencky return-mapping plasticity and permanent stretch/ductile damage inside the IPC Newton solve:
  - Cutter-gated damage (`set_liquid_cutter`), per-particle zoned Young's modulus and damage thresholds (`set_liquid_particle_material`), two-field zero-thickness crack CPIC (`set_liquid_cut_plane`, `LIQ_CUT_FIELDS=2`, `LIQ_EL_LIN=1`), and persistent per-piece grid-field separation (`set_liquid_pieces`) so separated slices interact only upon physical contact.
  - Volumetric FEM tet J2 plasticity (`set_fem_plasticity`, `mean_plastic_strain`).
- **Tactile & vision-based sensor suite (`stiff_physics.sensors`).** GPU tactile rasterizer (`tactile_raster.cu`), `GelBody` pinned/stitched attachment helpers, gripper/hand sensor wrappers, and offscreen observation utilities.

### Performance
- **CUDA solver & contact pipeline (~1.22× on ABD contact scenes, ~1.79× on high-DOF FEM+ABD scenes):**
  - Register-sweep 16×16 block-diagonal MAS preconditioner cluster inverse (`StiffGIPC/gipc/utils/mas_inverse_sweep48.cuh`, adapted from upstream `libuipc` Apache-2.0; legacy Gauss-Jordan retained via `STIFF_MAS_INV_GJ=1`).
  - Structured upper-triangle 81-scalar warp-reduction FEM elastic Hessian assembly (legacy dense path via `STIFF_FEM_DENSE=1`).
  - Host-side constant-memory symbol upload cache (`symbol_cache.h`), Thrust cached device scratch allocator (`thrust_cached_alloc.h`) eliminating per-iteration `cudaMalloc`/`cudaFree` inside BVH/triplet compaction, 32-thread `abd_small_block()` launches for rigid-body counts, and vectorized 16-byte `int4` BVH node loads.

### Fixed
- **Per-pair friction when global `Config.friction_rate == 0`:** `fric_energy_rate` now computes per-pair `mu` without dividing by a zero global `friction_rate` (previously produced `0/0 = NaN` when overriding pair friction on a frictionless default config).
- **Per-body self-collision toggle (`set_body_self_collision`) + MAS contact-force query (`get_vertex_contact_forces`):** properly unscrambles Metis-reordered vertex indices back to user input order.
- **MAS preconditioner + `add_fem_pin_to_abd`:** remaps pinned FEM vertex IDs from input order to Metis engine order during `finalize()`.
- **ABD block-Jacobi preconditioner (`exact-P`):** inverts the exact assembled 12×12 ABD diagonal block (legacy mass-seeded diagonal available via `STIFF_ABD_PRECOND_MSEED=1`).

## [0.8.5.5] — 2026-10-23

Bug-fix release; no behavior or API changes.

### Fixed
- **Random `RuntimeError: parallel_for failed: cudaErrorInvalidDevice: invalid
  device ordinal` from `Engine.step()`.** The PCG solver's device-launched
  loop graph (on by default since 0.8.5.1) is re-instantiated when its
  captured topology changes; the rejected `cudaGraphExecUpdate` was handled,
  but its error stayed the CUDA thread's last error, and the next
  error-checked library call (a thrust/cub launch in the CCD BVH build)
  reported it and threw. The error is now cleared after the rejected update,
  in both the single-world and the segmented (multi-env) PCG. It only fired
  in scenes where the loop graph had to be rebuilt, which is why it looked
  random and scene-dependent. Results are unchanged (only the error state is
  cleared). Workaround for older versions: `STIFF_PCG_DEVICE_LOOP=0`.
- **Wheels: GPU architectures restored.** The 0.8.5.4 wheels were built for
  `sm_89` (RTX 40-series) only, so they had no kernels for A100/A800
  (`sm_80`) or RTX 50-series (`sm_120`) GPUs. The 0.8.5.5 wheels again ship
  `sm_80`, `sm_89` and `sm_120`, as 0.8.5.3 did.

## [0.8.5.4] — 2026-08-12

Friction line: true static friction. Two features, both new-default-ON —
this release CHANGES trajectories for every scene with friction (escape
hatches restore 0.8.5.3 behavior bit-exactly).

### ⚠ Behavior changes
- **`Config.absolute_epsv` (m/s) — default 1e-4** (was scene-derived
  `epsv = 1e-2 * eff_scene_diag`, e.g. 19 mm/s on a 1.9 m scene). The IPC
  stiction threshold is contact physics, not geometry; the scene-scale
  coupling made static-friction accuracy depend on scene size (third member
  of the bbox-derived-parameter family after dhat and kappa). Legacy:
  `absolute_epsv=0` or `STIFF_EPSV=0`.
- **`Config.friction_anchor` — default True** (strict multi-env mode
  auto-suppresses it to preserve batch invariance — anchors nudge the
  N-shape-dependent line-search energy sums across ulp compare boundaries;
  `STIFF_FRIC_ANCHOR=1` forces it on there. Root fix — N-invariant energy
  reductions — tracked for 0.8.6). Persistent cross-step friction
  anchors: each lagged pair carries an accumulated tangential elastic offset
  e; energy/gradient/Hessian evaluate u_total = relDX_step + e, making
  stiction a spring against a persistent anchor. ||e|| is capped at
  epsv*h — the cap sliding IS Coulomb sliding (radial return). Anchors carry
  across steps by canonical pair key (cub merge-sort + binary search,
  deterministic); ground pairs use a dense per-vertex array; teleports /
  `reset_transient_contact_state()` clear them. Legacy: `friction_anchor=False`
  or `STIFF_FRIC_ANCHOR=0`.

### Why
The per-step anchor reset of GIPC/IPC lagged friction creeps under sustained
load at (load/(mu*lambda))*epsv: a held flask slid 3.7 mm and its frustum cap
rotated 11-20 deg over 6 s at forces far inside the mu cone. With both
features: hold-slide 0.00 mm, cap rotation pinned (0.7-1.4 deg, flat), the
per-step drift drops from 10 um/frame to 5e-12 m/frame (newton-trace).
Cost: +9% step time on the grasp scene (extra Newton/PCG work resolving real
stick-slip in dynamic segments; hold-phase iterations unchanged).

### Added
- `STIFF_NEWTON_TRACE` — per-Newton-iteration move-norm trace (diagnostics).

## [0.8.5.3] — 2026-08-11

Stable-line patch release (`release/stable-0.8`): two contact-I/O fixes
ported from the tactile-sensor line onto 0.8.5.2. No solver-dynamics
changes: trajectories are identical to 0.8.5.2 unless you call the new
episode-reset API.

### Fixed
- **`get_vertex_contact_forces(components=friction_lagged|total)` always
  returned zero friction.** The lagged-friction gradient is a function of the
  in-step displacement (`x − o_vertexes`); the accessor recomputed it after the
  end-of-step commit, where that displacement is identically zero — while the
  friction sets were demonstrably alive inside the solve (266–270 lagged
  pairs). The solver now snapshots the friction gradient right before
  `updateVelocities` and the accessor returns the snapshot. Validated on a
  two-joint shear rig: with gel μ=1.0, bar μ=0.6, measured slip ratio
  |Ft|/|Fn| = 0.600 ± 0.008 over three press depths. If you ever debugged a
  grasp-slip problem against this readout and saw zeros — that was this bug,
  not your scene.
- **`teleport_abd_bodies` left the ABD surface vertices at the old pose**
  until the next solve ran (stale getters; any pair rebuild binned the old
  configuration). The teleport now re-derives the surface block from the
  teleported `q` immediately.

### Added
- `SimEngine.reset_transient_contact_state()` — for in-place episode resets.
  Teleports restore poses, but the current/lagged contact-pair mirrors and
  adaptive kappa still describe the previous episode; the first new solve then
  applies phantom friction from the stale pair list (measured: 24 µm state
  divergence vs a fresh build; 6.7e-9 m after the reset call). Deliberately
  not called inside the teleport APIs — teleporting one body mid-scene must
  not clear every other contact's friction state.

## [0.8.5.2] — 2026-07-25

Internal stability release (first published here). Multi-env robustness: a
ground-infeasible environment now quarantines instead of killing the process.

### Fixed
- Mid-run ground-infeasible envs quarantine (fully inert afterwards) instead
  of aborting the whole batch; half-configured isolation setups get loud
  warnings instead of undefined behavior.
- Five-lens audit sweep: 7 defects closed in one batch (buffer-growth and
  mirror-consistency hardening across the v0.8.2..v0.8.5 span).
- Frame-start discard-grow for the triplet buffer (allocation-time hardening
  complementing the 0.8.5.1 preserve-grow fix).

## [0.8.5.1] — 2026-07-24

Patch release: fixes a rare strict-mode illegal-memory crash. No API changes;
bit-identical to 0.8.5 on every scene that does not trigger the fixed path
(the strict cross-env determinism anchor is unchanged: `f7fb5a786c2d7935`).

### Fixed
- **Strict-mode SpMV out-of-bounds when the contact-triplet count first exceeds
  the current allocation** (crashed `recipe_towel_scramble` under
  `STIFF_EE_CANON=1 STIFF_SPMV_DET=1`; a folded 30×30 cloth at frame 26). The
  pre-solve triplet-buffer grow in `GlobalLinearSystem::build()` used a
  *discarding* reallocation (`ensure_capacity_discard`, free+malloc, no copy) on
  the assumption that the buffer held only the previous iteration's dead
  triplets. But assembly (`computeGradientAndHessian`) runs BEFORE the solve, so
  the grow point holds THIS iteration's live matrix; discarding it the first
  time `2·length` crossed the current capacity replaced the whole matrix with
  stale pages (all-zero row/col), collapsing the deterministic converter's
  unique-key count and driving the deterministic SpMV to read out-of-range rows.
  Now grows **preserving** `[0:length)` (`ensure_capacity_preserve`), keeping the
  0.8.5 absolute 512 MB margin cap. `EE_CANON` was only the nudge that pushed the
  contact count across the boundary — it is not itself defective (det-only runs
  never crashed).

### Memory (follow-up commit)
- **Frame-start discard-grow**: the triplet buffer's routine growth moved to the one
  point where discarding is provably legal (frame start, right after the stream
  offset reset — the buffer holds no live data there), sized for both consumers:
  `max(assembly bound, 2 × previous iteration's exact length)`. The preserving grow
  at the build point — whose malloc+copy+free transiently holds old+new — becomes a
  rare backstop (only >~1.3× single-iteration triplet jumps), restoring the
  [P0-mem] no-transient property for the common growth path at high env counts.
- `ensure_capacity_preserve` now fails loudly (throw) if the live prefix exceeds
  capacity instead of silently destroying it via `resize()`'s free→malloc growth;
  `ensure_capacity_discard` carries an explicit legality contract, and
  `CudaDeviceBuffer::resize()` documents its non-`std::vector` destroy-on-grow
  semantics.

### Hardening (found during the investigation; not the crash cause)
- Three `if(I1==0) return;` early-outs in `_calBarrierGradientAndHessian` left
  their emission-reserved triplet slots at the whole-buffer memset's `(0,0)`,
  which misclassifies as an `abd_abd` block in mixed ABD+FEM scenes; they now
  deposit a zero 12×12 block at the pair's decoded vertex ids (a parallel edge
  carries zero mollified-barrier energy, so this is the correct contribution).
- The converter-published unique-block count (`d_unique_key_number`) no longer
  aliases the contact-start scratch block shared by the local-preconditioner
  `DeviceSelect` count and the pinned-FEM extension counter (dedicated
  allocation + a separate scratch counter).
- The opt-in `STIFF_SPLIT_GH` experimental path (`_calBarrierHessian`, legacy
  16/9/4 strides) now falls back to the fused kernel under the `SymGH` layout it
  is incompatible with.

## [0.8.5] — 2026-07-24

Stability-focused release on top of 0.8.4.2: the GPU control-flow
optimization line, a friction correctness fix, and a validated per-env
isolation recommendation. Validated by an interleaved A/B matrix on both a
local RTX 4090 (container plate replay, fold-shirt full trajectory,
env-quarantine gate) and a remote A800 (ModelScope plate replay): all runs
completed with zero NaN/aborts and per-frame Newton peaks ≤28 (guideline:
>100 sustained = instability signal).

### ⚠ Behavior changes
- **Friction Hessian rank fix.** `_calFrictionHessian` ranked its triplet
  slots with counters still holding the SAME frame's barrier type counts,
  so displaced friction blocks landed outside the friction segment and were
  silently lost or overwritten (present since at least 0.8.3). Frames with
  both barrier and lagged friction contacts now assemble the COMPLETE
  friction Hessian; trajectories with friction change (more accurate).

### Added
- **GPU control-flow fast path** (ported onto the 0.8.4.2 correctness base
  and re-reviewed): device-side PCG tail-launch loop (zero mid-solve D2H in
  K-iteration batches), device line-search energy chain, device CCD alpha
  chain, asynchronous MAS assembly, strict-mode capture prewarm. Per-step
  host↔device round-trips drop from ~150k to a few thousand. Wall-clock: at
  parity to small gains vs 0.8.4.2 (the big historical win was vs 0.8.4);
  MAS kernel fusion remains opt-in (`STIFF_MAS_FUSE=1`).
- **Env-quarantine gate** (`examples/test_env_quarantine.py`): a
  pathological env frozen by `env_newton_iter_cap` must leave healthy envs
  within micrometers of a reference run without it. Calibrated facts are in
  the test docstring (deep interpenetration is invisible to the IPC barrier;
  a frozen env shifts the global Newton schedule so healthy-env disturbance
  is ~1e-4 m scale, not zero; bitwise isolation holds for homogeneous envs
  only).
- **A800/sm_80 wheels**: default build architectures now `80;89;120`, so
  release wheels run on A800 without a source build.

### Recommended stability configuration
For multi-env production: `per_env_exit=True, env_newton_iter_cap=100`.
An env exceeding the cap freezes (status 2) and a non-finite env is
quarantined (status 3) without stopping the batch; inspect with
`get_per_env_newton_iters()` / `get_per_env_status()`.

## [0.8.4.2] — 2026-07-22

Versioning note: this train uses a 4th "hotfix/consolidation" digit on top of
SemVer's three (0.MINOR.PATCH.HOTFIX); 0.8.4.2 consolidates the M1 quick-win
plan onto the 0.8.4 line. Scope is larger than a narrow hotfix — it adds
public API surface and changes two defaults — the highlights below are the
migration-relevant items.

### ⚠ Behavior changes
- **URDF primitive collision (box/sphere/cylinder) now COLLIDES.** Previously
  such links were silently skipped (no collision body at all — e.g. the
  ridgeback base wheels). The importer now generates conservative,
  circumscribed proxy meshes (box exact; icosphere subdiv-2, faces pushed to
  >= r, ~2.4% inflation; 24-seg circumscribed cylinder, ~0.9%), merges all
  collision elements of a link into one body (per-element origins baked), and
  loads them through the normal mesh path. A scene that relied on primitive
  links being non-colliding (e.g. wheels resting through the ground plane)
  will now throw at finalize(). Escape hatch: `STIFF_URDF_PRIM_PROXY=0`
  (exact literal `0`) disables proxy generation and restores the old skip for
  primitive-only links. Mixed [primitive, mesh] links now use the first MESH
  element in BOTH modes (<=0.8.4 dropped the whole link's collision when the
  first element was a primitive).
- **MAS preconditioner numerics moved (within pcg_tol).** The batch-
  determinism fix below changes floating-point summation paths for every
  scene using the default `preconditioner_type=1`; solutions move ~1e-9-level
  relative to 0.8.4.1. Bit-exact comparisons against pre-0.8.4.2 goldens will
  differ; physics is equivalent.

### Fixed
- **MAS batch-invariance (strict determinism contract).** The same env
  produced ~1e-9-different results in an N=2 vs an N=8 batch. Three root
  causes, all fixed: (1) hierarchy depth was computed from the GLOBAL node
  count, so the level count itself changed with batch size — now derived from
  the per-env node count when env segmentation is active; (2) the multilevel-
  residual fast path issued `__shfl_down_sync` reads from padding lanes
  OUTSIDE its `__activemask()` — CUDA-undefined register garbage (~1e-21)
  that varied with launch shape — strict mode now uses the deterministic
  ascending-lane reduction; non-strict keeps a CORRECTED tree (no early
  return, all 32 lanes participate, padding contributes exact zeros, static
  bank-segment geometry replaces the former `mark << 32` shift UB); (3) the coarse-matrix fast path
  pre-summed segment blocks with plain double adds (layout-dependent
  rounding) and ran its warp collectives divergently under a full mask (UB
  on partially filled banks, present since <=v0.7) — replaced by exact
  order-independent binned deposits on the strict path and a corrected
  all-lanes tree on the non-strict fast path. examples/test_strict_quadgate.py
  now asserts run-to-run, cross-env AND batch-size bit-identity under the
  DEFAULT MAS preconditioner (plus a diagonal-PC cross-check gate).
- **MAS cluster-space arrays could overflow on small multi-env scenes**: the
  per-env padding can push a level's cluster count above vertNum; the scratch
  arrays (nextConnectMask/nextPrefix/goingNext) are now sized for the padded
  capacity and fully zeroed (found by compute-sanitizer memcheck; 0 errors
  after the fix, synccheck also clean).
- **Heterogeneous multi-env guard**: MAS env segmentation now verifies the
  FEM vertices are env-major contiguous with equal per-env counts before
  engaging (total divisibility alone was not sufficient); otherwise it falls
  back to the global hierarchy with a printed notice.
- **Unbounded intersection backtracking** (line-search type 0/1, boundary
  move): the three `while(isIntersected())` loops now share the line-search
  budget (`line_search_max_iter`, default 64) and throw a diagnosed
  initial-infeasibility error instead of halving alpha forever when the step
  already started intersecting.
- **von Mises export now shares the solver's constitutive model** (USE_SNK1:
  P = mu*F + r*(J-1-mu/r)*cofF): exported stress matches what the solver
  actually computes; degenerate elements (J~0) export NaN instead of a
  silent 0 that polluted statistics.
- **semi-implicit beta timing** (`semi_implicit_enabled=True` only; default
  stays off): the per-env beta decay now reads the PREVIOUS iteration's
  ACCEPTED line-search alpha (not the current iteration's unvalidated CCD
  candidate), and freeze flags take effect the NEXT iteration.

### Added
- **`get_vertex_contact_forces(components=...)`**: `"normal"` (barrier),
  `"friction_lagged"` (the frozen lastH friction force the solver actually
  used this frame; read-only, never rebuilds friction sets), `"total"`.
  Newtons; additivity normal+friction==total asserted at 0 error.
- **Joint tuning guide** `docs/JOINT_TUNING_v0.8.4.2_zh.md` (audit items
  A3/B3): why prismatic needs 20-40x the revolute ratio, symptoms of
  joint_strength_ratio=100 under load, three verified profiles.
- **Regression suite**: four-bar closed-loop (coupler-stays-translating
  assertion), gd_friction_rate direct assertion, strict quad-gate (5 gates),
  four M0 sentinels (D2 press / D7 ghost-drag / D10 dhat=5mm / A1 Z-up)
  promoted to exit-code regressions, URDF primitive containment + escape-
  hatch checks.
- **A1 (Z-up 10x slowdown) closed permanently**: strictly-equivalent rotated
  scenes (minimal + real fr3 URDF grasp contact) show a 1.000x iteration
  ratio (121 vs 121); the historical claim was a non-equivalent A/B
  measurement artifact. Sentinel guards against future axis bias.

### Fixed (continued)
- **CCD NaN handling is intentionally fail-fast.** The device-resident CCD
  control chain preserves a non-finite max-speed/CFL result through the final
  alpha decision and raises a diagnosed error. It does not inherit the legacy
  host `std::min` behavior that could silently discard a NaN and continue.
- **MAS reorder kernels: intra-warp shared-memory races closed.** The six
  reorder kernels relied on pre-Volta warp lockstep for their shared-memory
  handshakes (zero -> vote -> publish -> cross-lane read with no
  synchronization; <=v0.7 legacy). All are now no-early-return with explicit
  `__syncwarp()` phase barriers. compute-sanitizer: racecheck 40 hazards ->
  **0**, memcheck/synccheck 0 errors (strict + non-strict, N=2/N=3 odd-bank,
  and a 19k-vertex 5-level hierarchy).
- **MAS env-segmentation hardening**: bank-range homogeneity guard (every
  METIS bank single-env, contiguous equal ranges — equal vertex counts alone
  are not sufficient); `STIFF_MAS_SEG` forced values that contradict the
  verified env count are ignored with a notice; 4096-env scratch cap
  enforced; env scratch freed in FreeMAS.

## [0.8.4.1] — 2026-07-22

Post-release audit hotfixes (two-agent problem audit, 4 review rounds).

### Fixed
- **`get_vertex_contact_forces` sign**: the export scaled the incremental-
  potential gradient by +1/dt^2; physical force is **-gradient/dt^2**, so every
  vector pointed the wrong way. Regression now asserts the SIGNED net vertical
  force on a resting cube is +mg (verified +627.2 N == weight). NOTE: behavior
  change for consumers of the v0.8.4 wheel.
- **Legacy force-API documentation told the wrong units** at seven sites
  across Python/pybind/C++ (claimed Newtons / "REAL grip force"): all now
  state the truth — raw dE/dx = -force*dt^2, body-body barrier only, no
  ground, no friction — and point at `get_vertex_contact_forces`.
- **merged DCD grow did not grow the CCD mirror**: the DCD detect kernels
  mirror every pair into `_ccd_collisonPairs` at the same slot; a dynamically
  grown DCD cap beyond the CCD cap made mirror writes (and the narrow-self
  snapshot) run out of bounds. Caps now grow in lockstep (per-env already did).
- **grow-redo stream races**: both merged re-detection passes (DCD and swept
  CCD) reset the pair counter on the default stream without an event/wait
  before the aux-stream detect — a race under `--default-stream=per-thread`.
  Mirrored the first-pass event/wait in both redo paths.
- `set_vertex_velocities_gpu` docstring now warns it does not rebuild xTilta
  (use `teleport_fem_vertices` for kinematic state changes).

### Audit
- Full problem-status matrix vs the requirement lists (what is fixed / partial
  / open, with per-item evidence): see the release audit document.

## [0.8.4] — 2026-07-22

Stability, contact-solver consistency, and public API hardening release.

### Added
- Passive revolute and prismatic joints through `passive=True`, plus active
  revolute-limit energy, gradient, Hessian, and device-side limit data.
- Per-soft-body density, per-body friction, and explicit ABD mass/inertia
  overrides through `set_abd_body_mass` and `set_abd_body_inertia`.
- Per-vertex contact forces in Newtons, FEM von Mises stress, per-environment
  Newton iteration/status telemetry, timeout freezing, and NaN/Inf quarantine.
- `Config` controls for per-environment exit, environment iteration caps,
  friction descent rate, collision buffer scaling, line-search budget, and
  optional absolute/relative energy comparison tolerances.
- Regression examples for passive joints, reversed parent/child body order,
  density, friction, contact force/stress, d-floor handling, and telemetry.

### Changed
- CCD step selection now carries direct `alpha` candidates and performs `MIN`
  reductions in merged, isolated, and strict modes. Reciprocal-alpha recovery
  and its divide-by-zero guard are removed; non-finite or non-positive active
  distances now fail loudly instead of becoming an unconstrained candidate.
- Isolated/strict contact stiffness uses the actual 12-dimensional ABD
  generalized degrees of freedom rather than counting collision vertices as
  independent 3D degrees of freedom.
- Segmented execution separates the fixed 256-slot capacity from the active
  group count, so a single active environment no longer processes 255 empty
  slots while retaining the isolated numerical path.
- Merged and isolated line searches share the same energy rule. The default is
  the exact comparison (`energy_abs_tol=energy_rel_tol=0`); configured
  tolerances use `abs_tol + rel_tol*abs(E0)` and are reported by a counter.
- The merged line-search budget is configurable and defaults to 64 halvings;
  budget exhaustion is always reported.
- Semi-implicit decoupled execution maintains and freezes per-environment beta
  values instead of re-coupling the batch through one global exit state.

### Fixed
- ABD contact Hessian assembly now writes `A + A^T` when two contact vertices
  map to the same rigid body, and uses a canonical transpose when body IDs are
  reversed. This fixes the hidden same-body folded-block asymmetry.
- Programmatic joint Hessian assembly no longer assumes
  `parent_id < child_id`; reversed IDs are canonicalized, validated, and
  surfaced to users instead of silently producing zero cross-body blocks.
- Partial-block CUDA reductions now keep all participating threads at barriers
  and use valid shuffle masks, removing undefined behavior in direct alpha,
  segmented PCG, and related reductions.
- Merged Newton convergence checks use the direction produced by the current
  PCG solve instead of a stale previous-iteration direction.
- Newton convergence is evaluated from the current unscaled solve direction,
  never from the displacement after CCD or line-search scaling. A contact-
  limited small `alpha` therefore cannot masquerade as convergence and make
  cloth motion under-resolved after impact.
- Per-group contact energy, stiffness, alpha, and frozen-environment handling
  now consistently use the owning environment's parameters.
- `teleport_fem_vertices` now applies the input-to-engine METIS permutation to
  positions and velocities; sorted cloth meshes no longer scramble on a
  get/teleport round trip.
- ABD preconditioner accumulation, ground-contact Hessian PSD projection,
  surface-mesh inertia validation, semi-implicit exit scoping, and persistent
  ground-distance invariant handling were hardened. Closed surface
  meshes with globally reversed winding now normalize all signed mass moments
  together instead of being rejected as negative mass.
- Ground distance validation now rejects non-finite or non-positive distances
  immediately while preserving every finite positive distance as feasible.
- Ground CCD now follows libuipc's relative fraction-to-boundary semantics:
  direct `0.9*d/c` alpha candidates reduced by `MIN`, with no absolute distance
  floor. After trial coordinates are written, merged and per-environment line
  searches verify strict positive distance and backtrack any alpha whose
  floating-point update lands on the barrier boundary. Accepted-displacement
  convergence covers CCD-, CFL-, and energy-limited steps.
- Zero-contact Hessian partitioning now returns without launching radix-sort or
  zero-length CUDA copies, and contact partitioning now reserves its exact
  out-of-place `[n,2n)` reorder range before use. Contact-free and large-contact
  ABD scenes therefore avoid invalid CUDA copies and scratch overflows.
- URDF import now warns about unsupported primitive collision geometry instead
  of silently skipping it.

### Fixed (post-candidate, final release)
- **strict cross-env bit-identity restored: DCD-time CCD snapshot.**
  `_ccd_collisonPairs` has two producers — the DCD detect kernels write a
  mirror copy of every DCD pair at the same atomic slot, and the swept-CCD
  build overwrites the whole buffer every Newton iteration. The S1 narrow-self
  feasibility sweep was designed to read "the first h_cpNum[0] entries = the
  DCD mirror" but actually swept a race-ordered, env-unbalanced prefix of the
  PREVIOUS swept emission. Measured consequences: strict cross-env broken
  (two bit-identical envs forked ~1e-2 by frame 200 via an asymmetric
  narrow-self alpha), strict N=8 run-to-run unstable (concurrent-emission
  race), and a self-sustaining hs -> ta_e feedback loop. The latent defect
  predates v0.8.3, which passed its gates on emission-timing luck. buildCP now
  snapshots the mirror into a dedicated immutable buffer consumed in full by
  both narrow-self paths. Release gates after the fix: run-to-run N=2 and N=8,
  cross-env, and batch-invariance ALL BIT-IDENTICAL (N=8 run-to-run stable for
  the first time). Per-env direct-alpha scratch is also neutrally initialized
  (independent defect: the first swept build read cudaMalloc garbage).
- **One-sided revolute limits: lagged active-set.** The limit term re-tested
  theta every Newton iteration, so at an active bound the active set CHATTERED
  (inactive-side Hessian has no limit curvature -> huge free-fall direction ->
  line search cuts alpha to ~1e-7 -> next iterate lands active and is pushed
  back out). Every frame after first bound contact ran to the 1000-iteration
  cap (~19 s/frame). The activation flag is now frozen once per frame from the
  previous converged angle and released by the multiplier-sign test (a
  one-sided limit may push, never pull). Limited hinge: cap-outs -> 1
  iteration/frame, momentum overshoot then exact settle at the bound. Known
  trade-offs: bound contact engages one frame late (overshoot ~ v*dt) and an
  engaged frame is two-sided until release.

### Validation (final build: alpha-exit removal + lagged limits included)
- ModelScope plate teleop replay (228 frames, the only teleop-format
  trajectory) completed in every mode with no CCD guard, line-search warning,
  NaN, or cap-out. Peak Newton iterations: 25 (merged), 36 (isolated),
  45 (strict); slowest frame 1.34 s (strict). Merged peak is run-to-run
  variable by design (atomic reductions); strict is reproducible.
- ModelScope plate collect task (config_plate_new): grasp completed at frame
  82 in all three modes; peak Newton 3-4, physical frames < 0.1 s.
- ModelScope beaker task (config_beaker_soft_new): completed 93 frames in
  1.1 s worst-frame, peak Newton 11 — the historical 13-19 s/frame stall
  (frames 80-92) is gone. The pre-July-18 config_beaker_soft no longer loads
  under the current env stack (robot joint renames), unrelated to the engine.
- Passive-limit (free + limited), reversed joint-order, density, friction,
  force/stress, kick/ABD-preconditioner, per-environment telemetry, and
  ground-domain regressions pass on the final build.
- Historical solver baseline for the same plate replay: 0.8.2 peaked at 621
  Newton iterations (16.7 s single frame) at the grasp; the final build peaks
  at 76 or lower depending on mode.

### Known limitations
- Merged, isolated, and strict modes share physical parameters and acceptance
  rules, but do not promise identical trajectories: segmented reductions,
  per-environment line search, and nonlinear contact active-set changes can
  legitimately select different floating-point paths.
- Line-search exhaustion remains a loud warning followed by acceptance of the
  final candidate for compatibility; production callers should treat it as a
  solver-health failure and adjust time step, drive stiffness, or the budget.
- Friction anchors remain lagged within a Newton solve. A 0.01 s time step is
  the supported mitigation until the close-set/kappa pipeline is rebuilt per
  Newton iteration.

## [0.8.3] — 2026-07-07

Multi-env MAS preconditioner determinism — resolves the v0.8.2.1 known limitation.

### Fixed
- **strict + MAS preconditioner (`CASE39_PRECOND=1`) cross-env / batch / run-to-run
  bit-identity** (the v0.8.2.1 "MAS × multi-env is WIP" limitation). Root cause: the MAS
  builds ONE global hierarchy over all envs; at coarse aggregation levels the (physically
  independent) envs' clusters land in the same `BANKSIZE` bank, so the block-diagonal
  Schwarz smoother's per-bank solve couples envs — violating the block-diagonal multi-env
  PCG assumption that each env is an independent solve. That made the MAS preconditioner
  env-asymmetric AND, under strict, pathologically slow (block-diagonal solver vs a
  coupling preconditioner → poor convergence; the full trajectory did not finish in 60 min
  at N=8). Fix: **per-env-segmented aggregation** — each env's clusters are padded to a
  `BANKSIZE`-aligned block at EVERY level, so envs never share a bank and the smoother
  stays intra-env. All-device (3 small integer kernels, no host round-trip; exact → zero
  determinism impact). Verified (foldshirt, RTX 4090): strict+MAS env0==env1 (cross-env
  0.0), env0@N=2==env0@N=8 (batch invariance 0.0), run-to-run identical, for N=2/4/8.

### Changed
- **per-env MAS is now the default for multi-env** (bodies in >1 group) in every mode
  when the MAS preconditioner is active. The old global MAS aggregates non-interacting
  envs into shared coarse banks — meaningless (the system is block-diagonal per env) AND
  slower. Single-env → no segmentation. `STIFF_MAS_SEG` overrides: `0` = force off
  (measure the old global MAS), `1` = force on (body-group count), `N` = force N envs.
  The diagonal preconditioner (`CASE39_PRECOND=0`) is unaffected (it has no hierarchy);
  strict on the diagonal path was already bit-identical since v0.8.2.1.

### Performance (foldshirt full trajectory ~1618 frames, RTX 4090, ms/frame)
- **strict N=8: MAS (per-env) 608.9 vs diagonal 711.2 → 14 % faster.** per-env MAS is
  the only usable MAS at strict scale (global MAS is pathological) and beats the diagonal
  preconditioner (fewer PCG iterations → less of strict's per-iteration binned work).
- merged/isolated: the diagonal preconditioner remains fastest (merged N=8 = 432.9);
  with MAS, per-env is the *correct* hierarchy but a few % slower than the old global MAS
  in these non-bit-identical fast paths (the extra per-env padding nodes are not offset by
  convergence gains, as MAS does not pay off there). Use `CASE39_PRECOND=0` for speed.

### Hardening
- The multilevel-R restrict reduction (partial-cluster warp `else` branch) used a
  non-deterministic float `atomicAdd`; it is now a deterministic per-cluster ordered sum
  (own-slot deposit + `__syncwarp` + ascending-lane sum). Defensive — no measured effect,
  but removes a latent non-deterministic reduction on the strict path.

## [0.8.2.1] — 2026-07-07

Determinism correctness patch.

### Fixed
- **strict cross-env / batch bit-identity regression** introduced by the v0.8.2
  seg-dot warp pre-reduction. The per-warp `__shfl` tree pre-sum is a plain
  (non-binned) float add AND its warp grouping is keyed on the global DOF index
  (env *k* starts at offset Σⱼ Nⱼ, not 32-aligned), so env0 and env1 summed
  different lane groups → env0 ≠ env1 by ~7 ULP at Newton k=1, amplified by
  stiff contact to ~8 mm by frame 0. It preserved run-to-run (fixed layout
  within a run — all v0.8.2 verified) but broke cross-env AND batch invariance.
  The pre-reduce is now **positively gated OFF for strict** (`STIFF_SPMV_DET`);
  merged/isolated keep it. Verified: foldshirt strict (non-MAS diagonal precond)
  env0==env1 and env0@N=2==env0@N=4 bit-identical (0.0) across all frames.

### Corrected
- The v0.8.2 changelog's **strict −24% / seg-dot −26%** figure is **retracted**
  — it timed a determinism-broken strict. Correct strict keeps the per-lane
  binned seg-dot (~111 µs). Recovering a warp pre-sum for strict deterministically
  needs per-env DOF padding to 32 (future work).

### Known limitation
- The **MAS preconditioner** (`CASE39_PRECOND=1`) is separately cross-env
  asymmetric (its warp-bank clustering is keyed on the global vertex layout);
  multi-env determinism is only guaranteed on the diagonal preconditioner path.
  MAS × multi-env is WIP.

## [0.8.2] — 2026-07-04

Memory- and speed-focused release. Foldshirt multi-env N=8 (200 frames,
RTX 4090, ms/frame): merged 1312.7 → **984.4** (-25 %), strict 2514.4 →
**1921.8** (-24 %). Red-cloth full-episode max envs on 24 GB: **16 → 30**.

### Added
- **Block-upper-triangular Hessian storage (SymGH)**: only `row ≤ col` blocks
  are stored/assembled; the SpMV mirrors the transpose. −37.5 % triplets.
  Combined with the allocator fixes below: red-cloth max N **16 → 30** (+87 %),
  plus ~6-14 % speed from the smaller assembly/SpMV stream.
- **Pre-assembly discard-growth for triplet buffers**: capacity grows via
  `cudaFree`-then-`cudaMalloc` (no copy, no old+new double-residency) at the
  point where the exact extent is known; growth margin capped at an absolute
  512 MB (was multiplicative 2×1.3).
- **seg-dot warp pre-reduction** (`STIFF_SEG_WARP=0` opts out, `=2` prints a
  d2g warp-layout audit): per-warp fixed-tree `__shfl_down_sync` pre-sum emits
  ONE shared-bin deposit per warp instead of 32. The per-env dot kernel drops
  111.5 µs → 14.2 µs (7.9×); a strict frame drops 26 %. Bit-identity and
  batch-invariance preserved (fixed lane→DOF map, fixed tree order,
  N-independent env DOF ranges); env-boundary warps fall back to per-lane.
- **Targeted `__launch_bounds__` variant for the EE broad-phase**
  (`STIFF_EE_LB=2`, defaulted for **merged**): 168 → 128 reg/thread doubles
  resident warps on the latency-bound `_selfQuery_ee` (occupancy 11.8 %,
  DRAM 0.3 %); spills are only 112 B/thread into an idle L1. Merged −5.6 %.
  `STIFF_EE_LB=3` (80 reg) exists for experiments but measured **+52 %**
  (L1 thrash against the 8 KB/thread traversal stack) — do not use.
- **BVH stack-depth probe gated** (`STIFF_STACK_DIAG`): the per-pop
  `atomicMax` on a single global address in all four traversal kernels was
  always-on; it is now diagnostics-only.

### Fixed
- **Strict-mode run-to-run bit-identity regression** (from the det-gating
  refactor): the central `g_det_reduce` gate defaulted to the fast path, so
  `binned_deposit` users firing before the first `computeGradientAndHessian`
  latch (frame-0 init energy reductions) accumulated in non-deterministic
  order and seeded divergence at the first line search. Default is now
  conservative (binned); the latch only relaxes merged/isolated. Verified:
  rz0 probe 17-digit identical across runs and bit-equal to the pre-det-gate
  baseline.
- **Determinism machinery positively gated**: strict opts *in* via
  `STIFF_SPMV_DET`; merged/isolated never pay the binned/ybin/seg-binned tax
  and may use CUDA-graph PCG. A stray `STIFF_FAST_GRAD=1` can no longer
  silently break strict's bit-identity contract (the flag is not read at all).

### Changed
- **`pcg_tol` default back to `1e-4`** (the 0.8.0/0.8.1 shell silently
  defaulted to `1e-6`, costing ~22 % at N=1 with no accuracy requirement
  behind it).
- The shell no longer sets `STIFF_FAST_GRAD` for merged/isolated (dead flag);
  merged defaults `STIFF_EE_LB=2`.

## [0.8.1] — 2026-07-04

### Fixed
- **Per-env machinery vs undeclared groups**: `d_point_to_group` is always
  allocated (all `-1` wildcard when `set_body_groups` was never called), and
  pointer-nullness gates half-engaged the multi-env machinery: per-group κ
  kernels read `kappa_grp[-1]` (out-of-bounds barrier stiffness), the per-env
  line search validated itself with zero env coverage (Newton pegged at the
  iteration cap), and the per-env BVH excluded every primitive (**silent loss
  of all self-collision**). All activation sites now require a real
  `groups_present` flag; per-group kernels guard `-1` (mixed grouped+wildcard
  scenes are now correct too). isolated/strict without groups run
  merged-equivalent and print a one-line warning.

### Changed
- **Convergence threshold sources** (design: env-scale relative):
  with declared groups, the merged-mode Newton exit uses the AVERAGE per-env
  rest bbox and per-env freeze checks use each env's OWN bbox — env-count
  invariant without reading `absolute_dhat`/`relative_dhat` (the
  `abs²/rel²` reverse-solve is removed from the exit path; `relative_dhat`
  is now fully inert for convergence). Ungrouped scenes keep the legacy
  whole-scene-bbox exit bit-for-bit.

### Added
- **`newton_velocity_tol`** (m/s, default 0 = off): opt-in uipc-style physical
  Newton exit (`max step displacement ≤ v·dt`), uniform across
  merged/isolated/strict; scene-size and env-count independent.

## [0.8.0] — 2026-07-03

> The "multi-env engine" release: v0.6.7 unified with the entire per-env
> solver campaign. One tree now carries both the IsaacLab/Newton integration
> APIs (v0.6.5–0.6.7) and the three-tier multi-env execution engine.
> (0.7.x was an experimental perf series, later audited: its beneficial
> changes are included here; its unstable ones are not.)

### Added
- **Multi-env execution modes** — `Config(multienv_mode=...)` or
  `STIFF_MULTIENV_MODE`, three tiers:
  - `"merged"` (default): all envs in one solve, fastest. κ/dHat now use the
    absolute-dhat scale (see *Changed*), so contact physics no longer softens
    as envs are added.
  - `"isolated"`: per-env decoupled physics — env-id collision isolation,
    per-env broad-phase BVH (K-stream concurrent build), per-env κ, per-env
    line-search α, and a segmented block-diagonal PCG with per-env
    α/β/convergence. Each env is an independent, physically-correct sim.
  - `"strict"`: isolated + full determinism machinery (canonical contact
    ordering, order-independent binned reductions, deterministic SpMV).
    env_0 is BIT-IDENTICAL run-to-run, across mate content, and across env
    COUNT (N=2/4/8 verified 0.000 at release).
- **Per-group world offsets** — `Engine.set_env_offsets` (render/broad-phase
  separation while narrow-phase stays in local frames; the substrate for
  strict-mode local-frame layouts).
- **`Engine.get_point_groups`** — per-vertex env id aligned to
  `get_vertices()` order (extract any single env's vertices).
- **Full-state checkpoint** — `Engine.save_checkpoint` / `load_checkpoint`
  (FEM+ABD+κ state; deterministic mid-trajectory restart).
- **Per-contact force export** — the exact I5/NEWF barrier-gradient kernel
  now optionally attributes per-pair forces (`GIPC::exportContacts` hook),
  wired through the batched contact-force readback APIs.

### Changed
- **Default `pcg_tol` 1e-4 → 1e-6.** The 1e-4 default was inherited from
  upstream and never tuned; with correct (absolute-dhat) contact stiffness it
  explodes Newton counts (measured 1407 vs 507 total Newton over 30 frames on
  a multi-env grasp; net time strictly worse). Stiff-contact scenes may
  benefit from 1e-8 (`pcg_tol` arg or `STIFF_PCG_TOL`).
- **κ scale consistency**: when `absolute_dhat > 0`, suggest/upper-bound κ and
  the Newton convergence threshold all use the effective (absolute) scale in
  ALL modes — merged multi-env scenes previously diluted κ through the
  whole-scene bbox (softer, batch-dependent physics).

### Performance
- Segmented PCG: CUDA-graph replay of the inner iteration block (K=8),
  spmv-fused and preconditioner-fused per-env dot products, cub-based Morton
  sort on preallocated scratch (no per-sort device sync), K-stream parallel
  per-env BVH pool. Isolated-mode cost per env reduced ~46% over the campaign
  (942.7 → ~505 ms/env on the N=4 grasp reference).
- Batched host↔device control-scalar traffic (v0.7-audit ports): contact
  Hessian partition ids 4→1 D2H, energy reductions 9→1, line-search feasible
  steps 2→1, cpNum+gpNum 2→1. Friction/close-constraint buffers are now
  persistent grow-only allocations (no per-frame cudaMalloc/cudaFree device
  drains); reduction workspaces sized by pair capacity (removes a latent OOB
  class).
- Release-gate perf reference (N=4 grasp, 30f): merged 397 ms/env,
  isolated 475 ms/env, both faster than either parent tree.

### Fixed
- **Batch-size invariance**: per-env line-search S3 backtrack decisions moved
  fully on-device — a stale host mirror previously destroyed per-env α state
  when a backtrack fired, making env_0 depend on the env COUNT.
- **meanMass batch invariance** (strict): κ's scale is seeded from env_0's
  intensive per-vertex mean instead of a serial FP sum over all envs.
- Ground d=0 NaN guard, `set_vertex_boundary` metis-order remap,
  `teleport_fem_vertices` FEM-block offset, OBJ `f v//vn` parsing (inherited
  from the 0.6.x line and preserved through the unification).
- Python module loader: ABI-tagged build dirs resolve before generic
  `build/` (mixed py3.11/3.12 worktrees no longer load a stale module).

### Known limitations
- `isolated` mode decouples physics but does not promise bit-identity; use
  `strict` for reproducibility experiments (~2× the isolated PCG cost).
- MAS preconditioner (`preconditioner_type=1`) is unvalidated with the
  multi-env machinery (known Newton-cap regression on one hybrid scene);
  multi-env modes currently assume `preconditioner_type=0`.

## [0.6.7] — 2026-07-02

> The "unification" release: v0.6.6 + exactly the changes proven necessary by
> the IsaacLab/Newton multi-env RL validation campaign (each item gated by a
> dedicated test; see `docs/STIFFGIPC_UNIFY_PLAN.md` in IsaacLab-3.0).

### Added
- **Per-vertex environment isolation** for contact: `Engine.set_vertex_env_ids`
  (+ `SimEngine::set_vertex_env_ids` / pybind). The broad-phase skips any contact
  pair whose two vertices carry different (>=0) env ids — uniform FEM+ABD
  cross-env isolation WITHOUT spatial separation, decoupled from the solve
  (contact filtering only). env id < 0 = shared geometry. Unlike the per-body
  skip matrix this isolates a combined FEM body whose particles span many envs.
- **Engine-native joint limits** (revolute + prismatic): mass-scaled one-sided
  penalty spring toward the violated bound (`joint_limit_strength_ratio`,
  default 20000; implicit energy with gradient + SPD Gauss-Newton Hessian —
  a MuJoCo-style penalty, NOT a log-barrier). 0 disables.
- **`absolute_dhat` passthrough** in the Python `Config`/`Engine` shell — the
  engine's fixed-dHat mode existed but was unreachable from Python (the shell
  never wrote it into `SimEngineConfig`, so it silently stayed 0/relative).

### Fixed
- **Newton convergence threshold is env-count-independent**: `gradVanish` now
  uses the effective bbox (`eff_bboxDiagSize2` = absolute_dhat²/relative_dhat²
  when absolute_dhat>0) instead of the raw whole-scene bbox, so convergence no
  longer loosens as envs are tiled (was: N-env scenes converged to a different
  quality than 1-env).
- **Ground-barrier d=0 guard no longer freezes grounded bodies**: the
  `fmax(dist2, 1e-12)` clamp capped the barrier force near d=0 (force should
  → ∞), collapsing the line-search alpha and freezing any vertex resting
  exactly on the ground. Replaced with the conditional
  `dist2 == 0.0 ? 1e-12 : dist2` (NaN guard only at exact zero) in all 4 sites
  (gradient/Hessian, energy, friction lambda). Strict non-penetration preserved.
- **`teleport_fem_vertices` respects the FEM block offset** (`fem_offset`) in
  mixed ABD+FEM scenes — per-env FEM resets previously wrote from vertex 0
  (ABD vertices) instead of the FEM block start.
- **OBJ loader parses `f v//vn` faces** (double-slash, no texcoord): the missing
  branch pushed an uninitialized face index → CUDA out-of-bounds / frozen soft
  bodies when loading normal-split OBJ exports.

## [0.6.6] — 2026-06-24

> Released without a changelog entry at the time; recorded retroactively.
> Highlights (relative to 0.6.5): engine-side absolute dHat mode
> (`absolute_dhat` → fixed contact thickness via effective bbox), gravity
> body-force rotation term for trimesh ABD bodies (`compute_trimesh_body_force`
> full integral — frozen-articulation gravity torque fix), revolute slew cap
> (`max_revolute_step_per_frame`), collision exclusion/groups/ground-skip APIs,
> per-body density & inertia setters, and the corresponding pybind bindings.

## [0.6.5] — 2026-06-22

> v0.6.5 = v0.6.4 + the full multi-env backport (engine + examples) and the
> UMI finray soft-gripper suite, plus a fixed-joint correctness fix. Stays on
> the conservative 0.6.x line (no v0.7.x perf rewrite). The wheel delta over
> 0.6.4 is the engine multi-env layer + the fixed-joint fix; everything else is
> example code.

### Added
- **Multi-env (block-structured)**: per-env group/collision isolation
  (`set_body_groups`), block-structured DOF layout + segmented per-env
  reduction (P2a/P3a), per-env line-search (S1–S4, validated EXACT vs the
  global solve), dynamic global-triplet buffer (~3× smaller per-env memory,
  never-overflow), configurable `triplet_internal_margin`.
- **UMI finray soft-gripper example suite**: beaker / cupshirt / foldshirt ×
  pos / stitch / force × single-replay / multi-env / interactive-UI
  (`examples/umi_finray_lib.py` + thin entry scripts).
- **Duck multi-env scaling example** (rigid grasp → 512 envs).
- **Batched contact-force readback** `get_body_contact_force_batched(offsets, counts)`
  — rebuilds contacts ONCE and sums every finger in one kernel + one D2H, vs the
  per-body `get_body_contact_force` which rebuilt contacts on every call. Used by
  the finray pinch latch; ~2.1× faster multi-env force replay (foldshirt N=10:
  795s → 374s, approaching the pos/stitch ~322s solve floor).

### Changed
- **`force` gripper mode** rewritten to *force-control-through-position-drive*:
  soft-K impedance close, with an optional contact-stop **pinch** (default on,
  `GRIP_PINCH=1`) that latches on the finray IPC contact force so the jaw stops
  at the object surface instead of closing dead. Cloth (contact≈0) falls through
  to a full close — no rigid/cloth classification. The IPC limit barrier is no
  longer used (pure position drive cannot overshoot a limit), which also removes
  the multi-env merged-solve barrier ill-conditioning.

### Fixed
- **Fixed joint** now penalizes all 3 affine basis axes (t, n, b), matching
  libuipc `affine_body_fixed_joint` — removes single-anchor rotational slack
  (rank-6 → rank-9 constraint Hessian).
- **`absolute_dhat`**: contact thickness no longer inflates with scene size
  (was making contact super-linear in multi-env).
- **`load_triMesh`**: multi-cloth vertex offset + per-body bending edges.
- Expose `get_prismatic_drive_force` / `get_prismatic_current_distance` on the
  Python `Engine` (C++ bindings shipped in 0.6.4; Engine wrappers were missing).
- finray examples resolve the assets dir **case-robustly** (`assets/` → `Assets/`
  fallback) so a fresh clone of the tag — which only tracks capital `Assets/` —
  finds them instead of 404-ing on the gitignored lowercase symlink.

## [0.6.4] — 2026-06-18

> v0.6.4 = v0.6.3 + an **ABD joint force-control** layer (all new APIs are
> default-OFF, so existing scenes are byte-identical). Stays on the conservative
> v0.6.x line (no v0.7.x perf rewrite).

### Added
- **External force / torque / velocity on ABD joints** (libuipc-aligned, via the
  `q_tilde` path — no Newton Hessian term): `set_revolute_torque`,
  `set_prismatic_force`, `set_body_external_wrench`, articulation velocity control,
  plus `get_prismatic_drive_force` / `get_prismatic_current_distance` readouts.
- **`set_prismatic_limit_barrier(idx, cl, dir, dhat, kappa)`** — a one-sided IPC
  log-barrier on a prismatic joint's closed limit, so the solver guarantees the
  opening never crosses the limit under pure-force control (no overshoot). Off by
  default (`kappa=0`).
- **On-GPU stitch-stretch reduction** — `get_stitch_max_stretch` and
  `get_stitch_max_stretch_batched` (one CUDA block per finger/env; scalar result,
  no full-vertex device→host copy) for cheap soft-gripper grip sensing.
- **Examples**: force/torque/velocity demos (`examples/case_force_*.py`,
  `test_force_*.py`) and finray soft-gripper grip-control demos
  (`replay_case39_UMI_obb_cup_shirt_forcegrip.py`, `case_umi_finray_force_ui.py`)
  showing feedback-driven position vs pure-force + barrier control.
- **Docs**: `docs/FORCE_CONTROL_DESIGN.md` (force-path design + soft-gripper
  grip-control study).

## [0.6.3] — 2026-06-16

> v0.6.3 = v0.6.2 + two GPU collision-buffer overflow fixes + a new UMI
> finray gripper example suite (replay + interactive UI, detailed and
> OBB-collision arm variants).  Stays on the conservative v0.6.x line — it
> does **not** pull in the v0.7.x perf rewrite (CUDA-Graph PCG,
> sparsity-cache, pair-type sort).  Recommended build for RL data collection.

### Fixed

- **CCD reduction-scratch overflow (the OBB-arm + soft-gripper blow-up).**
  `pcg_data.squeue` was sized for `max(vertexNum, tetrahedraNum)` doubles but
  reused as the scratch buffer for collision-pair-count reductions.  When the
  number of CCD pairs exceeded that capacity (e.g. a fin-ray soft gripper
  reaching deep into cloth behind an OBB-collision arm), the reduction wrote
  out of bounds and corrupted adjacent GPU memory — `_moveDir` blew up to
  ~1e29 and the sim exploded.  A dedicated, dynamically-grown reduction
  scratch buffer (`ensure_reduce_scratch`) now sizes to the actual pair count
  every frame.  A detailed-collision arm masked the bug only because it
  produced fewer CCD pairs; it was never arm-specific.

- **Collision pair-emission buffer overflow.**  The narrow-phase /
  swept-CCD kernels `atomicAdd`-emit pairs into fixed-capacity buffers
  (`_collisonPairs`, `_ccd_collisonPairs`, `_MatIndex`).  Emits past the cap
  are now redirected to a guard ("trash") slot so they can never write out of
  bounds, and the host grows the buffers and re-runs detection until every
  pair fits — no pairs are silently dropped and overflow is impossible (it
  degrades to higher VRAM use, never corruption).

- **Stale metis sort-cache corruption (mixed rigid-object + hybrid scenes).**
  The metis sort/partition disk cache is keyed only on the input mesh's
  basename-stem.  `load_mesh_from_data` names its temp mesh
  `tmp_mesh_<load_count>.msh`, so the same finray mesh maps to different stems
  depending on load order, and one stem can be reused across runs for meshes
  of different vertex counts.  The cache-hit path trusted any matching-stem
  file, so a stale permutation sized for a different mesh got applied to a
  freshly written one — corrupting the hybrid finray FEM offsets (gap=0 stitch
  wired to wrong vertices → large gaps + ~100× slowdown).  Surfaced by the new
  beaker-grasp replay with the v800 LOD finrays (L=816, R=820 verts).  The
  cache hit is now validated against the input mesh's actual vertex count (via
  the `.idx` sidecar) and regenerated on any mismatch.

### Added

- **UMI finray gripper example suite** (`examples/`):
  - `replay_case39_UMI_sf.py` — replay a recorded trajectory on the
    fold-shirt scene with a STRATEGY_F hybrid fin-ray gripper (rigid ABD
    mounting root + FEM truss, zero-gap stitch).
  - `replay_case39_UMI_sf_obb.py` — same, with the arm links replaced by
    oriented-bounding-box collision geometry (faster broad phase).
  - `case_umi_finray_ui.py` / `case_umi_finray_ui_obb.py` — interactive
    slider control of the arm joints and grippers (detailed / OBB variants).
  - `replay_case39_UMI_beaker.py` — beaker-grasp replay (the gripper picks up
    a rigid 100 ml beaker) + the bundled beaker trajectory and collision mesh.
- **Level-of-detail fin-ray FEM assets** (`Assets/sim_data/`):
  `umi_hybrid_sf_v800` (default, ~816 verts/finger), `_v1340`, `_v1690`.
- **OBB-collision arm URDF variants** plus their `meshes/obb_umi/` boxes
  under `Assets/sim_data/urdf/ridgeback_dual_panda_UMI/`.
- **Mesh-prep tools** (`examples/build_umi_obb_urdf.py`,
  `examples/build_umi_finray_strategyF.py`).

## [0.6.2] — 2026-06-05

> **For RL data collection / long replays, this is the recommended build.**
>
> v0.6.2 = v0.6.1 + 3 backported fixes from the v0.7.x line + 1 small CCD
> tweak.  It deliberately does NOT pull in the v0.7.0 perf rewrite
> (CUDA-Graph PCG, sparsity-cache, pair-type sort) — that batch contained
> commit `98ac3dc` (CCD-pair sort) which caused random Newton-cap stutter
> on long contact-dense trajectories.  See [0.7.1] for the in-place fix on
> the v0.7 line; users who can't tolerate any tail-event flakiness on long
> trajectories should pin v0.6.2 instead.

### Fixed

- **Statistics overhead (long-replay perf + RAM)** — backport of v0.7.1
  fix.  `Statistics::write_to_file` was called every step and serialized
  the entire accumulated `m_json["frames"]` array (4-space indent) to disk
  → O(N²) cumulative writes (~800 MB per 1551-step run).  Plus
  `m_json["frames"][m_frame]` grew ~50 KB/step in RAM (~8.5 GB after
  100 episodes → eventual OOM on long RL data collection).

  Both behaviors now gated behind `GIPC_STATS_ENABLED` env var (default off).
  Disabled mode uses a per-frame scratch `Json` for writes so caller code
  is unchanged.

  To re-enable full stats.json dumping:
  ```bash
  GIPC_STATS_ENABLED=1 python your_script.py
  ```

- **`cudaEventDestroy` leak in `IPC_Solver`** — backport of v0.7.1 fix.
  Per-step timing events were created but never destroyed.  Long-running
  RL collection processes could eventually exhaust the driver's
  event-handle pool.  Resource-hygiene fix.

### Performance

- **`isIntersected()` post-line-search check now skipped by default.**
  `_edgeTriIntersectionQuery` (the BVH self-intersection re-test after
  every line-search α bisection) was 42 % of GPU time on case_39.  CCD
  line-search already guarantees a non-intersecting step on smooth
  contact; the recheck never fires on those scenes.  Default flipped to
  SKIP (was opt-in via `STIFF_SKIP_CCD_SANITY=1`).

  Effect on `replay_case_39` (cup grasp, smooth contact, n=3 paired):
  ~38 ms/step → ~32 ms/step (~+15 %).

  To restore the v0.6.1 behavior (e.g. on scenes with very thin tets or
  near-coincident features):

  ```bash
  GIPC_FORCE_CCD_SANITY=1 python your_script.py
  # or, back-compat with the v0.7.0 opt-out form:
  STIFF_SKIP_CCD_SANITY=0 python your_script.py
  ```

### Why not just use v0.7.x?

v0.7.0 introduced a ~14 % per-step speedup via a bundle of optimizations
(CUDA-Graph PCG, sparsity-cache, pair-type sorts), but the CCD-pair sort
in that bundle (`98ac3dc`) made Newton occasionally fail to converge
on long contact-dense trajectories — symptom was random 1-2 s "frozen
frames" in cloth-fold replays.  v0.7.1 reverts that single commit, but
the other v0.7.x rewrites still change kernel timing in ways that some
users prefer to avoid for long RL data collection.

v0.6.2 is the conservative path: same numerical core as v0.6.1, only
backports the proven-safe fixes.

## [0.6.1] — 2026-05-27

### Fixed

- **MAS preconditioner now works with stitch springs** (`sim_engine.cu`):
  when `Config(preconditioner_type=1)` (MAS) was used together with FEM bodies
  that had `add_stitch_spring` constraints, Newton would stall at the
  iteration cap because stitch indices were passed in input-mesh order while
  the FEM solver remapped vertices to metis-sorted order.  Fixed by
  translating stitch indices through `vertex_metis_to_input` at upload time;
  `preconditioner_type=0` and pure-FEM scenes are unaffected.  Effect on the
  bundled `replay_case39` example: ~1.9x speed-up (9.4 → 18.0 fps) versus the
  previous mandatory MAS-off fallback.

### Added

- **`SimEngine.set_per_tet_young_for_body(body_offset, per_tet_young)`**: per-tet
  Young's modulus override for one FEM body, callable before `finalize()`.
  Lets one mesh have different stiffness regions (e.g. stiff contact face +
  soft interior).  Array length must equal the body's tet count (tets all of
  whose 4 vertices lie in the body's vertex range).
- **`examples/replay_case39.py`**: pre-recorded qpos trajectory replay on the
  case_39 dual-panda + soft-gripper + cup + shirt scene, with defaults tuned
  for successful cup pickup (`FRICTION=0.8`, `CLOSE_RATIO=0.5`, `PRECOND=1`).
  Includes an opt-in `CASE39_YOUNG_PART2 / PART3` knob that demonstrates
  per-region Young's modulus.  Bundled trajectory:
  `assets/trajectories/qpos_case39.h5` (29 KB, 1018 frames).

### Changed

- **`case_39_full_scale.py` and `case_40_unified.py`**: default
  `preconditioner_type` is now MAS-on (`CASE39_PRECOND=1` / `CASE40_PRECOND=1`)
  now that the stitch fix above makes MAS correct on hybrid grippers.  Set
  the env var to `0` to fall back to the prior diagonal-preconditioner
  behavior.

### Assets

- **Added missing assets** that the `case_39_full_scale.py` example shipped in
  v0.6.0 referenced but that were never tracked: `ridgeback_dual_panda2_mobile_s1_softgripper.urdf`,
  `ridgeback_dual_panda2_mobile_s1_full.urdf`, hybrid_d STRATEGY_F (`rigid.msh`,
  `rigid_remap.npz`, `unified.npz`), `softgriper_part2.msh`, `softgriper_part3.msh`.
  v0.6.0 users who tried to run `case_39_full_scale.py` would hit
  "URDF file does not exist" — v0.6.1 fixes that.

## [0.6.0] — 2026-05-15

### Added

- **`SimEngine.set_log_level(level)`**: control per-frame solver log verbosity
  (0 = silent via `std::cout` redirect + `printf` gating, >= 1 = verbose
  default).  For co-simulation and piped tooling.
- **`SimEngine.reset()`**: tear down the whole world (bodies, FEM/ABD,
  constraints, GPU buffers) and return to an empty state with the current
  `Config` preserved.  Re-run `load_*() + finalize()` afterwards without
  recreating the `Engine`.
- **Hybrid-gripper example improvements** (`case_39_full_scale.py`,
  `case_40_unified.py`):
  - default to `CASE40_BRIDGE_B` hybrid gripper mesh (bridge-filled
    finger↔soft gap, fTetWild 0% bad tet, `rigid:FEM` 0.18); FEM young `1e8`.
  - `FJ_ANCHORS=3` multi-anchor green→finger fixed joint to fix the
    anchor/finger split observed in the single-anchor variant.

## [0.5.0] — 2026-05-15

### Added

#### Hybrid ABD-FEM mesh API
- **`add_fem_pins_with_local_pos(fem_ids, body_ids, local_pos)`**: bulk pin
  API for hybrid mesh scenarios where the rigid region of a continuous tet
  mesh is kinematically driven by an ABD body.  Avoids the per-pin
  Python↔C++ round-trip of `add_fem_pin_to_abd` at hybrid-mesh scales
  (1k+ pins).  Caller provides each pinned vertex's coordinate in the
  ABD body's REST frame directly.
- **`Engine.add_hybrid_fem_body(npz, transform=None)`**: Python wrapper
  that loads a hybrid mesh `.npz` (from `tools/build_hybrid_mesh.py`)
  and bulk-pins its rigid verts in one call.
- **Phase 4 hybrid kernel skip**: rigid-internal tets (all 4 verts pinned
  to the same ABD body) now skipped in `_calculate_fem_gradient_hessian`
  — their Green strain is structurally redundant w.r.t. the ABD body's
  E_orth penalty.  Saves a co-rotational SVD per such tet per Newton iter.
- **Chain-rule buffer 2× → 32×** in `GIPC::init`: the M3.5 chain-rule
  kernel reserves an extension range past the FEM triplets for diff-body
  pin-pin expansion (worst-case 16×).  Original 2× margin overflowed when
  the rigid region was large → CUDA illegal memory access.  32× gives
  comfortable margin.

#### URDF helpers
- **`get_urdf_link_transform(link_name)` → 4×4 world transform**: returns
  the importer's FK output for any URDF link.  Available right after
  `load_urdf` (no need to finalize).  Use to attach extra bodies in the
  correct world frame.
- **`set_urdf_mesh_override(link_name, msh_path, young_modulus=1e7)`**:
  override the mesh used for a URDF link in the next `load_urdf` call.
  Required when URDF references a mesh file that doesn't exist on disk
  (without override, the importer silently skips the link).

#### Per-body / per-joint controls
- **`set_body_animated_target(body_id, x, y, z, strength=1e6)`**: per-step
  soft-target driver for ABD bodies loaded with `boundary_type='Animated'`
  (=3).  Pulls `q.t` toward `(x,y,z)` and `q.A` toward identity via a
  quadratic penalty.  Body's 12 DOFs stay in PCG so joint constraints +
  M3.5 chain-rule pins still propagate.
- **`set_body_apply_gravity(body_id, enabled)`**: toggle gravity per body
  at runtime (ABD path zeros/restores the body's 12-DOF gravity vector
  via cached pre-toggle state; FEM path flips the per-vertex
  `apply_gravity[]` flags).  Use for gripper ABD bodies hanging off URDF
  arms via revolute joint to avoid joint-vs-gravity drift accumulation.
- **`set_fixed_joint_strength(idx, kappa)`**: override per-fixed-joint
  kappa post-finalize.  Default `joint_strength_ratio·(m_p+m_c)` ≈ 8e-3
  is too weak for a hybrid gripper welded to a heavy arm hand.  Set ~1e6
  for tight tracking.
- **`engine.py` `_BOUNDARY_MAP`** adds `"Motor"` (=2) and `"Animated"`
  (=3) so users can pass them as strings to `load_mesh`.

#### Developer experience
- **`STIFFGIPC_NATIVE_DIR` env var**: override the engine `.so` load path.
  Useful when developing across multiple worktrees — the venv's installed
  `stiff_physics._native` points to whichever worktree was last
  pip-installed; `STIFFGIPC_NATIVE_DIR=/path/to/another/worktree/build_312`
  uses a different build without re-installing.

### Fixed

- **`_apply_fem_pins` kernel: A·lp not A^T·lp** (commit `3d1d54b`).
  The hard-pin projection kernel computed `world.x = q[0] + q[3]*lp.x +
  q[6]*lp.y + q[9]*lp.z` which is `A.col(0)·lp = (A^T·lp)[0]`.  Per the
  canonical `q` layout in `abd_jacobi_matrix.inl`, `q[3..5]` is `A.row(0)`
  — so the correct expression is `q[3]*lp.x + q[4]*lp.y + q[5]*lp.z`.
  Bug only surfaced when ABD bodies rotated non-trivially (URDF arms
  with revolute joints driving a hybrid gripper); pinned FEM verts
  visually drifted off the rigid sub-mesh by `~|sin(θ)·(n × lp)|`.
  Fully backward compatible: A symmetric → old/new numerically identical.

- **`_computeSoftConstraintGradient` kernels: A·lo not A^T·lo** (commit
  `27922c1`).  The `add_stitch_spring` local-frame target computation
  had the same row/col bug as `_apply_fem_pins`.  Stitch springs that
  pull FEM verts toward an anchor on a rotating ABD body now track the
  rigid frame correctly instead of lagging by `~|sin(θ)·(n × lo)|`.
  Also corrects the misleading `R = [axis_x | axis_y | axis_z] columns`
  comment to reflect the canonical row layout.

### Known issues

- ⚠️ **`case_27_mobile_s1_softgripper_cup.py` regression**: the URDF
  importer joint-angle clamp (this release) puts the arm at limit pose
  at frame 0 instead of the legacy 0-pose.  case_27's softpad placement
  is computed via a Python URDF parser that assumes joint angles = 0,
  causing a frame-0 mismatch between FEM softpad rest position and
  pinned-vertex world target → ~1M self-intersection contact pairs +
  step 3/8 multi-second-stuck (vs ~30ms baseline).  No NaN, no crash —
  simulation completes but is very slow and visually wrong.
  **Workaround**: pass explicit `initial_joint_angles={...}` matching
  the new clamp values, OR retune softpad placement to use
  `eng.native.get_urdf_link_transform(soft_material_link_name)` after
  `load_urdf`.  Other demos using `add_fem_pins_with_local_pos`
  (case_29..41 hybrid family) are unaffected because the hybrid pin API
  computes pin positions in the ABD body's REST frame (independent of
  joint pose).  Tracking issue: maintainer-only
  `docs/internal/BUG_y5_case27_softpad_intersect.md`.

## [0.2.0] — 2026-04-24

### Performance (case_26 scene, validated)

- **case_26 step speedup: ~18%** vs v0.1.x baseline (23.8 → 19.5 ms/step
  median, n=30 paired t-test, p<0.0001, bootstrap 95% CI [0.791, 0.823]).
  Measured on RTX 4090D + `case_26_arm_cloth_semi_implicit.py`.
  Physics cross-drift within 1.04× GPU non-determinism floor across
  9 checkpoints (1 → 300 steps): no observable physics divergence.

  Composed of three orthogonal engine-level optimizations:

  - **PCG D2H elimination**: alpha/beta/convergence moved to device-side
    scalars; stride-K=8 convergence check. Saves 504 D2H sync stalls
    per frame (contribution: -5.7% on free-fall scenario).
  - **Multi-stream BVH self-collision**: `bvh_e` on side stream,
    concurrent with `bvh_f` on default. case_26's 8593 surface verts
    underfill the 114-SM GPU; concurrency ~14% more SM occupancy
    (contribution: -10.5%).
  - **Fused PCG inner kernels**: `update_vector_dx_r_fused` re-derives
    alpha per-thread (eliminates `compute_alpha_kernel` launch);
    `cub::DeviceReduce::Sum` + `TransformInputIterator` replaces manual
    tree reduction (saves 2 launches per dot); combined swap+convergence
    kernel (contribution: -1.6% on top of the above, n=90 aggregate).

  See private `docs/internal/RELEASE_LOG.md` §v0.2.0 prep for the full
  audit trail including 9 null/infeasible experiments that were rejected.

### Fixed
- **`metis_partition` write path no longer hardcoded to maintainer's source
  tree.** Previously, the wheel binary embedded a compile-time path
  (`<source>/MeshProcess/metis_partition/../../Assets/sorted_mesh/`) that
  the metis library used to write `*_sorted.16.obj` and `*_sorted.16.part`
  intermediates. On any user machine where that path didn't exist, loading
  a FEM cloth (the default `preconditioner_type=1` MAS path) raised
  `RuntimeError: filesystem error: cannot create directory`. Fix: drop the
  `OUTPUT_DIR` macro to an empty default and plumb a runtime
  `metis_output_folder` parameter through `metis_sort()` →
  `SimpleSceneImporter::load_geometry()` → `SimEngine::load_mesh()`. The
  runtime folder is now derived from `Config.assets_dir` (or the
  `GIPC_ASSETS_DIR` macro fallback). Verified: the wheel binary no longer
  contains any source-tree paths under `strings(1)`, and the simulator
  loads correctly with the build-time path absent on disk.

### Added
- New example `examples/case_26_render_obj_indices.py`: per-body coloured
  rendering of the case_26 scene (XArm7 + falling shirt). Each arm link
  gets its own polyscope mesh with an HSV hue ramp; the shirt is shaded
  by a smooth XYZ-as-RGB gradient locked to material points. Uses the
  default MAS preconditioner so cloth deformation matches the basic
  `case_26_arm_cloth_semi_implicit.py` (no chaotic divergence from a
  different inner solver path).

## [0.1.0] — 2026-04-14

Initial public release of `stiff-physics` Python wheel.

### Added
- StiffGIPC IPC physics engine with Python bindings (`pystiffgipc`).
- Pre-compiled wheel for Linux x86_64, Python 3.11, CUDA 12.x:
  - sm_89 (RTX 4090)
  - sm_120 (RTX 5090)
- Examples: cloth + rigid + URDF arm interaction (`case_0` … `case_26`).
- Headless joint-control example (`headless_joint_control.py`).
- URDF and USD scene loading APIs.
- `Config.gravity` / `Config.ground_normal` / `Config.ground_offset` for
  arbitrary up-axes.

### Source mapping
The v0.1.0 wheel was built from a working-tree state corresponding to
private-repo commit `87f90be` (tag `v0.1.0-source`), reconstructed
post-hoc. See the release handbook for the audit recipe.

### Known limitations
- Z-up coordinate system is ~10× slower than Y-up due to inherent cloth
  folding geometry under different gravity orientations. Workaround: use
  Y-up internally and transform externally.
- FEM cloth vertex order is reordered by the MAS preconditioner (default).
  External rendering pipelines that need vertex order matching the source
  `.obj` should set `Config(preconditioner_type=0)` (at the cost of slower
  PCG preconditioning).

[Unreleased]: https://github.com/haoxiangNtu/stiff-physics/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/haoxiangNtu/stiff-physics/releases/tag/v0.1.0
