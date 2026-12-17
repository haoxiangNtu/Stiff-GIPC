#pragma once
#ifndef STIFFGIPC_BATCHED_IPC_H
#define STIFFGIPC_BATCHED_IPC_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gipc
{

class SimEngine;
struct BatchedSceneTemplateHost;

void extract_scene_template_from_sim_engine(const SimEngine& eng,
                                            BatchedSceneTemplateHost& out);

struct BatchedConfig
{
    int         num_envs              = 1;
    std::string schedule              = "refill";  // "refill" or "lockstep"
    int         initial_dcd_cap       = 256;
    int         initial_ccd_cap       = 512;
    int         initial_lr_cap        = 768;
    int         pcg_check_interval    = 8;
    bool        enable_multilevel_mas = true;
    bool        use_cuda_graph        = true;   // Capture K-iter PCG inner block as cudaGraphExec_t
    bool        use_fp32_pcg          = false;  // Optional FP32 mixed-precision PCG inner loop (FP64 outer Newton/CCD)
    bool        auto_sync_rl_views    = false;  // Refresh persistent [B,...] GPU RL tensor views at end of step_window
    int         cuda_device           = 0;
};

struct BatchedStepStats
{
    int      num_envs                = 0;
    int      window_steps            = 0;
    uint64_t total_env_steps         = 0;
    uint64_t total_newton_rounds     = 0;
    uint64_t total_active_env_newton = 0;
    uint64_t total_pcg_iters         = 0;
    uint64_t pcg_graph_launches      = 0;
    uint64_t pcg_spd_fallbacks       = 0;
    uint64_t overflow_rollbacks      = 0;
    int      quarantined_envs        = 0;
    int      dcd_cap_per_env         = 0;
    int      ccd_cap_per_env         = 0;
    int      lr_cap_per_env          = 0;
    double   wall_ms                 = 0.0;
    double   env_steps_per_sec       = 0.0;
    double   mean_newton_per_env_step = 0.0;
    double   tail_inflation_rho      = 1.0;
    size_t   vram_bytes              = 0;
};

class BatchedSimEngine
{
  public:
    BatchedSimEngine();
    ~BatchedSimEngine();

    BatchedSimEngine(const BatchedSimEngine&)            = delete;
    BatchedSimEngine& operator=(const BatchedSimEngine&) = delete;

    void init_from_sim_engine(const SimEngine& template_engine,
                              const BatchedConfig& cfg);

    void reset();

    int num_envs() const;
    int env_stride() const;
    int cuda_device() const;
    int num_vertices() const;
    int num_fem_vertices() const;
    int num_abd_bodies() const;
    int num_revolute_drives() const;
    int num_prismatic_drives() const;
    int num_total_drives() const;
    int num_magnetic_dipoles() const;
    int num_magnetic_pairs() const;

    // Runtime solver toggles (for ablation / switching CUDA Graph or FP32 PCG without rebuilding scene):
    void set_use_cuda_graph(bool enabled);
    bool use_cuda_graph() const;
    void set_use_fp32_pcg(bool enabled);
    bool use_fp32_pcg() const;
    void set_auto_sync_rl_views(bool enabled);
    bool auto_sync_rl_views() const;

    // Configure physical SI implicit PD + rotor armature gains per drive [num_total_drives]:
    //   kp (N*m/rad or N/m), kd (N*m*s/rad or N*s/m), armature (kg*m^2 or kg).
    // When enabled, effective IP stiffness is K_eff = kp*dt^2 + kd*dt + armature with
    // unconditionally stable backward-Euler velocity damping & rotor inertia.
    // Call clear_joint_pd_params() to revert to legacy mass-scaled strength_ratio drives.
    void set_joint_pd_params(const double* kp_D,
                             const double* kd_D,
                             const double* armature_D);
    void clear_joint_pd_params();

    // Configure initial world reference frame (load-time link origin & rotation) for each ABD body:
    //   ref_pos_Nx3: [num_abd_bodies, 3], ref_rot_Nx9: [num_abd_bodies, 3, 3] row-major.
    // Used by abd_poses_view_ptr / set_articulation_state_cuda / set_free_body_state_cuda so
    // exported/imported [pos(3), quat_wxyz(4)] and [lin_vel(3), ang_vel(3)] match IsaacLab / MuJoCo link frames!
    void set_abd_reference_frames(const double* ref_pos_Nx3,
                                  const double* ref_rot_Nx9);

    // Balance per-body ABD affine orthogonality stiffness (8 * abd_kappa * V_b * dt^2) against
    // authored body mass and attached revolute/prismatic joint constraint stiffnesses so light or
    // collisionless intermediate kinematic links remain rigid (SO(3)) and well-conditioned at any dt.
    void balance_abd_orthogonality(double min_ratio = 2.0);

    // Optional per-world prismatic joint world-space axis override:
    // world_axes_Bx3 has shape [num_envs, 3] row-major.
    void set_prismatic_joint_axes(int prismatic_joint_idx,
                                  const double* world_axes_Bx3);

    // ---- Variational Multi-Dipole Permanent Magnets (Domain Randomization & Wrench Readout) ----
    // Set per-world magnetic strength scale multipliers [num_envs] (host pointer).
    void set_env_magnet_scales(const double* scales_B);
    // Zero-copy GPU-direct per-world magnetic strength scales (float32 or float64 CUDA ptr [num_envs]).
    void set_env_magnet_scales_cuda(uintptr_t d_scales_B, bool is_fp32);
    // Exact physical magnetic wrench on `body_id` for all worlds:
    // out_forces_Bx3: [num_envs, 3] (N), out_torques_Bx3: [num_envs, 3] (N*m about body COM),
    // out_energy_B (optional, may be nullptr): [num_envs] physical magnetic potential energy U (J).
    void get_magnetic_wrenches(int     body_id,
                               double* out_forces_Bx3,
                               double* out_torques_Bx3,
                               double* out_energy_B = nullptr) const;

    // Set single-step drive targets for all worlds (host pointer):
    // targets_BxD has shape [num_envs, num_revolute_drives + num_prismatic_drives].
    void set_drive_targets(const double* targets_BxD);

    // Pre-stage multi-step window drive targets on GPU (host pointer):
    // targets_KxBxD has shape [window_steps, num_envs, num_total_drives] row-major.
    void set_window_controls(const double* targets_KxBxD, int window_steps);

    // ---- Zero-Copy GPU Direct Control Submission (accepts float32 or float64 CUDA pointers) ----
    void set_drive_targets_cuda(uintptr_t d_targets_BxD, bool is_fp32);
    void set_pd_targets_cuda(uintptr_t d_targets_BxD,
                             uintptr_t d_qd_targets_BxD,    // 0 if zero target velocity
                             uintptr_t d_torque_bias_BxD,   // 0 if zero feedforward torque
                             bool      is_fp32);
    void set_window_controls_cuda(uintptr_t d_targets_KxBxD,
                                  int       window_steps,
                                  bool      is_fp32);

    // ---- Zero-Copy Persistent [B, ...] GPU RL View Buffers & On-Device Sync ----
    // Refresh persistent contiguous float32 GPU buffers from interleaved FP64 solver state (~3-5 us on GPU, 0 PCIe!).
    void sync_rl_views_gpu();

    uintptr_t vertices_view_ptr() const;        // float32 [B, num_vertices, 3] (user/input order)
    uintptr_t fem_positions_view_ptr() const;   // float32 [B, num_fem_vertices, 3] (user/input FEM order)
    uintptr_t fem_velocities_view_ptr() const;  // float32 [B, num_fem_vertices, 3] (user/input FEM order)
    uintptr_t abd_poses_view_ptr() const;       // float32 [B, num_abd_bodies, 7] (px,py,pz, qw,qx,qy,qz)
    uintptr_t abd_velocities_view_ptr() const;  // float32 [B, num_abd_bodies, 6] (vx,vy,vz, wx,wy,wz world)
    uintptr_t dof_pos_view_ptr() const;         // float32 [B, num_total_drives] (absolute URDF/MJCF coords)
    uintptr_t dof_vel_view_ptr() const;         // float32 [B, num_total_drives] (exact analytical joint rates)
    uintptr_t env_status_device_ptr() const;    // int32   [B] (direct zero-copy pointer to d_ws.status)
    uintptr_t env_quarantined_device_ptr() const; // int32 [B] (direct zero-copy pointer to d_ws.quarantined)

    // ---- Selective Per-World GPU Reset & State Takeover (Zero CPU/PCIe Copies!) ----
    // d_env_ids: int32 or int64 CUDA array of length n_ids (if d_env_ids == 0 && n_ids == num_envs, applies to all worlds).
    void reset_envs_cuda(uintptr_t d_env_ids, int n_ids, bool ids_are_int64);

    // GPU kinematic-tree FK + exact Jacobian velocity takeover for an articulated robot rooted at root_body_id
    // (root_body_id < 0 auto-selects the primary articulated tree root).
    //   d_root_poses_7: [n_ids, 7] or [B, 7] (when indexed_by_env_id=true) (px,py,pz, qw,qx,qy,qz), 0 = keep template rest root
    //   d_root_vels_6:  [n_ids, 6] or [B, 6] (vx,vy,vz, wx,wy,wz in world frame), 0 = zero root velocity
    //   d_dof_pos:      [n_ids, D] or [B, D] (absolute joint angles/distances), 0 = zero joint coords
    //   d_dof_vel:      [n_ids, D] or [B, D] (joint velocities), 0 = zero joint velocities
    //   min_ground_clearance: if > -1e20, lifts articulated tree along ground_normal if any robot surface vertex is below ground_offset + clearance.
    void set_articulation_state_cuda(uintptr_t d_env_ids,
                                     int       n_ids,
                                     bool      ids_are_int64,
                                     int       root_body_id,
                                     uintptr_t d_root_poses_7,
                                     uintptr_t d_root_vels_6,
                                     uintptr_t d_dof_pos,
                                     uintptr_t d_dof_vel,
                                     bool      is_fp32,
                                     bool      indexed_by_env_id = false,
                                     double    min_ground_clearance = -1.0e30);

    // Selective GPU pose & velocity takeover for a single free rigid ABD body (e.g. a carried rigid box in WBT):
    void set_free_body_state_cuda(uintptr_t d_env_ids,
                                  int       n_ids,
                                  bool      ids_are_int64,
                                  int       body_id,
                                  uintptr_t d_poses_7,
                                  uintptr_t d_vels_6,
                                  bool      is_fp32,
                                  bool      indexed_by_env_id = false);

    // Selective GPU reset / placement of deformable FEM/shell vertex slice [local_fem_offset, local_fem_offset + count)
    // in user/input FEM vertex order (d_fem_pos == 0 resets slice to template rest positions; d_fem_vel == 0 zeros velocity):
    void set_fem_state_cuda(uintptr_t d_env_ids,
                            int       n_ids,
                            bool      ids_are_int64,
                            uintptr_t d_fem_pos,
                            uintptr_t d_fem_vel,
                            int       local_fem_offset,
                            int       local_fem_count,
                            bool      is_fp32,
                            bool      indexed_by_env_id = false,
                            bool      broadcast_single  = false);

    // Execute 1 step across all worlds (lockstep).
    void step();

    // Execute K steps across all worlds using schedule ("refill" or "lockstep",
    // empty string uses BatchedConfig::schedule).
    void step_window(int window_steps, const std::string& schedule_override = "");

    // Export all worlds' vertex positions in user/input mesh order:
    // out_BxVx3 has shape [num_envs, num_vertices, 3].
    void get_vertices_batch(double* out_BxVx3) const;

    // Export a single world's vertex positions in user/input mesh order:
    // out_Vx3 has shape [num_vertices, 3].
    void get_env_vertices(int env_id, double* out_Vx3) const;

    // Overwrite one world's FEM/all vertex positions (or inject test perturbations/NaNs):
    // in_Vx3 has shape [num_vertices, 3] in user/input mesh order.
    void set_env_vertices(int env_id, const double* in_Vx3);

    // Export / overwrite ABD 12-DOF affine states: shape [num_envs, num_abd_bodies, 12].
    void get_abd_q_batch(double* out_BxAbdx12) const;
    void set_env_abd_q(int env_id, const double* in_Abdx12);

    // Telemetry & verification:
    // status: 0 = active, 1 = converged, 2 = timeout (newton_iter_cap), 3 = quarantined (NaN/infeasible)
    std::vector<int>    get_env_status() const;
    std::vector<int>    get_env_steps_completed() const;
    std::vector<int>    get_env_newton_iters() const;

    // C2 verification: exact minimum unsigned distance (meters) across surface-surface
    // (within 2*sqrt(dHat) or full BVH) and surface-ground for each world [num_envs].
    std::vector<double> compute_min_distance() const;

    size_t                  vram_allocated_bytes() const;
    const BatchedStepStats& last_stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gipc

#endif  // STIFFGIPC_BATCHED_IPC_H
