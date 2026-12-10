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
    int         num_envs             = 1;
    std::string schedule             = "refill";  // "refill" or "lockstep"
    int         initial_dcd_cap      = 256;
    int         initial_ccd_cap      = 512;
    int         initial_lr_cap       = 768;
    int         pcg_check_interval   = 8;
    bool        enable_multilevel_mas = true;
    int         cuda_device          = 0;
};

struct BatchedStepStats
{
    int      num_envs                = 0;
    int      window_steps            = 0;
    uint64_t total_env_steps         = 0;
    uint64_t total_newton_rounds     = 0;
    uint64_t total_active_env_newton = 0;
    uint64_t total_pcg_iters         = 0;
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
    int num_vertices() const;
    int num_fem_vertices() const;
    int num_abd_bodies() const;
    int num_revolute_drives() const;
    int num_prismatic_drives() const;
    int num_total_drives() const;

    // Optional per-world prismatic joint world-space axis override:
    // world_axes_Bx3 has shape [num_envs, 3] row-major.
    void set_prismatic_joint_axes(int prismatic_joint_idx,
                                  const double* world_axes_Bx3);

    // Set single-step drive targets for all worlds:
    // targets_BxD has shape [num_envs, num_revolute_drives + num_prismatic_drives].
    void set_drive_targets(const double* targets_BxD);

    // Pre-stage multi-step window drive targets on GPU:
    // targets_KxBxD has shape [window_steps, num_envs, num_total_drives] row-major.
    void set_window_controls(const double* targets_KxBxD, int window_steps);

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
