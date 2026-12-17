#pragma once
#ifndef STIFFGIPC_BATCHED_TEMPLATE_HOST_H
#define STIFFGIPC_BATCHED_TEMPLATE_HOST_H

#include <cstdint>
#include <vector>
#include <Eigen/Core>
#include <cuda_runtime.h>
#include "mlbvh.cuh"
#include "gpu_eigen_libs.cuh"
#include "abd_system/abd_jacobi_matrix.h"
#include "abd_system/abd_joint_constraint.h"
#include "abd_system/abd_driving_joint.h"
#include "magnetics/magnetic_dipole_system.cuh"

namespace gipc
{

struct BatchedSceneTemplateHost
{
    // Global timestep & physical parameters
    double          dt               = 1e-2;
    double          velocity_damping = 0.0;
    double3         gravity          = make_double3(0.0, -9.8, 0.0);
    double3         ground_normal    = make_double3(0.0, 1.0, 0.0);
    double          ground_offset    = 0.0;
    bool            has_ground       = true;

    double          friction_rate    = 0.4;
    double          gd_friction_rate = 0.4;

    double          cloth_stretch_stiff  = 0.0;
    double          cloth_shear_stiff    = 0.0;
    double          cloth_mu             = 0.0;
    double          cloth_lambda         = 0.0;
    bool            use_neohookean_shell = false;
    double          bend_stiff           = 0.0;
    double          strain_rate          = 100.0;

    double          abd_kappa                       = 1e8;
    double          joint_strength_ratio            = 100.0;
    double          revolute_driving_strength_ratio = 100.0;
    double          prismatic_strength_ratio        = 100.0;
    double          prismatic_driving_strength_ratio = 100.0;
    double          max_revolute_step_per_frame     = 0.1;
    double          max_prismatic_step_per_frame    = 0.002;

    // Contact & solver thresholds (extracted from finalized single-env GIPC)
    double          dHat                 = 1e-6;  // squared contact distance (m^2)
    double          fDhat                = 1e-6;  // epsv^2 (m^2/s^2)
    double          dTol                 = 1e-18;
    double          bbox_diag_size2      = 1.0;
    double          eff_bbox_diag_size2  = 1.0;
    double          mean_mass            = 1e-3;
    double          suggest_kappa        = 1e4;
    double          max_kappa            = 1e6;

    double          newton_tol           = 1e-2;
    double          newton_velocity_tol  = 0.0;
    int             newton_iter_cap      = 128;
    double          pcg_tol              = 1e-4;
    double          pcg_max_iter_ratio   = 0.3;
    int             line_search_max_iter = 64;
    double          energy_abs_tol       = 0.0;
    double          energy_rel_tol       = 0.0;
    bool            skip_all_collision   = false;

    // Counts & offsets
    int             num_verts          = 0;
    int             abd_vert_offset    = 0;
    int             abd_vert_num       = 0;
    int             fem_vert_offset    = 0;
    int             fem_vert_num       = 0;
    int             abd_body_num       = 0;
    int             fem_body_num       = 0;
    int             collision_body_num = 0;

    // Per-vertex host arrays (size = num_verts, engine internal METIS order)
    std::vector<double3> rest_vertices;
    std::vector<double3> init_vertices;
    std::vector<double>  masses;
    std::vector<int>     apply_gravity;
    std::vector<int>     boundary_type;
    std::vector<int>     point_id_to_body_id;
    std::vector<int>     vertex_metis_to_input;

    // Per-body collision metadata
    std::vector<int>     body_id_to_is_fem;      // [collision_body_num]
    std::vector<int>     collision_skip_matrix;  // [collision_body_num^2]
    std::vector<int>     ground_skip_body;       // [collision_body_num]

    // Optional per-vertex friction tables (empty = use global friction_rate / gd_friction_rate)
    std::vector<double>  vert_mu;                // [num_verts]
    std::vector<double>  vert_mu_gd;             // [num_verts]

    // Volumetric FEM tets (only FEM tets, vertex IDs remain global engine IDs in [fem_vert_offset, num_verts))
    std::vector<uint4>                  fem_tets;
    std::vector<__GEIGEN__::Matrix3x3d> fem_dm_inv;
    std::vector<double>                 fem_vol;
    std::vector<double>                 fem_len_rate;
    std::vector<double>                 fem_vol_rate;

    // Cloth shell triangles & quadratic bending hinges
    std::vector<uint3>                  tris;
    std::vector<__GEIGEN__::Matrix2x2d> tri_dm_inv;
    std::vector<double>                 tri_area;
    std::vector<uint2>                  tri_edges;
    std::vector<uint2>                  tri_edge_adj;
    std::vector<Eigen::Matrix4d>        quad_bending_Q;
    bool                                use_dihedral_bending = false;

    // METIS MAS 16-vertex cluster mapping for FEM vertices
    int              metis_part_offset = 0;       // number of 16-vertex banks
    std::vector<int> partId_map_real;             // [metis_part_offset * 16] -> local FEM vert (-1 if pad)
    std::vector<int> real_map_partId;             // [fem_vert_num] -> slot in partId_map_real

    // ABD rigid bodies & articulated constraints/drives
    std::vector<Eigen::Matrix<double, 12, 1>>   abd_init_q;
    std::vector<ABDJacobiDyadicMass>            abd_mass;
    std::vector<Eigen::Matrix<double, 12, 12>>  abd_mass_inv;
    std::vector<double>                         abd_scalar_mass;
    std::vector<double>                         abd_volume;
    std::vector<Eigen::Matrix<double, 12, 1>>   abd_gravity_acc;
    std::vector<int>                            abd_is_fixed;
    std::vector<double3>                        abd_point_xbar;  // [abd_vert_num]

    std::vector<JointConstraintGPUData>         joints;
    std::vector<RevoluteDrivingGPUData>         rev_drives;
    std::vector<double>                         rev_ctrl_sr;
    std::vector<double>                         rev_init_ctrl_target;
    std::vector<PrismaticJointGPUData>          pris_joints;
    std::vector<PrismaticDrivingGPUData>        pris_drives;
    std::vector<double>                         pris_ctrl_sr;
    std::vector<double>                         pris_init_ctrl_target;

    // Variational multi-dipole permanent magnets
    double                                      mag_scale = 1.0;
    double                                      mag_eps   = 1e-5;
    double                                      mag_r_on  = 0.0;
    double                                      mag_r_off = 0.0;
    std::vector<MagneticSubDipoleGPU>           mag_dipoles;
    std::vector<MagneticDipolePairGPU>          mag_pairs;
    std::vector<MagneticBodyPairGPU>            mag_body_pairs;

    // Surface mesh & shared LBVH topology
    std::vector<uint32_t> surf_verts;
    std::vector<uint3>    surf_faces;
    std::vector<uint2>    surf_edges;

    int                   f_bvh_leaf_num = 0;
    std::vector<Node>     f_bvh_nodes;
    std::vector<NodeMeta> f_bvh_meta;

    int                   e_bvh_leaf_num = 0;
    std::vector<Node>     e_bvh_nodes;
    std::vector<NodeMeta> e_bvh_meta;
};

}  // namespace gipc

#endif  // STIFFGIPC_BATCHED_TEMPLATE_HOST_H
