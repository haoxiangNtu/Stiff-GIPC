//
// femEnergy.cuh
// GIPC
//
// created by Kemeng Huang on 2022/12/01
// Copyright (c) 2024 Kemeng Huang. All rights reserved.
//

#pragma once
#ifndef __FEM_ENERGY_CUH__
#define __FEM_ENERGY_CUH__
#include <cstdint>
#include <cuda_runtime.h>
#include "device_launch_parameters.h"
#include "gpu_eigen_libs.cuh"
#include "Eigen/Eigen"
using namespace Eigen;
__device__ __host__ void __calculateDm2D_double(const double3* vertexes,
                                                const uint3&   index,
                                                __GEIGEN__::Matrix2x2d& M);
__device__ __host__ void __calculateDs2D_double(const double3* vertexes,
                                                const uint3&   index,
                                                __GEIGEN__::Matrix3x2d& M);
__device__ __host__ void __calculateDms3D_double(const double3* vertexes,
                                                 const uint4&   index,
                                                 __GEIGEN__::Matrix3x3d& M);
__device__ __GEIGEN__::Matrix6x6d __project_BaraffWitkinStretch_H(const __GEIGEN__::Matrix3x2d& F,
                                                                  double strainRate);
__device__ void __project_StabbleNHK_H_3D(const double3&                sigma,
                                          const __GEIGEN__::Matrix3x3d& U,
                                          const __GEIGEN__::Matrix3x3d& V,
                                          const double&           lengthRate,
                                          const double&           volumRate,
                                          __GEIGEN__::Matrix9x9d& H);

__device__ Eigen::Matrix<double, 9, 9> project_ARAP_H_3D(
    const Eigen::Matrix<double, 3, 1>& Sigma,
    const Eigen::Matrix<double, 3, 3>& U,
    const Eigen::Matrix<double, 3, 3>& V,
    const double&                      lengthRate);

__device__ Eigen::Matrix<double, 3, 3> computePEPF_ARAP_double(
    const Eigen::Matrix<double, 3, 3>& F,
    const Eigen::Matrix<double, 3, 3>& U,
    const Eigen::Matrix<double, 3, 3>& V,
    const double&                      lengthRate);


__device__ __GEIGEN__::Matrix9x9d __project_ANIOSI5_H_3D(
    const __GEIGEN__::Matrix3x3d& F,
    const __GEIGEN__::Matrix3x3d& sigma,
    const __GEIGEN__::Matrix3x3d& U,
    const __GEIGEN__::Matrix3x3d& V,
    const double3&                fiber_direction,
    const double&                 scale,
    const double&                 contract_length);

__device__ __GEIGEN__::Matrix3x3d __computePEPF_StableNHK3D2_double(
    const __GEIGEN__::Matrix3x3d& F, const double& I2, const double& I3, double lengthRate, double volumRate);



__device__ __GEIGEN__::Matrix3x3d __computePEPF_StableNHK3D1_double(
    const __GEIGEN__::Matrix3x3d& F, const double& I2, const double& I3, double lengthRate, double volumRate);


__device__ __GEIGEN__::Matrix3x2d __computePEPF_BaraffWitkinStretch_double(
    const __GEIGEN__::Matrix3x2d& F, double stretchStiff, double shearStiff, double strainRate);
__device__ __GEIGEN__::Matrix3x3d __computePEPF_Aniostropic3D_double(
    const __GEIGEN__::Matrix3x3d& F,
    double3                       fiber_direction,
    const double&                 scale,
    const double&                 contract_length);
__device__ double __cal_BaraffWitkinStretch_energy(const double3* vertexes,
                                                   const uint3&   triangle,
                                                   const __GEIGEN__::Matrix2x2d& triDmInverse,
                                                   const double& area,
                                                   const double& stretchStiff,
                                                   const double& shearhStiff,
                                                   double        strainRate);
__device__ double __cal_StabbleNHK_energy1_3D(const double3* vertexes,
                                             const uint4&   tetrahedra,
                                             const __GEIGEN__::Matrix3x3d& DmInverse,
                                             const double& volume,
                                             const double& lenRate,
                                             const double& volRate);

__device__ double __cal_StabbleNHK_energy2_3D(const double3* vertexes,
                                             const uint4&   tetrahedra,
                                             const __GEIGEN__::Matrix3x3d& DmInverse,
                                             const double& volume,
                                             const double& lenRate,
                                             const double& volRate);

__device__ double __cal_ARAP_energy_3D(const double3*                vertexes,
                                       const uint4&                  tetrahedra,
                                       const __GEIGEN__::Matrix3x3d& DmInverse,
                                       const double&                 volume,
                                       const double&                 lenRate);


void set_bend_phys_scale(double s);   // GIPC_BEND_PHYS (femEnergy.cu)
void PrepareDihedralRestInfo(const double3* rest_vertexes,
                             const uint2*   tri_edges,
                             const uint2*   tri_edge_adj_vertex,
                             int            edge_num,
                             double3*       rest_info_output);
__device__ double __cal_bending_energy(const double3* vertexes,
                                       const double3* rest_vertexes,
                                       const uint2&   edge,
                                       const uint2&   adj,
                                       double         length,
                                       double         bendStiff,
                                       double         theta_p = 0.0,
                                       const double3* hinge_rest_info = nullptr,
                                       int            edge_idx = -1);

// plastic hinge: theta_p[e] += (|dtheta| - yield) * rate * sign(dtheta) wherever the elastic hinge
// angle dtheta = theta - theta_rest - theta_p exceeds the yield angle (rate 1 = perfectly plastic)
void update_bending_plasticity(const double3* vertexes, const double3* rest_vertexes, const uint2* edges,
                               const uint2* edges_adj_vertex, int edgeNum, double* theta_p, double yield_angle,
                               double rate);

// volumetric plasticity (J2 / von Mises on the Hencky strain, linear isotropic hardening), applied between Newton steps as a
// rest-shape update: the elastic deformation of a tet is F_e = Ds * DmInv; where |dev tau| = 2 mu |dev log(Sigma)| exceeds
// sqrt(2/3) (sigma_y + H eps_p) the deviatoric log-stretch is radially returned and DmInv is rewritten so that the returned
// F_e becomes the new elastic state (DmInv' = DmInv V diag(Sigma'/Sigma) V^T). Isochoric: the rest volume stays.
void update_tet_plasticity(const double3* vertexes, const uint4* tetrahedras, __GEIGEN__::Matrix3x3d* DmInverses,
                           const double* lengthRate, double3* plastic, int tetNum);

__device__ double __cal_strainL_energy(Eigen::Vector2d& sigma, double area);


__global__ void _calculate_bending_gradient_hessian(const double3* vertexes,
                                                    const double3* rest_vertexes,
                                                    const uint2* edges,
                                                    const uint2* edges_adj_vertex,
                                                    double3* gradient,
                                                    int      edgeNum,
                                                    double   bendStiff,
                                                    int      global_offset,
                                                    Eigen::Matrix3d* triplet_values,
                                                    int*   row_ids,
                                                    int*   col_ids,
                                                    double IPC_dt,
                                                    int global_hessian_fem_offset,
                                                    const double* theta_p = nullptr,
                                                    const double3* hinge_rest_info = nullptr,
                                                    const int* d_global_offset = nullptr);


#ifdef USE_QUADRATIC_BENDING
// Host function: Precompute Q matrices for quadratic bending
void PrepareQuadBendingQ(const double3*   rest_vertexes,
                         const uint2*     tri_edges,
                         const uint2*     tri_edge_adj_vertex,
                         int              edge_num,
                         Eigen::Matrix4d* Q_output);

// Device function: Calculate quadratic bending energy
__device__ double __cal_quad_bending_energy(const double3* vertexes,
                                            const double3* rest_vertexes,
                                            const uint2&   edge,
                                            const uint2&   adj,
                                            const Eigen::Matrix4d& Q,
                                            double                 bendStiff);

__global__ void _calculate_quad_bending_gradient_hessian(const double3* vertexes,
                                                         const double3* rest_vertexes,
                                                         const uint2* edges,
                                                         const uint2* edges_adj_vertex,
                                                         const Eigen::Matrix4d* quad_bending_Q,
                                                         double3* gradient,
                                                         int      edgeNum,
                                                         double   bendStiff,
                                                         int      global_offset,
                                                         Eigen::Matrix3d* triplet_values,
                                                         int*   row_ids,
                                                         int*   col_ids,
                                                         double IPC_dt,
                                                         int global_hessian_fem_offset,
                                                         const int* d_global_offset = nullptr);
#endif

__global__ void _calculate_triangle_fem_strain_limiting_gradient_hessian(
    __GEIGEN__::Matrix2x2d* trimInverses,
    const double3*          vertexes,
    const uint3*            triangles,
    __GEIGEN__::Matrix9x9d* Hessians,
    uint32_t                offset,
    const double*           area,
    double3*                gradient,
    int                     triangleNum,
    Eigen::Matrix3d*        U3x2,
    Eigen::Matrix2d*        V3x2,
    Eigen::Vector2d*        S3x2,
    double                  IPC_dt);

__device__ __GEIGEN__::Matrix9x12d __computePFDsPX3D_double(const __GEIGEN__::Matrix3x3d& InverseDm);

__device__ __GEIGEN__::Matrix6x12d __computePFDsPX3D_6x12_double(const __GEIGEN__::Matrix2x2d& InverseDm);

__device__ __GEIGEN__::Matrix6x9d __computePFDsPX3D_6x9_double(const __GEIGEN__::Matrix2x2d& InverseDm);

__device__ __GEIGEN__::Matrix3x6d __computePFDsPX3D_3x6_double(const double& InverseDm);

__device__ __GEIGEN__::Matrix9x12d __computePFDmPX3D_double(
    const __GEIGEN__::Matrix12x9d& PDmPx,
    const __GEIGEN__::Matrix3x3d&  Ds,
    const __GEIGEN__::Matrix3x3d&  DmInv);

__device__ __GEIGEN__::Matrix6x12d __computePFDmPX3D_6x12_double(
    const __GEIGEN__::Matrix12x4d& PDmPx,
    const __GEIGEN__::Matrix3x2d&  Ds,
    const __GEIGEN__::Matrix2x2d&  DmInv);

__device__ __GEIGEN__::Matrix3x6d __computePFDmPX3D_3x6_double(
    const __GEIGEN__::Vector6& PDmPx, const double3& Ds, const double& DmInv);

__device__ __GEIGEN__::Matrix6x9d __computePFDmPX3D_6x9_double(
    const __GEIGEN__::Matrix9x4d& PDmPx,
    const __GEIGEN__::Matrix3x2d& Ds,
    const __GEIGEN__::Matrix2x2d& DmInv);

__device__ __GEIGEN__::Matrix9x12d __computePFPX3D_double(const __GEIGEN__::Matrix3x3d& InverseDm);

__device__ Eigen::Matrix<double, 9, 12> __computePFPX3D_Eigen_double(const __GEIGEN__::Matrix3x3d& InverseDm);

__global__ void _calculate_fem_gradient_hessian(__GEIGEN__::Matrix3x3d* DmInverses,
                                                const double3* vertexes,
                                                const uint4*   tetrahedras,
                                                const double* volume,
                                                double3*      gradient,
                                                int           tetrahedraNum,
                                                const double* lenRate,
                                                const double* volRate,
                                                //uint4*        tet_ids,
                                                int           global_offset,
                                                Eigen::Matrix3d* triplet_values,
                                                int*             row_ids,
                                                int*             col_ids,
                                                double           IPC_dt,
                                                int global_hessian_fem_offset,
                                                const int* tet_to_abd_body /* nullable */,
                                                const int* d_global_offset = nullptr);
// [nv-port 7] same contract, structured dF/dx products (STIFF_FEM_DENSE=1 selects the dense kernel)
__global__ void _calculate_fem_gradient_hessian_sparse(__GEIGEN__::Matrix3x3d* DmInverses,
                                                const double3* vertexes,
                                                const uint4*   tetrahedras,
                                                const double* volume,
                                                double3*      gradient,
                                                int           tetrahedraNum,
                                                const double* lenRate,
                                                const double* volRate,
                                                //uint4*        tet_ids,
                                                int           global_offset,
                                                Eigen::Matrix3d* triplet_values,
                                                int*             row_ids,
                                                int*             col_ids,
                                                double           IPC_dt,
                                                int global_hessian_fem_offset,
                                                const int* tet_to_abd_body /* nullable */,
                                                const int* d_global_offset = nullptr);
__global__ void _calculate_triangle_fem_gradient_hessian(__GEIGEN__::Matrix2x2d* trimInverses,
                                                         const double3* vertexes,
                                                         const uint3* triangles,
                                                         const double* area,
                                                         double3*      gradient,
                                                         int    triangleNum,
                                                         double stretchStiff,
                                                         double shearhStiff,
                                                         double IPC_dt,
                                                         int    global_offset,
                                                         Eigen::Matrix3d* triplet_values,
                                                         int*   row_ids,
                                                         int*   col_ids,
                                                         double strainRate,
                                                         int global_hessian_fem_offset,
                                                         const int* d_global_offset = nullptr);

__global__ void _calculate_triangle_fem_deformationF(__GEIGEN__::Matrix2x2d* trimInverses,
                                                     const double3* vertexes,
                                                     const uint3*   triangles,
                                                     int            triangleNum,
                                                     Eigen::Matrix<double, 3, 2>* F3x2);


__global__ void _calculate_fem_gradient(__GEIGEN__::Matrix3x3d* DmInverses,
                                        const double3*          vertexes,
                                        const uint4*            tetrahedras,
                                        const double*           volume,
                                        double3*                gradient,
                                        int                     tetrahedraNum,
                                        double*                  lenRate,
                                        double*                  volRate,
                                        double                  dt);
__global__ void _calculate_triangle_fem_gradient(__GEIGEN__::Matrix2x2d* trimInverses,
                                                 const double3* vertexes,
                                                 const uint3*   triangles,
                                                 const double*  area,
                                                 double3*       gradient,
                                                 int            triangleNum,
                                                 double         stretchStiff,
                                                 double         shearhStiff,
                                                 double         IPC_dt,
                                                 double         strainRate);
double calculateVolum(const double3* vertexes, const uint4& index);

double calculateArea(const double3* vertexes, const uint3& index);
#endif  // ! __FEM_ENERGY_CUH__
