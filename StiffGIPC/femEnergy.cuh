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

// [NeoHookeanShell2D] 1:1 mathematically identical 2D plane-stress Neo-Hookean shell
// matching libuipc::NeoHookeanShell2D:
//   mu = E / (2*(1+nu)),  lambda = E*nu / ((1+nu)*(1-nu)),
//   E_tri = (A_0 * h) * [ 0.5 * mu * (tr(C) - ln(det(C)) - 2) + 0.125 * lambda * (ln(det(C)))^2 ]
// where area == A_0 * clothThickness == A_0 * (2 * half_thickness).
__host__ __device__ __forceinline__ double __cal_NeoHookeanShell2D_energy(
    const double3*                vertexes,
    const uint3&                  triangle,
    const __GEIGEN__::Matrix2x2d& dm,
    double                        area,
    double                        mu,
    double                        lambda)
{
    const double3 x0 = vertexes[triangle.x];
    const double3 x1 = vertexes[triangle.y];
    const double3 x2 = vertexes[triangle.z];
    const double  d0 = dm.m[0][0], d2 = dm.m[0][1];
    const double  d1 = dm.m[1][0], d3 = dm.m[1][1];
    const double  e1x = x1.x - x0.x, e1y = x1.y - x0.y, e1z = x1.z - x0.z;
    const double  e2x = x2.x - x0.x, e2y = x2.y - x0.y, e2z = x2.z - x0.z;
    const double  fu0 = e1x * d0 + e2x * d1, fu1 = e1y * d0 + e2y * d1, fu2 = e1z * d0 + e2z * d1;
    const double  fv0 = e1x * d2 + e2x * d3, fv1 = e1y * d2 + e2y * d3, fv2 = e1z * d2 + e2z * d3;
    const double  c00 = fu0 * fu0 + fu1 * fu1 + fu2 * fu2;
    const double  c11 = fv0 * fv0 + fv1 * fv1 + fv2 * fv2;
    const double  c01 = fu0 * fv0 + fu1 * fv1 + fu2 * fv2;
    const double  detC    = fmax(c00 * c11 - c01 * c01, 1.0e-30);
    const double  logDetC = log(detC);
    return area * (0.5 * mu * ((c00 + c11) - logDetC - 2.0) + 0.125 * lambda * logDetC * logDetC);
}

// Register-only exact First Piola-Kirchhoff stress P = [pu, pv] and closed-form
// 6x6 SVD analytical SPD-projected Hessian blocks (Huu, Hvv, Huv, pre-multiplied by sc)
// for 2D plane-stress NeoHookeanShell2D (zero SMEM, zero Jacobi iterations, zero stack spill).
__host__ __device__ __forceinline__ void __eval_NeoHookeanShell2D_grad_hess(
    const double fu[3],
    const double fv[3],
    double       mu,
    double       lambda,
    double       sc,
    bool         want_hess,
    double       pu[3],
    double       pv[3],
    double       Huu[3][3],
    double       Hvv[3][3],
    double       Huv[3][3])
{
    const double c00     = fu[0] * fu[0] + fu[1] * fu[1] + fu[2] * fu[2];
    const double c11     = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2];
    const double c01     = fu[0] * fv[0] + fu[1] * fv[1] + fu[2] * fv[2];
    const double detC    = fmax(c00 * c11 - c01 * c01, 1.0e-30);
    const double invDetC = 1.0 / detC;
    const double logDetC = log(detC);
    const double alpha   = (0.5 * lambda * logDetC - mu) * invDetC;

    const double cuu_p = mu + alpha * c11;
    const double cuv_p = -alpha * c01;
    const double cvv_p = mu + alpha * c00;
#pragma unroll
    for(int r = 0; r < 3; ++r)
    {
        pu[r] = cuu_p * fu[r] + cuv_p * fv[r];
        pv[r] = cuv_p * fu[r] + cvv_p * fv[r];
    }
    if(!want_hess)
        return;

    // Closed-form 2x2 eigendecomposition of C = F^T F = V diag(s1_sq, s2_sq) V^T
    const double m_c   = 0.5 * (c00 + c11);
    const double d_c   = 0.5 * (c00 - c11);
    const double h_c   = hypot(d_c, c01);
    const double s1_sq = fmax(m_c + h_c, 1.0e-30);
    const double s2_sq = fmax(m_c - h_c, 1.0e-30);
    const double sig1  = sqrt(s1_sq);
    const double sig2  = sqrt(s2_sq);

    double v00 = 1.0, v10 = 0.0;
    if(h_c > 1.0e-30)
    {
        if(d_c >= 0.0)
        {
            v00 = sqrt(0.5 * (h_c + d_c) / h_c);
            v10 = c01 / (2.0 * h_c * v00);
        }
        else
        {
            const double mag = sqrt(0.5 * (h_c - d_c) / h_c);
            v10              = (c01 >= 0.0) ? mag : -mag;
            v00              = fabs(c01) / (2.0 * h_c * mag);
        }
    }
    const double v01 = -v10;
    const double v11 = v00;

    // Orthonormal left singular frame U = [u1, u2, u3] in SO(3)
    double u1[3] = {v00 * fu[0] + v10 * fv[0], v00 * fu[1] + v10 * fv[1], v00 * fu[2] + v10 * fv[2]};
    const double n1_sq = u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2];
    if(n1_sq > 1.0e-30)
    {
        const double inv_n1 = 1.0 / sqrt(n1_sq);
        u1[0] *= inv_n1;
        u1[1] *= inv_n1;
        u1[2] *= inv_n1;
    }
    else
    {
        u1[0] = 1.0;
        u1[1] = 0.0;
        u1[2] = 0.0;
    }

    double u2[3] = {v01 * fu[0] + v11 * fv[0], v01 * fu[1] + v11 * fv[1], v01 * fu[2] + v11 * fv[2]};
    const double dot12 = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
    u2[0] -= dot12 * u1[0];
    u2[1] -= dot12 * u1[1];
    u2[2] -= dot12 * u1[2];
    double n2_sq = u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2];
    if(n2_sq > 1.0e-30)
    {
        const double inv_n2 = 1.0 / sqrt(n2_sq);
        u2[0] *= inv_n2;
        u2[1] *= inv_n2;
        u2[2] *= inv_n2;
    }
    else
    {
        // Degenerate rank-1 fallback: construct unit u2 orthogonal to u1
        if(fabs(u1[0]) < 0.9)
        {
            u2[0] = 0.0;
            u2[1] = -u1[2];
            u2[2] = u1[1];
        }
        else
        {
            u2[0] = u1[2];
            u2[1] = 0.0;
            u2[2] = -u1[0];
        }
        const double inv_f = 1.0 / sqrt(u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]);
        u2[0] *= inv_f;
        u2[1] *= inv_f;
        u2[2] *= inv_f;
    }
    const double u3[3] = {u1[1] * u2[2] - u1[2] * u2[1],
                          u1[2] * u2[0] - u1[0] * u2[2],
                          u1[0] * u2[1] - u1[1] * u2[0]};

    // Exact 6-eigenmode decomposition of d^2 Psi / dF^2 + exact SPD clamping
    const double inv_s1_sq = 1.0 / s1_sq;
    const double inv_s2_sq = 1.0 / s2_sq;
    const double inv_s1s2  = 1.0 / (sig1 * sig2);
    const double g_j       = 0.5 * lambda * logDetC - mu;

    const double a11 = mu + (lambda - g_j) * inv_s1_sq;
    const double a22 = mu + (lambda - g_j) * inv_s2_sq;
    const double a12 = lambda * inv_s1s2;
    const double m_a = 0.5 * (a11 + a22);
    const double d_a = 0.5 * (a11 - a22);
    const double h_a = hypot(d_a, a12);

    double ap11 = 0.0, ap22 = 0.0, ap12 = 0.0;
    if(m_a - h_a >= 0.0)
    {
        ap11 = a11;
        ap22 = a22;
        ap12 = a12;
    }
    else if(m_a + h_a > 0.0)
    {
        if(h_a > 1.0e-30)
        {
            const double lam1 = m_a + h_a;
            const double ca2  = (d_a >= 0.0) ? (0.5 * (h_a + d_a) / h_a) : (1.0 - 0.5 * (h_a - d_a) / h_a);
            const double sa2  = 1.0 - ca2;
            const double casa = 0.5 * a12 / h_a;
            ap11              = lam1 * ca2;
            ap22              = lam1 * sa2;
            ap12              = lam1 * casa;
        }
        else
        {
            ap11 = fmax(0.0, a11);
            ap22 = fmax(0.0, a22);
        }
    }

    const double lam_t  = fmax(0.0, mu + g_j * inv_s1s2);
    const double lam_f  = fmax(0.0, mu - g_j * inv_s1s2);
    const double bd     = 0.5 * (lam_f + lam_t);
    const double bo     = 0.5 * (lam_f - lam_t);
    const double lam_n1 = fmax(0.0, mu + g_j * inv_s1_sq);
    const double lam_n2 = fmax(0.0, mu + g_j * inv_s2_sq);

    const double vv_uu_11 = sc * v00 * v00;
    const double vv_uu_12 = sc * v00 * v01;
    const double vv_uu_22 = sc * v01 * v01;
    const double vv_vv_11 = sc * v10 * v10;
    const double vv_vv_12 = sc * v10 * v11;
    const double vv_vv_22 = sc * v11 * v11;
    const double vv_uv_11 = sc * v00 * v10;
    const double vv_uv_12 = sc * v00 * v11;
    const double vv_uv_21 = sc * v01 * v10;
    const double vv_uv_22 = sc * v01 * v11;

#pragma unroll
    for(int r = 0; r < 3; ++r)
    {
#pragma unroll
        for(int c = 0; c < 3; ++c)
        {
            const double u11 = u1[r] * u1[c];
            const double u22 = u2[r] * u2[c];
            const double u33 = u3[r] * u3[c];
            const double u12 = u1[r] * u2[c];
            const double u21 = u2[r] * u1[c];
            const double k11 = ap11 * u11 + bd * u22 + lam_n1 * u33;
            const double k22 = bd * u11 + ap22 * u22 + lam_n2 * u33;
            const double k12 = ap12 * u12 + bo * u21;
            const double k21 = ap12 * u21 + bo * u12;
            Huu[r][c]        = vv_uu_11 * k11 + vv_uu_12 * (k12 + k21) + vv_uu_22 * k22;
            Hvv[r][c]        = vv_vv_11 * k11 + vv_vv_12 * (k12 + k21) + vv_vv_22 * k22;
            Huv[r][c]        = vv_uv_11 * k11 + vv_uv_12 * k12 + vv_uv_21 * k21 + vv_uv_22 * k22;
        }
    }
}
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
                                                         const int* d_global_offset = nullptr,
                                                         bool   use_neohookean_shell = false,
                                                         double clothMu              = 0.0,
                                                         double clothLambda          = 0.0);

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
                                                 double         strainRate,
                                                 bool           use_neohookean_shell = false,
                                                 double         clothMu              = 0.0,
                                                 double         clothLambda          = 0.0);
double calculateVolum(const double3* vertexes, const uint4& index);

double calculateArea(const double3* vertexes, const uint3& index);
#endif  // ! __FEM_ENERGY_CUH__
