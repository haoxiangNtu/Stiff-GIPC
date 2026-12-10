#include "batched/batched_ipc.h"
#include "batched/batched_template_host.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

#include <cuda_runtime.h>
#include <Eigen/Dense>
#include <muda/ext/eigen/evd.h>

#include "ACCD.cuh"
#include "cuda_tools/cuda_tools.h"
#include "eigen_data.h"
#include "femEnergy.cuh"
#include "gpu_eigen_libs.cuh"
#include "mlbvh.cuh"
#include "abd_system/abd_driving_joint.h"
#include "abd_system/abd_energy.h"
#include "abd_system/abd_jacobi_matrix.h"
#include "abd_system/abd_joint_constraint.h"

// External device helpers already compiled in stiffgipc_core (-rdc=true):
extern __device__ int _dType_PT(const double3& v0,
                                const double3& v1,
                                const double3& v2,
                                const double3& v3);
extern __device__ int _dType_EE(const double3& v0,
                                const double3& v1,
                                const double3& v2,
                                const double3& v3);
extern __device__ Eigen::Matrix<double, 9, 9> __project_StabbleNHK_H_3D1_makePD(
    Eigen::Matrix<double, 9, 9>&  H,
    double                        I3,
    const double&                 mu,
    const double&                 lambda,
    const __GEIGEN__::Matrix3x3d& FF);
extern __device__ __GEIGEN__::Matrix6x6d __project_BaraffWitkinShear_H(
    const __GEIGEN__::Matrix3x2d& F);

namespace gipc
{
namespace batched_detail
{

// 64-bit innermost-world interleaved index: [item * B_stride + e]
__host__ __device__ __forceinline__ size_t bidx(size_t item, int e, int B_stride)
{
    return item * static_cast<size_t>(B_stride) + static_cast<size_t>(e);
}

// Conservative FP32 AABB with directed rounding + 1e-6f safety pad around FP64 geometry
struct alignas(8) AABBf
{
    float3 lower;
    float3 upper;

    __host__ __device__ __forceinline__ static AABBf empty()
    {
        AABBf b;
        b.lower = make_float3(1.0e30f, 1.0e30f, 1.0e30f);
        b.upper = make_float3(-1.0e30f, -1.0e30f, -1.0e30f);
        return b;
    }

    __device__ __forceinline__ void include_pt(const double3& p)
    {
        constexpr float kPad = 1.0e-6f;
        const float lx = __double2float_rd(p.x) - kPad;
        const float ly = __double2float_rd(p.y) - kPad;
        const float lz = __double2float_rd(p.z) - kPad;
        const float ux = __double2float_ru(p.x) + kPad;
        const float uy = __double2float_ru(p.y) + kPad;
        const float uz = __double2float_ru(p.z) + kPad;
        lower.x = fminf(lower.x, lx);
        lower.y = fminf(lower.y, ly);
        lower.z = fminf(lower.z, lz);
        upper.x = fmaxf(upper.x, ux);
        upper.y = fmaxf(upper.y, uy);
        upper.z = fmaxf(upper.z, uz);
    }
};

__device__ __forceinline__ AABBf merge_aabbf(const AABBf& a, const AABBf& b)
{
    AABBf r;
    r.lower.x = fminf(a.lower.x, b.lower.x);
    r.lower.y = fminf(a.lower.y, b.lower.y);
    r.lower.z = fminf(a.lower.z, b.lower.z);
    r.upper.x = fmaxf(a.upper.x, b.upper.x);
    r.upper.y = fmaxf(a.upper.y, b.upper.y);
    r.upper.z = fmaxf(a.upper.z, b.upper.z);
    return r;
}

__device__ __forceinline__ bool overlap_aabbf(const AABBf& a, const AABBf& b, float gap)
{
    if(a.lower.x > b.upper.x + gap || b.lower.x > a.upper.x + gap) return false;
    if(a.lower.y > b.upper.y + gap || b.lower.y > a.upper.y + gap) return false;
    if(a.lower.z > b.upper.z + gap || b.lower.z > a.upper.z + gap) return false;
    return true;
}

// ---- Contact derivative helpers (RANK=2 IPC barrier, matching GIPC.cu) ----
__device__ __forceinline__ void pFpx_ee2_col8_d(
    const double3& x0, const double3& x1, const double3& x2, const double3& x3, double d, double out[12])
{
    double t12 = -x1.x + x0.x;
    double t13 = -x1.y + x0.y;
    double t14 = -x1.z + x0.z;
    double t15 = -x2.x + x0.x;
    double t16 = -x2.y + x0.y;
    double t17 = -x2.z + x0.z;
    double t18 = -x3.x + x2.x;
    double t19 = -x3.y + x2.y;
    double t20 = -x3.z + x2.z;
    double t33 = t15 * t19;
    double t34 = t16 * t18;
    double t35 = t15 * t20;
    double t36 = t17 * t18;
    double t37 = t16 * t20;
    double t38 = t17 * t19;
    double t45 = t12 * t19 - (t13 * t18);
    double t46 = t12 * t20 - (t14 * t18);
    double t47 = t13 * t20 - (t14 * t19);
    double t76 = 1.0 / ((t45 * t45 + t46 * t46) + t47 * t47);
    double t78 = (t17 * t45 + t15 * t47) - (t16 * t46);
    double t77 = t76 * t76;
    double t79 = t78 * t78;
    double t82 = (t13 * t45 * 2.0 + t14 * t46 * 2.0) * t77 * t79;
    double t83 = (t12 * t46 * 2.0 + t13 * t47 * 2.0) * t77 * t79;
    double t84 = (t19 * t45 * 2.0 + t20 * t46 * 2.0) * t77 * t79;
    t19        = (t18 * t46 * 2.0 + t19 * t47 * 2.0) * t77 * t79;
    double t86 = (t12 * t45 * 2.0 - (t14 * t47 * 2.0)) * t77 * t79;
    t20        = (t18 * t45 * 2.0 - (t20 * t47 * 2.0)) * t77 * t79;
    t78 *= t76;
    t77    = 1.0 / d * (1.0 / sqrt(t76 * t79));
    out[0] = t77 * (t84 - t78 * ((-t37 + t38) + t47) * 2.0) * -0.5;
    out[1] = t77 * (t20 - t78 * ((-t35 + t36) + t46) * 2.0) * 0.5;
    out[2] = t77 * (t19 + t78 * ((-t33 + t34) + t45) * 2.0) * 0.5;
    out[3] = t77 * (t84 + t78 * (t37 - t38) * 2.0) * 0.5;
    out[4] = t77 * (t20 + t78 * (t35 - t36) * 2.0) * -0.5;
    out[5] = t77 * (t19 - t78 * (t33 - t34) * 2.0) * -0.5;
    t18    = t13 * t17 - (t14 * t16);
    out[6] = t77 * (t82 - t78 * (t18 + t47) * 2.0) * 0.5;
    t20    = t12 * t17 - (t14 * t15);
    out[7] = t77 * (t86 - t78 * (t20 + t46) * 2.0) * -0.5;
    t19    = t12 * t16 - (t13 * t15);
    out[8] = t77 * (t83 + t78 * (t19 + t45) * 2.0) * -0.5;
    out[9]  = t77 * (t82 - t78 * t18 * 2.0) * -0.5;
    out[10] = t77 * (t86 - t78 * t20 * 2.0) * 0.5;
    out[11] = t77 * (t83 + t78 * t19 * 2.0) * 0.5;
}

__device__ __forceinline__ void pFpx_pt2_col8_d(
    const double3& x0, const double3& x1, const double3& x2, const double3& x3, double d, double out[12])
{
    double t2  = 1.0 / d;
    double t12 = -x1.x + x0.x;
    double t13 = -x1.y + x0.y;
    double t14 = -x1.z + x0.z;
    double t15 = -x2.x + x1.x;
    double t16 = -x2.y + x1.y;
    double t17 = -x2.z + x1.z;
    double t18 = -x3.x + x1.x;
    double t19 = -x3.y + x1.y;
    double t20 = -x3.z + x1.z;
    double t21 = -x3.x + x2.x;
    double t22 = -x3.y + x2.y;
    double t23 = -x3.z + x2.z;
    double t33 = t15 * t19 - (t16 * t18);
    double t34 = t15 * t20 - (t17 * t18);
    double t35 = t16 * t20 - (t17 * t19);
    double t44 = 1.0 / ((t33 * t33 + t34 * t34) + t35 * t35);
    double t46 = (t14 * t33 + t12 * t35) - (t13 * t34);
    double t47 = t46 * t46;
    double t49 = 1.0 / sqrt(t44 * t47);
    out[0]     = t2 * t35 * t44 * t46 * t49;
    out[1]     = -t2 * t34 * t44 * t46 * t49;
    out[2]     = t2 * t33 * t44 * t46 * t49;
    double b_d = t44 * t44 * t47;
    t44 *= t46;
    t47    = t2 * t49;
    out[3] = t47 * (b_d * (t22 * t33 * 2.0 + t23 * t34 * 2.0) + t44 * ((t35 + t13 * t23) - t14 * t22) * 2.0) * -0.5;
    out[4] = t47 * (b_d * (t21 * t33 * 2.0 - t23 * t35 * 2.0) + t44 * ((t34 + t12 * t23) - t14 * t21) * 2.0) * 0.5;
    out[5] = t47 * (b_d * (t21 * t34 * 2.0 + t22 * t35 * 2.0) - t44 * ((t33 + t12 * t22) - t13 * t21) * 2.0) * 0.5;
    out[6] = t47 * (t44 * (t13 * t20 - t14 * t19) * 2.0 + b_d * (t19 * t33 * 2.0 + t20 * t34 * 2.0)) * 0.5;
    out[7] = t47 * (t44 * (t12 * t20 - t14 * t18) * 2.0 + b_d * (t18 * t33 * 2.0 - t20 * t35 * 2.0)) * -0.5;
    out[8] = t47 * (t44 * (t12 * t19 - t13 * t18) * 2.0 - b_d * (t18 * t34 * 2.0 + t19 * t35 * 2.0)) * 0.5;
    out[9]  = t47 * (t44 * (t13 * t17 - t14 * t16) * 2.0 + b_d * (t16 * t33 * 2.0 + t17 * t34 * 2.0)) * -0.5;
    out[10] = t47 * (t44 * (t12 * t17 - t14 * t15) * 2.0 + b_d * (t15 * t33 * 2.0 - t17 * t35 * 2.0)) * 0.5;
    out[11] = t47 * (t44 * (t12 * t16 - t13 * t15) * 2.0 - b_d * (t15 * t34 * 2.0 + t16 * t35 * 2.0)) * -0.5;
}

__device__ __forceinline__ void pFpx_pe2_col3_d(
    const double3& x0, const double3& x1, const double3& x2, double d, double out[9])
{
    double t8  = 1.0 / d;
    double t18 = -x1.x + x0.x;
    double t19 = -x1.y + x0.y;
    double t20 = -x1.z + x0.z;
    double t21 = -x2.x + x0.x;
    double t22 = -x2.y + x0.y;
    double t23 = -x2.z + x0.z;
    double t24 = -x2.x + x1.x;
    double t25 = -x2.y + x1.y;
    double t26 = -x2.z + x1.z;
    double t43 = 1.0 / ((t24 * t24 + t25 * t25) + t26 * t26);
    double t45 = t18 * t22 - (t19 * t21);
    double t46 = t18 * t23 - (t20 * t21);
    double t47 = t19 * t23 - (t20 * t22);
    double t44 = t43 * t43;
    double t51 = (t45 * t45 + t46 * t46) + t47 * t47;
    double t54 = (x1.x * 2.0 - (x2.x * 2.0)) * t44 * t51;
    double t55 = (x1.y * 2.0 - (x2.y * 2.0)) * t44 * t51;
    double t56 = (x1.z * 2.0 - (x2.z * 2.0)) * t44 * t51;
    t44        = 1.0 / sqrt(t43 * t51);
    t51        = t8 * t43 * t44;
    out[0]     = t51 * (t25 * t45 * 2.0 + t26 * t46 * 2.0) * 0.5;
    out[1]     = t51 * (t24 * t45 * 2.0 - t26 * t47 * 2.0) * -0.5;
    out[2]     = t51 * (t24 * t46 * 2.0 + t25 * t47 * 2.0) * -0.5;
    t51        = t8 * t44;
    out[3]     = t51 * (t54 + t43 * (t22 * t45 * 2.0 + t23 * t46 * 2.0)) * -0.5;
    out[4]     = t51 * (t55 - t43 * (t21 * t45 * 2.0 - t23 * t47 * 2.0)) * -0.5;
    out[5]     = t51 * (t56 - t43 * (t21 * t46 * 2.0 + t22 * t47 * 2.0)) * -0.5;
    out[6]     = t51 * (t54 + t43 * (t19 * t45 * 2.0 + t20 * t46 * 2.0)) * 0.5;
    out[7]     = t51 * (t55 - t43 * (t18 * t45 * 2.0 - t20 * t47 * 2.0)) * 0.5;
    out[8]     = t51 * (t56 - t43 * (t18 * t46 * 2.0 + t19 * t47 * 2.0)) * 0.5;
}

__device__ __forceinline__ void pFpx_pp2_vec6_d(
    const double3& x0, const double3& x1, double d, double out[6])
{
    double t8  = 1.0 / d;
    double t25 = -x1.x + x0.x;
    double t26 = -x1.y + x0.y;
    double t27 = -x1.z + x0.z;
    t25        = 1.0 / sqrt((t25 * t25 + t26 * t26) + t27 * t27);
    t26        = t8 * (x0.x - x1.x) * t25;
    t27        = t8 * (x0.y - x1.y) * t25;
    t25        = t8 * (x0.z - x1.z) * t25;
    out[0]     = t26;
    out[1]     = t27;
    out[2]     = t25;
    out[3]     = -t26;
    out[4]     = -t27;
    out[5]     = -t25;
}

__device__ __forceinline__ double barrier_energy_rank2(double dis2, double Kappa, double dHat)
{
    if(dis2 >= dHat || dis2 <= 0.0) return 0.0;
    const double I5   = dis2 / dHat;
    const double lenE = dis2 - dHat;
    const double ln   = log(I5);
    return Kappa * lenE * lenE * ln * ln;
}

__device__ __forceinline__ double barrier_pk1_scale_rank2(double I5, double Kappa, double dHat)
{
    const double ln = log(I5);
    return 2.0 * (2.0 * Kappa * dHat * dHat * ln * (I5 - 1.0) * (I5 + I5 * ln - 1.0)) / I5;
}

__device__ __forceinline__ double barrier_lambda0_rank2(double I5, double dis2, double Kappa, double dHat)
{
    constexpr double gassThreshold = 1.0e-6;
    const double     x             = (dis2 < gassThreshold * dHat) ? gassThreshold : I5;
    const double     ln            = log(x);
    const double     lam           = -(4.0 * Kappa * dHat * dHat
                                 * (4.0 * x + ln - 3.0 * x * x * ln * ln + 6.0 * x * ln
                                    - 2.0 * x * x + x * ln * ln - 7.0 * x * x * ln - 2.0))
                         / x;
    return lam > 0.0 ? lam : 0.0;
}

// ---- Inline Friction helpers (SFCLAMPING_ORDER == 1, matching FrictionUtils.cuh) ----
namespace bfric
{
using namespace __GEIGEN__;

__device__ __forceinline__ void f0_SF(double x2, double eps_f, double& f0)
{
    f0 = x2 * (-sqrt(x2) / 3.0 + eps_f) / (eps_f * eps_f) + eps_f / 3.0;
}
__device__ __forceinline__ void f1_SF_div_relDXNorm(double x2, double eps_f, double& result)
{
    result = (-sqrt(x2) + 2.0 * eps_f) / (eps_f * eps_f);
}
__device__ __forceinline__ void f2_SF(double x2, double eps_f, double& f2)
{
    f2 = 2.0 * (eps_f - sqrt(x2)) / (eps_f * eps_f);
}

__device__ __forceinline__ void computeTangentBasis_PT(
    const double3& v0, const double3& v1, const double3& v2, const double3& v3, Matrix3x2d& basis)
{
    double3 v12   = __minus(v2, v1);
    double3 v12_n = __normalized(v12);
    double3 c     = __normalized(__v_vec_cross(__v_vec_cross(v12, __minus(v3, v1)), v12));
    basis.m[0][0] = v12_n.x; basis.m[1][0] = v12_n.y; basis.m[2][0] = v12_n.z;
    basis.m[0][1] = c.x;     basis.m[1][1] = c.y;     basis.m[2][1] = c.z;
}

__device__ __forceinline__ void computeClosestPoint_PT(
    const double3& v0, const double3& v1, const double3& v2, const double3& v3, double2& beta)
{
    double3    v12 = __minus(v2, v1);
    double3    v13 = __minus(v3, v1);
    Matrix2x2d btb;
    btb.m[0][0] = __squaredNorm(v12);
    btb.m[0][1] = __v_vec_dot(v12, v13);
    btb.m[1][0] = btb.m[0][1];
    btb.m[1][1] = __squaredNorm(v13);
    Matrix2x2d btb_inv;
    __Inverse2x2(btb, btb_inv);
    double3 v10 = __minus(v0, v1);
    double2 b   = make_double2(__v_vec_dot(v12, v10), __v_vec_dot(v13, v10));
    beta.x      = btb_inv.m[0][0] * b.x + btb_inv.m[0][1] * b.y;
    beta.y      = btb_inv.m[1][0] * b.x + btb_inv.m[1][1] * b.y;
}

__device__ __forceinline__ void computeTangentBasis_EE(
    const double3& v0, const double3& v1, const double3& v2, const double3& v3, Matrix3x2d& basis)
{
    double3 v01   = __minus(v1, v0);
    double3 v01_n = __normalized(v01);
    double3 c     = __normalized(__v_vec_cross(__v_vec_cross(v01, __minus(v3, v2)), v01));
    basis.m[0][0] = v01_n.x; basis.m[1][0] = v01_n.y; basis.m[2][0] = v01_n.z;
    basis.m[0][1] = c.x;     basis.m[1][1] = c.y;     basis.m[2][1] = c.z;
}

__device__ __forceinline__ void computeClosestPoint_EE(
    const double3& v0, const double3& v1, const double3& v2, const double3& v3, double2& gamma)
{
    double3    e20 = __minus(v0, v2);
    double3    e01 = __minus(v1, v0);
    double3    e23 = __minus(v3, v2);
    Matrix2x2d cM;
    cM.m[0][0] = __squaredNorm(e01);
    cM.m[0][1] = -__v_vec_dot(e23, e01);
    cM.m[1][0] = cM.m[0][1];
    cM.m[1][1] = __squaredNorm(e23);
    Matrix2x2d cM_inv;
    __Inverse2x2(cM, cM_inv);
    double2 rhs = make_double2(-__v_vec_dot(e20, e01), __v_vec_dot(e20, e23));
    gamma.x     = cM_inv.m[0][0] * rhs.x + cM_inv.m[0][1] * rhs.y;
    gamma.y     = cM_inv.m[1][0] * rhs.x + cM_inv.m[1][1] * rhs.y;
}

__device__ __forceinline__ void computeTangentBasis_PE(
    const double3& v0, const double3& v1, const double3& v2, Matrix3x2d& basis)
{
    double3 v12   = __minus(v2, v1);
    double3 v12_n = __normalized(v12);
    double3 c     = __normalized(__v_vec_cross(v12, __minus(v0, v1)));
    basis.m[0][0] = v12_n.x; basis.m[1][0] = v12_n.y; basis.m[2][0] = v12_n.z;
    basis.m[0][1] = c.x;     basis.m[1][1] = c.y;     basis.m[2][1] = c.z;
}

__device__ __forceinline__ void computeClosestPoint_PE(
    const double3& v0, const double3& v1, const double3& v2, double& yita)
{
    double3 e12 = __minus(v2, v1);
    yita        = __v_vec_dot(__minus(v0, v1), e12) / __squaredNorm(e12);
}

__device__ __forceinline__ void computeTangentBasis_PP(
    const double3& v0, const double3& v1, Matrix3x2d& basis)
{
    double3 v01    = __minus(v1, v0);
    double3 xCross = make_double3(0.0, -v01.z, v01.y);
    double3 yCross = make_double3(v01.z, 0.0, -v01.x);
    if(__squaredNorm(xCross) > __squaredNorm(yCross))
    {
        double3 xn    = __normalized(xCross);
        double3 c     = __normalized(__v_vec_cross(v01, xCross));
        basis.m[0][0] = xn.x; basis.m[1][0] = xn.y; basis.m[2][0] = xn.z;
        basis.m[0][1] = c.x;  basis.m[1][1] = c.y;  basis.m[2][1] = c.z;
    }
    else
    {
        double3 yn    = __normalized(yCross);
        double3 c     = __normalized(__v_vec_cross(v01, yCross));
        basis.m[0][0] = yn.x; basis.m[1][0] = yn.y; basis.m[2][0] = yn.z;
        basis.m[0][1] = c.x;  basis.m[1][1] = c.y;  basis.m[2][1] = c.z;
    }
}

// Exact 2x2 symmetric PSD eigendecomposition: M = [[m00, m01], [m01, m11]]
__device__ __forceinline__ void sym_eig_pd_2x2(
    double m00, double m01, double m11,
    double& lam0, double2& vec0,
    double& lam1, double2& vec1)
{
    const double tr   = m00 + m11;
    const double diff = m00 - m11;
    const double disc = sqrt(diff * diff + 4.0 * m01 * m01);
    const double e0   = 0.5 * (tr + disc);
    const double e1   = 0.5 * (tr - disc);
    lam0              = (e0 > 0.0) ? e0 : 0.0;
    lam1              = (e1 > 0.0) ? e1 : 0.0;
    if(fabs(m01) > 1.0e-15)
    {
        double vx = m01;
        double vy = e0 - m00;
        double n  = sqrt(vx * vx + vy * vy);
        vec0      = (n > 0.0) ? make_double2(vx / n, vy / n) : make_double2(1.0, 0.0);
        vec1      = make_double2(-vec0.y, vec0.x);
    }
    else if(m00 >= m11)
    {
        vec0 = make_double2(1.0, 0.0);
        vec1 = make_double2(0.0, 1.0);
    }
    else
    {
        vec0 = make_double2(0.0, 1.0);
        vec1 = make_double2(1.0, 0.0);
    }
}
}  // namespace bfric

__device__ __forceinline__ void make_pd_9x9(Matrix9x9& mat)
{
    Vector9   evals;
    Matrix9x9 evecs;
    muda::eigen::evd<Float, 9>(mat, evals, evecs);
    for(int i = 0; i < 9; ++i)
        if(evals(i) < Float(0))
            evals(i) = Float(0);
    mat = evecs * evals.asDiagonal() * evecs.transpose();
}

// Robust 12x12 SPD Cholesky inverse (L L^T = A -> A^{-1}) with tiny diagonal safety floor
__device__ __forceinline__ void invert_spd_12x12(const double A[144], double Ainv[144])
{
    double L[12][12];
#pragma unroll
    for(int i = 0; i < 12; ++i)
#pragma unroll
        for(int j = 0; j < 12; ++j)
            L[i][j] = 0.0;

    double tr = 0.0;
#pragma unroll
    for(int i = 0; i < 12; ++i)
        tr += fabs(A[i * 12 + i]);
    const double reg = fmax(1.0e-14 * (tr / 12.0), 1.0e-18);

    for(int i = 0; i < 12; ++i)
    {
        for(int j = 0; j <= i; ++j)
        {
            double s = 0.5 * (A[i * 12 + j] + A[j * 12 + i]);
            for(int k = 0; k < j; ++k)
                s -= L[i][k] * L[j][k];
            if(i == j)
                L[i][i] = sqrt(fmax(s, reg));
            else
                L[i][j] = s / L[j][j];
        }
    }

    // Invert lower-triangular L in-place into Linv
    double Linv[12][12];
#pragma unroll
    for(int i = 0; i < 12; ++i)
#pragma unroll
        for(int j = 0; j < 12; ++j)
            Linv[i][j] = 0.0;

    for(int i = 0; i < 12; ++i)
    {
        Linv[i][i] = 1.0 / L[i][i];
        for(int j = 0; j < i; ++j)
        {
            double s = 0.0;
            for(int k = j; k < i; ++k)
                s += L[i][k] * Linv[k][j];
            Linv[i][j] = -s / L[i][i];
        }
    }

    // Ainv = L^{-T} L^{-1}
    for(int i = 0; i < 12; ++i)
    {
        for(int j = i; j < 12; ++j)
        {
            double s = 0.0;
            for(int k = j; k < 12; ++k)
                s += Linv[k][i] * Linv[k][j];
            Ainv[i * 12 + j] = s;
            Ainv[j * 12 + i] = s;
        }
    }
}

__device__ __forceinline__ int mas_sym_idx16(int r, int c)  // 0 <= r <= c < 16
{
    return 16 * r - (r * (r + 1)) / 2 + c;
}

// Per-world prismatic axis override (6 x Vector3 in parent/child material frames)
struct PrismaticAxisOverride
{
    double3 tp_bar;
    double3 tq_bar;
    double3 np_bar;
    double3 nq_bar;
    double3 bp_bar;
    double3 bq_bar;
};

// Read-only single-copy GPU SceneTemplate (POD view passed by value to kernels)
struct DeviceSceneTemplate
{
    double  dt;
    double  velocity_damping;
    double3 gravity;
    double3 ground_normal;
    double  ground_offset;
    int     has_ground;

    double  friction_rate;
    double  gd_friction_rate;
    double  cloth_stretch_stiff;
    double  cloth_shear_stiff;
    double  bend_stiff;
    double  strain_rate;

    double  abd_kappa;
    double  joint_strength_ratio;
    double  revolute_driving_strength_ratio;
    double  prismatic_strength_ratio;
    double  prismatic_driving_strength_ratio;
    double  max_revolute_step_per_frame;
    double  max_prismatic_step_per_frame;

    double  dHat;
    double  dHat_sqrt;
    double  fDhat;
    double  dTol;
    double  eff_bbox_diag_size2;
    double  suggest_kappa;
    double  max_kappa;
    double  newton_disp_tol;
    int     newton_iter_cap;
    double  pcg_tol;
    int     pcg_max_iters;
    int     line_search_max_iter;
    double  energy_abs_tol;
    double  energy_rel_tol;
    int     skip_all_collision;

    int     num_verts;
    int     abd_vert_offset;
    int     abd_vert_num;
    int     fem_vert_offset;
    int     fem_vert_num;
    int     abd_body_num;
    int     fem_body_num;
    int     collision_body_num;
    int     total_dofs;  // 12 * abd_body_num + 3 * fem_vert_num

    // Vertex & body tables
    const double3* rest_vertices;
    const double3* init_vertices;
    const double*  masses;
    const int*     apply_gravity;
    const int*     boundary_type;
    const int*     point_id_to_body_id;
    const int*     body_id_to_is_fem;
    const int*     collision_skip_matrix;
    const int*     ground_skip_body;

    // Volumetric FEM tets
    int                           num_fem_tets;
    const uint4*                  fem_tets;
    const __GEIGEN__::Matrix3x3d* fem_dm_inv;
    const double*                 fem_vol;
    const double*                 fem_len_rate;
    const double*                 fem_vol_rate;
    const int*                    tet_bsr_slots;  // [num_fem_tets * 16] -> FEM BSR block slot
    const int*                    tet_color_order;

    // Cloth triangles & hinges
    int                           num_tris;
    const uint3*                  tris;
    const __GEIGEN__::Matrix2x2d* tri_dm_inv;
    const double*                 tri_area;
    const int*                    tri_bsr_slots;  // [num_tris * 9]
    const int*                    tri_color_order;

    int                           num_hinges;
    const uint2*                  tri_edges;
    const uint2*                  tri_edge_adj;
    const Eigen::Matrix4d*        quad_bending_Q;
    const int*                    hinge_bsr_slots;  // [num_hinges * 16]
    const int*                    hinge_color_order;

    // FEM full symmetric 3x3 BSR sparsity
    int        fem_bsr_nnz;
    const int* fem_bsr_row_ptr;    // [fem_vert_num + 1]
    const int* fem_bsr_col_idx;    // [fem_bsr_nnz]
    const int* fem_bsr_diag_slot;  // [fem_vert_num]

    // FEM 3-level 48x48 (16-node) MAS hierarchy
    int        num_l0_clusters;
    int        num_l1_clusters;
    int        num_l2_clusters;
    int        enable_multilevel_mas;
    const int* l0_slot_to_fem_vert;    // [num_l0_clusters * 16] -> local FEM vert (-1 if pad)
    const int* fem_vert_to_l0_slot;    // [fem_vert_num] -> c0 * 16 + s0
    const int* l0_sym_to_bsr_slot;     // [num_l0_clusters * 136] -> FEM BSR slot (-1 if none)
    // Coarse L1 aggregation CSR: for each (c1, sym_idx_136), range of FEM BSR slots to sum
    const int* l1_agg_row_ptr;         // [num_l1_clusters * 136 + 1]
    const int* l1_agg_bsr_slots;
    const int* l1_diag_l0_cluster;     // [num_l1_clusters * 16] -> l0 cluster id (-1 if pad)
    // Coarse L2 aggregation CSR: for each (c2, sym_idx_136), range of L1 (c1, sym_idx) or BSR slots to sum
    const int* l2_agg_row_ptr;         // [num_l2_clusters * 136 + 1]
    const int* l2_agg_bsr_slots;
    const int* l2_diag_l1_cluster;     // [num_l2_clusters * 16] -> l1 cluster id (-1 if pad)

    // ABD rigid bodies & fixed-joint-graph 12x12 BSR sparsity
    const double*                      abd_init_q;       // [abd_body_num * 12]
    const ABDJacobiDyadicMass*         abd_mass;         // [abd_body_num]
    const Eigen::Matrix<double,12,12>* abd_mass_inv;     // [abd_body_num]
    const double*                      abd_scalar_mass;  // [abd_body_num]
    const double*                      abd_volume;       // [abd_body_num]
    const double*                      abd_gravity_acc;  // [abd_body_num * 12]
    const int*                         abd_is_fixed;     // [abd_body_num]
    const double3*                     abd_point_xbar;   // [abd_vert_num]
    const int*                         abd_body_v_off;   // [abd_body_num + 1] contiguous ABD vertex spans

    int        abd_bsr_nnz;
    const int* abd_bsr_row_ptr;    // [abd_body_num + 1]
    const int* abd_bsr_col_idx;    // [abd_bsr_nnz]
    const int* abd_bsr_diag_slot;  // [abd_body_num]

    int                            num_joints;
    const JointConstraintGPUData*  joints;
    const int4*                    joint_bsr_slots;  // (pp, pc, cp, cc)
    const int*                     joint_color_order;

    int                            num_rev_drives;
    const RevoluteDrivingGPUData*  rev_drives;
    const double*                  rev_ctrl_sr;
    const int4*                    rev_bsr_slots;
    const int*                     rev_color_order;

    int                            num_pris_joints;
    const PrismaticJointGPUData*   pris_joints;
    const int4*                    pris_j_bsr_slots;
    const int*                     pris_j_color_order;

    int                            num_pris_drives;
    const PrismaticDrivingGPUData* pris_drives;
    const double*                  pris_ctrl_sr;
    const int4*                    pris_d_bsr_slots;
    const int*                     pris_d_color_order;

    // Surface mesh & shared LBVH topology
    int             num_surf_verts;
    const uint32_t* surf_verts;
    int             num_surf_faces;
    const uint3*    surf_faces;
    int             num_surf_edges;
    const uint2*    surf_edges;

    int             f_bvh_leaf_num;
    const Node*     f_bvh_nodes;
    const NodeMeta* f_bvh_meta;

    int             e_bvh_leaf_num;
    const Node*     e_bvh_nodes;
    const NodeMeta* e_bvh_meta;
};

// Interleaved world state view (POD passed by value to kernels)
struct DeviceWorldState
{
    int B;
    int B_stride;

    // FEM state [3 * fem_vert_num * B_stride]
    double* fem_x;
    double* fem_x_prev;
    double* fem_x_tilde;
    double* fem_x_temp;
    double* fem_v;
    double* fem_x_step_start;
    double* fem_x_prev_step_start;
    double* fem_v_step_start;

    // ABD state [12 * abd_body_num * B_stride]
    double* abd_q;
    double* abd_q_prev;
    double* abd_q_tilde;
    double* abd_q_temp;
    double* abd_q_v;
    double* abd_q_step_start;
    double* abd_q_prev_step_start;
    double* abd_q_v_step_start;

    // Per-world drive runtime state [num_rev * B_stride], [num_pris * B_stride]
    double* rev_target_angle;
    double* rev_stiffness;
    int*    rev_limit_active;
    double* rev_target_step_start;
    double* rev_stiff_step_start;
    int*    rev_limit_step_start;

    double* pris_target_dist;
    double* pris_stiffness;
    double* pris_target_step_start;
    double* pris_stiff_step_start;

    // Optional per-world prismatic axis override [num_pris_joints * B_stride] (nullptr if unset)
    PrismaticAxisOverride* pris_axes_override;

    // Control targets: single-step [num_total_drives * B_stride] and window [window_cap * num_total_drives * B_stride]
    double* ctrl_current;
    double* ctrl_window;
    int     ctrl_window_steps;

    // Full reconstructed vertex buffers [3 * num_verts * B_stride]
    double* x_all;
    double* x_prev_all;
    double* dx_all;      // full trial search direction / PCG chain lift
    double* y_all;       // low-rank contact scratch

    // Fixed-topology BSR values & contact diagonals
    double* fem_bsr_val;       // [fem_bsr_nnz * 9 * B_stride]
    double* fem_contact_diag;  // [fem_vert_num * 9 * B_stride]
    double* abd_bsr_val;       // [abd_bsr_nnz * 144 * B_stride]
    double* abd_contact_diag;  // [abd_body_num * 144 * B_stride]

    // Preconditioners & coarse MAS scratch
    float*  mas_l0_inv;        // [num_l0_clusters * 136 * 9 * B_stride]
    float*  mas_l1_inv;        // [num_l1_clusters * 136 * 9 * B_stride]
    float*  mas_l2_inv;        // [num_l2_clusters * 136 * 9 * B_stride]
    float*  mas_l1_r;          // [max(1, num_l0_clusters) * 3 * B_stride]
    float*  mas_l1_z;          // [max(1, num_l0_clusters) * 3 * B_stride]
    double* abd_precond_inv;   // [abd_body_num * 144 * B_stride]

    // Solver & PCG vectors [total_dofs * B_stride] + 16-chunk reduction scratch
    double* rhs_grad;
    double* cg_x;
    double* cg_r;
    double* cg_z;
    double* cg_p;
    double* cg_Ap;
    double* cg_red_part;       // [16 * B_stride]

    // Per-world FP32 conservative BVH AABB forests
    AABBf*    f_bvs;       // [(2*f_bvh_leaf_num - 1) * B_stride]
    uint32_t* f_bvh_flags; // [max(1, f_bvh_leaf_num - 1) * B_stride]
    AABBf*    e_bvs;       // [(2*e_bvh_leaf_num - 1) * B_stride]
    uint32_t* e_bvh_flags; // [max(1, e_bvh_leaf_num - 1) * B_stride]

    // Per-world Ground DCD & Ground Lagged Friction [num_surf_verts * B_stride]
    uint32_t* gp_verts;
    int*      gp_count;
    uint32_t* fric_gd_verts;
    double*   fric_gd_lastH;
    int*      fric_gd_count;

    // Per-world DCD, CCD, Lagged Friction, and Low-Rank Contact Slots (auto-doubling caps!)
    int                     dcd_cap;
    int4*                   dcd_pairs;         // [dcd_cap * B_stride]
    int*                    dcd_count;         // [B_stride]

    int4*                   fric_pairs;        // [dcd_cap * B_stride]
    double*                 fric_lastH;        // [dcd_cap * B_stride]
    double2*                fric_distCoord;    // [dcd_cap * B_stride]
    __GEIGEN__::Matrix3x2d* fric_tanBasis;     // [dcd_cap * B_stride]
    int*                    fric_count;        // [B_stride]

    int                     ccd_cap;
    int4*                   ccd_pairs;         // [ccd_cap * B_stride]
    int*                    ccd_count;         // [B_stride]

    int                     lr_cap;
    uint4*                  lr_vids;           // [lr_cap * B_stride]
    uint8_t*                lr_nverts;         // [lr_cap * B_stride]
    double*                 lr_u;              // [lr_cap * 12 * B_stride]
    double*                 lr_dot;            // [lr_cap * B_stride]
    double*                 lr_grad;           // [lr_cap * 12 * B_stride] (or per-contact grad scratch)
    int*                    lr_count;          // [B_stride]
    int*                    lr_abd_b0;         // [lr_cap * B_stride]
    int*                    lr_abd_b1;         // [lr_cap * B_stride]
    double*                 lr_abd_w0;         // [lr_cap * 12 * B_stride]
    double*                 lr_abd_w1;         // [lr_cap * 12 * B_stride]
    int*                    lr_blk_ptr;        // [(abd_body_num + fem_vert_num + 1) * B_stride]
    int*                    lr_blk_cur;        // [max(1, abd_body_num + fem_vert_num) * B_stride]
    uint32_t*               lr_blk_entries;    // [4 * lr_cap * B_stride] packed (slot_k << 2) | local_a

    // Per-contact gradient scratch for deterministic zero-atomic scatter:
    // barrier_grad_c: [dcd_cap * 12 * B_stride], fric_grad_c: [dcd_cap * 12 * B_stride]
    double*                 barrier_grad_c;
    double*                 fric_grad_c;

    // Per-world scalars & scheduler state [B_stride]
    double* kappa;
    double* kappa_step_start;
    double* kappa_gsum;
    double* kappa_gsnorm;
    double* E0;
    double* E1;
    int*    e0_valid;
    double* alpha;
    double* max_move;
    double* min_dist2;
    double* cg_rz0;
    double* cg_rz;
    double* cg_rz_new;
    double* cg_pAp;
    int*    cg_converged;

    int*    step_k;
    int*    newton_iter;
    int*    total_newton_iters;
    int*    need_step_init;
    int*    step_done_now;
    int*    ls_accept;
    int*    status;         // 0=active, 1=converged, 2=timeout, 3=quarantined
    int*    quarantined;    // persistent across windows
    int*    dir_nonfinite;
    int*    overflow_mask;  // bit0=dcd, bit1=ccd, bit2=lr

    int*    active_envs;    // [B_stride] compact active world indices
    int*    ls_envs;        // [B_stride] compact still-backtracking worlds
};

// ============================================================================
// Device state load/store helpers (all 64-bit indexed, 32-world coalesced)
// ============================================================================

__device__ __forceinline__ double3 ld_vec3(const double* buf, int idx, int e, int Bs)
{
    return make_double3(buf[bidx(static_cast<size_t>(idx) * 3 + 0, e, Bs)],
                        buf[bidx(static_cast<size_t>(idx) * 3 + 1, e, Bs)],
                        buf[bidx(static_cast<size_t>(idx) * 3 + 2, e, Bs)]);
}

__device__ __forceinline__ void st_vec3(double* buf, int idx, int e, int Bs, const double3& v)
{
    buf[bidx(static_cast<size_t>(idx) * 3 + 0, e, Bs)] = v.x;
    buf[bidx(static_cast<size_t>(idx) * 3 + 1, e, Bs)] = v.y;
    buf[bidx(static_cast<size_t>(idx) * 3 + 2, e, Bs)] = v.z;
}

__device__ __forceinline__ void add_vec3(double* buf, int idx, int e, int Bs, const double3& v)
{
    buf[bidx(static_cast<size_t>(idx) * 3 + 0, e, Bs)] += v.x;
    buf[bidx(static_cast<size_t>(idx) * 3 + 1, e, Bs)] += v.y;
    buf[bidx(static_cast<size_t>(idx) * 3 + 2, e, Bs)] += v.z;
}

__device__ __forceinline__ Vector12 ld_q12(const double* buf, int b, int e, int Bs)
{
    Vector12 q;
#pragma unroll
    for(int d = 0; d < 12; ++d)
        q(d) = buf[bidx(static_cast<size_t>(b) * 12 + d, e, Bs)];
    return q;
}

__device__ __forceinline__ void st_q12(double* buf, int b, int e, int Bs, const Vector12& q)
{
#pragma unroll
    for(int d = 0; d < 12; ++d)
        buf[bidx(static_cast<size_t>(b) * 12 + d, e, Bs)] = q(d);
}

__device__ __forceinline__ PrismaticJointGPUData get_pris_joint_env(
    const DeviceSceneTemplate& T, const DeviceWorldState& W, int pj_idx, int e)
{
    PrismaticJointGPUData pj = T.pris_joints[pj_idx];
    if(W.pris_axes_override)
    {
        const PrismaticAxisOverride ov = W.pris_axes_override[bidx(pj_idx, e, W.B_stride)];
        pj.tp_bar = Vector3(ov.tp_bar.x, ov.tp_bar.y, ov.tp_bar.z);
        pj.tq_bar = Vector3(ov.tq_bar.x, ov.tq_bar.y, ov.tq_bar.z);
        pj.np_bar = Vector3(ov.np_bar.x, ov.np_bar.y, ov.np_bar.z);
        pj.nq_bar = Vector3(ov.nq_bar.x, ov.nq_bar.y, ov.nq_bar.z);
        pj.bp_bar = Vector3(ov.bp_bar.x, ov.bp_bar.y, ov.bp_bar.z);
        pj.bq_bar = Vector3(ov.bq_bar.x, ov.bq_bar.y, ov.bq_bar.z);
    }
    return pj;
}

__device__ __forceinline__ PrismaticDrivingGPUData get_pris_drive_env(
    const DeviceSceneTemplate& T, const DeviceWorldState& W, int pd_idx, int e)
{
    PrismaticDrivingGPUData drv = T.pris_drives[pd_idx];
    drv.target_distance         = W.pris_target_dist[bidx(pd_idx, e, W.B_stride)];
    drv.stiffness               = W.pris_stiffness[bidx(pd_idx, e, W.B_stride)];
    if(W.pris_axes_override && pd_idx < T.num_pris_joints)
    {
        const PrismaticAxisOverride ov = W.pris_axes_override[bidx(pd_idx, e, W.B_stride)];
        drv.tp_bar = Vector3(ov.tp_bar.x, ov.tp_bar.y, ov.tp_bar.z);
        drv.tq_bar = Vector3(ov.tq_bar.x, ov.tq_bar.y, ov.tq_bar.z);
    }
    return drv;
}

__device__ __forceinline__ RevoluteDrivingGPUData get_rev_drive_env(
    const DeviceSceneTemplate& T, const DeviceWorldState& W, int rd_idx, int e)
{
    RevoluteDrivingGPUData drv = T.rev_drives[rd_idx];
    drv.target_angle           = W.rev_target_angle[bidx(rd_idx, e, W.B_stride)];
    drv.stiffness              = W.rev_stiffness[bidx(rd_idx, e, W.B_stride)];
    drv.limit_active           = W.rev_limit_active[bidx(rd_idx, e, W.B_stride)];
    return drv;
}

// ============================================================================
// 1. Initialization, Step-Start Snapshot, Controls Slew, x_tilde/q_tilde
// ============================================================================

__global__ void k_reset_all_worlds(DeviceSceneTemplate T, DeviceWorldState W)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if(e >= W.B) return;
    const int Bs = W.B_stride;

    for(int lv = 0; lv < T.fem_vert_num; ++lv)
    {
        const double3 p = T.init_vertices[T.fem_vert_offset + lv];
        st_vec3(W.fem_x, lv, e, Bs, p);
        st_vec3(W.fem_x_prev, lv, e, Bs, p);
        st_vec3(W.fem_x_tilde, lv, e, Bs, p);
        st_vec3(W.fem_x_temp, lv, e, Bs, p);
        st_vec3(W.fem_v, lv, e, Bs, make_double3(0.0, 0.0, 0.0));
    }

    for(int b = 0; b < T.abd_body_num; ++b)
    {
        Vector12 q0;
        for(int d = 0; d < 12; ++d)
            q0(d) = T.abd_init_q[b * 12 + d];
        st_q12(W.abd_q, b, e, Bs, q0);
        st_q12(W.abd_q_prev, b, e, Bs, q0);
        st_q12(W.abd_q_tilde, b, e, Bs, q0);
        st_q12(W.abd_q_temp, b, e, Bs, q0);
        st_q12(W.abd_q_v, b, e, Bs, Vector12::Zero());
    }

    for(int i = 0; i < T.num_rev_drives; ++i)
    {
        const auto& drv = T.rev_drives[i];
        W.rev_target_angle[bidx(i, e, Bs)] = drv.target_angle;
        W.rev_stiffness[bidx(i, e, Bs)]    = drv.stiffness;
        W.rev_limit_active[bidx(i, e, Bs)] = drv.limit_active;
    }
    for(int i = 0; i < T.num_pris_drives; ++i)
    {
        const auto& drv = T.pris_drives[i];
        W.pris_target_dist[bidx(i, e, Bs)] = drv.target_distance;
        W.pris_stiffness[bidx(i, e, Bs)]   = drv.stiffness;
    }

    for(int v = 0; v < T.num_verts; ++v)
    {
        const double3 p = T.init_vertices[v];
        st_vec3(W.x_all, v, e, Bs, p);
        st_vec3(W.x_prev_all, v, e, Bs, p);
        st_vec3(W.dx_all, v, e, Bs, make_double3(0.0, 0.0, 0.0));
    }

    W.kappa[e]              = 0.0;
    W.E0[e]                 = 0.0;
    W.E1[e]                 = 0.0;
    W.e0_valid[e]           = 0;
    W.alpha[e]              = 1.0;
    W.max_move[e]           = 0.0;
    W.step_k[e]             = 0;
    W.newton_iter[e]        = 0;
    W.total_newton_iters[e] = 0;
    W.need_step_init[e]     = 1;
    W.step_done_now[e]      = 0;
    W.status[e]             = 0;
    W.quarantined[e]        = 0;
    W.dir_nonfinite[e]      = 0;
    W.overflow_mask[e]      = 0;
    W.dcd_count[e]          = 0;
    W.fric_count[e]         = 0;
    W.ccd_count[e]          = 0;
    W.lr_count[e]           = 0;
    W.gp_count[e]           = 0;
    W.fric_gd_count[e]      = 0;
}

// Reconstruct full world vertex positions x_all from (abd_q, fem_x) for envs[0..n_envs)
__global__ void k_reconstruct_x_all(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          envs,
                                    int                 n_envs,
                                    bool                also_prev)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int v = blockIdx.y * blockDim.y + threadIdx.y;
        v < T.num_verts;
        v += gridDim.y * blockDim.y)
    {
        if(v < T.abd_vert_num)
        {
            const int      b  = T.point_id_to_body_id[v];
            const double3  xb = T.abd_point_xbar[v];
            const Vector12 q  = ld_q12(W.abd_q, b, e, Bs);
            const Vector3  pw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * q;
            st_vec3(W.x_all, v, e, Bs, make_double3(pw.x(), pw.y(), pw.z()));
            if(also_prev)
            {
                const Vector12 qp  = ld_q12(W.abd_q_prev, b, e, Bs);
                const Vector3  ppw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * qp;
                st_vec3(W.x_prev_all, v, e, Bs, make_double3(ppw.x(), ppw.y(), ppw.z()));
            }
        }
        else
        {
            const int     lv = v - T.fem_vert_offset;
            const double3 p  = ld_vec3(W.fem_x, lv, e, Bs);
            st_vec3(W.x_all, v, e, Bs, p);
            if(also_prev)
            {
                const double3 pp = ld_vec3(W.fem_x_prev, lv, e, Bs);
                st_vec3(W.x_prev_all, v, e, Bs, pp);
            }
        }
    }
}

// Reconstruct full vertex trial displacements dx_all from solver vector src_vec (cg_x or cg_p)
__global__ void k_reconstruct_dx_all(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     const double*       src_vec,
                                     const int*          envs,
                                     int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e       = envs[ai];
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    for(int v = blockIdx.y * blockDim.y + threadIdx.y;
        v < T.num_verts;
        v += gridDim.y * blockDim.y)
    {
        if(v < T.abd_vert_num)
        {
            const int b = T.point_id_to_body_id[v];
            if(T.abd_is_fixed[b])
            {
                st_vec3(W.dx_all, v, e, Bs, make_double3(0.0, 0.0, 0.0));
            }
            else
            {
                const double3 xb = T.abd_point_xbar[v];
                Vector12      dq;
#pragma unroll
                for(int d = 0; d < 12; ++d)
                    dq(d) = src_vec[bidx(static_cast<size_t>(b) * 12 + d, e, Bs)];
                const Vector3 dv = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * dq;
                st_vec3(W.dx_all, v, e, Bs, make_double3(dv.x(), dv.y(), dv.z()));
            }
        }
        else
        {
            const int lv = v - T.fem_vert_offset;
            if(T.boundary_type[v] != 0)
            {
                st_vec3(W.dx_all, v, e, Bs, make_double3(0.0, 0.0, 0.0));
            }
            else
            {
                const double dx = src_vec[bidx(static_cast<size_t>(abd_off + lv * 3 + 0), e, Bs)];
                const double dy = src_vec[bidx(static_cast<size_t>(abd_off + lv * 3 + 1), e, Bs)];
                const double dz = src_vec[bidx(static_cast<size_t>(abd_off + lv * 3 + 2), e, Bs)];
                st_vec3(W.dx_all, v, e, Bs, make_double3(dx, dy, dz));
            }
        }
    }
}

// Step-start snapshot + drive slew update + x_tilde / q_tilde for worlds entering a new timestep
__global__ void k_step_init_snapshot_ctrl_tilde(DeviceSceneTemplate T,
                                                DeviceWorldState    W,
                                                const int*          init_envs,
                                                int                 n_init)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_init) return;
    const int e  = init_envs[ai];
    const int ty = threadIdx.y;
    const int Bs = W.B_stride;

    const double dt   = T.dt;
    const double dt2  = dt * dt;
    const double damp = (T.velocity_damping > 0.0) ? (1.0 - T.velocity_damping) : 1.0;

    // 1. Snapshot FEM state + compute fem_x_tilde
    for(int lv = ty; lv < T.fem_vert_num; lv += blockDim.y)
    {
        const int     gv = T.fem_vert_offset + lv;
        const double3 x  = ld_vec3(W.fem_x, lv, e, Bs);
        const double3 xp = ld_vec3(W.fem_x_prev, lv, e, Bs);
        double3       v  = ld_vec3(W.fem_v, lv, e, Bs);

        st_vec3(W.fem_x_step_start, lv, e, Bs, x);
        st_vec3(W.fem_x_prev_step_start, lv, e, Bs, xp);
        st_vec3(W.fem_v_step_start, lv, e, Bs, v);

        if(T.boundary_type[gv] != 0)
        {
            st_vec3(W.fem_x_tilde, lv, e, Bs, xp);
        }
        else
        {
            v.x *= damp;
            v.y *= damp;
            v.z *= damp;
            st_vec3(W.fem_v, lv, e, Bs, v);
            const bool    ag = (T.apply_gravity[gv] != 0);
            const double3 xt = make_double3(xp.x + v.x * dt + (ag ? T.gravity.x * dt2 : 0.0),
                                            xp.y + v.y * dt + (ag ? T.gravity.y * dt2 : 0.0),
                                            xp.z + v.z * dt + (ag ? T.gravity.z * dt2 : 0.0));
            st_vec3(W.fem_x_tilde, lv, e, Bs, xt);
        }
    }

    // 2. Snapshot ABD state + compute abd_q_tilde
    for(int b = ty; b < T.abd_body_num; b += blockDim.y)
    {
        const Vector12 q  = ld_q12(W.abd_q, b, e, Bs);
        const Vector12 qp = ld_q12(W.abd_q_prev, b, e, Bs);
        Vector12       qv = ld_q12(W.abd_q_v, b, e, Bs);

        st_q12(W.abd_q_step_start, b, e, Bs, q);
        st_q12(W.abd_q_prev_step_start, b, e, Bs, qp);
        st_q12(W.abd_q_v_step_start, b, e, Bs, qv);

        if(T.abd_is_fixed[b])
        {
            st_q12(W.abd_q_tilde, b, e, Bs, qp);
        }
        else
        {
            qv *= damp;
            st_q12(W.abd_q_v, b, e, Bs, qv);
            Vector12 ga;
#pragma unroll
            for(int d = 0; d < 12; ++d)
                ga(d) = T.abd_gravity_acc[b * 12 + d];
            const Vector12 qt = qp + qv * dt + ga * dt2;
            st_q12(W.abd_q_tilde, b, e, Bs, qt);
        }
    }

    // 3. Snapshot drives + slew-update revolute/prismatic targets on ty == 0
    if(ty == 0)
    {
        W.kappa_step_start[e] = W.kappa[e];
        const int k_step      = W.step_k[e];
        const int n_drives    = T.num_rev_drives + T.num_pris_drives;

        for(int i = 0; i < T.num_rev_drives; ++i)
        {
            W.rev_target_step_start[bidx(i, e, Bs)] = W.rev_target_angle[bidx(i, e, Bs)];
            W.rev_stiff_step_start[bidx(i, e, Bs)]  = W.rev_stiffness[bidx(i, e, Bs)];
            W.rev_limit_step_start[bidx(i, e, Bs)]  = W.rev_limit_active[bidx(i, e, Bs)];

            const auto& drv = T.rev_drives[i];
            const int   pid = drv.parent_body_id;
            const int   cid = drv.child_body_id;

            const Vector12 q1 = ld_q12(W.abd_q_prev, pid, e, Bs);
            const Vector12 q2 = ld_q12(W.abd_q_prev, cid, e, Bs);
            const Matrix3x3 A1 = extract_A(q1);
            const Matrix3x3 A2 = extract_A(q2);

            const Vector3 p  = A1 * drv.p_bar;
            const Vector3 pN = A1 * drv.pN_bar;
            const Vector3 q  = A2 * drv.q_bar;
            const Vector3 qN = A2 * drv.qN_bar;

            const double cos_prev   = 0.5 * (p.dot(q) + pN.dot(qN));
            const double sin_prev   = 0.5 * (q.dot(pN) - qN.dot(p));
            const double theta_prev = atan2(sin_prev, cos_prev);

            double cmd_angle = 0.0;
            if(W.ctrl_window && k_step < W.ctrl_window_steps)
                cmd_angle = W.ctrl_window[bidx(static_cast<size_t>(k_step) * n_drives + i, e, Bs)];
            else if(W.ctrl_current)
                cmd_angle = W.ctrl_current[bidx(i, e, Bs)];

            const double desired = cmd_angle - drv.initial_angle_offset;
            double       diff    = desired - theta_prev;
            constexpr double TWO_PI = 2.0 * 3.14159265358979323846;
            diff = diff - TWO_PI * round(diff / TWO_PI);
            const double max_s = T.max_revolute_step_per_frame;
            if(diff > max_s) diff = max_s;
            if(diff < -max_s) diff = -max_s;

            W.rev_target_angle[bidx(i, e, Bs)] = theta_prev + diff;
            const double msum = T.abd_scalar_mass[pid] + T.abd_scalar_mass[cid];
            W.rev_stiffness[bidx(i, e, Bs)] =
                T.revolute_driving_strength_ratio * T.rev_ctrl_sr[i] * msum;

            int lim_act = W.rev_limit_active[bidx(i, e, Bs)];
            if(drv.limit_stiffness > 0.0)
            {
                if(lim_act == 0)
                {
                    if(theta_prev < drv.lower_limit)      lim_act = -1;
                    else if(theta_prev > drv.upper_limit) lim_act = +1;
                }
                else if(lim_act < 0)
                {
                    if(theta_prev > drv.lower_limit) lim_act = 0;
                }
                else
                {
                    if(theta_prev < drv.upper_limit) lim_act = 0;
                }
            }
            W.rev_limit_active[bidx(i, e, Bs)] = lim_act;
        }

        for(int i = 0; i < T.num_pris_drives; ++i)
        {
            W.pris_target_step_start[bidx(i, e, Bs)] = W.pris_target_dist[bidx(i, e, Bs)];
            W.pris_stiff_step_start[bidx(i, e, Bs)]  = W.pris_stiffness[bidx(i, e, Bs)];

            const PrismaticDrivingGPUData drv = get_pris_drive_env(T, W, i, e);
            const int                     pid = drv.parent_body_id;
            const int                     cid = drv.child_body_id;

            const Vector12 q1 = ld_q12(W.abd_q_prev, pid, e, Bs);
            const Vector12 q2 = ld_q12(W.abd_q_prev, cid, e, Bs);
            const Vector3  Cp = ABDJacobi(drv.Cp_bar) * q1;
            const Vector3  Cq = ABDJacobi(drv.Cq_bar) * q2;
            const Vector3  tq = extract_A(q2) * drv.tq_bar;
            const double   d_prev = (Cq - Cp).dot(tq);

            const int d_slot = T.num_rev_drives + i;
            double cmd_dist  = 0.0;
            if(W.ctrl_window && k_step < W.ctrl_window_steps)
                cmd_dist = W.ctrl_window[bidx(static_cast<size_t>(k_step) * n_drives + d_slot, e, Bs)];
            else if(W.ctrl_current)
                cmd_dist = W.ctrl_current[bidx(d_slot, e, Bs)];

            double diff        = cmd_dist - d_prev;
            const double max_s = T.max_prismatic_step_per_frame;
            if(diff > max_s) diff = max_s;
            if(diff < -max_s) diff = -max_s;

            W.pris_target_dist[bidx(i, e, Bs)] = d_prev + diff;
            const double msum = T.abd_scalar_mass[pid] + T.abd_scalar_mass[cid];
            W.pris_stiffness[bidx(i, e, Bs)] =
                T.prismatic_driving_strength_ratio * T.pris_ctrl_sr[i] * msum;
        }

        W.need_step_init[e] = 0;
        W.newton_iter[e]    = 0;
        W.e0_valid[e]       = 0;
        W.step_done_now[e]  = 0;
        W.overflow_mask[e]  = 0;
        W.dir_nonfinite[e]  = 0;
    }
}

// Rollback strictly those worlds whose per-world contact capacity overflowed mid-step (C2)
__global__ void k_rollback_overflow_worlds(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          rb_envs,
                                           int                 n_rb)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_rb) return;
    const int e  = rb_envs[ai];
    const int ty = threadIdx.y;
    const int Bs = W.B_stride;

    for(int lv = ty; lv < T.fem_vert_num; lv += blockDim.y)
    {
        st_vec3(W.fem_x, lv, e, Bs, ld_vec3(W.fem_x_step_start, lv, e, Bs));
        st_vec3(W.fem_x_prev, lv, e, Bs, ld_vec3(W.fem_x_prev_step_start, lv, e, Bs));
        st_vec3(W.fem_v, lv, e, Bs, ld_vec3(W.fem_v_step_start, lv, e, Bs));
    }
    for(int b = ty; b < T.abd_body_num; b += blockDim.y)
    {
        st_q12(W.abd_q, b, e, Bs, ld_q12(W.abd_q_step_start, b, e, Bs));
        st_q12(W.abd_q_prev, b, e, Bs, ld_q12(W.abd_q_prev_step_start, b, e, Bs));
        st_q12(W.abd_q_v, b, e, Bs, ld_q12(W.abd_q_v_step_start, b, e, Bs));
    }
    if(ty == 0)
    {
        W.kappa[e] = W.kappa_step_start[e];
        for(int i = 0; i < T.num_rev_drives; ++i)
        {
            W.rev_target_angle[bidx(i, e, Bs)] = W.rev_target_step_start[bidx(i, e, Bs)];
            W.rev_stiffness[bidx(i, e, Bs)]    = W.rev_stiff_step_start[bidx(i, e, Bs)];
            W.rev_limit_active[bidx(i, e, Bs)] = W.rev_limit_step_start[bidx(i, e, Bs)];
        }
        for(int i = 0; i < T.num_pris_drives; ++i)
        {
            W.pris_target_dist[bidx(i, e, Bs)] = W.pris_target_step_start[bidx(i, e, Bs)];
            W.pris_stiffness[bidx(i, e, Bs)]   = W.pris_stiff_step_start[bidx(i, e, Bs)];
        }
        W.need_step_init[e] = 1;
        W.overflow_mask[e]  = 0;
        W.e0_valid[e]       = 0;
        W.newton_iter[e]    = 0;
    }
}

// ============================================================================
// 2. Per-World Conservative FP32 LBVH Refit & Stackless DCD / CCD
// ============================================================================

template <bool IS_FACE, bool IS_SWEPT>
__global__ void k_bvh_refit_leaves(DeviceSceneTemplate T,
                                   DeviceWorldState    W,
                                   const int*          envs,
                                   int                 n_envs,
                                   double              alpha_scale)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    const int       n_leaves = IS_FACE ? T.f_bvh_leaf_num : T.e_bvh_leaf_num;
    const Node*     nodes    = IS_FACE ? T.f_bvh_nodes : T.e_bvh_nodes;
    AABBf*          bvs      = IS_FACE ? W.f_bvs : W.e_bvs;
    uint32_t*       flags    = IS_FACE ? W.f_bvh_flags : W.e_bvh_flags;

    for(int t = blockIdx.y * blockDim.y + threadIdx.y;
        t < n_leaves;
        t += gridDim.y * blockDim.y)
    {
        if(t < n_leaves - 1)
            flags[bidx(t, e, Bs)] = 0u;

        const int      l    = t + n_leaves - 1;
        const uint32_t orig = nodes[l].element_idx;
        AABBf          box  = AABBf::empty();
        if(orig != 0xFFFFFFFFu)
        {
            uint32_t v0, v1, v2 = 0;
            if constexpr(IS_FACE)
            {
                const uint3 f = T.surf_faces[orig];
                v0 = f.x; v1 = f.y; v2 = f.z;
            }
            else
            {
                const uint2 ed = T.surf_edges[orig];
                v0 = ed.x; v1 = ed.y;
            }

            bool isolated = false;
            if(T.collision_skip_matrix && T.collision_body_num > 0)
            {
                const int bid = T.point_id_to_body_id[v0];
                if(bid >= 0 && bid < T.collision_body_num
                   && T.collision_skip_matrix[bid * T.collision_body_num + bid] != 0)
                    isolated = true;
            }

            if(!isolated)
            {
                const double3 p0 = ld_vec3(W.x_all, v0, e, Bs);
                const double3 p1 = ld_vec3(W.x_all, v1, e, Bs);
                box.include_pt(p0);
                box.include_pt(p1);
                if constexpr(IS_SWEPT)
                {
                    const double3 d0 = ld_vec3(W.dx_all, v0, e, Bs);
                    const double3 d1 = ld_vec3(W.dx_all, v1, e, Bs);
                    box.include_pt(make_double3(p0.x - alpha_scale * d0.x,
                                                p0.y - alpha_scale * d0.y,
                                                p0.z - alpha_scale * d0.z));
                    box.include_pt(make_double3(p1.x - alpha_scale * d1.x,
                                                p1.y - alpha_scale * d1.y,
                                                p1.z - alpha_scale * d1.z));
                }
                if constexpr(IS_FACE)
                {
                    const double3 p2 = ld_vec3(W.x_all, v2, e, Bs);
                    box.include_pt(p2);
                    if constexpr(IS_SWEPT)
                    {
                        const double3 d2 = ld_vec3(W.dx_all, v2, e, Bs);
                        box.include_pt(make_double3(p2.x - alpha_scale * d2.x,
                                                    p2.y - alpha_scale * d2.y,
                                                    p2.z - alpha_scale * d2.z));
                    }
                }
            }
        }
        bvs[bidx(l, e, Bs)] = box;
    }
}

template <bool IS_FACE>
__global__ void k_bvh_refit_internal(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     const int*          envs,
                                     int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    const int   n_leaves = IS_FACE ? T.f_bvh_leaf_num : T.e_bvh_leaf_num;
    if(n_leaves <= 1) return;
    const Node* nodes    = IS_FACE ? T.f_bvh_nodes : T.e_bvh_nodes;
    AABBf*      bvs      = IS_FACE ? W.f_bvs : W.e_bvs;
    uint32_t*   flags    = IS_FACE ? W.f_bvh_flags : W.e_bvh_flags;

    for(int t = blockIdx.y * blockDim.y + threadIdx.y;
        t < n_leaves;
        t += gridDim.y * blockDim.y)
    {
        uint32_t parent = nodes[t + n_leaves - 1].parent_idx;
        while(parent != 0xFFFFFFFFu)
        {
            const uint32_t old = atomicAdd(&flags[bidx(parent, e, Bs)], 1u);
            if(old == 0u) break;

            const uint32_t lidx = nodes[parent].left_idx;
            const uint32_t ridx = nodes[parent].right_idx;
            bvs[bidx(parent, e, Bs)] =
                merge_aabbf(bvs[bidx(lidx, e, Bs)], bvs[bidx(ridx, e, Bs)]);
            __threadfence();
            parent = nodes[parent].parent_idx;
        }
    }
}

__device__ __forceinline__ bool should_check_bodies(int bid_a,
                                                    int bid_b,
                                                    const int* is_fem,
                                                    const int* skip_mat,
                                                    int n_bodies)
{
    if(bid_a == bid_b)
    {
        if(bid_a >= 0 && bid_a < n_bodies && is_fem && is_fem[bid_a] == 0)
            return false;
    }
    if(skip_mat && n_bodies > 0 && bid_a >= 0 && bid_a < n_bodies && bid_b >= 0 && bid_b < n_bodies)
    {
        if(skip_mat[bid_a * n_bodies + bid_b] != 0)
            return false;
    }
    return true;
}

__device__ __forceinline__ void emit_dcd_pair(DeviceWorldState& W, int e, const int4& pair)
{
    const int slot = atomicAdd(&W.dcd_count[e], 1);
    if(slot < W.dcd_cap)
        W.dcd_pairs[bidx(slot, e, W.B_stride)] = pair;
    else
        atomicOr(&W.overflow_mask[e], 1);
}

__device__ __forceinline__ void emit_ccd_pair(DeviceWorldState& W, int e, const int4& pair)
{
    const int slot = atomicAdd(&W.ccd_count[e], 1);
    if(slot < W.ccd_cap)
        W.ccd_pairs[bidx(slot, e, W.B_stride)] = pair;
    else
        atomicOr(&W.overflow_mask[e], 2);
}

__global__ void k_reset_dcd_counts(DeviceWorldState W, const int* envs, int n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e    = envs[ai];
    W.dcd_count[e] = 0;
    W.gp_count[e]  = 0;
}

__global__ void k_reset_ccd_counts(DeviceWorldState W, const int* envs, int n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e    = envs[ai];
    W.ccd_count[e] = 0;
}

// Stackless VF DCD query across active worlds
__global__ void k_dcd_vf(DeviceSceneTemplate T,
                         DeviceWorldState    W,
                         const int*          envs,
                         int                 n_envs)
{
    if(T.skip_all_collision || T.f_bvh_leaf_num <= 0 || T.num_surf_verts <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e    = envs[ai];
    const int Bs   = W.B_stride;
    const float gapf = __double2float_ru(T.dHat_sqrt) + 1.0e-6f;

    for(int sv_i = blockIdx.y * blockDim.y + threadIdx.y;
        sv_i < T.num_surf_verts;
        sv_i += gridDim.y * blockDim.y)
    {
        const uint32_t vid  = T.surf_verts[sv_i];
        const int      qbid = T.point_id_to_body_id[vid];
        if(T.collision_skip_matrix && qbid >= 0 && qbid < T.collision_body_num
           && T.collision_skip_matrix[qbid * T.collision_body_num + qbid] != 0)
            continue;

        const bool    q_fixed = (T.boundary_type[vid] >= 2);
        const double3 v0      = ld_vec3(W.x_all, vid, e, Bs);
        AABBf         qbox    = AABBf::empty();
        qbox.include_pt(v0);

        uint32_t cur = 0;
        while(cur != 0xFFFFFFFFu)
        {
            const NodeMeta meta = T.f_bvh_meta[cur];
            if(q_fixed && (meta.flags & 1u))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(meta.uniform_body >= 0
               && !should_check_bodies(qbid, meta.uniform_body, T.body_id_to_is_fem,
                                       T.collision_skip_matrix, T.collision_body_num))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(!overlap_aabbf(qbox, W.f_bvs[bidx(cur, e, Bs)], gapf))
            {
                cur = meta.escape_idx;
                continue;
            }

            const uint32_t fid = T.f_bvh_nodes[cur].element_idx;
            if(fid != 0xFFFFFFFFu)
            {
                const uint3 f    = T.surf_faces[fid];
                const int   fbid = T.point_id_to_body_id[f.x];
                if(vid != f.x && vid != f.y && vid != f.z
                   && should_check_bodies(qbid, fbid, T.body_id_to_is_fem,
                                          T.collision_skip_matrix, T.collision_body_num)
                   && !(q_fixed && T.boundary_type[f.x] >= 2
                        && T.boundary_type[f.y] >= 2 && T.boundary_type[f.z] >= 2))
                {
                    const double3 v1 = ld_vec3(W.x_all, f.x, e, Bs);
                    const double3 v2 = ld_vec3(W.x_all, f.y, e, Bs);
                    const double3 v3 = ld_vec3(W.x_all, f.z, e, Bs);
                    const int     dt = _dType_PT(v0, v1, v2, v3);
                    double        d  = 100.0;
                    const int     neg_v0 = -static_cast<int>(vid) - 1;
                    switch(dt)
                    {
                        case 0:
                            _d_PP(v0, v1, d);
                            if(d < T.dHat) emit_dcd_pair(W, e, make_int4(neg_v0, f.x, -1, -1));
                            break;
                        case 1:
                            _d_PP(v0, v2, d);
                            if(d < T.dHat) emit_dcd_pair(W, e, make_int4(neg_v0, f.y, -1, -1));
                            break;
                        case 2:
                            _d_PP(v0, v3, d);
                            if(d < T.dHat) emit_dcd_pair(W, e, make_int4(neg_v0, f.z, -1, -1));
                            break;
                        case 3:
                            _d_PE(v0, v1, v2, d);
                            if(d < T.dHat) emit_dcd_pair(W, e, make_int4(neg_v0, f.x, f.y, -1));
                            break;
                        case 4:
                            _d_PE(v0, v2, v3, d);
                            if(d < T.dHat) emit_dcd_pair(W, e, make_int4(neg_v0, f.y, f.z, -1));
                            break;
                        case 5:
                            _d_PE(v0, v3, v1, d);
                            if(d < T.dHat) emit_dcd_pair(W, e, make_int4(neg_v0, f.z, f.x, -1));
                            break;
                        case 6:
                            _d_PT(v0, v1, v2, v3, d);
                            if(d < T.dHat) emit_dcd_pair(W, e, make_int4(neg_v0, f.x, f.y, f.z));
                            break;
                        default: break;
                    }
                }
                cur = meta.escape_idx;
            }
            else
            {
                cur = T.f_bvh_nodes[cur].left_idx;
            }
        }
    }
}

// Stackless EE DCD query across active worlds
__global__ void k_dcd_ee(DeviceSceneTemplate T,
                         DeviceWorldState    W,
                         const int*          envs,
                         int                 n_envs)
{
    if(T.skip_all_collision || T.e_bvh_leaf_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e    = envs[ai];
    const int Bs   = W.B_stride;
    const float gapf = __double2float_ru(T.dHat_sqrt) + 1.0e-6f;

    for(int leaf_t = blockIdx.y * blockDim.y + threadIdx.y;
        leaf_t < T.e_bvh_leaf_num;
        leaf_t += gridDim.y * blockDim.y)
    {
        const int      leaf_idx = leaf_t + T.e_bvh_leaf_num - 1;
        const uint32_t self_eid = T.e_bvh_nodes[leaf_idx].element_idx;
        if(self_eid == 0xFFFFFFFFu) continue;

        const uint2 qe   = T.surf_edges[self_eid];
        const int   qbid = T.point_id_to_body_id[qe.x];
        if(T.collision_skip_matrix && qbid >= 0 && qbid < T.collision_body_num
           && T.collision_skip_matrix[qbid * T.collision_body_num + qbid] != 0)
            continue;

        const bool    q_fixed = (T.boundary_type[qe.x] >= 2 && T.boundary_type[qe.y] >= 2);
        const AABBf   qbox    = W.e_bvs[bidx(leaf_idx, e, Bs)];
        const double3 v0      = ld_vec3(W.x_all, qe.x, e, Bs);
        const double3 v1      = ld_vec3(W.x_all, qe.y, e, Bs);

        uint32_t cur = 0;
        while(cur != 0xFFFFFFFFu)
        {
            const NodeMeta meta = T.e_bvh_meta[cur];
            if(meta.max_eid <= self_eid || (q_fixed && (meta.flags & 1u)))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(meta.uniform_body >= 0
               && !should_check_bodies(qbid, meta.uniform_body, T.body_id_to_is_fem,
                                       T.collision_skip_matrix, T.collision_body_num))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(!overlap_aabbf(qbox, W.e_bvs[bidx(cur, e, Bs)], gapf))
            {
                cur = meta.escape_idx;
                continue;
            }

            const uint32_t obj_eid = T.e_bvh_nodes[cur].element_idx;
            if(obj_eid != 0xFFFFFFFFu)
            {
                if(obj_eid > self_eid)
                {
                    const uint2 oe   = T.surf_edges[obj_eid];
                    const int   obid = T.point_id_to_body_id[oe.x];
                    if(qe.x != oe.x && qe.x != oe.y && qe.y != oe.x && qe.y != oe.y
                       && should_check_bodies(qbid, obid, T.body_id_to_is_fem,
                                              T.collision_skip_matrix, T.collision_body_num)
                       && !(q_fixed && T.boundary_type[oe.x] >= 2 && T.boundary_type[oe.y] >= 2))
                    {
                        const double3 v2 = ld_vec3(W.x_all, oe.x, e, Bs);
                        const double3 v3 = ld_vec3(W.x_all, oe.y, e, Bs);
                        const int     dt = _dType_EE(v0, v1, v2, v3);
                        double        d  = 100.0;
                        switch(dt)
                        {
                            case 0:
                                _d_PP(v0, v2, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(qe.x) - 1, oe.x, -1, -1));
                                break;
                            case 1:
                                _d_PP(v0, v3, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(qe.x) - 1, oe.y, -1, -1));
                                break;
                            case 2:
                                _d_PE(v0, v2, v3, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(qe.x) - 1, oe.x, oe.y, -1));
                                break;
                            case 3:
                                _d_PP(v1, v2, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(qe.y) - 1, oe.x, -1, -1));
                                break;
                            case 4:
                                _d_PP(v1, v3, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(qe.y) - 1, oe.y, -1, -1));
                                break;
                            case 5:
                                _d_PE(v1, v2, v3, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(qe.y) - 1, oe.x, oe.y, -1));
                                break;
                            case 6:
                                _d_PE(v2, v0, v1, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(oe.x) - 1, qe.x, qe.y, -1));
                                break;
                            case 7:
                                _d_PE(v3, v0, v1, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(-int(oe.y) - 1, qe.x, qe.y, -1));
                                break;
                            case 8:
                                _d_EE(v0, v1, v2, v3, d);
                                if(d < T.dHat) emit_dcd_pair(W, e, make_int4(qe.x, qe.y, oe.x, oe.y));
                                break;
                            default: break;
                        }
                    }
                }
                cur = meta.escape_idx;
            }
            else
            {
                cur = T.e_bvh_nodes[cur].left_idx;
            }
        }
    }
}

// Ground DCD across active worlds
__global__ void k_dcd_ground(DeviceSceneTemplate T,
                             DeviceWorldState    W,
                             const int*          envs,
                             int                 n_envs,
                             bool                flag_infeasible)
{
    if(T.skip_all_collision || !T.has_ground || T.num_surf_verts <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int sv_i = blockIdx.y * blockDim.y + threadIdx.y;
        sv_i < T.num_surf_verts;
        sv_i += gridDim.y * blockDim.y)
    {
        const uint32_t vid = T.surf_verts[sv_i];
        const int      bid = T.point_id_to_body_id[vid];
        if(T.ground_skip_body && bid >= 0 && bid < T.collision_body_num
           && T.ground_skip_body[bid] != 0)
            continue;

        const double3 p    = ld_vec3(W.x_all, vid, e, Bs);
        const double  dist = __GEIGEN__::__v_vec_dot(T.ground_normal, p) - T.ground_offset;
        if(!isfinite(dist) || dist <= 0.0)
        {
            if(flag_infeasible)
                W.dir_nonfinite[e] = 2;
            continue;
        }
        if(dist * dist < T.dHat)
        {
            const int slot = atomicAdd(&W.gp_count[e], 1);
            if(slot < T.num_surf_verts)
                W.gp_verts[bidx(slot, e, Bs)] = vid;
        }
    }
}

__device__ __forceinline__ bool int4_less(const int4& a, const int4& b)
{
    if(a.x != b.x) return a.x < b.x;
    if(a.y != b.y) return a.y < b.y;
    if(a.z != b.z) return a.z < b.z;
    return a.w < b.w;
}

// Per-world canonical sort of dcd_pairs and gp_verts (1 warp per world -> 100% C1 deterministic)
__global__ void k_canonical_sort_contacts(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs)
{
    const int ai = blockIdx.x;
    if(ai >= n_envs) return;
    const int e    = envs[ai];
    const int lane = threadIdx.x;
    const int Bs   = W.B_stride;

    if((W.overflow_mask[e] & 1) == 0)
    {
        const int n = W.dcd_count[e];
        for(int gap = n >> 1; gap > 0; gap >>= 1)
        {
            for(int chain = lane; chain < gap; chain += 32)
            {
                for(int i = chain + gap; i < n; i += gap)
                {
                    const int4 key = W.dcd_pairs[bidx(i, e, Bs)];
                    int        j   = i;
                    while(j >= gap)
                    {
                        const int4 prev = W.dcd_pairs[bidx(j - gap, e, Bs)];
                        if(!int4_less(key, prev)) break;
                        W.dcd_pairs[bidx(j, e, Bs)] = prev;
                        j -= gap;
                    }
                    W.dcd_pairs[bidx(j, e, Bs)] = key;
                }
            }
            __syncwarp();
        }
    }

    {
        const int ng = min(W.gp_count[e], T.num_surf_verts);
        W.gp_count[e] = ng;
        for(int gap = ng >> 1; gap > 0; gap >>= 1)
        {
            for(int chain = lane; chain < gap; chain += 32)
            {
                for(int i = chain + gap; i < ng; i += gap)
                {
                    const uint32_t key = W.gp_verts[bidx(i, e, Bs)];
                    int            j   = i;
                    while(j >= gap)
                    {
                        const uint32_t prev = W.gp_verts[bidx(j - gap, e, Bs)];
                        if(!(key < prev)) break;
                        W.gp_verts[bidx(j, e, Bs)] = prev;
                        j -= gap;
                    }
                    W.gp_verts[bidx(j, e, Bs)] = key;
                }
            }
            __syncwarp();
        }
    }
}

// Build lagged friction sets from canonically sorted dcd_pairs & gp_verts
__global__ void k_build_friction_sets(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const int*          envs,
                                      int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int    e  = envs[ai];
    const int    Bs = W.B_stride;
    const double Kp = W.kappa[e];

    const int n_dcd = W.dcd_count[e];
    if(threadIdx.y == 0)
    {
        W.fric_count[e]    = (T.friction_rate > 0.0) ? n_dcd : 0;
        W.fric_gd_count[e] = (T.gd_friction_rate > 0.0) ? W.gp_count[e] : 0;
    }

    if(T.friction_rate > 0.0)
    {
        for(int idx = blockIdx.y * blockDim.y + threadIdx.y;
            idx < n_dcd;
            idx += gridDim.y * blockDim.y)
        {
            const int4             M    = W.dcd_pairs[bidx(idx, e, Bs)];
            double                 dis2 = 0.0;
            double2                dc   = make_double2(0.0, 0.0);
            __GEIGEN__::Matrix3x2d tb;
#pragma unroll
            for(int r = 0; r < 3; ++r)
                for(int c = 0; c < 2; ++c)
                    tb.m[r][c] = 0.0;

            if(M.x >= 0)
            {
                const double3 v0 = ld_vec3(W.x_all, M.x, e, Bs);
                const double3 v1 = ld_vec3(W.x_all, M.y, e, Bs);
                const double3 v2 = ld_vec3(W.x_all, M.z, e, Bs);
                const double3 v3 = ld_vec3(W.x_all, M.w, e, Bs);
                _d_EE(v0, v1, v2, v3, dis2);
                bfric::computeClosestPoint_EE(v0, v1, v2, v3, dc);
                bfric::computeTangentBasis_EE(v0, v1, v2, v3, tb);
            }
            else
            {
                const int     v0I = -M.x - 1;
                const double3 v0  = ld_vec3(W.x_all, v0I, e, Bs);
                const double3 v1  = ld_vec3(W.x_all, M.y, e, Bs);
                if(M.z < 0)
                {
                    _d_PP(v0, v1, dis2);
                    bfric::computeTangentBasis_PP(v0, v1, tb);
                }
                else if(M.w < 0)
                {
                    const double3 v2 = ld_vec3(W.x_all, M.z, e, Bs);
                    _d_PE(v0, v1, v2, dis2);
                    bfric::computeClosestPoint_PE(v0, v1, v2, dc.x);
                    bfric::computeTangentBasis_PE(v0, v1, v2, tb);
                }
                else
                {
                    const double3 v2 = ld_vec3(W.x_all, M.z, e, Bs);
                    const double3 v3 = ld_vec3(W.x_all, M.w, e, Bs);
                    _d_PT(v0, v1, v2, v3, dis2);
                    bfric::computeClosestPoint_PT(v0, v1, v2, v3, dc);
                    bfric::computeTangentBasis_PT(v0, v1, v2, v3, tb);
                }
            }

            double lh = 0.0;
            if(dis2 > 0.0 && dis2 < T.dHat)
            {
                const double ln = log(dis2 / T.dHat);
                lh = -Kp * 2.0 * sqrt(dis2)
                   * (ln * ln * (2.0 * dis2 - 2.0 * T.dHat)
                      + (2.0 * ln * (dis2 - T.dHat) * (dis2 - T.dHat)) / dis2);
            }
            W.fric_pairs[bidx(idx, e, Bs)]     = M;
            W.fric_lastH[bidx(idx, e, Bs)]     = lh;
            W.fric_distCoord[bidx(idx, e, Bs)] = dc;
            W.fric_tanBasis[bidx(idx, e, Bs)]  = tb;
        }
    }

    if(T.gd_friction_rate > 0.0)
    {
        const int ng = W.gp_count[e];
        for(int idx = blockIdx.y * blockDim.y + threadIdx.y;
            idx < ng;
            idx += gridDim.y * blockDim.y)
        {
            const uint32_t vid   = W.gp_verts[bidx(idx, e, Bs)];
            const double3  p     = ld_vec3(W.x_all, vid, e, Bs);
            const double   dist  = __GEIGEN__::__v_vec_dot(T.ground_normal, p) - T.ground_offset;
            const double   dist2 = dist * dist;
            double         lh    = 0.0;
            if(dist > 0.0 && dist2 < T.dHat)
            {
                const double t   = dist2 - T.dHat;
                const double g_b = -2.0 * t * log(dist2 / T.dHat) - (t * t) / dist2;
                lh               = -Kp * 2.0 * dist * g_b;
            }
            W.fric_gd_verts[bidx(idx, e, Bs)] = vid;
            W.fric_gd_lastH[bidx(idx, e, Bs)] = lh;
        }
    }
}

// ============================================================================
// 3. Fixed-Topology Colored BSR + RHS + Low-Rank Contact Assembly
// ============================================================================

__global__ void k_zero_linear_system(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     const int*          envs,
                                     int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    const size_t n_fem_val  = static_cast<size_t>(T.fem_bsr_nnz) * 9;
    const size_t n_fem_diag = static_cast<size_t>(T.fem_vert_num) * 9;
    const size_t n_abd_val  = static_cast<size_t>(T.abd_bsr_nnz) * 144;
    const size_t n_abd_diag = static_cast<size_t>(T.abd_body_num) * 144;
    const size_t n_y_all    = static_cast<size_t>(T.num_verts) * 3;
    const size_t max_work   = max(max(n_fem_val, n_abd_val),
                                max(max(n_fem_diag, n_abd_diag),
                                    max(n_y_all, static_cast<size_t>(T.total_dofs))));

    for(size_t i = blockIdx.y * blockDim.y + threadIdx.y;
        i < max_work;
        i += gridDim.y * blockDim.y)
    {
        if(i < n_fem_val)  W.fem_bsr_val[bidx(i, e, Bs)] = 0.0;
        if(i < n_fem_diag) W.fem_contact_diag[bidx(i, e, Bs)] = 0.0;
        if(i < n_abd_val)  W.abd_bsr_val[bidx(i, e, Bs)] = 0.0;
        if(i < n_abd_diag) W.abd_contact_diag[bidx(i, e, Bs)] = 0.0;
        if(i < n_y_all)    W.y_all[bidx(i, e, Bs)] = 0.0;
        if(i < static_cast<size_t>(T.total_dofs))
            W.rhs_grad[bidx(i, e, Bs)] = 0.0;
    }
    if(blockIdx.y == 0 && threadIdx.y == 0)
        W.lr_count[e] = 0;
}

// FEM kinetic + ABD kinetic & orthogonality shape penalty
__global__ void k_assemble_kinetic_and_abd_shape(DeviceSceneTemplate T,
                                                 DeviceWorldState    W,
                                                 const int*          envs,
                                                 int                 n_envs,
                                                 bool                grad_only_to_cgr)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e       = envs[ai];
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;
    double*   g_dst   = grad_only_to_cgr ? W.cg_r : W.rhs_grad;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        const int gv = T.fem_vert_offset + lv;
        if(T.boundary_type[gv] != 0)
        {
            g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)] = 0.0;
            g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)] = 0.0;
            g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)] = 0.0;
            continue;
        }
        const double  m  = T.masses[gv];
        const double3 x  = ld_vec3(W.fem_x, lv, e, Bs);
        const double3 xt = ld_vec3(W.fem_x_tilde, lv, e, Bs);
        g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)] = m * (x.x - xt.x);
        g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)] = m * (x.y - xt.y);
        g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)] = m * (x.z - xt.z);

        if(!grad_only_to_cgr)
        {
            const int dslot = T.fem_bsr_diag_slot[lv];
            W.fem_bsr_val[bidx(static_cast<size_t>(dslot) * 9 + 0, e, Bs)] += m;
            W.fem_bsr_val[bidx(static_cast<size_t>(dslot) * 9 + 4, e, Bs)] += m;
            W.fem_bsr_val[bidx(static_cast<size_t>(dslot) * 9 + 8, e, Bs)] += m;
        }
    }

    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        if(T.abd_is_fixed[b])
        {
#pragma unroll
            for(int d = 0; d < 12; ++d)
                g_dst[bidx(b * 12 + d, e, Bs)] = 0.0;
            continue;
        }
        const Vector12             q    = ld_q12(W.abd_q, b, e, Bs);
        const Vector12             qt   = ld_q12(W.abd_q_tilde, b, e, Bs);
        const ABDJacobiDyadicMass  M    = T.abd_mass[b];
        const double               kvt2 = T.abd_kappa * T.abd_volume[b] * T.dt * T.dt;

        Vector12 G = M * (q - qt);
        G.segment<9>(3) += kvt2 * shape_energy_gradient(q);
#pragma unroll
        for(int d = 0; d < 12; ++d)
            g_dst[bidx(b * 12 + d, e, Bs)] = G(d);

        if(!grad_only_to_cgr)
        {
            Matrix12x12 H       = M.to_mat();
            Matrix9x9   shape_H = kvt2 * shape_energy_hessian(q);
            make_pd_9x9(shape_H);
            H.block<9, 9>(3, 3) += shape_H;
            const int dslot = T.abd_bsr_diag_slot[b];
            for(int r = 0; r < 12; ++r)
                for(int c = 0; c < 12; ++c)
                    W.abd_bsr_val[bidx(static_cast<size_t>(dslot) * 144 + r * 12 + c, e, Bs)] += H(r, c);
        }
    }
}

// Conflict-free colored SNK1 Volumetric FEM tet assembly (NV PR #515 structured dF/dx)
__global__ void k_assemble_fem_tets_color(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs,
                                          int                 c_begin,
                                          int                 c_end,
                                          bool                grad_only_to_cgr)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e       = envs[ai];
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;
    double*   g_dst   = grad_only_to_cgr ? W.cg_r : W.rhs_grad;

    for(int ci = c_begin + blockIdx.y * blockDim.y + threadIdx.y;
        ci < c_end;
        ci += gridDim.y * blockDim.y)
    {
        const int   tid = T.tet_color_order[ci];
        const uint4 tet = T.fem_tets[tid];
        const uint32_t gv[4] = {tet.x, tet.y, tet.z, tet.w};

        const double3 p0 = ld_vec3(W.x_all, gv[0], e, Bs);
        const double3 p1 = ld_vec3(W.x_all, gv[1], e, Bs);
        const double3 p2 = ld_vec3(W.x_all, gv[2], e, Bs);
        const double3 p3 = ld_vec3(W.x_all, gv[3], e, Bs);

        const __GEIGEN__::Matrix3x3d Dm = T.fem_dm_inv[tid];
        double Dc[4][3];
#pragma unroll
        for(int c = 0; c < 3; ++c)
        {
            Dc[0][c] = -(Dm.m[0][c] + Dm.m[1][c] + Dm.m[2][c]);
            Dc[1][c] = Dm.m[0][c];
            Dc[2][c] = Dm.m[1][c];
            Dc[3][c] = Dm.m[2][c];
        }

        __GEIGEN__::Matrix3x3d Ds;
        Ds.m[0][0] = p1.x - p0.x; Ds.m[0][1] = p2.x - p0.x; Ds.m[0][2] = p3.x - p0.x;
        Ds.m[1][0] = p1.y - p0.y; Ds.m[1][1] = p2.y - p0.y; Ds.m[1][2] = p3.y - p0.y;
        Ds.m[2][0] = p1.z - p0.z; Ds.m[2][1] = p2.z - p0.z; Ds.m[2][2] = p3.z - p0.z;

        __GEIGEN__::Matrix3x3d F;
        __GEIGEN__::__M_Mat_multiply(Ds, Dm, F);
        const double I2 = __GEIGEN__::__squaredNorm(F);
        const double I3 = __GEIGEN__::__Determiant(F);
        const double lr = T.fem_len_rate[tid];
        const double vr = T.fem_vol_rate[tid];
        const double sH = T.fem_vol[tid] * T.dt * T.dt;

        const __GEIGEN__::Matrix3x3d PEPF =
            __computePEPF_StableNHK3D1_double(F, I2, I3, lr, vr);
        double pepf[9];
#pragma unroll
        for(int c = 0; c < 3; ++c)
#pragma unroll
            for(int r = 0; r < 3; ++r)
                pepf[3 * c + r] = PEPF.m[r][c];

        for(int a = 0; a < 4; ++a)
        {
            if(T.boundary_type[gv[a]] != 0) continue;
            const int lv = static_cast<int>(gv[a]) - T.fem_vert_offset;
            for(int d = 0; d < 3; ++d)
            {
                double acc = 0.0;
                for(int c = 0; c < 3; ++c)
                    acc += Dc[a][c] * pepf[3 * c + d];
                g_dst[bidx(abd_off + lv * 3 + d, e, Bs)] += sH * acc;
            }
        }

        if(grad_only_to_cgr) continue;

        Eigen::Matrix<double, 9, 9> Hq;
        __project_StabbleNHK_H_3D1_makePD(Hq, I3, lr, vr, F);

        for(int ii = 0; ii < 4; ++ii)
        {
            if(T.boundary_type[gv[ii]] != 0) continue;
            double G[3][3][3];
            for(int cp = 0; cp < 3; ++cp)
                for(int d = 0; d < 3; ++d)
                    for(int ed = 0; ed < 3; ++ed)
                    {
                        double acc = 0.0;
                        for(int c = 0; c < 3; ++c)
                            acc += Dc[ii][c] * Hq(3 * c + d, 3 * cp + ed);
                        G[cp][d][ed] = acc;
                    }

            for(int jj = ii; jj < 4; ++jj)
            {
                if(T.boundary_type[gv[jj]] != 0) continue;
                double blk[3][3];
                for(int d = 0; d < 3; ++d)
                    for(int ed = 0; ed < 3; ++ed)
                    {
                        double acc = 0.0;
                        for(int cp = 0; cp < 3; ++cp)
                            acc += G[cp][d][ed] * Dc[jj][cp];
                        blk[d][ed] = sH * acc;
                    }

                const int s_ij = T.tet_bsr_slots[tid * 16 + ii * 4 + jj];
                for(int r = 0; r < 3; ++r)
                    for(int c = 0; c < 3; ++c)
                        W.fem_bsr_val[bidx(static_cast<size_t>(s_ij) * 9 + r * 3 + c, e, Bs)] += blk[r][c];

                if(ii != jj)
                {
                    const int s_ji = T.tet_bsr_slots[tid * 16 + jj * 4 + ii];
                    for(int r = 0; r < 3; ++r)
                        for(int c = 0; c < 3; ++c)
                            W.fem_bsr_val[bidx(static_cast<size_t>(s_ji) * 9 + r * 3 + c, e, Bs)] += blk[c][r];
                }
            }
        }
    }
}

// Conflict-free colored Baraff-Witkin Cloth Triangle assembly
__global__ void k_assemble_cloth_tris_color(DeviceSceneTemplate T,
                                            DeviceWorldState    W,
                                            const int*          envs,
                                            int                 n_envs,
                                            int                 c_begin,
                                            int                 c_end,
                                            bool                grad_only_to_cgr)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e       = envs[ai];
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;
    double*   g_dst   = grad_only_to_cgr ? W.cg_r : W.rhs_grad;

    for(int ci = c_begin + blockIdx.y * blockDim.y + threadIdx.y;
        ci < c_end;
        ci += gridDim.y * blockDim.y)
    {
        const int   tid = T.tri_color_order[ci];
        const uint3 tri = T.tris[tid];
        const uint32_t gv[3] = {tri.x, tri.y, tri.z};

        const double3 p0 = ld_vec3(W.x_all, gv[0], e, Bs);
        const double3 p1 = ld_vec3(W.x_all, gv[1], e, Bs);
        const double3 p2 = ld_vec3(W.x_all, gv[2], e, Bs);

        const __GEIGEN__::Matrix2x2d dmInv = T.tri_dm_inv[tid];
        const __GEIGEN__::Matrix6x9d PFPX  = __computePFDsPX3D_6x9_double(dmInv);

        __GEIGEN__::Matrix3x2d Ds;
        Ds.m[0][0] = p1.x - p0.x; Ds.m[0][1] = p2.x - p0.x;
        Ds.m[1][0] = p1.y - p0.y; Ds.m[1][1] = p2.y - p0.y;
        Ds.m[2][0] = p1.z - p0.z; Ds.m[2][1] = p2.z - p0.z;

        const __GEIGEN__::Matrix3x2d F = __GEIGEN__::__M3x2_M2x2_Multiply(Ds, dmInv);
        const __GEIGEN__::Matrix3x2d PEPF = __computePEPF_BaraffWitkinStretch_double(
            F, T.cloth_stretch_stiff, T.cloth_shear_stiff, T.strain_rate);
        const __GEIGEN__::Vector6    pepf  = __GEIGEN__::__Mat3x2_to_vec6_double(PEPF);
        const __GEIGEN__::Matrix9x6d PFPXT = __GEIGEN__::__Transpose6x9(PFPX);
        const double                 scale = T.dt * T.dt * T.tri_area[tid];
        const __GEIGEN__::Vector9    f =
            __GEIGEN__::__s_vec9_multiply(__GEIGEN__::__M9x6_v6_multiply(PFPXT, pepf), scale);

        for(int a = 0; a < 3; ++a)
        {
            if(T.boundary_type[gv[a]] != 0) continue;
            const int lv = static_cast<int>(gv[a]) - T.fem_vert_offset;
            g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)] += f.v[3 * a + 0];
            g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)] += f.v[3 * a + 1];
            g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)] += f.v[3 * a + 2];
        }

        if(grad_only_to_cgr) continue;

        __GEIGEN__::Matrix6x6d Hq = __GEIGEN__::__s_M6x6_Multiply(
            __project_BaraffWitkinStretch_H(F, T.strain_rate), T.cloth_stretch_stiff);
        __GEIGEN__::__Mat_add(
            Hq, __GEIGEN__::__s_M6x6_Multiply(__project_BaraffWitkinShear_H(F), T.cloth_shear_stiff), Hq);
        const __GEIGEN__::Matrix9x6d tmp = __GEIGEN__::__M9x6_M6x6_Multiply(PFPXT, Hq);
        __GEIGEN__::Matrix9x9d       H   = __GEIGEN__::__M9x6_M6x9_Multiply(tmp, PFPX);
        H                                = __GEIGEN__::__s_M9x9_Multiply(H, scale);

        for(int ii = 0; ii < 3; ++ii)
        {
            if(T.boundary_type[gv[ii]] != 0) continue;
            for(int jj = 0; jj < 3; ++jj)
            {
                if(T.boundary_type[gv[jj]] != 0) continue;
                const int slot = T.tri_bsr_slots[tid * 9 + ii * 3 + jj];
                for(int r = 0; r < 3; ++r)
                    for(int c = 0; c < 3; ++c)
                        W.fem_bsr_val[bidx(static_cast<size_t>(slot) * 9 + r * 3 + c, e, Bs)] +=
                            H.m[ii * 3 + r][jj * 3 + c];
            }
        }
    }
}

// Conflict-free colored Quadratic Bending Hinge assembly
__global__ void k_assemble_cloth_hinges_color(DeviceSceneTemplate T,
                                              DeviceWorldState    W,
                                              const int*          envs,
                                              int                 n_envs,
                                              int                 c_begin,
                                              int                 c_end,
                                              bool                grad_only_to_cgr)
{
    if(!T.quad_bending_Q || T.bend_stiff <= 0.0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e       = envs[ai];
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;
    double*   g_dst   = grad_only_to_cgr ? W.cg_r : W.rhs_grad;

    for(int ci = c_begin + blockIdx.y * blockDim.y + threadIdx.y;
        ci < c_end;
        ci += gridDim.y * blockDim.y)
    {
        const int   hid  = T.hinge_color_order[ci];
        const uint2 edge = T.tri_edges[hid];
        const uint2 adj  = T.tri_edge_adj[hid];
        if(adj.y == static_cast<uint32_t>(-1)) continue;

        const uint32_t gv[4] = {edge.x, edge.y, adj.x, adj.y};
        const Eigen::Matrix4d Q = T.quad_bending_Q[hid];

        double3 p[4];
#pragma unroll
        for(int a = 0; a < 4; ++a)
            p[a] = ld_vec3(W.x_all, gv[a], e, Bs);

        const double3 r0   = T.rest_vertices[edge.x];
        const double3 r1   = T.rest_vertices[edge.y];
        const double  len  = __GEIGEN__::__norm(__GEIGEN__::__minus(r0, r1));
        const double  coef = len * T.bend_stiff * T.dt * T.dt;

        for(int ii = 0; ii < 4; ++ii)
        {
            if(T.boundary_type[gv[ii]] != 0) continue;
            double gx = 0.0, gy = 0.0, gz = 0.0;
            for(int jj = 0; jj < 4; ++jj)
            {
                const double qij = Q(ii, jj);
                gx += qij * p[jj].x;
                gy += qij * p[jj].y;
                gz += qij * p[jj].z;
            }
            const int lv = static_cast<int>(gv[ii]) - T.fem_vert_offset;
            g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)] += coef * gx;
            g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)] += coef * gy;
            g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)] += coef * gz;

            if(grad_only_to_cgr) continue;

            for(int jj = 0; jj < 4; ++jj)
            {
                if(T.boundary_type[gv[jj]] != 0) continue;
                const int    slot = T.hinge_bsr_slots[hid * 16 + ii * 4 + jj];
                const double hval = coef * Q(ii, jj);
                W.fem_bsr_val[bidx(static_cast<size_t>(slot) * 9 + 0, e, Bs)] += hval;
                W.fem_bsr_val[bidx(static_cast<size_t>(slot) * 9 + 4, e, Bs)] += hval;
                W.fem_bsr_val[bidx(static_cast<size_t>(slot) * 9 + 8, e, Bs)] += hval;
            }
        }
    }
}

__device__ __forceinline__ void add_abd_block12(double*            abd_bsr_val,
                                                int                slot,
                                                int                e,
                                                int                Bs,
                                                const Matrix12x12& H,
                                                bool               transposed)
{
    if(slot < 0) return;
    if(!transposed)
    {
        for(int r = 0; r < 12; ++r)
            for(int c = 0; c < 12; ++c)
                abd_bsr_val[bidx(static_cast<size_t>(slot) * 144 + r * 12 + c, e, Bs)] += H(r, c);
    }
    else
    {
        for(int r = 0; r < 12; ++r)
            for(int c = 0; c < 12; ++c)
                abd_bsr_val[bidx(static_cast<size_t>(slot) * 144 + r * 12 + c, e, Bs)] += H(c, r);
    }
}

// Conflict-free colored ABD joints & drives assembly (kind: 0=joint, 1=rev_drive, 2=pris_joint, 3=pris_drive)
__global__ void k_assemble_abd_couplings_color(DeviceSceneTemplate T,
                                               DeviceWorldState    W,
                                               const int*          envs,
                                               int                 n_envs,
                                               int                 kind,
                                               int                 c_begin,
                                               int                 c_end,
                                               bool                grad_only_to_cgr)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e     = envs[ai];
    const int Bs    = W.B_stride;
    double*   g_dst = grad_only_to_cgr ? W.cg_r : W.rhs_grad;

    for(int ci = c_begin + blockIdx.y * blockDim.y + threadIdx.y;
        ci < c_end;
        ci += gridDim.y * blockDim.y)
    {
        int         pid = -1, cid = -1;
        int4        slots = make_int4(-1, -1, -1, -1);
        Vector12    gp = Vector12::Zero(), gc = Vector12::Zero();
        Matrix12x12 Hpp = Matrix12x12::Zero(), Hcc = Matrix12x12::Zero(), Hpc = Matrix12x12::Zero();

        if(kind == 0)
        {
            const int                   jid = T.joint_color_order[ci];
            const JointConstraintGPUData jnt = T.joints[jid];
            pid   = jnt.parent_body_id;
            cid   = jnt.child_body_id;
            slots = T.joint_bsr_slots[jid];
            const Vector12 qp = ld_q12(W.abd_q, pid, e, Bs);
            const Vector12 qc = ld_q12(W.abd_q, cid, e, Bs);
            joint_constraint_gradient(jnt, qp, qc, T.joint_strength_ratio, gp, gc);
            if(!grad_only_to_cgr)
                joint_constraint_hessian(jnt, T.joint_strength_ratio, Hpp, Hcc, Hpc);
        }
        else if(kind == 1)
        {
            const int                    rid = T.rev_color_order[ci];
            const RevoluteDrivingGPUData drv = get_rev_drive_env(T, W, rid, e);
            pid   = drv.parent_body_id;
            cid   = drv.child_body_id;
            slots = T.rev_bsr_slots[rid];
            const Vector12 qp = ld_q12(W.abd_q, pid, e, Bs);
            const Vector12 qc = ld_q12(W.abd_q, cid, e, Bs);
            revolute_driving_gradient(drv, qp, qc, gp, gc);
            if(!grad_only_to_cgr)
                revolute_driving_hessian(drv, qp, qc, Hpp, Hcc, Hpc);
            if(drv.limit_stiffness > 0.0 && drv.limit_active != 0)
            {
                Vector12    lgp, lgc;
                Matrix12x12 lHpp, lHcc, lHpc;
                revolute_limit_gradient_hessian(drv, qp, qc, lgp, lgc, lHpp, lHcc, lHpc);
                gp += lgp; gc += lgc;
                if(!grad_only_to_cgr)
                {
                    Hpp += lHpp; Hcc += lHcc; Hpc += lHpc;
                }
            }
        }
        else if(kind == 2)
        {
            const int                   pjid = T.pris_j_color_order[ci];
            const PrismaticJointGPUData pj   = get_pris_joint_env(T, W, pjid, e);
            pid   = pj.parent_body_id;
            cid   = pj.child_body_id;
            slots = T.pris_j_bsr_slots[pjid];
            const Vector12 qp = ld_q12(W.abd_q, pid, e, Bs);
            const Vector12 qc = ld_q12(W.abd_q, cid, e, Bs);
            const double   K  = T.prismatic_strength_ratio
                              * (T.abd_scalar_mass[pid] + T.abd_scalar_mass[cid]);
            prismatic_constraint_gradient_hessian(pj, qp, qc, K, gp, gc, Hpp, Hcc, Hpc);
        }
        else
        {
            const int                     pdid = T.pris_d_color_order[ci];
            const PrismaticDrivingGPUData drv  = get_pris_drive_env(T, W, pdid, e);
            pid   = drv.parent_body_id;
            cid   = drv.child_body_id;
            slots = T.pris_d_bsr_slots[pdid];
            const Vector12 qp = ld_q12(W.abd_q, pid, e, Bs);
            const Vector12 qc = ld_q12(W.abd_q, cid, e, Bs);
            prismatic_driving_gradient_hessian(drv, qp, qc, gp, gc, Hpp, Hcc, Hpc);
            if(drv.pen_limit_stiffness > 0.0)
            {
                Vector12    lgp, lgc;
                Matrix12x12 lHpp, lHcc, lHpc;
                prismatic_limit_gradient_hessian(drv, qp, qc, lgp, lgc, lHpp, lHcc, lHpc);
                gp += lgp; gc += lgc;
                if(!grad_only_to_cgr)
                {
                    Hpp += lHpp; Hcc += lHcc; Hpc += lHpc;
                }
            }
        }

        const bool p_fixed = (T.abd_is_fixed[pid] != 0);
        const bool c_fixed = (T.abd_is_fixed[cid] != 0);
        if(!p_fixed)
        {
#pragma unroll
            for(int d = 0; d < 12; ++d)
                g_dst[bidx(pid * 12 + d, e, Bs)] += gp(d);
            if(!grad_only_to_cgr)
                add_abd_block12(W.abd_bsr_val, slots.x, e, Bs, Hpp, false);
        }
        if(!c_fixed)
        {
#pragma unroll
            for(int d = 0; d < 12; ++d)
                g_dst[bidx(cid * 12 + d, e, Bs)] += gc(d);
            if(!grad_only_to_cgr)
                add_abd_block12(W.abd_bsr_val, slots.w, e, Bs, Hcc, false);
        }
        if(!grad_only_to_cgr && !p_fixed && !c_fixed)
        {
            add_abd_block12(W.abd_bsr_val, slots.y, e, Bs, Hpc, false);
            add_abd_block12(W.abd_bsr_val, slots.z, e, Bs, Hpc, true);
        }
    }
}

// Compute per-contact barrier gradient & LowRankSlot (1 slot per DCD pair)
__global__ void k_compute_barrier_lowrank(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs,
                                          double              kappa_override,
                                          bool                grad_only)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int    e      = envs[ai];
    const int    Bs     = W.B_stride;
    const int    n_dcd  = W.dcd_count[e];
    const int    n_fric = (!grad_only && T.friction_rate > 0.0) ? W.fric_count[e] : 0;
    const int    need_lr = n_dcd + 2 * n_fric;

    if(blockIdx.y == 0 && threadIdx.y == 0)
    {
        if(!grad_only)
        {
            if(need_lr <= W.lr_cap)
                W.lr_count[e] = need_lr;
            else
            {
                W.lr_count[e] = 0;
                atomicOr(&W.overflow_mask[e], 4);
            }
        }
    }

    const double Kp = (kappa_override > 0.0) ? kappa_override : W.kappa[e];

    for(int idx = blockIdx.y * blockDim.y + threadIdx.y;
        idx < n_dcd;
        idx += gridDim.y * blockDim.y)
    {
        const int4 M = W.dcd_pairs[bidx(idx, e, Bs)];
        uint4      vids = make_uint4(0, 0, 0, 0);
        uint8_t    nv   = 0;
        double     c[12] = {0,0,0, 0,0,0, 0,0,0, 0,0,0};
        double     dis2  = T.dHat;

        if(M.x >= 0 && M.w >= 0)
        {
            vids = make_uint4(M.x, M.y, M.z, M.w);
            nv   = 4;
            const double3 p0 = ld_vec3(W.x_all, M.x, e, Bs);
            const double3 p1 = ld_vec3(W.x_all, M.y, e, Bs);
            const double3 p2 = ld_vec3(W.x_all, M.z, e, Bs);
            const double3 p3 = ld_vec3(W.x_all, M.w, e, Bs);
            _d_EE(p0, p1, p2, p3, dis2);
            pFpx_ee2_col8_d(p0, p1, p2, p3, T.dHat_sqrt, c);
        }
        else if(M.x < 0)
        {
            const uint32_t v0I = static_cast<uint32_t>(-M.x - 1);
            const double3  p0  = ld_vec3(W.x_all, v0I, e, Bs);
            const double3  p1  = ld_vec3(W.x_all, M.y, e, Bs);
            if(M.z < 0 && M.y >= 0)
            {
                vids = make_uint4(v0I, M.y, 0, 0);
                nv   = 2;
                _d_PP(p0, p1, dis2);
                pFpx_pp2_vec6_d(p0, p1, T.dHat_sqrt, c);
            }
            else if(M.w < 0 && M.y >= 0)
            {
                vids = make_uint4(v0I, M.y, M.z, 0);
                nv   = 3;
                const double3 p2 = ld_vec3(W.x_all, M.z, e, Bs);
                _d_PE(p0, p1, p2, dis2);
                pFpx_pe2_col3_d(p0, p1, p2, T.dHat_sqrt, c);
            }
            else if(M.w >= 0)
            {
                vids = make_uint4(v0I, M.y, M.z, M.w);
                nv   = 4;
                const double3 p2 = ld_vec3(W.x_all, M.z, e, Bs);
                const double3 p3 = ld_vec3(W.x_all, M.w, e, Bs);
                _d_PT(p0, p1, p2, p3, dis2);
                pFpx_pt2_col8_d(p0, p1, p2, p3, T.dHat_sqrt, c);
            }
        }

        double pk1  = 0.0;
        double s_lr = 0.0;
        if(nv > 0 && dis2 > 0.0 && dis2 < T.dHat)
        {
            const double dis = sqrt(dis2);
            const double fnn = dis / T.dHat_sqrt;
            const double I5  = dis2 / T.dHat;
            pk1              = fnn * barrier_pk1_scale_rank2(I5, Kp, T.dHat);
            if(!grad_only)
                s_lr = sqrt(barrier_lambda0_rank2(I5, dis2, Kp, T.dHat));
        }

#pragma unroll
        for(int m = 0; m < 12; ++m)
            W.barrier_grad_c[bidx(static_cast<size_t>(idx) * 12 + m, e, Bs)] = pk1 * c[m];

        if(!grad_only && need_lr <= W.lr_cap)
        {
            W.lr_vids[bidx(idx, e, Bs)]   = vids;
            W.lr_nverts[bidx(idx, e, Bs)] = nv;
#pragma unroll
            for(int m = 0; m < 12; ++m)
                W.lr_u[bidx(static_cast<size_t>(idx) * 12 + m, e, Bs)] = s_lr * c[m];
        }
    }
}

// Compute per-contact lagged friction gradient & up to 2 LowRankSlots per friction pair
__global__ void k_compute_friction_lowrank(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          envs,
                                           int                 n_envs)
{
    if(T.friction_rate <= 0.0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e      = envs[ai];
    const int Bs     = W.B_stride;
    const int n_dcd  = W.dcd_count[e];
    const int n_fric = W.fric_count[e];
    const int need_lr = n_dcd + 2 * n_fric;
    const double eps2 = T.fDhat * T.dt * T.dt;
    const double eps  = sqrt(eps2);
    const double mu   = T.friction_rate;

    for(int idx = blockIdx.y * blockDim.y + threadIdx.y;
        idx < n_fric;
        idx += gridDim.y * blockDim.y)
    {
        const int4                   M     = W.fric_pairs[bidx(idx, e, Bs)];
        const double                 lastH = W.fric_lastH[bidx(idx, e, Bs)];
        const double2                dc    = W.fric_distCoord[bidx(idx, e, Bs)];
        const __GEIGEN__::Matrix3x2d tb    = W.fric_tanBasis[bidx(idx, e, Bs)];

        uint4   vids = make_uint4(0, 0, 0, 0);
        uint8_t nv   = 0;
        double  w_lift[4] = {0.0, 0.0, 0.0, 0.0};
        double3 relDX3D   = make_double3(0.0, 0.0, 0.0);

        auto vdiff = [&](uint32_t v) -> double3 {
            return __GEIGEN__::__minus(ld_vec3(W.x_all, v, e, Bs),
                                       ld_vec3(W.x_prev_all, v, e, Bs));
        };

        if(M.x >= 0)
        {
            vids = make_uint4(M.x, M.y, M.z, M.w);
            nv   = 4;
            w_lift[0] = 1.0 - dc.x; w_lift[1] = dc.x; w_lift[2] = dc.y - 1.0; w_lift[3] = -dc.y;
            const double3 d0 = vdiff(M.x), d1 = vdiff(M.y), d2 = vdiff(M.z), d3 = vdiff(M.w);
            relDX3D = make_double3(w_lift[0]*d0.x + w_lift[1]*d1.x + w_lift[2]*d2.x + w_lift[3]*d3.x,
                                   w_lift[0]*d0.y + w_lift[1]*d1.y + w_lift[2]*d2.y + w_lift[3]*d3.y,
                                   w_lift[0]*d0.z + w_lift[1]*d1.z + w_lift[2]*d2.z + w_lift[3]*d3.z);
        }
        else
        {
            const uint32_t v0I = static_cast<uint32_t>(-M.x - 1);
            if(M.z < 0 && M.y >= 0)
            {
                vids = make_uint4(v0I, M.y, 0, 0);
                nv   = 2;
                w_lift[0] = 1.0; w_lift[1] = -1.0;
                relDX3D = __GEIGEN__::__minus(vdiff(v0I), vdiff(M.y));
            }
            else if(M.w < 0 && M.y >= 0)
            {
                vids = make_uint4(v0I, M.y, M.z, 0);
                nv   = 3;
                w_lift[0] = 1.0; w_lift[1] = dc.x - 1.0; w_lift[2] = -dc.x;
                const double3 d0 = vdiff(v0I), d1 = vdiff(M.y), d2 = vdiff(M.z);
                relDX3D = make_double3(w_lift[0]*d0.x + w_lift[1]*d1.x + w_lift[2]*d2.x,
                                       w_lift[0]*d0.y + w_lift[1]*d1.y + w_lift[2]*d2.y,
                                       w_lift[0]*d0.z + w_lift[1]*d1.z + w_lift[2]*d2.z);
            }
            else if(M.w >= 0)
            {
                vids = make_uint4(v0I, M.y, M.z, M.w);
                nv   = 4;
                w_lift[0] = 1.0; w_lift[1] = -1.0 + dc.x + dc.y; w_lift[2] = -dc.x; w_lift[3] = -dc.y;
                const double3 d0 = vdiff(v0I), d1 = vdiff(M.y), d2 = vdiff(M.z), d3 = vdiff(M.w);
                relDX3D = make_double3(w_lift[0]*d0.x + w_lift[1]*d1.x + w_lift[2]*d2.x + w_lift[3]*d3.x,
                                       w_lift[0]*d0.y + w_lift[1]*d1.y + w_lift[2]*d2.y + w_lift[3]*d3.y,
                                       w_lift[0]*d0.z + w_lift[1]*d1.z + w_lift[2]*d2.z + w_lift[3]*d3.z);
            }
        }

        const double2 relDX = make_double2(
            tb.m[0][0]*relDX3D.x + tb.m[1][0]*relDX3D.y + tb.m[2][0]*relDX3D.z,
            tb.m[0][1]*relDX3D.x + tb.m[1][1]*relDX3D.y + tb.m[2][1]*relDX3D.z);
        const double relDXSq = relDX.x * relDX.x + relDX.y * relDX.y;

        double g_scale = 0.0;
        double m00 = 0.0, m01 = 0.0, m11 = 0.0;
        if(nv > 0 && lastH > 0.0)
        {
            if(relDXSq > eps2)
            {
                const double rn  = sqrt(relDXSq);
                const double inv = 1.0 / (relDXSq * rn);
                g_scale          = 1.0 / rn;
                m00              = g_scale - relDX.x * relDX.x * inv;
                m01              = -relDX.x * relDX.y * inv;
                m11              = g_scale - relDX.y * relDX.y * inv;
            }
            else
            {
                double f1d = 0.0, f2 = 0.0;
                bfric::f1_SF_div_relDXNorm(relDXSq, eps, f1d);
                bfric::f2_SF(relDXSq, eps, f2);
                g_scale = f1d;
                m00     = f1d;
                m11     = f1d;
                if(f2 != f1d && relDXSq > 0.0)
                {
                    const double s = (f1d - f2) / relDXSq;
                    m00 -= s * relDX.x * relDX.x;
                    m01 -= s * relDX.x * relDX.y;
                    m11 -= s * relDX.y * relDX.y;
                }
            }
        }

        const double2 g_tan = make_double2(relDX.x * g_scale * mu * lastH,
                                           relDX.y * g_scale * mu * lastH);
        const double3 g3 = make_double3(tb.m[0][0]*g_tan.x + tb.m[0][1]*g_tan.y,
                                        tb.m[1][0]*g_tan.x + tb.m[1][1]*g_tan.y,
                                        tb.m[2][0]*g_tan.x + tb.m[2][1]*g_tan.y);
#pragma unroll
        for(int a = 0; a < 4; ++a)
        {
            W.fric_grad_c[bidx(static_cast<size_t>(idx) * 12 + a * 3 + 0, e, Bs)] = w_lift[a] * g3.x;
            W.fric_grad_c[bidx(static_cast<size_t>(idx) * 12 + a * 3 + 1, e, Bs)] = w_lift[a] * g3.y;
            W.fric_grad_c[bidx(static_cast<size_t>(idx) * 12 + a * 3 + 2, e, Bs)] = w_lift[a] * g3.z;
        }

        if(need_lr <= W.lr_cap)
        {
            double  lam[2] = {0.0, 0.0};
            double2 ev[2];
            bfric::sym_eig_pd_2x2(m00, m01, m11, lam[0], ev[0], lam[1], ev[1]);
#pragma unroll
            for(int r = 0; r < 2; ++r)
            {
                const int    lslot = n_dcd + 2 * idx + r;
                const double sc    = (lam[r] > 0.0 && mu * lastH > 0.0) ? sqrt(mu * lastH * lam[r]) : 0.0;
                const double3 dir3 = make_double3(
                    sc * (tb.m[0][0]*ev[r].x + tb.m[0][1]*ev[r].y),
                    sc * (tb.m[1][0]*ev[r].x + tb.m[1][1]*ev[r].y),
                    sc * (tb.m[2][0]*ev[r].x + tb.m[2][1]*ev[r].y));
                W.lr_vids[bidx(lslot, e, Bs)]   = vids;
                W.lr_nverts[bidx(lslot, e, Bs)] = nv;
#pragma unroll
                for(int a = 0; a < 4; ++a)
                {
                    W.lr_u[bidx(static_cast<size_t>(lslot) * 12 + a * 3 + 0, e, Bs)] = w_lift[a] * dir3.x;
                    W.lr_u[bidx(static_cast<size_t>(lslot) * 12 + a * 3 + 1, e, Bs)] = w_lift[a] * dir3.y;
                    W.lr_u[bidx(static_cast<size_t>(lslot) * 12 + a * 3 + 2, e, Bs)] = w_lift[a] * dir3.z;
                }
            }
        }
    }
}

// Deterministic per-world ground + contact gradient & diagonal scatter (1 thread per world, 32-world coalesced!)
__global__ void k_scatter_contacts_deterministic(DeviceSceneTemplate T,
                                                 DeviceWorldState    W,
                                                 const int*          envs,
                                                 int                 n_envs,
                                                 double              kappa_override,
                                                 bool                grad_only_to_cgz)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int    e   = envs[ai];
    const int    Bs  = W.B_stride;
    const double Kp  = (kappa_override > 0.0) ? kappa_override : W.kappa[e];

    if(!grad_only_to_cgz && (W.overflow_mask[e] & 4) != 0)
        return;

    // 1. Ground barrier (gp_verts is canonically sorted -> unique surface vertices!)
    const int ng = W.gp_count[e];
    const double3 nrm = T.ground_normal;
    for(int i = 0; i < ng; ++i)
    {
        const uint32_t vid   = W.gp_verts[bidx(i, e, Bs)];
        const double3  p     = ld_vec3(W.x_all, vid, e, Bs);
        const double   dist  = __GEIGEN__::__v_vec_dot(nrm, p) - T.ground_offset;
        if(dist <= 0.0 || dist * dist >= T.dHat) continue;
        const double dist2 = dist * dist;
        const double t     = dist2 - T.dHat;
        const double g_b   = -2.0 * t * log(dist2 / T.dHat) - (t * t) / dist2;
        const double H_b   = (-2.0 * log(dist2 / T.dHat) - 4.0 * t / dist2) + (t * t) / (dist2 * dist2);
        const double3 g3   = __GEIGEN__::__s_vec_multiply(nrm, Kp * g_b * 2.0 * dist);
        add_vec3(W.y_all, vid, e, Bs, g3);

        if(!grad_only_to_cgz)
        {
            double param = 4.0 * H_b * dist2 + 2.0 * g_b;
            if(param > 0.0)
            {
                const double s = Kp * param;
                Matrix3x3 H3;
                H3(0,0) = s*nrm.x*nrm.x; H3(0,1) = s*nrm.x*nrm.y; H3(0,2) = s*nrm.x*nrm.z;
                H3(1,0) = H3(0,1);       H3(1,1) = s*nrm.y*nrm.y; H3(1,2) = s*nrm.y*nrm.z;
                H3(2,0) = H3(0,2);       H3(2,1) = H3(1,2);       H3(2,2) = s*nrm.z*nrm.z;

                if(static_cast<int>(vid) < T.abd_vert_num)
                {
                    const int b = T.point_id_to_body_id[vid];
                    if(!T.abd_is_fixed[b])
                    {
                        const double3 xb = T.abd_point_xbar[vid];
                        const ABDJacobi J(Vector3(xb.x, xb.y, xb.z));
                        const Matrix12x12 Hb = ABDJacobi::JT_H_J(J.T(), H3, J);
                        const int dslot = T.abd_bsr_diag_slot[b];
                        for(int r = 0; r < 12; ++r)
                            for(int c = 0; c < 12; ++c)
                                W.abd_bsr_val[bidx(static_cast<size_t>(dslot) * 144 + r * 12 + c, e, Bs)] += Hb(r, c);
                    }
                }
                else
                {
                    const int lv = static_cast<int>(vid) - T.fem_vert_offset;
                    if(T.boundary_type[vid] == 0)
                    {
                        const int dslot = T.fem_bsr_diag_slot[lv];
                        for(int r = 0; r < 3; ++r)
                            for(int c = 0; c < 3; ++c)
                                W.fem_bsr_val[bidx(static_cast<size_t>(dslot) * 9 + r * 3 + c, e, Bs)] += H3(r, c);
                    }
                }
            }
        }
    }

    // 2. Lagged ground friction (only during full Newton assembly, not initKappa)
    if(!grad_only_to_cgz && T.gd_friction_rate > 0.0)
    {
        const int    ngf  = W.fric_gd_count[e];
        const double eps2 = T.fDhat * T.dt * T.dt;
        const double eps  = sqrt(eps2);

        double3 t1, t2;
        {
            double3 ref = (fabs(nrm.x) > 0.9) ? make_double3(0.0, 1.0, 0.0) : make_double3(1.0, 0.0, 0.0);
            t1          = __GEIGEN__::__normalized(__GEIGEN__::__v_vec_cross(nrm, ref));
            t2          = __GEIGEN__::__v_vec_cross(nrm, t1);
        }
        const double t1a[3] = {t1.x, t1.y, t1.z};
        const double t2a[3] = {t2.x, t2.y, t2.z};

        for(int i = 0; i < ngf; ++i)
        {
            const uint32_t vid  = W.fric_gd_verts[bidx(i, e, Bs)];
            const double   mult = T.gd_friction_rate * W.fric_gd_lastH[bidx(i, e, Bs)];
            if(mult <= 0.0) continue;

            const double3 vd = __GEIGEN__::__minus(ld_vec3(W.x_all, vid, e, Bs),
                                                   ld_vec3(W.x_prev_all, vid, e, Bs));
            const double3 vp = __GEIGEN__::__minus(
                vd, __GEIGEN__::__s_vec_multiply(nrm, __GEIGEN__::__v_vec_dot(vd, nrm)));
            const double vp2 = __GEIGEN__::__squaredNorm(vp);
            const double gs  = (vp2 > eps2) ? (mult / sqrt(vp2)) : (mult / eps);
            add_vec3(W.y_all, vid, e, Bs, __GEIGEN__::__s_vec_multiply(vp, gs));

            double p00 = 0.0, p01 = 0.0, p11 = 0.0;
            if(vp2 > eps2)
            {
                const double rx  = __GEIGEN__::__v_vec_dot(t1, vp);
                const double ry  = __GEIGEN__::__v_vec_dot(t2, vp);
                const double rn  = sqrt(vp2);
                const double inv = mult / (vp2 * rn);
                const double m00 = (mult / rn) - rx * rx * inv;
                const double m01 = -rx * ry * inv;
                const double m11 = (mult / rn) - ry * ry * inv;
                double l0, l1; double2 v0, v1;
                bfric::sym_eig_pd_2x2(m00, m01, m11, l0, v0, l1, v1);
                p00 = l0 * v0.x * v0.x + l1 * v1.x * v1.x;
                p01 = l0 * v0.x * v0.y + l1 * v1.x * v1.y;
                p11 = l0 * v0.y * v0.y + l1 * v1.y * v1.y;
            }
            else
            {
                p00 = mult / eps;
                p11 = mult / eps;
            }

            Matrix3x3 H3;
            for(int r = 0; r < 3; ++r)
                for(int c = 0; c < 3; ++c)
                    H3(r, c) = t1a[r]*p00*t1a[c] + t1a[r]*p01*t2a[c]
                             + t2a[r]*p01*t1a[c] + t2a[r]*p11*t2a[c];

            if(static_cast<int>(vid) < T.abd_vert_num)
            {
                const int b = T.point_id_to_body_id[vid];
                if(!T.abd_is_fixed[b])
                {
                    const double3 xb = T.abd_point_xbar[vid];
                    const ABDJacobi J(Vector3(xb.x, xb.y, xb.z));
                    const Matrix12x12 Hb = ABDJacobi::JT_H_J(J.T(), H3, J);
                    const int dslot = T.abd_bsr_diag_slot[b];
                    for(int r = 0; r < 12; ++r)
                        for(int c = 0; c < 12; ++c)
                            W.abd_bsr_val[bidx(static_cast<size_t>(dslot) * 144 + r * 12 + c, e, Bs)] += Hb(r, c);
                }
            }
            else
            {
                const int lv = static_cast<int>(vid) - T.fem_vert_offset;
                if(T.boundary_type[vid] == 0)
                {
                    const int dslot = T.fem_bsr_diag_slot[lv];
                    for(int r = 0; r < 3; ++r)
                        for(int c = 0; c < 3; ++c)
                            W.fem_bsr_val[bidx(static_cast<size_t>(dslot) * 9 + r * 3 + c, e, Bs)] += H3(r, c);
                }
            }
        }
    }

    // 3. Surface-surface barrier & friction gradients into y_all
    const int n_dcd = W.dcd_count[e];
    for(int idx = 0; idx < n_dcd; ++idx)
    {
        const int4 M = W.dcd_pairs[bidx(idx, e, Bs)];
        uint32_t v[4] = {0, 0, 0, 0};
        int nv = 0;
        if(M.x >= 0 && M.w >= 0) { v[0]=M.x; v[1]=M.y; v[2]=M.z; v[3]=M.w; nv=4; }
        else if(M.x < 0)
        {
            v[0] = static_cast<uint32_t>(-M.x - 1); v[1] = M.y;
            if(M.z < 0) nv = 2;
            else if(M.w < 0) { v[2] = M.z; nv = 3; }
            else { v[2] = M.z; v[3] = M.w; nv = 4; }
        }
        for(int a = 0; a < nv; ++a)
        {
            const double gx = W.barrier_grad_c[bidx(static_cast<size_t>(idx)*12 + a*3 + 0, e, Bs)];
            const double gy = W.barrier_grad_c[bidx(static_cast<size_t>(idx)*12 + a*3 + 1, e, Bs)];
            const double gz = W.barrier_grad_c[bidx(static_cast<size_t>(idx)*12 + a*3 + 2, e, Bs)];
            add_vec3(W.y_all, v[a], e, Bs, make_double3(gx, gy, gz));
        }
    }

    if(!grad_only_to_cgz && T.friction_rate > 0.0)
    {
        const int n_fric = W.fric_count[e];
        for(int idx = 0; idx < n_fric; ++idx)
        {
            const int4 M = W.fric_pairs[bidx(idx, e, Bs)];
            uint32_t v[4] = {0, 0, 0, 0};
            int nv = 0;
            if(M.x >= 0 && M.w >= 0) { v[0]=M.x; v[1]=M.y; v[2]=M.z; v[3]=M.w; nv=4; }
            else if(M.x < 0)
            {
                v[0] = static_cast<uint32_t>(-M.x - 1); v[1] = M.y;
                if(M.z < 0) nv = 2;
                else if(M.w < 0) { v[2] = M.z; nv = 3; }
                else { v[2] = M.z; v[3] = M.w; nv = 4; }
            }
            for(int a = 0; a < nv; ++a)
            {
                const double gx = W.fric_grad_c[bidx(static_cast<size_t>(idx)*12 + a*3 + 0, e, Bs)];
                const double gy = W.fric_grad_c[bidx(static_cast<size_t>(idx)*12 + a*3 + 1, e, Bs)];
                const double gz = W.fric_grad_c[bidx(static_cast<size_t>(idx)*12 + a*3 + 2, e, Bs)];
                add_vec3(W.y_all, v[a], e, Bs, make_double3(gx, gy, gz));
            }
        }
    }
}

// Pre-fold ABD chain-rule pullback w_{k,b} = sum_{a: body(v_a)==b} J(xbar[v_a])^T u_{k,a} ONCE per Newton step!
__global__ void k_precompute_abd_lowrank_w(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          envs,
                                           int                 n_envs)
{
    if(T.abd_body_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if((W.overflow_mask[e] & 4) != 0) return;
    const int n_lr = W.lr_count[e];
    const int Bs   = W.B_stride;

    for(int k = blockIdx.y * blockDim.y + threadIdx.y;
        k < n_lr;
        k += gridDim.y * blockDim.y)
    {
        int      b0 = -1, b1 = -1;
        Vector12 w0 = Vector12::Zero();
        Vector12 w1 = Vector12::Zero();
        const int nv = static_cast<int>(W.lr_nverts[bidx(k, e, Bs)]);
        if(nv > 0)
        {
            const uint4    vids = W.lr_vids[bidx(k, e, Bs)];
            const uint32_t v[4] = {vids.x, vids.y, vids.z, vids.w};
            for(int a = 0; a < nv; ++a)
            {
                const int va = static_cast<int>(v[a]);
                if(va < T.abd_vert_num)
                {
                    const int b = T.point_id_to_body_id[va];
                    if(b >= 0 && b < T.abd_body_num && !T.abd_is_fixed[b])
                    {
                        const size_t   ubase = static_cast<size_t>(k) * 12 + a * 3;
                        const double3  xb    = T.abd_point_xbar[va];
                        const Vector12 wa    = ABDJacobi(Vector3(xb.x, xb.y, xb.z)).T()
                                            * Vector3(W.lr_u[bidx(ubase + 0, e, Bs)],
                                                      W.lr_u[bidx(ubase + 1, e, Bs)],
                                                      W.lr_u[bidx(ubase + 2, e, Bs)]);
                        if(b0 < 0 || b0 == b)      { b0 = b; w0 += wa; }
                        else if(b1 < 0 || b1 == b) { b1 = b; w1 += wa; }
                    }
                }
            }
        }
        W.lr_abd_b0[bidx(k, e, Bs)] = b0;
        W.lr_abd_b1[bidx(k, e, Bs)] = b1;
        if(b0 >= 0) st_q12(W.lr_abd_w0, k, e, Bs, w0);
        if(b1 >= 0) st_q12(W.lr_abd_w1, k, e, Bs, w1);
    }
}

// Per-Newton-step deterministic Block-CSR transpose of low-rank contact slots (zero atomics, 0-ULP C1!)
__global__ void k_build_lowrank_block_csr(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs)
{
    const int tx         = threadIdx.x;
    const int ty         = threadIdx.y;  // 0..7
    const int ai         = blockIdx.x * 32 + tx;
    const int e          = (ai < n_envs) ? envs[ai] : -1;
    const int Bs         = W.B_stride;
    const int num_blocks = T.abd_body_num + T.fem_vert_num;

    if(e >= 0)
    {
        for(int blk = ty; blk <= num_blocks; blk += 8)
            W.lr_blk_ptr[bidx(blk, e, Bs)] = 0;
    }
    __syncthreads();

    if(ty == 0 && e >= 0 && (W.overflow_mask[e] & 4) == 0)
    {
        const int n_lr = W.lr_count[e];
        for(int k = 0; k < n_lr; ++k)
        {
            const int nv = static_cast<int>(W.lr_nverts[bidx(k, e, Bs)]);
            if(nv <= 0) continue;
            if(T.abd_body_num > 0)
            {
                const int b0 = W.lr_abd_b0[bidx(k, e, Bs)];
                const int b1 = W.lr_abd_b1[bidx(k, e, Bs)];
                if(b0 >= 0) W.lr_blk_ptr[bidx(b0 + 1, e, Bs)] += 1;
                if(b1 >= 0) W.lr_blk_ptr[bidx(b1 + 1, e, Bs)] += 1;
            }
            const uint4    vids = W.lr_vids[bidx(k, e, Bs)];
            const uint32_t v[4] = {vids.x, vids.y, vids.z, vids.w};
            for(int a = 0; a < nv; ++a)
            {
                const int va = static_cast<int>(v[a]);
                if(va >= T.fem_vert_offset && T.boundary_type[va] == 0)
                {
                    const int blk = T.abd_body_num + (va - T.fem_vert_offset);
                    W.lr_blk_ptr[bidx(blk + 1, e, Bs)] += 1;
                }
            }
        }

        int running = 0;
        for(int blk = 0; blk < num_blocks; ++blk)
        {
            const int cnt                      = W.lr_blk_ptr[bidx(blk + 1, e, Bs)];
            W.lr_blk_cur[bidx(blk, e, Bs)]     = running;
            running += cnt;
            W.lr_blk_ptr[bidx(blk + 1, e, Bs)] = running;
        }

        for(int k = 0; k < n_lr; ++k)
        {
            const int nv = static_cast<int>(W.lr_nverts[bidx(k, e, Bs)]);
            if(nv <= 0) continue;
            if(T.abd_body_num > 0)
            {
                const int b0 = W.lr_abd_b0[bidx(k, e, Bs)];
                const int b1 = W.lr_abd_b1[bidx(k, e, Bs)];
                if(b0 >= 0)
                {
                    const int pos                      = W.lr_blk_cur[bidx(b0, e, Bs)]++;
                    W.lr_blk_entries[bidx(pos, e, Bs)] = (static_cast<uint32_t>(k) << 2) | 0u;
                }
                if(b1 >= 0)
                {
                    const int pos                      = W.lr_blk_cur[bidx(b1, e, Bs)]++;
                    W.lr_blk_entries[bidx(pos, e, Bs)] = (static_cast<uint32_t>(k) << 2) | 1u;
                }
            }
            const uint4    vids = W.lr_vids[bidx(k, e, Bs)];
            const uint32_t v[4] = {vids.x, vids.y, vids.z, vids.w};
            for(int a = 0; a < nv; ++a)
            {
                const int va = static_cast<int>(v[a]);
                if(va >= T.fem_vert_offset && T.boundary_type[va] == 0)
                {
                    const int blk                      = T.abd_body_num + (va - T.fem_vert_offset);
                    const int pos                      = W.lr_blk_cur[bidx(blk, e, Bs)]++;
                    W.lr_blk_entries[bidx(pos, e, Bs)] =
                        (static_cast<uint32_t>(k) << 2) | static_cast<uint32_t>(a);
                }
            }
        }
    }
}

// Parallel 144-thread/body + per-FEM-vert low-rank contact diagonal assembly (REG ~24, STACK: 0!)
__global__ void k_accumulate_lowrank_contact_diag(DeviceSceneTemplate T,
                                                  DeviceWorldState    W,
                                                  const int*          envs,
                                                  int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if((W.overflow_mask[e] & 4) != 0 || W.lr_count[e] <= 0) return;

    const int Bs        = W.B_stride;
    const int n_abd_144 = 144 * T.abd_body_num;
    const int total_it  = n_abd_144 + T.fem_vert_num;

    for(int it = blockIdx.y * blockDim.y + threadIdx.y;
        it < total_it;
        it += gridDim.y * blockDim.y)
    {
        if(it < n_abd_144)
        {
            const int b   = it / 144;
            const int rc  = it % 144;
            const int r   = rc / 12;
            const int c   = rc % 12;
            const int beg = W.lr_blk_ptr[bidx(b, e, Bs)];
            const int end = W.lr_blk_ptr[bidx(b + 1, e, Bs)];
            if(beg >= end) continue;

            double acc = 0.0;
            for(int p = beg; p < end; ++p)
            {
                const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
                const uint32_t k      = packed >> 2;
                const double*  wbuf   = ((packed & 3u) == 0u) ? W.lr_abd_w0 : W.lr_abd_w1;
                const size_t   wbase  = static_cast<size_t>(k) * 12;
                acc += wbuf[bidx(wbase + r, e, Bs)] * wbuf[bidx(wbase + c, e, Bs)];
            }
            W.abd_contact_diag[bidx(static_cast<size_t>(b) * 144 + rc, e, Bs)] += acc;
        }
        else
        {
            const int lv  = it - n_abd_144;
            const int blk = T.abd_body_num + lv;
            const int beg = W.lr_blk_ptr[bidx(blk, e, Bs)];
            const int end = W.lr_blk_ptr[bidx(blk + 1, e, Bs)];
            if(beg >= end) continue;

            double d00 = 0.0, d01 = 0.0, d02 = 0.0, d11 = 0.0, d12 = 0.0, d22 = 0.0;
            for(int p = beg; p < end; ++p)
            {
                const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
                const uint32_t k      = packed >> 2;
                const uint32_t a      = packed & 3u;
                const size_t   ubase  = static_cast<size_t>(k) * 12 + a * 3;
                const double   ux     = W.lr_u[bidx(ubase + 0, e, Bs)];
                const double   uy     = W.lr_u[bidx(ubase + 1, e, Bs)];
                const double   uz     = W.lr_u[bidx(ubase + 2, e, Bs)];
                d00 += ux * ux;
                d01 += ux * uy;
                d02 += ux * uz;
                d11 += uy * uy;
                d12 += uy * uz;
                d22 += uz * uz;
            }
            const size_t dbase = static_cast<size_t>(lv) * 9;
            W.fem_contact_diag[bidx(dbase + 0, e, Bs)] += d00;
            W.fem_contact_diag[bidx(dbase + 1, e, Bs)] += d01;
            W.fem_contact_diag[bidx(dbase + 2, e, Bs)] += d02;
            W.fem_contact_diag[bidx(dbase + 3, e, Bs)] += d01;
            W.fem_contact_diag[bidx(dbase + 4, e, Bs)] += d11;
            W.fem_contact_diag[bidx(dbase + 5, e, Bs)] += d12;
            W.fem_contact_diag[bidx(dbase + 6, e, Bs)] += d02;
            W.fem_contact_diag[bidx(dbase + 7, e, Bs)] += d12;
            W.fem_contact_diag[bidx(dbase + 8, e, Bs)] += d22;
        }
    }
}

// Parallel 2D pullback of y_all contact forces into ABD & FEM solver DOFs
__global__ void k_pullback_contact_rhs(DeviceSceneTemplate T,
                                       DeviceWorldState    W,
                                       const int*          envs,
                                       int                 n_envs,
                                       bool                grad_only_to_cgz)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(!grad_only_to_cgz && (W.overflow_mask[e] & 4) != 0) return;

    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;
    double*   dst     = grad_only_to_cgz ? W.cg_z : W.rhs_grad;

    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        if(T.abd_is_fixed[b])
        {
            if(grad_only_to_cgz)
            {
                for(int d = 0; d < 12; ++d)
                    dst[bidx(b * 12 + d, e, Bs)] = 0.0;
            }
            else
            {
                const int dslot = T.abd_bsr_diag_slot[b];
                for(int r = 0; r < 12; ++r)
                    for(int c = 0; c < 12; ++c)
                        W.abd_bsr_val[bidx(static_cast<size_t>(dslot) * 144 + r * 12 + c, e, Bs)] =
                            (r == c) ? 1.0 : 0.0;
            }
            continue;
        }
        Vector12  gb    = Vector12::Zero();
        const int v_beg = T.abd_body_v_off[b];
        const int v_end = T.abd_body_v_off[b + 1];
        for(int v = v_beg; v < v_end; ++v)
        {
            const double3 fv = ld_vec3(W.y_all, v, e, Bs);
            if(fv.x == 0.0 && fv.y == 0.0 && fv.z == 0.0) continue;
            const double3 xb = T.abd_point_xbar[v];
            gb += ABDJacobi(Vector3(xb.x, xb.y, xb.z)).T() * Vector3(fv.x, fv.y, fv.z);
        }
        for(int d = 0; d < 12; ++d)
        {
            if(grad_only_to_cgz) dst[bidx(b * 12 + d, e, Bs)] = gb(d);
            else                 dst[bidx(b * 12 + d, e, Bs)] += gb(d);
        }
    }

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        const int gv = T.fem_vert_offset + lv;
        if(T.boundary_type[gv] != 0)
        {
            dst[bidx(abd_off + lv * 3 + 0, e, Bs)] = 0.0;
            dst[bidx(abd_off + lv * 3 + 1, e, Bs)] = 0.0;
            dst[bidx(abd_off + lv * 3 + 2, e, Bs)] = 0.0;
            if(!grad_only_to_cgz)
            {
                const int dslot = T.fem_bsr_diag_slot[lv];
                for(int m = 0; m < 9; ++m)
                    W.fem_bsr_val[bidx(static_cast<size_t>(dslot) * 9 + m, e, Bs)] =
                        (m == 0 || m == 4 || m == 8) ? 1.0 : 0.0;
            }
            continue;
        }
        const double3 fv = ld_vec3(W.y_all, gv, e, Bs);
        if(grad_only_to_cgz)
        {
            dst[bidx(abd_off + lv * 3 + 0, e, Bs)] = fv.x;
            dst[bidx(abd_off + lv * 3 + 1, e, Bs)] = fv.y;
            dst[bidx(abd_off + lv * 3 + 2, e, Bs)] = fv.z;
        }
        else
        {
            dst[bidx(abd_off + lv * 3 + 0, e, Bs)] += fv.x;
            dst[bidx(abd_off + lv * 3 + 1, e, Bs)] += fv.y;
            dst[bidx(abd_off + lv * 3 + 2, e, Bs)] += fv.z;
        }
    }
}

// Per-world initKappa reduction: cg_r holds g_E, cg_z holds unit-kappa g_c
__global__ void k_init_kappa_reduce(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          envs,
                                    int                 n_envs)
{
    __shared__ double s_gsum[8][32];
    __shared__ double s_gnrm[8][32];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int ai = blockIdx.x * 32 + tx;
    const int e  = (ai < n_envs) ? envs[ai] : -1;
    const int Bs = W.B_stride;

    double gsum = 0.0;
    double gnrm = 0.0;
    if(e >= 0)
    {
        for(int i = ty; i < T.total_dofs; i += 8)
        {
            const double gc = W.cg_z[bidx(i, e, Bs)];
            const double ge = W.cg_r[bidx(i, e, Bs)];
            gsum += gc * ge;
            gnrm += gc * gc;
        }
    }
    s_gsum[ty][tx] = gsum;
    s_gnrm[ty][tx] = gnrm;
    __syncthreads();

    if(ty == 0 && e >= 0)
    {
        double tot_sum = 0.0, tot_nrm = 0.0;
#pragma unroll
        for(int k = 0; k < 8; ++k)
        {
            tot_sum += s_gsum[k][tx];
            tot_nrm += s_gnrm[k][tx];
        }
        double kp = W.kappa[e];
        if(kp > T.max_kappa) kp = T.max_kappa;
        if(kp < 1.0e-16)     kp = T.suggest_kappa;
        if(W.dcd_count[e] > 0 || W.gp_count[e] > 0)
        {
            const double mk = (tot_nrm > 0.0) ? (-tot_sum / tot_nrm) : 0.0;
            if(mk > 0.0) kp = mk;
            if(kp < T.suggest_kappa) kp = T.suggest_kappa;
            if(kp > T.max_kappa)     kp = T.max_kappa;
        }
        W.kappa[e] = kp;
    }
}

// ============================================================================
// 4. 3-Level 48x48 Register Sweep48 MAS + 12x12 ABD Cholesky Preconditioner
//    & Fused Matrix-Free Hybrid Segmented PCG
// ============================================================================

// Register-level 48x48 Goodnight sweep inversion (NV PR #516) directly from interleaved BSR!
// LEVEL: 0 = L0 fine clusters, 1 = L1 coarse clusters, 2 = L2 global coarse clusters.
template <int LEVEL>
__global__ void __launch_bounds__(96, 6)
    k_batched_mas_sweep48_invert(DeviceSceneTemplate T,
                                 DeviceWorldState    W,
                                 const int*          envs,
                                 int                 n_envs)
{
    constexpr int MAT_DIM = 48;
    constexpr int SLOTS   = 13;

    const int n_clusters = (LEVEL == 0) ? T.num_l0_clusters
                         : ((LEVEL == 1) ? T.num_l1_clusters : T.num_l2_clusters);
    const int ai = blockIdx.x;
    const int c  = blockIdx.y;
    if(ai >= n_envs || c >= n_clusters) return;

    const int e    = envs[ai];
    const int Bs   = W.B_stride;
    const int t    = threadIdx.x;
    const int part = t % 4;
    const int p    = t / 4;
    const int q    = MAT_DIM - 1 - p;
    const int s0   = (part == 0) ? 0 : (12 * part + 1);
    const int len  = (part == 0) ? 13 : 12;
    const int n_p  = min(max(p - s0 + 1, 0), len);

    __shared__ double s_c[2][MAT_DIM];
    __shared__ double s_r[2][MAT_DIM];
    __shared__ double s_inv_d[2];

    double a[SLOTS];
#pragma unroll
    for(int s = 0; s < SLOTS; ++s)
    {
        const bool first = (s < n_p);
        const int  row   = first ? (s0 + s) : (MAT_DIM - s0 - s);
        const int  col   = first ? p : q;
        double     v     = 0.0;
        if(s < len)
        {
            const int br  = row / 3;
            const int bc  = col / 3;
            const int sr  = row % 3;
            const int sc  = col % 3;
            const int sym = mas_sym_idx16(br, bc);

            if constexpr(LEVEL == 0)
            {
                const int bsr_s = T.l0_sym_to_bsr_slot[c * 136 + sym];
                if(bsr_s >= 0)
                    v = W.fem_bsr_val[bidx(static_cast<size_t>(bsr_s) * 9 + sr * 3 + sc, e, Bs)];
                if(br == bc)
                {
                    const int lv = T.l0_slot_to_fem_vert[c * 16 + br];
                    if(lv >= 0 && T.boundary_type[T.fem_vert_offset + lv] == 0)
                        v += W.fem_contact_diag[bidx(static_cast<size_t>(lv) * 9 + sr * 3 + sc, e, Bs)];
                }
            }
            else if constexpr(LEVEL == 1)
            {
                const int r_beg = T.l1_agg_row_ptr[c * 136 + sym];
                const int r_end = T.l1_agg_row_ptr[c * 136 + sym + 1];
                for(int k = r_beg; k < r_end; ++k)
                {
                    const int bsr_s = T.l1_agg_bsr_slots[k];
                    v += W.fem_bsr_val[bidx(static_cast<size_t>(bsr_s) * 9 + sr * 3 + sc, e, Bs)];
                }
                if(br == bc)
                {
                    const int c0 = T.l1_diag_l0_cluster[c * 16 + br];
                    if(c0 >= 0)
                    {
                        for(int sub = 0; sub < 16; ++sub)
                        {
                            const int lv = T.l0_slot_to_fem_vert[c0 * 16 + sub];
                            if(lv >= 0 && T.boundary_type[T.fem_vert_offset + lv] == 0)
                                v += W.fem_contact_diag[bidx(static_cast<size_t>(lv) * 9 + sr * 3 + sc, e, Bs)];
                        }
                    }
                }
            }
            else
            {
                const int r_beg = T.l2_agg_row_ptr[c * 136 + sym];
                const int r_end = T.l2_agg_row_ptr[c * 136 + sym + 1];
                for(int k = r_beg; k < r_end; ++k)
                {
                    const int bsr_s = T.l2_agg_bsr_slots[k];
                    v += W.fem_bsr_val[bidx(static_cast<size_t>(bsr_s) * 9 + sr * 3 + sc, e, Bs)];
                }
                if(br == bc)
                {
                    const int c1 = T.l2_diag_l1_cluster[c * 16 + br];
                    if(c1 >= 0)
                    {
                        for(int s1 = 0; s1 < 16; ++s1)
                        {
                            const int c0 = T.l1_diag_l0_cluster[c1 * 16 + s1];
                            if(c0 >= 0)
                            {
                                for(int s0i = 0; s0i < 16; ++s0i)
                                {
                                    const int lv = T.l0_slot_to_fem_vert[c0 * 16 + s0i];
                                    if(lv >= 0 && T.boundary_type[T.fem_vert_offset + lv] == 0)
                                        v += W.fem_contact_diag[bidx(static_cast<size_t>(lv) * 9 + sr * 3 + sc, e, Bs)];
                                }
                            }
                        }
                    }
                }
            }

            if(row == col && fabs(v) < 1.0e-18)
                v = 1.0;
        }
        a[s] = v;
    }

#pragma unroll 1
    for(int k = 0; k < MAT_DIM; ++k)
    {
        const int  buf    = k & 1;
        const bool p_is_k = (p == k);
        const bool q_is_k = (q == k);
        double     a_kk   = 0.0;
        bool       own    = false;
#pragma unroll
        for(int s = 0; s < SLOTS; ++s)
        {
            if(s < len)
            {
                const bool first = (s < n_p);
                const int  row   = first ? (s0 + s) : (MAT_DIM - s0 - s);
                const bool col_k = first ? p_is_k : q_is_k;
                const int  dst   = col_k ? row : (first ? p : q);
                if(col_k || row == k)
                    s_c[buf][dst] = a[s];
                if(col_k && row == k)
                {
                    a_kk = a[s];
                    own  = true;
                }
            }
        }
        if(own)
            s_inv_d[buf] = (fabs(a_kk) > 1.0e-20) ? (1.0 / a_kk) : 1.0;
        __syncthreads();
        const double inv_d = s_inv_d[buf];
        if(t < MAT_DIM)
            s_r[buf][t] = (t == k ? -1.0 : s_c[buf][t]) * inv_d;
        __syncthreads();
        const double r_p = s_r[buf][p];
        const double r_q = s_r[buf][q];
#pragma unroll
        for(int s = 0; s < SLOTS; ++s)
        {
            if(s < len)
            {
                const bool   first = (s < n_p);
                const int    row   = first ? (s0 + s) : (MAT_DIM - s0 - s);
                const bool   col_k = first ? p_is_k : q_is_k;
                const double r_col = first ? r_p : r_q;
                const double val   = fma(-s_c[buf][row], r_col, col_k ? -0.0 : a[s]);
                a[s]               = (row == k) ? r_col : val;
            }
        }
    }

    float* out_inv = (LEVEL == 0) ? W.mas_l0_inv : ((LEVEL == 1) ? W.mas_l1_inv : W.mas_l2_inv);
#pragma unroll
    for(int s = 0; s < SLOTS; ++s)
    {
        if(s < len)
        {
            const bool  first = (s < n_p);
            const int   row   = first ? (s0 + s) : (MAT_DIM - s0 - s);
            const int   col   = first ? p : q;
            const int   sym   = mas_sym_idx16(row / 3, col / 3);
            const int   sr    = row % 3;
            const int   sc    = col % 3;
            const float val   = static_cast<float>(-a[s]);
            out_inv[bidx((static_cast<size_t>(c) * 136 + sym) * 9 + sr * 3 + sc, e, Bs)] = val;
            if(row / 3 == col / 3 && row < col)
                out_inv[bidx((static_cast<size_t>(c) * 136 + sym) * 9 + sc * 3 + sr, e, Bs)] = val;
        }
    }
}

// ABD 12x12 diagonal Cholesky preconditioner inversion
__global__ void k_batched_abd_precond_invert(DeviceSceneTemplate T,
                                             DeviceWorldState    W,
                                             const int*          envs,
                                             int                 n_envs)
{
    if(T.abd_body_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        if(T.abd_is_fixed[b])
        {
            for(int m = 0; m < 144; ++m)
                W.abd_precond_inv[bidx(static_cast<size_t>(b) * 144 + m, e, Bs)] = 0.0;
            continue;
        }
        double A[144], Ainv[144];
        const int dslot = T.abd_bsr_diag_slot[b];
        for(int m = 0; m < 144; ++m)
        {
            A[m] = W.abd_bsr_val[bidx(static_cast<size_t>(dslot) * 144 + m, e, Bs)]
                 + W.abd_contact_diag[bidx(static_cast<size_t>(b) * 144 + m, e, Bs)];
        }
        invert_spd_12x12(A, Ainv);
        for(int m = 0; m < 144; ++m)
            W.abd_precond_inv[bidx(static_cast<size_t>(b) * 144 + m, e, Bs)] = Ainv[m];
    }
}

// ============================================================================
// Zero-Spill Shared-Memory 3-Level MAS48 + ABD SBSGS + 16-Chunk Segmented PCG
// ============================================================================

// Helper: 16 threads (ty = 0..15) cooperate on one symmetric 48x48 cluster multiply for 32 worlds (tx = 0..31).
// Zero local arrays (STACK: 0), 6 KB bank-conflict-free shared memory!
__device__ __forceinline__ void apply_mas48_row_coop(const float* inv_buf,
                                                     int          c,
                                                     int          br,
                                                     int          e,
                                                     int          Bs,
                                                     const float  s_r[48][32],
                                                     int          tx,
                                                     float&       z0,
                                                     float&       z1,
                                                     float&       z2)
{
    z0 = 0.0f; z1 = 0.0f; z2 = 0.0f;
    for(int bc = 0; bc < 16; ++bc)
    {
        const float r0 = s_r[bc * 3 + 0][tx];
        const float r1 = s_r[bc * 3 + 1][tx];
        const float r2 = s_r[bc * 3 + 2][tx];
        if(bc >= br)
        {
            const int    sym  = mas_sym_idx16(br, bc);
            const size_t base = (static_cast<size_t>(c) * 136 + sym) * 9;
            const float  b00  = inv_buf[bidx(base + 0, e, Bs)];
            const float  b01  = inv_buf[bidx(base + 1, e, Bs)];
            const float  b02  = inv_buf[bidx(base + 2, e, Bs)];
            const float  b10  = inv_buf[bidx(base + 3, e, Bs)];
            const float  b11  = inv_buf[bidx(base + 4, e, Bs)];
            const float  b12  = inv_buf[bidx(base + 5, e, Bs)];
            const float  b20  = inv_buf[bidx(base + 6, e, Bs)];
            const float  b21  = inv_buf[bidx(base + 7, e, Bs)];
            const float  b22  = inv_buf[bidx(base + 8, e, Bs)];
            z0 += b00 * r0 + b01 * r1 + b02 * r2;
            z1 += b10 * r0 + b11 * r1 + b12 * r2;
            z2 += b20 * r0 + b21 * r1 + b22 * r2;
        }
        else
        {
            const int    sym  = mas_sym_idx16(bc, br);
            const size_t base = (static_cast<size_t>(c) * 136 + sym) * 9;
            const float  b00  = inv_buf[bidx(base + 0, e, Bs)];
            const float  b01  = inv_buf[bidx(base + 1, e, Bs)];
            const float  b02  = inv_buf[bidx(base + 2, e, Bs)];
            const float  b10  = inv_buf[bidx(base + 3, e, Bs)];
            const float  b11  = inv_buf[bidx(base + 4, e, Bs)];
            const float  b12  = inv_buf[bidx(base + 5, e, Bs)];
            const float  b20  = inv_buf[bidx(base + 6, e, Bs)];
            const float  b21  = inv_buf[bidx(base + 7, e, Bs)];
            const float  b22  = inv_buf[bidx(base + 8, e, Bs)];
            z0 += b00 * r0 + b10 * r1 + b20 * r2;
            z1 += b01 * r0 + b11 * r1 + b21 * r2;
            z2 += b02 * r0 + b12 * r1 + b22 * r2;
        }
    }
}

// Cooperative 12-warp dim3(32, 12) ABD Symmetric Block Gauss-Seidel preconditioner (STACK: 0!)
__global__ void k_pcg_apply_abd_sbsgs(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const int*          envs,
                                      int                 n_envs,
                                      bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_v[12][33];
    __shared__ double s_c[12][33];

    const int  tx     = threadIdx.x;
    const int  ty     = threadIdx.y;  // 0..11 (DOF row inside 12x12 ABD block)
    const int  ai     = blockIdx.x * 32 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]));
    const int  Bs     = W.B_stride;

    // Forward sweep: (D + L) u = r  (stores u in cg_z)
    for(int b = 0; b < T.abd_body_num; ++b)
    {
        const bool fixed_b = (T.abd_is_fixed[b] != 0);
        double     val     = 0.0;
        if(active)
        {
            val = is_init ? W.rhs_grad[bidx(b * 12 + ty, e, Bs)]
                          : W.cg_r[bidx(b * 12 + ty, e, Bs)];
            if(is_init)
            {
                W.cg_x[bidx(b * 12 + ty, e, Bs)] = 0.0;
                W.cg_r[bidx(b * 12 + ty, e, Bs)] = val;
            }
        }

        if(!fixed_b)
        {
            const int r_beg = T.abd_bsr_row_ptr[b];
            const int r_end = T.abd_bsr_row_ptr[b + 1];
            for(int s = r_beg; s < r_end; ++s)
            {
                const int col_b = T.abd_bsr_col_idx[s];
                if(col_b >= b) break;
                if(T.abd_is_fixed[col_b]) continue;

                s_c[ty][tx] = active ? W.cg_z[bidx(col_b * 12 + ty, e, Bs)] : 0.0;
                __syncthreads();

                if(active)
                {
                    double       sub  = 0.0;
                    const size_t base = static_cast<size_t>(s) * 144 + ty * 12;
#pragma unroll
                    for(int c = 0; c < 12; ++c)
                        sub += W.abd_bsr_val[bidx(base + c, e, Bs)] * s_c[c][tx];
                    val -= sub;
                }
                __syncthreads();
            }
        }

        s_v[ty][tx] = val;
        __syncthreads();

        if(active)
        {
            if(fixed_b)
            {
                W.cg_z[bidx(b * 12 + ty, e, Bs)] = 0.0;
            }
            else
            {
                double       acc   = 0.0;
                const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    acc += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_v[c][tx];
                W.cg_z[bidx(b * 12 + ty, e, Bs)] = acc;
            }
        }
        __syncthreads();
    }

    // Backward sweep: z_b = u_b - D_b^{-1} sum_{col_b > b} A_{b, col_b} z_{col_b}
    for(int b = T.abd_body_num - 1; b >= 0; --b)
    {
        if(T.abd_is_fixed[b]) continue;
        double    sum_u     = 0.0;
        bool      has_upper = false;
        const int r_beg     = T.abd_bsr_row_ptr[b];
        const int r_end     = T.abd_bsr_row_ptr[b + 1];
        for(int s = r_beg; s < r_end; ++s)
        {
            const int col_b = T.abd_bsr_col_idx[s];
            if(col_b <= b || T.abd_is_fixed[col_b]) continue;
            has_upper = true;

            s_c[ty][tx] = active ? W.cg_z[bidx(col_b * 12 + ty, e, Bs)] : 0.0;
            __syncthreads();

            if(active)
            {
                double       sub  = 0.0;
                const size_t base = static_cast<size_t>(s) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    sub += W.abd_bsr_val[bidx(base + c, e, Bs)] * s_c[c][tx];
                sum_u += sub;
            }
            __syncthreads();
        }
        if(has_upper)
        {
            s_v[ty][tx] = sum_u;
            __syncthreads();
            if(active)
            {
                double       corr  = 0.0;
                const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    corr += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_v[c][tx];
                W.cg_z[bidx(b * 12 + ty, e, Bs)] -= corr;
            }
            __syncthreads();
        }
    }
}

// 12x12 block-diagonal ABD preconditioner (when no inter-body ABD joints exist)
__global__ void k_pcg_apply_abd_diag(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     const int*          envs,
                                     int                 n_envs,
                                     bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(!is_init && W.cg_converged[e]) return;
    const int Bs = W.B_stride;

    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        double r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;
        auto load_init = [&](int d) -> double {
            const double val = is_init ? W.rhs_grad[bidx(b * 12 + d, e, Bs)]
                                       : W.cg_r[bidx(b * 12 + d, e, Bs)];
            if(is_init)
            {
                W.cg_x[bidx(b * 12 + d, e, Bs)] = 0.0;
                W.cg_r[bidx(b * 12 + d, e, Bs)] = val;
            }
            return val;
        };
        r0 = load_init(0); r1 = load_init(1); r2 = load_init(2); r3 = load_init(3);
        r4 = load_init(4); r5 = load_init(5); r6 = load_init(6); r7 = load_init(7);
        r8 = load_init(8); r9 = load_init(9); r10 = load_init(10); r11 = load_init(11);
        if(T.abd_is_fixed[b])
        {
#pragma unroll
            for(int d = 0; d < 12; ++d)
                W.cg_z[bidx(b * 12 + d, e, Bs)] = 0.0;
        }
        else
        {
            for(int r = 0; r < 12; ++r)
            {
                const size_t base = static_cast<size_t>(b) * 144 + r * 12;
                const double acc =
                      W.abd_precond_inv[bidx(base + 0, e, Bs)] * r0
                    + W.abd_precond_inv[bidx(base + 1, e, Bs)] * r1
                    + W.abd_precond_inv[bidx(base + 2, e, Bs)] * r2
                    + W.abd_precond_inv[bidx(base + 3, e, Bs)] * r3
                    + W.abd_precond_inv[bidx(base + 4, e, Bs)] * r4
                    + W.abd_precond_inv[bidx(base + 5, e, Bs)] * r5
                    + W.abd_precond_inv[bidx(base + 6, e, Bs)] * r6
                    + W.abd_precond_inv[bidx(base + 7, e, Bs)] * r7
                    + W.abd_precond_inv[bidx(base + 8, e, Bs)] * r8
                    + W.abd_precond_inv[bidx(base + 9, e, Bs)] * r9
                    + W.abd_precond_inv[bidx(base + 10, e, Bs)] * r10
                    + W.abd_precond_inv[bidx(base + 11, e, Bs)] * r11;
                W.cg_z[bidx(b * 12 + r, e, Bs)] = acc;
            }
        }
    }
}

// Cooperative dim3(32, 16) FEM L0 48x48 MAS apply + fused coarse L1 restriction (STACK: 0!)
__global__ void k_pcg_precond_l0_and_restrict(DeviceSceneTemplate T,
                                              DeviceWorldState    W,
                                              const int*          envs,
                                              int                 n_envs,
                                              bool                is_init)
{
    __shared__ float s_r[48][32];
    const int tx      = threadIdx.x;
    const int ty      = threadIdx.y;  // 0..15 (slot inside 16-vertex cluster)
    const int c0      = blockIdx.y;
    const int ai      = blockIdx.x * 32 + tx;
    const int e       = (ai < n_envs) ? envs[ai] : -1;
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    float rx = 0.0f, ry = 0.0f, rz = 0.0f;
    int   lv     = -1;
    bool  free_v = false;
    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]) && c0 < T.num_l0_clusters);

    if(active)
    {
        lv = T.l0_slot_to_fem_vert[c0 * 16 + ty];
        if(lv >= 0)
        {
            free_v = (T.boundary_type[T.fem_vert_offset + lv] == 0);
            const double v0 = is_init ? W.rhs_grad[bidx(abd_off + lv * 3 + 0, e, Bs)]
                                      : W.cg_r[bidx(abd_off + lv * 3 + 0, e, Bs)];
            const double v1 = is_init ? W.rhs_grad[bidx(abd_off + lv * 3 + 1, e, Bs)]
                                      : W.cg_r[bidx(abd_off + lv * 3 + 1, e, Bs)];
            const double v2 = is_init ? W.rhs_grad[bidx(abd_off + lv * 3 + 2, e, Bs)]
                                      : W.cg_r[bidx(abd_off + lv * 3 + 2, e, Bs)];
            if(is_init)
            {
                W.cg_x[bidx(abd_off + lv * 3 + 0, e, Bs)] = 0.0;
                W.cg_x[bidx(abd_off + lv * 3 + 1, e, Bs)] = 0.0;
                W.cg_x[bidx(abd_off + lv * 3 + 2, e, Bs)] = 0.0;
                W.cg_r[bidx(abd_off + lv * 3 + 0, e, Bs)] = v0;
                W.cg_r[bidx(abd_off + lv * 3 + 1, e, Bs)] = v1;
                W.cg_r[bidx(abd_off + lv * 3 + 2, e, Bs)] = v2;
            }
            if(free_v)
            {
                rx = static_cast<float>(v0);
                ry = static_cast<float>(v1);
                rz = static_cast<float>(v2);
            }
        }
    }
    s_r[ty * 3 + 0][tx] = rx;
    s_r[ty * 3 + 1][tx] = ry;
    s_r[ty * 3 + 2][tx] = rz;
    __syncthreads();

    if(active)
    {
        float z0, z1, z2;
        apply_mas48_row_coop(W.mas_l0_inv, c0, ty, e, Bs, s_r, tx, z0, z1, z2);
        if(lv >= 0)
        {
            W.cg_z[bidx(abd_off + lv * 3 + 0, e, Bs)] = free_v ? static_cast<double>(z0) : 0.0;
            W.cg_z[bidx(abd_off + lv * 3 + 1, e, Bs)] = free_v ? static_cast<double>(z1) : 0.0;
            W.cg_z[bidx(abd_off + lv * 3 + 2, e, Bs)] = free_v ? static_cast<double>(z2) : 0.0;
        }
        if(T.enable_multilevel_mas && T.num_l1_clusters > 0 && ty == 0)
        {
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
#pragma unroll
            for(int s = 0; s < 16; ++s)
            {
                sx += s_r[s * 3 + 0][tx];
                sy += s_r[s * 3 + 1][tx];
                sz += s_r[s * 3 + 2][tx];
            }
            W.mas_l1_r[bidx(c0 * 3 + 0, e, Bs)] = sx;
            W.mas_l1_r[bidx(c0 * 3 + 1, e, Bs)] = sy;
            W.mas_l1_r[bidx(c0 * 3 + 2, e, Bs)] = sz;
        }
    }
}

// Cooperative dim3(32, 16) coarse L1 MAS solve: mas_l1_z = M_L1^{-1} mas_l1_r (STACK: 0!)
__global__ void k_pcg_coarse_l1_solve(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const int*          envs,
                                      int                 n_envs,
                                      bool                is_init)
{
    __shared__ float s_r1[48][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;  // 0..15
    const int c1 = blockIdx.y;
    const int ai = blockIdx.x * 32 + tx;
    const int e  = (ai < n_envs) ? envs[ai] : -1;
    const int Bs = W.B_stride;
    const int c0 = c1 * 16 + ty;

    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]) && c1 < T.num_l1_clusters);
    float rx = 0.0f, ry = 0.0f, rz = 0.0f;
    if(active && c0 < T.num_l0_clusters)
    {
        rx = W.mas_l1_r[bidx(c0 * 3 + 0, e, Bs)];
        ry = W.mas_l1_r[bidx(c0 * 3 + 1, e, Bs)];
        rz = W.mas_l1_r[bidx(c0 * 3 + 2, e, Bs)];
    }
    s_r1[ty * 3 + 0][tx] = rx;
    s_r1[ty * 3 + 1][tx] = ry;
    s_r1[ty * 3 + 2][tx] = rz;
    __syncthreads();

    if(active && c0 < T.num_l0_clusters)
    {
        float z0, z1, z2;
        apply_mas48_row_coop(W.mas_l1_inv, c1, ty, e, Bs, s_r1, tx, z0, z1, z2);
        W.mas_l1_z[bidx(c0 * 3 + 0, e, Bs)] = z0;
        W.mas_l1_z[bidx(c0 * 3 + 1, e, Bs)] = z1;
        W.mas_l1_z[bidx(c0 * 3 + 2, e, Bs)] = z2;
    }
}

// Cooperative dim3(32, 16) coarse L2 MAS solve & fold onto mas_l1_z (STACK: 0!)
__global__ void k_pcg_coarse_l2_solve(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const int*          envs,
                                      int                 n_envs,
                                      bool                is_init)
{
    __shared__ float s_r2[48][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;  // 0..15
    const int c2 = blockIdx.y;
    const int ai = blockIdx.x * 32 + tx;
    const int e  = (ai < n_envs) ? envs[ai] : -1;
    const int Bs = W.B_stride;
    const int c1 = c2 * 16 + ty;

    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]) && c2 < T.num_l2_clusters);
    float rx = 0.0f, ry = 0.0f, rz = 0.0f;
    if(active && c1 < T.num_l1_clusters)
    {
        for(int s1 = 0; s1 < 16; ++s1)
        {
            const int c0 = c1 * 16 + s1;
            if(c0 < T.num_l0_clusters)
            {
                rx += W.mas_l1_r[bidx(c0 * 3 + 0, e, Bs)];
                ry += W.mas_l1_r[bidx(c0 * 3 + 1, e, Bs)];
                rz += W.mas_l1_r[bidx(c0 * 3 + 2, e, Bs)];
            }
        }
    }
    s_r2[ty * 3 + 0][tx] = rx;
    s_r2[ty * 3 + 1][tx] = ry;
    s_r2[ty * 3 + 2][tx] = rz;
    __syncthreads();

    if(active && c1 < T.num_l1_clusters)
    {
        float z0, z1, z2;
        apply_mas48_row_coop(W.mas_l2_inv, c2, ty, e, Bs, s_r2, tx, z0, z1, z2);
        for(int s1 = 0; s1 < 16; ++s1)
        {
            const int c0 = c1 * 16 + s1;
            if(c0 < T.num_l0_clusters)
            {
                W.mas_l1_z[bidx(c0 * 3 + 0, e, Bs)] += z0;
                W.mas_l1_z[bidx(c0 * 3 + 1, e, Bs)] += z1;
                W.mas_l1_z[bidx(c0 * 3 + 2, e, Bs)] += z2;
            }
        }
    }
}

// Parallel prolongation of coarse L1+L2 MAS correction onto all free FEM vertices
__global__ void k_pcg_prolong_coarse_mas(DeviceSceneTemplate T,
                                         DeviceWorldState    W,
                                         const int*          envs,
                                         int                 n_envs,
                                         bool                is_init)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(!is_init && W.cg_converged[e]) return;
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        if(T.boundary_type[T.fem_vert_offset + lv] != 0) continue;
        const int slot = T.fem_vert_to_l0_slot[lv];
        if(slot < 0) continue;
        const int c0 = slot >> 4;
        W.cg_z[bidx(abd_off + lv * 3 + 0, e, Bs)] += static_cast<double>(W.mas_l1_z[bidx(c0 * 3 + 0, e, Bs)]);
        W.cg_z[bidx(abd_off + lv * 3 + 1, e, Bs)] += static_cast<double>(W.mas_l1_z[bidx(c0 * 3 + 1, e, Bs)]);
        W.cg_z[bidx(abd_off + lv * 3 + 2, e, Bs)] += static_cast<double>(W.mas_l1_z[bidx(c0 * 3 + 2, e, Bs)]);
    }
}

// 16-chunk deterministic SM-saturating dot product: Part 1 (chunk = blockIdx.y in 0..15)
__global__ void k_pcg_dot_chunks(DeviceSceneTemplate T,
                                 DeviceWorldState    W,
                                 const double*       vec_a,
                                 const double*       vec_b,
                                 const int*          envs,
                                 int                 n_envs,
                                 bool                ignore_converged)
{
    __shared__ double s_sum[8][32];
    const int tx    = threadIdx.x;
    const int ty    = threadIdx.y;
    const int chunk = blockIdx.y;  // 0..15
    const int ai    = blockIdx.x * 32 + tx;
    const int e     = (ai < n_envs) ? envs[ai] : -1;
    const int Bs    = W.B_stride;

    double part = 0.0;
    if(e >= 0 && (ignore_converged || !W.cg_converged[e]))
    {
        const int lane = chunk * 8 + ty;
        for(int i = lane; i < T.total_dofs; i += 128)
            part += vec_a[bidx(i, e, Bs)] * vec_b[bidx(i, e, Bs)];
    }
    s_sum[ty][tx] = part;
    __syncthreads();

    if(ty == 0 && e >= 0)
    {
        double csum = 0.0;
#pragma unroll
        for(int k = 0; k < 8; ++k)
            csum += s_sum[k][tx];
        W.cg_red_part[bidx(chunk, e, Bs)] = csum;
    }
}

// Part 2a of r.z: race-free 1-thread-per-world scalar finalize of 16 deterministic chunks
__global__ void k_pcg_rz_finalize(DeviceSceneTemplate T,
                                  DeviceWorldState    W,
                                  const int*          envs,
                                  int                 n_envs,
                                  bool                is_init,
                                  int*                d_any_active_pcg)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    double rz = 0.0;
#pragma unroll
    for(int c = 0; c < 16; ++c)
        rz = __dadd_rn(rz, W.cg_red_part[bidx(c, e, Bs)]);

    if(is_init)
    {
        const int conv    = (!isfinite(rz) || fabs(rz) <= 1.0e-30) ? 1 : 0;
        W.cg_rz0[e]       = rz;
        W.cg_rz[e]        = rz;
        W.cg_rz_new[e]    = 0.0;
        W.cg_converged[e] = conv;
        if(!conv && d_any_active_pcg) *d_any_active_pcg = 1;
    }
    else if(!W.cg_converged[e])
    {
        const double rz_old = W.cg_rz[e];
        const double rz0    = W.cg_rz0[e];
        if(!isfinite(rz) || fabs(rz) <= T.pcg_tol * fabs(rz0) || fabs(rz_old) <= 1.0e-30)
        {
            W.cg_converged[e] = 1;
            W.cg_rz_new[e]    = 0.0;
        }
        else
        {
            W.cg_rz_new[e] = rz / rz_old;
            W.cg_rz[e]     = rz;
            if(d_any_active_pcg) *d_any_active_pcg = 1;
        }
    }
}

// Part 2b of r.z: race-free parallel cg_p update across all SMs
__global__ void k_pcg_update_p(DeviceSceneTemplate T,
                               DeviceWorldState    W,
                               const int*          envs,
                               int                 n_envs,
                               bool                is_init)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(W.cg_converged[e]) return;
    const int Bs = W.B_stride;

    if(is_init)
    {
        for(int i = blockIdx.y * 8 + threadIdx.y; i < T.total_dofs; i += gridDim.y * 8)
            W.cg_p[bidx(i, e, Bs)] = W.cg_z[bidx(i, e, Bs)];
    }
    else
    {
        const double beta = W.cg_rz_new[e];
        for(int i = blockIdx.y * 8 + threadIdx.y; i < T.total_dofs; i += gridDim.y * 8)
            W.cg_p[bidx(i, e, Bs)] = W.cg_z[bidx(i, e, Bs)] + beta * W.cg_p[bidx(i, e, Bs)];
    }
}

// Matrix-free Hybrid SpMV Part A: Fixed-topology BSR (FEM + ABD + Ground contact diag) + Chain-rule surface lift
__global__ void k_pcg_bsr_spmv_and_lift(DeviceSceneTemplate T,
                                        DeviceWorldState    W,
                                        const int*          envs,
                                        int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(W.cg_converged[e]) return;
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    // 1. Per-DOF-row ABD 12x12 BSR SpMV (12x fewer global loads per thread, STACK: 0!)
    for(int ab_dof = blockIdx.y * blockDim.y + threadIdx.y;
        ab_dof < abd_off;
        ab_dof += gridDim.y * blockDim.y)
    {
        const int b = ab_dof / 12;
        const int r = ab_dof % 12;
        if(T.abd_is_fixed[b])
        {
            W.cg_Ap[bidx(ab_dof, e, Bs)] = 0.0;
            continue;
        }
        double    acc   = 0.0;
        const int r_beg = T.abd_bsr_row_ptr[b];
        const int r_end = T.abd_bsr_row_ptr[b + 1];
        for(int s = r_beg; s < r_end; ++s)
        {
            const int    col_b = T.abd_bsr_col_idx[s];
            const size_t base  = static_cast<size_t>(s) * 144 + r * 12;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                acc += W.abd_bsr_val[bidx(base + c, e, Bs)] * W.cg_p[bidx(col_b * 12 + c, e, Bs)];
        }
        W.cg_Ap[bidx(ab_dof, e, Bs)] = acc;
    }

    // 2. FEM 3x3 BSR SpMV
    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        if(T.boundary_type[T.fem_vert_offset + lv] != 0)
        {
            W.cg_Ap[bidx(abd_off + lv * 3 + 0, e, Bs)] = 0.0;
            W.cg_Ap[bidx(abd_off + lv * 3 + 1, e, Bs)] = 0.0;
            W.cg_Ap[bidx(abd_off + lv * 3 + 2, e, Bs)] = 0.0;
            continue;
        }
        double ax = 0.0, ay = 0.0, az = 0.0;
        const int r_beg = T.fem_bsr_row_ptr[lv];
        const int r_end = T.fem_bsr_row_ptr[lv + 1];
        for(int s = r_beg; s < r_end; ++s)
        {
            const int    col  = T.fem_bsr_col_idx[s];
            const double px   = W.cg_p[bidx(abd_off + col * 3 + 0, e, Bs)];
            const double py   = W.cg_p[bidx(abd_off + col * 3 + 1, e, Bs)];
            const double pz   = W.cg_p[bidx(abd_off + col * 3 + 2, e, Bs)];
            const size_t base = static_cast<size_t>(s) * 9;
            ax += W.fem_bsr_val[bidx(base + 0, e, Bs)] * px
                + W.fem_bsr_val[bidx(base + 1, e, Bs)] * py
                + W.fem_bsr_val[bidx(base + 2, e, Bs)] * pz;
            ay += W.fem_bsr_val[bidx(base + 3, e, Bs)] * px
                + W.fem_bsr_val[bidx(base + 4, e, Bs)] * py
                + W.fem_bsr_val[bidx(base + 5, e, Bs)] * pz;
            az += W.fem_bsr_val[bidx(base + 6, e, Bs)] * px
                + W.fem_bsr_val[bidx(base + 7, e, Bs)] * py
                + W.fem_bsr_val[bidx(base + 8, e, Bs)] * pz;
        }
        W.cg_Ap[bidx(abd_off + lv * 3 + 0, e, Bs)] = ax;
        W.cg_Ap[bidx(abd_off + lv * 3 + 1, e, Bs)] = ay;
        W.cg_Ap[bidx(abd_off + lv * 3 + 2, e, Bs)] = az;
    }
}

// On-the-fly chain-rule lift (P_chain * cg_p)[vid] ONLY for contacted vertices (eliminates 4,000-vertex URDF lift!)
__device__ __forceinline__ double3 eval_chain_lifted_p(const DeviceSceneTemplate& T,
                                                       const DeviceWorldState&    W,
                                                       uint32_t                   vid,
                                                       int                        e,
                                                       int                        Bs)
{
    if(static_cast<int>(vid) < T.abd_vert_num)
    {
        const int b = T.point_id_to_body_id[vid];
        if(b < 0 || T.abd_is_fixed[b])
            return make_double3(0.0, 0.0, 0.0);
        const double3  xb = T.abd_point_xbar[vid];
        const Vector12 pq = ld_q12(W.cg_p, b, e, Bs);
        const Vector3  pv = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * pq;
        return make_double3(pv.x(), pv.y(), pv.z());
    }
    if(T.boundary_type[vid] != 0)
        return make_double3(0.0, 0.0, 0.0);
    const int abd_off = 12 * T.abd_body_num;
    const int lv      = static_cast<int>(vid) - T.fem_vert_offset;
    return make_double3(W.cg_p[bidx(abd_off + lv * 3 + 0, e, Bs)],
                        W.cg_p[bidx(abd_off + lv * 3 + 1, e, Bs)],
                        W.cg_p[bidx(abd_off + lv * 3 + 2, e, Bs)]);
}

// Matrix-free Hybrid SpMV Part B1: Parallel low-rank dot products dot_k = u_k^T (P_chain p) (STACK: 0!)
__global__ void k_pcg_lowrank_dots(DeviceSceneTemplate T,
                                   DeviceWorldState    W,
                                   const int*          envs,
                                   int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(W.cg_converged[e]) return;
    const int n_lr = W.lr_count[e];
    if(n_lr <= 0) return;
    const int Bs = W.B_stride;

    for(int k = blockIdx.y * blockDim.y + threadIdx.y;
        k < n_lr;
        k += gridDim.y * blockDim.y)
    {
        const uint4  vids = W.lr_vids[bidx(k, e, Bs)];
        const int    nv   = static_cast<int>(W.lr_nverts[bidx(k, e, Bs)]);
        const size_t base = static_cast<size_t>(k) * 12;
        double       dot  = 0.0;
        if(nv >= 1)
        {
            const double3 p0 = eval_chain_lifted_p(T, W, vids.x, e, Bs);
            dot += W.lr_u[bidx(base + 0, e, Bs)] * p0.x
                 + W.lr_u[bidx(base + 1, e, Bs)] * p0.y
                 + W.lr_u[bidx(base + 2, e, Bs)] * p0.z;
        }
        if(nv >= 2)
        {
            const double3 p1 = eval_chain_lifted_p(T, W, vids.y, e, Bs);
            dot += W.lr_u[bidx(base + 3, e, Bs)] * p1.x
                 + W.lr_u[bidx(base + 4, e, Bs)] * p1.y
                 + W.lr_u[bidx(base + 5, e, Bs)] * p1.z;
        }
        if(nv >= 3)
        {
            const double3 p2 = eval_chain_lifted_p(T, W, vids.z, e, Bs);
            dot += W.lr_u[bidx(base + 6, e, Bs)] * p2.x
                 + W.lr_u[bidx(base + 7, e, Bs)] * p2.y
                 + W.lr_u[bidx(base + 8, e, Bs)] * p2.z;
        }
        if(nv >= 4)
        {
            const double3 p3 = eval_chain_lifted_p(T, W, vids.w, e, Bs);
            dot += W.lr_u[bidx(base + 9, e, Bs)] * p3.x
                 + W.lr_u[bidx(base + 10, e, Bs)] * p3.y
                 + W.lr_u[bidx(base + 11, e, Bs)] * p3.z;
        }
        W.lr_dot[bidx(k, e, Bs)] = dot;
    }
}

// Matrix-free Hybrid SpMV Part B2: Per-ABD-DOF + per-FEM-vert pre-folded Block-CSR gather (STACK: 0!)
__global__ void k_pcg_lowrank_gather_pullback(DeviceSceneTemplate T,
                                              DeviceWorldState    W,
                                              const int*          envs,
                                              int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(W.cg_converged[e] || W.lr_count[e] <= 0) return;

    const int Bs       = W.B_stride;
    const int abd_off  = 12 * T.abd_body_num;
    const int total_it = abd_off + T.fem_vert_num;

    for(int it = blockIdx.y * blockDim.y + threadIdx.y;
        it < total_it;
        it += gridDim.y * blockDim.y)
    {
        if(it < abd_off)
        {
            const int b   = it / 12;
            const int d   = it % 12;
            const int beg = W.lr_blk_ptr[bidx(b, e, Bs)];
            const int end = W.lr_blk_ptr[bidx(b + 1, e, Bs)];
            if(beg >= end) continue;

            double acc = 0.0;
            for(int p = beg; p < end; ++p)
            {
                const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
                const uint32_t k      = packed >> 2;
                const double   dot    = W.lr_dot[bidx(k, e, Bs)];
                if(dot == 0.0) continue;
                const double* wbuf = ((packed & 3u) == 0u) ? W.lr_abd_w0 : W.lr_abd_w1;
                acc += dot * wbuf[bidx(static_cast<size_t>(k) * 12 + d, e, Bs)];
            }
            W.cg_Ap[bidx(it, e, Bs)] += acc;
        }
        else
        {
            const int lv  = it - abd_off;
            const int blk = T.abd_body_num + lv;
            const int beg = W.lr_blk_ptr[bidx(blk, e, Bs)];
            const int end = W.lr_blk_ptr[bidx(blk + 1, e, Bs)];
            if(beg >= end) continue;

            double yx = 0.0, yy = 0.0, yz = 0.0;
            for(int p = beg; p < end; ++p)
            {
                const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
                const uint32_t k      = packed >> 2;
                const uint32_t a      = packed & 3u;
                const double   dot    = W.lr_dot[bidx(k, e, Bs)];
                if(dot == 0.0) continue;
                const size_t ubase = static_cast<size_t>(k) * 12 + a * 3;
                yx += dot * W.lr_u[bidx(ubase + 0, e, Bs)];
                yy += dot * W.lr_u[bidx(ubase + 1, e, Bs)];
                yz += dot * W.lr_u[bidx(ubase + 2, e, Bs)];
            }
            W.cg_Ap[bidx(abd_off + lv * 3 + 0, e, Bs)] += yx;
            W.cg_Ap[bidx(abd_off + lv * 3 + 1, e, Bs)] += yy;
            W.cg_Ap[bidx(abd_off + lv * 3 + 2, e, Bs)] += yz;
        }
    }
}

// Part 2a of p.Ap: race-free 1-thread-per-world scalar finalize of 16 deterministic chunks
__global__ void k_pcg_pAp_finalize(DeviceWorldState W,
                                   const int*       envs,
                                   int              n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(W.cg_converged[e])
    {
        W.cg_pAp[e] = 0.0;
        return;
    }
    const int Bs = W.B_stride;
    double    pAp = 0.0;
#pragma unroll
    for(int c = 0; c < 16; ++c)
        pAp = __dadd_rn(pAp, W.cg_red_part[bidx(c, e, Bs)]);

    if(!isfinite(pAp) || pAp <= 1.0e-30)
    {
        W.cg_converged[e] = 1;
        W.cg_pAp[e]       = 0.0;
    }
    else
    {
        W.cg_pAp[e] = W.cg_rz[e] / pAp;
    }
}

// Part 2b of p.Ap: race-free parallel cg_x, cg_r update across all SMs
__global__ void k_pcg_update_xr(DeviceSceneTemplate T,
                                DeviceWorldState    W,
                                const int*          envs,
                                int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(W.cg_converged[e]) return;
    const int    Bs = W.B_stride;
    const double a  = W.cg_pAp[e];

    for(int i = blockIdx.y * 8 + threadIdx.y; i < T.total_dofs; i += gridDim.y * 8)
    {
        W.cg_x[bidx(i, e, Bs)] += a * W.cg_p[bidx(i, e, Bs)];
        W.cg_r[bidx(i, e, Bs)] -= a * W.cg_Ap[bidx(i, e, Bs)];
    }
}

// ============================================================================
// 5. Quarantine Guard, Swept CCD, Total Energy, Line Search, & Step Commit
// ============================================================================

__global__ void k_zero_y_all(DeviceSceneTemplate T,
                             DeviceWorldState    W,
                             const int*          envs,
                             int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;
    const size_t n_y = static_cast<size_t>(T.num_verts) * 3;
    for(size_t i = blockIdx.y * blockDim.y + threadIdx.y;
        i < n_y;
        i += gridDim.y * blockDim.y)
    {
        W.y_all[bidx(i, e, Bs)] = 0.0;
    }
}

// Per-world NaN/Inf state quarantine scan (isolates poisoned worlds before BVH/PCG)
__global__ void k_quarantine_nonfinite_worlds(DeviceSceneTemplate T,
                                              DeviceWorldState    W,
                                              const int*          envs,
                                              int                 n_envs)
{
    __shared__ int s_bad[8][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int ai = blockIdx.x * 32 + tx;
    const int e  = (ai < n_envs) ? envs[ai] : -1;
    const int Bs = W.B_stride;

    int bad = 0;
    if(e >= 0 && !W.quarantined[e])
    {
        for(int i = ty; i < T.fem_vert_num * 3; i += 8)
        {
            if(!isfinite(W.fem_x[bidx(i, e, Bs)]) || !isfinite(W.fem_v[bidx(i, e, Bs)]))
                bad = 1;
        }
        for(int i = ty; i < T.abd_body_num * 12; i += 8)
        {
            if(!isfinite(W.abd_q[bidx(i, e, Bs)]) || !isfinite(W.abd_q_v[bidx(i, e, Bs)]))
                bad = 1;
        }
    }
    s_bad[ty][tx] = bad;
    __syncthreads();

    if(ty == 0 && e >= 0)
    {
        int any_bad = 0;
#pragma unroll
        for(int k = 0; k < 8; ++k)
            any_bad |= s_bad[k][tx];
        if(any_bad)
        {
            W.quarantined[e]    = 1;
            W.status[e]         = 3;
            W.need_step_init[e] = 0;
            W.step_done_now[e]  = 0;
        }
    }
}

// Reconstruct dx_all from cg_x, quarantine non-finite directions, and check Newton max_move convergence
__global__ void k_scan_dir_and_max_move(DeviceSceneTemplate T,
                                        DeviceWorldState    W,
                                        const int*          envs,
                                        int                 n_envs)
{
    __shared__ double s_max[8][32];
    __shared__ int    s_bad[8][32];

    const int tx      = threadIdx.x;
    const int ty      = threadIdx.y;
    const int ai      = blockIdx.x * 32 + tx;
    const int e       = (ai < n_envs) ? envs[ai] : -1;
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    int    bad   = 0;
    double lmax2 = 0.0;

    if(e >= 0)
    {
        for(int i = ty; i < T.total_dofs; i += 8)
        {
            if(!isfinite(W.cg_x[bidx(i, e, Bs)]))
                bad = 1;
        }

        for(int v = ty; v < T.num_verts; v += 8)
        {
            double3 dv = make_double3(0.0, 0.0, 0.0);
            if(v < T.abd_vert_num)
            {
                const int b = T.point_id_to_body_id[v];
                if(!T.abd_is_fixed[b])
                {
                    const double3  xb = T.abd_point_xbar[v];
                    const Vector12 dq = ld_q12(W.cg_x, b, e, Bs);
                    const Vector3  pw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * dq;
                    dv                = make_double3(pw.x(), pw.y(), pw.z());
                }
            }
            else
            {
                const int lv = v - T.fem_vert_offset;
                if(T.boundary_type[v] == 0)
                {
                    dv = make_double3(W.cg_x[bidx(abd_off + lv * 3 + 0, e, Bs)],
                                      W.cg_x[bidx(abd_off + lv * 3 + 1, e, Bs)],
                                      W.cg_x[bidx(abd_off + lv * 3 + 2, e, Bs)]);
                }
            }
            if(!isfinite(dv.x) || !isfinite(dv.y) || !isfinite(dv.z))
            {
                bad = 1;
                dv  = make_double3(0.0, 0.0, 0.0);
            }
            st_vec3(W.dx_all, v, e, Bs, dv);
            const double d2 = dv.x * dv.x + dv.y * dv.y + dv.z * dv.z;
            if(d2 > lmax2) lmax2 = d2;
        }
    }

    s_max[ty][tx] = lmax2;
    s_bad[ty][tx] = bad;
    __syncthreads();

    if(ty == 0 && e >= 0)
    {
        int    any_bad = 0;
        double gmax2   = 0.0;
#pragma unroll
        for(int k = 0; k < 8; ++k)
        {
            any_bad |= s_bad[k][tx];
            if(s_max[k][tx] > gmax2) gmax2 = s_max[k][tx];
        }
        if(any_bad)
        {
            W.dir_nonfinite[e] = 1;
            W.quarantined[e]   = 1;
            W.status[e]        = 3;
            W.step_done_now[e] = 0;
        }
        else
        {
            const double mm = sqrt(gmax2);
            W.max_move[e]   = mm;
            if(W.newton_iter[e] >= 1 && mm <= T.newton_disp_tol)
                W.step_done_now[e] = 1;
            else
                W.step_done_now[e] = 0;
        }
    }
}

// Save line-search baseline (fem_x_temp, abd_q_temp) and initialize alpha = 1.0
__global__ void k_snapshot_ls_temp(DeviceSceneTemplate T,
                                   DeviceWorldState    W,
                                   const int*          envs,
                                   int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        st_vec3(W.fem_x_temp, lv, e, Bs, ld_vec3(W.fem_x, lv, e, Bs));
    }
    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        st_q12(W.abd_q_temp, b, e, Bs, ld_q12(W.abd_q, b, e, Bs));
    }
    if(blockIdx.y == 0 && threadIdx.y == 0)
    {
        W.ls_accept[e] = 0;
        W.alpha[e]     = 1.0;
    }
}

// Stackless swept VF CCD broad-phase query
__global__ void k_ccd_vf(DeviceSceneTemplate T,
                         DeviceWorldState    W,
                         const int*          envs,
                         int                 n_envs)
{
    if(T.skip_all_collision || T.f_bvh_leaf_num <= 0 || T.num_surf_verts <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int   e    = envs[ai];
    const int   Bs   = W.B_stride;
    const float gapf = 1.0e-5f;

    for(int sv_i = blockIdx.y * blockDim.y + threadIdx.y;
        sv_i < T.num_surf_verts;
        sv_i += gridDim.y * blockDim.y)
    {
        const uint32_t vid  = T.surf_verts[sv_i];
        const int      qbid = T.point_id_to_body_id[vid];
        if(T.collision_skip_matrix && qbid >= 0 && qbid < T.collision_body_num
           && T.collision_skip_matrix[qbid * T.collision_body_num + qbid] != 0)
            continue;

        const bool    q_fixed = (T.boundary_type[vid] >= 2);
        const double3 p0      = ld_vec3(W.x_all, vid, e, Bs);
        const double3 d0      = ld_vec3(W.dx_all, vid, e, Bs);
        AABBf         qbox    = AABBf::empty();
        qbox.include_pt(p0);
        qbox.include_pt(make_double3(p0.x - d0.x, p0.y - d0.y, p0.z - d0.z));

        uint32_t cur = 0;
        while(cur != 0xFFFFFFFFu)
        {
            const NodeMeta meta = T.f_bvh_meta[cur];
            if(q_fixed && (meta.flags & 1u))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(meta.uniform_body >= 0
               && !should_check_bodies(qbid, meta.uniform_body, T.body_id_to_is_fem,
                                       T.collision_skip_matrix, T.collision_body_num))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(!overlap_aabbf(qbox, W.f_bvs[bidx(cur, e, Bs)], gapf))
            {
                cur = meta.escape_idx;
                continue;
            }

            const uint32_t fid = T.f_bvh_nodes[cur].element_idx;
            if(fid != 0xFFFFFFFFu)
            {
                const uint3 f    = T.surf_faces[fid];
                const int   fbid = T.point_id_to_body_id[f.x];
                if(vid != f.x && vid != f.y && vid != f.z
                   && should_check_bodies(qbid, fbid, T.body_id_to_is_fem,
                                          T.collision_skip_matrix, T.collision_body_num)
                   && !(q_fixed && T.boundary_type[f.x] >= 2
                        && T.boundary_type[f.y] >= 2 && T.boundary_type[f.z] >= 2))
                {
                    emit_ccd_pair(W, e, make_int4(-static_cast<int>(vid) - 1, f.x, f.y, f.z));
                }
                cur = meta.escape_idx;
            }
            else
            {
                cur = T.f_bvh_nodes[cur].left_idx;
            }
        }
    }
}

// Stackless swept EE CCD broad-phase query
__global__ void k_ccd_ee(DeviceSceneTemplate T,
                         DeviceWorldState    W,
                         const int*          envs,
                         int                 n_envs)
{
    if(T.skip_all_collision || T.e_bvh_leaf_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int   e    = envs[ai];
    const int   Bs   = W.B_stride;
    const float gapf = 1.0e-5f;

    for(int leaf_t = blockIdx.y * blockDim.y + threadIdx.y;
        leaf_t < T.e_bvh_leaf_num;
        leaf_t += gridDim.y * blockDim.y)
    {
        const int      leaf_idx = leaf_t + T.e_bvh_leaf_num - 1;
        const uint32_t self_eid = T.e_bvh_nodes[leaf_idx].element_idx;
        if(self_eid == 0xFFFFFFFFu) continue;

        const uint2 qe   = T.surf_edges[self_eid];
        const int   qbid = T.point_id_to_body_id[qe.x];
        if(T.collision_skip_matrix && qbid >= 0 && qbid < T.collision_body_num
           && T.collision_skip_matrix[qbid * T.collision_body_num + qbid] != 0)
            continue;

        const bool  q_fixed = (T.boundary_type[qe.x] >= 2 && T.boundary_type[qe.y] >= 2);
        const AABBf qbox    = W.e_bvs[bidx(leaf_idx, e, Bs)];

        uint32_t cur = 0;
        while(cur != 0xFFFFFFFFu)
        {
            const NodeMeta meta = T.e_bvh_meta[cur];
            if(meta.max_eid <= self_eid || (q_fixed && (meta.flags & 1u)))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(meta.uniform_body >= 0
               && !should_check_bodies(qbid, meta.uniform_body, T.body_id_to_is_fem,
                                       T.collision_skip_matrix, T.collision_body_num))
            {
                cur = meta.escape_idx;
                continue;
            }
            if(!overlap_aabbf(qbox, W.e_bvs[bidx(cur, e, Bs)], gapf))
            {
                cur = meta.escape_idx;
                continue;
            }

            const uint32_t obj_eid = T.e_bvh_nodes[cur].element_idx;
            if(obj_eid != 0xFFFFFFFFu)
            {
                if(obj_eid > self_eid)
                {
                    const uint2 oe   = T.surf_edges[obj_eid];
                    const int   obid = T.point_id_to_body_id[oe.x];
                    if(qe.x != oe.x && qe.x != oe.y && qe.y != oe.x && qe.y != oe.y
                       && should_check_bodies(qbid, obid, T.body_id_to_is_fem,
                                              T.collision_skip_matrix, T.collision_body_num)
                       && !(q_fixed && T.boundary_type[oe.x] >= 2 && T.boundary_type[oe.y] >= 2))
                    {
                        emit_ccd_pair(W, e, make_int4(qe.x, qe.y, oe.x, oe.y));
                    }
                }
                cur = meta.escape_idx;
            }
            else
            {
                cur = T.e_bvh_nodes[cur].left_idx;
            }
        }
    }
}

// 16-chunk SM-saturating narrow-phase ACCD + Ground CCD minimum feasible step size: Part 1
__global__ void k_ccd_narrow_and_ground_chunks(DeviceSceneTemplate T,
                                               DeviceWorldState    W,
                                               const int*          envs,
                                               int                 n_envs)
{
    __shared__ double s_min[8][32];
    __shared__ int    s_bad[8][32];

    const int tx    = threadIdx.x;
    const int ty    = threadIdx.y;
    const int chunk = blockIdx.y;  // 0..15
    const int lane  = chunk * 8 + ty;
    const int ai    = blockIdx.x * 32 + tx;
    const int e     = (ai < n_envs) ? envs[ai] : -1;
    const int Bs    = W.B_stride;

    double amin = 1.0;
    int    bad  = 0;

    if(e >= 0 && (W.overflow_mask[e] & 2) == 0)
    {
        // 1. Ground CCD upper bound
        if(T.has_ground)
        {
            const double3 nrm = T.ground_normal;
            for(int sv_i = lane; sv_i < T.num_surf_verts; sv_i += 128)
            {
                const uint32_t vid = T.surf_verts[sv_i];
                const int      bid = T.point_id_to_body_id[vid];
                if(T.ground_skip_body && bid >= 0 && bid < T.collision_body_num
                   && T.ground_skip_body[bid] != 0)
                    continue;

                const double3 p    = ld_vec3(W.x_all, vid, e, Bs);
                const double3 d    = ld_vec3(W.dx_all, vid, e, Bs);
                const double  dist = __GEIGEN__::__v_vec_dot(nrm, p) - T.ground_offset;
                const double  coef = __GEIGEN__::__v_vec_dot(nrm, d);
                if(!isfinite(dist) || !isfinite(coef) || dist <= 0.0)
                {
                    bad = 1;
                    break;
                }
                if(coef > 0.0)
                {
                    const double a_g = 0.8 * dist / coef;
                    if(a_g < amin) amin = a_g;
                }
            }
        }

        // 2. Surface-surface ACCD narrow-phase (eta = 0.2, thickness = 0.0, forward step = -dx_all)
        if(!bad && !T.skip_all_collision)
        {
            const int n_ccd = W.ccd_count[e];
            auto      neg3  = [](const double3& v) -> double3 {
                return make_double3(-v.x, -v.y, -v.z);
            };
            for(int ci = lane; ci < n_ccd; ci += 128)
            {
                const int4 M   = W.ccd_pairs[bidx(ci, e, Bs)];
                double     toc = 1.0;
                if(M.x < 0)
                {
                    const uint32_t v0 = static_cast<uint32_t>(-M.x - 1);
                    const double3  p0 = ld_vec3(W.x_all, v0, e, Bs);
                    const double3  p1 = ld_vec3(W.x_all, M.y, e, Bs);
                    const double3  p2 = ld_vec3(W.x_all, M.z, e, Bs);
                    const double3  p3 = ld_vec3(W.x_all, M.w, e, Bs);
                    const double3  d0 = neg3(ld_vec3(W.dx_all, v0, e, Bs));
                    const double3  d1 = neg3(ld_vec3(W.dx_all, M.y, e, Bs));
                    const double3  d2 = neg3(ld_vec3(W.dx_all, M.z, e, Bs));
                    const double3  d3 = neg3(ld_vec3(W.dx_all, M.w, e, Bs));
                    toc               = point_triangle_ccd(p0, p1, p2, p3, d0, d1, d2, d3, 0.2, 0.0);
                }
                else
                {
                    const double3 p0 = ld_vec3(W.x_all, M.x, e, Bs);
                    const double3 p1 = ld_vec3(W.x_all, M.y, e, Bs);
                    const double3 p2 = ld_vec3(W.x_all, M.z, e, Bs);
                    const double3 p3 = ld_vec3(W.x_all, M.w, e, Bs);
                    const double3 d0 = neg3(ld_vec3(W.dx_all, M.x, e, Bs));
                    const double3 d1 = neg3(ld_vec3(W.dx_all, M.y, e, Bs));
                    const double3 d2 = neg3(ld_vec3(W.dx_all, M.z, e, Bs));
                    const double3 d3 = neg3(ld_vec3(W.dx_all, M.w, e, Bs));
                    toc              = edge_edge_ccd(p0, p1, p2, p3, d0, d1, d2, d3, 0.2, 0.0);
                }
                if(!isfinite(toc))
                {
                    bad = 1;
                    break;
                }
                if(toc < amin) amin = toc;
            }
        }
    }

    s_min[ty][tx] = amin;
    s_bad[ty][tx] = bad;
    __syncthreads();

    if(ty == 0 && e >= 0 && (W.overflow_mask[e] & 2) == 0)
    {
        int    any_bad = 0;
        double gmin    = 1.0;
#pragma unroll
        for(int k = 0; k < 8; ++k)
        {
            any_bad |= s_bad[k][tx];
            if(s_min[k][tx] < gmin) gmin = s_min[k][tx];
        }
        W.cg_red_part[bidx(chunk, e, Bs)] = (any_bad || gmin <= 0.0) ? -1.0 : gmin;
    }
}

// Part 2 of narrow-phase CCD: combine 16 chunk minima into alpha[e]
__global__ void k_ccd_finalize_alpha(DeviceWorldState W,
                                     const int*       envs,
                                     int              n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if((W.overflow_mask[e] & 2) != 0) return;

    const int Bs      = W.B_stride;
    int       any_bad = 0;
    double    gmin    = 1.0;
#pragma unroll
    for(int c = 0; c < 16; ++c)
    {
        const double v = W.cg_red_part[bidx(c, e, Bs)];
        if(!isfinite(v) || v <= 0.0)
            any_bad = 1;
        else if(v < gmin)
            gmin = v;
    }
    if(any_bad || gmin <= 0.0)
    {
        W.quarantined[e] = 1;
        W.status[e]      = 3;
        W.alpha[e]       = 0.0;
    }
    else
    {
        W.alpha[e] = gmin;
    }
}

// Apply trial step x = x_temp - alpha * cg_x and reconstruct x_all for trial DCD + E1
__global__ void k_apply_trial_step(DeviceSceneTemplate T,
                                   DeviceWorldState    W,
                                   const int*          envs,
                                   int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int    e       = envs[ai];
    const int    Bs      = W.B_stride;
    const int    abd_off = 12 * T.abd_body_num;
    const double a       = W.alpha[e];

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        const int     gv = T.fem_vert_offset + lv;
        const double3 xt = ld_vec3(W.fem_x_temp, lv, e, Bs);
        double3       xn = xt;
        if(T.boundary_type[gv] == 0)
        {
            xn.x -= a * W.cg_x[bidx(abd_off + lv * 3 + 0, e, Bs)];
            xn.y -= a * W.cg_x[bidx(abd_off + lv * 3 + 1, e, Bs)];
            xn.z -= a * W.cg_x[bidx(abd_off + lv * 3 + 2, e, Bs)];
        }
        st_vec3(W.fem_x, lv, e, Bs, xn);
        st_vec3(W.x_all, gv, e, Bs, xn);
    }

    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        const Vector12 qt = ld_q12(W.abd_q_temp, b, e, Bs);
        Vector12       qn = qt;
        if(!T.abd_is_fixed[b])
        {
            const Vector12 dq = ld_q12(W.cg_x, b, e, Bs);
            qn                = qt - a * dq;
        }
        st_q12(W.abd_q, b, e, Bs, qn);

        const int v_beg = T.abd_body_v_off[b];
        const int v_end = T.abd_body_v_off[b + 1];
        for(int v = v_beg; v < v_end; ++v)
        {
            const double3 xb = T.abd_point_xbar[v];
            const Vector3 pw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * qn;
            st_vec3(W.x_all, v, e, Bs, make_double3(pw.x(), pw.y(), pw.z()));
        }
    }
}

// Revert unaccepted worlds back to (fem_x_temp, abd_q_temp) when line search exhausts cap
__global__ void k_revert_to_ls_temp(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          envs,
                                    int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        const int     gv = T.fem_vert_offset + lv;
        const double3 xt = ld_vec3(W.fem_x_temp, lv, e, Bs);
        st_vec3(W.fem_x, lv, e, Bs, xt);
        st_vec3(W.x_all, gv, e, Bs, xt);
    }
    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        const Vector12 qt = ld_q12(W.abd_q_temp, b, e, Bs);
        st_q12(W.abd_q, b, e, Bs, qt);
        const int v_beg = T.abd_body_v_off[b];
        const int v_end = T.abd_body_v_off[b + 1];
        for(int v = v_beg; v < v_end; ++v)
        {
            const double3 xb = T.abd_point_xbar[v];
            const Vector3 pw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * qt;
            st_vec3(W.x_all, v, e, Bs, make_double3(pw.x(), pw.y(), pw.z()));
        }
    }
    if(blockIdx.y == 0 && threadIdx.y == 0)
    {
        W.e0_valid[e]      = 0;
        W.step_done_now[e] = 1;
        W.status[e]        = 2;
    }
}

// Deterministic dim3(32, 8) per-world total Incremental Potential evaluation (E0 or E1)
__global__ void k_eval_total_energy(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          envs,
                                    int                 n_envs,
                                    bool                is_trial)
{
    __shared__ double s_e[8][32];
    __shared__ double s_d2[8][32];
    __shared__ int    s_inf[8][32];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int ai = blockIdx.x * 32 + tx;
    const int e  = (ai < n_envs) ? envs[ai] : -1;
    const int Bs = W.B_stride;

    double esum = 0.0;
    double md2  = 1.0e30;
    int    infs = 0;

    if(e >= 0 && (is_trial || !W.e0_valid[e]) && (W.overflow_mask[e] & 1) == 0)
    {
        const double dt2 = T.dt * T.dt;
        const double Kp  = W.kappa[e];

        // 1. Ground feasibility check across all non-skipped surface vertices during trial step
        if(is_trial && T.has_ground)
        {
            const double3 nrm = T.ground_normal;
            for(int sv_i = ty; sv_i < T.num_surf_verts; sv_i += 8)
            {
                const uint32_t vid = T.surf_verts[sv_i];
                const int      bid = T.point_id_to_body_id[vid];
                if(T.ground_skip_body && bid >= 0 && bid < T.collision_body_num
                   && T.ground_skip_body[bid] != 0)
                    continue;
                const double3 p    = ld_vec3(W.x_all, vid, e, Bs);
                const double  dist = __GEIGEN__::__v_vec_dot(nrm, p) - T.ground_offset;
                if(!isfinite(dist) || dist <= 0.0)
                {
                    infs = 1;
                    break;
                }
            }
        }

        // 2. FEM kinetic energy
        for(int lv = ty; lv < T.fem_vert_num; lv += 8)
        {
            const int gv = T.fem_vert_offset + lv;
            if(T.boundary_type[gv] != 0) continue;
            const double  m  = T.masses[gv];
            const double3 x  = ld_vec3(W.fem_x, lv, e, Bs);
            const double3 xt = ld_vec3(W.fem_x_tilde, lv, e, Bs);
            const double3 dx = __GEIGEN__::__minus(x, xt);
            esum += 0.5 * m * __GEIGEN__::__squaredNorm(dx);
        }

        // 3. ABD kinetic + orthogonality shape energy
        for(int b = ty; b < T.abd_body_num; b += 8)
        {
            if(T.abd_is_fixed[b]) continue;
            const Vector12            q    = ld_q12(W.abd_q, b, e, Bs);
            const Vector12            qt   = ld_q12(W.abd_q_tilde, b, e, Bs);
            const Vector12            dq   = q - qt;
            const ABDJacobiDyadicMass M    = T.abd_mass[b];
            const double              kvt2 = T.abd_kappa * T.abd_volume[b] * dt2;
            esum += 0.5 * dq.dot(M * dq) + kvt2 * shape_energy(q);
        }

        // 4. ABD joint constraints & drives
        for(int jid = ty; jid < T.num_joints; jid += 8)
        {
            const JointConstraintGPUData jnt = T.joints[jid];
            const Vector12               qp  = ld_q12(W.abd_q, jnt.parent_body_id, e, Bs);
            const Vector12               qc  = ld_q12(W.abd_q, jnt.child_body_id, e, Bs);
            esum += joint_constraint_energy(jnt, qp, qc, T.joint_strength_ratio);
        }
        for(int rid = ty; rid < T.num_rev_drives; rid += 8)
        {
            const RevoluteDrivingGPUData drv = get_rev_drive_env(T, W, rid, e);
            const Vector12               qp  = ld_q12(W.abd_q, drv.parent_body_id, e, Bs);
            const Vector12               qc  = ld_q12(W.abd_q, drv.child_body_id, e, Bs);
            esum += revolute_driving_energy(drv, qp, qc) + revolute_limit_energy(drv, qp, qc);
        }
        for(int pjid = ty; pjid < T.num_pris_joints; pjid += 8)
        {
            const PrismaticJointGPUData pj = get_pris_joint_env(T, W, pjid, e);
            const Vector12              qp = ld_q12(W.abd_q, pj.parent_body_id, e, Bs);
            const Vector12              qc = ld_q12(W.abd_q, pj.child_body_id, e, Bs);
            const double                K  = T.prismatic_strength_ratio
                              * (T.abd_scalar_mass[pj.parent_body_id]
                                 + T.abd_scalar_mass[pj.child_body_id]);
            esum += prismatic_constraint_energy(pj, qp, qc, K);
        }
        for(int pdid = ty; pdid < T.num_pris_drives; pdid += 8)
        {
            const PrismaticDrivingGPUData drv = get_pris_drive_env(T, W, pdid, e);
            const Vector12                qp  = ld_q12(W.abd_q, drv.parent_body_id, e, Bs);
            const Vector12                qc  = ld_q12(W.abd_q, drv.child_body_id, e, Bs);
            esum += prismatic_driving_energy(drv, qp, qc) + prismatic_limit_energy(drv, qp, qc);
        }

        // 5. Volumetric SNK1 FEM tets (scaled by dt^2)
        double e_elas = 0.0;
        for(int tid = ty; tid < T.num_fem_tets; tid += 8)
        {
            const uint4   tet = T.fem_tets[tid];
            const double3 p0  = ld_vec3(W.x_all, tet.x, e, Bs);
            const double3 p1  = ld_vec3(W.x_all, tet.y, e, Bs);
            const double3 p2  = ld_vec3(W.x_all, tet.z, e, Bs);
            const double3 p3  = ld_vec3(W.x_all, tet.w, e, Bs);

            __GEIGEN__::Matrix3x3d Ds;
            Ds.m[0][0] = p1.x - p0.x; Ds.m[0][1] = p2.x - p0.x; Ds.m[0][2] = p3.x - p0.x;
            Ds.m[1][0] = p1.y - p0.y; Ds.m[1][1] = p2.y - p0.y; Ds.m[1][2] = p3.y - p0.y;
            Ds.m[2][0] = p1.z - p0.z; Ds.m[2][1] = p2.z - p0.z; Ds.m[2][2] = p3.z - p0.z;

            __GEIGEN__::Matrix3x3d F;
            __GEIGEN__::__M_Mat_multiply(Ds, T.fem_dm_inv[tid], F);
            const double I2      = __GEIGEN__::__squaredNorm(F);
            const double I3      = __GEIGEN__::__Determiant(F);
            const double lr      = T.fem_len_rate[tid];
            const double vr      = T.fem_vol_rate[tid];
            const double Jminus1 = I3 - 1.0 - lr / vr;
            e_elas += 0.5 * (lr * (I2 - 3.0) + vr * Jminus1 * Jminus1) * T.fem_vol[tid];
        }

        // 6. Cloth Baraff-Witkin shell triangles & quadratic bending hinges (scaled by dt^2)
        for(int tid = ty; tid < T.num_tris; tid += 8)
        {
            const uint3   tri     = T.tris[tid];
            const double3 vloc[3] = {ld_vec3(W.x_all, tri.x, e, Bs),
                                     ld_vec3(W.x_all, tri.y, e, Bs),
                                     ld_vec3(W.x_all, tri.z, e, Bs)};
            e_elas += __cal_BaraffWitkinStretch_energy(vloc,
                                                       make_uint3(0, 1, 2),
                                                       T.tri_dm_inv[tid],
                                                       T.tri_area[tid],
                                                       T.cloth_stretch_stiff,
                                                       T.cloth_shear_stiff,
                                                       T.strain_rate);
        }
        if(T.quad_bending_Q && T.bend_stiff > 0.0)
        {
            for(int hid = ty; hid < T.num_hinges; hid += 8)
            {
                const uint2 adj = T.tri_edge_adj[hid];
                if(adj.y == static_cast<uint32_t>(-1)) continue;
                const uint2   ed   = T.tri_edges[hid];
                const double3 x[4] = {ld_vec3(W.x_all, ed.x, e, Bs),
                                      ld_vec3(W.x_all, ed.y, e, Bs),
                                      ld_vec3(W.x_all, adj.x, e, Bs),
                                      ld_vec3(W.x_all, adj.y, e, Bs)};
                const double  len  = __GEIGEN__::__norm(
                    __GEIGEN__::__minus(T.rest_vertices[ed.x], T.rest_vertices[ed.y]));
                const Eigen::Matrix4d Q = T.quad_bending_Q[hid];
                double                qsum = 0.0;
                for(int i = 0; i < 4; ++i)
                    for(int j = 0; j < 4; ++j)
                        qsum += Q(i, j) * (x[i].x * x[j].x + x[i].y * x[j].y + x[i].z * x[j].z);
                e_elas += 0.5 * T.bend_stiff * len * qsum;
            }
        }
        esum += dt2 * e_elas;

        // 7. Surface-surface RANK=2 IPC barrier energy
        const int n_dcd = W.dcd_count[e];
        for(int idx = ty; idx < n_dcd; idx += 8)
        {
            const int4 M    = W.dcd_pairs[bidx(idx, e, Bs)];
            double     dis2 = T.dHat;
            if(M.x >= 0 && M.w >= 0)
            {
                _d_EE(ld_vec3(W.x_all, M.x, e, Bs),
                      ld_vec3(W.x_all, M.y, e, Bs),
                      ld_vec3(W.x_all, M.z, e, Bs),
                      ld_vec3(W.x_all, M.w, e, Bs),
                      dis2);
            }
            else if(M.x < 0)
            {
                const uint32_t v0I = static_cast<uint32_t>(-M.x - 1);
                const double3  p0  = ld_vec3(W.x_all, v0I, e, Bs);
                const double3  p1  = ld_vec3(W.x_all, M.y, e, Bs);
                if(M.z < 0 && M.y >= 0)
                    _d_PP(p0, p1, dis2);
                else if(M.w < 0 && M.y >= 0)
                    _d_PE(p0, p1, ld_vec3(W.x_all, M.z, e, Bs), dis2);
                else if(M.w >= 0)
                    _d_PT(p0, p1, ld_vec3(W.x_all, M.z, e, Bs), ld_vec3(W.x_all, M.w, e, Bs), dis2);
            }
            if(!isfinite(dis2) || dis2 <= 0.0)
            {
                infs = 1;
                break;
            }
            if(dis2 < md2) md2 = dis2;
            if(dis2 < T.dHat)
                esum += barrier_energy_rank2(dis2, Kp, T.dHat);
        }

        // 8. Ground RANK=1 IPC barrier energy
        const int     ng  = W.gp_count[e];
        const double3 nrm = T.ground_normal;
        for(int i = ty; i < ng; i += 8)
        {
            const uint32_t vid  = W.gp_verts[bidx(i, e, Bs)];
            const double3  p    = ld_vec3(W.x_all, vid, e, Bs);
            const double   dist = __GEIGEN__::__v_vec_dot(nrm, p) - T.ground_offset;
            if(!isfinite(dist) || dist <= 0.0)
            {
                infs = 1;
                break;
            }
            const double dist2 = dist * dist;
            if(dist2 < md2) md2 = dist2;
            if(dist2 < T.dHat)
                esum += -Kp * (dist2 - T.dHat) * (dist2 - T.dHat) * log(dist2 / T.dHat);
        }

        // 9. Lagged surface-surface friction energy
        const double eps2 = T.fDhat * dt2;
        const double eps  = sqrt(eps2);
        if(T.friction_rate > 0.0)
        {
            const int n_fric = W.fric_count[e];
            auto      vdiff  = [&](uint32_t v) -> double3 {
                return __GEIGEN__::__minus(ld_vec3(W.x_all, v, e, Bs),
                                           ld_vec3(W.x_prev_all, v, e, Bs));
            };
            for(int idx = ty; idx < n_fric; idx += 8)
            {
                const int4                   M     = W.fric_pairs[bidx(idx, e, Bs)];
                const double                 lastH = W.fric_lastH[bidx(idx, e, Bs)];
                if(lastH <= 0.0) continue;
                const double2                dc = W.fric_distCoord[bidx(idx, e, Bs)];
                const __GEIGEN__::Matrix3x2d tb = W.fric_tanBasis[bidx(idx, e, Bs)];
                double3                      relDX3D = make_double3(0.0, 0.0, 0.0);
                if(M.x >= 0)
                {
                    const double3 d0 = vdiff(M.x), d1 = vdiff(M.y), d2 = vdiff(M.z), d3 = vdiff(M.w);
                    const double  w0 = 1.0 - dc.x, w1 = dc.x, w2 = dc.y - 1.0, w3 = -dc.y;
                    relDX3D = make_double3(w0*d0.x + w1*d1.x + w2*d2.x + w3*d3.x,
                                           w0*d0.y + w1*d1.y + w2*d2.y + w3*d3.y,
                                           w0*d0.z + w1*d1.z + w2*d2.z + w3*d3.z);
                }
                else
                {
                    const uint32_t v0I = static_cast<uint32_t>(-M.x - 1);
                    if(M.z < 0 && M.y >= 0)
                        relDX3D = __GEIGEN__::__minus(vdiff(v0I), vdiff(M.y));
                    else if(M.w < 0 && M.y >= 0)
                    {
                        const double3 d0 = vdiff(v0I), d1 = vdiff(M.y), d2 = vdiff(M.z);
                        const double  w1 = dc.x - 1.0, w2 = -dc.x;
                        relDX3D = make_double3(d0.x + w1*d1.x + w2*d2.x,
                                               d0.y + w1*d1.y + w2*d2.y,
                                               d0.z + w1*d1.z + w2*d2.z);
                    }
                    else if(M.w >= 0)
                    {
                        const double3 d0 = vdiff(v0I), d1 = vdiff(M.y), d2 = vdiff(M.z), d3 = vdiff(M.w);
                        const double  w1 = -1.0 + dc.x + dc.y, w2 = -dc.x, w3 = -dc.y;
                        relDX3D = make_double3(d0.x + w1*d1.x + w2*d2.x + w3*d3.x,
                                               d0.y + w1*d1.y + w2*d2.y + w3*d3.y,
                                               d0.z + w1*d1.z + w2*d2.z + w3*d3.z);
                    }
                }
                const double rx = tb.m[0][0]*relDX3D.x + tb.m[1][0]*relDX3D.y + tb.m[2][0]*relDX3D.z;
                const double ry = tb.m[0][1]*relDX3D.x + tb.m[1][1]*relDX3D.y + tb.m[2][1]*relDX3D.z;
                const double r2 = rx * rx + ry * ry;
                double       f0 = 0.0;
                if(r2 > eps2)
                    f0 = sqrt(r2);
                else
                    bfric::f0_SF(r2, eps, f0);
                esum += T.friction_rate * lastH * f0;
            }
        }

        // 10. Lagged ground friction energy
        if(T.gd_friction_rate > 0.0)
        {
            const int ngf = W.fric_gd_count[e];
            for(int i = ty; i < ngf; i += 8)
            {
                const uint32_t vid   = W.fric_gd_verts[bidx(i, e, Bs)];
                const double   lastH = W.fric_gd_lastH[bidx(i, e, Bs)];
                if(lastH <= 0.0) continue;
                const double3 vd = __GEIGEN__::__minus(ld_vec3(W.x_all, vid, e, Bs),
                                                       ld_vec3(W.x_prev_all, vid, e, Bs));
                const double3 vp = __GEIGEN__::__minus(
                    vd, __GEIGEN__::__s_vec_multiply(nrm, __GEIGEN__::__v_vec_dot(vd, nrm)));
                const double vp2 = __GEIGEN__::__squaredNorm(vp);
                const double egf = (vp2 > eps2) ? (lastH * (sqrt(vp2) - 0.5 * eps))
                                                : (lastH * 0.5 * vp2 / eps);
                esum += T.gd_friction_rate * egf;
            }
        }

        if(!isfinite(esum))
            infs = 1;
    }

    s_e[ty][tx]   = esum;
    s_d2[ty][tx]  = md2;
    s_inf[ty][tx] = infs;
    __syncthreads();

    if(ty == 0 && e >= 0 && (is_trial || !W.e0_valid[e]) && (W.overflow_mask[e] & 1) == 0)
    {
        double tot_e  = 0.0;
        double min_d2 = 1.0e30;
        int    any_in = 0;
#pragma unroll
        for(int k = 0; k < 8; ++k)
        {
            tot_e = __dadd_rn(tot_e, s_e[k][tx]);
            if(s_d2[k][tx] < min_d2) min_d2 = s_d2[k][tx];
            any_in |= s_inf[k][tx];
        }
        if(is_trial)
        {
            W.E1[e]        = (any_in || !isfinite(tot_e)) ? INFINITY : tot_e;
            W.min_dist2[e] = min_d2;
        }
        else
        {
            W.E0[e]       = (any_in || !isfinite(tot_e)) ? INFINITY : tot_e;
            W.e0_valid[e] = 1;
        }
    }
}

// Line-search acceptance test & backtracking step halving
__global__ void k_ls_check_and_halve(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     const int*          envs,
                                     int                 n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if((W.overflow_mask[e] & 1) != 0) return;

    const double e0  = W.E0[e];
    const double e1  = W.E1[e];
    const double tol = T.energy_abs_tol + T.energy_rel_tol * fabs(e0);

    if(isfinite(e1) && e1 <= e0 + tol)
    {
        W.ls_accept[e] = 1;
        W.E0[e]        = e1;
        W.e0_valid[e]  = 1;

        if(W.min_dist2[e] < T.dTol && W.kappa[e] < T.max_kappa)
        {
            W.kappa[e]    = fmin(2.0 * W.kappa[e], T.max_kappa);
            W.e0_valid[e] = 0;
        }

        const int next_it = W.newton_iter[e] + 1;
        W.newton_iter[e]        = next_it;
        W.total_newton_iters[e] += 1;
        if(next_it >= T.newton_iter_cap)
            W.step_done_now[e] = 1;
    }
    else
    {
        W.alpha[e] *= 0.5;
    }
}

// Commit finished timestep (update velocities, advance x_prev / q_prev, increment step_k)
__global__ void k_commit_finished_steps(DeviceSceneTemplate T,
                                        DeviceWorldState    W,
                                        const int*          done_envs,
                                        int                 n_done,
                                        int                 window_steps)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_done) return;
    const int    e      = done_envs[ai];
    const int    Bs     = W.B_stride;
    const double inv_dt = 1.0 / T.dt;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        const int     gv = T.fem_vert_offset + lv;
        const double3 x  = ld_vec3(W.fem_x, lv, e, Bs);
        const double3 xp = ld_vec3(W.fem_x_prev, lv, e, Bs);
        if(T.boundary_type[gv] == 0)
        {
            st_vec3(W.fem_v, lv, e, Bs,
                    make_double3((x.x - xp.x) * inv_dt,
                                 (x.y - xp.y) * inv_dt,
                                 (x.z - xp.z) * inv_dt));
        }
        else
        {
            st_vec3(W.fem_v, lv, e, Bs, make_double3(0.0, 0.0, 0.0));
        }
        st_vec3(W.fem_x_prev, lv, e, Bs, x);
    }

    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        const Vector12 q  = ld_q12(W.abd_q, b, e, Bs);
        const Vector12 qp = ld_q12(W.abd_q_prev, b, e, Bs);
        if(!T.abd_is_fixed[b])
            st_q12(W.abd_q_v, b, e, Bs, (q - qp) * inv_dt);
        else
            st_q12(W.abd_q_v, b, e, Bs, Vector12::Zero());
        st_q12(W.abd_q_prev, b, e, Bs, q);
    }

    if(blockIdx.y == 0 && threadIdx.y == 0)
    {
        if(W.newton_iter[e] >= T.newton_iter_cap && W.max_move[e] > T.newton_disp_tol
           && W.status[e] == 0)
        {
            W.status[e] = 2;  // Newton iteration cap reached
        }
        const int next_k    = W.step_k[e] + 1;
        W.step_k[e]         = next_k;
        W.step_done_now[e]  = 0;
        W.e0_valid[e]       = 0;
        if(next_k < window_steps)
        {
            W.need_step_init[e] = 1;
        }
        else
        {
            W.need_step_init[e] = 0;
            if(W.status[e] == 0)
                W.status[e] = 1;  // Cleanly converged all K steps
        }
    }
}

// Exact C2 penetration audit: computes minimum signed ground / unsigned surface distance (meters) per world
__global__ void k_audit_min_distance(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     const int*          envs,
                                     int                 n_envs,
                                     double*             out_min_dist)
{
    __shared__ double s_min[8][32];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int ai = blockIdx.x * 32 + tx;
    const int e  = (ai < n_envs) ? envs[ai] : -1;
    const int Bs = W.B_stride;

    double dmin = 1.0e30;
    if(e >= 0)
    {
        if(T.has_ground)
        {
            const double3 nrm = T.ground_normal;
            for(int sv_i = ty; sv_i < T.num_surf_verts; sv_i += 8)
            {
                const uint32_t vid = T.surf_verts[sv_i];
                const int      bid = T.point_id_to_body_id[vid];
                if(T.ground_skip_body && bid >= 0 && bid < T.collision_body_num
                   && T.ground_skip_body[bid] != 0)
                    continue;
                const double3 p    = ld_vec3(W.x_all, vid, e, Bs);
                const double  dist = __GEIGEN__::__v_vec_dot(nrm, p) - T.ground_offset;
                if(dist < dmin) dmin = dist;
            }
        }

        if(!T.skip_all_collision && T.f_bvh_leaf_num > 0)
        {
            const float gapf = fmaxf(__double2float_ru(4.0 * T.dHat_sqrt), 0.05f);
            for(int sv_i = ty; sv_i < T.num_surf_verts; sv_i += 8)
            {
                const uint32_t vid  = T.surf_verts[sv_i];
                const int      qbid = T.point_id_to_body_id[vid];
                if(T.collision_skip_matrix && qbid >= 0 && qbid < T.collision_body_num
                   && T.collision_skip_matrix[qbid * T.collision_body_num + qbid] != 0)
                    continue;
                const bool    q_fixed = (T.boundary_type[vid] >= 2);
                const double3 v0      = ld_vec3(W.x_all, vid, e, Bs);
                AABBf         qbox    = AABBf::empty();
                qbox.include_pt(v0);

                uint32_t cur = 0;
                while(cur != 0xFFFFFFFFu)
                {
                    const NodeMeta meta = T.f_bvh_meta[cur];
                    if((q_fixed && (meta.flags & 1u))
                       || (meta.uniform_body >= 0
                           && !should_check_bodies(qbid, meta.uniform_body, T.body_id_to_is_fem,
                                                   T.collision_skip_matrix, T.collision_body_num))
                       || !overlap_aabbf(qbox, W.f_bvs[bidx(cur, e, Bs)], gapf))
                    {
                        cur = meta.escape_idx;
                        continue;
                    }
                    const uint32_t fid = T.f_bvh_nodes[cur].element_idx;
                    if(fid != 0xFFFFFFFFu)
                    {
                        const uint3 f    = T.surf_faces[fid];
                        const int   fbid = T.point_id_to_body_id[f.x];
                        if(vid != f.x && vid != f.y && vid != f.z
                           && should_check_bodies(qbid, fbid, T.body_id_to_is_fem,
                                                  T.collision_skip_matrix, T.collision_body_num)
                           && !(q_fixed && T.boundary_type[f.x] >= 2
                                && T.boundary_type[f.y] >= 2 && T.boundary_type[f.z] >= 2))
                        {
                            const double3 v1 = ld_vec3(W.x_all, f.x, e, Bs);
                            const double3 v2 = ld_vec3(W.x_all, f.y, e, Bs);
                            const double3 v3 = ld_vec3(W.x_all, f.z, e, Bs);
                            const int     dt = _dType_PT(v0, v1, v2, v3);
                            double        d2 = 1.0e30;
                            switch(dt)
                            {
                                case 0: _d_PP(v0, v1, d2); break;
                                case 1: _d_PP(v0, v2, d2); break;
                                case 2: _d_PP(v0, v3, d2); break;
                                case 3: _d_PE(v0, v1, v2, d2); break;
                                case 4: _d_PE(v0, v2, v3, d2); break;
                                case 5: _d_PE(v0, v3, v1, d2); break;
                                case 6: _d_PT(v0, v1, v2, v3, d2); break;
                                default: break;
                            }
                            const double dm = (d2 > 0.0) ? sqrt(d2) : 0.0;
                            if(dm < dmin) dmin = dm;
                        }
                        cur = meta.escape_idx;
                    }
                    else
                    {
                        cur = T.f_bvh_nodes[cur].left_idx;
                    }
                }
            }
        }

        if(!T.skip_all_collision && T.e_bvh_leaf_num > 0)
        {
            const float gapf = fmaxf(__double2float_ru(4.0 * T.dHat_sqrt), 0.05f);
            for(int leaf_t = ty; leaf_t < T.e_bvh_leaf_num; leaf_t += 8)
            {
                const int      leaf_idx = leaf_t + T.e_bvh_leaf_num - 1;
                const uint32_t self_eid = T.e_bvh_nodes[leaf_idx].element_idx;
                if(self_eid == 0xFFFFFFFFu) continue;
                const uint2 qe   = T.surf_edges[self_eid];
                const int   qbid = T.point_id_to_body_id[qe.x];
                if(T.collision_skip_matrix && qbid >= 0 && qbid < T.collision_body_num
                   && T.collision_skip_matrix[qbid * T.collision_body_num + qbid] != 0)
                    continue;
                const bool    q_fixed = (T.boundary_type[qe.x] >= 2 && T.boundary_type[qe.y] >= 2);
                const AABBf   qbox    = W.e_bvs[bidx(leaf_idx, e, Bs)];
                const double3 v0      = ld_vec3(W.x_all, qe.x, e, Bs);
                const double3 v1      = ld_vec3(W.x_all, qe.y, e, Bs);

                uint32_t cur = 0;
                while(cur != 0xFFFFFFFFu)
                {
                    const NodeMeta meta = T.e_bvh_meta[cur];
                    if(meta.max_eid <= self_eid || (q_fixed && (meta.flags & 1u))
                       || (meta.uniform_body >= 0
                           && !should_check_bodies(qbid, meta.uniform_body, T.body_id_to_is_fem,
                                                   T.collision_skip_matrix, T.collision_body_num))
                       || !overlap_aabbf(qbox, W.e_bvs[bidx(cur, e, Bs)], gapf))
                    {
                        cur = meta.escape_idx;
                        continue;
                    }
                    const uint32_t obj_eid = T.e_bvh_nodes[cur].element_idx;
                    if(obj_eid != 0xFFFFFFFFu)
                    {
                        if(obj_eid > self_eid)
                        {
                            const uint2 oe   = T.surf_edges[obj_eid];
                            const int   obid = T.point_id_to_body_id[oe.x];
                            if(qe.x != oe.x && qe.x != oe.y && qe.y != oe.x && qe.y != oe.y
                               && should_check_bodies(qbid, obid, T.body_id_to_is_fem,
                                                      T.collision_skip_matrix, T.collision_body_num)
                               && !(q_fixed && T.boundary_type[oe.x] >= 2
                                    && T.boundary_type[oe.y] >= 2))
                            {
                                const double3 v2 = ld_vec3(W.x_all, oe.x, e, Bs);
                                const double3 v3 = ld_vec3(W.x_all, oe.y, e, Bs);
                                const int     dt = _dType_EE(v0, v1, v2, v3);
                                double        d2 = 1.0e30;
                                switch(dt)
                                {
                                    case 0: _d_PP(v0, v2, d2); break;
                                    case 1: _d_PP(v0, v3, d2); break;
                                    case 2: _d_PE(v0, v2, v3, d2); break;
                                    case 3: _d_PP(v1, v2, d2); break;
                                    case 4: _d_PP(v1, v3, d2); break;
                                    case 5: _d_PE(v1, v2, v3, d2); break;
                                    case 6: _d_PE(v2, v0, v1, d2); break;
                                    case 7: _d_PE(v3, v0, v1, d2); break;
                                    case 8: _d_EE(v0, v1, v2, v3, d2); break;
                                    default: break;
                                }
                                const double dm = (d2 > 0.0) ? sqrt(d2) : 0.0;
                                if(dm < dmin) dmin = dm;
                            }
                        }
                        cur = meta.escape_idx;
                    }
                    else
                    {
                        cur = T.e_bvh_nodes[cur].left_idx;
                    }
                }
            }
        }
    }
    s_min[ty][tx] = dmin;
    __syncthreads();

    if(ty == 0 && e >= 0)
    {
        double gmin = 1.0e30;
#pragma unroll
        for(int k = 0; k < 8; ++k)
            if(s_min[k][tx] < gmin) gmin = s_min[k][tx];
        out_min_dist[e] = gmin;
    }
}

// Export/import gather-scatter kernels between interleaved [item * B_stride + e] and [B, V, 3] user order
__global__ void k_export_vertices_batch(DeviceSceneTemplate T,
                                        DeviceWorldState    W,
                                        const int*          metis_to_input,
                                        double*             out_BxVx3)
{
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= W.B) return;
    const int Bs = W.B_stride;
    for(int mv = blockIdx.y * blockDim.y + threadIdx.y;
        mv < T.num_verts;
        mv += gridDim.y * blockDim.y)
    {
        const int     iv   = metis_to_input ? metis_to_input[mv] : mv;
        const double3 p    = ld_vec3(W.x_all, mv, e, Bs);
        const size_t  base = (static_cast<size_t>(e) * T.num_verts + iv) * 3;
        out_BxVx3[base + 0] = p.x;
        out_BxVx3[base + 1] = p.y;
        out_BxVx3[base + 2] = p.z;
    }
}

__global__ void k_export_single_env_vertices(DeviceSceneTemplate T,
                                             DeviceWorldState    W,
                                             int                 env_id,
                                             const int*          metis_to_input,
                                             double*             out_Vx3)
{
    const int mv = blockIdx.x * blockDim.x + threadIdx.x;
    if(mv >= T.num_verts) return;
    const int     iv = metis_to_input ? metis_to_input[mv] : mv;
    const double3 p  = ld_vec3(W.x_all, mv, env_id, W.B_stride);
    out_Vx3[iv * 3 + 0] = p.x;
    out_Vx3[iv * 3 + 1] = p.y;
    out_Vx3[iv * 3 + 2] = p.z;
}

__global__ void k_import_single_env_vertices(DeviceSceneTemplate T,
                                             DeviceWorldState    W,
                                             int                 env_id,
                                             const int*          metis_to_input,
                                             const double*       in_Vx3)
{
    const int mv = blockIdx.x * blockDim.x + threadIdx.x;
    if(mv >= T.num_verts) return;
    const int     iv = metis_to_input ? metis_to_input[mv] : mv;
    const double3 p  = make_double3(in_Vx3[iv * 3 + 0], in_Vx3[iv * 3 + 1], in_Vx3[iv * 3 + 2]);
    const int     Bs = W.B_stride;
    st_vec3(W.x_all, mv, env_id, Bs, p);
    st_vec3(W.x_prev_all, mv, env_id, Bs, p);
    if(mv >= T.fem_vert_offset)
    {
        const int lv = mv - T.fem_vert_offset;
        st_vec3(W.fem_x, lv, env_id, Bs, p);
        st_vec3(W.fem_x_prev, lv, env_id, Bs, p);
        st_vec3(W.fem_v, lv, env_id, Bs, make_double3(0.0, 0.0, 0.0));
    }
    else if(!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z))
    {
        // Propagate NaN poison test on an ABD vertex into its owning ABD body state
        const int b = T.point_id_to_body_id[mv];
        if(b >= 0 && b < T.abd_body_num)
            W.abd_q[bidx(static_cast<size_t>(b) * 12, env_id, Bs)] = p.x;
    }
}

__global__ void k_export_abd_q_batch(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     double*             out_BxAbdx12)
{
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= W.B) return;
    const int Bs = W.B_stride;
    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        const size_t base = (static_cast<size_t>(e) * T.abd_body_num + b) * 12;
        for(int d = 0; d < 12; ++d)
            out_BxAbdx12[base + d] = W.abd_q[bidx(static_cast<size_t>(b) * 12 + d, e, Bs)];
    }
}

__global__ void k_import_single_env_abd_q(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          int                 env_id,
                                          const double*       in_Abdx12)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if(b >= T.abd_body_num) return;
    const int Bs = W.B_stride;
    Vector12  q;
    for(int d = 0; d < 12; ++d)
        q(d) = in_Abdx12[b * 12 + d];
    st_q12(W.abd_q, b, env_id, Bs, q);
    st_q12(W.abd_q_prev, b, env_id, Bs, q);
    st_q12(W.abd_q_v, b, env_id, Bs, Vector12::Zero());

    const int v_beg = T.abd_body_v_off[b];
    const int v_end = T.abd_body_v_off[b + 1];
    for(int v = v_beg; v < v_end; ++v)
    {
        const double3 xb = T.abd_point_xbar[v];
        const Vector3 pw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * q;
        const double3 p3 = make_double3(pw.x(), pw.y(), pw.z());
        st_vec3(W.x_all, v, env_id, Bs, p3);
        st_vec3(W.x_prev_all, v, env_id, Bs, p3);
    }
}

}  // namespace batched_detail
// ============================================================================
// 6. Host Builder, VRAM-Tracked State Allocator, & Refill/Lockstep Scheduler
// ============================================================================

namespace
{

template <typename T>
struct DeviceBuf
{
    T*     ptr   = nullptr;
    size_t count = 0;

    ~DeviceBuf()
    {
        if(ptr)
        {
            cudaFree(ptr);
            ptr = nullptr;
        }
    }

    void free_buf(size_t& tracker)
    {
        if(ptr)
        {
            const size_t bytes = count * sizeof(T);
            if(tracker >= bytes) tracker -= bytes;
            else tracker = 0;
            cudaFree(ptr);
            ptr   = nullptr;
            count = 0;
        }
    }

    void alloc(size_t n, size_t& tracker)
    {
        free_buf(tracker);
        if(n == 0) return;
        CUDA_SAFE_CALL(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
        CUDA_SAFE_CALL(cudaMemset(ptr, 0, n * sizeof(T)));
        count = n;
        tracker += n * sizeof(T);
    }

    void upload(const std::vector<T>& vec, size_t& tracker)
    {
        alloc(vec.size(), tracker);
        if(!vec.empty())
        {
            CUDA_SAFE_CALL(cudaMemcpy(ptr, vec.data(), vec.size() * sizeof(T),
                                      cudaMemcpyHostToDevice));
        }
    }
};

// Deterministic greedy conflict coloring: items sharing any node in [0, n_nodes) receive distinct colors.
void build_greedy_coloring(int                                  n_items,
                           int                                  n_nodes,
                           const std::vector<std::vector<int>>& item_nodes,
                           std::vector<int>&                    out_order,
                           std::vector<int>&                    out_color_offsets)
{
    out_order.clear();
    out_color_offsets.clear();
    if(n_items <= 0)
    {
        out_color_offsets.push_back(0);
        return;
    }

    std::vector<std::vector<uint8_t>> node_has_color(std::max(1, n_nodes));
    std::vector<int>                  item_color(n_items, 0);
    int                               num_colors = 0;

    for(int it = 0; it < n_items; ++it)
    {
        int c = 0;
        while(true)
        {
            bool conflict = false;
            for(int u : item_nodes[it])
            {
                if(u >= 0 && u < n_nodes
                   && c < static_cast<int>(node_has_color[u].size())
                   && node_has_color[u][c] != 0)
                {
                    conflict = true;
                    break;
                }
            }
            if(!conflict) break;
            ++c;
        }
        item_color[it] = c;
        if(c + 1 > num_colors) num_colors = c + 1;
        for(int u : item_nodes[it])
        {
            if(u >= 0 && u < n_nodes)
            {
                if(static_cast<int>(node_has_color[u].size()) <= c)
                    node_has_color[u].resize(c + 1, 0);
                node_has_color[u][c] = 1;
            }
        }
    }

    std::vector<std::vector<int>> buckets(num_colors);
    for(int it = 0; it < n_items; ++it)
        buckets[item_color[it]].push_back(it);

    out_order.reserve(n_items);
    out_color_offsets.reserve(num_colors + 1);
    out_color_offsets.push_back(0);
    for(int c = 0; c < num_colors; ++c)
    {
        out_order.insert(out_order.end(), buckets[c].begin(), buckets[c].end());
        out_color_offsets.push_back(static_cast<int>(out_order.size()));
    }
}

int find_bsr_slot(const std::vector<int>& row_ptr,
                  const std::vector<int>& col_idx,
                  int                     r,
                  int                     c)
{
    const auto beg = col_idx.begin() + row_ptr[r];
    const auto end = col_idx.begin() + row_ptr[r + 1];
    const auto it  = std::lower_bound(beg, end, c);
    if(it != end && *it == c)
        return static_cast<int>(it - col_idx.begin());
    return -1;
}

}  // namespace

struct BatchedSimEngine::Impl
{
    BatchedConfig            cfg;
    BatchedSceneTemplateHost host_tmpl;
    size_t                   vram_bytes = 0;
    BatchedStepStats         stats{};

    // Single-copy GPU SceneTemplate buffers
    batched_detail::DeviceSceneTemplate d_tmpl{};
    DeviceBuf<double3>                  t_rest_vertices;
    DeviceBuf<double3>                  t_init_vertices;
    DeviceBuf<double>                   t_masses;
    DeviceBuf<int>                      t_apply_gravity;
    DeviceBuf<int>                      t_boundary_type;
    DeviceBuf<int>                      t_point_id_to_body_id;
    DeviceBuf<int>                      t_vertex_metis_to_input;
    DeviceBuf<int>                      t_body_id_to_is_fem;
    DeviceBuf<int>                      t_collision_skip_matrix;
    DeviceBuf<int>                      t_ground_skip_body;

    DeviceBuf<uint4>                    t_fem_tets;
    DeviceBuf<__GEIGEN__::Matrix3x3d>   t_fem_dm_inv;
    DeviceBuf<double>                   t_fem_vol;
    DeviceBuf<double>                   t_fem_len_rate;
    DeviceBuf<double>                   t_fem_vol_rate;
    DeviceBuf<int>                      t_tet_bsr_slots;
    DeviceBuf<int>                      t_tet_color_order;
    std::vector<int>                    tet_color_offsets;

    DeviceBuf<uint3>                    t_tris;
    DeviceBuf<__GEIGEN__::Matrix2x2d>   t_tri_dm_inv;
    DeviceBuf<double>                   t_tri_area;
    DeviceBuf<int>                      t_tri_bsr_slots;
    DeviceBuf<int>                      t_tri_color_order;
    std::vector<int>                    tri_color_offsets;

    DeviceBuf<uint2>                    t_tri_edges;
    DeviceBuf<uint2>                    t_tri_edge_adj;
    DeviceBuf<Eigen::Matrix4d>          t_quad_bending_Q;
    DeviceBuf<int>                      t_hinge_bsr_slots;
    DeviceBuf<int>                      t_hinge_color_order;
    std::vector<int>                    hinge_color_offsets;

    DeviceBuf<int>                      t_fem_bsr_row_ptr;
    DeviceBuf<int>                      t_fem_bsr_col_idx;
    DeviceBuf<int>                      t_fem_bsr_diag_slot;

    DeviceBuf<int>                      t_l0_slot_to_fem_vert;
    DeviceBuf<int>                      t_fem_vert_to_l0_slot;
    DeviceBuf<int>                      t_l0_sym_to_bsr_slot;
    DeviceBuf<int>                      t_l1_agg_row_ptr;
    DeviceBuf<int>                      t_l1_agg_bsr_slots;
    DeviceBuf<int>                      t_l1_diag_l0_cluster;
    DeviceBuf<int>                      t_l2_agg_row_ptr;
    DeviceBuf<int>                      t_l2_agg_bsr_slots;
    DeviceBuf<int>                      t_l2_diag_l1_cluster;

    DeviceBuf<double>                      t_abd_init_q;
    DeviceBuf<ABDJacobiDyadicMass>         t_abd_mass;
    DeviceBuf<Eigen::Matrix<double,12,12>> t_abd_mass_inv;
    DeviceBuf<double>                      t_abd_scalar_mass;
    DeviceBuf<double>                      t_abd_volume;
    DeviceBuf<double>                      t_abd_gravity_acc;
    DeviceBuf<int>                         t_abd_is_fixed;
    DeviceBuf<double3>                     t_abd_point_xbar;
    DeviceBuf<int>                         t_abd_body_v_off;

    DeviceBuf<int>                      t_abd_bsr_row_ptr;
    DeviceBuf<int>                      t_abd_bsr_col_idx;
    DeviceBuf<int>                      t_abd_bsr_diag_slot;

    DeviceBuf<JointConstraintGPUData>   t_joints;
    DeviceBuf<int4>                     t_joint_bsr_slots;
    DeviceBuf<int>                      t_joint_color_order;
    std::vector<int>                    joint_color_offsets;

    DeviceBuf<RevoluteDrivingGPUData>   t_rev_drives;
    DeviceBuf<double>                   t_rev_ctrl_sr;
    DeviceBuf<int4>                     t_rev_bsr_slots;
    DeviceBuf<int>                      t_rev_color_order;
    std::vector<int>                    rev_color_offsets;

    DeviceBuf<PrismaticJointGPUData>    t_pris_joints;
    DeviceBuf<int4>                     t_pris_j_bsr_slots;
    DeviceBuf<int>                      t_pris_j_color_order;
    std::vector<int>                    pris_j_color_offsets;

    DeviceBuf<PrismaticDrivingGPUData>  t_pris_drives;
    DeviceBuf<double>                   t_pris_ctrl_sr;
    DeviceBuf<int4>                     t_pris_d_bsr_slots;
    DeviceBuf<int>                      t_pris_d_color_order;
    std::vector<int>                    pris_d_color_offsets;

    DeviceBuf<uint32_t>                 t_surf_verts;
    DeviceBuf<uint3>                    t_surf_faces;
    DeviceBuf<uint2>                    t_surf_edges;
    DeviceBuf<Node>                     t_f_bvh_nodes;
    DeviceBuf<NodeMeta>                 t_f_bvh_meta;
    DeviceBuf<Node>                     t_e_bvh_nodes;
    DeviceBuf<NodeMeta>                 t_e_bvh_meta;

    // Interleaved [item * B_stride + e] WorldState buffers
    batched_detail::DeviceWorldState                d_ws{};
    DeviceBuf<double>                               w_fem_x;
    DeviceBuf<double>                               w_fem_x_prev;
    DeviceBuf<double>                               w_fem_x_tilde;
    DeviceBuf<double>                               w_fem_x_temp;
    DeviceBuf<double>                               w_fem_v;
    DeviceBuf<double>                               w_fem_x_step_start;
    DeviceBuf<double>                               w_fem_x_prev_step_start;
    DeviceBuf<double>                               w_fem_v_step_start;

    DeviceBuf<double>                               w_abd_q;
    DeviceBuf<double>                               w_abd_q_prev;
    DeviceBuf<double>                               w_abd_q_tilde;
    DeviceBuf<double>                               w_abd_q_temp;
    DeviceBuf<double>                               w_abd_q_v;
    DeviceBuf<double>                               w_abd_q_step_start;
    DeviceBuf<double>                               w_abd_q_prev_step_start;
    DeviceBuf<double>                               w_abd_q_v_step_start;

    DeviceBuf<double>                               w_rev_target_angle;
    DeviceBuf<double>                               w_rev_stiffness;
    DeviceBuf<int>                                  w_rev_limit_active;
    DeviceBuf<double>                               w_rev_target_step_start;
    DeviceBuf<double>                               w_rev_stiff_step_start;
    DeviceBuf<int>                                  w_rev_limit_step_start;

    DeviceBuf<double>                               w_pris_target_dist;
    DeviceBuf<double>                               w_pris_stiffness;
    DeviceBuf<double>                               w_pris_target_step_start;
    DeviceBuf<double>                               w_pris_stiff_step_start;
    DeviceBuf<batched_detail::PrismaticAxisOverride> w_pris_axes_override;

    DeviceBuf<double>                               w_ctrl_current;
    DeviceBuf<double>                               w_ctrl_window;

    DeviceBuf<double>                               w_x_all;
    DeviceBuf<double>                               w_x_prev_all;
    DeviceBuf<double>                               w_dx_all;
    DeviceBuf<double>                               w_y_all;

    DeviceBuf<double>                               w_fem_bsr_val;
    DeviceBuf<double>                               w_fem_contact_diag;
    DeviceBuf<double>                               w_abd_bsr_val;
    DeviceBuf<double>                               w_abd_contact_diag;

    DeviceBuf<float>                                w_mas_l0_inv;
    DeviceBuf<float>                                w_mas_l1_inv;
    DeviceBuf<float>                                w_mas_l2_inv;
    DeviceBuf<float>                                w_mas_l1_r;
    DeviceBuf<float>                                w_mas_l1_z;
    DeviceBuf<double>                               w_abd_precond_inv;

    DeviceBuf<double>                               w_rhs_grad;
    DeviceBuf<double>                               w_cg_x;
    DeviceBuf<double>                               w_cg_r;
    DeviceBuf<double>                               w_cg_z;
    DeviceBuf<double>                               w_cg_p;
    DeviceBuf<double>                               w_cg_Ap;
    DeviceBuf<double>                               w_cg_red_part;

    DeviceBuf<batched_detail::AABBf>                w_f_bvs;
    DeviceBuf<uint32_t>                             w_f_bvh_flags;
    DeviceBuf<batched_detail::AABBf>                w_e_bvs;
    DeviceBuf<uint32_t>                             w_e_bvh_flags;

    DeviceBuf<uint32_t>                             w_gp_verts;
    DeviceBuf<int>                                  w_gp_count;
    DeviceBuf<uint32_t>                             w_fric_gd_verts;
    DeviceBuf<double>                               w_fric_gd_lastH;
    DeviceBuf<int>                                  w_fric_gd_count;

    DeviceBuf<int4>                                 w_dcd_pairs;
    DeviceBuf<int>                                  w_dcd_count;
    DeviceBuf<int4>                                 w_fric_pairs;
    DeviceBuf<double>                               w_fric_lastH;
    DeviceBuf<double2>                              w_fric_distCoord;
    DeviceBuf<__GEIGEN__::Matrix3x2d>               w_fric_tanBasis;
    DeviceBuf<int>                                  w_fric_count;

    DeviceBuf<int4>                                 w_ccd_pairs;
    DeviceBuf<int>                                  w_ccd_count;

    DeviceBuf<uint4>                                w_lr_vids;
    DeviceBuf<uint8_t>                              w_lr_nverts;
    DeviceBuf<double>                               w_lr_u;
    DeviceBuf<double>                               w_lr_dot;
    DeviceBuf<int>                                  w_lr_count;
    DeviceBuf<int>                                  w_lr_abd_b0;
    DeviceBuf<int>                                  w_lr_abd_b1;
    DeviceBuf<double>                               w_lr_abd_w0;
    DeviceBuf<double>                               w_lr_abd_w1;
    DeviceBuf<int>                                  w_lr_blk_ptr;
    DeviceBuf<int>                                  w_lr_blk_cur;
    DeviceBuf<uint32_t>                             w_lr_blk_entries;

    DeviceBuf<double>                               w_barrier_grad_c;
    DeviceBuf<double>                               w_fric_grad_c;

    DeviceBuf<double>                               w_kappa;
    DeviceBuf<double>                               w_kappa_step_start;
    DeviceBuf<double>                               w_E0;
    DeviceBuf<double>                               w_E1;
    DeviceBuf<int>                                  w_e0_valid;
    DeviceBuf<double>                               w_alpha;
    DeviceBuf<double>                               w_max_move;
    DeviceBuf<double>                               w_min_dist2;
    DeviceBuf<double>                               w_cg_rz0;
    DeviceBuf<double>                               w_cg_rz;
    DeviceBuf<double>                               w_cg_rz_new;
    DeviceBuf<double>                               w_cg_pAp;
    DeviceBuf<int>                                  w_cg_converged;

    DeviceBuf<int>                                  w_step_k;
    DeviceBuf<int>                                  w_newton_iter;
    DeviceBuf<int>                                  w_total_newton_iters;
    DeviceBuf<int>                                  w_need_step_init;
    DeviceBuf<int>                                  w_step_done_now;
    DeviceBuf<int>                                  w_ls_accept;
    DeviceBuf<int>                                  w_status;
    DeviceBuf<int>                                  w_quarantined;
    DeviceBuf<int>                                  w_dir_nonfinite;
    DeviceBuf<int>                                  w_overflow_mask;

    DeviceBuf<int>                                  w_active_envs;
    DeviceBuf<int>                                  w_ls_envs;
    DeviceBuf<int>                                  w_pcg_active_flag;

    mutable DeviceBuf<double>                       w_export_scratch;

    void build_device_template(const BatchedSceneTemplateHost& h)
    {
        host_tmpl = h;
        std::memset(&d_tmpl, 0, sizeof(d_tmpl));

        d_tmpl.dt                              = h.dt;
        d_tmpl.velocity_damping                = h.velocity_damping;
        d_tmpl.gravity                         = h.gravity;
        d_tmpl.ground_normal                   = h.ground_normal;
        d_tmpl.ground_offset                   = h.ground_offset;
        d_tmpl.has_ground                      = h.has_ground ? 1 : 0;
        d_tmpl.friction_rate                   = h.friction_rate;
        d_tmpl.gd_friction_rate                = h.gd_friction_rate;
        d_tmpl.cloth_stretch_stiff             = h.cloth_stretch_stiff;
        d_tmpl.cloth_shear_stiff               = h.cloth_shear_stiff;
        d_tmpl.bend_stiff                      = h.bend_stiff;
        d_tmpl.strain_rate                     = h.strain_rate;
        d_tmpl.abd_kappa                       = h.abd_kappa;
        d_tmpl.joint_strength_ratio            = h.joint_strength_ratio;
        d_tmpl.revolute_driving_strength_ratio = h.revolute_driving_strength_ratio;
        d_tmpl.prismatic_strength_ratio        = h.prismatic_strength_ratio;
        d_tmpl.prismatic_driving_strength_ratio = h.prismatic_driving_strength_ratio;
        d_tmpl.max_revolute_step_per_frame     = h.max_revolute_step_per_frame;
        d_tmpl.max_prismatic_step_per_frame    = h.max_prismatic_step_per_frame;

        d_tmpl.dHat                = h.dHat;
        d_tmpl.dHat_sqrt           = std::sqrt(h.dHat);
        d_tmpl.fDhat               = h.fDhat;
        d_tmpl.dTol                = h.dTol;
        d_tmpl.eff_bbox_diag_size2 = h.eff_bbox_diag_size2;
        d_tmpl.suggest_kappa       = h.suggest_kappa;
        d_tmpl.max_kappa           = h.max_kappa;

        const double bbox_diag = std::sqrt(std::max(1.0e-18, h.bbox_diag_size2));
        const double disp_tol1 = h.newton_tol * bbox_diag * h.dt;
        const double disp_tol2 = (h.newton_velocity_tol > 0.0) ? (h.newton_velocity_tol * h.dt) : 0.0;
        d_tmpl.newton_disp_tol = std::max(disp_tol1, disp_tol2);
        d_tmpl.newton_iter_cap = std::max(1, h.newton_iter_cap);
        d_tmpl.pcg_tol         = h.pcg_tol;

        d_tmpl.num_verts          = h.num_verts;
        d_tmpl.abd_vert_offset    = h.abd_vert_offset;
        d_tmpl.abd_vert_num       = h.abd_vert_num;
        d_tmpl.fem_vert_offset    = h.fem_vert_offset;
        d_tmpl.fem_vert_num       = h.fem_vert_num;
        d_tmpl.abd_body_num       = h.abd_body_num;
        d_tmpl.fem_body_num       = h.fem_body_num;
        d_tmpl.collision_body_num = h.collision_body_num;
        d_tmpl.total_dofs         = 12 * h.abd_body_num + 3 * h.fem_vert_num;

        const int raw_pcg_cap      = static_cast<int>(std::ceil(h.pcg_max_iter_ratio * std::max(32, d_tmpl.total_dofs)));
        d_tmpl.pcg_max_iters       = std::max(64, std::min(3000, raw_pcg_cap));
        d_tmpl.line_search_max_iter = std::max(8, h.line_search_max_iter);
        d_tmpl.energy_abs_tol      = h.energy_abs_tol;
        d_tmpl.energy_rel_tol      = h.energy_rel_tol;
        d_tmpl.skip_all_collision  = h.skip_all_collision ? 1 : 0;

        t_rest_vertices.upload(h.rest_vertices, vram_bytes);
        t_init_vertices.upload(h.init_vertices, vram_bytes);
        t_masses.upload(h.masses, vram_bytes);
        t_apply_gravity.upload(h.apply_gravity, vram_bytes);
        t_boundary_type.upload(h.boundary_type, vram_bytes);
        t_point_id_to_body_id.upload(h.point_id_to_body_id, vram_bytes);
        t_vertex_metis_to_input.upload(h.vertex_metis_to_input, vram_bytes);
        t_body_id_to_is_fem.upload(h.body_id_to_is_fem, vram_bytes);
        t_collision_skip_matrix.upload(h.collision_skip_matrix, vram_bytes);
        t_ground_skip_body.upload(h.ground_skip_body, vram_bytes);

        d_tmpl.rest_vertices         = t_rest_vertices.ptr;
        d_tmpl.init_vertices         = t_init_vertices.ptr;
        d_tmpl.masses                = t_masses.ptr;
        d_tmpl.apply_gravity         = t_apply_gravity.ptr;
        d_tmpl.boundary_type         = t_boundary_type.ptr;
        d_tmpl.point_id_to_body_id   = t_point_id_to_body_id.ptr;
        d_tmpl.body_id_to_is_fem     = t_body_id_to_is_fem.ptr;
        d_tmpl.collision_skip_matrix = t_collision_skip_matrix.ptr;
        d_tmpl.ground_skip_body      = t_ground_skip_body.ptr;

        // ---- Build FEM full symmetric 3x3 BSR & greedy element coloring ----
        const int n_fv = h.fem_vert_num;
        std::vector<std::set<int>> fem_adj(n_fv);
        for(int lv = 0; lv < n_fv; ++lv)
            fem_adj[lv].insert(lv);

        const int n_tets = static_cast<int>(h.fem_tets.size());
        std::vector<std::vector<int>> tet_nodes(n_tets);
        for(int t = 0; t < n_tets; ++t)
        {
            const uint4 tet = h.fem_tets[t];
            const int   lv[4] = {static_cast<int>(tet.x) - h.fem_vert_offset,
                                 static_cast<int>(tet.y) - h.fem_vert_offset,
                                 static_cast<int>(tet.z) - h.fem_vert_offset,
                                 static_cast<int>(tet.w) - h.fem_vert_offset};
            tet_nodes[t] = {lv[0], lv[1], lv[2], lv[3]};
            for(int i = 0; i < 4; ++i)
                for(int j = 0; j < 4; ++j)
                    fem_adj[lv[i]].insert(lv[j]);
        }

        const int n_tris = static_cast<int>(h.tris.size());
        std::vector<std::vector<int>> tri_nodes(n_tris);
        for(int t = 0; t < n_tris; ++t)
        {
            const uint3 tri = h.tris[t];
            const int   lv[3] = {static_cast<int>(tri.x) - h.fem_vert_offset,
                                 static_cast<int>(tri.y) - h.fem_vert_offset,
                                 static_cast<int>(tri.z) - h.fem_vert_offset};
            tri_nodes[t] = {lv[0], lv[1], lv[2]};
            for(int i = 0; i < 3; ++i)
                for(int j = 0; j < 3; ++j)
                    if(lv[i] >= 0 && lv[i] < n_fv && lv[j] >= 0 && lv[j] < n_fv)
                        fem_adj[lv[i]].insert(lv[j]);
        }

        const int n_hinges = static_cast<int>(h.tri_edges.size());
        std::vector<std::vector<int>> hinge_nodes(n_hinges);
        for(int hi = 0; hi < n_hinges; ++hi)
        {
            const uint2 ed  = h.tri_edges[hi];
            const uint2 adj = h.tri_edge_adj[hi];
            if(adj.y == static_cast<uint32_t>(-1)) continue;
            const int lv[4] = {static_cast<int>(ed.x) - h.fem_vert_offset,
                               static_cast<int>(ed.y) - h.fem_vert_offset,
                               static_cast<int>(adj.x) - h.fem_vert_offset,
                               static_cast<int>(adj.y) - h.fem_vert_offset};
            hinge_nodes[hi] = {lv[0], lv[1], lv[2], lv[3]};
            for(int i = 0; i < 4; ++i)
                for(int j = 0; j < 4; ++j)
                    if(lv[i] >= 0 && lv[i] < n_fv && lv[j] >= 0 && lv[j] < n_fv)
                        fem_adj[lv[i]].insert(lv[j]);
        }

        std::vector<int> fem_row_ptr(n_fv + 1, 0);
        std::vector<int> fem_col_idx;
        std::vector<int> fem_diag_slot(n_fv, 0);
        for(int lv = 0; lv < n_fv; ++lv)
        {
            fem_row_ptr[lv] = static_cast<int>(fem_col_idx.size());
            for(int col : fem_adj[lv])
            {
                if(col == lv)
                    fem_diag_slot[lv] = static_cast<int>(fem_col_idx.size());
                fem_col_idx.push_back(col);
            }
        }
        fem_row_ptr[n_fv] = static_cast<int>(fem_col_idx.size());

        std::vector<int> tet_slots(n_tets * 16, -1);
        for(int t = 0; t < n_tets; ++t)
        {
            for(int i = 0; i < 4; ++i)
                for(int j = 0; j < 4; ++j)
                    tet_slots[t * 16 + i * 4 + j] =
                        find_bsr_slot(fem_row_ptr, fem_col_idx, tet_nodes[t][i], tet_nodes[t][j]);
        }
        std::vector<int> tri_slots(n_tris * 9, -1);
        for(int t = 0; t < n_tris; ++t)
        {
            for(int i = 0; i < 3; ++i)
                for(int j = 0; j < 3; ++j)
                    if(tri_nodes[t][i] >= 0 && tri_nodes[t][j] >= 0)
                        tri_slots[t * 9 + i * 3 + j] =
                            find_bsr_slot(fem_row_ptr, fem_col_idx, tri_nodes[t][i], tri_nodes[t][j]);
        }
        std::vector<int> hinge_slots(n_hinges * 16, -1);
        for(int hi = 0; hi < n_hinges; ++hi)
        {
            if(hinge_nodes[hi].empty()) continue;
            for(int i = 0; i < 4; ++i)
                for(int j = 0; j < 4; ++j)
                    if(hinge_nodes[hi][i] >= 0 && hinge_nodes[hi][j] >= 0)
                        hinge_slots[hi * 16 + i * 4 + j] =
                            find_bsr_slot(fem_row_ptr, fem_col_idx, hinge_nodes[hi][i], hinge_nodes[hi][j]);
        }

        std::vector<int> tet_order, tri_order, hinge_order;
        build_greedy_coloring(n_tets, n_fv, tet_nodes, tet_order, tet_color_offsets);
        build_greedy_coloring(n_tris, n_fv, tri_nodes, tri_order, tri_color_offsets);
        build_greedy_coloring(n_hinges, n_fv, hinge_nodes, hinge_order, hinge_color_offsets);

        t_fem_tets.upload(h.fem_tets, vram_bytes);
        t_fem_dm_inv.upload(h.fem_dm_inv, vram_bytes);
        t_fem_vol.upload(h.fem_vol, vram_bytes);
        t_fem_len_rate.upload(h.fem_len_rate, vram_bytes);
        t_fem_vol_rate.upload(h.fem_vol_rate, vram_bytes);
        t_tet_bsr_slots.upload(tet_slots, vram_bytes);
        t_tet_color_order.upload(tet_order, vram_bytes);

        d_tmpl.num_fem_tets    = n_tets;
        d_tmpl.fem_tets        = t_fem_tets.ptr;
        d_tmpl.fem_dm_inv      = t_fem_dm_inv.ptr;
        d_tmpl.fem_vol         = t_fem_vol.ptr;
        d_tmpl.fem_len_rate    = t_fem_len_rate.ptr;
        d_tmpl.fem_vol_rate    = t_fem_vol_rate.ptr;
        d_tmpl.tet_bsr_slots   = t_tet_bsr_slots.ptr;
        d_tmpl.tet_color_order = t_tet_color_order.ptr;

        t_tris.upload(h.tris, vram_bytes);
        t_tri_dm_inv.upload(h.tri_dm_inv, vram_bytes);
        t_tri_area.upload(h.tri_area, vram_bytes);
        t_tri_bsr_slots.upload(tri_slots, vram_bytes);
        t_tri_color_order.upload(tri_order, vram_bytes);

        d_tmpl.num_tris        = n_tris;
        d_tmpl.tris            = t_tris.ptr;
        d_tmpl.tri_dm_inv      = t_tri_dm_inv.ptr;
        d_tmpl.tri_area        = t_tri_area.ptr;
        d_tmpl.tri_bsr_slots   = t_tri_bsr_slots.ptr;
        d_tmpl.tri_color_order = t_tri_color_order.ptr;

        t_tri_edges.upload(h.tri_edges, vram_bytes);
        t_tri_edge_adj.upload(h.tri_edge_adj, vram_bytes);
        t_quad_bending_Q.upload(h.quad_bending_Q, vram_bytes);
        t_hinge_bsr_slots.upload(hinge_slots, vram_bytes);
        t_hinge_color_order.upload(hinge_order, vram_bytes);

        d_tmpl.num_hinges        = n_hinges;
        d_tmpl.tri_edges         = t_tri_edges.ptr;
        d_tmpl.tri_edge_adj      = t_tri_edge_adj.ptr;
        d_tmpl.quad_bending_Q    = t_quad_bending_Q.ptr;
        d_tmpl.hinge_bsr_slots   = t_hinge_bsr_slots.ptr;
        d_tmpl.hinge_color_order = t_hinge_color_order.ptr;

        t_fem_bsr_row_ptr.upload(fem_row_ptr, vram_bytes);
        t_fem_bsr_col_idx.upload(fem_col_idx, vram_bytes);
        t_fem_bsr_diag_slot.upload(fem_diag_slot, vram_bytes);

        d_tmpl.fem_bsr_nnz       = static_cast<int>(fem_col_idx.size());
        d_tmpl.fem_bsr_row_ptr   = t_fem_bsr_row_ptr.ptr;
        d_tmpl.fem_bsr_col_idx   = t_fem_bsr_col_idx.ptr;
        d_tmpl.fem_bsr_diag_slot = t_fem_bsr_diag_slot.ptr;

        // ---- Build 3-Level 48x48 (16-node) MAS Hierarchy ----
        int              n_l0 = 0;
        std::vector<int> l0_slot_to_lv;
        std::vector<int> lv_to_l0_slot(n_fv, -1);

        if(n_fv > 0)
        {
            bool valid_metis = (h.metis_part_offset > 0
                                && h.partId_map_real.size() == static_cast<size_t>(h.metis_part_offset) * 16);
            if(valid_metis)
            {
                int covered = 0;
                for(int v : h.partId_map_real)
                {
                    if(v >= 0)
                    {
                        if(v >= n_fv) { valid_metis = false; break; }
                        ++covered;
                    }
                }
                if(covered != n_fv) valid_metis = false;
            }

            if(valid_metis)
            {
                n_l0          = h.metis_part_offset;
                l0_slot_to_lv = h.partId_map_real;
            }
            else
            {
                n_l0 = (n_fv + 15) / 16;
                l0_slot_to_lv.assign(n_l0 * 16, -1);
                for(int lv = 0; lv < n_fv; ++lv)
                    l0_slot_to_lv[lv] = lv;
            }
            for(int s = 0; s < n_l0 * 16; ++s)
            {
                const int lv = l0_slot_to_lv[s];
                if(lv >= 0 && lv < n_fv)
                    lv_to_l0_slot[lv] = s;
            }
        }

        auto host_sym_idx16 = [](int r, int c) { return 16 * r - (r * (r + 1)) / 2 + c; };
        std::vector<int> l0_sym_to_bsr(n_l0 * 136, -1);
        for(int c0 = 0; c0 < n_l0; ++c0)
        {
            for(int br = 0; br < 16; ++br)
            {
                const int u = l0_slot_to_lv[c0 * 16 + br];
                for(int bc = br; bc < 16; ++bc)
                {
                    const int v   = l0_slot_to_lv[c0 * 16 + bc];
                    const int sym = host_sym_idx16(br, bc);
                    if(u >= 0 && v >= 0)
                        l0_sym_to_bsr[c0 * 136 + sym] = find_bsr_slot(fem_row_ptr, fem_col_idx, u, v);
                }
            }
        }

        const int        n_l1 = (n_l0 > 1) ? ((n_l0 + 15) / 16) : 0;
        std::vector<int> l1_agg_row_ptr(n_l1 * 136 + 1, 0);
        std::vector<int> l1_agg_slots;
        std::vector<int> l1_diag_l0(n_l1 * 16, -1);
        for(int c1 = 0; c1 < n_l1; ++c1)
        {
            for(int s1 = 0; s1 < 16; ++s1)
            {
                const int c0 = c1 * 16 + s1;
                if(c0 < n_l0) l1_diag_l0[c1 * 16 + s1] = c0;
            }
            for(int br = 0; br < 16; ++br)
            {
                for(int bc = br; bc < 16; ++bc)
                {
                    const int sym = host_sym_idx16(br, bc);
                    l1_agg_row_ptr[c1 * 136 + sym] = static_cast<int>(l1_agg_slots.size());
                    const int c0_r = c1 * 16 + br;
                    const int c0_c = c1 * 16 + bc;
                    if(c0_r < n_l0 && c0_c < n_l0)
                    {
                        for(int sr = 0; sr < 16; ++sr)
                        {
                            const int u = l0_slot_to_lv[c0_r * 16 + sr];
                            if(u < 0) continue;
                            for(int sc = 0; sc < 16; ++sc)
                            {
                                const int v = l0_slot_to_lv[c0_c * 16 + sc];
                                if(v < 0) continue;
                                const int slot = find_bsr_slot(fem_row_ptr, fem_col_idx, u, v);
                                if(slot >= 0) l1_agg_slots.push_back(slot);
                            }
                        }
                    }
                }
            }
        }
        l1_agg_row_ptr[n_l1 * 136] = static_cast<int>(l1_agg_slots.size());

        const int        n_l2 = (n_l1 > 1) ? ((n_l1 + 15) / 16) : 0;
        std::vector<int> l2_agg_row_ptr(n_l2 * 136 + 1, 0);
        std::vector<int> l2_agg_slots;
        std::vector<int> l2_diag_l1(n_l2 * 16, -1);
        for(int c2 = 0; c2 < n_l2; ++c2)
        {
            for(int s2 = 0; s2 < 16; ++s2)
            {
                const int c1 = c2 * 16 + s2;
                if(c1 < n_l1) l2_diag_l1[c2 * 16 + s2] = c1;
            }
            for(int br = 0; br < 16; ++br)
            {
                for(int bc = br; bc < 16; ++bc)
                {
                    const int sym = host_sym_idx16(br, bc);
                    l2_agg_row_ptr[c2 * 136 + sym] = static_cast<int>(l2_agg_slots.size());
                    const int c1_r = c2 * 16 + br;
                    const int c1_c = c2 * 16 + bc;
                    if(c1_r < n_l1 && c1_c < n_l1)
                    {
                        for(int s1r = 0; s1r < 16; ++s1r)
                        {
                            const int c0_r = c1_r * 16 + s1r;
                            if(c0_r >= n_l0) continue;
                            for(int s0r = 0; s0r < 16; ++s0r)
                            {
                                const int u = l0_slot_to_lv[c0_r * 16 + s0r];
                                if(u < 0) continue;
                                for(int s1c = 0; s1c < 16; ++s1c)
                                {
                                    const int c0_c = c1_c * 16 + s1c;
                                    if(c0_c >= n_l0) continue;
                                    for(int s0c = 0; s0c < 16; ++s0c)
                                    {
                                        const int v = l0_slot_to_lv[c0_c * 16 + s0c];
                                        if(v < 0) continue;
                                        const int slot = find_bsr_slot(fem_row_ptr, fem_col_idx, u, v);
                                        if(slot >= 0) l2_agg_slots.push_back(slot);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        l2_agg_row_ptr[n_l2 * 136] = static_cast<int>(l2_agg_slots.size());

        t_l0_slot_to_fem_vert.upload(l0_slot_to_lv, vram_bytes);
        t_fem_vert_to_l0_slot.upload(lv_to_l0_slot, vram_bytes);
        t_l0_sym_to_bsr_slot.upload(l0_sym_to_bsr, vram_bytes);
        t_l1_agg_row_ptr.upload(l1_agg_row_ptr, vram_bytes);
        t_l1_agg_bsr_slots.upload(l1_agg_slots, vram_bytes);
        t_l1_diag_l0_cluster.upload(l1_diag_l0, vram_bytes);
        t_l2_agg_row_ptr.upload(l2_agg_row_ptr, vram_bytes);
        t_l2_agg_bsr_slots.upload(l2_agg_slots, vram_bytes);
        t_l2_diag_l1_cluster.upload(l2_diag_l1, vram_bytes);

        d_tmpl.num_l0_clusters       = n_l0;
        d_tmpl.num_l1_clusters       = n_l1;
        d_tmpl.num_l2_clusters       = n_l2;
        d_tmpl.enable_multilevel_mas = cfg.enable_multilevel_mas ? 1 : 0;
        d_tmpl.l0_slot_to_fem_vert   = t_l0_slot_to_fem_vert.ptr;
        d_tmpl.fem_vert_to_l0_slot   = t_fem_vert_to_l0_slot.ptr;
        d_tmpl.l0_sym_to_bsr_slot    = t_l0_sym_to_bsr_slot.ptr;
        d_tmpl.l1_agg_row_ptr        = t_l1_agg_row_ptr.ptr;
        d_tmpl.l1_agg_bsr_slots      = t_l1_agg_bsr_slots.ptr;
        d_tmpl.l1_diag_l0_cluster    = t_l1_diag_l0_cluster.ptr;
        d_tmpl.l2_agg_row_ptr        = t_l2_agg_row_ptr.ptr;
        d_tmpl.l2_agg_bsr_slots      = t_l2_agg_bsr_slots.ptr;
        d_tmpl.l2_diag_l1_cluster    = t_l2_diag_l1_cluster.ptr;

        // ---- Build ABD 12x12 Joint-Graph BSR & Conflict Coloring ----
        const int nb = h.abd_body_num;
        std::vector<double> flat_init_q(nb * 12, 0.0);
        std::vector<double> flat_grav(nb * 12, 0.0);
        for(int b = 0; b < nb; ++b)
        {
            for(int d = 0; d < 12; ++d)
            {
                flat_init_q[b * 12 + d] = h.abd_init_q[b](d);
                flat_grav[b * 12 + d]   = h.abd_gravity_acc[b](d);
            }
        }

        std::vector<int> abd_v_off(nb + 1, 0);
        for(int v = 0; v < h.abd_vert_num; ++v)
        {
            const int b = h.point_id_to_body_id[v];
            if(b >= 0 && b < nb)
                abd_v_off[b + 1] = std::max(abd_v_off[b + 1], v + 1);
        }
        for(int b = 0; b < nb; ++b)
            if(abd_v_off[b + 1] < abd_v_off[b])
                abd_v_off[b + 1] = abd_v_off[b];

        std::vector<std::set<int>> abd_adj(nb);
        for(int b = 0; b < nb; ++b)
            abd_adj[b].insert(b);

        auto add_abd_edge = [&](int p, int c) {
            if(p >= 0 && p < nb && c >= 0 && c < nb)
            {
                abd_adj[p].insert(c);
                abd_adj[c].insert(p);
            }
        };
        for(const auto& j : h.joints)      add_abd_edge(j.parent_body_id, j.child_body_id);
        for(const auto& d : h.rev_drives)  add_abd_edge(d.parent_body_id, d.child_body_id);
        for(const auto& j : h.pris_joints) add_abd_edge(j.parent_body_id, j.child_body_id);
        for(const auto& d : h.pris_drives) add_abd_edge(d.parent_body_id, d.child_body_id);

        std::vector<int> abd_row_ptr(nb + 1, 0);
        std::vector<int> abd_col_idx;
        std::vector<int> abd_diag_slot(nb, 0);
        for(int b = 0; b < nb; ++b)
        {
            abd_row_ptr[b] = static_cast<int>(abd_col_idx.size());
            for(int col : abd_adj[b])
            {
                if(col == b)
                    abd_diag_slot[b] = static_cast<int>(abd_col_idx.size());
                abd_col_idx.push_back(col);
            }
        }
        abd_row_ptr[nb] = static_cast<int>(abd_col_idx.size());

        auto make_pair_slots = [&](int p, int c) -> int4 {
            return make_int4(find_bsr_slot(abd_row_ptr, abd_col_idx, p, p),
                             find_bsr_slot(abd_row_ptr, abd_col_idx, p, c),
                             find_bsr_slot(abd_row_ptr, abd_col_idx, c, p),
                             find_bsr_slot(abd_row_ptr, abd_col_idx, c, c));
        };

        const int                     nj = static_cast<int>(h.joints.size());
        std::vector<int4>             j_slots(nj);
        std::vector<std::vector<int>> j_nodes(nj);
        for(int i = 0; i < nj; ++i)
        {
            j_slots[i] = make_pair_slots(h.joints[i].parent_body_id, h.joints[i].child_body_id);
            j_nodes[i] = {h.joints[i].parent_body_id, h.joints[i].child_body_id};
        }
        std::vector<int> j_order;
        build_greedy_coloring(nj, nb, j_nodes, j_order, joint_color_offsets);

        const int                     nr = static_cast<int>(h.rev_drives.size());
        std::vector<int4>             r_slots(nr);
        std::vector<std::vector<int>> r_nodes(nr);
        for(int i = 0; i < nr; ++i)
        {
            r_slots[i] = make_pair_slots(h.rev_drives[i].parent_body_id, h.rev_drives[i].child_body_id);
            r_nodes[i] = {h.rev_drives[i].parent_body_id, h.rev_drives[i].child_body_id};
        }
        std::vector<int> r_order;
        build_greedy_coloring(nr, nb, r_nodes, r_order, rev_color_offsets);

        const int                     npj = static_cast<int>(h.pris_joints.size());
        std::vector<int4>             pj_slots(npj);
        std::vector<std::vector<int>> pj_nodes(npj);
        for(int i = 0; i < npj; ++i)
        {
            pj_slots[i] = make_pair_slots(h.pris_joints[i].parent_body_id, h.pris_joints[i].child_body_id);
            pj_nodes[i] = {h.pris_joints[i].parent_body_id, h.pris_joints[i].child_body_id};
        }
        std::vector<int> pj_order;
        build_greedy_coloring(npj, nb, pj_nodes, pj_order, pris_j_color_offsets);

        const int                     npd = static_cast<int>(h.pris_drives.size());
        std::vector<int4>             pd_slots(npd);
        std::vector<std::vector<int>> pd_nodes(npd);
        for(int i = 0; i < npd; ++i)
        {
            pd_slots[i] = make_pair_slots(h.pris_drives[i].parent_body_id, h.pris_drives[i].child_body_id);
            pd_nodes[i] = {h.pris_drives[i].parent_body_id, h.pris_drives[i].child_body_id};
        }
        std::vector<int> pd_order;
        build_greedy_coloring(npd, nb, pd_nodes, pd_order, pris_d_color_offsets);

        t_abd_init_q.upload(flat_init_q, vram_bytes);
        t_abd_mass.upload(h.abd_mass, vram_bytes);
        t_abd_mass_inv.upload(h.abd_mass_inv, vram_bytes);
        t_abd_scalar_mass.upload(h.abd_scalar_mass, vram_bytes);
        t_abd_volume.upload(h.abd_volume, vram_bytes);
        t_abd_gravity_acc.upload(flat_grav, vram_bytes);
        t_abd_is_fixed.upload(h.abd_is_fixed, vram_bytes);
        t_abd_point_xbar.upload(h.abd_point_xbar, vram_bytes);
        t_abd_body_v_off.upload(abd_v_off, vram_bytes);

        d_tmpl.abd_init_q      = t_abd_init_q.ptr;
        d_tmpl.abd_mass        = t_abd_mass.ptr;
        d_tmpl.abd_mass_inv    = t_abd_mass_inv.ptr;
        d_tmpl.abd_scalar_mass = t_abd_scalar_mass.ptr;
        d_tmpl.abd_volume      = t_abd_volume.ptr;
        d_tmpl.abd_gravity_acc = t_abd_gravity_acc.ptr;
        d_tmpl.abd_is_fixed    = t_abd_is_fixed.ptr;
        d_tmpl.abd_point_xbar  = t_abd_point_xbar.ptr;
        d_tmpl.abd_body_v_off  = t_abd_body_v_off.ptr;

        t_abd_bsr_row_ptr.upload(abd_row_ptr, vram_bytes);
        t_abd_bsr_col_idx.upload(abd_col_idx, vram_bytes);
        t_abd_bsr_diag_slot.upload(abd_diag_slot, vram_bytes);

        d_tmpl.abd_bsr_nnz       = static_cast<int>(abd_col_idx.size());
        d_tmpl.abd_bsr_row_ptr   = t_abd_bsr_row_ptr.ptr;
        d_tmpl.abd_bsr_col_idx   = t_abd_bsr_col_idx.ptr;
        d_tmpl.abd_bsr_diag_slot = t_abd_bsr_diag_slot.ptr;

        t_joints.upload(h.joints, vram_bytes);
        t_joint_bsr_slots.upload(j_slots, vram_bytes);
        t_joint_color_order.upload(j_order, vram_bytes);
        d_tmpl.num_joints        = nj;
        d_tmpl.joints            = t_joints.ptr;
        d_tmpl.joint_bsr_slots   = t_joint_bsr_slots.ptr;
        d_tmpl.joint_color_order = t_joint_color_order.ptr;

        t_rev_drives.upload(h.rev_drives, vram_bytes);
        t_rev_ctrl_sr.upload(h.rev_ctrl_sr, vram_bytes);
        t_rev_bsr_slots.upload(r_slots, vram_bytes);
        t_rev_color_order.upload(r_order, vram_bytes);
        d_tmpl.num_rev_drives  = nr;
        d_tmpl.rev_drives      = t_rev_drives.ptr;
        d_tmpl.rev_ctrl_sr     = t_rev_ctrl_sr.ptr;
        d_tmpl.rev_bsr_slots   = t_rev_bsr_slots.ptr;
        d_tmpl.rev_color_order = t_rev_color_order.ptr;

        t_pris_joints.upload(h.pris_joints, vram_bytes);
        t_pris_j_bsr_slots.upload(pj_slots, vram_bytes);
        t_pris_j_color_order.upload(pj_order, vram_bytes);
        d_tmpl.num_pris_joints    = npj;
        d_tmpl.pris_joints        = t_pris_joints.ptr;
        d_tmpl.pris_j_bsr_slots   = t_pris_j_bsr_slots.ptr;
        d_tmpl.pris_j_color_order = t_pris_j_color_order.ptr;

        t_pris_drives.upload(h.pris_drives, vram_bytes);
        t_pris_ctrl_sr.upload(h.pris_ctrl_sr, vram_bytes);
        t_pris_d_bsr_slots.upload(pd_slots, vram_bytes);
        t_pris_d_color_order.upload(pd_order, vram_bytes);
        d_tmpl.num_pris_drives    = npd;
        d_tmpl.pris_drives        = t_pris_drives.ptr;
        d_tmpl.pris_ctrl_sr       = t_pris_ctrl_sr.ptr;
        d_tmpl.pris_d_bsr_slots   = t_pris_d_bsr_slots.ptr;
        d_tmpl.pris_d_color_order = t_pris_d_color_order.ptr;

        // ---- Upload Surface Mesh & Shared Stackless LBVH Topology ----
        t_surf_verts.upload(h.surf_verts, vram_bytes);
        t_surf_faces.upload(h.surf_faces, vram_bytes);
        t_surf_edges.upload(h.surf_edges, vram_bytes);
        t_f_bvh_nodes.upload(h.f_bvh_nodes, vram_bytes);
        t_f_bvh_meta.upload(h.f_bvh_meta, vram_bytes);
        t_e_bvh_nodes.upload(h.e_bvh_nodes, vram_bytes);
        t_e_bvh_meta.upload(h.e_bvh_meta, vram_bytes);

        d_tmpl.num_surf_verts = static_cast<int>(h.surf_verts.size());
        d_tmpl.surf_verts     = t_surf_verts.ptr;
        d_tmpl.num_surf_faces = static_cast<int>(h.surf_faces.size());
        d_tmpl.surf_faces     = t_surf_faces.ptr;
        d_tmpl.num_surf_edges = static_cast<int>(h.surf_edges.size());
        d_tmpl.surf_edges     = t_surf_edges.ptr;

        d_tmpl.f_bvh_leaf_num = h.f_bvh_leaf_num;
        d_tmpl.f_bvh_nodes    = t_f_bvh_nodes.ptr;
        d_tmpl.f_bvh_meta     = t_f_bvh_meta.ptr;

        d_tmpl.e_bvh_leaf_num = h.e_bvh_leaf_num;
        d_tmpl.e_bvh_nodes    = t_e_bvh_nodes.ptr;
        d_tmpl.e_bvh_meta     = t_e_bvh_meta.ptr;
    }

    void alloc_contact_buffers(int dcd_cap, int ccd_cap, int lr_cap)
    {
        const size_t Bs = static_cast<size_t>(d_ws.B_stride);
        d_ws.dcd_cap    = std::max(8, dcd_cap);
        d_ws.ccd_cap    = std::max(8, ccd_cap);
        d_ws.lr_cap     = std::max(16, lr_cap);

        w_dcd_pairs.alloc(static_cast<size_t>(d_ws.dcd_cap) * Bs, vram_bytes);
        w_fric_pairs.alloc(static_cast<size_t>(d_ws.dcd_cap) * Bs, vram_bytes);
        w_fric_lastH.alloc(static_cast<size_t>(d_ws.dcd_cap) * Bs, vram_bytes);
        w_fric_distCoord.alloc(static_cast<size_t>(d_ws.dcd_cap) * Bs, vram_bytes);
        w_fric_tanBasis.alloc(static_cast<size_t>(d_ws.dcd_cap) * Bs, vram_bytes);
        w_barrier_grad_c.alloc(static_cast<size_t>(d_ws.dcd_cap) * 12 * Bs, vram_bytes);
        w_fric_grad_c.alloc(static_cast<size_t>(d_ws.dcd_cap) * 12 * Bs, vram_bytes);

        w_ccd_pairs.alloc(static_cast<size_t>(d_ws.ccd_cap) * Bs, vram_bytes);

        w_lr_vids.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
        w_lr_nverts.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
        w_lr_u.alloc(static_cast<size_t>(d_ws.lr_cap) * 12 * Bs, vram_bytes);
        w_lr_dot.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
        if(d_tmpl.abd_body_num > 0)
        {
            w_lr_abd_b0.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
            w_lr_abd_b1.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
            w_lr_abd_w0.alloc(static_cast<size_t>(d_ws.lr_cap) * 12 * Bs, vram_bytes);
            w_lr_abd_w1.alloc(static_cast<size_t>(d_ws.lr_cap) * 12 * Bs, vram_bytes);
        }
        w_lr_blk_entries.alloc(static_cast<size_t>(d_ws.lr_cap) * 4 * Bs, vram_bytes);

        d_ws.dcd_pairs      = w_dcd_pairs.ptr;
        d_ws.fric_pairs     = w_fric_pairs.ptr;
        d_ws.fric_lastH     = w_fric_lastH.ptr;
        d_ws.fric_distCoord = w_fric_distCoord.ptr;
        d_ws.fric_tanBasis  = w_fric_tanBasis.ptr;
        d_ws.barrier_grad_c = w_barrier_grad_c.ptr;
        d_ws.fric_grad_c    = w_fric_grad_c.ptr;
        d_ws.ccd_pairs      = w_ccd_pairs.ptr;
        d_ws.lr_vids        = w_lr_vids.ptr;
        d_ws.lr_nverts      = w_lr_nverts.ptr;
        d_ws.lr_u           = w_lr_u.ptr;
        d_ws.lr_dot         = w_lr_dot.ptr;
        d_ws.lr_abd_b0      = w_lr_abd_b0.ptr;
        d_ws.lr_abd_b1      = w_lr_abd_b1.ptr;
        d_ws.lr_abd_w0      = w_lr_abd_w0.ptr;
        d_ws.lr_abd_w1      = w_lr_abd_w1.ptr;
        d_ws.lr_blk_entries = w_lr_blk_entries.ptr;
    }

    // Grow contact capacities while preserving lagged friction sets of non-overflowing worlds!
    void grow_contact_buffers_preserving_friction(bool grow_dcd, bool grow_ccd, bool grow_lr)
    {
        const size_t Bs = static_cast<size_t>(d_ws.B_stride);
        if(grow_dcd)
        {
            const int old_cap = d_ws.dcd_cap;
            const int new_cap = old_cap * 2;

            auto realloc_preserve = [&](auto& buf, size_t elems_per_contact) {
                using ElemT       = typename std::remove_reference<decltype(buf)>::type;
                const size_t oldn = static_cast<size_t>(old_cap) * elems_per_contact * Bs;
                const size_t newn = static_cast<size_t>(new_cap) * elems_per_contact * Bs;
                decltype(buf.ptr) new_ptr = nullptr;
                CUDA_SAFE_CALL(cudaMalloc(reinterpret_cast<void**>(&new_ptr), newn * sizeof(*new_ptr)));
                CUDA_SAFE_CALL(cudaMemset(new_ptr, 0, newn * sizeof(*new_ptr)));
                if(buf.ptr && oldn > 0)
                {
                    CUDA_SAFE_CALL(cudaMemcpy(new_ptr, buf.ptr, oldn * sizeof(*new_ptr),
                                              cudaMemcpyDeviceToDevice));
                    buf.free_buf(vram_bytes);
                }
                buf.ptr   = new_ptr;
                buf.count = newn;
                vram_bytes += newn * sizeof(*new_ptr);
                (void)sizeof(ElemT);
            };

            d_ws.dcd_cap = new_cap;
            w_dcd_pairs.alloc(static_cast<size_t>(new_cap) * Bs, vram_bytes);
            realloc_preserve(w_fric_pairs, 1);
            realloc_preserve(w_fric_lastH, 1);
            realloc_preserve(w_fric_distCoord, 1);
            realloc_preserve(w_fric_tanBasis, 1);
            w_barrier_grad_c.alloc(static_cast<size_t>(new_cap) * 12 * Bs, vram_bytes);
            w_fric_grad_c.alloc(static_cast<size_t>(new_cap) * 12 * Bs, vram_bytes);

            d_ws.dcd_pairs      = w_dcd_pairs.ptr;
            d_ws.fric_pairs     = w_fric_pairs.ptr;
            d_ws.fric_lastH     = w_fric_lastH.ptr;
            d_ws.fric_distCoord = w_fric_distCoord.ptr;
            d_ws.fric_tanBasis  = w_fric_tanBasis.ptr;
            d_ws.barrier_grad_c = w_barrier_grad_c.ptr;
            d_ws.fric_grad_c    = w_fric_grad_c.ptr;
        }
        if(grow_ccd)
        {
            d_ws.ccd_cap *= 2;
            w_ccd_pairs.alloc(static_cast<size_t>(d_ws.ccd_cap) * Bs, vram_bytes);
            d_ws.ccd_pairs = w_ccd_pairs.ptr;
        }
        if(grow_lr)
        {
            d_ws.lr_cap = std::max(d_ws.lr_cap * 2, 3 * d_ws.dcd_cap);
            w_lr_vids.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
            w_lr_nverts.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
            w_lr_u.alloc(static_cast<size_t>(d_ws.lr_cap) * 12 * Bs, vram_bytes);
            w_lr_dot.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
            if(d_tmpl.abd_body_num > 0)
            {
                w_lr_abd_b0.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
                w_lr_abd_b1.alloc(static_cast<size_t>(d_ws.lr_cap) * Bs, vram_bytes);
                w_lr_abd_w0.alloc(static_cast<size_t>(d_ws.lr_cap) * 12 * Bs, vram_bytes);
                w_lr_abd_w1.alloc(static_cast<size_t>(d_ws.lr_cap) * 12 * Bs, vram_bytes);
            }
            w_lr_blk_entries.alloc(static_cast<size_t>(d_ws.lr_cap) * 4 * Bs, vram_bytes);
            d_ws.lr_vids        = w_lr_vids.ptr;
            d_ws.lr_nverts      = w_lr_nverts.ptr;
            d_ws.lr_u           = w_lr_u.ptr;
            d_ws.lr_dot         = w_lr_dot.ptr;
            d_ws.lr_abd_b0      = w_lr_abd_b0.ptr;
            d_ws.lr_abd_b1      = w_lr_abd_b1.ptr;
            d_ws.lr_abd_w0      = w_lr_abd_w0.ptr;
            d_ws.lr_abd_w1      = w_lr_abd_w1.ptr;
            d_ws.lr_blk_entries = w_lr_blk_entries.ptr;
        }
    }

    void alloc_world_state()
    {
        std::memset(&d_ws, 0, sizeof(d_ws));
        d_ws.B        = std::max(1, cfg.num_envs);
        d_ws.B_stride = ((d_ws.B + 31) / 32) * 32;
        const size_t Bs = static_cast<size_t>(d_ws.B_stride);

        const size_t n_fem3  = static_cast<size_t>(d_tmpl.fem_vert_num) * 3 * Bs;
        const size_t n_abd12 = static_cast<size_t>(d_tmpl.abd_body_num) * 12 * Bs;
        const size_t n_all3  = static_cast<size_t>(d_tmpl.num_verts) * 3 * Bs;
        const size_t n_dofs  = static_cast<size_t>(d_tmpl.total_dofs) * Bs;

        w_fem_x.alloc(n_fem3, vram_bytes);
        w_fem_x_prev.alloc(n_fem3, vram_bytes);
        w_fem_x_tilde.alloc(n_fem3, vram_bytes);
        w_fem_x_temp.alloc(n_fem3, vram_bytes);
        w_fem_v.alloc(n_fem3, vram_bytes);
        w_fem_x_step_start.alloc(n_fem3, vram_bytes);
        w_fem_x_prev_step_start.alloc(n_fem3, vram_bytes);
        w_fem_v_step_start.alloc(n_fem3, vram_bytes);

        d_ws.fem_x                 = w_fem_x.ptr;
        d_ws.fem_x_prev            = w_fem_x_prev.ptr;
        d_ws.fem_x_tilde           = w_fem_x_tilde.ptr;
        d_ws.fem_x_temp            = w_fem_x_temp.ptr;
        d_ws.fem_v                 = w_fem_v.ptr;
        d_ws.fem_x_step_start      = w_fem_x_step_start.ptr;
        d_ws.fem_x_prev_step_start = w_fem_x_prev_step_start.ptr;
        d_ws.fem_v_step_start      = w_fem_v_step_start.ptr;

        w_abd_q.alloc(n_abd12, vram_bytes);
        w_abd_q_prev.alloc(n_abd12, vram_bytes);
        w_abd_q_tilde.alloc(n_abd12, vram_bytes);
        w_abd_q_temp.alloc(n_abd12, vram_bytes);
        w_abd_q_v.alloc(n_abd12, vram_bytes);
        w_abd_q_step_start.alloc(n_abd12, vram_bytes);
        w_abd_q_prev_step_start.alloc(n_abd12, vram_bytes);
        w_abd_q_v_step_start.alloc(n_abd12, vram_bytes);

        d_ws.abd_q                 = w_abd_q.ptr;
        d_ws.abd_q_prev            = w_abd_q_prev.ptr;
        d_ws.abd_q_tilde           = w_abd_q_tilde.ptr;
        d_ws.abd_q_temp            = w_abd_q_temp.ptr;
        d_ws.abd_q_v               = w_abd_q_v.ptr;
        d_ws.abd_q_step_start      = w_abd_q_step_start.ptr;
        d_ws.abd_q_prev_step_start = w_abd_q_prev_step_start.ptr;
        d_ws.abd_q_v_step_start    = w_abd_q_v_step_start.ptr;

        const size_t n_rev  = static_cast<size_t>(d_tmpl.num_rev_drives) * Bs;
        const size_t n_pris = static_cast<size_t>(d_tmpl.num_pris_drives) * Bs;
        w_rev_target_angle.alloc(n_rev, vram_bytes);
        w_rev_stiffness.alloc(n_rev, vram_bytes);
        w_rev_limit_active.alloc(n_rev, vram_bytes);
        w_rev_target_step_start.alloc(n_rev, vram_bytes);
        w_rev_stiff_step_start.alloc(n_rev, vram_bytes);
        w_rev_limit_step_start.alloc(n_rev, vram_bytes);

        w_pris_target_dist.alloc(n_pris, vram_bytes);
        w_pris_stiffness.alloc(n_pris, vram_bytes);
        w_pris_target_step_start.alloc(n_pris, vram_bytes);
        w_pris_stiff_step_start.alloc(n_pris, vram_bytes);

        d_ws.rev_target_angle      = w_rev_target_angle.ptr;
        d_ws.rev_stiffness         = w_rev_stiffness.ptr;
        d_ws.rev_limit_active      = w_rev_limit_active.ptr;
        d_ws.rev_target_step_start = w_rev_target_step_start.ptr;
        d_ws.rev_stiff_step_start  = w_rev_stiff_step_start.ptr;
        d_ws.rev_limit_step_start  = w_rev_limit_step_start.ptr;

        d_ws.pris_target_dist       = w_pris_target_dist.ptr;
        d_ws.pris_stiffness         = w_pris_stiffness.ptr;
        d_ws.pris_target_step_start = w_pris_target_step_start.ptr;
        d_ws.pris_stiff_step_start  = w_pris_stiff_step_start.ptr;
        d_ws.pris_axes_override     = nullptr;

        const int n_total_drv = d_tmpl.num_rev_drives + d_tmpl.num_pris_drives;
        if(n_total_drv > 0)
        {
            std::vector<double> init_ctrl(static_cast<size_t>(n_total_drv) * Bs, 0.0);
            for(int e = 0; e < d_ws.B; ++e)
            {
                for(int i = 0; i < d_tmpl.num_rev_drives; ++i)
                    init_ctrl[batched_detail::bidx(i, e, d_ws.B_stride)] =
                        (i < static_cast<int>(host_tmpl.rev_init_ctrl_target.size()))
                            ? host_tmpl.rev_init_ctrl_target[i]
                            : 0.0;
                for(int i = 0; i < d_tmpl.num_pris_drives; ++i)
                    init_ctrl[batched_detail::bidx(d_tmpl.num_rev_drives + i, e, d_ws.B_stride)] =
                        (i < static_cast<int>(host_tmpl.pris_init_ctrl_target.size()))
                            ? host_tmpl.pris_init_ctrl_target[i]
                            : 0.0;
            }
            w_ctrl_current.upload(init_ctrl, vram_bytes);
        }
        d_ws.ctrl_current      = w_ctrl_current.ptr;
        d_ws.ctrl_window       = nullptr;
        d_ws.ctrl_window_steps = 0;

        w_x_all.alloc(n_all3, vram_bytes);
        w_x_prev_all.alloc(n_all3, vram_bytes);
        w_dx_all.alloc(n_all3, vram_bytes);
        w_y_all.alloc(n_all3, vram_bytes);

        d_ws.x_all      = w_x_all.ptr;
        d_ws.x_prev_all = w_x_prev_all.ptr;
        d_ws.dx_all     = w_dx_all.ptr;
        d_ws.y_all      = w_y_all.ptr;

        w_fem_bsr_val.alloc(static_cast<size_t>(d_tmpl.fem_bsr_nnz) * 9 * Bs, vram_bytes);
        w_fem_contact_diag.alloc(static_cast<size_t>(d_tmpl.fem_vert_num) * 9 * Bs, vram_bytes);
        w_abd_bsr_val.alloc(static_cast<size_t>(d_tmpl.abd_bsr_nnz) * 144 * Bs, vram_bytes);
        w_abd_contact_diag.alloc(static_cast<size_t>(d_tmpl.abd_body_num) * 144 * Bs, vram_bytes);

        d_ws.fem_bsr_val      = w_fem_bsr_val.ptr;
        d_ws.fem_contact_diag = w_fem_contact_diag.ptr;
        d_ws.abd_bsr_val      = w_abd_bsr_val.ptr;
        d_ws.abd_contact_diag = w_abd_contact_diag.ptr;

        w_mas_l0_inv.alloc(static_cast<size_t>(d_tmpl.num_l0_clusters) * 136 * 9 * Bs, vram_bytes);
        w_mas_l1_inv.alloc(static_cast<size_t>(d_tmpl.num_l1_clusters) * 136 * 9 * Bs, vram_bytes);
        w_mas_l2_inv.alloc(static_cast<size_t>(d_tmpl.num_l2_clusters) * 136 * 9 * Bs, vram_bytes);
        w_mas_l1_r.alloc(std::max<size_t>(1, d_tmpl.num_l0_clusters) * 3 * Bs, vram_bytes);
        w_mas_l1_z.alloc(std::max<size_t>(1, d_tmpl.num_l0_clusters) * 3 * Bs, vram_bytes);
        w_abd_precond_inv.alloc(static_cast<size_t>(d_tmpl.abd_body_num) * 144 * Bs, vram_bytes);

        d_ws.mas_l0_inv      = w_mas_l0_inv.ptr;
        d_ws.mas_l1_inv      = w_mas_l1_inv.ptr;
        d_ws.mas_l2_inv      = w_mas_l2_inv.ptr;
        d_ws.mas_l1_r        = w_mas_l1_r.ptr;
        d_ws.mas_l1_z        = w_mas_l1_z.ptr;
        d_ws.abd_precond_inv = w_abd_precond_inv.ptr;

        w_rhs_grad.alloc(n_dofs, vram_bytes);
        w_cg_x.alloc(n_dofs, vram_bytes);
        w_cg_r.alloc(n_dofs, vram_bytes);
        w_cg_z.alloc(n_dofs, vram_bytes);
        w_cg_p.alloc(n_dofs, vram_bytes);
        w_cg_Ap.alloc(n_dofs, vram_bytes);
        w_cg_red_part.alloc(16 * Bs, vram_bytes);

        d_ws.rhs_grad    = w_rhs_grad.ptr;
        d_ws.cg_x        = w_cg_x.ptr;
        d_ws.cg_r        = w_cg_r.ptr;
        d_ws.cg_z        = w_cg_z.ptr;
        d_ws.cg_p        = w_cg_p.ptr;
        d_ws.cg_Ap       = w_cg_Ap.ptr;
        d_ws.cg_red_part = w_cg_red_part.ptr;

        if(d_tmpl.f_bvh_leaf_num > 0)
        {
            w_f_bvs.alloc(static_cast<size_t>(2 * d_tmpl.f_bvh_leaf_num - 1) * Bs, vram_bytes);
            w_f_bvh_flags.alloc(static_cast<size_t>(std::max(1, d_tmpl.f_bvh_leaf_num - 1)) * Bs, vram_bytes);
        }
        if(d_tmpl.e_bvh_leaf_num > 0)
        {
            w_e_bvs.alloc(static_cast<size_t>(2 * d_tmpl.e_bvh_leaf_num - 1) * Bs, vram_bytes);
            w_e_bvh_flags.alloc(static_cast<size_t>(std::max(1, d_tmpl.e_bvh_leaf_num - 1)) * Bs, vram_bytes);
        }
        d_ws.f_bvs       = w_f_bvs.ptr;
        d_ws.f_bvh_flags = w_f_bvh_flags.ptr;
        d_ws.e_bvs       = w_e_bvs.ptr;
        d_ws.e_bvh_flags = w_e_bvh_flags.ptr;

        const size_t n_sv = static_cast<size_t>(std::max(1, d_tmpl.num_surf_verts)) * Bs;
        w_gp_verts.alloc(n_sv, vram_bytes);
        w_gp_count.alloc(Bs, vram_bytes);
        w_fric_gd_verts.alloc(n_sv, vram_bytes);
        w_fric_gd_lastH.alloc(n_sv, vram_bytes);
        w_fric_gd_count.alloc(Bs, vram_bytes);

        d_ws.gp_verts      = w_gp_verts.ptr;
        d_ws.gp_count      = w_gp_count.ptr;
        d_ws.fric_gd_verts = w_fric_gd_verts.ptr;
        d_ws.fric_gd_lastH = w_fric_gd_lastH.ptr;
        d_ws.fric_gd_count = w_fric_gd_count.ptr;

        const size_t n_blocks = static_cast<size_t>(d_tmpl.abd_body_num + d_tmpl.fem_vert_num);
        w_dcd_count.alloc(Bs, vram_bytes);
        w_fric_count.alloc(Bs, vram_bytes);
        w_ccd_count.alloc(Bs, vram_bytes);
        w_lr_count.alloc(Bs, vram_bytes);
        w_lr_blk_ptr.alloc((n_blocks + 1) * Bs, vram_bytes);
        w_lr_blk_cur.alloc(std::max<size_t>(1, n_blocks) * Bs, vram_bytes);

        d_ws.dcd_count  = w_dcd_count.ptr;
        d_ws.fric_count = w_fric_count.ptr;
        d_ws.ccd_count  = w_ccd_count.ptr;
        d_ws.lr_count   = w_lr_count.ptr;
        d_ws.lr_blk_ptr = w_lr_blk_ptr.ptr;
        d_ws.lr_blk_cur = w_lr_blk_cur.ptr;

        alloc_contact_buffers(cfg.initial_dcd_cap, cfg.initial_ccd_cap, cfg.initial_lr_cap);

        w_kappa.alloc(Bs, vram_bytes);
        w_kappa_step_start.alloc(Bs, vram_bytes);
        w_E0.alloc(Bs, vram_bytes);
        w_E1.alloc(Bs, vram_bytes);
        w_e0_valid.alloc(Bs, vram_bytes);
        w_alpha.alloc(Bs, vram_bytes);
        w_max_move.alloc(Bs, vram_bytes);
        w_min_dist2.alloc(Bs, vram_bytes);
        w_cg_rz0.alloc(Bs, vram_bytes);
        w_cg_rz.alloc(Bs, vram_bytes);
        w_cg_rz_new.alloc(Bs, vram_bytes);
        w_cg_pAp.alloc(Bs, vram_bytes);
        w_cg_converged.alloc(Bs, vram_bytes);

        d_ws.kappa            = w_kappa.ptr;
        d_ws.kappa_step_start = w_kappa_step_start.ptr;
        d_ws.E0               = w_E0.ptr;
        d_ws.E1               = w_E1.ptr;
        d_ws.e0_valid         = w_e0_valid.ptr;
        d_ws.alpha            = w_alpha.ptr;
        d_ws.max_move         = w_max_move.ptr;
        d_ws.min_dist2        = w_min_dist2.ptr;
        d_ws.cg_rz0           = w_cg_rz0.ptr;
        d_ws.cg_rz            = w_cg_rz.ptr;
        d_ws.cg_rz_new        = w_cg_rz_new.ptr;
        d_ws.cg_pAp           = w_cg_pAp.ptr;
        d_ws.cg_converged     = w_cg_converged.ptr;

        w_step_k.alloc(Bs, vram_bytes);
        w_newton_iter.alloc(Bs, vram_bytes);
        w_total_newton_iters.alloc(Bs, vram_bytes);
        w_need_step_init.alloc(Bs, vram_bytes);
        w_step_done_now.alloc(Bs, vram_bytes);
        w_ls_accept.alloc(Bs, vram_bytes);
        w_status.alloc(Bs, vram_bytes);
        w_quarantined.alloc(Bs, vram_bytes);
        w_dir_nonfinite.alloc(Bs, vram_bytes);
        w_overflow_mask.alloc(Bs, vram_bytes);

        d_ws.step_k             = w_step_k.ptr;
        d_ws.newton_iter        = w_newton_iter.ptr;
        d_ws.total_newton_iters = w_total_newton_iters.ptr;
        d_ws.need_step_init     = w_need_step_init.ptr;
        d_ws.step_done_now      = w_step_done_now.ptr;
        d_ws.ls_accept          = w_ls_accept.ptr;
        d_ws.status             = w_status.ptr;
        d_ws.quarantined        = w_quarantined.ptr;
        d_ws.dir_nonfinite      = w_dir_nonfinite.ptr;
        d_ws.overflow_mask      = w_overflow_mask.ptr;

        w_active_envs.alloc(Bs, vram_bytes);
        w_ls_envs.alloc(Bs, vram_bytes);
        w_pcg_active_flag.alloc(1, vram_bytes);

        d_ws.active_envs = w_active_envs.ptr;
        d_ws.ls_envs     = w_ls_envs.ptr;
    }

    static dim3 grid2d(int n_envs, int n_items, int ty = 8)
    {
        const int gx = std::max(1, (n_envs + 31) / 32);
        const int gy = std::max(1, std::min(64, (std::max(1, n_items) + ty - 1) / ty));
        return dim3(gx, gy);
    }

    void run_dcd_and_sort(const int* d_envs, int n_envs)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return;

        k_reset_dcd_counts<<<(n_envs + 127) / 128, 128>>>(d_ws, d_envs, n_envs);

        if(!d_tmpl.skip_all_collision)
        {
            if(d_tmpl.f_bvh_leaf_num > 0)
            {
                k_bvh_refit_leaves<true, false>
                    <<<grid2d(n_envs, d_tmpl.f_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs, 0.0);
                k_bvh_refit_internal<true>
                    <<<grid2d(n_envs, d_tmpl.f_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
                k_dcd_vf<<<grid2d(n_envs, d_tmpl.num_surf_verts), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
            }
            if(d_tmpl.e_bvh_leaf_num > 0)
            {
                k_bvh_refit_leaves<false, false>
                    <<<grid2d(n_envs, d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs, 0.0);
                k_bvh_refit_internal<false>
                    <<<grid2d(n_envs, d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
                k_dcd_ee<<<grid2d(n_envs, d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
            }
        }
        if(d_tmpl.has_ground)
        {
            k_dcd_ground<<<grid2d(n_envs, d_tmpl.num_surf_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_envs, n_envs, false);
        }
        k_canonical_sort_contacts<<<n_envs, 32>>>(d_tmpl, d_ws, d_envs, n_envs);
    }

    void run_swept_ccd(const int* d_envs, int n_envs)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return;

        k_reset_ccd_counts<<<(n_envs + 127) / 128, 128>>>(d_ws, d_envs, n_envs);

        if(!d_tmpl.skip_all_collision)
        {
            if(d_tmpl.f_bvh_leaf_num > 0)
            {
                k_bvh_refit_leaves<true, true>
                    <<<grid2d(n_envs, d_tmpl.f_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs, 1.0);
                k_bvh_refit_internal<true>
                    <<<grid2d(n_envs, d_tmpl.f_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
                k_ccd_vf<<<grid2d(n_envs, d_tmpl.num_surf_verts), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
            }
            if(d_tmpl.e_bvh_leaf_num > 0)
            {
                k_bvh_refit_leaves<false, true>
                    <<<grid2d(n_envs, d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs, 1.0);
                k_bvh_refit_internal<false>
                    <<<grid2d(n_envs, d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
                k_ccd_ee<<<grid2d(n_envs, d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
            }
        }
        k_ccd_narrow_and_ground_chunks<<<dim3((n_envs + 31) / 32, 16), dim3(32, 8)>>>(
            d_tmpl, d_ws, d_envs, n_envs);
        k_ccd_finalize_alpha<<<(n_envs + 127) / 128, 128>>>(d_ws, d_envs, n_envs);
    }

    void assemble_colored_non_contact(const int* d_envs, int n_envs, bool grad_only_to_cgr, bool include_cloth)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return;

        k_assemble_kinetic_and_abd_shape<<<grid2d(n_envs, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
            d_tmpl, d_ws, d_envs, n_envs, grad_only_to_cgr);

        for(size_t c = 0; c + 1 < tet_color_offsets.size(); ++c)
        {
            const int cb = tet_color_offsets[c], ce = tet_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_fem_tets_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, cb, ce, grad_only_to_cgr);
        }
        if(include_cloth)
        {
            for(size_t c = 0; c + 1 < tri_color_offsets.size(); ++c)
            {
                const int cb = tri_color_offsets[c], ce = tri_color_offsets[c + 1];
                if(ce > cb)
                    k_assemble_cloth_tris_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_envs, n_envs, cb, ce, grad_only_to_cgr);
            }
            for(size_t c = 0; c + 1 < hinge_color_offsets.size(); ++c)
            {
                const int cb = hinge_color_offsets[c], ce = hinge_color_offsets[c + 1];
                if(ce > cb)
                    k_assemble_cloth_hinges_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_envs, n_envs, cb, ce, grad_only_to_cgr);
            }
        }
        for(size_t c = 0; c + 1 < joint_color_offsets.size(); ++c)
        {
            const int cb = joint_color_offsets[c], ce = joint_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 0, cb, ce, grad_only_to_cgr);
        }
        for(size_t c = 0; c + 1 < rev_color_offsets.size(); ++c)
        {
            const int cb = rev_color_offsets[c], ce = rev_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 1, cb, ce, grad_only_to_cgr);
        }
        for(size_t c = 0; c + 1 < pris_j_color_offsets.size(); ++c)
        {
            const int cb = pris_j_color_offsets[c], ce = pris_j_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 2, cb, ce, grad_only_to_cgr);
        }
        for(size_t c = 0; c + 1 < pris_d_color_offsets.size(); ++c)
        {
            const int cb = pris_d_color_offsets[c], ce = pris_d_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 3, cb, ce, grad_only_to_cgr);
        }
    }

    // Check overflow_mask for envs; if any world overflowed, rollback ONLY overflowing worlds
    // to their step-start snapshot, double the required contact buffer capacity, and return true!
    bool check_and_handle_overflow(const std::vector<int>& host_envs, uint64_t& rollback_counter)
    {
        using namespace batched_detail;
        if(host_envs.empty()) return false;

        std::vector<int> h_ovf(d_ws.B_stride, 0);
        CUDA_SAFE_CALL(cudaMemcpy(h_ovf.data(), d_ws.overflow_mask,
                                  d_ws.B * sizeof(int), cudaMemcpyDeviceToHost));

        int              union_mask = 0;
        std::vector<int> rb_envs;
        for(int e : host_envs)
        {
            if(h_ovf[e] != 0)
            {
                union_mask |= h_ovf[e];
                rb_envs.push_back(e);
            }
        }
        if(rb_envs.empty()) return false;

        rollback_counter += rb_envs.size();
        CUDA_SAFE_CALL(cudaMemcpy(d_ws.ls_envs, rb_envs.data(),
                                  rb_envs.size() * sizeof(int), cudaMemcpyHostToDevice));
        k_rollback_overflow_worlds<<<(static_cast<int>(rb_envs.size()) + 31) / 32, dim3(32, 8)>>>(
            d_tmpl, d_ws, d_ws.ls_envs, static_cast<int>(rb_envs.size()));

        grow_contact_buffers_preserving_friction((union_mask & 1) != 0,
                                                 (union_mask & 2) != 0,
                                                 (union_mask & 4) != 0);
        return true;
    }

    // Initialize worlds starting a new timestep (snapshot + drive slew + x_tilde + initKappa + lagged friction)
    void initialize_step_start_worlds(const std::vector<int>& init_envs, uint64_t& rollback_counter)
    {
        using namespace batched_detail;
        if(init_envs.empty()) return;

        while(true)
        {
            const int n_init = static_cast<int>(init_envs.size());
            CUDA_SAFE_CALL(cudaMemcpy(d_ws.ls_envs, init_envs.data(),
                                      n_init * sizeof(int), cudaMemcpyHostToDevice));

            k_step_init_snapshot_ctrl_tilde<<<(n_init + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init);
            k_reconstruct_x_all<<<grid2d(n_init, d_tmpl.num_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init, true);

            run_dcd_and_sort(d_ws.ls_envs, n_init);
            if(check_and_handle_overflow(init_envs, rollback_counter))
                continue;

            // Per-world initKappa (g_E in cg_r, unit-kappa g_c in cg_z)
            assemble_colored_non_contact(d_ws.ls_envs, n_init, true, false);
            k_zero_y_all<<<grid2d(n_init, d_tmpl.num_verts * 3), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init);
            k_compute_barrier_lowrank<<<grid2d(n_init, d_ws.dcd_cap), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init, 1.0, true);
            k_scatter_contacts_deterministic<<<(n_init + 31) / 32, 32>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init, 1.0, true);
            k_pullback_contact_rhs<<<grid2d(n_init, std::max(d_tmpl.abd_body_num, d_tmpl.fem_vert_num)), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init, true);
            k_init_kappa_reduce<<<(n_init + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init);

            // Freeze lagged friction contacts & weights from canonically sorted step-start contacts
            k_build_friction_sets<<<grid2d(n_init, std::max(d_ws.dcd_cap, d_tmpl.num_surf_verts)), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.ls_envs, n_init);
            break;
        }
    }

    uint64_t solve_batched_pcg(const int* d_envs, int n_envs)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return 0;

        // 1. Invert 3-level 48x48 MAS blocks + 12x12 ABD Cholesky preconditioner blocks
        if(d_tmpl.num_l0_clusters > 0)
        {
            k_batched_mas_sweep48_invert<0><<<dim3(n_envs, d_tmpl.num_l0_clusters), 96>>>(
                d_tmpl, d_ws, d_envs, n_envs);
            if(d_tmpl.enable_multilevel_mas && d_tmpl.num_l1_clusters > 0)
            {
                k_batched_mas_sweep48_invert<1><<<dim3(n_envs, d_tmpl.num_l1_clusters), 96>>>(
                    d_tmpl, d_ws, d_envs, n_envs);
                if(d_tmpl.num_l2_clusters > 0)
                {
                    k_batched_mas_sweep48_invert<2><<<dim3(n_envs, d_tmpl.num_l2_clusters), 96>>>(
                        d_tmpl, d_ws, d_envs, n_envs);
                }
            }
        }
        if(d_tmpl.abd_body_num > 0)
        {
            k_batched_abd_precond_invert<<<grid2d(n_envs, d_tmpl.abd_body_num), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_envs, n_envs);
        }

        // 2. Zero-spill cooperative preconditioner & 16-chunk SM-saturating PCG loop
        const int  gx32   = std::max(1, (n_envs + 31) / 32);
        const int  gx128  = std::max(1, (n_envs + 127) / 128);
        const dim3 g_dofs = grid2d(n_envs, d_tmpl.total_dofs);
        const dim3 g_spmv = grid2d(n_envs, std::max(12 * d_tmpl.abd_body_num, d_tmpl.fem_vert_num));
        const dim3 g_blks = grid2d(n_envs, 12 * d_tmpl.abd_body_num + d_tmpl.fem_vert_num);

        auto launch_preconditioner = [&](bool is_init) {
            if(d_tmpl.abd_body_num > 0)
            {
                if(d_tmpl.abd_bsr_nnz > d_tmpl.abd_body_num)
                {
                    k_pcg_apply_abd_sbsgs<<<gx32, dim3(32, 12)>>>(d_tmpl, d_ws, d_envs, n_envs, is_init);
                }
                else
                {
                    k_pcg_apply_abd_diag<<<grid2d(n_envs, d_tmpl.abd_body_num), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_envs, n_envs, is_init);
                }
            }
            if(d_tmpl.num_l0_clusters > 0)
            {
                k_pcg_precond_l0_and_restrict<<<dim3(gx32, d_tmpl.num_l0_clusters), dim3(32, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, is_init);
                if(d_tmpl.enable_multilevel_mas && d_tmpl.num_l1_clusters > 0)
                {
                    k_pcg_coarse_l1_solve<<<dim3(gx32, d_tmpl.num_l1_clusters), dim3(32, 16)>>>(
                        d_tmpl, d_ws, d_envs, n_envs, is_init);
                    if(d_tmpl.num_l2_clusters > 0)
                    {
                        k_pcg_coarse_l2_solve<<<dim3(gx32, d_tmpl.num_l2_clusters), dim3(32, 16)>>>(
                            d_tmpl, d_ws, d_envs, n_envs, is_init);
                    }
                    k_pcg_prolong_coarse_mas<<<grid2d(n_envs, d_tmpl.fem_vert_num), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_envs, n_envs, is_init);
                }
            }
        };

        CUDA_SAFE_CALL(cudaMemsetAsync(w_pcg_active_flag.ptr, 0, sizeof(int)));
        launch_preconditioner(true);
        k_pcg_dot_chunks<<<dim3(gx32, 16), dim3(32, 8)>>>(
            d_tmpl, d_ws, d_ws.cg_r, d_ws.cg_z, d_envs, n_envs, true);
        k_pcg_rz_finalize<<<gx128, 128>>>(
            d_tmpl, d_ws, d_envs, n_envs, true, w_pcg_active_flag.ptr);
        k_pcg_update_p<<<g_dofs, dim3(32, 8)>>>(
            d_tmpl, d_ws, d_envs, n_envs, true);

        int h_any = 0;
        CUDA_SAFE_CALL(cudaMemcpy(&h_any, w_pcg_active_flag.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        if(!h_any) return 0;

        // 3. Matrix-free Hybrid Segmented PCG iterations (host sync only every pcg_check_interval)
        const int check_int = std::max(1, cfg.pcg_check_interval);
        uint64_t  pcg_iters = 0;
        for(int it = 0; it < d_tmpl.pcg_max_iters; ++it)
        {
            k_pcg_bsr_spmv_and_lift<<<g_spmv, dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
            k_pcg_lowrank_dots<<<grid2d(n_envs, d_ws.lr_cap), dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);
            k_pcg_lowrank_gather_pullback<<<g_blks, dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);

            k_pcg_dot_chunks<<<dim3(gx32, 16), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.cg_p, d_ws.cg_Ap, d_envs, n_envs, false);
            k_pcg_pAp_finalize<<<gx128, 128>>>(d_ws, d_envs, n_envs);
            k_pcg_update_xr<<<g_dofs, dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_envs);

            ++pcg_iters;
            const bool do_check = ((it + 1) % check_int == 0) || (it + 1 == d_tmpl.pcg_max_iters);
            if(do_check)
                CUDA_SAFE_CALL(cudaMemsetAsync(w_pcg_active_flag.ptr, 0, sizeof(int)));

            launch_preconditioner(false);
            k_pcg_dot_chunks<<<dim3(gx32, 16), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.cg_r, d_ws.cg_z, d_envs, n_envs, false);
            k_pcg_rz_finalize<<<gx128, 128>>>(
                d_tmpl, d_ws, d_envs, n_envs, false, do_check ? w_pcg_active_flag.ptr : nullptr);
            k_pcg_update_p<<<g_dofs, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_envs, n_envs, false);

            if(do_check)
            {
                h_any = 0;
                CUDA_SAFE_CALL(cudaMemcpy(&h_any, w_pcg_active_flag.ptr, sizeof(int), cudaMemcpyDeviceToHost));
                if(!h_any) break;
            }
        }
        return pcg_iters;
    }

    void execute_window(int window_steps, const std::string& sched)
    {
        using namespace batched_detail;
        if(window_steps <= 0) return;

        CUDA_SAFE_CALL(cudaSetDevice(cfg.cuda_device));
        const bool is_lockstep = (sched == "lockstep");
        const int  B           = d_ws.B;

        const auto t_start = std::chrono::high_resolution_clock::now();

        // Reset per-window step counters & status for all non-quarantined worlds
        std::vector<int> h_quar(B, 0);
        CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), d_ws.quarantined, B * sizeof(int), cudaMemcpyDeviceToHost));

        std::vector<int> h_step_k(B, 0);
        std::vector<int> h_need_init(B, 0);
        std::vector<int> h_status(B, 0);
        std::vector<int> h_tot_newton(B, 0);
        std::vector<int> h_done_now(B, 0);

        for(int e = 0; e < B; ++e)
        {
            if(h_quar[e])
            {
                h_step_k[e]    = window_steps;
                h_need_init[e] = 0;
                h_status[e]    = 3;
            }
            else
            {
                h_step_k[e]    = 0;
                h_need_init[e] = 1;
                h_status[e]    = 0;
            }
        }
        CUDA_SAFE_CALL(cudaMemcpy(d_ws.step_k, h_step_k.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(d_ws.need_step_init, h_need_init.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(d_ws.status, h_status.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(d_ws.total_newton_iters, h_tot_newton.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(d_ws.step_done_now, h_done_now.data(), B * sizeof(int), cudaMemcpyHostToDevice));

        uint64_t total_newton_rounds     = 0;
        uint64_t total_active_env_newton = 0;
        uint64_t total_pcg_iters         = 0;
        uint64_t overflow_rollbacks      = 0;

        int lockstep_target_k = 0;

        while(true)
        {
            CUDA_SAFE_CALL(cudaMemcpy(h_step_k.data(), d_ws.step_k, B * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(h_need_init.data(), d_ws.need_step_init, B * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), d_ws.quarantined, B * sizeof(int), cudaMemcpyDeviceToHost));

            if(is_lockstep)
            {
                while(lockstep_target_k < window_steps)
                {
                    bool any_at_k = false;
                    for(int e = 0; e < B; ++e)
                        if(!h_quar[e] && h_step_k[e] == lockstep_target_k)
                            any_at_k = true;
                    if(any_at_k) break;
                    ++lockstep_target_k;
                }
                if(lockstep_target_k >= window_steps) break;
            }

            std::vector<int> active;
            std::vector<int> to_init;
            active.reserve(B);
            to_init.reserve(B);

            for(int e = 0; e < B; ++e)
            {
                if(h_quar[e]) continue;
                if(is_lockstep)
                {
                    if(h_step_k[e] == lockstep_target_k)
                    {
                        active.push_back(e);
                        if(h_need_init[e]) to_init.push_back(e);
                    }
                }
                else
                {
                    if(h_step_k[e] < window_steps)
                    {
                        active.push_back(e);
                        if(h_need_init[e]) to_init.push_back(e);
                    }
                }
            }
            if(active.empty()) break;

            // Pre-quarantine any worlds with externally injected NaN/Inf states
            const int n_pre = static_cast<int>(active.size());
            CUDA_SAFE_CALL(cudaMemcpy(d_ws.active_envs, active.data(), n_pre * sizeof(int), cudaMemcpyHostToDevice));
            k_quarantine_nonfinite_worlds<<<(n_pre + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_pre);
            CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), d_ws.quarantined, B * sizeof(int), cudaMemcpyDeviceToHost));

            active.erase(std::remove_if(active.begin(), active.end(),
                                        [&](int e) { return h_quar[e] != 0; }),
                         active.end());
            to_init.erase(std::remove_if(to_init.begin(), to_init.end(),
                                         [&](int e) { return h_quar[e] != 0; }),
                          to_init.end());
            if(active.empty()) continue;

            // 1. Step-start initialization for newly refilled worlds (or step k in lockstep)
            if(!to_init.empty())
                initialize_step_start_worlds(to_init, overflow_rollbacks);

            const int n_act = static_cast<int>(active.size());
            CUDA_SAFE_CALL(cudaMemcpy(d_ws.active_envs, active.data(), n_act * sizeof(int), cudaMemcpyHostToDevice));

            // 2. Reconstruct x_all & run isolated per-world DCD + canonical contact sort
            k_reconstruct_x_all<<<grid2d(n_act, d_tmpl.num_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act, false);
            run_dcd_and_sort(d_ws.active_envs, n_act);
            if(check_and_handle_overflow(active, overflow_rollbacks))
                continue;

            // 3. Assemble fixed-topology colored BSR + low-rank contact slots + deterministic RHS
            const size_t zero_span = std::max(
                std::max(static_cast<size_t>(d_tmpl.fem_bsr_nnz) * 9,
                         static_cast<size_t>(d_tmpl.abd_bsr_nnz) * 144),
                std::max(static_cast<size_t>(d_tmpl.num_verts) * 3,
                         static_cast<size_t>(d_tmpl.total_dofs)));
            k_zero_linear_system<<<grid2d(n_act, static_cast<int>(std::min<size_t>(zero_span, 65536))), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);

            assemble_colored_non_contact(d_ws.active_envs, n_act, false, true);

            k_compute_barrier_lowrank<<<grid2d(n_act, d_ws.dcd_cap), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act, -1.0, false);
            if(check_and_handle_overflow(active, overflow_rollbacks))
                continue;

            if(d_tmpl.friction_rate > 0.0)
            {
                k_compute_friction_lowrank<<<grid2d(n_act, d_ws.dcd_cap), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.active_envs, n_act);
            }
            if(d_tmpl.abd_body_num > 0)
            {
                k_precompute_abd_lowrank_w<<<grid2d(n_act, d_ws.lr_cap), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.active_envs, n_act);
            }
            k_build_lowrank_block_csr<<<(n_act + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);
            k_scatter_contacts_deterministic<<<(n_act + 31) / 32, 32>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act, -1.0, false);
            k_accumulate_lowrank_contact_diag<<<grid2d(n_act, 144 * d_tmpl.abd_body_num + d_tmpl.fem_vert_num), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);
            k_pullback_contact_rhs<<<grid2d(n_act, std::max(d_tmpl.abd_body_num, d_tmpl.fem_vert_num)), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act, false);

            // 4. Solve matrix-free hybrid segmented PCG across active worlds
            ++total_newton_rounds;
            total_active_env_newton += static_cast<uint64_t>(n_act);
            total_pcg_iters += solve_batched_pcg(d_ws.active_envs, n_act);

            // 5. Scan PCG direction for NaN/Inf & check Newton max_move convergence
            k_scan_dir_and_max_move<<<(n_act + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);

            CUDA_SAFE_CALL(cudaMemcpy(h_done_now.data(), d_ws.step_done_now, B * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), d_ws.quarantined, B * sizeof(int), cudaMemcpyDeviceToHost));

            std::vector<int> done_envs;
            std::vector<int> ls_envs;
            done_envs.reserve(n_act);
            ls_envs.reserve(n_act);
            for(int e : active)
            {
                if(h_quar[e]) continue;
                if(h_done_now[e]) done_envs.push_back(e);
                else              ls_envs.push_back(e);
            }

            // 6. CCD + Backtracking Line Search for non-converged worlds
            if(!ls_envs.empty())
            {
                const int n_ls0 = static_cast<int>(ls_envs.size());
                CUDA_SAFE_CALL(cudaMemcpy(d_ws.ls_envs, ls_envs.data(), n_ls0 * sizeof(int), cudaMemcpyHostToDevice));

                // Evaluate E0 at current iterate for worlds without cached E0
                k_eval_total_energy<<<(n_ls0 + 31) / 32, dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.ls_envs, n_ls0, false);
                k_snapshot_ls_temp<<<grid2d(n_ls0, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.ls_envs, n_ls0);

                // Swept broad-phase + exact FP64 ACCD & ground upper bound alpha[e]
                run_swept_ccd(d_ws.ls_envs, n_ls0);
                if(check_and_handle_overflow(ls_envs, overflow_rollbacks))
                {
                    // Commit any worlds that already converged before re-entering the round
                    if(!done_envs.empty())
                    {
                        const int nd = static_cast<int>(done_envs.size());
                        CUDA_SAFE_CALL(cudaMemcpy(d_ws.ls_envs, done_envs.data(), nd * sizeof(int), cudaMemcpyHostToDevice));
                        k_commit_finished_steps<<<grid2d(nd, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                            d_tmpl, d_ws, d_ws.ls_envs, nd, window_steps);
                    }
                    continue;
                }

                CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), d_ws.quarantined, B * sizeof(int), cudaMemcpyDeviceToHost));
                std::vector<int> rem_ls;
                rem_ls.reserve(n_ls0);
                for(int e : ls_envs)
                    if(!h_quar[e]) rem_ls.push_back(e);

                std::vector<int> h_accept(B, 0);
                bool             ls_overflowed = false;

                for(int ls_it = 0; ls_it < d_tmpl.line_search_max_iter && !rem_ls.empty(); ++ls_it)
                {
                    const int n_rem = static_cast<int>(rem_ls.size());
                    CUDA_SAFE_CALL(cudaMemcpy(d_ws.ls_envs, rem_ls.data(), n_rem * sizeof(int), cudaMemcpyHostToDevice));

                    k_apply_trial_step<<<grid2d(n_rem, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem);
                    run_dcd_and_sort(d_ws.ls_envs, n_rem);

                    if(check_and_handle_overflow(rem_ls, overflow_rollbacks))
                    {
                        // Remove rolled-back worlds from rem_ls; surviving worlds continue backtracking cleanly!
                        std::vector<int> h_need(B, 0);
                        CUDA_SAFE_CALL(cudaMemcpy(h_need.data(), d_ws.need_step_init, B * sizeof(int), cudaMemcpyDeviceToHost));
                        rem_ls.erase(std::remove_if(rem_ls.begin(), rem_ls.end(),
                                                    [&](int e) { return h_need[e] != 0; }),
                                     rem_ls.end());
                        if(rem_ls.empty()) { ls_overflowed = true; break; }
                        --ls_it;
                        continue;
                    }

                    k_eval_total_energy<<<(n_rem + 31) / 32, dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem, true);
                    k_ls_check_and_halve<<<(n_rem + 127) / 128, 128>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem);

                    CUDA_SAFE_CALL(cudaMemcpy(h_accept.data(), d_ws.ls_accept, B * sizeof(int), cudaMemcpyDeviceToHost));
                    rem_ls.erase(std::remove_if(rem_ls.begin(), rem_ls.end(),
                                                [&](int e) { return h_accept[e] != 0; }),
                                 rem_ls.end());
                }

                // Revert any worlds that exhausted line_search_max_iter back to feasible (fem_x_temp, abd_q_temp)
                if(!ls_overflowed && !rem_ls.empty())
                {
                    const int n_ex = static_cast<int>(rem_ls.size());
                    CUDA_SAFE_CALL(cudaMemcpy(d_ws.ls_envs, rem_ls.data(), n_ex * sizeof(int), cudaMemcpyHostToDevice));
                    k_revert_to_ls_temp<<<grid2d(n_ex, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_ex);
                }

                // Collect any worlds that hit newton_iter_cap (or ls cap) after line search
                CUDA_SAFE_CALL(cudaMemcpy(h_done_now.data(), d_ws.step_done_now, B * sizeof(int), cudaMemcpyDeviceToHost));
                done_envs.clear();
                for(int e : active)
                    if(!h_quar[e] && h_done_now[e])
                        done_envs.push_back(e);
            }

            // 7. Commit all worlds that completed their current timestep in this round
            if(!done_envs.empty())
            {
                const int nd = static_cast<int>(done_envs.size());
                CUDA_SAFE_CALL(cudaMemcpy(d_ws.ls_envs, done_envs.data(), nd * sizeof(int), cudaMemcpyHostToDevice));
                k_commit_finished_steps<<<grid2d(nd, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.ls_envs, nd, window_steps);
            }
        }

        // Ensure x_all reflects final committed positions for all worlds
        std::vector<int> all_envs(B);
        std::iota(all_envs.begin(), all_envs.end(), 0);
        CUDA_SAFE_CALL(cudaMemcpy(d_ws.active_envs, all_envs.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), d_ws.quarantined, B * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> healthy_envs;
        healthy_envs.reserve(B);
        for(int e = 0; e < B; ++e)
            if(!h_quar[e]) healthy_envs.push_back(e);
        if(!healthy_envs.empty())
        {
            const int nh = static_cast<int>(healthy_envs.size());
            CUDA_SAFE_CALL(cudaMemcpy(d_ws.active_envs, healthy_envs.data(), nh * sizeof(int), cudaMemcpyHostToDevice));
            k_reconstruct_x_all<<<grid2d(nh, d_tmpl.num_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, nh, true);
        }

        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        const auto   t_end   = std::chrono::high_resolution_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        CUDA_SAFE_CALL(cudaMemcpy(h_step_k.data(), d_ws.step_k, B * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(h_tot_newton.data(), d_ws.total_newton_iters, B * sizeof(int), cudaMemcpyDeviceToHost));

        uint64_t completed_steps = 0;
        uint64_t sum_newton      = 0;
        int      n_quar          = 0;
        for(int e = 0; e < B; ++e)
        {
            if(h_quar[e]) ++n_quar;
            else
            {
                completed_steps += static_cast<uint64_t>(std::max(0, h_step_k[e]));
                sum_newton += static_cast<uint64_t>(std::max(0, h_tot_newton[e]));
            }
        }

        stats.num_envs                = B;
        stats.window_steps            = window_steps;
        stats.total_env_steps         = completed_steps;
        stats.total_newton_rounds     = total_newton_rounds;
        stats.total_active_env_newton = total_active_env_newton;
        stats.total_pcg_iters         = total_pcg_iters;
        stats.overflow_rollbacks      = overflow_rollbacks;
        stats.quarantined_envs        = n_quar;
        stats.dcd_cap_per_env         = d_ws.dcd_cap;
        stats.ccd_cap_per_env         = d_ws.ccd_cap;
        stats.lr_cap_per_env          = d_ws.lr_cap;
        stats.wall_ms                 = wall_ms;
        stats.env_steps_per_sec       = (wall_ms > 0.0) ? (1000.0 * static_cast<double>(completed_steps) / wall_ms) : 0.0;
        stats.mean_newton_per_env_step =
            (completed_steps > 0) ? (static_cast<double>(sum_newton) / static_cast<double>(completed_steps)) : 0.0;
        const double ideal_rounds =
            (B - n_quar > 0) ? (static_cast<double>(total_active_env_newton) / static_cast<double>(B - n_quar)) : 1.0;
        stats.tail_inflation_rho =
            (ideal_rounds > 0.0) ? (static_cast<double>(total_newton_rounds) / ideal_rounds) : 1.0;
        stats.vram_bytes = vram_bytes;
    }
};

// ============================================================================
// Public BatchedSimEngine Implementation
// ============================================================================

BatchedSimEngine::BatchedSimEngine()
    : m_impl(std::make_unique<Impl>())
{
}

BatchedSimEngine::~BatchedSimEngine() = default;

void BatchedSimEngine::init_from_sim_engine(const SimEngine&     template_engine,
                                            const BatchedConfig& cfg)
{
    m_impl             = std::make_unique<Impl>();
    m_impl->cfg        = cfg;
    m_impl->vram_bytes = 0;

    CUDA_SAFE_CALL(cudaSetDevice(cfg.cuda_device));

    BatchedSceneTemplateHost h;
    extract_scene_template_from_sim_engine(template_engine, h);
    m_impl->build_device_template(h);
    m_impl->alloc_world_state();
    reset();
}

void BatchedSimEngine::reset()
{
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int B = m_impl->d_ws.B;
    batched_detail::k_reset_all_worlds<<<(B + 127) / 128, 128>>>(m_impl->d_tmpl, m_impl->d_ws);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
}

int BatchedSimEngine::num_envs() const { return m_impl->d_ws.B; }
int BatchedSimEngine::env_stride() const { return m_impl->d_ws.B_stride; }
int BatchedSimEngine::num_vertices() const { return m_impl->d_tmpl.num_verts; }
int BatchedSimEngine::num_fem_vertices() const { return m_impl->d_tmpl.fem_vert_num; }
int BatchedSimEngine::num_abd_bodies() const { return m_impl->d_tmpl.abd_body_num; }
int BatchedSimEngine::num_revolute_drives() const { return m_impl->d_tmpl.num_rev_drives; }
int BatchedSimEngine::num_prismatic_drives() const { return m_impl->d_tmpl.num_pris_drives; }
int BatchedSimEngine::num_total_drives() const
{
    return m_impl->d_tmpl.num_rev_drives + m_impl->d_tmpl.num_pris_drives;
}

void BatchedSimEngine::set_prismatic_joint_axes(int           prismatic_joint_idx,
                                                const double* world_axes_Bx3)
{
    const int npj = m_impl->d_tmpl.num_pris_joints;
    if(prismatic_joint_idx < 0 || prismatic_joint_idx >= npj)
        throw std::out_of_range("set_prismatic_joint_axes: prismatic_joint_idx out of range");

    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int    B  = m_impl->d_ws.B;
    const int    Bs = m_impl->d_ws.B_stride;
    const size_t total = static_cast<size_t>(npj) * Bs;

    std::vector<batched_detail::PrismaticAxisOverride> h_ov(total);
    if(m_impl->w_pris_axes_override.ptr)
    {
        CUDA_SAFE_CALL(cudaMemcpy(h_ov.data(), m_impl->w_pris_axes_override.ptr,
                                  total * sizeof(batched_detail::PrismaticAxisOverride),
                                  cudaMemcpyDeviceToHost));
    }
    else
    {
        for(int j = 0; j < npj; ++j)
        {
            const auto& pj = m_impl->host_tmpl.pris_joints[j];
            batched_detail::PrismaticAxisOverride def{};
            def.tp_bar = make_double3(pj.tp_bar.x(), pj.tp_bar.y(), pj.tp_bar.z());
            def.tq_bar = make_double3(pj.tq_bar.x(), pj.tq_bar.y(), pj.tq_bar.z());
            def.np_bar = make_double3(pj.np_bar.x(), pj.np_bar.y(), pj.np_bar.z());
            def.nq_bar = make_double3(pj.nq_bar.x(), pj.nq_bar.y(), pj.nq_bar.z());
            def.bp_bar = make_double3(pj.bp_bar.x(), pj.bp_bar.y(), pj.bp_bar.z());
            def.bq_bar = make_double3(pj.bq_bar.x(), pj.bq_bar.y(), pj.bq_bar.z());
            for(int e = 0; e < Bs; ++e)
                h_ov[batched_detail::bidx(j, e, Bs)] = def;
        }
    }

    const auto& pj = m_impl->host_tmpl.pris_joints[prismatic_joint_idx];
    const Matrix3x3 Ap0 = extract_A(m_impl->host_tmpl.abd_init_q[pj.parent_body_id]);
    const Matrix3x3 Aq0 = extract_A(m_impl->host_tmpl.abd_init_q[pj.child_body_id]);
    const Matrix3x3 Ap0_inv = Ap0.inverse();
    const Matrix3x3 Aq0_inv = Aq0.inverse();

    for(int e = 0; e < B; ++e)
    {
        Vector3 ax(world_axes_Bx3[e * 3 + 0], world_axes_Bx3[e * 3 + 1], world_axes_Bx3[e * 3 + 2]);
        const double an = ax.norm();
        if(an > 1.0e-12) ax /= an;
        else             ax = Vector3(1.0, 0.0, 0.0);

        const Vector3 ref = (std::abs(ax.x()) < 0.9) ? Vector3(1.0, 0.0, 0.0) : Vector3(0.0, 1.0, 0.0);
        const Vector3 nw  = ax.cross(ref).normalized();
        const Vector3 bw  = ax.cross(nw).normalized();

        const Vector3 tp = Ap0_inv * ax;
        const Vector3 tq = Aq0_inv * ax;
        const Vector3 np = Ap0_inv * nw;
        const Vector3 nq = Aq0_inv * nw;
        const Vector3 bp = Ap0_inv * bw;
        const Vector3 bq = Aq0_inv * bw;

        auto& dst  = h_ov[batched_detail::bidx(prismatic_joint_idx, e, Bs)];
        dst.tp_bar = make_double3(tp.x(), tp.y(), tp.z());
        dst.tq_bar = make_double3(tq.x(), tq.y(), tq.z());
        dst.np_bar = make_double3(np.x(), np.y(), np.z());
        dst.nq_bar = make_double3(nq.x(), nq.y(), nq.z());
        dst.bp_bar = make_double3(bp.x(), bp.y(), bp.z());
        dst.bq_bar = make_double3(bq.x(), bq.y(), bq.z());
    }

    m_impl->w_pris_axes_override.upload(h_ov, m_impl->vram_bytes);
    m_impl->d_ws.pris_axes_override = m_impl->w_pris_axes_override.ptr;
}

void BatchedSimEngine::set_drive_targets(const double* targets_BxD)
{
    const int nd = num_total_drives();
    if(nd <= 0 || !targets_BxD) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));

    const int           B  = m_impl->d_ws.B;
    const int           Bs = m_impl->d_ws.B_stride;
    std::vector<double> interleaved(static_cast<size_t>(nd) * Bs, 0.0);
    for(int e = 0; e < B; ++e)
        for(int d = 0; d < nd; ++d)
            interleaved[batched_detail::bidx(d, e, Bs)] = targets_BxD[static_cast<size_t>(e) * nd + d];

    m_impl->w_ctrl_current.upload(interleaved, m_impl->vram_bytes);
    m_impl->d_ws.ctrl_current      = m_impl->w_ctrl_current.ptr;
    m_impl->d_ws.ctrl_window       = nullptr;
    m_impl->d_ws.ctrl_window_steps = 0;
}

void BatchedSimEngine::set_window_controls(const double* targets_KxBxD, int window_steps)
{
    const int nd = num_total_drives();
    if(nd <= 0 || window_steps <= 0 || !targets_KxBxD)
    {
        m_impl->d_ws.ctrl_window       = nullptr;
        m_impl->d_ws.ctrl_window_steps = 0;
        return;
    }
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));

    const int           B  = m_impl->d_ws.B;
    const int           Bs = m_impl->d_ws.B_stride;
    std::vector<double> interleaved(static_cast<size_t>(window_steps) * nd * Bs, 0.0);
    for(int k = 0; k < window_steps; ++k)
    {
        for(int e = 0; e < B; ++e)
        {
            for(int d = 0; d < nd; ++d)
            {
                const size_t src = (static_cast<size_t>(k) * B + e) * nd + d;
                const size_t dst = batched_detail::bidx(static_cast<size_t>(k) * nd + d, e, Bs);
                interleaved[dst] = targets_KxBxD[src];
            }
        }
    }
    m_impl->w_ctrl_window.upload(interleaved, m_impl->vram_bytes);
    m_impl->d_ws.ctrl_window       = m_impl->w_ctrl_window.ptr;
    m_impl->d_ws.ctrl_window_steps = window_steps;
}

void BatchedSimEngine::step()
{
    step_window(1, "lockstep");
}

void BatchedSimEngine::step_window(int window_steps, const std::string& schedule_override)
{
    const std::string sched = schedule_override.empty() ? m_impl->cfg.schedule : schedule_override;
    m_impl->execute_window(window_steps, sched);
}

void BatchedSimEngine::get_vertices_batch(double* out_BxVx3) const
{
    if(!out_BxVx3) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int    B     = m_impl->d_ws.B;
    const int    V     = m_impl->d_tmpl.num_verts;
    const size_t total = static_cast<size_t>(B) * V * 3;
    if(total == 0) return;

    if(m_impl->w_export_scratch.count < total)
        m_impl->w_export_scratch.alloc(total, m_impl->vram_bytes);

    batched_detail::k_export_vertices_batch<<<Impl::grid2d(B, V), dim3(32, 8)>>>(
        m_impl->d_tmpl, m_impl->d_ws, m_impl->t_vertex_metis_to_input.ptr, m_impl->w_export_scratch.ptr);
    CUDA_SAFE_CALL(cudaMemcpy(out_BxVx3, m_impl->w_export_scratch.ptr,
                              total * sizeof(double), cudaMemcpyDeviceToHost));
}

void BatchedSimEngine::get_env_vertices(int env_id, double* out_Vx3) const
{
    if(!out_Vx3) return;
    if(env_id < 0 || env_id >= m_impl->d_ws.B)
        throw std::out_of_range("get_env_vertices: env_id out of range");
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int    V     = m_impl->d_tmpl.num_verts;
    const size_t total = static_cast<size_t>(V) * 3;
    if(total == 0) return;

    if(m_impl->w_export_scratch.count < total)
        m_impl->w_export_scratch.alloc(total, m_impl->vram_bytes);

    batched_detail::k_export_single_env_vertices<<<(V + 127) / 128, 128>>>(
        m_impl->d_tmpl, m_impl->d_ws, env_id, m_impl->t_vertex_metis_to_input.ptr,
        m_impl->w_export_scratch.ptr);
    CUDA_SAFE_CALL(cudaMemcpy(out_Vx3, m_impl->w_export_scratch.ptr,
                              total * sizeof(double), cudaMemcpyDeviceToHost));
}

void BatchedSimEngine::set_env_vertices(int env_id, const double* in_Vx3)
{
    if(!in_Vx3) return;
    if(env_id < 0 || env_id >= m_impl->d_ws.B)
        throw std::out_of_range("set_env_vertices: env_id out of range");
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int    V     = m_impl->d_tmpl.num_verts;
    const size_t total = static_cast<size_t>(V) * 3;
    if(total == 0) return;

    if(m_impl->w_export_scratch.count < total)
        m_impl->w_export_scratch.alloc(total, m_impl->vram_bytes);

    CUDA_SAFE_CALL(cudaMemcpy(m_impl->w_export_scratch.ptr, in_Vx3,
                              total * sizeof(double), cudaMemcpyHostToDevice));
    batched_detail::k_import_single_env_vertices<<<(V + 127) / 128, 128>>>(
        m_impl->d_tmpl, m_impl->d_ws, env_id, m_impl->t_vertex_metis_to_input.ptr,
        m_impl->w_export_scratch.ptr);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
}

void BatchedSimEngine::get_abd_q_batch(double* out_BxAbdx12) const
{
    if(!out_BxAbdx12) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int    B     = m_impl->d_ws.B;
    const int    nb    = m_impl->d_tmpl.abd_body_num;
    const size_t total = static_cast<size_t>(B) * nb * 12;
    if(total == 0) return;

    if(m_impl->w_export_scratch.count < total)
        m_impl->w_export_scratch.alloc(total, m_impl->vram_bytes);

    batched_detail::k_export_abd_q_batch<<<Impl::grid2d(B, nb), dim3(32, 8)>>>(
        m_impl->d_tmpl, m_impl->d_ws, m_impl->w_export_scratch.ptr);
    CUDA_SAFE_CALL(cudaMemcpy(out_BxAbdx12, m_impl->w_export_scratch.ptr,
                              total * sizeof(double), cudaMemcpyDeviceToHost));
}

void BatchedSimEngine::set_env_abd_q(int env_id, const double* in_Abdx12)
{
    if(!in_Abdx12) return;
    if(env_id < 0 || env_id >= m_impl->d_ws.B)
        throw std::out_of_range("set_env_abd_q: env_id out of range");
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int    nb    = m_impl->d_tmpl.abd_body_num;
    const size_t total = static_cast<size_t>(nb) * 12;
    if(total == 0) return;

    if(m_impl->w_export_scratch.count < total)
        m_impl->w_export_scratch.alloc(total, m_impl->vram_bytes);

    CUDA_SAFE_CALL(cudaMemcpy(m_impl->w_export_scratch.ptr, in_Abdx12,
                              total * sizeof(double), cudaMemcpyHostToDevice));
    batched_detail::k_import_single_env_abd_q<<<(nb + 127) / 128, 128>>>(
        m_impl->d_tmpl, m_impl->d_ws, env_id, m_impl->w_export_scratch.ptr);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
}

std::vector<int> BatchedSimEngine::get_env_status() const
{
    const int        B = m_impl->d_ws.B;
    std::vector<int> out(B, 0);
    if(B > 0)
        CUDA_SAFE_CALL(cudaMemcpy(out.data(), m_impl->d_ws.status,
                                  B * sizeof(int), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<int> BatchedSimEngine::get_env_steps_completed() const
{
    const int        B = m_impl->d_ws.B;
    std::vector<int> out(B, 0);
    if(B > 0)
        CUDA_SAFE_CALL(cudaMemcpy(out.data(), m_impl->d_ws.step_k,
                                  B * sizeof(int), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<int> BatchedSimEngine::get_env_newton_iters() const
{
    const int        B = m_impl->d_ws.B;
    std::vector<int> out(B, 0);
    if(B > 0)
        CUDA_SAFE_CALL(cudaMemcpy(out.data(), m_impl->d_ws.total_newton_iters,
                                  B * sizeof(int), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<double> BatchedSimEngine::compute_min_distance() const
{
    using namespace batched_detail;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int           B = m_impl->d_ws.B;
    std::vector<double> out(B, 1.0e30);
    if(B <= 0) return out;

    std::vector<int> h_quar(B, 0);
    CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), m_impl->d_ws.quarantined,
                              B * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> healthy;
    healthy.reserve(B);
    for(int e = 0; e < B; ++e)
    {
        if(h_quar[e]) out[e] = std::numeric_limits<double>::quiet_NaN();
        else          healthy.push_back(e);
    }
    if(healthy.empty()) return out;

    const int nh = static_cast<int>(healthy.size());
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->d_ws.active_envs, healthy.data(),
                              nh * sizeof(int), cudaMemcpyHostToDevice));
    k_reconstruct_x_all<<<Impl::grid2d(nh, m_impl->d_tmpl.num_verts), dim3(32, 8)>>>(
        m_impl->d_tmpl, m_impl->d_ws, m_impl->d_ws.active_envs, nh, false);

    if(!m_impl->d_tmpl.skip_all_collision)
    {
        if(m_impl->d_tmpl.f_bvh_leaf_num > 0)
        {
            k_bvh_refit_leaves<true, false>
                <<<Impl::grid2d(nh, m_impl->d_tmpl.f_bvh_leaf_num), dim3(32, 8)>>>(
                    m_impl->d_tmpl, m_impl->d_ws, m_impl->d_ws.active_envs, nh, 0.0);
            k_bvh_refit_internal<true>
                <<<Impl::grid2d(nh, m_impl->d_tmpl.f_bvh_leaf_num), dim3(32, 8)>>>(
                    m_impl->d_tmpl, m_impl->d_ws, m_impl->d_ws.active_envs, nh);
        }
        if(m_impl->d_tmpl.e_bvh_leaf_num > 0)
        {
            k_bvh_refit_leaves<false, false>
                <<<Impl::grid2d(nh, m_impl->d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(
                    m_impl->d_tmpl, m_impl->d_ws, m_impl->d_ws.active_envs, nh, 0.0);
            k_bvh_refit_internal<false>
                <<<Impl::grid2d(nh, m_impl->d_tmpl.e_bvh_leaf_num), dim3(32, 8)>>>(
                    m_impl->d_tmpl, m_impl->d_ws, m_impl->d_ws.active_envs, nh);
        }
    }

    if(m_impl->w_export_scratch.count < static_cast<size_t>(B))
        m_impl->w_export_scratch.alloc(static_cast<size_t>(B), m_impl->vram_bytes);
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->w_export_scratch.ptr, out.data(),
                              B * sizeof(double), cudaMemcpyHostToDevice));
    k_audit_min_distance<<<(nh + 31) / 32, dim3(32, 8)>>>(
        m_impl->d_tmpl, m_impl->d_ws, m_impl->d_ws.active_envs, nh, m_impl->w_export_scratch.ptr);
    CUDA_SAFE_CALL(cudaMemcpy(out.data(), m_impl->w_export_scratch.ptr,
                              B * sizeof(double), cudaMemcpyDeviceToHost));
    return out;
}

size_t BatchedSimEngine::vram_allocated_bytes() const
{
    return m_impl->vram_bytes;
}

const BatchedStepStats& BatchedSimEngine::last_stats() const
{
    return m_impl->stats;
}

}  // namespace gipc
