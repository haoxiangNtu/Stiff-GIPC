#include "batched/batched_ipc.h"
#include "batched/batched_template_host.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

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
#include "magnetics/magnetic_dipole_system.cuh"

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
struct MagBodyPairGroup
{
    int  pair_begin;
    int  pair_end;
    int  body_a;
    int  body_b;
    int4 bsr_slots;  // (aa, ab, ba, bb)
};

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
    double  cloth_mu;
    double  cloth_lambda;
    int     use_neohookean_shell;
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
    const double*  vert_mu;          // [num_verts], nullptr if global friction_rate
    const double*  vert_mu_gd;       // [num_verts], nullptr if global gd_friction_rate
    const int*     input_to_metis;   // [num_verts], inverse of vertex_metis_to_input

    // Volumetric FEM tets
    int                           num_fem_tets;
    const uint4*                  fem_tets;
    const __GEIGEN__::Matrix3x3d* fem_dm_inv;
    const double*                 fem_vol;
    const double*                 fem_len_rate;
    const double*                 fem_vol_rate;
    const int*                    tet_bsr_slots;  // [num_fem_tets * 16] -> FEM BSR block slot
    const int*                    tet_color_order;
    const int*                    tet_vert_row_ptr;     // [fem_vert_num + 1]
    const uint32_t*               tet_vert_ref;         // [(tid << 2) | corner_a]
    const int*                    tet_bsr_gather_ptr;   // [fem_bsr_nnz + 1]
    const uint32_t*               tet_bsr_gather_ref;   // [(tid << 5) | (ublk10 << 1) | trans]

    // Cloth triangles & hinges
    int                           num_tris;
    const uint3*                  tris;
    const __GEIGEN__::Matrix2x2d* tri_dm_inv;
    const double*                 tri_area;
    const int*                    tri_bsr_slots;  // [num_tris * 9]
    const int*                    tri_color_order;

    int                           num_hinges;
    int                           use_dihedral_bending;
    const uint2*                  tri_edges;
    const uint2*                  tri_edge_adj;
    const Eigen::Matrix4d*        quad_bending_Q;
    const double*                 hinge_rest_theta;
    const double*                 hinge_ds_weight;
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

    int        abd_is_forest;
    const int* abd_tree_order;     // [abd_body_num] leaves -> roots (fixed bodies at end)
    const int* abd_tree_parent;    // [abd_body_num] parent body id for abd_tree_order[idx], or -1
    const int* abd_tree_slot_bp;   // [abd_body_num] BSR slot (b, parent), or -1
    const int* abd_tree_slot_pb;   // [abd_body_num] BSR slot (parent, b), or -1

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

    // Variational multi-dipole permanent magnets
    double                         mag_scale;
    double                         mag_eps;
    double                         mag_r_on;
    double                         mag_r_off;
    int                            num_mag_dipoles;
    int                            num_mag_pairs;
    int                            num_mag_groups;
    const MagneticSubDipoleGPU*    mag_dipoles;
    const MagneticDipolePairGPU*   mag_pairs;
    const MagBodyPairGroup*        mag_groups;
    const int*                     mag_group_color_order;

    // Physical SI implicit PD + rotor armature drive parameters [num_rev_drives + num_pris_drives]
    int           use_physical_pd;
    const double* drive_kp;
    const double* drive_kd;
    const double* drive_armature;

    // ABD link reference frames for RL zero-copy pose/velocity views & FK reset [abd_body_num]
    const double3* abd_ref_xbar;   // material-frame point of link origin: A0^{-1}*(t_ref0 - p0)
    const double*  abd_ref_R0;     // [abd_body_num * 9] row-major load-time link rotation R_load
    const double*  abd_A0_inv;     // [abd_body_num * 9] row-major A0^{-1}
    const double3* abd_t_ref0;     // [abd_body_num] load-time link origin t_load in world frame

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

    // Per-world permanent magnet strength scale multiplier [B_stride] (RL domain randomization)
    double* env_magnet_scale;

    // Control targets: single-step [num_total_drives * B_stride] and window [window_cap * num_total_drives * B_stride]
    double* ctrl_current;
    double* ctrl_qd_target;
    double* ctrl_torque_bias;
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
    double* mas_l1_mat;        // [num_l1_clusters * 136 * 9 * B_stride]
    double* mas_l2_mat;        // [num_l2_clusters * 136 * 9 * B_stride]
    float*  mas_l1_r;          // [max(1, num_l0_clusters) * 3 * B_stride]
    float*  mas_l1_z;          // [max(1, num_l0_clusters) * 3 * B_stride]
    double* abd_precond_inv;   // [abd_body_num * 144 * B_stride]

    // Precomputed parallel FEM tet element scratch (nullptr if disabled)
    double* tet_elem_grad;     // [num_fem_tets * 12 * B_stride]
    double* tet_elem_hess;     // [num_fem_tets * 90 * B_stride]

    // 16-chunk multi-SM energy & max-move reduction scratch
    double* energy_part;       // [32 * B_stride] ([0..15]=esum, [16..31]=md2/max_move)
    int*    energy_inf;        // [16 * B_stride]

    // Solver & PCG vectors [total_dofs * B_stride] + 16-chunk reduction scratch
    double* rhs_grad;
    double* cg_x;
    double* cg_r;
    double* cg_z;
    double* cg_p;
    double* cg_Ap;
    double* cg_red_part;       // [16 * B_stride]

    // Optional FP32 mixed-precision PCG inner-loop buffers & CUDA Graph device count
    float*  fem_bsr_val_f32;     // [fem_bsr_nnz * 9 * B_stride]
    float*  abd_bsr_val_f32;     // [abd_bsr_nnz * 144 * B_stride]
    float*  abd_precond_inv_f32; // [abd_body_num * 144 * B_stride]
    float*  lr_u_f32;            // [lr_cap * 12 * B_stride]
    float*  lr_dot_f32;        // [lr_cap * B_stride]
    float*  lr_abd_w0_f32;     // [lr_cap * 12 * B_stride]
    float*  lr_abd_w1_f32;     // [lr_cap * 12 * B_stride]
    float*  cg_x_f32;          // [total_dofs * B_stride]
    float*  cg_r_f32;
    float*  cg_z_f32;
    float*  cg_p_f32;
    float*  cg_Ap_f32;
    double* cg_rr_part;        // [16 * B_stride] r.r chunks for SPD safeguard
    const int* d_n_pcg_envs;   // device-resident active PCG world count for CUDA Graph capture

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
    int*    any_overflow;   // [1] device/mapped atomic overflow flag
};

struct ArticulationFKStep
{
    int     child_body;
    int     parent_body;
    int     drive_idx;      // index in [0, num_rev_drives + num_pris_drives), -1 for fixed joint
    int     is_prismatic;   // 0 = revolute / fixed, 1 = prismatic
    double3 anchor_w0;      // rest-pose world joint anchor
    double3 axis_w0;        // rest-pose world unit joint axis
    double  init_offset;    // URDF/MJCF initial_angle_offset (0 for prismatic/fixed)
};

__device__ __forceinline__ bool has_surf_friction(const DeviceSceneTemplate& T)
{
    return (T.friction_rate > 0.0) || (T.vert_mu != nullptr);
}

__device__ __forceinline__ bool has_gd_friction(const DeviceSceneTemplate& T)
{
    return (T.gd_friction_rate > 0.0) || (T.vert_mu_gd != nullptr);
}

__device__ __forceinline__ double get_pair_mu(const DeviceSceneTemplate& T, const int4& M)
{
    if(!T.vert_mu) return T.friction_rate;
    const int va = (M.x >= 0) ? M.x : (-M.x - 1);
    const int vb = (M.x >= 0) ? M.z : M.y;
    const double ma = (va >= 0 && va < T.num_verts) ? T.vert_mu[va] : T.friction_rate;
    const double mb = (vb >= 0 && vb < T.num_verts) ? T.vert_mu[vb] : T.friction_rate;
    return (ma > 0.0 && mb > 0.0) ? sqrt(ma * mb) : 0.0;
}

__device__ __forceinline__ double get_vert_gd_mu(const DeviceSceneTemplate& T, uint32_t vid)
{
    if(!T.vert_mu_gd) return T.gd_friction_rate;
    return (static_cast<int>(vid) < T.num_verts) ? T.vert_mu_gd[vid] : T.gd_friction_rate;
}

__device__ __forceinline__ void eval_rev_angle_and_rate(const RevoluteDrivingGPUData& drv,
                                                        const Vector12&               q1,
                                                        const Vector12&               q2,
                                                        const Vector12&               qv1,
                                                        const Vector12&               qv2,
                                                        double&                       theta_rel,
                                                        double&                       theta_dot)
{
    const Matrix3x3 A1  = extract_A(q1);
    const Matrix3x3 A2  = extract_A(q2);
    const Matrix3x3 dA1 = extract_A(qv1);
    const Matrix3x3 dA2 = extract_A(qv2);

    const Vector3 p   = A1 * drv.p_bar;
    const Vector3 pN  = A1 * drv.pN_bar;
    const Vector3 q   = A2 * drv.q_bar;
    const Vector3 qN  = A2 * drv.qN_bar;
    const Vector3 dp  = dA1 * drv.p_bar;
    const Vector3 dpN = dA1 * drv.pN_bar;
    const Vector3 dq  = dA2 * drv.q_bar;
    const Vector3 dqN = dA2 * drv.qN_bar;

    const double c   = 0.5 * (p.dot(q) + pN.dot(qN));
    const double s   = 0.5 * (q.dot(pN) - qN.dot(p));
    const double dc  = 0.5 * (dp.dot(q) + p.dot(dq) + dpN.dot(qN) + pN.dot(dqN));
    const double ds  = 0.5 * (dq.dot(pN) + q.dot(dpN) - dqN.dot(p) - qN.dot(dp));
    const double r2  = fmax(c * c + s * s, 1.0e-24);
    theta_rel        = atan2(s, c);
    theta_dot        = (c * ds - s * dc) / r2;
}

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
    if(W.env_magnet_scale)
        W.env_magnet_scale[e] = T.mag_scale;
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
    const int  ai    = blockIdx.x * 32 + threadIdx.x;
    const bool valid = (ai < n_init);
    const int  e     = valid ? init_envs[ai] : 0;
    const int  ty    = threadIdx.y;
    const int  Bs    = W.B_stride;

    const double dt   = T.dt;
    const double dt2  = dt * dt;
    const double damp = (T.velocity_damping > 0.0) ? (1.0 - T.velocity_damping) : 1.0;

    if(valid)
    {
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
    }
    __syncthreads();

    // 3. Snapshot drives + slew/PD-update revolute/prismatic targets on ty == 0
    if(valid && ty == 0)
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

            double cmd_angle = 0.0;
            if(W.ctrl_window && k_step < W.ctrl_window_steps)
                cmd_angle = W.ctrl_window[bidx(static_cast<size_t>(k_step) * n_drives + i, e, Bs)];
            else if(W.ctrl_current)
                cmd_angle = W.ctrl_current[bidx(i, e, Bs)];

            constexpr double TWO_PI = 2.0 * 3.14159265358979323846;
            double           theta_prev = 0.0;

            if(T.use_physical_pd && T.drive_kp && T.drive_kd && T.drive_armature)
            {
                const Vector12 qv1 = ld_q12(W.abd_q_v, pid, e, Bs);
                const Vector12 qv2 = ld_q12(W.abd_q_v, cid, e, Bs);
                double         theta_dot_prev = 0.0;
                eval_rev_angle_and_rate(drv, q1, q2, qv1, qv2, theta_prev, theta_dot_prev);

                const double kp   = T.drive_kp[i];
                const double kd   = T.drive_kd[i];
                const double arm  = T.drive_armature[i];
                const double qd_t = W.ctrl_qd_target ? W.ctrl_qd_target[bidx(i, e, Bs)] : 0.0;
                const double tau  = W.ctrl_torque_bias ? W.ctrl_torque_bias[bidx(i, e, Bs)] : 0.0;

                const double desired = cmd_angle - drv.initial_angle_offset;
                double       err_kp  = desired - theta_prev;
                err_kp               = err_kp - TWO_PI * round(err_kp / TWO_PI);

                const double w_kp  = kp * dt2;
                const double w_kd  = kd * dt;
                const double K_eff = w_kp + w_kd + arm;

                if(K_eff > 1.0e-15)
                {
                    double eff_delta = (w_kp * err_kp + tau * dt2 + w_kd * (qd_t * dt)
                                        + arm * (theta_dot_prev * dt))
                                     / K_eff;
                    if(eff_delta > 1.35)  eff_delta = 1.35;
                    if(eff_delta < -1.35) eff_delta = -1.35;
                    W.rev_target_angle[bidx(i, e, Bs)] = theta_prev + eff_delta;
                    W.rev_stiffness[bidx(i, e, Bs)]    = K_eff;
                }
                else
                {
                    W.rev_target_angle[bidx(i, e, Bs)] = theta_prev;
                    W.rev_stiffness[bidx(i, e, Bs)]    = 0.0;
                }
            }
            else
            {
                const Matrix3x3 A1 = extract_A(q1);
                const Matrix3x3 A2 = extract_A(q2);
                const Vector3   p  = A1 * drv.p_bar;
                const Vector3   pN = A1 * drv.pN_bar;
                const Vector3   q  = A2 * drv.q_bar;
                const Vector3   qN = A2 * drv.qN_bar;
                const double    cos_prev = 0.5 * (p.dot(q) + pN.dot(qN));
                const double    sin_prev = 0.5 * (q.dot(pN) - qN.dot(p));
                theta_prev               = atan2(sin_prev, cos_prev);

                const double desired = cmd_angle - drv.initial_angle_offset;
                double       diff    = desired - theta_prev;
                diff                 = diff - TWO_PI * round(diff / TWO_PI);
                const double max_s   = T.max_revolute_step_per_frame;
                if(diff > max_s) diff = max_s;
                if(diff < -max_s) diff = -max_s;

                W.rev_target_angle[bidx(i, e, Bs)] = theta_prev + diff;
                const double msum = T.abd_scalar_mass[pid] + T.abd_scalar_mass[cid];
                W.rev_stiffness[bidx(i, e, Bs)] =
                    T.revolute_driving_strength_ratio * T.rev_ctrl_sr[i] * msum;
            }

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

            if(T.use_physical_pd && T.drive_kp && T.drive_kd && T.drive_armature)
            {
                const Vector12 qv1 = ld_q12(W.abd_q_v, pid, e, Bs);
                const Vector12 qv2 = ld_q12(W.abd_q_v, cid, e, Bs);
                const Vector3  dCp = ABDJacobi(drv.Cp_bar) * qv1;
                const Vector3  dCq = ABDJacobi(drv.Cq_bar) * qv2;
                const Vector3  dtq = extract_A(qv2) * drv.tq_bar;
                const double   d_dot_prev = (dCq - dCp).dot(tq) + (Cq - Cp).dot(dtq);

                const double kp    = T.drive_kp[d_slot];
                const double kd    = T.drive_kd[d_slot];
                const double arm   = T.drive_armature[d_slot];
                const double qd_t  = W.ctrl_qd_target ? W.ctrl_qd_target[bidx(d_slot, e, Bs)] : 0.0;
                const double fbias = W.ctrl_torque_bias ? W.ctrl_torque_bias[bidx(d_slot, e, Bs)] : 0.0;
                const double w_kp  = kp * dt2;
                const double w_kd  = kd * dt;
                const double K_eff = w_kp + w_kd + arm;
                if(K_eff > 1.0e-15)
                {
                    const double eff_delta = (w_kp * (cmd_dist - d_prev) + fbias * dt2
                                              + w_kd * (qd_t * dt) + arm * (d_dot_prev * dt))
                                           / K_eff;
                    W.pris_target_dist[bidx(i, e, Bs)] = d_prev + eff_delta;
                    W.pris_stiffness[bidx(i, e, Bs)]   = K_eff;
                }
                else
                {
                    W.pris_target_dist[bidx(i, e, Bs)] = d_prev;
                    W.pris_stiffness[bidx(i, e, Bs)]   = 0.0;
                }
            }
            else
            {
                double diff        = cmd_dist - d_prev;
                const double max_s = T.max_prismatic_step_per_frame;
                if(diff > max_s) diff = max_s;
                if(diff < -max_s) diff = -max_s;

                W.pris_target_dist[bidx(i, e, Bs)] = d_prev + diff;
                const double msum = T.abd_scalar_mass[pid] + T.abd_scalar_mass[cid];
                W.pris_stiffness[bidx(i, e, Bs)] =
                    T.prismatic_driving_strength_ratio * T.pris_ctrl_sr[i] * msum;
            }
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
    {
        atomicOr(&W.overflow_mask[e], 1);
        if(W.any_overflow) atomicOr(W.any_overflow, 1);
    }
}

__device__ __forceinline__ void emit_ccd_pair(DeviceWorldState& W, int e, const int4& pair)
{
    const int slot = atomicAdd(&W.ccd_count[e], 1);
    if(slot < W.ccd_cap)
        W.ccd_pairs[bidx(slot, e, W.B_stride)] = pair;
    else
    {
        atomicOr(&W.overflow_mask[e], 2);
        if(W.any_overflow) atomicOr(W.any_overflow, 2);
    }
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
    if((W.overflow_mask[e] & 1) != 0) return;
    const int    Bs = W.B_stride;
    const double Kp = W.kappa[e];

    const int n_dcd = W.dcd_count[e];
    const bool do_sf = has_surf_friction(T);
    const bool do_gf = has_gd_friction(T);
    if(threadIdx.y == 0)
    {
        W.fric_count[e]    = do_sf ? n_dcd : 0;
        W.fric_gd_count[e] = do_gf ? W.gp_count[e] : 0;
    }

    if(do_sf)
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

    if(do_gf)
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
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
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

__host__ __device__ __forceinline__ int tet_upper_blk10(int ii, int jj)
{
    return (ii == 0) ? jj : ((ii == 1) ? (3 + jj) : ((ii == 2) ? (5 + jj) : 9));
}

// Full-SM parallel evaluation of ALL volumetric SNK1 FEM tets in a single wave (STACK: 0!)
__global__ void k_eval_fem_tets_all(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          envs,
                                    int                 n_envs,
                                    bool                grad_only)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs || T.num_fem_tets <= 0) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int tid = blockIdx.y * blockDim.y + threadIdx.y;
        tid < T.num_fem_tets;
        tid += gridDim.y * blockDim.y)
    {
        const uint4    tet   = T.fem_tets[tid];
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

        const size_t gbase = static_cast<size_t>(tid) * 12;
#pragma unroll
        for(int a = 0; a < 4; ++a)
        {
#pragma unroll
            for(int d = 0; d < 3; ++d)
            {
                double acc = 0.0;
#pragma unroll
                for(int c = 0; c < 3; ++c)
                    acc += Dc[a][c] * pepf[3 * c + d];
                W.tet_elem_grad[bidx(gbase + a * 3 + d, e, Bs)] = sH * acc;
            }
        }

        if(grad_only) continue;

        Eigen::Matrix<double, 9, 9> Hq;
        __project_StabbleNHK_H_3D1_makePD(Hq, I3, lr, vr, F);

        const size_t hbase = static_cast<size_t>(tid) * 90;
        for(int ii = 0; ii < 4; ++ii)
        {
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
                const int    ub   = tet_upper_blk10(ii, jj);
                const size_t b_ij = hbase + static_cast<size_t>(ub) * 9;
                for(int d = 0; d < 3; ++d)
                    for(int ed = 0; ed < 3; ++ed)
                    {
                        double acc = 0.0;
                        for(int cp = 0; cp < 3; ++cp)
                            acc += G[cp][d][ed] * Dc[jj][cp];
                        W.tet_elem_hess[bidx(b_ij + d * 3 + ed, e, Bs)] = sH * acc;
                    }
            }
        }
    }
}

// Deterministic zero-atomic vertex gradient gather from tet_elem_grad (0-ULP C1!)
__global__ void k_gather_fem_tet_grad(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const int*          envs,
                                      int                 n_envs,
                                      bool                grad_only_to_cgr)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs || T.fem_vert_num <= 0) return;
    const int e       = envs[ai];
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;
    double*   g_dst   = grad_only_to_cgr ? W.cg_r : W.rhs_grad;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        if(T.boundary_type[T.fem_vert_offset + lv] != 0) continue;
        const int r_beg = T.tet_vert_row_ptr[lv];
        const int r_end = T.tet_vert_row_ptr[lv + 1];
        if(r_beg >= r_end) continue;

        double gx = g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)];
        double gy = g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)];
        double gz = g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)];
        for(int k = r_beg; k < r_end; ++k)
        {
            const uint32_t packed = T.tet_vert_ref[k];
            const size_t   base   = static_cast<size_t>(packed >> 2) * 12 + static_cast<size_t>(packed & 3u) * 3;
            gx += W.tet_elem_grad[bidx(base + 0, e, Bs)];
            gy += W.tet_elem_grad[bidx(base + 1, e, Bs)];
            gz += W.tet_elem_grad[bidx(base + 2, e, Bs)];
        }
        g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)] = gx;
        g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)] = gy;
        g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)] = gz;
    }
}

// Deterministic zero-atomic BSR block gather from tet_elem_hess (0-ULP C1!)
__global__ void k_gather_fem_tet_hess(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const int*          envs,
                                      int                 n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs || T.fem_bsr_nnz <= 0) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int s = blockIdx.y * blockDim.y + threadIdx.y;
        s < T.fem_bsr_nnz;
        s += gridDim.y * blockDim.y)
    {
        const int r_beg = T.tet_bsr_gather_ptr[s];
        const int r_end = T.tet_bsr_gather_ptr[s + 1];
        if(r_beg >= r_end) continue;

        const size_t sbase = static_cast<size_t>(s) * 9;
        double b0 = W.fem_bsr_val[bidx(sbase + 0, e, Bs)];
        double b1 = W.fem_bsr_val[bidx(sbase + 1, e, Bs)];
        double b2 = W.fem_bsr_val[bidx(sbase + 2, e, Bs)];
        double b3 = W.fem_bsr_val[bidx(sbase + 3, e, Bs)];
        double b4 = W.fem_bsr_val[bidx(sbase + 4, e, Bs)];
        double b5 = W.fem_bsr_val[bidx(sbase + 5, e, Bs)];
        double b6 = W.fem_bsr_val[bidx(sbase + 6, e, Bs)];
        double b7 = W.fem_bsr_val[bidx(sbase + 7, e, Bs)];
        double b8 = W.fem_bsr_val[bidx(sbase + 8, e, Bs)];
        for(int k = r_beg; k < r_end; ++k)
        {
            const uint32_t packed = T.tet_bsr_gather_ref[k];
            const uint32_t tid    = packed >> 5;
            const uint32_t ub     = (packed >> 1) & 15u;
            const bool     trans  = ((packed & 1u) != 0u);
            const size_t   hbase  = static_cast<size_t>(tid) * 90 + static_cast<size_t>(ub) * 9;
            if(!trans)
            {
                b0 += W.tet_elem_hess[bidx(hbase + 0, e, Bs)];
                b1 += W.tet_elem_hess[bidx(hbase + 1, e, Bs)];
                b2 += W.tet_elem_hess[bidx(hbase + 2, e, Bs)];
                b3 += W.tet_elem_hess[bidx(hbase + 3, e, Bs)];
                b4 += W.tet_elem_hess[bidx(hbase + 4, e, Bs)];
                b5 += W.tet_elem_hess[bidx(hbase + 5, e, Bs)];
                b6 += W.tet_elem_hess[bidx(hbase + 6, e, Bs)];
                b7 += W.tet_elem_hess[bidx(hbase + 7, e, Bs)];
                b8 += W.tet_elem_hess[bidx(hbase + 8, e, Bs)];
            }
            else
            {
                b0 += W.tet_elem_hess[bidx(hbase + 0, e, Bs)];
                b1 += W.tet_elem_hess[bidx(hbase + 3, e, Bs)];
                b2 += W.tet_elem_hess[bidx(hbase + 6, e, Bs)];
                b3 += W.tet_elem_hess[bidx(hbase + 1, e, Bs)];
                b4 += W.tet_elem_hess[bidx(hbase + 4, e, Bs)];
                b5 += W.tet_elem_hess[bidx(hbase + 7, e, Bs)];
                b6 += W.tet_elem_hess[bidx(hbase + 2, e, Bs)];
                b7 += W.tet_elem_hess[bidx(hbase + 5, e, Bs)];
                b8 += W.tet_elem_hess[bidx(hbase + 8, e, Bs)];
            }
        }
        W.fem_bsr_val[bidx(sbase + 0, e, Bs)] = b0;
        W.fem_bsr_val[bidx(sbase + 1, e, Bs)] = b1;
        W.fem_bsr_val[bidx(sbase + 2, e, Bs)] = b2;
        W.fem_bsr_val[bidx(sbase + 3, e, Bs)] = b3;
        W.fem_bsr_val[bidx(sbase + 4, e, Bs)] = b4;
        W.fem_bsr_val[bidx(sbase + 5, e, Bs)] = b5;
        W.fem_bsr_val[bidx(sbase + 6, e, Bs)] = b6;
        W.fem_bsr_val[bidx(sbase + 7, e, Bs)] = b7;
        W.fem_bsr_val[bidx(sbase + 8, e, Bs)] = b8;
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
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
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
        const double                 scale = T.dt * T.dt * T.tri_area[tid];

        if(T.use_neohookean_shell)
        {
            const double d0 = dmInv.m[0][0], d2 = dmInv.m[0][1];
            const double d1 = dmInv.m[1][0], d3 = dmInv.m[1][1];
            const double b[3][2] = {
                {-(d0 + d1), -(d2 + d3)},
                { d0,          d2      },
                { d1,          d3      }
            };
            const double e1x = p1.x - p0.x, e1y = p1.y - p0.y, e1z = p1.z - p0.z;
            const double e2x = p2.x - p0.x, e2y = p2.y - p0.y, e2z = p2.z - p0.z;
            const double fu[3] = { e1x * d0 + e2x * d1, e1y * d0 + e2y * d1, e1z * d0 + e2z * d1 };
            const double fv[3] = { e1x * d2 + e2x * d3, e1y * d2 + e2y * d3, e1z * d2 + e2z * d3 };

            double pu[3], pv[3];
            double Huu[3][3], Hvv[3][3], Huv[3][3];
            __eval_NeoHookeanShell2D_grad_hess(
                fu, fv, T.cloth_mu, T.cloth_lambda, scale, !grad_only_to_cgr, pu, pv, Huu, Hvv, Huv);

            for(int a = 0; a < 3; ++a)
            {
                if(T.boundary_type[gv[a]] != 0) continue;
                const int    lv  = static_cast<int>(gv[a]) - T.fem_vert_offset;
                const double ba0 = b[a][0], ba1 = b[a][1];
                g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)] += scale * (ba0 * pu[0] + ba1 * pv[0]);
                g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)] += scale * (ba0 * pu[1] + ba1 * pv[1]);
                g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)] += scale * (ba0 * pu[2] + ba1 * pv[2]);
            }
            if(grad_only_to_cgr) continue;

            for(int ii = 0; ii < 3; ++ii)
            {
                if(T.boundary_type[gv[ii]] != 0) continue;
                for(int jj = 0; jj < 3; ++jj)
                {
                    if(T.boundary_type[gv[jj]] != 0) continue;
                    const int    slot = T.tri_bsr_slots[tid * 9 + ii * 3 + jj];
                    const double cuu  = b[ii][0] * b[jj][0];
                    const double cuv  = b[ii][0] * b[jj][1];
                    const double cvu  = b[ii][1] * b[jj][0];
                    const double cvv  = b[ii][1] * b[jj][1];
                    for(int r = 0; r < 3; ++r)
                        for(int c = 0; c < 3; ++c)
                            W.fem_bsr_val[bidx(static_cast<size_t>(slot) * 9 + r * 3 + c, e, Bs)] +=
                                cuu * Huu[r][c] + cuv * Huv[r][c] + cvu * Huv[c][r] + cvv * Hvv[r][c];
                }
            }
            continue;
        }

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

// Exact Bridson-Grinspun discrete dihedral angle & analytical gradient (register-only, STACK: 0!)
__host__ __device__ __forceinline__ bool eval_dihedral_angle_and_grad(const double3& p0,
                                                                      const double3& p1,
                                                                      const double3& p2,
                                                                      const double3& p3,
                                                                      double&        theta_out,
                                                                      bool           want_grad,
                                                                      double3&       g0_out,
                                                                      double3&       g1_out,
                                                                      double3&       g2_out,
                                                                      double3&       g3_out)
{
    const double3 e  = make_double3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    const double  L2 = e.x * e.x + e.y * e.y + e.z * e.z;
    if(!(L2 > 1.0e-24))
    {
        theta_out = 0.0;
        return false;
    }
    const double L    = sqrt(L2);
    const double invL = 1.0 / L;

    const double3 u2 = make_double3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
    const double3 u3 = make_double3(p3.x - p0.x, p3.y - p0.y, p3.z - p0.z);

    const double3 n1 = make_double3(e.y * u2.z - e.z * u2.y,
                                    e.z * u2.x - e.x * u2.z,
                                    e.x * u2.y - e.y * u2.x);
    const double3 n2 = make_double3(u3.y * e.z - u3.z * e.y,
                                    u3.z * e.x - u3.x * e.z,
                                    u3.x * e.y - u3.y * e.x);

    const double n1_sq = n1.x * n1.x + n1.y * n1.y + n1.z * n1.z;
    const double n2_sq = n2.x * n2.x + n2.y * n2.y + n2.z * n2.z;
    if(!(n1_sq > 1.0e-28) || !(n2_sq > 1.0e-28))
    {
        theta_out = 0.0;
        return false;
    }

    const double  inv_n1 = 1.0 / sqrt(n1_sq);
    const double  inv_n2 = 1.0 / sqrt(n2_sq);
    const double3 nh1    = make_double3(n1.x * inv_n1, n1.y * inv_n1, n1.z * inv_n1);
    const double3 nh2    = make_double3(n2.x * inv_n2, n2.y * inv_n2, n2.z * inv_n2);

    const double3 c12    = make_double3(nh1.y * nh2.z - nh1.z * nh2.y,
                                        nh1.z * nh2.x - nh1.x * nh2.z,
                                        nh1.x * nh2.y - nh1.y * nh2.x);
    const double  sin_th = (c12.x * e.x + c12.y * e.y + c12.z * e.z) * invL;
    const double  cos_th = nh1.x * nh2.x + nh1.y * nh2.y + nh1.z * nh2.z;
    theta_out            = atan2(sin_th, cos_th);

    if(want_grad)
    {
        const double  s1    = -L / n1_sq;
        const double  s2    = -L / n2_sq;
        const double3 g2    = make_double3(s1 * n1.x, s1 * n1.y, s1 * n1.z);
        const double3 g3    = make_double3(s2 * n2.x, s2 * n2.y, s2 * n2.z);
        const double  invL2 = 1.0 / L2;
        const double  w2_0  = ((p2.x - p1.x) * e.x + (p2.y - p1.y) * e.y + (p2.z - p1.z) * e.z) * invL2;
        const double  w3_0  = ((p3.x - p1.x) * e.x + (p3.y - p1.y) * e.y + (p3.z - p1.z) * e.z) * invL2;
        const double  w2_1  = -(u2.x * e.x + u2.y * e.y + u2.z * e.z) * invL2;
        const double  w3_1  = -(u3.x * e.x + u3.y * e.y + u3.z * e.z) * invL2;

        g0_out = make_double3(w2_0 * g2.x + w3_0 * g3.x,
                              w2_0 * g2.y + w3_0 * g3.y,
                              w2_0 * g2.z + w3_0 * g3.z);
        g1_out = make_double3(w2_1 * g2.x + w3_1 * g3.x,
                              w2_1 * g2.y + w3_1 * g3.y,
                              w2_1 * g2.z + w3_1 * g3.z);
        g2_out = g2;
        g3_out = g3;
    }
    return true;
}

// Conflict-free colored Cloth/Shell Bending Hinge assembly (Quadratic flat-rest OR Discrete-Shells 3D rest-angle)
__global__ void k_assemble_cloth_hinges_color(DeviceSceneTemplate T,
                                              DeviceWorldState    W,
                                              const int*          envs,
                                              int                 n_envs,
                                              int                 c_begin,
                                              int                 c_end,
                                              bool                grad_only_to_cgr)
{
    if(T.bend_stiff <= 0.0 || (!T.quad_bending_Q && !T.use_dihedral_bending)) return;
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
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

        const uint32_t gv0 = edge.x, gv1 = edge.y, gv2 = adj.x, gv3 = adj.y;
        const double3  p0  = ld_vec3(W.x_all, gv0, e, Bs);
        const double3  p1  = ld_vec3(W.x_all, gv1, e, Bs);
        const double3  p2  = ld_vec3(W.x_all, gv2, e, Bs);
        const double3  p3  = ld_vec3(W.x_all, gv3, e, Bs);

        if(T.use_dihedral_bending && T.hinge_rest_theta && T.hinge_ds_weight)
        {
            double  th = 0.0;
            double3 g0, g1, g2, g3;
            if(!eval_dihedral_angle_and_grad(p0, p1, p2, p3, th, true, g0, g1, g2, g3))
                continue;
            constexpr double TWO_PI = 2.0 * 3.14159265358979323846;
            double           dth    = th - T.hinge_rest_theta[hid];
            dth                     = dth - TWO_PI * round(dth / TWO_PI);
            const double k_gn       = 2.0 * T.hinge_ds_weight[hid] * T.bend_stiff * T.dt * T.dt;

            auto pick_gv = [&](int k) -> uint32_t { return k == 0 ? gv0 : (k == 1 ? gv1 : (k == 2 ? gv2 : gv3)); };
            auto pick_g  = [&](int k) -> double3  { return k == 0 ? g0  : (k == 1 ? g1  : (k == 2 ? g2  : g3));  };

#pragma unroll
            for(int ii = 0; ii < 4; ++ii)
            {
                const uint32_t gvi = pick_gv(ii);
                if(T.boundary_type[gvi] != 0) continue;
                const double3 gi = pick_g(ii);
                const int     lv = static_cast<int>(gvi) - T.fem_vert_offset;
                g_dst[bidx(abd_off + lv * 3 + 0, e, Bs)] += k_gn * dth * gi.x;
                g_dst[bidx(abd_off + lv * 3 + 1, e, Bs)] += k_gn * dth * gi.y;
                g_dst[bidx(abd_off + lv * 3 + 2, e, Bs)] += k_gn * dth * gi.z;

                if(grad_only_to_cgr) continue;

#pragma unroll
                for(int jj = 0; jj < 4; ++jj)
                {
                    const uint32_t gvj = pick_gv(jj);
                    if(T.boundary_type[gvj] != 0) continue;
                    const double3 gj   = pick_g(jj);
                    const int     slot = T.hinge_bsr_slots[hid * 16 + ii * 4 + jj];
                    const size_t  sb   = static_cast<size_t>(slot) * 9;
                    W.fem_bsr_val[bidx(sb + 0, e, Bs)] += k_gn * gi.x * gj.x;
                    W.fem_bsr_val[bidx(sb + 1, e, Bs)] += k_gn * gi.x * gj.y;
                    W.fem_bsr_val[bidx(sb + 2, e, Bs)] += k_gn * gi.x * gj.z;
                    W.fem_bsr_val[bidx(sb + 3, e, Bs)] += k_gn * gi.y * gj.x;
                    W.fem_bsr_val[bidx(sb + 4, e, Bs)] += k_gn * gi.y * gj.y;
                    W.fem_bsr_val[bidx(sb + 5, e, Bs)] += k_gn * gi.y * gj.z;
                    W.fem_bsr_val[bidx(sb + 6, e, Bs)] += k_gn * gi.z * gj.x;
                    W.fem_bsr_val[bidx(sb + 7, e, Bs)] += k_gn * gi.z * gj.y;
                    W.fem_bsr_val[bidx(sb + 8, e, Bs)] += k_gn * gi.z * gj.z;
                }
            }
            continue;
        }

        const uint32_t        gv[4] = {gv0, gv1, gv2, gv3};
        const double3         p[4]  = {p0, p1, p2, p3};
        const Eigen::Matrix4d Q     = T.quad_bending_Q[hid];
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
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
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

// Parallel 64-thread-per-(env, body_pair_group) zero-atomic 0-ULP deterministic magnetic assembly.
// Grid: (n_envs, color_groups), Block: (64, 1). Each thread evaluates a strided slice of sub-dipole
// pairs using normalized FP32 6x6/9x9 SPD projection (exact FP64 gradient) and reduces deterministically
// in exact thread index order 0..63 via 6 KB shared memory.
__global__ void k_assemble_abd_magnetics_group(DeviceSceneTemplate T,
                                               DeviceWorldState    W,
                                               const int*          envs,
                                               int                 n_envs,
                                               int                 c_begin,
                                               bool                grad_only_to_cgr)
{
    const int ai = blockIdx.x;
    if(ai >= n_envs) return;
    const int e   = envs[ai];
    const int tid = threadIdx.x;  // 0..63
    const int Bs  = W.B_stride;

    const double mscale = W.env_magnet_scale ? W.env_magnet_scale[e] : T.mag_scale;
    if(mscale == 0.0)
        return;

    const int              gid = T.mag_group_color_order[c_begin + blockIdx.y];
    const MagBodyPairGroup grp = T.mag_groups[gid];
    const bool a_fixed = (T.abd_is_fixed[grp.body_a] != 0);
    const bool b_fixed = (T.abd_is_fixed[grp.body_b] != 0);
    if(a_fixed && b_fixed)
        return;

    __shared__ double s_qA[12];
    __shared__ double s_qB[12];
    __shared__ double s_red[64][12];

    if(tid < 12)
        s_qA[tid] = W.abd_q[bidx(grp.body_a * 12 + tid, e, Bs)];
    else if(tid < 24)
        s_qB[tid - 12] = W.abd_q[bidx(grp.body_b * 12 + (tid - 12), e, Bs)];
    __syncthreads();

    double*      g_dst         = grad_only_to_cgr ? W.cg_r : W.rhs_grad;
    const double dt2_scale     = T.dt * T.dt * mscale;
    const double abs_dt2_scale = fabs(dt2_scale);

    // Precomputed (row, col) lookup for the 78 upper-triangle entries of a symmetric 12x12 matrix
    // (computed cleanly on the fly in the reduction sweep).
    if(a_fixed != b_fixed)
    {
        const int    act_body = a_fixed ? grp.body_b : grp.body_a;
        const int    act_slot = a_fixed ? grp.bsr_slots.w : grp.bsr_slots.x;
        const double r_sign   = a_fixed ? -1.0 : 1.0;

        double g_loc[12];
#pragma unroll
        for(int d = 0; d < 12; ++d) g_loc[d] = 0.0;

        if(grad_only_to_cgr)
        {
            for(int pid = grp.pair_begin + tid; pid < grp.pair_end; pid += 64)
            {
                const MagneticDipolePairGPU pair = T.mag_pairs[pid];
                const MagneticSubDipoleGPU  da   = T.mag_dipoles[pair.idx_a];
                const MagneticSubDipoleGPU  db   = T.mag_dipoles[pair.idx_b];
                double3 xa, ma, xb, mb;
                eval_abd_subdipole_pos_mom(s_qA, da.xbar, da.mbar, xa, ma);
                eval_abd_subdipole_pos_mom(s_qB, db.xbar, db.mbar, xb, mb);
                const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);
                double g9[9];
                eval_dipole_pair_grad9(r, ma, mb, T.mag_eps, T.mag_r_on, T.mag_r_off, g9);
                const double3 xbar = a_fixed ? db.xbar : da.xbar;
                const double3 mbar = a_fixed ? db.mbar : da.mbar;
                const double  xv[3] = {xbar.x, xbar.y, xbar.z};
                const double  mv[3] = {mbar.x, mbar.y, mbar.z};
                const double* gm    = a_fixed ? (g9 + 6) : (g9 + 3);
#pragma unroll
                for(int a = 0; a < 3; ++a)
                {
                    g_loc[a] += dt2_scale * (r_sign * g9[a]);
#pragma unroll
                    for(int k = 0; k < 3; ++k)
                        g_loc[3 + 3 * a + k] += dt2_scale * (r_sign * g9[a] * xv[k] + gm[a] * mv[k]);
                }
            }
#pragma unroll
            for(int d = 0; d < 12; ++d) s_red[tid][d] = g_loc[d];
            __syncthreads();
            if(tid < 12)
            {
                double sum = 0.0;
                for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
                g_dst[bidx(act_body * 12 + tid, e, Bs)] += sum;
            }
            return;
        }

        double Hu_loc[78];
        for(int i = 0; i < 78; ++i) Hu_loc[i] = 0.0;

        for(int pid = grp.pair_begin + tid; pid < grp.pair_end; pid += 64)
        {
            const MagneticDipolePairGPU pair = T.mag_pairs[pid];
            const MagneticSubDipoleGPU  da   = T.mag_dipoles[pair.idx_a];
            const MagneticSubDipoleGPU  db   = T.mag_dipoles[pair.idx_b];
            double3 xa, ma, xb, mb;
            eval_abd_subdipole_pos_mom(s_qA, da.xbar, da.mbar, xa, ma);
            eval_abd_subdipole_pos_mom(s_qB, db.xbar, db.mbar, xb, mb);
            const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);

            double g9[9];
            double H6[6][6];
            eval_dipole_pair_grad_hess6_spd(
                r, ma, mb, T.mag_eps, T.mag_r_on, T.mag_r_off, a_fixed, dt2_scale < 0.0, g9, H6);
            accum_dipole_single_body_6_to_upper12(
                dt2_scale, r_sign,
                a_fixed ? db.xbar : da.xbar,
                a_fixed ? db.mbar : da.mbar,
                g9, a_fixed ? (g9 + 6) : (g9 + 3), H6, g_loc, Hu_loc);
        }

        // Deterministic reduction of g_loc[0..11]
#pragma unroll
        for(int d = 0; d < 12; ++d) s_red[tid][d] = g_loc[d];
        __syncthreads();
        if(tid < 12)
        {
            double sum = 0.0;
            for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
            g_dst[bidx(act_body * 12 + tid, e, Bs)] += sum;
        }
        __syncthreads();

        // Deterministic reduction of symmetric upper 78 entries of H (7 chunks of 12)
        if(act_slot >= 0)
        {
            const size_t base = static_cast<size_t>(act_slot) * 144;
            for(int chunk = 0; chunk < 7; ++chunk)
            {
                const int off = chunk * 12;
#pragma unroll
                for(int d = 0; d < 12; ++d)
                    s_red[tid][d] = (off + d < 78) ? Hu_loc[off + d] : 0.0;
                __syncthreads();
                if(tid < 12 && off + tid < 78)
                {
                    const int idx = off + tid;
                    double sum = 0.0;
                    for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
                    // Map linear upper-triangle idx in [0..77] -> (rr, cc) with 0 <= rr <= cc < 12
                    int rr = 0, rem = idx;
                    while(rem >= 12 - rr) { rem -= (12 - rr); ++rr; }
                    const int cc = rr + rem;
                    W.abd_bsr_val[bidx(base + rr * 12 + cc, e, Bs)] += sum;
                    if(cc != rr)
                        W.abd_bsr_val[bidx(base + cc * 12 + rr, e, Bs)] += sum;
                }
                __syncthreads();
            }
        }
        return;
    }

    // Both body_a and body_b are movable: full 9x9 SPD clamp + diagonal & cross blocks
    double gA_loc[12], gB_loc[12];
#pragma unroll
    for(int d = 0; d < 12; ++d) { gA_loc[d] = 0.0; gB_loc[d] = 0.0; }

    if(grad_only_to_cgr)
    {
        for(int pid = grp.pair_begin + tid; pid < grp.pair_end; pid += 64)
        {
            const MagneticDipolePairGPU pair = T.mag_pairs[pid];
            const MagneticSubDipoleGPU  da   = T.mag_dipoles[pair.idx_a];
            const MagneticSubDipoleGPU  db   = T.mag_dipoles[pair.idx_b];
            double3 xa, ma, xb, mb;
            eval_abd_subdipole_pos_mom(s_qA, da.xbar, da.mbar, xa, ma);
            eval_abd_subdipole_pos_mom(s_qB, db.xbar, db.mbar, xb, mb);
            const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);
            double g9[9];
            eval_dipole_pair_grad9(r, ma, mb, T.mag_eps, T.mag_r_on, T.mag_r_off, g9);
            const double xa_v[3] = {da.xbar.x, da.xbar.y, da.xbar.z};
            const double ma_v[3] = {da.mbar.x, da.mbar.y, da.mbar.z};
            const double xb_v[3] = {db.xbar.x, db.xbar.y, db.xbar.z};
            const double mb_v[3] = {db.mbar.x, db.mbar.y, db.mbar.z};
#pragma unroll
            for(int a = 0; a < 3; ++a)
            {
                gA_loc[a] += dt2_scale * g9[a];
                gB_loc[a] += -dt2_scale * g9[a];
#pragma unroll
                for(int k = 0; k < 3; ++k)
                {
                    gA_loc[3 + 3 * a + k] += dt2_scale * (g9[a] * xa_v[k] + g9[3 + a] * ma_v[k]);
                    gB_loc[3 + 3 * a + k] += dt2_scale * (-g9[a] * xb_v[k] + g9[6 + a] * mb_v[k]);
                }
            }
        }
#pragma unroll
        for(int d = 0; d < 12; ++d) s_red[tid][d] = gA_loc[d];
        __syncthreads();
        if(tid < 12)
        {
            double sum = 0.0;
            for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
            g_dst[bidx(grp.body_a * 12 + tid, e, Bs)] += sum;
        }
        __syncthreads();
#pragma unroll
        for(int d = 0; d < 12; ++d) s_red[tid][d] = gB_loc[d];
        __syncthreads();
        if(tid < 12)
        {
            double sum = 0.0;
            for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
            g_dst[bidx(grp.body_b * 12 + tid, e, Bs)] += sum;
        }
        return;
    }

    double HAA_loc[12][12], HBB_loc[12][12], HAB_loc[12][12];
    for(int rr = 0; rr < 12; ++rr)
        for(int cc = 0; cc < 12; ++cc)
        {
            HAA_loc[rr][cc] = 0.0;
            HBB_loc[rr][cc] = 0.0;
            HAB_loc[rr][cc] = 0.0;
        }

    for(int pid = grp.pair_begin + tid; pid < grp.pair_end; pid += 64)
    {
        const MagneticDipolePairGPU pair = T.mag_pairs[pid];
        const MagneticSubDipoleGPU  da   = T.mag_dipoles[pair.idx_a];
        const MagneticSubDipoleGPU  db   = T.mag_dipoles[pair.idx_b];
        double3 xa, ma, xb, mb;
        eval_abd_subdipole_pos_mom(s_qA, da.xbar, da.mbar, xa, ma);
        eval_abd_subdipole_pos_mom(s_qB, db.xbar, db.mbar, xb, mb);
        const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);

        double g9[9];
        double H9[9][9];
        eval_dipole_pair_grad_hess9(r, ma, mb, T.mag_eps, T.mag_r_on, T.mag_r_off, false, g9, H9);
        if(dt2_scale < 0.0)
        {
            for(int i = 0; i < 9; ++i)
                for(int j = 0; j < 9; ++j)
                    H9[i][j] = -H9[i][j];
        }
        project_sym9x9_spd(H9);

        double gA[12], gB[12];
        double HAA[12][12], HBB[12][12], HAB[12][12];
        pullback_dipole_to_abd_12(abs_dt2_scale, da.xbar, da.mbar, db.xbar, db.mbar,
                                  g9, H9, false, false, gA, gB, HAA, HBB, HAB);
        if(dt2_scale < 0.0)
        {
            for(int d = 0; d < 12; ++d) { gA[d] = -gA[d]; gB[d] = -gB[d]; }
        }
        for(int d = 0; d < 12; ++d) { gA_loc[d] += gA[d]; gB_loc[d] += gB[d]; }
        for(int rr = 0; rr < 12; ++rr)
            for(int cc = 0; cc < 12; ++cc)
            {
                HAA_loc[rr][cc] += HAA[rr][cc];
                HBB_loc[rr][cc] += HBB[rr][cc];
                HAB_loc[rr][cc] += HAB[rr][cc];
            }
    }

    // Reduce gA, gB
#pragma unroll
    for(int d = 0; d < 12; ++d) s_red[tid][d] = gA_loc[d];
    __syncthreads();
    if(tid < 12)
    {
        double sum = 0.0;
        for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
        g_dst[bidx(grp.body_a * 12 + tid, e, Bs)] += sum;
    }
    __syncthreads();
#pragma unroll
    for(int d = 0; d < 12; ++d) s_red[tid][d] = gB_loc[d];
    __syncthreads();
    if(tid < 12)
    {
        double sum = 0.0;
        for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
        g_dst[bidx(grp.body_b * 12 + tid, e, Bs)] += sum;
    }
    __syncthreads();

    // Reduce HAA, HBB, HAB row-by-row (12 rows each)
    if(grp.bsr_slots.x >= 0)
    {
        const size_t base = static_cast<size_t>(grp.bsr_slots.x) * 144;
        for(int rr = 0; rr < 12; ++rr)
        {
#pragma unroll
            for(int cc = 0; cc < 12; ++cc) s_red[tid][cc] = HAA_loc[rr][cc];
            __syncthreads();
            if(tid < 12)
            {
                double sum = 0.0;
                for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
                W.abd_bsr_val[bidx(base + rr * 12 + tid, e, Bs)] += sum;
            }
            __syncthreads();
        }
    }
    if(grp.bsr_slots.w >= 0)
    {
        const size_t base = static_cast<size_t>(grp.bsr_slots.w) * 144;
        for(int rr = 0; rr < 12; ++rr)
        {
#pragma unroll
            for(int cc = 0; cc < 12; ++cc) s_red[tid][cc] = HBB_loc[rr][cc];
            __syncthreads();
            if(tid < 12)
            {
                double sum = 0.0;
                for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
                W.abd_bsr_val[bidx(base + rr * 12 + tid, e, Bs)] += sum;
            }
            __syncthreads();
        }
    }
    if(grp.bsr_slots.y >= 0 || grp.bsr_slots.z >= 0)
    {
        for(int rr = 0; rr < 12; ++rr)
        {
#pragma unroll
            for(int cc = 0; cc < 12; ++cc) s_red[tid][cc] = HAB_loc[rr][cc];
            __syncthreads();
            if(tid < 12)
            {
                double sum = 0.0;
                for(int t = 0; t < 64; ++t) sum += s_red[t][tid];
                if(grp.bsr_slots.y >= 0)
                    W.abd_bsr_val[bidx(static_cast<size_t>(grp.bsr_slots.y) * 144 + rr * 12 + tid, e, Bs)] += sum;
                if(grp.bsr_slots.z >= 0)
                    W.abd_bsr_val[bidx(static_cast<size_t>(grp.bsr_slots.z) * 144 + tid * 12 + rr, e, Bs)] += sum;
            }
            __syncthreads();
        }
    }
}

template <typename SrcT>
__global__ void k_set_env_magnet_scales(int           B,
                                        const SrcT*   src,
                                        double*       dst_scales,
                                        int*          e0_valid)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if(e >= B) return;
    dst_scales[e] = static_cast<double>(src[e]);
    if(e0_valid) e0_valid[e] = 0;
}

__global__ void k_eval_magnetic_wrenches(DeviceSceneTemplate T,
                                         DeviceWorldState    W,
                                         int                 body_id,
                                         double*             out_Bx7)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if(e >= W.B) return;
    const int Bs = W.B_stride;

    double fx = 0.0, fy = 0.0, fz = 0.0;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    double tot_U = 0.0;

    const double mscale = W.env_magnet_scale ? W.env_magnet_scale[e] : T.mag_scale;
    if(mscale != 0.0 && T.num_mag_pairs > 0)
    {
        for(int pid = 0; pid < T.num_mag_pairs; ++pid)
        {
            const MagneticDipolePairGPU pair = T.mag_pairs[pid];
            const MagneticSubDipoleGPU  da   = T.mag_dipoles[pair.idx_a];
            const MagneticSubDipoleGPU  db   = T.mag_dipoles[pair.idx_b];

            double qA[12], qB[12];
#pragma unroll
            for(int d = 0; d < 12; ++d)
            {
                qA[d] = W.abd_q[bidx(pair.body_a * 12 + d, e, Bs)];
                qB[d] = W.abd_q[bidx(pair.body_b * 12 + d, e, Bs)];
            }
            double3 xa, ma, xb, mb;
            eval_abd_subdipole_pos_mom(qA, da.xbar, da.mbar, xa, ma);
            eval_abd_subdipole_pos_mom(qB, db.xbar, db.mbar, xb, mb);

            const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);
            tot_U += mscale * eval_dipole_pair_energy(r, ma, mb, T.mag_eps, T.mag_r_on, T.mag_r_off);

            if(pair.body_a != body_id && pair.body_b != body_id)
                continue;

            double g9[9];
            eval_dipole_pair_grad9(r, ma, mb, T.mag_eps, T.mag_r_on, T.mag_r_off, g9);
            if(pair.body_a == body_id)
            {
                const double3 pA  = make_double3(qA[0], qA[1], qA[2]);
                const double3 f   = make_double3(-mscale * g9[0], -mscale * g9[1], -mscale * g9[2]);
                const double3 B   = make_double3(-mscale * g9[3], -mscale * g9[4], -mscale * g9[5]);
                const double3 arm = make_double3(xa.x - pA.x, xa.y - pA.y, xa.z - pA.z);
                const double3 t1  = mag_cross3(arm, f);
                const double3 t2  = mag_cross3(ma, B);
                fx += f.x; fy += f.y; fz += f.z;
                tx += t1.x + t2.x; ty += t1.y + t2.y; tz += t1.z + t2.z;
            }
            else if(pair.body_b == body_id)
            {
                const double3 pB  = make_double3(qB[0], qB[1], qB[2]);
                const double3 f   = make_double3(mscale * g9[0], mscale * g9[1], mscale * g9[2]);
                const double3 B   = make_double3(-mscale * g9[6], -mscale * g9[7], -mscale * g9[8]);
                const double3 arm = make_double3(xb.x - pB.x, xb.y - pB.y, xb.z - pB.z);
                const double3 t1  = mag_cross3(arm, f);
                const double3 t2  = mag_cross3(mb, B);
                fx += f.x; fy += f.y; fz += f.z;
                tx += t1.x + t2.x; ty += t1.y + t2.y; tz += t1.z + t2.z;
            }
        }
    }

    double* dst = out_Bx7 + static_cast<size_t>(e) * 7;
    dst[0] = fx; dst[1] = fy; dst[2] = fz;
    dst[3] = tx; dst[4] = ty; dst[5] = tz;
    dst[6] = tot_U;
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
    if((W.overflow_mask[e] & 1) != 0) return;
    const int    Bs     = W.B_stride;
    const int    n_dcd  = W.dcd_count[e];
    const int    n_fric = (!grad_only && has_surf_friction(T)) ? W.fric_count[e] : 0;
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
                if(W.any_overflow) atomicOr(W.any_overflow, 4);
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
    if(!has_surf_friction(T)) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e      = envs[ai];
    const int Bs     = W.B_stride;
    const int n_dcd  = W.dcd_count[e];
    const int n_fric = W.fric_count[e];
    const int need_lr = n_dcd + 2 * n_fric;
    const double eps2 = T.fDhat * T.dt * T.dt;
    const double eps  = sqrt(eps2);

    for(int idx = blockIdx.y * blockDim.y + threadIdx.y;
        idx < n_fric;
        idx += gridDim.y * blockDim.y)
    {
        const int4                   M     = W.fric_pairs[bidx(idx, e, Bs)];
        const double                 mu    = get_pair_mu(T, M);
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
    if(!grad_only_to_cgz && has_gd_friction(T))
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
            const double   mult = get_vert_gd_mu(T, vid) * W.fric_gd_lastH[bidx(i, e, Bs)];
            if(mult <= 0.0) continue;

            const double3 vd = __GEIGEN__::__minus(ld_vec3(W.x_all, vid, e, Bs),
                                                   ld_vec3(W.x_prev_all, vid, e, Bs));
            const double3 vp = __GEIGEN__::__minus(
                vd, __GEIGEN__::__s_vec_multiply(nrm, __GEIGEN__::__v_vec_dot(vd, nrm)));
            const double vp2 = __GEIGEN__::__squaredNorm(vp);
            double gs = 0.0;
            if(vp2 > eps2)
            {
                gs = mult / sqrt(vp2);
            }
            else
            {
                double f1_div;
                bfric::f1_SF_div_relDXNorm(vp2, eps, f1_div);
                gs = mult * f1_div;
            }
            add_vec3(W.y_all, vid, e, Bs, __GEIGEN__::__s_vec_multiply(vp, gs));

            // [v0.9.4] Exact analytical PSD 2x2 tangent Hessian for C2 cubic ground friction
            double p00 = 0.0, p01 = 0.0, p11 = 0.0;
            const double rx = __GEIGEN__::__v_vec_dot(t1, vp);
            const double ry = __GEIGEN__::__v_vec_dot(t2, vp);
            if(vp2 > eps2)
            {
                const double inv_u = 1.0 / sqrt(vp2);
                const double ux    = rx * inv_u;
                const double uy    = ry * inv_u;
                const double c     = mult * inv_u;
                p00 = c * (uy * uy);
                p01 = -c * (ux * uy);
                p11 = c * (ux * ux);
            }
            else
            {
                double f1_div, f2;
                bfric::f1_SF_div_relDXNorm(vp2, eps, f1_div);
                bfric::f2_SF(vp2, eps, f2);
                f1_div = fmax(f1_div, 0.0);
                f2     = fmax(f2, 0.0);
                if(vp2 > 0.0 && f2 != f1_div)
                {
                    const double d_u2 = (f1_div - f2) / vp2;
                    p00 = mult * (f1_div - d_u2 * rx * rx);
                    p01 = mult * (-d_u2 * rx * ry);
                    p11 = mult * (f1_div - d_u2 * ry * ry);
                }
                else
                {
                    p00 = mult * f1_div;
                    p11 = mult * f1_div;
                }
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

    if(!grad_only_to_cgz && has_surf_friction(T))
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
    const int ai         = blockIdx.x * blockDim.x + tx;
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

// Cooperative 16-lane strided ABD low-rank contact diagonal assembly (16x parallelism + 12x fewer index loads, 0-ULP C1, STACK: 0!)
__global__ void k_accumulate_abd_contact_diag_coop(DeviceSceneTemplate T,
                                                   DeviceWorldState    W,
                                                   const int*          envs,
                                                   int                 n_envs)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_d[16][12][9];

    const int tx = threadIdx.x;  // 0..7 (world lane)
    const int ty = threadIdx.y;  // 0..15 (strided entry lane)
    const int br = blockIdx.y;
    if(br >= T.abd_body_num * 12) return;
    const int b = br / 12;
    const int r = br % 12;

    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const int  Bs     = W.B_stride;
    const bool active = (e >= 0 && (W.overflow_mask[e] & 4) == 0 && W.lr_count[e] > 0 && !T.abd_is_fixed[b]);

    int beg = 0, end = 0;
    if(active)
    {
        beg = W.lr_blk_ptr[bidx(b, e, Bs)];
        end = W.lr_blk_ptr[bidx(b + 1, e, Bs)];
    }

    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0, d4 = 0.0, d5 = 0.0;
    double d6 = 0.0, d7 = 0.0, d8 = 0.0, d9 = 0.0, d10 = 0.0, d11 = 0.0;

    for(int p = beg + ty; p < end; p += 16)
    {
        const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
        const uint32_t k      = packed >> 2;
        const double*  wbuf   = ((packed & 3u) == 0u) ? W.lr_abd_w0 : W.lr_abd_w1;
        const size_t   wb     = static_cast<size_t>(k) * 12;
        const double   wr     = wbuf[bidx(wb + r, e, Bs)];
        d0  += wr * wbuf[bidx(wb + 0,  e, Bs)];
        d1  += wr * wbuf[bidx(wb + 1,  e, Bs)];
        d2  += wr * wbuf[bidx(wb + 2,  e, Bs)];
        d3  += wr * wbuf[bidx(wb + 3,  e, Bs)];
        d4  += wr * wbuf[bidx(wb + 4,  e, Bs)];
        d5  += wr * wbuf[bidx(wb + 5,  e, Bs)];
        d6  += wr * wbuf[bidx(wb + 6,  e, Bs)];
        d7  += wr * wbuf[bidx(wb + 7,  e, Bs)];
        d8  += wr * wbuf[bidx(wb + 8,  e, Bs)];
        d9  += wr * wbuf[bidx(wb + 9,  e, Bs)];
        d10 += wr * wbuf[bidx(wb + 10, e, Bs)];
        d11 += wr * wbuf[bidx(wb + 11, e, Bs)];
    }

    s_d[ty][0][tx]  = d0;  s_d[ty][1][tx]  = d1;  s_d[ty][2][tx]  = d2;  s_d[ty][3][tx]  = d3;
    s_d[ty][4][tx]  = d4;  s_d[ty][5][tx]  = d5;  s_d[ty][6][tx]  = d6;  s_d[ty][7][tx]  = d7;
    s_d[ty][8][tx]  = d8;  s_d[ty][9][tx]  = d9;  s_d[ty][10][tx] = d10; s_d[ty][11][tx] = d11;
    __syncthreads();

    if(ty < 12 && end > beg)
    {
        double sum = 0.0;
#pragma unroll
        for(int lane = 0; lane < 16; ++lane)
            sum = __dadd_rn(sum, s_d[lane][ty][tx]);
        W.abd_contact_diag[bidx(static_cast<size_t>(b) * 144 + r * 12 + ty, e, Bs)] += sum;
    }
}

// Per-FEM-vert low-rank contact diagonal assembly (REG ~24, STACK: 0!)
__global__ void k_accumulate_lowrank_contact_diag(DeviceSceneTemplate T,
                                                  DeviceWorldState    W,
                                                  const int*          envs,
                                                  int                 n_envs)
{
    if(T.fem_vert_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if((W.overflow_mask[e] & 4) != 0 || W.lr_count[e] <= 0) return;

    const int Bs = W.B_stride;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        {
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

// Cooperative 16-thread-per-body ABD contact RHS pullback (eliminates 1474-vert serial loop, STACK: 0!)
__global__ void k_pullback_abd_contact_rhs(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          envs,
                                           int                 n_envs,
                                           bool                grad_only_to_cgz)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_gb[16][12][9];

    const int tx = threadIdx.x;  // 0..7
    const int ty = threadIdx.y;  // 0..15
    const int b  = blockIdx.y;
    if(b >= T.abd_body_num) return;

    const int ai     = blockIdx.x * 8 + tx;
    const int e      = (ai < n_envs) ? envs[ai] : -1;
    const int Bs     = W.B_stride;
    double*   dst    = grad_only_to_cgz ? W.cg_z : W.rhs_grad;
    const bool valid = (e >= 0 && (grad_only_to_cgz || (W.overflow_mask[e] & 4) == 0));

    if(T.abd_is_fixed[b])
    {
        if(valid)
        {
            if(grad_only_to_cgz)
            {
                if(ty < 12) dst[bidx(b * 12 + ty, e, Bs)] = 0.0;
            }
            else
            {
                const int dslot = T.abd_bsr_diag_slot[b];
                for(int idx = ty; idx < 144; idx += 16)
                    W.abd_bsr_val[bidx(static_cast<size_t>(dslot) * 144 + idx, e, Bs)] =
                        ((idx / 12) == (idx % 12)) ? 1.0 : 0.0;
            }
        }
        return;
    }

    Vector12 gb = Vector12::Zero();
    if(valid)
    {
        const int v_beg = T.abd_body_v_off[b];
        const int v_end = T.abd_body_v_off[b + 1];
        for(int v = v_beg + ty; v < v_end; v += 16)
        {
            const double3 fv = ld_vec3(W.y_all, v, e, Bs);
            if(fv.x == 0.0 && fv.y == 0.0 && fv.z == 0.0) continue;
            const double3 xb = T.abd_point_xbar[v];
            gb += ABDJacobi(Vector3(xb.x, xb.y, xb.z)).T() * Vector3(fv.x, fv.y, fv.z);
        }
    }
#pragma unroll
    for(int d = 0; d < 12; ++d)
        s_gb[ty][d][tx] = gb(d);
    __syncthreads();

    if(valid && ty < 12)
    {
        double sum_d = 0.0;
#pragma unroll
        for(int k = 0; k < 16; ++k)
            sum_d = __dadd_rn(sum_d, s_gb[k][ty][tx]);
        if(grad_only_to_cgz) dst[bidx(b * 12 + ty, e, Bs)] = sum_d;
        else                 dst[bidx(b * 12 + ty, e, Bs)] += sum_d;
    }
}

// Parallel 2D pullback of y_all contact forces into FEM solver DOFs
__global__ void k_pullback_fem_contact_rhs(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          envs,
                                           int                 n_envs,
                                           bool                grad_only_to_cgz)
{
    if(T.fem_vert_num <= 0) return;
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(!grad_only_to_cgz && (W.overflow_mask[e] & 4) != 0) return;

    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;
    double*   dst     = grad_only_to_cgz ? W.cg_z : W.rhs_grad;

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

// Parallel full-SM coarse L1/L2 48x48 MAS matrix pre-aggregation (eliminates 1.92 ms serial sweep load, STACK: 0!)
template <int LEVEL>
__global__ void k_assemble_coarse_mas_mat(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs)
{
    static_assert(LEVEL == 1 || LEVEL == 2, "k_assemble_coarse_mas_mat supports LEVEL 1 and 2");
    __shared__ double s_m[16][9][9];

    const int n_clusters = (LEVEL == 1) ? T.num_l1_clusters : T.num_l2_clusters;
    const int cs         = blockIdx.y;
    if(cs >= n_clusters * 136) return;

    const int tx  = threadIdx.x;  // 0..7
    const int ty  = threadIdx.y;  // 0..15
    const int ai  = blockIdx.x * 8 + tx;
    const int e   = (ai < n_envs) ? envs[ai] : -1;
    const int Bs  = W.B_stride;
    const int c   = cs / 136;
    const int sym = cs % 136;

    int br = 0, bc = 0, rem = sym;
    for(int r = 0; r < 16; ++r)
    {
        if(rem < 16 - r) { br = r; bc = r + rem; break; }
        rem -= (16 - r);
    }

    double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0, m5 = 0.0, m6 = 0.0, m7 = 0.0, m8 = 0.0;
    if(e >= 0)
    {
        const int* row_ptr = (LEVEL == 1) ? T.l1_agg_row_ptr : T.l2_agg_row_ptr;
        const int* slots   = (LEVEL == 1) ? T.l1_agg_bsr_slots : T.l2_agg_bsr_slots;
        const int  r_beg   = row_ptr[cs];
        const int  r_end   = row_ptr[cs + 1];
        for(int k = r_beg + ty; k < r_end; k += 16)
        {
            const size_t base = static_cast<size_t>(slots[k]) * 9;
            m0 += W.fem_bsr_val[bidx(base + 0, e, Bs)];
            m1 += W.fem_bsr_val[bidx(base + 1, e, Bs)];
            m2 += W.fem_bsr_val[bidx(base + 2, e, Bs)];
            m3 += W.fem_bsr_val[bidx(base + 3, e, Bs)];
            m4 += W.fem_bsr_val[bidx(base + 4, e, Bs)];
            m5 += W.fem_bsr_val[bidx(base + 5, e, Bs)];
            m6 += W.fem_bsr_val[bidx(base + 6, e, Bs)];
            m7 += W.fem_bsr_val[bidx(base + 7, e, Bs)];
            m8 += W.fem_bsr_val[bidx(base + 8, e, Bs)];
        }

        if(br == bc)
        {
            if constexpr(LEVEL == 1)
            {
                const int c0 = T.l1_diag_l0_cluster[c * 16 + br];
                if(c0 >= 0)
                {
                    const int lv = T.l0_slot_to_fem_vert[c0 * 16 + ty];
                    if(lv >= 0 && T.boundary_type[T.fem_vert_offset + lv] == 0)
                    {
                        const size_t dbase = static_cast<size_t>(lv) * 9;
                        m0 += W.fem_contact_diag[bidx(dbase + 0, e, Bs)];
                        m1 += W.fem_contact_diag[bidx(dbase + 1, e, Bs)];
                        m2 += W.fem_contact_diag[bidx(dbase + 2, e, Bs)];
                        m3 += W.fem_contact_diag[bidx(dbase + 3, e, Bs)];
                        m4 += W.fem_contact_diag[bidx(dbase + 4, e, Bs)];
                        m5 += W.fem_contact_diag[bidx(dbase + 5, e, Bs)];
                        m6 += W.fem_contact_diag[bidx(dbase + 6, e, Bs)];
                        m7 += W.fem_contact_diag[bidx(dbase + 7, e, Bs)];
                        m8 += W.fem_contact_diag[bidx(dbase + 8, e, Bs)];
                    }
                }
            }
            else
            {
                const int c1 = T.l2_diag_l1_cluster[c * 16 + br];
                if(c1 >= 0)
                {
                    const int c0 = T.l1_diag_l0_cluster[c1 * 16 + ty];
                    if(c0 >= 0)
                    {
                        for(int s0i = 0; s0i < 16; ++s0i)
                        {
                            const int lv = T.l0_slot_to_fem_vert[c0 * 16 + s0i];
                            if(lv >= 0 && T.boundary_type[T.fem_vert_offset + lv] == 0)
                            {
                                const size_t dbase = static_cast<size_t>(lv) * 9;
                                m0 += W.fem_contact_diag[bidx(dbase + 0, e, Bs)];
                                m1 += W.fem_contact_diag[bidx(dbase + 1, e, Bs)];
                                m2 += W.fem_contact_diag[bidx(dbase + 2, e, Bs)];
                                m3 += W.fem_contact_diag[bidx(dbase + 3, e, Bs)];
                                m4 += W.fem_contact_diag[bidx(dbase + 4, e, Bs)];
                                m5 += W.fem_contact_diag[bidx(dbase + 5, e, Bs)];
                                m6 += W.fem_contact_diag[bidx(dbase + 6, e, Bs)];
                                m7 += W.fem_contact_diag[bidx(dbase + 7, e, Bs)];
                                m8 += W.fem_contact_diag[bidx(dbase + 8, e, Bs)];
                            }
                        }
                    }
                }
            }
        }
    }

    s_m[ty][0][tx] = m0; s_m[ty][1][tx] = m1; s_m[ty][2][tx] = m2;
    s_m[ty][3][tx] = m3; s_m[ty][4][tx] = m4; s_m[ty][5][tx] = m5;
    s_m[ty][6][tx] = m6; s_m[ty][7][tx] = m7; s_m[ty][8][tx] = m8;
    __syncthreads();

    if(e >= 0 && ty < 9)
    {
        double sum_m = 0.0;
#pragma unroll
        for(int k = 0; k < 16; ++k)
            sum_m = __dadd_rn(sum_m, s_m[k][ty][tx]);
        double* dst = (LEVEL == 1) ? W.mas_l1_mat : W.mas_l2_mat;
        dst[bidx(static_cast<size_t>(cs) * 9 + ty, e, Bs)] = sum_m;
    }
}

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
                v = W.mas_l1_mat[bidx((static_cast<size_t>(c) * 136 + sym) * 9 + sr * 3 + sc, e, Bs)];
            }
            else
            {
                v = W.mas_l2_mat[bidx((static_cast<size_t>(c) * 136 + sym) * 9 + sr * 3 + sc, e, Bs)];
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

static constexpr int MAX_SMEM_ABD_BODIES = 40;

// Exact Zero-Fill Sparse Tree Block-Schur ABD Factorization (leaves -> roots, dim3(8, 12), STACK: 0!)
__global__ void k_batched_abd_tree_factor(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_M[8][12][25];
    __shared__ double s_dmax[8][12];

    const int  tx     = threadIdx.x;  // 0..7 (world lane)
    const int  ty     = threadIdx.y;  // 0..11 (row inside 12x12 block)
    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const bool active = (e >= 0);
    const int  Bs     = W.B_stride;

    if(active)
    {
        for(int b = 0; b < T.abd_body_num; ++b)
        {
            const size_t out_row = static_cast<size_t>(b) * 144 + ty * 12;
            if(T.abd_is_fixed[b])
            {
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    W.abd_precond_inv[bidx(out_row + c, e, Bs)] = 0.0;
            }
            else
            {
                const size_t d_row = static_cast<size_t>(T.abd_bsr_diag_slot[b]) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                {
                    W.abd_precond_inv[bidx(out_row + c, e, Bs)] =
                        W.abd_bsr_val[bidx(d_row + c, e, Bs)]
                        + W.abd_contact_diag[bidx(out_row + c, e, Bs)];
                }
            }
        }
    }
    __syncthreads();

    for(int idx = 0; idx < T.abd_body_num; ++idx)
    {
        const int b = T.abd_tree_order[idx];
        if(T.abd_is_fixed[b]) continue;

        const size_t b_base = static_cast<size_t>(b) * 144;
        if(active)
        {
#pragma unroll
            for(int c = 0; c < 12; ++c)
                s_M[tx][ty][c] = W.abd_precond_inv[bidx(b_base + ty * 12 + c, e, Bs)];
        }
        else
        {
#pragma unroll
            for(int c = 0; c < 12; ++c)
                s_M[tx][ty][c] = (ty == c) ? 1.0 : 0.0;
        }
        __syncthreads();

#pragma unroll
        for(int c = 0; c < 12; ++c)
        {
            if(c > ty)
            {
                const double avg = 0.5 * (s_M[tx][ty][c] + s_M[tx][c][ty]);
                s_M[tx][ty][c]   = avg;
                s_M[tx][c][ty]   = avg;
            }
            s_M[tx][ty][12 + c] = (ty == c) ? 1.0 : 0.0;
        }
        s_dmax[tx][ty] = fabs(s_M[tx][ty][ty]);
        __syncthreads();

        if(ty == 0)
        {
            double dm = 1.0e-12;
#pragma unroll
            for(int r = 0; r < 12; ++r)
                if(s_dmax[tx][r] > dm) dm = s_dmax[tx][r];
            s_dmax[tx][0] = dm;
        }
        __syncthreads();
        const double eps_piv = 1.0e-11 * s_dmax[tx][0];

        for(int k = 0; k < 12; ++k)
        {
            if(ty == k)
            {
                double pv = s_M[tx][k][k];
                if(!(pv > eps_piv)) pv = eps_piv;
                const double inv_pv = 1.0 / pv;
                s_M[tx][k][k]       = 1.0;
                for(int j = k + 1; j < 24; ++j)
                    s_M[tx][k][j] *= inv_pv;
            }
            __syncthreads();
            if(ty != k)
            {
                const double f = s_M[tx][ty][k];
                s_M[tx][ty][k] = 0.0;
                if(f != 0.0)
                {
                    for(int j = k + 1; j < 24; ++j)
                        s_M[tx][ty][j] -= f * s_M[tx][k][j];
                }
            }
            __syncthreads();
        }

#pragma unroll
        for(int c = 0; c < 12; ++c)
        {
            if(c > ty)
            {
                const double avg    = 0.5 * (s_M[tx][ty][12 + c] + s_M[tx][c][12 + ty]);
                s_M[tx][ty][12 + c] = avg;
                s_M[tx][c][12 + ty] = avg;
            }
        }
        __syncthreads();

        if(active)
        {
#pragma unroll
            for(int c = 0; c < 12; ++c)
                W.abd_precond_inv[bidx(b_base + ty * 12 + c, e, Bs)] = s_M[tx][ty][12 + c];
        }

        const int p = T.abd_tree_parent[idx];
        if(p >= 0 && !T.abd_is_fixed[p])
        {
            const int slot_bp = T.abd_tree_slot_bp[idx];
            const int slot_pb = T.abd_tree_slot_pb[idx];
            if(active)
            {
                const size_t bp_base = static_cast<size_t>(slot_bp) * 144;
                for(int j = 0; j < 12; ++j)
                {
                    double u_ij = 0.0;
#pragma unroll
                    for(int k = 0; k < 12; ++k)
                        u_ij += s_M[tx][ty][12 + k] * W.abd_bsr_val[bidx(bp_base + k * 12 + j, e, Bs)];
                    s_M[tx][ty][j] = u_ij;
                }
            }
            __syncthreads();

            if(active)
            {
                const size_t pb_row = static_cast<size_t>(slot_pb) * 144 + ty * 12;
                const size_t p_row  = static_cast<size_t>(p) * 144 + ty * 12;
#pragma unroll
                for(int k = 0; k < 12; ++k)
                    s_M[tx][ty][12 + k] = W.abd_bsr_val[bidx(pb_row + k, e, Bs)];
                for(int j = 0; j < 12; ++j)
                {
                    double sub = 0.0;
#pragma unroll
                    for(int k = 0; k < 12; ++k)
                        sub += s_M[tx][ty][12 + k] * s_M[tx][k][j];
                    W.abd_precond_inv[bidx(p_row + j, e, Bs)] -= sub;
                }
            }
            __syncthreads();
        }
    }
}

// Exact Zero-Fill Sparse Tree Block-Schur ABD Solve (<= 40 bodies, FP64, dim3(8, 12), STACK: 0!)
__global__ void k_pcg_apply_abd_tree_smem(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs,
                                          bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_z[MAX_SMEM_ABD_BODIES][12][9];
    __shared__ double s_v[12][9];

    const int  tx     = threadIdx.x;  // 0..7
    const int  ty     = threadIdx.y;  // 0..11
    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]));
    const int  Bs     = W.B_stride;

    for(int b = 0; b < T.abd_body_num; ++b)
    {
        double val = 0.0;
        if(active)
        {
            val = is_init ? W.rhs_grad[bidx(b * 12 + ty, e, Bs)]
                          : W.cg_r[bidx(b * 12 + ty, e, Bs)];
            if(is_init)
            {
                W.cg_x[bidx(b * 12 + ty, e, Bs)] = 0.0;
                W.cg_r[bidx(b * 12 + ty, e, Bs)] = val;
            }
            if(T.abd_is_fixed[b])
                val = 0.0;
        }
        s_z[b][ty][tx] = val;
    }
    __syncthreads();

    // Upward sweep (leaves -> roots): u_b = S_b * r_tilde_b; r_tilde_p -= H_{p,b} * u_b
    for(int idx = 0; idx < T.abd_body_num; ++idx)
    {
        const int b = T.abd_tree_order[idx];
        if(T.abd_is_fixed[b]) continue;

        double u_b = 0.0;
        if(active)
        {
            const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                u_b += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_z[b][c][tx];
        }
        __syncthreads();
        s_z[b][ty][tx] = u_b;
        __syncthreads();

        const int p = T.abd_tree_parent[idx];
        if(p >= 0 && !T.abd_is_fixed[p])
        {
            if(active)
            {
                const size_t pb_base = static_cast<size_t>(T.abd_tree_slot_pb[idx]) * 144 + ty * 12;
                double       sub     = 0.0;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    sub += W.abd_bsr_val[bidx(pb_base + c, e, Bs)] * s_z[b][c][tx];
                s_z[p][ty][tx] -= sub;
            }
            __syncthreads();
        }
    }

    // Downward sweep (roots -> leaves): z_b = u_b - S_b * (H_{b,p} * z_p)
    for(int idx = T.abd_body_num - 1; idx >= 0; --idx)
    {
        const int b = T.abd_tree_order[idx];
        if(T.abd_is_fixed[b]) continue;
        const int p = T.abd_tree_parent[idx];
        if(p < 0 || T.abd_is_fixed[p]) continue;

        double w_b = 0.0;
        if(active)
        {
            const size_t bp_base = static_cast<size_t>(T.abd_tree_slot_bp[idx]) * 144 + ty * 12;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                w_b += W.abd_bsr_val[bidx(bp_base + c, e, Bs)] * s_z[p][c][tx];
        }
        s_v[ty][tx] = w_b;
        __syncthreads();

        if(active)
        {
            const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
            double       corr  = 0.0;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                corr += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_v[c][tx];
            s_z[b][ty][tx] -= corr;
        }
        __syncthreads();
    }

    if(active)
    {
        for(int b = 0; b < T.abd_body_num; ++b)
            W.cg_z[bidx(b * 12 + ty, e, Bs)] = s_z[b][ty][tx];
    }
}

// Fast Shared-Memory Resident dim3(8, 12) ABD SBSGS Preconditioner for articulated robots (<= 40 bodies, STACK: 0!)
__global__ void k_pcg_apply_abd_sbsgs_smem(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          envs,
                                           int                 n_envs,
                                           bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_z[MAX_SMEM_ABD_BODIES][12][9];
    __shared__ double s_v[12][9];

    const int  tx     = threadIdx.x;  // 0..7 (8 worlds per block -> 64-byte FP64 coalesced, 4x more SMs!)
    const int  ty     = threadIdx.y;  // 0..11 (DOF row inside 12x12 ABD block)
    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]));
    const int  Bs     = W.B_stride;

    // Forward sweep: (D + L) u = r (entirely resident in s_z with zero inner __syncthreads()!)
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
            if(!fixed_b)
            {
                const int r_beg = T.abd_bsr_row_ptr[b];
                const int r_end = T.abd_bsr_row_ptr[b + 1];
                for(int s = r_beg; s < r_end; ++s)
                {
                    const int col_b = T.abd_bsr_col_idx[s];
                    if(col_b >= b) break;
                    if(T.abd_is_fixed[col_b]) continue;
                    double       sub  = 0.0;
                    const size_t base = static_cast<size_t>(s) * 144 + ty * 12;
#pragma unroll
                    for(int c = 0; c < 12; ++c)
                        sub += W.abd_bsr_val[bidx(base + c, e, Bs)] * s_z[col_b][c][tx];
                    val -= sub;
                }
            }
        }

        s_v[ty][tx] = val;
        __syncthreads();

        double z_b = 0.0;
        if(active && !fixed_b)
        {
            const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                z_b += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_v[c][tx];
        }
        s_z[b][ty][tx] = z_b;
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
            if(active)
            {
                const size_t base = static_cast<size_t>(s) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    sum_u += W.abd_bsr_val[bidx(base + c, e, Bs)] * s_z[col_b][c][tx];
            }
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
                s_z[b][ty][tx] -= corr;
            }
            __syncthreads();
        }
    }

    if(active)
    {
        for(int b = 0; b < T.abd_body_num; ++b)
            W.cg_z[bidx(b * 12 + ty, e, Bs)] = s_z[b][ty][tx];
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
    if(e < 0 || (!is_init && W.cg_converged[e])) return;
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
    if(e < 0 || (!is_init && W.cg_converged[e])) return;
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
    if(e < 0) return;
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
    if(e < 0 || W.cg_converged[e]) return;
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
    if(e < 0 || W.cg_converged[e]) return;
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
    if(e < 0 || W.cg_converged[e]) return;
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
// Cooperative 32-lane strided ABD low-rank contact SpMV pullback (32x parallelism + 12x fewer index/dot loads, 0-ULP C1, STACK: 0!)
__global__ void k_pcg_lowrank_abd_pullback(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          envs,
                                           int                 n_envs)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_acc[32][12][9];

    const int tx = threadIdx.x;  // 0..7
    const int ty = threadIdx.y;  // 0..31
    const int b  = blockIdx.y;
    if(b >= T.abd_body_num) return;

    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const int  Bs     = W.B_stride;
    const bool active = (e >= 0 && !W.cg_converged[e] && W.lr_count[e] > 0 && !T.abd_is_fixed[b]);

    int beg = 0, end = 0;
    if(active)
    {
        beg = W.lr_blk_ptr[bidx(b, e, Bs)];
        end = W.lr_blk_ptr[bidx(b + 1, e, Bs)];
    }

    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0;
    double a6 = 0.0, a7 = 0.0, a8 = 0.0, a9 = 0.0, a10 = 0.0, a11 = 0.0;

    for(int p = beg + ty; p < end; p += 32)
    {
        const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
        const uint32_t k      = packed >> 2;
        const double   dot    = W.lr_dot[bidx(k, e, Bs)];
        if(dot == 0.0) continue;
        const double*  wbuf   = ((packed & 3u) == 0u) ? W.lr_abd_w0 : W.lr_abd_w1;
        const size_t   wb     = static_cast<size_t>(k) * 12;
        a0  += dot * wbuf[bidx(wb + 0,  e, Bs)];
        a1  += dot * wbuf[bidx(wb + 1,  e, Bs)];
        a2  += dot * wbuf[bidx(wb + 2,  e, Bs)];
        a3  += dot * wbuf[bidx(wb + 3,  e, Bs)];
        a4  += dot * wbuf[bidx(wb + 4,  e, Bs)];
        a5  += dot * wbuf[bidx(wb + 5,  e, Bs)];
        a6  += dot * wbuf[bidx(wb + 6,  e, Bs)];
        a7  += dot * wbuf[bidx(wb + 7,  e, Bs)];
        a8  += dot * wbuf[bidx(wb + 8,  e, Bs)];
        a9  += dot * wbuf[bidx(wb + 9,  e, Bs)];
        a10 += dot * wbuf[bidx(wb + 10, e, Bs)];
        a11 += dot * wbuf[bidx(wb + 11, e, Bs)];
    }

    s_acc[ty][0][tx]  = a0;  s_acc[ty][1][tx]  = a1;  s_acc[ty][2][tx]  = a2;  s_acc[ty][3][tx]  = a3;
    s_acc[ty][4][tx]  = a4;  s_acc[ty][5][tx]  = a5;  s_acc[ty][6][tx]  = a6;  s_acc[ty][7][tx]  = a7;
    s_acc[ty][8][tx]  = a8;  s_acc[ty][9][tx]  = a9;  s_acc[ty][10][tx] = a10; s_acc[ty][11][tx] = a11;
    __syncthreads();

    if(ty < 12 && end > beg)
    {
        double sum = 0.0;
#pragma unroll
        for(int lane = 0; lane < 32; ++lane)
            sum = __dadd_rn(sum, s_acc[lane][ty][tx]);
        W.cg_Ap[bidx(b * 12 + ty, e, Bs)] += sum;
    }
}

// Per-FEM-vertex deterministic low-rank contact SpMV pullback (STACK: 0!)
__global__ void k_pcg_lowrank_gather_pullback(DeviceSceneTemplate T,
                                              DeviceWorldState    W,
                                              const int*          envs,
                                              int                 n_envs)
{
    if(T.fem_vert_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || W.cg_converged[e] || W.lr_count[e] <= 0) return;

    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        {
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
    if(e < 0) return;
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
    if(e < 0 || W.cg_converged[e]) return;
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

// 16-chunk multi-SM parallel dx_all reconstruction, non-finite check, and max_move reduction: Part 1
__global__ void k_scan_dir_and_max_move_chunks(DeviceSceneTemplate T,
                                               DeviceWorldState    W,
                                               const int*          envs,
                                               int                 n_envs)
{
    __shared__ double s_max[16][9];
    __shared__ int    s_bad[16][9];

    const int tx      = threadIdx.x;  // 0..7
    const int ty      = threadIdx.y;  // 0..15
    const int chunk   = blockIdx.y;   // 0..15
    const int lane    = chunk * 16 + ty;
    const int ai      = blockIdx.x * 8 + tx;
    const int e       = (ai < n_envs) ? envs[ai] : -1;
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    int    bad   = 0;
    double lmax2 = 0.0;

    if(e >= 0)
    {
        for(int i = lane; i < T.total_dofs; i += 256)
        {
            if(!isfinite(W.cg_x[bidx(i, e, Bs)]))
                bad = 1;
        }

        for(int v = lane; v < T.num_verts; v += 256)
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
        for(int k = 0; k < 16; ++k)
        {
            any_bad |= s_bad[k][tx];
            if(s_max[k][tx] > gmax2) gmax2 = s_max[k][tx];
        }
        W.energy_part[bidx(16 + chunk, e, Bs)] = gmax2;
        W.energy_inf[bidx(chunk, e, Bs)]       = any_bad;
    }
}

// Part 2: finalize max_move and quarantine check across 16 chunks
__global__ void k_scan_dir_and_max_move_finalize(DeviceSceneTemplate T,
                                                 DeviceWorldState    W,
                                                 const int*          envs,
                                                 int                 n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    int    any_bad = 0;
    double gmax2   = 0.0;
#pragma unroll
    for(int c = 0; c < 16; ++c)
    {
        any_bad |= W.energy_inf[bidx(c, e, Bs)];
        const double v = W.energy_part[bidx(16 + c, e, Bs)];
        if(v > gmax2) gmax2 = v;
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

// Apply trial step x = x_temp - alpha * cg_x (x_all reconstructed in parallel via k_reconstruct_x_all!)
__global__ void k_apply_trial_step(DeviceSceneTemplate T,
                                   DeviceWorldState    W,
                                   const int*          envs,
                                   int                 n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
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
    }
}

// Revert unaccepted worlds back to (fem_x_temp, abd_q_temp) when line search exhausts cap
__global__ void k_revert_to_ls_temp(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          envs,
                                    int                 n_envs)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e  = envs[ai];
    const int Bs = W.B_stride;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        st_vec3(W.fem_x, lv, e, Bs, ld_vec3(W.fem_x_temp, lv, e, Bs));
    }
    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        st_q12(W.abd_q, b, e, Bs, ld_q12(W.abd_q_temp, b, e, Bs));
    }
    if(blockIdx.y == 0 && threadIdx.y == 0)
    {
        W.e0_valid[e]      = 0;
        W.step_done_now[e] = 1;
        W.status[e]        = 2;
    }
}

// 16-chunk multi-SM deterministic Incremental Potential evaluation (256 threads/world across 16..256 SMs, STACK: 0!)
__global__ void k_eval_total_energy_chunks(DeviceSceneTemplate T,
                                           DeviceWorldState    W,
                                           const int*          envs,
                                           int                 n_envs,
                                           bool                is_trial)
{
    __shared__ double s_e[16][9];
    __shared__ double s_d2[16][9];
    __shared__ int    s_inf[16][9];

    const int tx    = threadIdx.x;  // 0..7
    const int ty    = threadIdx.y;  // 0..15
    const int chunk = blockIdx.y;   // 0..15
    const int lane  = chunk * 16 + ty;
    const int ai    = blockIdx.x * 8 + tx;
    const int e     = (ai < n_envs) ? envs[ai] : -1;
    const int Bs    = W.B_stride;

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
            for(int sv_i = lane; sv_i < T.num_surf_verts; sv_i += 256)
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
        for(int lv = lane; lv < T.fem_vert_num; lv += 256)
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
        for(int b = lane; b < T.abd_body_num; b += 256)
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
        for(int jid = lane; jid < T.num_joints; jid += 256)
        {
            const JointConstraintGPUData jnt = T.joints[jid];
            const Vector12               qp  = ld_q12(W.abd_q, jnt.parent_body_id, e, Bs);
            const Vector12               qc  = ld_q12(W.abd_q, jnt.child_body_id, e, Bs);
            esum += joint_constraint_energy(jnt, qp, qc, T.joint_strength_ratio);
        }
        for(int rid = lane; rid < T.num_rev_drives; rid += 256)
        {
            const RevoluteDrivingGPUData drv = get_rev_drive_env(T, W, rid, e);
            const Vector12               qp  = ld_q12(W.abd_q, drv.parent_body_id, e, Bs);
            const Vector12               qc  = ld_q12(W.abd_q, drv.child_body_id, e, Bs);
            esum += revolute_driving_energy(drv, qp, qc) + revolute_limit_energy(drv, qp, qc);
        }
        for(int pjid = lane; pjid < T.num_pris_joints; pjid += 256)
        {
            const PrismaticJointGPUData pj = get_pris_joint_env(T, W, pjid, e);
            const Vector12              qp = ld_q12(W.abd_q, pj.parent_body_id, e, Bs);
            const Vector12              qc = ld_q12(W.abd_q, pj.child_body_id, e, Bs);
            const double                K  = T.prismatic_strength_ratio
                              * (T.abd_scalar_mass[pj.parent_body_id]
                                 + T.abd_scalar_mass[pj.child_body_id]);
            esum += prismatic_constraint_energy(pj, qp, qc, K);
        }
        for(int pdid = lane; pdid < T.num_pris_drives; pdid += 256)
        {
            const PrismaticDrivingGPUData drv = get_pris_drive_env(T, W, pdid, e);
            const Vector12                qp  = ld_q12(W.abd_q, drv.parent_body_id, e, Bs);
            const Vector12                qc  = ld_q12(W.abd_q, drv.child_body_id, e, Bs);
            esum += prismatic_driving_energy(drv, qp, qc) + prismatic_limit_energy(drv, qp, qc);
        }
        // 4b. ABD variational permanent-magnet dipole energy (x dt^2 * env_magnet_scale[e])
        if(T.num_mag_pairs > 0)
        {
            const double mscale = W.env_magnet_scale ? W.env_magnet_scale[e] : T.mag_scale;
            if(mscale != 0.0)
            {
                double emag = 0.0;
                for(int pid = lane; pid < T.num_mag_pairs; pid += 256)
                {
                    const MagneticDipolePairGPU pair = T.mag_pairs[pid];
                    const MagneticSubDipoleGPU  da   = T.mag_dipoles[pair.idx_a];
                    const MagneticSubDipoleGPU  db   = T.mag_dipoles[pair.idx_b];
                    double qA[12], qB[12];
#pragma unroll
                    for(int d = 0; d < 12; ++d)
                    {
                        qA[d] = W.abd_q[bidx(pair.body_a * 12 + d, e, Bs)];
                        qB[d] = W.abd_q[bidx(pair.body_b * 12 + d, e, Bs)];
                    }
                    double3 xa, ma, xb, mb;
                    eval_abd_subdipole_pos_mom(qA, da.xbar, da.mbar, xa, ma);
                    eval_abd_subdipole_pos_mom(qB, db.xbar, db.mbar, xb, mb);
                    const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);
                    emag += eval_dipole_pair_energy(r, ma, mb, T.mag_eps, T.mag_r_on, T.mag_r_off);
                }
                esum += dt2 * mscale * emag;
            }
        }

        // 5. Volumetric SNK1 FEM tets (scaled by dt^2)
        double e_elas = 0.0;
        for(int tid = lane; tid < T.num_fem_tets; tid += 256)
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

        // 6. Cloth shell triangles (Baraff-Witkin or NeoHookeanShell2D) & bending hinges (scaled by dt^2)
        for(int tid = lane; tid < T.num_tris; tid += 256)
        {
            const uint3   tri     = T.tris[tid];
            const double3 vloc[3] = {ld_vec3(W.x_all, tri.x, e, Bs),
                                     ld_vec3(W.x_all, tri.y, e, Bs),
                                     ld_vec3(W.x_all, tri.z, e, Bs)};
            if(T.use_neohookean_shell)
            {
                e_elas += __cal_NeoHookeanShell2D_energy(vloc,
                                                         make_uint3(0, 1, 2),
                                                         T.tri_dm_inv[tid],
                                                         T.tri_area[tid],
                                                         T.cloth_mu,
                                                         T.cloth_lambda);
            }
            else
            {
                e_elas += __cal_BaraffWitkinStretch_energy(vloc,
                                                           make_uint3(0, 1, 2),
                                                           T.tri_dm_inv[tid],
                                                           T.tri_area[tid],
                                                           T.cloth_stretch_stiff,
                                                           T.cloth_shear_stiff,
                                                           T.strain_rate);
            }
        }
        if(T.bend_stiff > 0.0 && (T.quad_bending_Q || T.use_dihedral_bending))
        {
            for(int hid = lane; hid < T.num_hinges; hid += 256)
            {
                const uint2 adj = T.tri_edge_adj[hid];
                if(adj.y == static_cast<uint32_t>(-1)) continue;
                const uint2   ed   = T.tri_edges[hid];
                const double3 x[4] = {ld_vec3(W.x_all, ed.x, e, Bs),
                                      ld_vec3(W.x_all, ed.y, e, Bs),
                                      ld_vec3(W.x_all, adj.x, e, Bs),
                                      ld_vec3(W.x_all, adj.y, e, Bs)};
                if(T.use_dihedral_bending && T.hinge_rest_theta && T.hinge_ds_weight)
                {
                    double  th = 0.0;
                    double3 dg0, dg1, dg2, dg3;
                    if(eval_dihedral_angle_and_grad(x[0], x[1], x[2], x[3], th, false, dg0, dg1, dg2, dg3))
                    {
                        constexpr double TWO_PI = 2.0 * 3.14159265358979323846;
                        double           dth    = th - T.hinge_rest_theta[hid];
                        dth                     = dth - TWO_PI * round(dth / TWO_PI);
                        e_elas += T.hinge_ds_weight[hid] * T.bend_stiff * dth * dth;
                    }
                }
                else
                {
                    const double len = __GEIGEN__::__norm(
                        __GEIGEN__::__minus(T.rest_vertices[ed.x], T.rest_vertices[ed.y]));
                    const Eigen::Matrix4d Q    = T.quad_bending_Q[hid];
                    double                qsum = 0.0;
                    for(int i = 0; i < 4; ++i)
                        for(int j = 0; j < 4; ++j)
                            qsum += Q(i, j) * (x[i].x * x[j].x + x[i].y * x[j].y + x[i].z * x[j].z);
                    e_elas += 0.5 * T.bend_stiff * len * qsum;
                }
            }
        }
        esum += dt2 * e_elas;

        // 7. Surface-surface RANK=2 IPC barrier energy
        const int n_dcd = W.dcd_count[e];
        for(int idx = lane; idx < n_dcd; idx += 256)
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
        for(int i = lane; i < ng; i += 256)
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
        if(has_surf_friction(T))
        {
            const int n_fric = W.fric_count[e];
            auto      vdiff  = [&](uint32_t v) -> double3 {
                return __GEIGEN__::__minus(ld_vec3(W.x_all, v, e, Bs),
                                           ld_vec3(W.x_prev_all, v, e, Bs));
            };
            for(int idx = lane; idx < n_fric; idx += 256)
            {
                const int4                   M     = W.fric_pairs[bidx(idx, e, Bs)];
                const double                 lastH = W.fric_lastH[bidx(idx, e, Bs)];
                const double                 mu    = get_pair_mu(T, M);
                if(lastH <= 0.0 || mu <= 0.0) continue;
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
                esum += mu * lastH * f0;
            }
        }

        // 10. Lagged ground friction energy
        if(has_gd_friction(T))
        {
            const int ngf = W.fric_gd_count[e];
            for(int i = lane; i < ngf; i += 256)
            {
                const uint32_t vid   = W.fric_gd_verts[bidx(i, e, Bs)];
                const double   lastH = W.fric_gd_lastH[bidx(i, e, Bs)];
                const double   mu_gd = get_vert_gd_mu(T, vid);
                if(lastH <= 0.0 || mu_gd <= 0.0) continue;
                const double3 vd = __GEIGEN__::__minus(ld_vec3(W.x_all, vid, e, Bs),
                                                       ld_vec3(W.x_prev_all, vid, e, Bs));
                const double3 vp = __GEIGEN__::__minus(
                    vd, __GEIGEN__::__s_vec_multiply(nrm, __GEIGEN__::__v_vec_dot(vd, nrm)));
                const double vp2 = __GEIGEN__::__squaredNorm(vp);
                double f0_0;
                bfric::f0_SF(0.0, eps, f0_0);
                double egf = 0.0;
                if(vp2 > eps2)
                {
                    egf = lastH * (sqrt(vp2) - f0_0);
                }
                else
                {
                    double f0;
                    bfric::f0_SF(vp2, eps, f0);
                    egf = lastH * (f0 - f0_0);
                }
                esum += mu_gd * egf;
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
        double c_e  = 0.0;
        double c_d2 = 1.0e30;
        int    c_in = 0;
#pragma unroll
        for(int k = 0; k < 16; ++k)
        {
            c_e = __dadd_rn(c_e, s_e[k][tx]);
            if(s_d2[k][tx] < c_d2) c_d2 = s_d2[k][tx];
            c_in |= s_inf[k][tx];
        }
        W.energy_part[bidx(chunk, e, Bs)]      = c_e;
        W.energy_part[bidx(16 + chunk, e, Bs)] = c_d2;
        W.energy_inf[bidx(chunk, e, Bs)]       = c_in;
    }
}

// Deterministic c = 0..15 chunk reduction into E0 or E1 (0-ULP C1!)
__global__ void k_eval_total_energy_finalize(DeviceWorldState W,
                                             const int*       envs,
                                             int              n_envs,
                                             bool             is_trial)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(!(is_trial || !W.e0_valid[e]) || (W.overflow_mask[e] & 1) != 0) return;

    const int Bs     = W.B_stride;
    double    tot_e  = 0.0;
    double    min_d2 = 1.0e30;
    int       any_in = 0;
#pragma unroll
    for(int c = 0; c < 16; ++c)
    {
        tot_e = __dadd_rn(tot_e, W.energy_part[bidx(c, e, Bs)]);
        const double d2 = W.energy_part[bidx(16 + c, e, Bs)];
        if(d2 < min_d2) min_d2 = d2;
        any_in |= W.energy_inf[bidx(c, e, Bs)];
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

// ============================================================================
// 5b. v0.9.2 RL Zero-Copy Views, GPU Controls, FK State Takeover, & FP32 PCG
// ============================================================================

__device__ __forceinline__ int read_env_id(const void* d_ids, int idx, bool is_i64)
{
    if(!d_ids) return idx;
    return is_i64 ? static_cast<int>(static_cast<const int64_t*>(d_ids)[idx])
                  : static_cast<const int32_t*>(d_ids)[idx];
}

// Scalar-register 5-step Higham polar decomposition R = polar(F) in SO(3) (STACK: 0!)
__device__ __forceinline__ void mat3_polar_higham5(double  f00, double  f01, double  f02,
                                                   double  f10, double  f11, double  f12,
                                                   double  f20, double  f21, double  f22,
                                                   double& r00, double& r01, double& r02,
                                                   double& r10, double& r11, double& r12,
                                                   double& r20, double& r21, double& r22)
{
    r00 = f00; r01 = f01; r02 = f02;
    r10 = f10; r11 = f11; r12 = f12;
    r20 = f20; r21 = f21; r22 = f22;

#pragma unroll
    for(int it = 0; it < 5; ++it)
    {
        const double c00 = r11 * r22 - r12 * r21;
        const double c01 = r12 * r20 - r10 * r22;
        const double c02 = r10 * r21 - r11 * r20;
        const double det = r00 * c00 + r01 * c01 + r02 * c02;
        if(!isfinite(det) || fabs(det) < 1.0e-12)
        {
            r00 = 1.0; r01 = 0.0; r02 = 0.0;
            r10 = 0.0; r11 = 1.0; r12 = 0.0;
            r20 = 0.0; r21 = 0.0; r22 = 1.0;
            return;
        }
        const double inv_det = 1.0 / det;
        const double c10 = r02 * r21 - r01 * r22;
        const double c11 = r00 * r22 - r02 * r20;
        const double c12 = r01 * r20 - r00 * r21;
        const double c20 = r01 * r12 - r02 * r11;
        const double c21 = r02 * r10 - r00 * r12;
        const double c22 = r00 * r11 - r01 * r10;

        // Cofactor matrix / det IS R^{-T}!
        r00 = 0.5 * (r00 + c00 * inv_det);
        r01 = 0.5 * (r01 + c01 * inv_det);
        r02 = 0.5 * (r02 + c02 * inv_det);
        r10 = 0.5 * (r10 + c10 * inv_det);
        r11 = 0.5 * (r11 + c11 * inv_det);
        r12 = 0.5 * (r12 + c12 * inv_det);
        r20 = 0.5 * (r20 + c20 * inv_det);
        r21 = 0.5 * (r21 + c21 * inv_det);
        r22 = 0.5 * (r22 + c22 * inv_det);
    }
    if(r00 * (r11 * r22 - r12 * r21) + r01 * (r12 * r20 - r10 * r22)
       + r02 * (r10 * r21 - r11 * r20) < 0.0)
    {
        r02 = -r02; r12 = -r12; r22 = -r22;
    }
}

__device__ __forceinline__ void mat3_to_quat_wxyz(double r00, double r01, double r02,
                                                  double r10, double r11, double r12,
                                                  double r20, double r21, double r22,
                                                  float& qw, float& qx, float& qy, float& qz)
{
    double       w, x, y, z;
    const double tr = r00 + r11 + r22;
    if(tr > 0.0)
    {
        const double s = sqrt(tr + 1.0) * 2.0;
        w = 0.25 * s;
        x = (r21 - r12) / s;
        y = (r02 - r20) / s;
        z = (r10 - r01) / s;
    }
    else if(r00 > r11 && r00 > r22)
    {
        const double s = sqrt(1.0 + r00 - r11 - r22) * 2.0;
        w = (r21 - r12) / s;
        x = 0.25 * s;
        y = (r01 + r10) / s;
        z = (r02 + r20) / s;
    }
    else if(r11 > r22)
    {
        const double s = sqrt(1.0 + r11 - r00 - r22) * 2.0;
        w = (r02 - r20) / s;
        x = (r01 + r10) / s;
        y = 0.25 * s;
        z = (r12 + r21) / s;
    }
    else
    {
        const double s = sqrt(1.0 + r22 - r00 - r11) * 2.0;
        w = (r10 - r01) / s;
        x = (r02 + r20) / s;
        y = (r12 + r21) / s;
        z = 0.25 * s;
    }
    const double nrm = rsqrt(fmax(w * w + x * x + y * y + z * z, 1.0e-30));
    const double sgn = (w < 0.0) ? -nrm : nrm;
    qw = static_cast<float>(w * sgn);
    qx = static_cast<float>(x * sgn);
    qy = static_cast<float>(y * sgn);
    qz = static_cast<float>(z * sgn);
}

__device__ __forceinline__ Matrix3x3 quat_wxyz_to_mat3(double w, double x, double y, double z)
{
    const double inv = rsqrt(fmax(w * w + x * x + y * y + z * z, 1.0e-30));
    w *= inv; x *= inv; y *= inv; z *= inv;
    Matrix3x3 R;
    R(0, 0) = 1.0 - 2.0 * (y * y + z * z);
    R(0, 1) = 2.0 * (x * y - z * w);
    R(0, 2) = 2.0 * (x * z + y * w);
    R(1, 0) = 2.0 * (x * y + z * w);
    R(1, 1) = 1.0 - 2.0 * (x * x + z * z);
    R(1, 2) = 2.0 * (y * z - x * w);
    R(2, 0) = 2.0 * (x * z - y * w);
    R(2, 1) = 2.0 * (y * z + x * w);
    R(2, 2) = 1.0 - 2.0 * (x * x + y * y);
    return R;
}

__device__ __forceinline__ Matrix3x3 rodrigues_axis_angle(const Vector3& u, double th)
{
    const double c  = cos(th);
    const double s  = sin(th);
    const double oc = 1.0 - c;
    Matrix3x3    R;
    R(0, 0) = c + u.x() * u.x() * oc;
    R(0, 1) = u.x() * u.y() * oc - u.z() * s;
    R(0, 2) = u.x() * u.z() * oc + u.y() * s;
    R(1, 0) = u.y() * u.x() * oc + u.z() * s;
    R(1, 1) = c + u.y() * u.y() * oc;
    R(1, 2) = u.y() * u.z() * oc - u.x() * s;
    R(2, 0) = u.z() * u.x() * oc - u.y() * s;
    R(2, 1) = u.z() * u.y() * oc + u.x() * s;
    R(2, 2) = c + u.z() * u.z() * oc;
    return R;
}

__global__ void k_sync_rl_vertices_view(DeviceSceneTemplate T,
                                        DeviceWorldState    W,
                                        const int*          metis_to_input,
                                        float*              out_BxVx3)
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
        out_BxVx3[base + 0] = static_cast<float>(p.x);
        out_BxVx3[base + 1] = static_cast<float>(p.y);
        out_BxVx3[base + 2] = static_cast<float>(p.z);
    }
}

__global__ void k_sync_rl_fem_views(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          metis_to_input,
                                    float*              out_pos_BxFvx3,
                                    float*              out_vel_BxFvx3)
{
    if(T.fem_vert_num <= 0) return;
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= W.B) return;
    const int Bs = W.B_stride;
    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        const int    mv  = T.fem_vert_offset + lv;
        const int    iv  = metis_to_input ? metis_to_input[mv] : mv;
        const int    u_l = iv - T.fem_vert_offset;
        if(u_l < 0 || u_l >= T.fem_vert_num) continue;
        const double3 p    = ld_vec3(W.fem_x, lv, e, Bs);
        const double3 v    = ld_vec3(W.fem_v, lv, e, Bs);
        const size_t  base = (static_cast<size_t>(e) * T.fem_vert_num + u_l) * 3;
        out_pos_BxFvx3[base + 0] = static_cast<float>(p.x);
        out_pos_BxFvx3[base + 1] = static_cast<float>(p.y);
        out_pos_BxFvx3[base + 2] = static_cast<float>(p.z);
        out_vel_BxFvx3[base + 0] = static_cast<float>(v.x);
        out_vel_BxFvx3[base + 1] = static_cast<float>(v.y);
        out_vel_BxFvx3[base + 2] = static_cast<float>(v.z);
    }
}

__global__ void k_sync_rl_abd_views(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    float*              out_pose_BxNbx7,
                                    float*              out_vel_BxNbx6)
{
    if(T.abd_body_num <= 0) return;
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= W.B) return;
    const int Bs = W.B_stride;
    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        const Vector12  q   = ld_q12(W.abd_q, b, e, Bs);
        const Vector12  qv  = ld_q12(W.abd_q_v, b, e, Bs);
        const Matrix3x3 A   = extract_A(q);
        const Matrix3x3 dA  = extract_A(qv);
        const double3   xbr = T.abd_ref_xbar ? T.abd_ref_xbar[b] : make_double3(0.0, 0.0, 0.0);
        const Vector3   xb(xbr.x, xbr.y, xbr.z);

        const Vector3 pos = q.head<3>() + A * xb;
        const Vector3 vel = qv.head<3>() + dA * xb;

        Matrix3x3 A0_inv = Matrix3x3::Identity();
        Matrix3x3 R0     = Matrix3x3::Identity();
        if(T.abd_A0_inv)
        {
            for(int r = 0; r < 3; ++r)
                for(int c = 0; c < 3; ++c)
                    A0_inv(r, c) = T.abd_A0_inv[b * 9 + r * 3 + c];
        }
        if(T.abd_ref_R0)
        {
            for(int r = 0; r < 3; ++r)
                for(int c = 0; c < 3; ++c)
                    R0(r, c) = T.abd_ref_R0[b * 9 + r * 3 + c];
        }

        const Matrix3x3 F  = A * A0_inv;
        const Matrix3x3 dF = dA * A0_inv;
        double r00, r01, r02, r10, r11, r12, r20, r21, r22;
        mat3_polar_higham5(F(0,0), F(0,1), F(0,2),
                           F(1,0), F(1,1), F(1,2),
                           F(2,0), F(2,1), F(2,2),
                           r00, r01, r02, r10, r11, r12, r20, r21, r22);
        Matrix3x3 Rp;
        Rp(0,0)=r00; Rp(0,1)=r01; Rp(0,2)=r02;
        Rp(1,0)=r10; Rp(1,1)=r11; Rp(1,2)=r12;
        Rp(2,0)=r20; Rp(2,1)=r21; Rp(2,2)=r22;

        const Matrix3x3 Rw = Rp * R0;
        float qw, qx, qy, qz;
        mat3_to_quat_wxyz(Rw(0,0), Rw(0,1), Rw(0,2),
                          Rw(1,0), Rw(1,1), Rw(1,2),
                          Rw(2,0), Rw(2,1), Rw(2,2),
                          qw, qx, qy, qz);

        const Matrix3x3 Wmat = dF * Rp.transpose();
        const double    wx   = 0.5 * (Wmat(2, 1) - Wmat(1, 2));
        const double    wy   = 0.5 * (Wmat(0, 2) - Wmat(2, 0));
        const double    wz   = 0.5 * (Wmat(1, 0) - Wmat(0, 1));

        const size_t pbase = (static_cast<size_t>(e) * T.abd_body_num + b) * 7;
        out_pose_BxNbx7[pbase + 0] = static_cast<float>(pos.x());
        out_pose_BxNbx7[pbase + 1] = static_cast<float>(pos.y());
        out_pose_BxNbx7[pbase + 2] = static_cast<float>(pos.z());
        out_pose_BxNbx7[pbase + 3] = qw;
        out_pose_BxNbx7[pbase + 4] = qx;
        out_pose_BxNbx7[pbase + 5] = qy;
        out_pose_BxNbx7[pbase + 6] = qz;

        const size_t vbase = (static_cast<size_t>(e) * T.abd_body_num + b) * 6;
        out_vel_BxNbx6[vbase + 0] = static_cast<float>(vel.x());
        out_vel_BxNbx6[vbase + 1] = static_cast<float>(vel.y());
        out_vel_BxNbx6[vbase + 2] = static_cast<float>(vel.z());
        out_vel_BxNbx6[vbase + 3] = static_cast<float>(wx);
        out_vel_BxNbx6[vbase + 4] = static_cast<float>(wy);
        out_vel_BxNbx6[vbase + 5] = static_cast<float>(wz);
    }
}

__global__ void k_sync_rl_dof_views(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    float*              out_pos_BxD,
                                    float*              out_vel_BxD)
{
    const int n_drv = T.num_rev_drives + T.num_pris_drives;
    if(n_drv <= 0) return;
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= W.B) return;
    const int Bs = W.B_stride;

    for(int d = blockIdx.y * blockDim.y + threadIdx.y;
        d < n_drv;
        d += gridDim.y * blockDim.y)
    {
        double pos = 0.0;
        double vel = 0.0;
        if(d < T.num_rev_drives)
        {
            const auto&    drv = T.rev_drives[d];
            const Vector12 q1  = ld_q12(W.abd_q, drv.parent_body_id, e, Bs);
            const Vector12 q2  = ld_q12(W.abd_q, drv.child_body_id, e, Bs);
            const Vector12 qv1 = ld_q12(W.abd_q_v, drv.parent_body_id, e, Bs);
            const Vector12 qv2 = ld_q12(W.abd_q_v, drv.child_body_id, e, Bs);
            double         th_rel = 0.0;
            eval_rev_angle_and_rate(drv, q1, q2, qv1, qv2, th_rel, vel);
            pos = th_rel + drv.initial_angle_offset;
        }
        else
        {
            const int                     pi  = d - T.num_rev_drives;
            const PrismaticDrivingGPUData drv = get_pris_drive_env(T, W, pi, e);
            const Vector12 q1  = ld_q12(W.abd_q, drv.parent_body_id, e, Bs);
            const Vector12 q2  = ld_q12(W.abd_q, drv.child_body_id, e, Bs);
            const Vector12 qv1 = ld_q12(W.abd_q_v, drv.parent_body_id, e, Bs);
            const Vector12 qv2 = ld_q12(W.abd_q_v, drv.child_body_id, e, Bs);
            const Vector3  Cp  = ABDJacobi(drv.Cp_bar) * q1;
            const Vector3  Cq  = ABDJacobi(drv.Cq_bar) * q2;
            const Vector3  tq  = extract_A(q2) * drv.tq_bar;
            const Vector3  dCp = ABDJacobi(drv.Cp_bar) * qv1;
            const Vector3  dCq = ABDJacobi(drv.Cq_bar) * qv2;
            const Vector3  dtq = extract_A(qv2) * drv.tq_bar;
            pos = (Cq - Cp).dot(tq);
            vel = (dCq - dCp).dot(tq) + (Cq - Cp).dot(dtq);
        }
        const size_t idx = static_cast<size_t>(e) * n_drv + d;
        out_pos_BxD[idx] = static_cast<float>(pos);
        out_vel_BxD[idx] = static_cast<float>(vel);
    }
}

template <typename Scalar>
__global__ void k_import_ctrl_current_gpu(int           B,
                                          int           Bs,
                                          int           n_drv,
                                          const Scalar* src_BxD,
                                          double*       dst_ctrl,
                                          double*       dst_qd,
                                          double*       dst_tau)
{
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= B) return;
    for(int d = blockIdx.y * blockDim.y + threadIdx.y;
        d < n_drv;
        d += gridDim.y * blockDim.y)
    {
        dst_ctrl[bidx(d, e, Bs)] = static_cast<double>(src_BxD[static_cast<size_t>(e) * n_drv + d]);
        if(dst_qd)  dst_qd[bidx(d, e, Bs)]  = 0.0;
        if(dst_tau) dst_tau[bidx(d, e, Bs)] = 0.0;
    }
}

template <typename Scalar>
__global__ void k_import_pd_targets_gpu(int           B,
                                        int           Bs,
                                        int           n_drv,
                                        const Scalar* src_q_BxD,
                                        const Scalar* src_qd_BxD,
                                        const Scalar* src_tau_BxD,
                                        double*       dst_ctrl,
                                        double*       dst_qd,
                                        double*       dst_tau)
{
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= B) return;
    for(int d = blockIdx.y * blockDim.y + threadIdx.y;
        d < n_drv;
        d += gridDim.y * blockDim.y)
    {
        const size_t sidx = static_cast<size_t>(e) * n_drv + d;
        if(src_q_BxD) dst_ctrl[bidx(d, e, Bs)] = static_cast<double>(src_q_BxD[sidx]);
        if(dst_qd)    dst_qd[bidx(d, e, Bs)]   = src_qd_BxD ? static_cast<double>(src_qd_BxD[sidx]) : 0.0;
        if(dst_tau)   dst_tau[bidx(d, e, Bs)]  = src_tau_BxD ? static_cast<double>(src_tau_BxD[sidx]) : 0.0;
    }
}

template <typename Scalar>
__global__ void k_import_window_ctrl_gpu(int           K,
                                         int           B,
                                         int           Bs,
                                         int           n_drv,
                                         const Scalar* src_KxBxD,
                                         double*       dst_window)
{
    const int e = blockIdx.x * 32 + threadIdx.x;
    if(e >= B) return;
    const int kd_tot = K * n_drv;
    for(int kd = blockIdx.y * blockDim.y + threadIdx.y;
        kd < kd_tot;
        kd += gridDim.y * blockDim.y)
    {
        const int    k   = kd / n_drv;
        const int    d   = kd % n_drv;
        const size_t src = (static_cast<size_t>(k) * B + e) * n_drv + d;
        dst_window[bidx(kd, e, Bs)] = static_cast<double>(src_KxBxD[src]);
    }
}

__global__ void k_reset_selected_worlds(DeviceSceneTemplate T,
                                        DeviceWorldState    W,
                                        const void*         d_env_ids,
                                        int                 n_ids,
                                        bool                ids_are_i64)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_ids) return;
    const int e = read_env_id(d_env_ids, ai, ids_are_i64);
    if(e < 0 || e >= W.B) return;
    const int ty = threadIdx.y;
    const int Bs = W.B_stride;

    for(int lv = ty; lv < T.fem_vert_num; lv += blockDim.y)
    {
        const double3 p = T.init_vertices[T.fem_vert_offset + lv];
        st_vec3(W.fem_x, lv, e, Bs, p);
        st_vec3(W.fem_x_prev, lv, e, Bs, p);
        st_vec3(W.fem_x_tilde, lv, e, Bs, p);
        st_vec3(W.fem_x_temp, lv, e, Bs, p);
        st_vec3(W.fem_v, lv, e, Bs, make_double3(0.0, 0.0, 0.0));
    }

    for(int b = ty; b < T.abd_body_num; b += blockDim.y)
    {
        Vector12 q0;
#pragma unroll
        for(int d = 0; d < 12; ++d)
            q0(d) = T.abd_init_q[b * 12 + d];
        st_q12(W.abd_q, b, e, Bs, q0);
        st_q12(W.abd_q_prev, b, e, Bs, q0);
        st_q12(W.abd_q_tilde, b, e, Bs, q0);
        st_q12(W.abd_q_temp, b, e, Bs, q0);
        st_q12(W.abd_q_v, b, e, Bs, Vector12::Zero());
    }

    for(int v = ty; v < T.num_verts; v += blockDim.y)
    {
        const double3 p = T.init_vertices[v];
        st_vec3(W.x_all, v, e, Bs, p);
        st_vec3(W.x_prev_all, v, e, Bs, p);
        st_vec3(W.dx_all, v, e, Bs, make_double3(0.0, 0.0, 0.0));
    }

    if(ty == 0)
    {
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
        W.kappa[e]              = 0.0;
    if(W.env_magnet_scale)
        W.env_magnet_scale[e] = T.mag_scale;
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
}

// Stackless GPU kinematic-tree FK + exact Jacobian velocity takeover (uses abd_q_temp & abd_q_tilde as scratch -> STACK: 0!)
template <typename Scalar>
__global__ void k_set_articulation_state_fk(DeviceSceneTemplate       T,
                                            DeviceWorldState          W,
                                            const void*               d_env_ids,
                                            int                       n_ids,
                                            bool                      ids_are_i64,
                                            bool                      indexed_by_env_id,
                                            int                       root_body,
                                            const int*                tree_bodies,
                                            int                       n_tree_bodies,
                                            const ArticulationFKStep* fk_steps,
                                            int                       n_fk_steps,
                                            const Scalar*             d_root_poses_7,
                                            const Scalar*             d_root_vels_6,
                                            const Scalar*             d_dof_pos,
                                            const Scalar*             d_dof_vel)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_ids) return;
    const int e = read_env_id(d_env_ids, ai, ids_are_i64);
    if(e < 0 || e >= W.B || root_body < 0 || root_body >= T.abd_body_num) return;

    const int    Bs    = W.B_stride;
    const size_t row   = static_cast<size_t>(indexed_by_env_id ? e : ai);
    const int    n_drv = T.num_rev_drives + T.num_pris_drives;

    // Helper: pack/unpack (t_delta, R_delta) in W.abd_q_temp and (v_O, omega) in W.abd_q_tilde
    auto store_delta = [&](int b, const Vector3& td, const Matrix3x3& Rd, const Vector3& vO, const Vector3& om) {
        Vector12 qt;
        qt(0) = td.x(); qt(1) = td.y(); qt(2) = td.z();
        qt.segment<3>(3) = Rd.row(0).transpose();
        qt.segment<3>(6) = Rd.row(1).transpose();
        qt.segment<3>(9) = Rd.row(2).transpose();
        st_q12(W.abd_q_temp, b, e, Bs, qt);

        Vector12 qv = Vector12::Zero();
        qv(0) = vO.x(); qv(1) = vO.y(); qv(2) = vO.z();
        qv(3) = om.x(); qv(4) = om.y(); qv(5) = om.z();
        st_q12(W.abd_q_tilde, b, e, Bs, qv);
    };

    auto load_delta = [&](int b, Vector3& td, Matrix3x3& Rd, Vector3& vO, Vector3& om) {
        const Vector12 qt = ld_q12(W.abd_q_temp, b, e, Bs);
        td = qt.head<3>();
        Rd = extract_A(qt);
        const Vector12 qv = ld_q12(W.abd_q_tilde, b, e, Bs);
        vO = qv.head<3>();
        om = qv.segment<3>(3);
    };

    // 1. Root body world delta transform & velocity
    Matrix3x3 R_load = Matrix3x3::Identity();
    Vector3   t_load = Vector3::Zero();
    if(T.abd_ref_R0)
    {
        for(int r = 0; r < 3; ++r)
            for(int c = 0; c < 3; ++c)
                R_load(r, c) = T.abd_ref_R0[root_body * 9 + r * 3 + c];
    }
    if(T.abd_t_ref0)
    {
        const double3 tl = T.abd_t_ref0[root_body];
        t_load = Vector3(tl.x, tl.y, tl.z);
    }

    Matrix3x3 R_delta_root = Matrix3x3::Identity();
    Vector3   t_delta_root = Vector3::Zero();
    Vector3   t_des_root   = t_load;
    if(d_root_poses_7)
    {
        const Scalar* rp = d_root_poses_7 + row * 7;
        t_des_root       = Vector3(static_cast<double>(rp[0]),
                                   static_cast<double>(rp[1]),
                                   static_cast<double>(rp[2]));
        const Matrix3x3 R_des = quat_wxyz_to_mat3(static_cast<double>(rp[3]),
                                                   static_cast<double>(rp[4]),
                                                   static_cast<double>(rp[5]),
                                                   static_cast<double>(rp[6]));
        R_delta_root = R_des * R_load.transpose();
        t_delta_root = t_des_root - R_delta_root * t_load;
    }

    Vector3 omega_root = Vector3::Zero();
    Vector3 vO_root    = Vector3::Zero();
    if(d_root_vels_6)
    {
        const Scalar* rv = d_root_vels_6 + row * 6;
        const Vector3 v_ref(static_cast<double>(rv[0]),
                            static_cast<double>(rv[1]),
                            static_cast<double>(rv[2]));
        omega_root = Vector3(static_cast<double>(rv[3]),
                             static_cast<double>(rv[4]),
                             static_cast<double>(rv[5]));
        // v_ref = v_O + omega x (R_delta * t_load)  =>  v_O = v_ref - omega x (R_delta * t_load)
        vO_root = v_ref - omega_root.cross(R_delta_root * t_load);
    }
    store_delta(root_body, t_delta_root, R_delta_root, vO_root, omega_root);

    // 2. Topologically sorted kinematic-tree FK + velocity propagation
    for(int s = 0; s < n_fk_steps; ++s)
    {
        const ArticulationFKStep st = fk_steps[s];
        Vector3   td_P, vO_P, om_P;
        Matrix3x3 Rd_P;
        load_delta(st.parent_body, td_P, Rd_P, vO_P, om_P);

        const Vector3 c0(st.anchor_w0.x, st.anchor_w0.y, st.anchor_w0.z);
        const Vector3 u0(st.axis_w0.x, st.axis_w0.y, st.axis_w0.z);
        const Vector3 u_w = Rd_P * u0;
        const Vector3 c_w = Rd_P * c0 + td_P;

        double q_j  = st.init_offset;
        double qd_j = 0.0;
        if(st.drive_idx >= 0 && st.drive_idx < n_drv)
        {
            if(d_dof_pos) q_j  = static_cast<double>(d_dof_pos[row * n_drv + st.drive_idx]);
            if(d_dof_vel) qd_j = static_cast<double>(d_dof_vel[row * n_drv + st.drive_idx]);
        }

        Matrix3x3 Rd_C;
        Vector3   td_C, om_C, vO_C;
        if(st.drive_idx < 0)
        {
            // Fixed joint
            Rd_C = Rd_P;
            td_C = td_P;
            om_C = om_P;
            vO_C = vO_P;
        }
        else if(st.is_prismatic)
        {
            const double dq = q_j - st.init_offset;
            Rd_C = Rd_P;
            td_C = td_P + dq * u_w;
            om_C = om_P;
            vO_C = vO_P + qd_j * u_w;
        }
        else
        {
            const double    dth   = q_j - st.init_offset;
            const Matrix3x3 R_rot = rodrigues_axis_angle(u_w, dth);
            Rd_C = R_rot * Rd_P;
            td_C = c_w - Rd_C * c0;
            om_C = om_P + qd_j * u_w;
            const Vector3 v_cj = vO_P + om_P.cross(Rd_P * c0);
            vO_C               = v_cj - om_C.cross(Rd_C * c0);
        }
        store_delta(st.child_body, td_C, Rd_C, vO_C, om_C);
    }

    // 3. Commit ABD 12-DOF states & reconstruct world vertices x_all / x_prev_all for tree_bodies
    for(int ti = 0; ti < n_tree_bodies; ++ti)
    {
        const int b = tree_bodies[ti];
        if(b < 0 || b >= T.abd_body_num) continue;

        Vector12 q0;
#pragma unroll
        for(int d = 0; d < 12; ++d)
            q0(d) = T.abd_init_q[b * 12 + d];

        if(T.abd_is_fixed[b])
        {
            st_q12(W.abd_q_tilde, b, e, Bs, q0);
            st_q12(W.abd_q_temp, b, e, Bs, q0);
            continue;
        }

        Vector3   td, vO, om;
        Matrix3x3 Rd;
        load_delta(b, td, Rd, vO, om);
        const Vector3   p0 = q0.head<3>();
        const Matrix3x3 A0 = extract_A(q0);

        const Matrix3x3 A_new = Rd * A0;
        const Vector3   p_new = Rd * p0 + td;

        Matrix3x3 W_skew;
        W_skew <<  0.0,    -om.z(),  om.y(),
                  om.z(),   0.0,    -om.x(),
                 -om.y(),  om.x(),   0.0;
        const Matrix3x3 dA_new = W_skew * A_new;
        const Vector3   dp_new = vO + om.cross(Rd * p0);

        Vector12 q_new, qv_new;
        q_new.head<3>()        = p_new;
        q_new.segment<3>(3)    = A_new.row(0).transpose();
        q_new.segment<3>(6)    = A_new.row(1).transpose();
        q_new.segment<3>(9)    = A_new.row(2).transpose();
        qv_new.head<3>()       = dp_new;
        qv_new.segment<3>(3)   = dA_new.row(0).transpose();
        qv_new.segment<3>(6)   = dA_new.row(1).transpose();
        qv_new.segment<3>(9)   = dA_new.row(2).transpose();

        st_q12(W.abd_q, b, e, Bs, q_new);
        st_q12(W.abd_q_prev, b, e, Bs, q_new);
        st_q12(W.abd_q_tilde, b, e, Bs, q_new);
        st_q12(W.abd_q_temp, b, e, Bs, q_new);
        st_q12(W.abd_q_v, b, e, Bs, qv_new);

        const int v_beg = T.abd_body_v_off[b];
        const int v_end = T.abd_body_v_off[b + 1];
        for(int v = v_beg; v < v_end; ++v)
        {
            const double3 xb = T.abd_point_xbar[v];
            const Vector3 pw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * q_new;
            const double3 p3 = make_double3(pw.x(), pw.y(), pw.z());
            st_vec3(W.x_all, v, e, Bs, p3);
            st_vec3(W.x_prev_all, v, e, Bs, p3);
            st_vec3(W.dx_all, v, e, Bs, make_double3(0.0, 0.0, 0.0));
        }
    }

    // Sync drive targets to the reset pose & clear stale world contact/friction state
    for(int i = 0; i < T.num_rev_drives; ++i)
    {
        const auto&  drv = T.rev_drives[i];
        const double q_j = d_dof_pos ? static_cast<double>(d_dof_pos[row * n_drv + i]) : drv.initial_angle_offset;
        W.rev_target_angle[bidx(i, e, Bs)] = q_j - drv.initial_angle_offset;
        W.rev_limit_active[bidx(i, e, Bs)] = 0;
        if(W.ctrl_current) W.ctrl_current[bidx(i, e, Bs)] = q_j;
    }
    for(int i = 0; i < T.num_pris_drives; ++i)
    {
        const int    di  = T.num_rev_drives + i;
        const double q_j = d_dof_pos ? static_cast<double>(d_dof_pos[row * n_drv + di]) : 0.0;
        W.pris_target_dist[bidx(i, e, Bs)] = q_j;
        if(W.ctrl_current) W.ctrl_current[bidx(di, e, Bs)] = q_j;
    }

    W.kappa[e]         = 0.0;
    W.e0_valid[e]      = 0;
    W.need_step_init[e]= 1;
    W.step_done_now[e] = 0;
    W.status[e]        = 0;
    W.quarantined[e]   = 0;
    W.dir_nonfinite[e] = 0;
    W.overflow_mask[e] = 0;
    W.dcd_count[e]     = 0;
    W.fric_count[e]    = 0;
    W.ccd_count[e]     = 0;
    W.lr_count[e]      = 0;
    W.gp_count[e]      = 0;
    W.fric_gd_count[e] = 0;
}

__global__ void k_lift_articulation_ground_clearance(DeviceSceneTemplate T,
                                                     DeviceWorldState    W,
                                                     const void*         d_env_ids,
                                                     int                 n_ids,
                                                     bool                ids_are_i64,
                                                     const int*          tree_bodies,
                                                     int                 n_tree_bodies,
                                                     double              min_clearance)
{
    if(!T.has_ground) return;
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_ids) return;
    const int e = read_env_id(d_env_ids, ai, ids_are_i64);
    if(e < 0 || e >= W.B) return;

    const int     Bs   = W.B_stride;
    const double3 nrm  = T.ground_normal;
    double        dmin = 1.0e30;

    for(int ti = 0; ti < n_tree_bodies; ++ti)
    {
        const int b = tree_bodies[ti];
        if(b < 0 || b >= T.abd_body_num || T.abd_is_fixed[b]) continue;
        if(T.ground_skip_body && b < T.collision_body_num && T.ground_skip_body[b] != 0) continue;
        const int v_beg = T.abd_body_v_off[b];
        const int v_end = T.abd_body_v_off[b + 1];
        for(int v = v_beg; v < v_end; ++v)
        {
            const double3 p    = ld_vec3(W.x_all, v, e, Bs);
            const double  dist = __GEIGEN__::__v_vec_dot(nrm, p) - T.ground_offset;
            if(dist < dmin) dmin = dist;
        }
    }

    if(dmin < min_clearance)
    {
        const double  lift = min_clearance - dmin;
        const double3 dl   = make_double3(nrm.x * lift, nrm.y * lift, nrm.z * lift);
        for(int ti = 0; ti < n_tree_bodies; ++ti)
        {
            const int b = tree_bodies[ti];
            if(b < 0 || b >= T.abd_body_num || T.abd_is_fixed[b]) continue;
            Vector12 q = ld_q12(W.abd_q, b, e, Bs);
            q(0) += dl.x; q(1) += dl.y; q(2) += dl.z;
            st_q12(W.abd_q, b, e, Bs, q);
            st_q12(W.abd_q_prev, b, e, Bs, q);
            st_q12(W.abd_q_tilde, b, e, Bs, q);
            st_q12(W.abd_q_temp, b, e, Bs, q);

            const int v_beg = T.abd_body_v_off[b];
            const int v_end = T.abd_body_v_off[b + 1];
            for(int v = v_beg; v < v_end; ++v)
            {
                double3 p = ld_vec3(W.x_all, v, e, Bs);
                p.x += dl.x; p.y += dl.y; p.z += dl.z;
                st_vec3(W.x_all, v, e, Bs, p);
                st_vec3(W.x_prev_all, v, e, Bs, p);
            }
        }
    }
}

template <typename Scalar>
__global__ void k_set_free_body_state(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const void*         d_env_ids,
                                      int                 n_ids,
                                      bool                ids_are_i64,
                                      bool                indexed_by_env_id,
                                      int                 body_id,
                                      const Scalar*       d_poses_7,
                                      const Scalar*       d_vels_6)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_ids) return;
    const int e = read_env_id(d_env_ids, ai, ids_are_i64);
    if(e < 0 || e >= W.B || body_id < 0 || body_id >= T.abd_body_num || T.abd_is_fixed[body_id]) return;

    const int    Bs  = W.B_stride;
    const size_t row = static_cast<size_t>(indexed_by_env_id ? e : ai);

    Matrix3x3 R_load = Matrix3x3::Identity();
    Vector3   t_load = Vector3::Zero();
    if(T.abd_ref_R0)
    {
        for(int r = 0; r < 3; ++r)
            for(int c = 0; c < 3; ++c)
                R_load(r, c) = T.abd_ref_R0[body_id * 9 + r * 3 + c];
    }
    if(T.abd_t_ref0)
    {
        const double3 tl = T.abd_t_ref0[body_id];
        t_load = Vector3(tl.x, tl.y, tl.z);
    }

    Matrix3x3 Rd = Matrix3x3::Identity();
    Vector3   td = Vector3::Zero();
    if(d_poses_7)
    {
        const Scalar* rp    = d_poses_7 + row * 7;
        const Vector3 t_des = Vector3(static_cast<double>(rp[0]),
                                      static_cast<double>(rp[1]),
                                      static_cast<double>(rp[2]));
        const Matrix3x3 R_des = quat_wxyz_to_mat3(static_cast<double>(rp[3]),
                                                   static_cast<double>(rp[4]),
                                                   static_cast<double>(rp[5]),
                                                   static_cast<double>(rp[6]));
        Rd = R_des * R_load.transpose();
        td = t_des - Rd * t_load;
    }

    Vector3 om = Vector3::Zero();
    Vector3 vO = Vector3::Zero();
    if(d_vels_6)
    {
        const Scalar* rv    = d_vels_6 + row * 6;
        const Vector3 v_ref = Vector3(static_cast<double>(rv[0]),
                                      static_cast<double>(rv[1]),
                                      static_cast<double>(rv[2]));
        om = Vector3(static_cast<double>(rv[3]),
                     static_cast<double>(rv[4]),
                     static_cast<double>(rv[5]));
        vO = v_ref - om.cross(Rd * t_load);
    }

    Vector12 q0;
#pragma unroll
    for(int d = 0; d < 12; ++d)
        q0(d) = T.abd_init_q[body_id * 12 + d];
    const Vector3   p0    = q0.head<3>();
    const Matrix3x3 A0    = extract_A(q0);
    const Matrix3x3 A_new = Rd * A0;
    const Vector3   p_new = Rd * p0 + td;

    Matrix3x3 W_skew;
    W_skew <<  0.0,   -om.z(), om.y(),
              om.z(),  0.0,   -om.x(),
             -om.y(), om.x(),  0.0;
    const Matrix3x3 dA_new = W_skew * A_new;
    const Vector3   dp_new = vO + om.cross(Rd * p0);

    Vector12 q_new, qv_new;
    q_new.head<3>()      = p_new;
    q_new.segment<3>(3)  = A_new.row(0).transpose();
    q_new.segment<3>(6)  = A_new.row(1).transpose();
    q_new.segment<3>(9)  = A_new.row(2).transpose();
    qv_new.head<3>()     = dp_new;
    qv_new.segment<3>(3) = dA_new.row(0).transpose();
    qv_new.segment<3>(6) = dA_new.row(1).transpose();
    qv_new.segment<3>(9) = dA_new.row(2).transpose();

    st_q12(W.abd_q, body_id, e, Bs, q_new);
    st_q12(W.abd_q_prev, body_id, e, Bs, q_new);
    st_q12(W.abd_q_tilde, body_id, e, Bs, q_new);
    st_q12(W.abd_q_temp, body_id, e, Bs, q_new);
    st_q12(W.abd_q_v, body_id, e, Bs, qv_new);

    const int v_beg = T.abd_body_v_off[body_id];
    const int v_end = T.abd_body_v_off[body_id + 1];
    for(int v = v_beg; v < v_end; ++v)
    {
        const double3 xb = T.abd_point_xbar[v];
        const Vector3 pw = ABDJacobi(Vector3(xb.x, xb.y, xb.z)) * q_new;
        const double3 p3 = make_double3(pw.x(), pw.y(), pw.z());
        st_vec3(W.x_all, v, e, Bs, p3);
        st_vec3(W.x_prev_all, v, e, Bs, p3);
        st_vec3(W.dx_all, v, e, Bs, make_double3(0.0, 0.0, 0.0));
    }
    W.fric_count[e]    = 0;
    W.fric_gd_count[e] = 0;
    W.kappa[e]         = 0.0;
    W.e0_valid[e]      = 0;
    W.need_step_init[e]= 1;
}

template <typename Scalar>
__global__ void k_set_fem_state_slice(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const void*         d_env_ids,
                                      int                 n_ids,
                                      bool                ids_are_i64,
                                      bool                indexed_by_env_id,
                                      bool                broadcast_single,
                                      const Scalar*       d_fem_pos,
                                      const Scalar*       d_fem_vel,
                                      int                 u_offset,
                                      int                 u_count)
{
    if(T.fem_vert_num <= 0 || u_count <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_ids) return;
    const int e = read_env_id(d_env_ids, ai, ids_are_i64);
    if(e < 0 || e >= W.B) return;

    const int    Bs  = W.B_stride;
    const size_t row = broadcast_single ? 0 : static_cast<size_t>(indexed_by_env_id ? e : ai);

    for(int k = blockIdx.y * blockDim.y + threadIdx.y;
        k < u_count;
        k += gridDim.y * blockDim.y)
    {
        const int u_lv = u_offset + k;
        if(u_lv < 0 || u_lv >= T.fem_vert_num) continue;
        const int iv = T.fem_vert_offset + u_lv;
        const int mv = T.input_to_metis ? T.input_to_metis[iv] : iv;
        const int lv = mv - T.fem_vert_offset;
        if(lv < 0 || lv >= T.fem_vert_num) continue;

        double3 p;
        if(d_fem_pos)
        {
            const size_t base = (row * u_count + k) * 3;
            p = make_double3(static_cast<double>(d_fem_pos[base + 0]),
                             static_cast<double>(d_fem_pos[base + 1]),
                             static_cast<double>(d_fem_pos[base + 2]));
        }
        else
        {
            p = T.init_vertices[mv];
        }

        double3 v = make_double3(0.0, 0.0, 0.0);
        if(d_fem_vel)
        {
            const size_t base = (row * u_count + k) * 3;
            v = make_double3(static_cast<double>(d_fem_vel[base + 0]),
                             static_cast<double>(d_fem_vel[base + 1]),
                             static_cast<double>(d_fem_vel[base + 2]));
        }

        st_vec3(W.fem_x, lv, e, Bs, p);
        st_vec3(W.fem_x_prev, lv, e, Bs, p);
        st_vec3(W.fem_x_tilde, lv, e, Bs, p);
        st_vec3(W.fem_x_temp, lv, e, Bs, p);
        st_vec3(W.fem_v, lv, e, Bs, v);
        st_vec3(W.x_all, mv, e, Bs, p);
        st_vec3(W.x_prev_all, mv, e, Bs, p);
        st_vec3(W.dx_all, mv, e, Bs, make_double3(0.0, 0.0, 0.0));
    }

    if(blockIdx.y == 0 && threadIdx.y == 0)
    {
        W.fric_count[e]    = 0;
        W.fric_gd_count[e] = 0;
        W.kappa[e]         = 0.0;
        W.e0_valid[e]      = 0;
        W.need_step_init[e]= 1;
        W.quarantined[e]   = 0;
        W.status[e]        = 0;
    }
}

// ---- Device-Side Window Init, Round Compaction, & Overflow Collection ----

struct PinnedSyncFlags
{
    int n_act;
    int n_init;
    int n_done;
    int n_ls;
    int n_rb;
    int any_ovf;
    int union_ovf;
    int lockstep_k;
    int pcg_active;
    uint64_t spd_fallbacks;
};

__global__ void k_init_window_state(DeviceWorldState W, int window_steps)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if(e >= W.B) return;
    if(W.quarantined[e])
    {
        W.step_k[e]         = window_steps;
        W.need_step_init[e] = 0;
        W.status[e]         = 3;
    }
    else
    {
        W.step_k[e]         = 0;
        W.need_step_init[e] = 1;
        W.status[e]         = 0;
    }
    W.total_newton_iters[e] = 0;
    W.step_done_now[e]      = 0;
}

// 1-thread deterministic round compaction (< 1.5 us for B <= 4096, zero D2H/H2D vector copies!)
__global__ void k_compact_round_lists(DeviceWorldState W,
                                      int              window_steps,
                                      bool             is_lockstep,
                                      int              start_lockstep_k,
                                      int*             d_init_envs,
                                      PinnedSyncFlags* out_flags)
{
    if(blockIdx.x != 0 || threadIdx.x != 0) return;

    int lk = start_lockstep_k;
    if(is_lockstep)
    {
        while(lk < window_steps)
        {
            bool any_at_k = false;
            for(int e = 0; e < W.B; ++e)
            {
                if(!W.quarantined[e] && W.step_k[e] == lk)
                {
                    any_at_k = true;
                    break;
                }
            }
            if(any_at_k) break;
            ++lk;
        }
    }

    int n_act  = 0;
    int n_init = 0;
    if(!is_lockstep || lk < window_steps)
    {
        for(int e = 0; e < W.B; ++e)
        {
            if(W.quarantined[e]) continue;
            const bool take = is_lockstep ? (W.step_k[e] == lk) : (W.step_k[e] < window_steps);
            if(take)
            {
                W.active_envs[n_act++] = e;
                if(W.need_step_init[e])
                    d_init_envs[n_init++] = e;
            }
        }
    }

    // Pad active_envs up to multiple of 32 with -1 for static-bucket CUDA Graph PCG capture!
    const int n_pad = ((n_act + 31) / 32) * 32;
    for(int i = n_act; i < n_pad; ++i)
        W.active_envs[i] = -1;

    out_flags->n_act      = n_act;
    out_flags->n_init     = n_init;
    out_flags->lockstep_k = lk;
}

__global__ void k_filter_quarantined_round_lists(DeviceWorldState W,
                                                 int*             d_init_envs,
                                                 PinnedSyncFlags* flags)
{
    if(blockIdx.x != 0 || threadIdx.x != 0) return;
    const int old_act  = flags->n_act;
    const int old_init = flags->n_init;
    int       n_act    = 0;
    int       n_init   = 0;
    for(int i = 0; i < old_act; ++i)
    {
        const int e = W.active_envs[i];
        if(e >= 0 && !W.quarantined[e])
            W.active_envs[n_act++] = e;
    }
    for(int i = 0; i < old_init; ++i)
    {
        const int e = d_init_envs[i];
        if(e >= 0 && !W.quarantined[e])
            d_init_envs[n_init++] = e;
    }
    const int n_pad = ((n_act + 31) / 32) * 32;
    for(int i = n_act; i < n_pad; ++i)
        W.active_envs[i] = -1;

    flags->n_act  = n_act;
    flags->n_init = n_init;
}

__global__ void k_compact_post_pcg_lists(DeviceWorldState W,
                                         int              n_act,
                                         int*             d_done_envs,
                                         PinnedSyncFlags* out_flags)
{
    if(blockIdx.x != 0 || threadIdx.x != 0) return;
    int n_done = 0;
    int n_ls   = 0;
    for(int i = 0; i < n_act; ++i)
    {
        const int e = W.active_envs[i];
        if(e < 0 || W.quarantined[e]) continue;
        if(W.step_done_now[e]) d_done_envs[n_done++] = e;
        else                   W.ls_envs[n_ls++]     = e;
    }
    out_flags->n_done = n_done;
    out_flags->n_ls   = n_ls;
}

__global__ void k_filter_ls_list(DeviceWorldState W,
                                 int              mode,  // 0=drop quarantined, 1=drop ls_accept, 2=drop need_step_init
                                 PinnedSyncFlags* flags)
{
    if(blockIdx.x != 0 || threadIdx.x != 0) return;
    const int old_n = flags->n_ls;
    int       new_n = 0;
    for(int i = 0; i < old_n; ++i)
    {
        const int  e    = W.ls_envs[i];
        const bool drop = (mode == 0) ? (W.quarantined[e] != 0)
                        : (mode == 1) ? (W.ls_accept[e] != 0)
                                      : (W.need_step_init[e] != 0);
        if(!drop)
            W.ls_envs[new_n++] = e;
    }
    flags->n_ls = new_n;
}

__global__ void k_collect_done_after_ls(DeviceWorldState W,
                                        int              n_act,
                                        int*             d_done_envs,
                                        PinnedSyncFlags* flags)
{
    if(blockIdx.x != 0 || threadIdx.x != 0) return;
    int n_done = 0;
    for(int i = 0; i < n_act; ++i)
    {
        const int e = W.active_envs[i];
        if(e >= 0 && !W.quarantined[e] && W.step_done_now[e])
            d_done_envs[n_done++] = e;
    }
    flags->n_done = n_done;
}

__global__ void k_collect_overflow_envs(DeviceWorldState W,
                                        const int*       d_src_envs,
                                        int              n_src,
                                        int*             d_rb_envs,
                                        PinnedSyncFlags* flags)
{
    if(blockIdx.x != 0 || threadIdx.x != 0) return;
    int n_rb  = 0;
    int umask = 0;
    for(int i = 0; i < n_src; ++i)
    {
        const int e = d_src_envs[i];
        if(e >= 0 && W.overflow_mask[e] != 0)
        {
            umask |= W.overflow_mask[e];
            d_rb_envs[n_rb++] = e;
        }
    }
    flags->n_rb      = n_rb;
    flags->union_ovf = umask;
    flags->any_ovf   = 0;
    if(W.any_overflow) *W.any_overflow = 0;
}

// ---- Optional FP32 Mixed-Precision PCG Inner Loop (FP64 Outer Newton & ABD SBSGS + SPD Safeguard) ----

__global__ void k_pack_pcg_fp32(DeviceSceneTemplate T,
                                DeviceWorldState    W,
                                const int*          envs,
                                int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0) return;
    const int Bs = W.B_stride;

    const size_t n_fem_val  = static_cast<size_t>(T.fem_bsr_nnz) * 9;
    const size_t n_lr12     = static_cast<size_t>(W.lr_count[e]) * 12;
    const size_t n_abd_val  = static_cast<size_t>(T.abd_bsr_nnz) * 144;
    const size_t n_abd_pinv = static_cast<size_t>(T.abd_body_num) * 144;
    const size_t max_w      = max(max(n_fem_val, n_lr12), max(n_abd_val, n_abd_pinv));

    for(size_t i = blockIdx.y * blockDim.y + threadIdx.y;
        i < max_w;
        i += gridDim.y * blockDim.y)
    {
        if(i < n_fem_val)
            W.fem_bsr_val_f32[bidx(i, e, Bs)] = static_cast<float>(W.fem_bsr_val[bidx(i, e, Bs)]);
        if(i < n_abd_val && W.abd_bsr_val_f32)
            W.abd_bsr_val_f32[bidx(i, e, Bs)] = static_cast<float>(W.abd_bsr_val[bidx(i, e, Bs)]);
        if(i < n_abd_pinv && W.abd_precond_inv_f32)
            W.abd_precond_inv_f32[bidx(i, e, Bs)] = static_cast<float>(W.abd_precond_inv[bidx(i, e, Bs)]);
        if(i < n_lr12)
        {
            W.lr_u_f32[bidx(i, e, Bs)] = static_cast<float>(W.lr_u[bidx(i, e, Bs)]);
            if(T.abd_body_num > 0)
            {
                W.lr_abd_w0_f32[bidx(i, e, Bs)] = static_cast<float>(W.lr_abd_w0[bidx(i, e, Bs)]);
                W.lr_abd_w1_f32[bidx(i, e, Bs)] = static_cast<float>(W.lr_abd_w1[bidx(i, e, Bs)]);
            }
        }
    }
}

__global__ void k_unpack_pcg_fp32(DeviceSceneTemplate T,
                                  DeviceWorldState    W,
                                  const int*          envs,
                                  int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0) return;
    const int Bs = W.B_stride;

    for(int i = blockIdx.y * blockDim.y + threadIdx.y;
        i < T.total_dofs;
        i += gridDim.y * blockDim.y)
    {
        W.cg_x[bidx(i, e, Bs)] = static_cast<double>(W.cg_x_f32[bidx(i, e, Bs)]);
    }
}

// ABD SBSGS preconditioner with FP64 internal arithmetic & FP32 Krylov vector I/O (zero SPD loss on light links!)
__global__ void k_pcg_apply_abd_sbsgs_f32(DeviceSceneTemplate T,
                                          DeviceWorldState    W,
                                          const int*          envs,
                                          int                 n_envs,
                                          bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_v[12][33];
    __shared__ double s_c[12][33];

    const int  tx     = threadIdx.x;
    const int  ty     = threadIdx.y;  // 0..11
    const int  ai     = blockIdx.x * 32 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]));
    const int  Bs     = W.B_stride;

    for(int b = 0; b < T.abd_body_num; ++b)
    {
        const bool fixed_b = (T.abd_is_fixed[b] != 0);
        double     val     = 0.0;
        if(active)
        {
            if(is_init)
            {
                val = W.rhs_grad[bidx(b * 12 + ty, e, Bs)];
                W.cg_x_f32[bidx(b * 12 + ty, e, Bs)] = 0.0f;
                W.cg_r_f32[bidx(b * 12 + ty, e, Bs)] = static_cast<float>(val);
            }
            else
            {
                val = static_cast<double>(W.cg_r_f32[bidx(b * 12 + ty, e, Bs)]);
            }
        }

        if(!fixed_b)
        {
            const int r_beg = T.abd_bsr_row_ptr[b];
            const int r_end = T.abd_bsr_row_ptr[b + 1];
            for(int s = r_beg; s < r_end; ++s)
            {
                const int col_b = T.abd_bsr_col_idx[s];
                if(col_b >= b || T.abd_is_fixed[col_b]) continue;

                s_c[ty][tx] = active ? static_cast<double>(W.cg_z_f32[bidx(col_b * 12 + ty, e, Bs)]) : 0.0;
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
                W.cg_z_f32[bidx(b * 12 + ty, e, Bs)] = 0.0f;
            }
            else
            {
                double       acc   = 0.0;
                const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    acc += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_v[c][tx];
                W.cg_z_f32[bidx(b * 12 + ty, e, Bs)] = static_cast<float>(acc);
            }
        }
        __syncthreads();
    }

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

            s_c[ty][tx] = active ? static_cast<double>(W.cg_z_f32[bidx(col_b * 12 + ty, e, Bs)]) : 0.0;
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
                const double z_cur = static_cast<double>(W.cg_z_f32[bidx(b * 12 + ty, e, Bs)]);
                W.cg_z_f32[bidx(b * 12 + ty, e, Bs)] = static_cast<float>(z_cur - corr);
            }
            __syncthreads();
        }
    }
}

// Exact Zero-Fill Sparse Tree Block-Schur ABD Solve with FP64 internal arithmetic & FP32 Krylov vector I/O (STACK: 0!)
__global__ void k_pcg_apply_abd_tree_smem_f32(DeviceSceneTemplate T,
                                              DeviceWorldState    W,
                                              const int*          envs,
                                              int                 n_envs,
                                              bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    __shared__ double s_z[MAX_SMEM_ABD_BODIES][12][9];
    __shared__ double s_v[12][9];

    const int  tx     = threadIdx.x;  // 0..7
    const int  ty     = threadIdx.y;  // 0..11
    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]));
    const int  Bs     = W.B_stride;

    for(int b = 0; b < T.abd_body_num; ++b)
    {
        double val = 0.0;
        if(active)
        {
            if(is_init)
            {
                val = W.rhs_grad[bidx(b * 12 + ty, e, Bs)];
                W.cg_x_f32[bidx(b * 12 + ty, e, Bs)] = 0.0f;
                W.cg_r_f32[bidx(b * 12 + ty, e, Bs)] = static_cast<float>(val);
            }
            else
            {
                val = static_cast<double>(W.cg_r_f32[bidx(b * 12 + ty, e, Bs)]);
            }
            if(T.abd_is_fixed[b])
                val = 0.0;
        }
        s_z[b][ty][tx] = val;
    }
    __syncthreads();

    for(int idx = 0; idx < T.abd_body_num; ++idx)
    {
        const int b = T.abd_tree_order[idx];
        if(T.abd_is_fixed[b]) continue;

        double u_b = 0.0;
        if(active)
        {
            const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                u_b += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_z[b][c][tx];
        }
        __syncthreads();
        s_z[b][ty][tx] = u_b;
        __syncthreads();

        const int p = T.abd_tree_parent[idx];
        if(p >= 0 && !T.abd_is_fixed[p])
        {
            if(active)
            {
                const size_t pb_base = static_cast<size_t>(T.abd_tree_slot_pb[idx]) * 144 + ty * 12;
                double       sub     = 0.0;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    sub += W.abd_bsr_val[bidx(pb_base + c, e, Bs)] * s_z[b][c][tx];
                s_z[p][ty][tx] -= sub;
            }
            __syncthreads();
        }
    }

    for(int idx = T.abd_body_num - 1; idx >= 0; --idx)
    {
        const int b = T.abd_tree_order[idx];
        if(T.abd_is_fixed[b]) continue;
        const int p = T.abd_tree_parent[idx];
        if(p < 0 || T.abd_is_fixed[p]) continue;

        double w_b = 0.0;
        if(active)
        {
            const size_t bp_base = static_cast<size_t>(T.abd_tree_slot_bp[idx]) * 144 + ty * 12;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                w_b += W.abd_bsr_val[bidx(bp_base + c, e, Bs)] * s_z[p][c][tx];
        }
        s_v[ty][tx] = w_b;
        __syncthreads();

        if(active)
        {
            const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
            double       corr  = 0.0;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                corr += W.abd_precond_inv[bidx(dbase + c, e, Bs)] * s_v[c][tx];
            s_z[b][ty][tx] -= corr;
        }
        __syncthreads();
    }

    if(active)
    {
        for(int b = 0; b < T.abd_body_num; ++b)
            W.cg_z_f32[bidx(b * 12 + ty, e, Bs)] = static_cast<float>(s_z[b][ty][tx]);
    }
}

// Fast Shared-Memory Resident dim3(8, 12) FP32 ABD SBSGS Preconditioner (<= 40 bodies, STACK: 0!)
__global__ void k_pcg_apply_abd_sbsgs_smem_f32(DeviceSceneTemplate T,
                                               DeviceWorldState    W,
                                               const int*          envs,
                                               int                 n_envs,
                                               bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    __shared__ float s_z[MAX_SMEM_ABD_BODIES][12][9];
    __shared__ float s_v[12][9];

    const int  tx     = threadIdx.x;  // 0..7
    const int  ty     = threadIdx.y;  // 0..11
    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const bool active = (e >= 0 && (is_init || !W.cg_converged[e]));
    const int  Bs     = W.B_stride;

    for(int b = 0; b < T.abd_body_num; ++b)
    {
        const bool fixed_b = (T.abd_is_fixed[b] != 0);
        float      val     = 0.0f;
        if(active)
        {
            if(is_init)
            {
                val = static_cast<float>(W.rhs_grad[bidx(b * 12 + ty, e, Bs)]);
                W.cg_x_f32[bidx(b * 12 + ty, e, Bs)] = 0.0f;
                W.cg_r_f32[bidx(b * 12 + ty, e, Bs)] = val;
            }
            else
            {
                val = W.cg_r_f32[bidx(b * 12 + ty, e, Bs)];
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
                    float        sub  = 0.0f;
                    const size_t base = static_cast<size_t>(s) * 144 + ty * 12;
#pragma unroll
                    for(int c = 0; c < 12; ++c)
                        sub += W.abd_bsr_val_f32[bidx(base + c, e, Bs)] * s_z[col_b][c][tx];
                    val -= sub;
                }
            }
        }

        s_v[ty][tx] = val;
        __syncthreads();

        float z_b = 0.0f;
        if(active && !fixed_b)
        {
            const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                z_b += W.abd_precond_inv_f32[bidx(dbase + c, e, Bs)] * s_v[c][tx];
        }
        s_z[b][ty][tx] = z_b;
        __syncthreads();
    }

    for(int b = T.abd_body_num - 1; b >= 0; --b)
    {
        if(T.abd_is_fixed[b]) continue;
        float     sum_u     = 0.0f;
        bool      has_upper = false;
        const int r_beg     = T.abd_bsr_row_ptr[b];
        const int r_end     = T.abd_bsr_row_ptr[b + 1];
        for(int s = r_beg; s < r_end; ++s)
        {
            const int col_b = T.abd_bsr_col_idx[s];
            if(col_b <= b || T.abd_is_fixed[col_b]) continue;
            has_upper = true;
            if(active)
            {
                const size_t base = static_cast<size_t>(s) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    sum_u += W.abd_bsr_val_f32[bidx(base + c, e, Bs)] * s_z[col_b][c][tx];
            }
        }
        if(has_upper)
        {
            s_v[ty][tx] = sum_u;
            __syncthreads();
            if(active)
            {
                float        corr  = 0.0f;
                const size_t dbase = static_cast<size_t>(b) * 144 + ty * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    corr += W.abd_precond_inv_f32[bidx(dbase + c, e, Bs)] * s_v[c][tx];
                s_z[b][ty][tx] -= corr;
            }
            __syncthreads();
        }
    }

    if(active)
    {
        for(int b = 0; b < T.abd_body_num; ++b)
            W.cg_z_f32[bidx(b * 12 + ty, e, Bs)] = s_z[b][ty][tx];
    }
}

__global__ void k_pcg_apply_abd_diag_f32(DeviceSceneTemplate T,
                                         DeviceWorldState    W,
                                         const int*          envs,
                                         int                 n_envs,
                                         bool                is_init)
{
    if(T.abd_body_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || (!is_init && W.cg_converged[e])) return;
    const int Bs = W.B_stride;

    for(int b = blockIdx.y * blockDim.y + threadIdx.y;
        b < T.abd_body_num;
        b += gridDim.y * blockDim.y)
    {
        auto load_init = [&](int d) -> double {
            if(is_init)
            {
                const double val = W.rhs_grad[bidx(b * 12 + d, e, Bs)];
                W.cg_x_f32[bidx(b * 12 + d, e, Bs)] = 0.0f;
                W.cg_r_f32[bidx(b * 12 + d, e, Bs)] = static_cast<float>(val);
                return val;
            }
            return static_cast<double>(W.cg_r_f32[bidx(b * 12 + d, e, Bs)]);
        };
        const double r0 = load_init(0), r1 = load_init(1), r2 = load_init(2), r3 = load_init(3);
        const double r4 = load_init(4), r5 = load_init(5), r6 = load_init(6), r7 = load_init(7);
        const double r8 = load_init(8), r9 = load_init(9), r10 = load_init(10), r11 = load_init(11);
        if(T.abd_is_fixed[b])
        {
#pragma unroll
            for(int d = 0; d < 12; ++d)
                W.cg_z_f32[bidx(b * 12 + d, e, Bs)] = 0.0f;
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
                W.cg_z_f32[bidx(b * 12 + r, e, Bs)] = static_cast<float>(acc);
            }
        }
    }
}

__global__ void k_pcg_precond_l0_and_restrict_f32(DeviceSceneTemplate T,
                                                  DeviceWorldState    W,
                                                  const int*          envs,
                                                  int                 n_envs,
                                                  bool                is_init)
{
    __shared__ float s_r[48][32];
    const int tx      = threadIdx.x;
    const int ty      = threadIdx.y;  // 0..15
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
            float v0, v1, v2;
            if(is_init)
            {
                v0 = static_cast<float>(W.rhs_grad[bidx(abd_off + lv * 3 + 0, e, Bs)]);
                v1 = static_cast<float>(W.rhs_grad[bidx(abd_off + lv * 3 + 1, e, Bs)]);
                v2 = static_cast<float>(W.rhs_grad[bidx(abd_off + lv * 3 + 2, e, Bs)]);
                W.cg_x_f32[bidx(abd_off + lv * 3 + 0, e, Bs)] = 0.0f;
                W.cg_x_f32[bidx(abd_off + lv * 3 + 1, e, Bs)] = 0.0f;
                W.cg_x_f32[bidx(abd_off + lv * 3 + 2, e, Bs)] = 0.0f;
                W.cg_r_f32[bidx(abd_off + lv * 3 + 0, e, Bs)] = v0;
                W.cg_r_f32[bidx(abd_off + lv * 3 + 1, e, Bs)] = v1;
                W.cg_r_f32[bidx(abd_off + lv * 3 + 2, e, Bs)] = v2;
            }
            else
            {
                v0 = W.cg_r_f32[bidx(abd_off + lv * 3 + 0, e, Bs)];
                v1 = W.cg_r_f32[bidx(abd_off + lv * 3 + 1, e, Bs)];
                v2 = W.cg_r_f32[bidx(abd_off + lv * 3 + 2, e, Bs)];
            }
            if(free_v) { rx = v0; ry = v1; rz = v2; }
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
            W.cg_z_f32[bidx(abd_off + lv * 3 + 0, e, Bs)] = free_v ? z0 : 0.0f;
            W.cg_z_f32[bidx(abd_off + lv * 3 + 1, e, Bs)] = free_v ? z1 : 0.0f;
            W.cg_z_f32[bidx(abd_off + lv * 3 + 2, e, Bs)] = free_v ? z2 : 0.0f;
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

__global__ void k_pcg_prolong_coarse_mas_f32(DeviceSceneTemplate T,
                                             DeviceWorldState    W,
                                             const int*          envs,
                                             int                 n_envs,
                                             bool                is_init)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || (!is_init && W.cg_converged[e])) return;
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
        W.cg_z_f32[bidx(abd_off + lv * 3 + 0, e, Bs)] += W.mas_l1_z[bidx(c0 * 3 + 0, e, Bs)];
        W.cg_z_f32[bidx(abd_off + lv * 3 + 1, e, Bs)] += W.mas_l1_z[bidx(c0 * 3 + 1, e, Bs)];
        W.cg_z_f32[bidx(abd_off + lv * 3 + 2, e, Bs)] += W.mas_l1_z[bidx(c0 * 3 + 2, e, Bs)];
    }
}

__global__ void k_pcg_dot_chunks_f32(DeviceSceneTemplate T,
                                     DeviceWorldState    W,
                                     const float*        vec_a,
                                     const float*        vec_b,
                                     const int*          envs,
                                     int                 n_envs,
                                     bool                ignore_converged,
                                     bool                also_rr)
{
    __shared__ double s_sum[8][32];
    __shared__ double s_rr[8][32];
    const int tx    = threadIdx.x;
    const int ty    = threadIdx.y;
    const int chunk = blockIdx.y;  // 0..15
    const int ai    = blockIdx.x * 32 + tx;
    const int e     = (ai < n_envs) ? envs[ai] : -1;
    const int Bs    = W.B_stride;

    double part = 0.0;
    double rsum = 0.0;
    if(e >= 0 && (ignore_converged || !W.cg_converged[e]))
    {
        const int lane = chunk * 8 + ty;
        for(int i = lane; i < T.total_dofs; i += 128)
        {
            const double a = static_cast<double>(vec_a[bidx(i, e, Bs)]);
            const double b = static_cast<double>(vec_b[bidx(i, e, Bs)]);
            part += a * b;
            if(also_rr) rsum += a * a;
        }
    }
    s_sum[ty][tx] = part;
    if(also_rr) s_rr[ty][tx] = rsum;
    __syncthreads();

    if(ty == 0 && e >= 0)
    {
        double csum = 0.0;
#pragma unroll
        for(int k = 0; k < 8; ++k)
            csum += s_sum[k][tx];
        W.cg_red_part[bidx(chunk, e, Bs)] = csum;
        if(also_rr && W.cg_rr_part)
        {
            double cr = 0.0;
#pragma unroll
            for(int k = 0; k < 8; ++k)
                cr += s_rr[k][tx];
            W.cg_rr_part[bidx(chunk, e, Bs)] = cr;
        }
    }
}

// FP32 PCG r.z finalize with automatic SPD (r.z <= 0) steepest-descent safeguard (0 frozen worlds!)
__global__ void k_pcg_rz_finalize_f32(DeviceSceneTemplate T,
                                      DeviceWorldState    W,
                                      const int*          envs,
                                      int                 n_envs,
                                      bool                is_init,
                                      int*                d_any_active_pcg,
                                      unsigned long long* d_spd_fallbacks)
{
    const int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0) return;
    const int Bs = W.B_stride;

    double rz = 0.0;
    double rr = 0.0;
#pragma unroll
    for(int c = 0; c < 16; ++c)
    {
        rz = __dadd_rn(rz, W.cg_red_part[bidx(c, e, Bs)]);
        if(W.cg_rr_part) rr = __dadd_rn(rr, W.cg_rr_part[bidx(c, e, Bs)]);
    }

    int use_steepest = 0;
    if(isfinite(rr) && rr > 1.0e-30 && (!isfinite(rz) || rz <= 1.0e-30))
    {
        rz           = rr;
        use_steepest = 1;
        if(d_spd_fallbacks && (is_init || !W.cg_converged[e]))
            atomicAdd(d_spd_fallbacks, 1ULL);
    }

    if(is_init)
    {
        const int conv    = (!isfinite(rz) || rz <= 1.0e-30) ? 1 : 0;
        W.cg_rz0[e]       = rz;
        W.cg_rz[e]        = rz;
        W.cg_rz_new[e]    = 0.0;
        W.cg_converged[e] = conv;
        W.ls_accept[e]    = (!conv && use_steepest) ? 1 : 0;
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
            W.ls_accept[e]    = 0;
        }
        else
        {
            W.cg_rz_new[e] = rz / rz_old;
            W.cg_rz[e]     = rz;
            W.ls_accept[e] = use_steepest;
            if(d_any_active_pcg) *d_any_active_pcg = 1;
        }
    }
}

__global__ void k_pcg_update_p_f32(DeviceSceneTemplate T,
                                   DeviceWorldState    W,
                                   const int*          envs,
                                   int                 n_envs,
                                   bool                is_init)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || W.cg_converged[e]) return;
    const int    Bs   = W.B_stride;
    const float* zsrc = W.ls_accept[e] ? W.cg_r_f32 : W.cg_z_f32;

    if(is_init)
    {
        for(int i = blockIdx.y * 8 + threadIdx.y; i < T.total_dofs; i += gridDim.y * 8)
            W.cg_p_f32[bidx(i, e, Bs)] = zsrc[bidx(i, e, Bs)];
    }
    else
    {
        const float beta = static_cast<float>(W.cg_rz_new[e]);
        for(int i = blockIdx.y * 8 + threadIdx.y; i < T.total_dofs; i += gridDim.y * 8)
            W.cg_p_f32[bidx(i, e, Bs)] = zsrc[bidx(i, e, Bs)] + beta * W.cg_p_f32[bidx(i, e, Bs)];
    }
}

__global__ void k_pcg_bsr_spmv_and_lift_f32(DeviceSceneTemplate T,
                                            DeviceWorldState    W,
                                            const int*          envs,
                                            int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || W.cg_converged[e]) return;
    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    for(int ab_dof = blockIdx.y * blockDim.y + threadIdx.y;
        ab_dof < abd_off;
        ab_dof += gridDim.y * blockDim.y)
    {
        const int b = ab_dof / 12;
        const int r = ab_dof % 12;
        if(T.abd_is_fixed[b])
        {
            W.cg_Ap_f32[bidx(ab_dof, e, Bs)] = 0.0f;
            continue;
        }
        if(T.abd_bsr_nnz > T.abd_body_num)
        {
            double    acc   = 0.0;
            const int r_beg = T.abd_bsr_row_ptr[b];
            const int r_end = T.abd_bsr_row_ptr[b + 1];
            for(int s = r_beg; s < r_end; ++s)
            {
                const int    col_b = T.abd_bsr_col_idx[s];
                const size_t base  = static_cast<size_t>(s) * 144 + r * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    acc += W.abd_bsr_val[bidx(base + c, e, Bs)]
                         * static_cast<double>(W.cg_p_f32[bidx(col_b * 12 + c, e, Bs)]);
            }
            W.cg_Ap_f32[bidx(ab_dof, e, Bs)] = static_cast<float>(acc);
        }
        else
        {
            float     acc   = 0.0f;
            const int r_beg = T.abd_bsr_row_ptr[b];
            const int r_end = T.abd_bsr_row_ptr[b + 1];
            for(int s = r_beg; s < r_end; ++s)
            {
                const int    col_b = T.abd_bsr_col_idx[s];
                const size_t base  = static_cast<size_t>(s) * 144 + r * 12;
#pragma unroll
                for(int c = 0; c < 12; ++c)
                    acc += W.abd_bsr_val_f32[bidx(base + c, e, Bs)]
                         * W.cg_p_f32[bidx(col_b * 12 + c, e, Bs)];
            }
            W.cg_Ap_f32[bidx(ab_dof, e, Bs)] = acc;
        }
    }

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        if(T.boundary_type[T.fem_vert_offset + lv] != 0)
        {
            W.cg_Ap_f32[bidx(abd_off + lv * 3 + 0, e, Bs)] = 0.0f;
            W.cg_Ap_f32[bidx(abd_off + lv * 3 + 1, e, Bs)] = 0.0f;
            W.cg_Ap_f32[bidx(abd_off + lv * 3 + 2, e, Bs)] = 0.0f;
            continue;
        }
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        const int r_beg = T.fem_bsr_row_ptr[lv];
        const int r_end = T.fem_bsr_row_ptr[lv + 1];
        for(int s = r_beg; s < r_end; ++s)
        {
            const int    col  = T.fem_bsr_col_idx[s];
            const float  px   = W.cg_p_f32[bidx(abd_off + col * 3 + 0, e, Bs)];
            const float  py   = W.cg_p_f32[bidx(abd_off + col * 3 + 1, e, Bs)];
            const float  pz   = W.cg_p_f32[bidx(abd_off + col * 3 + 2, e, Bs)];
            const size_t base = static_cast<size_t>(s) * 9;
            ax += W.fem_bsr_val_f32[bidx(base + 0, e, Bs)] * px
                + W.fem_bsr_val_f32[bidx(base + 1, e, Bs)] * py
                + W.fem_bsr_val_f32[bidx(base + 2, e, Bs)] * pz;
            ay += W.fem_bsr_val_f32[bidx(base + 3, e, Bs)] * px
                + W.fem_bsr_val_f32[bidx(base + 4, e, Bs)] * py
                + W.fem_bsr_val_f32[bidx(base + 5, e, Bs)] * pz;
            az += W.fem_bsr_val_f32[bidx(base + 6, e, Bs)] * px
                + W.fem_bsr_val_f32[bidx(base + 7, e, Bs)] * py
                + W.fem_bsr_val_f32[bidx(base + 8, e, Bs)] * pz;
        }
        W.cg_Ap_f32[bidx(abd_off + lv * 3 + 0, e, Bs)] = ax;
        W.cg_Ap_f32[bidx(abd_off + lv * 3 + 1, e, Bs)] = ay;
        W.cg_Ap_f32[bidx(abd_off + lv * 3 + 2, e, Bs)] = az;
    }
}

__device__ __forceinline__ float3 eval_chain_lifted_p_f32(const DeviceSceneTemplate& T,
                                                          const DeviceWorldState&    W,
                                                          uint32_t                   vid,
                                                          int                        e,
                                                          int                        Bs)
{
    if(static_cast<int>(vid) < T.abd_vert_num)
    {
        const int b = T.point_id_to_body_id[vid];
        if(b < 0 || T.abd_is_fixed[b])
            return make_float3(0.0f, 0.0f, 0.0f);
        const double3 xb = T.abd_point_xbar[vid];
        const float   xx = static_cast<float>(xb.x);
        const float   xy = static_cast<float>(xb.y);
        const float   xz = static_cast<float>(xb.z);
        const size_t  qb = static_cast<size_t>(b) * 12;
        const float   vx = W.cg_p_f32[bidx(qb + 0, e, Bs)]
                         + W.cg_p_f32[bidx(qb + 3, e, Bs)] * xx
                         + W.cg_p_f32[bidx(qb + 4, e, Bs)] * xy
                         + W.cg_p_f32[bidx(qb + 5, e, Bs)] * xz;
        const float   vy = W.cg_p_f32[bidx(qb + 1, e, Bs)]
                         + W.cg_p_f32[bidx(qb + 6, e, Bs)] * xx
                         + W.cg_p_f32[bidx(qb + 7, e, Bs)] * xy
                         + W.cg_p_f32[bidx(qb + 8, e, Bs)] * xz;
        const float   vz = W.cg_p_f32[bidx(qb + 2, e, Bs)]
                         + W.cg_p_f32[bidx(qb + 9, e, Bs)] * xx
                         + W.cg_p_f32[bidx(qb + 10, e, Bs)] * xy
                         + W.cg_p_f32[bidx(qb + 11, e, Bs)] * xz;
        return make_float3(vx, vy, vz);
    }
    if(T.boundary_type[vid] != 0)
        return make_float3(0.0f, 0.0f, 0.0f);
    const int abd_off = 12 * T.abd_body_num;
    const int lv      = static_cast<int>(vid) - T.fem_vert_offset;
    return make_float3(W.cg_p_f32[bidx(abd_off + lv * 3 + 0, e, Bs)],
                       W.cg_p_f32[bidx(abd_off + lv * 3 + 1, e, Bs)],
                       W.cg_p_f32[bidx(abd_off + lv * 3 + 2, e, Bs)]);
}

__global__ void k_pcg_lowrank_dots_f32(DeviceSceneTemplate T,
                                       DeviceWorldState    W,
                                       const int*          envs,
                                       int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || W.cg_converged[e]) return;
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
        float        dot  = 0.0f;
        if(nv >= 1)
        {
            const float3 p0 = eval_chain_lifted_p_f32(T, W, vids.x, e, Bs);
            dot += W.lr_u_f32[bidx(base + 0, e, Bs)] * p0.x
                 + W.lr_u_f32[bidx(base + 1, e, Bs)] * p0.y
                 + W.lr_u_f32[bidx(base + 2, e, Bs)] * p0.z;
        }
        if(nv >= 2)
        {
            const float3 p1 = eval_chain_lifted_p_f32(T, W, vids.y, e, Bs);
            dot += W.lr_u_f32[bidx(base + 3, e, Bs)] * p1.x
                 + W.lr_u_f32[bidx(base + 4, e, Bs)] * p1.y
                 + W.lr_u_f32[bidx(base + 5, e, Bs)] * p1.z;
        }
        if(nv >= 3)
        {
            const float3 p2 = eval_chain_lifted_p_f32(T, W, vids.z, e, Bs);
            dot += W.lr_u_f32[bidx(base + 6, e, Bs)] * p2.x
                 + W.lr_u_f32[bidx(base + 7, e, Bs)] * p2.y
                 + W.lr_u_f32[bidx(base + 8, e, Bs)] * p2.z;
        }
        if(nv >= 4)
        {
            const float3 p3 = eval_chain_lifted_p_f32(T, W, vids.w, e, Bs);
            dot += W.lr_u_f32[bidx(base + 9, e, Bs)] * p3.x
                 + W.lr_u_f32[bidx(base + 10, e, Bs)] * p3.y
                 + W.lr_u_f32[bidx(base + 11, e, Bs)] * p3.z;
        }
        W.lr_dot_f32[bidx(k, e, Bs)] = dot;
    }
}

// Cooperative 32-lane strided FP32 ABD low-rank contact SpMV pullback (0-ULP C1, STACK: 0!)
__global__ void k_pcg_lowrank_abd_pullback_f32(DeviceSceneTemplate T,
                                               DeviceWorldState    W,
                                               const int*          envs,
                                               int                 n_envs)
{
    if(T.abd_body_num <= 0) return;
    __shared__ float s_acc[32][12][9];

    const int tx = threadIdx.x;  // 0..7
    const int ty = threadIdx.y;  // 0..31
    const int b  = blockIdx.y;
    if(b >= T.abd_body_num) return;

    const int  ai     = blockIdx.x * 8 + tx;
    const int  e      = (ai < n_envs) ? envs[ai] : -1;
    const int  Bs     = W.B_stride;
    const bool active = (e >= 0 && !W.cg_converged[e] && W.lr_count[e] > 0 && !T.abd_is_fixed[b]);

    int beg = 0, end = 0;
    if(active)
    {
        beg = W.lr_blk_ptr[bidx(b, e, Bs)];
        end = W.lr_blk_ptr[bidx(b + 1, e, Bs)];
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    for(int p = beg + ty; p < end; p += 32)
    {
        const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
        const uint32_t k      = packed >> 2;
        const float    dot    = W.lr_dot_f32[bidx(k, e, Bs)];
        if(dot == 0.0f) continue;
        const float*   wbuf   = ((packed & 3u) == 0u) ? W.lr_abd_w0_f32 : W.lr_abd_w1_f32;
        const size_t   wb     = static_cast<size_t>(k) * 12;
        a0  += dot * wbuf[bidx(wb + 0,  e, Bs)];
        a1  += dot * wbuf[bidx(wb + 1,  e, Bs)];
        a2  += dot * wbuf[bidx(wb + 2,  e, Bs)];
        a3  += dot * wbuf[bidx(wb + 3,  e, Bs)];
        a4  += dot * wbuf[bidx(wb + 4,  e, Bs)];
        a5  += dot * wbuf[bidx(wb + 5,  e, Bs)];
        a6  += dot * wbuf[bidx(wb + 6,  e, Bs)];
        a7  += dot * wbuf[bidx(wb + 7,  e, Bs)];
        a8  += dot * wbuf[bidx(wb + 8,  e, Bs)];
        a9  += dot * wbuf[bidx(wb + 9,  e, Bs)];
        a10 += dot * wbuf[bidx(wb + 10, e, Bs)];
        a11 += dot * wbuf[bidx(wb + 11, e, Bs)];
    }

    s_acc[ty][0][tx]  = a0;  s_acc[ty][1][tx]  = a1;  s_acc[ty][2][tx]  = a2;  s_acc[ty][3][tx]  = a3;
    s_acc[ty][4][tx]  = a4;  s_acc[ty][5][tx]  = a5;  s_acc[ty][6][tx]  = a6;  s_acc[ty][7][tx]  = a7;
    s_acc[ty][8][tx]  = a8;  s_acc[ty][9][tx]  = a9;  s_acc[ty][10][tx] = a10; s_acc[ty][11][tx] = a11;
    __syncthreads();

    if(ty < 12 && end > beg)
    {
        float sum = 0.0f;
#pragma unroll
        for(int lane = 0; lane < 32; ++lane)
            sum = __fadd_rn(sum, s_acc[lane][ty][tx]);
        W.cg_Ap_f32[bidx(b * 12 + ty, e, Bs)] += sum;
    }
}

__global__ void k_pcg_lowrank_gather_pullback_f32(DeviceSceneTemplate T,
                                                  DeviceWorldState    W,
                                                  const int*          envs,
                                                  int                 n_envs)
{
    if(T.fem_vert_num <= 0) return;
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || W.cg_converged[e] || W.lr_count[e] <= 0) return;

    const int Bs      = W.B_stride;
    const int abd_off = 12 * T.abd_body_num;

    for(int lv = blockIdx.y * blockDim.y + threadIdx.y;
        lv < T.fem_vert_num;
        lv += gridDim.y * blockDim.y)
    {
        {
            const int blk = T.abd_body_num + lv;
            const int beg = W.lr_blk_ptr[bidx(blk, e, Bs)];
            const int end = W.lr_blk_ptr[bidx(blk + 1, e, Bs)];
            if(beg >= end) continue;

            float yx = 0.0f, yy = 0.0f, yz = 0.0f;
            for(int p = beg; p < end; ++p)
            {
                const uint32_t packed = W.lr_blk_entries[bidx(p, e, Bs)];
                const uint32_t k      = packed >> 2;
                const uint32_t a      = packed & 3u;
                const float    dot    = W.lr_dot_f32[bidx(k, e, Bs)];
                if(dot == 0.0f) continue;
                const size_t ubase = static_cast<size_t>(k) * 12 + a * 3;
                yx += dot * W.lr_u_f32[bidx(ubase + 0, e, Bs)];
                yy += dot * W.lr_u_f32[bidx(ubase + 1, e, Bs)];
                yz += dot * W.lr_u_f32[bidx(ubase + 2, e, Bs)];
            }
            W.cg_Ap_f32[bidx(abd_off + lv * 3 + 0, e, Bs)] += yx;
            W.cg_Ap_f32[bidx(abd_off + lv * 3 + 1, e, Bs)] += yy;
            W.cg_Ap_f32[bidx(abd_off + lv * 3 + 2, e, Bs)] += yz;
        }
    }
}

__global__ void k_pcg_update_xr_f32(DeviceSceneTemplate T,
                                    DeviceWorldState    W,
                                    const int*          envs,
                                    int                 n_envs)
{
    const int ai = blockIdx.x * 32 + threadIdx.x;
    if(ai >= n_envs) return;
    const int e = envs[ai];
    if(e < 0 || W.cg_converged[e]) return;
    const int   Bs = W.B_stride;
    const float a  = static_cast<float>(W.cg_pAp[e]);

    for(int i = blockIdx.y * 8 + threadIdx.y; i < T.total_dofs; i += gridDim.y * 8)
    {
        W.cg_x_f32[bidx(i, e, Bs)] += a * W.cg_p_f32[bidx(i, e, Bs)];
        W.cg_r_f32[bidx(i, e, Bs)] -= a * W.cg_Ap_f32[bidx(i, e, Bs)];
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
    DeviceBuf<int>                      t_tet_vert_row_ptr;
    DeviceBuf<uint32_t>                 t_tet_vert_ref;
    DeviceBuf<int>                      t_tet_bsr_gather_ptr;
    DeviceBuf<uint32_t>                 t_tet_bsr_gather_ref;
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
    DeviceBuf<double>                   t_hinge_rest_theta;
    DeviceBuf<double>                   t_hinge_ds_weight;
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

    DeviceBuf<MagneticSubDipoleGPU>             t_mag_dipoles;
    DeviceBuf<MagneticDipolePairGPU>            t_mag_pairs;
    DeviceBuf<batched_detail::MagBodyPairGroup> t_mag_groups;
    DeviceBuf<int>                              t_mag_group_color_order;
    std::vector<int>                            mag_group_color_offsets;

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
    DeviceBuf<double>                               w_env_magnet_scale;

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
    DeviceBuf<double>                               w_mas_l1_mat;
    DeviceBuf<double>                               w_mas_l2_mat;
    DeviceBuf<float>                                w_mas_l1_r;
    DeviceBuf<float>                                w_mas_l1_z;
    DeviceBuf<double>                               w_abd_precond_inv;

    DeviceBuf<double>                               w_tet_elem_grad;
    DeviceBuf<double>                               w_tet_elem_hess;
    DeviceBuf<double>                               w_energy_part;
    DeviceBuf<int>                                  w_energy_inf;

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
    DeviceBuf<int>                                  w_init_envs;
    DeviceBuf<int>                                  w_done_envs;
    DeviceBuf<int>                                  w_rb_envs;
    DeviceBuf<int>                                  w_pcg_active_flag;
    DeviceBuf<unsigned long long>                   w_spd_fallbacks;

    // Template extensions for v0.9.2 RL (per-body friction, inverse METIS map, physical PD, ABD ref frames)
    DeviceBuf<double>                               t_vert_mu;
    DeviceBuf<double>                               t_vert_mu_gd;
    DeviceBuf<int>                                  t_input_to_metis;
    DeviceBuf<double>                               t_drive_kp;
    DeviceBuf<double>                               t_drive_kd;
    DeviceBuf<double>                               t_drive_armature;
    DeviceBuf<double3>                              t_abd_ref_xbar;
    DeviceBuf<double>                               t_abd_ref_R0;
    DeviceBuf<double>                               t_abd_A0_inv;
    DeviceBuf<double3>                              t_abd_t_ref0;
    DeviceBuf<int>                                  t_abd_tree_order;
    DeviceBuf<int>                                  t_abd_tree_parent;
    DeviceBuf<int>                                  t_abd_tree_slot_bp;
    DeviceBuf<int>                                  t_abd_tree_slot_pb;

    // Extra world control buffers for physical PD velocity target & feedforward torque bias
    DeviceBuf<double>                               w_ctrl_qd_target;
    DeviceBuf<double>                               w_ctrl_torque_bias;

    // Optional FP32 mixed-precision PCG buffers (allocated lazily when use_fp32_pcg is enabled)
    DeviceBuf<float>                                w_fem_bsr_val_f32;
    DeviceBuf<float>                                w_abd_bsr_val_f32;
    DeviceBuf<float>                                w_abd_precond_inv_f32;
    DeviceBuf<float>                                w_lr_u_f32;
    DeviceBuf<float>                                w_lr_dot_f32;
    DeviceBuf<float>                                w_lr_abd_w0_f32;
    DeviceBuf<float>                                w_lr_abd_w1_f32;
    DeviceBuf<float>                                w_cg_x_f32;
    DeviceBuf<float>                                w_cg_r_f32;
    DeviceBuf<float>                                w_cg_z_f32;
    DeviceBuf<float>                                w_cg_p_f32;
    DeviceBuf<float>                                w_cg_Ap_f32;
    DeviceBuf<double>                               w_cg_rr_part;

    // Persistent contiguous [B, ...] float32 GPU buffers for zero-copy PyTorch / DLPack views
    mutable bool                                    rl_views_allocated = false;
    mutable DeviceBuf<float>                        v_vertices_f32;
    mutable DeviceBuf<float>                        v_fem_pos_f32;
    mutable DeviceBuf<float>                        v_fem_vel_f32;
    mutable DeviceBuf<float>                        v_abd_poses_f32;
    mutable DeviceBuf<float>                        v_abd_vels_f32;
    mutable DeviceBuf<float>                        v_dof_pos_f32;
    mutable DeviceBuf<float>                        v_dof_vel_f32;

    // Cached topological kinematic-tree FK plans keyed by root_body_id
    struct FKTreePlan
    {
        int                                            root_body = -1;
        std::vector<int>                               h_bodies;
        std::vector<batched_detail::ArticulationFKStep> h_steps;
        DeviceBuf<int>                                 d_bodies;
        DeviceBuf<batched_detail::ArticulationFKStep>  d_steps;
    };
    std::unordered_map<int, std::unique_ptr<FKTreePlan>> fk_plans;
    int                                                  default_art_root = -1;

    // Mapped pinned sync block & CUDA Graph cache for K-iter PCG inner block
    batched_detail::PinnedSyncFlags*                h_sync_flags       = nullptr;
    batched_detail::PinnedSyncFlags*                d_sync_flags       = nullptr;
    cudaStream_t                                    compute_stream     = nullptr;
    cudaEvent_t                                     stream_fence_event = nullptr;
    std::unordered_map<int, cudaGraphExec_t>        pcg_graphs;
    int                                             pcg_graph_check_int = 0;

    mutable DeviceBuf<double>                       w_export_scratch;

    ~Impl()
    {
        clear_pcg_graphs();
        if(stream_fence_event)
        {
            cudaEventDestroy(stream_fence_event);
            stream_fence_event = nullptr;
        }
        if(compute_stream)
        {
            cudaStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }
        if(h_sync_flags)
        {
            cudaFreeHost(h_sync_flags);
            h_sync_flags = nullptr;
            d_sync_flags = nullptr;
        }
    }

    void clear_pcg_graphs()
    {
        for(auto& kv : pcg_graphs)
        {
            if(kv.second)
                cudaGraphExecDestroy(kv.second);
        }
        pcg_graphs.clear();
    }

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
        d_tmpl.cloth_mu                        = h.cloth_mu;
        d_tmpl.cloth_lambda                    = h.cloth_lambda;
        d_tmpl.use_neohookean_shell            = h.use_neohookean_shell ? 1 : 0;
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

        const int raw_pcg_cap = static_cast<int>(std::ceil(h.pcg_max_iter_ratio * std::max(32, d_tmpl.total_dofs)));
        int       pcg_cap_cfg = std::max(64, std::min(3000, raw_pcg_cap));
        if(const char* env_pcg = std::getenv("STIFFGIPC_PCG_CAP"))
        {
            const int v = std::atoi(env_pcg);
            if(v > 0) pcg_cap_cfg = std::max(16, std::min(3000, v));
        }
        int ls_cap_cfg = std::max(8, h.line_search_max_iter);
        if(const char* env_ls = std::getenv("STIFFGIPC_LS_CAP"))
        {
            const int v = std::atoi(env_ls);
            if(v > 0) ls_cap_cfg = std::max(4, std::min(64, v));
        }
        d_tmpl.pcg_max_iters        = pcg_cap_cfg;
        d_tmpl.line_search_max_iter = ls_cap_cfg;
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

        if(!h.vert_mu.empty())    t_vert_mu.upload(h.vert_mu, vram_bytes);
        if(!h.vert_mu_gd.empty()) t_vert_mu_gd.upload(h.vert_mu_gd, vram_bytes);
        d_tmpl.vert_mu    = t_vert_mu.ptr;
        d_tmpl.vert_mu_gd = t_vert_mu_gd.ptr;

        std::vector<int> inv_m2i(h.num_verts, 0);
        for(int mv = 0; mv < h.num_verts; ++mv)
        {
            const int iv = (mv < static_cast<int>(h.vertex_metis_to_input.size()))
                             ? h.vertex_metis_to_input[mv]
                             : mv;
            if(iv >= 0 && iv < h.num_verts) inv_m2i[iv] = mv;
        }
        t_input_to_metis.upload(inv_m2i, vram_bytes);
        d_tmpl.input_to_metis = t_input_to_metis.ptr;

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

        // Build deterministic zero-atomic CSR gather lists for full-SM parallel tet evaluation
        // (iterating in tet_order preserves 0-ULP identical addition order to colored assembly!)
        const int                        n_fem_nnz = static_cast<int>(fem_col_idx.size());
        std::vector<std::vector<uint32_t>> v_tet_buckets(n_fv);
        std::vector<std::vector<uint32_t>> s_tet_buckets(n_fem_nnz);
        for(int ci = 0; ci < n_tets; ++ci)
        {
            const int      tid   = tet_order[ci];
            const uint4    tet   = h.fem_tets[tid];
            const uint32_t gv[4] = {tet.x, tet.y, tet.z, tet.w};
            for(int a = 0; a < 4; ++a)
            {
                if(h.boundary_type[gv[a]] != 0) continue;
                const int lv = tet_nodes[tid][a];
                if(lv >= 0 && lv < n_fv)
                    v_tet_buckets[lv].push_back((static_cast<uint32_t>(tid) << 2) | static_cast<uint32_t>(a));
            }
            for(int ii = 0; ii < 4; ++ii)
            {
                if(h.boundary_type[gv[ii]] != 0) continue;
                for(int jj = ii; jj < 4; ++jj)
                {
                    if(h.boundary_type[gv[jj]] != 0) continue;
                    const uint32_t ub   = static_cast<uint32_t>(batched_detail::tet_upper_blk10(ii, jj));
                    const int      s_ij = tet_slots[tid * 16 + ii * 4 + jj];
                    if(s_ij >= 0 && s_ij < n_fem_nnz)
                        s_tet_buckets[s_ij].push_back((static_cast<uint32_t>(tid) << 5) | (ub << 1) | 0u);
                    if(ii != jj)
                    {
                        const int s_ji = tet_slots[tid * 16 + jj * 4 + ii];
                        if(s_ji >= 0 && s_ji < n_fem_nnz)
                            s_tet_buckets[s_ji].push_back((static_cast<uint32_t>(tid) << 5) | (ub << 1) | 1u);
                    }
                }
            }
        }
        std::vector<int>      tet_vert_row_ptr(n_fv + 1, 0);
        std::vector<uint32_t> tet_vert_ref;
        for(int lv = 0; lv < n_fv; ++lv)
        {
            tet_vert_row_ptr[lv] = static_cast<int>(tet_vert_ref.size());
            tet_vert_ref.insert(tet_vert_ref.end(), v_tet_buckets[lv].begin(), v_tet_buckets[lv].end());
        }
        tet_vert_row_ptr[n_fv] = static_cast<int>(tet_vert_ref.size());

        std::vector<int>      tet_bsr_gather_ptr(n_fem_nnz + 1, 0);
        std::vector<uint32_t> tet_bsr_gather_ref;
        for(int s = 0; s < n_fem_nnz; ++s)
        {
            tet_bsr_gather_ptr[s] = static_cast<int>(tet_bsr_gather_ref.size());
            tet_bsr_gather_ref.insert(tet_bsr_gather_ref.end(), s_tet_buckets[s].begin(), s_tet_buckets[s].end());
        }
        tet_bsr_gather_ptr[n_fem_nnz] = static_cast<int>(tet_bsr_gather_ref.size());

        t_fem_tets.upload(h.fem_tets, vram_bytes);
        t_fem_dm_inv.upload(h.fem_dm_inv, vram_bytes);
        t_fem_vol.upload(h.fem_vol, vram_bytes);
        t_fem_len_rate.upload(h.fem_len_rate, vram_bytes);
        t_fem_vol_rate.upload(h.fem_vol_rate, vram_bytes);
        t_tet_bsr_slots.upload(tet_slots, vram_bytes);
        t_tet_color_order.upload(tet_order, vram_bytes);
        t_tet_vert_row_ptr.upload(tet_vert_row_ptr, vram_bytes);
        t_tet_vert_ref.upload(tet_vert_ref, vram_bytes);
        t_tet_bsr_gather_ptr.upload(tet_bsr_gather_ptr, vram_bytes);
        t_tet_bsr_gather_ref.upload(tet_bsr_gather_ref, vram_bytes);

        d_tmpl.num_fem_tets       = n_tets;
        d_tmpl.fem_tets           = t_fem_tets.ptr;
        d_tmpl.fem_dm_inv         = t_fem_dm_inv.ptr;
        d_tmpl.fem_vol            = t_fem_vol.ptr;
        d_tmpl.fem_len_rate       = t_fem_len_rate.ptr;
        d_tmpl.fem_vol_rate       = t_fem_vol_rate.ptr;
        d_tmpl.tet_bsr_slots      = t_tet_bsr_slots.ptr;
        d_tmpl.tet_color_order    = t_tet_color_order.ptr;
        d_tmpl.tet_vert_row_ptr   = t_tet_vert_row_ptr.ptr;
        d_tmpl.tet_vert_ref       = t_tet_vert_ref.ptr;
        d_tmpl.tet_bsr_gather_ptr = t_tet_bsr_gather_ptr.ptr;
        d_tmpl.tet_bsr_gather_ref = t_tet_bsr_gather_ref.ptr;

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

        std::vector<double> h_hinge_rest_theta(n_hinges, 0.0);
        std::vector<double> h_hinge_ds_weight(n_hinges, 0.0);
        double              max_abs_rest_theta = 0.0;
        for(int hid = 0; hid < n_hinges; ++hid)
        {
            const uint2 ed  = h.tri_edges[hid];
            const uint2 adj = h.tri_edge_adj[hid];
            if(adj.y == static_cast<uint32_t>(-1)) continue;
            const double3 r0 = h.rest_vertices[ed.x];
            const double3 r1 = h.rest_vertices[ed.y];
            const double3 r2 = h.rest_vertices[adj.x];
            const double3 r3 = h.rest_vertices[adj.y];

            double  th0 = 0.0;
            double3 dg0, dg1, dg2, dg3;
            if(batched_detail::eval_dihedral_angle_and_grad(r0, r1, r2, r3, th0, false, dg0, dg1, dg2, dg3))
            {
                h_hinge_rest_theta[hid] = th0;
                max_abs_rest_theta      = std::max(max_abs_rest_theta, std::abs(th0));

                const double3 e0 = make_double3(r1.x - r0.x, r1.y - r0.y, r1.z - r0.z);
                const double3 e1 = make_double3(r2.x - r0.x, r2.y - r0.y, r2.z - r0.z);
                const double3 e2 = make_double3(r3.x - r0.x, r3.y - r0.y, r3.z - r0.z);
                const double  l2 = e0.x * e0.x + e0.y * e0.y + e0.z * e0.z;
                const double3 c1 = make_double3(e0.y * e1.z - e0.z * e1.y,
                                                e0.z * e1.x - e0.x * e1.z,
                                                e0.x * e1.y - e0.y * e1.x);
                const double3 c2 = make_double3(e0.y * e2.z - e0.z * e2.y,
                                                e0.z * e2.x - e0.x * e2.z,
                                                e0.x * e2.y - e0.y * e2.x);
                const double  a  = 0.5 * std::sqrt(c1.x * c1.x + c1.y * c1.y + c1.z * c1.z)
                                 + 0.5 * std::sqrt(c2.x * c2.x + c2.y * c2.y + c2.z * c2.z);
                h_hinge_ds_weight[hid] = (a > 1.0e-20) ? ((3.0 / 3.7) * l2 / a) : 0.0;
            }
        }

        t_tri_edges.upload(h.tri_edges, vram_bytes);
        t_tri_edge_adj.upload(h.tri_edge_adj, vram_bytes);
        t_quad_bending_Q.upload(h.quad_bending_Q, vram_bytes);
        t_hinge_rest_theta.upload(h_hinge_rest_theta, vram_bytes);
        t_hinge_ds_weight.upload(h_hinge_ds_weight, vram_bytes);
        t_hinge_bsr_slots.upload(hinge_slots, vram_bytes);
        t_hinge_color_order.upload(hinge_order, vram_bytes);

        d_tmpl.num_hinges           = n_hinges;
        d_tmpl.use_dihedral_bending = (h.use_dihedral_bending || max_abs_rest_theta > 1.0e-4) ? 1 : 0;
        d_tmpl.tri_edges            = t_tri_edges.ptr;
        d_tmpl.tri_edge_adj         = t_tri_edge_adj.ptr;
        d_tmpl.quad_bending_Q       = t_quad_bending_Q.ptr;
        d_tmpl.hinge_rest_theta     = t_hinge_rest_theta.ptr;
        d_tmpl.hinge_ds_weight      = t_hinge_ds_weight.ptr;
        d_tmpl.hinge_bsr_slots      = t_hinge_bsr_slots.ptr;
        d_tmpl.hinge_color_order    = t_hinge_color_order.ptr;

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
                // Connected-component spatial Morton + greedy BSR-neighbor 16-vertex MAS clustering
                // (prevents mixing disconnected shells/solids and cuts multi-body PCG iters by 5x-10x!)
                auto expand_bits10 = [](uint32_t v) -> uint32_t {
                    v = (v * 0x00010001u) & 0xFF0000FFu;
                    v = (v * 0x00000101u) & 0x0F00F00Fu;
                    v = (v * 0x00000011u) & 0xC30C30C3u;
                    v = (v * 0x00000005u) & 0x49249249u;
                    return v;
                };
                auto morton30 = [&](double nx, double ny, double nz) -> uint32_t {
                    const uint32_t ix = static_cast<uint32_t>(std::min(1023.0, std::max(0.0, nx * 1023.0)));
                    const uint32_t iy = static_cast<uint32_t>(std::min(1023.0, std::max(0.0, ny * 1023.0)));
                    const uint32_t iz = static_cast<uint32_t>(std::min(1023.0, std::max(0.0, nz * 1023.0)));
                    return (expand_bits10(ix) << 2) | (expand_bits10(iy) << 1) | expand_bits10(iz);
                };

                std::vector<int> comp_id(n_fv, -1);
                std::vector<int> assigned(n_fv, 0);
                std::vector<int> morton_rank(n_fv, 0);
                int              n_comps = 0;

                l0_slot_to_lv.clear();
                for(int root = 0; root < n_fv; ++root)
                {
                    if(comp_id[root] >= 0) continue;
                    std::vector<int> comp_verts;
                    std::queue<int>  q;
                    comp_id[root] = n_comps;
                    q.push(root);
                    while(!q.empty())
                    {
                        const int u = q.front();
                        q.pop();
                        comp_verts.push_back(u);
                        for(int k = fem_row_ptr[u]; k < fem_row_ptr[u + 1]; ++k)
                        {
                            const int v = fem_col_idx[k];
                            if(v >= 0 && v < n_fv && comp_id[v] < 0)
                            {
                                comp_id[v] = n_comps;
                                q.push(v);
                            }
                        }
                    }

                    double3 bmin = make_double3(1.0e30, 1.0e30, 1.0e30);
                    double3 bmax = make_double3(-1.0e30, -1.0e30, -1.0e30);
                    for(int u : comp_verts)
                    {
                        const double3 p = h.rest_vertices[h.fem_vert_offset + u];
                        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
                        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
                    }
                    const double dx = std::max(1.0e-12, bmax.x - bmin.x);
                    const double dy = std::max(1.0e-12, bmax.y - bmin.y);
                    const double dz = std::max(1.0e-12, bmax.z - bmin.z);

                    std::vector<std::pair<uint32_t, int>> mlist;
                    mlist.reserve(comp_verts.size());
                    for(int u : comp_verts)
                    {
                        const double3 p = h.rest_vertices[h.fem_vert_offset + u];
                        mlist.emplace_back(morton30((p.x - bmin.x) / dx, (p.y - bmin.y) / dy, (p.z - bmin.z) / dz), u);
                    }
                    std::sort(mlist.begin(), mlist.end());
                    for(size_t idx = 0; idx < mlist.size(); ++idx)
                        morton_rank[mlist[idx].second] = static_cast<int>(idx);

                    struct ClusterRec
                    {
                        uint32_t    mcode;
                        int         slots[16];
                    };
                    std::vector<ClusterRec> comp_clusters;
                    for(const auto& pr : mlist)
                    {
                        const int seed = pr.second;
                        if(assigned[seed]) continue;
                        ClusterRec cl;
                        for(int s = 0; s < 16; ++s) cl.slots[s] = -1;
                        cl.slots[0]    = seed;
                        assigned[seed] = 1;
                        int csize      = 1;

                        while(csize < 16)
                        {
                            int best_v     = -1;
                            int best_score = -1;
                            int best_rank  = std::numeric_limits<int>::max();
                            for(int s = 0; s < csize; ++s)
                            {
                                const int u = cl.slots[s];
                                for(int k = fem_row_ptr[u]; k < fem_row_ptr[u + 1]; ++k)
                                {
                                    const int cand = fem_col_idx[k];
                                    if(cand < 0 || cand >= n_fv || assigned[cand] || comp_id[cand] != n_comps)
                                        continue;
                                    int score = 0;
                                    for(int s2 = 0; s2 < csize; ++s2)
                                        if(find_bsr_slot(fem_row_ptr, fem_col_idx, cand, cl.slots[s2]) >= 0)
                                            ++score;
                                    if(score > best_score || (score == best_score && morton_rank[cand] < best_rank))
                                    {
                                        best_score = score;
                                        best_rank  = morton_rank[cand];
                                        best_v     = cand;
                                    }
                                }
                            }
                            if(best_v < 0) break;
                            cl.slots[csize++] = best_v;
                            assigned[best_v]  = 1;
                        }

                        double3 cen = make_double3(0.0, 0.0, 0.0);
                        for(int s = 0; s < csize; ++s)
                        {
                            const double3 p = h.rest_vertices[h.fem_vert_offset + cl.slots[s]];
                            cen.x += p.x; cen.y += p.y; cen.z += p.z;
                        }
                        cen.x /= csize; cen.y /= csize; cen.z /= csize;
                        cl.mcode = morton30((cen.x - bmin.x) / dx, (cen.y - bmin.y) / dy, (cen.z - bmin.z) / dz);
                        comp_clusters.push_back(cl);
                    }

                    std::sort(comp_clusters.begin(), comp_clusters.end(),
                              [](const ClusterRec& a, const ClusterRec& b) { return a.mcode < b.mcode; });
                    for(const auto& cl : comp_clusters)
                        for(int s = 0; s < 16; ++s)
                            l0_slot_to_lv.push_back(cl.slots[s]);
                    ++n_comps;
                }
                n_l0 = static_cast<int>(l0_slot_to_lv.size() / 16);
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
        for(const auto& mp : h.mag_body_pairs) add_abd_edge(mp.body_a, mp.body_b);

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

        // Detect acyclic ABD joint forest (<= MAX_SMEM_ABD_BODIES) for Exact Zero-Fill Sparse Tree Block-Schur Preconditioner
        bool is_forest = (nb > 0 && nb <= batched_detail::MAX_SMEM_ABD_BODIES
                          && abd_col_idx.size() > static_cast<size_t>(nb));
        if(const char* env_tree = std::getenv("STIFFGIPC_ABD_TREE_PRECOND"))
        {
            if(std::atoi(env_tree) == 0) is_forest = false;
        }
        std::vector<int> tree_order;
        std::vector<int> tree_parent;
        std::vector<int> tree_slot_bp;
        std::vector<int> tree_slot_pb;
        if(is_forest)
        {
            std::vector<int> state(nb, 0);
            std::vector<int> parent_of_body(nb, -1);
            std::vector<int> bfs_list;
            bfs_list.reserve(nb);
            for(int root = 0; root < nb && is_forest; ++root)
            {
                if(h.abd_is_fixed[root] || state[root] != 0) continue;
                state[root]          = 1;
                parent_of_body[root] = -1;
                size_t q_head        = bfs_list.size();
                bfs_list.push_back(root);
                while(q_head < bfs_list.size() && is_forest)
                {
                    const int u = bfs_list[q_head++];
                    for(int v : abd_adj[u])
                    {
                        if(v == u || h.abd_is_fixed[v]) continue;
                        if(v == parent_of_body[u]) continue;
                        if(state[v] != 0)
                        {
                            is_forest = false;
                            break;
                        }
                        state[v]          = 1;
                        parent_of_body[v] = u;
                        bfs_list.push_back(v);
                    }
                }
            }
            if(is_forest)
            {
                tree_order.reserve(nb);
                for(int k = static_cast<int>(bfs_list.size()) - 1; k >= 0; --k)
                    tree_order.push_back(bfs_list[k]);
                for(int b = 0; b < nb; ++b)
                {
                    if(h.abd_is_fixed[b])
                    {
                        parent_of_body[b] = -1;
                        tree_order.push_back(b);
                    }
                }
                tree_parent.resize(nb, -1);
                tree_slot_bp.resize(nb, -1);
                tree_slot_pb.resize(nb, -1);
                for(int idx = 0; idx < nb; ++idx)
                {
                    const int b      = tree_order[idx];
                    const int p      = parent_of_body[b];
                    tree_parent[idx] = p;
                    if(p >= 0)
                    {
                        tree_slot_bp[idx] = find_bsr_slot(abd_row_ptr, abd_col_idx, b, p);
                        tree_slot_pb[idx] = find_bsr_slot(abd_row_ptr, abd_col_idx, p, b);
                        if(tree_slot_bp[idx] < 0 || tree_slot_pb[idx] < 0)
                        {
                            is_forest = false;
                            break;
                        }
                    }
                }
            }
        }
        if(is_forest)
        {
            t_abd_tree_order.upload(tree_order, vram_bytes);
            t_abd_tree_parent.upload(tree_parent, vram_bytes);
            t_abd_tree_slot_bp.upload(tree_slot_bp, vram_bytes);
            t_abd_tree_slot_pb.upload(tree_slot_pb, vram_bytes);
            d_tmpl.abd_is_forest    = 1;
            d_tmpl.abd_tree_order   = t_abd_tree_order.ptr;
            d_tmpl.abd_tree_parent  = t_abd_tree_parent.ptr;
            d_tmpl.abd_tree_slot_bp = t_abd_tree_slot_bp.ptr;
            d_tmpl.abd_tree_slot_pb = t_abd_tree_slot_pb.ptr;
        }
        else
        {
            d_tmpl.abd_is_forest    = 0;
            d_tmpl.abd_tree_order   = nullptr;
            d_tmpl.abd_tree_parent  = nullptr;
            d_tmpl.abd_tree_slot_bp = nullptr;
            d_tmpl.abd_tree_slot_pb = nullptr;
        }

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

        const int nm_d = static_cast<int>(h.mag_dipoles.size());
        const int nm_p = static_cast<int>(h.mag_pairs.size());
        std::map<std::pair<int, int>, std::vector<MagneticDipolePairGPU>> mag_by_bodypair;
        for(const auto& mp : h.mag_pairs)
            mag_by_bodypair[std::make_pair(mp.body_a, mp.body_b)].push_back(mp);

        std::vector<MagneticDipolePairGPU>            sorted_mag_pairs;
        std::vector<batched_detail::MagBodyPairGroup> mag_groups;
        std::vector<std::vector<int>>                 mag_grp_nodes;
        sorted_mag_pairs.reserve(nm_p);
        for(const auto& kv : mag_by_bodypair)
        {
            const int ba = kv.first.first;
            const int bb = kv.first.second;
            const int beg = static_cast<int>(sorted_mag_pairs.size());
            for(const auto& mp : kv.second)
                sorted_mag_pairs.push_back(mp);
            const int end = static_cast<int>(sorted_mag_pairs.size());
            const int s_aa = find_bsr_slot(abd_row_ptr, abd_col_idx, ba, ba);
            const int s_bb = find_bsr_slot(abd_row_ptr, abd_col_idx, bb, bb);
            const bool movable_pair = (h.abd_is_fixed[ba] == 0 && h.abd_is_fixed[bb] == 0);
            const int s_ab = movable_pair ? find_bsr_slot(abd_row_ptr, abd_col_idx, ba, bb) : -1;
            const int s_ba = movable_pair ? find_bsr_slot(abd_row_ptr, abd_col_idx, bb, ba) : -1;
            mag_groups.push_back(batched_detail::MagBodyPairGroup{
                beg, end, ba, bb, make_int4(s_aa, s_ab, s_ba, s_bb)});
            mag_grp_nodes.push_back({ba, bb});
        }
        const int nm_g = static_cast<int>(mag_groups.size());
        std::vector<int> mag_grp_order;
        build_greedy_coloring(nm_g, nb, mag_grp_nodes, mag_grp_order, mag_group_color_offsets);

        t_mag_dipoles.upload(h.mag_dipoles, vram_bytes);
        t_mag_pairs.upload(sorted_mag_pairs, vram_bytes);
        t_mag_groups.upload(mag_groups, vram_bytes);
        t_mag_group_color_order.upload(mag_grp_order, vram_bytes);
        d_tmpl.mag_scale             = h.mag_scale;
        d_tmpl.mag_eps               = h.mag_eps;
        d_tmpl.mag_r_on              = h.mag_r_on;
        d_tmpl.mag_r_off             = h.mag_r_off;
        d_tmpl.num_mag_dipoles       = nm_d;
        d_tmpl.num_mag_pairs         = nm_p;
        d_tmpl.num_mag_groups        = nm_g;
        d_tmpl.mag_dipoles           = t_mag_dipoles.ptr;
        d_tmpl.mag_pairs             = t_mag_pairs.ptr;
        d_tmpl.mag_groups            = t_mag_groups.ptr;
        d_tmpl.mag_group_color_order = t_mag_group_color_order.ptr;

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

        // Default ABD reference frames: t_ref0 = p0 (COM / origin in load pose), R_ref0 = I_3
        if(nb > 0)
        {
            std::vector<double3> ref_xbar(nb, make_double3(0.0, 0.0, 0.0));
            std::vector<double>  ref_R0(nb * 9, 0.0);
            std::vector<double>  a0_inv(nb * 9, 0.0);
            std::vector<double3> t_ref0(nb, make_double3(0.0, 0.0, 0.0));
            for(int b = 0; b < nb; ++b)
            {
                const Eigen::Vector3d p0 = h.abd_init_q[b].head<3>();
                const Matrix3x3       A0 = extract_A(h.abd_init_q[b]);
                const Matrix3x3       Ai = A0.inverse();
                t_ref0[b]                = make_double3(p0.x(), p0.y(), p0.z());
                ref_xbar[b]              = make_double3(0.0, 0.0, 0.0);  // p0 + A0*0 = p0
                ref_R0[b * 9 + 0] = 1.0; ref_R0[b * 9 + 4] = 1.0; ref_R0[b * 9 + 8] = 1.0;
                for(int r = 0; r < 3; ++r)
                    for(int c = 0; c < 3; ++c)
                        a0_inv[b * 9 + r * 3 + c] = Ai(r, c);
            }
            t_abd_ref_xbar.upload(ref_xbar, vram_bytes);
            t_abd_ref_R0.upload(ref_R0, vram_bytes);
            t_abd_A0_inv.upload(a0_inv, vram_bytes);
            t_abd_t_ref0.upload(t_ref0, vram_bytes);
            d_tmpl.abd_ref_xbar = t_abd_ref_xbar.ptr;
            d_tmpl.abd_ref_R0   = t_abd_ref_R0.ptr;
            d_tmpl.abd_A0_inv   = t_abd_A0_inv.ptr;
            d_tmpl.abd_t_ref0   = t_abd_t_ref0.ptr;
        }
    }

    FKTreePlan* get_or_build_fk_plan(int requested_root)
    {
        const int nb = host_tmpl.abd_body_num;
        if(nb <= 0) return nullptr;

        // Build directed & undirected joint adjacency among free ABD bodies
        struct RawEdge
        {
            int     u, v;
            int     drive_idx;     // -1 = fixed
            int     is_prismatic;  // 0 = rev/fixed, 1 = pris
            Vector3 anchor_w0;
            Vector3 axis_w0;       // positive rotation/translation axis of v wrt u
            double  init_offset;
        };
        std::vector<RawEdge> edges;
        auto find_rev_anchor = [&](int p, int c) -> Vector3 {
            for(const auto& jnt : host_tmpl.joints)
            {
                if(jnt.has_direction_constraint == 0 && jnt.num_points > 0)
                {
                    if(jnt.parent_body_id == p && jnt.child_body_id == c)
                    {
                        const Vector3   p0 = host_tmpl.abd_init_q[p].head<3>();
                        const Matrix3x3 A0 = extract_A(host_tmpl.abd_init_q[p]);
                        Vector3         acc = Vector3::Zero();
                        for(int k = 0; k < jnt.num_points; ++k)
                            acc += p0 + A0 * jnt.parent_xbar[k];
                        return acc / static_cast<double>(jnt.num_points);
                    }
                    if(jnt.parent_body_id == c && jnt.child_body_id == p)
                    {
                        const Vector3   p0 = host_tmpl.abd_init_q[p].head<3>();
                        const Matrix3x3 A0 = extract_A(host_tmpl.abd_init_q[p]);
                        Vector3         acc = Vector3::Zero();
                        for(int k = 0; k < jnt.num_points; ++k)
                            acc += p0 + A0 * jnt.child_xbar[k];
                        return acc / static_cast<double>(jnt.num_points);
                    }
                }
            }
            return host_tmpl.abd_init_q[c].head<3>();
        };

        for(int i = 0; i < static_cast<int>(host_tmpl.rev_drives.size()); ++i)
        {
            const auto&     drv = host_tmpl.rev_drives[i];
            const int       p   = drv.parent_body_id;
            const int       c   = drv.child_body_id;
            const Matrix3x3 Ap0 = extract_A(host_tmpl.abd_init_q[p]);
            Vector3         ax  = (Ap0 * drv.p_bar).cross(Ap0 * drv.pN_bar);
            if(ax.norm() > 1.0e-12) ax.normalize();
            else                    ax = Vector3(0.0, 0.0, 1.0);
            const Vector3 anc = find_rev_anchor(p, c);
            edges.push_back({p, c, i, 0, anc, ax, drv.initial_angle_offset});
        }
        for(int i = 0; i < static_cast<int>(host_tmpl.pris_drives.size()); ++i)
        {
            const auto&     drv = host_tmpl.pris_drives[i];
            const int       p   = drv.parent_body_id;
            const int       c   = drv.child_body_id;
            const Matrix3x3 Ap0 = extract_A(host_tmpl.abd_init_q[p]);
            Vector3         ax  = Ap0 * drv.tp_bar;
            if(ax.norm() > 1.0e-12) ax.normalize();
            else                    ax = Vector3(1.0, 0.0, 0.0);
            const Vector3 anc = host_tmpl.abd_init_q[p].head<3>() + Ap0 * drv.Cp_bar;
            edges.push_back({p, c, static_cast<int>(host_tmpl.rev_drives.size()) + i, 1, anc, ax, 0.0});
        }
        for(const auto& jnt : host_tmpl.joints)
        {
            if(jnt.has_direction_constraint != 0)
            {
                const int     p   = jnt.parent_body_id;
                const int     c   = jnt.child_body_id;
                const Vector3 anc = host_tmpl.abd_init_q[c].head<3>();
                edges.push_back({p, c, -1, 0, anc, Vector3(0.0, 0.0, 1.0), 0.0});
            }
        }

        int root = requested_root;
        if(root < 0)
        {
            if(default_art_root >= 0)
                root = default_art_root;
            else
            {
                std::vector<int> indeg(nb, 0);
                std::vector<int> outdeg(nb, 0);
                for(const auto& ed : edges)
                {
                    if(ed.u >= 0 && ed.u < nb && ed.v >= 0 && ed.v < nb)
                    {
                        ++outdeg[ed.u];
                        ++indeg[ed.v];
                    }
                }
                int best_b = -1;
                for(int b = 0; b < nb; ++b)
                {
                    if(!host_tmpl.abd_is_fixed[b] && indeg[b] == 0 && outdeg[b] > 0)
                    {
                        best_b = b;
                        break;
                    }
                }
                if(best_b < 0)
                {
                    for(int b = 0; b < nb; ++b)
                    {
                        if(indeg[b] == 0 && outdeg[b] > 0)
                        {
                            best_b = b;
                            break;
                        }
                    }
                }
                if(best_b < 0)
                {
                    for(int b = 0; b < nb; ++b)
                        if(!host_tmpl.abd_is_fixed[b]) { best_b = b; break; }
                }
                default_art_root = best_b;
                root             = best_b;
            }
        }
        if(root < 0 || root >= nb) return nullptr;

        auto it = fk_plans.find(root);
        if(it != fk_plans.end()) return it->second.get();

        auto             plan = std::make_unique<FKTreePlan>();
        plan->root_body       = root;
        std::vector<int> vis(nb, 0);
        std::queue<int>  q;
        vis[root] = 1;
        q.push(root);
        plan->h_bodies.push_back(root);

        while(!q.empty())
        {
            const int u = q.front();
            q.pop();
            for(const auto& ed : edges)
            {
                int     child = -1;
                Vector3 ax    = ed.axis_w0;
                if(ed.u == u && ed.v >= 0 && ed.v < nb && !vis[ed.v] && !host_tmpl.abd_is_fixed[ed.v])
                {
                    child = ed.v;
                }
                else if(ed.v == u && ed.u >= 0 && ed.u < nb && !vis[ed.u] && !host_tmpl.abd_is_fixed[ed.u])
                {
                    child = ed.u;
                    ax    = -ed.axis_w0;
                }
                if(child >= 0)
                {
                    vis[child] = 1;
                    q.push(child);
                    plan->h_bodies.push_back(child);
                    batched_detail::ArticulationFKStep st{};
                    st.child_body   = child;
                    st.parent_body  = u;
                    st.drive_idx    = ed.drive_idx;
                    st.is_prismatic = ed.is_prismatic;
                    st.anchor_w0    = make_double3(ed.anchor_w0.x(), ed.anchor_w0.y(), ed.anchor_w0.z());
                    st.axis_w0      = make_double3(ax.x(), ax.y(), ax.z());
                    st.init_offset  = ed.init_offset;
                    plan->h_steps.push_back(st);
                }
            }
        }
        plan->d_bodies.upload(plan->h_bodies, vram_bytes);
        if(!plan->h_steps.empty())
            plan->d_steps.upload(plan->h_steps, vram_bytes);
        FKTreePlan* raw = plan.get();
        fk_plans[root]  = std::move(plan);
        return raw;
    }

    void ensure_fp32_pcg_buffers()
    {
        const size_t Bs         = static_cast<size_t>(d_ws.B_stride);
        const size_t n_fem_bsr  = static_cast<size_t>(d_tmpl.fem_bsr_nnz) * 9 * Bs;
        const size_t n_lr12     = static_cast<size_t>(d_ws.lr_cap) * 12 * Bs;
        const size_t n_lr1      = static_cast<size_t>(d_ws.lr_cap) * Bs;
        const size_t n_dofs     = static_cast<size_t>(d_tmpl.total_dofs) * Bs;

        if(n_fem_bsr > 0 && w_fem_bsr_val_f32.count < n_fem_bsr)
            w_fem_bsr_val_f32.alloc(n_fem_bsr, vram_bytes);
        if(w_lr_u_f32.count < n_lr12)
            w_lr_u_f32.alloc(n_lr12, vram_bytes);
        if(w_lr_dot_f32.count < n_lr1)
            w_lr_dot_f32.alloc(n_lr1, vram_bytes);
        if(d_tmpl.abd_body_num > 0)
        {
            const size_t n_abd_bsr  = static_cast<size_t>(d_tmpl.abd_bsr_nnz) * 144 * Bs;
            const size_t n_abd_pinv = static_cast<size_t>(d_tmpl.abd_body_num) * 144 * Bs;
            if(n_abd_bsr > 0 && w_abd_bsr_val_f32.count < n_abd_bsr)
                w_abd_bsr_val_f32.alloc(n_abd_bsr, vram_bytes);
            if(n_abd_pinv > 0 && w_abd_precond_inv_f32.count < n_abd_pinv)
                w_abd_precond_inv_f32.alloc(n_abd_pinv, vram_bytes);
            if(w_lr_abd_w0_f32.count < n_lr12) w_lr_abd_w0_f32.alloc(n_lr12, vram_bytes);
            if(w_lr_abd_w1_f32.count < n_lr12) w_lr_abd_w1_f32.alloc(n_lr12, vram_bytes);
        }
        if(n_dofs > 0 && w_cg_x_f32.count < n_dofs)
        {
            w_cg_x_f32.alloc(n_dofs, vram_bytes);
            w_cg_r_f32.alloc(n_dofs, vram_bytes);
            w_cg_z_f32.alloc(n_dofs, vram_bytes);
            w_cg_p_f32.alloc(n_dofs, vram_bytes);
            w_cg_Ap_f32.alloc(n_dofs, vram_bytes);
        }
        if(w_cg_rr_part.count < 16 * Bs)
            w_cg_rr_part.alloc(16 * Bs, vram_bytes);

        d_ws.fem_bsr_val_f32     = w_fem_bsr_val_f32.ptr;
        d_ws.abd_bsr_val_f32     = w_abd_bsr_val_f32.ptr;
        d_ws.abd_precond_inv_f32 = w_abd_precond_inv_f32.ptr;
        d_ws.lr_u_f32        = w_lr_u_f32.ptr;
        d_ws.lr_dot_f32      = w_lr_dot_f32.ptr;
        d_ws.lr_abd_w0_f32   = w_lr_abd_w0_f32.ptr;
        d_ws.lr_abd_w1_f32   = w_lr_abd_w1_f32.ptr;
        d_ws.cg_x_f32        = w_cg_x_f32.ptr;
        d_ws.cg_r_f32        = w_cg_r_f32.ptr;
        d_ws.cg_z_f32        = w_cg_z_f32.ptr;
        d_ws.cg_p_f32        = w_cg_p_f32.ptr;
        d_ws.cg_Ap_f32       = w_cg_Ap_f32.ptr;
        d_ws.cg_rr_part      = w_cg_rr_part.ptr;
    }

    void ensure_rl_view_buffers() const
    {
        if(rl_views_allocated) return;
        CUDA_SAFE_CALL(cudaSetDevice(cfg.cuda_device));
        const size_t B     = static_cast<size_t>(d_ws.B);
        const size_t n_v   = B * std::max(1, d_tmpl.num_verts) * 3;
        const size_t n_fv  = B * std::max(1, d_tmpl.fem_vert_num) * 3;
        const size_t n_ab7 = B * std::max(1, d_tmpl.abd_body_num) * 7;
        const size_t n_ab6 = B * std::max(1, d_tmpl.abd_body_num) * 6;
        const size_t n_drv = B * std::max(1, d_tmpl.num_rev_drives + d_tmpl.num_pris_drives);

        size_t& trk = const_cast<size_t&>(vram_bytes);
        v_vertices_f32.alloc(n_v, trk);
        v_fem_pos_f32.alloc(n_fv, trk);
        v_fem_vel_f32.alloc(n_fv, trk);
        v_abd_poses_f32.alloc(n_ab7, trk);
        v_abd_vels_f32.alloc(n_ab6, trk);
        v_dof_pos_f32.alloc(n_drv, trk);
        v_dof_vel_f32.alloc(n_drv, trk);
        rl_views_allocated = true;
    }

    void sync_rl_views_on_gpu() const
    {
        using namespace batched_detail;
        ensure_rl_view_buffers();
        const int B     = d_ws.B;
        const int n_drv = d_tmpl.num_rev_drives + d_tmpl.num_pris_drives;
        if(d_tmpl.num_verts > 0)
        {
            k_sync_rl_vertices_view<<<grid2d(B, d_tmpl.num_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, t_vertex_metis_to_input.ptr, v_vertices_f32.ptr);
        }
        if(d_tmpl.fem_vert_num > 0)
        {
            k_sync_rl_fem_views<<<grid2d(B, d_tmpl.fem_vert_num), dim3(32, 8)>>>(
                d_tmpl, d_ws, t_vertex_metis_to_input.ptr, v_fem_pos_f32.ptr, v_fem_vel_f32.ptr);
        }
        if(d_tmpl.abd_body_num > 0)
        {
            k_sync_rl_abd_views<<<grid2d(B, d_tmpl.abd_body_num), dim3(32, 8)>>>(
                d_tmpl, d_ws, v_abd_poses_f32.ptr, v_abd_vels_f32.ptr);
        }
        if(n_drv > 0)
        {
            k_sync_rl_dof_views<<<grid2d(B, n_drv), dim3(32, 8)>>>(
                d_tmpl, d_ws, v_dof_pos_f32.ptr, v_dof_vel_f32.ptr);
        }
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
            if(cfg.use_fp32_pcg)
                ensure_fp32_pcg_buffers();
            clear_pcg_graphs();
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
        if(d_tmpl.num_l1_clusters > 0)
            w_mas_l1_mat.alloc(static_cast<size_t>(d_tmpl.num_l1_clusters) * 136 * 9 * Bs, vram_bytes);
        if(d_tmpl.num_l2_clusters > 0)
            w_mas_l2_mat.alloc(static_cast<size_t>(d_tmpl.num_l2_clusters) * 136 * 9 * Bs, vram_bytes);
        w_mas_l1_r.alloc(std::max<size_t>(1, d_tmpl.num_l0_clusters) * 3 * Bs, vram_bytes);
        w_mas_l1_z.alloc(std::max<size_t>(1, d_tmpl.num_l0_clusters) * 3 * Bs, vram_bytes);
        w_abd_precond_inv.alloc(static_cast<size_t>(d_tmpl.abd_body_num) * 144 * Bs, vram_bytes);

        d_ws.mas_l0_inv      = w_mas_l0_inv.ptr;
        d_ws.mas_l1_inv      = w_mas_l1_inv.ptr;
        d_ws.mas_l2_inv      = w_mas_l2_inv.ptr;
        d_ws.mas_l1_mat      = w_mas_l1_mat.ptr;
        d_ws.mas_l2_mat      = w_mas_l2_mat.ptr;
        d_ws.mas_l1_r        = w_mas_l1_r.ptr;
        d_ws.mas_l1_z        = w_mas_l1_z.ptr;
        d_ws.abd_precond_inv = w_abd_precond_inv.ptr;

        const size_t tet_scratch_bytes = static_cast<size_t>(d_tmpl.num_fem_tets) * 102ULL * Bs * sizeof(double);
        if(d_tmpl.num_fem_tets > 0 && tet_scratch_bytes <= (8ULL << 30))
        {
            w_tet_elem_grad.alloc(static_cast<size_t>(d_tmpl.num_fem_tets) * 12 * Bs, vram_bytes);
            w_tet_elem_hess.alloc(static_cast<size_t>(d_tmpl.num_fem_tets) * 90 * Bs, vram_bytes);
        }
        d_ws.tet_elem_grad = w_tet_elem_grad.ptr;
        d_ws.tet_elem_hess = w_tet_elem_hess.ptr;

        w_energy_part.alloc(32 * Bs, vram_bytes);
        w_energy_inf.alloc(16 * Bs, vram_bytes);
        d_ws.energy_part = w_energy_part.ptr;
        d_ws.energy_inf  = w_energy_inf.ptr;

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
        w_env_magnet_scale.alloc(Bs, vram_bytes);
        d_ws.env_magnet_scale = w_env_magnet_scale.ptr;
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
        w_init_envs.alloc(Bs, vram_bytes);
        w_done_envs.alloc(Bs, vram_bytes);
        w_rb_envs.alloc(Bs, vram_bytes);
        w_pcg_active_flag.alloc(1, vram_bytes);
        w_spd_fallbacks.alloc(1, vram_bytes);

        d_ws.active_envs = w_active_envs.ptr;
        d_ws.ls_envs     = w_ls_envs.ptr;

        const int n_total_d = d_tmpl.num_rev_drives + d_tmpl.num_pris_drives;
        if(n_total_d > 0)
        {
            w_ctrl_qd_target.alloc(static_cast<size_t>(n_total_d) * Bs, vram_bytes);
            w_ctrl_torque_bias.alloc(static_cast<size_t>(n_total_d) * Bs, vram_bytes);
            d_ws.ctrl_qd_target   = w_ctrl_qd_target.ptr;
            d_ws.ctrl_torque_bias = w_ctrl_torque_bias.ptr;
        }

        if(!h_sync_flags)
        {
            CUDA_SAFE_CALL(cudaHostAlloc(reinterpret_cast<void**>(&h_sync_flags),
                                         sizeof(batched_detail::PinnedSyncFlags),
                                         cudaHostAllocMapped));
            CUDA_SAFE_CALL(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_sync_flags),
                                                    h_sync_flags, 0));
        }
        std::memset(h_sync_flags, 0, sizeof(batched_detail::PinnedSyncFlags));
        d_ws.any_overflow = &d_sync_flags->any_ovf;

        if(!compute_stream)
            CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        if(!stream_fence_event)
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&stream_fence_event, cudaEventDisableTiming));

        if(cfg.use_fp32_pcg)
            ensure_fp32_pcg_buffers();
        if(cfg.auto_sync_rl_views)
            ensure_rl_view_buffers();
    }

    static dim3 grid2d(int n_envs, int n_items, int ty = 8)
    {
        const int gx = std::max(1, (n_envs + 31) / 32);
        const int gy = std::max(1, std::min(64, (std::max(1, n_items) + ty - 1) / ty));
        return dim3(gx, gy);
    }

    static dim3 grid2d8(int n_envs, int n_items, int ty = 16)
    {
        const int gx = std::max(1, (n_envs + 7) / 8);
        const int gy = std::max(1, std::min(256, (std::max(1, n_items) + ty - 1) / ty));
        return dim3(gx, gy);
    }

    void eval_total_energy_device(const int* d_envs, int n_envs, bool is_trial)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return;
        k_eval_total_energy_chunks<<<dim3(std::max(1, (n_envs + 7) / 8), 16), dim3(8, 16)>>>(
            d_tmpl, d_ws, d_envs, n_envs, is_trial);
        k_eval_total_energy_finalize<<<(n_envs + 127) / 128, 128>>>(
            d_ws, d_envs, n_envs, is_trial);
    }

    void pullback_contact_rhs_device(const int* d_envs, int n_envs, bool grad_only_to_cgz)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return;
        if(d_tmpl.abd_body_num > 0)
        {
            k_pullback_abd_contact_rhs<<<dim3(std::max(1, (n_envs + 7) / 8), d_tmpl.abd_body_num), dim3(8, 16)>>>(
                d_tmpl, d_ws, d_envs, n_envs, grad_only_to_cgz);
        }
        if(d_tmpl.fem_vert_num > 0)
        {
            k_pullback_fem_contact_rhs<<<grid2d8(n_envs, d_tmpl.fem_vert_num), dim3(8, 16)>>>(
                d_tmpl, d_ws, d_envs, n_envs, grad_only_to_cgz);
        }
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

        k_assemble_kinetic_and_abd_shape<<<grid2d8(n_envs, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(8, 16)>>>(
            d_tmpl, d_ws, d_envs, n_envs, grad_only_to_cgr);

        if(d_tmpl.num_fem_tets > 0)
        {
            if(d_ws.tet_elem_grad && d_ws.tet_elem_hess)
            {
                k_eval_fem_tets_all<<<grid2d8(n_envs, d_tmpl.num_fem_tets), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, grad_only_to_cgr);
                k_gather_fem_tet_grad<<<grid2d8(n_envs, d_tmpl.fem_vert_num), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, grad_only_to_cgr);
                if(!grad_only_to_cgr)
                {
                    k_gather_fem_tet_hess<<<grid2d8(n_envs, d_tmpl.fem_bsr_nnz), dim3(8, 16)>>>(
                        d_tmpl, d_ws, d_envs, n_envs);
                }
            }
            else
            {
                for(size_t c = 0; c + 1 < tet_color_offsets.size(); ++c)
                {
                    const int cb = tet_color_offsets[c], ce = tet_color_offsets[c + 1];
                    if(ce > cb)
                        k_assemble_fem_tets_color<<<grid2d(n_envs, ce - cb), dim3(32, 8)>>>(
                            d_tmpl, d_ws, d_envs, n_envs, cb, ce, grad_only_to_cgr);
                }
            }
        }
        if(include_cloth)
        {
            for(size_t c = 0; c + 1 < tri_color_offsets.size(); ++c)
            {
                const int cb = tri_color_offsets[c], ce = tri_color_offsets[c + 1];
                if(ce > cb)
                    k_assemble_cloth_tris_color<<<grid2d8(n_envs, ce - cb), dim3(8, 16)>>>(
                        d_tmpl, d_ws, d_envs, n_envs, cb, ce, grad_only_to_cgr);
            }
            for(size_t c = 0; c + 1 < hinge_color_offsets.size(); ++c)
            {
                const int cb = hinge_color_offsets[c], ce = hinge_color_offsets[c + 1];
                if(ce > cb)
                    k_assemble_cloth_hinges_color<<<grid2d8(n_envs, ce - cb), dim3(8, 16)>>>(
                        d_tmpl, d_ws, d_envs, n_envs, cb, ce, grad_only_to_cgr);
            }
        }
        for(size_t c = 0; c + 1 < joint_color_offsets.size(); ++c)
        {
            const int cb = joint_color_offsets[c], ce = joint_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d8(n_envs, ce - cb), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 0, cb, ce, grad_only_to_cgr);
        }
        for(size_t c = 0; c + 1 < rev_color_offsets.size(); ++c)
        {
            const int cb = rev_color_offsets[c], ce = rev_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d8(n_envs, ce - cb), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 1, cb, ce, grad_only_to_cgr);
        }
        for(size_t c = 0; c + 1 < pris_j_color_offsets.size(); ++c)
        {
            const int cb = pris_j_color_offsets[c], ce = pris_j_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d8(n_envs, ce - cb), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 2, cb, ce, grad_only_to_cgr);
        }
        for(size_t c = 0; c + 1 < pris_d_color_offsets.size(); ++c)
        {
            const int cb = pris_d_color_offsets[c], ce = pris_d_color_offsets[c + 1];
            if(ce > cb)
                k_assemble_abd_couplings_color<<<grid2d8(n_envs, ce - cb), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs, 3, cb, ce, grad_only_to_cgr);
        }
        if(d_tmpl.num_mag_groups > 0)
        {
            for(size_t c = 0; c + 1 < mag_group_color_offsets.size(); ++c)
            {
                const int cb = mag_group_color_offsets[c], ce = mag_group_color_offsets[c + 1];
                if(ce > cb)
                    k_assemble_abd_magnetics_group<<<dim3(n_envs, ce - cb), 64>>>(
                        d_tmpl, d_ws, d_envs, n_envs, cb, grad_only_to_cgr);
            }
        }
    }

    // Fast zero-D2H-copy overflow check via mapped pinned flag; collects & rolls back ONLY on rare overflow!
    bool check_and_handle_overflow_device(const int* d_envs, int n_envs, uint64_t& rollback_counter)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return false;

        volatile PinnedSyncFlags* vf = h_sync_flags;
        CUDA_SAFE_CALL(cudaStreamSynchronize(0));
        if(vf->any_ovf == 0)
            return false;

        k_collect_overflow_envs<<<1, 1>>>(d_ws, d_envs, n_envs, w_rb_envs.ptr, d_sync_flags);
        CUDA_SAFE_CALL(cudaStreamSynchronize(0));

        const int n_rb  = vf->n_rb;
        const int umask = vf->union_ovf;
        vf->any_ovf     = 0;
        vf->union_ovf   = 0;
        if(n_rb <= 0) return false;

        rollback_counter += static_cast<uint64_t>(n_rb);
        k_rollback_overflow_worlds<<<(n_rb + 31) / 32, dim3(32, 8)>>>(
            d_tmpl, d_ws, w_rb_envs.ptr, n_rb);

        grow_contact_buffers_preserving_friction((umask & 1) != 0,
                                                 (umask & 2) != 0,
                                                 (umask & 4) != 0);
        return true;
    }

    // Initialize worlds starting a new timestep directly from device w_init_envs
    void initialize_step_start_worlds_device(int n_init, uint64_t& rollback_counter)
    {
        using namespace batched_detail;
        if(n_init <= 0) return;

        while(true)
        {
            k_step_init_snapshot_ctrl_tilde<<<(n_init + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, w_init_envs.ptr, n_init);
            k_reconstruct_x_all<<<grid2d(n_init, d_tmpl.num_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, w_init_envs.ptr, n_init, true);

            run_dcd_and_sort(w_init_envs.ptr, n_init);
            if(check_and_handle_overflow_device(w_init_envs.ptr, n_init, rollback_counter))
                continue;

            // Per-world initKappa (g_E in cg_r, unit-kappa g_c in cg_z)
            assemble_colored_non_contact(w_init_envs.ptr, n_init, true, false);
            k_zero_y_all<<<grid2d(n_init, d_tmpl.num_verts * 3), dim3(32, 8)>>>(
                d_tmpl, d_ws, w_init_envs.ptr, n_init);
            k_compute_barrier_lowrank<<<grid2d(n_init, d_ws.dcd_cap), dim3(32, 8)>>>(
                d_tmpl, d_ws, w_init_envs.ptr, n_init, 1.0, true);
            k_scatter_contacts_deterministic<<<(n_init + 7) / 8, 8>>>(
                d_tmpl, d_ws, w_init_envs.ptr, n_init, 1.0, true);
            pullback_contact_rhs_device(w_init_envs.ptr, n_init, true);
            k_init_kappa_reduce<<<(n_init + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, w_init_envs.ptr, n_init);

            // Freeze lagged friction contacts & weights from canonically sorted step-start contacts
            k_build_friction_sets<<<grid2d(n_init, std::max(d_ws.dcd_cap, d_tmpl.num_surf_verts)), dim3(32, 8)>>>(
                d_tmpl, d_ws, w_init_envs.ptr, n_init);
            break;
        }
    }

    uint64_t solve_batched_pcg(const int* d_envs, int n_envs, uint64_t& graph_launches_out)
    {
        using namespace batched_detail;
        if(n_envs <= 0) return 0;

        const bool use_f32   = cfg.use_fp32_pcg;
        const int  check_int = std::max(1, cfg.pcg_check_interval);
        if(pcg_graph_check_int != check_int)
        {
            clear_pcg_graphs();
            pcg_graph_check_int = check_int;
        }
        if(use_f32)
            ensure_fp32_pcg_buffers();

        // 1. Invert 3-level 48x48 MAS blocks + 12x12 ABD Cholesky preconditioner blocks
        if(d_tmpl.num_l0_clusters > 0)
        {
            k_batched_mas_sweep48_invert<0><<<dim3(n_envs, d_tmpl.num_l0_clusters), 96>>>(
                d_tmpl, d_ws, d_envs, n_envs);
            if(d_tmpl.enable_multilevel_mas && d_tmpl.num_l1_clusters > 0)
            {
                const int gx8_c = std::max(1, (n_envs + 7) / 8);
                k_assemble_coarse_mas_mat<1><<<dim3(gx8_c, d_tmpl.num_l1_clusters * 136), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_envs, n_envs);
                k_batched_mas_sweep48_invert<1><<<dim3(n_envs, d_tmpl.num_l1_clusters), 96>>>(
                    d_tmpl, d_ws, d_envs, n_envs);
                if(d_tmpl.num_l2_clusters > 0)
                {
                    k_assemble_coarse_mas_mat<2><<<dim3(gx8_c, d_tmpl.num_l2_clusters * 136), dim3(8, 16)>>>(
                        d_tmpl, d_ws, d_envs, n_envs);
                    k_batched_mas_sweep48_invert<2><<<dim3(n_envs, d_tmpl.num_l2_clusters), 96>>>(
                        d_tmpl, d_ws, d_envs, n_envs);
                }
            }
        }
        if(d_tmpl.abd_body_num > 0)
        {
            if(d_tmpl.abd_is_forest)
            {
                k_batched_abd_tree_factor<<<std::max(1, (n_envs + 7) / 8), dim3(8, 12)>>>(
                    d_tmpl, d_ws, d_envs, n_envs);
            }
            else
            {
                k_batched_abd_precond_invert<<<grid2d(n_envs, d_tmpl.abd_body_num), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_envs, n_envs);
            }
        }

        const int  gx32   = std::max(1, (n_envs + 31) / 32);
        const int  n_pad  = (d_envs == d_ws.active_envs) ? (gx32 * 32) : n_envs;
        const int  gx128  = std::max(1, (n_pad + 127) / 128);
        const dim3 g_dofs = grid2d(n_pad, d_tmpl.total_dofs);
        const dim3 g_spmv = grid2d(n_pad, std::max(12 * d_tmpl.abd_body_num, d_tmpl.fem_vert_num));

        if(use_f32)
        {
            const size_t pack_span = std::max(
                std::max(static_cast<size_t>(d_tmpl.fem_bsr_nnz) * 9,
                         static_cast<size_t>(d_ws.lr_cap) * 12),
                std::max(static_cast<size_t>(d_tmpl.abd_bsr_nnz) * 144,
                         static_cast<size_t>(d_tmpl.abd_body_num) * 144));
            if(pack_span > 0)
            {
                k_pack_pcg_fp32<<<grid2d(n_pad, static_cast<int>(std::min<size_t>(pack_span, 65536))), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_envs, n_pad);
            }
        }

        auto emit_preconditioner = [&](cudaStream_t st, bool is_init) {
            if(d_tmpl.abd_body_num > 0)
            {
                if(d_tmpl.abd_bsr_nnz > d_tmpl.abd_body_num)
                {
                    if(d_tmpl.abd_is_forest)
                    {
                        const int gx8 = std::max(1, (n_pad + 7) / 8);
                        if(use_f32)
                            k_pcg_apply_abd_tree_smem_f32<<<gx8, dim3(8, 12), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad, is_init);
                        else
                            k_pcg_apply_abd_tree_smem<<<gx8, dim3(8, 12), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad, is_init);
                    }
                    else if(d_tmpl.abd_body_num <= batched_detail::MAX_SMEM_ABD_BODIES)
                    {
                        const int gx8 = std::max(1, (n_pad + 7) / 8);
                        if(use_f32)
                            k_pcg_apply_abd_sbsgs_smem_f32<<<gx8, dim3(8, 12), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad, is_init);
                        else
                            k_pcg_apply_abd_sbsgs_smem<<<gx8, dim3(8, 12), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad, is_init);
                    }
                    else
                    {
                        if(use_f32)
                            k_pcg_apply_abd_sbsgs_f32<<<gx32, dim3(32, 12), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad, is_init);
                        else
                            k_pcg_apply_abd_sbsgs<<<gx32, dim3(32, 12), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad, is_init);
                    }
                }
                else
                {
                    if(use_f32)
                        k_pcg_apply_abd_diag_f32<<<grid2d(n_pad, d_tmpl.abd_body_num), dim3(32, 8), 0, st>>>(
                            d_tmpl, d_ws, d_envs, n_pad, is_init);
                    else
                        k_pcg_apply_abd_diag<<<grid2d(n_pad, d_tmpl.abd_body_num), dim3(32, 8), 0, st>>>(
                            d_tmpl, d_ws, d_envs, n_pad, is_init);
                }
            }
            if(d_tmpl.num_l0_clusters > 0)
            {
                if(use_f32)
                    k_pcg_precond_l0_and_restrict_f32<<<dim3(gx32, d_tmpl.num_l0_clusters), dim3(32, 16), 0, st>>>(
                        d_tmpl, d_ws, d_envs, n_pad, is_init);
                else
                    k_pcg_precond_l0_and_restrict<<<dim3(gx32, d_tmpl.num_l0_clusters), dim3(32, 16), 0, st>>>(
                        d_tmpl, d_ws, d_envs, n_pad, is_init);

                if(d_tmpl.enable_multilevel_mas && d_tmpl.num_l1_clusters > 0)
                {
                    k_pcg_coarse_l1_solve<<<dim3(gx32, d_tmpl.num_l1_clusters), dim3(32, 16), 0, st>>>(
                        d_tmpl, d_ws, d_envs, n_pad, is_init);
                    if(d_tmpl.num_l2_clusters > 0)
                    {
                        k_pcg_coarse_l2_solve<<<dim3(gx32, d_tmpl.num_l2_clusters), dim3(32, 16), 0, st>>>(
                            d_tmpl, d_ws, d_envs, n_pad, is_init);
                    }
                    if(use_f32)
                        k_pcg_prolong_coarse_mas_f32<<<grid2d(n_pad, d_tmpl.fem_vert_num), dim3(32, 8), 0, st>>>(
                            d_tmpl, d_ws, d_envs, n_pad, is_init);
                    else
                        k_pcg_prolong_coarse_mas<<<grid2d(n_pad, d_tmpl.fem_vert_num), dim3(32, 8), 0, st>>>(
                            d_tmpl, d_ws, d_envs, n_pad, is_init);
                }
            }
        };

        auto emit_one_pcg_iter = [&](cudaStream_t st, bool do_check) {
            const int gx8_lr = std::max(1, (n_pad + 7) / 8);
            if(use_f32)
            {
                k_pcg_bsr_spmv_and_lift_f32<<<g_spmv, dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);
                k_pcg_lowrank_dots_f32<<<grid2d(n_pad, d_ws.lr_cap), dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);
                if(d_tmpl.abd_body_num > 0)
                    k_pcg_lowrank_abd_pullback_f32<<<dim3(gx8_lr, d_tmpl.abd_body_num), dim3(8, 32), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);
                if(d_tmpl.fem_vert_num > 0)
                    k_pcg_lowrank_gather_pullback_f32<<<grid2d(n_pad, d_tmpl.fem_vert_num), dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);

                k_pcg_dot_chunks_f32<<<dim3(gx32, 16), dim3(32, 8), 0, st>>>(
                    d_tmpl, d_ws, d_ws.cg_p_f32, d_ws.cg_Ap_f32, d_envs, n_pad, false, false);
                k_pcg_pAp_finalize<<<gx128, 128, 0, st>>>(d_ws, d_envs, n_pad);
                k_pcg_update_xr_f32<<<g_dofs, dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);

                if(do_check)
                    CUDA_SAFE_CALL(cudaMemsetAsync(w_pcg_active_flag.ptr, 0, sizeof(int), st));

                emit_preconditioner(st, false);
                k_pcg_dot_chunks_f32<<<dim3(gx32, 16), dim3(32, 8), 0, st>>>(
                    d_tmpl, d_ws, d_ws.cg_r_f32, d_ws.cg_z_f32, d_envs, n_pad, false, true);
                k_pcg_rz_finalize_f32<<<gx128, 128, 0, st>>>(
                    d_tmpl, d_ws, d_envs, n_pad, false, do_check ? w_pcg_active_flag.ptr : nullptr, w_spd_fallbacks.ptr);
                k_pcg_update_p_f32<<<g_dofs, dim3(32, 8), 0, st>>>(
                    d_tmpl, d_ws, d_envs, n_pad, false);
            }
            else
            {
                k_pcg_bsr_spmv_and_lift<<<g_spmv, dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);
                k_pcg_lowrank_dots<<<grid2d(n_pad, d_ws.lr_cap), dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);
                if(d_tmpl.abd_body_num > 0)
                    k_pcg_lowrank_abd_pullback<<<dim3(gx8_lr, d_tmpl.abd_body_num), dim3(8, 32), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);
                if(d_tmpl.fem_vert_num > 0)
                    k_pcg_lowrank_gather_pullback<<<grid2d(n_pad, d_tmpl.fem_vert_num), dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);

                k_pcg_dot_chunks<<<dim3(gx32, 16), dim3(32, 8), 0, st>>>(
                    d_tmpl, d_ws, d_ws.cg_p, d_ws.cg_Ap, d_envs, n_pad, false);
                k_pcg_pAp_finalize<<<gx128, 128, 0, st>>>(d_ws, d_envs, n_pad);
                k_pcg_update_xr<<<g_dofs, dim3(32, 8), 0, st>>>(d_tmpl, d_ws, d_envs, n_pad);

                if(do_check)
                    CUDA_SAFE_CALL(cudaMemsetAsync(w_pcg_active_flag.ptr, 0, sizeof(int), st));

                emit_preconditioner(st, false);
                k_pcg_dot_chunks<<<dim3(gx32, 16), dim3(32, 8), 0, st>>>(
                    d_tmpl, d_ws, d_ws.cg_r, d_ws.cg_z, d_envs, n_pad, false);
                k_pcg_rz_finalize<<<gx128, 128, 0, st>>>(
                    d_tmpl, d_ws, d_envs, n_pad, false, do_check ? w_pcg_active_flag.ptr : nullptr);
                k_pcg_update_p<<<g_dofs, dim3(32, 8), 0, st>>>(
                    d_tmpl, d_ws, d_envs, n_pad, false);
            }
        };

        // 2. Initial preconditioner & r0.z0 check
        CUDA_SAFE_CALL(cudaMemsetAsync(w_pcg_active_flag.ptr, 0, sizeof(int), 0));
        emit_preconditioner(0, true);
        if(use_f32)
        {
            k_pcg_dot_chunks_f32<<<dim3(gx32, 16), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.cg_r_f32, d_ws.cg_z_f32, d_envs, n_pad, true, true);
            k_pcg_rz_finalize_f32<<<gx128, 128>>>(
                d_tmpl, d_ws, d_envs, n_pad, true, w_pcg_active_flag.ptr, w_spd_fallbacks.ptr);
            k_pcg_update_p_f32<<<g_dofs, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_envs, n_pad, true);
        }
        else
        {
            k_pcg_dot_chunks<<<dim3(gx32, 16), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.cg_r, d_ws.cg_z, d_envs, n_pad, true);
            k_pcg_rz_finalize<<<gx128, 128>>>(
                d_tmpl, d_ws, d_envs, n_pad, true, w_pcg_active_flag.ptr);
            k_pcg_update_p<<<g_dofs, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_envs, n_pad, true);
        }

        volatile PinnedSyncFlags* vf = h_sync_flags;
        CUDA_SAFE_CALL(cudaMemcpyAsync(&h_sync_flags->pcg_active, w_pcg_active_flag.ptr,
                                       sizeof(int), cudaMemcpyDeviceToHost, 0));
        CUDA_SAFE_CALL(cudaStreamSynchronize(0));
        if(!vf->pcg_active)
        {
            if(use_f32)
                k_unpack_pcg_fp32<<<g_dofs, dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_pad);
            return 0;
        }

        // 3. Matrix-free Hybrid Segmented PCG iterations (CUDA Graph captured K-iter block!)
        uint64_t   pcg_iters = 0;
        const bool can_graph = cfg.use_cuda_graph && (d_envs == d_ws.active_envs) && compute_stream != nullptr;
        const int  gkey      = (use_f32 ? 100000 : 0) + gx32;

        while(static_cast<int>(pcg_iters) < d_tmpl.pcg_max_iters)
        {
            const int rem = d_tmpl.pcg_max_iters - static_cast<int>(pcg_iters);
            if(can_graph && rem >= check_int)
            {
                auto git = pcg_graphs.find(gkey);
                if(git == pcg_graphs.end())
                {
                    CUDA_SAFE_CALL(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeRelaxed));
                    for(int sub = 0; sub < check_int; ++sub)
                        emit_one_pcg_iter(compute_stream, sub + 1 == check_int);
                    cudaGraph_t graph = nullptr;
                    CUDA_SAFE_CALL(cudaStreamEndCapture(compute_stream, &graph));
                    cudaGraphExec_t exec = nullptr;
                    CUDA_SAFE_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    CUDA_SAFE_CALL(cudaGraphDestroy(graph));
                    git = pcg_graphs.emplace(gkey, exec).first;
                }

                CUDA_SAFE_CALL(cudaEventRecord(stream_fence_event, 0));
                CUDA_SAFE_CALL(cudaStreamWaitEvent(compute_stream, stream_fence_event, 0));
                CUDA_SAFE_CALL(cudaGraphLaunch(git->second, compute_stream));
                CUDA_SAFE_CALL(cudaMemcpyAsync(&h_sync_flags->pcg_active, w_pcg_active_flag.ptr,
                                               sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_SAFE_CALL(cudaStreamSynchronize(compute_stream));
                ++graph_launches_out;
                pcg_iters += static_cast<uint64_t>(check_int);
                if(!vf->pcg_active)
                    break;
            }
            else
            {
                const int blk = std::min(check_int, rem);
                for(int sub = 0; sub < blk; ++sub)
                    emit_one_pcg_iter(0, sub + 1 == blk);
                CUDA_SAFE_CALL(cudaMemcpyAsync(&h_sync_flags->pcg_active, w_pcg_active_flag.ptr,
                                               sizeof(int), cudaMemcpyDeviceToHost, 0));
                CUDA_SAFE_CALL(cudaStreamSynchronize(0));
                pcg_iters += static_cast<uint64_t>(blk);
                if(!vf->pcg_active)
                    break;
            }
        }

        if(use_f32)
            k_unpack_pcg_fp32<<<g_dofs, dim3(32, 8)>>>(d_tmpl, d_ws, d_envs, n_pad);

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

        // Device-resident window counter initialization (0 D2H/H2D vector copies!)
        volatile PinnedSyncFlags* vf = h_sync_flags;
        vf->any_ovf   = 0;
        vf->union_ovf = 0;
        CUDA_SAFE_CALL(cudaMemsetAsync(w_spd_fallbacks.ptr, 0, sizeof(unsigned long long), 0));
        k_init_window_state<<<(B + 127) / 128, 128>>>(d_ws, window_steps);

        uint64_t total_newton_rounds     = 0;
        uint64_t total_active_env_newton = 0;
        uint64_t total_pcg_iters         = 0;
        uint64_t total_pcg_graphs        = 0;
        uint64_t overflow_rollbacks      = 0;

        static const bool time_phases = (std::getenv("STIFFGIPC_TIME_PHASES") != nullptr
                                         && std::string(std::getenv("STIFFGIPC_TIME_PHASES")) == "1");
        double   ms_init = 0.0, ms_dcd = 0.0, ms_asm = 0.0, ms_pcg = 0.0, ms_ccd = 0.0, ms_ls = 0.0;
        uint64_t total_ls_iters = 0;
        auto     tp_mark        = [&]() {
            if(time_phases) CUDA_SAFE_CALL(cudaDeviceSynchronize());
            return std::chrono::high_resolution_clock::now();
        };

        int lockstep_target_k = 0;

        while(true)
        {
            k_compact_round_lists<<<1, 1>>>(
                d_ws, window_steps, is_lockstep, lockstep_target_k, w_init_envs.ptr, d_sync_flags);
            CUDA_SAFE_CALL(cudaStreamSynchronize(0));

            lockstep_target_k = vf->lockstep_k;
            int n_act         = vf->n_act;
            int n_init        = vf->n_init;
            if(n_act <= 0 || (is_lockstep && lockstep_target_k >= window_steps))
                break;

            // Pre-quarantine any worlds with externally injected NaN/Inf states
            k_quarantine_nonfinite_worlds<<<(n_act + 31) / 32, dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);
            k_filter_quarantined_round_lists<<<1, 1>>>(d_ws, w_init_envs.ptr, d_sync_flags);
            CUDA_SAFE_CALL(cudaStreamSynchronize(0));

            n_act  = vf->n_act;
            n_init = vf->n_init;
            if(n_act <= 0) continue;

            auto tp0 = tp_mark();
            // 1. Step-start initialization for newly refilled worlds (or step k in lockstep)
            if(n_init > 0)
                initialize_step_start_worlds_device(n_init, overflow_rollbacks);
            auto tp1 = tp_mark();
            ms_init += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

            // 2. Reconstruct x_all & run isolated per-world DCD + canonical contact sort
            k_reconstruct_x_all<<<grid2d(n_act, d_tmpl.num_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act, false);
            run_dcd_and_sort(d_ws.active_envs, n_act);
            auto tp2 = tp_mark();
            ms_dcd += std::chrono::duration<double, std::milli>(tp2 - tp1).count();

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

            // Single unified overflow check catches both DCD and low-rank capacity overflows!
            if(check_and_handle_overflow_device(d_ws.active_envs, n_act, overflow_rollbacks))
                continue;

            if(d_tmpl.friction_rate > 0.0 || d_tmpl.vert_mu != nullptr)
            {
                k_compute_friction_lowrank<<<grid2d(n_act, d_ws.dcd_cap), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.active_envs, n_act);
            }
            if(d_tmpl.abd_body_num > 0)
            {
                k_precompute_abd_lowrank_w<<<grid2d(n_act, d_ws.lr_cap), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.active_envs, n_act);
            }
            k_build_lowrank_block_csr<<<(n_act + 7) / 8, dim3(8, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);
            k_scatter_contacts_deterministic<<<(n_act + 7) / 8, 8>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act, -1.0, false);
            if(d_tmpl.abd_body_num > 0)
            {
                k_accumulate_abd_contact_diag_coop<<<dim3(std::max(1, (n_act + 7) / 8), d_tmpl.abd_body_num * 12), dim3(8, 16)>>>(
                    d_tmpl, d_ws, d_ws.active_envs, n_act);
            }
            if(d_tmpl.fem_vert_num > 0)
            {
                k_accumulate_lowrank_contact_diag<<<grid2d(n_act, d_tmpl.fem_vert_num), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.active_envs, n_act);
            }
            pullback_contact_rhs_device(d_ws.active_envs, n_act, false);
            auto tp3 = tp_mark();
            ms_asm += std::chrono::duration<double, std::milli>(tp3 - tp2).count();

            // 4. Solve matrix-free hybrid segmented PCG across active worlds
            ++total_newton_rounds;
            total_active_env_newton += static_cast<uint64_t>(n_act);
            total_pcg_iters += solve_batched_pcg(d_ws.active_envs, n_act, total_pcg_graphs);
            auto tp4 = tp_mark();
            ms_pcg += std::chrono::duration<double, std::milli>(tp4 - tp3).count();

            // 5. Scan PCG direction for NaN/Inf & check Newton max_move convergence
            k_scan_dir_and_max_move_chunks<<<dim3((n_act + 7) / 8, 16), dim3(8, 16)>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);
            k_scan_dir_and_max_move_finalize<<<(n_act + 127) / 128, 128>>>(
                d_tmpl, d_ws, d_ws.active_envs, n_act);
            k_compact_post_pcg_lists<<<1, 1>>>(d_ws, n_act, w_done_envs.ptr, d_sync_flags);
            CUDA_SAFE_CALL(cudaStreamSynchronize(0));

            int       n_done = vf->n_done;
            const int n_ls0  = vf->n_ls;

            // 6. CCD + Backtracking Line Search for non-converged worlds
            if(n_ls0 > 0)
            {
                auto tp5 = tp_mark();
                eval_total_energy_device(d_ws.ls_envs, n_ls0, false);
                k_snapshot_ls_temp<<<grid2d(n_ls0, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                    d_tmpl, d_ws, d_ws.ls_envs, n_ls0);

                // Swept broad-phase + exact FP64 ACCD & ground upper bound alpha[e]
                run_swept_ccd(d_ws.ls_envs, n_ls0);
                if(check_and_handle_overflow_device(d_ws.ls_envs, n_ls0, overflow_rollbacks))
                {
                    if(n_done > 0)
                    {
                        k_commit_finished_steps<<<grid2d(n_done, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                            d_tmpl, d_ws, w_done_envs.ptr, n_done, window_steps);
                    }
                    continue;
                }
                auto tp6 = tp_mark();
                ms_ccd += std::chrono::duration<double, std::milli>(tp6 - tp5).count();

                k_filter_ls_list<<<1, 1>>>(d_ws, 0, d_sync_flags);
                CUDA_SAFE_CALL(cudaStreamSynchronize(0));
                int  n_rem         = vf->n_ls;
                bool ls_overflowed = false;

                for(int ls_it = 0; ls_it < d_tmpl.line_search_max_iter && n_rem > 0; ++ls_it)
                {
                    ++total_ls_iters;
                    k_apply_trial_step<<<grid2d8(n_rem, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(8, 16)>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem);
                    k_reconstruct_x_all<<<grid2d(n_rem, d_tmpl.num_verts), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem, false);
                    run_dcd_and_sort(d_ws.ls_envs, n_rem);

                    if(check_and_handle_overflow_device(d_ws.ls_envs, n_rem, overflow_rollbacks))
                    {
                        k_filter_ls_list<<<1, 1>>>(d_ws, 2, d_sync_flags);
                        CUDA_SAFE_CALL(cudaStreamSynchronize(0));
                        n_rem = vf->n_ls;
                        if(n_rem <= 0) { ls_overflowed = true; break; }
                        --ls_it;
                        continue;
                    }

                    eval_total_energy_device(d_ws.ls_envs, n_rem, true);
                    k_ls_check_and_halve<<<(n_rem + 127) / 128, 128>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem);

                    k_filter_ls_list<<<1, 1>>>(d_ws, 1, d_sync_flags);
                    CUDA_SAFE_CALL(cudaStreamSynchronize(0));
                    n_rem = vf->n_ls;
                }

                if(!ls_overflowed && n_rem > 0)
                {
                    k_revert_to_ls_temp<<<grid2d8(n_rem, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(8, 16)>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem);
                    k_reconstruct_x_all<<<grid2d(n_rem, d_tmpl.num_verts), dim3(32, 8)>>>(
                        d_tmpl, d_ws, d_ws.ls_envs, n_rem, false);
                }

                k_collect_done_after_ls<<<1, 1>>>(d_ws, n_act, w_done_envs.ptr, d_sync_flags);
                CUDA_SAFE_CALL(cudaStreamSynchronize(0));
                n_done = vf->n_done;
                auto tp7 = tp_mark();
                ms_ls += std::chrono::duration<double, std::milli>(tp7 - tp6).count();
            }

            // 7. Commit all worlds that completed their current timestep in this round
            if(n_done > 0)
            {
                k_commit_finished_steps<<<grid2d(n_done, std::max(d_tmpl.fem_vert_num, d_tmpl.abd_body_num)), dim3(32, 8)>>>(
                    d_tmpl, d_ws, w_done_envs.ptr, n_done, window_steps);
            }
        }

        if(time_phases)
        {
            double mm0 = 0.0, al0 = 0.0;
            int    dc0 = 0, cc0 = 0;
            CUDA_SAFE_CALL(cudaMemcpy(&mm0, d_ws.max_move, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(&al0, d_ws.alpha, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(&dc0, d_ws.dcd_count, sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(&cc0, d_ws.ccd_count, sizeof(int), cudaMemcpyDeviceToHost));
            std::printf("[time-phases] nr=%llu pcg=%llu ls_it=%llu | init=%.1f dcd=%.1f asm=%.1f pcg=%.1f ccd=%.1f ls=%.1f ms | bvh=(%d,%d) sv=%d cnt=(%d,%d) mm=%.5f tol=%.5f a=%.2e\n",
                        static_cast<unsigned long long>(total_newton_rounds),
                        static_cast<unsigned long long>(total_pcg_iters),
                        static_cast<unsigned long long>(total_ls_iters),
                        ms_init, ms_dcd, ms_asm, ms_pcg, ms_ccd, ms_ls,
                        d_tmpl.f_bvh_leaf_num, d_tmpl.e_bvh_leaf_num, d_tmpl.num_surf_verts,
                        dc0, cc0, mm0, d_tmpl.newton_disp_tol, al0);
            std::fflush(stdout);
        }

        // Ensure x_all reflects final committed positions for all healthy worlds
        k_compact_round_lists<<<1, 1>>>(
            d_ws, window_steps + 1, false, 0, w_init_envs.ptr, d_sync_flags);
        CUDA_SAFE_CALL(cudaStreamSynchronize(0));
        const int nh = vf->n_act;
        if(nh > 0)
        {
            k_reconstruct_x_all<<<grid2d(nh, d_tmpl.num_verts), dim3(32, 8)>>>(
                d_tmpl, d_ws, d_ws.active_envs, nh, true);
        }

        if(cfg.auto_sync_rl_views)
            sync_rl_views_on_gpu();

        unsigned long long h_spd_fb = 0;
        CUDA_SAFE_CALL(cudaMemcpyAsync(&h_spd_fb, w_spd_fallbacks.ptr,
                                       sizeof(unsigned long long), cudaMemcpyDeviceToHost, 0));
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        const auto   t_end   = std::chrono::high_resolution_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        std::vector<int> h_quar(B, 0);
        std::vector<int> h_step_k(B, 0);
        std::vector<int> h_tot_newton(B, 0);
        CUDA_SAFE_CALL(cudaMemcpy(h_quar.data(), d_ws.quarantined, B * sizeof(int), cudaMemcpyDeviceToHost));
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
        stats.pcg_graph_launches      = total_pcg_graphs;
        stats.pcg_spd_fallbacks       = static_cast<uint64_t>(h_spd_fb);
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
    if(m_impl->cfg.auto_sync_rl_views)
        m_impl->sync_rl_views_on_gpu();
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
}

int BatchedSimEngine::num_envs() const { return m_impl->d_ws.B; }
int BatchedSimEngine::env_stride() const { return m_impl->d_ws.B_stride; }
int BatchedSimEngine::cuda_device() const { return m_impl->cfg.cuda_device; }
int BatchedSimEngine::num_vertices() const { return m_impl->d_tmpl.num_verts; }
int BatchedSimEngine::num_fem_vertices() const { return m_impl->d_tmpl.fem_vert_num; }
int BatchedSimEngine::num_abd_bodies() const { return m_impl->d_tmpl.abd_body_num; }
int BatchedSimEngine::num_revolute_drives() const { return m_impl->d_tmpl.num_rev_drives; }
int BatchedSimEngine::num_prismatic_drives() const { return m_impl->d_tmpl.num_pris_drives; }
int BatchedSimEngine::num_total_drives() const
{
    return m_impl->d_tmpl.num_rev_drives + m_impl->d_tmpl.num_pris_drives;
}
int BatchedSimEngine::num_magnetic_dipoles() const { return m_impl->d_tmpl.num_mag_dipoles; }
int BatchedSimEngine::num_magnetic_pairs() const { return m_impl->d_tmpl.num_mag_pairs; }

void BatchedSimEngine::set_use_cuda_graph(bool enabled)
{
    m_impl->cfg.use_cuda_graph = enabled;
}
bool BatchedSimEngine::use_cuda_graph() const { return m_impl->cfg.use_cuda_graph; }

void BatchedSimEngine::set_use_fp32_pcg(bool enabled)
{
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    m_impl->cfg.use_fp32_pcg = enabled;
    if(enabled)
        m_impl->ensure_fp32_pcg_buffers();
}
bool BatchedSimEngine::use_fp32_pcg() const { return m_impl->cfg.use_fp32_pcg; }

void BatchedSimEngine::set_auto_sync_rl_views(bool enabled)
{
    m_impl->cfg.auto_sync_rl_views = enabled;
    if(enabled)
        m_impl->ensure_rl_view_buffers();
}
bool BatchedSimEngine::auto_sync_rl_views() const { return m_impl->cfg.auto_sync_rl_views; }

void BatchedSimEngine::set_joint_pd_params(const double* kp_D,
                                           const double* kd_D,
                                           const double* armature_D)
{
    const int nd = num_total_drives();
    if(nd <= 0) return;
    if(!kp_D || !kd_D || !armature_D)
        throw std::invalid_argument("set_joint_pd_params: kp, kd, armature pointers must be non-null");

    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    std::vector<double> kp(kp_D, kp_D + nd);
    std::vector<double> kd(kd_D, kd_D + nd);
    std::vector<double> arm(armature_D, armature_D + nd);
    m_impl->t_drive_kp.upload(kp, m_impl->vram_bytes);
    m_impl->t_drive_kd.upload(kd, m_impl->vram_bytes);
    m_impl->t_drive_armature.upload(arm, m_impl->vram_bytes);
    m_impl->d_tmpl.drive_kp        = m_impl->t_drive_kp.ptr;
    m_impl->d_tmpl.drive_kd        = m_impl->t_drive_kd.ptr;
    m_impl->d_tmpl.drive_armature  = m_impl->t_drive_armature.ptr;
    m_impl->d_tmpl.use_physical_pd = 1;
    m_impl->clear_pcg_graphs();
}

void BatchedSimEngine::clear_joint_pd_params()
{
    m_impl->d_tmpl.use_physical_pd = 0;
    m_impl->clear_pcg_graphs();
}

void BatchedSimEngine::set_abd_reference_frames(const double* ref_pos_Nx3,
                                                const double* ref_rot_Nx9)
{
    const int nb = num_abd_bodies();
    if(nb <= 0 || !ref_pos_Nx3 || !ref_rot_Nx9) return;

    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    std::vector<double3> ref_xbar(nb);
    std::vector<double>  ref_R0(ref_rot_Nx9, ref_rot_Nx9 + nb * 9);
    std::vector<double3> t_ref0(nb);

    for(int b = 0; b < nb; ++b)
    {
        const Eigen::Vector3d p0 = m_impl->host_tmpl.abd_init_q[b].head<3>();
        const Matrix3x3       A0 = extract_A(m_impl->host_tmpl.abd_init_q[b]);
        const Eigen::Vector3d tr(ref_pos_Nx3[b * 3 + 0], ref_pos_Nx3[b * 3 + 1], ref_pos_Nx3[b * 3 + 2]);
        const Eigen::Vector3d xb = A0.inverse() * (tr - p0);
        t_ref0[b]                = make_double3(tr.x(), tr.y(), tr.z());
        ref_xbar[b]              = make_double3(xb.x(), xb.y(), xb.z());
    }
    m_impl->t_abd_ref_xbar.upload(ref_xbar, m_impl->vram_bytes);
    m_impl->t_abd_ref_R0.upload(ref_R0, m_impl->vram_bytes);
    m_impl->t_abd_t_ref0.upload(t_ref0, m_impl->vram_bytes);
    m_impl->d_tmpl.abd_ref_xbar = m_impl->t_abd_ref_xbar.ptr;
    m_impl->d_tmpl.abd_ref_R0   = m_impl->t_abd_ref_R0.ptr;
    m_impl->d_tmpl.abd_t_ref0   = m_impl->t_abd_t_ref0.ptr;
}

void BatchedSimEngine::set_drive_targets_cuda(uintptr_t d_targets_BxD, bool is_fp32)
{
    const int nd = num_total_drives();
    if(nd <= 0 || !d_targets_BxD) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int B  = m_impl->d_ws.B;
    const int Bs = m_impl->d_ws.B_stride;
    if(is_fp32)
    {
        batched_detail::k_import_ctrl_current_gpu<float><<<Impl::grid2d(B, nd), dim3(32, 8)>>>(
            B, Bs, nd, reinterpret_cast<const float*>(d_targets_BxD),
            m_impl->d_ws.ctrl_current, m_impl->d_ws.ctrl_qd_target, m_impl->d_ws.ctrl_torque_bias);
    }
    else
    {
        batched_detail::k_import_ctrl_current_gpu<double><<<Impl::grid2d(B, nd), dim3(32, 8)>>>(
            B, Bs, nd, reinterpret_cast<const double*>(d_targets_BxD),
            m_impl->d_ws.ctrl_current, m_impl->d_ws.ctrl_qd_target, m_impl->d_ws.ctrl_torque_bias);
    }
    m_impl->d_ws.ctrl_window       = nullptr;
    m_impl->d_ws.ctrl_window_steps = 0;
}

void BatchedSimEngine::set_pd_targets_cuda(uintptr_t d_targets_BxD,
                                           uintptr_t d_qd_targets_BxD,
                                           uintptr_t d_torque_bias_BxD,
                                           bool      is_fp32)
{
    const int nd = num_total_drives();
    if(nd <= 0) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int B  = m_impl->d_ws.B;
    const int Bs = m_impl->d_ws.B_stride;
    if(is_fp32)
    {
        batched_detail::k_import_pd_targets_gpu<float><<<Impl::grid2d(B, nd), dim3(32, 8)>>>(
            B, Bs, nd,
            reinterpret_cast<const float*>(d_targets_BxD),
            reinterpret_cast<const float*>(d_qd_targets_BxD),
            reinterpret_cast<const float*>(d_torque_bias_BxD),
            m_impl->d_ws.ctrl_current, m_impl->d_ws.ctrl_qd_target, m_impl->d_ws.ctrl_torque_bias);
    }
    else
    {
        batched_detail::k_import_pd_targets_gpu<double><<<Impl::grid2d(B, nd), dim3(32, 8)>>>(
            B, Bs, nd,
            reinterpret_cast<const double*>(d_targets_BxD),
            reinterpret_cast<const double*>(d_qd_targets_BxD),
            reinterpret_cast<const double*>(d_torque_bias_BxD),
            m_impl->d_ws.ctrl_current, m_impl->d_ws.ctrl_qd_target, m_impl->d_ws.ctrl_torque_bias);
    }
    m_impl->d_ws.ctrl_window       = nullptr;
    m_impl->d_ws.ctrl_window_steps = 0;
}

void BatchedSimEngine::set_window_controls_cuda(uintptr_t d_targets_KxBxD,
                                                int       window_steps,
                                                bool      is_fp32)
{
    const int nd = num_total_drives();
    if(nd <= 0 || window_steps <= 0 || !d_targets_KxBxD)
    {
        m_impl->d_ws.ctrl_window       = nullptr;
        m_impl->d_ws.ctrl_window_steps = 0;
        return;
    }
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const int    B      = m_impl->d_ws.B;
    const int    Bs     = m_impl->d_ws.B_stride;
    const size_t needed = static_cast<size_t>(window_steps) * nd * Bs;
    if(m_impl->w_ctrl_window.count < needed)
        m_impl->w_ctrl_window.alloc(needed, m_impl->vram_bytes);

    if(is_fp32)
    {
        batched_detail::k_import_window_ctrl_gpu<float><<<Impl::grid2d(B, window_steps * nd), dim3(32, 8)>>>(
            window_steps, B, Bs, nd,
            reinterpret_cast<const float*>(d_targets_KxBxD), m_impl->w_ctrl_window.ptr);
    }
    else
    {
        batched_detail::k_import_window_ctrl_gpu<double><<<Impl::grid2d(B, window_steps * nd), dim3(32, 8)>>>(
            window_steps, B, Bs, nd,
            reinterpret_cast<const double*>(d_targets_KxBxD), m_impl->w_ctrl_window.ptr);
    }
    m_impl->d_ws.ctrl_window       = m_impl->w_ctrl_window.ptr;
    m_impl->d_ws.ctrl_window_steps = window_steps;
}

void BatchedSimEngine::sync_rl_views_gpu()
{
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    m_impl->sync_rl_views_on_gpu();
}

uintptr_t BatchedSimEngine::vertices_view_ptr() const
{
    m_impl->ensure_rl_view_buffers();
    return reinterpret_cast<uintptr_t>(m_impl->v_vertices_f32.ptr);
}
uintptr_t BatchedSimEngine::fem_positions_view_ptr() const
{
    m_impl->ensure_rl_view_buffers();
    return reinterpret_cast<uintptr_t>(m_impl->v_fem_pos_f32.ptr);
}
uintptr_t BatchedSimEngine::fem_velocities_view_ptr() const
{
    m_impl->ensure_rl_view_buffers();
    return reinterpret_cast<uintptr_t>(m_impl->v_fem_vel_f32.ptr);
}
uintptr_t BatchedSimEngine::abd_poses_view_ptr() const
{
    m_impl->ensure_rl_view_buffers();
    return reinterpret_cast<uintptr_t>(m_impl->v_abd_poses_f32.ptr);
}
uintptr_t BatchedSimEngine::abd_velocities_view_ptr() const
{
    m_impl->ensure_rl_view_buffers();
    return reinterpret_cast<uintptr_t>(m_impl->v_abd_vels_f32.ptr);
}
uintptr_t BatchedSimEngine::dof_pos_view_ptr() const
{
    m_impl->ensure_rl_view_buffers();
    return reinterpret_cast<uintptr_t>(m_impl->v_dof_pos_f32.ptr);
}
uintptr_t BatchedSimEngine::dof_vel_view_ptr() const
{
    m_impl->ensure_rl_view_buffers();
    return reinterpret_cast<uintptr_t>(m_impl->v_dof_vel_f32.ptr);
}
uintptr_t BatchedSimEngine::env_status_device_ptr() const
{
    return reinterpret_cast<uintptr_t>(m_impl->d_ws.status);
}
uintptr_t BatchedSimEngine::env_quarantined_device_ptr() const
{
    return reinterpret_cast<uintptr_t>(m_impl->d_ws.quarantined);
}

void BatchedSimEngine::reset_envs_cuda(uintptr_t d_env_ids, int n_ids, bool ids_are_int64)
{
    if(n_ids <= 0) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    batched_detail::k_reset_selected_worlds<<<(n_ids + 31) / 32, dim3(32, 8)>>>(
        m_impl->d_tmpl, m_impl->d_ws, reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64);
    if(m_impl->cfg.auto_sync_rl_views)
        m_impl->sync_rl_views_on_gpu();
}

void BatchedSimEngine::set_articulation_state_cuda(uintptr_t d_env_ids,
                                                   int       n_ids,
                                                   bool      ids_are_int64,
                                                   int       root_body_id,
                                                   uintptr_t d_root_poses_7,
                                                   uintptr_t d_root_vels_6,
                                                   uintptr_t d_dof_pos,
                                                   uintptr_t d_dof_vel,
                                                   bool      is_fp32,
                                                   bool      indexed_by_env_id,
                                                   double    min_ground_clearance)
{
    if(n_ids <= 0 || num_abd_bodies() <= 0) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    auto* plan = m_impl->get_or_build_fk_plan(root_body_id);
    if(!plan) return;

    const int n_b = static_cast<int>(plan->h_bodies.size());
    const int n_s = static_cast<int>(plan->h_steps.size());

    if(is_fp32)
    {
        batched_detail::k_set_articulation_state_fk<float><<<(n_ids + 127) / 128, 128>>>(
            m_impl->d_tmpl, m_impl->d_ws,
            reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64, indexed_by_env_id,
            plan->root_body, plan->d_bodies.ptr, n_b, plan->d_steps.ptr, n_s,
            reinterpret_cast<const float*>(d_root_poses_7),
            reinterpret_cast<const float*>(d_root_vels_6),
            reinterpret_cast<const float*>(d_dof_pos),
            reinterpret_cast<const float*>(d_dof_vel));
    }
    else
    {
        batched_detail::k_set_articulation_state_fk<double><<<(n_ids + 127) / 128, 128>>>(
            m_impl->d_tmpl, m_impl->d_ws,
            reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64, indexed_by_env_id,
            plan->root_body, plan->d_bodies.ptr, n_b, plan->d_steps.ptr, n_s,
            reinterpret_cast<const double*>(d_root_poses_7),
            reinterpret_cast<const double*>(d_root_vels_6),
            reinterpret_cast<const double*>(d_dof_pos),
            reinterpret_cast<const double*>(d_dof_vel));
    }

    if(min_ground_clearance > -1.0e20)
    {
        batched_detail::k_lift_articulation_ground_clearance<<<(n_ids + 127) / 128, 128>>>(
            m_impl->d_tmpl, m_impl->d_ws,
            reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64,
            plan->d_bodies.ptr, n_b, min_ground_clearance);
    }

    if(m_impl->cfg.auto_sync_rl_views)
        m_impl->sync_rl_views_on_gpu();
}

void BatchedSimEngine::set_free_body_state_cuda(uintptr_t d_env_ids,
                                                int       n_ids,
                                                bool      ids_are_int64,
                                                int       body_id,
                                                uintptr_t d_poses_7,
                                                uintptr_t d_vels_6,
                                                bool      is_fp32,
                                                bool      indexed_by_env_id)
{
    if(n_ids <= 0 || body_id < 0 || body_id >= num_abd_bodies()) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    if(is_fp32)
    {
        batched_detail::k_set_free_body_state<float><<<(n_ids + 127) / 128, 128>>>(
            m_impl->d_tmpl, m_impl->d_ws,
            reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64, indexed_by_env_id,
            body_id,
            reinterpret_cast<const float*>(d_poses_7),
            reinterpret_cast<const float*>(d_vels_6));
    }
    else
    {
        batched_detail::k_set_free_body_state<double><<<(n_ids + 127) / 128, 128>>>(
            m_impl->d_tmpl, m_impl->d_ws,
            reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64, indexed_by_env_id,
            body_id,
            reinterpret_cast<const double*>(d_poses_7),
            reinterpret_cast<const double*>(d_vels_6));
    }
    if(m_impl->cfg.auto_sync_rl_views)
        m_impl->sync_rl_views_on_gpu();
}

void BatchedSimEngine::set_fem_state_cuda(uintptr_t d_env_ids,
                                          int       n_ids,
                                          bool      ids_are_int64,
                                          uintptr_t d_fem_pos,
                                          uintptr_t d_fem_vel,
                                          int       local_fem_offset,
                                          int       local_fem_count,
                                          bool      is_fp32,
                                          bool      indexed_by_env_id,
                                          bool      broadcast_single)
{
    const int nfv = num_fem_vertices();
    if(n_ids <= 0 || nfv <= 0) return;
    const int off = std::max(0, local_fem_offset);
    const int cnt = (local_fem_count < 0) ? (nfv - off) : std::min(local_fem_count, nfv - off);
    if(cnt <= 0) return;

    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    if(is_fp32)
    {
        batched_detail::k_set_fem_state_slice<float><<<Impl::grid2d(n_ids, cnt), dim3(32, 8)>>>(
            m_impl->d_tmpl, m_impl->d_ws,
            reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64,
            indexed_by_env_id, broadcast_single,
            reinterpret_cast<const float*>(d_fem_pos),
            reinterpret_cast<const float*>(d_fem_vel),
            off, cnt);
    }
    else
    {
        batched_detail::k_set_fem_state_slice<double><<<Impl::grid2d(n_ids, cnt), dim3(32, 8)>>>(
            m_impl->d_tmpl, m_impl->d_ws,
            reinterpret_cast<const void*>(d_env_ids), n_ids, ids_are_int64,
            indexed_by_env_id, broadcast_single,
            reinterpret_cast<const double*>(d_fem_pos),
            reinterpret_cast<const double*>(d_fem_vel),
            off, cnt);
    }
    if(m_impl->cfg.auto_sync_rl_views)
        m_impl->sync_rl_views_on_gpu();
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

void BatchedSimEngine::balance_abd_orthogonality(double min_ratio)
{
    auto&     h  = m_impl->host_tmpl;
    const int nb = h.abd_body_num;
    if(nb <= 0 || min_ratio <= 0.0) return;

    const double dt2       = h.dt * h.dt;
    const double kappa_abd = h.abd_kappa;
    if(!(dt2 > 0.0) || !(kappa_abd > 0.0)) return;

    std::vector<double> k_coupled(nb, 0.0);
    for(int b = 0; b < nb; ++b)
    {
        if(b < static_cast<int>(h.abd_scalar_mass.size()))
            k_coupled[b] = h.joint_strength_ratio * std::max(0.0, h.abd_scalar_mass[b]);
    }
    for(const auto& jnt : h.joints)
    {
        const double Kj = (jnt.kappa > 0.0) ? static_cast<double>(jnt.kappa) : h.joint_strength_ratio;
        if(jnt.parent_body_id >= 0 && jnt.parent_body_id < nb)
            k_coupled[jnt.parent_body_id] = std::max(k_coupled[jnt.parent_body_id], Kj);
        if(jnt.child_body_id >= 0 && jnt.child_body_id < nb)
            k_coupled[jnt.child_body_id] = std::max(k_coupled[jnt.child_body_id], Kj);
    }
    for(const auto& pj : h.pris_joints)
    {
        const int pid = pj.parent_body_id;
        const int cid = pj.child_body_id;
        if(pid >= 0 && pid < nb && cid >= 0 && cid < nb)
        {
            const double Kp = h.prismatic_strength_ratio
                            * (h.abd_scalar_mass[pid] + h.abd_scalar_mass[cid]);
            k_coupled[pid] = std::max(k_coupled[pid], Kp);
            k_coupled[cid] = std::max(k_coupled[cid], Kp);
        }
    }

    if(static_cast<int>(h.abd_volume.size()) < nb)
        h.abd_volume.resize(nb, 1.0e-6);

    bool changed = false;
    for(int b = 0; b < nb; ++b)
    {
        if(b < static_cast<int>(h.abd_is_fixed.size()) && h.abd_is_fixed[b] != 0)
            continue;
        // shape_energy_hessian(q) around A in SO(3) has eigenvalue 8 * (abd_kappa * V_b * dt^2).
        // Balance bidirectionally: raise under-stiff virtual dummy links AND clamp 100x over-stiff
        // 1e8-Pa CAD meshes so fast SO(3)-tangent rotations do not trigger quartic line-search walls.
        const double vol_jnt  = (0.125 * min_ratio * std::max(k_coupled[b], 1.0e-3)) / (kappa_abd * dt2);
        const double target_v = std::max(vol_jnt, 1.0e-12);
        if(std::abs(target_v - h.abd_volume[b]) > 1.0e-15 * std::max(1.0, target_v))
        {
            h.abd_volume[b] = target_v;
            changed         = true;
        }
    }

    if(changed)
    {
        CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
        CUDA_SAFE_CALL(cudaMemcpy(m_impl->t_abd_volume.ptr,
                                  h.abd_volume.data(),
                                  static_cast<size_t>(nb) * sizeof(double),
                                  cudaMemcpyHostToDevice));
        m_impl->d_tmpl.abd_volume = m_impl->t_abd_volume.ptr;
    }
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

void BatchedSimEngine::set_env_magnet_scales(const double* scales_B)
{
    const int B = m_impl->d_ws.B;
    if(B <= 0 || !scales_B) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->d_ws.env_magnet_scale,
                              scales_B,
                              static_cast<size_t>(B) * sizeof(double),
                              cudaMemcpyHostToDevice));
    if(m_impl->d_ws.e0_valid)
        CUDA_SAFE_CALL(cudaMemset(m_impl->d_ws.e0_valid, 0, static_cast<size_t>(B) * sizeof(int)));
}

void BatchedSimEngine::set_env_magnet_scales_cuda(uintptr_t d_scales_B, bool is_fp32)
{
    const int B = m_impl->d_ws.B;
    if(B <= 0 || !d_scales_B) return;
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    if(is_fp32)
    {
        batched_detail::k_set_env_magnet_scales<float><<<(B + 127) / 128, 128>>>(
            B, reinterpret_cast<const float*>(d_scales_B),
            m_impl->d_ws.env_magnet_scale, m_impl->d_ws.e0_valid);
    }
    else
    {
        batched_detail::k_set_env_magnet_scales<double><<<(B + 127) / 128, 128>>>(
            B, reinterpret_cast<const double*>(d_scales_B),
            m_impl->d_ws.env_magnet_scale, m_impl->d_ws.e0_valid);
    }
}

void BatchedSimEngine::get_magnetic_wrenches(int     body_id,
                                             double* out_forces_Bx3,
                                             double* out_torques_Bx3,
                                             double* out_energy_B) const
{
    const int B  = m_impl->d_ws.B;
    const int nb = m_impl->d_tmpl.abd_body_num;
    if(B <= 0) return;
    if(body_id < 0 || body_id >= nb)
        throw std::invalid_argument("BatchedSimEngine::get_magnetic_wrenches: invalid body_id");
    CUDA_SAFE_CALL(cudaSetDevice(m_impl->cfg.cuda_device));
    const size_t need = static_cast<size_t>(B) * 7;
    if(m_impl->w_export_scratch.count < need)
        m_impl->w_export_scratch.alloc(need, m_impl->vram_bytes);
    batched_detail::k_eval_magnetic_wrenches<<<(B + 127) / 128, 128>>>(
        m_impl->d_tmpl, m_impl->d_ws, body_id, m_impl->w_export_scratch.ptr);
    std::vector<double> h_buf(need);
    CUDA_SAFE_CALL(cudaMemcpy(
        h_buf.data(), m_impl->w_export_scratch.ptr, need * sizeof(double), cudaMemcpyDeviceToHost));
    for(int e = 0; e < B; ++e)
    {
        const double* src = h_buf.data() + static_cast<size_t>(e) * 7;
        if(out_forces_Bx3)
        {
            out_forces_Bx3[e * 3 + 0] = src[0];
            out_forces_Bx3[e * 3 + 1] = src[1];
            out_forces_Bx3[e * 3 + 2] = src[2];
        }
        if(out_torques_Bx3)
        {
            out_torques_Bx3[e * 3 + 0] = src[3];
            out_torques_Bx3[e * 3 + 1] = src[4];
            out_torques_Bx3[e * 3 + 2] = src[5];
        }
        if(out_energy_B)
            out_energy_B[e] = src[6];
    }
}

}  // namespace gipc
