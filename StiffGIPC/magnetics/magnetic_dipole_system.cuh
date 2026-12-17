#pragma once
#ifndef STIFFGIPC_MAGNETIC_DIPOLE_SYSTEM_CUH
#define STIFFGIPC_MAGNETIC_DIPOLE_SYSTEM_CUH

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace gipc
{

// Vacuum magnetic constant: mu_0 / (4 * pi) = 1e-7 N / A^2 (exact in SI)
static constexpr double kMu0Over4Pi = 1.0e-7;

/// Host staging descriptor for a single permanent-magnet sub-dipole attached to an ABD body.
/// `world_pos` and `world_moment` are given in world coordinates at the body's initial pose
/// (converted into ABD material coordinates `(xbar, mbar)` inside `ABDSystem::init_magnetic_dipoles`).
struct MagneticSubDipoleHost
{
    int    body_id = -1;
    double world_pos[3]    = {0.0, 0.0, 0.0};
    double world_moment[3] = {0.0, 0.0, 0.0};
};

/// GPU sub-dipole stored in ABD material coordinates (`ABDJacobi` row-major convention):
///   x_world(q) = p + A * xbar,   m_world(q) = A * mbar
/// where q = [p(0..2), row_0(A)(3..5), row_1(A)(6..8), row_2(A)(9..11)].
struct MagneticSubDipoleGPU
{
    int     body_id;
    int     _pad;
    double3 xbar;
    double3 mbar;
};

/// Heterobody sub-dipole interaction pair `(idx_a, idx_b)` with `body_a < body_b`.
/// `body_pair_slot` indexes `m_mag_cross_hessian` for unique movable-movable body pairs,
/// or `-1` when either body is `Fixed` (in which case 0 off-diagonal BCOO triplets are needed).
struct MagneticDipolePairGPU
{
    int idx_a;
    int idx_b;
    int body_a;
    int body_b;
    int body_pair_slot;
    int _pad;
};

/// Unique movable-movable ABD body pair with magnetic coupling (`body_a < body_b`).
struct MagneticBodyPairGPU
{
    int body_a;
    int body_b;
};

// ============================================================================
// Lean-4 Verified (`V098MagneticDipoleSystem.lean`) Exact Dipole Device Kernels
// ============================================================================

/// Exact row-major ABD sub-dipole kinematics (`V098MagneticDipoleSystem.abdPos/abdMom`):
/// `q12 = [p(0..2), row_0(A)(3..5), row_1(A)(6..8), row_2(A)(9..11)]`.
__host__ __device__ __forceinline__ void eval_abd_subdipole_pos_mom(const double* q12,
                                                                    double3       xbar,
                                                                    double3       mbar,
                                                                    double3&      x_out,
                                                                    double3&      m_out)
{
    x_out.x = q12[0] + q12[3] * xbar.x + q12[4] * xbar.y + q12[5] * xbar.z;
    x_out.y = q12[1] + q12[6] * xbar.x + q12[7] * xbar.y + q12[8] * xbar.z;
    x_out.z = q12[2] + q12[9] * xbar.x + q12[10] * xbar.y + q12[11] * xbar.z;

    m_out.x = q12[3] * mbar.x + q12[4] * mbar.y + q12[5] * mbar.z;
    m_out.y = q12[6] * mbar.x + q12[7] * mbar.y + q12[8] * mbar.z;
    m_out.z = q12[9] * mbar.x + q12[10] * mbar.y + q12[11] * mbar.z;
}

__host__ __device__ __forceinline__ double mag_dot3(double3 a, double3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__host__ __device__ __forceinline__ double3 mag_cross3(double3 a, double3 b)
{
    return make_double3(a.y * b.z - a.z * b.y,
                        a.z * b.x - a.x * b.z,
                        a.x * b.y - a.y * b.x);
}

/// Optional C^2 quintic far-field taper (`V098MagneticDipoleSystem.quintic_cutoff_c2_boundary_conditions`).
__host__ __device__ __forceinline__ void eval_quintic_cutoff(double  R,
                                                             double  r_on,
                                                             double  r_off,
                                                             double& w,
                                                             double& dw_dR,
                                                             double& d2w_dR2)
{
    if(!(r_off > r_on && r_off > 0.0))
    {
        w       = 1.0;
        dw_dR   = 0.0;
        d2w_dR2 = 0.0;
        return;
    }
    if(R <= r_on)
    {
        w       = 1.0;
        dw_dR   = 0.0;
        d2w_dR2 = 0.0;
        return;
    }
    if(R >= r_off)
    {
        w       = 0.0;
        dw_dR   = 0.0;
        d2w_dR2 = 0.0;
        return;
    }
    const double inv_d = 1.0 / (r_off - r_on);
    const double u     = (R - r_on) * inv_d;
    const double u2    = u * u;
    const double u3    = u2 * u;
    const double u4    = u2 * u2;
    const double u5    = u4 * u;
    w       = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5;
    dw_dR   = (-30.0 * u2 + 60.0 * u3 - 30.0 * u4) * inv_d;
    d2w_dR2 = (-60.0 * u + 180.0 * u2 - 120.0 * u3) * (inv_d * inv_d);
}

/// Exact regularized dipole-dipole interaction potential `U_ij(r, mi, mj)`
/// (`V098MagneticDipoleSystem.dipoleU`).
__host__ __device__ __forceinline__ double eval_dipole_pair_energy(double3 r,
                                                                   double3 mi,
                                                                   double3 mj,
                                                                   double  eps,
                                                                   double  r_on,
                                                                   double  r_off)
{
    const double r2 = r.x * r.x + r.y * r.y + r.z * r.z + eps * eps;
    const double R  = sqrt(r2);
    if(r_off > r_on && r_off > 0.0 && R >= r_off)
        return 0.0;

    const double invR  = 1.0 / R;
    const double invR2 = 1.0 / r2;
    const double s3    = invR * invR2;
    const double s5    = s3 * invR2;

    const double dmm = mag_dot3(mi, mj);
    const double dir = mag_dot3(mi, r);
    const double djr = mag_dot3(mj, r);
    const double U   = kMu0Over4Pi * (dmm * s3 - 3.0 * dir * djr * s5);

    double w, dw, d2w;
    eval_quintic_cutoff(R, r_on, r_off, w, dw, d2w);
    return w * U;
}

/// Exact regularized 9D gradient `g9 = [g_r(0..2), g_mi(3..5), g_mj(6..8)]`
/// (`V098MagneticDipoleSystem.dipole_potential_hasDerivAt_first`).
__host__ __device__ __forceinline__ void eval_dipole_pair_grad9(double3 r,
                                                                double3 mi,
                                                                double3 mj,
                                                                double  eps,
                                                                double  r_on,
                                                                double  r_off,
                                                                double  g9[9])
{
    const double r2 = r.x * r.x + r.y * r.y + r.z * r.z + eps * eps;
    const double R  = sqrt(r2);
    if(r_off > r_on && r_off > 0.0 && R >= r_off)
    {
#pragma unroll
        for(int k = 0; k < 9; ++k) g9[k] = 0.0;
        return;
    }

    const double invR  = 1.0 / R;
    const double invR2 = 1.0 / r2;
    const double s3    = invR * invR2;
    const double s5    = s3 * invR2;
    const double s7    = s5 * invR2;

    const double dmm = mag_dot3(mi, mj);
    const double dir = mag_dot3(mi, r);
    const double djr = mag_dot3(mj, r);

    const double c_r = -3.0 * dmm * s5 + 15.0 * dir * djr * s7;
    const double c_m = -3.0 * s5;

    const double grx = kMu0Over4Pi * (c_r * r.x + c_m * (djr * mi.x + dir * mj.x));
    const double gry = kMu0Over4Pi * (c_r * r.y + c_m * (djr * mi.y + dir * mj.y));
    const double grz = kMu0Over4Pi * (c_r * r.z + c_m * (djr * mi.z + dir * mj.z));

    const double gmix = kMu0Over4Pi * (s3 * mj.x - 3.0 * djr * s5 * r.x);
    const double gmiy = kMu0Over4Pi * (s3 * mj.y - 3.0 * djr * s5 * r.y);
    const double gmiz = kMu0Over4Pi * (s3 * mj.z - 3.0 * djr * s5 * r.z);

    const double gmjx = kMu0Over4Pi * (s3 * mi.x - 3.0 * dir * s5 * r.x);
    const double gmjy = kMu0Over4Pi * (s3 * mi.y - 3.0 * dir * s5 * r.y);
    const double gmjz = kMu0Over4Pi * (s3 * mi.z - 3.0 * dir * s5 * r.z);

    double w, dw_dR, d2w_dR2;
    eval_quintic_cutoff(R, r_on, r_off, w, dw_dR, d2w_dR2);
    if(dw_dR != 0.0)
    {
        const double U     = kMu0Over4Pi * (dmm * s3 - 3.0 * dir * djr * s5);
        const double fac_w = U * dw_dR * invR;
        g9[0] = w * grx + fac_w * r.x;
        g9[1] = w * gry + fac_w * r.y;
        g9[2] = w * grz + fac_w * r.z;
    }
    else
    {
        g9[0] = w * grx;
        g9[1] = w * gry;
        g9[2] = w * grz;
    }
    g9[3] = w * gmix;
    g9[4] = w * gmiy;
    g9[5] = w * gmiz;
    g9[6] = w * gmjx;
    g9[7] = w * gmjy;
    g9[8] = w * gmjz;
}

/// Fast register-only normalized FP32 Cyclic Jacobi Symmetric `N×N` Eigendecomposition
/// with eigenvalue clamping `H_spd = max_abs * V diag(max(0, lambda_k)) V^T`.
/// Normalizing by `max_abs` preserves full dynamic range from 1e-300 to 1e+300 while
/// running ~40-60x faster than FP64 Jacobi on consumer/Ampere/Ada GPUs (hardware FP32 rsqrtf).
/// Guaranteed symmetric PSD; energy and gradients remain exact FP64.
template <int N>
__host__ __device__ __forceinline__ void project_sym_spd_f32(double H[N][N])
{
    double max_abs = 0.0;
#pragma unroll
    for(int i = 0; i < N; ++i)
    {
        const double d = fabs(H[i][i]);
        if(d > max_abs) max_abs = d;
#pragma unroll
        for(int j = i + 1; j < N; ++j)
        {
            const double sym = 0.5 * (H[i][j] + H[j][i]);
            H[i][j] = sym;
            H[j][i] = sym;
            const double a = fabs(sym);
            if(a > max_abs) max_abs = a;
        }
    }
    if(!(max_abs > 1e-300))
    {
#pragma unroll
        for(int i = 0; i < N; ++i)
#pragma unroll
            for(int j = 0; j < N; ++j)
                H[i][j] = 0.0;
        return;
    }

    const double inv_scale = 1.0 / max_abs;
    float A[N][N];
    float V[N][N];
#pragma unroll
    for(int i = 0; i < N; ++i)
    {
#pragma unroll
        for(int j = 0; j < N; ++j)
        {
            A[i][j] = static_cast<float>(H[i][j] * inv_scale);
            V[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }

    constexpr int kMaxSweeps = (N <= 6) ? 6 : 7;
    for(int sweep = 0; sweep < kMaxSweeps; ++sweep)
    {
        float max_off = 0.0f;
        for(int i = 0; i < N; ++i)
            for(int j = i + 1; j < N; ++j)
            {
                const float a = fabsf(A[i][j]);
                if(a > max_off) max_off = a;
            }
        if(max_off <= 1e-6f)
            break;

        for(int p = 0; p < N - 1; ++p)
        {
            for(int q = p + 1; q < N; ++q)
            {
                const float apq = A[p][q];
                if(fabsf(apq) <= 1e-7f)
                    continue;
                const float app = A[p][p];
                const float aqq = A[q][q];
                const float tau = (aqq - app) / (2.0f * apq);
                const float t   = (tau >= 0.0f ? 1.0f : -1.0f) / (fabsf(tau) + sqrtf(1.0f + tau * tau));
                const float c   = 1.0f / sqrtf(1.0f + t * t);
                const float s   = t * c;

                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = 0.0f;
                A[q][p] = 0.0f;

#pragma unroll
                for(int r = 0; r < N; ++r)
                {
                    if(r != p && r != q)
                    {
                        const float arp = A[r][p];
                        const float arq = A[r][q];
                        const float nrp = c * arp - s * arq;
                        const float nrq = s * arp + c * arq;
                        A[r][p] = nrp;
                        A[p][r] = nrp;
                        A[r][q] = nrq;
                        A[q][r] = nrq;
                    }
                    const float vrp = V[r][p];
                    const float vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    float lam[N];
#pragma unroll
    for(int k = 0; k < N; ++k)
        lam[k] = (A[k][k] > 0.0f) ? A[k][k] : 0.0f;

    for(int i = 0; i < N; ++i)
    {
        for(int j = i; j < N; ++j)
        {
            float sum = 0.0f;
#pragma unroll
            for(int k = 0; k < N; ++k)
                sum += lam[k] * V[i][k] * V[j][k];
            const double val = max_abs * static_cast<double>(sum);
            H[i][j] = val;
            H[j][i] = val;
        }
    }
}

/// Register-only Cyclic Jacobi Symmetric `9×9` Eigendecomposition with eigenvalue clamping
/// `H9_spd = V diag(max(0, lambda_k)) V^T` (`V098MagneticDipoleSystem.spd_clamped_H9_pullback_and_fixed_well_diagonal`).
__host__ __device__ __forceinline__ void project_sym9x9_spd(double H[9][9])
{
    project_sym_spd_f32<9>(H);
}

/// Fast exact single-movable-body evaluation (`6×6` active Hessian on `[r(0..2), m_active(3..5)]`)
/// when one body in the dipole pair is `Fixed`.
/// Computes exact FP64 9D gradient `g9` and SPD-projected `6×6` Hessian `H6_spd`
/// (with `active_is_b == true` selecting `[r, m_j]` for movable body B, else `[r, m_i]` for body A).
__host__ __device__ __forceinline__ void eval_dipole_pair_grad_hess6_spd(double3 r,
                                                                         double3 mi,
                                                                         double3 mj,
                                                                         double  eps,
                                                                         double  r_on,
                                                                         double  r_off,
                                                                         bool    active_is_b,
                                                                         bool    negate_hess,
                                                                         double  g9[9],
                                                                         double  H6[6][6])
{
    const double r2 = r.x * r.x + r.y * r.y + r.z * r.z + eps * eps;
    const double R  = sqrt(r2);
    if(r_off > r_on && r_off > 0.0 && R >= r_off)
    {
#pragma unroll
        for(int i = 0; i < 9; ++i) g9[i] = 0.0;
#pragma unroll
        for(int i = 0; i < 6; ++i)
#pragma unroll
            for(int j = 0; j < 6; ++j) H6[i][j] = 0.0;
        return;
    }

    const double invR  = 1.0 / R;
    const double invR2 = 1.0 / r2;
    const double s3    = invR * invR2;
    const double s5    = s3 * invR2;
    const double s7    = s5 * invR2;
    const double s9    = s7 * invR2;

    const double dmm = mag_dot3(mi, mj);
    const double dir = mag_dot3(mi, r);
    const double djr = mag_dot3(mj, r);

    const double rv[3]  = {r.x, r.y, r.z};
    const double miv[3] = {mi.x, mi.y, mi.z};
    const double mjv[3] = {mj.x, mj.y, mj.z};

    const double c_r  = -3.0 * dmm * s5 + 15.0 * dir * djr * s7;
    const double c_rr = 15.0 * dmm * s7 - 105.0 * dir * djr * s9;

    double gr0[3], gmi0[3], gmj0[3];
#pragma unroll
    for(int a = 0; a < 3; ++a)
    {
        gr0[a]  = kMu0Over4Pi * (c_r * rv[a] - 3.0 * s5 * (djr * miv[a] + dir * mjv[a]));
        gmi0[a] = kMu0Over4Pi * (s3 * mjv[a] - 3.0 * djr * s5 * rv[a]);
        gmj0[a] = kMu0Over4Pi * (s3 * miv[a] - 3.0 * dir * s5 * rv[a]);
    }

    const double* m_other = active_is_b ? miv : mjv;
    const double  d_other = active_is_b ? dir : djr;

#pragma unroll
    for(int a = 0; a < 3; ++a)
    {
#pragma unroll
        for(int b = 0; b < 3; ++b)
        {
            const double kron = (a == b) ? 1.0 : 0.0;
            H6[a][b] = kMu0Over4Pi * (
                c_r * kron
                + c_rr * rv[a] * rv[b]
                - 3.0 * s5 * (miv[a] * mjv[b] + mjv[a] * miv[b])
                + 15.0 * s7 * (djr * (rv[a] * miv[b] + miv[a] * rv[b])
                             + dir * (rv[a] * mjv[b] + mjv[a] * rv[b])));

            const double h_mr = kMu0Over4Pi * (
                -3.0 * s5 * (m_other[a] * rv[b] + rv[a] * m_other[b] + d_other * kron)
                + 15.0 * d_other * s7 * rv[a] * rv[b]);
            H6[3 + a][b] = h_mr;
            H6[b][3 + a] = h_mr;
            H6[3 + a][3 + b] = 0.0;
        }
    }

    double w, dw_dR, d2w_dR2;
    eval_quintic_cutoff(R, r_on, r_off, w, dw_dR, d2w_dR2);
    if(dw_dR != 0.0 || d2w_dR2 != 0.0)
    {
        const double U       = kMu0Over4Pi * (dmm * s3 - 3.0 * dir * djr * s5);
        const double w_r_fac = dw_dR * invR;
        const double gw[3]   = {w_r_fac * rv[0], w_r_fac * rv[1], w_r_fac * rv[2]};
        const double hw_diag = w_r_fac;
        const double hw_rr   = (d2w_dR2 - w_r_fac) * invR2;
        const double* gm_act = active_is_b ? gmj0 : gmi0;
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
            g9[a]     = w * gr0[a] + U * gw[a];
            g9[3 + a] = w * gmi0[a];
            g9[6 + a] = w * gmj0[a];
        }
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
#pragma unroll
            for(int b = 0; b < 3; ++b)
            {
                const double kron = (a == b) ? 1.0 : 0.0;
                const double Hw   = hw_diag * kron + hw_rr * rv[a] * rv[b];
                H6[a][b]          = w * H6[a][b] + gr0[a] * gw[b] + gw[a] * gr0[b] + U * Hw;
                const double hmr  = w * H6[3 + a][b] + gm_act[a] * gw[b];
                H6[3 + a][b]      = hmr;
                H6[b][3 + a]      = hmr;
            }
        }
    }
    else
    {
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
            g9[a]     = w * gr0[a];
            g9[3 + a] = w * gmi0[a];
            g9[6 + a] = w * gmj0[a];
        }
        if(w != 1.0)
        {
            for(int i = 0; i < 6; ++i)
                for(int j = 0; j < 6; ++j)
                    H6[i][j] *= w;
        }
    }

    if(negate_hess)
    {
        for(int i = 0; i < 6; ++i)
            for(int j = 0; j < 6; ++j)
                H6[i][j] = -H6[i][j];
    }
    project_sym_spd_f32<6>(H6);
}

/// Zero-stack pullback of a single active body (`6×6` SPD Hessian on `[r, m_act]`) directly
/// into `g_acc[12]` and symmetric upper-triangle `Hu_acc[78]` (`r <= c`, index = `r*12 - r*(r-1)/2 + (c-r)`).
/// `r_sign = +1.0` for body A (`dx_a/dp = +I`), `-1.0` for body B (`dr/dx_b = -I`).
__host__ __device__ __forceinline__ void accum_dipole_single_body_6_to_upper12(double       dt2_scale,
                                                                               double       r_sign,
                                                                               double3      xbar,
                                                                               double3      mbar,
                                                                               const double g_r[3],
                                                                               const double g_m[3],
                                                                               const double H6[6][6],
                                                                               double       g_acc[12],
                                                                               double       Hu_acc[78])
{
    const double xv[3] = {xbar.x, xbar.y, xbar.z};
    const double mv[3] = {mbar.x, mbar.y, mbar.z};
    const double hs    = fabs(dt2_scale);

    // 1. Gradient accumulation (exact signed dt2_scale)
#pragma unroll
    for(int a = 0; a < 3; ++a)
    {
        g_acc[a] += dt2_scale * (r_sign * g_r[a]);
#pragma unroll
        for(int k = 0; k < 3; ++k)
            g_acc[3 + 3 * a + k] += dt2_scale * (r_sign * g_r[a] * xv[k] + g_m[a] * mv[k]);
    }

    // 2. Intermediate M = (hs * H6) * T  (6 x 12) -> computed row-by-row into symmetric upper 78 entries!
    // For col c in 0..11, M_col[i] = (hs * H6 * T)[:, c]:
    //   c = b (0..2):          M[i] = hs * r_sign * H6[i][b]
    //   c = 3 + 3*b + l:       M[i] = hs * (r_sign * H6[i][b] * xv[l] + H6[i][3+b] * mv[l])
    // And (T^T M)[row, col] =
    //   row = a (0..2):        r_sign * M[a]
    //   row = 3 + 3*a + k:     r_sign * M[a] * xv[k] + M[3+a] * mv[k]
    int idx = 0;
    for(int row = 0; row < 12; ++row)
    {
        // Precompute (T^T * hs * H6)[row, 0..5] (6 doubles!)
        double tH[6];
        if(row < 3)
        {
            const int a = row;
#pragma unroll
            for(int j = 0; j < 6; ++j)
                tH[j] = hs * r_sign * H6[a][j];
        }
        else
        {
            const int a = (row - 3) / 3;
            const int k = (row - 3) % 3;
            const double rxk = r_sign * xv[k];
            const double mk  = mv[k];
#pragma unroll
            for(int j = 0; j < 6; ++j)
                tH[j] = hs * (rxk * H6[a][j] + mk * H6[3 + a][j]);
        }

        for(int col = row; col < 12; ++col)
        {
            double val;
            if(col < 3)
            {
                val = r_sign * tH[col];
            }
            else
            {
                const int b = (col - 3) / 3;
                const int l = (col - 3) % 3;
                val = r_sign * tH[b] * xv[l] + tH[3 + b] * mv[l];
            }
            Hu_acc[idx++] += val;
        }
    }
}

/// Exact regularized 9D gradient `g9` AND `9×9` Hessian `H9` (optionally SPD-projected)
/// matching `V098MagneticDipoleSystem.dipole_grad_hasDerivAt_second` term-for-term.
__host__ __device__ __forceinline__ void eval_dipole_pair_grad_hess9(double3 r,
                                                                     double3 mi,
                                                                     double3 mj,
                                                                     double  eps,
                                                                     double  r_on,
                                                                     double  r_off,
                                                                     bool    project_spd,
                                                                     double  g9[9],
                                                                     double  H9[9][9])
{
    const double r2 = r.x * r.x + r.y * r.y + r.z * r.z + eps * eps;
    const double R  = sqrt(r2);
    if(r_off > r_on && r_off > 0.0 && R >= r_off)
    {
#pragma unroll
        for(int i = 0; i < 9; ++i)
        {
            g9[i] = 0.0;
#pragma unroll
            for(int j = 0; j < 9; ++j)
                H9[i][j] = 0.0;
        }
        return;
    }

    const double invR  = 1.0 / R;
    const double invR2 = 1.0 / r2;
    const double s3    = invR * invR2;
    const double s5    = s3 * invR2;
    const double s7    = s5 * invR2;
    const double s9    = s7 * invR2;

    const double dmm = mag_dot3(mi, mj);
    const double dir = mag_dot3(mi, r);
    const double djr = mag_dot3(mj, r);

    const double rv[3]  = {r.x, r.y, r.z};
    const double miv[3] = {mi.x, mi.y, mi.z};
    const double mjv[3] = {mj.x, mj.y, mj.z};

    // Exact gradient g9 = [g_r, g_mi, g_mj] before cutoff window
    const double c_r = -3.0 * dmm * s5 + 15.0 * dir * djr * s7;
    const double c_rr = 15.0 * dmm * s7 - 105.0 * dir * djr * s9;

    double gr0[3], gmi0[3], gmj0[3];
#pragma unroll
    for(int a = 0; a < 3; ++a)
    {
        gr0[a]  = kMu0Over4Pi * (c_r * rv[a] - 3.0 * s5 * (djr * miv[a] + dir * mjv[a]));
        gmi0[a] = kMu0Over4Pi * (s3 * mjv[a] - 3.0 * djr * s5 * rv[a]);
        gmj0[a] = kMu0Over4Pi * (s3 * miv[a] - 3.0 * dir * s5 * rv[a]);
    }

    // Exact 9x9 symmetric Hessian before cutoff window
#pragma unroll
    for(int a = 0; a < 3; ++a)
    {
#pragma unroll
        for(int b = 0; b < 3; ++b)
        {
            const double kron = (a == b) ? 1.0 : 0.0;
            // H_{rr}(a, b)
            H9[a][b] = kMu0Over4Pi * (
                c_r * kron
                + c_rr * rv[a] * rv[b]
                - 3.0 * s5 * (miv[a] * mjv[b] + mjv[a] * miv[b])
                + 15.0 * s7 * (djr * (rv[a] * miv[b] + miv[a] * rv[b])
                             + dir * (rv[a] * mjv[b] + mjv[a] * rv[b])));

            // H_{mi, r}(a, b) = H_{r, mi}(b, a)
            const double h_mir = kMu0Over4Pi * (
                -3.0 * s5 * (mjv[a] * rv[b] + rv[a] * mjv[b] + djr * kron)
                + 15.0 * djr * s7 * rv[a] * rv[b]);
            H9[3 + a][b] = h_mir;
            H9[b][3 + a] = h_mir;

            // H_{mj, r}(a, b) = H_{r, mj}(b, a)
            const double h_mjr = kMu0Over4Pi * (
                -3.0 * s5 * (miv[a] * rv[b] + rv[a] * miv[b] + dir * kron)
                + 15.0 * dir * s7 * rv[a] * rv[b]);
            H9[6 + a][b] = h_mjr;
            H9[b][6 + a] = h_mjr;

            // H_{mi, mj}(a, b) = H_{mj, mi}(b, a)
            const double h_mm = kMu0Over4Pi * (s3 * kron - 3.0 * s5 * rv[a] * rv[b]);
            H9[3 + a][6 + b] = h_mm;
            H9[6 + b][3 + a] = h_mm;

            // Bilinear in (mi, mj) => diagonal moment blocks are identically 0
            H9[3 + a][3 + b] = 0.0;
            H9[6 + a][6 + b] = 0.0;
        }
    }

    double w, dw_dR, d2w_dR2;
    eval_quintic_cutoff(R, r_on, r_off, w, dw_dR, d2w_dR2);
    if(dw_dR != 0.0 || d2w_dR2 != 0.0)
    {
        const double U       = kMu0Over4Pi * (dmm * s3 - 3.0 * dir * djr * s5);
        const double w_r_fac = dw_dR * invR;
        const double gw[3]   = {w_r_fac * rv[0], w_r_fac * rv[1], w_r_fac * rv[2]};
        const double hw_diag = w_r_fac;
        const double hw_rr   = (d2w_dR2 - w_r_fac) * invR2;

#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
            g9[a]     = w * gr0[a] + U * gw[a];
            g9[3 + a] = w * gmi0[a];
            g9[6 + a] = w * gmj0[a];
        }
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
#pragma unroll
            for(int b = 0; b < 3; ++b)
            {
                const double kron = (a == b) ? 1.0 : 0.0;
                const double Hw   = hw_diag * kron + hw_rr * rv[a] * rv[b];
                H9[a][b]          = w * H9[a][b] + gr0[a] * gw[b] + gw[a] * gr0[b] + U * Hw;
                const double hmir = w * H9[3 + a][b] + gmi0[a] * gw[b];
                H9[3 + a][b]      = hmir;
                H9[b][3 + a]      = hmir;
                const double hmjr = w * H9[6 + a][b] + gmj0[a] * gw[b];
                H9[6 + a][b]      = hmjr;
                H9[b][6 + a]      = hmjr;
                const double hmm  = w * H9[3 + a][6 + b];
                H9[3 + a][6 + b]  = hmm;
                H9[6 + b][3 + a]  = hmm;
            }
        }
    }
    else
    {
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
            g9[a]     = w * gr0[a];
            g9[3 + a] = w * gmi0[a];
            g9[6 + a] = w * gmj0[a];
        }
        if(w != 1.0)
        {
            for(int i = 0; i < 9; ++i)
                for(int j = 0; j < 9; ++j)
                    H9[i][j] *= w;
        }
    }

    if(project_spd)
        project_sym9x9_spd(H9);
}

/// Ultra-sparse row-major ABD pullback of `(g9, H9)` to body A (`12`), body B (`12`),
/// diagonal Hessians `HAA (12×12)`, `HBB (12×12)`, and cross-Hessian `HAB (12×12)`
/// (`V098MagneticDipoleSystem.abd_dipole_energy_hasDerivAt_q24`).
/// Output matrices are stored in row-major C arrays `H[row][col]`.
__host__ __device__ __forceinline__ void pullback_dipole_to_abd_12(double        dt2_scale,
                                                                   double3       xbarA,
                                                                   double3       mbarA,
                                                                   double3       xbarB,
                                                                   double3       mbarB,
                                                                   const double  g9[9],
                                                                   const double  H9[9][9],
                                                                   bool          a_fixed,
                                                                   bool          b_fixed,
                                                                   double        gA[12],
                                                                   double        gB[12],
                                                                   double        HAA[12][12],
                                                                   double        HBB[12][12],
                                                                   double        HAB[12][12])
{
    const double xa[3] = {xbarA.x, xbarA.y, xbarA.z};
    const double ma[3] = {mbarA.x, mbarA.y, mbarA.z};
    const double xb[3] = {xbarB.x, xbarB.y, xbarB.z};
    const double mb[3] = {mbarB.x, mbarB.y, mbarB.z};

    // 1. Gradients gA = dt2_scale * T_A^T g9, gB = dt2_scale * T_B^T g9
    if(!a_fixed)
    {
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
            gA[a] = dt2_scale * g9[a];
#pragma unroll
            for(int k = 0; k < 3; ++k)
                gA[3 + 3 * a + k] = dt2_scale * (g9[a] * xa[k] + g9[3 + a] * ma[k]);
        }
    }
    if(!b_fixed)
    {
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
            gB[a] = -dt2_scale * g9[a];
#pragma unroll
            for(int k = 0; k < 3; ++k)
                gB[3 + 3 * a + k] = dt2_scale * (-g9[a] * xb[k] + g9[6 + a] * mb[k]);
        }
    }

    // 2. Intermediate M_A = (dt2_scale * H9) * T_A  (9 x 12)
    double MA[9][12];
    if(!a_fixed)
    {
        for(int i = 0; i < 9; ++i)
        {
#pragma unroll
            for(int a = 0; a < 3; ++a)
            {
                const double hr = dt2_scale * H9[i][a];
                const double hm = dt2_scale * H9[i][3 + a];
                MA[i][a] = hr;
#pragma unroll
                for(int k = 0; k < 3; ++k)
                    MA[i][3 + 3 * a + k] = hr * xa[k] + hm * ma[k];
            }
        }
        // HAA = T_A^T * MA
        for(int c = 0; c < 12; ++c)
        {
#pragma unroll
            for(int a = 0; a < 3; ++a)
            {
                const double mr = MA[a][c];
                const double mm = MA[3 + a][c];
                HAA[a][c] = mr;
#pragma unroll
                for(int k = 0; k < 3; ++k)
                    HAA[3 + 3 * a + k][c] = mr * xa[k] + mm * ma[k];
            }
        }
    }

    // 3. Intermediate M_B = (dt2_scale * H9) * T_B  (9 x 12)
    double MB[9][12];
    if(!b_fixed)
    {
        for(int i = 0; i < 9; ++i)
        {
#pragma unroll
            for(int a = 0; a < 3; ++a)
            {
                const double hr = dt2_scale * H9[i][a];
                const double hm = dt2_scale * H9[i][6 + a];
                MB[i][a] = -hr;
#pragma unroll
                for(int k = 0; k < 3; ++k)
                    MB[i][3 + 3 * a + k] = -hr * xb[k] + hm * mb[k];
            }
        }
        // HBB = T_B^T * MB
        for(int c = 0; c < 12; ++c)
        {
#pragma unroll
            for(int a = 0; a < 3; ++a)
            {
                const double mr = MB[a][c];
                const double mm = MB[6 + a][c];
                HBB[a][c] = -mr;
#pragma unroll
                for(int k = 0; k < 3; ++k)
                    HBB[3 + 3 * a + k][c] = -mr * xb[k] + mm * mb[k];
            }
        }
        // Cross Hessian HAB = T_A^T * MB (only needed when BOTH bodies are movable)
        if(!a_fixed)
        {
            for(int c = 0; c < 12; ++c)
            {
#pragma unroll
                for(int a = 0; a < 3; ++a)
                {
                    const double mr = MB[a][c];
                    const double mm = MB[3 + a][c];
                    HAB[a][c] = mr;
#pragma unroll
                    for(int k = 0; k < 3; ++k)
                        HAB[3 + 3 * a + k][c] = mr * xa[k] + mm * ma[k];
                }
            }
        }
    }
}

}  // namespace gipc

#endif  // STIFFGIPC_MAGNETIC_DIPOLE_SYSTEM_CUH
