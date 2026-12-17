#include <magnetics/magnetic_dipole_system.cuh>
#include <abd_system/abd_system.h>
#include <linear_system/utils/binned_reduce.cuh>
#include <muda/launch.h>
#include <muda/cub/device/device_reduce.h>
#include <Eigen/LU>
#include <map>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <cstdlib>

extern __device__ double* g_abd_sysbin;
extern __device__ double* g_abd_hessbin;
extern __device__ double* g_abd_sys_direct;
extern __device__ double* g_abd_hess_direct;

namespace gipc
{

extern void abd_reduce_sum_to_slot(const Float* in, int n, Float* out, cudaStream_t stream);

namespace
{

__device__ __forceinline__ void mag_sys_add12(int off, const double g[12])
{
    if(g_abd_sys_direct)
    {
#pragma unroll
        for(int c = 0; c < 12; ++c)
            atomicAdd(&g_abd_sys_direct[off + c], g[c]);
        return;
    }
#pragma unroll
    for(int c = 0; c < 12; ++c)
        binned_deposit(g_abd_sysbin + ((size_t)off + c) * BINNED_K, g[c]);
}

__device__ __forceinline__ void mag_hess_add144(int body, const double H[12][12])
{
    if(g_abd_hess_direct)
    {
        double* dst = g_abd_hess_direct + (size_t)body * 144;
#pragma unroll
        for(int j = 0; j < 12; ++j)
#pragma unroll
            for(int i = 0; i < 12; ++i)
                atomicAdd(&dst[j * 12 + i], H[i][j]);
        return;
    }
#pragma unroll
    for(int i = 0; i < 12; ++i)
#pragma unroll
        for(int j = 0; j < 12; ++j)
            binned_deposit(g_abd_hessbin + ((size_t)body * 144 + i * 12 + j) * BINNED_K, H[i][j]);
}

__global__ void _cal_mag_energy_pairs_k(const MagneticSubDipoleGPU* dipoles,
                                        const MagneticDipolePairGPU* pairs,
                                        const Vector12*              qs,
                                        const Float*                 d_scale,
                                        double                       dt2,
                                        double                       eps,
                                        double                       r_on,
                                        double                       r_off,
                                        int                          num_pairs,
                                        Float*                       out_energies)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if(p >= num_pairs)
        return;

    const double scale = d_scale ? static_cast<double>(*d_scale) : 1.0;
    if(scale == 0.0)
    {
        out_energies[p] = 0.0;
        return;
    }

    const MagneticDipolePairGPU pair = pairs[p];
    const MagneticSubDipoleGPU  da   = dipoles[pair.idx_a];
    const MagneticSubDipoleGPU  db   = dipoles[pair.idx_b];

    double3 xa, ma, xb, mb;
    eval_abd_subdipole_pos_mom(qs[pair.body_a].data(), da.xbar, da.mbar, xa, ma);
    eval_abd_subdipole_pos_mom(qs[pair.body_b].data(), db.xbar, db.mbar, xb, mb);

    const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);
    const double  U = eval_dipole_pair_energy(r, ma, mb, eps, r_on, r_off);
    out_energies[p] = static_cast<Float>(dt2 * scale * U);
}

__global__ void _cal_mag_grad_hess_pairs_k(const MagneticSubDipoleGPU*  dipoles,
                                           const MagneticDipolePairGPU* pairs,
                                           const Vector12*              qs,
                                           const BodyBoundaryType*      is_fixed,
                                           const Float*                 d_scale,
                                           double                       dt2,
                                           double                       eps,
                                           double                       r_on,
                                           double                       r_off,
                                           int                          num_pairs,
                                           Vector12*                    affine_grad,
                                           Matrix12x12*                 cross_hessian,
                                           double*                      cross_bin)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if(p >= num_pairs)
        return;

    const double scale = d_scale ? static_cast<double>(*d_scale) : 1.0;
    if(scale == 0.0)
        return;

    const MagneticDipolePairGPU pair = pairs[p];
    const bool a_fixed = (is_fixed[pair.body_a] == BodyBoundaryType::Fixed);
    const bool b_fixed = (is_fixed[pair.body_b] == BodyBoundaryType::Fixed);
    if(a_fixed && b_fixed)
        return;

    const MagneticSubDipoleGPU da = dipoles[pair.idx_a];
    const MagneticSubDipoleGPU db = dipoles[pair.idx_b];

    double3 xa, ma, xb, mb;
    eval_abd_subdipole_pos_mom(qs[pair.body_a].data(), da.xbar, da.mbar, xa, ma);
    eval_abd_subdipole_pos_mom(qs[pair.body_b].data(), db.xbar, db.mbar, xb, mb);

    const double3 r         = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);
    const double  dt2_scale = dt2 * scale;

    if(a_fixed != b_fixed)
    {
        // Fast single-movable-body path: exact 6x6 SPD clamp + zero-stack upper-triangle pullback
        double g9[9];
        double H6[6][6];
        eval_dipole_pair_grad_hess6_spd(
            r, ma, mb, eps, r_on, r_off, a_fixed, dt2_scale < 0.0, g9, H6);
        double g_loc[12]  = {};
        double Hu_loc[78] = {};
        const int active_body = a_fixed ? pair.body_b : pair.body_a;
        const double r_sign   = a_fixed ? -1.0 : 1.0;
        const double* g_m     = a_fixed ? (g9 + 6) : (g9 + 3);
        accum_dipole_single_body_6_to_upper12(
            dt2_scale, r_sign,
            a_fixed ? db.xbar : da.xbar,
            a_fixed ? db.mbar : da.mbar,
            g9, g_m, H6, g_loc, Hu_loc);

        double* ag = affine_grad[active_body].data();
#pragma unroll
        for(int c = 0; c < 12; ++c)
            atomicAdd(&ag[c], g_loc[c]);
        mag_sys_add12(active_body * 12, g_loc);

        if(g_abd_hess_direct)
        {
            double* dst = g_abd_hess_direct + static_cast<size_t>(active_body) * 144;
            int idx = 0;
            for(int rr = 0; rr < 12; ++rr)
            {
                for(int cc = rr; cc < 12; ++cc)
                {
                    const double v = Hu_loc[idx++];
                    atomicAdd(&dst[cc * 12 + rr], v);
                    if(cc != rr)
                        atomicAdd(&dst[rr * 12 + cc], v);
                }
            }
        }
        else
        {
            int idx = 0;
            for(int rr = 0; rr < 12; ++rr)
            {
                for(int cc = rr; cc < 12; ++cc)
                {
                    const double v = Hu_loc[idx++];
                    binned_deposit(g_abd_hessbin + (static_cast<size_t>(active_body) * 144 + rr * 12 + cc) * BINNED_K, v);
                    if(cc != rr)
                        binned_deposit(g_abd_hessbin + (static_cast<size_t>(active_body) * 144 + cc * 12 + rr) * BINNED_K, v);
                }
            }
        }
        return;
    }

    double g9[9];
    double H9[9][9];
    eval_dipole_pair_grad_hess9(r, ma, mb, eps, r_on, r_off, false, g9, H9);
    if(dt2_scale < 0.0)
    {
        for(int i = 0; i < 9; ++i)
            for(int j = 0; j < 9; ++j)
                H9[i][j] = -H9[i][j];
    }
    project_sym9x9_spd(H9);

    double gA[12], gB[12];
    double HAA[12][12], HBB[12][12], HAB[12][12];
    const double abs_dt2_scale = fabs(dt2_scale);
    pullback_dipole_to_abd_12(abs_dt2_scale,
                              da.xbar,
                              da.mbar,
                              db.xbar,
                              db.mbar,
                              g9,
                              H9,
                              a_fixed,
                              b_fixed,
                              gA,
                              gB,
                              HAA,
                              HBB,
                              HAB);
    if(dt2_scale < 0.0)
    {
        for(int c = 0; c < 12; ++c) { gA[c] = -gA[c]; gB[c] = -gB[c]; }
    }

    if(!a_fixed)
    {
        double* ag = affine_grad[pair.body_a].data();
#pragma unroll
        for(int c = 0; c < 12; ++c)
            atomicAdd(&ag[c], gA[c]);
        mag_sys_add12(pair.body_a * 12, gA);
        mag_hess_add144(pair.body_a, HAA);
    }

    if(!b_fixed)
    {
        double* bg = affine_grad[pair.body_b].data();
#pragma unroll
        for(int c = 0; c < 12; ++c)
            atomicAdd(&bg[c], gB[c]);
        mag_sys_add12(pair.body_b * 12, gB);
        mag_hess_add144(pair.body_b, HBB);
    }

    if(!a_fixed && !b_fixed && pair.body_pair_slot >= 0)
    {
        const int slot = pair.body_pair_slot;
        if(cross_bin != nullptr)
        {
#pragma unroll
            for(int i = 0; i < 12; ++i)
#pragma unroll
                for(int j = 0; j < 12; ++j)
                    binned_deposit(cross_bin + ((size_t)slot * 144 + i * 12 + j) * BINNED_K,
                                   HAB[i][j]);
        }
        else
        {
            double* dst = cross_hessian[slot].data();
#pragma unroll
            for(int j = 0; j < 12; ++j)
#pragma unroll
                for(int i = 0; i < 12; ++i)
                    atomicAdd(&dst[j * 12 + i], HAB[i][j]);
        }
    }
}

__global__ void _mag_crossbin_combine_k(Matrix12x12* cross_hessian, const double* cross_bin, int n_slots)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if(s >= n_slots)
        return;
    for(int i = 0; i < 12; ++i)
        for(int j = 0; j < 12; ++j)
            cross_hessian[s](i, j) =
                binned_combine(cross_bin + ((size_t)s * 144 + i * 12 + j) * BINNED_K);
}

static inline bool mag_strict_binned()
{
    static const bool v = (std::getenv("STIFF_SPMV_DET") != nullptr)
                       || (std::getenv("STIFF_DIAG_BINNED_GRAD") != nullptr);
    return v;
}

}  // namespace

void ABDSystem::init_magnetic_dipoles(ABDSimData&                               sim_data,
                                      const std::vector<MagneticSubDipoleHost>& host_dipoles,
                                      double                                    eps,
                                      double                                    r_on,
                                      double                                    r_off,
                                      double                                    initial_scale)
{
    m_host_mag_dipoles.clear();
    m_host_mag_pairs.clear();
    m_host_mag_body_pairs.clear();
    m_num_mag_dipoles    = 0;
    m_num_mag_pairs      = 0;
    m_num_mag_body_pairs = 0;
    m_mag_eps            = (eps > 0.0) ? eps : 1e-5;
    m_mag_r_on           = (r_on > 0.0) ? r_on : 0.0;
    m_mag_r_off          = (r_off > m_mag_r_on && r_off > 0.0) ? r_off : 0.0;
    m_mag_scale          = initial_scale;

    if(host_dipoles.empty())
        return;

    const int abd_count = static_cast<int>(sim_data.abd_fem_count_info().abd_body_num);
    if(abd_count <= 0)
        throw std::invalid_argument(
            "init_magnetic_dipoles: scene has no ABD bodies to attach magnetic dipoles to");

    std::vector<Vector12>         h_q(abd_count);
    std::vector<BodyBoundaryType> h_btype(abd_count);
    CUDA_SAFE_CALL(cudaMemcpy(
        h_q.data(), sim_data.device.body_id_to_q.data(), abd_count * sizeof(Vector12), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(
        h_btype.data(), sim_data.body_id_to_boundary_type().data(), abd_count * sizeof(BodyBoundaryType), cudaMemcpyDeviceToHost));

    // Convert initial world (position, moment) -> ABD material coordinates (xbar, mbar)
    m_host_mag_dipoles.reserve(host_dipoles.size());
    for(const auto& hd : host_dipoles)
    {
        if(hd.body_id < 0 || hd.body_id >= abd_count)
            throw std::invalid_argument(
                "init_magnetic_dipoles: body_id=" + std::to_string(hd.body_id)
                + " out of range [0, " + std::to_string(abd_count) + ")");

        const Vector12& q = h_q[hd.body_id];
        Eigen::Vector3d p(q(0), q(1), q(2));
        Eigen::Matrix3d A;
        A.row(0) = Eigen::Vector3d(q(3), q(4), q(5)).transpose();
        A.row(1) = Eigen::Vector3d(q(6), q(7), q(8)).transpose();
        A.row(2) = Eigen::Vector3d(q(9), q(10), q(11)).transpose();
        Eigen::Matrix3d A_inv = A.inverse();

        Eigen::Vector3d xw(hd.world_pos[0], hd.world_pos[1], hd.world_pos[2]);
        Eigen::Vector3d mw(hd.world_moment[0], hd.world_moment[1], hd.world_moment[2]);
        Eigen::Vector3d xb = A_inv * (xw - p);
        Eigen::Vector3d mb = A_inv * mw;

        MagneticSubDipoleGPU gd{};
        gd.body_id = hd.body_id;
        gd._pad    = 0;
        gd.xbar    = make_double3(xb.x(), xb.y(), xb.z());
        gd.mbar    = make_double3(mb.x(), mb.y(), mb.z());
        m_host_mag_dipoles.push_back(gd);
    }

    // Enumerate heterobody interaction pairs with canonical body_a < body_b.
    // Unique movable-movable body pairs share a single 12x12 cross-Hessian slot.
    std::map<std::pair<int, int>, int> body_pair_to_slot;
    const int nd = static_cast<int>(m_host_mag_dipoles.size());
    for(int i = 0; i < nd; ++i)
    {
        for(int j = i + 1; j < nd; ++j)
        {
            int ia = i, ib = j;
            int ba = m_host_mag_dipoles[i].body_id;
            int bb = m_host_mag_dipoles[j].body_id;
            if(ba == bb)
                continue;
            if(ba > bb)
            {
                std::swap(ia, ib);
                std::swap(ba, bb);
            }
            const bool a_fixed = (h_btype[ba] == BodyBoundaryType::Fixed);
            const bool b_fixed = (h_btype[bb] == BodyBoundaryType::Fixed);
            if(a_fixed && b_fixed)
                continue;

            int bp_slot = -1;
            if(!a_fixed && !b_fixed)
            {
                auto key = std::make_pair(ba, bb);
                auto it  = body_pair_to_slot.find(key);
                if(it == body_pair_to_slot.end())
                {
                    bp_slot = static_cast<int>(m_host_mag_body_pairs.size());
                    body_pair_to_slot[key] = bp_slot;
                    m_host_mag_body_pairs.push_back(MagneticBodyPairGPU{ba, bb});
                }
                else
                {
                    bp_slot = it->second;
                }
            }

            MagneticDipolePairGPU pair{};
            pair.idx_a          = ia;
            pair.idx_b          = ib;
            pair.body_a         = ba;
            pair.body_b         = bb;
            pair.body_pair_slot = bp_slot;
            pair._pad           = 0;
            m_host_mag_pairs.push_back(pair);
        }
    }

    m_num_mag_dipoles    = nd;
    m_num_mag_pairs      = static_cast<int>(m_host_mag_pairs.size());
    m_num_mag_body_pairs = static_cast<int>(m_host_mag_body_pairs.size());

    m_mag_dipoles.resize(m_num_mag_dipoles);
    m_mag_dipoles.view().copy_from(m_host_mag_dipoles.data());

    if(m_num_mag_pairs > 0)
    {
        m_mag_pairs.resize(m_num_mag_pairs);
        m_mag_pairs.view().copy_from(m_host_mag_pairs.data());
        m_mag_energy_per_pair.resize(m_num_mag_pairs);
    }
    if(m_num_mag_body_pairs > 0)
    {
        m_mag_body_pairs.resize(m_num_mag_body_pairs);
        m_mag_body_pairs.view().copy_from(m_host_mag_body_pairs.data());
        m_mag_cross_hessian.resize(m_num_mag_body_pairs);
    }

    m_d_mag_scale = static_cast<Float>(m_mag_scale);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    std::cout << "[ABDSystem] Initialized " << m_num_mag_dipoles
              << " magnetic sub-dipoles (" << m_num_mag_pairs
              << " heterobody pairs, " << m_num_mag_body_pairs
              << " movable-movable body pairs, eps=" << m_mag_eps
              << ", r_on=" << m_mag_r_on << ", r_off=" << m_mag_r_off
              << ", scale=" << m_mag_scale << ")" << std::endl;
}

void ABDSystem::set_magnetic_scale(double scale)
{
    if(!std::isfinite(scale))
        throw std::invalid_argument("set_magnetic_scale: scale must be finite");
    m_mag_scale = scale;
    Float s = static_cast<Float>(scale);
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        m_d_mag_scale.data(), &s, sizeof(Float), cudaMemcpyHostToDevice, cudaStreamPerThread));
}

Float ABDSystem::cal_abd_magnetic_energy(ABDSimData&  sim_data,
                                         bool         copy_to_host,
                                         cudaStream_t stream,
                                         Float*       direct_out)
{
    if(m_num_mag_pairs == 0)
    {
        if(direct_out != nullptr)
            CUDA_SAFE_CALL(cudaMemsetAsync(direct_out, 0, sizeof(Float), stream));
        return 0.0;
    }

    if(static_cast<int>(m_mag_energy_per_pair.size()) != m_num_mag_pairs)
        m_mag_energy_per_pair.resize(m_num_mag_pairs);

    const double dt2 = static_cast<double>(parms.dt) * static_cast<double>(parms.dt);
    const int    bs  = (m_num_mag_pairs <= 64) ? 32 : 128;
    const int    gs  = (m_num_mag_pairs + bs - 1) / bs;

    _cal_mag_energy_pairs_k<<<gs, bs, 0, stream>>>(
        m_mag_dipoles.data(),
        m_mag_pairs.data(),
        sim_data.device.body_id_to_q.data(),
        m_d_mag_scale.data(),
        dt2,
        m_mag_eps,
        m_mag_r_on,
        m_mag_r_off,
        m_num_mag_pairs,
        m_mag_energy_per_pair.data());

    if(direct_out != nullptr)
    {
        abd_reduce_sum_to_slot(m_mag_energy_per_pair.data(), m_num_mag_pairs, direct_out, stream);
        return 0.0;
    }

    muda::DeviceReduce().Sum(m_mag_energy_per_pair.data(), m_mag_energy.data(), m_num_mag_pairs);
    return copy_to_host ? Float(m_mag_energy) : 0.0;
}

void ABDSystem::_cal_abd_magnetic_gradient_and_hessian(ABDSimData& sim_data)
{
    if(m_num_mag_pairs == 0)
        return;

    const double dt2 = static_cast<double>(parms.dt) * static_cast<double>(parms.dt);
    const bool   use_binned_cross = mag_strict_binned() && (m_num_mag_body_pairs > 0);
    double*      cross_bin_ptr    = nullptr;

    if(m_num_mag_body_pairs > 0)
    {
        if(static_cast<int>(m_mag_cross_hessian.size()) != m_num_mag_body_pairs)
            m_mag_cross_hessian.resize(m_num_mag_body_pairs);
        CUDA_SAFE_CALL(cudaMemsetAsync(m_mag_cross_hessian.data(),
                                       0,
                                       static_cast<size_t>(m_num_mag_body_pairs) * sizeof(Matrix12x12),
                                       cudaStreamPerThread));
        if(use_binned_cross)
        {
            const size_t need = static_cast<size_t>(m_num_mag_body_pairs) * 144 * BINNED_K;
            if(m_mag_crossbin.size() < need)
                m_mag_crossbin.resize(need);
            CUDA_SAFE_CALL(cudaMemsetAsync(m_mag_crossbin.data(), 0, need * sizeof(double), cudaStreamPerThread));
            cross_bin_ptr = m_mag_crossbin.data();
        }
    }

    const int bs = (m_num_mag_pairs <= 64) ? 32 : 128;
    const int gs = (m_num_mag_pairs + bs - 1) / bs;

    _cal_mag_grad_hess_pairs_k<<<gs, bs, 0, cudaStreamPerThread>>>(
        m_mag_dipoles.data(),
        m_mag_pairs.data(),
        sim_data.device.body_id_to_q.data(),
        sim_data.body_id_to_boundary_type().data(),
        m_d_mag_scale.data(),
        dt2,
        m_mag_eps,
        m_mag_r_on,
        m_mag_r_off,
        m_num_mag_pairs,
        abd_gradient.data(),
        (m_num_mag_body_pairs > 0) ? m_mag_cross_hessian.data() : nullptr,
        cross_bin_ptr);

    if(use_binned_cross)
    {
        const int cbs = 64;
        const int cgs = (m_num_mag_body_pairs + cbs - 1) / cbs;
        _mag_crossbin_combine_k<<<cgs, cbs, 0, cudaStreamPerThread>>>(
            m_mag_cross_hessian.data(), m_mag_crossbin.data(), m_num_mag_body_pairs);
    }
}

double ABDSystem::compute_magnetic_wrench(ABDSimData& sim_data,
                                          int         body_id,
                                          double      out_force[3],
                                          double      out_torque[3]) const
{
    out_force[0] = out_force[1] = out_force[2] = 0.0;
    out_torque[0] = out_torque[1] = out_torque[2] = 0.0;
    if(m_num_mag_pairs == 0 || m_mag_scale == 0.0)
        return 0.0;

    const int abd_count = static_cast<int>(sim_data.abd_fem_count_info().abd_body_num);
    if(body_id < 0 || body_id >= abd_count)
        throw std::invalid_argument("compute_magnetic_wrench: invalid body_id");

    std::vector<Vector12> h_q(abd_count);
    CUDA_SAFE_CALL(cudaMemcpy(
        h_q.data(), sim_data.device.body_id_to_q.data(), abd_count * sizeof(Vector12), cudaMemcpyDeviceToHost));

    double total_U = 0.0;
    for(const auto& pair : m_host_mag_pairs)
    {
        const auto& da = m_host_mag_dipoles[pair.idx_a];
        const auto& db = m_host_mag_dipoles[pair.idx_b];

        double3 xa, ma, xb, mb;
        eval_abd_subdipole_pos_mom(h_q[pair.body_a].data(), da.xbar, da.mbar, xa, ma);
        eval_abd_subdipole_pos_mom(h_q[pair.body_b].data(), db.xbar, db.mbar, xb, mb);

        const double3 r = make_double3(xa.x - xb.x, xa.y - xb.y, xa.z - xb.z);
        total_U += m_mag_scale * eval_dipole_pair_energy(r, ma, mb, m_mag_eps, m_mag_r_on, m_mag_r_off);

        if(pair.body_a != body_id && pair.body_b != body_id)
            continue;

        double g9[9];
        eval_dipole_pair_grad9(r, ma, mb, m_mag_eps, m_mag_r_on, m_mag_r_off, g9);

        if(pair.body_a == body_id)
        {
            const double3 pA = make_double3(h_q[body_id](0), h_q[body_id](1), h_q[body_id](2));
            const double3 f  = make_double3(-m_mag_scale * g9[0], -m_mag_scale * g9[1], -m_mag_scale * g9[2]);
            const double3 B  = make_double3(-m_mag_scale * g9[3], -m_mag_scale * g9[4], -m_mag_scale * g9[5]);
            const double3 arm = make_double3(xa.x - pA.x, xa.y - pA.y, xa.z - pA.z);
            const double3 t1  = mag_cross3(arm, f);
            const double3 t2  = mag_cross3(ma, B);
            out_force[0]  += f.x;
            out_force[1]  += f.y;
            out_force[2]  += f.z;
            out_torque[0] += t1.x + t2.x;
            out_torque[1] += t1.y + t2.y;
            out_torque[2] += t1.z + t2.z;
        }
        else if(pair.body_b == body_id)
        {
            const double3 pB = make_double3(h_q[body_id](0), h_q[body_id](1), h_q[body_id](2));
            const double3 f  = make_double3(m_mag_scale * g9[0], m_mag_scale * g9[1], m_mag_scale * g9[2]);
            const double3 B  = make_double3(-m_mag_scale * g9[6], -m_mag_scale * g9[7], -m_mag_scale * g9[8]);
            const double3 arm = make_double3(xb.x - pB.x, xb.y - pB.y, xb.z - pB.z);
            const double3 t1  = mag_cross3(arm, f);
            const double3 t2  = mag_cross3(mb, B);
            out_force[0]  += f.x;
            out_force[1]  += f.y;
            out_force[2]  += f.z;
            out_torque[0] += t1.x + t2.x;
            out_torque[1] += t1.y + t2.y;
            out_torque[2] += t1.z + t2.z;
        }
    }
    return total_U;
}

}  // namespace gipc
