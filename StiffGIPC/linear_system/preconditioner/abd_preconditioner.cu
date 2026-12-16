#include <linear_system/preconditioner/abd_preconditioner.h>
#include <abd_system/abd_system.h>
#include <linear_system/subsystem/abd_linear_subsystem.h>

namespace gipc
{
ABDPreconditioner::ABDPreconditioner(ABDLinearSubsystem& subsystem, ABDSystem& abd, ABDSimData& sim_data)
    : Base(subsystem)
    , m_abd(abd)
    , m_sim_data(sim_data)
{
    preconditioner_id = 0;
}

void ABDPreconditioner::assemble()
{
    m_abd._cal_abd_system_preconditioner(m_sim_data);
}

void ABDPreconditioner::assemble_overlap(cudaStream_t side_stream, cudaEvent_t fork_event)
{
    m_abd._cal_abd_system_preconditioner(m_sim_data, side_stream, fork_event);
}

static __global__ void _apply_abd_coupled_inv_k(const double* __restrict__ r,
                                                double* __restrict__       z,
                                                const double* __restrict__ P_inv,
                                                int                        D,
                                                double* __restrict__       sd_p,
                                                const int* __restrict__    sd_d2g,
                                                int                        sd_ng,
                                                bool                       sd_subtract_old)
{
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    if(row >= D)
        return;
    const double* rp  = P_inv + (size_t)row * D;
    double        sum = 0.0;
    for(int j = lane; j < D; j += 32)
        sum = fma(rp[j], r[j], sum);
#pragma unroll
    for(int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if(lane == 0)
    {
        if(sd_p)
        {
            const double rv = r[row];
            const double dz = sd_subtract_old ? (sum - z[row]) : sum;
            z[row]          = sum;
            const double c  = rv * dz;
            if(c != 0.0)
            {
                if(sd_ng < 0)
                    atomicAdd(&sd_p[row & 255], c);
                else
                {
                    const int g = sd_d2g ? sd_d2g[row / 3] : -1;
                    if(g >= 0 && g < sd_ng)
                        atomicAdd(&sd_p[(size_t)g * 256 + ((row / 12) & 255)], c);
                }
            }
        }
        else
        {
            z[row] = sum;
        }
    }
}

// [v0.9.3] 12-thread-per-body block-diagonal 12x12 ABD preconditioner apply.
// Replaces 1-thread-per-body (144 serial FMAs/thread, 9.44 us on 36 bodies) with
// 12 parallel row-threads per body (12 FMAs/thread -> ~1.8 us, 5x faster).
static __global__ void _apply_abd_diag_12t_k(const double* __restrict__      r,
                                             double* __restrict__            z,
                                             const Matrix12x12* __restrict__ inv,
                                             int                             n_bodies,
                                             double* __restrict__            sd_p,
                                             const int* __restrict__         sd_d2g,
                                             int                             sd_ng,
                                             bool                            sd_subtract_old)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n   = n_bodies * 12;
    if(tid >= n)
        return;
    const int     b    = tid / 12;
    const int     row  = tid - b * 12;
    const double* M    = inv[b].data();  // Eigen Matrix12x12 is column-major: M[c*12 + row]
    const double* rseg = r + b * 12;
    double        sum  = 0.0;
#pragma unroll
    for(int c = 0; c < 12; ++c)
        sum = fma(M[c * 12 + row], rseg[c], sum);
    if(sd_p)
    {
        const double rv = rseg[row];
        const double dz = sd_subtract_old ? (sum - z[tid]) : sum;
        z[tid]          = sum;
        const double c  = rv * dz;
        if(c != 0.0)
        {
            if(sd_ng < 0)
                atomicAdd(&sd_p[b & 255], c);
            else
            {
                const int g = sd_d2g ? sd_d2g[b * 4] : -1;
                if(g >= 0 && g < sd_ng)
                    atomicAdd(&sd_p[(size_t)g * 256 + (b & 255)], c);
            }
        }
    }
    else
    {
        z[tid] = sum;
    }
}

bool ABDPreconditioner::get_small_abd_ptrs(int&                 n_bodies,
                                           const Matrix12x12*&  inv_diag,
                                           const double*&       coupled_inv) const
{
    n_bodies = (int)m_sim_data.abd_fem_count_info().abd_body_num;
    if(n_bodies < 1 || n_bodies > 64)
        return false;
    if(m_abd.m_abd_coupled_active && m_abd.m_abd_coupled_dim == n_bodies * 12)
    {
        inv_diag    = nullptr;
        coupled_inv = m_abd.m_abd_coupled_inv.data();
        return true;
    }
    inv_diag    = m_abd.abd_system_diag_preconditioner.data();
    coupled_inv = nullptr;
    return inv_diag != nullptr;
}

uint64_t ABDPreconditioner::graph_hash() const
{
    uint64_t h = 1469598103934665603ULL;
    h ^= (uint64_t)m_sim_data.abd_fem_count_info().abd_body_num;           h *= 1099511628211ULL;
    h ^= (uint64_t)(uintptr_t)m_abd.abd_system_diag_preconditioner.data(); h *= 1099511628211ULL;
    h ^= (uint64_t)(m_abd.m_abd_coupled_active ? 1ULL : 0ULL);             h *= 1099511628211ULL;
    h ^= (uint64_t)m_abd.m_abd_coupled_dim;                                h *= 1099511628211ULL;
    if(m_abd.m_abd_coupled_active)
    {
        h ^= (uint64_t)(uintptr_t)m_abd.m_abd_coupled_inv.data();          h *= 1099511628211ULL;
    }
    return h;
}

void ABDPreconditioner::apply(muda::CDenseVectorView<Float> r,
                              muda::DenseVectorView<Float>  z)
{
    using namespace muda;

    auto abd_body_count = m_sim_data.abd_fem_count_info().abd_body_num;
    double*    sd_p            = m_sd_partials;
    const int* sd_d2g          = m_sd_d2g;
    int        sd_ng           = m_sd_ng;
    bool       sd_subtract_old = m_sd_subtract_old;
    m_sd_partials              = nullptr;
    if(abd_body_count < 1)
        return;
    if(m_abd.m_abd_coupled_active && m_abd.m_abd_coupled_dim == (int)abd_body_count * 12)
    {
        const int D = m_abd.m_abd_coupled_dim;
        _apply_abd_coupled_inv_k<<<D, 32, 0, cudaStreamPerThread>>>(
            r.data(),
            z.data(),
            m_abd.m_abd_coupled_inv.data(),
            D,
            sd_p,
            sd_d2g,
            sd_ng,
            sd_subtract_old);
        return;
    }
    const int n_dofs = (int)abd_body_count * 12;
    const int grid   = (n_dofs + 255) / 256;
    _apply_abd_diag_12t_k<<<grid, 256, 0, cudaStreamPerThread>>>(
        r.data(),
        z.data(),
        m_abd.abd_system_diag_preconditioner.data(),
        (int)abd_body_count,
        sd_p,
        sd_d2g,
        sd_ng,
        sd_subtract_old);
}
}  // namespace gipc
