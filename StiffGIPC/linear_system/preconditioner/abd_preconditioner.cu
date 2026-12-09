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

uint64_t ABDPreconditioner::graph_hash() const
{
    uint64_t h = 1469598103934665603ULL;
    h ^= (uint64_t)m_sim_data.abd_fem_count_info().abd_body_num;           h *= 1099511628211ULL;
    h ^= (uint64_t)(uintptr_t)m_abd.abd_system_diag_preconditioner.data(); h *= 1099511628211ULL;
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
    auto abd_inv_diag = m_abd.abd_system_diag_preconditioner.view();

    ParallelFor()
        .kernel_name(__FUNCTION__)
        .apply(abd_body_count,
               [r = r.viewer().name("r"),
                z = z.viewer().name("z"),
                inv = abd_inv_diag.viewer().name("inv"),
                sd_p, sd_d2g, sd_ng, sd_subtract_old] __device__(int i) mutable
               {
                   using Vec12 = Eigen::Matrix<double, 12, 1>;
                   if(sd_p)
                   {
                       Vec12 rseg = r.segment<12>(i * 12).as_eigen();
                       Vec12 znew = inv(i) * rseg;
                       double c = 0.0;
                       if(sd_subtract_old)
                       {
                           Vec12 zold = z.segment<12>(i * 12).as_eigen();
                           c = (znew - zold).dot(rseg);
                       }
                       else
                       {
                           c = znew.dot(rseg);
                       }
                       z.segment<12>(i * 12).as_eigen() = znew;
                       if(sd_ng < 0)
                       {
                           if(c != 0.0)
                               atomicAdd(&sd_p[i & 255], c);
                       }
                       else
                       {
                           int g = sd_d2g ? sd_d2g[i * 4] : -1;
                           if(c != 0.0 && g >= 0 && g < sd_ng)
                               atomicAdd(&sd_p[(size_t)g * 256 + (i & 255)], c);
                       }
                       return;
                   }
                   z.segment<12>(i * 12).as_eigen() =
                       inv(i) * r.segment<12>(i * 12).as_eigen();
               });
}
}  // namespace gipc
