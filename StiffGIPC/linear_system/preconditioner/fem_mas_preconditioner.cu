#include <linear_system/preconditioner/fem_mas_preconditioner.h>
#include <linear_system/subsystem/fem_linear_subsystem.h>
#include <linear_system/linear_system/global_linear_system.h>
#include <gipc/utils/timer.h>
#include <cstdlib>
namespace gipc
{
MAS_Preconditioner::MAS_Preconditioner(FEMLinearSubsystem& subsystem,
                                       MASPreconditioner&  mMAS,
                                       double*             mMasses,
                                       uint32_t*           mCpNum)
    : Base(subsystem)
    , MAS_Prec(mMAS)
    , masses(mMasses)
    , cpNum(mCpNum)
{
    preconditioner_id = 1;
}

bool MAS_Preconditioner::seg_dot_capable() const
{
    return scalar_dot_capable();
}

bool MAS_Preconditioner::scalar_dot_capable() const
{
    const char* fuseEnv = std::getenv("STIFF_MAS_FUSE");
    const bool  fuse    = !fuseEnv || !fuseEnv[0] || fuseEnv[0] != '0';
    return fuse
        && !std::getenv("STIFF_SPMV_DET")
        && !std::getenv("STIFF_DIAG_BINNED_GRAD")
        && !std::getenv("STIFF_NO_MAS_DIRECT")
        && !std::getenv("STIFF_MAS_FUSE_VALIDATE")
        && !std::getenv("STIFF_MAS_DUMP");
}

uint64_t MAS_Preconditioner::graph_hash() const
{
    return MAS_Prec.graph_hash();
}

bool MAS_Preconditioner::get_mas_coop_ptrs(CoopPcgDesc& out) const
{
    if(!scalar_dot_capable())
        return false;
    auto p = MAS_Prec.get_coop_pointers();
    if(p.totalNodes < 1 || p.totalMapNodes < 1 || p.totalNumberClusters < 16
       || (p.totalNumberClusters % 16) != 0 || p.levelnum < 1
       || static_cast<size_t>(p.totalNumberClusters) > static_cast<size_t>(p.clusterCap) * static_cast<size_t>(p.levelnum)
       || !p.precondMatMas || !p.multiLevelR || !p.multiLevelZ
       || !p.goingNext || !p.prefixOriginal || !p.fineConnectMask
       || !p.partId_map_real || !p.real_map_partId || !p.coarseTable)
        return false;
    out.fem_dof_offset   = get_offset() * 3;
    out.mas_total_nodes  = p.totalNodes;
    out.mas_total_map    = p.totalMapNodes;
    out.mas_total_clust  = p.totalNumberClusters;
    out.mas_cluster_cap  = p.clusterCap;
    out.mas_levelnum     = p.levelnum;
    out.mas_pred         = p.precondMatMas;
    out.mas_mR           = p.multiLevelR;
    out.mas_mZ           = p.multiLevelZ;
    out.mas_going_next   = p.goingNext;
    out.mas_prefix_orig  = p.prefixOriginal;
    out.mas_fine_msk     = p.fineConnectMask;
    out.mas_part_to_real = p.partId_map_real;
    out.mas_real_to_part = p.real_map_partId;
    out.mas_coarse_table = p.coarseTable;
    return true;
}

bool MAS_Preconditioner::prepare_before_convert(cudaStream_t side_stream)
{
    const GlobalLinearSystem* sys = system_ptr();
    if(sys && sys->m_s4_active && sys->m_s4_ng > 1)
        return false;
    return MAS_Prec.prepareReorderAsync(static_cast<int>(*cpNum), side_stream);
}

void MAS_Preconditioner::assemble()
{
    const GlobalLinearSystem* sys = system_ptr();
    const int n_blocks = MAS_Prec.get_coop_pointers().totalNodes;
    if(n_blocks <= 0)
        return;  // Pure-ABD or empty FEM subsystem
    if(sys && sys->gipc_global_triplet && sys->gipc_global_triplet->m_dev_bcoo_counts_valid
       && sys->gipc_global_triplet->d_unique_key_number)
    {
        gipc::Timer timer{"precomputing mas Preconditioner"};
        MAS_Prec.set_active_env_mask(sys->m_s4_active, sys->m_s4_ng);
        const int  off     = get_offset();
        const int* d_start = (off > 0) ? sys->gipc_global_triplet->d_fem_bcoo_start : nullptr;
        MAS_Prec.setPreconditioner_bcoo_dev(system_bcoo_matrix(),
                                            system_bcoo_rows(),
                                            system_bcoo_cols(),
                                            d_start,
                                            sys->gipc_global_triplet->d_unique_key_number,
                                            off,
                                            sys->gipc_global_triplet->m_raw_triplet_length,
                                            static_cast<int>(*cpNum));
        return;
    }
    int       triplet_number = 0;
    uint32_t* indices        = calculate_subsystem_bcoo_indices(triplet_number);
    if(triplet_number <= 0)
        return;  // Pure-ABD or empty FEM subsystem
    double collision_num = *cpNum;
    gipc::Timer timer{"precomputing mas Preconditioner"};
    MAS_Prec.set_active_env_mask(sys ? sys->m_s4_active : nullptr, sys ? sys->m_s4_ng : 0);
    MAS_Prec.setPreconditioner_bcoo(system_bcoo_matrix(),
                                    system_bcoo_rows(),
                                    system_bcoo_cols(),
                                    indices,
                                    get_offset(),
                                    triplet_number,
                                    collision_num);
}

void MAS_Preconditioner::apply(muda::CDenseVectorView<Float> r,
                              muda::DenseVectorView<Float>  z)
{
    double*    partials     = m_scalar_partials;
    const int* d2g          = m_sd_d2g ? (m_sd_d2g + get_offset()) : nullptr;
    int        ng           = m_sd_ng;
    bool       subtract_old = m_sd_subtract_old;
    m_scalar_partials       = nullptr;
    m_sd_d2g                = nullptr;
    m_sd_ng                 = -1;
    m_sd_subtract_old       = false;
    MAS_Prec.preconditioning((double3*)r.data(), (double3*)z.data(), partials, d2g, ng, subtract_old);
}
}  // namespace gipc
