#include <linear_system/preconditioner/fem_mas_preconditioner.h>
#include <linear_system/subsystem/fem_linear_subsystem.h>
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

void MAS_Preconditioner::assemble()
{
    double collision_num = *cpNum;
    gipc::Timer timer{"precomputing mas Preconditioner"};
    int         triplet_number  = 0;
    uint32_t*   indices = calculate_subsystem_bcoo_indices(triplet_number);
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
    double* partials  = m_scalar_partials;
    m_scalar_partials = nullptr;
    MAS_Prec.preconditioning((double3*)r.data(), (double3*)z.data(), partials);
}
}  // namespace gipc
