#pragma once
#include <linear_system/linear_system/i_preconditioner.h>
class BHessian;
class MASPreconditioner;

namespace gipc
{
class FEMLinearSubsystem;

class MAS_Preconditioner : public LocalPreconditioner
{
    using Base = LocalPreconditioner;
    MASPreconditioner& MAS_Prec;
    // [MAS graph-capture] apply() is capture-safe since the symbol binds moved to
    // alloc time and the zeroing went cudaMemsetAsync (see MASPreconditioner.cu).
    // Synchronous diagnostics are gated by PCGSolver before capture. The
    // production apply path is capture-safe (symbol binds are hoisted and
    // zeroing is async).
    bool graph_capturable() const override { return true; }
    bool seg_dot_capable() const override;
    bool scalar_dot_capable() const override;
    void arm_seg_dot(double* partials, const int* d2g, int ng, bool subtract_old = true) override
    {
        m_scalar_partials = partials;
        m_sd_d2g          = d2g;
        m_sd_ng           = ng;
        m_sd_subtract_old = subtract_old;
    }
    void arm_scalar_dot(double* partials, bool subtract_old) override
    {
        m_scalar_partials = partials;
        m_sd_d2g          = nullptr;
        m_sd_ng           = -1;
        m_sd_subtract_old = subtract_old;
    }
    uint64_t graph_hash() const override;
    bool get_mas_coop_ptrs(CoopPcgDesc& out) const override;
    double*            masses;
    uint32_t*          cpNum;
    double*            m_scalar_partials = nullptr;
    const int*         m_sd_d2g          = nullptr;
    int                m_sd_ng           = -1;
    bool               m_sd_subtract_old = false;

  public:
    MAS_Preconditioner(FEMLinearSubsystem& subsystem, MASPreconditioner& mMAS, double* mMasses, uint32_t* mCpNum);
    virtual void assemble() override;
    virtual bool prepare_before_convert(cudaStream_t side_stream) override;
    virtual void apply(muda::CDenseVectorView<Float> r, muda::DenseVectorView<Float> z) override;
    //const int preconditioner_id = 1;
};
}  // namespace gipc
