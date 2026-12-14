#pragma once
#include <linear_system/linear_system/i_preconditioner.h>

namespace gipc
{
class DiagPreconditioner : public GlobalPreconditioner
{
  public:
    DiagPreconditioner() = default;


  public:

    virtual void assemble(GIPCTripletMatrix& global_triplets) override;

    virtual void apply(muda::CDenseVectorView<gipc::Float> r,
                       muda::DenseVectorView<gipc::Float>  z) override;

    // [seg-fused dot] accumulate per-env r·z (all blocks, diag z) alongside the z-write.
    bool seg_dot_capable() const override { return true; }
    bool scalar_dot_capable() const override { return true; }
    bool graph_capturable() const override { return true; }
    bool prefix_capable() const override { return true; }   // block-local z_i = D_i^-1 r_i
    bool get_diag3_ptrs(const Matrix3x3*& inv_diag3, int& n_blocks) const override
    {
        inv_diag3 = m_diag3x3.data();
        n_blocks  = (int)m_diag3x3.size();
        return n_blocks > 0 && inv_diag3 != nullptr;
    }
    void arm_seg_dot(double* partials, const int* d2g, int ng, bool /*subtract_old*/ = false) override
    { m_sd_partials = partials; m_sd_d2g = d2g; m_sd_ng = ng; }
    void arm_scalar_dot(double* partials, bool /*subtract_old*/) override
    { m_sd_partials = partials; m_sd_d2g = nullptr; m_sd_ng = -1; }
    uint64_t graph_hash() const override
    {
        uint64_t h = 1469598103934665603ULL;
        h ^= (uint64_t)(uintptr_t)m_diag3x3.data(); h *= 1099511628211ULL;
        h ^= (uint64_t)m_diag3x3.size();            h *= 1099511628211ULL;
        return h;
    }

  private:
    muda::DeviceBuffer<gipc::Matrix3x3> m_diag3x3;
    double*    m_sd_partials = nullptr;   // [seg-fused dot] one-shot
    const int* m_sd_d2g      = nullptr;
    int        m_sd_ng       = 0;
};
}  // namespace gipc
