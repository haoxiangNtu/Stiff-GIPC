#pragma once
#include <linear_system/linear_system/i_preconditioner.h>

namespace gipc
{
class ABDSystem;
class ABDSimData;
class ABDLinearSubsystem;
class ABDPreconditioner : public LocalPreconditioner
{
    using Base = LocalPreconditioner;
    ABDSystem&  m_abd;
    ABDSimData& m_sim_data;

  public:
    ABDPreconditioner(ABDLinearSubsystem& subsystem, ABDSystem& abd, ABDSimData& sim_data);
    virtual void assemble() override;
    virtual void assemble_overlap(cudaStream_t side_stream, cudaEvent_t fork_event) override;
    virtual void apply(muda::CDenseVectorView<Float> r, muda::DenseVectorView<Float> z) override;
    //const int preconditioner_id = 0;

    // [seg-fused dot] correction accumulation: r·(z_new − z_old) per body (z_old = the global
    // diag preconditioner's z, read before overwrite) → Σ equals r·z of the FINAL z.
    bool seg_dot_capable() const override { return true; }
    bool scalar_dot_capable() const override { return true; }
    bool graph_capturable() const override { return true; }
    void arm_seg_dot(double* partials, const int* d2g, int ng, bool subtract_old = true) override
    { m_sd_partials = partials; m_sd_d2g = d2g; m_sd_ng = ng; m_sd_subtract_old = subtract_old; }
    void arm_scalar_dot(double* partials, bool subtract_old) override
    { m_sd_partials = partials; m_sd_d2g = nullptr; m_sd_ng = -1; m_sd_subtract_old = subtract_old; }
    uint64_t graph_hash() const override;
    bool     get_small_abd_ptrs(int& n_bodies, const Matrix12x12*& inv_diag, const double*& coupled_inv) const override;

  private:
    double*    m_sd_partials     = nullptr;   // one-shot
    const int* m_sd_d2g          = nullptr;
    int        m_sd_ng           = 0;
    bool       m_sd_subtract_old = true;
};
}  // namespace gipc
