#pragma once
#include <gipc/type_define.h>
#include <muda/ext/linear_system.h>
#include <gipc/utils/json.h>
#include "linear_system/linear_system/global_matrix.h"
namespace muda
{
class LinearSystemContext;
}

namespace gipc
{
class GlobalLinearSystem;
class DiagonalSubsystem;
class LocalPreconditioner;
class GlobalPreconditioner;

class IPreconditioner
{
    friend class GlobalLinearSystem;
    friend class LocalPreconditioner;
    friend class GlobalPreconditioner;
    GlobalLinearSystem* m_system = nullptr;
  public:
    IPreconditioner() = default;

    virtual ~IPreconditioner();

    virtual Json as_json() const;

    // [seg-fused dot] optional: a capable preconditioner accumulates the per-env r·z alongside
    // its z-write (one-shot arm; the ABD local uses the read-old-z correction so the sum equals
    // r·z of the FINAL z). seg_pcg fuses only when the global AND all locals are capable.
    virtual bool seg_dot_capable() const { return false; }
    virtual void arm_seg_dot(double* /*partials*/, const int* /*d2g*/, int /*ng*/, bool /*subtract_old*/ = true) {}
    virtual bool scalar_dot_capable() const { return false; }
    virtual void arm_scalar_dot(double* /*partials*/, bool /*subtract_old*/) {}
    virtual uint64_t graph_hash() const { return 0ULL; }
    virtual bool get_small_abd_ptrs(int& n_bodies, const Matrix12x12*& inv_diag, const double*& coupled_inv) const { return false; }
    // [pcg-graph] whether apply() is CUDA-graph-capturable (no stream sync / alloc
    // inside). Conservative default false — MAS and unknown preconditioners keep
    // the PCG graph OFF (capture of a syncing apply throws
    // cudaErrorStreamCaptureUnsupported; caught by the v0.8.0 fresh-env sweep on
    // default-preconditioner case_26).
    virtual bool graph_capturable() const { return false; }
    // [live-prefix PCG] a GLOBAL preconditioner returns true iff apply() on a
    // leading prefix of r/z (size = 3 * k blocks) reads and writes only that prefix
    // and gives the same prefix values as a full-length apply. Locals are checked
    // by their subsystem's DOF range instead. Conservative default false.
    virtual bool prefix_capable() const { return false; }

  protected:
    muda::LinearSystemContext& ctx() const;
    GlobalLinearSystem*        system_ptr() const { return m_system; }

  private:
    void system(GlobalLinearSystem& system) { m_system = &system; }

    virtual void do_apply(muda::CDenseVectorView<Float> r,
                          muda::DenseVectorView<Float>  z) = 0;

    //virtual void do_assemble(muda::CBCOOMatrixView<Float, 3> hessian) = 0;
    virtual void do_assemble(GIPCTripletMatrix& global_triplets)      = 0;
};

class LocalPreconditioner : public IPreconditioner
{
    friend class GlobalLinearSystem;
    DiagonalSubsystem* m_subsystem;

  public:
    LocalPreconditioner(DiagonalSubsystem& subsystem);

    virtual ~LocalPreconditioner() = default;
    uint32_t* calculate_subsystem_bcoo_indices(int& number) const;
    int                             get_offset() const;
    Eigen::Matrix3d* system_bcoo_matrix() const;
    int* system_bcoo_rows() const;
    int* system_bcoo_cols() const;
    int                             preconditioner_id;
  protected:
    virtual void assemble(){};
    virtual void apply(muda::CDenseVectorView<Float> r, muda::DenseVectorView<Float> z) = 0;

  private:
    void do_apply(muda::CDenseVectorView<Float> r, muda::DenseVectorView<Float> z) override;
    void do_assemble(GIPCTripletMatrix& global_triplets) override;
    mutable muda::DeviceBuffer<int> m_indices_input;
    mutable muda::DeviceBuffer<int> m_flags;
    mutable muda::DeviceBuffer<int> m_indices_output;
    mutable muda::DeviceVar<int>    m_count;

    template <typename T>
    static void loose_resize(muda::DeviceBuffer<T>& buf, size_t new_size, Float reserve_ratio = 1.3)
    {
        if(buf.capacity() < new_size)
            buf.reserve(new_size * reserve_ratio);
        buf.resize(new_size);
    }
};

class GlobalPreconditioner : public IPreconditioner
{
    friend class GlobalLinearSystem;

  public:
    GlobalPreconditioner()          = default;
    virtual ~GlobalPreconditioner() = default;

  protected:
    //virtual void assemble(muda::CBCOOMatrixView<Float, 3> hessian) = 0;
    virtual void assemble(GIPCTripletMatrix& global_triplets)      = 0;
    virtual void apply(muda::CDenseVectorView<Float> r, muda::DenseVectorView<Float> z) = 0;

  private:
    void do_apply(muda::CDenseVectorView<Float> r, muda::DenseVectorView<Float> z) override;

    //virtual void do_assemble(muda::CBCOOMatrixView<Float, 3> hessian) override;
    virtual void do_assemble(GIPCTripletMatrix& global_triplets) override;
};
}  // namespace gipc
