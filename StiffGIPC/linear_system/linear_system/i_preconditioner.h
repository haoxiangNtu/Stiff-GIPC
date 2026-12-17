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

// [v0.9.3] Plain POD descriptor for single-kernel cooperative grid-group persistent PCG
// fusing RBK SpMV + x/r update + MAS (BuildR / Schwarz+clearCoarseR / CollectZ) + ABD + Diag3.
struct CoopPcgDesc
{
    int                    total_dofs       = 0;
    const Eigen::Matrix3d* vals             = nullptr;
    const int*             rows             = nullptr;
    const int*             cols             = nullptr;
    int                    n_trip           = 0;
    const int*             d_n_trip         = nullptr;
    int                    n_trip_bound     = 0;

    // Optional ABD local preconditioner slice [abd_dof_offset, abd_dof_offset + abd_bodies*12)
    int                    abd_dof_offset   = 0;
    int                    abd_bodies       = 0;
    const Matrix12x12*     abd_inv_diag     = nullptr;
    const double*          abd_coupled_inv  = nullptr;

    // Optional MAS local preconditioner slice [fem_dof_offset, fem_dof_offset + mas_total_nodes*3)
    int                    fem_dof_offset   = 0;
    int                    mas_total_nodes  = 0;
    int                    mas_total_map    = 0;
    int                    mas_total_clust  = 0;
    int                    mas_cluster_cap  = 0;
    int                    mas_levelnum     = 0;
    const void*            mas_pred         = nullptr;  // const __GEIGEN__::MasMatrixSymf*
    void*                  mas_mR           = nullptr;  // Eigen::Vector3f*
    void*                  mas_mZ           = nullptr;  // float3*
    const int*             mas_going_next   = nullptr;
    const int*             mas_prefix_orig  = nullptr;
    const unsigned int*    mas_fine_msk     = nullptr;
    const int*             mas_part_to_real = nullptr;
    const int*             mas_real_to_part = nullptr;
    const void*            mas_coarse_table = nullptr;  // const __GEIGEN__::itable*

    // Optional Global Diag3 fallback for any 3-DoF blocks not covered by ABD or MAS
    const Matrix3x3*       diag_inv3        = nullptr;
    int                    diag_blocks      = 0;
    bool                   has_diag_tail    = false;
};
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
    virtual bool get_diag3_ptrs(const Matrix3x3*& inv_diag3, int& n_blocks) const { return false; }
    virtual bool get_mas_coop_ptrs(CoopPcgDesc& out) const { return false; }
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
    virtual void assemble_overlap(cudaStream_t side_stream, cudaEvent_t fork_event)
    {
        (void)side_stream;
        (void)fork_event;
        assemble();
    }
    virtual bool prepare_before_convert(cudaStream_t side_stream)
    {
        (void)side_stream;
        return false;
    }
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
