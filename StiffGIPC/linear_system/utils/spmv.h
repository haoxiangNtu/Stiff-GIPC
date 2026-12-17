#pragma once
#include <gipc/type_define.h>

#include <muda/ext/linear_system/dense_vector_view.h>

namespace gipc
{
class Spmv
{
  public:

    void warp_reduce_sym_spmv(Float                         a,
                              Eigen::Matrix3d*              triplet_values,
                              int*                          row_ids,
                              int*                          col_ids,
                              int                           triplet_count,
                              muda::CDenseVectorView<Float> x,
                              Float                         b,
                              muda::DenseVectorView<Float>  y,
                              // [multi-env S4] skip triplets whose row env is
                              // masked (null = no masking). row block -> group via
                              // s4_dof_to_group[row]; skip if !s4_active[group].
                              const int*                    s4_active = nullptr,
                              const int*                    s4_dof_to_group = nullptr,
                              int                           s4_ng = 0,
                              // [live-prefix PCG] >0: x/y hold only the first
                              // live_blocks 3x3 blocks. Triplets touching a block
                              // >= live_blocks contribute nothing (their values are
                              // exactly zero or they only feed dead rows) and never
                              // read x or write y past the prefix. 0 = no limit.
                              int                           live_blocks = 0);
    ~Spmv();

    // [seg-fused dot] when set (by seg_pcg's fast path), the spmv ALSO accumulates the per-env
    // dot x·(aAx) into `partials` (ng*SEG_DOT_PSTRIDE strided slots, block-hashed to spread
    // atomics; combined+rezeroed by the caller's combine kernel). Cleared after use.
    static constexpr int SEG_DOT_PSTRIDE = 256;
    void set_seg_dot_accum(double* partials, int ng)
    { m_seg_dot_partials = partials; m_seg_dot_ng = ng; }

  private:
    // [multi-env determinism 4.3] binned accumulator for y (BINNED_K bins per scalar DOF):
    // makes the matvec's row accumulation order-independent ⇒ deterministic. Grown lazily.
    double* m_ybin     = nullptr;
    size_t  m_ybin_cap = 0;
    double* m_seg_dot_partials = nullptr;   // [seg-fused dot] null = off
    int     m_seg_dot_ng       = 0;
    // [v0.9.3] Device-side triplet count for graph-invariant fixed-grid SpMV
    int*       m_d_triplet_count      = nullptr;
    const int* m_d_triplet_count_ext  = nullptr;
    int*       m_h_triplet_count      = nullptr;   // pinned host slot (4 bytes)
    int        m_fixed_grid           = 0;
    bool       m_use_dev_count        = false;

  public:
    void set_dev_triplet_count(int n_trip);
    void set_dev_triplet_count_ptr(const int* d_cnt, int n_trip_bound);
    void enable_dev_count(bool on) { m_use_dev_count = on; }
    bool dev_count_enabled() const { return m_use_dev_count; }
    int  fixed_grid() const { return m_fixed_grid; }
};
}  // namespace gipc
