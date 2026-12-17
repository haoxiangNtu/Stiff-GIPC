#include <linear_system/utils/spmv.h>
#include <linear_system/utils/binned_reduce.cuh>
#include <muda/launch/launch.h>
#include <cub/warp/warp_reduce.cuh>

namespace gipc
{

// [v0.9.3] Fixed-grid warp-contiguous grid-stride symmetric BCOO SpMV reading
// triplet count from device memory (*d_triplet_count). Keeping gridDim.x constant
// across Newton steps eliminates CUDA Graph recaptures when contact count varies.
// Register-only interleaved warp head-segmented reduction (zero shared memory;
// inspired by Apache-2.0 libuipc PR #516 spmv_segmented_sum).
static __device__ __forceinline__ void _spmv_warp_seg_sum3(
    double& vx, double& vy, double& vz, int is_head, int lane_id)
{
    const unsigned int head_mask = __ballot_sync(0xffffffffu, is_head != 0);
    const unsigned int next_mask = head_mask & (~((1u << (lane_id + 1)) - 1u));
    const int          last_lane = next_mask ? (__ffs(next_mask) - 2) : 31;
#pragma unroll
    for(int off = 1; off < 32; off <<= 1)
    {
        const double ox = __shfl_down_sync(0xffffffffu, vx, off);
        const double oy = __shfl_down_sync(0xffffffffu, vy, off);
        const double oz = __shfl_down_sync(0xffffffffu, vz, off);
        if(lane_id + off <= last_lane)
        {
            vx += ox;
            vy += oy;
            vz += oz;
        }
    }
}

static __global__ void _spmv_sym_fast_devcount_k(double                         a,
                                                 const Eigen::Matrix3d* __restrict__ Mats3,
                                                 const int* __restrict__        rows,
                                                 const int* __restrict__        cols,
                                                 const int* __restrict__        d_triplet_count,
                                                 const double* __restrict__     x,
                                                 double* __restrict__           y,
                                                 double* __restrict__           seg_dot,
                                                 int                            seg_ng)
{
    const int tc      = *d_triplet_count;
    const int lane_id = threadIdx.x & 31;
    const int stride  = gridDim.x * 256;
    const bool unit_a = (a == 1.0);
    double     dot_acc = 0.0;

    for(int base = blockIdx.x * 256; base < tc; base += stride)
    {
        if((base + (threadIdx.x & ~31)) >= tc)
            break;
        const int  idx   = base + threadIdx.x;
        const bool valid = (idx < tc);

        int    i      = -1;
        int    prev_i = -1;
        double vx = 0.0, vy = 0.0, vz = 0.0;

        if(valid)
        {
            i = rows[idx];
            const int j = cols[idx];
            if(idx > 0)
                prev_i = rows[idx - 1];

            const Eigen::Matrix3d M = Mats3[idx];
            const double xj0 = x[j * 3 + 0];
            const double xj1 = x[j * 3 + 1];
            const double xj2 = x[j * 3 + 2];
            vx = M(0, 0) * xj0 + M(0, 1) * xj1 + M(0, 2) * xj2;
            vy = M(1, 0) * xj0 + M(1, 1) * xj1 + M(1, 2) * xj2;
            vz = M(2, 0) * xj0 + M(2, 1) * xj1 + M(2, 2) * xj2;

            if(i != j)
            {
                const double xi0 = x[i * 3 + 0];
                const double xi1 = x[i * 3 + 1];
                const double xi2 = x[i * 3 + 2];
                double lx = M(0, 0) * xi0 + M(1, 0) * xi1 + M(2, 0) * xi2;
                double ly = M(0, 1) * xi0 + M(1, 1) * xi1 + M(2, 1) * xi2;
                double lz = M(0, 2) * xi0 + M(1, 2) * xi1 + M(2, 2) * xi2;
                if(!unit_a) { lx *= a; ly *= a; lz *= a; }
                atomicAdd(&y[j * 3 + 0], lx);
                atomicAdd(&y[j * 3 + 1], ly);
                atomicAdd(&y[j * 3 + 2], lz);
                if(seg_dot)
                {
                    const double d = xi0 * vx + xi1 * vy + xi2 * vz;
                    dot_acc += unit_a ? (2.0 * d) : (2.0 * a * d);
                }
            }
            else if(seg_dot)
            {
                const double d = xj0 * vx + xj1 * vy + xj2 * vz;
                dot_acc += unit_a ? d : (a * d);
            }
        }

        const int is_head = (!valid || lane_id == 0 || prev_i != i) ? 1 : 0;
        _spmv_warp_seg_sum3(vx, vy, vz, is_head, lane_id);

        if(valid && is_head)
        {
            if(!unit_a) { vx *= a; vy *= a; vz *= a; }
            atomicAdd(&y[i * 3 + 0], vx);
            atomicAdd(&y[i * 3 + 1], vy);
            atomicAdd(&y[i * 3 + 2], vz);
        }
    }

    // Single warp-reduced atomicAdd per warp (fixes 256-way FP64 atomicAdd contention!)
    if(seg_dot && seg_ng < 0)
    {
#pragma unroll
        for(int off = 16; off > 0; off >>= 1)
            dot_acc += __shfl_down_sync(0xffffffffu, dot_acc, off);
        if(lane_id == 0 && dot_acc != 0.0)
            atomicAdd(&seg_dot[blockIdx.x & 255], dot_acc);
    }
}

Spmv::~Spmv()
{
    if(m_ybin)
        cudaFree(m_ybin);
    if(m_d_triplet_count)
        cudaFree(m_d_triplet_count);
    if(m_h_triplet_count)
        cudaFreeHost(m_h_triplet_count);
}

void Spmv::set_dev_triplet_count(int n_trip)
{
    static int s_max_grid = 0;
    if(!m_d_triplet_count)
    {
        cudaMalloc((void**)&m_d_triplet_count, sizeof(int));
        cudaHostAlloc((void**)&m_h_triplet_count, sizeof(int), cudaHostAllocDefault);
        int dev = 0, num_sms = 78;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        s_max_grid = num_sms * 16;
        if(s_max_grid < 256) s_max_grid = 256;
        if(s_max_grid > 2048) s_max_grid = 2048;
    }
    // Monotone coarse bucket {16, 64, 192, 512, 1024, max_grid}: saturates HBM3 bandwidth
    // on large meshes (M3/E24) while keeping 100% WHILE-graph cache hit across frames.
    const int need = (n_trip + 255) / 256;
    int bucket = (need <= 16) ? 16
               : (need <= 64) ? 64
               : (need <= 192) ? 192
               : (need <= 512) ? 512
               : (need <= 1024) ? 1024 : s_max_grid;
    if(bucket > s_max_grid) bucket = s_max_grid;
    if(bucket > m_fixed_grid)
        m_fixed_grid = bucket;
    *m_h_triplet_count    = n_trip;
    m_d_triplet_count_ext = nullptr;
    cudaMemcpyAsync(m_d_triplet_count, m_h_triplet_count, sizeof(int),
                    cudaMemcpyHostToDevice, cudaStreamPerThread);
}

void Spmv::set_dev_triplet_count_ptr(const int* d_cnt, int n_trip_bound)
{
    static int s_max_grid = 0;
    if(s_max_grid <= 0)
    {
        int dev = 0, num_sms = 78;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        s_max_grid = num_sms * 16;
        if(s_max_grid < 256) s_max_grid = 256;
        if(s_max_grid > 2048) s_max_grid = 2048;
    }
    const int need = (n_trip_bound + 255) / 256;
    int bucket = (need <= 16) ? 16
               : (need <= 64) ? 64
               : (need <= 192) ? 192
               : (need <= 512) ? 512
               : (need <= 1024) ? 1024 : s_max_grid;
    if(bucket > s_max_grid) bucket = s_max_grid;
    if(bucket > m_fixed_grid)
        m_fixed_grid = bucket;
    m_d_triplet_count_ext = d_cnt;
}

void Spmv::warp_reduce_sym_spmv(Float                         a,
                                Eigen::Matrix3d*              triplet_values,
                                int*                          row_ids,
                                int*                          col_ids,
                                int                           triplet_count,
                                muda::CDenseVectorView<Float> x,
                                Float                         b,
                                muda::DenseVectorView<Float>  y,
                                const int*                    s4_active,
                                const int*                    s4_dof_to_group,
                                int                           s4_ng,
                                int                           live_blocks)

{
    using namespace muda;
    constexpr int N = 3;
    using T         = Float;

    if(b != 0)
    {
        muda::ParallelFor()
            .kernel_name(__FUNCTION__)
            .apply(y.size(),
                   [b = b, y = y.viewer().name("y")] __device__(int i) mutable
                   { y(i) = b * y(i); });
    }
    else
    {
        muda::BufferLaunch().fill<Float>(y.buffer_view(), 0);
    }

    // [perf/fast-spmv] merged/isolated (STIFF_FAST_GRAD) don't need the binned order-free y:
    // accumulate straight into y with atomicAdd — skips the ybin memset (~8MB/call: THE dominant
    // memset load) and the combine pass. strict (no FAST_GRAD / SPMV_DET set) keeps the binned path.
    static int s_fast = -1;
    if(s_fast < 0)
        s_fast = getenv("STIFF_SPMV_DET") ? 0 : 1;   // [det-gating] ybin(order-free y) = strict-only
    const bool fast = (s_fast == 1);

    // [multi-env determinism 4.3] grow + zero the binned y accumulator. The matvec deposits
    // the a*A*x contributions here (order-independent) and we combine into y afterwards, so
    // the result is bit-identical regardless of atomic/thread order.
    if(!fast)
    {
        size_t need = (size_t)y.size() * BINNED_K;
        if(need > m_ybin_cap)
        {
            if(m_ybin)
                cudaFree(m_ybin);
            cudaMalloc((void**)&m_ybin, need * sizeof(double));
            m_ybin_cap = need;
            cudaMemset(m_ybin, 0, need * sizeof(double));   // once at (re)alloc
        }
        // [strict-perf] NO per-call memset: the combine kernel re-zeroes each bin after reading it
        // (read-then-zero == memset-before-next-deposit; ybin is spmv-private) — removes the ~8MB
        // memset EVERY spmv (the dominant memset load). Bit-identical by construction.
    }

    constexpr int          warp_size = 32;
    constexpr unsigned int warp_mask = ~0u;
    constexpr int          block_dim = 256;
    int block_count = (triplet_count + block_dim - 1) / block_dim;

    // [env-det] when set, deposit each row contribution per-entry (fully order-free) instead of
    // warp-segmented-reducing first — the warp reduce sums in lane order, which differs cross-env
    // for mirror rows at different global triplet positions (the last 1-ULP cross-env seed).
    bool det = (getenv("STIFF_SPMV_DET") != nullptr);

    // [seg-fused dot] one-shot accumulator pointer (consumed per call; seg_pcg re-sets each iter).
    double* seg_dot = m_seg_dot_partials;
    int     seg_ng  = m_seg_dot_ng;
    m_seg_dot_partials = nullptr;

    const int* d_tc = m_d_triplet_count_ext ? m_d_triplet_count_ext : m_d_triplet_count;
    // [v0.9.3] Graph-invariant fixed-grid path when single-world fast non-det mode is active
    if(m_use_dev_count && fast && !det && !s4_active && live_blocks == 0 && d_tc)
    {
        _spmv_sym_fast_devcount_k<<<m_fixed_grid, 256, 0, cudaStreamPerThread>>>(
            a, triplet_values, row_ids, col_ids, d_tc,
            x.data(), y.data(), seg_dot, seg_ng);
        return;
    }

    muda::Launch(block_count, block_dim)
        .kernel_name(__FUNCTION__)
        .apply(
            [a     = a,
             Mats3 = triplet_values,
             rows  = row_ids,
             cols  = col_ids,
             triplet_count,
             x = x.viewer().name("x"),
             b = b,
             det = det,
             fast = fast,
             seg_dot, seg_ng,
             s4_active, s4_dof_to_group, s4_ng,
             live_blocks,
             ybin = m_ybin,
             y = y.viewer().name("y")] __device__() mutable
            {
                using WarpReduceFloat = cub::WarpReduce<Float, warp_size>;
                auto global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
                if(global_thread_id >= triplet_count)
                    return;
                // [multi-env S4] skip triplets whose row env is masked. y[masked]
                // stays 0 (pre-zeroed when b==0) and masked p is 0 -> result
                // identical, compute saved. Row/col same env after P1.
                if(s4_active)
                {
                    int rg = s4_dof_to_group[rows[global_thread_id]];
                    if(rg >= 0 && rg < s4_ng && s4_active[rg] == 0)
                        return;
                }
                auto thread_id_in_block = threadIdx.x;
                auto warp_id            = thread_id_in_block / warp_size;
                auto lane_id            = thread_id_in_block & (warp_size - 1);

                __shared__ WarpReduceFloat::TempStorage temp_storage_float[block_dim / warp_size];

                int     prev_i = -1;
                int     i      = -1;
                char    flags;
                Vector3 vec;
                double  dotc = 0.0;   // [seg-fused dot] this triplet's contribution to x·(aAx)

                // set the previous row index
                if(global_thread_id > 0)
                {
                    //auto prev_triplet = A(global_thread_id - 1);
                    prev_i = rows[global_thread_id - 1];
                }


                // [live-prefix PCG] a triplet whose row or column block lies past the live
                // prefix contributes nothing: a dead row's y is not part of the solve, and a
                // live-row/dead-column block multiplies x_dead = 0 (its value is exactly zero
                // as well). The thread still joins the warp-segmented reduce below so every
                // live row keeps exactly the lane/segment layout of the full-length SpMV.
                bool dead = false;
                {
                    //auto Triplet = Mats3[];
                    i                = rows[global_thread_id];
                    auto j           = cols[global_thread_id];
                    dead = live_blocks > 0 && (i >= live_blocks || j >= live_blocks);
                    auto block_value = Mats3[global_thread_id];
                    if(dead)
                        vec.setZero();
                    else
                        vec = block_value * x.segment<N>(j * N).as_eigen();

                    //flags.is_valid = 1;

                    if(i != j && !dead)  // process lower triangle
                    {
                        Vector3 vec_ = a * block_value.transpose()
                                       * x.segment<N>(i * N).as_eigen();

                        if(fast)
                        {
                            atomicAdd(&y(j * N + 0), vec_(0));
                            atomicAdd(&y(j * N + 1), vec_(1));
                            atomicAdd(&y(j * N + 2), vec_(2));
                        }
                        else
                        {
                        // [4.3] deterministic deposit instead of y.atomic_add(vec_)
                        binned_deposit(ybin + (size_t)(j * N + 0) * BINNED_K, vec_(0));
                        binned_deposit(ybin + (size_t)(j * N + 1) * BINNED_K, vec_(1));
                        binned_deposit(ybin + (size_t)(j * N + 2) * BINNED_K, vec_(2));
                        }
                        // [seg-fused dot] x_row·(a·block·x_col) + x_col·(a·blockᵀ·x_row).
                        // NOTE: segments re-materialized INLINE (never store the muda segment
                        // proxy in an auto/eval temporary — dangling Map ⇒ 0x0 writes).
                        if(seg_dot)
                            dotc = a * x.segment<N>(i * N).as_eigen().dot(vec)
                                   + x.segment<N>(j * N).as_eigen().dot(vec_);
                    }
                    else if(seg_dot && !dead)   // i==j: x_row == x_col
                        dotc = a * x.segment<N>(j * N).as_eigen().dot(vec);
                }

                // [seg-fused dot] block-hashed strided partials keep the per-env atomics cool
                // (ng*PSTRIDE slots; seg_ng < 0 = global scalar 256-slot partials for scalar PCG);
                // the caller's combine kernel sums + re-zeroes them.
                if(seg_dot && dotc != 0.0)
                {
                    if(seg_ng < 0)
                    {
                        atomicAdd(&seg_dot[blockIdx.x & 255], dotc);
                    }
                    else
                    {
                        int g = s4_dof_to_group ? s4_dof_to_group[i] : 0;
                        if(g >= 0 && g < seg_ng)
                            atomicAdd(&seg_dot[(size_t)g * 256 + (blockIdx.x & 255)], dotc);
                    }
                }

                if(det)
                {
                    if(dead)
                        return;   // [live-prefix PCG] nothing to deposit (det path has no warp reduce)
                    // [env-det] per-entry deposit (no warp reduce) ⇒ fully order-free ⇒ the row
                    // contribution is bit-identical regardless of warp/triplet layout ⇒ cross-env mirror.
                    Vector3 result = a * vec;
                    binned_deposit(ybin + (size_t)(i * N + 0) * BINNED_K, result(0));
                    binned_deposit(ybin + (size_t)(i * N + 1) * BINNED_K, result(1));
                    binned_deposit(ybin + (size_t)(i * N + 2) * BINNED_K, result(2));
                }
                else
                {
                if((lane_id == 0) || (prev_i != i))
                {
                    flags = 1;
                }
                else
                {
                    flags = 0;
                }

                vec.x() = WarpReduceFloat(temp_storage_float[warp_id])
                              .HeadSegmentedReduce(vec.x(),
                                                   flags,
                                                   [](Float a, Float b)
                                                   { return a + b; });

                vec.y() = WarpReduceFloat(temp_storage_float[warp_id])
                              .HeadSegmentedReduce(vec.y(),
                                                   flags,
                                                   [](Float a, Float b)
                                                   { return a + b; });

                vec.z() = WarpReduceFloat(temp_storage_float[warp_id])
                              .HeadSegmentedReduce(vec.z(),
                                                   flags,
                                                   [](Float a, Float b)
                                                   { return a + b; });
                // ----------------------------------- warp reduce -----------------------------------------------


                if(flags && !(live_blocks > 0 && i >= live_blocks))
                {
                    Vector3 result = a * vec;
                    if(fast)
                    {   // [perf/fast-spmv] straight atomic accumulate (no binned round-trip)
                        atomicAdd(&y(i * N + 0), result(0));
                        atomicAdd(&y(i * N + 1), result(1));
                        atomicAdd(&y(i * N + 2), result(2));
                    }
                    else
                    {
                    // [4.3] deterministic deposit instead of seg_y.atomic_add(a*vec)
                    binned_deposit(ybin + (size_t)(i * N + 0) * BINNED_K, result(0));
                    binned_deposit(ybin + (size_t)(i * N + 1) * BINNED_K, result(1));
                    binned_deposit(ybin + (size_t)(i * N + 2) * BINNED_K, result(2));
                    }
                }
                }
            });

    if(fast)
        return;   // [perf/fast-spmv] y already fully accumulated — no binned combine needed

    // [multi-env determinism 4.3] combine the binned a*A*x contributions into y (which already
    // holds b*y or 0). Order-independent ⇒ the matvec is now bit-identical run-to-run.
    muda::ParallelFor()
        .kernel_name("spmv_binned_combine")
        .apply(y.size(),
               [ybin = m_ybin, y = y.viewer().name("y")] __device__(int d) mutable
               {
                   double* b = ybin + (size_t)d * BINNED_K;
                   y(d) += binned_combine(b);
#pragma unroll
                   for(int kk = 0; kk < BINNED_K; ++kk) b[kk] = 0.0;   // re-zero for the next spmv
               });
}
}  // namespace gipc
