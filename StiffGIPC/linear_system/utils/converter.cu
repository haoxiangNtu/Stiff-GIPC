#include <linear_system/utils/converter.h>
#include <muda/cub/device/device_run_length_encode.h>
#include <muda/cub/device/device_scan.h>
#include <muda/cub/device/device_radix_sort.h>
#include <gipc/utils/timer.h>
#include <gipc/utils/parallel_algorithm/fast_segmental_reduce.h>
#include <linear_system/utils/binned_reduce.cuh>

namespace
{
inline int read_dev_int_pinned(const void* d_ptr)
{
    static thread_local int*        s_h_val = nullptr;
    static thread_local cudaEvent_t s_evt   = nullptr;
    if(!s_h_val)
    {
        CUDA_SAFE_CALL(cudaHostAlloc((void**)&s_h_val, sizeof(int), cudaHostAllocDefault));
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&s_evt, cudaEventDisableTiming));
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        s_h_val, d_ptr, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaEventRecord(s_evt, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaEventSynchronize(s_evt));
    return *s_h_val;
}
}  // namespace

namespace gipc
{

template <typename T>
__global__ inline void moveMemory_2(T* data, int output_start, int input_start, int length)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= length)
        return;
    data[output_start + idx] = data[input_start + idx];
}

constexpr bool UseRadixSort   = true;
constexpr bool UseReduceByKey = false;

// [nv-port 4] The order-independent binned merge below exists for the strict (bit-identical)
// contract. Outside strict mode its zeroed K-bin scratch, gather copy and per-entry atomics buy
// nothing, so the fast path sums each sorted segment directly (stable sort => emission order within
// a key, the same run-to-run variance as the plain-atomic bins[0] fast path it replaces). Same gate
// as set_det_reduce() in GIPC.cu; STIFF_CONV_BINNED=1 forces the binned path for A/B.
static bool conv_strict_merge()
{
    static const bool v = std::getenv("STIFF_SPMV_DET") || std::getenv("STIFF_DIAG_BINNED_GRAD")
                          || std::getenv("STIFF_CONV_BINNED");
    return v;
}

void Converter::convert(GIPCTripletMatrix& global_triplets,
                        const int&                          start,
                        const int&                          length,
                        const int&                          out_start_id,
                        int                                 coord_upper_bound,
                        bool                                sync_host_count,
                        int                                 fem_block_offset)
{
    gipc::Timer timer("convert3x3");
    global_triplets.m_raw_triplet_length    = length;
    global_triplets.m_dev_bcoo_counts_valid = false;
    if(length < 1)
        return;
    if(!conv_strict_merge())
    {
        _convert_segmented_fast(
            global_triplets, start, length, out_start_id, coord_upper_bound, sync_host_count, fem_block_offset);
        return;
    }
    _radix_sort_indices_and_blocks(global_triplets, start, length, out_start_id);
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());


    //_make_unique_indices(global_triplets, start, length, out_start_id);

    //CUDA_SAFE_CALL(cudaDeviceSynchronize());


    _make_unique_block_warp_reduction(global_triplets, start, length, out_start_id);
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
}



void Converter::_radix_sort_indices_and_blocks(GIPCTripletMatrix& global_triplets,
                                               const int& start,
                                               const int& length,
                                               const int& out_start_id)
{
    using namespace muda;

    auto src_row_indices = global_triplets.block_row_indices(start);
    auto src_col_indices = global_triplets.block_col_indices(start);
    auto src_blocks      = global_triplets.block_values(start);
    auto index_input   = global_triplets.block_index();
    auto ij_hash_input = global_triplets.block_hash_value();

    ParallelFor(256)
        .file_line(__FILE__, __LINE__)
        .apply(length,
               [row_indices = src_row_indices,
                col_indices = src_col_indices,
                ij_hash_input,
                index_input] __device__(int i) mutable
               {
                   ij_hash_input[i] =
                       (uint64_t{row_indices[i]} << 32) + uint64_t{col_indices[i]};
                   index_input[i] = i;
               });

    DeviceRadixSort().SortPairs(ij_hash_input,
                                global_triplets.block_sort_hash_value(),
                                index_input,
                                global_triplets.block_sort_index(),
                                length);

    auto dst_val = global_triplets.block_values() + out_start_id;
    ParallelFor(256)
        .kernel_name("set col row indices")
        .apply(length,
               [sort_index = global_triplets.block_sort_index(),
                src_blocks,
                dst_val] __device__(int i) mutable
               {
                   dst_val[i] = src_blocks[sort_index[i]];

               });
}


void Converter::_make_unique_indices(GIPCTripletMatrix& global_triplets,
                                     const int&         start,
                                     const int&         length,
                                     const int&         out_start_id)
{
    auto row_indices = global_triplets.block_row_indices(start);
    auto col_indices = global_triplets.block_col_indices(start);

    auto unique_key = global_triplets.block_hash_value();
    auto sort_key   = global_triplets.block_sort_hash_value();

    muda::DeviceRunLengthEncode().Encode(sort_key,
                                         unique_key,
                                         global_triplets.block_temp_buffer(),
                                         global_triplets.d_unique_key_number,
                                         length);

    global_triplets.h_unique_key_number = read_dev_int_pinned(global_triplets.d_unique_key_number);

    muda::ParallelFor(256)
        .kernel_name(__FUNCTION__)
        .apply(global_triplets.h_unique_key_number,

               [row_indices, col_indices, unique_key] __device__(int i) mutable
               {
                   row_indices[i] = unique_key[i] >> 32;
                   col_indices[i] = unique_key[i] & 0xffffffff;
               });
}





void Converter::_make_unique_block_warp_reduction(GIPCTripletMatrix& global_triplets,
                                                  const int& start, const int& length, const int& out_start_id)
{
    using namespace muda;

    auto sorted_partition_input = global_triplets.block_temp_buffer();
    // [audit v0.8.5.1] cover element [length-1] too: it was never written but
    // the ExclusiveSum below reads all `length` inputs. The last input feeds no
    // output (exclusive scan), so results were always correct — this only
    // silences the uninitialized-read (compute-sanitizer initcheck noise).
    ParallelFor()
        .file_line(__FILE__, __LINE__)
        .apply(length,
               [sorted_partition_input,
                n       = length,
                ij_hash = global_triplets.block_sort_hash_value()] __device__(int i) mutable
               {
                   sorted_partition_input[i] =
                       (i + 1 < n) ? (ij_hash[i] != ij_hash[i + 1] ? 1 : 0) : 0;
               });
    auto sorted_partition_output = global_triplets.block_index();
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    // scatter
    DeviceScan().ExclusiveSum(sorted_partition_input, sorted_partition_output, length);

    auto row_indices = global_triplets.block_row_indices(start);
    auto col_indices = global_triplets.block_col_indices(start);


    muda::ParallelFor(256)
        .kernel_name(__FUNCTION__)
        .apply(length,
               [row_indices,
                col_indices,
                ij_hash = global_triplets.block_sort_hash_value(),
                sorted_partition_output] __device__(int i) mutable
               {
                   int index = sorted_partition_output[i];
                   if(i == 0)
                   {

                       auto key           = ij_hash[i];
                       row_indices[index] = key >> 32;
                       col_indices[index] = key & 0xffffffff;
                   }
                   else
                   {
                       if(index != sorted_partition_output[i - 1])
                       {
                           auto key           = ij_hash[i];
                           row_indices[index] = key >> 32;
                           col_indices[index] = key & 0xffffffff;
                       }
                   }
               });


    global_triplets.h_unique_key_number = read_dev_int_pinned(sorted_partition_output + length - 1) + 1;

    CUDA_SAFE_CALL(cudaMemsetAsync(global_triplets.block_values(start),
                                   0,
                                   global_triplets.h_unique_key_number * sizeof(Eigen::Matrix3d),
                                   cudaStreamPerThread));

    // [multi-env determinism 4.3 #4] DETERMINISTIC merge of duplicate (i,j) blocks. The old
    // FastSegmentalReduce summed each segment in sorted-array (= stable-sort = emission) order,
    // which is non-deterministic for contact triplets ⇒ non-det matrix values. Instead scatter
    // each sorted block's 9 doubles into a binned accumulator keyed by the unique output index
    // (order-independent ⇒ bit-identical), then combine.
    {
        int    nuniq = global_triplets.h_unique_key_number;
        size_t need  = (size_t)nuniq * 9 * BINNED_K;
        if(need > m_mergebin_cap)
        {   // [audit lens-A fix] CUDA_SAFE_CALL: a swallowed cudaMalloc failure
            // left m_mergebin dangling while m_mergebin_cap claimed the new
            // size — every later call would then memset/scatter through it.
            if(m_mergebin)
                CUDA_SAFE_CALL(cudaFree(m_mergebin));
            CUDA_SAFE_CALL(cudaMalloc((void**)&m_mergebin, need * sizeof(double)));
            m_mergebin_cap = need;
        }
        CUDA_SAFE_CALL(cudaMemset(m_mergebin, 0, need * sizeof(double)));

        auto* src_blocks = global_triplets.block_values(out_start_id);  // sorted src (length)
        auto* dst_blocks = global_triplets.block_values(start);         // unique out (nuniq)
        double* mbin     = m_mergebin;

        ParallelFor(256)
            .kernel_name("binned_block_merge_scatter")
            .apply(length,
                   [src_blocks, mbin, sorted_partition_output] __device__(int i) mutable
                   {
                       int           out = sorted_partition_output[i];
                       const double* sd  = reinterpret_cast<const double*>(src_blocks + i);
#pragma unroll
                       for(int c = 0; c < 9; ++c)
                           binned_deposit(mbin + ((size_t)out * 9 + c) * BINNED_K, sd[c]);
                   });

        ParallelFor(256)
            .kernel_name("binned_block_merge_combine")
            .apply(nuniq,
                   [dst_blocks, mbin] __device__(int u) mutable
                   {
                       double* dd = reinterpret_cast<double*>(dst_blocks + u);
#pragma unroll
                       for(int c = 0; c < 9; ++c)
                           dd[c] = binned_combine(mbin + ((size_t)u * 9 + c) * BINNED_K);
                   });
    }
}

// [v0.9.5 PR5] Warp-cooperative head-segmented 3x3 block reduction (libuipc PR 5
// FastSegmentalReduce pattern). Eliminates both the 1-thread-per-segment serial
// bottleneck on large duplicate keys (e.g., zero/pinned (0,0) segments) and the
// mid-pipeline host sync for nuniq before launch. Segments contained in a single
// warp perform a plain store (zero atomics, zero memset); segments straddling a
// warp boundary were pre-zeroed by conv_fast_unique and use atomicAdd.
__global__ void _conv_warp_seg_reduce_k(const Eigen::Matrix3d* __restrict__ src_blocks,
                                        Eigen::Matrix3d* __restrict__       scratch,
                                        const uint32_t* __restrict__        idx_sorted,
                                        const uint32_t* __restrict__        uid,
                                        int                                 n)
{
    const int gid  = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;

    const int u      = (gid < n) ? static_cast<int>(uid[gid]) : -1;
    const int prev_u = (gid > 0 && gid < n) ? static_cast<int>(uid[gid - 1]) : -2;
    const int next_u = (gid + 1 < n) ? static_cast<int>(uid[gid + 1]) : -2;

    double v[9];
    if(gid < n)
    {
        const double* p = src_blocks[idx_sorted[gid]].data();
#pragma unroll
        for(int k = 0; k < 9; ++k)
            v[k] = p[k];
    }
    else
    {
#pragma unroll
        for(int k = 0; k < 9; ++k)
            v[k] = 0.0;
    }

    const bool     is_head      = (lane == 0) || (u != prev_u);
    const uint32_t head_mask    = __ballot_sync(0xffffffffu, is_head);
    const uint32_t higher_heads = (lane < 31) ? (head_mask & (~0u << (lane + 1))) : 0u;
    const int      last_lane    = (higher_heads != 0u) ? (__ffs(higher_heads) - 2) : 31;

#pragma unroll
    for(int off = 1; off < 32; off <<= 1)
    {
        if(!__any_sync(0xffffffffu, lane + off <= last_lane))
            break;
        double o[9];
#pragma unroll
        for(int k = 0; k < 9; ++k)
            o[k] = __shfl_down_sync(0xffffffffu, v[k], off);
        if(lane + off <= last_lane)
        {
#pragma unroll
            for(int k = 0; k < 9; ++k)
                v[k] += o[k];
        }
    }

    const int last_cont = __shfl_sync(0xffffffffu, (next_u == u && gid < n) ? 1 : 0, 31);
    if(gid < n && is_head)
    {
        const bool continues = (lane == 0 && prev_u == u) || (last_lane == 31 && last_cont != 0);
        double*    dst       = scratch[u].data();
        if(!continues)
        {
#pragma unroll
            for(int k = 0; k < 9; ++k)
                dst[k] = v[k];
        }
        else
        {
#pragma unroll
            for(int k = 0; k < 9; ++k)
                atomicAdd(&dst[k], v[k]);
        }
    }
}

__global__ void _conv_finalize_copy_and_cut_k(Eigen::Matrix3d* __restrict__       dst_blocks,
                                              const Eigen::Matrix3d* __restrict__ scratch,
                                              const int* __restrict__             sorted_rows,
                                              const uint32_t* __restrict__        uid,
                                              int                                 raw_len,
                                              int                                 fem_block_offset,
                                              int* __restrict__                   d_nuniq_out,
                                              int* __restrict__                   d_fem_start_out)
{
    const int nuniq = static_cast<int>(uid[raw_len - 1]) + 1;
    const int gtid  = blockIdx.x * blockDim.x + threadIdx.x;
    if(gtid == 0)
    {
        *d_nuniq_out = nuniq;
        if(d_fem_start_out)
        {
            if(fem_block_offset <= 0)
            {
                *d_fem_start_out = 0;
            }
            else
            {
                int lo = 0, hi = nuniq;
                while(lo < hi)
                {
                    const int mid = lo + ((hi - lo) >> 1);
                    if(sorted_rows[mid] < fem_block_offset)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                *d_fem_start_out = lo;
            }
        }
    }
    for(int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nuniq; idx += gridDim.x * blockDim.x)
        dst_blocks[idx] = scratch[idx];
}

void Converter::_convert_segmented_fast(GIPCTripletMatrix& global_triplets,
                                        const int&         start,
                                        const int&         length,
                                        const int&         out_start_id,
                                        int                coord_upper_bound,
                                        bool               sync_host_count,
                                        int                fem_block_offset)
{
    using namespace muda;
    auto row_indices = global_triplets.block_row_indices(start);
    auto col_indices = global_triplets.block_col_indices(start);
    auto src_blocks  = global_triplets.block_values(start);       // unsorted input, read-only here
    auto scratch     = global_triplets.block_values(out_start_id);  // [0, nuniq) sums, then copied back
    auto keys_in     = global_triplets.block_hash_value();
    auto keys_sorted = global_triplets.block_sort_hash_value();
    auto idx_in      = global_triplets.block_index();
    auto idx_sorted  = global_triplets.block_sort_index();
    auto heads       = global_triplets.block_temp_buffer();  // head flags, then segment starts
    auto uid         = idx_in;

    static const bool s_no_conv_warp = [] {
        const char* e = std::getenv("STIFF_NO_CONV_WARP");
        return e && e[0] && e[0] != '0';
    }();
    const bool use_warp = !s_no_conv_warp;

    const int max_dim = coord_upper_bound;
    static const bool s_no_key32 = std::getenv("STIFF_NO_CONV_KEY32") != nullptr;
    if(!s_no_key32 && max_dim > 0 && max_dim <= 65536)
    {
        int bits = 1;
        while((1 << bits) < max_dim)
            ++bits;
        const uint32_t mask          = (1u << bits) - 1u;
        auto*          keys32_in     = reinterpret_cast<uint32_t*>(keys_in);
        auto*          keys32_sorted = reinterpret_cast<uint32_t*>(keys_sorted);

        ParallelFor(256)
            .kernel_name("conv_fast_keys32")
            .apply(length,
                   [row_indices, col_indices, keys32_in, idx_in, bits, mask] __device__(int i) mutable
                   {
                       keys32_in[i] = (static_cast<uint32_t>(row_indices[i]) << bits)
                                    | (static_cast<uint32_t>(col_indices[i]) & mask);
                       idx_in[i] = i;
                   });
        DeviceRadixSort().SortPairs(keys32_in, keys32_sorted, idx_in, idx_sorted, length, 0, 2 * bits);

        ParallelFor(256)
            .kernel_name("conv_fast_heads32")
            .apply(length,
                   [heads, keys32_sorted, n = length] __device__(int i) mutable
                   { heads[i] = (i + 1 < n) ? (keys32_sorted[i] != keys32_sorted[i + 1] ? 1 : 0) : 0; });
        DeviceScan().ExclusiveSum(heads, uid, length);

        ParallelFor(256)
            .kernel_name("conv_fast_unique32")
            .apply(length,
                   [row_indices, col_indices, keys32_sorted, uid, seg_start = heads, scratch,
                    n = length, use_warp, bits, mask] __device__(int i) mutable
                   {
                       const int u = uid[i];
                       if(i == 0 || u != uid[i - 1])
                       {
                           const uint32_t key = keys32_sorted[i];
                           row_indices[u]     = static_cast<int>(key >> bits);
                           col_indices[u]     = static_cast<int>(key & mask);
                           if(use_warp)
                           {
                               const int w_end = (i | 31) + 1;
                               if(w_end < n && uid[w_end] == u)
                                   scratch[u].setZero();
                           }
                           else
                           {
                               seg_start[u] = i;
                           }
                       }
                   });
    }
    else
    {
        int end_bit = 64;
        int shift   = 32;
        if(max_dim > 65536)
        {
            int bits = 17;
            while(bits < 32 && (1LL << bits) < static_cast<long long>(max_dim))
                ++bits;
            shift   = bits;
            end_bit = std::min(64, 2 * bits);
        }
        const uint64_t mask = (shift == 32) ? 0xffffffffull : ((1ull << shift) - 1ull);
        ParallelFor(256)
            .kernel_name("conv_fast_keys")
            .apply(length,
                   [row_indices, col_indices, keys_in, idx_in, shift, mask] __device__(int i) mutable
                   {
                       keys_in[i] = (uint64_t{(uint32_t)row_indices[i]} << shift)
                                  | (uint64_t{(uint32_t)col_indices[i]} & mask);
                       idx_in[i]  = i;
                   });
        DeviceRadixSort().SortPairs(keys_in, keys_sorted, idx_in, idx_sorted, length, 0, end_bit);

        ParallelFor(256)
            .kernel_name("conv_fast_heads")
            .apply(length,
                   [heads, keys_sorted, n = length] __device__(int i) mutable
                   { heads[i] = (i + 1 < n) ? (keys_sorted[i] != keys_sorted[i + 1] ? 1 : 0) : 0; });
        DeviceScan().ExclusiveSum(heads, uid, length);

        ParallelFor(256)
            .kernel_name("conv_fast_unique")
            .apply(length,
                   [row_indices, col_indices, keys_sorted, uid, seg_start = heads, scratch,
                    n = length, use_warp, shift, mask] __device__(int i) mutable
                   {
                       const int u = uid[i];
                       if(i == 0 || u != uid[i - 1])
                       {
                           const uint64_t key = keys_sorted[i];
                           row_indices[u]     = (int)(key >> shift);
                           col_indices[u]     = (int)(key & mask);
                           if(use_warp)
                           {
                               const int w_end = (i | 31) + 1;
                               if(w_end < n && uid[w_end] == u)
                                   scratch[u].setZero();
                           }
                           else
                           {
                               seg_start[u] = i;
                           }
                       }
                   });
    }

    int nuniq = 0;
    if(use_warp)
    {
        const int tn = 256;
        const int bn = (length + tn - 1) / tn;
        _conv_warp_seg_reduce_k<<<bn, tn, 0, cudaStreamPerThread>>>(
            src_blocks, scratch, idx_sorted, uid, length);
        if(!sync_host_count && global_triplets.d_unique_key_number)
        {
            const int copy_bn = std::min(bn, 512);
            _conv_finalize_copy_and_cut_k<<<copy_bn, tn, 0, cudaStreamPerThread>>>(
                src_blocks,
                scratch,
                row_indices,
                uid,
                length,
                fem_block_offset,
                global_triplets.d_unique_key_number,
                global_triplets.d_fem_bcoo_start);
            global_triplets.h_unique_key_number     = length;
            global_triplets.m_raw_triplet_length    = length;
            global_triplets.m_dev_bcoo_counts_valid = true;
            return;
        }
        global_triplets.h_unique_key_number = read_dev_int_pinned(uid + length - 1) + 1;
        nuniq                               = global_triplets.h_unique_key_number;
    }
    else
    {
        global_triplets.h_unique_key_number = read_dev_int_pinned(uid + length - 1) + 1;
        nuniq                               = global_triplets.h_unique_key_number;

        // 4. sum each segment in sorted (stable = emission) order, reading through the permutation
        ParallelFor(256)
            .kernel_name("conv_fast_segment_sum")
            .apply(nuniq,
                   [src_blocks, scratch, idx_sorted, seg_start = heads, nuniq, n = length] __device__(int u) mutable
                   {
                       const int b = seg_start[u];
                       const int e = (u + 1 < nuniq) ? seg_start[u + 1] : n;
                       Eigen::Matrix3d s = src_blocks[idx_sorted[b]];
                       for(int i = b + 1; i < e; ++i)
                           s += src_blocks[idx_sorted[i]];
                       scratch[u] = s;
                   });
    }
    // 5. results back to [start, start + nuniq) (the input was still being read by step 4)
    CUDA_SAFE_CALL(cudaMemcpyAsync(src_blocks,
                                   scratch,
                                   (size_t)nuniq * sizeof(Eigen::Matrix3d),
                                   cudaMemcpyDeviceToDevice,
                                   cudaStreamPerThread));
}

Converter::~Converter()
{
    if(m_mergebin)
        cudaFree(m_mergebin);
}

void Converter::ge2sym(GIPCTripletMatrix& global_triplets)
{
    using namespace muda;

    auto counts  = global_triplets.block_index();
    auto offsets = global_triplets.block_sort_index();
    auto block_temp = global_triplets.block_values(global_triplets.h_unique_key_number);
    auto blocks      = global_triplets.block_values();
    auto ij_hash     = global_triplets.block_hash_value();
    auto row_indices = global_triplets.block_row_indices();
    auto col_indices = global_triplets.block_col_indices();

    ParallelFor(256)
        .file_line(__FILE__, __LINE__)
        .apply(global_triplets.h_unique_key_number,
               [row_indices, col_indices, ij_hash, blocks, block_temp, counts] __device__(int i) mutable
               {
                   counts[i] = row_indices[i] <= col_indices[i] ? 1 : 0;
                   ij_hash[i] =
                       (uint64_t{row_indices[i]} << 32) + uint64_t{col_indices[i]};
                   block_temp[i] = blocks[i];
               });

    // exclusive sum
    DeviceScan().ExclusiveSum(counts, offsets, global_triplets.h_unique_key_number);

    // set the values
    auto dst_blocks = global_triplets.block_values();

    ParallelFor(256)
        .file_line(__FILE__, __LINE__)
        .apply(global_triplets.h_unique_key_number,
               [dst_blocks,
                block_temp,
                ij_hash,
                row_indices,
                col_indices,
                counts,
                offsets,
                total_count = global_triplets.d_unique_key_number,
                number = global_triplets.h_unique_key_number] __device__(int i) mutable
               {
                   auto count  = counts[i];
                   auto offset = offsets[i];

                   if(count != 0)
                   {
                       dst_blocks[offset]  = block_temp[i];
                       auto ij             = ij_hash[i];
                       row_indices[offset] = ij >> 32;
                       col_indices[offset] = ij & 0xffffffff;
                   }

                   if(i == number - 1)
                   {
                       *total_count = offsets[i] + counts[i];
                   }
               });


    global_triplets.h_unique_key_number = read_dev_int_pinned(global_triplets.d_unique_key_number);
}

}  // namespace gipc