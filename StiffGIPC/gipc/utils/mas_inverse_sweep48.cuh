/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Modifications for Stiff-GIPC (2026):
 *   Adapted from spiriMirror/libuipc src/backends/cuda/finite_element/mas_preconditioner_engine.cu
 *   (MASPreconditionerEngine_invert_cluster_matrices_kernel, PR #516) to operate on Stiff-GIPC's
 *   __GEIGEN__::MasMatrixSymT / __GEIGEN__::MasMatrixSymf cluster storage layout (BANKSIZE = 16,
 *   48x48 cluster blocks) and kept in a standalone Apache-2.0 header for MPL-2.0 Larger Work
 *   compatibility. Also includes diagnostic comparison kernel _mas_inv_cmp.
 */
#pragma once

#include "eigen_data.h"

// [nv-port 2/ MAS cluster inverse] Inversion of each 48x48 cluster matrix by Goodnight's sweep
// operator (no pivoting), upper triangle kept in registers, one 96-thread block per cluster.
// Replaces __inverse6_P96x96, a shared-memory Gauss-Jordan elimination with one __syncthreads per
// row per pivot (2304 barriers per cluster); here every pivot costs two barriers.
// Sweeping pivot k maps the matrix to a_ij - a_ik a_kj / a_kk (i, j != k), a_ik / a_kk (i != k) and
// -1 / a_kk; after all pivots it holds -A^{-1}. Sweeps keep the matrix symmetric, so only its upper
// triangle is stored. Like the old kernel it repairs zero diagonal entries (padding nodes) to 1; it
// reads the upper triangle only (the old kernel also read the lower half of each diagonal 3x3 block,
// equal for the symmetric assembly) and writes the mirrored lower half of each diagonal 3x3 block.
// The 48 columns are paired (c, 47 - c); a pair's 49 upper-triangle entries form a sequence (slot
// sg <= c: row sg of column c, else row 48 - sg of column 47 - c), and thread t holds part t % 4 of
// pair t / 4: slots [0, 13), [13, 25), [25, 37) or [37, 49). Results equal the old kernel's to
// rounding (different elimination order), and the output is float. STIFF_MAS_INV_GJ=1 restores
// the old kernel.
__device__ __forceinline__ int mas_sym_index(int r, int c)  // block row r <= block col c
{
    return BANKSIZE * r - r * (r + 1) / 2 + c;
}

constexpr int MAS_SWEEP_THREADS = 96;
__global__ void __launch_bounds__(MAS_SWEEP_THREADS, 6)
    _mas_inverse_sweep48(__GEIGEN__::MasMatrixSymf*       out,
                         const __GEIGEN__::MasMatrixSymT* in,
                         int                              nmat,
                         const int*                       env_active = nullptr,
                         int                              l0_mats    = 0,
                         int                              l0_wpe     = 0,
                         int                              seg_n      = 0)
{
    constexpr int MAT_DIM = BANKSIZE * 3;  // 48
    constexpr int SLOTS   = 13;            // upper-triangle values per thread
    static_assert(MAS_SWEEP_THREADS == 2 * MAT_DIM, "96 threads = 24 column pairs x 4 parts");

    const int mat_id = blockIdx.x;
    if(mat_id >= nmat)
        return;  // uniform over the block: no thread skips a barrier its block-mates reach
    if(env_active && l0_wpe > 0 && mat_id < l0_mats)
    {
        const int e = mat_id / l0_wpe;
        if(e >= 0 && e < seg_n && env_active[e] == 0)
            return;
    }
    const int t    = threadIdx.x;
    const int part = t % 4;
    const int p    = t / 4;            // column of the pair's slots 0..p
    const int q    = MAT_DIM - 1 - p;  // column of slots p+1..48
    const int s0   = part == 0 ? 0 : 12 * part + 1;
    const int len  = part == 0 ? 13 : 12;
    // this thread's slots [0, n_p) are in column p, [n_p, len) in column q
    const int n_p = min(max(p - s0 + 1, 0), len);

    // double-buffered by pivot parity: a pivot's publication cannot overwrite what a slower
    // thread still reads for the previous pivot
    __shared__ double s_c[2][MAT_DIM];  // column k
    __shared__ double s_r[2][MAT_DIM];  // R_j
    __shared__ double s_inv_d[2];

    double a[SLOTS];
#pragma unroll
    for(int s = 0; s < SLOTS; ++s)
    {
        const bool first = s < n_p;
        const int  row   = first ? s0 + s : MAT_DIM - s0 - s;
        const int  col   = first ? p : q;
        double     v     = 0.0;
        if(s < len)
        {
            v = in[mat_id].M[mas_sym_index(row / 3, col / 3)](row % 3, col % 3);
            if(row == col && v == 0.0)
                v = 1.0;
        }
        a[s] = v;
    }

#pragma unroll 1
    for(int k = 0; k < MAT_DIM; ++k)
    {
        const int  buf    = k & 1;
        const bool p_is_k = p == k;
        const bool q_is_k = q == k;
        // publish column k: rows 0..k from the holders of column k, row k of every later column
        // from the holder of that entry
        double a_kk = 0.0;
        bool   own  = false;
#pragma unroll
        for(int s = 0; s < SLOTS; ++s)
        {
            if(s < len)
            {
                const bool first = s < n_p;
                const int  row   = first ? s0 + s : MAT_DIM - s0 - s;
                const bool col_k = first ? p_is_k : q_is_k;
                const int  dst   = col_k ? row : (first ? p : q);
                if(col_k || row == k)
                    s_c[buf][dst] = a[s];
                if(col_k && row == k)
                {
                    a_kk = a[s];
                    own  = true;
                }
            }
        }
        if(own)
            s_inv_d[buf] = 1.0 / a_kk;
        __syncthreads();
        const double inv_d = s_inv_d[buf];
        if(t < MAT_DIM)  // -1 * inv_d is exact
            s_r[buf][t] = (t == k ? -1.0 : s_c[buf][t]) * inv_d;
        __syncthreads();
        const double r_p = s_r[buf][p];
        const double r_q = s_r[buf][q];
#pragma unroll
        for(int s = 0; s < SLOTS; ++s)
        {
            if(s < len)
            {
                const bool   first = s < n_p;
                const int    row   = first ? s0 + s : MAT_DIM - s0 - s;
                const bool   col_k = first ? p_is_k : q_is_k;
                const double r_col = first ? r_p : r_q;
                const double v     = fma(-s_c[buf][row], r_col, col_k ? -0.0 : a[s]);
                a[s]               = row == k ? r_col : v;
            }
        }
    }

    // the sweeps leave -A^{-1}; inside a diagonal 3x3 block the holder of an upper entry also
    // writes the mirrored lower one
#pragma unroll
    for(int s = 0; s < SLOTS; ++s)
    {
        if(s < len)
        {
            const bool  first = s < n_p;
            const int   row   = first ? s0 + s : MAT_DIM - s0 - s;
            const int   col   = first ? p : q;
            const int   si    = mas_sym_index(row / 3, col / 3);
            const float v     = static_cast<float>(-a[s]);
            out[mat_id].M[si](row % 3, col % 3) = v;
            if(row / 3 == col / 3 && row < col)
                out[mat_id].M[si](col % 3, row % 3) = v;
        }
    }
}

// [nv-port 2] diagnostic for STIFF_MAS_INV_CHECK: acc[0] = max |a - b|, acc[1] = max |entry|,
// acc[2] = max relative difference over entries larger than 1e-3 of the largest entry (2nd pass
// approximation: uses the running max). Non-negative floats order like their bit patterns.
__global__ void _mas_inv_cmp(const float* a, const float* b, size_t n, unsigned int* acc)
{
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if(i >= n)
        return;
    const float x = a[i], y = b[i];
    const float d = fabsf(x - y);
    const float s = fmaxf(fabsf(x), fabsf(y));
    atomicMax(&acc[0], __float_as_uint(d != d ? 3.0e38f : d));  // NaN shows up as 3e38
    atomicMax(&acc[1], __float_as_uint(s != s ? 3.0e38f : s));
    if(s > 1e-3f * __uint_as_float(acc[1]))
        atomicMax(&acc[2], __float_as_uint(s > 0.f ? d / s : 0.f));
}
