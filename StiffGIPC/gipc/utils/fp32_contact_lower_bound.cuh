/*
 * NVIDIA contributions: FP32 distance lower bounds for contact rejection.
 *
 * Adapted from spiriMirror/libuipc
 *   (src/backends/cuda/utils/distance/float_lower_bound.h, PR #513)
 * for Stiff-GIPC native CUDA double3/float3 types.
 */

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace gipc::fp32_contact_lower_bound
{
namespace detail
{
    __host__ __device__ __forceinline__ float3 sub_f3(const float3& a, const float3& b)
    {
        return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
    }

    __host__ __device__ __forceinline__ float3 rel_f3(const double3& a, const double3& origin)
    {
        // Subtract in FP64 first so local coordinates carry at most 0.5 ULP of local scale.
        return make_float3(static_cast<float>(a.x - origin.x),
                           static_cast<float>(a.y - origin.y),
                           static_cast<float>(a.z - origin.z));
    }

    __host__ __device__ __forceinline__ float dot_f3(const float3& a, const float3& b)
    {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    __host__ __device__ __forceinline__ float3 cross_f3(const float3& a, const float3& b)
    {
        return make_float3(a.y * b.z - a.z * b.y,
                           a.z * b.x - a.x * b.z,
                           a.x * b.y - a.y * b.x);
    }

    __host__ __device__ __forceinline__ float max_abs_f3(const float3& a)
    {
        return fmaxf(fabsf(a.x), fmaxf(fabsf(a.y), fabsf(a.z)));
    }

    __host__ __device__ __forceinline__ float interval_gap(float a_lo, float a_hi, float b_lo, float b_hi)
    {
        return fmaxf(0.0f, fmaxf(b_lo - a_hi, a_lo - b_hi));
    }

    __host__ __device__ __forceinline__ bool clearly_farther(float lower_bound, double dist, float scale)
    {
        return lower_bound > static_cast<float>(dist) * 1.001f + 1e-4f * scale;
    }
}  // namespace detail

// Conservative lower-bound check: returns true ONLY when dist(p, triangle(t0,t1,t2)) > dist
// by a margin well above FP32 rounding. Degenerate/sliver triangles return false.
__host__ __device__ __forceinline__ bool point_triangle_farther_than(
    const double3& p, const double3& t0, const double3& t1, const double3& t2, double dist)
{
    const float3 f0    = detail::rel_f3(t0, p);
    const float3 f1    = detail::rel_f3(t1, p);
    const float3 f2    = detail::rel_f3(t2, p);
    const float  scale = fmaxf(detail::max_abs_f3(f0),
                               fmaxf(detail::max_abs_f3(f1), detail::max_abs_f3(f2)));
    if(!(scale > 0.0f))
        return false;

    const float3 n  = detail::cross_f3(detail::sub_f3(f1, f0), detail::sub_f3(f2, f0));
    const float  nn = detail::dot_f3(n, n);
    const float  s2 = scale * scale;
    if(!(nn >= 1e-2f * s2 * s2))
        return false;

    const float inv_n = 1.0f / sqrtf(nn);
    const float h     = fabsf(detail::dot_f3(n, f0)) * inv_n;

    float s = 0.0f;
    {
        const float3 m  = detail::cross_f3(detail::sub_f3(f1, f0), n);
        const float  mm = detail::dot_f3(m, m);
        if(mm > 0.0f) s = fmaxf(s, -detail::dot_f3(m, f0) * (1.0f / sqrtf(mm)));
    }
    {
        const float3 m  = detail::cross_f3(detail::sub_f3(f2, f1), n);
        const float  mm = detail::dot_f3(m, m);
        if(mm > 0.0f) s = fmaxf(s, -detail::dot_f3(m, f1) * (1.0f / sqrtf(mm)));
    }
    {
        const float3 m  = detail::cross_f3(detail::sub_f3(f0, f2), n);
        const float  mm = detail::dot_f3(m, m);
        if(mm > 0.0f) s = fmaxf(s, -detail::dot_f3(m, f2) * (1.0f / sqrtf(mm)));
    }
    return detail::clearly_farther(sqrtf(h * h + s * s), dist, scale);
}

// Conservative lower-bound check: returns true ONLY when dist(segment(ea0,ea1), segment(eb0,eb1)) > dist
// by a margin well above FP32 rounding. Near-degenerate edges return false.
__host__ __device__ __forceinline__ bool edge_edge_farther_than(
    const double3& ea0, const double3& ea1, const double3& eb0, const double3& eb1, double dist)
{
    const float3 a1    = detail::rel_f3(ea1, ea0);
    const float3 b0    = detail::rel_f3(eb0, ea0);
    const float3 b1    = detail::rel_f3(eb1, ea0);
    const float  scale = fmaxf(detail::max_abs_f3(a1),
                               fmaxf(detail::max_abs_f3(b0), detail::max_abs_f3(b1)));
    if(!(scale > 0.0f))
        return false;

    const float3 u  = a1;
    const float3 v  = detail::sub_f3(b1, b0);
    const float  uu = detail::dot_f3(u, u);
    const float  vv = detail::dot_f3(v, v);
    const float  s2 = scale * scale;
    if(!(uu >= 1e-6f * s2) || !(vv >= 1e-6f * s2))
        return false;

    const float inv_u = 1.0f / sqrtf(uu);
    const float pu0   = detail::dot_f3(b0, u) * inv_u;
    const float pu1   = detail::dot_f3(b1, u) * inv_u;
    const float g_u   = detail::interval_gap(0.0f, uu * inv_u, fminf(pu0, pu1), fmaxf(pu0, pu1));

    const float inv_v = 1.0f / sqrtf(vv);
    const float pva   = detail::dot_f3(u, v) * inv_v;
    const float pvb   = detail::dot_f3(b0, v) * inv_v;
    const float g_v   = detail::interval_gap(fminf(0.0f, pva), fmaxf(0.0f, pva), pvb, pvb + vv * inv_v);

    const float3 n  = detail::cross_f3(u, v);
    const float  nn = detail::dot_f3(n, n);
    float        h  = 0.0f;
    if(nn >= 1e-2f * uu * vv)
        h = fabsf(detail::dot_f3(n, b0)) * (1.0f / sqrtf(nn));

    const float lower = sqrtf(h * h + fmaxf(g_u * g_u, g_v * g_v));
    return detail::clearly_farther(lower, dist, scale);
}
}  // namespace gipc::fp32_contact_lower_bound
