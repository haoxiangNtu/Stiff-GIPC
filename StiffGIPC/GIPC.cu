//
// GIPC.cu
// GIPC
//
// created by Kemeng Huang on 2022/12/01
// Copyright (c) 2024 Kemeng Huang. All rights reserved.
//

#include "GIPC.cuh"
#include <gipc/utils/symbol_cache.h>  // [nv-port 6]
#include <gipc/utils/thrust_cached_alloc.h>  // [nv-port 5]
#include "mpm/liquid_system.cuh"
#include "eigen_data.h"  // Vector12 for stitch local-frame fix
#include <stdexcept>     // [d-floor fail-fast] ground-distance collapse -> throw
#include <string>
#include <gipc/gipc.h>
#include "cuda_tools/cuda_tools.h"
#include "GIPC_PDerivative.cuh"
#include "fem_parameters.h"
#include "ACCD.cuh"
#include "femEnergy.cuh"
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/device_ptr.h>

// [fric-anchor] forward decls — definitions live next to buildFrictionSets.
// nullptr (feature off) keeps every kernel on the legacy code path bit-exactly.
extern __device__ double3* g_fric_anchor_d;
extern __device__ double3* g_fric_anchor_gd_d;
#include "FrictionUtils.cuh"
#include <cfloat>
#include <cstring>
#include <fstream>
#include <cstdlib>   // std::getenv for STIFF_SKIP_CCD_SANITY
#include <limits>
#include "Eigen/Eigen"
#include <gipc/statistics.h>
#include <gipc_path.h>
#include <gipc/utils/timer.h>

#include <muda/cub/device/device_radix_sort.h>
#include <cub/device/device_radix_sort.cuh>   // [perenv-parallel #2] pool sort-scratch sizing
#include <cub/device/device_merge_sort.cuh>   // [fric-anchor] persistent-scratch pair sort
using namespace Eigen;

// Global log verbosity for the per-frame + one-time solver prints.  0 = silent
// (engine plays nice in co-simulation / piped tooling); >=1 = default verbose.
// Defined here (top of TU) so every use below — incl. the buffer-alloc print
// at ~line 8843, which precedes solve_subIP — can see it.  Set from Python via
// SimEngine::set_log_level (extern'd in sim_engine.cu).
int g_gipc_log_level = 1;
#define RANK 2
#define NEWF

enum CcdAlphaInvalidBits : int
{
    kCcdInvalidGlobalGround  = 1 << 0,
    kCcdInvalidGlobalNarrow  = 1 << 1,
    kCcdInvalidGlobalRefined = 1 << 2,
    kCcdInvalidPerEnvGround  = 1 << 3,
    kCcdInvalidPerEnvNarrow  = 1 << 4,
    kCcdInvalidPerEnvRefined = 1 << 5,
};
static constexpr int kCcdInvalidEffectiveMask = (1 << 6) - 1;
static constexpr int kCcdRawInvalid           = 1;

template <typename Scalar, int size>
__device__ __host__ void makePDGeneral(Eigen::Matrix<Scalar, size, size>& symMtr)
{
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<Scalar, size, size>> eigen_solver;

    if constexpr(size <= 3)
        eigen_solver.computeDirect(symMtr);
    else
        eigen_solver.compute(symMtr);
    Eigen::Vector<Scalar, size> eigen_values = eigen_solver.eigenvalues();
    Eigen::Matrix<Scalar, size, size> eigen_vectors = eigen_solver.eigenvectors();


    if(eigen_values[0] >= 0.0)
    {
        return;
    }

    for(int i = 0; i < size; ++i)
    {
        if(eigen_values(i) < 0)
        {
            eigen_values(i) = 0;
        }
    }
    symMtr = eigen_vectors * eigen_values.asDiagonal() * eigen_vectors.transpose();
}

template <typename Scalar, int size>
__device__ __host__ void makePD(Eigen::Matrix<Scalar, size, size>& symMtr)
{
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<Scalar, size, size>> eigenSolver(symMtr);
    if(eigenSolver.eigenvalues()[0] >= 0.0)
    {
        return;
    }
    Eigen::Matrix<Scalar, size, size> D;  //(eigenSolver.eigenvalues());
    D.setZero();
    int rows = size;  //((size == Eigen::Dynamic) ? symMtr.rows() : size);
    for(int i = 0; i < rows; i++)
    {
        if(eigenSolver.eigenvalues()[i] > 0.0)
        {
            D(i, i) = eigenSolver.eigenvalues()[i];
        }
    }
    symMtr = eigenSolver.eigenvectors() * D * eigenSolver.eigenvectors().transpose();
}

template <int ROWS, int COLS>
__device__ inline void write_triplet(Eigen::Matrix3d*    triplet_value,
                                     int*                row_ids,
                                     int*                col_ids,
                                     const unsigned int* index,
                                     const double        input[ROWS][COLS],
                                     const int&          offset)
{
    int rown = ROWS / 3;
    int coln = COLS / 3;
    for(int ii = 0; ii < rown; ii++)
    {
#ifdef SymGH
        int start = ii;
#else
        int start = 0;
#endif
        for(int jj = start; jj < coln; jj++)
        {

#ifdef SymGH
            int kk = ii * rown + jj - ii * (ii + 1) / 2;
#else
            int kk = ii * rown + jj;  // - ii * (ii + 1) / 2;
#endif
            int row = index[ii];
            int col = index[jj];
#ifdef SymGH
            if(row > col)
            {
                row_ids[offset + kk] = col;
                col_ids[offset + kk] = row;
                for(int iii = 0; iii < 3; iii++)
                {
                    for(int jjj = 0; jjj < 3; jjj++)
                    {
                        triplet_value[offset + kk](iii, jjj) =
                            input[jj * 3 + iii][ii * 3 + jjj];
                    }
                }
            }
            else
#endif
            {
                row_ids[offset + kk] = row;
                col_ids[offset + kk] = col;
                for(int iii = 0; iii < 3; iii++)
                {
                    for(int jjj = 0; jjj < 3; jjj++)
                    {
                        triplet_value[offset + kk](iii, jjj) =
                            input[ii * 3 + iii][jj * 3 + jjj];
                    }
                }
            }
        }
    }
}

// [contact-slot hygiene] Contact triplet slots are RESERVED at emission time
// (mlbvh MatIndex = atomicAdd on the per-type counter), so an assembly-side
// early-out must still deposit its blocks. The whole-buffer memset in
// computeGradientAndHessian already zeros unwritten slots to (0,0,0), which
// keeps the SpMV in-bounds — but (0,0) MISCLASSIFIES as abd_abd in mixed
// ABD+FEM scenes (both indices < abd_vert_num) where the real pair is
// fem_*/fem_fem. Exactly-parallel edge pairs (I1==0) carry zero mollified
// barrier energy, so depositing a zero 12x12 block at the pair's DECODED
// (valid) vertex ids is the correct contribution and classifies correctly.
// (Not the towel-strict OOB root cause — that was the pre-solve grow, see
// GlobalLinearSystem::build; this is the reserved-slot correctness contract.)
__device__ inline void write_zero_triplet12(Eigen::Matrix3d* triplet_value,
                                            int*             row_ids,
                                            int*             col_ids,
                                            const uint4&     gidx,
                                            int              offset)
{
    const unsigned int* index = &(gidx.x);
    for(int ii = 0; ii < 4; ii++)
    {
#ifdef SymGH
        int start = ii;
#else
        int start = 0;
#endif
        for(int jj = start; jj < 4; jj++)
        {
#ifdef SymGH
            int kk = ii * 4 + jj - ii * (ii + 1) / 2;
#else
            int kk = ii * 4 + jj;
#endif
            int row = index[ii];
            int col = index[jj];
#ifdef SymGH
            if(row > col) { int t = row; row = col; col = t; }
#endif
            row_ids[offset + kk] = row;
            col_ids[offset + kk] = col;
            triplet_value[offset + kk].setZero();
        }
    }
}

template <int DIM>
__device__ __forceinline__ void write_rank1_triplet(Eigen::Matrix3d*    triplet_value,
                                                    int*                row_ids,
                                                    int*                col_ids,
                                                    const unsigned int* index,
                                                    const double*       c,
                                                    double              lambda0,
                                                    int                 offset)
{
    constexpr int NB = DIM / 3;
    for(int ii = 0; ii < NB; ii++)
    {
#ifdef SymGH
        int start = ii;
#else
        int start = 0;
#endif
        for(int jj = start; jj < NB; jj++)
        {
#ifdef SymGH
            int kk = ii * NB + jj - ii * (ii + 1) / 2;
#else
            int kk = ii * NB + jj;
#endif
            int row = index[ii];
            int col = index[jj];
            Eigen::Matrix3d B;
#ifdef SymGH
            if(row > col)
            {
                row_ids[offset + kk] = col;
                col_ids[offset + kk] = row;
#pragma unroll
                for(int iii = 0; iii < 3; iii++)
                {
                    const double ti = c[jj * 3 + iii] * lambda0;
#pragma unroll
                    for(int jjj = 0; jjj < 3; jjj++)
                        B(iii, jjj) = c[ii * 3 + jjj] * ti;
                }
            }
            else
#endif
            {
                row_ids[offset + kk] = row;
                col_ids[offset + kk] = col;
#pragma unroll
                for(int iii = 0; iii < 3; iii++)
                {
                    const double ti = c[ii * 3 + iii] * lambda0;
#pragma unroll
                    for(int jjj = 0; jjj < 3; jjj++)
                        B(iii, jjj) = c[jj * 3 + jjj] * ti;
                }
            }
            triplet_value[offset + kk] = B;
        }
    }
}

template <int DIM>
__device__ __forceinline__ void write_rank2_triplet(Eigen::Matrix3d*    triplet_value,
                                                    int*                row_ids,
                                                    int*                col_ids,
                                                    const unsigned int* index,
                                                    const double        TM2[DIM][2],
                                                    const double        T[DIM][2],
                                                    double              scale,
                                                    int                 offset)
{
    constexpr int NB = DIM / 3;
    for(int ii = 0; ii < NB; ii++)
    {
#ifdef SymGH
        int start = ii;
#else
        int start = 0;
#endif
        for(int jj = start; jj < NB; jj++)
        {
#ifdef SymGH
            int kk = ii * NB + jj - ii * (ii + 1) / 2;
#else
            int kk = ii * NB + jj;
#endif
            int row = index[ii];
            int col = index[jj];
            Eigen::Matrix3d B;
#ifdef SymGH
            if(row > col)
            {
                row_ids[offset + kk] = col;
                col_ids[offset + kk] = row;
#pragma unroll
                for(int iii = 0; iii < 3; iii++)
                {
                    const int r = jj * 3 + iii;
#pragma unroll
                    for(int jjj = 0; jjj < 3; jjj++)
                    {
                        const int cc = ii * 3 + jjj;
                        B(iii, jjj) = (TM2[r][0] * T[cc][0] + TM2[r][1] * T[cc][1]) * scale;
                    }
                }
            }
            else
#endif
            {
                row_ids[offset + kk] = row;
                col_ids[offset + kk] = col;
#pragma unroll
                for(int iii = 0; iii < 3; iii++)
                {
                    const int r = ii * 3 + iii;
#pragma unroll
                    for(int jjj = 0; jjj < 3; jjj++)
                    {
                        const int cc = jj * 3 + jjj;
                        B(iii, jjj) = (TM2[r][0] * T[cc][0] + TM2[r][1] * T[cc][1]) * scale;
                    }
                }
            }
            triplet_value[offset + kk] = B;
        }
    }
}

__device__ inline void write_proj9_triplet12(Eigen::Matrix3d*            triplet_value,
                                             int*                        row_ids,
                                             int*                        col_ids,
                                             const unsigned int*         index,
                                             const __GEIGEN__::Matrix12x9d& A,
                                             const __GEIGEN__::Matrix9x9d&  S,
                                             int                         offset)
{
    for(int ii = 0; ii < 4; ii++)
    {
#ifdef SymGH
        int start = ii;
#else
        int start = 0;
#endif
        for(int jj = start; jj < 4; jj++)
        {
#ifdef SymGH
            int kk = ii * 4 + jj - ii * (ii + 1) / 2;
#else
            int kk = ii * 4 + jj;
#endif
            int row = index[ii];
            int col = index[jj];
            int bi  = ii;
            int bj  = jj;
#ifdef SymGH
            if(row > col)
            {
                int t = row; row = col; col = t;
                bi = jj;
                bj = ii;
            }
#endif
            row_ids[offset + kk] = row;
            col_ids[offset + kk] = col;
            Eigen::Matrix3d B;
            for(int iii = 0; iii < 3; iii++)
            {
                const int r = bi * 3 + iii;
                double tempM[9];
                for(int m = 0; m < 9; m++)
                {
                    double acc = 0.0;
                    for(int k = 0; k < 9; k++)
                        acc += A.m[r][k] * S.m[m][k];
                    tempM[m] = acc;
                }
                for(int jjj = 0; jjj < 3; jjj++)
                {
                    const int c = bj * 3 + jjj;
                    double acc = 0.0;
                    for(int k = 0; k < 9; k++)
                        acc += A.m[c][k] * tempM[k];
                    B(iii, jjj) = acc;
                }
            }
            triplet_value[offset + kk] = B;
        }
    }
}


__device__ __host__ inline uint32_t expand_bits(std::uint32_t v) noexcept
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

__device__ __host__ inline uint32_t hash_code(
    int type, double x, double y, double z, double resolution = 1024) noexcept
{
    x = std::min(std::max(x * resolution, 0.0), resolution - 1.0);
    y = std::min(std::max(y * resolution, 0.0), resolution - 1.0);
    z = std::min(std::max(z * resolution, 0.0), resolution - 1.0);


    //
    if(type == -1)
    {
        const uint32_t xx     = expand_bits(static_cast<uint32_t>(x));
        const uint32_t yy     = expand_bits(static_cast<uint32_t>(y));
        const uint32_t zz     = expand_bits(static_cast<uint32_t>(z));
        std::uint32_t  mchash = ((xx << 2) + (yy << 1) + zz);

        return mchash;
    }
    else if(type == 0)
    {
        return (((static_cast<uint32_t>(z) * 1024) + static_cast<uint32_t>(y)) * 1024)
               + static_cast<uint32_t>(x);
    }
    else if(type == 1)
    {
        return (((static_cast<uint32_t>(y) * 1024) + static_cast<uint32_t>(z)) * 1024)
               + static_cast<uint32_t>(x);
    }
    else if(type == 2)
    {
        return (((static_cast<uint32_t>(x) * 1024) + static_cast<uint32_t>(z)) * 1024)
               + static_cast<uint32_t>(y);
    }
    else if(type == 3)
    {
        return (((static_cast<uint32_t>(z) * 1024) + static_cast<uint32_t>(x)) * 1024)
               + static_cast<uint32_t>(y);
    }
    else if(type == 4)
    {
        return (((static_cast<uint32_t>(y) * 1024) + static_cast<uint32_t>(x)) * 1024)
               + static_cast<uint32_t>(z);
    }
    else
    {
        return (((static_cast<uint32_t>(x) * 1024) + static_cast<uint32_t>(y)) * 1024)
               + static_cast<uint32_t>(z);
    }
    //std::uint32_t mchash = (((static_cast<std::uint32_t>(z) * 1024) + static_cast<std::uint32_t>(y)) * 1024) + static_cast<std::uint32_t>(x);//((xx << 2) + (yy << 1) + zz);
    //return mchash;
}

__global__ void _partition_collision_triplets(const uint64_t* sort_hash,
                                              int*            abd_abd_offset,
                                              int*            abd_fem_offset,
                                              int*            fem_abd_offset,
                                              int*            fem_fem_offset,
                                              int             number)
{
    extern __shared__ int shared_hash[];
    unsigned int          idx = threadIdx.x + (blockDim.x * blockIdx.x);
    //if(idx == 0)
    //{
    //    *abd_abd_offset = -1;
    //    *abd_fem_offset = -1;
    //    *fem_abd_offset = -1;
    //    *fem_fem_offset = -1;
    //}
    int self_hash;
    if(idx < number)
    {
        self_hash                    = sort_hash[idx];
        shared_hash[threadIdx.x + 1] = self_hash;
        if(idx > 0 && threadIdx.x == 0)
        {
            shared_hash[0] = sort_hash[idx - 1];
        }
    }
    __syncthreads();
    if(idx < number)
    {
        int prior_hash = idx == 0 ? -1 : shared_hash[threadIdx.x];
        if(self_hash != prior_hash)
        {
            if(self_hash == 3)
            {
                *abd_abd_offset = idx;
            }
            else if(self_hash == 1)
            {
                *abd_fem_offset = idx;
            }
            else if(self_hash == 2)
            {
                *fem_abd_offset = idx;
            }
            else if(self_hash == 0)
            {
                *fem_fem_offset = idx;
            }
        }
    }
}

__global__ void _reorder_triplets(int*             row_ids_input,
                                  int*             col_ids_input,
                                  Eigen::Matrix3d* triplet_value_inpuit,
                                  int*             row_ids,
                                  int*             col_ids,
                                  Eigen::Matrix3d* triplet_value,
                                  const uint32_t*  sort_index,
                                  int              number)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= number)
        return;
    row_ids[idx]       = row_ids_input[sort_index[idx]];
    col_ids[idx]       = col_ids_input[sort_index[idx]];
    triplet_value[idx] = triplet_value_inpuit[sort_index[idx]];
}


uint64_t GIPC::getHashCode(double3 p, uint32_t i)
{
    uint64_t code = hash_code(-1, p.x, p.y, p.z);
    return (code << 32) | i;
}

__global__ void _calcTetMChash(uint64_t*       _MChash,
                               const double3*  _vertexes,
                               uint4*          tets,
                               const AABB*     _MaxBv,
                               const uint32_t* sortMapVertIndex,
                               int             number)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= number)
        return;

    tets[idx].x = sortMapVertIndex[tets[idx].x];
    tets[idx].y = sortMapVertIndex[tets[idx].y];
    tets[idx].z = sortMapVertIndex[tets[idx].z];
    tets[idx].w = sortMapVertIndex[tets[idx].w];

    double3 SceneSize = make_double3((*_MaxBv).upper.x - (*_MaxBv).lower.x,
                                     (*_MaxBv).upper.y - (*_MaxBv).lower.y,
                                     (*_MaxBv).upper.z - (*_MaxBv).lower.z);
    double3 centerP   = __GEIGEN__::__s_vec_multiply(
        __GEIGEN__::__add(
            __GEIGEN__::__add(_vertexes[tets[idx].x], _vertexes[tets[idx].y]),
            __GEIGEN__::__add(_vertexes[tets[idx].z], _vertexes[tets[idx].w])),
        0.25);
    double3 offset = make_double3(centerP.x - (*_MaxBv).lower.x,
                                  centerP.y - (*_MaxBv).lower.y,
                                  centerP.z - (*_MaxBv).lower.z);

    int type = 0;
    if(SceneSize.x > SceneSize.y && SceneSize.y > SceneSize.z)
    {
        type = 0;
    }
    else if(SceneSize.x > SceneSize.z && SceneSize.z > SceneSize.y)
    {
        type = 1;
    }
    else if(SceneSize.y > SceneSize.z && SceneSize.z > SceneSize.x)
    {
        type = 2;
    }
    else if(SceneSize.y > SceneSize.x && SceneSize.x > SceneSize.z)
    {
        type = 3;
    }
    else if(SceneSize.z > SceneSize.x && SceneSize.x > SceneSize.y)
    {
        type = 4;
    }
    else
    {
        type = 5;
    }

    //printf("%d   %f     %f     %f\n", offset.x, offset.y, offset.z);
    uint64_t mc32 = hash_code(type,
                              offset.x / SceneSize.x,
                              offset.y / SceneSize.y,
                              offset.z / SceneSize.z);
    uint64_t mc64 = ((mc32 << 32) | idx);
    //printf("morton code %d\n", mc64);
    _MChash[idx] = mc64;
}

__global__ void _updateTopology(uint4*          tets,
                                uint3*          tris,
                                const uint32_t* sortMapVertIndex,
                                int             traNumber,
                                int             triNumber)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx < traNumber)
    {

        tets[idx].x = sortMapVertIndex[tets[idx].x];
        tets[idx].y = sortMapVertIndex[tets[idx].y];
        tets[idx].z = sortMapVertIndex[tets[idx].z];
        tets[idx].w = sortMapVertIndex[tets[idx].w];
    }
    if(idx < triNumber)
    {
        tris[idx].x = sortMapVertIndex[tris[idx].x];
        tris[idx].y = sortMapVertIndex[tris[idx].y];
        tris[idx].z = sortMapVertIndex[tris[idx].z];
    }
}


__global__ void _updateVertexes(double3*                      o_vertexes,
                                const double3*                _vertexes,
                                double*                       tempM,
                                const double*                 mass,
                                __GEIGEN__::Matrix3x3d*       tempCons,
                                int*                          tempBtype,
                                const __GEIGEN__::Matrix3x3d* cons,
                                const int*                    bType,
                                const uint32_t*               sortIndex,
                                uint32_t*                     sortMapIndex,
                                int                           number)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= number)
        return;
    o_vertexes[idx]              = _vertexes[sortIndex[idx]];
    tempM[idx]                   = mass[sortIndex[idx]];
    tempCons[idx]                = cons[sortIndex[idx]];
    sortMapIndex[sortIndex[idx]] = idx;
    tempBtype[idx]               = bType[sortIndex[idx]];
    //printf("original idx: %d        new idx: %d\n", sortIndex[idx], idx);
}

__global__ void _updateTetrahedras(uint4*                        o_tetrahedras,
                                   uint4*                        tetrahedras,
                                   double*                       tempV,
                                   const double*                 volum,
                                   __GEIGEN__::Matrix3x3d*       tempDmInverse,
                                   const __GEIGEN__::Matrix3x3d* dmInverse,
                                   const uint32_t*               sortTetIndex,
                                   const uint32_t* sortMapVertIndex,
                                   int             number)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= number)
        return;
    //tetrahedras[idx].x = sortMapVertIndex[tetrahedras[idx].x];
    //tetrahedras[idx].y = sortMapVertIndex[tetrahedras[idx].y];
    //tetrahedras[idx].z = sortMapVertIndex[tetrahedras[idx].z];
    //tetrahedras[idx].w = sortMapVertIndex[tetrahedras[idx].w];
    o_tetrahedras[idx] = tetrahedras[sortTetIndex[idx]];
    tempV[idx]         = volum[sortTetIndex[idx]];
    tempDmInverse[idx] = dmInverse[sortTetIndex[idx]];
}

__global__ void _calcVertMChash(uint64_t* _MChash, const double3* _vertexes, const AABB* _MaxBv, int number)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= number)
        return;
    double3 SceneSize = make_double3((*_MaxBv).upper.x - (*_MaxBv).lower.x,
                                     (*_MaxBv).upper.y - (*_MaxBv).lower.y,
                                     (*_MaxBv).upper.z - (*_MaxBv).lower.z);
    double3 centerP   = _vertexes[idx];
    double3 offset    = make_double3(centerP.x - (*_MaxBv).lower.x,
                                  centerP.y - (*_MaxBv).lower.y,
                                  centerP.z - (*_MaxBv).lower.z);
    int     type      = -1;
    if(type >= 0)
    {
        if(SceneSize.x > SceneSize.y && SceneSize.y > SceneSize.z)
        {
            type = 0;
        }
        else if(SceneSize.x > SceneSize.z && SceneSize.z > SceneSize.y)
        {
            type = 1;
        }
        else if(SceneSize.y > SceneSize.z && SceneSize.z > SceneSize.x)
        {
            type = 2;
        }
        else if(SceneSize.y > SceneSize.x && SceneSize.x > SceneSize.z)
        {
            type = 3;
        }
        else if(SceneSize.z > SceneSize.x && SceneSize.x > SceneSize.y)
        {
            type = 4;
        }
        else
        {
            type = 5;
        }
    }

    //printf("minSize %f     %f     %f\n", SceneSize.x, SceneSize.y, SceneSize.z);
    uint64_t mc32 = hash_code(type,
                              offset.x / SceneSize.x,
                              offset.y / SceneSize.y,
                              offset.z / SceneSize.z);
    uint64_t mc64 = ((mc32 << 32) | idx);
    //printf("morton code %lld\n", mc64);
    _MChash[idx] = mc64;
}

__device__ __forceinline__ double _max_prop_nan(double a, double b)
{
    if(isnan(a)) return a;
    if(isnan(b)) return b;
    return (a > b) ? a : b;
}

__global__ void _reduct_max_double3_to_double(const double3* _double3Dim, double* _double1Dim, int number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    // Inactive lanes must still participate in both barriers and full-warp
    // shuffles. The former early return made every non-full final block
    // undefined; calcMinMovement hits this twice for almost every mesh size.
    double temp = 0.0;
    if(idx < number)
    {
        double3 tempMove = _double3Dim[idx];
        temp = _max_prop_nan(_max_prop_nan(fabs(tempMove.x), fabs(tempMove.y)), fabs(tempMove.z));
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp, i);
        temp           = _max_prop_nan(temp, tempMin);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId == 0)
    {
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        for(int i = 1; i < 32; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp, i);
            temp           = _max_prop_nan(temp, tempMin);
        }
        if(warpTid == 0)
            _double1Dim[blockIdx.x] = temp;
    }
}

__global__ void _reduct_min_double(double* _double1Dim, int number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    // Every thread must reach the block barriers. DBL_MAX is the neutral value
    // for inactive lanes in the final partial block.
    double temp = (idx < number) ? _double1Dim[idx] : DBL_MAX;

    __threadfence();


    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp, i);
        temp           = std::min(temp, tempMin);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId == 0)
    {
        temp = (warpTid < warpNum) ? tep[warpTid] : DBL_MAX;
        for(int i = 1; i < 32; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp, i);
            temp           = std::min(temp, tempMin);
        }
        if(warpTid == 0)
            _double1Dim[blockIdx.x] = temp;
    }
}

__global__ void _reduct_M_double2(double2* _double2Dim, int number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double2 sdata[];

    double2 temp = idx < number ? _double2Dim[idx] : make_double2(0.0, 0.0);

    __threadfence();


    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp.x, i);
        double tempMax = __shfl_down_sync(0xffffffff, temp.y, i);
        temp.x         = std::max(temp.x, tempMin);
        temp.y         = std::max(temp.y, tempMax);
    }
    if(warpTid == 0)
    {
        sdata[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? sdata[warpTid] : make_double2(0.0, 0.0);

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp.x, i);
            double tempMax = __shfl_down_sync(0xffffffff, temp.y, i);
            temp.x         = std::max(temp.x, tempMin);
            temp.y         = std::max(temp.y, tempMax);
        }
    }
    if(threadIdx.x == 0)
    {
        _double2Dim[blockIdx.x] = temp;
    }
}

__global__ void _reduct_max_double(double* _double1Dim, int number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp = (idx < number) ? _double1Dim[idx] : -DBL_MAX;

    __threadfence();


    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMax = __shfl_down_sync(0xffffffff, temp, i);
        temp           = _max_prop_nan(temp, tempMax);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId == 0)
    {
        temp = (warpTid < warpNum) ? tep[warpTid] : -DBL_MAX;
        for(int i = 1; i < 32; i = (i << 1))
        {
            double tempMax = __shfl_down_sync(0xffffffff, temp, i);
            temp           = _max_prop_nan(temp, tempMax);
        }
        if(warpTid == 0)
            _double1Dim[blockIdx.x] = temp;
    }
}

__device__ double __cal_Barrier_energy(const double3* _vertexes,
                                       const double3* _rest_vertexes,
                                       int4           MMCVIDI,
                                       double         _Kappa,
                                       double         _dHat)
{
    double dHat_sqrt = sqrt(_dHat);
    double dHat      = _dHat;
    double Kappa     = _Kappa;
    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w >= 0)
        {
            double dis;
            _d_EE(_vertexes[MMCVIDI.x],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            double I5 = dis / dHat;

            double lenE = (dis - dHat);
#if (RANK == 1)
            return -Kappa * lenE * lenE * log(I5);
#elif (RANK == 2)
            return Kappa * lenE * lenE * log(I5) * log(I5);
#elif (RANK == 3)
            return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5);
#elif (RANK == 4)
            return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5);
#elif (RANK == 5)
            return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5) * log(I5);
#elif (RANK == 6)
            return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5)
                   * log(I5) * log(I5);
#endif
        }
        else
        {
            //return 0;
            MMCVIDI.w = -MMCVIDI.w - 1;
            double3 v0 =
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[MMCVIDI.x]);
            double3 v1 =
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.z]);
            double c = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1)) /*/ __GEIGEN__::__norm(v0)*/;
            double I1 = c * c;
            if(I1 == 0)
                return 0;
            double dis;
            _d_EE(_vertexes[MMCVIDI.x],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            double I2    = dis / dHat;
            double eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x],
                                        _rest_vertexes[MMCVIDI.y],
                                        _rest_vertexes[MMCVIDI.z],
                                        _rest_vertexes[MMCVIDI.w]);
#if (RANK == 1)
            double Energy = Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                            * -(dHat - dHat * I2) * (dHat - dHat * I2) * log(I2);
#elif (RANK == 2)
            double Energy =
                Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2) * log(I2);
#elif (RANK == 4)
            double Energy = Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                            * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2)
                            * log(I2) * log(I2) * log(I2);
#elif (RANK == 6)
            double Energy = Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                            * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2)
                            * log(I2) * log(I2) * log(I2) * log(I2) * log(I2);
#endif
            if(Energy < 0)
                printf("I am pee\n");
            return Energy;
        }
    }
    else
    {
        int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.z = -MMCVIDI.z - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;
                MMCVIDI.x = v0I;

                double3 v0 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.x]);
                double3 v1 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.y]);
                double c = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1)) /*/ __GEIGEN__::__norm(v0)*/;
                double I1 = c * c;
                if(I1 == 0)
                    return 0;
                double dis;
                _d_PP(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], dis);
                double I2    = dis / dHat;
                double eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x],
                                            _rest_vertexes[MMCVIDI.z],
                                            _rest_vertexes[MMCVIDI.y],
                                            _rest_vertexes[MMCVIDI.w]);
#if (RANK == 1)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * -(dHat - dHat * I2) * (dHat - dHat * I2) * log(I2);
#elif (RANK == 2)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2) * log(I2);
#elif (RANK == 4)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2)
                    * log(I2) * log(I2) * log(I2);
#elif (RANK == 6)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2)
                    * log(I2) * log(I2) * log(I2) * log(I2) * log(I2);
#endif
                if(Energy < 0)
                    printf("I am pp\n");
                return Energy;
            }
            else
            {
                double dis;
                _d_PP(_vertexes[v0I], _vertexes[MMCVIDI.y], dis);
                double I5 = dis / dHat;

                double lenE = (dis - dHat);
#if (RANK == 1)
                return -Kappa * lenE * lenE * log(I5);
#elif (RANK == 2)
                return Kappa * lenE * lenE * log(I5) * log(I5);
#elif (RANK == 3)
                return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5);
#elif (RANK == 4)
                return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5);
#elif (RANK == 5)
                return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5)
                       * log(I5) * log(I5);
#elif (RANK == 6)
                return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5)
                       * log(I5) * log(I5) * log(I5);
#endif
            }
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                //MMCVIDI.z = -MMCVIDI.z - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;
                MMCVIDI.x = v0I;

                double3 v0 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.x]);
                double3 v1 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.y]);
                double c = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1)) /*/ __GEIGEN__::__norm(v0)*/;
                double I1 = c * c;
                if(I1 == 0)
                    return 0;
                double dis;
                _d_PE(_vertexes[MMCVIDI.x],
                      _vertexes[MMCVIDI.y],
                      _vertexes[MMCVIDI.z],
                      dis);
                double I2    = dis / dHat;
                double eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x],
                                            _rest_vertexes[MMCVIDI.w],
                                            _rest_vertexes[MMCVIDI.y],
                                            _rest_vertexes[MMCVIDI.z]);
#if (RANK == 1)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * -(dHat - dHat * I2) * (dHat - dHat * I2) * log(I2);
#elif (RANK == 2)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2) * log(I2);
#elif (RANK == 4)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2)
                    * log(I2) * log(I2) * log(I2);
#elif (RANK == 6)
                double Energy =
                    Kappa * (-(1 / (eps_x * eps_x)) * I1 * I1 + (2 / eps_x) * I1)
                    * (dHat - dHat * I2) * (dHat - dHat * I2) * log(I2)
                    * log(I2) * log(I2) * log(I2) * log(I2) * log(I2);
#endif
                if(Energy < 0)
                    printf("I am ppe\n");
                return Energy;
            }
            else
            {
                double dis;
                _d_PE(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dis);
                double I5 = dis / dHat;

                double lenE = (dis - dHat);
#if (RANK == 1)
                return -Kappa * lenE * lenE * log(I5);
#elif (RANK == 2)
                return Kappa * lenE * lenE * log(I5) * log(I5);
#elif (RANK == 3)
                return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5);
#elif (RANK == 4)
                return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5);
#elif (RANK == 5)
                return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5)
                       * log(I5) * log(I5);
#elif (RANK == 6)
                return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5)
                       * log(I5) * log(I5) * log(I5);
#endif
            }
        }
        else
        {
            double dis;
            _d_PT(_vertexes[v0I],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            double I5 = dis / dHat;

            double lenE = (dis - dHat);
#if (RANK == 1)
            return -Kappa * lenE * lenE * log(I5);
#elif (RANK == 2)
            return Kappa * lenE * lenE * log(I5) * log(I5);
#elif (RANK == 3)
            return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5);
#elif (RANK == 4)
            return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5);
#elif (RANK == 5)
            return -Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5) * log(I5);
#elif (RANK == 6)
            return Kappa * lenE * lenE * log(I5) * log(I5) * log(I5) * log(I5)
                   * log(I5) * log(I5);
#endif
        }
    }
}

__device__ bool segTriIntersect(const double3& ve0,
                                const double3& ve1,
                                const double3& vt0,
                                const double3& vt1,
                                const double3& vt2)
{

    //printf("check for tri and lines\n");

    __GEIGEN__::Matrix3x3d coefMtr;
    double3                col0 = __GEIGEN__::__minus(vt1, vt0);
    double3                col1 = __GEIGEN__::__minus(vt2, vt0);
    double3                col2 = __GEIGEN__::__minus(ve0, ve1);

    __GEIGEN__::__set_Mat_val_column(coefMtr, col0, col1, col2);

    double3 n = __GEIGEN__::__v_vec_cross(col0, col1);
    if(__GEIGEN__::__v_vec_dot(n, __GEIGEN__::__minus(ve0, vt0))
           * __GEIGEN__::__v_vec_dot(n, __GEIGEN__::__minus(ve1, vt0))
       > 0)
    {
        return false;
    }

    double det = __GEIGEN__::__Determiant(coefMtr);

    if(abs(det) < 1e-20)
    {
        return false;
    }

    __GEIGEN__::Matrix3x3d D1, D2, D3;
    double3                b = __GEIGEN__::__minus(ve0, vt0);

    __GEIGEN__::__set_Mat_val_column(D1, b, col1, col2);
    __GEIGEN__::__set_Mat_val_column(D2, col0, b, col2);
    __GEIGEN__::__set_Mat_val_column(D3, col0, col1, b);

    double uvt[3];
    uvt[0] = __GEIGEN__::__Determiant(D1) / det;
    uvt[1] = __GEIGEN__::__Determiant(D2) / det;
    uvt[2] = __GEIGEN__::__Determiant(D3) / det;

    if(uvt[0] >= 0.0 && uvt[1] >= 0.0 && uvt[0] + uvt[1] <= 1.0 && uvt[2] >= 0.0
       && uvt[2] <= 1.0)
    {
        return true;
    }
    else
    {
        return false;
    }
}

__device__ __host__ inline bool _overlap(const AABB& lhs, const AABB& rhs, const double& gapL) noexcept
{
    if((rhs.lower.x - lhs.upper.x) >= gapL || (lhs.lower.x - rhs.upper.x) >= gapL)
        return false;
    if((rhs.lower.y - lhs.upper.y) >= gapL || (lhs.lower.y - rhs.upper.y) >= gapL)
        return false;
    if((rhs.lower.z - lhs.upper.z) >= gapL || (lhs.lower.z - rhs.upper.z) >= gapL)
        return false;
    return true;
}

__device__ double _selfConstraintVal(const double3* vertexes, const int4& active)
{
    double val;
    if(active.x >= 0)
    {
        if(active.w >= 0)
        {
            _d_EE(vertexes[active.x],
                  vertexes[active.y],
                  vertexes[active.z],
                  vertexes[active.w],
                  val);
        }
        else
        {
            _d_EE(vertexes[active.x],
                  vertexes[active.y],
                  vertexes[active.z],
                  vertexes[-active.w - 1],
                  val);
        }
    }
    else
    {
        if(active.z < 0)
        {
            if(active.y < 0)
            {
                _d_PP(vertexes[-active.x - 1], vertexes[-active.y - 1], val);
            }
            else
            {
                _d_PP(vertexes[-active.x - 1], vertexes[active.y], val);
            }
        }
        else if(active.w < 0)
        {
            if(active.y < 0)
            {
                _d_PE(vertexes[-active.x - 1],
                      vertexes[-active.y - 1],
                      vertexes[active.z],
                      val);
            }
            else
            {
                _d_PE(
                    vertexes[-active.x - 1], vertexes[active.y], vertexes[active.z], val);
            }
        }
        else
        {
            _d_PT(vertexes[-active.x - 1],
                  vertexes[active.y],
                  vertexes[active.z],
                  vertexes[active.w],
                  val);
        }
    }
    return val;
}

__device__ double _computeInjectiveStepSize_3d(const double3*  verts,
                                               const double3*  mv,
                                               const uint32_t& v0,
                                               const uint32_t& v1,
                                               const uint32_t& v2,
                                               const uint32_t& v3,
                                               double          ratio,
                                               double          errorRate)
{

    double x1, x2, x3, x4, y1, y2, y3, y4, z1, z2, z3, z4;
    double p1, p2, p3, p4, q1, q2, q3, q4, r1, r2, r3, r4;
    double a, b, c, d, t;


    x1 = verts[v0].x;
    x2 = verts[v1].x;
    x3 = verts[v2].x;
    x4 = verts[v3].x;

    y1 = verts[v0].y;
    y2 = verts[v1].y;
    y3 = verts[v2].y;
    y4 = verts[v3].y;

    z1 = verts[v0].z;
    z2 = verts[v1].z;
    z3 = verts[v2].z;
    z4 = verts[v3].z;

    int _3Fii0 = v0 * 3;
    int _3Fii1 = v1 * 3;
    int _3Fii2 = v2 * 3;
    int _3Fii3 = v3 * 3;

    p1 = -mv[v0].x;
    p2 = -mv[v1].x;
    p3 = -mv[v2].x;
    p4 = -mv[v3].x;

    q1 = -mv[v0].y;
    q2 = -mv[v1].y;
    q3 = -mv[v2].y;
    q4 = -mv[v3].y;

    r1 = -mv[v0].z;
    r2 = -mv[v1].z;
    r3 = -mv[v2].z;
    r4 = -mv[v3].z;

    a = -p1 * q2 * r3 + p1 * r2 * q3 + q1 * p2 * r3 - q1 * r2 * p3 - r1 * p2 * q3
        + r1 * q2 * p3 + p1 * q2 * r4 - p1 * r2 * q4 - q1 * p2 * r4 + q1 * r2 * p4
        + r1 * p2 * q4 - r1 * q2 * p4 - p1 * q3 * r4 + p1 * r3 * q4 + q1 * p3 * r4
        - q1 * r3 * p4 - r1 * p3 * q4 + r1 * q3 * p4 + p2 * q3 * r4 - p2 * r3 * q4
        - q2 * p3 * r4 + q2 * r3 * p4 + r2 * p3 * q4 - r2 * q3 * p4;
    b = -x1 * q2 * r3 + x1 * r2 * q3 + y1 * p2 * r3 - y1 * r2 * p3 - z1 * p2 * q3
        + z1 * q2 * p3 + x2 * q1 * r3 - x2 * r1 * q3 - y2 * p1 * r3
        + y2 * r1 * p3 + z2 * p1 * q3 - z2 * q1 * p3 - x3 * q1 * r2
        + x3 * r1 * q2 + y3 * p1 * r2 - y3 * r1 * p2 - z3 * p1 * q2 + z3 * q1 * p2
        + x1 * q2 * r4 - x1 * r2 * q4 - y1 * p2 * r4 + y1 * r2 * p4 + z1 * p2 * q4
        - z1 * q2 * p4 - x2 * q1 * r4 + x2 * r1 * q4 + y2 * p1 * r4 - y2 * r1 * p4
        - z2 * p1 * q4 + z2 * q1 * p4 + x4 * q1 * r2 - x4 * r1 * q2 - y4 * p1 * r2
        + y4 * r1 * p2 + z4 * p1 * q2 - z4 * q1 * p2 - x1 * q3 * r4 + x1 * r3 * q4
        + y1 * p3 * r4 - y1 * r3 * p4 - z1 * p3 * q4 + z1 * q3 * p4 + x3 * q1 * r4
        - x3 * r1 * q4 - y3 * p1 * r4 + y3 * r1 * p4 + z3 * p1 * q4 - z3 * q1 * p4
        - x4 * q1 * r3 + x4 * r1 * q3 + y4 * p1 * r3 - y4 * r1 * p3 - z4 * p1 * q3
        + z4 * q1 * p3 + x2 * q3 * r4 - x2 * r3 * q4 - y2 * p3 * r4 + y2 * r3 * p4
        + z2 * p3 * q4 - z2 * q3 * p4 - x3 * q2 * r4 + x3 * r2 * q4 + y3 * p2 * r4
        - y3 * r2 * p4 - z3 * p2 * q4 + z3 * q2 * p4 + x4 * q2 * r3 - x4 * r2 * q3
        - y4 * p2 * r3 + y4 * r2 * p3 + z4 * p2 * q3 - z4 * q2 * p3;
    c = -x1 * y2 * r3 + x1 * z2 * q3 + x1 * y3 * r2 - x1 * z3 * q2 + y1 * x2 * r3
        - y1 * z2 * p3 - y1 * x3 * r2 + y1 * z3 * p2 - z1 * x2 * q3
        + z1 * y2 * p3 + z1 * x3 * q2 - z1 * y3 * p2 - x2 * y3 * r1
        + x2 * z3 * q1 + y2 * x3 * r1 - y2 * z3 * p1 - z2 * x3 * q1 + z2 * y3 * p1
        + x1 * y2 * r4 - x1 * z2 * q4 - x1 * y4 * r2 + x1 * z4 * q2 - y1 * x2 * r4
        + y1 * z2 * p4 + y1 * x4 * r2 - y1 * z4 * p2 + z1 * x2 * q4 - z1 * y2 * p4
        - z1 * x4 * q2 + z1 * y4 * p2 + x2 * y4 * r1 - x2 * z4 * q1 - y2 * x4 * r1
        + y2 * z4 * p1 + z2 * x4 * q1 - z2 * y4 * p1 - x1 * y3 * r4 + x1 * z3 * q4
        + x1 * y4 * r3 - x1 * z4 * q3 + y1 * x3 * r4 - y1 * z3 * p4 - y1 * x4 * r3
        + y1 * z4 * p3 - z1 * x3 * q4 + z1 * y3 * p4 + z1 * x4 * q3 - z1 * y4 * p3
        - x3 * y4 * r1 + x3 * z4 * q1 + y3 * x4 * r1 - y3 * z4 * p1 - z3 * x4 * q1
        + z3 * y4 * p1 + x2 * y3 * r4 - x2 * z3 * q4 - x2 * y4 * r3 + x2 * z4 * q3
        - y2 * x3 * r4 + y2 * z3 * p4 + y2 * x4 * r3 - y2 * z4 * p3 + z2 * x3 * q4
        - z2 * y3 * p4 - z2 * x4 * q3 + z2 * y4 * p3 + x3 * y4 * r2 - x3 * z4 * q2
        - y3 * x4 * r2 + y3 * z4 * p2 + z3 * x4 * q2 - z3 * y4 * p2;
    d = (ratio)
        * (x1 * z2 * y3 - x1 * y2 * z3 + y1 * x2 * z3 - y1 * z2 * x3 - z1 * x2 * y3
           + z1 * y2 * x3 + x1 * y2 * z4 - x1 * z2 * y4 - y1 * x2 * z4 + y1 * z2 * x4
           + z1 * x2 * y4 - z1 * y2 * x4 - x1 * y3 * z4 + x1 * z3 * y4 + y1 * x3 * z4
           - y1 * z3 * x4 - z1 * x3 * y4 + z1 * y3 * x4 + x2 * y3 * z4 - x2 * z3 * y4
           - y2 * x3 * z4 + y2 * z3 * x4 + z2 * x3 * y4 - z2 * y3 * x4);


    //printf("a b c d:   %f  %f  %f  %f     %f     %f,    id0, id1, id2, id3:  %d  %d  %d  %d\n", a, b, c, d, ratio, errorRate, v0, v1, v2, v3);
    if(abs(a) <= errorRate /** errorRate*/)
    {
        if(abs(b) <= errorRate /** errorRate*/)
        {
            if(false && abs(c) <= errorRate)
            {
                t = 1;
            }
            else
            {
                t = -d / c;
            }
        }
        else
        {
            double desc = c * c - 4 * b * d;
            if(desc > 0)
            {
                t = (-c - sqrt(desc)) / (2 * b);
                if(t < 0)
                    t = (-c + sqrt(desc)) / (2 * b);
            }
            else
                t = 1;
        }
    }
    else
    {
        //double results[3];
        //int number = 0;
        //__GEIGEN__::__NewtonSolverForCubicEquation(a, b, c, d, results, number, errorRate);

        //t = 1;
        //for (int index = 0;index < number;index++) {
        //    if (results[index] > 0 && results[index] < t) {
        //        t = results[index];
        //    }
        //}
        //zs::complex<double> i(0, 1);
        //zs::complex<double> delta0(b * b - 3 * a * c, 0);
        //zs::complex<double> delta1(2 * b * b * b - 9 * a * b * c + 27 * a * a * d, 0);
        //zs::complex<double> C =
        //    pow((delta1 + sqrt(delta1 * delta1 - 4.0 * delta0 * delta0 * delta0)) / 2.0,
        //        1.0 / 3.0);
        //if(abs(C) == 0.0)
        //{
        //    // a corner case listed by wikipedia found by our collaborate from another project
        //    C = pow((delta1 - sqrt(delta1 * delta1 - 4.0 * delta0 * delta0 * delta0)) / 2.0,
        //            1.0 / 3.0);
        //}

        //zs::complex<double> u2 = (-1.0 + sqrt(3.0) * i) / 2.0;
        //zs::complex<double> u3 = (-1.0 - sqrt(3.0) * i) / 2.0;

        //zs::complex<double> t1 = (b + C + delta0 / C) / (-3.0 * a);
        //zs::complex<double> t2 = (b + u2 * C + delta0 / (u2 * C)) / (-3.0 * a);
        //zs::complex<double> t3 = (b + u3 * C + delta0 / (u3 * C)) / (-3.0 * a);
        //t                      = -1;
        //if((abs(imag(t1)) < errorRate /** errorRate*/) && (real(t1) > 0))
        //    t = real(t1);
        //if((abs(imag(t2)) < errorRate /** errorRate*/) && (real(t2) > 0)
        //   && ((real(t2) < t) || (t < 0)))
        //    t = real(t2);
        //if((abs(imag(t3)) < errorRate /** errorRate*/) && (real(t3) > 0)
        //   && ((real(t3) < t) || (t < 0)))
        //    t = real(t3);
    }
    if(t <= 0)
        t = 1;
    return t;
}

__device__ double __cal_Friction_gd_energy(const double3* _vertexes,
                                           const double3* _o_vertexes,
                                           const double3* _normal,
                                           uint32_t       gidx,
                                           double         dt,
                                           double         lastH,
                                           double         eps,
                                           double3 anchor = make_double3(0., 0., 0.))
{

    double3 normal = *_normal;
    double3 Vdiff  = __GEIGEN__::__minus(_vertexes[gidx], _o_vertexes[gidx]);
    Vdiff          = __GEIGEN__::__add(Vdiff, anchor);   // [fric-anchor]
    double3 VProj  = __GEIGEN__::__minus(
        Vdiff, __GEIGEN__::__s_vec_multiply(normal, __GEIGEN__::__v_vec_dot(Vdiff, normal)));
    double VProjMag2 = __GEIGEN__::__squaredNorm(VProj);
    // [v0.9.4] Smooth C2 cubic clamping matching self-friction (FrictionUtils.cuh, SFCLAMPING_ORDER=1).
    // Eliminates the discontinuous Hessian jump at ||VProj|| == eps that caused line-search backtracking spikes.
    double f0_0;
    Friction::f0_SF(0.0, eps, f0_0);
    if(VProjMag2 > eps * eps)
    {
        return lastH * (sqrt(VProjMag2) - f0_0);
    }
    else
    {
        double f0;
        Friction::f0_SF(VProjMag2, eps, f0);
        return lastH * (f0 - f0_0);
    }
}


__device__ double __cal_Friction_energy(const double3*         _vertexes,
                                        const double3*         _o_vertexes,
                                        int4                   MMCVIDI,
                                        double                 dt,
                                        double2                distCoord,
                                        __GEIGEN__::Matrix3x2d tanBasis,
                                        double                 lastH,
                                        double                 fricDHat,
                                        double                 eps,
                                        double3 anchor = make_double3(0., 0., 0.))
{
    double3 relDX3D;
    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w >= 0)
        {
            Friction::computeRelDX_EE(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
                distCoord.x,
                distCoord.y,
                relDX3D);
        }
    }
    else
    {
        int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y >= 0)
            {
                Friction::computeRelDX_PP(
                    __GEIGEN__::__minus(_vertexes[v0I], _o_vertexes[v0I]),
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.y],
                                        _o_vertexes[MMCVIDI.y]),
                    relDX3D);
            }
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y >= 0)
            {
                Friction::computeRelDX_PE(
                    __GEIGEN__::__minus(_vertexes[v0I], _o_vertexes[v0I]),
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.y],
                                        _o_vertexes[MMCVIDI.y]),
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.z],
                                        _o_vertexes[MMCVIDI.z]),
                    distCoord.x,
                    relDX3D);
            }
        }
        else
        {
            Friction::computeRelDX_PT(
                __GEIGEN__::__minus(_vertexes[v0I], _o_vertexes[v0I]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
                distCoord.x,
                distCoord.y,
                relDX3D);
        }
    }
    relDX3D = __GEIGEN__::__add(relDX3D, anchor);   // [fric-anchor]
    __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis);
    double                 relDXSqNorm =
        __GEIGEN__::__squaredNorm(__GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D));
    if(relDXSqNorm > fricDHat)
    {
        return lastH * sqrt(relDXSqNorm);
    }
    else
    {
        double f0;
        Friction::f0_SF(relDXSqNorm, eps, f0);
        return lastH * f0;
    }
}

// [per-body friction] Per-pair mu from the per-vertex table. A contact pair
// couples two primitives; each primitive lives on ONE body, so one
// representative vertex per side carries the side's mu exactly:
//   EE  (x>=0):            edges (x,y)-(z,w)   -> reps x and z
//   PT/PE/PP (x<0, enc.):  point -x-1 vs prim  -> reps -x-1 and y (decoded)
// Combine = geometric mean (PhysX-style multiplicative feel; symmetric).
// vmu == nullptr -> feature off, return the scalar fallback (legacy path).
// [per-body friction] weight of the friction energy slots. The friction gradient and Hessian read the per-vertex mu
// tables directly whenever they exist, so the energy has to as well: with a zero global rate (water's ground_mu 0.3 in
// a scene whose Config has no friction) the weight 0 dropped the energy but kept the force, which left a gradient with
// no energy behind it -- Newton directions that are not descent directions and line searches that stall at the cap.
static bool g_liq_fd_after_exhaust = false;   // LIQ_FD_ON_EXHAUST: probe the iteration after a line-search exhaustion
static inline double fric_energy_rate(double global_rate, const double* vert_mu)
{
    if(getenv("STIFF_SKIP_FRIC")) return 0.0;   // that switch drops the friction gradient / Hessian: drop the energy with them
    return (vert_mu && !(global_rate > 0.0)) ? 1.0 : global_rate;
}

__device__ __forceinline__ double _pair_mu(const int4 v, const double* vmu, double fallback)
{
    if(!vmu)
        return fallback;
    int a, b;
    if(v.x >= 0) { a = v.x; b = v.z; }
    else
    {
        a = -v.x - 1;
        b = (v.y >= 0) ? v.y : -v.y - 1;
    }
    return sqrt(vmu[a] * vmu[b]);
}

// [per-body / per-pair contact stiffness (contact_tabular)]
// 48-byte constant-memory descriptor (fits in 1 x 64B symbol_cache ring slot).
struct BodyKappaConstDesc
{
    const int*    point_body_id;
    const double* body_scale;
    const double* body_gd_scale;
    const int*    body_role;
    const double* pair_table;
    int           n_bodies;
    int           enabled;
};

__device__ __constant__ BodyKappaConstDesc g_body_kappa_desc = {nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0};

__device__ __forceinline__ double _pair_kappa_scale(const int4 v)
{
    if(!g_body_kappa_desc.enabled)
        return 1.0;
    int va, vb;
    if(v.x >= 0) { va = v.x; vb = v.z; }
    else
    {
        va = -v.x - 1;
        vb = (v.y >= 0) ? v.y : (-v.y - 1);
    }
    const int n  = g_body_kappa_desc.n_bodies;
    const int ba = g_body_kappa_desc.point_body_id[va];
    const int bb = g_body_kappa_desc.point_body_id[vb];
    if(ba < 0 || bb < 0 || ba >= n || bb >= n)
        return 1.0;
    if(g_body_kappa_desc.pair_table)
    {
        const double ov = g_body_kappa_desc.pair_table[ba * n + bb];
        if(ov > 0.0)
            return ov;
    }
    const double sa = g_body_kappa_desc.body_scale[ba];
    if(ba == bb)
        return sa;
    const double sb = g_body_kappa_desc.body_scale[bb];
    // Series-compliance contact rule (matches libuipc contact_tabular split stiffness):
    // when a compliant cloth/FEM body (s_b < 1) contacts any stiffer body (Fixed OR Free ABD),
    // the effective barrier stiffness is governed by the softer body min(s_a, s_b).
    return (sa < sb) ? sa : sb;
}

__device__ __forceinline__ double _gd_kappa_scale(int gidx)
{
    if(!g_body_kappa_desc.enabled)
        return 1.0;
    const int b = g_body_kappa_desc.point_body_id[gidx];
    if(b < 0 || b >= g_body_kappa_desc.n_bodies)
        return 1.0;
    return g_body_kappa_desc.body_gd_scale[b];
}

__global__ void _calFrictionHessian_gd(const double3*   _vertexes,
                                       const double3*   _o_vertexes,
                                       const double3*   _normal,
                                       const uint32_t*  _last_collisionPair_gd,
                                       Eigen::Matrix3d* triplet_values,
                                       int*             row_ids,
                                       int*             col_ids,
                                       int              number,
                                       double           dt,
                                       double           eps2,
                                       double*          lastH,
                                       int              global_offset,
                                       double           coef,
                                       const double*    vert_mu_gd)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double                 eps           = sqrt(eps2);
    unsigned int           gidx          = _last_collisionPair_gd[idx];
    double                 multiplier_vI =
        (vert_mu_gd ? vert_mu_gd[gidx] : coef) * lastH[idx];  // [per-body friction]
    __GEIGEN__::Matrix3x3d H_vI;

    double3 Vdiff  = __GEIGEN__::__minus(_vertexes[gidx], _o_vertexes[gidx]);
    if(g_fric_anchor_gd_d) Vdiff = __GEIGEN__::__add(Vdiff, g_fric_anchor_gd_d[idx]);   // [fric-anchor]
    double3 normal = *_normal;
    double3 VProj  = __GEIGEN__::__minus(
        Vdiff, __GEIGEN__::__s_vec_multiply(normal, __GEIGEN__::__v_vec_dot(Vdiff, normal)));
    double VProjMag2 = __GEIGEN__::__squaredNorm(VProj);

    // Build tangent basis from ground normal (works for any orientation).
    double3 t1, t2;
    {
        double3 ref = make_double3(1.0, 0.0, 0.0);
        if(fabs(normal.x) > 0.9)
            ref = make_double3(0.0, 1.0, 0.0);
        t1 = __GEIGEN__::__v_vec_cross(normal, ref);
        double t1_len = sqrt(__GEIGEN__::__squaredNorm(t1));
        t1 = __GEIGEN__::__s_vec_multiply(t1, 1.0 / t1_len);
        t2 = __GEIGEN__::__v_vec_cross(normal, t1);
    }

    double2 relDX = make_double2(__GEIGEN__::__v_vec_dot(t1, VProj),
                                 __GEIGEN__::__v_vec_dot(t2, VProj));
    double  relDXSqNorm = relDX.x * relDX.x + relDX.y * relDX.y;

    __GEIGEN__::Matrix2x2d projH;

    // [v0.9.4] Exact analytical PSD 2x2 tangent Hessian for C2 cubic ground friction.
    // Continuous across ||relDX|| == eps (radial eig -> 0, tangential eig -> multiplier/eps).
    if(relDXSqNorm > eps2)
    {
        double inv_u  = 1.0 / sqrt(relDXSqNorm);
        double ux     = relDX.x * inv_u;
        double uy     = relDX.y * inv_u;
        double c      = multiplier_vI * inv_u;
        projH.m[0][0] = c * (uy * uy);
        projH.m[0][1] = -c * (ux * uy);
        projH.m[1][0] = projH.m[0][1];
        projH.m[1][1] = c * (ux * ux);
    }
    else
    {
        double f1_div, f2;
        Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div);
        Friction::f2_SF(relDXSqNorm, eps, f2);
        f1_div = fmax(f1_div, 0.0);
        f2     = fmax(f2, 0.0);
        if(relDXSqNorm > 0.0 && f2 != f1_div)
        {
            double diff_over_u2 = (f1_div - f2) / relDXSqNorm;
            projH.m[0][0] = multiplier_vI * (f1_div - diff_over_u2 * relDX.x * relDX.x);
            projH.m[0][1] = multiplier_vI * (-diff_over_u2 * relDX.x * relDX.y);
            projH.m[1][0] = projH.m[0][1];
            projH.m[1][1] = multiplier_vI * (f1_div - diff_over_u2 * relDX.y * relDX.y);
        }
        else
        {
            projH.m[0][0] = multiplier_vI * f1_div;
            projH.m[0][1] = 0.0;
            projH.m[1][0] = 0.0;
            projH.m[1][1] = multiplier_vI * f1_div;
        }
    }

    // Map 2x2 tangent-space Hessian back to 3x3: H = T * projH * T^T
    // where T = [t1 | t2] is a 3x2 matrix.
    // H_ij = sum_ab t_i^a * projH_ab * t_j^b
    double t1a[3] = {t1.x, t1.y, t1.z};
    double t2a[3] = {t2.x, t2.y, t2.z};
    double h[3][3];
    for(int i = 0; i < 3; i++)
    {
        for(int j = 0; j < 3; j++)
        {
            h[i][j] = t1a[i] * projH.m[0][0] * t1a[j]
                     + t1a[i] * projH.m[0][1] * t2a[j]
                     + t2a[i] * projH.m[1][0] * t1a[j]
                     + t2a[i] * projH.m[1][1] * t2a[j];
        }
    }
    __GEIGEN__::__set_Mat_val(H_vI,
                              h[0][0], h[0][1], h[0][2],
                              h[1][0], h[1][1], h[1][2],
                              h[2][0], h[2][1], h[2][2]);

    write_triplet<3, 3>(triplet_values, row_ids, col_ids, &gidx, H_vI.m, global_offset + idx);
}

__global__ void _calFrictionHessian(const double3*          _vertexes,
                                    const double3*          _o_vertexes,
                                    const int4*             _last_collisionPair,
                                    Eigen::Matrix3d*        triplet_values,
                                    int*                    row_ids,
                                    int*                    col_ids,
                                    uint32_t*               _cpNum,
                                    int                     number,
                                    double                  dt,
                                    double2*                distCoord,
                                    __GEIGEN__::Matrix3x2d* tanBasis,
                                    double                  eps2,
                                    double*                 lastH,
                                    double                  coef,
                                    const double*           vert_mu,
                                    int                     cd_offset4,
                                    int                     cd_offset3,
                                    int                     cd_offset2,
                                    int                     f_offset4,
                                    int                     f_offset3,
                                    int                     f_offset2)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4    MMCVIDI = _last_collisionPair[idx];
    const double mu = _pair_mu(MMCVIDI, vert_mu, coef);  // [per-body friction]
    double  eps     = sqrt(eps2);
    double3 relDX3D;
    int global_offset = cd_offset4 * M12_Off + cd_offset3 * M9_Off + cd_offset2 * M6_Off;
    if(MMCVIDI.x >= 0)
    {
        Friction::computeRelDX_EE(
            __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
            __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
            __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
            __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
            distCoord[idx].x,
            distCoord[idx].y,
            relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]


        __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
        double2 relDX       = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);
        double  relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
        double  relDXNorm   = sqrt(relDXSqNorm);
        __GEIGEN__::Matrix12x2d T;
        Friction::computeT_EE(tanBasis[idx], distCoord[idx].x, distCoord[idx].y, T);
        __GEIGEN__::Matrix2x2d M2;
        if(relDXSqNorm > eps2)
        {
            __GEIGEN__::__set_Mat_identity(M2);
            M2.m[0][0] /= relDXNorm;
            M2.m[1][1] /= relDXNorm;
            M2 = __GEIGEN__::__Mat2x2_minus(
                M2,
                __GEIGEN__::__s_Mat2x2_multiply(__GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                                                1 / (relDXSqNorm * relDXNorm)));
        }
        else
        {
            double f1_div_relDXNorm;
            Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
            double f2;
            Friction::f2_SF(relDXSqNorm, eps, f2);
            if(f2 != f1_div_relDXNorm && relDXSqNorm)
            {

                __GEIGEN__::__set_Mat_identity(M2);
                M2.m[0][0] *= f1_div_relDXNorm;
                M2.m[1][1] *= f1_div_relDXNorm;
                M2 = __GEIGEN__::__Mat2x2_minus(
                    M2,
                    __GEIGEN__::__s_Mat2x2_multiply(__GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                                                    (f1_div_relDXNorm - f2) / relDXSqNorm));
            }
            else
            {
                __GEIGEN__::__set_Mat_identity(M2);
                M2.m[0][0] *= f1_div_relDXNorm;
                M2.m[1][1] *= f1_div_relDXNorm;
            }
        }

        __GEIGEN__::Matrix2x2d projH;

        Matrix2d F_mat2;
        F_mat2 << M2.m[0][0], M2.m[0][1], M2.m[1][0], M2.m[1][1];
        makePDGeneral<double, 2>(F_mat2);
        projH.m[0][0] = F_mat2(0, 0);
        projH.m[0][1] = F_mat2(0, 1);
        projH.m[1][0] = F_mat2(1, 0);
        projH.m[1][1] = F_mat2(1, 1);


        __GEIGEN__::Matrix12x2d TM2 = __GEIGEN__::__M12x2_M2x2_Multiply(T, projH);

        int Hidx   = atomicAdd(_cpNum + 4, 1);
        int offset = global_offset + Hidx * M12_Off;
        uint4 global_index = make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);

        write_rank2_triplet<12>(
            triplet_values, row_ids, col_ids, &(global_index.x), TM2.m, T.m, mu * lastH[idx], offset);
    }
    else
    {
        int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {

            MMCVIDI.x = v0I;
            Friction::computeRelDX_PP(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]

            __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
            double2 relDX       = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);
            double  relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
            double  relDXNorm   = sqrt(relDXSqNorm);
            __GEIGEN__::Matrix6x2d T;
            Friction::computeT_PP(tanBasis[idx], T);
            __GEIGEN__::Matrix2x2d M2;
            if(relDXSqNorm > eps2)
            {
                __GEIGEN__::__set_Mat_identity(M2);
                M2.m[0][0] /= relDXNorm;
                M2.m[1][1] /= relDXNorm;
                M2 = __GEIGEN__::__Mat2x2_minus(
                    M2,
                    __GEIGEN__::__s_Mat2x2_multiply(__GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                                                    1 / (relDXSqNorm * relDXNorm)));
            }
            else
            {
                double f1_div_relDXNorm;
                Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
                double f2;
                Friction::f2_SF(relDXSqNorm, eps, f2);
                if(f2 != f1_div_relDXNorm && relDXSqNorm)
                {

                    __GEIGEN__::__set_Mat_identity(M2);
                    M2.m[0][0] *= f1_div_relDXNorm;
                    M2.m[1][1] *= f1_div_relDXNorm;
                    M2 = __GEIGEN__::__Mat2x2_minus(
                        M2,
                        __GEIGEN__::__s_Mat2x2_multiply(
                            __GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                            (f1_div_relDXNorm - f2) / relDXSqNorm));
                }
                else
                {
                    __GEIGEN__::__set_Mat_identity(M2);
                    M2.m[0][0] *= f1_div_relDXNorm;
                    M2.m[1][1] *= f1_div_relDXNorm;
                }
            }
            __GEIGEN__::Matrix2x2d projH;
            Matrix2d               F_mat2;
            F_mat2 << M2.m[0][0], M2.m[0][1], M2.m[1][0], M2.m[1][1];
            makePDGeneral<double, 2>(F_mat2);
            projH.m[0][0] = F_mat2(0, 0);
            projH.m[0][1] = F_mat2(0, 1);
            projH.m[1][0] = F_mat2(1, 0);
            projH.m[1][1] = F_mat2(1, 1);

            __GEIGEN__::Matrix6x2d TM2 = __GEIGEN__::__M6x2_M2x2_Multiply(T, projH);

            int Hidx   = atomicAdd(_cpNum + 2, 1);
            int offset = global_offset + f_offset4 * M12_Off
                         + f_offset3 * M9_Off + Hidx * M6_Off;
            uint2 global_index = make_uint2(MMCVIDI.x, MMCVIDI.y);

            write_rank2_triplet<6>(triplet_values,
                                   row_ids,
                                   col_ids,
                                   &(global_index.x),
                                   TM2.m,
                                   T.m,
                                   mu * lastH[idx],
                                   offset);
        }
        else if(MMCVIDI.w < 0)
        {

            MMCVIDI.x = v0I;
            Friction::computeRelDX_PE(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                distCoord[idx].x,
                relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]

            __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
            double2 relDX       = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);
            double  relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
            double  relDXNorm   = sqrt(relDXSqNorm);
            __GEIGEN__::Matrix9x2d T;
            Friction::computeT_PE(tanBasis[idx], distCoord[idx].x, T);
            __GEIGEN__::Matrix2x2d M2;
            if(relDXSqNorm > eps2)
            {
                __GEIGEN__::__set_Mat_identity(M2);
                M2.m[0][0] /= relDXNorm;
                M2.m[1][1] /= relDXNorm;
                M2 = __GEIGEN__::__Mat2x2_minus(
                    M2,
                    __GEIGEN__::__s_Mat2x2_multiply(__GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                                                    1 / (relDXSqNorm * relDXNorm)));
            }
            else
            {
                double f1_div_relDXNorm;
                Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
                double f2;
                Friction::f2_SF(relDXSqNorm, eps, f2);
                if(f2 != f1_div_relDXNorm && relDXSqNorm)
                {

                    __GEIGEN__::__set_Mat_identity(M2);
                    M2.m[0][0] *= f1_div_relDXNorm;
                    M2.m[1][1] *= f1_div_relDXNorm;
                    M2 = __GEIGEN__::__Mat2x2_minus(
                        M2,
                        __GEIGEN__::__s_Mat2x2_multiply(
                            __GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                            (f1_div_relDXNorm - f2) / relDXSqNorm));
                }
                else
                {
                    __GEIGEN__::__set_Mat_identity(M2);
                    M2.m[0][0] *= f1_div_relDXNorm;
                    M2.m[1][1] *= f1_div_relDXNorm;
                }
            }
            __GEIGEN__::Matrix2x2d projH;
            Matrix2d               F_mat2;
            F_mat2 << M2.m[0][0], M2.m[0][1], M2.m[1][0], M2.m[1][1];
            makePDGeneral<double, 2>(F_mat2);
            projH.m[0][0] = F_mat2(0, 0);
            projH.m[0][1] = F_mat2(0, 1);
            projH.m[1][0] = F_mat2(1, 0);
            projH.m[1][1] = F_mat2(1, 1);

            __GEIGEN__::Matrix9x2d TM2 = __GEIGEN__::__M9x2_M2x2_Multiply(T, projH);

            int Hidx   = atomicAdd(_cpNum + 3, 1);
            int offset = global_offset + f_offset4 * M12_Off + Hidx * M9_Off;
            uint3 global_index = make_uint3(v0I, MMCVIDI.y, MMCVIDI.z);

            write_rank2_triplet<9>(triplet_values,
                                   row_ids,
                                   col_ids,
                                   &(global_index.x),
                                   TM2.m,
                                   T.m,
                                   mu * lastH[idx],
                                   offset);
        }
        else
        {
            MMCVIDI.x = v0I;
            Friction::computeRelDX_PT(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
                distCoord[idx].x,
                distCoord[idx].y,
                relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]


            __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
            double2 relDX       = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);
            double  relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
            double  relDXNorm   = sqrt(relDXSqNorm);
            __GEIGEN__::Matrix12x2d T;
            Friction::computeT_PT(
                tanBasis[idx], distCoord[idx].x, distCoord[idx].y, T);
            __GEIGEN__::Matrix2x2d M2;
            if(relDXSqNorm > eps2)
            {
                __GEIGEN__::__set_Mat_identity(M2);
                M2.m[0][0] /= relDXNorm;
                M2.m[1][1] /= relDXNorm;
                M2 = __GEIGEN__::__Mat2x2_minus(
                    M2,
                    __GEIGEN__::__s_Mat2x2_multiply(__GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                                                    1 / (relDXSqNorm * relDXNorm)));
            }
            else
            {
                double f1_div_relDXNorm;
                Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
                double f2;
                Friction::f2_SF(relDXSqNorm, eps, f2);
                if(f2 != f1_div_relDXNorm && relDXSqNorm)
                {

                    __GEIGEN__::__set_Mat_identity(M2);
                    M2.m[0][0] *= f1_div_relDXNorm;
                    M2.m[1][1] *= f1_div_relDXNorm;
                    M2 = __GEIGEN__::__Mat2x2_minus(
                        M2,
                        __GEIGEN__::__s_Mat2x2_multiply(
                            __GEIGEN__::__v2_vec2_toMat2x2(relDX, relDX),
                            (f1_div_relDXNorm - f2) / relDXSqNorm));
                }
                else
                {
                    __GEIGEN__::__set_Mat_identity(M2);
                    M2.m[0][0] *= f1_div_relDXNorm;
                    M2.m[1][1] *= f1_div_relDXNorm;
                }
            }
            __GEIGEN__::Matrix2x2d projH;
            Matrix2d               F_mat2;
            F_mat2 << M2.m[0][0], M2.m[0][1], M2.m[1][0], M2.m[1][1];
            makePDGeneral<double, 2>(F_mat2);
            projH.m[0][0] = F_mat2(0, 0);
            projH.m[0][1] = F_mat2(0, 1);
            projH.m[1][0] = F_mat2(1, 0);
            projH.m[1][1] = F_mat2(1, 1);

            __GEIGEN__::Matrix12x2d TM2 = __GEIGEN__::__M12x2_M2x2_Multiply(T, projH);

            int Hidx   = atomicAdd(_cpNum + 4, 1);
            int offset = global_offset + Hidx * M12_Off;
            uint4 global_index = make_uint4(v0I, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);

            write_rank2_triplet<12>(triplet_values,
                                    row_ids,
                                    col_ids,
                                    &(global_index.x),
                                    TM2.m,
                                    T.m,
                                    mu * lastH[idx],
                                    offset);
        }
    }
}

template <typename T>
__global__ inline void moveMemory_1(T* data, int output_start, int input_start, int length)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= length)
        return;
    data[output_start + idx] = data[input_start + idx];
}

__global__ void _calBarrierHessian(const double3*   _vertexes,
                                   const double3*   _rest_vertexes,
                                   const int4*      _collisionPair,
                                   Eigen::Matrix3d* triplet_values,
                                   int*             row_ids,
                                   int*             col_ids,
                                   uint32_t*        _cpNum,
                                   int*             matIndex,
                                   double           dHat,
                                   double           Kappa,
                                   int              offset4,
                                   int              offset3,
                                   int              offset2,
                                   int              number,
                                   const double*    kappa_grp = nullptr,   // [split-GH] per-group kappa parity with the fused kernel
                                   const int*       p2g       = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4   MMCVIDI   = _collisionPair[idx];
    if(kappa_grp && p2g)
    { int _gv = (MMCVIDI.x >= 0) ? MMCVIDI.x : (-MMCVIDI.x - 1); int _gg = p2g[_gv]; if(_gg >= 0) Kappa = kappa_grp[_gg]; }  /* [-1 guard] wildcard -> scalar */
    else if(g_body_kappa_desc.enabled)
    { Kappa *= _pair_kappa_scale(MMCVIDI); }
    double dHat_sqrt = sqrt(dHat);

    double gassThreshold = 1e-6;
    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w >= 0)
        {
            double dis;
            _d_EE(_vertexes[MMCVIDI.x],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            dis = sqrt(dis);
            __GEIGEN__::Matrix12x9d PFPxT;
            pFpx_ee2(_vertexes[MMCVIDI.x],
                     _vertexes[MMCVIDI.y],
                     _vertexes[MMCVIDI.z],
                     _vertexes[MMCVIDI.w],
                     dHat_sqrt,
                     PFPxT);
            double              I5 = pow(dis / dHat_sqrt, 2);
            __GEIGEN__::Vector9 q0;
            q0.v[0] = q0.v[1] = q0.v[2] = q0.v[3] = q0.v[4] = q0.v[5] =
                q0.v[6] = q0.v[7] = 0;
            q0.v[8]               = 1;
            __GEIGEN__::Matrix9x9d H;
            __GEIGEN__::__init_Mat9x9(H, 0);

#if (RANK == 1)
            double lambda0 =
                Kappa
                * (2 * dHat * dHat
                   * (6 * I5 + 2 * I5 * log(I5) - 7 * I5 * I5 - 6 * I5 * I5 * log(I5) + 1))
                / I5;
            if(dis * dis < gassThreshold * dHat)
            {
                double lambda1 =
                    Kappa
                    * (2 * dHat * dHat
                       * (6 * gassThreshold + 2 * gassThreshold * log(gassThreshold)
                          - 7 * gassThreshold * gassThreshold
                          - 6 * gassThreshold * gassThreshold * log(gassThreshold) + 1))
                    / gassThreshold;
                lambda0 = lambda1;
            }
#elif (RANK == 2)
            double lambda0 =
                -(4 * Kappa * dHat * dHat
                  * (4 * I5 + log(I5) - 3 * I5 * I5 * log(I5) * log(I5) + 6 * I5 * log(I5)
                     - 2 * I5 * I5 + I5 * log(I5) * log(I5) - 7 * I5 * I5 * log(I5) - 2))
                / I5;
            if(dis * dis < gassThreshold * dHat)
            {
                double lambda1 =
                    -(4 * Kappa * dHat * dHat
                      * (4 * gassThreshold + log(gassThreshold)
                         - 3 * gassThreshold * gassThreshold * log(gassThreshold) * log(gassThreshold)
                         + 6 * gassThreshold * log(gassThreshold) - 2 * gassThreshold * gassThreshold
                         + gassThreshold * log(gassThreshold) * log(gassThreshold)
                         - 7 * gassThreshold * gassThreshold * log(gassThreshold) - 2))
                    / gassThreshold;
                lambda0 = lambda1;
            }
#elif (RANK == 3)
            double lambda0 =
                (2 * Kappa * dHat * dHat * log(I5)
                 * (24 * I5 + 3 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                    + 18 * I5 * log(I5) - 12 * I5 * I5
                    + 2 * I5 * log(I5) * log(I5) - 21 * I5 * I5 * log(I5) - 12))
                / I5;
#elif (RANK == 4)
            double lambda0 =
                -(4 * Kappa * dHat * dHat * log(I5) * log(I5)
                  * (24 * I5 + 2 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                     + 12 * I5 * log(I5) - 12 * I5 * I5 + I5 * log(I5) * log(I5)
                     - 14 * I5 * I5 * log(I5) - 12))
                / I5;
#elif (RANK == 5)
            double lambda0 =
                (2 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5)
                 * (80 * I5 + 5 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                    + 30 * I5 * log(I5) - 40 * I5 * I5
                    + 2 * I5 * log(I5) * log(I5) - 35 * I5 * I5 * log(I5) - 40))
                / I5;
#elif (RANK == 6)
            double lambda0 =
                -(4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5)
                  * (60 * I5 + 3 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                     + 18 * I5 * log(I5) - 30 * I5 * I5 + I5 * log(I5) * log(I5)
                     - 21 * I5 * I5 * log(I5) - 30))
                / I5;
#endif

            H = __GEIGEN__::__S_Mat9x9_multiply(__GEIGEN__::__v9_vec9_toMat9x9(q0, q0), lambda0);

            __GEIGEN__::Matrix12x12d Hessian;  // = __GEIGEN__::__M12x9_M9x12_Multiply(__GEIGEN__::__M12x9_M9x9_Multiply(PFPxT, H), __GEIGEN__::__Transpose12x9(PFPxT));

            __GEIGEN__::__M12x9_S9x9_MT9x12_Multiply(PFPxT, H, Hessian);

            int Hidx = matIndex[idx];

            uint4 global_index =
                make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);

            int triplet_id_offset = Hidx * 16;
            write_triplet<12, 12>(
                triplet_values, row_ids, col_ids, &(global_index.x), Hessian.m, triplet_id_offset);
        }
        else
        {
            MMCVIDI.w = -MMCVIDI.w - 1;
            double3 v0 =
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[MMCVIDI.x]);
            double3 v1 =
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.z]);
            double c  = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1));
            double I1 = c * c;
            if(I1 == 0)
                return;
            __GEIGEN__::Matrix12x9d PFPx;
            pFpx_pee(_vertexes[MMCVIDI.x],
                     _vertexes[MMCVIDI.y],
                     _vertexes[MMCVIDI.z],
                     _vertexes[MMCVIDI.w],
                     dHat_sqrt,
                     PFPx);

            double dis;
            _d_EE(_vertexes[MMCVIDI.x],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            double I2 = dis / dHat;
            dis       = sqrt(dis);

            __GEIGEN__::Matrix3x3d F;
            __GEIGEN__::__set_Mat_val(F, 1, 0, 0, 0, c, 0, 0, 0, dis / dHat_sqrt);
            double3 n1 = make_double3(0, 1, 0);
            double3 n2 = make_double3(0, 0, 1);

            double eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x],
                                        _rest_vertexes[MMCVIDI.y],
                                        _rest_vertexes[MMCVIDI.z],
                                        _rest_vertexes[MMCVIDI.w]);

#if (RANK == 1)
            double lambda10 =
                Kappa * (4 * dHat * dHat * log(I2) * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                / (eps_x * eps_x);
            double lambda11 =
                Kappa * 2
                * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                / (eps_x * eps_x);
            double lambda12 =
                Kappa * 2
                * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                / (eps_x * eps_x);
#elif (RANK == 2)
            double lambda10 = -Kappa
                              * (4 * dHat * dHat * log(I2) * log(I2) * (I2 - 1)
                                 * (I2 - 1) * (3 * I1 - eps_x))
                              / (eps_x * eps_x);
            double lambda11 = -Kappa
                              * (4 * dHat * dHat * log(I2) * log(I2)
                                 * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                              / (eps_x * eps_x);
            double lambda12 = -Kappa
                              * (4 * dHat * dHat * log(I2) * log(I2)
                                 * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                              / (eps_x * eps_x);
#elif (RANK == 4)
            double lambda10 = -Kappa
                              * (4 * dHat * dHat * pow(log(I2), 4) * (I2 - 1)
                                 * (I2 - 1) * (3 * I1 - eps_x))
                              / (eps_x * eps_x);
            double lambda11 = -Kappa
                              * (4 * dHat * dHat * pow(log(I2), 4)
                                 * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                              / (eps_x * eps_x);
            double lambda12 = -Kappa
                              * (4 * dHat * dHat * pow(log(I2), 4)
                                 * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                              / (eps_x * eps_x);
#elif (RANK == 6)
            double lambda10 = -Kappa
                              * (4 * dHat * dHat * pow(log(I2), 6) * (I2 - 1)
                                 * (I2 - 1) * (3 * I1 - eps_x))
                              / (eps_x * eps_x);
            double lambda11 = -Kappa
                              * (4 * dHat * dHat * pow(log(I2), 6)
                                 * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                              / (eps_x * eps_x);
            double lambda12 = -Kappa
                              * (4 * dHat * dHat * pow(log(I2), 6)
                                 * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                              / (eps_x * eps_x);
#endif
            __GEIGEN__::Matrix3x3d fnn;
            __GEIGEN__::Matrix3x3d nn = __GEIGEN__::__v_vec_toMat(n1, n1);
            __GEIGEN__::__M_Mat_multiply(F, nn, fnn);
            __GEIGEN__::Vector9 q10 = __GEIGEN__::__Mat3x3_to_vec9_double(fnn);
            q10 = __GEIGEN__::__s_vec9_multiply(q10, 1.0 / sqrt(I1));

            __GEIGEN__::Matrix3x3d Tx, Ty, Tz;
            __GEIGEN__::__set_Mat_val(Tx, 0, 0, 0, 0, 0, 1, 0, -1, 0);
            __GEIGEN__::__set_Mat_val(Ty, 0, 0, -1, 0, 0, 0, 1, 0, 0);
            __GEIGEN__::__set_Mat_val(Tz, 0, 1, 0, -1, 0, 0, 0, 0, 0);

            double ratio = 1.f / sqrt(2.f);
            Tx           = __S_Mat_multiply(Tx, ratio);
            Ty           = __S_Mat_multiply(Ty, ratio);
            Tz           = __S_Mat_multiply(Tz, ratio);

            __GEIGEN__::Vector9 q11 = __GEIGEN__::__Mat3x3_to_vec9_double(
                __GEIGEN__::__M_Mat_multiply(Tx, fnn));
            __GEIGEN__::__normalized_vec9_double(q11);
            __GEIGEN__::Vector9 q12 = __GEIGEN__::__Mat3x3_to_vec9_double(
                __GEIGEN__::__M_Mat_multiply(Tz, fnn));
            //__GEIGEN__::__s_vec9_multiply(q12, c);
            __GEIGEN__::__normalized_vec9_double(q12);

            __GEIGEN__::Matrix9x9d projectedH;
            __GEIGEN__::__init_Mat9x9(projectedH, 0);

            __GEIGEN__::Matrix9x9d M9_temp = __GEIGEN__::__v9_vec9_toMat9x9(q11, q11);
            M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda11);
            projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);

            M9_temp    = __GEIGEN__::__v9_vec9_toMat9x9(q12, q12);
            M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda12);
            projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);

#if (RANK == 1)
            double lambda20 =
                -Kappa
                * (2 * I1 * dHat * dHat * (I1 - 2 * eps_x)
                   * (6 * I2 + 2 * I2 * log(I2) - 7 * I2 * I2 - 6 * I2 * I2 * log(I2) + 1))
                / (I2 * eps_x * eps_x);
#elif (RANK == 2)
            double lambda20 =
                Kappa
                * (4 * I1 * dHat * dHat * (I1 - 2 * eps_x)
                   * (4 * I2 + log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                      + 6 * I2 * log(I2) - 2 * I2 * I2 + I2 * log(I2) * log(I2)
                      - 7 * I2 * I2 * log(I2) - 2))
                / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
            double lambda20 =
                Kappa
                * (4 * I1 * dHat * dHat * log(I2) * log(I2) * (I1 - 2 * eps_x)
                   * (24 * I2 + 2 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                      + 12 * I2 * log(I2) - 12 * I2 * I2
                      + I2 * log(I2) * log(I2) - 14 * I2 * I2 * log(I2) - 12))
                / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
            double lambda20 =
                Kappa
                * (4 * I1 * dHat * dHat * pow(log(I2), 4) * (I1 - 2 * eps_x)
                   * (60 * I2 + 3 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                      + 18 * I2 * log(I2) - 30 * I2 * I2
                      + I2 * log(I2) * log(I2) - 21 * I2 * I2 * log(I2) - 30))
                / (I2 * (eps_x * eps_x));
#endif
            nn = __GEIGEN__::__v_vec_toMat(n2, n2);
            __GEIGEN__::__M_Mat_multiply(F, nn, fnn);
            __GEIGEN__::Vector9 q20 = __GEIGEN__::__Mat3x3_to_vec9_double(fnn);
            q20 = __GEIGEN__::__s_vec9_multiply(q20, 1.0 / sqrt(I2));


#if (RANK == 1)
            double lambdag1g = Kappa * 4 * c * F.m[2][2]
                               * ((2 * dHat * dHat * (I1 - eps_x) * (I2 - 1)
                                   * (I2 + 2 * I2 * log(I2) - 1))
                                  / (I2 * eps_x * eps_x));
#elif (RANK == 2)
            double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                               * (4 * dHat * dHat * log(I2) * (I1 - eps_x)
                                  * (I2 - 1) * (I2 + I2 * log(I2) - 1))
                               / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
            double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                               * (4 * dHat * dHat * pow(log(I2), 3) * (I1 - eps_x)
                                  * (I2 - 1) * (2 * I2 + I2 * log(I2) - 2))
                               / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
            double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                               * (4 * dHat * dHat * pow(log(I2), 5) * (I1 - eps_x)
                                  * (I2 - 1) * (3 * I2 + I2 * log(I2) - 3))
                               / (I2 * (eps_x * eps_x));
#endif

            Eigen::Matrix2d FMat2;
            FMat2 << lambda10, lambdag1g, lambdag1g, lambda20;
            makePDGeneral<double, 2>(FMat2);
            projectedH.m[4][4] += FMat2(0, 0);
            projectedH.m[4][8] += FMat2(0, 1);
            projectedH.m[8][4] += FMat2(1, 0);
            projectedH.m[8][8] += FMat2(1, 1);

            __GEIGEN__::Matrix12x12d Hessian;
            __GEIGEN__::__M12x9_S9x9_MT9x12_Multiply(PFPx, projectedH, Hessian);
            int Hidx = matIndex[idx];  //int Hidx = atomicAdd(_cpNum + 4, 1);

            uint4 global_index =
                make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
            int triplet_id_offset = Hidx * 16;
            write_triplet<12, 12>(
                triplet_values, row_ids, col_ids, &(global_index.x), Hessian.m, triplet_id_offset);
        }
    }
    else
    {
        int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.z = -MMCVIDI.z - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;
                MMCVIDI.x = v0I;
                //printf("ppp condition  ***************************************\n: %d  %d  %d  %d\n***************************************\n", MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
                double3 v0 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.x]);
                double3 v1 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.y]);
                double c = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1)) /*/ __GEIGEN__::__norm(v0)*/;
                double I1 = c * c;
                if(I1 == 0)
                    return;
                __GEIGEN__::Matrix12x9d PFPx;
                pFpx_ppp(_vertexes[MMCVIDI.x],
                         _vertexes[MMCVIDI.y],
                         _vertexes[MMCVIDI.z],
                         _vertexes[MMCVIDI.w],
                         dHat_sqrt,
                         PFPx);

                double dis;
                _d_PP(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], dis);
                double I2 = dis / dHat;
                dis       = sqrt(dis);

                __GEIGEN__::Matrix3x3d F;
                __GEIGEN__::__set_Mat_val(F, 1, 0, 0, 0, c, 0, 0, 0, dis / dHat_sqrt);
                double3 n1 = make_double3(0, 1, 0);
                double3 n2 = make_double3(0, 0, 1);

                double eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x],
                                            _rest_vertexes[MMCVIDI.z],
                                            _rest_vertexes[MMCVIDI.y],
                                            _rest_vertexes[MMCVIDI.w]);

#if (RANK == 1)
                double lambda10 =
                    Kappa * (4 * dHat * dHat * log(I2) * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                    / (eps_x * eps_x);
                double lambda11 =
                    Kappa * 2
                    * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                    / (eps_x * eps_x);
                double lambda12 =
                    Kappa * 2
                    * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                    / (eps_x * eps_x);
#elif (RANK == 2)
                double lambda10 = -Kappa
                                  * (4 * dHat * dHat * log(I2) * log(I2)
                                     * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                                  / (eps_x * eps_x);
                double lambda11 = -Kappa
                                  * (4 * dHat * dHat * log(I2) * log(I2)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
                double lambda12 = -Kappa
                                  * (4 * dHat * dHat * log(I2) * log(I2)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
#elif (RANK == 4)
                double lambda10 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 4)
                                     * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                                  / (eps_x * eps_x);
                double lambda11 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 4)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
                double lambda12 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 4)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
#elif (RANK == 6)
                double lambda10 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 6)
                                     * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                                  / (eps_x * eps_x);
                double lambda11 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 6)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
                double lambda12 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 6)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
#endif
                __GEIGEN__::Matrix3x3d fnn;
                __GEIGEN__::Matrix3x3d nn = __GEIGEN__::__v_vec_toMat(n1, n1);
                __GEIGEN__::__M_Mat_multiply(F, nn, fnn);
                __GEIGEN__::Vector9 q10 = __GEIGEN__::__Mat3x3_to_vec9_double(fnn);
                q10 = __GEIGEN__::__s_vec9_multiply(q10, 1.0 / sqrt(I1));

                __GEIGEN__::Matrix3x3d Tx, Ty, Tz;
                __GEIGEN__::__set_Mat_val(Tx, 0, 0, 0, 0, 0, 1, 0, -1, 0);
                __GEIGEN__::__set_Mat_val(Ty, 0, 0, -1, 0, 0, 0, 1, 0, 0);
                __GEIGEN__::__set_Mat_val(Tz, 0, 1, 0, -1, 0, 0, 0, 0, 0);

                double ratio = 1.f / sqrt(2.f);
                Tx           = __S_Mat_multiply(Tx, ratio);
                Ty           = __S_Mat_multiply(Ty, ratio);
                Tz           = __S_Mat_multiply(Tz, ratio);

                __GEIGEN__::Vector9 q11 = __GEIGEN__::__Mat3x3_to_vec9_double(
                    __GEIGEN__::__M_Mat_multiply(Tx, fnn));
                __GEIGEN__::__normalized_vec9_double(q11);
                __GEIGEN__::Vector9 q12 = __GEIGEN__::__Mat3x3_to_vec9_double(
                    __GEIGEN__::__M_Mat_multiply(Tz, fnn));
                //__GEIGEN__::__s_vec9_multiply(q12, c);
                __GEIGEN__::__normalized_vec9_double(q12);

                __GEIGEN__::Matrix9x9d projectedH;
                __GEIGEN__::__init_Mat9x9(projectedH, 0);

                __GEIGEN__::Matrix9x9d M9_temp = __GEIGEN__::__v9_vec9_toMat9x9(q11, q11);
                M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda11);
                projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);

                M9_temp    = __GEIGEN__::__v9_vec9_toMat9x9(q12, q12);
                M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda12);
                projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);

#if (RANK == 1)
                double lambda20 = -Kappa
                                  * (2 * I1 * dHat * dHat * (I1 - 2 * eps_x)
                                     * (6 * I2 + 2 * I2 * log(I2) - 7 * I2 * I2
                                        - 6 * I2 * I2 * log(I2) + 1))
                                  / (I2 * eps_x * eps_x);
#elif (RANK == 2)
                double lambda20 =
                    Kappa
                    * (4 * I1 * dHat * dHat * (I1 - 2 * eps_x)
                       * (4 * I2 + log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                          + 6 * I2 * log(I2) - 2 * I2 * I2
                          + I2 * log(I2) * log(I2) - 7 * I2 * I2 * log(I2) - 2))
                    / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
                double lambda20 =
                    Kappa
                    * (4 * I1 * dHat * dHat * log(I2) * log(I2) * (I1 - 2 * eps_x)
                       * (24 * I2 + 2 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                          + 12 * I2 * log(I2) - 12 * I2 * I2
                          + I2 * log(I2) * log(I2) - 14 * I2 * I2 * log(I2) - 12))
                    / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
                double lambda20 =
                    Kappa
                    * (4 * I1 * dHat * dHat * pow(log(I2), 4) * (I1 - 2 * eps_x)
                       * (60 * I2 + 3 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                          + 18 * I2 * log(I2) - 30 * I2 * I2
                          + I2 * log(I2) * log(I2) - 21 * I2 * I2 * log(I2) - 30))
                    / (I2 * (eps_x * eps_x));
#endif
                nn = __GEIGEN__::__v_vec_toMat(n2, n2);
                __GEIGEN__::__M_Mat_multiply(F, nn, fnn);
                __GEIGEN__::Vector9 q20 = __GEIGEN__::__Mat3x3_to_vec9_double(fnn);
                q20 = __GEIGEN__::__s_vec9_multiply(q20, 1.0 / sqrt(I2));


#if (RANK == 1)
                double lambdag1g = Kappa * 4 * c * F.m[2][2]
                                   * ((2 * dHat * dHat * (I1 - eps_x) * (I2 - 1)
                                       * (I2 + 2 * I2 * log(I2) - 1))
                                      / (I2 * eps_x * eps_x));
#elif (RANK == 2)
                double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                                   * (4 * dHat * dHat * log(I2) * (I1 - eps_x)
                                      * (I2 - 1) * (I2 + I2 * log(I2) - 1))
                                   / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
                double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                                   * (4 * dHat * dHat * pow(log(I2), 3) * (I1 - eps_x)
                                      * (I2 - 1) * (2 * I2 + I2 * log(I2) - 2))
                                   / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
                double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                                   * (4 * dHat * dHat * pow(log(I2), 5) * (I1 - eps_x)
                                      * (I2 - 1) * (3 * I2 + I2 * log(I2) - 3))
                                   / (I2 * (eps_x * eps_x));
#endif
                Eigen::Matrix2d FMat2;
                FMat2 << lambda10, lambdag1g, lambdag1g, lambda20;
                makePDGeneral<double, 2>(FMat2);
                projectedH.m[4][4] += FMat2(0, 0);
                projectedH.m[4][8] += FMat2(0, 1);
                projectedH.m[8][4] += FMat2(1, 0);
                projectedH.m[8][8] += FMat2(1, 1);

                //__GEIGEN__::Matrix9x12d PFPxTransPos = __GEIGEN__::__Transpose12x9(PFPx);
                __GEIGEN__::Matrix12x12d Hessian;  // = __GEIGEN__::__M12x9_M9x12_Multiply(__GEIGEN__::__M12x9_M9x9_Multiply(PFPx, projectedH), PFPxTransPos);
                __GEIGEN__::__M12x9_S9x9_MT9x12_Multiply(PFPx, projectedH, Hessian);
                int Hidx = matIndex[idx];  //atomicAdd(_cpNum + 4, 1);

                uint4 global_index =
                    make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
                //D4Index[Hidx] = global_index;


                int triplet_id_offset = Hidx * 16;
                write_triplet<12, 12>(
                    triplet_values, row_ids, col_ids, &(global_index.x), Hessian.m, triplet_id_offset);
            }
            else
            {
#ifdef NEWF
                double dis;
                _d_PP(_vertexes[v0I], _vertexes[MMCVIDI.y], dis);
                dis                            = sqrt(dis);
                double              d_hat_sqrt = sqrt(dHat);
                __GEIGEN__::Vector6 PFPxT;
                pFpx_pp2(_vertexes[v0I], _vertexes[MMCVIDI.y], d_hat_sqrt, PFPxT);
                double I5 = pow(dis / d_hat_sqrt, 2);
                //double q0 = 1;
#else
                double3 v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[v0I]);
                double3 Ds  = v0;
                double  dis = __GEIGEN__::__norm(v0);
                //if (dis > dHat_sqrt) return;
                double3 vec_normal =
                    __GEIGEN__::__normalized(make_double3(-v0.x, -v0.y, -v0.z));
                double3 target = make_double3(0, 1, 0);
                double3 vec    = __GEIGEN__::__v_vec_cross(vec_normal, target);
                double  cos    = __GEIGEN__::__v_vec_dot(vec_normal, target);
                __GEIGEN__::Matrix3x3d rotation;
                __GEIGEN__::__set_Mat_val(rotation, 1, 0, 0, 0, 1, 0, 0, 0, 1);
                if(cos + 1 == 0)
                {
                    rotation.m[0][0] = -1;
                    rotation.m[1][1] = -1;
                }
                else
                {
                    //pDmpx_pp(_vertexes[v0I], _vertexes[MMCVIDI.y], dHat_sqrt, PDmPx);
                    __GEIGEN__::Matrix3x3d cross_vec;
                    __GEIGEN__::__set_Mat_val(
                        cross_vec, 0, -vec.z, vec.y, vec.z, 0, -vec.x, -vec.y, vec.x, 0);

                    rotation = __GEIGEN__::__Mat_add(
                        rotation,
                        __GEIGEN__::__Mat_add(cross_vec,
                                              __GEIGEN__::__S_Mat_multiply(
                                                  __GEIGEN__::__M_Mat_multiply(cross_vec, cross_vec),
                                                  1.0 / (1 + cos))));
                }

                double3 pos0 = __GEIGEN__::__add(
                    _vertexes[v0I],
                    __GEIGEN__::__s_vec_multiply(vec_normal, dHat_sqrt - dis));
                double3 rotate_uv0 = __GEIGEN__::__M_v_multiply(rotation, pos0);
                double3 rotate_uv1 =
                    __GEIGEN__::__M_v_multiply(rotation, _vertexes[MMCVIDI.y]);

                double uv0 = rotate_uv0.y;
                double uv1 = rotate_uv1.y;

                double u0    = uv1 - uv0;
                double Dm    = u0;
                double DmInv = 1 / u0;

                double3 F  = __GEIGEN__::__s_vec_multiply(Ds, DmInv);
                double  I5 = __GEIGEN__::__squaredNorm(F);

                double3 fnn = F;

                __GEIGEN__::Matrix3x6d PFPx = __computePFDsPX3D_3x6_double(DmInv);
#endif


#if (RANK == 1)
                double lambda0 = Kappa
                                 * (2 * dHat * dHat
                                    * (6 * I5 + 2 * I5 * log(I5) - 7 * I5 * I5
                                       - 6 * I5 * I5 * log(I5) + 1))
                                 / I5;
                if(dis * dis < gassThreshold * dHat)
                {
                    double lambda1 =
                        Kappa
                        * (2 * dHat * dHat
                           * (6 * gassThreshold + 2 * gassThreshold * log(gassThreshold)
                              - 7 * gassThreshold * gassThreshold
                              - 6 * gassThreshold * gassThreshold * log(gassThreshold) + 1))
                        / gassThreshold;
                    lambda0 = lambda1;
                }
#elif (RANK == 2)
                double lambda0 =
                    -(4 * Kappa * dHat * dHat
                      * (4 * I5 + log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                         + 6 * I5 * log(I5) - 2 * I5 * I5
                         + I5 * log(I5) * log(I5) - 7 * I5 * I5 * log(I5) - 2))
                    / I5;
                if(dis * dis < gassThreshold * dHat)
                {
                    double lambda1 =
                        -(4 * Kappa * dHat * dHat
                          * (4 * gassThreshold + log(gassThreshold)
                             - 3 * gassThreshold * gassThreshold
                                   * log(gassThreshold) * log(gassThreshold)
                             + 6 * gassThreshold * log(gassThreshold) - 2 * gassThreshold * gassThreshold
                             + gassThreshold * log(gassThreshold) * log(gassThreshold)
                             - 7 * gassThreshold * gassThreshold * log(gassThreshold) - 2))
                        / gassThreshold;
                    lambda0 = lambda1;
                }
#elif (RANK == 3)
                double lambda0 =
                    (2 * Kappa * dHat * dHat * log(I5)
                     * (24 * I5 + 3 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                        + 18 * I5 * log(I5) - 12 * I5 * I5
                        + 2 * I5 * log(I5) * log(I5) - 21 * I5 * I5 * log(I5) - 12))
                    / I5;
#elif (RANK == 4)
                double lambda0 =
                    -(4 * Kappa * dHat * dHat * log(I5) * log(I5)
                      * (24 * I5 + 2 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                         + 12 * I5 * log(I5) - 12 * I5 * I5
                         + I5 * log(I5) * log(I5) - 14 * I5 * I5 * log(I5) - 12))
                    / I5;
#elif (RANK == 5)
                double lambda0 =
                    (2 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5)
                     * (80 * I5 + 5 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                        + 30 * I5 * log(I5) - 40 * I5 * I5
                        + 2 * I5 * log(I5) * log(I5) - 35 * I5 * I5 * log(I5) - 40))
                    / I5;
#elif (RANK == 6)
                double lambda0 =
                    -(4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5)
                      * (60 * I5 + 3 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                         + 18 * I5 * log(I5) - 30 * I5 * I5
                         + I5 * log(I5) * log(I5) - 21 * I5 * I5 * log(I5) - 30))
                    / I5;
#endif

#ifdef NEWF
                double                 H       = lambda0;
                __GEIGEN__::Matrix6x6d Hessian = __GEIGEN__::__s_M6x6_Multiply(
                    __GEIGEN__::__v6_vec6_toMat6x6(PFPxT, PFPxT), H);
#else
                double3 q0 = __GEIGEN__::__s_vec_multiply(F, 1 / sqrt(I5));

                __GEIGEN__::Matrix3x3d H =
                    __GEIGEN__::__S_Mat_multiply(__GEIGEN__::__v_vec_toMat(q0, q0),
                                                 lambda0);  //lambda0 * q0 * q0.transpose();

                __GEIGEN__::Matrix6x3d PFPxTransPos = __GEIGEN__::__Transpose3x6(PFPx);
                __GEIGEN__::Matrix6x6d Hessian = __GEIGEN__::__M6x3_M3x6_Multiply(
                    __GEIGEN__::__M6x3_M3x3_Multiply(PFPxTransPos, H), PFPx);
#endif
                int Hidx = matIndex[idx];  //atomicAdd(_cpNum + 4, 1);

                uint2 global_index = make_uint2(v0I, MMCVIDI.y);
                //D2Index[Hidx]      = global_index;

                int triplet_id_offset = Hidx * 4 + offset3 * 9 + offset4 * 16;
                write_triplet<6, 6>(
                    triplet_values, row_ids, col_ids, &(global_index.x), Hessian.m, triplet_id_offset);
            }
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;
                MMCVIDI.x = v0I;
                //printf("ppe condition  ***************************************\n: %d  %d  %d  %d\n***************************************\n", MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
                double3 v0 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.x]);
                double3 v1 =
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.y]);
                double c = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1)) /*/ __GEIGEN__::__norm(v0)*/;
                double I1 = c * c;
                if(I1 == 0)
                    return;
                __GEIGEN__::Matrix12x9d PFPx;
                pFpx_ppe(_vertexes[MMCVIDI.x],
                         _vertexes[MMCVIDI.y],
                         _vertexes[MMCVIDI.z],
                         _vertexes[MMCVIDI.w],
                         dHat_sqrt,
                         PFPx);

                double dis;
                _d_PE(_vertexes[MMCVIDI.x],
                      _vertexes[MMCVIDI.y],
                      _vertexes[MMCVIDI.z],
                      dis);
                double I2 = dis / dHat;
                dis       = sqrt(dis);

                __GEIGEN__::Matrix3x3d F;
                __GEIGEN__::__set_Mat_val(F, 1, 0, 0, 0, c, 0, 0, 0, dis / dHat_sqrt);
                double3 n1 = make_double3(0, 1, 0);
                double3 n2 = make_double3(0, 0, 1);

                double eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x],
                                            _rest_vertexes[MMCVIDI.w],
                                            _rest_vertexes[MMCVIDI.y],
                                            _rest_vertexes[MMCVIDI.z]);

#if (RANK == 1)
                double lambda10 =
                    Kappa * (4 * dHat * dHat * log(I2) * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                    / (eps_x * eps_x);
                double lambda11 =
                    Kappa * 2
                    * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                    / (eps_x * eps_x);
                double lambda12 =
                    Kappa * 2
                    * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                    / (eps_x * eps_x);
#elif (RANK == 2)
                double lambda10 = -Kappa
                                  * (4 * dHat * dHat * log(I2) * log(I2)
                                     * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                                  / (eps_x * eps_x);
                double lambda11 = -Kappa
                                  * (4 * dHat * dHat * log(I2) * log(I2)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
                double lambda12 = -Kappa
                                  * (4 * dHat * dHat * log(I2) * log(I2)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
#elif (RANK == 4)
                double lambda10 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 4)
                                     * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                                  / (eps_x * eps_x);
                double lambda11 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 4)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
                double lambda12 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 4)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
#elif (RANK == 6)
                double lambda10 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 6)
                                     * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x))
                                  / (eps_x * eps_x);
                double lambda11 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 6)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
                double lambda12 = -Kappa
                                  * (4 * dHat * dHat * pow(log(I2), 6)
                                     * (I1 - eps_x) * (I2 - 1) * (I2 - 1))
                                  / (eps_x * eps_x);
#endif
                __GEIGEN__::Matrix3x3d fnn;
                __GEIGEN__::Matrix3x3d nn = __GEIGEN__::__v_vec_toMat(n1, n1);
                __GEIGEN__::__M_Mat_multiply(F, nn, fnn);
                __GEIGEN__::Vector9 q10 = __GEIGEN__::__Mat3x3_to_vec9_double(fnn);
                q10 = __GEIGEN__::__s_vec9_multiply(q10, 1.0 / sqrt(I1));

                __GEIGEN__::Matrix3x3d Tx, Ty, Tz;
                __GEIGEN__::__set_Mat_val(Tx, 0, 0, 0, 0, 0, 1, 0, -1, 0);
                __GEIGEN__::__set_Mat_val(Ty, 0, 0, -1, 0, 0, 0, 1, 0, 0);
                __GEIGEN__::__set_Mat_val(Tz, 0, 1, 0, -1, 0, 0, 0, 0, 0);

                double ratio = 1.f / sqrt(2.f);
                Tx           = __S_Mat_multiply(Tx, ratio);
                Ty           = __S_Mat_multiply(Ty, ratio);
                Tz           = __S_Mat_multiply(Tz, ratio);

                __GEIGEN__::Vector9 q11 = __GEIGEN__::__Mat3x3_to_vec9_double(
                    __GEIGEN__::__M_Mat_multiply(Tx, fnn));
                __GEIGEN__::__normalized_vec9_double(q11);
                __GEIGEN__::Vector9 q12 = __GEIGEN__::__Mat3x3_to_vec9_double(
                    __GEIGEN__::__M_Mat_multiply(Tz, fnn));
                //__GEIGEN__::__s_vec9_multiply(q12, c);
                __GEIGEN__::__normalized_vec9_double(q12);

                __GEIGEN__::Matrix9x9d projectedH;
                __GEIGEN__::__init_Mat9x9(projectedH, 0);

                __GEIGEN__::Matrix9x9d M9_temp = __GEIGEN__::__v9_vec9_toMat9x9(q11, q11);
                M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda11);
                projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);

                M9_temp    = __GEIGEN__::__v9_vec9_toMat9x9(q12, q12);
                M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda12);
                projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);

#if (RANK == 1)
                double lambda20 = -Kappa
                                  * (2 * I1 * dHat * dHat * (I1 - 2 * eps_x)
                                     * (6 * I2 + 2 * I2 * log(I2) - 7 * I2 * I2
                                        - 6 * I2 * I2 * log(I2) + 1))
                                  / (I2 * eps_x * eps_x);
#elif (RANK == 2)
                double lambda20 =
                    Kappa
                    * (4 * I1 * dHat * dHat * (I1 - 2 * eps_x)
                       * (4 * I2 + log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                          + 6 * I2 * log(I2) - 2 * I2 * I2
                          + I2 * log(I2) * log(I2) - 7 * I2 * I2 * log(I2) - 2))
                    / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
                double lambda20 =
                    Kappa
                    * (4 * I1 * dHat * dHat * log(I2) * log(I2) * (I1 - 2 * eps_x)
                       * (24 * I2 + 2 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                          + 12 * I2 * log(I2) - 12 * I2 * I2
                          + I2 * log(I2) * log(I2) - 14 * I2 * I2 * log(I2) - 12))
                    / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
                double lambda20 =
                    Kappa
                    * (4 * I1 * dHat * dHat * pow(log(I2), 4) * (I1 - 2 * eps_x)
                       * (60 * I2 + 3 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2)
                          + 18 * I2 * log(I2) - 30 * I2 * I2
                          + I2 * log(I2) * log(I2) - 21 * I2 * I2 * log(I2) - 30))
                    / (I2 * (eps_x * eps_x));
#endif
                nn = __GEIGEN__::__v_vec_toMat(n2, n2);
                __GEIGEN__::__M_Mat_multiply(F, nn, fnn);
                __GEIGEN__::Vector9 q20 = __GEIGEN__::__Mat3x3_to_vec9_double(fnn);
                q20 = __GEIGEN__::__s_vec9_multiply(q20, 1.0 / sqrt(I2));


#if (RANK == 1)
                double lambdag1g = Kappa * 4 * c * F.m[2][2]
                                   * ((2 * dHat * dHat * (I1 - eps_x) * (I2 - 1)
                                       * (I2 + 2 * I2 * log(I2) - 1))
                                      / (I2 * eps_x * eps_x));
#elif (RANK == 2)
                double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                                   * (4 * dHat * dHat * log(I2) * (I1 - eps_x)
                                      * (I2 - 1) * (I2 + I2 * log(I2) - 1))
                                   / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
                double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                                   * (4 * dHat * dHat * pow(log(I2), 3) * (I1 - eps_x)
                                      * (I2 - 1) * (2 * I2 + I2 * log(I2) - 2))
                                   / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
                double lambdag1g = -Kappa * 4 * c * F.m[2][2]
                                   * (4 * dHat * dHat * pow(log(I2), 5) * (I1 - eps_x)
                                      * (I2 - 1) * (3 * I2 + I2 * log(I2) - 3))
                                   / (I2 * (eps_x * eps_x));
#endif
                Eigen::Matrix2d FMat2;
                FMat2 << lambda10, lambdag1g, lambdag1g, lambda20;
                makePDGeneral<double, 2>(FMat2);
                projectedH.m[4][4] += FMat2(0, 0);
                projectedH.m[4][8] += FMat2(0, 1);
                projectedH.m[8][4] += FMat2(1, 0);
                projectedH.m[8][8] += FMat2(1, 1);
                //__GEIGEN__::Matrix9x12d PFPxTransPos = __GEIGEN__::__Transpose12x9(PFPx);
                __GEIGEN__::Matrix12x12d Hessian;  // = __GEIGEN__::__M12x9_M9x12_Multiply(__GEIGEN__::__M12x9_M9x9_Multiply(PFPx, projectedH), PFPxTransPos);
                __GEIGEN__::__M12x9_S9x9_MT9x12_Multiply(PFPx, projectedH, Hessian);
                int Hidx = matIndex[idx];  //atomicAdd(_cpNum + 4, 1);

                uint4 global_index =
                    make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);

                //D4Index[Hidx] = global_index;


                int triplet_id_offset = Hidx * 16;
                write_triplet<12, 12>(
                    triplet_values, row_ids, col_ids, &(global_index.x), Hessian.m, triplet_id_offset);
            }
            else
            {
#ifdef NEWF
                double dis;
                _d_PE(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dis);
                dis                               = sqrt(dis);
                double                 d_hat_sqrt = sqrt(dHat);
                __GEIGEN__::Matrix9x4d PFPxT;
                pFpx_pe2(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], d_hat_sqrt, PFPxT);
                double              I5 = pow(dis / d_hat_sqrt, 2);
                __GEIGEN__::Vector4 q0;
                q0.v[0] = q0.v[1] = q0.v[2] = 0;
                q0.v[3]                     = 1;

                __GEIGEN__::Matrix4x4d H;
                //__GEIGEN__::__init_Mat4x4_val(H, 0);
#else
                double3 v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[v0I]);
                double3 v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[v0I]);


                __GEIGEN__::Matrix3x2d Ds;
                __GEIGEN__::__set_Mat3x2_val_column(Ds, v0, v1);

                double3 triangle_normal =
                    __GEIGEN__::__normalized(__GEIGEN__::__v_vec_cross(v0, v1));
                double3 target = make_double3(0, 1, 0);

                double3 vec = __GEIGEN__::__v_vec_cross(triangle_normal, target);
                double cos = __GEIGEN__::__v_vec_dot(triangle_normal, target);

                double3 edge_normal = __GEIGEN__::__normalized(__GEIGEN__::__v_vec_cross(
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z]),
                    triangle_normal));
                double dis = __GEIGEN__::__v_vec_dot(
                    __GEIGEN__::__minus(_vertexes[v0I], _vertexes[MMCVIDI.y]), edge_normal);

                //if (dis > dHat_sqrt) return;

                __GEIGEN__::Matrix3x3d rotation;
                __GEIGEN__::__set_Mat_val(rotation, 1, 0, 0, 0, 1, 0, 0, 0, 1);

                __GEIGEN__::Matrix9x4d PDmPx;

                if(cos + 1 == 0)
                {
                    rotation.m[0][0] = -1;
                    rotation.m[1][1] = -1;
                }
                else
                {
                    //pDmpx_pe(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dHat_sqrt, PDmPx);
                    __GEIGEN__::Matrix3x3d cross_vec;
                    __GEIGEN__::__set_Mat_val(
                        cross_vec, 0, -vec.z, vec.y, vec.z, 0, -vec.x, -vec.y, vec.x, 0);

                    rotation = __GEIGEN__::__Mat_add(
                        rotation,
                        __GEIGEN__::__Mat_add(cross_vec,
                                              __GEIGEN__::__S_Mat_multiply(
                                                  __GEIGEN__::__M_Mat_multiply(cross_vec, cross_vec),
                                                  1.0 / (1 + cos))));
                }

                double3 pos0 = __GEIGEN__::__add(
                    _vertexes[v0I],
                    __GEIGEN__::__s_vec_multiply(edge_normal, dHat_sqrt - dis));

                double3 rotate_uv0 = __GEIGEN__::__M_v_multiply(rotation, pos0);
                double3 rotate_uv1 =
                    __GEIGEN__::__M_v_multiply(rotation, _vertexes[MMCVIDI.y]);
                double3 rotate_uv2 =
                    __GEIGEN__::__M_v_multiply(rotation, _vertexes[MMCVIDI.z]);
                double3 rotate_normal = __GEIGEN__::__M_v_multiply(rotation, edge_normal);

                double2 uv0    = make_double2(rotate_uv0.x, rotate_uv0.z);
                double2 uv1    = make_double2(rotate_uv1.x, rotate_uv1.z);
                double2 uv2    = make_double2(rotate_uv2.x, rotate_uv2.z);
                double2 normal = make_double2(rotate_normal.x, rotate_normal.z);

                double2 u0 = __GEIGEN__::__minus_v2(uv1, uv0);
                double2 u1 = __GEIGEN__::__minus_v2(uv2, uv0);

                __GEIGEN__::Matrix2x2d Dm;

                __GEIGEN__::__set_Mat2x2_val_column(Dm, u0, u1);

                __GEIGEN__::Matrix2x2d DmInv;
                __GEIGEN__::__Inverse2x2(Dm, DmInv);

                __GEIGEN__::Matrix3x2d F = __GEIGEN__::__M3x2_M2x2_Multiply(Ds, DmInv);

                double3 FxN = __GEIGEN__::__M3x2_v2_multiply(F, normal);
                double  I5  = __GEIGEN__::__squaredNorm(FxN);

                __GEIGEN__::Matrix3x2d fnn;

                __GEIGEN__::Matrix2x2d nn = __GEIGEN__::__v2_vec2_toMat2x2(normal, normal);

                fnn = __GEIGEN__::__M3x2_M2x2_Multiply(F, nn);

                __GEIGEN__::Matrix6x9d PFPx = __computePFDsPX3D_6x9_double(DmInv);
#endif

#if (RANK == 1)
                double lambda0 = Kappa
                                 * (2 * dHat * dHat
                                    * (6 * I5 + 2 * I5 * log(I5) - 7 * I5 * I5
                                       - 6 * I5 * I5 * log(I5) + 1))
                                 / I5;
                if(dis * dis < gassThreshold * dHat)
                {
                    double lambda1 =
                        Kappa
                        * (2 * dHat * dHat
                           * (6 * gassThreshold + 2 * gassThreshold * log(gassThreshold)
                              - 7 * gassThreshold * gassThreshold
                              - 6 * gassThreshold * gassThreshold * log(gassThreshold) + 1))
                        / gassThreshold;
                    lambda0 = lambda1;
                }
#elif (RANK == 2)
                double lambda0 =
                    -(4 * Kappa * dHat * dHat
                      * (4 * I5 + log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                         + 6 * I5 * log(I5) - 2 * I5 * I5
                         + I5 * log(I5) * log(I5) - 7 * I5 * I5 * log(I5) - 2))
                    / I5;
                if(dis * dis < gassThreshold * dHat)
                {
                    double lambda1 =
                        -(4 * Kappa * dHat * dHat
                          * (4 * gassThreshold + log(gassThreshold)
                             - 3 * gassThreshold * gassThreshold
                                   * log(gassThreshold) * log(gassThreshold)
                             + 6 * gassThreshold * log(gassThreshold) - 2 * gassThreshold * gassThreshold
                             + gassThreshold * log(gassThreshold) * log(gassThreshold)
                             - 7 * gassThreshold * gassThreshold * log(gassThreshold) - 2))
                        / gassThreshold;
                    lambda0 = lambda1;
                }
#elif (RANK == 3)
                double lambda0 =
                    (2 * Kappa * dHat * dHat * log(I5)
                     * (24 * I5 + 3 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                        + 18 * I5 * log(I5) - 12 * I5 * I5
                        + 2 * I5 * log(I5) * log(I5) - 21 * I5 * I5 * log(I5) - 12))
                    / I5;
#elif (RANK == 4)
                double lambda0 =
                    -(4 * Kappa * dHat * dHat * log(I5) * log(I5)
                      * (24 * I5 + 2 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                         + 12 * I5 * log(I5) - 12 * I5 * I5
                         + I5 * log(I5) * log(I5) - 14 * I5 * I5 * log(I5) - 12))
                    / I5;
#elif (RANK == 5)
                double lambda0 =
                    (2 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5)
                     * (80 * I5 + 5 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                        + 30 * I5 * log(I5) - 40 * I5 * I5
                        + 2 * I5 * log(I5) * log(I5) - 35 * I5 * I5 * log(I5) - 40))
                    / I5;
#elif (RANK == 6)
                double lambda0 =
                    -(4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5)
                      * (60 * I5 + 3 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                         + 18 * I5 * log(I5) - 30 * I5 * I5
                         + I5 * log(I5) * log(I5) - 21 * I5 * I5 * log(I5) - 30))
                    / I5;
#endif

#ifdef NEWF
                H = __GEIGEN__::__S_Mat4x4_multiply(
                    __GEIGEN__::__v4_vec4_toMat4x4(q0, q0), lambda0);

                __GEIGEN__::Matrix9x9d Hessian;  // = __GEIGEN__::__M9x4_M4x9_Multiply(__GEIGEN__::__M9x4_M4x4_Multiply(PFPxT, H), __GEIGEN__::__Transpose9x4(PFPxT));
                __M9x4_S4x4_MT4x9_Multiply(PFPxT, H, Hessian);
#else

                __GEIGEN__::Vector6 q0 = __GEIGEN__::__Mat3x2_to_vec6_double(fnn);

                q0 = __GEIGEN__::__s_vec6_multiply(q0, 1.0 / sqrt(I5));

                __GEIGEN__::Matrix6x6d H;
                __GEIGEN__::__init_Mat6x6(H, 0);

                H = __GEIGEN__::__S_Mat6x6_multiply(
                    __GEIGEN__::__v6_vec6_toMat6x6(q0, q0), lambda0);

                __GEIGEN__::Matrix9x6d PFPxTransPos = __GEIGEN__::__Transpose6x9(PFPx);
                __GEIGEN__::Matrix9x9d Hessian = __GEIGEN__::__M9x6_M6x9_Multiply(
                    __GEIGEN__::__M9x6_M6x6_Multiply(PFPxTransPos, H), PFPx);
#endif
                int Hidx = matIndex[idx];  //atomicAdd(_cpNum + 4, 1);

                uint3 global_index = make_uint3(v0I, MMCVIDI.y, MMCVIDI.z);

                //D3Index[Hidx] = global_index;

                int triplet_id_offset = Hidx * 9 + offset4 * 16;
                write_triplet<9, 9>(
                    triplet_values, row_ids, col_ids, &(global_index.x), Hessian.m, triplet_id_offset);
            }
        }
        else
        {
#ifdef NEWF
            double dis;
            //printf("PT: %d %d %d %d\n", v0I, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
            _d_PT(_vertexes[v0I],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            double I5                          = dis / dHat;
            dis                                = sqrt(dis);
            double                  d_hat_sqrt = sqrt(dHat);
            __GEIGEN__::Matrix12x9d PFPxT;
            pFpx_pt2(_vertexes[v0I],
                     _vertexes[MMCVIDI.y],
                     _vertexes[MMCVIDI.z],
                     _vertexes[MMCVIDI.w],
                     d_hat_sqrt,
                     PFPxT);

            __GEIGEN__::Vector9 q0;
            q0.v[0] = q0.v[1] = q0.v[2] = q0.v[3] = q0.v[4] = q0.v[5] =
                q0.v[6] = q0.v[7] = 0;
            q0.v[8]               = 1;


#else
            double3 v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[v0I]);
            double3 v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[v0I]);
            double3 v2 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[v0I]);

            __GEIGEN__::Matrix3x3d Ds;
            __GEIGEN__::__set_Mat_val_column(Ds, v0, v1, v2);

            double3 normal = __GEIGEN__::__normalized(__GEIGEN__::__v_vec_cross(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.y])));
            double  dis    = __GEIGEN__::__v_vec_dot(v0, normal);

            if(dis > 0)
            {
                normal = make_double3(-normal.x, -normal.y, -normal.z);
            }
            else
            {
                dis = -dis;
            }

            double3 pos0 = __GEIGEN__::__add(
                _vertexes[v0I], __GEIGEN__::__s_vec_multiply(normal, dHat_sqrt - dis));


            double3 u0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.y], pos0);
            double3 u1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.z], pos0);
            double3 u2 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], pos0);

            __GEIGEN__::Matrix3x3d Dm, DmInv;
            __GEIGEN__::__set_Mat_val_column(Dm, u0, u1, u2);

            __GEIGEN__::__Inverse(Dm, DmInv);

            __GEIGEN__::Matrix3x3d F;
            __GEIGEN__::__M_Mat_multiply(Ds, DmInv, F);
            __GEIGEN__::Matrix3x3d uu, vv, ss;
            __GEIGEN__::SVD(F, uu, vv, ss);
            double values = ss.m[0][0] + ss.m[1][1] + ss.m[2][2];
            values        = (values - 2) * (values - 2);
            double3 FxN   = __GEIGEN__::__M_v_multiply(F, normal);
            double  I5    = __GEIGEN__::__squaredNorm(FxN);

            __GEIGEN__::Matrix9x12d PFPx = __computePFDsPX3D_double(DmInv);
#endif

#if (RANK == 1)
            double lambda0 =
                Kappa
                * (2 * dHat * dHat
                   * (6 * I5 + 2 * I5 * log(I5) - 7 * I5 * I5 - 6 * I5 * I5 * log(I5) + 1))
                / I5;
            if(dis * dis < gassThreshold * dHat)
            {
                double lambda1 =
                    Kappa
                    * (2 * dHat * dHat
                       * (6 * gassThreshold + 2 * gassThreshold * log(gassThreshold)
                          - 7 * gassThreshold * gassThreshold
                          - 6 * gassThreshold * gassThreshold * log(gassThreshold) + 1))
                    / gassThreshold;
                lambda0 = lambda1;
            }
#elif (RANK == 2)
            double lambda0 =
                -(4 * Kappa * dHat * dHat
                  * (4 * I5 + log(I5) - 3 * I5 * I5 * log(I5) * log(I5) + 6 * I5 * log(I5)
                     - 2 * I5 * I5 + I5 * log(I5) * log(I5) - 7 * I5 * I5 * log(I5) - 2))
                / I5;
            if(dis * dis < gassThreshold * dHat)
            {
                double lambda1 =
                    -(4 * Kappa * dHat * dHat
                      * (4 * gassThreshold + log(gassThreshold)
                         - 3 * gassThreshold * gassThreshold * log(gassThreshold) * log(gassThreshold)
                         + 6 * gassThreshold * log(gassThreshold) - 2 * gassThreshold * gassThreshold
                         + gassThreshold * log(gassThreshold) * log(gassThreshold)
                         - 7 * gassThreshold * gassThreshold * log(gassThreshold) - 2))
                    / gassThreshold;
                lambda0 = lambda1;
            }
#elif (RANK == 3)
            double lambda0 =
                (2 * Kappa * dHat * dHat * log(I5)
                 * (24 * I5 + 3 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                    + 18 * I5 * log(I5) - 12 * I5 * I5
                    + 2 * I5 * log(I5) * log(I5) - 21 * I5 * I5 * log(I5) - 12))
                / I5;
#elif (RANK == 4)
            double lambda0 =
                -(4 * Kappa * dHat * dHat * log(I5) * log(I5)
                  * (24 * I5 + 2 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                     + 12 * I5 * log(I5) - 12 * I5 * I5 + I5 * log(I5) * log(I5)
                     - 14 * I5 * I5 * log(I5) - 12))
                / I5;
#elif (RANK == 5)
            double lambda0 =
                (2 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5)
                 * (80 * I5 + 5 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
                    + 30 * I5 * log(I5) - 40 * I5 * I5
                    + 2 * I5 * log(I5) * log(I5) - 35 * I5 * I5 * log(I5) - 40))
                / I5;
#elif (RANK == 6)
            double lambda0 =
                -(4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5)
                  * (60 * I5 + 3 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                     + 18 * I5 * log(I5) - 30 * I5 * I5 + I5 * log(I5) * log(I5)
                     - 21 * I5 * I5 * log(I5) - 30))
                / I5;
#endif

#ifdef NEWF
            //printf("lamdba0:    %f\n", lambda0*1e6);
            //__GEIGEN__::__v9_vec9_toMat9x9(H,q0, q0, lambda0); //__GEIGEN__::__S_Mat9x9_multiply(__GEIGEN__::__v9_vec9_toMat9x9(q0, q0), lambda0);
            //__GEIGEN__::Matrix9x9d H;
            //__GEIGEN__::__init_Mat9x9(H, 0);
            //H.m[8][8] = lambda0;
            __GEIGEN__::Matrix9x9d H = __GEIGEN__::__S_Mat9x9_multiply(
                __GEIGEN__::__v9_vec9_toMat9x9(q0, q0), lambda0);  //__GEIGEN__::__v9_vec9_toMat9x9(q0, q0, lambda0);
            __GEIGEN__::Matrix12x12d Hessian;  // = __GEIGEN__::__M12x9_M9x12_Multiply(__GEIGEN__::__M12x9_M9x9_Multiply(PFPxT, H), __GEIGEN__::__Transpose12x9(PFPxT));
            __GEIGEN__::__M12x9_S9x9_MT9x12_Multiply(PFPxT, H, Hessian);

#else

            __GEIGEN__::Matrix3x3d Q0;

            __GEIGEN__::Matrix3x3d fnn;

            __GEIGEN__::Matrix3x3d nn = __GEIGEN__::__v_vec_toMat(normal, normal);

            __GEIGEN__::__M_Mat_multiply(F, nn, fnn);

            __GEIGEN__::Vector9 q0 = __GEIGEN__::__Mat3x3_to_vec9_double(fnn);

            q0 = __GEIGEN__::__s_vec9_multiply(q0, 1.0 / sqrt(I5));

            __GEIGEN__::Matrix9x9d H = __GEIGEN__::__S_Mat9x9_multiply(
                __GEIGEN__::__v9_vec9_toMat9x9(q0, q0), lambda0);

            __GEIGEN__::Matrix12x9d PFPxTransPos = __GEIGEN__::__Transpose9x12(PFPx);
            __GEIGEN__::Matrix12x12d H2 = __GEIGEN__::__M12x9_M9x12_Multiply(
                __GEIGEN__::__M12x9_M9x9_Multiply(PFPxTransPos, H), PFPx);
#endif

            int Hidx = matIndex[idx];  //atomicAdd(_cpNum + 4, 1);

            uint4 global_index = make_uint4(v0I, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
            //D4Index[Hidx]         = global_index;
            int triplet_id_offset = Hidx * 16;
            write_triplet<12, 12>(
                triplet_values, row_ids, col_ids, &(global_index.x), Hessian.m, triplet_id_offset);
        }
    }
}

// [multi-env determinism 4.3] BINNED (reproducible) FP gradient scatter — see GIPC.cuh.
// K exponent bins, width W, top anchor 2^E0. Each deposit splits x across bins; each bin's
// adds are EXACT (anchor-aligned) so atomic accumulation is order-independent ⇒ bit-identical.
// __dadd_rn/__dsub_rn block compiler reassociation (survives --use_fast_math). Verified with a
// standalone unit test (order-independent across permutations + atomic + vs reference).
#define BINNED_K 4
#define BINNED_W 30
#define BINNED_E0 60
__device__ double* g_gbin = nullptr;
// [multienv-mode] binned (Demmel-Nguyen order-free) gradient is a DETERMINISM feature (strict mode).
// merged/isolated don't need bit-identical gradients → fast plain-atomic path (bin 0 as a raw
// accumulator, full precision, non-deterministic order). g_binned_on=1 default (back-compat / strict).
__device__ int g_binned_on = 1;
// [PSD clamp] 1 = restore upstream's unprojected (indefinite) ground Hessian.
// Set once from STIFF_GROUND_HESS_LEGACY in MALLOC_DEVICE_MEM.
__device__ int g_ground_hess_legacy = 0;
// [det-gating] central strict-mode reduce flag consumed by binned_deposit (binned_reduce.cuh).
// DEFAULT 1 (conservative, like g_binned_on): deposits fired BEFORE the first
// computeGradientAndHessian latch (frame-0 init energies etc.) must stay order-free, or strict's
// run-to-run bit-identity is seeded broken at the first line search (measured: default 0 diverged
// foldshirt strict by f0k2; default 1 restores 17-digit reproducibility). The latch only RELAXES
// to 0 for merged/isolated.
__device__ int g_det_reduce = 1;
__device__ double* g_gbin_direct = nullptr;
static void set_det_reduce(int v){ CUDA_SAFE_CALL(gipc_to_symbol_cached(g_det_reduce, &v, sizeof(int))); }
static void set_binned_on(int v){ CUDA_SAFE_CALL(gipc_to_symbol_cached(g_binned_on, &v, sizeof(int))); }
static void set_gbin_direct(double* p){ CUDA_SAFE_CALL(gipc_to_symbol_cached(g_gbin_direct, &p, sizeof(double*))); }
// [xenv crack] target verts for the reliable (low-volume) deposit trace — set via env.
__device__ int g_bar_trace = 0;
__device__ int g_tgt0 = -1;
__device__ int g_tgt1 = -1;
static void set_bar_targets(int t, int a, int b){
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_bar_trace, &t, sizeof(int)));
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_tgt0, &a, sizeof(int)));
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_tgt1, &b, sizeof(int))); }
__device__ inline void _gfxAddDirect(double3* grad_direct, int v, int comp, double val)
{
    if(g_bar_trace && (v == g_tgt0 || v == g_tgt1))
        printf("DEP %d %d %.17e\n", v, comp, val);
    if(!g_binned_on)
    {
        if(grad_direct)
        {
            atomicAdd(&(reinterpret_cast<double*>(grad_direct)[(size_t)v * 3 + comp]), val);
            return;
        }
        if(g_gbin_direct)
        {
            atomicAdd(&g_gbin_direct[(size_t)v * 3 + comp], val);
            return;
        }
        size_t base0 = ((size_t)v * 3 + comp) * BINNED_K;
        atomicAdd(&g_gbin[base0], val);
        return;
    }
    double x    = val;
    size_t base = ((size_t)v * 3 + comp) * BINNED_K;
#pragma unroll
    for(int k = 0; k < BINNED_K; ++k)
    {
        double M  = ldexp(1.5, BINNED_E0 - k * BINNED_W);
        double q  = __dadd_rn(M, x);
        double hi = __dsub_rn(q, M);
        atomicAdd(&g_gbin[base + k], hi);
        x         = __dsub_rn(x, hi);
    }
}
__device__ inline void _gfxAdd(int v, int comp, double val)
{
    _gfxAddDirect(nullptr, v, comp, val);
}
// [4.3] base-pointer binned deposit (for the ABD FEM-pin coupling into g_abd_sysbin).
extern __device__ double* g_abd_sysbin;
extern __device__ double* g_abd_sys_direct;
__device__ inline void _binDepBase(double* bins, double val)
{
    double x = val;
#pragma unroll
    for(int k = 0; k < BINNED_K; ++k)
    { double M = ldexp(1.5, BINNED_E0 - k * BINNED_W); double q = __dadd_rn(M, x);
      double hi = __dsub_rn(q, M); atomicAdd(&bins[k], hi); x = __dsub_rn(x, hi); }
}
// combine the K bins per vertex back into the (double3) contact gradient (+= onto ground grad).
__global__ void _gfxToGrad(double3* _grad, const double* gbin, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    double gx = 0, gy = 0, gz = 0;
#pragma unroll
    for(int k = BINNED_K - 1; k >= 0; --k)   // finest bin first, fixed order
    {
        gx += gbin[((size_t)i * 3 + 0) * BINNED_K + k];
        gy += gbin[((size_t)i * 3 + 1) * BINNED_K + k];
        gz += gbin[((size_t)i * 3 + 2) * BINNED_K + k];
    }
    _grad[i].x += gx;
    _grad[i].y += gy;
    _grad[i].z += gz;
}
void GIPC::zeroBinnedGrad(cudaStream_t stream)
{
    CUDA_SAFE_CALL(cudaMemsetAsync(g_grad_binned, 0,
                                   3 * (size_t)vertexNum * BINNED_K * sizeof(double), stream));
}
void GIPC::combineBinnedGrad(double3* out, cudaStream_t stream)
{
    int bs = 256, gs = (vertexNum + bs - 1) / bs;
    _gfxToGrad<<<gs, bs, 0, stream>>>(out, g_grad_binned, vertexNum);
}

__device__ __forceinline__ double _barrier_pk1_scale(double I5, double Kappa, double dHat)
{
#if (RANK == 1)
    return 2 * Kappa * -(dHat * dHat * (I5 - 1) * (I5 + 2 * I5 * log(I5) - 1)) / I5;
#elif (RANK == 2)
    return 2 * (2 * Kappa * dHat * dHat * log(I5) * (I5 - 1) * (I5 + I5 * log(I5) - 1)) / I5;
#elif (RANK == 3)
    return -2 * (Kappa * dHat * dHat * log(I5) * log(I5) * (I5 - 1) * (3 * I5 + 2 * I5 * log(I5) - 3)) / I5;
#elif (RANK == 4)
    return (4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * (I5 - 1) * (2 * I5 + I5 * log(I5) - 2)) / I5;
#elif (RANK == 5)
    return -2 * (Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5) * (I5 - 1) * (5 * I5 + 2 * I5 * log(I5) - 5)) / I5;
#elif (RANK == 6)
    return (4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5) * log(I5) * (I5 - 1) * (3 * I5 + I5 * log(I5) - 3)) / I5;
#endif
}

__device__ __forceinline__ double _barrier_pp_pk1(double fnn, double I5, double Kappa, double dHat)
{
#if (RANK == 1)
    return fnn * 2 * Kappa * -(dHat * dHat * (I5 - 1) * (I5 + 2 * I5 * log(I5) - 1)) / I5;
#elif (RANK == 2)
    return fnn * 2 * (2 * Kappa * dHat * dHat * log(I5) * (I5 - 1) * (I5 + I5 * log(I5) - 1)) / I5;
#elif (RANK == 3)
    return fnn * -2 * (Kappa * dHat * dHat * log(I5) * log(I5) * (I5 - 1) * (3 * I5 + 2 * I5 * log(I5) - 3)) / I5;
#elif (RANK == 4)
    return fnn * (4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * (I5 - 1) * (2 * I5 + I5 * log(I5) - 2)) / I5;
#elif (RANK == 5)
    return fnn * -2 * (Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5) * (I5 - 1) * (5 * I5 + 2 * I5 * log(I5) - 5)) / I5;
#elif (RANK == 6)
    return fnn * (4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5) * log(I5) * (I5 - 1) * (3 * I5 + I5 * log(I5) - 3)) / I5;
#endif
}

__device__ __forceinline__ double _barrier_lambda0(
    double I5, double dis, double gassThreshold, double Kappa, double dHat)
{
#if (RANK == 1)
    double lambda0 =
        Kappa * (2 * dHat * dHat * (6 * I5 + 2 * I5 * log(I5) - 7 * I5 * I5 - 6 * I5 * I5 * log(I5) + 1)) / I5;
    if(dis * dis < gassThreshold * dHat)
    {
        lambda0 = Kappa
                  * (2 * dHat * dHat
                     * (6 * gassThreshold + 2 * gassThreshold * log(gassThreshold)
                        - 7 * gassThreshold * gassThreshold
                        - 6 * gassThreshold * gassThreshold * log(gassThreshold) + 1))
                  / gassThreshold;
    }
    return lambda0;
#elif (RANK == 2)
    double lambda0 =
        -(4 * Kappa * dHat * dHat
          * (4 * I5 + log(I5) - 3 * I5 * I5 * log(I5) * log(I5) + 6 * I5 * log(I5)
             - 2 * I5 * I5 + I5 * log(I5) * log(I5) - 7 * I5 * I5 * log(I5) - 2))
        / I5;
    if(dis * dis < gassThreshold * dHat)
    {
        lambda0 =
            -(4 * Kappa * dHat * dHat
              * (4 * gassThreshold + log(gassThreshold)
                 - 3 * gassThreshold * gassThreshold * log(gassThreshold) * log(gassThreshold)
                 + 6 * gassThreshold * log(gassThreshold) - 2 * gassThreshold * gassThreshold
                 + gassThreshold * log(gassThreshold) * log(gassThreshold)
                 - 7 * gassThreshold * gassThreshold * log(gassThreshold) - 2))
            / gassThreshold;
    }
    return lambda0;
#elif (RANK == 3)
    return (2 * Kappa * dHat * dHat * log(I5)
            * (24 * I5 + 3 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
               + 18 * I5 * log(I5) - 12 * I5 * I5
               + 2 * I5 * log(I5) * log(I5) - 21 * I5 * I5 * log(I5) - 12))
           / I5;
#elif (RANK == 4)
    return -(4 * Kappa * dHat * dHat * log(I5) * log(I5)
             * (24 * I5 + 2 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                + 12 * I5 * log(I5) - 12 * I5 * I5 + I5 * log(I5) * log(I5)
                - 14 * I5 * I5 * log(I5) - 12))
           / I5;
#elif (RANK == 5)
    return (2 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5)
            * (80 * I5 + 5 * log(I5) - 6 * I5 * I5 * log(I5) * log(I5)
               + 30 * I5 * log(I5) - 40 * I5 * I5
               + 2 * I5 * log(I5) * log(I5) - 35 * I5 * I5 * log(I5) - 40))
           / I5;
#elif (RANK == 6)
    return -(4 * Kappa * dHat * dHat * log(I5) * log(I5) * log(I5) * log(I5)
             * (60 * I5 + 3 * log(I5) - 3 * I5 * I5 * log(I5) * log(I5)
                + 18 * I5 * log(I5) - 30 * I5 * I5 + I5 * log(I5) * log(I5)
                - 21 * I5 * I5 * log(I5) - 30))
           / I5;
#endif
}

// Cold out-of-line helper for rare mollified contacts (kind: 0=EE, 1=PP, 2=PE).
// Isolates Matrix12x9d / Matrix9x9d stack frame completely from the 99.9% un-mollified hot kernel.
__noinline__ __device__ static void _calBarrierGH_mollified(
    int              kind,
    int4             MMCVIDI,
    const double3*   _vertexes,
    const double3*   _rest_vertexes,
    double3*         _gradient,
    Eigen::Matrix3d* triplet_values,
    int*             row_ids,
    int*             col_ids,
    int              Hidx,
    double           dHat,
    double           dHat_sqrt,
    double           Kappa)
{
    double3 v0, v1;
    if(kind == 0)
    {
        v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[MMCVIDI.x]);
        v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.z]);
    }
    else if(kind == 1)
    {
        v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.x]);
        v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.y]);
    }
    else
    {
        v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.x]);
        v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.y]);
    }
    double c  = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1));
    double I1 = c * c;
    if(I1 == 0)
    {
        uint4 gidx = make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
        write_zero_triplet12(triplet_values, row_ids, col_ids, gidx, Hidx * M12_Off);
        return;
    }
    double dis = 0.0;
    double eps_x = 0.0;
    __GEIGEN__::Matrix12x9d PFPx;
    if(kind == 0)
    {
        _d_EE(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dis);
        eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x], _rest_vertexes[MMCVIDI.y],
                             _rest_vertexes[MMCVIDI.z], _rest_vertexes[MMCVIDI.w]);
        pFpx_pee(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, PFPx);
    }
    else if(kind == 1)
    {
        _d_PP(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], dis);
        eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x], _rest_vertexes[MMCVIDI.z],
                             _rest_vertexes[MMCVIDI.y], _rest_vertexes[MMCVIDI.w]);
        pFpx_ppp(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, PFPx);
    }
    else
    {
        _d_PE(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dis);
        eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x], _rest_vertexes[MMCVIDI.w],
                             _rest_vertexes[MMCVIDI.y], _rest_vertexes[MMCVIDI.z]);
        pFpx_ppe(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, PFPx);
    }
    double I2 = dis / dHat;
    dis       = sqrt(dis);

    __GEIGEN__::Matrix3x3d F;
    __GEIGEN__::__set_Mat_val(F, 1, 0, 0, 0, c, 0, 0, 0, dis / dHat_sqrt);
    double3 n1 = make_double3(0, 1, 0);
    double3 n2 = make_double3(0, 0, 1);
    __GEIGEN__::Matrix3x3d g1, g2;
    __GEIGEN__::Matrix3x3d nn = __GEIGEN__::__v_vec_toMat(n1, n1);
    __GEIGEN__::__M_Mat_multiply(F, nn, g1);
    nn = __GEIGEN__::__v_vec_toMat(n2, n2);
    __GEIGEN__::__M_Mat_multiply(F, nn, g2);
    __GEIGEN__::Vector9 flatten_g1 = __GEIGEN__::__Mat3x3_to_vec9_double(g1);
    __GEIGEN__::Vector9 flatten_g2 = __GEIGEN__::__Mat3x3_to_vec9_double(g2);

#if (RANK == 1)
    double p1 = Kappa * 2 * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = Kappa * 2 * (I1 * dHat * dHat * (I1 - 2 * eps_x) * (I2 - 1) * (I2 + 2 * I2 * log(I2) - 1)) / (I2 * eps_x * eps_x);
    double lambda10 = Kappa * (4 * dHat * dHat * log(I2) * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x)) / (eps_x * eps_x);
    double lambda11 = p1;
    double lambda12 = p1;
    double lambda20 = -Kappa * (2 * I1 * dHat * dHat * (I1 - 2 * eps_x) * (6 * I2 + 2 * I2 * log(I2) - 7 * I2 * I2 - 6 * I2 * I2 * log(I2) + 1)) / (I2 * eps_x * eps_x);
    double lambdag1g = Kappa * 4 * c * F.m[2][2] * ((2 * dHat * dHat * (I1 - eps_x) * (I2 - 1) * (I2 + 2 * I2 * log(I2) - 1)) / (I2 * eps_x * eps_x));
#elif (RANK == 2)
    double p1 = -Kappa * 2 * (2 * dHat * dHat * log(I2) * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = -Kappa * 2 * (2 * I1 * dHat * dHat * log(I2) * (I1 - 2 * eps_x) * (I2 - 1) * (I2 + I2 * log(I2) - 1)) / (I2 * (eps_x * eps_x));
    double lambda10 = -Kappa * (4 * dHat * dHat * log(I2) * log(I2) * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x)) / (eps_x * eps_x);
    double lambda11 = -Kappa * (4 * dHat * dHat * log(I2) * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double lambda12 = lambda11;
    double lambda20 = Kappa * (4 * I1 * dHat * dHat * (I1 - 2 * eps_x) * (4 * I2 + log(I2) - 3 * I2 * I2 * log(I2) * log(I2) + 6 * I2 * log(I2) - 2 * I2 * I2 + I2 * log(I2) * log(I2) - 7 * I2 * I2 * log(I2) - 2)) / (I2 * (eps_x * eps_x));
    double lambdag1g = -Kappa * 4 * c * F.m[2][2] * (4 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 + I2 * log(I2) - 1)) / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
    double p1 = -Kappa * 2 * (2 * dHat * dHat * pow(log(I2), 4) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = -Kappa * 2 * (2 * I1 * dHat * dHat * pow(log(I2), 3) * (I1 - 2 * eps_x) * (I2 - 1) * (2 * I2 + I2 * log(I2) - 2)) / (I2 * (eps_x * eps_x));
    double lambda10 = -Kappa * (4 * dHat * dHat * pow(log(I2), 4) * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x)) / (eps_x * eps_x);
    double lambda11 = -Kappa * (4 * dHat * dHat * pow(log(I2), 4) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double lambda12 = lambda11;
    double lambda20 = Kappa * (4 * I1 * dHat * dHat * log(I2) * log(I2) * (I1 - 2 * eps_x) * (24 * I2 + 2 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2) + 12 * I2 * log(I2) - 12 * I2 * I2 + I2 * log(I2) * log(I2) - 14 * I2 * I2 * log(I2) - 12)) / (I2 * (eps_x * eps_x));
    double lambdag1g = -Kappa * 4 * c * F.m[2][2] * (4 * dHat * dHat * pow(log(I2), 3) * (I1 - eps_x) * (I2 - 1) * (2 * I2 + I2 * log(I2) - 2)) / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
    double p1 = -Kappa * 2 * (2 * dHat * dHat * pow(log(I2), 6) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = -Kappa * 2 * (2 * I1 * dHat * dHat * pow(log(I2), 5) * (I1 - 2 * eps_x) * (I2 - 1) * (3 * I2 + I2 * log(I2) - 3)) / (I2 * (eps_x * eps_x));
    double lambda10 = -Kappa * (4 * dHat * dHat * pow(log(I2), 6) * (I2 - 1) * (I2 - 1) * (3 * I1 - eps_x)) / (eps_x * eps_x);
    double lambda11 = -Kappa * (4 * dHat * dHat * pow(log(I2), 6) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double lambda12 = lambda11;
    double lambda20 = Kappa * (4 * I1 * dHat * dHat * pow(log(I2), 4) * (I1 - 2 * eps_x) * (60 * I2 + 3 * log(I2) - 3 * I2 * I2 * log(I2) * log(I2) + 18 * I2 * log(I2) - 30 * I2 * I2 + I2 * log(I2) * log(I2) - 21 * I2 * I2 * log(I2) - 30)) / (I2 * (eps_x * eps_x));
    double lambdag1g = -Kappa * 4 * c * F.m[2][2] * (4 * dHat * dHat * pow(log(I2), 5) * (I1 - eps_x) * (I2 - 1) * (3 * I2 + I2 * log(I2) - 3)) / (I2 * (eps_x * eps_x));
#endif
    __GEIGEN__::Vector9 flatten_pk1 =
        __GEIGEN__::__add9(__GEIGEN__::__s_vec9_multiply(flatten_g1, p1),
                           __GEIGEN__::__s_vec9_multiply(flatten_g2, p2));
    __GEIGEN__::Vector12 gradient_vec = __GEIGEN__::__M12x9_v9_multiply(PFPx, flatten_pk1);
    _gfxAddDirect(_gradient, MMCVIDI.x, 0, gradient_vec.v[0]);
    _gfxAddDirect(_gradient, MMCVIDI.x, 1, gradient_vec.v[1]);
    _gfxAddDirect(_gradient, MMCVIDI.x, 2, gradient_vec.v[2]);
    _gfxAddDirect(_gradient, MMCVIDI.y, 0, gradient_vec.v[3]);
    _gfxAddDirect(_gradient, MMCVIDI.y, 1, gradient_vec.v[4]);
    _gfxAddDirect(_gradient, MMCVIDI.y, 2, gradient_vec.v[5]);
    _gfxAddDirect(_gradient, MMCVIDI.z, 0, gradient_vec.v[6]);
    _gfxAddDirect(_gradient, MMCVIDI.z, 1, gradient_vec.v[7]);
    _gfxAddDirect(_gradient, MMCVIDI.z, 2, gradient_vec.v[8]);
    _gfxAddDirect(_gradient, MMCVIDI.w, 0, gradient_vec.v[9]);
    _gfxAddDirect(_gradient, MMCVIDI.w, 1, gradient_vec.v[10]);
    _gfxAddDirect(_gradient, MMCVIDI.w, 2, gradient_vec.v[11]);

    __GEIGEN__::Matrix3x3d Tx, Tz;
    __GEIGEN__::__set_Mat_val(Tx, 0, 0, 0, 0, 0, 1, 0, -1, 0);
    __GEIGEN__::__set_Mat_val(Tz, 0, 1, 0, -1, 0, 0, 0, 0, 0);
    __GEIGEN__::Vector9 q11 = __GEIGEN__::__Mat3x3_to_vec9_double(__GEIGEN__::__M_Mat_multiply(Tx, g1));
    __GEIGEN__::__normalized_vec9_double(q11);
    __GEIGEN__::Vector9 q12 = __GEIGEN__::__Mat3x3_to_vec9_double(__GEIGEN__::__M_Mat_multiply(Tz, g1));
    __GEIGEN__::__normalized_vec9_double(q12);

    __GEIGEN__::Matrix9x9d projectedH;
    __GEIGEN__::__init_Mat9x9(projectedH, 0);
    __GEIGEN__::Matrix9x9d M9_temp = __GEIGEN__::__v9_vec9_toMat9x9(q11, q11);
    M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda11);
    projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);
    M9_temp    = __GEIGEN__::__v9_vec9_toMat9x9(q12, q12);
    M9_temp    = __GEIGEN__::__S_Mat9x9_multiply(M9_temp, lambda12);
    projectedH = __GEIGEN__::__Mat9x9_add(projectedH, M9_temp);

    Eigen::Matrix2d FMat2;
    FMat2 << lambda10, lambdag1g, lambdag1g, lambda20;
    makePDGeneral<double, 2>(FMat2);
    projectedH.m[4][4] += FMat2(0, 0);
    projectedH.m[4][8] += FMat2(0, 1);
    projectedH.m[8][4] += FMat2(1, 0);
    projectedH.m[8][8] += FMat2(1, 1);

    uint4 global_index = make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
    write_proj9_triplet12(triplet_values, row_ids, col_ids, &(global_index.x), PFPx, projectedH, Hidx * M12_Off);
}

__device__ inline void _ec_emit(int idx, int2* op, double3* of, const int* pbid,
                                double inv_dt2, int va, int vb, int vc, int vd,
                                int nv, const double* g);

__noinline__ __device__ static void _calBarrierG_mollified(
    int            kind,
    int            idx,
    int4           MMCVIDI,
    const double3* _vertexes,
    const double3* _rest_vertexes,
    double3*       _gradient,
    double         dHat,
    double         dHat_sqrt,
    double         Kappa,
    int2*          _ec_out_pair,
    double3*       _ec_out_force,
    const int*     _ec_pbid,
    double         _ec_inv_dt2)
{
    double3 v0, v1;
    if(kind == 0)
    {
        v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _vertexes[MMCVIDI.x]);
        v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.z]);
    }
    else if(kind == 1)
    {
        v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.x]);
        v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.y]);
    }
    else
    {
        v0 = __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _vertexes[MMCVIDI.x]);
        v1 = __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _vertexes[MMCVIDI.y]);
    }
    double c  = __GEIGEN__::__norm(__GEIGEN__::__v_vec_cross(v0, v1));
    double I1 = c * c;
    if(I1 == 0)
        return;
    double dis = 0.0, eps_x = 0.0;
    __GEIGEN__::Matrix12x9d PFPx;
    if(kind == 0)
    {
        _d_EE(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dis);
        eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x], _rest_vertexes[MMCVIDI.y],
                             _rest_vertexes[MMCVIDI.z], _rest_vertexes[MMCVIDI.w]);
        pFpx_pee(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, PFPx);
    }
    else if(kind == 1)
    {
        _d_PP(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], dis);
        eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x], _rest_vertexes[MMCVIDI.z],
                             _rest_vertexes[MMCVIDI.y], _rest_vertexes[MMCVIDI.w]);
        pFpx_ppp(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, PFPx);
    }
    else
    {
        _d_PE(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dis);
        eps_x = _compute_epx(_rest_vertexes[MMCVIDI.x], _rest_vertexes[MMCVIDI.w],
                             _rest_vertexes[MMCVIDI.y], _rest_vertexes[MMCVIDI.z]);
        pFpx_ppe(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, PFPx);
    }
    double I2 = dis / dHat;
    dis       = sqrt(dis);
    __GEIGEN__::Matrix3x3d F;
    __GEIGEN__::__set_Mat_val(F, 1, 0, 0, 0, c, 0, 0, 0, dis / dHat_sqrt);
    double3 n1 = make_double3(0, 1, 0);
    double3 n2 = make_double3(0, 0, 1);
    __GEIGEN__::Matrix3x3d g1, g2;
    __GEIGEN__::Matrix3x3d nn = __GEIGEN__::__v_vec_toMat(n1, n1);
    __GEIGEN__::__M_Mat_multiply(F, nn, g1);
    nn = __GEIGEN__::__v_vec_toMat(n2, n2);
    __GEIGEN__::__M_Mat_multiply(F, nn, g2);
    __GEIGEN__::Vector9 flatten_g1 = __GEIGEN__::__Mat3x3_to_vec9_double(g1);
    __GEIGEN__::Vector9 flatten_g2 = __GEIGEN__::__Mat3x3_to_vec9_double(g2);
#if (RANK == 1)
    double p1 = Kappa * 2 * (2 * dHat * dHat * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = Kappa * 2 * (I1 * dHat * dHat * (I1 - 2 * eps_x) * (I2 - 1) * (I2 + 2 * I2 * log(I2) - 1)) / (I2 * eps_x * eps_x);
#elif (RANK == 2)
    double p1 = -Kappa * 2 * (2 * dHat * dHat * log(I2) * log(I2) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = -Kappa * 2 * (2 * I1 * dHat * dHat * log(I2) * (I1 - 2 * eps_x) * (I2 - 1) * (I2 + I2 * log(I2) - 1)) / (I2 * (eps_x * eps_x));
#elif (RANK == 4)
    double p1 = -Kappa * 2 * (2 * dHat * dHat * pow(log(I2), 4) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = -Kappa * 2 * (2 * I1 * dHat * dHat * pow(log(I2), 3) * (I1 - 2 * eps_x) * (I2 - 1) * (2 * I2 + I2 * log(I2) - 2)) / (I2 * (eps_x * eps_x));
#elif (RANK == 6)
    double p1 = -Kappa * 2 * (2 * dHat * dHat * pow(log(I2), 6) * (I1 - eps_x) * (I2 - 1) * (I2 - 1)) / (eps_x * eps_x);
    double p2 = -Kappa * 2 * (2 * I1 * dHat * dHat * pow(log(I2), 5) * (I1 - 2 * eps_x) * (I2 - 1) * (3 * I2 + I2 * log(I2) - 3)) / (I2 * (eps_x * eps_x));
#endif
    __GEIGEN__::Vector9 flatten_pk1 =
        __GEIGEN__::__add9(__GEIGEN__::__s_vec9_multiply(flatten_g1, p1),
                           __GEIGEN__::__s_vec9_multiply(flatten_g2, p2));
    __GEIGEN__::Vector12 gradient_vec = __GEIGEN__::__M12x9_v9_multiply(PFPx, flatten_pk1);
    _gfxAddDirect(_gradient, MMCVIDI.x, 0, gradient_vec.v[0]);
    _gfxAddDirect(_gradient, MMCVIDI.x, 1, gradient_vec.v[1]);
    _gfxAddDirect(_gradient, MMCVIDI.x, 2, gradient_vec.v[2]);
    _gfxAddDirect(_gradient, MMCVIDI.y, 0, gradient_vec.v[3]);
    _gfxAddDirect(_gradient, MMCVIDI.y, 1, gradient_vec.v[4]);
    _gfxAddDirect(_gradient, MMCVIDI.y, 2, gradient_vec.v[5]);
    _gfxAddDirect(_gradient, MMCVIDI.z, 0, gradient_vec.v[6]);
    _gfxAddDirect(_gradient, MMCVIDI.z, 1, gradient_vec.v[7]);
    _gfxAddDirect(_gradient, MMCVIDI.z, 2, gradient_vec.v[8]);
    _gfxAddDirect(_gradient, MMCVIDI.w, 0, gradient_vec.v[9]);
    _gfxAddDirect(_gradient, MMCVIDI.w, 1, gradient_vec.v[10]);
    _gfxAddDirect(_gradient, MMCVIDI.w, 2, gradient_vec.v[11]);
    _ec_emit(idx, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2, MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w, 4, gradient_vec.v);
}

__global__ void _calBarrierGradientAndHessian(const double3*   _vertexes,
                                              const double3*   _rest_vertexes,
                                              const int4*      _collisionPair,
                                              double3*         _gradient,
                                              Eigen::Matrix3d* triplet_values,
                                              int*             row_ids,
                                              int*             col_ids,
                                              uint32_t*        _cpNum,
                                              int*             matIndex,
                                              double           dHat,
                                              double           Kappa_scalar,
                                              int              offset4,
                                              int              offset3,
                                              int              offset2,
                                              int              number,
                                              const double*    kappa_grp = nullptr,
                                              const int*       p2g       = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4 MMCVIDI = _collisionPair[idx];
    if(g_bar_trace)
    {
        int  dx  = MMCVIDI.x >= 0 ? MMCVIDI.x : (-MMCVIDI.x - 1);
        bool hit = (dx == g_tgt0 || dx == g_tgt1)
                || (MMCVIDI.y >= 0 && (MMCVIDI.y == g_tgt0 || MMCVIDI.y == g_tgt1))
                || (MMCVIDI.z >= 0 && (MMCVIDI.z == g_tgt0 || MMCVIDI.z == g_tgt1))
                || (MMCVIDI.w >= 0 && (MMCVIDI.w == g_tgt0 || MMCVIDI.w == g_tgt1));
        if(hit)
            printf("CT %d %d %d %d\n", MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
    }
    double Kappa = Kappa_scalar;
    if(kappa_grp && p2g)
    {
        int _gv = (MMCVIDI.x >= 0) ? MMCVIDI.x : (-MMCVIDI.x - 1);
        int _gg = p2g[_gv];
        if(_gg >= 0)
            Kappa = kappa_grp[_gg];
    }
    else if(g_body_kappa_desc.enabled)
    {
        Kappa *= _pair_kappa_scale(MMCVIDI);
    }
    const double dHat_sqrt     = sqrt(dHat);
    const double gassThreshold = 1e-6;

    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w >= 0)
        {
            double dis;
            _d_EE(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dis);
            dis = sqrt(dis);
            double c[12];
            pFpx_ee2_col8(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y],
                          _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, c);
            const double fnn     = dis / dHat_sqrt;
            const double I5      = fnn * fnn;
            const double pk1     = fnn * _barrier_pk1_scale(I5, Kappa, dHat);
            const double lambda0 = _barrier_lambda0(I5, dis, gassThreshold, Kappa, dHat);

            _gfxAddDirect(_gradient, MMCVIDI.x, 0, c[0] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.x, 1, c[1] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.x, 2, c[2] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.y, 0, c[3] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.y, 1, c[4] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.y, 2, c[5] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.z, 0, c[6] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.z, 1, c[7] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.z, 2, c[8] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.w, 0, c[9] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.w, 1, c[10] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.w, 2, c[11] * pk1);

            const int   Hidx         = matIndex[idx];
            const uint4 global_index = make_uint4(MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
            write_rank1_triplet<12>(triplet_values, row_ids, col_ids, &(global_index.x), c, lambda0, Hidx * M12_Off);
        }
        else
        {
            MMCVIDI.w = -MMCVIDI.w - 1;
            _calBarrierGH_mollified(0, MMCVIDI, _vertexes, _rest_vertexes, _gradient,
                                    triplet_values, row_ids, col_ids, matIndex[idx],
                                    dHat, dHat_sqrt, Kappa);
        }
    }
    else
    {
        const int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.z = -MMCVIDI.z - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;
                MMCVIDI.x = v0I;
                _calBarrierGH_mollified(1, MMCVIDI, _vertexes, _rest_vertexes, _gradient,
                                        triplet_values, row_ids, col_ids, matIndex[idx],
                                        dHat, dHat_sqrt, Kappa);
            }
            else
            {
                double dis;
                _d_PP(_vertexes[v0I], _vertexes[MMCVIDI.y], dis);
                dis = sqrt(dis);
                double c[6];
                pFpx_pp2_vec6(_vertexes[v0I], _vertexes[MMCVIDI.y], dHat_sqrt, c);
                const double fnn     = dis / dHat_sqrt;
                const double I5      = fnn * fnn;
                const double pk1     = _barrier_pp_pk1(fnn, I5, Kappa, dHat);
                const double lambda0 = _barrier_lambda0(I5, dis, gassThreshold, Kappa, dHat);

                _gfxAddDirect(_gradient, v0I, 0, c[0] * pk1);
                _gfxAddDirect(_gradient, v0I, 1, c[1] * pk1);
                _gfxAddDirect(_gradient, v0I, 2, c[2] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.y, 0, c[3] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.y, 1, c[4] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.y, 2, c[5] * pk1);

                const int   Hidx         = matIndex[idx];
                const uint2 global_index = make_uint2(v0I, MMCVIDI.y);
                const int   triplet_off  = Hidx * M6_Off + offset3 * M9_Off + offset4 * M12_Off;
                write_rank1_triplet<6>(triplet_values, row_ids, col_ids, &(global_index.x), c, lambda0, triplet_off);
            }
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.x = v0I;
                MMCVIDI.w = -MMCVIDI.w - 1;
                _calBarrierGH_mollified(2, MMCVIDI, _vertexes, _rest_vertexes, _gradient,
                                        triplet_values, row_ids, col_ids, matIndex[idx],
                                        dHat, dHat_sqrt, Kappa);
            }
            else
            {
                double dis;
                _d_PE(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dis);
                dis = sqrt(dis);
                double c[9];
                pFpx_pe2_col3(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dHat_sqrt, c);
                const double fnn     = dis / dHat_sqrt;
                const double I5      = fnn * fnn;
                const double pk1     = fnn * _barrier_pk1_scale(I5, Kappa, dHat);
                const double lambda0 = _barrier_lambda0(I5, dis, gassThreshold, Kappa, dHat);

                _gfxAddDirect(_gradient, v0I, 0, c[0] * pk1);
                _gfxAddDirect(_gradient, v0I, 1, c[1] * pk1);
                _gfxAddDirect(_gradient, v0I, 2, c[2] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.y, 0, c[3] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.y, 1, c[4] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.y, 2, c[5] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.z, 0, c[6] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.z, 1, c[7] * pk1);
                _gfxAddDirect(_gradient, MMCVIDI.z, 2, c[8] * pk1);

                const int   Hidx         = matIndex[idx];
                const uint3 global_index = make_uint3(v0I, MMCVIDI.y, MMCVIDI.z);
                const int   triplet_off  = Hidx * M9_Off + offset4 * M12_Off;
                write_rank1_triplet<9>(triplet_values, row_ids, col_ids, &(global_index.x), c, lambda0, triplet_off);
            }
        }
        else
        {
            double dis;
            _d_PT(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dis);
            dis = sqrt(dis);
            double c[12];
            pFpx_pt2_col8(_vertexes[v0I], _vertexes[MMCVIDI.y],
                          _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, c);
            const double fnn     = dis / dHat_sqrt;
            const double I5      = fnn * fnn;
            const double pk1     = fnn * _barrier_pk1_scale(I5, Kappa, dHat);
            const double lambda0 = _barrier_lambda0(I5, dis, gassThreshold, Kappa, dHat);

            _gfxAddDirect(_gradient, v0I, 0, c[0] * pk1);
            _gfxAddDirect(_gradient, v0I, 1, c[1] * pk1);
            _gfxAddDirect(_gradient, v0I, 2, c[2] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.y, 0, c[3] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.y, 1, c[4] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.y, 2, c[5] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.z, 0, c[6] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.z, 1, c[7] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.z, 2, c[8] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.w, 0, c[9] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.w, 1, c[10] * pk1);
            _gfxAddDirect(_gradient, MMCVIDI.w, 2, c[11] * pk1);

            const int   Hidx         = matIndex[idx];
            const uint4 global_index = make_uint4(v0I, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w);
            write_rank1_triplet<12>(triplet_values, row_ids, col_ids, &(global_index.x), c, lambda0, Hidx * M12_Off);
        }
    }
}

__global__ void _calSelfCloseVal(const double3* _vertexes,
                                 const int4*    _collisionPair,
                                 int4*          _close_collisionPair,
                                 double*        _close_collisionVal,
                                 uint32_t*      _close_cpNum,
                                 double         dTol,
                                 int            number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4   MMCVIDI = _collisionPair[idx];
    double dist2   = _selfConstraintVal(_vertexes, MMCVIDI);
    if(dist2 < dTol)
    {
        int tidx                   = atomicAdd(_close_cpNum, 1);
        _close_collisionPair[tidx] = MMCVIDI;
        _close_collisionVal[tidx]  = dist2;
    }
}

__global__ void _checkSelfCloseVal(const double3* _vertexes,
                                   int*           _isChange,
                                   int4*          _close_collisionPair,
                                   double*        _close_collisionVal,
                                   int            number,
                                   int*           _isChange_grp = nullptr,
                                   const int*     p2g           = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4   MMCVIDI = _close_collisionPair[idx];
    double dist2   = _selfConstraintVal(_vertexes, MMCVIDI);
    if(dist2 < _close_collisionVal[idx])
    {
        *_isChange = 1;
        // [multi-env per-group κ] flag only THIS pair's env (intra-env after P1).
        if(_isChange_grp && p2g)
        { int _gv = (MMCVIDI.x >= 0) ? MMCVIDI.x : (-MMCVIDI.x - 1); int _gg = p2g[_gv]; if(_gg >= 0) _isChange_grp[_gg] = 1; }  /* [-1 guard] */
    }
}


__global__ void _reduct_MSelfDist(const double3* _vertexes,
                                  int4*          _collisionPairs,
                                  double2*       _queue,
                                  int            number)
{
    int                       idof = blockIdx.x * blockDim.x;
    int                       idx  = threadIdx.x + idof;
    extern __shared__ double2 sdata[];

    double2 temp = make_double2(0.0, 0.0);
    if(idx < number)
    {
        int4   MMCVIDI = _collisionPairs[idx];
        double tempv   = _selfConstraintVal(_vertexes, MMCVIDI);
        temp = make_double2(1.0 / tempv, tempv);
    }
    int     warpTid = threadIdx.x % 32;
    int     warpId  = (threadIdx.x >> 5);
    double  nextTp;
    int     warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp.x, i);
        double tempMax = __shfl_down_sync(0xffffffff, temp.y, i);
        temp.x         = std::max(temp.x, tempMin);
        temp.y         = std::max(temp.y, tempMax);
    }
    if(warpTid == 0)
    {
        sdata[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? sdata[warpTid] : make_double2(0.0, 0.0);

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp.x, i);
            double tempMax = __shfl_down_sync(0xffffffff, temp.y, i);
            temp.x         = std::max(temp.x, tempMin);
            temp.y         = std::max(temp.y, tempMax);
        }
    }
    if(threadIdx.x == 0)
    {
        _queue[blockIdx.x] = temp;
    }
}

__global__ void _calFrictionGradient_gd(const double3* _vertexes,
                                        const double3* _o_vertexes,
                                        const double3* _normal,
                                        const const uint32_t* _last_collisionPair_gd,
                                        double3* _gradient,
                                        int      number,
                                        double   dt,
                                        double   eps2,
                                        double*  lastH,
                                        double   coef,
                                        const double* vert_mu_gd)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double   eps    = sqrt(eps2);
    double3  normal = *_normal;
    uint32_t gidx   = _last_collisionPair_gd[idx];
    double3  Vdiff  = __GEIGEN__::__minus(_vertexes[gidx], _o_vertexes[gidx]);
    if(g_fric_anchor_gd_d) Vdiff = __GEIGEN__::__add(Vdiff, g_fric_anchor_gd_d[idx]);   // [fric-anchor]
    double3  VProj  = __GEIGEN__::__minus(
        Vdiff, __GEIGEN__::__s_vec_multiply(normal, __GEIGEN__::__v_vec_dot(Vdiff, normal)));
    double VProjMag2 = __GEIGEN__::__squaredNorm(VProj);
    double coeff_gd = (vert_mu_gd ? vert_mu_gd[gidx] : coef) * lastH[idx];
    if(VProjMag2 > eps2)
    {
        double3 gdf = __GEIGEN__::__s_vec_multiply(VProj, coeff_gd / sqrt(VProjMag2));
        _gradient[gidx] = __GEIGEN__::__add(_gradient[gidx], gdf);
    }
    else
    {
        double f1_div;
        Friction::f1_SF_div_relDXNorm(VProjMag2, eps, f1_div);
        double3 gdf = __GEIGEN__::__s_vec_multiply(VProj, coeff_gd * f1_div);
        _gradient[gidx] = __GEIGEN__::__add(_gradient[gidx], gdf);
    }
}

__global__ void _calFrictionGradient(const double3*    _vertexes,
                                     const double3*    _o_vertexes,
                                     const const int4* _last_collisionPair,
                                     double3*          _gradient,
                                     int               number,
                                     double            dt,
                                     double2*          distCoord,
                                     __GEIGEN__::Matrix3x2d* tanBasis,
                                     double                  eps2,
                                     double*                 lastH,
                                     double                  coef,
                                     const double*           vert_mu)
{
    double eps = std::sqrt(eps2);
    int    idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4    MMCVIDI = _last_collisionPair[idx];
    const double mu = _pair_mu(MMCVIDI, vert_mu, coef);  // [per-body friction]
    double3 relDX3D;
    if(MMCVIDI.x >= 0)
    {
        Friction::computeRelDX_EE(
            __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
            __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
            __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
            __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
            distCoord[idx].x,
            distCoord[idx].y,
            relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]

        __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
        double2 relDX       = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);
        double  relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
        if(relDXSqNorm > eps2)
        {
            relDX = __GEIGEN__::__s_vec_multiply(relDX, 1.0 / sqrt(relDXSqNorm));
        }
        else
        {
            double f1_div_relDXNorm;
            Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
            relDX = __GEIGEN__::__s_vec_multiply(relDX, f1_div_relDXNorm);
        }
        __GEIGEN__::Vector12 TTTDX;
        Friction::liftRelDXTanToMesh_EE(
            relDX, tanBasis[idx], distCoord[idx].x, distCoord[idx].y, TTTDX);
        TTTDX = __GEIGEN__::__s_vec12_multiply(TTTDX, lastH[idx] * mu);
        {
            _gfxAddDirect(_gradient, MMCVIDI.x, 0, TTTDX.v[0]);
            _gfxAddDirect(_gradient, MMCVIDI.x, 1, TTTDX.v[1]);
            _gfxAddDirect(_gradient, MMCVIDI.x, 2, TTTDX.v[2]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 0, TTTDX.v[3]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 1, TTTDX.v[4]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 2, TTTDX.v[5]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 0, TTTDX.v[6]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 1, TTTDX.v[7]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 2, TTTDX.v[8]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 0, TTTDX.v[9]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 1, TTTDX.v[10]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 2, TTTDX.v[11]);
        }
    }
    else
    {
        int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            MMCVIDI.x = v0I;

            Friction::computeRelDX_PP(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]

            __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
            double2 relDX       = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);
            double  relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
            if(relDXSqNorm > eps2)
            {
                relDX = __GEIGEN__::__s_vec_multiply(relDX, 1.0 / sqrt(relDXSqNorm));
            }
            else
            {
                double f1_div_relDXNorm;
                Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
                relDX = __GEIGEN__::__s_vec_multiply(relDX, f1_div_relDXNorm);
            }

            __GEIGEN__::Vector6 TTTDX;
            Friction::liftRelDXTanToMesh_PP(relDX, tanBasis[idx], TTTDX);
            TTTDX = __GEIGEN__::__s_vec6_multiply(TTTDX, lastH[idx] * mu);
            {
                _gfxAddDirect(_gradient, MMCVIDI.x, 0, TTTDX.v[0]);
                _gfxAddDirect(_gradient, MMCVIDI.x, 1, TTTDX.v[1]);
                _gfxAddDirect(_gradient, MMCVIDI.x, 2, TTTDX.v[2]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 0, TTTDX.v[3]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 1, TTTDX.v[4]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 2, TTTDX.v[5]);
            }
        }
        else if(MMCVIDI.w < 0)
        {
            MMCVIDI.x = v0I;
            Friction::computeRelDX_PE(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                distCoord[idx].x,
                relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]

            __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
            double2 relDX       = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);
            double  relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
            if(relDXSqNorm > eps2)
            {
                relDX = __GEIGEN__::__s_vec_multiply(relDX, 1.0 / sqrt(relDXSqNorm));
            }
            else
            {
                double f1_div_relDXNorm;
                Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
                relDX = __GEIGEN__::__s_vec_multiply(relDX, f1_div_relDXNorm);
            }
            __GEIGEN__::Vector9 TTTDX;
            Friction::liftRelDXTanToMesh_PE(relDX, tanBasis[idx], distCoord[idx].x, TTTDX);
            TTTDX = __GEIGEN__::__s_vec9_multiply(TTTDX, lastH[idx] * mu);
            {
                _gfxAddDirect(_gradient, MMCVIDI.x, 0, TTTDX.v[0]);
                _gfxAddDirect(_gradient, MMCVIDI.x, 1, TTTDX.v[1]);
                _gfxAddDirect(_gradient, MMCVIDI.x, 2, TTTDX.v[2]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 0, TTTDX.v[3]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 1, TTTDX.v[4]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 2, TTTDX.v[5]);
                _gfxAddDirect(_gradient, MMCVIDI.z, 0, TTTDX.v[6]);
                _gfxAddDirect(_gradient, MMCVIDI.z, 1, TTTDX.v[7]);
                _gfxAddDirect(_gradient, MMCVIDI.z, 2, TTTDX.v[8]);
            }
        }
        else
        {
            MMCVIDI.x = v0I;
            Friction::computeRelDX_PT(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
                distCoord[idx].x,
                distCoord[idx].y,
                relDX3D);
        if(g_fric_anchor_d) relDX3D = __GEIGEN__::__add(relDX3D, g_fric_anchor_d[idx]);   // [fric-anchor]

            __GEIGEN__::Matrix2x3d tB_T = __GEIGEN__::__Transpose3x2(tanBasis[idx]);
            double2 relDX = __GEIGEN__::__M2x3_v3_multiply(tB_T, relDX3D);

            double relDXSqNorm = __GEIGEN__::__squaredNorm(relDX);
            if(relDXSqNorm > eps2)
            {
                relDX = __GEIGEN__::__s_vec_multiply(relDX, 1.0 / sqrt(relDXSqNorm));
            }
            else
            {
                double f1_div_relDXNorm;
                Friction::f1_SF_div_relDXNorm(relDXSqNorm, eps, f1_div_relDXNorm);
                relDX = __GEIGEN__::__s_vec_multiply(relDX, f1_div_relDXNorm);
            }
            __GEIGEN__::Vector12 TTTDX;
            Friction::liftRelDXTanToMesh_PT(
                relDX, tanBasis[idx], distCoord[idx].x, distCoord[idx].y, TTTDX);
            TTTDX = __GEIGEN__::__s_vec12_multiply(TTTDX, lastH[idx] * mu);

            _gfxAddDirect(_gradient, MMCVIDI.x, 0, TTTDX.v[0]);
            _gfxAddDirect(_gradient, MMCVIDI.x, 1, TTTDX.v[1]);
            _gfxAddDirect(_gradient, MMCVIDI.x, 2, TTTDX.v[2]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 0, TTTDX.v[3]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 1, TTTDX.v[4]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 2, TTTDX.v[5]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 0, TTTDX.v[6]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 1, TTTDX.v[7]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 2, TTTDX.v[8]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 0, TTTDX.v[9]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 1, TTTDX.v[10]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 2, TTTDX.v[11]);
        }
    }
}


// [Step B] optional per-contact export hook. When _ec_out_pair != nullptr, each
// contact also writes (bodyA,bodyB) and the physical contact force on bodyA
// (N) = -(sum of this contact's gradient over bodyA's verts)/dt^2. bodyA = body
// of the first vertex; same-body (self) contacts get bodyB==bodyA (consumer
// skips). nullptr -> no-op (solve path unchanged).
__device__ inline void _ec_emit(int idx, int2* op, double3* of, const int* pbid,
                                double inv_dt2, int va, int vb, int vc, int vd,
                                int nv, const double* g)
{
    if(!op)
        return;
    int    vs[4] = {va, vb, vc, vd};
    int    bA = pbid[va], bB = pbid[va];
    double fx = 0, fy = 0, fz = 0;
    for(int k = 0; k < nv; k++)
    {
        int b = pbid[vs[k]];
        if(b == bA)
        {
            fx += g[3 * k]; fy += g[3 * k + 1]; fz += g[3 * k + 2];
        }
        else
            bB = b;
    }
    op[idx] = make_int2(bA, bB);
    of[idx] = make_double3(-fx * inv_dt2, -fy * inv_dt2, -fz * inv_dt2);
}

__global__ void _calBarrierGradient(const double3*    _vertexes,
                                    const double3*    _rest_vertexes,
                                    const const int4* _collisionPair,
                                    double3*          _gradient,
                                    double            dHat,
                                    double            Kappa_scalar,
                                    int               number,
                                    const double*     kappa_grp = nullptr,
                                    const int*        p2g       = nullptr,
                                    int2*             _ec_out_pair  = nullptr,
                                    double3*          _ec_out_force = nullptr,
                                    const int*        _ec_pbid      = nullptr,
                                    double            _ec_inv_dt2   = 0.0,
                                    bool              apply_body_kappa = true)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4   MMCVIDI = _collisionPair[idx];
    double Kappa   = Kappa_scalar;
    if(kappa_grp && p2g)
    {
        int _gv = (MMCVIDI.x >= 0) ? MMCVIDI.x : (-MMCVIDI.x - 1);
        int _gg = p2g[_gv];
        if(_gg >= 0)
            Kappa = kappa_grp[_gg];
    }
    else if(apply_body_kappa && g_body_kappa_desc.enabled)
    {
        Kappa *= _pair_kappa_scale(MMCVIDI);
    }
    const double dHat_sqrt = sqrt(dHat);

    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w >= 0)
        {
            double dis;
            _d_EE(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dis);
            dis = sqrt(dis);
            double g[12];
            pFpx_ee2_col8(_vertexes[MMCVIDI.x], _vertexes[MMCVIDI.y],
                          _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, g);
            const double fnn = dis / dHat_sqrt;
            const double I5  = fnn * fnn;
            const double pk1 = fnn * _barrier_pk1_scale(I5, Kappa, dHat);
#pragma unroll
            for(int k = 0; k < 12; ++k)
                g[k] *= pk1;

            _gfxAddDirect(_gradient, MMCVIDI.x, 0, g[0]);
            _gfxAddDirect(_gradient, MMCVIDI.x, 1, g[1]);
            _gfxAddDirect(_gradient, MMCVIDI.x, 2, g[2]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 0, g[3]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 1, g[4]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 2, g[5]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 0, g[6]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 1, g[7]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 2, g[8]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 0, g[9]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 1, g[10]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 2, g[11]);
            _ec_emit(idx, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2,
                     MMCVIDI.x, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w, 4, g);
        }
        else
        {
            MMCVIDI.w = -MMCVIDI.w - 1;
            _calBarrierG_mollified(0, idx, MMCVIDI, _vertexes, _rest_vertexes, _gradient,
                                   dHat, dHat_sqrt, Kappa, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2);
        }
    }
    else
    {
        const int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.z = -MMCVIDI.z - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;
                MMCVIDI.x = v0I;
                _calBarrierG_mollified(1, idx, MMCVIDI, _vertexes, _rest_vertexes, _gradient,
                                       dHat, dHat_sqrt, Kappa, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2);
            }
            else
            {
                double dis;
                _d_PP(_vertexes[v0I], _vertexes[MMCVIDI.y], dis);
                dis = sqrt(dis);
                double g[6];
                pFpx_pp2_vec6(_vertexes[v0I], _vertexes[MMCVIDI.y], dHat_sqrt, g);
                const double fnn = dis / dHat_sqrt;
                const double I5  = fnn * fnn;
                const double pk1 = _barrier_pp_pk1(fnn, I5, Kappa, dHat);
#pragma unroll
                for(int k = 0; k < 6; ++k)
                    g[k] *= pk1;

                _gfxAddDirect(_gradient, v0I, 0, g[0]);
                _gfxAddDirect(_gradient, v0I, 1, g[1]);
                _gfxAddDirect(_gradient, v0I, 2, g[2]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 0, g[3]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 1, g[4]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 2, g[5]);
                _ec_emit(idx, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2,
                         v0I, MMCVIDI.y, 0, 0, 2, g);
            }
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.x = v0I;
                MMCVIDI.w = -MMCVIDI.w - 1;
                _calBarrierG_mollified(2, idx, MMCVIDI, _vertexes, _rest_vertexes, _gradient,
                                       dHat, dHat_sqrt, Kappa, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2);
            }
            else
            {
                double dis;
                _d_PE(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dis);
                dis = sqrt(dis);
                double g[9];
                pFpx_pe2_col3(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dHat_sqrt, g);
                const double fnn = dis / dHat_sqrt;
                const double I5  = fnn * fnn;
                const double pk1 = fnn * _barrier_pk1_scale(I5, Kappa, dHat);
#pragma unroll
                for(int k = 0; k < 9; ++k)
                    g[k] *= pk1;

                _gfxAddDirect(_gradient, v0I, 0, g[0]);
                _gfxAddDirect(_gradient, v0I, 1, g[1]);
                _gfxAddDirect(_gradient, v0I, 2, g[2]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 0, g[3]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 1, g[4]);
                _gfxAddDirect(_gradient, MMCVIDI.y, 2, g[5]);
                _gfxAddDirect(_gradient, MMCVIDI.z, 0, g[6]);
                _gfxAddDirect(_gradient, MMCVIDI.z, 1, g[7]);
                _gfxAddDirect(_gradient, MMCVIDI.z, 2, g[8]);
                _ec_emit(idx, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2,
                         v0I, MMCVIDI.y, MMCVIDI.z, 0, 3, g);
            }
        }
        else
        {
            double dis;
            _d_PT(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dis);
            dis = sqrt(dis);
            double g[12];
            pFpx_pt2_col8(_vertexes[v0I], _vertexes[MMCVIDI.y],
                          _vertexes[MMCVIDI.z], _vertexes[MMCVIDI.w], dHat_sqrt, g);
            const double fnn = dis / dHat_sqrt;
            const double I5  = fnn * fnn;
            const double pk1 = fnn * _barrier_pk1_scale(I5, Kappa, dHat);
#pragma unroll
            for(int k = 0; k < 12; ++k)
                g[k] *= pk1;

            _gfxAddDirect(_gradient, v0I, 0, g[0]);
            _gfxAddDirect(_gradient, v0I, 1, g[1]);
            _gfxAddDirect(_gradient, v0I, 2, g[2]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 0, g[3]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 1, g[4]);
            _gfxAddDirect(_gradient, MMCVIDI.y, 2, g[5]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 0, g[6]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 1, g[7]);
            _gfxAddDirect(_gradient, MMCVIDI.z, 2, g[8]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 0, g[9]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 1, g[10]);
            _gfxAddDirect(_gradient, MMCVIDI.w, 2, g[11]);
            _ec_emit(idx, _ec_out_pair, _ec_out_force, _ec_pbid, _ec_inv_dt2,
                     v0I, MMCVIDI.y, MMCVIDI.z, MMCVIDI.w, 4, g);
        }
    }
}

__global__ void _calKineticGradient(
    double3* vertexes, double3* xTilta, double3* gradient, double* masses, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    double3 deltaX = __GEIGEN__::__minus(vertexes[idx], xTilta[idx]);
    //masses[idx] = 1;
    gradient[idx] = make_double3(
        deltaX.x * masses[idx], deltaX.y * masses[idx], deltaX.z * masses[idx]);
    //printf("%f  %f  %f\n", gradient[idx].x, gradient[idx].y, gradient[idx].z);
}

__global__ void _calKineticEnergy(
    double3* vertexes, double3* xTilta, double3* gradient, double* masses, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    double3 deltaX = __GEIGEN__::__minus(vertexes[idx], xTilta[idx]);
    gradient[idx]  = make_double3(
        deltaX.x * masses[idx], deltaX.y * masses[idx], deltaX.z * masses[idx]);
}

__global__ void _computeSoftConstraintGradientAndHessian(const double3* vertexes,
                                                         const double3* targetVert,
                                                         const uint32_t* targetInd,
                                                         double3*  gradient,
                                                         uint32_t* _gpNum,
                                                         Eigen::Matrix3d* triplet_values,
                                                         int*   row_ids,
                                                         int*   col_ids,
                                                         double motionRate,
                                                         double rate,
                                                         int    global_offset,
                                                         int global_hessian_fem_offset,
                                                         const int*     stitch_paired_vertex,
                                                         const double3* stitch_rest_offset,
                                                         const int*     stitch_abd_body_id,
                                                         const __GEIGEN__::Vector12* abd_body_q,
                                                         int number,
                                                         const int* d_global_offset = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    if(d_global_offset)
        global_offset = *d_global_offset;
    uint32_t vInd = targetInd[idx];
    double   x = vertexes[vInd].x, y = vertexes[vInd].y, z = vertexes[vInd].z;
    double   a, b, c;
    // For bilateral stitch springs, compute target dynamically from current ABD vertex.
    // [stitch local-frame fix] target = anchor_world + A_now * local_offset where
    // local_offset is in the ABD body's rest frame.  Per the canonical q layout in
    // abd_jacobi_matrix.inl operator*(ABDJacobi, Vector12):
    //   q[3..5]  = A.row(0),  q[6..8]  = A.row(1),  q[9..11] = A.row(2)
    // So (A * lo).x = q[3]*lo.x + q[4]*lo.y + q[5]*lo.z, etc.
    // Without this, the stitch target only follows ABD translation, not rotation,
    // so FEM mesh visibly fails to track ABD rotation.
    if(stitch_paired_vertex && stitch_paired_vertex[idx] >= 0)
    {
        int abd_idx = stitch_paired_vertex[idx];
        double3 lo = stitch_rest_offset[idx];
        if(abd_body_q != nullptr && stitch_abd_body_id != nullptr)
        {
            int bid = stitch_abd_body_id[idx];
            const __GEIGEN__::Vector12& q = abd_body_q[bid];
            // Previous code used q[3]/q[6]/q[9] for the x-component, which is
            // A.col(0)·lo = (A^T·lo)[0] — wrong for non-symmetric A.  Only
            // worked when A ≈ scale·I (Animated mode where ABD barely rotates).
            a = vertexes[abd_idx].x + q.v[3] * lo.x + q.v[4] * lo.y + q.v[5]  * lo.z;
            b = vertexes[abd_idx].y + q.v[6] * lo.x + q.v[7] * lo.y + q.v[8]  * lo.z;
            c = vertexes[abd_idx].z + q.v[9] * lo.x + q.v[10] * lo.y + q.v[11] * lo.z;
        }
        else
        {
            // Fallback: legacy world-frame offset (no rotation tracking).
            a = vertexes[abd_idx].x + lo.x;
            b = vertexes[abd_idx].y + lo.y;
            c = vertexes[abd_idx].z + lo.z;
        }
    }
    else
    {
        a = targetVert[idx].x;
        b = targetVert[idx].y;
        c = targetVert[idx].z;
    }
    //double dis = __GEIGEN__::__squaredNorm(__GEIGEN__::__minus(vertexes[vInd], targetVert[idx]));
    //printf("%f\n", dis);
    double d = motionRate;
    {
        _gfxAddDirect(gradient, vInd, 0, d * rate * rate * (x - a));
        _gfxAddDirect(gradient, vInd, 1, d * rate * rate * (y - b));
        _gfxAddDirect(gradient, vInd, 2, d * rate * rate * (z - c));
    }
    __GEIGEN__::Matrix3x3d Hpg;
    Hpg.m[0][0] = rate * rate * d;
    Hpg.m[0][1] = 0;
    Hpg.m[0][2] = 0;
    Hpg.m[1][0] = 0;
    Hpg.m[1][1] = rate * rate * d;
    Hpg.m[1][2] = 0;
    Hpg.m[2][0] = 0;
    Hpg.m[2][1] = 0;
    Hpg.m[2][2] = rate * rate * d;
    int pidx    = atomicAdd(_gpNum, 1);
    //H3x3[pidx]    = Hpg;
    //D1Index[pidx] = vInd;
    vInd += global_hessian_fem_offset;
    write_triplet<3, 3>(triplet_values, row_ids, col_ids, &vInd, Hpg.m, global_offset + idx);
    //_environment_collisionPair[atomicAdd(_gpNum, 1)] = surfVertIds[idx];
}

__global__ void _computeSoftConstraintGradient(const double3*  vertexes,
                                               const double3*  targetVert,
                                               const uint32_t* targetInd,
                                               double3*        gradient,
                                               double          motionRate,
                                               double          rate,
                                               const int*      stitch_paired_vertex,
                                               const double3*  stitch_rest_offset,
                                               const int*      stitch_abd_body_id,
                                               const __GEIGEN__::Vector12* abd_body_q,
                                               int             number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    uint32_t vInd = targetInd[idx];
    double   x = vertexes[vInd].x, y = vertexes[vInd].y, z = vertexes[vInd].z;
    double   a, b, c;
    // [stitch local-frame fix] see _computeSoftConstraintGradientAndHessian
    if(stitch_paired_vertex && stitch_paired_vertex[idx] >= 0)
    {
        int abd_idx = stitch_paired_vertex[idx];
        double3 lo = stitch_rest_offset[idx];
        if(abd_body_q != nullptr && stitch_abd_body_id != nullptr)
        {
            int bid = stitch_abd_body_id[idx];
            const __GEIGEN__::Vector12& q = abd_body_q[bid];
            // q[3..5]/q[6..8]/q[9..11] = A.row(0/1/2); see _computeSoftConstraintGradientAndHessian.
            a = vertexes[abd_idx].x + q.v[3] * lo.x + q.v[4] * lo.y + q.v[5]  * lo.z;
            b = vertexes[abd_idx].y + q.v[6] * lo.x + q.v[7] * lo.y + q.v[8]  * lo.z;
            c = vertexes[abd_idx].z + q.v[9] * lo.x + q.v[10] * lo.y + q.v[11] * lo.z;
        }
        else
        {
            a = vertexes[abd_idx].x + lo.x;
            b = vertexes[abd_idx].y + lo.y;
            c = vertexes[abd_idx].z + lo.z;
        }
    }
    else
    {
        a = targetVert[idx].x;
        b = targetVert[idx].y;
        c = targetVert[idx].z;
    }
    //double dis = __GEIGEN__::__squaredNorm(__GEIGEN__::__minus(vertexes[vInd], targetVert[idx]));
    //printf("%f\n", dis);
    double d = motionRate;
    {
        _gfxAddDirect(gradient, vInd, 0, d * rate * rate * (x - a));
        _gfxAddDirect(gradient, vInd, 1, d * rate * rate * (y - b));
        _gfxAddDirect(gradient, vInd, 2, d * rate * rate * (z - c));
    }
}

// [iron-law] mark every body of a quarantined env in the ground-skip table so
// ground DETECTION and ground-CCD ALPHA both stop seeing its infeasible
// vertices (both kernel families take _ground_skip_body).
__global__ void _mark_env_ground_skip(int* skip, const int* b2g, int env, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if(b >= nb) return;
    if(b2g[b] == env) skip[b] = 1;
}

// [iron-law completion] per-env non-finite-direction scan: flags[g]=1 when any
// vertex of env g has a NaN/Inf PCG direction component — the trigger to
// quarantine a naturally-diverging env BEFORE the CCD chain trips on its NaNs.
// Also supports zero-D2H device quarantine: marks quar[g]=1 directly and sets
// any_flags[0]=1 (newly quarantined) and any_flags[1]=1 (any quarantined).
__global__ void _scan_dir_nonfinite(const double3* dir,
                                    const int*     p2g,
                                    int*           flags,
                                    int            n,
                                    int*           quar      = nullptr,
                                    int*           any_flags = nullptr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    double3 d = dir[i];
    if(isfinite(d.x) && isfinite(d.y) && isfinite(d.z)) return;
    int g = p2g[i];
    if(g >= 0)
    {
        atomicOr(flags + g, 1);
        if(quar)
        {
            if(atomicExch(quar + g, 1) == 0 && any_flags)
                atomicOr(any_flags + 0, 1);
            if(any_flags)
                atomicOr(any_flags + 1, 1);
        }
    }
}

__global__ void _sync_quarantined_ground_skip(int*       skip,
                                              const int* b2g,
                                              const int* quar,
                                              const int* any_flags,
                                              int        nb)
{
    if(any_flags && any_flags[0] == 0)
        return;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if(b >= nb)
        return;
    int g = b2g[b];
    if(g >= 0 && quar[g])
        skip[b] = 1;
}

// [iron-law completion] zero the direction of every quarantined env: its
// positions stay frozen (alpha==0 keeps temp verbatim) and a ZERO direction
// gives neutral CCD candidates — the quarantined env becomes fully inert to
// every downstream consumer (CCD alpha fail-fast, global convergence norm).
__global__ void _zero_dir_quarantined(double3* dir, const int* p2g, const int* quar, int n,
                                      const int* any_flags = nullptr)
{
    if(any_flags && any_flags[1] == 0)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = p2g[i];
    if(g >= 0 && quar[g]) dir[i] = make_double3(0.0, 0.0, 0.0);
}

// [iron-law] FLAG-ONLY infeasibility probe (no pair-list side effects): the
// frame-start quarantine scan must run BEFORE any CCD-alpha kernel of the new
// frame — teleports/drives can make an env infeasible between frames, and the
// collision state is carried over from the previous frame's last build, so the
// CCD fail-fast would otherwise fire before any detection sees the new state.
__global__ void _probe_ground_infeasible(const double3*  vertexes,
                                         const uint32_t* surfVertIds,
                                         const double*   g_offset,
                                         const double3*  g_normal,
                                         int             number,
                                         const int*      _point_body_id,
                                         const int*      _ground_skip_body,
                                         int             _ground_body_count,
                                         int*            _gdCollapse)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number) return;
    int svI = surfVertIds[idx];
    if(_point_body_id && _ground_skip_body && _ground_body_count > 0)
    {
        int bid = _point_body_id[svI];
        if(bid >= 0 && bid < _ground_body_count && _ground_skip_body[bid])
            return;
    }
    double dist = __GEIGEN__::__v_vec_dot(*g_normal, vertexes[svI]) - *g_offset;
    if(!isfinite(dist) || dist <= 0.0)
        atomicMin(_gdCollapse, -(svI + 1));
}

__global__ void _GroundCollisionDetect(const double3*  vertexes,
                                       const uint32_t* surfVertIds,
                                       const double*   g_offset,
                                       const double3*  g_normal,
                                       uint32_t* _environment_collisionPair,
                                       uint32_t* _gpNum,
                                       double    dHat,
                                       int       number,
                                       const int* _point_body_id,
                                       const int* _ground_skip_body,
                                       int        _ground_body_count,
                                       int*       _gdCollapse)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int svI = surfVertIds[idx];
    if(_point_body_id && _ground_skip_body && _ground_body_count > 0)
    {
        int bid = _point_body_id[svI];
        if(bid >= 0 && bid < _ground_body_count && _ground_skip_body[bid])
            return;
    }
    double dist = __GEIGEN__::__v_vec_dot(*g_normal, vertexes[svI]) - *g_offset;
    if(!isfinite(dist) || dist <= 0.0)
    {
        // A non-positive distance is outside the logarithmic barrier domain.
        atomicMin(_gdCollapse, -(svI + 1));
        _environment_collisionPair[atomicAdd(_gpNum, 1)] = svI;
        return;
    }
    if(dist * dist > dHat)
        return;

    _environment_collisionPair[atomicAdd(_gpNum, 1)] = svI;
}

__global__ void _getTotalForce(const double3* _force0, double3* _force, int number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    _force[idx].x += _force0[idx].x;
    _force[idx].y += _force0[idx].y;
    _force[idx].z += _force0[idx].z;
}


__global__ void _computeGroundGradientAndHessian(const double3* vertexes,
                                                 const double*  g_offset,
                                                 const double3* g_normal,
                                                 const uint32_t* _environment_collisionPair,
                                                 double3*  gradient,
                                                 uint32_t* _gpNum,
                                                 Eigen::Matrix3d* triplet_values,
                                                 int*   row_ids,
                                                 int*   col_ids,
                                                 double dHat,
                                                 double Kappa_scalar,
                                                 int    global_offset,
                                                 int    number,
                                                 const double* kappa_grp = nullptr,
                                                 const int*    p2g       = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double3      normal = *g_normal;
    unsigned int gidx   = _environment_collisionPair[idx];
    // [multi-env per-group κ] ground pair is a single vertex; nullptr → scalar (baseline).
    double Kappa = (kappa_grp && p2g && p2g[gidx] >= 0)
                 ? kappa_grp[p2g[gidx]]
                 : (Kappa_scalar * _gd_kappa_scale((int)gidx)) /* [-1 guard] */;
    double dist  = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
    double dist2 = dist * dist;
    // No d~0 clamp here: ground CCD preserves a numerical interior margin and
    // buildCP() rejects any state that nevertheless leaves the strict domain.

    double t   = dist2 - dHat;
    double g_b = t * log(dist2 / dHat) * -2.0 - (t * t) / dist2;

    double H_b = (log(dist2 / dHat) * -2.0 - t * 4.0 / dist2)
                 + 1.0 / (dist2 * dist2) * (t * t);

    //printf("H_b   dist   g_b    is  %lf  %lf  %lf\n", H_b, dist2, g_b);

    double3 grad = __GEIGEN__::__s_vec_multiply(normal, Kappa * g_b * 2 * dist);

    {
        _gfxAddDirect(gradient, gidx, 0, grad.x);
        _gfxAddDirect(gradient, gidx, 1, grad.y);
        _gfxAddDirect(gradient, gidx, 2, grad.z);
    }

    // [PSD clamp] the log-barrier's curvature coefficient goes NEGATIVE in part
    // of its range; upstream commented out the `if(param > 0)` guard, so the
    // ground contact injected an INDEFINITE rank-1 block (Kappa*param*nn^T,
    // param<0) into the global Hessian — Newton directions lose their descent
    // guarantee along that mode. Clamp to 0 instead of restoring the if: the
    // pair stays in the bookkeeping (same counts/indices, no downstream shift),
    // only the negative curvature is projected out (exact PSD projection of a
    // rank-1 term). STIFF_GROUND_HESS_LEGACY=1 restores upstream behavior.
    double param = 4.0 * H_b * dist2 + 2.0 * g_b;
    if(param < 0.0 && !g_ground_hess_legacy)
        param = 0.0;
    {
        __GEIGEN__::Matrix3x3d nn = __GEIGEN__::__v_vec_toMat(normal, normal);
        __GEIGEN__::Matrix3x3d Hpg = __GEIGEN__::__S_Mat_multiply(nn, Kappa * param);

        int pidx = atomicAdd(_gpNum, 1);
        //H3x3[pidx]    = Hpg;
        //D1Index[pidx] = gidx;

        write_triplet<3, 3>(triplet_values, row_ids, col_ids, &gidx, Hpg.m, global_offset + idx);
    }
    //_environment_collisionPair[atomicAdd(_gpNum, 1)] = surfVertIds[idx];
}

__global__ void _computeGroundGradient(const double3* vertexes,
                                       const double*  g_offset,
                                       const double3* g_normal,
                                       const uint32_t* _environment_collisionPair,
                                       double3*  gradient,
                                       uint32_t* _gpNum,
                                       double    dHat,
                                       double    Kappa_scalar,
                                       int       number,
                                       const double* kappa_grp = nullptr,
                                       const int*    p2g       = nullptr,
                                       bool          apply_body_kappa = true)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double3 normal = *g_normal;
    int     gidx   = _environment_collisionPair[idx];
    // [multi-env per-group κ] nullptr → scalar (baseline).
    double  Kappa = (kappa_grp && p2g && p2g[gidx] >= 0)
                  ? kappa_grp[p2g[gidx]]
                  : (apply_body_kappa ? (Kappa_scalar * _gd_kappa_scale(gidx)) : Kappa_scalar) /* [-1 guard] */;
    double  dist  = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
    double  dist2 = dist * dist;
    // [d-floor fail-fast] clamp removed; buildCP() throws before d can collapse here.

    double t   = dist2 - dHat;
    double g_b = t * std::log(dist2 / dHat) * -2.0 - (t * t) / dist2;

    //double H_b = (std::log(dist2 / dHat) * -2.0 - t * 4.0 / dist2) + 1.0 / (dist2 * dist2) * (t * t);
    double3 grad = __GEIGEN__::__s_vec_multiply(normal, Kappa * g_b * 2 * dist);

    {
        _gfxAddDirect(gradient, gidx, 0, grad.x);
        _gfxAddDirect(gradient, gidx, 1, grad.y);
        _gfxAddDirect(gradient, gidx, 2, grad.z);
    }
}

__global__ void _computeGroundCloseVal(const double3* vertexes,
                                       const double*  g_offset,
                                       const double3* g_normal,
                                       const uint32_t* _environment_collisionPair,
                                       double    dTol,
                                       uint32_t* _closeConstraintID,
                                       double*   _closeConstraintVal,
                                       uint32_t* _close_gpNum,
                                       int       number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double3 normal = *g_normal;
    int     gidx   = _environment_collisionPair[idx];
    double  dist  = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
    double  dist2 = dist * dist;

    if(dist2 < dTol)
    {
        int tidx                  = atomicAdd(_close_gpNum, 1);
        _closeConstraintID[tidx]  = gidx;
        _closeConstraintVal[tidx] = dist2;
    }
}

// [v0.9.4] End-of-frame contact gap-guard kernels: flag if any active contact
// compressed below gap_thresh2 = (ratio * d_hat)^2, preventing low-Kappa 1/d^2 blowup.
__global__ void _checkGroundGapCrush_k(const double3*  vertexes,
                                       const double*   g_offset,
                                       const double3*  g_normal,
                                       const uint32_t* env_cp,
                                       double          gap_thresh2,
                                       int*            flag,
                                       int             number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number || *flag)
        return;
    double dist = __GEIGEN__::__v_vec_dot(*g_normal, vertexes[env_cp[idx]]) - *g_offset;
    if(dist * dist < gap_thresh2)
        *flag = 1;
}

__global__ void _checkFemContactGapCrush_k(const double3*  vertexes,
                                           const int4*     cp,
                                           int             ncp,
                                           const uint32_t* env_cp,
                                           int             ngp,
                                           const double*   g_offset,
                                           const double3*  g_normal,
                                           int             fem_offset,
                                           double          gap_thresh2,
                                           int*            flag)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(*flag)
        return;
    if(idx < ncp)
    {
        const int4 m = cp[idx];
        int va, vb;
        if(m.x >= 0) { va = m.x; vb = m.z; }
        else { va = -m.x - 1; vb = (m.y >= 0) ? m.y : (-m.y - 1); }
        if(va >= fem_offset || vb >= fem_offset)
        {
            double dis = 1e30;
            if(m.x >= 0)
                _d_EE(vertexes[m.x], vertexes[m.y], vertexes[m.z], (m.w >= 0) ? vertexes[m.w] : vertexes[-m.w - 1], dis);
            else if(m.z < 0)
                _d_PP(vertexes[va], vertexes[vb], dis);
            else if(m.w < 0)
                _d_PE(vertexes[va], vertexes[vb], vertexes[m.z], dis);
            else
                _d_PT(vertexes[va], vertexes[m.y], vertexes[m.z], vertexes[m.w], dis);
            if(dis < gap_thresh2)
                *flag = 1;
        }
    }
    const int g_thread = idx - ncp;
    if(g_thread >= 0 && g_thread < ngp)
    {
        const int gidx = (int)env_cp[g_thread];
        if(gidx >= fem_offset)
        {
            const double dist = __GEIGEN__::__v_vec_dot(*g_normal, vertexes[gidx]) - *g_offset;
            if(dist * dist < gap_thresh2)
                *flag = 1;
        }
    }
}

__global__ void _checkGroundCloseVal(const double3* vertexes,
                                     const double*  g_offset,
                                     const double3* g_normal,
                                     int*           _isChange,
                                     uint32_t*      _closeConstraintID,
                                     double*        _closeConstraintVal,
                                     int            number,
                                     int*           _isChange_grp = nullptr,
                                     const int*     p2g           = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double3 normal = *g_normal;
    int     gidx   = _closeConstraintID[idx];
    double  dist  = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
    double  dist2 = dist * dist;

    if(dist2 < _closeConstraintVal[idx])
    {
        *_isChange = 1;
        if(_isChange_grp && p2g && p2g[gidx] >= 0) _isChange_grp[p2g[gidx]] = 1;  /* [-1 guard] */   // [per-group κ]
    }
}

__global__ void _reduct_MGroundDist(const double3* vertexes,
                                    const double*  g_offset,
                                    const double3* g_normal,
                                    uint32_t*      _environment_collisionPair,
                                    double2*       _queue,
                                    int            number)
{
    int                       idof = blockIdx.x * blockDim.x;
    int                       idx  = threadIdx.x + idof;
    extern __shared__ double2 sdata[];

    double2 temp = make_double2(0.0, 0.0);
    if(idx < number)
    {
        double3 normal = *g_normal;
        int     gidx   = _environment_collisionPair[idx];
        double  dist   = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
        double  tempv  = dist * dist;
        temp = make_double2(1.0 / tempv, tempv);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp.x, i);
        double tempMax = __shfl_down_sync(0xffffffff, temp.y, i);
        temp.x         = std::max(temp.x, tempMin);
        temp.y         = std::max(temp.y, tempMax);
    }
    if(warpTid == 0)
    {
        sdata[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? sdata[warpTid] : make_double2(0.0, 0.0);

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp.x, i);
            double tempMax = __shfl_down_sync(0xffffffff, temp.y, i);
            temp.x         = std::max(temp.x, tempMin);
            temp.y         = std::max(temp.y, tempMax);
        }
    }
    if(threadIdx.x == 0)
    {
        _queue[blockIdx.x] = temp;
    }
}

__global__ void _computeSelfCloseVal(const double3*  vertexes,
                                     const double*   g_offset,
                                     const double3*  g_normal,
                                     const uint32_t* _environment_collisionPair,
                                     double          dTol,
                                     uint32_t*       _closeConstraintID,
                                     double*         _closeConstraintVal,
                                     uint32_t*       _close_gpNum,
                                     int             number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double3 normal = *g_normal;
    int     gidx   = _environment_collisionPair[idx];
    double  dist  = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
    double  dist2 = dist * dist;

    if(dist2 < dTol)
    {
        int tidx                  = atomicAdd(_close_gpNum, 1);
        _closeConstraintID[tidx]  = gidx;
        _closeConstraintVal[tidx] = dist2;
    }
}


__global__ void _checkGroundIntersection(const double3* vertexes,
                                         const double*  g_offset,
                                         const double3* g_normal,
                                         const uint32_t* _environment_collisionPair,
                                         int* _isIntersect,
                                         int  number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    double3 normal = *g_normal;
    int     gidx   = _environment_collisionPair[idx];
    double  dist = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
    //printf("%f  %f\n", *g_offset, dist);
    if(!isfinite(dist) || dist <= 0.0)
        *_isIntersect = -1;
}

__global__ void _markGroundTrialInvalid(const double3* vertexes,
                                        const uint32_t* surface_vertices,
                                        const double* g_offset,
                                        const double3* g_normal,
                                        const int* point_body_id,
                                        const int* ground_skip_body,
                                        int ground_body_count,
                                        const int* point_to_group,
                                        int* env_invalid,
                                        int* status,
                                        int group_count,
                                        int number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number) return;
    int vertex = surface_vertices[idx];
    if(point_body_id && ground_skip_body && ground_body_count > 0)
    {
        int body = point_body_id[vertex];
        if(body >= 0 && body < ground_body_count && ground_skip_body[body]) return;
    }
    double distance = __GEIGEN__::__v_vec_dot(*g_normal, vertexes[vertex]) - *g_offset;
    if(isfinite(distance) && distance > 0.0) return;

    if(point_to_group && env_invalid)
    {
        int group = point_to_group[vertex];
        if(group >= 0 && group < group_count)
        {
            atomicExch(env_invalid + group, 1);
            atomicOr(status, 1);
            return;
        }
        atomicOr(status, 2);
        return;
    }
    atomicOr(status, 1);
}

__global__ void _halveGroundInvalidEnvAlpha(double* env_alpha,
                                            const int* env_invalid,
                                            int group_count)
{
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    if(group >= group_count || env_invalid[group] == 0) return;
    env_alpha[group] *= 0.5;
}

// [multi-env S3] per-env energy accumulation helper. Element's env = group of one
// of its vertices (intra-env after P1). atomicAdd the per-element energy `e` into
// the env bucket. penv==nullptr -> no-op (global-only callers stay byte-identical).
// vid is a GLOBAL vertex id (p2g is the full point_to_group), except the kinetic
// caller passes p2g already offset to the FEM region and vid local.
__device__ inline void _penv_energy_accum(double* penv, const int* p2g, int vid, int ng, double e)
{
    if(!penv || !p2g) return;
    int g = p2g[vid];
    if(g >= 0 && g < ng) atomicAdd(&penv[g], e);
}

__global__ void _getFrictionEnergy_Reduction_3D(double*        squeue,
                                                const double3* vertexes,
                                                const double3* o_vertexes,
                                                const int4*    _collisionPair,
                                                int            cpNum,
                                                double         dt,
                                                const double2* distCoord,
                                                const __GEIGEN__::Matrix3x2d* tanBasis,
                                                const double* lastH,
                                                double        fricDHat,
                                                double        eps,
                                                double* penv = nullptr, const int* p2g = nullptr, int ng = 0,
                                                const double* vert_mu = nullptr, double mu_global = 1.0

)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = cpNum;
    double                   temp = 0.0;
    if(idx < numbers)
    {
        temp = __cal_Friction_energy(
            vertexes, o_vertexes, _collisionPair[idx], dt, distCoord[idx], tanBasis[idx], lastH[idx], fricDHat, eps,
            g_fric_anchor_d ? g_fric_anchor_d[idx] : make_double3(0., 0., 0.));
    // [per-body friction] the host combine multiplies the GLOBAL mu into this
    // sum (fric = frictionRate * slot); scale each pair's term by mu_pair/mu
    // here so the product lands on mu_pair exactly — zero changes to the four
    // combine paths, and the per-env slots below get the same scaling.
        if(vert_mu)
            temp = (mu_global > 0.0) ? temp * _pair_mu(_collisionPair[idx], vert_mu, mu_global) / mu_global : 0.0;  // [liquid] 0/0 guard

        int v0 = _collisionPair[idx].x;
        if(v0 < 0) v0 = -v0 - 1;
        _penv_energy_accum(penv, p2g, v0, ng, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}

__global__ void _getFrictionEnergy_gd_Reduction_3D(double*        squeue,
                                                   const double3* vertexes,
                                                   const double3* o_vertexes,
                                                   const double3* _normal,
                                                   const uint32_t* _collisionPair_gd,
                                                   int           gpNum,
                                                   double        dt,
                                                   const double* lastH,
                                                   double        eps,
                                                   double* penv = nullptr, const int* p2g = nullptr, int ng = 0,
                                                   const double* vert_mu_gd = nullptr, double mu_global = 1.0

)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = gpNum;
    double                   temp = 0.0;
    if(idx < numbers)
    {
        temp = __cal_Friction_gd_energy(
            vertexes, o_vertexes, _normal, _collisionPair_gd[idx], dt, lastH[idx], eps,
            g_fric_anchor_gd_d ? g_fric_anchor_gd_d[idx] : make_double3(0., 0., 0.));
    // [per-body friction] see _getFrictionEnergy_Reduction_3D: host combine
    // multiplies the GLOBAL gd mu; scale per-vertex here so the product is exact.
        if(vert_mu_gd)  // [liquid] guard: a zero global rate with per-vertex mu gave 0/0 = NaN
            temp = (mu_global > 0.0) ? temp * vert_mu_gd[_collisionPair_gd[idx]] / mu_global : 0.0;

        _penv_energy_accum(penv, p2g, _collisionPair_gd[idx], ng, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}

__global__ void _computeGroundEnergy_Reduction(double*        squeue,
                                               const double3* vertexes,
                                               const double*  g_offset,
                                               const double3* g_normal,
                                               const uint32_t* _environment_collisionPair,
                                               double dHat,
                                               double Kappa,
                                               int    number,
                                               double* penv = nullptr, const int* p2g = nullptr, int ng = 0)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    double temp = 0.0;
    if(idx < number)
    {
        double3 normal = *g_normal;
        int     gidx   = _environment_collisionPair[idx];
        double  dist   = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - *g_offset;
        double  dist2  = dist * dist;
        // [d-floor fail-fast] clamp removed; buildCP() throws before d can collapse here.
        temp = -(dist2 - dHat) * (dist2 - dHat) * log(dist2 / dHat) * _gd_kappa_scale(gidx);
        _penv_energy_accum(penv, p2g, gidx, ng, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}

__global__ void _reduct_min_groundAlpha_to_double(const double3* vertexes,
                                                  const uint32_t* surfVertIds,
                                                  const double*  g_offset,
                                                  const double3* g_normal,
                                                  const double3* moveDir,
                                                  double* minStepSizes,
                                                  double  slackness,
                                                  int     number,
                                                  const int* _point_body_id,
                                                  const int* _ground_skip_body,
                                                  int        _ground_body_count,
                                                  int*       ccd_alpha_invalid)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    // Direct-alpha semantics: 1 is the neutral candidate and every reduction
    // below is MIN. Inactive lanes stay at 1 and still reach __syncthreads().
    double temp = 1.0;
    if(idx < number)
    {
        int  svI  = surfVertIds[idx];
        bool skip = false;
        if(_point_body_id && _ground_skip_body && _ground_body_count > 0)
        {
            int bid = _point_body_id[svI];
            if(bid >= 0 && bid < _ground_body_count && _ground_skip_body[bid])
                skip = true;
        }
        if(!skip)
        {
            double3 normal = *g_normal;
            double  coef   = __GEIGEN__::__v_vec_dot(normal, moveDir[svI]);
            if(!isfinite(coef))
            {
                if(ccd_alpha_invalid)
                    atomicOr(ccd_alpha_invalid, kCcdInvalidGlobalGround);
                temp = 0.0;
            }
            else if(coef > 0.0)
            {
                double dist = __GEIGEN__::__v_vec_dot(normal, vertexes[svI]) - *g_offset;
                if(!isfinite(dist) || dist <= 0.0)
                {
                    if(ccd_alpha_invalid)
                        atomicOr(ccd_alpha_invalid, kCcdInvalidGlobalGround);
                    temp = 0.0;
                }
                else
                {
                    const double candidate = slackness * (dist / coef);
                    if(candidate > 0.0)
                        temp = fmin(1.0, candidate);
                    else
                    {
                        if(ccd_alpha_invalid)
                            atomicOr(ccd_alpha_invalid, kCcdInvalidGlobalGround);
                        temp = 0.0;
                    }
                }
            }
        }
    }
    /*if (blockIdx.x == 4) {
        printf("%f\n", temp);
    }
    __syncthreads();*/
    //printf("%f\n", temp);
    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
        //printf("warpNum %d\n", warpNum);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp, i);
        temp           = std::min(temp, tempMin);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId == 0)
    {
        temp = (warpTid < warpNum) ? tep[warpTid] : 1.0;
        for(int i = 1; i < 32; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp, i);
            temp           = std::min(temp, tempMin);
        }
        if(warpTid == 0)
            minStepSizes[blockIdx.x] = temp;
    }
}

__global__ void _reduct_min_InjectiveTimeStep_to_double(const double3* vertexes,
                                                        const uint4* tetrahedra,
                                                        const double3* moveDir,
                                                        double* minStepSizes,
                                                        double  slackness,
                                                        double  errorRate,
                                                        int     number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double ratio = 1 - slackness;

    double temp = 0.0;
    if(idx < number)
        temp = 1.0
               / _computeInjectiveStepSize_3d(vertexes,
                                              moveDir,
                                              tetrahedra[idx].x,
                                              tetrahedra[idx].y,
                                              tetrahedra[idx].z,
                                              tetrahedra[idx].w,
                                              ratio,
                                              errorRate);

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
        //printf("warpNum %d\n", warpNum);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp, i);
        temp           = std::max(temp, tempMin);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp, i);
            temp           = std::max(temp, tempMin);
        }
    }
    if(threadIdx.x == 0)
    {
        minStepSizes[blockIdx.x] = temp;
        //printf("%f   %d\n", temp, blockIdx.x);
    }
}

__global__ void _reduct_min_selfAlpha_to_double(const double3* vertexes,
                                                const int4* _ccd_collitionPairs,
                                                const double3* moveDir,
                                                double*        minStepSizes,
                                                double         slackness,
                                                int            number,
                                                int*           ccd_alpha_invalid,
                                                int            invalid_bit)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp         = 1.0;
    double CCDDistRatio = 1.0 - slackness;

    if(idx < number)
    {
        int4 MMCVIDI = _ccd_collitionPairs[idx];
        if(MMCVIDI.x < 0)
        {
            MMCVIDI.x = -MMCVIDI.x - 1;
            temp = point_triangle_ccd(vertexes[MMCVIDI.x],
                                      vertexes[MMCVIDI.y],
                                      vertexes[MMCVIDI.z],
                                      vertexes[MMCVIDI.w],
                                      __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.x], -1),
                                      __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.y], -1),
                                      __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.z], -1),
                                      __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.w], -1),
                                      CCDDistRatio,
                                      0);
        }
        else
        {
            temp = edge_edge_ccd(vertexes[MMCVIDI.x],
                                 vertexes[MMCVIDI.y],
                                 vertexes[MMCVIDI.z],
                                 vertexes[MMCVIDI.w],
                                 __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.x], -1),
                                 __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.y], -1),
                                 __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.z], -1),
                                 __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.w], -1),
                                 CCDDistRatio,
                                 0);
        }
        if(!isfinite(temp) || temp <= 0.0)
        {
            if(ccd_alpha_invalid) atomicOr(ccd_alpha_invalid, invalid_bit);
            temp = 0.0;
        }
        else
            temp = fmin(1.0, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMin = __shfl_down_sync(0xffffffff, temp, i);
        temp           = std::min(temp, tempMin);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId == 0)
    {
        temp = (warpTid < warpNum) ? tep[warpTid] : 1.0;
        for(int i = 1; i < 32; i = (i << 1))
        {
            double tempMin = __shfl_down_sync(0xffffffff, temp, i);
            temp           = std::min(temp, tempMin);
        }
        if(warpTid == 0)
            minStepSizes[blockIdx.x] = temp;
    }
}

__global__ void _set_double_scalar_k(double* dst, double val)
{
    if(threadIdx.x == 0 && blockIdx.x == 0)
        *dst = val;
}

// [v0.9.5 Step 3] Fast single-pass ACCD TOI reduction with:
//   (1) Device-side gate check matching _ccd_final_alpha_combine (ta > 2*alpha_CFL) so
//       unused refined passes exit in ~1 us with zero extra D2H sync (0-ULP identical);
//   (2) Exact FP64 swept-AABB axis-separation early-out over [0, alpha_lim] before
//       entering the heavy 64-bit ACCD loop (Lean 4: swept_aabb_sep_implies_no_collision);
//   (3) Single-pass in-kernel unsigned-ll atomicMin on non-negative IEEE-754 doubles
//       directly into out_slot (eliminating second reduction pass + D2D memcpy).
__global__ void
_reduct_min_selfAlpha_fast_k(const double3* __restrict__ vertexes,
                             const int4* __restrict__    pairs,
                             const double3* __restrict__ moveDir,
                             double*                     out_slot,
                             double                      slackness,
                             int                         number,
                             int*                        ccd_alpha_invalid,
                             int                         invalid_bit,
                             const double* __restrict__  ccd_slots,
                             double                      d_hat,
                             double                      early_sep_thresh)
{
    double alpha_lim = 1.0;
    if(ccd_slots)
    {
        const double ta  = ccd_slots[2];
        const double ms  = ccd_slots[3];
        const double cfl = __dmul_rn(__ddiv_rn(__dsqrt_rn(d_hat), ms), 0.5);
        if(!(ta > __dmul_rn(2.0, cfl)))
            return;
        if(isfinite(ta) && ta > 0.0 && ta < 1.0)
            alpha_lim = ta;
    }

    const int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    double    temp = 1.0;

    if(idx < number)
    {
        int4         M            = pairs[idx];
        const double CCDDistRatio = 1.0 - slackness;
        if(M.x < 0)
        {
            const int     ip  = -M.x - 1;
            const double3 vp  = vertexes[ip];
            const double3 vt0 = vertexes[M.y];
            const double3 vt1 = vertexes[M.z];
            const double3 vt2 = vertexes[M.w];
            const double3 dp  = moveDir[ip];
            const double3 dt0 = moveDir[M.y];
            const double3 dt1 = moveDir[M.z];
            const double3 dt2 = moveDir[M.w];

            const double px1 = vp.x - alpha_lim * dp.x;
            const double py1 = vp.y - alpha_lim * dp.y;
            const double pz1 = vp.z - alpha_lim * dp.z;
            const double p_lox = fmin(vp.x, px1), p_hix = fmax(vp.x, px1);
            const double p_loy = fmin(vp.y, py1), p_hiy = fmax(vp.y, py1);
            const double p_loz = fmin(vp.z, pz1), p_hiz = fmax(vp.z, pz1);

            const double t0x1 = vt0.x - alpha_lim * dt0.x, t0y1 = vt0.y - alpha_lim * dt0.y, t0z1 = vt0.z - alpha_lim * dt0.z;
            const double t1x1 = vt1.x - alpha_lim * dt1.x, t1y1 = vt1.y - alpha_lim * dt1.y, t1z1 = vt1.z - alpha_lim * dt1.z;
            const double t2x1 = vt2.x - alpha_lim * dt2.x, t2y1 = vt2.y - alpha_lim * dt2.y, t2z1 = vt2.z - alpha_lim * dt2.z;

            const double t_lox = fmin(fmin(fmin(vt0.x, t0x1), fmin(vt1.x, t1x1)), fmin(vt2.x, t2x1));
            const double t_hix = fmax(fmax(fmax(vt0.x, t0x1), fmax(vt1.x, t1x1)), fmax(vt2.x, t2x1));
            const double t_loy = fmin(fmin(fmin(vt0.y, t0y1), fmin(vt1.y, t1y1)), fmin(vt2.y, t2y1));
            const double t_hiy = fmax(fmax(fmax(vt0.y, t0y1), fmax(vt1.y, t1y1)), fmax(vt2.y, t2y1));
            const double t_loz = fmin(fmin(fmin(vt0.z, t0z1), fmin(vt1.z, t1z1)), fmin(vt2.z, t2z1));
            const double t_hiz = fmax(fmax(fmax(vt0.z, t0z1), fmax(vt1.z, t1z1)), fmax(vt2.z, t2z1));

            const double sep_x = fmax(p_lox - t_hix, t_lox - p_hix);
            const double sep_y = fmax(p_loy - t_hiy, t_loy - p_hiy);
            const double sep_z = fmax(p_loz - t_hiz, t_loz - p_hiz);
            const double sep   = fmax(sep_x, fmax(sep_y, sep_z));
            const bool   fin   = isfinite(p_lox) && isfinite(p_hix) && isfinite(p_loy) && isfinite(p_hiy)
                              && isfinite(p_loz) && isfinite(p_hiz) && isfinite(t_lox) && isfinite(t_hix)
                              && isfinite(t_loy) && isfinite(t_hiy) && isfinite(t_loz) && isfinite(t_hiz)
                              && isfinite(dp.x) && isfinite(dp.y) && isfinite(dp.z)
                              && isfinite(dt0.x) && isfinite(dt0.y) && isfinite(dt0.z)
                              && isfinite(dt1.x) && isfinite(dt1.y) && isfinite(dt1.z)
                              && isfinite(dt2.x) && isfinite(dt2.y) && isfinite(dt2.z);
            if(!(fin && sep > early_sep_thresh))
            {
                temp = point_triangle_ccd(vp, vt0, vt1, vt2,
                                          make_double3(-dp.x, -dp.y, -dp.z),
                                          make_double3(-dt0.x, -dt0.y, -dt0.z),
                                          make_double3(-dt1.x, -dt1.y, -dt1.z),
                                          make_double3(-dt2.x, -dt2.y, -dt2.z),
                                          CCDDistRatio, 0);
            }
        }
        else
        {
            const double3 va0 = vertexes[M.x];
            const double3 va1 = vertexes[M.y];
            const double3 vb0 = vertexes[M.z];
            const double3 vb1 = vertexes[M.w];
            const double3 da0 = moveDir[M.x];
            const double3 da1 = moveDir[M.y];
            const double3 db0 = moveDir[M.z];
            const double3 db1 = moveDir[M.w];

            const double a0x1 = va0.x - alpha_lim * da0.x, a0y1 = va0.y - alpha_lim * da0.y, a0z1 = va0.z - alpha_lim * da0.z;
            const double a1x1 = va1.x - alpha_lim * da1.x, a1y1 = va1.y - alpha_lim * da1.y, a1z1 = va1.z - alpha_lim * da1.z;
            const double b0x1 = vb0.x - alpha_lim * db0.x, b0y1 = vb0.y - alpha_lim * db0.y, b0z1 = vb0.z - alpha_lim * db0.z;
            const double b1x1 = vb1.x - alpha_lim * db1.x, b1y1 = vb1.y - alpha_lim * db1.y, b1z1 = vb1.z - alpha_lim * db1.z;

            const double a_lox = fmin(fmin(va0.x, a0x1), fmin(va1.x, a1x1));
            const double a_hix = fmax(fmax(va0.x, a0x1), fmax(va1.x, a1x1));
            const double a_loy = fmin(fmin(va0.y, a0y1), fmin(va1.y, a1y1));
            const double a_hiy = fmax(fmax(va0.y, a0y1), fmax(va1.y, a1y1));
            const double a_loz = fmin(fmin(va0.z, a0z1), fmin(va1.z, a1z1));
            const double a_hiz = fmax(fmax(va0.z, a0z1), fmax(va1.z, a1z1));

            const double b_lox = fmin(fmin(vb0.x, b0x1), fmin(vb1.x, b1x1));
            const double b_hix = fmax(fmax(vb0.x, b0x1), fmax(vb1.x, b1x1));
            const double b_loy = fmin(fmin(vb0.y, b0y1), fmin(vb1.y, b1y1));
            const double b_hiy = fmax(fmax(vb0.y, b0y1), fmax(vb1.y, b1y1));
            const double b_loz = fmin(fmin(vb0.z, b0z1), fmin(vb1.z, b1z1));
            const double b_hiz = fmax(fmax(vb0.z, b0z1), fmax(vb1.z, b1z1));

            const double sep_x = fmax(a_lox - b_hix, b_lox - a_hix);
            const double sep_y = fmax(a_loy - b_hiy, b_loy - a_hiy);
            const double sep_z = fmax(a_loz - b_hiz, b_loz - a_hiz);
            const double sep   = fmax(sep_x, fmax(sep_y, sep_z));
            const bool   fin   = isfinite(a_lox) && isfinite(a_hix) && isfinite(a_loy) && isfinite(a_hiy)
                              && isfinite(a_loz) && isfinite(a_hiz) && isfinite(b_lox) && isfinite(b_hix)
                              && isfinite(b_loy) && isfinite(b_hiy) && isfinite(b_loz) && isfinite(b_hiz)
                              && isfinite(da0.x) && isfinite(da0.y) && isfinite(da0.z)
                              && isfinite(da1.x) && isfinite(da1.y) && isfinite(da1.z)
                              && isfinite(db0.x) && isfinite(db0.y) && isfinite(db0.z)
                              && isfinite(db1.x) && isfinite(db1.y) && isfinite(db1.z);
            if(!(fin && sep > early_sep_thresh))
            {
                temp = edge_edge_ccd(va0, va1, vb0, vb1,
                                     make_double3(-da0.x, -da0.y, -da0.z),
                                     make_double3(-da1.x, -da1.y, -da1.z),
                                     make_double3(-db0.x, -db0.y, -db0.z),
                                     make_double3(-db1.x, -db1.y, -db1.z),
                                     CCDDistRatio, 0);
            }
        }
        if(!isfinite(temp) || temp <= 0.0)
        {
            if(ccd_alpha_invalid) atomicOr(ccd_alpha_invalid, invalid_bit);
            temp = 0.0;
        }
        else if(temp > 1.0)
        {
            temp = 1.0;
        }
    }

    __shared__ double smin[4];
#pragma unroll
    for(int off = 16; off > 0; off >>= 1)
    {
        const double nb = __shfl_down_sync(0xffffffffu, temp, off);
        temp            = fmin(temp, nb);
    }
    if(lane == 0)
        smin[wid] = temp;
    __syncthreads();
    if(wid == 0)
    {
        double bmin = (lane < 4) ? smin[lane] : 1.0;
        bmin        = fmin(bmin, __shfl_down_sync(0xffffffffu, bmin, 2));
        bmin        = fmin(bmin, __shfl_down_sync(0xffffffffu, bmin, 1));
        if(lane == 0 && bmin < 1.0)
        {
            const double clamped = (bmin <= 0.0) ? 0.0 : bmin;
            atomicMin(reinterpret_cast<unsigned long long*>(out_slot),
                      static_cast<unsigned long long>(__double_as_longlong(clamped)));
        }
    }
}

__global__ void _reduct_max_cfl_to_double(const double3* moveDir,
                                          double*        max_double_val,
                                          uint32_t*      mSVI,
                                          int            number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp = idx < number ? __GEIGEN__::__norm(moveDir[mSVI[idx]]) : 0.0;


    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        double tempMax = __shfl_down_sync(0xffffffff, temp, i);
        temp           = std::max(temp, tempMax);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            double tempMax = __shfl_down_sync(0xffffffff, temp, i);
            temp           = std::max(temp, tempMax);
        }
    }
    if(threadIdx.x == 0)
    {
        max_double_val[blockIdx.x] = temp;
    }
}

__global__ void _reduct_double3Sqn_to_double(const double3* A, double* D, int number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp = idx < number ? __GEIGEN__::__squaredNorm(A[idx]) : 0.0;


    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        //double tempMax = __shfl_down_sync(0xffffffff, temp, i);
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        D[blockIdx.x] = temp;
    }
}

__global__ void _reduct_double3Dot_to_double(const double3* A, const double3* B, double* D, int number)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp = idx < number ? __GEIGEN__::__v_vec_dot(A[idx], B[idx]) : 0.0;


    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        //double tempMax = __shfl_down_sync(0xffffffff, temp, i);
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        D[blockIdx.x] = temp;
    }
}


__global__ void _getKineticEnergy_Reduction_3D(
    double3* _vertexes, double3* _xTilta, double* _energy, double* _masses, int number,
    double* penv = nullptr, const int* p2g = nullptr, int ng = 0)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp = 0.0;
    if(idx < number)
    {
        temp = __GEIGEN__::__squaredNorm(__GEIGEN__::__minus(_vertexes[idx], _xTilta[idx]))
               * _masses[idx] * 0.5;
        _penv_energy_accum(penv, p2g, idx, ng, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        _energy[blockIdx.x] = temp;
    }
}

#ifdef USE_QUADRATIC_BENDING
__global__ void _getQuadBendingEnergy_Reduction(double*        squeue,
                                                const double3* vertexes,
                                                const double3* rest_vertexex,
                                                const uint2*   edges,
                                                const uint2*   edge_adj_vertex,
                                                const Eigen::Matrix4d* quad_bending_Q,
                                                int    edgesNum,
                                                double bendStiff,
                                                double* penv = nullptr, const int* p2g = nullptr, int ng = 0)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = edgesNum;
    double                   temp = 0.0;
    if(idx < numbers)
    {
        uint2 adj = edge_adj_vertex[idx];
        temp = __cal_quad_bending_energy(
            vertexes, rest_vertexex, edges[idx], adj, quad_bending_Q[idx], bendStiff);
        _penv_energy_accum(penv, p2g, edges[idx].x, ng, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    if(blockIdx.x == gridDim.x - 1)
    {
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}
#endif

__global__ void _getBendingEnergy_Reduction(double*        squeue,
                                            const double3* vertexes,
                                            const double3* rest_vertexex,
                                            const uint2*   edges,
                                            const uint2*   edge_adj_vertex,
                                            int            edgesNum,
                                            double         bendStiff,
                                            const double*  theta_p,
                                            double* penv = nullptr, const int* p2g = nullptr, int ng = 0,
                                            const double3* hinge_rest_info = nullptr)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = edgesNum;
    double                   temp = 0.0;
    if(idx < numbers)
    {
        uint2  adj    = edge_adj_vertex[idx];
        double length = 0.0;
        if(!hinge_rest_info)
        {
            double3 rest_x0 = rest_vertexex[edges[idx].x];
            double3 rest_x1 = rest_vertexex[edges[idx].y];
            length          = __GEIGEN__::__norm(__GEIGEN__::__minus(rest_x0, rest_x1));
        }
        temp = __cal_bending_energy(
            vertexes, rest_vertexex, edges[idx], adj, length, bendStiff,
            theta_p ? theta_p[idx] : 0.0, hinge_rest_info, idx);
        _penv_energy_accum(penv, p2g, edges[idx].x, ng, temp);
    }
    //double temp = 0;
    //printf("%f    %f\n\n\n", lenRate, volRate);
    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}


__global__ void _getFEMEnergy_Reduction_3D(double*        squeue,
                                           const double3* vertexes,
                                           const uint4*   tetrahedras,
                                           const __GEIGEN__::Matrix3x3d* DmInverses,
                                           const double* volume,
                                           int           tetrahedraNum,
                                           double*       lenRate,
                                           double*       volRate,
                                           double* penv = nullptr, const int* p2g = nullptr, int ng = 0)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = tetrahedraNum;
    double                   temp = 0.0;
    if(idx < numbers)
    {
#ifdef USE_SNK1
        temp = __cal_StabbleNHK_energy1_3D(
            vertexes, tetrahedras[idx], DmInverses[idx], volume[idx], lenRate[idx], volRate[idx]);
#elif USE_SNK2
        temp = __cal_StabbleNHK_energy2_3D(
            vertexes, tetrahedras[idx], DmInverses[idx], volume[idx], lenRate[idx], volRate[idx]);
#else
        temp = __cal_ARAP_energy_3D(
            vertexes, tetrahedras[idx], DmInverses[idx], volume[idx], lenRate[idx]);
#endif
        _penv_energy_accum(penv, p2g, tetrahedras[idx].x, ng, temp);
    }

    //printf("%f    %f\n\n\n", lenRate, volRate);
    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}
__global__ void _computeSoftConstraintEnergy_Reduction(double*        squeue,
                                                       const double3* vertexes,
                                                       const double3* targetVert,
                                                       const uint32_t* targetInd,
                                                       double motionRate,
                                                       double rate,
                                                       const int*     stitch_paired_vertex,
                                                       const double3* stitch_rest_offset,
                                                       int    number,
                                                       double* penv = nullptr, const int* p2g = nullptr, int ng = 0)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    double temp = 0.0;
    if(idx < number)
    {
        uint32_t vInd = targetInd[idx];
        double3 target;
        if(stitch_paired_vertex && stitch_paired_vertex[idx] >= 0)
        {
            int abd_idx = stitch_paired_vertex[idx];
            target = make_double3(
                vertexes[abd_idx].x + stitch_rest_offset[idx].x,
                vertexes[abd_idx].y + stitch_rest_offset[idx].y,
                vertexes[abd_idx].z + stitch_rest_offset[idx].z);
        }
        else
        {
            target = targetVert[idx];
        }
        double dis = __GEIGEN__::__squaredNorm(__GEIGEN__::__s_vec_multiply(
            __GEIGEN__::__minus(vertexes[vInd], target), rate));
        temp = motionRate * dis * 0.5;
        _penv_energy_accum(penv, p2g, vInd, ng, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((number - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;

        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}
__global__ void _get_triangleFEMEnergy_Reduction_3D(double*        squeue,
                                                    const double3* vertexes,
                                                    const uint3*   triangles,
                                                    const __GEIGEN__::Matrix2x2d* triDmInverses,
                                                    const double* area,
                                                    int           trianglesNum,
                                                    double        stretchStiff,
                                                    double        shearStiff,
                                                    double        strainRate,
                                                    double* penv = nullptr, const int* p2g = nullptr, int ng = 0,
                                                    bool   use_neohookean_shell = false,
                                                    double clothMu              = 0.0,
                                                    double clothLambda          = 0.0)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = trianglesNum;
    double                   temp = 0.0;
    if(idx < numbers)
    {
        if(use_neohookean_shell)
        {
            temp = __cal_NeoHookeanShell2D_energy(
                vertexes, triangles[idx], triDmInverses[idx], area[idx], clothMu, clothLambda);
        }
        else
        {
            temp = __cal_BaraffWitkinStretch_energy(
                vertexes, triangles[idx], triDmInverses[idx], area[idx], stretchStiff, shearStiff, strainRate);
        }
        _penv_energy_accum(penv, p2g, triangles[idx].x, ng, temp);
    }

    //printf("%f    %f\n\n\n", lenRate, volRate);
    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}
__global__ void _getRestStableNHKEnergy_Reduction_3D(double*       squeue,
                                                     const double* volume,
                                                     int    tetrahedraNum,
                                                     double lenRate,
                                                     double volRate)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = tetrahedraNum;
    double                   temp = 0.0;
    if(idx < numbers)
        temp = ((0.5 * volRate * (3 * lenRate / 4 / volRate) * (3 * lenRate / 4 / volRate)
                 - 0.5 * lenRate * log(4.0)))
                * volume[idx];

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}

__global__ void _getBarrierEnergy_Reduction_3D(double*        squeue,
                                               const double3* vertexes,
                                               const double3* rest_vertexes,
                                               int4*          _collisionPair,
                                               double         _Kappa,
                                               double         _dHat,
                                               int            cpNum,
                                               double* penv = nullptr, const int* p2g = nullptr, int ng = 0)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = cpNum;
    double                   temp = 0.0;
    if(idx < numbers)
    {
        temp = __cal_Barrier_energy(
            vertexes, rest_vertexes, _collisionPair[idx], _Kappa * _pair_kappa_scale(_collisionPair[idx]), _dHat);
        int v0 = _collisionPair[idx].x;
        if(v0 < 0) v0 = -v0 - 1;
        _penv_energy_accum(penv, p2g, v0, ng, temp);
    }

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}

__global__ void _getDeltaEnergy_Reduction(double* squeue, const double3* b, const double3* dx, int vertexNum)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];
    int                      numbers = vertexNum;
    double                   temp = idx < numbers ? __GEIGEN__::__v_vec_dot(b[idx], dx[idx]) : 0.0;

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}

__global__ void __add_reduction(double* mem, int numbers)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp = idx < numbers ? mem[idx] : 0.0;

    __threadfence();

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    double nextTp;
    int    warpNum;
    //int tidNum = 32;
    if(blockIdx.x == gridDim.x - 1)
    {
        //tidNum = numbers - idof;
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        //	tidNum = warpNum;
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        //	warpNum = ((tidNum + 31) >> 5);
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        mem[blockIdx.x] = temp;
    }
}

// [v0.9.5 PR6] Identical warp/block reduction writing directly to `out[blockIdx.x]`
// (eliminates trailing 8-byte D2D cudaMemcpyAsync on every energy term).
__global__ void __add_reduction_to_out(const double* mem, double* out, int numbers)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    double temp = idx < numbers ? mem[idx] : 0.0;

    __threadfence();

    int warpTid = threadIdx.x % 32;
    int warpId  = (threadIdx.x >> 5);
    int warpNum;
    if(blockIdx.x == gridDim.x - 1)
        warpNum = ((numbers - idof + 31) >> 5);
    else
        warpNum = ((blockDim.x) >> 5);
    for(int i = 1; i < 32; i = (i << 1))
        temp += __shfl_down_sync(0xffffffff, temp, i);
    if(warpTid == 0)
        tep[warpId] = temp;
    __syncthreads();
    if(warpId != 0)
        return;
    if(warpNum > 1)
    {
        temp = (warpTid < warpNum) ? tep[warpTid] : 0.0;
        for(int i = 1; i < warpNum; i = (i << 1))
            temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(threadIdx.x == 0)
        out[blockIdx.x] = temp;
}

__global__ void _stepForward(double3* _vertexes,
                             double3* _vertexesTemp,
                             double3* _moveDir,
                             int*     bType,
                             double   alpha,
                             bool     moveBoundary,
                             int      numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    if(abs(bType[idx]) == 0 || moveBoundary)
    {
        // [audit lens-D fix] alpha==0 must mean "do not move" LITERALLY: with a
        // NaN/Inf moveDir (diverged env), temp - dir*0 = NaN — the freeze
        // decision failed to stop the very write it was made for. Keep the
        // last-accepted position instead. Bit-neutral for alpha != 0.
        if(alpha == 0.0)
            _vertexes[idx] = _vertexesTemp[idx];
        else
            _vertexes[idx] =
                __GEIGEN__::__minus(_vertexesTemp[idx],
                                    __GEIGEN__::__s_vec_multiply(_moveDir[idx], alpha));
    }
}

// [multi-env S2] per-env FEM step: vertex idx moves by env_alpha[p2g[idx]] instead
// of a global scalar (env g's verts step uniformly with env g's ABD bodies).
// p2g and env_alpha are indexed in the SAME local frame as _vertexes here (caller
// passes p2g already offset to the FEM region). Falls back to `alpha` if group<0.
__global__ void _stepForward_perenv(double3*       _vertexes,
                                    const double3* _vertexesTemp,
                                    const double3* _moveDir,
                                    const int*     bType,
                                    const int*     p2g,
                                    const double*  env_alpha,
                                    double         alpha,
                                    bool           moveBoundary,
                                    int            numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers) return;
    if(abs(bType[idx]) == 0 || moveBoundary)
    {
        int    g = p2g[idx];
        double a = (g >= 0 && env_alpha[g] >= 0.0) ? env_alpha[g] : alpha;
        // [audit lens-D fix] a frozen env (a==0) must KEEP its last-accepted
        // position: with a NaN/Inf moveDir, temp - dir*0 = NaN — the freeze
        // failed exactly when it mattered. Bit-neutral for a != 0.
        if(a == 0.0)
            _vertexes[idx] = _vertexesTemp[idx];
        else
            _vertexes[idx] =
                __GEIGEN__::__minus(_vertexesTemp[idx],
                                    __GEIGEN__::__s_vec_multiply(_moveDir[idx], a));
    }
}

// [multi-env S2] gather per-ABD-body alpha: body b (0..abd_body_num) belongs to
// collision body b -> group body_to_group[b] -> env_alpha[group]. -1 if ungrouped.
__global__ void _gather_abd_body_alpha(const int* body_to_group, const double* env_alpha,
                                       double* abd_body_alpha, int abd_body_num, int ng)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if(b >= abd_body_num) return;
    int g = body_to_group[b];
    abd_body_alpha[b] = (g >= 0 && g < ng) ? env_alpha[g] : -1.0;
}

__global__ void _updateVelocities(double3* _vertexes,
                                  double3* _o_vertexes,
                                  double3* _velocities,
                                  int*     btype,
                                  double   ipc_dt,
                                  int      numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    if(btype[idx] == 0)
    {
        _velocities[idx] = __GEIGEN__::__s_vec_multiply(
            __GEIGEN__::__minus(_vertexes[idx], _o_vertexes[idx]), 1 / ipc_dt);
        //_velocities[idx] = make_double3(0, 0, 0);
        _o_vertexes[idx] = _vertexes[idx];
    }
    else
    {
        _velocities[idx] = make_double3(0, 0, 0);
        _o_vertexes[idx] = _vertexes[idx];
    }
}

__global__ void _updateBoundary(double3* _vertexes, int* _btype, double3* _moveDir, double ipc_dt, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;

    if((_btype[idx]) == -1 || (_btype[idx]) == 1)
    {
        _vertexes[idx] = __GEIGEN__::__add(_vertexes[idx], _moveDir[idx]);
    }
}

__global__ void _updateBoundary2(int* _btype, __GEIGEN__::Matrix3x3d* _constraints, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;

    if((_btype[idx]) == 1)
    {
        _btype[idx] = 0;
        __GEIGEN__::__set_Mat_val(_constraints[idx], 1, 0, 0, 0, 1, 0, 0, 0, 1);
    }
}


__global__ void _updateBoundaryMoveDir(double3* _vertexes,
                                       int*     _btype,
                                       double3* _moveDir,
                                       double   ipc_dt,
                                       double   PI,
                                       double   alpha,
                                       int      numbers,
                                       int      frameid)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;

    double                 massSum = 0;
    double                 angleX  = PI / 2.5 * ipc_dt * alpha;
    __GEIGEN__::Matrix3x3d rotationL, rotationR;
    __GEIGEN__::__set_Mat_val(
        rotationL, 1, 0, 0, 0, cos(angleX), sin(angleX), 0, -sin(angleX), cos(angleX));
    __GEIGEN__::__set_Mat_val(
        rotationR, 1, 0, 0, 0, cos(angleX), -sin(angleX), 0, sin(angleX), cos(angleX));

    //_moveDir[idx] = make_double3(0, 0, 0);
    double mvl = -0.3 * ipc_dt * alpha;
    //if((_btype[idx]) == 1)
    //{
    //    _moveDir[idx] = make_double3(mvl, 0, 0);  //__GEIGEN__::__minus(__GEIGEN__::__M_v_multiply(rotationL, _vertexes[idx]), _vertexes[idx]);
    //}
    if((_btype[idx]) > 0)
    {
        if(frameid < 32)
        {
            if(_vertexes[idx].y > 0.01)
            {
                _moveDir[idx] = make_double3(0, -mvl, 0);
            }
            else if(_vertexes[idx].y < -0.01)
            {
                _moveDir[idx] = make_double3(0, mvl, 0);
            }
        }
        else
        {
            _moveDir[idx] = __GEIGEN__::__minus(
                __GEIGEN__::__M_v_multiply(rotationL, _vertexes[idx]), _vertexes[idx]);
        }
    }
    if((_btype[idx]) < 0)
    {
        if(frameid < 32)
        {
            if(_vertexes[idx].y > 0.01)
            {
                _moveDir[idx] = make_double3(0, -mvl, 0);
            }
            else if(_vertexes[idx].y < -0.01)
            {
                _moveDir[idx] = make_double3(0, mvl, 0);
            }
        }
        else
        {
            _moveDir[idx] = __GEIGEN__::__minus(
                __GEIGEN__::__M_v_multiply(rotationR, _vertexes[idx]), _vertexes[idx]);
        }
    }
}

__global__ void _computeXTilta(int*     _btype,
                               double3* _velocities,
                               double3* _o_vertexes,
                               double3* _xTilta,
                               int*     _apply_gravity,
                               double   ipc_dt,
                               double   rate,
                               double3  gravity_vec,
                               int      numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;

    double3 gravityDtSq = make_double3(0, 0, 0);
    if(_btype[idx] == 0 && _apply_gravity[idx])
    {
        gravityDtSq = __GEIGEN__::__s_vec_multiply(gravity_vec, ipc_dt * ipc_dt);
    }
    _xTilta[idx] = __GEIGEN__::__add(
        _o_vertexes[idx],
        __GEIGEN__::__add(__GEIGEN__::__s_vec_multiply(_velocities[idx], ipc_dt),
                          gravityDtSq));
}

__global__ void _updateSurfaces(uint32_t* sortIndex, uint3* _faces, int _offset_num, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    if(_faces[idx].x < _offset_num)
    {
        _faces[idx].x = sortIndex[_faces[idx].x];
    }
    else
    {
        _faces[idx].x = _faces[idx].x;
    }
    if(_faces[idx].y < _offset_num)
    {
        _faces[idx].y = sortIndex[_faces[idx].y];
    }
    else
    {
        _faces[idx].y = _faces[idx].y;
    }
    if(_faces[idx].z < _offset_num)
    {
        _faces[idx].z = sortIndex[_faces[idx].z];
    }
    else
    {
        _faces[idx].z = _faces[idx].z;
    }
    //printf("sorted face: %d  %d  %d\n", _faces[idx].x, _faces[idx].y, _faces[idx].z);
}

__global__ void _updateNeighborNum(unsigned int*   _neighborNumInit,
                                   unsigned int*   _neighborNum,
                                   const uint32_t* sortMapVertIndex,
                                   int             numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;

    _neighborNum[idx] = _neighborNumInit[sortMapVertIndex[idx]];
}

__global__ void _updateNeighborList(unsigned int*   _neighborListInit,
                                    unsigned int*   _neighborList,
                                    unsigned int*   _neighborNum,
                                    unsigned int*   _neighborStart,
                                    unsigned int*   _neighborStartTemp,
                                    const uint32_t* sortIndex,
                                    const uint32_t* sortMapVertIndex,
                                    int             numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;

    int startId   = _neighborStartTemp[idx];
    int o_startId = _neighborStart[sortIndex[idx]];
    int neiNum    = _neighborNum[idx];
    for(int i = 0; i < neiNum; i++)
    {
        _neighborList[startId + i] = sortMapVertIndex[_neighborListInit[o_startId + i]];
    }
    //_neighborStart[sortMapVertIndex[idx]] = startId;
    //_neighborNum[idx] = _neighborNum[sortMapVertIndex[idx]];
}

__global__ void _updateEdges(uint32_t* sortIndex, uint2* _edges, int _offset_num, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    if(_edges[idx].x < _offset_num)
    {
        _edges[idx].x = sortIndex[_edges[idx].x];
    }
    else
    {
        _edges[idx].x = _edges[idx].x;
    }
    if(_edges[idx].y < _offset_num)
    {
        _edges[idx].y = sortIndex[_edges[idx].y];
    }
    else
    {
        _edges[idx].y = _edges[idx].y;
    }
}

__global__ void _updateTriEdges_adjVerts(
    uint32_t* sortIndex, uint2* _edges, uint2* _adj_verts, int _offset_num, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    if(_edges[idx].x < _offset_num)
    {
        _edges[idx].x = sortIndex[_edges[idx].x];
    }
    else
    {
        _edges[idx].x = _edges[idx].x;
    }
    if(_edges[idx].y < _offset_num)
    {
        _edges[idx].y = sortIndex[_edges[idx].y];
    }
    else
    {
        _edges[idx].y = _edges[idx].y;
    }


    if(_adj_verts[idx].x < _offset_num)
    {
        _adj_verts[idx].x = sortIndex[_adj_verts[idx].x];
    }
    else
    {
        _adj_verts[idx].x = _adj_verts[idx].x;
    }
    if(_adj_verts[idx].y < _offset_num)
    {
        _adj_verts[idx].y = sortIndex[_adj_verts[idx].y];
    }
    else
    {
        _adj_verts[idx].y = _adj_verts[idx].y;
    }
}

__global__ void _updateSurfVerts(uint32_t* sortIndex, uint32_t* _sVerts, int _offset_num, int numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= numbers)
        return;
    if(_sVerts[idx] < _offset_num)
    {
        _sVerts[idx] = sortIndex[_sVerts[idx]];
    }
    else
    {
        _sVerts[idx] = _sVerts[idx];
    }
}

// Check if collision between bodyA and bodyB should be skipped
// according to the collision exclusion matrix.
//
// [multi-FEM-bodyid] Previously mapped body_id == -1 (legacy FEM sentinel)
// to the last matrix slot. Now every body has its real body_id and indexes
// the matrix directly.
__device__ inline bool _is_collision_excluded_gipc(int bodyA, int bodyB,
                                                   const int* _collision_skip_matrix,
                                                   int _collision_body_count)
{
    if(_collision_skip_matrix == nullptr || _collision_body_count <= 0)
        return false;
    if(bodyA < 0 || bodyB < 0 || bodyA >= _collision_body_count || bodyB >= _collision_body_count)
        return false;
    return _collision_skip_matrix[bodyA * _collision_body_count + bodyB] != 0;
}

// [multi-FEM-bodyid] Skip same-body filter for sanity-check kernels
// (segment-triangle intersection). Mirrors mlbvh.cu's _should_check_pair
// but inverted: returns TRUE if the pair should be SKIPPED (same ABD body,
// no point checking).
__device__ inline bool _skip_same_abd_body(int bodyA, int bodyB,
                                           const int* _body_id_to_is_fem)
{
    if(bodyA != bodyB) return false;        // different bodies -> not skipped here
    if(bodyA < 0) return false;             // unassigned -> defensive (don't skip)
    if(_body_id_to_is_fem == nullptr) return true;  // legacy fallback: skip same body
    return _body_id_to_is_fem[bodyA] == 0;  // skip if same ABD body
}

__global__ void _edgeTriIntersectionQuery(const int*     _bodyId,
                                          const int*     _btype,
                                          const double3* _vertexes,
                                          const uint2*   _edges,
                                          const uint3*   _faces,
                                          const AABB*    _edge_bvs,
                                          const Node*    _edge_nodes,
                                          int*           _isIntesect,
                                          double         dHat,
                                          int            number,
                                          const int*     _collision_skip_matrix,
                                          int            _collision_body_count,
                                          const int*     _body_id_to_is_fem)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    uint32_t  stack[64];
    uint32_t* stack_ptr = stack;
    *stack_ptr++        = 0;

    uint3 face = _faces[idx];
    //idx = idx + number - 1;


    AABB _bv;

    double3 _v = _vertexes[face.x];
    _bv.combines(_v.x, _v.y, _v.z);
    _v = _vertexes[face.y];
    _bv.combines(_v.x, _v.y, _v.z);
    _v = _vertexes[face.z];
    _bv.combines(_v.x, _v.y, _v.z);

    //uint32_t self_eid = _edge_nodes[idx].element_idx;
    //double bboxDiagSize2 = __GEIGEN__::__squaredNorm(__GEIGEN__::__minus(_edge_bvs[0].upper, _edge_bvs[0].lower));
    //printf("%f\n", bboxDiagSize2);
    double gapl = 0;  //sqrt(dHat);
    //double dHat = gapl * gapl;// *bboxDiagSize2;
    unsigned int num_found = 0;
    do
    {
        const uint32_t node_id = *--stack_ptr;
        const uint32_t L_idx   = _edge_nodes[node_id].left_idx;
        const uint32_t R_idx   = _edge_nodes[node_id].right_idx;

        if(_overlap(_bv, _edge_bvs[L_idx], gapl))
        {
            const auto obj_idx = _edge_nodes[L_idx].element_idx;
            if(obj_idx != 0xFFFFFFFF)
            {
                if(!(face.x == _edges[obj_idx].x || face.x == _edges[obj_idx].y
                     || face.y == _edges[obj_idx].x || face.y == _edges[obj_idx].y
                     || face.z == _edges[obj_idx].x || face.z == _edges[obj_idx].y))
                {
                    // [multi-FEM-bodyid] Skip if face and edge belong to the same
                    // ABD body. FEM body self-intersection sanity-check is still
                    // run (allowed) since the FEM mesh might fold onto itself.
                    if(_skip_same_abd_body(_bodyId[face.x], _bodyId[_edges[obj_idx].x],
                                           _body_id_to_is_fem))
                    {
                        // same ABD body, skip
                    }
                    // Skip if bodies are in the collision exclusion list
                    else if(_is_collision_excluded_gipc(_bodyId[face.x], _bodyId[_edges[obj_idx].x],
                                                       _collision_skip_matrix, _collision_body_count))
                    {
                        // excluded body pair, skip
                    }
                    else if(!(_btype[face.x] >= 2 && _btype[face.y] >= 2
                         && _btype[face.z] >= 2 && _btype[_edges[obj_idx].x] >= 2
                         && _btype[_edges[obj_idx].y] >= 2))
                        if(segTriIntersect(_vertexes[_edges[obj_idx].x],
                                           _vertexes[_edges[obj_idx].y],
                                           _vertexes[face.x],
                                           _vertexes[face.y],
                                           _vertexes[face.z]))
                        {
                            *_isIntesect = -1;
                            printf("[INTERSECT-L] tri(%d,%d,%d) body=%d  edge(%d,%d) body=%d\n",
                                   face.x, face.y, face.z, _bodyId[face.x],
                                   _edges[obj_idx].x, _edges[obj_idx].y, _bodyId[_edges[obj_idx].x]);
                            return;
                        }
                }
            }
            else  // the node is not a leaf.
            {
                *stack_ptr++ = L_idx;
            }
        }
        if(_overlap(_bv, _edge_bvs[R_idx], gapl))
        {
            const auto obj_idx = _edge_nodes[R_idx].element_idx;
            if(obj_idx != 0xFFFFFFFF)
            {
                if(!(face.x == _edges[obj_idx].x || face.x == _edges[obj_idx].y
                     || face.y == _edges[obj_idx].x || face.y == _edges[obj_idx].y
                     || face.z == _edges[obj_idx].x || face.z == _edges[obj_idx].y))
                {
                    // [multi-FEM-bodyid] Skip if face and edge belong to the same
                    // ABD body. FEM body self-intersection sanity-check is still
                    // run (allowed) since the FEM mesh might fold onto itself.
                    if(_skip_same_abd_body(_bodyId[face.x], _bodyId[_edges[obj_idx].x],
                                           _body_id_to_is_fem))
                    {
                        // same ABD body, skip
                    }
                    // Skip if bodies are in the collision exclusion list
                    else if(_is_collision_excluded_gipc(_bodyId[face.x], _bodyId[_edges[obj_idx].x],
                                                       _collision_skip_matrix, _collision_body_count))
                    {
                        // excluded body pair, skip
                    }
                    else if(!(_btype[face.x] >= 2 && _btype[face.y] >= 2
                         && _btype[face.z] >= 2 && _btype[_edges[obj_idx].x] >= 2
                         && _btype[_edges[obj_idx].y] >= 2))
                        if(segTriIntersect(_vertexes[_edges[obj_idx].x],
                                           _vertexes[_edges[obj_idx].y],
                                           _vertexes[face.x],
                                           _vertexes[face.y],
                                           _vertexes[face.z]))
                        {
                            *_isIntesect = -1;
                            printf("[INTERSECT-R] tri(%d,%d,%d) body=%d  edge(%d,%d) body=%d\n",
                                   face.x, face.y, face.z, _bodyId[face.x],
                                   _edges[obj_idx].x, _edges[obj_idx].y, _bodyId[_edges[obj_idx].x]);
                            return;
                        }
                }
            }
            else  // the node is not a leaf.
            {
                *stack_ptr++ = R_idx;
            }
        }
    } while(stack < stack_ptr);
}

__global__ void _calFrictionLastH_gd(const double3* _vertexes,
                                     const double*  g_offset,
                                     const double3* g_normal,
                                     const const uint32_t* _collisionPair_environment,
                                     double*   lambda_lastH_gd,
                                     uint32_t* _collisionPair_last_gd,
                                     double    dHat,
                                     double    Kappa,
                                     int       number,
                                     const double* kappa_grp = nullptr,
                                     const int*    p2g = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    double3 normal = *g_normal;
    int     gidx   = _collisionPair_environment[idx];
    double  dist = __GEIGEN__::__v_vec_dot(normal, _vertexes[gidx]) - *g_offset;
    double  dist2 = dist * dist;
    // [d-floor fail-fast] clamp removed; buildCP() throws before d can collapse here.

    double t   = dist2 - dHat;
    double g_b = t * log(dist2 / dHat) * -2.0 - (t * t) / dist2;

    // [decouple] per-group κ so env0's friction normal-force is batch-invariant (global Kappa is a
    // reduction over ALL envs ⇒ batch-dependent; friction Hessian ∝ λ exposes it even at zero sliding).
    double Kp = (kappa_grp && p2g && p2g[gidx] >= 0) ? kappa_grp[p2g[gidx]] : (Kappa * _gd_kappa_scale(gidx));  /* [-1 guard] */
    lambda_lastH_gd[idx]        = -Kp * 2.0 * sqrt(dist2) * g_b;
    _collisionPair_last_gd[idx] = gidx;
}

__global__ void _calFrictionLastH_DistAndTan(const double3*    _vertexes,
                                             const const int4* _collisionPair,
                                             double*           lambda_lastH,
                                             double2*          distCoord,
                                             __GEIGEN__::Matrix3x2d* tanBasis,
                                             int4*     _collisionPair_last,
                                             double    dHat,
                                             double    Kappa,
                                             uint32_t* _cpNum_last,
                                             int       number,
                                             const double* kappa_grp = nullptr,
                                             const int*    p2g = nullptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4   MMCVIDI = _collisionPair[idx];
    double dis;
    int    last_index = -1;
    // [decouple] per-group κ for the lagged friction normal-force λ (batch-invariant). gv = pair's
    // representative vertex (same convention as the barrier, GIPC.cu:3250).
    double Kappa_eff = Kappa;
    if(kappa_grp && p2g)
    { int gv = (MMCVIDI.x >= 0) ? MMCVIDI.x : (-MMCVIDI.x - 1); if(gv >= 0) { int _gg = p2g[gv]; if(_gg >= 0) Kappa_eff = kappa_grp[_gg]; } }  /* [-1 guard] */
    else if(g_body_kappa_desc.enabled)
    { Kappa_eff *= _pair_kappa_scale(MMCVIDI); }
    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w >= 0)
        {
            last_index = atomicAdd(_cpNum_last, 1);
            atomicAdd(_cpNum_last + 4, 1);
            _d_EE(_vertexes[MMCVIDI.x],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            Friction::computeClosestPoint_EE(_vertexes[MMCVIDI.x],
                                             _vertexes[MMCVIDI.y],
                                             _vertexes[MMCVIDI.z],
                                             _vertexes[MMCVIDI.w],
                                             distCoord[last_index]);
            Friction::computeTangentBasis_EE(_vertexes[MMCVIDI.x],
                                             _vertexes[MMCVIDI.y],
                                             _vertexes[MMCVIDI.z],
                                             _vertexes[MMCVIDI.w],
                                             tanBasis[last_index]);
        }
    }
    else
    {
        int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y >= 0)
            {
                last_index = atomicAdd(_cpNum_last, 1);
                atomicAdd(_cpNum_last + 2, 1);
                _d_PP(_vertexes[v0I], _vertexes[MMCVIDI.y], dis);
                distCoord[last_index].x = 0;
                distCoord[last_index].y = 0;
                Friction::computeTangentBasis_PP(
                    _vertexes[v0I], _vertexes[MMCVIDI.y], tanBasis[last_index]);
            }
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y >= 0)
            {
                last_index = atomicAdd(_cpNum_last, 1);
                atomicAdd(_cpNum_last + 3, 1);
                _d_PE(_vertexes[v0I], _vertexes[MMCVIDI.y], _vertexes[MMCVIDI.z], dis);
                Friction::computeClosestPoint_PE(_vertexes[v0I],
                                                 _vertexes[MMCVIDI.y],
                                                 _vertexes[MMCVIDI.z],
                                                 distCoord[last_index].x);
                distCoord[last_index].y = 0;
                Friction::computeTangentBasis_PE(_vertexes[v0I],
                                                 _vertexes[MMCVIDI.y],
                                                 _vertexes[MMCVIDI.z],
                                                 tanBasis[last_index]);
            }
        }
        else
        {
            last_index = atomicAdd(_cpNum_last, 1);
            atomicAdd(_cpNum_last + 4, 1);
            _d_PT(_vertexes[v0I],
                  _vertexes[MMCVIDI.y],
                  _vertexes[MMCVIDI.z],
                  _vertexes[MMCVIDI.w],
                  dis);
            Friction::computeClosestPoint_PT(_vertexes[v0I],
                                             _vertexes[MMCVIDI.y],
                                             _vertexes[MMCVIDI.z],
                                             _vertexes[MMCVIDI.w],
                                             distCoord[last_index]);
            Friction::computeTangentBasis_PT(_vertexes[v0I],
                                             _vertexes[MMCVIDI.y],
                                             _vertexes[MMCVIDI.z],
                                             _vertexes[MMCVIDI.w],
                                             tanBasis[last_index]);
        }
    }
    if(last_index >= 0)
    {
//        double t = dis - dHat;
//        lambda_lastH[last_index] = -Kappa * 2.0 * std::sqrt(dis) * (t * std::log(dis / dHat) * -2.0 - (t * t) / dis);
#if (RANK == 1)
        double t = dis - dHat;
        lambda_lastH[last_index] =
            -Kappa_eff * 2.0 * sqrt(dis) * (t * log(dis / dHat) * -2.0 - (t * t) / dis);
#elif (RANK == 2)
        lambda_lastH[last_index] =
            -Kappa_eff * 2.0 * sqrt(dis)
            * (log(dis / dHat) * log(dis / dHat) * (2 * dis - 2 * dHat)
               + (2 * log(dis / dHat) * (dis - dHat) * (dis - dHat)) / dis);
#endif
        _collisionPair_last[last_index] = _collisionPair[idx];
    }
}

/// <summary>
///  host code
/// </summary>
void GIPC::ensureHostMailbox()
{
    if(!m_h_mailbox)
    {
        CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_mailbox, sizeof(HostScalarMailbox), cudaHostAllocDefault));
        std::memset(m_h_mailbox, 0, sizeof(HostScalarMailbox));
    }
    if(!m_mailbox_evt)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_mailbox_evt, cudaEventDisableTiming));
}

void GIPC::syncHostMailbox()
{
    CUDA_SAFE_CALL(cudaEventRecord(m_mailbox_evt, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaEventSynchronize(m_mailbox_evt));
}

void GIPC::FREE_DEVICE_MEM()
{
    CUDA_SAFE_CALL(cudaFree(_MatIndex));
    if(m_reduce_scratch) { CUDA_SAFE_CALL(cudaFree(m_reduce_scratch)); m_reduce_scratch=nullptr; m_reduce_cap=0; }
    CUDA_SAFE_CALL(cudaFree(_collisonPairs));
    CUDA_SAFE_CALL(cudaFree(_ccd_collisonPairs));
    CUDA_SAFE_CALL(cudaFree(_cpNum));
    CUDA_SAFE_CALL(cudaFree(_close_cpNum));
    CUDA_SAFE_CALL(cudaFree(_close_gpNum));
    if(_gdCollapse) { CUDA_SAFE_CALL(cudaFree(_gdCollapse)); _gdCollapse = nullptr; }
    if(m_ground_skip_owned && _ground_skip_body)
    {   // [iron-law] only free when WE lazily allocated it (normally d_tetMesh owns it)
        CUDA_SAFE_CALL(cudaFree(_ground_skip_body));
        _ground_skip_body = nullptr; m_ground_skip_owned = false;
    }
    if(m_d_env_quarantined) { CUDA_SAFE_CALL(cudaFree(m_d_env_quarantined)); m_d_env_quarantined = nullptr; }
    if(m_d_env_dirnan)      { CUDA_SAFE_CALL(cudaFree(m_d_env_dirnan));      m_d_env_dirnan = nullptr; }
    if(m_d_env_frozen_iter) { CUDA_SAFE_CALL(cudaFree(m_d_env_frozen_iter)); m_d_env_frozen_iter = nullptr; }
    if(m_d_env_status)      { CUDA_SAFE_CALL(cudaFree(m_d_env_status));      m_d_env_status = nullptr; }
    CUDA_SAFE_CALL(cudaFree(_environment_collisionPair));
    // [9d28824-port] _gpNum aliases (_cpNum + 5) — freed above with _cpNum.
    _gpNum = nullptr;
    CUDA_SAFE_CALL(cudaFree(_groundNormal));
    CUDA_SAFE_CALL(cudaFree(_groundOffset));

    CUDA_SAFE_CALL(cudaFree(_faces));
    CUDA_SAFE_CALL(cudaFree(_edges));
    CUDA_SAFE_CALL(cudaFree(_surfVerts));

    // [multi-env S1] free per-env line-search substrate
    if(m_env_alpha)    { CUDA_SAFE_CALL(cudaFree(m_env_alpha));    m_env_alpha    = nullptr; }
    if(m_env_scratch)  { CUDA_SAFE_CALL(cudaFree(m_env_scratch));  m_env_scratch  = nullptr; }
    if(m_abd_body_alpha) { CUDA_SAFE_CALL(cudaFree(m_abd_body_alpha)); m_abd_body_alpha = nullptr; }
    if(m_env_active)   { CUDA_SAFE_CALL(cudaFree(m_env_active));   m_env_active   = nullptr; }

    // [0be8da3-port] free the persistent (grow-only) friction/close buffers and
    // reset capacities so engine.reset() starts clean.
    if(lambda_lastH_scalar)
    {
        CUDA_SAFE_CALL(cudaFree(lambda_lastH_scalar));
        CUDA_SAFE_CALL(cudaFree(distCoord));
        CUDA_SAFE_CALL(cudaFree(tanBasis));
        CUDA_SAFE_CALL(cudaFree(_collisonPairs_lastH));
        CUDA_SAFE_CALL(cudaFree(_MatIndex_last));
        lambda_lastH_scalar = nullptr; distCoord = nullptr; tanBasis = nullptr;
        _collisonPairs_lastH = nullptr; _MatIndex_last = nullptr;
    }
    // [fric-anchor] persistent anchor buffers
    if(fric_anchor)          { CUDA_SAFE_CALL(cudaFree(fric_anchor));          fric_anchor = nullptr; }
    if(fric_anchor_gd)       { CUDA_SAFE_CALL(cudaFree(fric_anchor_gd));       fric_anchor_gd = nullptr; }
    if(fric_key_prev)        { CUDA_SAFE_CALL(cudaFree(fric_key_prev));        fric_key_prev = nullptr; }
    if(fric_anchor_prev)     { CUDA_SAFE_CALL(cudaFree(fric_anchor_prev));     fric_anchor_prev = nullptr; }
    if(fric_anchor_gd_dense) { CUDA_SAFE_CALL(cudaFree(fric_anchor_gd_dense)); fric_anchor_gd_dense = nullptr; }
    if(fric_sort_temp)       { CUDA_SAFE_CALL(cudaFree(fric_sort_temp));       fric_sort_temp = nullptr; }
    fric_sort_temp_bytes = 0;
    fric_anchor_cap = 0; fric_gd_dense_cap = 0; fric_prev_count = 0;
    if(lambda_lastH_scalar_gd)
    {
        CUDA_SAFE_CALL(cudaFree(lambda_lastH_scalar_gd));
        CUDA_SAFE_CALL(cudaFree(_collisonPairs_lastH_gd));
        lambda_lastH_scalar_gd = nullptr; _collisonPairs_lastH_gd = nullptr;
    }
    if(_closeConstraintID)
    {
        CUDA_SAFE_CALL(cudaFree(_closeConstraintID));
        CUDA_SAFE_CALL(cudaFree(_closeConstraintVal));
        _closeConstraintID = nullptr; _closeConstraintVal = nullptr;
    }
    if(_closeMConstraintID)
    {
        CUDA_SAFE_CALL(cudaFree(_closeMConstraintID));
        CUDA_SAFE_CALL(cudaFree(_closeMConstraintVal));
        _closeMConstraintID = nullptr; _closeMConstraintVal = nullptr;
    }
    m_fric_cp_cap = 0; m_fric_gd_cap = 0; m_close_gp_cap = 0; m_close_cp_cap = 0;

    // Device-resident energy/control scalars.
    if(m_energy_slots) { CUDA_SAFE_CALL(cudaFree(m_energy_slots)); m_energy_slots = nullptr; }
    if(m_line_search_energy)
    {
        CUDA_SAFE_CALL(cudaFree(m_line_search_energy));
        m_line_search_energy = nullptr;
    }
    if(m_compatibility_energy)
    {
        CUDA_SAFE_CALL(cudaFree(m_compatibility_energy));
        m_compatibility_energy = nullptr;
    }
    if(m_line_search_decision)
    {
        CUDA_SAFE_CALL(cudaFree(m_line_search_decision));
        m_line_search_decision = nullptr;
    }
    if(m_newton_convergence_decision)
    {
        CUDA_SAFE_CALL(cudaFree(m_newton_convergence_decision));
        m_newton_convergence_decision = nullptr;
    }
    if(m_ccd_alpha_slots) { CUDA_SAFE_CALL(cudaFree(m_ccd_alpha_slots)); m_ccd_alpha_slots = nullptr; }
    if(m_ccd_alpha_invalid) { CUDA_SAFE_CALL(cudaFree(m_ccd_alpha_invalid)); m_ccd_alpha_invalid = nullptr; }
    if(m_ccd_refined_invalid)
    {
        CUDA_SAFE_CALL(cudaFree(m_ccd_refined_invalid));
        m_ccd_refined_invalid = nullptr;
    }
    if(_dcd_ccd_snapshot) { CUDA_SAFE_CALL(cudaFree(_dcd_ccd_snapshot)); _dcd_ccd_snapshot = nullptr; }
    m_dcd_snap_count = 0; m_dcd_snap_cap = 0;
    if(m_ccd_ee_obj_idx)      { CUDA_SAFE_CALL(cudaFree(m_ccd_ee_obj_idx));      m_ccd_ee_obj_idx = nullptr; }
    if(m_ls_superset_pairs)   { CUDA_SAFE_CALL(cudaFree(m_ls_superset_pairs));   m_ls_superset_pairs = nullptr; }
    if(m_ls_superset_obj_idx) { CUDA_SAFE_CALL(cudaFree(m_ls_superset_obj_idx)); m_ls_superset_obj_idx = nullptr; }
    if(m_verlet_pairs)        { CUDA_SAFE_CALL(cudaFree(m_verlet_pairs));        m_verlet_pairs = nullptr; }
    if(m_verlet_ee_obj_idx)   { CUDA_SAFE_CALL(cudaFree(m_verlet_ee_obj_idx));   m_verlet_ee_obj_idx = nullptr; }
    if(m_verlet_vert_bvs)     { CUDA_SAFE_CALL(cudaFree(m_verlet_vert_bvs));     m_verlet_vert_bvs = nullptr; }
    if(m_verlet_miss_dev)     { CUDA_SAFE_CALL(cudaFree(m_verlet_miss_dev));     m_verlet_miss_dev = nullptr; }
    m_verlet_count = 0; m_verlet_cap = 0; m_verlet_vert_cap = 0; invalidateVerletCache();
    if(m_close_change_flag)   { CUDA_SAFE_CALL(cudaFree(m_close_change_flag));   m_close_change_flag = nullptr; }
    if(m_h_gap_crush_flag)    { CUDA_SAFE_CALL(cudaFreeHost(m_h_gap_crush_flag)); m_h_gap_crush_flag = nullptr; }
    m_ls_superset_count = 0; m_ls_superset_cap = 0;
    m_ls_superset_max_alpha = 0.0; invalidateLsSuperset(); m_fem_pins_synced = false;
    m_e0_cache_valid = false; m_perenv_e0_cache_valid = false;
    m_bvh_updates_in_frame = 0; m_has_env_offset = false;
    if(m_ground_trial_invalid)
    {
        CUDA_SAFE_CALL(cudaFree(m_ground_trial_invalid));
        m_ground_trial_invalid = nullptr;
    }
    if(m_env_ground_trial_invalid)
    {
        CUDA_SAFE_CALL(cudaFree(m_env_ground_trial_invalid));
        m_env_ground_trial_invalid = nullptr;
    }

    if(m_fixed_energy_graph_exec) { CUDA_SAFE_CALL(cudaGraphExecDestroy(m_fixed_energy_graph_exec)); m_fixed_energy_graph_exec = nullptr; }
    if(m_fem_hess_graph_exec)     { CUDA_SAFE_CALL(cudaGraphExecDestroy(m_fem_hess_graph_exec));     m_fem_hess_graph_exec     = nullptr; }
    if(m_fem_hess_capture_stream) { CUDA_SAFE_CALL(cudaStreamDestroy(m_fem_hess_capture_stream));    m_fem_hess_capture_stream = nullptr; }
    if(m_d_fem_asm_offsets)       { CUDA_SAFE_CALL(cudaFree(m_d_fem_asm_offsets));                   m_d_fem_asm_offsets       = nullptr; }
    if(m_h_fem_asm_offsets)       { CUDA_SAFE_CALL(cudaFreeHost(m_h_fem_asm_offsets));               m_h_fem_asm_offsets       = nullptr; }
    m_last_fem_triplet_start = -1;
    m_fem_hess_key_valid = false;
    if(m_fixed_energy_start_ev)   { CUDA_SAFE_CALL(cudaEventDestroy(m_fixed_energy_start_ev));       m_fixed_energy_start_ev   = nullptr; }
    if(m_fixed_energy_done_ev)    { CUDA_SAFE_CALL(cudaEventDestroy(m_fixed_energy_done_ev));        m_fixed_energy_done_ev    = nullptr; }
    if(m_fixed_energy_stream)     { CUDA_SAFE_CALL(cudaStreamDestroy(m_fixed_energy_stream));        m_fixed_energy_stream     = nullptr; }
    if(m_fixed_reduce_scratch)    { CUDA_SAFE_CALL(cudaFree(m_fixed_reduce_scratch));                m_fixed_reduce_scratch    = nullptr; }
    m_fixed_reduce_scratch_cap = 0;
    m_fixed_energy_key_valid   = false;
    if(m_ls_trial_graph_exec) { CUDA_SAFE_CALL(cudaGraphExecDestroy(m_ls_trial_graph_exec)); m_ls_trial_graph_exec = nullptr; }
    if(m_ls_graph_stream)     { CUDA_SAFE_CALL(cudaStreamDestroy(m_ls_graph_stream));        m_ls_graph_stream     = nullptr; }
    if(m_d_ls_params)         { CUDA_SAFE_CALL(cudaFree(m_d_ls_params));                     m_d_ls_params         = nullptr; }
    if(m_h_ls_params)         { CUDA_SAFE_CALL(cudaFreeHost(m_h_ls_params));                 m_h_ls_params         = nullptr; }
    if(m_d_ls_result)         { CUDA_SAFE_CALL(cudaFree(m_d_ls_result));                     m_d_ls_result         = nullptr; }
    if(m_h_ls_result)         { CUDA_SAFE_CALL(cudaFreeHost(m_h_ls_result));                 m_h_ls_result         = nullptr; }
    m_ls_trial_key_valid = false;
    if(m_mailbox_evt) { CUDA_SAFE_CALL(cudaEventDestroy(m_mailbox_evt)); m_mailbox_evt = nullptr; }
    if(m_h_mailbox)   { CUDA_SAFE_CALL(cudaFreeHost(m_h_mailbox));       m_h_mailbox   = nullptr; }
    if(d_body_kappa_scale)    { CUDA_SAFE_CALL(cudaFree(d_body_kappa_scale));         d_body_kappa_scale    = nullptr; d_body_gd_kappa_scale = nullptr; }
    if(d_body_kappa_role)     { CUDA_SAFE_CALL(cudaFree(d_body_kappa_role));          d_body_kappa_role     = nullptr; }
    if(d_pair_kappa_table)    { CUDA_SAFE_CALL(cudaFree(d_pair_kappa_table));         d_pair_kappa_table    = nullptr; }
    if(m_h_pinned_body_kappa) { CUDA_SAFE_CALL(cudaFreeHost(m_h_pinned_body_kappa));  m_h_pinned_body_kappa = nullptr; }
    if(m_h_fem_gap_crush_flag){ CUDA_SAFE_CALL(cudaFreeHost(m_h_fem_gap_crush_flag)); m_h_fem_gap_crush_flag = nullptr; }
    m_perbody_kappa_enabled = false;
    m_auto_perbody_kappa    = false;
    m_perbody_count         = 0;
    m_fem_kappa_gap_floor   = 0.0;
    syncBodyKappaDesc();
    pcg_data.FREE_DEVICE_MEM();

    bvh_e.FREE_DEVICE_MEM();
    bvh_f.FREE_DEVICE_MEM();
}

void GIPC::MALLOC_DEVICE_MEM()
{
    // +1 trash slot: pair-emit overflow is redirected to index==cap (see _emit_slot
    // in mlbvh.cu) so detection never writes out of bounds; the host then grows.
    // [liquid] many collision points with few edges made the CCD mirror smaller than the
    // DCD cap (mirror writes past the allocation): keep the init invariant dcd <= ccd.
    if(MAX_CCD_COLLITION_PAIRS_NUM < MAX_COLLITION_PAIRS_NUM) MAX_CCD_COLLITION_PAIRS_NUM = MAX_COLLITION_PAIRS_NUM;
    CUDA_SAFE_CALL(cudaMalloc((void**)&_MatIndex, ((size_t)MAX_COLLITION_PAIRS_NUM + 1) * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&_collisonPairs,
                              ((size_t)MAX_COLLITION_PAIRS_NUM + 1) * sizeof(int4)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&_ccd_collisonPairs,
                              ((size_t)MAX_CCD_COLLITION_PAIRS_NUM + 1) * sizeof(int4)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_ee_obj_idx,
                              ((size_t)MAX_CCD_COLLITION_PAIRS_NUM + 1) * sizeof(uint32_t)));
    set_emit_caps(MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM);
    CUDA_SAFE_CALL(cudaMalloc((void**)&_environment_collisionPair,
                              surf_vertexNum * sizeof(int)));
    //CUDA_SAFE_CALL(cudaMalloc((void**)&_moveDir, vertexNum * sizeof(double3)));
    // [9d28824-port] one contiguous [6]-uint32 block: _cpNum aliases [0:5],
    // _gpNum aliases [5]. Kernel-side code unchanged (takes uint32_t*); the
    // paired cpNum+gpNum reads become ONE 6-int D2H.
    CUDA_SAFE_CALL(cudaMalloc((void**)&_cpNum, 6 * sizeof(uint32_t)));
    _gpNum = _cpNum + 5;
    CUDA_SAFE_CALL(cudaMalloc((void**)&_groundNormal, 5 * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&_groundOffset, 5 * sizeof(double)));
    double  h_offset[5] = {ground_offset_cfg, -1, 1, -1, 1};
    double3 H_normal[5];
    H_normal[0] = ground_normal_cfg;
    H_normal[1] = make_double3(1, 0, 0);
    H_normal[2] = make_double3(-1, 0, 0);
    H_normal[3] = make_double3(0, 0, 1);
    H_normal[4] = make_double3(0, 0, -1);
    CUDA_SAFE_CALL(cudaMemcpy(_groundOffset, &h_offset, 5 * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(_groundNormal, &H_normal, 5 * sizeof(double3), cudaMemcpyHostToDevice));


    CUDA_SAFE_CALL(cudaMalloc((void**)&_faces, surface_Num * sizeof(uint3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&_edges, edge_Num * sizeof(uint2)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&_surfVerts, surf_vertexNum * sizeof(uint32_t)));

    CUDA_SAFE_CALL(cudaMalloc((void**)&_close_cpNum, sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&_close_gpNum, sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&_gdCollapse, sizeof(int)));   // [d-floor fail-fast]
    CUDA_SAFE_CALL(cudaMemset(_gdCollapse, 0, sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_alpha_invalid, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(m_ccd_alpha_invalid, 0, sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc(
        (void**)&m_ccd_refined_invalid, (1 + kEnvAlphaSlots) * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(
        m_ccd_refined_invalid, 0, (1 + kEnvAlphaSlots) * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_ground_trial_invalid, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(m_ground_trial_invalid, 0, sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc(
        (void**)&m_env_ground_trial_invalid, kEnvAlphaSlots * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(
        m_env_ground_trial_invalid, 0, kEnvAlphaSlots * sizeof(int)));
    {   // [PSD clamp] ground-Hessian projection opt-out (see g_ground_hess_legacy)
        const char* v      = getenv("STIFF_GROUND_HESS_LEGACY");
        int         legacy = (v && v[0] && v[0] != '0') ? 1 : 0;
        CUDA_SAFE_CALL(gipc_to_symbol_cached(g_ground_hess_legacy, &legacy, sizeof(int)));
    }

    // [multi-env S1] per-env feasible-alpha substrate (physics-neutral until S2).
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_env_alpha, kEnvAlphaSlots * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_env_scratch, 5 * kEnvAlphaSlots * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_env_active, kEnvAlphaSlots * sizeof(int)));
    h_env_alpha.assign(kEnvAlphaSlots, 1.0);
    h_env_active.assign(kEnvAlphaSlots, 1);
    // [batch-size hygiene] m_env_alpha starts at 1.0 like the host mirror: the device fast path
    // (2262b33) writes only PRESENT envs' slots — absent slots must not hold cudaMalloc garbage.
    CUDA_SAFE_CALL(cudaMemcpy(m_env_alpha, h_env_alpha.data(),
                              kEnvAlphaSlots * sizeof(double), cudaMemcpyHostToDevice));
    // [hygiene] m_env_scratch starts NEUTRAL (alpha regions 0-2 = 1.0, max
    // regions 3-4 = 0.0), never cudaMalloc garbage: the first per-env swept
    // build reads ta_e from these slots before any S1 pass has filled them.
    // (Independent defect — not the cross-env root cause, but real.)
    { std::vector<double> neutral(5 * kEnvAlphaSlots, 0.0);
      std::fill(neutral.begin(), neutral.begin() + 3 * kEnvAlphaSlots, 1.0);
      CUDA_SAFE_CALL(cudaMemcpy(m_env_scratch, neutral.data(),
                                5 * kEnvAlphaSlots * sizeof(double), cudaMemcpyHostToDevice)); }
    { std::vector<int> ones(kEnvAlphaSlots, 1);
      CUDA_SAFE_CALL(cudaMemcpy(m_env_active, ones.data(), kEnvAlphaSlots * sizeof(int), cudaMemcpyHostToDevice)); }

    // Device energy terms and line-search control state.
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_energy_slots, kEnergySlotCount * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_line_search_energy, 2 * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_compatibility_energy, sizeof(double)));
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_line_search_decision, sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_newton_convergence_decision, sizeof(int)));
    // Device-resident CCD alpha/control chain (see slot layout in GIPC.cuh; slot 8 = liquid, slot 9 = max_move).
    CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_alpha_slots, 10 * sizeof(double)));
    {
        const double init_tail[2] = {1.0, 0.0};
        CUDA_SAFE_CALL(cudaMemcpy(m_ccd_alpha_slots + 8, init_tail, 2 * sizeof(double), cudaMemcpyHostToDevice));
    }

    CUDA_SAFE_CALL(cudaMemset(_close_cpNum, 0, sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMemset(_close_gpNum, 0, sizeof(uint32_t)));

    // [multi-env determinism] per-vertex env offset (0 by default = no-op) + BVH vertex buffer.
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_env_offset, vertexNum * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_bvh_vertexes, vertexNum * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMemset(d_env_offset, 0, vertexNum * sizeof(double3)));

    // [multi-env determinism 4.3] binned gradient accumulator (BINNED_K bins per vert*comp).
    CUDA_SAFE_CALL(cudaMalloc((void**)&g_grad_binned,
                              3 * (size_t)vertexNum * BINNED_K * sizeof(double)));
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_gbin, &g_grad_binned, sizeof(double*)));

    pcg_data.Malloc_DEVICE_MEM(vertexNum, tetrahedraNum);
}


void GIPC::initBVH(int* _btype, int* _bodyId, int* _collision_skip_matrix, int _collision_body_count)
{
    double3* bvh_verts = m_has_env_offset ? d_bvh_vertexes : _vertexes;
    bvh_e.init(_bodyId,
               _btype,
               bvh_verts,
               _rest_vertexes,
               _edges,
               _collisonPairs,
               _ccd_collisonPairs,
               _cpNum,
               _MatIndex,
               edge_Num,
               surf_vertexNum,
               _collision_skip_matrix,
               _collision_body_count);
    bvh_e._ccd_ee_obj_idx = m_ccd_ee_obj_idx;
    bvh_f.init(_bodyId,
               _btype,
               bvh_verts,
               _faces,
               _surfVerts,
               _collisonPairs,
               _ccd_collisonPairs,
               _cpNum,
               _MatIndex,
               surface_Num,
               surf_vertexNum,
               _collision_skip_matrix,
               _collision_body_count);
    // [multi-FEM-bodyid] forward the per-body FEM flag table directly
    // (set by sim_engine.cu after this call returns; see ipc._body_id_to_is_fem
    // assignment in do_init_bvh_and_solver).
    bvh_e._body_id_to_is_fem = _body_id_to_is_fem;
    bvh_f._body_id_to_is_fem = _body_id_to_is_fem;
}

void GIPC::init(double m_meanMass, double m_meanVolumn, double3 minConer, double3 maxConer, double buffScale)
{
    if(m_skip_all_collision)
    {
        SceneSize.upper = make_double3(maxConer.x, maxConer.y, maxConer.z);
        SceneSize.lower = make_double3(minConer.x, minConer.y, minConer.z);
    }
    else
    {
        SceneSize = bvh_f.scene;
    }
    bboxDiagSize2 = __GEIGEN__::__squaredNorm(
        __GEIGEN__::__minus(SceneSize.upper, SceneSize.lower));
    // [absolute-dhat fix] The scene-bbox diagonal grows with env count / spacing,
    // which inflates the bbox-derived dHat (contact thickness) — a physics bug
    // and the root cause of super-linear contact growth in multi-env. When
    // absolute_dhat>0, derive an EFFECTIVE bbox so dHat == absolute_dhat^2 and
    // dTol/fDhat stay consistent with a single-env scene of that contact scale.
    double eff_bboxDiagSize2 = bboxDiagSize2;
    if(absolute_dhat > 0.0 && relative_dhat > 0.0)
        eff_bboxDiagSize2 = (absolute_dhat * absolute_dhat)
                            / (relative_dhat * relative_dhat);
    dTol         = 1e-18 * eff_bboxDiagSize2;
    minKappaCoef = 1e11;
    meanMass     = m_meanMass;
    meanVolumn   = m_meanVolumn;
    dHat = relative_dhat * relative_dhat * eff_bboxDiagSize2;  // = absolute_dhat^2 when set
    // [absolute-epsv] The friction kernels consume fDhat as sqrt(fDhat)*h ==
    // per-step stiction displacement threshold, i.e. epsv = sqrt(fDhat) [m/s].
    // The legacy scene-scale value (1e-2*eff_diag, e.g. 19 mm/s @ eff_diag
    // 1.9 m) makes STATIC friction accuracy depend on scene size and yields
    // stiction creep ~= (load/(mu*lambda))*epsv on held grasps (translation
    // mm/s, rotation deg/s). epsv is contact physics, not geometry:
    // absolute_epsv>0 (or STIFF_EPSV) pins it (IPC paper: 1e-5 m/s for static
    // accuracy). 0 keeps the legacy path bit-identically.
    double eff_epsv = absolute_epsv;
    if(const char* _ev = getenv("STIFF_EPSV")) eff_epsv = atof(_ev);
    fDhat = (eff_epsv > 0.0) ? eff_epsv * eff_epsv : 1e-4 * eff_bboxDiagSize2;
    if(::g_gipc_log_level >= 1)
        printf("[dhat] bboxDiagSize2=%.6g (eff=%.6g)  relative_dhat=%.3g  abs_dhat=%.3g  dHat_sqrt=%.6g%s  epsv=%.6g m/s%s\n",
               bboxDiagSize2, eff_bboxDiagSize2, relative_dhat, absolute_dhat,
               sqrt(dHat), absolute_dhat > 0.0 ? " (ABSOLUTE)" : " (scene-bbox)",
               sqrt(fDhat), eff_epsv > 0.0 ? " (ABSOLUTE)" : " (scene-scale)");
    if(getenv("STIFF_SEED_DIAG"))
        printf("[seed-diag] bboxDiagSize2=%.17g eff=%.17g meanMass=%.17g meanVolumn=%.17g dHat=%.17g fDhat=%.17g dTol=%.17g scene=[%.17g,%.17g,%.17g]-[%.17g,%.17g,%.17g]\n",
               bboxDiagSize2, eff_bboxDiagSize2, meanMass, meanVolumn, dHat, fDhat, dTol,
               SceneSize.lower.x, SceneSize.lower.y, SceneSize.lower.z,
               SceneSize.upper.x, SceneSize.upper.y, SceneSize.upper.z);


    int global_matrix_block3_size =
        abd_fem_count_info.abd_body_num * 4 + abd_fem_count_info.fem_point_num;


    uint32_t Minimum = 100000 * buffScale;
    int minCollisionBuffer4 = std::max(2 * (surf_vertexNum + edge_Num), Minimum);
    int minCollisionBuffer3 = std::max(2 * (surf_vertexNum + edge_Num), Minimum);
    int minCollisionBuffer2 = std::max(2 * (surf_vertexNum + edge_Num), Minimum);
    int minCollisionBuffer1 = 2 * surf_vertexNum;

    long long unsigned total_internal_triplet_num =
        ((abd_fem_count_info.fem_tet_num + tri_edge_num) * 10 + triangleNum * 6)
        + softNum
        + abd_fem_count_info.abd_body_num * 10
        + num_joint_constraints * 16
        + static_cast<long long>(m_abd_system->m_num_revolute_driving) * 16
        + static_cast<long long>(m_abd_system->m_num_prismatic) * 16
        + static_cast<long long>(m_abd_system->m_num_prismatic_driving) * 16
        + static_cast<long long>(m_abd_system->m_num_mag_body_pairs) * 16
        + static_cast<long long>(softNum) * 4;
    // [liquid] every active voxel writes 36 upper 3x3 blocks (8-node element). Those are
    // node-node blocks of an unpinned point body, so they never feed the pinned-vertex
    // chain-rule expansion (16 blocks per pinned-touching FEM block) that the x margin
    // below provisions for. Reserve them once, AFTER the margin: inside it they inflated
    // the buffer by 31 x 36 x max_voxels slots (5-10 GB at pool 60k-90k), all of which
    // the per-Newton memset cleared every iteration.
    const long long unsigned liquid_triplet_num =
        m_liquid ? 37ull * static_cast<long long unsigned>(m_liquid->max_voxels) : 0ull;  // 36 per voxel + 1 wall-BC diagonal block per node slot
    long long unsigned total_max_collision_triplet_num =
        minCollisionBuffer4 * 16 + minCollisionBuffer3 * 9
        + minCollisionBuffer2 * 4 + minCollisionBuffer1;
    // [Strategy D] M3.5 chain-rule kernel reserves an extension range past
    // the FEM triplets, with capacity = fem_triplet_num * 16 (worst-case
    // diff-body pin-pin expansion).  When rigid region is large (Strategy D
    // hybrid mesh), this 16× factor easily exceeds the previous 2×
    // allocation → CUDA illegal memory access.  Use 32× to give margin
    // (the actual ext_count is usually < 16× but allocation math conservative).
    long long unsigned total_max_global_triplet_num =
        total_internal_triplet_num
            * static_cast<long long unsigned>(m_triplet_internal_margin)
        + liquid_triplet_num
        + total_max_collision_triplet_num;
    // [P1-dyn] Non-hybrid scenes (margin forced to 1 by sim_engine when n_fem_pins==0)
    // size the triplet buffer per-step from ACTUAL contact counts instead of the
    // worst-case 2*(surf+edge)*29 (cp-stats: <1% used). Allocate a small initial buffer;
    // computeGradientAndHessian() grows it to 2*length each step (2x = converter's
    // documented [length:2*length) scratch region). Hybrid keeps the worst-case alloc.
    m_fixed_triplet_base = static_cast<long long>(total_internal_triplet_num + liquid_triplet_num);
    m_dynamic_triplet    = (m_triplet_internal_margin <= 1.0);
    long long unsigned init_total = total_internal_triplet_num + liquid_triplet_num
        + static_cast<long long unsigned>(abd_fem_count_info.fem_point_num)
        + 2u * static_cast<long long unsigned>(surf_vertexNum) + 100000u;
    long long unsigned triplet_alloc = m_dynamic_triplet
        ? (2u * init_total)            // 2x for the converter scratch/output region
        : (total_max_global_triplet_num * (long long unsigned)buffScale);
    long long unsigned hash_alloc = m_dynamic_triplet
        ? init_total
        : (long long unsigned)((total_internal_triplet_num + liquid_triplet_num + total_max_collision_triplet_num) * buffScale);
    if(::g_gipc_log_level >= 1 || m_liquid)
        printf("[buffer] internal=%llu liquid=%llu worst=%llu init_alloc=%llu (dynamic=%d, ~%llu MB)\n",
           total_internal_triplet_num, liquid_triplet_num, total_max_global_triplet_num, triplet_alloc,
           (int)m_dynamic_triplet, triplet_alloc * 80 / 1024 / 1024);

    gipc_global_triplet.init_var();

    gipc_global_triplet.resize(global_matrix_block3_size,
                               global_matrix_block3_size,
                               triplet_alloc);

    gipc_global_triplet.global_external_max_capcity = hash_alloc;
    gipc_global_triplet.resize_collision_hash_size(hash_alloc);


    m_global_linear_system->gipc_global_triplet = &(gipc_global_triplet);
    m_abd_system->global_triplet                = &(gipc_global_triplet);
    init_abd_system();
}

GIPC::~GIPC()
{
    if(m_frame_start_ev)
    {
        cudaEventDestroy(m_frame_start_ev);
        m_frame_start_ev = nullptr;
    }
    if(m_frame_end_ev)
    {
        cudaEventDestroy(m_frame_end_ev);
        m_frame_end_ev = nullptr;
    }
    if(m_aux_done_event)
    {
        cudaEventDestroy(m_aux_done_event);
        m_aux_done_event = nullptr;
    }
    if(m_aux_reset_event)
    {
        cudaEventDestroy(m_aux_reset_event);
        m_aux_reset_event = nullptr;
    }
    if(m_bvh_construct_exec)
    {
        cudaGraphExecDestroy(m_bvh_construct_exec);
        m_bvh_construct_exec = nullptr;
    }
    if(m_bvh_refit_exec)
    {
        cudaGraphExecDestroy(m_bvh_refit_exec);
        m_bvh_refit_exec = nullptr;
    }
    if(m_bvh_join_ev)
    {
        cudaEventDestroy(m_bvh_join_ev);
        m_bvh_join_ev = nullptr;
    }
    if(m_bvh_fork_ev)
    {
        cudaEventDestroy(m_bvh_fork_ev);
        m_bvh_fork_ev = nullptr;
    }
    if(m_bvh_aux_stream)
    {
        cudaStreamDestroy(m_bvh_aux_stream);
        m_bvh_aux_stream = nullptr;
    }
    if(m_bvh_graph_stream)
    {
        cudaStreamDestroy(m_bvh_graph_stream);
        m_bvh_graph_stream = nullptr;
    }
    if(m_aux_stream)
    {
        cudaStreamDestroy(m_aux_stream);
        m_aux_stream = nullptr;
    }
    FREE_DEVICE_MEM();
}

GIPC::GIPC()
{
    IPC_dt            = 0.01;
    animation_subRate = 1.0;
    animation         = false;

    h_cpNum_last[0] = 0;
    h_cpNum_last[1] = 0;
    h_cpNum_last[2] = 0;
    h_cpNum_last[3] = 0;
    h_cpNum_last[4] = 0;
}

static void _dbg_ksum(const char*, const void*, size_t);  // [4.3 fwd]
// ========================== [fric-anchor] ==========================
// Persistent cross-step friction anchors (STIFF_FRIC_ANCHOR=1). The lagged
// IPC friction measures slip against the step-start positions, so its anchor
// resets every step: a held contact must re-slip u* = (load/(mu*lambda))*eps
// each step to regenerate its force -> stiction creep proportional to epsv.
// Here each lagged pair carries an accumulated tangential offset e (world,
// meters); kernels evaluate u_total = relDX_step + e, so a static contact
// settles with u_total constant across steps (zero creep). ||e|| is capped at
// the stiction boundary eps = epsv*h; the cap sliding IS Coulomb sliding.
__device__ double3* g_fric_anchor_d    = nullptr;  // body pairs, lastH slot order
__device__ double3* g_fric_anchor_gd_d = nullptr;  // ground pairs, lastH slot order

static __device__ __forceinline__ ulonglong2 _fricPairKey(const int4 v)
{
    // Raw bit-pack (negatives preserved): same physical pair -> same key.
    ulonglong2 k;
    k.x = (((unsigned long long)(unsigned int)v.x) << 32)
          | (unsigned long long)(unsigned int)v.y;
    k.y = (((unsigned long long)(unsigned int)v.z) << 32)
          | (unsigned long long)(unsigned int)v.w;
    return k;
}
struct _FricKeyLess
{
    __device__ __host__ bool operator()(const ulonglong2& a, const ulonglong2& b) const
    {
        return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
    }
};

// Project e onto the pair's tangent plane and cap ||e|| at eps.
static __device__ __forceinline__ double3 _anchorProjectCap(
    double3 e, const __GEIGEN__::Matrix3x2d T, double eps)
{
    double2 c = Friction::__M3x2_transpose_vec3__multiply(T, e);
    double3 c0 = make_double3(T.m[0][0], T.m[1][0], T.m[2][0]);
    double3 c1 = make_double3(T.m[0][1], T.m[1][1], T.m[2][1]);
    double3 et = __GEIGEN__::__add(__GEIGEN__::__s_vec_multiply(c0, c.x),
                                   __GEIGEN__::__s_vec_multiply(c1, c.y));
    double n2 = __GEIGEN__::__squaredNorm(et);
    if(n2 > eps * eps && n2 > 0.0)
        et = __GEIGEN__::__s_vec_multiply(et, eps / sqrt(n2));
    return et;
}

// Shared with the friction energy/gradient/Hessian kernels: the pair's
// relative tangential-frame displacement between x and the step start.
static __device__ double3 _fricRelDX3D(const double3* _vertexes,
                                       const double3* _o_vertexes,
                                       const int4     MMCVIDI,
                                       const double2  dc)
{
    double3 relDX3D = make_double3(0, 0, 0);
    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w >= 0)
            Friction::computeRelDX_EE(
                __GEIGEN__::__minus(_vertexes[MMCVIDI.x], _o_vertexes[MMCVIDI.x]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
                dc.x, dc.y, relDX3D);
    }
    else
    {
        int v0I = -MMCVIDI.x - 1;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y >= 0)
                Friction::computeRelDX_PP(
                    __GEIGEN__::__minus(_vertexes[v0I], _o_vertexes[v0I]),
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                    relDX3D);
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y >= 0)
                Friction::computeRelDX_PE(
                    __GEIGEN__::__minus(_vertexes[v0I], _o_vertexes[v0I]),
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                    __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                    dc.x, relDX3D);
        }
        else
        {
            Friction::computeRelDX_PT(
                __GEIGEN__::__minus(_vertexes[v0I], _o_vertexes[v0I]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.y], _o_vertexes[MMCVIDI.y]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.z], _o_vertexes[MMCVIDI.z]),
                __GEIGEN__::__minus(_vertexes[MMCVIDI.w], _o_vertexes[MMCVIDI.w]),
                dc.x, dc.y, relDX3D);
        }
    }
    return relDX3D;
}

__global__ void _fric_anchor_carry(const int4*                   pairs,
                                   const __GEIGEN__::Matrix3x2d* tanBasis,
                                   const ulonglong2*             prevKeys,
                                   const double3*                prevAnchors,
                                   int                           prevCount,
                                   double3*                      anchors,
                                   double                        eps,
                                   int                           number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    ulonglong2 key = _fricPairKey(pairs[idx]);
    int        lo = 0, hi = prevCount;
    _FricKeyLess less;
    while(lo < hi)
    {
        int mid = (lo + hi) >> 1;
        if(less(prevKeys[mid], key)) lo = mid + 1;
        else hi = mid;
    }
    double3 e = make_double3(0, 0, 0);
    if(lo < prevCount && prevKeys[lo].x == key.x && prevKeys[lo].y == key.y)
        e = prevAnchors[lo];
    anchors[idx] = _anchorProjectCap(e, tanBasis[idx], eps);
}

__global__ void _fric_anchor_carry_gd(const uint32_t* pairs_gd,
                                      const double3*  dense,
                                      double3*        anchors_gd,
                                      int             number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    anchors_gd[idx] = dense[pairs_gd[idx]];
}

__global__ void _fric_anchor_commit(const double3*                verts,
                                    const double3*                o_verts,
                                    const int4*                   pairs,
                                    const double2*                distCoord,
                                    const __GEIGEN__::Matrix3x2d* tanBasis,
                                    const double3*                anchors_in,
                                    double3*                      anchors_out,
                                    ulonglong2*                   keys_out,
                                    double                        eps,
                                    int                           number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4    MM       = pairs[idx];
    double3 relDX3D  = _fricRelDX3D(verts, o_verts, MM, distCoord[idx]);
    double3 e        = __GEIGEN__::__add(relDX3D, anchors_in[idx]);
    anchors_out[idx] = _anchorProjectCap(e, tanBasis[idx], eps);
    keys_out[idx]    = _fricPairKey(MM);
}

__global__ void _fric_anchor_commit_gd(const double3*  verts,
                                       const double3*  o_verts,
                                       const double3*  normal,
                                       const uint32_t* pairs_gd,
                                       const double3*  anchors_gd,
                                       double3*        dense,
                                       double          eps,
                                       int             number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    uint32_t g = pairs_gd[idx];
    double3  n = *normal;
    double3  e = __GEIGEN__::__add(
        __GEIGEN__::__minus(verts[g], o_verts[g]), anchors_gd[idx]);
    e = __GEIGEN__::__minus(
        e, __GEIGEN__::__s_vec_multiply(n, __GEIGEN__::__v_vec_dot(e, n)));
    double n2 = __GEIGEN__::__squaredNorm(e);
    if(n2 > eps * eps && n2 > 0.0)
        e = __GEIGEN__::__s_vec_multiply(e, eps / sqrt(n2));
    dense[g] = e;
}

void GIPC::clearFrictionAnchors()
{
    fric_prev_count = 0;
    if(fric_anchor_gd_dense && fric_gd_dense_cap > 0)
        CUDA_SAFE_CALL(cudaMemset(
            fric_anchor_gd_dense, 0, (size_t)fric_gd_dense_cap * sizeof(double3)));
}

void GIPC::carryFrictionAnchors()
{
    {
        // strict mode (signature: STIFF_SPMV_DET, set by the shell) keeps the
        // legacy friction by default: anchors shift friction energies onto
        // ulp-boundaries of the N-shape-dependent line-search energy sums and
        // break BATCH invariance (bisect: epsv-only green, anchor-only green,
        // combo flips a discrete accept decision at one frame -> butterfly).
        // Until those sums are made N-invariant, strict trades the anchor off;
        // STIFF_FRIC_ANCHOR=1 still forces it on explicitly.
        const char* e      = getenv("STIFF_FRIC_ANCHOR");
        const char* sd     = getenv("STIFF_SPMV_DET");
        bool        strict = (sd && atoi(sd) != 0);
        m_fric_anchor_on   = e ? (atoi(e) != 0) : (m_fric_anchor_cfg && !strict);
        static bool warned = false;
        if(!warned && strict && !e && m_fric_anchor_cfg)
        {
            printf("[fric-anchor] strict mode: friction_anchor suppressed for batch "
                   "invariance (STIFF_FRIC_ANCHOR=1 to force)\n");
            warned = true;
        }
    }
    double3* sym    = nullptr;
    double3* sym_gd = nullptr;
    if(m_fric_anchor_on)
    {
        int needBody = (int)h_cpNum_last[0];
        if(needBody > fric_anchor_cap)
        {
            // Growth must PRESERVE the carried set: dropping it wipes anchors at
            // N-dependent frames (pair counts grow on different schedules for
            // different env counts) and breaks batch invariance. Copy-grow.
            int         cap    = needBody * 2 + 1024;
            double3*    na     = nullptr;
            ulonglong2* nk     = nullptr;
            double3*    nap    = nullptr;
            CUDA_SAFE_CALL(cudaMalloc((void**)&na, (size_t)cap * sizeof(double3)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&nk, (size_t)cap * sizeof(ulonglong2)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&nap, (size_t)cap * sizeof(double3)));
            if(fric_prev_count > 0 && fric_key_prev && fric_anchor_prev)
            {
                CUDA_SAFE_CALL(cudaMemcpy(nk, fric_key_prev,
                                          (size_t)fric_prev_count * sizeof(ulonglong2),
                                          cudaMemcpyDeviceToDevice));
                CUDA_SAFE_CALL(cudaMemcpy(nap, fric_anchor_prev,
                                          (size_t)fric_prev_count * sizeof(double3),
                                          cudaMemcpyDeviceToDevice));
            }
            if(fric_anchor)      CUDA_SAFE_CALL(cudaFree(fric_anchor));
            if(fric_key_prev)    CUDA_SAFE_CALL(cudaFree(fric_key_prev));
            if(fric_anchor_prev) CUDA_SAFE_CALL(cudaFree(fric_anchor_prev));
            fric_anchor      = na;
            fric_key_prev    = nk;
            fric_anchor_prev = nap;
            fric_anchor_cap  = cap;
        }
        if((int)vertexNum > fric_gd_dense_cap)
        {
            if(fric_anchor_gd_dense) CUDA_SAFE_CALL(cudaFree(fric_anchor_gd_dense));
            if(fric_anchor_gd)       CUDA_SAFE_CALL(cudaFree(fric_anchor_gd));
            CUDA_SAFE_CALL(cudaMalloc((void**)&fric_anchor_gd_dense,
                                      (size_t)vertexNum * sizeof(double3)));
            CUDA_SAFE_CALL(cudaMemset(fric_anchor_gd_dense, 0,
                                      (size_t)vertexNum * sizeof(double3)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&fric_anchor_gd,
                                      (size_t)vertexNum * sizeof(double3)));
            fric_gd_dense_cap = (int)vertexNum;
        }
        const double eps = sqrt(fDhat) * IPC_dt;
        if(h_cpNum_last[0] > 0)
        {
            int bn = ((int)h_cpNum_last[0] + 255) / 256;
            _fric_anchor_carry<<<bn, 256>>>(_collisonPairs_lastH, tanBasis,
                                            fric_key_prev, fric_anchor_prev,
                                            fric_prev_count, fric_anchor, eps,
                                            (int)h_cpNum_last[0]);
        }
        if(h_gpNum_last > 0)
        {
            int bn = ((int)h_gpNum_last + 255) / 256;
            _fric_anchor_carry_gd<<<bn, 256>>>(_collisonPairs_lastH_gd,
                                               fric_anchor_gd_dense,
                                               fric_anchor_gd, (int)h_gpNum_last);
        }
        sym    = fric_anchor;
        sym_gd = fric_anchor_gd;
    }
    if((void*)sym != m_fric_sym_last)
    {
        CUDA_SAFE_CALL(gipc_to_symbol_cached(g_fric_anchor_d, &sym, sizeof(double3*)));
        m_fric_sym_last = (void*)sym;
    }
    if((void*)sym_gd != m_fric_sym_gd_last)
    {
        CUDA_SAFE_CALL(gipc_to_symbol_cached(g_fric_anchor_gd_d, &sym_gd, sizeof(double3*)));
        m_fric_sym_gd_last = (void*)sym_gd;
    }
}

void GIPC::commitFrictionAnchors(device_TetraData& TetMesh)
{
    if(!m_fric_anchor_on)
        return;
    const double eps = sqrt(fDhat) * IPC_dt;
    if(fric_anchor_gd_dense)
        CUDA_SAFE_CALL(cudaMemsetAsync(fric_anchor_gd_dense, 0,
                                       (size_t)fric_gd_dense_cap * sizeof(double3)));
    if(h_gpNum_last > 0 && fric_anchor_gd)
    {
        int bn = ((int)h_gpNum_last + 255) / 256;
        _fric_anchor_commit_gd<<<bn, 256>>>(TetMesh.vertexes, TetMesh.o_vertexes,
                                            _groundNormal, _collisonPairs_lastH_gd,
                                            fric_anchor_gd, fric_anchor_gd_dense,
                                            eps, (int)h_gpNum_last);
    }
    int n = (int)h_cpNum_last[0];
    if(n > 0 && fric_anchor)
    {
        int bn = (n + 255) / 256;
        // Direct-write into the carry-source buffers: no D2D copies.
        _fric_anchor_commit<<<bn, 256>>>(TetMesh.vertexes, TetMesh.o_vertexes,
                                         _collisonPairs_lastH, distCoord, tanBasis,
                                         fric_anchor, fric_anchor_prev,
                                         fric_key_prev, eps, n);
        // cub merge-sort with a persistent scratch buffer — no per-step
        // cudaMalloc/Free (thrust's default allocator syncs the device).
        size_t need = 0;
        cub::DeviceMergeSort::SortPairs(nullptr, need, fric_key_prev,
                                        fric_anchor_prev, n, _FricKeyLess());
        if(need > fric_sort_temp_bytes)
        {
            if(fric_sort_temp) CUDA_SAFE_CALL(cudaFree(fric_sort_temp));
            fric_sort_temp_bytes = need * 2;
            CUDA_SAFE_CALL(cudaMalloc(&fric_sort_temp, fric_sort_temp_bytes));
        }
        size_t bytes = fric_sort_temp_bytes;
        cub::DeviceMergeSort::SortPairs(fric_sort_temp, bytes, fric_key_prev,
                                        fric_anchor_prev, n, _FricKeyLess());
    }
    fric_prev_count = n;
}
// ======================== [fric-anchor end] ========================

void GIPC::buildFrictionSets()
{
    CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, 5 * sizeof(uint32_t)));
    int                numbers   = h_cpNum[0];
    if(getenv("STIFF_KSUM"))
    {
        cudaDeviceSynchronize();
        _dbg_ksum("prep_verts", _vertexes, (size_t)vertexNum * sizeof(double3));
    }
    const unsigned int threadNum = 256;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    if(numbers > 0)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(distCoord, 0, (size_t)h_cpNum[0] * sizeof(double2)));
        _calFrictionLastH_DistAndTan<<<blockNum, threadNum>>>(_vertexes,
                                                              _collisonPairs,
                                                              lambda_lastH_scalar,
                                                              distCoord,
                                                              tanBasis,
                                                              _collisonPairs_lastH,
                                                              dHat,
                                                              Kappa,
                                                              _cpNum,
                                                              h_cpNum[0],
                                                              m_pergroup_kappa ? m_kappa_group : nullptr,
                                                              m_pergroup_kappa ? m_d_p2g : nullptr);
    }
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    std::memcpy(h_cpNum_last, m_h_mailbox->cp_gp_buf, 5 * sizeof(uint32_t));
    if(getenv("STIFF_FRICTION_DBG"))
        printf("[fric-dbg] buildFrictionSets: h_cpNum[0]=%u -> h_cpNum_last[0]=%u (gp: %u -> later)\n",
               (unsigned)h_cpNum[0], (unsigned)h_cpNum_last[0], (unsigned)h_gpNum);
    numbers = h_gpNum;
    if(numbers > 0)
    {

        blockNum = (numbers + threadNum - 1) / threadNum;
        _calFrictionLastH_gd<<<blockNum, threadNum>>>(_vertexes,
                                                      _groundOffset,
                                                      _groundNormal,
                                                      _environment_collisionPair,
                                                      lambda_lastH_scalar_gd,
                                                      _collisonPairs_lastH_gd,
                                                      dHat,
                                                      Kappa,
                                                      h_gpNum,
                                                      m_pergroup_kappa ? m_kappa_group : nullptr,
                                                      m_pergroup_kappa ? m_d_p2g : nullptr);
    }
    h_gpNum_last = h_gpNum;
    carryFrictionAnchors();   // [fric-anchor] match prev-step anchors into new slots
}


void GIPC::GroundCollisionDetect()
{
    int numbers = surf_vertexNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _GroundCollisionDetect<<<blockNum, threadNum>>>(
        _vertexes, _surfVerts, _groundOffset, _groundNormal, _environment_collisionPair, _gpNum, dHat, numbers,
        _point_body_id, _ground_skip_body, _ground_body_count, _gdCollapse);
}

void GIPC::computeSoftConstraintGradientAndHessian(double3*     _gradient,
                                                   int          global_hessian_fem_offset,
                                                   int          triplet_offset_override,
                                                   cudaStream_t stream,
                                                   const int*   d_global_offset)
{
    int numbers = softNum;
    if(numbers < 1)
    {
        return;
    }
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    const int          trip_off  = (triplet_offset_override >= 0) ? triplet_offset_override
                                                                  : gipc_global_triplet.global_triplet_offset;
    _computeSoftConstraintGradientAndHessian<<<blockNum, threadNum, 0, stream>>>(
        _vertexes,
        targetVert,
        targetInd,
        _gradient,
        _gpNum,
        gipc_global_triplet.block_values(),
        gipc_global_triplet.block_row_indices(),
        gipc_global_triplet.block_col_indices(),
        softMotionRate,
        animation_fullRate,
        trip_off,
        global_hessian_fem_offset,
        m_d_stitch_paired_vertex,
        m_d_stitch_rest_offset,
        m_d_stitch_abd_body_id,
        reinterpret_cast<const __GEIGEN__::Vector12*>(m_d_abd_body_q),
        softNum,
        d_global_offset);
}

void GIPC::getTotalForce(double3* _gradient0, double3* _gradient1)
{

    int numbers = vertexNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _getTotalForce<<<blockNum, threadNum>>>(_gradient0, _gradient1, numbers);
}


void GIPC::computeGroundGradientAndHessian(double3* _gradient)
{
#ifndef USE_FRICTION
    CUDA_SAFE_CALL(cudaMemset(_gpNum, 0, sizeof(uint32_t)));
#endif
    int numbers = h_gpNum;
    if(numbers < 1)
    {
        return;
    }
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _computeGroundGradientAndHessian<<<blockNum, threadNum>>>(
        _vertexes,
        _groundOffset,
        _groundNormal,
        _environment_collisionPair,
        _gradient,
        _gpNum,
        gipc_global_triplet.block_values(),
        gipc_global_triplet.block_row_indices(),
        gipc_global_triplet.block_col_indices(),
        dHat,
        Kappa,
        gipc_global_triplet.global_triplet_offset,
        numbers,
        m_pergroup_kappa ? m_kappa_group : nullptr,
        m_pergroup_kappa ? m_d_p2g : nullptr);
}

void GIPC::computeCloseGroundVal()
{
    int numbers = h_gpNum;
    if(h_gpNum <= 0)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _computeGroundCloseVal<<<blockNum, threadNum>>>(_vertexes,
                                                    _groundOffset,
                                                    _groundNormal,
                                                    _environment_collisionPair,
                                                    dTol,
                                                    _closeConstraintID,
                                                    _closeConstraintVal,
                                                    _close_gpNum,
                                                    numbers);
    // The legacy close-contact Kappa-doubling strategy is intentionally
    // disabled: its raw restore destabilizes coupled ABD contact. Kappa is
    // initialized by the gradient-projection strategy each frame instead.
}

bool GIPC::checkCloseGroundVal()
{
    int numbers = h_close_gpNum;
    if(numbers < 1)
        return false;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    if(!m_close_change_flag)
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_close_change_flag, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemsetAsync(m_close_change_flag, 0, sizeof(int)));
    _checkGroundCloseVal<<<blockNum, threadNum>>>(
        _vertexes, _groundOffset, _groundNormal, m_close_change_flag, _closeConstraintID, _closeConstraintVal, numbers,
        m_pergroup_kappa ? m_d_close_grp : nullptr, m_pergroup_kappa ? m_d_p2g : nullptr);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], m_close_change_flag, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    return (m_h_mailbox->scalars_i[0] == 1);
}

double2 GIPC::minMaxGroundDist()
{
    //_reduct_minGroundDist << <blockNum, threadNum >> > (_vertexes, _groundOffset, _groundNormal, _isChange, _closeConstraintID, _closeConstraintVal, numbers);

    int numbers = h_gpNum;
    if(numbers < 1)
        return make_double2(1e32, 0);
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double2) * (threadNum >> 5);

    double2* _queue = reinterpret_cast<double2*>(ensure_reduce_scratch(numbers * 2));
    //CUDA_SAFE_CALL(cudaMemcpy(_tempMinMovement, _moveDir, number * sizeof(AABB), cudaMemcpyDeviceToDevice));
    _reduct_MGroundDist<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes, _groundOffset, _groundNormal, _environment_collisionPair, _queue, numbers);
    //_reduct_min_double3_to_double << <blockNum, threadNum, sharedMsize >> > (_moveDir, _tempMinMovement, numbers);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        _reduct_M_double2<<<blockNum, threadNum, sharedMsize>>>(_queue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->scalars_d, _queue, sizeof(double2), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    double2 minMaxValue = make_double2(m_h_mailbox->scalars_d[0], m_h_mailbox->scalars_d[1]);
    minMaxValue.x = 1.0 / minMaxValue.x;
    return minMaxValue;
}

void GIPC::computeGroundGradient(double3* _gradient,
                                 double   mKappa,
                                 bool     use_group_kappa,
                                 bool     apply_body_kappa)
{
    int numbers = h_gpNum;
    if(numbers < 1)
        return;
    if(apply_body_kappa)
        syncBodyKappaDesc();
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _computeGroundGradient<<<blockNum, threadNum>>>(_vertexes,
                                                    _groundOffset,
                                                    _groundNormal,
                                                    _environment_collisionPair,
                                                    _gradient,
                                                    _gpNum,
                                                    dHat,
                                                    mKappa,
                                                    numbers,
                                                    use_group_kappa && m_pergroup_kappa
                                                        ? m_kappa_group
                                                        : nullptr,
                                                    use_group_kappa && m_pergroup_kappa
                                                        ? m_d_p2g
                                                        : nullptr,
                                                    apply_body_kappa);
}

void GIPC::computeSoftConstraintGradient(double3* _gradient)
{
    int numbers = softNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    // offset
    _computeSoftConstraintGradient<<<blockNum, threadNum>>>(
        _vertexes, targetVert, targetInd, _gradient, softMotionRate, animation_fullRate,
        m_d_stitch_paired_vertex, m_d_stitch_rest_offset,
        m_d_stitch_abd_body_id,
        reinterpret_cast<const __GEIGEN__::Vector12*>(m_d_abd_body_q),
        softNum);
}

double* GIPC::ensure_reduce_scratch(int count)
{
    // ceil(count/default_threads) doubles are written by the first reduction pass.
    size_t need = (size_t)((count + default_threads - 1) / default_threads) + 1;
    if(need > m_reduce_cap)
    {
        if(m_reduce_scratch)
            CUDA_SAFE_CALL(cudaFree(m_reduce_scratch));
        m_reduce_cap = need + need / 2;  // 1.5x slack → no realloc churn after warmup
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_reduce_scratch, m_reduce_cap * sizeof(double)));
    }
    return m_reduce_scratch;
}

static void throwForInvalidCcdMask(int invalid, const char* context);

double GIPC::self_largestFeasibleStepSize(double slackness, double* mqueue, int numbers)
{
    if(m_skip_all_collision)
        return 1.0;
    //slackness = 0.9;
    //int numbers = h_cpNum[0];
    if(numbers < 1)
        return 1;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    //double* _minSteps;
    //CUDA_SAFE_CALL(cudaMalloc((void**)&_minSteps, numbers * sizeof(double)));
    //CUDA_SAFE_CALL(cudaMemcpy(_tempMinMovement, _moveDir, number * sizeof(AABB), cudaMemcpyDeviceToDevice));
    _reduct_min_selfAlpha_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes, _ccd_collisonPairs, _moveDir, mqueue, slackness, numbers,
        m_ccd_alpha_invalid, kCcdInvalidGlobalRefined);
    //_reduct_min_double3_to_double << <blockNum, threadNum, sharedMsize >> > (_moveDir, _tempMinMovement, numbers);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        _reduct_min_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_d[0], mqueue, sizeof(double), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], m_ccd_alpha_invalid, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    double minValue = m_h_mailbox->scalars_d[0];
    throwForInvalidCcdMask(m_h_mailbox->scalars_i[0], "self CCD reduction");
    if(!std::isfinite(minValue) || minValue <= 0.0 || minValue > 1.0)
        throw std::runtime_error("[StiffGIPC] invalid direct self-CCD alpha");
    return minValue;
}

double GIPC::cfl_largestSpeed(double* mqueue)
{
    int                numbers   = surf_vertexNum;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    /*double* _maxV;
    CUDA_SAFE_CALL(cudaMalloc((void**)&_maxV, numbers * sizeof(double)));*/
    //CUDA_SAFE_CALL(cudaMemcpy(_tempMinMovement, _moveDir, number * sizeof(AABB), cudaMemcpyDeviceToDevice));
    _reduct_max_cfl_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _moveDir, mqueue, _surfVerts, numbers);
    //_reduct_min_double3_to_double << <blockNum, threadNum, sharedMsize >> > (_moveDir, _tempMinMovement, numbers);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        _reduct_max_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_d[0], mqueue, sizeof(double), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    double minValue = m_h_mailbox->scalars_d[0];
    //CUDA_SAFE_CALL(cudaFree(_maxV));
    return minValue;
}

// [v0.9.5] Single-pass fused dot(A,B) + sqnorm(A) reduction for initKappa (eliminates
// two separate reduction passes and two blocking cudaMemcpy_ptds calls per frame).
__global__ void _reduct_kappa_dot_sqn_k(const double3* __restrict__ A,
                                        const double3* __restrict__ B,
                                        double* __restrict__        out2,
                                        int                         n)
{
    double dot = 0.0;
    double sqn = 0.0;
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        const double3 a = A[i];
        const double3 b = B[i];
        dot += a.x * b.x + a.y * b.y + a.z * b.z;
        sqn += a.x * a.x + a.y * a.y + a.z * a.z;
    }
    for(int off = 16; off > 0; off >>= 1)
    {
        dot += __shfl_down_sync(0xffffffffu, dot, off);
        sqn += __shfl_down_sync(0xffffffffu, sqn, off);
    }
    __shared__ double s_dot[8];
    __shared__ double s_sqn[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if(lane == 0)
    {
        s_dot[wid] = dot;
        s_sqn[wid] = sqn;
    }
    __syncthreads();
    if(wid == 0)
    {
        const int nwarps = (blockDim.x + 31) >> 5;
        dot = (lane < nwarps) ? s_dot[lane] : 0.0;
        sqn = (lane < nwarps) ? s_sqn[lane] : 0.0;
        for(int off = 16; off > 0; off >>= 1)
        {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
            sqn += __shfl_down_sync(0xffffffffu, sqn, off);
        }
        if(lane == 0)
        {
            atomicAdd(&out2[0], dot);
            atomicAdd(&out2[1], sqn);
        }
    }
}

double reduction2Kappa(int type, const double3* A, const double3* B, double* _queue, int vertexNum)
{
    int                numbers   = vertexNum;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    /*double* _queue;
    CUDA_SAFE_CALL(cudaMalloc((void**)&_queue, numbers * sizeof(double)));*/
    if(type == 0)
    {
        //CUDA_SAFE_CALL(cudaMemcpy(_tempMinMovement, _moveDir, number * sizeof(AABB), cudaMemcpyDeviceToDevice));
        _reduct_double3Dot_to_double<<<blockNum, threadNum, sharedMsize>>>(A, B, _queue, numbers);
    }
    else if(type == 1)
    {
        _reduct_double3Sqn_to_double<<<blockNum, threadNum, sharedMsize>>>(A, _queue, numbers);
    }
    //_reduct_min_double3_to_double << <blockNum, threadNum, sharedMsize >> > (_moveDir, _tempMinMovement, numbers);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        __add_reduction<<<blockNum, threadNum, sharedMsize>>>(_queue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    double dotValue;
    cudaMemcpy(&dotValue, _queue, sizeof(double), cudaMemcpyDeviceToHost);
    //CUDA_SAFE_CALL(cudaFree(_queue));
    return dotValue;
}

double GIPC::ground_largestFeasibleStepSize(double slackness, double* mqueue)
{
    if(m_skip_all_collision)
        return 1.0;

    int numbers = surf_vertexNum;
    if(numbers < 1)
        return 1;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);
    CUDA_SAFE_CALL(cudaMemsetAsync(m_ccd_alpha_invalid, 0, sizeof(int)));

    //double* _minSteps;
    //CUDA_SAFE_CALL(cudaMalloc((void**)&_minSteps, numbers * sizeof(double)));

    //if (h_cpNum[0] > 0) {
    //    double3* mvd = new double3[vertexNum];
    //    cudaMemcpy(mvd, _moveDir, sizeof(double3) * vertexNum, cudaMemcpyDeviceToHost);
    //    for (int i = 0;i < vertexNum;i++) {
    //        printf("%f  %f  %f\n", mvd[i].x, mvd[i].y, mvd[i].z);
    //    }
    //    delete[] mvd;
    //}
    _reduct_min_groundAlpha_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes, _surfVerts, _groundOffset, _groundNormal, _moveDir, mqueue, slackness, numbers,
        _point_body_id, _ground_skip_body, _ground_body_count, m_ccd_alpha_invalid);


    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        _reduct_min_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_d[0], mqueue, sizeof(double), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], m_ccd_alpha_invalid, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    double minValue = m_h_mailbox->scalars_d[0];
    throwForInvalidCcdMask(m_h_mailbox->scalars_i[0], "ground CCD reduction");
    if(!std::isfinite(minValue) || minValue <= 0.0 || minValue > 1.0)
        throw std::runtime_error("[StiffGIPC] invalid direct ground-CCD alpha");
    return minValue;
}

// ②-D2H batched variants for the two CCD reductions that fire back-to-back
// at the top of each line search. Each writes a direct feasible alpha via D2D;
// the caller takes MIN without reciprocal conversion.

void GIPC::ground_largestFeasibleStepSize_DeviceOut(double slackness, double* mqueue, double* out_slot)
{
    int numbers = surf_vertexNum;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    _reduct_min_groundAlpha_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes, _surfVerts, _groundOffset, _groundNormal, _moveDir, mqueue, slackness, numbers,
        _point_body_id, _ground_skip_body, _ground_body_count, m_ccd_alpha_invalid);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;
    while(numbers > 1)
    {
        _reduct_min_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(out_slot, mqueue, sizeof(double), cudaMemcpyDeviceToDevice));
}

void GIPC::self_largestFeasibleStepSize_DeviceOut(double slackness, double* mqueue, int numbers, double* out_slot)
{
    static const bool s_no_fast_toi = [] {
        const char* e = getenv("STIFF_NO_FAST_TOI");
        return e && e[0] && e[0] != '0';
    }();
    if(!s_no_fast_toi)
    {
        _set_double_scalar_k<<<1, 1>>>(out_slot, 1.0);
        const unsigned int threadNum = 128;
        const int          blockNum  = (numbers + (int)threadNum - 1) / (int)threadNum;
        // Narrow pass contains active DCD pairs (d_0 <= sqrt(dHat)); a swept-AABB
        // axis gap > (1 - slackness) * sqrt(dHat) proves d(t) > eta * d_0 on [0, 1].
        const double narrow_sep_thresh = (1.0 - slackness) * sqrt(dHat) * (1.0 + 1e-6);
        _reduct_min_selfAlpha_fast_k<<<blockNum, threadNum>>>(
            _vertexes, _dcd_ccd_snapshot, _moveDir, out_slot, slackness, numbers,
            m_ccd_alpha_invalid, kCcdInvalidGlobalNarrow,
            nullptr, dHat, narrow_sep_thresh);
        return;
    }
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    _reduct_min_selfAlpha_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes, _dcd_ccd_snapshot /* [narrow-self snapshot] DCD-time mirror, immune to buildFullCP clobbering */, _moveDir, mqueue, slackness, numbers,
        m_ccd_alpha_invalid, kCcdInvalidGlobalNarrow);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;
    while(numbers > 1)
    {
        _reduct_min_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(out_slot, mqueue, sizeof(double), cudaMemcpyDeviceToDevice));
}

void GIPC::self_full_largestFeasibleStepSize_DeviceOut(double slackness,
                                                       double* mqueue,
                                                       int numbers,
                                                       double* out_slot)
{
    static const bool s_no_fast_toi = [] {
        const char* e = getenv("STIFF_NO_FAST_TOI");
        return e && e[0] && e[0] != '0';
    }();
    if(!s_no_fast_toi)
    {
        // m_ccd_alpha_slots[4] is already initialized to 1.0 inside _ccd_initial_alpha_combine.
        const unsigned int threadNum = 128;
        const int          blockNum  = (numbers + (int)threadNum - 1) / (int)threadNum;
        _reduct_min_selfAlpha_fast_k<<<blockNum, threadNum>>>(
            _vertexes, _ccd_collisonPairs, _moveDir, out_slot, slackness, numbers,
            m_ccd_refined_invalid, kCcdRawInvalid,
            m_ccd_alpha_slots, dHat, 0.0);
        return;
    }
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    const unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    // Refined candidates are provisional: record their raw status separately.
    // The final device gate promotes it only if refinement is actually consumed.
    _reduct_min_selfAlpha_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes,
        _ccd_collisonPairs,
        _moveDir,
        mqueue,
        slackness,
        numbers,
        m_ccd_refined_invalid,
        kCcdRawInvalid);
    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;
    while(numbers > 1)
    {
        _reduct_min_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        out_slot, mqueue, sizeof(double), cudaMemcpyDeviceToDevice));
}

void GIPC::cfl_largestSpeed_DeviceOut(double* mqueue, double* out_slot)
{
    int                numbers   = surf_vertexNum;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    const unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    _reduct_max_cfl_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _moveDir, mqueue, _surfVerts, numbers);
    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;
    while(numbers > 1)
    {
        _reduct_max_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        out_slot, mqueue, sizeof(double), cudaMemcpyDeviceToDevice));
}

__global__ void _ccd_initial_alpha_combine(double* slots,
                                           int have_ground,
                                           int have_self,
                                           int* invalid)
{
    const double ground = have_ground ? slots[0] : 1.0;
    const double self   = have_self ? slots[1] : 1.0;
    slots[0] = ground;
    slots[1] = self;
    if(have_ground && (!isfinite(ground) || ground <= 0.0 || ground > 1.0))
        atomicOr(invalid, kCcdInvalidGlobalGround);
    if(have_self && (!isfinite(self) || self <= 0.0 || self > 1.0))
        atomicOr(invalid, kCcdInvalidGlobalNarrow);
    slots[2] = ground < self ? ground : self;
    slots[4] = 1.0;
}

__global__ void _ccd_final_alpha_combine(double* slots,
                                         int have_ccd_pairs,
                                         double d_hat,
                                         double ccd_size,
                                         int* invalid,
                                         const int* refined_invalid)
{
    const double temp_alpha = slots[2];
    double refined   = 1.0;
    double alpha_cfl = temp_alpha;
    double alpha     = temp_alpha;
    if(have_ccd_pairs)
    {
        const double max_speed = slots[3];
        refined  = slots[4];
        alpha_cfl = __dmul_rn(__ddiv_rn(__dsqrt_rn(d_hat), max_speed), 0.5);
        // Keep comparison semantics deliberate: a NaN alpha_cfl propagates to
        // alpha and is rejected by the single host validation below.
        alpha = temp_alpha < alpha_cfl ? temp_alpha : alpha_cfl;
        if(temp_alpha > __dmul_rn(2.0, alpha_cfl))
        {
            if((refined_invalid && (*refined_invalid & kCcdRawInvalid))
               || !isfinite(refined) || refined <= 0.0 || refined > 1.0)
                atomicOr(invalid, kCcdInvalidGlobalRefined);
            const double refined_scaled = __dmul_rn(refined, ccd_size);
            alpha = temp_alpha < refined_scaled ? temp_alpha : refined_scaled;
            alpha = alpha > alpha_cfl ? alpha : alpha_cfl;
        }
    }
    slots[4] = refined;
    slots[5] = alpha;
    slots[6] = alpha_cfl;
    slots[7] = static_cast<double>(*invalid & kCcdInvalidEffectiveMask);
}

// [outer-newton zero-bubble] Single-pass 0-ULP order-invariant post-PCG reduction kernels:
// Fuses {init flags/slots, max_move, surface CFL max_speed, ground_alpha} so all pre-CCD
// scalars return in ONE async D2H + ONE syncHostMailbox(), eliminating 12+ launches and
// 1-2 per-Newton host synchronizations.
__device__ __forceinline__ unsigned long long _nonneg_double_to_ull_nan(double v)
{
    if(isnan(v))
        return 0x7ff8000000000000ULL;  // canonical quiet +NaN (> +Inf > finite >= +0.0)
    if(!(v > 0.0))
        return 0ULL;                   // normalizes +0.0 / -0.0 to +0.0
    return static_cast<unsigned long long>(__double_as_longlong(v));
}

__global__ void _post_pcg_init_k(double* slots, int* invalid, int* refined_invalid, int n_ref_inv)
{
    const int tid = threadIdx.x;
    if(tid == 0)
    {
        slots[0] = 1.0;
        slots[1] = 1.0;
        slots[2] = 1.0;
        slots[3] = 0.0;
        slots[4] = 1.0;
        slots[5] = 1.0;
        slots[6] = 1.0;
        slots[7] = 0.0;
        slots[8] = 1.0;
        slots[9] = 0.0;
        if(invalid)
            *invalid = 0;
    }
    if(refined_invalid)
    {
        for(int i = tid; i < n_ref_inv; i += blockDim.x)
            refined_invalid[i] = 0;
    }
}

__global__ void _post_pcg_move_cfl_ground_k(const double3* __restrict__  move_dir,
                                            int                          vert_num,
                                            const double3* __restrict__  vertexes,
                                            const uint32_t* __restrict__ surf_verts,
                                            int                          surf_num,
                                            int                          do_ground,
                                            const double* __restrict__   g_offset,
                                            const double3* __restrict__  g_normal,
                                            double                       slackness,
                                            const int* __restrict__      point_body_id,
                                            const int* __restrict__      ground_skip_body,
                                            int                          ground_body_count,
                                            double*                      slots,
                                            int*                         ccd_alpha_invalid)
{
    const int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    unsigned long long ull_mv  = 0ULL;
    unsigned long long ull_spd = 0ULL;
    unsigned long long ull_ga  = 0x3ff0000000000000ULL;  // 1.0

    if(idx < vert_num)
    {
        const double3 m = move_dir[idx];
        const double  mv = _max_prop_nan(_max_prop_nan(fabs(m.x), fabs(m.y)), fabs(m.z));
        ull_mv           = _nonneg_double_to_ull_nan(mv);
    }

    if(idx < surf_num)
    {
        const int     svI = static_cast<int>(surf_verts[idx]);
        const double3 dsv = move_dir[svI];
        const double  spd = __GEIGEN__::__norm(dsv);
        ull_spd           = _nonneg_double_to_ull_nan(spd);

        if(do_ground)
        {
            bool skip = false;
            if(point_body_id && ground_skip_body && ground_body_count > 0)
            {
                const int bid = point_body_id[svI];
                if(bid >= 0 && bid < ground_body_count && ground_skip_body[bid])
                    skip = true;
            }
            if(!skip)
            {
                const double3 normal = *g_normal;
                const double  coef   = __GEIGEN__::__v_vec_dot(normal, dsv);
                double        ga     = 1.0;
                if(!isfinite(coef))
                {
                    if(ccd_alpha_invalid)
                        atomicOr(ccd_alpha_invalid, kCcdInvalidGlobalGround);
                    ga = 0.0;
                }
                else if(coef > 0.0)
                {
                    const double dist = __GEIGEN__::__v_vec_dot(normal, vertexes[svI]) - (*g_offset);
                    if(!isfinite(dist) || dist <= 0.0)
                    {
                        if(ccd_alpha_invalid)
                            atomicOr(ccd_alpha_invalid, kCcdInvalidGlobalGround);
                        ga = 0.0;
                    }
                    else
                    {
                        const double cand = slackness * (dist / coef);
                        if(cand > 0.0)
                            ga = fmin(1.0, cand);
                        else
                        {
                            if(ccd_alpha_invalid)
                                atomicOr(ccd_alpha_invalid, kCcdInvalidGlobalGround);
                            ga = 0.0;
                        }
                    }
                }
                ull_ga = (ga <= 0.0) ? 0ULL : static_cast<unsigned long long>(__double_as_longlong(ga));
            }
        }
    }

#pragma unroll
    for(int off = 16; off > 0; off >>= 1)
    {
        const unsigned long long n_mv  = __shfl_down_sync(0xffffffffu, ull_mv, off);
        const unsigned long long n_spd = __shfl_down_sync(0xffffffffu, ull_spd, off);
        const unsigned long long n_ga  = __shfl_down_sync(0xffffffffu, ull_ga, off);
        if(n_mv > ull_mv)   ull_mv  = n_mv;
        if(n_spd > ull_spd) ull_spd = n_spd;
        if(n_ga < ull_ga)   ull_ga  = n_ga;
    }

    __shared__ unsigned long long sm_mv[8];
    __shared__ unsigned long long sm_spd[8];
    __shared__ unsigned long long sm_ga[8];
    if(lane == 0)
    {
        sm_mv[wid]  = ull_mv;
        sm_spd[wid] = ull_spd;
        sm_ga[wid]  = ull_ga;
    }
    __syncthreads();

    if(wid == 0)
    {
        unsigned long long b_mv  = (lane < 8) ? sm_mv[lane]  : 0ULL;
        unsigned long long b_spd = (lane < 8) ? sm_spd[lane] : 0ULL;
        unsigned long long b_ga  = (lane < 8) ? sm_ga[lane]  : 0x3ff0000000000000ULL;
#pragma unroll
        for(int off = 4; off > 0; off >>= 1)
        {
            const unsigned long long n_mv  = __shfl_down_sync(0xffffffffu, b_mv, off);
            const unsigned long long n_spd = __shfl_down_sync(0xffffffffu, b_spd, off);
            const unsigned long long n_ga  = __shfl_down_sync(0xffffffffu, b_ga, off);
            if(n_mv > b_mv)   b_mv  = n_mv;
            if(n_spd > b_spd) b_spd = n_spd;
            if(n_ga < b_ga)   b_ga  = n_ga;
        }
        if(lane == 0)
        {
            unsigned long long* ull_slots = reinterpret_cast<unsigned long long*>(slots);
            if(b_mv > 0ULL)
                atomicMax(ull_slots + 9, b_mv);
            if(b_spd > 0ULL)
                atomicMax(ull_slots + 3, b_spd);
            if(do_ground && b_ga < 0x3ff0000000000000ULL)
                atomicMin(ull_slots + 0, b_ga);
        }
    }
}

__global__ void _post_pcg_pack_initial_k(double* slots,
                                         int     have_ground,
                                         int     have_self,
                                         int*    invalid,
                                         double* squeue0)
{
    const double ground = have_ground ? slots[0] : 1.0;
    const double self   = have_self ? slots[1] : 1.0;
    slots[0]            = ground;
    slots[1]            = self;
    if(have_ground && (!isfinite(ground) || ground <= 0.0 || ground > 1.0))
        atomicOr(invalid, kCcdInvalidGlobalGround);
    if(have_self && (!isfinite(self) || self <= 0.0 || self > 1.0))
        atomicOr(invalid, kCcdInvalidGlobalNarrow);
    const double ta = (ground < self) ? ground : self;
    slots[2]        = ta;
    slots[4]        = 1.0;
    slots[5]        = ta;
    slots[6]        = ta;
    slots[7]        = static_cast<double>((*invalid) & kCcdInvalidEffectiveMask);
    if(squeue0)
        *squeue0 = slots[9];
}


double GIPC::InjectiveStepSize(double slackness, double errorRate, double* mqueue, uint4* tets)
{

    int numbers = tetrahedraNum;
    if(numbers < 1)
        return 1;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    _reduct_min_InjectiveTimeStep_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes, tets, _moveDir, mqueue, slackness, errorRate, numbers);


    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        _reduct_max_double<<<blockNum, threadNum, sharedMsize>>>(mqueue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_d[0], mqueue, sizeof(double), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    double minValue = m_h_mailbox->scalars_d[0];
    //printf("Injective Time step:   %f\n", 1.0 / minValue);
    //if (1.0 / minValue < 1) {
    //    system("pause");
    //}
    //CUDA_SAFE_CALL(cudaFree(_minSteps));
    return 1.0 / minValue;
}

void GIPC::buildCP()
{
    buildCP_core(false, nullptr);
}

void GIPC::buildCP_core(bool check_ground_trial, int* out_ground_trial_status)
{
    if(out_ground_trial_status) *out_ground_trial_status = 0;
    if(m_skip_all_collision)
    {
        memset(h_cpNum, 0, sizeof(h_cpNum));
        h_gpNum = 0;
        return;
    }

    // [env-det] EE detection settings + env-local vertex map MUST be set BEFORE the per-env branch,
    // else the per-env path (which returns early) runs the EE dedup with GLOBAL edge indices (not
    // env-local) → cross-env asymmetric. Idempotent; the merged path below re-runs harmlessly.
    set_ee_nodedup(getenv("STIFF_EE_NODEDUP") ? 1 : 0);
    set_ee_detgate(getenv("STIFF_EE_DETGATE") ? 1 : 0);
    set_bvh_envpart((getenv("STIFF_BVH_ENVPART") || getenv("STIFF_BVH_ENVDET")) ? 1 : 0);
    set_bvh_audit((getenv("STIFF_STACK_DIAG") || getenv("STIFF_AUDIT_BVH")) ? 1 : 0);  // [audit-gate] per-pop depth probe + leaf counters, diag only
    if(const char* t = getenv("STIFF_AUDIT_BVH_TAIL"))  // [audit A3 tail] per-thread record threshold (pushes)
        set_bvh_tail_thr((unsigned int)atoi(t));
    // [perenv-par] per-vertex cross-env skip at self-collision emission (robust where BVH env-part is
    // bypassed by env-MIXED co-located nodes). Gated STIFF_DECOUPLE_THRESH; null = off (legacy path).
    set_self_p2g((getenv("STIFF_DECOUPLE_THRESH") && m_d_p2g) ? m_d_p2g : nullptr);
    set_ee_canon(getenv("STIFF_EE_CANON") ? 1 : 0);
    set_ee_nomollify(getenv("STIFF_EE_NOMOLLIFY") ? 1 : 0);
    if(getenv("STIFF_EE_CANON") && m_d_p2g && !m_vloc_built)
    {
        std::vector<int> hp(vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(hp.data(), m_d_p2g, (size_t)vertexNum*sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> vloc(vertexNum, 0); std::vector<int> ec;
        for(int v=0; v<vertexNum; v++){ int g=hp[v]; if(g<0) continue; if(g>=(int)ec.size()) ec.resize(g+1,0); vloc[v]=ec[g]++; }
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_vloc, (size_t)vertexNum*sizeof(int)));
        CUDA_SAFE_CALL(cudaMemcpy(m_d_vloc, vloc.data(), (size_t)vertexNum*sizeof(int), cudaMemcpyHostToDevice));
        set_ee_vloc(m_d_vloc); m_vloc_built = true;
    }

    // [multi-env P2] per-env BVH path: build each env's tree on LOCAL verts + detect, looped.
    if(m_perenv_bvh && m_d_p2g)
    {
        if(m_perenv_bvh_groups == 0)
            buildPerEnvBVHIndex(m_active_group_count, m_d_p2g);
        buildBVH_and_CP_perenv(dHat);
        if(check_ground_trial && out_ground_trial_status)
            *out_ground_trial_status = groundTrialStatus(nullptr, 0);
        return;
    }

    if(!m_aux_stream)
        CUDA_SAFE_CALL(cudaStreamCreate(&m_aux_stream));
    if(!m_aux_reset_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(
            &m_aux_reset_event, cudaEventDisableTiming));
    if(!m_aux_done_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(
            &m_aux_done_event, cudaEventDisableTiming));

    // Memsets on default stream. Use an event so aux stream observes them
    // before its kernel reads/atomicAdds _cpNum.
    CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, 5 * sizeof(uint32_t), 0));
    CUDA_SAFE_CALL(cudaMemsetAsync(_gpNum, 0, sizeof(uint32_t), 0));
    CUDA_SAFE_CALL(cudaMemsetAsync(_gdCollapse, 0, sizeof(int), 0));  // [d-floor fail-fast] reset per detection
    CUDA_SAFE_CALL(cudaEventRecord(m_aux_reset_event, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaStreamWaitEvent(m_aux_stream, m_aux_reset_event, 0));

    // bvh_f on default stream, bvh_e on aux stream -> overlap.
    // Both atomicAdd into _cpNum & _collisionPair; CUDA atomics handle
    // cross-stream contention correctly. Pair-set order doesn't matter
    // to consumers (they iterate 0..h_cpNum[0]).
    // [xenv pin] isolate the two detection passes to localize the asymmetry:
    //   STIFF_SKIP_F=1 → only edge-edge (tests EE ownership obj_idx<self_eid)
    //   STIFF_SKIP_E=1 → only point-triangle (tests Morton/candidate; PT has no index dedup)
    set_ee_nodedup(getenv("STIFF_EE_NODEDUP") ? 1 : 0);
    set_ee_detgate(getenv("STIFF_EE_DETGATE") ? 1 : 0);
    set_bvh_envpart((getenv("STIFF_BVH_ENVPART") || getenv("STIFF_BVH_ENVDET")) ? 1 : 0);  // [env-part B]
    // [perenv-par] per-vertex cross-env skip at self-collision emission (see note above). null = off.
    set_self_p2g((getenv("STIFF_DECOUPLE_THRESH") && m_d_p2g) ? m_d_p2g : nullptr);
    set_ee_canon(getenv("STIFF_EE_CANON") ? 1 : 0);
    set_ee_nomollify(getenv("STIFF_EE_NOMOLLIFY") ? 1 : 0);
    { static int _tc = 0; set_ee_trace((getenv("STIFF_EE_TRACE") && _tc++ == 0) ? 1 : 0); }  // first buildCP (iter0) only
    set_ee_tgt(getenv("STIFF_BAR_TGT0")?atoi(getenv("STIFF_BAR_TGT0")):-1, getenv("STIFF_BAR_TGT1")?atoi(getenv("STIFF_BAR_TGT1")):-1);
    // [env-det] build the global→env-local vertex id map once (canon total-order tie-break).
    if(getenv("STIFF_EE_CANON") && m_d_p2g && !m_vloc_built)
    {
        std::vector<int> hp(vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(hp.data(), m_d_p2g, (size_t)vertexNum*sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> vloc(vertexNum, 0); std::vector<int> ec;
        for(int v=0; v<vertexNum; v++){ int g=hp[v]; if(g<0) continue; if(g>=(int)ec.size()) ec.resize(g+1,0); vloc[v]=ec[g]++; }
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_vloc, (size_t)vertexNum*sizeof(int)));
        CUDA_SAFE_CALL(cudaMemcpy(m_d_vloc, vloc.data(), (size_t)vertexNum*sizeof(int), cudaMemcpyHostToDevice));
        set_ee_vloc(m_d_vloc); m_vloc_built = true;
    }
    if(getenv("STIFF_STACK_DIAG")) reset_max_stack();
    // [env-det dump] one-shot dump of the edge BVH Morton hashes + edges to verify env0/env1 trees
    // are byte-identical modulo the env bit. STIFF_MCDUMP.
    { static int _mdc=0;
      if(getenv("STIFF_MCDUMP") && _mdc++==1){   // fire on 2nd buildCP (frame-0 pre-solve, still mirror)
        int nE=(int)bvh_e.edge_number;
        std::vector<uint64_t> hm(nE); std::vector<uint2> he(nE);
        CUDA_SAFE_CALL(cudaMemcpy(hm.data(), bvh_e._MChash, (size_t)nE*sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(he.data(), bvh_e._edges, (size_t)nE*sizeof(uint2), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> hi(nE);
        CUDA_SAFE_CALL(cudaMemcpy(hi.data(), bvh_e._indices, (size_t)nE*sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE*f=fopen("/tmp/xd_mch.bin","wb"); fwrite(hm.data(),sizeof(uint64_t),nE,f); fclose(f);
        f=fopen("/tmp/xd_edges2.bin","wb"); fwrite(he.data(),sizeof(uint2),nE,f); fclose(f);
        f=fopen("/tmp/xd_idx.bin","wb"); fwrite(hi.data(),sizeof(uint32_t),nE,f); fclose(f);
        printf("[mcdump] dumped %d edge MChash + edges + indices\n", nE); } }
    if(!getenv("STIFF_SKIP_F")) bvh_f.SelfCollitionDetect(dHat);
    if(!getenv("STIFF_SKIP_E")) bvh_e.SelfCollitionDetect(dHat, m_aux_stream);
    if(getenv("STIFF_STACK_DIAG")) { CUDA_SAFE_CALL(cudaDeviceSynchronize());
        static int _sd=0; if(_sd++<3) printf("[stack] max traversal depth = %d (cap 2048)\n", get_max_stack()); }
    GroundCollisionDetect();
    const bool do_gt_fused = check_ground_trial && surf_vertexNum > 0 && m_ground_trial_invalid;
    if(do_gt_fused)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(m_ground_trial_invalid, 0, sizeof(int), cudaStreamPerThread));
        const int gt_threads = 256;
        _markGroundTrialInvalid<<<(surf_vertexNum + gt_threads - 1) / gt_threads, gt_threads>>>(
            _vertexes, _surfVerts, _groundOffset, _groundNormal,
            _point_body_id, _ground_skip_body, _ground_body_count,
            nullptr, nullptr, m_ground_trial_invalid, 0, surf_vertexNum);
    }
    // Join the auxiliary detector back into PTDS without blocking the host.
    // The following count D2H batches _cpNum[0:5]+_gpNum[5], _gdCollapse, and
    // optional m_ground_trial_invalid into ONE single host sync.
    CUDA_SAFE_CALL(cudaEventRecord(m_aux_done_event, m_aux_stream));
    CUDA_SAFE_CALL(cudaStreamWaitEvent(
        cudaStreamPerThread, m_aux_done_event, 0));

    int gd_collapse_val = 0;
    int gt_status_val   = 0;
    {
        ensureHostMailbox();
        CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        if(_gdCollapse)
            CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], _gdCollapse, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        if(do_gt_fused)
            CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[1], m_ground_trial_invalid, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        syncHostMailbox();
        memcpy(h_cpNum, m_h_mailbox->cp_gp_buf, 5 * sizeof(uint32_t));
        h_gpNum         = m_h_mailbox->cp_gp_buf[5];
        gd_collapse_val = _gdCollapse ? m_h_mailbox->scalars_i[0] : 0;
        gt_status_val   = do_gt_fused ? m_h_mailbox->scalars_i[1] : 0;
    }
    if(do_gt_fused && gt_status_val != 0)
    {
        if(out_ground_trial_status) *out_ground_trial_status = gt_status_val;
        return;  // Caller (lineSearch) will backtrack alpha *= 0.5
    }

    // Overflow → grow DCD pair buffers + redo detection (BVH unchanged, no pairs
    // lost; emits were redirected to the trash slot so nothing was corrupted).
    while((int)h_cpNum[0] > MAX_COLLITION_PAIRS_NUM)
    {
        int newcap = (int)(h_cpNum[0] + h_cpNum[0] / 2) + 1;
        printf("[DCD-grow] h_cpNum=%u > cap=%d -> grow to %d, redo detection\n",
               h_cpNum[0], MAX_COLLITION_PAIRS_NUM, newcap);
        CUDA_SAFE_CALL(cudaFree(_collisonPairs));
        CUDA_SAFE_CALL(cudaFree(_MatIndex));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_collisonPairs, ((size_t)newcap + 1) * sizeof(int4)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_MatIndex,      ((size_t)newcap + 1) * sizeof(int)));
        MAX_COLLITION_PAIRS_NUM = newcap;
        // [mirror-cap sync] the DCD detect kernels write a CCD-mirror copy of
        // every DCD pair into _ccd_collisonPairs at the SAME slot index. If the
        // dynamically grown DCD cap exceeds the CCD buffer cap, those mirror
        // writes (and the narrow-self snapshot taken from them) run past the
        // CCD allocation. Grow the CCD buffer in lockstep.
        if(MAX_COLLITION_PAIRS_NUM > MAX_CCD_COLLITION_PAIRS_NUM)
        {
            CUDA_SAFE_CALL(cudaFree(_ccd_collisonPairs));
            CUDA_SAFE_CALL(cudaMalloc((void**)&_ccd_collisonPairs,
                                      ((size_t)newcap + 1) * sizeof(int4)));
            if(m_ccd_ee_obj_idx) CUDA_SAFE_CALL(cudaFree(m_ccd_ee_obj_idx));
            CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_ee_obj_idx,
                                      ((size_t)newcap + 1) * sizeof(uint32_t)));
            MAX_CCD_COLLITION_PAIRS_NUM = newcap;
            bvh_f._ccd_collisionPair = bvh_e._ccd_collisionPair = _ccd_collisonPairs;
            bvh_e._ccd_ee_obj_idx    = m_ccd_ee_obj_idx;
        }
        bvh_f._collisionPair = bvh_e._collisionPair = _collisonPairs;
        bvh_f._MatIndex      = bvh_e._MatIndex      = _MatIndex;
        set_emit_caps(MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM);
        CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, 5 * sizeof(uint32_t), 0));
        CUDA_SAFE_CALL(cudaMemsetAsync(_gpNum, 0, sizeof(uint32_t), 0));
        CUDA_SAFE_CALL(cudaMemsetAsync(_gdCollapse, 0, sizeof(int), 0));  // [d-floor fail-fast] reset per detection
        // Preserve the v0.8.4.2 grow-redo ordering, using the same persistent
        // PTDS↔aux event pair as the first pass.
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_reset_event, cudaStreamPerThread));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_aux_stream, m_aux_reset_event, 0));
        bvh_f.SelfCollitionDetect(dHat);
        bvh_e.SelfCollitionDetect(dHat, m_aux_stream);
        GroundCollisionDetect();
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_done_event, m_aux_stream));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(
            cudaStreamPerThread, m_aux_done_event, 0));
        {
            ensureHostMailbox();
            CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            if(_gdCollapse)
                CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], _gdCollapse, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            syncHostMailbox();
            memcpy(h_cpNum, m_h_mailbox->cp_gp_buf, 5 * sizeof(uint32_t));
            h_gpNum         = m_h_mailbox->cp_gp_buf[5];
            gd_collapse_val = _gdCollapse ? m_h_mailbox->scalars_i[0] : 0;
        }
    }

    snapshotDcdCcdPairs();   // [narrow-self snapshot] before buildFullCP clobbers the mirror
    if(h_gpNum > 0 && gd_collapse_val < 0)
        throwIfGroundDistanceInvalid();
}

// [narrow-self snapshot] copy the DCD-time CCD mirror (first h_cpNum[0] slots of
// _ccd_collisonPairs, written by the DCD detect kernels at the same atomic slot
// as _collisionPair) into a dedicated immutable buffer. See GIPC.cuh for why.
void GIPC::snapshotDcdCcdPairs()
{
    m_dcd_snap_count = h_cpNum[0];
    if(m_dcd_snap_count == 0)
        return;
    if((int)m_dcd_snap_count > m_dcd_snap_cap)
    {
        if(_dcd_ccd_snapshot) CUDA_SAFE_CALL(cudaFree(_dcd_ccd_snapshot));
        m_dcd_snap_cap = (int)(m_dcd_snap_count + m_dcd_snap_count / 2) + 1;
        CUDA_SAFE_CALL(cudaMalloc((void**)&_dcd_ccd_snapshot,
                                  (size_t)m_dcd_snap_cap * sizeof(int4)));
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(_dcd_ccd_snapshot, _ccd_collisonPairs,
                                   (size_t)m_dcd_snap_count * sizeof(int4),
                                   cudaMemcpyDeviceToDevice, 0));
}

void GIPC::snapshotCcdSuperset(double max_alpha, double skin)
{
    m_ls_superset_count     = h_ccd_cpNum;
    m_ls_superset_max_alpha = max_alpha;
    m_ls_superset_skin      = skin;
    m_ls_superset_drift     = 0.0;
    m_ls_superset_valid     = true;
    m_ls_superset_reused    = false;
    if(m_ls_superset_count == 0)
        return;
    if((int)m_ls_superset_count > m_ls_superset_cap)
    {
        if(m_ls_superset_pairs)   CUDA_SAFE_CALL(cudaFree(m_ls_superset_pairs));
        if(m_ls_superset_obj_idx) CUDA_SAFE_CALL(cudaFree(m_ls_superset_obj_idx));
        m_ls_superset_cap = (int)(m_ls_superset_count + m_ls_superset_count / 2) + 64;
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_ls_superset_pairs,
                                  (size_t)m_ls_superset_cap * sizeof(int4)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_ls_superset_obj_idx,
                                  (size_t)m_ls_superset_cap * sizeof(uint32_t)));
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(m_ls_superset_pairs, _ccd_collisonPairs,
                                   (size_t)m_ls_superset_count * sizeof(int4),
                                   cudaMemcpyDeviceToDevice, 0));
    if(m_ccd_ee_obj_idx)
    {
        CUDA_SAFE_CALL(cudaMemcpyAsync(m_ls_superset_obj_idx, m_ccd_ee_obj_idx,
                                       (size_t)m_ls_superset_count * sizeof(uint32_t),
                                       cudaMemcpyDeviceToDevice, 0));
    }
}

__global__ void _addEnvOffset(double3* out, const double3* v, const double3* off, int n);

void GIPC::filterCPFromSuperset()
{
    filterCPFromSuperset_core(false, nullptr);
}

void GIPC::filterCPFromSuperset_core(bool check_ground_trial, int* out_ground_trial_status)
{
    if(out_ground_trial_status) *out_ground_trial_status = 0;
    if(m_skip_all_collision)
    {
        memset(h_cpNum, 0, sizeof(h_cpNum));
        h_gpNum = 0;
        return;
    }

    set_ee_nodedup(getenv("STIFF_EE_NODEDUP") ? 1 : 0);
    set_ee_detgate(getenv("STIFF_EE_DETGATE") ? 1 : 0);
    set_ee_canon(getenv("STIFF_EE_CANON") ? 1 : 0);
    set_ee_nomollify(getenv("STIFF_EE_NOMOLLIFY") ? 1 : 0);

    const double3* eval_verts = _vertexes;
    if(m_has_env_offset)
    {
        int bs = 256, gs = ((int)vertexNum + bs - 1) / bs;
        _addEnvOffset<<<gs, bs>>>(d_bvh_vertexes, _vertexes, d_env_offset, vertexNum);
        eval_verts = d_bvh_vertexes;
    }
    const int nE        = bvh_e.active_leaf_count();
    const bool skip_self = (getenv("STIFF_SKIP_F") != nullptr || getenv("STIFF_SKIP_E") != nullptr);
    if(skip_self)
    {
        buildBVH();
        buildCP_core(check_ground_trial, out_ground_trial_status);
        return;
    }

    CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, 6 * sizeof(uint32_t), 0));
    CUDA_SAFE_CALL(cudaMemsetAsync(_gdCollapse, 0, sizeof(int), 0));
    if(m_ls_superset_count > 0)
    {
        filterSupersetDCD(eval_verts,
                          _rest_vertexes,
                          m_ls_superset_pairs,
                          m_ls_superset_obj_idx,
                          (int)m_ls_superset_count,
                          dHat,
                          _cpNum,
                          _MatIndex,
                          _collisonPairs,
                          _ccd_collisonPairs,
                          nE,
                          0);
    }
    GroundCollisionDetect();
    const bool do_gt_fused = check_ground_trial && surf_vertexNum > 0 && m_ground_trial_invalid;
    if(do_gt_fused)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(m_ground_trial_invalid, 0, sizeof(int), cudaStreamPerThread));
        const int gt_threads = 256;
        _markGroundTrialInvalid<<<(surf_vertexNum + gt_threads - 1) / gt_threads, gt_threads>>>(
            _vertexes, _surfVerts, _groundOffset, _groundNormal,
            _point_body_id, _ground_skip_body, _ground_body_count,
            nullptr, nullptr, m_ground_trial_invalid, 0, surf_vertexNum);
    }

    int gd_collapse_val = 0;
    int gt_status_val   = 0;
    {
        ensureHostMailbox();
        CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        if(_gdCollapse)
            CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], _gdCollapse, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        if(do_gt_fused)
            CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[1], m_ground_trial_invalid, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        syncHostMailbox();
        memcpy(h_cpNum, m_h_mailbox->cp_gp_buf, 5 * sizeof(uint32_t));
        h_gpNum         = m_h_mailbox->cp_gp_buf[5];
        gd_collapse_val = _gdCollapse ? m_h_mailbox->scalars_i[0] : 0;
        gt_status_val   = do_gt_fused ? m_h_mailbox->scalars_i[1] : 0;
    }
    if(do_gt_fused && gt_status_val != 0)
    {
        if(out_ground_trial_status) *out_ground_trial_status = gt_status_val;
        return;
    }

    while((int)h_cpNum[0] > MAX_COLLITION_PAIRS_NUM)
    {
        int newcap = (int)(h_cpNum[0] + h_cpNum[0] / 2) + 1;
        printf("[DCD-superset-grow] h_cpNum=%u > cap=%d -> grow to %d, redo filter\n",
               h_cpNum[0], MAX_COLLITION_PAIRS_NUM, newcap);
        CUDA_SAFE_CALL(cudaFree(_collisonPairs));
        CUDA_SAFE_CALL(cudaFree(_MatIndex));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_collisonPairs, ((size_t)newcap + 1) * sizeof(int4)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_MatIndex,      ((size_t)newcap + 1) * sizeof(int)));
        MAX_COLLITION_PAIRS_NUM = newcap;
        if(MAX_COLLITION_PAIRS_NUM > MAX_CCD_COLLITION_PAIRS_NUM)
        {
            CUDA_SAFE_CALL(cudaFree(_ccd_collisonPairs));
            CUDA_SAFE_CALL(cudaMalloc((void**)&_ccd_collisonPairs,
                                      ((size_t)newcap + 1) * sizeof(int4)));
            if(m_ccd_ee_obj_idx) CUDA_SAFE_CALL(cudaFree(m_ccd_ee_obj_idx));
            CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_ee_obj_idx,
                                      ((size_t)newcap + 1) * sizeof(uint32_t)));
            MAX_CCD_COLLITION_PAIRS_NUM = newcap;
            bvh_f._ccd_collisionPair = bvh_e._ccd_collisionPair = _ccd_collisonPairs;
            bvh_e._ccd_ee_obj_idx    = m_ccd_ee_obj_idx;
        }
        bvh_f._collisionPair = bvh_e._collisionPair = _collisonPairs;
        bvh_f._MatIndex      = bvh_e._MatIndex      = _MatIndex;
        set_emit_caps(MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM);
        CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, 6 * sizeof(uint32_t), 0));
        CUDA_SAFE_CALL(cudaMemsetAsync(_gdCollapse, 0, sizeof(int), 0));
        if(m_ls_superset_count > 0)
        {
            filterSupersetDCD(eval_verts,
                              _rest_vertexes,
                              m_ls_superset_pairs,
                              m_ls_superset_obj_idx,
                              (int)m_ls_superset_count,
                              dHat,
                              _cpNum,
                              _MatIndex,
                              _collisonPairs,
                              _ccd_collisonPairs,
                              nE,
                              0);
        }
        GroundCollisionDetect();
        ensureHostMailbox();
        CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        if(_gdCollapse)
            CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], _gdCollapse, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        syncHostMailbox();
        memcpy(h_cpNum, m_h_mailbox->cp_gp_buf, 5 * sizeof(uint32_t));
        h_gpNum         = m_h_mailbox->cp_gp_buf[5];
        gd_collapse_val = _gdCollapse ? m_h_mailbox->scalars_i[0] : 0;
    }

    snapshotDcdCcdPairs();
    if(h_gpNum > 0 && gd_collapse_val < 0)
        throwIfGroundDistanceInvalid();
}

// IPC's invariant is ground distance d > 0, maintained by
// CCD + the log-barrier. Under pathological pressing the distance can collapse
// far below physical validity (observed: healthy um-scale equilibrium ->
// 1e-23 m within two frames), after which the barrier Hessian (~1/d^2) makes
// Newton escape O(d)/iteration -- the vertex is permanently pinned and the
// "solution" is garbage (verified identical at iter caps 200 and 600).
// The engine must not silently solve past a broken invariant: fail loudly.
// (The former `dist2==0 ? 1e-12` clamps that papered over the NaN symptom of
//  this state are removed for the same reason -- clamp-and-continue hides a
//  state the engine cannot actually handle.)
// Cost: the flag is set inside the detection kernel (free ride) and read back
// as 4 bytes here -- no reductions, no allocations in the hot path.
//
// A non-finite or non-positive distance is already outside the barrier domain
// and throws immediately. Every finite positive distance remains feasible;
// there is deliberately no absolute distance floor.
// [iron-law] Quarantine the env owning `vertex` (persistent freeze via
// m_env_quarantined + the solve loop's pin branch) and remove its bodies from
// ground detection AND ground-CCD alpha via the skip table — otherwise the CCD
// alpha fail-fast would fire on the same infeasible vertices one phase later
// and kill the process anyway. Returns true when the env was (or already is)
// quarantined; false when no per-env machinery is live (caller keeps its
// throw). Gates: m_d_p2g set (= at least one computeGradientAndHessian ran →
// NOT initial-state validation), host telemetry path + per-env alpha active
// (isolated/strict). merged mode has no isolation machinery → false.
bool GIPC::quarantineEnv(int env, int vertex, double distance)
{
    if(!(m_active_group_count > 1
         && (env_newton_iter_cap > 0 || getenv("STIFF_PERENV_TELEM"))
         && getenv("STIFF_PERENV_ALPHA")))
        return false;
    if(env < 0 || env >= kEnvAlphaSlots)
        return false;
    if(m_env_quarantined.empty())
        m_env_quarantined.assign(kEnvAlphaSlots, 0);
    if(!m_d_env_quarantined)
    {   // device mirror for the direction-zero kernel
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_env_quarantined, kEnvAlphaSlots * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemset(m_d_env_quarantined, 0, kEnvAlphaSlots * sizeof(int)));
    }
    if(!m_env_quarantined[env])
    {
        m_env_quarantined[env] = 1;
        const int one = 1;
        CUDA_SAFE_CALL(cudaMemcpy(m_d_env_quarantined + env, &one, sizeof(int),
                                  cudaMemcpyHostToDevice));
        int body = -1;
        if(vertex >= 0 && _point_body_id)
            CUDA_SAFE_CALL(cudaMemcpy(&body, _point_body_id + vertex, sizeof(int), cudaMemcpyDeviceToHost));
        if(vertex >= 0)
            fprintf(stderr,
                    "[per-env][QUARANTINE] env %d became ground-infeasible MID-RUN "
                    "(vertex=%d body=%d distance=%.6e): this env is frozen from now "
                    "on; healthy envs continue. (Initial-state violations still throw.)\n",
                    env, vertex, body, distance);
        else
            fprintf(stderr,
                    "[per-env][QUARANTINE] env %d produced a NON-FINITE Newton "
                    "direction MID-RUN: this env is frozen from now on (direction "
                    "zeroed each iteration); healthy envs continue.\n",
                    env);
        if(m_d_b2g && m_collision_body_count > 0)
        {
            if(!_ground_skip_body)
            {   // lazily allocate when no skip bodies were ever registered
                CUDA_SAFE_CALL(cudaMalloc((void**)&_ground_skip_body,
                                          m_collision_body_count * sizeof(int)));
                CUDA_SAFE_CALL(cudaMemset(_ground_skip_body, 0,
                                          m_collision_body_count * sizeof(int)));
                _ground_body_count  = m_collision_body_count;
                m_ground_skip_owned = true;
            }
            const int nb = _ground_body_count;
            if(nb > 0)
            {
                int bs = 128, gs = (nb + bs - 1) / bs;
                _mark_env_ground_skip<<<gs, bs>>>(_ground_skip_body, m_d_b2g, env, nb);
            }
        }
    }
    return true;
}

bool GIPC::quarantineEnvOfVertex(int vertex, double distance)
{
    if(!(m_d_p2g && vertex >= 0 && vertex < static_cast<int>(vertexNum)))
        return false;
    int env = -1;
    CUDA_SAFE_CALL(cudaMemcpy(&env, m_d_p2g + vertex, sizeof(int), cudaMemcpyDeviceToHost));
    return quarantineEnv(env, vertex, distance);
}

// [iron-law] Frame-start quarantine scan: runs BEFORE any CCD-alpha work of
// the new frame. Teleports/drives can make an env infeasible BETWEEN frames,
// and the collision build is carried over from the previous frame — without
// this probe the ground-CCD fail-fast fires before any detection sees the new
// state, bypassing the demotion. Flag-only probe → no pair-list side effects.
void GIPC::quarantineGroundInfeasibleAtFrameStart()
{
    if(getenv("STIFF_SKIP_GRND"))
        return;
    if(!(_gdCollapse && m_d_p2g && m_d_b2g && m_active_group_count > 1
         && (env_newton_iter_cap > 0 || getenv("STIFF_PERENV_TELEM"))
         && getenv("STIFF_PERENV_ALPHA")))
        return;
    const int n = static_cast<int>(surf_vertexNum);
    if(n < 1)
        return;
    const int bs = 256, gs = (n + bs - 1) / bs;
    for(int round = 0; round <= m_active_group_count; ++round)
    {   // one round per newly-quarantined env (atomicMin reports one winner)
        CUDA_SAFE_CALL(cudaMemset(_gdCollapse, 0, sizeof(int)));
        _probe_ground_infeasible<<<gs, bs>>>(_vertexes, _surfVerts, _groundOffset,
                                             _groundNormal, n, _point_body_id,
                                             _ground_skip_body, _ground_body_count,
                                             _gdCollapse);
        int collapsed = 0;
        { ensureHostMailbox(); CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], _gdCollapse, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread)); syncHostMailbox(); collapsed = m_h_mailbox->scalars_i[0]; }
        if(collapsed >= 0)
            break;
        const int vertex = -collapsed - 1;
        double3   position = make_double3(0.0, 0.0, 0.0);
        double3   normal   = make_double3(0.0, 1.0, 0.0);
        double    offset   = 0.0;
        CUDA_SAFE_CALL(cudaMemcpy(&position, _vertexes + vertex, sizeof(double3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(&normal, _groundNormal, sizeof(double3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(&offset, _groundOffset, sizeof(double), cudaMemcpyDeviceToHost));
        const double distance = normal.x * position.x + normal.y * position.y
                              + normal.z * position.z - offset;
        if(!quarantineEnvOfVertex(vertex, distance))
            break;   // unattributable → leave it to the regular throw sites
    }
    CUDA_SAFE_CALL(cudaMemset(_gdCollapse, 0, sizeof(int)));
}

void GIPC::throwIfGroundDistanceInvalid()
{
    if(!_gdCollapse)
        return;
    int collapsed = 0;
    if(h_gpNum > 0)
        { ensureHostMailbox(); CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], _gdCollapse, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread)); syncHostMailbox(); collapsed = m_h_mailbox->scalars_i[0]; }
    if(collapsed < 0)
    {
        const int vertex = -collapsed - 1;
        int body = -1;
        double3 position = make_double3(0.0, 0.0, 0.0);
        double3 normal = make_double3(0.0, 0.0, 0.0);
        double offset = 0.0;
        if(vertex >= 0 && vertex < static_cast<int>(vertexNum))
        {
            CUDA_SAFE_CALL(cudaMemcpy(
                &position, _vertexes + vertex, sizeof(double3), cudaMemcpyDeviceToHost));
            if(_point_body_id)
                CUDA_SAFE_CALL(cudaMemcpy(
                    &body, _point_body_id + vertex, sizeof(int), cudaMemcpyDeviceToHost));
        }
        CUDA_SAFE_CALL(cudaMemcpy(
            &normal, _groundNormal, sizeof(double3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(
            &offset, _groundOffset, sizeof(double), cudaMemcpyDeviceToHost));
        const double distance = normal.x * position.x + normal.y * position.y
                              + normal.z * position.z - offset;
        // [iron-law demotion] Mid-run, with per-env freeze machinery live, a
        // ground-infeasible vertex is ENV-ATTRIBUTABLE — quarantine that env
        // instead of throwing and killing the healthy envs. Init-time
        // violations (before per-env machinery is live) still throw below.
        if(quarantineEnvOfVertex(vertex, distance))
        {
            CUDA_SAFE_CALL(cudaMemset(_gdCollapse, 0, sizeof(int)));
            return;
        }
        char message[1024];
        const char* reason = "ground distance is non-finite or non-positive";
        snprintf(message,
                 sizeof(message),
                 "[StiffGIPC] IPC invariant violation: %s. vertex=%d body=%d "
                 "position=(%.17e, %.17e, %.17e) normal=(%.17e, %.17e, %.17e) "
                 "offset=%.17e distance=%.17e.%s",
                 reason,
                 vertex,
                 body,
                 position.x,
                 position.y,
                 position.z,
                 normal.x,
                 normal.y,
                 normal.z,
                 offset,
                 distance,
                 " The logarithmic barrier requires strict distance > 0.");
        throw std::runtime_error(message);
    }
}

static std::string ccdInvalidSources(int invalid)
{
    struct Source
    {
        int bit;
        const char* name;
    };
    static constexpr Source sources[] = {
        {kCcdInvalidGlobalGround, "global-ground"},
        {kCcdInvalidGlobalNarrow, "global-narrow-self"},
        {kCcdInvalidGlobalRefined, "global-refined-self"},
        {kCcdInvalidPerEnvGround, "per-env-ground"},
        {kCcdInvalidPerEnvNarrow, "per-env-narrow-self"},
        {kCcdInvalidPerEnvRefined, "per-env-refined-self"},
    };
    std::string result;
    for(const Source& source : sources)
    {
        if(!(invalid & source.bit)) continue;
        if(!result.empty()) result += "+";
        result += source.name;
    }
    return result.empty() ? "unknown" : result;
}

static void throwForInvalidCcdMask(int invalid, const char* context)
{
    invalid &= kCcdInvalidEffectiveMask;
    if(invalid == 0) return;
    throw std::runtime_error(
        std::string("[StiffGIPC] invalid direct CCD alpha in ") + context
        + " (source=" + ccdInvalidSources(invalid)
        + "): candidate was non-finite, non-positive, or outside [0,1]. "
          "Refined candidates are effective only when their refinement gate consumes them; "
          "aborting instead of accepting an invalid Newton step.");
}

static void validateFinalCcdStateOrThrow(const double* state, const char* context)
{
    throwForInvalidCcdMask(static_cast<int>(state[7]), context);
    const double alpha = state[5];
    if(std::isfinite(alpha) && alpha > 0.0 && alpha <= 1.0) return;

    char message[768];
    snprintf(message,
             sizeof(message),
             "[StiffGIPC] invalid final CCD alpha in %s: alpha=%.17e "
             "temp=%.17e maxSpeed=%.17e refined=%.17e alphaCFL=%.17e. "
             "A non-finite maxSpeed/CFL result is intentionally fail-fast; "
             "the step will not continue with a discarded NaN.",
             context,
             state[5],
             state[2],
             state[3],
             state[4],
             state[6]);
    throw std::runtime_error(message);
}

void GIPC::throwIfInvalidCcdAlpha(const char* context)
{
    if(!m_ccd_alpha_invalid)
        return;
    int invalid = 0;
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        &m_h_mailbox->scalars_i[0], m_ccd_alpha_invalid, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    invalid = m_h_mailbox->scalars_i[0];
    throwForInvalidCcdMask(invalid, context);
}

void stiff_test_ccd_nan_max_speed_fail_fast()
{
    double host_state[8] = {
        0.5,
        0.5,
        0.5,
        std::numeric_limits<double>::quiet_NaN(),
        1.0,
        1.0,
        1.0,
        0.0,
    };
    double* device_state = nullptr;
    int* device_invalid = nullptr;
    int* device_refined_invalid = nullptr;
    CUDA_SAFE_CALL(cudaMalloc((void**)&device_state, sizeof(host_state)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&device_invalid, sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&device_refined_invalid, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemcpy(
        device_state, host_state, sizeof(host_state), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemset(device_invalid, 0, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(device_refined_invalid, 0, sizeof(int)));
    _ccd_final_alpha_combine<<<1, 1>>>(device_state,
                                      1,
                                      1.0,
                                      1.0,
                                      device_invalid,
                                      device_refined_invalid);
    CUDA_SAFE_CALL(cudaMemcpy(
        host_state, device_state, sizeof(host_state), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaFree(device_refined_invalid));
    CUDA_SAFE_CALL(cudaFree(device_invalid));
    CUDA_SAFE_CALL(cudaFree(device_state));
    validateFinalCcdStateOrThrow(host_state, "NaN max-speed regression");
    throw std::runtime_error(
        "[StiffGIPC] NaN max-speed regression did not trigger fail-fast");
}

// [multi-env P3a] segmented per-env reduction PRIMITIVE — the core machinery the
// block-diagonal solve needs (per-env residual / dot-products). For each entry i,
// route its |vec[i]|^2 (and a unit count) into bucket d_point_to_group[i]. Atomic
// bucketing here is fine for the read-only diagnostic; the in-solver version (P3a
// step2) must use fixed-order segmented reduce (cub::DeviceSegmentedReduce) so the
// per-env sums are order-deterministic.
__global__ void _per_env_sqnorm_accum(const int* p2g, const double3* vec,
                                      double* per_env_sq, int* per_env_cnt,
                                      int n, int ng)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = p2g[i];
    if(g < 0 || g >= ng) return;
    if(per_env_cnt) atomicAdd(&per_env_cnt[g], 1);
    if(vec)
    {
        double3 v = vec[i];
        atomicAdd(&per_env_sq[g], v.x * v.x + v.y * v.y + v.z * v.z);
    }
}

// [decouple] per-env binned reduction for kappa's FEM DOFs:
// gsum_g = Σ_{v∈g} gc·GE, gsnorm_g = Σ_{v∈g} |gc|².
// Callers must pass only the FEM vertex range. ABD collision vertices are not independent
// Cartesian DOFs and are accumulated in the 12-DOF generalized coordinates below.
__global__ void _per_env_kappa_deposit(const int* p2g, const double3* gc, const double3* GE,
                                       double* gsum_bin, double* gsnorm_bin, int n, int ng)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = p2g[i];
    if(g < 0 || g >= ng) return;
    double3 a = gc[i], b = GE[i];
    _binDepBase(gsum_bin   + (size_t)g * BINNED_K, a.x * b.x + a.y * b.y + a.z * b.z);
    _binDepBase(gsnorm_bin + (size_t)g * BINNED_K, a.x * a.x + a.y * a.y + a.z * a.z);
}

// [decouple] ABD counterpart of _per_env_kappa_deposit. This mirrors initKappa's global
// generalized-DOF reduction exactly: contact = total - non_contact, then accumulate
// contact·non_contact and |contact|² into the owning body's environment.
__global__ void _per_env_abd_kappa_deposit(const int* body_to_group,
                                           const double* total_gradient,
                                           const double* non_contact_gradient,
                                           double* gsum_bin,
                                           double* gsnorm_bin,
                                           int body_count,
                                           int ng)
{
    int dof = blockIdx.x * blockDim.x + threadIdx.x;
    if(dof >= body_count * 12) return;
    int body = dof / 12;
    int g    = body_to_group[body];
    if(g < 0 || g >= ng) return;
    double contact = total_gradient[dof] - non_contact_gradient[dof];
    _binDepBase(gsum_bin + (size_t)g * BINNED_K,
                contact * non_contact_gradient[dof]);
    _binDepBase(gsnorm_bin + (size_t)g * BINNED_K, contact * contact);
}

__global__ void _per_env_kappa_combine(double* gsum_g, double* gsnorm_g,
                                       const double* gsum_bin, const double* gsnorm_bin, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double s = 0.0, q = 0.0;
    for(int k = BINNED_K - 1; k >= 0; --k)   // finest bin first, fixed order
    { s += gsum_bin[(size_t)g * BINNED_K + k]; q += gsnorm_bin[(size_t)g * BINNED_K + k]; }
    gsum_g[g] = s; gsnorm_g[g] = q;
}

// [multi-env P3a] per-env max CFL speed = max over an env's SURFACE verts of
// |moveDir[v]| (same metric as _reduct_max_cfl_to_double). Used by a read-only
// diagnostic to see whether the global alpha_CFL = sqrt(dHat)/maxSpeed*0.5 is
// being dragged down by ONE env (=> per-env line-search would decouple them).
// atomicMax on double via bit-twiddling (positive doubles only -> monotone bits).
__device__ inline void _atomicMaxPosDouble(double* addr, double val)
{
    unsigned long long* a = (unsigned long long*)addr;
    unsigned long long  old = *a, assumed;
    do { assumed = old;
         double cur = __longlong_as_double((long long)assumed);
         if(cur >= val) break;
         old = atomicCAS(a, assumed, (unsigned long long)__double_as_longlong(val));
    } while(assumed != old);
}

// Direct CCD alpha buckets are initialized to 1 and monotonically MIN-reduced.
// Values are finite and non-negative; zero is reserved for an invalid candidate
// and is accompanied by m_ccd_alpha_invalid so the host fails loudly.
__device__ inline void _atomicMinNonnegativeDouble(double* addr, double val)
{
    unsigned long long* bits = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long  old  = *bits;
    unsigned long long  assumed;
    do
    {
        assumed   = old;
        double cur = __longlong_as_double(static_cast<long long>(assumed));
        if(cur <= val) break;
        old = atomicCAS(bits, assumed,
                        static_cast<unsigned long long>(__double_as_longlong(val)));
    } while(assumed != old);
}

__global__ void _fill_double(double* values, double value, int count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < count) values[idx] = value;
}
// [liquid local step, 2026-11-13] per liquid particle: the smallest feasible step fraction over its active point-triangle pairs
__global__ void _liquid_particle_alpha(const double3* vertexes, const int4* pairs, const double3* moveDir, double* alpha_p,
                                       double slackness, int number, int pbase, int pcount)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number) return;
    int4 MMCVIDI = pairs[idx];
    if(MMCVIDI.x >= 0) return;                       // edge-edge: liquid particles are points
    int p = -MMCVIDI.x - 1, t0 = MMCVIDI.y, t1 = MMCVIDI.z, t2 = MMCVIDI.w;
    if(p < pbase || p >= pbase + pcount) return;
    double temp = point_triangle_ccd(vertexes[p], vertexes[t0], vertexes[t1], vertexes[t2],
                                     __GEIGEN__::__s_vec_multiply(moveDir[p], -1), __GEIGEN__::__s_vec_multiply(moveDir[t0], -1),
                                     __GEIGEN__::__s_vec_multiply(moveDir[t1], -1), __GEIGEN__::__s_vec_multiply(moveDir[t2], -1), 1.0 - slackness, 0);
    if(!isfinite(temp) || temp <= 0.0) temp = 0.0;
    else temp = fmin(1.0, temp);
    _atomicMinNonnegativeDouble(&alpha_p[p - pbase], temp);
}
// [step-split diag] index of a solid-only pair whose step bound is (within rounding) the minimum `target`
__global__ void _narrow_alpha_find(const double3* vertexes, const int4* pairs, const double3* moveDir, int* found, double target,
                                   double slackness, int number, int liquid_base)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number) return;
    double CCDDistRatio = 1.0 - slackness;
    int4   M = pairs[idx];
    double temp;
    if(M.x < 0)
    {
        int p = -M.x - 1, t0 = M.y, t1 = M.z, t2 = M.w;
        if(p >= liquid_base || t0 >= liquid_base || t1 >= liquid_base || t2 >= liquid_base) return;
        temp = point_triangle_ccd(vertexes[p], vertexes[t0], vertexes[t1], vertexes[t2],
                                  __GEIGEN__::__s_vec_multiply(moveDir[p], -1), __GEIGEN__::__s_vec_multiply(moveDir[t0], -1),
                                  __GEIGEN__::__s_vec_multiply(moveDir[t1], -1), __GEIGEN__::__s_vec_multiply(moveDir[t2], -1), CCDDistRatio, 0);
    }
    else
    {
        if(M.x >= liquid_base || M.y >= liquid_base || M.z >= liquid_base || M.w >= liquid_base) return;
        temp = edge_edge_ccd(vertexes[M.x], vertexes[M.y], vertexes[M.z], vertexes[M.w],
                             __GEIGEN__::__s_vec_multiply(moveDir[M.x], -1), __GEIGEN__::__s_vec_multiply(moveDir[M.y], -1),
                             __GEIGEN__::__s_vec_multiply(moveDir[M.z], -1), __GEIGEN__::__s_vec_multiply(moveDir[M.w], -1), CCDDistRatio, 0);
    }
    if(!isfinite(temp) || temp <= 0.0) temp = 0.0;
    else temp = fmin(1.0, temp);
    if(temp <= target * (1.0 + 1e-12)) atomicExch(found, idx);
}
// [step-split diag, 2026-11-13] narrow-phase step bound of the active contact pairs, split by who is in the pair:
// slots[0] = pairs among solids only (every vertex below `liquid_base`), slots[1] = pairs with a liquid slot (particle proxies)
__global__ void _narrow_alpha_split(const double3* vertexes, const int4* pairs, const double3* moveDir, double* slots,
                                    double slackness, int number, int liquid_base)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number) return;
    double CCDDistRatio = 1.0 - slackness;
    int4   MMCVIDI      = pairs[idx];
    double temp;
    bool   liq;
    if(MMCVIDI.x < 0)
    {
        int p = -MMCVIDI.x - 1, t0 = MMCVIDI.y, t1 = MMCVIDI.z, t2 = MMCVIDI.w;
        liq  = p >= liquid_base || t0 >= liquid_base || t1 >= liquid_base || t2 >= liquid_base;
        temp = point_triangle_ccd(vertexes[p], vertexes[t0], vertexes[t1], vertexes[t2],
                                  __GEIGEN__::__s_vec_multiply(moveDir[p], -1), __GEIGEN__::__s_vec_multiply(moveDir[t0], -1),
                                  __GEIGEN__::__s_vec_multiply(moveDir[t1], -1), __GEIGEN__::__s_vec_multiply(moveDir[t2], -1), CCDDistRatio, 0);
    }
    else
    {
        int e0a = MMCVIDI.x, e0b = MMCVIDI.y, e1a = MMCVIDI.z, e1b = MMCVIDI.w;
        liq  = e0a >= liquid_base || e0b >= liquid_base || e1a >= liquid_base || e1b >= liquid_base;
        temp = edge_edge_ccd(vertexes[e0a], vertexes[e0b], vertexes[e1a], vertexes[e1b],
                             __GEIGEN__::__s_vec_multiply(moveDir[e0a], -1), __GEIGEN__::__s_vec_multiply(moveDir[e0b], -1),
                             __GEIGEN__::__s_vec_multiply(moveDir[e1a], -1), __GEIGEN__::__s_vec_multiply(moveDir[e1b], -1), CCDDistRatio, 0);
    }
    if(!isfinite(temp) || temp <= 0.0) temp = 0.0;
    else temp = fmin(1.0, temp);
    _atomicMinNonnegativeDouble(&slots[liq ? 1 : 0], temp);
}
__global__ void _per_env_max_cfl(const int* p2g, const double3* moveDir,
                                 const uint32_t* mSVI, double* per_env_max,
                                 int n_surf, int ng)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n_surf) return;
    int v = mSVI[i];
    int g = p2g[v];
    if(g < 0 || g >= ng) return;
    _atomicMaxPosDouble(&per_env_max[g], __GEIGEN__::__norm(moveDir[v]));
}

// [perf] DEVICE-SIDE per-env feasible alpha + freeze — replaces the per-Newton-iter host round-trip
// (cudaDeviceSynchronize + 5x256-double D2H + 256-env host loop + H2D) that made the per-env path
// host-bound. scratch layout: [0*ng)=ground, [1*ng)=narrow-self, [2*ng)=refined-self,
// [3*ng)=surface cfl-max, [4*ng)=all-vertex Newton max-move.
// Writes env_alpha[g] directly (device), atomics n_env/n_frozen into cnt[0:2],
// and returns the effective invalid mask in cnt[2]. Math is bit-identical to
// the host loop (same per-env formulas, no reduction) → preserves strict cross-env bit-identity.
__global__ void _per_env_alpha_compute(double* env_alpha, const double* scratch, int ng,
                                       double sq, double ccd_size, int have_ccd,
                                       double temp_alpha, double alpha_CFL, int decouple,
                                       int no_refine, double thr_cv,
                                       const double* env_bbox2, double ntol_dt, double vtol_dt,
                                       const int* refined_invalid,
                                       const int* ccd_alpha_invalid,
                                       int* cnt,
                                       const int* env_quarantined = nullptr,
                                       int* d_env_status          = nullptr,
                                       int* d_env_frozen_iter     = nullptr,
                                       int  k_iter                = 0,
                                       int  env_iter_cap          = 0)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    if(g == 0 && ccd_alpha_invalid)
        atomicOr(&cnt[2], *ccd_alpha_invalid & kCcdInvalidEffectiveMask);
    double hmx = scratch[3 * ng + g];
    double nmx = scratch[4 * ng + g];
    const bool nmx_bad = isnan(nmx) || isinf(nmx);
    bool present = nmx_bad || (nmx > 0.0) || (env_bbox2 && env_bbox2[g] > 0.0);
    if(!present) return;   // absent env → leave env_alpha[g] unchanged
    double hg = scratch[0 * ng + g], hs = scratch[1 * ng + g], hr = scratch[2 * ng + g];
    double ta = fmin(hg, hs);
    double a = ta;
    if(have_ccd && hmx > 0.0)
    {
        double acfl     = sq / hmx * 0.5;
        a               = fmin(ta, acfl);
        double gate_lhs = decouple ? ta : temp_alpha;
        double gate_rhs = decouple ? acfl : alpha_CFL;
        if(!no_refine && gate_lhs > 2.0 * gate_rhs)
        {
            if((refined_invalid && (refined_invalid[g] & kCcdRawInvalid))
               || !isfinite(hr) || hr <= 0.0 || hr > 1.0)
                atomicOr(&cnt[2], kCcdInvalidPerEnvRefined);
            a              = fmin(ta, hr * ccd_size);
            a              = fmax(a, acfl);
        }
    }
    // [env-scale] each env freezes against ITS OWN bbox scale (batch-invariant);
    // vtol_dt>0 = physical override; null env_bbox2 = scalar fallback (thr_cv).
    double thr_g = thr_cv;
    if(env_bbox2 && env_bbox2[g] > 0.0)
        thr_g = (vtol_dt > 0.0) ? vtol_dt : (ntol_dt * sqrt(env_bbox2[g]));
    if(decouple && nmx < thr_g) a = 0.0;   // freeze by ALL vertices, not surface-only CFL
    if(env_quarantined && env_quarantined[g])
    {
        a = 0.0;
        if(d_env_status && d_env_status[g] != 3)
        {
            d_env_status[g] = 3;
            if(d_env_frozen_iter && d_env_frozen_iter[g] < 0)
                d_env_frozen_iter[g] = k_iter;
        }
    }
    else if(a != 0.0)
    {
        if(nmx_bad)
        {
            a = 0.0;
            if(d_env_status && d_env_status[g] < 2)
            {
                d_env_status[g] = 3;
                if(d_env_frozen_iter) d_env_frozen_iter[g] = k_iter;
            }
        }
        else if(env_iter_cap > 0 && k_iter + 1 >= env_iter_cap)
        {
            a = 0.0;
            if(d_env_status && d_env_status[g] < 2)
            {
                d_env_status[g] = 2;
                if(d_env_frozen_iter) d_env_frozen_iter[g] = k_iter;
            }
        }
    }
    if(a == 0.0 && d_env_frozen_iter && d_env_frozen_iter[g] < 0)
    {
        d_env_frozen_iter[g] = k_iter;
        if(d_env_status && d_env_status[g] == 0)
            d_env_status[g] = 1;
    }
    env_alpha[g] = a;
    atomicAdd(&cnt[0], 1);                   // n_env (present)
    if(a == 0.0) atomicAdd(&cnt[1], 1);      // n_frozen
}

// Diagnostic host mode retains its existing telemetry D2Hs. Promote a raw
// refined failure only for an environment whose exact refinement gate fires.
__global__ void _promote_per_env_refined_invalid(const double* scratch,
                                                 int ng,
                                                 int have_ccd,
                                                 double sq,
                                                 double temp_alpha,
                                                 double alpha_CFL,
                                                 int decouple,
                                                 int no_refine,
                                                 const int* refined_invalid,
                                                 int* ccd_alpha_invalid)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng || !have_ccd || no_refine) return;
    const double hmx = scratch[3 * ng + g];
    if(!(hmx > 0.0)) return;
    const double hg = scratch[0 * ng + g];
    const double hs = scratch[1 * ng + g];
    const double hr = scratch[2 * ng + g];
    const double ta = fmin(hg, hs);
    const double acfl = sq / hmx * 0.5;
    const double gate_lhs = decouple ? ta : temp_alpha;
    const double gate_rhs = decouple ? acfl : alpha_CFL;
    if(gate_lhs > 2.0 * gate_rhs
       && ((refined_invalid && (refined_invalid[g] & kCcdRawInvalid))
           || !isfinite(hr) || hr <= 0.0 || hr > 1.0))
        atomicOr(ccd_alpha_invalid, kCcdInvalidPerEnvRefined);
}

// [de-CPU] per-env CCD search-inflation alpha ta_e = min(ground_e, narrowSelf_e),
// computed directly from the alpha-valued S1 scratch regions.
__global__ void _compute_perenv_ta(const double* scratch, double* ta, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double gs = scratch[0 * ng + g];
    double ns = scratch[1 * ng + g];
    ta[g] = fmin(gs, ns);
}

// [S4-dev] device-derived per-env active mask — replaces the S4 host detection (own max-move
// kernel + D2H + host loop + H2D per iter) with ZERO added D2H: the freeze decision is already on
// device in m_env_alpha (set by _per_env_alpha_compute from a REAL solve). active = (alpha != 0).
// A masked env's next moveDir is 0 (RHS zeroed) -> hmx=0 -> _per_env_alpha_compute treats it as
// absent and leaves env_alpha unchanged (stays 0) -> stays masked until the periodic all-active
// recheck (top of loop) re-solves it for bounce-back detection. Deterministic (fixed cadence,
// per-env decision) -> strict/batch-invariance safe.
__global__ void _mask_fill(int* m, int v, int n, const int* status = nullptr, const int* quar = nullptr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    if(v != 0 && ((status && status[i] >= 2) || (quar && quar[i] != 0)))
    {
        m[i] = 0;
        return;
    }
    m[i] = v;
}
__global__ void _mask_from_env_alpha(int* env_active, const double* env_alpha, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    env_active[g] = (env_alpha[g] == 0.0) ? 0 : 1;
}

// [perf] DEVICE-SIDE per-group κ doubling (postLineSearch) — replaces the per-Newton host round-trip
// (D2H close flags + 256-env host loop + H2D). Doubles m_kappa_group[g] in place for groups that hit a
// close contact (capped at kappaMax, host scalar), and atomicMax's the envelope into maxK_out (init =
// current Kappa). Bit-identical to the host loop (same double+cap; max is order-free) → strict OK.
__global__ void _per_group_kappa_double(double* kappa_group, const int* close_grp,
                                        const double* env_alpha, int ng,
                                        double kappaMax, double* maxK_out)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    // A frozen environment must freeze its contact parameters as well as its state. Otherwise,
    // extra Newton iterations required by batch-mates keep doubling this group's kappa and can
    // reactivate it at a different optimum, making strict env0 depend on batch size.
    if(close_grp[g] && (!env_alpha || env_alpha[g] != 0.0))
    {
        double k = kappa_group[g] * 2.0;
        if(k > kappaMax) k = kappaMax;
        kappa_group[g] = k;
        _atomicMaxPosDouble(maxK_out, k);
    }
}

// [perf] DEVICE-SIDE per-env initKappa finalize — replaces the per-frame D2H(gsum_g/gsnorm_g) +
// NG-env host loop + H2D(kappa_group). Kg = clamp(max(-gsum/gsnorm, suggested), 0, kmax), where
// suggested/kmax are env-independent host scalars. Bit-identical to the host loop → strict OK.
__global__ void _per_env_kappa_finalize(const double* gsum_g, const double* gsnorm_g,
                                        double* kappa_group, int ng, double suggested, double kmax)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double mk = (gsnorm_g[g] > 0.0) ? (-gsum_g[g] / gsnorm_g[g]) : 0.0;
    if(mk < 0.0) mk = 0.0;
    double Kg = (mk > suggested) ? mk : suggested;
    if(Kg > kmax) Kg = kmax;
    kappa_group[g] = Kg;
}

// [multi-env S4 probe / aa17212] per-env MAX move (the real Newton-exit metric):
// max over an env's verts of |moveDir[i]|. Used by the S4 active-mask detection
// and the P3a-step2 per-env Newton convergence diagnostic. per_env_max pre-zeroed.
__global__ void _per_env_max_move(const int* p2g, const double3* moveDir,
                                  double* per_env_max, int n, int ng)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = p2g[i];
    if(g < 0 || g >= ng) return;
    _atomicMaxPosDouble(&per_env_max[g], __GEIGEN__::__norm(moveDir[i]));
}

// [multi-env S1] per-env direct feasible-alpha reductions. Alpha buckets are
// initialized to 1 and atomically MIN-reduced, exactly matching the merged path.
__global__ void _per_env_groundAlpha_min(const double3* vertexes,
                                         const uint32_t* surfVertIds,
                                         const double* g_offset, const double3* g_normal,
                                         const double3* moveDir, const int* p2g,
                                         double* per_env_alpha, double slackness, int number,
                                         const int* _point_body_id,
                                         const int* _ground_skip_body, int _ground_body_count,
                                         int ng, int* ccd_alpha_invalid)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number) return;
    int svI = surfVertIds[idx];
    int g   = p2g[svI];
    if(g < 0 || g >= ng) return;
    double temp = 1.0;
    bool   skip = false;
    if(_point_body_id && _ground_skip_body && _ground_body_count > 0)
    {
        int bid = _point_body_id[svI];
        if(bid >= 0 && bid < _ground_body_count && _ground_skip_body[bid]) skip = true;
    }
    if(!skip)
    {
        double3 normal = *g_normal;
        double  coef   = __GEIGEN__::__v_vec_dot(normal, moveDir[svI]);
        if(!isfinite(coef))
        {
            if(ccd_alpha_invalid)
                atomicOr(ccd_alpha_invalid, kCcdInvalidPerEnvGround);
            temp = 0.0;
        }
        else if(coef > 0.0)
        {
            double dist = __GEIGEN__::__v_vec_dot(normal, vertexes[svI]) - *g_offset;
            if(!isfinite(dist) || dist <= 0.0)
            {
                if(ccd_alpha_invalid)
                    atomicOr(ccd_alpha_invalid, kCcdInvalidPerEnvGround);
                temp = 0.0;
            }
            else
            {
                const double candidate = slackness * (dist / coef);
                if(candidate > 0.0)
                    temp = fmin(1.0, candidate);
                else
                {
                    if(ccd_alpha_invalid)
                        atomicOr(ccd_alpha_invalid, kCcdInvalidPerEnvGround);
                    temp = 0.0;
                }
            }
        }
    }
    _atomicMinNonnegativeDouble(&per_env_alpha[g], temp);
}

__global__ void _per_env_selfAlpha_min(const double3* vertexes, const int4* pairs,
                                       const double3* moveDir, const int* p2g,
                                       double* per_env_alpha, double slackness, int number, int ng,
                                       const int* vloc, int* ccd_alpha_invalid,
                                       int invalid_bit, int* refined_invalid)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number) return;
    double CCDDistRatio = 1.0 - slackness;
    int4   MMCVIDI      = pairs[idx];
    double temp;
    int    v0;
    if(MMCVIDI.x < 0)
    {
        MMCVIDI.x = -MMCVIDI.x - 1;
        v0        = MMCVIDI.x;
        int p = MMCVIDI.x, t0 = MMCVIDI.y, t1 = MMCVIDI.z, t2 = MMCVIDI.w;
        // [env-det] canonicalize the triangle vertex order by env-local id so mirror PT pairs feed
        // point_triangle_ccd in an identical order ⇒ bit-identical TOI cross-env.
        if(vloc) { int a=t0,b=t1,c=t2;
            if(vloc[b]<vloc[a]){int t=a;a=b;b=t;} if(vloc[c]<vloc[b]){int t=b;b=c;c=t;}
            if(vloc[b]<vloc[a]){int t=a;a=b;b=t;} t0=a; t1=b; t2=c; }
        temp = point_triangle_ccd(vertexes[p], vertexes[t0],
                                  vertexes[t1], vertexes[t2],
                                  __GEIGEN__::__s_vec_multiply(moveDir[p], -1),
                                  __GEIGEN__::__s_vec_multiply(moveDir[t0], -1),
                                  __GEIGEN__::__s_vec_multiply(moveDir[t1], -1),
                                  __GEIGEN__::__s_vec_multiply(moveDir[t2], -1),
                                  CCDDistRatio, 0);
    }
    else
    {
        v0   = MMCVIDI.x;
        int e0a=MMCVIDI.x, e0b=MMCVIDI.y, e1a=MMCVIDI.z, e1b=MMCVIDI.w;
        // [env-det] canonicalize edge endpoints + edge order by env-local id ⇒ mirror EE pairs feed
        // edge_edge_ccd identically ⇒ bit-identical TOI cross-env (the refined-CCD `hr` 1-ULP seed).
        if(vloc) {
            if(vloc[e0b]<vloc[e0a]){int t=e0a;e0a=e0b;e0b=t;}
            if(vloc[e1b]<vloc[e1a]){int t=e1a;e1a=e1b;e1b=t;}
            if(vloc[e1a]<vloc[e0a]){int t=e0a;e0a=e1a;e1a=t; t=e0b;e0b=e1b;e1b=t;}
        }
        temp = edge_edge_ccd(vertexes[e0a], vertexes[e0b],
                             vertexes[e1a], vertexes[e1b],
                             __GEIGEN__::__s_vec_multiply(moveDir[e0a], -1),
                             __GEIGEN__::__s_vec_multiply(moveDir[e0b], -1),
                             __GEIGEN__::__s_vec_multiply(moveDir[e1a], -1),
                             __GEIGEN__::__s_vec_multiply(moveDir[e1b], -1),
                             CCDDistRatio, 0);
    }
    const int g = p2g[v0];
    if(g < 0 || g >= ng) return;
    if(!isfinite(temp) || temp <= 0.0)
    {
        if(refined_invalid)
            atomicOr(&refined_invalid[g], kCcdRawInvalid);
        else if(ccd_alpha_invalid)
            atomicOr(ccd_alpha_invalid, invalid_bit);
        temp = 0.0;
    }
    else
        temp = fmin(1.0, temp);
    _atomicMinNonnegativeDouble(&per_env_alpha[g], temp);
}

// [multi-env P2] per-env CCD: build each env's swept tree on LOCAL verts + full-detect, looped.
void GIPC::buildBVH_and_CP_perenv_CCD(double alpha, const double* alpha_dev)
{
    if(m_skip_all_collision) { h_ccd_cpNum = 0; return; }
    int NG = m_perenv_bvh_groups;
    double3* sf = bvh_f._vertexes;
    double3* se = bvh_e._vertexes;
    bvh_f._vertexes = _vertexes;
    bvh_e._vertexes = _vertexes;
    (void)NG;
    // [decouple] PER-ENV CCD search inflation. The global `alpha` (=temp_alpha=min over ALL envs)
    // makes env e's swept-BVH search — and thus its refined-self CCD pair set + hr (refined-self
    // timestep) — depend on the MATES → batch-coupling (the confirmed root: frame0 k=3 hr diverged
    // 5.48 vs 4.93 when global temp_alpha diverged 0.272 vs 0.033). Here each env e searches with its
    // OWN feasible alpha ta_e = min(ground_e, narrowSelf_e) (from direct-alpha m_env_scratch, filled by S1
    // Phase A; depends only on env e → batch-invariant). ta_e ≥ global alpha → conservative superset
    // of pairs → hr is the true most-constraining value → refinement KEPT (unlike STIFF_NO_REFINE,
    // which skipped it and caused excessive backtracking). Gated STIFF_DECOUPLE_THRESH.
    const int KNG = m_active_group_count;
    bool perenv_ta = (getenv("STIFF_DECOUPLE_THRESH") && m_env_scratch && getenv("STIFF_PERENV_ALPHA"));
    // [de-CPU] ta computed on device (see _compute_perenv_ta) — the per-env launches below read
    // their env's slot via the kernels' alpha_dev param; NO D2H / host loop.
    static double* d_perenv_ta = nullptr;
    if(perenv_ta)
    {
        if(!d_perenv_ta)
            CUDA_SAFE_CALL(cudaMalloc((void**)&d_perenv_ta, kEnvAlphaSlots * sizeof(double)));
        _compute_perenv_ta<<<(KNG + 255) / 256, 256>>>(m_env_scratch, d_perenv_ta, KNG);
    }
    // scalar fallback (kernels use it when alpha_dev == nullptr)
    auto env_alpha_dev = [&](int e) -> const double* {
        return perenv_ta ? d_perenv_ta + e : alpha_dev;
    };
    // [perenv-parallel #2] STIFF_PERENV_PAR: run the per-env SWEPT (CCD) builds+queries concurrently
    // on the K-stream scratch pool — mirrors the DCD loop. The 6-7ms _selfQuery_*_ccd kernels are
    // occupancy-starved at 1-env size (~25 blocks); overlapping K envs fills the GPU.
    const char* _ccd_pe_par = getenv("STIFF_PERENV_PAR");   // value-aware (=0 disables)
    bool ccd_par = _ccd_pe_par && atoi(_ccd_pe_par) != 0;
    int  ccd_K   = 1;
    if(ccd_par) { int cap = getenv("STIFF_PERENV_K") ? atoi(getenv("STIFF_PERENV_K")) : 8;
                  ccd_K = (int)h_perenv_active.size(); if(ccd_K > cap) ccd_K = cap; if(ccd_K < 1) ccd_K = 1;
                  allocPerEnvPool(ccd_K); }
    BvhScratch cof{bvh_f._nodes,bvh_f._meta,bvh_f._bvs,bvh_f._MChash,bvh_f._indices,bvh_f._tempLeafBox,bvh_f._flags,bvh_f.m_node_env,
                   bvh_f._sort_tmp,bvh_f._sort_tmp_bytes,bvh_f._mch_alt,bvh_f._idx_alt,bvh_f._sort_cap};
    BvhScratch coe{bvh_e._nodes,bvh_e._meta,bvh_e._bvs,bvh_e._MChash,bvh_e._indices,bvh_e._tempLeafBox,bvh_e._flags,bvh_e.m_node_env,
                   bvh_e._sort_tmp,bvh_e._sort_tmp_bytes,bvh_e._mch_alt,bvh_e._idx_alt,bvh_e._sort_cap};
    auto cswapIn = [](lbvh& b, BvhScratch& s){ b._nodes=s.nodes; b._meta=s.meta; b._bvs=s.bvs; b._MChash=s.mch;
        b._indices=s.idx; b._tempLeafBox=s.tmp; b._flags=s.flags; b.m_node_env=s.node_env;
        b._sort_tmp=s.sort_tmp; b._sort_tmp_bytes=s.sort_bytes;
        b._mch_alt=s.mch_alt; b._idx_alt=s.idx_alt; b._sort_cap=s.sort_cap;
        b._built_leaf_count=0; b._built_active_idx=nullptr; };
  ccd_redo:
    CUDA_SAFE_CALL(cudaMemset(_cpNum, 0, sizeof(uint32_t)));
    // memset is on the DEFAULT stream; pool-stream detects atomicAdd _cpNum → make the zero globally
    // visible before any pool-stream work (same fix as the DCD loop).
    if(ccd_par) CUDA_SAFE_CALL(cudaDeviceSynchronize());
    {
        int ci = 0;
        for(int e : h_perenv_active)
        {
            const double* aedev = env_alpha_dev(e);   // [de-CPU] device slot (nullptr -> scalar alpha)
            cudaStream_t st = ccd_par ? m_pool_streams[ci % ccd_K] : (cudaStream_t)0;
            if(h_perenv_face_cnt[e] > 0)
            {
                if(ccd_par) cswapIn(bvh_f, m_pool_f[ci % ccd_K]);
                bvh_f._active_idx        = d_perenv_face_idx + h_perenv_face_off[e];
                bvh_f.face_number_active = h_perenv_face_cnt[e];
                bvh_f.ConstructFullCCD(_moveDir, alpha, st, aedev);
                bvh_f.SelfCollitionFullDetect(dHat, _moveDir, alpha, st, aedev);
            }
            if(h_perenv_edge_cnt[e] > 0)
            {
                if(ccd_par) cswapIn(bvh_e, m_pool_e[ci % ccd_K]);
                bvh_e._active_idx        = d_perenv_edge_idx + h_perenv_edge_off[e];
                bvh_e.face_number_active = h_perenv_edge_cnt[e];
                bvh_e.ConstructFullCCD(_moveDir, alpha, st, aedev);
                bvh_e.SelfCollitionFullDetect(dHat, _moveDir, alpha, st, aedev);
            }
            ++ci;
        }
    }
    if(ccd_par) { for(int k2 = 0; k2 < ccd_K; ++k2) CUDA_SAFE_CALL(cudaStreamSynchronize(m_pool_streams[k2]));
                  cswapIn(bvh_f, cof); cswapIn(bvh_e, coe); }  // restore original scratch
    { ensureHostMailbox(); CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread)); syncHostMailbox(); h_ccd_cpNum = m_h_mailbox->cp_gp_buf[0]; }
    // [perenv-parallel #1 FIX] the per-env CCD path (like the merged buildFullCP) MUST grow + redo on
    // overflow — else at the grasp h_ccd_cpNum exceeds the cap and the line-search per-env alpha reads
    // _ccd_collisonPairs OOB → illegal access (the N>4 crash). Emits past cap went to the trash slot.
    if((int)h_ccd_cpNum > MAX_CCD_COLLITION_PAIRS_NUM)
    {
        int newcap = (int)(h_ccd_cpNum + h_ccd_cpNum / 2) + 1;
        printf("[perenv CCD-grow] h_ccd_cpNum=%u > cap=%d -> grow to %d, redo\n",
               h_ccd_cpNum, MAX_CCD_COLLITION_PAIRS_NUM, newcap);
        CUDA_SAFE_CALL(cudaFree(_ccd_collisonPairs));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_ccd_collisonPairs, ((size_t)newcap + 1) * sizeof(int4)));
        if(m_ccd_ee_obj_idx) CUDA_SAFE_CALL(cudaFree(m_ccd_ee_obj_idx));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_ee_obj_idx, ((size_t)newcap + 1) * sizeof(uint32_t)));
        MAX_CCD_COLLITION_PAIRS_NUM = newcap;
        bvh_f._ccd_collisionPair = bvh_e._ccd_collisionPair = _ccd_collisonPairs;
        bvh_e._ccd_ee_obj_idx    = m_ccd_ee_obj_idx;
        set_emit_caps(MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM);
        goto ccd_redo;
    }
    bvh_f._active_idx = nullptr; bvh_f.face_number_active = 0; bvh_f._built_leaf_count = 0;
    bvh_e._active_idx = nullptr; bvh_e.face_number_active = 0; bvh_e._built_leaf_count = 0;
    bvh_f._vertexes = sf;
    bvh_e._vertexes = se;
}

void GIPC::buildFullCP(const double& alpha, const double* alpha_dev, double gapl_override)
{
    if(m_skip_all_collision)
    {
        h_ccd_cpNum = 0;
        return;
    }

    // [multi-env P2] per-env CCD path (the swept-BVH equivalent of the per-env DCD path).
    if(m_perenv_bvh && m_d_p2g && m_perenv_bvh_groups > 0)
    {
        buildBVH_and_CP_perenv_CCD(alpha, alpha_dev);
        return;
    }

    if(!m_aux_stream)
        CUDA_SAFE_CALL(cudaStreamCreate(&m_aux_stream));
    if(!m_aux_reset_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(
            &m_aux_reset_event, cudaEventDisableTiming));
    if(!m_aux_done_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(
            &m_aux_done_event, cudaEventDisableTiming));

    CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, sizeof(uint32_t), 0));
    CUDA_SAFE_CALL(cudaEventRecord(m_aux_reset_event, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaStreamWaitEvent(m_aux_stream, m_aux_reset_event, 0));

    // Same overlap pattern as buildCP.
    bvh_f.SelfCollitionFullDetect(dHat, _moveDir, alpha, 0, alpha_dev, gapl_override);
    bvh_e.SelfCollitionFullDetect(
        dHat, _moveDir, alpha, m_aux_stream, alpha_dev, gapl_override);
    CUDA_SAFE_CALL(cudaEventRecord(m_aux_done_event, m_aux_stream));
    CUDA_SAFE_CALL(cudaStreamWaitEvent(
        cudaStreamPerThread, m_aux_done_event, 0));

    { ensureHostMailbox(); CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread)); syncHostMailbox(); h_ccd_cpNum = m_h_mailbox->cp_gp_buf[0]; }

    // Overflow → grow CCD pair buffer + redo detection. The swept BVH
    // (ConstructFullCCD) is unchanged, so we only re-run the query into the
    // larger buffer. Emits past the old cap went to the trash slot (no OOB), and
    // consumers (self_largestFeasibleStepSize) run only after this returns, so
    // they always see a fully-populated, in-bounds buffer.
    while((int)h_ccd_cpNum > MAX_CCD_COLLITION_PAIRS_NUM)
    {
        int newcap = (int)(h_ccd_cpNum + h_ccd_cpNum / 2) + 1;
        printf("[CCD-grow] h_ccd_cpNum=%u > cap=%d -> grow to %d, redo detection\n",
               h_ccd_cpNum, MAX_CCD_COLLITION_PAIRS_NUM, newcap);
        CUDA_SAFE_CALL(cudaFree(_ccd_collisonPairs));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_ccd_collisonPairs, ((size_t)newcap + 1) * sizeof(int4)));
        if(m_ccd_ee_obj_idx) CUDA_SAFE_CALL(cudaFree(m_ccd_ee_obj_idx));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_ee_obj_idx, ((size_t)newcap + 1) * sizeof(uint32_t)));
        MAX_CCD_COLLITION_PAIRS_NUM = newcap;
        bvh_f._ccd_collisionPair = _ccd_collisonPairs;
        bvh_e._ccd_collisionPair = _ccd_collisonPairs;
        bvh_e._ccd_ee_obj_idx    = m_ccd_ee_obj_idx;
        set_emit_caps(MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM);
        CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, sizeof(uint32_t), 0));
        // Preserve the v0.8.4.2 grow-redo reset ordering without allocating a
        // temporary event or synchronizing the auxiliary stream on the host.
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_reset_event, cudaStreamPerThread));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_aux_stream, m_aux_reset_event, 0));
        bvh_f.SelfCollitionFullDetect(dHat, _moveDir, alpha, 0, alpha_dev, gapl_override);
        bvh_e.SelfCollitionFullDetect(
            dHat, _moveDir, alpha, m_aux_stream, alpha_dev, gapl_override);
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_done_event, m_aux_stream));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(
            cudaStreamPerThread, m_aux_done_event, 0));
        { ensureHostMailbox(); CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread)); syncHostMailbox(); h_ccd_cpNum = m_h_mailbox->cp_gp_buf[0]; }
    }
}

void GIPC::buildFullCPWithVerletCache(const double& alpha,
                                      const double* alpha_dev,
                                      double        gapl,
                                      double        hint_disp)
{
    if(m_skip_all_collision)
    {
        h_ccd_cpNum = 0;
        return;
    }
    static const bool s_no_verlet = [] {
        const char* e = getenv("STIFF_NO_VERLET_CACHE");
        return e && e[0] && e[0] != '0';
    }();
    static const bool s_use_swept_lb = [] {
        const char* e = getenv("STIFF_SWEPT_LB");
        return e && e[0] && e[0] != '0';
    }();
    if(s_no_verlet || s_use_swept_lb || m_perenv_bvh || m_has_env_offset || m_liquid
       || surf_vertexNum < 1 || gapl <= 0.0)
    {
        buildBVH_FULLCCD(alpha, alpha_dev);
        buildFullCP(alpha, alpha_dev, gapl);
        return;
    }

    auto run_judge_with_grow = [&]() {
        if(m_verlet_count == 0)
        {
            h_ccd_cpNum = 0;
            return;
        }
        CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, sizeof(uint32_t), cudaStreamPerThread));
        judgeVerletPairs(_vertexes, _moveDir, alpha, alpha_dev,
                         m_verlet_pairs, m_verlet_ee_obj_idx, m_verlet_count, gapl,
                         _ccd_collisonPairs, m_ccd_ee_obj_idx, _cpNum, cudaStreamPerThread);
        ensureHostMailbox();
        CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, cudaStreamPerThread));
        syncHostMailbox();
        h_ccd_cpNum = m_h_mailbox->cp_gp_buf[0];
        while((int)h_ccd_cpNum > MAX_CCD_COLLITION_PAIRS_NUM)
        {
            int newcap = (int)(h_ccd_cpNum + h_ccd_cpNum / 2) + 1;
            CUDA_SAFE_CALL(cudaFree(_ccd_collisonPairs));
            CUDA_SAFE_CALL(cudaMalloc((void**)&_ccd_collisonPairs, ((size_t)newcap + 1) * sizeof(int4)));
            if(m_ccd_ee_obj_idx) CUDA_SAFE_CALL(cudaFree(m_ccd_ee_obj_idx));
            CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_ee_obj_idx, ((size_t)newcap + 1) * sizeof(uint32_t)));
            MAX_CCD_COLLITION_PAIRS_NUM = newcap;
            bvh_f._ccd_collisionPair    = _ccd_collisonPairs;
            bvh_e._ccd_collisionPair    = _ccd_collisonPairs;
            bvh_e._ccd_ee_obj_idx       = m_ccd_ee_obj_idx;
            set_emit_caps(MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM);
            CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, sizeof(uint32_t), cudaStreamPerThread));
            judgeVerletPairs(_vertexes, _moveDir, alpha, alpha_dev,
                             m_verlet_pairs, m_verlet_ee_obj_idx, m_verlet_count, gapl,
                             _ccd_collisonPairs, m_ccd_ee_obj_idx, _cpNum, cudaStreamPerThread);
            CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, cudaStreamPerThread));
            syncHostMailbox();
            h_ccd_cpNum = m_h_mailbox->cp_gp_buf[0];
        }
    };

    const uint32_t kVerletMaxPairs = 250000u;
    static const bool s_verlet_stats = [] {
        const char* e = getenv("STIFF_VERLET_STATS");
        return e && e[0] && e[0] != '0';
    }();
    static long long s_vhit = 0, s_vmiss = 0, s_vovf = 0, s_vbyp = 0;

    // Fast hit check: if every surface vertex's current swept segment lies inside
    // its cached padded AABB, skip BVH refit and BVH traversal completely!
    if(m_verlet_valid && gapl <= m_verlet_gapl && m_verlet_count <= kVerletMaxPairs
       && m_verlet_vert_bvs != nullptr && m_verlet_miss_dev != nullptr)
    {
        checkVerletContainment(_vertexes, _surfVerts, _moveDir, alpha, alpha_dev,
                               m_verlet_vert_bvs, m_verlet_miss_dev, surf_vertexNum,
                               cudaStreamPerThread);
        ensureHostMailbox();
        CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, m_verlet_miss_dev, sizeof(int),
                                       cudaMemcpyDeviceToHost, cudaStreamPerThread));
        syncHostMailbox();
        if(m_h_mailbox->cp_gp_buf[0] == 0u)
        {
            ++m_verlet_hits;
            if(s_verlet_stats) ++s_vhit;
            run_judge_with_grow();
            return;
        }
    }

    // Adapt pad scale from previous cache lifetime (matching libuipc StoredSkinOverDHat = 1.0,
    // StoredThickSkinOverDHat = 2.0): keep pad tight in [1.0, 2.5]*sqrt(dHat) so twisted/dense
    // meshes never blow up pair counts on k=0, while capturing all Newton refinement steps k>=1.
    const double max_pad_scale = (surf_vertexNum <= 4000) ? 2.5 : 1.5;
    if(m_verlet_valid)
    {
        if(m_verlet_hits == 0)
        {
            if(m_verlet_count * 2u <= kVerletMaxPairs && surf_vertexNum <= 4000)
                m_verlet_pad_scale = std::min(max_pad_scale, std::max(m_verlet_pad_scale * 1.25, 1.5));
            else
                m_verlet_pad_scale = std::max(0.0, m_verlet_pad_scale * 0.5);
        }
        else if(m_verlet_hits >= 4 && m_verlet_count * 2u <= kVerletMaxPairs)
        {
            m_verlet_pad_scale = std::min(max_pad_scale, m_verlet_pad_scale * 1.25);
        }
    }
    else if(m_verlet_pad_scale > max_pad_scale)
    {
        m_verlet_pad_scale = (surf_vertexNum <= 4000) ? 1.5 : 1.0;
    }
    m_verlet_hits  = 0;
    m_verlet_valid = false;

    const double d_sqrt = sqrt(dHat);
    const double disp   = (std::isfinite(hint_disp) && hint_disp > 0.0) ? hint_disp : 0.0;
    // Bypass Verlet padding only when auto-disabled on dense meshes (pad_scale < 0.5).
    if(m_verlet_pad_scale < 0.5)
    {
        if(s_verlet_stats) ++s_vbyp;
        buildBVH_FULLCCD(alpha, alpha_dev);
        buildFullCP(alpha, alpha_dev, gapl);
        return;
    }

    // Cache miss: record padded vertex boxes, run padded BVH query once, store pairs,
    // and immediately judge to tight `gapl` so ACCD TOI & superset stay lean.
    if((int)vertexNum > m_verlet_vert_cap)
    {
        if(m_verlet_vert_bvs) CUDA_SAFE_CALL(cudaFree(m_verlet_vert_bvs));
        m_verlet_vert_cap = (int)vertexNum;
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_verlet_vert_bvs, (size_t)m_verlet_vert_cap * sizeof(AABB)));
    }
    if(!m_verlet_miss_dev)
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_verlet_miss_dev, sizeof(int)));

    (void)disp;
    const double verlet_pad = m_verlet_pad_scale * d_sqrt;
    const double gapl_pad   = (gapl + 2.0 * verlet_pad) * (1.0 + 1e-7) + 1e-12;

    recordVerletVertBvs(_vertexes, _moveDir, alpha, alpha_dev, m_verlet_vert_bvs, verlet_pad,
                        vertexNum, cudaStreamPerThread);
    buildBVH_FULLCCD(alpha, alpha_dev);
    buildFullCP(alpha, alpha_dev, gapl_pad);
    if(s_verlet_stats)
    {
        ++s_vmiss;
        if((s_vhit + s_vmiss + s_vbyp) % 200 == 0)
            printf("[verlet-stats] hit=%lld miss=%lld ovf=%lld byp=%lld pad=%.2f pairs=%u\n",
                   s_vhit, s_vmiss, s_vovf, s_vbyp, m_verlet_pad_scale, h_ccd_cpNum);
    }

    if(h_ccd_cpNum <= kVerletMaxPairs)
    {
        m_verlet_count = h_ccd_cpNum;
        m_verlet_gapl  = gapl;
        m_verlet_valid = true;
        if(m_verlet_count > 0)
        {
            if((int)m_verlet_count > m_verlet_cap)
            {
                if(m_verlet_pairs)      CUDA_SAFE_CALL(cudaFree(m_verlet_pairs));
                if(m_verlet_ee_obj_idx) CUDA_SAFE_CALL(cudaFree(m_verlet_ee_obj_idx));
                m_verlet_cap = (int)(m_verlet_count + m_verlet_count / 2) + 64;
                CUDA_SAFE_CALL(cudaMalloc((void**)&m_verlet_pairs, (size_t)m_verlet_cap * sizeof(int4)));
                CUDA_SAFE_CALL(cudaMalloc((void**)&m_verlet_ee_obj_idx, (size_t)m_verlet_cap * sizeof(uint32_t)));
            }
            CUDA_SAFE_CALL(cudaMemcpyAsync(m_verlet_pairs, _ccd_collisonPairs,
                                           (size_t)m_verlet_count * sizeof(int4),
                                           cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            if(m_ccd_ee_obj_idx)
            {
                CUDA_SAFE_CALL(cudaMemcpyAsync(m_verlet_ee_obj_idx, m_ccd_ee_obj_idx,
                                               (size_t)m_verlet_count * sizeof(uint32_t),
                                               cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            }
        }
        run_judge_with_grow();
    }
    else
    {
        if(s_verlet_stats) ++s_vovf;
        // Dense mesh pair explosion: back off pad scale and immediately trim back to tight `gapl`
        m_verlet_pad_scale *= 0.5;
        if(m_verlet_pad_scale < 0.5)
            m_verlet_pad_scale = 0.0;
        m_verlet_valid = false;
        m_verlet_count = 0;
        buildFullCP(alpha, alpha_dev, gapl);
    }
}


// [multi-env determinism] d_bvh_vertexes = _vertexes + d_env_offset (no-op when offset=0).
__global__ void _addEnvOffset(double3* out, const double3* v, const double3* off, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    out[i].x = v[i].x + off[i].x;
    out[i].y = v[i].y + off[i].y;
    out[i].z = v[i].z + off[i].z;
}

void GIPC::buildBVH()
{
    if(m_skip_all_collision)
        return;
    // [multi-env P2] per-env mode builds trees inside buildCP (per-env loop); skip the merged build.
    if(m_perenv_bvh && m_perenv_bvh_groups > 0)
        return;
    if(m_has_env_offset)
    {
        int bs = 256, gs = (vertexNum + bs - 1) / bs;
        _addEnvOffset<<<gs, bs>>>(d_bvh_vertexes, _vertexes, d_env_offset, vertexNum);
    }
    if(!m_aux_stream)
        CUDA_SAFE_CALL(cudaStreamCreate(&m_aux_stream));
    if(!m_aux_reset_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_aux_reset_event, cudaEventDisableTiming));
    if(!m_aux_done_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_aux_done_event, cudaEventDisableTiming));

    static const bool s_no_refit = [] {
        const char* e = getenv("STIFF_NO_BVH_REFIT");
        return e && e[0] && e[0] != '0';
    }();
    const bool do_refit = !s_no_refit && !m_liquid
                       && (m_bvh_updates_in_frame > 0)
                       && ((m_bvh_updates_in_frame & 7) != 0)
                       && bvh_f.can_refit() && bvh_e.can_refit();

    static const bool s_no_bvh_graph = [] {
        const char* e = getenv("STIFF_BVH_GRAPH");
        return e && e[0] == '0';
    }();
    static const bool s_spmv_det = (getenv("STIFF_SPMV_DET") != nullptr);
    const bool can_graph = !s_no_bvh_graph && !s_spmv_det && !m_liquid
                        && !bvh_f._active_idx && !bvh_e._active_idx
                        && (bvh_f.face_number > 0) && (bvh_e.edge_number > 0)
                        && bvh_f._scene_valid
                        && (bvh_f._sort_tmp != nullptr) && (bvh_e._sort_tmp != nullptr)
                        && ((int)bvh_f.face_number <= bvh_f._sort_cap)
                        && ((int)bvh_e.edge_number <= bvh_e._sort_cap)
                        && (!do_refit || (bvh_f.can_refit() && bvh_e.can_refit()));

    if(can_graph)
    {
        auto mix64 = [](uint64_t& h, uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        uint64_t h0 = 0x517cc1b727220a95ULL;
        uint64_t h1 = 0x94d049bb133111ebULL;
        auto add_ptr = [&](const void* p) {
            uint64_t v = reinterpret_cast<uintptr_t>(p);
            mix64(h0, v);
            mix64(h1, v ^ 0xa0761d6478bd642fULL);
        };
        auto add_u64 = [&](uint64_t v) {
            mix64(h0, v);
            mix64(h1, v * 0x2545f4914f6cdd1dULL);
        };
        add_u64((uint64_t)vertexNum);
        add_u64((uint64_t)m_has_env_offset);
        add_ptr(_vertexes); add_ptr(d_bvh_vertexes); add_ptr(d_env_offset);
        add_ptr(bvh_f._vertexes); add_ptr(bvh_f._faces); add_ptr(bvh_f._bvs);
        add_ptr(bvh_f._tempLeafBox); add_ptr(bvh_f._nodes); add_ptr(bvh_f._MChash);
        add_ptr(bvh_f._indices); add_ptr(bvh_f._meta); add_ptr(bvh_f._flags);
        add_ptr(bvh_f._bodyId); add_ptr(bvh_f._btype); add_ptr(bvh_f._collision_skip_matrix);
        add_ptr(bvh_f._sort_tmp); add_ptr(bvh_f._mch_alt); add_ptr(bvh_f._idx_alt);
        add_ptr(bvh_f.m_prim_env); add_ptr(bvh_f.m_prim_localid); add_ptr(bvh_f.m_env_offset);
        add_ptr(bvh_f.m_prim_v0); add_ptr(bvh_f.m_node_env);
        add_u64((uint64_t)bvh_f.face_number); add_u64((uint64_t)bvh_f._collision_body_count);
        add_ptr(bvh_e._vertexes); add_ptr(bvh_e._edges); add_ptr(bvh_e._bvs);
        add_ptr(bvh_e._tempLeafBox); add_ptr(bvh_e._nodes); add_ptr(bvh_e._MChash);
        add_ptr(bvh_e._indices); add_ptr(bvh_e._meta); add_ptr(bvh_e._flags);
        add_ptr(bvh_e._bodyId); add_ptr(bvh_e._btype); add_ptr(bvh_e._collision_skip_matrix);
        add_ptr(bvh_e._sort_tmp); add_ptr(bvh_e._mch_alt); add_ptr(bvh_e._idx_alt);
        add_ptr(bvh_e.m_prim_env); add_ptr(bvh_e.m_prim_localid); add_ptr(bvh_e.m_env_offset);
        add_ptr(bvh_e.m_prim_v0); add_ptr(bvh_e.m_node_env);
        add_u64((uint64_t)bvh_e.edge_number); add_u64((uint64_t)bvh_e._collision_body_count);

        cudaGraphExec_t& exec = do_refit ? m_bvh_refit_exec : m_bvh_construct_exec;
        uint64_t*        sig  = do_refit ? m_bvh_refit_sig  : m_bvh_construct_sig;
        if(!exec || sig[0] != h0 || sig[1] != h1)
        {
            if(exec)
            {
                CUDA_SAFE_CALL(cudaGraphExecDestroy(exec));
                exec = nullptr;
            }
            if(!m_bvh_graph_stream)
                CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_bvh_graph_stream, cudaStreamNonBlocking));
            if(!m_bvh_aux_stream)
                CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_bvh_aux_stream, cudaStreamNonBlocking));
            if(!m_bvh_fork_ev)
                CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_bvh_fork_ev, cudaEventDisableTiming));
            if(!m_bvh_join_ev)
                CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_bvh_join_ev, cudaEventDisableTiming));

            cudaGraph_t graph = nullptr;
            CUDA_SAFE_CALL(cudaStreamBeginCapture(m_bvh_graph_stream, cudaStreamCaptureModeThreadLocal));
            CUDA_SAFE_CALL(cudaEventRecord(m_bvh_fork_ev, m_bvh_graph_stream));
            CUDA_SAFE_CALL(cudaStreamWaitEvent(m_bvh_aux_stream, m_bvh_fork_ev, 0));
            if(do_refit)
            {
                bvh_f.Refit(m_bvh_graph_stream);
                bvh_e.Refit(m_bvh_aux_stream);
            }
            else
            {
                bvh_f.Construct(m_bvh_graph_stream);
                bvh_e.Construct(m_bvh_aux_stream);
            }
            CUDA_SAFE_CALL(cudaEventRecord(m_bvh_join_ev, m_bvh_aux_stream));
            CUDA_SAFE_CALL(cudaStreamWaitEvent(m_bvh_graph_stream, m_bvh_join_ev, 0));
            CUDA_SAFE_CALL(cudaStreamEndCapture(m_bvh_graph_stream, &graph));
            CUDA_SAFE_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_SAFE_CALL(cudaGraphDestroy(graph));
            sig[0] = h0;
            sig[1] = h1;
        }
        CUDA_SAFE_CALL(cudaGraphLaunch(exec, cudaStreamPerThread));
        if(!do_refit)
        {
            bvh_f._built_leaf_count = (int)bvh_f.face_number;
            bvh_f._built_active_idx = nullptr;
            bvh_e._built_leaf_count = (int)bvh_e.edge_number;
            bvh_e._built_active_idx = nullptr;
        }
    }
    else
    {
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_reset_event, cudaStreamPerThread));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_aux_stream, m_aux_reset_event, 0));
        if(do_refit)
        {
            bvh_f.Refit(0);
            bvh_e.Refit(m_aux_stream);
        }
        else
        {
            bvh_f.Construct(0);
            bvh_e.Construct(m_aux_stream);
        }
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_done_event, m_aux_stream));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(cudaStreamPerThread, m_aux_done_event, 0));
    }
    ++m_bvh_updates_in_frame;
}

// [multi-env cross-env DIAGNOSTIC] scatter a per-vertex buffer into [env*maxL + localid] for
// env0/env1, so the host can compare corresponding entries (identical envs ⇒ should be equal).
__global__ void _xenv_scatter(const double3* buf, const int* p2g, const int* lid,
                              double* out, int maxL, int n)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if(v >= n) return;
    int g = p2g[v];
    if(g < 0 || g > 1) return;
    int L = lid[v];
    if(L < 0 || L >= maxL) return;
    out[((size_t)g * maxL + L) * 3 + 0] = buf[v].x;
    out[((size_t)g * maxL + L) * 3 + 1] = buf[v].y;
    out[((size_t)g * maxL + L) * 3 + 2] = buf[v].z;
}
// [xenv] classify each contact pair: intra-env0 / intra-env1 / cross-env / other. Decodes the
// first two vertices of the int4 pair (gv = c>=0 ? c : -c-1) and compares their groups.
__global__ void _xenv_paircount(const int4* pairs, const int* p2g, int n,
                                int* cnt_g0, int* cnt_g1, int* cross, int* other)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int4 p = pairs[i];
    int gv0 = (p.x >= 0) ? p.x : (-p.x - 1);
    int gv1 = (p.y >= 0) ? p.y : (-p.y - 1);
    int g0 = p2g[gv0];
    int g1 = p2g[gv1];
    if(g0 != g1)        atomicAdd(cross, 1);
    else if(g0 == 0)    atomicAdd(cnt_g0, 1);
    else if(g0 == 1)    atomicAdd(cnt_g1, 1);
    else                atomicAdd(other, 1);
}
void GIPC::xenvPairClassify(const int4* pairs, int n, const char* label)
{
    if(!getenv("STIFF_XENV") || !m_d_p2g || n <= 0) return;
    static int* d4 = nullptr;
    if(!d4) CUDA_SAFE_CALL(cudaMalloc((void**)&d4, 4 * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(d4, 0, 4 * sizeof(int)));
    int bs = 256, gs = (n + bs - 1) / bs;
    _xenv_paircount<<<gs, bs>>>(pairs, m_d_p2g, n, d4 + 0, d4 + 1, d4 + 2, d4 + 3);
    int h[4]; CUDA_SAFE_CALL(cudaMemcpy(h, d4, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    printf("[xenv]   %s: intra-env0=%d intra-env1=%d CROSS-env=%d other=%d (total=%d)\n",
           label, h[0], h[1], h[2], h[3], n);
}
// max |env0[k]-env1[k]| over corresponding (local-id) vertices. Builds the local-id map once.
double GIPC::xenvDiff(const double3* buf, const char* label)
{
    if(!getenv("STIFF_XENV") || !m_d_p2g) return -1.0;
    if(!m_xenv_ready)
    {
        std::vector<int> p2g(vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(p2g.data(), m_d_p2g, vertexNum * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> lid(vertexNum, -1), cnt(2, 0);
        for(int v = 0; v < vertexNum; v++)
        { int g = p2g[v]; if(g == 0 || g == 1) lid[v] = cnt[g]++; }
        m_xenv_maxlocal = (cnt[0] > cnt[1]) ? cnt[0] : cnt[1];
        printf("[xenv] env0=%d env1=%d verts (maxlocal=%d)\n", cnt[0], cnt[1], m_xenv_maxlocal);
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_xenv_lid, vertexNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemcpy(d_xenv_lid, lid.data(), vertexNum * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_xenv_buf, (size_t)2 * m_xenv_maxlocal * 3 * sizeof(double)));
        m_xenv_ready = true;
    }
    CUDA_SAFE_CALL(cudaMemset(d_xenv_buf, 0, (size_t)2 * m_xenv_maxlocal * 3 * sizeof(double)));
    { int bs = 256, gs = (vertexNum + bs - 1) / bs;
      _xenv_scatter<<<gs, bs>>>(buf, m_d_p2g, d_xenv_lid, d_xenv_buf, m_xenv_maxlocal, vertexNum); }
    std::vector<double> h((size_t)2 * m_xenv_maxlocal * 3);
    CUDA_SAFE_CALL(cudaMemcpy(h.data(), d_xenv_buf, h.size() * sizeof(double), cudaMemcpyDeviceToHost));
    double mx = 0.0; int worst = -1;
    for(int L = 0; L < m_xenv_maxlocal; L++)
        for(int c = 0; c < 3; c++)
        { double d = fabs(h[((size_t)0 * m_xenv_maxlocal + L) * 3 + c] - h[((size_t)1 * m_xenv_maxlocal + L) * 3 + c]);
          if(d > mx) { mx = d; worst = L; } }
    // [env-det dbg] identify the worst lid: env0 global vert + btype (boundary/driven vs free).
    // STIFF_XENV_ID: build env0 lid→vert inverse once, report on first nonzero diff.
    if(getenv("STIFF_XENV_ID") && worst >= 0 && mx > 0.0)
    {
        static std::vector<int> inv;
        if(inv.empty())
        {
            inv.assign(m_xenv_maxlocal, -1);
            std::vector<int> hp(vertexNum), hl(vertexNum);
            CUDA_SAFE_CALL(cudaMemcpy(hp.data(), m_d_p2g, (size_t)vertexNum*sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(hl.data(), d_xenv_lid, (size_t)vertexNum*sizeof(int), cudaMemcpyDeviceToHost));
            for(int v=0; v<vertexNum; v++) if(hp[v]==0 && hl[v]>=0 && hl[v]<m_xenv_maxlocal) inv[hl[v]]=v;
        }
        printf("[xenv-id] %-20s worst lid=%d -> env0 global vert=%d (vertexNum=%d)\n",
               label, worst, inv[worst], vertexNum);
    }
    printf("[xenv] %-22s maxdiff %.6e  (worst lid=%d)\n", label, mx, worst);
    return mx;
}

// [multi-env P2 / per-env BVH] primitive→env via the first vertex's group.
__global__ void _prim_env_f(const uint3* faces, const int* p2g, int* env, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    env[i] = p2g[faces[i].x];
}
__global__ void _prim_env_e(const uint2* edges, const int* p2g, int* env, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    env[i] = p2g[edges[i].x];
}
// P1: group faces/edges by env (host, one-time; topology static) → env-contiguous _active_idx.
static void _build_perenv_list(const int* d_env, int n, int NG,
                               int*& d_idx, std::vector<int>& off, std::vector<int>& cnt,
                               const std::vector<uint64_t>* key = nullptr)
{
    std::vector<int> h_env(n);
    CUDA_SAFE_CALL(cudaMemcpy(h_env.data(), d_env, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost));
    off.assign(NG, 0);
    cnt.assign(NG, 0);
    int ungrouped = 0;
    for(int i = 0; i < n; i++) { int e = h_env[i]; if(e >= 0 && e < NG) cnt[e]++; else ungrouped++; }
    int acc = 0;
    for(int e = 0; e < NG; e++) { off[e] = acc; acc += cnt[e]; }
    std::vector<int> idx(acc), cur(off);
    for(int i = 0; i < n; i++) { int e = h_env[i]; if(e >= 0 && e < NG) idx[cur[e]++] = i; }
    // [env-det BVH] order each env's active list by an ENV-LOCAL key so ALL envs share an identical
    // local prim ordering (mirror) ⇒ the per-env Construct sees identical inputs ⇒ identical trees.
    // (default builds in ascending global-prim order, which is NOT env-mirror for co-located envs.)
    if(key && getenv("STIFF_BVH_ENVDET"))
        for(int e = 0; e < NG; e++)
        { int s = off[e], c = cnt[e];
          std::sort(idx.begin() + s, idx.begin() + s + c,
                    [&](int a, int b){ return (*key)[a] < (*key)[b]; }); }
    if(ungrouped) printf("[perenv-bvh] WARNING %d/%d prims ungrouped (env<0) — excluded from per-env BVH\n", ungrouped, n);
    if(d_idx) CUDA_SAFE_CALL(cudaFree(d_idx));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_idx, (size_t)(acc > 0 ? acc : 1) * sizeof(int)));
    if(acc) CUDA_SAFE_CALL(cudaMemcpy(d_idx, idx.data(), (size_t)acc * sizeof(int), cudaMemcpyHostToDevice));
}
// [env-det] enable env-major Morton on the MERGED BVH: compute per-prim env id (p2g of the prim's
// first vertex) once, point the BVHs at it, and turn on the env-major sort key. Co-located identical
// envs then build env-blocked (mirror) trees ⇒ env-symmetric broad-phase enumeration.
void GIPC::enableEnvMajorBVH(const int* p2g)
{
    if(!p2g || d_face_env) return;   // once
    m_d_p2g = p2g;
    int nF = (int)bvh_f.face_number, nE = (int)bvh_e.edge_number;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_face_env, (size_t)nF * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_edge_env, (size_t)nE * sizeof(int)));
    { int bs=256, gs=(nF+bs-1)/bs; _prim_env_f<<<gs,bs>>>(bvh_f._faces, p2g, d_face_env, nF); }
    { int bs=256, gs=(nE+bs-1)/bs; _prim_env_e<<<gs,bs>>>(bvh_e._edges, p2g, d_edge_env, nE); }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    bvh_f.m_prim_env = d_face_env;
    bvh_e.m_prim_env = d_edge_env;
    // [env-det] Morton low-bits tie-break = a MIRROR key derived from the prim's env-LOCAL VERTEX ids
    // (the env-local vertex id IS mirror across identical envs; the global prim/edge numbering is NOT).
    // env-local vert id = rank of a vertex among its env's verts by ascending global index.
    std::vector<int> hp2(vertexNum);
    CUDA_SAFE_CALL(cudaMemcpy(hp2.data(), p2g, (size_t)vertexNum*sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> vloc(vertexNum, 0); { std::vector<int> ec;
        for(int v=0;v<vertexNum;v++){ int g=hp2[v]; if(g<0) continue; if(g>=(int)ec.size()) ec.resize(g+1,0); vloc[v]=ec[g]++; } }
    std::vector<uint3> hf(nF); std::vector<uint2> he(nE);
    CUDA_SAFE_CALL(cudaMemcpy(hf.data(), bvh_f._faces, (size_t)nF*sizeof(uint3), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(he.data(), bvh_e._edges, (size_t)nE*sizeof(uint2), cudaMemcpyDeviceToHost));
    std::vector<int> floc(nF), eloc(nE);
    for(int i=0;i<nE;i++){ int a=vloc[he[i].x], b=vloc[he[i].y]; int lo=a<b?a:b, hi=a<b?b:a;
        eloc[i] = (lo<<13)|hi; }                              // 2×13-bit env-local vert ids (verts/env<8192)
    for(int i=0;i<nF;i++){ int a=vloc[hf[i].x],b=vloc[hf[i].y],c=vloc[hf[i].z];
        if(a>b){int t=a;a=b;b=t;} if(b>c){int t=b;b=c;c=t;} if(a>b){int t=a;a=b;b=t;}
        floc[i] = (int)((((uint64_t)a*9973u + b)*9973u + c) & 0x3FFFFFFu); }  // mirror hash (26-bit)
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_face_localid,(size_t)nF*sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_edge_localid,(size_t)nE*sizeof(int)));
    CUDA_SAFE_CALL(cudaMemcpy(d_face_localid,floc.data(),(size_t)nF*sizeof(int),cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_edge_localid,eloc.data(),(size_t)nE*sizeof(int),cudaMemcpyHostToDevice));
    bvh_f.m_prim_localid = d_face_localid;
    bvh_e.m_prim_localid = d_edge_localid;
    // [env-det] static per-prim first-vertex index so _calcMChash can subtract the LIVE per-env world
    // offset (d_env_offset is populated per-frame, AFTER this once-call) ⇒ Morton computed in the
    // local frame ⇒ mirror trees, while spacing>0 is kept for broad-phase efficiency.
    std::vector<uint32_t> fv0(nF), ev0(nE);
    for(int i=0;i<nF;i++) fv0[i]=hf[i].x;
    for(int i=0;i<nE;i++) ev0[i]=he[i].x;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_face_v0,(size_t)nF*sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_edge_v0,(size_t)nE*sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMemcpy(d_face_v0,fv0.data(),(size_t)nF*sizeof(uint32_t),cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_edge_v0,ev0.data(),(size_t)nE*sizeof(uint32_t),cudaMemcpyHostToDevice));
    bvh_f.m_env_offset = d_env_offset; bvh_f.m_prim_v0 = d_face_v0;
    bvh_e.m_env_offset = d_env_offset; bvh_e.m_prim_v0 = d_edge_v0;
    set_bvh_envmajor(1);
    printf("[env-major-bvh] enabled: %d faces, %d edges\n", nF, nE);
}
void GIPC::buildPerEnvBVHIndex(int NG, const int* p2g)
{
    m_perenv_bvh_groups = NG;
    int nF = (int)bvh_f.face_number, nE = (int)bvh_e.edge_number;
    int *d_fenv = nullptr, *d_eenv = nullptr;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_fenv, (size_t)nF * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_eenv, (size_t)nE * sizeof(int)));
    { int bs = 256, gs = (nF + bs - 1) / bs; _prim_env_f<<<gs, bs>>>(bvh_f._faces, p2g, d_fenv, nF); }
    { int bs = 256, gs = (nE + bs - 1) / bs; _prim_env_e<<<gs, bs>>>(bvh_e._edges, p2g, d_eenv, nE); }
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    // [env-det BVH] per-prim ENV-LOCAL sort key = packed sorted env-local vertex ids. Env-local id =
    // rank of a vertex among its env's vertices by ascending GLOBAL index (mirror across identical
    // envs, proven by xenvDiff call#0==0). Used to canonicalize the per-env active-list ordering.
    std::vector<uint64_t> fkey, ekey;
    if(getenv("STIFF_BVH_ENVDET"))
    {
        std::vector<int> hp2g(vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(hp2g.data(), p2g, (size_t)vertexNum * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> vloc(vertexNum, 0); std::vector<int> ec(NG, 0);
        for(int v = 0; v < vertexNum; v++){ int g = hp2g[v]; if(g >= 0 && g < NG) vloc[v] = ec[g]++; }
        auto pack3 = [](uint64_t a, uint64_t b, uint64_t c){
            uint64_t lo=a<b?a:b, hi=a<b?b:a; if(c<lo){uint64_t t=lo;lo=c;c=t;} if(c<hi){uint64_t t=hi;hi=c;c=t;}
            return (lo<<40)|(hi<<20)|c; };
        std::vector<uint3> hf(nF); std::vector<uint2> he(nE);
        CUDA_SAFE_CALL(cudaMemcpy(hf.data(), bvh_f._faces, (size_t)nF*sizeof(uint3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(he.data(), bvh_e._edges, (size_t)nE*sizeof(uint2), cudaMemcpyDeviceToHost));
        fkey.resize(nF); ekey.resize(nE);
        for(int i=0;i<nF;i++) fkey[i]=pack3(vloc[hf[i].x],vloc[hf[i].y],vloc[hf[i].z]);
        for(int i=0;i<nE;i++){ uint64_t a=vloc[he[i].x],b=vloc[he[i].y]; ekey[i]=(a<b)?((a<<20)|b):((b<<20)|a); }
    }
    _build_perenv_list(d_fenv, nF, NG, d_perenv_face_idx, h_perenv_face_off, h_perenv_face_cnt, fkey.empty()?nullptr:&fkey);
    _build_perenv_list(d_eenv, nE, NG, d_perenv_edge_idx, h_perenv_edge_off, h_perenv_edge_cnt, ekey.empty()?nullptr:&ekey);
    CUDA_SAFE_CALL(cudaFree(d_fenv));
    CUDA_SAFE_CALL(cudaFree(d_eenv));
    int tf = 0, te = 0;
    h_perenv_active.clear();
    for(int e = 0; e < NG; e++)
    {
        tf += h_perenv_face_cnt[e]; te += h_perenv_edge_cnt[e];
        if(h_perenv_face_cnt[e] > 0 || h_perenv_edge_cnt[e] > 0) h_perenv_active.push_back(e);
    }
    printf("[perenv-bvh] built per-env index: NG=%d active=%zu faces %d/%d edges %d/%d\n",
           NG, h_perenv_active.size(), tf, nF, te, nE);
}

// P2: per-env Construct+Detect on LOCAL _vertexes (full precision, per-env identical, no cross-
// env candidates) — replaces buildBVH()+buildCP() when m_perenv_bvh. Pairs append to the shared
// _collisonPairs via the atomic _cpNum (env-order-independent, consumers iterate 0..h_cpNum[0]).
// [perenv-parallel #1] allocate K scratch sets (face + edge sized) + K streams (once).
void GIPC::allocPerEnvPool(int K)
{
    if(m_pool_K >= K) return;
    int nF = (int)bvh_f.face_number, nE = (int)bvh_e.edge_number;
    m_pool_f.resize(K); m_pool_e.resize(K);
    // [perenv-parallel #2] per-slot cub sort scratch, pre-sized to the FULL prim count so the
    // in-loop ensure_sort_scratch never reallocates (pointer stability across swapIn/restore).
    auto allocSort = [](GIPC::BvhScratch& s, int cap)
    {
        if(s.sort_tmp) return;
        size_t bytes = 0;
        cub::DeviceRadixSort::SortPairs((void*)nullptr, bytes, (const uint64_t*)nullptr,
                                        (uint64_t*)nullptr, (const uint32_t*)nullptr,
                                        (uint32_t*)nullptr, cap, 0, 64);
        CUDA_SAFE_CALL(cudaMalloc(&s.sort_tmp, bytes));
        CUDA_SAFE_CALL(cudaMalloc((void**)&s.mch_alt, (size_t)cap * sizeof(uint64_t)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&s.idx_alt, (size_t)cap * sizeof(uint32_t)));
        s.sort_bytes = bytes; s.sort_cap = cap;
    };
    for(int k = 0; k < K; ++k)
    {
        if(!m_pool_f[k].nodes) { BvhScratch& s = m_pool_f[k];
            const size_t nf_node = nF > 0 ? (size_t)(2 * nF - 1) : 1;
            const size_t nf_leaf = nF > 0 ? (size_t)nF : 1;
            const size_t nf_int  = nF > 1 ? (size_t)(nF - 1) : 1;
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.nodes,nf_node*sizeof(Node)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.meta,nf_node*sizeof(NodeMeta)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.bvs,nf_node*sizeof(AABB)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.mch,nf_leaf*sizeof(uint64_t)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.idx,nf_leaf*sizeof(uint32_t)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.tmp,nf_leaf*sizeof(AABB)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.flags,nf_int*sizeof(uint32_t)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.node_env,nf_node*sizeof(int)));
            allocSort(s, nF > 0 ? nF : 1); }
        if(!m_pool_e[k].nodes) { BvhScratch& s = m_pool_e[k];
            const size_t ne_node = nE > 0 ? (size_t)(2 * nE - 1) : 1;
            const size_t ne_leaf = nE > 0 ? (size_t)nE : 1;
            const size_t ne_int  = nE > 1 ? (size_t)(nE - 1) : 1;
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.nodes,ne_node*sizeof(Node)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.meta,ne_node*sizeof(NodeMeta)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.bvs,ne_node*sizeof(AABB)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.mch,ne_leaf*sizeof(uint64_t)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.idx,ne_leaf*sizeof(uint32_t)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.tmp,ne_leaf*sizeof(AABB)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.flags,ne_int*sizeof(uint32_t)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&s.node_env,ne_node*sizeof(int)));
            allocSort(s, nE > 0 ? nE : 1); }
    }
    m_pool_streams.resize(K);
    for(int k = 0; k < K; ++k) CUDA_SAFE_CALL(cudaStreamCreate(&m_pool_streams[k]));
    m_pool_K = K;
}

void GIPC::buildBVH_and_CP_perenv(double dHat)
{
    if(m_skip_all_collision) return;
    int NG = m_perenv_bvh_groups;
    // point the BVH at LOCAL verts (the whole reason this kills cross-env divergence)
    double3* saved_f = bvh_f._vertexes;
    double3* saved_e = bvh_e._vertexes;
    bvh_f._vertexes = _vertexes;
    bvh_e._vertexes = _vertexes;
    (void)NG;
    bool skipF = getenv("STIFF_SKIP_F"), skipE = getenv("STIFF_SKIP_E");  // [decomp] per-env skips
    // [perenv-parallel #1] STIFF_PERENV_PAR: run envs concurrently on a K-stream scratch pool.
    // Value-aware (=0 disables) — isolated mode defaults it ON via the Python resolver.
    const char* _pe_par = getenv("STIFF_PERENV_PAR");
    bool par = _pe_par && atoi(_pe_par) != 0;
    int  K   = 1;
    if(par) { int cap = getenv("STIFF_PERENV_K") ? atoi(getenv("STIFF_PERENV_K")) : 8;  // concurrency cap
              K = (int)h_perenv_active.size(); if(K > cap) K = cap; if(K < 1) K = 1; allocPerEnvPool(K); }
    // snapshot bvh scratch so we can point-swap per env + restore at the end.
    BvhScratch of{bvh_f._nodes,bvh_f._meta,bvh_f._bvs,bvh_f._MChash,bvh_f._indices,bvh_f._tempLeafBox,bvh_f._flags,bvh_f.m_node_env,
                  bvh_f._sort_tmp,bvh_f._sort_tmp_bytes,bvh_f._mch_alt,bvh_f._idx_alt,bvh_f._sort_cap};
    BvhScratch oe{bvh_e._nodes,bvh_e._meta,bvh_e._bvs,bvh_e._MChash,bvh_e._indices,bvh_e._tempLeafBox,bvh_e._flags,bvh_e.m_node_env,
                  bvh_e._sort_tmp,bvh_e._sort_tmp_bytes,bvh_e._mch_alt,bvh_e._idx_alt,bvh_e._sort_cap};
    auto swapIn = [](lbvh& b, BvhScratch& s){ b._nodes=s.nodes; b._meta=s.meta; b._bvs=s.bvs; b._MChash=s.mch;
        b._indices=s.idx; b._tempLeafBox=s.tmp; b._flags=s.flags; b.m_node_env=s.node_env;
        b._sort_tmp=s.sort_tmp; b._sort_tmp_bytes=s.sort_bytes;   // [perenv-parallel #2]
        b._mch_alt=s.mch_alt; b._idx_alt=s.idx_alt; b._sort_cap=s.sort_cap;
        b._built_leaf_count=0; b._built_active_idx=nullptr; };
  perenv_redo:
    CUDA_SAFE_CALL(cudaMemset(_cpNum, 0, 5 * sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMemset(_gpNum, 0, sizeof(uint32_t)));
    // [FIX] memsets are on DEFAULT stream; per-env detects on POOL streams. Sync once so the zero is
    // globally visible before any pool-stream detect atomicAdds to _cpNum (else garbage slot -> OOB).
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    int i = 0;
    for(int e : h_perenv_active)
    {
        cudaStream_t st = par ? m_pool_streams[i % K] : (cudaStream_t)0;
        if(h_perenv_face_cnt[e] > 0 && !skipF)
        {
            if(par) swapIn(bvh_f, m_pool_f[i % K]);
            bvh_f._active_idx        = d_perenv_face_idx + h_perenv_face_off[e];
            bvh_f.face_number_active = h_perenv_face_cnt[e];
            bvh_f.Construct(st);
            bvh_f.SelfCollitionDetect(dHat, st);
        }
        if(h_perenv_edge_cnt[e] > 0 && !skipE)
        {
            if(par) swapIn(bvh_e, m_pool_e[i % K]);
            bvh_e._active_idx        = d_perenv_edge_idx + h_perenv_edge_off[e];
            bvh_e.face_number_active = h_perenv_edge_cnt[e];  // base member reused as edge active count
            bvh_e.Construct(st);
            bvh_e.SelfCollitionDetect(dHat, st);
        }
        ++i;
    }
    if(par) { for(int k = 0; k < K; ++k) CUDA_SAFE_CALL(cudaStreamSynchronize(m_pool_streams[k]));
              swapIn(bvh_f, of); swapIn(bvh_e, oe); }  // restore original scratch
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    std::memcpy(h_cpNum, m_h_mailbox->cp_gp_buf, 5 * sizeof(uint32_t));
    // [perenv-parallel #1 FIX] the per-env path (like the merged path) MUST grow the pair buffers on
    // overflow + redo — else at large N the pair count exceeds the cap and consumers (line-search,
    // gradient) read OOB → illegal access. Per-env DCD fills BOTH _collisonPairs and _ccd_collisonPairs
    // (1:1), so grow both. Emits past cap went to the trash slot, so nothing was corrupted.
    if((int)h_cpNum[0] > MAX_COLLITION_PAIRS_NUM || (int)h_cpNum[0] > MAX_CCD_COLLITION_PAIRS_NUM)
    {
        int newcap = (int)(h_cpNum[0] + h_cpNum[0] / 2) + 1;
        printf("[perenv DCD-grow] h_cpNum=%u > cap(dcd=%d,ccd=%d) -> grow to %d, redo\n",
               h_cpNum[0], MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM, newcap);
        CUDA_SAFE_CALL(cudaFree(_collisonPairs));
        CUDA_SAFE_CALL(cudaFree(_MatIndex));
        CUDA_SAFE_CALL(cudaFree(_ccd_collisonPairs));
        if(m_ccd_ee_obj_idx) CUDA_SAFE_CALL(cudaFree(m_ccd_ee_obj_idx));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_collisonPairs,     ((size_t)newcap + 1) * sizeof(int4)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_MatIndex,          ((size_t)newcap + 1) * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_ccd_collisonPairs, ((size_t)newcap + 1) * sizeof(int4)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_ccd_ee_obj_idx,   ((size_t)newcap + 1) * sizeof(uint32_t)));
        MAX_COLLITION_PAIRS_NUM     = newcap;
        if(newcap > MAX_CCD_COLLITION_PAIRS_NUM) MAX_CCD_COLLITION_PAIRS_NUM = newcap;
        bvh_f._collisionPair     = bvh_e._collisionPair     = _collisonPairs;
        bvh_f._ccd_collisionPair = bvh_e._ccd_collisionPair = _ccd_collisonPairs;
        bvh_e._ccd_ee_obj_idx    = m_ccd_ee_obj_idx;
        bvh_f._MatIndex          = bvh_e._MatIndex          = _MatIndex;
        set_emit_caps(MAX_COLLITION_PAIRS_NUM, MAX_CCD_COLLITION_PAIRS_NUM);
        goto perenv_redo;
    }
    bvh_f._active_idx = nullptr; bvh_f.face_number_active = 0; bvh_f._built_leaf_count = 0;
    bvh_e._active_idx = nullptr; bvh_e.face_number_active = 0; bvh_e._built_leaf_count = 0;
    bvh_f._vertexes = saved_f;
    bvh_e._vertexes = saved_e;
    CUDA_SAFE_CALL(cudaMemsetAsync(_gdCollapse, 0, sizeof(int), 0));  // [d-floor fail-fast] reset per detection
    if(!getenv("STIFF_SKIP_GRND")) GroundCollisionDetect();
    {   // [9d28824-port] one 6-int D2H
        uint32_t cp_gp_buf[6];
        { ensureHostMailbox(); CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->cp_gp_buf, _cpNum, 6 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread)); syncHostMailbox(); std::memcpy(cp_gp_buf, m_h_mailbox->cp_gp_buf, 6 * sizeof(uint32_t)); }
        memcpy(h_cpNum, cp_gp_buf, 5 * sizeof(uint32_t));
        h_gpNum = cp_gp_buf[5];
    }

    snapshotDcdCcdPairs();   // [narrow-self snapshot] per-env DCD exit (see merged exit)
    throwIfGroundDistanceInvalid();
}

AABB* GIPC::calcuMaxSceneSize()
{
    return bvh_f.getSceneSize();
}

void GIPC::buildBVH_FULLCCD(const double& alpha, const double* alpha_dev)
{
    if(m_skip_all_collision)
        return;
    // [multi-env P2] per-env mode builds swept trees inside buildFullCP; skip merged build.
    if(m_perenv_bvh && m_perenv_bvh_groups > 0)
        return;
    if(m_has_env_offset)
    {
        int bs = 256, gs = (vertexNum + bs - 1) / bs;
        _addEnvOffset<<<gs, bs>>>(d_bvh_vertexes, _vertexes, d_env_offset, vertexNum);
    }
    if(!m_aux_stream)
        CUDA_SAFE_CALL(cudaStreamCreate(&m_aux_stream));
    if(!m_aux_reset_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_aux_reset_event, cudaEventDisableTiming));
    if(!m_aux_done_event)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_aux_done_event, cudaEventDisableTiming));

    static const bool s_no_refit = [] {
        const char* e = getenv("STIFF_NO_BVH_REFIT");
        return e && e[0] && e[0] != '0';
    }();
    const bool do_refit = !s_no_refit && !m_liquid
                       && (m_bvh_updates_in_frame > 0)
                       && ((m_bvh_updates_in_frame & 7) != 0)
                       && bvh_f.can_refit() && bvh_e.can_refit();

    CUDA_SAFE_CALL(cudaEventRecord(m_aux_reset_event, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaStreamWaitEvent(m_aux_stream, m_aux_reset_event, 0));
    if(do_refit)
    {
        bvh_f.RefitFullCCD(_moveDir, alpha, 0, alpha_dev);
        bvh_e.RefitFullCCD(_moveDir, alpha, m_aux_stream, alpha_dev);
    }
    else
    {
        bvh_f.ConstructFullCCD(_moveDir, alpha, 0, alpha_dev);
        bvh_e.ConstructFullCCD(_moveDir, alpha, m_aux_stream, alpha_dev);
    }
    CUDA_SAFE_CALL(cudaEventRecord(m_aux_done_event, m_aux_stream));
    CUDA_SAFE_CALL(cudaStreamWaitEvent(cudaStreamPerThread, m_aux_done_event, 0));
    ++m_bvh_updates_in_frame;
}

void GIPC::calBarrierGradientAndHessian(double3* _gradient, double mKappa)
{
    int numbers = h_cpNum[0];
    if(numbers < 1)
        return;
    static const bool s_no_spread = [] {
        const char* e = getenv("STIFF_NO_SPREAD_BLOCK");
        return e && e[0] && e[0] != '0';
    }();
    const unsigned int threadNum = s_no_spread ? 256u : ((numbers <= 32768) ? 32u : 128u);
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    _calBarrierGradientAndHessian<<<blockNum, threadNum>>>(
        _vertexes,
        _rest_vertexes,
        _collisonPairs,
        _gradient,
        gipc_global_triplet.block_values(),
        gipc_global_triplet.block_row_indices(),
        gipc_global_triplet.block_col_indices(),
        _cpNum,
        _MatIndex,
        dHat,
        mKappa,
        h_cpNum[4],
        h_cpNum[3],
        h_cpNum[2],
        numbers,
        m_pergroup_kappa ? m_kappa_group : nullptr,   // [per-group κ] nullptr → scalar
        m_pergroup_kappa ? m_d_p2g : nullptr);
}


void GIPC::calBarrierHessian()
{

    int numbers = h_cpNum[0];
    if(numbers < 1)
        return;
    const unsigned int threadNum = 256;   // [split-GH] parity with the fused kernel launch
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //

    _calBarrierHessian<<<blockNum, threadNum>>>(_vertexes,
                                                _rest_vertexes,
                                                _collisonPairs,
                                                gipc_global_triplet.block_values(),
                                                gipc_global_triplet.block_row_indices(),
                                                gipc_global_triplet.block_col_indices(),
                                                _cpNum,
                                                _MatIndex,
                                                dHat,
                                                Kappa,
                                                h_cpNum[4],
                                                h_cpNum[3],
                                                h_cpNum[2],
                                                numbers,
                                                m_pergroup_kappa ? m_kappa_group : nullptr,   // [split-GH]
                                                m_pergroup_kappa ? m_d_p2g : nullptr);
}

static void _dbg_ksum(const char*, const void*, size_t);            // [4.3 fwd]
static void _dbg_ksum_comm(const char*, const void*, size_t);       // [4.3 fwd]

void GIPC::calFrictionHessian(device_TetraData& TetMesh)
{
    int numbers = h_cpNum_last[0];
    //if (numbers < 1) return;
    static const bool s_no_spread = [] {
        const char* e = getenv("STIFF_NO_SPREAD_BLOCK");
        return e && e[0] && e[0] != '0';
    }();
    const unsigned int threadNum = s_no_spread ? 256u : ((numbers <= 32768) ? 32u : 128u);
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    if(numbers > 0)
    {
        // [v0.8.5 fix] _calFrictionHessian ranks its M12/M9/M6 slots via
        // atomicAdd(_cpNum+4/3/2), but those counters still hold THIS frame's
        // barrier type counts here, so friction ranks started at n4/n3/n2 and
        // the displaced blocks landed outside the friction segment (silently
        // lost/overwritten). Zero the rank counters first.
        CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum + 2, 0, 3 * sizeof(uint32_t), 0));
        if(getenv("STIFF_KSUM"))
        {
            cudaDeviceSynchronize();
            _dbg_ksum("fric_o_verts", TetMesh.o_vertexes, (size_t)vertexNum * sizeof(double3));
            _dbg_ksum("fric_cur_verts", _vertexes, (size_t)vertexNum * sizeof(double3));
            _dbg_ksum_comm("fric_distCoord", distCoord, (size_t)numbers * sizeof(double2));
            _dbg_ksum_comm("fric_tanBasis", tanBasis, (size_t)numbers * sizeof(__GEIGEN__::Matrix3x2d));
            _dbg_ksum_comm("fric_lambdaH", lambda_lastH_scalar, (size_t)numbers * sizeof(double));
            _dbg_ksum_comm("fric_pairs", _collisonPairs_lastH, (size_t)numbers * sizeof(int4));
        }
        _calFrictionHessian<<<blockNum, threadNum>>>(
            _vertexes,
            TetMesh.o_vertexes,
            _collisonPairs_lastH,
            gipc_global_triplet.block_values(),
            gipc_global_triplet.block_row_indices(),
            gipc_global_triplet.block_col_indices(),
            _cpNum,
            numbers,
            IPC_dt,
            distCoord,
            tanBasis,
            fDhat * IPC_dt * IPC_dt,
            lambda_lastH_scalar,
            frictionRate,
            d_vert_mu,  // [per-body friction]
            h_cpNum[4],
            h_cpNum[3],
            h_cpNum[2],
            h_cpNum_last[4],
            h_cpNum_last[3],
            h_cpNum_last[2]);
    }

    numbers = h_gpNum_last;
    ensureHostMailbox();
    m_h_mailbox->cp_gp_buf[6] = h_gpNum_last;
    CUDA_SAFE_CALL(cudaMemcpyAsync(_gpNum, &m_h_mailbox->cp_gp_buf[6], sizeof(uint32_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
    if(numbers < 1)
        return;

    blockNum = (numbers + threadNum - 1) / threadNum;
    int global_offset = gipc_global_triplet.global_triplet_offset + h_cpNum_last[4] * M12_Off
                        + h_cpNum_last[3] * M9_Off + h_cpNum_last[2] * M6_Off;
    _calFrictionHessian_gd<<<blockNum, threadNum>>>(
        _vertexes,
        TetMesh.o_vertexes,
        _groundNormal,
        _collisonPairs_lastH_gd,
        gipc_global_triplet.block_values(),
        gipc_global_triplet.block_row_indices(),
        gipc_global_triplet.block_col_indices(),
        numbers,
        IPC_dt,
        fDhat * IPC_dt * IPC_dt,
        lambda_lastH_scalar_gd,
        global_offset,
        gd_frictionRate, d_vert_mu_gd);  // [per-body friction]
}

void GIPC::computeSelfCloseVal()
{
    int numbers = h_cpNum[0];
    if(numbers <= 0)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calSelfCloseVal<<<blockNum, threadNum>>>(
        _vertexes, _collisonPairs, _closeMConstraintID, _closeMConstraintVal, _close_cpNum, dTol, numbers);
    // See computeCloseGroundVal: do not revive the legacy in-frame doubling
    // path without a separately validated adaptive-contact redesign.
}

bool GIPC::checkSelfCloseVal()
{
    int numbers = h_close_cpNum;
    if(numbers < 1)
        return false;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    if(!m_close_change_flag)
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_close_change_flag, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemsetAsync(m_close_change_flag, 0, sizeof(int)));
    _checkSelfCloseVal<<<blockNum, threadNum>>>(
        _vertexes, m_close_change_flag, _closeMConstraintID, _closeMConstraintVal, numbers,
        m_pergroup_kappa ? m_d_close_grp : nullptr, m_pergroup_kappa ? m_d_p2g : nullptr);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0], m_close_change_flag, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    return (m_h_mailbox->scalars_i[0] == 1);
}

__global__ void _abd_init_kappa_reduce_k(const double* total_g,
                                         const double* nonc_g,
                                         int           n,
                                         double*       out2)
{
    __shared__ double sh_sum[256];
    __shared__ double sh_nrm[256];
    double s = 0.0;
    double m = 0.0;
    for(int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const double nonc = nonc_g[i];
        const double c    = total_g[i] - nonc;
        s += c * nonc;
        m += c * c;
    }
    sh_sum[threadIdx.x] = s;
    sh_nrm[threadIdx.x] = m;
    __syncthreads();
    for(int off = 128; off > 0; off >>= 1)
    {
        if(threadIdx.x < off)
        {
            sh_sum[threadIdx.x] += sh_sum[threadIdx.x + off];
            sh_nrm[threadIdx.x] += sh_nrm[threadIdx.x + off];
        }
        __syncthreads();
    }
    if(threadIdx.x == 0)
    {
        out2[0] = sh_sum[0];
        out2[1] = sh_nrm[0];
    }
}

static bool gipc_write_stats_enabled()
{
    static const bool on = std::getenv("STIFF_WRITE_STATS") != nullptr;
    return on;
}

double2 GIPC::minMaxSelfDist()
{
    int numbers = h_cpNum[0];
    if(numbers < 1)
        return make_double2(1e32, 0);
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double2) * (threadNum >> 5);

    double2* _queue = reinterpret_cast<double2*>(ensure_reduce_scratch(numbers * 2));
    //CUDA_SAFE_CALL(cudaMemcpy(_tempMinMovement, _moveDir, number * sizeof(AABB), cudaMemcpyDeviceToDevice));
    _reduct_MSelfDist<<<blockNum, threadNum, sharedMsize>>>(
        _vertexes, _collisonPairs, _queue, numbers);
    //_reduct_min_double3_to_double << <blockNum, threadNum, sharedMsize >> > (_moveDir, _tempMinMovement, numbers);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        _reduct_M_double2<<<blockNum, threadNum, sharedMsize>>>(_queue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->scalars_d, _queue, sizeof(double2), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    double2 minValue = make_double2(m_h_mailbox->scalars_d[0], m_h_mailbox->scalars_d[1]);
    minValue.x = 1.0 / minValue.x;
    return minValue;
}

// void GIPC::calBarrierGradient(double3* _gradient, double mKappa) {
//     int numbers = h_cpNum[0];
//     if (numbers < 1)return;
//     const unsigned int threadNum = 256;
//     int blockNum = (numbers + threadNum - 1) / threadNum;
//     _calBarrierGradient << <blockNum, threadNum >> > (_vertexes, _rest_vertexes, _collisonPairs, _gradient, dHat, mKappa, numbers);
// }

// ===================== per-contact force export (Step B) =====================
// Ground contacts use the simple distance barrier (lambda * ground_normal).
// Body-body & FEM-coupled contacts reuse the exact I5/NEWF barrier gradient
// via the _calBarrierGradient per-contact hook (see _ec_emit).

__global__ void _exportGroundContactForces(const double3*   _vertexes,
                                           const uint32_t*  envPair,
                                           const double3*   g_normal,
                                           const double*    g_offset,
                                           const int*       _point_body_id,
                                           double Kappa, double dHat, double dt,
                                           int number, int base,
                                           int2* out_pair, double3* out_force)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int    gidx = (int)envPair[idx];
    double3 nrm = g_normal[0];
    double  dist = __GEIGEN__::__v_vec_dot(nrm, _vertexes[gidx]) - g_offset[0];
    double  dis  = dist * dist;
    // [d-floor fail-fast] clamp removed; buildCP() throws before d can collapse here.
    double t      = dis - dHat;
    double g_b    = t * log(dis / dHat) * -2.0 - (t * t) / dis;
    double lambda = -(Kappa * _gd_kappa_scale(gidx)) * 2.0 * sqrt(dis) * g_b;
    double c      = lambda / (dt * dt);
    out_force[base + idx] = make_double3(c * nrm.x, c * nrm.y, c * nrm.z);
    out_pair[base + idx]  = make_int2(_point_body_id[gidx], -1);
}

int GIPC::exportContacts(int2* out_pair, double3* out_force)
{
    int ncp = (int)h_cpNum[0];
    int ngp = (int)h_gpNum;
    const unsigned int threads = 256;
    double inv_dt2 = (IPC_dt > 0.0) ? 1.0 / (IPC_dt * IPC_dt) : 0.0;
    // body-body: reuse the EXACT I5/NEWF barrier gradient (calBarrierGradient)
    // with the per-contact export hook. Needs a per-vertex scratch gradient.
    if(ncp > 0)
    {
        if(vertexNum > _ec_scratch_cap)
        {
            if(_ec_grad_scratch) CUDA_SAFE_CALL(cudaFree(_ec_grad_scratch));
            _ec_scratch_cap = vertexNum;
            CUDA_SAFE_CALL(cudaMalloc((void**)&_ec_grad_scratch, _ec_scratch_cap * sizeof(double3)));
        }
        CUDA_SAFE_CALL(cudaMemset(_ec_grad_scratch, 0, vertexNum * sizeof(double3)));
        // default body-body entries to "skip" (bodyA<0); _ec_emit overwrites
        // the ones it attributes.
        CUDA_SAFE_CALL(cudaMemset(out_pair, 0xFF, ncp * sizeof(int2)));   // -1,-1
        CUDA_SAFE_CALL(cudaMemset(out_force, 0, ncp * sizeof(double3)));
        calBarrierGradient(_ec_grad_scratch, Kappa, out_pair, out_force, _point_body_id, inv_dt2);
    }
    // ground: simple distance barrier (lambda * ground_normal)
    if(ngp > 0)
    {
        int blocks = (ngp + threads - 1) / threads;
        _exportGroundContactForces<<<blocks, threads>>>(
            _vertexes, _environment_collisionPair, _groundNormal, _groundOffset,
            _point_body_id, Kappa, dHat, IPC_dt, ngp, ncp, out_pair, out_force);
    }
    return ncp + ngp;
}

void GIPC::calBarrierGradient(double3* _gradient, double mKappa,
                              int2* ec_pair, double3* ec_force,
                              const int* ec_pbid, double ec_inv_dt2,
                              bool use_group_kappa,
                              bool apply_body_kappa)
{
    int numbers = h_cpNum[0];
    if(numbers < 1)
        return;
    if(apply_body_kappa)
        syncBodyKappaDesc();
    const unsigned int threadNum = 256;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;


    _calBarrierGradient<<<blockNum, threadNum>>>(
        _vertexes, _rest_vertexes, _collisonPairs, _gradient, dHat, mKappa, numbers,
        use_group_kappa && m_pergroup_kappa ? m_kappa_group : nullptr,
        use_group_kappa && m_pergroup_kappa ? m_d_p2g : nullptr,
        ec_pair, ec_force, ec_pbid, ec_inv_dt2,
        apply_body_kappa);
}

void GIPC::calFrictionGradient(double3* _gradient, device_TetraData& TetMesh)
{
    int                numbers   = h_cpNum_last[0];
    if(getenv("STIFF_FRICTION_DBG"))
        printf("[fric-dbg] calFrictionGradient: h_cpNum_last[0]=%d h_gpNum_last=%d\n",
               numbers, (int)h_gpNum_last);
    const unsigned int threadNum = 256;
    int                blockNum  = 0;
    if(numbers > 0)
    {
        blockNum = (numbers + threadNum - 1) / threadNum;
        _calFrictionGradient<<<blockNum, threadNum>>>(_vertexes,
                                                      TetMesh.o_vertexes,
                                                      _collisonPairs_lastH,
                                                      _gradient,
                                                      numbers,
                                                      IPC_dt,
                                                      distCoord,
                                                      tanBasis,
                                                      fDhat * IPC_dt * IPC_dt,
                                                      lambda_lastH_scalar,
                                                      frictionRate,
                                                      d_vert_mu);  // [per-body friction]
    }
    numbers = h_gpNum_last;
    if(numbers < 1)
        return;
    blockNum = (numbers + threadNum - 1) / threadNum;

    _calFrictionGradient_gd<<<blockNum, threadNum>>>(_vertexes,
                                                     TetMesh.o_vertexes,
                                                     _groundNormal,
                                                     _collisonPairs_lastH_gd,
                                                     _gradient,
                                                     numbers,
                                                     IPC_dt,
                                                     fDhat * IPC_dt * IPC_dt,
                                                     lambda_lastH_scalar_gd,
                                                     gd_frictionRate, d_vert_mu_gd);  // [per-body friction]
}


void calKineticGradient(double3* _vertexes, double3* _xTilta, double3* _gradient, double* _masses, int numbers)
{
    const unsigned int threadNum = default_threads;
    if(numbers < 1)
        return;
    int blockNum = (numbers + threadNum - 1) / threadNum;
    _calKineticGradient<<<blockNum, threadNum>>>(_vertexes, _xTilta, _gradient, _masses, numbers);
}


void calculate_fem_gradient_hessian(__GEIGEN__::Matrix3x3d* DmInverses,
                                    const double3*          vertexes,
                                    const uint4*            tetrahedras,
                                    const double*           volume,
                                    double3*                gradient,
                                    int                     tetrahedraNum_FEM,
                                    int                     tetrahedraNum_ABD,
                                    const double*           lenRate,
                                    const double*           volRate,
                                    int                     global_offset,
                                    Eigen::Matrix3d*        triplet_values,
                                    int*                    row_ids,
                                    int*                    col_ids,
                                    double                  IPC_dt,
                                    int global_hessian_fem_offset,
                                    const int*              tet_to_abd_body /* nullable, indexed in GLOBAL tet space */,
                                    cudaStream_t            stream          = 0,
                                    const int*              d_global_offset = nullptr)
{
    int numbers = tetrahedraNum_FEM;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    // [nv-port 7] structured dF/dx kernel by default; STIFF_FEM_DENSE=1 = the original dense products
    static const bool s_fem_dense = getenv("STIFF_FEM_DENSE") != nullptr;
    (s_fem_dense ? _calculate_fem_gradient_hessian : _calculate_fem_gradient_hessian_sparse)<<<blockNum, threadNum, 0, stream>>>(
        DmInverses + tetrahedraNum_ABD,
        vertexes,
        tetrahedras + tetrahedraNum_ABD,
        volume + tetrahedraNum_ABD,
        gradient,
        numbers,
        lenRate + tetrahedraNum_ABD,
        volRate + tetrahedraNum_ABD,
        //tet_ids,
        global_offset,
        triplet_values,
        row_ids,
        col_ids,
        IPC_dt,
        global_hessian_fem_offset,
        tet_to_abd_body ? tet_to_abd_body + tetrahedraNum_ABD : nullptr,
        d_global_offset);
}

void calculate_triangle_fem_gradient_hessian(__GEIGEN__::Matrix2x2d* triDmInverses,
                                             const double3*   vertexes,
                                             const uint3*     triangles,
                                             const double*    area,
                                             double3*         gradient,
                                             int              triangleNum,
                                             double           stretchStiff,
                                             double           shearStiff,
                                             double           strainRate,
                                             int              global_offset,
                                             Eigen::Matrix3d* triplet_values,
                                             int*             row_ids,
                                             int*             col_ids,
                                             double           IPC_dt,
                                             int global_hessian_fem_offset,
                                             cudaStream_t     stream               = 0,
                                             const int*       d_global_offset      = nullptr,
                                             bool             use_neohookean_shell = false,
                                             double           clothMu              = 0.0,
                                             double           clothLambda          = 0.0)
{
    int numbers = triangleNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calculate_triangle_fem_gradient_hessian<<<blockNum, threadNum, 0, stream>>>(triDmInverses,
                                                                      vertexes,
                                                                      triangles,
                                                                      area,
                                                                      gradient,
                                                                      triangleNum,
                                                                      stretchStiff,
                                                                      shearStiff,
                                                                      IPC_dt,
                                                                      global_offset,
                                                                      triplet_values,
                                                                      row_ids,
                                                                      col_ids,
                                                                      strainRate,
                                                                      global_hessian_fem_offset,
                                                                      d_global_offset,
                                                                      use_neohookean_shell,
                                                                      clothMu,
                                                                      clothLambda);
}


void calculate_triangle_fem_strain_limiting_gradient_hessian(__GEIGEN__::Matrix2x2d* triDmInverses,
                                                             const double3* vertexes,
                                                             const uint3* triangles,
                                                             __GEIGEN__::Matrix9x9d* Hessians,
                                                             const uint32_t& offset,
                                                             const double* area,
                                                             double3* gradient,
                                                             int triangleNum,
                                                             Eigen::Matrix3d* U3x2,
                                                             Eigen::Matrix2d* V3x2,
                                                             Eigen::Vector2d* S3x2,
                                                             double IPC_dt)
{
    int numbers = triangleNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calculate_triangle_fem_strain_limiting_gradient_hessian<<<blockNum, threadNum>>>(
        triDmInverses, vertexes, triangles, Hessians, offset, area, gradient, triangleNum, U3x2, V3x2, S3x2, IPC_dt);
}


void calculate_triangle_fem_deformationF(__GEIGEN__::Matrix2x2d* triDmInverses,
                                         const double3*          vertexes,
                                         const uint3*            triangles,
                                         int                     triangleNum,
                                         Eigen::Matrix<double, 3, 2>* F3x2)
{
    int numbers = triangleNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calculate_triangle_fem_deformationF<<<blockNum, threadNum>>>(triDmInverses,
                                                                  vertexes,
                                                                  triangles,

                                                                  triangleNum,
                                                                  F3x2);
}

void calculate_bending_gradient_hessian(const double3*   vertexes,
                                        const double3*   rest_vertexes,
                                        const uint2*     edges,
                                        const uint2*     edges_adj_vertex,
                                        double3*         gradient,
                                        int              edgeNum,
                                        double           bendStiff,
                                        int              global_offset,
                                        Eigen::Matrix3d* triplet_values,
                                        int*             row_ids,
                                        int*             col_ids,
                                        double           IPC_dt,
                                        int global_hessian_fem_offset,
                                        const double*    theta_p,
                                        cudaStream_t     stream          = 0,
                                        const double3*   hinge_rest_info = nullptr,
                                        const int*       d_global_offset = nullptr)
{
    int numbers = edgeNum;
    if(numbers < 1)
        return;
    // 1 warp (32 threads) per block matches the 32x126-double static SMEM workspace (31.5 KB, 0 stack spill)
    const unsigned int threadNum = 32;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calculate_bending_gradient_hessian<<<blockNum, threadNum, 0, stream>>>(vertexes,
                                                                 rest_vertexes,
                                                                 edges,
                                                                 edges_adj_vertex,
                                                                 gradient,
                                                                 edgeNum,
                                                                 bendStiff,
                                                                 global_offset,
                                                                 triplet_values,
                                                                 row_ids,
                                                                 col_ids,
                                                                 IPC_dt,
                                                                 global_hessian_fem_offset,
                                                                 theta_p,
                                                                 hinge_rest_info,
                                                                 d_global_offset);
}


#ifdef USE_QUADRATIC_BENDING
void calculate_quad_bending_gradient_hessian(const double3* vertexes,
                                             const double3* rest_vertexes,
                                             const uint2*   edges,
                                             const uint2*   edges_adj_vertex,
                                             const Eigen::Matrix4d* quad_bending_Q,
                                             double3*         gradient,
                                             int              edgeNum,
                                             double           bendStiff,
                                             int              global_offset,
                                             Eigen::Matrix3d* triplet_values,
                                             int*             row_ids,
                                             int*             col_ids,
                                             double           IPC_dt,
                                             int global_hessian_fem_offset,
                                             cudaStream_t     stream          = 0,
                                             const int*       d_global_offset = nullptr)
{
    int numbers = edgeNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calculate_quad_bending_gradient_hessian<<<blockNum, threadNum, 0, stream>>>(vertexes,
                                                                      rest_vertexes,
                                                                      edges,
                                                                      edges_adj_vertex,
                                                                      quad_bending_Q,
                                                                      gradient,
                                                                      edgeNum,
                                                                      bendStiff,
                                                                      global_offset,
                                                                      triplet_values,
                                                                      row_ids,
                                                                      col_ids,
                                                                      IPC_dt,
                                                                      global_hessian_fem_offset,
                                                                      d_global_offset);
}
#endif


void calculate_fem_gradient(__GEIGEN__::Matrix3x3d* DmInverses,
                            const double3*          vertexes,
                            const uint4*            tetrahedras,
                            const double*           volume,
                            double3*                gradient,
                            int                     tetrahedraNum,
                            double*                 lenRate,
                            double*                 volRate,
                            double                  dt)
{
    int numbers = tetrahedraNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calculate_fem_gradient<<<blockNum, threadNum>>>(
        DmInverses, vertexes, tetrahedras, volume, gradient, tetrahedraNum, lenRate, volRate, dt);
}

void calculate_triangle_fem_gradient(__GEIGEN__::Matrix2x2d* triDmInverses,
                                     const double3*          vertexes,
                                     const uint3*            triangles,
                                     const double*           area,
                                     double3*                gradient,
                                     int                     triangleNum,
                                     double                  stretchStiff,
                                     double                  shearStiff,
                                     double                  IPC_dt,
                                     double                  strainRate,
                                     bool                    use_neohookean_shell = false,
                                     double                  clothMu              = 0.0,
                                     double                  clothLambda          = 0.0)
{
    int numbers = triangleNum;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calculate_triangle_fem_gradient<<<blockNum, threadNum>>>(
        triDmInverses, vertexes, triangles, area, gradient, triangleNum, stretchStiff, shearStiff, IPC_dt, strainRate,
        use_neohookean_shell, clothMu, clothLambda);
}

double calcMinMovement(const double3* _moveDir, double* _queue, const int& number)
{

    int numbers = number;
    if(numbers < 1)
        return 0;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    /*double* _tempMinMovement;
    CUDA_SAFE_CALL(cudaMalloc((void**)&_tempMinMovement, numbers * sizeof(double)));*/
    //CUDA_SAFE_CALL(cudaMemcpy(_tempMinMovement, _moveDir, number * sizeof(AABB), cudaMemcpyDeviceToDevice));

    _reduct_max_double3_to_double<<<blockNum, threadNum, sharedMsize>>>(_moveDir, _queue, numbers);
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        //_reduct_max_box << <blockNum, threadNum, sharedMsize >> > (_tempLeafBox, numbers);
        _reduct_max_double<<<blockNum, threadNum, sharedMsize>>>(_queue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    //cudaMemcpy(_leafBoxes, _tempLeafBox, sizeof(AABB), cudaMemcpyDeviceToDevice);
    double minValue;
    cudaMemcpy(&minValue, _queue, sizeof(double), cudaMemcpyDeviceToHost);
    //CUDA_SAFE_CALL(cudaFree(_tempMinMovement));
    return minValue;
}

void calcMinMovement_DeviceOut(const double3* _moveDir,
                               double* _queue,
                               const int& number)
{
    int numbers = number;
    if(numbers < 1)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(_queue, 0, sizeof(double)));
        return;
    }
    const unsigned int threadNum   = default_threads;
    int                blockNum    = (numbers + threadNum - 1) / threadNum;
    const unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);

    _reduct_max_double3_to_double<<<blockNum, threadNum, sharedMsize>>>(
        _moveDir, _queue, numbers);
    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;
    while(numbers > 1)
    {
        _reduct_max_double<<<blockNum, threadNum, sharedMsize>>>(_queue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
}

__global__ void _newton_convergence_decide(const double* max_movement,
                                            double threshold,
                                            int* converged)
{
    *converged = (*max_movement < threshold) ? 1 : 0;
}

void stepForward(double3* _vertexes,
                 double3* _vertexesTemp,
                 double3* _moveDir,
                 int*     bType,
                 double   alpha,
                 bool     moveBoundary,
                 int      numbers)
{
    const unsigned int threadNum = default_threads;
    if(numbers < 1)
        return;
    int blockNum = (numbers + threadNum - 1) / threadNum;
    _stepForward<<<blockNum, threadNum>>>(
        _vertexes, _vertexesTemp, _moveDir, bType, alpha, moveBoundary, numbers);
}

// [M1 substitution method] Hard-constraint projection kernel.
// world_pos = q.t + A(q) * local_pos
// Canonical q layout per abd_jacobi_matrix.inl operator*(ABDJacobi, Vector12):
//   q.v[0..2]  : translation t
//   q.v[3..5]  : A.row(0)
//   q.v[6..8]  : A.row(1)
//   q.v[9..11] : A.row(2)
// So (A * lp).x = q[3]*lp.x + q[4]*lp.y + q[5]*lp.z, etc.
// Called after ABD step_forward (each line-search alpha try). pinned FEM
// vertices follow ABD's q exactly, so their motion is consistent with the
// ABD body's affine transform, and IPC line search sees a smooth energy.
__global__ void _apply_fem_pins(double3* _vertexes,
                                const int* _pin_fem_vertex,
                                const int* _pin_abd_body_id,
                                const double3* _pin_abd_local_pos,
                                const __GEIGEN__::Vector12* _abd_q,
                                int n_pins)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= n_pins) return;
    int fem_v = _pin_fem_vertex[idx];
    int bid   = _pin_abd_body_id[idx];
    const __GEIGEN__::Vector12& q = _abd_q[bid];
    double3 lp = _pin_abd_local_pos[idx];
    // Previous code used q[3]/q[6]/q[9] for the x-component, which is
    // A.col(0)·lp = (A^T·lp)[0] — wrong for non-symmetric A.  Only
    // worked when A ≈ scale·I (e.g. Animated mode where the ABD
    // barely rotates).  Showed up under URDF arms with revolute
    // joints (case_35+): pinned FEM verts visually drift off the
    // rigid sub-mesh as the ABD body rotates.
    _vertexes[fem_v].x = q.v[0] + q.v[3] * lp.x + q.v[4]  * lp.y + q.v[5]  * lp.z;
    _vertexes[fem_v].y = q.v[1] + q.v[6] * lp.x + q.v[7]  * lp.y + q.v[8]  * lp.z;
    _vertexes[fem_v].z = q.v[2] + q.v[9] * lp.x + q.v[10] * lp.y + q.v[11] * lp.z;
}

void apply_fem_pins(double3* _vertexes,
                    const int* _pin_fem_vertex,
                    const int* _pin_abd_body_id,
                    const double3* _pin_abd_local_pos,
                    const void* _abd_q,
                    int n_pins)
{
    if(n_pins <= 0 || _abd_q == nullptr) return;
    const unsigned int threadNum = default_threads;
    int blockNum = (n_pins + threadNum - 1) / threadNum;
    _apply_fem_pins<<<blockNum, threadNum>>>(
        _vertexes, _pin_fem_vertex, _pin_abd_body_id, _pin_abd_local_pos,
        reinterpret_cast<const __GEIGEN__::Vector12*>(_abd_q),
        n_pins);
}

// [v0.9.5 PR2] Populate _moveDir for pinned FEM vertices from parent ABD body dq
// (matching ABDSystem::cal_dx_from_dq & _apply_fem_pins bit-for-bit:
//  x(alpha) = J(lp)*(q - alpha*dq) = x(0) - alpha * _moveDir[fem_v]).
// This makes swept CCD, CFL speed, and line-search superset exact when n_fem_pins > 0.
__global__ void _apply_fem_pins_move_dir(double3*                    _moveDir,
                                         const int*                  _pin_fem_vertex,
                                         const int*                  _pin_abd_body_id,
                                         const double3*              _pin_abd_local_pos,
                                         const __GEIGEN__::Vector12* _abd_q,
                                         const __GEIGEN__::Vector12* _abd_dq,
                                         const BodyBoundaryType*     _abd_btype,
                                         int                         n_pins)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= n_pins) return;
    int fem_v = _pin_fem_vertex[idx];
    int bid   = _pin_abd_body_id[idx];
    if(_abd_btype && _abd_btype[bid] == BodyBoundaryType::Fixed)
    {
        _moveDir[fem_v] = make_double3(0.0, 0.0, 0.0);
        return;
    }
    const __GEIGEN__::Vector12& q  = _abd_q[bid];
    const __GEIGEN__::Vector12& dq = _abd_dq[bid];
    const double3               lp = _pin_abd_local_pos[idx];
    const double x0 = q.v[0] + q.v[3] * lp.x + q.v[4]  * lp.y + q.v[5]  * lp.z;
    const double y0 = q.v[1] + q.v[6] * lp.x + q.v[7]  * lp.y + q.v[8]  * lp.z;
    const double z0 = q.v[2] + q.v[9] * lp.x + q.v[10] * lp.y + q.v[11] * lp.z;
    const double x1 = (q.v[0] - dq.v[0])
                    + (q.v[3] - dq.v[3]) * lp.x + (q.v[4]  - dq.v[4])  * lp.y + (q.v[5]  - dq.v[5])  * lp.z;
    const double y1 = (q.v[1] - dq.v[1])
                    + (q.v[6] - dq.v[6]) * lp.x + (q.v[7]  - dq.v[7])  * lp.y + (q.v[8]  - dq.v[8])  * lp.z;
    const double z1 = (q.v[2] - dq.v[2])
                    + (q.v[9] - dq.v[9]) * lp.x + (q.v[10] - dq.v[10]) * lp.y + (q.v[11] - dq.v[11]) * lp.z;
    _moveDir[fem_v] = make_double3(x0 - x1, y0 - y1, z0 - z1);
}

void apply_fem_pins_move_dir(double3*                _moveDir,
                             const int*              _pin_fem_vertex,
                             const int*              _pin_abd_body_id,
                             const double3*          _pin_abd_local_pos,
                             const void*             _abd_q,
                             const void*             _abd_dq,
                             const BodyBoundaryType* _abd_btype,
                             int                     n_pins)
{
    if(n_pins <= 0 || _abd_q == nullptr || _abd_dq == nullptr) return;
    const unsigned int threadNum = default_threads;
    int blockNum = (n_pins + threadNum - 1) / threadNum;
    _apply_fem_pins_move_dir<<<blockNum, threadNum>>>(
        _moveDir, _pin_fem_vertex, _pin_abd_body_id, _pin_abd_local_pos,
        reinterpret_cast<const __GEIGEN__::Vector12*>(_abd_q),
        reinterpret_cast<const __GEIGEN__::Vector12*>(_abd_dq),
        _abd_btype,
        n_pins);
}

// [v0.9.5 PR6] Fused start-point recording (vertexes->temp + ABD q->q_temp) in 1 kernel.
__global__ void _record_start_point_fused(double3*              v_temp,
                                          const double3*        v_cur,
                                          int                   n_verts,
                                          gipc::Vector12*       q_temp,
                                          const gipc::Vector12* q_cur,
                                          int                   n_abd_bodies)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n_verts)
    {
        v_temp[idx] = v_cur[idx];
    }
    else
    {
        int b = idx - n_verts;
        if(b < n_abd_bodies)
            q_temp[b] = q_cur[b];
    }
}

// [v0.9.5 PR6] Single-kernel fused line-search trial step (libuipc StepBatch):
// combines ABD q update + ABD x = J*q + FEM x update + pinned FEM x = J(lp)*q
// into ONE kernel launch (4 launches -> 1). All output writes are strictly disjoint:
// pinned FEM vertices have btype != 0 so the FEM range skips them.
__global__ void _step_forward_fused(double3*                vertexes,
                                    const double3*          vertexes_temp,
                                    const double3*          move_dir,
                                    const int*              fem_btype,
                                    int                     fem_off,
                                    int                     fem_num,
                                    gipc::Vector12*         abd_q,
                                    const gipc::Vector12*   abd_q_temp,
                                    const gipc::Vector12*   abd_dq,
                                    const BodyBoundaryType* abd_btype,
                                    int                     abd_body_num,
                                    const int*              abd_p2b,
                                    const gipc::ABDJacobi*  abd_J,
                                    int                     abd_point_off,
                                    int                     abd_point_num,
                                    const int*              pin_fem_vertex,
                                    const int*              pin_abd_body_id,
                                    const double3*          pin_abd_local_pos,
                                    int                     n_fem_pins,
                                    double                  alpha)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid < abd_body_num)
    {
        if(abd_btype[tid] != BodyBoundaryType::Fixed)
        {
            if(alpha == 0.0)
                abd_q[tid] = abd_q_temp[tid];
            else
                abd_q[tid] = abd_q_temp[tid] - alpha * abd_dq[tid];
        }
        return;
    }
    tid -= abd_body_num;
    if(tid < abd_point_num)
    {
        const int bid = abd_p2b[tid];
        gipc::Vector12 q_eff;
        if(abd_btype[bid] == BodyBoundaryType::Fixed || alpha == 0.0)
            q_eff = abd_q_temp[bid];
        else
            q_eff = abd_q_temp[bid] - alpha * abd_dq[bid];
        const gipc::Vector3 x = abd_J[tid] * q_eff;
        vertexes[abd_point_off + tid] = make_double3(x.x(), x.y(), x.z());
        return;
    }
    tid -= abd_point_num;
    if(tid < fem_num)
    {
        const int v = fem_off + tid;
        if(abs(fem_btype[v]) == 0)
        {
            if(alpha == 0.0)
                vertexes[v] = vertexes_temp[v];
            else
                vertexes[v] = __GEIGEN__::__minus(
                    vertexes_temp[v],
                    __GEIGEN__::__s_vec_multiply(move_dir[v], alpha));
        }
        return;
    }
    tid -= fem_num;
    if(tid < n_fem_pins)
    {
        const int fem_v = pin_fem_vertex[tid];
        const int bid   = pin_abd_body_id[tid];
        gipc::Vector12 q_eff;
        if(abd_btype[bid] == BodyBoundaryType::Fixed || alpha == 0.0)
            q_eff = abd_q_temp[bid];
        else
            q_eff = abd_q_temp[bid] - alpha * abd_dq[bid];
        const double3 lp = pin_abd_local_pos[tid];
        vertexes[fem_v].x = q_eff(0) + q_eff(3) * lp.x + q_eff(4)  * lp.y + q_eff(5)  * lp.z;
        vertexes[fem_v].y = q_eff(1) + q_eff(6) * lp.x + q_eff(7)  * lp.y + q_eff(8)  * lp.z;
        vertexes[fem_v].z = q_eff(2) + q_eff(9) * lp.x + q_eff(10) * lp.y + q_eff(11) * lp.z;
    }
}

void GIPC::step_forward(device_TetraData& TetMesh, double alpha, bool move_boundary)
{
    static const bool s_no_step_batch = [] {
        const char* e = getenv("STIFF_NO_STEP_BATCH");
        return e && e[0] && e[0] != '0';
    }();
    if(!s_no_step_batch && !move_boundary && !m_perenv_apply && m_liquid == nullptr)
    {
        const int abd_body_num  = (m_abd_sim_data != nullptr) ? abd_fem_count_info.abd_body_num : 0;
        const int abd_point_num = (m_abd_sim_data != nullptr) ? abd_fem_count_info.abd_point_num : 0;
        const int fem_num       = abd_fem_count_info.fem_point_num;
        const int n_pins        = (m_abd_sim_data != nullptr && m_d_abd_body_q != nullptr) ? TetMesh.n_fem_pins : 0;
        const int total         = abd_body_num + abd_point_num + fem_num + n_pins;
        if(total > 0)
        {
            const int tn = 256;
            const int bn = (total + tn - 1) / tn;
            _step_forward_fused<<<bn, tn, 0, cudaStreamPerThread>>>(
                TetMesh.vertexes,
                TetMesh.temp_double3Mem,
                _moveDir,
                TetMesh.BoundaryType,
                abd_fem_count_info.fem_point_offset,
                fem_num,
                abd_body_num > 0 ? m_abd_sim_data->device.body_id_to_q.data() : nullptr,
                abd_body_num > 0 ? m_abd_sim_data->device.body_id_to_q_temp.data() : nullptr,
                abd_body_num > 0 ? m_abd_sim_data->device.body_id_to_dq.data() : nullptr,
                abd_body_num > 0 ? m_abd_sim_data->body_id_to_boundary_type().data() : nullptr,
                abd_body_num,
                abd_point_num > 0 ? m_abd_sim_data->unique_point_id_to_body_id().data() : nullptr,
                abd_point_num > 0 ? m_abd_sim_data->device.unique_point_id_to_J.data() : nullptr,
                abd_fem_count_info.abd_point_offset,
                abd_point_num,
                n_pins > 0 ? TetMesh.d_fem_pin_fem_vertex : nullptr,
                n_pins > 0 ? TetMesh.d_fem_pin_abd_body_id : nullptr,
                n_pins > 0 ? TetMesh.d_fem_pin_abd_local_pos : nullptr,
                n_pins,
                alpha);
            if(n_pins > 0)
                m_fem_pins_synced = true;
        }
        return;
    }
    auto vertexes = muda::BufferView<double3>{TetMesh.vertexes, vertexNum};
    auto vertexes_temp = muda::BufferView<double3>{TetMesh.temp_double3Mem, vertexNum};
    auto move_dir = muda::BufferView<double3>{_moveDir, vertexNum};
    if(abd_fem_count_info.fem_point_num > 0)
    {
        auto fem_vertexes = vertexes.subview(abd_fem_count_info.fem_point_offset,
                                             abd_fem_count_info.fem_point_num);
        auto fem_vertexes_temp =
            vertexes_temp.subview(abd_fem_count_info.fem_point_offset,
                                  abd_fem_count_info.fem_point_num);

        auto fem_move_dir = move_dir.subview(abd_fem_count_info.fem_point_offset,
                                             abd_fem_count_info.fem_point_num);

        auto btype = muda::BufferView<int>{TetMesh.BoundaryType, vertexNum}.subview(
            abd_fem_count_info.fem_point_offset, abd_fem_count_info.fem_point_num);


        // [multi-env S2] per-env FEM step when active (env g's verts step by
        // m_env_alpha[g]); else the standard uniform step.
        if(m_perenv_apply && m_env_alpha && TetMesh.d_point_to_group
           && abd_fem_count_info.fem_point_num > 0)
        {
            const unsigned int tn = default_threads;
            int n = (int)fem_vertexes.size();
            int bn = (n + tn - 1) / tn;
            _stepForward_perenv<<<bn, tn>>>(
                fem_vertexes.data(), fem_vertexes_temp.data(), fem_move_dir.data(),
                btype.data(), TetMesh.d_point_to_group + abd_fem_count_info.fem_point_offset,
                m_env_alpha, alpha, move_boundary, n);
        }
        else
        {
            stepForward(fem_vertexes.data(),
                        fem_vertexes_temp.data(),
                        fem_move_dir.data(),
                        btype.data(),
                        alpha,
                        move_boundary,
                        fem_vertexes.size());
        }
    }
    // [liquid] particles follow their grid-node stencil (linear embedding)
    if(m_liquid) m_liquid->apply_particle_positions(TetMesh.vertexes, TetMesh.temp_double3Mem, TetMesh.xTilta);

    if(abd_fem_count_info.abd_point_num <= 0)
        return;

    auto abd_vertexes = muda::BufferView<double3>{TetMesh.vertexes, vertexNum}.subview(
        abd_fem_count_info.abd_point_offset, abd_fem_count_info.abd_point_num);

    // [multi-env S2] per-body ABD alpha when active (gathered from m_env_alpha via
    // body_to_group); nullptr -> uniform scalar alpha (baseline).
    const double* abd_alpha_ptr = nullptr;
    if(m_perenv_apply && m_abd_body_alpha && TetMesh.d_body_to_group)
        abd_alpha_ptr = m_abd_body_alpha;
    m_abd_system->step_forward(*m_abd_sim_data, abd_vertexes, alpha, abd_alpha_ptr);

    // [M1 substitution method] After ABD step_forward updates q, project
    // pinned FEM vertices to ABD-derived positions: world = q.t + R(q)*lp.
    // Combined with mass=∞ and BoundaryType=Fixed (set in finalize), the
    // pinned vertices' Δx from PCG is ~0 and step_forward leaves them
    // alone; this kernel writes the correct ABD-derived position. IPC
    // line search now sees a smooth energy E(alpha) along the ABD's q
    // direction.
    if(TetMesh.n_fem_pins > 0 && m_d_abd_body_q != nullptr)
    {
        apply_fem_pins(TetMesh.vertexes,
                       TetMesh.d_fem_pin_fem_vertex,
                       TetMesh.d_fem_pin_abd_body_id,
                       TetMesh.d_fem_pin_abd_local_pos,
                       m_d_abd_body_q,
                       TetMesh.n_fem_pins);
        m_fem_pins_synced = true;
    }
}

void updateSurfaces(uint32_t* sortIndex, uint3* _faces, const int& offset_num, const int& numbers)
{
    const unsigned int threadNum = default_threads;
    if(numbers < 1)
        return;
    int blockNum = (numbers + threadNum - 1) / threadNum;  //
    _updateSurfaces<<<blockNum, threadNum>>>(sortIndex, _faces, offset_num, numbers);
}

void updateSurfaceEdges(uint32_t* sortIndex, uint2* _edges, const int& offset_num, const int& numbers)
{
    const unsigned int threadNum = default_threads;
    if(numbers < 1)
        return;
    int blockNum = (numbers + threadNum - 1) / threadNum;  //
    _updateEdges<<<blockNum, threadNum>>>(sortIndex, _edges, offset_num, numbers);
}

void updateTriEdges_adjVerts(uint32_t*  sortIndex,
                             uint2*     _tri_edges,
                             uint2*     _adj_verts,
                             const int& offset_num,
                             const int& numbers)
{
    const unsigned int threadNum = default_threads;
    if(numbers < 1)
        return;
    int blockNum = (numbers + threadNum - 1) / threadNum;  //
    _updateTriEdges_adjVerts<<<blockNum, threadNum>>>(
        sortIndex, _tri_edges, _adj_verts, offset_num, numbers);
}


void updateSurfaceVerts(uint32_t* sortIndex, uint32_t* _sVerts, const int& offset_num, const int& numbers)
{
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _updateSurfVerts<<<blockNum, threadNum>>>(sortIndex, _sVerts, offset_num, numbers);
}

void updateNeighborInfo(unsigned int*   _neighborList,
                        unsigned int*   d_neighborListInit,
                        unsigned int*   _neighborNum,
                        unsigned int*   _neighborNumInit,
                        unsigned int*   _neighborStart,
                        unsigned int*   _neighborStartTemp,
                        const uint32_t* sortIndex,
                        const uint32_t* sortMapVertIndex,
                        const int&      numbers,
                        const int&      neighborListSize)
{
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _updateNeighborNum<<<blockNum, threadNum>>>(_neighborNumInit, _neighborNum, sortIndex, numbers);
    thrust::exclusive_scan(GIPC_THRUST_POLICY, thrust::device_ptr<unsigned int>(_neighborNum),
                           thrust::device_ptr<unsigned int>(_neighborNum) + numbers,
                           thrust::device_ptr<unsigned int>(_neighborStartTemp));
    _updateNeighborList<<<blockNum, threadNum>>>(d_neighborListInit,
                                                 _neighborList,
                                                 _neighborNum,
                                                 _neighborStart,
                                                 _neighborStartTemp,
                                                 sortIndex,
                                                 sortMapVertIndex,
                                                 numbers);
    CUDA_SAFE_CALL(cudaMemcpy(d_neighborListInit,
                              _neighborList,
                              neighborListSize * sizeof(unsigned int),
                              cudaMemcpyDeviceToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(_neighborStart,
                              _neighborStartTemp,
                              numbers * sizeof(unsigned int),
                              cudaMemcpyDeviceToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(
        _neighborNumInit, _neighborNum, numbers * sizeof(unsigned int), cudaMemcpyDeviceToDevice));
}

void calcTetMChash(uint64_t*         _MChash,
                   const double3*    _vertexes,
                   uint4*            tets,
                   const AABB*       _MaxBv,
                   const uint32_t*   sortMapVertIndex,
                   int               number)
{
    int numbers = number;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calcTetMChash<<<blockNum, threadNum>>>(
        _MChash, _vertexes, tets, _MaxBv, sortMapVertIndex, number);
}

void updateTopology(uint4* tets, uint3* tris, const uint32_t* sortMapVertIndex, int traNumber, int triNumber)
{
    int numbers = std::max(traNumber, triNumber);
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _updateTopology<<<blockNum, threadNum>>>(tets, tris, sortMapVertIndex, traNumber, triNumber);
}

void updateVertexes(double3*                      o_vertexes,
                    const double3*                _vertexes,
                    double*                       tempM,
                    const double*                 mass,
                    __GEIGEN__::Matrix3x3d*       tempCons,
                    int*                          tempBtype,
                    const __GEIGEN__::Matrix3x3d* cons,
                    const int*                    bType,
                    const uint32_t*               sortIndex,
                    uint32_t*                     sortMapIndex,
                    int                           number)
{
    int numbers = number;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _updateVertexes<<<blockNum, threadNum>>>(
        o_vertexes, _vertexes, tempM, mass, tempCons, tempBtype, cons, bType, sortIndex, sortMapIndex, numbers);
}

void updateTetrahedras(uint4*                        o_tetrahedras,
                       uint4*                        tetrahedras,
                       double*                       tempV,
                       const double*                 volum,
                       __GEIGEN__::Matrix3x3d*       tempDmInverse,
                       const __GEIGEN__::Matrix3x3d* dmInverse,
                       const uint32_t*               sortTetIndex,
                       const uint32_t*               sortMapVertIndex,
                       int                           number)
{
    int numbers = number;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _updateTetrahedras<<<blockNum, threadNum>>>(
        o_tetrahedras, tetrahedras, tempV, volum, tempDmInverse, dmInverse, sortTetIndex, sortMapVertIndex, number);
}

void calcVertMChash(uint64_t* _MChash, const double3* _vertexes, const AABB* _MaxBv, int number)
{
    int numbers = number;
    if(numbers < 1)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    _calcVertMChash<<<blockNum, threadNum>>>(_MChash, _vertexes, _MaxBv, number);
}

void sortGeometry(device_TetraData& TetMesh,
                  const AABB*       _MaxBv,
                  const int&        vertex_num,
                  const int&        tetradedra_num,
                  const int&        triangle_num)
{


}

////////////////////////TO DO LATER/////////////////////////////////////////


void compute_H_b(double d, double dHat, double& H)
{
    double t = d - dHat;
    H = (std::log(d / dHat) * -2.0 - t * 4.0 / d) + 1.0 / (d * d) * (t * t);
}

void GIPC::suggestKappa(double& kappa)
{
    if(fixed_kappa_cfg > 0.0)
    {
        kappa = fixed_kappa_cfg;
        return;
    }
    double H_b;
    // [decouple] kappa's only batch-dependent input is the MERGED bboxDiagSize2 (dHat is already
    // abs_dhat-fixed). STIFF_DECOUPLE_THRESH uses the abs_dhat-fixed eff bbox → kappa batch-invariant
    // → env_0's barrier stiffness no longer depends on its batch-mates' contact state.
    double bb = bboxDiagSize2;
    // [abs-kappa consistency] when the user declares an ABSOLUTE contact scale (absolute_dhat>0),
    // κ's scale MUST follow it in ALL modes — deriving κ from the merged scene bbox dilutes the
    // barrier super-linearly with env count/spacing (softer, batch-dependent physics; ablation C2:
    // 258 vs 489 Newton was ENTIRELY this). Same consistency rule as the Newton-exit fix (c1d4d78)
    // and dHat/dTol/fDhat (init). uipc-style: stiffness from a physical contact scale, no bbox.
    // Scenes without absolute_dhat keep the classic bbox derivation.
    // [ablation diag] STIFF_DIAG_KAPPA_MERGEDBB forces the old merged-bbox κ (DIAGNOSTIC ONLY).
    static const bool s_diag_mergedbb = (getenv("STIFF_DIAG_KAPPA_MERGEDBB") != nullptr);
    if(!s_diag_mergedbb
       && absolute_dhat > 0.0 && relative_dhat > 0.0)
        bb = (absolute_dhat * absolute_dhat) / (relative_dhat * relative_dhat);
    if(m_skip_all_collision || dHat <= 0.0 || bb <= 0.0)
    {
        kappa = (min_kappa_cfg > 0.0) ? min_kappa_cfg : 0.0;
        return;
    }
    compute_H_b(1.0e-16 * bb, dHat, H_b);
    if(meanMass == 0.0)
    {
        kappa = minKappaCoef / (4.0e-16 * bb * H_b);
    }
    else
    {
        kappa = minKappaCoef * meanMass / (4.0e-16 * bb * H_b);
    }
    if(min_kappa_cfg > 0.0 && kappa < min_kappa_cfg)
    {
        kappa = min_kappa_cfg;
    }
}

void GIPC::upperBoundKappa(double& kappa)
{
    if(fixed_kappa_cfg > 0.0)
    {
        kappa = fixed_kappa_cfg;
        return;
    }
    double H_b;
    double bb = bboxDiagSize2;   // [abs-kappa consistency] absolute_dhat ⇒ absolute κ scale
    static const bool s_diag_mergedbb = (getenv("STIFF_DIAG_KAPPA_MERGEDBB") != nullptr);
    if(!s_diag_mergedbb          // (see suggestKappa; diag = old-bbox escape)
       && absolute_dhat > 0.0 && relative_dhat > 0.0)
        bb = (absolute_dhat * absolute_dhat) / (relative_dhat * relative_dhat);
    if(m_skip_all_collision || dHat <= 0.0 || bb <= 0.0)
    {
        if(!std::isfinite(kappa))
            kappa = 0.0;
        return;
    }
    compute_H_b(1.0e-16 * bb, dHat, H_b);
    double kappaMax = 100 * minKappaCoef * meanMass / (4.0e-16 * bb * H_b);
    if(meanMass == 0.0)
    {
        kappaMax = 100 * minKappaCoef / (4.0e-16 * bb * H_b);
    }
    if(min_kappa_cfg > 0.0 && kappaMax < min_kappa_cfg)
    {
        kappaMax = min_kappa_cfg;
    }

    if(kappa > kappaMax)
    {
        kappa = kappaMax;
    }
}


void GIPC::syncBodyKappaDesc()
{
    BodyKappaConstDesc desc{};
    if(m_perbody_kappa_enabled && d_body_kappa_scale && _point_body_id && m_perbody_count > 0
       && !m_pergroup_kappa)
    {
        desc.point_body_id = _point_body_id;
        desc.body_scale    = d_body_kappa_scale;
        desc.body_gd_scale = d_body_gd_kappa_scale;
        desc.body_role     = d_body_kappa_role;
        desc.pair_table    = d_pair_kappa_table;
        desc.n_bodies      = m_perbody_count;
        desc.enabled       = 1;
    }
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_body_kappa_desc, &desc, sizeof(BodyKappaConstDesc)));
}

void GIPC::setupPerBodyKappa(int                                n_bodies,
                             const std::vector<double>&         body_mean_mass,
                             const std::vector<int>&            body_role,
                             const std::vector<double>&         user_body_kappa,
                             const std::vector<double>&         user_body_gd_kappa,
                             const std::vector<PairKappaEntry>& user_pair_kappa,
                             bool                               has_user_override)
{
    if(d_body_kappa_scale)    { CUDA_SAFE_CALL(cudaFree(d_body_kappa_scale));        d_body_kappa_scale    = nullptr; d_body_gd_kappa_scale = nullptr; }
    if(d_body_kappa_role)     { CUDA_SAFE_CALL(cudaFree(d_body_kappa_role));         d_body_kappa_role     = nullptr; }
    if(d_pair_kappa_table)    { CUDA_SAFE_CALL(cudaFree(d_pair_kappa_table));        d_pair_kappa_table    = nullptr; }
    if(m_h_pinned_body_kappa) { CUDA_SAFE_CALL(cudaFreeHost(m_h_pinned_body_kappa)); m_h_pinned_body_kappa = nullptr; }
    m_perbody_kappa_enabled = false;
    m_auto_perbody_kappa    = false;
    m_perbody_count         = 0;
    m_fem_kappa_gap_floor   = 0.0;

    static const bool s_no_perbody = [] {
        const char* e = getenv("STIFF_NO_PERBODY_KAPPA");
        return e && e[0] && e[0] != '0';
    }();
    if(n_bodies <= 0 || m_liquid != nullptr || m_pergroup_kappa || !_point_body_id)
    {
        syncBodyKappaDesc();
        return;
    }

    bool has_hetero_fem = false;
    bool has_abd        = false;
    for(int b = 0; b < n_bodies; ++b)
    {
        if(body_role[b] != 2)
            has_abd = true;
    }
    if(m_perbody_kappa_cfg && !s_no_perbody && meanMass > 0.0 && has_abd)
    {
        for(int b = 0; b < n_bodies; ++b)
        {
            if(body_role[b] == 2 && body_mean_mass[b] > 0.0 && body_mean_mass[b] < 0.5 * meanMass)
            {
                has_hetero_fem = true;
                break;
            }
        }
    }

    if(!has_user_override && !has_hetero_fem)
    {
        syncBodyKappaDesc();
        return;
    }

    m_perbody_count         = n_bodies;
    m_h_body_mean_mass      = body_mean_mass;
    m_h_body_kappa_role     = body_role;
    m_h_user_body_kappa     = user_body_kappa;
    m_h_user_body_gd_kappa  = user_body_gd_kappa;
    m_auto_perbody_kappa    = has_hetero_fem;
    m_perbody_kappa_enabled = true;

    CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_pinned_body_kappa,
                                 (size_t)(2 * n_bodies) * sizeof(double),
                                 cudaHostAllocDefault));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_body_kappa_scale,
                              (size_t)(2 * n_bodies) * sizeof(double)));
    d_body_gd_kappa_scale = d_body_kappa_scale + n_bodies;

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_body_kappa_role, (size_t)n_bodies * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemcpy(d_body_kappa_role, m_h_body_kappa_role.data(),
                              (size_t)n_bodies * sizeof(int), cudaMemcpyHostToDevice));

    if(!user_pair_kappa.empty())
    {
        std::vector<double> h_pt((size_t)n_bodies * (size_t)n_bodies, -1.0);
        for(const auto& e : user_pair_kappa)
        {
            if(e.body_a >= 0 && e.body_a < n_bodies && e.body_b >= 0 && e.body_b < n_bodies && e.scale > 0.0)
            {
                h_pt[(size_t)e.body_a * n_bodies + e.body_b] = e.scale;
                h_pt[(size_t)e.body_b * n_bodies + e.body_a] = e.scale;
            }
        }
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_pair_kappa_table,
                                  (size_t)n_bodies * (size_t)n_bodies * sizeof(double)));
        CUDA_SAFE_CALL(cudaMemcpy(d_pair_kappa_table, h_pt.data(),
                                  (size_t)n_bodies * (size_t)n_bodies * sizeof(double),
                                  cudaMemcpyHostToDevice));
    }

    for(int b = 0; b < n_bodies; ++b)
    {
        double auto_s = 1.0;
        if(m_auto_perbody_kappa && m_h_body_kappa_role[b] == 2 && meanMass > 0.0)
            auto_s = std::clamp(m_h_body_mean_mass[b] / meanMass, 0.01, 1.0);
        const double us  = m_h_user_body_kappa[b];
        const double ugd = m_h_user_body_gd_kappa[b];
        m_h_pinned_body_kappa[b]            = auto_s * us;
        m_h_pinned_body_kappa[n_bodies + b] = (ugd >= 0.0) ? (auto_s * ugd) : (auto_s * us);
    }
    CUDA_SAFE_CALL(cudaMemcpy(d_body_kappa_scale, m_h_pinned_body_kappa,
                              (size_t)(2 * n_bodies) * sizeof(double), cudaMemcpyHostToDevice));
    syncBodyKappaDesc();
}

void GIPC::updatePerBodyKappaScales(double fem_grad_kappa)
{
    if(!m_perbody_kappa_enabled || !d_body_kappa_scale || !m_h_pinned_body_kappa
       || m_perbody_count <= 0 || Kappa <= 0.0 || m_pergroup_kappa)
        return;
    double sug_global = 0.0;
    suggestKappa(sug_global);
    double max_global = 1e300;
    upperBoundKappa(max_global);

    static const double s_auto_min = [] {
        const char* e = getenv("STIFF_AUTO_FEM_KAPPA_MIN");
        return (e && e[0]) ? std::clamp(atof(e), 1e-4, 1.0) : 0.02;
    }();
    for(int b = 0; b < m_perbody_count; ++b)
    {
        double auto_s = 1.0;
        if(m_auto_perbody_kappa && m_h_body_kappa_role[b] == 2 && meanMass > 0.0)
        {
            const double mass_ratio = std::clamp(m_h_body_mean_mass[b] / meanMass, s_auto_min, 1.0);
            if(mass_ratio < 0.5)
            {
                const double sug_b  = sug_global * mass_ratio;
                const double max_b  = std::min(Kappa, max_global * mass_ratio);
                const double lo_b   = std::min(sug_b, Kappa);
                const double hi_b   = std::max(lo_b, max_b);
                double       targ_b = std::max({fem_grad_kappa, sug_b, m_fem_kappa_gap_floor});
                targ_b              = std::clamp(targ_b, lo_b, hi_b);
                auto_s              = std::clamp(targ_b / Kappa, s_auto_min, 1.0);
            }
        }
        const double us  = m_h_user_body_kappa[b];
        const double ugd = m_h_user_body_gd_kappa[b];
        m_h_pinned_body_kappa[b]                   = auto_s * us;
        m_h_pinned_body_kappa[m_perbody_count + b] = (ugd >= 0.0) ? (auto_s * ugd) : (auto_s * us);
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(d_body_kappa_scale,
                                   m_h_pinned_body_kappa,
                                   (size_t)(2 * m_perbody_count) * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   cudaStreamPerThread));
    syncBodyKappaDesc();
}

void GIPC::initKappa(device_TetraData& TetMesh)
{
    // [batch-size fix] IPC_Solver calls initKappa() BEFORE the first computeGradientAndHessian(),
    // where per-group κ is normally enabled. On frame 0 that left m_pergroup_kappa=false, so env_0
    // fell back to the GLOBAL Kappa (= -gsum/gsnorm, a reduction over ALL envs' verts → N-dependent)
    // → the batch-SIZE divergence seed. Enable per-group κ here too so env_0 uses its OWN per-env κ
    // (binned over d_point_to_group) from the very first step → N-independent.
    if(getenv("STIFF_PERGROUP_KAPPA") && TetMesh.d_point_to_group
       && TetMesh.h_groups_present   /* [N=1 guard] wildcard p2g -> kappa_grp[-1] OOB */
       && !m_pergroup_kappa)
    {
        m_pergroup_kappa = true;
        m_d_p2g          = TetMesh.d_point_to_group;
        const int NG     = TetMesh.h_group_count;
        m_active_group_count = NG;
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_kappa_group, NG * sizeof(double)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_close_grp, NG * sizeof(int)));
        // [audit lens-E fix] initialize BOTH device buffers at the enable
        // point: whichever enable site fires first, the freshly-malloc'ed
        // m_kappa_group must never be consumed as garbage — seed it with the
        // current scalar Kappa (the per-env initKappa overwrites it when it
        // runs); m_d_close_grp likewise starts as a defined all-zero mask.
        h_kappa_group.assign(NG, Kappa);
        CUDA_SAFE_CALL(cudaMemcpy(m_kappa_group, h_kappa_group.data(),
                                  NG * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemset(m_d_close_grp, 0, NG * sizeof(int)));
        printf("[pergroup-kappa] enabled (early, in initKappa) NG=%d\n", NG);
    }
    bool   perenv_kappa_filled = false;   // [decouple] set when per-env κ replaces the stub broadcast
    double fem_grad_kappa_last = 0.0;
    if(h_cpNum[0] > 0 || h_gpNum > 0)
    {
        static const bool s_det_grad_k =
            (getenv("STIFF_SPMV_DET") != nullptr) || (getenv("STIFF_DIAG_BINNED_GRAD") != nullptr);
        double3* _GE = TetMesh.fb;
        double3* _gc = TetMesh.temp_double3Mem;
        CUDA_SAFE_CALL(cudaMemsetAsync(_gc, 0, vertexNum * sizeof(double3)));
        CUDA_SAFE_CALL(cudaMemsetAsync(_GE, 0, vertexNum * sizeof(double3)));
        if(abd_fem_count_info.fem_point_num > 0 || tetrahedraNum > 0 || softNum > 0)
        {
            calKineticGradient(TetMesh.vertexes, TetMesh.xTilta, _GE, TetMesh.masses, vertexNum);
        }
        if(tetrahedraNum > 0 || softNum > 0)
        {
            zeroBinnedGrad();
            if(tetrahedraNum > 0)
            {
                calculate_fem_gradient(TetMesh.DmInverses,
                                       TetMesh.vertexes,
                                       TetMesh.tetrahedras,
                                       TetMesh.volum,
                                       _GE,
                                       tetrahedraNum,
                                       TetMesh.lengthRate,
                                       TetMesh.volumeRate,
                                       IPC_dt);
            }
            computeSoftConstraintGradient(_GE);
            combineBinnedGrad(_GE);
        }
        if(s_det_grad_k)
        {
            zeroBinnedGrad();
            computeGroundGradient(_gc, 1.0, false, false);
            calBarrierGradient(_gc, 1.0, nullptr, nullptr, nullptr, 0.0, false, false);
            combineBinnedGrad(_gc);
        }
        else
        {
            set_binned_on(0);
            set_det_reduce(0);
            computeGroundGradient(_gc, 1.0, false, false);
            calBarrierGradient(_gc, 1.0, nullptr, nullptr, nullptr, 0.0, false, false);
        }

        int fem_offset = abd_fem_count_info.fem_point_offset;
        int fem_count  = abd_fem_count_info.fem_point_num;
        double gsum    = 0.0;
        double gsnorm  = 0.0;
        if(fem_count > 0)
        {
            static const bool s_kappa_legacy = (getenv("STIFF_SPMV_DET") != nullptr)
                                            || (getenv("STIFF_NO_KAPPA_FUSE") != nullptr);
            if(s_kappa_legacy)
            {
                gsum = reduction2Kappa(
                    0, _gc + fem_offset, _GE + fem_offset, pcg_data.squeue, fem_count);
                gsnorm = reduction2Kappa(
                    1, _gc + fem_offset, _GE + fem_offset, pcg_data.squeue, fem_count);
            }
            else
            {
                double* d_k2 = ensure_reduce_scratch(8);
                CUDA_SAFE_CALL(cudaMemsetAsync(d_k2, 0, 2 * sizeof(double), cudaStreamPerThread));
                const int bn = std::min(256, (fem_count + 255) / 256);
                _reduct_kappa_dot_sqn_k<<<bn, 256, 0, cudaStreamPerThread>>>(
                    _gc + fem_offset, _GE + fem_offset, d_k2, fem_count);
                ensureHostMailbox();
                CUDA_SAFE_CALL(cudaMemcpyAsync(
                    m_h_mailbox->scalars_d, d_k2, 2 * sizeof(double), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                syncHostMailbox();
                gsum   = m_h_mailbox->scalars_d[0];
                gsnorm = m_h_mailbox->scalars_d[1];
            }
            if(gsnorm > 0.0 && -gsum > 0.0)
                fem_grad_kappa_last = -gsum / gsnorm;
        }

        double abd_gsum   = 0.0;
        double abd_gsnorm = 0.0;
        if(abd_fem_count_info.abd_body_num > 0)
        {
            const int abd_dofs = static_cast<int>(abd_fem_count_info.abd_body_num) * 12;
            m_abd_system->setup_abd_non_contact_gradient(*m_abd_sim_data);
            m_abd_system->temp_system_gradient.resize(abd_dofs);
            CUDA_SAFE_CALL(cudaMemcpyAsync(
                m_abd_system->temp_system_gradient.buffer_view().data(),
                m_abd_system->system_gradient.buffer_view().data(),
                (size_t)abd_dofs * sizeof(double),
                cudaMemcpyDeviceToDevice));
            m_abd_system->add_abd_contact_gradient(
                *m_abd_sim_data,
                muda::CBufferView<double3>{_gc, abd_fem_count_info.abd_point_num});

            double* d_abd_out = ensure_reduce_scratch(512);
            _abd_init_kappa_reduce_k<<<1, 256>>>(
                m_abd_system->system_gradient.buffer_view().data(),
                m_abd_system->temp_system_gradient.buffer_view().data(),
                abd_dofs,
                d_abd_out);
            double h_abd_out[2] = {0.0, 0.0};
            CUDA_SAFE_CALL(cudaMemcpy(
                h_abd_out, d_abd_out, 2 * sizeof(double), cudaMemcpyDeviceToHost));
            abd_gsum   = h_abd_out[0];
            abd_gsnorm = h_abd_out[1];
            gsum += abd_gsum;
            gsnorm += abd_gsnorm;
        }
        if(getenv("STIFF_SEED_DIAG"))
            printf("[seed-kappa-dof] fem(dot=%.17e,norm=%.17e) "
                   "abd(dot=%.17e,norm=%.17e) total(dot=%.17e,norm=%.17e)\n",
                   gsum - abd_gsum, gsnorm - abd_gsnorm,
                   abd_gsum, abd_gsnorm, gsum, gsnorm);
        //CUDA_SAFE_CALL(cudaFree(_gc));
        //CUDA_SAFE_CALL(cudaFree(_GE));
        double minKappa = gsnorm > 0.0 ? -gsum / gsnorm : 0.0;
        if(minKappa > 0.0)
        {
            Kappa = minKappa;
        }
        suggestKappa(minKappa);
        if(Kappa < minKappa)
        {
            Kappa = minKappa;
        }
        if(m_kappa_gap_floor > Kappa)
        {
            Kappa = m_kappa_gap_floor;
        }
        upperBoundKappa(Kappa);
        if(fixed_kappa_cfg > 0.0)
            Kappa = fixed_kappa_cfg;
        {   // [diag] STIFF_PRINT_KAPPA=1 prints the adaptive barrier stiffness per step; STIFF_FIXED_KAPPA=<value> pins it (experiment)
            static const char* fixed_env = getenv("STIFF_FIXED_KAPPA");
            static const bool  print_env = getenv("STIFF_PRINT_KAPPA") != nullptr;
            if(fixed_env && atof(fixed_env) > 0.0) Kappa = atof(fixed_env);
            static int s_kappa_calls = 0;
            ++s_kappa_calls;
            if(print_env) printf("[kappa] call %d: minKappa %.6e -> Kappa %.6e (meanMass %.6e)\n", s_kappa_calls, minKappa, Kappa, meanMass);
        }
        // [decouple] PER-ENV initKappa: the global minKappa = -gsum/gsnorm above is a GLOBAL
        // reduction over ALL envs' DOFs → batch-dependent, and it overrides the batch-invariant
        // suggestKappa. Here we instead set each env's κ from ITS OWN gradient ratio. The DOF
        // representation must match the global path: free FEM vertices plus each ABD body's 12
        // generalized DOFs. ABD collision vertices must not be treated as independent DOFs.
        // suggested (=minKappa after suggestKappa, eff-bbox) is the batch-invariant floor; kmax the cap.
        if(getenv("STIFF_DECOUPLE_THRESH") && m_pergroup_kappa && m_kappa_group
           && TetMesh.d_point_to_group)
        {
            const int NG = TetMesh.h_group_count;
            static double* d_gsum_bin = nullptr; static double* d_gsnorm_bin = nullptr;
            static double* d_gsum_g = nullptr;   static double* d_gsnorm_g = nullptr;
            if(!d_gsum_bin) {
                cudaMalloc((void**)&d_gsum_bin,   (size_t)kEnvAlphaSlots * BINNED_K * sizeof(double));
                cudaMalloc((void**)&d_gsnorm_bin, (size_t)kEnvAlphaSlots * BINNED_K * sizeof(double));
                cudaMalloc((void**)&d_gsum_g,     kEnvAlphaSlots * sizeof(double));
                cudaMalloc((void**)&d_gsnorm_g,   kEnvAlphaSlots * sizeof(double));
            }
            cudaMemset(d_gsum_bin,   0, (size_t)NG * BINNED_K * sizeof(double));
            cudaMemset(d_gsnorm_bin, 0, (size_t)NG * BINNED_K * sizeof(double));
            int bs = 256;
            if(fem_count > 0)
            {
                int gs = (fem_count + bs - 1) / bs;
                _per_env_kappa_deposit<<<gs, bs>>>(
                    TetMesh.d_point_to_group + fem_offset,
                    _gc + fem_offset,
                    _GE + fem_offset,
                    d_gsum_bin,
                    d_gsnorm_bin,
                    fem_count,
                    NG);
            }
            int abd_body_count = static_cast<int>(abd_fem_count_info.abd_body_num);
            if(abd_body_count > 0 && TetMesh.d_body_to_group)
            {
                int abd_dof_count = abd_body_count * 12;
                int gs = (abd_dof_count + bs - 1) / bs;
                _per_env_abd_kappa_deposit<<<gs, bs>>>(
                    TetMesh.d_body_to_group,
                    m_abd_system->system_gradient.buffer_view().data(),
                    m_abd_system->temp_system_gradient.buffer_view().data(),
                    d_gsum_bin,
                    d_gsnorm_bin,
                    abd_body_count,
                    NG);
            }
            _per_env_kappa_combine<<<(NG + bs - 1) / bs, bs>>>(d_gsum_g, d_gsnorm_g,
                                                               d_gsum_bin, d_gsnorm_bin, NG);
            double suggested = minKappa;   // batch-invariant (suggestKappa wrote it, eff bbox)
            double H_b, bb = (absolute_dhat > 0.0 && relative_dhat > 0.0)
                             ? (absolute_dhat * absolute_dhat) / (relative_dhat * relative_dhat)
                             : bboxDiagSize2;
            compute_H_b(1.0e-16 * bb, dHat, H_b);
            double kmax = 100.0 * minKappaCoef * (meanMass == 0.0 ? 1.0 : meanMass)
                          / (4.0e-16 * bb * H_b);
            // [perf/device-residence] finalize κ per env ON DEVICE (in m_kappa_group) — no D2H(gsum/gsnorm)
            // + host loop + H2D. suggested/kmax are env-independent scalars → bit-identical → strict OK.
            _per_env_kappa_finalize<<<(NG + bs - 1) / bs, bs>>>(d_gsum_g, d_gsnorm_g,
                                                               m_kappa_group, NG, suggested, kmax);
            if(getenv("STIFF_SEED_DIAG"))   // diag only: mirror first entries back for the print below
            {
                if((int)h_kappa_group.size() < NG) h_kappa_group.resize(NG, Kappa);
                CUDA_SAFE_CALL(cudaMemcpy(h_kappa_group.data(), m_kappa_group,
                                          NG * sizeof(double), cudaMemcpyDeviceToHost));
            }
            perenv_kappa_filled = true;
        }
    }

    // [multi-env per-group κ] broadcast the init κ to all groups (STUB: all groups = global κ).
    // SKIPPED when the per-env initKappa above filled m_kappa_group with true per-env values.
    if(m_pergroup_kappa && m_kappa_group && !perenv_kappa_filled)
    {
        const int NG = TetMesh.h_group_count;
        if((int)h_kappa_group.size() < NG) h_kappa_group.resize(NG, Kappa);
        for(int g = 0; g < NG; g++) h_kappa_group[g] = Kappa;
        CUDA_SAFE_CALL(cudaMemcpy(m_kappa_group, h_kappa_group.data(), NG * sizeof(double), cudaMemcpyHostToDevice));
    }
    if(m_perbody_kappa_enabled && !m_pergroup_kappa)
    {
        updatePerBodyKappaScales(fem_grad_kappa_last);
    }
    //printf("Kappa ====== %f\n", Kappa);
    if(getenv("STIFF_SEED_DIAG"))
        printf("[seed-kappa] Kappa=%.17g kappa_group[0]=%.17g kappa_group[1]=%.17g h_cpNum0=%u perenv_filled=%d\n",
               Kappa, (h_kappa_group.size() > 0 ? h_kappa_group[0] : -1.0),
               (h_kappa_group.size() > 1 ? h_kappa_group[1] : -1.0), h_cpNum[0], (int)perenv_kappa_filled);
}


void GIPC::partitionContactHessian()
{
    if(gipc_global_triplet.global_collision_triplet_offset <= 0)
    {
        gipc_global_triplet.fem_fem_contact_num = 0;
        gipc_global_triplet.abd_fem_contact_num = 0;
        gipc_global_triplet.fem_abd_contact_num = 0;
        gipc_global_triplet.abd_abd_contact_num = 0;
        gipc_global_triplet.h_fem_fem_contact_start_id = 0;
        gipc_global_triplet.h_abd_fem_contact_start_id = 0;
        gipc_global_triplet.h_fem_abd_contact_start_id = 0;
        gipc_global_triplet.h_abd_abd_contact_start_id = 0;
        return;
    }

    // Contact partitioning is itself an out-of-place reorder: assembled
    // triplets live in [0,n), while _reorder_triplets writes [n,2n) before
    // the ranges are copied back. Dynamic pre-assembly growth only guarantees
    // [0,n), and the global converter's equivalent safety net runs later.
    // Grow here from the exact contact count while preserving [0,n).
    // [audit lens-A fix] use the GUARDED preserve API: the old bare
    // resize_triplets+reserve_triplets pair silently DESTROYED the live
    // triplets whenever contact_triplet_count exceeded the current capacity
    // (resize() is free->malloc on growth) — reachable in hybrid mode, which
    // skips the [P1-dyn] frame-start bound grow entirely. The guarded call
    // throws loudly instead of ever corrupting the matrix.
    const size_t contact_triplet_count = static_cast<size_t>(
        gipc_global_triplet.global_collision_triplet_offset);
    gipc_global_triplet.ensure_capacity_preserve(contact_triplet_count,
                                                 2 * contact_triplet_count);

    // Hash values are strictly in {0,1,2,3} (2 bits) -> 1 radix pass instead of 8.
    muda::DeviceRadixSort().SortPairs(gipc_global_triplet.block_hash_value(),
                                      gipc_global_triplet.block_sort_hash_value(),
                                      gipc_global_triplet.block_index(),
                                      gipc_global_triplet.block_sort_index(),
                                      gipc_global_triplet.global_collision_triplet_offset,
                                      0,
                                      2);

    int threadNum = 256;

    LaunchCudaKernal_default(
        gipc_global_triplet.global_collision_triplet_offset,
        threadNum,
        0,
        _reorder_triplets,
        gipc_global_triplet.block_row_indices(),
        gipc_global_triplet.block_col_indices(),
        gipc_global_triplet.block_values(),
        gipc_global_triplet.block_row_indices(gipc_global_triplet.global_collision_triplet_offset),
        gipc_global_triplet.block_col_indices(gipc_global_triplet.global_collision_triplet_offset),
        gipc_global_triplet.block_values(gipc_global_triplet.global_collision_triplet_offset),
        (const uint32_t*)gipc_global_triplet.block_sort_index(),
        gipc_global_triplet.global_collision_triplet_offset);

    //gipc_global_triplet.d_abd_abd_contact_start_id = -1;
    //gipc_global_triplet.d_abd_fem_contact_start_id = -1;
    //gipc_global_triplet.d_fem_abd_contact_start_id = -1;
    //gipc_global_triplet.d_fem_fem_contact_start_id = -1;

    CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.d_contact_start_block,
                                   -1,
                                   4 * sizeof(int),
                                   cudaStreamPerThread));

    size_t shareMem = (threadNum + 1) * sizeof(int);
    LaunchCudaKernal_default(gipc_global_triplet.global_collision_triplet_offset,
                             threadNum,
                             shareMem,
                             _partition_collision_triplets,
                             (const uint64_t*)gipc_global_triplet.block_sort_hash_value(),
                             gipc_global_triplet.d_abd_abd_contact_start_id,
                             gipc_global_triplet.d_abd_fem_contact_start_id,
                             gipc_global_triplet.d_fem_abd_contact_start_id,
                             gipc_global_triplet.d_fem_fem_contact_start_id,
                             //abd_fem_count_info.abd_point_num,
                             gipc_global_triplet.global_collision_triplet_offset);


    //gipc_global_triplet.h_abd_abd_contact_start_id =
    //    gipc_global_triplet.d_abd_abd_contact_start_id;
    //gipc_global_triplet.h_abd_fem_contact_start_id =
    //    gipc_global_triplet.d_abd_fem_contact_start_id;
    //gipc_global_triplet.h_fem_abd_contact_start_id =
    //    gipc_global_triplet.d_fem_abd_contact_start_id;
    //gipc_global_triplet.h_fem_fem_contact_start_id =
    //    gipc_global_triplet.d_fem_fem_contact_start_id;

    // ②-D2H: single batched copy of the 4 contiguous start-ids (block[0..3])
    // replaces 4 separate blocking D2H (each of which drains the GPU).
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->scalars_i,
                                   gipc_global_triplet.d_abd_abd_contact_start_id,
                                   4 * sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   cudaStreamPerThread));
    syncHostMailbox();
    gipc_global_triplet.h_abd_abd_contact_start_id = m_h_mailbox->scalars_i[0];
    gipc_global_triplet.h_abd_fem_contact_start_id = m_h_mailbox->scalars_i[1];
    gipc_global_triplet.h_fem_abd_contact_start_id = m_h_mailbox->scalars_i[2];
    gipc_global_triplet.h_fem_fem_contact_start_id = m_h_mailbox->scalars_i[3];


    if(gipc_global_triplet.h_fem_fem_contact_start_id >= 0)
    {
        if(gipc_global_triplet.h_abd_fem_contact_start_id > 0)
        {
            gipc_global_triplet.fem_fem_contact_num =
                gipc_global_triplet.h_abd_fem_contact_start_id
                - gipc_global_triplet.h_fem_fem_contact_start_id;
            if(gipc_global_triplet.h_fem_abd_contact_start_id > 0)
            {
                gipc_global_triplet.abd_fem_contact_num =
                    gipc_global_triplet.h_fem_abd_contact_start_id
                    - gipc_global_triplet.h_abd_fem_contact_start_id;

                gipc_global_triplet.fem_abd_contact_num =
                    gipc_global_triplet.h_abd_abd_contact_start_id
                    - gipc_global_triplet.h_fem_abd_contact_start_id;
            }
            else
            {
                gipc_global_triplet.abd_fem_contact_num =
                    gipc_global_triplet.h_abd_abd_contact_start_id
                    - gipc_global_triplet.h_abd_fem_contact_start_id;

                gipc_global_triplet.fem_abd_contact_num = 0;
            }
            gipc_global_triplet.abd_abd_contact_num =
                gipc_global_triplet.global_collision_triplet_offset
                - gipc_global_triplet.h_abd_abd_contact_start_id;
        }
        else if(gipc_global_triplet.h_abd_abd_contact_start_id > 0)
        {
            gipc_global_triplet.fem_fem_contact_num =
                gipc_global_triplet.h_abd_abd_contact_start_id
                - gipc_global_triplet.h_fem_fem_contact_start_id;
            gipc_global_triplet.abd_abd_contact_num =
                gipc_global_triplet.global_collision_triplet_offset
                - gipc_global_triplet.h_abd_abd_contact_start_id;

            gipc_global_triplet.abd_fem_contact_num = 0;
            gipc_global_triplet.fem_abd_contact_num = 0;
        }
        else
        {
            gipc_global_triplet.fem_fem_contact_num =
                gipc_global_triplet.global_collision_triplet_offset;

            gipc_global_triplet.abd_abd_contact_num = 0;

            gipc_global_triplet.abd_fem_contact_num = 0;
            gipc_global_triplet.fem_abd_contact_num = 0;
        }
    }
    else if(gipc_global_triplet.h_abd_abd_contact_start_id >= 0)
    {
        gipc_global_triplet.abd_abd_contact_num =
            gipc_global_triplet.global_collision_triplet_offset;

        gipc_global_triplet.fem_fem_contact_num = 0;
        gipc_global_triplet.abd_fem_contact_num = 0;
        gipc_global_triplet.fem_abd_contact_num = 0;
    }
    else
    {
        gipc_global_triplet.abd_abd_contact_num = 0;
        gipc_global_triplet.fem_fem_contact_num = 0;
        gipc_global_triplet.abd_fem_contact_num = 0;
        gipc_global_triplet.fem_abd_contact_num = 0;
    }

    gipc_global_triplet.h_fem_fem_contact_start_id = 0;
    gipc_global_triplet.h_abd_fem_contact_start_id =
        gipc_global_triplet.h_fem_fem_contact_start_id + gipc_global_triplet.fem_fem_contact_num;
    gipc_global_triplet.h_fem_abd_contact_start_id =
        gipc_global_triplet.h_abd_fem_contact_start_id + gipc_global_triplet.abd_fem_contact_num;
    gipc_global_triplet.h_abd_abd_contact_start_id =
        gipc_global_triplet.h_fem_abd_contact_start_id + gipc_global_triplet.fem_abd_contact_num;

    CUDA_SAFE_CALL(
        cudaMemcpyAsync(gipc_global_triplet.block_row_indices(),
                        gipc_global_triplet.block_row_indices() + gipc_global_triplet.global_collision_triplet_offset,
                        gipc_global_triplet.global_collision_triplet_offset * sizeof(int),
                        cudaMemcpyDeviceToDevice,
                        cudaStreamPerThread));

    CUDA_SAFE_CALL(
        cudaMemcpyAsync(gipc_global_triplet.block_col_indices(),
                        gipc_global_triplet.block_col_indices() + gipc_global_triplet.global_collision_triplet_offset,
                        gipc_global_triplet.global_collision_triplet_offset * sizeof(int),
                        cudaMemcpyDeviceToDevice,
                        cudaStreamPerThread));

    CUDA_SAFE_CALL(cudaMemcpyAsync(
        gipc_global_triplet.block_values(),
        gipc_global_triplet.block_values() + gipc_global_triplet.global_collision_triplet_offset,
        gipc_global_triplet.global_collision_triplet_offset * sizeof(Eigen::Matrix3d),
        cudaMemcpyDeviceToDevice,
        cudaStreamPerThread));
}

static void _dbg_ksum_comm(const char* name, const void* dptr, size_t nbytes);  // [4.3 fwd]
#define KSEG(nm) if(getenv("STIFF_KSUM")) { cudaDeviceSynchronize(); \
    _dbg_ksum_comm(nm, gipc_global_triplet.block_values(), \
        (size_t)gipc_global_triplet.global_triplet_offset * 9 * sizeof(double)); }

// [decouple probe] file-scope frame/k counters so computeGradientAndHessian can gate per-stage
// shape-gradient dumps (set by solve_subIP). STIFF_SHAPE_STAGE dumps shape_grads after kinetic
// (.s1) and after the elastic bracket (.s2) → cross-batch compare splits kinetic vs elastic.
int g_dec_frame = -1;   // [decouple probe] non-static so other TUs (pcg_solver) can gate dumps by frame/k
int g_dec_k     = -1;

float GIPC::computeGradientAndHessian(device_TetraData& TetMesh)
{
    gipc::Timer timer{"cal_gradient_hessian"};

    // [multienv-mode] one-time: fast plain-atomic gradient for merged/isolated (STIFF_FAST_GRAD),
    // binned order-free gradient for strict/default. Set once (device symbol).
    static bool s_binned_set = false;
    if(!s_binned_set)
    {   // [det-gating] POSITIVE gate: determinism machinery is strict-mode opt-in
        // (STIFF_SPMV_DET, set by mode=strict). merged/isolated never pay the
        // bit-identity tax, даже when the python resolve layer is bypassed.
        // STIFF_DIAG_BINNED_GRAD=1 forces binned (diagnostics).
        int det = (getenv("STIFF_SPMV_DET") || getenv("STIFF_DIAG_BINNED_GRAD")) ? 1 : 0;
        set_binned_on(det);
        set_det_reduce(det);   // fem/MAS/ABD binned_deposit users, centrally
        s_binned_set = true;
    }

    // [multi-env P2] capture d_point_to_group + enable per-env BVH (once). buildCP uses these
    // lazily (it has no TetMesh). STIFF_PERENV_BVH gates; needs grouped envs (d_point_to_group).
    if((getenv("STIFF_PERENV_BVH") || getenv("STIFF_DECOUPLE_THRESH")
        || getenv("STIFF_PERENV_ALPHA"))
       && TetMesh.d_point_to_group
       && TetMesh.h_groups_present)   // [N=1 guard] all -1 p2g -> per-env index excludes
                                      // EVERY prim (active=0) -> ZERO self-collision
    {
        if(getenv("STIFF_PERENV_BVH"))
            m_perenv_bvh = true;
        m_d_p2g                = TetMesh.d_point_to_group;
        m_active_group_count   = TetMesh.h_group_count;
        m_d_b2g                = TetMesh.d_body_to_group;        // [iron-law] for env quarantine
        m_collision_body_count = TetMesh.collision_body_num;
    }
    // [multi-env cross-env diagnostic] capture p2g + report env0-vs-env1 vertex divergence at the
    // START of each gradient/Hessian (= verts from the previous step's line search). STIFF_XENV.
    if(getenv("STIFF_XENV") && TetMesh.d_point_to_group)
    {
        m_d_p2g = TetMesh.d_point_to_group;
        static int _xc = 0;
        char lbl[48]; snprintf(lbl, sizeof(lbl), "verts call#%d", _xc++);
        xenvDiff(_vertexes, lbl);
    }
    // [multi-env per-group κ] enable + allocate (once). STIFF_PERGROUP_KAPPA gates; needs groups.
    if(getenv("STIFF_PERGROUP_KAPPA") && TetMesh.d_point_to_group
       && TetMesh.h_groups_present   /* [N=1 guard] wildcard p2g -> kappa_grp[-1] OOB */
       && !m_pergroup_kappa)
    {
        m_pergroup_kappa = true;
        m_d_p2g          = TetMesh.d_point_to_group;
        const int NG     = TetMesh.h_group_count;
        m_active_group_count = NG;
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_kappa_group, NG * sizeof(double)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_close_grp, NG * sizeof(int)));
        // [audit lens-E fix] initialize BOTH device buffers at the enable
        // point: whichever enable site fires first, the freshly-malloc'ed
        // m_kappa_group must never be consumed as garbage — seed it with the
        // current scalar Kappa (the per-env initKappa overwrites it when it
        // runs); m_d_close_grp likewise starts as a defined all-zero mask.
        h_kappa_group.assign(NG, Kappa);
        CUDA_SAFE_CALL(cudaMemcpy(m_kappa_group, h_kappa_group.data(),
                                  NG * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemset(m_d_close_grp, 0, NG * sizeof(int)));
        printf("[pergroup-kappa] enabled, NG=%d\n", NG);
    }

    static const bool s_det_grad =
        (getenv("STIFF_SPMV_DET") != nullptr) || (getenv("STIFF_DIAG_BINNED_GRAD") != nullptr);
    CUDA_SAFE_CALL(cudaMemsetAsync(TetMesh.fb, 0, vertexNum * sizeof(double3)));
    if(s_det_grad)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(g_grad_binned, 0,
                                       3 * (size_t)vertexNum * BINNED_K * sizeof(double)));
    }

    // [multi-env determinism 4.3] zero the reserved-but-unwritten triplet slots (block values +
    // row/col). The contact reservations are provable UPPER BOUNDS (M12/M9/M6 slots per pair,
    // atomic-ranked friction slots) → unwritten slots otherwise hold GARBAGE that the converter
    // processes → non-deterministic matrix. Zeroing makes them (0,0)=0 (benign + deterministic).
    // [nv-port 1 / feat/mpm-liquid 10-09] Only the contact sections at the head of the stream
    // (barrier, friction, ground) can hold such slots: every later writer fills its slots completely
    // (FEM 10 per tet incl. zero blocks, ABD body/joint/stitch/contact, M3.5 at its exact count,
    // liquid voxels and chain rule, mass, pins) and the converter / partition / ABD scratch regions
    // are written before they are read. So zero [0, contact end) instead of the whole capacity
    // (5.4 GB + 2 x 0.3 GB per Newton iteration on case2) -- bit-identical.
    // STIFF_TRIPLET_FULL_MEMSET=1 restores the whole-capacity memset; STIFF_TRIPLET_POISON=1
    // fills everything past the contact prefix with NaN / -1 to prove nothing reads it unwritten.
    {
        static const bool s_full   = getenv("STIFF_TRIPLET_FULL_MEMSET") != nullptr;
        static const bool s_poison = getenv("STIFF_TRIPLET_POISON") != nullptr;
        size_t            cap      = gipc_global_triplet.triplet_capacity();
        long long         contact_end =
            static_cast<long long>(h_cpNum[4]) * M12_Off + static_cast<long long>(h_cpNum[3]) * M9_Off
            + static_cast<long long>(h_cpNum[2]) * M6_Off + static_cast<long long>(h_gpNum);
#ifdef USE_FRICTION
        contact_end += static_cast<long long>(h_cpNum_last[4]) * M12_Off
                       + static_cast<long long>(h_cpNum_last[3]) * M9_Off
                       + static_cast<long long>(h_cpNum_last[2]) * M6_Off
                       + static_cast<long long>(h_gpNum_last);
#endif
        size_t n = s_full ? cap : std::min(cap, static_cast<size_t>(std::max(0LL, contact_end)));
        if(n > 0)
        {
            CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.block_values(), 0, n * 9 * sizeof(double)));
            CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.block_row_indices(), 0, n * sizeof(int)));
            CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.block_col_indices(), 0, n * sizeof(int)));
        }
        if(s_poison && cap > n)
        {
            CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.block_values() + n, 0xFF, (cap - n) * 9 * sizeof(double)));
            CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.block_row_indices() + n, 0xFF, (cap - n) * sizeof(int)));
            CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.block_col_indices() + n, 0xFF, (cap - n) * sizeof(int)));
        }
    }

    //muda::BufferView<double3>{TetMesh.shape_grads, vertexNum}.fill(double3{0, 0, 0});


    auto shape_grads   = TetMesh.shape_grads;
    auto contact_grads = TetMesh.fb;
    {
        gipc::Timer timer{"cal_kinetic_gradient"};
        calKineticGradient(
            TetMesh.vertexes, TetMesh.xTilta, shape_grads, TetMesh.masses, vertexNum);
    }
    if(getenv("STIFF_XENV") && m_d_p2g) xenvDiff(shape_grads, "  a.kinetic");

    // [decouple probe] sub-stage 1: shape_grads = kinetic only (per-vertex-local, expect clean).
    if(getenv("STIFF_SHAPE_STAGE") && getenv("STIFF_GRAD_PRE") && TetMesh.d_point_to_group
       && g_dec_frame == atoi(getenv("STIFF_DUMP_FRAME"))
       && g_dec_k == (getenv("STIFF_PROBE_K") ? atoi(getenv("STIFF_PROBE_K")) : 0))
    {
        std::vector<double3> h(vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(h.data(), shape_grads, vertexNum*sizeof(double3), cudaMemcpyDeviceToHost));
        FILE* a=fopen((std::string(getenv("STIFF_GRAD_PRE"))+".s1").c_str(),"wb");
        if(a){fwrite(h.data(),sizeof(double3),vertexNum,a);fclose(a);}
        printf("[shape-stage] s1 (kinetic) dumped @frame %d k=%d\n", g_dec_frame, g_dec_k);
    }

    // [v0.8.5.1 frame-start grow] Capture the previous iteration's EXACT stream length
    // before the reset — it predicts this iteration's converter need (2*length) far
    // more tightly than the M12_Off-blocks-per-pair worst-case bound can.
    const long long prev_triplet_len = gipc_global_triplet.global_triplet_offset;
    gipc_global_triplet.global_triplet_offset = 0;

    // [P1-dyn] Grow the global triplet buffer BEFORE any assembly writes, to a PROVABLE
    // UPPER BOUND on this step's triplet count (so the unchecked assembly kernels can
    // NEVER overflow — not merely "usually fit"). The bound:
    //   - fixed (topology) internal triplets: m_fixed_triplet_base + fem_point (exact)
    //   - collision: h_cpNum[0] is the EXACT number of contact pairs calBarrier iterates;
    //     any pair writes at most M12_Off 3x3 blocks, so M12_Off*h_cpNum[0] >= the real
    //     collision-triplet count for ANY type mix (PP/PE/PT/EE). Same for lagged
    //     friction (h_cpNum_last[0]) and ground (h_gpNum, generous *M6_Off).
    // Non-hybrid only; hybrid keeps the worst-case finalize allocation.
    if(m_dynamic_triplet)
    {
        // NOTE: this is only a pre-assembly ESTIMATE. h_cpNum[0] here is not the
        // count the ABD assembly ends up partitioning, so it can under-shoot; the
        // exact growth happens in setup_abd_system_gradient_and_hessian.cu once
        // new_triplet_offset is known. Do not "fix" contact-dense overflows here.
        long long bound = m_fixed_triplet_base
            + static_cast<long long>(abd_fem_count_info.fem_point_num)
            + static_cast<long long>(h_cpNum[0]) * M12_Off     // all contact pairs x max blocks
            + static_cast<long long>(h_gpNum) * M6_Off;        // ground (generous)
#ifdef USE_FRICTION
        bound += static_cast<long long>(h_cpNum_last[0]) * M12_Off
               + static_cast<long long>(h_gpNum_last) * M6_Off;
#endif
        // [abd-assembly headroom] setup_abd_system_gradient_and_hessian.cu writes
        // its blocks at new_triplet_offset, which ALSO carries the ABD system's
        // own fixed blocks: abd_body_count*10 plus stitch*4 and the joint/drive
        // block groups. None of those were in this bound -- they were merely
        // absorbed by the 4096 slack below, so a scene with a dense ABD surface
        // AND many stitch springs (measured: a 6720-face tile + 383 stitches)
        // wrote past the end of block_values and died with an illegal memory
        // access at setup_abd_system_gradient_and_hessian.cu[684]. Small scenes
        // (peg: 264 stitches on 68-face bodies) fitted in the slack, which is why
        // this only ever surfaced on a dense grasped object.
        {
            const long long n_abd = static_cast<long long>(abd_fem_count_info.abd_body_num);
            long long abd_blocks = n_abd * 10 + static_cast<long long>(softNum) * 4;
            if(m_abd_system)
                abd_blocks += 16LL * (m_abd_system->m_num_joints
                                      + m_abd_system->m_num_revolute_driving
                                      + m_abd_system->m_num_prismatic
                                      + m_abd_system->m_num_prismatic_driving
                                      + m_abd_system->m_num_mag_body_pairs);
            bound += abd_blocks;
        }
        bound += 4096;                                          // fixed slack
        // [v0.8.5.1] This is the ONE point where the triplet buffer provably holds no
        // live data (offset just reset; the previous stream was fully consumed by its
        // solve) — so growth here may legally DISCARD (free→malloc, no copy, no
        // old+new transient): the [P0-mem] memory property, at the location where its
        // "nothing to preserve" premise is actually true. Size for BOTH consumers:
        //   - assembly writes [0:length): 1*bound covers it (provable upper bound);
        //   - the converter needs 2*length_now at the build point. length_now is
        //     unknown here; predict from the previous iteration's EXACT length with
        //     35% jump headroom (2.7 = 2 x 1.35). A plain 2*prev misses exactly the
        //     frames that matter: the towel-strict trigger was a +26% single-frame
        //     contact jump (2*prev=267864 < cap while 2*length_now=336938 > cap).
        // Jumps >35% per Newton iteration fall through to ensure_capacity_preserve
        // at the build point — the correctness backstop: rare, one transient copy,
        // always correct. Margin (30% capped at 512MB) lives in the callee.
        long long conv_pred = 27 * prev_triplet_len / 10;
        long long target    = bound > conv_pred ? bound : conv_pred;
        if(gipc_global_triplet.triplet_capacity() < static_cast<size_t>(target))
        {
            gipc_global_triplet.ensure_capacity_discard(static_cast<size_t>(target));
            // The whole-buffer determinism memset above ran on the OLD allocation;
            // re-zero the fresh one (grow iterations only, so effectively free).
            size_t cap = gipc_global_triplet.triplet_capacity();
            CUDA_SAFE_CALL(cudaMemset(gipc_global_triplet.block_values(), 0, cap * 9 * sizeof(double)));
            CUDA_SAFE_CALL(cudaMemset(gipc_global_triplet.block_row_indices(), 0, cap * sizeof(int)));
            CUDA_SAFE_CALL(cudaMemset(gipc_global_triplet.block_col_indices(), 0, cap * sizeof(int)));
        }
        if(gipc_global_triplet.global_external_max_capcity < bound)
        {
            gipc_global_triplet.resize_collision_hash_size(static_cast<size_t>(bound * 1.1));
            gipc_global_triplet.global_external_max_capcity = static_cast<int>(bound * 1.1);
        }
    }

    {
        gipc::Timer timer{"cal_barrier_gradient_hessian"};
        CUDA_SAFE_CALL(cudaMemsetAsync(_cpNum, 0, 5 * sizeof(uint32_t)));
        //calBarrierHessian();
        //calBarrierGradient(contact_grads, Kappa);

        static const bool s_bar_trace = (getenv("STIFF_BAR_TRACE") != nullptr);
        static const int  s_bar_t0    = getenv("STIFF_BAR_TGT0") ? atoi(getenv("STIFF_BAR_TGT0")) : -1;
        static const int  s_bar_t1    = getenv("STIFF_BAR_TGT1") ? atoi(getenv("STIFF_BAR_TGT1")) : -1;
        static int        _bc         = 0;
        const bool        bar_on      = (s_bar_trace && _bc++ == 0);
        if(bar_on)
            set_bar_targets(1, s_bar_t0, s_bar_t1);
        static const bool s_split_gh_env = (getenv("STIFF_SPLIT_GH") != nullptr);
        bool _split_gh = s_split_gh_env;
#ifdef SymGH
        if(_split_gh)
        {   // [towel-strict audit] _calBarrierHessian still uses legacy 16/9/4 triplet
            // strides (+ bare I1==0 returns) — incompatible with the SymGH 10/6/3
            // layout: it would deposit garbage slots. Fall back to the fused kernel.
            static bool _split_gh_warned = false;
            if(!_split_gh_warned)
            {
                _split_gh_warned = true;
                printf("[split-GH] DISABLED under SymGH layout; using fused kernel.\n");
            }
            _split_gh = false;
        }
#endif
        if(_split_gh)
        {   // [split-GH experiment] launch gradient(152reg) + hessian-only kernels
            // instead of the fused 254-reg kernel; gradient lands in the SAME _gfx
            // accumulator (both kernels scatter via _gfxAdd). A/B flag, default off.
            int _numbers = h_cpNum[0];
            if(_numbers >= 1)
            {
                const unsigned int _tn = 256;
                int                _bn = (_numbers + _tn - 1) / _tn;
                _calBarrierGradient<<<_bn, _tn>>>(_vertexes, _rest_vertexes,
                    _collisonPairs, contact_grads, dHat, Kappa, _numbers,
                    m_pergroup_kappa ? m_kappa_group : nullptr,
                    m_pergroup_kappa ? m_d_p2g : nullptr);
            }
            calBarrierHessian();
        }
        else
            calBarrierGradientAndHessian(contact_grads, Kappa);
        if(bar_on)
            set_bar_targets(0, -1, -1);
        gipc_global_triplet.global_triplet_offset +=
            h_cpNum[4] * M12_Off + h_cpNum[3] * M9_Off + h_cpNum[2] * M6_Off;
    }
    KSEG("seg_contact")

    float time00 = 0;

#ifdef USE_FRICTION
    {

        gipc::Timer timer{"cal_friction_gradient_hessian"};
        static const bool s_skip_fric = (getenv("STIFF_SKIP_FRIC") != nullptr);
        if(!s_skip_fric) {   // [xenv pin] isolate friction's contribution to b
        calFrictionGradient(contact_grads, TetMesh);
        //CUDA_SAFE_CALL(cudaDeviceSynchronize());
        calFrictionHessian(TetMesh);
        }
        gipc_global_triplet.global_triplet_offset +=
            h_cpNum_last[4] * M12_Off + h_cpNum_last[3] * M9_Off
            + h_cpNum_last[2] * M6_Off + h_gpNum_last;
        //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    }
#endif
    KSEG("seg_thru_friction")
    if(getenv("STIFF_KSUM")) printf("[ksum] cpNumLast=%u gpNumLast=%u\n", h_cpNum_last[0], h_gpNum_last);

    computeGroundGradientAndHessian(contact_grads);
    if(s_det_grad)
    {
        int bs = 256, gs = (vertexNum + bs - 1) / bs;
        _gfxToGrad<<<gs, bs>>>(contact_grads, g_grad_binned, vertexNum);
    }
    else if(m_liquid != nullptr)
    {
        set_gbin_direct(nullptr);
    }
    if(getenv("STIFF_XENV") && m_d_p2g) {
        printf("[xenv]   (counts: cpNum=%u cpNumLast=%u gpNum=%u gpNumLast=%u)\n",
               h_cpNum[0], h_cpNum_last[0], (unsigned)h_gpNum, (unsigned)h_gpNum_last);
        xenvPairClassify(_collisonPairs, h_cpNum[0], "pairs");
        // [xenv dump] one-shot raw dump of pairs + p2g + verts to localize the differing pair.
        static bool _xdumped = false;
        if(getenv("STIFF_XENV_DUMP") && !_xdumped) {
            _xdumped = true;
            int n = h_cpNum[0];
            std::vector<int4> hp(n); std::vector<int> hg(vertexNum); std::vector<double3> hv(vertexNum);
            cudaMemcpy(hp.data(), _collisonPairs, (size_t)n*sizeof(int4), cudaMemcpyDeviceToHost);
            // [xenv] full-4-vert CCD pairs (no encoding loss) for clean env-local membership compare
            { std::vector<int4> hc(n);
              cudaMemcpy(hc.data(), _ccd_collisonPairs, (size_t)n*sizeof(int4), cudaMemcpyDeviceToHost);
              FILE* fc=fopen("/tmp/xd_ccd.bin","wb"); fwrite(hc.data(),sizeof(int4),n,fc); fclose(fc); }
            cudaMemcpy(hg.data(), m_d_p2g, (size_t)vertexNum*sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(hv.data(), _vertexes, (size_t)vertexNum*sizeof(double3), cudaMemcpyDeviceToHost);
            FILE* f;
            f=fopen("/tmp/xd_pairs.bin","wb"); fwrite(hp.data(),sizeof(int4),n,f); fclose(f);
            f=fopen("/tmp/xd_p2g.bin","wb");   fwrite(hg.data(),sizeof(int),vertexNum,f); fclose(f);
            f=fopen("/tmp/xd_verts.bin","wb"); fwrite(hv.data(),sizeof(double3),vertexNum,f); fclose(f);
            f=fopen("/tmp/xd_meta.txt","w");   fprintf(f,"%d %d %.17g\n",n,vertexNum,dHat); fclose(f);
            // [xenv] dump the EDGE list too — to check if env0/env1 edge sets are mirror-identical
            int nE = (int)bvh_e.edge_number;
            std::vector<uint2> he(nE);
            cudaMemcpy(he.data(), bvh_e._edges, (size_t)nE*sizeof(uint2), cudaMemcpyDeviceToHost);
            f=fopen("/tmp/xd_edges.bin","wb"); fwrite(he.data(),sizeof(uint2),nE,f); fclose(f);
            std::vector<double3> hfb(vertexNum);
            cudaMemcpy(hfb.data(), contact_grads, (size_t)vertexNum*sizeof(double3), cudaMemcpyDeviceToHost);
            f=fopen("/tmp/xd_fb.bin","wb"); fwrite(hfb.data(),sizeof(double3),vertexNum,f); fclose(f);
            // per-env edge count (by group of edge.x)
            int e0=0,e1=0; for(auto&e:he){ int g=hg[e.x]; if(g==0)e0++; else if(g==1)e1++; }
            printf("[xenv]   DUMPED %d pairs, %d verts, %d edges (env0=%d env1=%d), dHat=%.17g\n",
                   n, vertexNum, nE, e0, e1, dHat);
        }
        xenvDiff(contact_grads, "  b.barrier+fric+grnd");
    }
    gipc_global_triplet.global_triplet_offset += h_gpNum;
    KSEG("seg_thru_ground")
    // [liquid] contact gradient on particles -> stencil nodes; contact Hessian blocks
    // touching a particle expanded onto its nodes (raw vertex ids, so the partition
    // + ABD assembly below treat them like any other contact block). The original
    // particle blocks are zeroed later by the btype!=0 passes.
    if(m_liquid) m_liquid->chain_rule_contact(contact_grads, gipc_global_triplet);
    gipc_global_triplet.global_collision_triplet_offset =
        gipc_global_triplet.global_triplet_offset;

    // [v0.9.3] Pure-ABD or Pure-FEM scenes have a single contact partition class
    // (all ABD-ABD when fem_point_num==0, all FEM-FEM when abd_point_num==0).
    // Bypass _set_hash_value + 8-pass DeviceRadixSort + _reorder_triplets +
    // _partition_collision_triplets + 4x D2H/D2D sync copies completely.
    const bool single_domain_contacts =
        !m_liquid && !s_det_grad
        && (abd_fem_count_info.fem_point_num == 0 || abd_fem_count_info.abd_point_num == 0);
    if(single_domain_contacts)
    {
        const int n_col = gipc_global_triplet.global_collision_triplet_offset;
        if(abd_fem_count_info.fem_point_num == 0)
        {
            gipc_global_triplet.abd_abd_contact_num        = n_col;
            gipc_global_triplet.fem_fem_contact_num        = 0;
            gipc_global_triplet.abd_fem_contact_num        = 0;
            gipc_global_triplet.fem_abd_contact_num        = 0;
            gipc_global_triplet.h_fem_fem_contact_start_id = 0;
            gipc_global_triplet.h_abd_fem_contact_start_id = 0;
            gipc_global_triplet.h_fem_abd_contact_start_id = 0;
            gipc_global_triplet.h_abd_abd_contact_start_id = 0;
        }
        else
        {
            gipc_global_triplet.fem_fem_contact_num        = n_col;
            gipc_global_triplet.abd_fem_contact_num        = 0;
            gipc_global_triplet.fem_abd_contact_num        = 0;
            gipc_global_triplet.abd_abd_contact_num        = 0;
            gipc_global_triplet.h_fem_fem_contact_start_id = 0;
            gipc_global_triplet.h_abd_fem_contact_start_id = n_col;
            gipc_global_triplet.h_fem_abd_contact_start_id = n_col;
            gipc_global_triplet.h_abd_abd_contact_start_id = n_col;
        }
    }
    else
    {
        gipc_global_triplet.update_hash_value(abd_fem_count_info.abd_point_num);
        partitionContactHessian();
    }


    int abd_dofs = abd_fem_count_info.abd_body_num * 4;
    int fem_global_hessian_index_offset = -abd_fem_count_info.abd_point_num + abd_dofs;
    const int fem_nonliq_triplets =
        abd_fem_count_info.fem_tet_num * 10 + tri_edge_num * 10 + triangleNum * 6 + softNum;
    static const bool s_async_fem_ok =
        !s_det_grad
        && (getenv("STIFF_ABD_PRECOND_LEGACY") == nullptr)
        && (getenv("STIFF_CONV_BINNED") == nullptr)
        && (getenv("STIFF_ABD_FORCE_CONV2") == nullptr)
        && (getenv("STIFF_SHAPE_STAGE") == nullptr)
        && (getenv("STIFF_XENV") == nullptr)
        && (getenv("STIFF_NO_ASYNC_FEM") == nullptr);
    const bool overlap_fem_abd =
        s_async_fem_ok
        && (m_aux_stream != nullptr)
        && (abd_fem_count_info.abd_body_num > 0)
        && (fem_nonliq_triplets > 0 || gipc_global_triplet.fem_fem_contact_num > 0)
        && (m_liquid == nullptr);

    int fem_triplet_start = 0;
    int fem_triplet_num   = 0;

    if(overlap_fem_abd)
    {
        m_abd_system->m_stitch_count           = m_d_stitch_paired_vertex ? softNum : 0;
        m_abd_system->m_d_stitch_paired_vertex = m_d_stitch_paired_vertex;
        m_abd_system->m_d_stitch_rest_offset   = m_d_stitch_rest_offset;
        m_abd_system->m_d_stitch_abd_body_id   = m_d_stitch_abd_body_id;
        m_abd_system->m_d_stitch_fem_vertex_id = targetInd;
        m_abd_system->m_d_all_vertexes         = _vertexes;
        m_abd_system->m_stitch_motion_rate     = softMotionRate;
        m_abd_system->m_stitch_rate            = animation_fullRate;

        // 1. Pre-convert ABD-ABD raw contact blocks & reserve full triplet capacity so both streams
        //    operate on a guaranteed non-reallocating buffer with disjoint regions:
        //    - aux stream: [0, fem_fem_contact_num) AND [fem_triplet_start, fem_triplet_start + fem_nonliq_triplets)
        //    - main stream: [fem_fem_contact_num, fem_triplet_start) via scratch >= fem_triplet_start + fem_nonliq_triplets
        fem_triplet_start = m_abd_system->preconvert_abd_contacts_and_reserve(
            *m_abd_sim_data, gipc_global_triplet, fem_nonliq_triplets);

        if(!m_aux_reset_event)
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_aux_reset_event, cudaEventDisableTiming));
        if(!m_aux_done_event)
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_aux_done_event, cudaEventDisableTiming));
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_reset_event, cudaStreamPerThread));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_aux_stream, m_aux_reset_event, 0));

        // 2. Launch FEM-FEM contact row remap + FEM/bending/triangle/soft assembly on m_aux_stream
        if(gipc_global_triplet.fem_fem_contact_num > 0)
        {
            muda::ParallelFor(256, m_aux_stream)
                .kernel_name(__FUNCTION__)
                .apply(gipc_global_triplet.fem_fem_contact_num,
                       [cfem_rows = gipc_global_triplet.block_row_indices(
                            gipc_global_triplet.h_fem_fem_contact_start_id),
                        cfem_cols = gipc_global_triplet.block_col_indices(
                            gipc_global_triplet.h_fem_fem_contact_start_id),
                        cfem_vals = gipc_global_triplet.block_values(
                            gipc_global_triplet.h_fem_fem_contact_start_id),
                        BDType = TetMesh.BoundaryType,
                        fem_global_hessian_index_offset] __device__(int i) mutable
                       {
                           int row = cfem_rows[i];
                           int col = cfem_cols[i];
                           int btypeA = BDType[row];
                           int btypeB = BDType[col];
                           if(row <= col)
                           {
                               cfem_rows[i] = row + fem_global_hessian_index_offset;
                               cfem_cols[i] = col + fem_global_hessian_index_offset;
                               if(btypeA != 0 || btypeB != 0)
                                   cfem_vals[i].setZero();
                           }
                           else
                           {
                               cfem_rows[i] = col + fem_global_hessian_index_offset;
                               cfem_cols[i] = row + fem_global_hessian_index_offset;
                               cfem_vals[i].setZero();
                           }
                       });
        }
        int cur_fem_off = fem_triplet_start;
        if(fem_nonliq_triplets > 0)
        {
            if(launchFemHessGraph(TetMesh, shape_grads, fem_triplet_start, fem_global_hessian_index_offset, m_aux_stream))
            {
                cur_fem_off += fem_nonliq_triplets;
            }
            else
            {
            zeroBinnedGrad(m_aux_stream);
            calculate_fem_gradient_hessian(TetMesh.DmInverses,
                                           TetMesh.vertexes,
                                           TetMesh.tetrahedras,
                                           TetMesh.volum,
                                           shape_grads,
                                           abd_fem_count_info.fem_tet_num,
                                           abd_fem_count_info.abd_tet_num,
                                           TetMesh.lengthRate,
                                           TetMesh.volumeRate,
                                           cur_fem_off,
                                           gipc_global_triplet.block_values(),
                                           gipc_global_triplet.block_row_indices(),
                                           gipc_global_triplet.block_col_indices(),
                                           IPC_dt,
                                           fem_global_hessian_index_offset,
                                           TetMesh.d_tet_to_abd_body,
                                           m_aux_stream);
            cur_fem_off += abd_fem_count_info.fem_tet_num * 10;
#ifdef USE_QUADRATIC_BENDING
            if(!use_dihedral_bending && TetMesh.quad_bending_Q != nullptr)
            {
                calculate_quad_bending_gradient_hessian(TetMesh.vertexes,
                                                        TetMesh.rest_vertexes,
                                                        TetMesh.tri_edges,
                                                        TetMesh.tri_edge_adj_vertex,
                                                        TetMesh.quad_bending_Q,
                                                        shape_grads,
                                                        tri_edge_num,
                                                        bendStiff,
                                                        cur_fem_off,
                                                        gipc_global_triplet.block_values(),
                                                        gipc_global_triplet.block_row_indices(),
                                                        gipc_global_triplet.block_col_indices(),
                                                        IPC_dt,
                                                        fem_global_hessian_index_offset,
                                                        m_aux_stream);
            }
            else
#endif
            {
                calculate_bending_gradient_hessian(TetMesh.vertexes,
                                                   TetMesh.rest_vertexes,
                                                   TetMesh.tri_edges,
                                                   TetMesh.tri_edge_adj_vertex,
                                                   shape_grads,
                                                   tri_edge_num,
                                                   bendStiff,
                                                   cur_fem_off,
                                                   gipc_global_triplet.block_values(),
                                                   gipc_global_triplet.block_row_indices(),
                                                   gipc_global_triplet.block_col_indices(),
                                                   IPC_dt,
                                                   fem_global_hessian_index_offset,
                                                   TetMesh.bend_theta_p,
                                                   m_aux_stream,
                                                   TetMesh.d_hinge_rest_info);
            }
            cur_fem_off += tri_edge_num * 10;
            calculate_triangle_fem_gradient_hessian(TetMesh.triDmInverses,
                                                    TetMesh.vertexes,
                                                    TetMesh.triangles,
                                                    TetMesh.area,
                                                    shape_grads,
                                                    triangleNum,
                                                    stretchStiff,
                                                    shearStiff,
                                                    strainRate,
                                                    cur_fem_off,
                                                    gipc_global_triplet.block_values(),
                                                    gipc_global_triplet.block_row_indices(),
                                                    gipc_global_triplet.block_col_indices(),
                                                    IPC_dt,
                                                    fem_global_hessian_index_offset,
                                                    m_aux_stream,
                                                    nullptr,
                                                    use_neohookean_shell,
                                                    clothMu,
                                                    clothLambda);
            cur_fem_off += triangleNum * 6;
            computeSoftConstraintGradientAndHessian(
                shape_grads, fem_global_hessian_index_offset, cur_fem_off, m_aux_stream);
            combineBinnedGrad(shape_grads, m_aux_stream);
            cur_fem_off += softNum;
            }
        }
        CUDA_SAFE_CALL(cudaEventRecord(m_aux_done_event, m_aux_stream));

        // 3. Concurrently run ABD gradient & Hessian assembly on cudaStreamPerThread
        m_abd_system->setup_abd_system_gradient_hessian(
            *m_abd_sim_data,
            TetMesh.BoundaryType,
            muda::BufferView<double3>{TetMesh.fb, vertexNum}.subview(
                abd_fem_count_info.abd_point_offset, abd_fem_count_info.abd_point_num),
            gipc_global_triplet,
            fem_nonliq_triplets,
            true);

        CUDA_SAFE_CALL(cudaStreamWaitEvent(cudaStreamPerThread, m_aux_done_event, 0));
        gipc_global_triplet.global_triplet_offset = cur_fem_off;
        fem_triplet_num = cur_fem_off - fem_triplet_start;
    }
    else
    {
        {
            gipc::Timer timer{"setup_abd_system_gradient_hessian"};
            m_abd_system->m_stitch_count              = m_d_stitch_paired_vertex ? softNum : 0;
            m_abd_system->m_d_stitch_paired_vertex    = m_d_stitch_paired_vertex;
            m_abd_system->m_d_stitch_rest_offset      = m_d_stitch_rest_offset;
            m_abd_system->m_d_stitch_abd_body_id      = m_d_stitch_abd_body_id;
            m_abd_system->m_d_stitch_fem_vertex_id    = targetInd;
            m_abd_system->m_d_all_vertexes            = _vertexes;
            m_abd_system->m_stitch_motion_rate        = softMotionRate;
            m_abd_system->m_stitch_rate               = animation_fullRate;

            m_abd_system->setup_abd_system_gradient_hessian(
                *m_abd_sim_data,
                TetMesh.BoundaryType,
                muda::BufferView<double3>{TetMesh.fb, vertexNum}.subview(
                    abd_fem_count_info.abd_point_offset, abd_fem_count_info.abd_point_num),
                gipc_global_triplet);
        }
        static const bool s_xenv_dbg       = (getenv("STIFF_XENV") != nullptr);
        static const bool s_shape_stage_dbg = (getenv("STIFF_SHAPE_STAGE") != nullptr);
        static const bool s_ksum_dbg       = (getenv("STIFF_KSUM") != nullptr);
        if(s_xenv_dbg && m_d_p2g) xenvDiff(TetMesh.fb, "  c.+abd");

        if(gipc_global_triplet.fem_fem_contact_num > 0)
        {
            muda::ParallelFor(256)
                .kernel_name(__FUNCTION__)
                .apply(gipc_global_triplet.fem_fem_contact_num,
                       [cfem_rows = gipc_global_triplet.block_row_indices(
                            gipc_global_triplet.h_fem_fem_contact_start_id),
                        cfem_cols = gipc_global_triplet.block_col_indices(
                            gipc_global_triplet.h_fem_fem_contact_start_id),
                        cfem_vals = gipc_global_triplet.block_values(
                            gipc_global_triplet.h_fem_fem_contact_start_id),
                        BDType = TetMesh.BoundaryType,
                        fem_global_hessian_index_offset] __device__(int i) mutable
                       {
                           int row = cfem_rows[i];
                           int col = cfem_cols[i];
                           int btypeA = BDType[row];
                           int btypeB = BDType[col];
                           if(row <= col)
                           {
                               cfem_rows[i] = row + fem_global_hessian_index_offset;
                               cfem_cols[i] = col + fem_global_hessian_index_offset;
                               if(btypeA != 0 || btypeB != 0)
                               {
                                   cfem_vals[i].setZero();
                               }
                           }
                           else
                           {
                               cfem_rows[i] = col + fem_global_hessian_index_offset;
                               cfem_cols[i] = row + fem_global_hessian_index_offset;
                               cfem_vals[i].setZero();
                           }
                       });
        }

        gipc::Timer timer{"cal_fem_gradient_hessian"};
        fem_triplet_start = gipc_global_triplet.global_triplet_offset;
        if(fem_nonliq_triplets > 0 && m_liquid == nullptr
           && !s_shape_stage_dbg && !s_xenv_dbg && !s_ksum_dbg
           && launchFemHessGraph(TetMesh, shape_grads, fem_triplet_start, fem_global_hessian_index_offset, cudaStreamPerThread))
        {
            gipc_global_triplet.global_triplet_offset += fem_nonliq_triplets;
            fem_triplet_num = fem_nonliq_triplets;
        }
        else if(fem_nonliq_triplets == 0 && m_liquid == nullptr && !s_shape_stage_dbg && !s_xenv_dbg)
        {
            fem_triplet_num = 0;
        }
        else
        {
        zeroBinnedGrad();
        calculate_fem_gradient_hessian(TetMesh.DmInverses,
                                       TetMesh.vertexes,
                                       TetMesh.tetrahedras,
                                       TetMesh.volum,
                                       shape_grads,
                                       abd_fem_count_info.fem_tet_num,
                                       abd_fem_count_info.abd_tet_num,
                                       TetMesh.lengthRate,
                                       TetMesh.volumeRate,
                                       gipc_global_triplet.global_triplet_offset,
                                       gipc_global_triplet.block_values(),
                                       gipc_global_triplet.block_row_indices(),
                                       gipc_global_triplet.block_col_indices(),
                                       IPC_dt,
                                       fem_global_hessian_index_offset,
                                       TetMesh.d_tet_to_abd_body);
        gipc_global_triplet.global_triplet_offset += abd_fem_count_info.fem_tet_num * 10;

#ifdef USE_QUADRATIC_BENDING
        if(!use_dihedral_bending && TetMesh.quad_bending_Q != nullptr)
        {
            calculate_quad_bending_gradient_hessian(TetMesh.vertexes,
                                                    TetMesh.rest_vertexes,
                                                    TetMesh.tri_edges,
                                                    TetMesh.tri_edge_adj_vertex,
                                                    TetMesh.quad_bending_Q,
                                                    shape_grads,
                                                    tri_edge_num,
                                                    bendStiff,
                                                    gipc_global_triplet.global_triplet_offset,
                                                    gipc_global_triplet.block_values(),
                                                    gipc_global_triplet.block_row_indices(),
                                                    gipc_global_triplet.block_col_indices(),
                                                    IPC_dt,
                                                    fem_global_hessian_index_offset);
        }
        else
#endif
        {
            calculate_bending_gradient_hessian(TetMesh.vertexes,
                                               TetMesh.rest_vertexes,
                                               TetMesh.tri_edges,
                                               TetMesh.tri_edge_adj_vertex,
                                               shape_grads,
                                               tri_edge_num,
                                               bendStiff,
                                               gipc_global_triplet.global_triplet_offset,
                                               gipc_global_triplet.block_values(),
                                               gipc_global_triplet.block_row_indices(),
                                               gipc_global_triplet.block_col_indices(),
                                               IPC_dt,
                                               fem_global_hessian_index_offset,
                                               TetMesh.bend_theta_p,
                                               0,
                                               TetMesh.d_hinge_rest_info);
        }
        gipc_global_triplet.global_triplet_offset += tri_edge_num * 10;

        calculate_triangle_fem_gradient_hessian(TetMesh.triDmInverses,
                                                TetMesh.vertexes,
                                                TetMesh.triangles,
                                                TetMesh.area,
                                                shape_grads,
                                                triangleNum,
                                                stretchStiff,
                                                shearStiff,
                                                strainRate,
                                                gipc_global_triplet.global_triplet_offset,
                                                gipc_global_triplet.block_values(),
                                                gipc_global_triplet.block_row_indices(),
                                                gipc_global_triplet.block_col_indices(),
                                                IPC_dt,
                                                fem_global_hessian_index_offset,
                                                0,
                                                nullptr,
                                                use_neohookean_shell,
                                                clothMu,
                                                clothLambda);

        gipc_global_triplet.global_triplet_offset += triangleNum * 6;

        if(m_liquid && m_liquid->has_elements())
        {
            m_liquid->assemble(TetMesh.vertexes,
                               fem_global_hessian_index_offset,
                               IPC_dt,
                               gipc_global_triplet.global_triplet_offset,
                               gipc_global_triplet.block_values(),
                               gipc_global_triplet.block_row_indices(),
                               gipc_global_triplet.block_col_indices());
            gipc_global_triplet.global_triplet_offset += m_liquid->triplet_count();
        }

        if(getenv("STIFF_SHAPE_STAGE") && getenv("STIFF_GRAD_PRE") && TetMesh.d_point_to_group
           && g_dec_frame == atoi(getenv("STIFF_DUMP_FRAME"))
           && g_dec_k == (getenv("STIFF_PROBE_K") ? atoi(getenv("STIFF_PROBE_K")) : 0))
        {
            double3* scratch = TetMesh.temp_double3Mem;
            CUDA_SAFE_CALL(cudaMemcpy(scratch, shape_grads, vertexNum*sizeof(double3), cudaMemcpyDeviceToDevice));
            combineBinnedGrad(scratch);
            std::vector<double3> h(vertexNum);
            CUDA_SAFE_CALL(cudaMemcpy(h.data(), scratch, vertexNum*sizeof(double3), cudaMemcpyDeviceToHost));
            FILE* a=fopen((std::string(getenv("STIFF_GRAD_PRE"))+".epresoft").c_str(),"wb");
            if(a){fwrite(h.data(),sizeof(double3),vertexNum,a);fclose(a);}
            printf("[shape-stage] e_presoft (kin+fem+bend+tri, NO soft) dumped @frame %d k=%d\n", g_dec_frame, g_dec_k);
        }

        computeSoftConstraintGradientAndHessian(shape_grads, fem_global_hessian_index_offset);
        combineBinnedGrad(shape_grads);
        if(getenv("STIFF_XENV") && m_d_p2g) xenvDiff(shape_grads, "  d.elastic(fem+bend+tri+soft)");
        if(getenv("STIFF_SHAPE_STAGE") && getenv("STIFF_GRAD_PRE") && TetMesh.d_point_to_group
           && g_dec_frame == atoi(getenv("STIFF_DUMP_FRAME"))
           && g_dec_k == (getenv("STIFF_PROBE_K") ? atoi(getenv("STIFF_PROBE_K")) : 0))
        {
            std::vector<double3> h(vertexNum);
            CUDA_SAFE_CALL(cudaMemcpy(h.data(), shape_grads, vertexNum*sizeof(double3), cudaMemcpyDeviceToHost));
            FILE* a=fopen((std::string(getenv("STIFF_GRAD_PRE"))+".s2").c_str(),"wb");
            if(a){fwrite(h.data(),sizeof(double3),vertexNum,a);fclose(a);}
            printf("[shape-stage] s2 (kinetic+elastic) dumped @frame %d k=%d\n", g_dec_frame, g_dec_k);
        }
        gipc_global_triplet.global_triplet_offset += softNum;
        KSEG("seg_end_soft")
        fem_triplet_num = gipc_global_triplet.global_triplet_offset - fem_triplet_start;
        }
    }
    {

        // [M3.5 substitution method] Chain-rule pinned-vertex FEM Hessian
        // rows/cols onto the ABD body's q-DOFs.  After this:
        //   pinned-pinned block H_pp  -> J_p^T * H_pp * J_p added at (body*4+r, body*4+c)
        //   pinned-free  block H_pf   -> J_p^T * H_pf added at (body*4+r, free_v_col)
        //   free-pinned  block H_fp   -> H_fp * J_p added at (free_v_row, body*4+c)
        //   in all cases, original (pinned-touching) triplet is zeroed.
        //
        // Without this routing, PCG sees pinned vertex as a free DOF whose
        // dx is later overridden by apply_fem_pins; the free-vertex dx is
        // computed against an incorrect dx_p estimate (elasticity-driven
        // instead of J*dq), and Newton fails to converge under joint
        // motion (k=1000 cap, verified by m5_drive_joint2_test).  After
        // routing, the substituted system has the pinned DOF's contribution
        // baked into the ABD body row, which Newton can solve consistently.
        //
        // Output goes to an "extension range" past the current
        // global_triplet_offset; we use an atomic counter for slot
        // allocation, then bump global_triplet_offset by the final count.
        if(TetMesh.n_fem_pins > 0 && TetMesh.vertex_to_pin_idx != nullptr)
        {
            int ext_start    = gipc_global_triplet.global_triplet_offset;
            // Reserve space (worst case: 16 expansions per pinned-touching triplet).
            // Actual count tracked via atomic counter.
            int ext_capacity = fem_triplet_num * 16;

            // Reset counter device-side.  Reuse the existing
            // d_unique_key_number scratch int* on GIPCTripletMatrix.
            CUDA_SAFE_CALL(cudaMemsetAsync(gipc_global_triplet.d_assembly_scratch_count,
                                           0, sizeof(int), cudaStreamPerThread));

            muda::ParallelFor(256)
                .file_line(__FILE__, __LINE__)
                .apply(fem_triplet_num,
                       [cfem_rows = gipc_global_triplet.block_row_indices(fem_triplet_start),
                        cfem_cols = gipc_global_triplet.block_col_indices(fem_triplet_start),
                        triplet_fem = gipc_global_triplet.block_values(fem_triplet_start),
                        ext_rows = gipc_global_triplet.block_row_indices(ext_start),
                        ext_cols = gipc_global_triplet.block_col_indices(ext_start),
                        ext_vals = gipc_global_triplet.block_values(ext_start),
                        ext_count = gipc_global_triplet.d_assembly_scratch_count,
                        BDType   = TetMesh.BoundaryType,
                        v2pin    = TetMesh.vertex_to_pin_idx,
                        pin_body = TetMesh.d_fem_pin_abd_body_id,
                        pin_lo   = TetMesh.d_fem_pin_abd_local_pos,
                        hess_index2fem_index = fem_global_hessian_index_offset,
                        ext_capacity] __device__(int i) mutable
                       {
                           int row = cfem_rows[i];
                           int col = cfem_cols[i];
                           int row_v = row - hess_index2fem_index;
                           int col_v = col - hess_index2fem_index;
                           int btypeA = BDType[row_v];
                           int btypeB = BDType[col_v];
                           if(btypeA == 0 && btypeB == 0)
                               return;  // both free: keep original

                           // Read original block, then zero it (will be replaced
                           // with chain-ruled triplets in extension range).
                           gipc::Matrix3x3 H = triplet_fem[i];
                           triplet_fem[i].setZero();

                           int pin_a = (btypeA != 0) ? v2pin[row_v] : -1;
                           int pin_b = (btypeB != 0) ? v2pin[col_v] : -1;

                           // Helper: append a triplet to extension range.
                           auto append = [&](int r, int c, const gipc::Matrix3x3& V) {
                               int slot = atomicAdd(ext_count, 1);
                               if(slot < ext_capacity) {
                                   ext_rows[slot] = r;
                                   ext_cols[slot] = c;
                                   ext_vals[slot] = V;
                               }
                           };

                           if(pin_a >= 0 && pin_b < 0)
                           {
                               // Row pinned, col free: write 4 triplets at
                               // (body*4+r, col) for r=0..3.
                               // J^T * H (12x3) split into 4 (3x3) sub-blocks.
                               int     body = pin_body[pin_a];
                               double3 lo3  = pin_lo[pin_a];
                               // Sub-block 0 = H itself
                               append(body * 4 + 0, col, H);
                               // Sub-block r (r=1,2,3) = lo * H[r-1, :]^T (outer product)
                               // == column-vec lo times row r-1 of H
                               #pragma unroll
                               for(int r = 1; r < 4; ++r)
                               {
                                   gipc::Matrix3x3 B;
                                   double Hr0 = H(r - 1, 0), Hr1 = H(r - 1, 1), Hr2 = H(r - 1, 2);
                                   B(0, 0) = lo3.x * Hr0; B(0, 1) = lo3.x * Hr1; B(0, 2) = lo3.x * Hr2;
                                   B(1, 0) = lo3.y * Hr0; B(1, 1) = lo3.y * Hr1; B(1, 2) = lo3.y * Hr2;
                                   B(2, 0) = lo3.z * Hr0; B(2, 1) = lo3.z * Hr1; B(2, 2) = lo3.z * Hr2;
                                   int new_row = body * 4 + r;
                                   if(new_row <= col) append(new_row, col, B);
                                   else               append(col, new_row, B.transpose());
                               }
                           }
                           else if(pin_a < 0 && pin_b >= 0)
                           {
                               // Col pinned, row free: write 4 triplets routed to
                               // (row, body*4+c) for c=0..3.  But row > body*4+c
                               // typically (FEM row is in [N_abd*4, ...) range and
                               // body*4+c is in [0, N_abd*4)).  So store at
                               // (body*4+c, row) with TRANSPOSED block to keep
                               // upper-triangle convention.
                               // H * J (3x12) split into 4 (3x3) sub-blocks per col.
                               int     body = pin_body[pin_b];
                               double3 lo3  = pin_lo[pin_b];
                               // Sub-block 0 (cols 0-2) = H itself
                               // Stored at (body*4+0, row) transposed = H.transpose()
                               int new_col = body * 4 + 0;
                               if(new_col <= row) append(new_col, row, H.transpose());
                               else               append(row, new_col, H);
                               // Sub-block c (c=1,2,3) = H[:, c-1] * lo^T (outer)
                               // Stored at (body*4+c, row) transposed = lo * H[:, c-1]^T
                               #pragma unroll
                               for(int c = 1; c < 4; ++c)
                               {
                                   gipc::Matrix3x3 B;  // = H[:, c-1] outer lo
                                   double H0 = H(0, c - 1), H1 = H(1, c - 1), H2 = H(2, c - 1);
                                   B(0, 0) = H0 * lo3.x; B(0, 1) = H0 * lo3.y; B(0, 2) = H0 * lo3.z;
                                   B(1, 0) = H1 * lo3.x; B(1, 1) = H1 * lo3.y; B(1, 2) = H1 * lo3.z;
                                   B(2, 0) = H2 * lo3.x; B(2, 1) = H2 * lo3.y; B(2, 2) = H2 * lo3.z;
                                   // B is original (row, body*4+c). Transposed = (body*4+c, row)
                                   int nc = body * 4 + c;
                                   if(nc <= row) append(nc, row, B.transpose());
                                   else          append(row, nc, B);
                               }
                           }
                           else  // both pinned
                           {
                               // The original triplet (p1, p2, H) with p1<p2
                               // represents H_{p1,p2}=H AND H_{p2,p1}=H^T (sym).
                               // After substitution x_p1=J_a*q_a, x_p2=J_b*q_b:
                               //   y_a += J_a^T * H * J_b * q_b   (path 1)
                               //   y_b += J_b^T * H^T * J_a * q_a (path 2, = transpose of path 1)
                               //
                               // For SAME body (body_a==body_b==body), both paths
                               // target body's diagonal:
                               //   total = J_a^T*H*J_b + (J_a^T*H*J_b)^T (symmetric)
                               // Sym storage upper-tri at body's (r,c) sub-block:
                               //   For r<=c: store M12.block(r,c) + M12.block(c,r)^T
                               //
                               // For DIFFERENT bodies (body_a < body_b), the paths
                               // target distinct off-diagonal block (body_a, body_b)
                               // with M12 stored once; sym SpMV via M^T handles the
                               // implicit (body_b, body_a) direction.
                               int     body_a = pin_body[pin_a];
                               int     body_b = pin_body[pin_b];
                               double3 lo_a   = pin_lo[pin_a];
                               double3 lo_b   = pin_lo[pin_b];
                               gipc::Vector3   xa{lo_a.x, lo_a.y, lo_a.z};
                               gipc::Vector3   xb{lo_b.x, lo_b.y, lo_b.z};
                               gipc::ABDJacobi   Ja(xa), Jb(xb);
                               gipc::Matrix12x12 M12 =
                                   gipc::ABDJacobi::JT_H_J(Ja.T(), H, Jb);
                               if(body_a == body_b)
                               {
                                   #pragma unroll
                                   for(int r = 0; r < 4; ++r)
                                   {
                                       #pragma unroll
                                       for(int c = r; c < 4; ++c)
                                       {
                                           gipc::Matrix3x3 B =
                                               M12.block<3, 3>(r * 3, c * 3)
                                               + M12.block<3, 3>(c * 3, r * 3).transpose();
                                           append(body_a * 4 + r, body_a * 4 + c, B);
                                       }
                                   }
                               }
                               else
                               {
                                   // body_a != body_b: store M12 (no symmetrization)
                                   // at (body_a*4+r, body_b*4+c) for body_a < body_b
                                   // (so always upper-tri); transpose if reversed.
                                   bool a_lt_b = (body_a < body_b);
                                   #pragma unroll
                                   for(int r = 0; r < 4; ++r)
                                   {
                                       #pragma unroll
                                       for(int c = 0; c < 4; ++c)
                                       {
                                           gipc::Matrix3x3 B =
                                               M12.block<3, 3>(r * 3, c * 3);
                                           if(a_lt_b)
                                               append(body_a * 4 + r, body_b * 4 + c, B);
                                           else
                                               append(body_b * 4 + c, body_a * 4 + r, B.transpose());
                                       }
                                   }
                               }
                           }
                       });

            // Read final extension count and bump triplet offset (pinned async on
            // cudaStreamPerThread instead of legacy-stream sync cudaMemcpy_ptds).
            int h_ext_count = 0;
            ensureHostMailbox();
            CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_i[0],
                                           gipc_global_triplet.d_assembly_scratch_count,
                                           sizeof(int),
                                           cudaMemcpyDeviceToHost,
                                           cudaStreamPerThread));
            syncHostMailbox();
            h_ext_count = m_h_mailbox->scalars_i[0];
            if(h_ext_count > ext_capacity)
            {
                if(g_gipc_log_level >= 1) printf("[M3.5] WARN ext_count=%d > capacity=%d (truncated; expect "
                       "Newton instability)\n", h_ext_count, ext_capacity);
                h_ext_count = ext_capacity;
            }
            gipc_global_triplet.global_triplet_offset += h_ext_count;
        }
        else
        {
            // No pins: use the original simple zeroing logic for
            // non-zero BoundaryType (e.g. user-defined boundary conditions).
            muda::ParallelFor()
                .file_line(__FILE__, __LINE__)
                .apply(fem_triplet_num,
                       [cfem_rows = gipc_global_triplet.block_row_indices(fem_triplet_start),
                        cfem_cols = gipc_global_triplet.block_col_indices(fem_triplet_start),
                        triplet_fem = gipc_global_triplet.block_values(fem_triplet_start),
                        BDType   = TetMesh.BoundaryType,
                        hess_index2fem_index = fem_global_hessian_index_offset] __device__(int i) mutable
                       {
                           int row    = cfem_rows[i];
                           int col    = cfem_cols[i];
                           int btypeA = BDType[row - hess_index2fem_index];
                           int btypeB = BDType[col - hess_index2fem_index];
                           if(btypeA != 0 || btypeB != 0)
                           {
                               triplet_fem[i].setZero();
                           }
                       });
        }


        //int massNum =
        muda::ParallelFor()
            .file_line(__FILE__, __LINE__)
            .apply(abd_fem_count_info.fem_point_num,
                   [mass      = TetMesh.masses,
                    cfem_rows = gipc_global_triplet.block_row_indices(
                        gipc_global_triplet.global_triplet_offset),
                    cfem_cols = gipc_global_triplet.block_col_indices(
                        gipc_global_triplet.global_triplet_offset),
                    triplet_fem = gipc_global_triplet.block_values(
                        gipc_global_triplet.global_triplet_offset),
                    fem_global_hessian_index_offset,
                    fem_pint_start = abd_fem_count_info.abd_point_num,
                    abd_num = abd_fem_count_info.abd_body_num] __device__(int i) mutable
                   {
                       triplet_fem[i] =
                           mass[i + fem_pint_start] * gipc::Matrix3x3::Identity();
                       cfem_rows[i] = i + abd_num * 4;
                       cfem_cols[i] = i + abd_num * 4;
                   });
        gipc_global_triplet.global_triplet_offset += abd_fem_count_info.fem_point_num;

        //cudaMemcpy(TetMesh.totalForce, contact_grads, vertexNum * sizeof(double3), cudaMemcpyDeviceToDevice);
        //getTotalForce(shape_grads, TetMesh.totalForce);
    }

    // [M2 substitution method] Chain-rule pinned FEM vertex gradient to ABD body q-DOFs.
    // For each pinned vertex p (body b, rest-frame local_pos lo):
    //   ABD gradient += J_p^T * (shape_grads[p] + fb[p])
    // where J_p^T * g = [g; lo.x*g; lo.y*g; lo.z*g]  (from ABDJacobiT operator*).
    // FEMLinearSubsystem::assemble() already zeros pinned DOFs in the PCG RHS via
    // BoundaryType check, so no double-counting occurs.
    if(TetMesh.n_fem_pins > 0 && m_abd_system && m_d_abd_body_q != nullptr)
    {
        m_abd_system->couple_bin_open((int)m_abd_system->system_gradient.size());  // [4.3] bin the coupling
        muda::ParallelFor(256)
            .file_line(__FILE__, __LINE__)
            .apply(TetMesh.n_fem_pins,
                   [sys_grad    = m_abd_system->system_gradient.viewer(),
                    shape_grads = TetMesh.shape_grads,
                    fb          = TetMesh.fb,
                    pin_fem_v   = TetMesh.d_fem_pin_fem_vertex,
                    pin_body_id = TetMesh.d_fem_pin_abd_body_id,
                    pin_lo      = TetMesh.d_fem_pin_abd_local_pos] __device__(int i) mutable
                   {
                       int     fem_v   = pin_fem_v[i];
                       int     body_id = pin_body_id[i];
                       double3 lo      = pin_lo[i];

                       double gx = shape_grads[fem_v].x + fb[fem_v].x;
                       double gy = shape_grads[fem_v].y + fb[fem_v].y;
                       double gz = shape_grads[fem_v].z + fb[fem_v].z;

                       // J_p^T * [gx, gy, gz]:
                       // segment [0:3]  = g
                       // segment [3:6]  = lo * gx
                       // segment [6:9]  = lo * gy
                       // segment [9:12] = lo * gz
                       gipc::Vector12 g12;
                       g12(0)  = gx;        g12(1)  = gy;        g12(2)  = gz;
                       g12(3)  = lo.x * gx; g12(4)  = lo.y * gx; g12(5)  = lo.z * gx;
                       g12(6)  = lo.x * gy; g12(7)  = lo.y * gy; g12(8)  = lo.z * gy;
                       g12(9)  = lo.x * gz; g12(10) = lo.y * gz; g12(11) = lo.z * gz;

                       for(int c = 0; c < 12; ++c)
                       {
                           if(g_abd_sys_direct)
                               atomicAdd(&g_abd_sys_direct[(size_t)body_id * 12 + c], g12(c));
                           else
                               _binDepBase(g_abd_sysbin + ((size_t)body_id * 12 + c) * BINNED_K, g12(c));
                       }
                   });
        m_abd_system->couple_bin_close((int)m_abd_system->system_gradient.size());  // [4.3] combine
    }

    // [M3 substitution method] Add J^T * (m * I) * J to the global Hessian at
    // the pinned ABD body's diagonal block.  Writes the UPPER TRIANGLE only
    // (10 triplets per pin), matching write_abd_body_hessian's storage
    // convention.  The CSR converter sums duplicates with the ABD body's
    // own 10 triplets at the same (i,j) positions.
    //
    // KNOWN LIMITATION: only the inertia term (mass*I) is chain-ruled.
    // The FEM elasticity Hessian's cross-terms H_fp * J_p (free-free row,
    // ABD col) and their transposes are NOT chain-ruled — the BoundaryType
    // zeroing at line 10644-10655 drops them.  Without these cross-terms,
    // PCG decouples FEM and ABD: ABD moves q ignoring elasticity pull-back
    // from the free FEM vertices, and Newton fails to converge under
    // joint-driven motion (k=1000 cap hit, verified via m5_drive_joint2_test).
    //
    // For static gripper-close scenarios M2 + M3 inertia is sufficient
    // (Newton k=1-2).  For dynamic joint motion the user should set
    // USE_HARD_PIN=0 (stitch spring) until full elasticity chain-rule is
    // implemented (TODO M3.5).
    if(TetMesh.n_fem_pins > 0)
    {
        int triplet_offset_start = gipc_global_triplet.global_triplet_offset;
        muda::ParallelFor(256)
            .file_line(__FILE__, __LINE__)
            .apply(TetMesh.n_fem_pins,
                   [tri_rows = gipc_global_triplet.block_row_indices(triplet_offset_start),
                    tri_cols = gipc_global_triplet.block_col_indices(triplet_offset_start),
                    tri_vals = gipc_global_triplet.block_values(triplet_offset_start),
                    pin_fem_v   = TetMesh.d_fem_pin_fem_vertex,
                    pin_body_id = TetMesh.d_fem_pin_abd_body_id,
                    pin_lo      = TetMesh.d_fem_pin_abd_local_pos,
                    masses      = TetMesh.masses] __device__(int i) mutable
                   {
                       int     fem_v   = pin_fem_v[i];
                       int     body_id = pin_body_id[i];
                       double3 lo3     = pin_lo[i];
                       double  m       = masses[fem_v];

                       gipc::Vector3   lo{lo3.x, lo3.y, lo3.z};
                       gipc::Matrix3x3 mI = m * gipc::Matrix3x3::Identity();
                       gipc::ABDJacobi   J(lo);
                       gipc::Matrix12x12 H =
                           gipc::ABDJacobi::JT_H_J(J.T(), mI, J);

                       int slot_base = i * 10;
                       int kk = 0;
                       #pragma unroll
                       for(int r = 0; r < 4; ++r)
                       {
                           #pragma unroll
                           for(int c = r; c < 4; ++c)
                           {
                               int slot           = slot_base + kk;
                               tri_rows[slot]     = body_id * 4 + r;
                               tri_cols[slot]     = body_id * 4 + c;
                               tri_vals[slot]     = H.block<3, 3>(r * 3, c * 3);
                               kk++;
                           }
                       }
                   });
        gipc_global_triplet.global_triplet_offset += TetMesh.n_fem_pins * 10;
    }

    return time00;
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
}


double GIPC::Energy_Add_Reduction_Algorithm(int type, device_TetraData& TetMesh)
{
    int tet_offset   = abd_fem_count_info.fem_tet_offset;
    int tet_count    = abd_fem_count_info.fem_tet_num;
    int point_offset = abd_fem_count_info.fem_point_offset;
    int point_count  = abd_fem_count_info.fem_point_num;

    int numbers = tet_count;

    if(type == 0 || type == 3)
    {
        numbers = point_count;
    }
    else if(type == 2)
    {
        numbers = h_cpNum[0];
    }
    else if(type == 4)
    {
        numbers = h_gpNum;
    }
    else if(type == 5)
    {
        numbers = h_cpNum_last[0];
    }
    else if(type == 6)
    {
        numbers = h_gpNum_last;
    }
    else if(type == 7 || type == 1)
    {
        numbers = tet_count;
    }
    else if(type == 8 || type == 11)
    {
        numbers = triangleNum;
    }
    else if(type == 9)
    {
        numbers = softNum;
    }
    else if(type == 10)
    {
        numbers = tri_edge_num;
    }
    if(numbers == 0)
        return 0;
    // pair-count energy reductions (barrier/friction) need a pair-sized buffer,
    // not the mesh-sized squeue (V2/V3 overflow fix).
    double* queue = ensure_reduce_scratch(numbers);
    //CUDA_SAFE_CALL(cudaMalloc((void**)&queue, numbers * sizeof(double)));*/

    const unsigned int threadNum = 256;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);
    switch(type)
    {
        case 0:
            _getKineticEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize>>>(
                TetMesh.vertexes + point_offset,
                TetMesh.xTilta + point_offset,
                queue,
                TetMesh.masses + point_offset,
                numbers);
            break;
        case 1:
            _getFEMEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize>>>(
                queue,
                TetMesh.vertexes,
                TetMesh.tetrahedras + tet_offset,
                TetMesh.DmInverses + tet_offset,
                TetMesh.volum + tet_offset,
                numbers,
                TetMesh.lengthRate + tet_offset,
                TetMesh.volumeRate + tet_offset);
            break;
        case 2:
            _getBarrierEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize>>>(
                queue, TetMesh.vertexes, TetMesh.rest_vertexes, _collisonPairs, Kappa, dHat, numbers);
            break;
        case 3:
            _getDeltaEnergy_Reduction<<<blockNum, threadNum, sharedMsize>>>(
                queue, TetMesh.fb + point_offset, _moveDir + point_offset, numbers);
            break;
        case 4:
            _computeGroundEnergy_Reduction<<<blockNum, threadNum, sharedMsize>>>(
                queue, TetMesh.vertexes, _groundOffset, _groundNormal, _environment_collisionPair, dHat, Kappa, numbers);
            break;
        case 5:
            _getFrictionEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize>>>(
                queue,
                TetMesh.vertexes,
                TetMesh.o_vertexes,
                _collisonPairs_lastH,
                numbers,
                IPC_dt,
                distCoord,
                tanBasis,
                lambda_lastH_scalar,
                fDhat * IPC_dt * IPC_dt,
                sqrt(fDhat) * IPC_dt,
                nullptr, nullptr, 0,
                d_vert_mu, fric_energy_rate(frictionRate, d_vert_mu));  // [per-body friction]
            break;
        case 6:
            _getFrictionEnergy_gd_Reduction_3D<<<blockNum, threadNum, sharedMsize>>>(
                queue,
                TetMesh.vertexes,
                TetMesh.o_vertexes,
                _groundNormal,
                _collisonPairs_lastH_gd,
                numbers,
                IPC_dt,
                lambda_lastH_scalar_gd,
                sqrt(fDhat) * IPC_dt,
                nullptr, nullptr, 0,
                d_vert_mu_gd, fric_energy_rate(gd_frictionRate, d_vert_mu_gd));  // [per-body friction]
            break;
        case 7:
            _getRestStableNHKEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize>>>(
                queue, TetMesh.volum + tet_offset, numbers, lengthRate, volumeRate);
            break;
        case 8:
            _get_triangleFEMEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize>>>(
                queue,
                TetMesh.vertexes,
                TetMesh.triangles,
                TetMesh.triDmInverses,
                TetMesh.area,
                numbers,
                stretchStiff,
                shearStiff,
                strainRate,
                nullptr, nullptr, 0,
                use_neohookean_shell,
                clothMu,
                clothLambda);
            break;
        case 9:
            _computeSoftConstraintEnergy_Reduction<<<blockNum, threadNum, sharedMsize>>>(
                queue, TetMesh.vertexes, TetMesh.targetVert, TetMesh.targetIndex, softMotionRate, animation_fullRate,
                TetMesh.d_stitch_paired_vertex, TetMesh.d_stitch_rest_offset, numbers);
            break;
        case 10:
#ifdef USE_QUADRATIC_BENDING
            if(!use_dihedral_bending && TetMesh.quad_bending_Q != nullptr)
            {
                _getQuadBendingEnergy_Reduction<<<blockNum, threadNum, sharedMsize>>>(
                    queue,
                    TetMesh.vertexes,
                    TetMesh.rest_vertexes,
                    TetMesh.tri_edges,
                    TetMesh.tri_edge_adj_vertex,
                    TetMesh.quad_bending_Q,
                    numbers,
                    bendStiff);
            }
            else
#endif
            {
                _getBendingEnergy_Reduction<<<blockNum, threadNum, sharedMsize>>>(
                    queue,
                    TetMesh.vertexes,
                    TetMesh.rest_vertexes,
                    TetMesh.tri_edges,
                    TetMesh.tri_edge_adj_vertex,
                    numbers,
                    bendStiff,
                    TetMesh.bend_theta_p,
                    nullptr, nullptr, 0,
                    TetMesh.d_hinge_rest_info);
            }
            break;
    }
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        __add_reduction<<<blockNum, threadNum, sharedMsize>>>(queue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    double result;
    cudaMemcpy(&result, queue, sizeof(double), cudaMemcpyDeviceToHost);
    //CUDA_SAFE_CALL(cudaFree(queue));
    return result;
}


// [backport] standalone per-env energy dispatcher (from S3/4a370e5). Modeled on
// Energy_Add_Reduction_Algorithm but writes the global scalar to a caller-provided
// device slot (out_slot, D2D) and, when out_penv != nullptr, buckets each element's
// energy into per-env slots via the kernels' (penv,p2g,ng) params. Used ONLY by
// computeEnergy_perenv (the per-env line-search path); v0.6.4's computeEnergy is
// untouched. NOTE: not the full ②-D2H batched computeEnergy rewrite — isolated here.
void GIPC::Energy_Add_Reduction_Algorithm_DeviceOut(int               type,
                                                     device_TetraData& TetMesh,
                                                     double*           out_slot,
                                                     double*           out_penv,
                                                     double            energy_kappa,
                                                     bool              prezeroed,
                                                     cudaStream_t      stream,
                                                     double*           custom_queue)
{
    // [multi-env S3] per-env energy bucket for this term (size kEnvAlphaSlots) and
    // the global point_to_group; passed to the kernels when out_penv != nullptr.
    double*    pe  = out_penv;
    const int* p2g = TetMesh.d_point_to_group;
    const int  ng  = TetMesh.h_group_count;
    if(pe) CUDA_SAFE_CALL(cudaMemsetAsync(pe, 0, ng * sizeof(double), stream));
    int tet_offset   = abd_fem_count_info.fem_tet_offset;
    int tet_count    = abd_fem_count_info.fem_tet_num;
    int point_offset = abd_fem_count_info.fem_point_offset;
    int point_count  = abd_fem_count_info.fem_point_num;

    int numbers = tet_count;
    if(type == 0 || type == 3)      numbers = point_count;
    else if(type == 2)              numbers = h_cpNum[0];
    else if(type == 4)              numbers = h_gpNum;
    else if(type == 5)              numbers = h_cpNum_last[0];
    else if(type == 6)              numbers = h_gpNum_last;
    else if(type == 7 || type == 1) numbers = tet_count;
    else if(type == 8 || type == 11)numbers = triangleNum;
    else if(type == 9)              numbers = softNum;
    else if(type == 10)             numbers = tri_edge_num;

    if(numbers == 0)
    {
        // Match original `return 0;` behavior — pre-zero the slot unless caller already zeroed it.
        if(!prezeroed)
            CUDA_SAFE_CALL(cudaMemsetAsync(out_slot, 0, sizeof(double), stream));
        return;
    }

    // Pair-count types (2/5) can exceed the mesh-sized squeue block capacity —
    // use the growable pair-capacity scratch (V2/V3 overflow fix), like the
    // blocking variant. When custom_queue is provided (fixed-energy CUDA Graph),
    // avoid touching m_reduce_scratch so capture stays allocation-free & race-free.
    const unsigned int threadNum   = 256;
    int                blockNum    = (numbers + threadNum - 1) / threadNum;
    unsigned int       sharedMsize = sizeof(double) * (threadNum >> 5);
    double*            queue       = (blockNum == 1)
                                         ? out_slot
                                         : (custom_queue ? custom_queue : ensure_reduce_scratch(numbers));

    switch(type)
    {
        case 0:
            _getKineticEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize, stream>>>(
                TetMesh.vertexes + point_offset, TetMesh.xTilta + point_offset,
                queue, TetMesh.masses + point_offset, numbers,
                pe, pe ? p2g + point_offset : nullptr, ng);
            break;
        case 1:
            _getFEMEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.vertexes, TetMesh.tetrahedras + tet_offset,
                TetMesh.DmInverses + tet_offset, TetMesh.volum + tet_offset,
                numbers, TetMesh.lengthRate + tet_offset, TetMesh.volumeRate + tet_offset,
                pe, pe ? p2g : nullptr, ng);
            break;
        case 2:
            _getBarrierEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.vertexes, TetMesh.rest_vertexes, _collisonPairs,
                energy_kappa >= 0.0 ? energy_kappa : Kappa, dHat, numbers,
                pe, pe ? p2g : nullptr, ng);
            break;
        case 3:
            _getDeltaEnergy_Reduction<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.fb + point_offset, _moveDir + point_offset, numbers);
            break;
        case 4:
            _computeGroundEnergy_Reduction<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.vertexes, _groundOffset, _groundNormal,
                _environment_collisionPair, dHat, Kappa, numbers,
                pe, pe ? p2g : nullptr, ng);
            break;
        case 5:
            _getFrictionEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.vertexes, TetMesh.o_vertexes, _collisonPairs_lastH,
                numbers, IPC_dt, distCoord, tanBasis, lambda_lastH_scalar,
                fDhat * IPC_dt * IPC_dt, sqrt(fDhat) * IPC_dt,
                pe, pe ? p2g : nullptr, ng,
                d_vert_mu, fric_energy_rate(frictionRate, d_vert_mu));  // [per-body friction]
            break;
        case 6:
            _getFrictionEnergy_gd_Reduction_3D<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.vertexes, TetMesh.o_vertexes, _groundNormal,
                _collisonPairs_lastH_gd, numbers, IPC_dt, lambda_lastH_scalar_gd,
                sqrt(fDhat) * IPC_dt,
                pe, pe ? p2g : nullptr, ng,
                d_vert_mu_gd, fric_energy_rate(gd_frictionRate, d_vert_mu_gd));  // [per-body friction]
            break;
        case 7:
            _getRestStableNHKEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.volum + tet_offset, numbers, lengthRate, volumeRate);
            break;
        case 8:
            _get_triangleFEMEnergy_Reduction_3D<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.vertexes, TetMesh.triangles, TetMesh.triDmInverses,
                TetMesh.area, numbers, stretchStiff, shearStiff, strainRate,
                pe, pe ? p2g : nullptr, ng,
                use_neohookean_shell, clothMu, clothLambda);
            break;
        case 9:
            _computeSoftConstraintEnergy_Reduction<<<blockNum, threadNum, sharedMsize, stream>>>(
                queue, TetMesh.vertexes, TetMesh.targetVert, TetMesh.targetIndex,
                softMotionRate, animation_fullRate, TetMesh.d_stitch_paired_vertex,
                TetMesh.d_stitch_rest_offset, numbers,
                pe, pe ? p2g : nullptr, ng);
            break;
        case 10:
#ifdef USE_QUADRATIC_BENDING
            if(!use_dihedral_bending && TetMesh.quad_bending_Q != nullptr)
            {
                _getQuadBendingEnergy_Reduction<<<blockNum, threadNum, sharedMsize, stream>>>(
                    queue, TetMesh.vertexes, TetMesh.rest_vertexes, TetMesh.tri_edges,
                    TetMesh.tri_edge_adj_vertex, TetMesh.quad_bending_Q, numbers, bendStiff,
                    pe, pe ? p2g : nullptr, ng);
            }
            else
#endif
            {
                _getBendingEnergy_Reduction<<<blockNum, threadNum, sharedMsize, stream>>>(
                    queue, TetMesh.vertexes, TetMesh.rest_vertexes, TetMesh.tri_edges,
                    TetMesh.tri_edge_adj_vertex, numbers, bendStiff, TetMesh.bend_theta_p,
                    pe, pe ? p2g : nullptr, ng, TetMesh.d_hinge_rest_info);
            }
            break;
    }

    if(blockNum == 1)
        return;  // Wrote directly into out_slot; zero extra launches or D2D copies.

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;
    while(blockNum > 1)
    {
        __add_reduction<<<blockNum, threadNum, sharedMsize, stream>>>(queue, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    __add_reduction_to_out<<<1, threadNum, sharedMsize, stream>>>(queue, out_slot, numbers);
}


// Preserve the original host expression's operation order explicitly.  The
// project is compiled with --use_fast_math, so round-mode intrinsics also keep
// the compiler from reassociating a near-boundary line-search comparison.
__global__ void _global_energy_combine(const double* slots,
                                       double        dt2,
                                       double        Kappa,
                                       double        friction_rate,
                                       double        ground_friction_rate,
                                       double*       out)
{
    double e = 0.0;
    e = __dadd_rn(e, slots[0]);   // FEM kinetic
    e = __dadd_rn(e, slots[9]);   // ABD kinetic
    e = __dadd_rn(e, slots[10]);  // ABD shape
    e = __dadd_rn(e, slots[11]);  // ABD joint
    e = __dadd_rn(e, slots[12]);  // ABD revolute driving
    e = __dadd_rn(e, slots[13]);  // ABD prismatic
    e = __dadd_rn(e, slots[14]);  // ABD prismatic driving
    e = __dadd_rn(e, slots[16]);  // ABD permanent-magnet dipole energy (x dt^2)
    e = __dadd_rn(e, __dmul_rn(dt2, slots[1]));
    e = __dadd_rn(e, __dmul_rn(dt2, slots[2]));
    e = __dadd_rn(e, __dmul_rn(dt2, slots[3]));
    e = __dadd_rn(e, __dmul_rn(dt2, slots[15]));  // [liquid] voxel water
    e = __dadd_rn(e, slots[4]);
    e = __dadd_rn(e, slots[5]);
    e = __dadd_rn(e, __dmul_rn(Kappa, slots[6]));
#ifdef USE_FRICTION
    e = __dadd_rn(e, __dmul_rn(friction_rate, slots[7]));
    e = __dadd_rn(e, __dmul_rn(ground_friction_rate, slots[8]));
#else
    (void)friction_rate;
    (void)ground_friction_rate;
#endif
    *out = e;
}

bool GIPC::launchFixedEnergyGraph(device_TetraData& TetMesh, cudaStream_t stream)
{
    static const bool s_no_energy_graph = [] {
        const char* e = getenv("STIFF_NO_ENERGY_GRAPH");
        return e && e[0] && e[0] != '0';
    }();
    if(s_no_energy_graph || m_liquid != nullptr || !m_abd_system || !m_abd_sim_data)
        return false;

    int max_fixed_n = 1;
    max_fixed_n = std::max(max_fixed_n, (int)abd_fem_count_info.fem_point_num);
    max_fixed_n = std::max(max_fixed_n, (int)abd_fem_count_info.fem_tet_num);
    max_fixed_n = std::max(max_fixed_n, (int)triangleNum);
    max_fixed_n = std::max(max_fixed_n, (int)tri_edge_num);
    max_fixed_n = std::max(max_fixed_n, (int)softNum);
    const int need_blocks = (max_fixed_n + 255) / 256;
    if(need_blocks > m_fixed_reduce_scratch_cap)
    {
        if(m_fixed_reduce_scratch)
            CUDA_SAFE_CALL(cudaFree(m_fixed_reduce_scratch));
        m_fixed_reduce_scratch_cap = need_blocks + 64;
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_fixed_reduce_scratch,
                                  (size_t)m_fixed_reduce_scratch_cap * sizeof(double)));
    }
    m_abd_system->ensure_energy_buffers(*m_abd_sim_data);

    FixedEnergyGraphKey key{};
    std::memset(&key, 0, sizeof(key));
    key.vertexes  = TetMesh.vertexes;
    key.xTilta    = TetMesh.xTilta;
    key.masses    = TetMesh.masses;
    key.tets      = TetMesh.tetrahedras;
    key.tris      = TetMesh.triangles;
    key.edges     = TetMesh.tri_edges;
    key.target_v  = TetMesh.targetVert;
    key.out_slots = m_energy_slots;
    key.scratch   = m_fixed_reduce_scratch;
    key.abd_q     = m_abd_sim_data->device.body_id_to_q.data();
    key.abd_qt    = m_abd_sim_data->device.body_id_to_q_tilde.data();
    key.abd_qp    = m_abd_sim_data->device.body_id_to_q_prev.data();
    key.abd_m     = m_abd_sim_data->device.body_id_to_abd_mass.data();
    key.abd_vol   = m_abd_sim_data->device.body_id_to_volume.data();
    key.abd_bt    = m_abd_sim_data->body_id_to_boundary_type().data();
    key.abd_mot   = m_abd_sim_data->body_motor_params();
    key.abd_mag_d = m_abd_system->m_num_mag_pairs > 0 ? m_abd_system->m_mag_dipoles.data() : nullptr;
    key.abd_mag_p = m_abd_system->m_num_mag_pairs > 0 ? m_abd_system->m_mag_pairs.data() : nullptr;
    key.abd_mag_s = m_abd_system->m_num_mag_pairs > 0 ? m_abd_system->m_d_mag_scale.data() : nullptr;
    key.counts[0] = abd_fem_count_info.fem_point_num;
    key.counts[1] = abd_fem_count_info.fem_tet_num;
    key.counts[2] = (int)triangleNum;
    key.counts[3] = (int)tri_edge_num;
    key.counts[4] = (int)softNum;
    key.counts[5] = abd_fem_count_info.abd_body_num;
    key.counts[6] = m_abd_system->m_num_joints;
    key.counts[7] = m_abd_system->m_num_revolute_driving;
    key.counts[8] = m_abd_system->m_num_prismatic;
    key.counts[9]  = m_abd_system->m_num_prismatic_driving;
    key.counts[10] = use_dihedral_bending ? 1 : 0;
    key.counts[11] = use_neohookean_shell ? 1 : 0;
    key.counts[12] = m_abd_system->m_num_mag_pairs;
    key.params[0]  = IPC_dt;
    key.params[1]  = stretchStiff;
    key.params[2]  = shearStiff;
    key.params[3]  = bendStiff;
    key.params[4]  = strainRate;
    key.params[5]  = softMotionRate;
    key.params[6]  = animation_fullRate;
    key.params[7]  = m_abd_system->parms.dt;
    key.params[8]  = m_abd_system->parms.kappa;
    key.params[9]  = m_abd_system->parms.motor_speed;
    key.params[10] = m_abd_system->parms.motor_strength;
    key.params[11] = m_abd_system->parms.joint_strength_ratio;
    key.params[12] = bend_phys_scale;
    key.params[13] = clothMu;
    key.params[14] = clothLambda;
    key.params[15] = m_abd_system->m_mag_eps;
    key.params[16] = m_abd_system->m_mag_r_on;
    key.params[17] = m_abd_system->m_mag_r_off;

    if(!m_fixed_energy_stream)
        CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_fixed_energy_stream, cudaStreamNonBlocking));
    if(!m_fixed_energy_start_ev)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_fixed_energy_start_ev, cudaEventDisableTiming));
    if(!m_fixed_energy_done_ev)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_fixed_energy_done_ev, cudaEventDisableTiming));

    if(!m_fixed_energy_graph_exec || !m_fixed_energy_key_valid || !(key == m_fixed_energy_key))
    {
        if(m_fixed_energy_graph_exec)
        {
            CUDA_SAFE_CALL(cudaGraphExecDestroy(m_fixed_energy_graph_exec));
            m_fixed_energy_graph_exec = nullptr;
        }
        cudaGraph_t graph = nullptr;
        cudaError_t err   = cudaStreamBeginCapture(m_fixed_energy_stream, cudaStreamCaptureModeThreadLocal);
        if(err != cudaSuccess)
            return false;

        // Zero fixed energy slots [0..4] and [9..16] (disjoint from contact slots [5..8]).
        CUDA_SAFE_CALL(cudaMemsetAsync(m_energy_slots + 0, 0, 5 * sizeof(double), m_fixed_energy_stream));
        CUDA_SAFE_CALL(cudaMemsetAsync(m_energy_slots + 9, 0, 8 * sizeof(double), m_fixed_energy_stream));

        Energy_Add_Reduction_Algorithm_DeviceOut(0,  TetMesh, m_energy_slots + 0, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(1,  TetMesh, m_energy_slots + 1, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(8,  TetMesh, m_energy_slots + 2, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(10, TetMesh, m_energy_slots + 3, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(9,  TetMesh, m_energy_slots + 4, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        m_abd_system->cal_abd_energy_DeviceOut(*m_abd_sim_data, m_energy_slots + 9, true, m_fixed_energy_stream);

        err = cudaStreamEndCapture(m_fixed_energy_stream, &graph);
        if(err != cudaSuccess || !graph)
        {
            if(graph) cudaGraphDestroy(graph);
            return false;
        }
        err = cudaGraphInstantiate(&m_fixed_energy_graph_exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if(err != cudaSuccess || !m_fixed_energy_graph_exec)
        {
            m_fixed_energy_graph_exec = nullptr;
            return false;
        }
        m_fixed_energy_key       = key;
        m_fixed_energy_key_valid = true;
    }

    CUDA_SAFE_CALL(cudaGraphLaunch(m_fixed_energy_graph_exec, stream));
    return true;
}

bool GIPC::launchFemHessGraph(device_TetraData& TetMesh,
                              double3*          shape_grads,
                              int               fem_triplet_start,
                              int               fem_global_hessian_index_offset,
                              cudaStream_t      stream)
{
    static const bool s_no_fem_hess_graph = [] {
        const char* e = getenv("STIFF_NO_FEM_HESS_GRAPH");
        return (e && e[0] && e[0] != '0')
            || getenv("STIFF_SPMV_DET") != nullptr
            || getenv("STIFF_DIAG_BINNED_GRAD") != nullptr
            || getenv("STIFF_KSUM") != nullptr;
    }();
    const int fem_nonliq_triplets =
        abd_fem_count_info.fem_tet_num * 10 + tri_edge_num * 10 + triangleNum * 6 + softNum;
    if(s_no_fem_hess_graph || m_liquid != nullptr || fem_nonliq_triplets <= 0)
        return false;

    if(!m_h_fem_asm_offsets)
    {
        CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_fem_asm_offsets, 4 * sizeof(int), cudaHostAllocDefault));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_fem_asm_offsets, 4 * sizeof(int)));
        m_last_fem_triplet_start = -1;
    }
    int cur_off = fem_triplet_start;
    const int o0 = cur_off;
    cur_off += abd_fem_count_info.fem_tet_num * 10;
    const int o1 = cur_off;
    cur_off += tri_edge_num * 10;
    const int o2 = cur_off;
    cur_off += triangleNum * 6;
    const int o3 = cur_off;
    if(m_last_fem_triplet_start != fem_triplet_start
       || m_h_fem_asm_offsets[0] != o0 || m_h_fem_asm_offsets[1] != o1
       || m_h_fem_asm_offsets[2] != o2 || m_h_fem_asm_offsets[3] != o3)
    {
        m_h_fem_asm_offsets[0]   = o0;
        m_h_fem_asm_offsets[1]   = o1;
        m_h_fem_asm_offsets[2]   = o2;
        m_h_fem_asm_offsets[3]   = o3;
        m_last_fem_triplet_start = fem_triplet_start;
        CUDA_SAFE_CALL(cudaMemcpyAsync(
            m_d_fem_asm_offsets, m_h_fem_asm_offsets, 4 * sizeof(int), cudaMemcpyHostToDevice, stream));
    }

    FemHessGraphKey key{};
    std::memset(&key, 0, sizeof(key));
    key.vertexes      = TetMesh.vertexes;
    key.rest_vertexes = TetMesh.rest_vertexes;
    key.shape_grads   = shape_grads;
    key.trip_vals     = gipc_global_triplet.block_values();
    key.trip_rows     = gipc_global_triplet.block_row_indices();
    key.trip_cols     = gipc_global_triplet.block_col_indices();
    key.dm_inv        = TetMesh.DmInverses;
    key.tets          = TetMesh.tetrahedras;
    key.tri_dm_inv    = TetMesh.triDmInverses;
    key.tris          = TetMesh.triangles;
    key.edges         = TetMesh.tri_edges;
    key.quad_Q        = TetMesh.quad_bending_Q;
    key.hinge_rest    = TetMesh.d_hinge_rest_info;
    key.theta_p       = TetMesh.bend_theta_p;
    key.target_v      = targetVert;
    key.target_i      = targetInd;
    key.stitch_pv     = m_d_stitch_paired_vertex;
    key.abd_q         = m_d_abd_body_q;
    key.grad_binned   = g_grad_binned;
    key.counts[0]     = (int)vertexNum;
    key.counts[1]     = (int)abd_fem_count_info.fem_tet_num;
    key.counts[2]     = (int)abd_fem_count_info.abd_tet_num;
    key.counts[3]     = (int)tri_edge_num;
    key.counts[4]     = (int)triangleNum;
    key.counts[5]     = (int)softNum;
    key.counts[6]     = fem_global_hessian_index_offset;
    key.counts[7]     = use_dihedral_bending ? 1 : 0;
    key.counts[8]     = use_neohookean_shell ? 1 : 0;
    key.params[0]     = IPC_dt;
    key.params[1]     = bendStiff;
    key.params[2]     = stretchStiff;
    key.params[3]     = shearStiff;
    key.params[4]     = strainRate;
    key.params[5]     = softMotionRate;
    key.params[6]     = animation_fullRate;
    key.params[7]     = bend_phys_scale;
    key.params[8]     = clothMu;
    key.params[9]     = clothLambda;

    if(!m_fem_hess_capture_stream)
        CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_fem_hess_capture_stream, cudaStreamNonBlocking));

    if(!m_fem_hess_graph_exec || !m_fem_hess_key_valid || !(key == m_fem_hess_key))
    {
        if(m_fem_hess_graph_exec)
        {
            CUDA_SAFE_CALL(cudaGraphExecDestroy(m_fem_hess_graph_exec));
            m_fem_hess_graph_exec = nullptr;
        }
        cudaGraph_t graph = nullptr;
        cudaError_t err   = cudaStreamBeginCapture(m_fem_hess_capture_stream, cudaStreamCaptureModeThreadLocal);
        if(err != cudaSuccess)
            return false;

        zeroBinnedGrad(m_fem_hess_capture_stream);
        calculate_fem_gradient_hessian(TetMesh.DmInverses,
                                       TetMesh.vertexes,
                                       TetMesh.tetrahedras,
                                       TetMesh.volum,
                                       shape_grads,
                                       abd_fem_count_info.fem_tet_num,
                                       abd_fem_count_info.abd_tet_num,
                                       TetMesh.lengthRate,
                                       TetMesh.volumeRate,
                                       0,
                                       gipc_global_triplet.block_values(),
                                       gipc_global_triplet.block_row_indices(),
                                       gipc_global_triplet.block_col_indices(),
                                       IPC_dt,
                                       fem_global_hessian_index_offset,
                                       TetMesh.d_tet_to_abd_body,
                                       m_fem_hess_capture_stream,
                                       m_d_fem_asm_offsets + 0);
#ifdef USE_QUADRATIC_BENDING
        if(!use_dihedral_bending && TetMesh.quad_bending_Q != nullptr)
        {
            calculate_quad_bending_gradient_hessian(TetMesh.vertexes,
                                                    TetMesh.rest_vertexes,
                                                    TetMesh.tri_edges,
                                                    TetMesh.tri_edge_adj_vertex,
                                                    TetMesh.quad_bending_Q,
                                                    shape_grads,
                                                    tri_edge_num,
                                                    bendStiff,
                                                    0,
                                                    gipc_global_triplet.block_values(),
                                                    gipc_global_triplet.block_row_indices(),
                                                    gipc_global_triplet.block_col_indices(),
                                                    IPC_dt,
                                                    fem_global_hessian_index_offset,
                                                    m_fem_hess_capture_stream,
                                                    m_d_fem_asm_offsets + 1);
        }
        else
#endif
        {
            calculate_bending_gradient_hessian(TetMesh.vertexes,
                                               TetMesh.rest_vertexes,
                                               TetMesh.tri_edges,
                                               TetMesh.tri_edge_adj_vertex,
                                               shape_grads,
                                               tri_edge_num,
                                               bendStiff,
                                               0,
                                               gipc_global_triplet.block_values(),
                                               gipc_global_triplet.block_row_indices(),
                                               gipc_global_triplet.block_col_indices(),
                                               IPC_dt,
                                               fem_global_hessian_index_offset,
                                               TetMesh.bend_theta_p,
                                               m_fem_hess_capture_stream,
                                               TetMesh.d_hinge_rest_info,
                                               m_d_fem_asm_offsets + 1);
        }
        calculate_triangle_fem_gradient_hessian(TetMesh.triDmInverses,
                                                TetMesh.vertexes,
                                                TetMesh.triangles,
                                                TetMesh.area,
                                                shape_grads,
                                                triangleNum,
                                                stretchStiff,
                                                shearStiff,
                                                strainRate,
                                                0,
                                                gipc_global_triplet.block_values(),
                                                gipc_global_triplet.block_row_indices(),
                                                gipc_global_triplet.block_col_indices(),
                                                IPC_dt,
                                                fem_global_hessian_index_offset,
                                                m_fem_hess_capture_stream,
                                                m_d_fem_asm_offsets + 2,
                                                use_neohookean_shell,
                                                clothMu,
                                                clothLambda);
        computeSoftConstraintGradientAndHessian(
            shape_grads, fem_global_hessian_index_offset, 0, m_fem_hess_capture_stream, m_d_fem_asm_offsets + 3);
        combineBinnedGrad(shape_grads, m_fem_hess_capture_stream);

        err = cudaStreamEndCapture(m_fem_hess_capture_stream, &graph);
        if(err != cudaSuccess || !graph)
        {
            if(graph) cudaGraphDestroy(graph);
            return false;
        }
        err = cudaGraphInstantiate(&m_fem_hess_graph_exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if(err != cudaSuccess || !m_fem_hess_graph_exec)
        {
            m_fem_hess_graph_exec = nullptr;
            return false;
        }
        m_fem_hess_key       = key;
        m_fem_hess_key_valid = true;
    }

    CUDA_SAFE_CALL(cudaGraphLaunch(m_fem_hess_graph_exec, stream));
    return true;
}

// [v0.9.5 outer-graph] Single-sync fused line-search trial kernels & CUDA Graph.
// Eliminates per-trial kernel launches (~15), memsets (~5), stream events (~4),
// and the mid-trial host sync between filterCPFromSuperset and energy evaluation.
__global__ void _ls_trial_reset_k(uint32_t* cpNum,
                                  int*      gdCollapse,
                                  int*      gt_invalid,
                                  double*   energy_slots,
                                  int       n_slots)
{
    const int tid = threadIdx.x;
    if(tid < 6)
        cpNum[tid] = 0u;
    if(tid == 6 && gdCollapse)
        *gdCollapse = 0;
    if(tid == 7 && gt_invalid)
        *gt_invalid = 0;
    if(tid < n_slots)
        energy_slots[tid] = 0.0;
}

__global__ void _step_forward_fused_dev(double3*                vertexes,
                                        const double3*          vertexes_temp,
                                        const double3*          move_dir,
                                        const int*              fem_btype,
                                        int                     fem_off,
                                        int                     fem_num,
                                        gipc::Vector12*         abd_q,
                                        const gipc::Vector12*   abd_q_temp,
                                        const gipc::Vector12*   abd_dq,
                                        const BodyBoundaryType* abd_btype,
                                        int                     abd_body_num,
                                        const int*              abd_p2b,
                                        const gipc::ABDJacobi*  abd_J,
                                        int                     abd_point_off,
                                        int                     abd_point_num,
                                        const int*              pin_fem_vertex,
                                        const int*              pin_abd_body_id,
                                        const double3*          pin_abd_local_pos,
                                        int                     n_fem_pins,
                                        const double*           d_alpha)
{
    const double alpha = *d_alpha;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid < abd_body_num)
    {
        if(abd_btype[tid] != BodyBoundaryType::Fixed)
        {
            if(alpha == 0.0)
                abd_q[tid] = abd_q_temp[tid];
            else
                abd_q[tid] = abd_q_temp[tid] - alpha * abd_dq[tid];
        }
        return;
    }
    tid -= abd_body_num;
    if(tid < abd_point_num)
    {
        const int bid = abd_p2b[tid];
        gipc::Vector12 q_eff;
        if(abd_btype[bid] == BodyBoundaryType::Fixed || alpha == 0.0)
            q_eff = abd_q_temp[bid];
        else
            q_eff = abd_q_temp[bid] - alpha * abd_dq[bid];
        const gipc::Vector3 x = abd_J[tid] * q_eff;
        vertexes[abd_point_off + tid] = make_double3(x.x(), x.y(), x.z());
        return;
    }
    tid -= abd_point_num;
    if(tid < fem_num)
    {
        const int v = fem_off + tid;
        if(abs(fem_btype[v]) == 0)
        {
            if(alpha == 0.0)
                vertexes[v] = vertexes_temp[v];
            else
                vertexes[v] = __GEIGEN__::__minus(
                    vertexes_temp[v],
                    __GEIGEN__::__s_vec_multiply(move_dir[v], alpha));
        }
        return;
    }
    tid -= fem_num;
    if(tid < n_fem_pins)
    {
        const int fem_v = pin_fem_vertex[tid];
        const int bid   = pin_abd_body_id[tid];
        gipc::Vector12 q_eff;
        if(abd_btype[bid] == BodyBoundaryType::Fixed || alpha == 0.0)
            q_eff = abd_q_temp[bid];
        else
            q_eff = abd_q_temp[bid] - alpha * abd_dq[bid];
        const double3 lp = pin_abd_local_pos[tid];
        vertexes[fem_v].x = q_eff(0) + q_eff(3) * lp.x + q_eff(4)  * lp.y + q_eff(5)  * lp.z;
        vertexes[fem_v].y = q_eff(1) + q_eff(6) * lp.x + q_eff(7)  * lp.y + q_eff(8)  * lp.z;
        vertexes[fem_v].z = q_eff(2) + q_eff(9) * lp.x + q_eff(10) * lp.y + q_eff(11) * lp.z;
    }
}

__global__ void _markGroundTrialInvalid_dev(const double3*  vertexes,
                                            const uint32_t* surface_vertices,
                                            const double*   g_offset,
                                            const double3*  g_normal,
                                            const int*      point_body_id,
                                            const int*      ground_skip_body,
                                            int             ground_body_count,
                                            int*            status,
                                            int             number,
                                            const int*      d_enabled)
{
    if(!(*d_enabled))
        return;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    const int vertex = surface_vertices[idx];
    if(point_body_id && ground_skip_body && ground_body_count > 0)
    {
        const int body = point_body_id[vertex];
        if(body >= 0 && body < ground_body_count && ground_skip_body[body])
            return;
    }
    const double distance = __GEIGEN__::__v_vec_dot(*g_normal, vertexes[vertex]) - *g_offset;
    if(isfinite(distance) && distance > 0.0)
        return;
    atomicOr(status, 1);
}

static __device__ __forceinline__ void _block_sum_atomic_add(double val, double* out_slot)
{
    for(int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, off);
    __shared__ double s_warp[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if(lane == 0)
        s_warp[wid] = val;
    __syncthreads();
    if(wid == 0)
    {
        const int nwarps = (blockDim.x + 31) >> 5;
        val = (lane < nwarps) ? s_warp[lane] : 0.0;
        for(int off = 16; off > 0; off >>= 1)
            val += __shfl_down_sync(0xffffffffu, val, off);
        if(lane == 0 && val != 0.0)
            atomicAdd(out_slot, val);
    }
}

__global__ void _getBarrierEnergy_dev(double*         out_slot,
                                      const double3*  vertexes,
                                      const double3*  rest_vertexes,
                                      const int4*     collisionPair,
                                      const uint32_t* d_cpNum,
                                      int             max_pairs,
                                      const double*   d_kappa,
                                      double          dHat,
                                      const int*      d_eval_energy,
                                      const int*      d_gt_invalid)
{
    if(!(*d_eval_energy) || (d_gt_invalid && *d_gt_invalid != 0))
        return;
    const int n = static_cast<int>(*d_cpNum);
    if(n <= 0 || n > max_pairs)
        return;
    const double kappa  = *d_kappa;
    const int    stride = gridDim.x * blockDim.x;
    double       acc    = 0.0;
    for(int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
        acc += __cal_Barrier_energy(
            vertexes, rest_vertexes, collisionPair[idx], kappa * _pair_kappa_scale(collisionPair[idx]), dHat);
    _block_sum_atomic_add(acc, out_slot);
}

__global__ void _computeGroundEnergy_dev(double*         out_slot,
                                         const double3*  vertexes,
                                         const double*   g_offset,
                                         const double3*  g_normal,
                                         const uint32_t* env_pair,
                                         const uint32_t* d_gpNum,
                                         double          dHat,
                                         const int*      d_eval_energy,
                                         const int*      d_gt_invalid,
                                         const int*      d_gd_collapse)
{
    if(!(*d_eval_energy) || (d_gt_invalid && *d_gt_invalid != 0)
       || (d_gd_collapse && *d_gd_collapse < 0))
        return;
    const int n = static_cast<int>(*d_gpNum);
    if(n <= 0)
        return;
    const double3 normal = *g_normal;
    const double  goff   = *g_offset;
    const int     stride = gridDim.x * blockDim.x;
    double        acc    = 0.0;
    for(int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        const int    gidx  = env_pair[idx];
        const double dist  = __GEIGEN__::__v_vec_dot(normal, vertexes[gidx]) - goff;
        const double dist2 = dist * dist;
        acc += -(dist2 - dHat) * (dist2 - dHat) * log(dist2 / dHat) * _gd_kappa_scale(gidx);
    }
    _block_sum_atomic_add(acc, out_slot);
}

__global__ void _getFrictionEnergy_dev(double*                       out_slot,
                                       const double3*                vertexes,
                                       const double3*                o_vertexes,
                                       const int4*                   collisionPair,
                                       const int*                    d_cp_last,
                                       double                        dt,
                                       const double2*                distCoord,
                                       const __GEIGEN__::Matrix3x2d* tanBasis,
                                       const double*                 lastH,
                                       double                        fricDHat,
                                       double                        eps,
                                       const double*                 vert_mu,
                                       const double*                 d_mu_global,
                                       const int*                    d_eval_energy,
                                       const int*                    d_gt_invalid)
{
    if(!(*d_eval_energy) || (d_gt_invalid && *d_gt_invalid != 0))
        return;
    const int n = *d_cp_last;
    if(n <= 0)
        return;
    const double mu_global = *d_mu_global;
    const int    stride    = gridDim.x * blockDim.x;
    double       acc       = 0.0;
    for(int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        double temp = __cal_Friction_energy(
            vertexes, o_vertexes, collisionPair[idx], dt, distCoord[idx], tanBasis[idx],
            lastH[idx], fricDHat, eps,
            g_fric_anchor_d ? g_fric_anchor_d[idx] : make_double3(0., 0., 0.));
        if(vert_mu)
            temp = (mu_global > 0.0) ? temp * _pair_mu(collisionPair[idx], vert_mu, mu_global) / mu_global : 0.0;
        acc += temp;
    }
    _block_sum_atomic_add(acc, out_slot);
}

__global__ void _getFrictionEnergy_gd_dev(double*         out_slot,
                                          const double3*  vertexes,
                                          const double3*  o_vertexes,
                                          const double3*  normal,
                                          const uint32_t* collisionPair_gd,
                                          const int*      d_gp_last,
                                          double          dt,
                                          const double*   lastH,
                                          double          eps,
                                          const double*   vert_mu_gd,
                                          const double*   d_mu_global,
                                          const int*      d_eval_energy,
                                          const int*      d_gt_invalid)
{
    if(!(*d_eval_energy) || (d_gt_invalid && *d_gt_invalid != 0))
        return;
    const int n = *d_gp_last;
    if(n <= 0)
        return;
    const double mu_global = *d_mu_global;
    const int    stride    = gridDim.x * blockDim.x;
    double       acc       = 0.0;
    for(int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride)
    {
        double temp = __cal_Friction_gd_energy(
            vertexes, o_vertexes, normal, collisionPair_gd[idx], dt, lastH[idx], eps,
            g_fric_anchor_gd_d ? g_fric_anchor_gd_d[idx] : make_double3(0., 0., 0.));
        if(vert_mu_gd)
            temp = (mu_global > 0.0) ? temp * vert_mu_gd[collisionPair_gd[idx]] / mu_global : 0.0;
        acc += temp;
    }
    _block_sum_atomic_add(acc, out_slot);
}

__global__ void _global_energy_combine_and_pack_k(const double*              slots,
                                                  const GIPC::LsTrialParams* params,
                                                  double*                    ls_energy,
                                                  const uint32_t*            cpNum,
                                                  const int*                 gdCollapse,
                                                  const int*                 gt_invalid,
                                                  GIPC::LsTrialResult*       res)
{
    if(params->eval_energy)
    {
        const double dt2   = params->dt2;
        const double Kappa = params->kappa;
        double e = 0.0;
        e = __dadd_rn(e, slots[0]);
        e = __dadd_rn(e, slots[9]);
        e = __dadd_rn(e, slots[10]);
        e = __dadd_rn(e, slots[11]);
        e = __dadd_rn(e, slots[12]);
        e = __dadd_rn(e, slots[13]);
        e = __dadd_rn(e, slots[14]);
        e = __dadd_rn(e, slots[16]);
        e = __dadd_rn(e, __dmul_rn(dt2, slots[1]));
        e = __dadd_rn(e, __dmul_rn(dt2, slots[2]));
        e = __dadd_rn(e, __dmul_rn(dt2, slots[3]));
        e = __dadd_rn(e, __dmul_rn(dt2, slots[15]));
        e = __dadd_rn(e, slots[4]);
        e = __dadd_rn(e, slots[5]);
        e = __dadd_rn(e, __dmul_rn(Kappa, slots[6]));
#ifdef USE_FRICTION
        e = __dadd_rn(e, __dmul_rn(params->fric_rate, slots[7]));
        e = __dadd_rn(e, __dmul_rn(params->gd_fric_rate, slots[8]));
#endif
        ls_energy[1] = e;
        res->e0      = ls_energy[0];
        res->e1      = e;
    }
    else
    {
        res->e0 = 0.0;
        res->e1 = 0.0;
    }
#pragma unroll
    for(int i = 0; i < 6; ++i)
        res->cp_gp[i] = cpNum[i];
    res->gd_collapse = gdCollapse ? *gdCollapse : 0;
    res->gt_status   = (params->check_ground_trial && gt_invalid) ? *gt_invalid : 0;
}

bool GIPC::runFusedLsTrial(device_TetraData& TetMesh,
                           double            alpha,
                           bool              check_ground_trial,
                           bool              eval_energy,
                           int&              out_gt_status,
                           int&              out_gd_collapse,
                           double&           out_e0,
                           double&           out_e1)
{
    static const bool s_no_ls_graph = [] {
        const char* e = getenv("STIFF_NO_LS_TRIAL_GRAPH");
        return (e && e[0] && e[0] != '0')
            || getenv("STIFF_NO_ENERGY_GRAPH") != nullptr
            || getenv("STIFF_NO_STEP_BATCH") != nullptr
            || getenv("STIFF_SPMV_DET") != nullptr
            || getenv("STIFF_ENERGY_VALIDATE") != nullptr
            || getenv("STIFF_DEVICE_LINESEARCH_VALIDATE") != nullptr
            || getenv("STIFF_LS_SLOTS_FRAME") != nullptr
            || getenv("LIQ_DEBUG") != nullptr
            || getenv("STIFF_SKIP_F") != nullptr
            || getenv("STIFF_SKIP_E") != nullptr;
    }();
    if(s_no_ls_graph || m_liquid != nullptr || m_has_env_offset || m_skip_all_collision
       || !m_abd_system || !m_abd_sim_data || !m_ground_trial_invalid)
        return false;

    set_ee_nodedup(getenv("STIFF_EE_NODEDUP") ? 1 : 0);
    set_ee_detgate(getenv("STIFF_EE_DETGATE") ? 1 : 0);
    set_ee_canon(getenv("STIFF_EE_CANON") ? 1 : 0);
    set_ee_nomollify(getenv("STIFF_EE_NOMOLLIFY") ? 1 : 0);

    int max_fixed_n = 1;
    max_fixed_n = std::max(max_fixed_n, (int)abd_fem_count_info.fem_point_num);
    max_fixed_n = std::max(max_fixed_n, (int)abd_fem_count_info.fem_tet_num);
    max_fixed_n = std::max(max_fixed_n, (int)triangleNum);
    max_fixed_n = std::max(max_fixed_n, (int)tri_edge_num);
    max_fixed_n = std::max(max_fixed_n, (int)softNum);
    const int need_blocks = (max_fixed_n + 255) / 256;
    if(need_blocks > m_fixed_reduce_scratch_cap)
    {
        if(m_fixed_reduce_scratch)
            CUDA_SAFE_CALL(cudaFree(m_fixed_reduce_scratch));
        m_fixed_reduce_scratch_cap = need_blocks + 64;
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_fixed_reduce_scratch,
                                  (size_t)m_fixed_reduce_scratch_cap * sizeof(double)));
    }
    m_abd_system->ensure_energy_buffers(*m_abd_sim_data);

    if(!m_d_ls_params)
    {
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_ls_params, sizeof(LsTrialParams)));
        CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_ls_params, sizeof(LsTrialParams), cudaHostAllocDefault));
        CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_ls_result, sizeof(LsTrialResult)));
        CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_ls_result, sizeof(LsTrialResult), cudaHostAllocDefault));
    }
    if(!m_ls_graph_stream)
        CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_ls_graph_stream, cudaStreamNonBlocking));
    if(!m_fixed_energy_stream)
        CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_fixed_energy_stream, cudaStreamNonBlocking));
    if(!m_fixed_energy_start_ev)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_fixed_energy_start_ev, cudaEventDisableTiming));
    if(!m_fixed_energy_done_ev)
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_fixed_energy_done_ev, cudaEventDisableTiming));

    const int abd_body_num  = abd_fem_count_info.abd_body_num;
    const int abd_point_num = abd_fem_count_info.abd_point_num;
    const int fem_num       = abd_fem_count_info.fem_point_num;
    const int n_pins        = (m_d_abd_body_q != nullptr) ? TetMesh.n_fem_pins : 0;
    const int edge_num      = bvh_e.active_leaf_count();

    LsTrialGraphKey key{};
    std::memset(&key, 0, sizeof(key));
    key.fixed_key.vertexes  = TetMesh.vertexes;
    key.fixed_key.xTilta    = TetMesh.xTilta;
    key.fixed_key.masses    = TetMesh.masses;
    key.fixed_key.tets      = TetMesh.tetrahedras;
    key.fixed_key.tris      = TetMesh.triangles;
    key.fixed_key.edges     = TetMesh.tri_edges;
    key.fixed_key.target_v  = TetMesh.targetVert;
    key.fixed_key.out_slots = m_energy_slots;
    key.fixed_key.scratch   = m_fixed_reduce_scratch;
    key.fixed_key.abd_q     = m_abd_sim_data->device.body_id_to_q.data();
    key.fixed_key.abd_qt    = m_abd_sim_data->device.body_id_to_q_tilde.data();
    key.fixed_key.abd_qp    = m_abd_sim_data->device.body_id_to_q_prev.data();
    key.fixed_key.abd_m     = m_abd_sim_data->device.body_id_to_abd_mass.data();
    key.fixed_key.abd_vol   = m_abd_sim_data->device.body_id_to_volume.data();
    key.fixed_key.abd_bt    = m_abd_sim_data->body_id_to_boundary_type().data();
    key.fixed_key.abd_mot   = m_abd_sim_data->body_motor_params();
    key.fixed_key.abd_mag_d = m_abd_system->m_num_mag_pairs > 0 ? m_abd_system->m_mag_dipoles.data() : nullptr;
    key.fixed_key.abd_mag_p = m_abd_system->m_num_mag_pairs > 0 ? m_abd_system->m_mag_pairs.data() : nullptr;
    key.fixed_key.abd_mag_s = m_abd_system->m_num_mag_pairs > 0 ? m_abd_system->m_d_mag_scale.data() : nullptr;
    key.fixed_key.counts[0] = fem_num;
    key.fixed_key.counts[1] = abd_fem_count_info.fem_tet_num;
    key.fixed_key.counts[2] = (int)triangleNum;
    key.fixed_key.counts[3] = (int)tri_edge_num;
    key.fixed_key.counts[4] = (int)softNum;
    key.fixed_key.counts[5] = abd_body_num;
    key.fixed_key.counts[6] = m_abd_system->m_num_joints;
    key.fixed_key.counts[7] = m_abd_system->m_num_revolute_driving;
    key.fixed_key.counts[8] = m_abd_system->m_num_prismatic;
    key.fixed_key.counts[9]  = m_abd_system->m_num_prismatic_driving;
    key.fixed_key.counts[10] = use_dihedral_bending ? 1 : 0;
    key.fixed_key.counts[11] = use_neohookean_shell ? 1 : 0;
    key.fixed_key.counts[12] = m_abd_system->m_num_mag_pairs;
    key.fixed_key.params[0]  = IPC_dt;
    key.fixed_key.params[1]  = stretchStiff;
    key.fixed_key.params[2]  = shearStiff;
    key.fixed_key.params[3]  = bendStiff;
    key.fixed_key.params[4]  = strainRate;
    key.fixed_key.params[5]  = softMotionRate;
    key.fixed_key.params[6]  = animation_fullRate;
    key.fixed_key.params[7]  = m_abd_system->parms.dt;
    key.fixed_key.params[8]  = m_abd_system->parms.kappa;
    key.fixed_key.params[9]  = m_abd_system->parms.motor_speed;
    key.fixed_key.params[10] = m_abd_system->parms.motor_strength;
    key.fixed_key.params[11] = m_abd_system->parms.joint_strength_ratio;
    key.fixed_key.params[12] = bend_phys_scale;
    key.fixed_key.params[13] = clothMu;
    key.fixed_key.params[14] = clothLambda;
    key.fixed_key.params[15] = m_abd_system->m_mag_eps;
    key.fixed_key.params[16] = m_abd_system->m_mag_r_on;
    key.fixed_key.params[17] = m_abd_system->m_mag_r_off;
    key.temp_verts         = TetMesh.temp_double3Mem;
    key.move_dir           = _moveDir;
    key.btype              = TetMesh.BoundaryType;
    key.abd_q_temp         = m_abd_sim_data->device.body_id_to_q_temp.data();
    key.abd_dq             = m_abd_sim_data->device.body_id_to_dq.data();
    key.abd_p2b            = m_abd_sim_data->unique_point_id_to_body_id().data();
    key.abd_J              = m_abd_sim_data->device.unique_point_id_to_J.data();
    key.pin_v              = TetMesh.d_fem_pin_fem_vertex;
    key.pin_b              = TetMesh.d_fem_pin_abd_body_id;
    key.pin_lo             = TetMesh.d_fem_pin_abd_local_pos;
    key.rest_verts         = _rest_vertexes;
    key.o_verts            = TetMesh.o_vertexes;
    key.superset_pairs     = m_ls_superset_pairs;
    key.superset_obj       = m_ls_superset_obj_idx;
    key.cp_pairs           = _collisonPairs;
    key.ccd_pairs          = _ccd_collisonPairs;
    key.mat_idx            = _MatIndex;
    key.env_pairs          = _environment_collisionPair;
    key.surf_verts         = _surfVerts;
    key.cp_last_pairs      = _collisonPairs_lastH;
    key.gp_last_pairs      = _collisonPairs_lastH_gd;
    key.dist_coord         = distCoord;
    key.tan_basis          = tanBasis;
    key.lambda_last        = lambda_lastH_scalar;
    key.lambda_last_gd     = lambda_lastH_scalar_gd;
    key.vert_mu            = d_vert_mu;
    key.vert_mu_gd         = d_vert_mu_gd;
    key.body_kappa_scale   = m_perbody_kappa_enabled ? d_body_kappa_scale : nullptr;
    key.pair_kappa_table   = m_perbody_kappa_enabled ? d_pair_kappa_table : nullptr;
    syncBodyKappaDesc();
    key.point_body_id      = _point_body_id;
    key.ground_skip_body   = _ground_skip_body;
    key.surf_vert_num      = (int)surf_vertexNum;
    key.n_fem_pins         = n_pins;
    key.max_cp_num         = MAX_COLLITION_PAIRS_NUM;
    key.edge_num           = edge_num;
    key.ground_body_count  = _ground_body_count;
    key.dHat               = dHat;
    key.fDhat              = fDhat;

    if(!m_ls_trial_graph_exec || !m_ls_trial_key_valid || !(key == m_ls_trial_key))
    {
        if(m_ls_trial_graph_exec)
        {
            CUDA_SAFE_CALL(cudaGraphExecDestroy(m_ls_trial_graph_exec));
            m_ls_trial_graph_exec = nullptr;
        }
        cudaGraph_t graph = nullptr;
        cudaError_t err   = cudaStreamBeginCapture(m_ls_graph_stream, cudaStreamCaptureModeThreadLocal);
        if(err != cudaSuccess)
            return false;

        // 1. Step forward + reset all counters & energy slots
        const int total_step = abd_body_num + abd_point_num + fem_num + n_pins;
        if(total_step > 0)
        {
            _step_forward_fused_dev<<<(total_step + 255) / 256, 256, 0, m_ls_graph_stream>>>(
                TetMesh.vertexes,
                TetMesh.temp_double3Mem,
                _moveDir,
                TetMesh.BoundaryType,
                abd_fem_count_info.fem_point_offset,
                fem_num,
                abd_body_num > 0 ? m_abd_sim_data->device.body_id_to_q.data() : nullptr,
                abd_body_num > 0 ? m_abd_sim_data->device.body_id_to_q_temp.data() : nullptr,
                abd_body_num > 0 ? m_abd_sim_data->device.body_id_to_dq.data() : nullptr,
                abd_body_num > 0 ? m_abd_sim_data->body_id_to_boundary_type().data() : nullptr,
                abd_body_num,
                abd_point_num > 0 ? m_abd_sim_data->unique_point_id_to_body_id().data() : nullptr,
                abd_point_num > 0 ? m_abd_sim_data->device.unique_point_id_to_J.data() : nullptr,
                abd_fem_count_info.abd_point_offset,
                abd_point_num,
                n_pins > 0 ? TetMesh.d_fem_pin_fem_vertex : nullptr,
                n_pins > 0 ? TetMesh.d_fem_pin_abd_body_id : nullptr,
                n_pins > 0 ? TetMesh.d_fem_pin_abd_local_pos : nullptr,
                n_pins,
                &m_d_ls_params->alpha);
        }
        _ls_trial_reset_k<<<1, 32, 0, m_ls_graph_stream>>>(
            _cpNum, _gdCollapse, m_ground_trial_invalid, m_energy_slots, kEnergySlotCount);

        // 2. Fork Fixed Energy branch on m_fixed_energy_stream INSIDE the graph so it
        //    overlaps concurrently with GroundDetect + filterSupersetDCD + markGroundTrial.
        CUDA_SAFE_CALL(cudaEventRecord(m_fixed_energy_start_ev, m_ls_graph_stream));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_fixed_energy_stream, m_fixed_energy_start_ev, 0));
        Energy_Add_Reduction_Algorithm_DeviceOut(0,  TetMesh, m_energy_slots + 0, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(1,  TetMesh, m_energy_slots + 1, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(8,  TetMesh, m_energy_slots + 2, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(10, TetMesh, m_energy_slots + 3, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        Energy_Add_Reduction_Algorithm_DeviceOut(9,  TetMesh, m_energy_slots + 4, nullptr, -1.0, true, m_fixed_energy_stream, m_fixed_reduce_scratch);
        m_abd_system->cal_abd_energy_DeviceOut(*m_abd_sim_data, m_energy_slots + 9, true, m_fixed_energy_stream);
        CUDA_SAFE_CALL(cudaEventRecord(m_fixed_energy_done_ev, m_fixed_energy_stream));

        // 3. Contact filter + ground detect + ground trial check on m_ls_graph_stream
        if(surf_vertexNum > 0)
        {
            const int sbn = ((int)surf_vertexNum + default_threads - 1) / default_threads;
            _GroundCollisionDetect<<<sbn, default_threads, 0, m_ls_graph_stream>>>(
                _vertexes, _surfVerts, _groundOffset, _groundNormal, _environment_collisionPair, _gpNum,
                dHat, (int)surf_vertexNum, _point_body_id, _ground_skip_body, _ground_body_count, _gdCollapse);
            _markGroundTrialInvalid_dev<<<((int)surf_vertexNum + 255) / 256, 256, 0, m_ls_graph_stream>>>(
                _vertexes, _surfVerts, _groundOffset, _groundNormal,
                _point_body_id, _ground_skip_body, _ground_body_count,
                m_ground_trial_invalid, (int)surf_vertexNum, &m_d_ls_params->check_ground_trial);
        }
        filterSupersetDCD_dev(_vertexes,
                              _rest_vertexes,
                              m_ls_superset_pairs,
                              m_ls_superset_obj_idx,
                              &m_d_ls_params->superset_count,
                              dHat,
                              _cpNum,
                              _MatIndex,
                              _collisonPairs,
                              _ccd_collisonPairs,
                              edge_num,
                              128,
                              64,
                              m_ls_graph_stream);

        // 4. Device-count contact & friction energy reductions (zero mid-trial host sync!)
        const int e_blocks = 64;
        _getBarrierEnergy_dev<<<e_blocks, 256, 0, m_ls_graph_stream>>>(
            m_energy_slots + 5,
            TetMesh.vertexes,
            TetMesh.rest_vertexes,
            _collisonPairs,
            _cpNum,
            MAX_COLLITION_PAIRS_NUM,
            &m_d_ls_params->kappa,
            dHat,
            &m_d_ls_params->eval_energy,
            m_ground_trial_invalid);
        _computeGroundEnergy_dev<<<32, 256, 0, m_ls_graph_stream>>>(
            m_energy_slots + 6,
            TetMesh.vertexes,
            _groundOffset,
            _groundNormal,
            _environment_collisionPair,
            _gpNum,
            dHat,
            &m_d_ls_params->eval_energy,
            m_ground_trial_invalid,
            _gdCollapse);
#ifdef USE_FRICTION
        const double fric_eps2 = fDhat * IPC_dt * IPC_dt;
        const double fric_eps  = sqrt(fDhat) * IPC_dt;
        _getFrictionEnergy_dev<<<e_blocks, 256, 0, m_ls_graph_stream>>>(
            m_energy_slots + 7,
            TetMesh.vertexes,
            TetMesh.o_vertexes,
            _collisonPairs_lastH,
            &m_d_ls_params->cp_last,
            IPC_dt,
            distCoord,
            tanBasis,
            lambda_lastH_scalar,
            fric_eps2,
            fric_eps,
            d_vert_mu,
            &m_d_ls_params->fric_rate,
            &m_d_ls_params->eval_energy,
            m_ground_trial_invalid);
        _getFrictionEnergy_gd_dev<<<32, 256, 0, m_ls_graph_stream>>>(
            m_energy_slots + 8,
            TetMesh.vertexes,
            TetMesh.o_vertexes,
            _groundNormal,
            _collisonPairs_lastH_gd,
            &m_d_ls_params->gp_last,
            IPC_dt,
            lambda_lastH_scalar_gd,
            fric_eps,
            d_vert_mu_gd,
            &m_d_ls_params->gd_fric_rate,
            &m_d_ls_params->eval_energy,
            m_ground_trial_invalid);
#endif

        // 5. Join Fixed Energy branch, combine total energy, pack & D2H copy result!
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_ls_graph_stream, m_fixed_energy_done_ev, 0));
        _global_energy_combine_and_pack_k<<<1, 1, 0, m_ls_graph_stream>>>(
            m_energy_slots,
            m_d_ls_params,
            m_line_search_energy,
            _cpNum,
            _gdCollapse,
            m_ground_trial_invalid,
            m_d_ls_result);
        CUDA_SAFE_CALL(cudaMemcpyAsync(
            m_h_ls_result, m_d_ls_result, sizeof(LsTrialResult), cudaMemcpyDeviceToHost, m_ls_graph_stream));

        err = cudaStreamEndCapture(m_ls_graph_stream, &graph);
        if(err != cudaSuccess || !graph)
        {
            if(graph) cudaGraphDestroy(graph);
            return false;
        }
        err = cudaGraphInstantiate(&m_ls_trial_graph_exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if(err != cudaSuccess || !m_ls_trial_graph_exec)
        {
            m_ls_trial_graph_exec = nullptr;
            return false;
        }
        m_ls_trial_key       = key;
        m_ls_trial_key_valid = true;
    }

    m_h_ls_params->alpha              = alpha;
    m_h_ls_params->kappa              = Kappa;
    m_h_ls_params->dt2                = IPC_dt * IPC_dt;
    m_h_ls_params->fric_rate          = fric_energy_rate(frictionRate, d_vert_mu);
    m_h_ls_params->gd_fric_rate       = fric_energy_rate(gd_frictionRate, d_vert_mu_gd);
    m_h_ls_params->superset_count     = (int)m_ls_superset_count;
    m_h_ls_params->cp_last            = (int)h_cpNum_last[0];
    m_h_ls_params->gp_last            = (int)h_gpNum_last;
    m_h_ls_params->check_ground_trial = check_ground_trial ? 1 : 0;
    m_h_ls_params->eval_energy        = eval_energy ? 1 : 0;

    CUDA_SAFE_CALL(cudaMemcpyAsync(
        m_d_ls_params, m_h_ls_params, sizeof(LsTrialParams), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaGraphLaunch(m_ls_trial_graph_exec, cudaStreamPerThread));
    if(n_pins > 0)
        m_fem_pins_synced = true;
    ensureHostMailbox();
    syncHostMailbox();

    memcpy(h_cpNum, m_h_ls_result->cp_gp, 5 * sizeof(uint32_t));
    h_gpNum         = m_h_ls_result->cp_gp[5];
    out_gd_collapse = m_h_ls_result->gd_collapse;
    out_gt_status   = m_h_ls_result->gt_status;
    out_e0          = m_h_ls_result->e0;
    out_e1          = m_h_ls_result->e1;
    return true;
}

void GIPC::computeEnergy_DeviceOut(device_TetraData& TetMesh, double* out_scalar,
                                   bool fixed_already_launched)
{
    if(fixed_already_launched)
    {
        // Fixed slots [0..4] and [9..14] are being populated on m_fixed_energy_stream;
        // clear only contact slots [5..8] (and liquid slot [15] if active) on PTDS.
        CUDA_SAFE_CALL(cudaMemsetAsync(m_energy_slots + 5, 0, 4 * sizeof(double), cudaStreamPerThread));
        if(m_liquid)
            CUDA_SAFE_CALL(cudaMemsetAsync(m_energy_slots + 15, 0, sizeof(double), cudaStreamPerThread));
    }
    else if(launchFixedEnergyGraph(TetMesh, cudaStreamPerThread))
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(m_energy_slots + 5, 0, 4 * sizeof(double), cudaStreamPerThread));
    }
    else
    {
        // Fallback path (liquid or STIFF_NO_ENERGY_GRAPH=1).
        CUDA_SAFE_CALL(cudaMemsetAsync(m_energy_slots, 0, kEnergySlotCount * sizeof(double), cudaStreamPerThread));
        Energy_Add_Reduction_Algorithm_DeviceOut(0,  TetMesh, m_energy_slots + 0, nullptr, -1.0, true);
        Energy_Add_Reduction_Algorithm_DeviceOut(1,  TetMesh, m_energy_slots + 1, nullptr, -1.0, true);
        Energy_Add_Reduction_Algorithm_DeviceOut(8,  TetMesh, m_energy_slots + 2, nullptr, -1.0, true);
        Energy_Add_Reduction_Algorithm_DeviceOut(10, TetMesh, m_energy_slots + 3, nullptr, -1.0, true);
        Energy_Add_Reduction_Algorithm_DeviceOut(9,  TetMesh, m_energy_slots + 4, nullptr, -1.0, true);
        m_abd_system->cal_abd_energy_DeviceOut(*m_abd_sim_data, m_energy_slots + 9, true);
    }

    Energy_Add_Reduction_Algorithm_DeviceOut(2,  TetMesh, m_energy_slots + 5, nullptr, -1.0, true);
    Energy_Add_Reduction_Algorithm_DeviceOut(4,  TetMesh, m_energy_slots + 6, nullptr, -1.0, true);
#ifdef USE_FRICTION
    Energy_Add_Reduction_Algorithm_DeviceOut(5,  TetMesh, m_energy_slots + 7, nullptr, -1.0, true);
    Energy_Add_Reduction_Algorithm_DeviceOut(6,  TetMesh, m_energy_slots + 8, nullptr, -1.0, true);
#endif
    if(m_liquid)
        m_liquid->energy_device_out(TetMesh.vertexes, m_energy_slots + 15);

    if(fixed_already_launched)
        CUDA_SAFE_CALL(cudaStreamWaitEvent(cudaStreamPerThread, m_fixed_energy_done_ev, 0));

    _global_energy_combine<<<1, 1>>>(m_energy_slots,
                                     IPC_dt * IPC_dt,
                                     Kappa,
                                     fric_energy_rate(frictionRate, d_vert_mu),
                                     fric_energy_rate(gd_frictionRate, d_vert_mu_gd),
                                     out_scalar);

    // [liquid debug] report the first non-finite energy slots
    static int  liq_dbg_prints = 0;
    static bool liq_dbg        = getenv("LIQ_DEBUG") != nullptr;
    if(liq_dbg && liq_dbg_prints < 12)
    {
        double slots[kEnergySlotCount] = {};
        CUDA_SAFE_CALL(cudaMemcpy(slots, m_energy_slots, sizeof(slots), cudaMemcpyDeviceToHost));
        bool bad = false;
        for(int i = 0; i < kEnergySlotCount; ++i) bad |= !std::isfinite(slots[i]);
        if(bad)
        {
            ++liq_dbg_prints;
            printf("[liq-dbg] energy slots:");
            for(int i = 0; i < kEnergySlotCount; ++i) printf(" %d=%.3e", i, slots[i]);
            printf("  (cp %u gp %u)\n", h_cpNum[0], (unsigned)h_gpNum);
        }
    }

    static bool energy_validated = false;
    if(!energy_validated && getenv("STIFF_ENERGY_VALIDATE"))
    {
        double slots[kEnergySlotCount] = {};
        double device_energy = 0.0;
        CUDA_SAFE_CALL(cudaMemcpy(slots,
                                  m_energy_slots,
                                  sizeof(slots),
                                  cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(&device_energy,
                                  out_scalar,
                                  sizeof(double),
                                  cudaMemcpyDeviceToHost));
        const double dt2 = IPC_dt * IPC_dt;
        double host_energy = 0.0;
        host_energy += slots[0];
        host_energy += slots[9];
        host_energy += slots[10];
        host_energy += slots[11];
        host_energy += slots[12];
        host_energy += slots[13];
        host_energy += slots[14];
        host_energy += slots[16];
        host_energy += dt2 * slots[1];
        host_energy += dt2 * slots[2];
        host_energy += dt2 * slots[3];
        host_energy += dt2 * slots[15];
        host_energy += slots[4];
        host_energy += slots[5];
        host_energy += Kappa * slots[6];
#ifdef USE_FRICTION
        host_energy += fric_energy_rate(frictionRate, d_vert_mu) * slots[7];
        host_energy += fric_energy_rate(gd_frictionRate, d_vert_mu_gd) * slots[8];
#endif
        const bool exact = std::memcmp(&host_energy,
                                       &device_energy,
                                       sizeof(double)) == 0;
        printf("[energy-device-validate] exact=%d host=%.17e device=%.17e\n",
               exact ? 1 : 0,
               host_energy,
               device_energy);
        if(!exact)
            throw std::runtime_error(
                "[line-search] device energy combine differs from host order");
        energy_validated = true;
    }
}

double GIPC::computeEnergy(device_TetraData& TetMesh)
{
    // Diagnostics and legacy callers still receive a host scalar, but all 15
    // reductions and their combine now incur only this single D2H. This
    // compatibility scalar is deliberately separate from line-search E0/Etrial.
    computeEnergy_DeviceOut(TetMesh, m_compatibility_energy);
    double energy = 0.0;
    CUDA_SAFE_CALL(cudaMemcpy(&energy,
                              m_compatibility_energy,
                              sizeof(double),
                              cudaMemcpyDeviceToHost));
    return energy;
}

// [multi-env S3] per-env total energy E_g into env_out[kEnvAlphaSlots].
// FEM terms via the per-env-instrumented reductions (each element's energy added
// to its env bucket); ABD terms added per-env (task #2 — currently lumped into a
// validation-only global until per-body ABD energy lands). Returns the GLOBAL
// energy. Built-in correctness gate (gated STIFF_PENV_STATS): Sum_g E_g(FEM) must
// equal the global FEM energy (independent computeEnergy minus ABD).
// [de-CPU S3] device combine of the pe_all slices -> per-env energy E_g. One thread per env;
// accumulation ORDER AND FACTORS replicate the host combine exactly (kinetic, dt2*fem, dt2*tri,
// dt2*bend, constraint, barrier(kappa-scaled), ground(kappa-scaled), friction, ABD) -> E_g is
// bit-identical to the host env_out. Slices: 0=kin 1=fem 2=tri 3=bend 4=cons 5=barrier 6=fricS
// 7=fricGd 8=ground 9=kappa_group 10=abd.
__global__ void _perenv_energy_combine(const double* pe,
                                       double*       out,
                                       double        Kappa,
                                       double        dt2,
                                       double        fr,
                                       double        gfr,
                                       int           perenv_k,
                                       int           stride,
                                       int           ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double kg = perenv_k ? pe[(size_t)9 * stride + g] : Kappa;
    double e  = 0.0;
    e += pe[(size_t)0 * stride + g];
    e += dt2 * pe[(size_t)1 * stride + g];
    e += dt2 * pe[(size_t)2 * stride + g];
    e += dt2 * pe[(size_t)3 * stride + g];
    e += pe[(size_t)4 * stride + g];
    e += (perenv_k ? kg : 1.0) * pe[(size_t)5 * stride + g];
    e += (perenv_k ? kg : Kappa) * pe[(size_t)8 * stride + g];
#ifdef USE_FRICTION
    e += fr * pe[(size_t)6 * stride + g];
    e += gfr * pe[(size_t)7 * stride + g];
#endif
    e += pe[(size_t)10 * stride + g];
    out[g] = e;
}
// [de-CPU S3] per-env backtrack decision ON DEVICE, operating on the TRUE in-frame alpha state
// m_env_alpha (the old host loop read the h_env_alpha MIRROR, which is STALE in the fast S1 path —
// its failure branch would have H2D'd stale alphas over the device state; dormant only because S3
// virtually always accepts at bt=0). Uses the shared configured comparison and halving rule.
__global__ void _s3_decide(const double* Eg0,
                           const double* Eg1,
                           double*       env_alpha,
                           int*          decision_counts,
                           int           ng,
                           double        energy_abs_tol,
                           double        energy_rel_tol)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    if(env_alpha[g] <= 0.0) return;               // absent (or frozen) env
    double tol = energy_abs_tol + energy_rel_tol * fabs(Eg0[g]);
    if(Eg1[g] > Eg0[g] + tol)
    {
        env_alpha[g] *= 0.5;
        atomicAdd(decision_counts, 1);
    }
    else if(Eg1[g] > Eg0[g])
        atomicAdd(decision_counts + 1, 1);
}

// Standard (uniform-alpha) line-search decision.  Status: 0=descent,
// 1=retry/exhausted, 2=accepted only by configured roundoff tolerance.
__global__ void _global_ls_decide(const double* energy0,
                                  const double* energy1,
                                  double        c1m,
                                  double        alpha,
                                  double        energy_abs_tol,
                                  double        energy_rel_tol,
                                  int*          status)
{
    const double e0  = *energy0;
    const double e1  = *energy1;
    const double rhs = __dadd_rn(e0, __dmul_rn(c1m, alpha));
    const double tol = __dadd_rn(energy_abs_tol,
                                 __dmul_rn(energy_rel_tol, fabs(e0)));
    // [NaN-quarantine gap fix] any comparison against NaN is false, so a
    // NaN trial energy used to fall through to status 0 = "accepted descent"
    // — the one path where a diverged env's NaN could slip past the per-env
    // quarantine. Non-finite trial ⇒ status 1 (keep backtracking; on budget
    // exhaustion the loud non-descent warning fires instead of silence).
    *status = !isfinite(e1) ? 1
              : (e1 > __dadd_rn(rhs, tol) ? 1 : (e1 > rhs ? 2 : 0));
}
// [de-CPU S3] intersect-safety halving (was: host loop over the stale mirror + H2D).
__global__ void _s3_halve_all(double* env_alpha, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    if(env_alpha[g] > 0.0) env_alpha[g] *= 0.5;
}

// [de-CPU S3] shared term-launcher for the per-env energy: fills the pe_all slice block on device
// (see slice layout below) and reports whether per-env kappa rescale applies. Used by BOTH the
// host-combine (validation) and the device-combine (S3 decision) variants.
double* GIPC::_launch_perenv_energy_terms(device_TetraData& TetMesh, bool& perenv_k_out)
{
    const int NG = TetMesh.h_group_count;
    constexpr int PE_STRIDE = kEnvAlphaSlots;
    // [perf/de-CPU] SINGLE-D2H layout: every term's per-env bucket goes to its own NG-slice of one
    // device block; the κ-group + ABD arrays are staged into slices too; then ONE blocking D2H of
    // the whole block replaces the previous 12 per-term blocking D2H round-trips (the dominant
    // lineSearch host-mixing). The term kernels/launch order/host combine order+factors are
    // UNCHANGED → every env_out[g] is bit-identical to the per-term-D2H version.
    // slices: 0=kinetic 1=fem 2=tri_fem 3=bend 4=constraint 5=barrier 6=fricS 7=fricGd
    //         8=ground 9=kappa_group 10=abd
    constexpr int PE_SLOTS = 11;
    static double* pe_all = nullptr;
    if(!pe_all)
        CUDA_SAFE_CALL(cudaMalloc(
            (void**)&pe_all, (size_t)PE_SLOTS * PE_STRIDE * sizeof(double)));
    // [backport] throwaway sink for DeviceOut's global scalar (ignored here; the
    // per-env path uses the pe slices, and full_sum is assembled on host below).
    static double* g_sink = nullptr;
    if(!g_sink) CUDA_SAFE_CALL(cudaMalloc((void**)&g_sink, sizeof(double)));

    auto slice = [&](int s) { return pe_all + (size_t)s * PE_STRIDE; };
    bool perenv_k = getenv("STIFF_DECOUPLE_THRESH")
                 && m_pergroup_kappa && m_kappa_group;
    Energy_Add_Reduction_Algorithm_DeviceOut(0,  TetMesh, g_sink, slice(0));   // kinetic
    Energy_Add_Reduction_Algorithm_DeviceOut(1,  TetMesh, g_sink, slice(1));   // fem elastic
    Energy_Add_Reduction_Algorithm_DeviceOut(8,  TetMesh, g_sink, slice(2));   // tri_fem
    Energy_Add_Reduction_Algorithm_DeviceOut(10, TetMesh, g_sink, slice(3));   // bend
    Energy_Add_Reduction_Algorithm_DeviceOut(9,  TetMesh, g_sink, slice(4));   // constraint
    // [decouple] barrier + ground energy must use PER-ENV kappa, matching the gradient. Compute
    // barrier's raw unit-kappa energy directly; multiplying by global Kappa and then dividing it
    // back out is only algebraically equivalent and leaks batch-dependent floating-point bits.
    Energy_Add_Reduction_Algorithm_DeviceOut(
        2, TetMesh, g_sink, slice(5), perenv_k ? 1.0 : -1.0);                 // barrier
    Energy_Add_Reduction_Algorithm_DeviceOut(4,  TetMesh, g_sink, slice(8));   // ground (raw)
#ifdef USE_FRICTION
    Energy_Add_Reduction_Algorithm_DeviceOut(5,  TetMesh, g_sink, slice(6));   // friction (self)
    Energy_Add_Reduction_Algorithm_DeviceOut(6,  TetMesh, g_sink, slice(7));   // friction (ground)
#endif
    if(perenv_k)   // κ-group staged into the block (D2D) — read back with the same single D2H
        CUDA_SAFE_CALL(cudaMemcpyAsync(slice(9), m_kappa_group, NG * sizeof(double),
                                       cudaMemcpyDeviceToDevice));
    // [S3] per-env ABD energy (segment-summed by body_to_group in the subsystem) → slice 10.
    CUDA_SAFE_CALL(cudaMemsetAsync(slice(10), 0, NG * sizeof(double)));
    double abd_total = m_abd_system->cal_abd_energy_perenv(
        *m_abd_sim_data,
        TetMesh.d_body_to_group,
        NG,
        slice(10),
        false);  // per-env/device line search does not need the global host scalar

    (void)abd_total;
    perenv_k_out = perenv_k;
    return pe_all;
}

double GIPC::computeEnergy_perenv(device_TetraData& TetMesh, std::vector<double>& env_out)
{
    const int NG = TetMesh.h_group_count;
    constexpr int PE_STRIDE = kEnvAlphaSlots;
    env_out.assign(NG, 0.0);
    if(!TetMesh.d_point_to_group)
        return computeEnergy(TetMesh);  // no groups -> nothing to decompose
    constexpr int PE_SLOTS = 11;
    bool    perenv_k = false;
    double* pe_all   = _launch_perenv_energy_terms(TetMesh, perenv_k);

    // THE one blocking D2H of everything.
    static std::vector<double> hb;
    hb.resize((size_t)PE_SLOTS * PE_STRIDE);
    CUDA_SAFE_CALL(cudaMemcpy(hb.data(), pe_all, (size_t)PE_SLOTS * PE_STRIDE * sizeof(double),
                              cudaMemcpyDeviceToHost));

    // Host combine — SAME order and factors as the per-term version (bit-identical env_out).
    const double dt2 = IPC_dt * IPC_dt;
    auto hs = [&](int s) { return hb.data() + (size_t)s * PE_STRIDE; };
    for(int g = 0; g < NG; ++g) env_out[g] += 1.0 * hs(0)[g];   // kinetic
    for(int g = 0; g < NG; ++g) env_out[g] += dt2 * hs(1)[g];   // fem elastic
    for(int g = 0; g < NG; ++g) env_out[g] += dt2 * hs(2)[g];   // tri_fem
    for(int g = 0; g < NG; ++g) env_out[g] += dt2 * hs(3)[g];   // bend
    for(int g = 0; g < NG; ++g) env_out[g] += 1.0 * hs(4)[g];   // constraint
    // barrier: per-env launch stores raw unit-kappa energy; scale exactly once by kappa_g.
    for(int g = 0; g < NG; ++g)
        env_out[g] += (perenv_k ? hs(9)[g] : 1.0) * hs(5)[g];
    // ground (h[g] = raw_g, kernel does not apply Kappa): per-env → kappa_g*raw_g
    for(int g = 0; g < NG; ++g)
        env_out[g] += (perenv_k ? hs(9)[g] : Kappa) * hs(8)[g];
#ifdef USE_FRICTION
    for(int g = 0; g < NG; ++g) env_out[g] += fric_energy_rate(frictionRate, d_vert_mu) * hs(6)[g];      // friction (self)
    for(int g = 0; g < NG; ++g) env_out[g] += fric_energy_rate(gd_frictionRate, d_vert_mu_gd) * hs(7)[g];   // friction (ground)
#endif
    double abd_sum = 0.0;
    for(int g = 0; g < NG; ++g) { env_out[g] += hs(10)[g]; abd_sum += hs(10)[g]; }

    double full_sum = 0.0;
    for(int g = 0; g < NG; ++g) full_sum += env_out[g];

    // full_sum == global computeEnergy (validated machine-precision). Only run the
    // independent computeEnergy for the gated validation print (it ~doubles cost,
    // and the per-env backtracking loop calls this repeatedly).
    if(getenv("STIFF_S3_VALIDATE"))
    {
        double E_global = computeEnergy(TetMesh);
        printf("[S3-energy] sum_g E_g=%.9e  global=%.9e  rel=%.2e  (ABD sum_g=%.6e)\n",
               full_sum, E_global,
               fabs(full_sum - E_global) / std::max(fabs(E_global), 1e-30), abd_sum);
        return E_global;
    }
    return full_sum;
}

void GIPC::computeEnergy_perenv_dev(device_TetraData& TetMesh, double* d_Eg)
{
    const int NG = TetMesh.h_group_count;
    bool    perenv_k = false;
    double* pe_all   = _launch_perenv_energy_terms(TetMesh, perenv_k);
    _perenv_energy_combine<<<(NG + 255) / 256, 256>>>(
        pe_all,
        d_Eg,
        Kappa,
        IPC_dt * IPC_dt,
        fric_energy_rate(frictionRate, d_vert_mu),
        fric_energy_rate(gd_frictionRate, d_vert_mu_gd),
        perenv_k ? 1 : 0,
        kEnvAlphaSlots,
        NG);
}

// [4.3 debug] FNV-1a hash of a device buffer (host-copy, deterministic) to bisect the residual
// non-atomic non-determinism. STIFF_KSUM=1 prints checksums; run twice + diff to localize.
static void _dbg_ksum(const char* name, const void* dptr, size_t nbytes)
{
    if(!getenv("STIFF_KSUM") || !dptr || nbytes == 0) return;
    std::vector<uint64_t> h((nbytes + 7) / 8, 0);
    cudaMemcpy(h.data(), dptr, nbytes, cudaMemcpyDeviceToHost);
    uint64_t acc = 1469598103934665603ULL;
    for(uint64_t v : h) { acc ^= v; acc *= 1099511628211ULL; }
    printf("[ksum] %-14s %016llx\n", name, (unsigned long long)acc);
}
// COMMUTATIVE checksum (order-independent): sum+xor of bit-patterns. Tells value-non-det from
// order-non-det on the raw triplets (which sit at non-deterministic slots).
static void _dbg_ksum_comm(const char* name, const void* dptr, size_t nbytes)
{
    if(!getenv("STIFF_KSUM") || !dptr || nbytes == 0) return;
    std::vector<uint64_t> h((nbytes + 7) / 8, 0);
    cudaMemcpy(h.data(), dptr, nbytes, cudaMemcpyDeviceToHost);
    uint64_t s = 0, x = 0;
    for(uint64_t v : h) { s += v; x ^= v; }
    printf("[ksum] %-14s sum=%016llx xor=%016llx\n", name, (unsigned long long)s, (unsigned long long)x);
}

// [decouple probe] env0-masked COMMUTATIVE (order-free) hash of the RAW Hessian triplet VALUES.
// Masks triplets whose row block is a FEM vertex in env0 (p2g[row]==0). Order-free integer
// bit-sum ⇒ batch-dependent triplet ORDER is irrelevant; only the env0 VALUE multiset + COUNT
// matter. Compare A-vs-B: ntrip differs⇒contact-pair SET differs; count same+hash differs⇒a
// per-pair value differs; both same⇒merge/preconditioner is the seed (values are bit-exact).
static void _dbg_hess_env0(const void* vals9, const int* rows, const int* cols, long ntrip, const int* p2g_dev, int vN,
                           long b_end = -1, long f_end = -1, long g_end = -1)
{
    std::vector<double> hv((size_t)ntrip * 9);
    std::vector<int>    hr(ntrip), hc(ntrip), hp(vN);
    cudaMemcpy(hv.data(), vals9, (size_t)ntrip * 9 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(hr.data(), rows, (size_t)ntrip * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), cols, (size_t)ntrip * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hp.data(), p2g_dev, (size_t)vN * sizeof(int), cudaMemcpyDeviceToHost);
    uint64_t src_sum[4] = {0,0,0,0}; long src_cnt[4] = {0,0,0,0};  // 0=BARRIER 1=FRICTION 2=GROUND 3=FEM
    // split: INTRA = row∈env0 AND col∈env0 ; CROSS = row∈env0 AND col∉env0 (cross-env leak)
    uint64_t si = 0, xi = 0, sc = 0, xc = 0; long ci = 0, cc = 0;
    long col_neg1 = 0, col_oob = 0, col_mate = 0;  // CROSS col classification
    long mate_min = (long)ntrip + 1, mate_max = -1;  // triplet-index range of cross-env-mate triplets
    for(long t = 0; t < ntrip; ++t)
    {
        int r = hr[t], c = hc[t];
        bool re = (r >= 0 && r < vN && hp[r] == 0);
        if(!re) continue;
        bool ce = (c >= 0 && c < vN && hp[c] == 0);
        uint64_t hh = 0, hx = 0;
        for(int e = 0; e < 9; ++e) { uint64_t b; memcpy(&b, &hv[(size_t)t * 9 + e], 8); hh += b; hx ^= b; }
        if(ce) { ++ci; si += hh; xi ^= hx;
                 if(b_end >= 0) { int s = (t < b_end) ? 0 : (t < f_end) ? 1 : (t < g_end) ? 2 : 3;
                                  src_sum[s] += hh; ++src_cnt[s]; } }
        else
        {
            ++cc; sc += hh; xc ^= hx;
            if(c < 0 || c >= vN) ++col_oob;        // col out-of-range (ABD body dof? ground?)
            else if(hp[c] < 0) ++col_neg1;          // col ungrouped (-1): env0 gripper/static
            else { ++col_mate;                       // col in a DIFFERENT env (1/2/3): TRUE cross-env
                   if(t < mate_min) mate_min = t; if(t > mate_max) mate_max = t; }
        }
    }
    printf("[ksum-env0] INTRA: ntrip=%ld sum=%016llx | CROSS: ntrip=%ld | by-src BARRIER(n=%ld,s=%016llx) FRICTION(n=%ld,s=%016llx) GROUND(n=%ld,s=%016llx) FEM(n=%ld,s=%016llx)\n",
           ci, (unsigned long long)si, cc,
           src_cnt[0], (unsigned long long)src_sum[0], src_cnt[1], (unsigned long long)src_sum[1],
           src_cnt[2], (unsigned long long)src_sum[2], src_cnt[3], (unsigned long long)src_sum[3]);
}

int GIPC::calculateMovingDirection(device_TetraData& TetMesh, int cpNum, int preconditioner_type)
{
    gipc::Timer timer{"solve_linear_system"};
    auto        iter = 0;

    if(getenv("STIFF_HESS_ENV0") && TetMesh.d_point_to_group
       && g_dec_frame == (getenv("STIFF_DUMP_FRAME") ? atoi(getenv("STIFF_DUMP_FRAME")) : -1)
       && g_dec_k == (getenv("STIFF_PROBE_K") ? atoi(getenv("STIFF_PROBE_K")) : 0))
    {
        cudaDeviceSynchronize();
        { extern unsigned long long get_xskip(); printf("[xskip] cross-env pairs skipped so far = %llu\n", get_xskip());
          long Bb = (long)h_cpNum[4]*M12_Off + (long)h_cpNum[3]*M9_Off + (long)h_cpNum[2]*M6_Off;
          long Ff = (long)h_cpNum_last[4]*M12_Off + (long)h_cpNum_last[3]*M9_Off + (long)h_cpNum_last[2]*M6_Off + (long)h_gpNum_last;
          printf("[tri-bounds] BARRIER=[0,%ld) FRICTION=[%ld,%ld) GROUND=[%ld,%ld) FEM=[%ld,end) total=%lld\n",
                 Bb, Bb, Bb+Ff, Bb+Ff, Bb+Ff+(long)h_gpNum, Bb+Ff+(long)h_gpNum, (long long)gipc_global_triplet.global_triplet_offset); }
        // [corrected] mask by d_dof_to_group (the BLOCK index space the triplet row/col live in:
        // ABD blocks first, then FEM vertex blocks), NOT d_point_to_group (per-vertex, no ABD prefix).
        { long Bb = (long)h_cpNum[4]*M12_Off + (long)h_cpNum[3]*M9_Off + (long)h_cpNum[2]*M6_Off;
          long Ff = (long)h_cpNum_last[4]*M12_Off + (long)h_cpNum_last[3]*M9_Off + (long)h_cpNum_last[2]*M6_Off + (long)h_gpNum_last;
          _dbg_hess_env0(gipc_global_triplet.block_values(), gipc_global_triplet.block_row_indices(),
                       gipc_global_triplet.block_col_indices(),
                       (long)gipc_global_triplet.global_triplet_offset, TetMesh.d_dof_to_group, TetMesh.dof_block_count,
                       Bb, Bb+Ff, Bb+Ff+(long)h_gpNum); }
    }

    if(getenv("STIFF_KSUM"))
    {
        cudaDeviceSynchronize();
        _dbg_ksum("fb_in",      TetMesh.fb,          (size_t)vertexNum * sizeof(double3));
        _dbg_ksum("shapegrad_in", TetMesh.shape_grads, (size_t)vertexNum * sizeof(double3));
        // COMMUTATIVE hash of the RAW triplets (block values + row/col), order-independent →
        // tells if the Hessian VALUE-multiset is deterministic (vs just non-det slot order).
        _dbg_ksum_comm("rawHess_comm", gipc_global_triplet.block_values(),
                       (size_t)gipc_global_triplet.global_triplet_offset * 9 * sizeof(double));
        _dbg_ksum_comm("rawRow_comm", gipc_global_triplet.block_row_indices(),
                       (size_t)gipc_global_triplet.global_triplet_offset * sizeof(int));
        printf("[ksum] cpNum=%d Kappa=%.17g toff=%lld\n",
               h_cpNum[0], Kappa, (long long)gipc_global_triplet.global_triplet_offset);
    }

    // [xenv] gradient RHS asymmetry — is fb already env-asymmetric BEFORE the solve?
    // (fb is assembled by computeGradientAndHessian from identical co-located verts.)
    if(getenv("STIFF_XENV") && m_d_p2g) xenvDiff(TetMesh.fb, "fb(grad) pre-solve");

    // [live-prefix PCG] liquid layout: [solids][active nodes][parked slots][particles].
    // Parked slots (btype 1) and particle rows (btype 4) get a zero RHS, their blocks
    // to every other DOF are zeroed (btype passes / chain rule), and their diagonal is
    // the mass block: they stay exactly zero through PCG, so the solve may stop at the
    // last active node. Any other layout keeps the full-length solve.
    {
        gipc::SizeT live = 0;
        if(m_liquid)
        {
            const auto&     c       = abd_fem_count_info;
            const long long fem_off = (long long)c.fem_point_offset;
            const long long v_end   = fem_off + (long long)c.fem_point_num;
            const auto&     L       = *m_liquid;
            if(c.fem_point_offset == c.abd_point_num && L.node_slot_base >= fem_off
               && L.particle_slot_base == L.node_slot_base + L.P.node_pool
               && (long long)L.particle_slot_base + L.n_particles == v_end
               && v_end == (long long)vertexNum && L.h_live_nodes >= 0
               && L.h_live_nodes <= L.P.node_pool)
                live = 3ull * (4ull * (unsigned long long)c.abd_body_num
                               + (unsigned long long)(L.node_slot_base + L.h_live_nodes - fem_off));   // [2b] + private ghost slots
        }
        if(getenv("LIQ_NO_LIVE")) live = 0;   // [2b debug] force the full-length solve
        m_global_linear_system->set_live_dof(live);
    }
    iter = m_global_linear_system->solve_linear_system();

    // [v0.9.5 PR2] Mirror ABD body dq onto pinned FEM vertices' _moveDir so CCD,
    // CFL speed, and line-search superset see their exact linear trajectory.
    {
        static const bool s_no_fempin_superset = [] {
            const char* e = getenv("STIFF_NO_FEMPIN_SUPERSET");
            return e && e[0] && e[0] != '0';
        }();
        if(!s_no_fempin_superset && TetMesh.n_fem_pins > 0 && m_abd_sim_data != nullptr
           && m_d_abd_body_q != nullptr)
        {
            apply_fem_pins_move_dir(
                _moveDir,
                TetMesh.d_fem_pin_fem_vertex,
                TetMesh.d_fem_pin_abd_body_id,
                TetMesh.d_fem_pin_abd_local_pos,
                m_d_abd_body_q,
                m_abd_sim_data->device.body_id_to_dq.data(),
                m_abd_sim_data->body_id_to_boundary_type().data(),
                TetMesh.n_fem_pins);
        }
    }

    // [xenv] search-direction asymmetry — did the SOLVE (SpMV/dot/precond) introduce it?
    if(getenv("STIFF_XENV") && m_d_p2g) xenvDiff(_moveDir, "moveDir post-solve");

    if(getenv("STIFF_KSUM"))
    {
        cudaDeviceSynchronize();
        // merged matrix (converter output, what the spmv used) + the solve result
        _dbg_ksum("matrix_merged", gipc_global_triplet.block_values(),
                  (size_t)gipc_global_triplet.h_unique_key_number * 9 * sizeof(double));
        printf("[ksum] nuniq_merged=%d\n", gipc_global_triplet.h_unique_key_number);
        _dbg_ksum("moveDir_out", _moveDir, (size_t)vertexNum * sizeof(double3));
    }


    if(gipc_write_stats_enabled())
    {
        iter += (int)m_global_linear_system->flush_pending_iters();
        auto& json = gipc::Statistics::instance().at_current_frame();
        json["newton"].back()["pcg"]["iterations"] = iter;
    }
    return iter;
}


bool edgeTriIntersectionQuery(const int*     _bodyId,
                              const int*     _btype,
                              const double3* _vertexes,
                              const uint2*   _edges,
                              const uint3*   _faces,
                              const AABB*    _edge_bvs,
                              const Node*    _edge_nodes,
                              double         dHat,
                              int            number,
                              const int*     _collision_skip_matrix,
                              int            _collision_body_count,
                              const int*     _body_id_to_is_fem)
{
    int numbers = number;
    if(numbers <= 0)
        return false;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;
    int*               _isIntersect;
    CUDA_SAFE_CALL(cudaMalloc((void**)&_isIntersect, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(_isIntersect, 0, sizeof(int)));

    _edgeTriIntersectionQuery<<<blockNum, threadNum>>>(
        _bodyId, _btype, _vertexes, _edges, _faces, _edge_bvs, _edge_nodes, _isIntersect, dHat, numbers,
        _collision_skip_matrix, _collision_body_count, _body_id_to_is_fem);

    int h_isITST;
    cudaMemcpy(&h_isITST, _isIntersect, sizeof(int), cudaMemcpyDeviceToHost);
    CUDA_SAFE_CALL(cudaFree(_isIntersect));
    if(h_isITST < 0)
    {
        return true;
    }
    return false;
}

bool GIPC::checkEdgeTriIntersectionIfAny(device_TetraData& TetMesh)
{
    return edgeTriIntersectionQuery(bvh_e._bodyId,
                                    bvh_e._btype,
                                    TetMesh.vertexes,
                                    bvh_e._edges,
                                    bvh_f._faces,
                                    bvh_e._bvs,
                                    bvh_e._nodes,
                                    dHat,
                                    bvh_f.face_number,
                                    bvh_e._collision_skip_matrix,
                                    bvh_e._collision_body_count,
                                    _body_id_to_is_fem);
}

bool GIPC::checkGroundIntersection()
{
    int numbers = h_gpNum;
    if(numbers <= 0)
        return false;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //

    int* _isIntersect;
    CUDA_SAFE_CALL(cudaMalloc((void**)&_isIntersect, sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(_isIntersect, 0, sizeof(int)));
    _checkGroundIntersection<<<blockNum, threadNum>>>(
        _vertexes, _groundOffset, _groundNormal, _environment_collisionPair, _isIntersect, numbers);

    int h_isITST;
    cudaMemcpy(&h_isITST, _isIntersect, sizeof(int), cudaMemcpyDeviceToHost);
    CUDA_SAFE_CALL(cudaFree(_isIntersect));
    if(h_isITST < 0)
    {
        return true;
    }
    return false;
}

int GIPC::groundTrialStatus(const int* point_to_group, int group_count)
{
    if(m_skip_all_collision || surf_vertexNum == 0 || !m_ground_trial_invalid)
        return 0;
    const bool per_env = point_to_group && m_env_ground_trial_invalid && group_count > 0;
    CUDA_SAFE_CALL(cudaMemsetAsync(m_ground_trial_invalid, 0, sizeof(int)));
    if(per_env)
        CUDA_SAFE_CALL(cudaMemsetAsync(
            m_env_ground_trial_invalid, 0, group_count * sizeof(int)));
    const int threads = 256;
    _markGroundTrialInvalid<<<(surf_vertexNum + threads - 1) / threads, threads>>>(
        _vertexes,
        _surfVerts,
        _groundOffset,
        _groundNormal,
        _point_body_id,
        _ground_skip_body,
        _ground_body_count,
        per_env ? point_to_group : nullptr,
        per_env ? m_env_ground_trial_invalid : nullptr,
        m_ground_trial_invalid,
        group_count,
        surf_vertexNum);
    int status = 0;
    ensureHostMailbox();
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        &m_h_mailbox->scalars_i[0], m_ground_trial_invalid, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    syncHostMailbox();
    status = m_h_mailbox->scalars_i[0];
    return status;
}

void GIPC::halveGroundInvalidEnvAlpha(int group_count)
{
    if(group_count <= 0 || !m_env_alpha || !m_env_ground_trial_invalid)
        return;
    const int threads = 256;
    _halveGroundInvalidEnvAlpha<<<(group_count + threads - 1) / threads, threads>>>(
        m_env_alpha, m_env_ground_trial_invalid, group_count);
}

bool GIPC::isIntersected(device_TetraData& TetMesh)
{
    if(m_skip_all_collision)
        return false;

    // CCD line-search already constrains alpha to a non-intersecting step.
    // The line-search-tail isIntersected() check is a paranoid second pass
    // that re-runs _edgeTriIntersectionQuery (42% of GPU time in case39)
    // for every line-search alpha bisection.  On smooth-contact scenes it
    // never fires (verified across 9/9 paired runs on case39).
    //
    // Default: SKIP the recheck (was opt-in via STIFF_SKIP_CCD_SANITY=1 in
    // dc11e10).  Set GIPC_FORCE_CCD_SANITY=1 to restore the v0.6-and-earlier
    // behavior of running the check.  STIFF_SKIP_CCD_SANITY=0 also restored
    // (back-compat); any other value or unset = skip.
    // [fail-fast][2026-07-08] We tried default-ON: on a plain scene (single FEM
    // bunny dropped on the ground) the edge-tri recheck reports intersections
    // every bisection ("type 0 intersection happened" x260k) and the alpha loop
    // never exits -> hang. The checker is not usable as a default in its current
    // state (false positives / self-intersection sensitivity), which is the real
    // reason it was disabled — document this instead of hiding it. Default stays
    // OFF; GIPC_FORCE_CCD_SANITY=1 opts in for debugging. The ground-collapse
    // invariant is enforced separately by the buildCP d-floor throw.
    static const bool keep_sanity = []{
        const char* v_force = std::getenv("GIPC_FORCE_CCD_SANITY");
        if(v_force && v_force[0] && v_force[0] != '0') return true;
        return false;
    }();
    if(!keep_sanity) return false;

    if(checkGroundIntersection())
    {
        return true;
    }

    if(checkEdgeTriIntersectionIfAny(TetMesh))
    {
        std::cout << "is edge triangle\n";
        return true;
    }
    return false;
}



// [phase-time] lineSearch inner split (per frame): energy evals vs buildBVH+intersect vs buildCP vs step.
static double g_ls_e_ms = 0.0, g_ls_bvh_ms = 0.0, g_ls_cp_ms = 0.0, g_ls_step_ms = 0.0;
// [audit 2026-10-09] per-frame diagnostic counters for verifying the performance audits
// (STIFF_AUDIT_STATS=1; STIFF_LS_SPLIT=1 adds synchronising per-trial timers to the merged
// line search, so never combine it with timing comparisons).
static int       g_aud_ls_trials = 0, g_aud_ls_calls = 0, g_aud_ls_max_trials = 0;
static int       g_aud_ccd_iters = 0, g_aud_ccd_unused = 0, g_aud_ccd_skip_cfl = 0;
static int       g_aud_ccd_deadband = 0, g_aud_ccd_refine = 0, g_aud_k0_exit = 0;
static long long g_aud_pin_pairs_max = 0, g_aud_pairs_max = 0, g_aud_liq_exp_max = 0, g_aud_liq_cpart_max = 0;
static double    g_aud_ls_step_ms = 0.0, g_aud_ls_bvh_ms = 0.0, g_aud_ls_cp_ms = 0.0, g_aud_ls_e_ms = 0.0;
static bool      audit_stats_on() { static const bool on = getenv("STIFF_AUDIT_STATS") != nullptr; return on; }
void reset_bvh_cnt();
void get_bvh_cnt(unsigned long long* out);
void reset_bvh_tail();
unsigned int get_bvh_tail(unsigned int* hist32, unsigned long long* tmax16, unsigned int* recs);
static bool      ls_split_on() { static const bool on = getenv("STIFF_LS_SPLIT") != nullptr; return on; }
// PCG split timers live in the linear-system sources
extern double    g_pcg_build_ms, g_pcg_solve_ms, g_pcg_setup_ms, g_pcg_iter_ms;
extern long long g_pcg_solves;
// [audit] contact pairs that touch an FEM-pinned vertex (BoundaryType 2)
__global__ void _audit_count_pinned_pairs(const int4* pairs, int n, const int* btype, int vnum,
                                          unsigned long long* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int4 p = pairs[i];
    int  a = p.x >= 0 ? p.x : -p.x - 1;
    int  b = p.y >= 0 ? p.y : -p.y - 1;
    bool hit = (a < vnum && btype[a] == 2) || (b < vnum && btype[b] == 2)
               || (p.z >= 0 && p.z < vnum && btype[p.z] == 2)
               || (p.w >= 0 && p.w < vnum && btype[p.w] == 2);
    if(hit) atomicAdd(out, 1ull);
}
// synchronising stopwatch for the merged line-search trial split (STIFF_LS_SPLIT only)
struct _LsSplitTimer {
    bool on; cudaEvent_t a, b; double* acc;
    explicit _LsSplitTimer(double* accum) : on(ls_split_on()), acc(accum)
    { if(on){ cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); } }
    void stop()
    { if(on){ cudaEventRecord(b); cudaEventSynchronize(b); float m=0; cudaEventElapsedTime(&m,a,b);
              *acc += m; cudaEventDestroy(a); cudaEventDestroy(b); on=false; } }
    ~_LsSplitTimer() { stop(); }
};
// gated event-pair stopwatch (STIFF_PHASE_TIME only; events are stream-ordered, no extra syncs —
// callers place it around ops that already end host-synchronous).
struct _LsTimer {
    bool on; cudaEvent_t a, b; double* acc;
    _LsTimer(double* accum) : on(getenv("STIFF_PHASE_TIME") != nullptr), acc(accum)
    { if(on){ cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); } }
    void stop()
    { if(on){ cudaEventRecord(b); cudaEventSynchronize(b); float m=0; cudaEventElapsedTime(&m,a,b);
              *acc += m; cudaEventDestroy(a); cudaEventDestroy(b); on=false; } }
};

// [liquid split step] the completion sub-step is an optional extra move of the liquid: a short backtracking budget, and if the
// energy still does not go down the move is undone (alpha = 0) instead of being accepted with the loud non-descent warning
static int  g_ls_budget_override = 0;
static bool g_ls_reverted        = false;
bool GIPC::lineSearch(device_TetraData& TetMesh, double& alpha, const double& cfl_alpha, bool converged_skip_energy)
{
    bool   stopped       = false;
    g_ls_reverted        = false;
    const char* device_ls_env = getenv("STIFF_DEVICE_LINESEARCH");
    const bool device_ls = !device_ls_env || !device_ls_env[0]
                        || device_ls_env[0] != '0';
    // The preceding CCD/buildFullCP path already joins its auxiliary stream and
    // reads its counts on the host.  All energy work below is ordered on PTDS,
    // so the former full-device wait here was redundant.
    double lastEnergyVal = 0.0;
    if(getenv("LIQ_DEBUG") && m_liquid)
    {   // [liquid debug] who moved since the previous accepted trial? is the DCD list stale?
        static double3* saved = nullptr;
        static int      prints = 0;
        if(!saved) CUDA_SAFE_CALL(cudaMalloc((void**)&saved, vertexNum * sizeof(double3)));
        if(m_liq_dbg_have_saved && prints < 400)
        {
            std::vector<double3> a(vertexNum), b(vertexNum);
            CUDA_SAFE_CALL(cudaMemcpy(a.data(), TetMesh.vertexes, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(b.data(), m_liq_dbg_saved, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
            double dabd = 0, dnode = 0, dpart = 0;
            const int pbase = m_liquid->particle_slot_base, nbase = m_liquid->node_slot_base;
            for(int i = 0; i < (int)vertexNum; ++i)
            {
                double d = fabs(a[i].x - b[i].x) + fabs(a[i].y - b[i].y) + fabs(a[i].z - b[i].z);
                if(i < nbase) dabd = std::max(dabd, d);
                else if(i < pbase) dnode = std::max(dnode, d);
                else dpart = std::max(dpart, d);
            }
            printf("[liq-dbg][ls-start] moved since accept: abd %.3e node %.3e particle %.3e | cp %u\n", dabd, dnode, dpart, h_cpNum[0]);
            ++prints;
        }
        (void)saved;
    }
    bool perenv_try = (m_env_alpha_valid && m_env_alpha && TetMesh.d_point_to_group
                       && TetMesh.h_groups_present
                       && abd_fem_count_info.fem_point_num > 0
                       && getenv("STIFF_PERENV_ALPHA"));
    static const bool s_no_e0_reuse = [] {
        const char* e = std::getenv("STIFF_NO_E0_REUSE");
        return e && e[0] && e[0] != '0';
    }();
    static const bool s_validate_e0_reuse = [] {
        const char* e = std::getenv("STIFF_VALIDATE_E0_REUSE");
        return e && e[0] && e[0] != '0';
    }();
    static const bool s_force_ccd_sanity = [] {
        const char* v = std::getenv("GIPC_FORCE_CCD_SANITY");
        return v && v[0] && v[0] != '0';
    }();
    static const bool s_no_ls_superset = [] {
        const char* v = std::getenv("STIFF_NO_LS_SUPERSET");
        return v && v[0] && v[0] != '0';
    }();
    static const bool s_validate_superset = [] {
        const char* v = std::getenv("STIFF_VALIDATE_SUPERSET");
        return v && v[0] && v[0] != '0';
    }();
    if(converged_skip_energy)
    {
        m_e0_cache_valid = false;
    }
    else if(device_ls && !perenv_try)
    {
        const bool slot_dbg = getenv("LIQ_DEBUG")
            || (getenv("STIFF_LS_SLOTS_FRAME") && g_dec_frame == atoi(getenv("STIFF_LS_SLOTS_FRAME")));
        const bool reuse_e0 = m_e0_cache_valid && !s_no_e0_reuse && !slot_dbg && (m_liquid == nullptr);
        if(reuse_e0 && s_validate_e0_reuse)
        {
            computeEnergy_DeviceOut(TetMesh, m_compatibility_energy);
            double cached_e0 = 0.0, fresh_e0 = 0.0;
            CUDA_SAFE_CALL(cudaMemcpy(&cached_e0, m_line_search_energy + 0, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(&fresh_e0,  m_compatibility_energy,   sizeof(double), cudaMemcpyDeviceToHost));
            if(std::memcmp(&cached_e0, &fresh_e0, sizeof(double)) != 0)
            {
                fprintf(stderr,
                        "[E0-VALIDATE-FAIL] cached=%.17e fresh=%.17e diff=%.3e\n",
                        cached_e0, fresh_e0, std::fabs(cached_e0 - fresh_e0));
                throw std::runtime_error("[line-search] reused E0 differs from fresh computeEnergy_DeviceOut");
            }
        }
        else if(!reuse_e0)
        {
            computeEnergy_DeviceOut(TetMesh, m_line_search_energy + 0);
            if(slot_dbg)
            {   // [liquid debug] keep E0's slot breakdown for the exhaustion report / the per-frame slot probe
                CUDA_SAFE_CALL(cudaMemcpy(m_liq_dbg_e0_slots, m_energy_slots, sizeof(m_liq_dbg_e0_slots), cudaMemcpyDeviceToHost));
                for(int i = 0; i < 5; ++i) m_liq_dbg_e0_cp[i] = h_cpNum[i];
                m_liq_dbg_e0_cp[5] = h_gpNum;
            }
        }
        m_e0_cache_valid = false;
    }
    else if(!device_ls)
    {
        m_e0_cache_valid        = false;
        m_perenv_e0_cache_valid = false;
        lastEnergyVal           = computeEnergy(TetMesh);
    }
    else
    {
        m_e0_cache_valid = false;
    }

    // [multi-env S3] validate per-env energy decomposition (Sum_g E_g(FEM) ==
    // global FEM). Read-only; gated. Run a couple times then it's confirmed.
    if(getenv("STIFF_S3_VALIDATE") && TetMesh.d_point_to_group)
    {
        std::vector<double> eg;
        computeEnergy_perenv(TetMesh, eg);  // prints [S3-energy] when STIFF_PENV_STATS
    }

    double c1m         = 0.0;
    double armijoParam = 0;
    if(armijoParam > 0.0)
    {
        c1m += armijoParam * Energy_Add_Reduction_Algorithm(3, TetMesh);
    }

    static const bool s_no_step_batch_rec = [] {
        const char* e = getenv("STIFF_NO_STEP_BATCH");
        return e && e[0] && e[0] != '0';
    }();
    if(!s_no_step_batch_rec && m_abd_sim_data != nullptr && abd_fem_count_info.abd_body_num > 0)
    {
        const int n_v = (int)vertexNum;
        const int n_b = abd_fem_count_info.abd_body_num;
        const int tot = n_v + n_b;
        const int tn  = 256;
        _record_start_point_fused<<<(tot + tn - 1) / tn, tn, 0, cudaStreamPerThread>>>(
            TetMesh.temp_double3Mem,
            TetMesh.vertexes,
            n_v,
            m_abd_sim_data->device.body_id_to_q_temp.data(),
            m_abd_sim_data->device.body_id_to_q.data(),
            n_b);
    }
    else
    {
        CUDA_SAFE_CALL(cudaMemcpyAsync(TetMesh.temp_double3Mem,
                                       TetMesh.vertexes,
                                       vertexNum * sizeof(double3),
                                       cudaMemcpyDeviceToDevice));
        m_abd_system->copy_q_to_q_temp(*m_abd_sim_data);
    }


    double alpha_SL = alpha;
    const int line_search_budget =
        line_search_max_iter > 0 ? line_search_max_iter : 64;
    // the completion sub-step shortens only the ENERGY backtracking (the ground / intersection loops keep the full budget: they throw when it runs out)
    const int energy_search_budget = g_ls_budget_override > 0 ? g_ls_budget_override : line_search_budget;

    // [multi-env S2/S3] RIGOROUS per-env line search. Step each env by its own
    // CCD-feasible alpha (m_env_alpha, S1-validated safe), then enforce PER-ENV
    // energy DESCENT: any env whose own energy E_g rose halves its alpha_g and
    // re-steps (independent per-env backtracking) — NOT the global-energy heuristic
    // (which can mask one env's increase). Per-env energy is validated exact
    // (Sum_g E_g == global, machine precision). Accept when every env satisfies
    // E_g(alpha_g) <= E_g(0) with no intersection. Falls back to the standard
    // uniform search only if an env can't descend within maxBT halvings. Gated.
    if(perenv_try)   // (perenv_try hoisted to the top — see the lazy lastEnergyVal comment)
    {
        const int NG = TetMesh.h_group_count;
        const int abdN = (int)abd_fem_count_info.abd_body_num;
        const int maxBT = 8;
        // [de-CPU S3] energies + decision fully DEVICE-resident: computeEnergy_perenv_dev fills
        // d_Eg0/d_Eg1 (no 22KB D2H), _s3_decide halves m_env_alpha IN PLACE (the true state; the
        // old host loop operated on the stale h_env_alpha mirror). Host reads ONE int per round —
        // required: it decides whether to re-run the step/rebuild/energy round (host loop control).
        static double* d_Eg0 = nullptr; static double* d_Eg1 = nullptr;
        static int* d_decision_counts = nullptr;
        if(!d_Eg0)
        {
            CUDA_SAFE_CALL(cudaMalloc((void**)&d_Eg0, kEnvAlphaSlots * sizeof(double)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&d_Eg1, kEnvAlphaSlots * sizeof(double)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&d_decision_counts, 2 * sizeof(int)));
        }
        _LsTimer _t0(&g_ls_e_ms);
        const bool reuse_perenv_e0 = m_perenv_e0_cache_valid && !s_no_e0_reuse && (m_liquid == nullptr);
        if(!reuse_perenv_e0)
            computeEnergy_perenv_dev(TetMesh, d_Eg0);   // per-env energy at START (temp) config
        m_perenv_e0_cache_valid = false;
        _t0.stop();
        static const bool s_no_fempin_superset_p = [] {
            const char* e = getenv("STIFF_NO_FEMPIN_SUPERSET");
            return e && e[0] && e[0] != '0';
        }();
        const bool use_perenv_superset = !s_no_ls_superset && !s_force_ccd_sanity
                                      && m_ls_superset_valid && !m_perenv_bvh
                                      && (TetMesh.n_fem_pins == 0 || (!s_no_fempin_superset_p && m_fem_pins_synced))
                                      && !m_liquid;
        bool accepted = false;
        for(int bt = 0; bt <= maxBT; ++bt)
        {
            if(abdN > 0 && TetMesh.d_body_to_group)   // refresh per-body ABD alpha
            {
                if(!m_abd_body_alpha)
                    CUDA_SAFE_CALL(cudaMalloc((void**)&m_abd_body_alpha, abdN * sizeof(double)));
                int tn = 256, bn = (abdN + tn - 1) / tn;
                _gather_abd_body_alpha<<<bn, tn>>>(TetMesh.d_body_to_group, m_env_alpha,
                                                   m_abd_body_alpha, abdN, NG);
            }
            _LsTimer _ts(&g_ls_step_ms);
            m_perenv_apply = true;
            step_forward(TetMesh, alpha, false);   // per-env step from temp
            m_perenv_apply = false;
            _ts.stop();
            _LsTimer _tb(&g_ls_bvh_ms);
            if(!use_perenv_superset)
                buildBVH();
            int ground_trial_status = groundTrialStatus(TetMesh.d_point_to_group, NG);
            if(ground_trial_status != 0)
            {
                _tb.stop();
                if((ground_trial_status & 2) == 0)
                {
                    halveGroundInvalidEnvAlpha(NG);
                    continue;
                }
                break;
            }
            bool _isect = (!use_perenv_superset) ? isIntersected(TetMesh) : false;
            _tb.stop();
            if(_isect)   // CCD-safe alpha should prevent this; safety net
            {
                _s3_halve_all<<<(NG + 255) / 256, 256>>>(m_env_alpha, NG);
                continue;
            }
            _LsTimer _tc(&g_ls_cp_ms);
            if(use_perenv_superset)
                filterCPFromSuperset();
            else
                buildCP();
            _tc.stop();
            // [backport] buildCP() already D2H-syncs h_cpNum/h_gpNum and the energy
            // kernels consume unsorted pairs directly, so the perf branch's
            // sync_cpNum()/sort_collision_pairs_by_type() are unneeded in this path.
            _LsTimer _t1(&g_ls_e_ms);
            computeEnergy_perenv_dev(TetMesh, d_Eg1);   // per-env energy AFTER step
            _t1.stop();
            CUDA_SAFE_CALL(cudaMemsetAsync(d_decision_counts, 0, 2 * sizeof(int)));
            _s3_decide<<<(NG + 255) / 256, 256>>>(
                d_Eg0, d_Eg1, m_env_alpha, d_decision_counts, NG,
                energy_abs_tol, energy_rel_tol);
            int decision_counts[2] = {0, 0};
            CUDA_SAFE_CALL(cudaMemcpy(decision_counts, d_decision_counts,
                                      2 * sizeof(int), cudaMemcpyDeviceToHost));
            int nfail = decision_counts[0];
            if(nfail == 0)
            {
                energy_tolerance_accept_count +=
                    static_cast<uint64_t>(decision_counts[1]);
                accepted = true;
                if(m_liquid == nullptr)
                {
                    std::swap(d_Eg0, d_Eg1);
                    m_perenv_e0_cache_valid = true;
                }
                if(getenv("STIFF_PENV_STATS")) printf("[S3-accept] per-env descent ok (bt=%d)\n", bt);
                break;
            }
            // (m_env_alpha already halved in place on device — no H2D)
            if(getenv("STIFF_PENV_STATS")) printf("[S3-bt] bt=%d halved %d envs\n", bt, nfail);
        }
        if(accepted) return false;   // accepted; collision state already rebuilt
        if(getenv("STIFF_PENV_STATS")) printf("[S3-fallback] per-env descent not reached -> global\n");
        if(device_ls)
        {
            step_forward(TetMesh, 0.0, false);
            buildBVH();
            buildCP();
            computeEnergy_DeviceOut(TetMesh, m_line_search_energy + 0);
        }
        // fall through to standard uniform-alpha line search (re-steps from temp); the Armijo
        // reference lastEnergyVal is the eager entry computeEnergy (bit-exact original semantics).
    }

    static const bool s_no_fempin_superset = [] {
        const char* e = getenv("STIFF_NO_FEMPIN_SUPERSET");
        return e && e[0] && e[0] != '0';
    }();
    static const bool s_no_cand_reuse = [] {
        const char* e = getenv("STIFF_NO_CAND_REUSE");
        return e && e[0] && e[0] != '0';
    }();
    const bool fem_pins_superset_ok =
        (TetMesh.n_fem_pins == 0) || (!s_no_fempin_superset && m_fem_pins_synced);
    bool use_ls_superset = !s_no_ls_superset && !s_force_ccd_sanity
                        && m_ls_superset_valid && !m_perenv_bvh
                        && fem_pins_superset_ok && !m_liquid
                        && !(alpha > m_ls_superset_max_alpha)
                        && (m_ls_superset_count <= 250000);

    auto run_ls_cp = [&]() {
        if(!use_ls_superset)
        {
            buildCP();
            return;
        }
        filterCPFromSuperset();
        if(s_validate_superset)
        {
            const uint32_t sup_cp[5] = {h_cpNum[0], h_cpNum[1], h_cpNum[2], h_cpNum[3], h_cpNum[4]};
            const uint32_t sup_gp    = h_gpNum;
            std::vector<int4> sup_pairs(sup_cp[0]);
            if(sup_cp[0] > 0)
                CUDA_SAFE_CALL(cudaMemcpy(sup_pairs.data(), _collisonPairs,
                                          (size_t)sup_cp[0] * sizeof(int4), cudaMemcpyDeviceToHost));
            buildBVH();
            buildCP();
            if(h_gpNum != sup_gp || h_cpNum[0] != sup_cp[0]
               || h_cpNum[2] != sup_cp[2] || h_cpNum[3] != sup_cp[3] || h_cpNum[4] != sup_cp[4])
            {
                fprintf(stderr,
                        "[superset-validate][FAIL] count mismatch: superset cp=(%u,%u,%u,%u) gp=%u vs full cp=(%u,%u,%u,%u) gp=%u\n",
                        sup_cp[0], sup_cp[2], sup_cp[3], sup_cp[4], sup_gp,
                        h_cpNum[0], h_cpNum[2], h_cpNum[3], h_cpNum[4], h_gpNum);
                throw std::runtime_error("[superset-validate] DCD pair count mismatch against full buildBVH+buildCP");
            }
            if(sup_cp[0] > 0)
            {
                std::vector<int4> full_pairs(h_cpNum[0]);
                CUDA_SAFE_CALL(cudaMemcpy(full_pairs.data(), _collisonPairs,
                                          (size_t)h_cpNum[0] * sizeof(int4), cudaMemcpyDeviceToHost));
                auto cmp4 = [](const int4& a, const int4& b) {
                    if(a.x != b.x) return a.x < b.x;
                    if(a.y != b.y) return a.y < b.y;
                    if(a.z != b.z) return a.z < b.z;
                    return a.w < b.w;
                };
                std::sort(sup_pairs.begin(), sup_pairs.end(), cmp4);
                std::sort(full_pairs.begin(), full_pairs.end(), cmp4);
                for(size_t pi = 0; pi < sup_pairs.size(); ++pi)
                {
                    if(sup_pairs[pi].x != full_pairs[pi].x || sup_pairs[pi].y != full_pairs[pi].y
                       || sup_pairs[pi].z != full_pairs[pi].z || sup_pairs[pi].w != full_pairs[pi].w)
                    {
                        fprintf(stderr,
                                "[superset-validate][FAIL] pair[%zu] mismatch: sup=(%d,%d,%d,%d) vs full=(%d,%d,%d,%d)\n",
                                pi, sup_pairs[pi].x, sup_pairs[pi].y, sup_pairs[pi].z, sup_pairs[pi].w,
                                full_pairs[pi].x, full_pairs[pi].y, full_pairs[pi].z, full_pairs[pi].w);
                        throw std::runtime_error("[superset-validate] DCD pair multiset mismatch against full buildBVH+buildCP");
                    }
                }
            }
            static long long s_val_ok = 0;
            ++s_val_ok;
            if(s_val_ok == 1 || s_val_ok % 200 == 0)
                printf("[superset-validate] %lld line-search DCD filters verified 100%% exact (cp=%u, superset=%u)\n",
                       s_val_ok, sup_cp[0], m_ls_superset_count);
        }
    };

    static const bool s_no_energy_prelaunch = [] {
        const char* e = getenv("STIFF_NO_ENERGY_GRAPH");
        return e && e[0] && e[0] != '0';
    }();
    bool fixed_energy_prelaunched = false;
    auto prelaunch_fixed_energy = [&]() {
        if(!device_ls || s_no_energy_prelaunch || m_liquid != nullptr)
            return;
        if(!m_fixed_energy_stream)
            CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_fixed_energy_stream, cudaStreamNonBlocking));
        if(!m_fixed_energy_start_ev)
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_fixed_energy_start_ev, cudaEventDisableTiming));
        if(!m_fixed_energy_done_ev)
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_fixed_energy_done_ev, cudaEventDisableTiming));
        CUDA_SAFE_CALL(cudaEventRecord(m_fixed_energy_start_ev, cudaStreamPerThread));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_fixed_energy_stream, m_fixed_energy_start_ev, 0));
        if(launchFixedEnergyGraph(TetMesh, m_fixed_energy_stream))
        {
            CUDA_SAFE_CALL(cudaEventRecord(m_fixed_energy_done_ev, m_fixed_energy_stream));
            fixed_energy_prelaunched = true;
        }
    };
    auto drain_prelaunched_fixed = [&]() {
        if(fixed_energy_prelaunched)
        {
            CUDA_SAFE_CALL(cudaStreamWaitEvent(cudaStreamPerThread, m_fixed_energy_done_ev, 0));
            fixed_energy_prelaunched = false;
        }
    };

    int  ground_trial_backtracks  = 0;
    int  ground_trial_status      = 0;
    bool cp_already_built         = false;
    bool trial0_energy_ready      = false;
    int  trial0_energy_decision   = 0;
    bool fused_dcd_needs_snapshot = false;

    auto decide_from_e01 = [&](double e0, double e1, double trial_alpha) -> int {
        const double rhs = e0 + c1m * trial_alpha;
        const double tol = energy_abs_tol + energy_rel_tol * fabs(e0);
        return !std::isfinite(e1) ? 1 : (e1 > rhs + tol ? 1 : (e1 > rhs ? 2 : 0));
    };

    // [v0.9.5 outer-graph] Single-sync fused line-search trial (Trial 0):
    // runs step_forward + reset + (GroundDetect + filterSupersetDCD + markGroundTrial || FixedEnergy)
    // + device-count Barrier/Ground/Friction Energy + combine + D2H pack in ONE cudaGraphLaunch + ONE sync!
    bool ran_fused_t0 = false;
    if(use_ls_superset && device_ls && !perenv_try && !s_force_ccd_sanity
       && !s_validate_superset && !m_perenv_bvh)
    {
        int    gt_st = 0, gd_col = 0;
        double e0 = 0.0, e1 = 0.0;
        if(runFusedLsTrial(TetMesh, alpha, /*check_ground_trial=*/true,
                           /*eval_energy=*/!converged_skip_energy,
                           gt_st, gd_col, e0, e1))
        {
            ran_fused_t0        = true;
            ground_trial_status = gt_st;
            if(gt_st == 0)
            {
                if((int)h_cpNum[0] > MAX_COLLITION_PAIRS_NUM)
                {
                    // Rare pair-buffer overflow: let standard filterCPFromSuperset_core grow & redo.
                    filterCPFromSuperset_core(false, nullptr);
                    cp_already_built         = true;
                    fused_dcd_needs_snapshot = false;
                }
                else
                {
                    if(h_gpNum > 0 && gd_col < 0)
                        throwIfGroundDistanceInvalid();
                    cp_already_built         = true;
                    fused_dcd_needs_snapshot = true;
                    if(!converged_skip_energy)
                    {
                        trial0_energy_decision = decide_from_e01(e0, e1, alpha);
                        trial0_energy_ready    = true;
                    }
                }
            }
        }
    }

    if(!ran_fused_t0)
    {
        { _LsSplitTimer _ts(&g_aud_ls_step_ms); step_forward(TetMesh, alpha, false); }
        if(!converged_skip_energy)
            prelaunch_fixed_energy();

        if(!s_force_ccd_sanity && !s_validate_superset && !m_perenv_bvh)
        {
            // [v0.9.3] Fuse trial-0 buildBVH + buildCP/filterSuperset + groundTrialStatus
            // into ONE single syncHostMailbox() instead of three separate host stalls.
            if(!use_ls_superset)
            {
                { _LsSplitTimer _tb(&g_aud_ls_bvh_ms); buildBVH(); }
                { _LsSplitTimer _tc(&g_aud_ls_cp_ms); buildCP_core(true, &ground_trial_status); }
            }
            else
            {
                { _LsSplitTimer _tc(&g_aud_ls_cp_ms); filterCPFromSuperset_core(true, &ground_trial_status); }
            }
            cp_already_built = (ground_trial_status == 0);
        }
        else
        {
            if(!use_ls_superset)
            { _LsSplitTimer _tb(&g_aud_ls_bvh_ms); buildBVH(); }
            ground_trial_status = groundTrialStatus(nullptr, 0);
        }
    }
    while(ground_trial_status != 0 && ground_trial_backtracks < line_search_budget)
    {
        drain_prelaunched_fixed();
        cp_already_built         = false;
        trial0_energy_ready      = false;
        fused_dcd_needs_snapshot = false;
        alpha *= 0.5;
        ++ground_trial_backtracks;
        { _LsSplitTimer _ts(&g_aud_ls_step_ms); step_forward(TetMesh, alpha, false); }
        if(!use_ls_superset)
        { _LsSplitTimer _tb(&g_aud_ls_bvh_ms); buildBVH(); }
        ground_trial_status = groundTrialStatus(nullptr, 0);
    }
    if(ground_trial_status != 0)
    {
        drain_prelaunched_fixed();
        throw std::runtime_error(
            "[StiffGIPC] ground trial step remained outside the strict barrier "
            "domain after line-search backtracking");
    }

    int numOfIntersect = 0;
    int insectNum      = 0;

    bool checkInterset = true;

    while(checkInterset && isIntersected(TetMesh))
    {
        drain_prelaunched_fixed();
        cp_already_built         = false;
        trial0_energy_ready      = false;
        fused_dcd_needs_snapshot = false;
        if(numOfIntersect >= line_search_budget)
        {
            // After `line_search_budget` halvings the trial state is numerically
            // the start state: the Newton step BEGAN intersecting (IPC feasibility
            // invariant already broken upstream) — no step size can fix that.
            // Fail fast like the ground trial above instead of spinning forever.
            throw std::runtime_error(
                "[StiffGIPC] mesh intersection persists after line-search "
                "backtracking (start state likely already intersecting; IPC "
                "feasibility invariant broken in an earlier step)");
        }
        printf("type 0 intersection happened 0:  %d\n", insectNum);
        insectNum++;
        alpha /= 2.0;
        numOfIntersect++;
        alpha = std::min(cfl_alpha, alpha);
        { _LsSplitTimer _ts(&g_aud_ls_step_ms); step_forward(TetMesh, alpha, false); }
        { _LsSplitTimer _tb(&g_aud_ls_bvh_ms); buildBVH(); }
        //break;
    }

    if(!cp_already_built)
    {
        { _LsSplitTimer _tc(&g_aud_ls_cp_ms); run_ls_cp(); }
        fused_dcd_needs_snapshot = false;
    }

    // [v0.9.5 PR6] Converged trial that ends the Newton loop (libuipc advance_ipc.cu:688-708):
    // ground & intersection feasibility and DCD active set are already verified above;
    // accept without evaluating energy to avoid spurious FP-noise backtracking on tiny dx.
    if(converged_skip_energy)
    {
        if(fused_dcd_needs_snapshot)
            snapshotDcdCcdPairs();
        m_e0_cache_valid = false;
        return false;
    }

    double testingE = 0.0;

    auto evaluate_trial_energy = [&](double trial_alpha) {
        if(device_ls)
        {
            const bool used_prelaunch = fixed_energy_prelaunched;
            fixed_energy_prelaunched  = false;
            computeEnergy_DeviceOut(TetMesh, m_line_search_energy + 1, used_prelaunch);
            ensureHostMailbox();
            CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->scalars_d,
                                           m_line_search_energy,
                                           2 * sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           cudaStreamPerThread));
            syncHostMailbox();
            const double e0  = m_h_mailbox->scalars_d[0];
            const double e1  = m_h_mailbox->scalars_d[1];
            const int decision = decide_from_e01(e0, e1, trial_alpha);
            if(getenv("STIFF_DEVICE_LINESEARCH_VALIDATE"))
            {
                _global_ls_decide<<<1, 1>>>(m_line_search_energy + 0,
                                            m_line_search_energy + 1,
                                            c1m,
                                            trial_alpha,
                                            energy_abs_tol,
                                            energy_rel_tol,
                                            m_line_search_decision);
                int dev_decision = 0;
                CUDA_SAFE_CALL(cudaMemcpy(&dev_decision,
                                          m_line_search_decision,
                                          sizeof(int),
                                          cudaMemcpyDeviceToHost));
                if(dev_decision != decision)
                    throw std::runtime_error(
                        "[line-search] device and host decisions differ");
                static bool first_match = true;
                if(first_match)
                {
                    printf("[line-search-device-validate] first decision matched (%d)\n",
                           decision);
                    first_match = false;
                }
            }
            return decision;
        }

        testingE = computeEnergy(TetMesh);
        const double rhs = lastEnergyVal + c1m * trial_alpha;
        const double tol = energy_abs_tol + energy_rel_tol * fabs(lastEnergyVal);
        // [NaN-quarantine gap fix] see _global_ls_decide: NaN must read as
        // "not a descent" (backtrack), never as silent acceptance.
        if(!std::isfinite(testingE))
            return 1;
        return testingE > rhs + tol ? 1 : (testingE > rhs ? 2 : 0);
    };
    int energy_decision = 0;
    if(trial0_energy_ready)
        energy_decision = trial0_energy_decision;
    else
    { _LsSplitTimer _te(&g_aud_ls_e_ms); energy_decision = evaluate_trial_energy(alpha); }

    // [liquid debug] energy slots of the start state and the first trial
    static const bool liq_ls_dbg = getenv("LIQ_DEBUG") != nullptr;
    static int        liq_ls_prints = 0;
    if(liq_ls_dbg && energy_decision == 1 && liq_ls_prints < 6)
    {
        double sl[kEnergySlotCount] = {}, e01[2] = {};
        CUDA_SAFE_CALL(cudaMemcpy(sl, m_energy_slots, sizeof(sl), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(e01, m_line_search_energy, sizeof(e01), cudaMemcpyDeviceToHost));
        printf("[liq-dbg][ls] alpha %.3g E0 %.12e E1 %.12e dE %.3e | trial slots kin %.3e voxel(x dt2) %.3e barrier %.3e ground(x k) %.3e fric %.3e gfric %.3e cp %u gp %u\n",
               alpha, e01[0], e01[1], e01[1] - e01[0], sl[0], sl[15] * IPC_dt * IPC_dt, sl[5], sl[6] * Kappa, sl[7], sl[8], h_cpNum[0], (unsigned)h_gpNum);
        ++liq_ls_prints;
    }

    // [ls-slots probe] STIFF_LS_SLOTS_FRAME=N: for frame N, print which energy slots rise on the first trial
    // (E0 vs E1 per slot) whenever the full step is rejected -- identifies the term that forces backtracking.
    if(energy_decision == 1 && getenv("STIFF_LS_SLOTS_FRAME") && g_dec_frame == atoi(getenv("STIFF_LS_SLOTS_FRAME")))
    {
        double sl[kEnergySlotCount] = {}, e01[2] = {};
        CUDA_SAFE_CALL(cudaMemcpy(sl, m_energy_slots, sizeof(sl), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(e01, m_line_search_energy, sizeof(e01), cudaMemcpyDeviceToHost));
        printf("[ls-slots] alpha %.4g E0 %.12e E1 %.12e dE %.4e | slot E0 -> E1 (d):", alpha, e01[0], e01[1], e01[1] - e01[0]);
        for(int i = 0; i < kEnergySlotCount; ++i)
            if(m_liq_dbg_e0_slots[i] != 0.0 || sl[i] != 0.0)
                printf(" [%d] %.6e->%.6e (%+.3e)", i, m_liq_dbg_e0_slots[i], sl[i], sl[i] - m_liq_dbg_e0_slots[i]);
        printf(" | Kappa %.4e dt %.3g\n", Kappa, IPC_dt);
    }
    int    numOfLineSearch = 0;
    double LFStepSize      = alpha;

    std::cout.precision(18);
    // A larger configurable budget prevents the former hard-coded eight-step
    // limit from silently accepting a non-descent step in difficult contact.
    // Exhaustion remains loud because the current engine policy accepts the
    // final candidate so callers can decide whether to abort the simulation.
    // [v0.9.3] Lazy superset-on-first-backtrack: when CFL/deadband skipped CCD
    // (m_ls_superset_valid == false) and trial 0 fails energy descent, build the
    // swept superset ONCE over [start, start + alpha*dir] so subsequent halvings
    // filter in ~5 us instead of rebuilding the full BVH 20-64 times (E09: 478 BVHs -> ~20!).
    if(energy_decision == 1 && !use_ls_superset && !s_no_ls_superset && !s_force_ccd_sanity
       && !m_perenv_bvh && fem_pins_superset_ok && !m_liquid && !m_skip_all_collision
       && !m_ls_superset_valid && alpha > 0.0)
    {
        const double cand_skin     = (!s_no_cand_reuse) ? (0.25 * sqrt(dHat)) : 0.0;
        const double superset_gapl = (sqrt(dHat) + cand_skin) * (1.0 + 1e-7) + 1e-12;
        step_forward(TetMesh, 0.0, false);
        buildBVH_FULLCCD(alpha, nullptr);
        buildFullCP(alpha, nullptr, superset_gapl);
        snapshotCcdSuperset(alpha, cand_skin);
        if(m_ls_superset_count <= 250000)
            use_ls_superset = true;
    }
    while(energy_decision == 1 && numOfLineSearch < energy_search_budget)
    {
        //std::cout << "[" << numOfLineSearch << "]   testE:    " << testingE
        //          << "      lastEnergyVal:        " << lastEnergyVal << std::endl;
        alpha /= 2.0;
        ++numOfLineSearch;

        bool ran_fused_bt = false;
        if(use_ls_superset && device_ls && !perenv_try && !s_force_ccd_sanity
           && !s_validate_superset && !m_perenv_bvh)
        {
            int    gt_st = 0, gd_col = 0;
            double e0 = 0.0, e1 = 0.0;
            if(runFusedLsTrial(TetMesh, alpha, /*check_ground_trial=*/false,
                               /*eval_energy=*/true, gt_st, gd_col, e0, e1))
            {
                ran_fused_bt = true;
                if((int)h_cpNum[0] > MAX_COLLITION_PAIRS_NUM)
                {
                    filterCPFromSuperset_core(false, nullptr);
                    fused_dcd_needs_snapshot = false;
                    { _LsSplitTimer _te(&g_aud_ls_e_ms); energy_decision = evaluate_trial_energy(alpha); }
                }
                else
                {
                    if(h_gpNum > 0 && gd_col < 0)
                        throwIfGroundDistanceInvalid();
                    fused_dcd_needs_snapshot = true;
                    energy_decision          = decide_from_e01(e0, e1, alpha);
                }
            }
        }
        if(!ran_fused_bt)
        {
            { _LsSplitTimer _ts(&g_aud_ls_step_ms); step_forward(TetMesh, alpha, false); }
            prelaunch_fixed_energy();
            if(!use_ls_superset)
            { _LsSplitTimer _tb(&g_aud_ls_bvh_ms); buildBVH(); }
            { _LsSplitTimer _tc(&g_aud_ls_cp_ms); run_ls_cp(); }
            fused_dcd_needs_snapshot = false;
            { _LsSplitTimer _te(&g_aud_ls_e_ms); energy_decision = evaluate_trial_energy(alpha); }
        }
    }
    bool line_search_exhausted = energy_decision == 1;
    if(line_search_exhausted && g_ls_budget_override > 0)
    {   // completion sub-step that does not lower the energy: undo it
        alpha = 0.0;
        step_forward(TetMesh, 0.0, false);
        if(!use_ls_superset) buildBVH();
        run_ls_cp();
        fused_dcd_needs_snapshot = false;
        g_ls_reverted         = true;
        line_search_exhausted = false;
    }
    if(audit_stats_on())
    {
        const int trials = 1 + ground_trial_backtracks + numOfIntersect + numOfLineSearch;
        g_aud_ls_trials += trials;
        g_aud_ls_calls += 1;
        g_aud_ls_max_trials = std::max(g_aud_ls_max_trials, trials);
    }
    if(getenv("LIQ_DEBUG") && m_liquid)
    {   // [liquid debug] snapshot of the state whose pair list will be reused next iteration
        if(!m_liq_dbg_saved) CUDA_SAFE_CALL(cudaMalloc((void**)&m_liq_dbg_saved, vertexNum * sizeof(double3)));
        CUDA_SAFE_CALL(cudaMemcpy(m_liq_dbg_saved, TetMesh.vertexes, vertexNum * sizeof(double3), cudaMemcpyDeviceToDevice));
        m_liq_dbg_have_saved = true;
    }
    if(energy_decision == 2)
        ++energy_tolerance_accept_count;
    if(line_search_exhausted && getenv("LIQ_FD_ON_EXHAUST"))
        g_liq_fd_after_exhaust = true;
    if(line_search_exhausted)
    {
        if(device_ls)
        {
            double h_energy[2] = {0.0, 0.0};
            CUDA_SAFE_CALL(cudaMemcpy(h_energy,
                                      m_line_search_energy,
                                      2 * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            lastEnergyVal = h_energy[0];
            testingE      = h_energy[1];
        }
        // [T1] Monotonicity NOT achieved within budget: the accepted step raises
        // the incremental potential. Loud and unconditional — a silent
        // non-descent step corrupts contact state downstream.
        if(getenv("LIQ_DEBUG"))
        {   // [liquid debug] slot breakdown: E0 (start) vs the last trial (alpha ~ 0, same positions)
            static int n_rep = 0;
            if(n_rep++ < 8)
            {
                double sl[kEnergySlotCount] = {};
                CUDA_SAFE_CALL(cudaMemcpy(sl, m_energy_slots, sizeof(sl), cudaMemcpyDeviceToHost));
                printf("[liq-dbg][exhaust] slot: E0 / last-trial  cp E0 [%u pt %u pe %u pp %u gp %u] vs now [%u pt %u pe %u pp %u gp %u]\n",
                       m_liq_dbg_e0_cp[0], m_liq_dbg_e0_cp[4], m_liq_dbg_e0_cp[3], m_liq_dbg_e0_cp[2], m_liq_dbg_e0_cp[5],
                       h_cpNum[0], h_cpNum[4], h_cpNum[3], h_cpNum[2], (unsigned)h_gpNum);
                for(int i = 0; i < kEnergySlotCount; ++i)
                    if(m_liq_dbg_e0_slots[i] != 0.0 || sl[i] != 0.0)
                        printf("   slot %2d  %.9e  /  %.9e\n", i, m_liq_dbg_e0_slots[i], sl[i]);
                // determinism probe: positions vs line-search start, then rebuild + recount twice
                std::vector<double3> hv(vertexNum), htmp(vertexNum);
                CUDA_SAFE_CALL(cudaMemcpy(hv.data(), TetMesh.vertexes, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(htmp.data(), TetMesh.temp_double3Mem, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                double dmax = 0.0;
                for(int i = 0; i < (int)vertexNum; ++i)
                    dmax = std::max(dmax, fabs(hv[i].x - htmp[i].x) + fabs(hv[i].y - htmp[i].y) + fabs(hv[i].z - htmp[i].z));
                printf("   max|x - x_start| = %.3e\n", dmax);
                for(int rep = 0; rep < 2; ++rep)
                {
                    buildBVH();
                    buildCP();
                    computeEnergy_DeviceOut(TetMesh, m_compatibility_energy);
                    double sl2[kEnergySlotCount] = {};
                    CUDA_SAFE_CALL(cudaMemcpy(sl2, m_energy_slots, sizeof(sl2), cudaMemcpyDeviceToHost));
                    printf("   rebuild #%d: cp %u (pt %u pe %u pp %u) gp %u  barrier %.9e\n", rep, h_cpNum[0], h_cpNum[4], h_cpNum[3], h_cpNum[2], (unsigned)h_gpNum, sl2[5]);
                }
            }
        }
        fprintf(stderr,
                "[line-search][WARN] budget exhausted (%d halvings, alpha=%.3e): "
                "energy did NOT decrease (E=%.9e > E0=%.9e). Step accepted anyway "
                "-- POTENTIAL SOLVER ERROR: expect contact drift / collapsed "
                "barrier distances / iteration blow-up in later frames. Raise "
                "Config.line_search_max_iter, reduce dt, or soften the drive.\n",
                numOfLineSearch, alpha, testingE, lastEnergyVal);
    }


    bool tail_recomputed_cs = false;
    if(alpha < LFStepSize)
    {
        bool needRecomputeCS = false;
        while(checkInterset && isIntersected(TetMesh))
        {
            if(numOfIntersect >= line_search_budget)
            {
                throw std::runtime_error(
                    "[StiffGIPC] mesh intersection persists after energy "
                    "line-search backtracking (start state likely already "
                    "intersecting; IPC feasibility invariant broken in an "
                    "earlier step)");
            }
            printf("type 1 intersection happened 1:  %d\n", insectNum);
            insectNum++;
            alpha /= 2.0;
            numOfIntersect++;
            alpha = std::min(cfl_alpha, alpha);

            step_forward(TetMesh, alpha, false);
            buildBVH();
            needRecomputeCS = true;
        }
        if(needRecomputeCS)
        {
            buildCP();
            tail_recomputed_cs = true;
        }
    }

    if(fused_dcd_needs_snapshot && !tail_recomputed_cs)
        snapshotDcdCcdPairs();

    if(g_ls_reverted || tail_recomputed_cs)
        invalidateLsSuperset();

    if(device_ls && !perenv_try && !g_ls_reverted && !tail_recomputed_cs && (m_liquid == nullptr))
    {
        CUDA_SAFE_CALL(cudaMemcpyAsync(m_line_search_energy + 0,
                                       m_line_search_energy + 1,
                                       sizeof(double),
                                       cudaMemcpyDeviceToDevice));
        m_e0_cache_valid = true;
    }
    else
    {
        m_e0_cache_valid        = false;
        m_perenv_e0_cache_valid = false;
    }

    return stopped;
}


void GIPC::postLineSearch(device_TetraData& TetMesh, double alpha)
{
    if(Kappa == 0.0)
    {
        initKappa(TetMesh);
        m_e0_cache_valid        = false;
        m_perenv_e0_cache_valid = false;
    }
    else
    {
        // Close-contact in-frame Kappa doubling is inactive when h_close_gpNum == 0
        // and h_close_cpNum == 0 (computeCloseGroundVal/computeSelfCloseVal do not
        // populate host counts); skip the dead memsets/kernels unless active.
        if(h_close_gpNum == 0 && h_close_cpNum == 0)
            return;

        if(m_pergroup_kappa && m_kappa_group && m_d_close_grp)
        {
            int NG = m_active_group_count;
            CUDA_SAFE_CALL(cudaMemsetAsync(m_d_close_grp, 0, NG * sizeof(int)));
            (void)checkCloseGroundVal();
            (void)checkSelfCloseVal();
            double kappaMax = 1e300;
            upperBoundKappa(kappaMax);
            static double* d_maxK = nullptr;
            if(!d_maxK) CUDA_SAFE_CALL(cudaMalloc(&d_maxK, sizeof(double)));
            CUDA_SAFE_CALL(cudaMemcpy(d_maxK, &Kappa, sizeof(double), cudaMemcpyHostToDevice));
            {
                int bs = 256;
                const double* frozen_alpha =
                    (getenv("STIFF_DECOUPLE_THRESH") && m_env_alpha_valid)
                        ? m_env_alpha
                        : nullptr;
                _per_group_kappa_double<<<(NG + bs - 1) / bs, bs>>>(
                    m_kappa_group, m_d_close_grp, frozen_alpha, NG, kappaMax, d_maxK);
            }
            CUDA_SAFE_CALL(cudaMemcpy(&Kappa, d_maxK, sizeof(double), cudaMemcpyDeviceToHost));
            m_e0_cache_valid        = false;
            m_perenv_e0_cache_valid = false;
            tempFree_closeConstraint();
            tempMalloc_closeConstraint();
            CUDA_SAFE_CALL(cudaMemsetAsync(_close_cpNum, 0, sizeof(uint32_t)));
            CUDA_SAFE_CALL(cudaMemsetAsync(_close_gpNum, 0, sizeof(uint32_t)));
            computeCloseGroundVal();
            computeSelfCloseVal();
            return;
        }

        bool updateKappa = checkCloseGroundVal();
        if(!updateKappa)
        {
            updateKappa = checkSelfCloseVal();
        }
        if(updateKappa)
        {
            Kappa *= 2.0;
            upperBoundKappa(Kappa);
            m_e0_cache_valid        = false;
            m_perenv_e0_cache_valid = false;
        }
        tempFree_closeConstraint();
        tempMalloc_closeConstraint();
        CUDA_SAFE_CALL(cudaMemsetAsync(_close_cpNum, 0, sizeof(uint32_t)));
        CUDA_SAFE_CALL(cudaMemsetAsync(_close_gpNum, 0, sizeof(uint32_t)));

        computeCloseGroundVal();

        computeSelfCloseVal();
    }
}

void GIPC::tempMalloc_closeConstraint()
{
    // [0be8da3-port, grow-only] buffers persist across sub-iterations/frames;
    // (re)allocate only on growth. Kernels touch [0, h_gpNum)/[0, h_cpNum[0]).
    if((size_t)h_gpNum > m_close_gp_cap)
    {
        if(_closeConstraintID)
        {
            CUDA_SAFE_CALL(cudaFree(_closeConstraintID));
            CUDA_SAFE_CALL(cudaFree(_closeConstraintVal));
        }
        size_t n = (size_t)h_gpNum + h_gpNum / 4;
        CUDA_SAFE_CALL(cudaMalloc((void**)&_closeConstraintID, n * sizeof(uint32_t)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_closeConstraintVal, n * sizeof(double)));
        m_close_gp_cap = n;
    }
    if((size_t)h_cpNum[0] > m_close_cp_cap)
    {
        if(_closeMConstraintID)
        {
            CUDA_SAFE_CALL(cudaFree(_closeMConstraintID));
            CUDA_SAFE_CALL(cudaFree(_closeMConstraintVal));
        }
        size_t n = (size_t)h_cpNum[0] + h_cpNum[0] / 4;
        CUDA_SAFE_CALL(cudaMalloc((void**)&_closeMConstraintID, n * sizeof(int4)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_closeMConstraintVal, n * sizeof(double)));
        m_close_cp_cap = n;
    }
}

void GIPC::tempFree_closeConstraint()
{
    // [0be8da3-port] no-op — buffers persist; freed in FREE_DEVICE_MEM.
}

void GIPC::ensure_frictionBuffers()
{
    // [0be8da3-port, grow-only] replaces the per-frame/per-sub-iter free+malloc
    // of the 7 friction lastH buffers. distCoord's live range [0, h_cpNum[0])
    // is re-zeroed on EVERY call (a fresh cudaMalloc'd buffer was memset the
    // same way), keeping the [4.3] frame-0 lag fix value-identical.
    if((size_t)h_cpNum[0] > m_fric_cp_cap)
    {
        if(lambda_lastH_scalar)
        {
            CUDA_SAFE_CALL(cudaFree(lambda_lastH_scalar));
            CUDA_SAFE_CALL(cudaFree(distCoord));
            CUDA_SAFE_CALL(cudaFree(tanBasis));
            CUDA_SAFE_CALL(cudaFree(_collisonPairs_lastH));
            CUDA_SAFE_CALL(cudaFree(_MatIndex_last));
        }
        size_t n = (size_t)h_cpNum[0] + h_cpNum[0] / 4;
        CUDA_SAFE_CALL(cudaMalloc((void**)&lambda_lastH_scalar, n * sizeof(double)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&distCoord, n * sizeof(double2)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&tanBasis, n * sizeof(__GEIGEN__::Matrix3x2d)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_collisonPairs_lastH, n * sizeof(int4)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_MatIndex_last, n * sizeof(int)));
        m_fric_cp_cap = n;
    }
    if((size_t)h_gpNum > m_fric_gd_cap)
    {
        if(lambda_lastH_scalar_gd)
        {
            CUDA_SAFE_CALL(cudaFree(lambda_lastH_scalar_gd));
            CUDA_SAFE_CALL(cudaFree(_collisonPairs_lastH_gd));
        }
        size_t n = (size_t)h_gpNum + h_gpNum / 4;
        CUDA_SAFE_CALL(cudaMalloc((void**)&lambda_lastH_scalar_gd, n * sizeof(double)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&_collisonPairs_lastH_gd, n * sizeof(uint32_t)));
        m_fric_gd_cap = n;
    }
    if(h_cpNum[0])
        CUDA_SAFE_CALL(cudaMemsetAsync(distCoord, 0, h_cpNum[0] * sizeof(double2)));  // [4.3] frame-0 lag uninit
}
double maxCOllisionPairNum = 0;
double totalCollisionPairs = 0;
double total_Cg_count      = 0;
double timemakePd          = 0;
#include <vector>
#include <fstream>
std::vector<int> iterV;

// [phase-time] time3 sub-split (per frame): S1 per-env-alpha block vs lineSearch proper.
static double g_t3_s1_ms = 0.0, g_t3_ls_ms = 0.0;

int              GIPC::solve_subIP(device_TetraData& TetMesh,
                      double&           time0,
                      double&           time1,
                      double&           time2,
                      double&           time3,
                      double&           time4)
{
    const bool write_stats = gipc_write_stats_enabled();
    if(g_gipc_log_level >= 1)
        std::cout << "solve_subIP >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>"
                  << std::endl;

    if(write_stats)
        gipc::Statistics::instance().at_current_frame()["newton"] = gipc::Json::array();
    g_t3_s1_ms = 0.0; g_t3_ls_ms = 0.0;   // [phase-time] time3 sub-split, per frame
    g_ls_e_ms = 0.0; g_ls_bvh_ms = 0.0; g_ls_cp_ms = 0.0; g_ls_step_ms = 0.0;
    g_aud_ls_trials = g_aud_ls_calls = g_aud_ls_max_trials = 0;
    g_aud_ccd_iters = g_aud_ccd_unused = g_aud_ccd_skip_cfl = g_aud_ccd_deadband = g_aud_ccd_refine = 0;
    g_aud_k0_exit = 0; g_aud_pin_pairs_max = 0; g_aud_pairs_max = 0; g_aud_liq_exp_max = 0; g_aud_liq_cpart_max = 0;
    g_aud_ls_step_ms = g_aud_ls_bvh_ms = g_aud_ls_cp_ms = g_aud_ls_e_ms = 0.0;
    g_pcg_build_ms = g_pcg_solve_ms = g_pcg_setup_ms = g_pcg_iter_ms = 0.0; g_pcg_solves = 0;
    static const bool s_no_cand_reuse_frame = [] {
        const char* e = getenv("STIFF_NO_CAND_REUSE");
        return e && e[0] && e[0] != '0';
    }();
    if(s_no_cand_reuse_frame || m_liquid != nullptr || m_perenv_bvh)
        invalidateLsSuperset();
    m_e0_cache_valid        = false;
    m_perenv_e0_cache_valid = false;
    const int active_group_count = TetMesh.h_group_count;
    m_active_group_count = active_group_count;
    // [env-det] capture p2g at entry so the canon env-local-id tiebreak (g_vloc) is built BEFORE the
    // first buildCP of this frame (buildCP runs before computeGradientAndHessian sets m_d_p2g).
    if(getenv("STIFF_EE_CANON") && TetMesh.d_point_to_group) m_d_p2g = TetMesh.d_point_to_group;

    int iterCap = newton_iter_cap, k = 0;
    double semi_beta = 1.0;
    // [per-env productization] reset per-env telemetry for this solve
    m_env_frozen_iter.assign(kEnvAlphaSlots, -1);
    m_env_status.assign(kEnvAlphaSlots, 0);
    const bool use_dev_telem = (active_group_count > 0 && TetMesh.h_groups_present
                                && getenv("STIFF_PERENV_ALPHA")
                                && (env_newton_iter_cap > 0
                                    || (getenv("STIFF_PERENV_TELEM")
                                        && getenv("STIFF_PERENV_TELEM")[0] != '0')));
    if(use_dev_telem)
    {
        if(!m_d_env_frozen_iter)
            CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_env_frozen_iter, kEnvAlphaSlots * sizeof(int)));
        if(!m_d_env_status)
            CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_env_status, kEnvAlphaSlots * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemsetAsync(m_d_env_frozen_iter, 0xFF, active_group_count * sizeof(int), 0));
        CUDA_SAFE_CALL(cudaMemsetAsync(m_d_env_status, 0, active_group_count * sizeof(int), 0));
    }
    // [semi-implicit per-env] beta_g for the decoupled/host path: each env
    // accumulates its OWN line-search progress (candidate alpha_g from S1)
    // and exits by freezing ITSELF — the per-env analogue of Alg.1 that the
    // global beta cannot provide without re-coupling the batch.
    std::vector<double> semi_beta_env(kEnvAlphaSlots, 1.0);
    // [drive-substep] uipc-style animation substepping for joint driving: with
    // STIFF_DRIVE_SUBSTEP=S (>1), the per-frame driving target ramps linearly
    // over the first S Newton iterations (ratio=(k+1)/S) instead of dumping the
    // whole frame's driving energy into iteration 0 — that lump budget is what
    // the global monotone line search can "spend" on flipping a light resting
    // body (the kick). Convergence exits are suppressed until the ramp
    // completes (uipc: animation_reach_target).
    static const int s_drive_substep =
        getenv("STIFF_DRIVE_SUBSTEP") ? atoi(getenv("STIFF_DRIVE_SUBSTEP")) : 0;
    const bool drive_substep_on = s_drive_substep > 1 && m_drive_substep_mesh;
    double     drive_ratio      = drive_substep_on ? 0.0 : 1.0;

    CUDA_SAFE_CALL(cudaMemsetAsync(_moveDir, 0, vertexNum * sizeof(double3)));
    double totalTimeStep = 0;

    // [multi-env S4] inject per-env mask into the linear system: solve_linear_system
    // zeros masked envs' RHS, spmv skips their triplets. Reset all-active at frame
    // start (detection updates m_env_active each iter); cleared after the loop.
    const bool s4_mask_on = (m_env_active && TetMesh.d_dof_to_group
                             && TetMesh.d_point_to_group
                             && TetMesh.h_groups_present
                             && (getenv("STIFF_PERENV_MASK") || getenv("STIFF_PERENV_MASK_DEV")));
    // [S4-dev] device-derived mask (from m_env_alpha, zero D2H). Requires the per-env alpha
    // machinery (m_env_alpha filled by the S1 line-search block each iter).
    const bool s4_dev_mask = s4_mask_on && m_env_alpha && getenv("STIFF_PERENV_MASK_DEV")
                             && getenv("STIFF_PERENV_ALPHA");
    if(s4_mask_on)
    {
        std::fill_n(h_env_active.begin(), active_group_count, 1);
        CUDA_SAFE_CALL(cudaMemcpy(m_env_active, h_env_active.data(),
                                  active_group_count * sizeof(int), cudaMemcpyHostToDevice));
        m_global_linear_system->set_env_mask(
            m_env_active, TetMesh.d_dof_to_group, active_group_count);
    }
    // [multi-env P3] register the DOF→group map for the SEGMENTED block-diagonal PCG even when
    // masking is off (the PCG reads m_s4_dof_to_group/m_s4_ng). active=nullptr ⇒ no RHS masking.
    else if(getenv("STIFF_SEGMENTED_PCG") && TetMesh.d_dof_to_group
            && TetMesh.d_point_to_group && TetMesh.h_groups_present)
        m_global_linear_system->set_env_mask(
            nullptr, TetMesh.d_dof_to_group, active_group_count);
    else
        m_global_linear_system->set_env_mask(nullptr, nullptr, 0);

    int& s_dec_frame = g_dec_frame;   // [decouple probe] per-solve_subIP-call counter (~frame)
    s_dec_frame++;

    // [decouple] per-env convergence latch for the loop-exit override. The global gradVanish can
    // fire while a per-env env is still UNDER-converged (its mates converged fast → loop ends → that
    // env is cut off at a batch-dependent iter → drift). When DECOUPLE_THRESH, the loop exits only
    // once ALL present envs are per-env frozen (each reached ITS OWN convergence), so an env's final
    // state is independent of the mates / loop length. Updated at the end of S1 Phase B each iter.
    bool all_env_frozen = false;
    // Merged/global Newton convergence must be evaluated on the direction
    // solved at the CURRENT state. The legacy placement checked the previous
    // iteration's direction before the PCG solve, so a newly converged tiny
    // direction still entered line search and could spend 64 halvings fighting
    // energy-reduction roundoff. Per-env modes retain their existing freeze
    // pipeline for now and will be handled separately.
    const bool current_global_exit = (getenv("STIFF_DECOUPLE_THRESH") == nullptr);
    // Seven per-iteration events are diagnostic-only. Production must not
    // create/destroy them or force a device-wide synchronization.
    const bool phase_time = (getenv("STIFF_PHASE_TIME") != nullptr);

    // STIFF_EXIT_BETA=<b> (2026-11-13, default off): the Newton loop may stop on a small direction only once the FIRST direction of the
    // step has been applied to at least (1 - b): beta = prod_k (1 - alpha_k) <= b. A step whose line search was cut short by the CCD
    // (alpha ~ 0.1 when liquid particles sit on a wall) otherwise leaves 90 % of the inertial motion unapplied, and a loose tolerance
    // (fast mode: the liquid's exit threshold is larger than g dt^2) accepts that as converged -- free water then falls at alpha g dt / (1 - alpha)
    // instead of accelerating. At most STIFF_EXIT_BETA_CAP (default 8) iterations are forced by this rule per step.
    static const double s_exit_beta     = getenv("STIFF_EXIT_BETA") ? atof(getenv("STIFF_EXIT_BETA")) : -1.0;
    static const int    s_exit_beta_cap = getenv("STIFF_EXIT_BETA_CAP") ? atoi(getenv("STIFF_EXIT_BETA_CAP")) : 8;
    double exit_beta = 1.0;
    int    exit_beta_forced = 0;
    // LIQ_SPLIT_STEP=<m> (2026-11-13, default 0 = off): when the line search of a Newton iteration is cut short (alpha < LIQ_SPLIT_ALPHA,
    // default 0.75) the liquid takes the rest of ITS direction in a second sub-step with every solid held where the first sub-step left it:
    // same direction rows for the grid nodes x (1 - alpha), zero for the solids, own CCD and energy line search (no assembly, no linear solve).
    // The global step size is set by the tightest contact in the whole scene -- with a gripper squeezing a bottle that is a solid-solid pair
    // at a micrometre gap (alpha 0.06-0.15 every step) -- and one scalar then also holds back water that touches nothing.
    // 1 = after the first Newton iteration of a step only (the one that carries the inertial motion), 2 = after every iteration.
    static const int    s_liq_split       = getenv("LIQ_SPLIT_STEP") ? atoi(getenv("LIQ_SPLIT_STEP")) : 0;
    static const double s_liq_split_alpha = getenv("LIQ_SPLIT_ALPHA") ? atof(getenv("LIQ_SPLIT_ALPHA")) : 0.75;
    static long long s_split_n = 0, s_split_revert = 0; static double s_split_sum = 0.0; static int s_split_last_report = -1;
    bool   liq_split_pending = false;
    double liq_split_scale   = 0.0;
    // Per-frame cached environment flags (safe across dynamic multi-Engine mode switches in Python,
    // zero getenv() scans inside the inner Newton iteration loop).
    const bool  env_decouple_thresh   = (getenv("STIFF_DECOUPLE_THRESH") != nullptr);
    const bool  env_perenv_alpha      = (getenv("STIFF_PERENV_ALPHA") != nullptr);
    const bool  env_perenv_telem      = (getenv("STIFF_PERENV_TELEM") != nullptr);
    const bool  env_perenv_mask       = (getenv("STIFF_PERENV_MASK") != nullptr);
    const bool  env_penv_stats        = (getenv("STIFF_PENV_STATS") != nullptr);
    const bool  env_newton_trace      = (getenv("STIFF_NEWTON_TRACE") != nullptr);
    const bool  env_ccd_canon         = (getenv("STIFF_CCD_CANON") != nullptr);
    const bool  env_ccd_validate      = (getenv("STIFF_CCD_VALIDATE") != nullptr);
    const bool  env_validate_superset = (getenv("STIFF_VALIDATE_SUPERSET") != nullptr);
    const bool  env_ccd_skip_verify   = (getenv("STIFF_CCD_SKIP_VERIFY") != nullptr);
    const char* env_grad_pre          = getenv("STIFF_GRAD_PRE");
    const char* env_grad_probe        = getenv("STIFF_GRAD_PROBE");
    const char* env_merged_diag_fr    = getenv("STIFF_MERGED_DIAG_FRAME");
    static const bool s_no_fast_toi_loop = [] {
        const char* e = getenv("STIFF_NO_FAST_TOI");
        return e && e[0] && e[0] != '0';
    }();
    static const bool s_no_post_pcg_fuse = [] {
        const char* e = getenv("STIFF_NO_POST_PCG_FUSE");
        return e && e[0] && e[0] != '0';
    }();
    for(; k < iterCap; ++k)
    {
        const bool liq_completion = liq_split_pending;
        liq_split_pending = false;
        if(liq_completion)
        {
            m_e0_cache_valid        = false;
            m_perenv_e0_cache_valid = false;
        }
        if(g_gipc_log_level >= 1 && k > 0 && k % 10 == 0)
            printf("  Newton iter %d ...\n", k);
        if(write_stats)
            gipc::Statistics::instance().at_current_frame()["newton"].push_back(gipc::Json::object());

        // [drive-substep] ramp the joint driving targets across the solve.
        // theta_prev/d_prev derive from q_prev (frame-start state, constant
        // within the solve), so re-invoking per iteration is deterministic.
        if(drive_substep_on && drive_ratio < 1.0)
        {
            drive_ratio = std::min(1.0, double(k + 1) / s_drive_substep);
            update_joint_angle_targets_from_mesh(*m_drive_substep_mesh, drive_ratio);
            m_e0_cache_valid        = false;
            m_perenv_e0_cache_valid = false;
        }

        // [S4-dev] periodic all-active recheck (bounce-back detection): every RECHECK iters, unmask
        // converged envs so masked (frozen) envs get one REAL solve — if a κ doubling / friction update
        // moved a frozen env off its optimum, its hmx exceeds thr and _per_env_alpha_compute
        // un-freezes it (mask follows at end of this iter). Timed-out (status>=2) and quarantined envs
        // stay masked. Placed BEFORE the solve so the recheck iter solves the full system.
        if(s4_dev_mask && (k % 4 == 0))
            _mask_fill<<<(active_group_count + 255) / 256, 256>>>(
                m_env_active, 1, active_group_count,
                use_dev_telem ? m_d_env_status : nullptr,
                m_d_env_quarantined);

        totalCollisionPairs += h_cpNum[0];
        maxCOllisionPairNum =
            (maxCOllisionPairNum > h_cpNum[0]) ? maxCOllisionPairNum : h_cpNum[0];
        cudaEvent_t start = nullptr, end0 = nullptr, end1 = nullptr, end2 = nullptr;
        cudaEvent_t end3 = nullptr, end4 = nullptr, e2b = nullptr;
        if(phase_time)
        {
            CUDA_SAFE_CALL(cudaEventCreate(&start));
            CUDA_SAFE_CALL(cudaEventCreate(&end0));
            CUDA_SAFE_CALL(cudaEventCreate(&end1));
            CUDA_SAFE_CALL(cudaEventCreate(&end2));
            CUDA_SAFE_CALL(cudaEventCreate(&end3));
            CUDA_SAFE_CALL(cudaEventCreate(&end4));
            CUDA_SAFE_CALL(cudaEventCreate(&e2b));
        }
        auto destroy_iteration_events = [&]()
        {
            if(!phase_time) return;
            CUDA_SAFE_CALL(cudaEventDestroy(start));
            CUDA_SAFE_CALL(cudaEventDestroy(end0));
            CUDA_SAFE_CALL(cudaEventDestroy(end1));
            CUDA_SAFE_CALL(cudaEventDestroy(end2));
            CUDA_SAFE_CALL(cudaEventDestroy(end3));
            CUDA_SAFE_CALL(cudaEventDestroy(end4));
            CUDA_SAFE_CALL(cudaEventDestroy(e2b));
        };

        //printf("\n\n\ncollision num  %d\n\n\n", h_cpNum[0]+h_gpNum);

        if(phase_time) CUDA_SAFE_CALL(cudaEventRecord(start));
        g_dec_k = (int)k;   // [decouple probe] expose k to computeGradientAndHessian's stage dumps
        if(!liq_completion) timemakePd += computeGradientAndHessian(TetMesh);

        // [decouple probe] PRE-SOLVE gradient dump (shape_grads + fb hold the CLEAN gradient here,
        // before calculateMovingDirection clobbers shape_grads as scratch). frame STIFF_DUMP_FRAME,
        // any k if STIFF_PROBE_K unset → use k==0. Python compares env0 across batches.
        if(env_grad_pre && TetMesh.d_point_to_group
           && s_dec_frame == atoi(getenv("STIFF_DUMP_FRAME"))
           && (int)k == (getenv("STIFF_PROBE_K") ? atoi(getenv("STIFF_PROBE_K")) : 0))
        {
            std::vector<double3> hsh(vertexNum), hfb(vertexNum);
            std::vector<int>     hp(vertexNum);
            CUDA_SAFE_CALL(cudaMemcpy(hsh.data(), TetMesh.shape_grads, vertexNum*sizeof(double3), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(hfb.data(), TetMesh.fb, vertexNum*sizeof(double3), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(hp.data(), TetMesh.d_point_to_group, vertexNum*sizeof(int), cudaMemcpyDeviceToHost));
            const char* fn = env_grad_pre;
            FILE* a=fopen((std::string(fn)+".shape").c_str(),"wb"); if(a){fwrite(hsh.data(),sizeof(double3),vertexNum,a);fclose(a);}
            FILE* b=fopen((std::string(fn)+".fb").c_str(),"wb");    if(b){fwrite(hfb.data(),sizeof(double3),vertexNum,b);fclose(b);}
            FILE* c=fopen((std::string(fn)+".grp").c_str(),"wb");   if(c){fwrite(hp.data(),sizeof(int),vertexNum,c);fclose(c);}
            printf("[grad-pre] dumped shape+fb+grp @frame %d k=%d\n", s_dec_frame, (int)k);
        }

        const char* merged_diag_frame = env_merged_diag_fr;
        // STIFF_MERGED_DIAG_EVERY=<n> (2026-11-13): sample every n-th frame from STIFF_MERGED_DIAG_FRAME on, not just that one
        static const int s_merged_diag_every = getenv("STIFF_MERGED_DIAG_EVERY") ? atoi(getenv("STIFF_MERGED_DIAG_EVERY")) : 0;
        const int  merged_diag_f0 = merged_diag_frame ? atoi(merged_diag_frame) : 0;
        const bool merged_diag_sample = merged_diag_frame
                                     && (s_dec_frame == merged_diag_f0
                                         || (s_merged_diag_every > 0 && s_dec_frame > merged_diag_f0
                                             && (s_dec_frame - merged_diag_f0) % s_merged_diag_every == 0))
                                     && ((int)k < 20 || ((int)k % 10) == 0);
        double distToOpt_PN = DBL_MAX;

        // The merged path keeps its historical BVH-scene scale. Merely declaring body groups must
        // not change merged-mode convergence; group-local scales belong to the decoupled path only.
        double thr_bbox2 = bboxDiagSize2;   // legacy: whole scene (== the env for ungrouped scenes)
        // The scalar fallback used by the decoupled path is the average complete-environment scale;
        // normal freeze sites use each environment's own bbox. A physical velocity tolerance, when
        // configured, overrides both relative scales.
        if(env_decouple_thresh
           && TetMesh.h_groups_present && m_avg_env_bbox2 > 0.0)
            thr_bbox2 = m_avg_env_bbox2;

        // [uipc-style opt-in] newton_velocity_tol>0: physical exit (max step displacement
        // <= v_tol*dt), scene-size/env-count independent, relative_dhat fully inert.
        double _newton_thr = (newton_velocity_tol > 0.0)
                                 ? (newton_velocity_tol * IPC_dt)
                                 : sqrt(Newton_solver_threshold * Newton_solver_threshold
                                        * thr_bbox2 * IPC_dt * IPC_dt);
        double iter_axis_max_disp = -1.0;
        auto device_newton_converged = [&](bool retain_movement) {
            // [liquid] water rows enter the max-move exit test with a looser weight
            double3* md_conv = _moveDir;
            if(m_liquid) md_conv = const_cast<double3*>(m_liquid->scaled_movedir(_moveDir, vertexNum));
            calcMinMovement_DeviceOut(md_conv, pcg_data.squeue, vertexNum);
            ensureHostMailbox();
            CUDA_SAFE_CALL(cudaMemcpyAsync(&m_h_mailbox->scalars_d[0],
                                           pcg_data.squeue,
                                           sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           cudaStreamPerThread));
            syncHostMailbox();
            const double max_move = m_h_mailbox->scalars_d[0];
            iter_axis_max_disp    = max_move;
            if(retain_movement)
                distToOpt_PN = max_move;
            return (max_move < _newton_thr);
        };
        bool gradVanish = current_global_exit
                              ? false
                              : device_newton_converged(merged_diag_sample);
        // [newton-trace] per-iteration residual proxy (move-dir norm reduced by
        // calcMinMovement above) for convergence-slope diagnostics (e.g. the
        // friction-anchor A/B: preload should raise r0, not flatten the slope).
        if(!current_global_exit && env_newton_trace)
        {
            double _mv = 0.0;
            CUDA_SAFE_CALL(cudaMemcpy(&_mv, pcg_data.squeue, sizeof(double),
                                      cudaMemcpyDeviceToHost));
            static long long _nt_frame = -1;
            if(k == 0) _nt_frame++;
            printf("[newton-trace] f=%lld k=%d move=%.6e\n", _nt_frame, k, _mv);
        }

        // [multi-env P3a step2] per-env Newton convergence tracking (precursor to
        // mask early-exit). The merged Newton loop currently breaks on the GLOBAL
        // move norm = the HARDEST env. Here we measure per-env move RMS each Newton
        // iter so we can see envs converge at DIFFERENT k (the early-exit premise,
        // on real merged-run data). Read-only diagnostic, gated STIFF_PENV_STATS.
        if(TetMesh.d_point_to_group && TetMesh.h_groups_present && env_penv_stats)
        {
            const int NG = active_group_count;
            static double* d_sq = nullptr; static int* d_cnt = nullptr;
            if(!d_sq) { cudaMalloc((void**)&d_sq, kEnvAlphaSlots*sizeof(double));
                        cudaMalloc((void**)&d_cnt, kEnvAlphaSlots*sizeof(int)); }
            cudaMemset(d_sq, 0, NG*sizeof(double)); cudaMemset(d_cnt, 0, NG*sizeof(int));
            int bs = 256, gs = (vertexNum + bs - 1) / bs;
            _per_env_sqnorm_accum<<<gs, bs>>>(TetMesh.d_point_to_group, _moveDir,
                                              d_sq, d_cnt, vertexNum, NG);
            cudaDeviceSynchronize();
            std::vector<double> hs(NG); std::vector<int> hc(NG);
            cudaMemcpy(hs.data(), d_sq, NG*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(hc.data(), d_cnt, NG*sizeof(int), cudaMemcpyDeviceToHost);
            double thr = sqrt(Newton_solver_threshold * Newton_solver_threshold
                              * bboxDiagSize2 * IPC_dt * IPC_dt);
            // [S4 probe] per-env MAX move (the real Newton-exit metric), not RMS.
            static double* d_mxm = nullptr;
            if(!d_mxm) cudaMalloc((void**)&d_mxm, kEnvAlphaSlots*sizeof(double));
            cudaMemset(d_mxm, 0, NG*sizeof(double));
            _per_env_max_move<<<gs, bs>>>(TetMesh.d_point_to_group, _moveDir, d_mxm, vertexNum, NG);
            cudaDeviceSynchronize();
            std::vector<double> hmm(NG);
            cudaMemcpy(hmm.data(), d_mxm, NG*sizeof(double), cudaMemcpyDeviceToHost);
            printf("[P3a-newton] k=%d thr=%.3e per-env maxMove:", k, thr);
            int n_conv = 0, n_present = 0;
            for(int g = 0; g < NG; ++g) if(hc[g] > 0) {
                ++n_present;
                bool conv = (k && hmm[g] < thr);   // matches gradVanish (max move)
                if(conv) ++n_conv;
                printf(" g%d=%.2e%s", g, hmm[g], conv ? "*" : "");
            }
            printf("  (%d/%d done-by-maxmove)\n", n_conv, n_present);
        }

        // [multi-env S4] per-env active-mask DETECTION (foundation; the assembly/
        // PCG/SpMV skips read m_env_active). Mask env once its Newton max-move <
        // thr*margin; every RECHECK iters unmask ALL present envs + re-check
        // (catches non-monotonic bounce-back). Self-contained; gated STIFF_PERENV_MASK.
        // Skip detection on early Newton iters: nothing converges before ~k=MINK
        // (measured), so the per-iter D2H+sync overhead there is pure waste.
        if(m_env_active && TetMesh.d_point_to_group && env_perenv_mask
           && !s4_dev_mask && k >= 4)   // [S4-dev] device-derived mask supersedes host detection
        {
            const int NG = active_group_count;
            const int RECHECK = 4;
            const double margin = 0.5;
            double thr = ((newton_velocity_tol > 0.0) ? (newton_velocity_tol * IPC_dt) : sqrt(Newton_solver_threshold * Newton_solver_threshold * thr_bbox2 * IPC_dt * IPC_dt));   // [decouple] batch-invariant; velocity_tol opt-in
            static double* d_mm = nullptr; static int* d_ct = nullptr;
            if(!d_mm) { cudaMalloc((void**)&d_mm, kEnvAlphaSlots*sizeof(double));
                        cudaMalloc((void**)&d_ct, kEnvAlphaSlots*sizeof(int)); }
            cudaMemset(d_mm, 0, NG*sizeof(double)); cudaMemset(d_ct, 0, NG*sizeof(int));
            int bs = 256, gs = (vertexNum + bs - 1) / bs;
            _per_env_max_move<<<gs, bs>>>(TetMesh.d_point_to_group, _moveDir, d_mm, vertexNum, NG);
            _per_env_sqnorm_accum<<<gs, bs>>>(TetMesh.d_point_to_group, nullptr, nullptr, d_ct, vertexNum, NG);
            cudaDeviceSynchronize();
            std::vector<double> hmm(NG); std::vector<int> hct(NG);
            cudaMemcpy(hmm.data(), d_mm, NG*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(hct.data(), d_ct, NG*sizeof(int), cudaMemcpyDeviceToHost);
            const bool recheck = (k % RECHECK == 0);
            int n_active = 0, n_present = 0;
            for(int g = 0; g < NG; ++g)
            {
                if(hct[g] <= 0) { h_env_active[g] = 0; continue; }  // absent env
                ++n_present;
                if(recheck || k == 0) h_env_active[g] = 1;          // periodic full re-check
                else if(h_env_active[g]
                        && hmm[g] < ((newton_velocity_tol > 0.0 || h_env_bbox2.empty() || h_env_bbox2[g] <= 0.0)
                                         ? thr
                                         : Newton_solver_threshold * IPC_dt * sqrt(h_env_bbox2[g]))
                                        * margin)   // [env-scale] own-bbox; deeply converged -> mask
                    h_env_active[g] = 0;
                if(h_env_active[g]) ++n_active;
            }
            CUDA_SAFE_CALL(cudaMemcpy(m_env_active, h_env_active.data(),
                                      NG * sizeof(int), cudaMemcpyHostToDevice));
            if(getenv("STIFF_PENV_STATS"))
                printf("[S4-mask] k=%d active=%d/%d%s\n", k, n_active, n_present,
                       recheck ? " (recheck)" : "");
        }

        //double distToOpt_PN = calcMinMovement(TetMesh.totalForce, pcg_data.squeue, vertexNum);
        //printf("disToopt:  %f        %f\n",
        //       distToOpt_PN,
        //       2 * sqrt(Newton_solver_threshold * Newton_solver_threshold * bboxDiagSize2)
        //           * IPC_dt * IPC_dt);

        //bool gradVanish =
        //    (distToOpt_PN < 1
        //                        * sqrt(Newton_solver_threshold * Newton_solver_threshold * bboxDiagSize2)
        //                        * IPC_dt * IPC_dt);

        // [decouple] DECOUPLE_THRESH: exit only when ALL envs are per-env frozen (each converged),
        // NOT on the global gradVanish (which can cut off an under-converged env when its mates
        // finish first → batch-dependent final state). all_env_frozen is from the prev iter's S1
        // Phase B. Baseline (off) keeps the global gradVanish exit.
        // [robustness] the frozen-exit needs the S1 per-env-alpha machinery to actually run
        // (m_env_alpha_valid, set by the prev iter's S1). With DECOUPLE_THRESH but WITHOUT
        // STIFF_PERENV_ALPHA, all_env_frozen stays false forever → the loop ran to iterCap every
        // frame (pathological, found by the flag ablation). Fall back to gradVanish in that case.
        bool do_break = !current_global_exit
                     && ((env_decouple_thresh && m_env_alpha_valid)
                             ? (k && all_env_frozen)
                             : (k && gradVanish));
        // [drive-substep] no convergence exit until the driving ramp completes
        // (uipc: animation_reach_target gates convergence_check).
        do_break = do_break && drive_ratio >= 1.0;
        if(do_break)
        {
            destroy_iteration_events();
            break;
        }
        // (counted inside the assembly timing window, not the PCG one)
        if(audit_stats_on())
        {
            static unsigned long long* d_pin_cnt = nullptr;
            if(!d_pin_cnt) CUDA_SAFE_CALL(cudaMalloc((void**)&d_pin_cnt, sizeof(unsigned long long)));
            CUDA_SAFE_CALL(cudaMemset(d_pin_cnt, 0, sizeof(unsigned long long)));
            const int np = (int)h_cpNum[0];
            if(np > 0)
                _audit_count_pinned_pairs<<<(np + 255) / 256, 256>>>(_collisonPairs, np, TetMesh.BoundaryType,
                                                                     (int)vertexNum, d_pin_cnt);
            unsigned long long hp = 0;
            CUDA_SAFE_CALL(cudaMemcpy(&hp, d_pin_cnt, sizeof(hp), cudaMemcpyDeviceToHost));
            g_aud_pin_pairs_max = std::max(g_aud_pin_pairs_max, (long long)hp);
            g_aud_pairs_max = std::max(g_aud_pairs_max, (long long)np);
            if(m_liquid)
            {
                g_aud_liq_exp_max   = std::max(g_aud_liq_exp_max, (long long)m_liquid->h_expanded_blocks);
                g_aud_liq_cpart_max = std::max(g_aud_liq_cpart_max, (long long)m_liquid->h_contact_particles);
            }
        }

        if(phase_time) CUDA_SAFE_CALL(cudaEventRecord(end0));

        int cg_count = 0;
        if(!liq_completion)
            cg_count = calculateMovingDirection(TetMesh, h_cpNum[0], pcg_data.P_type);
        else
        {   // liquid completion sub-step: the previous direction, liquid rows only
            m_liquid->completion_dir(_moveDir, vertexNum, liq_split_scale);
            if(abd_fem_count_info.abd_body_num > 0)
                CUDA_SAFE_CALL(cudaMemset(m_abd_sim_data->device.body_id_to_dq.data(), 0,
                                          (size_t)abd_fem_count_info.abd_body_num * sizeof(__GEIGEN__::Vector12)));
        }

        // [liquid fast mode] LIQ_NEWTON_CAP=<n>: the liquid rows take at most n Newton directions per step and are then
        // frozen (zero move) while the solids keep converging. A truncated Newton leaves the inertia-only (shear / hourglass)
        // modes of the particle-quadrature liquid under-resolved = numerical damping of its null-space creep, which is what
        // the recovered Unified_GIPC engine does globally (2-3 iterations, physical-direction stop). Liquid-only here.
        {
            static const int s_liq_newton_cap = getenv("LIQ_NEWTON_CAP") ? atoi(getenv("LIQ_NEWTON_CAP")) : 0;
            if(m_liquid && s_liq_newton_cap > 0 && (int)k >= s_liq_newton_cap) m_liquid->zero_rows(_moveDir, vertexNum);
        }
        //std::cout << "[" << k << "]"
        //          << "cg_count = " << cg_count << std::endl;
        total_Cg_count += cg_count;

        // [iron-law completion] make quarantined envs fully INERT before any
        // downstream consumer of this iteration's direction. The CCD alpha
        // kernels flag !isfinite(dot(n, dir)) into the shared invalid mask and
        // the device-chain validation would THROW — killing healthy envs.
        // (1) scan the fresh PCG direction per env: a naturally-diverging env
        //     is quarantined HERE, before the CCD chain trips on its NaNs
        //     (the NaN max-move quarantine in the freeze loop runs AFTER the
        //     CCD chain — too late for the throw);
        // (2) zero every quarantined env's direction: positions stay frozen
        //     (alpha==0 keeps temp verbatim), CCD candidates go neutral, the
        //     global convergence norm no longer sees the dead env.
        // Same gate as the NaN/timeout quarantine (host telemetry path);
        // the pure-device fast path is the documented contract: isolation
        // promises require per_env_exit / STIFF_PERENV_TELEM.
        {
            const bool quar_gate = m_d_p2g && m_active_group_count > 1
                && (env_newton_iter_cap > 0 || env_perenv_telem)
                && env_perenv_alpha;
            if(quar_gate)
            {
                const int NGq = m_active_group_count;
                if(!m_d_env_dirnan)
                {
                    CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_env_dirnan,
                                              (kEnvAlphaSlots + 2) * sizeof(int)));
                    CUDA_SAFE_CALL(cudaMemset(m_d_env_dirnan, 0,
                                              (kEnvAlphaSlots + 2) * sizeof(int)));
                }
                if(!m_d_env_quarantined)
                {
                    CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_env_quarantined,
                                              kEnvAlphaSlots * sizeof(int)));
                    CUDA_SAFE_CALL(cudaMemset(m_d_env_quarantined, 0,
                                              kEnvAlphaSlots * sizeof(int)));
                }
                if(m_d_b2g && m_collision_body_count > 0 && !_ground_skip_body)
                {
                    CUDA_SAFE_CALL(cudaMalloc((void**)&_ground_skip_body,
                                              m_collision_body_count * sizeof(int)));
                    CUDA_SAFE_CALL(cudaMemset(_ground_skip_body, 0,
                                              m_collision_body_count * sizeof(int)));
                    _ground_body_count  = m_collision_body_count;
                    m_ground_skip_owned = true;
                }
                CUDA_SAFE_CALL(cudaMemsetAsync(m_d_env_dirnan, 0, NGq * sizeof(int), 0));
                CUDA_SAFE_CALL(cudaMemsetAsync(m_d_env_dirnan + kEnvAlphaSlots, 0, sizeof(int), 0));
                {
                    int bs = 256, gs = ((int)vertexNum + bs - 1) / bs;
                    _scan_dir_nonfinite<<<gs, bs>>>(_moveDir, m_d_p2g,
                                                    m_d_env_dirnan, (int)vertexNum,
                                                    m_d_env_quarantined,
                                                    m_d_env_dirnan + kEnvAlphaSlots);
                }
                if(_ground_skip_body && m_d_b2g && _ground_body_count > 0)
                {
                    int bs = 128, gs = (_ground_body_count + bs - 1) / bs;
                    _sync_quarantined_ground_skip<<<gs, bs>>>(
                        _ground_skip_body, m_d_b2g, m_d_env_quarantined,
                        m_d_env_dirnan + kEnvAlphaSlots, _ground_body_count);
                }
                bool any_quar_host = false;
                if(!m_env_quarantined.empty())
                    for(int g = 0; g < NGq; ++g)
                        any_quar_host |= (m_env_quarantined[g] != 0);
                {
                    int bs = 256, gs = ((int)vertexNum + bs - 1) / bs;
                    _zero_dir_quarantined<<<gs, bs>>>(
                        _moveDir, m_d_p2g, m_d_env_quarantined, (int)vertexNum,
                        any_quar_host ? nullptr : (m_d_env_dirnan + kEnvAlphaSlots));
                }
            }
        }
        const bool s1_on_iter = (m_env_scratch && TetMesh.d_point_to_group
                                 && TetMesh.h_groups_present
                                 && surf_vertexNum >= 1 && !m_skip_all_collision
                                 && env_perenv_alpha);
        const bool fast_post_pcg = !s_no_post_pcg_fuse && !s_no_fast_toi_loop
                                && current_global_exit && !liq_completion
                                && !m_liquid && !s1_on_iter && !m_perenv_bvh;
        if(current_global_exit && !liq_completion)
        {
            if(fast_post_pcg)
            {
                const bool g_did_f = !m_skip_all_collision && surf_vertexNum >= 1;
                const bool s_did_f = !m_skip_all_collision && m_dcd_snap_count >= 1;
                _post_pcg_init_k<<<1, 256, 0, cudaStreamPerThread>>>(
                    m_ccd_alpha_slots, m_ccd_alpha_invalid, m_ccd_refined_invalid, 1 + kEnvAlphaSlots);
                const int n_vc = std::max<int>((int)vertexNum, (int)surf_vertexNum);
                if(n_vc > 0)
                {
                    const int b_vc = (n_vc + 255) / 256;
                    _post_pcg_move_cfl_ground_k<<<b_vc, 256, 0, cudaStreamPerThread>>>(
                        _moveDir, (int)vertexNum, _vertexes, _surfVerts, (int)surf_vertexNum,
                        g_did_f ? 1 : 0, _groundOffset, _groundNormal, 0.9,
                        _point_body_id, _ground_skip_body, _ground_body_count,
                        m_ccd_alpha_slots, m_ccd_alpha_invalid);
                }
                if(s_did_f)
                {
                    const int    b_s               = ((int)m_dcd_snap_count + 127) / 128;
                    const double narrow_sep_thresh = (1.0 - 0.8) * sqrt(dHat) * (1.0 + 1e-6);
                    _reduct_min_selfAlpha_fast_k<<<b_s, 128, 0, cudaStreamPerThread>>>(
                        _vertexes, _dcd_ccd_snapshot, _moveDir, m_ccd_alpha_slots + 1, 0.8,
                        (int)m_dcd_snap_count, m_ccd_alpha_invalid, kCcdInvalidGlobalNarrow,
                        nullptr, dHat, narrow_sep_thresh);
                }
                _post_pcg_pack_initial_k<<<1, 1, 0, cudaStreamPerThread>>>(
                    m_ccd_alpha_slots, g_did_f ? 1 : 0, s_did_f ? 1 : 0,
                    m_ccd_alpha_invalid, pcg_data.squeue);
                ensureHostMailbox();
                CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->ccd_state,
                                               m_ccd_alpha_slots,
                                               10 * sizeof(double),
                                               cudaMemcpyDeviceToHost,
                                               cudaStreamPerThread));
                syncHostMailbox();
                const double max_move = m_h_mailbox->ccd_state[9];
                iter_axis_max_disp    = max_move;
                if(merged_diag_sample)
                    distToOpt_PN = max_move;
                gradVanish = (max_move < _newton_thr);
            }
            else
            {
                gradVanish = device_newton_converged(merged_diag_sample);
            }
            if(audit_stats_on() && k == 0 && gradVanish && drive_ratio >= 1.0)
                ++g_aud_k0_exit;   // S1.12: the fresh first direction already passes the exit test
            if(k && gradVanish && drive_ratio >= 1.0)
            {
                if(s_exit_beta >= 0.0 && exit_beta > s_exit_beta && exit_beta_forced < s_exit_beta_cap)
                    ++exit_beta_forced;   // the first direction is still mostly unapplied: keep going
                else
                {
                    destroy_iteration_events();
                    break;
                }
            }
        }
        // [decouple probe] full-precision moveDir dump (engine order) + d_point_to_group (engine
        // order, aligned). At frame STIFF_DUMP_FRAME, Newton iter STIFF_PROBE_K. Python masks
        // verts[grp==g] and compares matesA vs matesB to find the fine per-step coupling seed.
        if(env_grad_probe && TetMesh.d_point_to_group
           && s_dec_frame == atoi(getenv("STIFF_DUMP_FRAME"))
           && (int)k == (getenv("STIFF_PROBE_K") ? atoi(getenv("STIFF_PROBE_K")) : 1))
        {
            std::vector<double3> hmd(vertexNum), hgr(vertexNum), hsh(vertexNum);
            std::vector<int>     hp(vertexNum);
            CUDA_SAFE_CALL(cudaMemcpy(hmd.data(), _moveDir, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(hgr.data(), TetMesh.fb, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));  // contact+ground grad
            CUDA_SAFE_CALL(cudaMemcpy(hsh.data(), TetMesh.shape_grads, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));  // kinetic+elastic
            CUDA_SAFE_CALL(cudaMemcpy(hp.data(), TetMesh.d_point_to_group, vertexNum * sizeof(int), cudaMemcpyDeviceToHost));
            const char* fn = getenv("STIFF_GRAD_PROBE");
            FILE* f = fopen(fn, "wb"); if(f){ fwrite(hmd.data(), sizeof(double3), vertexNum, f); fclose(f); }
            std::string gradn = std::string(fn) + ".grad";
            FILE* fg = fopen(gradn.c_str(), "wb"); if(fg){ fwrite(hgr.data(), sizeof(double3), vertexNum, fg); fclose(fg); }
            std::string shn = std::string(fn) + ".shape";
            FILE* fs = fopen(shn.c_str(), "wb"); if(fs){ fwrite(hsh.data(), sizeof(double3), vertexNum, fs); fclose(fs); }
            std::string gn = std::string(fn) + ".grp";
            FILE* g = fopen(gn.c_str(), "wb"); if(g){ fwrite(hp.data(), sizeof(int), vertexNum, g); fclose(g); }
            printf("[grad-probe] dumped moveDir+grad+grp @frame %d k=%d (%d verts) -> %s\n",
                   s_dec_frame, (int)k, vertexNum, fn);
            // [decouple] ABD body pose dump (verify the gripper/arm pose drifts across batches → the
            // FEM-pin seed). m_d_abd_body_q = Vector12 (12 doubles) per body; d_body_to_group = env id.
            if(getenv("STIFF_ABD_DUMP") && m_abd_sim_data && TetMesh.d_body_to_group)
            {
                int nb = (int)abd_fem_count_info.abd_body_num;
                const double* qptr = reinterpret_cast<const double*>(m_abd_sim_data->device.body_id_to_q.data());
                const double* dqptr = reinterpret_cast<const double*>(m_abd_sim_data->device.body_id_to_dq.data());
                std::vector<double> hq(12 * nb), hdq(12 * nb); std::vector<int> hbg(nb);
                CUDA_SAFE_CALL(cudaMemcpy(hq.data(), qptr, 12 * nb * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hdq.data(), dqptr, 12 * nb * sizeof(double), cudaMemcpyDeviceToHost));
                FILE* dq=fopen((std::string(fn)+".abddq").c_str(),"wb"); if(dq){fwrite(hdq.data(),sizeof(double),12*nb,dq);fclose(dq);}
                CUDA_SAFE_CALL(cudaMemcpy(hbg.data(), TetMesh.d_body_to_group, nb * sizeof(int), cudaMemcpyDeviceToHost));
                FILE* q=fopen((std::string(fn)+".abdq").c_str(),"wb"); if(q){fwrite(hq.data(),sizeof(double),12*nb,q);fclose(q);}
                FILE* b=fopen((std::string(fn)+".abdg").c_str(),"wb"); if(b){fwrite(hbg.data(),sizeof(int),nb,b);fclose(b);}
                printf("[abd-dump] %d bodies @frame %d k=%d\n", nb, s_dec_frame, (int)k);
            }
        }
        if(phase_time) CUDA_SAFE_CALL(cudaEventRecord(end1));
        // [liquid] particle move direction = stencil-weighted node direction (for CCD)
        if(m_liquid) m_liquid->apply_particle_movedir(_moveDir);
        if(m_liquid && getenv("LIQ_DEBUG"))
        {   // directional derivative g.d over free FEM vertices (expect > 0: step is x - alpha*d)
            static int prints = 0;
            if(prints < 40)
            {
                std::vector<double3> hd(vertexNum), hg(vertexNum), hb(vertexNum);
                std::vector<int>     ht(vertexNum);
                CUDA_SAFE_CALL(cudaMemcpy(hd.data(), _moveDir, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hg.data(), TetMesh.shape_grads, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hb.data(), TetMesh.fb, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(ht.data(), TetMesh.BoundaryType, vertexNum * sizeof(int), cudaMemcpyDeviceToHost));
                double gd = 0, gn = 0, dn = 0;
                for(int i = (int)abd_fem_count_info.fem_point_offset; i < (int)vertexNum; ++i)
                {
                    if(ht[i] != 0) continue;
                    double3 g = make_double3(hg[i].x + hb[i].x, hg[i].y + hb[i].y, hg[i].z + hb[i].z);
                    gd += g.x * hd[i].x + g.y * hd[i].y + g.z * hd[i].z;
                    gn += g.x * g.x + g.y * g.y + g.z * g.z;
                    dn += hd[i].x * hd[i].x + hd[i].y * hd[i].y + hd[i].z * hd[i].z;
                }
                printf("[liq-dbg][dir] g.d %.4e |g| %.3e |d| %.3e  (cp %u gp %u)\n", gd, sqrt(gn), sqrt(dn), h_cpNum[0], (unsigned)h_gpNum);
                ++prints;
            }
        }
        // [liquid debug] LIQ_FD_FRAME=a[:b]: gradient/energy consistency along the Newton direction for frames a..b. The step is
        // x - alpha d, so dE/dalpha(0) must equal -g.d; the forward difference of every energy slot (x - eps d) names the term
        // whose assembled gradient is not the derivative of the energy the line search evaluates.
        if(m_liquid && (getenv("LIQ_FD_FRAME") || g_liq_fd_after_exhaust))
        {
            static int fd_a = -1, fd_b = -1, fd_prints = 0;
            if(fd_a < 0 && getenv("LIQ_FD_FRAME"))
            {
                const char* fs = getenv("LIQ_FD_FRAME");
                fd_a = atoi(fs);
                const char* c = strchr(fs, ':');
                fd_b = c ? atoi(c + 1) : fd_a;
            }
            const bool fd_ex = g_liq_fd_after_exhaust;
            g_liq_fd_after_exhaust = false;
            if(((g_dec_frame >= fd_a && g_dec_frame <= fd_b && ((int)k < 3 || ((int)k % 25) == 0)) || fd_ex) && fd_prints < 400)
            {
                ++fd_prints;
                std::vector<double3> hd(vertexNum), hg(vertexNum), hb(vertexNum), hx(vertexNum), hxt(vertexNum);
                std::vector<double>  hm(vertexNum);
                std::vector<int>     ht(vertexNum);
                CUDA_SAFE_CALL(cudaMemcpy(hd.data(), _moveDir, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hg.data(), TetMesh.shape_grads, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hb.data(), TetMesh.fb, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hx.data(), TetMesh.vertexes, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hxt.data(), TetMesh.xTilta, vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(hm.data(), TetMesh.masses, vertexNum * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_SAFE_CALL(cudaMemcpy(ht.data(), TetMesh.BoundaryType, vertexNum * sizeof(int), cudaMemcpyDeviceToHost));
                double gd_sh = 0, gd_fb = 0, gd_kin = 0, dmax_fixed = 0;
                for(int i = (int)abd_fem_count_info.fem_point_offset; i < (int)vertexNum; ++i)
                {
                    const double3 d = hd[i];
                    if(ht[i] != 0) { dmax_fixed = std::max(dmax_fixed, sqrt(d.x * d.x + d.y * d.y + d.z * d.z)); continue; }
                    gd_sh  += hg[i].x * d.x + hg[i].y * d.y + hg[i].z * d.z;
                    gd_fb  += hb[i].x * d.x + hb[i].y * d.y + hb[i].z * d.z;
                    gd_kin += hm[i] * ((hx[i].x - hxt[i].x) * d.x + (hx[i].y - hxt[i].y) * d.y + (hx[i].z - hxt[i].z) * d.z);
                }
                CUDA_SAFE_CALL(cudaMemcpy(TetMesh.temp_double3Mem, TetMesh.vertexes, vertexNum * sizeof(double3), cudaMemcpyDeviceToDevice));
                m_abd_system->copy_q_to_q_temp(*m_abd_sim_data);
                double s0[kEnergySlotCount] = {}, s1[kEnergySlotCount] = {};
                buildBVH();
                buildCP();
                computeEnergy_DeviceOut(TetMesh, m_compatibility_energy);
                CUDA_SAFE_CALL(cudaMemcpy(s0, m_energy_slots, sizeof(s0), cudaMemcpyDeviceToHost));
                const double dt2 = IPC_dt * IPC_dt;
                printf("[liq-fd] f=%d k=%d analytic slope -g.d: total %.6e = shape %.6e (kin %.6e, rest %.6e) + fb %.6e | max|d| fixed rows %.3e\n",
                       g_dec_frame, (int)k, -(gd_sh + gd_fb), -gd_sh, -gd_kin, -(gd_sh - gd_kin), -gd_fb, dmax_fixed);
                for(double eps : {1e-2, 1e-4, 1e-6})
                {
                    step_forward(TetMesh, eps, false);
                    buildBVH();
                    buildCP();
                    computeEnergy_DeviceOut(TetMesh, m_compatibility_energy);
                    CUDA_SAFE_CALL(cudaMemcpy(s1, m_energy_slots, sizeof(s1), cudaMemcpyDeviceToHost));
                    const double fk = (s1[0] - s0[0]) / eps, fl = dt2 * (s1[15] - s0[15]) / eps, fbar = (s1[5] - s0[5]) / eps,
                                 fg = Kappa * (s1[6] - s0[6]) / eps, fa = (s1[9] + s1[10] - s0[9] - s0[10]) / eps,
                                 fo = (s1[4] - s0[4] + dt2 * (s1[1] + s1[2] + s1[3] - s0[1] - s0[2] - s0[3])) / eps;
                    printf("[liq-fd]   eps %.0e FD slope: kin %.6e liquid %.6e barrier %.6e ground %.6e abd %.6e other %.6e | sum %.6e\n", eps, fk, fl, fbar,
                           fg, fa, fo, fk + fl + fbar + fg + fa + fo);
                }
                step_forward(TetMesh, 0.0, false);   // back to the iterate (alpha 0 copies the saved positions)
                buildBVH();
                buildCP();
            }
        }
        double alpha = 1.0, slackness_a = 0.9, slackness_m = 0.8;
        // LIQ_LOCAL_STEP=1 (2026-11-13, default 0): a liquid particle whose own contact pairs (or the ground plane) allow only a fraction f < 1
        // of its direction scales the direction of the grid nodes of its stencil by f BEFORE the global CCD. One scalar step size is the
        // minimum over several thousand particle-wall pairs; without this a single particle sitting on a wall holds back all the water.
        static const int s_liq_local = getenv("LIQ_LOCAL_STEP") ? atoi(getenv("LIQ_LOCAL_STEP")) : 0;
        int diag_local_limited = -1;
        if(s_liq_local > 0 && m_liquid && m_liquid->node_slot_base >= 0 && !m_skip_all_collision)
        {
            for(int pass = 0; pass < s_liq_local; ++pass)
            {
                double* ap = m_liquid->local_step_alpha_buffer();
                if(!ap) break;
                if(m_dcd_snap_count >= 1 && _dcd_ccd_snapshot)
                    _liquid_particle_alpha<<<((int)m_dcd_snap_count + 255) / 256, 256>>>(_vertexes, _dcd_ccd_snapshot, _moveDir, ap, slackness_m, (int)m_dcd_snap_count,
                                                                                    m_liquid->particle_slot_base, m_liquid->n_particles);
                const int lim = m_liquid->local_step_filter(_moveDir, _vertexes, 0.999, merged_diag_sample);
                if(pass == 0) diag_local_limited = lim;
            }
        }
        double diag_ground_alpha = 1.0;
        double diag_narrow_alpha = 1.0;
        double diag_refined_alpha = 1.0;
        int    diag_narrow_pairs = h_cpNum[0];
        bool   diag_refine_used = false;

        // Keep the complete scalar CCD chain on device. The first two
        // reductions feed temp_alpha directly into swept BVH construction.
        const bool g_did = !m_skip_all_collision && surf_vertexNum >= 1;
        // Gate/count from the stable DCD snapshot, not the live CCD buffer.
        const bool s_did = !m_skip_all_collision && m_dcd_snap_count >= 1;
        if(!fast_post_pcg)
        {
            CUDA_SAFE_CALL(cudaMemsetAsync(m_ccd_alpha_invalid, 0, sizeof(int)));
            CUDA_SAFE_CALL(cudaMemsetAsync(
                m_ccd_refined_invalid, 0, (1 + kEnvAlphaSlots) * sizeof(int)));
            if(g_did)
                ground_largestFeasibleStepSize_DeviceOut(
                    slackness_a, pcg_data.squeue, m_ccd_alpha_slots + 0);
            if(s_did)
                self_largestFeasibleStepSize_DeviceOut(
                    slackness_m,
                    ensure_reduce_scratch(m_dcd_snap_count),
                    m_dcd_snap_count,
                    m_ccd_alpha_slots + 1);
            _ccd_initial_alpha_combine<<<1, 1>>>(m_ccd_alpha_slots,
                                                 g_did ? 1 : 0,
                                                 s_did ? 1 : 0,
                                                 m_ccd_alpha_invalid);
        }
        //alpha = std::min(alpha, InjectiveStepSize(0.2, 1e-6, pcg_data.squeue, TetMesh.tetrahedras));
        double temp_alpha = 1.0;
        double alpha_CFL  = 1.0;

        double ccd_size = 1.0;
        //#ifdef USE_FRICTION
        //        ccd_size = 0.6;
        //#endif

        // [multi-env S1 Phase A] per-env temp_alpha terms (ground + narrow-self),
        // computed HERE because buildFullCP below overwrites _ccd_collisonPairs.
        // Mirrors the engine's temp_alpha reductions (lines above) but per-env.
        // Regions: m_env_scratch[0*NG]=ground alpha, [1*NG]=narrow-self alpha.
        m_env_alpha_valid = false;  // reset each Newton iter; S1 sets true below
        const bool s1_on = s1_on_iter;
        if(s1_on)
        {
            const int NG = active_group_count, bs = 256;
            _fill_double<<<(2 * NG + bs - 1) / bs, bs>>>(
                m_env_scratch, 1.0, 2 * NG);
            _per_env_groundAlpha_min<<<(surf_vertexNum+bs-1)/bs, bs>>>(
                _vertexes, _surfVerts, _groundOffset, _groundNormal, _moveDir,
                TetMesh.d_point_to_group, m_env_scratch + 0*NG, slackness_a,
                surf_vertexNum, _point_body_id, _ground_skip_body, _ground_body_count, NG,
                m_ccd_alpha_invalid);
            // [narrow-self snapshot] sweep the FULL DCD-time snapshot (stable
            // content, env-balanced by construction) — never the live CCD buffer,
            // whose prefix is a race-ordered slice of last iteration's swept
            // emission (the strict cross-env asymmetry root cause).
            if(m_dcd_snap_count >= 1)
                _per_env_selfAlpha_min<<<(m_dcd_snap_count+bs-1)/bs, bs>>>(
                    _vertexes, _dcd_ccd_snapshot, _moveDir, TetMesh.d_point_to_group,
                    m_env_scratch + 1*NG, slackness_m, m_dcd_snap_count, NG,
                    env_ccd_canon ? m_d_vloc : nullptr,
                    m_ccd_alpha_invalid,
                    kCcdInvalidPerEnvNarrow,
                    nullptr);
        }

        // [nv-phase2 Step 2] Enable exact CFL CCD skip by default (STIFF_CCD_SKIP=0 opts out).
        // When alpha_CFL = 0.5 * sqrt(dHat) / max_surface|d| >= temp_alpha, _ccd_final_alpha_combine
        // returns temp_alpha regardless of swept candidates (min(temp, cfl) == temp and temp <= 2*cfl),
        // so swept BVH + swept query + ACCD TOI cannot alter alpha by even 1 bit.
        static const bool s_ccd_skip = [] {
            const char* e = getenv("STIFF_CCD_SKIP");
            return !e || !e[0] || e[0] != '0';
        }();
        static const bool s_no_fempin_superset_s = [] {
            const char* e = getenv("STIFF_NO_FEMPIN_SUPERSET");
            return e && e[0] && e[0] != '0';
        }();
        static const bool s_no_cand_reuse_s = [] {
            const char* e = getenv("STIFF_NO_CAND_REUSE");
            return e && e[0] && e[0] != '0';
        }();
        static const bool s_no_ls_superset_s = [] {
            const char* e = getenv("STIFF_NO_LS_SUPERSET");
            return e && e[0] && e[0] != '0';
        }();
        static const bool s_force_ccd_sanity_s = [] {
            const char* e = getenv("GIPC_FORCE_CCD_SANITY");
            return e && e[0] && e[0] != '0';
        }();
        const bool fem_pins_ok_s =
            (TetMesh.n_fem_pins == 0) || (!s_no_fempin_superset_s && m_fem_pins_synced);
        bool ccd_skipped     = false;
        bool ccd_toi_skipped = false;
        bool cfl_computed    = fast_post_pcg;
        const bool use_merged_perenv_ta = (s1_on && !m_perenv_bvh && env_decouple_thresh);
        const bool build_ls_superset = (!s1_on || use_merged_perenv_ta) && !m_perenv_bvh
                                    && fem_pins_ok_s && !m_liquid
                                    && !m_skip_all_collision;
        // [v0.9.5 PR2+5C] Cross-Newton & cross-frame swept candidate reuse:
        // With Euclidean swept lower-bound screening (gapl = sqrt(dHat) + skin) and
        // skin = 0.25*sqrt(dHat) (Lean 4 `reuse_skin_025_implies_cfl_gt_two` proves
        // any skin <= sqrt(dHat)/sqrt(3) ≈ 0.577*sqrt(dHat) under L-inf reuse_factor=2
        // guarantees alpha_CFL >= 1; at 0.25*sqrt(dHat), alpha_CFL > 2.309 > 2):
        //   (1) every omitted pair stays separated by > sqrt(dHat) along [0, 1]
        //       (L-inf sep when STIFF_SWEPT_LB=0, L2 sep with factor 2*sqrt(3) when STIFF_SWEPT_LB=1),
        //   (2) max ||d||_2 <= sqrt(3)*max_axis_disp <= 0.2165*sqrt(dHat) => alpha_CFL > 2.309 > 1.0,
        // so BOTH swept BVH+CCD AND line-search DCD BVH are skipped (filterCPFromSuperset only).
        static const bool s_use_swept_lb_s = [] {
            const char* e = getenv("STIFF_SWEPT_LB");
            return e && e[0] && e[0] != '0';
        }();
        const double reuse_factor = s_use_swept_lb_s ? (2.0 * 1.7320508075688773) : 2.0;
        const bool can_reuse_superset =
            !s_no_cand_reuse_s && !s_no_ls_superset_s && !s_force_ccd_sanity_s
            && build_ls_superset && !s1_on && !liq_completion
            && m_ls_superset_valid && (m_ls_superset_count <= 250000)
            && (m_ls_superset_skin > 0.0)
            && std::isfinite(iter_axis_max_disp) && (iter_axis_max_disp >= 0.0)
            && (reuse_factor * (m_ls_superset_drift + iter_axis_max_disp) * (1.0 + 1e-6) <= m_ls_superset_skin);

        if(can_reuse_superset)
        {
            ccd_skipped             = true;
            m_ls_superset_reused    = true;
            m_ls_superset_max_alpha = 1.0;
        }
        else
        {
            invalidateLsSuperset();
            // Check fast host-side CFL bound before launching GPU cfl_largestSpeed:
            // max ||d||_2 <= sqrt(3) * iter_axis_max_disp, so 2*sqrt(3)*axis_max <= sqrt(dHat)
            // guarantees alpha_CFL >= 1.0 >= temp_alpha with zero GPU work and zero D2H sync.
            const bool host_cfl_safe =
                s_ccd_skip && !s1_on && !m_perenv_bvh && fem_pins_ok_s && !m_liquid
                && surf_vertexNum >= 1 && !s_force_ccd_sanity_s && !env_validate_superset
                && std::isfinite(iter_axis_max_disp) && (iter_axis_max_disp >= 0.0)
                && (iter_axis_max_disp * 3.4641016151377544 <= sqrt(dHat));
            if(host_cfl_safe)
            {
                if(build_ls_superset && !s_no_cand_reuse_s && !s_no_ls_superset_s && !env_ccd_skip_verify)
                    ccd_toi_skipped = true;  // still build swept superset for reuse, skip ACCD TOI
                else
                    ccd_skipped = true;
            }
            else if(s_ccd_skip && !s1_on && !m_perenv_bvh && fem_pins_ok_s && !m_liquid
                    && surf_vertexNum >= 1 && !s_force_ccd_sanity_s && !env_validate_superset)
            {
                double tm[2];
                if(fast_post_pcg)
                {
                    tm[0] = m_h_mailbox->ccd_state[2];
                    tm[1] = m_h_mailbox->ccd_state[3];
                }
                else
                {
                    cfl_largestSpeed_DeviceOut(pcg_data.squeue, m_ccd_alpha_slots + 3);
                    cfl_computed = true;
                    ensureHostMailbox();
                    CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->scalars_d, m_ccd_alpha_slots + 2, 2 * sizeof(double), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    syncHostMailbox();
                    tm[0] = m_h_mailbox->scalars_d[0];
                    tm[1] = m_h_mailbox->scalars_d[1];
                }
                const bool cfl_proves_skip =
                    (tm[1] > 0.0 && (sqrt(dHat) / tm[1]) * 0.5 >= tm[0]) || (tm[1] == 0.0);
                if(cfl_proves_skip)
                {
                    if(build_ls_superset && !s_no_cand_reuse_s && !s_no_ls_superset_s && !env_ccd_skip_verify)
                        ccd_toi_skipped = true;
                    else
                        ccd_skipped = true;
                }
                // NaN / inf directions keep the full chain (and its validation throw)
            }
        }
        // STIFF_CCD_SKIP_VERIFY=1 (diagnostic): decide as above but still run the full chain, then check
        // bit for bit that it returned temp_alpha, i.e. what the skipped path hands to the line search.
        static const bool s_ccd_skip_verify = getenv("STIFF_CCD_SKIP_VERIFY") != nullptr;
        bool ccd_would_skip = false;
        if(ccd_skipped && s_ccd_skip_verify)
        {
            ccd_would_skip = true;
            ccd_skipped    = false;
            if(can_reuse_superset)
                invalidateLsSuperset();
        }
        const double cand_skin_build =
            (build_ls_superset && !s_no_cand_reuse_s && !s1_on) ? (0.25 * sqrt(dHat)) : 0.0;
        if(ccd_skipped)
            h_ccd_cpNum = 0;   // no swept candidates this iteration (only S1 / diagnostics read it)
        else
        {
            static double* d_merged_perenv_ta = nullptr;
            if(use_merged_perenv_ta)
            {
                if(!d_merged_perenv_ta)
                    CUDA_SAFE_CALL(cudaMalloc((void**)&d_merged_perenv_ta, kEnvAlphaSlots * sizeof(double)));
                _compute_perenv_ta<<<(active_group_count + 255) / 256, 256>>>(
                    m_env_scratch, d_merged_perenv_ta, active_group_count);
                set_self_p2g(TetMesh.d_point_to_group);
                mlbvh_set_perenv_ccd_ta(d_merged_perenv_ta);
            }
            else
            {
                mlbvh_set_perenv_ccd_ta(nullptr);
            }
            const double superset_gapl =
                build_ls_superset ? ((sqrt(dHat) + cand_skin_build) * (1.0 + 1e-7) + 1e-12) : 0.0;
            if(!s1_on && !use_merged_perenv_ta && !m_perenv_bvh && !m_has_env_offset
               && !m_liquid && build_ls_superset && !s_force_ccd_sanity_s)
            {
                buildFullCPWithVerletCache(1.0, m_ccd_alpha_slots + 2, superset_gapl, iter_axis_max_disp);
            }
            else
            {
                buildBVH_FULLCCD(1.0, m_ccd_alpha_slots + 2);
                buildFullCP(1.0, m_ccd_alpha_slots + 2, superset_gapl);
            }
            if(use_merged_perenv_ta)
                mlbvh_set_perenv_ccd_ta(nullptr);
            if(h_ccd_cpNum > 0 && !ccd_toi_skipped)
            {
                bool skip_refined_launch = false;
                if(fast_post_pcg && !env_ccd_skip_verify && !env_ccd_validate)
                {
                    const double ta_h = m_h_mailbox->ccd_state[2];
                    const double ms_h = m_h_mailbox->ccd_state[3];
                    if(std::isfinite(ta_h) && ta_h > 0.0 && ta_h <= 1.0 && std::isfinite(ms_h) && ms_h >= 0.0)
                    {
                        const double host_cfl = (ms_h > 0.0) ? ((std::sqrt(dHat) / ms_h) * 0.5) : HUGE_VAL;
                        if(!(ta_h > 2.0 * host_cfl))
                            skip_refined_launch = true;
                    }
                }
                if(!skip_refined_launch)
                {
                    if(!cfl_computed)
                        cfl_largestSpeed_DeviceOut(pcg_data.squeue, m_ccd_alpha_slots + 3);
                    // Launch the refined reduction unconditionally when refinement may fire.
                    self_full_largestFeasibleStepSize_DeviceOut(
                        slackness_m,
                        ensure_reduce_scratch(h_ccd_cpNum),
                        h_ccd_cpNum,
                        m_ccd_alpha_slots + 4);
                }
            }
        }
        double h_ccd_state[9] = {1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0};
        bool   host_finalized_ccd = false;
        if(fast_post_pcg && !env_ccd_skip_verify && !env_ccd_validate)
        {
            const bool need_swept_cfl = (!ccd_skipped && h_ccd_cpNum > 0 && !ccd_toi_skipped);
            if(!need_swept_cfl)
            {
                std::memcpy(h_ccd_state, m_h_mailbox->ccd_state, sizeof(h_ccd_state));
                host_finalized_ccd = true;
            }
            else
            {
                const double ta_h = m_h_mailbox->ccd_state[2];
                const double ms_h = m_h_mailbox->ccd_state[3];
                if(std::isfinite(ta_h) && ta_h > 0.0 && ta_h <= 1.0 && std::isfinite(ms_h) && ms_h >= 0.0)
                {
                    const double host_cfl = (ms_h > 0.0) ? ((std::sqrt(dHat) / ms_h) * 0.5) : HUGE_VAL;
                    if(!(ta_h > 2.0 * host_cfl))
                    {
                        std::memcpy(h_ccd_state, m_h_mailbox->ccd_state, sizeof(h_ccd_state));
                        h_ccd_state[4]     = 1.0;
                        h_ccd_state[5]     = (ta_h < host_cfl) ? ta_h : host_cfl;
                        h_ccd_state[6]     = host_cfl;
                        host_finalized_ccd = true;
                    }
                }
            }
        }
        if(!host_finalized_ccd)
        {
            _ccd_final_alpha_combine<<<1, 1>>>(m_ccd_alpha_slots,
                                               (h_ccd_cpNum > 0 && !ccd_toi_skipped) ? 1 : 0,
                                               dHat,
                                               ccd_size,
                                               m_ccd_alpha_invalid,
                                               m_ccd_refined_invalid);

            // [liquid] LIQ_UG volume feasible step into slot 8 of the same chain (device side, rides the single D2H below)
            if(m_liquid && m_liquid->has_feasible_step())
                m_liquid->feasible_alpha_device(TetMesh.vertexes, _moveDir, m_ccd_alpha_slots + 8);
            // One scalar-chain D2H after every global decision and validation bit.
            ensureHostMailbox();
            CUDA_SAFE_CALL(cudaMemcpyAsync(m_h_mailbox->ccd_state,
                                           m_ccd_alpha_slots,
                                           sizeof(h_ccd_state),
                                           cudaMemcpyDeviceToHost,
                                           cudaStreamPerThread));
            syncHostMailbox();
            std::memcpy(h_ccd_state, m_h_mailbox->ccd_state, sizeof(h_ccd_state));
        }
        validateFinalCcdStateOrThrow(h_ccd_state, "device CCD chain");
        if(!ccd_skipped && build_ls_superset && std::isfinite(h_ccd_state[2]) && h_ccd_state[2] > 0.0)
        {
            snapshotCcdSuperset(h_ccd_state[2], cand_skin_build);
        }
        if(ccd_would_skip)
        {
            static long long s_verify_n = 0, s_verify_bad = 0, s_verify_pairs = 0;
            ++s_verify_n;
            if(h_ccd_cpNum > 0) ++s_verify_pairs;
            if(memcmp(&h_ccd_state[5], &h_ccd_state[2], sizeof(double)) != 0)
            {
                ++s_verify_bad;
                printf("[ccd-skip-verify] MISMATCH temp %.17g full-chain alpha %.17g cfl %.17g pairs %u\n",
                       h_ccd_state[2], h_ccd_state[5], h_ccd_state[6], h_ccd_cpNum);
            }
            if(s_verify_n % 200 == 0)
                printf("[ccd-skip-verify] %lld skip-eligible iterations checked (%lld with swept pairs), %lld mismatches\n",
                       s_verify_n, s_verify_pairs, s_verify_bad);
        }
        if(env_ccd_validate)
        {
            const double host_temp = h_ccd_state[0] < h_ccd_state[1]
                                         ? h_ccd_state[0]
                                         : h_ccd_state[1];
            double host_cfl   = host_temp;
            double host_alpha = host_temp;
            if(h_ccd_cpNum > 0 && !ccd_toi_skipped)
            {
                host_cfl = sqrt(dHat) / h_ccd_state[3] * 0.5;
                host_alpha = host_temp < host_cfl ? host_temp : host_cfl;
                if(host_temp > 2.0 * host_cfl)
                {
                    const double refined = h_ccd_state[4] * ccd_size;
                    host_alpha = host_temp < refined ? host_temp : refined;
                    host_alpha = host_alpha > host_cfl ? host_alpha : host_cfl;
                }
            }
            const bool temp_exact = std::memcmp(
                &host_temp, &h_ccd_state[2], sizeof(double)) == 0;
            const bool cfl_exact = std::memcmp(
                &host_cfl, &h_ccd_state[6], sizeof(double)) == 0;
            const bool alpha_exact = std::memcmp(
                &host_alpha, &h_ccd_state[5], sizeof(double)) == 0;
            if(!temp_exact || !cfl_exact || !alpha_exact)
                throw std::runtime_error(
                    "[CCD] device alpha chain differs from host formula");
            static bool first_ccd_match = true;
            if(first_ccd_match)
            {
                printf("[ccd-device-validate] temp/CFL/final alpha exact\n");
                first_ccd_match = false;
            }
        }
        diag_ground_alpha  = h_ccd_state[0];
        diag_narrow_alpha  = h_ccd_state[1];
        temp_alpha         = h_ccd_state[2];
        diag_refined_alpha = h_ccd_state[4];
        alpha              = h_ccd_state[5];
        alpha_CFL          = h_ccd_state[6];
        if(m_liquid && m_liquid->has_feasible_step() && h_ccd_state[8] < alpha)
        {   // no particle may invert along x - alpha d (the recovered engine's volume feasible step)
            alpha = h_ccd_state[8];
            ++m_liquid->feasible_hits;
        }
        if(m_liquid && getenv("LIQ_DEBUG"))
            printf("[liq-dbg][ccd] ground %.3g narrow %.3g temp %.3g refined %.3g cfl %.3g final %.3g maxspeed %.3g ccdpairs %u\n",
                   diag_ground_alpha, diag_narrow_alpha, temp_alpha, diag_refined_alpha, alpha_CFL, alpha, h_ccd_state[3], h_ccd_cpNum);
        diag_refine_used   = h_ccd_cpNum > 0 && temp_alpha > 2.0 * alpha_CFL;
        double diag_alpha_solid = 1.0, diag_alpha_liq = 1.0;
        if(merged_diag_sample && m_liquid && m_liquid->node_slot_base >= 0 && m_dcd_snap_count >= 1 && _dcd_ccd_snapshot)
        {   // who limits the narrow-phase step: solid-solid pairs or pairs with a liquid particle
            static double* d_split = nullptr;
            if(!d_split) CUDA_SAFE_CALL(cudaMalloc((void**)&d_split, 2 * sizeof(double)));
            _fill_double<<<1, 2>>>(d_split, 1.0, 2);
            _narrow_alpha_split<<<((int)m_dcd_snap_count + 255) / 256, 256>>>(_vertexes, _dcd_ccd_snapshot, _moveDir, d_split, slackness_m,
                                                                           (int)m_dcd_snap_count, m_liquid->node_slot_base);
            double hs[2] = {1.0, 1.0};
            CUDA_SAFE_CALL(cudaMemcpy(hs, d_split, sizeof(hs), cudaMemcpyDeviceToHost));
            diag_alpha_solid = hs[0]; diag_alpha_liq = hs[1];
            if(diag_alpha_solid < 0.5 && _point_body_id)
            {   // which solid pair is it?
                static int* d_found = nullptr;
                if(!d_found) CUDA_SAFE_CALL(cudaMalloc((void**)&d_found, sizeof(int)));
                int hf = -1;
                CUDA_SAFE_CALL(cudaMemcpy(d_found, &hf, sizeof(int), cudaMemcpyHostToDevice));
                _narrow_alpha_find<<<((int)m_dcd_snap_count + 255) / 256, 256>>>(_vertexes, _dcd_ccd_snapshot, _moveDir, d_found, diag_alpha_solid, slackness_m,
                                                                              (int)m_dcd_snap_count, m_liquid->node_slot_base);
                CUDA_SAFE_CALL(cudaMemcpy(&hf, d_found, sizeof(int), cudaMemcpyDeviceToHost));
                if(hf >= 0)
                {
                    int4 hp;
                    CUDA_SAFE_CALL(cudaMemcpy(&hp, _dcd_ccd_snapshot + hf, sizeof(int4), cudaMemcpyDeviceToHost));
                    const bool pt = hp.x < 0;
                    int vid[4] = {pt ? -hp.x - 1 : hp.x, hp.y, hp.z, hp.w};
                    double3 hx[4], hd[4]; int hb[4];
                    for(int q = 0; q < 4; ++q)
                    {
                        CUDA_SAFE_CALL(cudaMemcpy(&hx[q], _vertexes + vid[q], sizeof(double3), cudaMemcpyDeviceToHost));
                        CUDA_SAFE_CALL(cudaMemcpy(&hd[q], _moveDir + vid[q], sizeof(double3), cudaMemcpyDeviceToHost));
                        CUDA_SAFE_CALL(cudaMemcpy(&hb[q], _point_body_id + vid[q], sizeof(int), cudaMemcpyDeviceToHost));
                    }
                    auto nrm = [](const double3& a) { return sqrt(a.x * a.x + a.y * a.y + a.z * a.z); };
                    // crude separation: point to the triangle's plane (PT) / between the two edge lines (EE)
                    auto sub = [](const double3& a, const double3& b) { return make_double3(a.x - b.x, a.y - b.y, a.z - b.z); };
                    auto crs = [](const double3& a, const double3& b) { return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); };
                    auto dot = [](const double3& a, const double3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
                    double sep = 0.0;
                    if(pt) { double3 n = crs(sub(hx[2], hx[1]), sub(hx[3], hx[1])); double ln = nrm(n); sep = ln > 0 ? fabs(dot(sub(hx[0], hx[1]), n)) / ln : 0.0; }
                    else   { double3 n = crs(sub(hx[1], hx[0]), sub(hx[3], hx[2])); double ln = nrm(n); sep = ln > 0 ? fabs(dot(sub(hx[2], hx[0]), n)) / ln : 0.0; }
                    printf("[step-limit] frame=%d k=%d solid pair %s alpha %.4e: vertices %d %d %d %d bodies %d %d %d %d, plane/line separation %.3e m, "
                           "|d| %.2e %.2e %.2e %.2e m, first vertex at (%.4f %.4f %.4f)\n",
                           s_dec_frame, (int)k, pt ? "point-triangle" : "edge-edge", diag_alpha_solid, vid[0], vid[1], vid[2], vid[3], hb[0], hb[1], hb[2], hb[3],
                           sep, nrm(hd[0]), nrm(hd[1]), nrm(hd[2]), nrm(hd[3]), hx[0].x, hx[0].y, hx[0].z);
                }
            }
        }
        if(audit_stats_on())
        {
            // S1.5: the swept CCD result is unused when there are no candidates or alpha_CFL >= temp.
            // 'skip_cfl' is the subset that a surface max-|d| reduction run BEFORE the swept build
            // proves skippable (0.5 sqrt(dHat) / max|d| >= temp), whatever the candidate count.
            ++g_aud_ccd_iters;
            double max_speed = h_ccd_state[3];
            if(h_ccd_cpNum == 0 && surf_vertexNum >= 1)
            {
                static double* d_ms = nullptr;
                if(!d_ms) CUDA_SAFE_CALL(cudaMalloc((void**)&d_ms, sizeof(double)));
                cfl_largestSpeed_DeviceOut(pcg_data.squeue, d_ms);
                CUDA_SAFE_CALL(cudaMemcpy(&max_speed, d_ms, sizeof(double), cudaMemcpyDeviceToHost));
            }
            const double cfl_bound = (max_speed > 0.0) ? 0.5 * sqrt(dHat) / max_speed : 1e300;
            if(h_ccd_cpNum == 0 || !(alpha_CFL < temp_alpha)) ++g_aud_ccd_unused;
            if(cfl_bound >= temp_alpha) ++g_aud_ccd_skip_cfl;
            if(h_ccd_cpNum > 0 && alpha_CFL < temp_alpha && !(temp_alpha > 2.0 * alpha_CFL)) ++g_aud_ccd_deadband;
            if(diag_refine_used) ++g_aud_ccd_refine;
        }

        if(phase_time) CUDA_SAFE_CALL(cudaEventRecord(end2));
        //printf("alpha:  %f\n", alpha);

        // [multi-env P3a] read-only: per-env alpha_CFL spread. The global alpha
        // above is ONE scalar (= min over ALL envs of CCD/CFL feasible step). If
        // per-env maxSpeed differs a lot, the global alpha is dragged by the
        // fastest env -> slower envs forced to over-small steps -> per-env
        // line-search would decouple them. Decides whether per-env alpha is worth
        // building. Gated STIFF_PENV_STATS.
        if(TetMesh.d_point_to_group && TetMesh.h_groups_present
           && surf_vertexNum >= 1 && getenv("STIFF_PENV_STATS"))
        {
            const int NG = active_group_count;
            static double* d_mx = nullptr;
            if(!d_mx) cudaMalloc((void**)&d_mx, kEnvAlphaSlots * sizeof(double));
            cudaMemset(d_mx, 0, NG * sizeof(double));
            int bs = 256, gs = (surf_vertexNum + bs - 1) / bs;
            _per_env_max_cfl<<<gs, bs>>>(TetMesh.d_point_to_group, _moveDir,
                                         _surfVerts, d_mx, surf_vertexNum, NG);
            cudaDeviceSynchronize();
            std::vector<double> hmx(NG);
            cudaMemcpy(hmx.data(), d_mx, NG * sizeof(double), cudaMemcpyDeviceToHost);
            double sq = sqrt(dHat);
            printf("[P3a-cfl] k=%d global_alpha=%.3e per-env alpha_CFL=", k, alpha);
            for(int g = 0; g < NG; ++g) if(hmx[g] > 0.0)
                printf(" g%d=%.3e", g, sq / hmx[g] * 0.5);
            printf("\n");
        }

        // [multi-env S1 Phase B] per-env feasible-alpha substrate (PHYSICS-NEUTRAL).
        // Phase A filled ground+narrow-self; here add refined-self (over the NEW
        // _ccd_collisonPairs) + CFL, then combine per the engine's exact logic:
        //   temp_alpha_env = min(1, ground_env, narrowSelf_env)
        //   if ccd pairs: alpha_env = min(temp_alpha_env, alpha_CFL_env);
        //                 if temp_alpha_env > 2*alpha_CFL_env:
        //                     alpha_env = max(min(temp_alpha_env, refinedSelf_env*ccd_size), alpha_CFL_env)
        // Each CCD term is a direct per-env MIN(alpha), matching the global path.
        // This per-env substrate does not alter the global scalar `alpha`;
        // it only fills the values S2 consumes. Invariant
        // (validated): min_g(m_env_alpha) == global feasibility alpha; N=1 -> one
        // group -> m_env_alpha[g0] == global alpha.
        if(s1_on)
        {
            const int NG = active_group_count, bs = 256;
            _fill_double<<<(NG + bs - 1) / bs, bs>>>(
                m_env_scratch + 2*NG, 1.0, NG);  // refined-alpha region
            CUDA_SAFE_CALL(cudaMemsetAsync(m_env_scratch + 3*NG, 0, 2 * NG * sizeof(double), 0));  // cfl + Newton max regions
            if(h_ccd_cpNum > 0)  // refined-self over NEW _ccd_collisonPairs[0..h_ccd_cpNum)
                _per_env_selfAlpha_min<<<(h_ccd_cpNum+bs-1)/bs, bs>>>(
                    _vertexes, _ccd_collisonPairs, _moveDir, TetMesh.d_point_to_group,
                    m_env_scratch + 2*NG, slackness_m, h_ccd_cpNum, NG,
                    getenv("STIFF_CCD_CANON") ? m_d_vloc : nullptr,
                    m_ccd_alpha_invalid,
                    kCcdInvalidPerEnvRefined,
                    m_ccd_refined_invalid + 1);
            _per_env_max_cfl<<<(surf_vertexNum+bs-1)/bs, bs>>>(
                TetMesh.d_point_to_group, _moveDir, _surfVerts, m_env_scratch + 3*NG,
                surf_vertexNum, NG);
            _per_env_max_move<<<(vertexNum+bs-1)/bs, bs>>>(
                TetMesh.d_point_to_group, _moveDir, m_env_scratch + 4*NG,
                vertexNum, NG);
            // [perf] DEVICE-SIDE per-env alpha + freeze (no cudaDeviceSynchronize, no 5x256 D2H, no
            // host loop, no H2D) — writes m_env_alpha directly + one 3-int D2H
            // (two freeze counters and the already-needed CCD status word).
            // Bit-identical to the host loop (same per-env formulas). Host path kept only under a
            // diagnostic flag.
            const double _sq_    = sqrt(dHat);
            const double _thrcv_ = getenv("STIFF_DECOUPLE_THRESH") ? ((newton_velocity_tol > 0.0) ? (newton_velocity_tol * IPC_dt) : sqrt(Newton_solver_threshold * Newton_solver_threshold * thr_bbox2 * IPC_dt * IPC_dt)) : 0.0;
            const bool _s1diag_ = getenv("STIFF_PENV_STATS") || getenv("STIFF_A0_DUMP")
                               || getenv("STIFF_S1_DEBUG") || getenv("STIFF_ALPHA_DBG")
                               || semi_implicit_enabled;
            if(!_s1diag_)
            {
                static int* d_env_cnt = nullptr;
                if(!d_env_cnt)
                    CUDA_SAFE_CALL(cudaMalloc((void**)&d_env_cnt, 4 * sizeof(int)));
                CUDA_SAFE_CALL(cudaMemsetAsync(d_env_cnt, 0, 4 * sizeof(int)));
                if(m_d_env_dirnan)
                    CUDA_SAFE_CALL(cudaMemcpyAsync(
                        d_env_cnt + 3, m_d_env_dirnan + kEnvAlphaSlots,
                        sizeof(int), cudaMemcpyDeviceToDevice, 0));
                _per_env_alpha_compute<<<(NG + bs - 1) / bs, bs>>>(
                    m_env_alpha, m_env_scratch, NG, _sq_, 1.0, (h_ccd_cpNum > 0) ? 1 : 0,
                    temp_alpha, alpha_CFL, getenv("STIFF_DECOUPLE_THRESH") ? 1 : 0,
                    getenv("STIFF_NO_REFINE") ? 1 : 0, _thrcv_,
                    d_env_bbox2, Newton_solver_threshold * IPC_dt, newton_velocity_tol * IPC_dt,
                    m_ccd_refined_invalid + 1,
                    m_ccd_alpha_invalid,
                    d_env_cnt,
                    m_d_env_quarantined,
                    use_dev_telem ? m_d_env_status : nullptr,
                    use_dev_telem ? m_d_env_frozen_iter : nullptr,
                    (int)k,
                    env_newton_iter_cap);
                int _hc_[4] = {0, 0, 0, 0};
                CUDA_SAFE_CALL(cudaMemcpy(
                    _hc_, d_env_cnt, 4 * sizeof(int), cudaMemcpyDeviceToHost));
                if(_hc_[3] != 0 && m_d_env_dirnan)
                {
                    std::vector<int> hnan(NG);
                    CUDA_SAFE_CALL(cudaMemcpy(hnan.data(), m_d_env_dirnan,
                                              NG * sizeof(int), cudaMemcpyDeviceToHost));
                    for(int g = 0; g < NG; ++g)
                        if(hnan[g] && (m_env_quarantined.empty() || !m_env_quarantined[g]))
                            quarantineEnv(g, -1, 0.0);
                }
                throwForInvalidCcdMask(_hc_[2], "per-env CCD reduction");
                m_env_alpha_valid = true;
                all_env_frozen    = (_hc_[0] > 0 && _hc_[1] == _hc_[0]);
            }
            else
            {
            _promote_per_env_refined_invalid<<<(NG + bs - 1) / bs, bs>>>(
                m_env_scratch,
                NG,
                (h_ccd_cpNum > 0) ? 1 : 0,
                _sq_,
                temp_alpha,
                alpha_CFL,
                getenv("STIFF_DECOUPLE_THRESH") ? 1 : 0,
                getenv("STIFF_NO_REFINE") ? 1 : 0,
                m_ccd_refined_invalid + 1,
                m_ccd_alpha_invalid);
            cudaDeviceSynchronize();
            throwIfInvalidCcdAlpha("per-env CCD reduction");
            std::vector<double> hg(NG), hs(NG), hr(NG), hmx(NG), hnm(NG);
            // [semi-implicit beta timing fix] update beta_g from the PREVIOUS
            // iteration's ACCEPTED per-env alpha (m_env_alpha still holds it —
            // this S1 pass overwrites it further below), not from this
            // iteration's pre-line-search candidate. Candidate-based decay
            // overestimated progress whenever backtracking halved the step
            // (audit leftover #5). Threshold crossing only arms a freeze flag
            // consumed in the loop below (freeze-next semantics).
            static std::vector<char> semi_freeze_next;
            if(semi_implicit_enabled && (int)k >= semi_implicit_min_iter + 1)
            {
                std::vector<double> h_acc(NG);
                cudaMemcpy(h_acc.data(), m_env_alpha, NG*sizeof(double), cudaMemcpyDeviceToHost);
                if((int)semi_freeze_next.size() < NG) semi_freeze_next.assign(NG, 0);
                for(int g = 0; g < NG; ++g)
                {
                    if(m_env_status[g] != 0) continue;         // already frozen/diverged
                    semi_beta_env[g] *= std::max(0.0, 1.0 - h_acc[g]);
                    if(semi_beta_env[g] <= semi_implicit_beta_tol)
                        semi_freeze_next[g] = 1;
                }
            }
            else if((int)semi_freeze_next.size() < NG)
                semi_freeze_next.assign(NG, 0);
            if((int)k == 0) std::fill(semi_freeze_next.begin(), semi_freeze_next.end(), 0);
            cudaMemcpy(hg.data(),  m_env_scratch + 0*NG, NG*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(hs.data(),  m_env_scratch + 1*NG, NG*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(hr.data(),  m_env_scratch + 2*NG, NG*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(hmx.data(), m_env_scratch + 3*NG, NG*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(hnm.data(), m_env_scratch + 4*NG, NG*sizeof(double), cudaMemcpyDeviceToHost);
            const double sq       = sqrt(dHat);
            const double ccd_size = 1.0;
            const bool   have_ccd = (h_ccd_cpNum > 0);
            double       min_env  = 1e30, max_env = 0.0;
            int          n_env    = 0, n_frozen = 0;
            for(int g = 0; g < NG; ++g)
            {
                bool present = hnm[g] > 0.0
                            || (!h_env_bbox2.empty() && h_env_bbox2[g] > 0.0);
                if(!present) continue;
                double ta = std::min(hg[g], hs[g]);  // direct temp_alpha_env
                double a = ta;
                if(have_ccd && hmx[g] > 0.0)
                {
                    double acfl = sq / hmx[g] * 0.5;
                    a = std::min(ta, acfl);
                    // The refinement GATE: the engine gates on the GLOBAL temp_alpha/alpha_CFL,
                    // which makes env_0's branch decision (enter refined CCD or not) depend on the
                    // MATES (global temp_alpha = min over all envs) → BREAKS batch-invariance: at a
                    // frame where global temp_alpha diverges across batches, env_0 enters refinement
                    // in one batch but not the other → env_0's feasible alpha differs → drift →
                    // chaos amplifies. STIFF_DECOUPLE_THRESH gates per-env (ta_g vs acfl_g) so env_0's
                    // branch depends only on env_0 (batch-invariant). Off → exact engine behavior.
                    // [decouple TEST] STIFF_NO_REFINE: skip refinement entirely (env0's a=min(ta,acfl)
                    // → fully per-env/batch-invariant; hr — built from global-temp_alpha CCD pairs — is
                    // the confirmed last leak). isIntersected safety net in lineSearch catches any
                    // resulting penetration. Used to verify hr is the only remaining batch-coupling.
                    double gate_lhs = getenv("STIFF_DECOUPLE_THRESH") ? ta   : temp_alpha;
                    double gate_rhs = getenv("STIFF_DECOUPLE_THRESH") ? acfl : alpha_CFL;
                    if(!getenv("STIFF_NO_REFINE") && gate_lhs > 2.0 * gate_rhs)
                    {
                        a = std::min(ta, hr[g] * ccd_size);
                        a = std::max(a, acfl);
                    }
                }
                h_env_alpha[g] = a;
                // [decouple] FREEZE env g once IT has converged (per-env max-move < the per-env Newton
                // threshold), so env g stops stepping at ITS OWN convergence iter — NOT the global loop
                // count. The merged Newton loop runs a BATCH-DEPENDENT number of iters (harder mates →
                // more iters: measured A=13 vs B=16 at frame0); during the extra iters an already-
                // converged env's ABD (dq small but nonzero) keeps stepping → its gripper/arm pose
                // drifts batch-dependently → FEM-pin seed. Freezing at the env's own convergence makes
                // env g's total steps batch-invariant. Block-diagonal per-env solve ⇒ monotonic ⇒ no
                // re-activation needed. Gated STIFF_DECOUPLE_THRESH.
                if(getenv("STIFF_DECOUPLE_THRESH"))
                {
                    double thr_cv = (newton_velocity_tol > 0.0)
                        ? (newton_velocity_tol * IPC_dt)
                        : ((!h_env_bbox2.empty() && h_env_bbox2[g] > 0.0)
                               ? Newton_solver_threshold * IPC_dt * sqrt(h_env_bbox2[g])   // [env-scale] own bbox
                               : sqrt(Newton_solver_threshold * Newton_solver_threshold * thr_bbox2 * IPC_dt * IPC_dt));
                    if(hnm[g] < thr_cv) h_env_alpha[g] = 0.0;
                }
                // [per-env productization] quarantine + budget, evaluated per iter
                // (no latch needed: NaN persists, k only grows).
                if(!m_env_quarantined.empty() && g < (int)m_env_quarantined.size()
                   && m_env_quarantined[g])
                {   // [iron-law] persistently quarantined env: pin it in EVERY
                    // iteration of EVERY later solve. Checked OUTSIDE the
                    // alpha!=0 gate — the direction-zero pass makes a
                    // quarantined env's max-move 0, so the convergence freeze
                    // above zeroes its alpha first and would otherwise mislabel
                    // it status 1 (converged); status 3 must win the telemetry.
                    h_env_alpha[g] = 0.0;
                    if(m_env_status[g] != 3)
                    {
                        m_env_status[g] = 3;
                        if(m_env_frozen_iter[g] < 0)
                            m_env_frozen_iter[g] = (int)k;
                    }
                }
                else if(h_env_alpha[g] != 0.0)
                {
                    if(std::isnan(hnm[g]) || std::isinf(hnm[g]))
                    {   // diverged env: freeze it so its NaN cannot poison the batch
                        h_env_alpha[g] = 0.0;
                        if(m_env_status[g] < 2)
                        {
                            m_env_status[g]      = 3;
                            m_env_frozen_iter[g] = (int)k;
                            printf("  [per-env] env %d DIVERGED (NaN/inf max-move) at iter %d -> frozen\n",
                                   g, (int)k);
                        }
                    }
                    else if(env_newton_iter_cap > 0 && (int)k + 1 >= env_newton_iter_cap)
                    {   // per-env iteration budget: give up on THIS env only
                        h_env_alpha[g] = 0.0;
                        if(m_env_status[g] < 2)
                        {
                            m_env_status[g]      = 2;
                            m_env_frozen_iter[g] = (int)k;
                            printf("  [per-env] env %d TIMEOUT (cap=%d) at iter %d -> frozen\n",
                                   g, env_newton_iter_cap, (int)k);
                        }
                    }
                    else if(semi_implicit_enabled && semi_freeze_next[g])
                    {   // [semi-implicit per-env, beta timing fix] the freeze flag
                        // was armed from the PREVIOUS iteration's accepted alpha
                        // (see the beta update above the loop); consume it here.
                        h_env_alpha[g] = 0.0;
                        if(m_env_status[g] == 0)
                        {
                            m_env_status[g]      = 1;   // converged (semi-implicit accept)
                            m_env_frozen_iter[g] = (int)k;
                        }
                    }
                }
                if(h_env_alpha[g] == 0.0) ++n_frozen;   // [decouple] per-env converged (frozen)
                if(h_env_alpha[g] == 0.0 && m_env_frozen_iter[g] < 0)
                {   // [per-env productization] first freeze = convergence iter
                    m_env_frozen_iter[g] = (int)k;
                    if(m_env_status[g] == 0) m_env_status[g] = 1;
                }
                min_env = std::min(min_env, a);
                max_env = std::max(max_env, a);
                ++n_env;
                if(getenv("STIFF_A0_DUMP") && g == 0
                   && (!getenv("STIFF_DUMP_FRAME") || g_dec_frame == atoi(getenv("STIFF_DUMP_FRAME"))))
                {   // [decouple] env0 per-iter: applied alpha (h_env_alpha[g], post-freeze) + hmx (max-move) + frozen?
                    double thr_cv = ((newton_velocity_tol > 0.0) ? (newton_velocity_tol * IPC_dt) : sqrt(Newton_solver_threshold * Newton_solver_threshold * thr_bbox2 * IPC_dt * IPC_dt));
                    printf("[a0] frame=%d k=%d a_applied=%.17e a_feasible=%.17e "
                           "newtonMax=%.17e cflMax=%.17e thr_cv=%.6e frozen=%d\n",
                           g_dec_frame, (int)k, h_env_alpha[g], a, hnm[g], hmx[g],
                           thr_cv, (int)(h_env_alpha[g] == 0.0));
                }
                if(getenv("STIFF_S1_DEBUG") && alpha > 0.99 && a < 0.9)
                    printf("  [S1-dbg] g%d a=%.4e ta=%.4e ground=%.4e narrow=%.4e "
                           "refined=%.4e acfl=%.4e ccdN=%d alphaCFLglob=%.4e (global=%.4e)\n",
                           g, a, ta, hg[g], hs[g], hr[g], have_ccd?sq/hmx[g]*0.5:9.99,
                           (int)h_ccd_cpNum, alpha_CFL, alpha);
            }
            // [env-det dbg] cross-env alpha mismatch (STIFF_ALPHA_DBG): pin the component that differs.
            if(getenv("STIFF_ALPHA_DBG") && NG >= 2 && hmx[0] > 0.0 && hmx[1] > 0.0
               && (h_env_alpha[0] != h_env_alpha[1] || hg[0] != hg[1] || hs[0] != hs[1]
                   || hr[0] != hr[1] || hmx[0] != hmx[1]))
            {
                static int _ad = 0;
                if(_ad++ < 12)
                    printf("[alpha-dbg] a0=%.17e a1=%.17e | hg %.17e/%.17e hs %.17e/%.17e "
                           "hr %.17e/%.17e hmx %.17e/%.17e ccdN=%d\n",
                           h_env_alpha[0], h_env_alpha[1], hg[0], hg[1], hs[0], hs[1],
                           hr[0], hr[1], hmx[0], hmx[1], (int)h_ccd_cpNum);
            }
            CUDA_SAFE_CALL(cudaMemcpy(m_env_alpha, h_env_alpha.data(),
                                      NG * sizeof(double), cudaMemcpyHostToDevice));
            m_env_alpha_valid = true;  // m_env_alpha fresh -> lineSearch may use it
            // [decouple] all present envs per-env frozen (converged)? → drives the loop-exit override
            // so the loop runs until env_0 (and every env) reaches ITS OWN convergence, batch-independent.
            all_env_frozen = (n_env > 0 && n_frozen == n_env);
            if(getenv("STIFF_PENV_STATS"))
                printf("[S1-envalpha] k=%d global_alpha=%.6e min_env=%.6e max_env=%.6e "
                       "n_env=%d rel=%.2e (neutral-check; headroom=max_env/global)\n",
                       k, alpha, min_env, max_env, n_env,
                       fabs(alpha - min_env) / std::max(alpha, 1e-30));
            }   // [perf] end diagnostic host path
        }

        // The current move direction has just been tested against every environment's Newton
        // threshold. Exit immediately, exactly like the merged path, rather than performing a
        // full zero-active assembly/solve on the next iteration.
        if(getenv("STIFF_DECOUPLE_THRESH") && m_env_alpha_valid
           && all_env_frozen && k && drive_ratio >= 1.0)
        {
            destroy_iteration_events();
            break;
        }

        // [S4-dev] derive next iter's active mask from the freeze decision already on device
        // (m_env_alpha == 0 ⇔ env converged this iter). Zero D2H — replaces the S4 host detection.
        // Frozen set is final here: the S3 per-env backtrack only halves nonzero alphas (never → 0).
        if(s4_dev_mask && m_env_alpha_valid)
            _mask_from_env_alpha<<<(active_group_count + 255) / 256, 256>>>(
                m_env_active, m_env_alpha, active_group_count);

        if(phase_time)
            CUDA_SAFE_CALL(cudaEventRecord(e2b));  // end S1 per-env-alpha / start lineSearch
        double alpha_before_line_search = alpha;
        if(merged_diag_sample)
        {
            std::vector<double3> positions(vertexNum), directions(vertexNum);
            std::vector<int> body_ids(vertexNum);
            std::vector<uint32_t> surface_ids(surf_vertexNum);
            CUDA_SAFE_CALL(cudaMemcpy(positions.data(), _vertexes,
                                      vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(directions.data(), _moveDir,
                                      vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(body_ids.data(), _point_body_id,
                                      vertexNum * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(surface_ids.data(), _surfVerts,
                                      surf_vertexNum * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            double3 normal;
            double offset;
            CUDA_SAFE_CALL(cudaMemcpy(
                &normal, _groundNormal, sizeof(double3), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(
                &offset, _groundOffset, sizeof(double), cudaMemcpyDeviceToHost));

            int max_vertex = -1;
            double max_component = -1.0;
            for(int vertex = 0; vertex < static_cast<int>(vertexNum); ++vertex)
            {
                const double3& direction = directions[vertex];
                const double component = std::max(
                    std::max(fabs(direction.x), fabs(direction.y)), fabs(direction.z));
                if(component > max_component)
                {
                    max_component = component;
                    max_vertex = vertex;
                }
            }

            int limiting_vertex = -1;
            double limiting_alpha = 1.0;
            double limiting_distance = 0.0;
            double limiting_coefficient = 0.0;
            for(uint32_t vertex : surface_ids)
            {
                const double3& position = positions[vertex];
                const double3& direction = directions[vertex];
                const double distance = normal.x * position.x + normal.y * position.y
                                      + normal.z * position.z - offset;
                const double coefficient = normal.x * direction.x + normal.y * direction.y
                                         + normal.z * direction.z;
                if(distance > 0.0 && coefficient > 0.0)
                {
                    const double candidate = std::min(
                        1.0, slackness_a * (distance / coefficient));
                    if(candidate < limiting_alpha)
                    {
                        limiting_alpha = candidate;
                        limiting_vertex = static_cast<int>(vertex);
                        limiting_distance = distance;
                        limiting_coefficient = coefficient;
                    }
                }
            }
            const double3 max_direction = max_vertex >= 0
                                              ? directions[max_vertex]
                                              : make_double3(0.0, 0.0, 0.0);
            printf("[merged-alpha-detail] frame=%d k=%d maxV=%d maxB=%d "
                   "maxDir=(%.17e,%.17e,%.17e) groundV=%d groundB=%d "
                   "groundAlpha=%.17e groundDist=%.17e groundCoef=%.17e\n",
                   s_dec_frame,
                   (int)k,
                   max_vertex,
                   max_vertex >= 0 ? body_ids[max_vertex] : -1,
                   max_direction.x,
                   max_direction.y,
                   max_direction.z,
                   limiting_vertex,
                   limiting_vertex >= 0 ? body_ids[limiting_vertex] : -1,
                   limiting_alpha,
                   limiting_distance,
                   limiting_coefficient);
        }
        if(liq_completion) g_ls_budget_override = 3;
        static const bool s_no_converged_skip = [] {
            const char* e = getenv("STIFF_NO_CONVERGED_SKIP");
            return e && e[0] && e[0] != '0';
        }();
        static const bool s_no_semi_skip = [] {
            const char* e = getenv("STIFF_NO_SEMI_SKIP_ENERGY");
            return e && e[0] && e[0] != '0';
        }();
        const bool semi_decoupled_pre = getenv("STIFF_DECOUPLE_THRESH") && m_env_alpha_valid;
        const bool semi_will_exit =
            !s_no_semi_skip && semi_implicit_enabled && !semi_decoupled_pre
            && (k >= semi_implicit_min_iter) && (drive_ratio >= 1.0)
            && (alpha >= 1.0) && (semi_beta * fmax(0.0, 1.0 - alpha) <= semi_implicit_beta_tol);
        const bool converged_skip_energy =
            !s_no_converged_skip && current_global_exit && !liq_completion
            && !m_liquid && !s1_on && !m_perenv_bvh && (g_ls_budget_override == 0)
            && (s_exit_beta < 0.0)
            && ((gradVanish && (drive_ratio >= 1.0)) || semi_will_exit)
            && std::isfinite(iter_axis_max_disp)
            && (alpha >= 1.0)
            && !getenv("STIFF_DEVICE_LINESEARCH_VALIDATE")
            && !getenv("STIFF_ENERGY_VALIDATE")
            && !getenv("STIFF_VALIDATE_E0_REUSE");
        lineSearch(TetMesh, alpha, alpha_CFL, converged_skip_energy);
        g_ls_budget_override = 0;
        // [v0.9.5 PR2] Track accumulated per-axis drift for cross-Newton / cross-frame superset reuse.
        if(m_ls_superset_valid && m_ls_superset_reused)
        {
            if(std::isfinite(alpha) && std::isfinite(iter_axis_max_disp) && iter_axis_max_disp >= 0.0)
                m_ls_superset_drift += fabs(alpha) * iter_axis_max_disp;
            else
                invalidateLsSuperset();
        }
        else if(m_ls_superset_valid)
        {
            if(std::isfinite(alpha) && alpha >= 0.0 && alpha <= m_ls_superset_max_alpha)
                m_ls_superset_drift = 0.0;
            else
                invalidateLsSuperset();
        }
        if(liq_completion)
        {
            ++s_split_n; s_split_sum += alpha;
            if(g_ls_reverted) ++s_split_revert;
        }

        if(merged_diag_sample)
            printf("[merged-alpha] frame=%d k=%d move=%.17e thr=%.17e "
                   "ground=%.17e narrow=%.17e narrowN=%d temp=%.17e "
                   "ccdN=%d cfl=%.17e refined=%.17e refine=%d "
                   "preLS=%.17e postLS=%.17e lsRatio=%.17e cp=%d gp=%d\n",
                   s_dec_frame, (int)k, distToOpt_PN, _newton_thr,
                   diag_ground_alpha, diag_narrow_alpha, diag_narrow_pairs, temp_alpha,
                   (int)h_ccd_cpNum, alpha_CFL, diag_refined_alpha, (int)diag_refine_used,
                   alpha_before_line_search, alpha,
                   alpha_before_line_search > 0.0 ? alpha / alpha_before_line_search : 0.0,
                   (int)h_cpNum[0], (int)h_gpNum);

        if(merged_diag_sample && m_liquid && m_liquid->particle_slot_base >= 0)
        {   // [step-split] (2026-11-13) the direction this iteration applies, split into the solids (rows below the liquid node slots)
            // and the liquid as its particles see it (unscaled), next to the exit threshold and the step size actually taken
            const int    nb = m_liquid->node_slot_base, pb = m_liquid->particle_slot_base, npq = m_liquid->n_particles;
            const double ms = calcMinMovement(_moveDir, pcg_data.squeue, nb);
            const double3* mdp = m_liquid->scaled_movedir(_moveDir, vertexNum);
            const double sc = (mdp != _moveDir) ? fmax(m_liquid->P.conv_scale, 1e-30) : 1.0;
            const double ml = calcMinMovement(mdp + pb, pcg_data.squeue, npq) / sc;
            printf("[step-split] frame=%d k=%d%s solid_move=%.4e liquid_particle_move=%.4e (g dt^2 = %.4e) thr=%.4e liquid_thr=%.4e "
                   "alpha_ccd=%.4e (narrow: solid pairs %.4e, liquid pairs %.4e) alpha_cfl=%.4e alpha_preLS=%.4e alpha=%.4e local_limited=%d\n",
                   s_dec_frame, (int)k, liq_completion ? " COMPLETION" : "", ms, ml, 9.81 * IPC_dt * IPC_dt, _newton_thr, _newton_thr / sc,
                   temp_alpha, diag_alpha_solid, diag_alpha_liq, alpha_CFL, alpha_before_line_search, alpha, diag_local_limited);
        }
        if(!liq_completion) exit_beta *= fmax(0.0, 1.0 - alpha);
        if(s_liq_split > 0 && m_liquid && !liq_completion && m_liquid->node_slot_base >= 0 && alpha < s_liq_split_alpha
           && (s_liq_split >= 2 || k == 0))
        {
            liq_split_pending = true;
            liq_split_scale   = 1.0 - alpha;
        }
        if(s_liq_split > 0 && s_dec_frame % 200 == 0 && s_dec_frame != s_split_last_report && s_split_n > 0)
        {
            printf("[liquid] split step: %lld completion sub-steps so far, mean step size %.3f, %lld undone (frame %d)\n",
                   s_split_n, s_split_sum / (double)s_split_n, s_split_revert, s_dec_frame);
            s_split_last_report = s_dec_frame;
        }
        if(phase_time) CUDA_SAFE_CALL(cudaEventRecord(end3));
        postLineSearch(TetMesh, alpha);
        //computeGradientAndHessian(TetMesh);
        if(phase_time)
        {
            CUDA_SAFE_CALL(cudaEventRecord(end4));
            // Waiting for the final timing event is sufficient; avoid stalling
            // unrelated streams even in diagnostic mode.
            CUDA_SAFE_CALL(cudaEventSynchronize(end4));
            float time00 = 0, time11 = 0, time22 = 0, time33 = 0, time44 = 0;
            CUDA_SAFE_CALL(cudaEventElapsedTime(&time00, start, end0));
            CUDA_SAFE_CALL(cudaEventElapsedTime(&time11, end0, end1));
            CUDA_SAFE_CALL(cudaEventElapsedTime(&time22, end1, end2));
            CUDA_SAFE_CALL(cudaEventElapsedTime(&time33, end2, end3));
            CUDA_SAFE_CALL(cudaEventElapsedTime(&time44, end3, end4));
            {   // time3 sub-split: S1 per-env alpha vs lineSearch
                float t3a = 0, t3b = 0;
                CUDA_SAFE_CALL(cudaEventElapsedTime(&t3a, end2, e2b));
                CUDA_SAFE_CALL(cudaEventElapsedTime(&t3b, e2b, end3));
                g_t3_s1_ms += t3a;
                g_t3_ls_ms += t3b;
            }
            time0 += time00;
            time1 += time11;
            time2 += time22;
            time3 += time33;
            time4 += time44;
            destroy_iteration_events();
        }
        totalTimeStep += alpha;

        // Semi-implicit early exit (ref: arXiv 2512.12151, Algorithm 1)
        // beta tracks cumulative line-search progress; when alpha≈1 (good step),
        // beta decays fast -> early exit.  When alpha is small, beta stays large.
        // [semi-implicit x multi-env] beta/alpha are GLOBAL. Under the per-env
        // decoupled exit (DECOUPLE_THRESH) a global early break would re-couple the
        // batch: one env's good steps cut off still-unconverged mates at a
        // batch-dependent iter — the exact drift DECOUPLE_THRESH exists to prevent.
        // The decoupled path therefore ignores the semi-implicit exit (its per-env
        // frozen check already exits as soon as every env converged). A true per-env
        // beta belongs with the per-env productization work.
        const bool semi_decoupled = getenv("STIFF_DECOUPLE_THRESH") && m_env_alpha_valid;
        if(semi_implicit_enabled && semi_decoupled)
        {
            static bool noted = false;
            if(!noted)
            {
                printf("  [semi-implicit] NOTE: per-env decoupled exit active -> "
                       "beta runs PER-ENV (each env freezes at its own beta<=tol); "
                       "the global early exit is disabled.\n");
                noted = true;
            }
        }
        if(semi_implicit_enabled && k >= semi_implicit_min_iter && !semi_decoupled
           && drive_ratio >= 1.0)  // [drive-substep] ramp not done -> no early exit
        {
            if(TetMesh.h_groups_present)  // [N=1 guard] p2g is allocated (all -1) even single-env
            {   // multi-env scene, merged exit: legal but batch-coupled — say so once.
                static bool warned = false;
                if(!warned)
                {
                    printf("  [semi-implicit] WARNING: multi-env scene with a GLOBAL "
                           "semi-implicit exit — every env stops at the same Newton "
                           "iter, so a fast env can terminate a still-unconverged "
                           "mate (batch-coupled result). For per-env convergence "
                           "run with STIFF_DECOUPLE_THRESH=1 STIFF_PERENV_ALPHA=1.\n");
                    warned = true;
                }
            }
            semi_beta *= fmax(0.0, 1.0 - alpha);  // clamp: alpha>1 must not flip beta's sign
            if(semi_beta <= semi_implicit_beta_tol)
            {
                if(g_gipc_log_level >= 1 || getenv("STIFF_SEMI_LOG"))
                    printf("  [semi-implicit] early exit at Newton iter %d (beta=%.6e, tol=%.6e)\n",
                           k, semi_beta, semi_implicit_beta_tol);
                k++;
                break;
            }
        }
        if(converged_skip_energy)
        {
            k++;
            break;
        }
    }
    // [multi-env S4] clear the linear-system mask so later/other solves are unmasked
    if(s4_mask_on) m_global_linear_system->set_env_mask(nullptr, nullptr, 0);
    if(use_dev_telem && !semi_implicit_enabled && m_d_env_frozen_iter && m_d_env_status
       && active_group_count > 0)
    {
        CUDA_SAFE_CALL(cudaMemcpy(m_env_frozen_iter.data(), m_d_env_frozen_iter,
                                  active_group_count * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(m_env_status.data(), m_d_env_status,
                                  active_group_count * sizeof(int), cudaMemcpyDeviceToHost));
    }
    // Diagnostic strict contract: exhausting the budget is not a verified
    // Newton convergence. The last update may have converged, but another
    // direction evaluation is needed to establish that. Never commit a frame
    // as successful merely because the iteration loop ran out of budget.
    // Opt-in while validating the candidate; does not alter accepted solves.
    const char* fail_on_cap = getenv("STIFF_NEWTON_FAIL_ON_CAP");
    if(k >= iterCap && fail_on_cap && atoi(fail_on_cap) != 0)
    {
        fprintf(stderr, "[solver-newton-cap] frame=%d updates=%d cap=%d; convergence unverified\n",
                s_dec_frame, k, iterCap);
        throw std::runtime_error(
            "Newton iteration budget exhausted without verified convergence; refusing to commit the frame");
    }
    //iterV.push_back(k);
    //std::ofstream outiter("iterCount.txt");
    //for(int ii = 0; ii < iterV.size(); ii++)
    //{
    //    outiter << iterV[ii] << std::endl;
    //}
    //outiter.close();
    if(g_gipc_log_level >= 1)
        printf("\n\n      Kappa: %f                               iteration k:  %d\n", Kappa, k);
    // [phase-time] cumulative GPU ms per phase (across frames). time0=Hessian/grad assembly,
    // time1=PCG linear solve, time2=CCD-BVH build, time3=line-search(+per-env alpha), time4=κ update.
    // Compare modes to localize the isolated/strict slowdown. Also reports Newton iters this frame.
    if(getenv("STIFF_AUDIT_BVH"))
    {
        unsigned long long c[24];
        get_bvh_cnt(c);
        reset_bvh_cnt();
        printf("[audit-bvh] vfDCD push %llu leaf %llu body-ok %llu narrow %llu | eeDCD push %llu leaf %llu body-ok %llu adj %llu dedup %llu narrow %llu"
               " | vfCCD push %llu leaf %llu body-ok %llu emit %llu | eeCCD push %llu leaf %llu body-ok %llu adj %llu dedup %llu emit %llu\n",
               c[0], c[1], c[2], c[5], c[6], c[7], c[8], c[9], c[10], c[11],
               c[12], c[13], c[14], c[17], c[18], c[19], c[20], c[21], c[22], c[23]);
        // [audit A3 tail] per-thread work: histogram of pushes, per-kind maxima, heaviest threads
        static unsigned int       recs[256 * 8];
        unsigned int              h[32];
        unsigned long long        m[16];
        const unsigned int        nrec = get_bvh_tail(h, m, recs);
        reset_bvh_tail();
        static const char* kn[4] = {"vfDCD", "eeDCD", "vfCCD", "eeCCD"};
        printf("[audit-bvh-tail]");
        for(int q = 0; q < 4; ++q)
            printf(" | %s threads %u hist %u/%u/%u/%u/%u/%u/%u max push %llu (prim %llu) leaf %llu (prim %llu) ok %llu narrow %llu (prim %llu)",
                   kn[q], h[q * 8 + 7], h[q * 8 + 0], h[q * 8 + 1], h[q * 8 + 2], h[q * 8 + 3], h[q * 8 + 4], h[q * 8 + 5], h[q * 8 + 6],
                   m[q * 4 + 0] >> 32, m[q * 4 + 0] & 0xffffffffull, m[q * 4 + 1] >> 32, m[q * 4 + 1] & 0xffffffffull,
                   m[q * 4 + 2] >> 32, m[q * 4 + 3] >> 32, m[q * 4 + 3] & 0xffffffffull);
        printf(" | tail %u\n", nrec);
        const unsigned int nr = nrec < 256u ? nrec : 256u;
        std::vector<int> order(nr);
        for(unsigned int i = 0; i < nr; ++i) order[i] = (int)i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return recs[a * 8 + 2] > recs[b * 8 + 2]; });
        for(unsigned int i = 0; i < nr && i < 8u; ++i)
        {
            const unsigned int* r = recs + order[i] * 8;
            float len; memcpy(&len, &r[7], sizeof(float));
            printf("[audit-bvh-tail-rec] %s prim %u push %u leaf %u ok %u narrow %u body %d len %.2f mm\n",
                   kn[r[0] & 3u], r[1], r[2], r[3], r[4], r[5], (int)r[6], 1000.0f * len);
        }
    }
    if(audit_stats_on())
        printf("[audit] newton %d | ls calls %d trials %d max %d | ccd iters %d unused %d skip_cfl %d deadband %d refine %d"
               " | k0_exit %d | pairs max %lld pinned max %lld | liq expanded max %lld contact particles max %lld | kappa %.4e"
               " | pcg solves %lld build %.2f solve %.2f (setup %.2f iter %.2f) ms"
               " | ls-split step %.2f bvh %.2f cp %.2f e %.2f ms\n",
               k, g_aud_ls_calls, g_aud_ls_trials, g_aud_ls_max_trials, g_aud_ccd_iters, g_aud_ccd_unused,
               g_aud_ccd_skip_cfl, g_aud_ccd_deadband, g_aud_ccd_refine, g_aud_k0_exit, g_aud_pairs_max,
               g_aud_pin_pairs_max, g_aud_liq_exp_max, g_aud_liq_cpart_max, Kappa, g_pcg_solves, g_pcg_build_ms, g_pcg_solve_ms, g_pcg_setup_ms,
               g_pcg_iter_ms, g_aud_ls_step_ms, g_aud_ls_bvh_ms, g_aud_ls_cp_ms, g_aud_ls_e_ms);
    if(getenv("STIFF_PHASE_TIME"))
        printf("[phase-time cum-ms] Hess=%.0f PCG=%.0f ccdBVH=%.0f lineSearch=%.0f kappaUpd=%.0f | ls-split[s1=%.0f ls=%.0f] ls-inner[e=%.0f bvh=%.0f cp=%.0f step=%.0f] | this-frame-newton-iters=%d cum-pcg-iters=%lld\n",
               time0, time1, time2, time3, time4, g_t3_s1_ms, g_t3_ls_ms,
               g_ls_e_ms, g_ls_bvh_ms, g_ls_cp_ms, g_ls_step_ms, k, (long long)total_Cg_count);
    if(m_global_linear_system)
        total_Cg_count += m_global_linear_system->flush_pending_iters();
    return k;
}


void GIPC::snapshotFrictionForce(device_TetraData& TetMesh)
{
#ifdef USE_FRICTION
    m_have_fric_snap = false;
    if(h_cpNum_last[0] <= 0 && h_gpNum_last <= 0)
        return;
    const int nv = (int)vertexNum;
    if(nv > m_fric_snap_cap)
    {
        if(m_d_fric_force_snap)
            cudaFree(m_d_fric_force_snap);
        CUDA_SAFE_CALL(cudaMalloc(&m_d_fric_force_snap, (size_t)nv * sizeof(double3)));
        m_fric_snap_cap = nv;
    }
    CUDA_SAFE_CALL(cudaMemsetAsync(m_d_fric_force_snap, 0, (size_t)nv * sizeof(double3)));
    static const bool s_det_grad_snap =
        (getenv("STIFF_SPMV_DET") != nullptr) || (getenv("STIFF_DIAG_BINNED_GRAD") != nullptr);
    if(s_det_grad_snap)
    {
        zeroBinnedGrad();
        calFrictionGradient(m_d_fric_force_snap, TetMesh);
        combineBinnedGrad(m_d_fric_force_snap);
    }
    else
    {
        set_binned_on(0);
        set_det_reduce(0);
        calFrictionGradient(m_d_fric_force_snap, TetMesh);
    }
    m_have_fric_snap = true;
#else
    (void)TetMesh;
#endif
}

void GIPC::updateVelocities(device_TetraData& TetMesh)
{
    int numbers = vertexNum;
    if(numbers <= 0)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _updateVelocities<<<blockNum, threadNum>>>(
        TetMesh.vertexes, TetMesh.o_vertexes, TetMesh.velocities, TetMesh.BoundaryType, IPC_dt, numbers);

    m_abd_system->update_velocity(*m_abd_sim_data);
}

void GIPC::updateBoundary(device_TetraData& TetMesh, double alpha)
{
    int numbers = vertexNum;
    if(numbers <= 0)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _updateBoundary<<<blockNum, threadNum>>>(
        TetMesh.vertexes, TetMesh.BoundaryType, _moveDir, alpha, numbers);
}

void GIPC::updateBoundaryMoveDir(device_TetraData& TetMesh, double alpha, int fid)
{
    int numbers = vertexNum;
    if(numbers <= 0)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _updateBoundaryMoveDir<<<blockNum, threadNum>>>(
        TetMesh.vertexes, TetMesh.BoundaryType, _moveDir, IPC_dt, FEM::PI, alpha, numbers, fid);
}


void GIPC::computeXTilta(device_TetraData& TetMesh, const double& rate)
{
    int numbers = vertexNum;
    if(numbers <= 0)
        return;
    const unsigned int threadNum = default_threads;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;  //
    _computeXTilta<<<blockNum, threadNum>>>(TetMesh.BoundaryType,
                                            TetMesh.velocities,
                                            TetMesh.o_vertexes,
                                            TetMesh.xTilta,
                                            TetMesh.apply_gravity,
                                            IPC_dt,
                                            rate,
                                            gravity,
                                            numbers);

    m_abd_system->cal_q_tilde(*m_abd_sim_data);
}

extern int total_Frames;   // file-scope frame counter (defined below); drives the stitch/soft target
                           // (update_soft_constraint_target_position(total_Frames+1)) → MUST be in the
                           // checkpoint or the restart's stitch target is for the wrong frame.

// [decouple debug] full-state checkpoint. Persistent cross-frame state only (friction/contact is
// ephemeral, rebuilt each step from positions): FEM vertexes/o_vertexes/velocities/xTilta +
// ABD q/q_prev/q_v + Kappa + total_Frames. Binary: [magic u32][vN u32][nb u32][4*vN double3 FEM]
// [3*nb Vector12 ABD][Kappa double][total_Frames i32]. Load restores them → next step() bit-identical.
void GIPC::save_checkpoint(device_TetraData& tm, const char* path)
{
    const int vN = (int)vertexNum;
    const int nb = (int)abd_fem_count_info.abd_body_num;
    std::vector<double3> hv(vN), ho(vN), hvel(vN), hxt(vN);
    CUDA_SAFE_CALL(cudaMemcpy(hv.data(),   tm.vertexes,   vN*sizeof(double3), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(ho.data(),   tm.o_vertexes, vN*sizeof(double3), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(hvel.data(), tm.velocities, vN*sizeof(double3), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(hxt.data(),  tm.xTilta,     vN*sizeof(double3), cudaMemcpyDeviceToHost));
    std::vector<double> hq(12*nb), hqp(12*nb), hqv(12*nb);
    if(nb > 0 && m_abd_sim_data)
    {
        auto& d = m_abd_sim_data->device;
        CUDA_SAFE_CALL(cudaMemcpy(hq.data(),  reinterpret_cast<const double*>(d.body_id_to_q.data()),      12*nb*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(hqp.data(), reinterpret_cast<const double*>(d.body_id_to_q_prev.data()), 12*nb*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(hqv.data(), reinterpret_cast<const double*>(d.body_id_to_q_v.data()),    12*nb*sizeof(double), cudaMemcpyDeviceToHost));
    }
    FILE* f = fopen(path, "wb");
    if(!f) { printf("[ckpt] cannot open %s for write\n", path); return; }
    uint32_t magic = 0x53544B50u, uvN = (uint32_t)vN, unb = (uint32_t)nb;
    fwrite(&magic,1,4,f); fwrite(&uvN,1,4,f); fwrite(&unb,1,4,f);
    fwrite(hv.data(),sizeof(double3),vN,f); fwrite(ho.data(),sizeof(double3),vN,f);
    fwrite(hvel.data(),sizeof(double3),vN,f); fwrite(hxt.data(),sizeof(double3),vN,f);
    fwrite(hq.data(),sizeof(double),12*nb,f); fwrite(hqp.data(),sizeof(double),12*nb,f);
    fwrite(hqv.data(),sizeof(double),12*nb,f);
    fwrite(&Kappa,sizeof(double),1,f);
    fwrite(&total_Frames,sizeof(int),1,f);
    fclose(f);
    printf("[ckpt] saved %s (vN=%d nb=%d Kappa=%.6e total_Frames=%d)\n", path, vN, nb, Kappa, total_Frames);
}

void GIPC::load_checkpoint(device_TetraData& tm, const char* path)
{
    FILE* f = fopen(path, "rb");
    if(!f) { printf("[ckpt] cannot open %s for read\n", path); return; }
    uint32_t magic=0, uvN=0, unb=0;
    size_t rd = fread(&magic,1,4,f); rd += fread(&uvN,1,4,f); rd += fread(&unb,1,4,f);
    if(magic != 0x53544B50u || (int)uvN != (int)vertexNum || (int)unb != (int)abd_fem_count_info.abd_body_num)
    { printf("[ckpt] MISMATCH magic=%x vN=%u(exp %u) nb=%u(exp %u)\n", magic, uvN, (uint32_t)vertexNum, unb, (uint32_t)abd_fem_count_info.abd_body_num); fclose(f); return; }
    const int vN = (int)uvN, nb = (int)unb;
    std::vector<double3> hv(vN), ho(vN), hvel(vN), hxt(vN);
    std::vector<double> hq(12*nb), hqp(12*nb), hqv(12*nb); double kap=0;
    rd += fread(hv.data(),sizeof(double3),vN,f); rd += fread(ho.data(),sizeof(double3),vN,f);
    rd += fread(hvel.data(),sizeof(double3),vN,f); rd += fread(hxt.data(),sizeof(double3),vN,f);
    rd += fread(hq.data(),sizeof(double),12*nb,f); rd += fread(hqp.data(),sizeof(double),12*nb,f);
    rd += fread(hqv.data(),sizeof(double),12*nb,f);
    rd += fread(&kap,sizeof(double),1,f);
    int tf = 0; rd += fread(&tf,sizeof(int),1,f); fclose(f); (void)rd;
    CUDA_SAFE_CALL(cudaMemcpy(tm.vertexes,   hv.data(),   vN*sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(tm.o_vertexes, ho.data(),   vN*sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(tm.velocities, hvel.data(), vN*sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(tm.xTilta,     hxt.data(),  vN*sizeof(double3), cudaMemcpyHostToDevice));
    if(nb > 0 && m_abd_sim_data)
    {
        auto& d = m_abd_sim_data->device;
        CUDA_SAFE_CALL(cudaMemcpy(reinterpret_cast<double*>(d.body_id_to_q.data()),      hq.data(),  12*nb*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(reinterpret_cast<double*>(d.body_id_to_q_prev.data()), hqp.data(), 12*nb*sizeof(double), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(reinterpret_cast<double*>(d.body_id_to_q_v.data()),    hqv.data(), 12*nb*sizeof(double), cudaMemcpyHostToDevice));
    }
    Kappa = kap;
    total_Frames = tf;
    printf("[ckpt] loaded %s (vN=%d nb=%d Kappa=%.6e total_Frames=%d)\n", path, vN, nb, Kappa, total_Frames);
}


int    totalNT          = 0;
double totalTime        = 0;
int    total_Frames     = 0;
double ttime0           = 0;
double ttime1           = 0;
double ttime2           = 0;
double ttime3           = 0;
double ttime4           = 0;
bool   isUpdateBoundary = false;
void   GIPC::IPC_Solver(device_TetraData& TetMesh)
{
    if(!m_frame_start_ev)
        CUDA_SAFE_CALL(cudaEventCreate(&m_frame_start_ev));
    if(!m_frame_end_ev)
        CUDA_SAFE_CALL(cudaEventCreate(&m_frame_end_ev));
    // [v0.9.5 PR2] Retain BVH topology across frames (TopologyRebuildPeriod = 8, matching libuipc);
    // reset_transient_contact_state() resets m_bvh_updates_in_frame = 0 on episode reset.
    if(m_bvh_updates_in_frame > 1000000)
        m_bvh_updates_in_frame = 0;
    m_e0_cache_valid        = false;
    m_perenv_e0_cache_valid = false;
    double alpha           = 1;
    CUDA_SAFE_CALL(cudaEventRecord(m_frame_start_ev));

    if(isUpdateBoundary)
    {
        invalidateLsSuperset();
        updateBoundaryMoveDir(TetMesh, alpha, total_Frames);
        buildBVH_FULLCCD(alpha);
        buildFullCP(alpha);
        if(h_ccd_cpNum > 0)
        {
            double slackness_m = 0.8;
            CUDA_SAFE_CALL(cudaMemsetAsync(m_ccd_alpha_invalid, 0, sizeof(int)));
            alpha              = std::min(alpha,
                             self_largestFeasibleStepSize(slackness_m, ensure_reduce_scratch(h_ccd_cpNum), h_ccd_cpNum));
        }

        CUDA_SAFE_CALL(cudaMemcpyAsync(TetMesh.temp_double3Mem,
                                       TetMesh.vertexes,
                                       vertexNum * sizeof(double3),
                                       cudaMemcpyDeviceToDevice));
        updateBoundaryMoveDir(TetMesh, alpha, total_Frames);
        stepForward(TetMesh.vertexes, TetMesh.temp_double3Mem, _moveDir, TetMesh.BoundaryType, 1, true, vertexNum);

        buildBVH();
        int       numOfIntersect        = 0;
        const int boundary_isect_budget = line_search_max_iter > 0 ? line_search_max_iter : 64;
        while(isIntersected(TetMesh))
        {
            if(numOfIntersect >= boundary_isect_budget)
            {
                throw std::runtime_error(
                    "[StiffGIPC] boundary-move intersection persists after "
                    "backtracking (pre-move state likely already intersecting)");
            }
            printf("type 6 intersection happened:    %f\n", alpha);
            alpha /= 2.0;
            updateBoundaryMoveDir(TetMesh, alpha, total_Frames);
            numOfIntersect++;
            stepForward(TetMesh.vertexes,
                        TetMesh.temp_double3Mem,
                        _moveDir,
                        TetMesh.BoundaryType,
                        1,
                        true,
                        vertexNum);
            buildBVH();
        }

        buildCP();
        if(g_gipc_log_level >= 1)
            printf("boundary alpha: %f\n  finished a step\n", alpha);
    }

    TetMesh.update_soft_constraint_target_position(total_Frames + 1, IPC_dt);
    syncBodyKappaDesc();
    upperBoundKappa(Kappa);
    if(Kappa < 1e-16)
    {
        suggestKappa(Kappa);
    }
    initKappa(TetMesh);
#ifdef USE_FRICTION
    ensure_frictionBuffers();  // [0be8da3-port] grow-only, no per-frame malloc
    buildFrictionSets();
#endif
    animation_fullRate = animation_subRate;
    double time0       = 0;
    double time1       = 0;
    double time2       = 0;
    double time3       = 0;
    double time4       = 0;
    // [iron-law] frame-start quarantine scan — must precede every CCD-alpha
    // kernel of this frame (see quarantineGroundInfeasibleAtFrameStart).
    quarantineGroundInfeasibleAtFrameStart();

    while(true)
    {
        const bool use_close_constraint = (h_close_cpNum > 0 || h_close_gpNum > 0);
        if(use_close_constraint)
        {
            tempMalloc_closeConstraint();
            CUDA_SAFE_CALL(cudaMemsetAsync(_close_cpNum, 0, sizeof(uint32_t)));
            CUDA_SAFE_CALL(cudaMemsetAsync(_close_gpNum, 0, sizeof(uint32_t)));
        }

        totalNT += solve_subIP(TetMesh, time0, time1, time2, time3, time4);

        const bool finishMotion = animation_fullRate > 0.99;

        if(use_close_constraint)
        {
            tempFree_closeConstraint();
        }
        if(finishMotion)
        {
            break;
        }

        animation_fullRate += animation_subRate;
#ifdef USE_FRICTION
        ensure_frictionBuffers();  // [0be8da3-port] grow-only, no sub-iter realloc
        buildFrictionSets();
#endif
    }

#ifdef USE_FRICTION
    // [0be8da3-port] friction buffers persist across frames; freed in FREE_DEVICE_MEM.
    // [friction snapshot] capture the lagged-friction force of THIS step before
    // the commit below zeroes the in-step displacement it is computed from.
    snapshotFrictionForce(TetMesh);
    // [fric-anchor] fold this step's slip into the persistent anchors while
    // (x, o_vertexes) still describe the step. Must run before updateVelocities
    // commits o_vertexes = x.
    commitFrictionAnchors(TetMesh);
#endif

    if(m_liquid) m_liquid->hydrostatic_probe(TetMesh);
    if(m_liquid) m_liquid->wfc_commit_activity(TetMesh.vertexes);   // LIQ_WFC_PRE: before o_vertexes = x
    updateVelocities(TetMesh);

    computeXTilta(TetMesh, 1);

    // [v0.9.4] End-of-frame Gap-Guard Adaptive Kappa (zero extra GPU syncs):
    // For pure volumetric 3D FEM scenes (tetrahedraNum > 0, no 2D thin cloth or ABD),
    // detects severe ground-gap compression (dist < 1% of d_hat, where 1/d^2 barrier
    // Hessian blows up >1e4x) and raises the persistent floor m_kappa_gap_floor
    // (capped at upperBoundKappa) between frames so Newton line-search stays exact.
    bool   check_gap_guard = false;
    double gap_kappa_max   = 1e300;
    if(tetrahedraNum > 0 && triangleNum == 0 && abd_fem_count_info.abd_body_num == 0
       && !m_pergroup_kappa && !getenv("STIFF_NO_KAPPA_GAP_GUARD")
       && dHat > 0.0 && h_gpNum > 0)
    {
        upperBoundKappa(gap_kappa_max);
        if(Kappa < 0.999 * gap_kappa_max)
        {
            if(!m_h_gap_crush_flag)
                CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_gap_crush_flag, sizeof(int), cudaHostAllocMapped));
            int* d_gap_flag = nullptr;
            CUDA_SAFE_CALL(cudaHostGetDevicePointer((void**)&d_gap_flag, m_h_gap_crush_flag, 0));
            CUDA_SAFE_CALL(cudaMemsetAsync(d_gap_flag, 0, sizeof(int)));
            const char* ratio_env = getenv("STIFF_KAPPA_GAP_RATIO");
            const double gap_ratio = (ratio_env && atof(ratio_env) > 0.0) ? atof(ratio_env) : 0.01;
            const double gap_thresh2 = gap_ratio * gap_ratio * dHat;
            const unsigned int tnum = default_threads;
            int bnum = (h_gpNum + tnum - 1) / tnum;
            _checkGroundGapCrush_k<<<bnum, tnum>>>(
                TetMesh.vertexes, _groundOffset, _groundNormal,
                _environment_collisionPair, gap_thresh2, d_gap_flag, h_gpNum);
            check_gap_guard = true;
        }
    }

    bool check_fem_gap_guard = false;
    if(m_perbody_kappa_enabled && m_auto_perbody_kappa && !m_pergroup_kappa
       && dHat > 0.0 && (h_cpNum[0] > 0 || h_gpNum > 0))
    {
        if(!m_h_fem_gap_crush_flag)
            CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_fem_gap_crush_flag, sizeof(int), cudaHostAllocMapped));
        int* d_fem_flag = nullptr;
        CUDA_SAFE_CALL(cudaHostGetDevicePointer((void**)&d_fem_flag, m_h_fem_gap_crush_flag, 0));
        CUDA_SAFE_CALL(cudaMemsetAsync(d_fem_flag, 0, sizeof(int)));
        const double fem_gap_thresh2 = 0.02 * 0.02 * dHat;
        const int    total_c         = (int)h_cpNum[0] + (int)h_gpNum;
        const int    bnum            = (total_c + (int)default_threads - 1) / (int)default_threads;
        _checkFemContactGapCrush_k<<<bnum, default_threads>>>(
            TetMesh.vertexes, _collisonPairs, (int)h_cpNum[0],
            _environment_collisionPair, (int)h_gpNum,
            _groundOffset, _groundNormal,
            abd_fem_count_info.fem_point_offset, fem_gap_thresh2, d_fem_flag);
        check_fem_gap_guard = true;
    }

    CUDA_SAFE_CALL(cudaEventRecord(m_frame_end_ev));
    // Engine.step remains synchronous, but only waits for this PTDS chain.
    CUDA_SAFE_CALL(cudaEventSynchronize(m_frame_end_ev));
    if(check_gap_guard && m_h_gap_crush_flag && *m_h_gap_crush_flag != 0)
    {
        const char* mult_env = getenv("STIFF_KAPPA_GAP_MULT");
        const double gap_mult = (mult_env && atof(mult_env) > 1.0) ? atof(mult_env) : 10.0;
        double next_floor = std::max(m_kappa_gap_floor, Kappa) * gap_mult;
        if(next_floor > gap_kappa_max) next_floor = gap_kappa_max;
        m_kappa_gap_floor = next_floor;
        if(Kappa < m_kappa_gap_floor) Kappa = m_kappa_gap_floor;
    }
    if(check_fem_gap_guard && m_h_fem_gap_crush_flag && *m_h_fem_gap_crush_flag != 0)
    {
        double sug_global = 0.0;
        suggestKappa(sug_global);
        double cur_floor      = (m_fem_kappa_gap_floor > 0.0) ? m_fem_kappa_gap_floor : (0.05 * sug_global);
        m_fem_kappa_gap_floor = std::min(Kappa, cur_floor * 4.0);
    }
    float tttime = 0.0f;
    CUDA_SAFE_CALL(cudaEventElapsedTime(&tttime, m_frame_start_ev, m_frame_end_ev));
    totalTime += tttime;
    total_Frames++;
    if(g_gipc_log_level >= 1)
        printf("average time cost:     %f,    frame id:   %d\n", totalTime / totalNT, total_Frames);

    // [multi-env P3a] validate the segmented per-env reduction primitive on real
    // data: per-env vertex count (must match the substrate, e.g. 11433/env) and a
    // real per-env quantity (velocity norm). Read-only diagnostic, gated.
    if(getenv("STIFF_PENV_STATS") && TetMesh.d_point_to_group && TetMesh.h_groups_present)
    {
        const int NG = TetMesh.h_group_count;
        static double* d_sq = nullptr;
        static int*    d_cnt = nullptr;
        if(!d_sq)
        {
            CUDA_SAFE_CALL(cudaMalloc((void**)&d_sq, kEnvAlphaSlots * sizeof(double)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&d_cnt, kEnvAlphaSlots * sizeof(int)));
        }
        CUDA_SAFE_CALL(cudaMemset(d_sq, 0, NG * sizeof(double)));
        CUDA_SAFE_CALL(cudaMemset(d_cnt, 0, NG * sizeof(int)));
        int bs = 256, gs = (vertexNum + bs - 1) / bs;
        _per_env_sqnorm_accum<<<gs, bs>>>(TetMesh.d_point_to_group, TetMesh.velocities,
                                          d_sq, d_cnt, vertexNum, NG);
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        std::vector<double> h_sq(NG);
        std::vector<int> h_cnt(NG);
        CUDA_SAFE_CALL(cudaMemcpy(h_sq.data(), d_sq, NG * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(h_cnt.data(), d_cnt, NG * sizeof(int), cudaMemcpyDeviceToHost));
        printf("[P3a-reduce] frame %d per-env:", total_Frames);
        for(int g = 0; g < NG; ++g)
            if(h_cnt[g] > 0) printf(" g%d[n=%d |v|=%.4e]", g, h_cnt[g], sqrt(h_sq[g]));
        printf("\n");
    }

    ttime0 += time0;
    ttime1 += time1;
    ttime2 += time2;
    ttime3 += time3;
    ttime4 += time4;

    if(g_gipc_log_level >= 1)
        gipc::GlobalTimer::current()->print_merged_timings();

    if(gipc_write_stats_enabled())
    {
        std::ofstream outTime("timeCost.txt");
        outTime << "time0: " << ttime0 / 1000.0 << std::endl;
        outTime << "time1: " << ttime1 / 1000.0 << std::endl;
        outTime << "time2: " << ttime2 / 1000.0 << std::endl;
        outTime << "time3: " << ttime3 / 1000.0 << std::endl;
        outTime << "time4: " << ttime4 / 1000.0 << std::endl;
        outTime << "time_makePD: " << timemakePd / 1000.0 << std::endl;
        outTime << "totalTime: " << totalTime / 1000.0 << std::endl;
        outTime << "total iter: " << totalNT << std::endl;
        outTime << "frames: " << total_Frames << std::endl;
        outTime << "totalCollisionNum: " << totalCollisionPairs << std::endl;
        outTime << "averageCollision: " << (totalNT > 0 ? totalCollisionPairs / totalNT : 0) << std::endl;
        outTime << "maxCOllisionPairNum: " << maxCOllisionPairNum << std::endl;
        outTime << "totalCgTime: " << total_Cg_count << std::endl;
        outTime.close();

        auto& stats = gipc::Statistics::instance();
        stats.at_current_frame()["timer"] =
            gipc::GlobalTimer::current()->report_merged_as_json();
        gipc::GlobalTimer::current()->clear();
        stats.write_to_file(std::string{gipc::output_dir()} + "/stats.json");
        auto f = stats.frame();
        stats.frame(f + 1);
    }
    else
    {
        gipc::GlobalTimer::current()->clear();
    }
}


void GIPC::update_tet_plasticity(device_TetraData& TetMesh)
{
    if(!tetPlastic || tetrahedraNum == 0) return;
    ::update_tet_plasticity(TetMesh.vertexes, TetMesh.tetrahedras, TetMesh.DmInverses, TetMesh.lengthRate, TetMesh.tet_plastic, (int)tetrahedraNum);
}

void GIPC::update_bending_plasticity(device_TetraData& TetMesh)
{
    if(bendYieldAngle <= 0.0 || tri_edge_num == 0) return;
    ::update_bending_plasticity(TetMesh.vertexes, TetMesh.rest_vertexes, TetMesh.tri_edges, TetMesh.tri_edge_adj_vertex,
                                (int)tri_edge_num, TetMesh.bend_theta_p, bendYieldAngle, bendPlasticRate);
}
