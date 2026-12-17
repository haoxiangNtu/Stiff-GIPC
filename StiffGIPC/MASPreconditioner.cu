//
// MASPreconditioner.cu
// GIPC
//
// created by Kemeng Huang on 2022/12/01
// Copyright (c) 2024 Kemeng Huang. All rights reserved.
//

#include "MASPreconditioner.cuh"
#include <gipc/utils/symbol_cache.h>  // [nv-port 6]
#include <gipc/utils/thrust_cached_alloc.h>  // [nv-port 5]
#include <linear_system/utils/binned_reduce.cuh>  // [4.3] MAS determinism: binned reproducible FP
#include "cuda_tools/cuda_tools.h"
#include "device_launch_parameters.h"
#include <math_constants.h>
#include <muda/launch/launch.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

#include <vector>
#include <bitset>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include "cooperative_groups.h"
using namespace cooperative_groups;
//#include "Eigen/Eigen"
using namespace std;
#define SYME
#define GROUP

// [4.3] MAS determinism: binned reproducible-FP accumulation for the three non-deterministic
// float/double atomicAdd targets — d_multiLevelR (restrict), d_multiLevelZ (Schwarz apply),
// d_inverseMatMas (coarse Hessian aggregation). Order-independent ⇒ bit-identical. The bins are
// set via cudaMemcpyToSymbol before the depositing kernels; combined back by the kernels below.
#define MAS_NB (BANKSIZE * (BANKSIZE + 1) / 2)
__device__ double* g_mRbin  = nullptr;
__device__ double* g_mZbin  = nullptr;
__device__ double* g_matbin = nullptr;

__global__ void _mas_comb_mZ(Precision_T3* mZ, const double* bin, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    mZ[i].x = binned_combine(bin + ((size_t)i * 3 + 0) * BINNED_K);
    mZ[i].y = binned_combine(bin + ((size_t)i * 3 + 1) * BINNED_K);
    mZ[i].z = binned_combine(bin + ((size_t)i * 3 + 2) * BINNED_K);
}
__global__ void _mas_comb_mR(Eigen::Vector3f* mR, const double* bin, int start, int end)
{
    int i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= end) return;
    mR[i][0] = (float)binned_combine(bin + ((size_t)i * 3 + 0) * BINNED_K);
    mR[i][1] = (float)binned_combine(bin + ((size_t)i * 3 + 1) * BINNED_K);
    mR[i][2] = (float)binned_combine(bin + ((size_t)i * 3 + 2) * BINNED_K);
}
__global__ void _mas_comb_mat(__GEIGEN__::MasMatrixSymT* mat, const double* bin, int startC, int endC)
{
    int t    = blockIdx.x * blockDim.x + threadIdx.x;
    int nblk = (endC - startC) * MAS_NB;
    if(t >= nblk) return;
    int cPid  = startC + t / MAS_NB;
    int index = t % MAS_NB;
#pragma unroll
    for(int i = 0; i < 3; i++)
#pragma unroll
        for(int j = 0; j < 3; j++)
            mat[cPid].M[index](i, j) =
                binned_combine(bin + (((size_t)cPid * MAS_NB + index) * 9 + i * 3 + j) * BINNED_K);
}

__global__ void _buildCML0(const unsigned int* _neighborStart,
                           unsigned int*       _neighborNum,
                           unsigned int*       _neighborList,
                           unsigned int*       _fineConnectedMsk,
                           int                 vertNum)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= vertNum)
        return;
    int          warpId      = idx / BANKSIZE;
    int          laneId      = idx % BANKSIZE;
    int          numNeighbor = _neighborNum[idx];
    unsigned int connectMsk  = (1U << laneId);
    int          nk          = 0;
    int          startId     = _neighborStart[idx];
    for(int i = 0; i < numNeighbor; i++)
    {
        int vIdConnected     = _neighborList[startId + i];
        int warpIdxConnected = vIdConnected / BANKSIZE;
        if(warpId == warpIdxConnected)
        {
            unsigned int laneIdxConnected = vIdConnected % BANKSIZE;
            connectMsk |= (1U << laneIdxConnected);
        }
        else
        {
            _neighborList[startId + nk] = vIdConnected;
            nk++;
        }
    }
    _neighborNum[idx]      = nk;
    _fineConnectedMsk[idx] = connectMsk;
}

__global__ void _buildCML0_new(const unsigned int* _neighborStart,
                               unsigned int*       _neighborNum,
                               unsigned int*       _neighborList,
                               unsigned int*       _fineConnectedMsk,
                               int*                _partId_map_real,
                               int*                _real_map_partId,
                               int                 number)
{
    int tdx = blockIdx.x * blockDim.x + threadIdx.x;
    if(tdx >= number)
        return;
    int warpId = tdx / BANKSIZE;
    int laneId = tdx % BANKSIZE;
    int idx    = _partId_map_real[tdx];
    if(idx >= 0)
    {

        int          numNeighbor = _neighborNum[idx];
        unsigned int connectMsk  = (1U << laneId);
        int          nk          = 0;
        int          startId     = _neighborStart[idx];
        for(int i = 0; i < numNeighbor; i++)
        {
            int vIdConnected = _neighborList[startId + i];
            //vIdConnected         = _real_map_partId[vIdConnected];
            int warpIdxConnected = _real_map_partId[vIdConnected] / BANKSIZE;
            if(warpId == warpIdxConnected)
            {
                unsigned int laneIdxConnected = _real_map_partId[vIdConnected] % BANKSIZE;
                connectMsk |= (1U << laneIdxConnected);
            }
            else
            {
                _neighborList[startId + nk] = vIdConnected;
                nk++;
            }
        }
        _neighborNum[idx]      = nk;
        _fineConnectedMsk[idx] = connectMsk;
    }
}


__device__ unsigned int _LanemaskLt(int laneIdx)
{
    return (1U << laneIdx) - 1;
}

__global__ void _preparePrefixSumL0(int* _prefixOriginal, unsigned int* _fineConnectedMsk, int vertNum)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= vertNum)
        return;
    int          warpId      = idx / BANKSIZE;
    int          localWarpId = threadIdx.x / BANKSIZE;
    int          laneId      = idx % BANKSIZE;
    unsigned int connectMsk  = _fineConnectedMsk[idx];
    //unsigned int connectMsk = cacheMask1;
    __shared__ int unsigned cacheMask[DEFAULT_BLOCKSIZE];
    __shared__ int          prefixSum[DEFAULT_WARPNUM];
    if(laneId == 0)
    {
        prefixSum[localWarpId] = 0;
    }
    cacheMask[threadIdx.x] = connectMsk;
    unsigned int visited   = (1U << laneId);
    while(connectMsk != -1)
    {
        unsigned int todo = visited ^ connectMsk;

        if(!todo)
            break;

        unsigned int nextVist = __ffs(todo) - 1;
        visited |= (1U << nextVist);
        connectMsk |= cacheMask[nextVist + localWarpId * BANKSIZE];  //__shfl_sync(0xffffffff, cacheMask, nextVist);//?????!!!!!
    }

    _fineConnectedMsk[idx] = connectMsk;

    unsigned int electedPrefix = __popc(connectMsk & _LanemaskLt(laneId));

    if(electedPrefix == 0)
    {
        //prefixSum[warpId]++;
        atomicAdd(prefixSum + localWarpId, 1);
    }

    if(laneId == 0)
    {
        _prefixOriginal[warpId] = prefixSum[localWarpId];
    }
}

__global__ void _preparePrefixSumL0_new(int*          _prefixOriginal,
                                        unsigned int* _fineConnectedMsk,
                                        int*          _partId_map_real,
                                        //int*          _real_map_partId,
                                        int vertNum)
{
    int tdx = blockIdx.x * blockDim.x + threadIdx.x;
    // [racecheck] no early return: the intra-warp shared-memory handshakes
    // below need __syncwarp() with a mask every named lane actually reaches
    // (independent-thread scheduling on sm_70+ gives no implicit lockstep).
    // Out-of-range lanes carry idx=-1 and never touch global memory.
    const bool inRange     = tdx < vertNum;
    int        warpId      = tdx / BANKSIZE;
    int        localWarpId = threadIdx.x / BANKSIZE;
    int        laneId      = tdx % BANKSIZE;

    int idx = inRange ? _partId_map_real[tdx] : -1;


    //unsigned int connectMsk = cacheMask1;
    __shared__ int unsigned cacheMask[DEFAULT_BLOCKSIZE];
    __shared__ int          prefixSum[DEFAULT_WARPNUM];

    unsigned int connectMsk = (idx >= 0) ? _fineConnectedMsk[idx] : 0u;
    if(laneId == 0)
    {
        prefixSum[localWarpId] = 0;
    }
    cacheMask[threadIdx.x] = connectMsk;
    __syncwarp();   // publish cacheMask + zeroed prefixSum to the whole warp

    if(idx >= 0)
    {
        unsigned int visited = (1U << laneId);
        while(connectMsk != -1)
        {
            unsigned int todo = visited ^ connectMsk;

            if(!todo)
                break;

            unsigned int nextVist = __ffs(todo) - 1;
            visited |= (1U << nextVist);
            connectMsk |= cacheMask[nextVist + localWarpId * BANKSIZE];  //__shfl_sync(0xffffffff, cacheMask, nextVist);//?????!!!!!
        }

        _fineConnectedMsk[idx] = connectMsk;

        unsigned int electedPrefix = __popc(connectMsk & _LanemaskLt(laneId));

        if(electedPrefix == 0)
        {
            //prefixSum[warpId]++;
            atomicAdd(prefixSum + localWarpId, 1);
        }
    }
    __syncwarp();   // all cluster-count atomics land before lane 0 reads
    if(idx >= 0 && laneId == 0)
    {
        _prefixOriginal[warpId] = prefixSum[localWarpId];
    }
}


__global__ void _buildLevel1(int2*               _levelSize,
                             int*                _coarseSpaceTable,
                             int*                _goingNext,
                             const unsigned int* _fineConnectedMsk,
                             const int*          _prefixSumOriginal,
                             const int*          _prefixOriginal,
                             int                 vertNum)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= vertNum)
        return;
    int warpId      = idx / BANKSIZE;
    int localWarpId = threadIdx.x / BANKSIZE;
    int laneId      = idx % BANKSIZE;

    __shared__ unsigned int electedMask[BANKSIZE];
    __shared__ unsigned int lanePrefix[BANKSIZE * BANKSIZE];
    if(laneId == 0)
    {
        electedMask[localWarpId] = 0;
    }
    if(idx == vertNum - 1)
    {
        _levelSize[1].x = _prefixSumOriginal[warpId] + _prefixOriginal[warpId];
        _levelSize[1].y = (vertNum + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }

    unsigned int connMsk = _fineConnectedMsk[idx];

    unsigned int electedPrefix = __popc(connMsk & _LanemaskLt(laneId));

    if(electedPrefix == 0)
    {
        atomicOr(electedMask + localWarpId, (1U << laneId));
    }

    //unsigned int lanePrefix2 = __popc(electedMask[localWarpId] & _LanemaskLt(laneId));
    //lanePrefix2 += _prefixSumOriginal[warpId];

    //unsigned int elected_lane = __ffs(connMsk) - 1;
    //unsigned int theLanePrefix = __shfl_sync(0xffffffff, lanePrefix2, elected_lane);

    lanePrefix[threadIdx.x] = __popc(electedMask[localWarpId] & _LanemaskLt(laneId));
    lanePrefix[threadIdx.x] += _prefixSumOriginal[warpId];

    unsigned int elected_lane = __ffs(connMsk) - 1;
    unsigned int theLanePrefix = lanePrefix[elected_lane + BANKSIZE * localWarpId];  //__shfl_sync(0xffffffff, lanePrefix, elected_lane);


    _coarseSpaceTable[idx + 0 * vertNum] = theLanePrefix;
    _goingNext[idx] = theLanePrefix + (vertNum + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
}


__global__ void _buildLevel1_new(int2*               _levelSize,
                                 int*                _coarseSpaceTable,
                                 int*                _goingNext,
                                 const unsigned int* _fineConnectedMsk,
                                 const int*          _prefixSumOriginal,
                                 const int*          _prefixOriginal,
                                 int*                _partId_map_real,
                                 int                 number)
{
    int tdx = blockIdx.x * blockDim.x + threadIdx.x;
    // [racecheck] no early return + explicit __syncwarp() between the three
    // shared-memory phases (zero electedMask -> atomicOr votes -> lanePrefix
    // publish -> cross-lane read). Out-of-range lanes carry idx=-1.
    const bool inRange     = tdx < number;
    int        warpId      = tdx / BANKSIZE;
    int        localWarpId = threadIdx.x / BANKSIZE;
    int        laneId      = tdx % BANKSIZE;

    __shared__ unsigned int electedMask[BANKSIZE];
    __shared__ unsigned int lanePrefix[BANKSIZE * BANKSIZE];
    if(laneId == 0)
    {
        electedMask[localWarpId] = 0;
    }
    if(tdx == number - 1)
    {
        _levelSize[1].x = _prefixSumOriginal[warpId] + _prefixOriginal[warpId];
        _levelSize[1].y = (number + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }
    int          idx     = inRange ? _partId_map_real[tdx] : -1;
    unsigned int connMsk = (idx >= 0) ? _fineConnectedMsk[idx] : 0u;
    __syncwarp();   // electedMask zeros visible warp-wide

    if(idx >= 0)
    {
        unsigned int electedPrefix = __popc(connMsk & _LanemaskLt(laneId));
        if(electedPrefix == 0)
        {
            atomicOr(electedMask + localWarpId, (1U << laneId));
        }
    }
    __syncwarp();   // all election votes landed

    lanePrefix[threadIdx.x] = __popc(electedMask[localWarpId] & _LanemaskLt(laneId))
                              + (inRange ? _prefixSumOriginal[warpId] : 0);
    __syncwarp();   // lanePrefix published before cross-lane reads

    if(idx >= 0)
    {
        unsigned int elected_lane = __ffs(connMsk) - 1;
        unsigned int theLanePrefix =
            lanePrefix[elected_lane + BANKSIZE * localWarpId];  //__shfl_sync(0xffffffff, lanePrefix, elected_lane);


        _coarseSpaceTable[idx] = theLanePrefix;
        _goingNext[idx] = theLanePrefix + (number + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }
}


__global__ void _buildConnectMaskLx(const unsigned int* _neighborStart,
                                    unsigned int*       _neighborNum,
                                    unsigned int*       _neighborList,
                                    int*                _coarseSpaceTable,
                                    unsigned int*       _nextConnectedMsk,
                                    const unsigned int* _fineConnectedMsk,
                                    int                 level,
                                    int                 vertNum)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= vertNum)
        return;
    int warpId      = idx / BANKSIZE;
    int localWarpId = threadIdx.x / BANKSIZE;
    int laneId      = idx % BANKSIZE;

    unsigned int prefixMsk = _fineConnectedMsk[idx];
    unsigned int connMsk   = 0;
    unsigned int coarseIdx = _coarseSpaceTable[(level - 1) * vertNum + idx];
    int          kn        = _neighborNum[idx];
    int          nk        = 0;
    int          startId   = _neighborStart[idx];
    for(int i = 0; i < kn; i++)
    {
        unsigned int connect = _neighborList[startId + i];
        unsigned int coarseConnect = _coarseSpaceTable[(level - 1) * vertNum + connect];

        if(coarseIdx / BANKSIZE == coarseConnect / BANKSIZE)
        {
            unsigned int off = coarseConnect % BANKSIZE;
            connMsk |= (1U << off);
        }
        else
        {
            _neighborList[startId + nk] = connect;
            nk++;
        }
    }

    _neighborNum[idx] = nk;

    __shared__ int cacheMsk[DEFAULT_BLOCKSIZE];
    cacheMsk[threadIdx.x] = 0;

    if(__popc(prefixMsk) == BANKSIZE)
    {
        atomicOr(cacheMsk + localWarpId * BANKSIZE, connMsk);
        connMsk = cacheMsk[localWarpId * BANKSIZE];
        //if (laneId == 0) {
        //	cacheMsk[localWarpId] = 0;
        //}
    }
    else
    {
        unsigned int electedLane = __ffs(prefixMsk) - 1;
        if(connMsk)
        {
            atomicOr(cacheMsk + localWarpId * BANKSIZE + electedLane, connMsk);
        }
        connMsk = cacheMsk[localWarpId * BANKSIZE + electedLane];
    }

    unsigned int electedPrefix = __popc(prefixMsk & _LanemaskLt(laneId));

    if(connMsk && electedPrefix == 0)
    {
        atomicOr(_nextConnectedMsk + coarseIdx, connMsk);
    }
}

__global__ void _buildConnectMaskLx_new(const unsigned int* _neighborStart,
                                        unsigned int*       _neighborNum,
                                        unsigned int*       _neighborList,
                                        int*                _coarseSpaceTable,
                                        unsigned int*       _nextConnectedMsk,
                                        const unsigned int* _fineConnectedMsk,
                                        int                 level,
                                        int*                _partId_map_real,
                                        //int*                _real_map_partId,
                                        int vertNum,
                                        int number)
{
    int tdx = blockIdx.x * blockDim.x + threadIdx.x;
    // [racecheck] no early return; the shared cacheMsk handshake is split into
    // zero -> vote -> read phases separated by full-warp __syncwarp().
    const bool     inRange     = tdx < number;
    int            warpId      = tdx / BANKSIZE;
    int            localWarpId = threadIdx.x / BANKSIZE;
    int            laneId      = tdx % BANKSIZE;
    __shared__ int cacheMsk[DEFAULT_BLOCKSIZE];
    int            idx = inRange ? _partId_map_real[tdx] : -1;

    cacheMsk[threadIdx.x] = 0;
    __syncwarp();   // zeros visible before any vote

    unsigned int prefixMsk = 0;
    unsigned int connMsk   = 0;
    unsigned int coarseIdx = 0;
    if(idx >= 0)
    {
        prefixMsk = _fineConnectedMsk[idx];
        coarseIdx = _coarseSpaceTable[(level - 1) * vertNum + idx];
        int kn      = _neighborNum[idx];
        int nk      = 0;
        int startId = _neighborStart[idx];
        for(int i = 0; i < kn; i++)
        {
            unsigned int connect = _neighborList[startId + i];
            unsigned int coarseConnect = _coarseSpaceTable[(level - 1) * vertNum + connect];

            if(coarseIdx / BANKSIZE == coarseConnect / BANKSIZE)
            {
                unsigned int off = coarseConnect % BANKSIZE;
                connMsk |= (1U << off);
            }
            else
            {
                _neighborList[startId + nk] = connect;
                nk++;
            }
        }

        _neighborNum[idx] = nk;

        if(__popc(prefixMsk) == BANKSIZE)
        {
            atomicOr(cacheMsk + localWarpId * BANKSIZE, connMsk);
        }
        else
        {
            unsigned int electedLane = __ffs(prefixMsk) - 1;
            if(connMsk)
            {
                atomicOr(cacheMsk + localWarpId * BANKSIZE + electedLane, connMsk);
            }
        }
    }
    __syncwarp();   // all votes landed before the cross-lane reads

    if(idx >= 0)
    {
        if(__popc(prefixMsk) == BANKSIZE)
        {
            connMsk = cacheMsk[localWarpId * BANKSIZE];
        }
        else
        {
            unsigned int electedLane = __ffs(prefixMsk) - 1;
            connMsk = cacheMsk[localWarpId * BANKSIZE + electedLane];
        }

        unsigned int electedPrefix = __popc(prefixMsk & _LanemaskLt(laneId));

        if(connMsk && electedPrefix == 0)
        {
            atomicOr(_nextConnectedMsk + coarseIdx, connMsk);
        }
    }
}


__global__ void _nextLevelCluster(unsigned int* _nextConnectedMsk, unsigned int* _nextPrefix, int number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // [racecheck] no early return + __syncwarp() around the cachedMsk /
    // prefixSum handshakes. Out-of-range lanes stay self-connected zeros and
    // never touch global memory.
    const bool     inRange     = idx < number;
    int            warpId      = idx / BANKSIZE;
    int            localWarpId = threadIdx.x / BANKSIZE;
    int            laneId      = idx % BANKSIZE;
    __shared__ int prefixSum[DEFAULT_WARPNUM];
    if(laneId == 0)
    {
        prefixSum[localWarpId] = 0;
    }
    unsigned int connMsk = (1U << laneId);

    if(inRange)
        connMsk |= _nextConnectedMsk[idx];

    //unsigned int cachedMsk = connMsk;

    __shared__ unsigned int cachedMsk[DEFAULT_BLOCKSIZE];
    cachedMsk[threadIdx.x] = connMsk;
    __syncwarp();   // cachedMsk + zeroed prefixSum published warp-wide

    unsigned int visited = (1U << laneId);

    while(true)
    {
        unsigned int todo = visited ^ connMsk;

        if(!todo)
            break;

        unsigned int nextVisit = __ffs(todo) - 1;

        visited |= (1U << nextVisit);

        connMsk |= cachedMsk[nextVisit + localWarpId * BANKSIZE];  //__shfl_sync(0xffffffff, cachedMsk, nextVisit);
    }

    if(inRange)
        _nextConnectedMsk[idx] = connMsk;

    unsigned int electedPrefix = __popc(connMsk & _LanemaskLt(laneId));

    if(inRange && electedPrefix == 0)
    {
        atomicAdd(prefixSum + localWarpId, 1);
    }
    __syncwarp();   // cluster-count votes landed before lane 0 reads

    if(inRange && laneId == 0)
        _nextPrefix[warpId] = prefixSum[localWarpId];
}

// [v0.9.5 PR5] Device-driven MAS coarsening kernels reading d_levelSize[level]
// directly on device so ReorderRealtime eliminates all mid-loop host D2H syncs.
__global__ void _nextLevelCluster_dev(const int2*   _levelSize,
                                      int           level,
                                      unsigned int* _nextConnectedMsk,
                                      unsigned int* _nextPrefix)
{
    const int number = _levelSize[level].x;
    if(blockIdx.x * blockDim.x >= number)
        return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool     inRange     = idx < number;
    int            warpId      = idx / BANKSIZE;
    int            localWarpId = threadIdx.x / BANKSIZE;
    int            laneId      = idx % BANKSIZE;
    __shared__ int prefixSum[DEFAULT_WARPNUM];
    if(laneId == 0)
        prefixSum[localWarpId] = 0;
    unsigned int connMsk = (1U << laneId);
    if(inRange)
        connMsk |= _nextConnectedMsk[idx];
    __shared__ unsigned int cachedMsk[DEFAULT_BLOCKSIZE];
    cachedMsk[threadIdx.x] = connMsk;
    __syncwarp();

    unsigned int visited = (1U << laneId);
    while(true)
    {
        unsigned int todo = visited ^ connMsk;
        if(!todo)
            break;
        unsigned int nextVisit = __ffs(todo) - 1;
        visited |= (1U << nextVisit);
        connMsk |= cachedMsk[nextVisit + localWarpId * BANKSIZE];
    }
    if(inRange)
        _nextConnectedMsk[idx] = connMsk;
    unsigned int electedPrefix = __popc(connMsk & _LanemaskLt(laneId));
    if(inRange && electedPrefix == 0)
        atomicAdd(prefixSum + localWarpId, 1);
    __syncwarp();
    if(inRange && laneId == 0)
        _nextPrefix[warpId] = prefixSum[localWarpId];
}

__global__ void _mas_scan_int_k(const int* __restrict__ in,
                                int* __restrict__       out,
                                int                     n)
{
    __shared__ int warp_sums[8];
    if(n <= 0)
        return;
    const int lane  = threadIdx.x & 31;
    const int wid   = threadIdx.x >> 5;
    int       carry = 0;
    for(int base = 0; base < n; base += 256)
    {
        const int i = base + threadIdx.x;
        const int v = (i < n) ? in[i] : 0;
        int       x = v;
#pragma unroll
        for(int off = 1; off < 32; off <<= 1)
        {
            const int nb = __shfl_up_sync(0xffffffffu, x, off);
            if(lane >= off) x += nb;
        }
        if(lane == 31) warp_sums[wid] = x;
        __syncthreads();
        if(wid == 0)
        {
            int ws = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
            for(int off = 1; off < 8; off <<= 1)
            {
                const int nb = __shfl_up_sync(0xffffffffu, ws, off);
                if(lane >= off) ws += nb;
            }
            if(lane < 8) warp_sums[lane] = ws;
        }
        __syncthreads();
        const int w_off = (wid > 0) ? warp_sums[wid - 1] : 0;
        if(i < n) out[i] = carry + w_off + x - v;
        carry += warp_sums[7];
        __syncthreads();
    }
}

__global__ void _mas_scan_next_prefix_dev(const int2*         _levelSize,
                                          int                 level,
                                          const unsigned int* in,
                                          unsigned int*       out)
{
    // Single-block chunked exclusive scan over warpNum = (number + BANKSIZE - 1) / BANKSIZE.
    __shared__ unsigned int warp_sums[8];
    const int number  = _levelSize[level].x;
    const int warpNum = (number + BANKSIZE - 1) / BANKSIZE;
    if(warpNum <= 0)
        return;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    unsigned int carry = 0u;
    for(int base = 0; base < warpNum; base += 256)
    {
        const int    i = base + threadIdx.x;
        unsigned int v = (i < warpNum) ? in[i] : 0u;
        unsigned int x = v;
#pragma unroll
        for(int off = 1; off < 32; off <<= 1)
        {
            unsigned int n = __shfl_up_sync(0xffffffffu, x, off);
            if(lane >= off) x += n;
        }
        if(lane == 31) warp_sums[wid] = x;
        __syncthreads();
        if(wid == 0)
        {
            unsigned int ws = (lane < 8) ? warp_sums[lane] : 0u;
#pragma unroll
            for(int off = 1; off < 8; off <<= 1)
            {
                unsigned int n = __shfl_up_sync(0xffffffffu, ws, off);
                if(lane >= off) ws += n;
            }
            if(lane < 8) warp_sums[lane] = ws;
        }
        __syncthreads();
        unsigned int w_off = (wid > 0) ? warp_sums[wid - 1] : 0u;
        unsigned int excl  = carry + w_off + x - v;
        if(i < warpNum) out[i] = excl;
        carry += warp_sums[7];
        __syncthreads();
    }
}

__global__ void _prefixSumLx_dev(int2*         _levelSize,
                                 unsigned int* _nextPrefix,
                                 unsigned int* _nextPrefixSum,
                                 unsigned int* _nextConnectMsk,
                                 int*          _goingNext,
                                 int           level)
{
    const int number     = _levelSize[level].x;
    const int levelBegin = _levelSize[level].y;
    if(blockIdx.x * blockDim.x >= number)
        return;
    int        idx         = blockIdx.x * blockDim.x + threadIdx.x;
    const bool inRange     = idx < number;
    int        warpId      = idx / BANKSIZE;
    int        localWarpId = threadIdx.x / BANKSIZE;
    int        laneId      = idx % BANKSIZE;

    __shared__ unsigned int electedMask[BANKSIZE];
    __shared__ unsigned int lanePrefix[BANKSIZE * BANKSIZE];
    if(laneId == 0)
        electedMask[localWarpId] = 0;

    if(idx == number - 1)
    {
        _levelSize[level + 1].x = _nextPrefixSum[warpId] + _nextPrefix[warpId];
        _levelSize[level + 1].y = levelBegin + (number + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }

    unsigned int connMsk = inRange ? _nextConnectMsk[idx] : (1U << laneId);
    __syncwarp();
    unsigned int electedPrefix = __popc(connMsk & _LanemaskLt(laneId));
    if(inRange && electedPrefix == 0)
        atomicOr(electedMask + localWarpId, (1U << laneId));
    __syncwarp();
    lanePrefix[threadIdx.x] = __popc(electedMask[localWarpId] & _LanemaskLt(laneId))
                              + (inRange ? _nextPrefixSum[warpId] : 0);
    __syncwarp();
    if(inRange)
    {
        unsigned int elected_lane  = __ffs(connMsk) - 1;
        unsigned int theLanePrefix = lanePrefix[elected_lane + BANKSIZE * localWarpId];
        _nextConnectMsk[idx] = theLanePrefix;
        _goingNext[idx + levelBegin] =
            theLanePrefix + levelBegin + (number + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }
}

__global__ void _prefixSumLx(int2*         _levelSize,
                             unsigned int* _nextPrefix,
                             unsigned int* _nextPrefixSum,
                             unsigned int* _nextConnectMsk,
                             int*          _goingNext,
                             int           level,
                             int           levelBegin,
                             int           number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // [racecheck] no early return + __syncwarp() between the zero / vote /
    // publish / read phases of the electedMask & lanePrefix handshakes.
    const bool inRange     = idx < number;
    int        warpId      = idx / BANKSIZE;
    int        localWarpId = threadIdx.x / BANKSIZE;
    int        laneId      = idx % BANKSIZE;

    __shared__ unsigned int electedMask[BANKSIZE];
    __shared__ unsigned int lanePrefix[BANKSIZE * BANKSIZE];
    if(laneId == 0)
    {
        electedMask[localWarpId] = 0;
    }

    if(idx == number - 1)
    {
        _levelSize[level + 1].x = _nextPrefixSum[warpId] + _nextPrefix[warpId];
        _levelSize[level + 1].y = levelBegin + (number + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }

    unsigned int connMsk = inRange ? _nextConnectMsk[idx] : (1U << laneId);
    __syncwarp();   // electedMask zeros visible

    unsigned int electedPrefix = __popc(connMsk & _LanemaskLt(laneId));

    if(inRange && electedPrefix == 0)
    {
        atomicOr(electedMask + localWarpId, (1U << laneId));
    }
    __syncwarp();   // votes landed

    lanePrefix[threadIdx.x] = __popc(electedMask[localWarpId] & _LanemaskLt(laneId))
                              + (inRange ? _nextPrefixSum[warpId] : 0);
    __syncwarp();   // lanePrefix published before cross-lane reads

    if(inRange)
    {
        unsigned int elected_lane = __ffs(connMsk) - 1;
        unsigned int theLanePrefix = lanePrefix[elected_lane + BANKSIZE * localWarpId];  //__shfl_sync(0xffffffff, lanePrefix, elected_lane);

        _nextConnectMsk[idx] = theLanePrefix;
        _goingNext[idx + levelBegin] =
            theLanePrefix + levelBegin + (number + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }
}

__global__ void _computeNextLevel(int*          _coarseSpaceTable,
                                  unsigned int* _nextConnectMsk,
                                  int           level,
                                  int           number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    int next = _coarseSpaceTable[(level - 1) * number + idx];
    _coarseSpaceTable[(level)*number + idx] = _nextConnectMsk[next];
}

__global__ void _aggregationKernel(int*                _denseLevel,
                                   __GEIGEN__::itable* _coarseTable,
                                   int*                _goingNext,
                                   int                 levelNum,
                                   int                 number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    int currentId = idx;
    //int aggLevel  = levelNum - 1;
    //__shared__ int4 ctable[DEFAULT_BLOCKSIZE];
    __GEIGEN__::itable ctable;
    for(int l = 0; l < levelNum - 1; l++)
    {
        int next = _goingNext[currentId];

        //int next0 = __shfl_sync(0xffffffff, next, 0);
        //printf("%d   %d   %d    %d\n", next, next0, l,  idx);
        //if (next == next0) {
        //	aggLevel = std::min(l, aggLevel);
        //}

        currentId           = next;
        *(ctable.index + l) = next;
    }

    //_denseLevel[idx] = aggLevel;

    //printf("%d   %d\n", aggLevel, idx);

    _coarseTable[idx] = ctable;
}




__global__ void __inverse6_P96x96(__GEIGEN__::MasMatrixSymf* _preMatrix,
                                  __GEIGEN__::MasMatrixSymT* _invMatrix,
                                  int                        numbers)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // [audit lens-B fix] NO early return: the Gauss-Jordan loop below runs 7
    // __syncthreads() per pivot. With 96 threads/block handling 2 matrices, a
    // half-full last block (numbers % 96 == 48, i.e. an odd bank count — a
    // natural coarse-level terminal state) would have lanes 48-95 exit before
    // the barriers while lanes 0-47 keep hitting them: barrier-divergence UB
    // (documented hang). Out-of-range threads stay resident on an identity
    // phantom matrix in their own shared slab and skip only the global reads
    // and the final writeback (the inRange idiom of the _new kernels).
    const bool inRange = idx < numbers;

    int matId       = idx / (BANKSIZE * 3);
    int i           = idx % (BANKSIZE * 3);
    int block_matId = threadIdx.x / (BANKSIZE * 3);

    __shared__ double sPMas[32 / BANKSIZE][BANKSIZE * 3][BANKSIZE * 3];
    __shared__ double colm[32 / BANKSIZE][BANKSIZE * 3];

    for(int j = 0; j < (BANKSIZE * 3); j++)
    {
        int rowId = j / 3;
        int colId = i / 3;
        int index = 0;
        if(!inRange)
        {   // phantom slab: zeros (diagonal fixed to 1 below) — Gauss-Jordan
            // on the identity, every pivot rt = 1, no NaN, no global access.
            sPMas[block_matId][j][i] = 0.0;
        }
        else if(colId >= rowId)
        {
            index = BANKSIZE * rowId - rowId * (rowId + 1) / 2 + colId;
            sPMas[block_matId][j][i] = _invMatrix[matId].M[index](j % 3, i % 3);
        }
        else
        {
            index = BANKSIZE * colId - colId * (colId + 1) / 2 + rowId;
            sPMas[block_matId][j][i] = _invMatrix[matId].M[index](i % 3, j % 3);
        }
        if(i == j)
        {
            if(sPMas[block_matId][j][i] == 0)
            {
                sPMas[block_matId][j][i] = 1;
            }
        }
    }

    int         j = 0;
    Precision_T rt;

    while(j < (BANKSIZE * 3))
    {
        __syncthreads();

        rt = sPMas[block_matId][j][j];

        colm[block_matId][i] = sPMas[block_matId][i][j];

        __syncthreads();
        if(i == j)
        {

            sPMas[block_matId][i][j] = 1;
        }
        else
        {
            sPMas[block_matId][i][j] = 0;
        }
        __syncthreads();
        sPMas[block_matId][j][i] /= rt;

        __syncthreads();
        for(int k = 0; k < (BANKSIZE * 3); k++)
        {
            if(k != j)
            {
                Precision_T rate = -colm[block_matId][k];
                __syncthreads();
                sPMas[block_matId][k][i] += rate * sPMas[block_matId][j][i];
            }
        }

        j++;
    }
    __syncthreads();
    if(i % 3 < 2)
        sPMas[block_matId][i + 1][i] = sPMas[block_matId][i][i + 1];
    else
        sPMas[block_matId][i][i - 2] = sPMas[block_matId][i - 2][i];
    __syncthreads();
    //__threadfence();


    for(int j = 0; j < (BANKSIZE * 3); j++)
    {
        int rowId = j / 3;
        int colId = i / 3;
        int index = 0;
        if(inRange && colId >= rowId)   // [audit lens-B fix] phantom threads never write back
        {
            index = BANKSIZE * rowId - rowId * (rowId + 1) / 2 + colId;
            _preMatrix[matId].M[index](j % 3, i % 3) = sPMas[block_matId][j][i];
        }
    }
}


// [nv-port 2] Standalone Apache-2.0 register-sweep MAS cluster inverse (MPL-2.0 Larger Work boundary)
#include <gipc/utils/mas_inverse_sweep48.cuh>

__global__ void __buildMultiLevelR_optimized_new(const double3* _R,
                                                 Eigen::Vector3f*  _multiLR,
                                                 int*           _goingNext,
                                                 int*           _prefixOrigin,
                                                 unsigned int*  _fineConnectMsk,
                                                 int* _partId_map_real,
                                                 int  levelNum,
                                                 int  numbers,
                                                 bool direct_mR = false)
{
    int pdx = blockIdx.x * blockDim.x + threadIdx.x;
    // NO early return: the fast path below runs full-warp collectives, so every
    // lane (including out-of-range tail lanes, idx=-1, zero contribution) must
    // reach them. numbers is a multiple of BANKSIZE, so out-of-range coverage
    // is whole banks, never a partial bank.
    const bool inRange = pdx < numbers;

    Eigen::Vector3f r;
    int             idx = inRange ? _partId_map_real[pdx] : -1;
    if(idx >= 0)
    {

        r[0] = _R[idx].x;
        r[1] = _R[idx].y;
        r[2] = _R[idx].z;
    }
    else
    {
        r[0] = 0;
        r[1] = 0;
        r[2] = 0;
    }

    int laneId      = threadIdx.x % BANKSIZE;
    int localWarpId = threadIdx.x / BANKSIZE;
    int gwarpId     = pdx / BANKSIZE;
    int level       = 0;
    //int rdx         = _real_map_partId[idx];
    if(inRange)
        _multiLR[pdx] = r;

    __shared__ FloatP c_sumResidual[DEFAULT_BLOCKSIZE * 3];

    __shared__ int prefixSum[DEFAULT_WARPNUM];

    // [MAS determinism] mask of the real (idx>=0) lanes in this warp, captured while ALL 32 lanes
    // are still converged. Used below to drive a deterministic per-cluster residual reduction that
    // replaces the order-dependent float atomicAdd (which broke strict cross-env / run-to-run
    // bit-identity). Padding lanes (idx<0) are excluded and never participate in the warp collective.
    unsigned int _activeMsk = __ballot_sync(0xffffffffu, idx >= 0);

    if(laneId == 0)
    {
        // out-of-range banks: mark tree-compatible (their lanes carry zeros)
        prefixSum[localWarpId] = inRange ? _prefixOrigin[gwarpId] : 1;
    }
    __syncwarp();   // publish prefixSum to the whole warp (no early return above)

    // [fast path, corrected] non-strict only: when every bank of this warp is a
    // single cluster, an interval shuffle-tree (segments delimited by bank
    // starts) + one deposit per bank is the cheap aggregation. The OLD tree ran
    // with mask=__activemask() while padding lanes had already diverged out —
    // __shfl_down_sync then sourced lanes OUTSIDE the mask: CUDA-undefined
    // register garbage that varied with launch shape (the batch-drift bug).
    // Corrected: no early return, ALL 32 lanes participate under a full mask,
    // padding/out-of-range lanes contribute exact zeros. Strict mode
    // (g_det_reduce) keeps the deterministic ascending-lane reduction below —
    // its per-cluster sums feed exact order-independent binned deposits.
    const bool warpTree =
        (!g_det_reduce)
        && __all_sync(0xffffffffu, prefixSum[localWarpId] == 1);
    if(warpTree)
    {
        // Banks are BANKSIZE-aligned within the physical warp, so the segment
        // geometry is static: no ballot/brev/clz needed (the old
        // `mark << (warpId+1)` computed a 32-bit shift by 32 on physical
        // lane 31 — C++ UB). interval = distance to my bank's end.
        const bool     bBoundary = (laneId == 0);
        const unsigned interval  = (BANKSIZE - 1) - laneId;

        for(int iter = 1; iter < BANKSIZE; iter <<= 1)
        {
            float tmpx = __shfl_down_sync(0xffffffffu, r[0], iter);
            float tmpy = __shfl_down_sync(0xffffffffu, r[1], iter);
            float tmpz = __shfl_down_sync(0xffffffffu, r[2], iter);
            if(interval >= (unsigned)iter)
            {
                r[0] += tmpx;
                r[1] += tmpy;
                r[2] += tmpz;
            }
        }
        // bank-start lanes hold their bank's sum; the map fills real slots
        // from lane 0, so an in-range bank start always has idx >= 0.
        if(bBoundary && idx >= 0)
        {
            while(level < levelNum - 1)
            {
                level++;
                idx = _goingNext[idx];
                if(direct_mR)
                {
                    atomicAdd(&_multiLR[idx][0], r[0]);
                    atomicAdd(&_multiLR[idx][1], r[1]);
                    atomicAdd(&_multiLR[idx][2], r[2]);
                }
                else
                {
                    binned_deposit(g_mRbin + ((size_t)idx * 3 + 0) * BINNED_K, (double)r[0]);
                    binned_deposit(g_mRbin + ((size_t)idx * 3 + 1) * BINNED_K, (double)r[1]);
                    binned_deposit(g_mRbin + ((size_t)idx * 3 + 2) * BINNED_K, (double)r[2]);
                }
            }
        }
        return;
    }

    if(idx >= 0)
    {

        unsigned int connectMsk = _fineConnectMsk[idx];

        // Strict mode, or a warp whose banks are not all single-cluster:
        // deterministic ascending-lane reduction (handles prefix==1 too, since
        // connectMsk is then the bank's full real-slot mask).
        {
            // [MAS determinism] Deterministic replacement for the old order-dependent
            //   atomicAdd(c_sumResidual + warp*BANKSIZE + elected_lane, r)
            // which summed each cluster's lane residuals into its elected lane in
            // hardware-scheduling order → different FP rounding per env / per run → broke
            // strict cross-env & run-to-run bit-identity (P=0 diagonal was bit-exact, P=1 MAS
            // diverged from the 2nd Newton solve). Now: every real lane writes its own residual
            // into its own slot (no contention), then each cluster's elected lane sums its
            // members in ASCENDING lane order (reproducible). Matches the binned-determinism
            // design already used on the if-branch and the Sym6 apply.
            c_sumResidual[threadIdx.x]                         = r[0];
            c_sumResidual[threadIdx.x + DEFAULT_BLOCKSIZE]     = r[1];
            c_sumResidual[threadIdx.x + 2 * DEFAULT_BLOCKSIZE] = r[2];
            __syncwarp(_activeMsk);

            unsigned int electedPrefix = __popc(connectMsk & _LanemaskLt(laneId));
            if(electedPrefix == 0)
            {
                FloatP sx = 0, sy = 0, sz = 0;
                int    base = localWarpId * BANKSIZE;
                for(unsigned int m = connectMsk; m; m &= (m - 1))
                {
                    int l = __ffs(m) - 1;
                    sx += c_sumResidual[base + l];
                    sy += c_sumResidual[base + l + DEFAULT_BLOCKSIZE];
                    sz += c_sumResidual[base + l + 2 * DEFAULT_BLOCKSIZE];
                }
                while(level < levelNum - 1)
                {
                    level++;
                    idx = _goingNext[idx];
                    if(direct_mR)
                    {
                        atomicAdd(&_multiLR[idx][0], sx);
                        atomicAdd(&_multiLR[idx][1], sy);
                        atomicAdd(&_multiLR[idx][2], sz);
                    }
                    else
                    {
                        binned_deposit(g_mRbin + ((size_t)idx * 3 + 0) * BINNED_K, (double)sx);
                        binned_deposit(g_mRbin + ((size_t)idx * 3 + 1) * BINNED_K, (double)sy);
                        binned_deposit(g_mRbin + ((size_t)idx * 3 + 2) * BINNED_K, (double)sz);
                    }
                }
            }
        }
    }
}


__global__ void __collectFinalZ_new(double3*                  _Z,
                                    const Precision_T3*       d_multiLevelZ,
                                    const __GEIGEN__::itable* _coarseTable,
                                    int*                      _real_map_partId,
                                    int                       levelnum,
                                    int                       number,
                                    const double3*            _R            = nullptr,
                                    double*                   _rz_partials  = nullptr,
                                    const int*                _d2g          = nullptr,
                                    int                       _ng           = -1,
                                    bool                      _subtract_old = false)
{
    int    idx   = blockIdx.x * blockDim.x + threadIdx.x;
    double dot_i = 0.0;
    int    g     = -1;
    if(idx < number)
    {
        Precision_T3 cz;
        int          rdx            = _real_map_partId[idx];
        cz.x                        = d_multiLevelZ[rdx].x;
        cz.y                        = d_multiLevelZ[rdx].y;
        cz.z                        = d_multiLevelZ[rdx].z;
        __GEIGEN__::itable table    = _coarseTable[idx];
        int*               tablePtr = table.index;
        for(int i = 1; i < levelnum; i++)
        {
            int now = *(tablePtr + i - 1);
            cz.x += d_multiLevelZ[now].x;
            cz.y += d_multiLevelZ[now].y;
            cz.z += d_multiLevelZ[now].z;
        }

        double zx = (double)cz.x;
        double zy = (double)cz.y;
        double zz = (double)cz.z;
        if(_rz_partials)
        {
            double3 rv = _R[idx];
            if(_subtract_old)
            {
                double3 zold = _Z[idx];
                dot_i = rv.x * (zx - zold.x) + rv.y * (zy - zold.y) + rv.z * (zz - zold.z);
            }
            else
            {
                dot_i = rv.x * zx + rv.y * zy + rv.z * zz;
            }
            if(_ng > 0 && _d2g)
                g = _d2g[idx];
        }
        _Z[idx].x = zx;
        _Z[idx].y = zy;
        _Z[idx].z = zz;
    }
    if(_rz_partials)
    {
        if(_ng < 0)
        {
#pragma unroll
            for(int off = 16; off > 0; off >>= 1)
                dot_i += __shfl_down_sync(0xffffffffu, dot_i, off);
            if((threadIdx.x & 31) == 0 && dot_i != 0.0)
                atomicAdd(&_rz_partials[blockIdx.x & 255], dot_i);
        }
        else
        {
            int g0 = __shfl_sync(0xffffffffu, g, 0);
            if(g0 >= 0 && g0 < _ng && __all_sync(0xffffffffu, g == g0))
            {
#pragma unroll
                for(int off = 16; off > 0; off >>= 1)
                    dot_i += __shfl_down_sync(0xffffffffu, dot_i, off);
                if((threadIdx.x & 31) == 0 && dot_i != 0.0)
                    atomicAdd(&_rz_partials[(size_t)g0 * 256 + (blockIdx.x & 255)], dot_i);
            }
            else if(g >= 0 && g < _ng && dot_i != 0.0)
            {
                atomicAdd(&_rz_partials[(size_t)g * 256 + (idx & 255)], dot_i);
            }
        }
    }
}

// Fused mZ-bin combine + hierarchy gather. The explicit float cast preserves
// _mas_comb_mZ's double->float materialization before CollectFinalZ performs
// its fixed-order level sum.
__device__ __forceinline__ float _mas_comb_component(const double* bin,
                                                      int           node,
                                                      int           component)
{
    return static_cast<float>(binned_combine(
        bin + ((size_t)node * 3 + component) * BINNED_K));
}

__global__ void __collectFinalZ_binned_new(double3*                  Z,
                                           const double*             mZbin,
                                           const __GEIGEN__::itable* coarseTable,
                                           const int*                realMapPartId,
                                           int                       levelNum,
                                           int                       number,
                                           int                       clusterCount,
                                           size_t                    clusterCapacity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    // v0.8.4.2 can pad each environment independently, so table entries are
    // cumulative hierarchy IDs rather than values bounded by totalNodes.
    // Check both the current logical range and m_clusterCap's physical range
    // before dereferencing a binned cluster slot.
    int  rdx   = realMapPartId[idx];
    bool valid = rdx >= 0 && rdx < clusterCount
                 && static_cast<size_t>(rdx) < clusterCapacity;
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    if(valid)
    {
        cx = _mas_comb_component(mZbin, rdx, 0);
        cy = _mas_comb_component(mZbin, rdx, 1);
        cz = _mas_comb_component(mZbin, rdx, 2);
    }

    const int* table = coarseTable[idx].index;
    for(int level = 1; level < levelNum && valid; ++level)
    {
        int node = table[level - 1];
        valid    = node >= 0 && node < clusterCount
                   && static_cast<size_t>(node) < clusterCapacity;
        if(valid)
        {
            cx += _mas_comb_component(mZbin, node, 0);
            cy += _mas_comb_component(mZbin, node, 1);
            cz += _mas_comb_component(mZbin, node, 2);
        }
    }

    // An invalid internally-generated hierarchy must never turn into an OOB
    // read or a plausible zero correction. Preserve the solver's fail-fast
    // behavior by surfacing a NaN if an individual table entry is corrupt.
    if(!valid)
    {
        Z[idx] = make_double3(CUDART_NAN, CUDART_NAN, CUDART_NAN);
        return;
    }
    Z[idx] = make_double3(static_cast<double>(cx),
                          static_cast<double>(cy),
                          static_cast<double>(cz));
}



__global__ void _schwarzLocalXSym3(const __GEIGEN__::MasMatrixSymf* Pred,
                                   const Eigen::Vector3f*              mR,
                                   Precision_T3*                    mZ,
                                   int                              number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    int hessianSize = (BANKSIZE * 3) * (BANKSIZE);

    int Hid  = idx / hessianSize;
    int MRid = (idx % hessianSize) / (BANKSIZE);
    int MCid = (idx % hessianSize) % (BANKSIZE);

    int vrid = Hid * BANKSIZE + MRid / 3;
    int vcid = Hid * BANKSIZE + MCid;

    int r3id = MRid % 3;

    int    lvrid = vrid % BANKSIZE;
    int    lvcid = vcid % BANKSIZE;
    FloatP rdata = 0;

    __shared__ Eigen::Vector3f smR[BANKSIZE];

    if(threadIdx.x < BANKSIZE)
    {
        smR[threadIdx.x] = mR[vcid];
    }
    __syncthreads();

    if(lvcid >= lvrid)
    {
        int index = BANKSIZE * lvrid - lvrid * (lvrid + 1) / 2 + lvcid;
        rdata     = Pred[Hid].M[index](r3id, 0) * smR[lvcid][0]
                + Pred[Hid].M[index](r3id, 1) * smR[lvcid][1]
                + Pred[Hid].M[index](r3id, 2) * smR[lvcid][2];
    }
    else
    {
        int index = BANKSIZE * lvcid - lvcid * (lvcid + 1) / 2 + lvrid;
        rdata     = Pred[Hid].M[index](0, r3id) * smR[lvcid][0]
                + Pred[Hid].M[index](1, r3id) * smR[lvcid][1]
                + Pred[Hid].M[index](2, r3id) * smR[lvcid][2];
    }
    //__syncthreads();
    int landidx = threadIdx.x % BANKSIZE;
    // Static segment geometry (BANKSIZE-aligned rows inside the warp): the
    // former ballot/brev/clz path computed `mark << 32` on physical lane 31,
    // which is C++ undefined behavior. interval = distance to my row's end.
    bool         bBoundary = (landidx == 0);
    unsigned int interval  = (BANKSIZE - 1) - landidx;

    int maxSize = std::min(32, BANKSIZE);
    for(int iter = 1; iter < maxSize; iter <<= 1)
    {
        FloatP tmpx = __shfl_down_sync(0xffffffff, rdata, iter);
        if(interval >= iter)
        {

            rdata += tmpx;
        }
    }

    if(bBoundary)
    {
        atomicAdd((&(mZ[vrid].x) + MRid % 3), rdata);
    }
}


__global__ void _schwarzLocalXSym6(const __GEIGEN__::MasMatrixSymf* Pred,
                                   const Eigen::Vector3f*           mR,
                                   Precision_T3*                    mZ,
                                   int                              number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    int hessianSize = (BANKSIZE * BANKSIZE);

    int Hid   = idx / hessianSize;
    int lvrid = (idx % hessianSize) / (BANKSIZE);
    int lvcid = (idx % hessianSize) % (BANKSIZE);

    int vrid = Hid * BANKSIZE + lvrid;
    int vcid = Hid * BANKSIZE + lvcid;

    Eigen::Vector3f rdata;
    //rdata.setZero();

    __shared__ Eigen::Vector3f smR[BANKSIZE];

    if(threadIdx.x < BANKSIZE)
    {
        smR[threadIdx.x] = mR[vcid];
    }
    __syncthreads();

    if(vcid >= vrid)
    {
        int index = BANKSIZE * lvrid - lvrid * (lvrid + 1) / 2 + lvcid;
        rdata     = Pred[Hid].M[index] * smR[lvcid];
    }
    else
    {
        int index = BANKSIZE * lvcid - lvcid * (lvcid + 1) / 2 + lvrid;
        rdata     = Pred[Hid].M[index].transpose() * smR[lvcid];
    }
    //__syncthreads();
    int landidx = threadIdx.x % BANKSIZE;
    // Static segment geometry (BANKSIZE-aligned rows inside the warp): the
    // former ballot/brev/clz path computed `mark << 32` on physical lane 31,
    // which is C++ undefined behavior. interval = distance to my row's end.
    bool         bBoundary = (landidx == 0);
    unsigned int interval  = (BANKSIZE - 1) - landidx;

    int maxSize = std::min(32, BANKSIZE);
    for(int iter = 1; iter < maxSize; iter <<= 1)
    {
        FloatP tmpx = __shfl_down_sync(0xffffffff, rdata[0], iter);
        FloatP tmpy = __shfl_down_sync(0xffffffff, rdata[1], iter);
        FloatP tmpz = __shfl_down_sync(0xffffffff, rdata[2], iter);
        if(interval >= iter)
        {

            rdata[0] += tmpx;
            rdata[1] += tmpy;
            rdata[2] += tmpz;
        }
    }

    if(bBoundary)
    {
        // [4.3] binned deposit instead of float atomicAdd → order-independent ⇒ deterministic
        binned_deposit(g_mZbin + ((size_t)vrid * 3 + 0) * BINNED_K, (double)rdata[0]);
        binned_deposit(g_mZbin + ((size_t)vrid * 3 + 1) * BINNED_K, (double)rdata[1]);
        binned_deposit(g_mZbin + ((size_t)vrid * 3 + 2) * BINNED_K, (double)rdata[2]);
    }
}

// Fused coarse-mR combine + Schwarz apply. Each 16-row matrix bank is split
// into two independent 8-row/128-thread blocks. All threads in a block reach
// the shared-memory barrier; the launch geometry itself is bounded on the host
// by the current hierarchy count and m_clusterCap.
__global__ void _schwarzLocalXSym6_fused8(
    const __GEIGEN__::MasMatrixSymf* Pred,
    const Eigen::Vector3f*           mR,
    const double*                    mRbin,
    double*                          mZbin,
    int                              totalMapNodes,
    int                              clusterCount,
    size_t                           clusterCapacity)
{
    constexpr int rowsPerBlock = 8;
    const int     matrixId      = blockIdx.x / 2;
    const int     rowBase       = (blockIdx.x & 1) * rowsPerBlock;
    const int     localRow      = rowBase + threadIdx.x / BANKSIZE;
    const int     localCol      = threadIdx.x % BANKSIZE;
    const int     row           = matrixId * BANKSIZE + localRow;

    // Eigen::Vector3f has a non-trivial constructor, so use a plain shared
    // layout and load each bank once per half-bank block.
    __shared__ float smR[BANKSIZE][3];
    if(threadIdx.x < BANKSIZE)
    {
        const int node  = matrixId * BANKSIZE + threadIdx.x;
        const bool fine = node < totalMapNodes;
        const bool inRange = node >= 0 && node < clusterCount
                             && static_cast<size_t>(node) < clusterCapacity;
        if(inRange && fine)
        {
            smR[threadIdx.x][0] = mR[node][0];
            smR[threadIdx.x][1] = mR[node][1];
            smR[threadIdx.x][2] = mR[node][2];
        }
        else if(inRange)
        {
            smR[threadIdx.x][0] = _mas_comb_component(mRbin, node, 0);
            smR[threadIdx.x][1] = _mas_comb_component(mRbin, node, 1);
            smR[threadIdx.x][2] = _mas_comb_component(mRbin, node, 2);
        }
        else
        {
            smR[threadIdx.x][0] = 0.0f;
            smR[threadIdx.x][1] = 0.0f;
            smR[threadIdx.x][2] = 0.0f;
        }
    }
    __syncthreads();

    Eigen::Vector3f input;
    input[0] = smR[localCol][0];
    input[1] = smR[localCol][1];
    input[2] = smR[localCol][2];
    Eigen::Vector3f rdata;
    if(localCol >= localRow)
    {
        int index = BANKSIZE * localRow - localRow * (localRow + 1) / 2 + localCol;
        rdata     = Pred[matrixId].M[index] * input;
    }
    else
    {
        int index = BANKSIZE * localCol - localCol * (localCol + 1) / 2 + localRow;
        rdata     = Pred[matrixId].M[index].transpose() * input;
    }

    // Same static BANKSIZE-aligned segment geometry as v0.8.4.2's corrected
    // Sym6 kernel. In particular, there is no lane-31 left shift by 32.
    const int          laneInRow = threadIdx.x % BANKSIZE;
    const bool         rowHead   = laneInRow == 0;
    const unsigned int interval  = (BANKSIZE - 1) - laneInRow;
#pragma unroll
    for(int offset = 1; offset < BANKSIZE; offset <<= 1)
    {
        float x = __shfl_down_sync(0xffffffffu, rdata[0], offset);
        float y = __shfl_down_sync(0xffffffffu, rdata[1], offset);
        float z = __shfl_down_sync(0xffffffffu, rdata[2], offset);
        if(interval >= static_cast<unsigned int>(offset))
        {
            rdata[0] += x;
            rdata[1] += y;
            rdata[2] += z;
        }
    }

    if(rowHead && row < clusterCount
       && static_cast<size_t>(row) < clusterCapacity)
    {
        binned_deposit(mZbin + ((size_t)row * 3 + 0) * BINNED_K,
                       static_cast<double>(rdata[0]));
        binned_deposit(mZbin + ((size_t)row * 3 + 1) * BINNED_K,
                       static_cast<double>(rdata[1]));
        binned_deposit(mZbin + ((size_t)row * 3 + 2) * BINNED_K,
                       static_cast<double>(rdata[2]));
    }
}

// Fast non-binned Schwarz apply: reads float3 mR directly and stores float3 mZ
// directly (each row in [0, clusterCount) has a unique (blockIdx.x, rowHead) writer,
// eliminating d_mRbin/d_mZbin memsets and atomics).
__global__ void _schwarzLocalXSym6_direct8(
    const __GEIGEN__::MasMatrixSymf* Pred,
    const Eigen::Vector3f*           mR,
    Precision_T3*                    mZ,
    int                              clusterCount,
    size_t                           clusterCapacity)
{
    constexpr int rowsPerBlock = 8;
    const int     matrixId     = blockIdx.x / 2;
    const int     rowBase      = (blockIdx.x & 1) * rowsPerBlock;
    const int     localRow     = rowBase + threadIdx.x / BANKSIZE;
    const int     localCol     = threadIdx.x % BANKSIZE;
    const int     row          = matrixId * BANKSIZE + localRow;

    __shared__ float smR[BANKSIZE][3];
    if(threadIdx.x < BANKSIZE)
    {
        const int  node    = matrixId * BANKSIZE + threadIdx.x;
        const bool inRange = node >= 0 && node < clusterCount
                             && static_cast<size_t>(node) < clusterCapacity;
        if(inRange)
        {
            smR[threadIdx.x][0] = mR[node][0];
            smR[threadIdx.x][1] = mR[node][1];
            smR[threadIdx.x][2] = mR[node][2];
        }
        else
        {
            smR[threadIdx.x][0] = 0.0f;
            smR[threadIdx.x][1] = 0.0f;
            smR[threadIdx.x][2] = 0.0f;
        }
    }
    __syncthreads();

    Eigen::Vector3f input;
    input[0] = smR[localCol][0];
    input[1] = smR[localCol][1];
    input[2] = smR[localCol][2];
    Eigen::Vector3f rdata;
    if(localCol >= localRow)
    {
        int index = BANKSIZE * localRow - localRow * (localRow + 1) / 2 + localCol;
        rdata     = Pred[matrixId].M[index] * input;
    }
    else
    {
        int index = BANKSIZE * localCol - localCol * (localCol + 1) / 2 + localRow;
        rdata     = Pred[matrixId].M[index].transpose() * input;
    }

    const int          laneInRow = threadIdx.x % BANKSIZE;
    const bool         rowHead   = laneInRow == 0;
    const unsigned int interval  = (BANKSIZE - 1) - laneInRow;
#pragma unroll
    for(int offset = 1; offset < BANKSIZE; offset <<= 1)
    {
        float x = __shfl_down_sync(0xffffffffu, rdata[0], offset);
        float y = __shfl_down_sync(0xffffffffu, rdata[1], offset);
        float z = __shfl_down_sync(0xffffffffu, rdata[2], offset);
        if(interval >= static_cast<unsigned int>(offset))
        {
            rdata[0] += x;
            rdata[1] += y;
            rdata[2] += z;
        }
    }

    if(rowHead && row < clusterCount
       && static_cast<size_t>(row) < clusterCapacity)
    {
        mZ[row] = make_float3(rdata[0], rdata[1], rdata[2]);
    }
}


__device__ void get_index(int& row, int& col, const int& hash, const int& size)
{
    //row = 0;
    for(row = 0; row < size; row++)
    {
        col = hash - size * row + row * (row + 1) / 2;
        if(col >= 0 && col < size)
        {
            if(size * row - row * (row + 1) / 2 + col == hash)
                return;
        }
    }
}


__global__ void _schwarzLocalXSym9(const __GEIGEN__::MasMatrixSymf* Pred,
                                   const Eigen::Vector3f*           mR,
                                   Precision_T3*                    mZ,
                                   int                              number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;

    int hessianSize = (BANKSIZE * (1 + BANKSIZE)) / 2;

    int Hid   = idx / hessianSize;
    int index = (idx % hessianSize);
    int lvrid, lvcid;
    get_index(lvrid, lvcid, index, BANKSIZE);

    int vrid = Hid * BANKSIZE + lvrid;
    int vcid = Hid * BANKSIZE + lvcid;

    __shared__ int row_ids[BANKSIZE * BANKSIZE];
    row_ids[threadIdx.x] = vrid;

    __syncthreads();
    int prev_i = -1;
    if(threadIdx.x > 0)
    {
        prev_i = row_ids[threadIdx.x - 1];
    }

    auto block_value = Pred[Hid].M[index];
    Eigen::Vector3f rdata = block_value * mR[vcid];

    if(vrid != vcid)  // process lower triangle
    {
        Eigen::Vector3f vec_ =
            block_value.transpose() * mR[vrid];

        atomicAdd((&(mZ[vcid].x)), vec_[0]);
        atomicAdd((&(mZ[vcid].y)), vec_[1]);
        atomicAdd((&(mZ[vcid].z)), vec_[2]);
    }


    int warpId = threadIdx.x & 0x1f;
    //int lane_id = threadIdx.x % BANKSIZE;

    bool bBoundary = (warpId == 0) || (prev_i != vrid);
    auto mask_val  = __activemask();

    unsigned int mark = __ballot_sync(mask_val, bBoundary);  // a bit-mask
    mark              = __brev(mark);
    // guard the lane-31 case: a 32-bit shift by 32 is C++ UB (this kernel is
    // currently uncalled but kept compilable and UB-free; its segment
    // boundary is data-dependent so the static-geometry rewrite of Sym3/Sym6
    // does not apply here)
    int          clzlen   = (warpId >= 31) ? 32 : __clz(mark << (warpId + 1));
    unsigned int interval = std::min(clzlen, 31 - warpId);

    mark = interval;
    for(int iter = 1; iter & 0x1f; iter <<= 1)
    {
        int tmp = __shfl_down_sync(__activemask(), mark, iter);
        if(tmp > mark)
            mark = tmp;
    }
    int maxSize = __shfl_sync(mask_val, mark, 0);
    //__syncthreads();

    for(int iter = 1; iter < maxSize; iter <<= 1)
    {
        float tmpx = __shfl_down_sync(mask_val, rdata[0], iter);
        float tmpy = __shfl_down_sync(mask_val, rdata[1], iter);
        float tmpz = __shfl_down_sync(mask_val, rdata[2], iter);
        if(interval >= iter)
        {

            rdata[0] += tmpx;
            rdata[1] += tmpy;
            rdata[2] += tmpz;
        }
    }

    if(bBoundary)
    {
        atomicAdd((&(mZ[vrid].x)), rdata[0]);
        atomicAdd((&(mZ[vrid].y)), rdata[1]);
        atomicAdd((&(mZ[vrid].z)), rdata[2]);
    }
}


__global__ void _buildCollisionConnection_new(unsigned int* _pConnect,
                                              const int*    _pCoarseSpaceTable,
                                              const const int4* _collisionPair,
                                              const int* _real_map_partId,
                                              int        level,
                                              int        node_offset,
                                              int        vertNum,
                                              int        number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int4 MMCVIDI              = _collisionPair[idx];
    int* collitionPairStartId = &(MMCVIDI.x);
    if(MMCVIDI.x >= 0)
    {
        if(MMCVIDI.w < 0)
        {
            MMCVIDI.w = -MMCVIDI.w - 1;
        }

        for(int i = 0; i < 4; i++)
            collitionPairStartId[i] -= node_offset;

        int cpVertNum = 4;
        int cpVid[4];
        if(_pCoarseSpaceTable)
        {
            for(int i = 0; i < 4; i++)
                if(collitionPairStartId[i] >= 0)
                    cpVid[i] =
                        _pCoarseSpaceTable[collitionPairStartId[i] + (level - 1) * vertNum];
                else
                    cpVid[i] = -1;
        }
        else
        {
            for(int i = 0; i < 4; i++)
                if(collitionPairStartId[i] >= 0)
                    cpVid[i] = _real_map_partId[collitionPairStartId[i]];
                else
                    cpVid[i] = -1;
        }

        unsigned int connMsk[4] = {0};

        for(int i = 0; i < 4; i++)
        {
            for(int j = i + 1; j < 4; j++)
            {
                unsigned int myId = cpVid[i];
                unsigned int otId = cpVid[j];

                if(myId == otId || myId < 0 || otId < 0)
                {
                    continue;
                }
                if(myId / BANKSIZE == otId / BANKSIZE)
                {
                    connMsk[i] |= (1U << (otId % BANKSIZE));
                    connMsk[j] |= (1U << (myId % BANKSIZE));
                }
            }
        }
        if(_pCoarseSpaceTable)
        {
            for(int i = 0; i < 4; i++)
                if(cpVid[i] >= 0)
                {
                    atomicOr(_pConnect + cpVid[i], connMsk[i]);
                }
        }
        else
        {
            for(int i = 0; i < 4; i++)
                if(collitionPairStartId[i] >= 0)
                {
                    atomicOr(_pConnect + collitionPairStartId[i], connMsk[i]);
                }
        }
    }
    else
    {
        int v0I   = -MMCVIDI.x - 1;
        MMCVIDI.x = v0I;
        if(MMCVIDI.z < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.z = -MMCVIDI.z - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;

                for(int i = 0; i < 4; i++)
                    collitionPairStartId[i] -= node_offset;

                int cpVertNum = 4;
                int cpVid[4];
                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 4; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] =
                                _pCoarseSpaceTable[collitionPairStartId[i] + (level - 1) * vertNum];
                        else
                            cpVid[i] = -1;
                }
                else
                {
                    for(int i = 0; i < 4; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] = _real_map_partId[collitionPairStartId[i]];
                        else
                            cpVid[i] = -1;
                }

                unsigned int connMsk[4] = {0};

                for(int i = 0; i < 4; i++)
                {
                    for(int j = i + 1; j < 4; j++)
                    {
                        unsigned int myId = cpVid[i];
                        unsigned int otId = cpVid[j];

                        if(myId == otId || myId < 0 || otId < 0)
                        {
                            continue;
                        }
                        if(myId / BANKSIZE == otId / BANKSIZE)
                        {
                            connMsk[i] |= (1U << (otId % BANKSIZE));
                            connMsk[j] |= (1U << (myId % BANKSIZE));
                        }
                    }
                }

                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 4; i++)
                        if(cpVid[i] >= 0)
                        {
                            atomicOr(_pConnect + cpVid[i], connMsk[i]);
                        }
                }
                else
                {
                    for(int i = 0; i < 4; i++)
                        if(collitionPairStartId[i] >= 0)
                        {
                            atomicOr(_pConnect + collitionPairStartId[i], connMsk[i]);
                        }
                }
            }
            else
            {
                int cpVertNum = 2;
                int cpVid[2];

                for(int i = 0; i < 2; i++)
                    collitionPairStartId[i] -= node_offset;
                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 2; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] =
                                _pCoarseSpaceTable[collitionPairStartId[i] + (level - 1) * vertNum];
                        else
                            cpVid[i] = -1;
                }
                else
                {
                    for(int i = 0; i < 2; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] = _real_map_partId[collitionPairStartId[i]];
                        else
                            cpVid[i] = -1;
                }

                unsigned int connMsk[2] = {0};

                for(int i = 0; i < 2; i++)
                {
                    for(int j = i + 1; j < 2; j++)
                    {
                        unsigned int myId = cpVid[i];
                        unsigned int otId = cpVid[j];

                        if(myId == otId || myId < 0 || otId < 0)
                        {
                            continue;
                        }
                        if(myId / BANKSIZE == otId / BANKSIZE)
                        {
                            connMsk[i] |= (1U << (otId % BANKSIZE));
                            connMsk[j] |= (1U << (myId % BANKSIZE));
                        }
                    }
                }

                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 2; i++)
                        if(cpVid[i] >= 0)
                        {
                            atomicOr(_pConnect + cpVid[i], connMsk[i]);
                        }
                }
                else
                {
                    for(int i = 0; i < 2; i++)
                        if(collitionPairStartId[i] >= 0)
                        {
                            atomicOr(_pConnect + collitionPairStartId[i], connMsk[i]);
                        }
                }
            }
        }
        else if(MMCVIDI.w < 0)
        {
            if(MMCVIDI.y < 0)
            {
                MMCVIDI.y = -MMCVIDI.y - 1;
                MMCVIDI.w = -MMCVIDI.w - 1;
                for(int i = 0; i < 4; i++)
                    collitionPairStartId[i] -= node_offset;
                int cpVertNum = 4;
                int cpVid[4];
                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 4; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] =
                                _pCoarseSpaceTable[collitionPairStartId[i] + (level - 1) * vertNum];
                        else
                            cpVid[i] = -1;
                }
                else
                {
                    for(int i = 0; i < 4; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] = _real_map_partId[collitionPairStartId[i]];
                        else
                            cpVid[i] = -1;
                }

                unsigned int connMsk[4] = {0};

                for(int i = 0; i < 4; i++)
                {
                    for(int j = i + 1; j < 4; j++)
                    {
                        unsigned int myId = cpVid[i];
                        unsigned int otId = cpVid[j];

                        if(myId == otId || myId < 0 || otId < 0)
                        {
                            continue;
                        }
                        if(myId / BANKSIZE == otId / BANKSIZE)
                        {
                            connMsk[i] |= (1U << (otId % BANKSIZE));
                            connMsk[j] |= (1U << (myId % BANKSIZE));
                        }
                    }
                }

                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 4; i++)
                        if(cpVid[i] >= 0)
                        {
                            atomicOr(_pConnect + cpVid[i], connMsk[i]);
                        }
                }
                else
                {
                    for(int i = 0; i < 4; i++)
                        if(collitionPairStartId[i] >= 0)
                        {
                            atomicOr(_pConnect + collitionPairStartId[i], connMsk[i]);
                        }
                }
            }
            else
            {
                int cpVertNum = 3;
                int cpVid[3];
                for(int i = 0; i < 3; i++)
                    collitionPairStartId[i] -= node_offset;
                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 3; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] =
                                _pCoarseSpaceTable[collitionPairStartId[i] + (level - 1) * vertNum];
                        else
                            cpVid[i] = -1;
                }
                else
                {
                    for(int i = 0; i < 3; i++)
                        if(collitionPairStartId[i] >= 0)
                            cpVid[i] = _real_map_partId[collitionPairStartId[i]];
                        else
                            cpVid[i] = -1;
                }

                unsigned int connMsk[3] = {0};

                for(int i = 0; i < 3; i++)
                {
                    for(int j = i + 1; j < 3; j++)
                    {
                        unsigned int myId = cpVid[i];
                        unsigned int otId = cpVid[j];

                        if(myId == otId || myId < 0 || otId < 0)
                        {
                            continue;
                        }
                        if(myId / BANKSIZE == otId / BANKSIZE)
                        {
                            connMsk[i] |= (1U << (otId % BANKSIZE));
                            connMsk[j] |= (1U << (myId % BANKSIZE));
                        }
                    }
                }

                if(_pCoarseSpaceTable)
                {
                    for(int i = 0; i < 3; i++)
                        if(cpVid[i] >= 0)
                        {
                            atomicOr(_pConnect + cpVid[i], connMsk[i]);
                        }
                }
                else
                {
                    for(int i = 0; i < 3; i++)
                        if(collitionPairStartId[i] >= 0)
                        {
                            atomicOr(_pConnect + collitionPairStartId[i], connMsk[i]);
                        }
                }
            }
        }
        else
        {
            int cpVertNum = 4;
            int cpVid[4];
            for(int i = 0; i < 4; i++)
                collitionPairStartId[i] -= node_offset;
            if(_pCoarseSpaceTable)
            {
                for(int i = 0; i < 4; i++)
                    if(collitionPairStartId[i] >= 0)
                        cpVid[i] =
                            _pCoarseSpaceTable[collitionPairStartId[i] + (level - 1) * vertNum];
                    else
                        cpVid[i] = -1;
            }
            else
            {
                for(int i = 0; i < 4; i++)
                    if(collitionPairStartId[i] >= 0)
                        cpVid[i] = _real_map_partId[collitionPairStartId[i]];
                    else
                        cpVid[i] = -1;
            }

            unsigned int connMsk[4] = {0};

            for(int i = 0; i < 4; i++)
            {
                for(int j = i + 1; j < 4; j++)
                {
                    unsigned int myId = cpVid[i];
                    unsigned int otId = cpVid[j];

                    if(myId == otId || myId < 0 || otId < 0)
                    {
                        continue;
                    }
                    if(myId / BANKSIZE == otId / BANKSIZE)
                    {
                        connMsk[i] |= (1U << (otId % BANKSIZE));
                        connMsk[j] |= (1U << (myId % BANKSIZE));
                    }
                }
            }

            if(_pCoarseSpaceTable)
            {
                for(int i = 0; i < 4; i++)
                    if(cpVid[i] >= 0)
                    {
                        atomicOr(_pConnect + cpVid[i], connMsk[i]);
                    }
            }
            else
            {
                for(int i = 0; i < 4; i++)
                    if(collitionPairStartId[i] >= 0)
                    {
                        atomicOr(_pConnect + collitionPairStartId[i], connMsk[i]);
                    }
            }
        }
    }
}


// [per-env MAS] Env-segment an already-exclusive-scanned per-warp prefix so each env's coarse
// clusters occupy a BANKSIZE-aligned block → envs never share a bank at any level → the
// block-diagonal Schwarz smoother stays intra-env → strict cross-env / batch bit-identity.
// Homogeneous multi-env: env e owns warps [e*wpe,(e+1)*wpe). ALL device-side (integer, exact →
// zero determinism impact; no host round-trip, no sync — the earlier host cudaMemcpy version was
// only an implementation shortcut, not a determinism requirement).
//
// _mas_env_base: n_env is small → single thread. Computes each env's aligned base offset + its
// pre-mutation scan start (envStart, so _apply has no read-after-write hazard) + the padded total.
__global__ void _mas_env_base(const unsigned int* prefixSum, const unsigned int* prefix,
                              int wpe, int n_env, int* envBase, int* envStart, int* padTot)
{
    if(blockIdx.x != 0 || threadIdx.x != 0)
        return;
    int base = 0;
    for(int e = 0; e < n_env; e++)
    {
        int          sW = e * wpe, eW = (e + 1) * wpe;
        envStart[e]     = (int)prefixSum[sW];
        unsigned int Ce = prefixSum[eW - 1] + prefix[eW - 1] - prefixSum[sW];   // clusters in env e
        envBase[e]      = base;
        base += ((int)Ce + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    }
    *padTot = base;
}
// apply the per-env aligned offset to every warp's prefix (envStart precomputed ⇒ no RAW hazard)
__global__ void _mas_env_apply(unsigned int* prefixSum, const int* envBase, const int* envStart,
                               int warpNum, int wpe)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if(w >= warpNum)
        return;
    int e       = w / wpe;
    prefixSum[w] = (unsigned int)(envBase[e] + ((int)prefixSum[w] - envStart[e]));
}
// override d_levelSize[L].x with the per-env-padded cluster total (device — no host copy)
__global__ void _mas_env_setx(int2* levelSizeSlot, const int* padTot)
{
    if(blockIdx.x == 0 && threadIdx.x == 0)
        levelSizeSlot->x = *padTot;
}
// Host-side decision only (getenv + integer arithmetic, no device access → no sync): returns the
// effective env count to segment by, or <=1 when disabled.
//   default (STIFF_MAS_SEG unset): ON for multi-env (numEnvs>1) in EVERY mode.
//       Rationale: the envs never interact (the system is block-diagonal per env), so a per-env MAS
//       hierarchy is the CORRECT preconditioner; a global MAS would aggregate non-interacting envs
//       into shared coarse banks — meaningless AND slower. For strict it additionally gives the
//       cross-env/batch bit-identity contract. Single-env (numEnvs==1) → nothing to segment → OFF.
//   explicit override (any mode, e.g. for A/B perf tests):
//       STIFF_MAS_SEG=0 → force OFF  (measure the old global MAS)
//       STIFF_MAS_SEG=1 → force ON, use body-group count
//       STIFF_MAS_SEG=N → force ON, N envs
static int _mas_envSegN(int warpNum, int numEnvs)
{
    const char* force = getenv("STIFF_MAS_SEG");
    int n_env;
    if(force)
    {
        n_env = atoi(force);            // 0=off, 1=auto(body-group count)
        if(n_env == 0)
            return 1;
        if(n_env != 1 && n_env != numEnvs)
        {
            // A forced N different from the host-verified env count would
            // bypass the bank-range homogeneity guard in sim_engine.cu and
            // segment through env boundaries. Honor only the verified count.
            static int warned = 0;
            if(!warned)
            {
                warned = 1;
                printf("[per-env MAS] STIFF_MAS_SEG=%d ignored (verified env "
                       "count is %d); using the verified count\n",
                       n_env, numEnvs);
            }
        }
        n_env = numEnvs;
    }
    else
    {
        n_env = numEnvs;                // default: ON for multi-env, every mode (see rationale above)
    }
    // 4096 = d_envBase/d_envStart scratch capacity (also enforced host-side).
    if(n_env <= 1 || n_env > 4096 || warpNum <= 0 || warpNum % n_env != 0)
        return 1;
    return n_env;
}

void MASPreconditioner::BuildConnectMaskL0()
{

    //int number = totalNodes;
#ifdef GROUP
    int number    = totalMapNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;

    _buildCML0_new<<<numBlocks, blockSize>>>(d_neighborStart,
                                             d_neighborNum,
                                             d_neighborList,
                                             d_fineConnectMask,
                                             d_partId_map_real,
                                             d_real_map_partId,
                                             number);
#else
    int number    = totalNodes;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;

    _buildCML0<<<numBlocks, blockSize>>>(
        d_neighborStart, d_neighborNum, d_neighborList, d_fineConnectMask, number);
#endif
}

void MASPreconditioner::PreparePrefixSumL0()
{
    //int number = totalNodes;
#ifdef GROUP
    int number    = totalMapNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;

    _preparePrefixSumL0_new<<<numBlocks, blockSize>>>(
        d_prefixOriginal, d_fineConnectMask, d_partId_map_real, number);
#else
    int number    = totalNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;

    _preparePrefixSumL0<<<numBlocks, blockSize>>>(d_prefixOriginal, d_fineConnectMask, number);
#endif
}

void MASPreconditioner::BuildLevel1()
{
    //int number = totalNodes;
#ifdef GROUP
    int number    = totalMapNodes;
    if(number < 1)
        return;
    int blockSize = BANKSIZE * BANKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    //exclusive(d_prefixOriginal, d_prefixSumOriginal); wait to do;
    int warpNum = (number + BANKSIZE - 1) / BANKSIZE;
    thrust::exclusive_scan(GIPC_THRUST_POLICY, thrust::device_ptr<int>(d_prefixOriginal),
                           thrust::device_ptr<int>(d_prefixOriginal) + warpNum,
                           thrust::device_ptr<int>(d_prefixSumOriginal));
    // [per-env MAS] pad each env's level-1 clusters to a BANKSIZE-aligned block (no bank sharing).
    int _segN = _mas_envSegN(warpNum, m_numEnvs);
    if(_segN > 1)
    {
        int wpe = warpNum / _segN;
        _mas_env_base<<<1, 1>>>((unsigned int*)d_prefixSumOriginal, (unsigned int*)d_prefixOriginal,
                                wpe, _segN, d_envBase, d_envStart, d_padTot);
        _mas_env_apply<<<(warpNum + 255) / 256, 256>>>((unsigned int*)d_prefixSumOriginal, d_envBase,
                                                       d_envStart, warpNum, wpe);
    }
    _buildLevel1_new<<<numBlocks, blockSize>>>(d_levelSize,
                                               d_coarseSpaceTables,
                                               d_goingNext,
                                               d_fineConnectMask,
                                               d_prefixSumOriginal,
                                               d_prefixOriginal,
                                               d_partId_map_real,
                                               number);
    if(_segN > 1)
        _mas_env_setx<<<1, 1>>>(d_levelSize + 1, d_padTot);   // padded level-1 cluster count (device)
#else
    int number    = totalNodes;
    int blockSize = BANKSIZE * BANKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    //exclusive(d_prefixOriginal, d_prefixSumOriginal); wait to do;
    int warpNum = (number + BANKSIZE - 1) / BANKSIZE;
    thrust::exclusive_scan(GIPC_THRUST_POLICY, thrust::device_ptr<int>(d_prefixOriginal),
                           thrust::device_ptr<int>(d_prefixOriginal) + warpNum,
                           thrust::device_ptr<int>(d_prefixSumOriginal));
    _buildLevel1<<<numBlocks, blockSize>>>(d_levelSize,
                                           d_coarseSpaceTables,
                                           d_goingNext,
                                           d_fineConnectMask,
                                           d_prefixSumOriginal,
                                           d_prefixOriginal,
                                           number);
#endif
}

void MASPreconditioner::BuildConnectMaskLx(int level)
{
    //int number = totalNodes;
#ifdef GROUP
    int number    = totalMapNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    _buildConnectMaskLx_new<<<numBlocks, blockSize>>>(d_neighborStart,
                                                      d_neighborNum,
                                                      d_neighborList,
                                                      d_coarseSpaceTables,
                                                      d_nextConnectMask,
                                                      d_fineConnectMask,
                                                      level,
                                                      d_partId_map_real,
                                                      totalNodes,
                                                      number);
#else
    int number    = totalNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    _buildConnectMaskLx<<<numBlocks, blockSize>>>(d_neighborStart,
                                                  d_neighborNum,
                                                  d_neighborList,
                                                  d_coarseSpaceTables,
                                                  d_nextConnectMask,
                                                  d_fineConnectMask,
                                                  level,
                                                  number);
#endif
}

void MASPreconditioner::NextLevelCluster(int level)
{
    int number    = h_clevelSize.x;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    _nextLevelCluster<<<numBlocks, blockSize>>>(d_nextConnectMask, d_nextPrefix, number);
}

void MASPreconditioner::ComputeNextLevel(int level)
{
    int number    = totalNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    _computeNextLevel<<<numBlocks, blockSize>>>(
        d_coarseSpaceTables, d_nextConnectMask, level, number);
}

void MASPreconditioner::PrefixSumLx(int level)
{
    int number     = h_clevelSize.x;
    if(number < 1)
        return;
    int levelBegin = h_clevelSize.y;
    int blockSize  = BANKSIZE * BANKSIZE;
    int numBlocks  = (number + blockSize - 1) / blockSize;

    int warpNum = (number + BANKSIZE - 1) / BANKSIZE;
    thrust::exclusive_scan(GIPC_THRUST_POLICY, thrust::device_ptr<unsigned int>(d_nextPrefix),
                           thrust::device_ptr<unsigned int>(d_nextPrefix) + warpNum,
                           thrust::device_ptr<unsigned int>(d_nextPrefixSum));
    // [per-env MAS] pad each env's level-(level+1) clusters to a BANKSIZE-aligned block.
    int _segN = _mas_envSegN(warpNum, m_numEnvs);
    if(_segN > 1)
    {
        int wpe = warpNum / _segN;
        _mas_env_base<<<1, 1>>>(d_nextPrefixSum, d_nextPrefix, wpe, _segN, d_envBase, d_envStart, d_padTot);
        _mas_env_apply<<<(warpNum + 255) / 256, 256>>>(d_nextPrefixSum, d_envBase, d_envStart, warpNum, wpe);
    }

    _prefixSumLx<<<numBlocks, blockSize>>>(
        d_levelSize, d_nextPrefix, d_nextPrefixSum, d_nextConnectMask, d_goingNext, level, levelBegin, number);
    if(_segN > 1)
        _mas_env_setx<<<1, 1>>>(d_levelSize + level + 1, d_padTot);   // padded cluster count (device)
}

void MASPreconditioner::AggregationKernel()
{
    int number    = totalNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    _aggregationKernel<<<numBlocks, blockSize>>>(
        d_denseLevel, d_coarseTable, d_goingNext, levelnum, number);
}


void MASPreconditioner::computeNumLevels(int vertNum)
{
    int totalSz = 0;
    int nLevel  = 1;
    int levelSz = (vertNum + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
    totalSz += levelSz;

    while(levelSz > BANKSIZE)
    {
        levelSz /= BANKSIZE;

        nLevel++;
        levelSz = (levelSz + BANKSIZE - 1) / BANKSIZE * BANKSIZE;
        totalSz += levelSz;
    }
    nLevel   = nLevel + 1;
    levelnum = nLevel > 6 ? 6 : nLevel;
    printf("level num:  %d\n", levelnum);
    //totalSize = totalSz * SizeRatio;
}

void MASPreconditioner::BuildCollisionConnection(unsigned int* connectionMsk,
                                                 int*          coarseTableSpace,
                                                 int           level,
                                                 int           cpNum)
{
    int number    = cpNum;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
#ifdef GROUP
    _buildCollisionConnection_new<<<numBlocks, blockSize>>>(connectionMsk,
                                                            coarseTableSpace,
                                                            _collisonPairs,
                                                            d_real_map_partId,
                                                            level,
                                                            collision_node_Offset,
                                                            totalNodes,
                                                            number);

#else
    _buildCollisionConnection<<<numBlocks, blockSize>>>(
        connectionMsk, coarseTableSpace, _collisonPairs, level, collision_node_Offset, totalNodes, number);

#endif
}
#include <fstream>
static inline int2 _mas_read_levelsize_pinned(const int2* d_ptr)
{
    static thread_local int2*       s_h_sz = nullptr;
    static thread_local cudaEvent_t s_evt  = nullptr;
    if(!s_h_sz)
    {
        CUDA_SAFE_CALL(cudaHostAlloc((void**)&s_h_sz, sizeof(int2), cudaHostAllocDefault));
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&s_evt, cudaEventDisableTiming));
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        s_h_sz, d_ptr, sizeof(int2), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaEventRecord(s_evt, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaEventSynchronize(s_evt));
    return *s_h_sz;
}

int MASPreconditioner::ReorderRealtime(int cpNum)
{
    CUDA_SAFE_CALL(cudaMemsetAsync(d_levelSize, 0, levelnum * sizeof(int2)));


    BuildConnectMaskL0();
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    if(cpNum)
        BuildCollisionConnection(d_fineConnectMask, nullptr, -1, cpNum);
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    PreparePrefixSumL0();

    BuildLevel1();
    static const bool s_no_dev_coarsen = [] {
        const char* e = getenv("STIFF_NO_MAS_DEV_COARSEN");
        return e && e[0] && e[0] != '0';
    }();
    const bool dev_coarsen = !s_no_dev_coarsen && (m_numEnvs <= 1) && (m_clusterCap > 0);
    for(int level = 1; level < levelnum; level++)
    {
        // clear the FULL cluster-space capacity: padded slots beyond the real
        // cluster count are read by _nextLevelCluster/_prefixSumLx and must be
        // deterministic zeros, not stale/uninitialized memory.
        CUDA_SAFE_CALL(cudaMemsetAsync(d_nextConnectMask, 0, m_clusterCap * sizeof(int)));

        BuildConnectMaskLx(level);
        //CUDA_SAFE_CALL(cudaDeviceSynchronize());
        if(cpNum)
            BuildCollisionConnection(d_nextConnectMask, d_coarseSpaceTables, level, cpNum);

        if(dev_coarsen)
        {
            const int nb_c = (m_clusterCap + DEFAULT_BLOCKSIZE - 1) / DEFAULT_BLOCKSIZE;
            _nextLevelCluster_dev<<<nb_c, DEFAULT_BLOCKSIZE>>>(
                d_levelSize, level, d_nextConnectMask, d_nextPrefix);
            _mas_scan_next_prefix_dev<<<1, 256>>>(
                d_levelSize, level, d_nextPrefix, d_nextPrefixSum);
            const int bs_p = BANKSIZE * BANKSIZE;
            const int nb_p = (m_clusterCap + bs_p - 1) / bs_p;
            _prefixSumLx_dev<<<nb_p, bs_p>>>(
                d_levelSize, d_nextPrefix, d_nextPrefixSum, d_nextConnectMask, d_goingNext, level);
        }
        else
        {
            h_clevelSize = _mas_read_levelsize_pinned(d_levelSize + level);

            NextLevelCluster(level);

            PrefixSumLx(level);
        }

        ComputeNextLevel(level);
    }

    h_clevelSize = _mas_read_levelsize_pinned(d_levelSize + levelnum);

    totalNumberClusters = h_clevelSize.y;

    AggregationKernel();

    return totalNumberClusters;
}

bool MASPreconditioner::use_static_topo() const
{
    static const bool s_dynamic = [] {
        const char* e = getenv("STIFF_MAS_DYNAMIC_TOPO");
        return (e && e[0] && e[0] != '0')
            || getenv("STIFF_SPMV_DET") != nullptr
            || getenv("STIFF_DIAG_BINNED_GRAD") != nullptr
            || getenv("STIFF_MAS_DUMP") != nullptr;
    }();
    return !s_dynamic && (m_numEnvs <= 1) && (totalNodes > 0) && (totalMapNodes > 0);
}

bool MASPreconditioner::prepareReorderAsync(int cpNum, cudaStream_t stream)
{
    m_reorder_stream = nullptr;
    if(use_static_topo() && m_static_topo_built)
        return false;
    static const bool s_no_dev_coarsen = [] {
        const char* e = getenv("STIFF_NO_MAS_DEV_COARSEN");
        return e && e[0] && e[0] != '0';
    }();
    if(totalNodes < 1 || totalMapNodes < 1 || m_numEnvs > 1 || m_clusterCap <= 0 || s_no_dev_coarsen
       || !stream)
        return false;
    if(use_static_topo())
        cpNum = 0;  // static FEM topology ignores dynamic collision edges (matches libuipc)
#ifndef GROUP
    return false;
#else
    CUDA_SAFE_CALL(cudaMemcpyAsync(d_neighborList,
                                   d_neighborListInit,
                                   neighborListSize * sizeof(unsigned int),
                                   cudaMemcpyDeviceToDevice,
                                   stream));
    CUDA_SAFE_CALL(cudaMemcpyAsync(d_neighborNum,
                                   d_neighborNumInit,
                                   totalNodes * sizeof(unsigned int),
                                   cudaMemcpyDeviceToDevice,
                                   stream));
    CUDA_SAFE_CALL(cudaMemsetAsync(d_levelSize, 0, levelnum * sizeof(int2), stream));

    const int bs    = DEFAULT_BLOCKSIZE;
    const int nbMap = (totalMapNodes + bs - 1) / bs;
    _buildCML0_new<<<nbMap, bs, 0, stream>>>(d_neighborStart,
                                             d_neighborNum,
                                             d_neighborList,
                                             d_fineConnectMask,
                                             d_partId_map_real,
                                             d_real_map_partId,
                                             totalMapNodes);
    if(cpNum > 0)
    {
        const int nbCp = (cpNum + bs - 1) / bs;
        _buildCollisionConnection_new<<<nbCp, bs, 0, stream>>>(d_fineConnectMask,
                                                               nullptr,
                                                               _collisonPairs,
                                                               d_real_map_partId,
                                                               -1,
                                                               collision_node_Offset,
                                                               totalNodes,
                                                               cpNum);
    }
    _preparePrefixSumL0_new<<<nbMap, bs, 0, stream>>>(
        d_prefixOriginal, d_fineConnectMask, d_partId_map_real, totalMapNodes);

    const int bsB     = BANKSIZE * BANKSIZE;
    const int nbMapB  = (totalMapNodes + bsB - 1) / bsB;
    const int warpNum = (totalMapNodes + BANKSIZE - 1) / BANKSIZE;
    _mas_scan_int_k<<<1, 256, 0, stream>>>(d_prefixOriginal, d_prefixSumOriginal, warpNum);
    _buildLevel1_new<<<nbMapB, bsB, 0, stream>>>(d_levelSize,
                                                 d_coarseSpaceTables,
                                                 d_goingNext,
                                                 d_fineConnectMask,
                                                 d_prefixSumOriginal,
                                                 d_prefixOriginal,
                                                 d_partId_map_real,
                                                 totalMapNodes);

    const int nbNodes = (totalNodes + bs - 1) / bs;
    const int nbCap   = (m_clusterCap + bs - 1) / bs;
    const int nbCapB  = (m_clusterCap + bsB - 1) / bsB;
    for(int level = 1; level < levelnum; ++level)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(d_nextConnectMask, 0, m_clusterCap * sizeof(int), stream));
        _buildConnectMaskLx_new<<<nbMap, bs, 0, stream>>>(d_neighborStart,
                                                          d_neighborNum,
                                                          d_neighborList,
                                                          d_coarseSpaceTables,
                                                          d_nextConnectMask,
                                                          d_fineConnectMask,
                                                          level,
                                                          d_partId_map_real,
                                                          totalNodes,
                                                          totalMapNodes);
        if(cpNum > 0)
        {
            const int nbCp = (cpNum + bs - 1) / bs;
            _buildCollisionConnection_new<<<nbCp, bs, 0, stream>>>(d_nextConnectMask,
                                                                   d_coarseSpaceTables,
                                                                   _collisonPairs,
                                                                   d_real_map_partId,
                                                                   level,
                                                                   collision_node_Offset,
                                                                   totalNodes,
                                                                   cpNum);
        }
        _nextLevelCluster_dev<<<nbCap, bs, 0, stream>>>(
            d_levelSize, level, d_nextConnectMask, d_nextPrefix);
        _mas_scan_next_prefix_dev<<<1, 256, 0, stream>>>(
            d_levelSize, level, d_nextPrefix, d_nextPrefixSum);
        _prefixSumLx_dev<<<nbCapB, bsB, 0, stream>>>(
            d_levelSize, d_nextPrefix, d_nextPrefixSum, d_nextConnectMask, d_goingNext, level);
        _computeNextLevel<<<nbNodes, bs, 0, stream>>>(
            d_coarseSpaceTables, d_nextConnectMask, level, totalNodes);
    }
    _aggregationKernel<<<nbNodes, bs, 0, stream>>>(
        d_denseLevel, d_coarseTable, d_goingNext, levelnum, totalNodes);
    m_reorder_stream = stream;
    return true;
#endif
}


void MASPreconditioner::PrepareHessian_bcoo(Eigen::Matrix3d* triplet_values,
                                            int*             row_ids,
                                            int*             col_ids,
                                            uint32_t*        indices,
                                            int              offset,
                                            int              triplet_number)
{
    //cudaEvent_t start, end0, end1, end2;
    //cudaEventCreate(&start);
    //cudaEventCreate(&end0);
    //cudaEventCreate(&end1);

    //cudaEventRecord(start);



    using namespace muda;
    int tripletNum = triplet_number;
    static const bool s_mas_strict_mat =
        getenv("STIFF_SPMV_DET") != nullptr
        || getenv("STIFF_DIAG_BINNED_GRAD") != nullptr
        || getenv("STIFF_MAS_DUMP") != nullptr
        || getenv("STIFF_NO_MAS_DIRECT") != nullptr;
    const bool direct_mat = !s_mas_strict_mat;
    // [4.3] zero the binned coarse-aggregation accumulator + bind the device-symbol pointer.
    // Only COARSE cluster-blocks accumulate (fine blocks are set directly at level 0).
    if(!direct_mat)
    {
        int startC = totalMapNodes / BANKSIZE;
        int endC   = totalNumberClusters / BANKSIZE;
        if(endC > startC)
            CUDA_SAFE_CALL(cudaMemsetAsync(
                d_matbin + (size_t)startC * MAS_NB * 9 * BINNED_K, 0,
                (size_t)(endC - startC) * MAS_NB * 9 * BINNED_K * sizeof(double)));
        CUDA_SAFE_CALL(gipc_to_symbol_cached(g_matbin, &d_matbin, sizeof(double*)));
    }
    if(true)
    {
        ParallelFor()
            .file_line(__FILE__, __LINE__)
            .apply(
                tripletNum,
                [offset           = offset,
                 levelNum         = levelnum,
                 _goingNext       = d_goingNext,
                 _invMatrix       = d_inverseMatMas,
                 _real_map_partId = d_real_map_partId,
                 direct_mat,
                 indices,
                 triplet_values, row_ids, col_ids] __device__(int I) mutable
                {
                    int index                              = indices ? indices[I] : I;
                    auto vertRid_real                      = row_ids[index];
                    auto vertCid_real                       = col_ids[index];
                    auto H = triplet_values[index];
                    //auto&& [vertRid_real, vertCid_real, H] = hessian(index);
                    vertRid_real -= offset;
                    vertCid_real -= offset;
                    int vertCid = _real_map_partId[vertCid_real];
                    int vertRid = _real_map_partId[vertRid_real];
                    int cPid    = vertCid / BANKSIZE;


                    if(vertCid / BANKSIZE == vertRid / BANKSIZE)
                    {
                        if(vertCid >= vertRid)
                        {
                            int bvRid = vertRid % BANKSIZE;
                            int bvCid = vertCid % BANKSIZE;
                            int index = BANKSIZE * bvRid - bvRid * (bvRid + 1) / 2 + bvCid;

                            _invMatrix[cPid].M[index] = H;
                        }
                        else
                        {
                            int bvRid = vertRid % BANKSIZE;
                            int bvCid = vertCid % BANKSIZE;
                            int index = BANKSIZE * bvCid - bvCid * (bvCid + 1) / 2 + bvRid;

                            _invMatrix[cPid].M[index] = H.transpose();
                        }
                    }
                    else
                    {
                        int level = 0;
                        while(level < levelNum - 1)
                        {
                            level++;
                            if(level == 1)
                            {
                                vertCid = _goingNext[vertCid_real];
                                vertRid = _goingNext[vertRid_real];
                            }
                            else
                            {
                                vertCid = _goingNext[vertCid];
                                vertRid = _goingNext[vertRid];
                            }
                            cPid = vertCid / BANKSIZE;
                            if(vertCid / BANKSIZE == vertRid / BANKSIZE)
                            {

                                if(vertCid >= vertRid)
                                {
                                    int bvRid = vertRid % BANKSIZE;
                                    int bvCid = vertCid % BANKSIZE;
                                    int index = BANKSIZE * bvRid
                                                - bvRid * (bvRid + 1) / 2 + bvCid;
                                    for(int i = 0; i < 3; i++)
                                    {
                                        for(int j = 0; j < 3; j++)
                                        {
                                            if(direct_mat)
                                            {
                                                double v = (vertCid == vertRid) ? (H(i, j) + H(j, i)) : H(i, j);
                                                atomicAdd(&_invMatrix[cPid].M[index](i, j), v);
                                            }
                                            else
                                            {
                                                binned_deposit(
                                                    g_matbin
                                                        + (((size_t)cPid * MAS_NB + index) * 9 + i * 3 + j)
                                                              * BINNED_K,
                                                    H(i, j));
                                                if(vertCid == vertRid)
                                                {
                                                    binned_deposit(
                                                        g_matbin
                                                            + (((size_t)cPid * MAS_NB + index) * 9 + i * 3
                                                               + j)
                                                                  * BINNED_K,
                                                        H(j, i));
                                                }
                                            }
                                        }
                                    }
                                }
                                else
                                {
                                    int bvRid = vertRid % BANKSIZE;
                                    int bvCid = vertCid % BANKSIZE;
                                    int index = BANKSIZE * bvCid
                                                - bvCid * (bvCid + 1) / 2 + bvRid;
                                    for(int i = 0; i < 3; i++)
                                    {
                                        for(int j = 0; j < 3; j++)
                                        {
                                            if(direct_mat)
                                            {
                                                atomicAdd(&_invMatrix[cPid].M[index](i, j), H(j, i));
                                            }
                                            else
                                            {
                                                binned_deposit(
                                                    g_matbin
                                                        + (((size_t)cPid * MAS_NB + index) * 9 + i * 3 + j)
                                                              * BINNED_K,
                                                    H(j, i));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                });

        tripletNum    = totalMapNodes * BANKSIZE;
        int threadNum = BANKSIZE * BANKSIZE;
        int blockNum  = (tripletNum + threadNum - 1) / threadNum;

        ParallelFor(blockNum, threadNum)
            .file_line(__FILE__, __LINE__)
            .apply(
                tripletNum,
                [levelNum         = levelnum,
                 _goingNext       = d_goingNext,
                 _invMatrix       = d_inverseMatMas,
                 _partId_map_real = d_partId_map_real,
                 _fineConnectMsk  = d_fineConnectMask,
                 direct_mat,
                 _prefix0 = d_prefixOriginal] __device__(int idx) mutable
                {
                    int HSIZE = (BANKSIZE * BANKSIZE);
                    int Hid   = idx / HSIZE;
                    int LMRid = (idx % HSIZE) / BANKSIZE;
                    int LMCid = (idx % HSIZE) % BANKSIZE;

                    int MRid = Hid * BANKSIZE + LMRid;
                    int MCid = Hid * BANKSIZE + LMCid;

                    int            rdx = _partId_map_real[MRid];
                    int            cdx = _partId_map_real[MCid];
                    __shared__ int prefix;

                    if(threadIdx.x == 0)
                    {
                        prefix = _prefix0[Hid];
                    }
                    __syncthreads();
                    Eigen::Matrix3d mat3;
                    if(LMCid >= LMRid)
                    {
                        int index = BANKSIZE * LMRid - LMRid * (LMRid + 1) / 2 + LMCid;
                        mat3 = _invMatrix[Hid].M[index];
                    }
                    else
                    {
                        int index = BANKSIZE * LMCid - LMCid * (LMCid + 1) / 2 + LMRid;
                        mat3 = _invMatrix[Hid].M[index].transpose();
                    }

                    const bool validPair = (rdx >= 0) && (cdx >= 0);
                    if(prefix == 1 && !g_det_reduce)
                    {
                        Eigen::Matrix3d mat3_c;
                        if(validPair)
                            mat3_c = mat3;
                        else
                            mat3_c.setZero();
                        for(int iter = 1; iter < 32; iter <<= 1)
                        {
                            for(int i = 0; i < 3; i++)
                                for(int j = 0; j < 3; j++)
                                {
                                    double t = __shfl_down_sync(0xffffffffu,
                                                                mat3_c(i, j), iter);
                                    mat3_c(i, j) += t;
                                }
                        }
                        unsigned validMsk = __ballot_sync(0xffffffffu, validPair);
                        int      leadLane = validMsk ? (__ffs(validMsk) - 1) : 0;
                        int      leadRdx  = __shfl_sync(0xffffffffu, rdx, leadLane);
                        if((threadIdx.x & 0x1f) == 0 && validMsk)
                        {
                            int level  = 0;
                            int nextId = leadRdx;
                            while(level < levelNum - 1)
                            {
                                level++;
                                nextId    = _goingNext[nextId];
                                int cPid  = nextId / BANKSIZE;
                                int bvRid = nextId % BANKSIZE;
                                int index = BANKSIZE * bvRid
                                            - bvRid * (bvRid + 1) / 2 + bvRid;
                                for(int i = 0; i < 3; i++)
                                    for(int j = 0; j < 3; j++)
                                    {
                                        if(direct_mat)
                                            atomicAdd(&_invMatrix[cPid].M[index](i, j), mat3_c(i, j));
                                        else
                                            binned_deposit(
                                                g_matbin
                                                    + (((size_t)cPid * MAS_NB + index) * 9 + i * 3 + j)
                                                          * BINNED_K,
                                                mat3_c(i, j));
                                    }
                            }
                        }
                    }
                    else if(validPair)
                    {
                        if(prefix == 1)
                        {
                            int level  = 0;
                            int nextId = rdx;
                            while(level < levelNum - 1)
                            {
                                level++;
                                nextId    = _goingNext[nextId];
                                int cPid  = nextId / BANKSIZE;
                                int bvRid = nextId % BANKSIZE;
                                int index = BANKSIZE * bvRid
                                            - bvRid * (bvRid + 1) / 2 + bvRid;
                                for(int i = 0; i < 3; i++)
                                {
                                    for(int j = 0; j < 3; j++)
                                    {
                                        if(direct_mat)
                                            atomicAdd(&_invMatrix[cPid].M[index](i, j), mat3(i, j));
                                        else
                                            binned_deposit(
                                                g_matbin
                                                    + (((size_t)cPid * MAS_NB + index) * 9 + i * 3 + j)
                                                          * BINNED_K,
                                                mat3(i, j));
                                    }
                                }
                            }
                        }
                        else
                        {
                            int level = 0;
                            while(level < levelNum - 1)
                            {
                                level++;
                                rdx      = _goingNext[rdx];
                                cdx      = _goingNext[cdx];
                                int cPid = cdx / BANKSIZE;
                                if(rdx / BANKSIZE == cdx / BANKSIZE)
                                {

                                    if(cdx >= rdx)
                                    {

                                        int bvRid = rdx % BANKSIZE;
                                        int bvCid = cdx % BANKSIZE;
                                        int index = BANKSIZE * bvRid
                                                    - bvRid * (bvRid + 1) / 2 + bvCid;


                                        for(int i = 0; i < 3; i++)
                                        {
                                            for(int j = 0; j < 3; j++)
                                            {
                                                if(direct_mat)
                                                    atomicAdd(&_invMatrix[cPid].M[index](i, j), mat3(i, j));
                                                else
                                                    binned_deposit(
                                                        g_matbin
                                                            + (((size_t)cPid * MAS_NB + index) * 9 + i * 3
                                                               + j)
                                                                  * BINNED_K,
                                                        mat3(i, j));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
    }
    


    //cudaEventRecord(end0);
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    int blockSize2 = 32 * 3;
    //int number2    = totalNumberClusters / BANKSIZE;
    int number2    = totalNumberClusters * 3;
    if(number2 < 1)
        return;
    int numBlocks2 = (number2 + blockSize2 - 1) / blockSize2;

    if(!direct_mat)
    {  // [4.3] combine binned coarse aggregation back into d_inverseMatMas (before inversion)
        int startC = totalMapNodes / BANKSIZE;
        int endC   = totalNumberClusters / BANKSIZE;
        int nblk   = (endC - startC) * MAS_NB;
        if(nblk > 0)
            _mas_comb_mat<<<(nblk + 255) / 256, 256>>>(d_inverseMatMas, d_matbin, startC, endC);
    }

    // [nv-port 2] register sweep inverse (one 96-thread block per cluster); STIFF_MAS_INV_GJ=1 = old kernel
    static const bool s_mas_inv_gj = getenv("STIFF_MAS_INV_GJ") != nullptr;
    if(s_mas_inv_gj)
        __inverse6_P96x96<<<numBlocks2, blockSize2>>>(d_precondMatMas, d_inverseMatMas, number2);
    else
    {
        const int nmat    = totalNumberClusters / BANKSIZE;
        const int l0_mats = totalMapNodes / BANKSIZE;
        const int seg_n   = (m_d_env_active && m_active_mask_ng > 1)
                                ? _mas_envSegN(l0_mats, m_numEnvs)
                                : 1;
        const int l0_wpe  = (seg_n > 1) ? (l0_mats / seg_n) : 0;
        if(nmat > 0)
            _mas_inverse_sweep48<<<nmat, MAS_SWEEP_THREADS>>>(
                d_precondMatMas, d_inverseMatMas, nmat,
                (seg_n > 1) ? m_d_env_active : nullptr, l0_mats, l0_wpe, seg_n);
        // [nv-port 2] STIFF_MAS_INV_CHECK=1: for the first 5 assemblies also run the old kernel on the
        // same input and print max |sweep - GJ| and max |entry| over every stored float.
        static const bool s_check   = getenv("STIFF_MAS_INV_CHECK") != nullptr;
        static int        s_checked = 0;
        if(s_check && nmat > 0 && s_checked < 5)
        {
            ++s_checked;
            __GEIGEN__::MasMatrixSymf* ref = nullptr;
            unsigned int*              acc = nullptr;
            CUDA_SAFE_CALL(cudaMalloc((void**)&ref, (size_t)nmat * sizeof(__GEIGEN__::MasMatrixSymf)));
            CUDA_SAFE_CALL(cudaMalloc((void**)&acc, 3 * sizeof(unsigned int)));
            CUDA_SAFE_CALL(cudaMemset(acc, 0, 3 * sizeof(unsigned int)));
            __inverse6_P96x96<<<numBlocks2, blockSize2>>>(ref, d_inverseMatMas, number2);
            const size_t n = (size_t)nmat * sizeof(__GEIGEN__::MasMatrixSymf) / sizeof(float);
            _mas_inv_cmp<<<(unsigned)((n + 255) / 256), 256>>>(
                reinterpret_cast<const float*>(d_precondMatMas), reinterpret_cast<const float*>(ref), n, acc);
            unsigned int h[3];
            CUDA_SAFE_CALL(cudaMemcpy(h, acc, sizeof(h), cudaMemcpyDeviceToHost));
            float max_abs_diff, max_entry, max_rel;
            memcpy(&max_abs_diff, &h[0], 4);
            memcpy(&max_entry, &h[1], 4);
            memcpy(&max_rel, &h[2], 4);
            printf("[mas-inv-check] clusters=%d floats=%zu max|sweep-GJ|=%.3e max|entry|=%.3e "
                   "max rel (entries > 1e-3 max)=%.3e\n",
                   nmat, n, max_abs_diff, max_entry, max_rel);
            CUDA_SAFE_CALL(cudaFree(ref));
            CUDA_SAFE_CALL(cudaFree(acc));
        }
    }

    //cudaEventRecord(end1);

    //CUDA_SAFE_CALL(cudaDeviceSynchronize());

    //float time0, time1, time2, time3, time4;
    //cudaEventElapsedTime(&time0, start, end0);
    //cudaEventElapsedTime(&time1, end0, end1);
    ////cudaEventElapsedTime(&time2, end1, end2);

    //printf("\n\ntime0 = %f,  time1 = %f\n\n", time0, time1);

    //(cudaEventDestroy(start));
    //(cudaEventDestroy(end0));
    //(cudaEventDestroy(end1));
    //(cudaEventDestroy(end2));
}


void MASPreconditioner::BuildMultiLevelR(const double3* R, bool direct_mR)
{


#ifdef GROUP
    int number = totalMapNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    __buildMultiLevelR_optimized_new<<<numBlocks, blockSize>>>(
        R, d_multiLevelR, d_goingNext, d_prefixOriginal, d_fineConnectMask, d_partId_map_real, levelnum, number, direct_mR);

#else
    int number = totalNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
    __buildMultiLevelR_optimized<<<numBlocks, blockSize>>>(
        R, d_multiLevelR, d_goingNext, d_fineConnectMask, levelnum, number);
#endif
}

void MASPreconditioner::SchwarzLocalXSym()
{
    //int matNum    = totalNumberClusters / BANKSIZE;
    int number    = totalNumberClusters * BANKSIZE * 3;
    if(number < 1)
        return;
    int blockSize = BANKSIZE * BANKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;

    //_schwarzLocalXSym1<<<numBlocks, blockSize>>>(d_MatMas, d_multiLevelR, d_multiLevelZ, number);
    _schwarzLocalXSym3<<<numBlocks, blockSize>>>(
        d_precondMatMas, d_multiLevelR, d_multiLevelZ, number);
}

void MASPreconditioner::SchwarzLocalXSym_block3()
{
    //int matNum    = totalNumberClusters / BANKSIZE;
    int number = totalNumberClusters * BANKSIZE;
    if(number < 1)
        return;
    int blockSize = BANKSIZE * BANKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;

    //_schwarzLocalXSym1<<<numBlocks, blockSize>>>(d_MatMas, d_multiLevelR, d_multiLevelZ, number);
    _schwarzLocalXSym6<<<numBlocks, blockSize>>>(
        d_precondMatMas, d_multiLevelR, d_multiLevelZ, number);
}

void MASPreconditioner::SchwarzLocalXSym_sym()
{
    int matNum    = totalNumberClusters / BANKSIZE;
    int number = matNum * (1 + BANKSIZE) * BANKSIZE / 2;
    if(number < 1)
        return;
    int blockSize = BANKSIZE * BANKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;

    //_schwarzLocalXSym1<<<numBlocks, blockSize>>>(d_MatMas, d_multiLevelR, d_multiLevelZ, number);
    _schwarzLocalXSym9<<<numBlocks, blockSize>>>(
        d_precondMatMas, d_multiLevelR, d_multiLevelZ, number);
}

void MASPreconditioner::CollectFinalZ(double3* Z)
{
    int number = totalNodes;
    if(number < 1)
        return;
    int blockSize = DEFAULT_BLOCKSIZE;
    int numBlocks = (number + blockSize - 1) / blockSize;
#ifdef GROUP
    __collectFinalZ_new<<<numBlocks, blockSize>>>(
        Z, d_multiLevelZ, d_coarseTable, d_real_map_partId, levelnum, number);
#else
    __collectFinalZ<<<numBlocks, blockSize>>>(Z, d_multiLevelZ, d_coarseTable, levelnum, number);
#endif

}



void MASPreconditioner::setPreconditioner_bcoo(Eigen::Matrix3d* triplet_values,
                                               int*             row_ids,
                                               int*             col_ids,
                                               uint32_t*        indices,
                                               int              offset,
                                               int              triplet_num,
                                               int              cpNum)
{
    if(totalNodes < 1)
        return;
    if(use_static_topo() && m_static_topo_built)
    {
        m_reorder_stream = nullptr;
    }
    else if(m_reorder_stream != nullptr)
    {
        // ReorderRealtime + AggregationKernel already ran on m_reorder_stream concurrently
        // with GlobalLinearSystem::convert_new() and were joined onto cudaStreamPerThread.
        m_reorder_stream    = nullptr;
        h_clevelSize        = _mas_read_levelsize_pinned(d_levelSize + levelnum);
        totalNumberClusters = h_clevelSize.y;
        if(use_static_topo())
            m_static_topo_built = true;
    }
    else
    {
        CUDA_SAFE_CALL(cudaMemcpyAsync(d_neighborList,
                                       d_neighborListInit,
                                       neighborListSize * sizeof(unsigned int),
                                       cudaMemcpyDeviceToDevice));
        //CUDA_SAFE_CALL(cudaMemcpy(ipc.pcg_data.MP.d_neighborStart, tetMesh.neighborStart.data(), ipc.vertexNum * sizeof(unsigned int), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpyAsync(d_neighborNum,
                                       d_neighborNumInit,
                                       totalNodes * sizeof(unsigned int),
                                       cudaMemcpyDeviceToDevice));

        const int reorder_cp = use_static_topo() ? 0 : cpNum;
        ReorderRealtime(reorder_cp);
        if(use_static_topo())
            m_static_topo_built = true;
    }

    // [audit lens-A fix] the per-frame cluster count (real contact
    // connectivity) can exceed the init-time zero-contact allocation of the
    // output-layer buffers — grow them BEFORE the memsets/deposits below.
    ensureOutputClusterCapacity(totalNumberClusters);

    //CUDA_SAFE_CALL(cudaDeviceSynchronize());

#ifdef SYME

    CUDA_SAFE_CALL(cudaMemsetAsync(
        d_inverseMatMas, 0, totalNumberClusters / BANKSIZE * sizeof(__GEIGEN__::MasMatrixSymT)));
#else
    CUDA_SAFE_CALL(cudaMemsetAsync(
        d_MatMas, 0, totalNumberClusters / BANKSIZE * sizeof(__GEIGEN__::MasMatrixT)));
#endif
    PrepareHessian_bcoo(triplet_values, row_ids, col_ids, indices, offset, triplet_num);

    // [debug] STIFF_MAS_DUMP=<dir>: dump the FIRST assembly's raw bcoo triplet
    // input + per-bank cluster prefix, enabling a FULL external CPU oracle
    // that independently rebuilds fine writes, the kernel-1 cross-bank ladder
    // and the kernel-2 intra-bank aggregation (see examples/test_mas_oracle.py).
    {
        static int  _tdumped = 0;
        const char* _dd      = getenv("STIFF_MAS_DUMP");
        if(_dd && !_tdumped)
        {
            _tdumped = 1;
            cudaDeviceSynchronize();
            auto wr = [&](const char* name, const void* dev, size_t bytes)
            {
                std::vector<char> h(bytes);
                cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost);
                char p[768];
                snprintf(p, sizeof(p), "%s/%s.bin", _dd, name);
                FILE* f = fopen(p, "wb");
                if(f) { fwrite(h.data(), 1, bytes, f); fclose(f); }
            };
            wr("mas_trip_rows", row_ids, (size_t)(offset + triplet_num) * sizeof(int));
            wr("mas_trip_cols", col_ids, (size_t)(offset + triplet_num) * sizeof(int));
            wr("mas_trip_vals", triplet_values,
               (size_t)(offset + triplet_num) * sizeof(Eigen::Matrix3d));
            if(indices) wr("mas_trip_idx", indices, (size_t)triplet_num * sizeof(uint32_t));
            wr("mas_prefix0", d_prefixOriginal,
               (size_t)(totalMapNodes / BANKSIZE) * sizeof(int));
            printf("[mas-dump] wrote triplets (offset=%d num=%d banks=%d)\n",
                   offset, triplet_num, totalMapNodes / BANKSIZE);
        }
    }

    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
}

__global__ void _prepareHessian_bcoo_fine_dev_k(const Eigen::Matrix3d* __restrict__ triplet_values,
                                                const int* __restrict__             row_ids,
                                                const int* __restrict__             col_ids,
                                                const int* __restrict__             d_start,
                                                const int* __restrict__             d_end,
                                                int                                 offset,
                                                int                                 total_nodes,
                                                int                                 levelNum,
                                                const int* __restrict__             _goingNext,
                                                const int* __restrict__             _real_map_partId,
                                                __GEIGEN__::MasMatrixSymT*          _invMatrix)
{
    const int start_idx = d_start ? (*d_start) : 0;
    const int end_idx   = *d_end;
    const int stride    = gridDim.x * blockDim.x;
    for(int index = start_idx + blockIdx.x * blockDim.x + threadIdx.x; index < end_idx; index += stride)
    {
        const int vertRid_real = row_ids[index] - offset;
        const int vertCid_real = col_ids[index] - offset;
        if(vertRid_real < 0 || vertCid_real < 0 || vertRid_real >= total_nodes || vertCid_real >= total_nodes)
            continue;
        const Eigen::Matrix3d H = triplet_values[index];
        int vertCid = _real_map_partId[vertCid_real];
        int vertRid = _real_map_partId[vertRid_real];
        int cPid    = vertCid / BANKSIZE;

        if(vertCid / BANKSIZE == vertRid / BANKSIZE)
        {
            if(vertCid >= vertRid)
            {
                const int bvRid = vertRid % BANKSIZE;
                const int bvCid = vertCid % BANKSIZE;
                const int slot  = BANKSIZE * bvRid - bvRid * (bvRid + 1) / 2 + bvCid;
                _invMatrix[cPid].M[slot] = H;
            }
            else
            {
                const int bvRid = vertRid % BANKSIZE;
                const int bvCid = vertCid % BANKSIZE;
                const int slot  = BANKSIZE * bvCid - bvCid * (bvCid + 1) / 2 + bvRid;
                _invMatrix[cPid].M[slot] = H.transpose();
            }
        }
        else
        {
            int level = 0;
            while(level < levelNum - 1)
            {
                level++;
                if(level == 1)
                {
                    vertCid = _goingNext[vertCid_real];
                    vertRid = _goingNext[vertRid_real];
                }
                else
                {
                    vertCid = _goingNext[vertCid];
                    vertRid = _goingNext[vertRid];
                }
                cPid = vertCid / BANKSIZE;
                if(vertCid / BANKSIZE == vertRid / BANKSIZE)
                {
                    if(vertCid >= vertRid)
                    {
                        const int bvRid = vertRid % BANKSIZE;
                        const int bvCid = vertCid % BANKSIZE;
                        const int slot  = BANKSIZE * bvRid - bvRid * (bvRid + 1) / 2 + bvCid;
#pragma unroll
                        for(int i = 0; i < 3; i++)
                        {
#pragma unroll
                            for(int j = 0; j < 3; j++)
                            {
                                const double v = (vertCid == vertRid) ? (H(i, j) + H(j, i)) : H(i, j);
                                atomicAdd(&_invMatrix[cPid].M[slot](i, j), v);
                            }
                        }
                    }
                    else
                    {
                        const int bvRid = vertRid % BANKSIZE;
                        const int bvCid = vertCid % BANKSIZE;
                        const int slot  = BANKSIZE * bvCid - bvCid * (bvCid + 1) / 2 + bvRid;
#pragma unroll
                        for(int i = 0; i < 3; i++)
                        {
#pragma unroll
                            for(int j = 0; j < 3; j++)
                            {
                                atomicAdd(&_invMatrix[cPid].M[slot](i, j), H(j, i));
                            }
                        }
                    }
                }
            }
        }
    }
}

__global__ void _prepareHessian_bcoo_coarse_direct_k(int                        tripletNum,
                                                     int                        levelNum,
                                                     const int* __restrict__    _goingNext,
                                                     const int* __restrict__    _partId_map_real,
                                                     const int* __restrict__    _prefix0,
                                                     __GEIGEN__::MasMatrixSymT* _invMatrix)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= tripletNum)
        return;

    constexpr int HSIZE = (BANKSIZE * BANKSIZE);
    const int Hid   = idx / HSIZE;
    const int LMRid = (idx % HSIZE) / BANKSIZE;
    const int LMCid = (idx % HSIZE) % BANKSIZE;
    const int MRid  = Hid * BANKSIZE + LMRid;
    const int MCid  = Hid * BANKSIZE + LMCid;

    int            rdx = _partId_map_real[MRid];
    int            cdx = _partId_map_real[MCid];
    __shared__ int prefix;
    if(threadIdx.x == 0)
        prefix = _prefix0[Hid];
    __syncthreads();

    Eigen::Matrix3d mat3;
    if(LMCid >= LMRid)
    {
        const int slot = BANKSIZE * LMRid - LMRid * (LMRid + 1) / 2 + LMCid;
        mat3           = _invMatrix[Hid].M[slot];
    }
    else
    {
        const int slot = BANKSIZE * LMCid - LMCid * (LMCid + 1) / 2 + LMRid;
        mat3           = _invMatrix[Hid].M[slot].transpose();
    }

    const bool validPair = (rdx >= 0) && (cdx >= 0);
    if(prefix == 1)
    {
        Eigen::Matrix3d mat3_c;
        if(validPair)
            mat3_c = mat3;
        else
            mat3_c.setZero();
        for(int iter = 1; iter < 32; iter <<= 1)
        {
#pragma unroll
            for(int i = 0; i < 3; i++)
#pragma unroll
                for(int j = 0; j < 3; j++)
                    mat3_c(i, j) += __shfl_down_sync(0xffffffffu, mat3_c(i, j), iter);
        }
        const unsigned validMsk = __ballot_sync(0xffffffffu, validPair);
        const int      leadLane = validMsk ? (__ffs(validMsk) - 1) : 0;
        const int      leadRdx  = __shfl_sync(0xffffffffu, rdx, leadLane);
        if((threadIdx.x & 0x1f) == 0 && validMsk)
        {
            int level  = 0;
            int nextId = leadRdx;
            while(level < levelNum - 1)
            {
                level++;
                nextId          = _goingNext[nextId];
                const int cPid  = nextId / BANKSIZE;
                const int bvRid = nextId % BANKSIZE;
                const int slot  = BANKSIZE * bvRid - bvRid * (bvRid + 1) / 2 + bvRid;
#pragma unroll
                for(int i = 0; i < 3; i++)
#pragma unroll
                    for(int j = 0; j < 3; j++)
                        atomicAdd(&_invMatrix[cPid].M[slot](i, j), mat3_c(i, j));
            }
        }
    }
    else if(validPair)
    {
        int level = 0;
        while(level < levelNum - 1)
        {
            level++;
            rdx             = _goingNext[rdx];
            cdx             = _goingNext[cdx];
            const int cPid  = cdx / BANKSIZE;
            if(rdx / BANKSIZE == cdx / BANKSIZE && cdx >= rdx)
            {
                const int bvRid = rdx % BANKSIZE;
                const int bvCid = cdx % BANKSIZE;
                const int slot  = BANKSIZE * bvRid - bvRid * (bvRid + 1) / 2 + bvCid;
#pragma unroll
                for(int i = 0; i < 3; i++)
#pragma unroll
                    for(int j = 0; j < 3; j++)
                        atomicAdd(&_invMatrix[cPid].M[slot](i, j), mat3(i, j));
            }
        }
    }
}

void MASPreconditioner::setPreconditioner_bcoo_dev(Eigen::Matrix3d* triplet_values,
                                                   int*             row_ids,
                                                   int*             col_ids,
                                                   const int*       d_start,
                                                   const int*       d_end,
                                                   int              offset,
                                                   int              max_triplets,
                                                   int              cpNum)
{
    if(totalNodes < 1 || !d_end)
        return;
    if(use_static_topo() && m_static_topo_built)
    {
        m_reorder_stream = nullptr;
    }
    else if(m_reorder_stream != nullptr)
    {
        m_reorder_stream    = nullptr;
        h_clevelSize        = _mas_read_levelsize_pinned(d_levelSize + levelnum);
        totalNumberClusters = h_clevelSize.y;
        if(use_static_topo())
            m_static_topo_built = true;
    }
    else
    {
        CUDA_SAFE_CALL(cudaMemcpyAsync(d_neighborList,
                                       d_neighborListInit,
                                       neighborListSize * sizeof(unsigned int),
                                       cudaMemcpyDeviceToDevice));
        CUDA_SAFE_CALL(cudaMemcpyAsync(d_neighborNum,
                                       d_neighborNumInit,
                                       totalNodes * sizeof(unsigned int),
                                       cudaMemcpyDeviceToDevice));
        const int reorder_cp = use_static_topo() ? 0 : cpNum;
        ReorderRealtime(reorder_cp);
        if(use_static_topo())
            m_static_topo_built = true;
    }

    ensureOutputClusterCapacity(totalNumberClusters);

    const int nmat = totalNumberClusters / BANKSIZE;
    if(nmat <= 0)
        return;

    const int fem_est = std::min(max_triplets, std::max(256, totalNodes * 8));
    const int need    = std::max(1, (fem_est + 255) / 256);
    const int bucket  = (need <= 16) ? 16
                      : (need <= 64) ? 64
                      : (need <= 256) ? 256
                      : (need <= 512) ? 512
                      : (need <= 1024) ? 1024 : 2048;
    if(bucket > m_mas_prep_grid)
        m_mas_prep_grid = bucket;

    const int coarse_triplets = totalMapNodes * BANKSIZE;
    const int coarse_threads  = BANKSIZE * BANKSIZE;
    const int coarse_blocks   = (coarse_triplets + coarse_threads - 1) / coarse_threads;
    const int l0_mats         = totalMapNodes / BANKSIZE;
    const int seg_n           = (m_d_env_active && m_active_mask_ng > 1)
                              ? _mas_envSegN(l0_mats, m_numEnvs)
                              : 1;
    const int l0_wpe          = (seg_n > 1) ? (l0_mats / seg_n) : 0;

    auto emit_ops = [&](cudaStream_t st) {
        CUDA_SAFE_CALL(cudaMemsetAsync(
            d_inverseMatMas, 0, (size_t)nmat * sizeof(__GEIGEN__::MasMatrixSymT), st));
        _prepareHessian_bcoo_fine_dev_k<<<m_mas_prep_grid, 256, 0, st>>>(
            triplet_values, row_ids, col_ids, d_start, d_end, offset, totalNodes,
            levelnum, d_goingNext, d_real_map_partId, d_inverseMatMas);
        if(coarse_blocks > 0)
        {
            _prepareHessian_bcoo_coarse_direct_k<<<coarse_blocks, coarse_threads, 0, st>>>(
                coarse_triplets, levelnum, d_goingNext, d_partId_map_real, d_prefixOriginal, d_inverseMatMas);
        }
        _mas_inverse_sweep48<<<nmat, MAS_SWEEP_THREADS, 0, st>>>(
            d_precondMatMas, d_inverseMatMas, nmat,
            (seg_n > 1) ? m_d_env_active : nullptr, l0_mats, l0_wpe, seg_n);
    };

    static const bool s_no_mas_graph = [] {
        const char* e = getenv("STIFF_NO_MAS_ASM_GRAPH");
        return (e && e[0] && e[0] != '0')
            || getenv("STIFF_MAS_INV_GJ") != nullptr
            || getenv("STIFF_MAS_INV_CHECK") != nullptr;
    }();
    const bool can_graph = !s_no_mas_graph && use_static_topo() && m_static_topo_built && seg_n == 1;
    if(!can_graph)
    {
        emit_ops(cudaStreamPerThread);
        return;
    }

    MasAsmGraphKey key{};
    key.vals        = triplet_values;
    key.rows        = row_ids;
    key.cols        = col_ids;
    key.d_start     = d_start;
    key.d_end       = d_end;
    key.inv_mat     = d_inverseMatMas;
    key.precond_mat = d_precondMatMas;
    key.offset      = offset;
    key.total_nodes = totalNodes;
    key.total_map   = totalMapNodes;
    key.total_clust = totalNumberClusters;
    key.levelnum    = levelnum;
    key.prep_grid   = m_mas_prep_grid;

    if(!m_mas_asm_capture_stream)
        CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_mas_asm_capture_stream, cudaStreamNonBlocking));

    if(!m_mas_asm_graph_exec || !m_mas_asm_key_valid || !(key == m_mas_asm_key))
    {
        if(m_mas_asm_graph_exec)
        {
            CUDA_SAFE_CALL(cudaGraphExecDestroy(m_mas_asm_graph_exec));
            m_mas_asm_graph_exec = nullptr;
        }
        cudaGraph_t graph = nullptr;
        cudaError_t err   = cudaStreamBeginCapture(m_mas_asm_capture_stream, cudaStreamCaptureModeThreadLocal);
        if(err != cudaSuccess)
        {
            emit_ops(cudaStreamPerThread);
            return;
        }
        emit_ops(m_mas_asm_capture_stream);
        err = cudaStreamEndCapture(m_mas_asm_capture_stream, &graph);
        if(err != cudaSuccess || !graph)
        {
            if(graph) cudaGraphDestroy(graph);
            emit_ops(cudaStreamPerThread);
            return;
        }
        err = cudaGraphInstantiate(&m_mas_asm_graph_exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if(err != cudaSuccess || !m_mas_asm_graph_exec)
        {
            m_mas_asm_graph_exec = nullptr;
            emit_ops(cudaStreamPerThread);
            return;
        }
        m_mas_asm_key       = key;
        m_mas_asm_key_valid = true;
    }
    CUDA_SAFE_CALL(cudaGraphLaunch(m_mas_asm_graph_exec, cudaStreamPerThread));
}


static void _mas_ksum(const char* name, const void* dptr, size_t nbytes)
{
    if(!getenv("STIFF_KSUM") || !dptr || nbytes == 0) return;
    std::vector<uint64_t> h((nbytes + 7) / 8, 0);
    cudaMemcpy(h.data(), dptr, nbytes, cudaMemcpyDeviceToHost);
    uint64_t acc = 1469598103934665603ULL;
    for(uint64_t v : h) { acc ^= v; acc *= 1099511628211ULL; }
    printf("[masksum] %-14s %016llx\n", name, (unsigned long long)acc);
}

void MASPreconditioner::preconditioning(const double3* R,
                                        double3*       Z,
                                        double*        rz_partials,
                                        const int*     d2g,
                                        int            ng,
                                        bool           subtract_old)
{
    if(totalNodes < 1)
        return;
    if(getenv("STIFF_KSUM")) { cudaDeviceSynchronize();
        _mas_ksum("precondMat", d_precondMatMas,
                  (size_t)(totalNumberClusters / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixSymf)); }

    // Enable fused Schwarz + hierarchy gather by default (STIFF_MAS_FUSE=0 opts out).
    const char* fuseEnv = getenv("STIFF_MAS_FUSE");
    const bool  fuse = !fuseEnv || !fuseEnv[0] || fuseEnv[0] != '0';
    const size_t clusterCapacity = static_cast<size_t>(m_clusterCap)
                                   * static_cast<size_t>(levelnum);
    if(totalNumberClusters < 0
       || static_cast<size_t>(totalNumberClusters) > clusterCapacity
       || totalNumberClusters % BANKSIZE != 0)
        throw std::runtime_error(
            "[MAS] hierarchy exceeds m_clusterCap or is not bank aligned");

    static bool fuseValidated = false;
    static int  dumped        = 0;
    const char* dumpDir       = getenv("STIFF_MAS_DUMP");
    const bool  dumpThisCall  = dumpDir && !dumped;
    const bool  validateFuse  = fuse && !fuseValidated
                               && getenv("STIFF_MAS_FUSE_VALIDATE");
    const bool s_mas_strict =
        getenv("STIFF_SPMV_DET") != nullptr
        || getenv("STIFF_DIAG_BINNED_GRAD") != nullptr
        || getenv("STIFF_NO_MAS_DIRECT") != nullptr;

    // Fast non-binned direct path: zeroes only coarse float3 mR (12B/cluster instead of
    // 96B/cluster d_mRbin + 96B/cluster d_mZbin), writes float3 mZ directly without atomics,
    // and optionally accumulates R . Z warp-reduced partials inside __collectFinalZ_new.
    if(fuse && !s_mas_strict && !validateFuse && !dumpThisCall)
    {
        if(totalNumberClusters > totalMapNodes)
        {
            CUDA_SAFE_CALL(cudaMemsetAsync(
                d_multiLevelR + totalMapNodes,
                0,
                (size_t)(totalNumberClusters - totalMapNodes) * sizeof(Eigen::Vector3f),
                0));
        }
        BuildMultiLevelR(R, /*direct_mR=*/true);
        const int matrixCount = totalNumberClusters / BANKSIZE;
        if(matrixCount > 0)
            _schwarzLocalXSym6_direct8<<<matrixCount * 2, 128>>>(
                d_precondMatMas,
                d_multiLevelR,
                d_multiLevelZ,
                totalNumberClusters,
                clusterCapacity);
        const int blocks = (totalNodes + DEFAULT_BLOCKSIZE - 1) / DEFAULT_BLOCKSIZE;
        __collectFinalZ_new<<<blocks, DEFAULT_BLOCKSIZE>>>(
            Z,
            d_multiLevelZ,
            d_coarseTable,
            d_real_map_partId,
            levelnum,
            totalNodes,
            rz_partials ? R : nullptr,
            rz_partials,
            d2g,
            ng,
            subtract_old);
        return;
    }

    // [MAS graph-capture] all Async on the PTDS stream: the sync cudaMemset /
    // cudaMemcpyToSymbol variants broke PCG-graph capture (symbols now bound
    // once at alloc in the MAS malloc routine).
    if(!fuse)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(
            d_multiLevelR + totalMapNodes,
            0,
            (totalNumberClusters - totalMapNodes) * sizeof(Eigen::Vector3f),
            0));
        CUDA_SAFE_CALL(cudaMemsetAsync(
            d_multiLevelZ,
            0,
            totalNumberClusters * sizeof(Precision_T3),
            0));
    }

    // [4.3] zero the binned accumulators. mR: only the COARSE
    // slots accumulate (fine [0,totalMapNodes) is set directly in __buildMultiLevelR); mZ: all.
    CUDA_SAFE_CALL(cudaMemsetAsync(d_mRbin + (size_t)totalMapNodes * 3 * BINNED_K, 0,
                              (size_t)(totalNumberClusters - totalMapNodes) * 3 * BINNED_K
                                  * sizeof(double), 0));
    CUDA_SAFE_CALL(cudaMemsetAsync(d_mZbin, 0,
                              (size_t)totalNumberClusters * 3 * BINNED_K * sizeof(double), 0));

    BuildMultiLevelR(R);

    auto runLegacyPath = [&]()
    {
        int n = totalNumberClusters - totalMapNodes;
        if(n > 0)
            _mas_comb_mR<<<(n + 255) / 256, 256>>>(d_multiLevelR, d_mRbin, totalMapNodes,
                                                   totalNumberClusters);
        SchwarzLocalXSym_block3();
        n = totalNumberClusters;
        if(n > 0)
            _mas_comb_mZ<<<(n + 255) / 256, 256>>>(d_multiLevelZ, d_mZbin, n);
        CollectFinalZ(Z);
    };

    if(fuse)
    {
        const int matrixCount = totalNumberClusters / BANKSIZE;
        if(matrixCount > 0)
            _schwarzLocalXSym6_fused8<<<matrixCount * 2, 128>>>(
                d_precondMatMas,
                d_multiLevelR,
                d_mRbin,
                d_mZbin,
                totalMapNodes,
                totalNumberClusters,
                clusterCapacity);

        const int blocks = (totalNodes + DEFAULT_BLOCKSIZE - 1) / DEFAULT_BLOCKSIZE;
        __collectFinalZ_binned_new<<<blocks, DEFAULT_BLOCKSIZE>>>(
            Z,
            d_mZbin,
            d_coarseTable,
            d_real_map_partId,
            levelnum,
            totalNodes,
            totalNumberClusters,
            clusterCapacity);

        std::vector<double3> fusedOut;
        if(validateFuse)
        {
            fusedOut.resize(totalNodes);
            CUDA_SAFE_CALL(cudaMemcpy(fusedOut.data(),
                                      Z,
                                      totalNodes * sizeof(double3),
                                      cudaMemcpyDeviceToHost));
        }

        // The fused path intentionally does not materialize mlR/mlZ. Replay
        // the legacy chain for the one-shot equivalence oracle, and also for
        // the first MAS dump so that its documented diagnostic buffers remain
        // complete. Both modes are excluded from PCG graph capture.
        if(validateFuse || dumpThisCall)
        {
            CUDA_SAFE_CALL(cudaMemsetAsync(
                d_multiLevelZ,
                0,
                totalNumberClusters * sizeof(Precision_T3),
                0));
            CUDA_SAFE_CALL(cudaMemsetAsync(
                d_mZbin,
                0,
                (size_t)totalNumberClusters * 3 * BINNED_K * sizeof(double),
                0));
            runLegacyPath();
        }

        if(validateFuse)
        {
            std::vector<double3> legacyOut(totalNodes);
            CUDA_SAFE_CALL(cudaMemcpy(legacyOut.data(),
                                      Z,
                                      totalNodes * sizeof(double3),
                                      cudaMemcpyDeviceToHost));

            size_t mismatches = 0;
            double maxAbs     = 0.0;
            for(int i = 0; i < totalNodes; ++i)
            {
                if(std::memcmp(&fusedOut[i], &legacyOut[i], sizeof(double3)) != 0)
                    ++mismatches;
                maxAbs = std::max(maxAbs, std::fabs(fusedOut[i].x - legacyOut[i].x));
                maxAbs = std::max(maxAbs, std::fabs(fusedOut[i].y - legacyOut[i].y));
                maxAbs = std::max(maxAbs, std::fabs(fusedOut[i].z - legacyOut[i].z));
            }
            printf("[mas-fuse-validate] nodes=%d mismatches=%zu max_abs=%.3e\n",
                   totalNodes,
                   mismatches,
                   maxAbs);
            if(mismatches != 0)
                throw std::runtime_error(
                    "[MAS] fused Schwarz/collect differs from legacy path");
            fuseValidated = true;
        }
    }
    else
    {
        runLegacyPath();
    }

    // [debug] STIFF_MAS_DUMP=<dir>: dump the FIRST preconditioning call's input R,
    // multilevel R/Z buffers and output Z as raw binaries (batch-drift bisection).
    {
        if(dumpThisCall)
        {
            dumped = 1;
            cudaDeviceSynchronize();
            auto wr = [&](const char* name, const void* dev, size_t bytes)
            {
                std::vector<char> h(bytes);
                cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost);
                char p[768];
                snprintf(p, sizeof(p), "%s/%s.bin", dumpDir, name);
                FILE* f = fopen(p, "wb");
                if(f) { fwrite(h.data(), 1, bytes, f); fclose(f); }
            };
            wr("mas_R",   R,             (size_t)totalNodes * sizeof(double3));
            wr("mas_mlR", d_multiLevelR, (size_t)totalNumberClusters * sizeof(Eigen::Vector3f));
            wr("mas_mlZ", d_multiLevelZ, (size_t)totalNumberClusters * sizeof(Precision_T3));
            wr("mas_Z",   Z,             (size_t)totalNodes * sizeof(double3));
            wr("mas_pmat", d_precondMatMas,
               (size_t)(totalNumberClusters / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixSymf));
#ifdef SYME
            wr("mas_imat", d_inverseMatMas,
               (size_t)(totalNumberClusters / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixSymT));
#endif
            // topology for external (CPU) multi-level oracles
            wr("mas_goingNext", d_goingNext,
               (size_t)totalNumberClusters * sizeof(unsigned int));
            wr("mas_map", d_partId_map_real, (size_t)totalMapNodes * sizeof(int));
            wr("mas_levelSize", d_levelSize, (size_t)(levelnum + 1) * sizeof(int2));
            printf("[mas-dump] wrote R/mlR/mlZ/Z to %s (nodes=%d clusters=%d mapNodes=%d levels=%d)\n",
                   dumpDir, totalNodes, totalNumberClusters, totalMapNodes, levelnum);
        }
    }
    //cudaEventRecord(end2);

    //CUDA_SAFE_CALL(cudaDeviceSynchronize());

    //float time0, time1, time2, time3, time4;
    //cudaEventElapsedTime(&time0, start, end0);
    //cudaEventElapsedTime(&time1, end0, end1);
    //cudaEventElapsedTime(&time2, end1, end2);

    //printf("\n\npreconditioning  time0 = %f,  time1 = %f,  time1 = %f\n\n", time0, time1, time2);

    //(cudaEventDestroy(start));
    //(cudaEventDestroy(end0));
    //(cudaEventDestroy(end1));
    //(cudaEventDestroy(end2));
}

void MASPreconditioner::initPreconditioner_Neighbor(int vertNum,
                                                    int mCollision_node_offset,
                                                    int totalNeighborNum,
                                                    int4* m_collisonPairs,
                                                    int   partMapSize)
{
    //bankSize = 32;
    if(vertNum < 1)
    {
        totalNodes = 0;
        return;
    }
    int maxNodes = partMapSize > vertNum ? partMapSize : vertNum;
    // [per-env MAS] Hierarchy DEPTH from the per-env node count whenever env
    // segmentation will be active (same predicate as the aggregation,
    // _mas_envSegN). A depth computed from the GLOBAL count grows with batch
    // size N (e.g. 16 verts/env: N=2 -> 2 levels, N=8 -> 3 levels), so the
    // same physical env gets a different preconditioner in different batch
    // sizes -> PCG converges along a different path -> ~1e-9 batch drift.
    // m_numEnvs must therefore be set BEFORE this call (see sim_engine.cu).
    {
        const int warpNumL0 = (maxNodes + BANKSIZE - 1) / BANKSIZE;
        const int segN      = _mas_envSegN(warpNumL0, m_numEnvs);
        computeNumLevels(segN > 1 ? maxNodes / segN : maxNodes);
    }
    totalMapNodes         = partMapSize;
    collision_node_Offset = mCollision_node_offset;
    _collisonPairs        = m_collisonPairs;
    totalNodes            = vertNum;
    m_static_topo_built   = false;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_denseLevel, vertNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_real_map_partId, vertNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_coarseTable, vertNum * sizeof(__GEIGEN__::itable)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_coarseSpaceTables,
                              vertNum * levelnum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_levelSize, (levelnum + 1) * sizeof(int2)));
    // [per-env MAS] cluster-space arrays must hold PADDED per-level cluster
    // counts, which can exceed vertNum on small scenes (see m_clusterCap doc).
    m_clusterCap = maxNodes + (std::max(1, m_numEnvs) + 1) * BANKSIZE;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_goingNext,
                              (size_t)m_clusterCap * levelnum * sizeof(unsigned int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_prefixOriginal, vertNum * sizeof(unsigned int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_nextPrefix, m_clusterCap * sizeof(unsigned int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_nextPrefixSum, m_clusterCap * sizeof(unsigned int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_prefixSumOriginal, vertNum * sizeof(unsigned int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_fineConnectMask, vertNum * sizeof(unsigned int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_nextConnectMask, m_clusterCap * sizeof(unsigned int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_neighborList, totalNeighborNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_neighborStart, vertNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_neighborStartTemp, vertNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_neighborNum, vertNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_neighborListInit, totalNeighborNum * sizeof(int)));
    //CUDA_SAFE_CALL(cudaMalloc((void**)&d_neighborStart, vertNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_neighborNumInit, vertNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_partId_map_real, partMapSize * sizeof(int)));
    // [per-env MAS] small device scratch for the env-segmented prefix (fixed max #envs = 4096).
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_envBase,  4096 * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_envStart, 4096 * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_padTot,   sizeof(int)));
}

void MASPreconditioner::initPreconditioner_Matrix()
{
    if(totalNodes < 1)
        return;
    CUDA_SAFE_CALL(cudaMemcpy(d_neighborList,
                              d_neighborListInit,
                              neighborListSize * sizeof(unsigned int),
                              cudaMemcpyDeviceToDevice));
    //CUDA_SAFE_CALL(cudaMemcpy(ipc.pcg_data.MP.d_neighborStart, tetMesh.neighborStart.data(), ipc.vertexNum * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(d_neighborNum,
                              d_neighborNumInit,
                              totalNodes * sizeof(unsigned int),
                              cudaMemcpyDeviceToDevice));

    int totalCluster = ReorderRealtime(0) * 1.05;
#ifdef SYME
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_inverseMatMas,
                              totalCluster / BANKSIZE * sizeof(__GEIGEN__::MasMatrixSymT)));
#else
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_MatMas,
                              totalCluster / BANKSIZE * sizeof(__GEIGEN__::MasMatrixT)));
#endif

    CUDA_SAFE_CALL(cudaMalloc((void**)&d_precondMatMas,
                              totalCluster / BANKSIZE * sizeof(__GEIGEN__::MasMatrixSymf)));
    CUDA_SAFE_CALL(cudaMemset(d_precondMatMas, 0,
                              (size_t)(totalCluster / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixSymf)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_multiLevelR, totalCluster * sizeof(Eigen::Vector3f)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_multiLevelZ, totalCluster * sizeof(Precision_T3)));
    // [4.3] binned reproducible-FP accumulators (double, K bins per scalar) for MAS determinism
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_mRbin, (size_t)3 * totalCluster * BINNED_K * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_mZbin, (size_t)3 * totalCluster * BINNED_K * sizeof(double)));
    // [MAS graph-capture] bind the binned-accumulator device symbols ONCE here —
    // the per-call cudaMemcpyToSymbol in preconditioning() was a synchronous API
    // call inside the PCG-graph capture region (cudaErrorStreamCaptureUnsupported).
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_mRbin, &d_mRbin, sizeof(double*)));
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_mZbin, &d_mZbin, sizeof(double*)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_matbin,
                              (size_t)(totalCluster / BANKSIZE) * MAS_NB * 9 * BINNED_K
                                  * sizeof(double)));
    m_outputClusterCap = totalCluster;   // [audit lens-A fix] remember the TRUE size
}

// [audit lens-A fix] Grow the OUTPUT-layer buffer group when the per-frame
// cluster count exceeds the init-time allocation. The init sizing used the
// ZERO-contact hierarchy (*1.05) and was never stored; per-frame counts from
// real contact connectivity can exceed it, and the only assertion checked
// m_clusterCap*levelnum — the capacity of a DIFFERENT scratch group — so the
// overflow was silent OOB. All these buffers are fully rewritten every
// setPreconditioner/PrepareHessian, so a DISCARDING grow is legal; the binned
// device symbols must be re-bound after the realloc (they cache raw pointers).
void MASPreconditioner::ensureOutputClusterCapacity(int need)
{
    if(need <= m_outputClusterCap)
        return;
    int newCap = need + need / 16 + BANKSIZE;             // ~6% headroom
    newCap     = ((newCap + BANKSIZE - 1) / BANKSIZE) * BANKSIZE;
    printf("[MAS][grow] output cluster buffers: %d -> %d (frame cluster count %d "
           "exceeded the init-time allocation)\n",
           m_outputClusterCap, newCap, need);
#ifdef SYME
    CUDA_SAFE_CALL(cudaFree(d_inverseMatMas));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_inverseMatMas,
                              (size_t)(newCap / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixSymT)));
#else
    CUDA_SAFE_CALL(cudaFree(d_MatMas));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_MatMas,
                              (size_t)(newCap / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixT)));
#endif
    CUDA_SAFE_CALL(cudaFree(d_precondMatMas));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_precondMatMas,
                              (size_t)(newCap / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixSymf)));
    CUDA_SAFE_CALL(cudaMemsetAsync(d_precondMatMas, 0,
                              (size_t)(newCap / BANKSIZE) * sizeof(__GEIGEN__::MasMatrixSymf), 0));
    CUDA_SAFE_CALL(cudaFree(d_multiLevelR));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_multiLevelR, (size_t)newCap * sizeof(Eigen::Vector3f)));
    CUDA_SAFE_CALL(cudaFree(d_multiLevelZ));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_multiLevelZ, (size_t)newCap * sizeof(Precision_T3)));
    CUDA_SAFE_CALL(cudaFree(d_mRbin));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_mRbin,
                              (size_t)3 * newCap * BINNED_K * sizeof(double)));
    CUDA_SAFE_CALL(cudaFree(d_mZbin));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_mZbin,
                              (size_t)3 * newCap * BINNED_K * sizeof(double)));
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_mRbin, &d_mRbin, sizeof(double*)));
    CUDA_SAFE_CALL(gipc_to_symbol_cached(g_mZbin, &d_mZbin, sizeof(double*)));
    CUDA_SAFE_CALL(cudaFree(d_matbin));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_matbin,
                              (size_t)(newCap / BANKSIZE) * MAS_NB * 9 * BINNED_K
                                  * sizeof(double)));
    if(m_mas_asm_graph_exec)
    {
        CUDA_SAFE_CALL(cudaGraphExecDestroy(m_mas_asm_graph_exec));
        m_mas_asm_graph_exec = nullptr;
    }
    m_mas_asm_key_valid = false;
    m_outputClusterCap = newCap;
}

void MASPreconditioner::FreeMAS()
{
    if(m_mas_asm_graph_exec)
    {
        CUDA_SAFE_CALL(cudaGraphExecDestroy(m_mas_asm_graph_exec));
        m_mas_asm_graph_exec = nullptr;
    }
    if(m_mas_asm_capture_stream)
    {
        CUDA_SAFE_CALL(cudaStreamDestroy(m_mas_asm_capture_stream));
        m_mas_asm_capture_stream = nullptr;
    }
    m_mas_asm_key_valid = false;
    m_mas_prep_grid     = 0;
    if(totalNodes < 1)
        return;
    // [per-env MAS] env-segmentation scratch (allocated unconditionally in init)
    CUDA_SAFE_CALL(cudaFree(d_envBase));
    CUDA_SAFE_CALL(cudaFree(d_envStart));
    CUDA_SAFE_CALL(cudaFree(d_padTot));
    CUDA_SAFE_CALL(cudaFree(d_denseLevel));
    CUDA_SAFE_CALL(cudaFree(d_coarseSpaceTables));
    CUDA_SAFE_CALL(cudaFree(d_levelSize));
    CUDA_SAFE_CALL(cudaFree(d_goingNext));
    CUDA_SAFE_CALL(cudaFree(d_prefixOriginal));
    CUDA_SAFE_CALL(cudaFree(d_nextPrefix));
    CUDA_SAFE_CALL(cudaFree(d_nextPrefixSum));
    CUDA_SAFE_CALL(cudaFree(d_prefixSumOriginal));
    CUDA_SAFE_CALL(cudaFree(d_fineConnectMask));
    CUDA_SAFE_CALL(cudaFree(d_nextConnectMask));
    CUDA_SAFE_CALL(cudaFree(d_neighborList));
    CUDA_SAFE_CALL(cudaFree(d_neighborListInit));
    CUDA_SAFE_CALL(cudaFree(d_neighborStart));
    CUDA_SAFE_CALL(cudaFree(d_neighborStartTemp));
    CUDA_SAFE_CALL(cudaFree(d_neighborNum));
    CUDA_SAFE_CALL(cudaFree(d_neighborNumInit));
    CUDA_SAFE_CALL(cudaFree(d_partId_map_real));
    CUDA_SAFE_CALL(cudaFree(d_real_map_partId));
#ifdef SYME
    CUDA_SAFE_CALL(cudaFree(d_inverseMatMas));
#else
    CUDA_SAFE_CALL(cudaFree(d_MatMas));
#endif

    CUDA_SAFE_CALL(cudaFree(d_precondMatMas));
    CUDA_SAFE_CALL(cudaFree(d_multiLevelR));
    CUDA_SAFE_CALL(cudaFree(d_multiLevelZ));
    if(d_mRbin) CUDA_SAFE_CALL(cudaFree(d_mRbin));
    if(d_mZbin) CUDA_SAFE_CALL(cudaFree(d_mZbin));
    if(d_matbin) CUDA_SAFE_CALL(cudaFree(d_matbin));
}
