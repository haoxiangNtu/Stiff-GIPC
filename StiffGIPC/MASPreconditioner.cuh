//
// MASPreconditioner.cuh
// GIPC
//
// created by Kemeng Huang on 2022/12/01
// Copyright (c) 2024 Kemeng Huang. All rights reserved.
//
#pragma once

#include "device_fem_data.cuh"
#include "eigen_data.h"
#include <muda/ext/linear_system/bcoo_matrix_view.h>
#include "linear_system/linear_system/global_matrix.h"

class MASPreconditioner
{

    int totalNodes = 0;
    int totalMapNodes = 0;
    int levelnum;
    // [per-env MAS] capacity of the cluster-space scratch arrays
    // (d_nextConnectMask / d_nextPrefix / d_nextPrefixSum / d_goingNext-per-level).
    // Per-env padding can push a level's cluster count ABOVE vertNum on small
    // scenes (each env padded to a BANKSIZE multiple), so vertNum-sized arrays
    // overflow (caught by compute-sanitizer). Sized as
    // max(vertNum, partMapSize) + (m_numEnvs+1)*BANKSIZE.
    int m_clusterCap = 0;
    // [audit lens-A fix] TRUE allocation size of the OUTPUT-layer buffers
    // (d_multiLevelR/Z, d_mRbin/mZbin, d_matbin, d_precondMatMas,
    // d_inverseMatMas/d_MatMas). These were sized ONCE at init from the
    // zero-contact cluster count (*1.05) and the size was never stored — the
    // per-frame totalNumberClusters (real contact connectivity) was written
    // into them with the ONLY assertion checking m_clusterCap*levelnum, the
    // capacity of a DIFFERENT (much larger, per-level-padded) scratch group.
    int m_outputClusterCap = 0;
    void ensureOutputClusterCapacity(int need);
  public:
    int m_numEnvs = 1;   // [per-env MAS] #body-groups (envs); set at setup from tetMesh.body_groups
  private:
    int* d_envBase  = nullptr;   // [per-env MAS] device scratch: per-env aligned base offsets
    int* d_envStart = nullptr;   //   per-env pre-mutation scan start (avoids RAW hazard in _apply)
    int* d_padTot   = nullptr;   //   per-env-padded cluster total (written to d_levelSize on device)
    int collision_node_Offset;
    int totalNumberClusters;
    //int bankSize;
    int2  h_clevelSize;
    int4* _collisonPairs;

    int2*               d_levelSize;
    int*                d_coarseSpaceTables;
    int*                d_prefixOriginal;
    int*                d_prefixSumOriginal;
    int*                d_goingNext;
    int*                d_denseLevel;
    __GEIGEN__::itable* d_coarseTable;
    unsigned int*       d_fineConnectMask;
    unsigned int*       d_nextConnectMask;
    unsigned int*       d_nextPrefix;
    unsigned int*       d_nextPrefixSum;


    __GEIGEN__::MasMatrixT*    d_MatMas;
    __GEIGEN__::MasMatrixSymT* d_inverseMatMas;
    __GEIGEN__::MasMatrixSymf* d_precondMatMas;
    Eigen::Vector3f*              d_multiLevelR;
    Precision_T3*              d_multiLevelZ;
    double* d_mRbin  = nullptr;  // [4.3] binned d_multiLevelR coarse accumulation
    double* d_mZbin  = nullptr;  // [4.3] binned d_multiLevelZ Schwarz accumulation
    double* d_matbin = nullptr;  // [4.3] binned d_inverseMatMas coarse aggregation

  public:
    int           neighborListSize;
    unsigned int* d_neighborList;
    unsigned int* d_neighborStart;
    unsigned int* d_neighborStartTemp;
    unsigned int* d_neighborNum;
    unsigned int* d_neighborListInit;
    unsigned int* d_neighborNumInit;
    int*          d_partId_map_real;
    int*          d_real_map_partId;

  public:
    void initPreconditioner_Neighbor(int   vertNum,
                                     int   mCollision_node_offset,
                                     int   totalNeighborNum,
                                     int4* m_collisonPairs,
                                     int   partMapSize);
    void computeNumLevels(int vertNum);  // called in initPreconditioner_Neighbor

    void initPreconditioner_Matrix();


    int  ReorderRealtime(int cpNum);
    bool prepareReorderAsync(int cpNum, cudaStream_t stream);
    cudaStream_t m_reorder_stream    = nullptr;
    bool         m_static_topo_built = false;
    bool         use_static_topo() const;
    void BuildConnectMaskL0();           // called in ReorderRealtime
    void PreparePrefixSumL0();           // called in ReorderRealtime
    void BuildLevel1();                  // called in ReorderRealtime
    void BuildConnectMaskLx(int level);  // called in ReorderRealtime
    void NextLevelCluster(int level);    // called in ReorderRealtime
    void PrefixSumLx(int level);         // called in ReorderRealtime
    void ComputeNextLevel(int level);    // called in ReorderRealtime
    void AggregationKernel();            // called in ReorderRealtime
    void BuildCollisionConnection(unsigned int* connectionMsk,
                                  int*          coarseTableSpace,
                                  int           level,
                                  int cpNum);  // called in ReorderRealtime

    void setPreconditioner_bcoo(Eigen::Matrix3d* triplet_values,
                                int*             row_ids,
                                int*             col_ids,
                                uint32_t*        indices,
                                int              offset,
                                int              triplet_num,
                                int              cpNum);
    void setPreconditioner_bcoo_dev(Eigen::Matrix3d* triplet_values,
                                    int*             row_ids,
                                    int*             col_ids,
                                    const int*       d_start,
                                    const int*       d_end,
                                    int              offset,
                                    int              max_triplets,
                                    int              cpNum);
    void PrepareHessian_bcoo(Eigen::Matrix3d* triplet_values,
                             int*             row_ids,
                             int*             col_ids,
                             uint32_t*        indices,
                             int              offset,
                             int              triplet_number);

    struct MasAsmGraphKey
    {
        const void* vals         = nullptr;
        const void* rows         = nullptr;
        const void* cols         = nullptr;
        const void* d_start      = nullptr;
        const void* d_end        = nullptr;
        const void* inv_mat      = nullptr;
        const void* precond_mat  = nullptr;
        int         offset       = 0;
        int         total_nodes  = 0;
        int         total_map    = 0;
        int         total_clust  = 0;
        int         levelnum     = 0;
        int         prep_grid    = 0;
        bool operator==(const MasAsmGraphKey& o) const
        {
            return vals == o.vals && rows == o.rows && cols == o.cols
                && d_start == o.d_start && d_end == o.d_end
                && inv_mat == o.inv_mat && precond_mat == o.precond_mat
                && offset == o.offset && total_nodes == o.total_nodes
                && total_map == o.total_map && total_clust == o.total_clust
                && levelnum == o.levelnum && prep_grid == o.prep_grid;
        }
    };
    cudaStream_t    m_mas_asm_capture_stream = nullptr;
    cudaGraphExec_t m_mas_asm_graph_exec     = nullptr;
    MasAsmGraphKey  m_mas_asm_key{};
    bool            m_mas_asm_key_valid      = false;
    int             m_mas_prep_grid          = 0;

    void preconditioning(const double3* R,
                         double3*       Z,
                         double*        rz_partials  = nullptr,
                         const int*     d2g          = nullptr,
                         int            ng           = -1,
                         bool           subtract_old = false);
    void set_active_env_mask(const int* d_env_active, int num_envs)
    {
        m_d_env_active    = d_env_active;
        m_active_mask_ng  = num_envs;
    }
    const int* m_d_env_active   = nullptr;
    int        m_active_mask_ng = 0;
    void BuildMultiLevelR(const double3* R, bool direct_mR = false);  // called in preconditioning
    void SchwarzLocalXSym();                  // called in preconditioning
    void SchwarzLocalXSym_block3();                  // called in preconditioning
    void SchwarzLocalXSym_sym();           // called in preconditioning
    void CollectFinalZ(double3* Z);           // called in preconditioning

    uint64_t graph_hash() const
    {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix((uint64_t)totalNodes);
        mix((uint64_t)totalMapNodes);
        mix((uint64_t)totalNumberClusters);
        mix((uint64_t)m_clusterCap);
        mix((uint64_t)m_outputClusterCap);
        mix((uint64_t)levelnum);
        mix((uint64_t)(uintptr_t)d_precondMatMas);
        mix((uint64_t)(uintptr_t)d_multiLevelR);
        mix((uint64_t)(uintptr_t)d_multiLevelZ);
        mix((uint64_t)(uintptr_t)d_coarseTable);
        mix((uint64_t)(uintptr_t)d_real_map_partId);
        return h;
    }

    struct MASCoopPointers
    {
        int                             totalNodes          = 0;
        int                             totalMapNodes       = 0;
        int                             totalNumberClusters = 0;
        int                             clusterCap          = 0;
        int                             levelnum            = 0;
        const __GEIGEN__::MasMatrixSymf* precondMatMas      = nullptr;
        Eigen::Vector3f*                multiLevelR         = nullptr;
        Precision_T3*                   multiLevelZ         = nullptr;
        const int*                      goingNext           = nullptr;
        const int*                      prefixOriginal      = nullptr;
        const unsigned int*             fineConnectMask     = nullptr;
        const int*                      partId_map_real     = nullptr;
        const int*                      real_map_partId     = nullptr;
        const __GEIGEN__::itable*       coarseTable         = nullptr;
    };

    MASCoopPointers get_coop_pointers() const
    {
        MASCoopPointers p;
        p.totalNodes          = totalNodes;
        p.totalMapNodes       = totalMapNodes;
        p.totalNumberClusters = totalNumberClusters;
        p.clusterCap          = m_clusterCap;
        p.levelnum            = levelnum;
        p.precondMatMas       = d_precondMatMas;
        p.multiLevelR         = d_multiLevelR;
        p.multiLevelZ         = d_multiLevelZ;
        p.goingNext           = d_goingNext;
        p.prefixOriginal      = d_prefixOriginal;
        p.fineConnectMask     = d_fineConnectMask;
        p.partId_map_real     = d_partId_map_real;
        p.real_map_partId     = d_real_map_partId;
        p.coarseTable         = d_coarseTable;
        return p;
    }

    void FreeMAS();
};