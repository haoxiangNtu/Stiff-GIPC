//
// GIPC.cuh
// GIPC
//
// created by Kemeng Huang on 2022/12/01
// Copyright (c) 2024 Kemeng Huang. All rights reserved.
//

#pragma once
#ifndef _GIPC_H_
#define _GIPC_H_
#include <memory>
#include <unordered_map>
#include "mlbvh.cuh"
#include "device_fem_data.cuh"

#include "PCG_SOLVER.cuh"
#include <gipc/abd_fem_count_info.h>
namespace gipc_liquid { class LiquidSystem; }
namespace gipc
{
class ABDSimData;
class ABDSystem;
class GlobalLinearSystem;
}  // namespace gipc

class GIPC
{
  public:
    bool      animation      = false;
    double3*  _vertexes      = nullptr;
    double3*  _rest_vertexes = nullptr;
    // [multi-env determinism 4.1+4.2] per-vertex env offset (default 0). The BVH builds on
    // d_bvh_vertexes = _vertexes + d_env_offset (envs spatially separated → efficient
    // broad-phase), while narrow-phase/CCD/solve read local _vertexes (identical per env →
    // deterministic). Zero offset ⇒ d_bvh_vertexes == _vertexes ⇒ no behavior change.
    double3*  d_env_offset   = nullptr;
    double3*  d_bvh_vertexes = nullptr;
    bool      m_has_env_offset = false;
    // [multi-env P2 / per-env BVH] per-env face/edge index lists (the BVH _active_idx subset).
    // Faces/edges grouped by env via d_point_to_group[face.x]; per-env [offset,count) so the
    // BVH Construct/Detect can be looped per env on LOCAL _vertexes (full precision, no cross-
    // env candidates) — the root fix for cross-env divergence. Built once (topology static).
    int*              d_perenv_face_idx = nullptr;   // face indices, env-contiguous
    int*              d_perenv_edge_idx = nullptr;   // edge indices, env-contiguous
    std::vector<int>  h_perenv_face_off, h_perenv_face_cnt;  // per-env [off,cnt) into face_idx
    std::vector<int>  h_perenv_edge_off, h_perenv_edge_cnt;
    std::vector<int>  h_perenv_active;               // env ids with ≥1 face or edge (skip empty NG slots)
    int               m_perenv_bvh_groups = 0;       // NG once built; 0 = not built
    bool              m_perenv_bvh = false;          // STIFF_PERENV_BVH gate
    // [perenv-parallel #1] scratch pool for CONCURRENT per-env BVH builds. Per env i we point-swap
    // bvh_f/bvh_e's scratch to pool slot i%K and run Construct+Detect on stream i%K (Construct captures
    // the swapped pointers at host-launch time, so different slots overlap; same-slot envs serialize on
    // the same stream). Shared I/O (verts/edges/_collisionPair/_cpNum...) stays on bvh_f/bvh_e.
    struct BvhScratch { Node* nodes=nullptr; NodeMeta* meta=nullptr; AABB* bvs=nullptr; uint64_t* mch=nullptr;
                        uint32_t* idx=nullptr; AABB* tmp=nullptr; uint32_t* flags=nullptr; int* node_env=nullptr;
                        // [perenv-parallel #2] per-slot cub sort scratch: the Morton sort must not
                        // cudaMalloc/cudaFree (device-wide syncs serialized the pool streams).
                        void* sort_tmp=nullptr; size_t sort_bytes=0;
                        uint64_t* mch_alt=nullptr; uint32_t* idx_alt=nullptr; int sort_cap=0; };
    std::vector<BvhScratch>   m_pool_f, m_pool_e;
    std::vector<cudaStream_t> m_pool_streams;
    int               m_pool_K = 0;                  // 0 = pool not allocated
    void allocPerEnvPool(int K);                     // alloc K scratch sets + streams (once)
    const int*        m_d_p2g = nullptr;             // captured TetMesh.d_point_to_group (for lazy index build)
    // [iron-law] captured for mid-run env quarantine: body→group map + body count
    // (to mark a quarantined env's bodies in the ground-skip table), plus
    // ownership of a lazily-allocated skip table (normally d_tetMesh owns it).
    const int*        m_d_b2g = nullptr;             // captured TetMesh.d_body_to_group
    int               m_collision_body_count = 0;    // captured TetMesh.collision_body_num
    bool              m_ground_skip_owned = false;   // we cudaMalloc'ed _ground_skip_body
    // [multi-env cross-env DIAGNOSTIC] find the upstream env-asymmetry seed: compare env0 vs env1
    // (identical envs, local-frame coords) of any per-vertex buffer via a per-env local-id
    // correspondence. STIFF_XENV gates. xenvDiff returns max|env0[k]-env1[k]|.
    int*              d_xenv_lid     = nullptr;       // per-vertex local id within its env (-1 if env>1)
    double*           d_xenv_buf     = nullptr;       // [2 * maxlocal * 3] scatter target
    int               m_xenv_maxlocal = 0;
    bool              m_xenv_ready    = false;
    int*              m_d_vloc        = nullptr;  // [env-det] global->env-local vert id (canon tiebreak)
    bool              m_vloc_built    = false;
    double            xenvDiff(const double3* buf, const char* label);
    void              xenvPairClassify(const int4* pairs, int n, const char* label);
    int*              d_face_env = nullptr;
    int*              d_edge_env = nullptr;
    int*              d_face_localid = nullptr;
    int*              d_edge_localid = nullptr;
    uint32_t*         d_face_v0 = nullptr;
    uint32_t*         d_edge_v0 = nullptr;
    void              enableEnvMajorBVH(const int* p2g);
    // [multi-env per-group κ] per-group barrier stiffness. The DYNAMIC κ doubling (postLineSearch
    // Kappa*=2 on a GLOBAL close-contact bool) is the cross-env bifurcation coupling; per-group κ
    // + per-group close-val decouples it. nullptr/false → scalar Kappa (baseline, bit-identical).
    // [env-scale convergence] per-env STATIC bbox diag^2 (rest state, built at finalize
    // from p2g). Convergence thresholds: merged uses the AVG over active envs (N-invariant,
    // no absolute/relative_dhat in the exit path); per-env freeze uses each env's OWN value
    // (batch-invariant for strict). Empty/0 -> legacy whole-scene bboxDiagSize2.
    double*             d_env_bbox2     = nullptr;   // device [NG]
    std::vector<double> h_env_bbox2;                 // host mirror [NG]
    double              m_avg_env_bbox2 = 0.0;       // avg over active envs
    double*           m_kappa_group = nullptr;        // device [NG]
    std::vector<double> h_kappa_group;                // host mirror [NG]
    bool              m_pergroup_kappa = false;       // STIFF_PERGROUP_KAPPA gate
    int*              m_d_close_grp = nullptr;        // device [NG] per-group close-val isChange flag
    // [multi-env determinism 4.3] binned (reproducible) FP accumulator for the contact+friction
    // gradient: K bins per (vertex,component), each an EXACT fixed-point slice of one exponent
    // band. Atomic deposits are order-independent (each bin's adds are exact) ⇒ bit-identical
    // run-to-run AND across identical envs, with full dynamic range (no single-scale overflow).
    // Layout: ((v*3 + comp)*BINNED_K + k). Combined back into contact_grads each Newton iter.
    double*   g_grad_binned  = nullptr;
    uint3*    _faces         = nullptr;
    uint2*    _edges         = nullptr;
    uint32_t* _surfVerts     = nullptr;


    double3*  targetVert  = nullptr;
    uint32_t* targetInd   = nullptr;
    uint32_t  softNum     = 0;
    uint32_t  triangleNum = 0;

    // Bilateral stitch spring GPU pointers (point into device_TetraData's d_stitch_* arrays)
    int*     m_d_stitch_paired_vertex = nullptr;
    double3* m_d_stitch_rest_offset   = nullptr;  // [stitch local-frame fix]
                                                  // After finalize, contents
                                                  // are in ABD body rest
                                                  // frame (R_finalize^T * world).
                                                  // Kernel uses target =
                                                  // anchor_world + R_now * lo.
    int*     m_d_stitch_abd_body_id   = nullptr;
    // [stitch local-frame fix] Pointer to ABDSystem's per-body q array
    // (Vector12 each: t.xyz, axis_x.xyz, axis_y.xyz, axis_z.xyz).
    // Wired in finalize from m_abd_sim_data->device.body_id_to_q.
    void*    m_d_abd_body_q           = nullptr;  // void* to avoid Vector12 forward-decl pain


    double3* _moveDir = nullptr;
    lbvh_f   bvh_f;
    lbvh_e   bvh_e;

    PCG_Data pcg_data;

    int4*     _collisonPairs     = nullptr;
    int4*     _ccd_collisonPairs = nullptr;
    uint32_t* _cpNum             = nullptr;
    int*      _MatIndex          = nullptr;
    uint32_t* _close_cpNum       = nullptr;
    // On-demand reduction scratch: reductions launch ceil(count/default_threads)
    // blocks each writing one double. pcg_data.squeue is only sized to the mesh
    // (max(vertexNum,tetra)), so reductions over a COLLISION/CCD PAIR count
    // (h_cpNum / h_ccd_cpNum, up to MAX_*_PAIRS) overflow it. This buffer grows
    // to ceil(count/default_threads) on demand so no pair-count reduction can
    // ever overflow; after warmup the capacity stabilizes (no further realloc).
    double*   m_reduce_scratch   = nullptr;
    size_t    m_reduce_cap       = 0;

    uint32_t* _environment_collisionPair = nullptr;

    uint32_t* _closeConstraintID  = nullptr;
    double*   _closeConstraintVal = nullptr;

    int4*   _closeMConstraintID  = nullptr;
    double* _closeMConstraintVal = nullptr;

    uint32_t* _gpNum       = nullptr;
    uint32_t* _close_gpNum = nullptr;
    // Ground-distance invariant flag: zero = none; otherwise the first vertex
    // with a non-finite or non-positive distance encoded as -(id + 1).
    int*      _gdCollapse  = nullptr;
    // Effective CCD-invalid bits: global/per-env x ground/narrow/refined.
    // Refined candidates are first recorded in m_ccd_refined_invalid and are
    // promoted here only when the corresponding refinement gate consumes them.
    int*      m_ccd_alpha_invalid   = nullptr;
    int*      m_ccd_refined_invalid = nullptr;  // [0]=global, [1+g]=per-env raw status
    int*      m_ground_trial_invalid = nullptr;
    int*      m_env_ground_trial_invalid = nullptr;
    // [per-body friction] per-vertex mu tables (device, size vertexNum), built
    // at finalize from SimEngine's pending per-body overrides. nullptr = feature
    // unused -> every friction kernel takes its legacy scalar path
    // (bit-identical to v0.8.3). Self-contact pairs combine the two sides'
    // representative-vertex mu geometrically; ground pairs use the vertex's own
    // ground-mu directly.
    double*   d_vert_mu    = nullptr;
    double*   d_vert_mu_gd = nullptr;
    // [per-body / per-pair contact stiffness (contact_tabular)]
    struct PairKappaEntry { int body_a; int body_b; double scale; };
    bool                m_perbody_kappa_cfg     = true;
    bool                m_perbody_kappa_enabled = false;
    bool                m_auto_perbody_kappa    = false;
    int                 m_perbody_count         = 0;
    std::vector<double> m_h_body_mean_mass;
    std::vector<int>    m_h_body_kappa_role;      // 0=fixed/kinematic ABD, 1=free ABD, 2=FEM/cloth
    std::vector<double> m_h_user_body_kappa;      // >0 user multiplier (default 1.0)
    std::vector<double> m_h_user_body_gd_kappa;   // <0 = follow body multiplier
    double*             m_h_pinned_body_kappa  = nullptr; // pinned [2 * N_body]: body_scale, gd_scale
    double*             d_body_kappa_scale     = nullptr; // device [2 * N_body]: [0..N) body, [N..2N) gd
    double*             d_body_gd_kappa_scale  = nullptr; // aliases d_body_kappa_scale + N_body
    int*                d_body_kappa_role      = nullptr; // device [N_body]
    double*             d_pair_kappa_table     = nullptr; // optional device [N_body * N_body] explicit overrides
    double              m_fem_kappa_gap_floor  = 0.0;
    int*                m_h_fem_gap_crush_flag = nullptr; // mapped pinned int for zero-sync FEM gap guard
    void setupPerBodyKappa(int                                  n_bodies,
                           const std::vector<double>&           body_mean_mass,
                           const std::vector<int>&              body_role,
                           const std::vector<double>&           user_body_kappa,
                           const std::vector<double>&           user_body_gd_kappa,
                           const std::vector<PairKappaEntry>&   user_pair_kappa,
                           bool                                 has_user_override);
    void updatePerBodyKappaScales(double fem_grad_kappa);
    void syncBodyKappaDesc();
    // [per-env productization] per-env solve telemetry, reset each solve_subIP.
    // Filled by the HOST S1 path (per_env_exit / STIFF_PERENV_ALPHA without the
    // dev-mask fast path). frozen_iter[g]: Newton iter at which env g froze
    // (-1 = ran to loop end). status[g]: 0 active/absent, 1 converged,
    // 2 timeout (env_newton_iter_cap), 3 diverged (NaN/inf max-move).
    std::vector<int> m_env_frozen_iter;
    std::vector<int> m_env_status;
    // [iron-law] PERSISTENT per-env quarantine (unlike m_env_status, survives
    // across frames): set when an env becomes ground-infeasible MID-RUN — the
    // env is pinned (alpha=0, status=3) every iteration of every later solve
    // instead of a whole-process throw killing the healthy envs. Empty until
    // first quarantine. Init-time violations (before per-env machinery is
    // live) still throw, preserving the finalize-validation contract.
    std::vector<uint8_t> m_env_quarantined;
    // [iron-law completion] device mirror of m_env_quarantined + per-env
    // non-finite-direction scan flags (both lazy, kEnvAlphaSlots ints).
    int* m_d_env_quarantined = nullptr;
    int* m_d_env_dirnan      = nullptr;
    int* m_d_env_frozen_iter = nullptr;
    int* m_d_env_status      = nullptr;
    int              env_newton_iter_cap = 0;  // per-env iter budget; 0 = off
    // [T1] line-search backtracking budget (halvings); 0 = engine default (64).
    int              line_search_max_iter = 64;
    double           energy_abs_tol       = 0.0;
    double           energy_rel_tol       = 0.0;
    uint64_t         energy_tolerance_accept_count = 0;
    void      throwIfGroundDistanceInvalid();
    // [iron-law] mid-run env quarantine (see GIPC.cu): demote an env-attributable
    // ground infeasibility to a persistent per-env freeze instead of a throw.
    bool      quarantineEnvOfVertex(int vertex, double distance);
    bool      quarantineEnv(int env, int vertex, double distance);
    void      quarantineGroundInfeasibleAtFrameStart();
    void      throwIfInvalidCcdAlpha(const char* context);
    int       groundTrialStatus(const int* point_to_group, int group_count);
    void      halveGroundInvalidEnvAlpha(int group_count);
    //uint32_t* _cpNum;
    uint32_t h_cpNum[5]  = {0, 0, 0, 0, 0};
    uint32_t h_ccd_cpNum = 0;
    // [narrow-self snapshot] immutable copy of the DCD-time CCD pair mirror.
    // The DCD detect kernels write _collisionPair AND _ccd_collisionPair at the
    // same atomic slot, so right after buildCP the first h_cpNum[0] entries of
    // _ccd_collisonPairs ARE the DCD pair set — but buildFullCP later OVERWRITES
    // the same buffer with the swept list, so by the time S1's narrow-self runs,
    // the "prefix" is an unrelated slice of the swept emission (race-ordered,
    // env-unbalanced: the measured strict cross-env asymmetry + N=8 run-to-run
    // instability). buildCP therefore snapshots the mirror into this dedicated
    // buffer, and narrow-self consumes ONLY the snapshot (full count, stable
    // content). Structural fix per the two-agent root-cause analysis.
    int4*    _dcd_ccd_snapshot = nullptr;
    uint32_t m_dcd_snap_count  = 0;
    int      m_dcd_snap_cap    = 0;
    void     snapshotDcdCcdPairs();
    // [nv-phase2 Step 2] Intra-frame BVH Refit counter + Line-Search Swept Superset DCD cache
    int       m_bvh_updates_in_frame  = 0;
    uint32_t* m_ccd_ee_obj_idx        = nullptr;
    int4*     m_ls_superset_pairs     = nullptr;
    uint32_t* m_ls_superset_obj_idx   = nullptr;
    uint32_t  m_ls_superset_count     = 0;
    int       m_ls_superset_cap       = 0;
    double    m_ls_superset_max_alpha = 0.0;
    double    m_ls_superset_skin      = 0.0;   // [v0.9.5 PR2] extra detection skin for cross-Newton reuse
    double    m_ls_superset_drift     = 0.0;   // [v0.9.5 PR2] accumulated per-axis drift since superset build
    bool      m_ls_superset_valid     = false;
    bool      m_ls_superset_reused    = false; // [v0.9.5 PR2] current Newton iter reused previous superset
    bool      m_fem_pins_synced       = false; // [v0.9.5 PR2] pinned FEM verts synced with ABD q via apply_fem_pins
    bool      m_e0_cache_valid        = false;
    bool      m_perenv_e0_cache_valid = false;
    int*      m_close_change_flag     = nullptr;
    void      snapshotCcdSuperset(double max_alpha, double skin = 0.0);
    inline void invalidateLsSuperset()
    {
        m_ls_superset_valid  = false;
        m_ls_superset_skin   = 0.0;
        m_ls_superset_drift  = 0.0;
        m_ls_superset_reused = false;
    }
    // [v0.9.5 PR2] Stored-pair Verlet cache between BVH refreshes (libuipc 3704967c Part 3)
    int4*     m_verlet_pairs      = nullptr;
    uint32_t* m_verlet_ee_obj_idx = nullptr;
    AABB*     m_verlet_vert_bvs   = nullptr;
    int*      m_verlet_miss_dev   = nullptr;
    uint32_t  m_verlet_count      = 0;
    int       m_verlet_cap        = 0;
    int       m_verlet_vert_cap   = 0;
    double    m_verlet_gapl       = 0.0;
    double    m_verlet_pad_scale  = 3.0;
    int       m_verlet_hits       = 0;
    bool      m_verlet_valid      = false;
    inline void invalidateVerletCache()
    {
        m_verlet_valid     = false;
        m_verlet_count     = 0;
        m_verlet_gapl      = 0.0;
        m_verlet_hits      = 0;
        m_verlet_pad_scale = 3.0;
    }
    void      buildFullCPWithVerletCache(const double& alpha, const double* alpha_dev, double gapl, double hint_disp);
    void      filterCPFromSuperset();
    uint32_t h_gpNum     = 0;

    uint32_t h_close_cpNum = 0;
    uint32_t h_close_gpNum = 0;

    double   Kappa         = 0.0;
    double   min_kappa_cfg   = 0.0;     // explicit lower bound on adaptive Kappa (>0 active)
    double   fixed_kappa_cfg = 0.0;     // explicit constant Kappa override (>0 active)
    double   m_kappa_gap_floor = 0.0;   // [v0.9.4] end-of-frame gap-guard floor
    int*     m_h_gap_crush_flag = nullptr; // mapped pinned int (zero-sync readback)
    double   dHat          = 0.0;
    double   fDhat         = 0.0;
    double   bboxDiagSize2 = 0.0;
    double   relative_dhat = 0.0;
    // Absolute contact distance (meters). >0 overrides the scene-bbox-derived
    // dHat so the contact thickness does NOT inflate with scene/env count.
    double   absolute_dhat = 0.0;
    // Absolute friction stiction threshold epsv (m/s). >0 overrides the
    // scene-scale-derived fDhat (fDhat = epsv^2); 0 = legacy path. epsv is
    // contact physics (static/dynamic friction transition velocity), not scene
    // geometry — the legacy 1e-2*eff_diag (e.g. 19 mm/s @ 1.9 m) causes visible
    // stiction creep on grasped objects: creep_v ~= (load/(mu*lambda))*epsv.
    double   absolute_epsv = 0.0;
    double   dTol          = 0.0;
    double   minKappaCoef  = 0.0;
    double   IPC_dt        = 0.0;
    double3  gravity       = make_double3(0, -9.8, 0);
    double   Step          = 0.0;
    double   meanMass      = 0.0;
    double   meanVolumn    = 0.0;
    double3* _groundNormal = nullptr;
    double*  _groundOffset = nullptr;

    double3 ground_normal_cfg = make_double3(0, 1, 0);
    double  ground_offset_cfg = -1.0;
    std::string assets_dir_cfg;

    // for friction
    double*                 lambda_lastH_scalar  = nullptr;
    double2*                distCoord            = nullptr;
    __GEIGEN__::Matrix3x2d* tanBasis             = nullptr;
    int4*                   _collisonPairs_lastH = nullptr;
    uint32_t                h_cpNum_last[5]      = {0, 0, 0, 0, 0};
    int*                    _MatIndex_last       = nullptr;

    double*   lambda_lastH_scalar_gd  = nullptr;
    uint32_t* _collisonPairs_lastH_gd = nullptr;
    uint32_t  h_gpNum_last;

    // [fric-anchor] Persistent cross-step friction anchors (STIFF_FRIC_ANCHOR=1,
    // default off = legacy bit-identical). Per lagged pair we keep the
    // accumulated tangential elastic offset e (world meters); the friction
    // energy/gradient/Hessian evaluate u_total = relDX_step + e, turning
    // stiction into a true spring to a persistent anchor -> zero creep
    // (legacy resets the anchor every step -> creep = (load/(mu*lambda))*epsv).
    // ||e|| is capped at the stiction boundary eps = epsv*h; hitting the cap
    // slides the anchor = Coulomb sliding. Body pairs carry across steps by
    // canonical pair key (sort + binary search, deterministic); ground pairs
    // carry through a dense per-surface-vertex array. Unmatched pairs restart
    // at e = 0 (exactly legacy behavior for new contacts).
    bool        m_fric_anchor_on     = false;
    bool        m_fric_anchor_cfg    = true;   // Config.friction_anchor (env overrides)
    double3*    fric_anchor          = nullptr;  // per lastH body-pair slot
    double3*    fric_anchor_gd       = nullptr;  // per lastH ground-pair slot
    ulonglong2* fric_key_prev        = nullptr;  // sorted keys, prev step body pairs
    double3*    fric_anchor_prev     = nullptr;  // anchors in fric_key_prev order
    int         fric_prev_count      = 0;
    double3*    fric_anchor_gd_dense = nullptr;  // per surface vertex (prev step)
    int         fric_anchor_cap      = 0;        // body-pair slots allocated
    int         fric_gd_dense_cap    = 0;
    void*       fric_sort_temp       = nullptr;  // persistent cub sort scratch
    size_t      fric_sort_temp_bytes = 0;
    void*       m_fric_sym_last      = (void*)1; // symbol-upload cache (1 = never)
    void*       m_fric_sym_gd_last   = (void*)1;
    void        commitFrictionAnchors(device_TetraData& TetMesh);  // end-of-step: accumulate+cap+sort
    void        carryFrictionAnchors();          // build-time: match prev -> new slots
    void        clearFrictionAnchors();          // episode reset / teleport

    // Persistent device slots for 9 FEM/contact terms plus 6 ABD terms. The
    // line-search path combines these on device; diagnostic computeEnergy()
    // performs one batched D2H instead of one transfer per term.
    static constexpr int kEnergySlotCount = 17;  // [liquid] slot 15 = voxel water (x dt^2); [magnetics] slot 16 = ABD dipole energy (x dt^2)
    // [liquid] owned by SimEngine::Impl; null when the scene has no liquid.
    gipc_liquid::LiquidSystem* m_liquid = nullptr;
    double pcg_max_iter_ratio = 0.3;  // PCG iteration cap = ratio * dof (PCGSolverConfig default 0.3)
    double m_liq_dbg_e0_slots[17] = {};  // [liquid debug]
    unsigned m_liq_dbg_e0_cp[6] = {};
    double3* m_liq_dbg_saved = nullptr;
    bool     m_liq_dbg_have_saved = false;
    double* m_energy_slots = nullptr;
    // E0/Etrial belong exclusively to line search. Compatibility callers use a
    // separate scalar so diagnostics cannot overwrite an in-flight E0.
    double* m_line_search_energy      = nullptr;
    double* m_compatibility_energy    = nullptr;
    // Line-search decision only: 0=descent, 1=retry, 2=tolerance acceptance.
    // [v0.9.3 PR #517] Persistent pinned host scalar mailbox for zero-bounce async D2H
    // read-back on cudaStreamPerThread (replaces pageable blocking cudaMemcpy_ptds).
    struct HostScalarMailbox
    {
        uint32_t cp_gp_buf[8];
        double   ccd_state[12];
        double   scalars_d[8];
        int      scalars_i[8];
    };
    HostScalarMailbox* m_h_mailbox   = nullptr;
    cudaEvent_t        m_mailbox_evt = nullptr;
    void               ensureHostMailbox();
    void               syncHostMailbox();
    int*    m_line_search_decision    = nullptr;
    // Newton convergence only: 0=continue, 1=converged.
    int*    m_newton_convergence_decision = nullptr;
    // CCD device-control state: ground, narrow-self, temp alpha, max speed,
    // refined-self, final alpha, CFL alpha, effective-invalid snapshot.
    double* m_ccd_alpha_slots = nullptr;

    // [0be8da3-port, grow-only] element capacities of the persistent friction /
    // close-constraint buffers. cudaMalloc/cudaFree device-sync, so the per-step
    // alloc/free choreography is replaced by grow-on-demand (25% headroom);
    // capacity-sized upfront allocation was rejected: ~2GB standing VRAM at
    // N=20 (22.4/24GB) would cut the max env count.
    size_t m_fric_cp_cap  = 0;  // 5 cp-sized friction buffers
    size_t m_fric_gd_cap  = 0;  // 2 ground-sized friction buffers
    size_t m_close_gp_cap = 0;  // 2 gp-sized close buffers
    size_t m_close_cp_cap = 0;  // 2 cp-sized close buffers
    void   ensure_frictionBuffers();

    // [multi-env S1] per-env (per-group) feasible line-search step substrate.
    // d_env_alpha[g] = the largest feasible alpha for env g this Newton iter
    // (per-env CFL + per-env CCD min). Storage has fixed capacity, while kernels
    // receive m_active_group_count; envs are validated dense 0..ng-1.
    // PHYSICS-NEUTRAL until S2: computed + validated only, the actual step still
    // uses the global scalar alpha. Gated by env STIFF_PERENV_ALPHA. h_env_alpha
    // is the host mirror S2 will read to drive per-env step_forward.
    static constexpr int kEnvAlphaSlots = device_TetraData::kGroupSlotCapacity;
    int                 m_active_group_count = 0;
    double*             m_env_alpha   = nullptr;   // device, size kEnvAlphaSlots
    std::vector<double> h_env_alpha;               // host mirror
    // scratch for the per-env feasibility reductions split across two phases of
    // one Newton iter: direct-alpha regions [0]=ground [1]=self-narrow
    // [2]=refined-self, [3]=surface cfl-maxspeed, [4]=all-vertex Newton max-move.
    // Alpha regions are initialized to 1 and MIN-reduced; max regions start at 0.
    double*             m_env_scratch = nullptr;   // device, size 5*kEnvAlphaSlots
    // [multi-env S2] per-env step apply. When m_perenv_apply is true, step_forward
    // moves FEM vert v by m_env_alpha[point_to_group[v]] and ABD body b by
    // m_abd_body_alpha[b] (gathered = m_env_alpha[body_to_group[b]]). The scalar
    // alpha arg is the fallback for ungrouped DOFs / disabled mode. Gated by
    // STIFF_PERENV_ALPHA; the caller (lineSearch) flips m_perenv_apply off to
    // fall back to a uniform global step when the global energy safety-check fails.
    bool                m_perenv_apply    = false;
    double*             m_abd_body_alpha  = nullptr;  // device, size abd_body_num
    // set true by the S1 block each Newton iter once m_env_alpha is freshly
    // populated; lineSearch only does the per-env try when this is true (guards
    // against applying stale per-env alpha on iters where S1 didn't run).
    bool                m_env_alpha_valid = false;
    // [multi-env S4] per-env active flag (1=active/solve, 0=masked/converged).
    // An env is masked once its Newton max-move < thr*margin; periodically all
    // are unmasked + re-checked to catch non-monotonic bounce-back. Read by the
    // assembly/PCG/SpMV masking (RHS-zero + triplet-skip) to skip converged envs.
    // Gated STIFF_PERENV_MASK. h_env_active mirror; m_recheck_counter drives the
    // periodic full re-check.
    // [friction snapshot] The lagged-friction gradient is a function of the
    // in-step displacement (x - o_vertexes); after IPC_Solver commits the step
    // (updateVelocities), that displacement is zero, so any post-step readback
    // recomputing it returns exactly zero. IPC_Solver therefore snapshots the
    // friction gradient into this buffer right BEFORE the commit; the
    // get_vertex_contact_forces accessor returns the snapshot.
    double3* m_d_fric_force_snap = nullptr;   // device, gradient units (dE/dx)
    int      m_fric_snap_cap     = 0;
    bool     m_have_fric_snap    = false;
    void     snapshotFrictionForce(device_TetraData& TetMesh);
    int*                m_env_active      = nullptr;  // device, size kEnvAlphaSlots
    std::vector<int>    h_env_active;                 // host mirror
    int                 m_recheck_counter = 0;

    uint32_t vertexNum      = 0;
    uint32_t surf_vertexNum = 0;
    uint32_t edge_Num       = 0;
    uint32_t tri_edge_num   = 0;
    uint32_t surface_Num    = 0;
    uint32_t tetrahedraNum  = 0;

    GIPCTripletMatrix gipc_global_triplet;
    AABB     SceneSize;
    int      MAX_COLLITION_PAIRS_NUM     = 0;
    int      MAX_CCD_COLLITION_PAIRS_NUM = 0;
    // internal Hessian-triplet margin (set from cfg.triplet_internal_margin; 32
    // = historical hardcoded value). The dominant per-env triplet over-reserve.
    double   m_triplet_internal_margin   = 32.0;
    // [P1-dyn] Dynamic triplet-buffer sizing for non-hybrid scenes. m_fixed_triplet_base
    // = topology-fixed internal triplet count (captured in init()); each step the global
    // triplet buffer is grown to 2*length (length = fixed + ACTUAL contact triplets from
    // h_cpNum) — the 2x is the converter's documented [length:2*length) scratch/output
    // region (global_linear_system.cu). Never overflows: length is exact.
    long long m_fixed_triplet_base       = 0;
    bool      m_dynamic_triplet          = false;

    double RestNHEnergy       = 0.0;
    double animation_subRate  = 0.0;
    double animation_fullRate = 0.0;


    double bendStiff = 0.0;


    double density                 = 0.0;
    double YoungModulus            = 0.0;
    double PoissonRate             = 0.0;
    double lengthRateLame          = 0.0;
    double volumeRateLame          = 0.0;
    double lengthRate              = 0.0;
    double volumeRate              = 0.0;
    double frictionRate            = 0.0;
    double gd_frictionRate         = 0.0;
    double clothThickness          = 0.0;
    double clothYoungModulus       = 0.0;
    double clothPoissonRate        = -1.0;    // <0 follows PoissonRate; >=0 overrides 2D cloth Poisson ratio
    bool   use_neohookean_shell    = false;   // runtime 2D membrane switch: false = Baraff-Witkin, true = 1:1 libuipc NeoHookeanShell2D
    double clothMu                 = 0.0;     // 2D plane-stress Lame mu = E / (2*(1+nu))
    double clothLambda             = 0.0;     // 2D plane-stress Lame lambda = E*nu / ((1+nu)*(1-nu))
    double bendYoungModulus        = 0.0;
    double bendYieldAngle          = 0.0;     // plastic hinge yield (rad); 0 = elastic
    double bendPlasticRate         = 1.0;     // fraction of the excess hinge angle converted to permanent set per step
    bool   use_dihedral_bending    = false;   // runtime switch: false = quadratic Q(x)I_3, true = nonlinear LibShell dihedral
    double bend_phys_scale         = 0.0;     // discrete-shells hinge weight scale (0 = legacy |e|)
    void   update_bending_plasticity(device_TetraData& TetMesh);
    bool   tetPlastic = false;             // any FEM body with set_fem_plasticity()
    void   update_tet_plasticity(device_TetraData& TetMesh);
    double stretchStiff            = 0.0;
    double shearStiff              = 0.0;
    double strainRate              = 0.0;
    double clothDensity            = 0.0;
    double softMotionRate          = 0.0;
    double Newton_solver_threshold = 0.0;
    double newton_velocity_tol     = 0.0;   // [uipc-style opt-in] 0 = legacy exit
    double pcg_threshold           = 0.0;

    gipc::ABDFEMCountInfo abd_fem_count_info{};
    int                   num_joint_constraints = 0;  // set from tetMesh

    bool m_skip_all_collision = false;

    // Semi-implicit early exit (ref: https://arxiv.org/abs/2512.12151, Algorithm 1)
    bool   semi_implicit_enabled  = false;
    double semi_implicit_beta_tol = 1e-3;
    int    semi_implicit_min_iter = 1;

    int    newton_iter_cap = 1000;

    int* _point_body_id     = nullptr;
    int* _ground_skip_body  = nullptr;
    int  _ground_body_count = 0;

    // [multi-FEM-bodyid] Per-body FEM flag table (size = _collision_body_num
    // when initBVH() is called with a non-null table). Owned by
    // device_TetraData; only borrowed pointer here.
    int* _body_id_to_is_fem = nullptr;

    // [M2 substitution method] Per-vertex pinned-mask (size = vertexNum).
    // is_pinned_vertex[v] == 1 if FEM vertex v is hard-pinned to ABD.
    // Used by elasticity/barrier kernels to skip writing pinned vertex's
    // row/col to the global Hessian (so PCG sees them as disconnected DOFs).
    int* m_d_is_pinned_vertex = nullptr;

    // Auxiliary stream for overlapping bvh_e collision detection with bvh_f.
    // Persistent events connect it to the per-thread default stream without
    // per-Newton event allocation/destruction or a host-wide stream sync.
    cudaStream_t m_aux_stream      = nullptr;
    cudaEvent_t  m_aux_reset_event = nullptr;
    cudaEvent_t  m_aux_done_event  = nullptr;
    cudaEvent_t  m_frame_start_ev  = nullptr;
    cudaEvent_t  m_frame_end_ev    = nullptr;

    // [v0.9.3 outer-graph] Dedicated capture streams/events + cached 2-branch
    // CUDA Graph execs for fixed-topology LBVH Construct & Refit.
    cudaStream_t    m_bvh_graph_stream     = nullptr;
    cudaStream_t    m_bvh_aux_stream       = nullptr;
    cudaEvent_t     m_bvh_fork_ev          = nullptr;
    cudaEvent_t     m_bvh_join_ev          = nullptr;
    cudaGraphExec_t m_bvh_construct_exec   = nullptr;
    cudaGraphExec_t m_bvh_refit_exec       = nullptr;
    uint64_t        m_bvh_construct_sig[2] = {0, 0};
    uint64_t        m_bvh_refit_sig[2]     = {0, 0};

    // [v0.9.5 PR6] Cached CUDA Graph for topology-invariant fixed energy terms
    // (FEM kinetic/tet/tri/bend/soft + all 6 ABD energies) + dedicated non-blocking
    // stream & private reduction scratch for concurrent overlap with contact filtering.
    struct FixedEnergyGraphKey
    {
        const void* vertexes = nullptr;
        const void* xTilta   = nullptr;
        const void* masses   = nullptr;
        const void* tets     = nullptr;
        const void* tris     = nullptr;
        const void* edges    = nullptr;
        const void* target_v = nullptr;
        const void* out_slots = nullptr;
        const void* scratch   = nullptr;
        const void* abd_q     = nullptr;
        const void* abd_qt    = nullptr;
        const void* abd_qp    = nullptr;
        const void* abd_m     = nullptr;
        const void* abd_vol   = nullptr;
        const void* abd_bt    = nullptr;
        const void* abd_mot   = nullptr;
        const void* abd_mag_d = nullptr;
        const void* abd_mag_p = nullptr;
        const void* abd_mag_s = nullptr;
        int         counts[13] = {};
        double      params[18] = {};
        bool operator==(const FixedEnergyGraphKey& o) const
        {
            return std::memcmp(this, &o, sizeof(FixedEnergyGraphKey)) == 0;
        }
    };
    cudaStream_t        m_fixed_energy_stream      = nullptr;
    cudaEvent_t         m_fixed_energy_start_ev    = nullptr;
    cudaEvent_t         m_fixed_energy_done_ev     = nullptr;
    cudaGraphExec_t     m_fixed_energy_graph_exec  = nullptr;
    double*             m_fixed_reduce_scratch     = nullptr;
    int                 m_fixed_reduce_scratch_cap = 0;
    FixedEnergyGraphKey m_fixed_energy_key{};
    bool                m_fixed_energy_key_valid   = false;
    bool launchFixedEnergyGraph(device_TetraData& TetMesh, cudaStream_t stream);

    struct FemHessGraphKey
    {
        const void* vertexes        = nullptr;
        const void* rest_vertexes   = nullptr;
        const void* shape_grads     = nullptr;
        const void* trip_vals       = nullptr;
        const void* trip_rows       = nullptr;
        const void* trip_cols       = nullptr;
        const void* dm_inv          = nullptr;
        const void* tets            = nullptr;
        const void* tri_dm_inv      = nullptr;
        const void* tris            = nullptr;
        const void* edges           = nullptr;
        const void* quad_Q          = nullptr;
        const void* hinge_rest      = nullptr;
        const void* theta_p         = nullptr;
        const void* target_v        = nullptr;
        const void* target_i        = nullptr;
        const void* stitch_pv       = nullptr;
        const void* abd_q           = nullptr;
        const void* grad_binned     = nullptr;
        int         counts[10]      = {};
        double      params[10]      = {};
        bool operator==(const FemHessGraphKey& o) const
        {
            return std::memcmp(this, &o, sizeof(FemHessGraphKey)) == 0;
        }
    };
    cudaStream_t    m_fem_hess_capture_stream = nullptr;
    cudaGraphExec_t m_fem_hess_graph_exec     = nullptr;
    FemHessGraphKey m_fem_hess_key{};
    bool            m_fem_hess_key_valid      = false;
    int*            m_h_fem_asm_offsets       = nullptr;  // mapped [4]: tet, bend, tri, soft
    int*            m_d_fem_asm_offsets       = nullptr;
    int             m_last_fem_triplet_start  = -1;
    bool launchFemHessGraph(device_TetraData& TetMesh,
                            double3*          shape_grads,
                            int               fem_triplet_start,
                            int               fem_global_hessian_index_offset,
                            cudaStream_t      stream);

    // [v0.9.5 outer-graph] Single-sync fused line-search trial CUDA Graph
    // (step_forward + reset + GroundDetect + filterSupersetDCD || FixedEnergy
    //  + device-count Barrier/Ground/Friction Energy + combine + D2H pack).
    struct LsTrialParams
    {
        double alpha;
        double kappa;
        double dt2;
        double fric_rate;
        double gd_fric_rate;
        int    superset_count;
        int    cp_last;
        int    gp_last;
        int    check_ground_trial;
        int    eval_energy;
    };
    struct LsTrialResult
    {
        uint32_t cp_gp[6];
        int      gd_collapse;
        int      gt_status;
        double   e0;
        double   e1;
    };
    struct LsTrialGraphKey
    {
        FixedEnergyGraphKey fixed_key{};
        const void*         temp_verts         = nullptr;
        const void*         move_dir           = nullptr;
        const void*         btype              = nullptr;
        const void*         abd_q_temp         = nullptr;
        const void*         abd_dq             = nullptr;
        const void*         abd_p2b            = nullptr;
        const void*         abd_J              = nullptr;
        const void*         pin_v              = nullptr;
        const void*         pin_b              = nullptr;
        const void*         pin_lo             = nullptr;
        const void*         rest_verts         = nullptr;
        const void*         o_verts            = nullptr;
        const void*         superset_pairs     = nullptr;
        const void*         superset_obj       = nullptr;
        const void*         cp_pairs           = nullptr;
        const void*         ccd_pairs          = nullptr;
        const void*         mat_idx            = nullptr;
        const void*         env_pairs          = nullptr;
        const void*         surf_verts         = nullptr;
        const void*         cp_last_pairs      = nullptr;
        const void*         gp_last_pairs      = nullptr;
        const void*         dist_coord         = nullptr;
        const void*         tan_basis          = nullptr;
        const void*         lambda_last        = nullptr;
        const void*         lambda_last_gd     = nullptr;
        const void*         vert_mu            = nullptr;
        const void*         vert_mu_gd         = nullptr;
        const void*         body_kappa_scale   = nullptr;
        const void*         pair_kappa_table   = nullptr;
        const void*         point_body_id      = nullptr;
        const void*         ground_skip_body   = nullptr;
        int                 surf_vert_num      = 0;
        int                 n_fem_pins         = 0;
        int                 max_cp_num         = 0;
        int                 edge_num           = 0;
        int                 ground_body_count  = 0;
        double              dHat               = 0.0;
        double              fDhat              = 0.0;
        bool operator==(const LsTrialGraphKey& o) const
        {
            return std::memcmp(this, &o, sizeof(LsTrialGraphKey)) == 0;
        }
    };
    cudaStream_t    m_ls_graph_stream      = nullptr;
    cudaGraphExec_t m_ls_trial_graph_exec  = nullptr;
    LsTrialGraphKey m_ls_trial_key{};
    bool            m_ls_trial_key_valid   = false;
    LsTrialParams*  m_d_ls_params          = nullptr;
    LsTrialParams*  m_h_ls_params          = nullptr;
    LsTrialResult*  m_d_ls_result          = nullptr;
    LsTrialResult*  m_h_ls_result          = nullptr;
    bool runFusedLsTrial(device_TetraData& TetMesh,
                         double            alpha,
                         bool              check_ground_trial,
                         bool              eval_energy,
                         int&              out_gt_status,
                         int&              out_gd_collapse,
                         double&           out_e0,
                         double&           out_e1);

  public:
    GIPC();
    ~GIPC();
    uint64_t getHashCode(double3 p, uint32_t i);
    void     build_gipc_system(device_TetraData& tet);

    void MALLOC_DEVICE_MEM();

    void tempMalloc_closeConstraint();
    void tempFree_closeConstraint();

    void FREE_DEVICE_MEM();
    // Returns a reduction scratch buffer guaranteed to hold ceil(count/default_threads)
    // doubles. Grows on demand; use for ANY reduction whose element count is a
    // collision/CCD pair count instead of pcg_data.squeue (which is mesh-sized).
    double* ensure_reduce_scratch(int count);
    void initBVH(int* _btype, int* _bodyId, int* _collision_skip_matrix = nullptr, int _collision_body_count = 0);
    void init(double m_meanMass, double m_meanVolumn, double3 minConer, double3 maxConer, double buffScale = 1);

    void buildCP();
    void buildCP_core(bool check_ground_trial, int* out_ground_trial_status);
    void filterCPFromSuperset_core(bool check_ground_trial, int* out_ground_trial_status);
    void buildFullCP(const double& alpha, const double* alpha_dev = nullptr, double gapl_override = 0.0);
    void buildBVH();
    // [multi-env P2] build the per-env face/edge index lists (once; topology static). NG = #groups.
    void buildPerEnvBVHIndex(int NG, const int* d_point_to_group);
    // [multi-env P2] per-env Construct+Detect loop (DCD). Replaces buildBVH()+buildCP() when
    // m_perenv_bvh: each env builds its tree on LOCAL _vertexes via _active_idx, queries, appends.
    void buildBVH_and_CP_perenv(double dHat);
    // [multi-env P2] per-env CCD Construct+FullDetect loop (line-search feasible-alpha). Same
    // idea on the swept BVH so the per-env feasible alpha is full-precision / per-env identical.
    void buildBVH_and_CP_perenv_CCD(double alpha,
                                    const double* alpha_dev = nullptr);

    AABB* calcuMaxSceneSize();

    void buildBVH_FULLCCD(const double& alpha,
                          const double* alpha_dev = nullptr);
    void step_forward(device_TetraData& TetMesh, double alpha = 1.0, bool move_boundary = false);


    void GroundCollisionDetect();
    void calBarrierGradientAndHessian(double3* _gradient, double mKappa);
    void calBarrierHessian();
    void calBarrierGradient(double3* _gradient, double mKap,
                            int2* ec_pair = nullptr, double3* ec_force = nullptr,
                            const int* ec_pbid = nullptr, double ec_inv_dt2 = 0.0,
                            bool use_group_kappa  = true,
                            bool apply_body_kappa = true);

    // [Step B] per-contact force export for the Newton ContactSensor. Fills
    // out_pair[i]=(bodyA,bodyB) (bodyB=-1 for ground) and out_force[i]=world
    // contact force (N) on bodyA. Returns count = h_cpNum[0] + h_gpNum.
    int exportContacts(int2* out_pair, double3* out_force);
    // [Step B] scratch gradient for exportContacts (per-vertex, grow-only).
    double3*  _ec_grad_scratch = nullptr;
    int       _ec_scratch_cap  = 0;
    // [4.3] binned-gradient helpers: zero before / combine after any barrier/friction
    // gradient kernel (they scatter to the binned accumulator, not their _gradient arg).
    void zeroBinnedGrad(cudaStream_t stream = 0);
    void combineBinnedGrad(double3* out, cudaStream_t stream = 0);
    void calFrictionHessian(device_TetraData& TetMesh);
    void calFrictionGradient(double3* _gradient, device_TetraData& TetMesh);

    int calculateMovingDirection(device_TetraData& TetMesh, int cpNum, int preconditioner_type = 0);
    float computeGradientAndHessian(device_TetraData& TetMesh);
    void  computeGroundGradientAndHessian(double3* _gradient);

    void partitionContactHessian();

    void  computeGroundGradient(double3* _gradient, double mKap,
                                bool use_group_kappa  = true,
                                bool apply_body_kappa = true);
    void computeSoftConstraintGradientAndHessian(double3* _gradient,
                                                 int global_hessian_fem_offset,
                                                 int triplet_offset_override = -1,
                                                 cudaStream_t stream = 0,
                                                 const int* d_global_offset = nullptr);

    void getTotalForce(double3* _gradient, double3* _gradient2);

    void   computeSoftConstraintGradient(double3* _gradient);
    double computeEnergy(device_TetraData& TetMesh);
    // Queue all FEM/contact/ABD reductions and the exact-order device combine
    // into out_scalar. No D2H or host synchronization.
    void computeEnergy_DeviceOut(device_TetraData& TetMesh, double* out_scalar,
                                 bool fixed_already_launched = false);

    double Energy_Add_Reduction_Algorithm(int type, device_TetraData& TetMesh);
    // [backport] standalone per-env energy dispatcher: writes the reduced global
    // scalar to a device slot (D2D) and, when out_penv != nullptr, buckets per-env.
    // Used only by computeEnergy_perenv. (Not the full ②-D2H computeEnergy rewrite.)
    void   Energy_Add_Reduction_Algorithm_DeviceOut(int type,
                                                    device_TetraData& TetMesh,
                                                    double* out_slot,
                                                    double* out_penv = nullptr,
                                                    double energy_kappa = -1.0,
                                                    bool prezeroed = false,
                                                    cudaStream_t stream = cudaStreamPerThread,
                                                    double* custom_queue = nullptr);
    // [multi-env S3] per-env total energy E_g into env_out[kEnvAlphaSlots]
    // (host array). Validates Sum_g E_g == global computeEnergy. Returns global E.
    double computeEnergy_perenv(device_TetraData& TetMesh, std::vector<double>& env_out);
    // [de-CPU S3] device-resident variant: per-env energies land in d_Eg[kEnvAlphaSlots] on DEVICE
    // (same term kernels + a device combine replicating the host order/factors -> bit-identical
    // values). NO D2H. Used by the S3 per-env backtrack decision kernel.
    void computeEnergy_perenv_dev(device_TetraData& TetMesh, double* d_Eg);
    // [de-CPU S3] shared term-launcher: fills the static pe_all slice block on device (layout in
    // GIPC.cu) and reports whether per-env kappa rescale applies. Used by both variants above.
    double* _launch_perenv_energy_terms(device_TetraData& TetMesh, bool& perenv_k_out);
    // ②-D2H batched variants — write direct feasible alpha to each slot.
    // Caller applies MIN and handles m_skip_all_collision / numbers<1 guards.
    void   ground_largestFeasibleStepSize_DeviceOut(double slackness, double* mqueue, double* out_slot);
    void   self_largestFeasibleStepSize_DeviceOut(double slackness, double* mqueue, int numbers, double* out_slot);
    void   self_full_largestFeasibleStepSize_DeviceOut(double slackness,
                                                       double* mqueue,
                                                       int numbers,
                                                       double* out_slot);
    void   cfl_largestSpeed_DeviceOut(double* mqueue, double* out_slot);

    double ground_largestFeasibleStepSize(double slackness, double* mqueue);

    double self_largestFeasibleStepSize(double slackness, double* mqueue, int numbers);

    double InjectiveStepSize(double slackness, double errorRate, double* mqueue, uint4* tets);

    double cfl_largestSpeed(double* mqueue);

    bool lineSearch(device_TetraData& TetMesh, double& alpha, const double& cfl_alpha, bool converged_skip_energy = false);
    void postLineSearch(device_TetraData& TetMesh, double alpha);

    bool checkEdgeTriIntersectionIfAny(device_TetraData& TetMesh);
    bool isIntersected(device_TetraData& TetMesh);
    bool checkGroundIntersection();

    void computeCloseGroundVal();
    void computeSelfCloseVal();

    bool checkCloseGroundVal();
    bool checkSelfCloseVal();

    double2 minMaxGroundDist();
    double2 minMaxSelfDist();

    void updateVelocities(device_TetraData& TetMesh);
    void updateBoundary(device_TetraData& TetMesh, double alpha);
    void updateBoundaryMoveDir(device_TetraData& TetMesh, double alpha, int fid);
    void updateBoundary2(device_TetraData& TetMesh);
    void computeXTilta(device_TetraData& TetMesh, const double& rate);

    void initKappa(device_TetraData& TetMesh);
    void suggestKappa(double& kappa);
    void upperBoundKappa(double& kappa);
    int  solve_subIP(device_TetraData& TetMesh,
                     double&           time0,
                     double&           time1,
                     double&           time2,
                     double&           time3,
                     double&           time4);
    void IPC_Solver(device_TetraData& TetMesh);
    void sortMesh(device_TetraData& TetMesh, int updateVertNum);
    void buildFrictionSets();

    void create_LinearSystem(device_TetraData& tet);

  public:
    void                                      init_abd_system();
    /// Set up surface mesh body data in ABDSystem before init_abd_system().
    void                                      setup_surface_mesh_bodies(class tetrahedra_obj& tetMesh);
    // Note: defined in gipc.cu which has load_mesh.h included
    void                                      init_joint_constraints_from_mesh(class tetrahedra_obj& tetMesh);
    /// Update revolute driving joint target angles from tetMesh.joint_angle_controls.
    /// Call each frame before IPC_Solver when using interactive joint control.
    void update_joint_angle_targets_from_mesh(class tetrahedra_obj& tetMesh,
                                              double substep_ratio = 1.0);
    // [drive-substep] host mesh remembered by the per-frame target update so
    // solve_subIP can re-ramp targets each Newton iteration (STIFF_DRIVE_SUBSTEP=N).
    class tetrahedra_obj* m_drive_substep_mesh = nullptr;
    std::unique_ptr<gipc::ABDSimData>         m_abd_sim_data;
    std::unique_ptr<gipc::ABDSystem>          m_abd_system;
    std::unique_ptr<gipc::GlobalLinearSystem> m_global_linear_system;

    // [decouple debug] Full-state checkpoint: save/restore the cross-frame persistent state
    // (FEM vertexes/o_vertexes/velocities/xTilta + ABD q/q_prev/q_v + Kappa) so a mid-trajectory
    // restart is bit-identical (friction/contact is ephemeral, rebuilt each step from positions).
    // Enables fast iteration on deep-grasp Hessian-FP debugging: checkpoint frame N once, then
    // load+step frame N+1 repeatedly instead of replaying frames 0..N each time.
    void save_checkpoint(device_TetraData& tm, const char* path);
    void load_checkpoint(device_TetraData& tm, const char* path);

    // Pending per-body density overrides (body_id -> density), stashed by
    // SimEngine::set_abd_body_density before finalize. build_gipc_system
    // transfers these into m_abd_system right after it is created and before
    // the per-body mass setup runs.
    std::unordered_map<int, double>           m_pending_abd_density;

    // Pending total-mass overrides (body_id -> kilograms). Kept distinct from
    // density so external scene APIs cannot silently confuse kg with kg/m^3.
    std::unordered_map<int, double>           m_pending_abd_mass;

    // Pending per-body inertial overrides (body_id -> {mass, com[3],
    // inertia[3x3 row-major]}). Stashed by SimEngine::set_abd_body_inertia
    // before finalize; transferred to m_abd_system right after it is created.
    struct PendingInertia { double mass; double com[3]; double inertia[9]; };
    std::unordered_map<int, PendingInertia>   m_pending_abd_inertia;
};

// Internal regression hook: exercises the real device CCD tail with a NaN
// max-speed candidate and must throw before an invalid step can be accepted.
void stiff_test_ccd_nan_max_speed_fail_fast();

#endif
