#include "sim_engine.h"

#define _USE_MATH_DEFINES
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <filesystem>
#include <map>
#include <algorithm>
#include <stdexcept>
#include <cuda_runtime.h>

#include "GIPC.cuh"
#include "mlbvh.cuh"
#include "load_mesh.h"
#include "device_fem_data.cuh"
#include "femEnergy.cuh"
#include "gpu_eigen_libs.cuh"
#include "fem_parameters.h"
#include "gipc_path.h"
#include "eigen_data.h"
#include "cuda_tools/cuda_tools.h"
#include <gipc/type_define.h>
#include <gipc/utils/urdf_scene_importer.h>
#include <gipc/utils/simple_scene_importer.h>
#include "abd_system/abd_system.h"
#include "mpm/liquid_system.cuh"
#include "mpm/liquid_validation.h"
#include "batched/batched_ipc.h"
#include "batched/batched_template_host.h"
#include <memory>
#include <Eigen/Geometry>
#ifdef _WIN32
#include <process.h>
#define STIFFGIPC_GETPID() static_cast<long>(_getpid())
#else
#include <unistd.h>
#define STIFFGIPC_GETPID() static_cast<long>(getpid())
#endif

// Defined at GLOBAL scope in GIPC.cu (GIPC class is not in namespace gipc).
extern int g_gipc_log_level;

namespace gipc
{

struct SimEngine::Impl
{
    GIPC             ipc;
    device_TetraData d_tetMesh;
    tetrahedra_obj   tetMesh;
    SimEngineConfig  cfg;
    bool             cuda_initialized = false;
    bool             finalized        = false;
    int              step_count       = 0;
    std::string      resolved_assets_dir;

    // [Step B] grow-only device buffers for per-contact force export
    int2*    d_contact_pair  = nullptr;
    double3* d_contact_force = nullptr;
    int      contact_cap     = 0;
    int      contact_count   = 0;

    // [multi-env subscene] device array of per-vertex env ids for broad-phase
    // cross-env contact isolation (see mlbvh_set_vertex_env_id). Alloc'd on first
    // set_vertex_env_ids(); length = vertexNum. Grow-only, mirrors d_contact_pair.
    int*     d_vertex_env_id   = nullptr;
    int      vertex_env_id_cap = 0;

    std::vector<BodyLoadRecord> load_records;

    // [per-body friction] load-record index -> (mu, ground_mu). ground_mu < 0
    // = keep the global gd_friction_rate. Expanded to per-vertex device tables
    // at finalize; empty map = feature off (kernels take the scalar path).
    std::unordered_map<int, std::pair<double, double>> pending_body_mu;
    std::unordered_map<int, std::pair<double, double>> pending_body_kappa;
    std::vector<GIPC::PairKappaEntry>                  pending_pair_kappa;

    // [magnetics] Staged permanent-magnet sub-dipoles before finalize()
    std::vector<MagneticSubDipoleHost> pending_magnetic_dipoles;
    double                             pending_magnetic_scale = 1.0;

    // Per-FEM-body vertex ranges (populated during load)
    struct FEMBodyRange { int vertex_start; int vertex_count; };
    std::vector<FEMBodyRange> fem_body_ranges;

    // Shared mesh assets for instanced loading
    std::vector<MeshAsset> mesh_assets;

    // Cache of original abd-gravity vectors when set_body_apply_gravity(off) is
    // called.  Allows restoring without recomputing tet integrals.
    std::map<int, Eigen::Matrix<double, 12, 1>> disabled_abd_gravity_cache;

    // Pending mesh overrides for the next load_urdf() call.
    // Map link_name -> (msh_path, young_modulus). Cleared after load_urdf.
    std::map<std::string, std::pair<std::string, double>> pending_urdf_mesh_overrides;

    // Cache of URDF link world transforms after load_urdf (link_name -> 4x4).
    // Used by get_urdf_link_transform() for hybrid attachment placement.
    std::map<std::string, Eigen::Matrix4d> urdf_link_transforms;

    // [liquid]
    std::unique_ptr<gipc_liquid::LiquidSystem> liquid;
    LiquidSpec                                 liquid_spec;
    int                                        liquid_cutter = -1;   // set_liquid_cutter: load-record index
    std::vector<double3>                       liquid_seed;
    void liquid_load_bodies();   // finalize(): append node-pool + particle bodies
    void liquid_prepare_host();  // after do_initFEM(): masses, surfVerts, meanMass
    void liquid_alloc_device();  // after do_init_bvh_and_solver()

    void apply_config_to_ipc();
    void do_initFEM();
    void do_setMAS_partition();
    void do_upload_to_gpu();
    void do_init_bvh_and_solver();

    void record_load(int body_type, int prev_verts);

    // Write mesh to temp file once, return the path.
    std::string write_temp_mesh(const double* vertices, int num_verts,
                                const int* faces, int num_faces,
                                int verts_per_face, int dimensions,
                                const std::string& suffix);

    // Load from a temp file with a given transform (core loading step).
    void load_from_temp_file(const std::string& tmp_path,
                             int dimensions, int body_type,
                             int verts_per_face,
                             const Eigen::Matrix4d& transform,
                             double young_modulus, int boundary_type);
};

SimEngine::SimEngine()
    : m_impl(new Impl)
{
}

SimEngine::~SimEngine()
{
    delete m_impl;
}

// Null sink to fully silence std::cout when log_level <= 0 (catches every
// std::cout-based engine print in one shot).  printf-based prints are gated
// separately by g_gipc_log_level.  Python print() is unaffected (uses Python
// sys.stdout, not C++ std::cout).
namespace {
struct NullStreambuf : std::streambuf { int overflow(int c) override { return c; } };
NullStreambuf  g_null_streambuf;
std::streambuf* g_saved_cout_buf = nullptr;

void validate_programmatic_joint_bodies(int         body_count,
                                        int         parent_body,
                                        int         child_body,
                                        const char* api_name)
{
    if(parent_body < 0 || parent_body >= body_count
       || child_body < 0 || child_body >= body_count)
    {
        throw std::invalid_argument(
            std::string(api_name) + ": parent_body and child_body must be valid ABD "
            "body IDs in [0, " + std::to_string(body_count) + "); got parent="
            + std::to_string(parent_body) + ", child=" + std::to_string(child_body));
    }
    if(parent_body == child_body)
    {
        throw std::invalid_argument(
            std::string(api_name) + ": parent_body and child_body must be different; got body="
            + std::to_string(parent_body));
    }
    if(parent_body > child_body && ::g_gipc_log_level >= 1)
    {
        static bool reverse_order_notice_emitted = false;
        if(!reverse_order_notice_emitted)
        {
            std::cerr << "[SimEngine] NOTICE: " << api_name << " received parent_body="
                      << parent_body << " > child_body=" << child_body
                      << ". This order is valid; cross-body Hessian storage will be "
                         "canonicalized internally. No caller-side reordering is required."
                      << std::endl;
            reverse_order_notice_emitted = true;
        }
    }
}
}  // namespace

void SimEngine::set_log_level(int level)
{
    ::g_gipc_log_level = level;
    if(level <= 0)
    {
        if(!g_saved_cout_buf)
            g_saved_cout_buf = std::cout.rdbuf(&g_null_streambuf);
    }
    else if(g_saved_cout_buf)
    {
        std::cout.rdbuf(g_saved_cout_buf);
        g_saved_cout_buf = nullptr;
    }
}

void SimEngine::reset()
{
    // Recreate the whole Impl: ~Impl frees GPU buffers via ~GIPC/~device_TetraData
    // (no leak); a fresh Impl gives an empty world.  Preserve Config + re-init CUDA.
    SimEngineConfig saved_cfg = m_impl->cfg;
    delete m_impl;
    m_impl = new Impl;
    m_impl->cfg = saved_cfg;
    init_cuda();
}

void SimEngine::set_config(const SimEngineConfig& cfg)
{
    if(!std::isfinite(cfg.energy_abs_tol) || cfg.energy_abs_tol < 0.0
       || !std::isfinite(cfg.energy_rel_tol) || cfg.energy_rel_tol < 0.0)
        throw std::invalid_argument(
            "energy_abs_tol and energy_rel_tol must be finite and non-negative");
    m_impl->cfg = cfg;
}

const SimEngineConfig& SimEngine::config() const
{
    return m_impl->cfg;
}

void SimEngine::init_cuda()
{
    cudaError_t err = cudaSetDevice(m_impl->cfg.cuda_device);
    if(err != cudaSuccess)
    {
        std::cerr << "[SimEngine] cudaSetDevice(" << m_impl->cfg.cuda_device
                  << ") failed: " << cudaGetErrorString(err) << std::endl;
        return;
    }
    m_impl->cuda_initialized = true;

    if(m_impl->cfg.assets_dir.empty())
        m_impl->resolved_assets_dir = std::string{gipc::assets_dir()};
    else
        m_impl->resolved_assets_dir = m_impl->cfg.assets_dir;
}

std::string SimEngine::get_assets_dir() const
{
    return m_impl->resolved_assets_dir;
}

void SimEngine::Impl::record_load(int body_type, int prev_verts)
{
    BodyLoadRecord rec;
    rec.body_type     = body_type;
    rec.vertex_offset = prev_verts;
    rec.vertex_count  = tetMesh.vertexNum - prev_verts;
    if(body_type == 0)
        rec.body_offset = static_cast<int>(tetMesh.abd_fem_count_info.abd_body_num) - 1;
    else
        rec.body_offset = static_cast<int>(tetMesh.abd_fem_count_info.fem_body_num) - 1;
    load_records.push_back(rec);

    if(body_type == 1)
        fem_body_ranges.push_back({prev_verts, tetMesh.vertexNum - prev_verts});
}

void SimEngine::load_urdf(const std::string&     urdf_path,
                          const Eigen::Matrix4d& global_transform,
                          bool                   root_fixed,
                          bool                   revolute_as_motor,
                          double                 default_young,
                          const std::map<std::string, double>& initial_joint_angles)
{
    int prev_verts = m_impl->tetMesh.vertexNum;
    int prev_abd   = static_cast<int>(m_impl->tetMesh.abd_fem_count_info.abd_body_num);

    UrdfSceneImporter urdf_importer;
    urdf_importer.set_urdf_path(urdf_path);
    urdf_importer.set_global_transform(global_transform);
    urdf_importer.set_root_fixed(root_fixed);
    urdf_importer.set_default_boundary_type(BodyBoundaryType::Free);
    urdf_importer.set_revolute_as_motor(revolute_as_motor);
    urdf_importer.set_default_young_modulus(default_young);
    if(!initial_joint_angles.empty())
        urdf_importer.set_initial_joint_angles(initial_joint_angles);

    // Apply any pending mesh overrides (set via set_urdf_mesh_override
    // before this load_urdf call).
    for(const auto& [link_name, info] : m_impl->pending_urdf_mesh_overrides)
    {
        UrdfLinkMeshOverride o;
        o.msh_path      = info.first;
        o.young_modulus = info.second;
        urdf_importer.set_mesh_override(link_name, o);
    }
    m_impl->pending_urdf_mesh_overrides.clear();

    bool ok = urdf_importer.import_scene(m_impl->tetMesh, m_impl->cfg.preconditioner_type);
    if(!ok)
    {
        std::cerr << "[SimEngine] URDF import failed: " << urdf_path << std::endl;
        return;
    }

    // Cache each link's world transform for later get_urdf_link_transform()
    for(const auto& [name, info] : urdf_importer.link_infos())
        m_impl->urdf_link_transforms[name] = info.global_transform;

    int new_abd = static_cast<int>(m_impl->tetMesh.abd_fem_count_info.abd_body_num);
    // Derive per-body vertex ranges from point_id_to_body_id (one body id per vertex,
    // appended in body-order during loading — the per-body span is a contiguous range).
    const auto& pt2body = m_impl->tetMesh.point_id_to_body_id;
    std::vector<int> body_start(new_abd, -1);
    std::vector<int> body_end(new_abd, 0);  // exclusive upper bound
    for(int i = prev_verts; i < m_impl->tetMesh.vertexNum; i++)
    {
        int b = pt2body[i];
        if(b < 0 || b >= new_abd) continue;
        if(body_start[b] < 0) body_start[b] = i;
        body_end[b] = i + 1;
    }
    // Map body_id -> URDF link name (importer already parsed these; without
    // this, every body would just record the URDF file path as label and
    // become indistinguishable downstream).
    std::vector<std::string> body_link_name(new_abd);
    for(const auto& [link_name, link_info] : urdf_importer.link_infos())
    {
        if(link_info.body_id >= 0 && link_info.body_id < new_abd)
            body_link_name[link_info.body_id] = link_name;
    }
    for(int b = prev_abd; b < new_abd; b++)
    {
        BodyLoadRecord rec;
        rec.body_type     = 0;
        rec.body_offset   = b;
        rec.vertex_offset = body_start[b] >= 0 ? body_start[b] : prev_verts;
        rec.vertex_count  = body_start[b] >= 0 ? (body_end[b] - body_start[b]) : 0;
        rec.label         = body_link_name[b].empty() ? urdf_path : body_link_name[b];
        m_impl->load_records.push_back(rec);
    }

    std::cout << "[SimEngine] URDF loaded: " << urdf_path << std::endl;
    std::cout << "  ABD bodies: " << m_impl->tetMesh.abd_fem_count_info.abd_body_num << std::endl;
    std::cout << "  Revolute joints: " << m_impl->tetMesh.joint_angle_controls.size() << std::endl;
    std::cout << "  Prismatic joints: " << m_impl->tetMesh.prismatic_drive_controls.size() << std::endl;
}

void SimEngine::add_ground(double /*height*/)
{
    // StiffGIPC has implicit ground at y=0 by default in the solver.
    // This is a no-op placeholder; the ground is always active unless
    // m_skip_all_collision is set.
}

void SimEngine::load_mesh(const std::string&     mesh_path,
                          int                    dimensions,
                          int                    body_type,
                          const Eigen::Matrix4d& transform,
                          double                 young_modulus,
                          int                    boundary_type)
{
    int prev_verts = m_impl->tetMesh.vertexNum;

    std::string resolved = mesh_path;
    if(!std::filesystem::path(resolved).is_absolute())
    {
        std::string candidate = m_impl->resolved_assets_dir + resolved;
        if(std::filesystem::exists(candidate))
            resolved = candidate;
    }

    auto bt = (body_type == 0) ? gipc::BodyType::ABD : gipc::BodyType::FEM;
    auto bb = (boundary_type == 1) ? BodyBoundaryType::Fixed : BodyBoundaryType::Free;

    SimpleSceneImporter imp;
    // Pass runtime metis_dir so the metis_partition library writes its
    // sorted_*/part_* intermediates to a runtime-resolved location instead
    // of the build-time OUTPUT_DIR macro (Issue 1).
    std::string metis_dir = m_impl->resolved_assets_dir + "sorted_mesh/";
    std::filesystem::create_directories(metis_dir);
    imp.load_geometry(m_impl->tetMesh, dimensions, bt, transform,
                      young_modulus, resolved,
                      m_impl->cfg.preconditioner_type, bb, metis_dir);

    m_impl->record_load(body_type, prev_verts);
    m_impl->load_records.back().label = resolved;

    std::cout << "[SimEngine] Mesh loaded: " << resolved
              << " (dim=" << dimensions
              << ", " << (body_type == 0 ? "ABD" : "FEM")
              << ", " << (boundary_type == 1 ? "Fixed" : "Free")
              << ", E=" << young_modulus << ")" << std::endl;
    std::cout << "  Total verts: " << m_impl->tetMesh.vertexNum
              << ", ABD bodies: " << m_impl->tetMesh.abd_fem_count_info.abd_body_num
              << ", FEM bodies: " << m_impl->tetMesh.abd_fem_count_info.fem_body_num
              << std::endl;
}

void SimEngine::add_collision_exclusion(int body_a, int body_b)
{
    m_impl->tetMesh.collision_exclusion_pairs.emplace_back(body_a, body_b);
}

void SimEngine::set_body_self_collision(int body, bool enabled)
{
    // body_id_to_is_fem (one entry per load record) is consulted ONLY for same-body pairs (_should_check_pair,
    // _skip_same_abd_body): 0 there means "no self-contact", exactly as for an ABD body.
    auto& f = m_impl->tetMesh.body_id_to_is_fem;
    if(body < 0 || body >= (int)f.size())
    {
        printf("[set_body_self_collision] body %d out of range (%zu bodies loaded)\n", body, f.size());
        return;
    }
    f[body] = enabled ? 1 : 0;
}

void SimEngine::set_body_groups(const std::vector<int>& groups)
{
    // [multi-env] group id per collision-body (ABD ids first, then FEM). Bodies
    // in different groups (both >=0) are excluded from collision at finalize.
    m_impl->tetMesh.body_groups = groups;
}

void SimEngine::set_env_offsets(const std::vector<double>& per_group_xyz)
{
    auto& tm  = m_impl->tetMesh;
    auto& ipc = m_impl->ipc;
    if(ipc.d_env_offset == nullptr)
    {
        printf("[env-offset] WARNING: call set_env_offsets() AFTER finalize() (d_env_offset not allocated)\n");
        return;
    }
    int          G   = (int)per_group_xyz.size() / 3;
    const auto&  p2b = tm.point_id_to_body_id;          // point -> body
    const auto&  bg  = tm.body_groups;                  // body  -> group
    int          n   = ipc.vertexNum;
    std::vector<double3> off(n, make_double3(0.0, 0.0, 0.0));
    bool any_nonzero = false;
    for(int v = 0; v < n && v < (int)p2b.size(); ++v)
    {
        int b = p2b[v];
        int g = (b >= 0 && b < (int)bg.size()) ? bg[b] : -1;
        if(g >= 0 && g < G)
        {
            const double ox = per_group_xyz[3 * g + 0];
            const double oy = per_group_xyz[3 * g + 1];
            const double oz = per_group_xyz[3 * g + 2];
            off[v] = make_double3(ox, oy, oz);
            if(ox != 0.0 || oy != 0.0 || oz != 0.0) any_nonzero = true;
        }
    }
    CUDA_SAFE_CALL(cudaMemcpy(ipc.d_env_offset, off.data(),
                              n * sizeof(double3), cudaMemcpyHostToDevice));
    ipc.m_has_env_offset = any_nonzero;
    ipc.bvh_f._vertexes  = any_nonzero ? ipc.d_bvh_vertexes : ipc._vertexes;
    ipc.bvh_e._vertexes  = any_nonzero ? ipc.d_bvh_vertexes : ipc._vertexes;
    if(::g_gipc_log_level >= 1)
        printf("[env-offset] uploaded per-vertex offsets: %d groups, %d verts\n", G, n);
}

void SimEngine::get_point_groups(int* out, int count) const
{
    // [decouple] per-vertex env/group id in INPUT order (== get_vertex_positions order):
    // out[v] = body_groups[point_id_to_body_id[v]]. -1 if ungrouped/unknown. Host-side, no GPU.
    const auto& p2b = m_impl->tetMesh.point_id_to_body_id;   // input order, point -> body
    const auto& bg  = m_impl->tetMesh.body_groups;           // body -> group (may be empty)
    int n = std::min(count, static_cast<int>(p2b.size()));
    for(int v = 0; v < n; ++v)
    {
        int b = p2b[v];
        out[v] = (b >= 0 && b < static_cast<int>(bg.size())) ? bg[b] : -1;
    }
    for(int v = n; v < count; ++v) out[v] = -1;
}

void SimEngine::set_vertex_env_ids(const std::vector<int>& env_ids)
{
    // [multi-env subscene] Per-VERTEX env id -> broad-phase skips contact pairs
    // whose two vertices belong to different (>=0) envs. Unlike set_body_groups
    // (per-body), this isolates a FEM body whose particles span many envs, WITHOUT
    // spatial separation. Decoupled from the block-diagonal solve (contact only).
    auto& impl = *m_impl;
    int   n    = static_cast<int>(env_ids.size());
    if(n <= 0)
    {
        mlbvh_set_vertex_env_id(nullptr);
        return;
    }
    if(impl.d_vertex_env_id == nullptr || impl.vertex_env_id_cap < n)
    {
        if(impl.d_vertex_env_id)
            cudaFree(impl.d_vertex_env_id);
        CUDA_SAFE_CALL(cudaMalloc(&impl.d_vertex_env_id, n * sizeof(int)));
        impl.vertex_env_id_cap = n;
    }
    CUDA_SAFE_CALL(cudaMemcpy(impl.d_vertex_env_id, env_ids.data(),
                              n * sizeof(int), cudaMemcpyHostToDevice));
    mlbvh_set_vertex_env_id(impl.d_vertex_env_id);
}

void SimEngine::add_ground_collision_skip(int body_id)
{
    m_impl->tetMesh.ground_collision_skip_body_ids.push_back(body_id);
}

void SimEngine::add_stitch_spring(int fem_vertex_global_id,
                                  int abd_anchor_vertex_global_id,
                                  int abd_body_id,
                                  const Eigen::Vector3d& rest_offset_world)
{
    auto& tm  = m_impl->tetMesh;
    auto& dtm = m_impl->d_tetMesh;
    // FEM vertex this spring acts on
    tm.targetIndex.push_back(static_cast<uint32_t>(fem_vertex_global_id));
    // Initial target world position; engine will overwrite each step from
    // ABD body's current vertex world pos. Seed with 0 (or pass current pos
    // if available -- engine reads from ABD anchor vertex anyway).
    tm.targetPos.push_back(make_double3(0.0, 0.0, 0.0));
    // Bilateral stitch-spring info (consumed at finalize -> safe_copy to GPU)
    dtm.stitch_paired_vertex.push_back(abd_anchor_vertex_global_id);
    dtm.stitch_rest_offset.push_back(make_double3(
        rest_offset_world.x(), rest_offset_world.y(), rest_offset_world.z()));
    dtm.stitch_abd_body_id.push_back(abd_body_id);
    tm.softNum = static_cast<int>(tm.targetIndex.size());
}

void SimEngine::set_per_tet_young_for_body(int body_offset,
                                            const std::vector<double>& per_tet_young)
{
    auto& tm = m_impl->tetMesh;
    if(body_offset < 0 || body_offset >= (int)m_impl->load_records.size())
        throw std::runtime_error("set_per_tet_young_for_body: invalid body_offset "
                                 + std::to_string(body_offset));
    const auto& r = m_impl->load_records[body_offset];
    int v_off = r.vertex_offset;
    int v_end = v_off + r.vertex_count;
    // Find tets owned by this body: all 4 verts in [v_off, v_end).  Sequential
    // scan over tetrahedras (called once per body at setup, O(n_tets)).
    std::vector<int> tet_indices;
    tet_indices.reserve(per_tet_young.size());
    for(int t = 0; t < tm.tetrahedraNum; ++t)
    {
        const auto& te = tm.tetrahedras[t];
        if((int)te.x >= v_off && (int)te.x < v_end &&
           (int)te.y >= v_off && (int)te.y < v_end &&
           (int)te.z >= v_off && (int)te.z < v_end &&
           (int)te.w >= v_off && (int)te.w < v_end)
            tet_indices.push_back(t);
    }
    if(per_tet_young.size() != tet_indices.size())
        throw std::runtime_error(
            "set_per_tet_young_for_body: per_tet_young size " +
            std::to_string(per_tet_young.size()) + " != body tet count " +
            std::to_string(tet_indices.size()));
    for(size_t k = 0; k < tet_indices.size(); ++k)
        tm.vert_youngth_modules[tet_indices[k]] = per_tet_young[k];
    if(g_gipc_log_level >= 1)
        printf("[per-tet-young] body %d: %zu tets, young range [%.3g, %.3g]\n",
               body_offset, tet_indices.size(),
               *std::min_element(per_tet_young.begin(), per_tet_young.end()),
               *std::max_element(per_tet_young.begin(), per_tet_young.end()));
}

std::vector<int> SimEngine::get_per_env_newton_iters() const
{
    return m_impl->ipc.m_env_frozen_iter;
}

std::vector<int> SimEngine::get_per_env_status() const
{
    return m_impl->ipc.m_env_status;
}

void SimEngine::set_body_friction(int body_offset, double mu, double ground_mu)
{
    if(body_offset < 0 || body_offset >= (int)m_impl->load_records.size())
        throw std::runtime_error("set_body_friction: invalid body_offset "
                                 + std::to_string(body_offset));
    if(!(mu >= 0.0))
        throw std::runtime_error("set_body_friction: mu must be >= 0");
    // Stash only — expanded to per-vertex tables at finalize (vertex layout is
    // final there). ground_mu < 0 keeps the global gd_friction_rate.
    m_impl->pending_body_mu[body_offset] = {mu, ground_mu};
}

void SimEngine::set_body_contact_stiffness(int body_offset, double kappa_scale, double ground_kappa_scale)
{
    if(body_offset < 0 || body_offset >= (int)m_impl->load_records.size())
        throw std::runtime_error("set_body_contact_stiffness: invalid body_offset "
                                 + std::to_string(body_offset));
    if(!(kappa_scale > 0.0) || !std::isfinite(kappa_scale))
        throw std::runtime_error("set_body_contact_stiffness: kappa_scale must be finite and > 0");
    if(ground_kappa_scale >= 0.0 && (!(ground_kappa_scale > 0.0) || !std::isfinite(ground_kappa_scale)))
        throw std::runtime_error("set_body_contact_stiffness: ground_kappa_scale must be > 0 (or < 0 for default)");
    m_impl->pending_body_kappa[body_offset] = {kappa_scale, ground_kappa_scale};
}

void SimEngine::set_pair_contact_stiffness(int body_offset_a, int body_offset_b, double kappa_scale)
{
    const int n_rec = (int)m_impl->load_records.size();
    if(body_offset_a < 0 || body_offset_a >= n_rec || body_offset_b < 0 || body_offset_b >= n_rec)
        throw std::runtime_error("set_pair_contact_stiffness: invalid body_offset");
    if(!(kappa_scale > 0.0) || !std::isfinite(kappa_scale))
        throw std::runtime_error("set_pair_contact_stiffness: kappa_scale must be finite and > 0");
    m_impl->pending_pair_kappa.push_back(GIPC::PairKappaEntry{body_offset_a, body_offset_b, kappa_scale});
}

void SimEngine::set_soft_body_density(int body_offset, double density)
{
    auto& tm = m_impl->tetMesh;
    if(body_offset < 0 || body_offset >= (int)m_impl->load_records.size())
        throw std::runtime_error("set_soft_body_density: invalid body_offset "
                                 + std::to_string(body_offset));
    if(!(density > 0.0))
        throw std::runtime_error("set_soft_body_density: density must be > 0");
    const auto& r     = m_impl->load_records[body_offset];
    int         v_off = r.vertex_offset;
    int         v_end = v_off + r.vertex_count;
    // Lazy grow (default <= 0 == "use global"); resize only ever grows, so
    // earlier per-body assignments survive later loads.
    if((int)tm.tet_densities.size() < tm.tetrahedraNum)
        tm.tet_densities.resize(tm.tetrahedraNum, -1.0);
    if(tm.tri_densities.size() < tm.triangles.size())
        tm.tri_densities.resize(tm.triangles.size(), -1.0);
    int n_tet = 0, n_tri = 0;
    for(int t = 0; t < tm.tetrahedraNum; ++t)
    {
        const auto& te = tm.tetrahedras[t];
        if((int)te.x >= v_off && (int)te.x < v_end && (int)te.y >= v_off
           && (int)te.y < v_end && (int)te.z >= v_off && (int)te.z < v_end
           && (int)te.w >= v_off && (int)te.w < v_end)
        {
            tm.tet_densities[t] = density;
            ++n_tet;
        }
    }
    for(size_t t = 0; t < tm.triangles.size(); ++t)
    {
        const auto& tr = tm.triangles[t];
        if((int)tr.x >= v_off && (int)tr.x < v_end && (int)tr.y >= v_off
           && (int)tr.y < v_end && (int)tr.z >= v_off && (int)tr.z < v_end)
        {
            tm.tri_densities[t] = density;
            ++n_tri;
        }
    }
    if(n_tet + n_tri == 0)
        throw std::runtime_error(
            "set_soft_body_density: body " + std::to_string(body_offset)
            + " owns no tets or shell triangles (ABD body? use set_abd_body_density)");
    if(g_gipc_log_level >= 1)
        printf("[per-body-density] body %d: %d tets, %d tris -> rho=%.3g\n",
               body_offset, n_tet, n_tri, density);
}

void SimEngine::add_fem_pin_to_abd(int fem_vertex_global_id,
                                   int abd_anchor_vertex_global_id,
                                   int abd_body_id,
                                   const Eigen::Vector3d& rest_offset_world)
{
    auto& tm = m_impl->tetMesh;
    tm.fem_pin_fem_vertex.push_back(fem_vertex_global_id);
    tm.fem_pin_abd_body_id.push_back(abd_body_id);
    // abd_local_pos placeholder; populated at finalize() once ABD's q is initialized.
    // Stored here as the world rest_offset; finalize transforms it to local pos.
    tm.fem_pin_abd_local_pos.push_back(make_double3(0.0, 0.0, 0.0));
    tm.fem_pin_abd_anchor.push_back(abd_anchor_vertex_global_id);
    tm.fem_pin_rest_offset.push_back(make_double3(
        rest_offset_world.x(), rest_offset_world.y(), rest_offset_world.z()));
}

void SimEngine::add_fem_pins_with_local_pos(
    const std::vector<int>&             fem_vertex_global_ids,
    const std::vector<int>&             abd_body_ids,
    const std::vector<Eigen::Vector3d>& abd_local_positions)
{
    const size_t n = fem_vertex_global_ids.size();
    if(abd_body_ids.size() != n || abd_local_positions.size() != n)
    {
        throw std::invalid_argument(
            "add_fem_pins_with_local_pos: input vectors size mismatch ("
            + std::to_string(fem_vertex_global_ids.size()) + ", "
            + std::to_string(abd_body_ids.size()) + ", "
            + std::to_string(abd_local_positions.size()) + ")");
    }
    auto& tm = m_impl->tetMesh;
    tm.fem_pin_fem_vertex.reserve(tm.fem_pin_fem_vertex.size() + n);
    tm.fem_pin_abd_body_id.reserve(tm.fem_pin_abd_body_id.size() + n);
    tm.fem_pin_abd_local_pos.reserve(tm.fem_pin_abd_local_pos.size() + n);
    tm.fem_pin_abd_anchor.reserve(tm.fem_pin_abd_anchor.size() + n);
    tm.fem_pin_rest_offset.reserve(tm.fem_pin_rest_offset.size() + n);
    for(size_t i = 0; i < n; ++i)
    {
        tm.fem_pin_fem_vertex.push_back(fem_vertex_global_ids[i]);
        tm.fem_pin_abd_body_id.push_back(abd_body_ids[i]);
        // local_pos provided directly — finalize() must skip the world-rest-offset
        // → local-pos transform for these pins.  Sentinel: anchor = -1.
        const auto& lp = abd_local_positions[i];
        tm.fem_pin_abd_local_pos.push_back(make_double3(lp.x(), lp.y(), lp.z()));
        tm.fem_pin_abd_anchor.push_back(-1);
        tm.fem_pin_rest_offset.push_back(make_double3(0.0, 0.0, 0.0));
    }
    printf("[Hybrid] add_fem_pins_with_local_pos: appended %zu pins "
           "(total now %zu)\n", n, tm.fem_pin_fem_vertex.size());
}

bool SimEngine::set_abd_body_face_orient(int body_id, const std::vector<int>& orient)
{
    for(auto& smb : m_impl->tetMesh.surface_mesh_bodies)
    {
        if(smb.body_id != body_id) continue;
        if(!orient.empty() && orient.size() != smb.triangles.size())
        {
            std::cerr << "[set_abd_body_face_orient] body " << body_id
                      << ": orient size (" << orient.size() << ") != face count ("
                      << smb.triangles.size() << "), ignoring." << std::endl;
            return false;
        }
        smb.orient = orient;
        return true;
    }
    std::cerr << "[set_abd_body_face_orient] no surface-mesh body with body_id="
              << body_id << " (FEM body, or invalid index)." << std::endl;
    return false;
}

std::vector<int> SimEngine::get_abd_body_face_orient(int body_id) const
{
    for(auto& smb : m_impl->tetMesh.surface_mesh_bodies)
    {
        if(smb.body_id == body_id)
            return smb.orient;
    }
    return {};
}

std::vector<double> SimEngine::get_abd_surface_body_vertices(int body_id) const
{
    for(auto& smb : m_impl->tetMesh.surface_mesh_bodies)
    {
        if(smb.body_id != body_id) continue;
        std::vector<double> out(smb.vertices.size() * 3);
        for(size_t i = 0; i < smb.vertices.size(); i++)
        {
            out[3 * i + 0] = smb.vertices[i].x();
            out[3 * i + 1] = smb.vertices[i].y();
            out[3 * i + 2] = smb.vertices[i].z();
        }
        return out;
    }
    return {};
}

std::vector<int> SimEngine::get_abd_surface_body_triangles(int body_id) const
{
    for(auto& smb : m_impl->tetMesh.surface_mesh_bodies)
    {
        if(smb.body_id != body_id) continue;
        std::vector<int> out(smb.triangles.size() * 3);
        for(size_t i = 0; i < smb.triangles.size(); i++)
        {
            out[3 * i + 0] = smb.triangles[i].x();
            out[3 * i + 1] = smb.triangles[i].y();
            out[3 * i + 2] = smb.triangles[i].z();
        }
        return out;
    }
    return {};
}

// ---------------------------------------------------------------------------
// Programmatic joint creation (mirrors UrdfSceneImporter logic)
// ---------------------------------------------------------------------------

int SimEngine::add_fixed_joint(int parent_body, int child_body,
                               const Eigen::Vector3d& world_anchor,
                               const Eigen::Vector3d& world_normal,
                               const Eigen::Vector3d& world_bitangent)
{
    validate_programmatic_joint_bodies(
        m_impl->tetMesh.abd_fem_count_info.abd_body_num,
        parent_body,
        child_body,
        "add_fixed_joint");

    JointConstraintHostInfo jc;
    jc.parent_body_id = parent_body;
    jc.child_body_id  = child_body;
    jc.type       = JointConstraintHostInfo::Type::Fixed;
    jc.num_points = 1;
    jc.world_anchor[0] = world_anchor;
    jc.has_direction_constraint = true;
    jc.world_normal    = world_normal.normalized();
    jc.world_bitangent = world_bitangent.normalized();
    // Third affine basis axis (libuipc penalizes all of t,n,b). Derive it as the
    // orthogonal complement so the three directions are an orthonormal frame even if
    // the caller passes only normal/bitangent.
    jc.world_tangent   = jc.world_normal.cross(jc.world_bitangent).normalized();

    int idx = static_cast<int>(m_impl->tetMesh.joint_constraints.size());
    m_impl->tetMesh.joint_constraints.push_back(jc);
    return idx;
}

int SimEngine::add_revolute_joint(int parent_body, int child_body,
                                  const Eigen::Vector3d& world_axis,
                                  const Eigen::Vector3d& joint_pos,
                                  double lower_limit, double upper_limit,
                                  double initial_angle,
                                  const std::string& name,
                                  bool passive)
{
    validate_programmatic_joint_bodies(
        m_impl->tetMesh.abd_fem_count_info.abd_body_num,
        parent_body,
        child_body,
        "add_revolute_joint");

    Eigen::Vector3d axis = world_axis.normalized();
    Eigen::Vector3d half = axis * 0.5;

    JointConstraintHostInfo jc;
    jc.parent_body_id = parent_body;
    jc.child_body_id  = child_body;
    jc.type       = JointConstraintHostInfo::Type::Revolute;
    jc.num_points = 2;
    jc.world_anchor[0] = joint_pos + half;
    jc.world_anchor[1] = joint_pos - half;
    jc.point_weight[0] = 1.0;
    jc.point_weight[1] = 1.0;

    // Stable perpendicular direction for angle measurement
    Eigen::Vector3d n_perp;
    if(std::abs(axis.x()) < 0.9)
        n_perp = axis.cross(Eigen::Vector3d::UnitX()).normalized();
    else
        n_perp = axis.cross(Eigen::Vector3d::UnitY()).normalized();

    JointAngleControlInfo ctrl;
    ctrl.constraint_index = static_cast<int>(m_impl->tetMesh.joint_constraints.size());
    ctrl.axis_dir         = axis;
    ctrl.n_dir            = n_perp;
    ctrl.target_angle     = initial_angle;
    ctrl.lower_limit      = std::max(lower_limit, -JointAngleControlInfo::kSafeAngleLimit);
    ctrl.upper_limit      = std::min(upper_limit,  JointAngleControlInfo::kSafeAngleLimit);
    ctrl.joint_name       = name;
    // [passive joints] a passive hinge has NO position servo: K = sr *
    // strength_ratio * mass == 0. The axis/anchor constraint and the
    // independent joint-limit penalty still act. Without this every manual
    // revolute was silently position-locked at initial_angle (a "passive"
    // pendulum stayed frozen horizontal — regression test_passive_revolute).
    ctrl.strength_ratio = passive ? 0.0 : 1.0;
    m_impl->tetMesh.joint_angle_controls.push_back(ctrl);

    int idx = static_cast<int>(m_impl->tetMesh.joint_constraints.size());
    m_impl->tetMesh.joint_constraints.push_back(jc);
    return idx;
}

int SimEngine::add_prismatic_joint(int parent_body, int child_body,
                                   const Eigen::Vector3d& world_center,
                                   const Eigen::Vector3d& world_axis,
                                   double lower_limit, double upper_limit,
                                   const std::string& name,
                                   bool passive)
{
    validate_programmatic_joint_bodies(
        m_impl->tetMesh.abd_fem_count_info.abd_body_num,
        parent_body,
        child_body,
        "add_prismatic_joint");

    Eigen::Vector3d axis = world_axis.normalized();

    Eigen::Vector3d n_perp;
    if(std::abs(axis.x()) < 0.9)
        n_perp = axis.cross(Eigen::Vector3d::UnitX()).normalized();
    else
        n_perp = axis.cross(Eigen::Vector3d::UnitY()).normalized();
    Eigen::Vector3d b_perp = axis.cross(n_perp).normalized();

    PrismaticJointHostInfo pj;
    pj.parent_body_id  = parent_body;
    pj.child_body_id   = child_body;
    pj.world_center    = world_center;
    pj.world_axis      = axis;
    pj.world_normal    = n_perp;
    pj.world_bitangent = b_perp;

    int idx = static_cast<int>(m_impl->tetMesh.prismatic_constraints.size());

    PrismaticDrivingControlInfo pctrl;
    pctrl.prismatic_constraint_index = idx;
    pctrl.axis_dir        = axis;
    pctrl.target_distance = 0.0;
    pctrl.lower_limit     = lower_limit;
    pctrl.upper_limit     = upper_limit;
    pctrl.joint_name      = name;
    // [passive joints] see add_revolute_joint: zero the position servo.
    pctrl.strength_ratio = passive ? 0.0 : 1.0;

    m_impl->tetMesh.prismatic_constraints.push_back(pj);
    m_impl->tetMesh.prismatic_drive_controls.push_back(pctrl);
    m_impl->tetMesh.collision_exclusion_pairs.push_back({parent_body, child_body});

    return idx;
}

void SimEngine::set_vertex_boundary(int vertex_index, int boundary_type)
{
    // [MAS-perm] vertex_index is INPUT-mesh order (the order the user sees via
    // get_vertex_position_host). boundaryTypies is engine (metis) order, so we
    // must translate input -> engine through the inverse permutation, exactly
    // like get_vertex_position_host does. Without this, set_vertex_boundary
    // flags the WRONG engine vertex whenever the mesh is metis-reordered, so
    // pinned cloth corners are not actually held and the sheet collapses.
    // Without a perm, engine == input (identity).
    const int vnum = m_impl->tetMesh.vertexNum;
    if(vertex_index < 0 || vertex_index >= vnum)
        return;
    int engine_idx = vertex_index;
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;  // engine_idx -> input_idx
    if(!perm.empty() && static_cast<int>(perm.size()) >= vnum)
    {
        for(int e = 0; e < vnum; e++)
            if(perm[e] == vertex_index) { engine_idx = e; break; }
    }
    if(engine_idx >= 0 && engine_idx < static_cast<int>(m_impl->tetMesh.boundaryTypies.size()))
        m_impl->tetMesh.boundaryTypies[engine_idx] = boundary_type;
}

int SimEngine::get_abd_body_count() const
{
    return m_impl->tetMesh.abd_fem_count_info.abd_body_num;
}

int SimEngine::get_vertex_count_host() const
{
    return m_impl->tetMesh.vertexNum;
}

void SimEngine::get_vertex_position_host(int idx, double out_xyz[3]) const
{
    // [MAS-perm] idx here is INPUT-mesh order. Resolve via inverse perm:
    // find engine_idx such that perm[engine_idx] == idx. Without perm,
    // identity (engine_idx == idx).
    if(idx < 0 || idx >= m_impl->tetMesh.vertexNum)
    {
        out_xyz[0] = out_xyz[1] = out_xyz[2] = 0.0;
        return;
    }
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    int engine_idx = idx;
    if(!perm.empty() && static_cast<int>(perm.size()) >= m_impl->tetMesh.vertexNum)
    {
        // Linear search; expected use is sparse (one-off lookups). For a
        // batch use case, prefer get_vertex_positions_host below.
        for(int i = 0; i < m_impl->tetMesh.vertexNum; i++)
        {
            if(perm[i] == idx) { engine_idx = i; break; }
        }
    }
    const auto& v = m_impl->tetMesh.vertexes[engine_idx];
    out_xyz[0] = v.x;
    out_xyz[1] = v.y;
    out_xyz[2] = v.z;
}

void SimEngine::get_vertex_positions_host(double* out_xyz, int count) const
{
    int n = std::min(count, static_cast<int>(m_impl->tetMesh.vertexNum));
    if(n <= 0) return;
    // [MAS-perm] tetMesh.vertexes is engine (metis) order; output in input order.
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    bool use_perm = !perm.empty()
                    && static_cast<int>(perm.size()) >= m_impl->tetMesh.vertexNum;
    if(!use_perm)
    {
        for(int i = 0; i < n; i++)
        {
            const auto& v = m_impl->tetMesh.vertexes[i];
            out_xyz[3*i + 0] = v.x; out_xyz[3*i + 1] = v.y; out_xyz[3*i + 2] = v.z;
        }
        return;
    }
    for(int i = 0; i < n; i++)
    {
        const auto& v = m_impl->tetMesh.vertexes[i];
        int j = perm[i];
        if(j < 0 || j >= n) { j = i; }
        out_xyz[3*j + 0] = v.x;
        out_xyz[3*j + 1] = v.y;
        out_xyz[3*j + 2] = v.z;
    }
}

// ---------- apply config to IPC fields ----------
void SimEngine::Impl::apply_config_to_ipc()
{
    ipc.density             = cfg.density;
    ipc.PoissonRate         = cfg.poisson_rate;
    ipc.frictionRate        = cfg.friction_rate;
    ipc.gd_frictionRate     = cfg.gd_friction_rate;
    ipc.clothThickness      = cfg.cloth_thickness;
    ipc.clothYoungModulus   = cfg.cloth_young_modulus;
    ipc.clothPoissonRate    = cfg.cloth_poisson_rate;
    {
        bool nhs = cfg.use_neohookean_shell;
        if(const char* en = getenv("STIFF_NEOHOOKEAN_SHELL"))
            nhs = (atoi(en) != 0);
        ipc.use_neohookean_shell = nhs;
    }
    ipc.bendYoungModulus    = cfg.bend_young_modulus;
    ipc.bendYieldAngle      = cfg.bend_yield_angle;
    ipc.bendPlasticRate     = cfg.bend_plastic_rate;
    {
        bool dih = cfg.use_dihedral_bending || (cfg.bend_yield_angle > 0.0);
        if(const char* ed = getenv("STIFF_DIHEDRAL_BENDING"))
            dih = (atoi(ed) != 0);
        ipc.use_dihedral_bending = dih;
    }
    ipc.bend_phys_scale     = cfg.bend_phys_scale;
    ipc.clothDensity        = cfg.cloth_density;
    ipc.strainRate          = cfg.strain_rate;
    ipc.softMotionRate      = cfg.soft_motion_rate;
    ipc.IPC_dt              = cfg.dt;
    ipc.gravity             = make_double3(cfg.gravity.x(), cfg.gravity.y(), cfg.gravity.z());
    ipc.ground_normal_cfg   = make_double3(cfg.ground_normal.x(), cfg.ground_normal.y(), cfg.ground_normal.z());
    ipc.ground_offset_cfg   = cfg.ground_offset;
    ipc.pcg_threshold       = cfg.pcg_tol;
    ipc.pcg_max_iter_ratio  = cfg.pcg_max_iter_ratio;
    ipc.Newton_solver_threshold = cfg.newton_tol;
    ipc.newton_velocity_tol     = cfg.newton_velocity_tol;   // [uipc-style opt-in]
    ipc.relative_dhat       = cfg.relative_dhat;
    ipc.absolute_dhat       = cfg.absolute_dhat;
    ipc.absolute_epsv       = cfg.absolute_epsv;
    ipc.m_fric_anchor_cfg   = cfg.friction_anchor;
    ipc.m_perbody_kappa_cfg = cfg.per_body_kappa;
    ipc.min_kappa_cfg       = cfg.min_kappa;
    ipc.fixed_kappa_cfg     = cfg.fixed_kappa;
    if(const char* emk = getenv("STIFF_MIN_KAPPA"))
    {
        const double v = atof(emk);
        if(v > 0.0) ipc.min_kappa_cfg = v;
    }
    if(const char* efk = getenv("STIFF_FIXED_KAPPA"))
    {
        const double v = atof(efk);
        if(v > 0.0) ipc.fixed_kappa_cfg = v;
    }
    ipc.YoungModulus        = cfg.young_modulus;
    ipc.pcg_data.P_type     = cfg.preconditioner_type;
    ipc.assets_dir_cfg      = resolved_assets_dir;

    ipc.semi_implicit_enabled  = cfg.semi_implicit_enabled;
    ipc.semi_implicit_beta_tol = cfg.semi_implicit_beta_tol;
    ipc.semi_implicit_min_iter = cfg.semi_implicit_min_iter;
    ipc.newton_iter_cap        = cfg.newton_iter_cap;
    ipc.env_newton_iter_cap    = cfg.env_newton_iter_cap;  // [per-env productization]
    ipc.line_search_max_iter   = cfg.line_search_max_iter;  // [T1]
    ipc.energy_abs_tol         = cfg.energy_abs_tol;
    ipc.energy_rel_tol         = cfg.energy_rel_tol;

    ipc.m_skip_all_collision = cfg.skip_all_collision;
}

// ---------- FEM initialization (from gl_main.cu::initFEM) ----------
void SimEngine::Impl::do_initFEM()
{
    ipc.lengthRateLame = ipc.YoungModulus / (2 * (1 + ipc.PoissonRate));
    ipc.volumeRateLame = ipc.YoungModulus * ipc.PoissonRate
                         / ((1 + ipc.PoissonRate) * (1 - 2 * ipc.PoissonRate));
    ipc.lengthRate   = 4 * ipc.lengthRateLame / 3;
    ipc.volumeRate   = ipc.volumeRateLame + 5 * ipc.lengthRateLame / 6;
    const double nu_cloth = (ipc.clothPoissonRate >= 0.0) ? ipc.clothPoissonRate : ipc.PoissonRate;
    ipc.stretchStiff = ipc.clothYoungModulus / (2 * (1 + nu_cloth));
    {
        const double nu_nh = std::clamp(nu_cloth, -0.99, 0.99);
        ipc.clothMu        = ipc.clothYoungModulus / (2.0 * (1.0 + nu_nh));
        ipc.clothLambda    = ipc.clothYoungModulus * nu_nh / ((1.0 + nu_nh) * (1.0 - nu_nh));
    }
    ipc.bendStiff    = ipc.bendYoungModulus * pow(ipc.clothThickness, 3)
                       / (24 * (1 - nu_cloth * nu_cloth));
    {
        double v = ipc.bend_phys_scale;
        if(const char* bp = getenv("GIPC_BEND_PHYS"))
            v = atof(bp);
        if(v == 1.0)
            v = 3.0 / 3.7;
        ipc.bend_phys_scale = (v > 0.0) ? v : 0.0;
        set_bend_phys_scale(ipc.bend_phys_scale);
        if(ipc.bend_phys_scale > 0.0 && g_gipc_log_level >= 1)
        {
            printf("[bending] discrete-shells hinge weight %.4f |e|^2/A_e (legacy |e|), bendStiff %.4e N m -> plate rigidity ~ %.4e N m\n",
                   ipc.bend_phys_scale, ipc.bendStiff, 2.0 * ipc.bendStiff);
        }
    }
    ipc.shearStiff = 0.03 * ipc.stretchStiff * ipc.strainRate;

    double massSum   = 0;
    double volumeSum = 0;

    for(int i = 0; i < tetMesh.tetrahedraNum; i++)
    {
        __GEIGEN__::Matrix3x3d DM;
        __calculateDms3D_double(tetMesh.vertexes.data(), tetMesh.tetrahedras[i], DM);
        __GEIGEN__::Matrix3x3d DM_inverse;
        __GEIGEN__::__Inverse(DM, DM_inverse);
        double vlm = calculateVolum(tetMesh.vertexes.data(), tetMesh.tetrahedras[i]);

        // [per-body density] per-tet override (<= 0 / absent = global density)
        const double tet_rho = (i < (int)tetMesh.tet_densities.size()
                                && tetMesh.tet_densities[i] > 0.0)
                                   ? tetMesh.tet_densities[i]
                                   : ipc.density;
        tetMesh.masses[tetMesh.tetrahedras[i].x] += vlm * tet_rho / 4;
        tetMesh.masses[tetMesh.tetrahedras[i].y] += vlm * tet_rho / 4;
        tetMesh.masses[tetMesh.tetrahedras[i].z] += vlm * tet_rho / 4;
        tetMesh.masses[tetMesh.tetrahedras[i].w] += vlm * tet_rho / 4;

        massSum += vlm * tet_rho;
        volumeSum += vlm;
        tetMesh.DM_inverse.push_back(DM_inverse);
        tetMesh.volum.push_back(vlm);

        double lrl = tetMesh.vert_youngth_modules[i] / (2 * (1 + ipc.PoissonRate));
        double vrl = tetMesh.vert_youngth_modules[i] * ipc.PoissonRate
                     / ((1 + ipc.PoissonRate) * (1 - 2 * ipc.PoissonRate));
        tetMesh.lengthRate.push_back(4 * lrl / 3);
        tetMesh.volumeRate.push_back(vrl + 5 * lrl / 6);
    }

    for(size_t i = 0; i < tetMesh.triangles.size(); i++)
    {
        __GEIGEN__::Matrix2x2d DM;
        __calculateDm2D_double(tetMesh.vertexes.data(), tetMesh.triangles[i], DM);
        __GEIGEN__::Matrix2x2d DM_inverse;
        __GEIGEN__::__Inverse2x2(DM, DM_inverse);
        double area = calculateArea(tetMesh.vertexes.data(), tetMesh.triangles[i]);
        area *= ipc.clothThickness;
        tetMesh.area.push_back(area);

        // [per-body density] per-triangle override (<= 0 / absent = global cloth_density)
        const double tri_rho = (i < tetMesh.tri_densities.size()
                                && tetMesh.tri_densities[i] > 0.0)
                                   ? tetMesh.tri_densities[i]
                                   : ipc.clothDensity;
        tetMesh.masses[tetMesh.triangles[i].x] += tri_rho * area / 3;
        tetMesh.masses[tetMesh.triangles[i].y] += tri_rho * area / 3;
        tetMesh.masses[tetMesh.triangles[i].z] += tri_rho * area / 3;

        massSum += area * tri_rho;
        volumeSum += area;
        tetMesh.tri_DM_inverse.push_back(DM_inverse);
    }

    tetMesh.meanMass  = massSum / tetMesh.vertexNum;
    tetMesh.meanVolum = volumeSum / tetMesh.vertexNum;
    // [batch-size determinism] meanMass sets κ's scale (suggestKappa ∝ meanMass). The global massSum
    // is a serial FP sum over ALL envs' primitives → varies at ~1e-14 with the env COUNT → seeds κ →
    // chaos-amplifies → env_0 not batch-SIZE invariant. Under STIFF_DECOUPLE_THRESH recompute meanMass
    // (and meanVolum) as the INTENSIVE per-vertex mean of ONE env (all envs identical, env-major
    // contiguous layout) → N-invariant by construction. Falls back to the global mean if ungrouped.
    if(getenv("STIFF_DECOUPLE_THRESH") && !tetMesh.body_groups.empty()
       && (int)tetMesh.point_id_to_body_id.size() == tetMesh.vertexNum)
    {
        // env_0's verts = { v : body_groups[point_id_to_body_id[v]] == 0 }. The vertex layout is NOT
        // env-major contiguous (bodies grouped by type, not env), so we must select by the group map,
        // not by slicing the first block. env_0's per-vertex-mass mean is the intensive κ scale,
        // identical regardless of env count → batch-SIZE invariant.
        double m0 = 0.0;
        long   c0 = 0;
        for(int v = 0; v < tetMesh.vertexNum; v++)
        {
            int b = tetMesh.point_id_to_body_id[v];
            int g = (b >= 0 && b < (int)tetMesh.body_groups.size()) ? tetMesh.body_groups[b] : -1;
            if(g == 0) { m0 += tetMesh.masses[v]; c0++; }
        }
        if(c0 > 0)
        {
            double new_mean = m0 / (double)c0;
            printf("[batch-inv] meanMass env0(group0, %ld verts)=%.17g (global was %.17g)\n",
                   c0, new_mean, tetMesh.meanMass);
            tetMesh.meanMass = new_mean;
        }
    }
}

// ---------- MAS partition (from gl_main.cu::setMAS_partition) ----------
void SimEngine::Impl::do_setMAS_partition()
{
    tetMesh.partId_map_real.resize(tetMesh.part_offset * BANKSIZE, -1);
    tetMesh.real_map_partId.resize(tetMesh.partId.size());
    int index = 0;
    for(size_t i = 0; i < tetMesh.partId.size(); i++)
    {
        tetMesh.partId_map_real[BANKSIZE * tetMesh.partId[i] + index] = static_cast<int>(i);
        index++;
        if(i <= tetMesh.partId.size() - 2)
        {
            if(tetMesh.partId[i + 1] != tetMesh.partId[i])
                index = 0;
        }
    }
    index = 0;
    for(size_t i = 0; i < tetMesh.partId_map_real.size(); i++)
    {
        if(tetMesh.partId_map_real[i] == index)
        {
            tetMesh.real_map_partId[index] = static_cast<int>(i);
            index++;
        }
    }
}

// ---------- Upload all host data to GPU ----------
void SimEngine::Impl::do_upload_to_gpu()
{
    cudaSetDevice(cfg.cuda_device);

    d_tetMesh.Malloc_DEVICE_MEM(tetMesh.vertexNum,
                                tetMesh.tetrahedraNum,
                                tetMesh.triangleNum,
                                tetMesh.softNum,
                                static_cast<int>(tetMesh.tri_edges.size()),
                                tetMesh.abd_fem_count_info.total_body_num());

    auto safe_copy = [](void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
        if(bytes > 0)
            CUDA_SAFE_CALL(cudaMemcpy(dst, src, bytes, kind));
    };

    safe_copy(d_tetMesh.masses, tetMesh.masses.data(),
              tetMesh.vertexNum * sizeof(double), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.apply_gravity, tetMesh.apply_gravity.data(),
              tetMesh.vertexNum * sizeof(int), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.lengthRate, tetMesh.lengthRate.data(),
              tetMesh.tetrahedraNum * sizeof(double), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.volumeRate, tetMesh.volumeRate.data(),
              tetMesh.tetrahedraNum * sizeof(double), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.volum, tetMesh.volum.data(),
              tetMesh.tetrahedraNum * sizeof(double), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.vertexes, tetMesh.vertexes.data(),
              tetMesh.vertexNum * sizeof(double3), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.o_vertexes, tetMesh.vertexes.data(),
              tetMesh.vertexNum * sizeof(double3), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.tetrahedras, tetMesh.tetrahedras.data(),
              tetMesh.tetrahedraNum * sizeof(uint4), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.DmInverses, tetMesh.DM_inverse.data(),
              tetMesh.tetrahedraNum * sizeof(__GEIGEN__::Matrix3x3d), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.BoundaryType, tetMesh.boundaryTypies.data(),
              tetMesh.vertexNum * sizeof(int), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.velocities, tetMesh.velocities.data(),
              tetMesh.vertexNum * sizeof(double3), cudaMemcpyHostToDevice);

    // [per-body friction] expand pending per-body mu overrides into per-vertex
    // device tables. Values are uniform within each body's vertex range, so the
    // within-body metis sort (see stitch note below) cannot misroute them.
    // Nothing pending -> tables stay nullptr -> every friction kernel takes its
    // legacy scalar path (bit-identical to the feature-less build).
    if(!pending_body_mu.empty())
    {
        std::vector<double> h_mu(tetMesh.vertexNum, cfg.friction_rate);
        std::vector<double> h_mu_gd(tetMesh.vertexNum, cfg.gd_friction_rate);
        for(const auto& kv : pending_body_mu)
        {
            const auto& r     = load_records[kv.first];
            const int   v_end = std::min(r.vertex_offset + r.vertex_count,
                                         (int)tetMesh.vertexNum);
            for(int v = r.vertex_offset; v < v_end; ++v)
            {
                h_mu[v] = kv.second.first;
                if(kv.second.second >= 0.0)
                    h_mu_gd[v] = kv.second.second;
            }
        }
        CUDA_SAFE_CALL(cudaMalloc((void**)&ipc.d_vert_mu,
                                  tetMesh.vertexNum * sizeof(double)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&ipc.d_vert_mu_gd,
                                  tetMesh.vertexNum * sizeof(double)));
        safe_copy(ipc.d_vert_mu, h_mu.data(),
                  tetMesh.vertexNum * sizeof(double), cudaMemcpyHostToDevice);
        safe_copy(ipc.d_vert_mu_gd, h_mu_gd.data(),
                  tetMesh.vertexNum * sizeof(double), cudaMemcpyHostToDevice);
        if(g_gipc_log_level >= 1)
            printf("[per-body-friction] %zu bodies overridden (defaults mu=%.3g gd=%.3g)\n",
                   pending_body_mu.size(), cfg.friction_rate, cfg.gd_friction_rate);
    }
    // [MAS stitch index fix] When MAS is active (preconditioner_type != 0), FEM
    // bodies are loaded in metis-SORTED order: engine vertex (off+i) holds INPUT
    // vertex (off + sort_index[i]); vertex_metis_to_input[engine] = input.
    // Stitch springs are added by the user in INPUT-vertex order, so without
    // this translation they pull the WRONG engine vertices -> garbage forces ->
    // Newton never converges (the case_40 MAS-on bug). P_type==0 => perm is
    // identity => skipped (no-op).
    if(cfg.preconditioner_type != 0 && !tetMesh.vertex_metis_to_input.empty()
       && (tetMesh.softNum > 0 || !tetMesh.fem_pin_fem_vertex.empty()))
    {
        const auto& m2i = tetMesh.vertex_metis_to_input;  // engine_idx -> input_idx
        std::vector<int> i2m(m2i.size(), -1);             // input_idx -> engine_idx
        for(int e = 0; e < (int)m2i.size(); e++)
            if(m2i[e] >= 0 && m2i[e] < (int)i2m.size())
                i2m[m2i[e]] = e;
        auto to_engine = [&](int input_id) -> int {
            return (input_id >= 0 && input_id < (int)i2m.size() && i2m[input_id] >= 0)
                       ? i2m[input_id] : input_id;
        };
        if(tetMesh.softNum > 0)
        {
            for(auto& v : tetMesh.targetIndex)
                v = static_cast<uint32_t>(to_engine(static_cast<int>(v)));
            for(auto& v : d_tetMesh.stitch_paired_vertex)  // ABD anchors: identity, safe
                v = to_engine(v);
            if(g_gipc_log_level >= 1)
                printf("[MAS-fix] remapped %d stitch FEM indices input->engine (metis) order\n",
                       tetMesh.softNum);
        }
        // [MAS pin index fix] The FEM-pin APIs (add_fem_pin_to_abd, add_fem_pins_with_local_pos,
        // add_hybrid_fem_body) take INPUT-order vertex ids too, and finalize() builds BoundaryType,
        // the pinned mask and vertex_to_pin_idx from this vector as ENGINE ids: under MAS every pin
        // landed on the wrong gel vertex (lab scene: 500/500 wrong, median 9 mm off). Translate once,
        // in place, before the upload below (reset() rebuilds the host state, so no double apply).
        if(!tetMesh.fem_pin_fem_vertex.empty())
        {
            int changed = 0;
            for(auto& v : tetMesh.fem_pin_fem_vertex)
            {
                const int e = to_engine(v);
                changed += (e != v);
                v = e;
            }
            if(g_gipc_log_level >= 1)
                printf("[MAS-fix] remapped %zu FEM-pin vertex ids input->engine (metis) order (%d changed)\n",
                       tetMesh.fem_pin_fem_vertex.size(), changed);
        }
    }
    safe_copy(d_tetMesh.targetIndex, tetMesh.targetIndex.data(),
              tetMesh.softNum * sizeof(uint32_t), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.targetVert, tetMesh.targetPos.data(),
              tetMesh.softNum * sizeof(double3), cudaMemcpyHostToDevice);

    d_tetMesh.host_target_indices  = tetMesh.targetIndex;
    d_tetMesh.host_target_vertices = tetMesh.targetPos;

    safe_copy(d_tetMesh.triDmInverses, tetMesh.tri_DM_inverse.data(),
              tetMesh.triangleNum * sizeof(__GEIGEN__::Matrix2x2d), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.area, tetMesh.area.data(),
              tetMesh.triangleNum * sizeof(double), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.triangles, tetMesh.triangles.data(),
              tetMesh.triangleNum * sizeof(uint3), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.tri_edges, tetMesh.tri_edges.data(),
              tetMesh.tri_edges.size() * sizeof(uint2), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.tri_edge_adj_vertex, tetMesh.tri_edges_adj_points.data(),
              tetMesh.tri_edges.size() * sizeof(uint2), cudaMemcpyHostToDevice);

    safe_copy(d_tetMesh.body_id_to_boundary_type, tetMesh.body_id_to_is_fixed.data(),
              tetMesh.body_id_to_is_fixed.size() * sizeof(int), cudaMemcpyHostToDevice);
    // [multi-FEM-bodyid] upload per-body FEM flag (size = collision_body_num).
    if(d_tetMesh.body_id_to_is_fem != nullptr && !tetMesh.body_id_to_is_fem.empty())
    {
        safe_copy(d_tetMesh.body_id_to_is_fem, tetMesh.body_id_to_is_fem.data(),
                  tetMesh.body_id_to_is_fem.size() * sizeof(int), cudaMemcpyHostToDevice);
    }
    safe_copy(d_tetMesh.point_id_to_body_id, tetMesh.point_id_to_body_id.data(),
              tetMesh.point_id_to_body_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    safe_copy(d_tetMesh.tet_id_to_body_id, tetMesh.tet_id_to_body_id.data(),
              tetMesh.tet_id_to_body_id.size() * sizeof(int), cudaMemcpyHostToDevice);

    // Motor params
    if(!tetMesh.body_motor_infos.empty())
    {
        int bodyNum = static_cast<int>(tetMesh.body_motor_infos.size());
        std::vector<double> motor_params(bodyNum * 5, 0.0);
        for(int i = 0; i < bodyNum; i++)
        {
            auto& mi                = tetMesh.body_motor_infos[i];
            motor_params[i * 5 + 0] = mi.axis_x;
            motor_params[i * 5 + 1] = mi.axis_y;
            motor_params[i * 5 + 2] = mi.axis_z;
            motor_params[i * 5 + 3] = mi.speed;
            motor_params[i * 5 + 4] = mi.strength;
        }
        safe_copy(d_tetMesh.body_motor_params, motor_params.data(),
                  bodyNum * 5 * sizeof(double), cudaMemcpyHostToDevice);
    }

    // Collision exclusion matrix
    if(::g_gipc_log_level >= 1) printf("[CollisionExclusion] pairs=%d, collision_body_num=%d\n",
           (int)tetMesh.collision_exclusion_pairs.size(), d_tetMesh.collision_body_num);
    const bool groups_declared = !tetMesh.body_groups.empty();
    bool       have_groups     = false;
    int        active_group_count = 0;
    if(groups_declared)
    {
        const int body_count = d_tetMesh.collision_body_num;
        if((int)tetMesh.body_groups.size() != body_count)
            throw std::invalid_argument(
                "set_body_groups: expected exactly " + std::to_string(body_count)
                + " group ids (one per collision body), got "
                + std::to_string(tetMesh.body_groups.size()));

        std::vector<int> seen(device_TetraData::kGroupSlotCapacity, 0);
        bool has_wildcard = false;
        for(int body = 0; body < body_count; ++body)
        {
            int group = tetMesh.body_groups[body];
            if(group < -1 || group >= device_TetraData::kGroupSlotCapacity)
                throw std::invalid_argument(
                    "set_body_groups: group id for body " + std::to_string(body)
                    + " must be -1 or in [0, "
                    + std::to_string(device_TetraData::kGroupSlotCapacity)
                    + "), got " + std::to_string(group));
            if(group < 0)
            {
                has_wildcard = true;
                continue;
            }
            seen[group] = 1;
            active_group_count = std::max(active_group_count, group + 1);
        }
        for(int group = 0; group < active_group_count; ++group)
            if(!seen[group])
                throw std::invalid_argument(
                    "set_body_groups: active group ids must be dense [0, N); missing group "
                    + std::to_string(group));

        const bool isolated_features = getenv("STIFF_PERENV_BVH")
                                    || getenv("STIFF_PERENV_ALPHA")
                                    || getenv("STIFF_PERGROUP_KAPPA")
                                    || getenv("STIFF_SEGMENTED_PCG")
                                    || getenv("STIFF_DECOUPLE_THRESH");
        if(isolated_features && (active_group_count == 0 || has_wildcard))
            throw std::invalid_argument(
                "isolated/strict mode requires every collision body to have a non-negative "
                "dense group id; wildcard group -1 is only supported by merged mode");
        have_groups = active_group_count > 0;
    }
    d_tetMesh.h_group_count = active_group_count;
    ipc.m_active_group_count = active_group_count;
    if((!tetMesh.collision_exclusion_pairs.empty() || have_groups)
       && d_tetMesh.collision_body_num > 0)
    {
        int N = d_tetMesh.collision_body_num;
        std::vector<int> host_matrix(N * N, 0);
        for(auto& [a, b] : tetMesh.collision_exclusion_pairs)
        {
            if(a >= 0 && a < N && b >= 0 && b < N)
            {
                host_matrix[a * N + b] = 1;
                host_matrix[b * N + a] = 1;
            }
        }
        // [multi-env] Exclude all cross-group body pairs (both groups >= 0).
        // Guarantees envs never interact regardless of spatial proximity; the
        // existing _is_collision_excluded reads this matrix in every narrow-phase
        // pair-build path, so cross-env candidates are dropped before buffering.
        int n_xgrp = 0;
        if(have_groups)
        {
            const auto& grp = tetMesh.body_groups;
            for(int i = 0; i < N; ++i)
            {
                int gi = (i < (int)grp.size()) ? grp[i] : -1;
                if(gi < 0) continue;
                for(int j = i + 1; j < N; ++j)
                {
                    int gj = (j < (int)grp.size()) ? grp[j] : -1;
                    if(gj < 0 || gj == gi) continue;
                    host_matrix[i * N + j] = 1;
                    host_matrix[j * N + i] = 1;
                    ++n_xgrp;
                }
            }
        }
        safe_copy(d_tetMesh.collision_skip_matrix, host_matrix.data(),
                  N * N * sizeof(int), cudaMemcpyHostToDevice);
        if(::g_gipc_log_level >= 1) printf("[CollisionExclusion] Uploaded %dx%d exclusion matrix (%d pairs + %d cross-group)\n",
               N, N, (int)tetMesh.collision_exclusion_pairs.size(), n_xgrp);
    }

    // [multi-env P2a] upload the group-id substrate (d_body_to_group +
    // d_point_to_group). Foundation for per-group contact segmentation (P2b) and
    // the per-env block-diagonal solve (P3). Default stays -1 (wildcard) when no
    // groups set -> single-env behaviour unchanged.
    if(have_groups && d_tetMesh.collision_body_num > 0)
    {
        d_tetMesh.h_groups_present = true;   // [N=1 guard] per-env machinery master key
        int N = d_tetMesh.collision_body_num;
        std::vector<int> bg(N, -1);
        for(int i = 0; i < N && i < (int)tetMesh.body_groups.size(); ++i)
            bg[i] = tetMesh.body_groups[i];
        safe_copy(d_tetMesh.d_body_to_group, bg.data(),
                  N * sizeof(int), cudaMemcpyHostToDevice);
        const auto& pt2body = tetMesh.point_id_to_body_id;
        std::vector<int> pg(pt2body.size(), -1);
        std::map<int,int> grp_vcount;
        for(size_t v = 0; v < pt2body.size(); ++v)
        {
            int b = pt2body[v];
            int g = (b >= 0 && b < N) ? bg[b] : -1;
            pg[v] = g; grp_vcount[g]++;
        }
        safe_copy(d_tetMesh.d_point_to_group, pg.data(),
                  pg.size() * sizeof(int), cudaMemcpyHostToDevice);
        if(::g_gipc_log_level >= 1)
        {
            printf("[multi-env P2a] group substrate uploaded: %d bodies, %zu verts; per-group vert counts:",
                   N, pt2body.size());
            for(auto& [g, c] : grp_vcount) printf(" g%d=%d", g, c);
            printf("\n");
        }
        // [multi-env P2a] block-level group map (the per-env PCG-reduction key).
        // Block layout: [0, abd_body_num*4) ABD (block b -> body b/4); then
        // fem_point_num FEM blocks (block abd_dofs+j -> vertex fem_point_offset+j).
        const auto& ci = tetMesh.abd_fem_count_info;
        int abd_dofs = (int)ci.abd_body_num * 4;
        int nblk = abd_dofs + (int)ci.fem_point_num;
        std::vector<int> dg(nblk, -1);
        std::map<int,int> grp_bcount;
        for(int b = 0; b < abd_dofs; ++b)
        {
            int body = b / 4;
            int g = (body >= 0 && body < N) ? bg[body] : -1;
            dg[b] = g; grp_bcount[g]++;
        }
        for(int j = 0; j < (int)ci.fem_point_num; ++j)
        {
            int v = (int)ci.fem_point_offset + j;
            int g = (v >= 0 && v < (int)pg.size()) ? pg[v] : -1;
            dg[abd_dofs + j] = g; grp_bcount[g]++;
        }
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.d_dof_to_group, nblk * sizeof(int)));
        safe_copy(d_tetMesh.d_dof_to_group, dg.data(), nblk * sizeof(int), cudaMemcpyHostToDevice);
        d_tetMesh.dof_block_count = nblk;
        if(::g_gipc_log_level >= 1)
        {
            printf("[multi-env P2a] dof_to_group: %d blocks (%d ABD + %d FEM); per-group block counts:",
                   nblk, abd_dofs, (int)ci.fem_point_num);
            for(auto& [g, c] : grp_bcount) printf(" g%d=%d", g, c);
            printf("\n");
        }
    }

    // Ground skip
    if(!tetMesh.ground_collision_skip_body_ids.empty() && d_tetMesh.collision_body_num > 0)
    {
        int N = d_tetMesh.collision_body_num;
        std::vector<int> host_flags(N, 0);
        for(int bid : tetMesh.ground_collision_skip_body_ids)
        {
            if(bid >= 0 && bid < N)
                host_flags[bid] = 1;
        }
        safe_copy(d_tetMesh.ground_skip_body, host_flags.data(),
                  N * sizeof(int), cudaMemcpyHostToDevice);
        ipc._ground_skip_body  = d_tetMesh.ground_skip_body;
        ipc._ground_body_count = N;
    }

    // BVH-skip optimization (audit/perf-bvh-skip-isolated): mark "isolated"
    // bodies via the diagonal of collision_skip_matrix. Body i is isolated iff
    // ground_skip_body[i]==1 AND all off-diagonal cells in row i are 1.
    // Kernels detect this with a single matrix lookup at thread entry.
    //
    // Toggle: BVHSKIP2=0 disables this (and #3, since #3 piggy-backs on the
    // same isolation flag). Use to measure #1-only baseline.
    const char* bvhskip2_env_local = std::getenv("BVHSKIP2");
    bool bvhskip2_enabled_local = (bvhskip2_env_local == nullptr) || (std::string(bvhskip2_env_local) != "0");
    if(!bvhskip2_enabled_local) {
        if(::g_gipc_log_level >= 1) printf("[BVHSkip#2] DISABLED via BVHSKIP2=0 (kernels see no isolated diag bits)\n");
    }
    if(bvhskip2_enabled_local && d_tetMesh.collision_body_num > 0)
    {
        int N = d_tetMesh.collision_body_num;
        std::vector<int> ground_flags(N, 0);
        for(int bid : tetMesh.ground_collision_skip_body_ids)
            if(bid >= 0 && bid < N) ground_flags[bid] = 1;
        std::vector<int> matrix(N * N, 0);
        for(auto& [a, b] : tetMesh.collision_exclusion_pairs)
            if(a >= 0 && a < N && b >= 0 && b < N) {
                matrix[a*N+b] = 1; matrix[b*N+a] = 1;
            }
        int n_iso = 0;
        for(int i = 0; i < N; ++i) {
            if(!ground_flags[i]) continue;
            bool all_excluded = true;
            for(int j = 0; j < N; ++j) {
                if(i == j) continue;
                if(matrix[i*N+j] == 0) { all_excluded = false; break; }
            }
            if(all_excluded) {
                int one = 1;
                CUDA_SAFE_CALL(cudaMemcpy(d_tetMesh.collision_skip_matrix + i*N + i,
                                          &one, sizeof(int), cudaMemcpyHostToDevice));
                n_iso++;
            }
        }
        if(::g_gipc_log_level >= 1) printf("[BVHSkip] %d/%d bodies fully isolated → diag[i][i]=1 short-circuit set\n",
               n_iso, N);
    }

    // Stitch springs
    if(tetMesh.softNum > 0 && !d_tetMesh.stitch_paired_vertex.empty())
    {
        safe_copy(d_tetMesh.d_stitch_paired_vertex, d_tetMesh.stitch_paired_vertex.data(),
                  tetMesh.softNum * sizeof(int), cudaMemcpyHostToDevice);
        safe_copy(d_tetMesh.d_stitch_rest_offset, d_tetMesh.stitch_rest_offset.data(),
                  tetMesh.softNum * sizeof(double3), cudaMemcpyHostToDevice);
        safe_copy(d_tetMesh.d_stitch_abd_body_id, d_tetMesh.stitch_abd_body_id.data(),
                  tetMesh.softNum * sizeof(int), cudaMemcpyHostToDevice);
        ipc.m_d_stitch_paired_vertex = d_tetMesh.d_stitch_paired_vertex;
        ipc.m_d_stitch_rest_offset   = d_tetMesh.d_stitch_rest_offset;
        ipc.m_d_stitch_abd_body_id   = d_tetMesh.d_stitch_abd_body_id;
    }

    // [FEM-pin / M1 substitution] Hard-constraint pin arrays.
    // Each pin: FEM vertex idx + ABD body id + local position in ABD rest frame.
    // The local position is computed from the world-frame offset given to
    // add_fem_pin_to_abd, transformed back through R_finalize^{-1}.
    int n_pins = static_cast<int>(tetMesh.fem_pin_fem_vertex.size());
    if(n_pins > 0)
    {
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.d_fem_pin_fem_vertex,
                                  n_pins * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.d_fem_pin_abd_body_id,
                                  n_pins * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.d_fem_pin_abd_local_pos,
                                  n_pins * sizeof(double3)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.d_fem_pin_abd_anchor,
                                  n_pins * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.d_fem_pin_rest_offset,
                                  n_pins * sizeof(double3)));
        d_tetMesh.n_fem_pins = n_pins;

        safe_copy(d_tetMesh.d_fem_pin_fem_vertex, tetMesh.fem_pin_fem_vertex.data(),
                  n_pins * sizeof(int), cudaMemcpyHostToDevice);
        safe_copy(d_tetMesh.d_fem_pin_abd_body_id, tetMesh.fem_pin_abd_body_id.data(),
                  n_pins * sizeof(int), cudaMemcpyHostToDevice);
        // (abd_local_pos transform is done later in SimEngine::finalize after ABD q init)
        safe_copy(d_tetMesh.d_fem_pin_abd_anchor, tetMesh.fem_pin_abd_anchor.data(),
                  n_pins * sizeof(int), cudaMemcpyHostToDevice);
        safe_copy(d_tetMesh.d_fem_pin_rest_offset, tetMesh.fem_pin_rest_offset.data(),
                  n_pins * sizeof(double3), cudaMemcpyHostToDevice);
        printf("[FEM-pin] allocated %d hard-constraint pins (local_pos transform deferred to finalize)\n", n_pins);
    }
}

// ---------- BVH + solver init ----------
void SimEngine::Impl::do_init_bvh_and_solver()
{
    cudaSetDevice(cfg.cuda_device);
    cudaDeviceSynchronize();

    ipc.vertexNum      = tetMesh.vertexNum;
    ipc.tetrahedraNum  = tetMesh.tetrahedraNum;
    ipc._vertexes      = d_tetMesh.vertexes;
    ipc._rest_vertexes = d_tetMesh.rest_vertexes;
    ipc.surf_vertexNum = static_cast<uint32_t>(tetMesh.surfVerts.size());
    ipc.surface_Num    = static_cast<uint32_t>(tetMesh.surface.size());
    ipc.edge_Num       = static_cast<uint32_t>(tetMesh.surfEdges.size());
    ipc.tri_edge_num   = static_cast<uint32_t>(tetMesh.tri_edges.size());

    if(ipc.m_skip_all_collision)
    {
        ipc.MAX_CCD_COLLITION_PAIRS_NUM = 1;
        ipc.MAX_COLLITION_PAIRS_NUM     = 1;
    }
    else
    {
        ipc.MAX_CCD_COLLITION_PAIRS_NUM =
            static_cast<int>(
                1 * cfg.collision_detection_buff_scale
                * (((double)(ipc.surface_Num * 15 + ipc.edge_Num * 10))
                   * std::max((ipc.IPC_dt / 0.01), 2.0)));
        ipc.MAX_COLLITION_PAIRS_NUM =
            static_cast<int>(
                (ipc.surf_vertexNum * 3 + ipc.edge_Num * 2)
                * 3 * cfg.collision_detection_buff_scale);
    }

    if(::g_gipc_log_level >= 1) printf("[SimEngine] collision_detection_buff_scale=%.1f  MAX_CCD_PAIRS=%d  MAX_PAIRS=%d\n",
           cfg.collision_detection_buff_scale,
           ipc.MAX_CCD_COLLITION_PAIRS_NUM,
           ipc.MAX_COLLITION_PAIRS_NUM);

    ipc.triangleNum = tetMesh.triangleNum;
    ipc.targetVert  = d_tetMesh.targetVert;
    ipc.targetInd   = d_tetMesh.targetIndex;
    ipc.softNum     = tetMesh.softNum;

    ipc.abd_fem_count_info    = tetMesh.abd_fem_count_info;
    ipc.num_joint_constraints = static_cast<int>(tetMesh.joint_constraints.size());

    std::cout << "[SimEngine] BVH init: verts=" << ipc.vertexNum
              << " surface=" << ipc.surface_Num
              << " edges=" << ipc.edge_Num
              << " surf_verts=" << ipc.surf_vertexNum
              << std::endl;
    std::cout.flush();

    ipc.MALLOC_DEVICE_MEM();

    if(ipc.surface_Num > 0)
        CUDA_SAFE_CALL(cudaMemcpy(ipc._faces, tetMesh.surface.data(),
                                  ipc.surface_Num * sizeof(uint3), cudaMemcpyHostToDevice));
    if(ipc.edge_Num > 0)
        CUDA_SAFE_CALL(cudaMemcpy(ipc._edges, tetMesh.surfEdges.data(),
                                  ipc.edge_Num * sizeof(uint2), cudaMemcpyHostToDevice));
    if(ipc.surf_vertexNum > 0)
        CUDA_SAFE_CALL(cudaMemcpy(ipc._surfVerts, tetMesh.surfVerts.data(),
                                  ipc.surf_vertexNum * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // [multi-FEM-bodyid] hand the per-body FEM flag table to GIPC so the
    // narrow-phase / sanity-check kernels can distinguish FEM vs ABD
    // without the legacy "_bodyId == -1" sentinel. Must be set BEFORE
    // initBVH() so bvh_f/bvh_e read a non-null pointer.
    ipc._body_id_to_is_fem  = d_tetMesh.body_id_to_is_fem;
    ipc.initBVH(d_tetMesh.BoundaryType, d_tetMesh.point_id_to_body_id,
                d_tetMesh.collision_skip_matrix, d_tetMesh.collision_body_num);
    ipc._point_body_id      = d_tetMesh.point_id_to_body_id;

    // BVH-skip #3 wiring is deferred until after ipc.init() — see "[BVHSkip#3-WIRE]" marker.

    // MAS preconditioner setup (must run even for pure-ABD scenes, matching gl_main.cu)
    if(ipc.pcg_data.P_type)
    {
        int neighborListSize = tetMesh.getVertNeighbors();
        // [per-env MAS] #envs = #body groups. The MAS aggregation uses this to keep each env's
        // clusters in BANKSIZE-aligned banks at every level (intra-env preconditioner). MUST be
        // set BEFORE initPreconditioner_Neighbor: the hierarchy depth (computeNumLevels) is
        // derived from the PER-ENV node count so it cannot vary with batch size N.
        //
        // HOMOGENEITY GUARD: the segmentation maps env e to warps [e*wpe,(e+1)*wpe), which is
        // only valid when the FEM vertices are env-major contiguous AND every env owns the same
        // vertex count ("warpNum % n_env == 0" alone is NOT sufficient — equal totals can hide
        // unequal groups). Heterogeneous/interleaved scenes fall back to the global hierarchy
        // (m_numEnvs=1, exact v0.8.4.1 topology). Cap 4096 = d_envBase/d_envStart scratch size.
        {
            int  ge   = std::max(1, d_tetMesh.h_group_count);
            bool homo = ge > 1 && ge <= 4096;
            if(homo)
            {
                const int nFem = ipc.vertexNum - tetMesh.abd_vertexOffset;
                if(nFem % ge != 0)
                    homo = false;
                else
                {
                    const int per = nFem / ge;
                    for(int v = 0; v < nFem && homo; v++)
                    {
                        const int gv = tetMesh.abd_vertexOffset + v;
                        const int b  = (gv < (int)tetMesh.point_id_to_body_id.size())
                                           ? tetMesh.point_id_to_body_id[gv] : -1;
                        const int g  = (b >= 0 && b < (int)tetMesh.body_groups.size())
                                           ? tetMesh.body_groups[b] : -1;
                        if(g != v / per)   // env-major contiguity + equal size, one test
                            homo = false;
                    }
                }
                // BANK-level homogeneity: the segmentation unit is the MAS
                // bank (METIS partition), not the vertex. Equal vertex counts
                // do NOT imply equal partition counts (nPart follows graph
                // structure), so verify from the actual partId: every bank
                // single-group, group bank-ranges contiguous, equal banks per
                // group. Anything else -> global hierarchy.
                if(homo)
                {
                    if((int)tetMesh.partId.size() != nFem || tetMesh.part_offset <= 0)
                        homo = false;   // no/partial partition data: cannot prove bank layout
                    else
                    {
                        std::vector<int> bank_group(tetMesh.part_offset, -1);
                        for(int v = 0; v < nFem && homo; v++)
                        {
                            const int bk = (int)tetMesh.partId[v];
                            const int gv = tetMesh.abd_vertexOffset + v;
                            const int bd = tetMesh.point_id_to_body_id[gv];
                            const int g  = tetMesh.body_groups[bd];
                            if(bk < 0 || bk >= tetMesh.part_offset)
                                homo = false;
                            else if(bank_group[bk] == -1)
                                bank_group[bk] = g;
                            else if(bank_group[bk] != g)
                                homo = false;   // one bank spans two envs
                        }
                        if(homo && tetMesh.part_offset % ge != 0)
                            homo = false;       // unequal bank counts per env
                        if(homo)
                        {
                            const int bpe = tetMesh.part_offset / ge;
                            for(int bk = 0; bk < tetMesh.part_offset && homo; bk++)
                                if(bank_group[bk] != bk / bpe)
                                    homo = false;   // non-contiguous / unequal ranges
                        }
                    }
                }
            }
            ipc.pcg_data.MP.m_numEnvs = homo ? std::max(1, d_tetMesh.h_group_count) : 1;
            if(d_tetMesh.h_group_count > 1 && !homo)
                printf("[per-env MAS] heterogeneous/non-contiguous FEM groups -> global "
                       "MAS hierarchy (segmentation disabled)\n");
        }
        ipc.pcg_data.MP.initPreconditioner_Neighbor(
            ipc.vertexNum - tetMesh.abd_vertexOffset,
            tetMesh.abd_vertexOffset,
            neighborListSize,
            ipc._collisonPairs,
            tetMesh.part_offset * BANKSIZE);

        ipc.pcg_data.MP.neighborListSize = neighborListSize;

        if(neighborListSize > 0)
        {
            CUDA_SAFE_CALL(cudaMemcpy(ipc.pcg_data.MP.d_neighborListInit,
                                      tetMesh.neighborList.data(),
                                      neighborListSize * sizeof(unsigned int),
                                      cudaMemcpyHostToDevice));
            CUDA_SAFE_CALL(cudaMemcpy(ipc.pcg_data.MP.d_neighborStart,
                                      tetMesh.neighborStart.data(),
                                      (ipc.vertexNum - tetMesh.abd_vertexOffset) * sizeof(unsigned int),
                                      cudaMemcpyHostToDevice));
            CUDA_SAFE_CALL(cudaMemcpy(ipc.pcg_data.MP.d_neighborNumInit,
                                      tetMesh.neighborNum.data(),
                                      (ipc.vertexNum - tetMesh.abd_vertexOffset) * sizeof(unsigned int),
                                      cudaMemcpyHostToDevice));
        }

        if(!tetMesh.partId_map_real.empty())
        {
            CUDA_SAFE_CALL(cudaMemcpy(ipc.pcg_data.MP.d_partId_map_real,
                                      tetMesh.partId_map_real.data(),
                                      tetMesh.part_offset * BANKSIZE * sizeof(int),
                                      cudaMemcpyHostToDevice));
            CUDA_SAFE_CALL(cudaMemcpy(ipc.pcg_data.MP.d_real_map_partId,
                                      tetMesh.real_map_partId.data(),
                                      tetMesh.real_map_partId.size() * sizeof(int),
                                      cudaMemcpyHostToDevice));
        }

        ipc.pcg_data.MP.initPreconditioner_Matrix();
    }

    // Copy rest vertices
    CUDA_SAFE_CALL(cudaMemcpy(d_tetMesh.rest_vertexes,
                              d_tetMesh.o_vertexes,
                              ipc.vertexNum * sizeof(double3),
                              cudaMemcpyDeviceToDevice));

    if(!tetMesh.tri_edges.empty())
    {
        std::vector<double3> rest_verts_host(ipc.vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(rest_verts_host.data(),
                                  d_tetMesh.rest_vertexes,
                                  ipc.vertexNum * sizeof(double3),
                                  cudaMemcpyDeviceToHost));
#ifdef USE_QUADRATIC_BENDING
        {
            std::vector<Eigen::Matrix4d> Q_host(tetMesh.tri_edges.size());
            PrepareQuadBendingQ(rest_verts_host.data(),
                                tetMesh.tri_edges.data(),
                                tetMesh.tri_edges_adj_points.data(),
                                tetMesh.tri_edges.size(),
                                Q_host.data());
            CUDA_SAFE_CALL(cudaMemcpy(d_tetMesh.quad_bending_Q,
                                      Q_host.data(),
                                      tetMesh.tri_edges.size() * sizeof(Eigen::Matrix4d),
                                      cudaMemcpyHostToDevice));
        }
#endif
        if(d_tetMesh.d_hinge_rest_info)
        {
            std::vector<double3> rest_info_host(tetMesh.tri_edges.size());
            PrepareDihedralRestInfo(rest_verts_host.data(),
                                    tetMesh.tri_edges.data(),
                                    tetMesh.tri_edges_adj_points.data(),
                                    tetMesh.tri_edges.size(),
                                    rest_info_host.data());
            CUDA_SAFE_CALL(cudaMemcpy(d_tetMesh.d_hinge_rest_info,
                                      rest_info_host.data(),
                                      tetMesh.tri_edges.size() * sizeof(double3),
                                      cudaMemcpyHostToDevice));
        }
    }

    ipc.buildBVH();
    ipc.setup_surface_mesh_bodies(tetMesh);
    // [P1 triplet-margin] The internal-triplet margin (cfg.triplet_internal_margin,
    // default 32) only exists to reserve headroom for the M3.5 hybrid FEM-ABD pin
    // chain-rule Hessian expansion, which is gated by n_fem_pins>0 (see GIPC.cu M3.5
    // block). For scenes WITHOUT FEM pins the internal Hessian-triplet count is exact
    // (fixed by mesh topology), so margin=1 is sufficient and safe — and it avoids
    // over-allocating the global triplet buffer by up to 32x. Verified: cp-stats shows
    // "ext used 0 / cap 0" for non-hybrid scenes. Hybrid scenes keep the full margin.
    ipc.m_triplet_internal_margin =
        (d_tetMesh.n_fem_pins > 0) ? cfg.triplet_internal_margin : 1.0;
    // [env-scale convergence] per-env world-space bbox diag^2 (+ avg over active envs), once.
    // Derive it from the finalized device state so every import path uses the positions actually
    // consumed by the solver. This is the complete environment scale and need not equal the
    // contact BVH's bboxDiagSize2 (for example, a robot may extend beyond its active contact BVH).
    // Wildcard (-1) verts belong to no env and do not shape any env's scale.
    if(d_tetMesh.h_groups_present
       && (int)tetMesh.point_id_to_body_id.size() == (int)tetMesh.vertexes.size())
    {
        const int NG = d_tetMesh.h_group_count;
        std::vector<double3> lo(NG, make_double3(1e300, 1e300, 1e300));
        std::vector<double3> hi(NG, make_double3(-1e300, -1e300, -1e300));
        std::vector<int>     cnt(NG, 0);
        std::vector<double3> world_vertexes(ipc.vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(world_vertexes.data(), d_tetMesh.vertexes,
                                  ipc.vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
        const auto& p2b = tetMesh.point_id_to_body_id;
        const auto& bg  = tetMesh.body_groups;
        for(size_t v = 0; v < tetMesh.vertexes.size(); ++v)
        {
            int b = p2b[v];
            int g = (b >= 0 && b < (int)bg.size()) ? bg[b] : -1;
            if(g < 0 || g >= NG) continue;
            const auto& P = world_vertexes[v];
            lo[g].x = std::min(lo[g].x, P.x); hi[g].x = std::max(hi[g].x, P.x);
            lo[g].y = std::min(lo[g].y, P.y); hi[g].y = std::max(hi[g].y, P.y);
            lo[g].z = std::min(lo[g].z, P.z); hi[g].z = std::max(hi[g].z, P.z);
            cnt[g]++;
        }
        ipc.h_env_bbox2.assign(NG, 0.0);
        double sum = 0.0; int nact = 0;
        for(int g = 0; g < NG; ++g)
        {
            if(cnt[g] <= 0) continue;
            double dx = hi[g].x - lo[g].x, dy = hi[g].y - lo[g].y, dz = hi[g].z - lo[g].z;
            ipc.h_env_bbox2[g] = dx * dx + dy * dy + dz * dz;
            sum += ipc.h_env_bbox2[g]; ++nact;
        }
        ipc.m_avg_env_bbox2 = (nact > 0) ? (sum / nact) : 0.0;
        if(!ipc.d_env_bbox2)
            CUDA_SAFE_CALL(cudaMalloc((void**)&ipc.d_env_bbox2, NG * sizeof(double)));
        CUDA_SAFE_CALL(cudaMemcpy(ipc.d_env_bbox2, ipc.h_env_bbox2.data(),
                                  NG * sizeof(double), cudaMemcpyHostToDevice));
        if(::g_gipc_log_level >= 1)
            printf("[env-scale] per-env bbox: active=%d avg_diag2=%.6g (env0=%.6g)\n",
                   nact, ipc.m_avg_env_bbox2, ipc.h_env_bbox2[0]);
    }
    // [kappa scale] tetMesh.meanMass (total lumped vertex mass / vertex count) sets the adaptive
    // barrier-stiffness bounds: suggestKappa and upperBoundKappa are proportional to it, and kappa
    // sits at the upper bound most of the time in contact-rich scenes. ABD surface vertices carry
    // no lumped mass, so the value falls with their count: refining a rigid collision mesh alone
    // lowered it x0.806 in the lab scene and softened every contact (beaker E* 61.3 -> 54.7 MPa).
    // cfg.kappa_mean_mass > 0 pins the scale explicitly; the mass-bearing mean is printed so a
    // scene can adopt the tessellation-invariant value if it wants to.
    {
        const int n_scan = liquid ? liquid->node_slot_base : tetMesh.vertexNum;
        double    mb_sum = 0.0;
        long      mb_n   = 0;
        for(int v = 0; v < n_scan && v < (int)tetMesh.masses.size(); ++v)
            if(tetMesh.masses[v] > 0.0) { mb_sum += tetMesh.masses[v]; ++mb_n; }
        if(::g_gipc_log_level >= 1)
            printf("[kappa-scale] meanMass %.17g over %d vertices (mass-bearing: %ld vertices, mean %.17g)%s\n",
                   tetMesh.meanMass, n_scan, mb_n, mb_n ? mb_sum / (double)mb_n : 0.0,
                   cfg.kappa_mean_mass > 0.0 ? " -> pinned by kappa_mean_mass" : "");
        if(cfg.kappa_mean_mass > 0.0)
            tetMesh.meanMass = cfg.kappa_mean_mass;
    }
    ipc.init(tetMesh.meanMass, tetMesh.meanVolum, tetMesh.minConer, tetMesh.maxConer,
             cfg.linear_system_buff_scale);

    // [per-body / per-pair contact stiffness] Build per-collision-body mean vertex mass,
    // role (0=Fixed/Motor ABD, 1=Free ABD, 2=FEM/cloth), and optional user contact_tabular overrides.
    if(d_tetMesh.collision_body_num > 0)
    {
        const int N = d_tetMesh.collision_body_num;
        std::vector<double> body_mass_sum(N, 0.0);
        std::vector<int>    body_mass_cnt(N, 0);
        for(int v = 0; v < tetMesh.vertexNum && v < (int)tetMesh.point_id_to_body_id.size(); ++v)
        {
            const int b = tetMesh.point_id_to_body_id[v];
            if(b < 0 || b >= N) continue;
            const double mv = (v < (int)tetMesh.masses.size()) ? tetMesh.masses[v] : 0.0;
            if(mv > 0.0)
            {
                body_mass_sum[b] += mv;
                body_mass_cnt[b] += 1;
            }
        }
        std::vector<int> body_has_shell(N, 0);
        for(const auto& tri : tetMesh.triangles)
        {
            if((int)tri.x >= 0 && (int)tri.x < (int)tetMesh.point_id_to_body_id.size())
            {
                const int b = tetMesh.point_id_to_body_id[tri.x];
                if(b >= 0 && b < N)
                    body_has_shell[b] = 1;
            }
        }
        std::vector<double> body_mean_mass(N, tetMesh.meanMass);
        std::vector<int>    body_role(N, 1);
        for(int b = 0; b < N; ++b)
        {
            if(body_mass_cnt[b] > 0)
                body_mean_mass[b] = body_mass_sum[b] / (double)body_mass_cnt[b];
            const bool is_fem = (b < (int)tetMesh.body_id_to_is_fem.size()) && (tetMesh.body_id_to_is_fem[b] != 0);
            if(is_fem)
            {
                // Automatic mass-adaptive kappa targets 2D codimensional cloth/shell bodies (role=2);
                // 3D volumetric tet FEM soft grippers keep full normal grasp stiffness (role=1) unless overridden.
                body_role[b] = body_has_shell[b] ? 2 : 1;
            }
            else
            {
                const BodyBoundaryType btype = (b < (int)tetMesh.body_id_to_is_fixed.size())
                                             ? tetMesh.body_id_to_is_fixed[b]
                                             : BodyBoundaryType::Free;
                body_role[b] = (btype != BodyBoundaryType::Free) ? 0 : 1;
            }
        }

        auto rec_to_col_body = [&](int rec_idx) -> int {
            if(rec_idx < 0 || rec_idx >= (int)load_records.size()) return -1;
            const auto& r = load_records[rec_idx];
            if(r.vertex_count <= 0 || r.vertex_offset < 0 || r.vertex_offset >= (int)tetMesh.point_id_to_body_id.size())
                return -1;
            return tetMesh.point_id_to_body_id[r.vertex_offset];
        };

        std::vector<double> user_bk(N, 1.0);
        std::vector<double> user_gdk(N, -1.0);
        for(const auto& kv : pending_body_kappa)
        {
            const int cb = rec_to_col_body(kv.first);
            if(cb >= 0 && cb < N)
            {
                user_bk[cb]  = kv.second.first;
                user_gdk[cb] = kv.second.second;
            }
        }
        std::vector<GIPC::PairKappaEntry> user_pk;
        for(const auto& e : pending_pair_kappa)
        {
            const int ca = rec_to_col_body(e.body_a);
            const int cb = rec_to_col_body(e.body_b);
            if(ca >= 0 && ca < N && cb >= 0 && cb < N)
                user_pk.push_back(GIPC::PairKappaEntry{ca, cb, e.scale});
        }
        const bool has_user_ov = !pending_body_kappa.empty() || !user_pk.empty();
        ipc.setupPerBodyKappa(N, body_mean_mass, body_role, user_bk, user_gdk, user_pk, has_user_ov);
    }

    // [BVHSkip#3-WIRE] Wire _active_idx now that ipc.init() has captured the
    // full-scene bbox into bboxDiagSize2/dHat. Subsequent buildBVH() in step()
    // uses the indirect (filtered) path. (Wiring before ipc.init() shrinks the
    // scene bbox to active leaves only → dHat too small → cloth self-intersect.)
    //
    // Toggle: BVHSKIP3=0 disables (BVH still uses default path, only #1+#2 active).
    // Note: requires BVHSKIP2=1 — #3 reuses the isolation set from #2; if #2
    // is disabled there are no diag bits to read.
    {
        const char* bvhskip3_env = std::getenv("BVHSKIP3");
        bool bvhskip3_enabled = (bvhskip3_env == nullptr) || (std::string(bvhskip3_env) != "0");
        const char* bvhskip2_env = std::getenv("BVHSKIP2");
        bool bvhskip2_enabled = (bvhskip2_env == nullptr) || (std::string(bvhskip2_env) != "0");
        if(!bvhskip3_enabled) {
            if(::g_gipc_log_level >= 1) printf("[BVHSkip#3] DISABLED via BVHSKIP3=0\n");
        } else if(!bvhskip2_enabled) {
            if(::g_gipc_log_level >= 1) printf("[BVHSkip#3] AUTO-DISABLED (BVHSKIP2=0 — #3 requires #2's isolation set)\n");
        } else if(d_tetMesh.collision_body_num > 0
                  && (!tetMesh.collision_exclusion_pairs.empty()
                      || !tetMesh.ground_collision_skip_body_ids.empty()))
        {
            const int N = d_tetMesh.collision_body_num;
            std::vector<int> ground_flags(N, 0);
            for(int bid : tetMesh.ground_collision_skip_body_ids)
                if(bid >= 0 && bid < N) ground_flags[bid] = 1;
            std::vector<int> matrix(N * N, 0);
            for(auto& [a, b] : tetMesh.collision_exclusion_pairs)
                if(a >= 0 && a < N && b >= 0 && b < N) {
                    matrix[a*N+b] = 1; matrix[b*N+a] = 1;
                }
            std::vector<int> isolated(N, 0);
            int n_iso = 0;
            for(int i = 0; i < N; ++i) {
                if(!ground_flags[i]) continue;
                bool all_excl = true;
                for(int j = 0; j < N; ++j) {
                    if(i == j) continue;
                    if(matrix[i*N+j] == 0) { all_excl = false; break; }
                }
                if(all_excl) { isolated[i] = 1; n_iso++; }
            }
            // Drop face only if all 3 vertices belong to an isolated body.
            // Drop edge only if both endpoints belong to an isolated body.
            // Conservative: cross-body or cloth-touching primitives stay active.
            auto is_iso = [&](int B) { return (B >= 0 && B < N && isolated[B] != 0); };

            std::vector<int> active_face;
            active_face.reserve(tetMesh.surface.size());
            for(int f = 0; f < (int)tetMesh.surface.size(); ++f) {
                const auto& t = tetMesh.surface[f];
                int Bx = tetMesh.point_id_to_body_id[t.x];
                int By = tetMesh.point_id_to_body_id[t.y];
                int Bz = tetMesh.point_id_to_body_id[t.z];
                if(is_iso(Bx) && is_iso(By) && is_iso(Bz)) continue;
                active_face.push_back(f);
            }
            std::vector<int> active_edge;
            active_edge.reserve(tetMesh.surfEdges.size());
            for(int e = 0; e < (int)tetMesh.surfEdges.size(); ++e) {
                const auto& ed = tetMesh.surfEdges[e];
                int Bx = tetMesh.point_id_to_body_id[ed.x];
                int By = tetMesh.point_id_to_body_id[ed.y];
                if(is_iso(Bx) && is_iso(By)) continue;
                active_edge.push_back(e);
            }
            const int n_af = (int)active_face.size();
            const int n_ae = (int)active_edge.size();
            if(n_af > 0 && n_af < (int)tetMesh.surface.size()) {
                CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.bvh_active_face_idx,
                                          n_af * sizeof(int)));
                CUDA_SAFE_CALL(cudaMemcpy(d_tetMesh.bvh_active_face_idx,
                                          active_face.data(),
                                          n_af * sizeof(int),
                                          cudaMemcpyHostToDevice));
                d_tetMesh.bvh_active_face_num = n_af;
                ipc.bvh_f._active_idx         = d_tetMesh.bvh_active_face_idx;
                ipc.bvh_f.face_number_active  = n_af;
            }
            if(n_ae > 0 && n_ae < (int)tetMesh.surfEdges.size()) {
                CUDA_SAFE_CALL(cudaMalloc((void**)&d_tetMesh.bvh_active_edge_idx,
                                          n_ae * sizeof(int)));
                CUDA_SAFE_CALL(cudaMemcpy(d_tetMesh.bvh_active_edge_idx,
                                          active_edge.data(),
                                          n_ae * sizeof(int),
                                          cudaMemcpyHostToDevice));
                d_tetMesh.bvh_active_edge_num = n_ae;
                ipc.bvh_e._active_idx         = d_tetMesh.bvh_active_edge_idx;
                ipc.bvh_e.face_number_active  = n_ae;
            }
            if(::g_gipc_log_level >= 1) printf("[BVHSkip#3] %d/%d isolated  active faces=%d/%zu  active edges=%d/%zu\n",
                   n_iso, N, n_af, tetMesh.surface.size(),
                   n_ae, tetMesh.surfEdges.size());
            // Re-build BVH so it transitions from default (full) to indirect
            // (active subset). Without this, the next buildCP() launches EE
            // self-query with N=active leaves but BVH leaves are still at the
            // default-path offset → reads stale internal nodes → illegal access.
            ipc.buildBVH();
        }
    }

    // Joint constraints
    if(!tetMesh.joint_constraints.empty() || !tetMesh.prismatic_constraints.empty())
        ipc.init_joint_constraints_from_mesh(tetMesh);

    // Variational multi-dipole permanent magnets
    if(!pending_magnetic_dipoles.empty() && ipc.m_abd_system && ipc.m_abd_sim_data)
    {
        ipc.m_abd_system->init_magnetic_dipoles(*ipc.m_abd_sim_data,
                                                pending_magnetic_dipoles,
                                                cfg.magnetic_regularization,
                                                cfg.magnetic_cutoff_on,
                                                cfg.magnetic_cutoff_off,
                                                pending_magnetic_scale);
    }

    // [env-det] enable env-major Morton on the merged BVH so co-located identical envs build
    // env-blocked (mirror) trees ⇒ env-symmetric broad-phase enumeration (the last bit-identity layer).
    if(getenv("STIFF_BVH_ENVDET") && d_tetMesh.h_groups_present) ipc.enableEnvMajorBVH(d_tetMesh.d_point_to_group);  // [N=1 guard]
    // [multi-env P2] enable per-env BVH EAGERLY (before warm-start buildCP) so the warm-start uses
    // per-env LOCAL trees too — else the warm-start runs the merged path and (at spacing>0) injects
    // the offset-overlap divergence that all later frames inherit. Per-env trees use local verts ⇒
    // bit-identical at any spacing (render separation becomes a pure display offset).
    // [option A] no groups declared but per-env features requested -> they all
    // coherently no-op (exact merged behavior). Warn ONCE so the degradation is
    // never silent (user decision 2026-07-04: fallback + warning, not auto-group).
    if(!d_tetMesh.h_groups_present
       && (getenv("STIFF_PERENV_BVH") || getenv("STIFF_PERENV_ALPHA")
           || getenv("STIFF_PERGROUP_KAPPA") || getenv("STIFF_SEGMENTED_PCG")
           || getenv("STIFF_BVH_ENVDET") || getenv("STIFF_DECOUPLE_THRESH")))
        printf("[multienv] WARNING: isolated/strict features requested but NO body groups declared "
               "(set_body_groups never called) — per-env machinery disabled, running merged-equivalent. "
               "Declare groups (all bodies -> 0 for a single env) to engage per-env paths.\n");

    // [N=1 guard] h_groups_present REQUIRED: with the all -1 wildcard table the
    // per-env index excludes EVERY primitive (active=0) -> ZERO self-collision
    // detection -> silently wrong physics (cloth through gripper).
    if(getenv("STIFF_PERENV_BVH") && d_tetMesh.d_point_to_group && d_tetMesh.h_groups_present)
    {
        ipc.m_perenv_bvh = true;
        ipc.m_d_p2g = d_tetMesh.d_point_to_group;
        ipc.m_active_group_count = d_tetMesh.h_group_count;
    }
    // Build collision pairs + solver warm-start (mirrors gl_main.cu post-init)
    ipc.buildCP();
    ipc._moveDir          = ipc.pcg_data.dx;
    ipc.animation_subRate = 1.0;
    ipc.computeXTilta(d_tetMesh, 1);
    ipc.create_LinearSystem(d_tetMesh);
}

// ======================== finalize ========================
void SimEngine::finalize()
{
    auto& impl = *m_impl;
    impl.apply_config_to_ipc();

    // [liquid] the grid-node pool and the particles are the LAST bodies.
    if(impl.liquid) impl.liquid_load_bodies();

    // Build ABD system + linear system
    impl.ipc.build_gipc_system(impl.d_tetMesh);

    // ABD system parms
    if(impl.ipc.m_abd_system)
    {
        impl.ipc.m_abd_system->parms.joint_strength_ratio            = impl.cfg.joint_strength_ratio;
        impl.ipc.m_abd_system->parms.revolute_driving_strength_ratio = impl.cfg.revolute_driving_strength_ratio;
        impl.ipc.m_abd_system->parms.prismatic_strength_ratio        = impl.cfg.prismatic_strength_ratio;
        impl.ipc.m_abd_system->parms.prismatic_driving_strength_ratio = impl.cfg.prismatic_driving_strength_ratio;
        impl.ipc.m_abd_system->parms.max_revolute_step_per_frame     = impl.cfg.max_revolute_step_per_frame;
        impl.ipc.m_abd_system->parms.max_prismatic_step_per_frame    = impl.cfg.max_prismatic_step_per_frame;
        impl.ipc.m_abd_system->parms.dt = impl.cfg.dt;
        impl.ipc.m_abd_system->parms.gravity = impl.cfg.gravity;
        impl.ipc.m_abd_system->parms.velocity_damping = impl.cfg.velocity_damping;
    }

    // Prepare metis dir
    std::string metis_dir = impl.resolved_assets_dir + "sorted_mesh/";
    std::filesystem::create_directories(metis_dir);

    impl.do_setMAS_partition();
    impl.tetMesh.getSurface();
    impl.do_initFEM();
    if(impl.liquid) impl.liquid_prepare_host();
    impl.do_upload_to_gpu();
    impl.do_init_bvh_and_solver();
    if(impl.liquid) impl.liquid_alloc_device();

    impl.finalized = true;
    std::cout << "[SimEngine] Finalized: "
              << impl.ipc.vertexNum << " verts, "
              << impl.ipc.surface_Num << " surface faces, "
              << impl.ipc.edge_Num << " edges" << std::endl;

    // [stitch sanity] Warn if soft_motion_rate (stitch spring stiffness) is
    // large compared to FEM Young modulus and the scene has many stitch
    // springs. The stitch Hessian diagonal contribution is
    //   H_stitch_total ≈ stitch_count * soft_motion_rate
    // and gets summed with the FEM elasticity Hessian (~Young per tet) +
    // IPC barrier Hessian (~kappa per contact). If H_stitch dominates by
    // 10x or more, the combined matrix's condition number can blow up
    // and PCG produces NaN. (Verified empirically on case_27_softgripper:
    // motionRate=1e6 + 130 stitch + Young=1e6 -> NaN at step ~131.)
    {
        int stitch_count = impl.tetMesh.softNum;
        double rate = impl.cfg.soft_motion_rate;
        // Average per-vertex Young modulus across all FEM vertices — this
        // is the actual elasticity stiffness the stitch is competing with,
        // unlike cfg.cloth_young_modulus which only applies to dim=2 cloth
        // FEM bodies and may be unset for tet (dim=3) FEM scenes.
        double young_avg = 0.0;
        const auto& yvec = impl.tetMesh.vert_youngth_modules;
        if(!yvec.empty())
        {
            double sum = 0.0;
            for(double y : yvec) sum += y;
            young_avg = sum / static_cast<double>(yvec.size());
        }
        if(stitch_count > 0 && rate > 0.0 && young_avg > 0.0)
        {
            double total_stitch_h = stitch_count * rate;
            double ratio = total_stitch_h / young_avg;
            // Empirical thresholds (case_27_softgripper, 130 stitch, FEM
            // young 1e6):
            //   ratio = 130    (motionRate=1e4) -> stable
            //   ratio = 1.3e4  (motionRate=1e6) -> NaN at step ~131
            // Set threshold = 1000 (~middle in log scale).
            if(ratio > 1000.0)
            {
                printf("\n[SimEngine] *** WARNING: stitch system may be too stiff ***\n");
                printf("[SimEngine]   stitch_count=%d  soft_motion_rate=%.1e  avg FEM Young=%.1e\n",
                       stitch_count, rate, young_avg);
                printf("[SimEngine]   stitch_count * soft_motion_rate / avg_young = %.1f (threshold = 1000)\n",
                       ratio);
                printf("[SimEngine]   Empirically, ratio > 1000 risks PCG NaN under aggressive joint trajectories.\n");
                printf("[SimEngine]   If you hit NaN, try reducing soft_motion_rate (e.g. /100) or raising\n");
                printf("[SimEngine]   per-mesh young_modulus, or run with NAN_DIAG=1 to confirm.\n\n");
                fflush(stdout);
            }
        }
    }

    // DIAG: dump q for first 3 bodies after full finalize
    if(getenv("STIFF_ABD_DBG"))
    {
        int nb = impl.ipc.abd_fem_count_info.abd_body_num;
        int n = std::min(nb, 3);
        if(n > 0 && impl.ipc.m_abd_sim_data)
        {
            using Vec12 = Eigen::Matrix<double, 12, 1>;
            std::vector<Vec12> dbg_q(nb);
            CUDA_SAFE_CALL(cudaMemcpy(dbg_q.data(),
                                      impl.ipc.m_abd_sim_data->device.body_id_to_q.data(),
                                      nb * sizeof(Vec12), cudaMemcpyDeviceToHost));
            for(int b = 0; b < n; b++)
            {
                auto& q = dbg_q[b];
                std::cout << "[DIAG-CPP] After finalize: body=" << b
                          << " p=[" << q[0] << "," << q[1] << "," << q[2] << "]"
                          << " a1=[" << q[3] << "," << q[4] << "," << q[5] << "]"
                          << " a2=[" << q[6] << "," << q[7] << "," << q[8] << "]"
                          << " a3=[" << q[9] << "," << q[10] << "," << q[11] << "]"
                          << std::endl;
            }
        }
    }

    // [stitch local-frame fix] DISABLED — see commits e0990e6 / pre-substitution-method.
    impl.ipc.m_d_abd_body_q = nullptr;

    // [M1 substitution method] FEM pin transform world→local.
    // After ABD q is initialized, transform pinned FEM vertices' world rest
    // offset into the ABD body's REST frame, store as local_pos. Each step
    // the kernel does world_pos = q.t + R(q) * local_pos.
    // Also wire the ABD q pointer for the apply-pins kernel.
    if(impl.ipc.m_abd_sim_data && impl.d_tetMesh.n_fem_pins > 0)
    {
        int n_pins = impl.d_tetMesh.n_fem_pins;
        int nb     = impl.ipc.abd_fem_count_info.abd_body_num;

        // Read q from GPU
        using Vec12 = Eigen::Matrix<double, 12, 1>;
        std::vector<Vec12> host_q(nb);
        CUDA_SAFE_CALL(cudaMemcpy(host_q.data(),
                                  impl.ipc.m_abd_sim_data->device.body_id_to_q.data(),
                                  nb * sizeof(Vec12), cudaMemcpyDeviceToHost));

        // Pull anchor + body_id arrays, compute local_pos
        const auto& fem_v_vec   = impl.tetMesh.fem_pin_fem_vertex;
        const auto& bid_vec     = impl.tetMesh.fem_pin_abd_body_id;
        const auto& anchor_vec  = impl.tetMesh.fem_pin_abd_anchor;
        const auto& rest_w_vec  = impl.tetMesh.fem_pin_rest_offset;

        std::vector<double3> local_pos(n_pins);
        std::vector<double3> host_verts(impl.tetMesh.vertexNum);
        cudaMemcpy(host_verts.data(), impl.d_tetMesh.vertexes,
                   impl.tetMesh.vertexNum * sizeof(double3), cudaMemcpyDeviceToHost);

        for(int i = 0; i < n_pins; i++)
        {
            int bid = bid_vec[i];
            int av  = anchor_vec[i];
            // [Hybrid mesh] anchor == -1 sentinel: caller used
            // add_fem_pins_with_local_pos and provided local_pos directly
            // (already in ABD rest frame).  Pass through verbatim.
            if(av == -1)
            {
                local_pos[i] = impl.tetMesh.fem_pin_abd_local_pos[i];
                // [v0.9.4] Sanity check: verify q.t + A*local_pos matches rest fem_world
                // (catches callers accidentally passing world coords when ABD COM != 0).
                const Vec12& q = host_q[bid];
                const double3& lp = local_pos[i];
                const double3& fw = host_verts[fem_v_vec[i]];
                double px = q[0] + q[3] * lp.x + q[4]  * lp.y + q[5]  * lp.z - fw.x;
                double py = q[1] + q[6] * lp.x + q[7]  * lp.y + q[8]  * lp.z - fw.y;
                double pz = q[2] + q[9] * lp.x + q[10] * lp.y + q[11] * lp.z - fw.z;
                double err = sqrt(px * px + py * py + pz * pz);
                if(err > 1e-3 && i == 0)
                    printf("[Hybrid][WARN] add_fem_pins_with_local_pos pin[0] rest mismatch = %.4f m "
                           "(expected body-COM local coords: world - q.t, NOT world coords!)\n", err);
                continue;
            }
            double3 fem_world = host_verts[fem_v_vec[i]];
            // Compute fem's position in ABD body's rest frame:
            //   world = q.t + R(q) * fem_local
            //   fem_local = R(q)^T * (world - q.t)   (assuming R orthogonal)
            const Vec12& q = host_q[bid];
            double3 d = make_double3(fem_world.x - q[0], fem_world.y - q[1], fem_world.z - q[2]);
            double3 lo;
            lo.x = q[3] * d.x + q[4]  * d.y + q[5]  * d.z;  // R^T row 1 = a1 (q[3..5])
            lo.y = q[6] * d.x + q[7]  * d.y + q[8]  * d.z;
            lo.z = q[9] * d.x + q[10] * d.y + q[11] * d.z;
            local_pos[i] = lo;
        }
        // Upload local_pos to GPU
        CUDA_SAFE_CALL(cudaMemcpy(impl.d_tetMesh.d_fem_pin_abd_local_pos,
                                  local_pos.data(),
                                  n_pins * sizeof(double3), cudaMemcpyHostToDevice));

        // Wire ABD q pointer to GIPC for apply_fem_pins kernel
        impl.ipc.m_d_abd_body_q = reinterpret_cast<void*>(
            impl.ipc.m_abd_sim_data->device.body_id_to_q.data());

        // Mark pinned FEM vertices' BoundaryType = Fixed (=2). step_forward
        // kernel uses btype=0 check to update positions from PCG Δx; setting
        // it to 2 means the line-search position update is skipped, which
        // is what we want — apply_fem_pins kernel will write the correct
        // ABD-derived position right after step_forward.
        //
        // **NOT changing mass** — earlier we tried mass=1e30 to make PCG
        // naturally output Δx_pinned ≈ 0, but that made inertia energy
        // E_kin = ½ m v² explode (1e30 × 5mm² = 1e23) and broke line search.
        // The fix is at the IPC matrix level (M2 below): when assembling
        // the FEM elasticity / barrier / inertia Hessian, skip the
        // pinned vertex's row/col entirely so PCG sees them as
        // disconnected DOFs.
        std::vector<int> btype_host(impl.tetMesh.vertexNum);
        cudaMemcpy(btype_host.data(), impl.d_tetMesh.BoundaryType,
                   impl.tetMesh.vertexNum * sizeof(int), cudaMemcpyDeviceToHost);
        for(int i = 0; i < n_pins; i++)
        {
            int v = fem_v_vec[i];
            btype_host[v] = 2;            // Fixed; PCG Δx update skipped
        }
        cudaMemcpy(impl.d_tetMesh.BoundaryType, btype_host.data(),
                   impl.tetMesh.vertexNum * sizeof(int), cudaMemcpyHostToDevice);

        // Build per-vertex pin map for O(1) lookup in elasticity kernels:
        // is_pinned_vertex[v] = 1 if v is a pinned FEM vertex, 0 otherwise.
        // Used in M2 to skip writing pinned row/col to the FEM Hessian.
        std::vector<int> pinned_mask(impl.tetMesh.vertexNum, 0);
        for(int i = 0; i < n_pins; i++)
            pinned_mask[fem_v_vec[i]] = 1;
        if(impl.d_tetMesh.is_pinned_vertex == nullptr)
        {
            CUDA_SAFE_CALL(cudaMalloc((void**)&impl.d_tetMesh.is_pinned_vertex,
                                      impl.tetMesh.vertexNum * sizeof(int)));
        }
        CUDA_SAFE_CALL(cudaMemcpy(impl.d_tetMesh.is_pinned_vertex,
                                  pinned_mask.data(),
                                  impl.tetMesh.vertexNum * sizeof(int),
                                  cudaMemcpyHostToDevice));
        // wire the mask into GIPC for kernel access
        impl.ipc.m_d_is_pinned_vertex = impl.d_tetMesh.is_pinned_vertex;

        // [M3.5] Build vertex_to_pin_idx (size = vertexNum) for O(1)
        // lookup of (body_id, lo) given a vertex index.  -1 = not pinned.
        std::vector<int> v2pin_host(impl.tetMesh.vertexNum, -1);
        for(int i = 0; i < n_pins; i++)
            v2pin_host[fem_v_vec[i]] = i;
        if(impl.d_tetMesh.vertex_to_pin_idx == nullptr)
        {
            CUDA_SAFE_CALL(cudaMalloc((void**)&impl.d_tetMesh.vertex_to_pin_idx,
                                      impl.tetMesh.vertexNum * sizeof(int)));
        }
        CUDA_SAFE_CALL(cudaMemcpy(impl.d_tetMesh.vertex_to_pin_idx,
                                  v2pin_host.data(),
                                  impl.tetMesh.vertexNum * sizeof(int),
                                  cudaMemcpyHostToDevice));

        // [Hybrid mesh] populate d_tet_to_abd_body (per-tet body assignment).
        // A tet whose 4 verts are ALL pinned to the SAME ABD body is rigid-
        // internal: its Green strain is zero for any rigid motion of the
        // body, so its FEM elasticity is structurally redundant w.r.t. the
        // ABD body's own energy.  Marking it here lets Phase 4's elasticity
        // kernel early-exit, saving a co-rotational SVD per such tet per
        // Newton iter.  Computed once at finalize since pin info is static.
        {
            const auto& tets    = impl.tetMesh.tetrahedras;       // vector<uint4>
            const auto& body_id = impl.tetMesh.fem_pin_abd_body_id; // vector<int>
            std::vector<int> tet_to_abd(impl.tetMesh.tetrahedraNum, -1);
            int n_rigid_tets = 0;
            for(int t = 0; t < impl.tetMesh.tetrahedraNum; ++t)
            {
                const uint4 vs = tets[t];
                const int p0 = v2pin_host[vs.x];
                const int p1 = v2pin_host[vs.y];
                const int p2 = v2pin_host[vs.z];
                const int p3 = v2pin_host[vs.w];
                if(p0 < 0 || p1 < 0 || p2 < 0 || p3 < 0) continue;
                const int b0 = body_id[p0];
                if(body_id[p1] != b0 || body_id[p2] != b0 || body_id[p3] != b0)
                    continue;
                tet_to_abd[t] = b0;
                ++n_rigid_tets;
            }
            if(impl.d_tetMesh.d_tet_to_abd_body == nullptr)
            {
                CUDA_SAFE_CALL(cudaMalloc((void**)&impl.d_tetMesh.d_tet_to_abd_body,
                                          impl.tetMesh.tetrahedraNum * sizeof(int)));
            }
            CUDA_SAFE_CALL(cudaMemcpy(impl.d_tetMesh.d_tet_to_abd_body,
                                      tet_to_abd.data(),
                                      impl.tetMesh.tetrahedraNum * sizeof(int),
                                      cudaMemcpyHostToDevice));
            if(n_rigid_tets > 0)
            {
                printf("[Hybrid] %d / %d tets are rigid-internal "
                       "(all 4 verts pinned to same body) — Phase 4 will "
                       "skip their elasticity\n",
                       n_rigid_tets, impl.tetMesh.tetrahedraNum);
            }
        }

        printf("[M1+M2+M3.5] %d FEM pins: local_pos transformed, btype=Fixed, "
               "is_pinned_vertex mask + vertex_to_pin_idx uploaded\n", n_pins);
    }
}

// ======================== step ========================
// [NAN_DIAG] Per-step diagnostic dump (env-gated). Pulls FEM tet volumes,
// vertex velocities and positions to host; reports min/max + NaN counts.
// Useful for pinning down whether NaN is born from tet inversion,
// stitch-spring blowup, kappa overflow, or PCG numerical breakdown.
//
// Activate: NAN_DIAG=1 ./run examples/...
//
// Overhead: ~ vertexNum * 48 bytes D->H copy per step, only when enabled.
namespace {
struct NanDiagState {
    bool enabled = false;
    bool initialized = false;
    int  step_count = 0;
    bool nan_seen   = false;

    void init() {
        if(initialized) return;
        const char* e = std::getenv("NAN_DIAG");
        enabled = (e != nullptr && std::string(e) != "0");
        initialized = true;
        if(enabled) printf("[NAN_DIAG] enabled (env NAN_DIAG=1)\n");
    }
};
static NanDiagState g_diag;

// [NaN-sentinel] opt-in NaN watchdog. One device int gets atomicCAS'd if
// any vertex is NaN/Inf; first occurrence triggers a human-readable
// warning.
//
// **Default OFF** — measured ~163 ms/step overhead on case_27_softgripper
// (12k verts), which is ~150% of a normal 100ms step. The cost comes
// from the synchronous cudaMemcpy(4B, D->H) breaking GPU pipeline
// overlap with the IPC solver. Activate only when debugging NaN:
//
//     NAN_SENTINEL=1 ./run examples/...
//
// Or set NAN_DIAG=1 (which is even more verbose, also opt-in).
struct NanSentinelState {
    int* d_flag = nullptr;
    bool warned = false;
    bool enabled = false;
    bool initialized = false;
    int  step_count = 0;
    void init() {
        if(initialized) return;
        const char* e = std::getenv("NAN_SENTINEL");
        enabled = (e != nullptr && std::string(e) != "0");
        // NAN_DIAG implies NAN_SENTINEL — the diagnostic dump already
        // pulls vertex data, may as well surface a clear warning too.
        const char* diag = std::getenv("NAN_DIAG");
        if(diag != nullptr && std::string(diag) != "0") enabled = true;
        initialized = true;
        if(enabled) printf("[NaN-SENTINEL] enabled (env NAN_SENTINEL=1 or NAN_DIAG=1)\n");
    }
    void ensure_buffer() {
        if(d_flag == nullptr) {
            cudaMalloc(&d_flag, sizeof(int));
        }
    }
};
static NanSentinelState g_sentinel;
}  // namespace

__global__ static void _nan_sentinel_kernel(const double3* verts,
                                            const double3* velocities,
                                            int n,
                                            int* out_flag)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= n) return;
    double3 p = verts[idx];
    double3 v = velocities[idx];
    bool bad = isnan(p.x) || isnan(p.y) || isnan(p.z)
               || isinf(p.x) || isinf(p.y) || isinf(p.z)
               || isnan(v.x) || isnan(v.y) || isnan(v.z)
               || isinf(v.x) || isinf(v.y) || isinf(v.z);
    if(bad) atomicCAS(out_flag, 0, 1);
}

static void check_nan_sentinel_(int n_v,
                                const double3* d_vertexes,
                                const double3* d_velocities)
{
    g_sentinel.init();
    if(!g_sentinel.enabled) return;
    g_sentinel.ensure_buffer();
    if(n_v <= 0 || g_sentinel.d_flag == nullptr) return;
    int sc = g_sentinel.step_count++;

    cudaMemset(g_sentinel.d_flag, 0, sizeof(int));
    int blocks = (n_v + 255) / 256;
    _nan_sentinel_kernel<<<blocks, 256>>>(d_vertexes,
                                          d_velocities,
                                          n_v,
                                          g_sentinel.d_flag);
    int h_flag = 0;
    cudaMemcpy(&h_flag, g_sentinel.d_flag, sizeof(int), cudaMemcpyDeviceToHost);
    if(h_flag != 0 && !g_sentinel.warned) {
        g_sentinel.warned = true;
        printf("\n========================================================================\n");
        printf("[NaN-SENTINEL] *** NaN/Inf detected in vertex positions or velocities\n");
        printf("[NaN-SENTINEL] *** at step %d. Physics has DIVERGED — subsequent steps\n", sc);
        printf("[NaN-SENTINEL] *** will be garbage and the engine cannot self-recover.\n");
        printf("[NaN-SENTINEL] *** Most common causes:\n");
        printf("[NaN-SENTINEL] ***   1. soft_motion_rate too high vs FEM Young modulus\n");
        printf("[NaN-SENTINEL] ***      (causes Hessian condition number blowup -> PCG NaN)\n");
        printf("[NaN-SENTINEL] ***   2. dt too large for the prescribed joint speed\n");
        printf("[NaN-SENTINEL] ***   3. FEM tet inverted (collision-driven over-compression)\n");
        printf("[NaN-SENTINEL] *** Re-run with NAN_DIAG=1 to see per-step min(tet_vol),\n");
        printf("[NaN-SENTINEL] *** max|v|, max|p|, NaN count + body_id breakdown.\n");
        printf("========================================================================\n\n");
        fflush(stdout);
    }
}

static void dump_nan_diagnostics_(int n_tet, int n_v,
                                  const double* d_volum,
                                  const double3* d_velocities,
                                  const double3* d_vertexes,
                                  const std::vector<int>& point_id_to_body_id)
{
    g_diag.init();
    if(!g_diag.enabled) return;
    int sc = g_diag.step_count++;

    // ---- min(tet_vol) — H1 tet-inverted detector ----
    double min_vol = 0.0;
    int    n_neg_vol = 0;
    if(n_tet > 0)
    {
        std::vector<double> host_vol(n_tet);
        cudaMemcpy(host_vol.data(), d_volum,
                   n_tet * sizeof(double), cudaMemcpyDeviceToHost);
        min_vol = *std::min_element(host_vol.begin(), host_vol.end());
        for(double v : host_vol) if(v < 0.0) ++n_neg_vol;
    }

    // ---- velocities + positions — H2/H4 detectors + NaN tracker ----
    std::vector<double3> host_v(n_v), host_p(n_v);
    cudaMemcpy(host_v.data(), d_velocities,
               n_v * sizeof(double3), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_p.data(), d_vertexes,
               n_v * sizeof(double3), cudaMemcpyDeviceToHost);

    double max_v2 = 0.0, max_p2 = 0.0;
    int n_nan_v = 0, n_nan_p = 0;
    int first_nan_v = -1, first_nan_p = -1;
    for(int i = 0; i < n_v; i++)
    {
        const double3& v = host_v[i];
        const double3& p = host_p[i];
        bool vn = (std::isnan(v.x) || std::isnan(v.y) || std::isnan(v.z)
                   || std::isinf(v.x) || std::isinf(v.y) || std::isinf(v.z));
        bool pn = (std::isnan(p.x) || std::isnan(p.y) || std::isnan(p.z)
                   || std::isinf(p.x) || std::isinf(p.y) || std::isinf(p.z));
        if(vn) { ++n_nan_v; if(first_nan_v < 0) first_nan_v = i; }
        if(pn) { ++n_nan_p; if(first_nan_p < 0) first_nan_p = i; }
        if(!vn) {
            double s = v.x*v.x + v.y*v.y + v.z*v.z;
            if(s > max_v2) max_v2 = s;
        }
        if(!pn) {
            double s = p.x*p.x + p.y*p.y + p.z*p.z;
            if(s > max_p2) max_p2 = s;
        }
    }
    double max_v = std::sqrt(max_v2);
    double max_p = std::sqrt(max_p2);

    bool first_nan_step = (n_nan_p + n_nan_v > 0) && !g_diag.nan_seen;
    if(first_nan_step) g_diag.nan_seen = true;

    printf("[NAN_DIAG] step=%4d  min_tet_vol=%+10.3e  neg_vol=%4d  "
           "max|v|=%9.3e  max|p|=%9.3e  nan_v=%4d  nan_p=%4d%s\n",
           sc, min_vol, n_neg_vol, max_v, max_p, n_nan_v, n_nan_p,
           first_nan_step ? "  <-- FIRST NaN HERE" : "");
    if(first_nan_step) {
        if(first_nan_p >= 0) {
            int bid = (first_nan_p < (int)point_id_to_body_id.size())
                      ? point_id_to_body_id[first_nan_p] : -2;
            printf("[NAN_DIAG]   first NaN position vertex idx=%d body_id=%d\n",
                   first_nan_p, bid);
        }
        if(first_nan_v >= 0) {
            int bid = (first_nan_v < (int)point_id_to_body_id.size())
                      ? point_id_to_body_id[first_nan_v] : -2;
            printf("[NAN_DIAG]   first NaN velocity vertex idx=%d body_id=%d\n",
                   first_nan_v, bid);
        }
    }
    fflush(stdout);
}

void SimEngine::step()
{
    auto& impl = *m_impl;
    cudaSetDevice(impl.cfg.cuda_device);

    if(!impl.tetMesh.joint_angle_controls.empty()
       || !impl.tetMesh.prismatic_drive_controls.empty())
    {
        impl.ipc.update_joint_angle_targets_from_mesh(impl.tetMesh);
    }

    if(impl.liquid)
    {
        impl.liquid->d_faces = impl.ipc._faces;   // collision surface for the wall field constraint
        impl.liquid->n_faces = (int)impl.ipc.surface_Num;
        impl.liquid->pre_step(impl.d_tetMesh, impl.ipc.IPC_dt, impl.ipc.gravity);
        // the particles (advection, push-apart) and the grid nodes (re-lattice) moved
        // since the last line search: the engine keeps the DCD pair list across steps,
        // so refresh it or the first Newton iteration works on stale contacts.
        impl.ipc.buildBVH();
        impl.ipc.buildCP();
    }
    impl.ipc.IPC_Solver(impl.d_tetMesh);
    if(impl.ipc.bendYieldAngle > 0.0) impl.ipc.update_bending_plasticity(impl.d_tetMesh);   // plastic shell hinges
    if(impl.ipc.tetPlastic) impl.ipc.update_tet_plasticity(impl.d_tetMesh);                  // volumetric (tet) plasticity
    if(impl.liquid) impl.liquid->post_step(impl.d_tetMesh, impl.ipc.IPC_dt);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    impl.step_count++;

    // [NaN-sentinel] always-on lightweight NaN watchdog (~1 atomic int +
    // 4-byte D->H copy per step). Prints a one-time warning at first
    // occurrence so users notice silent physics divergence.
    check_nan_sentinel_(impl.tetMesh.vertexNum,
                        impl.d_tetMesh.vertexes,
                        impl.d_tetMesh.velocities);

    // [NAN_DIAG] env-gated — only runs when NAN_DIAG=1.
    dump_nan_diagnostics_(impl.tetMesh.tetrahedraNum,
                          impl.tetMesh.vertexNum,
                          impl.d_tetMesh.volum,
                          impl.d_tetMesh.velocities,
                          impl.d_tetMesh.vertexes,
                          impl.tetMesh.point_id_to_body_id);
}

// ======================== state queries ========================
// ======================== liquid ========================
void SimEngine::add_liquid(const double* xyz, int n, const LiquidSpec& spec)
{
    auto& impl = *m_impl;
    if(impl.finalized) throw std::runtime_error("[liquid] add_liquid must be called before finalize()");
    if(impl.liquid) throw std::runtime_error("[liquid] only one liquid per engine is supported");
    if(n <= 0) throw std::runtime_error("[liquid] empty particle set");
    using namespace gipc_liquid;
    liquid_require(xyz != nullptr && n <= std::numeric_limits<int>::max() / 27,
                   "invalid particle pointer or count exceeds 32-bit stencil capacity");
    int dims[3];
    for(int a = 0; a < 3; ++a) dims[a] = checked_cells(spec.domain_lo[a], spec.domain_hi[a], spec.dx);
    checked_grid_count(dims[0], dims[1], dims[2], 1);
    liquid_require(finite_positive(spec.rho) && finite_positive(spec.kappa), "rho and kappa must be finite and positive");
    liquid_require(finite_nonnegative(spec.particle_volume), "particle_volume must be finite and nonnegative (0 = auto)");
    const double pv = spec.particle_volume > 0 ? spec.particle_volume : spec.dx * spec.dx * spec.dx / 8.0;
    liquid_require(finite_positive(pv) && finite_positive(spec.rho * pv)
                       && finite_positive(spec.rho * spec.dx * spec.dx * spec.dx), "particle or cell mass is not representable");
    liquid_require(spec.node_pool >= 0, "node_pool must be nonnegative (0 = auto)");
    liquid_require(finite_nonnegative(spec.mass_floor) && finite_nonnegative(spec.push_apart)
                       && finite_nonnegative(spec.ground_mu) && finite_nonnegative(spec.stick_h),
                   "mass_floor, push_apart, ground_mu and stick_h must be finite and nonnegative");
    liquid_require(std::isfinite(spec.apic_ratio) && spec.apic_ratio >= 0 && spec.apic_ratio <= 1,
                   "apic_ratio must be in [0, 1]");
    liquid_require(spec.j_mode >= 0 && spec.j_mode <= 4, "j_mode must be 0, 1, 2, 3 or 4");
    liquid_require(finite_nonnegative(spec.mu), "mu must be finite and nonnegative");
    liquid_require(finite_nonnegative(spec.plastic_damage_strain), "plastic_damage_strain must be finite and nonnegative");
    liquid_require(std::isfinite(spec.plastic_damage_residual) && spec.plastic_damage_residual >= 0 && spec.plastic_damage_residual <= 1,
                   "plastic_damage_residual must be in [0, 1]");
    // Validate the entire input before registering any state. A failed call can be retried.
    for(int i = 0; i < n; ++i)
        for(int a = 0; a < 3; ++a)
            liquid_require(std::isfinite(xyz[3 * i + a]) && xyz[3 * i + a] >= spec.domain_lo[a]
                               && xyz[3 * i + a] < spec.domain_hi[a], "particle coordinates must be finite and inside [domain_lo, domain_hi)");
    impl.liquid_spec = spec;
    impl.liquid_seed.resize(n);
    for(int i = 0; i < n; ++i) impl.liquid_seed[i] = make_double3(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
    impl.liquid.reset(new gipc_liquid::LiquidSystem());
}

void SimEngine::Impl::liquid_load_bodies()
{
    const LiquidSpec& sp = liquid_spec;
    gipc_liquid::LiquidParams P;
    P.dx     = sp.dx;
    P.origin = make_double3(sp.domain_lo.x(), sp.domain_lo.y(), sp.domain_lo.z());
    P.dims   = make_int3(gipc_liquid::checked_cells(sp.domain_lo.x(), sp.domain_hi.x(), sp.dx),
                         gipc_liquid::checked_cells(sp.domain_lo.y(), sp.domain_hi.y(), sp.dx),
                         gipc_liquid::checked_cells(sp.domain_lo.z(), sp.domain_hi.z(), sp.dx));
    P.rho    = sp.rho;
    P.kappa  = sp.kappa;
    if(!(sp.model == 0 || sp.model == 1)) throw std::invalid_argument("[liquid] model must be 0 (water) or 1 (elastic solid)");
    P.model   = sp.model;
    P.young   = sp.young;
    P.poisson = sp.poisson;
    P.pl_stretch  = sp.plastic_stretch;
    P.pl_compress = sp.plastic_compress;
    P.pl_yield    = sp.plastic_yield;
    P.pl_damage   = sp.plastic_damage;
    P.pl_dmg_res  = sp.plastic_damage_residual;
    P.pl_dmg_eps  = sp.plastic_damage_strain;
    P.apic   = sp.apic ? 1 : 0;
    P.apic_ratio = sp.apic_ratio;
    P.mass_floor = sp.mass_floor;
    P.push_apart = sp.push_apart;
    P.j_mode     = sp.j_mode;
    P.stick_h    = sp.stick_h;
    // particles may sink below the lattice floor but never below the ground plane (+y normal)
    P.clamp_lo_y = (cfg.ground_normal.y() > 0.99) ? cfg.ground_offset + 1e-4 : -1e300;
    P.park   = make_double3(P.origin.x + (P.dims.x + 1) * P.dx, P.origin.y + (P.dims.y + 1) * P.dx, P.origin.z + (P.dims.z + 1) * P.dx);
    if(liquid_cutter >= 0)
    {   // damage gate: only the particles the cutter body touches may break (set_liquid_cutter)
        const auto& r = load_records[liquid_cutter];
        P.cut_v0 = r.vertex_offset;
        P.cut_v1 = r.vertex_offset + r.vertex_count;
    }
    double pv = sp.particle_volume > 0.0 ? sp.particle_volume : sp.dx * sp.dx * sp.dx / 8.0;
    liquid->configure(P, liquid_seed, pv);
    int seed_nodes = liquid->estimate_seed_nodes();
    // the pool is fixed at finalize (node slots are FEM vertices); a pour spreads the water
    // over several cavities + splashes (lab run: 4913 active nodes from 1219 seed nodes) -> be generous
    int pool       = static_cast<int>(std::min<long long>(liquid->n_nodes,
                         sp.node_pool > 0 ? sp.node_pool : std::max(8192LL, 12LL * seed_nodes)));
    gipc_liquid::liquid_require(pool >= seed_nodes, "node_pool is smaller than the initial active node count");
    liquid->P.node_pool = pool;
    liquid->max_voxels  = liquid->P.cpic ? 2 * pool : pool;  // #active cells <= #active nodes (each cell owns its min corner); 2b: up to 2 elements per cut cell
    if(liquid->P.ug) liquid->max_voxels = std::max(liquid->max_voxels, (int)((liquid->n_particles * (long long)liquid->ug_nb() + 36) / 37 + 1));   // LIQ_UG: 36 (trilinear) / 378 (B-spline) blocks per particle

    // node pool body: parked, Fixed (btype 1) until activated each step
    std::vector<double3> park(pool, P.park);
    std::vector<double>  mnode(pool, P.rho * P.dx * P.dx * P.dx);
    liquid->node_slot_base = tetMesh.vertexNum;
    liquid->body_id_nodes  = tetMesh.load_points_body(park, mnode, 1, BodyBoundaryType::Free);
    record_load(1, liquid->node_slot_base);
    // particle body: btype 2 (rows dropped), masses physical
    std::vector<double> mp(liquid_seed.size(), P.rho * pv);
    liquid->particle_slot_base = tetMesh.vertexNum;
    liquid->body_id_particles  = tetMesh.load_points_body(liquid_seed, mp, LIQUID_PARTICLE_BTYPE, BodyBoundaryType::Free);
    record_load(1, liquid->particle_slot_base);
    if(P.model == 1 && P.sticky_ground)   // elastic solid: the ground acts on the grid (sticky node layer), not through the particle proxies
        tetMesh.ground_collision_skip_body_ids.push_back(liquid->body_id_particles);
    // water is inviscid (spec.mu 0): no friction against solids; a model-1 solid takes spec.mu (without it a body
    // resting on a board slides off at the first push and a knife's pull cut shears nothing)
    pending_body_mu[(int)load_records.size() - 1] = {sp.mu, sp.ground_mu};

    // grid nodes never collide (they are virtual); particles collide with every
    // solid body (IPC barrier, chain-ruled onto the nodes) but not with the nodes.
    const int nb = (int)tetMesh.abd_fem_count_info.total_body_num();
    for(int b = 0; b < nb; ++b)
        if(b != liquid->body_id_nodes) tetMesh.collision_exclusion_pairs.emplace_back(liquid->body_id_nodes, b);
    ipc.m_liquid = liquid.get();
    if(ipc.pcg_data.P_type != 0)
        throw std::runtime_error("[liquid] requires preconditioner_type=0 (MAS reorders FEM vertices)");
    if(::g_gipc_log_level >= 0)
        printf("[liquid] %zu particles, grid %dx%dx%d cells (dx %.4f), node pool %d (seed nodes %d), bodies nodes=%d particles=%d, vertex slots [%d,%d)\n",
               liquid_seed.size(), P.dims.x, P.dims.y, P.dims.z, P.dx, pool, seed_nodes, liquid->body_id_nodes,
               liquid->body_id_particles, liquid->node_slot_base, tetMesh.vertexNum);
}

void SimEngine::Impl::liquid_prepare_host()
{
    auto& L = *liquid;
    // particles are collision points (ground + every solid surface); they have
    // no faces so getSurface() did not list them. Grid nodes stay virtual.
    for(int p = 0; p < L.n_particles; ++p) tetMesh.surfVerts.push_back((uint32_t)(L.particle_slot_base + p));
    // keep the solid scene's kappa scale: meanMass/meanVolum over non-liquid vertices only
    const int n_liq = L.P.node_pool + L.n_particles;
    const int n_sol = tetMesh.vertexNum - n_liq;
    if(n_sol > 0)
    {
        double ms = 0.0;
        for(int v = 0; v < L.node_slot_base; ++v) ms += tetMesh.masses[v];
        tetMesh.meanMass  = ms / n_sol;
        tetMesh.meanVolum = tetMesh.meanVolum * (double)tetMesh.vertexNum / (double)n_sol;
    }
}

void SimEngine::Impl::liquid_alloc_device()
{
    liquid->P.dhat = std::sqrt(std::max(0.0, ipc.dHat));  // GIPC::init set dHat (squared distance)
    liquid->alloc_device();
}

void SimEngine::set_liquid_pump(const double* a, const double* b, double radius, double accel, double conveyor, double follow, double track,
                                double bore_radius)
{
    if(!m_impl->liquid) return;
    using namespace gipc_liquid;
    liquid_require(a && b, "pump endpoints must not be null");
    for(int i = 0; i < 3; ++i)
        liquid_require(std::isfinite(a[i]) && std::isfinite(b[i]), "pump endpoints must be finite");
    liquid_require(finite_nonnegative(radius) && std::isfinite(accel) && std::isfinite(conveyor)
                       && std::isfinite(bore_radius), "invalid pump radius, acceleration or conveyor speed");
    liquid_require(std::isfinite(follow) && follow >= 0 && follow <= 1
                       && std::isfinite(track) && track >= 0 && track <= 1, "pump follow and track must be in [0, 1]");
    m_impl->liquid->set_pump(make_double3(a[0], a[1], a[2]), make_double3(b[0], b[1], b[2]), radius, accel, conveyor, follow, track, bore_radius);
}

void SimEngine::set_fem_plasticity(int fem_body_idx, double yield_stress, double hardening)
{
    if(!m_impl->finalized) throw std::runtime_error("set_fem_plasticity: call after finalize()");
    if(fem_body_idx < 0 || fem_body_idx >= static_cast<int>(m_impl->fem_body_ranges.size()))
        throw std::invalid_argument("set_fem_plasticity: FEM body index out of range");
    if(!(std::isfinite(yield_stress) && yield_stress >= 0.0 && std::isfinite(hardening) && hardening >= 0.0))
        throw std::invalid_argument("set_fem_plasticity: yield stress and hardening must be finite and >= 0");
    const int body = static_cast<int>(m_impl->tetMesh.abd_fem_count_info.abd_body_num) + fem_body_idx;
    const int nt   = static_cast<int>(m_impl->ipc.tetrahedraNum);
    std::vector<int> tb(std::max(nt, 1));
    if(nt > 0) CUDA_SAFE_CALL(cudaMemcpy(tb.data(), m_impl->d_tetMesh.tet_id_to_body_id, nt * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<double3> pp(std::max(nt, 1));
    CUDA_SAFE_CALL(cudaMemcpy(pp.data(), m_impl->d_tetMesh.tet_plastic, std::max(nt, 1) * sizeof(double3), cudaMemcpyDeviceToHost));
    int count = 0;
    for(int i = 0; i < nt; ++i)
        if(tb[i] == body) { pp[i] = make_double3(yield_stress, hardening, 0.0); ++count; }
    if(count == 0) throw std::invalid_argument("set_fem_plasticity: the body has no tetrahedra (needs a 3D FEM body)");
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->d_tetMesh.tet_plastic, pp.data(), std::max(nt, 1) * sizeof(double3), cudaMemcpyHostToDevice));
    m_impl->ipc.tetPlastic = yield_stress > 0.0 || m_impl->ipc.tetPlastic;
    printf("[fem] plasticity on FEM body %d (collision body %d): %d tets, yield %.0f Pa, hardening %.0f Pa (Hencky J2, rest-shape update)\n",
           fem_body_idx, body, count, yield_stress, hardening);
}

double SimEngine::mean_plastic_strain(int fem_body_idx) const
{
    if(!m_impl->finalized || fem_body_idx < 0 || fem_body_idx >= static_cast<int>(m_impl->fem_body_ranges.size())) return 0.0;
    const int body = static_cast<int>(m_impl->tetMesh.abd_fem_count_info.abd_body_num) + fem_body_idx;
    const int nt   = static_cast<int>(m_impl->ipc.tetrahedraNum);
    if(nt == 0) return 0.0;
    std::vector<int> tb(nt); std::vector<double3> pp(nt);
    CUDA_SAFE_CALL(cudaMemcpy(tb.data(), m_impl->d_tetMesh.tet_id_to_body_id, nt * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(pp.data(), m_impl->d_tetMesh.tet_plastic, nt * sizeof(double3), cudaMemcpyDeviceToHost));
    double sum = 0.0; int count = 0;
    for(int i = 0; i < nt; ++i) if(tb[i] == body) { sum += pp[i].z; ++count; }
    return count ? sum / count : 0.0;
}

void SimEngine::set_liquid_porous(int fem_body_idx, double drag, double porosity, double suction)
{
    if(!m_impl->liquid) return;
    using namespace gipc_liquid;
    auto& liquid = *m_impl->liquid;
    liquid_require(m_impl->finalized && liquid.body_id_particles >= 0, "set_liquid_porous: call after finalize()");
    liquid_require(fem_body_idx >= 0 && fem_body_idx < static_cast<int>(m_impl->fem_body_ranges.size()), "set_liquid_porous: FEM body index out of range");
    liquid_require(finite_nonnegative(drag) && std::isfinite(porosity) && porosity > 0.0 && porosity <= 1.0 && finite_nonnegative(suction),
                   "set_liquid_porous: invalid drag / porosity / suction");
    const int body = static_cast<int>(m_impl->tetMesh.abd_fem_count_info.abd_body_num) + fem_body_idx;   // global collision body id
    const int nt   = static_cast<int>(m_impl->ipc.tetrahedraNum);
    std::vector<int> tb(std::max(nt, 1));
    if(nt > 0) CUDA_SAFE_CALL(cudaMemcpy(tb.data(), m_impl->d_tetMesh.tet_id_to_body_id, nt * sizeof(int), cudaMemcpyDeviceToHost));
    int t0 = -1, t1 = -1;
    for(int i = 0; i < nt; ++i)
        if(tb[i] == body) { if(t0 < 0) t0 = i; t1 = i + 1; }
    liquid_require(t0 >= 0, "set_liquid_porous: the body has no tetrahedra (needs a 3D FEM body)");
    for(int i = t0; i < t1; ++i) liquid_require(tb[i] == body, "set_liquid_porous: the body's tetrahedra are not contiguous");
    // the water passes through the sponge surface: no particle <-> body contact (device skip matrix, read by the BVH queries)
    const int N = m_impl->d_tetMesh.collision_body_num, pb = liquid.body_id_particles, one = 1;
    liquid_require(body < N && pb < N && m_impl->d_tetMesh.collision_skip_matrix, "set_liquid_porous: collision skip matrix missing");
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->d_tetMesh.collision_skip_matrix + (size_t)body * N + pb, &one, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->d_tetMesh.collision_skip_matrix + (size_t)pb * N + body, &one, sizeof(int), cudaMemcpyHostToDevice));
    const auto& vr = m_impl->fem_body_ranges[fem_body_idx];
    liquid.set_porous(body, t0, t1, vr.vertex_start, vr.vertex_count, drag, porosity, suction);
    printf("[liquid] porous body %d (FEM %d): tets [%d, %d), drag %.0f /s, porosity %.2f, suction %.2f; particle<->body contact off\n",
           body, fem_body_idx, t0, t1, drag, porosity, suction);
}

int SimEngine::count_liquid_in_porous() const
{
    return m_impl->liquid ? m_impl->liquid->h_porous_inside : 0;
}

double SimEngine::get_liquid_porous_saturation() const
{
    return m_impl->liquid ? m_impl->liquid->h_porous_sat : 0.0;
}

void SimEngine::set_liquid_containers(int n, const int* body, const double* Rd, const double* td, const int* nprof,
                                      const double* py, const double* pr, const double* y_top, const double* band,
                                      const int* slip, double wall_mass, int ground_bc)
{
    auto& impl = *m_impl;
    if(!impl.liquid) return;
    if(!impl.ipc.m_abd_sim_data) throw std::runtime_error("[liquid] wall BC needs the ABD system (call after finalize)");
    using namespace gipc_liquid;
    liquid_require(n >= 0 && n <= LIQ_MAX_CONT, "invalid number of liquid containers");
    liquid_require(n == 0 || (body && Rd && td && nprof && py && pr && y_top && band && slip),
                   "container arrays must not be null");
    liquid_require(finite_nonnegative(wall_mass), "wall_mass must be finite and nonnegative");
    const double new_mass = liquid_env("LIQ_WALL_MASS", wall_mass > 0 ? wall_mass : impl.liquid->P.wall_mass);
    const int new_ground = liquid_env("LIQ_GROUND_BC", ground_bc);
    const int new_wall = liquid_env("LIQ_WALL_BC", 1);
    liquid_require(finite_positive(new_mass) && (new_ground == 0 || new_ground == 1)
                       && (new_wall == 0 || new_wall == 1), "invalid wall mass or boundary-condition switch");
    const auto abd_count = impl.ipc.m_abd_sim_data->device.body_id_to_q.size();
    std::vector<gipc_liquid::LiquidContainer> c(n);
    for(int k = 0; k < n; ++k)
    {
        liquid_require(body[k] >= 0 && static_cast<size_t>(body[k]) < abd_count, "container ABD body index out of range");
        liquid_require(nprof[k] >= 1 && nprof[k] <= LIQ_PROF_N, "container profile needs 1..32 samples");
        for(int r = 0; r < 9; ++r) liquid_require(std::isfinite(Rd[9 * k + r]), "container transform must be finite");
        for(int r = 0; r < 3; ++r) liquid_require(std::isfinite(td[3 * k + r]), "container translation must be finite");
        for(int r = 0; r < nprof[k]; ++r)
        {
            const int i = LIQ_PROF_N * k + r;
            liquid_require(std::isfinite(py[i]) && finite_nonnegative(pr[i]), "invalid container profile height or radius");
            liquid_require(r == 0 || py[i] > py[i - 1], "container profile heights must be strictly increasing");
        }
        liquid_require(std::isfinite(y_top[k]) && finite_nonnegative(band[k]) && (slip[k] == 0 || slip[k] == 1),
                       "invalid container top, shell band or slip switch");
        auto& C = c[k];
        C.body  = body[k];
        for(int r = 0; r < 9; ++r) C.Rd[r] = Rd[9 * k + r];
        for(int r = 0; r < 3; ++r) C.td[r] = td[3 * k + r];
        C.n     = nprof[k];
        for(int r = 0; r < LIQ_PROF_N; ++r) { C.py[r] = py[LIQ_PROF_N * k + r]; C.pr[r] = pr[LIQ_PROF_N * k + r]; }
        C.y_top = y_top[k];
        C.band  = band[k];
        C.slip  = slip[k];
    }
    impl.liquid->P.wall_mass = new_mass;
    impl.liquid->P.ground_bc = new_ground;
    impl.liquid->set_containers(c, reinterpret_cast<const double*>(impl.ipc.m_abd_sim_data->device.body_id_to_q.data()),
                                reinterpret_cast<const double*>(impl.ipc.m_abd_sim_data->device.body_id_to_q_v.data()));
}

int SimEngine::count_liquid_in_pump() const
{
    if(!m_impl->liquid || m_impl->liquid->pump_r <= 0.0) return 0;
    return m_impl->liquid->count_in_pump();
}

int SimEngine::get_liquid_particle_count() const
{
    return m_impl->liquid ? m_impl->liquid->n_particles : 0;
}
void SimEngine::set_liquid_pump_chamber(const double* a, const double* b, double radius, double V_cav, double p0, double bore_radius)
{
    if(!m_impl->liquid) return;
    m_impl->liquid->set_pump_chamber(make_double3(a[0], a[1], a[2]), make_double3(b[0], b[1], b[2]), radius, V_cav, p0, bore_radius);
}
void SimEngine::get_liquid_pump_state(double* out6) const
{
    for(int i = 0; i < 6; ++i) out6[i] = m_impl->liquid ? m_impl->liquid->h_pump_state[i] : 0.0;
}
void SimEngine::get_liquid_ghost_reaction(double* out3)
{
    out3[0] = out3[1] = out3[2] = 0.0;
    if(m_impl->liquid) m_impl->liquid->get_ghost_reaction(m_impl->d_tetMesh.vertexes, out3);
}
int SimEngine::get_liquid_wall_forces(double* out3, int n) const
{
    if(!m_impl->liquid) { if(n > 0) std::fill(out3, out3 + 3 * (size_t)n, 0.0); return 0; }
    return m_impl->liquid->get_wall_forces(out3, n, m_impl->ipc.IPC_dt);
}

void SimEngine::get_liquid_particles(double* out) const
{
    if(m_impl->liquid) m_impl->liquid->get_particles(out);
}
void SimEngine::get_liquid_velocities(double* out) const
{
    if(m_impl->liquid) m_impl->liquid->get_particle_velocities(out);
}
void SimEngine::get_liquid_J(double* out) const
{
    if(m_impl->liquid) m_impl->liquid->get_particle_J(out);
}
void SimEngine::set_liquid_J(const double* in)
{
    if(!m_impl->liquid) throw std::runtime_error("set_liquid_J: no liquid in this engine");
    m_impl->liquid->set_particle_J(in);
}
void SimEngine::set_liquid_visc(double mu)
{
    if(!m_impl->liquid) throw std::runtime_error("set_liquid_visc: no liquid in this engine");
    if(!(std::isfinite(mu) && mu >= 0.0 && mu <= 100.0)) throw std::invalid_argument("set_liquid_visc: mu must be in [0, 100] Pa s");
    m_impl->liquid->P.visc = mu;   // read per step by the viscous assembly / energy (no buffer or layout depends on it)
}
void SimEngine::get_liquid_damage(int* out) const
{
    if(m_impl->liquid) m_impl->liquid->get_particle_damage(out);
}
void SimEngine::set_liquid_particle_material(const double* young_scale, const double* damage_scale, int n)
{
    if(!m_impl->liquid) throw std::runtime_error("set_liquid_particle_material: no liquid (call after finalize())");
    m_impl->liquid->set_particle_material(young_scale, damage_scale, n);
}
void SimEngine::set_liquid_cutter(int body_offset)
{
    if(body_offset < 0 || body_offset >= (int)m_impl->load_records.size())
        throw std::runtime_error("set_liquid_cutter: invalid body_offset " + std::to_string(body_offset));
    m_impl->liquid_cutter = body_offset;
}
void SimEngine::set_liquid_cut_plane(const double* M12, double zm, double s0, double ds, const double* edge, int K, double lead, double band)
{
    if(!m_impl->liquid || !m_impl->finalized) throw std::runtime_error("set_liquid_cut_plane: call after finalize() on a scene with an MPM solid");
    m_impl->liquid->set_cut_plane(M12, zm, s0, ds, edge, K, lead, band);
}
void SimEngine::set_liquid_pieces(const int* ids, int n, double contact_spacings)
{
    if(!m_impl->liquid || !m_impl->finalized) throw std::runtime_error("set_liquid_pieces: call after finalize() on a scene with an MPM solid");
    m_impl->liquid->set_pieces(ids, n, contact_spacings);
}
int SimEngine::get_liquid_cut_masked() const
{
    return m_impl->liquid ? m_impl->liquid->h_cut_masked : 0;
}
void SimEngine::get_liquid_plastic_strain(double* out) const
{
    if(m_impl->liquid) m_impl->liquid->get_particle_plastic_strain(out);
}
void SimEngine::get_liquid_stats(int* out) const
{
    for(int i = 0; i < 19; ++i) out[i] = 0;
    if(!m_impl->liquid) return;
    auto& L = *m_impl->liquid;
    for(int i = 0; i < 12; ++i) out[7 + i] = L.h_fallback[i];
    out[0] = L.h_active_cells;
    out[1] = L.h_active_nodes;
    out[2] = L.P.node_pool;
    out[3] = L.node_slot_base;
    out[4] = L.particle_slot_base;
    out[5] = L.body_id_nodes;
    out[6] = L.body_id_particles;
}

int SimEngine::get_vertex_count() const
{
    return m_impl->ipc.vertexNum;
}

uintptr_t SimEngine::get_vertices_device_ptr() const
{
    // [gpu-direct] Raw device pointer to the global vertex buffer (double3*,
    // length vertexNum). Lets an external GPU framework (Warp) read FEM vertex
    // positions straight from device memory without a host round-trip. Valid
    // after finalize(); contents update after each step().
    return reinterpret_cast<uintptr_t>(m_impl->ipc._vertexes);
}

int SimEngine::get_surface_face_count() const
{
    return static_cast<int>(m_impl->tetMesh.surface.size());
}

int SimEngine::get_surface_vertex_count() const
{
    return static_cast<int>(m_impl->tetMesh.surfVerts.size());
}

void SimEngine::get_vertex_positions(double* out_xyz, int count) const
{
    int n = std::min(count, static_cast<int>(m_impl->ipc.vertexNum));
    if(n <= 0) return;

    // [MAS-perm] Transparent unscramble. perm[i] = j means engine-internal
    // vertex i corresponds to input-mesh vertex j. We want user-facing
    // output in input order: out[j] = engine_pos[i] for each i.
    // If perm is empty / mismatched, fall back to identity (raw copy).
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    bool use_perm = !perm.empty() && static_cast<int>(perm.size()) >= n;
    if(!use_perm)
    {
        CUDA_SAFE_CALL(cudaMemcpy(out_xyz, m_impl->ipc._vertexes,
                                  n * sizeof(double3), cudaMemcpyDeviceToHost));
        return;
    }
    // Read engine-order vertices to a temp buffer, then permute into out.
    std::vector<double3> tmp(n);
    CUDA_SAFE_CALL(cudaMemcpy(tmp.data(), m_impl->ipc._vertexes,
                              n * sizeof(double3), cudaMemcpyDeviceToHost));
    for(int i = 0; i < n; i++)
    {
        int j = perm[i];
        if(j < 0 || j >= n)
        {
            // Defensive: out-of-range perm entry, fall back to identity for this slot.
            out_xyz[3 * i + 0] = tmp[i].x;
            out_xyz[3 * i + 1] = tmp[i].y;
            out_xyz[3 * i + 2] = tmp[i].z;
            continue;
        }
        out_xyz[3 * j + 0] = tmp[i].x;
        out_xyz[3 * j + 1] = tmp[i].y;
        out_xyz[3 * j + 2] = tmp[i].z;
    }
}

void SimEngine::get_surface_faces(uint32_t* out_idx, int face_count) const
{
    int n = std::min(face_count, static_cast<int>(m_impl->tetMesh.surface.size()));
    if(n <= 0) return;

    // [MAS-perm] Map engine face indices (a, b, c) to input-mesh indices via perm.
    // Output triangle vertices reference vertex_metis_to_input[engine_idx].
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    bool use_perm = !perm.empty()
                    && static_cast<int>(perm.size()) >= m_impl->ipc.vertexNum;
    if(!use_perm)
    {
        std::memcpy(out_idx, m_impl->tetMesh.surface.data(), n * sizeof(uint3));
        return;
    }
    const auto& surf = m_impl->tetMesh.surface;
    for(int i = 0; i < n; i++)
    {
        const uint3& f = surf[i];
        out_idx[3 * i + 0] = static_cast<uint32_t>(perm[f.x]);
        out_idx[3 * i + 1] = static_cast<uint32_t>(perm[f.y]);
        out_idx[3 * i + 2] = static_cast<uint32_t>(perm[f.z]);
    }
}

void SimEngine::get_surface_vertex_indices(uint32_t* out_idx, int count) const
{
    int n = std::min(count, static_cast<int>(m_impl->tetMesh.surfVerts.size()));
    if(n <= 0) return;

    // [MAS-perm] surfVerts stores engine-order vertex indices; translate to
    // input-order via perm so user-facing indexing is consistent with
    // get_vertices() / get_surface_faces().
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    bool use_perm = !perm.empty()
                    && static_cast<int>(perm.size()) >= m_impl->ipc.vertexNum;
    if(!use_perm)
    {
        std::memcpy(out_idx, m_impl->tetMesh.surfVerts.data(), n * sizeof(uint32_t));
        return;
    }
    const auto& sv = m_impl->tetMesh.surfVerts;
    for(int i = 0; i < n; i++)
        out_idx[i] = static_cast<uint32_t>(perm[sv[i]]);
}

// ======================== joint control ========================
int SimEngine::get_num_revolute_joints() const
{
    return static_cast<int>(m_impl->tetMesh.joint_angle_controls.size());
}

int SimEngine::get_num_prismatic_joints() const
{
    return static_cast<int>(m_impl->tetMesh.prismatic_drive_controls.size());
}

JointInfo SimEngine::get_revolute_joint_info(int idx) const
{
    const auto& ctrl = m_impl->tetMesh.joint_angle_controls.at(idx);
    return JointInfo{
        ctrl.joint_name,
        ctrl.lower_limit,
        ctrl.upper_limit,
        ctrl.target_angle,
        ctrl.strength_ratio,
        false
    };
}

JointInfo SimEngine::get_prismatic_joint_info(int idx) const
{
    const auto& ctrl = m_impl->tetMesh.prismatic_drive_controls.at(idx);
    return JointInfo{
        ctrl.joint_name,
        ctrl.lower_limit,
        ctrl.upper_limit,
        ctrl.target_distance,
        ctrl.strength_ratio,
        true
    };
}

void SimEngine::set_revolute_target(int idx, double angle_rad)
{
    m_impl->tetMesh.joint_angle_controls.at(idx).target_angle = angle_rad;
}

void SimEngine::set_revolute_torque(int idx, double torque)
{
    // [force-control] Torque control on a revolute driving joint. Adds the
    // generalized force -tau*dtheta/dq to the driving gradient (no Hessian),
    // independent of the PD term. For PURE torque control, also call
    // set_revolute_strength(idx, 0). Synced to GPU each step via
    // update_revolute_driving_targets. Mirrors libuipc external joint torque.
    m_impl->tetMesh.joint_angle_controls.at(idx).ext_torque = torque;
}

void SimEngine::set_revolute_initial_offset(int idx, double offset_rad)
{
    m_impl->tetMesh.joint_angle_controls.at(idx).initial_angle_offset = offset_rad;
}

void SimEngine::set_prismatic_target(int idx, double distance_m)
{
    m_impl->tetMesh.prismatic_drive_controls.at(idx).target_distance = distance_m;
}

void SimEngine::set_prismatic_force(int idx, double force)
{
    // [force-control] External force (N) along a prismatic driving joint's axis.
    // Pushes child along +axis (parent gets the reaction) via the q_tilde path
    // (no Hessian), independent of the PD term. For PURE force control, also
    // call set_prismatic_strength(idx, 0). Synced to GPU each step via
    // update_prismatic_driving_targets. Mirrors libuipc external prismatic force.
    m_impl->tetMesh.prismatic_drive_controls.at(idx).ext_force = force;
}

void SimEngine::set_revolute_strength(int idx, double strength)
{
    m_impl->tetMesh.joint_angle_controls.at(idx).strength_ratio = strength;
}

void SimEngine::set_prismatic_strength(int idx, double strength)
{
    m_impl->tetMesh.prismatic_drive_controls.at(idx).strength_ratio = strength;
}

void SimEngine::set_fixed_joint_strength(int idx, double kappa)
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_system) {
        std::cerr << "[set_fixed_joint_strength] sim not finalized" << std::endl;
        return;
    }
    auto& abd_sys = *impl.ipc.m_abd_system;
    if(idx < 0 || idx >= abd_sys.m_num_joints) {
        std::cerr << "[set_fixed_joint_strength] idx " << idx
                  << " out of range [0," << abd_sys.m_num_joints << ")" << std::endl;
        return;
    }

    // Read current GPU data for this joint, modify kappa, write back.
    JointConstraintGPUData host_jd;
    CUDA_SAFE_CALL(cudaMemcpy(&host_jd,
                              abd_sys.m_joint_data.data() + idx,
                              sizeof(JointConstraintGPUData),
                              cudaMemcpyDeviceToHost));
    host_jd.kappa = static_cast<Float>(kappa);
    CUDA_SAFE_CALL(cudaMemcpy(abd_sys.m_joint_data.data() + idx,
                              &host_jd,
                              sizeof(JointConstraintGPUData),
                              cudaMemcpyHostToDevice));
    abd_sys.invalidate_joint_hess_cache();
    std::cout << "[set_fixed_joint_strength] joint #" << idx
              << " kappa = " << kappa << std::endl;
}

void SimEngine::set_body_animated_target(int body_id,
                                         double target_x, double target_y, double target_z,
                                         double strength)
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_sim_data) return;

    int num_bodies = impl.ipc.abd_fem_count_info.abd_body_num;
    if(body_id < 0 || body_id >= num_bodies) return;

    if(impl.d_tetMesh.body_motor_params == nullptr) {
        // Buffer wasn't allocated (no motor_infos at finalize time).  Allocate
        // it here so per-step Animated drive can be set on bodies that
        // weren't pre-registered with body_motor_infos.
        size_t bytes = (size_t)num_bodies * 5 * sizeof(double);
        CUDA_SAFE_CALL(cudaMalloc((void**)&impl.d_tetMesh.body_motor_params, bytes));
        CUDA_SAFE_CALL(cudaMemset(impl.d_tetMesh.body_motor_params, 0, bytes));
    }

    double host_params[5] = {target_x, target_y, target_z, strength, 0.0};
    CUDA_SAFE_CALL(cudaMemcpy(impl.d_tetMesh.body_motor_params + body_id * 5,
                              host_params,
                              5 * sizeof(double),
                              cudaMemcpyHostToDevice));
}

void SimEngine::set_urdf_mesh_override(const std::string& link_name,
                                       const std::string& msh_path,
                                       double young_modulus)
{
    m_impl->pending_urdf_mesh_overrides[link_name] = {msh_path, young_modulus};
}

Eigen::Matrix4d SimEngine::get_urdf_link_transform(const std::string& link_name) const
{
    auto it = m_impl->urdf_link_transforms.find(link_name);
    if(it == m_impl->urdf_link_transforms.end()) {
        std::cerr << "[get_urdf_link_transform] link '" << link_name
                  << "' not found (URDF not loaded or wrong name)" << std::endl;
        return Eigen::Matrix4d::Identity();
    }
    return it->second;
}

void SimEngine::set_abd_body_density(int body_id, double density)
{
    // Override one ABD body's density (mass = density * volume). Must be called
    // AFTER the body is loaded and BEFORE finalize(). The ABDSystem does not
    // exist yet at this point (it is created inside build_gipc_system during
    // finalize), so we stash the override on GIPC; build_gipc_system transfers
    // it to the ABDSystem right before the per-body mass setup runs.
    m_impl->ipc.m_pending_abd_density[body_id] = density;
}

void SimEngine::set_abd_body_mass(int body_id, double mass)
{
    if(body_id < 0)
        throw std::runtime_error("set_abd_body_mass: body_id must be non-negative");
    if(!(mass > 0.0) || !std::isfinite(mass))
        throw std::runtime_error("set_abd_body_mass: mass must be finite and > 0");
    m_impl->ipc.m_pending_abd_mass[body_id] = mass;
}

void SimEngine::set_abd_body_inertia(int body_id, double mass,
                                     const double* com3, const double* inertia9)
{
    // Override one ABD body's inertial properties (mass, COM, 3x3 inertia about
    // the COM) — e.g. from URDF inertial tags via Newton body_mass/body_com/
    // body_inertia — instead of deriving them from the welded collision mesh,
    // whose centroid can be far off for a multi-shape link and skew the joint
    // driving torque. Stashed on GIPC (ABDSystem not built yet); transferred at
    // finalize. com/inertia are in the SAME world/load frame as the mesh verts.
    GIPC::PendingInertia pi;
    pi.mass = mass;
    for(int i = 0; i < 3; i++) pi.com[i] = com3[i];
    for(int i = 0; i < 9; i++) pi.inertia[i] = inertia9[i];
    m_impl->ipc.m_pending_abd_inertia[body_id] = pi;
}

void SimEngine::set_body_external_force(int body_id,
                                       double fx, double fy, double fz)
{
    // [force-control] Set the per-body external LINEAR force (N) on an ABD body.
    // Persistent until changed; pass (0,0,0) to clear. Enters the sim as an
    // acceleration M^{-1}F in q_tilde (cal_q_tilde.cu) — same path as gravity,
    // mirroring libuipc AffineBodyExternalBodyForce. (Prototype: linear only;
    // the buffer is a full 12-DOF wrench, so an affine/torque term can be added
    // by writing components [3:12].)
    auto& impl  = *m_impl;
    int   n_abd = static_cast<int>(impl.tetMesh.abd_fem_count_info.abd_body_num);
    if(body_id < 0 || body_id >= n_abd)
    {
        std::cerr << "[set_body_external_force] body_id " << body_id
                  << " is not an ABD body (n_abd=" << n_abd << ")" << std::endl;
        return;
    }
    if(!impl.ipc.m_abd_sim_data)
    {
        std::cerr << "[set_body_external_force] sim not finalized" << std::endl;
        return;
    }
    auto& f_buf = impl.ipc.m_abd_sim_data->device.body_id_to_abd_ext_force;
    if(static_cast<int>(f_buf.size()) <= body_id)
    {
        std::cerr << "[set_body_external_force] body_id " << body_id
                  << " out of range (size=" << f_buf.size() << ")" << std::endl;
        return;
    }
    Eigen::Matrix<double, 12, 1> F = Eigen::Matrix<double, 12, 1>::Zero();
    F[0] = fx; F[1] = fy; F[2] = fz;
    CUDA_SAFE_CALL(cudaMemcpy(f_buf.data() + body_id, F.data(),
                              sizeof(double) * 12, cudaMemcpyHostToDevice));
}

void SimEngine::set_body_external_wrench(int body_id, const double* w12)
{
    // [force-control] Set the FULL 12-DOF external generalized force on an ABD
    // body: w[0:3] = linear force, w[3:12] = affine force (row-major vec(F_A)).
    // An affine wrench with w[5]=+omega, w[9]=-omega is a torque about Y (the
    // skew-symmetric part spins the body), mirroring libuipc's body-force test
    // which combines an orbiting linear force with a spinning affine term.
    auto& impl  = *m_impl;
    int   n_abd = static_cast<int>(impl.tetMesh.abd_fem_count_info.abd_body_num);
    if(body_id < 0 || body_id >= n_abd)
    {
        std::cerr << "[set_body_external_wrench] body_id " << body_id
                  << " is not an ABD body (n_abd=" << n_abd << ")" << std::endl;
        return;
    }
    if(!impl.ipc.m_abd_sim_data)
    {
        std::cerr << "[set_body_external_wrench] sim not finalized" << std::endl;
        return;
    }
    auto& f_buf = impl.ipc.m_abd_sim_data->device.body_id_to_abd_ext_force;
    if(static_cast<int>(f_buf.size()) <= body_id)
    {
        std::cerr << "[set_body_external_wrench] body_id " << body_id
                  << " out of range (size=" << f_buf.size() << ")" << std::endl;
        return;
    }
    CUDA_SAFE_CALL(cudaMemcpy(f_buf.data() + body_id, w12,
                              sizeof(double) * 12, cudaMemcpyHostToDevice));
}

void SimEngine::set_body_apply_gravity(int body_id, bool enabled)
{
    auto& impl = *m_impl;
    int n_abd = static_cast<int>(impl.tetMesh.abd_fem_count_info.abd_body_num);

    if(body_id < n_abd)
    {
        // ABD body: gravity is precomputed at finalize as a 12-DOF
        // body_id_to_abd_gravity[i] vector. apply_gravity[] (per-vertex) is
        // ignored for ABD verts. To toggle, zero/restore the cached vector.
        if(!impl.ipc.m_abd_sim_data) {
            std::cerr << "[set_body_apply_gravity] sim not finalized" << std::endl;
            return;
        }

        using Vec12 = Eigen::Matrix<double, 12, 1>;
        auto& g_buf = impl.ipc.m_abd_sim_data->device.body_id_to_abd_gravity;
        if(static_cast<int>(g_buf.size()) <= body_id) {
            std::cerr << "[set_body_apply_gravity] ABD body_id " << body_id
                      << " out of range (size=" << g_buf.size() << ")" << std::endl;
            return;
        }

        if(!enabled) {
            // Cache current gravity (so we can restore it).
            Vec12 host_g = Vec12::Zero();
            CUDA_SAFE_CALL(cudaMemcpy(host_g.data(),
                                      g_buf.data() + body_id,
                                      sizeof(Vec12), cudaMemcpyDeviceToHost));
            impl.disabled_abd_gravity_cache[body_id] = host_g;

            Vec12 zero = Vec12::Zero();
            CUDA_SAFE_CALL(cudaMemcpy(g_buf.data() + body_id,
                                      zero.data(),
                                      sizeof(Vec12), cudaMemcpyHostToDevice));
        } else {
            // Restore from cache if we previously disabled it
            auto it = impl.disabled_abd_gravity_cache.find(body_id);
            if(it != impl.disabled_abd_gravity_cache.end()) {
                CUDA_SAFE_CALL(cudaMemcpy(g_buf.data() + body_id,
                                          it->second.data(),
                                          sizeof(Vec12), cudaMemcpyHostToDevice));
                impl.disabled_abd_gravity_cache.erase(it);
            }
        }
        return;
    }

    // FEM body: per-vertex apply_gravity[] flag
    const auto& pt2body = impl.tetMesh.point_id_to_body_id;
    if(pt2body.empty() || impl.d_tetMesh.apply_gravity == nullptr) return;

    int v_start = -1, v_end = -1;
    int N = static_cast<int>(pt2body.size());
    for(int i = 0; i < N; i++)
    {
        if(pt2body[i] == body_id)
        {
            if(v_start < 0) v_start = i;
            v_end = i + 1;
        }
    }
    if(v_start < 0) {
        std::cerr << "[set_body_apply_gravity] body_id " << body_id
                  << " has no vertices" << std::endl;
        return;
    }

    int n = v_end - v_start;
    std::vector<int> host_flags(n, enabled ? 1 : 0);
    CUDA_SAFE_CALL(cudaMemcpy(impl.d_tetMesh.apply_gravity + v_start,
                              host_flags.data(),
                              n * sizeof(int),
                              cudaMemcpyHostToDevice));
    for(int i = v_start; i < v_end; i++)
        impl.tetMesh.apply_gravity[i] = enabled ? 1 : 0;
}

void SimEngine::set_max_revolute_step_per_frame(double rad)
{
    auto& impl = *m_impl;
    if(impl.ipc.m_abd_system)
    {
        impl.ipc.m_abd_system->parms.max_revolute_step_per_frame = rad;
    }
}

void SimEngine::set_max_prismatic_step_per_frame(double m)
{
    auto& impl = *m_impl;
    if(impl.ipc.m_abd_system)
    {
        impl.ipc.m_abd_system->parms.max_prismatic_step_per_frame = m;
    }
}

double SimEngine::get_revolute_target(int idx) const
{
    return m_impl->tetMesh.joint_angle_controls.at(idx).target_angle;
}

double SimEngine::get_prismatic_target(int idx) const
{
    return m_impl->tetMesh.prismatic_drive_controls.at(idx).target_distance;
}

double SimEngine::get_prismatic_drive_force(int idx) const
{
    // [force-control] Current prismatic DRIVING force = K*(target - d), where
    // d = (Cq - Cp).dot(t) is the current opening along the joint axis. Used by
    // force-limited position control: advance the target toward closed until
    // this force reaches the desired F_max, then hold (real-gripper behavior).
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_system || !impl.ipc.m_abd_sim_data)
        return 0.0;
    auto& sys = *impl.ipc.m_abd_system;
    if(idx < 0 || idx >= sys.m_num_prismatic_driving)
        return 0.0;

    PrismaticDrivingGPUData drv;
    CUDA_SAFE_CALL(cudaMemcpy(&drv, sys.m_prismatic_driving_data.data() + idx,
                              sizeof(PrismaticDrivingGPUData), cudaMemcpyDeviceToHost));

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    auto& q_buf = impl.ipc.m_abd_sim_data->device.body_id_to_q;
    Vec12 qp, qc;
    CUDA_SAFE_CALL(cudaMemcpy(&qp, q_buf.data() + drv.parent_body_id,
                              sizeof(Vec12), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(&qc, q_buf.data() + drv.child_body_id,
                              sizeof(Vec12), cudaMemcpyDeviceToHost));

    auto worldpt = [](const Vec12& q, const Vector3& xb) -> Vector3 {
        Matrix3x3 A;
        A.row(0) = q.segment<3>(3).transpose();
        A.row(1) = q.segment<3>(6).transpose();
        A.row(2) = q.segment<3>(9).transpose();
        return Vector3(q.segment<3>(0) + A * xb);
    };
    Matrix3x3 Ac;
    Ac.row(0) = qc.segment<3>(3).transpose();
    Ac.row(1) = qc.segment<3>(6).transpose();
    Ac.row(2) = qc.segment<3>(9).transpose();

    Vector3 Cp = worldpt(qp, drv.Cp_bar);
    Vector3 Cq = worldpt(qc, drv.Cq_bar);
    Vector3 t  = Ac * drv.tq_bar;
    double  d  = (Cq - Cp).dot(t);
    // [force-control][FIX] Joint driving energies are assembled into the
    // incremental potential WITHOUT a dt^2 factor (they act as stiff penalties
    // next to the kinetic term; see setup_abd_system_gradient_and_hessian.cu),
    // so the PHYSICAL spring force is K*(target-d)/dt^2. The raw K*(target-d)
    // under-reported by exactly 1/dt^2 — measured 0.005 N reported while the
    // pads statically carried 186 N (K=33 N-per-metre-of-lag, lag 0.141 mm,
    // dt 5 ms: 33*1.413e-4/2.5e-5 = 186.6 N).
    double dt = static_cast<double>(impl.ipc.IPC_dt);
    return static_cast<double>(drv.stiffness)
           * (static_cast<double>(drv.target_distance) - d) / (dt * dt);
}

double SimEngine::get_revolute_drive_torque(int idx) const
{
    // [force-control] Current revolute DRIVING torque in N*m: K*wrap(target -
    // theta)/dt^2, the rotational twin of get_prismatic_drive_force (same
    // no-dt^2 assembly convention, same 1/dt^2 physical conversion). Added so
    // the torque readback cannot be re-derived with the raw-K mistake.
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_system || !impl.ipc.m_abd_sim_data)
        return 0.0;
    auto& sys = *impl.ipc.m_abd_system;
    if(idx < 0 || idx >= sys.m_num_revolute_driving)
        return 0.0;

    RevoluteDrivingGPUData drv;
    CUDA_SAFE_CALL(cudaMemcpy(&drv, sys.m_revolute_driving_data.data() + idx,
                              sizeof(RevoluteDrivingGPUData), cudaMemcpyDeviceToHost));

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    auto& q_buf = impl.ipc.m_abd_sim_data->device.body_id_to_q;
    Vec12 q1, q2;
    CUDA_SAFE_CALL(cudaMemcpy(&q1, q_buf.data() + drv.parent_body_id,
                              sizeof(Vec12), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(&q2, q_buf.data() + drv.child_body_id,
                              sizeof(Vec12), cudaMemcpyDeviceToHost));

    Eigen::Matrix3d A1, A2;
    A1.row(0) = q1.segment<3>(3).transpose();
    A1.row(1) = q1.segment<3>(6).transpose();
    A1.row(2) = q1.segment<3>(9).transpose();
    A2.row(0) = q2.segment<3>(3).transpose();
    A2.row(1) = q2.segment<3>(6).transpose();
    A2.row(2) = q2.segment<3>(9).transpose();

    Eigen::Vector3d p  = A1 * drv.p_bar;
    Eigen::Vector3d pN = A1 * drv.pN_bar;
    Eigen::Vector3d qd = A2 * drv.q_bar;
    Eigen::Vector3d qN = A2 * drv.qN_bar;
    double cos_t = 0.5 * (p.dot(qd) + pN.dot(qN));
    double sin_t = 0.5 * (qd.dot(pN) - qN.dot(p));
    double theta = std::atan2(sin_t, cos_t);

    // EXACT derivative of the driving energy E = 0.5*K*(sin^2 d + b*(1-cos d)^2)
    // (abd_driving_joint.h, beta = 0.02), d = theta - target:
    //   tau = dE/dd / dt^2 = K * sin(d) * (cos(d) + b*(1-cos(d))) / dt^2.
    // Sign: positive torque drives theta toward the target. Note drv.target_angle
    // is the GPU's rate-limited target (max_revolute_step_per_frame), i.e. the
    // spring setpoint actually in force this frame — the right one to read.
    constexpr double beta = 0.02;
    double d   = theta - static_cast<double>(drv.target_angle);
    d          = std::atan2(std::sin(d), std::cos(d));      // wrap to (-pi, pi]
    double dt  = static_cast<double>(impl.ipc.IPC_dt);
    double dEdd = std::sin(d) * (std::cos(d) + beta * (1.0 - std::cos(d)));
    return -static_cast<double>(drv.stiffness) * dEdd / (dt * dt);
}

void SimEngine::get_vertex_contact_force_sum(int vert_offset, int vert_count,
                                             double* out3) const
{
    // [force-control][LEGACY UNITS] Body-body barrier GRADIENT sum over the
    // body's vertices: raw dE/dx = -force*dt^2, NOT Newtons; no ground, no
    // friction. Kept for pre-0.8.4 callers; physical forces in Newtons come
    // from get_vertex_contact_forces. Historical intent (grip reaction) — the
    // correct signal for true force control. Uses the collision pairs from the
    // last step(); call AFTER eng.step().
    out3[0] = out3[1] = out3[2] = 0.0;
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    int   nv   = static_cast<int>(g.vertexNum);
    if(nv <= 0 || vert_offset < 0 || vert_count <= 0 || vert_offset + vert_count > nv)
        return;
    if(g.m_skip_all_collision)
        return;

    // Re-detect contacts at the CURRENT (post-step) state: the solver clears the
    // DCD pair count after a step, so we rebuild the BVH + collision pairs here
    // before evaluating the barrier (contact) gradient.
    g.buildBVH();
    g.buildCP();
    if(getenv("STIFF_CONTACT_DBG"))
        fprintf(stderr, "[contact_dbg] h_cpNum0=%u h_gpNum=%u Kappa=%g dHat=%g nv=%d\n",
                g.h_cpNum[0], g.h_gpNum, g.Kappa, g.dHat, nv);
    if(g.h_cpNum[0] < 1 && g.h_gpNum < 1)
        return;  // nothing in contact (neither body-body nor ground)

    double3* d_grad = nullptr;
    CUDA_SAFE_CALL(cudaMalloc(&d_grad, nv * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMemset(d_grad, 0, nv * sizeof(double3)));
    g.zeroBinnedGrad();                       // [4.3] calBarrierGradient scatters to binned buf
    g.calBarrierGradient(d_grad, g.Kappa);    // body-body (DCD) contact force per vertex (→ binned)
    g.combineBinnedGrad(d_grad);              // [4.3] fold binned contact force into d_grad
    g.computeGroundGradient(d_grad, g.Kappa); // ground half-plane contact force per vertex
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    std::vector<double3> h(vert_count);
    CUDA_SAFE_CALL(cudaMemcpy(h.data(), d_grad + vert_offset,
                              vert_count * sizeof(double3), cudaMemcpyDeviceToHost));
    double sx = 0, sy = 0, sz = 0;
    for(int i = 0; i < vert_count; i++) { sx += h[i].x; sy += h[i].y; sz += h[i].z; }
    out3[0] = sx; out3[1] = sy; out3[2] = sz;
    CUDA_SAFE_CALL(cudaFree(d_grad));
}

// ============================================================================
// Contact-pair "clean export layer"
// ----------------------------------------------------------------------------
// The solver stores collision pairs as MMCVID int4 (sign-packed {type,
// degeneracy} state, inherited from GIPC). That packing is load-bearing inside
// the contact kernels, so we DON'T touch it. Instead, anything OUTSIDE the
// solver (contact sensor, per-pair force, debug viz) goes through this single
// decode into a clean int4 of plain vertex indices ({v0,v1,v2,v3}, -1 padded
// for PP/PE), UIPC-style. The decode runs ON the readback path only — never in
// engine.step() — so it adds zero cost to training / batched solves.
//
// Sign-encoding decoded here (mirrors the barrier-gradient kernels):
//   .x >= 0            -> EE: {.x, .y, .z, (.w>=0? .w : -.w-1)}
//   .x <  0 (v0=-.x-1) -> .z<0: (.y<0 ? {v0,-.y-1,-.z-1,-.w-1} : PP {v0,.y,-1,-1})
//                         .w<0: (.y<0 ? {v0,-.y-1,.z,-.w-1}    : PE {v0,.y,.z,-1})
//                         else: PT {v0,.y,.z,.w}
__host__ __device__ static int4 _decode_pair_clean(int4 m)
{
    int v0, v1, v2, v3;
    v0 = v1 = v2 = v3 = -1;
    if(m.x >= 0)
    {
        v0 = m.x; v1 = m.y; v2 = m.z; v3 = (m.w >= 0) ? m.w : (-m.w - 1);
    }
    else
    {
        int p0 = -m.x - 1;
        if(m.z < 0)
        {
            if(m.y < 0) { v0 = p0; v1 = -m.y - 1; v2 = -m.z - 1; v3 = -m.w - 1; }
            else        { v0 = p0; v1 = m.y; }
        }
        else if(m.w < 0)
        {
            if(m.y < 0) { v0 = p0; v1 = -m.y - 1; v2 = m.z; v3 = -m.w - 1; }
            else        { v0 = p0; v1 = m.y; v2 = m.z; }
        }
        else { v0 = p0; v1 = m.y; v2 = m.z; v3 = m.w; }
    }
    return make_int4(v0, v1, v2, v3);
}

__global__ static void _decodeCleanContactPairs(const int4* mmcvid, int4* clean, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= n)
        return;
    clean[idx] = _decode_pair_clean(mmcvid[idx]);
}

int SimEngine::get_collision_pairs_clean(int* out_flat) const
{
    // Decode the current body-body collision pairs into clean vertex-index
    // 4-tuples (row-major int4 -> out_flat[4*i .. 4*i+3], -1 padded). Returns
    // the pair count. Rebuilds contacts at the current (post-step) state.
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    if(g.m_skip_all_collision)
        return 0;
    g.buildBVH();
    g.buildCP();
    int ncp = static_cast<int>(g.h_cpNum[0]);
    if(ncp < 1)
        return 0;

    int4* d_clean = nullptr;
    CUDA_SAFE_CALL(cudaMalloc(&d_clean, ncp * sizeof(int4)));
    int threads = 256, blocks = (ncp + threads - 1) / threads;
    _decodeCleanContactPairs<<<blocks, threads>>>(g._collisonPairs, d_clean, ncp);
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    if(out_flat != nullptr)
        CUDA_SAFE_CALL(cudaMemcpy(out_flat, d_clean, ncp * sizeof(int4), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaFree(d_clean));
    return ncp;
}

// [Step B] Compute per-contact forces into grow-only device buffers. Returns the
// contact count (h_cpNum + h_gpNum). Buffers are read-only views valid until the
// next call; fetch device pointers via contacts_pair_ptr()/contacts_force_ptr().
// Call AFTER step().
int SimEngine::compute_contacts(bool rebuild)
{
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    impl.contact_count = 0;
    if(g.m_skip_all_collision || g.vertexNum <= 0)
        return 0;
    // By default REUSE the contact set the solver already built during the last
    // step() (BVH + collision pairs persist in _collisonPairs / _environment_
    // collisionPair with counts h_cpNum/h_gpNum) — like UIPC, where contacts are
    // queryable after world.advance() without a rebuild. Pass rebuild=true only
    // when calling outside the post-step window.
    if(rebuild)
    {
        g.buildBVH();
        g.buildCP();
    }
    int n = (int)g.h_cpNum[0] + (int)g.h_gpNum;
    if(n <= 0)
        return 0;
    if(n > impl.contact_cap)
    {
        if(impl.d_contact_pair)  CUDA_SAFE_CALL(cudaFree(impl.d_contact_pair));
        if(impl.d_contact_force) CUDA_SAFE_CALL(cudaFree(impl.d_contact_force));
        impl.contact_cap = n + n / 2 + 64;  // grow with slack
        CUDA_SAFE_CALL(cudaMalloc((void**)&impl.d_contact_pair, impl.contact_cap * sizeof(int2)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&impl.d_contact_force, impl.contact_cap * sizeof(double3)));
    }
    impl.contact_count = g.exportContacts(impl.d_contact_pair, impl.d_contact_force);
    return impl.contact_count;
}

uintptr_t SimEngine::contacts_pair_ptr() const
{
    return reinterpret_cast<uintptr_t>(m_impl->d_contact_pair);
}

uintptr_t SimEngine::contacts_force_ptr() const
{
    return reinterpret_cast<uintptr_t>(m_impl->d_contact_force);
}

void SimEngine::get_pair_contact_force(int a_off, int a_cnt, int b_off, int b_cnt,
                                       double* out3) const
{
    // Net IPC contact (barrier) force on body A FROM body B: the barrier
    // gradient summed over A's vertices, restricted to collision pairs that
    // connect A's vertex range [a_off, a_off+a_cnt) and B's [b_off, b_off+b_cnt).
    // Used to populate the contact sensor's per-partner force_matrix_w. Call
    // AFTER step(). Returns the raw IP-scaled gradient (apply -1/dt^2 + sign on
    // the Python side, same convention as get_body_contact_force).
    out3[0] = out3[1] = out3[2] = 0.0;
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    int   nv   = static_cast<int>(g.vertexNum);
    if(nv <= 0 || a_off < 0 || a_cnt <= 0 || b_off < 0 || b_cnt <= 0)
        return;
    if(a_off + a_cnt > nv || b_off + b_cnt > nv)
        return;
    if(g.m_skip_all_collision)
        return;

    g.buildBVH();
    g.buildCP();
    int ncp = static_cast<int>(g.h_cpNum[0]);
    if(ncp < 1)
        return;  // no body-body pairs (ground-only contact has no partner body)

    std::vector<int4> h_pairs(ncp);
    CUDA_SAFE_CALL(cudaMemcpy(h_pairs.data(), g._collisonPairs,
                              ncp * sizeof(int4), cudaMemcpyDeviceToHost));

    // Membership test on the CLEAN decode (plain vertex indices); the gradient
    // re-run below keeps the ORIGINAL MMCVID so its {type,degeneracy} flags are
    // preserved. Clean decode is the single source of truth (_decode_pair_clean).
    std::vector<int4> filtered;
    filtered.reserve(ncp);
    for(int i = 0; i < ncp; i++)
    {
        int4 c = _decode_pair_clean(h_pairs[i]);
        int  verts[4] = {c.x, c.y, c.z, c.w};
        bool inA = false, inB = false;
        for(int k = 0; k < 4; k++)
        {
            int vv = verts[k];
            if(vv < 0) continue;  // -1 padding (PP/PE unused slots)
            if(vv >= a_off && vv < a_off + a_cnt) inA = true;
            if(vv >= b_off && vv < b_off + b_cnt) inB = true;
        }
        if(inA && inB)
            filtered.push_back(h_pairs[i]);
    }
    if(filtered.empty())
        return;

    int4* d_filtered = nullptr;
    CUDA_SAFE_CALL(cudaMalloc(&d_filtered, filtered.size() * sizeof(int4)));
    CUDA_SAFE_CALL(cudaMemcpy(d_filtered, filtered.data(),
                              filtered.size() * sizeof(int4), cudaMemcpyHostToDevice));

    double3* d_grad = nullptr;
    CUDA_SAFE_CALL(cudaMalloc(&d_grad, nv * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMemset(d_grad, 0, nv * sizeof(double3)));

    // Reuse the existing barrier-gradient kernel on just the filtered pairs by
    // temporarily pointing GIPC at our subset (synchronous readback context).
    int4*    saved_pairs = g._collisonPairs;
    uint32_t saved_cpNum = g.h_cpNum[0];
    g._collisonPairs = d_filtered;
    g.h_cpNum[0]     = static_cast<uint32_t>(filtered.size());
    g.zeroBinnedGrad();                      // [4.3] calBarrierGradient scatters to binned buf
    g.calBarrierGradient(d_grad, g.Kappa);
    g.combineBinnedGrad(d_grad);             // [4.3] fold binned contact force into d_grad
    g._collisonPairs = saved_pairs;
    g.h_cpNum[0]     = saved_cpNum;
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    std::vector<double3> hg(a_cnt);
    CUDA_SAFE_CALL(cudaMemcpy(hg.data(), d_grad + a_off,
                              a_cnt * sizeof(double3), cudaMemcpyDeviceToHost));
    double sx = 0, sy = 0, sz = 0;
    for(int i = 0; i < a_cnt; i++) { sx += hg[i].x; sy += hg[i].y; sz += hg[i].z; }
    out3[0] = sx; out3[1] = sy; out3[2] = sz;
    CUDA_SAFE_CALL(cudaFree(d_filtered));
    CUDA_SAFE_CALL(cudaFree(d_grad));
}

// [force-control / GPU gate] On-device MAX stitch-spring stretch over a range of
// stitch springs [start, start+count). stretch_j = |vert[targetInd[j]] -
// vert[paired[j]]|. Single-block shared-memory max reduction; returns one scalar
// — so a force-gated gripper controller can read the grip signal WITHOUT a full
// vertex-array D2H (only 8 bytes come back). All work stays on the GPU.
__global__ static void _stitch_max_stretch_kernel(const double3* verts,
                                                  const uint32_t* targetInd,
                                                  const int* paired,
                                                  int start, int count,
                                                  double* out)
{
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    double local = 0.0;
    for(int j = tid; j < count; j += blockDim.x)
    {
        int idx = start + j;
        int ai  = paired[idx];
        if(ai < 0) continue;                 // -1 = functor target, not a stitch pair
        uint32_t fi = targetInd[idx];
        double3 a = verts[fi];
        double3 b = verts[ai];
        double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        double d  = sqrt(dx * dx + dy * dy + dz * dz);
        local = fmax(local, d);
    }
    sdata[tid] = local;
    __syncthreads();
    for(int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if(tid < s) sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if(tid == 0) out[0] = sdata[0];
}

double SimEngine::get_stitch_max_stretch(int pair_start, int pair_count) const
{
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    int   sn   = static_cast<int>(g.softNum);
    if(pair_count <= 0 || pair_start < 0 || pair_start + pair_count > sn)
        return 0.0;
    if(g._vertexes == nullptr || g.targetInd == nullptr
       || g.m_d_stitch_paired_vertex == nullptr)
        return 0.0;
    // tiny persistent device scalar (8 bytes); allocated once, never freed
    static double* s_d_out = nullptr;
    if(s_d_out == nullptr)
        CUDA_SAFE_CALL(cudaMalloc(&s_d_out, sizeof(double)));
    _stitch_max_stretch_kernel<<<1, 256>>>(g._vertexes, g.targetInd,
                                           g.m_d_stitch_paired_vertex,
                                           pair_start, pair_count, s_d_out);
    double h = 0.0;
    CUDA_SAFE_CALL(cudaMemcpy(&h, s_d_out, sizeof(double), cudaMemcpyDeviceToHost));
    return h;
}

// [force-control / GPU gate — BATCHED] One block PER segment: block s reduces the
// stitch springs [starts[s], starts[s]+counts[s]) to one max stretch -> out[s].
// A "segment" is one finger (and, for multi-env, one finger of one env). Blocks
// are independent — each writes only its own out[s], with NO cross-segment shared
// state or atomics — so different fingers/ENVS cannot interfere with each other,
// and the whole batch is ONE kernel launch (no per-finger launch latency).
__global__ static void _stitch_max_stretch_batched_kernel(const double3* verts,
                                                          const uint32_t* targetInd,
                                                          const int* paired,
                                                          const int* starts,
                                                          const int* counts,
                                                          double* out)
{
    int seg   = blockIdx.x;
    int start = starts[seg];
    int count = counts[seg];
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    double local = 0.0;
    for(int j = tid; j < count; j += blockDim.x)
    {
        int idx = start + j;
        int ai  = paired[idx];
        if(ai < 0) continue;
        uint32_t fi = targetInd[idx];
        double3 a = verts[fi];
        double3 b = verts[ai];
        double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        local = fmax(local, sqrt(dx * dx + dy * dy + dz * dz));
    }
    sdata[tid] = local;
    __syncthreads();
    for(int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if(tid < s) sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if(tid == 0) out[seg] = sdata[0];
}

void SimEngine::get_stitch_max_stretch_batched(const int* h_starts,
                                               const int* h_counts,
                                               int n_seg, double* h_out) const
{
    for(int i = 0; i < n_seg; i++) h_out[i] = 0.0;
    if(n_seg <= 0) return;
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    if(g._vertexes == nullptr || g.targetInd == nullptr
       || g.m_d_stitch_paired_vertex == nullptr)
        return;
    // persistent device buffers (grow on demand; never freed). Holding starts/
    // counts/out for ALL segments (= all fingers of all envs).
    static int*    s_d_starts = nullptr;
    static int*    s_d_counts = nullptr;
    static double* s_d_out    = nullptr;
    static int     s_cap      = 0;
    if(n_seg > s_cap)
    {
        if(s_d_starts) cudaFree(s_d_starts);
        if(s_d_counts) cudaFree(s_d_counts);
        if(s_d_out)    cudaFree(s_d_out);
        CUDA_SAFE_CALL(cudaMalloc(&s_d_starts, n_seg * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc(&s_d_counts, n_seg * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc(&s_d_out,    n_seg * sizeof(double)));
        s_cap = n_seg;
    }
    CUDA_SAFE_CALL(cudaMemcpy(s_d_starts, h_starts, n_seg * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(s_d_counts, h_counts, n_seg * sizeof(int), cudaMemcpyHostToDevice));
    _stitch_max_stretch_batched_kernel<<<n_seg, 256>>>(
        g._vertexes, g.targetInd, g.m_d_stitch_paired_vertex,
        s_d_starts, s_d_counts, s_d_out);
    CUDA_SAFE_CALL(cudaMemcpy(h_out, s_d_out, n_seg * sizeof(double), cudaMemcpyDeviceToHost));
}

// [force-control — BATCHED] One block PER segment (= one gripper finger, and for
// multi-env one finger of one env): block s sums the per-vertex contact force over
// [offsets[s], offsets[s]+counts[s]) -> out[s*3 .. s*3+2]. Blocks are independent
// (each writes only its own out), so envs cannot interfere. The expensive contact
// rebuild (buildBVH+buildCP+calBarrierGradient) is done ONCE by the caller, then
// ALL segments are summed in this ONE launch with ONE D2H — vs the single-body
// get_vertex_contact_force_sum which rebuilds contacts on EVERY call (N D2H syncs +
// N full contact rebuilds per frame at scale).
__global__ static void _contact_force_sum_batched_kernel(const double3* grad, int nv,
                                                         const int* offsets,
                                                         const int* counts,
                                                         double* out /* n_seg*3 */)
{
    int seg = blockIdx.x;
    int off = offsets[seg];
    int cnt = counts[seg];
    __shared__ double sx[256];
    __shared__ double sy[256];
    __shared__ double sz[256];
    int tid = threadIdx.x;
    double lx = 0.0, ly = 0.0, lz = 0.0;
    for(int j = tid; j < cnt; j += blockDim.x)
    {
        int vi = off + j;
        if(vi < 0 || vi >= nv) continue;
        double3 v = grad[vi];
        lx += v.x; ly += v.y; lz += v.z;
    }
    sx[tid] = lx; sy[tid] = ly; sz[tid] = lz;
    __syncthreads();
    for(int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if(tid < s) { sx[tid] += sx[tid + s]; sy[tid] += sy[tid + s]; sz[tid] += sz[tid + s]; }
        __syncthreads();
    }
    if(tid == 0) { out[seg * 3 + 0] = sx[0]; out[seg * 3 + 1] = sy[0]; out[seg * 3 + 2] = sz[0]; }
}

void SimEngine::get_body_contact_force_batched(const int* h_offsets,
                                               const int* h_counts,
                                               int n_seg, double* h_out3) const
{
    // h_out3 holds n_seg 3-vectors (net IPC contact force per segment/finger).
    for(int i = 0; i < n_seg * 3; i++) h_out3[i] = 0.0;
    if(n_seg <= 0) return;
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    int   nv   = static_cast<int>(g.vertexNum);
    if(nv <= 0 || g.m_skip_all_collision) return;

    // Rebuild contacts ONCE at the current (post-step) state, then sum every
    // segment from the single barrier-gradient buffer.
    g.buildBVH();
    g.buildCP();
    if(g.h_cpNum[0] < 1) return;   // nothing in contact -> all zeros

    static double3* s_d_grad = nullptr;
    static int      s_grad_cap = 0;
    if(nv > s_grad_cap)
    {
        if(s_d_grad) cudaFree(s_d_grad);
        CUDA_SAFE_CALL(cudaMalloc(&s_d_grad, nv * sizeof(double3)));
        s_grad_cap = nv;
    }
    CUDA_SAFE_CALL(cudaMemset(s_d_grad, 0, nv * sizeof(double3)));
    g.zeroBinnedGrad();                          // [4.3] calBarrierGradient scatters to binned buf
    g.calBarrierGradient(s_d_grad, g.Kappa);     // contact force per vertex (→ binned accumulator)
    g.combineBinnedGrad(s_d_grad);               // [4.3] fold binned contact force into s_d_grad

    static int*    s_d_off = nullptr;
    static int*    s_d_cnt = nullptr;
    static double* s_d_out = nullptr;
    static int     s_cap   = 0;
    if(n_seg > s_cap)
    {
        if(s_d_off) cudaFree(s_d_off);
        if(s_d_cnt) cudaFree(s_d_cnt);
        if(s_d_out) cudaFree(s_d_out);
        CUDA_SAFE_CALL(cudaMalloc(&s_d_off, n_seg * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc(&s_d_cnt, n_seg * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc(&s_d_out, n_seg * 3 * sizeof(double)));
        s_cap = n_seg;
    }
    CUDA_SAFE_CALL(cudaMemcpy(s_d_off, h_offsets, n_seg * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(s_d_cnt, h_counts, n_seg * sizeof(int), cudaMemcpyHostToDevice));
    _contact_force_sum_batched_kernel<<<n_seg, 256>>>(s_d_grad, nv, s_d_off, s_d_cnt, s_d_out);
    CUDA_SAFE_CALL(cudaMemcpy(h_out3, s_d_out, n_seg * 3 * sizeof(double), cudaMemcpyDeviceToHost));
}

int SimEngine::get_vertex_contact_forces(double* out3, int n, bool include_ground,
                                         int components)
{
    // [contact-force distribution] identical contact rebuild as
    // get_body_contact_force_batched, but returns the UNsummed per-vertex
    // buffer — the image-style force-distribution feedback.
    // components: 0 = normal (barrier [+ground]) only — historic behavior;
    //             1 = friction_lagged only — the friction-potential gradient
    //                 the solver ACTUALLY used this step (positions current,
    //                 lambda/tangent basis lagged one step by construction);
    //             2 = total = normal + friction_lagged.
    // The lagged-friction path reads the immutable lastH set — it must NOT
    // rebuild friction sets (that would perturb the next solve's state).
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    int   nv   = static_cast<int>(g.vertexNum);
    int   nw   = std::min(n, nv);
    if(nw <= 0)
        return 0;
    memset(out3, 0, (size_t)nw * 3 * sizeof(double));
    if(g.m_skip_all_collision)
        return nw;
    const bool want_normal   = (components == 0 || components == 2);
    const bool want_friction = (components == 1 || components == 2);
    // [friction snapshot] the lagged-friction gradient is a function of the
    // in-step displacement, which the end-of-step commit zeroes -- recomputing
    // it here always yields 0. Use the snapshot IPC_Solver took pre-commit.
    const bool have_friction = g.m_have_fric_snap;

    if(want_normal)
    {
        g.buildBVH();
        g.buildCP();
    }
    // [audit] the old early-return must not swallow a friction-only request:
    // lagged friction can exist while the CURRENT normal set is empty.
    if((!want_normal || (g.h_cpNum[0] < 1 && !(include_ground && g.h_gpNum > 0)))
       && !(want_friction && have_friction))
        return nw;   // nothing requested is present -> all zeros

    static double3* s_d_grad = nullptr;
    static int      s_cap    = 0;
    if(nv > s_cap)
    {
        if(s_d_grad) cudaFree(s_d_grad);
        CUDA_SAFE_CALL(cudaMalloc(&s_d_grad, nv * sizeof(double3)));
        s_cap = nv;
    }
    CUDA_SAFE_CALL(cudaMemset(s_d_grad, 0, nv * sizeof(double3)));
    g.zeroBinnedGrad();
    if(want_normal)
    {
        g.calBarrierGradient(s_d_grad, g.Kappa);
        if(include_ground)
            g.computeGroundGradient(s_d_grad, g.Kappa);
    }
    g.combineBinnedGrad(s_d_grad);
    CUDA_SAFE_CALL(cudaMemcpy(out3, s_d_grad, (size_t)nw * 3 * sizeof(double),
                              cudaMemcpyDeviceToHost));
    if(want_friction && have_friction)
    {
        // add the pre-commit snapshot (gradient units, same as s_d_grad)
        static std::vector<double> s_h_snap;
        s_h_snap.resize((size_t)nw * 3);
        CUDA_SAFE_CALL(cudaMemcpy(s_h_snap.data(), g.m_d_fric_force_snap,
                                  (size_t)nw * 3 * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        for(int i = 0; i < nw * 3; ++i)
            out3[i] += s_h_snap[i];
    }
    // The buffer holds the incremental-potential GRADIENT (dE/dx = -force*dt^2).
    // Physical contact force = -gradient/dt^2 (same convention as the
    // per-contact force magnitude path, GIPC.cu _calBarrierForces). The first
    // release scaled by +1/dt^2, flipping every vector; the resting-cube
    // regression used |Fy| and hid it. Verified post-fix: resting cube net
    // vertical force = +mg (upward support).
    const double neg_inv_dt2 = -1.0 / (g.IPC_dt * g.IPC_dt);
    for(int i = 0; i < nw * 3; ++i)
        out3[i] *= neg_inv_dt2;
    // [MAS-perm] the buffers are in engine (metis) order; return input order like get_vertices (out[perm[i]] = engine[i]).
    // Before this fix every caller with preconditioner_type != 0 read other vertices' forces.
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    if(!perm.empty() && (int)perm.size() >= nw)
    {
        static std::vector<double> s_h_perm;
        s_h_perm.assign(out3, out3 + (size_t)nw * 3);
        for(int i = 0; i < nw; ++i)
        {
            int j = perm[i];
            if(j < 0 || j >= nw) j = i;
            out3[3 * j + 0] = s_h_perm[3 * i + 0];
            out3[3 * j + 1] = s_h_perm[3 * i + 1];
            out3[3 * j + 2] = s_h_perm[3 * i + 2];
        }
    }
    return nw;
}

// [FEM stress] per-tet Neo-Hookean Cauchy -> von Mises. Plain-double 3x3 math
// (no __GEIGEN__ device helpers needed). GIPC's stable-NHK per-tet arrays are
// lengthRate = 4/3 * mu_lame and volumeRate = lambda + 5/6 * mu_lame; recover
// (mu, lambda) from them so the stress matches the body's actual material.
__global__ void _fem_tet_von_mises(const double3* verts, const uint4* tets,
                                   const __GEIGEN__::Matrix3x3d* DmInv,
                                   const double* lengthRate, const double* volumeRate,
                                   double* tet_vm, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n)
        return;
    const uint4   t  = tets[i];
    const double3 x0 = verts[t.x], x1 = verts[t.y], x2 = verts[t.z], x3 = verts[t.w];
    double Ds[3][3] = {{x1.x - x0.x, x2.x - x0.x, x3.x - x0.x},
                       {x1.y - x0.y, x2.y - x0.y, x3.y - x0.y},
                       {x1.z - x0.z, x2.z - x0.z, x3.z - x0.z}};
    const auto& Di = DmInv[i];
    double F[3][3];
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            F[r][c] = Ds[r][0] * Di.m[0][c] + Ds[r][1] * Di.m[1][c] + Ds[r][2] * Di.m[2][c];
    const double J = F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1])
                     - F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0])
                     + F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]);
    if(!(J > 1e-12) || !isfinite(J))
    {   // [vM constitutive-consistency] inverted/degenerate element: report NaN,
        // NOT 0 — a silent zero hides the WORST element in the body (audit
        // leftover #2). Downstream: filter with isfinite() / treat NaN as
        // "element state invalid for stress readout".
        tet_vm[i] = nan("");
        return;
    }
#ifdef USE_SNK1
    // [vM constitutive-consistency] use the SAME P(F) as the solver's energy
    // (femEnergy.cu __computePEPF_StableNHK3D1_double, active under USE_SNK1):
    //   P = u*F + r*(J - 1 - u/r)*cof(F),  u = lengthRate, r = volumeRate
    // Cauchy sigma = P F^T / J. The previous exporter recovered standard-NHK
    // (mu, lambda) and used log(J) — a DIFFERENT constitutive law from what the
    // solver minimizes, so exported magnitudes were systematically off.
    {
        const double u = lengthRate[i], r_ = volumeRate[i];
        double cof[3][3];
        cof[0][0] = F[1][1]*F[2][2] - F[1][2]*F[2][1];
        cof[0][1] = F[1][2]*F[2][0] - F[1][0]*F[2][2];
        cof[0][2] = F[1][0]*F[2][1] - F[1][1]*F[2][0];
        cof[1][0] = F[2][1]*F[0][2] - F[2][2]*F[0][1];
        cof[1][1] = F[2][2]*F[0][0] - F[2][0]*F[0][2];
        cof[1][2] = F[2][0]*F[0][1] - F[2][1]*F[0][0];
        cof[2][0] = F[0][1]*F[1][2] - F[1][1]*F[0][2];
        cof[2][1] = F[0][2]*F[1][0] - F[0][0]*F[1][2];
        cof[2][2] = F[0][0]*F[1][1] - F[0][1]*F[1][0];
        const double w = r_ * (J - 1.0 - u / r_);
        double P[3][3], s[3][3];
        for(int r = 0; r < 3; ++r)
            for(int c = 0; c < 3; ++c)
                P[r][c] = u * F[r][c] + w * cof[r][c];
        for(int r = 0; r < 3; ++r)
            for(int c = 0; c < 3; ++c)
                s[r][c] = (P[r][0]*F[c][0] + P[r][1]*F[c][1] + P[r][2]*F[c][2]) / J;
        const double tr3s = (s[0][0] + s[1][1] + s[2][2]) / 3.0;
        s[0][0] -= tr3s; s[1][1] -= tr3s; s[2][2] -= tr3s;
        double dd2 = 0.0;
        for(int r = 0; r < 3; ++r)
            for(int c = 0; c < 3; ++c)
                dd2 += s[r][c] * s[r][c];
        tet_vm[i] = sqrt(1.5 * dd2);
        return;
    }
#endif
    const double mu_l  = 0.75 * lengthRate[i];
    const double lam   = volumeRate[i] - (5.0 / 6.0) * mu_l;
    // Cauchy sigma = mu/J (F F^T - I) + lambda ln(J)/J I  (standard NHK builds)
    double B[3][3];
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            B[r][c] = F[r][0] * F[c][0] + F[r][1] * F[c][1] + F[r][2] * F[c][2];
    const double a = mu_l / J, b = lam * log(J) / J;
    double s[3][3];
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            s[r][c] = a * (B[r][c] - (r == c ? 1.0 : 0.0)) + (r == c ? b : 0.0);
    const double tr3 = (s[0][0] + s[1][1] + s[2][2]) / 3.0;
    s[0][0] -= tr3; s[1][1] -= tr3; s[2][2] -= tr3;
    double dd = 0.0;
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            dd += s[r][c] * s[r][c];
    tet_vm[i] = sqrt(1.5 * dd);
}

__device__ inline void _se_atomicMaxPosDouble(double* addr, double val)
{
    // positive doubles compare correctly as int64 bit patterns
    atomicMax((unsigned long long*)addr, __double_as_longlong(val));
}

__global__ void _fem_scatter_vm_to_verts(const uint4* tets, const double* tet_vm,
                                         double* vert_vm, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n)
        return;
    const uint4  t = tets[i];
    const double v = tet_vm[i];
    _se_atomicMaxPosDouble(&vert_vm[t.x], v);
    _se_atomicMaxPosDouble(&vert_vm[t.y], v);
    _se_atomicMaxPosDouble(&vert_vm[t.z], v);
    _se_atomicMaxPosDouble(&vert_vm[t.w], v);
}

void SimEngine::reset_transient_contact_state()
{
    GIPC& g = m_impl->ipc;
    for(int i = 0; i < 5; i++)
    {
        g.h_cpNum[i]      = 0;
        g.h_cpNum_last[i] = 0;
    }
    g.h_gpNum          = 0;
    g.h_gpNum_last     = 0;
    g.m_have_fric_snap = false;
    // Adaptive kappa carries the previous episode's contact history (measured:
    // 0.9 um residual state divergence after the pair/friction mirrors were
    // cleared). Zeroing it makes the next IPC_Solver re-derive kappa exactly
    // like a fresh process (its first-solve path: Kappa < 1e-16 -> suggestKappa).
    g.Kappa = 0.0;
    g.m_kappa_gap_floor = 0.0;
    // [fric-anchor] the persistent anchors describe the previous episode's
    // contacts — teleported bodies must not inherit them.
    g.clearFrictionAnchors();
    g.invalidateLsSuperset();
    g.invalidateVerletCache();
    g.m_bvh_updates_in_frame = 0;
    g.m_fem_pins_synced = false;
}


int SimEngine::get_vertex_metis_to_input(int* out, int n) const
{
    const auto& impl = *m_impl;
    const int   nv   = static_cast<int>(impl.ipc.vertexNum);
    const int   nw   = std::min(n, nv);
    if(nw <= 0)
        return 0;

    const auto& perm = impl.tetMesh.vertex_metis_to_input;
    if(perm.empty())
    {
        // No MAS reorder in this scene: hand back the identity so callers do
        // not need a separate code path.
        for(int i = 0; i < nw; i++)
            out[i] = i;
        return nw;
    }

    const int np = static_cast<int>(perm.size());
    for(int i = 0; i < nw; i++)
        out[i] = (i < np) ? perm[i] : i;
    return nw;
}

int SimEngine::get_fem_von_mises_stress(double* out, int n)
{
    auto& impl = *m_impl;
    GIPC& g    = impl.ipc;
    int   nv   = static_cast<int>(g.vertexNum);
    int   nt   = impl.tetMesh.tetrahedraNum;
    int   nw   = std::min(n, nv);
    if(nw <= 0)
        return 0;
    memset(out, 0, (size_t)nw * sizeof(double));
    if(nt <= 0)
        return nw;
    static double* s_tet_vm  = nullptr;
    static double* s_vert_vm = nullptr;
    static int     s_nt = 0, s_nv = 0;
    if(nt > s_nt) { if(s_tet_vm) cudaFree(s_tet_vm);
        CUDA_SAFE_CALL(cudaMalloc(&s_tet_vm, nt * sizeof(double))); s_nt = nt; }
    if(nv > s_nv) { if(s_vert_vm) cudaFree(s_vert_vm);
        CUDA_SAFE_CALL(cudaMalloc(&s_vert_vm, nv * sizeof(double))); s_nv = nv; }
    CUDA_SAFE_CALL(cudaMemset(s_vert_vm, 0, nv * sizeof(double)));
    const int bs = 256;
    _fem_tet_von_mises<<<(nt + bs - 1) / bs, bs>>>(
        impl.d_tetMesh.vertexes, impl.d_tetMesh.tetrahedras,
        impl.d_tetMesh.DmInverses, impl.d_tetMesh.lengthRate,
        impl.d_tetMesh.volumeRate, s_tet_vm, nt);
    _fem_scatter_vm_to_verts<<<(nt + bs - 1) / bs, bs>>>(
        impl.d_tetMesh.tetrahedras, s_tet_vm, s_vert_vm, nt);
    CUDA_SAFE_CALL(cudaMemcpy(out, s_vert_vm, (size_t)nw * sizeof(double),
                              cudaMemcpyDeviceToHost));
    return nw;
}

double SimEngine::get_prismatic_current_distance(int idx) const
{
    // [force-control] Current opening d = (Cq - Cp).dot(t) along the joint axis.
    // Lets a controller (or diagnostics) see the actual gripper opening — e.g.
    // to confirm a force-limited grasp does NOT fully close (stops at the object
    // width).
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_system || !impl.ipc.m_abd_sim_data)
        return 0.0;
    auto& sys = *impl.ipc.m_abd_system;
    if(idx < 0 || idx >= sys.m_num_prismatic_driving)
        return 0.0;

    PrismaticDrivingGPUData drv;
    CUDA_SAFE_CALL(cudaMemcpy(&drv, sys.m_prismatic_driving_data.data() + idx,
                              sizeof(PrismaticDrivingGPUData), cudaMemcpyDeviceToHost));

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    auto& q_buf = impl.ipc.m_abd_sim_data->device.body_id_to_q;
    Vec12 qp, qc;
    CUDA_SAFE_CALL(cudaMemcpy(&qp, q_buf.data() + drv.parent_body_id,
                              sizeof(Vec12), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaMemcpy(&qc, q_buf.data() + drv.child_body_id,
                              sizeof(Vec12), cudaMemcpyDeviceToHost));

    auto worldpt = [](const Vec12& q, const Vector3& xb) -> Vector3 {
        Matrix3x3 A;
        A.row(0) = q.segment<3>(3).transpose();
        A.row(1) = q.segment<3>(6).transpose();
        A.row(2) = q.segment<3>(9).transpose();
        return Vector3(q.segment<3>(0) + A * xb);
    };
    Matrix3x3 Ac;
    Ac.row(0) = qc.segment<3>(3).transpose();
    Ac.row(1) = qc.segment<3>(6).transpose();
    Ac.row(2) = qc.segment<3>(9).transpose();
    Vector3 Cp = worldpt(qp, drv.Cp_bar);
    Vector3 Cq = worldpt(qc, drv.Cq_bar);
    Vector3 t  = Ac * drv.tq_bar;
    return (Cq - Cp).dot(t);
}

void SimEngine::set_prismatic_limit_barrier(int idx, double cl, double dir,
                                            double dhat, double kappa, int slot)
{
    // [force-control] Arm a one-sided IPC barrier on prismatic joint idx at the
    // CLOSED coordinate cl: the solver then NEVER lets d cross cl regardless of
    // the (force) drive — a hard no-overshoot guarantee while staying pure-force.
    // dir = +1 if the open end is at d>cl, else -1. kappa<=0 disarms. Written
    // directly to the GPU struct (the per-step target sync leaves these fields).
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_system) {
        std::cerr << "[set_prismatic_limit_barrier] sim not finalized" << std::endl;
        return;
    }
    auto& sys = *impl.ipc.m_abd_system;
    if(idx < 0 || idx >= sys.m_num_prismatic_driving) {
        std::cerr << "[set_prismatic_limit_barrier] idx " << idx
                  << " out of range [0," << sys.m_num_prismatic_driving << ")" << std::endl;
        return;
    }
    PrismaticDrivingGPUData drv;
    CUDA_SAFE_CALL(cudaMemcpy(&drv, sys.m_prismatic_driving_data.data() + idx,
                              sizeof(PrismaticDrivingGPUData), cudaMemcpyDeviceToHost));
    if(slot == 0) {                              // slot 0 = closed-end barrier
        drv.limit_cl    = static_cast<Float>(cl);
        drv.limit_dir   = (dir >= 0.0) ? Float(1) : Float(-1);
        drv.limit_dhat  = static_cast<Float>(dhat);
        drv.limit_kappa = static_cast<Float>(kappa);
    } else {                                     // slot 1 = open-end barrier
        drv.limit_cl2    = static_cast<Float>(cl);
        drv.limit_dir2   = (dir >= 0.0) ? Float(1) : Float(-1);
        drv.limit_dhat2  = static_cast<Float>(dhat);
        drv.limit_kappa2 = static_cast<Float>(kappa);
    }
    CUDA_SAFE_CALL(cudaMemcpy(sys.m_prismatic_driving_data.data() + idx, &drv,
                              sizeof(PrismaticDrivingGPUData), cudaMemcpyHostToDevice));
}

void SimEngine::get_revolute_current_angles(double* out, int count) const
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_system || !impl.ipc.m_abd_sim_data)
    {
        for(int i = 0; i < count; i++)
            out[i] = 0.0;
        return;
    }

    int n = std::min(count, static_cast<int>(impl.tetMesh.joint_angle_controls.size()));
    if(n == 0) return;

    int num_bodies = impl.ipc.abd_fem_count_info.abd_body_num;
    if(num_bodies == 0)
    {
        for(int i = 0; i < n; i++)
            out[i] = 0.0;
        return;
    }

    // Read current ABD state vectors (q) from GPU
    // Vector12 = Eigen::Matrix<double, 12, 1>
    using Vec12 = Eigen::Matrix<double, 12, 1>;
    std::vector<Vec12> host_q(num_bodies);
    auto& q_buf = impl.ipc.m_abd_sim_data->device.body_id_to_q;
    CUDA_SAFE_CALL(cudaMemcpy(host_q.data(), q_buf.data(),
                              num_bodies * sizeof(Vec12), cudaMemcpyDeviceToHost));

    // Read revolute driving GPU data
    int n_drv = impl.ipc.m_abd_system->m_num_revolute_driving;
    if(n_drv == 0)
    {
        for(int i = 0; i < n; i++)
            out[i] = 0.0;
        return;
    }

    std::vector<RevoluteDrivingGPUData> host_drv(n_drv);
    CUDA_SAFE_CALL(cudaMemcpy(host_drv.data(),
                              impl.ipc.m_abd_system->m_revolute_driving_data.data(),
                              n_drv * sizeof(RevoluteDrivingGPUData),
                              cudaMemcpyDeviceToHost));

    for(int i = 0; i < n && i < n_drv; i++)
    {
        auto& drv = host_drv[i];
        auto& q1  = host_q[drv.parent_body_id];
        auto& q2  = host_q[drv.child_body_id];

        // Extract 3x3 rotation from q = [p(3), a1(3), a2(3), a3(3)]
        Eigen::Matrix3d A1, A2;
        A1.row(0) = q1.segment<3>(3).transpose();
        A1.row(1) = q1.segment<3>(6).transpose();
        A1.row(2) = q1.segment<3>(9).transpose();
        A2.row(0) = q2.segment<3>(3).transpose();
        A2.row(1) = q2.segment<3>(6).transpose();
        A2.row(2) = q2.segment<3>(9).transpose();

        // gipc::Vector3 is Eigen::Matrix<double,3,1>, same as Eigen::Vector3d
        Eigen::Vector3d p  = A1 * drv.p_bar;
        Eigen::Vector3d pN = A1 * drv.pN_bar;
        Eigen::Vector3d q_d  = A2 * drv.q_bar;
        Eigen::Vector3d qN = A2 * drv.qN_bar;

        double cos_theta = 0.5 * (p.dot(q_d) + pN.dot(qN));
        double sin_theta = 0.5 * (q_d.dot(pN) - qN.dot(p));

        out[i] = std::atan2(sin_theta, cos_theta);
    }
}

void SimEngine::get_revolute_initial_offsets(double* out, int count) const
{
    auto& ctrls = m_impl->tetMesh.joint_angle_controls;
    int   n     = std::min(count, static_cast<int>(ctrls.size()));
    for(int i = 0; i < n; i++)
        out[i] = ctrls[i].initial_angle_offset;
    for(int i = n; i < count; i++)
        out[i] = 0.0;
}

// ======================== load_mesh_from_data ========================
void SimEngine::load_mesh_from_data(const double*          vertices,
                                    int                    num_verts,
                                    const int*             faces,
                                    int                    num_faces,
                                    int                    verts_per_face,
                                    int                    dimensions,
                                    int                    body_type,
                                    const Eigen::Matrix4d& transform,
                                    double                 young_modulus,
                                    int                    boundary_type)
{
    int prev_verts = m_impl->tetMesh.vertexNum;

    // Write vertices and faces to a temporary file, then load via SimpleSceneImporter.
    // This reuses the existing loading pipeline including tetrahedralization for 3D.
    std::string tmp_dir = "/tmp/stiffgipc_mesh_data_" + std::to_string(STIFFGIPC_GETPID()) + "/";
    std::filesystem::create_directories(tmp_dir);
    std::string tmp_path;

    // [cache-key] The temp file's basename becomes the METIS cache key
    // (<assets>/sorted_mesh/<basename>_sorted.16.msh, written by metis_sort).
    // Naming it by load-record index alone made the key collide across scenes:
    // two scenes loading DIFFERENT geometry at the same body index silently
    // reused each other's sorted mesh, so a body came back with stale
    // coordinates (announced only by "metis files exist (validated: N verts)").
    // Mix a content hash of the vertex/face payload into the name: distinct
    // geometry now gets a distinct cache entry, identical geometry still hits
    // the cache (which is the point of having it).
    auto content_tag = [&]() {
        uint64_t h = 1469598103934665603ull;  // FNV-1a 64
        auto mix   = [&h](const void* p, size_t nbytes) {
            const unsigned char* b = static_cast<const unsigned char*>(p);
            for(size_t i = 0; i < nbytes; i++)
            {
                h ^= b[i];
                h *= 1099511628211ull;
            }
        };
        mix(vertices, static_cast<size_t>(num_verts) * 3 * sizeof(double));
        mix(faces, static_cast<size_t>(num_faces) * verts_per_face * sizeof(int));
        const int meta[4] = {num_verts, num_faces, verts_per_face, dimensions};
        mix(meta, sizeof(meta));
        char buf[17];
        snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }();
    const std::string tmp_stem =
        "tmp_mesh_" + std::to_string(m_impl->load_records.size()) + "_" + content_tag;

    if(dimensions == 2 || verts_per_face == 3)
    {
        tmp_path = tmp_dir + tmp_stem + ".obj";
        std::ofstream ofs(tmp_path);
        // [precision] Default ostream formatting keeps 6 significant digits,
        // which quantised in-memory geometry to ~5e-8 m on a 40 mm part before
        // it ever reached the solver. Round-trip losslessly instead.
        ofs << std::setprecision(17);
        for(int i = 0; i < num_verts; i++)
            ofs << "v " << vertices[i * 3] << " " << vertices[i * 3 + 1] << " " << vertices[i * 3 + 2] << "\n";
        for(int i = 0; i < num_faces; i++)
        {
            ofs << "f";
            for(int j = 0; j < verts_per_face; j++)
                ofs << " " << (faces[i * verts_per_face + j] + 1);
            ofs << "\n";
        }
        ofs.close();
    }
    else
    {
        // For pre-tetrahedralized data (verts_per_face == 4), write as .msh
        tmp_path = tmp_dir + tmp_stem + ".msh";
        std::ofstream ofs(tmp_path);
        ofs << std::setprecision(17);
        ofs << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n";
        ofs << "$Nodes\n" << num_verts << "\n";
        for(int i = 0; i < num_verts; i++)
            ofs << (i + 1) << " " << vertices[i * 3] << " " << vertices[i * 3 + 1] << " " << vertices[i * 3 + 2] << "\n";
        ofs << "$EndNodes\n$Elements\n" << num_faces << "\n";
        for(int i = 0; i < num_faces; i++)
        {
            ofs << (i + 1) << " 4 2 0 0";
            for(int j = 0; j < 4; j++)
                ofs << " " << (faces[i * 4 + j] + 1);
            ofs << "\n";
        }
        ofs << "$EndElements\n";
        ofs.close();
    }

    auto bt = (body_type == 0) ? gipc::BodyType::ABD : gipc::BodyType::FEM;
    auto bb = (boundary_type == 1) ? BodyBoundaryType::Fixed : BodyBoundaryType::Free;

    if(bt == gipc::BodyType::ABD && (dimensions == 2 || verts_per_face == 3))
    {
        m_impl->tetMesh.load_surfaceMesh_ABD(tmp_path, transform, young_modulus, bb);
    }
    else
    {
        SimpleSceneImporter imp;
        // Issue 1: pass runtime metis_dir to avoid the OUTPUT_DIR
        // compile-time path leak (only matters when preconditioner_type != 0).
        std::string metis_dir = m_impl->resolved_assets_dir + "sorted_mesh/";
        std::filesystem::create_directories(metis_dir);
        imp.load_geometry(m_impl->tetMesh, dimensions, bt, transform,
                          young_modulus, tmp_path,
                          m_impl->cfg.preconditioner_type, bb, metis_dir);
    }

    m_impl->record_load(body_type, prev_verts);
    m_impl->load_records.back().label = "from_data";

    std::cout << "[SimEngine] Mesh from data loaded (dim=" << dimensions
              << ", " << (body_type == 0 ? "ABD" : "FEM")
              << ", verts=" << num_verts << ", faces=" << num_faces << ")" << std::endl;
}

// ======================== Impl helpers for instanced loading ========================

std::string SimEngine::Impl::write_temp_mesh(
    const double* vertices, int num_verts,
    const int* faces, int num_faces,
    int verts_per_face, int dimensions,
    const std::string& suffix)
{
    std::string tmp_dir = "/tmp/stiffgipc_mesh_data_" + std::to_string(STIFFGIPC_GETPID()) + "/";
    std::filesystem::create_directories(tmp_dir);

    if(dimensions == 2 || verts_per_face == 3)
    {
        std::string tmp_path = tmp_dir + "tmp_instanced_" + suffix + ".obj";
        std::ofstream ofs(tmp_path);
        for(int i = 0; i < num_verts; i++)
            ofs << "v " << vertices[i*3] << " " << vertices[i*3+1] << " " << vertices[i*3+2] << "\n";
        for(int i = 0; i < num_faces; i++)
        {
            ofs << "f";
            for(int j = 0; j < verts_per_face; j++)
                ofs << " " << (faces[i*verts_per_face + j] + 1);
            ofs << "\n";
        }
        ofs.close();
        return tmp_path;
    }
    else
    {
        std::string tmp_path = tmp_dir + "tmp_instanced_" + suffix + ".msh";
        std::ofstream ofs(tmp_path);
        ofs << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n";
        ofs << "$Nodes\n" << num_verts << "\n";
        for(int i = 0; i < num_verts; i++)
            ofs << (i+1) << " " << vertices[i*3] << " " << vertices[i*3+1] << " " << vertices[i*3+2] << "\n";
        ofs << "$EndNodes\n$Elements\n" << num_faces << "\n";
        for(int i = 0; i < num_faces; i++)
        {
            ofs << (i+1) << " 4 2 0 0";
            for(int j = 0; j < 4; j++)
                ofs << " " << (faces[i*4 + j] + 1);
            ofs << "\n";
        }
        ofs << "$EndElements\n";
        ofs.close();
        return tmp_path;
    }
}

void SimEngine::Impl::load_from_temp_file(
    const std::string& tmp_path,
    int dimensions, int body_type, int verts_per_face,
    const Eigen::Matrix4d& transform,
    double young_modulus, int boundary_type)
{
    auto bt = (body_type == 0) ? gipc::BodyType::ABD : gipc::BodyType::FEM;
    auto bb = (boundary_type == 1) ? BodyBoundaryType::Fixed : BodyBoundaryType::Free;

    if(bt == gipc::BodyType::ABD && (dimensions == 2 || verts_per_face == 3))
    {
        tetMesh.load_surfaceMesh_ABD(tmp_path, transform, young_modulus, bb);
    }
    else
    {
        SimpleSceneImporter imp;
        // Issue 1: pass runtime metis_dir so the MAS preconditioner path
        // doesn't trip the OUTPUT_DIR build-time path leak.
        std::string metis_dir = resolved_assets_dir + "sorted_mesh/";
        std::filesystem::create_directories(metis_dir);
        imp.load_geometry(tetMesh, dimensions, bt, transform,
                          young_modulus, tmp_path,
                          cfg.preconditioner_type, bb, metis_dir);
    }
}

// ======================== load_mesh_instanced ========================

InstancedLoadResult SimEngine::load_mesh_instanced(
    const double*                       vertices,
    int                                 num_verts,
    const int*                          faces,
    int                                 num_faces,
    int                                 verts_per_face,
    int                                 dimensions,
    int                                 body_type,
    const std::vector<Eigen::Matrix4d>& transforms,
    double                              young_modulus,
    int                                 boundary_type)
{
    int N = static_cast<int>(transforms.size());
    if(N == 0) return {};

    // 1. Register a MeshAsset (store rest topology once)
    MeshAsset asset;
    asset.asset_id      = static_cast<int>(m_impl->mesh_assets.size());
    asset.num_verts     = num_verts;
    asset.num_faces     = num_faces;
    asset.verts_per_face = verts_per_face;
    asset.dimensions    = dimensions;
    asset.body_type     = body_type;
    asset.young_modulus = young_modulus;
    asset.boundary_type = boundary_type;
    asset.rest_vertices.assign(vertices, vertices + num_verts * 3);
    asset.faces.assign(faces, faces + num_faces * verts_per_face);
    m_impl->mesh_assets.push_back(asset);

    // 2. Write temp mesh file ONCE
    std::string suffix = "asset" + std::to_string(asset.asset_id);
    std::string tmp_path = m_impl->write_temp_mesh(
        vertices, num_verts, faces, num_faces,
        verts_per_face, dimensions, suffix);

    // 3. Load N instances
    InstancedLoadResult result;
    result.asset_id = asset.asset_id;
    result.body_offsets.reserve(N);
    result.vertex_offsets.reserve(N);
    result.vertex_counts.reserve(N);

    for(int i = 0; i < N; i++)
    {
        int prev_verts = m_impl->tetMesh.vertexNum;

        m_impl->load_from_temp_file(tmp_path, dimensions, body_type,
                                    verts_per_face, transforms[i],
                                    young_modulus, boundary_type);

        m_impl->record_load(body_type, prev_verts);
        auto& rec = m_impl->load_records.back();
        rec.label       = "instanced_" + suffix + "_i" + std::to_string(i);
        rec.asset_id    = asset.asset_id;
        rec.instance_id = i;

        result.body_offsets.push_back(rec.body_offset);
        result.vertex_offsets.push_back(rec.vertex_offset);
        result.vertex_counts.push_back(rec.vertex_count);
    }

    std::cout << "[SimEngine] Instanced load: asset=" << asset.asset_id
              << ", N=" << N << ", " << (body_type == 0 ? "ABD" : "FEM")
              << ", verts_per_instance=" << num_verts
              << ", bodies=" << result.body_offsets.front()
              << ".." << result.body_offsets.back() << std::endl;

    return result;
}

// ======================== Mesh asset queries ========================

int SimEngine::get_mesh_asset_count() const
{
    return static_cast<int>(m_impl->mesh_assets.size());
}

const MeshAsset& SimEngine::get_mesh_asset(int asset_id) const
{
    return m_impl->mesh_assets.at(asset_id);
}

// ======================== FEM body count ========================
int SimEngine::get_fem_body_count() const
{
    return static_cast<int>(m_impl->tetMesh.abd_fem_count_info.fem_body_num);
}

// ======================== ABD body state access ========================
void SimEngine::get_abd_body_transforms(const int* body_offsets, double* out_mat4x4, int count) const
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_sim_data || count == 0) return;

    int num_bodies = impl.ipc.abd_fem_count_info.abd_body_num;
    if(num_bodies == 0) return;

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    std::vector<Vec12> host_q(num_bodies);
    CUDA_SAFE_CALL(cudaMemcpy(host_q.data(),
                              impl.ipc.m_abd_sim_data->device.body_id_to_q.data(),
                              num_bodies * sizeof(Vec12), cudaMemcpyDeviceToHost));

    for(int i = 0; i < count; i++)
    {
        int bid = body_offsets[i];
        double* m = out_mat4x4 + i * 16;
        std::memset(m, 0, 16 * sizeof(double));
        m[15] = 1.0;

        if(bid < 0 || bid >= num_bodies) continue;
        const auto& q = host_q[bid];

        // Translation: q[0:3] = p
        m[3]  = q[0]; m[7]  = q[1]; m[11] = q[2];
        // Rotation: A = [a1 | a2 | a3], mat[:3,:3] = A^T
        // a1 = q[3:6], a2 = q[6:9], a3 = q[9:12]
        // Row-major 4x4: m[row*4+col]
        m[0]  = q[3];  m[1]  = q[6];  m[2]  = q[9];   // row 0
        m[4]  = q[4];  m[5]  = q[7];  m[6]  = q[10];  // row 1
        m[8]  = q[5];  m[9]  = q[8];  m[10] = q[11];  // row 2
    }
}

void SimEngine::set_abd_body_transforms(const int* body_offsets, const double* mat4x4, int count)
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_sim_data || count == 0) return;

    int num_bodies = impl.ipc.abd_fem_count_info.abd_body_num;
    if(num_bodies == 0) return;

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    std::vector<Vec12> host_q(num_bodies);
    CUDA_SAFE_CALL(cudaMemcpy(host_q.data(),
                              impl.ipc.m_abd_sim_data->device.body_id_to_q.data(),
                              num_bodies * sizeof(Vec12), cudaMemcpyDeviceToHost));

    for(int i = 0; i < count; i++)
    {
        int bid = body_offsets[i];
        if(bid < 0 || bid >= num_bodies) continue;

        const double* m = mat4x4 + i * 16;
        auto& q = host_q[bid];
        // Translation
        q[0] = m[3]; q[1] = m[7]; q[2] = m[11];
        // Rotation columns: a1=col0, a2=col1, a3=col2 of the 3x3 block
        q[3]  = m[0]; q[4]  = m[4]; q[5]  = m[8];   // a1
        q[6]  = m[1]; q[7]  = m[5]; q[8]  = m[9];   // a2
        q[9]  = m[2]; q[10] = m[6]; q[11] = m[10];  // a3
    }

    CUDA_SAFE_CALL(cudaMemcpy(impl.ipc.m_abd_sim_data->device.body_id_to_q.data(),
                              host_q.data(),
                              num_bodies * sizeof(Vec12), cudaMemcpyHostToDevice));
}

void SimEngine::teleport_abd_bodies(const int* body_offsets, const double* mat4x4, int count)
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_sim_data || count == 0) return;

    int num_bodies = impl.ipc.abd_fem_count_info.abd_body_num;
    if(num_bodies == 0) return;

    auto& abd = impl.ipc.m_abd_sim_data->device;

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    size_t buf_bytes = num_bodies * sizeof(Vec12);

    // Read current q from GPU
    std::vector<Vec12> host_q(num_bodies);
    CUDA_SAFE_CALL(cudaMemcpy(host_q.data(), abd.body_id_to_q.data(),
                              buf_bytes, cudaMemcpyDeviceToHost));

    // Apply new transforms
    for(int i = 0; i < count; i++)
    {
        int bid = body_offsets[i];
        if(bid < 0 || bid >= num_bodies) continue;

        const double* m = mat4x4 + i * 16;
        auto& q = host_q[bid];
        q[0] = m[3]; q[1] = m[7]; q[2] = m[11];
        q[3]  = m[0]; q[4]  = m[4]; q[5]  = m[8];
        q[6]  = m[1]; q[7]  = m[5]; q[8]  = m[9];
        q[9]  = m[2]; q[10] = m[6]; q[11] = m[10];
    }

    // Write the same state to q, q_prev, q_tilde, q_temp
    CUDA_SAFE_CALL(cudaMemcpy(abd.body_id_to_q.data(),       host_q.data(), buf_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(abd.body_id_to_q_prev.data(),  host_q.data(), buf_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(abd.body_id_to_q_tilde.data(), host_q.data(), buf_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(abd.body_id_to_q_temp.data(),  host_q.data(), buf_bytes, cudaMemcpyHostToDevice));

    // Zero velocity and delta-q for teleported bodies
    std::vector<Vec12> host_qv(num_bodies);
    CUDA_SAFE_CALL(cudaMemcpy(host_qv.data(), abd.body_id_to_q_v.data(),
                              buf_bytes, cudaMemcpyDeviceToHost));
    std::vector<Vec12> host_dq(num_bodies);
    CUDA_SAFE_CALL(cudaMemcpy(host_dq.data(), abd.body_id_to_dq.data(),
                              buf_bytes, cudaMemcpyDeviceToHost));
    for(int i = 0; i < count; i++)
    {
        int bid = body_offsets[i];
        if(bid < 0 || bid >= num_bodies) continue;
        host_qv[bid] = Vec12::Zero();
        host_dq[bid] = Vec12::Zero();
    }
    CUDA_SAFE_CALL(cudaMemcpy(abd.body_id_to_q_v.data(), host_qv.data(), buf_bytes, cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(abd.body_id_to_dq.data(),  host_dq.data(), buf_bytes, cudaMemcpyHostToDevice));

    // [teleport-consistency] Refresh the teleported bodies' SURFACE VERTICES
    // from the new q immediately. Without this, _vertexes keeps the old
    // positions until a solver-internal x-from-q pass runs mid-iteration, so
    // the first line search of the next step evaluates E0 against the OLD
    // anchor/contact positions and every trial against the NEW ones:
    // E(alpha -> 0) > E0 by the teleport's energy delta, and the line search
    // "fails" its full 64-halving budget on EVERY frame that teleports
    // (measured on the peg scene: 40/40 frames, ~0.6-4.5 s/step; clean after
    // this fix). o_vertexes is synced too: a teleport is an instantaneous
    // re-placement, so the committed-previous state must not imply motion.
    if(impl.ipc.m_abd_system)
    {
        const auto& ci      = impl.ipc.abd_fem_count_info;
        const int   abd_pts = ci.abd_point_num;
        if(abd_pts > 0)
        {
            auto abd_verts =
                muda::BufferView<double3>{impl.ipc._vertexes,
                                          (size_t)impl.ipc.vertexNum}
                    .subview(ci.abd_point_offset, abd_pts);
            impl.ipc.m_abd_system->cal_x_from_q(*impl.ipc.m_abd_sim_data, abd_verts);
            CUDA_SAFE_CALL(cudaMemcpy(
                impl.d_tetMesh.o_vertexes + ci.abd_point_offset,
                impl.ipc._vertexes + ci.abd_point_offset,
                (size_t)abd_pts * sizeof(double3), cudaMemcpyDeviceToDevice));
        }
    }
    impl.ipc.invalidateLsSuperset();
    impl.ipc.invalidateVerletCache();
    impl.ipc.m_fem_pins_synced = false;
}

void SimEngine::get_abd_body_velocities(const int* body_offsets, double* out_mat4x4, int count) const
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_sim_data || count == 0) return;

    int num_bodies = impl.ipc.abd_fem_count_info.abd_body_num;
    if(num_bodies == 0) return;

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    std::vector<Vec12> host_qv(num_bodies);
    CUDA_SAFE_CALL(cudaMemcpy(host_qv.data(),
                              impl.ipc.m_abd_sim_data->device.body_id_to_q_v.data(),
                              num_bodies * sizeof(Vec12), cudaMemcpyDeviceToHost));

    for(int i = 0; i < count; i++)
    {
        int bid = body_offsets[i];
        double* m = out_mat4x4 + i * 16;
        std::memset(m, 0, 16 * sizeof(double));

        if(bid < 0 || bid >= num_bodies) continue;
        const auto& qv = host_qv[bid];

        m[3]  = qv[0]; m[7]  = qv[1]; m[11] = qv[2];
        m[0]  = qv[3];  m[1]  = qv[6];  m[2]  = qv[9];
        m[4]  = qv[4];  m[5]  = qv[7];  m[6]  = qv[10];
        m[8]  = qv[5];  m[9]  = qv[8];  m[10] = qv[11];
    }
}

void SimEngine::set_abd_body_velocities(const int* body_offsets, const double* mat4x4, int count)
{
    auto& impl = *m_impl;
    if(!impl.ipc.m_abd_sim_data || count == 0) return;

    int num_bodies = impl.ipc.abd_fem_count_info.abd_body_num;
    if(num_bodies == 0) return;

    using Vec12 = Eigen::Matrix<double, 12, 1>;
    std::vector<Vec12> host_qv(num_bodies);
    CUDA_SAFE_CALL(cudaMemcpy(host_qv.data(),
                              impl.ipc.m_abd_sim_data->device.body_id_to_q_v.data(),
                              num_bodies * sizeof(Vec12), cudaMemcpyDeviceToHost));

    for(int i = 0; i < count; i++)
    {
        int bid = body_offsets[i];
        if(bid < 0 || bid >= num_bodies) continue;

        const double* m = mat4x4 + i * 16;
        auto& qv = host_qv[bid];
        qv[0] = m[3]; qv[1] = m[7]; qv[2] = m[11];
        qv[3]  = m[0]; qv[4]  = m[4]; qv[5]  = m[8];
        qv[6]  = m[1]; qv[7]  = m[5]; qv[8]  = m[9];
        qv[9]  = m[2]; qv[10] = m[6]; qv[11] = m[10];
    }

    CUDA_SAFE_CALL(cudaMemcpy(impl.ipc.m_abd_sim_data->device.body_id_to_q_v.data(),
                              host_qv.data(),
                              num_bodies * sizeof(Vec12), cudaMemcpyHostToDevice));
}

// ======================== FEM vertex state ========================
void SimEngine::get_vertex_velocities(double* out_xyz, int count) const
{
    int n = std::min(count, static_cast<int>(m_impl->ipc.vertexNum));
    if(n <= 0) return;

    // [MAS-perm] Same convention as get_vertex_positions: output in input order.
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    bool use_perm = !perm.empty() && static_cast<int>(perm.size()) >= n;
    if(!use_perm)
    {
        CUDA_SAFE_CALL(cudaMemcpy(out_xyz, m_impl->d_tetMesh.velocities,
                                  n * sizeof(double3), cudaMemcpyDeviceToHost));
        return;
    }
    std::vector<double3> tmp(n);
    CUDA_SAFE_CALL(cudaMemcpy(tmp.data(), m_impl->d_tetMesh.velocities,
                              n * sizeof(double3), cudaMemcpyDeviceToHost));
    for(int i = 0; i < n; i++)
    {
        int j = perm[i];
        if(j < 0 || j >= n) j = i;
        out_xyz[3*j + 0] = tmp[i].x;
        out_xyz[3*j + 1] = tmp[i].y;
        out_xyz[3*j + 2] = tmp[i].z;
    }
}

void SimEngine::set_vertex_positions_gpu(const double* xyz, int count)
{
    int n = std::min(count, static_cast<int>(m_impl->ipc.vertexNum));
    if(n <= 0) return;

    // [MAS-perm] xyz is in input order: xyz[3*j] = pos of input vertex j.
    // Engine internal storage is in metis-sort order (or identity).
    // For each engine vertex i, write user input at perm[i]: gpu[i] = xyz[3*perm[i]].
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    bool use_perm = !perm.empty() && static_cast<int>(perm.size()) >= n;
    if(!use_perm)
    {
        CUDA_SAFE_CALL(cudaMemcpy(m_impl->ipc._vertexes, xyz,
                                  n * sizeof(double3), cudaMemcpyHostToDevice));
        m_impl->ipc.invalidateLsSuperset();
        m_impl->ipc.invalidateVerletCache();
        m_impl->ipc.m_fem_pins_synced = false;
        return;
    }
    std::vector<double3> tmp(n);
    for(int i = 0; i < n; i++)
    {
        int j = perm[i];
        if(j < 0 || j >= n)
        {
            tmp[i] = make_double3(xyz[3*i], xyz[3*i+1], xyz[3*i+2]);
            continue;
        }
        tmp[i] = make_double3(xyz[3*j], xyz[3*j+1], xyz[3*j+2]);
    }
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->ipc._vertexes, tmp.data(),
                              n * sizeof(double3), cudaMemcpyHostToDevice));
    m_impl->ipc.invalidateLsSuperset();
    m_impl->ipc.invalidateVerletCache();
    m_impl->ipc.m_fem_pins_synced = false;
}

void SimEngine::set_vertex_velocities_gpu(const double* xyz, int count)
{
    int n = std::min(count, static_cast<int>(m_impl->ipc.vertexNum));
    if(n <= 0) return;

    // Same MAS-perm convention as set_vertex_positions_gpu.
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    bool use_perm = !perm.empty() && static_cast<int>(perm.size()) >= n;
    if(!use_perm)
    {
        CUDA_SAFE_CALL(cudaMemcpy(m_impl->d_tetMesh.velocities, xyz,
                                  n * sizeof(double3), cudaMemcpyHostToDevice));
        return;
    }
    std::vector<double3> tmp(n);
    for(int i = 0; i < n; i++)
    {
        int j = perm[i];
        if(j < 0 || j >= n)
        {
            tmp[i] = make_double3(xyz[3*i], xyz[3*i+1], xyz[3*i+2]);
            continue;
        }
        tmp[i] = make_double3(xyz[3*j], xyz[3*j+1], xyz[3*j+2]);
    }
    CUDA_SAFE_CALL(cudaMemcpy(m_impl->d_tetMesh.velocities, tmp.data(),
                              n * sizeof(double3), cudaMemcpyHostToDevice));
}

void SimEngine::teleport_fem_vertices(const double* xyz, int count,
                                      const double* velocities)
{
    // FEM vertices live AFTER the ABD vertices in the global _vertexes buffer. The
    // caller passes FEM-only positions (count = FEM vertex count), so we MUST write at
    // the FEM offset, not at index 0. The old code wrote to _vertexes[0..n], which in a
    // multi-body scene (robot ABD verts first, then the FEM block) clobbered the first
    // ABD verts and NEVER moved the block -> the FEM block could not be reset/teleported
    // at all (it only worked in FEM-only scenes where the offset happens to be 0).
    int fem_offset = 0;
    if(!m_impl->fem_body_ranges.empty())
        fem_offset = m_impl->fem_body_ranges[0].vertex_start;
    int n = std::min(count, static_cast<int>(m_impl->ipc.vertexNum) - fem_offset);
    if(n <= 0) return;
    m_impl->ipc.invalidateLsSuperset();
    m_impl->ipc.invalidateVerletCache();
    m_impl->ipc.m_fem_pins_synced = false;
    double3* p_base  = m_impl->ipc._vertexes        + fem_offset;
    double3* o_base  = m_impl->d_tetMesh.o_vertexes  + fem_offset;
    double3* xt_base = m_impl->d_tetMesh.xTilta      + fem_offset;
    double3* v_base  = m_impl->d_tetMesh.velocities   + fem_offset;

    // [MAS-perm FIX] get_vertices() returns INPUT order (it unscrambles the
    // metis sort), and callers naturally round-trip those arrays back in here.
    // The old code wrote them RAW into the engine-order buffers — on any
    // metis-sorted body (cloth under the default MAS preconditioner) that
    // SCRAMBLES the mesh: read-back mismatched by ~0.3 m on a 30x30 cloth,
    // and with a velocity field the spaghettified state crashed the next
    // solve with CUDA illegal access (both previously blamed on other
    // causes). Symmetric fix: permute input->engine before writing, exactly
    // inverse to get_vertex_positions(). perm[engine_i] = input_j, both
    // global indices; entries outside [fem_offset, fem_offset+n) fall back
    // to identity per-slot (defensive, mirrors the getter).
    const auto& perm = m_impl->tetMesh.vertex_metis_to_input;
    const bool  use_perm = !perm.empty()
                          && static_cast<int>(perm.size()) >= fem_offset + n;
    std::vector<double> xyz_e;          // engine-order positions
    const double*       xyz_w = xyz;    // what we actually write
    if(use_perm)
    {
        xyz_e.resize(3 * (size_t)n);
        for(int i = 0; i < n; i++)
        {
            int j = perm[fem_offset + i] - fem_offset;   // input slot for engine slot i
            if(j < 0 || j >= n) j = i;                   // defensive identity
            xyz_e[3*i+0] = xyz[3*j+0];
            xyz_e[3*i+1] = xyz[3*j+1];
            xyz_e[3*i+2] = xyz[3*j+2];
        }
        xyz_w = xyz_e.data();
    }
    // Write _vertexes (current) and o_vertexes (committed previous-step).
    CUDA_SAFE_CALL(cudaMemcpy(p_base, xyz_w, n * sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(o_base, xyz_w, n * sizeof(double3), cudaMemcpyHostToDevice));

    if(velocities != nullptr)
    {
        // Preserve inertia: write v (engine order) and build
        // xTilta = x + v*dt + g*dt^2 on the host, then upload.
        double dt = m_impl->ipc.IPC_dt;
        double3 g = m_impl->ipc.gravity;
        double dt2 = dt * dt;
        std::vector<double> vel_e(3 * (size_t)n);
        for(int i = 0; i < n; i++)
        {
            int j = i;
            if(use_perm)
            {
                j = perm[fem_offset + i] - fem_offset;
                if(j < 0 || j >= n) j = i;
            }
            vel_e[3*i+0] = velocities[3*j+0];
            vel_e[3*i+1] = velocities[3*j+1];
            vel_e[3*i+2] = velocities[3*j+2];
        }
        CUDA_SAFE_CALL(cudaMemcpy(v_base, vel_e.data(),
                                  n * sizeof(double3), cudaMemcpyHostToDevice));
        std::vector<double> xTilta_host(3 * (size_t)n);
        for(int i = 0; i < n; i++)
        {
            xTilta_host[3*i+0] = xyz_w[3*i+0] + vel_e[3*i+0] * dt + g.x * dt2;
            xTilta_host[3*i+1] = xyz_w[3*i+1] + vel_e[3*i+1] * dt + g.y * dt2;
            xTilta_host[3*i+2] = xyz_w[3*i+2] + vel_e[3*i+2] * dt + g.z * dt2;
        }
        CUDA_SAFE_CALL(cudaMemcpy(xt_base, xTilta_host.data(),
                                  n * sizeof(double3), cudaMemcpyHostToDevice));
    }
    else
    {
        // Zero velocity, xTilta = new_pos (caller declines to preserve
        // inertia; matches teleport_abd_bodies semantics).
        CUDA_SAFE_CALL(cudaMemcpy(xt_base, xyz_w,
                                  n * sizeof(double3), cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemset(v_base, 0,
                                  n * sizeof(double3)));
    }
}

void SimEngine::get_fem_body_vertex_range(int fem_body_idx, int* out_start, int* out_count) const
{
    if(fem_body_idx >= 0 && fem_body_idx < static_cast<int>(m_impl->fem_body_ranges.size()))
    {
        *out_start = m_impl->fem_body_ranges[fem_body_idx].vertex_start;
        *out_count = m_impl->fem_body_ranges[fem_body_idx].vertex_count;
    }
    else
    {
        *out_start = 0;
        *out_count = 0;
    }
}

// ======================== Load record tracking ========================
int SimEngine::get_load_record_count() const
{
    return static_cast<int>(m_impl->load_records.size());
}

const BodyLoadRecord& SimEngine::get_load_record(int idx) const
{
    return m_impl->load_records.at(idx);
}

}  // namespace gipc


// ======================== Per-step counters (perf debugging) ========================
extern int    totalNT;
extern double total_Cg_count;
extern double totalCollisionPairs;
extern double maxCOllisionPairNum;
extern int    total_Frames;

namespace gipc {
int    SimEngine::get_total_newton_iters() const     { return totalNT; }
double SimEngine::get_total_pcg_iters() const        { return total_Cg_count; }
double SimEngine::get_total_collision_pairs() const  { return totalCollisionPairs; }
double SimEngine::get_max_collision_pairs() const    { return maxCOllisionPairNum; }
int    SimEngine::get_total_frames_done() const      { return total_Frames; }
uint64_t SimEngine::get_total_energy_tolerance_accepts() const
{
    return m_impl->ipc.energy_tolerance_accept_count;
}

void SimEngine::save_checkpoint(const std::string& path)
{
    m_impl->ipc.save_checkpoint(m_impl->d_tetMesh, path.c_str());
}

void SimEngine::load_checkpoint(const std::string& path)
{
    m_impl->ipc.load_checkpoint(m_impl->d_tetMesh, path.c_str());
}

void SimEngine::add_magnetic_dipole(int                    body_id,
                                    const Eigen::Vector3d& world_pos,
                                    const Eigen::Vector3d& world_moment)
{
    if(m_impl->finalized)
        throw std::runtime_error("add_magnetic_dipole: must be called before finalize()");
    MagneticSubDipoleHost hd{};
    hd.body_id         = body_id;
    hd.world_pos[0]    = world_pos.x();
    hd.world_pos[1]    = world_pos.y();
    hd.world_pos[2]    = world_pos.z();
    hd.world_moment[0] = world_moment.x();
    hd.world_moment[1] = world_moment.y();
    hd.world_moment[2] = world_moment.z();
    m_impl->pending_magnetic_dipoles.push_back(hd);
}

void SimEngine::add_magnetic_dipoles_batch(int           body_id,
                                           const double* world_positions,
                                           const double* world_moments,
                                           int           count)
{
    if(m_impl->finalized)
        throw std::runtime_error("add_magnetic_dipoles_batch: must be called before finalize()");
    if(count <= 0)
        return;
    if(!world_positions || !world_moments)
        throw std::invalid_argument("add_magnetic_dipoles_batch: null pointer");
    m_impl->pending_magnetic_dipoles.reserve(m_impl->pending_magnetic_dipoles.size()
                                             + static_cast<size_t>(count));
    for(int i = 0; i < count; ++i)
    {
        MagneticSubDipoleHost hd{};
        hd.body_id         = body_id;
        hd.world_pos[0]    = world_positions[3 * i + 0];
        hd.world_pos[1]    = world_positions[3 * i + 1];
        hd.world_pos[2]    = world_positions[3 * i + 2];
        hd.world_moment[0] = world_moments[3 * i + 0];
        hd.world_moment[1] = world_moments[3 * i + 1];
        hd.world_moment[2] = world_moments[3 * i + 2];
        m_impl->pending_magnetic_dipoles.push_back(hd);
    }
}

void SimEngine::set_magnetic_scale(double scale)
{
    if(!std::isfinite(scale))
        throw std::invalid_argument("set_magnetic_scale: scale must be finite");
    m_impl->pending_magnetic_scale = scale;
    if(m_impl->finalized && m_impl->ipc.m_abd_system)
        m_impl->ipc.m_abd_system->set_magnetic_scale(scale);
}

double SimEngine::get_magnetic_scale() const
{
    if(m_impl->finalized && m_impl->ipc.m_abd_system)
        return m_impl->ipc.m_abd_system->m_mag_scale;
    return m_impl->pending_magnetic_scale;
}

double SimEngine::get_magnetic_wrench(int body_id, double out_force[3], double out_torque[3]) const
{
    if(!out_force || !out_torque)
        throw std::invalid_argument("get_magnetic_wrench: null output pointer");
    out_force[0] = out_force[1] = out_force[2] = 0.0;
    out_torque[0] = out_torque[1] = out_torque[2] = 0.0;
    if(!m_impl->finalized || !m_impl->ipc.m_abd_system || !m_impl->ipc.m_abd_sim_data)
        return 0.0;
    return m_impl->ipc.m_abd_system->compute_magnetic_wrench(
        *m_impl->ipc.m_abd_sim_data, body_id, out_force, out_torque);
}

double SimEngine::get_magnetic_energy() const
{
    if(!m_impl->finalized || !m_impl->ipc.m_abd_system || !m_impl->ipc.m_abd_sim_data)
        return 0.0;
    if(m_impl->ipc.m_abd_system->m_num_mag_pairs == 0)
        return 0.0;
    double f[3], t[3];
    return m_impl->ipc.m_abd_system->compute_magnetic_wrench(
        *m_impl->ipc.m_abd_sim_data, 0, f, t);
}

int SimEngine::get_magnetic_dipole_count() const
{
    if(m_impl->finalized && m_impl->ipc.m_abd_system)
        return m_impl->ipc.m_abd_system->m_num_mag_dipoles;
    return static_cast<int>(m_impl->pending_magnetic_dipoles.size());
}

int SimEngine::get_magnetic_pair_count() const
{
    if(m_impl->finalized && m_impl->ipc.m_abd_system)
        return m_impl->ipc.m_abd_system->m_num_mag_pairs;
    return 0;
}

void extract_scene_template_from_sim_engine(const SimEngine& eng,
                                            BatchedSceneTemplateHost& out)
{
    const auto& impl = *eng.m_impl;
    if(!impl.finalized)
        throw std::invalid_argument(
            "extract_scene_template_from_sim_engine: template SimEngine must be finalized first");
    if(impl.liquid)
        throw std::invalid_argument(
            "extract_scene_template_from_sim_engine: MPM liquid is not supported in BatchedSimEngine");
    if(impl.d_tetMesh.n_fem_pins > 0 || impl.tetMesh.softNum > 0)
        throw std::invalid_argument(
            "extract_scene_template_from_sim_engine: FEM pins / soft stitch springs are not supported in BatchedSimEngine");
    if(impl.d_tetMesh.h_groups_present && impl.d_tetMesh.h_group_count > 1)
        throw std::invalid_argument(
            "extract_scene_template_from_sim_engine: template SimEngine must represent a single world (N=1), not a multi-group merged scene");

    CUDA_SAFE_CALL(cudaSetDevice(impl.cfg.cuda_device));
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    const auto& ipc = impl.ipc;
    const auto& tm  = impl.tetMesh;
    const auto& dtm = impl.d_tetMesh;
    const auto& ci  = tm.abd_fem_count_info;

    out = BatchedSceneTemplateHost{};
    out.dt               = ipc.IPC_dt;
    out.velocity_damping = impl.cfg.velocity_damping;
    out.gravity          = ipc.gravity;
    Eigen::Vector3d gn   = impl.cfg.ground_normal;
    if(gn.norm() > 1e-12)
        gn.normalize();
    else
        gn = Eigen::Vector3d(0.0, 1.0, 0.0);
    out.ground_normal    = make_double3(gn.x(), gn.y(), gn.z());
    out.ground_offset    = impl.cfg.ground_offset;
    out.has_ground       = !impl.cfg.skip_all_collision;

    out.friction_rate    = ipc.frictionRate;
    out.gd_friction_rate = ipc.gd_frictionRate;

    out.cloth_stretch_stiff  = ipc.stretchStiff;
    out.cloth_shear_stiff    = ipc.shearStiff;
    out.cloth_mu             = ipc.clothMu;
    out.cloth_lambda         = ipc.clothLambda;
    out.use_neohookean_shell = ipc.use_neohookean_shell;
    out.bend_stiff           = ipc.bendStiff;
    out.strain_rate          = ipc.strainRate;

    if(ipc.m_abd_system)
    {
        out.abd_kappa                        = ipc.m_abd_system->parms.kappa;
        out.joint_strength_ratio             = ipc.m_abd_system->parms.joint_strength_ratio;
        out.revolute_driving_strength_ratio  = ipc.m_abd_system->parms.revolute_driving_strength_ratio;
        out.prismatic_strength_ratio         = ipc.m_abd_system->parms.prismatic_strength_ratio;
        out.prismatic_driving_strength_ratio = ipc.m_abd_system->parms.prismatic_driving_strength_ratio;
        out.max_revolute_step_per_frame      = ipc.m_abd_system->parms.max_revolute_step_per_frame;
        out.max_prismatic_step_per_frame     = ipc.m_abd_system->parms.max_prismatic_step_per_frame;
    }

    out.dHat            = ipc.dHat;
    out.fDhat           = ipc.fDhat;
    out.bbox_diag_size2 = ipc.bboxDiagSize2;
    double eff_bb       = ipc.bboxDiagSize2;
    if(ipc.absolute_dhat > 0.0 && ipc.relative_dhat > 0.0)
        eff_bb = (ipc.absolute_dhat * ipc.absolute_dhat) / (ipc.relative_dhat * ipc.relative_dhat);
    out.eff_bbox_diag_size2 = eff_bb;
    out.dTol                = 1e-18 * eff_bb;
    out.mean_mass           = ipc.meanMass;

    {
        const double d_ref = 1.0e-16 * eff_bb;
        const double t_ref = d_ref - out.dHat;
        const double H_b   = (-2.0 * std::log(d_ref / out.dHat) - 4.0 * t_ref / d_ref)
                           + (t_ref * t_ref) / (d_ref * d_ref);
        out.suggest_kappa = (out.mean_mass == 0.0)
                                ? (1e11 / (4.0e-16 * eff_bb * H_b))
                                : (1e11 * out.mean_mass / (4.0e-16 * eff_bb * H_b));
        out.max_kappa     = 100.0 * out.suggest_kappa;
        if(ipc.fixed_kappa_cfg > 0.0)
        {
            out.suggest_kappa = ipc.fixed_kappa_cfg;
            out.max_kappa     = ipc.fixed_kappa_cfg;
        }
        else if(ipc.min_kappa_cfg > 0.0)
        {
            if(out.suggest_kappa < ipc.min_kappa_cfg)
                out.suggest_kappa = ipc.min_kappa_cfg;
            if(out.max_kappa < out.suggest_kappa)
                out.max_kappa = out.suggest_kappa;
        }
    }

    out.newton_tol           = ipc.Newton_solver_threshold;
    out.newton_velocity_tol  = ipc.newton_velocity_tol;
    out.newton_iter_cap      = ipc.newton_iter_cap;
    out.pcg_tol              = ipc.pcg_threshold;
    out.pcg_max_iter_ratio   = ipc.pcg_max_iter_ratio;
    out.line_search_max_iter = ipc.line_search_max_iter > 0 ? ipc.line_search_max_iter : 64;
    out.energy_abs_tol       = ipc.energy_abs_tol;
    out.energy_rel_tol       = ipc.energy_rel_tol;
    out.skip_all_collision   = ipc.m_skip_all_collision;

    out.num_verts          = static_cast<int>(ipc.vertexNum);
    out.abd_vert_offset    = static_cast<int>(ci.abd_point_offset);
    out.abd_vert_num       = static_cast<int>(ci.abd_point_num);
    out.fem_vert_offset    = static_cast<int>(ci.fem_point_offset);
    out.fem_vert_num       = static_cast<int>(ci.fem_point_num);
    out.abd_body_num       = static_cast<int>(ci.abd_body_num);
    out.fem_body_num       = static_cast<int>(ci.fem_body_num);
    out.collision_body_num = dtm.collision_body_num;

    out.rest_vertices.resize(out.num_verts);
    out.init_vertices.resize(out.num_verts);
    out.masses.resize(out.num_verts);
    out.apply_gravity.resize(out.num_verts);
    out.boundary_type.resize(out.num_verts);
    out.point_id_to_body_id.resize(out.num_verts);

    if(out.num_verts > 0)
    {
        CUDA_SAFE_CALL(cudaMemcpy(out.rest_vertices.data(), dtm.rest_vertexes,
                                  out.num_verts * sizeof(double3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.init_vertices.data(), dtm.vertexes,
                                  out.num_verts * sizeof(double3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.masses.data(), dtm.masses,
                                  out.num_verts * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.apply_gravity.data(), dtm.apply_gravity,
                                  out.num_verts * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.boundary_type.data(), dtm.BoundaryType,
                                  out.num_verts * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.point_id_to_body_id.data(), dtm.point_id_to_body_id,
                                  out.num_verts * sizeof(int), cudaMemcpyDeviceToHost));
    }
    out.vertex_metis_to_input = tm.vertex_metis_to_input;

    if(out.collision_body_num > 0)
    {
        out.body_id_to_is_fem.resize(out.collision_body_num, 0);
        out.collision_skip_matrix.resize(out.collision_body_num * out.collision_body_num, 0);
        out.ground_skip_body.resize(out.collision_body_num, 0);
        if(dtm.body_id_to_is_fem)
            CUDA_SAFE_CALL(cudaMemcpy(out.body_id_to_is_fem.data(), dtm.body_id_to_is_fem,
                                      out.collision_body_num * sizeof(int), cudaMemcpyDeviceToHost));
        if(dtm.collision_skip_matrix)
            CUDA_SAFE_CALL(cudaMemcpy(out.collision_skip_matrix.data(), dtm.collision_skip_matrix,
                                      out.collision_body_num * out.collision_body_num * sizeof(int),
                                      cudaMemcpyDeviceToHost));
        if(dtm.ground_skip_body)
            CUDA_SAFE_CALL(cudaMemcpy(out.ground_skip_body.data(), dtm.ground_skip_body,
                                      out.collision_body_num * sizeof(int), cudaMemcpyDeviceToHost));
    }

    if(out.num_verts > 0 && ipc.d_vert_mu)
    {
        out.vert_mu.resize(out.num_verts);
        CUDA_SAFE_CALL(cudaMemcpy(out.vert_mu.data(), ipc.d_vert_mu,
                                  out.num_verts * sizeof(double), cudaMemcpyDeviceToHost));
    }
    if(out.num_verts > 0 && ipc.d_vert_mu_gd)
    {
        out.vert_mu_gd.resize(out.num_verts);
        CUDA_SAFE_CALL(cudaMemcpy(out.vert_mu_gd.data(), ipc.d_vert_mu_gd,
                                  out.num_verts * sizeof(double), cudaMemcpyDeviceToHost));
    }

    // Volumetric FEM tets
    const int fem_tet_off = static_cast<int>(ci.fem_tet_offset);
    const int fem_tet_num = static_cast<int>(ci.fem_tet_num);
    if(fem_tet_num > 0)
    {
        out.fem_tets.resize(fem_tet_num);
        out.fem_dm_inv.resize(fem_tet_num);
        out.fem_vol.resize(fem_tet_num);
        out.fem_len_rate.resize(fem_tet_num);
        out.fem_vol_rate.resize(fem_tet_num);
        CUDA_SAFE_CALL(cudaMemcpy(out.fem_tets.data(), dtm.tetrahedras + fem_tet_off,
                                  fem_tet_num * sizeof(uint4), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.fem_dm_inv.data(), dtm.DmInverses + fem_tet_off,
                                  fem_tet_num * sizeof(__GEIGEN__::Matrix3x3d), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.fem_vol.data(), dtm.volum + fem_tet_off,
                                  fem_tet_num * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.fem_len_rate.data(), dtm.lengthRate + fem_tet_off,
                                  fem_tet_num * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.fem_vol_rate.data(), dtm.volumeRate + fem_tet_off,
                                  fem_tet_num * sizeof(double), cudaMemcpyDeviceToHost));
    }

    // Cloth triangles & hinges
    const int n_tri = tm.triangleNum;
    if(n_tri > 0)
    {
        out.tris.resize(n_tri);
        out.tri_dm_inv.resize(n_tri);
        out.tri_area.resize(n_tri);
        CUDA_SAFE_CALL(cudaMemcpy(out.tris.data(), dtm.triangles,
                                  n_tri * sizeof(uint3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.tri_dm_inv.data(), dtm.triDmInverses,
                                  n_tri * sizeof(__GEIGEN__::Matrix2x2d), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.tri_area.data(), dtm.area,
                                  n_tri * sizeof(double), cudaMemcpyDeviceToHost));
    }
    const int n_te = static_cast<int>(tm.tri_edges.size());
    if(n_te > 0)
    {
        out.tri_edges            = tm.tri_edges;
        out.tri_edge_adj         = tm.tri_edges_adj_points;
        out.use_dihedral_bending = ipc.use_dihedral_bending;
#ifdef USE_QUADRATIC_BENDING
        if(dtm.quad_bending_Q)
        {
            out.quad_bending_Q.resize(n_te);
            CUDA_SAFE_CALL(cudaMemcpy(out.quad_bending_Q.data(), dtm.quad_bending_Q,
                                      n_te * sizeof(Eigen::Matrix4d), cudaMemcpyDeviceToHost));
        }
#endif
    }

    // METIS MAS 16-vertex clusters
    out.metis_part_offset = static_cast<int>(tm.part_offset);
    out.partId_map_real   = tm.partId_map_real;
    out.real_map_partId   = tm.real_map_partId;

    // ABD rigid bodies & joints/drives
    if(out.abd_body_num > 0 && ipc.m_abd_sim_data && ipc.m_abd_system)
    {
        const auto& abd_dev = ipc.m_abd_sim_data->device;
        const auto& abd_sys = *ipc.m_abd_system;
        const int   nb      = out.abd_body_num;

        out.abd_init_q.resize(nb);
        out.abd_mass.resize(nb);
        out.abd_mass_inv.resize(nb);
        out.abd_scalar_mass.resize(nb);
        out.abd_volume.resize(nb);
        out.abd_gravity_acc.resize(nb);
        out.abd_is_fixed.resize(nb, 0);

        CUDA_SAFE_CALL(cudaMemcpy(out.abd_init_q.data(), abd_dev.body_id_to_q.data(),
                                  nb * sizeof(Eigen::Matrix<double, 12, 1>), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.abd_mass.data(), abd_dev.body_id_to_abd_mass.data(),
                                  nb * sizeof(ABDJacobiDyadicMass), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.abd_mass_inv.data(), abd_dev.body_id_to_abd_mass_inv.data(),
                                  nb * sizeof(Eigen::Matrix<double, 12, 12>), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.abd_scalar_mass.data(), abd_sys.body_mass.data(),
                                  nb * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.abd_volume.data(), abd_dev.body_id_to_volume.data(),
                                  nb * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.abd_gravity_acc.data(), abd_dev.body_id_to_abd_gravity.data(),
                                  nb * sizeof(Eigen::Matrix<double, 12, 1>), cudaMemcpyDeviceToHost));

        std::vector<BodyBoundaryType> h_btypes(nb);
        auto btype_view = ipc.m_abd_sim_data->body_id_to_boundary_type();
        CUDA_SAFE_CALL(cudaMemcpy(h_btypes.data(), btype_view.data(),
                                  nb * sizeof(BodyBoundaryType), cudaMemcpyDeviceToHost));
        for(int b = 0; b < nb; ++b)
            out.abd_is_fixed[b] = (h_btypes[b] == BodyBoundaryType::Fixed) ? 1 : 0;

        if(out.abd_vert_num > 0)
        {
            std::vector<ABDJacobi> h_J(out.abd_vert_num);
            CUDA_SAFE_CALL(cudaMemcpy(h_J.data(), abd_dev.unique_point_id_to_J.data(),
                                      out.abd_vert_num * sizeof(ABDJacobi), cudaMemcpyDeviceToHost));
            out.abd_point_xbar.resize(out.abd_vert_num);
            for(int i = 0; i < out.abd_vert_num; ++i)
            {
                const auto& xb     = h_J[i].x_bar();
                out.abd_point_xbar[i] = make_double3(xb.x(), xb.y(), xb.z());
            }
        }

        if(abd_sys.m_num_joints > 0)
        {
            out.joints.resize(abd_sys.m_num_joints);
            CUDA_SAFE_CALL(cudaMemcpy(out.joints.data(), abd_sys.m_joint_data.data(),
                                      abd_sys.m_num_joints * sizeof(JointConstraintGPUData),
                                      cudaMemcpyDeviceToHost));
        }
        if(abd_sys.m_num_revolute_driving > 0)
        {
            out.rev_drives.resize(abd_sys.m_num_revolute_driving);
            CUDA_SAFE_CALL(cudaMemcpy(out.rev_drives.data(), abd_sys.m_revolute_driving_data.data(),
                                      abd_sys.m_num_revolute_driving * sizeof(RevoluteDrivingGPUData),
                                      cudaMemcpyDeviceToHost));
            out.rev_ctrl_sr.assign(abd_sys.m_num_revolute_driving, 1.0);
            out.rev_init_ctrl_target.assign(abd_sys.m_num_revolute_driving, 0.0);
            for(int i = 0; i < abd_sys.m_num_revolute_driving
                           && i < static_cast<int>(tm.joint_angle_controls.size()); ++i)
            {
                out.rev_ctrl_sr[i]          = tm.joint_angle_controls[i].strength_ratio;
                out.rev_init_ctrl_target[i] = tm.joint_angle_controls[i].target_angle;
            }
        }
        if(abd_sys.m_num_prismatic > 0)
        {
            out.pris_joints.resize(abd_sys.m_num_prismatic);
            CUDA_SAFE_CALL(cudaMemcpy(out.pris_joints.data(), abd_sys.m_prismatic_data.data(),
                                      abd_sys.m_num_prismatic * sizeof(PrismaticJointGPUData),
                                      cudaMemcpyDeviceToHost));
        }
        if(abd_sys.m_num_prismatic_driving > 0)
        {
            out.pris_drives.resize(abd_sys.m_num_prismatic_driving);
            CUDA_SAFE_CALL(cudaMemcpy(out.pris_drives.data(), abd_sys.m_prismatic_driving_data.data(),
                                      abd_sys.m_num_prismatic_driving * sizeof(PrismaticDrivingGPUData),
                                      cudaMemcpyDeviceToHost));
            out.pris_ctrl_sr.assign(abd_sys.m_num_prismatic_driving, 1.0);
            out.pris_init_ctrl_target.assign(abd_sys.m_num_prismatic_driving, 0.0);
            for(int i = 0; i < abd_sys.m_num_prismatic_driving
                           && i < static_cast<int>(tm.prismatic_drive_controls.size()); ++i)
            {
                out.pris_ctrl_sr[i]          = tm.prismatic_drive_controls[i].strength_ratio;
                out.pris_init_ctrl_target[i] = tm.prismatic_drive_controls[i].target_distance;
            }
        }
        if(abd_sys.m_num_mag_pairs > 0)
        {
            out.mag_scale      = abd_sys.m_mag_scale;
            out.mag_eps        = abd_sys.m_mag_eps;
            out.mag_r_on       = abd_sys.m_mag_r_on;
            out.mag_r_off      = abd_sys.m_mag_r_off;
            out.mag_dipoles    = abd_sys.m_host_mag_dipoles;
            out.mag_pairs      = abd_sys.m_host_mag_pairs;
            out.mag_body_pairs = abd_sys.m_host_mag_body_pairs;
        }
    }

    // Surface mesh & shared LBVH topology
    out.surf_verts = tm.surfVerts;
    out.surf_faces = tm.surface;
    out.surf_edges = tm.surfEdges;

    out.f_bvh_leaf_num = ipc.bvh_f.active_leaf_count();
    if(out.f_bvh_leaf_num > 0 && ipc.bvh_f._nodes && ipc.bvh_f._meta)
    {
        const int n_nodes = 2 * out.f_bvh_leaf_num - 1;
        out.f_bvh_nodes.resize(n_nodes);
        out.f_bvh_meta.resize(n_nodes);
        CUDA_SAFE_CALL(cudaMemcpy(out.f_bvh_nodes.data(), ipc.bvh_f._nodes,
                                  n_nodes * sizeof(Node), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.f_bvh_meta.data(), ipc.bvh_f._meta,
                                  n_nodes * sizeof(NodeMeta), cudaMemcpyDeviceToHost));
    }

    out.e_bvh_leaf_num = ipc.bvh_e.active_leaf_count();
    if(out.e_bvh_leaf_num > 0 && ipc.bvh_e._nodes && ipc.bvh_e._meta)
    {
        const int n_nodes = 2 * out.e_bvh_leaf_num - 1;
        out.e_bvh_nodes.resize(n_nodes);
        out.e_bvh_meta.resize(n_nodes);
        CUDA_SAFE_CALL(cudaMemcpy(out.e_bvh_nodes.data(), ipc.bvh_e._nodes,
                                  n_nodes * sizeof(Node), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaMemcpy(out.e_bvh_meta.data(), ipc.bvh_e._meta,
                                  n_nodes * sizeof(NodeMeta), cudaMemcpyDeviceToHost));
    }
}
}  // namespace gipc
