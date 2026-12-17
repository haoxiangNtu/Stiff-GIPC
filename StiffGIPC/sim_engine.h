#pragma once
#ifndef STIFFGIPC_SIM_ENGINE_H
#define STIFFGIPC_SIM_ENGINE_H

#include <string>
#include <vector>
#include <map>
#include <cstdint>
#include <Eigen/Core>

struct JointAngleControlInfo;
struct PrismaticDrivingControlInfo;

namespace gipc
{

struct SimEngineConfig
{
    double dt                  = 1e-2;
    double density             = 1e3;
    double young_modulus       = 1e7;
    double poisson_rate        = 0.49;
    double friction_rate       = 0.4;
    double gd_friction_rate    = 0.4;
    double cloth_thickness     = 1e-3;
    double cloth_young_modulus = 1e6;
    double cloth_poisson_rate  = -1.0;    // <0 follows poisson_rate; >=0 overrides 2D cloth membrane/bending Poisson ratio
    bool   use_neohookean_shell = false;  // runtime 2D shell membrane model: false = Baraff-Witkin (default), true = 1:1 libuipc 2D plane-stress NeoHookeanShell
    double bend_young_modulus    = 1e5;
    double bend_yield_angle      = 0.0;     // shell plasticity: hinge yield angle (rad), 0 = elastic (auto-enables dihedral bending)
    double bend_plastic_rate     = 1.0;     // 0..1, share of the over-yield hinge angle that becomes permanent each step
    bool   use_dihedral_bending  = false;   // runtime nonlinear SO(3)-invariant DiscreteShell dihedral bending (vs default linearized quadratic Q(x)I_3)
    double bend_phys_scale       = 0.0;     // >0 uses discrete-shells hinge weight scale*|e|^2/A_e (1.0 -> calibrated 3/3.7; 0 = legacy |e|)
    double cloth_density       = 2e2;
    double strain_rate         = 100;
    double soft_motion_rate    = 1e0;
    double newton_tol          = 1e-2;
    // [uipc-style, opt-in] physical Newton exit: converged when the max vertex
    // displacement of the step <= newton_velocity_tol * dt (units m/s; uipc
    // default is 0.05). 0 = OFF (legacy newton_tol * length-scale * dt keeps
    // exact current behavior). Scene-size and env-count independent by
    // construction; also makes relative_dhat fully inert for the exit check.
    double newton_velocity_tol = 0.0;
    // [kappa scale] Explicit mean vertex mass for the adaptive barrier-stiffness bounds
    // (suggestKappa / upperBoundKappa are proportional to it). 0 = computed as total lumped
    // vertex mass / vertex count, which falls with the number of massless ABD surface
    // vertices (refining a rigid collision mesh alone softens contact). >0 pins the scale.
    double kappa_mean_mass = 0.0;
    // [kappa alignment] Optional explicit floor or constant override for contact barrier stiffness Kappa.
    double min_kappa       = 0.0;
    double fixed_kappa     = 0.0;
    // [per-body / per-pair contact stiffness] Automatic heterogeneous body/domain
    // barrier-stiffness conditioning + explicit contact_tabular overrides.
    bool   per_body_kappa      = true;
    double pcg_tol             = 1e-4;
    double relative_dhat       = 1e-3;

    double joint_strength_ratio            = 100.0;
    double revolute_driving_strength_ratio = 100.0;
    double prismatic_strength_ratio        = 100.0;
    double prismatic_driving_strength_ratio = 100.0;

    // Per-frame driving target slew limits. These are part of solver semantics:
    // interactive soft-FEM demos often use small limits, while Newton/IsaacLab
    // articulation position targets expect much larger immediate target motion.
    double max_revolute_step_per_frame  = 0.1;    // rad
    double max_prismatic_step_per_frame = 0.002;  // m

    double collision_detection_buff_scale = 1.0;
    double linear_system_buff_scale       = 1.0;
    // Margin multiplier on the INTERNAL (FEM/ABD/joint) Hessian-triplet buffer,
    // reserved for the Strategy-D chain-rule pin-pin expansion range. Hardcoded
    // 32 historically; measured ~0 extension for non-rigid-heavy scenes, so it
    // is the dominant per-env over-reservation and the wall for scaling envs.
    // Lower it (e.g. 4) for multi-env; keep 32 for Strategy-D hybrid meshes
    // that actually expand.
    double triplet_internal_margin        = 32.0;
    // Absolute contact distance (meters). >0 pins dHat to this value instead of
    // deriving it from the merged-scene bbox diagonal (which inflates with env
    // count/spacing -> super-linear contact). Set to the single-env dHat_sqrt
    // for multi-env. 0 = legacy bbox-derived behavior (no change for single-env).
    double absolute_dhat                  = 0.0;
    // Absolute friction stiction threshold epsv (m/s). >0 decouples the IPC
    // friction smoothing from the scene scale (fDhat = epsv^2). IPC-paper
    // guidance: ~1e-3*scene_len default; 1e-5 m/s for static accuracy. 0 =
    // legacy scene-derived value (bit-identical to previous releases).
    double absolute_epsv                  = 0.0;
    // Persistent friction anchors (true stiction; see GIPC::carryFrictionAnchors).
    // Default ON as of 0.8.5.4 — held grasps stop creeping. STIFF_FRIC_ANCHOR
    // env (0/1) overrides; false restores the legacy per-step-reset friction.
    bool   friction_anchor                = true;
    int    preconditioner_type            = 1;  // 1 = MAS
    int    cuda_device                    = 0;

    bool   semi_implicit_enabled  = false;
    double semi_implicit_beta_tol = 1e-3;
    int    semi_implicit_min_iter = 1;
    // [per-env productization] per-env Newton iteration budget: an env still
    // active at this iter is force-frozen with status TIMEOUT (others continue
    // unaffected). 0 = off. Host per-env path only.
    int    env_newton_iter_cap    = 0;
    // [T1] line-search backtracking budget before the engine reports a
    // non-descent step. 8 was the old hard-coded value (bad steps accepted
    // silently); 64 matches libuipc.
    int    line_search_max_iter   = 64;
    // Optional shared energy-comparison tolerance for merged and per-env line
    // search. Defaults to exact non-increase, matching libuipc's IPC path:
    // E1 <= E0. Nonzero values explicitly allow
    // E1 <= E0 + abs_tol + rel_tol*|E0| (plus Armijo when enabled).
    double energy_abs_tol         = 0.0;
    double energy_rel_tol         = 0.0;
    int    newton_iter_cap        = 1000;
    double pcg_max_iter_ratio     = 0.3;   // PCG iteration cap as a fraction of the DOF count

    bool   skip_all_collision = false;

    double velocity_damping = 0.0;  // per-step velocity scaling: v *= (1 - damping)

    // [magnetics] Variational multi-dipole permanent magnet parameters
    double magnetic_regularization = 1e-5;  // core softening eps (m)
    double magnetic_cutoff_on      = 0.0;   // C^2 quintic far-field cutoff onset (m); <=0 disables
    double magnetic_cutoff_off     = 0.0;   // C^2 quintic far-field cutoff zero radius (m)

    Eigen::Vector3d gravity = Eigen::Vector3d(0.0, -9.8, 0.0);

    Eigen::Vector3d ground_normal = Eigen::Vector3d(0.0, 1.0, 0.0);
    double          ground_offset = -1.0;

    std::string assets_dir;  // override GIPC_ASSETS_DIR if non-empty
};

struct JointInfo
{
    std::string name;
    double      lower_limit;     // radians for revolute, metres for prismatic
    double      upper_limit;
    double      target;          // current target (radians / metres)
    double      strength_ratio;
    bool        is_prismatic;
};

struct BodyLoadRecord
{
    int         body_type;      // 0=ABD, 1=FEM
    int         body_offset;    // index into ABD or FEM body array
    int         vertex_offset;  // first vertex index in global vertex array
    int         vertex_count;   // number of vertices for this load
    int         asset_id  = -1; // link to shared MeshAsset (-1 = none)
    int         instance_id = 0;// which instance of the asset
    std::string label;          // optional identifier (prim path, mesh name, etc.)
};

struct MeshAsset
{
    int                 asset_id;
    std::vector<double> rest_vertices;  // local-space vertices (N*3 flat)
    std::vector<int>    faces;          // face indices (M*vpf flat)
    int                 num_verts;
    int                 num_faces;
    int                 verts_per_face;
    int                 dimensions;
    int                 body_type;      // 0=ABD, 1=FEM
    double              young_modulus;
    int                 boundary_type;
};

struct InstancedLoadResult
{
    std::vector<int> body_offsets;    // N body indices
    std::vector<int> vertex_offsets;  // N vertex start indices
    std::vector<int> vertex_counts;   // N vertex counts (all same for same mesh)
    int              asset_id;        // shared mesh asset reference
};

// [liquid] MPM Lite water inside the IPC Newton solve (see
// MPM_IPC_MONOLITHIC_DESIGN.md). Registered before finalize();
// the grid-node pool and the particles become two point-only FEM bodies
// appended after every other body.
struct LiquidSpec
{
    double          dx              = 0.005;
    Eigen::Vector3d domain_lo       = Eigen::Vector3d(0, 0, 0);
    Eigen::Vector3d domain_hi       = Eigen::Vector3d(1, 1, 1);
    double          rho             = 1000.0;
    double          kappa           = 1e5;
    double          particle_volume = 0.0;   // rest volume per particle (0 = dx^3/8)
    int             node_pool       = 0;     // 0 = auto (12x the seed's node count, >= 8192)
    double          mass_floor      = 0.05;  // node mass floor (fraction of rho*dx^3): conditions free-surface nodes
    bool            apic            = true;
    double          apic_ratio      = 1.0;   // APIC affine scale (1 = APIC, 0 = PIC)
    double          push_apart      = 0.9;   // particle min-spacing floor (fraction of seed spacing, 0 = off)
    int             j_mode          = 3;     // 0 tracked J, 1 SPH-density reinit, 2 cell-density, 3 hybrid (default), 4 cell-density x geometric fill (no surface creep / layer loss)
    double          ground_mu       = 0.3;   // particle-ground friction (spilled water skates forever on a frictionless table); solids stay 0
    int             model           = 0;     // 0 = water (EOS kappa), 1 = elastic solid (fixed corotated, young/poisson), see liquid_system.cuh
    double          young           = 1e5;   // model 1
    double          poisson         = 0.3;   // model 1
    double          plastic_stretch  = 0.0;  // model 1 plasticity: principal stretch cap 1 + s (tension cut-off, the body tears open); 0 = off
    double          plastic_compress = 0.0;  // model 1 plasticity: principal stretch floor 1 - c (crushing); 0 = off
    double          plastic_yield    = 0.0;  // model 1 plasticity: von Mises bound on |dev ln S| of F_p; 0 = off
    double          plastic_damage   = 0.0;  // model 1 damage: largest principal stretch > 1 + d breaks a particle for good; 0 = off
    double          plastic_damage_residual = 0.1;  // model 1 damage: share of the elastic energy a broken particle keeps (+ full compression; 0 jets them out)
    double          plastic_damage_strain   = 0.0;  // model 1 ductile damage: accumulated equivalent plastic strain > this breaks a particle; 0 = off
    double          mu              = 0.0;   // particle-solid friction, pair coefficient sqrt(mu x the body's mu): water 0 (inviscid); a model-1 solid needs it
    double          stick_h         = 0.0;   // particles within stick_h of the ground plane freeze (puddle instead of a tension-free sheet); 0 = off
};

class SimEngine
{
  public:
    SimEngine();
    ~SimEngine();

    SimEngine(const SimEngine&)            = delete;
    SimEngine& operator=(const SimEngine&) = delete;

    void set_config(const SimEngineConfig& cfg);
    const SimEngineConfig& config() const;

    // Per-frame solver log verbosity: 0 = silent (engine plays nice in
    // co-simulation / piped tooling), >=1 = verbose (default).
    void set_log_level(int level);

    // Tear down the whole world (bodies, FEM/ABD, constraints, GPU buffers) and
    // return to a fresh empty state, preserving Config.  Re-run load_*()+finalize().
    void reset();

    void init_cuda();

    void load_urdf(const std::string&     urdf_path,
                   const Eigen::Matrix4d& global_transform,
                   bool                   root_fixed                = true,
                   bool                   revolute_as_motor         = false,
                   double                 default_young             = 1e7,
                   const std::map<std::string, double>& initial_joint_angles = {});

    // Load a raw mesh (.msh for 3D tet, .obj for 2D cloth/shell).
    // dimensions: 2 = triangle shell, 3 = tet volume.
    // body_type:  0 = ABD (rigid), 1 = FEM (deformable).
    // boundary_type: 0 = Free, 1 = Fixed.
    // ABD bodies must be loaded before any FEM body.
    void load_mesh(const std::string&     mesh_path,
                   int                    dimensions,
                   int                    body_type,
                   const Eigen::Matrix4d& transform,
                   double                 young_modulus,
                   int                    boundary_type = 0);

    // Load mesh from in-memory vertex/face data (no file I/O).
    // For dim=3 with surface-only data, internally tetrahedralizes.
    void load_mesh_from_data(const double*          vertices,
                             int                    num_verts,
                             const int*             faces,
                             int                    num_faces,
                             int                    verts_per_face,
                             int                    dimensions,
                             int                    body_type,
                             const Eigen::Matrix4d& transform,
                             double                 young_modulus,
                             int                    boundary_type = 0);

    // Load one mesh as N instances with different transforms.
    // The mesh topology is parsed/written to disk once; each instance
    // gets its own body in the engine with an independent transform.
    // Returns body offsets, vertex ranges, and the shared asset_id.
    InstancedLoadResult load_mesh_instanced(
        const double*                          vertices,
        int                                    num_verts,
        const int*                             faces,
        int                                    num_faces,
        int                                    verts_per_face,
        int                                    dimensions,
        int                                    body_type,
        const std::vector<Eigen::Matrix4d>&    transforms,
        double                                 young_modulus,
        int                                    boundary_type = 0);

    // ---- Mesh asset queries ----
    int              get_mesh_asset_count() const;
    const MeshAsset& get_mesh_asset(int asset_id) const;

    void add_ground(double height = 0.0);

    void add_collision_exclusion(int body_a, int body_b);
    // FEM self-collision of one body on/off (before finalize). Only same-body pairs are affected; contact with every
    // other body stays on. (A self-exclusion through add_collision_exclusion(b, b) would instead mark the body fully
    // isolated: the BVH-skip uses the skip-matrix diagonal as "collides with nothing".)
    void set_body_self_collision(int body, bool enabled);
    /// Declare one group id per collision body. Non-negative ids must be dense
    /// [0,N), N <= device_TetraData::kGroupSlotCapacity (4096). Wildcard -1 is
    /// supported only by merged-mode execution; isolated/strict require every
    /// body to be grouped. Validated at finalize().
    void set_body_groups(const std::vector<int>& groups);
    // [multi-env subscene] Per-VERTEX env id (length = engine vertex count). The
    // broad-phase skips contact pairs whose two vertices carry different (>=0) env
    // ids -> cross-env isolation without spatial separation, uniform for FEM+ABD.
    void set_vertex_env_ids(const std::vector<int>& env_ids);
    // [multi-env determinism 4.1] per-GROUP world offset (flat xyz, 3 per group). The engine
    // expands to per-vertex (via point->body->group) and the BVH builds on _vertexes+offset
    // (envs spatially separated) while narrow-phase stays on local _vertexes (deterministic).
    // Call AFTER finalize(). Keep the up-axis component 0 so ground contact stays shared.
    void set_env_offsets(const std::vector<double>& per_group_xyz);
    void add_ground_collision_skip(int body_id);

    /// Stitch a FEM vertex to an ABD body via a soft spring constraint.
    /// At each step, the FEM vertex is pulled toward
    ///   target_world = world_pos(_bodyId-th vertex of abd_body) + rest_offset_world
    /// where rest_offset_world is a world-frame offset (NOT body-local).
    /// For best behavior with ABD rotation, place the FEM vertex coincident
    /// with the chosen ABD anchor vertex at finalize time (rest_offset = 0).
    ///
    /// Must be called before finalize().
    /// Spring stiffness is controlled by Config::soft_motion_rate.
    /// Internally appends to tetMesh.targetIndex / tetMesh.targetPos and
    /// d_tetMesh.stitch_paired_vertex / .stitch_rest_offset / .stitch_abd_body_id,
    /// bumping tetMesh.softNum.
    void add_stitch_spring(int fem_vertex_global_id,
                           int abd_anchor_vertex_global_id,
                           int abd_body_id,
                           const Eigen::Vector3d& rest_offset_world);

    /// [Per-region Young's modulus] Override per-tet Young's modulus for one
    /// FEM body. `body_offset` = index into get_load_records().  The array
    /// length must equal the number of tets owned by that body (a tet is
    /// "owned" if all 4 of its vertices lie inside the body's vertex range).
    /// Tets are matched in their loaded order.
    ///
    /// Must be called BEFORE finalize() — vert_youngth_modules[] is read at
    /// finalize-time to compute per-tet Lame parameters which then go to GPU.
    /// After finalize, changes here have no effect (data is on device).
    void set_per_tet_young_for_body(int body_offset,
                                    const std::vector<double>& per_tet_young);

    /// [per-body density] Override one SOFT body's density (FEM tet volume or
    /// cloth shell). `body_offset` = index into get_load_records(). Applies to
    /// every tet (all 4 verts inside the body's vertex range) and every
    /// triangle shell element (all 3 verts inside) owned by that body; the
    /// mass build at finalize then uses it instead of the global
    /// Config.density / cloth_density. Must be called AFTER the body is loaded
    /// and BEFORE finalize(). Throws if the record owns no soft elements
    /// (e.g. an ABD body — use set_abd_body_density for those).
    void set_soft_body_density(int body_offset, double density);

    /// [per-body friction] Override one body's friction coefficient.
    /// `body_offset` = index into get_load_records(); applies to every vertex
    /// of that body (ABD or FEM/cloth). Self-contact pairs combine the two
    /// sides' mu geometrically (sqrt(mu_a * mu_b)); ground contact uses
    /// `ground_mu` for this body's vertices (< 0 = keep the global
    /// gd_friction_rate). Call AFTER loading the body and BEFORE finalize().
    /// If no body is ever overridden the engine runs the legacy global-mu
    /// path bit-identically.
    void set_body_friction(int body_offset, double mu, double ground_mu = -1.0);

    /// [per-body / per-pair contact stiffness (contact_tabular)]
    /// Override one body's relative contact barrier stiffness multiplier (> 0)
    /// and optional ground barrier stiffness multiplier (< 0 = follow kappa_scale).
    /// `body_offset` = index into get_load_records(); call AFTER loading and BEFORE finalize().
    void set_body_contact_stiffness(int body_offset, double kappa_scale, double ground_kappa_scale = -1.0);

    /// Explicitly override the contact barrier stiffness multiplier (> 0) between
    /// two loaded bodies (`body_offset_a`, `body_offset_b` in get_load_records()).
    void set_pair_contact_stiffness(int body_offset_a, int body_offset_b, double kappa_scale);

    // ---- Variational Multi-Dipole Permanent Magnets ----
    /// Attach a permanent-magnet sub-dipole to an ABD body (`body_id` = ABD body index).
    /// `world_pos` (m) and `world_moment` (A*m^2) are specified in world coordinates at
    /// initial load pose; call BEFORE finalize().
    void add_magnetic_dipole(int                    body_id,
                             const Eigen::Vector3d& world_pos,
                             const Eigen::Vector3d& world_moment);

    /// Bulk-attach `count` permanent-magnet sub-dipoles to an ABD body (world coordinates).
    void add_magnetic_dipoles_batch(int           body_id,
                                    const double* world_positions,
                                    const double* world_moments,
                                    int           count);

    /// Runtime magnetic strength scale multiplier (default 1.0, 0.0 disables).
    /// Safe to call between steps without invalidating CUDA Graphs.
    void   set_magnetic_scale(double scale);
    double get_magnetic_scale() const;

    /// Exact physical magnetic wrench on `body_id` (force in N, torque in N*m about body COM).
    /// Returns total physical magnetic potential energy U (Joules, without dt^2).
    double get_magnetic_wrench(int body_id, double out_force[3], double out_torque[3]) const;
    double get_magnetic_energy() const;
    int    get_magnetic_dipole_count() const;
    int    get_magnetic_pair_count() const;

    /// [contact-force distribution] Per-vertex physical contact FORCES (N,3)
    /// in NEWTONS: -gradient/dt^2 (body-body barrier; ground barrier added
    /// when include_ground; friction NOT included). Rebuilds contacts once
    /// (BVH+CP); call between frames. NOTE: units deliberately DIFFER from the
    /// legacy batched API, which returns raw gradients (-force*dt^2) (sum over a
    /// body's vertices = its net contact force). Writes min(n, vertexNum)
    /// triples into out3; returns the number written.
    /// components: 0 = normal only (historic), 1 = friction_lagged only
    /// (the friction-potential gradient the solver actually used this step —
    /// positions current, lambda/tangent basis lagged), 2 = total.
    int get_vertex_contact_forces(double* out3, int n, bool include_ground = true,
                                  int components = 0);

    /// [FEM stress] Per-vertex von Mises stress (Pa) of the current state:
    /// per-tet Neo-Hookean Cauchy stress -> von Mises -> per-vertex MAX over
    /// incident tets. Vertices not in any tet (cloth, ABD) get 0. Writes
    /// min(n, vertexNum) values; returns the number written.
    int get_fem_von_mises_stress(double* out, int n);

    /// [episode reset] Zero the transient contact state that outlives a
    /// teleport: the current/lagged contact-pair host mirrors and the
    /// lagged-friction snapshot. Without this, the first solve after an
    /// in-place teleport reset builds its friction set from the PREVIOUS
    /// episode's pair list (measured: 1116 stale pairs -> phantom friction,
    /// 24 um state divergence vs a fresh build). Call after teleporting
    /// bodies between episodes. Deliberately NOT called inside the teleport
    /// APIs themselves: teleporting one body mid-scene must not clear the
    /// friction state of every other contact.
    void reset_transient_contact_state();
    /// [gpu-direct] Vertex permutation between engine-internal (device) order
    /// and input (load) order: out[engine_idx] = input_idx.
    ///
    /// The host getters (get_vertex_positions / get_surface_faces / ...) already
    /// unscramble this, so it is invisible from Python -- but
    /// get_vertices_device_ptr() hands out the RAW device buffer, which is in
    /// engine order. Anything doing zero-copy GPU work on those vertices (e.g. a
    /// tactile depth rasteriser indexing a gel's surface triangles) must remap
    /// its input-order indices through the inverse of this permutation.
    ///
    /// Writes min(n, vertexNum) entries and returns the number written. Writes
    /// the identity when no MAS reorder was applied (preconditioner_type == 0
    /// or ABD-only scenes), so callers need no special case.
    int get_vertex_metis_to_input(int* out, int n) const;

    /// [per-env productization] Newton iter at which each env froze last solve
    /// (converged / timeout / diverged; -1 = ran to loop end or absent).
    /// 256 slots. Host per-env path only (per_env_exit / STIFF_PERENV_ALPHA).
    std::vector<int> get_per_env_newton_iters() const;
    /// [per-env productization] Per-env status of the last solve:
    /// 0 active/absent, 1 converged, 2 timeout, 3 diverged. 256 slots.
    std::vector<int> get_per_env_status() const;

    /// [FEM-pin] Hard-constraint pin: forces a FEM vertex's world position
    /// to follow an ABD anchor vertex by a fixed offset, EXACTLY (no soft
    /// spring error). Acts like a stitch spring with infinite stiffness —
    /// implemented as a direct projection kernel applied right after each
    /// line-search step (so IPC's contact barrier sees the corrected FEM
    /// pose).
    ///
    /// When to use vs add_stitch_spring:
    ///   spring: bilateral force-based coupling, FEM can lag ABD under
    ///           fast motion (line-search retreats), rest length sets
    ///           how slack the connection is.
    ///   pin:    FEM vertex *equals* abd_anchor + offset every step.
    ///           ABD doesn't feel any reaction force from the pin (no
    ///           condition-number blowup), and FEM tracks ABD perfectly.
    ///           Useful for "rigidly-attached" parts of a deformable
    ///           body (e.g. soft gripper finger pad fused to a rigid
    ///           finger backbone).
    ///
    /// Must be called before finalize().
    void add_fem_pin_to_abd(int fem_vertex_global_id,
                            int abd_anchor_vertex_global_id,
                            int abd_body_id,
                            const Eigen::Vector3d& rest_offset_world);

    /// [Hybrid mesh] bulk-add FEM pins with EXPLICIT local positions.
    ///
    /// This is the per-vertex pin API designed for hybrid ABD-FEM mesh
    /// scenarios where the rigid region of a continuous tet mesh is
    /// kinematically driven by an ABD body.  Use this when you already
    /// know each pinned vertex's coordinate in the ABD body's REST frame
    /// (e.g. from tools/build_hybrid_mesh.py output's vertex_local_pos).
    ///
    /// Difference from add_fem_pin_to_abd:
    ///   - No anchor vertex needed (no need to identify a paired ABD vert).
    ///   - local_pos is taken AS-IS, not re-derived in finalize() from a
    ///     world-space rest offset.
    ///   - Fast bulk path: avoids per-pin Python<->C++ round-trips at
    ///     hybrid-mesh scales (1k+ pins).
    ///
    /// The three input vectors must have the same length n_pins.
    /// Must be called before finalize().
    void add_fem_pins_with_local_pos(
        const std::vector<int>&             fem_vertex_global_ids,
        const std::vector<int>&             abd_body_ids,
        const std::vector<Eigen::Vector3d>& abd_local_positions);

    /// libuipc-style per-face orient labels for an ABD surface body.
    /// Pass one int per triangle, in {-1, 0, +1}; non-zero values flip
    /// (or preserve) the face's normal sign at mass/centroid/inertia
    /// integration time WITHOUT mutating face vertex order. Empty vector
    /// = revert to "use winding as-is" (default behavior).
    /// MUST be called before finalize() (after that, surface mesh data
    /// has already been copied to ABDSystem).
    /// Returns false if body_id has no surface mesh body in tetMesh
    /// (e.g. it's a FEM body or out-of-range).
    bool set_abd_body_face_orient(int body_id, const std::vector<int>& orient);

    /// Read current per-face orient labels for an ABD surface body.
    /// Returns empty vector if body has no orient overrides set.
    std::vector<int> get_abd_body_face_orient(int body_id) const;

    /// Pre-finalize accessors for per-body surface mesh data — needed by
    /// Python helpers that compute orient labels before finalize().
    /// Returns flattened (N,3) double for verts, (M,3) int for faces.
    /// Empty if body_id has no surface-mesh body in tetMesh.
    std::vector<double> get_abd_surface_body_vertices(int body_id) const;
    std::vector<int>    get_abd_surface_body_triangles(int body_id) const;

    // ---- Programmatic joint creation (must call before finalize()) ----
    // Parent/child IDs may be in either numeric order. Invalid or identical IDs
    // throw std::invalid_argument. Returns the constraint index.

    int add_fixed_joint(int parent_body, int child_body,
                        const Eigen::Vector3d& world_anchor,
                        const Eigen::Vector3d& world_normal,
                        const Eigen::Vector3d& world_bitangent);

    /// [passive joints] passive=true creates a PURE hinge/slider: the position
    /// servo (strength_ratio) is zeroed so the joint swings/slides freely under
    /// physics; URDF limits still act (independent joint_limit penalty).
    /// passive=false (default) keeps the historic position-servo behavior.
    int add_revolute_joint(int parent_body, int child_body,
                           const Eigen::Vector3d& world_axis,
                           const Eigen::Vector3d& joint_pos,
                           double lower_limit, double upper_limit,
                           double initial_angle = 0.0,
                           const std::string& name = "",
                           bool passive = false);

    int add_prismatic_joint(int parent_body, int child_body,
                            const Eigen::Vector3d& world_center,
                            const Eigen::Vector3d& world_axis,
                            double lower_limit, double upper_limit,
                            const std::string& name = "",
                            bool passive = false);

    // Per-vertex boundary type (0=Free, 1=Fixed). Must call before finalize().
    void set_vertex_boundary(int vertex_index, int boundary_type);

    int  get_abd_body_count() const;
    int  get_fem_body_count() const;
    int  get_vertex_count_host() const;
    void get_vertex_position_host(int idx, double out_xyz[3]) const;
    /// Batch host-side vertex getter (zero device sync, reads from
    /// tetMesh.vertexes directly). Useful PRE-finalize for setting up
    /// stitch springs / joint constraints / etc.
    void get_vertex_positions_host(double* out_xyz, int count) const;

    void finalize();

    void step();

    // ---- State queries ----
    int      get_vertex_count() const;
    uintptr_t get_vertices_device_ptr() const;  // [gpu-direct] double3* device ptr to vertex buffer
    int      get_surface_face_count() const;
    int      get_surface_vertex_count() const;

    void     get_vertex_positions(double* out_xyz, int count) const;
    // [decouple] per-vertex env/group id ALIGNED to get_vertex_positions order (input order):
    // out[v] = body_groups[point_id_to_body_id[v]] (-1 if ungrouped). Lets Python extract a single
    // env's verts (verts[groups==g]) for batch-invariance tests regardless of the type-grouped layout.
    void     get_point_groups(int* out, int count) const;
    void     get_surface_faces(uint32_t* out_idx, int face_count) const;
    void     get_surface_vertex_indices(uint32_t* out_idx, int count) const;

    // ---- ABD body state (GPU readback) ----
    // Read 4x4 transform matrices for ABD bodies at given offsets.
    // q = [p, a1, a2, a3] -> mat4[:3,:3] = A^T, mat4[:3,3] = p
    void get_abd_body_transforms(const int* body_offsets, double* out_mat4x4, int count) const;
    void set_abd_body_transforms(const int* body_offsets, const double* mat4x4, int count);

    // Teleport ABD bodies: sets q, q_prev, q_tilde, q_temp to the new state
    // and zeros q_v and dq.  Use this for initialization/reset to avoid
    // phantom velocities from stale q_prev.
    void teleport_abd_bodies(const int* body_offsets, const double* mat4x4, int count);

    // Read/write ABD velocity as 4x4 matrices (velocity of q).
    void get_abd_body_velocities(const int* body_offsets, double* out_mat4x4, int count) const;
    void set_abd_body_velocities(const int* body_offsets, const double* mat4x4, int count);

    /// Set per-frame Animated-target for an ABD body that was loaded with
    /// boundary_type=Animated (=3).  Each step the engine adds a soft
    /// quadratic penalty
    ///     E += 0.5 * strength * (||q.t - target||^2 + ||A(q) - I||_F^2)
    /// to the body's energy.  This keeps the body's translation tracking
    /// `target` and its rotation near identity, without removing the body's
    /// 12 DOFs from the PCG system — so M3.5 chain-rule pins to this body
    /// still propagate correctly, and standard joint constraints can attach
    /// to the body's q.  Coordinates are in world space (meters).
    /// Strength <= 0 falls back to the default 1e6.
    void set_body_animated_target(int body_id,
                                  double target_x, double target_y, double target_z,
                                  double strength = 0.0);

    /// Toggle gravity for all vertices of a body, applied at next step.  Use
    /// this for ABD bodies that are kinematically driven by joints to a
    /// Fixed parent — e.g. a gripper hanging off an arm link via revolute
    /// joint.  Without disabling, joint penalty must continuously cancel
    /// gravity each step, leaving residual that accumulates as drift +
    /// destabilizes Newton when combined with chain-rule pins.  body_id is
    /// the GLOBAL body id (ABD bodies first, then FEM).  Must call AFTER
    /// finalize() (writes to GPU buffer directly).
    void set_body_apply_gravity(int body_id, bool enabled);

    /// Override one ABD body's density (mass = density * volume). Call after
    /// loading the body and before finalize().
    void set_abd_body_density(int body_id, double density);

    /// Override one surface-mesh ABD body's total mass in kilograms. Call after
    /// loading the body and before finalize().
    void set_abd_body_mass(int body_id, double mass);

    /// Override one ABD body's inertial props (mass, COM[3], inertia[9] row-major
    /// 3x3 about COM, all in the load/world frame). Call after loading the body
    /// and before finalize(). Use authored URDF inertia instead of welded-mesh.
    void set_abd_body_inertia(int body_id, double mass,
                              const double* com3, const double* inertia9);

    /// [force-control] Set a per-body external LINEAR force (N) on an ABD body
    /// (global body id). Persistent until changed; (0,0,0) clears. Applied as an
    /// acceleration M^{-1}F in the q_tilde prediction, like gravity. Call AFTER
    /// finalize(). Mirrors libuipc AffineBodyExternalBodyForce (linear subset).
    void set_body_external_force(int body_id, double fx, double fy, double fz);
    void set_body_external_wrench(int body_id, const double* w12);  // full 12-DOF (linear+affine)

    /// Returns the 4×4 world transform of a URDF link, computed by the
    /// importer's forward kinematics from the link tree + joint angles.
    /// Available immediately after load_urdf() (no need to finalize).
    /// Useful for placing additional bodies (e.g. hybrid gripper) attached
    /// to a specific link with correct orientation in world space.
    /// Returns identity if link_name not found.
    Eigen::Matrix4d get_urdf_link_transform(const std::string& link_name) const;

    /// Override the mesh used for a URDF link in the next load_urdf() call.
    /// URDF importer normally reads the link's <collision> mesh filename
    /// (.obj/.stl) — but for engine bodies we usually want a tetrahedralized
    /// .msh.  Call this BEFORE load_urdf() for each link you want overridden.
    /// All overrides are consumed (cleared) by the next load_urdf().
    /// Required when the URDF references a mesh file that doesn't exist on
    /// disk — without override, URDF importer skips that link silently.
    void set_urdf_mesh_override(const std::string& link_name,
                                const std::string& msh_path,
                                double young_modulus = 1e7);

    // ---- Liquid (MPM Lite + IPC monolithic) ----
    /// Register a liquid: `xyz` = (n,3) particle seed positions. Must be
    /// called BEFORE finalize(); the liquid bodies are appended last.
    void add_liquid(const double* xyz, int n, const LiquidSpec& spec);
    int  get_liquid_particle_count() const;
    void get_liquid_particles(double* out_xyz) const;
    void get_liquid_velocities(double* out_xyz) const;
    void get_liquid_J(double* out) const;
    void set_liquid_J(const double* in);   // test hook: overwrite tracked particle J (n = liquid particle count)
    void get_liquid_damage(int* out) const;
    void get_liquid_plastic_strain(double* out) const;
    /// out[0]=active cells, out[1]=active nodes, out[2]=node pool, out[3]=node slot base,
    /// out[4]=particle slot base, out[5]=node body id, out[6]=particle body id
    void get_liquid_stats(int* out19) const;
    int  get_liquid_wall_forces(double* out3, int n) const;   // liquid -> solid wall-constraint reaction per solid vertex (N)
    void set_liquid_pump_chamber(const double* tip, const double* top, double radius, double V_cav, double p0, double bore_radius);
    void get_liquid_pump_state(double* out6) const;   // V_air, p_gauge, V_liq, n_column, V0, sealed
    void set_liquid_visc(double mu);                   // runtime LIQ_VISC (Pa s): e.g. a settle phase at high viscosity, then water
    void get_liquid_ghost_reaction(double* out3);      // CPIC: voxel-pressure force on the fixed ghost nodes (N)   // [0..6] layout, [7..18] last-step clamp / fallback counters
    /// Dropper / pipette pump for the liquid: particles within `radius` of the segment
    /// tip->top (world coords; the region extends 10 mm beyond the tip) receive an
    /// acceleration `accel` along tip->top before each step (+ suction up the tube,
    /// - squeeze out of the tip, 0 = off). Call every frame with the live tube geometry.
    /// bore_radius (<= 0: = radius): the intake conveyor only draws in particles within
    /// bore_radius - dhat of the axis, i.e. under the opening, never under the glass end face.
    void set_liquid_pump(const double* tip_xyz, const double* top_xyz, double radius, double accel, double conveyor = 0.0, double follow = 0.0,
                         double track = 0.0, double bore_radius = 0.0);
    /// Porous (open-cell sponge) coupling of the engine liquid with one 3D FEM body, by FEM body index
    /// (load-record body_offset). Call after finalize(). Particles inside the body's tets stop colliding
    /// with its surface, relax toward the material velocity at rate `drag` (1/s) and keep their water
    /// against gravity while the tet holds <= porosity x its current volume (capillary retention);
    /// squeezing the body shrinks that capacity and the excess drains / is pressed out.
    void set_liquid_porous(int fem_body_idx, double drag, double porosity, double suction = 0.0);
    /// Damage gate of a model-1 MPM solid (before finalize): only particles this body (a knife) has touched may break.
    void set_liquid_cutter(int body_offset);
    /// Elastic particle solid (add_liquid model 1): per-particle factors on Young's modulus and on the damage stretch threshold
    /// (input particle order; either pointer may be null). Call after finalize().
    void set_liquid_particle_material(const double* young_scale, const double* damage_scale, int n);
    // cutter CPIC for a model-1 MPM solid (after finalize, before each step): M12 = 3x4 row-major world -> cutter-native affine
    // (native x: spine -> edge, y: along the blade, z: across it), mid-plane z = zm, edge x = edge[k] at y = s0 + k ds (k < K);
    // particles within `band` of the mid-plane, inside the blade and up to `lead` beyond the edge, couple only to their side's corners
    void set_liquid_cut_plane(const double* M12, double zm, double s0, double ds, const double* edge, int K, double lead, double band);
    int  get_liquid_cut_masked() const;
    /// Persistent pieces of a model-1 MPM solid (after finalize; needs LIQ_CUT_FIELDS=2): one piece id per particle (input order).
    /// Two pieces interact through the grid only where their particles are within `contact_spacings` seed spacings; ids = nullptr turns it off.
    void set_liquid_pieces(const int* ids, int n, double contact_spacings);
    /// Volumetric (tet) plasticity for one FEM body: J2 / von Mises yield on the Hencky strain with linear isotropic
    /// hardening, applied between Newton steps as a per-tet rest-shape update. Call after finalize(). yield_stress 0 = elastic.
    void   set_fem_plasticity(int fem_body_idx, double yield_stress, double hardening = 0.0);
    double mean_plastic_strain(int fem_body_idx) const;   // mean accumulated equivalent plastic strain of the body's tets
    int  count_liquid_in_porous() const;   // particles inside the porous body at the last step
    double get_liquid_porous_saturation() const;   // inside water volume / (porosity x current body volume), last step
    /// Grid-level wall boundary condition for axisymmetric containers carried by ABD bodies
    /// (gipc_liquid::LiquidContainer). Per container k: ABD body index, design frame X = Rd xbar + td
    /// (Rd row-major, 9 doubles), cavity inner-radius profile py/pr (LIQ_PROF_N = 32 slots, nprof used,
    /// py[0] = floor), free above y_top, constrained shell `band`, slip flag. Call after finalize.
    void set_liquid_containers(int n, const int* body, const double* Rd, const double* td, const int* nprof,
                               const double* py, const double* pr, const double* y_top, const double* band,
                               const int* slip, double wall_mass, int ground_bc);
    /// Number of liquid particles currently inside the pump region (diagnostic).
    int  count_liquid_in_pump() const;

    // ---- FEM vertex state ----
    void get_vertex_velocities(double* out_xyz, int count) const;
    void set_vertex_positions_gpu(const double* xyz, int count);
    void set_vertex_velocities_gpu(const double* xyz, int count);
    void get_fem_body_vertex_range(int fem_body_idx, int* out_start, int* out_count) const;

    // Teleport FEM vertices to new positions: writes _vertexes (current),
    // o_vertexes (previous-step committed), and xTilta (predictor) so that
    // the next engine.step() does NOT revert to the stale previous position.
    //
    // If ``velocities`` is non-null, it also writes velocities and extends
    // xTilta to x + v*dt + g*dt^2, preserving inertia across the handoff.
    // Pass nullptr to zero velocities (matches teleport_abd_bodies default
    // semantics).
    void teleport_fem_vertices(const double* xyz, int count,
                               const double* velocities = nullptr);

    // ---- full-state checkpoint (deterministic mid-trajectory restart) ----
    void save_checkpoint(const std::string& path);
    void load_checkpoint(const std::string& path);

    // ---- Load record tracking ----
    int  get_load_record_count() const;
    const BodyLoadRecord& get_load_record(int idx) const;

    // ---- Joint control ----
    int  get_num_revolute_joints() const;
    int  get_num_prismatic_joints() const;

    JointInfo get_revolute_joint_info(int idx) const;
    JointInfo get_prismatic_joint_info(int idx) const;

    void set_revolute_target(int idx, double angle_rad);

    /// [force-control] Set external torque (N*m) on revolute driving joint idx.
    /// Adds -tau*dtheta/dq to the driving gradient (no Hessian), independent of
    /// the PD term. For pure torque control also set_revolute_strength(idx, 0).
    void set_revolute_torque(int idx, double torque);
    void set_revolute_initial_offset(int idx, double offset_rad);
    void set_prismatic_target(int idx, double distance_m);
    void set_prismatic_force(int idx, double force);  // [force-control] external prismatic force (N)
    void set_prismatic_limit_barrier(int idx, double cl, double dir, double dhat, double kappa, int slot = 0);  // [force-control] one-sided IPC barrier; slot 0=closed end, 1=open end (hard no-overshoot both ways)
    double get_prismatic_drive_force(int idx) const;  // [force-control] PHYSICAL drive force N = K*(target-d)/dt^2
    double get_revolute_drive_torque(int idx) const;   // [force-control] PHYSICAL drive torque N*m = K*wrap(target-theta)/dt^2
    double get_prismatic_current_distance(int idx) const;  // [force-control] current opening d along axis
    void   get_vertex_contact_force_sum(int vert_offset, int vert_count, double* out3) const;  // [force-control] net IPC contact force on a body
    void   get_body_contact_force_batched(const int* offsets, const int* counts, int n_seg, double* out3) const;  // [force-control] BATCHED: rebuild contacts ONCE, sum per segment (finger/env) -> n_seg 3-vectors, ONE D2H

    /// Net IPC contact force on body A FROM body B (barrier gradient on A's
    /// vertices, restricted to pairs connecting ranges A and B). For the
    /// contact sensor's per-partner force_matrix. Call AFTER step().
    void   get_pair_contact_force(int a_off, int a_cnt, int b_off, int b_cnt, double* out3) const;

    /// "Clean export layer": decode the current body-body collision pairs into
    /// clean vertex-index 4-tuples (out_flat[4*i..], -1 padded). Returns the
    /// pair count. Pass out_flat=nullptr to just get the count. Read-only path.
    int    get_collision_pairs_clean(int* out_flat) const;

    /// [Step B] GPU-resident per-contact force export for the Newton ContactSensor.
    /// compute_contacts() fills grow-only device buffers and returns the contact
    /// count; contacts_pair_ptr()/contacts_force_ptr() return raw device pointers
    /// (int2 (bodyA,bodyB); double3 world force on bodyA, N). Call AFTER step();
    /// the buffers are valid until the next compute_contacts() call.
    int       compute_contacts(bool rebuild = false);
    uintptr_t contacts_pair_ptr() const;
    uintptr_t contacts_force_ptr() const;
    double get_stitch_max_stretch(int pair_start, int pair_count) const;  // [force-control] on-GPU max stitch stretch over a spring range (scalar; no full-vertex D2H)
    void   get_stitch_max_stretch_batched(const int* starts, const int* counts, int n_seg, double* out) const;  // [force-control] BATCHED: one block per segment (finger/env), one launch, per-segment maxes — multi-env isolated

    /// Override per-fixed-joint stiffness (kappa).  By default kappa is set
    /// at finalize as `joint_strength_ratio * (m_parent + m_child)` for ALL
    /// joints (including URDF revolute constraint points + manually added
    /// fixed joints).  When a hybrid gripper is welded to a URDF arm hand
    /// via fixed_joint, the default kappa (~8e-3) is far too weak to hold
    /// the gripper rigid against the arm — it lags 8mm+ per cm of hand
    /// motion.  Use this to set the fixed_joint kappa directly (e.g. 1e6
    /// matches Animated PD strength). idx = constraint index returned by
    /// add_fixed_joint().  Call AFTER finalize().
    void set_fixed_joint_strength(int idx, double kappa);

    /// Set per-joint driving strength multiplier.
    /// Effective stiffness = Config.revolute_driving_strength_ratio *
    /// strength * (m_parent + m_child). Default 1.0.
    /// Lower values (e.g. 0.1) make the joint "give way" under contact —
    /// useful for gripper fingers that should yield when pressing against
    /// cloth instead of crushing it thin (which triggers barrier-Kappa
    /// cascade and slows Newton). Applied starting next step().
    void set_revolute_strength(int idx, double strength);
    void set_prismatic_strength(int idx, double strength);

    /// Set the maximum revolute joint angle change per IPC step (in radians).
    /// Default 0.1 rad ≈ 5.7°.  For scenes with fine FEM softpads pinned to
    /// ABD bodies, large per-step rotation triggers FEM mesh self-intersection
    /// (the kinematic teleport of pinned vertices outpaces the elastic
    /// response of free neighbors).  Lower values (e.g. 0.01 rad ≈ 0.6°)
    /// keep softpad self-collision tame.  Applied starting next step().
    void set_max_revolute_step_per_frame(double rad);
    void set_max_prismatic_step_per_frame(double m);

    double get_revolute_target(int idx) const;
    double get_prismatic_target(int idx) const;

    void   get_revolute_current_angles(double* out, int count) const;

    /// Read each revolute joint's `initial_angle_offset` — the URDF-frame
    /// angle the joint was at when `load_urdf(initial_joint_angles=...)`
    /// applied FK at load time.  Used to convert the relative angle
    /// returned by `get_revolute_current_angles` to absolute URDF angle:
    ///   absolute_urdf = relative + initial_offset
    /// Returns 0.0 per joint when no `initial_joint_angles` was passed.
    void   get_revolute_initial_offsets(double* out, int count) const;

    std::string get_assets_dir() const;

    // ---- Per-step counters (perf debugging; cumulative since process start) ----
    // Read directly from GIPC.cu file-scope globals. Caller computes per-step delta.
    int    get_total_newton_iters() const;
    double get_total_pcg_iters() const;
    double get_total_collision_pairs() const;
    double get_max_collision_pairs() const;
    int    get_total_frames_done() const;
    uint64_t get_total_energy_tolerance_accepts() const;

    friend void extract_scene_template_from_sim_engine(const SimEngine& eng,
                                                       struct BatchedSceneTemplateHost& out);

  private:
    struct Impl;
    Impl* m_impl;
};

}  // namespace gipc

#endif  // STIFFGIPC_SIM_ENGINE_H
