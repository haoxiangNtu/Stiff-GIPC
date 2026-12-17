#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include "sim_engine.h"
#include "batched/batched_ipc.h"
#include "GIPC.cuh"
#include "mpm/liquid_system.cuh"
#include <cstring>
#include <limits>

namespace py = pybind11;
using namespace gipc;

namespace
{
// Minimal zero-dependency DLPack v0.8/v1.0 C ABI structs for PyTorch / CuPy / JAX zero-copy CUDA tensors
struct StiffDLDevice
{
    int32_t device_type;  // kDLCUDA = 2
    int32_t device_id;
};

struct StiffDLDataType
{
    uint8_t  code;   // kDLInt = 0, kDLUInt = 1, kDLFloat = 2
    uint8_t  bits;
    uint16_t lanes;
};

struct StiffDLTensor
{
    void*           data;
    StiffDLDevice   device;
    int32_t         ndim;
    StiffDLDataType dtype;
    int64_t*        shape;
    int64_t*        strides;
    uint64_t        byte_offset;
};

struct StiffDLManagedTensor
{
    StiffDLTensor dl_tensor;
    void*         manager_ctx;
    void (*deleter)(StiffDLManagedTensor* self);
};

struct DLPackOwnerCtx
{
    py::object           owner;
    std::vector<int64_t> shape;
};

void stiff_dlpack_deleter(StiffDLManagedTensor* self)
{
    if(!self) return;
    if(self->manager_ctx)
    {
        py::gil_scoped_acquire gil;
        delete static_cast<DLPackOwnerCtx*>(self->manager_ctx);
        self->manager_ctx = nullptr;
    }
    delete self;
}

void stiff_dlpack_capsule_destructor(PyObject* cap)
{
    const char* name = PyCapsule_GetName(cap);
    if(name && std::strcmp(name, "dltensor") == 0)
    {
        auto* m = static_cast<StiffDLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
        if(m && m->deleter)
            m->deleter(m);
    }
}

py::object make_cuda_dlpack_capsule(py::object                  owner,
                                    uintptr_t                   dev_ptr,
                                    int                         cuda_dev,
                                    const std::vector<int64_t>& shape,
                                    uint8_t                     dtype_code,
                                    uint8_t                     dtype_bits)
{
    auto* ctx  = new DLPackOwnerCtx{std::move(owner), shape};
    auto* m    = new StiffDLManagedTensor{};
    m->dl_tensor.data               = reinterpret_cast<void*>(dev_ptr);
    m->dl_tensor.device.device_type = 2;  // kDLCUDA
    m->dl_tensor.device.device_id   = cuda_dev;
    m->dl_tensor.ndim               = static_cast<int32_t>(ctx->shape.size());
    m->dl_tensor.dtype.code         = dtype_code;
    m->dl_tensor.dtype.bits         = dtype_bits;
    m->dl_tensor.dtype.lanes        = 1;
    m->dl_tensor.shape              = ctx->shape.data();
    m->dl_tensor.strides            = nullptr;  // compact C-contiguous
    m->dl_tensor.byte_offset        = 0;
    m->manager_ctx                  = ctx;
    m->deleter                      = &stiff_dlpack_deleter;

    PyObject* cap = PyCapsule_New(m, "dltensor", &stiff_dlpack_capsule_destructor);
    if(!cap)
    {
        stiff_dlpack_deleter(m);
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(cap);
}
}  // namespace

PYBIND11_MODULE(pystiffgipc, m)
{
    m.doc() = "StiffGIPC Python bindings - IPC-based physics simulation engine";
    m.def("_test_ccd_nan_max_speed_fail_fast",
          &stiff_test_ccd_nan_max_speed_fail_fast,
          "Internal regression hook for device-CCD NaN fail-fast.");

    // ---- SimEngineConfig ----
    py::class_<SimEngineConfig>(m, "Config")
        .def(py::init<>())
        .def_readwrite("dt",                  &SimEngineConfig::dt)
        .def_readwrite("density",             &SimEngineConfig::density)
        .def_readwrite("young_modulus",        &SimEngineConfig::young_modulus)
        .def_readwrite("poisson_rate",         &SimEngineConfig::poisson_rate)
        .def_readwrite("friction_rate",        &SimEngineConfig::friction_rate)
        .def_readwrite("gd_friction_rate",     &SimEngineConfig::gd_friction_rate)
        .def_readwrite("cloth_thickness",      &SimEngineConfig::cloth_thickness)
        .def_readwrite("cloth_young_modulus",  &SimEngineConfig::cloth_young_modulus)
        .def_readwrite("cloth_poisson_rate",   &SimEngineConfig::cloth_poisson_rate)
        .def_readwrite("use_neohookean_shell", &SimEngineConfig::use_neohookean_shell)
        .def_readwrite("bend_young_modulus",   &SimEngineConfig::bend_young_modulus)
        .def_readwrite("bend_yield_angle",     &SimEngineConfig::bend_yield_angle)
        .def_readwrite("bend_plastic_rate",    &SimEngineConfig::bend_plastic_rate)
        .def_readwrite("use_dihedral_bending", &SimEngineConfig::use_dihedral_bending)
        .def_readwrite("bend_phys_scale",      &SimEngineConfig::bend_phys_scale)
        .def_readwrite("cloth_density",        &SimEngineConfig::cloth_density)
        .def_readwrite("strain_rate",          &SimEngineConfig::strain_rate)
        .def_readwrite("soft_motion_rate",     &SimEngineConfig::soft_motion_rate)
        .def_readwrite("newton_tol",           &SimEngineConfig::newton_tol)
        .def_readwrite("newton_velocity_tol",  &SimEngineConfig::newton_velocity_tol)
        .def_readwrite("kappa_mean_mass",      &SimEngineConfig::kappa_mean_mass)
        .def_readwrite("min_kappa",            &SimEngineConfig::min_kappa)
        .def_readwrite("fixed_kappa",          &SimEngineConfig::fixed_kappa)
        .def_readwrite("per_body_kappa",       &SimEngineConfig::per_body_kappa)
        .def_readwrite("pcg_tol",              &SimEngineConfig::pcg_tol)
        .def_readwrite("relative_dhat",        &SimEngineConfig::relative_dhat)
        .def_readwrite("joint_strength_ratio",             &SimEngineConfig::joint_strength_ratio)
        .def_readwrite("revolute_driving_strength_ratio",  &SimEngineConfig::revolute_driving_strength_ratio)
        .def_readwrite("prismatic_strength_ratio",         &SimEngineConfig::prismatic_strength_ratio)
        .def_readwrite("prismatic_driving_strength_ratio", &SimEngineConfig::prismatic_driving_strength_ratio)
        .def_readwrite("max_revolute_step_per_frame",      &SimEngineConfig::max_revolute_step_per_frame)
        .def_readwrite("max_prismatic_step_per_frame",     &SimEngineConfig::max_prismatic_step_per_frame)
        .def_readwrite("collision_detection_buff_scale",   &SimEngineConfig::collision_detection_buff_scale)
        .def_readwrite("linear_system_buff_scale",         &SimEngineConfig::linear_system_buff_scale)
        .def_readwrite("triplet_internal_margin",          &SimEngineConfig::triplet_internal_margin)
        .def_readwrite("absolute_dhat",                     &SimEngineConfig::absolute_dhat)
        .def_readwrite("absolute_epsv",                     &SimEngineConfig::absolute_epsv)
        .def_readwrite("friction_anchor",                   &SimEngineConfig::friction_anchor)
        .def_readwrite("preconditioner_type",              &SimEngineConfig::preconditioner_type)
        .def_readwrite("cuda_device",                      &SimEngineConfig::cuda_device)
        .def_readwrite("semi_implicit_enabled",            &SimEngineConfig::semi_implicit_enabled)
        .def_readwrite("semi_implicit_beta_tol",           &SimEngineConfig::semi_implicit_beta_tol)
        .def_readwrite("semi_implicit_min_iter",           &SimEngineConfig::semi_implicit_min_iter)
        .def_readwrite("newton_iter_cap",                  &SimEngineConfig::newton_iter_cap)
        .def_readwrite("pcg_max_iter_ratio",               &SimEngineConfig::pcg_max_iter_ratio)
        .def_readwrite("env_newton_iter_cap",              &SimEngineConfig::env_newton_iter_cap)
        .def_readwrite("line_search_max_iter",             &SimEngineConfig::line_search_max_iter)
        .def_readwrite("energy_abs_tol",                   &SimEngineConfig::energy_abs_tol)
        .def_readwrite("energy_rel_tol",                   &SimEngineConfig::energy_rel_tol)
        .def_readwrite("skip_all_collision",               &SimEngineConfig::skip_all_collision)
        .def_readwrite("velocity_damping",                 &SimEngineConfig::velocity_damping)
        .def_readwrite("magnetic_regularization",          &SimEngineConfig::magnetic_regularization)
        .def_readwrite("magnetic_cutoff_on",               &SimEngineConfig::magnetic_cutoff_on)
        .def_readwrite("magnetic_cutoff_off",              &SimEngineConfig::magnetic_cutoff_off)
        .def_readwrite("gravity",                          &SimEngineConfig::gravity)
        .def_readwrite("ground_normal",                    &SimEngineConfig::ground_normal)
        .def_readwrite("ground_offset",                    &SimEngineConfig::ground_offset)
        .def_readwrite("assets_dir",                       &SimEngineConfig::assets_dir)
        .def("__repr__", [](const SimEngineConfig& c) {
            return "<pystiffgipc.Config dt=" + std::to_string(c.dt)
                   + " density=" + std::to_string(c.density) + ">";
        });

    // ---- JointInfo ----
    py::class_<JointInfo>(m, "JointInfo")
        .def_readonly("name",           &JointInfo::name)
        .def_readonly("lower_limit",    &JointInfo::lower_limit)
        .def_readonly("upper_limit",    &JointInfo::upper_limit)
        .def_readonly("target",         &JointInfo::target)
        .def_readonly("strength_ratio", &JointInfo::strength_ratio)
        .def_readonly("is_prismatic",   &JointInfo::is_prismatic)
        .def("__repr__", [](const JointInfo& j) {
            return "<JointInfo '" + j.name + "' ["
                   + std::to_string(j.lower_limit) + ", "
                   + std::to_string(j.upper_limit) + "]>";
        });

    // ---- BodyLoadRecord ----
    py::class_<BodyLoadRecord>(m, "BodyLoadRecord")
        .def_readonly("body_type",     &BodyLoadRecord::body_type)
        .def_readonly("body_offset",   &BodyLoadRecord::body_offset)
        .def_readonly("vertex_offset", &BodyLoadRecord::vertex_offset)
        .def_readonly("vertex_count",  &BodyLoadRecord::vertex_count)
        .def_readonly("asset_id",      &BodyLoadRecord::asset_id)
        .def_readonly("instance_id",   &BodyLoadRecord::instance_id)
        .def_readonly("label",         &BodyLoadRecord::label)
        .def("__repr__", [](const BodyLoadRecord& r) {
            return "<BodyLoadRecord type=" + std::to_string(r.body_type)
                   + " body_off=" + std::to_string(r.body_offset)
                   + " vert_off=" + std::to_string(r.vertex_offset)
                   + " vert_cnt=" + std::to_string(r.vertex_count)
                   + " asset=" + std::to_string(r.asset_id)
                   + " inst=" + std::to_string(r.instance_id) + ">";
        });

    // ---- MeshAsset ----
    py::class_<MeshAsset>(m, "MeshAsset")
        .def_readonly("asset_id",       &MeshAsset::asset_id)
        .def_readonly("num_verts",      &MeshAsset::num_verts)
        .def_readonly("num_faces",      &MeshAsset::num_faces)
        .def_readonly("verts_per_face", &MeshAsset::verts_per_face)
        .def_readonly("dimensions",     &MeshAsset::dimensions)
        .def_readonly("body_type",      &MeshAsset::body_type)
        .def_readonly("young_modulus",  &MeshAsset::young_modulus)
        .def_readonly("boundary_type",  &MeshAsset::boundary_type)
        .def("get_rest_vertices", [](const MeshAsset& a) {
            return py::array_t<double>({a.num_verts, 3},
                                       a.rest_vertices.data());
        })
        .def("get_faces", [](const MeshAsset& a) {
            return py::array_t<int>({a.num_faces, a.verts_per_face},
                                    a.faces.data());
        })
        .def("__repr__", [](const MeshAsset& a) {
            return "<MeshAsset id=" + std::to_string(a.asset_id)
                   + " verts=" + std::to_string(a.num_verts)
                   + " faces=" + std::to_string(a.num_faces) + ">";
        });

    // ---- InstancedLoadResult ----
    py::class_<InstancedLoadResult>(m, "InstancedLoadResult")
        .def_readonly("body_offsets",   &InstancedLoadResult::body_offsets)
        .def_readonly("vertex_offsets", &InstancedLoadResult::vertex_offsets)
        .def_readonly("vertex_counts",  &InstancedLoadResult::vertex_counts)
        .def_readonly("asset_id",       &InstancedLoadResult::asset_id)
        .def("__repr__", [](const InstancedLoadResult& r) {
            return "<InstancedLoadResult asset=" + std::to_string(r.asset_id)
                   + " N=" + std::to_string(r.body_offsets.size()) + ">";
        });

    // ---- SimEngine ----
    py::class_<SimEngine>(m, "SimEngine")
        .def(py::init<>())

        .def("set_config", &SimEngine::set_config, py::arg("config"))
        .def("config", &SimEngine::config, py::return_value_policy::reference_internal)

        .def("init_cuda", &SimEngine::init_cuda)

        .def("load_urdf", &SimEngine::load_urdf,
             py::arg("urdf_path"),
             py::arg("global_transform"),
             py::arg("root_fixed")              = true,
             py::arg("revolute_as_motor")        = false,
             py::arg("default_young")            = 1e7,
             py::arg("initial_joint_angles")     = std::map<std::string, double>{})

        .def("add_ground", &SimEngine::add_ground, py::arg("height") = 0.0)

        .def("load_mesh", &SimEngine::load_mesh,
             py::arg("mesh_path"),
             py::arg("dimensions"),
             py::arg("body_type"),
             py::arg("transform"),
             py::arg("young_modulus"),
             py::arg("boundary_type") = 0)

        // [liquid] MPM Lite water inside the IPC solve
        .def("add_liquid", [](SimEngine& e,
                py::array_t<double, py::array::c_style | py::array::forcecast> xyz,
                double dx, const Eigen::Vector3d& domain_lo, const Eigen::Vector3d& domain_hi,
                double rho, double kappa, double particle_volume, int node_pool,
                double mass_floor, bool apic, double push_apart, int j_mode, double ground_mu, double stick_h, double apic_ratio,
                int model, double young, double poisson, double plastic_stretch, double plastic_compress, double plastic_yield, double plastic_damage,
                double plastic_damage_residual, double mu, double plastic_damage_strain) {
            auto buf = xyz.request();
            if(buf.ndim != 2 || buf.shape[1] != 3)
                throw py::value_error("add_liquid: xyz must have shape (n, 3)");
            if(buf.shape[0] <= 0 || buf.shape[0] > std::numeric_limits<int>::max() / 27)
                throw py::value_error("add_liquid: particle count is empty or exceeds 32-bit stencil capacity");
            LiquidSpec sp;
            sp.dx = dx; sp.domain_lo = domain_lo; sp.domain_hi = domain_hi;
            sp.rho = rho; sp.kappa = kappa; sp.particle_volume = particle_volume;
            sp.node_pool = node_pool; sp.mass_floor = mass_floor; sp.apic = apic; sp.apic_ratio = apic_ratio;
            sp.push_apart = push_apart; sp.j_mode = j_mode; sp.ground_mu = ground_mu; sp.stick_h = stick_h;
            sp.model = model; sp.young = young; sp.poisson = poisson;
            sp.plastic_stretch = plastic_stretch; sp.plastic_compress = plastic_compress; sp.plastic_yield = plastic_yield; sp.plastic_damage = plastic_damage;
            sp.plastic_damage_residual = plastic_damage_residual; sp.mu = mu; sp.plastic_damage_strain = plastic_damage_strain;
            e.add_liquid(static_cast<const double*>(buf.ptr), static_cast<int>(buf.shape[0]), sp);
        }, py::arg("xyz"), py::arg("dx"), py::arg("domain_lo"), py::arg("domain_hi"),
           py::arg("rho") = 1000.0, py::arg("kappa") = 1e5, py::arg("particle_volume") = 0.0,
           py::arg("node_pool") = 0, py::arg("mass_floor") = 0.05, py::arg("apic") = true,
           py::arg("push_apart") = 0.9, py::arg("j_mode") = 3, py::arg("ground_mu") = 0.3, py::arg("stick_h") = 0.0, py::arg("apic_ratio") = 1.0,
           py::arg("model") = 0, py::arg("young") = 1e5, py::arg("poisson") = 0.3,
           py::arg("plastic_stretch") = 0.0, py::arg("plastic_compress") = 0.0, py::arg("plastic_yield") = 0.0, py::arg("plastic_damage") = 0.0,
           py::arg("plastic_damage_residual") = 0.1, py::arg("mu") = 0.0, py::arg("plastic_damage_strain") = 0.0)
        .def("get_liquid_particle_count", &SimEngine::get_liquid_particle_count)
        .def("get_liquid_particles", [](const SimEngine& e) {
            int n = e.get_liquid_particle_count();
            auto arr = py::array_t<double>({n, 3});
            if(n > 0) e.get_liquid_particles(arr.mutable_data());
            return arr;
        })
        .def("get_liquid_velocities", [](const SimEngine& e) {
            int n = e.get_liquid_particle_count();
            auto arr = py::array_t<double>({n, 3});
            if(n > 0) e.get_liquid_velocities(arr.mutable_data());
            return arr;
        })
        .def("get_liquid_damage", [](const SimEngine& e) {
            int n = e.get_liquid_particle_count();
            auto arr = py::array_t<int>({n});
            if(n > 0) e.get_liquid_damage(arr.mutable_data());
            return arr;
        })
        .def("get_liquid_plastic_strain", [](const SimEngine& e) {
            int n = e.get_liquid_particle_count();
            auto arr = py::array_t<double>({n});
            if(n > 0) e.get_liquid_plastic_strain(arr.mutable_data());
            return arr;
        })
        .def("get_liquid_J", [](const SimEngine& e) {
            int n = e.get_liquid_particle_count();
            auto arr = py::array_t<double>({n});
            if(n > 0) e.get_liquid_J(arr.mutable_data());
            return arr;
        })
        .def("set_liquid_J", [](SimEngine& e, py::array_t<double, py::array::c_style | py::array::forcecast> J) {
            const int n = e.get_liquid_particle_count();
            if(J.ndim() != 1 || J.shape(0) != n) throw py::value_error("set_liquid_J: expected a 1-D array of the liquid particle count");
            for(int p = 0; p < n; ++p) if(!(J.data()[p] > 0.0) || !std::isfinite(J.data()[p])) throw py::value_error("set_liquid_J: J must be finite and positive");
            e.set_liquid_J(J.data());
        }, py::arg("J"))
        .def("set_liquid_containers", [](SimEngine& e, py::array_t<int, py::array::c_style | py::array::forcecast> body,
                                          py::array_t<double, py::array::c_style | py::array::forcecast> Rd,
                                          py::array_t<double, py::array::c_style | py::array::forcecast> td,
                                          py::array_t<int, py::array::c_style | py::array::forcecast> nprof,
                                          py::array_t<double, py::array::c_style | py::array::forcecast> py_,
                                          py::array_t<double, py::array::c_style | py::array::forcecast> pr,
                                          py::array_t<double, py::array::c_style | py::array::forcecast> ytop,
                                          py::array_t<double, py::array::c_style | py::array::forcecast> band,
                                          py::array_t<int, py::array::c_style | py::array::forcecast> slip, double wall_mass, int ground_bc) {
            if(body.size() > LIQ_MAX_CONT)
                throw py::value_error("set_liquid_containers: too many containers");
            int n = (int)body.size();
            if(Rd.size() != 9 * n || td.size() != 3 * n || nprof.size() != n || py_.size() != 32 * n || pr.size() != 32 * n
               || ytop.size() != n || band.size() != n || slip.size() != n)
                throw std::runtime_error("set_liquid_containers: array sizes (Rd 9n, td 3n, py/pr 32n, others n)");
            e.set_liquid_containers(n, body.data(), Rd.data(), td.data(), nprof.data(), py_.data(), pr.data(), ytop.data(), band.data(), slip.data(),
                                    wall_mass, ground_bc);
        }, py::arg("body"), py::arg("Rd"), py::arg("td"), py::arg("nprof"), py::arg("py"), py::arg("pr"), py::arg("y_top"), py::arg("band"),
           py::arg("slip"), py::arg("wall_mass") = 1e3, py::arg("ground_bc") = 1)
        .def("set_liquid_pump", [](SimEngine& e, const Eigen::Vector3d& tip, const Eigen::Vector3d& top, double radius, double accel, double conveyor, double follow, double track, double bore_radius) {
            e.set_liquid_pump(tip.data(), top.data(), radius, accel, conveyor, follow, track, bore_radius);
        }, py::arg("tip"), py::arg("top"), py::arg("radius"), py::arg("accel"), py::arg("conveyor") = 0.0, py::arg("follow") = 0.0, py::arg("track") = 0.0,
           py::arg("bore_radius") = 0.0)
        .def("count_liquid_in_pump", &SimEngine::count_liquid_in_pump)
        .def("set_fem_plasticity", &SimEngine::set_fem_plasticity, py::arg("fem_body_idx"), py::arg("yield_stress"), py::arg("hardening") = 0.0,
             "Volumetric plasticity for one FEM body (Hencky J2 + linear hardening, rest-shape update between steps). After finalize().")
        .def("mean_plastic_strain", &SimEngine::mean_plastic_strain, py::arg("fem_body_idx"))
        .def("set_liquid_porous", &SimEngine::set_liquid_porous, py::arg("fem_body_idx"), py::arg("drag"), py::arg("porosity"), py::arg("suction") = 0.0)
        .def("set_liquid_cutter", &SimEngine::set_liquid_cutter, py::arg("body_offset"))
        .def("set_liquid_particle_material", [](SimEngine& e, py::object young_scale, py::object damage_scale) {
            using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
            Arr ys, ds;
            if(!young_scale.is_none()) ys = Arr::ensure(young_scale);
            if(!damage_scale.is_none()) ds = Arr::ensure(damage_scale);
            const bool hy = !young_scale.is_none(), hd = !damage_scale.is_none();
            if(!hy && !hd) return;
            if(hy && hd && ys.size() != ds.size()) throw std::runtime_error("set_liquid_particle_material: arrays differ in length");
            e.set_liquid_particle_material(hy ? ys.data() : nullptr, hd ? ds.data() : nullptr, (int)(hy ? ys.size() : ds.size()));
        }, py::arg("young_scale"), py::arg("damage_scale") = py::none(),
           "Elastic particle solid: per-particle factors on Young's modulus and on the damage stretch threshold (after finalize).")
        .def("set_liquid_cut_plane", [](SimEngine& e, py::array_t<double, py::array::c_style | py::array::forcecast> M, double zm, double s0, double ds,
                                        py::array_t<double, py::array::c_style | py::array::forcecast> edge, double lead, double band) {
            if(M.size() != 12) throw py::value_error("set_liquid_cut_plane: world_to_native must be 3x4 (or 12 values)");
            if(edge.size() < 2) throw py::value_error("set_liquid_cut_plane: need at least 2 edge samples");
            e.set_liquid_cut_plane(M.data(), zm, s0, ds, edge.data(), (int)edge.size(), lead, band);
        }, py::arg("world_to_native"), py::arg("zm"), py::arg("s0"), py::arg("ds"), py::arg("edge"), py::arg("lead"), py::arg("band"))
        .def("get_liquid_cut_masked", &SimEngine::get_liquid_cut_masked)
        .def("set_liquid_pieces", [](SimEngine& e, py::object ids, double contact_spacings) {
            if(ids.is_none()) { e.set_liquid_pieces(nullptr, 0, contact_spacings); return; }
            auto a = ids.cast<py::array_t<int, py::array::c_style | py::array::forcecast>>();
            e.set_liquid_pieces(a.data(), (int)a.size(), contact_spacings);
        }, py::arg("ids"), py::arg("contact_spacings") = 1.0,
           "Persistent pieces of a model-1 MPM solid: one piece id per particle; pieces interact through the grid only where their particles touch.")
        .def("count_liquid_in_porous", &SimEngine::count_liquid_in_porous)
        .def("get_liquid_porous_saturation", &SimEngine::get_liquid_porous_saturation)
        .def("set_liquid_visc", &SimEngine::set_liquid_visc, py::arg("mu"))
        .def("get_liquid_stats", [](const SimEngine& e) {
            int out[19];
            e.get_liquid_stats(out);
            py::dict d;
            d["active_cells"] = out[0]; d["active_nodes"] = out[1]; d["node_pool"] = out[2];
            d["node_slot_base"] = out[3]; d["particle_slot_base"] = out[4];
            d["node_body_id"] = out[5]; d["particle_body_id"] = out[6];
            // last-step clamp / fallback events (traceability): a physics test must report these, not hide them
            d["fb_cell_J_clamp"] = out[7]; d["fb_reanchor_J_clamp"] = out[8]; d["fb_fill_J_clamp"] = out[9];
            d["fb_nonfinite_J"] = out[10]; d["fb_particle_J_clamp"] = out[11]; d["fb_push_domain_clamp"] = out[12];
            d["fb_reinit_J_clamp"] = out[13]; d["fb_g2p_domain_clamp"] = out[14];
            d["fb_cpic_nowall"] = out[15]; d["fb_cpic_isolated"] = out[16]; d["fb_vox_corner_inactive"] = out[17];
            return d;
        })
        .def("load_mesh_from_data", [](SimEngine& e,
                py::array_t<double, py::array::c_style | py::array::forcecast> vertices,
                py::array_t<int, py::array::c_style | py::array::forcecast> faces,
                int verts_per_face, int dimensions, int body_type,
                const Eigen::Matrix4d& transform, double young_modulus, int boundary_type) {
            auto vbuf = vertices.request();
            auto fbuf = faces.request();
            int num_verts = static_cast<int>(vbuf.shape[0]);
            int num_faces = static_cast<int>(fbuf.shape[0]);
            e.load_mesh_from_data(
                static_cast<const double*>(vbuf.ptr), num_verts,
                static_cast<const int*>(fbuf.ptr), num_faces, verts_per_face,
                dimensions, body_type, transform, young_modulus, boundary_type);
        },  py::arg("vertices"), py::arg("faces"),
            py::arg("verts_per_face"), py::arg("dimensions"),
            py::arg("body_type"), py::arg("transform"),
            py::arg("young_modulus"), py::arg("boundary_type") = 0)

        .def("load_mesh_instanced", [](SimEngine& e,
                py::array_t<double, py::array::c_style | py::array::forcecast> vertices,
                py::array_t<int, py::array::c_style | py::array::forcecast> faces,
                int verts_per_face, int dimensions, int body_type,
                py::list py_transforms,
                double young_modulus, int boundary_type) {
            auto vbuf = vertices.request();
            auto fbuf = faces.request();
            int num_verts = static_cast<int>(vbuf.shape[0]);
            int num_faces = static_cast<int>(fbuf.shape[0]);
            std::vector<Eigen::Matrix4d> transforms;
            transforms.reserve(py_transforms.size());
            for(auto& item : py_transforms) {
                auto arr = item.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                auto tbuf = arr.request();
                if(tbuf.ndim != 2 || tbuf.shape[0] != 4 || tbuf.shape[1] != 4)
                    throw std::runtime_error("Each transform must be (4,4) float64");
                Eigen::Matrix4d mat;
                std::memcpy(mat.data(), tbuf.ptr, 16 * sizeof(double));
                transforms.push_back(mat.transpose());
            }
            return e.load_mesh_instanced(
                static_cast<const double*>(vbuf.ptr), num_verts,
                static_cast<const int*>(fbuf.ptr), num_faces,
                verts_per_face, dimensions, body_type,
                transforms, young_modulus, boundary_type);
        },  py::arg("vertices"), py::arg("faces"),
            py::arg("verts_per_face"), py::arg("dimensions"),
            py::arg("body_type"), py::arg("transforms"),
            py::arg("young_modulus"), py::arg("boundary_type") = 0)

        .def("get_mesh_asset_count", &SimEngine::get_mesh_asset_count)
        .def("get_mesh_asset", &SimEngine::get_mesh_asset, py::arg("asset_id"),
             py::return_value_policy::reference_internal)

        .def("set_body_self_collision", &SimEngine::set_body_self_collision, py::arg("body"), py::arg("enabled"),
             "FEM self-collision of one body (load-record index) on/off; call before finalize(). Contact with other bodies is unaffected.")
        .def("add_collision_exclusion", &SimEngine::add_collision_exclusion,
             py::arg("body_a"), py::arg("body_b"))
        .def("set_body_groups", &SimEngine::set_body_groups,
             py::arg("groups"),
             "One dense [0,N) group id per collision body (N<=256). "
             "Wildcard -1 is merged-only; isolated/strict require all bodies grouped.")
        .def("set_vertex_env_ids", &SimEngine::set_vertex_env_ids,
             py::arg("env_ids"))
        .def("set_env_offsets", &SimEngine::set_env_offsets,
             py::arg("per_group_xyz"),
             "[multi-env] per-group world offset (flat xyz, 3 per group). Engine expands "
             "per-vertex; BVH separates envs while narrow-phase stays local (deterministic). "
             "Call after finalize(); keep up-axis component 0.")
        .def("add_ground_collision_skip", &SimEngine::add_ground_collision_skip,
             py::arg("body_id"))
        .def("add_stitch_spring",
             [](SimEngine& e, int fem_v, int abd_v, int abd_body,
                std::array<double, 3> rest_off) {
                 Eigen::Vector3d ro(rest_off[0], rest_off[1], rest_off[2]);
                 e.add_stitch_spring(fem_v, abd_v, abd_body, ro);
             },
             py::arg("fem_vertex_id"), py::arg("abd_anchor_vertex_id"),
             py::arg("abd_body_id"),
             py::arg("rest_offset_world") = std::array<double, 3>{0.0, 0.0, 0.0})
        .def("set_per_tet_young_for_body",
             [](SimEngine& e, int body_offset, py::array_t<double> per_tet_young) {
                 auto b = per_tet_young.request();
                 const double* p = static_cast<const double*>(b.ptr);
                 std::vector<double> vec(p, p + b.size);
                 e.set_per_tet_young_for_body(body_offset, vec);
             },
             py::arg("body_offset"), py::arg("per_tet_young"),
             "Override per-tet Young's modulus for one FEM body. Must call "
             "BEFORE finalize(). Array length must equal the body's tet count "
             "(tets all of whose 4 vertices lie in the body's vertex range).")
        .def("add_fem_pin_to_abd",
             [](SimEngine& e, int fem_v, int abd_anchor_v, int abd_body_id,
                std::array<double, 3> rest_off) {
                 Eigen::Vector3d ro(rest_off[0], rest_off[1], rest_off[2]);
                 e.add_fem_pin_to_abd(fem_v, abd_anchor_v, abd_body_id, ro);
             },
             py::arg("fem_vertex_id"), py::arg("abd_anchor_vertex_id"),
             py::arg("abd_body_id"),
             py::arg("rest_offset_world") = std::array<double, 3>{0.0, 0.0, 0.0},
             "[M1 substitution method] Hard kinematic constraint: FEM vertex's "
             "world position is forced to q.t + R(q) * fem_local_pos each step "
             "(after ABD step_forward, before line-search energy eval). "
             "Implementation: vertex's BoundaryType set to Fixed and mass=1e30, "
             "so PCG gives Δx≈0; this kernel then writes the ABD-derived "
             "position. ABD body doesn't feel reaction force from the pin "
             "(in M1 — M2 will add the cross-term Hessian for proper "
             "force feedback).")

        .def("add_fem_pins_with_local_pos",
             [](SimEngine& e,
                py::array_t<int, py::array::c_style | py::array::forcecast> fem_ids,
                py::array_t<int, py::array::c_style | py::array::forcecast> body_ids,
                py::array_t<double, py::array::c_style | py::array::forcecast> local_pos)
             {
                 auto fi = fem_ids.unchecked<1>();
                 auto bi = body_ids.unchecked<1>();
                 auto lp = local_pos.unchecked<2>();
                 const int n = static_cast<int>(fi.shape(0));
                 if(bi.shape(0) != n || lp.shape(0) != n || lp.shape(1) != 3)
                 {
                     throw std::invalid_argument(
                         "add_fem_pins_with_local_pos: array shapes must be "
                         "(n,), (n,), (n,3)");
                 }
                 std::vector<int> fv(n), bv(n);
                 std::vector<Eigen::Vector3d> lv(n);
                 for(int i = 0; i < n; ++i)
                 {
                     fv[i] = fi(i);
                     bv[i] = bi(i);
                     lv[i] = Eigen::Vector3d(lp(i, 0), lp(i, 1), lp(i, 2));
                 }
                 e.add_fem_pins_with_local_pos(fv, bv, lv);
             },
             py::arg("fem_vertex_ids"), py::arg("abd_body_ids"),
             py::arg("abd_local_positions"),
             "[Hybrid mesh] Bulk-add FEM pins with explicit local positions in "
             "the ABD body's rest frame.  Use this with the .npz output from "
             "tools/build_hybrid_mesh.py — feed in vertex_abd_body_id (filtered "
             "to >=0) and vertex_local_pos (matching rows).  fem_vertex_ids "
             "must be GLOBAL vertex indices (= local_idx + body_offset for the "
             "FEM body).")

        .def("set_abd_body_face_orient", &SimEngine::set_abd_body_face_orient,
             py::arg("body_id"), py::arg("orient"))
        .def("get_abd_body_face_orient", &SimEngine::get_abd_body_face_orient,
             py::arg("body_id"))
        .def("get_abd_surface_body_vertices", [](const SimEngine& e, int body_id) {
            auto flat = e.get_abd_surface_body_vertices(body_id);
            int n = static_cast<int>(flat.size() / 3);
            auto arr = py::array_t<double>({n, 3});
            std::memcpy(arr.mutable_data(), flat.data(), flat.size() * sizeof(double));
            return arr;
        }, py::arg("body_id"))
        .def("get_abd_surface_body_triangles", [](const SimEngine& e, int body_id) {
            auto flat = e.get_abd_surface_body_triangles(body_id);
            int n = static_cast<int>(flat.size() / 3);
            auto arr = py::array_t<int>({n, 3});
            std::memcpy(arr.mutable_data(), flat.data(), flat.size() * sizeof(int));
            return arr;
        }, py::arg("body_id"))

        .def("add_fixed_joint", [](SimEngine& self, int parent, int child,
                                   py::array_t<double> anchor,
                                   py::array_t<double> normal,
                                   py::array_t<double> bitangent) {
            auto a = anchor.unchecked<1>();
            auto n = normal.unchecked<1>();
            auto b = bitangent.unchecked<1>();
            return self.add_fixed_joint(parent, child,
                Eigen::Vector3d(a(0), a(1), a(2)),
                Eigen::Vector3d(n(0), n(1), n(2)),
                Eigen::Vector3d(b(0), b(1), b(2)));
        }, py::arg("parent_body"), py::arg("child_body"),
           py::arg("world_anchor"), py::arg("world_normal"), py::arg("world_bitangent"))

        .def("add_revolute_joint", [](SimEngine& self, int parent, int child,
                                      py::array_t<double> axis,
                                      py::array_t<double> pos,
                                      double lower, double upper,
                                      double init_angle,
                                      const std::string& name,
                                      bool passive) {
            auto ax = axis.unchecked<1>();
            auto p  = pos.unchecked<1>();
            return self.add_revolute_joint(parent, child,
                Eigen::Vector3d(ax(0), ax(1), ax(2)),
                Eigen::Vector3d(p(0), p(1), p(2)),
                lower, upper, init_angle, name, passive);
        }, py::arg("parent_body"), py::arg("child_body"),
           py::arg("world_axis"), py::arg("joint_pos"),
           py::arg("lower_limit"), py::arg("upper_limit"),
           py::arg("initial_angle") = 0.0, py::arg("name") = "",
           py::arg("passive") = false)

        .def("add_prismatic_joint", [](SimEngine& self, int parent, int child,
                                       py::array_t<double> center,
                                       py::array_t<double> axis,
                                       double lower, double upper,
                                       const std::string& name,
                                       bool passive) {
            auto c  = center.unchecked<1>();
            auto ax = axis.unchecked<1>();
            return self.add_prismatic_joint(parent, child,
                Eigen::Vector3d(c(0), c(1), c(2)),
                Eigen::Vector3d(ax(0), ax(1), ax(2)),
                lower, upper, name, passive);
        }, py::arg("parent_body"), py::arg("child_body"),
           py::arg("world_center"), py::arg("world_axis"),
           py::arg("lower_limit"), py::arg("upper_limit"),
           py::arg("name") = "", py::arg("passive") = false)

        .def("set_vertex_boundary", &SimEngine::set_vertex_boundary,
             py::arg("vertex_index"), py::arg("boundary_type"))

        .def("get_abd_body_count",    &SimEngine::get_abd_body_count)
        .def("get_fem_body_count",    &SimEngine::get_fem_body_count)
        .def("get_vertex_count_host", &SimEngine::get_vertex_count_host)
        .def("get_vertices_host", [](const SimEngine& e) {
            int n = e.get_vertex_count_host();
            auto arr = py::array_t<double>({n, 3});
            if(n > 0) e.get_vertex_positions_host(arr.mutable_data(), n);
            return arr;
        })

        .def("get_vertex_position_host", [](const SimEngine& e, int idx) {
            double xyz[3];
            e.get_vertex_position_host(idx, xyz);
            return py::make_tuple(xyz[0], xyz[1], xyz[2]);
        }, py::arg("idx"))

        .def("finalize", &SimEngine::finalize)

        .def("set_log_level", &SimEngine::set_log_level, py::arg("level"),
             "Per-frame solver log verbosity: 0 = silent, >=1 = verbose (default).")
        .def("reset", &SimEngine::reset,
             "Tear down the whole world (bodies, constraints, GPU buffers), keep "
             "Config. Re-run load_*()+finalize() after.")

        .def("step", &SimEngine::step,
             py::call_guard<py::gil_scoped_release>())

        .def("get_assets_dir", &SimEngine::get_assets_dir)

        .def("set_liquid_pump_chamber", [](SimEngine& e, const Eigen::Vector3d& tip, const Eigen::Vector3d& top, double radius, double V_cav, double p0, double bore_radius) {
            e.set_liquid_pump_chamber(tip.data(), top.data(), radius, V_cav, p0, bore_radius);
        }, py::arg("tip"), py::arg("top"), py::arg("radius"), py::arg("V_cav"), py::arg("p0") = 101325.0, py::arg("bore_radius") = 0.0,
            "Chamber-pressure dropper pump: the liquid column in the bore (tip->top, radius) is driven by the air pressure of a "
            "chamber of volume V_cav (m^3, bulb cavity + bore; prescribed or measured from the bulb mesh) minus the column volume; "
            "isothermal gas, implicit 1-DOF axial update, unsealed tip resets the reference volume. Replaces the kinematic pump.")
        .def("get_liquid_pump_state", [](const SimEngine& e) {
            double o[6]; e.get_liquid_pump_state(o);
            py::dict d; d["V_air"] = o[0]; d["p_gauge"] = o[1]; d["V_liq"] = o[2]; d["n_column"] = o[3]; d["V0"] = o[4]; d["sealed"] = o[5] > 0.5;
            return d;
        })
        .def("get_liquid_ghost_reaction", [](SimEngine& e) {
            auto arr = py::array_t<double>({3}); e.get_liquid_ghost_reaction(arr.mutable_data()); return arr;
        },
            "CPIC (LIQ_CPIC=1): total voxel-pressure force (N) the liquid exerts on the fixed ghost nodes inside the walls -- the part of "
            "the liquid load absorbed by the ghost constraint rather than transmitted to the solid. Zero without CPIC.")
        .def("get_liquid_wall_forces", [](SimEngine& e) {
                int n = e.get_vertex_count();
                auto arr = py::array_t<double>({n, 3});
                e.get_liquid_wall_forces(arr.mutable_data(), n);
                return arr;
            },
            "Liquid -> solid reaction of the wall field constraint (WFC) per vertex in NEWTONS (= -gradient/dt^2 at the last "
            "Newton assembly of the step); zero on liquid slots and when WFC is off. Add to get_vertex_contact_forces "
            "(particle barrier) for the total liquid load on a body.")

        .def("get_vertex_contact_forces", [](SimEngine& e, bool include_ground,
                                             int components) {
                int n = e.get_vertex_count();
                auto arr = py::array_t<double>({n, 3});
                int nw = e.get_vertex_contact_forces(arr.mutable_data(), n,
                                                     include_ground, components);
                (void)nw;
                return arr;
            }, py::arg("include_ground") = true, py::arg("components") = 0,
            "[contact-force distribution] Per-vertex physical contact FORCES "
            "(N,3) in NEWTONS (= -gradient/dt^2). components: 0 = normal only "
            "(body-body barrier, + ground barrier when include_ground) — "
            "historic behavior; 1 = friction_lagged only (the friction-"
            "potential gradient the solver ACTUALLY used this step: positions "
            "current, lambda/tangent basis lagged one step); 2 = total. NOTE: "
            "units differ from the legacy batched API (raw gradients). "
            "Rebuilds normal contacts once when requested; the lagged-friction "
            "path is read-only on the solver's frozen friction set.")
        .def("reset_transient_contact_state", &SimEngine::reset_transient_contact_state,
             "[episode reset] Zero current/lagged contact-pair mirrors and the friction "
             "snapshot so the first solve after a teleport reset does not apply the "
             "previous episode's lagged friction. Call after teleporting between episodes.")
        .def("get_vertex_metis_to_input", [](const SimEngine& e) {
                int n = e.get_vertex_count();
                auto arr = py::array_t<int>(n);
                e.get_vertex_metis_to_input(arr.mutable_data(), n);
                return arr;
            },
            "[gpu-direct] out[engine_idx] = input_idx for the RAW device vertex "
            "buffer returned by get_vertices_device_ptr(). The host getters "
            "already unscramble this; zero-copy GPU consumers must not. Identity "
            "when no MAS reorder was applied.")
        .def("get_fem_von_mises_stress", [](SimEngine& e) {
                int n = e.get_vertex_count();
                auto arr = py::array_t<double>(n);
                e.get_fem_von_mises_stress(arr.mutable_data(), n);
                return arr;
            },
            "[FEM stress] Per-vertex von Mises stress (Pa): per-tet Neo-Hookean "
            "Cauchy -> von Mises -> max over incident tets. Non-tet vertices "
            "(cloth/ABD) are 0.")
        .def("get_total_newton_iters", &SimEngine::get_total_newton_iters)
        .def("get_per_env_newton_iters", &SimEngine::get_per_env_newton_iters,
             "[per-env] Newton iter at which each env froze last solve (-1 = ran "
             "to loop end / absent). 256 slots. Host per-env path only.")
        .def("get_per_env_status", &SimEngine::get_per_env_status,
             "[per-env] Status of the last solve per env: 0 active/absent, "
             "1 converged, 2 timeout (env_newton_iter_cap), 3 diverged. 256 slots.")
        .def("get_total_pcg_iters", &SimEngine::get_total_pcg_iters)
        .def("get_total_collision_pairs", &SimEngine::get_total_collision_pairs)
        .def("get_max_collision_pairs", &SimEngine::get_max_collision_pairs)
        .def("get_total_frames_done", &SimEngine::get_total_frames_done)
        .def("get_total_energy_tolerance_accepts",
             &SimEngine::get_total_energy_tolerance_accepts,
             "Number of final line-search decisions accepted only by the optional "
             "energy tolerance since engine creation/reset.")


        // Vertex positions as numpy array (N, 3) float64
        .def("get_vertices", [](const SimEngine& e) {
            int n = e.get_vertex_count();
            auto arr = py::array_t<double>({n, 3});
            e.get_vertex_positions(arr.mutable_data(), n);
            return arr;
        })

        // [decouple] per-vertex env/group id aligned to get_vertices() order. -1 = ungrouped.
        // verts[groups==g] extracts env g's vertices regardless of the engine's type-grouped layout.
        .def("get_point_groups", [](const SimEngine& e) {
            int n = e.get_vertex_count();
            auto arr = py::array_t<int>(n);
            e.get_point_groups(arr.mutable_data(), n);
            return arr;
        })

        // Vertex velocities as numpy array (N, 3) float64
        .def("get_vertex_velocities", [](const SimEngine& e) {
            int n = e.get_vertex_count();
            auto arr = py::array_t<double>({n, 3});
            if(n > 0) e.get_vertex_velocities(arr.mutable_data(), n);
            return arr;
        })

        // Set vertex positions on GPU from (N, 3) float64
        .def("set_vertex_positions_gpu", [](SimEngine& e,
                py::array_t<double, py::array::c_style | py::array::forcecast> positions) {
            auto buf = positions.request();
            e.set_vertex_positions_gpu(static_cast<const double*>(buf.ptr),
                                       static_cast<int>(buf.shape[0]));
        }, py::arg("positions"))

        // Set vertex velocities on GPU from (N, 3) float64
        .def("set_vertex_velocities_gpu", [](SimEngine& e,
                py::array_t<double, py::array::c_style | py::array::forcecast> velocities) {
            auto buf = velocities.request();
            e.set_vertex_velocities_gpu(static_cast<const double*>(buf.ptr),
                                         static_cast<int>(buf.shape[0]));
        }, py::arg("velocities"))

        // Teleport FEM vertices: writes _vertexes, o_vertexes, xTilta and
        // (optionally) velocities. See sim_engine.h for rationale.
        // Full-state checkpoint: deterministic mid-trajectory restart (FEM+ABD+Kappa state).
        .def("save_checkpoint", [](SimEngine& e, const std::string& path) { e.save_checkpoint(path); }, py::arg("path"))
        .def("load_checkpoint", [](SimEngine& e, const std::string& path) { e.load_checkpoint(path); }, py::arg("path"))

        .def("teleport_fem_vertices", [](SimEngine& e,
                py::array_t<double, py::array::c_style | py::array::forcecast> positions,
                py::object velocities) {
            auto pbuf = positions.request();
            const double* vptr = nullptr;
            py::buffer_info vbuf;
            if(!velocities.is_none()) {
                py::array_t<double, py::array::c_style | py::array::forcecast>
                    vel_arr(velocities);
                vbuf = vel_arr.request();
                vptr = static_cast<const double*>(vbuf.ptr);
            }
            e.teleport_fem_vertices(static_cast<const double*>(pbuf.ptr),
                                    static_cast<int>(pbuf.shape[0]),
                                    vptr);
        }, py::arg("positions"), py::arg("velocities") = py::none())

        // ABD body transforms: get (count, 4, 4) float64
        .def("get_abd_body_transforms", [](const SimEngine& e,
                py::array_t<int, py::array::c_style | py::array::forcecast> offsets) {
            auto buf = offsets.request();
            int count = static_cast<int>(buf.shape[0]);
            auto arr = py::array_t<double>({count, 4, 4});
            e.get_abd_body_transforms(static_cast<const int*>(buf.ptr),
                                      arr.mutable_data(), count);
            return arr;
        }, py::arg("body_offsets"))

        // ABD body transforms: set from (count, 4, 4) float64
        .def("set_abd_body_transforms", [](SimEngine& e,
                py::array_t<int, py::array::c_style | py::array::forcecast> offsets,
                py::array_t<double, py::array::c_style | py::array::forcecast> transforms) {
            auto obuf = offsets.request();
            auto tbuf = transforms.request();
            int count = static_cast<int>(obuf.shape[0]);
            e.set_abd_body_transforms(static_cast<const int*>(obuf.ptr),
                                      static_cast<const double*>(tbuf.ptr), count);
        }, py::arg("body_offsets"), py::arg("transforms"))

        // Teleport ABD bodies: resets q, q_prev, q_tilde, q_temp and zeros q_v, dq
        .def("teleport_abd_bodies", [](SimEngine& e,
                py::array_t<int, py::array::c_style | py::array::forcecast> offsets,
                py::array_t<double, py::array::c_style | py::array::forcecast> transforms) {
            auto obuf = offsets.request();
            auto tbuf = transforms.request();
            int count = static_cast<int>(obuf.shape[0]);
            e.teleport_abd_bodies(static_cast<const int*>(obuf.ptr),
                                  static_cast<const double*>(tbuf.ptr), count);
        }, py::arg("body_offsets"), py::arg("transforms"))

        // ABD body velocities: get (count, 4, 4) float64
        .def("get_abd_body_velocities", [](const SimEngine& e,
                py::array_t<int, py::array::c_style | py::array::forcecast> offsets) {
            auto buf = offsets.request();
            int count = static_cast<int>(buf.shape[0]);
            auto arr = py::array_t<double>({count, 4, 4});
            e.get_abd_body_velocities(static_cast<const int*>(buf.ptr),
                                      arr.mutable_data(), count);
            return arr;
        }, py::arg("body_offsets"))

        // ABD body velocities: set from (count, 4, 4) float64
        .def("set_abd_body_velocities", [](SimEngine& e,
                py::array_t<int, py::array::c_style | py::array::forcecast> offsets,
                py::array_t<double, py::array::c_style | py::array::forcecast> velocities) {
            auto obuf = offsets.request();
            auto vbuf = velocities.request();
            int count = static_cast<int>(obuf.shape[0]);
            e.set_abd_body_velocities(static_cast<const int*>(obuf.ptr),
                                      static_cast<const double*>(vbuf.ptr), count);
        }, py::arg("body_offsets"), py::arg("velocities"))

        // Per-step soft-target driver for ABD bodies loaded with
        // boundary_type=Animated (=3).  Updates body_motor_params on the GPU
        // so the engine's Animated penalty pulls q.t toward (x,y,z) and
        // q.A toward identity.  The body's 12 DOFs stay in PCG → joint
        // attachments and M3.5 chain-rule pins propagate normally.
        .def("set_body_animated_target", &SimEngine::set_body_animated_target,
             py::arg("body_id"),
             py::arg("target_x"), py::arg("target_y"), py::arg("target_z"),
             py::arg("strength") = 0.0,
             "Set per-step Animated target for an ABD body (target world position, "
             "soft penalty stiffness). Strength<=0 → engine default 1e6. "
             "Body must have been loaded with boundary_type='Animated' or =3.")

        .def("set_body_apply_gravity", &SimEngine::set_body_apply_gravity,
             py::arg("body_id"), py::arg("enabled"),
             "Toggle gravity for all verts of body_id (global body id).  Use "
             "for ABD bodies anchored to Fixed parent via joint to avoid drift "
             "from joint penalty wrestling gravity.  Call AFTER finalize().")
        .def("set_abd_body_density", &SimEngine::set_abd_body_density,
             py::arg("body_id"), py::arg("density"),
             "Override one ABD body's density (mass = density * volume). Lets a "
             "scene mix per-body densities. Call AFTER loading the body and "
             "BEFORE finalize().")
        .def("set_abd_body_mass", &SimEngine::set_abd_body_mass,
             py::arg("body_id"), py::arg("mass"),
             "Override one surface-mesh ABD body's total mass in kilograms. "
             "Call AFTER loading the body and BEFORE finalize().")
        .def("set_body_friction", &SimEngine::set_body_friction,
             py::arg("body_offset"), py::arg("mu"), py::arg("ground_mu") = -1.0,
             "[per-body friction] Override one body's friction coefficient "
             "(body_offset = index into get_load_records()). Pairs combine "
             "sqrt(mu_a*mu_b); ground_mu < 0 keeps the global gd_friction_rate. "
             "Call AFTER loading the body, BEFORE finalize().")
        .def("set_body_contact_stiffness", &SimEngine::set_body_contact_stiffness,
             py::arg("body_offset"), py::arg("kappa_scale"), py::arg("ground_kappa_scale") = -1.0,
             "[contact_tabular] Override one body's relative contact barrier stiffness "
             "multiplier (> 0) and optional ground multiplier (< 0 = follow kappa_scale). "
             "Call AFTER loading the body, BEFORE finalize().")
        .def("set_pair_contact_stiffness", &SimEngine::set_pair_contact_stiffness,
             py::arg("body_offset_a"), py::arg("body_offset_b"), py::arg("kappa_scale"),
             "[contact_tabular] Explicitly override the contact barrier stiffness "
             "multiplier (> 0) between two loaded bodies. Call BEFORE finalize().")
        .def("set_soft_body_density", &SimEngine::set_soft_body_density,
             py::arg("body_offset"), py::arg("density"),
             "[per-body density] Override one SOFT body's density (FEM tets or "
             "cloth shell). body_offset = index into get_load_records(). Call "
             "AFTER loading the body, BEFORE finalize(). Unset bodies keep the "
             "global Config.density / cloth_density.")
        .def("set_abd_body_inertia", [](SimEngine& self, int body_id, double mass,
                py::array_t<double, py::array::c_style | py::array::forcecast> com,
                py::array_t<double, py::array::c_style | py::array::forcecast> inertia) {
            auto c = com.request(); auto in = inertia.request();
            self.set_abd_body_inertia(body_id, mass,
                static_cast<const double*>(c.ptr), static_cast<const double*>(in.ptr));
        }, py::arg("body_id"), py::arg("mass"), py::arg("com"), py::arg("inertia"),
           "Override one ABD body's inertial props: mass (scalar), com (3,), "
           "inertia (9, row-major 3x3 about COM), in the load frame. Use authored "
           "URDF inertia instead of welded-mesh geometry. "
           "Call BEFORE finalize().")
        .def("set_body_external_force", &SimEngine::set_body_external_force,
             py::arg("body_id"), py::arg("fx"), py::arg("fy"), py::arg("fz"),
             "[force-control] Set per-body external LINEAR force (N) on an ABD "
             "body (global body id). Persistent until changed; (0,0,0) clears. "
             "Applied as acceleration M^-1 F in q_tilde, like gravity. Call "
             "AFTER finalize(). Mirrors libuipc AffineBodyExternalBodyForce.")
        .def("set_body_external_wrench", [](SimEngine& self, int body_id,
                                            py::array_t<double> w) {
            auto a = w.unchecked<1>();
            if(a.shape(0) != 12)
                throw std::runtime_error("set_body_external_wrench expects a length-12 array");
            double w12[12];
            for(int i = 0; i < 12; ++i) w12[i] = a(i);
            self.set_body_external_wrench(body_id, w12);
        }, py::arg("body_id"), py::arg("wrench12"),
           "[force-control] Set the FULL 12-DOF external generalized force on an "
           "ABD body: wrench12[0:3]=linear force, wrench12[3:12]=affine force "
           "(row-major vec(F_A)). An affine term with w[5]=+omega, w[9]=-omega is "
           "a spin torque about Y. Mirrors libuipc's body-force test (orbiting "
           "linear force + spinning affine term). Call AFTER finalize().")

        .def("get_urdf_link_transform", &SimEngine::get_urdf_link_transform,
             py::arg("link_name"),
             "Returns 4x4 world transform of a URDF link (computed by importer's "
             "FK after load_urdf). Use to attach extra bodies in correct frame.")

        .def("set_urdf_mesh_override", &SimEngine::set_urdf_mesh_override,
             py::arg("link_name"), py::arg("msh_path"), py::arg("young_modulus") = 1e7,
             "Override the mesh used for a URDF link.  Call BEFORE load_urdf(). "
             "Required when URDF references a mesh file that doesn't exist on "
             "disk.  Cleared after each load_urdf() call.")

        // FEM body vertex range
        .def("get_fem_body_vertex_range", [](const SimEngine& e, int fem_body_idx) {
            int start = 0, count = 0;
            e.get_fem_body_vertex_range(fem_body_idx, &start, &count);
            return py::make_tuple(start, count);
        }, py::arg("fem_body_idx"))

        // Surface triangle indices as numpy array (F, 3) uint32
        .def("get_surface_faces", [](const SimEngine& e) {
            int n = e.get_surface_face_count();
            auto arr = py::array_t<uint32_t>({n, 3});
            e.get_surface_faces(arr.mutable_data(), n);
            return arr;
        })

        // Surface vertex indices (into full vertex array)
        .def("get_surface_vertex_indices", [](const SimEngine& e) {
            int n = e.get_surface_vertex_count();
            auto arr = py::array_t<uint32_t>({n});
            e.get_surface_vertex_indices(arr.mutable_data(), n);
            return arr;
        })

        .def("get_vertex_count",          &SimEngine::get_vertex_count)
        .def("get_vertices_device_ptr",   &SimEngine::get_vertices_device_ptr,
             "[gpu-direct] Raw device pointer (int) to the double3 vertex buffer "
             "(length get_vertex_count()). For zero-copy GPU readback via Warp.")
        .def("get_surface_face_count",    &SimEngine::get_surface_face_count)
        .def("get_surface_vertex_count",  &SimEngine::get_surface_vertex_count)

        // Load record tracking
        .def("get_load_record_count", &SimEngine::get_load_record_count)
        .def("get_load_record", &SimEngine::get_load_record, py::arg("idx"),
             py::return_value_policy::reference_internal)
        .def("get_all_load_records", [](const SimEngine& e) {
            std::vector<BodyLoadRecord> recs;
            for(int i = 0; i < e.get_load_record_count(); i++)
                recs.push_back(e.get_load_record(i));
            return recs;
        })

        // Joint control
        .def("get_num_revolute_joints",   &SimEngine::get_num_revolute_joints)
        .def("get_num_prismatic_joints",  &SimEngine::get_num_prismatic_joints)

        .def("get_revolute_joint_info",   &SimEngine::get_revolute_joint_info,  py::arg("idx"))
        .def("get_prismatic_joint_info",  &SimEngine::get_prismatic_joint_info, py::arg("idx"))

        .def("set_revolute_target",       &SimEngine::set_revolute_target,
             py::arg("idx"), py::arg("angle_rad"))
        .def("set_revolute_torque",       &SimEngine::set_revolute_torque,
             py::arg("idx"), py::arg("torque"),
             "[force-control] External torque (N*m) on revolute driving joint "
             "idx. Adds -tau*dtheta/dq to the gradient (no Hessian), like "
             "libuipc external torque. For pure torque control also call "
             "set_revolute_strength(idx, 0).")
        .def("set_revolute_initial_offset", &SimEngine::set_revolute_initial_offset,
             py::arg("idx"), py::arg("offset_rad"))
        .def("set_prismatic_target",      &SimEngine::set_prismatic_target,
             py::arg("idx"), py::arg("distance_m"))
        .def("set_prismatic_force",       &SimEngine::set_prismatic_force,
             py::arg("idx"), py::arg("force"),
             "[force-control] External force (N) along prismatic driving joint "
             "idx, applied via the q_tilde path (no Hessian), like libuipc "
             "external prismatic force. +force pushes the child along +axis. For "
             "pure force control also call set_prismatic_strength(idx, 0).")
        .def("set_prismatic_limit_barrier", &SimEngine::set_prismatic_limit_barrier,
             py::arg("idx"), py::arg("cl"), py::arg("dir"), py::arg("dhat"), py::arg("kappa"),
             py::arg("slot") = 0,
             "[force-control] Arm a one-sided IPC log-barrier on prismatic joint "
             "idx at coordinate `cl`: the solver then never lets the opening d cross "
             "cl no matter how large the (force) drive — a HARD no-overshoot "
             "guarantee while the joint stays force-controlled. dir=+1 if the "
             "allowed side is at d>cl else -1; dhat=activation band (m); "
             "kappa=barrier stiffness (<=0 disarms). slot 0 = closed-end barrier, "
             "slot 1 = open-end barrier (arm both for hard limits on BOTH ends). "
             "Call after finalize().")

        .def("set_fixed_joint_strength",  &SimEngine::set_fixed_joint_strength,
             py::arg("idx"), py::arg("kappa"),
             "Override per-fixed-joint stiffness (kappa). Default ~8e-3 is "
             "too weak for hybrid gripper attachment; set 1e6 for tight tracking.")
        .def("set_revolute_strength",     &SimEngine::set_revolute_strength,
             py::arg("idx"), py::arg("strength"),
             "Set per-joint driving strength multiplier. Lower = joint yields "
             "under contact (e.g. gripper vs cloth). Effective K = "
             "Config.revolute_driving_strength_ratio * strength * (m_p+m_c).")
        .def("set_prismatic_strength",    &SimEngine::set_prismatic_strength,
             py::arg("idx"), py::arg("strength"))

        .def("set_max_revolute_step_per_frame",
             &SimEngine::set_max_revolute_step_per_frame, py::arg("rad"),
             "Cap on per-step revolute joint angle change (radians).  Default "
             "0.1 rad (5.7 deg).  For scenes with fine FEM softpads pinned to "
             "ABD bodies, lower this (e.g. 0.01 rad = 0.6 deg) so the "
             "kinematic teleport of pinned FEM vertices does not outpace the "
             "elastic response of free neighbors and trigger softpad "
             "self-intersection.")
        .def("set_max_prismatic_step_per_frame",
             &SimEngine::set_max_prismatic_step_per_frame, py::arg("m"),
             "Cap on per-step prismatic joint displacement change (meters). "
             "Default 0.002 m. Raise (e.g. 0.02) for position-driving demos that "
             "must reach a larger target within few frames.")

        .def("get_revolute_target",       &SimEngine::get_revolute_target,  py::arg("idx"))
        .def("get_prismatic_target",      &SimEngine::get_prismatic_target, py::arg("idx"))
        .def("get_prismatic_drive_force", &SimEngine::get_prismatic_drive_force, py::arg("idx"),
             "[force-control] Current prismatic driving force K*(target-d) (N). "
             "Used by force-limited position control to cap the grip force.")
        .def("get_revolute_drive_torque", &SimEngine::get_revolute_drive_torque, py::arg("idx"),
             "Current revolute driving torque in N*m: K*wrap(target-theta)/dt^2.")
        .def("get_prismatic_current_distance", &SimEngine::get_prismatic_current_distance,
             py::arg("idx"),
             "[force-control] Current prismatic opening d (m) along the joint axis. "
             "Lets you see the actual gripper opening (e.g. confirm a force-limited "
             "grasp does not fully close).")
        .def("get_body_contact_force", [](const SimEngine& self, int vert_offset,
                                          int vert_count) {
            double f[3] = {0, 0, 0};
            self.get_vertex_contact_force_sum(vert_offset, vert_count, f);
            auto out = py::array_t<double>(3);
            auto b = out.mutable_unchecked<1>();
            b(0) = f[0]; b(1) = f[1]; b(2) = f[2];
            return out;
        }, py::arg("vert_offset"), py::arg("vert_count"),
           "[force-control][LEGACY UNITS] Sums the body-body barrier GRADIENT over "
           "[vert_offset, vert_offset+vert_count): raw dE/dx = -force*dt^2, NOT "
           "Newtons; excludes ground contact and friction. For physical forces in "
           "Newtons use get_vertex_contact_forces and aggregate per body. "
           "Call AFTER step().")
        .def("get_pair_contact_force", [](const SimEngine& self, int a_off, int a_cnt,
                                          int b_off, int b_cnt) {
            double f[3] = {0, 0, 0};
            self.get_pair_contact_force(a_off, a_cnt, b_off, b_cnt, f);
            auto out = py::array_t<double>(3);
            auto b = out.mutable_unchecked<1>();
            b(0) = f[0]; b(1) = f[1]; b(2) = f[2];
            return out;
        }, py::arg("a_off"), py::arg("a_cnt"), py::arg("b_off"), py::arg("b_cnt"),
           "Net IPC contact force (3-vector) on body A FROM body B: barrier "
           "gradient on A's vertex range, restricted to pairs connecting A and B. "
           "For the contact sensor's per-partner force_matrix. Call AFTER step().")
        .def("get_collision_pairs_clean", [](const SimEngine& self) {
            int n = self.get_collision_pairs_clean(nullptr);
            auto out = py::array_t<int>({n, 4});
            if(n > 0)
                self.get_collision_pairs_clean(static_cast<int*>(out.request().ptr));
            return out;
        }, "Clean export of the current body-body collision pairs as an (N,4) "
           "array of plain vertex indices (-1 padded for PP/PE), UIPC-style. The "
           "solver keeps its MMCVID packing; this is a read-only decoded view. "
           "Call AFTER step().")
        .def("get_contacts_device", [](SimEngine& self) {
            int n = self.compute_contacts();
            return py::make_tuple(n, self.contacts_pair_ptr(), self.contacts_force_ptr());
        }, "[Step B] GPU-resident per-contact export. Returns (count, pair_ptr, "
           "force_ptr): device pointers (uintptr) to an int2 (bodyA,bodyB; bodyB=-1 "
           "for ground) and a double3 (world contact force on bodyA, N). Wrap with "
           "warp.array(ptr=..., copy=False). Read-only, valid until next call. "
           "Call AFTER step().")
        .def("get_contacts", [](SimEngine& self) {
            int n = self.compute_contacts();
            auto pair  = py::array_t<int>({n > 0 ? n : 0, 2});
            auto force = py::array_t<double>({n > 0 ? n : 0, 3});
            if(n > 0)
            {
                cudaMemcpy(pair.request().ptr, reinterpret_cast<void*>(self.contacts_pair_ptr()),
                           n * sizeof(int2), cudaMemcpyDeviceToHost);
                cudaMemcpy(force.request().ptr, reinterpret_cast<void*>(self.contacts_force_ptr()),
                           n * sizeof(double3), cudaMemcpyDeviceToHost);
            }
            return py::make_tuple(pair, force);
        }, "[Step B] Host readback of the per-contact export: (pair (N,2) int "
           "(bodyA,bodyB), force (N,3) double world N on bodyA). For validation; "
           "the GPU-direct path uses get_contacts_device(). Call AFTER step().")
        .def("get_stitch_max_stretch", &SimEngine::get_stitch_max_stretch,
             py::arg("pair_start"), py::arg("pair_count"),
             "[force-control] On-GPU MAX stitch-spring stretch (m) over springs "
             "[pair_start, pair_start+pair_count), computed by a device reduction "
             "that returns a single scalar — the soft-gripper grip signal WITHOUT a "
             "full vertex-array D2H. Stitches are stored in add_stitch_spring() call "
             "order, so each finger's pairs are a contiguous range.")
        .def("get_stitch_max_stretch_batched",
             [](const SimEngine& self,
                py::array_t<int, py::array::c_style | py::array::forcecast> starts,
                py::array_t<int, py::array::c_style | py::array::forcecast> counts) {
                 int n = static_cast<int>(starts.size());
                 std::vector<double> out(n > 0 ? n : 1, 0.0);
                 self.get_stitch_max_stretch_batched(starts.data(), counts.data(), n, out.data());
                 auto arr = py::array_t<double>(n);
                 auto b = arr.mutable_unchecked<1>();
                 for(int i = 0; i < n; i++) b(i) = out[i];
                 return arr;
             },
             py::arg("starts"), py::arg("counts"),
             "[force-control] BATCHED on-GPU max stitch stretch: ONE kernel launch, "
             "one CUDA block per segment (= one finger, or one finger of one env). "
             "Returns an array of per-segment maxes. Blocks are independent (no "
             "cross-segment atomics) so different fingers/ENVS never interfere. "
             "Designed for multi-env: pass every finger of every env as a segment.")
        .def("get_body_contact_force_batched",
             [](const SimEngine& self,
                py::array_t<int, py::array::c_style | py::array::forcecast> offsets,
                py::array_t<int, py::array::c_style | py::array::forcecast> counts) {
                 int n = static_cast<int>(offsets.size());
                 std::vector<double> out(n > 0 ? n * 3 : 3, 0.0);
                 self.get_body_contact_force_batched(offsets.data(), counts.data(), n, out.data());
                 auto arr = py::array_t<double>({n, 3});
                 auto b = arr.mutable_unchecked<2>();
                 for(int i = 0; i < n; i++) { b(i, 0) = out[i*3+0]; b(i, 1) = out[i*3+1]; b(i, 2) = out[i*3+2]; }
                 return arr;
             },
             py::arg("offsets"), py::arg("counts"),
             "[force-control][LEGACY UNITS] BATCHED body-body barrier GRADIENT sums "
             "(raw dE/dx = -force*dt^2, NOT Newtons; no ground, no friction): one "
             "contact rebuild + one D2H for all segments -> (n_seg, 3). Kept for "
             "pre-0.8.4 callers; for physical Newtons use get_vertex_contact_forces "
             "and aggregate per segment. Call AFTER step().")

        .def("get_revolute_current_angles", [](const SimEngine& e) {
            int n = e.get_num_revolute_joints();
            auto arr = py::array_t<double>({n});
            if(n > 0)
                e.get_revolute_current_angles(arr.mutable_data(), n);
            return arr;
        })

        .def("get_revolute_initial_offsets", [](const SimEngine& e) {
            int n = e.get_num_revolute_joints();
            auto arr = py::array_t<double>({n});
            if(n > 0)
                e.get_revolute_initial_offsets(arr.mutable_data(), n);
            return arr;
        },
        "Per-joint URDF angle at load time (from load_urdf initial_joint_angles). "
        "Add to get_revolute_current_angles() to get absolute URDF angle.")

        // Convenience: list all joints
        .def("get_all_joint_infos", [](const SimEngine& e) {
            std::vector<JointInfo> joints;
            for(int i = 0; i < e.get_num_revolute_joints(); i++)
                joints.push_back(e.get_revolute_joint_info(i));
            for(int i = 0; i < e.get_num_prismatic_joints(); i++)
                joints.push_back(e.get_prismatic_joint_info(i));
            return joints;
        })

        // Variational multi-dipole permanent magnets
        .def("add_magnetic_dipole", &SimEngine::add_magnetic_dipole,
             py::arg("body_id"), py::arg("world_pos"), py::arg("world_moment"),
             "Attach one permanent-magnet sub-dipole (world coords) to ABD body_id. Call BEFORE finalize().")
        .def("add_magnetic_dipoles_batch",
             [](SimEngine& self,
                int body_id,
                py::array_t<double, py::array::c_style | py::array::forcecast> positions,
                py::array_t<double, py::array::c_style | py::array::forcecast> moments) {
                 auto pb = positions.request();
                 auto mb = moments.request();
                 if(pb.ndim != 2 || pb.shape[1] != 3 || mb.ndim != 2 || mb.shape[1] != 3 || pb.shape[0] != mb.shape[0])
                     throw py::value_error("add_magnetic_dipoles_batch: positions and moments must both have shape (K, 3)");
                 self.add_magnetic_dipoles_batch(body_id,
                                                 static_cast<const double*>(pb.ptr),
                                                 static_cast<const double*>(mb.ptr),
                                                 static_cast<int>(pb.shape[0]));
             },
             py::arg("body_id"), py::arg("world_positions"), py::arg("world_moments"),
             "Bulk-attach K permanent-magnet sub-dipoles (world coords) to ABD body_id. Call BEFORE finalize().")
        .def("set_magnetic_scale", &SimEngine::set_magnetic_scale, py::arg("scale"),
             "Runtime global scale multiplier for permanent magnet interactions (default 1.0, 0.0 disables).")
        .def("get_magnetic_scale", &SimEngine::get_magnetic_scale)
        .def("get_magnetic_wrench", [](const SimEngine& self, int body_id) {
            double f[3] = {0.0, 0.0, 0.0};
            double t[3] = {0.0, 0.0, 0.0};
            double U = self.get_magnetic_wrench(body_id, f, t);
            auto fa = py::array_t<double>(3);
            auto ta = py::array_t<double>(3);
            std::memcpy(fa.mutable_data(), f, 3 * sizeof(double));
            std::memcpy(ta.mutable_data(), t, 3 * sizeof(double));
            return py::make_tuple(fa, ta, U);
        }, py::arg("body_id"),
           "Return (force_N (3,), torque_Nm (3,) about body COM, total_energy_J) for ABD body_id.")
        .def("get_magnetic_energy", &SimEngine::get_magnetic_energy,
             "Return total physical magnetic potential energy U (Joules, without dt^2).")
        .def("get_magnetic_dipole_count", &SimEngine::get_magnetic_dipole_count)
        .def("get_magnetic_pair_count", &SimEngine::get_magnetic_pair_count);

    // ---- BatchedConfig ----
    py::class_<BatchedConfig>(m, "BatchedConfig")
        .def(py::init<>())
        .def_readwrite("num_envs",              &BatchedConfig::num_envs)
        .def_readwrite("schedule",              &BatchedConfig::schedule)
        .def_readwrite("initial_dcd_cap",       &BatchedConfig::initial_dcd_cap)
        .def_readwrite("initial_ccd_cap",       &BatchedConfig::initial_ccd_cap)
        .def_readwrite("initial_lr_cap",        &BatchedConfig::initial_lr_cap)
        .def_readwrite("pcg_check_interval",    &BatchedConfig::pcg_check_interval)
        .def_readwrite("enable_multilevel_mas", &BatchedConfig::enable_multilevel_mas)
        .def_readwrite("use_cuda_graph",        &BatchedConfig::use_cuda_graph)
        .def_readwrite("use_fp32_pcg",          &BatchedConfig::use_fp32_pcg)
        .def_readwrite("auto_sync_rl_views",    &BatchedConfig::auto_sync_rl_views)
        .def_readwrite("cuda_device",           &BatchedConfig::cuda_device)
        .def("__repr__", [](const BatchedConfig& c) {
            return "<pystiffgipc.BatchedConfig num_envs=" + std::to_string(c.num_envs)
                   + " schedule='" + c.schedule
                   + "' graph=" + std::to_string(c.use_cuda_graph)
                   + " fp32_pcg=" + std::to_string(c.use_fp32_pcg) + ">";
        });

    // ---- BatchedStepStats ----
    py::class_<BatchedStepStats>(m, "BatchedStepStats")
        .def_readonly("num_envs",                 &BatchedStepStats::num_envs)
        .def_readonly("window_steps",             &BatchedStepStats::window_steps)
        .def_readonly("total_env_steps",          &BatchedStepStats::total_env_steps)
        .def_readonly("total_newton_rounds",      &BatchedStepStats::total_newton_rounds)
        .def_readonly("total_active_env_newton",  &BatchedStepStats::total_active_env_newton)
        .def_readonly("total_pcg_iters",          &BatchedStepStats::total_pcg_iters)
        .def_readonly("pcg_graph_launches",       &BatchedStepStats::pcg_graph_launches)
        .def_readonly("pcg_spd_fallbacks",        &BatchedStepStats::pcg_spd_fallbacks)
        .def_readonly("overflow_rollbacks",       &BatchedStepStats::overflow_rollbacks)
        .def_readonly("quarantined_envs",         &BatchedStepStats::quarantined_envs)
        .def_readonly("dcd_cap_per_env",          &BatchedStepStats::dcd_cap_per_env)
        .def_readonly("ccd_cap_per_env",          &BatchedStepStats::ccd_cap_per_env)
        .def_readonly("lr_cap_per_env",           &BatchedStepStats::lr_cap_per_env)
        .def_readonly("wall_ms",                  &BatchedStepStats::wall_ms)
        .def_readonly("env_steps_per_sec",        &BatchedStepStats::env_steps_per_sec)
        .def_readonly("mean_newton_per_env_step", &BatchedStepStats::mean_newton_per_env_step)
        .def_readonly("tail_inflation_rho",       &BatchedStepStats::tail_inflation_rho)
        .def_readonly("vram_bytes",               &BatchedStepStats::vram_bytes)
        .def("__repr__", [](const BatchedStepStats& s) {
            return "<pystiffgipc.BatchedStepStats B=" + std::to_string(s.num_envs)
                   + " K=" + std::to_string(s.window_steps)
                   + " sps=" + std::to_string(s.env_steps_per_sec)
                   + " rho=" + std::to_string(s.tail_inflation_rho) + ">";
        });

    // ---- BatchedSimEngine (Native B-IPC) ----
    py::class_<BatchedSimEngine>(m, "BatchedSimEngine")
        .def(py::init<>())
        .def("init_from_sim_engine", &BatchedSimEngine::init_from_sim_engine,
             py::arg("template_engine"), py::arg("config"))
        .def("reset", &BatchedSimEngine::reset)
        .def("num_envs", &BatchedSimEngine::num_envs)
        .def("env_stride", &BatchedSimEngine::env_stride)
        .def("cuda_device", &BatchedSimEngine::cuda_device)
        .def("num_vertices", &BatchedSimEngine::num_vertices)
        .def("num_fem_vertices", &BatchedSimEngine::num_fem_vertices)
        .def("num_abd_bodies", &BatchedSimEngine::num_abd_bodies)
        .def("num_revolute_drives", &BatchedSimEngine::num_revolute_drives)
        .def("num_prismatic_drives", &BatchedSimEngine::num_prismatic_drives)
        .def("num_total_drives", &BatchedSimEngine::num_total_drives)
        .def("num_magnetic_dipoles", &BatchedSimEngine::num_magnetic_dipoles)
        .def("num_magnetic_pairs", &BatchedSimEngine::num_magnetic_pairs)
        .def("set_use_cuda_graph", &BatchedSimEngine::set_use_cuda_graph)
        .def("use_cuda_graph", &BatchedSimEngine::use_cuda_graph)
        .def("set_use_fp32_pcg", &BatchedSimEngine::set_use_fp32_pcg)
        .def("use_fp32_pcg", &BatchedSimEngine::use_fp32_pcg)
        .def("set_auto_sync_rl_views", &BatchedSimEngine::set_auto_sync_rl_views)
        .def("auto_sync_rl_views", &BatchedSimEngine::auto_sync_rl_views)
        .def("set_joint_pd_params", [](BatchedSimEngine& self,
                                       py::array_t<double, py::array::c_style | py::array::forcecast> kp,
                                       py::array_t<double, py::array::c_style | py::array::forcecast> kd,
                                       py::array_t<double, py::array::c_style | py::array::forcecast> arm) {
            const int nd = self.num_total_drives();
            if(kp.size() != nd || kd.size() != nd || arm.size() != nd)
                throw py::value_error("set_joint_pd_params: kp, kd, armature must each have length num_total_drives");
            self.set_joint_pd_params(kp.data(), kd.data(), arm.data());
        }, py::arg("kp"), py::arg("kd"), py::arg("armature"))
        .def("clear_joint_pd_params", &BatchedSimEngine::clear_joint_pd_params)
        .def("set_abd_reference_frames", [](BatchedSimEngine& self,
                                            py::array_t<double, py::array::c_style | py::array::forcecast> pos,
                                            py::array_t<double, py::array::c_style | py::array::forcecast> rot) {
            const int nb = self.num_abd_bodies();
            if(pos.size() != nb * 3 || rot.size() != nb * 9)
                throw py::value_error("set_abd_reference_frames: expected shapes (num_abd_bodies, 3) and (num_abd_bodies, 3, 3)");
            self.set_abd_reference_frames(pos.data(), rot.data());
        }, py::arg("ref_pos"), py::arg("ref_rot"))
        .def("balance_abd_orthogonality", &BatchedSimEngine::balance_abd_orthogonality,
             py::arg("min_ratio") = 2.0)
        .def("set_drive_targets_cuda", &BatchedSimEngine::set_drive_targets_cuda,
             py::arg("d_targets_ptr"), py::arg("is_fp32") = true)
        .def("set_pd_targets_cuda", &BatchedSimEngine::set_pd_targets_cuda,
             py::arg("d_targets_ptr"), py::arg("d_qd_targets_ptr") = uintptr_t(0),
             py::arg("d_torque_bias_ptr") = uintptr_t(0), py::arg("is_fp32") = true)
        .def("set_window_controls_cuda", &BatchedSimEngine::set_window_controls_cuda,
             py::arg("d_targets_ptr"), py::arg("window_steps"), py::arg("is_fp32") = true)
        .def("sync_rl_views_gpu", &BatchedSimEngine::sync_rl_views_gpu)
        .def("vertices_view_ptr", &BatchedSimEngine::vertices_view_ptr)
        .def("fem_positions_view_ptr", &BatchedSimEngine::fem_positions_view_ptr)
        .def("fem_velocities_view_ptr", &BatchedSimEngine::fem_velocities_view_ptr)
        .def("abd_poses_view_ptr", &BatchedSimEngine::abd_poses_view_ptr)
        .def("abd_velocities_view_ptr", &BatchedSimEngine::abd_velocities_view_ptr)
        .def("dof_pos_view_ptr", &BatchedSimEngine::dof_pos_view_ptr)
        .def("dof_vel_view_ptr", &BatchedSimEngine::dof_vel_view_ptr)
        .def("env_status_device_ptr", &BatchedSimEngine::env_status_device_ptr)
        .def("env_quarantined_device_ptr", &BatchedSimEngine::env_quarantined_device_ptr)
        .def("vertices_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.vertices_view_ptr(), s.cuda_device(),
                                            {s.num_envs(), s.num_vertices(), 3}, 2, 32);
        })
        .def("fem_positions_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.fem_positions_view_ptr(), s.cuda_device(),
                                            {s.num_envs(), s.num_fem_vertices(), 3}, 2, 32);
        })
        .def("fem_velocities_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.fem_velocities_view_ptr(), s.cuda_device(),
                                            {s.num_envs(), s.num_fem_vertices(), 3}, 2, 32);
        })
        .def("abd_poses_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.abd_poses_view_ptr(), s.cuda_device(),
                                            {s.num_envs(), s.num_abd_bodies(), 7}, 2, 32);
        })
        .def("abd_velocities_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.abd_velocities_view_ptr(), s.cuda_device(),
                                            {s.num_envs(), s.num_abd_bodies(), 6}, 2, 32);
        })
        .def("dof_pos_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.dof_pos_view_ptr(), s.cuda_device(),
                                            {s.num_envs(), s.num_total_drives()}, 2, 32);
        })
        .def("dof_vel_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.dof_vel_view_ptr(), s.cuda_device(),
                                            {s.num_envs(), s.num_total_drives()}, 2, 32);
        })
        .def("env_status_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.env_status_device_ptr(), s.cuda_device(),
                                            {s.num_envs()}, 0, 32);
        })
        .def("env_quarantined_dlpack", [](py::object self_obj) {
            auto& s = self_obj.cast<const BatchedSimEngine&>();
            return make_cuda_dlpack_capsule(self_obj, s.env_quarantined_device_ptr(), s.cuda_device(),
                                            {s.num_envs()}, 0, 32);
        })
        .def("reset_envs_cuda", &BatchedSimEngine::reset_envs_cuda,
             py::arg("d_env_ids_ptr"), py::arg("n_ids"), py::arg("ids_are_int64") = true)
        .def("set_articulation_state_cuda", &BatchedSimEngine::set_articulation_state_cuda,
             py::arg("d_env_ids_ptr"), py::arg("n_ids"), py::arg("ids_are_int64"),
             py::arg("root_body_id"), py::arg("d_root_poses_7_ptr"), py::arg("d_root_vels_6_ptr"),
             py::arg("d_dof_pos_ptr"), py::arg("d_dof_vel_ptr"), py::arg("is_fp32") = true,
             py::arg("indexed_by_env_id") = false, py::arg("min_ground_clearance") = -1.0e30)
        .def("set_free_body_state_cuda", &BatchedSimEngine::set_free_body_state_cuda,
             py::arg("d_env_ids_ptr"), py::arg("n_ids"), py::arg("ids_are_int64"),
             py::arg("body_id"), py::arg("d_poses_7_ptr"), py::arg("d_vels_6_ptr"),
             py::arg("is_fp32") = true, py::arg("indexed_by_env_id") = false)
        .def("set_fem_state_cuda", &BatchedSimEngine::set_fem_state_cuda,
             py::arg("d_env_ids_ptr"), py::arg("n_ids"), py::arg("ids_are_int64"),
             py::arg("d_fem_pos_ptr"), py::arg("d_fem_vel_ptr"),
             py::arg("local_fem_offset") = 0, py::arg("local_fem_count") = -1,
             py::arg("is_fp32") = true, py::arg("indexed_by_env_id") = false,
             py::arg("broadcast_single") = false)
        .def("set_prismatic_joint_axes", [](BatchedSimEngine& self,
                                            int prismatic_joint_idx,
                                            py::array_t<double, py::array::c_style | py::array::forcecast> axes) {
            auto buf = axes.request();
            if(buf.ndim != 2 || buf.shape[0] != self.num_envs() || buf.shape[1] != 3)
                throw py::value_error("set_prismatic_joint_axes: expected shape (num_envs, 3)");
            self.set_prismatic_joint_axes(prismatic_joint_idx, static_cast<const double*>(buf.ptr));
        }, py::arg("prismatic_joint_idx"), py::arg("world_axes"))
        .def("set_drive_targets", [](BatchedSimEngine& self,
                                     py::array_t<double, py::array::c_style | py::array::forcecast> targets) {
            auto buf = targets.request();
            const int nd = self.num_total_drives();
            if(buf.ndim != 2 || buf.shape[0] != self.num_envs() || buf.shape[1] != nd)
                throw py::value_error("set_drive_targets: expected shape (num_envs, num_total_drives)");
            self.set_drive_targets(static_cast<const double*>(buf.ptr));
        }, py::arg("targets"))
        .def("set_window_controls", [](BatchedSimEngine& self,
                                       py::array_t<double, py::array::c_style | py::array::forcecast> targets) {
            auto buf = targets.request();
            const int nd = self.num_total_drives();
            if(buf.ndim != 3 || buf.shape[1] != self.num_envs() || buf.shape[2] != nd)
                throw py::value_error("set_window_controls: expected shape (K, num_envs, num_total_drives)");
            self.set_window_controls(static_cast<const double*>(buf.ptr), static_cast<int>(buf.shape[0]));
        }, py::arg("targets"))
        .def("step", &BatchedSimEngine::step)
        .def("step_window", &BatchedSimEngine::step_window,
             py::arg("window_steps"), py::arg("schedule") = std::string(""))
        .def("get_vertices_batch", [](const BatchedSimEngine& self) {
            auto arr = py::array_t<double>({self.num_envs(), self.num_vertices(), 3});
            if(self.num_envs() > 0 && self.num_vertices() > 0)
                self.get_vertices_batch(arr.mutable_data());
            return arr;
        })
        .def("get_env_vertices", [](const BatchedSimEngine& self, int env_id) {
            auto arr = py::array_t<double>({self.num_vertices(), 3});
            if(self.num_vertices() > 0)
                self.get_env_vertices(env_id, arr.mutable_data());
            return arr;
        }, py::arg("env_id"))
        .def("set_env_vertices", [](BatchedSimEngine& self,
                                    int env_id,
                                    py::array_t<double, py::array::c_style | py::array::forcecast> verts) {
            auto buf = verts.request();
            if(buf.ndim != 2 || buf.shape[0] != self.num_vertices() || buf.shape[1] != 3)
                throw py::value_error("set_env_vertices: expected shape (num_vertices, 3)");
            self.set_env_vertices(env_id, static_cast<const double*>(buf.ptr));
        }, py::arg("env_id"), py::arg("vertices"))
        .def("get_abd_q_batch", [](const BatchedSimEngine& self) {
            auto arr = py::array_t<double>({self.num_envs(), self.num_abd_bodies(), 12});
            if(self.num_envs() > 0 && self.num_abd_bodies() > 0)
                self.get_abd_q_batch(arr.mutable_data());
            return arr;
        })
        .def("set_env_abd_q", [](BatchedSimEngine& self,
                                 int env_id,
                                 py::array_t<double, py::array::c_style | py::array::forcecast> q) {
            auto buf = q.request();
            if(buf.ndim != 2 || buf.shape[0] != self.num_abd_bodies() || buf.shape[1] != 12)
                throw py::value_error("set_env_abd_q: expected shape (num_abd_bodies, 12)");
            self.set_env_abd_q(env_id, static_cast<const double*>(buf.ptr));
        }, py::arg("env_id"), py::arg("q"))
        .def("get_env_status", [](const BatchedSimEngine& self) {
            auto v = self.get_env_status();
            return py::array_t<int>({static_cast<int>(v.size())}, v.data());
        })
        .def("get_env_steps_completed", [](const BatchedSimEngine& self) {
            auto v = self.get_env_steps_completed();
            return py::array_t<int>({static_cast<int>(v.size())}, v.data());
        })
        .def("get_env_newton_iters", [](const BatchedSimEngine& self) {
            auto v = self.get_env_newton_iters();
            return py::array_t<int>({static_cast<int>(v.size())}, v.data());
        })
        .def("compute_min_distance", [](const BatchedSimEngine& self) {
            auto v = self.compute_min_distance();
            return py::array_t<double>({static_cast<int>(v.size())}, v.data());
        })
        .def("vram_allocated_bytes", &BatchedSimEngine::vram_allocated_bytes)
        .def("set_env_magnet_scales", [](BatchedSimEngine& self,
                                         py::array_t<double, py::array::c_style | py::array::forcecast> scales) {
            auto buf = scales.request();
            if(buf.ndim != 1 || buf.shape[0] != self.num_envs())
                throw py::value_error("set_env_magnet_scales: expected 1D array of length num_envs");
            self.set_env_magnet_scales(static_cast<const double*>(buf.ptr));
        }, py::arg("scales"))
        .def("set_env_magnet_scales_cuda", &BatchedSimEngine::set_env_magnet_scales_cuda,
             py::arg("d_scales_ptr"), py::arg("is_fp32") = true)
        .def("get_magnetic_wrenches", [](const BatchedSimEngine& self, int body_id) {
            const int B = self.num_envs();
            auto forces  = py::array_t<double>({B, 3});
            auto torques = py::array_t<double>({B, 3});
            auto energy  = py::array_t<double>({B});
            if(B > 0)
                self.get_magnetic_wrenches(body_id, forces.mutable_data(), torques.mutable_data(), energy.mutable_data());
            return py::make_tuple(forces, torques, energy);
        }, py::arg("body_id"))
        .def("last_stats", &BatchedSimEngine::last_stats, py::return_value_policy::reference_internal);
}
