"""Comprehensive verification suite & AirPods docking demo for Stiff-GIPC
Variational Multi-Dipole Permanent Magnets (Lean-4 verified in V098MagneticDipoleSystem.lean).

Covers:
  1. Finite-difference energy/force/torque check + exact linear & angular momentum conservation.
  2. Near-field accuracy against Akoun & Yonnet (1984) exact 64-term analytical cuboid force.
  3. AirPods Pro dual-pole docking: self-centering snap-in vs wrong-well magnetic repulsion +
     two-free-body movable-movable cross-Hessian snap-together (all with 0 penetration).
  4. BatchedEngine (B-IPC) B=1..512 0-ULP bit-identical determinism, per-env Domain Randomization
     (`set_env_magnet_scales`, NumPy + PyTorch CUDA zero-copy), and B=512 throughput benchmark.
"""

from __future__ import annotations

import math
import time
import numpy as np

from stiff_physics.engine import Config, Engine
from stiff_physics.batched import BatchedConfig, BatchedEngine


# ---------------------------------------------------------------------------
# Mesh helpers (watertight surface meshes for ABD rigid bodies)
# ---------------------------------------------------------------------------

def make_box_mesh(hx: float, hy: float, hz: float, center=(0.0, 0.0, 0.0)):
    cx, cy, cz = center
    v = np.array([
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ], dtype=np.float64)
    # Outward-facing CCW triangles
    f = np.array([
        [0, 2, 1], [0, 3, 2],  # -z
        [4, 5, 6], [4, 6, 7],  # +z
        [0, 1, 5], [0, 5, 4],  # -y
        [2, 3, 7], [2, 7, 6],  # +y
        [0, 4, 7], [0, 7, 3],  # -x
        [1, 2, 6], [1, 6, 5],  # +x
    ], dtype=np.int32)
    return v, f


def make_recessed_well_mesh(
    outer_hx: float = 0.014,
    outer_hz: float = 0.014,
    inner_hx: float = 0.008,
    inner_hz: float = 0.008,
    floor_y: float = 0.0,
    bottom_y: float = -0.006,
    rim_y: float = 0.008,
):
    """Watertight square-cavity charging-case dock well (outer box with inner recess)."""
    # 4 vertical levels:
    #   outer bottom (bottom_y): 0..3
    #   outer rim    (rim_y):    4..7
    #   inner rim    (rim_y):    8..11
    #   inner floor  (floor_y): 12..15
    def ring(hx, hz, y):
        return [
            [-hx, y, -hz],
            [+hx, y, -hz],
            [+hx, y, +hz],
            [-hx, y, +hz],
        ]

    verts = np.array(
        ring(outer_hx, outer_hz, bottom_y)
        + ring(outer_hx, outer_hz, rim_y)
        + ring(inner_hx, inner_hz, rim_y)
        + ring(inner_hx, inner_hz, floor_y),
        dtype=np.float64,
    )

    faces = []
    # Bottom face (-y outward)
    faces += [[0, 1, 2], [0, 2, 3]]
    # Inner floor (+y outward)
    faces += [[12, 14, 13], [12, 15, 14]]
    # 4 side walls (outer outward, top rim +y outward, inner walls inward into cavity)
    for k in range(4):
        kn = (k + 1) % 4
        ob0, ob1 = k, kn
        ot0, ot1 = 4 + k, 4 + kn
        it0, it1 = 8 + k, 8 + kn
        ib0, ib1 = 12 + k, 12 + kn
        # Outer wall
        faces += [[ob0, ot0, ot1], [ob0, ot1, ob1]]
        # Top rim (+y)
        faces += [[ot0, it0, it1], [ot0, it1, ot1]]
        # Inner cavity wall (facing inward)
        faces += [[it0, ib0, ib1], [it0, ib1, it1]]

    return verts, np.array(faces, dtype=np.int32)


def rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def make_transform(pos=(0.0, 0.0, 0.0), rot=None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if rot is not None:
        T[:3, :3] = rot
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


# ---------------------------------------------------------------------------
# Exact Akoun & Yonnet (1984) analytical force between two parallel cuboids
# magnetized along +Z (IEEE Trans. Magnetics, Vol. MAG-20, No. 5, pp. 1962-1964)
# ---------------------------------------------------------------------------

def akoun_yonnet_1984_force(
    half1: tuple[float, float, float],
    half2: tuple[float, float, float],
    offset: tuple[float, float, float],
    Br1: float,
    Br2: float,
) -> np.ndarray:
    """Exact analytical force (N) on cuboid 2 exerted by cuboid 1.

    Both cuboids are axis-aligned with half-extents (a, b, c) and uniform
    remanence (0, 0, Br1), (0, 0, Br2). `offset = center2 - center1`.
    """
    mu0 = 4.0 * math.pi * 1e-7
    a1, b1, c1 = half1
    a2, b2, c2 = half2
    alpha, beta, gamma = offset

    def phi_x(u, v, w, r):
        t1 = 0.5 * (v * v - w * w) * math.log(max(r - u, 1e-300))
        t2 = u * v * math.log(max(r - v, 1e-300))
        t3 = v * w * math.atan2(u * v, r * w) if abs(r * w) > 0.0 else 0.0
        t4 = 0.5 * r * u
        return t1 + t2 + t3 + t4

    def phi_y(u, v, w, r):
        return phi_x(v, u, w, r)

    def phi_z(u, v, w, r):
        t1 = -u * w * math.log(max(r - u, 1e-300))
        t2 = -v * w * math.log(max(r - v, 1e-300))
        t3 = u * v * math.atan2(u * v, r * w) if abs(r * w) > 0.0 else 0.0
        t4 = -r * w
        return t1 + t2 + t3 + t4

    sx = sy = sz = 0.0
    for i in (0, 1):
        si = -1.0 if i == 0 else 1.0
        for j in (0, 1):
            sj = -1.0 if j == 0 else 1.0
            u = alpha + sj * a2 - si * a1
            for k in (0, 1):
                sk = -1.0 if k == 0 else 1.0
                for l in (0, 1):
                    sl = -1.0 if l == 0 else 1.0
                    v = beta + sl * b2 - sk * b1
                    for p in (0, 1):
                        sp = -1.0 if p == 0 else 1.0
                        for q in (0, 1):
                            sq = -1.0 if q == 0 else 1.0
                            w = gamma + sq * c2 - sp * c1
                            r = math.sqrt(u * u + v * v + w * w)
                            sgn = -1.0 if ((i + j + k + l + p + q) % 2 == 1) else 1.0
                            sx += sgn * phi_x(u, v, w, r)
                            sy += sgn * phi_y(u, v, w, r)
                            sz += sgn * phi_z(u, v, w, r)

    coeff = (Br1 * Br2) / (4.0 * math.pi * mu0)
    return np.array([coeff * sx, coeff * sy, coeff * sz], dtype=np.float64)


# ---------------------------------------------------------------------------
# Test 1: Finite-Difference Energy/Force/Torque & Momentum Conservation
# ---------------------------------------------------------------------------

def test_1_fd_and_momentum():
    print("\n=== Test 1: Finite-Difference Energy/Wrench & Exact Momentum Conservation ===")
    cfg = Config(
        dt=0.01,
        gravity=(0.0, 0.0, 0.0),
        skip_all_collision=True,
        magnetic_regularization=1e-5,
    )
    eng = Engine(cfg)
    eng.set_log_level(0)

    v_box, f_box = make_box_mesh(0.005, 0.005, 0.005)
    pA0 = np.array([0.003, 0.011, -0.004], dtype=np.float64)
    pB0 = np.array([-0.007, 0.002, 0.009], dtype=np.float64)
    RA0 = rot_xyz(0.35, -0.52, 0.21)
    RB0 = rot_xyz(-0.41, 0.29, 0.63)

    eng.load_mesh_from_data(v_box, f_box, body_type="ABD", transform=make_transform(pA0, RA0), boundary_type="Free")
    eng.load_mesh_from_data(v_box, f_box, body_type="ABD", transform=make_transform(pB0, RB0), boundary_type="Free")

    # Attach 2 asymmetric off-center dipoles on A and 2 on B
    eng.add_magnetic_dipoles(
        0,
        positions=[[0.002, -0.001, 0.003], [-0.002, 0.002, -0.001]],
        moments=[[0.03, -0.02, 0.05], [-0.01, 0.04, 0.02]],
        frame="body",
    )
    eng.add_magnetic_dipoles(
        1,
        positions=[[-0.001, 0.003, 0.002], [0.002, -0.002, -0.002]],
        moments=[[0.02, 0.05, -0.01], [0.04, -0.03, 0.02]],
        frame="body",
    )
    eng.finalize()

    assert eng.num_magnetic_dipoles == 4
    assert eng.num_magnetic_pairs == 4

    fA, tA, UA = eng.get_magnetic_wrench(0)
    fB, tB, UB = eng.get_magnetic_wrench(1)
    assert abs(UA - UB) < 1e-15

    # Exact Newton 3rd law & total angular momentum conservation
    lin_err = np.linalg.norm(fA + fB)
    T_init = eng.get_abd_body_transforms(np.array([0, 1], dtype=np.int32))
    pA_cur = T_init[0, :3, 3]
    pB_cur = T_init[1, :3, 3]
    ang_tot = np.cross(pA_cur, fA) + tA + np.cross(pB_cur, fB) + tB
    ang_err = np.linalg.norm(ang_tot)
    print(f"  |fA| = {np.linalg.norm(fA):.6e} N, |tA| = {np.linalg.norm(tA):.6e} N*m, U = {UA:.6e} J")
    print(f"  Newton 3rd law |fA + fB| = {lin_err:.3e} N, total angular momentum |tau_tot| = {ang_err:.3e} N*m")
    assert lin_err < 1e-13 * max(1.0, np.linalg.norm(fA)), f"Linear momentum error: {lin_err}"
    assert ang_err < 1e-13 * max(1.0, np.linalg.norm(tA)), f"Angular momentum error: {ang_err}"

    # Central finite difference for force fA = -dU/dpA
    eps_x = 1e-7
    f_fd = np.zeros(3)
    for k in range(3):
        Tp = T_init[0:1].copy()
        Tm = T_init[0:1].copy()
        Tp[0, k, 3] += eps_x
        Tm[0, k, 3] -= eps_x
        eng.set_abd_body_transforms(np.array([0], dtype=np.int32), Tp)
        Up = eng.get_magnetic_energy()
        eng.set_abd_body_transforms(np.array([0], dtype=np.int32), Tm)
        Um = eng.get_magnetic_energy()
        f_fd[k] = -(Up - Um) / (2.0 * eps_x)

    # Central finite difference for torque tA = -dU/dtheta about pA.
    # Note: SimEngine::get/set_abd_body_transforms stores mat[:3,:3] = A^T
    # (where world x = p + A * xbar, q[3:12] = row-major A).
    eps_r = 1e-7
    t_fd = np.zeros(3)
    A0 = T_init[0, :3, :3].T.copy()
    for k in range(3):
        dth = np.zeros(3)
        dth[k] = eps_r
        Rp = rot_xyz(*dth)
        Rm = rot_xyz(*(-dth))
        Tp = T_init[0:1].copy()
        Tm = T_init[0:1].copy()
        Tp[0, :3, :3] = (Rp @ A0).T
        Tm[0, :3, :3] = (Rm @ A0).T
        eng.set_abd_body_transforms(np.array([0], dtype=np.int32), Tp)
        Up = eng.get_magnetic_energy()
        eng.set_abd_body_transforms(np.array([0], dtype=np.int32), Tm)
        Um = eng.get_magnetic_energy()
        t_fd[k] = -(Up - Um) / (2.0 * eps_r)

    eng.set_abd_body_transforms(np.array([0, 1], dtype=np.int32), T_init)
    rel_f = np.linalg.norm(fA - f_fd) / max(1e-12, np.linalg.norm(fA))
    rel_t = np.linalg.norm(tA - t_fd) / max(1e-12, np.linalg.norm(tA))
    print(f"  FD force  rel_err = {rel_f:.3e}")
    print(f"  FD torque rel_err = {rel_t:.3e}")
    assert rel_f < 1e-8, f"FD force mismatch: {fA} vs {f_fd}"
    assert rel_t < 1e-8, f"FD torque mismatch: {tA} vs {t_fd}"

    # Verify runtime scale multiplier
    eng.set_magnetic_scale(2.5)
    fA2, tA2, U2 = eng.get_magnetic_wrench(0)
    assert np.linalg.norm(fA2 - 2.5 * fA) < 1e-13 * np.linalg.norm(fA)
    assert abs(U2 - 2.5 * UA) < 1e-13 * abs(UA)
    eng.set_magnetic_scale(0.0)
    fA0, tA0, U0 = eng.get_magnetic_wrench(0)
    assert np.linalg.norm(fA0) == 0.0 and U0 == 0.0
    print("  PASS: Test 1")


# ---------------------------------------------------------------------------
# Test 2: Near-Field Validation vs Akoun & Yonnet (1984) Analytical Formula
# ---------------------------------------------------------------------------

def test_2_akoun_yonnet_near_field():
    print("\n=== Test 2: Near-Field Cuboid Magnet Validation vs Akoun & Yonnet (1984) ===")
    half = (0.002, 0.002, 0.001)  # 4 mm x 4 mm x 2 mm AirPods-scale N52 magnet
    Br = 1.45  # Tesla (NdFeB N52)
    v_box, f_box = make_box_mesh(0.002, 0.002, 0.001)

    test_cases = [
        ("coaxial z=4mm (z/L=1.0)",    (0.0,    0.0, 0.004), 12.0, 1.5),
        ("coaxial z=6mm (z/L=1.5)",    (0.0,    0.0, 0.006),  2.5, 0.15),
        ("coaxial z=10mm (z/L=2.5)",   (0.0,    0.0, 0.010),  0.8, 0.02),
        ("offset dx=1.5mm z=6mm",      (0.0015, 0.0, 0.006),  3.0, 0.25),
    ]

    for label, offset, tol_o2, tol_o3 in test_cases:
        f_exact = akoun_yonnet_1984_force(half, half, offset, Br, Br)
        errs = {}
        for order in (1, 2, 3):
            cfg = Config(dt=0.01, gravity=(0.0, 0.0, 0.0), skip_all_collision=True)
            eng = Engine(cfg)
            eng.set_log_level(0)
            eng.load_mesh_from_data(v_box, f_box, body_type="ABD", transform=make_transform((0, 0, 0)), boundary_type="Fixed")
            eng.load_mesh_from_data(v_box, f_box, body_type="ABD", transform=make_transform(offset), boundary_type="Free")
            eng.add_permanent_magnet_box(0, (0, 0, 0), half, (0, 0, Br), order=order, frame="body")
            eng.add_permanent_magnet_box(1, (0, 0, 0), half, (0, 0, Br), order=order, frame="body")
            eng.finalize()
            f_sim, _, _ = eng.get_magnetic_wrench(1)
            errs[order] = np.linalg.norm(f_sim - f_exact) / np.linalg.norm(f_exact) * 100.0
        print(
            f"  {label:28s}: |F_exact|={np.linalg.norm(f_exact):.4f} N | "
            f"err(order=1)={errs[1]:.2f}% -> err(order=2, 8-pt)={errs[2]:.3f}% -> err(order=3, 27-pt)={errs[3]:.4f}%"
        )
        assert errs[2] < errs[1] * 0.15, f"order=2 should dramatically beat order=1: {errs}"
        assert errs[2] < tol_o2, f"order=2 error {errs[2]:.3f}% >= {tol_o2}%"
        assert errs[3] < tol_o3, f"order=3 error {errs[3]:.4f}% >= {tol_o3}%"

    # Also verify cylinder quadrature builder (order=2 -> 8 ring-Gauss sub-dipoles)
    cfg_cyl = Config(dt=0.01, gravity=(0.0, 0.0, 0.0), skip_all_collision=True)
    eng_cyl = Engine(cfg_cyl)
    eng_cyl.set_log_level(0)
    eng_cyl.load_mesh_from_data(v_box, f_box, body_type="ABD", transform=make_transform((0, 0, 0)), boundary_type="Fixed")
    eng_cyl.load_mesh_from_data(v_box, f_box, body_type="ABD", transform=make_transform((0, 0, 0.008)), boundary_type="Free")
    eng_cyl.add_permanent_magnet_cylinder(0, (0, 0, 0), 0.002, 0.001, (0, 0, 1), (0, 0, Br), order=2, frame="body")
    eng_cyl.add_permanent_magnet_cylinder(1, (0, 0, 0), 0.002, 0.001, (0, 0, 1), (0, 0, Br), order=2, frame="body")
    eng_cyl.finalize()
    f_cyl, t_cyl, U_cyl = eng_cyl.get_magnetic_wrench(1)
    assert eng_cyl.num_magnetic_dipoles == 16 and eng_cyl.num_magnetic_pairs == 64
    assert f_cyl[2] < -0.02 and abs(f_cyl[0]) < 1e-13 and abs(f_cyl[1]) < 1e-13 and np.linalg.norm(t_cyl) < 1e-14
    print(f"  cylinder 2x4 ring-Gauss z=8mm: Fz={f_cyl[2]:.4f} N, |F_xy|={np.hypot(f_cyl[0], f_cyl[1]):.2e} N, U={U_cyl*1e3:.4f} mJ")
    print("  PASS: Test 2")


# ---------------------------------------------------------------------------
# Test 3: AirPods Dual-Pole Snap-In, Wrong-Well Repulsion & Free-Free Coupling
# ---------------------------------------------------------------------------

def build_airpods_dock_engine(
    bud_offset=(0.0025, 0.009, 0.0015),
    bud_tilt_deg=(8.0, 0.0, -10.0),
    flip_polarity: bool = False,
    order: int = 2,
    dt: float = 0.01,
    damping: float = 0.08,
):
    cfg = Config(
        dt=dt,
        gravity=(0.0, -9.8, 0.0),
        friction_rate=0.25,
        gd_friction_rate=0.25,
        absolute_dhat=2e-4,
        newton_tol=1e-3,
        pcg_tol=1e-6,
        velocity_damping=damping,
        ground_offset=-0.05,
        magnetic_regularization=1e-4,
    )
    eng = Engine(cfg)
    eng.set_log_level(0)

    # Body 0: Fixed recessed charging-case well (floor at y=0, cavity [-8mm, 8mm])
    v_well, f_well = make_recessed_well_mesh(
        outer_hx=0.014, outer_hz=0.014,
        inner_hx=0.008, inner_hz=0.008,
        floor_y=0.0, bottom_y=-0.006, rim_y=0.007,
    )
    eng.load_mesh_from_data(v_well, f_well, body_type="ABD", transform=np.eye(4), boundary_type="Fixed")

    # Body 1: Free AirPod bud (10mm cube, mass 5.4g -> realistic AirPods Pro bud)
    bud_h = 0.005
    v_bud, f_bud = make_box_mesh(bud_h, bud_h, bud_h)
    R_bud = rot_xyz(*[math.radians(a) for a in bud_tilt_deg])
    eng.load_mesh_from_data(
        v_bud, f_bud,
        body_type="ABD",
        transform=make_transform(bud_offset, R_bud),
        boundary_type="Free",
    )
    eng.set_abd_body_mass(1, 0.0054)

    # Dual-pole N52 magnet array (like AirPods Pro magnetic keyway):
    # Two 2.5mm x 2.0mm x 2.5mm NdFeB N52 magnets at x = +-3.0 mm
    mag_half = (0.00125, 0.0010, 0.00125)
    Br_mag = 1.45  # Tesla

    # Case magnets recessed 1.5 mm below floor (y = -0.0015)
    eng.add_permanent_magnet_box(0, (-0.003, -0.0015, 0.0), mag_half, (0.0, +Br_mag, 0.0), order=order, frame="body")
    eng.add_permanent_magnet_box(0, (+0.003, -0.0015, 0.0), mag_half, (0.0, -Br_mag, 0.0), order=order, frame="body")

    # Bud magnets recessed 1.2 mm above bud bottom face (local y = -bud_h + 0.0012 = -0.0038)
    sgn = -1.0 if flip_polarity else +1.0
    eng.add_permanent_magnet_box(1, (-0.003, -0.0038, 0.0), mag_half, (0.0, +sgn * Br_mag, 0.0), order=order, frame="body")
    eng.add_permanent_magnet_box(1, (+0.003, -0.0038, 0.0), mag_half, (0.0, -sgn * Br_mag, 0.0), order=order, frame="body")

    eng.finalize()
    return eng


def test_3_airpods_docking_and_free_free():
    print("\n=== Test 3: AirPods Pro Dual-Pole Snap-In vs Wrong-Well Repulsion + Free-Free ===")

    # 3A: Correct ear / polarity, laterally offset + tilted above well
    eng_good = build_airpods_dock_engine(
        bud_offset=(0.0022, 0.0085, 0.0015),
        bud_tilt_deg=(8.0, 0.0, -10.0),
        flip_polarity=False,
        order=2,
    )
    f0_good, t0_good, U0_good = eng_good.get_magnetic_wrench(1)
    assert U0_good < 0.0 and f0_good[1] < 0.0, f"Expected attraction in 3A, got U={U0_good}, f={f0_good}"

    for _ in range(80):
        eng_good.step()

    T_good = eng_good.get_abd_body_transforms(np.array([1], dtype=np.int32))[0]
    pos_good = T_good[:3, 3]
    A_good = T_good[:3, :3].T
    R_bud0 = rot_xyz(math.radians(8.0), 0.0, math.radians(-10.0))
    R_world_good = A_good @ R_bud0
    up_cos = float(R_world_good[1, 1] / max(1e-12, np.linalg.norm(R_world_good[:, 1])))
    tilt_deg_good = math.degrees(math.acos(max(-1.0, min(1.0, up_cos))))
    v_good = eng_good.get_abd_body(1).get_vertices()
    min_y_good = float(v_good[:, 1].min())
    _, _, Uf_good = eng_good.get_magnetic_wrench(1)

    print(
        f"  [3A Correct Snap-In]  pos=({pos_good[0]*1e3:+.2f}, {pos_good[1]*1e3:+.2f}, {pos_good[2]*1e3:+.2f}) mm, "
        f"tilt={tilt_deg_good:.2f} deg, min_y={min_y_good*1e3:+.3f} mm, U={Uf_good*1e3:.3f} mJ"
    )
    assert abs(pos_good[0]) < 0.0005 and abs(pos_good[2]) < 0.0005, f"Failed to self-center: {pos_good}"
    assert tilt_deg_good < 2.0, f"Failed to upright-align: {tilt_deg_good} deg"
    assert min_y_good > -1e-6, f"Penetration into dock floor! min_y={min_y_good}"
    assert Uf_good < -1e-3, f"Expected strong magnetic lock-in energy, got {Uf_good}"

    # 3B-1: Wrong ear / flipped polarity placed coaxially above the well -> pure upward magnetic ejection!
    eng_eject = build_airpods_dock_engine(
        bud_offset=(0.0, 0.0075, 0.0),
        bud_tilt_deg=(0.0, 0.0, 0.0),
        flip_polarity=True,
        order=2,
        dt=0.005,
        damping=0.02,
    )
    f0_eject, _, U0_eject = eng_eject.get_magnetic_wrench(1)
    assert U0_eject > 0.0 and f0_eject[1] > 0.0, f"Expected repulsion in 3B-1, got U={U0_eject}, f={f0_eject}"
    peak_y_eject = 0.0075
    for _ in range(30):
        eng_eject.step()
        y_cur = float(eng_eject.get_abd_body_transforms(np.array([1], dtype=np.int32))[0, 1, 3])
        if y_cur > peak_y_eject:
            peak_y_eject = y_cur
    print(
        f"  [3B-1 Wrong-Well Eject] init f_y={f0_eject[1]:+.3f} N (vs weight {-0.0054*9.8:+.3f} N), "
        f"peak_y={peak_y_eject*1e3:.2f} mm (ejected +{(peak_y_eject-0.0075)*1e3:.2f} mm upward!)"
    )
    assert peak_y_eject > 0.011, f"Coaxial wrong-polarity bud should be repelled upward! peak_y={peak_y_eject}"

    # 3B-2: Wrong ear / flipped polarity with slight tilt -> twists/canting refusal to seat flat
    eng_bad = build_airpods_dock_engine(
        bud_offset=(0.0005, 0.0075, 0.0002),
        bud_tilt_deg=(3.0, 0.0, -3.0),
        flip_polarity=True,
        order=2,
    )
    f0_bad, _, U0_bad = eng_bad.get_magnetic_wrench(1)
    assert U0_bad > 0.0 and f0_bad[1] > 0.0, f"Expected repulsion in 3B-2, got U={U0_bad}, f={f0_bad}"
    for _ in range(40):
        eng_bad.step()
    T_bad = eng_bad.get_abd_body_transforms(np.array([1], dtype=np.int32))[0]
    pos_bad = T_bad[:3, 3]
    A_bad = T_bad[:3, :3].T
    R_bad0 = rot_xyz(math.radians(3.0), 0.0, math.radians(-3.0))
    R_w_bad = A_bad @ R_bad0
    tilt_deg_bad = math.degrees(math.acos(max(-1.0, min(1.0, float(R_w_bad[1, 1] / np.linalg.norm(R_w_bad[:, 1]))))))
    v_bad = eng_bad.get_abd_body(1).get_vertices()
    min_y_bad = float(v_bad[:, 1].min())
    _, _, Uf_bad = eng_bad.get_magnetic_wrench(1)
    print(
        f"  [3B-2 Wrong-Well Twist] final=({pos_bad[0]*1e3:+.2f}, {pos_bad[1]*1e3:+.2f}, {pos_bad[2]*1e3:+.2f}) mm, "
        f"tilt={tilt_deg_bad:.1f} deg (refuses to seat!), min_y={min_y_bad*1e3:+.3f} mm, U={Uf_bad*1e3:+.3f} mJ"
    )
    assert pos_bad[1] > pos_good[1] + 0.0015 and tilt_deg_bad > 30.0, (
        f"Perturbed wrong-well bud should twist & refuse to seat: y={pos_bad[1]}, tilt={tilt_deg_bad}"
    )
    assert min_y_bad > -1e-6, f"Penetration in wrong-well case! min_y={min_y_bad}"

    # 3C: Two movable Free magnetic cubes (exercises movable-movable cross-Hessian BCOO triplets!)
    cfg_ff = Config(
        dt=0.01,
        gravity=(0.0, 0.0, 0.0),
        friction_rate=0.2,
        absolute_dhat=2e-4,
        newton_tol=1e-3,
        pcg_tol=1e-6,
        velocity_damping=0.08,
        ground_offset=-0.1,
        magnetic_regularization=1e-4,
    )
    eng_ff = Engine(cfg_ff)
    eng_ff.set_log_level(0)
    v_c, f_c = make_box_mesh(0.004, 0.004, 0.004)
    eng_ff.load_mesh_from_data(v_c, f_c, body_type="ABD", transform=make_transform((-0.007, 0.0, 0.0)), boundary_type="Free")
    eng_ff.load_mesh_from_data(v_c, f_c, body_type="ABD", transform=make_transform((+0.007, 0.0, 0.0)), boundary_type="Free")
    eng_ff.set_abd_body_mass(0, 0.005)
    eng_ff.set_abd_body_mass(1, 0.005)
    eng_ff.add_permanent_magnet_box(0, (0, 0, 0), (0.0015, 0.0015, 0.0015), (1.45, 0.0, 0.0), order=2, frame="body")
    eng_ff.add_permanent_magnet_box(1, (0, 0, 0), (0.0015, 0.0015, 0.0015), (1.45, 0.0, 0.0), order=2, frame="body")
    eng_ff.finalize()

    for _ in range(50):
        eng_ff.step()

    T_ff = eng_ff.get_abd_body_transforms(np.array([0, 1], dtype=np.int32))
    v0 = eng_ff.get_abd_body(0).get_vertices()
    v1 = eng_ff.get_abd_body(1).get_vertices()
    gap = float(v1[:, 0].min() - v0[:, 0].max())
    sym_err = abs(T_ff[0, 0, 3] + T_ff[1, 0, 3])
    print(
        f"  [3C Free-Free Snap]   x0={T_ff[0,0,3]*1e3:+.3f} mm, x1={T_ff[1,0,3]*1e3:+.3f} mm, "
        f"face_gap={gap*1e3:+.4f} mm (>0 = 0-penetration), sym_err={sym_err:.3e} m"
    )
    assert gap > 0.0 and gap < 0.001, f"Expected tight 0-penetration contact snap, got gap={gap}"
    assert sym_err < 1e-4, f"Free-free snap broke symmetry: {sym_err}"
    print("  PASS: Test 3")


# ---------------------------------------------------------------------------
# Test 4: BatchedEngine (B-IPC) 0-ULP Determinism, Domain Randomization & Speed
# ---------------------------------------------------------------------------

def test_4_batched_bipc_determinism_dr_and_speed():
    print("\n=== Test 4: BatchedEngine (B-IPC) 0-ULP Determinism, Domain Randomization & Speed ===")

    # Template AirPods dock scene (256 heterobody dipole pairs: 16 on dock x 16 on bud)
    tmpl = build_airpods_dock_engine(
        bud_offset=(0.0022, 0.0085, 0.0015),
        bud_tilt_deg=(8.0, 0.0, -10.0),
        flip_polarity=False,
        order=2,
    )
    assert tmpl.num_magnetic_dipoles == 32
    assert tmpl.num_magnetic_pairs == 256

    # 4A: Batched B=1 vs Single-Engine equivalence + B=1 vs B=128 0-ULP bit-identity
    b1 = BatchedEngine(tmpl, num_envs=1, schedule="lockstep", use_cuda_graph=True)
    b128 = BatchedEngine(tmpl, num_envs=128, schedule="lockstep", use_cuda_graph=True)
    assert b1.num_magnetic_dipoles == 32 and b1.num_magnetic_pairs == 256

    n_steps = 30
    for _ in range(n_steps):
        tmpl.step()
    b1.step_window(n_steps, "lockstep")
    b128.step_window(n_steps, "lockstep")

    T_single = tmpl.get_abd_body_transforms(np.array([0, 1], dtype=np.int32))
    q_single = np.zeros((2, 12), dtype=np.float64)
    for b in range(2):
        q_single[b, :3] = T_single[b, :3, 3]
        q_single[b, 3:] = T_single[b, :3, :3].T.reshape(9)
    q_b1 = b1.get_abd_q_batch()[0]
    q_b128_e0 = b128.get_abd_q_batch()[0]
    q_b128_e127 = b128.get_abd_q_batch()[127]

    diff_pos_single_vs_b1 = float(np.max(np.abs(q_single[:, :3] - q_b1[:, :3])))
    diff_b1_vs_b128 = float(np.max(np.abs(q_b1 - q_b128_e0)))
    diff_e0_vs_e127 = float(np.max(np.abs(q_b128_e0 - q_b128_e127)))
    min_d128 = b128.compute_min_distance()

    # Exact friction-free magnetic single-vs-B1 equivalence (< 1e-10 on both 6x6 Fixed-Free and 9x9 Free-Free)
    max_exact_err = 0.0
    for fixed0 in (True, False):
        cfg_e = Config(dt=0.005, gravity=(0.0, -9.8, 0.0), skip_all_collision=True, newton_tol=1e-9, pcg_tol=1e-12)
        eng_e = Engine(cfg_e); eng_e.set_log_level(0)
        v_e, f_e = make_box_mesh(0.005, 0.005, 0.005)
        eng_e.load_mesh_from_data(v_e, f_e, body_type="ABD", transform=make_transform((0, 0, 0)),
                                  boundary_type="Fixed" if fixed0 else "Free")
        eng_e.load_mesh_from_data(v_e, f_e, body_type="ABD",
                                  transform=make_transform((0.003, 0.015, 0.002), rot_xyz(0.2, -0.1, 0.3)),
                                  boundary_type="Free")
        eng_e.set_abd_body_mass(1, 0.0054)
        if not fixed0:
            eng_e.set_abd_body_mass(0, 0.0054)
        eng_e.add_permanent_magnet_box(0, (0, 0, 0), (0.002, 0.001, 0.002), (0, 1.45, 0), order=2)
        eng_e.add_permanent_magnet_box(1, (0, 0, 0), (0.002, 0.001, 0.002), (0, 1.45, 0), order=2)
        eng_e.finalize()
        be = BatchedEngine(eng_e, num_envs=1, schedule="lockstep", use_cuda_graph=True)
        for _ in range(2):
            eng_e.step(); be.step_window(1, "lockstep")
        Te = eng_e.get_abd_body_transforms(np.array([0, 1], dtype=np.int32))
        qe = np.zeros((2, 12))
        for bi in range(2):
            qe[bi, :3] = Te[bi, :3, 3]; qe[bi, 3:] = Te[bi, :3, :3].T.reshape(9)
        max_exact_err = max(max_exact_err, float(np.max(np.abs(qe - be.get_abd_q_batch()[0]))))

    print(
        f"  [4A Equivalence & 0-ULP] exact_single_vs_B1={max_exact_err:.3e}, "
        f"dock_pos_diff={diff_pos_single_vs_b1*1e3:.4f}mm, "
        f"B1_vs_B128_e0={diff_b1_vs_b128:.3e} (0-ULP!), e0_vs_e127={diff_e0_vs_e127:.3e}, "
        f"min_dist={min_d128.min()*1e3:.4f} mm"
    )
    assert max_exact_err < 1e-10, f"Exact single vs B=1 magnetic mismatch: {max_exact_err}"
    assert diff_pos_single_vs_b1 < 1e-4, f"Dock snap position mismatch: {diff_pos_single_vs_b1}"
    assert diff_b1_vs_b128 == 0.0, f"B=1 vs B=128 not 0-ULP bit-identical: {diff_b1_vs_b128}"
    assert diff_e0_vs_e127 == 0.0, f"Env 0 vs Env 127 not 0-ULP bit-identical: {diff_e0_vs_e127}"
    assert float(min_d128.min()) > 0.0, f"Batched penetration detected: {min_d128.min()}"

    # 4B: Per-environment Domain Randomization (set_env_magnet_scales) + Zero Leakage
    tmpl_dr = build_airpods_dock_engine(
        bud_offset=(0.0022, 0.0085, 0.0015),
        bud_tilt_deg=(8.0, 0.0, -10.0),
        flip_polarity=False,
        order=2,
    )
    b64 = BatchedEngine(tmpl_dr, num_envs=64, schedule="refill", use_cuda_graph=True)
    scales = np.ones(64, dtype=np.float64)
    scales[0] = 0.0    # magnets OFF
    scales[1] = 0.5    # weak magnets
    scales[2] = 1.0    # nominal magnets (must match q_b1 bit-identically!)
    scales[3] = 1.5    # strong magnets (+50%)
    scales[4] = -1.0   # flipped polarity (repulsion!)
    scales[5:] = np.linspace(0.75, 1.30, 59)

    # Exercise PyTorch CUDA zero-copy path if torch is available, else NumPy
    try:
        import torch
        if torch.cuda.is_available():
            b64.set_env_magnet_scales(torch.as_tensor(scales, dtype=torch.float64, device="cuda:0"))
        else:
            b64.set_env_magnet_scales(scales)
    except ImportError:
        b64.set_env_magnet_scales(scales)

    f_dr0, t_dr0, U_dr0 = b64.get_magnetic_wrenches(1)
    assert np.linalg.norm(f_dr0[0]) == 0.0 and U_dr0[0] == 0.0
    assert abs(U_dr0[3] / U_dr0[2] - 1.5) < 1e-12
    assert abs(U_dr0[4] / U_dr0[2] + 1.0) < 1e-12

    b64.step_window(n_steps, "refill")
    q_dr = b64.get_abd_q_batch()
    leak_err = float(np.max(np.abs(q_dr[2] - q_b1)))
    x_nomag = float(q_dr[0, 1, 0])
    x_nom = float(q_dr[2, 1, 0])
    y_flip = float(q_dr[4, 1, 1])
    y_nom = float(q_dr[2, 1, 1])
    print(
        f"  [4B Domain Randomization] nominal_env2_vs_B1={leak_err:.3e} (zero leakage!), "
        f"x_off(scale=0)={x_nomag*1e3:+.2f}mm vs x_off(scale=1)={x_nom*1e3:+.2f}mm, "
        f"y(scale=-1)={y_flip*1e3:+.2f}mm vs y(scale=1)={y_nom*1e3:+.2f}mm"
    )
    assert leak_err == 0.0, f"Cross-env leakage detected under DR! err={leak_err}"
    assert abs(x_nomag) > abs(x_nom) + 0.001, "scale=0 env should NOT self-center like scale=1"
    assert y_flip > y_nom + 0.001, "scale=-1 env should be repelled/cocked higher than scale=1"

    # 4C: B=512 Throughput Benchmark (with 256 dipole pairs/env = 131,072 active pairs/step)
    B_bench = 512
    K_bench = 40
    b512 = BatchedEngine(tmpl_dr, num_envs=B_bench, schedule="refill", use_cuda_graph=True)

    # Warmup
    b512.step_window(5, "refill")
    b512.reset()

    t0 = time.perf_counter()
    b512.step_window(K_bench, "refill")
    wall_mag_ms = (time.perf_counter() - t0) * 1000.0
    st_mag = b512.last_stats
    sps_mag = (B_bench * K_bench) / (wall_mag_ms * 1e-3)
    assert st_mag.quarantined_envs == 0

    b512.reset()
    b512.set_env_magnet_scales(np.zeros(B_bench, dtype=np.float64))
    t0 = time.perf_counter()
    b512.step_window(K_bench, "refill")
    wall_nomag_ms = (time.perf_counter() - t0) * 1000.0
    sps_nomag = (B_bench * K_bench) / (wall_nomag_ms * 1e-3)

    print(
        f"  [4C B=512 Throughput] WITH magnets (256 pairs/env): {sps_mag:,.0f} env-steps/s "
        f"({wall_mag_ms/K_bench:.2f} ms/batch-step, mean_NT={st_mag.mean_newton_per_env_step:.2f}, "
        f"quarantined={st_mag.quarantined_envs}, VRAM={b512.vram_allocated_bytes/1e6:.1f} MB) | "
        f"NO magnets: {sps_nomag:,.0f} env-steps/s ({wall_nomag_ms/K_bench:.2f} ms/batch-step)"
    )
    print("  PASS: Test 4")


if __name__ == "__main__":
    test_1_fd_and_momentum()
    test_2_akoun_yonnet_near_field()
    test_3_airpods_docking_and_free_free()
    test_4_batched_bipc_determinism_dr_and_speed()
    print("\nALL VARIATIONAL MULTI-DIPOLE MAGNETICS TESTS PASSED!")
