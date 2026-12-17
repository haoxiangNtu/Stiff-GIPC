"""Unitree G1 + 20-DOF Articulated Wuji Dexterous Hand + AirPods Pro Magnetic Docking
shared asset builder, GPU batched kinematics/IK, Stiff-GIPC / BatchedEngine scene builder,
and EGL Pyrender PBR visual renderer.

Uses the real Unitree G1 29-DOF URDF/STLs and real 20-DOF Wuji Dexterous Right Hand
URDF/STLs (same robot lineage as the G1 soft-box project, upgraded to fully articulated
20-DOF Wuji fingers), paired with Stiff-GIPC's Lean-4 verified variational multi-dipole
permanent magnet engine (`V098MagneticDipoleSystem.lean`) and B-IPC `BatchedEngine`.
"""

from __future__ import annotations

import math
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import trimesh

# ---------------------------------------------------------------------------
# Local real robot asset paths (Unitree G1 + Wuji Dexterous Right Hand)
# ---------------------------------------------------------------------------

G1_URDF_PATH = os.environ.get(
    "STIFF_G1_URDF_PATH",
    "/home/ps/Downloads/BaiDuGPU/WorldModelTest/loco_papers_20261120/code/"
    "php_parkour/thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof.urdf",
)
G1_MESH_DIR = os.environ.get(
    "STIFF_G1_MESH_DIR",
    os.path.join(os.path.dirname(G1_URDF_PATH), "meshes"),
)
WUJI_URDF_PATH = os.environ.get(
    "STIFF_WUJI_URDF_PATH",
    "/home/ps/Downloads/robots/wuji_hand/wuji_hand_right.urdf",
)
WUJI_MESH_DIR = os.environ.get(
    "STIFF_WUJI_MESH_DIR",
    os.path.join(os.path.dirname(WUJI_URDF_PATH), "meshes", "right"),
)

DEFAULT_ASSET_DIR = os.environ.get(
    "STIFF_AIRPODS_ASSET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Output", "airpods_g1_wuji", "assets"),
)

# ---------------------------------------------------------------------------
# Scene & Task Geometry Constants (Z-up, native Unitree G1 standing frame)
# ---------------------------------------------------------------------------

Z_PELVIS = 0.793
Z_TABLE = 0.760  # Ergonomic workbench height right in front of G1's chest/waist

# Charging case placement on table (long axis along X via CASE_YAW=+90 deg:
#   - Front glowing status LED faces -Y (directly toward AirPod pick zone & camera)
#   - Brushed silver hinge & open curved pebble dome lid sit cleanly on +Y (far side)
#   - Right Well (+Br attract) at +X side of case; Left Well (-Br repel) at -X side
CASE_POS = np.array([0.315, -0.125, Z_TABLE], dtype=np.float64)
CASE_YAW = 0.5 * math.pi  # +90 deg around Z: local -X -> world -Y (front), local +X -> world +Y (hinge/lid)
CASE_OUTER_HX = 0.0205    # 41 mm pebble depth
CASE_OUTER_HY = 0.0420    # 84 mm pebble length
CASE_CORNER_R = 0.0170    # 17 mm generous Apple AirPods Pro rounded pebble corner radius
CASE_HEIGHT = 0.0235      # 23.5 mm rounded rim height above Z_TABLE
CASE_LID_HEIGHT = 0.0155  # 15.5 mm curved dome lid height
CASE_LID_OPEN_DEG = 110.0 # authentic AirPods Pro open lid angle
CASE_FLOOR_Z = 0.0055     # 5.5 mm solid floor above Z_TABLE (houses recessed N52 magnets)
WELL_Y_OFFSET = 0.0190    # Right Well at y_local = -19.0mm, Left Well at y_local = +19.0mm

# World-space well centers under CASE_YAW = +90 deg: (x_w, y_w) = (cx - y_loc, cy + x_loc)
RIGHT_WELL_XY = np.array([CASE_POS[0] + WELL_Y_OFFSET, CASE_POS[1]], dtype=np.float64)
LEFT_WELL_XY = np.array([CASE_POS[0] - WELL_Y_OFFSET, CASE_POS[1]], dtype=np.float64)
WELL_FLOOR_Z = Z_TABLE + CASE_FLOOR_Z  # 0.7655 m
WELL_RIM_Z = Z_TABLE + CASE_HEIGHT     # 0.7835 m

# Nominal AirPods Pro Right Earbud pick spawn on table (directly in front of open case on -Y side,
# right below G1's natural right hand; clear of case front wall by ~90 mm!)
BUD_PICK_XY = np.array([0.305, -0.235], dtype=np.float64)
ASSET_VERSION = "v3_pebble_fullcol_lean"
BUD_MASS = 0.0054        # 5.4 g (exact Apple AirPods Pro earbud mass)
BUD_HEIGHT = 0.0370      # 37 mm total height (stem 0..17mm + acoustic head 17..37mm)
BUD_GRASP_Z_LOCAL = 0.0265  # Pinch center on upper bulbous head (stem hangs cleanly below!)
BUD_SPAWN_Z_CLEAR = 0.0005  # Small initial gap above Z_TABLE (> d_hat)

# Coaxial N52 permanent magnets (remanence Br = 1.45 T, 2x2x2 Gauss-Legendre, 360-deg yaw-invariant):
#   - Right Earbud stem: +Z magnetization (+Br)
#   - Case Right Well:   +Z magnetization (+Br) -> strong attraction, radial centering & upright torque!
#   - Case Left Well:    -Z magnetization (-Br) -> strong axial repulsion & flip rejection of wrong earbud!
MAG_BR = 1.45
MAG_HALF = (0.00265, 0.00265, 0.00145)  # 5.3 x 5.3 x 2.9 mm NdFeB N52 core magnet
MAG_DX = 0.0                             # coaxial stem-centered docking magnet
MAG_CASE_Z_LOCAL = CASE_FLOOR_Z - 0.0018 # 1.8 mm below well floor (z_local = 3.7 mm)
MAG_BUD_Z_LOCAL = 0.0019                 # 1.9 mm above earbud stem bottom

# Wuji wrist-to-palm mount on G1 right_wrist_yaw_link:
# Aligns +Z_wuji -> +X_wrist, +X_wuji -> +Y_wrist, +Y_wuji -> +Z_wrist (det = +1)
PALM_MOUNT_XYZ = np.array([0.048, 0.0, 0.0], dtype=np.float64)
PALM_MOUNT_RPY = np.array([0.5 * math.pi, 0.0, 0.5 * math.pi], dtype=np.float64)

# Ordered 7 G1 right-arm joints + 20 Wuji finger joints = 27 active revolute DOFs
G1_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
G1_ARM_LINKS = [
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
]
WUJI_FINGER_JOINTS = [
    f"finger{fi}_joint{ji}" for fi in range(1, 6) for ji in range(1, 5)
]
ALL_27_JOINTS = G1_ARM_JOINTS + WUJI_FINGER_JOINTS

# Natural ergonomic right-arm reference posture (elbow comfortably bent over desk)
Q_ARM_REF = np.array([0.18, 0.04, -0.02, 0.28, -0.10, -0.20, 0.08], dtype=np.float64)


# ---------------------------------------------------------------------------
# Rigid-transform helpers
# ---------------------------------------------------------------------------

def rpy_to_mat(rpy) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mat_to_rpy(R: np.ndarray) -> np.ndarray:
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    p = math.asin(sy)
    if abs(math.cos(p)) > 1e-9:
        r = math.atan2(float(R[2, 1]), float(R[2, 2]))
        y = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        r = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        y = 0.0
    return np.array([r, p, y], dtype=np.float64)


def make_T(xyz, R=None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def rot_axis_angle_np(axis, ang: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def quat_wxyz_to_mat_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1)
    r1 = torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1)
    r2 = torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def axis_angle_mat_torch(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    K = torch.tensor(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=ang.dtype,
        device=ang.device,
    )
    s = torch.sin(ang)[..., None, None]
    c = torch.cos(ang)[..., None, None]
    I = torch.eye(3, dtype=ang.dtype, device=ang.device)
    return I + s * K + (1.0 - c) * (K @ K)


def quat_wxyz_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


# ---------------------------------------------------------------------------
# Watertight Mesh Builders (AirPods Pro Dual-Well Case & Right Earbud)
# ---------------------------------------------------------------------------

def _ensure_outward_watertight(verts: np.ndarray, faces: np.ndarray) -> trimesh.Trimesh:
    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64),
                        faces=np.asarray(faces, dtype=np.int32),
                        process=True)
    trimesh.repair.fix_normals(m)
    if m.volume < 0.0:
        m.invert()
    assert m.is_watertight, "Generated mesh must be strictly watertight!"
    assert m.volume > 0.0, f"Generated mesh must have positive volume, got {m.volume}"
    return m


def _rounded_rect_half_loop(
    hx: float,
    hy: float,
    rc: float,
    n_arc: int = 6,
    n_mid: int = 4,
    sign_y: float = -1.0,
) -> np.ndarray:
    """Ordered CCW boundary of the y <= 0 (sign_y < 0) or y >= 0 (sign_y > 0) half
    of a smooth Apple-style rounded-pebble rectangle with corner radius rc."""
    rc = min(rc, hx - 1e-4, hy - 1e-4)
    cx_c = hx - rc
    cy_c = hy - rc
    pts: List[Tuple[float, float]] = []
    if sign_y < 0.0:
        pts.append((-hx, 0.0))
        for a in np.linspace(math.pi, 1.5 * math.pi, n_arc + 1):
            pts.append((-cx_c + rc * math.cos(a), -cy_c + rc * math.sin(a)))
        for a in np.linspace(1.5 * math.pi, 2.0 * math.pi, n_arc + 1):
            pts.append((+cx_c + rc * math.cos(a), -cy_c + rc * math.sin(a)))
        pts.append((+hx, 0.0))
        for t in np.linspace(1.0, -1.0, n_mid + 2)[1:-1]:
            pts.append((t * hx, 0.0))
    else:
        pts.append((+hx, 0.0))
        for a in np.linspace(0.0, 0.5 * math.pi, n_arc + 1):
            pts.append((+cx_c + rc * math.cos(a), +cy_c + rc * math.sin(a)))
        for a in np.linspace(0.5 * math.pi, math.pi, n_arc + 1):
            pts.append((-cx_c + rc * math.cos(a), +cy_c + rc * math.sin(a)))
        pts.append((-hx, 0.0))
        for t in np.linspace(-1.0, 1.0, n_mid + 2)[1:-1]:
            pts.append((t * hx, 0.0))
    return np.asarray(pts, dtype=np.float64)


def build_airpods_case_rounded_mesh(n_arc: int = 4, n_mid: int = 2, lean_z: bool = False) -> trimesh.Trimesh:
    """100% analytically watertight smooth rounded-pebble AirPods Pro 2 Charging Case base.

    Local frame:
      - Origin at bottom-center (z=0 rests flush on desk Z_TABLE)
      - Long pebble axis along Y_local ([-42, +42]mm), depth along X_local ([-20.5, +20.5]mm)
      - Generous 17 mm rounded pebble corners + curved bottom pebble belly + beveled top lip
      - Two smooth circular chamfered charging wells:
          Right Well centered at y_local = -19.0mm
          Left  Well centered at y_local = +19.0mm
        Each well funnels smoothly from Ø24.8mm chamfered rim to Ø16.2mm stem socket at z=5.5mm.
    """
    hx, hy, rc = CASE_OUTER_HX, CASE_OUTER_HY, CASE_CORNER_R
    h, floor_z, well_y = CASE_HEIGHT, CASE_FLOOR_Z, WELL_Y_OFFSET
    n_outer_half = 2 * n_arc + 4

    def outer_ring(inset: float) -> np.ndarray:
        hxi = hx - inset
        hyi = hy - inset
        rci = max(0.002, rc - inset)
        rh = _rounded_rect_half_loop(hxi, hyi, rci, n_arc=n_arc, n_mid=n_mid, sign_y=-1.0)
        lh = _rounded_rect_half_loop(hxi, hyi, rci, n_arc=n_arc, n_mid=n_mid, sign_y=+1.0)
        return np.vstack([rh[:n_outer_half - 1], lh[:n_outer_half - 1]])

    verts: List[List[float]] = []
    faces: List[List[int]] = []
    vmap: Dict[Tuple[float, float, float], int] = {}

    def add_v(x: float, y: float, z: float) -> int:
        key = (round(float(x), 7), round(float(y), 7), round(float(z), 7))
        if key in vmap:
            return vmap[key]
        idx = len(verts)
        verts.append([float(x), float(y), float(z)])
        vmap[key] = idx
        return idx

    def add_quad(a: int, b: int, c: int, d: int):
        faces.append([a, b, c])
        faces.append([a, c, d])

    # Smooth Apple AirPods Pro curved pebble bottom & side profile
    if lean_z:
        z_profile = [
            (0.0000, 0.0068),
            (0.0045, 0.0018),
            (h - 0.0014, 0.0000),
            (h, 0.0008),
        ]
    else:
        z_profile = [
            (0.0000, 0.0072),  # flat resting pad inset 7.2 mm -> smooth curved pebble bottom
            (0.0018, 0.0042),
            (0.0048, 0.0017),
            (0.0090, 0.0003),
            (0.0155, 0.0000),  # full sleek rounded body
            (h - 0.0014, 0.0000),
            (h, 0.0008),       # subtle glossy rim chamfer
        ]
    rings = []
    for z, ins in z_profile:
        pts = outer_ring(ins)
        rings.append([add_v(p[0], p[1], z) for p in pts])
    n_out = len(rings[0])

    # Outer pebble walls
    for ri in range(len(rings) - 1):
        ra, rb = rings[ri], rings[ri + 1]
        for k in range(n_out):
            kn = (k + 1) % n_out
            add_quad(ra[k], ra[kn], rb[kn], rb[k])

    # Flat resting base cap (-Z outward)
    bot_c = add_v(0.0, 0.0, 0.0)
    rb0 = rings[0]
    for k in range(n_out):
        kn = (k + 1) % n_out
        faces.append([bot_c, rb0[kn], rb0[k]])

    # Top deck + 2 smooth circular chamfered wells (star-shaped radial quads -> zero slivers)
    top_ins = z_profile[-1][1]
    hxt, hyt, rct = hx - top_ins, hy - top_ins, max(0.002, rc - top_ins)
    for sign_y, cy_w in [(-1.0, -well_y), (+1.0, +well_y)]:
        loop = _rounded_rect_half_loop(hxt, hyt, rct, n_arc=n_arc, n_mid=n_mid, sign_y=sign_y)
        M = len(loop)
        outer_ids = [add_v(p[0], p[1], h) for p in loop]
        thetas = np.arctan2(loop[:, 1] - cy_w, loop[:, 0])
        w_spec = (
            [(h, 0.0124), (0.0165, 0.0088), (floor_z, 0.0081)]
            if lean_z else
            [
                (h, 0.0124),       # Ø24.8mm circular rim opening
                (0.0200, 0.0102),  # smooth upper chamfer bevel
                (0.0145, 0.0086),  # tapered mid-guide cone
                (floor_z, 0.0081), # Ø16.2mm circular stem socket floor
            ]
        )
        w_rings = [
            [add_v(rw * math.cos(th), cy_w + rw * math.sin(th), zw) for th in thetas]
            for zw, rw in w_spec
        ]
        rim = w_rings[0]
        for k in range(M):
            kn = (k + 1) % M
            add_quad(outer_ids[k], outer_ids[kn], rim[kn], rim[k])
        for wi in range(len(w_rings) - 1):
            wa, wb = w_rings[wi], w_rings[wi + 1]
            for k in range(M):
                kn = (k + 1) % M
                add_quad(wa[k], wa[kn], wb[kn], wb[k])
        fc = add_v(0.0, cy_w, floor_z)
        wf = w_rings[-1]
        for k in range(M):
            kn = (k + 1) % M
            faces.append([fc, wf[k], wf[kn]])

    return _ensure_outward_watertight(np.array(verts), np.array(faces))


def build_airpods_case_lid_mesh(n_arc: int = 4, lean_z: bool = False) -> trimesh.Trimesh:
    """100% analytically watertight curved rounded-pebble AirPods Pro 2 open dome lid.

    Built in the charging case local frame, hinged along the +X_local long back rim
    and tilted cleanly open to CASE_LID_OPEN_DEG (+110 deg). Loaded as a REAL Fixed
    ABD collision body (#29) in Stiff-GIPC so fingers physically collide with the lid!
    """
    hx, hy, rc = CASE_OUTER_HX, CASE_OUTER_HY, CASE_CORNER_R
    h_lid = CASE_LID_HEIGHT
    n_outer_half = 2 * n_arc + 4

    def outer_ring(inset: float) -> np.ndarray:
        hxi, hyi = hx - inset, hy - inset
        rci = max(0.002, rc - inset)
        rh = _rounded_rect_half_loop(hxi, hyi, rci, n_arc=n_arc, n_mid=2, sign_y=-1.0)
        lh = _rounded_rect_half_loop(hxi, hyi, rci, n_arc=n_arc, n_mid=2, sign_y=+1.0)
        return np.vstack([rh[:n_outer_half - 1], lh[:n_outer_half - 1]])

    if lean_z:
        z_prof = [
            (0.0000, 0.0008),
            (0.0040, 0.0000),
            (0.0115, 0.0032),
            (h_lid,  0.0098),
        ]
    else:
        z_prof = [
            (0.0000, 0.0008),  # mating lip
            (0.0022, 0.0000),  # outer sleek rim
            (0.0068, 0.0005),
            (0.0108, 0.0025),
            (0.0136, 0.0058),
            (h_lid,  0.0098),  # smooth rounded pebble crown
        ]
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    rings = []
    for z, ins in z_prof:
        pts = outer_ring(ins)
        rings.append([len(verts) + i for i in range(len(pts))])
        for p in pts:
            verts.append([float(p[0]), float(p[1]), float(z)])
    n_out = len(rings[0])
    # Slightly concave inner face + domed outer crown
    bot_c = len(verts); verts.append([0.0, 0.0, 0.0028])
    top_c = len(verts); verts.append([0.0, 0.0, h_lid + 0.0007])
    for k in range(n_out):
        kn = (k + 1) % n_out
        faces.append([bot_c, rings[0][kn], rings[0][k]])
    for ri in range(len(rings) - 1):
        ra, rb = rings[ri], rings[ri + 1]
        for k in range(n_out):
            kn = (k + 1) % n_out
            faces.append([ra[k], ra[kn], rb[kn]])
            faces.append([ra[k], rb[kn], rb[k]])
    for k in range(n_out):
        kn = (k + 1) % n_out
        faces.append([top_c, rings[-1][k], rings[-1][kn]])

    m = _ensure_outward_watertight(np.array(verts), np.array(faces))
    # Rotate around +X_local back rim hinge cleanly to +CASE_LID_OPEN_DEG
    T_shift = make_T([-hx, 0.0, 0.0])
    T_hinge = make_T([+hx, 0.0, CASE_HEIGHT + 0.0014], rpy_to_mat([0.0, math.radians(CASE_LID_OPEN_DEG), 0.0]))
    m.apply_transform(T_hinge @ T_shift)
    return m


def build_airpods_case_physics_mesh() -> trimesh.Trimesh:
    """Lean (~135 verts) watertight rounded-pebble AirPods Pro 2 Case IPC collision mesh."""
    return build_airpods_case_rounded_mesh(n_arc=3, n_mid=1, lean_z=True)


def build_airpods_case_lid_physics_mesh() -> trimesh.Trimesh:
    """Lean (~74 verts) watertight rounded-pebble AirPods Pro 2 Open Lid IPC collision mesh."""
    return build_airpods_case_lid_mesh(n_arc=3, lean_z=True)


def build_airpods_bud_physics_mesh() -> trimesh.Trimesh:
    """100% analytically watertight AirPods Pro Right Earbud collision mesh.

    Origin at bottom-center of stem (z = 0..37 mm).
      - Flat stem foot (radius 5.4mm, z=0..16mm) seats stably on table and inside 15.2mm well socket
      - Smooth neck (16..20mm) flaring to bulbous acoustic head (19mm x 21mm, z=20..33mm)
      - Rounded crown (33..37mm)
    Pinching the upper head at z=26.5mm leaves the magnetized stem hanging freely below!
    """
    n_seg = 12
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    # Sections: (z, rx, ry, y_shift)
    sections = [
        (0.0000, 0.0054, 0.0054, 0.0000),  # flat stem base (magnetic foot)
        (0.0020, 0.0055, 0.0055, 0.0000),
        (0.0155, 0.0050, 0.0050, 0.0000),  # slender cylindrical stem
        (0.0195, 0.0085, 0.0092, 0.0010),  # neck flare
        (0.0235, 0.0096, 0.0104, 0.0018),  # lower acoustic head (pinch zone)
        (0.0295, 0.0096, 0.0104, 0.0018),  # upper acoustic head (pinch zone)
        (0.0340, 0.0072, 0.0078, 0.0012),  # shoulder bevel
        (0.0370, 0.0036, 0.0040, 0.0008),  # top crown
    ]

    verts = []
    faces = []
    bot_center = 0
    verts.append([0.0, 0.0, sections[0][0]])

    ring_starts = []
    for z, rx, ry, ys in sections:
        ring_starts.append(len(verts))
        for a in angles:
            verts.append([rx * math.cos(a), ys + ry * math.sin(a), z])

    top_center = len(verts)
    verts.append([0.0, sections[-1][3], sections[-1][0]])

    # Bottom cap (-Z)
    r0 = ring_starts[0]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        faces.append([bot_center, r0 + kn, r0 + k])

    # Loft strips
    for s in range(len(sections) - 1):
        ra = ring_starts[s]
        rb = ring_starts[s + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            faces.append([ra + k, ra + kn, rb + kn])
            faces.append([ra + k, rb + kn, rb + k])

    # Top cap (+Z)
    rt = ring_starts[-1]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        faces.append([top_center, rt + k, rt + kn])

    return _ensure_outward_watertight(np.array(verts), np.array(faces))


def build_airpods_bud_visual_parts() -> Dict[str, trimesh.Trimesh]:
    """High-resolution sculptural visual parts for AirPods Pro Right Earbud (local frame)."""
    n_seg = 28
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    sections = [
        (0.0000, 0.0052, 0.0052, 0.0000),
        (0.0018, 0.0054, 0.0054, 0.0000),
        (0.0155, 0.0049, 0.0049, 0.0000),
        (0.0185, 0.0068, 0.0074, 0.0006),
        (0.0215, 0.0092, 0.0102, 0.0015),
        (0.0265, 0.0100, 0.0110, 0.0020),
        (0.0315, 0.0094, 0.0102, 0.0018),
        (0.0350, 0.0068, 0.0074, 0.0012),
        (0.0372, 0.0030, 0.0033, 0.0008),
    ]
    verts = [[0.0, 0.0, 0.0]]
    faces = []
    ring_starts = []
    for z, rx, ry, ys in sections:
        ring_starts.append(len(verts))
        for a in angles:
            verts.append([rx * math.cos(a), ys + ry * math.sin(a), z])
    top_c = len(verts)
    verts.append([0.0, sections[-1][3], sections[-1][0]])
    r0 = ring_starts[0]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        faces.append([0, r0 + kn, r0 + k])
    for s in range(len(sections) - 1):
        ra, rb = ring_starts[s], ring_starts[s + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            faces.append([ra + k, ra + kn, rb + kn])
            faces.append([ra + k, rb + kn, rb + k])
    rt = ring_starts[-1]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        faces.append([top_c, rt + k, rt + kn])
    body = _ensure_outward_watertight(np.array(verts), np.array(faces))

    # Soft translucent-white silicone ear tip protruding toward +Y (iconic AirPods Pro silhouette)
    tip = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    tip.apply_scale([0.0058, 0.0068, 0.0065])
    tip.apply_transform(make_T([0.0, 0.0115, 0.0280], rpy_to_mat([0.25, 0.0, 0.0])))

    # Dark charcoal acoustic vent grille on outer face (-Y side of head)
    vent = trimesh.creation.box(extents=[0.0036, 0.0014, 0.0065])
    vent.apply_transform(make_T([0.0, -0.0086, 0.0270]))

    # Metallic silver charging contact ring at bottom of stem
    ring = trimesh.creation.cylinder(radius=0.0055, height=0.0024, sections=24)
    ring.apply_transform(make_T([0.0, 0.0, 0.0013]))

    # Coaxial N-pole (red) magnetic docking indicator band at stem base (+Z magnetization)
    mag_n = trimesh.creation.cylinder(radius=0.0056, height=0.0016, sections=24)
    mag_n.apply_transform(make_T([0.0, 0.0, 0.0036]))
    mag_s = trimesh.creation.box(extents=[0.0018, 0.0018, 0.0010])
    mag_s.apply_transform(make_T([0.0, 0.0, 0.0006]))

    return {
        "body": body,
        "ear_tip": tip,
        "vent": vent,
        "silver_ring": ring,
        "mag_n": mag_n,
        "mag_s": mag_s,
    }


def build_airpods_case_visual_parts() -> Dict[str, trimesh.Trimesh]:
    """High-resolution smooth Apple AirPods Pro 2 Charging Case visual kit (matching IPC surfaces!)."""
    # Smooth high-resolution rounded pebble base & curved dome lid (same analytical surface as IPC!)
    base = build_airpods_case_rounded_mesh(n_arc=10, n_mid=6)
    lid = build_airpods_case_lid_mesh(n_arc=10)

    # Subtle concave inner dish inside the open lid (hollow molded AirPods Pro 2 lid interior!)
    lid_liner = build_airpods_case_lid_mesh(n_arc=8)
    # Instead of bulging ellipsoid, build a sleek recessed dark-gray inset ring inside the lid mating lip
    hx_in, hy_in, rc_in = CASE_OUTER_HX - 0.0042, CASE_OUTER_HY - 0.0048, CASE_CORNER_R - 0.0042
    n_arc_l = 8
    n_oh_l = 2 * n_arc_l + 4
    rh_l = _rounded_rect_half_loop(hx_in, hy_in, rc_in, n_arc=n_arc_l, n_mid=2, sign_y=-1.0)
    lh_l = _rounded_rect_half_loop(hx_in, hy_in, rc_in, n_arc=n_arc_l, n_mid=2, sign_y=+1.0)
    ring_in = np.vstack([rh_l[:n_oh_l - 1], lh_l[:n_oh_l - 1]])
    v_in = [[0.0, 0.0, 0.0020]] + [[float(p[0]), float(p[1]), 0.0005] for p in ring_in] + [[float(p[0]), float(p[1]), 0.0022] for p in ring_in]
    f_in = []
    n_il = len(ring_in)
    for k in range(n_il):
        kn = (k + 1) % n_il
        f_in.append([0, 1 + kn, 1 + k])
        f_in.append([1 + k, 1 + kn, 1 + n_il + kn])
        f_in.append([1 + k, 1 + n_il + kn, 1 + n_il + k])
        f_in.append([0, 1 + n_il + k, 1 + n_il + kn])
    lid_liner = trimesh.Trimesh(vertices=np.array(v_in), faces=np.array(f_in), process=True)
    trimesh.repair.fix_normals(lid_liner)
    T_shift = make_T([-CASE_OUTER_HX, 0.0, 0.0])
    T_hinge = make_T([+CASE_OUTER_HX, 0.0, CASE_HEIGHT + 0.0014], rpy_to_mat([0.0, math.radians(CASE_LID_OPEN_DEG), 0.0]))
    lid_liner.apply_transform(T_hinge @ T_shift)

    # Brushed metallic silver rounded hinge cylinder along the +X_local long back seam
    hinge = trimesh.creation.cylinder(radius=0.0024, height=0.032, sections=20)
    hinge.apply_transform(make_T([+CASE_OUTER_HX + 0.0002, 0.0, CASE_HEIGHT - 0.0005], rpy_to_mat([0.5 * math.pi, 0.0, 0.0])))

    # Metallic silver magnetic charging contact rings at bottom of each circular well
    rings = []
    for cy_w in (-WELL_Y_OFFSET, +WELL_Y_OFFSET):
        r_cyl = trimesh.creation.annulus(r_min=0.0056, r_max=0.0074, height=0.0008, sections=28)
        r_cyl.apply_transform(make_T([0.0, cy_w, CASE_FLOOR_Z + 0.0004]))
        rings.append(r_cyl)
    well_rings = trimesh.util.concatenate(rings)

    # Flush front charging status LED dot centered on the -X_local long front face
    led = trimesh.creation.icosphere(subdivisions=2, radius=0.0021)
    led.apply_transform(make_T([-CASE_OUTER_HX - 0.0001, 0.0, CASE_HEIGHT * 0.58]))

    # Magnetic polarity indicator discs on the floor of Right Well (+Z Red/Attract) & Left Well (-Z Blue/Repel)
    def pole_disc(y):
        b = trimesh.creation.cylinder(radius=0.0052, height=0.0007, sections=24)
        b.apply_transform(make_T([0.0, y, CASE_FLOOR_Z + 0.0004]))
        return b

    poles_n = pole_disc(-WELL_Y_OFFSET)  # Right Well: matching +Z polarity (Red) -> attracts Right Earbud
    poles_s = pole_disc(+WELL_Y_OFFSET)  # Left  Well: opposing -Z polarity (Blue) -> repels Right Earbud

    return {
        "base": base,
        "lid": lid,
        "lid_liner": lid_liner,
        "hinge": hinge,
        "well_rings": well_rings,
        "led": led,
        "poles_n": poles_n,
        "poles_s": poles_s,
    }


# ---------------------------------------------------------------------------
# Compact Watertight Convex-Hull Robot Collision Mesh & Unified G1+Wuji URDF
# ---------------------------------------------------------------------------

def _compact_convex_hull(mesh: trimesh.Trimesh, shrink: float = 0.96, max_verts: int = 32) -> trimesh.Trimesh:
    """Create a strictly watertight, lean convex hull (<= max_verts) for ultra-fast B-IPC."""
    hull = mesh.convex_hull
    pts = np.asarray(hull.vertices, dtype=np.float64)
    if len(pts) > max_verts:
        # Farthest-point sampling from hull vertices preserves exact 3D silhouette with few verts
        c = pts.mean(axis=0)
        sel = [int(np.argmax(np.linalg.norm(pts - c, axis=1)))]
        dmin = np.linalg.norm(pts - pts[sel[0]], axis=1)
        for _ in range(max_verts - 1):
            nxt = int(np.argmax(dmin))
            sel.append(nxt)
            dmin = np.minimum(dmin, np.linalg.norm(pts - pts[nxt], axis=1))
        hull = trimesh.points.PointCloud(pts[sel]).convex_hull
    c = hull.centroid
    v = c + (hull.vertices - c) * shrink
    out = trimesh.Trimesh(vertices=v, faces=hull.faces, process=True)
    trimesh.repair.fix_normals(out)
    if out.volume < 0.0:
        out.invert()
    assert out.is_watertight and out.volume > 0.0
    return out


def _parse_urdf_dict(path: str):
    root = ET.parse(path).getroot()
    joints = {}
    for j in root.findall("joint"):
        name = j.attrib["name"]
        jtype = j.attrib["type"]
        parent = j.find("parent").attrib["link"]
        child = j.find("child").attrib["link"]
        orig = j.find("origin")
        xyz = np.fromstring(orig.attrib.get("xyz", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
        rpy = np.fromstring(orig.attrib.get("rpy", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
        ax = j.find("axis")
        axis = np.fromstring(ax.attrib.get("xyz", "0 0 1"), sep=" ") if ax is not None else np.array([0.0, 0.0, 1.0])
        lim = j.find("limit")
        lo = float(lim.attrib.get("lower", "-3.14")) if lim is not None else -3.14
        hi = float(lim.attrib.get("upper", "3.14")) if lim is not None else 3.14
        joints[name] = dict(type=jtype, parent=parent, child=child, xyz=xyz, rpy=rpy, axis=axis, lo=lo, hi=hi)

    links = {}
    for l in root.findall("link"):
        name = l.attrib["name"]
        vis, col = [], []
        for v in l.findall("visual"):
            m = v.find("geometry/mesh")
            if m is not None:
                o = v.find("origin")
                vxyz = np.fromstring(o.attrib.get("xyz", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
                vrpy = np.fromstring(o.attrib.get("rpy", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
                vis.append((m.attrib["filename"], vxyz, vrpy))
        for c in l.findall("collision"):
            m = c.find("geometry/mesh")
            if m is not None:
                o = c.find("origin")
                cxyz = np.fromstring(o.attrib.get("xyz", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
                crpy = np.fromstring(o.attrib.get("rpy", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
                col.append((m.attrib["filename"], cxyz, crpy))
        iner = l.find("inertial")
        mass = float(iner.find("mass").attrib["value"]) if (iner is not None and iner.find("mass") is not None) else 0.05
        links[name] = dict(vis=vis, col=col, mass=mass)
    return links, joints


def ensure_assets(asset_dir: str = DEFAULT_ASSET_DIR, force: bool = False) -> Dict[str, object]:
    """Generate and cache the unified G1+Wuji URDF (28 links, 27 revolute DOFs) and
    watertight AirPods Pro Charging Case + Right Earbud meshes."""
    adir = Path(asset_dir)
    mdir = adir / "meshes"
    adir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    urdf_out = adir / "g1_wuji_airpods.urdf"
    case_obj = mdir / "airpods_case.obj"
    lid_obj = mdir / "airpods_lid.obj"
    bud_obj = mdir / "airpods_bud.obj"
    ver_stamp = adir / "asset_version.txt"
    if not ver_stamp.exists() or ver_stamp.read_text().strip() != ASSET_VERSION:
        force = True

    g1_links, g1_joints = _parse_urdf_dict(G1_URDF_PATH)
    w_links, w_joints = _parse_urdf_dict(WUJI_URDF_PATH)

    # Standing G1 torso_link world origin: pelvis (0, 0, Z_PELVIS) + waist_roll (-0.004, 0, 0.044)
    T_pelvis = make_T([0.0, 0.0, Z_PELVIS])
    T_torso = T_pelvis @ make_T(g1_joints["waist_roll_joint"]["xyz"])
    T_wrist_to_palm = make_T(PALM_MOUNT_XYZ, rpy_to_mat(PALM_MOUNT_RPY))

    # Collect link specs & joint specs (28 links, 27 revolute joints, ZERO fixed joints!)
    link_masses: Dict[str, float] = {}
    joint_specs: List[Dict[str, object]] = []

    if force or not (urdf_out.exists() and case_obj.exists() and lid_obj.exists() and bud_obj.exists()):
        # 1. AirPods Pro Rounded Pebble Case Base, Open Curved Dome Lid, & Earbud watertight IPC meshes
        build_airpods_case_physics_mesh().export(str(case_obj))
        build_airpods_case_lid_physics_mesh().export(str(lid_obj))
        build_airpods_bud_physics_mesh().export(str(bud_obj))

        # 2. Root fixed torso collision box (kept isolated in collision matrix)
        torso_mesh = trimesh.creation.box(extents=[0.16, 0.24, 0.34])
        torso_mesh.apply_transform(make_T([0.0, 0.0, 0.16]))
        torso_mesh.export(str(mdir / "torso_base_link.obj"))

        # 3. 7 G1 right-arm links (lean watertight collision hulls; visual renderer uses full STLs)
        for lname in G1_ARM_LINKS:
            vis_entries = g1_links[lname]["vis"]
            parts = []
            for fname, vxyz, vrpy in vis_entries:
                stl_p = os.path.join(G1_MESH_DIR, os.path.basename(fname))
                m = trimesh.load(stl_p, force="mesh")
                m.apply_transform(make_T(vxyz, rpy_to_mat(vrpy)))
                parts.append(m)
            if lname == "right_wrist_yaw_link":
                # Weld Wuji palm_link collision hull directly into right_wrist_yaw_link (shrink=1.00!)
                palm_stl = os.path.join(WUJI_MESH_DIR, "palm_link_collision.STL")
                pm = trimesh.load(palm_stl, force="mesh")
                pm.apply_transform(T_wrist_to_palm)
                parts.append(pm)
                comb = trimesh.util.concatenate(parts)
                hull = _compact_convex_hull(comb, shrink=1.00, max_verts=28)
            else:
                # Upper arm links are collision-isolated -> ultra-lean 8-vert OBB preserves inertia/bounds
                comb = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
                hull = comb.bounding_box_oriented.to_mesh()
            hull.export(str(mdir / f"{lname}.obj"))

        # 4. ALL 20 articulated Wuji finger links (finger1..5, link1..4) with shrink=1.00 exact visual-aligned
        #    convex hulls so rendered visual STLs NEVER protrude outside the IPC collision mesh!
        for fi in range(1, 6):
            for ji in range(1, 5):
                lname = f"finger{fi}_link{ji}"
                col_stl = os.path.join(WUJI_MESH_DIR, f"{lname}_collision.STL")
                m = trimesh.load(col_stl, force="mesh")
                if ji == 4:
                    # Merge fixed fingertip pad directly into link4 so all 5 fingertips are real IPC pads!
                    tip_j = w_joints[f"finger{fi}_tip_fixed"]
                    tip_stl = os.path.join(WUJI_MESH_DIR, f"finger{fi}_tip_link_collision.STL")
                    tm = trimesh.load(tip_stl, force="mesh")
                    tm.apply_transform(make_T(tip_j["xyz"], rpy_to_mat(tip_j["rpy"])))
                    comb = trimesh.util.concatenate([m, tm])
                    hull = _compact_convex_hull(comb, shrink=1.00, max_verts=20 if fi <= 3 else 12)
                else:
                    hull = _compact_convex_hull(m, shrink=1.00, max_verts=12 if ji == 3 else 10)
                hull.export(str(mdir / f"{lname}.obj"))
        ver_stamp.write_text(ASSET_VERSION + "\n")

    # Build kinematic spec list & write URDF XML
    link_masses["torso_base_link"] = 10.0

    # G1 right arm joints
    for jname in G1_ARM_JOINTS:
        j = g1_joints[jname]
        parent = "torso_base_link" if j["parent"] == "torso_link" else j["parent"]
        child = j["child"]
        xyz = j["xyz"].copy()
        rpy = j["rpy"].copy()
        if parent == "torso_base_link":
            # Express shoulder joint origin directly in standing world frame (torso_base_link at origin)
            T_rel = T_torso @ make_T(xyz, rpy_to_mat(rpy))
            xyz = T_rel[:3, 3]
            rpy = mat_to_rpy(T_rel[:3, :3])
        m_link = max(0.08, float(g1_links[child]["mass"]))
        if child == "right_wrist_yaw_link":
            m_link += float(w_links["palm_link"]["mass"])
        link_masses[child] = m_link
        joint_specs.append(dict(
            name=jname, parent=parent, child=child,
            xyz=xyz, rpy=rpy, axis=j["axis"], lo=j["lo"], hi=j["hi"],
        ))

    # 20 Wuji finger joints
    for fi in range(1, 6):
        for ji in range(1, 5):
            jname = f"finger{fi}_joint{ji}"
            j = w_joints[jname]
            parent = j["parent"]
            child = j["child"]
            xyz = j["xyz"].copy()
            rpy = j["rpy"].copy()
            if parent == "palm_link":
                parent = "right_wrist_yaw_link"
                T_rel = T_wrist_to_palm @ make_T(xyz, rpy_to_mat(rpy))
                xyz = T_rel[:3, 3]
                rpy = mat_to_rpy(T_rel[:3, :3])
            m_link = max(0.012, float(w_links[child]["mass"]))
            if ji == 4:
                m_link += float(w_links[f"finger{fi}_tip_link"]["mass"])
            link_masses[child] = m_link
            joint_specs.append(dict(
                name=jname, parent=parent, child=child,
                xyz=xyz, rpy=rpy, axis=j["axis"], lo=j["lo"], hi=j["hi"],
            ))

    if force or not urdf_out.exists():
        lines = ['<?xml version="1.0"?>', '<robot name="g1_wuji_airpods">']
        ordered_links = ["torso_base_link"] + [js["child"] for js in joint_specs]
        for lname in ordered_links:
            m_val = link_masses[lname]
            mesh_rel = f"meshes/{lname}.obj"
            lines.append(f'  <link name="{lname}">')
            lines.append(f'    <inertial><mass value="{m_val:.5f}"/><inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>')
            lines.append(f'    <visual><geometry><mesh filename="{mesh_rel}"/></geometry></visual>')
            lines.append(f'    <collision><geometry><mesh filename="{mesh_rel}"/></geometry></collision>')
            lines.append('  </link>')
        for js in joint_specs:
            xyz_s = " ".join(f"{v:.7f}" for v in js["xyz"])
            rpy_s = " ".join(f"{v:.7f}" for v in js["rpy"])
            ax_s = " ".join(f"{v:.6f}" for v in js["axis"])
            lines.append(f'  <joint name="{js["name"]}" type="revolute">')
            lines.append(f'    <parent link="{js["parent"]}"/>')
            lines.append(f'    <child link="{js["child"]}"/>')
            lines.append(f'    <origin xyz="{xyz_s}" rpy="{rpy_s}"/>')
            lines.append(f'    <axis xyz="{ax_s}"/>')
            lines.append(f'    <limit lower="{js["lo"]:.5f}" upper="{js["hi"]:.5f}" effort="50.0" velocity="10.0"/>')
            lines.append('  </joint>')
        lines.append('</robot>')
        urdf_out.write_text("\n".join(lines) + "\n")

    # Fingertip local points inside finger{i}_link4 (tip_fixed offset + pad center)
    tip_local_pts = {}
    for fi in range(1, 6):
        tj = w_joints[f"finger{fi}_tip_fixed"]
        # Pad center sits ~6mm past tip_fixed along +Z and ~4mm toward inner pad (+X in finger frame)
        tip_local_pts[fi] = tj["xyz"] + np.array([0.003, 0.0, 0.005], dtype=np.float64)

    return {
        "asset_dir": str(adir),
        "urdf_path": str(urdf_out),
        "case_obj": str(case_obj),
        "lid_obj": str(lid_obj),
        "bud_obj": str(bud_obj),
        "joint_specs": joint_specs,
        "link_masses": link_masses,
        "tip_local_pts": tip_local_pts,
        "T_pelvis": T_pelvis,
        "T_torso": T_torso,
        "T_wrist_to_palm": T_wrist_to_palm,
    }


# ---------------------------------------------------------------------------
# Wuji Hand 4-DOF Precision Pinch Synergy (Thumb + Index + Middle tripod)
# ---------------------------------------------------------------------------

# Verified 3-finger form-closure Wuji tripod pinch along X_wrist:
#   OPEN  (s=0.0): ALL 6 proximal/distal finger links 100% CLEAR of AirPod head (X gap [-12, +19]mm)
#   CLOSE (s=1.0): Thumb clamps -X face while Index+Middle clamp +X face symmetrically!
WUJI_Q_OPEN = np.array([
    # finger1 (Thumb): poised cleanly on -X side of AirPod head
    1.00, 0.18, 0.15, 0.10,
    # finger2 (Index): poised cleanly on +X side of AirPod head
    0.40, 0.00, 0.60, 0.40,
    # finger3 (Middle): tripod partner poised cleanly on +X side
    0.42, 0.00, 0.62, 0.40,
    # finger4 (Ring): gracefully curled clear of desk/case
    1.35, 0.00, 1.40, 1.00,
    # finger5 (Pinky): gracefully curled clear of desk/case
    1.40, 0.00, 1.45, 1.05,
], dtype=np.float64)

WUJI_Q_CLOSED = np.array([
    # finger1 (Thumb): pushes +X into -X face of AirPod head
    1.06, 0.44, 0.56, 0.46,
    # finger2 (Index): curls -X into +X face of AirPod head
    0.84, 0.00, 0.86, 0.52,
    # finger3 (Middle): tripod partner curls -X into +X face
    0.86, 0.00, 0.88, 0.52,
    # finger4 (Ring): curled clear
    1.35, 0.00, 1.40, 1.00,
    # finger5 (Pinky): curled clear
    1.40, 0.00, 1.45, 1.05,
], dtype=np.float64)


def wuji_synergy_np(
    s_close: float,
    s_thumb_opp: float = 0.0,
    s_index_trim: float = 0.0,
    s_spread: float = 0.0,
) -> np.ndarray:
    c = float(np.clip(s_close, 0.0, 1.25))
    q = WUJI_Q_OPEN + c * (WUJI_Q_CLOSED - WUJI_Q_OPEN)
    q[0] += 0.22 * s_thumb_opp
    q[1] += 0.18 * s_thumb_opp
    q[2] += 0.15 * s_thumb_opp
    q[4] += 0.20 * s_index_trim
    q[6] += 0.20 * s_index_trim
    q[8] -= 0.15 * s_index_trim
    q[5] += 0.18 * s_spread
    q[9] -= 0.18 * s_spread
    return q


def wuji_synergy_torch(
    s_close: torch.Tensor,
    s_thumb_opp: Optional[torch.Tensor] = None,
    s_index_trim: Optional[torch.Tensor] = None,
    s_spread: Optional[torch.Tensor] = None,
    q_open: Optional[torch.Tensor] = None,
    q_closed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dev, dt = s_close.device, s_close.dtype
    qo = q_open if q_open is not None else torch.as_tensor(WUJI_Q_OPEN, device=dev, dtype=dt)
    qc = q_closed if q_closed is not None else torch.as_tensor(WUJI_Q_CLOSED, device=dev, dtype=dt)
    c = s_close.clamp(0.0, 1.25).unsqueeze(-1)
    q = qo.unsqueeze(0) + c * (qc - qo).unsqueeze(0)
    if s_thumb_opp is not None:
        q[:, 0] = q[:, 0] + 0.22 * s_thumb_opp
        q[:, 1] = q[:, 1] + 0.18 * s_thumb_opp
        q[:, 2] = q[:, 2] + 0.15 * s_thumb_opp
    if s_index_trim is not None:
        q[:, 4] = q[:, 4] + 0.20 * s_index_trim
        q[:, 6] = q[:, 6] + 0.20 * s_index_trim
        q[:, 8] = q[:, 8] - 0.15 * s_index_trim
    if s_spread is not None:
        q[:, 5] = q[:, 5] + 0.18 * s_spread
        q[:, 9] = q[:, 9] - 0.18 * s_spread
    return q


# ---------------------------------------------------------------------------
# GPU Batched Kinematics & Damped-Least-Squares IK (G1 Right Arm + Wuji Hand)
# ---------------------------------------------------------------------------

class G1WujiKinematics:
    """Vectorized PyTorch FK & DLS-IK for G1's 7-DOF right arm + 20-DOF Wuji hand."""

    def __init__(self, assets: Dict[str, object], device: str = "cuda:0", dtype=torch.float32):
        self.dev = torch.device(device)
        self.dt = dtype
        T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=self.dev, dtype=self.dt)

        specs = assets["joint_specs"]
        self.joint_names = [s["name"] for s in specs]
        self.arm_specs = []
        for i in range(7):
            s = specs[i]
            self.arm_specs.append(dict(
                name=s["name"],
                xyz=T(s["xyz"]),
                R0=T(rpy_to_mat(s["rpy"])),
                axis=T(s["axis"]),
                lo=float(s["lo"]),
                hi=float(s["hi"]),
                mass=float(assets["link_masses"][s["child"]]),
            ))
        self.g_vec = T([0.0, 0.0, -9.81])
        self.finger_specs = []
        for fi in range(5):
            chain = []
            for ji in range(4):
                s = specs[7 + fi * 4 + ji]
                chain.append(dict(
                    name=s["name"],
                    xyz=T(s["xyz"]),
                    R0=T(rpy_to_mat(s["rpy"])),
                    axis=T(s["axis"]),
                    lo=float(s["lo"]),
                    hi=float(s["hi"]),
                ))
            self.finger_specs.append(chain)

        self.tip_local = [T(assets["tip_local_pts"][fi]) for fi in range(1, 6)]
        self.lo_27 = T([s["lo"] for s in specs])
        self.hi_27 = T([s["hi"] for s in specs])
        self.lo_arm = self.lo_27[:7]
        self.hi_arm = self.hi_27[:7]
        self.q_arm_ref = T(Q_ARM_REF)
        self.q_open_t = T(WUJI_Q_OPEN)
        self.q_closed_t = T(WUJI_Q_CLOSED)

        self.pinch_local = T([0.178, 0.056, 0.014])
        self.R_wrist_grasp = T(self._compute_grasp_wrist_rot(yaw_offset=0.0))

    @staticmethod
    def _compute_grasp_wrist_rot(yaw_offset: float = 0.0) -> np.ndarray:
        """Natural pronated top-down precision-pinch wrist orientation.

        With roll=-80 deg, pitch=+18 deg, yaw=+10 deg:
          - Wuji palm lies flat horizontal +88.5 mm ABOVE the desk (zero table/case collision!)
          - Thumb (+21mm), Index (+16mm), Middle (+17mm) sit at identical height dead-center on AirPod head
          - Every G1 arm joint stays > 0.70 rad inside limits!
        """
        return rpy_to_mat([0.0, 0.0, yaw_offset]) @ rpy_to_mat([math.radians(-80.0), math.radians(18.0), math.radians(10.0)])

    def arm_fk(self, q_arm: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """q_arm (B, 7) -> list of 7 (R (B,3,3), p (B,3)) world frames."""
        B = q_arm.shape[0]
        R = torch.eye(3, device=self.dev, dtype=self.dt).unsqueeze(0).expand(B, 3, 3).clone()
        p = torch.zeros((B, 3), device=self.dev, dtype=self.dt)
        frames = []
        for i, L in enumerate(self.arm_specs):
            p = p + (R @ L["xyz"].unsqueeze(-1)).squeeze(-1)
            R = R @ L["R0"] @ axis_angle_mat_torch(L["axis"], q_arm[:, i])
            frames.append((R, p))
        return frames

    def finger_fk_in_wrist(self, q_fingers: torch.Tensor):
        """q_fingers (B, 20) -> (link_frames[5][4], tips (B, 5, 3)) in wrist_yaw_link frame."""
        B = q_fingers.shape[0]
        tips = []
        all_fr = []
        for fi in range(5):
            R = torch.eye(3, device=self.dev, dtype=self.dt).unsqueeze(0).expand(B, 3, 3).clone()
            p = torch.zeros((B, 3), device=self.dev, dtype=self.dt)
            fr = []
            for ji, L in enumerate(self.finger_specs[fi]):
                p = p + (R @ L["xyz"].unsqueeze(-1)).squeeze(-1)
                R = R @ L["R0"] @ axis_angle_mat_torch(L["axis"], q_fingers[:, fi * 4 + ji])
                fr.append((R, p))
            tip_p = p + (R @ self.tip_local[fi].unsqueeze(-1)).squeeze(-1)
            tips.append(tip_p)
            all_fr.append(fr)
        return all_fr, torch.stack(tips, dim=1)

    def fingertips_world(self, q_27: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (p_wrist (B,3), R_wrist (B,3,3), tips_world (B,5,3))."""
        frames = self.arm_fk(q_27[:, :7])
        Rw, pw = frames[-1]
        _, tips_loc = self.finger_fk_in_wrist(q_27[:, 7:])
        tips_w = pw.unsqueeze(1) + torch.einsum("bij,bkj->bki", Rw, tips_loc)
        return pw, Rw, tips_w

    def pinch_pose(self, q_arm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        frames = self.arm_fk(q_arm)
        Rw, pw = frames[-1]
        p_pinch = pw + (Rw @ self.pinch_local.unsqueeze(-1)).squeeze(-1)
        return p_pinch, Rw

    def solve_arm_ik(
        self,
        q_arm_init: torch.Tensor,
        p_pinch_target: torch.Tensor,
        R_wrist_target: torch.Tensor,
        iters: int = 12,
        w_rot: float = 0.45,
        step: float = 0.78,
        lam: float = 1e-3,
        k_null: float = 0.03,
        dq_max: float = 0.25,
    ) -> torch.Tensor:
        """Batched GPU damped-least-squares IK for G1's 7-DOF right arm targeting pinch point."""
        q = q_arm_init.clone().to(device=self.dev, dtype=self.dt)
        pt = p_pinch_target.to(device=self.dev, dtype=self.dt)
        Rt = R_wrist_target.to(device=self.dev, dtype=self.dt)
        B = q.shape[0]
        I6 = torch.eye(6, device=self.dev, dtype=self.dt).unsqueeze(0)
        I7 = torch.eye(7, device=self.dev, dtype=self.dt).unsqueeze(0)
        q_ref = self.q_arm_ref.unsqueeze(0).expand(B, 7)

        for _ in range(iters):
            frames = self.arm_fk(q)
            Rw, pw = frames[-1]
            p = pw + (Rw @ self.pinch_local.unsqueeze(-1)).squeeze(-1)

            cols = []
            for (Rj, pj), L in zip(frames, self.arm_specs):
                a = (Rj @ L["axis"].unsqueeze(-1)).squeeze(-1)
                cols.append(torch.cat([torch.cross(a, p - pj, dim=-1), a], dim=-1))
            J = torch.stack(cols, dim=-1)  # (B, 6, 7)

            Re = Rt @ Rw.transpose(-1, -2)
            tr = (Re[:, 0, 0] + Re[:, 1, 1] + Re[:, 2, 2]).clamp(-1.0, 3.0)
            ang = torch.arccos(((tr - 1.0) * 0.5).clamp(-1.0, 1.0))
            wv = torch.stack([
                Re[:, 2, 1] - Re[:, 1, 2],
                Re[:, 0, 2] - Re[:, 2, 0],
                Re[:, 1, 0] - Re[:, 0, 1],
            ], dim=-1) * 0.5
            sinc_inv = torch.where(ang > 1e-6, ang / torch.sin(ang).clamp(min=1e-9), torch.ones_like(ang))
            wv = wv * sinc_inv.unsqueeze(-1)

            Jw = torch.cat([J[:, :3], w_rot * J[:, 3:]], dim=1)
            err = torch.cat([pt - p, w_rot * wv], dim=-1)
            A = Jw @ Jw.transpose(-1, -2) + lam * I6
            Jp = Jw.transpose(-1, -2) @ torch.linalg.inv(A)
            dq = step * (Jp @ err.unsqueeze(-1)).squeeze(-1)
            Nul = I7 - Jp @ Jw
            dq = dq + k_null * (Nul @ (q_ref - q).unsqueeze(-1)).squeeze(-1)
            q = (q + dq.clamp(-dq_max, dq_max)).clamp(self.lo_arm, self.hi_arm)
        return q

    def arm_gravity_feedforward(self, q_arm: torch.Tensor) -> torch.Tensor:
        """Batched GPU gravity compensation torque (B, 7) for G1 right arm + Wuji hand."""
        frames = self.arm_fk(q_arm)
        B = q_arm.shape[0]
        # Approximate link COM at midpoint to child (or +60mm along wrist for palm+fingers)
        coms = []
        masses = []
        for k in range(7):
            Rk, pk = frames[k]
            if k < 6:
                c_k = 0.5 * (pk + frames[k + 1][1])
                m_k = self.arm_specs[k]["mass"]
            else:
                c_k = pk + (Rk @ torch.tensor([0.085, 0.02, 0.0], device=self.dev, dtype=self.dt).unsqueeze(-1)).squeeze(-1)
                m_k = self.arm_specs[k]["mass"] + 0.30  # palm + 20 finger links
            coms.append(c_k)
            masses.append(m_k)
        tau = torch.zeros((B, 7), device=self.dev, dtype=self.dt)
        g = self.g_vec.unsqueeze(0).expand(B, 3)
        for j in range(7):
            Rj, pj = frames[j]
            aj = (Rj @ self.arm_specs[j]["axis"].unsqueeze(-1)).squeeze(-1)
            tq = torch.zeros((B, 3), device=self.dev, dtype=self.dt)
            for k in range(j, 7):
                tq = tq + torch.cross(coms[k] - pj, masses[k] * g, dim=-1)
            tau[:, j] = -(aj * tq).sum(dim=-1)
        return tau


# ---------------------------------------------------------------------------
# Stiff-GIPC + BatchedEngine Scene Builder
# ---------------------------------------------------------------------------

def build_g1_wuji_airpods_scene(
    num_envs: int = 2,
    dt: float = 0.01,
    asset_dir: str = DEFAULT_ASSET_DIR,
    device: str = "cuda:0",
    bud_init_xy: Optional[Tuple[float, float]] = None,
    bud_init_yaw: float = 0.0,
    hand_init_pinch_pos: Optional[np.ndarray] = None,
    hand_init_open: float = 0.0,
    mag_order: int = 2,
    use_cuda_graph: bool = True,
    use_fp32_pcg: bool = False,
    auto_sync_rl_views: bool = True,
    newton_iter_cap: int = 12,
    newton_velocity_tol: float = 0.04,
    pcg_tol: float = 3e-4,
    absolute_dhat: float = 4.5e-4,
    log_level: int = 0,
):
    """Build template SimEngine + B-IPC BatchedEngine for G1 + 20-DOF Wuji Hand + AirPods Pro.

    Returns (template_engine, batched_engine, kin, meta).
    Body layout (30 ABD bodies <= MAX_SMEM_ABD_BODIES=40, abd_is_forest=1):
      - 0:       torso_base_link (Fixed)
      - 1..7:    G1 right arm (shoulder_pitch..wrist_yaw+Wuji palm)
      - 8..27:   20 articulated Wuji finger links (finger{1..5}_link{1..4})
      - 28:      AirPods Pro Dual-Well Open Charging Case (Fixed)
      - 29:      AirPods Pro Right Earbud (Free, 5.4 g)
    """
    from stiff_physics.engine import Config, Engine
    from stiff_physics.batched import BatchedConfig, BatchedEngine

    assets = ensure_assets(asset_dir)
    kin = G1WujiKinematics(assets, device=device)

    # Solve ergonomic ready arm pose above pick location
    if hand_init_pinch_pos is None:
        hand_init_pinch_pos = np.array([BUD_PICK_XY[0], BUD_PICK_XY[1], Z_TABLE + 0.095], dtype=np.float64)
    p0_t = torch.as_tensor(hand_init_pinch_pos[None, :], device=kin.dev, dtype=kin.dt)
    R0_t = kin.R_wrist_grasp.unsqueeze(0)
    q_arm0 = kin.solve_arm_ik(kin.q_arm_ref.unsqueeze(0), p0_t, R0_t, iters=60)[0].cpu().numpy()
    q_fin0 = wuji_synergy_np(hand_init_open)
    q_init_27 = np.concatenate([q_arm0, q_fin0], axis=0)
    init_joint_dict = {name: float(q_init_27[i]) for i, name in enumerate(ALL_27_JOINTS)}

    cfg = Config(
        dt=dt,
        gravity=(0.0, 0.0, -9.81),
        ground_normal=(0.0, 0.0, 1.0),
        ground_offset=Z_TABLE,
        density=1000.0,
        friction_rate=0.45,
        gd_friction_rate=0.35,
        absolute_dhat=absolute_dhat,
        absolute_epsv=3e-4,
        newton_tol=4e-3,
        newton_velocity_tol=newton_velocity_tol,
        pcg_tol=pcg_tol,
        newton_iter_cap=newton_iter_cap,
        joint_strength_ratio=220.0,
        revolute_driving_strength_ratio=80.0,
        max_revolute_step_per_frame=0.18,
        velocity_damping=0.05,
        magnetic_regularization=1.2e-4,
        magnetic_cutoff_on=0.050,
        magnetic_cutoff_off=0.065,
    )
    eng = Engine(cfg)
    eng.set_log_level(log_level)

    # 1. Load unified G1 right-arm + 20-DOF Wuji hand URDF
    eng.load_urdf(
        assets["urdf_path"],
        scale=1.0,
        translation=(0.0, 0.0, 0.0),
        root_fixed=True,
        revolute_as_motor=True,
        initial_joint_angles=init_joint_dict,
    )

    n_robot_bodies = eng.abd_body_count
    assert n_robot_bodies == 28, f"Expected 28 robot ABD bodies, got {n_robot_bodies}"

    # Verify joint ordering and exact BFS link -> ABD body ID mapping (matching UrdfSceneImporter)
    jinfos = eng.get_all_joint_infos()
    sim_joint_names = [ji.name for ji in jinfos]
    joint_name_to_idx = {n: i for i, n in enumerate(sim_joint_names)}
    perm_our_to_eng = [joint_name_to_idx[n] for n in ALL_27_JOINTS]

    children_of: Dict[str, List[str]] = {}
    for js in assets["joint_specs"]:
        children_of.setdefault(js["parent"], []).append(js["child"])
    bfs_links: List[str] = []
    queue = ["torso_base_link"]
    while queue:
        cur = queue.pop(0)
        bfs_links.append(cur)
        for ch in children_of.get(cur, []):
            queue.append(ch)
    assert len(bfs_links) == n_robot_bodies
    link_to_body = {lname: i for i, lname in enumerate(bfs_links)}

    # Cross-check loaded body vertex counts against our BFS link mesh files!
    load_recs = eng.get_load_records()
    for lname, bid in link_to_body.items():
        m_chk = trimesh.load(os.path.join(assets["asset_dir"], "meshes", f"{lname}.obj"), force="mesh")
        assert load_recs[bid].vertex_count == len(m_chk.vertices), (
            f"BFS body mismatch on {lname} (bid={bid}): engine={load_recs[bid].vertex_count}, obj={len(m_chk.vertices)}"
        )

    # Set physical URDF masses on all robot links
    for lname, bid in link_to_body.items():
        if bid > 0:
            eng.set_abd_body_mass(bid, float(assets["link_masses"][lname]))

    # High-traction silicone fingertip pads (mu = 1.25) on distal finger links
    for fi in range(1, 6):
        bid_tip = link_to_body[f"finger{fi}_link4"]
        eng.set_body_friction(bid_tip, 1.25, ground_mu=0.45)
        bid_mid = link_to_body[f"finger{fi}_link3"]
        eng.set_body_friction(bid_mid, 0.90, ground_mu=0.40)

    # 2. Load Rounded Pebble AirPods Pro 2 Charging Case Base (Fixed ABD body #28)
    case_mesh = trimesh.load(assets["case_obj"], force="mesh")
    T_case = make_T(CASE_POS, rpy_to_mat([0.0, 0.0, CASE_YAW]))
    eng.load_mesh_from_data(
        np.asarray(case_mesh.vertices, dtype=np.float64),
        np.asarray(case_mesh.faces, dtype=np.int32),
        body_type="ABD",
        transform=T_case,
        boundary_type="Fixed",
    )
    body_case = eng.abd_body_count - 1
    eng.set_body_friction(body_case, 0.22, ground_mu=0.35)

    # 2b. Load Open Curved Dome Charging Case Lid as a REAL IPC Collision Body (Fixed ABD body #29)!
    lid_mesh = trimesh.load(assets["lid_obj"], force="mesh")
    eng.load_mesh_from_data(
        np.asarray(lid_mesh.vertices, dtype=np.float64),
        np.asarray(lid_mesh.faces, dtype=np.int32),
        body_type="ABD",
        transform=T_case,
        boundary_type="Fixed",
    )
    body_lid = eng.abd_body_count - 1
    eng.set_body_friction(body_lid, 0.22, ground_mu=0.35)

    # 3. Load AirPods Pro Right Earbud (Free ABD body #30, 5.4 g)
    bud_mesh = trimesh.load(assets["bud_obj"], force="mesh")
    bxy = BUD_PICK_XY if bud_init_xy is None else np.asarray(bud_init_xy, dtype=np.float64)
    T_bud = make_T([bxy[0], bxy[1], Z_TABLE + BUD_SPAWN_Z_CLEAR], rpy_to_mat([0.0, 0.0, bud_init_yaw]))
    eng.load_mesh_from_data(
        np.asarray(bud_mesh.vertices, dtype=np.float64),
        np.asarray(bud_mesh.faces, dtype=np.int32),
        body_type="ABD",
        transform=T_bud,
        boundary_type="Free",
    )
    body_bud = eng.abd_body_count - 1
    eng.set_abd_body_mass(body_bud, BUD_MASS)
    eng.set_body_friction(body_bud, 0.65, ground_mu=0.32)

    assert eng.abd_body_count == 31, f"Expected 31 ABD bodies (<=40), got {eng.abd_body_count}"

    # 4. FULL-HAND REAL IPC COLLISION:
    #    - ONLY torso + upper arm (bodies 0..6, >120 mm above workbench) are isolated.
    #    - ALL 21 hand bodies (Wuji palm + ALL 20 articulated links across ALL 5 fingers finger1..5)
    #      have 100% REAL IPC COLLISION ENABLED against:
    #        * body_case (Rounded Pebble Charging Case Base)
    #        * body_lid  (Open Curved Dome Charging Case Lid!)
    #        * body_bud  (AirPods Pro Earbud)
    #        * Z_TABLE   (Workbench Plane)
    #    - Only robot-robot intra-hand pairs are skipped so finger knuckles never self-jam.
    non_contact_links = ["torso_base_link"] + G1_ARM_LINKS[:6]
    isolated_set = {link_to_body[n] for n in non_contact_links}
    for b in isolated_set:
        eng.add_collision_exclusion(b, b)
        eng.add_ground_collision_skip(b)

    active_hand_bodies = [b for b in range(n_robot_bodies) if b not in isolated_set]
    assert len(active_hand_bodies) == 21, f"Expected all 21 hand bodies active, got {len(active_hand_bodies)}"
    for i, ba in enumerate(active_hand_bodies):
        for bb in active_hand_bodies[i + 1:]:
            eng.add_collision_exclusion(ba, bb)
    # Skip fixed-vs-fixed (case vs lid) & fixed-vs-ground redundant pairs
    eng.add_collision_exclusion(body_case, body_lid)
    eng.add_ground_collision_skip(body_case)
    eng.add_ground_collision_skip(body_lid)

    # 5. Attach Lean-4 Verified Coaxial N52 Permanent Magnets (order=2 -> 8 GL dipoles/magnet, 128 pairs)
    #    Right Well (y_local = -WELL_Y_OFFSET): +Z magnetization -> attracts, centers & straightens Right Earbud
    eng.add_permanent_magnet_box(
        body_case, (0.0, -WELL_Y_OFFSET, MAG_CASE_Z_LOCAL), MAG_HALF,
        (0.0, 0.0, +MAG_BR), order=mag_order, frame="body",
    )
    #    Left Well (y_local = +WELL_Y_OFFSET): -Z reversed polarity -> physically repels & rejects Right Earbud!
    eng.add_permanent_magnet_box(
        body_case, (0.0, +WELL_Y_OFFSET, MAG_CASE_Z_LOCAL), MAG_HALF,
        (0.0, 0.0, -MAG_BR), order=mag_order, frame="body",
    )
    #    AirPods Pro Right Earbud stem magnet (+Z magnetization)
    eng.add_permanent_magnet_box(
        body_bud, (0.0, 0.0, MAG_BUD_Z_LOCAL), MAG_HALF,
        (0.0, 0.0, +MAG_BR), order=mag_order, frame="body",
    )

    eng.finalize()

    # 6. Instantiate Native B-IPC BatchedEngine
    bcfg = BatchedConfig(
        num_envs=int(num_envs),
        schedule="refill",
        initial_dcd_cap=768,
        initial_ccd_cap=1536,
        initial_lr_cap=2048,
        use_cuda_graph=use_cuda_graph,
        use_fp32_pcg=use_fp32_pcg,
        auto_sync_rl_views=auto_sync_rl_views,
        cuda_device=0,
    )
    beng = BatchedEngine(eng, bcfg)
    beng.balance_abd_orthogonality(2.0)

    # Set physical implicit PD gains (crisp zero-sag G1 arm tracking + firm compliant Wuji finger grasp)
    kp_our = np.array(
        [650.0, 650.0, 460.0, 520.0, 260.0, 260.0, 260.0] + [2.4] * 20,
        dtype=np.float64,
    )
    kd_our = np.array(
        [42.0, 42.0, 30.0, 34.0, 16.0, 16.0, 16.0] + [0.18] * 20,
        dtype=np.float64,
    )
    arm_our = np.array([0.03] * 7 + [5e-4] * 20, dtype=np.float64)

    kp_eng = np.zeros(27, dtype=np.float64)
    kd_eng = np.zeros(27, dtype=np.float64)
    arm_eng = np.zeros(27, dtype=np.float64)
    for our_i, eng_i in enumerate(perm_our_to_eng):
        kp_eng[eng_i] = kp_our[our_i]
        kd_eng[eng_i] = kd_our[our_i]
        arm_eng[eng_i] = arm_our[our_i]
    beng.set_joint_pd_params(kp_eng, kd_eng, arm_eng)

    # Set clean ABD reference frames so abd_poses_tensor[e, body_bud] returns exact world (pos, quat_wxyz)
    # of bud bottom-center & orientation!
    n_total_bodies = eng.abd_body_count
    ref_pos = np.zeros((n_total_bodies, 3), dtype=np.float64)
    ref_rot = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], n_total_bodies, axis=0)
    ref_pos[body_case] = T_case[:3, 3]
    ref_rot[body_case] = T_case[:3, :3]
    ref_pos[body_lid] = T_case[:3, 3]
    ref_rot[body_lid] = T_case[:3, :3]
    ref_pos[body_bud] = T_bud[:3, 3]
    ref_rot[body_bud] = T_bud[:3, :3]
    beng.set_abd_reference_frames(ref_pos, ref_rot)
    beng.sync_rl_views_gpu()

    # Build inverse permutation (eng_i -> our_i) for reading dof_pos_tensor
    perm_eng_to_our = [0] * 27
    for our_i, eng_i in enumerate(perm_our_to_eng):
        perm_eng_to_our[eng_i] = our_i

    meta = {
        "assets": assets,
        "body_case": body_case,
        "body_lid": body_lid,
        "body_bud": body_bud,
        "link_to_body": link_to_body,
        "body_to_link": {v: k for k, v in link_to_body.items()},
        "sim_joint_names": sim_joint_names,
        "perm_our_to_eng": perm_our_to_eng,
        "perm_eng_to_our": perm_eng_to_our,
        "q_init_27": q_init_27,
        "q12_init": beng.get_abd_q_batch()[0].copy(),
        "T_case": T_case,
        "T_bud_init": T_bud,
        "active_hand_bodies": active_hand_bodies,
    }
    return eng, beng, kin, meta


def abd_q12_to_world_T(q12: np.ndarray, q12_0: np.ndarray, T_load: np.ndarray) -> np.ndarray:
    """Convert BatchedEngine abd_q[12] (COM p, row-major A) and rest q12_0 into current 4x4 world transform."""
    p = q12[:3]
    A = q12[3:12].reshape(3, 3)
    p0 = q12_0[:3]
    A0 = q12_0[3:12].reshape(3, 3)
    F = A @ np.linalg.inv(A0)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = F @ T_load[:3, :3]
    T[:3, 3] = p + F @ (T_load[:3, 3] - p0)
    return T


def compute_urdf_link_load_transforms(assets: Dict[str, object], q_init_27: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute the exact 4x4 world transforms of all 28 robot links at initial_joint_angles."""
    specs = assets["joint_specs"]
    link_T: Dict[str, np.ndarray] = {"torso_base_link": np.eye(4, dtype=np.float64)}
    for i, js in enumerate(specs):
        Tp = link_T[js["parent"]]
        Tj = make_T(js["xyz"], rpy_to_mat(js["rpy"]))
        Tr = make_T([0.0, 0.0, 0.0], rot_axis_angle_np(js["axis"], float(q_init_27[i])))
        link_T[js["child"]] = Tp @ Tj @ Tr
    return link_T


# ---------------------------------------------------------------------------
# High-Resolution EGL Pyrender PBR Renderer (Full Real Unitree G1 + Wuji STLs)
# ---------------------------------------------------------------------------

def _look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = r
    M[:3, 1] = u
    M[:3, 2] = -f
    M[:3, 3] = eye
    return M


class G1WujiAirpodsRenderer:
    """Hardware-accelerated EGL pyrender PBR renderer showing the full standing real
    Unitree G1 humanoid, articulated 20-DOF Wuji right hand, workbench, AirPods Pro
    Dual-Well Charging Case (with live LED + N/S poles), and AirPods Pro Earbud."""

    def __init__(self, meta: Dict[str, object], width: int = 720, height: int = 540):
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import pyrender

        self.pyrender = pyrender
        self.meta = meta
        self.width = width
        self.height = height
        self.assets = meta["assets"]
        self.link_load_T = compute_urdf_link_load_transforms(self.assets, meta["q_init_27"])
        self.q12_init = meta["q12_init"]
        self.T_case_load = meta["T_case"]
        self.T_bud_load = meta["T_bud_init"]
        self.link_to_body = meta["link_to_body"]
        self.body_bud = meta["body_bud"]

        self.scene = pyrender.Scene(bg_color=[0.93, 0.95, 0.98, 1.0], ambient_light=[0.36, 0.37, 0.40])

        # PBR materials
        def mat(rgba, metallic=0.1, rough=0.45, emissive=None):
            kw = dict(baseColorFactor=rgba, metallicFactor=metallic, roughnessFactor=rough)
            if emissive is not None:
                kw["emissiveFactor"] = emissive
            return pyrender.MetallicRoughnessMaterial(**kw)

        m_g1_dark = mat([0.16, 0.18, 0.21, 1.0], metallic=0.45, rough=0.38)
        m_g1_silver = mat([0.74, 0.77, 0.81, 1.0], metallic=0.55, rough=0.32)
        m_g1_accent = mat([0.24, 0.46, 0.72, 1.0], metallic=0.35, rough=0.35)
        m_wuji_palm = mat([0.20, 0.22, 0.26, 1.0], metallic=0.35, rough=0.42)
        m_wuji_link = mat([0.82, 0.84, 0.88, 1.0], metallic=0.30, rough=0.36)
        m_wuji_tip = mat([0.15, 0.56, 0.82, 1.0], metallic=0.05, rough=0.72)  # blue high-grip silicone pad
        m_table = mat([0.82, 0.78, 0.72, 1.0], metallic=0.02, rough=0.82)
        m_mat_pad = mat([0.14, 0.17, 0.22, 1.0], metallic=0.02, rough=0.90)
        m_pearl = mat([0.92, 0.94, 0.97, 1.0], metallic=0.06, rough=0.22)
        m_case_pearl = mat([0.88, 0.91, 0.95, 1.0], metallic=0.05, rough=0.24)
        m_tip_sil = mat([0.92, 0.94, 0.96, 1.0], metallic=0.00, rough=0.55)
        m_vent = mat([0.08, 0.09, 0.11, 1.0], metallic=0.20, rough=0.40)
        m_chrome = mat([0.86, 0.88, 0.91, 1.0], metallic=0.92, rough=0.14)
        m_pole_n = mat([0.88, 0.20, 0.20, 1.0], metallic=0.15, rough=0.35, emissive=[0.22, 0.02, 0.02])
        m_pole_s = mat([0.16, 0.42, 0.90, 1.0], metallic=0.15, rough=0.35, emissive=[0.02, 0.06, 0.22])
        self.m_led_amber = mat([0.95, 0.62, 0.10, 1.0], metallic=0.0, rough=0.2, emissive=[0.7, 0.35, 0.0])
        self.m_led_green = mat([0.10, 0.90, 0.35, 1.0], metallic=0.0, rough=0.2, emissive=[0.05, 0.85, 0.25])
        self.m_led_red = mat([0.95, 0.18, 0.18, 1.0], metallic=0.0, rough=0.2, emissive=[0.85, 0.08, 0.08])

        def add_tm(tm: trimesh.Trimesh, material, pose=None):
            pm = pyrender.Mesh.from_trimesh(tm, material=material, smooth=True)
            return self.scene.add(pm, pose=np.eye(4) if pose is None else pose)

        # 1. Workbench table + dark precision desk mat (mat top flush at Z_TABLE, table 2mm below -> zero z-fighting)
        table = trimesh.creation.box(extents=[0.56, 0.86, 0.036])
        add_tm(table, m_table, pose=make_T([0.42, -0.05, Z_TABLE - 0.020]))
        desk_mat = trimesh.creation.box(extents=[0.34, 0.42, 0.0022])
        add_tm(desk_mat, m_mat_pad, pose=make_T([0.31, -0.12, Z_TABLE - 0.0011]))

        # 2. Full standing Unitree G1 static body (legs, pelvis, torso, head, logo, idle left arm)
        self._add_static_g1_body(add_tm, m_g1_dark, m_g1_silver, m_g1_accent)

        # 3. Dynamic G1 right arm (7 links) + Wuji palm + 20 articulated Wuji finger links (real visual STLs!)
        self.dynamic_nodes: List[Tuple[int, np.ndarray, object]] = []  # (body_id, T_load_world, pyrender.Node)
        g1_links, _ = _parse_urdf_dict(G1_URDF_PATH)
        w_links, w_joints = _parse_urdf_dict(WUJI_URDF_PATH)
        T_w2p = self.assets["T_wrist_to_palm"]

        for lname in G1_ARM_LINKS:
            bid = self.link_to_body[lname]
            parts = []
            for fname, vxyz, vrpy in g1_links[lname]["vis"]:
                m = trimesh.load(os.path.join(G1_MESH_DIR, os.path.basename(fname)), force="mesh")
                m.apply_transform(make_T(vxyz, rpy_to_mat(vrpy)))
                parts.append(m)
            arm_m = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
            mat_use = m_g1_silver if ("elbow" in lname or "shoulder_roll" in lname) else m_g1_dark
            node = add_tm(arm_m, mat_use, pose=self.link_load_T[lname])
            self.dynamic_nodes.append((bid, self.link_load_T[lname], node))

            if lname == "right_wrist_yaw_link":
                palm_m = trimesh.load(os.path.join(WUJI_MESH_DIR, "palm_link.STL"), force="mesh")
                palm_m.apply_transform(T_w2p)
                pnode = add_tm(palm_m, m_wuji_palm, pose=self.link_load_T[lname])
                self.dynamic_nodes.append((bid, self.link_load_T[lname], pnode))

        for fi in range(1, 6):
            for ji in range(1, 5):
                lname = f"finger{fi}_link{ji}"
                bid = self.link_to_body[lname]
                fm = trimesh.load(os.path.join(WUJI_MESH_DIR, f"{lname}.STL"), force="mesh")
                fnode = add_tm(fm, m_wuji_link, pose=self.link_load_T[lname])
                self.dynamic_nodes.append((bid, self.link_load_T[lname], fnode))
                if ji == 4:
                    tj = w_joints[f"finger{fi}_tip_fixed"]
                    tm = trimesh.load(os.path.join(WUJI_MESH_DIR, f"finger{fi}_tip_link.STL"), force="mesh")
                    tm.apply_transform(make_T(tj["xyz"], rpy_to_mat(tj["rpy"])))
                    tnode = add_tm(tm, m_wuji_tip if fi <= 3 else m_wuji_palm, pose=self.link_load_T[lname])
                    self.dynamic_nodes.append((bid, self.link_load_T[lname], tnode))

        # 4. Fixed Rounded-Pebble AirPods Pro 2 Charging Case Base + Open Curved Dome Lid
        m_lid_liner = mat([0.74, 0.77, 0.82, 1.0], metallic=0.04, rough=0.45)
        cparts = build_airpods_case_visual_parts()
        add_tm(cparts["base"], m_case_pearl, pose=self.T_case_load)
        add_tm(cparts["lid"], m_case_pearl, pose=self.T_case_load)
        add_tm(cparts["lid_liner"], m_lid_liner, pose=self.T_case_load)
        add_tm(cparts["hinge"], m_chrome, pose=self.T_case_load)
        add_tm(cparts["well_rings"], m_chrome, pose=self.T_case_load)
        add_tm(cparts["poles_n"], m_pole_n, pose=self.T_case_load)
        add_tm(cparts["poles_s"], m_pole_s, pose=self.T_case_load)
        self.led_amber_node = add_tm(cparts["led"], self.m_led_amber, pose=self.T_case_load)
        self.led_green_node = add_tm(cparts["led"], self.m_led_green, pose=make_T([0, 0, -5]))
        self.led_red_node = add_tm(cparts["led"], self.m_led_red, pose=make_T([0, 0, -5]))

        # 5. Dynamic AirPods Pro Right Earbud
        bparts = build_airpods_bud_visual_parts()
        for k, mat_b in [
            ("body", m_pearl),
            ("ear_tip", m_tip_sil),
            ("vent", m_vent),
            ("silver_ring", m_chrome),
            ("mag_n", m_pole_n),
            ("mag_s", m_pole_s),
        ]:
            bnode = add_tm(bparts[k], mat_b, pose=self.T_bud_load)
            self.dynamic_nodes.append((self.body_bud, self.T_bud_load, bnode))

        # 6. Studio 3-point lighting (balanced exposure so white AirPods & recessed wells show crisp 3D relief)
        l_key = pyrender.DirectionalLight(color=[1.0, 0.98, 0.95], intensity=2.1)
        l_fill = pyrender.DirectionalLight(color=[0.84, 0.91, 1.0], intensity=1.15)
        l_rim = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=1.25)
        self.scene.add(l_key, pose=_look_at([0.90, -0.85, 1.55], [0.30, -0.14, 0.80]))
        self.scene.add(l_fill, pose=_look_at([0.05, 0.85, 1.30], [0.30, -0.14, 0.80]))
        self.scene.add(l_rim, pose=_look_at([-0.60, -0.45, 1.50], [0.25, -0.12, 0.82]))

        # Cameras (main humanoid+hand view + close-up macro view looking down into charging wells)
        self.cam_main = pyrender.PerspectiveCamera(yfov=math.radians(40.0), aspectRatio=width / height)
        self.cam_macro = pyrender.PerspectiveCamera(yfov=math.radians(28.0), aspectRatio=width / height)
        self.cam_node = self.scene.add(self.cam_main, pose=self._pose_main())

        self.renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)

    @staticmethod
    def _pose_main():
        # Elevated front-right 3/4 view looking cleanly into the open front of the rounded pebble AirPods case
        return _look_at([0.74, -0.60, 1.15], [0.24, -0.14, 0.85])

    @staticmethod
    def _pose_macro():
        # Front-elevated close-up looking cleanly into front LED, both circular wells, open dome lid & bud!
        return _look_at([0.41, -0.37, 0.935], [0.315, -0.145, 0.782])

    def _add_static_g1_body(self, add_tm, m_dark, m_silver, m_accent):
        g1_links, g1_joints = _parse_urdf_dict(G1_URDF_PATH)
        # Compute standing FK for full Unitree G1 except right_arm
        skip_links = set(G1_ARM_LINKS)
        # Natural relaxed left arm posture
        q_static = {
            "left_shoulder_pitch_joint": 0.25,
            "left_shoulder_roll_joint": 0.22,
            "left_elbow_joint": 0.65,
        }
        link_T = {"pelvis": make_T([0.0, 0.0, Z_PELVIS])}
        # BFS over G1 URDF joints
        remaining = list(g1_joints.items())
        for _ in range(15):
            nxt = []
            for jname, j in remaining:
                if j["parent"] in link_T:
                    if j["child"] in skip_links:
                        continue
                    ang = q_static.get(jname, 0.0)
                    Tr = make_T([0, 0, 0], rot_axis_angle_np(j["axis"], ang)) if j["type"] == "revolute" else np.eye(4)
                    link_T[j["child"]] = link_T[j["parent"]] @ make_T(j["xyz"], rpy_to_mat(j["rpy"])) @ Tr
                else:
                    nxt.append((jname, j))
            remaining = nxt
            if not remaining:
                break

        for lname, T_w in link_T.items():
            if lname not in g1_links:
                continue
            for fname, vxyz, vrpy in g1_links[lname]["vis"]:
                stl_p = os.path.join(G1_MESH_DIR, os.path.basename(fname))
                if not os.path.exists(stl_p):
                    continue
                m = trimesh.load(stl_p, force="mesh")
                m.apply_transform(make_T(vxyz, rpy_to_mat(vrpy)))
                if "logo" in lname:
                    mat_use = m_accent
                elif any(k in lname for k in ("torso", "head", "knee", "elbow", "pelvis")):
                    mat_use = m_silver
                else:
                    mat_use = m_dark
                add_tm(m, mat_use, pose=T_w)

    def render(self, abd_q_env: np.ndarray, camera: str = "main", led_state: str = "amber") -> np.ndarray:
        """Update all dynamic G1+Wuji+AirPod poses from abd_q (30, 12) and return RGB uint8 (H,W,3)."""
        for bid, T_load, node in self.dynamic_nodes:
            T_cur = abd_q12_to_world_T(abd_q_env[bid], self.q12_init[bid], T_load)
            self.scene.set_pose(node, T_cur)

        # Toggle charging case LED indicator
        off_T = make_T([0.0, 0.0, -5.0])
        self.scene.set_pose(self.led_amber_node, self.T_case_load if led_state == "amber" else off_T)
        self.scene.set_pose(self.led_green_node, self.T_case_load if led_state == "green" else off_T)
        self.scene.set_pose(self.led_red_node, self.T_case_load if led_state == "red" else off_T)

        if camera == "macro":
            self.cam_node.camera = self.cam_macro
            self.scene.set_pose(self.cam_node, self._pose_macro())
        else:
            self.cam_node.camera = self.cam_main
            self.scene.set_pose(self.cam_node, self._pose_main())

        color, _ = self.renderer.render(self.scene)
        return color

    def close(self):
        self.renderer.delete()


def encode_mp4_h264(frames_rgb: List[np.ndarray], out_path: str, fps: int = 30) -> None:
    """Encode a list of (H, W, 3) uint8 RGB frames into browser-playable H.264 yuv420p MP4."""
    assert len(frames_rgb) > 0
    h, w, _ = frames_rgb[0].shape
    # Ensure even dimensions for yuv420p
    h2, w2 = h - (h % 2), w - (w % 2)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames_rgb:
        proc.stdin.write(np.ascontiguousarray(fr[:h2, :w2, :3], dtype=np.uint8).tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret} writing {out_path}")


# ---------------------------------------------------------------------------
# Self-Test (verifies watertight assets, 30 ABD bodies, IK, magnetics & render)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    from PIL import Image

    print("=== G1 + 20-DOF Wuji Hand + AirPods Pro Asset & Physics Self-Test ===")
    eng, beng, kin, meta = build_g1_wuji_airpods_scene(num_envs=64, use_cuda_graph=True)
    print(f"  ABD bodies: {beng.num_abd_bodies} (<= 40), drives: {beng.num_total_drives}, "
          f"verts: {beng.num_vertices}, dipoles: {beng.num_magnetic_dipoles}, pairs: {beng.num_magnetic_pairs}")
    print(f"  VRAM allocated (B=64): {beng.vram_allocated_bytes / (1024**2):.1f} MB")

    # Verify IK reachability to pick spot & both charging wells
    for label, xy, z in [
        ("Pick Grasp", BUD_PICK_XY, Z_TABLE + BUD_GRASP_Z_LOCAL),
        ("Right Well Above", RIGHT_WELL_XY, WELL_RIM_Z + 0.025),
        ("Left Well Above", LEFT_WELL_XY, WELL_RIM_Z + 0.025),
    ]:
        pt = torch.tensor([[xy[0], xy[1], z]], device=kin.dev, dtype=kin.dt)
        q_sol = kin.solve_arm_ik(kin.q_arm_ref.unsqueeze(0), pt, kin.R_wrist_grasp.unsqueeze(0), iters=40)
        p_out, _ = kin.pinch_pose(q_sol)
        err_mm = float((p_out - pt).norm().item()) * 1e3
        print(f"  IK [{label:18s}]: err = {err_mm:.3f} mm")
        assert err_mm < 1.5, f"IK error too large: {err_mm:.2f} mm"

    # Measure B=64 stepping throughput & zero penetration
    q_init_eng = np.zeros(27, dtype=np.float64)
    for oi, ei in enumerate(meta["perm_our_to_eng"]):
        q_init_eng[ei] = meta["q_init_27"][oi]
    beng.set_drive_targets(q_init_eng)
    for _ in range(5):
        beng.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_bench = 25
    for _ in range(n_bench):
        beng.step()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1e3 / n_bench
    min_d = beng.compute_min_distance()
    print(f"  B=64 step time: {dt_ms:.2f} ms/batch-step ({64.0 / (dt_ms * 1e-3):.0f} env-steps/s), "
          f"min_dist min={min_d.min()*1e3:+.3f} mm, quarantined={int(beng.env_quarantined_tensor().sum().item())}")

    # Test magnetic wrench above Right Well vs Left Well
    bud_id = meta["body_bud"]
    poses = beng.abd_poses_tensor(sync=True).clone()
    # Env 0: bud 7mm above Right Well floor; Env 1: bud 7mm above Left Well floor
    p_test = torch.zeros((2, 7), device=kin.dev, dtype=torch.float32)
    p_test[0, :3] = torch.tensor([RIGHT_WELL_XY[0], RIGHT_WELL_XY[1], WELL_FLOOR_Z + 0.007])
    p_test[1, :3] = torch.tensor([LEFT_WELL_XY[0], LEFT_WELL_XY[1], WELL_FLOOR_Z + 0.007])
    p_test[:, 3] = 1.0  # identity quat wxyz
    beng.set_free_body_state_tensor(bud_id, env_ids=[0, 1], poses=p_test, velocities=torch.zeros((2, 6), device=kin.dev))
    F, Tq, U = beng.get_magnetic_wrenches(bud_id)
    print(f"  Right Well (z+7mm): Fz={F[0, 2]:+.4f} N, U={U[0]*1e3:+.4f} mJ (expect attract < 0)")
    print(f"  Left  Well (z+7mm): Fz={F[1, 2]:+.4f} N, U={U[1]*1e3:+.4f} mJ (expect repel   > 0)")
    assert F[0, 2] < -0.12 and U[0] < 0.0
    assert F[1, 2] > +0.12 and U[1] > 0.0

    # Render a quick verification preview image (main + macro side-by-side)
    beng.reset()
    beng.step()
    q_all = beng.get_abd_q_batch()[0]
    ren = G1WujiAirpodsRenderer(meta, width=640, height=480)
    img_main = ren.render(q_all, camera="main", led_state="amber")
    img_macro = ren.render(q_all, camera="macro", led_state="green")
    ren.close()
    preview = np.concatenate([img_main, img_macro], axis=1)
    out_png = os.path.join(os.path.dirname(DEFAULT_ASSET_DIR), "scene_preview.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    Image.fromarray(preview).save(out_png)
    print(f"  Saved visual preview -> {out_png}")
    print("PASS: G1 + Wuji + AirPods Pro self-test succeeded!")
