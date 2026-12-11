"""Unified PyTorch / DLPack Zero-Copy RL Adapter for Stiff-GIPC v0.10.0 BatchedEngine.

Provides two zero-copy GPU RL integration layers:
1. IsaacLab-compatible vectorized GPU views:
   - ``BatchedArticulationView`` (matches ``StiffGipcArticulationView``)
   - ``BatchedSoftBodyView``     (matches ``StiffGipcSoftBodyView``)
2. ``holosoma`` (MuJoCo ``WarpBackend``) drop-in physics backend:
   - ``StiffGipcHoloCore`` & ``StiffGipcHoloBackend`` + ``install()``
   - Supports both G1 29-DOF Whole-Body Humanoid Motion Tracking (``train_holo.py`` / ``eval_holo.py``)
     and G1 29-DOF + Wuji Hands + Deformable FEM Soft-Box Stuffing & Double-Press (``train_arm.py`` / ``sb_task.py``).
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Optional

import numpy as np

from .batched import BatchedEngine
from .engine import Config, Engine

# Drop-in module globals expected by holosoma's rpl_mortar.py & softbox_env.py bridges
PHP: dict = {}
SOFTBOX: dict = {}
CONTROL_TERM = None


# ============================================================================
# 1. Vectorized GPU Quaternion & Geometry Utilities
# ============================================================================


def quat_rotate_wxyz(q_wxyz, v):
    """Rotate 3D vectors ``v [..., 3]`` by unit quaternions ``q_wxyz [..., 4]`` on GPU."""
    import torch

    w = q_wxyz[..., 0:1]
    xyz = q_wxyz[..., 1:4]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_rotate_inv_wxyz(q_wxyz, v):
    """Rotate 3D vectors ``v [..., 3]`` by inverse of unit quaternions ``q_wxyz [..., 4]`` on GPU."""
    import torch

    w = q_wxyz[..., 0:1]
    xyz = -q_wxyz[..., 1:4]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def _box_grid_mesh(lo, hi, nx: int = 1, ny: int = 1, nz: int = 1):
    """Closed outward-oriented watertight triangle mesh of box [lo, hi] subdivided (nx, ny, nz)."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    xs = np.linspace(lo[0], hi[0], nx + 1)
    ys = np.linspace(lo[1], hi[1], ny + 1)
    zs = np.linspace(lo[2], hi[2], nz + 1)
    idx_map = {}
    verts = []
    faces = []

    def vid(i, j, k):
        key = (i, j, k)
        v = idx_map.get(key)
        if v is None:
            v = len(verts)
            idx_map[key] = v
            verts.append((xs[i], ys[j], zs[k]))
        return v

    def quad(a, b, c, d):
        faces.append((a, b, c))
        faces.append((a, c, d))

    for i in range(nx):
        for j in range(ny):
            quad(vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0))
            quad(vid(i, j, nz), vid(i + 1, j, nz), vid(i + 1, j + 1, nz), vid(i, j + 1, nz))
    for i in range(nx):
        for k in range(nz):
            quad(vid(i, 0, k), vid(i + 1, 0, k), vid(i + 1, 0, k + 1), vid(i, 0, k + 1))
            quad(vid(i, ny, k), vid(i, ny, k + 1), vid(i + 1, ny, k + 1), vid(i + 1, ny, k))
    for j in range(ny):
        for k in range(nz):
            quad(vid(0, j, k), vid(0, j, k + 1), vid(0, j + 1, k + 1), vid(0, j + 1, k))
            quad(vid(nx, j, k), vid(nx, j + 1, k), vid(nx, j + 1, k + 1), vid(nx, j, k + 1))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _uv_capsule_or_sphere(radius: float, half_height: float = 0.0, n_lon: int = 8, n_hemi: int = 3):
    """Closed outward-oriented watertight triangle mesh for capsule (axis=+Z) or sphere."""
    r = max(float(radius), 1.0e-4)
    hh = max(float(half_height), 0.0)

    verts = [(0.0, 0.0, -hh - r)]  # 0: south pole
    rings = []

    # Southern hemisphere (-pi/2 .. 0)
    for k in range(1, n_hemi + 1):
        lat = -0.5 * math.pi + (0.5 * math.pi * k) / n_hemi
        z = -hh + r * math.sin(lat)
        rc = r * math.cos(lat)
        ring = []
        for j in range(n_lon):
            phi = (2.0 * math.pi * j) / n_lon
            ring.append(len(verts))
            verts.append((rc * math.cos(phi), rc * math.sin(phi), z))
        rings.append(ring)

    # Cylinder equator / northern hemisphere (0 .. +pi/2)
    start_k = 0 if hh > 1.0e-7 else 1
    for k in range(start_k, n_hemi):
        lat = (0.5 * math.pi * k) / n_hemi
        z = hh + r * math.sin(lat)
        rc = r * math.cos(lat)
        ring = []
        for j in range(n_lon):
            phi = (2.0 * math.pi * j) / n_lon
            ring.append(len(verts))
            verts.append((rc * math.cos(phi), rc * math.sin(phi), z))
        rings.append(ring)

    north_idx = len(verts)
    verts.append((0.0, 0.0, hh + r))

    faces = []
    first_ring = rings[0]
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((0, first_ring[jn], first_ring[j]))

    for r_i in range(len(rings) - 1):
        ra = rings[r_i]
        rb = rings[r_i + 1]
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append((ra[j], ra[jn], rb[jn]))
            faces.append((ra[j], rb[jn], rb[j]))

    last_ring = rings[-1]
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append((last_ring[j], last_ring[jn], north_idx))

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _dummy_tet_surface(center, half: float = 0.003):
    """Tiny 4-triangle closed tetrahedron for collisionless virtual kinematic links."""
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    h = float(half)
    verts = np.array(
        [
            [cx + h, cy + h, cz + h],
            [cx - h, cy - h, cz + h],
            [cx - h, cy + h, cz - h],
            [cx + h, cy - h, cz - h],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    return verts, faces


def _ensure_outward_winding(verts: np.ndarray, faces: np.ndarray):
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    vol6 = float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum())
    if vol6 < 0.0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def _merge_mesh_parts(parts):
    v_list = []
    f_list = []
    off = 0
    for v, f in parts:
        v, f = _ensure_outward_winding(v, f)
        v_list.append(v)
        f_list.append(f + off)
        off += v.shape[0]
    return np.concatenate(v_list, axis=0), np.concatenate(f_list, axis=0)


# ============================================================================
# 2. IsaacLab Vectorized GPU Zero-Copy Views
# ============================================================================


class BatchedArticulationView:
    """100% GPU zero-copy vectorized IsaacLab articulation view backed by ``BatchedEngine``."""

    def __init__(
        self,
        batched_engine: BatchedEngine,
        *,
        root_body_id: int = 0,
        link_body_ids: Optional[list[int]] = None,
        joint_names: Optional[list[str]] = None,
        body_names: Optional[list[str]] = None,
        env_origins=None,
        is_fixed_base: bool = False,
    ):
        import torch

        self._beng = batched_engine
        self._device = f"cuda:{self._beng.cuda_device}"
        self._root_body_id = int(root_body_id)
        if link_body_ids is None:
            self._link_ids = list(range(self._beng.num_abd_bodies))
        else:
            self._link_ids = [int(i) for i in link_body_ids]
        self._link_ids_t = torch.tensor(self._link_ids, dtype=torch.long, device=self._device)
        self._is_fixed_base = bool(is_fixed_base)

        nd = self._beng.num_total_drives
        self._joint_names = list(joint_names) if joint_names is not None else [f"joint_{i}" for i in range(nd)]
        self._body_names = (
            list(body_names) if body_names is not None else [f"link_{i}" for i in range(len(self._link_ids))]
        )

        if env_origins is not None:
            self._env_origins = torch.as_tensor(env_origins, dtype=torch.float32, device=self._device).reshape(
                self._beng.num_envs, 3
            )
        else:
            self._env_origins = None

        self._kp = np.zeros(nd, dtype=np.float64)
        self._kd = np.zeros(nd, dtype=np.float64)
        self._armature = np.zeros(nd, dtype=np.float64)
        self._use_pd = False

    @property
    def count(self) -> int:
        return self._beng.num_envs

    @property
    def is_fixed_base(self) -> bool:
        return self._is_fixed_base

    @property
    def joint_dof_count(self) -> int:
        return self._beng.num_total_drives

    @property
    def link_count(self) -> int:
        return len(self._link_ids)

    @property
    def joint_dof_names(self) -> list[str]:
        return self._joint_names

    @property
    def body_names(self) -> list[str]:
        return self._body_names

    def get_root_transforms(self):
        poses = self._beng.abd_poses_tensor()[:, self._root_body_id]
        if self._env_origins is not None:
            poses = poses.clone()
            poses[:, :3] += self._env_origins
        return poses

    def get_root_velocities(self):
        return self._beng.abd_velocities_tensor()[:, self._root_body_id]

    def set_root_transforms(self, poses, indices=None) -> None:
        import torch

        p = torch.as_tensor(poses, dtype=torch.float32, device=self._device)
        if self._env_origins is not None:
            p = p.clone()
            orig = self._env_origins if indices is None else self._env_origins[indices]
            if p.shape[0] == self.count and indices is not None:
                p[indices, :3] -= orig
            else:
                p[:, :3] -= orig
        indexed_by_env = indices is not None and p.shape[0] == self.count
        q_cur = self._beng.dof_pos_tensor()
        qd_cur = self._beng.dof_vel_tensor()
        q_sub = q_cur if (indices is None or indexed_by_env) else q_cur[indices]
        qd_sub = qd_cur if (indices is None or indexed_by_env) else qd_cur[indices]
        self._beng.set_articulation_state_tensor(
            indices,
            root_poses=p,
            dof_pos=q_sub,
            dof_vel=qd_sub,
            root_body_id=self._root_body_id,
            indexed_by_env_id=indexed_by_env,
        )
        self._beng.sync_rl_views_gpu()

    def set_root_velocities(self, velocities, indices=None) -> None:
        import torch

        v = torch.as_tensor(velocities, dtype=torch.float32, device=self._device)
        indexed_by_env = indices is not None and v.shape[0] == self.count
        rp_cur = self._beng.abd_poses_tensor()[:, self._root_body_id]
        q_cur = self._beng.dof_pos_tensor()
        qd_cur = self._beng.dof_vel_tensor()
        if indices is not None and not indexed_by_env:
            rp_cur = rp_cur[indices]
            q_cur = q_cur[indices]
            qd_cur = qd_cur[indices]
        self._beng.set_articulation_state_tensor(
            indices,
            root_poses=rp_cur,
            root_velocities=v,
            dof_pos=q_cur,
            dof_vel=qd_cur,
            root_body_id=self._root_body_id,
            indexed_by_env_id=indexed_by_env,
        )
        self._beng.sync_rl_views_gpu()

    def get_link_transforms(self):
        poses = self._beng.abd_poses_tensor()[:, self._link_ids_t]
        if self._env_origins is not None:
            poses = poses.clone()
            poses[:, :, :3] += self._env_origins.unsqueeze(1)
        return poses

    def get_link_velocities(self):
        return self._beng.abd_velocities_tensor()[:, self._link_ids_t]

    def get_joint_positions(self):
        return self._beng.dof_pos_tensor()

    def get_joint_velocities(self):
        return self._beng.dof_vel_tensor()

    def set_joint_positions(self, positions, indices=None) -> None:
        import torch

        q = torch.as_tensor(positions, dtype=torch.float32, device=self._device)
        indexed_by_env = indices is not None and q.shape[0] == self.count
        rp = None if self._is_fixed_base else self._beng.abd_poses_tensor()[:, self._root_body_id]
        rv = None if self._is_fixed_base else self._beng.abd_velocities_tensor()[:, self._root_body_id]
        qd = self._beng.dof_vel_tensor()
        if indices is not None and not indexed_by_env:
            if rp is not None:
                rp = rp[indices]
                rv = rv[indices]
            qd = qd[indices]
        self._beng.set_articulation_state_tensor(
            indices,
            root_poses=rp,
            root_velocities=rv,
            dof_pos=q,
            dof_vel=qd,
            root_body_id=self._root_body_id,
            indexed_by_env_id=indexed_by_env,
        )
        self._beng.sync_rl_views_gpu()

    def set_joint_velocities(self, velocities, indices=None) -> None:
        import torch

        qd = torch.as_tensor(velocities, dtype=torch.float32, device=self._device)
        indexed_by_env = indices is not None and qd.shape[0] == self.count
        rp = None if self._is_fixed_base else self._beng.abd_poses_tensor()[:, self._root_body_id]
        rv = None if self._is_fixed_base else self._beng.abd_velocities_tensor()[:, self._root_body_id]
        q = self._beng.dof_pos_tensor()
        if indices is not None and not indexed_by_env:
            if rp is not None:
                rp = rp[indices]
                rv = rv[indices]
            q = q[indices]
        self._beng.set_articulation_state_tensor(
            indices,
            root_poses=rp,
            root_velocities=rv,
            dof_pos=q,
            dof_vel=qd,
            root_body_id=self._root_body_id,
            indexed_by_env_id=indexed_by_env,
        )
        self._beng.sync_rl_views_gpu()

    def set_joint_stiffnesses(self, kp, indices=None) -> None:
        arr = np.asarray(kp.detach().cpu().numpy() if hasattr(kp, "detach") else kp, dtype=np.float64)
        self._kp[:] = arr[0] if arr.ndim == 2 else arr
        self._use_pd = True
        self._beng.set_joint_pd_params(self._kp, self._kd, self._armature)

    def set_joint_dampings(self, kd, indices=None) -> None:
        arr = np.asarray(kd.detach().cpu().numpy() if hasattr(kd, "detach") else kd, dtype=np.float64)
        self._kd[:] = arr[0] if arr.ndim == 2 else arr
        self._use_pd = True
        self._beng.set_joint_pd_params(self._kp, self._kd, self._armature)

    def set_joint_armatures(self, armature, indices=None) -> None:
        arr = np.asarray(
            armature.detach().cpu().numpy() if hasattr(armature, "detach") else armature, dtype=np.float64
        )
        self._armature[:] = arr[0] if arr.ndim == 2 else arr
        self._use_pd = True
        self._beng.set_joint_pd_params(self._kp, self._kd, self._armature)

    def set_joint_position_targets(self, targets, indices=None) -> None:
        import torch

        t = torch.as_tensor(targets, dtype=torch.float32, device=self._device)
        if indices is not None and t.shape[0] != self.count:
            full = self._beng.dof_pos_tensor().clone()
            full[indices] = t
            t = full
        if self._use_pd:
            self._beng.set_pd_targets_tensor(t)
        else:
            self._beng.set_drive_targets_tensor(t)

    def set_joint_targets(self, targets, qd_targets=None, torque_bias=None) -> None:
        if self._use_pd or qd_targets is not None or torque_bias is not None:
            self._beng.set_pd_targets_tensor(targets, qd_targets=qd_targets, torque_bias=torque_bias)
        else:
            self._beng.set_drive_targets_tensor(targets)


class BatchedSoftBodyView:
    """100% GPU zero-copy vectorized IsaacLab soft-body view backed by ``BatchedEngine``."""

    def __init__(
        self,
        batched_engine: BatchedEngine,
        *,
        local_fem_offset: int = 0,
        local_fem_count: int = -1,
        num_elements: int = 0,
        env_origins=None,
    ):
        import torch

        self._beng = batched_engine
        self._device = f"cuda:{self._beng.cuda_device}"
        nfv = self._beng.num_fem_vertices
        self._off = max(0, int(local_fem_offset))
        self._cnt = (nfv - self._off) if local_fem_count < 0 else min(int(local_fem_count), nfv - self._off)
        self._num_elems = int(num_elements)
        if env_origins is not None:
            self._env_origins = torch.as_tensor(env_origins, dtype=torch.float32, device=self._device).reshape(
                self._beng.num_envs, 1, 3
            )
        else:
            self._env_origins = None

    @property
    def count(self) -> int:
        return self._beng.num_envs

    @property
    def max_sim_vertices_per_body(self) -> int:
        return self._cnt

    @property
    def max_sim_elements_per_body(self) -> int:
        return self._num_elems

    @property
    def max_vertices_per_body(self) -> int:
        return self._cnt

    @property
    def max_elements_per_body(self) -> int:
        return self._num_elems

    def get_sim_nodal_positions(self):
        pos = self._beng.fem_positions_tensor()[:, self._off : self._off + self._cnt]
        if self._env_origins is not None:
            return pos + self._env_origins
        return pos

    def get_sim_nodal_velocities(self):
        return self._beng.fem_velocities_tensor()[:, self._off : self._off + self._cnt]

    def set_sim_nodal_positions(self, positions, indices=None) -> None:
        import torch

        p = torch.as_tensor(positions, dtype=torch.float32, device=self._device)
        indexed_by_env = indices is not None and p.shape[0] == self.count
        if self._env_origins is not None:
            p = p.clone()
            orig = self._env_origins if (indices is None or indexed_by_env) else self._env_origins[indices]
            p -= orig
        v_cur = self._beng.fem_velocities_tensor()[:, self._off : self._off + self._cnt]
        if indices is not None and not indexed_by_env:
            v_cur = v_cur[indices]
        self._beng.set_fem_state_tensor(
            indices,
            positions=p,
            velocities=v_cur,
            local_fem_offset=self._off,
            local_fem_count=self._cnt,
            indexed_by_env_id=indexed_by_env,
        )
        self._beng.sync_rl_views_gpu()

    def set_sim_nodal_velocities(self, velocities, indices=None) -> None:
        import torch

        v = torch.as_tensor(velocities, dtype=torch.float32, device=self._device)
        indexed_by_env = indices is not None and v.shape[0] == self.count
        p_cur = self._beng.fem_positions_tensor()[:, self._off : self._off + self._cnt]
        if indices is not None and not indexed_by_env:
            p_cur = p_cur[indices]
        self._beng.set_fem_state_tensor(
            indices,
            positions=p_cur,
            velocities=v,
            local_fem_offset=self._off,
            local_fem_count=self._cnt,
            indexed_by_env_id=indexed_by_env,
        )
        self._beng.sync_rl_views_gpu()

    def get_sim_kinematic_targets(self):
        import torch

        pos = self.get_sim_nodal_positions()
        out = torch.ones((self.count, self._cnt, 4), dtype=torch.float32, device=self._device)
        out[..., :3] = pos
        return out

    def set_sim_kinematic_targets(self, targets, indices=None) -> None:
        self.set_sim_nodal_positions(targets[..., :3], indices=indices)


# ============================================================================
# 3. Drop-In holosoma (MuJoCo WarpBackend) Bridge for G1 Soft-Box & WBT Tracking
# ============================================================================


def _mj_pair_rule(mm, friction0, gi: int, gj: int, explicit: dict, bi: int, bj: int, real: bool = True):
    """Exact MuJoCo pair contact filter & friction rule."""
    import mujoco

    key = (min(gi, gj), max(gi, gj))
    if real and key in explicit:
        dim, mu = explicit[key]
        return True, (0.0 if dim == 1 else float(mu))

    wi, wj = int(mm.body_weldid[bi]), int(mm.body_weldid[bj])
    allow = bool(
        (mm.geom_contype[gi] & mm.geom_conaffinity[gj]) or (mm.geom_contype[gj] & mm.geom_conaffinity[gi])
    )
    if not allow and os.environ.get("MORTAR_FORCE_SELF_COLLIDE", "0") == "1":
        if bi > 0 and bj > 0 and int(mm.body_rootid[bi]) == int(mm.body_rootid[bj]):
            ni = mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, bi) or ""
            nj = mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, bj) or ""
            arm_i = any(k in ni for k in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist"))
            arm_j = any(k in nj for k in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist"))
            if arm_i or arm_j:
                allow = True
    if wi == wj:
        allow = False
    if wi != 0 and wj != 0 and (
        int(mm.body_weldid[mm.body_parentid[wi]]) == wj or int(mm.body_weldid[mm.body_parentid[wj]]) == wi
    ):
        allow = False
    if ((min(bi, bj) << 16) + max(bi, bj)) in set(map(int, mm.exclude_signature)):
        allow = False

    pi, pj = int(mm.geom_priority[gi]), int(mm.geom_priority[gj])
    winner = gi if pi > pj else gj
    dim = max(int(mm.geom_condim[gi]), int(mm.geom_condim[gj])) if pi == pj else int(mm.geom_condim[winner])
    mu = max(float(friction0[gi]), float(friction0[gj])) if pi == pj else float(friction0[winner])
    return allow, (0.0 if dim == 1 else mu)


def _hulls_overlap_gjk_approx(pts_a: np.ndarray, pts_b: np.ndarray, margin: float = 1.5e-3) -> bool:
    """Conservative separating-plane overlap test between two convex point sets."""
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return False
    if (pts_a.max(0) + margin < pts_b.min(0)).any() or (pts_b.max(0) + margin < pts_a.min(0)).any():
        return False
    try:
        from scipy.optimize import linprog

        # Attempt to find separating plane n.x + d: n.a + d <= -margin, n.b + d >= +margin
        na, nb = pts_a.shape[0], pts_b.shape[0]
        A_ub = np.vstack(
            [
                np.hstack([pts_a, np.ones((na, 1))]),
                np.hstack([-pts_b, -np.ones((nb, 1))]),
            ]
        )
        b_ub = np.full(na + nb, -margin, dtype=np.float64)
        bounds = [(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), (None, None)]
        res = linprog(np.zeros(4), A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.success and np.linalg.norm(res.x[:3]) > 1.0e-6:
            return False
        return True
    except Exception:
        return False


class StiffGipcHoloCore:
    """Stiff-GIPC v0.10.0 BatchedEngine dynamics core behind holosoma's MuJoCo WarpBackend."""

    def __init__(self, backend):
        import mujoco
        import torch
        from holosoma.utils.path import resolve_asset_path

        t0 = time.perf_counter()
        self.backend = backend
        mm = backend.model
        self.mm = mm
        self.n = int(backend.num_envs)
        self.dt = float(mm.opt.timestep)
        self.qpos_t = backend.qpos_t
        self.qvel_t = backend.qvel_t
        self.qacc_t = getattr(backend, "qacc_t", None)
        self.dev = self.qpos_t.device
        self.cuda_device = int(self.dev.index if self.dev.index is not None else 0)

        env = os.environ
        self.actuation = env.get("MORTAR_ACTUATION", "pd")
        self.use_cuda_graph = env.get("STIFFGIPC_USE_CUDA_GRAPH", "1") == "1"
        self._fp32_pcg_env = env.get("STIFFGIPC_USE_FP32_PCG", "auto").strip().lower()
        self.use_fp32_pcg = self._fp32_pcg_env in ("1", "true", "yes")
        self.schedule = env.get("STIFFGIPC_SCHEDULE", "lockstep")
        self.robot_clearance = float(env.get("STIFFGIPC_ROBOT_CLEARANCE", env.get("MORTAR_ROBOT_CLEARANCE", "0.0015")))
        self.object_clearance = float(
            env.get("STIFFGIPC_OBJECT_CLEARANCE", env.get("MORTAR_OBJECT_CLEARANCE", "0.002"))
        )
        self.robot_self_collision = env.get("MORTAR_SELF_COLLISION", "1") == "1"
        self.report_every = int(env.get("STIFFGIPC_REPORT", env.get("MORTAR_REPORT", "200")))

        # 1. Inspect MuJoCo kinematic bodies, free joints, and hinge joints
        J_OBJ = mujoco.mjtObj.mjOBJ_JOINT
        B_OBJ = mujoco.mjtObj.mjOBJ_BODY
        G_OBJ = mujoco.mjtObj.mjOBJ_GEOM

        # Find robot root body (first body with a free joint)
        robot_root_mj = -1
        root_jnt = -1
        for b in range(1, mm.nbody):
            if int(mm.body_jntnum[b]) == 1 and mm.jnt_type[int(mm.body_jntadr[b])] == mujoco.mjtJoint.mjJNT_FREE:
                robot_root_mj = b
                root_jnt = int(mm.body_jntadr[b])
                break
        if robot_root_mj < 0:
            raise RuntimeError("StiffGipcHoloCore: expected a floating-base robot with a MuJoCo free joint")

        # Traverse robot kinematic tree in MuJoCo body order
        robot_mjbodies = []
        hinge_infos = []
        for b in range(1, mm.nbody):
            if int(mm.body_rootid[b]) != robot_root_mj:
                continue
            robot_mjbodies.append(b)
            jn = int(mm.body_jntnum[b])
            ja = int(mm.body_jntadr[b])
            for k in range(jn):
                j = ja + k
                jt = mm.jnt_type[j]
                if jt == mujoco.mjtJoint.mjJNT_FREE:
                    continue
                if jt != mujoco.mjtJoint.mjJNT_HINGE:
                    raise NotImplementedError(f"Unsupported robot joint type {int(jt)} on joint {j}")
                raw_name = mujoco.mj_id2name(mm, J_OBJ, j) or f"joint_{j}"
                clean_name = raw_name[len("robot_") :] if raw_name.startswith("robot_") else raw_name
                dof = int(mm.jnt_dofadr[j])
                qadr = int(mm.jnt_qposadr[j])
                acts = [
                    a
                    for a in range(mm.nu)
                    if mm.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and int(mm.actuator_trnid[a, 0]) == j
                ]
                act = acts[0] if acts else -1
                lo, hi = -1.0e30, 1.0e30
                if act >= 0:
                    if mm.actuator_ctrllimited[act]:
                        lo = max(lo, float(mm.actuator_ctrlrange[act, 0]))
                        hi = min(hi, float(mm.actuator_ctrlrange[act, 1]))
                    if mm.actuator_forcelimited[act]:
                        lo = max(lo, float(mm.actuator_forcerange[act, 0]))
                        hi = min(hi, float(mm.actuator_forcerange[act, 1]))
                    if mm.jnt_actfrclimited[j]:
                        lo = max(lo, float(mm.jnt_actfrcrange[j, 0]))
                        hi = min(hi, float(mm.jnt_actfrcrange[j, 1]))
                j_lo = float(mm.jnt_range[j, 0]) if mm.jnt_limited[j] else -2.0 * math.pi
                j_hi = float(mm.jnt_range[j, 1]) if mm.jnt_limited[j] else 2.0 * math.pi
                hinge_infos.append(
                    dict(
                        mj_jnt=j,
                        parent_mj=int(mm.body_parentid[b]),
                        child_mj=b,
                        name=clean_name,
                        qadr=qadr,
                        dadr=dof,
                        act=act,
                        tau_lo=lo,
                        tau_hi=hi,
                        j_lo=j_lo,
                        j_hi=j_hi,
                        armature=float(mm.dof_armature[dof]),
                    )
                )

        # Free rigid objects attached to world (e.g. WBT box-lifting object!)
        free_objects = []
        for b in range(1, mm.nbody):
            if int(mm.body_rootid[b]) == robot_root_mj:
                continue
            if (
                int(mm.body_parentid[b]) == 0
                and int(mm.body_jntnum[b]) == 1
                and mm.jnt_type[int(mm.body_jntadr[b])] == mujoco.mjtJoint.mjJNT_FREE
            ):
                j = int(mm.body_jntadr[b])
                free_objects.append(
                    dict(
                        mj_body=b,
                        name=mujoco.mj_id2name(mm, B_OBJ, b) or f"obj_{b}",
                        qadr=int(mm.jnt_qposadr[j]),
                        dadr=int(mm.jnt_dofadr[j]),
                    )
                )

        # Resolve PD gains (kp, kd, armature)
        target_gains = PHP.get("gains") if self.actuation == "target" else None
        pd_term = CONTROL_TERM
        dof_of_actuator = {}
        if pd_term is not None:
            sim_ = pd_term.env.simulator
            if hasattr(sim_, "_dof_actuator_ids"):
                dof_of_actuator = {int(a): i for i, a in enumerate(sim_._dof_actuator_ids)}
            else:
                for a in range(mm.nu):
                    dof_of_actuator[a] = a
            kp_term = pd_term.p_gains.detach().cpu().numpy()
            kd_term = pd_term.d_gains.detach().cpu().numpy()
        else:
            kp_term = None
            kd_term = None

        nhinge = len(hinge_infos)
        kp_arr = np.zeros(nhinge, dtype=np.float64)
        kd_arr = np.zeros(nhinge, dtype=np.float64)
        arm_arr = np.zeros(nhinge, dtype=np.float64)
        tau_lo_arr = np.zeros(nhinge, dtype=np.float32)
        tau_hi_arr = np.zeros(nhinge, dtype=np.float32)
        act_arr = np.full(nhinge, -1, dtype=np.int64)

        for idx, h in enumerate(hinge_infos):
            arm_arr[idx] = h["armature"]
            act = h["act"]
            act_arr[idx] = act
            tau_lo_arr[idx] = h["tau_lo"]
            tau_hi_arr[idx] = h["tau_hi"]
            if target_gains is not None and h["name"] in target_gains:
                g = target_gains[h["name"]]
                kp_arr[idx] = float(g["kp"])
                kd_arr[idx] = float(g["kd"])
                arm_arr[idx] = float(g.get("armature", arm_arr[idx]))
            elif kp_term is not None and act >= 0 and act in dof_of_actuator:
                di = dof_of_actuator[act]
                kp_arr[idx] = float(kp_term[di])
                kd_arr[idx] = float(kd_term[di])
            else:
                kp_arr[idx] = 120.0
                kd_arr[idx] = 8.0

        # 2. World coordinate origin / per-env offset
        self.root_qadr = int(mm.jnt_qposadr[root_jnt])
        self.root_dadr = int(mm.jnt_dofadr[root_jnt])
        offset = torch.zeros((self.n, 3), device=self.dev, dtype=torch.float32)
        if PHP.get("origin") is not None:
            org_np = np.asarray(PHP["origin"], dtype=np.float64)
            offset[:] = torch.as_tensor(org_np.astype(np.float32), device=self.dev)
        else:
            org_np = np.zeros(3, dtype=np.float64)
            offset[:, :2] = torch.round(self.qpos_t[:, self.root_qadr : self.root_qadr + 2])
        self.origin_np = org_np
        self.offset_t = offset

        # Evaluate rest-pose MuJoCo forward kinematics in engine template frame
        mj_data = mujoco.MjData(mm)
        mj_data.qpos[:] = mm.qpos0
        mj_data.qpos[self.root_qadr : self.root_qadr + 3] = [0.0, 0.0, float(mm.qpos0[self.root_qadr + 2])]
        for fo in free_objects:
            qa = fo["qadr"]
            mj_data.qpos[qa : qa + 2] = 0.0
        mujoco.mj_kinematics(mm, mj_data)
        mujoco.mj_comPos(mm, mj_data)

        # Also evaluate default standing pose for URDF hull overlap detection
        mj_stand = mujoco.MjData(mm)
        mj_stand.qpos[:] = mj_data.qpos
        if pd_term is not None:
            sim_ = pd_term.env.simulator
            default_q = pd_term.env.default_dof_pos.detach().flatten()[: len(sim_.dof_qpos_addrs)].cpu().numpy()
            mj_stand.qpos[np.asarray(sim_.dof_qpos_addrs)] = default_q
        mujoco.mj_kinematics(mm, mj_stand)

        # 3. Determine ground plane height, terrain meshes, and material parameters
        floors = [g for g in range(mm.ngeom) if mm.geom_bodyid[g] == 0 and (mm.geom_contype[g] or mm.geom_conaffinity[g])]
        floor_geom = floors[0] if floors else 0
        floor_mu = float(mm.geom_friction[floor_geom, 0]) if floors else 0.6

        # Determine softbox FEM & shell material parameters if SOFTBOX is active
        has_softbox = bool(SOFTBOX.get("box") or SOFTBOX.get("carton") or SOFTBOX.get("tables"))
        if self._fp32_pcg_env == "auto":
            self.use_fp32_pcg = not (has_softbox or len(free_objects) > 0)

        terrain_parts = list(PHP.get("terrain_parts") or [])
        load_terrain_meshes = False
        ground_z = float(mm.geom_pos[floor_geom, 2]) if floors else 0.0
        if has_softbox or env.get("STIFFGIPC_FLAT_GROUND", "0") == "1":
            # Soft-box task spawns every world on the flat z=0 arena tile; use analytical half-space plane (0 triangles!)
            ground_z = float(env.get("STIFFGIPC_GROUND_Z", "0.0")) - float(org_np[2])
            load_terrain_meshes = False
        elif terrain_parts:
            # Filter terrain blocks to active spawn neighborhood (+- 6 m around spawned robots)
            spawn_xy = self.qpos_t[:, self.root_qadr : self.root_qadr + 2].detach().cpu().numpy()
            xy_min = spawn_xy.min(axis=0) - 6.0
            xy_max = spawn_xy.max(axis=0) + 6.0
            near_parts = []
            top_zs = []
            for anc, tv, tf in terrain_parts:
                wv_xy = np.asarray(tv[:, :2], dtype=np.float64) + np.asarray(anc[:2], dtype=np.float64)
                if (wv_xy.max(axis=0) < xy_min).any() or (wv_xy.min(axis=0) > xy_max).any():
                    continue
                near_parts.append((anc, tv, tf))
                z_vals = np.asarray(tv[:, 2], dtype=np.float64) + float(anc[2]) - float(org_np[2])
                z_max = float(z_vals.max())
                top_zs.append(z_vals[z_vals > z_max - 0.5])
            all_top_z = np.concatenate(top_zs) if top_zs else np.array([0.0])
            if not near_parts or float(all_top_z.max() - all_top_z.min()) <= 1.0e-4:
                ground_z = float(np.median(all_top_z))
                load_terrain_meshes = False
            else:
                terrain_parts = near_parts
                ground_z = float(PHP.get("plane_z", -20.0))
                load_terrain_meshes = True
        fem_young = 2.0e4
        fem_nu = 0.3
        fem_rho = 150.0
        if SOFTBOX.get("box"):
            bx = SOFTBOX["box"]
            k_mu = float(bx["k_mu"])
            k_lam = float(bx["k_lambda"])
            fem_young = float(k_mu * (3.0 * k_lam + 2.0 * k_mu) / max(k_lam + k_mu, 1.0e-9))
            fem_nu = float(np.clip(k_lam / max(2.0 * (k_lam + k_mu), 1.0e-9), 0.05, 0.48))
            fem_rho = float(bx["density"])

        cloth_E = 1.0e8
        cloth_h = 0.003
        cloth_rho = 166.67
        bend_E = 1.2133e8
        if SOFTBOX.get("carton"):
            ct = SOFTBOX["carton"]
            cloth_E = float(ct["E"])
            cloth_h = float(ct["thickness"])
            cloth_rho = float(ct["areal_density"]) / max(cloth_h, 1.0e-6)
            d_bend = float(ct["bending"])
            bend_E = float(12.0 * (1.0 - fem_nu * fem_nu) * d_bend / max(cloth_h**3, 1.0e-18))

        dhat_m = float(env.get("STIFFGIPC_DHAT", "0.0015" if has_softbox else "0.002"))
        newton_cap = int(env.get("STIFFGIPC_NEWTON_CAP", "12" if has_softbox else "10"))
        newton_tol = float(env.get("STIFFGIPC_NEWTON_TOL", "1.0e-5"))
        newton_vtol = float(env.get("STIFFGIPC_NEWTON_VTOL", "0.006" if has_softbox else "0.02"))
        pcg_tol = float(env.get("STIFFGIPC_PCG_TOL", "1.5e-4" if (has_softbox or free_objects) else "5e-4"))
        os.environ.setdefault("STIFFGIPC_PCG_CAP", "144" if has_softbox else "96")
        os.environ.setdefault("STIFFGIPC_LS_CAP", "14" if has_softbox else "10")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        assets_dir = os.path.join(repo_root, "Assets") + "/"

        cfg = Config(
            dt=self.dt,
            gravity=(float(mm.opt.gravity[0]), float(mm.opt.gravity[1]), float(mm.opt.gravity[2])),
            ground_normal=(0.0, 0.0, 1.0),
            ground_offset=ground_z,
            density=fem_rho,
            young_modulus=fem_young,
            poisson_rate=fem_nu,
            friction_rate=floor_mu,
            gd_friction_rate=floor_mu,
            newton_tol=newton_tol,
            newton_velocity_tol=newton_vtol,
            pcg_tol=pcg_tol,
            newton_iter_cap=newton_cap,
            joint_strength_ratio=float(env.get("STIFFGIPC_JOINT_STRENGTH", "75.0" if has_softbox else "150.0")),
            revolute_driving_strength_ratio=100.0,
            friction_anchor=False,
            energy_rel_tol=1.0e-5,
            energy_abs_tol=1.0e-8,
            kappa_mean_mass=float(env.get("STIFFGIPC_KAPPA_MASS", "0.10" if has_softbox else "1.0")),
            cuda_device=self.cuda_device,
            assets_dir=assets_dir,
        )
        cfg._cfg.absolute_dhat = dhat_m
        cfg._cfg.absolute_epsv = float(
            env.get("STIFFGIPC_EPSV", "3.0e-4" if (has_softbox or free_objects) else "2.0e-3")
        )
        cfg._cfg.cloth_thickness = cloth_h
        cfg._cfg.cloth_young_modulus = cloth_E
        cfg._cfg.bend_young_modulus = bend_E
        cfg._cfg.cloth_density = cloth_rho

        self.ground_z = float(ground_z)
        tmpl = Engine(cfg)
        tmpl.set_log_level(0)

        # 4. Collect collision meshes for robot links (URDF hulls + Wuji hands / sole plates, or MJCF geoms)
        robot_shapes_mode = env.get("MORTAR_ROBOT_SHAPES", "auto")
        if robot_shapes_mode == "auto":
            robot_shapes_mode = "urdf" if (free_objects or has_softbox) else "mjcf"

        pair_geoms = set(int(g) for g in mm.pair_geom1) | set(int(g) for g in mm.pair_geom2)
        explicit_pairs = {}
        for p in range(mm.npair):
            g1, g2 = int(mm.pair_geom1[p]), int(mm.pair_geom2[p])
            explicit_pairs[(min(g1, g2), max(g1, g2))] = (int(mm.pair_dim[p]), float(mm.pair_friction[p, 0]))

        robot_body_names = []
        for b in robot_mjbodies:
            nm = mujoco.mj_id2name(mm, B_OBJ, b) or f"body_{b}"
            if nm.startswith("robot_"):
                nm = nm[len("robot_") :]
            robot_body_names.append(nm)

        urdf_by_body = {}
        if robot_shapes_mode == "urdf":
            try:
                import urdf_shapes

                asset = backend.config.robot.asset
                urdf_path = resolve_asset_path(asset.urdf_file, asset.asset_root)
                urdf_by_body = urdf_shapes.collect(urdf_path, robot_body_names, int(env.get("MORTAR_HULL_VERTICES", "64")))
            except Exception as exc:
                print(f"[stiffgipc-holo] URDF shape fallback to MJCF ({exc!r})", flush=True)
                robot_shapes_mode = "mjcf"

        mj_to_abd = {}
        ref_pos_list = []
        ref_rot_list = []
        abd_stand_pts = {}
        abd_rep_geom = {}
        abd_is_foot = set()
        abd_is_hand = set()
        abd_is_virtual = set()
        friction0 = mm.geom_friction[:, 0]

        for b_idx, mj_b in enumerate(robot_mjbodies):
            bname = robot_body_names[b_idx]
            pos0 = np.array(mj_data.xpos[mj_b], dtype=np.float64)
            rot0 = np.array(mj_data.xmat[mj_b], dtype=np.float64).reshape(3, 3)
            pos_st = np.array(mj_stand.xpos[mj_b], dtype=np.float64)
            rot_st = np.array(mj_stand.xmat[mj_b], dtype=np.float64).reshape(3, 3)

            body_geoms = [
                g for g in range(mm.ngeom) if int(mm.geom_bodyid[g]) == mj_b and (mm.geom_contype[g] or mm.geom_conaffinity[g])
            ]
            has_foot_pair = any(g in pair_geoms for g in body_geoms)
            if has_foot_pair or "ankle_roll" in bname:
                abd_is_foot.add(b_idx)
            if SOFTBOX.get("hands") and bname.endswith("_wrist_yaw_link"):
                abd_is_hand.add(b_idx)

            local_parts = []
            if robot_shapes_mode == "urdf":
                items = list(urdf_by_body.get(bname, []))
                # If MJCF has explicit floor pair geoms on a foot not covered by sole plate in URDF
                if not items and body_geoms:
                    for g in body_geoms:
                        local_parts.extend(self._mj_geom_local_mesh(mm, g))
                for it in items:
                    if SOFTBOX.get("hands") and "rubber_hand" in str(it.get("link", "")):
                        continue
                    q_xyzw = np.asarray(it["quat"], dtype=np.float64)
                    Rq = np.zeros(9)
                    mujoco.mju_quat2Mat(Rq, np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))
                    Rq = Rq.reshape(3, 3)
                    tp = np.asarray(it["pos"], dtype=np.float64)
                    if it["kind"] == "hull":
                        lv, lf = np.asarray(it["vertices"], dtype=np.float64), np.asarray(it["faces"], dtype=np.int32)
                    elif it["kind"] == "capsule":
                        lv, lf = _uv_capsule_or_sphere(float(it["radius"]), float(it["half_height"]))
                    else:
                        lv, lf = _uv_capsule_or_sphere(float(it["radius"]), 0.0)
                    local_parts.append((lv @ Rq.T + tp, lf))

                if SOFTBOX.get("hands") and bname.endswith("_wrist_yaw_link"):
                    side = "left" if bname.startswith("left_") else "right"
                    if side in SOFTBOX["hands"]:
                        hv, hf = SOFTBOX["hands"][side]
                        local_parts.append((np.asarray(hv, dtype=np.float64), np.asarray(hf, dtype=np.int32)))
            else:
                # MJCF shapes (with optional RPLM_SOLE foot sole plate replacement)
                sole_h = float(env.get("RPLM_SOLE", "0.04"))
                sole_grid = env.get("STIFFGIPC_SOLE_GRID", "4x2x1")
                replaced_foot = False
                if b_idx in abd_is_foot and sole_h > 0.0 and len(body_geoms) >= 3:
                    small_prims = [
                        g
                        for g in body_geoms
                        if mm.geom_type[g] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE)
                        and float(mm.geom_size[g, 0]) <= 0.016
                    ]
                    if len(small_prims) >= 3 and len(small_prims) == len(body_geoms):
                        pts_f = []
                        rad = 0.0
                        for g in small_prims:
                            r_g = float(mm.geom_size[g, 0])
                            rad = max(rad, r_g)
                            gp = np.array(mm.geom_pos[g], dtype=np.float64)
                            if mm.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                                Rg_f = np.zeros(9)
                                mujoco.mju_quat2Mat(Rg_f, mm.geom_quat[g])
                                ax_f = Rg_f.reshape(3, 3)[:, 2] * float(mm.geom_size[g, 1])
                                pts_f.append(gp - ax_f)
                                pts_f.append(gp + ax_f)
                            else:
                                pts_f.append(gp)
                        P = np.array(pts_f, dtype=np.float64)
                        lo, hi = P.min(0) - rad, P.max(0) + rad
                        hi[2] = lo[2] + sole_h
                        nx, ny, nz = (int(x) for x in sole_grid.split("x")) if sole_grid not in ("", "0") else (2, 2, 1)
                        local_parts.append(_box_grid_mesh(lo, hi, nx, ny, nz))
                        replaced_foot = True
                if not replaced_foot:
                    for g in body_geoms:
                        local_parts.extend(self._mj_geom_local_mesh(mm, g))

            if not local_parts:
                wv, wf = _dummy_tet_surface(pos0, 0.003)
                abd_is_virtual.add(b_idx)
            else:
                lv_merged, lf_merged = _merge_mesh_parts(local_parts)
                wv = lv_merged @ rot0.T + pos0
                wf = lf_merged
                abd_stand_pts[b_idx] = lv_merged[:: max(1, lv_merged.shape[0] // 256)] @ rot_st.T + pos_st

            abd_id = tmpl.abd_body_count
            rec_id = tmpl.native.get_load_record_count()
            tmpl.load_mesh_from_data(wv, wf, 3, 3, 0, np.eye(4), 1.0e8, 0)

            # Exact MuJoCo link mass, COM, and 3x3 world-frame inertia about COM
            mass_b = max(float(mm.body_mass[mj_b]), 1.0e-4)
            com_w = np.array(mj_data.xipos[mj_b], dtype=np.float64)
            R_im = np.array(mj_data.ximat[mj_b], dtype=np.float64).reshape(3, 3)
            diag_I = np.maximum(np.array(mm.body_inertia[mj_b], dtype=np.float64), 1.0e-6)
            I_w = R_im @ np.diag(diag_I) @ R_im.T
            tmpl.native.set_abd_body_inertia(abd_id, mass_b, com_w, I_w.reshape(9))

            # Per-body friction
            rep_g = body_geoms[0] if body_geoms else -1
            abd_rep_geom[abd_id] = rep_g
            if b_idx in abd_is_hand and SOFTBOX.get("pairs"):
                hand_cls = int(SOFTBOX["classes"]["HAND"])
                hand_mus = [mu for (ca, cb), mu in SOFTBOX["pairs"].items() if hand_cls in (ca, cb) and mu > 0]
                mu_b = max(hand_mus) if hand_mus else 0.8
                tmpl.native.set_body_friction(rec_id, mu_b, 0.0)
            elif b_idx in abd_is_foot:
                foot_mu = floor_mu
                for g in body_geoms:
                    al, m_ = _mj_pair_rule(mm, friction0, g, floor_geom, explicit_pairs, mj_b, 0, True)
                    if al:
                        foot_mu = max(foot_mu, m_)
                if PHP.get("friction_average_with") is not None:
                    foot_mu = 0.5 * (foot_mu + float(PHP["friction_average_with"]))
                tmpl.native.set_body_friction(rec_id, foot_mu, foot_mu)
            elif rep_g >= 0:
                mu_b = float(friction0[rep_g])
                tmpl.native.set_body_friction(rec_id, mu_b, floor_mu)

            mj_to_abd[mj_b] = abd_id
            ref_pos_list.append(pos0)
            ref_rot_list.append(rot0)

        self.robot_abd_count = tmpl.abd_body_count
        self.mj_to_abd = mj_to_abd

        # 5. Load free rigid objects (e.g. WBT box-lifting object!)
        self.free_objects = []
        for fo in free_objects:
            mj_b = fo["mj_body"]
            pos0 = np.array(mj_data.xpos[mj_b], dtype=np.float64)
            rot0 = np.array(mj_data.xmat[mj_b], dtype=np.float64).reshape(3, 3)
            ogeoms = [
                g for g in range(mm.ngeom) if int(mm.geom_bodyid[g]) == mj_b and (mm.geom_contype[g] or mm.geom_conaffinity[g])
            ]
            oparts = []
            corners_local = []
            for g in ogeoms:
                gparts = self._mj_geom_local_mesh(mm, g, box_subdiv=2)
                oparts.extend(gparts)
                for gv, _gf in gparts:
                    corners_local.append(gv)
            lv_o, lf_o = _merge_mesh_parts(oparts)
            wv_o = lv_o @ rot0.T + pos0
            com_o = np.array(mj_data.xipos[mj_b], dtype=np.float64)
            z_floor_clear = ground_z + max(dhat_m * 1.5, 2.5e-3)
            min_z_o = float(wv_o[:, 2].min()) if wv_o.shape[0] > 0 else z_floor_clear
            if min_z_o < z_floor_clear:
                dz_lift = z_floor_clear - min_z_o
                wv_o = wv_o.copy()
                wv_o[:, 2] += dz_lift
                pos0 = pos0.copy()
                pos0[2] += dz_lift
                com_o[2] += dz_lift

            abd_id = tmpl.abd_body_count
            rec_id = tmpl.native.get_load_record_count()
            tmpl.load_mesh_from_data(wv_o, lf_o, 3, 3, 0, np.eye(4), 1.0e8, 0)

            mass_o = max(float(mm.body_mass[mj_b]), 1.0e-3)
            R_im = np.array(mj_data.ximat[mj_b], dtype=np.float64).reshape(3, 3)
            diag_I = np.maximum(np.array(mm.body_inertia[mj_b], dtype=np.float64), 1.0e-6)
            I_o = R_im @ np.diag(diag_I) @ R_im.T
            tmpl.native.set_abd_body_inertia(abd_id, mass_o, com_o, I_o.reshape(9))
            mu_o = float(friction0[ogeoms[0]]) if ogeoms else 0.6
            tmpl.native.set_body_friction(rec_id, mu_o, max(mu_o, floor_mu))

            ref_pos_list.append(pos0)
            ref_rot_list.append(rot0)
            fo_rec = dict(fo)
            fo_rec["abd_id"] = abd_id
            fo_rec["rep_geom"] = ogeoms[0] if ogeoms else -1
            fo_rec["corners_local"] = np.concatenate(corners_local, axis=0)
            self.free_objects.append(fo_rec)

        # 6. Load static ABD tables & non-flat terrain meshes (must be loaded BEFORE any FEM body!)
        self.table_abd_ids = []
        for c_, h_ in SOFTBOX.get("tables", []) or []:
            c_eng = np.asarray(c_, dtype=np.float64) - org_np
            h_vec = np.asarray(h_, dtype=np.float64)
            tv, tf = _box_grid_mesh(c_eng - h_vec, c_eng + h_vec, 4, 4, 2)
            t_abd = tmpl.abd_body_count
            t_rec = tmpl.native.get_load_record_count()
            tmpl.load_mesh_from_data(tv, tf, 3, 3, 0, np.eye(4), 1.0e8, 1)  # Fixed ABD
            tmpl.native.set_body_friction(t_rec, 0.45, 0.45)
            tmpl.add_ground_collision_skip(t_abd)
            ref_pos_list.append(c_eng)
            ref_rot_list.append(np.eye(3, dtype=np.float64))
            self.table_abd_ids.append(t_abd)

        self.terrain_abd_ids = []
        if load_terrain_meshes:
            for anc, tv, tf in terrain_parts:
                at = np.asarray(anc, dtype=np.float64) - org_np
                wv_t = np.asarray(tv, dtype=np.float64) + at
                wf_t = np.asarray(tf, dtype=np.int32)
                tr_abd = tmpl.abd_body_count
                tr_rec = tmpl.native.get_load_record_count()
                tmpl.load_mesh_from_data(wv_t, wf_t, 3, 3, 0, np.eye(4), 1.0e8, 1)
                tmpl.native.set_body_friction(tr_rec, floor_mu, floor_mu)
                tmpl.add_ground_collision_skip(tr_abd)
                ref_pos_list.append(at)
                ref_rot_list.append(np.eye(3, dtype=np.float64))
                self.terrain_abd_ids.append(tr_abd)

        # 7. Add the 29 revolute hinge joints on the robot articulation
        for h in hinge_infos:
            p_abd = mj_to_abd[h["parent_mj"]]
            c_abd = mj_to_abd[h["child_mj"]]
            axis_w0 = np.array(mj_data.xaxis[h["mj_jnt"]], dtype=np.float64)
            anc_w0 = np.array(mj_data.xanchor[h["mj_jnt"]], dtype=np.float64)
            q0_j = float(mj_data.qpos[h["qadr"]])
            tmpl.add_revolute_joint(
                p_abd,
                c_abd,
                axis_w0.tolist(),
                anc_w0.tolist(),
                h["j_lo"],
                h["j_hi"],
                q0_j,
                h["name"],
                False,
            )

        # 8. Load deformable FEM bodies (SOFTBOX carton shell + soft FEM box!)
        self.softbox = None
        carton_global_bid = -1
        pack_global_bid = -1
        if has_softbox:
            sb_info = dict(p0=0, origin=[float(x) for x in org_np], c0=0, nc=0, k0=0, nk=0, npart=0)
            fem_local_cursor = 0

            if SOFTBOX.get("carton"):
                ct = SOFTBOX["carton"]
                vc = np.asarray(ct["V"], dtype=np.float64) - org_np
                fc = np.asarray(ct["F"], dtype=np.int32)
                v_start = tmpl.native.get_vertex_count_host()
                rec_c = tmpl.native.get_load_record_count()
                carton_global_bid = tmpl.abd_body_count + tmpl.fem_body_count
                tmpl.load_mesh_from_data(vc, fc, 3, 2, 1, np.eye(4), cloth_E, 0)
                tmpl.native.set_soft_body_density(rec_c, cloth_rho)
                tmpl.native.set_body_self_collision(carton_global_bid, False)
                tmpl.native.set_body_friction(rec_c, 0.45, 0.45)
                tmpl.add_ground_collision_skip(carton_global_bid)
                for p_idx in np.asarray(ct["pinned"], dtype=np.int64):
                    tmpl.native.set_vertex_boundary(int(v_start + int(p_idx)), 1)
                nc = int(vc.shape[0])
                sb_info["c0"] = fem_local_cursor
                sb_info["nc"] = nc
                fem_local_cursor += nc

            if SOFTBOX.get("box"):
                bx = SOFTBOX["box"]
                xb = np.asarray(bx["X"], dtype=np.float64) - org_np
                tb = np.asarray(bx["T"], dtype=np.int32)
                rec_b = tmpl.native.get_load_record_count()
                pack_global_bid = tmpl.abd_body_count + tmpl.fem_body_count
                tmpl.load_mesh_from_data(xb, tb, 4, 3, 1, np.eye(4), fem_young, 0)
                tmpl.native.set_soft_body_density(rec_b, fem_rho)
                # Geometric mean friction: HAND (0.8) x PACK (0.8) = 0.8; PACK x TABLE (0.45) ~ 0.6
                tmpl.native.set_body_friction(rec_b, 0.80, 0.50)
                nk = int(xb.shape[0])
                sb_info["k0"] = fem_local_cursor
                sb_info["nk"] = nk
                fem_local_cursor += nk

            sb_info["npart"] = fem_local_cursor
            self.softbox = sb_info

        # 9. Configure body-body & body-ground collision exclusions
        total_b = int(tmpl.native.get_load_record_count())
        excl_mat = np.zeros((total_b, total_b), dtype=bool)

        def _excl(ba: int, bb: int) -> None:
            if 0 <= ba < total_b and 0 <= bb < total_b and not excl_mat[ba, bb]:
                excl_mat[ba, bb] = True
                excl_mat[bb, ba] = True
                tmpl.add_collision_exclusion(int(ba), int(bb))

        for v_bid in abd_is_virtual:
            tmpl.add_ground_collision_skip(v_bid)
            for other in range(total_b):
                _excl(v_bid, other)

        # Robot link vs ground exclusions
        for b_idx, mj_b in enumerate(robot_mjbodies):
            if b_idx in abd_is_virtual:
                continue
            if b_idx in abd_is_hand:
                tmpl.add_ground_collision_skip(b_idx)
                continue
            bgeoms = [
                g for g in range(mm.ngeom) if int(mm.geom_bodyid[g]) == mj_b and (mm.geom_contype[g] or mm.geom_conaffinity[g])
            ]
            can_touch_ground = False
            for g in bgeoms:
                al, _ = _mj_pair_rule(mm, friction0, g, floor_geom, explicit_pairs, mj_b, 0, True)
                if al:
                    can_touch_ground = True
                    break
            if not can_touch_ground:
                tmpl.add_ground_collision_skip(b_idx)
                for tr_bid in self.terrain_abd_ids:
                    _excl(b_idx, tr_bid)

        for i_tr, tr_a in enumerate(self.terrain_abd_ids):
            for tr_b in self.terrain_abd_ids[i_tr + 1 :]:
                _excl(tr_a, tr_b)
            for tb_id in self.table_abd_ids:
                _excl(tr_a, tb_id)

        # Nearest collision-bearing ancestor across virtual intermediate compound-joint links
        geom_parent_abd = {}
        for i in range(self.robot_abd_count):
            if i in abd_is_virtual:
                continue
            mj_cur = int(mm.body_parentid[robot_mjbodies[i]])
            anc_abd = -1
            while mj_cur in mj_to_abd:
                cand = mj_to_abd[mj_cur]
                if cand not in abd_is_virtual:
                    anc_abd = cand
                    break
                mj_cur = int(mm.body_parentid[mj_cur])
            geom_parent_abd[i] = anc_abd

        # Robot self-collision exclusions (parent-child across compound joints, MuJoCo exclude, default-pose overlap, or MORTAR_SELF_COLLISION=0)
        for i in range(self.robot_abd_count):
            if i in abd_is_virtual:
                continue
            for j in range(i + 1, self.robot_abd_count):
                if j in abd_is_virtual:
                    continue
                if not self.robot_self_collision:
                    _excl(i, j)
                    continue
                if geom_parent_abd.get(i, -1) == j or geom_parent_abd.get(j, -1) == i:
                    _excl(i, j)
                    continue
                gi, gj = abd_rep_geom.get(i, -1), abd_rep_geom.get(j, -1)
                allow = False
                if gi >= 0 and gj >= 0:
                    allow, _ = _mj_pair_rule(
                        mm, friction0, gi, gj, {}, robot_mjbodies[i], robot_mjbodies[j], False
                    )
                if allow and i in abd_stand_pts and j in abd_stand_pts:
                    if _hulls_overlap_gjk_approx(abd_stand_pts[i], abd_stand_pts[j], margin=4.0e-3):
                        allow = False
                if not allow:
                    _excl(i, j)

        # Free object vs robot link exclusions (follow MuJoCo pair_rule)
        for fo in self.free_objects:
            obid = fo["abd_id"]
            og = fo["rep_geom"]
            for i in range(self.robot_abd_count):
                if i in abd_is_virtual:
                    continue
                gi = abd_rep_geom.get(i, -1)
                if gi >= 0 and og >= 0:
                    allow, _ = _mj_pair_rule(mm, friction0, gi, og, explicit_pairs, robot_mjbodies[i], fo["mj_body"], False)
                    if not allow:
                        _excl(i, obid)

        # Static tables vs fixed carton exclusion (carton rests on/above table with pinned bottom)
        if carton_global_bid >= 0:
            for t_bid in self.table_abd_ids:
                _excl(t_bid, carton_global_bid)
        for i_t, tb_a in enumerate(self.table_abd_ids):
            for tb_b in self.table_abd_ids[i_t + 1 :]:
                _excl(tb_a, tb_b)

        # SOFTBOX class pair exclusions if specified
        if has_softbox and SOFTBOX.get("classes") and SOFTBOX.get("pairs"):
            cl = SOFTBOX["classes"]
            allowed_cls_pairs = set((min(int(a), int(b)), max(int(a), int(b))) for (a, b) in SOFTBOX["pairs"].keys())

            def _cls_allowed(ca: int, cb: int) -> bool:
                return (min(ca, cb), max(ca, cb)) in allowed_cls_pairs

            hand_c = int(cl.get("HAND", 10))
            table_c = int(cl.get("TABLE", 11))
            pack_c = int(cl.get("PACK", 12))
            carton_c = int(cl.get("CARTON", 13))
            foot_obj_c = int(cl.get("FOOT_OBJ", 0))

            for i in range(self.robot_abd_count):
                if i in abd_is_virtual:
                    continue
                rc = hand_c if (i in abd_is_hand) else (foot_obj_c if (i in abd_is_foot and "FOOT_OBJ" in cl) else 0)
                for t_bid in self.table_abd_ids:
                    if not _cls_allowed(rc, table_c):
                        _excl(i, t_bid)
                if carton_global_bid >= 0 and not _cls_allowed(rc, carton_c):
                    _excl(i, carton_global_bid)
                if pack_global_bid >= 0 and not _cls_allowed(rc, pack_c):
                    _excl(i, pack_global_bid)

        # Prune completely isolated ABD bodies (zero body-body partners) out of surface LBVHs!
        for b in range(tmpl.abd_body_count):
            has_partner = False
            for other in range(total_b):
                if other != b and not excl_mat[b, other]:
                    has_partner = True
                    break
            if not has_partner:
                _excl(b, b)

        tmpl.finalize()
        self.tmpl = tmpl

        # 10. Instantiate BatchedEngine across B parallel environments
        self.beng = BatchedEngine(
            tmpl,
            num_envs=self.n,
            schedule=self.schedule,
            initial_dcd_cap=int(env.get("STIFFGIPC_DCD_CAP", "512" if has_softbox else "128")),
            initial_ccd_cap=int(env.get("STIFFGIPC_CCD_CAP", "4096" if has_softbox else "1024")),
            initial_lr_cap=int(env.get("STIFFGIPC_LR_CAP", "1536" if has_softbox else "384")),
            cuda_device=self.cuda_device,
            use_cuda_graph=self.use_cuda_graph,
            use_fp32_pcg=self.use_fp32_pcg,
            auto_sync_rl_views=True,
        )
        self.beng.set_abd_reference_frames(
            np.asarray(ref_pos_list, dtype=np.float64),
            np.asarray(ref_rot_list, dtype=np.float64),
        )
        orth_ratio = float(env.get("STIFFGIPC_ABD_ORTH_RATIO", "0.12" if has_softbox else "0.5"))
        if orth_ratio > 0.0:
            self.beng.balance_abd_orthogonality(orth_ratio)
        self.beng.set_joint_pd_params(kp_arr, kd_arr, arm_arr)

        # GPU indexing tensors for zero-copy state & actuation exchange
        self.h_qadr_t = torch.tensor([h["qadr"] for h in hinge_infos], dtype=torch.long, device=self.dev)
        self.h_dadr_t = torch.tensor([h["dadr"] for h in hinge_infos], dtype=torch.long, device=self.dev)
        self.h_act_t = torch.tensor(act_arr, dtype=torch.long, device=self.dev)
        self.h_act_clamped_t = self.h_act_t.clamp(min=0)
        self.h_has_act_t = (self.h_act_t >= 0).unsqueeze(0)
        self.h_tau_lo_t = torch.tensor(tau_lo_arr, dtype=torch.float32, device=self.dev).unsqueeze(0)
        self.h_tau_hi_t = torch.tensor(tau_hi_arr, dtype=torch.float32, device=self.dev).unsqueeze(0)
        self.h_inv_kp_t = torch.tensor(
            [1.0 / max(k, 1.0e-6) for k in kp_arr], dtype=torch.float32, device=self.dev
        ).unsqueeze(0)
        self.h_kd_t = torch.tensor(kd_arr.astype(np.float32), dtype=torch.float32, device=self.dev).unsqueeze(0)

        self.hinge_target_dof = None
        if self.actuation == "target" and PHP.get("dof_names"):
            pnames = list(PHP["dof_names"])
            self.hinge_target_dof = torch.tensor(
                [pnames.index(h["name"]) if h["name"] in pnames else 0 for h in hinge_infos],
                dtype=torch.long,
                device=self.dev,
            )

        self.sync_tol_t = torch.zeros(mm.nv, device=self.dev, dtype=self.qvel_t.dtype)
        self.sync_tol_t[self.root_dadr + 3 : self.root_dadr + 6] = 2.5e-3
        for fo in self.free_objects:
            self.sync_tol_t[fo["dadr"] + 3 : fo["dadr"] + 6] = 2.5e-3

        self._softbox_org_t = None
        self._softbox_rest_local_t = None
        if self.softbox is not None:
            self._softbox_org_t = torch.tensor(
                self.softbox["origin"], dtype=torch.float32, device=self.dev
            ).view(1, 1, 3)
            self._softbox_rest_local_t = self.beng.fem_positions_tensor()[0].clone()

        self.pending_t = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.last_qpos = self.qpos_t.clone()
        self.last_qvel = self.qvel_t.clone()

        self.unchanged_count = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.iterations_t = torch.zeros(self.n, dtype=torch.int32, device=self.dev)
        self.pcg_iters_t = torch.zeros(self.n, dtype=torch.int32, device=self.dev)
        try:
            import types
            import warp as wp

            max_dofs = int(12 * tmpl.abd_body_count + 3 * self.beng.num_fem_vertices)
            self.solver = types.SimpleNamespace(
                schedule=types.SimpleNamespace(
                    sys=types.SimpleNamespace(
                        iters=wp.from_torch(self.pcg_iters_t),
                        max_world_dofs=max_dofs,
                    ),
                    cfg=types.SimpleNamespace(pcg_max_iter=max(256, max_dofs)),
                )
            )
        except Exception:
            self.solver = None

        self.stats = dict(
            steps=0,
            imported=0,
            nonfinite=0,
            not_moved=0,
            line_search_failed=0,
            frozen=0,
            step_seconds=0.0,
            newton_iters_total=0,
            newton_iters_max=0,
            pcg_iters_total=0,
            pcg_graph_launches=0,
            pcg_spd_fallbacks=0,
            overflow_rollbacks=0,
            quarantined_envs=0,
        )
        self.ext_steps = 0
        self.ext_max = 0.0

        # Initial state sync from holosoma into BatchedEngine
        self._sync(force=True)
        self.setup_seconds = time.perf_counter() - t0
        print(
            f"[stiffgipc-holo] {self.n} worlds | dt={self.dt} | shapes={robot_shapes_mode} | "
            f"ABD={tmpl.abd_body_count} (robot={self.robot_abd_count}, obj={len(self.free_objects)}, "
            f"tables={len(self.table_abd_ids)}) | FEM_verts={self.beng.num_fem_vertices} | "
            f"drives={self.beng.num_total_drives} | cuda_graph={self.use_cuda_graph} | "
            f"fp32_pcg={self.use_fp32_pcg} | schedule={self.schedule} | "
            f"VRAM={self.beng.vram_allocated_bytes / (1024**2):.1f} MiB | setup={self.setup_seconds:.2f} s",
            flush=True,
        )

    @staticmethod
    def _mj_geom_local_mesh(mm, g: int, box_subdiv: int = 1):
        import mujoco

        gpos = np.array(mm.geom_pos[g], dtype=np.float64)
        Rg = np.zeros(9)
        mujoco.mju_quat2Mat(Rg, mm.geom_quat[g])
        Rg = Rg.reshape(3, 3)
        gt = mm.geom_type[g]

        if gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
            lv, lf = _uv_capsule_or_sphere(float(mm.geom_size[g, 0]), float(mm.geom_size[g, 1]))
            return [(lv @ Rg.T + gpos, lf)]
        if gt == mujoco.mjtGeom.mjGEOM_SPHERE:
            lv, lf = _uv_capsule_or_sphere(float(mm.geom_size[g, 0]), 0.0)
            return [(lv @ Rg.T + gpos, lf)]
        if gt == mujoco.mjtGeom.mjGEOM_CYLINDER:
            lv, lf = _uv_capsule_or_sphere(float(mm.geom_size[g, 0]), float(mm.geom_size[g, 1]))
            return [(lv @ Rg.T + gpos, lf)]
        if gt == mujoco.mjtGeom.mjGEOM_BOX:
            half = np.array(mm.geom_size[g], dtype=np.float64)
            s = max(1, int(box_subdiv))
            lv, lf = _box_grid_mesh(-half, half, s, s, s)
            return [(lv @ Rg.T + gpos, lf)]
        if gt == mujoco.mjtGeom.mjGEOM_MESH:
            import trimesh

            mid = int(mm.geom_dataid[g])
            v0, nv = int(mm.mesh_vertadr[mid]), int(mm.mesh_vertnum[mid])
            pts = np.array(mm.mesh_vert[v0 : v0 + nv], dtype=np.float64)
            hull = trimesh.convex.convex_hull(pts)
            lv = np.asarray(hull.vertices, dtype=np.float64)
            lf = np.asarray(hull.faces, dtype=np.int32)
            return [(lv @ Rg.T + gpos, lf)]
        return []

    def mark_all(self) -> None:
        self.pending_t.fill_(True)

    def _sync(self, force: bool = False) -> int:
        import torch

        if force:
            self.pending_t.fill_(True)
        else:
            changed = (self.qpos_t != self.last_qpos).any(dim=1) | (
                (self.qvel_t - self.last_qvel).abs() > self.sync_tol_t
            ).any(dim=1)
            self.pending_t |= changed

        ids = torch.nonzero(self.pending_t, as_tuple=False).flatten()
        count = int(ids.numel())
        if count == 0:
            return 0

        ra, rd = self.root_qadr, self.root_dadr
        root_pos_eng = self.qpos_t[ids, ra : ra + 3] - self.offset_t[ids]
        root_quat = self.qpos_t[ids, ra + 3 : ra + 7]
        root_quat = root_quat / torch.linalg.norm(root_quat, dim=-1, keepdim=True).clamp(min=1.0e-12)
        root_poses = torch.cat([root_pos_eng, root_quat], dim=-1)

        root_v_lin = self.qvel_t[ids, rd : rd + 3]
        root_w_loc = self.qvel_t[ids, rd + 3 : rd + 6]
        root_w_world = quat_rotate_wxyz(root_quat, root_w_loc)
        root_vels = torch.cat([root_v_lin, root_w_world], dim=-1)

        dof_q = self.qpos_t[ids][:, self.h_qadr_t]
        dof_qd = self.qvel_t[ids][:, self.h_dadr_t]

        self.beng.set_articulation_state_tensor(
            ids,
            root_poses=root_poses,
            root_velocities=root_vels,
            dof_pos=dof_q,
            dof_vel=dof_qd,
            root_body_id=0,
            indexed_by_env_id=False,
            min_ground_clearance=self.robot_clearance if self.robot_clearance >= 0.0 else -1.0e30,
        )

        # Free rigid objects (e.g. WBT box-lifting task)
        for fo in self.free_objects:
            qa, da = fo["qadr"], fo["dadr"]
            opos_eng = self.qpos_t[ids, qa : qa + 3] - self.offset_t[ids]
            oquat = self.qpos_t[ids, qa + 3 : qa + 7]
            oquat = oquat / torch.linalg.norm(oquat, dim=-1, keepdim=True).clamp(min=1.0e-12)

            if self.object_clearance >= 0.0:
                corners = torch.as_tensor(fo["corners_local"], dtype=torch.float32, device=self.dev)
                qw, qx, qy, qz = oquat[:, 0], oquat[:, 1], oquat[:, 2], oquat[:, 3]
                r20 = 2.0 * (qx * qz - qw * qy)
                r21 = 2.0 * (qy * qz + qw * qx)
                r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
                low_z = (
                    opos_eng[:, 2:3]
                    + r20.unsqueeze(1) * corners[:, 0]
                    + r21.unsqueeze(1) * corners[:, 1]
                    + r22.unsqueeze(1) * corners[:, 2]
                ).min(dim=1).values
                lift = (self.ground_z + self.object_clearance - low_z).clamp(min=0.0)
                opos_eng = opos_eng.clone()
                opos_eng[:, 2] += lift
                self.qpos_t[ids, qa + 2] = opos_eng[:, 2] + self.offset_t[ids, 2]

            oposes = torch.cat([opos_eng, oquat], dim=-1)
            ov_lin = self.qvel_t[ids, da : da + 3]
            ow_world = quat_rotate_wxyz(oquat, self.qvel_t[ids, da + 3 : da + 6])
            ovels = torch.cat([ov_lin, ow_world], dim=-1)
            self.beng.set_free_body_state_tensor(
                fo["abd_id"],
                ids,
                poses=oposes,
                velocities=ovels,
                indexed_by_env_id=False,
            )

        self.beng.sync_rl_views_gpu()
        # Update qpos_t root z if min_ground_clearance lifted any robot on reset
        ap_root = self.beng.abd_poses_tensor()[ids, 0]
        self.qpos_t[ids, ra : ra + 3] = ap_root[:, 0:3] + self.offset_t[ids]

        self.pending_t.zero_()
        self.last_qpos.copy_(self.qpos_t)
        self.last_qvel.copy_(self.qvel_t)
        self.stats["imported"] += count
        return count

    def softbox_views(self):
        """Return ``(positions_world [B, N_part, 3], velocities [B, N_part, 3])`` zero-copy GPU tensors."""
        if self.softbox is None:
            raise RuntimeError("softbox_views() called without SOFTBOX scene configured")
        fp = self.beng.fem_positions_tensor()
        fv = self.beng.fem_velocities_tensor()
        return fp + self._softbox_org_t, fv

    def softbox_reset(self, env_ids, rest=None) -> None:
        """Reset deformable carton + FEM box of ``env_ids`` to rest pose on GPU."""
        import torch

        if self.softbox is None:
            return
        ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, dtype=torch.long, device=self.dev)
        if ids.numel() == 0:
            return
        if rest is None:
            pos_local = self._softbox_rest_local_t.unsqueeze(0)
        else:
            r_t = torch.as_tensor(rest, dtype=torch.float32, device=self.dev)
            if r_t.ndim == 2:
                r_t = r_t.unsqueeze(0)
            pos_local = r_t - self._softbox_org_t
        self.beng.set_fem_state_tensor(
            ids,
            positions=pos_local,
            velocities=None,
            local_fem_offset=0,
            local_fem_count=self.softbox["npart"],
            indexed_by_env_id=False,
        )
        self.beng.sync_rl_views_gpu()

    def set_external_forces(self, mj_bodies, force, point, com) -> None:
        self.ext_steps += 1
        self.ext_max = max(self.ext_max, float(force.abs().max()))

    def step(self) -> None:
        import torch

        t0 = time.perf_counter()
        self._sync(force=False)

        # Submit GPU joint targets / implicit PD targets
        q_cur = self.qpos_t[:, self.h_qadr_t]
        qd_cur = self.qvel_t[:, self.h_dadr_t]
        if self.actuation == "target" and PHP.get("targets") is not None and self.hinge_target_dof is not None:
            q_des = PHP["targets"][:, self.hinge_target_dof].to(dtype=torch.float32)
            self.beng.set_pd_targets_tensor(q_des)
        else:
            ctrl_raw = self.backend.ctrl_t[:, self.h_act_clamped_t]
            tau_clip = torch.where(
                self.h_has_act_t,
                torch.clamp(ctrl_raw, self.h_tau_lo_t, self.h_tau_hi_t),
                torch.zeros_like(ctrl_raw),
            )
            # Implicit backward-Euler PD target matching MuJoCo implicitfast & Mortar PD route:
            # tau^{n+1} = tau_clip - kp*(q^{n+1} - q^n) - kd*(qd^{n+1} - qd^n)
            q_des = q_cur + (tau_clip + self.h_kd_t * qd_cur) * self.h_inv_kp_t
            self.beng.set_pd_targets_tensor(q_des)

        self.beng.step()
        st = self.beng.last_stats
        self.iterations_t.fill_(int(round(st.mean_newton_per_env_step)))
        self.pcg_iters_t.fill_(int(st.total_pcg_iters // max(1, int(st.total_newton_rounds))))

        # Export updated ABD root, 29 hinge joints, and any free rigid objects back into qpos_t / qvel_t
        ap = self.beng.abd_poses_tensor()
        av = self.beng.abd_velocities_tensor()
        qp = self.beng.dof_pos_tensor()
        qv = self.beng.dof_vel_tensor()

        ra, rd = self.root_qadr, self.root_dadr
        root_p = ap[:, 0, 0:3] + self.offset_t
        root_q = ap[:, 0, 3:7]
        root_v = av[:, 0, 0:3]
        root_w_local = quat_rotate_inv_wxyz(root_q, av[:, 0, 3:6])

        self.qpos_t[:, ra : ra + 3] = root_p
        self.qpos_t[:, ra + 3 : ra + 7] = root_q
        self.qvel_t[:, rd : rd + 3] = root_v
        self.qvel_t[:, rd + 3 : rd + 6] = root_w_local

        self.qpos_t[:, self.h_qadr_t] = qp
        self.qvel_t[:, self.h_dadr_t] = qv

        for fo in self.free_objects:
            qa, da, ob = fo["qadr"], fo["dadr"], fo["abd_id"]
            op = ap[:, ob, 0:3] + self.offset_t
            oq = ap[:, ob, 3:7]
            ov = av[:, ob, 0:3]
            ow_loc = quat_rotate_inv_wxyz(oq, av[:, ob, 3:6])
            self.qpos_t[:, qa : qa + 3] = op
            self.qpos_t[:, qa + 3 : qa + 7] = oq
            self.qvel_t[:, da : da + 3] = ov
            self.qvel_t[:, da + 3 : da + 6] = ow_loc

        # Quarantine / non-finite recovery guard
        quar_t = self.beng.env_quarantined_tensor()
        bad = (quar_t != 0) | (~(torch.isfinite(self.qpos_t).all(dim=1) & torch.isfinite(self.qvel_t).all(dim=1)))
        if bool(bad.any()):
            bad_ids = bad.nonzero(as_tuple=False).flatten()
            self.qpos_t[bad_ids] = self.last_qpos[bad_ids]
            self.qvel_t[bad_ids] = 0.0
            self.pending_t[bad_ids] = True
            self.stats["nonfinite"] += int(bad_ids.numel())

        unchanged = (self.qpos_t == self.last_qpos).all(dim=1) & (~bad)
        self.unchanged_count += unchanged.long()

        if self.qacc_t is not None:
            self.qacc_t.copy_((self.qvel_t - self.last_qvel) / self.dt)
        self.last_qpos.copy_(self.qpos_t)
        self.last_qvel.copy_(self.qvel_t)

        self.stats["steps"] += 1
        self.stats["step_seconds"] += time.perf_counter() - t0
        self.stats["not_moved"] = int(self.unchanged_count.sum().item())
        self.stats["newton_iters_total"] += int(st.total_active_env_newton)
        self.stats["newton_iters_max"] = max(self.stats["newton_iters_max"], int(st.total_newton_rounds))
        self.stats["pcg_iters_total"] += int(st.total_pcg_iters)
        self.stats["pcg_graph_launches"] += int(st.pcg_graph_launches)
        self.stats["pcg_spd_fallbacks"] += int(st.pcg_spd_fallbacks)
        self.stats["overflow_rollbacks"] += int(st.overflow_rollbacks)
        self.stats["quarantined_envs"] = max(self.stats["quarantined_envs"], int(st.quarantined_envs))

        if self.report_every > 0 and (self.stats["steps"] % self.report_every == 0):
            s = self.summary(audit_min_dist=False)
            print(
                f"[stiffgipc-holo] steps={s['steps']} | {s['ms_per_physics_step']:.2f} ms/step "
                f"({s['env_steps_per_sec']:.1f} env-steps/s) | not_moved={s['not_moved']} | "
                f"nonfinite={s['nonfinite']} | newton_mean={s['newton_iterations_mean']:.2f} | "
                f"graphs={s['pcg_graph_launches']} | spd_fb={s['pcg_spd_fallbacks']}",
                flush=True,
            )

    def summary(self, audit_min_dist: bool = True) -> dict:
        s = dict(self.stats)
        steps = max(int(s["steps"]), 1)
        world_steps = steps * self.n
        s["not_moved"] = int(self.unchanged_count.sum().item())
        s["not_moved_share"] = s["not_moved"] / world_steps
        s["worlds_ever_not_moved"] = int((self.unchanged_count > 0).sum().item())
        s["line_search_failed_share"] = 0.0
        s["worlds_ever_failed"] = 0
        s["newton_iterations_mean"] = round(float(s["newton_iters_total"]) / world_steps, 3)
        s["newton_iterations_max"] = int(s["newton_iters_max"])
        s["ms_per_physics_step"] = round(1000.0 * float(s["step_seconds"]) / steps, 3)
        s["env_steps_per_sec"] = round(world_steps / max(float(s["step_seconds"]), 1.0e-9), 2)
        s["steps_with_external_forces"] = int(self.ext_steps)
        s["largest_external_force_N"] = round(float(self.ext_max), 2)
        if audit_min_dist:
            try:
                md = self.beng.compute_min_distance()
                s["min_distance_min_mm"] = round(1000.0 * float(np.min(md)), 4)
                s["min_distance_mean_mm"] = round(1000.0 * float(np.mean(md)), 4)
            except Exception:
                pass
        return s


def _make_holo_backend_class():
    from mjw_fix import FixedWarpBackend
    import torch
    import warp as wp

    class StiffGipcHoloBackend(FixedWarpBackend):
        """Drop-in holosoma WarpBackend powered by Stiff-GIPC v0.10.0 BatchedEngine."""

        core: Optional[StiffGipcHoloCore] = None

        def __init__(self, model, data, config, device):
            armature = PHP.get("armature")
            if armature:
                import mujoco as mujoco_

                for j in range(model.njnt):
                    name = mujoco_.mj_id2name(model, mujoco_.mjtObj.mjOBJ_JOINT, j) or ""
                    key = next((k for k in armature if name == k or name.endswith("_" + k)), None)
                    if key is not None and model.jnt_type[j] == mujoco_.mjtJoint.mjJNT_HINGE:
                        model.dof_armature[int(model.jnt_dofadr[j])] = float(armature[key])
            super().__init__(model, data, config, device)
            self.older_holosoma = not hasattr(self, "_body_contact_forces")
            if self.older_holosoma:
                import mujoco_warp

                self.mjw = mujoco_warp
                with wp.ScopedDevice(self.mjw_device):
                    self._body_contact_forces = wp.zeros((self.num_envs, model.nbody, 3), dtype=float)
                self._body_contact_forces_t = wp.to_torch(self._body_contact_forces)
                self.subtree_com_t = wp.to_torch(self.mjw_data.subtree_com)
                self.root_of_body_t = torch.as_tensor(
                    np.asarray(model.body_rootid), device=self.subtree_com_t.device, dtype=torch.long
                )
                self._physics_time = 0.0
                self.kin_qpos = None
                self.kin_qvel = None
                self.kinematics_refreshes = 0

        def refresh_kinematics(self):
            with wp.ScopedDevice(self.mjw_device):
                self.mjw.kinematics(self.mjw_model, self.mjw_data)
                self.mjw.com_pos(self.mjw_model, self.mjw_data)
                self.mjw.com_vel(self.mjw_model, self.mjw_data)
            if self.kin_qpos is None:
                self.kin_qpos = self.qpos_t.clone()
                self.kin_qvel = self.qvel_t.clone()
            else:
                self.kin_qpos.copy_(self.qpos_t)
                self.kin_qvel.copy_(self.qvel_t)

        def compute_contact_forces(self):
            return self._body_contact_forces_t if self.older_holosoma else super().compute_contact_forces()

        def get_rigid_body_state_views(self):
            if self.older_holosoma and (
                self.kin_qpos is None
                or not (torch.equal(self.qpos_t, self.kin_qpos) and torch.equal(self.qvel_t, self.kin_qvel))
            ):
                self.refresh_kinematics()
                self.kinematics_refreshes += 1
            positions, orientations, linear_vel, angular_vel = super().get_rigid_body_state_views()
            if self.older_holosoma:
                linear_vel = linear_vel + torch.cross(
                    angular_vel, positions - self.subtree_com_t[:, self.root_of_body_t], dim=-1
                )
            return positions, orientations, linear_vel, angular_vel

        def initialize_state(self, model, data):
            super().initialize_state(model, data)
            if self.core is not None:
                self.core.mark_all()

        def step(self):
            with wp.ScopedDevice(self.mjw_device):
                if self.core is None:
                    self.fix_mass_constants()
                    self.core = StiffGipcHoloCore(self)
                self.core.step()
            if self.older_holosoma:
                self.refresh_kinematics()
            self._physics_time += float(self.model.opt.timestep)
            self._kinematics_pending = True

    return StiffGipcHoloBackend


def install():
    """Install ``StiffGipcHoloBackend`` as holosoma's MuJoCo ``WarpBackend`` and capture ``CONTROL_TERM``."""
    import holosoma.simulator.mujoco.mujoco as module
    from holosoma.managers.action.terms.joint_control import JointPositionActionTerm

    backend_cls = _make_holo_backend_class()
    module.WarpBackend = backend_cls
    original = JointPositionActionTerm.__init__

    def init(self, *args, **kwargs):
        global CONTROL_TERM
        original(self, *args, **kwargs)
        CONTROL_TERM = self

    if getattr(JointPositionActionTerm.__init__, "_stiffgipc_wrapped", False) is False:
        init._stiffgipc_wrapped = True
        JointPositionActionTerm.__init__ = init

    target_term = getattr(sys.modules[JointPositionActionTerm.__module__], "JointPositionTargetActionTerm", None)
    if target_term is not None and not getattr(target_term.__init__, "_stiffgipc_wrapped", False):
        original_target = target_term.__init__

        def init_target(self, *args, **kwargs):
            global CONTROL_TERM
            original_target(self, *args, **kwargs)
            CONTROL_TERM = self

        init_target._stiffgipc_wrapped = True
        target_term.__init__ = init_target

    return backend_cls
