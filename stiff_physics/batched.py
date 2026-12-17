"""Native B-IPC Batched Simulation Engine wrapper (Sharing Structure, Not Decisions) — v0.9.2 RL Ready."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from stiff_physics.engine import Engine, _C


def _is_torch_cuda_tensor(x) -> bool:
    return hasattr(x, "is_cuda") and bool(x.is_cuda) and hasattr(x, "data_ptr")


def _prep_cuda_float_tensor(x, expected_dev: int, expected_shape: Optional[Tuple[int, ...]] = None):
    import torch

    if not torch.is_tensor(x):
        x = torch.as_tensor(x, dtype=torch.float32, device=f"cuda:{expected_dev}")
    elif not x.is_cuda or x.device.index != expected_dev:
        x = x.to(device=f"cuda:{expected_dev}")
    if x.dtype not in (torch.float32, torch.float64):
        x = x.to(dtype=torch.float32)
    if expected_shape is not None and tuple(x.shape) != tuple(expected_shape):
        raise ValueError(f"Expected CUDA tensor shape {expected_shape}, got {tuple(x.shape)}")
    if not x.is_contiguous():
        x = x.contiguous()
    return x, (x.dtype == torch.float32)


def _prep_cuda_env_ids(env_ids, expected_dev: int) -> Tuple[int, int, bool, object]:
    """Return (data_ptr, n_ids, is_int64, keepalive_tensor)."""
    import torch

    if env_ids is None:
        return 0, -1, True, None
    if not torch.is_tensor(env_ids):
        t = torch.as_tensor(env_ids, dtype=torch.int64, device=f"cuda:{expected_dev}")
    else:
        t = env_ids
        if t.dtype == torch.bool:
            t = torch.nonzero(t, as_tuple=False).squeeze(-1)
        if not t.is_cuda or t.device.index != expected_dev:
            t = t.to(device=f"cuda:{expected_dev}")
        if t.dtype not in (torch.int32, torch.int64):
            t = t.to(dtype=torch.int64)
    t = t.reshape(-1)
    if not t.is_contiguous():
        t = t.contiguous()
    return int(t.data_ptr()), int(t.numel()), (t.dtype == torch.int64), t


class BatchedConfig:
    """Configuration for BatchedEngine (native B-IPC solver, v0.9.2 RL upgrades)."""

    def __init__(
        self,
        num_envs: int = 1,
        schedule: str = "refill",
        initial_dcd_cap: int = 256,
        initial_ccd_cap: int = 512,
        initial_lr_cap: int = 768,
        pcg_check_interval: int = 8,
        enable_multilevel_mas: bool = True,
        use_cuda_graph: bool = True,
        use_fp32_pcg: bool = False,
        auto_sync_rl_views: bool = False,
        cuda_device: int = 0,
    ):
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if schedule not in ("refill", "lockstep"):
            raise ValueError(f"schedule must be 'refill' or 'lockstep', got {schedule!r}")

        self._cfg = _C.BatchedConfig()
        self._cfg.num_envs = int(num_envs)
        self._cfg.schedule = str(schedule)
        self._cfg.initial_dcd_cap = int(initial_dcd_cap)
        self._cfg.initial_ccd_cap = int(initial_ccd_cap)
        self._cfg.initial_lr_cap = int(initial_lr_cap)
        self._cfg.pcg_check_interval = int(pcg_check_interval)
        self._cfg.enable_multilevel_mas = bool(enable_multilevel_mas)
        self._cfg.use_cuda_graph = bool(use_cuda_graph)
        self._cfg.use_fp32_pcg = bool(use_fp32_pcg)
        self._cfg.auto_sync_rl_views = bool(auto_sync_rl_views)
        self._cfg.cuda_device = int(cuda_device)

    @property
    def native(self) -> _C.BatchedConfig:
        return self._cfg

    @property
    def num_envs(self) -> int:
        return self._cfg.num_envs

    @property
    def schedule(self) -> str:
        return self._cfg.schedule

    @property
    def use_cuda_graph(self) -> bool:
        return bool(self._cfg.use_cuda_graph)

    @property
    def use_fp32_pcg(self) -> bool:
        return bool(self._cfg.use_fp32_pcg)

    def __repr__(self) -> str:
        return (
            f"BatchedConfig(num_envs={self._cfg.num_envs}, "
            f"schedule={self._cfg.schedule!r}, "
            f"use_cuda_graph={self._cfg.use_cuda_graph}, "
            f"use_fp32_pcg={self._cfg.use_fp32_pcg})"
        )


class BatchedEngine:
    """Native B-IPC multi-world parallel solver with Zero-Copy PyTorch/DLPack RL Views,
    Device CUDA Graph PCG capture, and Optional FP32 Mixed-Precision PCG inner loop."""

    def __init__(
        self,
        template_engine: Engine,
        config: Optional[BatchedConfig] = None,
        *,
        num_envs: Optional[int] = None,
        schedule: str = "refill",
        initial_dcd_cap: int = 256,
        initial_ccd_cap: int = 512,
        initial_lr_cap: int = 768,
        pcg_check_interval: int = 8,
        enable_multilevel_mas: bool = True,
        use_cuda_graph: bool = True,
        use_fp32_pcg: bool = False,
        auto_sync_rl_views: bool = False,
        cuda_device: Optional[int] = None,
    ):
        native_tmpl = getattr(template_engine, "_engine", template_engine)
        if config is None:
            dev = (
                int(cuda_device)
                if cuda_device is not None
                else int(getattr(getattr(template_engine, "_config", None), "_cfg", native_tmpl.config()).cuda_device)
            )
            config = BatchedConfig(
                num_envs=int(num_envs if num_envs is not None else 1),
                schedule=schedule,
                initial_dcd_cap=initial_dcd_cap,
                initial_ccd_cap=initial_ccd_cap,
                initial_lr_cap=initial_lr_cap,
                pcg_check_interval=pcg_check_interval,
                enable_multilevel_mas=enable_multilevel_mas,
                use_cuda_graph=use_cuda_graph,
                use_fp32_pcg=use_fp32_pcg,
                auto_sync_rl_views=auto_sync_rl_views,
                cuda_device=dev,
            )
        elif num_envs is not None:
            config._cfg.num_envs = int(num_envs)

        self._config = config
        self._native = _C.BatchedSimEngine()
        self._native.init_from_sim_engine(native_tmpl, config.native)
        self._view_cache: Dict[str, object] = {}

    @property
    def num_envs(self) -> int:
        return self._native.num_envs()

    @property
    def env_stride(self) -> int:
        return self._native.env_stride()

    @property
    def cuda_device(self) -> int:
        return self._native.cuda_device()

    @property
    def num_vertices(self) -> int:
        return self._native.num_vertices()

    @property
    def num_fem_vertices(self) -> int:
        return self._native.num_fem_vertices()

    @property
    def num_abd_bodies(self) -> int:
        return self._native.num_abd_bodies()

    @property
    def num_revolute_drives(self) -> int:
        return self._native.num_revolute_drives()

    @property
    def num_prismatic_drives(self) -> int:
        return self._native.num_prismatic_drives()

    @property
    def num_total_drives(self) -> int:
        return self._native.num_total_drives()

    @property
    def num_magnetic_dipoles(self) -> int:
        return int(self._native.num_magnetic_dipoles())

    @property
    def num_magnetic_pairs(self) -> int:
        return int(self._native.num_magnetic_pairs())

    @property
    def vram_allocated_bytes(self) -> int:
        return int(self._native.vram_allocated_bytes())

    @property
    def last_stats(self):
        return self._native.last_stats()

    @property
    def use_cuda_graph(self) -> bool:
        return bool(self._native.use_cuda_graph())

    @use_cuda_graph.setter
    def use_cuda_graph(self, enabled: bool) -> None:
        self._native.set_use_cuda_graph(bool(enabled))

    @property
    def use_fp32_pcg(self) -> bool:
        return bool(self._native.use_fp32_pcg())

    @use_fp32_pcg.setter
    def use_fp32_pcg(self, enabled: bool) -> None:
        self._native.set_use_fp32_pcg(bool(enabled))

    @property
    def auto_sync_rl_views(self) -> bool:
        return bool(self._native.auto_sync_rl_views())

    @auto_sync_rl_views.setter
    def auto_sync_rl_views(self, enabled: bool) -> None:
        self._native.set_auto_sync_rl_views(bool(enabled))

    def reset(self) -> None:
        self._native.reset()

    def set_joint_pd_params(self, kp, kd, armature=None) -> None:
        nd = self.num_total_drives
        kp_a = np.broadcast_to(np.asarray(kp, dtype=np.float64), (nd,)).copy()
        kd_a = np.broadcast_to(np.asarray(kd, dtype=np.float64), (nd,)).copy()
        if armature is None:
            arm_a = np.zeros(nd, dtype=np.float64)
        else:
            arm_a = np.broadcast_to(np.asarray(armature, dtype=np.float64), (nd,)).copy()
        self._native.set_joint_pd_params(kp_a, kd_a, arm_a)

    def clear_joint_pd_params(self) -> None:
        self._native.clear_joint_pd_params()

    def set_abd_reference_frames(self, ref_pos: np.ndarray, ref_rot: np.ndarray) -> None:
        nb = self.num_abd_bodies
        pos_a = np.asarray(ref_pos, dtype=np.float64).reshape(nb, 3)
        rot_a = np.asarray(ref_rot, dtype=np.float64).reshape(nb, 3, 3)
        self._native.set_abd_reference_frames(pos_a, rot_a)

    def balance_abd_orthogonality(self, min_ratio: float = 2.0) -> None:
        self._native.balance_abd_orthogonality(float(min_ratio))

    def set_prismatic_joint_axes(self, prismatic_joint_idx: int, world_axes: np.ndarray) -> None:
        axes = np.asarray(world_axes, dtype=np.float64)
        self._native.set_prismatic_joint_axes(int(prismatic_joint_idx), axes)

    def set_env_magnet_scales(self, scales) -> None:
        """Set per-environment permanent-magnet strength multipliers [num_envs].

        Accepts a scalar, 1D NumPy array, or CUDA PyTorch tensor (zero-copy GPU write)
        for RL Domain Randomization (e.g. NdFeB B_r manufacturing tolerances).
        """
        if _is_torch_cuda_tensor(scales):
            t, is_f32 = _prep_cuda_float_tensor(scales.reshape(-1), self.cuda_device, (self.num_envs,))
            self._native.set_env_magnet_scales_cuda(int(t.data_ptr()), is_f32)
            return
        arr = np.broadcast_to(np.asarray(scales, dtype=np.float64), (self.num_envs,)).copy()
        self._native.set_env_magnet_scales(arr)

    def get_magnetic_wrenches(self, body_id: int):
        """Return ``(forces_Bx3 (N), torques_Bx3 (N*m about body COM), energy_B (J))``."""
        return self._native.get_magnetic_wrenches(int(body_id))

    def set_drive_targets(self, targets) -> None:
        if _is_torch_cuda_tensor(targets):
            self.set_drive_targets_tensor(targets)
            return
        arr = np.asarray(targets, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.broadcast_to(arr[None, :], (self.num_envs, arr.shape[0])).copy()
        self._native.set_drive_targets(arr)

    def set_window_controls(self, targets) -> None:
        if _is_torch_cuda_tensor(targets):
            self.set_window_controls_tensor(targets)
            return
        arr = np.asarray(targets, dtype=np.float64)
        self._native.set_window_controls(arr)

    # ---- Zero-Copy PyTorch / DLPack Tensor Controls & Persistent Views ----

    def set_drive_targets_tensor(self, targets) -> None:
        import torch

        nd = self.num_total_drives
        if nd <= 0:
            return
        if torch.is_tensor(targets) and targets.ndim == 1:
            targets = targets.unsqueeze(0).expand(self.num_envs, nd)
        t, is_f32 = _prep_cuda_float_tensor(targets, self.cuda_device, (self.num_envs, nd))
        self._native.set_drive_targets_cuda(int(t.data_ptr()), is_f32)

    def set_pd_targets_tensor(self, targets, qd_targets=None, torque_bias=None) -> None:
        import torch

        nd = self.num_total_drives
        if nd <= 0:
            return
        if torch.is_tensor(targets) and targets.ndim == 1:
            targets = targets.unsqueeze(0).expand(self.num_envs, nd)
        tq, is_f32 = _prep_cuda_float_tensor(targets, self.cuda_device, (self.num_envs, nd))
        target_dtype = tq.dtype

        qd_ptr = 0
        tqd = None
        if qd_targets is not None:
            if torch.is_tensor(qd_targets) and qd_targets.ndim == 1:
                qd_targets = qd_targets.unsqueeze(0).expand(self.num_envs, nd)
            tqd, _ = _prep_cuda_float_tensor(qd_targets, self.cuda_device, (self.num_envs, nd))
            if tqd.dtype != target_dtype:
                tqd = tqd.to(dtype=target_dtype).contiguous()
            qd_ptr = int(tqd.data_ptr())

        tau_ptr = 0
        ttau = None
        if torque_bias is not None:
            if torch.is_tensor(torque_bias) and torque_bias.ndim == 1:
                torque_bias = torque_bias.unsqueeze(0).expand(self.num_envs, nd)
            ttau, _ = _prep_cuda_float_tensor(torque_bias, self.cuda_device, (self.num_envs, nd))
            if ttau.dtype != target_dtype:
                ttau = ttau.to(dtype=target_dtype).contiguous()
            tau_ptr = int(ttau.data_ptr())

        self._native.set_pd_targets_cuda(int(tq.data_ptr()), qd_ptr, tau_ptr, is_f32)

    def set_window_controls_tensor(self, targets) -> None:
        import torch

        nd = self.num_total_drives
        if nd <= 0:
            return
        if not torch.is_tensor(targets):
            targets = torch.as_tensor(targets, dtype=torch.float32, device=f"cuda:{self.cuda_device}")
        if targets.ndim != 3 or targets.shape[1] != self.num_envs or targets.shape[2] != nd:
            raise ValueError(
                f"Expected window controls shape (K, {self.num_envs}, {nd}), got {tuple(targets.shape)}"
            )
        t, is_f32 = _prep_cuda_float_tensor(targets, self.cuda_device)
        self._native.set_window_controls_cuda(int(t.data_ptr()), int(t.shape[0]), is_f32)

    def sync_rl_views_gpu(self) -> None:
        self._native.sync_rl_views_gpu()

    def _get_cached_dlpack_tensor(self, key: str, dlpack_fn_name: str, sync: bool):
        import torch.utils.dlpack as dlpack

        if sync:
            self._native.sync_rl_views_gpu()
        t = self._view_cache.get(key)
        if t is None:
            cap = getattr(self._native, dlpack_fn_name)()
            t = dlpack.from_dlpack(cap)
            self._view_cache[key] = t
        return t

    def vertices_tensor(self, sync: bool = False):
        return self._get_cached_dlpack_tensor("vertices", "vertices_dlpack", sync)

    def fem_positions_tensor(self, sync: bool = False):
        return self._get_cached_dlpack_tensor("fem_pos", "fem_positions_dlpack", sync)

    def fem_velocities_tensor(self, sync: bool = False):
        return self._get_cached_dlpack_tensor("fem_vel", "fem_velocities_dlpack", sync)

    def abd_poses_tensor(self, sync: bool = False):
        return self._get_cached_dlpack_tensor("abd_poses", "abd_poses_dlpack", sync)

    def abd_velocities_tensor(self, sync: bool = False):
        return self._get_cached_dlpack_tensor("abd_vels", "abd_velocities_dlpack", sync)

    def dof_pos_tensor(self, sync: bool = False):
        return self._get_cached_dlpack_tensor("dof_pos", "dof_pos_dlpack", sync)

    def dof_vel_tensor(self, sync: bool = False):
        return self._get_cached_dlpack_tensor("dof_vel", "dof_vel_dlpack", sync)

    def env_status_tensor(self):
        return self._get_cached_dlpack_tensor("status", "env_status_dlpack", False)

    def env_quarantined_tensor(self):
        return self._get_cached_dlpack_tensor("quarantined", "env_quarantined_dlpack", False)

    # ---- Selective Per-World GPU Reset & Kinematic-Tree FK Takeover ----

    def reset_envs_tensor(self, env_ids=None) -> None:
        d_ptr, n_ids, is_i64, _keep = _prep_cuda_env_ids(env_ids, self.cuda_device)
        if n_ids < 0:
            self._native.reset_envs_cuda(0, self.num_envs, True)
        elif n_ids > 0:
            self._native.reset_envs_cuda(d_ptr, n_ids, is_i64)

    def set_articulation_state_tensor(
        self,
        env_ids=None,
        *,
        root_poses=None,
        root_velocities=None,
        dof_pos=None,
        dof_vel=None,
        root_body_id: int = -1,
        indexed_by_env_id: bool = False,
        min_ground_clearance: float = -1.0e30,
    ) -> None:
        import torch

        d_ids, n_ids, is_i64, _keep_ids = _prep_cuda_env_ids(env_ids, self.cuda_device)
        if n_ids < 0:
            n_ids = self.num_envs
            d_ids = 0
            indexed_by_env_id = True
        if n_ids == 0:
            return

        rows = self.num_envs if indexed_by_env_id else n_ids
        nd = self.num_total_drives
        dev = self.cuda_device

        tensors = []
        target_dtype = None
        for x in (root_poses, root_velocities, dof_pos, dof_vel):
            if x is not None and torch.is_tensor(x) and x.dtype in (torch.float32, torch.float64):
                target_dtype = x.dtype
                break
        if target_dtype is None:
            target_dtype = torch.float32

        def _opt_ptr(x, cols: int) -> int:
            if x is None or cols <= 0:
                return 0
            t, _ = _prep_cuda_float_tensor(x, dev, (rows, cols))
            if t.dtype != target_dtype:
                t = t.to(dtype=target_dtype).contiguous()
            tensors.append(t)
            return int(t.data_ptr())

        rp_ptr = _opt_ptr(root_poses, 7)
        rv_ptr = _opt_ptr(root_velocities, 6)
        qp_ptr = _opt_ptr(dof_pos, nd) if nd > 0 else 0
        qv_ptr = _opt_ptr(dof_vel, nd) if nd > 0 else 0

        self._native.set_articulation_state_cuda(
            d_ids,
            n_ids,
            is_i64,
            int(root_body_id),
            rp_ptr,
            rv_ptr,
            qp_ptr,
            qv_ptr,
            target_dtype == torch.float32,
            bool(indexed_by_env_id),
            float(min_ground_clearance),
        )

    def set_free_body_state_tensor(
        self,
        body_id: int,
        env_ids=None,
        *,
        poses=None,
        velocities=None,
        indexed_by_env_id: bool = False,
    ) -> None:
        import torch

        d_ids, n_ids, is_i64, _keep_ids = _prep_cuda_env_ids(env_ids, self.cuda_device)
        if n_ids < 0:
            n_ids = self.num_envs
            d_ids = 0
            indexed_by_env_id = True
        if n_ids == 0:
            return

        rows = self.num_envs if indexed_by_env_id else n_ids
        dev = self.cuda_device
        target_dtype = torch.float32
        for x in (poses, velocities):
            if x is not None and torch.is_tensor(x) and x.dtype in (torch.float32, torch.float64):
                target_dtype = x.dtype
                break

        tensors = []

        def _opt_ptr(x, cols: int) -> int:
            if x is None:
                return 0
            t, _ = _prep_cuda_float_tensor(x, dev, (rows, cols))
            if t.dtype != target_dtype:
                t = t.to(dtype=target_dtype).contiguous()
            tensors.append(t)
            return int(t.data_ptr())

        p_ptr = _opt_ptr(poses, 7)
        v_ptr = _opt_ptr(velocities, 6)
        self._native.set_free_body_state_cuda(
            d_ids,
            n_ids,
            is_i64,
            int(body_id),
            p_ptr,
            v_ptr,
            target_dtype == torch.float32,
            bool(indexed_by_env_id),
        )

    def set_fem_state_tensor(
        self,
        env_ids=None,
        *,
        positions=None,
        velocities=None,
        local_fem_offset: int = 0,
        local_fem_count: int = -1,
        indexed_by_env_id: bool = False,
    ) -> None:
        import torch

        nfv = self.num_fem_vertices
        if nfv <= 0:
            return
        d_ids, n_ids, is_i64, _keep_ids = _prep_cuda_env_ids(env_ids, self.cuda_device)
        if n_ids < 0:
            n_ids = self.num_envs
            d_ids = 0
            indexed_by_env_id = True
        if n_ids == 0:
            return

        off = max(0, int(local_fem_offset))
        cnt = (nfv - off) if local_fem_count < 0 else min(int(local_fem_count), nfv - off)
        if cnt <= 0:
            return

        dev = self.cuda_device
        target_dtype = torch.float32
        for x in (positions, velocities):
            if x is not None and torch.is_tensor(x) and x.dtype in (torch.float32, torch.float64):
                target_dtype = x.dtype
                break

        broadcast_single = False
        rows = self.num_envs if indexed_by_env_id else n_ids
        tensors = []

        def _prep_fem(x):
            nonlocal broadcast_single
            if x is None:
                return 0
            if not torch.is_tensor(x):
                x = torch.as_tensor(x, dtype=target_dtype, device=f"cuda:{dev}")
            if x.ndim == 2 and tuple(x.shape) == (cnt, 3):
                x = x.unsqueeze(0)
            if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == cnt and x.shape[2] == 3 and rows > 1:
                broadcast_single = True
                t, _ = _prep_cuda_float_tensor(x, dev, (1, cnt, 3))
            else:
                t, _ = _prep_cuda_float_tensor(x, dev, (rows, cnt, 3))
            if t.dtype != target_dtype:
                t = t.to(dtype=target_dtype).contiguous()
            tensors.append(t)
            return int(t.data_ptr())

        pos_ptr = _prep_fem(positions)
        vel_ptr = _prep_fem(velocities)
        self._native.set_fem_state_cuda(
            d_ids,
            n_ids,
            is_i64,
            pos_ptr,
            vel_ptr,
            off,
            cnt,
            target_dtype == torch.float32,
            bool(indexed_by_env_id),
            bool(broadcast_single),
        )

    # ---- Execution & Legacy NumPy Export API ----

    def step(self) -> None:
        self._native.step()

    def step_window(self, window_steps: int, schedule: str = "") -> None:
        self._native.step_window(int(window_steps), str(schedule))

    def get_vertices_batch(self) -> np.ndarray:
        return self._native.get_vertices_batch()

    def get_env_vertices(self, env_id: int) -> np.ndarray:
        return self._native.get_env_vertices(int(env_id))

    def set_env_vertices(self, env_id: int, vertices: np.ndarray) -> None:
        self._native.set_env_vertices(int(env_id), np.asarray(vertices, dtype=np.float64))

    def get_abd_q_batch(self) -> np.ndarray:
        return self._native.get_abd_q_batch()

    def set_env_abd_q(self, env_id: int, q: np.ndarray) -> None:
        self._native.set_env_abd_q(int(env_id), np.asarray(q, dtype=np.float64))

    def get_env_status(self) -> np.ndarray:
        return self._native.get_env_status()

    def get_env_steps_completed(self) -> np.ndarray:
        return self._native.get_env_steps_completed()

    def get_env_newton_iters(self) -> np.ndarray:
        return self._native.get_env_newton_iters()

    def compute_min_distance(self) -> np.ndarray:
        return self._native.compute_min_distance()
