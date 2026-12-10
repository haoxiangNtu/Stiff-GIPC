"""Native B-IPC Batched Simulation Engine wrapper (Sharing Structure, Not Decisions)."""

from __future__ import annotations

from typing import Optional
import numpy as np

from stiff_physics.engine import Engine, _C


class BatchedConfig:
    """Configuration for BatchedEngine (native B-IPC solver)."""

    def __init__(
        self,
        num_envs: int = 1,
        schedule: str = "refill",
        initial_dcd_cap: int = 256,
        initial_ccd_cap: int = 512,
        initial_lr_cap: int = 768,
        pcg_check_interval: int = 8,
        enable_multilevel_mas: bool = True,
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

    def __repr__(self) -> str:
        return (
            f"BatchedConfig(num_envs={self._cfg.num_envs}, "
            f"schedule={self._cfg.schedule!r})"
        )


class BatchedEngine:
    """Native B-IPC multi-world parallel solver sharing a single read-only SceneTemplate.

    Constructed from any finalized single-world ``stiff_physics.Engine`` template:

        tmpl = Engine(cfg)
        ...  # load meshes / URDFs / ground
        tmpl.finalize()

        beng = BatchedEngine(tmpl, num_envs=1024, schedule="refill")
        beng.set_window_controls(ctrl_KxBxD)
        beng.step_window(K)
        verts = beng.get_vertices_batch()  # shape (B, V, 3)
    """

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
                cuda_device=dev,
            )
        elif num_envs is not None:
            config._cfg.num_envs = int(num_envs)

        self._config = config
        self._native = _C.BatchedSimEngine()
        self._native.init_from_sim_engine(native_tmpl, config.native)

    @property
    def num_envs(self) -> int:
        return self._native.num_envs()

    @property
    def env_stride(self) -> int:
        return self._native.env_stride()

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
    def vram_allocated_bytes(self) -> int:
        return int(self._native.vram_allocated_bytes())

    @property
    def last_stats(self):
        return self._native.last_stats()

    def reset(self) -> None:
        self._native.reset()

    def set_prismatic_joint_axes(self, prismatic_joint_idx: int, world_axes: np.ndarray) -> None:
        axes = np.asarray(world_axes, dtype=np.float64)
        self._native.set_prismatic_joint_axes(int(prismatic_joint_idx), axes)

    def set_drive_targets(self, targets: np.ndarray) -> None:
        arr = np.asarray(targets, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.broadcast_to(arr[None, :], (self.num_envs, arr.shape[0])).copy()
        self._native.set_drive_targets(arr)

    def set_window_controls(self, targets: np.ndarray) -> None:
        arr = np.asarray(targets, dtype=np.float64)
        self._native.set_window_controls(arr)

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
