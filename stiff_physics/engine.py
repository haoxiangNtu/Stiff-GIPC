"""Thin Python wrapper around the pystiffgipc C++ module."""

from __future__ import annotations

import os
import sys
import sysconfig
import numpy as np
from pathlib import Path
from typing import Optional


_INSTALLED_MODE = False

def _import_native():
    """Import pystiffgipc from the installed _native/ sub-package first,
    falling back to the development build/ directory.

    Override path via env var STIFFGIPC_NATIVE_DIR — useful when working
    in a worktree whose build/ should be used instead of the venv's
    installed _native/ (which may point at a different worktree).
    """
    global _INSTALLED_MODE

    # 0. Env-var override (worktree dev workflow) — always wins
    override = os.environ.get("STIFFGIPC_NATIVE_DIR")
    if override:
        if os.path.isdir(override) and override not in sys.path:
            sys.path.insert(0, override)
        try:
            import pystiffgipc
            return pystiffgipc
        except ImportError as exc:
            raise ImportError(
                f"STIFFGIPC_NATIVE_DIR={override} but pystiffgipc not "
                f"importable from there ({exc})") from exc

    # 1. Try installed location (wheel / pip install -e .)
    try:
        from stiff_physics._native import pystiffgipc
        _INSTALLED_MODE = True
        return pystiffgipc
    except ImportError:
        pass

    # 2. Fallback: dev build directory next to the project root.
    #
    # Keep ABI-specific build dirs ahead of the generic "build/" dir.  This
    # worktree may contain both py3.11 and py3.12 extension modules; loading a
    # stale py3.12 module from build/ against a freshly rebuilt core library can
    # corrupt SimEngineConfig layout (e.g. cuda_device is read from the wrong
    # offset).  Newton/IsaacLab py3.12 should therefore resolve build_312 first.
    _project_root = Path(__file__).resolve().parent.parent
    py_tag = f"{sys.version_info.major}{sys.version_info.minor}"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    build_dirs = [
        _project_root / f"build_{py_tag}",
        _project_root / "build",
    ]
    for _build_dir in build_dirs:
        if not _build_dir.is_dir():
            continue
        if ext_suffix and not any(_build_dir.glob(f"pystiffgipc*{ext_suffix}")):
            continue
        bd = str(_build_dir)
        if bd not in sys.path:
            sys.path.insert(0, bd)
        try:
            import pystiffgipc
            return pystiffgipc
        except ImportError:
            try:
                sys.path.remove(bd)
            except ValueError:
                pass

    raise ImportError(
        "pystiffgipc C++ module not found. "
        "Install the stiff-physics wheel, or build with: "
        "cmake -DBUILD_PYTHON_BINDINGS=ON .. && make pystiffgipc"
    )


_C = _import_native()

_PACKAGE_DATA_DIR = Path(__file__).resolve().parent / "data"


class BodyView:
    """A read-only view of one body's slice of the global vertex/face arrays.

    Lightweight — holds no data of its own; every accessor re-slices the
    engine's current state. Cheap because slicing is a numpy view, but the
    `get_vertices()` slice DOES reflect the latest engine.step() (you don't
    need to fetch a fresh BodyView each frame).

    Use `Engine.get_bodies()` / `get_abd_body(id)` / `get_fem_body(id)` to
    obtain BodyViews — don't construct directly.
    """

    __slots__ = ("_engine", "_record")

    def __init__(self, engine: "Engine", record):
        self._engine = engine
        self._record = record

    @property
    def kind(self) -> str:
        """'ABD' (rigid affine body) or 'FEM' (deformable)."""
        return "ABD" if self._record.body_type == 0 else "FEM"

    @property
    def body_id(self) -> int:
        """Index within this body's kind (e.g. 0..N-1 for ABD bodies)."""
        return self._record.body_offset

    @property
    def label(self) -> str:
        """URDF link name (e.g. 'link_base'), .obj filename, or other source label."""
        return self._record.label

    @property
    def asset_id(self) -> int:
        """Shared MeshAsset id (-1 if not from a shared asset)."""
        return self._record.asset_id

    @property
    def instance_id(self) -> int:
        """Instance index for instanced loads (0 if not instanced)."""
        return self._record.instance_id

    @property
    def vertex_offset(self) -> int:
        """Start index in engine.get_vertices()."""
        return self._record.vertex_offset

    @property
    def vertex_count(self) -> int:
        return self._record.vertex_count

    def get_vertices(self) -> np.ndarray:
        """Current deformed vertices for this body, shape (vertex_count, 3)."""
        v = self._engine.get_vertices()
        s = self._record.vertex_offset
        return v[s : s + self._record.vertex_count]

    def get_vertex_velocities(self) -> np.ndarray:
        v = self._engine.get_vertex_velocities()
        s = self._record.vertex_offset
        return v[s : s + self._record.vertex_count]

    def get_surface_faces(self, local_indices: bool = True) -> np.ndarray:
        """Surface triangles belonging to this body.

        Args:
            local_indices: when True (default), vertex refs are 0-based for
                this body so faces directly index into self.get_vertices().
                Set False to keep global indices that match
                engine.get_vertices().
        """
        all_faces = self._engine.get_surface_faces()
        s = self._record.vertex_offset
        e = s + self._record.vertex_count
        if self._record.vertex_count == 0:
            return np.empty((0, all_faces.shape[1]), dtype=all_faces.dtype)
        in_range = ((all_faces >= s) & (all_faces < e)).all(axis=1)
        body_faces = all_faces[in_range]
        if local_indices:
            body_faces = (body_faces - s).astype(all_faces.dtype, copy=False)
        return body_faces

    def __repr__(self) -> str:
        return (f"BodyView(kind={self.kind} body_id={self.body_id} "
                f"label='{self.label}' verts={self.vertex_count})")


# ---------------------------------------------------------------------------
# Multi-env execution modes. Three tiers, each a superset of the previous:
#   "merged"   (A) — baseline v0.6.x: all envs in one merged solve. Fastest, but
#                    NO per-env isolation (cross-env contact possible, merged-bbox
#                    dHat). Correct only for single-env or well-separated envs.
#   "isolated" (B) — per-env DECOUPLED physics: env-id collision isolation, per-env
#                    BVH, per-env κ (absolute dHat), per-env line-search + segmented
#                    per-env PCG. Each env is a physically-correct independent sim.
#                    Does NOT guarantee bit-identical / batch-invariant results.
#   "strict"   (C) — isolated + deterministic kernels/canonical contact ordering.
#                    Guarantees repeatability for a fixed scene and batch layout.
#                    Cross-batch-size identity remains a validation target, not a
#                    public contract. Slowest.
# The mode resolves to the low-level STIFF_* flags below (which stay available as
# per-feature debug overrides). An explicitly-set STIFF_* env var always wins
# (setdefault). STIFF_MULTIENV_MODE overrides the Config field.
_MULTIENV_ISOLATED_FLAGS = [
    "STIFF_BVH_ENVDET",       # env-major LBVH + env-id subtree & emission isolation
    "STIFF_DECOUPLE_THRESH",  # absolute dHat + per-group κ gating (+ N-invariant meanMass)
    "STIFF_PERGROUP_KAPPA",   # per-env barrier/friction/init κ
    "STIFF_SEGMENTED_PCG",    # block-diagonal per-env PCG (own α/β/convergence)
    "STIFF_PERENV_ALPHA",     # per-env line-search α
    "STIFF_PERENV_MASK_DEV",  # zero-D2H device active-env masking for converged envs
]
_MULTIENV_STRICT_EXTRA = [
    "STIFF_PERENV_BVH",       # per-env broad-phase BVH (strict cross-batch bit-identity)
    "STIFF_PERENV_PAR",       # K-stream concurrent per-env BVH build+query
    "STIFF_EE_CANON",         # canonical edge-edge emission order
    "STIFF_EE_DETGATE",       # deterministic EE dedup gate
    "STIFF_CCD_CANON",        # canonical CCD emission order
    "STIFF_SPMV_DET",         # deterministic (order-independent) SpMV
]
_MULTIENV_ISOLATED_ONLY = []   # (empty: PAR qualified for strict and moved into the base list)
_MULTIENV_MODE_ALIASES = {
    "0": "merged", "merged": "merged", "a": "merged",
    "1": "isolated", "isolated": "isolated", "decoupled": "isolated", "b": "isolated",
    "2": "strict", "strict": "strict", "deterministic": "strict", "c": "strict",
}


# [audit v0.8.5.1] os.environ.setdefault is PROCESS-global: with two Engines in
# one process, flags set for the first silently leaked into the second (e.g.
# Engine(strict) then Engine(merged) ran the second engine with strict flags).
# Track exactly the key:value pairs THIS module set — per feature group, so the
# mode flags and the per_env_exit flags retract independently — and retract only
# ours: user-set or user-modified env vars are never touched (an explicit
# STIFF_* env var still always wins).
_MODE_FLAGS_SET_BY_US: dict = {}
_PEE_FLAGS_SET_BY_US: dict = {}


def _setdefault_tracked(registry: dict, key: str, value: str) -> None:
    import os
    if key not in os.environ:
        os.environ[key] = value
        registry[key] = value


def _retract_our_flags(registry: dict, keep: set = frozenset()) -> None:
    import os
    for key, val in list(registry.items()):
        if key in keep:
            continue
        if os.environ.get(key) == val:   # untouched since we set it
            del os.environ[key]
        del registry[key]                # user changed it -> it is theirs now


def resolve_multienv_mode(mode: str = "merged") -> str:
    """Set the STIFF_* env flags for the requested multi-env mode (setdefault, so
    explicit STIFF_* env vars win). STIFF_MULTIENV_MODE overrides `mode`. Returns
    the canonical mode name. Idempotent; safe to call once per Engine. Flags this
    module itself set for a PREVIOUS mode in the same process are retracted first
    (multi-Engine processes no longer leak the first engine's mode into the next)."""
    import os
    raw = os.environ.get("STIFF_MULTIENV_MODE", mode)
    canon = _MULTIENV_MODE_ALIASES.get(str(raw).strip().lower())
    if canon is None:
        raise ValueError(
            f"unknown multienv_mode {raw!r}; use merged/isolated/strict (or 0/1/2)")
    flags = []
    if canon == "isolated":
        flags = _MULTIENV_ISOLATED_FLAGS + _MULTIENV_ISOLATED_ONLY
    elif canon == "strict":
        flags = _MULTIENV_ISOLATED_FLAGS + _MULTIENV_STRICT_EXTRA
    mode_keep = set(flags) | ({"STIFF_EE_LB"} if canon == "merged" else set())
    _retract_our_flags(_MODE_FLAGS_SET_BY_US, keep=mode_keep)
    for f in flags:
        _setdefault_tracked(_MODE_FLAGS_SET_BY_US, f, "1")
    # [0.8.2] determinism is POSITIVE-gated in the binary now (strict sets STIFF_SPMV_DET above;
    # merged/isolated run the fast paths by default) — the old STIFF_FAST_GRAD hint is no longer
    # read by the engine and is not set anymore.
    # merged defaults the selfQuery_ee occupancy variant (STIFF_EE_LB=2: 128reg → 16 warps/SM,
    # measured -5.6%/frame). NOT defaulted for strict (measured no gain: seg/binned atomics own
    # the L2 there) nor isolated (unmeasured); both can opt in explicitly.
    if canon == "merged":
        _setdefault_tracked(_MODE_FLAGS_SET_BY_US, "STIFF_EE_LB", "2")
    return canon


class Config:
    """Simulation configuration mirroring gipc::SimEngineConfig."""

    def __init__(
        self,
        dt: float = 0.01,
        density: float = 1e3,
        young_modulus: float = 1e7,
        poisson_rate: float = 0.49,
        friction_rate: float = 0.4,
        # Ground friction coefficient. None (default) = follow friction_rate —
        # the historic behavior. Pass a value to decouple ground friction from
        # object-object friction (the A2 "gd_friction_rate wrapper bug" fix:
        # previously this could only be set by poking cfg._cfg after
        # construction).
        gd_friction_rate: float | None = None,
        newton_tol: float = 1e-2,
        # [uipc-style, opt-in] physical Newton exit: max step displacement <=
        # newton_velocity_tol * dt (m/s; uipc default 0.05). 0 = legacy
        # newton_tol*length*dt exit (exact current behavior). Scene-size and
        # env-count independent; makes relative_dhat inert for the exit check.
        newton_velocity_tol: float = 0.0,
        # Explicit mean vertex mass for the adaptive kappa bounds (kappa is
        # proportional to it). 0 = engine computes total lumped vertex mass /
        # vertex count, a value that drops whenever massless ABD surface
        # vertices are added, so refining a rigid collision mesh alone softens
        # every contact. Pin it to keep kappa fixed across mesh changes (the
        # engine prints the computed and the mass-bearing means at log level 1).
        kappa_mean_mass: float = 0.0,
        min_kappa: float = 0.0,
        fixed_kappa: float = 0.0,
        per_body_kappa: bool = True,
        # 1e-6 (was 1e-4, inherited from upstream, never tuned): with absolute-dhat
        # kappa (correct contact stiffness) loose PCG directions explode Newton
        # counts (measured 1407 vs 507 total Newton over 30f at 1e-4 vs 1e-6 on the
        # multi-env grasp scene; net time strictly worse at 1e-4). Stiff-contact
        # scenes may benefit from 1e-8 (env STIFF_PCG_TOL or this arg).
        pcg_tol: float = 1e-4,  # [0.8.2] back to the 0.6.x default; 1e-6 cost ~22% at N=1 for no accuracy need
        relative_dhat: float = 1e-3,
        absolute_dhat: float = 0.0,
        # Absolute friction stiction threshold epsv (m/s). >0 decouples IPC
        # friction smoothing from the scene scale: legacy derives
        # epsv = 1e-2 * eff_scene_diag (e.g. 19 mm/s at 1.9 m), which makes
        # static-friction accuracy scene-size dependent and causes stiction
        # creep on held grasps (~(load/(mu*N))*epsv: measured 0.5 mm/s slide,
        # 3 deg/s cap rotation on flask_cap). IPC-paper guidance: 1e-5 m/s for
        # static accuracy; 1e-4 is a good grasp-scene default. Sharper epsv
        # costs Newton iterations. 0 = legacy path (bit-identical).
        # Env escape hatch: STIFF_EPSV overrides at engine init.
        # [0.8.5.4] default 1e-4 m/s (was 0 = scene-derived ~1e-2*eff_diag):
        # scene-size-independent static friction, no measurable step cost.
        # Pass 0.0 to restore the legacy scene-derived value bit-exactly.
        absolute_epsv: float = 1e-4,
        # [0.8.5.4] Persistent friction anchors (true stiction, zero hold
        # creep). Default ON; False (or STIFF_FRIC_ANCHOR=0) restores the
        # legacy per-step-reset friction. Validated: flask_cap hold-slide
        # 3.7mm->0.00mm, cap frustum rotation 11deg->pinned; +9% step cost.
        friction_anchor: bool = True,
        joint_strength_ratio: float = 100.0,
        revolute_driving_strength_ratio: float = 100.0,
        semi_implicit_enabled: bool = False,
        semi_implicit_beta_tol: float = 1e-3,
        semi_implicit_min_iter: int = 1,
        newton_iter_cap: int = 1000,
        pcg_max_iter_ratio: float = 0.3,
        # Optional shared merged/per-env energy acceptance band. Defaults to
        # strict non-increase (E1 <= E0); set nonzero values explicitly to use
        # E1 <= E0 + energy_abs_tol + energy_rel_tol*abs(E0).
        energy_abs_tol: float = 0.0,
        energy_rel_tol: float = 0.0,
        skip_all_collision: bool = False,
        preconditioner_type: int = 1,
        cuda_device: int = 0,
        assets_dir: str = "",
        prismatic_strength_ratio: float = 100.0,
        prismatic_driving_strength_ratio: float = 100.0,
        max_revolute_step_per_frame: float = 0.1,
        max_prismatic_step_per_frame: float = 0.002,
        gravity: tuple[float, float, float] = (0.0, -9.8, 0.0),
        ground_normal: tuple[float, float, float] = (0.0, 1.0, 0.0),
        ground_offset: float = -1.0,
        velocity_damping: float = 0.0,
        multienv_mode: str = "merged",
        # Initial DCD pair-buffer capacity multiplier. Overflow self-heals (the
        # engine grows the buffers 1.5x and redoes detection), so this only
        # tunes how often the grow-redo cost is paid at startup vs memory used.
        collision_detection_buff_scale: float = 6.0,
        # [per-env exit] Productized switch for the per-env decoupled Newton
        # exit: each env converges by its OWN criterion and is frozen/masked
        # out (resources released) instead of being coupled to the batch.
        # Resolves to STIFF_DECOUPLE_THRESH + STIFF_PERENV_ALPHA +
        # STIFF_PERENV_MASK at Engine() time (explicit env vars still win).
        # Only meaningful for multi-env scenes.
        per_env_exit: bool = False,
        # Runtime cloth bending model:
        #   False / bending_model="quadratic" (default) — fast constant-Hessian Q(x)I_3
        #   True  / bending_model="dihedral"            — nonlinear SO(3)-invariant
        #                                                 DiscreteShell dihedral bending
        #                                                 (smooth large-angle cloth folds)
        use_dihedral_bending: bool = False,
        bending_model: str | None = None,
        bend_phys_scale: float = 0.0,
        # Runtime 2D cloth/shell membrane constitutive model:
        #   False / membrane_model="baraff_witkin" (default) — orthotropic Baraff-Witkin stretch + shear
        #   True  / membrane_model="neohookean"              — isotropic 2D plane-stress NeoHookeanShell
        #                                                      (1:1 mathematical identity with libuipc)
        use_neohookean_shell: bool = False,
        membrane_model: str | None = None,
        cloth_poisson_rate: float = -1.0,
        # Variational multi-dipole permanent magnet parameters
        magnetic_regularization: float = 1e-5,
        magnetic_cutoff_on: float = 0.0,
        magnetic_cutoff_off: float = 0.0,
        **kwargs,
    ):
        # Multi-env execution tier: "merged" (baseline) / "isolated" (per-env decoupled,
        # not bit-identical) / "strict" (fixed-layout repeatable). Resolved to
        # STIFF_* flags by Engine(). STIFF_MULTIENV_MODE env var overrides this.
        self.multienv_mode = multienv_mode
        self.per_env_exit = per_env_exit
        self._cfg = _C.Config()
        self._cfg.dt = dt
        self._cfg.density = density
        self._cfg.young_modulus = young_modulus
        self._cfg.poisson_rate = poisson_rate
        self._cfg.friction_rate = friction_rate
        self._cfg.gd_friction_rate = (friction_rate if gd_friction_rate is None
                                      else gd_friction_rate)
        self._cfg.newton_tol = newton_tol
        if hasattr(self._cfg, "newton_velocity_tol"):
            self._cfg.newton_velocity_tol = newton_velocity_tol
        if hasattr(self._cfg, "kappa_mean_mass"):
            self._cfg.kappa_mean_mass = kappa_mean_mass
        if hasattr(self._cfg, "min_kappa"):
            self._cfg.min_kappa = float(min_kappa)
        if hasattr(self._cfg, "fixed_kappa"):
            self._cfg.fixed_kappa = float(fixed_kappa)
        if hasattr(self._cfg, "per_body_kappa"):
            self._cfg.per_body_kappa = bool(per_body_kappa)
        self._cfg.pcg_tol = pcg_tol
        self._cfg.relative_dhat = relative_dhat
        # absolute_dhat>0 makes dHat = absolute_dhat^2 (fixed), independent of the
        # full-scene bbox → consistent contact across num_envs (no cross-env coupling).
        if hasattr(self._cfg, "absolute_dhat"):
            self._cfg.absolute_dhat = absolute_dhat
        # absolute_epsv>0 pins the friction stiction threshold (m/s), decoupled
        # from scene scale (see parameter doc above).
        if hasattr(self._cfg, "absolute_epsv"):
            self._cfg.absolute_epsv = absolute_epsv
        if hasattr(self._cfg, "friction_anchor"):
            self._cfg.friction_anchor = bool(friction_anchor)
        self._cfg.joint_strength_ratio = joint_strength_ratio
        self._cfg.revolute_driving_strength_ratio = revolute_driving_strength_ratio
        self._cfg.prismatic_strength_ratio = prismatic_strength_ratio
        self._cfg.prismatic_driving_strength_ratio = prismatic_driving_strength_ratio
        if hasattr(self._cfg, "max_revolute_step_per_frame"):
            self._cfg.max_revolute_step_per_frame = max_revolute_step_per_frame
        if hasattr(self._cfg, "max_prismatic_step_per_frame"):
            self._cfg.max_prismatic_step_per_frame = max_prismatic_step_per_frame
        self._cfg.semi_implicit_enabled = semi_implicit_enabled
        self._cfg.semi_implicit_beta_tol = semi_implicit_beta_tol
        self._cfg.semi_implicit_min_iter = semi_implicit_min_iter
        self._cfg.newton_iter_cap = newton_iter_cap
        if hasattr(self._cfg, "pcg_max_iter_ratio"):
            self._cfg.pcg_max_iter_ratio = pcg_max_iter_ratio
        if energy_abs_tol < 0.0 or energy_rel_tol < 0.0:
            raise ValueError("energy tolerances must be non-negative")
        self._cfg.energy_abs_tol = energy_abs_tol
        self._cfg.energy_rel_tol = energy_rel_tol
        self._cfg.skip_all_collision = skip_all_collision
        self._cfg.preconditioner_type = preconditioner_type
        self._cfg.cuda_device = cuda_device
        self._cfg.collision_detection_buff_scale = collision_detection_buff_scale
        self._cfg.velocity_damping = velocity_damping
        if not assets_dir and os.environ.get("STIFFGIPC_ASSETS_DIR"):
            # tree copied to another machine: the compiled-in default (build machine's Assets/) does not exist there
            self._cfg.assets_dir = os.environ["STIFFGIPC_ASSETS_DIR"].rstrip("/") + "/"
        elif not assets_dir and _INSTALLED_MODE and _PACKAGE_DATA_DIR.is_dir():
            self._cfg.assets_dir = str(_PACKAGE_DATA_DIR) + "/"
        else:
            self._cfg.assets_dir = assets_dir
        import numpy as np
        self._cfg.gravity = np.array(gravity, dtype=np.float64)
        self._cfg.ground_normal = np.array(ground_normal, dtype=np.float64)
        self._cfg.ground_offset = ground_offset

        if bending_model is not None:
            bm = str(bending_model).strip().lower()
            if bm in ("dihedral", "discrete_shell", "discreteshell", "nonlinear"):
                use_dihedral_bending = True
            elif bm in ("quadratic", "quad", "linear"):
                use_dihedral_bending = False
            else:
                raise ValueError(
                    f"unknown bending_model {bending_model!r}; use 'quadratic' or 'dihedral'"
                )
        if hasattr(self._cfg, "use_dihedral_bending"):
            self._cfg.use_dihedral_bending = bool(use_dihedral_bending)
        if hasattr(self._cfg, "bend_phys_scale"):
            self._cfg.bend_phys_scale = float(bend_phys_scale)

        if membrane_model is not None:
            mm = str(membrane_model).strip().lower()
            if mm in ("neohookean", "neohookean_shell", "neo_hookean", "neo_hookean_shell", "nhs"):
                use_neohookean_shell = True
            elif mm in ("baraff_witkin", "baraff-witkin", "bw", "default"):
                use_neohookean_shell = False
            else:
                raise ValueError(
                    f"unknown membrane_model {membrane_model!r}; use 'baraff_witkin' or 'neohookean'"
                )
        if hasattr(self._cfg, "use_neohookean_shell"):
            self._cfg.use_neohookean_shell = bool(use_neohookean_shell)
        if hasattr(self._cfg, "cloth_poisson_rate"):
            self._cfg.cloth_poisson_rate = float(cloth_poisson_rate)
        if hasattr(self._cfg, "magnetic_regularization"):
            self._cfg.magnetic_regularization = float(magnetic_regularization)
        if hasattr(self._cfg, "magnetic_cutoff_on"):
            self._cfg.magnetic_cutoff_on = float(magnetic_cutoff_on)
        if hasattr(self._cfg, "magnetic_cutoff_off"):
            self._cfg.magnetic_cutoff_off = float(magnetic_cutoff_off)

        for k, v in kwargs.items():
            if hasattr(self._cfg, k):
                setattr(self._cfg, k, v)

    @property
    def native(self) -> _C.Config:
        return self._cfg

    def __repr__(self) -> str:
        return f"Config(dt={self._cfg.dt}, density={self._cfg.density})"


class Engine:
    """High-level Python interface to the StiffGIPC simulation engine.

    Lifecycle::

        engine = Engine(config)
        engine.load_urdf("path/to/robot.urdf", scale=0.3)
        engine.finalize()
        for _ in range(1000):
            engine.step()
            verts = engine.get_vertices()
    """

    def __init__(self, config: Optional[Config] = None):
        self._engine = _C.SimEngine()
        self._config = config or Config()
        # Resolve the multi-env mode → STIFF_* flags BEFORE any load/finalize/step, so the
        # gated engine paths (finalize meanMass, per-frame κ/BVH/PCG) see them. Env vars win.
        self.multienv_mode = resolve_multienv_mode(getattr(self._config, "multienv_mode", "merged"))
        if getattr(self._config, "per_env_exit", False):
            # [per-env exit] productized switch — see Config docstring. Tracked
            # setdefault so explicitly-set env vars (incl. "0" overrides) still
            # win, AND a later Engine(per_env_exit=False) in the same process
            # retracts these instead of silently inheriting them.
            _setdefault_tracked(_PEE_FLAGS_SET_BY_US, "STIFF_DECOUPLE_THRESH", "1")
            _setdefault_tracked(_PEE_FLAGS_SET_BY_US, "STIFF_PERENV_ALPHA", "1")
            _setdefault_tracked(_PEE_FLAGS_SET_BY_US, "STIFF_PERENV_MASK_DEV", "1")
            # telemetry (per-env iters/status, NaN quarantine) now runs on the
            # zero-D2H device fast path and copies status/iters once per frame.
            _setdefault_tracked(_PEE_FLAGS_SET_BY_US, "STIFF_PERENV_TELEM", "1")
        else:
            # per_env_exit=False: retract only flags WE set for a previous
            # engine in this process (user-set env vars are untouched).
            _retract_our_flags(_PEE_FLAGS_SET_BY_US)
        # [audit] half-configuration traps (documented in the engine): warn
        # loudly instead of running with silently-degraded semantics.
        if os.environ.get("STIFF_DECOUPLE_THRESH") and not os.environ.get("STIFF_PERENV_ALPHA"):
            print("[stiff-physics][WARN] STIFF_DECOUPLE_THRESH without "
                  "STIFF_PERENV_ALPHA: per-env freezing cannot run, so the Newton "
                  "loop runs to its iteration cap EVERY frame (worse than default). "
                  "Set both, or use multienv_mode='isolated'/'strict'.")
        if os.environ.get("STIFF_PERGROUP_KAPPA") and not os.environ.get("STIFF_DECOUPLE_THRESH"):
            print("[stiff-physics][WARN] STIFF_PERGROUP_KAPPA without "
                  "STIFF_DECOUPLE_THRESH: per-group kappa is only a broadcast of "
                  "the global kappa (stub) — environments are NOT kappa-isolated.")
        self._engine.set_config(self._config.native)
        self._engine.init_cuda()
        self._finalized = False
        self._abd_load_transforms: dict[int, np.ndarray] = {}

    @property
    def native(self) -> _C.SimEngine:
        return self._engine

    def load_urdf(
        self,
        urdf_path: str,
        scale: float = 1.0,
        translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        root_fixed: bool = True,
        revolute_as_motor: bool = False,
        default_young: float = 1e7,
        initial_joint_angles: dict[str, float] | None = None,
    ) -> None:
        """Load a URDF robot model into the scene.

        Args:
            initial_joint_angles: Optional dict mapping joint names to angles
                (radians). When provided, the arm is loaded at the FK target
                pose instead of the zero pose, avoiding pass-through collisions.
        """
        transform = np.eye(4)
        transform[:3, :3] *= scale
        transform[0, 3] = translation[0]
        transform[1, 3] = translation[1]
        transform[2, 3] = translation[2]

        resolved = urdf_path
        if not os.path.isabs(resolved):
            assets = self._engine.get_assets_dir()
            candidate = os.path.join(assets, resolved)
            if os.path.exists(candidate):
                resolved = candidate

        self._engine.load_urdf(resolved, transform, root_fixed,
                               revolute_as_motor, default_young,
                               initial_joint_angles or {})

    _BODY_TYPE_MAP = {"ABD": 0, "abd": 0, "FEM": 1, "fem": 1}
    _BOUNDARY_MAP  = {"Free": 0, "free": 0, "Fixed": 1, "fixed": 1,
                      "Motor": 2, "motor": 2, "Animated": 3, "animated": 3}

    def load_mesh(
        self,
        mesh_path: str,
        dimensions: int = 3,
        body_type: str | int = "FEM",
        transform: Optional[np.ndarray] = None,
        young_modulus: float = 1e7,
        boundary_type: str | int = "Free",
        density: float | None = None,
    ) -> None:
        """Load a raw mesh (.msh for 3D tet, .obj for 2D cloth/shell).

        Args:
            mesh_path: Path to mesh file, resolved against assets_dir if relative.
            dimensions: 2 for triangle shell/cloth, 3 for tet volume.
            body_type: "ABD" (0) for rigid or "FEM" (1) for deformable.
            transform: 4x4 transformation matrix (identity if None).
            young_modulus: Young's modulus for this body.
            boundary_type: "Free" (0) or "Fixed" (1).
            density: Per-body density override (kg/m^3 for 3D FEM, surface
                density for cloth). None = global Config.density /
                cloth_density. FEM/cloth bodies only.
        """
        if transform is None:
            transform = np.eye(4)

        bt = self._BODY_TYPE_MAP.get(body_type, body_type) if isinstance(body_type, str) else body_type
        bb = self._BOUNDARY_MAP.get(boundary_type, boundary_type) if isinstance(boundary_type, str) else boundary_type

        resolved = mesh_path
        if not os.path.isabs(resolved):
            assets = self._engine.get_assets_dir()
            candidate = os.path.join(assets, resolved)
            if os.path.exists(candidate):
                resolved = candidate

        self._engine.load_mesh(resolved, dimensions, bt, transform, young_modulus, bb)
        if bt == 0:
            recs = self._engine.get_all_load_records()
            if recs and recs[-1].body_type == 0:
                self._abd_load_transforms[int(recs[-1].body_offset)] = np.asarray(transform, dtype=np.float64).copy()
        if density is not None:
            # The body just loaded is the last load record.
            self._engine.set_soft_body_density(
                len(self._engine.get_all_load_records()) - 1, float(density))

    def load_mesh_from_data(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        verts_per_face: int = 3,
        dimensions: int = 3,
        body_type: str | int = "FEM",
        transform: Optional[np.ndarray] = None,
        young_modulus: float = 1e7,
        boundary_type: str | int = "Free",
    ) -> None:
        """Load mesh from in-memory vertex/face arrays (no file I/O)."""
        if transform is None:
            transform = np.eye(4)
        bt = self._BODY_TYPE_MAP.get(body_type, body_type) if isinstance(body_type, str) else body_type
        bb = self._BOUNDARY_MAP.get(boundary_type, boundary_type) if isinstance(boundary_type, str) else boundary_type
        verts = np.ascontiguousarray(vertices, dtype=np.float64)
        fcs = np.ascontiguousarray(faces, dtype=np.int32)
        self._engine.load_mesh_from_data(verts, fcs, verts_per_face,
                                         dimensions, bt, transform,
                                         young_modulus, bb)
        if bt == 0:
            recs = self._engine.get_all_load_records()
            if recs and recs[-1].body_type == 0:
                self._abd_load_transforms[int(recs[-1].body_offset)] = np.asarray(transform, dtype=np.float64).copy()

    # ------------------------------------------------------------------
    # Liquid (MPM Lite water solved monolithically with IPC)
    # ------------------------------------------------------------------
    def add_liquid(
        self,
        points: np.ndarray,
        dx: float,
        domain_lo,
        domain_hi,
        rho: float = 1000.0,
        kappa: float = 1e5,
        particle_volume: Optional[float] = None,
        node_pool: int = 0,
        mass_floor: float = 0.05,
        apic: bool = True,
        push_apart: float = 0.9,
        j_mode: int = 3,
        ground_mu: float = 0.3,
        stick_h: float = 0.0,
        apic_ratio: float = 1.0,
        model: int = 0,
        young: float = 1e5,
        poisson: float = 0.3,
        plastic_stretch: float = 0.0,
        plastic_compress: float = 0.0,
        plastic_yield: float = 0.0,
        plastic_damage: float = 0.0,
        plastic_damage_residual: float = 0.1,
        mu: float = 0.0,
        plastic_damage_strain: float = 0.0,
    ) -> None:
        """Register a liquid before finalize(). ``points`` are the (N,3)
        particle seeds; the background grid covers [domain_lo, domain_hi]
        with spacing ``dx`` (leave >= 1 cell of margin around the water).

        ``j_mode`` selects the volume state the water pressure acts on:
        3 (default) = particle-tracked J re-anchored to the cell density in
        full cells; 4 = cell density corrected by the geometric fill fraction
        of each cell (position-based: no free-surface creep, no layer loss at
        walls); 2 = plain cell density; 0 = tracked J; 1 = SPH-density reinit.
        ``stick_h`` (m, 0 = off): particles whose centre comes within this
        height of the ground plane freeze in place (adhesion stand-in: spilled
        water forms a puddle instead of a tension-free sheet); vessel floors
        thicker than ``stick_h`` keep their contents unaffected.

        ``model`` 0 = water (bulk modulus ``kappa``); 1 = elastic solid with a fixed-corotated energy on the
        particle deformation gradient (``young``, ``poisson``), the Unified-GIPC MPM elastic material.

        Model 1 plasticity (return mapping after each step, all 0 = off): ``plastic_stretch`` caps every principal
        stretch at 1 + s (tension cut-off: the body tears open, the fracture stand-in used for cutting),
        ``plastic_compress`` floors it at 1 - c, ``plastic_yield`` bounds |dev ln S| (von Mises on the Hencky strain).
        ``plastic_damage`` (0 = off): a particle whose largest principal stretch exceeds 1 + d breaks for good and then keeps
        only ``plastic_damage_residual`` of its elastic energy (plus full resistance to compression), so the two sides of a cut
        cannot glue back (residual 0 lets broken particles jet out); see :meth:`get_liquid_damage`.
        ``plastic_damage_strain`` (0 = off): ductile damage, a particle also breaks once its accumulated equivalent plastic
        strain (sqrt(2/3) |delta ln S| summed over the return mappings above) exceeds this. A sharp edge splits the material by
        shearing it aside rather than stretching it, so this is the criterion that marks the cut faces of a knife cut; see
        :meth:`get_liquid_plastic_strain`.

        ``mu``: friction of the particles against solid bodies (the pair coefficient is sqrt(mu x the body's friction, see
        :meth:`set_body_friction`)). 0 (default) suits water; a model-1 solid needs it, or it slides on whatever it rests on
        and a knife's pull cut shears nothing. Friction against the analytic ground plane is ``ground_mu``."""
        pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        pv = float(particle_volume) if particle_volume else 0.0
        self._engine.add_liquid(pts, float(dx),
                                np.asarray(domain_lo, dtype=np.float64),
                                np.asarray(domain_hi, dtype=np.float64),
                                float(rho), float(kappa), pv, int(node_pool),
                                float(mass_floor), bool(apic),
                                float(push_apart), int(j_mode), float(ground_mu),
                                float(stick_h), float(apic_ratio), int(model), float(young), float(poisson),
                                float(plastic_stretch), float(plastic_compress), float(plastic_yield), float(plastic_damage),
                                float(plastic_damage_residual), float(mu), float(plastic_damage_strain))

    def set_fem_plasticity(self, fem_body_idx: int, yield_stress: float, hardening: float = 0.0) -> None:
        """Volumetric plasticity for one FEM (tet) body: von Mises / J2 yield on the Hencky strain with linear
        isotropic hardening, applied between Newton steps as a per-tet rest-shape update (isochoric). Call after
        :meth:`finalize`. ``fem_body_idx`` is the FEM body index (0 = first FEM body); ``yield_stress`` 0 = elastic."""
        self._engine.set_fem_plasticity(int(fem_body_idx), float(yield_stress), float(hardening))

    def mean_plastic_strain(self, fem_body_idx: int) -> float:
        """Mean accumulated equivalent plastic strain of the body's tets (diagnostic)."""
        return float(self._engine.mean_plastic_strain(int(fem_body_idx)))

    def set_liquid_particle_material(self, young_scale=None, damage_scale=None) -> None:
        """Elastic particle solid (``add_liquid(model=1)``): per-particle factors, in the order of the seed points,
        on Young's modulus (``young``) and on the damage stretch threshold (``plastic_damage``). Lets one body have
        a stiff tough skin, firm flesh and a soft core. Call after :meth:`finalize`; ``None`` leaves a property uniform."""
        ys = None if young_scale is None else np.ascontiguousarray(young_scale, dtype=np.float64).ravel()
        ds = None if damage_scale is None else np.ascontiguousarray(damage_scale, dtype=np.float64).ravel()
        self._engine.set_liquid_particle_material(ys, ds)

    def set_liquid_cutter(self, body_id: int) -> None:
        """Damage gate of a model-1 MPM solid (call before :meth:`finalize`): only particles this body (a knife) has touched
        through a contact may break, so the damage criteria of :meth:`add_liquid` act in the band the blade sweeps rather than
        wherever the bulk yields (the edge-band damage of recent MPM cutting simulators)."""
        self._engine.set_liquid_cutter(int(body_id))

    def set_liquid_cut_plane(self, world_to_native, zm: float, s0: float, ds: float, edge, lead: float, band: float) -> None:
        """Cutter CPIC for a model-1 MPM solid (after :meth:`finalize`, before each step; needs LIQ_EL_LIN=1). The knife's
        mid-plane, from its edge back to the spine plus ``lead`` beyond the edge, acts as a zero-thickness crack surface: a
        particle within ``band`` of it couples only to the grid corners on its own side, so the grid does not glue the two
        cut faces together across a blade thinner than two cells, and a blunt edge meets material that is already split.
        ``world_to_native`` (3x4) maps world points to the knife's frame (x: spine -> edge, y: along the blade, z: across);
        the mid-plane is z = ``zm`` and the edge x = ``edge[k]`` at y = ``s0 + k ds``."""
        self._engine.set_liquid_cut_plane(np.ascontiguousarray(world_to_native, dtype=np.float64).reshape(-1), float(zm), float(s0),
                                          float(ds), np.ascontiguousarray(edge, dtype=np.float64).reshape(-1), float(lead), float(band))

    def set_liquid_pieces(self, ids, contact_spacings: float = 1.0) -> None:
        """Persistent pieces of a model-1 MPM solid (after :meth:`finalize`; needs LIQ_CUT_FIELDS=2 and LIQ_EL_LIN=1): one
        piece id per particle (input order). Pieces of one particle body normally interact through the background grid as
        soon as they share grid nodes, i.e. while still up to two cells apart; with piece ids a grid node that two pieces
        reference is split into two copies unless particles of the two pieces are within ``contact_spacings`` seed
        spacings of each other (or will be within this step), so cut-off pieces only push on each other where they
        actually touch. ``ids=None`` turns it off."""
        if ids is None:
            self._engine.set_liquid_pieces(None, float(contact_spacings))
        else:
            self._engine.set_liquid_pieces(np.ascontiguousarray(ids, dtype=np.int32).ravel(), float(contact_spacings))

    def get_liquid_cut_masked(self) -> int:
        """Particles that had a cutter CPIC mask in the last step."""
        return int(self._engine.get_liquid_cut_masked())

    def set_liquid_porous(self, fem_body_idx: int, drag: float, porosity: float, suction: float = 0.0) -> None:
        """Open-cell sponge coupling (call after finalize). ``fem_body_idx`` is the FEM body index (load-record
        ``body_offset``). Particles inside the body's tets pass through its surface, relax toward the material
        velocity at ``drag`` (1/s) and are held against gravity while the tet holds at most ``porosity`` x its
        current volume of water; squeezing the body drains / presses the excess out."""
        self._engine.set_liquid_porous(int(fem_body_idx), float(drag), float(porosity), float(suction))

    def count_liquid_in_porous(self) -> int:
        return int(self._engine.count_liquid_in_porous())

    def get_liquid_porous_saturation(self) -> float:
        return float(self._engine.get_liquid_porous_saturation())

    def get_liquid_particle_count(self) -> int:
        return int(self._engine.get_liquid_particle_count())

    def get_liquid_particles(self) -> np.ndarray:
        return np.asarray(self._engine.get_liquid_particles())

    def get_liquid_velocities(self) -> np.ndarray:
        return np.asarray(self._engine.get_liquid_velocities())

    def get_liquid_damage(self) -> np.ndarray:
        """Per-particle damage flag of a model-1 solid (1 = broken), see ``add_liquid(plastic_damage=...)``."""
        return np.asarray(self._engine.get_liquid_damage())

    def get_liquid_plastic_strain(self) -> np.ndarray:
        """Accumulated equivalent plastic strain per particle of a model-1 solid, see ``add_liquid(plastic_damage_strain=...)``."""
        return np.asarray(self._engine.get_liquid_plastic_strain())

    def get_liquid_J(self) -> np.ndarray:
        return np.asarray(self._engine.get_liquid_J())

    def set_liquid_visc(self, mu: float) -> None:
        """Change the implicit Newtonian viscosity (Pa s, as LIQ_VISC) between steps. Zero force at rest, so a short
        high-viscosity phase only prepares an initial state (settle-then-release tests); it is not a rest treatment."""
        self._engine.set_liquid_visc(float(mu))

    def set_liquid_J(self, J) -> None:
        """Overwrite the tracked particle volume ratios (test hook, e.g. a hydrostatic initial state); call after finalize()."""
        self._engine.set_liquid_J(np.ascontiguousarray(J, dtype=np.float64))

    def get_liquid_stats(self) -> dict:
        return dict(self._engine.get_liquid_stats())

    def set_liquid_pump_chamber(self, tip, top, radius: float, V_cav: float, p0: float = 101325.0, bore_radius: float = 0.0) -> None:
        """Chamber-pressure dropper pump (physical replacement of :meth:`set_liquid_pump`): the only input is the
        air-chamber volume ``V_cav`` (m^3); the bore column is driven by the gas pressure. Call every step."""
        self._engine.set_liquid_pump_chamber(np.asarray(tip, float), np.asarray(top, float), float(radius), float(V_cav), float(p0), float(bore_radius))

    def get_liquid_pump_state(self) -> dict:
        return dict(self._engine.get_liquid_pump_state())

    def get_liquid_ghost_reaction(self) -> np.ndarray:
        """(3,) voxel-pressure force on the CPIC fixed ghost nodes (N); the liquid load not reaching the solid."""
        return np.asarray(self._engine.get_liquid_ghost_reaction())

    def get_liquid_wall_forces(self) -> np.ndarray:
        """(N,3) liquid->solid reaction of the wall field constraint per vertex, Newtons (zero on liquid
        slots / when WFC is off). Add the particle-barrier part from :meth:`get_vertex_contact_forces`."""
        return np.asarray(self._engine.get_liquid_wall_forces())

    def set_liquid_pump(self, tip, top, radius: float, accel: float, conveyor: float = 0.0,
                        follow: float = 0.0, track: float = 0.0, bore_radius: float = 0.0) -> None:
        """Dropper / pipette pump on the liquid particles within ``radius`` of the
        segment tip->top (world coordinates, extended 10 mm beyond the tip); call
        every frame with the live tube geometry. ``accel`` (m/s^2, along tip->top)
        is added to the particle velocities before the transfer (+9.81 cancels
        gravity on a column that owns its grid nodes = hold); ``conveyor`` (m/s)
        moves the particle positions along the axis after the step (+ draws water
        in through the tip, - squeezes it out; robust where the grid averages the
        column with the bulk water across the thin glass wall); ``follow`` (0..1)
        moves them with the tube's own velocity (tip displacement between calls),
        i.e. the sealed column travels with the dropper; ``track`` (0..1) relaxes
        the velocity of the particles inside the bore toward the tube's velocity
        every step (with accel = +g the column rests in the tube). All 0 = off.
        ``bore_radius`` (<= 0: = radius) is the tube's inner radius: the intake
        conveyor only draws in particles within bore_radius - dhat of the axis,
        i.e. under the opening, never under the glass end face (a position
        conveyor runs outside the barrier/CCD, so a particle pushed into the
        wall would stay there)."""
        self._engine.set_liquid_pump(np.asarray(tip, dtype=np.float64), np.asarray(top, dtype=np.float64),
                                     float(radius), float(accel), float(conveyor), float(follow), float(track),
                                     float(bore_radius))

    def set_liquid_containers(self, containers, wall_mass: float = 1e3, ground: bool = True) -> None:
        """Grid-level wall boundary condition for the engine liquid (call after finalize).

        ``containers``: list of dicts with ``body`` (ABD body index), ``Rd`` (3x3) and ``td`` (3,) mapping the
        body's reference coordinates xbar to the vessel design frame X = Rd xbar + td (revolution axis = +y),
        ``profile`` ((K, 2) array of (y, inner radius), y increasing, first row = cavity floor, K <= 32),
        ``y_top`` (design height above which nodes stay free: the mouth / spout), ``band`` (thickness of
        the constrained shell outside the cavity) and optional ``slip`` (default True).  Grid nodes on the
        solid side follow the body along the wall normal (slip) and are weightless; ``ground`` also locks
        the vertical motion of nodes below the ground plane.
        """
        N = 32
        n = len(containers)
        body = np.array([int(c["body"]) for c in containers], np.int32)
        Rd = np.array([np.asarray(c["Rd"], np.float64).reshape(9) for c in containers], np.float64).reshape(-1)
        td = np.array([np.asarray(c["td"], np.float64).reshape(3) for c in containers], np.float64).reshape(-1)
        py = np.zeros((n, N)); pr = np.zeros((n, N)); nprof = np.zeros(n, np.int32)
        for k, c in enumerate(containers):
            prof = np.asarray(c["profile"], np.float64).reshape(-1, 2)
            if len(prof) > N or len(prof) < 1:
                raise ValueError("profile needs 1..32 samples")
            nprof[k] = len(prof); py[k, :len(prof)] = prof[:, 0]; pr[k, :len(prof)] = prof[:, 1]
            py[k, len(prof):] = prof[-1, 0]; pr[k, len(prof):] = prof[-1, 1]
        ytop = np.array([float(c["y_top"]) for c in containers]); band = np.array([float(c["band"]) for c in containers])
        slip = np.array([1 if c.get("slip", True) else 0 for c in containers], np.int32)
        self._engine.set_liquid_containers(body, Rd, td, nprof, py.reshape(-1), pr.reshape(-1), ytop, band, slip,
                                           float(wall_mass), int(bool(ground)))

    def count_liquid_in_pump(self) -> int:
        return int(self._engine.count_liquid_in_pump())

    def load_mesh_instanced(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        transforms_list: list[np.ndarray],
        verts_per_face: int = 3,
        dimensions: int = 3,
        body_type: str | int = "ABD",
        young_modulus: float = 1e7,
        boundary_type: str | int = "Free",
    ) -> dict:
        """Load one mesh as N instances with different transforms.

        Args:
            vertices: (V, 3) float64 rest-pose vertex positions.
            faces: (F, vpf) int32 face index array.
            transforms_list: List of N (4, 4) float64 transform matrices.
            verts_per_face: vertices per face (3 for tri, 4 for tet).
            dimensions: 2 for shell, 3 for volume.
            body_type: "ABD" / "FEM" (or 0 / 1).
            young_modulus: Young's modulus.
            boundary_type: "Free" / "Fixed" (or 0 / 1).

        Returns:
            dict with keys: body_offsets, vertex_offsets, vertex_counts, asset_id
        """
        bt = self._BODY_TYPE_MAP.get(body_type, body_type) if isinstance(body_type, str) else body_type
        bb = self._BOUNDARY_MAP.get(boundary_type, boundary_type) if isinstance(boundary_type, str) else boundary_type
        verts = np.ascontiguousarray(vertices, dtype=np.float64)
        fcs = np.ascontiguousarray(faces, dtype=np.int32)
        tf_list = [np.ascontiguousarray(t, dtype=np.float64) for t in transforms_list]

        result = self._engine.load_mesh_instanced(
            verts, fcs, verts_per_face, dimensions, bt,
            tf_list, young_modulus, bb
        )
        return {
            "body_offsets":   list(result.body_offsets),
            "vertex_offsets": list(result.vertex_offsets),
            "vertex_counts":  list(result.vertex_counts),
            "asset_id":       result.asset_id,
        }

    def get_mesh_asset(self, asset_id: int):
        """Return the MeshAsset object for a given asset_id."""
        return self._engine.get_mesh_asset(asset_id)

    @property
    def mesh_asset_count(self) -> int:
        return self._engine.get_mesh_asset_count()

    def add_collision_exclusion(self, body_a: int, body_b: int) -> None:
        self._engine.add_collision_exclusion(body_a, body_b)

    def set_body_groups(self, groups) -> None:
        """Set per-collision-body group (environment) id, length collision_body_num
        (ABD bodies first [0,n_abd), then FEM [n_abd, n_abd+n_fem)).

        Bodies in different groups (both >= 0) never collide — folded into the
        collision-skip matrix at finalize(), so spatially-tiled environments are
        guaranteed isolated regardless of spacing. Non-negative ids must be dense
        ``0..N-1`` and N must not exceed 256. ``-1`` is a merged-mode wildcard;
        isolated/strict require every collision body to belong to a group. Invalid
        declarations fail at finalize() instead of silently degrading physics.
        """
        self._engine.set_body_groups([int(g) for g in groups])

    def set_vertex_env_ids(self, env_ids) -> None:
        """Set per-VERTEX env id, length = engine vertex count (ABD-body vertices in
        load order, then FEM particles).

        The broad-phase skips any contact pair whose two vertices carry different
        (>= 0) env ids — cross-env contact isolation WITHOUT spatial separation,
        applied uniformly to FEM particles and ABD-body vertices. Unlike
        set_body_groups (per-body, folded into the O(body^2) skip matrix at
        finalize), this handles a single FEM body whose particles span many envs,
        and is decoupled from the block-diagonal solve (contact filtering only).
        env id < 0 = shared geometry that collides with every env. May be called
        any time after finalize(); the device array is (re)uploaded on each call.
        """
        self._engine.set_vertex_env_ids([int(e) for e in env_ids])

    def add_ground_collision_skip(self, body_id: int) -> None:
        self._engine.add_ground_collision_skip(body_id)

    def add_hybrid_fem_body(self, hybrid_data, transform=None,
                            target_abd_body_offset=None):
        """Load a hybrid ABD-FEM tet mesh produced by tools/build_hybrid_mesh.py.

        Parameters
        ----------
        hybrid_data : str | dict | numpy.lib.npyio.NpzFile
            Either a path to a .npz file produced by build_hybrid_mesh.py,
            or an already-loaded mapping with the same field names
            (vertices, tets, vertex_abd_body_id, vertex_local_pos, density,
            young_modulus, poisson_ratio, ...).
        transform : np.ndarray of shape (4,4), optional
            World-frame transform applied to the FEM mesh on load.  Pass
            this when the .npz vertices are in a per-body local frame and
            you need to place the hybrid mesh somewhere specific in the
            world.  Default: identity (.npz vertices used as-is).
        target_abd_body_offset : int, optional
            If given, ALL pin body_ids in the .npz are shifted by this
            offset before being passed to the engine.  Useful when the
            .npz was authored against a different ABD body indexing.
            Default: 0 (use .npz body_ids verbatim).

        Returns
        -------
        fem_body_offset : int
            The vertex_offset of the loaded FEM body (use this to convert
            local FEM vertex indices to global if you need them later).
        """
        if isinstance(hybrid_data, (str, os.PathLike)):
            data = np.load(str(hybrid_data))
        else:
            data = hybrid_data

        verts = np.ascontiguousarray(data["vertices"], dtype=np.float64)
        tets = np.ascontiguousarray(data["tets"], dtype=np.int32)
        v_body = np.ascontiguousarray(data["vertex_abd_body_id"], dtype=np.int32)
        v_lo = np.ascontiguousarray(data["vertex_local_pos"], dtype=np.float64)
        young = float(data["young_modulus"])
        # density/poisson currently unused by the FEM loader (engine derives
        # mass from volume & a fixed density); kept here for completeness.

        T = np.eye(4) if transform is None else np.asarray(transform, dtype=np.float64)

        # Add FEM body via load_mesh_from_data.  Tet mesh: verts (N,3),
        # tets (M,4), pass as-is (engine binding expects faces shape[0]==M
        # and a separate verts_per_face int).  body_type='FEM', initial
        # boundary_type='Free' — pinned verts are upgraded to 'Fixed' in
        # finalize() via the add_fem_pins_with_local_pos → existing M1 path.
        n_v = verts.shape[0]
        n_t = tets.shape[0]
        self.load_mesh_from_data(
            verts, tets, verts_per_face=4, dimensions=3,
            body_type="FEM", transform=T, young_modulus=young,
            boundary_type="Free",
        )
        rec = self.get_load_records()[-1]
        body_offset_v = rec.vertex_offset

        # Build pin arrays — only rigid verts (vertex_abd_body_id >= 0).
        rigid_mask = v_body >= 0
        if not np.any(rigid_mask):
            print(f"[add_hybrid_fem_body] no rigid verts in npz — pure FEM body")
            return body_offset_v
        rigid_local_idx = np.nonzero(rigid_mask)[0].astype(np.int32)
        fem_global_ids = (rigid_local_idx + body_offset_v).astype(np.int32)
        body_ids_arr = v_body[rigid_mask].astype(np.int32)
        if target_abd_body_offset is not None:
            body_ids_arr = body_ids_arr + int(target_abd_body_offset)
        local_pos_arr = np.ascontiguousarray(v_lo[rigid_mask], dtype=np.float64)

        self._engine.add_fem_pins_with_local_pos(
            fem_global_ids, body_ids_arr, local_pos_arr)

        n_rigid = int(rigid_mask.sum())
        n_iface_t = int((data["tet_region"] == 1).sum())
        n_rigid_t = int((data["tet_region"] == 2).sum())
        print(f"[add_hybrid_fem_body] {n_v}v/{n_t}t loaded; "
              f"{n_rigid} rigid pins to bodies {sorted(set(body_ids_arr.tolist()))}; "
              f"{n_iface_t} interface tets, {n_rigid_t} rigid-internal tets")
        return body_offset_v

    def add_stitch_spring(self, fem_vertex_id: int, abd_anchor_vertex_id: int,
                          abd_body_id: int,
                          rest_offset_world=(0.0, 0.0, 0.0)) -> None:
        """Stitch a FEM vertex to an ABD body via a soft-spring constraint.

        At each step the FEM vertex is pulled toward
            target_world = abd_anchor_vertex_world_pos + rest_offset_world

        For best behavior under ABD body rotation, place the FEM vertex
        coincident with the ABD anchor vertex at finalize time and pass
        rest_offset_world = (0, 0, 0). Then the spring naturally tracks
        both translation and rotation of the ABD body.

        Spring stiffness is governed by Config.soft_motion_rate.

        Must be called BEFORE finalize().
        """
        self._engine.add_stitch_spring(
            int(fem_vertex_id), int(abd_anchor_vertex_id), int(abd_body_id),
            tuple(float(x) for x in rest_offset_world))

    # ---- libuipc-style per-face orient labels (pre-finalize) ----

    def set_abd_body_face_orient(self, body_id: int, orient) -> bool:
        """Override per-face orientation for an ABD surface body.

        `orient` is one int per triangle in {-1, 0, +1}: -1 flips that
        face's normal at integration time (mass / centroid / inertia),
        0 or +1 leaves it untouched. Topology (face vertex order) is
        NOT modified — collision / BVH / render code see the original.

        Must be called BEFORE finalize() (after that, surface mesh data
        has already been copied to ABDSystem and changes are ignored).
        Returns True on success, False if body_id has no surface body.
        """
        arr = np.ascontiguousarray(np.asarray(orient, dtype=np.int32))
        return self._engine.set_abd_body_face_orient(body_id, arr.tolist())

    def get_abd_body_face_orient(self, body_id: int) -> np.ndarray:
        """Read current per-face orient labels (empty if none set)."""
        return np.asarray(self._engine.get_abd_body_face_orient(body_id),
                          dtype=np.int32)

    def get_abd_surface_body_vertices(self, body_id: int) -> np.ndarray:
        """Pre-finalize: per-body local surface vertices. Shape (N, 3) float64."""
        return self._engine.get_abd_surface_body_vertices(body_id)

    def get_abd_surface_body_triangles(self, body_id: int) -> np.ndarray:
        """Pre-finalize: per-body local triangle indices. Shape (M, 3) int32."""
        return self._engine.get_abd_surface_body_triangles(body_id)

    def label_face_orient_for_abd_body(self, body_id: int, method: str = "flood_fill") -> int:
        """Compute per-face orient labels for an ABD body and write them
        into the engine. Must be called BEFORE finalize().

        method: only 'flood_fill' supported currently. Builds edge
            adjacency, BFS-propagates winding consistency from face 0
            (handles multi-component meshes by restarting from each
            unvisited face), then checks signed volume sign — if
            negative, flips the orient label of every face so that
            outward normal convention is restored.

        Returns: number of faces marked as inverted (orient = -1).
        Returns 0 if no fix was needed (mesh already correctly wound)
        or if body_id has no surface body.
        """
        from stiff_physics.mesh_utils import compute_face_orient_flood_fill
        verts = self.get_abd_surface_body_vertices(body_id)
        faces = self.get_abd_surface_body_triangles(body_id)
        if verts.size == 0 or faces.size == 0:
            return 0
        orient = compute_face_orient_flood_fill(verts, faces)
        self.set_abd_body_face_orient(body_id, orient)
        return int((orient == -1).sum())

    def add_fixed_joint(self, parent_body: int, child_body: int,
                        world_anchor, world_normal, world_bitangent) -> int:
        """Create a fixed joint between two ABD bodies. Must call before finalize().

        Parent/child IDs may be in either numeric order; the engine canonicalizes
        Hessian storage internally. Invalid or identical body IDs raise an error.
        """
        import numpy as np
        a = np.asarray(world_anchor, dtype=np.float64).ravel()
        n = np.asarray(world_normal, dtype=np.float64).ravel()
        b = np.asarray(world_bitangent, dtype=np.float64).ravel()
        return self._engine.add_fixed_joint(parent_body, child_body, a, n, b)

    def add_revolute_joint(self, parent_body: int, child_body: int,
                           world_axis, joint_pos,
                           lower_limit: float, upper_limit: float,
                           initial_angle: float = 0.0,
                           name: str = "",
                           passive: bool = False) -> int:
        """Create a revolute joint between two ABD bodies. Must call before finalize().

        Parent/child IDs may be in either numeric order; the engine canonicalizes
        Hessian storage internally. Invalid or identical body IDs raise an error.

        passive=True -> a FREE hinge (no position servo; limits still enforced)
        for articulated objects like doors/scissors. Default False keeps the
        historic hold-at-initial-angle behavior.
        """
        import numpy as np
        ax = np.asarray(world_axis, dtype=np.float64).ravel()
        p = np.asarray(joint_pos, dtype=np.float64).ravel()
        return self._engine.add_revolute_joint(parent_body, child_body,
                                               ax, p, lower_limit, upper_limit,
                                               initial_angle, name, passive)

    def add_prismatic_joint(self, parent_body: int, child_body: int,
                            world_center, world_axis,
                            lower_limit: float, upper_limit: float,
                            name: str = "",
                            passive: bool = False) -> int:
        """Create a prismatic joint between two ABD bodies. Must call before finalize().

        Parent/child IDs may be in either numeric order; the engine canonicalizes
        Hessian storage internally. Invalid or identical body IDs raise an error.

        passive=True -> a free slider (no position servo; limits still act)."""
        import numpy as np
        c = np.asarray(world_center, dtype=np.float64).ravel()
        ax = np.asarray(world_axis, dtype=np.float64).ravel()
        return self._engine.add_prismatic_joint(parent_body, child_body,
                                                c, ax, lower_limit, upper_limit,
                                                name, passive)

    def set_vertex_boundary(self, vertex_index: int, boundary_type: int) -> None:
        """Set per-vertex boundary type (0=Free, 1=Fixed). Must call before finalize()."""
        self._engine.set_vertex_boundary(vertex_index, boundary_type)

    def set_vertex_boundaries(self, indices, boundary_type: int) -> None:
        """Batch version of set_vertex_boundary."""
        for idx in indices:
            self._engine.set_vertex_boundary(int(idx), boundary_type)

    @property
    def abd_body_count(self) -> int:
        return self._engine.get_abd_body_count()

    @property
    def fem_body_count(self) -> int:
        return self._engine.get_fem_body_count()

    @property
    def vertex_count_host(self) -> int:
        """Vertex count on host (available before finalize)."""
        return self._engine.get_vertex_count_host()

    def get_vertex_position_host(self, idx: int) -> tuple[float, float, float]:
        """Read a single vertex position from host memory (before finalize)."""
        return self._engine.get_vertex_position_host(idx)

    def finalize(self) -> None:
        """Finalize the scene: compute FEM data, upload to GPU, build BVH."""
        self._engine.finalize()
        self._finalized = True

    def step(self) -> None:
        """Advance simulation by one timestep (dt)."""
        self._engine.step()
        # [release gate] STIFF_ITER_LOG=1: per-frame Newton-iteration telemetry
        # for ANY example without touching the example (peak / anomaly audits).
        if os.environ.get("STIFF_ITER_LOG"):
            try:
                total = self._engine.get_total_newton_iters()
            except AttributeError:
                return
            prev = getattr(self, "_iterlog_prev", 0)
            fr = getattr(self, "_iterlog_frame", 0)
            print(f"[iterlog] fr={fr} newton={total - prev}", flush=True)
            self._iterlog_prev, self._iterlog_frame = total, fr + 1

    def set_log_level(self, level: int) -> None:
        """Control per-frame solver log verbosity.

        0 = silent (suppress solver banner, Newton-iteration, Kappa,
        ``average time cost``, timer breakdown and one-time setup prints);
        >=1 = verbose (default).  Use 0 for co-simulation / piped tooling that
        needs a clean stdout.
        """
        self._engine.set_log_level(int(level))

    def reset(self) -> None:
        """Tear down the entire world and return to a fresh empty state.

        Frees all loaded bodies (FEM/ABD), constraints and GPU buffers while
        keeping the current :class:`Config`.  After ``reset()`` re-run the usual
        ``load_mesh()`` / ``load_urdf()`` / ``add_*`` + :meth:`finalize` sequence
        in the same process — no need to recreate the Engine.
        """
        self._engine.reset()
        self._finalized = False
        self._abd_load_transforms.clear()

    # ---- State queries ----

    def get_vertices(self) -> np.ndarray:
        """Return vertex positions as (N, 3) float64 array."""
        return self._engine.get_vertices()

    def get_vertices_device_ptr(self) -> int:
        """[gpu-direct] Raw CUDA device pointer (int) to the (N,3) float64 vertex
        buffer, N = :meth:`get_vertex_count`. Wrap with a zero-copy GPU array
        (e.g. ``warp.array(ptr=..., dtype=wp.vec3d, length=N)``) to read FEM
        vertex positions without a host round-trip. Valid after finalize()."""
        return self._engine.get_vertices_device_ptr()

    def reset_transient_contact_state(self) -> None:
        """[episode reset] Clear stale contact/friction carry-over after teleports.

        The lagged-friction set is built from the previous solve's contact-pair
        list; after an in-place episode reset (teleport_abd_bodies +
        teleport_fem_vertices) that list still describes the OLD episode, and the
        first new solve applies phantom friction from it (measured: 24 um state
        divergence vs a fresh build). Call this once after the teleports.
        Not called automatically: teleporting a single body mid-simulation must
        not clear every other contact's friction state.
        """
        self._engine.reset_transient_contact_state()

    def get_vertex_metis_to_input(self) -> np.ndarray:
        """[gpu-direct] ``out[engine_idx] = input_idx`` for the raw device buffer.

        :meth:`get_vertices_device_ptr` exposes the engine-internal vertex array,
        which the MAS preconditioner may reorder. The host getters unscramble it
        transparently; GPU consumers do not get that for free, so indices taken
        from load records or your own mesh arrays must be mapped through the
        inverse of this permutation before indexing the device buffer::

            i2m = engine.get_vertex_input_to_metis()
            device_index = i2m[input_index]

        Returns the identity when no reorder was applied.
        """
        return np.asarray(self._engine.get_vertex_metis_to_input())

    def get_vertex_input_to_metis(self) -> np.ndarray:
        """Inverse of :meth:`get_vertex_metis_to_input`: input index -> device index."""
        m2i = self.get_vertex_metis_to_input()
        i2m = np.empty_like(m2i)
        i2m[m2i] = np.arange(len(m2i), dtype=m2i.dtype)
        return i2m

    def get_vertex_velocities(self) -> np.ndarray:
        """Return vertex velocities as (N, 3) float64 array."""
        return self._engine.get_vertex_velocities()

    def set_vertex_positions_gpu(self, positions: np.ndarray) -> None:
        """Write vertex positions to GPU from (N, 3) float64."""
        self._engine.set_vertex_positions_gpu(
            np.ascontiguousarray(positions, dtype=np.float64))

    def set_vertex_velocities_gpu(self, velocities: np.ndarray) -> None:
        """Write vertex velocities to GPU from (N, 3) float64.

        .. warning::
            This writes the velocity buffer ONLY — it does NOT rebuild the
            inertial prediction (``xTilta``), so a bare velocity write does not
            move the body on the next step. To set a full kinematic state
            (positions and/or velocities) use :meth:`teleport_fem_vertices`,
            which rebuilds the prediction consistently.
        """
        self._engine.set_vertex_velocities_gpu(
            np.ascontiguousarray(velocities, dtype=np.float64))

    def teleport_fem_vertices(self, positions: np.ndarray,
                              velocities: Optional[np.ndarray] = None) -> None:
        """Teleport FEM vertices: writes new positions to _vertexes (current),
        o_vertexes (previous-step committed), and xTilta (predictor). Use this
        instead of set_vertex_positions_gpu for handoff/reset, otherwise the
        next engine.step() reverts to the stale rest pose via xTilta.

        If ``velocities`` is provided, also writes velocities and extends
        xTilta = x + v*dt + g*dt^2 so inertia is preserved across handoff.
        Default (None) zeros velocities per teleport_abd_bodies semantics.
        """
        pos = np.ascontiguousarray(positions, dtype=np.float64)
        if velocities is None:
            self._engine.teleport_fem_vertices(pos)
        else:
            self._engine.teleport_fem_vertices(
                pos,
                np.ascontiguousarray(velocities, dtype=np.float64))

    def get_surface_faces(self) -> np.ndarray:
        """Return surface triangle indices as (F, 3) uint32 array."""
        return self._engine.get_surface_faces()

    def get_surface_vertex_indices(self) -> np.ndarray:
        """Return indices of surface vertices as (S,) uint32 array."""
        return self._engine.get_surface_vertex_indices()

    @property
    def vertex_count(self) -> int:
        return self._engine.get_vertex_count()

    @property
    def surface_face_count(self) -> int:
        return self._engine.get_surface_face_count()

    # ---- ABD body state ----

    def get_abd_body_transforms(self, body_offsets: np.ndarray) -> np.ndarray:
        """Return (N, 4, 4) float64 transforms for ABD bodies at given offsets."""
        offsets = np.ascontiguousarray(body_offsets, dtype=np.int32)
        return self._engine.get_abd_body_transforms(offsets)

    def set_abd_body_transforms(self, body_offsets: np.ndarray,
                                transforms: np.ndarray) -> None:
        """Set ABD body transforms from (N, 4, 4) float64."""
        offsets = np.ascontiguousarray(body_offsets, dtype=np.int32)
        tfs = np.ascontiguousarray(transforms, dtype=np.float64)
        self._engine.set_abd_body_transforms(offsets, tfs)

    def teleport_abd_bodies(self, body_offsets: np.ndarray,
                            transforms: np.ndarray) -> None:
        """Teleport ABD bodies: sets q/q_prev/q_tilde/q_temp and zeros velocity.

        Use this instead of set_abd_body_transforms for init/reset to avoid
        phantom velocities from stale q_prev.
        """
        offsets = np.ascontiguousarray(body_offsets, dtype=np.int32)
        tfs = np.ascontiguousarray(transforms, dtype=np.float64)
        self._engine.teleport_abd_bodies(offsets, tfs)

    def get_abd_body_velocities(self, body_offsets: np.ndarray) -> np.ndarray:
        """Return (N, 4, 4) float64 velocity matrices for ABD bodies."""
        offsets = np.ascontiguousarray(body_offsets, dtype=np.int32)
        return self._engine.get_abd_body_velocities(offsets)

    def set_abd_body_velocities(self, body_offsets: np.ndarray,
                                velocities: np.ndarray) -> None:
        """Set ABD body velocities from (N, 4, 4) float64."""
        offsets = np.ascontiguousarray(body_offsets, dtype=np.int32)
        vels = np.ascontiguousarray(velocities, dtype=np.float64)
        self._engine.set_abd_body_velocities(offsets, vels)

    # ---- FEM body state ----

    def get_fem_body_vertex_range(self, fem_body_idx: int) -> tuple[int, int]:
        """Return (vertex_start, vertex_count) for a FEM body."""
        return self._engine.get_fem_body_vertex_range(fem_body_idx)

    # ---- Load record tracking ----

    def get_load_records(self) -> list:
        """Return all BodyLoadRecord objects."""
        return self._engine.get_all_load_records()

    # ---- Per-body views ----

    def get_bodies(self) -> list[BodyView]:
        """All bodies (ABD + FEM mixed) in load-record order."""
        return [BodyView(self, r) for r in self._engine.get_all_load_records()]

    def get_abd_body(self, body_id: int) -> BodyView:
        """Get the ABD body with the given index (0..abd_body_count-1)."""
        for r in self._engine.get_all_load_records():
            if r.body_type == 0 and r.body_offset == body_id:
                return BodyView(self, r)
        raise IndexError(f"ABD body {body_id} not found")

    def get_fem_body(self, body_id: int) -> BodyView:
        """Get the FEM body with the given index (0..fem_body_count-1)."""
        for r in self._engine.get_all_load_records():
            if r.body_type == 1 and r.body_offset == body_id:
                return BodyView(self, r)
        raise IndexError(f"FEM body {body_id} not found")

    def get_vertex_body_ids(self) -> np.ndarray:
        """Per-vertex body identification, shape (N, 2) int32.

        Column 0: body_type (0=ABD, 1=FEM)
        Column 1: body_offset (index within its kind)

        Useful for mask-based filtering across the global vertex array::

            ids = engine.get_vertex_body_ids()
            verts = engine.get_vertices()
            fem_verts = verts[ids[:, 0] == 1]      # all FEM vertices
            link3_verts = verts[(ids[:, 0] == 0) & (ids[:, 1] == 3)]
        """
        n = len(self.get_vertices())
        ids = np.zeros((n, 2), dtype=np.int32)
        for r in self._engine.get_all_load_records():
            s = r.vertex_offset
            e = s + r.vertex_count
            ids[s:e, 0] = r.body_type
            ids[s:e, 1] = r.body_offset
        return ids

    def get_body_contact_force(self, vertex_offset: int, vertex_count: int) -> np.ndarray:
        """Net body-body barrier GRADIENT sum over a vertex range — LEGACY UNITS.

        .. warning::
            This legacy accessor returns the raw incremental-potential
            gradient summed over ``[vertex_offset, vertex_offset+vertex_count)``
            — i.e. ``-force x dt^2``, NOT Newtons — and includes ONLY the
            body-body barrier term (no ground contact, no friction). It is kept
            for backward compatibility with pre-0.8.4 callers. For physical
            per-vertex contact forces in Newtons (with optional ground term)
            use :meth:`get_vertex_contact_forces` and aggregate per body via
            :meth:`get_load_records` vertex ranges.

        Returns a ``(3,)`` float64 array.  Must be called AFTER :meth:`step`.
        """
        return self._engine.get_body_contact_force(int(vertex_offset), int(vertex_count))

    def get_pair_contact_force(self, a_off: int, a_cnt: int, b_off: int, b_cnt: int) -> np.ndarray:
        """Net IPC contact force (world frame, raw IP scaling) on body A FROM body B.

        Barrier gradient summed over A's vertex range ``[a_off, a_off+a_cnt)``,
        restricted to collision pairs that connect A and B's vertex range
        ``[b_off, b_off+b_cnt)``.  Apply the same ``-1/dt**2`` + sign convention
        as :meth:`get_body_contact_force` to get Newtons.  Call AFTER :meth:`step`.
        """
        return self._engine.get_pair_contact_force(int(a_off), int(a_cnt), int(b_off), int(b_cnt))

    def get_collision_pairs_clean(self) -> np.ndarray:
        """Current body-body collision pairs as an ``(N, 4)`` int array of plain
        vertex indices (``-1`` padded for PP/PE), UIPC-style — the "clean export
        layer".  The solver keeps its MMCVID packing internally; this is a
        read-only decoded view for sensors / inspection.  Call AFTER :meth:`step`.
        """
        return self._engine.get_collision_pairs_clean()

    def get_contacts_device(self):
        """[Step B] GPU-resident per-contact export. Returns
        ``(count, pair_ptr, force_ptr)`` — device pointers (uintptr) to an int2
        ``(bodyA, bodyB)`` (bodyB=-1 for ground) and a double3 world contact force
        (N) on bodyA. Wrap with ``warp.array(ptr=..., copy=False)``. Read-only,
        valid until the next call. Call AFTER :meth:`step`.
        """
        return self._engine.get_contacts_device()

    def get_contacts(self):
        """[Step B] Host readback of the per-contact export: ``(pair (N,2) int,
        force (N,3) double world N on bodyA)``. For validation; the GPU-direct
        path uses :meth:`get_contacts_device`. Call AFTER :meth:`step`.
        """
        return self._engine.get_contacts()

    def _device_to_input_perm(self):
        """metis_to_input permutation, cached after finalize; None = identity.

        Device-side per-vertex buffers are MAS-permuted whenever the MAS
        preconditioner reorders vertices. ``get_vertices`` already returns
        input order, but the contact-force and von-Mises accessors used to
        hand back the DEVICE order — per-vertex maps were scrambled under
        MAS (measured: 20% of a pressed pad's normal force appeared on coat
        vertices before un-permuting, 100% after; per-body SUMS survived
        because a single FEM body's range maps onto itself, which is why
        force totals never looked wrong). Jacobi runs are identity.
        """
        if getattr(self, "_m2i_cache", None) is None:
            m2i = np.asarray(self._engine.get_vertex_metis_to_input())
            if np.array_equal(m2i, np.arange(len(m2i))):
                self._m2i_cache = (True, None)          # identity
            else:
                self._m2i_cache = (False, m2i)
        ident, m2i = self._m2i_cache
        return None if ident else m2i

    def _unpermute(self, arr: np.ndarray) -> np.ndarray:
        m2i = self._device_to_input_perm()
        if m2i is None:
            return arr
        out = np.empty_like(arr)
        out[m2i] = arr
        return out

    def get_vertex_contact_forces(self, include_ground: bool = True,
                                  components: str = "normal") -> np.ndarray:
        """Per-vertex IPC contact force (N, 3) in Newtons of the current state.

        ``components`` selects what is included:

        - ``"normal"`` (default, historic behavior): body-body barrier forces,
          plus ground contact when ``include_ground``.
        - ``"friction_lagged"``: the friction forces the solver ACTUALLY used
          this step. Positions are current; the normal force (lambda) and
          tangent basis are lagged one step by IPC's semi-implicit friction —
          this is the honest label for what the engine applies.
        - ``"total"``: normal + friction_lagged (e.g. an object at rest on a
          slope now sums to ~zero net contact force).

        Slice with :meth:`get_load_records` vertex ranges for per-body maps.
        Rebuilds normal contacts once when requested; the friction path is
        read-only on the solver's frozen friction set.
        """
        comp = {"normal": 0, "friction_lagged": 1, "total": 2}[components]
        return self._unpermute(
            np.asarray(self._engine.get_vertex_contact_forces(include_ground, comp)))

    def get_fem_von_mises_stress(self) -> np.ndarray:
        """Per-vertex von Mises stress (Pa): per-tet Neo-Hookean Cauchy stress,
        max-scattered to vertices. Non-tet vertices (cloth/ABD) are 0."""
        return self._unpermute(np.asarray(self._engine.get_fem_von_mises_stress()))

    def get_per_env_newton_iters(self) -> np.ndarray:
        """Newton iter at which each env froze last solve (-1 = ran to loop
        end / absent). Requires the host per-env path (``per_env_exit=True``
        plus ``env_newton_iter_cap`` or STIFF_PERENV_TELEM=1)."""
        return np.asarray(self._engine.get_per_env_newton_iters())

    def get_per_env_status(self) -> np.ndarray:
        """Per-env status of the last solve: 0 active/absent, 1 converged,
        2 timeout (env_newton_iter_cap), 3 diverged (NaN quarantined)."""
        return np.asarray(self._engine.get_per_env_status())

    def get_total_energy_tolerance_accepts(self) -> int:
        """Return the cumulative count of tolerance-assisted energy accepts."""
        return int(self._engine.get_total_energy_tolerance_accepts())

    def set_body_friction(self, body_offset: int, mu: float,
                          ground_mu: float | None = None) -> None:
        """Override one body's friction coefficient (per-body friction).

        ``body_offset`` indexes :meth:`get_load_records`. Self-contact pairs
        use the geometric mean of the two sides' mu; ground contact uses
        ``ground_mu`` for this body (None = keep the global
        ``gd_friction_rate``). Call after loading the body, before
        :meth:`finalize`. Scenes that never call this run the legacy global-mu
        path bit-identically. Example: GRIP's UMI soft finger (mu=3.5) grasping
        a mu=0.4 object in one scene.
        """
        self._engine.set_body_friction(int(body_offset), float(mu),
                                       -1.0 if ground_mu is None else float(ground_mu))

    def set_body_contact_stiffness(self, body_offset: int, kappa_scale: float,
                                   ground_kappa_scale: float | None = None) -> None:
        """Override one body's relative contact barrier stiffness multiplier (> 0).

        ``body_offset`` indexes :meth:`get_load_records`. Call after loading
        the body and before :meth:`finalize`.
        """
        self._engine.set_body_contact_stiffness(
            int(body_offset), float(kappa_scale),
            -1.0 if ground_kappa_scale is None else float(ground_kappa_scale))

    def set_pair_contact_stiffness(self, body_offset_a: int, body_offset_b: int,
                                   kappa_scale: float) -> None:
        """Explicitly override the contact barrier stiffness multiplier (> 0)
        between two loaded bodies (`contact_tabular` pair entry). Call before :meth:`finalize`."""
        self._engine.set_pair_contact_stiffness(
            int(body_offset_a), int(body_offset_b), float(kappa_scale))

    def set_soft_body_density(self, body_offset: int, density: float) -> None:
        """Override one SOFT body's density (FEM tets or cloth shell).

        ``body_offset`` indexes :meth:`get_load_records`. Call after loading
        the body and before :meth:`finalize`. Unset bodies keep the global
        ``Config.density`` / ``cloth_density`` — this is what makes a
        light-towel + heavy-soft-plate scene possible.
        """
        self._engine.set_soft_body_density(int(body_offset), float(density))

    def set_abd_body_density(self, body_id: int, density: float) -> None:
        """Override one ABD body's density (mass = density × volume).

        Lets a scene mix per-body densities (the global ``Config.density`` is
        the default for bodies without an override).  Must be called AFTER the
        body is loaded and BEFORE :meth:`finalize`.
        """
        self._engine.set_abd_body_density(int(body_id), float(density))

    def set_abd_body_mass(self, body_id: int, mass: float) -> None:
        """Override one surface-mesh ABD body's total mass in kilograms.

        This API is intentionally distinct from :meth:`set_abd_body_density`.
        Call it after loading the body and before :meth:`finalize`.
        """
        self._engine.set_abd_body_mass(int(body_id), float(mass))

    def set_abd_body_inertia(self, body_id: int, mass: float,
                             com, inertia) -> None:
        """Override an ABD body's mass / COM / inertia (load frame).

        ``com`` is a length-3 array (world/load frame), ``inertia`` a 3x3 (about
        the COM). Uses authored values (e.g. URDF inertial tags via Newton
        body_mass/body_com/body_inertia) instead of the welded collision-mesh
        geometry. Must be called AFTER loading the body and BEFORE finalize().
        """
        import numpy as _np
        c = _np.ascontiguousarray(com, dtype=_np.float64).reshape(3)
        I = _np.ascontiguousarray(inertia, dtype=_np.float64).reshape(9)
        self._engine.set_abd_body_inertia(int(body_id), float(mass), c, I)

    # ---- Joint control ----

    @property
    def num_revolute_joints(self) -> int:
        return self._engine.get_num_revolute_joints()

    @property
    def num_prismatic_joints(self) -> int:
        return self._engine.get_num_prismatic_joints()

    def get_revolute_joint_info(self, idx: int):
        return self._engine.get_revolute_joint_info(idx)

    def get_prismatic_joint_info(self, idx: int):
        return self._engine.get_prismatic_joint_info(idx)

    def set_revolute_target(self, idx: int, angle_rad: float) -> None:
        self._engine.set_revolute_target(idx, angle_rad)

    def set_revolute_initial_offset(self, idx: int, offset_rad: float) -> None:
        self._engine.set_revolute_initial_offset(idx, offset_rad)

    def set_prismatic_target(self, idx: int, distance_m: float) -> None:
        self._engine.set_prismatic_target(idx, distance_m)

    def set_revolute_strength(self, idx: int, strength: float) -> None:
        """Set per-joint driving strength multiplier.

        Effective K = Config.revolute_driving_strength_ratio * strength *
        (m_parent + m_child). Default 1.0 (no change vs global ratio).
        Lower = joint yields under contact.
        """
        self._engine.set_revolute_strength(idx, strength)

    def set_prismatic_strength(self, idx: int, strength: float) -> None:
        self._engine.set_prismatic_strength(idx, strength)

    def get_prismatic_drive_force(self, idx: int) -> float:
        """Current prismatic driving force in NEWTONS: ``K*(target-d)/dt^2``.

        Joint driving energies enter the incremental potential WITHOUT a dt^2
        factor, so the physical spring force carries the ``1/dt^2``. (Before
        the 2026-09 fix this returned the raw ``K*(target-d)`` and under-read
        by exactly ``1/dt^2`` — 0.005 N reported at 186 N actual.)
        """
        return self._engine.get_prismatic_drive_force(idx)

    def get_revolute_drive_torque(self, idx: int) -> float:
        """Current revolute driving torque in N*m: ``K*wrap(target-theta)/dt^2``
        (rotational twin of :meth:`get_prismatic_drive_force`, same physical
        conversion)."""
        return self._engine.get_revolute_drive_torque(idx)

    def get_prismatic_current_distance(self, idx: int) -> float:
        return self._engine.get_prismatic_current_distance(idx)

    def get_body_contact_force_batched(self, offsets, counts) -> np.ndarray:
        """BATCHED body-body barrier GRADIENT sums — LEGACY UNITS.

        .. warning::
            Returns raw incremental-potential gradients (``-force x dt^2``, NOT
            Newtons) and includes ONLY the body-body barrier term (no ground,
            no friction). Kept for pre-0.8.4 callers. For physical per-vertex
            forces in Newtons use :meth:`get_vertex_contact_forces` and
            aggregate per segment.

        `offsets`/`counts` are per-finger vertex ranges; returns (n_seg, 3).
        Call AFTER step()."""
        return self._engine.get_body_contact_force_batched(
            np.ascontiguousarray(offsets, dtype=np.int32),
            np.ascontiguousarray(counts, dtype=np.int32))

    def set_max_revolute_step_per_frame(self, rad: float) -> None:
        """Set the per-step revolute target slew limit in radians."""
        self._engine.set_max_revolute_step_per_frame(float(rad))

    def set_max_prismatic_step_per_frame(self, meters: float) -> None:
        """Set the per-step prismatic target slew limit in meters."""
        self._engine.set_max_prismatic_step_per_frame(float(meters))

    def get_revolute_current_angles(self) -> np.ndarray:
        """Read actual joint angles from GPU state.

        Returns (N,) float64 in radians.  IMPORTANT: this is the angle
        RELATIVE TO THE LOAD-TIME POSE.  If the URDF was loaded via
        `load_urdf(initial_joint_angles=...)`, this returns 0 immediately
        after load (not the offset values).  For ABSOLUTE URDF angles
        use `get_revolute_current_angles_abs()`.
        """
        return self._engine.get_revolute_current_angles()

    def get_revolute_initial_offsets(self) -> np.ndarray:
        """Per-joint URDF angle at URDF load time.

        Returns (N,) float64 in radians.  Comes from the `initial_joint_angles`
        dict passed to `load_urdf`; all zeros if it wasn't passed.
        """
        return self._engine.get_revolute_initial_offsets()

    def get_revolute_current_angles_abs(self) -> np.ndarray:
        """Absolute URDF joint angles = relative-from-load + initial-offset.

        Returns (N,) float64 in radians.  Use this when you need 'what
        angle does the URDF think the joint is at right now' — e.g. for
        RL state observation, saving to disk, comparison with joint limits.
        """
        return (self._engine.get_revolute_current_angles()
                + self._engine.get_revolute_initial_offsets())

    def get_all_joint_infos(self):
        return self._engine.get_all_joint_infos()

    # ------------------------------------------------------------------
    # Variational Multi-Dipole Permanent Magnets (Lean-4 verified)
    # ------------------------------------------------------------------

    @staticmethod
    def _rigid_rotation_from_transform(T: np.ndarray) -> np.ndarray:
        """Extract pure SO(3) rotation from a 4x4 load transform (removes uniform scale)."""
        M = np.asarray(T[:3, :3], dtype=np.float64)
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        if np.linalg.det(R) < 0.0:
            U[:, -1] *= -1.0
            R = U @ Vt
        return R

    def add_magnetic_dipoles(
        self,
        body_id: int,
        positions,
        moments,
        frame: str = "body",
    ) -> None:
        """Attach permanent-magnet sub-dipoles to an ABD body before :meth:`finalize`.

        Args:
            body_id: ABD body index (0-based).
            positions: Array of shape (K, 3) or (3,) in meters.
            moments: Array of shape (K, 3) or (3,) in A*m^2.
            frame: ``"body"`` (default) transforms positions/moments by the ABD body's
                load-time 4x4 transform (falling back to identity if loaded via URDF);
                ``"world"`` interprets positions/moments directly in world coordinates.
        """
        pos = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
        mom = np.ascontiguousarray(moments, dtype=np.float64).reshape(-1, 3)
        if pos.shape != mom.shape:
            raise ValueError(f"positions shape {pos.shape} != moments shape {mom.shape}")
        if frame == "body":
            T = self._abd_load_transforms.get(int(body_id))
            if T is not None:
                R_rot = self._rigid_rotation_from_transform(T)
                pos = (pos @ T[:3, :3].T) + T[:3, 3]
                mom = mom @ R_rot.T
        elif frame != "world":
            raise ValueError(f"frame must be 'body' or 'world', got {frame!r}")
        self._engine.add_magnetic_dipoles_batch(
            int(body_id),
            np.ascontiguousarray(pos, dtype=np.float64),
            np.ascontiguousarray(mom, dtype=np.float64),
        )

    def add_permanent_magnet_box(
        self,
        body_id: int,
        center,
        half_extents,
        remanence_vec,
        order: int = 2,
        orientation=None,
        frame: str = "body",
    ) -> np.ndarray:
        """Attach a uniformly magnetized cuboid permanent magnet (e.g. NdFeB N52)
        using Lean-4 verified Gauss-Legendre volume quadrature.

        For ``order=2`` (default, 8 sub-dipoles at ``(+-hx/sqrt(3), +-hy/sqrt(3), +-hz/sqrt(3))``),
        total dipole moment, centroid, and all 3x3 quadrupole / second geometric moments
        match the exact solid magnet analytically.

        Args:
            body_id: ABD body index.
            center: Magnet center (3,) in meters (in ``frame``).
            half_extents: Half side lengths ``(hx, hy, hz)`` in meters.
            remanence_vec: Remanence vector ``B_r`` (3,) in Tesla (e.g. ``(0, 0, 1.45)`` for N52).
            order: Quadrature order per axis (1 -> 1 dipole, 2 -> 8 dipoles [recommended], >=3 -> order^3).
            orientation: Optional 3x3 rotation matrix orienting the cuboid in ``frame``.
            frame: ``"body"`` (default) or ``"world"``.

        Returns:
            ``(K, 3)`` array of sub-dipole positions in ``frame``.
        """
        mu0 = 4.0 * np.pi * 1e-7
        c = np.asarray(center, dtype=np.float64).reshape(3)
        h = np.asarray(half_extents, dtype=np.float64).reshape(3)
        Br = np.asarray(remanence_vec, dtype=np.float64).reshape(3)
        if np.any(h <= 0.0):
            raise ValueError(f"half_extents must be strictly positive, got {h}")
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")
        vol = 8.0 * float(h[0] * h[1] * h[2])
        m_total = (vol / mu0) * Br

        if order == 1:
            nodes = np.zeros((1, 3), dtype=np.float64)
            weights = np.ones((1,), dtype=np.float64)
        elif order == 2:
            s = 1.0 / np.sqrt(3.0)
            nodes = np.array(
                [[sx * h[0] * s, sy * h[1] * s, sz * h[2] * s]
                 for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                dtype=np.float64,
            )
            weights = np.full((8,), 1.0 / 8.0, dtype=np.float64)
        else:
            xi, wi = np.polynomial.legendre.leggauss(int(order))
            wi = 0.5 * wi
            gx, gy, gz = np.meshgrid(xi * h[0], xi * h[1], xi * h[2], indexing="ij")
            wx, wy, wz = np.meshgrid(wi, wi, wi, indexing="ij")
            nodes = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
            weights = (wx * wy * wz).ravel()

        if orientation is not None:
            R_loc = np.asarray(orientation, dtype=np.float64).reshape(3, 3)
            nodes = nodes @ R_loc.T
        positions = c[None, :] + nodes
        moments = weights[:, None] * m_total[None, :]
        self.add_magnetic_dipoles(body_id, positions, moments, frame=frame)
        return positions

    def add_permanent_magnet_cylinder(
        self,
        body_id: int,
        center,
        radius: float,
        half_height: float,
        axis,
        remanence_vec,
        order: int = 2,
        frame: str = "body",
    ) -> np.ndarray:
        """Attach a uniformly magnetized cylindrical permanent magnet using Lean-4
        verified ring-Gauss volume quadrature.

        For ``order=2`` (default, 8 sub-dipoles on two axial planes ``+-hz/sqrt(3)``
        at ring radius ``a/sqrt(2)`` and 4 quadrature azimuths), total moment, centroid,
        and all 3x3 cylinder second moments ``(a^2/4, a^2/4, hz^2/3)`` are exact.
        """
        mu0 = 4.0 * np.pi * 1e-7
        c = np.asarray(center, dtype=np.float64).reshape(3)
        a = float(radius)
        hz = float(half_height)
        ax = np.asarray(axis, dtype=np.float64).reshape(3)
        Br = np.asarray(remanence_vec, dtype=np.float64).reshape(3)
        if a <= 0.0 or hz <= 0.0:
            raise ValueError(f"radius and half_height must be > 0, got {a}, {hz}")
        ax_norm = float(np.linalg.norm(ax))
        if ax_norm < 1e-12:
            raise ValueError("cylinder axis must be non-zero")
        e3 = ax / ax_norm
        ref = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(e3, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(e3, e1)

        vol = np.pi * a * a * (2.0 * hz)
        m_total = (vol / mu0) * Br

        if order == 1:
            nodes = np.zeros((1, 3), dtype=np.float64)
            weights = np.ones((1,), dtype=np.float64)
        elif order == 2:
            rr = a / np.sqrt(2.0)
            zz = hz / np.sqrt(3.0)
            pts = []
            for sz in (-1.0, 1.0):
                for ang in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
                    pts.append(rr * (np.cos(ang) * e1 + np.sin(ang) * e2) + (sz * zz) * e3)
            nodes = np.asarray(pts, dtype=np.float64)
            weights = np.full((8,), 1.0 / 8.0, dtype=np.float64)
        else:
            nz = int(order)
            nr = max(2, (int(order) + 1) // 2)
            nt = 2 * int(order)
            zi, wz = np.polynomial.legendre.leggauss(nz)
            wz = 0.5 * wz
            ui, wu = np.polynomial.legendre.leggauss(nr)
            wu = 0.5 * wu
            ri = a * np.sqrt(0.5 * (ui + 1.0))  # exact area-measure quadrature in r^2
            thetas = np.linspace(0.0, 2.0 * np.pi, nt, endpoint=False)
            pts = []
            wts = []
            for iz in range(nz):
                for ir in range(nr):
                    for it in range(nt):
                        ang = thetas[it]
                        pts.append(ri[ir] * (np.cos(ang) * e1 + np.sin(ang) * e2) + (zi[iz] * hz) * e3)
                        wts.append(wz[iz] * wu[ir] / nt)
            nodes = np.asarray(pts, dtype=np.float64)
            weights = np.asarray(wts, dtype=np.float64)

        positions = c[None, :] + nodes
        moments = weights[:, None] * m_total[None, :]
        self.add_magnetic_dipoles(body_id, positions, moments, frame=frame)
        return positions

    def set_magnetic_scale(self, scale: float) -> None:
        """Scale all permanent-magnet dipole interactions at runtime (0.0 disables)."""
        self._engine.set_magnetic_scale(float(scale))

    def get_magnetic_scale(self) -> float:
        return float(self._engine.get_magnetic_scale())

    def get_magnetic_wrench(self, body_id: int):
        """Return ``(force_N (3,), torque_Nm (3,) about body COM, total_energy_J)``."""
        return self._engine.get_magnetic_wrench(int(body_id))

    def get_magnetic_energy(self) -> float:
        """Return current total physical magnetic potential energy U in Joules (without dt^2)."""
        return float(self._engine.get_magnetic_energy())

    @property
    def num_magnetic_dipoles(self) -> int:
        return int(self._engine.get_magnetic_dipole_count())

    @property
    def num_magnetic_pairs(self) -> int:
        return int(self._engine.get_magnetic_pair_count())
