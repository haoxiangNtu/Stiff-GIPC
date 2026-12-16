"""Utility helpers for path resolution, math conversions, and host thread hygiene."""

from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path

_HOST_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_RTLD_NOLOAD = 4  # Linux glibc RTLD_NOLOAD: open only if already mapped in process


def configure_host_thread_hygiene(max_threads: int = 1, *, force: bool = False) -> dict[str, object]:
    """Prevent host BLAS/OpenMP thread oversubscription on high-core / multi-GPU servers.

    On many-core GPU nodes (e.g. 8x H20 with 300+ host CPUs), launching multiple
    Stiff-GIPC worker processes without bounding NumPy/OpenBLAS/OpenMP threads causes
    200-300 ms host futex stalls during lightweight frames.

    - Respects ``STIFF_PRESERVE_HOST_THREADS=1`` (opt-out) and any thread count
      environment variables explicitly set by the caller unless ``force=True``.
    - Also caps already-loaded OpenBLAS/MKL/OpenMP shared libraries in-process via
      ``RTLD_NOLOAD`` (for scripts that imported ``numpy`` before ``stiff_physics``).
    """
    if not force and os.environ.get("STIFF_PRESERVE_HOST_THREADS", "").strip().lower() in ("1", "true", "yes"):
        return {"skipped": True, "reason": "STIFF_PRESERVE_HOST_THREADS"}

    n = max(1, int(max_threads))
    preexisting = {k: os.environ[k] for k in _HOST_THREAD_ENV_VARS if k in os.environ and os.environ[k].strip()}
    applied_env: dict[str, str] = {}
    for k in _HOST_THREAD_ENV_VARS:
        if force or k not in preexisting:
            os.environ[k] = str(n)
            applied_env[k] = str(n)

    capped_libs: list[str] = []
    if sys.platform.startswith("linux"):
        try:
            mapped_paths: set[str] = set()
            with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 6 and parts[-1].startswith("/") and ".so" in parts[-1]:
                        mapped_paths.add(parts[-1])
            for path in sorted(mapped_paths):
                low = os.path.basename(path).lower()
                sym_candidates: tuple[str, ...] = ()
                if "openblas" in low and (force or "OPENBLAS_NUM_THREADS" not in preexisting):
                    sym_candidates = (
                        "scipy_openblas_set_num_threads64_",
                        "scipy_openblas_set_num_threads_64_",
                        "scipy_openblas_set_num_threads",
                        "openblas_set_num_threads64_",
                        "openblas_set_num_threads",
                    )
                elif "mkl_rt" in low and (force or "MKL_NUM_THREADS" not in preexisting):
                    sym_candidates = ("MKL_Set_Num_Threads", "mkl_set_num_threads")
                elif ("libgomp" in low or "libiomp" in low) and (force or "OMP_NUM_THREADS" not in preexisting):
                    sym_candidates = ("omp_set_num_threads",)
                if not sym_candidates:
                    continue
                try:
                    lib = ctypes.CDLL(path, mode=_RTLD_NOLOAD)
                except OSError:
                    continue
                for sym in sym_candidates:
                    fn = getattr(lib, sym, None)
                    if fn is not None:
                        try:
                            fn.argtypes = [ctypes.c_int]
                            fn.restype = None
                            fn(n)
                            capped_libs.append(f"{os.path.basename(path)}:{sym}={n}")
                            break
                        except Exception:
                            pass
        except OSError:
            pass

    return {"skipped": False, "max_threads": n, "applied_env": applied_env, "capped_libs": capped_libs}


def resolve_asset_path(path: str, assets_dir: str = "") -> str:
    """Resolve a relative asset path against the StiffGIPC assets directory."""
    if os.path.isabs(path):
        return path

    if assets_dir:
        candidate = os.path.join(assets_dir, path)
        if os.path.exists(candidate):
            return candidate

    project_root = Path(__file__).parent.parent
    for base in [project_root / "Assets", project_root]:
        candidate = base / path
        if candidate.exists():
            return str(candidate)

    return path


def deg2rad(degrees: float) -> float:
    return math.radians(degrees)


def rad2deg(radians: float) -> float:
    return math.degrees(radians)
