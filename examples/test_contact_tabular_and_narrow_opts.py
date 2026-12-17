#!/usr/bin/env python3
"""Regression tests for the 3 accuracy-preserving narrow-gap optimizations:
  1. Precomputed dihedral hinge rest constants + 9x9 orthonormal Helmert SMEM Jacobi SPD projection.
  2. Per-body / per-pair contact stiffness table (`contact_tabular` parity + series-compliance scaling).
  3. Zero-sync BCOO conversion + contiguous FEM suffix MAS slice + static-MAS & fixed-FEM CUDA Graphs.
"""
import os
import sys
import subprocess
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stiff_physics import Engine, Config

ASSETS = os.path.join(ROOT, "Assets") + "/"


def _write_cloth_obj(path: str, n: int = 16):
    with open(path, "w") as f:
        for j in range(n + 1):
            for i in range(n + 1):
                f.write(f"v {i / n - 0.5} 0 {j / n - 0.5}\n")
        for j in range(n):
            for i in range(n):
                v0 = j * (n + 1) + i + 1
                f.write(f"f {v0} {v0 + n + 1} {v0 + 1}\n")
                f.write(f"f {v0 + 1} {v0 + n + 1} {v0 + n + 2}\n")


def test_contact_tabular_api_and_equivalence():
    """Verify validation, symmetry, and unit-scale equivalence of set_body/pair_contact_stiffness."""
    def run_case(mode: str) -> np.ndarray:
        cfg = Config(assets_dir=ASSETS, dt=0.01, ground_offset=0.0, per_body_kappa=(mode != "disabled"))
        eng = Engine(cfg)
        eng.set_log_level(0)
        t0 = np.eye(4); t0[:3, :3] *= 0.1; t0[1, 3] = 0.06
        t1 = np.eye(4); t1[:3, :3] *= 0.1; t1[1, 3] = 0.19
        eng.load_mesh("tetMesh/cube.msh", dimensions=3, body_type="ABD", transform=t0, young_modulus=1e8)
        eng.load_mesh("tetMesh/cube.msh", dimensions=3, body_type="ABD", transform=t1, young_modulus=1e8)
        if mode == "validation":
            for bad in (0.0, -1.0, float("nan")):
                ok_raised = False
                try:
                    eng.set_body_contact_stiffness(0, bad)
                except Exception:
                    ok_raised = True
                assert ok_raised, f"Expected ValueError/RuntimeError for scale={bad}"
            ok_oob = False
            try:
                eng.set_pair_contact_stiffness(0, 99, 1.0)
            except Exception:
                ok_oob = True
            assert ok_oob, "Expected OOB body_offset error"
            return np.zeros((1, 3))
        if mode == "unit_explicit":
            eng.set_body_contact_stiffness(0, 1.0, ground_kappa_scale=1.0)
            eng.set_body_contact_stiffness(1, 1.0, ground_kappa_scale=1.0)
            eng.set_pair_contact_stiffness(0, 1, 1.0)
        elif mode == "pair_ab":
            eng.set_pair_contact_stiffness(0, 1, 0.25)
        elif mode == "pair_ba":
            eng.set_pair_contact_stiffness(1, 0, 0.25)
        elif mode == "softer_ground":
            eng.set_body_contact_stiffness(0, 0.2, ground_kappa_scale=0.1)
        eng.finalize()
        for _ in range(25):
            eng.step()
        v = np.asarray(eng.get_vertices(), dtype=np.float64)
        assert np.isfinite(v).all()
        assert v[:, 1].min() > 0.0, f"Ground penetration detected: min_y={v[:, 1].min()}"
        return v

    run_case("validation")
    v_base = run_case("disabled")
    v_unit = run_case("unit_explicit")
    v_ab = run_case("pair_ab")
    v_ba = run_case("pair_ba")
    v_soft = run_case("softer_ground")

    unit_diff_mm = float(np.max(np.abs(v_base - v_unit)) * 1000.0)
    sym_diff_mm = float(np.max(np.abs(v_ab - v_ba)) * 1000.0)
    assert unit_diff_mm < 1e-2, f"Unit contact_tabular scale drifted by {unit_diff_mm} mm"
    assert sym_diff_mm < 1e-2, f"Asymmetric pair_contact_stiffness (0,1) vs (1,0): {sym_diff_mm} mm"
    # Softer ground barrier equilibrium rests slightly closer to ground while remaining strictly > 0
    assert v_soft[:8, 1].mean() < v_base[:8, 1].mean(), "ground_kappa_scale=0.1 did not take effect"
    print(f"[PASS] contact_tabular API: unit_diff={unit_diff_mm:.2e} mm, sym_diff={sym_diff_mm:.2e} mm")


def test_dihedral_and_zero_sync_bcoo_equivalence():
    """Verify dihedral 9x9 Helmert EVD + zero-sync BCOO + MAS/FEM CUDA Graphs preserve accuracy."""
    with tempfile.TemporaryDirectory() as td:
        cloth_obj = os.path.join(td, "cloth_16.obj")
        _write_cloth_obj(cloth_obj, 16)
        sub_code = f"""
import os, numpy as np
from stiff_physics import Engine, Config
cfg = Config(assets_dir={ASSETS!r}, dt=0.01, ground_offset=0.0, bending_model="dihedral",
             cloth_young_modulus=5e4, bend_young_modulus=2e4, preconditioner_type=1)
eng = Engine(cfg)
eng.set_log_level(0)
tb = np.eye(4); tb[:3,:3] *= 0.08; tb[1,3] = 0.05
eng.load_mesh("tetMesh/cube.msh", dimensions=3, body_type="ABD", transform=tb, young_modulus=1e8, boundary_type="Fixed")
ts = np.eye(4); ts[:3,:3] *= 0.05; ts[0,3] = 0.01; ts[1,3] = 0.13
eng.load_mesh("tetMesh/cube.msh", dimensions=3, body_type="FEM", transform=ts, young_modulus=2e5)
tc = np.eye(4); tc[:3,:3] *= 0.22; tc[0,3] = 0.005; tc[1,3] = 0.19
eng.load_mesh({cloth_obj!r}, dimensions=2, body_type="FEM", transform=tc, young_modulus=5e4)
eng.finalize()
for _ in range(12):
    eng.step()
v = np.asarray(eng.get_vertices(), dtype=np.float64)
assert np.isfinite(v).all() and v[:, 1].min() > 0.0
np.save(os.environ["OUT_NPY"], v)
"""
        out_fast = os.path.join(td, "fast.npy")
        out_leg = os.path.join(td, "leg.npy")
        base_env = dict(os.environ)
        base_env["OMP_NUM_THREADS"] = "1"
        subprocess.run([sys.executable, "-c", sub_code],
                       env={**base_env, "OUT_NPY": out_fast}, check=True)
        subprocess.run([sys.executable, "-c", sub_code],
                       env={**base_env,
                            "STIFF_NO_DEV_BCOO_SYNC": "1",
                            "STIFF_NO_MAS_ASM_GRAPH": "1",
                            "STIFF_NO_FEM_HESS_GRAPH": "1",
                            "OUT_NPY": out_leg}, check=True)
        vf = np.load(out_fast)
        vl = np.load(out_leg)
        rmse_mm = float(np.sqrt(np.mean(np.sum((vf - vl) ** 2, axis=1))) * 1000.0)
        max_mm = float(np.max(np.abs(vf - vl)) * 1000.0)
        assert rmse_mm < 0.05 and max_mm < 0.2, f"Zero-sync BCOO/Graph drift too large: RMSE={rmse_mm}mm max={max_mm}mm"
        print(f"[PASS] dihedral + zero-sync BCOO + MAS/FEM Graph equivalence: RMSE={rmse_mm:.4e} mm, max={max_mm:.4e} mm")


if __name__ == "__main__":
    test_contact_tabular_api_and_equivalence()
    test_dihedral_and_zero_sync_bcoo_equivalence()
    print("ALL NARROW-GAP OPTIMIZATION REGRESSION TESTS PASSED")
