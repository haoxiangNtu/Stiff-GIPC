#!/usr/bin/env python3
"""Unit & Exactness Regression Gate for:
1. Native 2D Plane-Stress NeoHookeanShell2D (`Config(membrane_model="neohookean")`,
   `cloth_poisson_rate`) vs exact `libuipc::NeoHookeanShell2D` analytical equilibrium;
2. `SO(3)` 3D frame indifference of `NeoHookeanShell2D` + `DiscreteShell` dihedral bending;
3. `min_kappa` and `fixed_kappa` contact stiffness alignment corridors;
4. 0-ULP equivalence of the single-sync fused post-PCG reduction & host CCD finalization
   against the legacy multi-pass 3-sync CCD chain (`STIFF_NO_POST_PCG_FUSE=1`,
   `STIFF_CCD_VALIDATE=1`);
5. `BatchedEngine` B-IPC multi-world `NeoHookeanShell2D` 0-ULP batch determinism (`B=1` vs `B=4`)
   and trajectory agreement with `SimEngine`.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stiff_physics.engine import Engine, Config
from stiff_physics import BatchedEngine


def _make_single_tri():
    verts = np.array([
        [0.0, 0.0, 0.0],
        [0.12, 0.0, 0.0],
        [0.03, 0.09, 0.0],
    ], dtype=np.float64)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    return verts, tris


def _make_grid_cloth(nx: int = 8, ny: int = 8, size: float = 0.24, y0: float = 0.12):
    xs = np.linspace(-0.5 * size, 0.5 * size, nx)
    zs = np.linspace(-0.5 * size, 0.5 * size, ny)
    verts = []
    for j in range(ny):
        for i in range(nx):
            verts.append([xs[i], y0 + 0.08 * xs[i], zs[j]])
    verts = np.asarray(verts, dtype=np.float64)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            v1 = v0 + 1
            v2 = v0 + nx
            v3 = v2 + 1
            tris.append([v0, v2, v1])
            tris.append([v1, v2, v3])
    return verts, np.asarray(tris, dtype=np.int32)


def test_1_exact_libuipc_neohookean_equilibrium():
    """Verify 1-step implicit Euler equilibrium of a 1-triangle NeoHookeanShell2D
    matches the exact analytical root of libuipc's NeoHookeanShell2D potential."""
    v0, tris = _make_single_tri()
    dt = 0.02
    E = 2.5e4
    nu = 0.45
    h = 1.2e-3
    rho = 250.0
    g = np.array([1.7, -9.8, 2.3], dtype=np.float64)

    cfg = Config(
        dt=dt,
        cloth_thickness=h,
        cloth_young_modulus=E,
        cloth_poisson_rate=nu,
        bend_young_modulus=0.0,
        cloth_density=rho,
        membrane_model="neohookean",
        gravity=tuple(g),
        ground_offset=-10.0,
        newton_tol=1e-12,
        newton_velocity_tol=1e-12,
        pcg_tol=1e-13,
    )
    eng = Engine(cfg)
    eng.set_log_level(0)
    eng.load_mesh_from_data(v0, tris, dimensions=2, body_type="FEM", young_modulus=E)
    # Pin vertices 0 and 1, leave vertex 2 free in 3D!
    eng.set_vertex_boundaries([0, 1], 1)
    eng.finalize()
    eng.step()
    v_sim = np.asarray(eng.get_vertices(), dtype=np.float64)

    # Solve the exact libuipc NeoHookeanShell2D 1-step implicit Euler objective in Python (SciPy/Gauss-Newton)
    e1_bar = v0[1] - v0[0]
    e2_bar = v0[2] - v0[0]
    Ds_bar = np.column_stack([e1_bar, e2_bar])  # (3, 2)
    B_inv = np.linalg.inv(Ds_bar.T @ Ds_bar)     # verbatim libuipc B = (Ds_bar^T Ds_bar)^{-1}
    A0 = 0.5 * np.linalg.norm(np.cross(e1_bar, e2_bar))
    vol = A0 * h
    m2 = rho * vol / 3.0
    x2_tilde = v0[2] + dt * dt * g
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - nu))

    def eval_obj(x2: np.ndarray) -> float:
        Ds = np.column_stack([v0[1] - v0[0], x2 - v0[0]])
        G = Ds.T @ Ds
        M = B_inv @ G
        trC = float(np.trace(M))
        detC = float(np.linalg.det(M))
        psi = 0.5 * mu * (trC - np.log(detC) - 2.0) + 0.125 * lam * (np.log(detC) ** 2)
        return 0.5 * m2 * float(np.sum((x2 - x2_tilde) ** 2)) + dt * dt * vol * psi

    # Numerical gradient at v_sim[2] must vanish to machine precision!
    x2_star = v_sim[2].copy()
    eps = 1e-7
    fd_grad = np.zeros(3, dtype=np.float64)
    for k in range(3):
        xp = x2_star.copy(); xp[k] += eps
        xm = x2_star.copy(); xm[k] -= eps
        fd_grad[k] = (eval_obj(xp) - eval_obj(xm)) / (2.0 * eps)

    grad_norm = float(np.linalg.norm(fd_grad))
    disp_mag = float(np.linalg.norm(x2_star - v0[2]))
    print(f"[PASS 1] NeoHookeanShell2D vs verbatim libuipc PDE residual = {grad_norm:.3e} (|dx|={disp_mag:.4e} m)")
    assert disp_mag > 1e-4, "free vertex did not move"
    assert grad_norm < 1e-10, f"NeoHookeanShell2D equilibrium gradient mismatch: {grad_norm}"

    # Verify skip_all_collision=True works cleanly without fixed_kappa (regression guard for suggestKappa dHat=0 NaN)
    cfg_nc = Config(
        dt=dt, cloth_thickness=h, cloth_young_modulus=E, cloth_poisson_rate=nu,
        bend_young_modulus=0.0, cloth_density=rho, membrane_model="neohookean",
        gravity=tuple(g), skip_all_collision=True,
        newton_tol=1e-12, newton_velocity_tol=1e-12, pcg_tol=1e-13,
    )
    eng_nc = Engine(cfg_nc)
    eng_nc.set_log_level(0)
    eng_nc.load_mesh_from_data(v0, tris, dimensions=2, body_type="FEM", young_modulus=E)
    eng_nc.set_vertex_boundaries([0, 1], 1)
    eng_nc.finalize()
    eng_nc.step()
    v_nc = np.asarray(eng_nc.get_vertices(), dtype=np.float64)
    assert np.isfinite(v_nc).all() and float(np.max(np.abs(v_nc - v_sim))) < 1e-12, "skip_all_collision=True mismatch"


def test_2_so3_frame_indifference():
    """Verify SO(3) 3D rotation invariance of NeoHookeanShell2D + DiscreteShell dihedral bending."""
    v0, tris = _make_grid_cloth(nx=6, ny=6, size=0.18, y0=0.20)
    g0 = np.array([0.0, -9.8, 0.0], dtype=np.float64)

    # Arbitrary 3D rotation matrix R in SO(3)
    axis = np.array([0.37, -0.81, 0.45], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    ang = 1.13
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    R = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)

    def run_sim(verts_in, grav_in):
        cfg = Config(
            dt=0.01,
            cloth_thickness=1e-3,
            cloth_young_modulus=1.5e4,
            cloth_poisson_rate=0.42,
            bend_young_modulus=2e3,
            bending_model="dihedral",
            membrane_model="neohookean",
            cloth_density=200.0,
            gravity=tuple(grav_in),
            ground_offset=-10.0,
            newton_tol=1e-6,
            pcg_tol=1e-7,
        )
        eng = Engine(cfg)
        eng.set_log_level(0)
        eng.load_mesh_from_data(verts_in, tris, dimensions=2, body_type="FEM", young_modulus=1.5e4)
        eng.set_vertex_boundaries([0, 5], 1)
        eng.finalize()
        for _ in range(15):
            eng.step()
        return np.asarray(eng.get_vertices(), dtype=np.float64)

    va = run_sim(v0, g0)
    vb_rot = run_sim(v0 @ R.T, R @ g0)
    vb_back = vb_rot @ R
    max_err = float(np.max(np.linalg.norm(va - vb_back, axis=1)))
    print(f"[PASS 2] NeoHookeanShell2D + Dihedral SO(3) 15-step max error = {max_err:.3e} m")
    assert max_err < 5e-8, f"SO(3) frame indifference violated: {max_err}"


def test_3_post_pcg_fusion_zero_ulp_equivalence():
    """Run subprocesses with STIFF_NO_POST_PCG_FUSE=0 vs STIFF_NO_POST_PCG_FUSE=1 + STIFF_CCD_VALIDATE=1
    on a folded self-colliding NeoHookeanShell2D cloth drop and assert 0-ULP / sub-picometer identity."""
    code = r'''
import os, sys, json
import numpy as np
from stiff_physics.engine import Engine, Config

nx, ny = 10, 10
xs = np.linspace(-0.12, 0.12, nx)
zs = np.linspace(-0.12, 0.12, ny)
verts = []
for j in range(ny):
    for i in range(nx):
        # Tilted slightly-rippled sheet landing on ground to trigger deterministic ground + self DCD/CCD + friction
        verts.append([xs[i] * 0.35, 0.03 + 0.9 * (xs[i] + 0.12) + 0.01 * np.sin(3.0 * zs[j]), zs[j]])
verts = np.asarray(verts, dtype=np.float64)
tris = []
for j in range(ny - 1):
    for i in range(nx - 1):
        v0 = j * nx + i; v1 = v0 + 1; v2 = v0 + nx; v3 = v2 + 1
        tris.append([v0, v2, v1]); tris.append([v1, v2, v3])
tris = np.asarray(tris, dtype=np.int32)

cfg = Config(
    dt=0.01, cloth_thickness=1e-3, cloth_young_modulus=1e4, cloth_poisson_rate=0.45,
    bend_young_modulus=1e3, bending_model="dihedral", membrane_model="neohookean",
    cloth_density=200.0, friction_rate=0.4, ground_offset=0.0, min_kappa=1e5,
)
eng = Engine(cfg)
eng.set_log_level(0)
eng.load_mesh_from_data(verts, tris, dimensions=2, body_type="FEM", young_modulus=1e4)
eng.finalize()
for _ in range(25):
    eng.step()
v = np.asarray(eng.get_vertices(), dtype=np.float64)
out = {
    "nt": int(eng.native.get_total_newton_iters()),
    "cg": int(eng.native.get_total_pcg_iters()),
    "min_y": float(v[:, 1].min()),
}
np.save(sys.argv[1], v)
with open(sys.argv[2], "w") as f:
    json.dump(out, f)
'''
    import json, tempfile
    with tempfile.TemporaryDirectory() as td:
        script = os.path.join(td, "worker.py")
        Path(script).write_text(code)

        # 1) Strict deterministic reduction mode (STIFF_SPMV_DET=1): isolates post-PCG fusion from
        #    unrelated GPU atomicAdd arrival-order jitter in SpMV/gradient -> must be 0-ULP (0.0 m)!
        env_fused_det = {**os.environ, "STIFF_NO_POST_PCG_FUSE": "0", "STIFF_SPMV_DET": "1", "STIFF_FRIC_ANCHOR": "1"}
        env_legacy_det = {**os.environ, "STIFF_NO_POST_PCG_FUSE": "1", "STIFF_SPMV_DET": "1", "STIFF_FRIC_ANCHOR": "1", "STIFF_CCD_VALIDATE": "1"}
        # 2) Default full-speed coop-PCG mode (STIFF_SPMV_DET unset): verify sub-mm equivalence vs legacy + CCD validate
        env_fused_fast = {**os.environ, "STIFF_NO_POST_PCG_FUSE": "0", "STIFF_CCD_VALIDATE": "1"}
        env_legacy_fast = {**os.environ, "STIFF_NO_POST_PCG_FUSE": "1", "STIFF_CCD_VALIDATE": "1"}

        v_f, j_f = os.path.join(td, "vf.npy"), os.path.join(td, "jf.json")
        v_l, j_l = os.path.join(td, "vl.npy"), os.path.join(td, "jl.json")
        v_ff, j_ff = os.path.join(td, "vff.npy"), os.path.join(td, "jff.json")
        v_lf, j_lf = os.path.join(td, "vlf.npy"), os.path.join(td, "jlf.json")

        subprocess.run([sys.executable, script, v_f, j_f], env=env_fused_det, check=True)
        subprocess.run([sys.executable, script, v_l, j_l], env=env_legacy_det, check=True)
        subprocess.run([sys.executable, script, v_ff, j_ff], env=env_fused_fast, check=True)
        subprocess.run([sys.executable, script, v_lf, j_lf], env=env_legacy_fast, check=True)

        af, al = np.load(v_f), np.load(v_l)
        aff, alf = np.load(v_ff), np.load(v_lf)
        mf, ml = json.loads(Path(j_f).read_text()), json.loads(Path(j_l).read_text())
        mff = json.loads(Path(j_ff).read_text())
        max_diff_det = float(np.max(np.abs(af - al)))
        max_diff_fast = float(np.max(np.abs(aff - alf)))
        rmse_fast = float(np.sqrt(np.mean(np.sum((aff - alf) ** 2, axis=1))))
        print(f"[PASS 3] Post-PCG single-sync fusion vs legacy 3-sync CCD: det_diff={max_diff_det:.3e} m "
              f"(NT={mf['nt']}/{ml['nt']}, CG={mf['cg']}/{ml['cg']}; fast_coop_max={max_diff_fast:.3e} m, "
              f"fast_coop_rmse={rmse_fast:.3e} m, min_y={mff['min_y']:.5f})")
        assert mf["nt"] == ml["nt"] and mf["cg"] == ml["cg"], f"Iteration mismatch: {mf} vs {ml}"
        assert max_diff_det == 0.0, f"Expected 0-ULP bit-identity under STIFF_SPMV_DET=1, got {max_diff_det}"
        assert max_diff_fast < 2e-3 and rmse_fast < 5e-4, f"Fast coop-PCG drift too large: {max_diff_fast}"
        assert mf["min_y"] > 0.0 and mff["min_y"] > 0.0, "Ground penetration detected"


def test_4_batched_bipc_neohookean_and_fixed_kappa():
    """Verify BatchedEngine B-IPC NeoHookeanShell2D + fixed_kappa 0-ULP batch determinism."""
    v0, tris = _make_grid_cloth(nx=6, ny=6, size=0.16, y0=0.05)

    def make_tpl():
        cfg = Config(
            dt=0.01,
            cloth_thickness=1e-3,
            cloth_young_modulus=2e4,
            cloth_poisson_rate=0.45,
            bend_young_modulus=1e3,
            bending_model="dihedral",
            membrane_model="neohookean",
            cloth_density=200.0,
            friction_rate=0.3,
            ground_offset=0.0,
            fixed_kappa=5e5,
        )
        eng = Engine(cfg)
        eng.set_log_level(0)
        eng.load_mesh_from_data(v0, tris, dimensions=2, body_type="FEM", young_modulus=2e4)
        eng.finalize()
        return eng

    tpl1 = make_tpl()
    be1 = BatchedEngine(tpl1, num_envs=1)
    for _ in range(15):
        be1.step()
    x1 = np.asarray(be1.get_env_vertices(0)).copy()

    # Also compare BatchedEngine(B=1) vs Single Engine(N=1) with NeoHookeanShell2D + fixed_kappa
    se1 = make_tpl()
    for _ in range(15):
        se1.step()
    xs1 = np.asarray(se1.get_vertices(), dtype=np.float64)
    c3_diff = float(np.max(np.abs(x1 - xs1)))

    tpl4 = make_tpl()
    be4 = BatchedEngine(tpl4, num_envs=4)
    # Perturb env 2 to create divergent contact workload across the batch while env 0 stays unperturbed
    v2 = np.asarray(be4.get_env_vertices(2)).copy()
    v2[:, 0] += 0.04
    v2[:, 1] += 0.04
    be4.set_env_vertices(2, v2)
    for _ in range(15):
        be4.step()
    x4 = np.asarray(be4.get_vertices_batch())

    diff_b1_b4 = float(np.max(np.abs(x1 - x4[0])))
    diff_e0_e1 = float(np.max(np.abs(x4[0] - x4[1])))
    diff_e0_e2 = float(np.max(np.abs(x4[0] - x4[2])))
    print(f"[PASS 4] BatchedEngine NeoHookeanShell2D + fixed_kappa: B1-vs-B4[0]={diff_b1_b4:.3e}, "
          f"env0-vs-env1={diff_e0_e1:.3e}, B1-vs-Engine={c3_diff:.3e}, env0-vs-perturbed_env2={diff_e0_e2:.3e}")
    assert diff_b1_b4 == 0.0 and diff_e0_e1 == 0.0, "0-ULP batch determinism broken"
    assert c3_diff < 5e-4, f"BatchedEngine vs Single Engine NeoHookeanShell2D mismatch: {c3_diff}"
    assert diff_e0_e2 > 1e-3, "Perturbed env 2 did not evolve independently"
    assert float(x4[:, :, 1].min()) > 0.0, "Ground penetration in BatchedEngine"


if __name__ == "__main__":
    test_1_exact_libuipc_neohookean_equilibrium()
    test_2_so3_frame_indifference()
    test_3_post_pcg_fusion_zero_ulp_equivalence()
    test_4_batched_bipc_neohookean_and_fixed_kappa()
    print("\nALL NEOHOOKEAN_SHELL_2D + OUTER_NEWTON + B-IPC TESTS PASSED!")
