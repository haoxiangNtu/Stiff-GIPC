#!/usr/bin/env python3
"""Self-contained regression gate for Native B-IPC BatchedEngine (C1 / C2 / C3).

Verifies:
  1. C3 Single-World Equivalence : BatchedEngine(B=1) vs Engine(N=1)
  2. C1 Strict Batch Invariance  : bitwise (0.0-ULP) equivalence across B=1..512
                                   and between schedule='lockstep' and 'refill'
  3. C1 Poison Quarantine        : NaN injection into env 1 quarantines env 1 (status=3)
                                   while envs 0, 2..B-1 stay 0.0-ULP bit-identical
  4. C2 Overflow Rollback & 0-Pen: tiny initial contact caps trigger mid-step rollback +
                                   auto-doubling replay that matches large caps bit-exactly
                                   with min_distance > 0 across all worlds.

Run:  python3 examples/test_batched_bipc.py
"""
import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
ASSETS = os.path.join(ROOT, "Assets") + "/"

from stiff_physics import Engine, Config, BatchedEngine


def make_pusher_box(hx, hy, hz):
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ], dtype=np.float64)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    return v, f


def make_tet_block(nx=5, ny=4, nz=5, size=(0.06, 0.04, 0.06)):
    lx, ly, lz = size
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx)
    ys = np.linspace(0.0025, 0.0025 + ly, ny)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz)
    verts = np.zeros((nx * ny * nz, 3), dtype=np.float64)

    def vid(i, j, k):
        return (i * ny + j) * nz + k

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                verts[vid(i, j, k)] = [xs[i], ys[j], zs[k]]
    kuhn6 = [(0, 1, 3, 7), (0, 1, 7, 5), (0, 2, 3, 7), (0, 2, 7, 6), (0, 4, 5, 7), (0, 4, 7, 6)]
    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = [vid(i, j, k), vid(i+1, j, k), vid(i, j+1, k), vid(i+1, j+1, k),
                     vid(i, j, k+1), vid(i+1, j, k+1), vid(i, j+1, k+1), vid(i+1, j+1, k+1)]
                for a, b, d, e in kuhn6:
                    ia, ib, id_, ie = c[a], c[b], c[d], c[e]
                    if np.linalg.det(np.stack([verts[ib]-verts[ia], verts[id_]-verts[ia], verts[ie]-verts[ia]], axis=1)) < 0:
                        id_, ie = ie, id_
                    tets.append([ia, ib, id_, ie])
    return verts, np.asarray(tets, dtype=np.int32)


def build_template():
    cfg = Config(
        dt=1.0 / 60.0, density=1000.0, young_modulus=2.0e5, poisson_rate=0.4,
        friction_rate=0.5, gd_friction_rate=0.5, ground_offset=0.0,
        newton_tol=1e-2, newton_iter_cap=128, pcg_tol=1e-4,
        prismatic_strength_ratio=2000.0, friction_anchor=False, assets_dir=ASSETS,
    )
    cfg._cfg.absolute_dhat = 2e-3
    eng = Engine(cfg)
    eng.set_log_level(0)

    av, af = make_pusher_box(0.005, 0.005, 0.005)
    pv, pf = make_pusher_box(0.03, 0.008, 0.03)
    y0 = 0.0535
    tf_a = np.eye(4); tf_a[:3, 3] = [0.0, y0 + 0.08, 0.0]
    tf_s = np.eye(4); tf_s[:3, 3] = [0.0, y0 + 0.04, 0.0]
    tf_p = np.eye(4); tf_p[:3, 3] = [0.0, y0, 0.0]
    eng.load_mesh_from_data(av, af, 3, 3, 0, tf_a, 1e8, 1)
    eng.load_mesh_from_data(av, af, 3, 3, 0, tf_s, 1e8, 0)
    eng.load_mesh_from_data(pv, pf, 3, 3, 0, tf_p, 1e8, 0)
    for bid in (0, 1, 2):
        eng.add_ground_collision_skip(bid)
    eng.add_collision_exclusion(0, 1)
    eng.add_collision_exclusion(0, 2)
    eng.add_collision_exclusion(1, 2)
    eng.add_prismatic_joint(0, 1, [0.0, y0 + 0.06, 0.0], [0.0, 1.0, 0.0], -0.05, 0.05)
    eng.add_prismatic_joint(1, 2, [0.0, y0 + 0.02, 0.0], [1.0, 0.0, 0.0], -0.08, 0.08)

    bv, bt = make_tet_block()
    eng.load_mesh_from_data(bv, bt, 4, 3, 1, np.eye(4), 2.0e5, 0)
    eng.add_collision_exclusion(0, 3)
    eng.add_collision_exclusion(1, 3)
    eng.finalize()
    return eng


def make_controls(num_envs: int, steps: int):
    ctrl = np.zeros((steps, num_envs, 2), dtype=np.float64)
    axes = np.zeros((num_envs, 3), dtype=np.float64)
    for e in range(num_envs):
        delay = (e * 7) % 15
        depth = 0.008 + 0.007 * ((e * 13) % 11) / 10.0
        slide = 0.015 + 0.015 * ((e * 17) % 9) / 8.0
        ang = 2.0 * math.pi * ((e * 23) % 16) / 16.0
        axes[e] = [math.cos(ang), 0.0, math.sin(ang)]
        for s in range(steps):
            tl = s - delay
            if tl <= 0:
                dy, ds = 0.0, 0.0
            elif tl <= 15:
                dy = -depth * 0.5 * (1.0 - math.cos(math.pi * tl / 15.0))
                ds = 0.0
            else:
                dy = -depth
                u = min(1.0, (tl - 15) / 15.0)
                ds = slide * 0.5 * (1.0 - math.cos(math.pi * u))
            ctrl[s, e, 0] = dy
            ctrl[s, e, 1] = ds
    return ctrl, axes


def main():
    steps = 30
    tmpl = build_template()

    # 1. C3 Single-world physics equivalence
    ctrl1, axes1 = make_controls(1, steps)
    b1 = BatchedEngine(tmpl, num_envs=1, schedule="lockstep")
    b1.set_prismatic_joint_axes(1, axes1)
    b1.set_window_controls(ctrl1)
    b1.step_window(steps, "lockstep")
    vb1 = b1.get_env_vertices(0)

    e1 = build_template()
    for s in range(steps):
        e1.set_prismatic_target(0, float(ctrl1[s, 0, 0]))
        e1.set_prismatic_target(1, float(ctrl1[s, 0, 1]))
        e1.step()
    ve1 = np.asarray(e1.get_vertices())
    c3_mm = 1000.0 * float(np.max(np.linalg.norm(vb1 - ve1, axis=1)))
    assert c3_mm < 1.0, f"C3 single-world diff too large: {c3_mm} mm"

    # 2. C1 Bitwise batch invariance across B and lockstep vs refill
    ref8 = None
    for B in (1, 8, 64, 512):
        ctrl, axes = make_controls(B, steps)
        for sched in ("lockstep", "refill"):
            beng = BatchedEngine(tmpl, num_envs=B, schedule=sched)
            beng.set_prismatic_joint_axes(1, axes)
            beng.set_window_controls(ctrl)
            beng.step_window(steps, sched)
            assert np.array_equal(beng.get_env_vertices(0), vb1), f"C1 env0 mismatch at B={B} {sched}"
            if B >= 8:
                v8 = beng.get_vertices_batch()[:8]
                if ref8 is None:
                    ref8 = v8.copy()
                assert np.array_equal(v8, ref8), f"C1 env0..7 mismatch at B={B} {sched}"

    # 3. C1 Neighbor NaN poison quarantine
    ctrl16, axes16 = make_controls(16, steps)
    bc = BatchedEngine(tmpl, num_envs=16, schedule="refill")
    bc.set_prismatic_joint_axes(1, axes16)
    bc.set_window_controls(ctrl16)
    bc.step_window(steps, "refill")
    vc = bc.get_vertices_batch()

    bp = BatchedEngine(tmpl, num_envs=16, schedule="refill")
    bp.set_prismatic_joint_axes(1, axes16)
    bad = bp.get_env_vertices(1)
    bad[-1, 0] = float("nan")
    bp.set_env_vertices(1, bad)
    bp.set_window_controls(ctrl16)
    bp.step_window(steps, "refill")
    vp = bp.get_vertices_batch()
    st_arr = bp.get_env_status()
    assert st_arr[1] == 3 and all(st_arr[i] == 1 for i in range(16) if i != 1)
    keep = [i for i in range(16) if i != 1]
    assert np.array_equal(vp[keep], vc[keep]), "NaN poison leaked to healthy neighbors!"

    # 4. C2 Overflow rollback bit-identity & zero-penetration audit
    btiny = BatchedEngine(
        tmpl, num_envs=16, schedule="refill",
        initial_dcd_cap=4, initial_ccd_cap=4, initial_lr_cap=8,
    )
    btiny.set_prismatic_joint_axes(1, axes16)
    btiny.set_window_controls(ctrl16)
    btiny.step_window(steps, "refill")
    assert btiny.last_stats.overflow_rollbacks > 0
    assert np.array_equal(btiny.get_vertices_batch(), vc)
    min_d = btiny.compute_min_distance()
    assert float(np.min(min_d)) > 0.0

    print(f"[test_batched_bipc] PASS (C3 max_diff={c3_mm:.4f} mm, C1 bitwise 0-ULP up to B=512, "
          f"C2 rollbacks={btiny.last_stats.overflow_rollbacks}, min_dist={np.min(min_d)*1000:.4f} mm)")


if __name__ == "__main__":
    main()
