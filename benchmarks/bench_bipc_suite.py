#!/usr/bin/env python3
"""B-IPC (arXiv:2611.39802v1) Multi-Environment Benchmark Suite for Stiff-GIPC.

Implements the three canonical heterogeneous-workload deformable manipulation benchmarks
from B-IPC Table 3 & Appendix C with deterministic per-env counter-based PRNG controls:
  1. block_comp  : 9x9x5 = 405 verts (1,215 DOFs, 1,536 Neo-Hookean tets) + 2-axis prismatic ABD pusher
                   h = 1/60 s, dHat = 2 mm, mu = 0.5, press U[8,15] mm, slide U[20,40] mm, delay U{0..20}
  2. cloth_comp  : 31x31 = 961 verts (2,883 DOFs, 1,800 cloth tris) + 2-axis prismatic ABD pusher
                   h = 1/60 s, dHat = 2 mm, mu = 0.5, press/slide/delay randomized per env
  3. franka_duck : FR3 Franka (12 ABD bodies, 9 joints) + 270v/889tet soft Neo-Hookean duck
                   h = 1/60 s, dHat = 1.9 mm, mu = 0.5, heterogeneous phase offset U{0..30} steps
"""
import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np


def env_rng_u01(env_id: int, slot: int) -> float:
    """Counter-based deterministic [0, 1) sample keyed strictly by (env_id, slot) — B-IPC Appendix C."""
    h = hashlib.blake2b(f"{env_id}:{slot}".encode(), digest_size=8).digest()
    u = int.from_bytes(h, "little")
    return (u & ((1 << 53) - 1)) / float(1 << 53)


def build_tet_grid(nx: int, ny: int, nz: int, size_xyz):
    """Build (nx x ny x nz) vertices -> (nx-1)*(ny-1)*(nz-1)*6 Freudenthal/Kuhn tets.
    9x5x9 -> 405 vertices (1,215 DOFs) and 8*4*8*6 = 1,536 tets, matching B-IPC Note 11!
    """
    lx, ly, lz = size_xyz
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx)
    ys = np.linspace(0.0, ly, ny)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz)
    verts = np.zeros((nx * ny * nz, 3), dtype=np.float64)

    def vid(i, j, k):
        return (i * ny + j) * nz + k

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                verts[vid(i, j, k)] = [xs[i], ys[j], zs[k]]
    tets = []
    kuhn6 = [
        (0, 1, 3, 7),
        (0, 1, 7, 5),
        (0, 2, 3, 7),
        (0, 2, 7, 6),
        (0, 4, 5, 7),
        (0, 4, 7, 6),
    ]
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = [
                    vid(i, j, k),
                    vid(i + 1, j, k),
                    vid(i, j + 1, k),
                    vid(i + 1, j + 1, k),
                    vid(i, j, k + 1),
                    vid(i + 1, j, k + 1),
                    vid(i, j + 1, k + 1),
                    vid(i + 1, j + 1, k + 1),
                ]
                for a, b, d, e in kuhn6:
                    ia, ib, id_, ie = c[a], c[b], c[d], c[e]
                    det = np.linalg.det(np.stack([
                        verts[ib] - verts[ia],
                        verts[id_] - verts[ia],
                        verts[ie] - verts[ia],
                    ], axis=1))
                    if det < 0:
                        id_, ie = ie, id_
                    tets.append([ia, ib, id_, ie])
    return verts, np.asarray(tets, dtype=np.int32)


def build_cloth_grid(nx: int, nz: int, size_xz, y0: float):
    """31x31 -> 961 vertices (2,883 DOFs) and 30*30*2 = 1,800 triangles."""
    lx, lz = size_xz
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz)
    verts = np.zeros((nx * nz, 3), dtype=np.float64)
    for i in range(nx):
        for k in range(nz):
            verts[i * nz + k] = [xs[i], y0, zs[k]]
    tris = []
    for i in range(nx - 1):
        for k in range(nz - 1):
            v00 = i * nz + k
            v10 = (i + 1) * nz + k
            v01 = i * nz + (k + 1)
            v11 = (i + 1) * nz + (k + 1)
            tris.append([v00, v01, v11])
            tris.append([v00, v11, v10])
    return verts, np.asarray(tris, dtype=np.int32)


def build_box_surface(half_xyz):
    hx, hy, hz = half_xyz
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


def env_params(env_id: int, max_depth: float = 0.015, min_depth: float = 0.008):
    is_hard = (env_id % 16 == 15)
    delay = 0 if is_hard else int(env_rng_u01(env_id, 0) * 21)
    depth = max_depth if is_hard else (min_depth + (max_depth - min_depth) * env_rng_u01(env_id, 1))
    slide = 0.040 if is_hard else (0.020 + 0.020 * env_rng_u01(env_id, 2))
    angle = 2.0 * math.pi * env_rng_u01(env_id, 3)
    return delay, depth, slide, angle


def pusher_dy_ds(step: int, delay: int, depth: float, slide: float):
    t_local = step - delay
    if t_local <= 0:
        return 0.0, 0.0
    elif t_local <= 30:
        u = 0.5 * (1.0 - math.cos(math.pi * t_local / 30.0))
        return -depth * u, 0.0
    elif t_local <= 90:
        u = 0.5 * (1.0 - math.cos(math.pi * (t_local - 30) / 60.0))
        return -depth, slide * u
    elif t_local <= 120:
        u = 0.5 * (1.0 - math.cos(math.pi * (t_local - 90) / 30.0))
        return -depth * (1.0 - u), slide
    else:
        return 0.0, slide


def gpu_mem_mb(gpu_idx: int = 0) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def run_single_case(repo_dir: str, build_subdir: str, scene: str, num_envs: int, steps: int,
                    mode: str, per_env_exit: bool, precond: int):
    sys.path.insert(0, os.path.join(repo_dir, build_subdir))
    sys.path.insert(0, repo_dir)
    os.environ["STIFF_MULTIENV_MODE"] = mode

    for p in glob.glob(os.path.join(repo_dir, "Assets/sorted_mesh/tmp_mesh_*")) + glob.glob("./sorted_mesh/tmp_mesh_*"):
        try:
            os.remove(p)
        except OSError:
            pass

    from stiff_physics.engine import Engine, Config

    assets_dir = os.path.join(repo_dir, "Assets") + "/"
    dt = 1.0 / 60.0

    if scene in ("block_comp", "cloth_comp"):
        is_block = (scene == "block_comp")
        if is_block:
            b_verts, b_elems = build_tet_grid(9, 5, 9, (0.08, 0.04, 0.08))
            b_verts[:, 1] += 0.0025
            p_verts, p_tris = build_box_surface((0.035, 0.008, 0.035))
            y_pusher0 = 0.0425 + 0.008 + 0.003
            ep_list = [env_params(e, max_depth=0.015, min_depth=0.008) for e in range(num_envs)]
            cfg = Config(
                dt=dt, density=1000.0, young_modulus=2.0e5, poisson_rate=0.4,
                friction_rate=0.5, gd_friction_rate=0.5, relative_dhat=1e-3,
                ground_offset=0.0, newton_tol=1e-2, newton_iter_cap=128, pcg_tol=1e-4,
                prismatic_strength_ratio=2000.0, preconditioner_type=precond,
                multienv_mode=mode, per_env_exit=per_env_exit, assets_dir=assets_dir,
            )
        else:
            b_verts, b_elems = build_cloth_grid(31, 31, (0.24, 0.24), 0.0025)
            p_verts, p_tris = build_box_surface((0.04, 0.010, 0.04))
            y_pusher0 = 0.0025 + 0.010 + 0.004
            # Press cloth onto ground with 3.0..3.6mm clearance (> dHat=2mm)
            ep_list = [env_params(e, max_depth=0.0035, min_depth=0.0028) for e in range(num_envs)]
            cfg = Config(
                dt=dt, cloth_density=400.0, cloth_young_modulus=5.0e4, cloth_Thickness=0.0015,
                bend_stiffness=1.0e-3, friction_rate=0.5, gd_friction_rate=0.5,
                relative_dhat=1e-3, ground_offset=0.0, newton_tol=1e-2, newton_iter_cap=128,
                pcg_tol=1e-4, prismatic_strength_ratio=2000.0, preconditioner_type=precond,
                multienv_mode=mode, per_env_exit=per_env_exit, assets_dir=assets_dir,
            )

        cfg._cfg.absolute_dhat = 2e-3
        eng = Engine(cfg)
        eng.set_log_level(0)

        anchor_v, anchor_f = build_box_surface((0.005, 0.005, 0.005))
        body_groups = []
        # Load 3 ABD bodies per env: fixed anchor + y-stage + pusher plate (24 free ABD DOFs/env, matching B-IPC!)
        for e in range(num_envs):
            tf_a = np.eye(4); tf_a[:3, 3] = [0.0, y_pusher0 + 0.08, 0.0]
            tf_s = np.eye(4); tf_s[:3, 3] = [0.0, y_pusher0 + 0.04, 0.0]
            tf_p = np.eye(4); tf_p[:3, 3] = [0.0, y_pusher0, 0.0]
            b_anc = eng.abd_body_count
            eng.load_mesh_from_data(anchor_v, anchor_f, 3, 3, 0, tf_a, 1e8, 1)  # Fixed
            b_stg = eng.abd_body_count
            eng.load_mesh_from_data(anchor_v, anchor_f, 3, 3, 0, tf_s, 1e8, 0)  # Free Y-stage
            b_psh = eng.abd_body_count
            eng.load_mesh_from_data(p_verts, p_tris, 3, 3, 0, tf_p, 1e8, 0)     # Free Pusher

            for bid in (b_anc, b_stg, b_psh):
                eng.add_ground_collision_skip(bid)
                body_groups.append(e)
            eng.add_collision_exclusion(b_anc, b_stg)
            eng.add_collision_exclusion(b_anc, b_psh)
            eng.add_collision_exclusion(b_stg, b_psh)
            # Also exclude anchor & stage from colliding with the deformable body (assigned after FEM load below)
            _, _, _, angle = ep_list[e]
            slide_ax = [math.cos(angle), 0.0, math.sin(angle)]
            eng.add_prismatic_joint(b_anc, b_stg, [0.0, y_pusher0 + 0.06, 0.0], [0.0, 1.0, 0.0], -0.05, 0.05)
            eng.add_prismatic_joint(b_stg, b_psh, [0.0, y_pusher0 + 0.02, 0.0], slide_ax, -0.08, 0.08)

        n_abd_total = eng.abd_body_count
        for e in range(num_envs):
            if is_block:
                eng.load_mesh_from_data(b_verts, b_elems, 4, 3, 1, np.eye(4), 2.0e5, 0)
            else:
                eng.load_mesh_from_data(b_verts, b_elems, 3, 2, 1, np.eye(4), 5.0e4, 0)
            fem_bid = n_abd_total + e
            eng.add_collision_exclusion(3 * e, fem_bid)
            eng.add_collision_exclusion(3 * e + 1, fem_bid)
            body_groups.append(e)

        eng.native.set_body_groups(body_groups)
        t_init0 = time.perf_counter()
        eng.finalize()

        n_fem_v = b_verts.shape[0]
        n_total_v = len(eng.get_vertices())
        env_ids = np.zeros(n_total_v, dtype=np.int32)
        for e in range(num_envs):
            env_ids[e * 24:(e + 1) * 24] = e
            s_fem = 24 * num_envs + e * n_fem_v
            env_ids[s_fem:s_fem + n_fem_v] = e
        eng.set_vertex_env_ids(env_ids)
        if num_envs > 1:
            flat = []
            for e in range(num_envs):
                flat += [2.0 * e, 0.0, 0.0]
            eng.native.set_env_offsets(flat)
        init_s = time.perf_counter() - t_init0

        # Warmup 2 steps
        for s in range(2):
            for e in range(num_envs):
                delay, depth, slide, _ = ep_list[e]
                dy, ds = pusher_dy_ds(s, delay, depth, slide)
                eng.set_prismatic_target(2 * e, dy)
                eng.set_prismatic_target(2 * e + 1, ds)
            eng.step()

        mem_mb = gpu_mem_mb(0)
        iters0 = eng.native.get_total_newton_iters()
        t0 = time.perf_counter()
        for s in range(steps):
            for e in range(num_envs):
                delay, depth, slide, _ = ep_list[e]
                dy, ds = pusher_dy_ds(s, delay, depth, slide)
                eng.set_prismatic_target(2 * e, dy)
                eng.set_prismatic_target(2 * e + 1, ds)
            eng.step()
        wall_s = time.perf_counter() - t0
        total_newton = eng.native.get_total_newton_iters() - iters0
        V = np.asarray(eng.get_vertices())
        assert np.isfinite(V).all(), "Non-finite vertices!"
        env0_fem = V[24 * num_envs:24 * num_envs + n_fem_v]

    elif scene == "franka_duck":
        # Heterogeneous FR3 Franka (12 ABD bodies, 9 joints) + 270v/889tet soft Neo-Hookean duck
        urdf_path = os.path.join(repo_dir, "Assets/fr3/fr3_franka_hand_uipc.urdf")
        duck_npz = np.load(os.path.join(repo_dir, "Assets/duck/duck_tet_uipc.npz"))
        dverts, dcells = duck_npz["verts"].astype(np.float64), duck_npz["cells"].astype(np.int32)
        traj = np.load(os.path.join(repo_dir, "Assets/trajectories/franka_ik_traj.npz"))
        q = traj["q"].astype(np.float64)
        franka_base = traj["franka_base"].astype(np.float64)
        duck_pos = traj["duck_pos"].astype(np.float64)
        tbl_pos = traj["table_pos"].astype(np.float64)
        tbl_half = traj["table_half"].astype(np.float64)
        table_top = float(tbl_pos[2] + tbl_half[2])
        duck_place = duck_pos.copy()
        duck_place[2] = table_top + 0.0024 - float(dverts[:, 2].min())

        cfg = Config(
            dt=dt, gravity=(0.0, 0.0, -9.8), ground_normal=(0.0, 0.0, 1.0), ground_offset=table_top,
            poisson_rate=0.45, friction_rate=0.5, gd_friction_rate=0.5, relative_dhat=1e-3,
            newton_tol=2e-2, newton_iter_cap=64, pcg_tol=1e-4,
            revolute_driving_strength_ratio=100.0, prismatic_strength_ratio=2000.0,
            preconditioner_type=precond, multienv_mode=mode, per_env_exit=per_env_exit,
            assets_dir=assets_dir,
        )
        cfg._cfg.absolute_dhat = 1.9e-3
        cfg._cfg.collision_detection_buff_scale = 1.5
        cfg._cfg.linear_system_buff_scale = 1.5
        cfg._cfg.triplet_internal_margin = 8.0
        eng = Engine(cfg)
        eng.set_log_level(0)

        anames = [f"fr3_joint{i+1}" for i in range(7)]
        init_angles = {anames[i]: float(q[0, i]) for i in range(7)}
        init_angles["fr3_finger_joint1"] = 0.04
        init_angles["fr3_finger_joint2"] = 0.04

        body_groups = []
        links_per_env = None
        for e in range(num_envs):
            b0 = eng.abd_body_count
            tf_arm = np.eye(4); tf_arm[:3, 3] = franka_base
            eng.native.load_urdf(urdf_path, tf_arm, True, False, 1e7, init_angles)
            b1 = eng.abd_body_count
            links_per_env = b1 - b0
            for bid in range(b0, b1):
                eng.add_ground_collision_skip(bid)
                body_groups.append(e)
        for e in range(num_envs):
            tf_d = np.eye(4); tf_d[:3, 3] = duck_place
            eng.load_mesh_from_data(dverts, dcells, 4, 3, 1, tf_d, 3.0e5, 0)
            body_groups.append(e)

        eng.native.set_body_groups(body_groups)
        t_init0 = time.perf_counter()
        eng.finalize()

        n_total_v = len(eng.get_vertices())
        n_fem_v = dverts.shape[0]
        n_abd_v_per_env = (n_total_v - num_envs * n_fem_v) // num_envs
        env_ids = np.zeros(n_total_v, dtype=np.int32)
        for e in range(num_envs):
            env_ids[e * n_abd_v_per_env:(e + 1) * n_abd_v_per_env] = e
            s_fem = num_envs * n_abd_v_per_env + e * n_fem_v
            env_ids[s_fem:s_fem + n_fem_v] = e
        eng.set_vertex_env_ids(env_ids)
        if num_envs > 1:
            flat = []
            for e in range(num_envs):
                flat += [2.5 * e, 0.0, 0.0]
            eng.native.set_env_offsets(flat)
        init_s = time.perf_counter() - t_init0

        delays = [0 if (e % 16 == 15) else int(env_rng_u01(e, 0) * 31) for e in range(num_envs)]
        f_start = 180  # right before descend + finger close on duck!
        for s in range(2):
            for e in range(num_envs):
                fi = min(max(f_start + s - delays[e], 0), q.shape[0] - 1)
                for j in range(7):
                    eng.set_revolute_target(7 * e + j, float(q[fi, j]))
                eng.set_prismatic_target(2 * e, float(q[fi, 7]))
                eng.set_prismatic_target(2 * e + 1, float(q[fi, 8]))
            eng.step()

        mem_mb = gpu_mem_mb(0)
        iters0 = eng.native.get_total_newton_iters()
        t0 = time.perf_counter()
        for s in range(steps):
            for e in range(num_envs):
                fi = min(max(f_start + s - delays[e], 0), q.shape[0] - 1)
                for j in range(7):
                    eng.set_revolute_target(7 * e + j, float(q[fi, j]))
                eng.set_prismatic_target(2 * e, float(q[fi, 7]))
                eng.set_prismatic_target(2 * e + 1, float(q[fi, 8]))
            eng.step()
        wall_s = time.perf_counter() - t0
        total_newton = eng.native.get_total_newton_iters() - iters0
        V = np.asarray(eng.get_vertices())
        assert np.isfinite(V).all(), "Non-finite vertices!"
        env0_fem = V[num_envs * n_abd_v_per_env:num_envs * n_abd_v_per_env + n_fem_v]
    else:
        raise ValueError(f"Unknown scene: {scene}")

    env_steps_per_s = (num_envs * steps) / wall_s
    res = {
        "scene": scene,
        "mode": mode,
        "per_env_exit": per_env_exit,
        "precond": precond,
        "num_envs": num_envs,
        "steps": steps,
        "init_s": round(init_s, 3),
        "wall_s": round(wall_s, 4),
        "mean_newton_per_step": round(total_newton / float(steps), 2),
        "ms_per_batch_step": round(1000.0 * wall_s / steps, 3),
        "env_steps_per_s": round(env_steps_per_s, 2),
        "gpu_mem_mb": mem_mb,
        "env0_centroid": [round(float(x), 6) for x in env0_fem.mean(axis=0)],
    }
    print("BENCH_JSON:" + json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/mnt/lhx/agy_bench_v09/repos/v091_perf")
    ap.add_argument("--build", default="build_sm90")
    ap.add_argument("--scene", required=True, choices=["block_comp", "cloth_comp", "franka_duck"])
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--mode", default="merged", choices=["merged", "isolated", "strict"])
    ap.add_argument("--per-env-exit", type=int, default=0)
    ap.add_argument("--precond", type=int, default=1)
    args = ap.parse_args()
    run_single_case(
        args.repo, args.build, args.scene, args.num_envs, args.steps,
        args.mode, bool(args.per_env_exit), args.precond
    )
