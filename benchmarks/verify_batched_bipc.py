#!/usr/bin/env python3
"""Strict C1 / C2 / C3 Verification Gate Suite for Native B-IPC BatchedEngine."""

import math
import os
import sys
import numpy as np


def setup_paths(repo_dir: str, build_subdir: str = "build_sm90"):
    import glob
    for p in glob.glob(os.path.join(repo_dir, "Assets/sorted_mesh/tmp_mesh_*")) + glob.glob("./sorted_mesh/tmp_mesh_*"):
        try:
            os.remove(p)
        except OSError:
            pass
    sys.path.insert(0, os.path.join(repo_dir, build_subdir))
    sys.path.insert(0, repo_dir)
    os.environ["STIFFGIPC_NATIVE_DIR"] = os.path.join(repo_dir, build_subdir)


def build_template_and_controls(repo_dir: str, scene: str, num_envs: int, steps: int,
                                cuda_device: int = 0, friction_anchor: bool = False,
                                assets_dir_override: str = ""):
    from bench_bipc_suite import (
        build_tet_grid,
        build_cloth_grid,
        build_box_surface,
        env_params,
        pusher_dy_ds,
        env_rng_u01,
    )
    from stiff_physics import Engine, Config

    assets_dir = assets_dir_override if assets_dir_override else (os.path.join(repo_dir, "Assets") + "/")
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
                prismatic_strength_ratio=2000.0, friction_anchor=friction_anchor,
                cuda_device=cuda_device, assets_dir=assets_dir,
            )
        else:
            b_verts, b_elems = build_cloth_grid(31, 31, (0.24, 0.24), 0.0025)
            p_verts, p_tris = build_box_surface((0.04, 0.010, 0.04))
            y_pusher0 = 0.0025 + 0.010 + 0.004
            ep_list = [env_params(e, max_depth=0.0035, min_depth=0.0028) for e in range(num_envs)]
            cfg = Config(
                dt=dt, cloth_density=400.0, cloth_young_modulus=5.0e4, cloth_Thickness=0.0015,
                bend_stiffness=1.0e-3, friction_rate=0.5, gd_friction_rate=0.5,
                relative_dhat=1e-3, ground_offset=0.0, newton_tol=1e-2, newton_iter_cap=128,
                pcg_tol=1e-4, prismatic_strength_ratio=2000.0, friction_anchor=friction_anchor,
                cuda_device=cuda_device, assets_dir=assets_dir,
            )

        cfg._cfg.absolute_dhat = 2e-3
        tmpl = Engine(cfg)
        tmpl.set_log_level(0)

        anchor_v, anchor_f = build_box_surface((0.005, 0.005, 0.005))
        tf_a = np.eye(4); tf_a[:3, 3] = [0.0, y_pusher0 + 0.08, 0.0]
        tf_s = np.eye(4); tf_s[:3, 3] = [0.0, y_pusher0 + 0.04, 0.0]
        tf_p = np.eye(4); tf_p[:3, 3] = [0.0, y_pusher0, 0.0]

        tmpl.load_mesh_from_data(anchor_v, anchor_f, 3, 3, 0, tf_a, 1e8, 1)  # 0: Fixed anchor
        tmpl.load_mesh_from_data(anchor_v, anchor_f, 3, 3, 0, tf_s, 1e8, 0)  # 1: Free Y-stage
        tmpl.load_mesh_from_data(p_verts, p_tris, 3, 3, 0, tf_p, 1e8, 0)     # 2: Free Pusher

        for bid in (0, 1, 2):
            tmpl.add_ground_collision_skip(bid)
        tmpl.add_collision_exclusion(0, 1)
        tmpl.add_collision_exclusion(0, 2)
        tmpl.add_collision_exclusion(1, 2)

        _, _, _, angle0 = ep_list[0]
        slide_ax0 = [math.cos(angle0), 0.0, math.sin(angle0)]
        tmpl.add_prismatic_joint(0, 1, [0.0, y_pusher0 + 0.06, 0.0], [0.0, 1.0, 0.0], -0.05, 0.05)
        tmpl.add_prismatic_joint(1, 2, [0.0, y_pusher0 + 0.02, 0.0], slide_ax0, -0.08, 0.08)

        if is_block:
            tmpl.load_mesh_from_data(b_verts, b_elems, 4, 3, 1, np.eye(4), 2.0e5, 0)
        else:
            tmpl.load_mesh_from_data(b_verts, b_elems, 3, 2, 1, np.eye(4), 5.0e4, 0)
        tmpl.add_collision_exclusion(0, 3)
        tmpl.add_collision_exclusion(1, 3)
        tmpl.finalize()

        axes_Bx3 = np.zeros((num_envs, 3), dtype=np.float64)
        ctrl_KxBxD = np.zeros((steps, num_envs, 2), dtype=np.float64)
        for e in range(num_envs):
            delay, depth, slide, angle = ep_list[e]
            axes_Bx3[e] = [math.cos(angle), 0.0, math.sin(angle)]
            for s in range(steps):
                dy, ds = pusher_dy_ds(s, delay, depth, slide)
                ctrl_KxBxD[s, e, 0] = dy
                ctrl_KxBxD[s, e, 1] = ds
        return tmpl, ctrl_KxBxD, axes_Bx3

    elif scene == "franka_duck":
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
            friction_anchor=friction_anchor, cuda_device=cuda_device, assets_dir=assets_dir,
        )
        cfg._cfg.absolute_dhat = 1.9e-3
        tmpl = Engine(cfg)
        tmpl.set_log_level(0)

        anames = [f"fr3_joint{i+1}" for i in range(7)]
        init_angles = {anames[i]: float(q[0, i]) for i in range(7)}
        init_angles["fr3_finger_joint1"] = 0.04
        init_angles["fr3_finger_joint2"] = 0.04

        tf_arm = np.eye(4); tf_arm[:3, 3] = franka_base
        tmpl.native.load_urdf(urdf_path, tf_arm, True, False, 1e7, init_angles)
        for bid in range(tmpl.abd_body_count):
            tmpl.add_ground_collision_skip(bid)

        tf_d = np.eye(4); tf_d[:3, 3] = duck_place
        tmpl.load_mesh_from_data(dverts, dcells, 4, 3, 1, tf_d, 3.0e5, 0)
        tmpl.finalize()

        delays = [0 if (e % 16 == 15) else int(env_rng_u01(e, 0) * 31) for e in range(num_envs)]
        f_start = 180
        ctrl_KxBxD = np.zeros((steps, num_envs, 9), dtype=np.float64)
        for e in range(num_envs):
            for s in range(steps):
                fi = min(max(f_start + s - delays[e], 0), q.shape[0] - 1)
                ctrl_KxBxD[s, e, :9] = q[fi, :9]
        return tmpl, ctrl_KxBxD, None
    else:
        raise ValueError(scene)


def run_c3_one_scene(repo_dir: str, scene: str, gpu: int):
    setup_paths(repo_dir, "build_sm90")
    from stiff_physics import BatchedEngine
    steps = 45
    tmpl_b, ctrl, axes = build_template_and_controls(
        repo_dir, scene, 1, steps, cuda_device=gpu, friction_anchor=False
    )
    beng = BatchedEngine(tmpl_b, num_envs=1, schedule="lockstep", cuda_device=gpu)
    if axes is not None:
        beng.set_prismatic_joint_axes(1, axes)
    beng.set_window_controls(ctrl)
    beng.step_window(steps, "lockstep")
    vb = beng.get_env_vertices(0)
    min_d = float(beng.compute_min_distance()[0])

    # Reference single-env Engine(N=1) in clean process state
    setup_paths(repo_dir, "build_sm90")
    eng1, ctrl1, _ = build_template_and_controls(
        repo_dir, scene, 1, steps, cuda_device=gpu, friction_anchor=False
    )
    n_rev = eng1.native.get_num_revolute_joints()
    n_pris = eng1.native.get_num_prismatic_joints()
    for s in range(steps):
        for j in range(n_rev):
            eng1.set_revolute_target(j, float(ctrl1[s, 0, j]))
        for j in range(n_pris):
            eng1.set_prismatic_target(j, float(ctrl1[s, 0, n_rev + j]))
        eng1.step()
    v1 = np.asarray(eng1.get_vertices())

    diff = np.linalg.norm(vb - v1, axis=1)
    rms_mm = 1000.0 * float(np.sqrt(np.mean(diff ** 2)))
    max_mm = 1000.0 * float(np.max(diff))
    print(
        f"  [C3] {scene:12s}: max_diff={max_mm:.4f} mm, rms_diff={rms_mm:.4f} mm, "
        f"min_dist={min_d*1000.0:.4f} mm, batched_newton/step={beng.last_stats.mean_newton_per_env_step:.2f}, "
        f"pcg_iters={beng.last_stats.total_pcg_iters}"
    )
    assert np.isfinite(vb).all(), f"{scene}: non-finite vertices"
    assert min_d > 0.0, f"{scene}: C2 penetration detected (min_d={min_d})"
    assert max_mm < 1.5, f"{scene}: C3 trajectory deviation too large ({max_mm} mm)"


def test_c3_single_world_equivalence(repo_dir: str, gpu: int):
    import subprocess
    print("=== [C3] Single-World Physics Equivalence vs Engine(N=1) ===")
    for scene in ("block_comp", "cloth_comp", "franka_duck"):
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--repo", repo_dir,
                "--gpu", str(gpu),
                "--c3-scene", scene,
            ],
            capture_output=True,
            text=True,
        )
        for ln in proc.stdout.splitlines():
            if "[C3]" in ln:
                print(ln, flush=True)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"C3 failed on {scene}")


def test_c1_batch_invariance_and_poison_quarantine(repo_dir: str, gpu: int):
    from stiff_physics import BatchedEngine
    print("=== [C1] Strict Batch Invariance (B=1..4096, lockstep vs refill) & NaN Quarantine ===")

    steps = 30
    ref_v0 = None
    ref_v8 = None

    for B in (1, 8, 64, 512, 4096):
        tmpl, ctrl, axes = build_template_and_controls(repo_dir, "block_comp", B, steps, cuda_device=gpu)
        for sched in ("lockstep", "refill"):
            beng = BatchedEngine(tmpl, num_envs=B, schedule=sched, cuda_device=gpu)
            beng.set_prismatic_joint_axes(1, axes)
            beng.set_window_controls(ctrl)
            beng.step_window(steps, sched)
            v0 = beng.get_env_vertices(0)
            if ref_v0 is None:
                ref_v0 = v0.copy()
            d0 = float(np.max(np.abs(v0 - ref_v0)))
            d8 = 0.0
            if B >= 8:
                v_all = beng.get_vertices_batch()[:8]
                if ref_v8 is None:
                    ref_v8 = v_all.copy()
                d8 = float(np.max(np.abs(v_all - ref_v8)))
            print(
                f"  [C1 block_comp] B={B:4d} {sched:8s}: env0_max_diff={d0:.3e} m, "
                f"env0..7_max_diff={d8:.3e} m, rho={beng.last_stats.tail_inflation_rho:.3f}, "
                f"sps={beng.last_stats.env_steps_per_sec:.1f}",
                flush=True,
            )
            assert d0 == 0.0, f"C1 env0 invariance violated at B={B} {sched}: {d0}"
            if B >= 8:
                assert d8 == 0.0, f"C1 env0..7 invariance violated at B={B} {sched}: {d8}"

    for scene in ("cloth_comp", "franka_duck"):
        s_ref = None
        for B in (1, 16, 128):
            tmpl, ctrl, axes = build_template_and_controls(repo_dir, scene, B, 25, cuda_device=gpu)
            for sched in ("lockstep", "refill"):
                beng = BatchedEngine(tmpl, num_envs=B, schedule=sched, cuda_device=gpu)
                if axes is not None:
                    beng.set_prismatic_joint_axes(1, axes)
                beng.set_window_controls(ctrl)
                beng.step_window(25, sched)
                v0 = beng.get_env_vertices(0)
                if s_ref is None:
                    s_ref = v0.copy()
                d0 = float(np.max(np.abs(v0 - s_ref)))
                print(f"  [C1 {scene:11s}] B={B:4d} {sched:8s}: env0_max_diff={d0:.3e} m", flush=True)
                assert d0 == 0.0, f"C1 {scene} violated at B={B} {sched}: {d0}"

    # Neighbor NaN Poison Quarantine Test
    B = 16
    tmpl, ctrl, axes = build_template_and_controls(repo_dir, "block_comp", B, steps, cuda_device=gpu)
    beng_clean = BatchedEngine(tmpl, num_envs=B, schedule="refill", cuda_device=gpu)
    beng_clean.set_prismatic_joint_axes(1, axes)
    beng_clean.set_window_controls(ctrl)
    beng_clean.step_window(steps, "refill")
    v_clean = beng_clean.get_vertices_batch()

    beng_poison = BatchedEngine(tmpl, num_envs=B, schedule="refill", cuda_device=gpu)
    beng_poison.set_prismatic_joint_axes(1, axes)
    bad_v = beng_poison.get_env_vertices(1)
    bad_v[-1, 0] = float("nan")
    beng_poison.set_env_vertices(1, bad_v)
    beng_poison.set_window_controls(ctrl)
    beng_poison.step_window(steps, "refill")
    v_poison = beng_poison.get_vertices_batch()
    status = beng_poison.get_env_status()

    healthy_mask = [e for e in range(B) if e != 1]
    poison_diff = float(np.max(np.abs(v_poison[healthy_mask] - v_clean[healthy_mask])))
    print(
        f"  [C1 NaN Quarantine] status[1]={status[1]}, quarantined={beng_poison.last_stats.quarantined_envs}, "
        f"healthy_neighbors_max_diff={poison_diff:.3e} m"
    )
    assert status[1] == 3 and beng_poison.last_stats.quarantined_envs == 1
    assert all(status[e] == 1 for e in healthy_mask)
    assert poison_diff == 0.0, f"Neighbor NaN poison leaked! diff={poison_diff}"


def test_c2_overflow_rollback_and_zero_penetration(repo_dir: str, gpu: int):
    from stiff_physics import BatchedEngine
    print("=== [C2] Contact Buffer Overflow Step-Start Rollback & Zero-Penetration Audit ===")

    B = 32
    steps = 45
    tmpl, ctrl, axes = build_template_and_controls(repo_dir, "block_comp", B, steps, cuda_device=gpu)

    beng_large = BatchedEngine(
        tmpl, num_envs=B, schedule="refill",
        initial_dcd_cap=1024, initial_ccd_cap=2048, initial_lr_cap=3072,
        cuda_device=gpu,
    )
    beng_large.set_prismatic_joint_axes(1, axes)
    beng_large.set_window_controls(ctrl)
    beng_large.step_window(steps, "refill")
    v_large = beng_large.get_vertices_batch()

    beng_tiny = BatchedEngine(
        tmpl, num_envs=B, schedule="refill",
        initial_dcd_cap=8, initial_ccd_cap=8, initial_lr_cap=16,
        cuda_device=gpu,
    )
    beng_tiny.set_prismatic_joint_axes(1, axes)
    beng_tiny.set_window_controls(ctrl)
    beng_tiny.step_window(steps, "refill")
    v_tiny = beng_tiny.get_vertices_batch()
    st = beng_tiny.last_stats
    min_dists = beng_tiny.compute_min_distance()

    rb_diff = float(np.max(np.abs(v_tiny - v_large)))
    print(
        f"  [C2 Overflow Replay] rollbacks={st.overflow_rollbacks}, "
        f"grown_caps=(dcd={st.dcd_cap_per_env}, ccd={st.ccd_cap_per_env}, lr={st.lr_cap_per_env}), "
        f"replay_max_diff={rb_diff:.3e} m, min_dist_across_B={np.min(min_dists)*1000.0:.4f} mm"
    )
    assert st.overflow_rollbacks > 0, "Expected tiny caps to trigger overflow rollbacks!"
    assert rb_diff == 0.0, f"Overflow rollback replay differed from large-cap run: {rb_diff}"
    assert float(np.min(min_dists)) > 0.0, f"Penetration detected: {np.min(min_dists)}"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--build", default="build_sm90")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--c3-scene", default="")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if args.c3_scene:
        run_c3_one_scene(args.repo, args.c3_scene, args.gpu)
        sys.exit(0)
    setup_paths(args.repo, args.build)

    test_c3_single_world_equivalence(args.repo, args.gpu)
    test_c1_batch_invariance_and_poison_quarantine(args.repo, args.gpu)
    test_c2_overflow_rollback_and_zero_penetration(args.repo, args.gpu)
    print("\nALL C1 / C2 / C3 B-IPC GATES PASSED!")
