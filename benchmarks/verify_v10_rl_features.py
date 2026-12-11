#!/usr/bin/env python3
"""Verification & Ablation Benchmark for Stiff-GIPC v0.10.0 RL Features:
1. PyTorch / DLPack GPU zero-copy persistent tensor views & pointer identity
2. Stackless GPU kinematic-tree FK & analytical joint velocity round-trip
3. Selective per-world GPU reset & C1 neighbor invariance
4. Variational implicit SI physical joint PD (kp, kd, armature)
5. 2x2 Ablation: (CUDA Graph OFF vs ON) x (FP64 PCG vs FP32 Mixed-Precision PCG)
"""

import argparse
import os
import sys
import time
import numpy as np


def setup_paths(repo_dir: str, build_subdir: str = "build_sm90"):
    bench_dir = os.path.join(repo_dir, "benchmarks")
    for p in (bench_dir, os.path.join(repo_dir, build_subdir), repo_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["STIFFGIPC_NATIVE_DIR"] = os.path.join(repo_dir, build_subdir)


def quat_geodesic_err(q1, q2):
    import torch
    q1d = q1.to(torch.float64)
    q2d = q2.to(torch.float64)
    sgn = torch.where((q1d * q2d).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    q2s = q2d * sgn
    return 2.0 * torch.atan2(torch.linalg.norm(q1d - q2s, dim=-1), torch.linalg.norm(q1d + q2s, dim=-1))


def test_dlpack_zerocopy_and_fk_roundtrip(repo_dir: str, gpu: int):
    import torch
    from stiff_physics import BatchedEngine
    from verify_batched_bipc import build_template_and_controls

    print("=== [1] DLPack Zero-Copy Views & Pointer Identity (franka_duck, B=32) ===", flush=True)
    B = 32
    steps = 20
    tmpl, ctrl, _ = build_template_and_controls(repo_dir, "franka_duck", B, steps, cuda_device=gpu)
    beng = BatchedEngine(
        tmpl,
        num_envs=B,
        schedule="lockstep",
        cuda_device=gpu,
        use_cuda_graph=True,
        use_fp32_pcg=False,
        auto_sync_rl_views=True,
    )

    v_t = beng.vertices_tensor()
    fp_t = beng.fem_positions_tensor()
    fv_t = beng.fem_velocities_tensor()
    ap_t = beng.abd_poses_tensor()
    av_t = beng.abd_velocities_tensor()
    qp_t = beng.dof_pos_tensor()
    qv_t = beng.dof_vel_tensor()
    st_t = beng.env_status_tensor()
    qr_t = beng.env_quarantined_tensor()

    nat = beng._native
    assert v_t.is_cuda and v_t.device.index == gpu
    assert v_t.data_ptr() == nat.vertices_view_ptr(), "vertices DLPack is not zero-copy!"
    assert fp_t.data_ptr() == nat.fem_positions_view_ptr(), "fem_pos DLPack is not zero-copy!"
    assert fv_t.data_ptr() == nat.fem_velocities_view_ptr(), "fem_vel DLPack is not zero-copy!"
    assert ap_t.data_ptr() == nat.abd_poses_view_ptr(), "abd_poses DLPack is not zero-copy!"
    assert av_t.data_ptr() == nat.abd_velocities_view_ptr(), "abd_vels DLPack is not zero-copy!"
    assert qp_t.data_ptr() == nat.dof_pos_view_ptr(), "dof_pos DLPack is not zero-copy!"
    assert qv_t.data_ptr() == nat.dof_vel_view_ptr(), "dof_vel DLPack is not zero-copy!"
    assert st_t.data_ptr() == nat.env_status_device_ptr(), "env_status DLPack is not zero-copy!"
    assert qr_t.data_ptr() == nat.env_quarantined_device_ptr(), "env_quarantined DLPack is not zero-copy!"

    ptr_before = (v_t.data_ptr(), fp_t.data_ptr(), ap_t.data_ptr(), qp_t.data_ptr())
    ctrl_gpu = torch.as_tensor(ctrl, dtype=torch.float32, device=f"cuda:{gpu}")
    for s in range(5):
        beng.set_drive_targets_tensor(ctrl_gpu[s])
        beng.step()
    ptr_after = (
        beng.vertices_tensor().data_ptr(),
        beng.fem_positions_tensor().data_ptr(),
        beng.abd_poses_tensor().data_ptr(),
        beng.dof_pos_tensor().data_ptr(),
    )
    assert ptr_before == ptr_after, "Persistent tensor view pointer changed across steps!"

    v_host = beng.get_vertices_batch()
    v_gpu_err = float(np.max(np.abs(v_t.cpu().numpy() - v_host.astype(np.float32))))
    quat_norm_err = float(torch.max(torch.abs(torch.linalg.norm(ap_t[..., 3:7], dim=-1) - 1.0)).item())
    print(
        f"  [PASS] Zero-copy pointers verified! v_f32_err={v_gpu_err:.3e} m, "
        f"SO(3) quat_norm_err={quat_norm_err:.3e}, status_max={int(st_t.max().item())}",
        flush=True,
    )
    assert v_gpu_err < 1e-6
    assert quat_norm_err < 1e-5
    assert int(qr_t.sum().item()) == 0
    assert int(st_t.min().item()) == 1 and int(st_t.max().item()) <= 2

    print("=== [2] Stackless GPU Kinematic-Tree FK & Analytical Joint Velocity Round-Trip ===", flush=True)
    # Note: in franka_duck, root link 0 is fixed in URDF; test both joint DOF FK+velocity and free-root articulation
    gen = torch.Generator(device=f"cuda:{gpu}")
    gen.manual_seed(20261211)
    nd = beng.num_total_drives
    assert nd == 9
    q_cmd = torch.zeros((B, nd), dtype=torch.float32, device=f"cuda:{gpu}")
    q_cmd[:, :7] = (torch.rand((B, 7), generator=gen, device=f"cuda:{gpu}") - 0.5) * 0.8
    q_cmd[:, 7:9] = 0.015 + 0.02 * torch.rand((B, 2), generator=gen, device=f"cuda:{gpu}")
    qd_cmd = (torch.rand((B, nd), generator=gen, device=f"cuda:{gpu}") - 0.5) * 1.2

    beng.set_articulation_state_tensor(dof_pos=q_cmd, dof_vel=qd_cmd)
    beng.sync_rl_views_gpu()
    q_err = float(torch.max(torch.abs(qp_t - q_cmd)).item())
    qd_err = float(torch.max(torch.abs(qv_t - qd_cmd)).item())
    print(f"  [Franka 9-DOF FK+Vel] max_dof_pos_err={q_err:.3e}, max_dof_vel_err={qd_err:.3e}", flush=True)
    assert q_err < 1e-5, f"DOF pos FK mismatch: {q_err}"
    assert qd_err < 1e-5, f"DOF vel Jacobian mismatch: {qd_err}"

    # Also test floating-base URDF articulation (fix_root=False) root pose + root twist + joint FK + velocity!
    from stiff_physics import Engine, Config
    urdf_path = os.path.join(repo_dir, "Assets/fr3/fr3_franka_hand_uipc.urdf")
    cfg_fb = Config(
        dt=1.0 / 60.0,
        gravity=(0.0, 0.0, -9.8),
        ground_normal=(0.0, 0.0, 1.0),
        ground_offset=-5.0,
        cuda_device=gpu,
        assets_dir=os.path.join(repo_dir, "Assets") + "/",
    )
    cfg_fb._cfg.absolute_dhat = 1.9e-3
    tmpl_fb = Engine(cfg_fb)
    tmpl_fb.set_log_level(0)
    tf_fb = np.eye(4)
    tf_fb[:3, 3] = [0.0, 0.0, 1.0]
    tmpl_fb.native.load_urdf(urdf_path, tf_fb, False, False, 1e7, {})
    tmpl_fb.finalize()

    beng_fb = BatchedEngine(tmpl_fb, num_envs=16, cuda_device=gpu, auto_sync_rl_views=True)
    # Set body 0 reference frame to tf_fb so abd_poses_tensor[:, 0] reports exact world frame of root
    nb_fb = beng_fb.num_abd_bodies
    ref_p = np.zeros((nb_fb, 3), dtype=np.float64)
    ref_r = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], nb_fb, axis=0)
    ref_p[0] = tf_fb[:3, 3]
    beng_fb.set_abd_reference_frames(ref_p, ref_r)

    rp_cmd = torch.zeros((16, 7), dtype=torch.float32, device=f"cuda:{gpu}")
    rp_cmd[:, 0:3] = (torch.rand((16, 3), generator=gen, device=f"cuda:{gpu}") - 0.5) * 0.5
    rp_cmd[:, 2] += 1.2
    rq = torch.randn((16, 4), generator=gen, device=f"cuda:{gpu}")
    rp_cmd[:, 3:7] = rq / torch.linalg.norm(rq, dim=-1, keepdim=True)
    rv_cmd = (torch.rand((16, 6), generator=gen, device=f"cuda:{gpu}") - 0.5) * 1.5
    q_fb = q_cmd[:16].clone()
    qd_fb = qd_cmd[:16].clone()

    beng_fb.set_articulation_state_tensor(
        root_poses=rp_cmd,
        root_velocities=rv_cmd,
        dof_pos=q_fb,
        dof_vel=qd_fb,
        root_body_id=0,
    )
    beng_fb.sync_rl_views_gpu()
    ap_fb = beng_fb.abd_poses_tensor()[:, 0]
    av_fb = beng_fb.abd_velocities_tensor()[:, 0]
    root_pos_err = float(torch.max(torch.abs(ap_fb[:, :3] - rp_cmd[:, :3])).item())
    root_rot_err = float(torch.max(quat_geodesic_err(ap_fb[:, 3:7], rp_cmd[:, 3:7])).item())
    root_vel_err = float(torch.max(torch.abs(av_fb - rv_cmd)).item())
    fb_q_err = float(torch.max(torch.abs(beng_fb.dof_pos_tensor() - q_fb)).item())
    fb_qd_err = float(torch.max(torch.abs(beng_fb.dof_vel_tensor() - qd_fb)).item())
    print(
        f"  [Floating-Base FK+Vel] root_pos_err={root_pos_err:.3e} m, root_rot_err={root_rot_err:.3e} rad, "
        f"root_vel_err={root_vel_err:.3e}, dof_pos_err={fb_q_err:.3e}, dof_vel_err={fb_qd_err:.3e}",
        flush=True,
    )
    assert root_pos_err < 1e-5
    assert root_rot_err < 1e-4
    assert root_vel_err < 1e-5
    assert fb_q_err < 1e-5
    assert fb_qd_err < 1e-4


def test_selective_reset_and_physical_pd(repo_dir: str, gpu: int):
    import torch
    from stiff_physics import BatchedEngine
    from verify_batched_bipc import build_template_and_controls

    print("=== [3] Selective Per-World GPU Reset & C1 Neighbor Isolation ===", flush=True)
    B = 16
    steps = 12
    tmpl, ctrl, axes = build_template_and_controls(repo_dir, "block_comp", B, steps, cuda_device=gpu)
    beng_a = BatchedEngine(tmpl, num_envs=B, schedule="lockstep", cuda_device=gpu)
    beng_b = BatchedEngine(tmpl, num_envs=B, schedule="lockstep", cuda_device=gpu)
    beng_a.set_prismatic_joint_axes(1, axes)
    beng_b.set_prismatic_joint_axes(1, axes)
    v_init = beng_a.get_vertices_batch().copy()

    ctrl_t = torch.as_tensor(ctrl, dtype=torch.float64, device=f"cuda:{gpu}")
    for s in range(6):
        beng_a.set_drive_targets_tensor(ctrl_t[s])
        beng_a.step()
        beng_b.set_drive_targets_tensor(ctrl_t[s])
        beng_b.step()

    reset_ids = [1, 5, 11]
    keep_ids = [e for e in range(B) if e not in reset_ids]
    beng_a.reset_envs_tensor(torch.tensor(reset_ids, dtype=torch.int32, device=f"cuda:{gpu}"))

    va_mid = beng_a.get_vertices_batch()
    vb_mid = beng_b.get_vertices_batch()
    reset_err = float(np.max(np.abs(va_mid[reset_ids] - v_init[reset_ids])))
    keep_err_mid = float(np.max(np.abs(va_mid[keep_ids] - vb_mid[keep_ids])))
    assert reset_err == 0.0, f"Selective reset did not restore exact template state: {reset_err}"
    assert keep_err_mid == 0.0, f"Selective reset mutated neighbor worlds: {keep_err_mid}"

    for s in range(6, 12):
        beng_a.set_drive_targets_tensor(ctrl_t[s])
        beng_a.step()
        beng_b.set_drive_targets_tensor(ctrl_t[s])
        beng_b.step()

    va_end = beng_a.get_vertices_batch()
    vb_end = beng_b.get_vertices_batch()
    keep_err_end = float(np.max(np.abs(va_end[keep_ids] - vb_end[keep_ids])))
    print(
        f"  [PASS] reset_err={reset_err:.3e} m, neighbor_mid_diff={keep_err_mid:.3e} m, "
        f"neighbor_post6steps_diff={keep_err_end:.3e} m",
        flush=True,
    )
    assert keep_err_end == 0.0, f"Post-reset stepping broke C1 neighbor invariance: {keep_err_end}"

    print("=== [4] Variational Implicit Physical SI Joint PD (kp, kd, armature) ===", flush=True)
    tmpl_pd, ctrl_pd, _ = build_template_and_controls(repo_dir, "franka_duck", 32, 30, cuda_device=gpu)
    beng_pd = BatchedEngine(
        tmpl_pd,
        num_envs=32,
        schedule="lockstep",
        cuda_device=gpu,
        use_cuda_graph=True,
        use_fp32_pcg=True,
        auto_sync_rl_views=True,
    )
    kp = np.array([240.0, 240.0, 200.0, 200.0, 120.0, 100.0, 80.0, 400.0, 400.0])
    kd = np.array([18.0, 18.0, 15.0, 15.0, 8.0, 6.0, 5.0, 25.0, 25.0])
    arm = np.array([0.08, 0.08, 0.06, 0.06, 0.03, 0.02, 0.015, 0.05, 0.05])
    beng_pd.set_joint_pd_params(kp, kd, arm)

    q_target = beng_pd.dof_pos_tensor().clone()
    q_target[:, :7] += 0.30
    qd_zero = torch.zeros_like(q_target)
    err_start = float(torch.mean(torch.abs(beng_pd.dof_pos_tensor()[:, :7] - q_target[:, :7])).item())
    for _ in range(30):
        beng_pd.set_pd_targets_tensor(q_target, qd_zero)
        beng_pd.step()
    err_end = float(torch.mean(torch.abs(beng_pd.dof_pos_tensor()[:, :7] - q_target[:, :7])).item())
    min_d = float(np.min(beng_pd.compute_min_distance()))
    st = beng_pd.get_env_status()
    print(
        f"  [PASS] Physical PD tracking: mean_joint_err {err_start:.4f} -> {err_end:.4f} rad, "
        f"min_dist={min_d*1000.0:.4f} mm, quarantined={int(np.sum(st == 3))}, "
        f"graph_launches={beng_pd.last_stats.pcg_graph_launches}, "
        f"spd_fallbacks={beng_pd.last_stats.pcg_spd_fallbacks}",
        flush=True,
    )
    assert int(np.sum(st == 3)) == 0
    assert min_d > 0.0
    assert err_end < err_start * 0.45


def run_ablation_matrix(repo_dir: str, gpu: int):
    import torch
    from stiff_physics import BatchedEngine
    from verify_batched_bipc import build_template_and_controls

    print("=== [5] 2x2 Ablation: (CUDA Graph OFF/ON) x (FP64/FP32 PCG) ===", flush=True)
    configs = [
        ("FP64_NoGraph", False, False),
        ("FP64_Graph", True, False),
        ("FP32_NoGraph", False, True),
        ("FP32_Graph", True, True),
    ]

    for scene, batch_sizes, steps in [
        ("block_comp", (64, 256, 1024, 4096), 25),
        ("franka_duck", (64, 256, 1024), 25),
    ]:
        print(f"\n--- Scene: {scene} ({steps} steps, refill) ---", flush=True)
        for B in batch_sizes:
            tmpl, ctrl, axes = build_template_and_controls(repo_dir, scene, B, steps, cuda_device=gpu)
            ctrl_gpu = torch.as_tensor(ctrl, dtype=torch.float32, device=f"cuda:{gpu}")
            ref_v = None
            base_sps = None

            for label, use_graph, use_fp32 in configs:
                beng = BatchedEngine(
                    tmpl,
                    num_envs=B,
                    schedule="refill",
                    cuda_device=gpu,
                    use_cuda_graph=use_graph,
                    use_fp32_pcg=use_fp32,
                    auto_sync_rl_views=True,
                )
                if axes is not None:
                    beng.set_prismatic_joint_axes(1, axes)

                # Warmup 3 steps (triggers graph capture on use_graph=True) + reset
                beng.set_window_controls_tensor(ctrl_gpu[:3])
                beng.step_window(3, "refill")
                beng.reset()
                if axes is not None:
                    beng.set_prismatic_joint_axes(1, axes)
                beng.set_window_controls_tensor(ctrl_gpu)
                torch.cuda.synchronize(gpu)

                t0 = time.perf_counter()
                beng.step_window(steps, "refill")
                torch.cuda.synchronize(gpu)
                wall = time.perf_counter() - t0
                sps = (B * steps) / wall

                st = beng.last_stats
                v_now = beng.get_vertices_batch()
                min_d = float(np.min(beng.compute_min_distance()))
                if ref_v is None:
                    ref_v = v_now
                    base_sps = sps
                diff = np.linalg.norm(v_now - ref_v, axis=-1)
                rms_mm = 1000.0 * float(np.sqrt(np.mean(diff ** 2)))
                max_mm = 1000.0 * float(np.max(diff))
                speedup = sps / base_sps

                print(
                    f"  B={B:4d} | {label:12s} | {sps:9.1f} env-steps/s ({speedup:4.2f}x) | "
                    f"rms={rms_mm:6.4f} mm, max={max_mm:6.4f} mm | min_d={min_d*1000.0:6.3f} mm | "
                    f"graphs={st.pcg_graph_launches:4d}, spd_fb={st.pcg_spd_fallbacks:2d}, "
                    f"quar={st.quarantined_envs}",
                    flush=True,
                )

                assert st.quarantined_envs == 0, f"{scene} B={B} {label}: quarantined={st.quarantined_envs}"
                assert min_d > 0.0, f"{scene} B={B} {label}: penetration min_d={min_d}"
                if not use_fp32:
                    assert max_mm == 0.0, f"CUDA Graph altered FP64 bit-exactness: max_mm={max_mm}"
                if use_graph:
                    assert st.pcg_graph_launches > 0, f"Expected CUDA Graph launches > 0 on {scene} B={B}"
                if use_fp32:
                    assert rms_mm < 1.0, f"FP32 PCG drifted too far from FP64: rms={rms_mm} mm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    setup_paths(args.repo, "build_sm90")
    test_dlpack_zerocopy_and_fk_roundtrip(args.repo, args.gpu)
    test_selective_reset_and_physical_pd(args.repo, args.gpu)
    if not args.skip_ablation:
        run_ablation_matrix(args.repo, args.gpu)
    print("\nALL v0.10.0 RL FEATURE GATES & ABLATIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
