#!/usr/bin/env python3
"""H20 Scaling Benchmark Suite for Native B-IPC BatchedEngine (B = 1 .. 4096, lockstep vs refill)."""

import argparse
import json
import os
import subprocess
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np


def gpu_mem_mb(gpu_idx: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def prepare_isolated_assets_dir(repo_dir: str, gpu_idx: int) -> str:
    import glob
    src_assets = os.path.join(repo_dir, "Assets")
    iso_dir = f"/tmp/bipc_assets_gpu{gpu_idx}"
    os.makedirs(os.path.join(iso_dir, "sorted_mesh"), exist_ok=True)
    for p in glob.glob(os.path.join(iso_dir, "sorted_mesh", "tmp_mesh_*")):
        try:
            os.remove(p)
        except OSError:
            pass
    for entry in os.listdir(src_assets):
        if entry == "sorted_mesh":
            continue
        dst = os.path.join(iso_dir, entry)
        if not os.path.exists(dst):
            os.symlink(os.path.join(src_assets, entry), dst)
    return iso_dir + "/"


def run_case(repo_dir: str, build_subdir: str, scene: str, num_envs: int,
             steps: int, schedule: str, gpu: int):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from verify_batched_bipc import setup_paths, build_template_and_controls
    setup_paths(repo_dir, build_subdir)
    iso_assets = prepare_isolated_assets_dir(repo_dir, gpu)
    from stiff_physics import BatchedEngine

    t_init0 = time.perf_counter()
    tmpl, ctrl_full, axes = build_template_and_controls(
        repo_dir, scene, num_envs, steps + 2, cuda_device=gpu, friction_anchor=False,
        assets_dir_override=iso_assets,
    )
    beng = BatchedEngine(tmpl, num_envs=num_envs, schedule=schedule, cuda_device=gpu)
    if axes is not None:
        beng.set_prismatic_joint_axes(1, axes)
    init_s = time.perf_counter() - t_init0

    # 2-step warmup (populates steady-state contact caps before timed 90-step window)
    beng.set_window_controls(ctrl_full[:2])
    beng.step_window(2, schedule)

    # Timed 90-step window
    beng.set_window_controls(ctrl_full[2:2 + steps])
    t0 = time.perf_counter()
    beng.step_window(steps, schedule)
    wall_s = time.perf_counter() - t0

    st = beng.last_stats
    min_dists = beng.compute_min_distance()
    min_d_mm = 1000.0 * float(np.min(min_dists))
    n_smi_mb = gpu_mem_mb(gpu)
    alloc_mb = st.vram_bytes / (1024.0 * 1024.0)

    assert min_d_mm > 0.0, f"C2 violation in {scene} B={num_envs} {schedule}: min_d={min_d_mm} mm"
    assert st.quarantined_envs == 0, f"Unexpected quarantine in {scene} B={num_envs}"

    row = {
        "engine": "BatchedEngine",
        "scene": scene,
        "schedule": schedule,
        "num_envs": num_envs,
        "steps": steps,
        "init_s": round(init_s, 3),
        "wall_s": round(wall_s, 4),
        "kernel_wall_ms": round(st.wall_ms, 3),
        "env_steps_per_s": round((num_envs * steps) / wall_s, 2),
        "kernel_env_steps_per_s": round(st.env_steps_per_sec, 2),
        "mean_newton_per_env_step": round(st.mean_newton_per_env_step, 3),
        "tail_inflation_rho": round(st.tail_inflation_rho, 4),
        "total_newton_rounds": int(st.total_newton_rounds),
        "total_pcg_iters": int(st.total_pcg_iters),
        "overflow_rollbacks": int(st.overflow_rollbacks),
        "dcd_cap": int(st.dcd_cap_per_env),
        "ccd_cap": int(st.ccd_cap_per_env),
        "lr_cap": int(st.lr_cap_per_env),
        "vram_alloc_mb": round(alloc_mb, 2),
        "vram_per_env_mb": round(alloc_mb / num_envs, 4),
        "nvidia_smi_mb": n_smi_mb,
        "min_dist_mm": round(min_d_mm, 5),
    }
    print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--build", default="build_sm90")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--out", default="")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--scene", default="block_comp")
    ap.add_argument("--scenes", default="block_comp,cloth_comp,franka_duck")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--schedule", default="refill")
    args = ap.parse_args()

    if args.single:
        run_case(args.repo, args.build, args.scene, args.num_envs, args.steps, args.schedule, args.gpu)
        return

    wanted = [s.strip() for s in args.scenes.split(",") if s.strip()]
    all_batches = [1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    sweep = [(s, all_batches) for s in wanted]

    for scene, batch_sizes in sweep:
        for B in batch_sizes:
            for sched in ("lockstep", "refill"):
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--single",
                    "--repo", args.repo,
                    "--build", args.build,
                    "--gpu", str(args.gpu),
                    "--steps", str(args.steps),
                    "--scene", scene,
                    "--num-envs", str(B),
                    "--schedule", sched,
                ]
                run_cwd = f"/tmp/bipc_cwd_gpu{args.gpu}"
                os.makedirs(run_cwd, exist_ok=True)
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=run_cwd)
                if proc.returncode != 0:
                    print(f"[ERROR] {scene} B={B} {sched} failed:\n{proc.stderr}", file=sys.stderr, flush=True)
                    sys.exit(proc.returncode)
                line = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")][-1]
                print(line, flush=True)
                if args.out:
                    with open(args.out, "a", encoding="utf-8") as f:
                        f.write(line + "\n")


if __name__ == "__main__":
    main()
