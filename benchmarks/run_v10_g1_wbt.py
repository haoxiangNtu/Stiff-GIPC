#!/usr/bin/env python3
"""Non-destructive Stiff-GIPC v0.10.0 BatchedEngine runner & scorer for G1 29-DOF Whole-Body Motion Tracking.

Modes (set via ``WBT_MODE=train|eval|score``):
- ``WBT_MODE=train``: Runs ``holosoma.train_agent.main()`` (e.g. ``exp:g1-29dof-wbt`` or
  ``exp:g1-29dof-wbt-fast-sac`` or ``exp:g1-29dof-wbt-fast-sac-w-object``) directly inside
  ``Stiff-GIPC v0.10.0 BatchedEngine``.
- ``WBT_MODE=eval``:  Runs ``/root/loco/scripts/rec_agent.py`` deterministic tracking rollout
  inside ``Stiff-GIPC v0.10.0 BatchedEngine`` and computes quantitative tracking errors + C2 audit.
- ``WBT_MODE=score``: Computes quantitative tracking metrics on saved ``.npz`` rollout files.
"""

import atexit
import json
import os
import runpy
import sys
import numpy as np


def score_wbt_recording(npz_path: str) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    reset = d["reset"]  # [T, K]
    T, K = reset.shape
    dt = float(meta.get("dt", 0.02))

    # First reset step per env (or T if survived full rollout)
    first_reset = np.where(reset.any(axis=0), reset.argmax(axis=0), T)
    clip_steps = min(T, int(os.environ.get("WBT_CLIP_STEPS", str(min(T, 325)))))
    completed = first_reset >= (clip_steps - 1)

    res = {
        "file": os.path.basename(npz_path),
        "num_envs": int(K),
        "rollout_steps": int(T),
        "clip_steps": int(clip_steps),
        "dt_s": dt,
        "wall_s": float(meta.get("wall_s", 0.0)),
        "control_env_steps_per_sec": round((T * K) / max(float(meta.get("wall_s", 1e-6)), 1e-6), 2),
        "completed_share": round(float(np.mean(completed)), 4),
        "mean_survival_steps": round(float(np.mean(np.minimum(first_reset, clip_steps))), 2),
        "mean_survival_time_s": round(float(np.mean(np.minimum(first_reset, clip_steps))) * dt, 3),
    }

    # Joint tracking error vs reference motion (if recorded by rec_agent)
    q_sim = d["q"]  # [T, K, 29]
    for ref_q_key in ("ref_joint_pos", "ref_dof_pos"):
        if ref_q_key in d.files and d[ref_q_key].shape == q_sim.shape:
            q_err = np.abs(q_sim - d[ref_q_key])
            valid_errs = []
            for k in range(K):
                end_t = max(1, min(int(first_reset[k]), clip_steps))
                valid_errs.append(float(np.mean(q_err[:end_t, k])))
            res["joint_pos_mae_rad"] = round(float(np.mean(valid_errs)), 4)
            res["joint_pos_rmse_rad"] = round(
                float(
                    np.sqrt(
                        np.mean(
                            [
                                float(np.mean((q_sim[: max(1, min(int(first_reset[k]), clip_steps)), k] - d[ref_q_key][: max(1, min(int(first_reset[k]), clip_steps)), k]) ** 2))
                                for k in range(K)
                            ]
                        )
                    )
                ),
                4,
            )
            break

    # Body / Anchor / Root position tracking error vs reference motion
    root_sim = d["root"]  # [T, K, 7]
    if "ref_body_pos_w" in d.files and "ref_robot_body_pos_w" in d.files:
        b_err = np.linalg.norm(d["ref_body_pos_w"] - d["ref_robot_body_pos_w"], axis=-1)  # [T, K, Nb]
        per_env_mpjpe = [
            float(np.mean(b_err[: max(1, min(int(first_reset[k]), clip_steps)), k])) for k in range(K)
        ]
        res["global_body_mpjpe_m"] = round(float(np.mean(per_env_mpjpe)), 4)
    if "ref_anchor_pos_w" in d.files and "ref_robot_anchor_pos_w" in d.files:
        a_err = np.linalg.norm(d["ref_anchor_pos_w"] - d["ref_robot_anchor_pos_w"], axis=-1)
        per_env_anc = [
            float(np.mean(a_err[: max(1, min(int(first_reset[k]), clip_steps)), k])) for k in range(K)
        ]
        res["anchor_pos_err_m"] = round(float(np.mean(per_env_anc)), 4)

    res["mean_pelvis_height_m"] = round(float(np.mean(root_sim[:, :, 2])), 4)

    if "ref_object_pos_w" in d.files and "ref_simulator_object_pos_w" in d.files:
        o_err = np.linalg.norm(d["ref_object_pos_w"] - d["ref_simulator_object_pos_w"], axis=-1)
        z_obj = d["ref_simulator_object_pos_w"][..., 2]
        if completed.any():
            res["object_pos_err_completed_m"] = round(
                float(np.mean([o_err[:clip_steps, k].mean() for k in range(K) if completed[k]])), 4
            )
            zmax = np.array([z_obj[:clip_steps, k].max() for k in range(K) if completed[k]])
            res["box_lifted_above_0.6m_share"] = round(float(np.mean(zmax > 0.6)), 4)

    return res


def main():
    mode = os.environ.get("WBT_MODE", "train")
    if mode == "score":
        for p in sys.argv[1:]:
            print("[stiffgipc-wbt] SCORE " + json.dumps(score_wbt_recording(p)), flush=True)
        return

    repo_dir = os.environ.get(
        "STIFFGIPC_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    build_dir = os.path.join(repo_dir, os.environ.get("STIFFGIPC_BUILD", "build_sm90"))
    for p in (build_dir, repo_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["STIFFGIPC_NATIVE_DIR"] = build_dir

    import stiff_physics.rl_backend as rl_backend

    sys.modules["mortar_backend"] = rl_backend
    if os.environ.get("WBT_USE_RPL_BRIDGE", "0") == "1":
        import rpl_mortar

        backend_cls = rpl_mortar.install()
    else:
        backend_cls = rl_backend.install()
    print(f"[stiffgipc-wbt] Installed {backend_cls.__name__} (mode={mode})", flush=True)

    import holosoma.simulator.mujoco.mujoco as sim_module

    created_sims = []
    orig_load = sim_module.MuJoCo.load_assets

    def _wrapped_load_assets(self):
        orig_load(self)
        created_sims.append(self)

    sim_module.MuJoCo.load_assets = _wrapped_load_assets

    emitted = {"done": False}

    def _emit_audit():
        if emitted["done"]:
            return
        emitted["done"] = True
        for sim in created_sims:
            core = getattr(getattr(sim, "backend", None), "core", None)
            if core is not None:
                print("[stiffgipc-wbt] FINAL_AUDIT " + json.dumps(core.summary(audit_min_dist=True)), flush=True)

    atexit.register(_emit_audit)

    if mode == "train":
        import holosoma.train_agent as train_agent

        try:
            train_agent.main()
        finally:
            _emit_audit()
    elif mode == "eval":
        out_npz = sys.argv[1] if len(sys.argv) > 1 else ""
        rec_script = os.environ.get("HM_SCRIPT", "/root/loco/scripts/rec_agent.py")
        try:
            runpy.run_path(rec_script, run_name="__main__")
        finally:
            _emit_audit()
            if out_npz and os.path.exists(out_npz):
                print("[stiffgipc-wbt] SCORE " + json.dumps(score_wbt_recording(out_npz)), flush=True)
    else:
        raise ValueError(f"Unknown WBT_MODE={mode!r}")


if __name__ == "__main__":
    main()
