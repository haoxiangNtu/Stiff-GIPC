#!/usr/bin/env python3
"""Non-destructive Stiff-GIPC v0.10.0 BatchedEngine runner for G1 Soft-Box Stuffing & Double-Press.

Hooks ``stiff_physics.rl_backend`` as ``mortar_backend`` in ``sys.modules`` before running
``/mnt/lhx/softbox/full/train_arm.py`` (supports ``MODE=script``, ``MODE=train``, and ``MODE=eval``)
and prints a full C2 penetration & zero-frozen-world audit before process exit.
"""

import json
import os
import runpy
import sys


def main():
    repo_dir = os.environ.get(
        "STIFFGIPC_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    build_dir = os.path.join(repo_dir, os.environ.get("STIFFGIPC_BUILD", "build_sm90"))
    for p in (build_dir, repo_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["STIFFGIPC_NATIVE_DIR"] = build_dir

    import stiff_physics.rl_backend as rl_backend

    # Alias stiff_physics.rl_backend as mortar_backend so softbox_env.py, rpl_mortar.py,
    # sb_task.py, and train_arm.py run 100% unmodified on Stiff-GIPC v0.10.0 BatchedEngine!
    sys.modules["mortar_backend"] = rl_backend

    import holosoma.simulator.mujoco.mujoco as sim_module

    created_sims = []
    orig_load = sim_module.MuJoCo.load_assets

    def _wrapped_load_assets(self):
        orig_load(self)
        created_sims.append(self)

    sim_module.MuJoCo.load_assets = _wrapped_load_assets

    def _emit_final_audit():
        for sim in created_sims:
            core = getattr(getattr(sim, "backend", None), "core", None)
            if core is not None:
                audit = core.summary(audit_min_dist=True)
                print("[stiffgipc-softbox] FINAL_AUDIT " + json.dumps(audit), flush=True)

    # train_arm.py terminates with os._exit(0); intercept to guarantee final C2 audit is flushed!
    real_os_exit = os._exit

    def _audited_os_exit(code=0):
        try:
            _emit_final_audit()
        except Exception as exc:
            print(f"[stiffgipc-softbox] audit warning: {exc!r}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        real_os_exit(code)

    os._exit = _audited_os_exit

    train_arm_path = os.environ.get("SOFTBOX_TRAIN_ARM", "/mnt/lhx/softbox/full/train_arm.py")
    print(f"[stiffgipc-softbox] Launching {train_arm_path} with StiffGipcHoloBackend (BatchedEngine v0.10.0)", flush=True)
    try:
        runpy.run_path(train_arm_path, run_name="__main__")
    finally:
        _emit_final_audit()


if __name__ == "__main__":
    main()
