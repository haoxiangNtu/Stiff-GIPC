#!/usr/bin/env python3
"""Verify IsaacLab-compatible BatchedArticulationView & BatchedSoftBodyView on GPU."""

import argparse
import os
import sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    for p in (os.path.join(args.repo, "benchmarks"), os.path.join(args.repo, "build_sm90"), args.repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["STIFFGIPC_NATIVE_DIR"] = os.path.join(args.repo, "build_sm90")

    import torch
    from stiff_physics import BatchedEngine, BatchedArticulationView, BatchedSoftBodyView
    from verify_batched_bipc import build_template_and_controls

    B = 32
    tmpl, ctrl, _ = build_template_and_controls(args.repo, "franka_duck", B, 15, cuda_device=args.gpu)
    beng = BatchedEngine(
        tmpl,
        num_envs=B,
        schedule="lockstep",
        cuda_device=args.gpu,
        use_cuda_graph=True,
        use_fp32_pcg=True,
        auto_sync_rl_views=True,
    )

    origins = torch.stack(
        [
            (torch.arange(B, device=f"cuda:{args.gpu}", dtype=torch.float32) % 8) * 2.0,
            (torch.arange(B, device=f"cuda:{args.gpu}", dtype=torch.float32) // 8) * 2.0,
            torch.zeros(B, device=f"cuda:{args.gpu}", dtype=torch.float32),
        ],
        dim=-1,
    )

    art_view = BatchedArticulationView(
        beng,
        root_body_id=0,
        env_origins=origins,
        is_fixed_base=True,
    )
    soft_view = BatchedSoftBodyView(
        beng,
        env_origins=origins,
    )

    assert art_view.count == B and art_view.joint_dof_count == 9
    assert soft_view.count == B and soft_view.max_sim_vertices_per_body == beng.num_fem_vertices

    # Test selective joint reset & soft-body reset through IsaacLab view methods
    sub_ids = torch.tensor([0, 7, 15, 23], dtype=torch.long, device=f"cuda:{args.gpu}")
    q_sub = torch.as_tensor(ctrl[5, :4], dtype=torch.float32, device=f"cuda:{args.gpu}")
    qd_sub = torch.full((4, 9), 0.15, dtype=torch.float32, device=f"cuda:{args.gpu}")
    art_view.set_joint_positions(q_sub, indices=sub_ids)
    art_view.set_joint_velocities(qd_sub, indices=sub_ids)

    q_read = art_view.get_joint_positions()[sub_ids]
    qd_read = art_view.get_joint_velocities()[sub_ids]
    assert float(torch.max(torch.abs(q_read - q_sub)).item()) < 1e-5
    assert float(torch.max(torch.abs(qd_read - qd_sub)).item()) < 1e-5

    nodal_pos0 = soft_view.get_sim_nodal_positions()[sub_ids].clone()
    nodal_pos_shifted = nodal_pos0.clone()
    nodal_pos_shifted[..., 2] += 0.015
    soft_view.set_sim_nodal_positions(nodal_pos_shifted, indices=sub_ids)
    nodal_read = soft_view.get_sim_nodal_positions()[sub_ids]
    assert float(torch.max(torch.abs(nodal_read - nodal_pos_shifted)).item()) < 1e-5

    # Step 10 frames via IsaacLab set_joint_position_targets + physical PD gains
    art_view.set_joint_stiffnesses(np.array([240, 240, 200, 200, 120, 100, 80, 400, 400], dtype=np.float32))
    art_view.set_joint_dampings(np.array([18, 18, 15, 15, 8, 6, 5, 25, 25], dtype=np.float32))
    art_view.set_joint_armatures(np.full(9, 0.04, dtype=np.float32))

    ctrl_t = torch.as_tensor(ctrl, dtype=torch.float32, device=f"cuda:{args.gpu}")
    for s in range(10):
        art_view.set_joint_position_targets(ctrl_t[s])
        beng.step()

    lt = art_view.get_link_transforms()
    lv = art_view.get_link_velocities()
    sp = soft_view.get_sim_nodal_positions()
    sv = soft_view.get_sim_nodal_velocities()
    assert torch.isfinite(lt).all() and torch.isfinite(lv).all()
    assert torch.isfinite(sp).all() and torch.isfinite(sv).all()
    min_d = float(np.min(beng.compute_min_distance()))
    assert min_d > 0.0 and beng.last_stats.quarantined_envs == 0
    print(
        f"[IsaacLab Views PASS] B={B}, links={art_view.link_count}, dofs={art_view.joint_dof_count}, "
        f"soft_verts={soft_view.max_sim_vertices_per_body}, min_dist={min_d*1000.0:.4f} mm, "
        f"quarantined={beng.last_stats.quarantined_envs}",
        flush=True,
    )


if __name__ == "__main__":
    main()
