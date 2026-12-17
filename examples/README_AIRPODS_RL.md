# Unitree G1 + 20-DOF Wuji Dexterous Hand · AirPods Pro 2 Magnetic Docking & B-IPC PPO RL

Reproducible physics demos and GPU-accelerated B-IPC (`BatchedEngine`) PPO reinforcement learning suite built on **Stiff-GIPC v0.9.8**'s Lean-4 verified variational multi-dipole permanent magnet engine (`V098MagneticDipoleSystem.lean`, `0 sorry`).

## Scene & Physics Highlights

- **Robot**: Unified 28-link / 27-revolute-DOF **Unitree G1 (7-DOF right arm)** + **20-DOF Articulated Wuji Dexterous Right Hand** (real silicone-fingertip IPC tripod friction pinch — no fake welds or teleports).
- **AirPods Pro 2 Charging Case & Earbud**: Analytically watertight smooth **rounded-pebble AirPods Pro 2 dual-well charging case** (`body_case = 28`), **physical curved open dome lid** (`body_lid = 29`, Fixed ABD), and **5.4 g AirPods Pro right earbud** (`body_bud = 30`, Free ABD).
- **Full-Hand Zero-Penetration IPC Collision**: Total `31 ABD bodies <= 40` (exact sparse tree-Schur preconditioner); all **21 hand bodies** (`right_wrist_yaw_link` + all 20 articulated links across all 5 fingers `finger1..5_link1..4`, visual-aligned `shrink=1.00` convex hulls) have full C2 zero-penetration IPC collision enabled against the case base, physical open lid, earbud, and workbench table.
- **Permanent Magnets**: Coaxial N52 NdFeB (`Br = 1.45 T`, `5.3×5.3×2.9 mm`, 2×2×2 Gauss-Legendre volume quadrature) — Right Well (`+Br`) attracts, self-centers, and locks upright; Left Well (`-Br`) physically repels and rejects the wrong earbud.

## Prerequisites

1. Build & install `stiff-physics >= 0.9.8` (CUDA GPU required):
   ```bash
   pip install -e .  # or point STIFFGIPC_NATIVE_DIR=<build_dir> PYTHONPATH=.
   ```
2. Install visualization & RL dependencies:
   ```bash
   pip install torch trimesh pyrender opencv-python pillow matplotlib
   ```
3. Point to your local Unitree G1 (`g1_29dof.urdf`) and Wuji right hand (`wuji_hand_right.urdf`) URDFs (and optional output directories):
   ```bash
   export STIFF_G1_URDF_PATH=/path/to/g1/g1_29dof.urdf
   export STIFF_WUJI_URDF_PATH=/path/to/wuji_hand/wuji_hand_right.urdf
   export PYOPENGL_PLATFORM=egl
   # Optional output overrides (defaults to ./Output/airpods_g1_wuji/*):
   export STIFF_AIRPODS_ASSET_DIR=./Output/airpods_g1_wuji/assets
   export STIFF_AIRPODS_VIDEO_DIR=./Output/airpods_g1_wuji/videos
   export STIFF_AIRPODS_RL_DIR=./Output/airpods_g1_wuji/rl_runs
   ```

## Quick Verification & Reproduction Commands

### 1. Standalone Magnetics & B-IPC Unit Gate (no URDF required)
```bash
python examples/test_magnetic_airpods_docking.py
```
Verifies finite-difference gradients/wrenches, momentum conservation, Akoun & Yonnet (1984) analytical cuboid force accuracy, dual-well attraction vs rejection, movable-movable cross-Hessian snap-together, and `B=1..512` 0-ULP determinism + GPU magnetic domain randomization.

### 2. Asset & Physics Self-Test (31 ABD Bodies + Full-Hand IPC + Preview Render)
```bash
python examples/g1_wuji_airpods_assets.py
```

### 3. Side-by-Side 1×2 Magnetic Docking Physics Demos (MP4 + Keyframes + JSON)
```bash
python examples/demo_g1_wuji_airpods_docking.py all
```
Generates:
- `01_g1_wuji_magnets_on_vs_off_1x2.mp4`: Magnets ON (`0.16 mm / 0.03° / -11.71 mJ`, `docked=True`) vs Magnets OFF (`72.5°` unseated) under 100% bit-identical G1+Wuji joint commands (`global min_dist = +0.163 mm`).
- `02_right_well_attract_vs_left_well_reject_1x2.mp4`: Correct Right Well `+Br` (`0.53 mm / 0.05°`, `docked=True`) vs Wrong Left Well `-Br` physical repulsion (`77.9°` rejected, `global min_dist = +0.241 mm`).

### 4. End-to-End GPU B-IPC PPO Reinforcement Learning (`B=128`)
```bash
# Stage 1: Initial exploration & closed-loop pick/transport/docking (90 iters)
python examples/train_g1_wuji_airpods_rl.py \
  --mode train --num-envs 128 --iters 90 --eval-every 10 \
  --lr 4.5e-4 --init-std 0.20

# Stage 2: Precision std annealing (0.16 -> 0.075, iters 91..260 -> ~65% unseen docking)
python examples/train_g1_wuji_airpods_rl.py \
  --mode train --num-envs 128 --iters 260 --eval-every 10 \
  --lr 3.5e-4 --init-std 0.16 --std-end 0.075 \
  --resume "$STIFF_AIRPODS_RL_DIR/best.pt"

# Deterministic 128-world unseen evaluation & Video 3 / Video 4 rendering
python examples/train_g1_wuji_airpods_rl.py \
  --mode eval_render --num-envs 128 \
  --ckpt "$STIFF_AIRPODS_RL_DIR/best.pt"
```
Expected 128-unseen-world deterministic evaluation (`Δx, Δy ∈ [-22, +22] mm`, `Δyaw ∈ [-35°, +35°]`, per-env magnetic DR `scale ∈ [0.75, 1.25]`):
- **Untrained Baseline**: `0.0%` docking (`0/128`), `49.2%` lift, `101.0 mm` mean XY error, `min_dist = +0.021 mm`.
- **Trained G1+Wuji PPO (`Iter 260`)**: **`64.8%` docking (`83/128`)**, **`100.0%` lift (`128/128`)**, **`0.65 mm` median XY (`5.06 mm` mean)**, **`9.67°` mean tilt**, **`-7.11 mJ` mean magnetic energy**, **`+0.100 mm` global min_dist (0 penetration, 0 quarantined)**.
