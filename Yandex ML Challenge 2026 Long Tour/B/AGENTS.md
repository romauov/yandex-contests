# AGENTS.md

## Project Overview
Yandex ML Challenge 2026 Long Tour - Task B: Novel View Synthesis

Goal: Given 12 images (6 cameras x 2 timestamps t0/t1), lidar point cloud, and camera poses, predict a target camera image at intermediate time (~midpoint between t0 and t1).

Metric: PSNR clamped [10, 30] normalized to score [0, 100]

## Repository Structure
- `task.md` - Full task description (Russian)
- `baseline_files/` - Reference baseline implementation
  - `baseline_ensemble/baseline_flow.py` - Main baseline script
  - `visualize_sample.py` - 3D visualization with plotly

## Key Conventions
Cameras (6 total): `front`, `left_fwd`, `left_bwd`, `right_fwd`, `right_bwd`, `rear`

Coordinate systems:
- Camera (OpenCV): x→right, y→down, z→forward
- World: x→forward (car direction), y→left, z→up

## Dataset Structure
```
dataset/
├── train/<sample_id>/
│   ├── meta.json          # poses, intrinsics, target_camera, delta_s
│   ├── input/t0/{cam}.jpg
│   ├── input/t1/{cam}.jpg
│   ├── input/lidar.npz    # xyz, intensity (world coords)
│   └── target/<cam>.jpg   # GT (only in train)
└── test/<sample_id>/      # same, but target/ is empty
```

## Baseline Dependencies
1. Clone RIFE repo: `git clone https://github.com/hzwer/ECCV2022-RIFE`
2. Python packages: `torch`, `opencv-python`, `numpy`, `PIL`, `plotly` (for viz)

Run baseline from `baseline_ensemble/` directory with `ECCV2022-RIFE` cloned there.

## Submission
```
submission/<sample_id>/pred.jpg
```
Zip and submit. Rate limits: 10 per 24h, 40 total.

## Important Notes
- `delta_s` is 1.0 or 2.0 seconds between t0 and t1
- `meta.json` has `timestamps_ns` for calculating interpolation `alpha`
- Baseline uses ensemble: DIS optical flow warp + RIFE interpolation
- RIFE expects image dimensions padded to multiples of 64
