# Visual-Inertial SLAM

This project implements visual-inertial simultaneous localization and mapping (SLAM) using an Extended Kalman Filter (EKF) to estimate a robot's trajectory and its environment. Our approach combines motion data from an Inertial Measurement Unit (IMU) with visual features from a stereo camera. We use kinematics for the prediction step and a stereo camera observation model for the update step to map visual landmarks and correct pose drift. The results demonstrate that the EKF method effectively constrains sensor errors, producing globally consistent trajectories and accurate landmark distributions.

## File Structure

```text
Visual-Inertial_SLAM/
├── code/
│   ├── main.py                    # Run prediction + EKF and plot comparisons
│   ├── ekf_predict_only.py        # IMU-only pose prediction
│   ├── ekf_predict_update.py      # Stereo visual-inertial EKF
│   ├── generate_synthetic_data.py # Synthetic dataset generator
│   └── utils.py                   # Shared utilities
├── data_syn/                      # Generated synthetic datasets
├── result/                        # EKF comparison plots
└── requirements.txt
```

## Requirements

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Getting started

1. Generate synthetic data:

```bash
cd code
python3 generate_synthetic_data.py
```

Creates eleven datasets under `data_syn/`:

| Dataset | Trajectory | Steps |
|---------|------------|-------|
| `dataset00` | Expanding spiral | 3500 |
| `dataset01` | Slalom / weaving path | 3500 |
| `dataset02` | Exploration (straights, sharp turns, loops) | 4000 |
| `dataset03` | Clover / multi-lobe self-crossing path | 4000 |
| `dataset04` | Zigzag with embedded loops and U-turns | 4000 |
| `dataset05` | Figure-eight | 3500 |
| `dataset06` | Lawnmower / survey passes | 4000 |
| `dataset07` | Racetrack (straights + semicircles) | 3500 |
| `dataset08` | Star-like sharp-turn tour | 4000 |
| `dataset09` | Flower / multi-petal path | 4000 |
| `dataset10` | Bean / kidney-shaped loop | 3500 |

Each `.npy` file contains IMU velocities, timestamps, stereo feature tracks, camera calibration, and ground-truth poses/landmarks. A ground-truth trajectory/landmark plot is also saved next to each dataset.

2. Run EKF:

```bash
cd code
python3 main.py
```

Outputs: comparison plots under `result/` as `datasetXX_ekf.png` (ground truth, IMU-only prediction, EKF trajectory, landmarks). All plots use the same XY axis limits (`[-100, 100]` meters).

## Results

<p align="center">
  <img src="result/dataset00_ekf.png" width="48%" alt="Dataset 00 — Expanding spiral" />
  <img src="result/dataset01_ekf.png" width="48%" alt="Dataset 01 — Slalom" />
</p>
<p align="center">
  <img src="result/dataset02_ekf.png" width="48%" alt="Dataset 02 — Exploration" />
  <img src="result/dataset03_ekf.png" width="48%" alt="Dataset 03 — Clover" />
</p>
<p align="center">
  <img src="result/dataset04_ekf.png" width="48%" alt="Dataset 04 — Zigzag loops" />
  <img src="result/dataset05_ekf.png" width="48%" alt="Dataset 05 — Figure-eight" />
</p>
<p align="center">
  <img src="result/dataset06_ekf.png" width="48%" alt="Dataset 06 — Lawnmower" />
  <img src="result/dataset07_ekf.png" width="48%" alt="Dataset 07 — Racetrack" />
</p>
<p align="center">
  <img src="result/dataset08_ekf.png" width="48%" alt="Dataset 08 — Star" />
  <img src="result/dataset09_ekf.png" width="48%" alt="Dataset 09 — Flower" />
</p>
<p align="center">
  <img src="result/dataset10_ekf.png" width="48%" alt="Dataset 10 — Bean" />
</p>
