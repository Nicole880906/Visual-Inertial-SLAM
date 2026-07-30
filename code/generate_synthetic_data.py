"""
Generate synthetic stereo-visual-inertial datasets compatible with the
stereo visual-inertial EKF pipeline.

Run from the code/ directory:
    python generate_synthetic_data.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from utils import compute_imu_T


IMG_W, IMG_H = 640, 480
BASELINE = 0.12  # meters between left and right cameras


def default_calibration():
    fu = fv = 500.0
    cu, cv = IMG_W / 2.0, IMG_H / 2.0
    K_l = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1.0]])
    K_r = K_l.copy()

    # Camera looks along IMU +X (forward). Maps camera (x,y,z) -> IMU coords:
    # cam_z -> imu_x, cam_x -> -imu_y, cam_y -> -imu_z
    R_imu_cam = np.array([
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ])
    extL_T_imu = np.eye(4)
    extL_T_imu[:3, :3] = R_imu_cam
    extR_T_imu = extL_T_imu.copy()
    # Right camera is +baseline along camera +x -> IMU -y direction of R's first column is -y,
    # so camera -x (common stereo convention) is IMU +y
    extR_T_imu[:3, 3] = R_imu_cam @ np.array([-BASELINE, 0.0, 0.0])

    return K_l, K_r, extL_T_imu, extR_T_imu


def imu_profile(traj_type, n_steps, dt):
    """Return body-frame IMU velocities for each trajectory type."""
    v_t = np.zeros((n_steps, 3))
    w_t = np.zeros((n_steps, 3))

    if traj_type == "spiral":
        # Large expanding spiral with many revolutions (~course scale)
        for t in range(n_steps):
            s = t * dt
            speed = 1.6 + 0.35 * np.sin(0.03 * s)
            radius = 12.0 + 0.18 * s
            yaw_rate = speed / max(radius, 1.0)
            v_t[t, 0] = speed
            w_t[t, 2] = yaw_rate

    elif traj_type == "slalom":
        # Long-range weaving corridor with irregular S-curves
        for t in range(n_steps):
            s = t * dt
            speed = 1.8 + 0.4 * np.sin(0.05 * s) + 0.2 * np.sin(0.13 * s)
            yaw_rate = (
                0.22 * np.sin(0.11 * s)
                + 0.16 * np.sin(0.04 * s + 1.1)
                + 0.10 * np.sin(0.27 * s + 0.4)
            )
            v_t[t, 0] = speed
            w_t[t, 2] = yaw_rate

    elif traj_type == "explore":
        # Long segmented tour: long straights, sharp turns, large loops
        segments = [
            (25.0, 1.8, 0.0),
            (4.0, 0.7, 0.55),
            (22.0, 1.7, 0.0),
            (3.5, 0.65, -0.70),
            (18.0, 1.6, 0.06),
            (28.0, 1.2, 0.28),   # large loop
            (20.0, 1.75, 0.0),
            (3.0, 0.6, 0.95),
            (24.0, 1.65, -0.08),
            (32.0, 1.15, -0.24), # reverse loop
            (16.0, 1.8, 0.0),
            (4.5, 0.6, 0.70),
            (20.0, 1.7, 0.0),
            (3.0, 0.65, -0.85),
            (26.0, 1.3, 0.20),
            (14.0, 1.6, 0.0),
            (5.0, 0.7, 0.50),
            (18.0, 1.7, -0.10),
        ]
        cycle = sum(seg[0] for seg in segments)
        for t in range(n_steps):
            s = (t * dt) % cycle
            acc = 0.0
            for dur, speed, yaw_rate in segments:
                if s < acc + dur:
                    v_t[t, 0] = speed
                    w_t[t, 2] = yaw_rate
                    break
                acc += dur

    elif traj_type == "clover":
        # Large multi-lobe cloverleaf with self-crossings
        for t in range(n_steps):
            s = t * dt
            speed = 1.7 + 0.3 * np.sin(0.05 * s)
            yaw_rate = 0.42 * np.sin(0.09 * s) * np.cos(0.022 * s)
            yaw_rate += 0.08 * np.sin(0.31 * s)
            v_t[t, 0] = speed
            w_t[t, 2] = yaw_rate

    elif traj_type == "zigzag_loops":
        # Large zig-zag tour with embedded loops and U-turns
        segments = [
            (18.0, 1.8, 0.0),
            (2.5, 0.65, 0.95),
            (15.0, 1.75, 0.0),
            (2.5, 0.65, -0.95),
            (16.0, 1.7, 0.0),
            (22.0, 1.15, 0.32),   # loop
            (12.0, 1.8, 0.0),
            (3.0, 0.55, 1.20),    # sharp U
            (14.0, 1.7, 0.0),
            (2.5, 0.65, -1.00),
            (18.0, 1.65, 0.04),
            (26.0, 1.1, -0.28),   # opposite loop
            (12.0, 1.8, 0.0),
            (2.8, 0.6, 0.90),
            (16.0, 1.6, -0.10),
            (3.5, 0.65, -0.80),
            (20.0, 1.75, 0.0),
            (24.0, 1.2, 0.26),
            (14.0, 1.7, 0.0),
            (2.5, 0.6, -1.05),
            (15.0, 1.65, 0.0),
            (20.0, 1.15, 0.30),
        ]
        cycle = sum(seg[0] for seg in segments)
        for t in range(n_steps):
            s = (t * dt) % cycle
            acc = 0.0
            for dur, speed, yaw_rate in segments:
                if s < acc + dur:
                    v_t[t, 0] = speed
                    w_t[t, 2] = yaw_rate
                    break
                acc += dur

    elif traj_type == "circle":
        # Constant-radius loop
        speed = 1.5
        radius = 35.0
        v_t[:, 0] = speed
        w_t[:, 2] = speed / radius

    elif traj_type == "square":
        # Large rounded-corner square circuit
        speed = 1.6
        side = 55.0
        turn_time = 2.0
        leg_time = side / speed
        cycle = 4 * (leg_time + turn_time)
        yaw_rate = (np.pi / 2) / turn_time
        for t in range(n_steps):
            s = (t * dt) % cycle
            phase = s
            for _ in range(4):
                if phase < leg_time:
                    v_t[t, 0] = speed
                    break
                phase -= leg_time
                if phase < turn_time:
                    v_t[t, 0] = 0.5 * speed
                    w_t[t, 2] = yaw_rate
                    break
                phase -= turn_time

    elif traj_type == "figure8":
        # Self-crossing figure-eight
        for t in range(n_steps):
            s = t * dt
            speed = 1.6 + 0.25 * np.sin(0.05 * s)
            yaw_rate = 0.48 * np.sin(0.11 * s)
            v_t[t, 0] = speed
            w_t[t, 2] = yaw_rate

    elif traj_type == "lawnmower":
        # Parallel survey passes with 180° turns
        segments = []
        for i in range(10):
            segments.append((32.0, 1.7, 0.0))
            sign = 1.0 if i % 2 == 0 else -1.0
            segments.append((3.6, 0.7, sign * 0.90))  # ~π rad turn
            segments.append((6.0, 1.5, 0.0))          # shift to next lane
            segments.append((3.6, 0.7, sign * 0.90))
        cycle = sum(seg[0] for seg in segments)
        for t in range(n_steps):
            s = (t * dt) % cycle
            acc = 0.0
            for dur, speed, yaw_rate in segments:
                if s < acc + dur:
                    v_t[t, 0] = speed
                    w_t[t, 2] = yaw_rate
                    break
                acc += dur

    elif traj_type == "racetrack":
        # Stadium: long straights + semicircular ends
        speed_s = 1.9
        speed_c = 1.3
        straight = 40.0
        radius = 14.0
        half_circ = np.pi * radius / speed_c
        yaw_c = speed_c / radius
        segments = [
            (straight / speed_s, speed_s, 0.0),
            (half_circ, speed_c, yaw_c),
            (straight / speed_s, speed_s, 0.0),
            (half_circ, speed_c, yaw_c),
        ]
        cycle = sum(seg[0] for seg in segments)
        for t in range(n_steps):
            s = (t * dt) % cycle
            acc = 0.0
            for dur, speed, yaw_rate in segments:
                if s < acc + dur:
                    v_t[t, 0] = speed
                    w_t[t, 2] = yaw_rate
                    break
                acc += dur

    elif traj_type == "star":
        # Sharp star-like tour: outward legs and acute turns
        segments = []
        for k in range(8):
            segments.append((14.0, 1.7, 0.0))
            sign = 1.0 if k % 2 == 0 else -1.0
            segments.append((2.8, 0.55, sign * 1.15))  # sharp turn
            segments.append((10.0, 1.5, 0.05 * sign))
            segments.append((2.5, 0.6, -sign * 1.05))
        cycle = sum(seg[0] for seg in segments)
        for t in range(n_steps):
            s = (t * dt) % cycle
            acc = 0.0
            for dur, speed, yaw_rate in segments:
                if s < acc + dur:
                    v_t[t, 0] = speed
                    w_t[t, 2] = yaw_rate
                    break
                acc += dur

    elif traj_type == "flower":
        # Flower / multi-petal path (varying curvature)
        for t in range(n_steps):
            s = t * dt
            speed = 1.55 + 0.35 * np.sin(0.07 * s)
            yaw_rate = 0.35 * np.sin(0.18 * s) + 0.22 * np.sin(0.045 * s + 0.8)
            v_t[t, 0] = speed
            w_t[t, 2] = yaw_rate

    elif traj_type == "bean":
        # Asymmetric bean / kidney-shaped loop
        for t in range(n_steps):
            s = t * dt
            speed = 1.5 + 0.45 * np.sin(0.04 * s + 0.5)
            yaw_rate = 0.18 + 0.28 * np.sin(0.055 * s) + 0.08 * np.sin(0.2 * s)
            v_t[t, 0] = max(speed, 0.6)
            w_t[t, 2] = yaw_rate

    else:
        raise ValueError(f"Unknown trajectory type: {traj_type}")

    return v_t, w_t


def integrate_poses(v_t, w_t, dt):
    """Integrate IMU velocities with the same motion model used by the EKF."""
    return compute_imu_T(v_t, w_t, dt)


def sample_landmarks(T_gt, n_landmarks, rng):
    """Place landmarks along a corridor around the trajectory so they stay visible."""
    n_steps = T_gt.shape[2]
    pose_idx = rng.integers(0, n_steps, size=n_landmarks)
    landmarks = np.zeros((3, n_landmarks))

    for i, t in enumerate(pose_idx):
        R = T_gt[:3, :3, t]
        p = T_gt[:3, 3, t]
        # body frame: forward, lateral, up — dense near the path like course data
        local = np.array([
            rng.uniform(4.0, 35.0),
            rng.uniform(-18.0, 18.0),
            rng.uniform(0.3, 6.0),
        ])
        landmarks[:, i] = p + R @ local

    return landmarks


def project_features(T, landmarks, K_l, K_r, extL_T_imu, extR_T_imu, pixel_noise=2.5, rng=None):
    """Vectorized stereo projection of landmarks into image tracks."""
    n_landmarks = landmarks.shape[1]
    n_steps = T.shape[2]
    features = np.full((4, n_landmarks, n_steps), -1.0)

    fu, fv = K_l[0, 0], K_l[1, 1]
    cu, cv = K_l[0, 2], K_l[1, 2]
    baseline = np.linalg.norm(extL_T_imu[:3, 3] - extR_T_imu[:3, 3])
    ones = np.ones((1, n_landmarks))
    landmarks_h = np.vstack([landmarks, ones])  # 4 x N

    for t in range(n_steps):
        Twc = T[:, :, t] @ np.linalg.inv(extL_T_imu)
        Tcw = np.linalg.inv(Twc)
        p_cam = Tcw @ landmarks_h  # 4 x N
        x, y, z = p_cam[0], p_cam[1], p_cam[2]

        with np.errstate(divide="ignore", invalid="ignore"):
            ul = fu * x / z + cu
            vl = fv * y / z + cv
            ur = ul - fu * baseline / z
            vr = vl

        valid = (z > 1.0) & (z < 40.0)
        valid &= np.isfinite(ul) & np.isfinite(vl) & np.isfinite(ur) & np.isfinite(vr)
        valid &= (ul > 5) & (ul < IMG_W - 5) & (vl > 5) & (vl < IMG_H - 5)
        valid &= (ur > 5) & (ur < IMG_W - 5) & (vr > 5) & (vr < IMG_H - 5)
        valid &= (ul - ur) > 1.0

        if rng is not None and pixel_noise > 0:
            n_valid = int(valid.sum())
            if n_valid > 0:
                ul = ul.copy()
                vl = vl.copy()
                ur = ur.copy()
                vr = vr.copy()
                ul[valid] += rng.normal(0.0, pixel_noise, n_valid)
                vl[valid] += rng.normal(0.0, pixel_noise, n_valid)
                ur[valid] += rng.normal(0.0, pixel_noise, n_valid)
                vr[valid] += rng.normal(0.0, pixel_noise, n_valid)

        features[0, valid, t] = ul[valid]
        features[1, valid, t] = vl[valid]
        features[2, valid, t] = ur[valid]
        features[3, valid, t] = vr[valid]

    return features


def add_imu_noise(v_t, w_t, rng, v_std=0.08, w_std=0.06):
    v_noisy = v_t + rng.normal(0.0, v_std, v_t.shape)
    w_noisy = w_t + rng.normal(0.0, w_std, w_t.shape)
    return v_noisy, w_noisy


def save_ground_truth_plot(T_gt, landmarks, dataset_id, out_dir):
    x = T_gt[0, 3, :]
    y = T_gt[1, 3, :]

    plt.figure(figsize=(7, 7))
    plt.plot(x, y, "k-", linewidth=1.5, alpha=0.8, label="Ground-truth trajectory")
    plt.scatter(x[0], y[0], marker="s", s=60, color="green", zorder=5, label="Start")
    plt.scatter(x[-1], y[-1], marker="o", s=60, color="orange", zorder=5, label="End")
    plt.scatter(
        landmarks[0, :],
        landmarks[1, :],
        s=8,
        color="gray",
        alpha=0.6,
        label="Landmarks",
    )
    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.title(f"Ground Truth - Dataset {dataset_id}")
    plt.xlim(-100, 100)
    plt.ylim(-100, 100)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True)
    plt.legend()

    plot_path = os.path.join(out_dir, f"dataset{dataset_id}_ground_truth.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_dataset(dataset_id, traj_type, n_steps, n_landmarks, dt=0.05, seed=0):
    rng = np.random.default_rng(seed)
    K_l, K_r, extL_T_imu, extR_T_imu = default_calibration()

    v_t, w_t = imu_profile(traj_type, n_steps, dt)
    T_gt = integrate_poses(v_t, w_t, dt)
    landmarks = sample_landmarks(T_gt, n_landmarks, rng)
    features = project_features(
        T_gt, landmarks, K_l, K_r, extL_T_imu, extR_T_imu, rng=rng
    )
    v_t, w_t = add_imu_noise(v_t, w_t, rng)

    t0 = 1_700_000_000.0
    timestamps = t0 + np.arange(n_steps) * dt

    data = {
        "v_t": v_t,
        "w_t": w_t,
        "timestamps": timestamps,
        "features": features,
        "K_l": K_l,
        "K_r": K_r,
        "extL_T_imu": extL_T_imu,
        "extR_T_imu": extR_T_imu,
        "ground_truth_pose": T_gt,
        "ground_truth_landmarks": landmarks,
    }

    out_dir = os.path.join("..", "data_syn", f"dataset{dataset_id}")
    os.makedirs(out_dir, exist_ok=True)

    npy_path = os.path.join(out_dir, f"dataset{dataset_id}.npy")
    np.save(npy_path, data)
    save_ground_truth_plot(T_gt, landmarks, dataset_id, out_dir)


def main():
    configs = [
        ("00", "spiral", 3500, 2000, 42),
        ("01", "slalom", 3500, 2000, 43),
        ("02", "explore", 4000, 2200, 44),
        ("03", "clover", 4000, 2200, 45),
        ("04", "zigzag_loops", 4000, 2200, 46),
        ("05", "figure8", 3500, 2000, 47),
        ("06", "lawnmower", 4000, 2200, 48),
        ("07", "racetrack", 3500, 2000, 49),
        ("08", "star", 4000, 2200, 50),
        ("09", "flower", 4000, 2200, 51),
        ("10", "bean", 3500, 2000, 52),
    ]

    for dataset_id, traj_type, n_steps, n_landmarks, seed in configs:
        print(f"Generating dataset{dataset_id} ({traj_type})...")
        generate_dataset(
            dataset_id,
            traj_type,
            n_steps,
            n_landmarks,
            seed=seed,
        )
        print(f"  done dataset{dataset_id}")


if __name__ == "__main__":
    main()
