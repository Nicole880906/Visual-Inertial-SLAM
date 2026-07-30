"""Stereo visual-inertial EKF (prediction + visual update)."""

from utils import *
import numpy as np
import scipy
import os


def ekf(filename):
    """Run EKF prediction and update."""
    v_t, w_t, timestamps, features, K_l, K_r, extL_T_imu, extR_T_imu = load_data(filename)
    n_steps = w_t.shape[0]
    dt = np.diff(timestamps)
    dt = np.append(dt, dt.mean())
    T = np.zeros((4, 4, n_steps))
    T[:, :, 0] = np.eye(4)

    sigma = np.eye(6) * 1e-5
    sigma_v = 0.005
    sigma_w = 0.001

    n_features = features.shape[1]
    fu = K_l[0, 0]
    fv = K_l[1, 1]
    cu = K_l[0, 2]
    cv = K_l[1, 2]
    u_l = features[0, :, :]
    v_l = features[1, :, :]
    u_r = features[2, :, :]
    v_r = features[3, :, :]
    baseline = np.linalg.norm(extL_T_imu[:3, 3] - extR_T_imu[:3, 3])

    valid_feature = (u_l != -1) & (v_l != -1) & (u_r != -1) & (v_r != -1)

    sigma_landmarks = np.eye(3 * n_features) * 20
    p_world = np.full((3, n_features), np.nan)
    R = np.eye(4) * 8000

    for t in range(1, n_steps):
        # Pose Prediction
        twist = twist2mat(v_t[t - 1], w_t[t - 1]) * dt[t - 1]
        T[:, :, t] = T[:, :, t - 1] @ twist2pose(twist)

        # Jacobian
        xi = np.hstack((v_t[t - 1], w_t[t - 1])) * dt[t - 1]
        F = scipy.linalg.expm(-axangle2adtwist(xi))

        # Covariance update
        Q = np.diag([
            sigma_v ** 2 * dt[t - 1],
            sigma_v ** 2 * dt[t - 1],
            sigma_v ** 2 * dt[t - 1],
            sigma_w ** 2 * dt[t - 1],
            sigma_w ** 2 * dt[t - 1],
            sigma_w ** 2 * dt[t - 1],
        ])

        sigma = F @ sigma @ F.T + Q

        Twc = T[:, :, t] @ np.linalg.inv(extL_T_imu)
        Tcw = np.linalg.inv(Twc)

        for j in range(n_features):
            if not valid_feature[j, t]:
                continue

            if np.isnan(p_world[0, j]):
                disparity = u_l[j, t] - u_r[j, t]
                if disparity <= 1:
                    continue

                z = fu * baseline / disparity
                x = (u_l[j, t] - cu) * z / fu
                y = (v_l[j, t] - cv) * z / fv

                p_cam = np.array([x, y, z, 1])
                p_imu = extL_T_imu @ p_cam
                p_world[:, j] = (T[:, :, t] @ p_imu)[:3]
                continue

            # Projection
            m = p_world[:, j]
            p_cam = Tcw @ np.append(m, 1)
            x, y, z = p_cam[:3]
            if z < 1 or z > 100:
                continue

            ul_pred = fu * x / z + cu
            vl_pred = fv * y / z + cv
            ur_pred = ul_pred - fu * baseline / z
            vr_pred = vl_pred
            z_pred = np.array([ul_pred, vl_pred, ur_pred, vr_pred])
            z_obs = np.array([u_l[j, t], v_l[j, t], u_r[j, t], v_r[j, t]])
            r = z_obs - z_pred

            if abs(r[0]) > 50 or abs(r[1]) > 50 or abs(r[2]) > 50 or abs(r[3]) > 50:
                continue

            Hcam = np.array([
                [fu / z, 0, -fu * x / (z * z)],
                [0, fv / z, -fv * y / (z * z)],
                [fu / z, 0, -fu * x / (z * z) + fu * baseline / (z * z)],
                [0, fv / z, -fv * y / (z * z)],
            ])

            Rcw = Tcw[:3, :3]
            p_cam_skew = axangle2skew(p_cam[:3])
            H_pose = Hcam @ Rcw @ np.hstack((np.eye(3), -p_cam_skew))

            # Pose Update
            S = H_pose @ sigma @ H_pose.T + R
            K = sigma @ H_pose.T @ np.linalg.inv(S)
            delta_xi = K @ r
            if np.linalg.norm(delta_xi) > 0.1:
                continue
            correction = twist2pose(twist2mat(delta_xi[:3], delta_xi[3:]))
            T[:, :, t] = T[:, :, t] @ correction
            sigma = (np.eye(6) - K @ H_pose) @ sigma

            # Landmark Update
            Hlandmark = Hcam @ Rcw
            idx = slice(3 * j, 3 * j + 3)
            sigma_j = sigma_landmarks[idx, idx]

            Slandmark = Hlandmark @ sigma_j @ Hlandmark.T + R
            Klandmark = sigma_j @ Hlandmark.T @ np.linalg.inv(Slandmark)

            p_world[:, j] += Klandmark @ r
            sigma_landmarks[idx, idx] = (np.eye(3) - Klandmark @ Hlandmark) @ sigma_j

    valid = ~np.isnan(p_world[0, :])
    return T, p_world[:, valid]


if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)
    for dataset_idx, filename in enumerate(DATASETS):
        print(f"EKF Dataset {dataset_idx}...")
        T, landmarks = ekf(filename)
        save_path = os.path.join(RESULT_DIR, f"dataset{dataset_idx:02d}_ekf.npy")
        np.save(save_path, {"T": T, "landmarks": landmarks})
