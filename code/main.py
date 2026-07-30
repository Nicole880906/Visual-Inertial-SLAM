"""Run IMU prediction and EKF, then plot trajectory comparison."""

from utils import DATASETS, RESULT_DIR
from ekf_predict_only import predict
from ekf_predict_update import ekf
import numpy as np
import matplotlib.pyplot as plt
import os


def plot_trajectory(T_ekf, dataset_idx, landmarks=None, T_gt=None, T_pred=None):
    plt.figure(figsize=(7, 7))

    if T_gt is not None:
        plt.plot(T_gt[0, 3, :], T_gt[1, 3, :], "k--", linewidth=1.2, alpha=0.8, label="Ground Truth")

    if T_pred is not None:
        plt.plot(T_pred[0, 3, :], T_pred[1, 3, :], color="#ff7f0e", linewidth=1.2,
                 alpha=0.9, label="Predicted (IMU only)")

    plt.plot(T_ekf[0, 3, :], T_ekf[1, 3, :], color="#1f77b4", label="EKF Trajectory")

    if landmarks is not None:
        plt.scatter(landmarks[0, :], landmarks[1, :],
                    s=1, color="green", alpha=0.5, label="Landmarks")

    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.title(f"Robot Trajectory - Dataset {dataset_idx}")
    plt.xlim(-100, 100)
    plt.ylim(-100, 100)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True)
    plt.legend()
    os.makedirs(RESULT_DIR, exist_ok=True)
    save_path = os.path.join(RESULT_DIR, f"dataset{dataset_idx:02d}_ekf.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


for dataset_idx, filename in enumerate(DATASETS):
    print(f"Processing Dataset {dataset_idx}...")
    data = np.load(filename, allow_pickle=True).item()
    T_gt = data.get("ground_truth_pose", None)

    T_pred = predict(filename)
    T_ekf, landmarks = ekf(filename)

    plot_trajectory(T_ekf, dataset_idx, landmarks=landmarks, T_gt=T_gt, T_pred=T_pred)
