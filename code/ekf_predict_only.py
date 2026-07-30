"""IMU-only pose prediction (dead reckoning). No visual updates."""

from utils import DATASETS, RESULT_DIR, compute_imu_T, load_data
import numpy as np
import os


def predict(filename):
    """IMU-only prediction on one dataset."""
    v_t, w_t, timestamps, *_ = load_data(filename)
    dt = np.diff(timestamps)
    return compute_imu_T(v_t, w_t, dt)


if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)
    for dataset_idx, filename in enumerate(DATASETS):
        print(f"Predicting Dataset {dataset_idx}...")
        T_pred = predict(filename)
        save_path = os.path.join(RESULT_DIR, f"dataset{dataset_idx:02d}_pred.npy")
        np.save(save_path, T_pred)
