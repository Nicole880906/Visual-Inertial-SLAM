import os
import numpy as np

DATASETS = [
    "../data_syn/dataset00/dataset00.npy",
    "../data_syn/dataset01/dataset01.npy",
    "../data_syn/dataset02/dataset02.npy",
    "../data_syn/dataset03/dataset03.npy",
    "../data_syn/dataset04/dataset04.npy",
    "../data_syn/dataset05/dataset05.npy",
    "../data_syn/dataset06/dataset06.npy",
    "../data_syn/dataset07/dataset07.npy",
    "../data_syn/dataset08/dataset08.npy",
    "../data_syn/dataset09/dataset09.npy",
    "../data_syn/dataset10/dataset10.npy",
]

RESULT_DIR = os.path.join("..", "result")


def twist2mat(v, w):
    """Build se(3) twist matrix from linear and angular velocity."""
    T = np.zeros((4, 4))
    T[:3, :3] = axangle2skew(w)
    T[:3, 3] = v
    return T


def compute_imu_T(v_t, w_t, dt):
    """IMU velocities to SE(3) poses."""
    n_steps = v_t.shape[0]
    if np.isscalar(dt):
        dts = np.full(n_steps, float(dt))
    else:
        dts = np.asarray(dt, dtype=float)
        if dts.shape[0] == n_steps - 1:
            dts = np.append(dts, dts.mean())
    T = np.zeros((4, 4, n_steps))
    T[:, :, 0] = np.eye(4)
    for t in range(1, n_steps):
        twist = twist2mat(v_t[t - 1], w_t[t - 1]) * dts[t - 1]
        T[:, :, t] = T[:, :, t - 1] @ twist2pose(twist)
    return T


def load_data(file_name: str):
    '''
    function to read visual features, IMU measurements, and calibration parameters
      v_t: linear velocity measurements in IMU frame (shape t*3)
      w_t: angular velocity measurements in IMU frame (shape t*3)
      features: visual feature point coordinates in stereo images (shape 4*n*t, where n is number of features)
      timestamps: time stamp (shape t*1)
      K_l: leftcamera intrinsic matrix (shape 3*3)
      K_r: right camera intrinsic matrix (shape 3*3)
      extL_T_imu: extrinsic transformation from imu frame to left camera, in SE(3) (shape 4*4)
      extR_T_imu: extrinsic transformation from imu frame to right camera, in SE(3) (shape 4*4)
    '''
    data = np.load(file_name, allow_pickle=True).item()
    v_t = data["v_t"]
    w_t = data["w_t"]
    timestamps = data["timestamps"]
    features = data["features"]
    K_l = data["K_l"]
    K_r = data["K_r"]
    extL_T_imu = data["extL_T_imu"]
    extR_T_imu = data["extR_T_imu"]

    return v_t, w_t, timestamps, features, K_l, K_r, extL_T_imu, extR_T_imu


def axangle2skew(a):
    '''
    converts an n x 3 axis-angle to an n x 3 x 3 skew symmetric matrix
    '''
    S = np.empty(a.shape[:-1] + (3, 3))
    S[..., 0, 0].fill(0)
    S[..., 0, 1] = -a[..., 2]
    S[..., 0, 2] = a[..., 1]
    S[..., 1, 0] = a[..., 2]
    S[..., 1, 1].fill(0)
    S[..., 1, 2] = -a[..., 0]
    S[..., 2, 0] = -a[..., 1]
    S[..., 2, 1] = a[..., 0]
    S[..., 2, 2].fill(0)
    return S


def axangle2adtwist(x):
    '''
    x = n x 6 = n elements of position and axis-angle
    A = n x 6 x 6 = n elements of ad(se(3))
    '''
    A = np.zeros(x.shape + (6,))
    A[..., 0, 1] = -x[..., 5]
    A[..., 0, 2] = x[..., 4]
    A[..., 0, 4] = -x[..., 2]
    A[..., 0, 5] = x[..., 1]

    A[..., 1, 0] = x[..., 5]
    A[..., 1, 2] = -x[..., 3]
    A[..., 1, 3] = x[..., 2]
    A[..., 1, 5] = -x[..., 0]

    A[..., 2, 0] = -x[..., 4]
    A[..., 2, 1] = x[..., 3]
    A[..., 2, 3] = -x[..., 1]
    A[..., 2, 4] = x[..., 0]

    A[..., 3, 4] = -x[..., 5]
    A[..., 3, 5] = x[..., 4]
    A[..., 4, 3] = x[..., 5]
    A[..., 4, 5] = -x[..., 3]
    A[..., 5, 3] = -x[..., 4]
    A[..., 5, 4] = x[..., 3]
    return A


def twist2pose(T):
    '''
    converts an n x 4 x 4 twist (se3) matrix to an n x 4 x 4 pose (SE3) matrix
    '''
    rotang = np.sqrt(np.sum(T[..., [2, 0, 1], [1, 2, 0]] ** 2, axis=-1)[..., None, None])
    Tn = np.nan_to_num(T / rotang)
    Tn2 = Tn @ Tn
    Tn3 = Tn @ Tn2
    eye = np.zeros_like(T)
    eye[..., [0, 1, 2, 3], [0, 1, 2, 3]] = 1.0
    return eye + T + (1.0 - np.cos(rotang)) * Tn2 + (rotang - np.sin(rotang)) * Tn3
