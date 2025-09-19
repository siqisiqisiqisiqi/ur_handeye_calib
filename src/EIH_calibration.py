import numpy as np
import cv2

robot_pose_path = "./data/EIH_calibration/ee_pose.npy"
robot_poses = np.load(robot_pose_path)
camera_pose_path = "./data/EIH_calibration/camera_pose.npy"
camera_poses = np.load(camera_pose_path)
camera_poses[:, :3, -1] = camera_poses[:, :3, -1] * 1e-3

# camera
R_target2cam_list = []
t_target2cam_list = []
index = 22
for camera_pose in camera_poses:
    R = camera_pose[:3, :3]
    T = camera_pose[:3, -1].reshape(3, 1)
    R_target2cam_list.append(R)
    t_target2cam_list.append(T)


R_gripper2base_list = []
t_gripper2base_list = []
for robot_pose in robot_poses:
    R = robot_pose[:3, :3]
    T = robot_pose[:3, -1].reshape(3, 1)
    R_gripper2base_list.append(R)
    t_gripper2base_list.append(T)

R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
    R_gripper2base_list[:index],
    t_gripper2base_list[:index],
    R_target2cam_list[:index],
    t_target2cam_list[:index],
    method=cv2.CALIB_HAND_EYE_TSAI  # or another method: e.g. CALIB_HAND_EYE_PARK
    # method= cv2.CALIB_HAND_EYE_PARK
)

print(f"R_cam2gripper is {R_cam2gripper}.")
print(f"t_cam2gripper is {t_cam2gripper}.")

T_c2g = np.eye(4)
T_c2g[:3, :3] = R_cam2gripper
T_c2g[:3, -1] = t_cam2gripper.squeeze()
np.save("./params/cam2gripper.npy", T_c2g)

def to_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


def rot_angle_deg(R):
    # angle of R (should be near I for identical orientations)
    c = np.clip((np.trace(R) - 1) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def avg_rotation_SVD(Rs):
    M = sum(Rs)
    U, _, Vt = np.linalg.svd(M)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:  # ensure proper rotation
        U[:, -1] *= -1
        Rm = U @ Vt
    return Rm

# Inputs you already have:
# T_g2b_list: list of 4x4 gripper->base transforms from TF  (len = N)
# T_t2c_list: list of 4x4 target->camera transforms from PnP (len = N)
# T_c2g:      single 4x4 camera->gripper transform from hand–eye

def check_target_in_base_invariance(T_g2b_list, T_t2c_list, T_c2g):
    assert len(T_g2b_list) == len(T_t2c_list)
    N = len(T_g2b_list)

    # Compose: ^B T_T,i = (^B T_G,i) ( ^G T_C ) ( ^C T_T,i )
    T_b2t_list = [T_g2b_list[i] @ T_c2g @ T_t2c_list[i] for i in range(N)]

    # Split R,t for stats
    Rs = [T[:3, :3] for T in T_b2t_list]
    ts = np.stack([T[:3, 3] for T in T_b2t_list], axis=0)

    # Mean pose in base
    R_mean = avg_rotation_SVD(Rs)
    t_mean = ts.mean(axis=0)

    # Residuals to mean
    trans_err_mm = np.linalg.norm(ts - t_mean[None, :], axis=1) * 1000.0
    rot_err_deg = [rot_angle_deg(R_mean.T @ R) for R in Rs]

    print(f"N = {N}")
    print(
        f"translation std  = {np.std(trans_err_mm):.2f} mm (mean {np.mean(trans_err_mm):.2f} mm)")
    print(
        f"rotation std     = {np.std(rot_err_deg):.3f} deg (mean {np.mean(rot_err_deg):.3f} deg)")

    return T_b2t_list, (R_mean, t_mean)


check_target_in_base_invariance(robot_poses, camera_poses, T_c2g)
