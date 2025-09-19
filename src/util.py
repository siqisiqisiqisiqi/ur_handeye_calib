from scipy.spatial.transform import Rotation as R
import cv2


def coordinates_draw(img, corners, imgpts):
    corner = tuple(corners[0].astype(int).ravel())
    cv2.line(img, corner, tuple(
        imgpts[0].astype(int).ravel()), (255, 0, 0), 5)
    cv2.line(img, corner, tuple(
        imgpts[1].astype(int).ravel()), (0, 255, 0), 5)
    cv2.line(img, corner, tuple(
        imgpts[2].astype(int).ravel()), (0, 0, 255), 5)
    return img


def euler_to_quaternion(rx, ry, rz, degrees=True):
    rotation = R.from_euler('xyz', [rx, ry, rz], degrees=degrees)

    # Convert to quaternion
    quaternion = rotation.as_quat()  # Format: [qx, qy, qz, qw]

    return tuple(quaternion)
