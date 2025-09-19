#!/usr/bin/env python3
import math
import rospy
import actionlib
import tf2_ros
import tf.transformations as tft
from geometry_msgs.msg import Pose, Quaternion, Vector3
from cartesian_control_msgs.msg import (
    FollowCartesianTrajectoryAction,
    FollowCartesianTrajectoryGoal,
    CartesianTrajectoryPoint,
)
from ur_msgs.srv import SetIO
from dynamic_reconfigure.server import Server as DynServer
from ur_handeye_calib.cfg import SliderConfig


def quat_from_rpy_deg(r, p, y):
    return tft.quaternion_from_euler(math.radians(r), math.radians(p), math.radians(y))


class SliderMover:
    def __init__(self):
        rospy.init_node("ur_slider_mover")

        self.controller = rospy.get_param(
            "~cartesian_controller", "forward_cartesian_traj_controller")
        self.base_frame = rospy.get_param("~base_frame", "base")
        self.ee_frame = rospy.get_param("~ee_frame", "tool0_controller")
        default_duration = rospy.get_param("~default_duration", 5.0)

        # TF2
        self.buf = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.listener = tf2_ros.TransformListener(self.buf)

        # Gripper IO
        rospy.wait_for_service('/ur_hardware_interface/set_io')
        self.set_io = rospy.ServiceProxy(
            '/ur_hardware_interface/set_io', SetIO)

        # Action client
        self.client = actionlib.SimpleActionClient(
            f"{self.controller}/follow_cartesian_trajectory",
            FollowCartesianTrajectoryAction
        )
        rospy.loginfo("Waiting for Cartesian action server...")
        if not self.client.wait_for_server(rospy.Duration(5.0)):
            rospy.logerr("Controller action server not available.")
            raise SystemExit(1)
        rospy.loginfo("Connected to Cartesian action server.")

        # Targets
        self.target_pos = Vector3(0.3, 0.0, 0.3)
        self.target_quat = Quaternion(0, 0, 0, 1)
        self.duration_s = default_duration

        self._last_key = None
        self.robot_status = None
        # Seed with current EE pose if available
        try:
            t = self.buf.lookup_transform(
                self.base_frame, self.ee_frame, rospy.Time(0), rospy.Duration(1.0))
            self.target_pos.x = t.transform.translation.x
            self.target_pos.y = t.transform.translation.y
            self.target_pos.z = t.transform.translation.z
            q = t.transform.rotation
            self.target_quat = q
        except Exception as e:
            rospy.logwarn(f"TF startup lookup failed: {e}")

        # Dynamic reconfigure
        self.config_initial = False
        self.dyn = DynServer(SliderConfig, self.on_reconfig)

        # status timer
        self.status_timer = rospy.Timer(
            rospy.Duration(0.1), self.on_status_timer)

    def pose_error(self):
        """Return (pos_err_mm, ang_err_deg) between current EE and target."""
        try:
            t = self.buf.lookup_transform(
                self.base_frame, self.ee_frame, rospy.Time(
                    0), rospy.Duration(0.05)
            )
            # position error
            dx = t.transform.translation.x - self.target_pos.x
            dy = t.transform.translation.y - self.target_pos.y
            dz = t.transform.translation.z - self.target_pos.z
            pos_err_mm = 1000.0 * math.sqrt(dx * dx + dy * dy + dz * dz)

            # angle error between quaternions
            q_cur = [t.transform.rotation.x, t.transform.rotation.y,
                     t.transform.rotation.z, t.transform.rotation.w]
            q_tgt = [self.target_quat.x, self.target_quat.y,
                     self.target_quat.z, self.target_quat.w]
            # delta angle = 2*acos(|dot(q1,q2)|)
            dot = abs(q_cur[0] * q_tgt[0] + q_cur[1] * q_tgt[1] +
                      q_cur[2] * q_tgt[2] + q_cur[3] * q_tgt[3])
            dot = max(min(dot, 1.0), -1.0)
            ang_err_deg = math.degrees(2.0 * math.acos(dot))
            return round(pos_err_mm, 2), round(ang_err_deg, 2)
        except Exception:
            return None, None

    def on_status_timer(self, _evt):
        pos_err_mm, ang_err_deg = self.pose_error()
        if pos_err_mm is None:
            return
        try:
            # Use current tolerances from the last cfg we saw; fall back if missing
            pos_tol_mm = getattr(self, "pos_tol_mm", 2.0)
            ang_tol_deg = getattr(self, "ang_tol_deg", 2.0)

            active = self.client.simple_state == actionlib.SimpleGoalState.ACTIVE

            at_goal = (pos_err_mm <= pos_tol_mm) and (
                ang_err_deg <= ang_tol_deg) and (not active)

            if self.robot_status != 10 * active + 1 * at_goal:
                self.robot_status = 10 * active + 1 * at_goal
                self.dyn.update_configuration({
                    "moving": bool(active),
                    "at_goal": bool(at_goal),
                })

        except Exception as e:
            rospy.logwarn_throttle(2.0, f"Status update failed: {e}")

    def on_reconfig(self, cfg, level):
        self.duration_s = cfg.duration_s
        # First time initialization
        if not self.config_initial:
            try:
                t = self.buf.lookup_transform(
                    self.base_frame, self.ee_frame, rospy.Time(0), rospy.Duration(1.0))
                x = t.transform.translation.x
                y = t.transform.translation.y
                z = t.transform.translation.z
                q = t.transform.rotation
                r, p, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
                cfg.x, cfg.y, cfg.z = round(x, 2), round(y, 2), round(z, 2)
                cfg.roll_deg = round(math.degrees(r), 2)
                cfg.pitch_deg = round(math.degrees(p), 2)
                cfg.yaw_deg = round(math.degrees(yaw), 2)
                self.config_initial = True
                rospy.loginfo("Completed the GUI initialization.")
            except Exception as e:
                rospy.logwarn(f"Initialization failed: {e}")
            return cfg

        key = (
            round(cfg.x, 3), round(cfg.y, 3), round(cfg.z, 3),
            round(cfg.roll_deg, 1), round(
                cfg.pitch_deg, 1), round(cfg.yaw_deg, 1),
            round(self.duration_s, 2),
            bool(cfg.gripper_open),
        )

        # Update targets from cfg (keep node state in sync)
        self.target_pos.x, self.target_pos.y, self.target_pos.z = key[0], key[1], key[2]
        qx, qy, qz, qw = quat_from_rpy_deg(key[3], key[4], key[5])
        self.target_quat = Quaternion(qx, qy, qz, qw)

        # Only toggle gripper if it changed
        try:
            if self._last_key is None or key[-1] != self._last_key[-1]:
                self.set_io(fun=1, pin=0, state=(0 if key[-1] else 1))
        except Exception as e:
            rospy.logwarn(f"SetIO failed: {e}")

        # If nothing changed (within rounding), skip sending a goal
        if key == self._last_key:
            return cfg
        # User is editing; pause status timer briefly
        self.send_goal(key[6])   # duration_s
        self._last_key = key
        return cfg

    def send_goal(self, duration_s):
        goal = FollowCartesianTrajectoryGoal()
        pt = CartesianTrajectoryPoint()
        pt.pose = Pose(self.target_pos, self.target_quat)
        pt.time_from_start = rospy.Duration(duration_s)
        goal.trajectory.points.append(pt)
        self.client.send_goal(goal)
        rospy.loginfo_throttle(1.0,
                               f"Goal: x={self.target_pos.x:.3f}, y={self.target_pos.y:.3f}, z={self.target_pos.z:.3f}, dur={duration_s:.2f}s")


if __name__ == "__main__":
    SliderMover()
    rospy.spin()
