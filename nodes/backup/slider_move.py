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

        self._stream = False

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

        # # Streaming timer
        # self.timer = rospy.Timer(rospy.Duration(0.2), self.on_timer)

    # def on_timer(self, _evt):
    #     if self._stream:
    #         self.send_goal(self.duration_s)

    def on_reconfig(self, cfg, level):
        self._stream = cfg.stream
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

        # Update pose from sliders
        self.target_pos.x = cfg.x
        self.target_pos.y = cfg.y
        self.target_pos.z = cfg.z
        qx, qy, qz, qw = quat_from_rpy_deg(
            cfg.roll_deg, cfg.pitch_deg, cfg.yaw_deg)
        self.target_quat = Quaternion(qx, qy, qz, qw)

        # Gripper toggle via SetIO (pin 0 example)
        try:
            state = 0 if cfg.gripper_open else 1  # open=True->0, close=False->1
            self.set_io(fun=1, pin=0, state=state)
        except Exception as e:
            rospy.logwarn(f"SetIO failed: {e}")
        self.send_goal(self.duration_s)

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
