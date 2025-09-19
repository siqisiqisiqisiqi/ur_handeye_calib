#!/usr/bin/env python3

import sys
import unittest
import os

current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)

import rospy
import actionlib
import geometry_msgs.msg as geometry_msgs
from cartesian_control_msgs.msg import (
    FollowCartesianTrajectoryAction,
    FollowCartesianTrajectoryGoal,
    CartesianTrajectoryPoint,
)
import tf2_ros
import tf.transformations as tft
from ur_msgs.srv import SetIO

from src.util import euler_to_quaternion


class TrajectoryClient(unittest.TestCase):
    """Small trajectory client to test a joint trajectory"""

    def __init__(self):
        rospy.init_node("test_move")

        self.cartesian_trajectory_controller = "forward_cartesian_traj_controller"

        # Init robot IO set
        rospy.wait_for_service('/ur_hardware_interface/set_io')
        # soft gripper service initilization
        self.set_io = rospy.ServiceProxy(
            '/ur_hardware_interface/set_io', SetIO)
        # change the configuration of the gripper to open
        self.set_io(fun=1, pin=0, state=0)

        # tf_tree to get the end effector position
        self.buf = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        lis = tf2_ros.TransformListener(self.buf)

        # Init the configuration of the robot: there is a -400 mm offset
        self.home = geometry_msgs.Vector3(-0.05, -0.70, 0.1)
        # RX, RY, RZ in degrees
        euler_angles = (0, 180, 0)
        q = euler_to_quaternion(*euler_angles)  # X, Y, Z, W
        self.orientation = geometry_msgs.Quaternion(
            q[0], q[1], q[2], q[3])  # ()radian

        self.rate = rospy.Rate(10)

    def initiate_cartesian_trajectory(self):
        self.trajectory_client = actionlib.SimpleActionClient(
            "{}/follow_cartesian_trajectory".format(
                self.cartesian_trajectory_controller),
            FollowCartesianTrajectoryAction,
        )

        # Wait for action server to be ready
        timeout = rospy.Duration(5)
        if not self.trajectory_client.wait_for_server(timeout):
            rospy.logerr("Could not reach controller action server.")
            sys.exit(-1)

    def go_home(self):
        goal = FollowCartesianTrajectoryGoal()

        pose_list = [
            geometry_msgs.Pose(self.home, self.orientation),
        ]
        duration_list = [5.0] * len(pose_list)
        for i, pose in enumerate(pose_list):
            point = CartesianTrajectoryPoint()
            point.pose = pose
            point.time_from_start = rospy.Duration(duration_list[i])
            goal.trajectory.points.append(point)

        self.trajectory_client.send_goal(goal)

        # self.trajectory_client.wait_for_result()
        # result = self.trajectory_client.get_result()
        # rospy.loginfo(
        #     "Trajectory execution finished in state {}".format(result.error_code))

    def run(self):
        self.initiate_cartesian_trajectory()
        rospy.sleep(2)
        self.go_home()
        while not rospy.is_shutdown():
            t = self.buf.lookup_transform(
                "base", "tool0_controller", rospy.Time(0), rospy.Duration(1.0))

            x = t.transform.translation.x
            y = t.transform.translation.y
            z = t.transform.translation.z

            q = t.transform.rotation
            roll, pitch, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])

            # rospy.loginfo(
            #     f"robot position is x: {x:.2f}, y:{y:.2f}, z:{z:.2f}")
            # rospy.loginfo(
            #     f"robot Euler is roll: {roll:.3f}, yaw: {yaw:.3f}, pitch {pitch:.3f}")
            self.rate.sleep()


if __name__ == "__main__":
    client = TrajectoryClient()
    client.run()
