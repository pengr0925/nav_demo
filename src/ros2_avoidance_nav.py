import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle: float) -> float:
    " 把角度归一化到 [-pi, pi]，否则 179° 和 -179° 这种情况会被误判成差很多 "
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def limit(value: float, min_value: float, max_value: float) -> float:
    "对速度、角速度做限幅，防止局部规划计算结果太大"
    return max(min(value, max_value), min_value)


@dataclass
class PoseData:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    q_x: float = 0.0
    q_y: float = 0.0
    q_z: float = 0.0
    q_w: float = 1.0
    mode: int = 1


class Ros2AvoidanceNavigator(Node):
    """ROS 2 local navigator usable in sim or on a robot.

    Inputs:
    - Odometry from `odom_topic`
    - PointCloud2 from `cloud_topic` or LaserScan from `scan_topic`

    Output:
    - Twist to `cmd_vel_topic`

    Main entrypoint:
    - navigate_to_pose(target_pose, should_continue, timeout)
    """

    def __init__(
        self,
        node_name: str = "ros2_avoidance_nav",
        odom_topic: str = "/odom",
        cmd_vel_topic: str = "/cmd_vel",
        cloud_topic: Optional[str] = "/point_cloud",
        scan_topic: Optional[str] = "/scan",
    ) -> None:
        super().__init__(node_name)

        self.cur_pose = PoseData() #当前机器人位姿
        self.pose_ready = False #是否已经收到过里程计
        self.latest_points = np.empty((0, 3), dtype=np.float32) #最新障碍点集合
        self.latest_points_stamp = 0.0 # 这些点什么时候收到的
        self.last_cmd = (0.0, 0.0, 0.0) #上一次发出去的速度，用来做平滑

        self.cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10) # 发布 Twist
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self._odom_cb, 10) # 订阅 /odom =pose + twist
        self.cloud_sub = None
        self.scan_sub = None

        if cloud_topic: # 可选订阅 /point_cloud
            self.cloud_sub = self.create_subscription(PointCloud2, cloud_topic, self._cloud_cb, 10)
        if scan_topic: # /scan
            self.scan_sub = self.create_subscription(LaserScan, scan_topic, self._scan_cb, 10)

        self.get_logger().info(
            f"navigator ready: odom={odom_topic}, cmd_vel={cmd_vel_topic}, "
            f"cloud={cloud_topic}, scan={scan_topic}"
        )

    def _odom_cb(self, msg: Odometry) -> None: # 位姿更新
        pose = msg.pose.pose
        self.cur_pose.x = pose.position.x
        self.cur_pose.y = pose.position.y
        self.cur_pose.z = pose.position.z
        self.cur_pose.q_x = pose.orientation.x
        self.cur_pose.q_y = pose.orientation.y
        self.cur_pose.q_z = pose.orientation.z
        self.cur_pose.q_w = pose.orientation.w
        self.pose_ready = True

    def _cloud_cb(self, msg: PointCloud2) -> None: # 障碍物数据更新
        try:
            points_iter = point_cloud2.read_points(
                msg,
                field_names=("x", "y", "z"),
                skip_nans=True,
            )
            points = np.asarray(list(points_iter), dtype=np.float32)
            if points.ndim == 1:
                points = points.reshape(-1, 3)
            self.latest_points = points
            self.latest_points_stamp = time.time()
        except Exception as exc:
            self.get_logger().warning(f"point cloud parse failed: {exc}")

    def _scan_cb(self, msg: LaserScan) -> None:
        """ 把 LaserScan 的极坐标数据 (range, angle) 转成笛卡尔坐标 (x, y, z=0) """
        angles = msg.angle_min + np.arange(len(msg.ranges), dtype=np.float32) * msg.angle_increment
        ranges = np.asarray(msg.ranges, dtype=np.float32)

        valid = np.isfinite(ranges)
        if msg.range_min > 0.0:
            valid &= ranges >= msg.range_min
        if msg.range_max > 0.0:
            valid &= ranges <= msg.range_max

        if not np.any(valid):
            self.latest_points = np.empty((0, 3), dtype=np.float32)
            self.latest_points_stamp = time.time()
            return

        r = ranges[valid]
        a = angles[valid]
        x = r * np.cos(a)
        y = r * np.sin(a)
        z = np.zeros_like(x, dtype=np.float32)
        self.latest_points = np.stack((x, y, z), axis=1).astype(np.float32)
        self.latest_points_stamp = time.time()

    def get_lidar_points(self, max_age_sec: float = 0.3) -> np.ndarray:
        if time.time() - self.latest_points_stamp > max_age_sec:
            return np.empty((0, 3), dtype=np.float32)
        return self.latest_points

    def reached_target(self, target_pose: PoseData, pos_tol: float = 0.20, yaw_tol: float = 0.30) -> bool:
        dx = target_pose.x - self.cur_pose.x
        dy = target_pose.y - self.cur_pose.y
        dist = math.sqrt(dx * dx + dy * dy)

        cur_yaw = quaternion_to_yaw(
            self.cur_pose.q_x,
            self.cur_pose.q_y,
            self.cur_pose.q_z,
            self.cur_pose.q_w,
        )
        target_yaw = quaternion_to_yaw(
            target_pose.q_x,
            target_pose.q_y,
            target_pose.q_z,
            target_pose.q_w,
        )
        yaw_error = abs(normalize_angle(target_yaw - cur_yaw))
        return dist < pos_tol and yaw_error < yaw_tol

    def compute_goal_force(self, target_pose: PoseData):
        """ 计算从当前位姿指向目标位姿的“吸引力方向”，输出是机器人坐标系下的一个 2D 单位向量"""
        dx_map = target_pose.x - self.cur_pose.x
        dy_map = target_pose.y - self.cur_pose.y
        dist = math.sqrt(dx_map * dx_map + dy_map * dy_map)

        if dist < 1e-6:
            return np.array([0.0, 0.0], dtype=np.float32), 0.0

        cur_yaw = quaternion_to_yaw(
            self.cur_pose.q_x,
            self.cur_pose.q_y,
            self.cur_pose.q_z,
            self.cur_pose.q_w,
        )
        goal_angle_map = math.atan2(dy_map, dx_map)
        goal_angle_body = normalize_angle(goal_angle_map - cur_yaw)
        return np.array([math.cos(goal_angle_body), math.sin(goal_angle_body)], dtype=np.float32), dist

    def compute_obstacle_force(self, points: np.ndarray) -> np.ndarray:
        """对每个障碍物计算一个“斥力”"""
        if points is None or len(points) == 0:
            return np.array([0.0, 0.0], dtype=np.float32)

        points = np.asarray(points)
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        mask = (
            (x > 0.05) & (x < 2.0) &
            (np.abs(y) < 1.2) &
            (z > -0.4) & (z < 1.2)
        )
        obs = points[mask]
        if len(obs) == 0:
            return np.array([0.0, 0.0], dtype=np.float32)

        force = np.array([0.0, 0.0], dtype=np.float32)
        safe_dist = 0.8
        influence_dist = 1.5
        k_rep = 0.8

        for px, py, _pz in obs:
            d = math.sqrt(px * px + py * py)
            if d < 1e-3:
                continue
            if d < influence_dist:
                strength = k_rep * (1.0 / d - 1.0 / influence_dist) / (d * d)
                direction = np.array([-px / d, -py / d], dtype=np.float32)
                force += strength * direction
                if d < safe_dist:
                    force += 0.5 * direction

        norm = np.linalg.norm(force)
        if norm > 1.0:
            force = force / norm
        return force

    def front_emergency_stop(self) -> bool:
        """只看机器人前方很小一块区域，只要这里面有点，就立刻判定前方危险。"""
        points = self.get_lidar_points()
        if points is None or len(points) == 0:
            return False

        points = np.asarray(points)
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        mask = (
            (x > 0.05) & (x < 0.45) &
            (np.abs(y) < 0.35) &
            (z > -0.3) & (z < 1.0)
        )
        return bool(np.any(mask))

    def local_planner_apf(self, target_pose: PoseData):
        """ APF 只适合局部避障，不适合复杂全局路径规划 """
        goal_force, dist_to_goal = self.compute_goal_force(target_pose)
        obstacle_force = self.compute_obstacle_force(self.get_lidar_points())

        total_force = 1.0 * goal_force + 1.2 * obstacle_force
        norm = np.linalg.norm(total_force)
        if norm < 1e-6:
            return 0.0, 0.0, 0.0

        total_force = total_force / norm
        max_vx = 0.30
        max_vy = 0.20
        max_wz = 0.50
        speed_scale = limit(dist_to_goal, 0.1, 1.0)

        vx = max_vx * speed_scale * total_force[0]
        vy = max_vy * speed_scale * total_force[1]

        cur_yaw = quaternion_to_yaw(
            self.cur_pose.q_x,
            self.cur_pose.q_y,
            self.cur_pose.q_z,
            self.cur_pose.q_w,
        )
        dx_map = target_pose.x - self.cur_pose.x
        dy_map = target_pose.y - self.cur_pose.y
        desired_yaw = math.atan2(dy_map, dx_map)
        yaw_error = normalize_angle(desired_yaw - cur_yaw)
        wz = limit(1.0 * yaw_error, -max_wz, max_wz)

        return (
            limit(vx, -0.20, 0.30),
            limit(vy, -0.20, 0.20),
            limit(wz, -0.50, 0.50),
        )

    def send_velocity(self, vx: float, vy: float, wz: float) -> None:

        vx = limit(vx, -0.20, 0.30)
        vy = limit(vy, -0.20, 0.20)
        wz = limit(wz, -0.50, 0.50)

        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg) # push到 cmd_vel
        self.last_cmd = (vx, vy, wz)

    def pose_nav_with_avoidance(
        self,
        target_pose: PoseData,
        should_continue: Callable[[], bool],
        timeout: float = 120.0,
    ) -> bool:
        start_time = time.time()
        arrived_count = 0
        emergency_stop_count = 0

        while should_continue():
            elapsed = time.time() - start_time
            if elapsed > timeout:
                self.get_logger().warning("navigation timeout")
                self.send_velocity(0.0, 0.0, 0.0)
                return False

            if not self.pose_ready:
                self.send_velocity(0.0, 0.0, 0.0)
                time.sleep(0.05)
                continue

            points = self.get_lidar_points()

            if self.reached_target(target_pose, pos_tol=0.20, yaw_tol=0.30):
                arrived_count += 1
                self.send_velocity(0.0, 0.0, 0.0)
                if arrived_count >= 5: # 如果连续 5 次都满足 reached_target()，才真正判定到达
                    self.get_logger().info("arrived target pose")
                    return True
                time.sleep(0.05)
                continue
            arrived_count = 0

            if points is None or len(points) == 0: # 如果没有接收到点云，就原地等待
                self.get_logger().warning("no fresh lidar points, hold position")
                self.send_velocity(0.0, 0.0, 0.0)
                time.sleep(0.05)
                continue

            if self.front_emergency_stop():
                emergency_stop_count += 1
                self.send_velocity(0.0, 0.0, 0.0)
                if emergency_stop_count > 40:
                    self.get_logger().warning("emergency stop persisted too long")
                    return False
                time.sleep(0.1)
                continue
            emergency_stop_count = 0

            vx, vy, wz = self.local_planner_apf(target_pose) # 计算速度

            # 速度平滑
            last_vx, last_vy, last_wz = self.last_cmd
            alpha = 0.35
            vx = alpha * vx + (1.0 - alpha) * last_vx
            vy = alpha * vy + (1.0 - alpha) * last_vy
            wz = alpha * wz + (1.0 - alpha) * last_wz

            # 离目标很近时再减速，避免冲过头
            dx = target_pose.x - self.cur_pose.x
            dy = target_pose.y - self.cur_pose.y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 0.5:
                vx *= 0.5
                vy *= 0.5
                wz *= 0.7

            # 最后发速度并 sleep 50ms，形成 20Hz 控制循环
            self.send_velocity(vx, vy, wz)
            time.sleep(0.05)

        self.send_velocity(0.0, 0.0, 0.0)
        return False


class Ros2AvoidanceRuntime:
    """Helper to embed the ROS 2 navigator into a non-ROS script."""

    def __init__(
        self,
        odom_topic: str = "/odom",
        cmd_vel_topic: str = "/cmd_vel",
        cloud_topic: Optional[str] = "/point_cloud",
        scan_topic: Optional[str] = "/scan",
    ) -> None:
        if not rclpy.ok():
            rclpy.init(args=None)

        self.node = Ros2AvoidanceNavigator(
            odom_topic=odom_topic,
            cmd_vel_topic=cmd_vel_topic,
            cloud_topic=cloud_topic,
            scan_topic=scan_topic,
        )
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.spin_thread.start()

    def navigate_to_pose(
        self,
        target_pose: PoseData,
        should_continue: Callable[[], bool],
        timeout: float = 120.0,
    ) -> bool:
        return self.node.pose_nav_with_avoidance(target_pose, should_continue, timeout)

    def shutdown(self) -> None:
        try:
            self.node.send_velocity(0.0, 0.0, 0.0)
        except Exception:
            pass

        self.executor.shutdown()
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
