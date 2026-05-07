import sys
import json
import time
import math
import threading
import numpy as np
from dataclasses import dataclass

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.rpc.client import Client
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

# the topic of Unitree SDK
SLAM_INFO_TOPIC = "rt/slam_info"  # currentPose
SLAM_KEY_INFO_TOPIC = "rt/slam_key_info"

TEST_SERVICE_NAME = "slam_operate"
TEST_API_VERSION = "1.0.0.1"

ROBOT_API_ID_STOP_NODE = 1901 # Stop the SLAM node
ROBOT_API_ID_START_MAPPING_PL = 1801  # start mapping
ROBOT_API_ID_END_MAPPING_PL = 1802 # end & save map
ROBOT_API_ID_START_RELOCATION_PL = 1804
ROBOT_API_ID_POSE_NAV_PL = 1102 # Navigate to the target pose.
ROBOT_API_ID_PAUSE_NAV = 1201
ROBOT_API_ID_RESUME_NAV = 1202


def quaternion_to_yaw(qx, qy, qz, qw):
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def limit(value, min_value, max_value):
    return max(min(value, max_value), min_value)


@dataclass
class PoseData:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    q_x: float = 0.0
    q_y: float = 0.0
    q_z: float = 0.0
    q_w: float = 1.0 # quaternion
    mode: int = 1

    def to_json_str(self) -> str:
        data = {
            "data": {
                "targetPose": {
                    "x": self.x,
                    "y": self.y,
                    "z": self.z,
                    "q_x": self.q_x,
                    "q_y": self.q_y,
                    "q_z": self.q_z,
                    "q_w": self.q_w,
                },
                "mode": self.mode,
            }
        }
        return json.dumps(data, indent=4)

    def print_info(self):
        print(
            f"x:{self.x} y:{self.y} z:{self.z} "
            f"q_x:{self.q_x} q_y:{self.q_y} q_z:{self.q_z} q_w:{self.q_w}"
        )


class SlamClient(Client):
    def __init__(self):
        super().__init__(TEST_SERVICE_NAME, False)

        self.cur_pose = PoseData()
        self.pose_list = []
        self.is_arrived = False
        self.thread_control = False
        self.task_thread = None

        self.latest_points = np.empty((0, 3))  # point cloud cache

        self.sub_slam_info = ChannelSubscriber(SLAM_INFO_TOPIC, String_)
        self.sub_slam_info.Init(self.slam_info_handler, 1)

        self.sub_slam_key_info = ChannelSubscriber(SLAM_KEY_INFO_TOPIC, String_)
        self.sub_slam_key_info.Init(self.slam_key_info_handler, 1)

        print("*********************** Unitree SLAM Python Demo ***********************")
        print("s: Start mapping")
        print("e: End mapping")
        print("r: Start relocation")
        print("a: Add current pose to task list")
        print("g: Execute task list")
        print("c: Clear task list")
        print("p: Pause navigation")
        print("u: Resume navigation")
        print("other key: Stop SLAM")
        print("Ctrl+C: Exit")

    def init_client(self):
        self._SetApiVerson(TEST_API_VERSION)

        self._RegistApi(ROBOT_API_ID_POSE_NAV_PL, 0)
        self._RegistApi(ROBOT_API_ID_PAUSE_NAV, 0)
        self._RegistApi(ROBOT_API_ID_RESUME_NAV, 0)
        self._RegistApi(ROBOT_API_ID_STOP_NODE, 0)
        self._RegistApi(ROBOT_API_ID_START_MAPPING_PL, 0)
        self._RegistApi(ROBOT_API_ID_END_MAPPING_PL, 0)
        self._RegistApi(ROBOT_API_ID_START_RELOCATION_PL, 0)

    def call_api(self, api_id: int, parameter: str):
        data = self.Call(api_id, parameter)
        print(f"api_id: {api_id}")
        print(f"parameter: {parameter}")
        print(f"data: {data}")
        return data

    def slam_info_handler(self, message):
        try:
            json_data = json.loads(message.data)
        except Exception as e:
            print(f"slam_info json parse error: {e}")
            return

        if json_data.get("errorCode", 0) != 0:
            print(json_data.get("info", "unknown slam_info error"))
            return

        if json_data.get("type") == "pos_info":
            pose = json_data["data"]["currentPose"]
            self.cur_pose.x = pose["x"]
            self.cur_pose.y = pose["y"]
            self.cur_pose.z = pose["z"]
            self.cur_pose.q_x = pose["q_x"]
            self.cur_pose.q_y = pose["q_y"]
            self.cur_pose.q_z = pose["q_z"]
            self.cur_pose.q_w = pose["q_w"]

    def slam_key_info_handler(self, message):
        try:
            json_data = json.loads(message.data)
        except Exception as e:
            print(f"slam_key_info json parse error: {e}")
            return

        if json_data.get("errorCode", 0) != 0:
            print(json_data.get("info", "unknown slam_key_info error"))
            return

        if json_data.get("type") == "task_result":
            self.is_arrived = json_data["data"]["is_arrived"]
            target_name = json_data["data"].get("targetNodeName", "")

            if self.is_arrived:
                print(f"I arrived {target_name}")
            else:
                print(f"I not arrived {target_name}, please help me.")

    def stop_node(self):
        parameter = json.dumps({"data": {}})
        self.call_api(ROBOT_API_ID_STOP_NODE, parameter)

    def start_mapping(self):
        parameter = json.dumps({"data": {"slam_type": "indoor"}})
        self.call_api(ROBOT_API_ID_START_MAPPING_PL, parameter)

    def end_mapping(self):
        parameter = json.dumps({"data": {"address": "/home/unitree/test.pcd"}})
        self.call_api(ROBOT_API_ID_END_MAPPING_PL, parameter)

    def relocation(self):
        parameter = json.dumps({
            "data": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "q_x": 0.0,
                "q_y": 0.0,
                "q_z": 0.0,
                "q_w": 1.0,
                "address": "/home/unitree/test.pcd",
            }
        })
        self.call_api(ROBOT_API_ID_START_RELOCATION_PL, parameter)

    def pose_nav(self, pose: PoseData): # pose is target pose=(x,y,z,q_x,q_y,q_z,q_w) in Map coordinate
        self.is_arrived = False
        self.call_api(ROBOT_API_ID_POSE_NAV_PL, pose.to_json_str())

        while not self.is_arrived and self.thread_control:
            time.sleep(0.005)

    def pause_nav(self):
        parameter = json.dumps({"data": {}})
        self.call_api(ROBOT_API_ID_PAUSE_NAV, parameter)

    def resume_nav(self):
        parameter = json.dumps({"data": {}})
        self.call_api(ROBOT_API_ID_RESUME_NAV, parameter)

    def reached_target(self, target_pose: PoseData, pos_tol=0.25, yaw_tol=0.35): # pos_tol (m), yaw_tol (o)
        dx = target_pose.x - self.cur_pose.x
        dy = target_pose.y - self.cur_pose.y
        dist = math.sqrt(dx * dx + dy * dy)

        cur_yaw = quaternion_to_yaw(
            self.cur_pose.q_x,
            self.cur_pose.q_y,
            self.cur_pose.q_z,
            self.cur_pose.q_w
        )

        target_yaw = quaternion_to_yaw(
            target_pose.q_x,
            target_pose.q_y,
            target_pose.q_z,
            target_pose.q_w
        )

        yaw_error = abs(normalize_angle(target_yaw - cur_yaw))

        return dist < pos_tol and yaw_error < yaw_tol

    def get_lidar_points(self):
        """
        TODO：返回机器人坐标系下的点云，格式为 N x 3:
        [
            [x1, y1, z1],
            [x2, y2, z2],
            ...
        ]

        注意：这里现在只是占位。
        后面你需要订阅 G1 的雷达点云话题，然后更新 self.latest_points。
        """
        return self.latest_points

    def compute_goal_force(self, target_pose: PoseData):
        dx_map = target_pose.x - self.cur_pose.x
        dy_map = target_pose.y - self.cur_pose.y

        dist = math.sqrt(dx_map * dx_map + dy_map * dy_map)

        if dist < 1e-6:
            return np.array([0.0, 0.0]), 0.0

        cur_yaw = quaternion_to_yaw(
            self.cur_pose.q_x,
            self.cur_pose.q_y,
            self.cur_pose.q_z,
            self.cur_pose.q_w
        )

        goal_angle_map = math.atan2(dy_map, dx_map)
        goal_angle_body = normalize_angle(goal_angle_map - cur_yaw)

        force_body = np.array([
            math.cos(goal_angle_body),
            math.sin(goal_angle_body)
        ])

        return force_body, dist

    def compute_obstacle_force(self, points):
        """
        points: the point cloud of obstacle
        人工势场法中的障碍物排斥力。
        假设点云坐标系为机器人自身坐标系：
        x > 0 表示机器人前方
        y > 0 表示机器人左侧
        """

        if points is None or len(points) == 0:
            return np.array([0.0, 0.0])

        points = np.asarray(points)

        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        # 只关注机器人前方一定范围内的障碍物
        mask = (
                (x > 0.05) & (x < 2.0) &
                (np.abs(y) < 1.2) &
                (z > -0.4) & (z < 1.2)
        )

        obs = points[mask]

        if len(obs) == 0:
            return np.array([0.0, 0.0])

        force = np.array([0.0, 0.0])

        safe_dist = 0.8
        influence_dist = 1.5
        k_rep = 0.8 # Sensitivity to obstacles: the smaller the value, the higher the sensitivity

        for p in obs:
            px, py = p[0], p[1]
            d = math.sqrt(px * px + py * py)

            if d < 1e-3:
                continue

            if d < influence_dist:
                strength = k_rep * (1.0 / d - 1.0 / influence_dist) / (d * d)
                direction = np.array([-px / d, -py / d])
                force += strength * direction

                if d < safe_dist:
                    force += 0.5 * direction

        norm = np.linalg.norm(force)
        if norm > 1.0:
            force = force / norm

        return force

    def front_emergency_stop(self):
        """
        前方极近距离急停判断。
        """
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

        return np.any(mask)

    def local_planner_apf(self, target_pose: PoseData):
        """
        人工势场法局部规划器。
        输出机器人坐标系下的速度命令 vx, vy, wz。
        """

        goal_force, dist_to_goal = self.compute_goal_force(target_pose)
        points = self.get_lidar_points()
        obstacle_force = self.compute_obstacle_force(points)

        k_goal = 1.0
        k_obs = 1.2

        total_force = k_goal * goal_force + k_obs * obstacle_force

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
            self.cur_pose.q_w
        )

        dx_map = target_pose.x - self.cur_pose.x
        dy_map = target_pose.y - self.cur_pose.y
        desired_yaw = math.atan2(dy_map, dx_map)

        yaw_error = normalize_angle(desired_yaw - cur_yaw)
        wz = limit(1.0 * yaw_error, -max_wz, max_wz)

        vx = limit(vx, -0.20, 0.30)
        vy = limit(vy, -0.20, 0.20)
        wz = limit(wz, -0.50, 0.50)

        return vx, vy, wz

    def send_velocity(self, vx, vy, wz):
        """
        TODO: 这里必须替换成 G1 实际可用的速度控制接口。

        例如可能是：
            self.loco_client.Move(vx, vy, wz)
        或者：
            self.sport_client.Move(vx, vy, wz)

        当前这里只打印，不会真正控制机器人。
        """
        print(f"cmd_vel: vx={vx:.3f}, vy={vy:.3f}, wz={wz:.3f}")

    def pose_nav_with_avoidance(self, target_pose: PoseData, timeout=120.0):
        """
        自己实现的避障导航。
        target_pose 是地图坐标系下的目标位姿。
        """

        start_time = time.time()

        while self.thread_control:
            if self.reached_target(target_pose):
                print("Arrived target pose.")
                self.send_velocity(0.0, 0.0, 0.0)
                return True

            if time.time() - start_time > timeout:
                print("Navigation timeout.")
                self.send_velocity(0.0, 0.0, 0.0)
                return False

            if self.front_emergency_stop():
                print("Emergency obstacle detected. Stop.")
                self.send_velocity(0.0, 0.0, 0.0)
                time.sleep(0.1)
                continue

            vx, vy, wz = self.local_planner_apf(target_pose)
            self.send_velocity(vx, vy, wz)

            time.sleep(0.05)

        self.send_velocity(0.0, 0.0, 0.0)
        return False


    def task_loop(self):
        self.thread_control = True
        print(f"task list num: {len(self.pose_list)}")

        while self.thread_control and len(self.pose_list) > 0:
            for pose in list(self.pose_list):
                if not self.thread_control:
                    break
                self.pose_nav(pose)
                # self.pose_nav_with_avoidance(pose)

            self.pose_list.reverse()

    def task_thread_run(self):
        self.task_thread_stop()
        self.task_thread = threading.Thread(target=self.task_loop, daemon=True)
        self.task_thread.start()

    def task_thread_stop(self):
        self.thread_control = False
        if self.task_thread is not None and self.task_thread.is_alive():
            self.task_thread.join(timeout=2.0)

    def key_execute(self):
        while True:
            key = input("Input key: ").strip()

            if key == "s":
                self.start_mapping()
            elif key == "e":
                self.end_mapping()
            elif key == "r":
                self.relocation()
            elif key == "a":
                self.pose_list.append(PoseData(
                    x=self.cur_pose.x,
                    y=self.cur_pose.y,
                    z=self.cur_pose.z,
                    q_x=self.cur_pose.q_x,
                    q_y=self.cur_pose.q_y,
                    q_z=self.cur_pose.q_z,
                    q_w=self.cur_pose.q_w,
                    mode=self.cur_pose.mode,
                ))
                self.cur_pose.print_info()
            elif key == "g":
                self.task_thread_run()
            elif key == "c":
                self.pose_list.clear()
                print("Clear task list")
            elif key == "p":
                self.pause_nav()
            elif key == "u":
                self.resume_nav()
            else:
                self.task_thread_stop()
                self.stop_node()


def main():
    if len(sys.argv) < 2:
        print(f"Usage: python3 {sys.argv[0]} networkInterface")
        sys.exit(-1)

    network_interface = sys.argv[1]

    ChannelFactoryInitialize(0, network_interface)

    client = SlamClient() # create a client
    client.init_client() # regist
    client.SetTimeout(10.0) #

    try:
        client.key_execute()
    except KeyboardInterrupt:
        print("Exit.")
    finally:
        client.task_thread_stop()
        client.stop_node()


if __name__ == "__main__":
    main()