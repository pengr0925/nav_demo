import os
import sys
import json
import time
import math
import signal
import threading
import faulthandler
import numpy as np

from dataclasses import dataclass

from ros2_avoidance_nav import PoseData, Ros2AvoidanceRuntime





LOG_PREFIX = "[slam-debug]"


def log(msg):
    print(f"{LOG_PREFIX} {msg}", flush=True)


def install_fault_handlers():
    faulthandler.enable(all_threads=True)
    for sig in (signal.SIGSEGV, signal.SIGABRT, signal.SIGBUS, signal.SIGILL, signal.SIGFPE):
        try:
            faulthandler.register(sig, all_threads=True, chain=True)
        except Exception:
            pass


def dump_runtime_env():
    log(f"python = {sys.executable}")
    log(f"argv = {sys.argv}")
    log(f"cwd = {os.getcwd()}")
    log(f"PYTHONPATH = {os.environ.get('PYTHONPATH')}")
    log(f"LD_LIBRARY_PATH = {os.environ.get('LD_LIBRARY_PATH')}")
    log(f"CYCLONEDDS_URI = {os.environ.get('CYCLONEDDS_URI')}")
    log(f"RMW_IMPLEMENTATION = {os.environ.get('RMW_IMPLEMENTATION')}")
    log(f"PYDEVD_USE_CYTHON = {os.environ.get('PYDEVD_USE_CYTHON')}")
    log(f"PYDEVD_USE_FRAME_EVAL = {os.environ.get('PYDEVD_USE_FRAME_EVAL')}")


def step(name, fn, *args, **kwargs):
    log(f"BEGIN {name}")
    result = fn(*args, **kwargs)
    log(f"END   {name}")
    return result


def load_unitree_sdk():
    import unitree_sdk2py

    log(f"unitree_sdk2py = {unitree_sdk2py.__file__}")

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.rpc.client import Client
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_

    return ChannelFactoryInitialize, ChannelSubscriber, Client, String_


SLAM_INFO_TOPIC = "rt/slam_info"
SLAM_KEY_INFO_TOPIC = "rt/slam_key_info"

# rt/lowstate                         #读取底层机器人状态
# rt/sportmodestate                   #读取高层运动状态
# rt/odostate                         #读取里程计/位姿状态
# rt/utlidar/cloud_livox_mid360       #读取 G1 雷达点云
# rt/utlidar/imu                      #读取雷达 IMU
# rt/dex3/left/state                  #读取左灵巧手状态
# rt/dex3/right/state                 #读取右灵巧手状态

TEST_SERVICE_NAME = "slam_operate"
TEST_API_VERSION = "1.0.0.1"

ROBOT_API_ID_STOP_NODE = 1901
ROBOT_API_ID_START_MAPPING_PL = 1801
ROBOT_API_ID_END_MAPPING_PL = 1802
ROBOT_API_ID_START_RELOCATION_PL = 1804
ROBOT_API_ID_POSE_NAV_PL = 1102
ROBOT_API_ID_PAUSE_NAV = 1201
ROBOT_API_ID_RESUME_NAV = 1202


Map_Address = "/home/unitree/PR/test.pcd"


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
class PoseData:  # the robot
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    q_x: float = 0.0
    q_y: float = 0.0
    q_z: float = 0.0
    q_w: float = 1.0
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
        log(
            f"pose x:{self.x} y:{self.y} z:{self.z} "
            f"q_x:{self.q_x} q_y:{self.q_y} q_z:{self.q_z} q_w:{self.q_w}"
        )


def build_slam_client_class(Client, ChannelSubscriber, String_):
    class SlamClient(Client):
        def __init__(self):
            log("SlamClient.__init__ enter")
            super().__init__(TEST_SERVICE_NAME, False)
            log("SlamClient.__init__ super().__init__ done")

            self.cur_pose = PoseData()
            self.pose_list = []
            self.is_arrived = False
            self.thread_control = False
            self.task_thread = None
            self.latest_points = np.empty((0, 3))

            log("creating sub_slam_info")
            self.sub_slam_info = ChannelSubscriber(SLAM_INFO_TOPIC, String_)
            log("created sub_slam_info")
            # Continuously receive the robot's current pose
            step("sub_slam_info.Init", self.sub_slam_info.Init, self.slam_info_handler, 1)

            log("creating sub_slam_key_info")
            self.sub_slam_key_info = ChannelSubscriber(SLAM_KEY_INFO_TOPIC, String_)
            log("created sub_slam_key_info")
            # Receive navigation task results
            step("sub_slam_key_info.Init", self.sub_slam_key_info.Init, self.slam_key_info_handler, 1)

            log("SlamClient.__init__ finished")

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

            self.avoidance_nav = Ros2AvoidanceRuntime(
                odom_topic="/odom",
                cmd_vel_topic="/cmd_vel",
                cloud_topic="/point_cloud",
                scan_topic="/scan",
            )

        def init_client(self):
            log("init_client enter")
            self._SetApiVerson(TEST_API_VERSION)
            self._RegistApi(ROBOT_API_ID_POSE_NAV_PL, 0)
            self._RegistApi(ROBOT_API_ID_PAUSE_NAV, 0)
            self._RegistApi(ROBOT_API_ID_RESUME_NAV, 0)
            self._RegistApi(ROBOT_API_ID_STOP_NODE, 0)
            self._RegistApi(ROBOT_API_ID_START_MAPPING_PL, 0)
            self._RegistApi(ROBOT_API_ID_END_MAPPING_PL, 0)
            self._RegistApi(ROBOT_API_ID_START_RELOCATION_PL, 0)
            log("init_client done")

        def call_api(self, api_id: int, parameter: str):
            log(f"call_api start api_id={api_id}")
            data = self._Call(api_id, parameter)
            log(f"call_api done api_id={api_id}")
            print(f"api_id: {api_id}")
            print(f"parameter: {parameter}")
            print(f"data: {data}")
            return data

        def slam_info_handler(self, message):
            try:
                json_data = json.loads(message.data)
            except Exception as e:
                log(f"slam_info json parse error: {e}")
                return

            if json_data.get("errorCode", 0) != 0:
                log(json_data.get("info", "unknown slam_info error"))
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
                log(f"slam_key_info json parse error: {e}")
                return

            if json_data.get("errorCode", 0) != 0:
                log(json_data.get("info", "unknown slam_key_info error"))
                return

            if json_data.get("type") == "task_result":
                self.is_arrived = json_data["data"]["is_arrived"]
                target_name = json_data["data"].get("targetNodeName", "")

                if self.is_arrived:
                    log(f"I arrived {target_name}")
                else:
                    log(f"I not arrived {target_name}, please help me.")

        def stop_node(self):
            parameter = json.dumps({"data": {}})
            return self.call_api(ROBOT_API_ID_STOP_NODE, parameter)

        def start_mapping(self):
            parameter = json.dumps({"data": {"slam_type": "indoor"}})
            return self.call_api(ROBOT_API_ID_START_MAPPING_PL, parameter)

        def end_mapping(self):
            parameter = json.dumps({"data": {"address": Map_Address}})
            return self.call_api(ROBOT_API_ID_END_MAPPING_PL, parameter)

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
                    "address": Map_Address,
                }
            })
            return self.call_api(ROBOT_API_ID_START_RELOCATION_PL, parameter)

        def pose_nav(self, pose: PoseData):
            self.is_arrived = False
            self.call_api(ROBOT_API_ID_POSE_NAV_PL, pose.to_json_str())

            while not self.is_arrived and self.thread_control:
                time.sleep(0.005)

        def pause_nav(self):
            parameter = json.dumps({"data": {}})
            return self.call_api(ROBOT_API_ID_PAUSE_NAV, parameter)

        def resume_nav(self):
            parameter = json.dumps({"data": {}})
            return self.call_api(ROBOT_API_ID_RESUME_NAV, parameter)

        def reached_target(self, target_pose: PoseData, pos_tol=0.25, yaw_tol=0.35):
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

        def get_lidar_points(self):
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
                self.cur_pose.q_w,
            )

            goal_angle_map = math.atan2(dy_map, dx_map)
            goal_angle_body = normalize_angle(goal_angle_map - cur_yaw)

            force_body = np.array([
                math.cos(goal_angle_body),
                math.sin(goal_angle_body),
            ])
            return force_body, dist

        def compute_obstacle_force(self, points):
            if points is None or len(points) == 0:
                return np.array([0.0, 0.0])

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
                return np.array([0.0, 0.0])

            force = np.array([0.0, 0.0])
            safe_dist = 0.8
            influence_dist = 1.5
            k_rep = 0.8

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
                self.cur_pose.q_w,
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
            log(f"cmd_vel: vx={vx:.3f}, vy={vy:.3f}, wz={wz:.3f}")

        def pose_nav_with_avoidance(self, target_pose: PoseData, timeout=120.0):
            start_time = time.time()

            while self.thread_control:
                if self.reached_target(target_pose):
                    log("Arrived target pose.")
                    self.send_velocity(0.0, 0.0, 0.0)
                    return True

                if time.time() - start_time > timeout:
                    log("Navigation timeout.")
                    self.send_velocity(0.0, 0.0, 0.0)
                    return False

                if self.front_emergency_stop():
                    log("Emergency obstacle detected. Stop.")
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
            log(f"task list num: {len(self.pose_list)}")

            while self.thread_control and len(self.pose_list) > 0:
                for pose in list(self.pose_list):
                    if not self.thread_control:
                        break
                    self.pose_nav(pose)
                    # self.avoidance_nav.navigate_to_pose(
                    #     PoseData(
                    #         x=pose.x,
                    #         y=pose.y,
                    #         z=pose.z,
                    #         q_x=pose.q_x,
                    #         q_y=pose.q_y,
                    #         q_z=pose.q_z,
                    #         q_w=pose.q_w,
                    #         mode=pose.mode,
                    #     ),
                    #     should_continue=lambda: self.thread_control,
                    #     timeout=120.0,
                    # )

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
                elif key == "a": # add target pose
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
                    log("Clear task list")
                elif key == "p":
                    self.pause_nav()
                elif key == "u":
                    self.resume_nav()
                else:
                    self.task_thread_stop()
                    self.stop_node()

    return SlamClient


def main():
    install_fault_handlers()
    dump_runtime_env()

    if len(sys.argv) < 2:
        print(f"Usage: python3 {sys.argv[0]} networkInterface")
        sys.exit(-1)

    network_interface = sys.argv[1]
    log(f"network_interface = {network_interface}")

    ChannelFactoryInitialize, ChannelSubscriber, Client, String_ = step(
        "load_unitree_sdk",
        load_unitree_sdk,
    )

    step("ChannelFactoryInitialize", ChannelFactoryInitialize, 0, network_interface) # Initialize the SDK2 communication environment

    SlamClient = build_slam_client_class(Client, ChannelSubscriber, String_)

    client = step("SlamClient()", SlamClient)
    step("client.init_client", client.init_client)
    step("client.SetTimeout", client.SetTimeout, 10.0)

    try:
        step("client.key_execute", client.key_execute)
    except KeyboardInterrupt:
        log("Exit by KeyboardInterrupt.")
    finally:
        try:
            step("client.task_thread_stop", client.task_thread_stop)
        except Exception as e:
            log(f"task_thread_stop failed: {e}")

        try:
            step("client.avoidance_nav.shutdown", client.avoidance_nav.shutdown)
        except Exception as e:
            log(f"avoidance_nav.shutdown failed: {e}")

        try:
            step("client.stop_node", client.stop_node)
        except Exception as e:
            log(f"stop_node failed: {e}")


if __name__ == "__main__":
    main()
