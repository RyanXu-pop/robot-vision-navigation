#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bev_planner_demo.py

轻量级 BEV/占用图 + 云端规划 Demo：
- 订阅 MQTT 摄像头话题（可用 test_camera_mqtt_publisher.py 提供数据）或直接使用本机摄像头
- 对画面下半部分做一个近似的俯视投影（透视变换），构造“地面局部 BEV”
- 在 BEV 占用栅格上执行 BFS，从“机器人附近”到“前方”规划路径
- 将规划路径发布到 mqtt.topics.cloud_path，UI 会在地图上叠加蓝色路径

依赖：
    pip install paho-mqtt pyyaml opencv-python numpy

使用方式：
    1. 运行 UI：python main.py
    2. （可选）运行摄像头模拟：python test_camera_mqtt_publisher.py
    3. 运行本脚本：python bev_planner_demo.py
"""

import argparse
import json
import threading
import time
from collections import deque
from typing import Dict, Tuple, List, Optional

import cv2
import numpy as np
import yaml
import paho.mqtt.client as mqtt


def load_config(path: str = "config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mqtt_cfg = cfg.get("mqtt", {})
    cameras = cfg.get("cameras", []) or []
    params = cfg.get("params", {})
    map_bounds = params.get("map_bounds", [-10, 10, -10, 10])
    topics = mqtt_cfg.get("topics", {})
    return {
        "host": mqtt_cfg.get("host", "localhost"),
        "port": mqtt_cfg.get("port", 1883),
        "username": mqtt_cfg.get("username"),
        "password": mqtt_cfg.get("password"),
        "camera_topics": [(cam.get("id", f"cam_{idx}"), cam.get("mqtt_topic"))
                          for idx, cam in enumerate(cameras) if cam.get("mqtt_topic")],
        "cloud_path_topic": topics.get("cloud_path", "robot/cloud_path"),
        "map_bounds": map_bounds
    }


class BevPlannerDemo:
    def __init__(self, use_webcam: bool = False, webcam_index: int = 0, disable_mqtt: bool = False):
        self.cfg = load_config()
        self.grid_size = 60
        self.occupancy_threshold = 0.45
        self.latest_frames: Dict[str, np.ndarray] = {}
        self.lock = threading.Lock()
        self.use_webcam = use_webcam
        self.webcam_index = webcam_index
        self.cap: Optional[cv2.VideoCapture] = None
        # 缓存 BEV 透视变换矩阵：输入分辨率 -> 变换矩阵
        self._bev_M_cache: Dict[Tuple[int, int], np.ndarray] = {}

        self.mqtt_enabled = not disable_mqtt
        self.client = mqtt.Client()
        if self.cfg["username"] and self.cfg["password"]:
            self.client.username_pw_set(self.cfg["username"], self.cfg["password"])
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    # MQTT callbacks -------------------------------------------------
    def on_connect(self, client, userdata, flags, rc):
        if not self.mqtt_enabled:
            return
        if rc == 0:
            print(f"[INFO] 已连接 MQTT {self.cfg['host']}:{self.cfg['port']}")
            for cam_id, topic in self.cfg["camera_topics"]:
                client.subscribe(topic)
                print(f"[INFO] 订阅摄像头 {cam_id}: {topic}")
        else:
            print(f"[ERROR] MQTT 连接失败，返回码 {rc}")

    def on_message(self, client, userdata, msg):
        # 将 JPEG 解码成 OpenCV 图像
        if not self.mqtt_enabled:
            return
        try:
            data = np.frombuffer(msg.payload, dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if frame is None:
                return
            cam_id = next((cid for cid, topic in self.cfg["camera_topics"] if topic == msg.topic), None)
            if cam_id:
                with self.lock:
                    self.latest_frames[cam_id] = frame
        except Exception as e:
            print(f"[WARN] 解码摄像头帧失败: {e}")

    # Occupancy grid & planning --------------------------------------
    def get_bev_transform(self, frame_shape) -> np.ndarray:
        """
        根据输入图像尺寸构造一个近似的 BEV 透视变换矩阵。
        这里用一个固定梯形：
            - 底边：整幅图的最底部（靠近机器人）
            - 顶边：图像中间偏下的一段（远处路面）
        目的是把“地面区域”拉成一个 grid_size x grid_size 的俯视网格。
        """
        h, w = frame_shape[:2]
        key = (h, w)
        if key in self._bev_M_cache:
            return self._bev_M_cache[key]

        # 归一化坐标下的梯形（根据经验值，可在后续放到 config 里微调）
        top_y = 0.55
        bottom_y = 0.95
        top_margin = 0.25
        src_norm = np.array([
            [top_margin,        top_y],    # 左上
            [1.0 - top_margin,  top_y],    # 右上
            [1.0,               bottom_y], # 右下
            [0.0,               bottom_y], # 左下
        ], dtype=np.float32)
        src = np.stack([src_norm[:, 0] * w, src_norm[:, 1] * h], axis=1).astype(np.float32)

        dst = np.array([
            [0, 0],
            [self.grid_size - 1, 0],
            [self.grid_size - 1, self.grid_size - 1],
            [0, self.grid_size - 1],
        ], dtype=np.float32)

        M = cv2.getPerspectiveTransform(src, dst)
        self._bev_M_cache[key] = M
        return M
    def build_occupancy_grid(self) -> Optional[np.ndarray]:
        with self.lock:
            frames = list(self.latest_frames.values())
        if not frames:
            return None

        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # 1) 对画面下半部分做一个近似的俯视投影（只关注地面区域）
            M = self.get_bev_transform(gray.shape)
            bev = cv2.warpPerspective(gray, M, (self.grid_size, self.grid_size))
            # 2) 在 BEV 上提取边缘，作为占用概率
            edges = cv2.Canny(bev, 60, 120)
            edges = cv2.GaussianBlur(edges, (3, 3), 0)
            norm = edges / 255.0
            grid = np.maximum(grid, norm)

        grid = cv2.GaussianBlur(grid, (5, 5), 0)
        return np.clip(grid, 0.0, 1.0)

    def plan_path(self, occupancy: np.ndarray) -> List[Tuple[int, int]]:
        grid = (occupancy > self.occupancy_threshold).astype(np.uint8)
        # 起点：靠近机器人脚下（底部中间稍往上，避免边界）
        start = (self.grid_size - 3, self.grid_size // 2)
        # 终点：前方某一行（顶部中间）
        goal = (2, self.grid_size // 2)

        if grid[start] == 1:
            grid[start] = 0
        if grid[goal] == 1:
            grid[goal] = 0

        neighbors = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        cost = {start: 0}
        came_from = {}
        queue = deque([start])

        while queue:
            current = queue.popleft()
            if current == goal:
                break
            for dx, dy in neighbors:
                nx, ny = current[0] + dx, current[1] + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and grid[nx, ny] == 0:
                    if (nx, ny) not in cost:
                        cost[(nx, ny)] = cost[current] + 1
                        came_from[(nx, ny)] = current
                        queue.append((nx, ny))

        if goal not in came_from:
            return []

        path = [goal]
        cur = goal
        while cur != start:
            cur = came_from[cur]
            path.append(cur)
        path.reverse()
        return path

    def grid_to_world(self, cell: Tuple[int, int]) -> Tuple[float, float]:
        min_x, max_x, min_y, max_y = self.cfg["map_bounds"]
        i, j = cell
        x = min_x + (j / (self.grid_size - 1)) * (max_x - min_x)
        # 行 0 对应 max_y，行 grid_size-1 对应 min_y
        y = max_y - (i / (self.grid_size - 1)) * (max_y - min_y)
        return float(x), float(y)

    def publish_path(self, path_cells: List[Tuple[int, int]]):
        world_path = [{"x": x, "y": y} for (x, y) in map(self.grid_to_world, path_cells)]
        payload = json.dumps({"path": world_path})
        self.client.publish(self.cfg["cloud_path_topic"], payload)
        print(f"[PATH] 已发布路径，点数: {len(world_path)}")

    def maybe_start_webcam(self):
        if not self.use_webcam:
            return
        self.cap = cv2.VideoCapture(self.webcam_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开本地摄像头 (index={self.webcam_index})")
        print(f"[INFO] 正在使用本地摄像头 index={self.webcam_index} 作为输入")

    def fetch_webcam_frame(self):
        if not self.cap:
            return
        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("[WARN] 读取摄像头帧失败")
            return
        with self.lock:
            self.latest_frames["webcam"] = frame

    def display_debug(self, grid: np.ndarray, path: List[Tuple[int, int]]):
        debug_img = (1.0 - grid) * 255
        debug_img = cv2.cvtColor(debug_img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        h, w = debug_img.shape[:2]
        # 路径用蓝色画出来
        for (i, j) in path:
            debug_img[i, j] = (255, 0, 0)
        # 起点/终点用不同颜色标出来，便于解释
        if path:
            start = path[0]
            goal = path[-1]
            cv2.circle(debug_img, (start[1], start[0]), 2, (0, 255, 0), -1)  # 起点：绿点
            cv2.circle(debug_img, (goal[1], goal[0]), 2, (0, 0, 255), -1)   # 终点：红点
        cv2.imshow("BEV Planner Debug (Top-Down Occupancy)", cv2.resize(debug_img, (360, 360)))
        cv2.waitKey(1)

    def run(self):
        if self.mqtt_enabled and self.cfg["camera_topics"]:
            try:
                self.client.connect(self.cfg["host"], self.cfg["port"], 60)
                self.client.loop_start()
                print("[INFO] BEV planner demo 已启动 (MQTT 模式)，按 Ctrl+C 退出")
            except Exception as e:
                print(f"[WARN] MQTT 连接失败 ({e})，将转为离线模式")
                self.mqtt_enabled = False
        else:
            self.mqtt_enabled = False

        if self.use_webcam:
            self.maybe_start_webcam()

        try:
            while True:
                if self.use_webcam:
                    self.fetch_webcam_frame()
                grid = self.build_occupancy_grid()
                if grid is None:
                    print("[INFO] 尚未收到摄像头帧，等待中...")
                    time.sleep(0.5)
                    continue
                path = self.plan_path(grid)
                if not path:
                    print("[WARN] 当前占用图上未找到可行路径")
                else:
                    if self.mqtt_enabled:
                        self.publish_path(path)
                    self.display_debug(grid, path)

                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n[INFO] demo 结束")
        finally:
            if self.mqtt_enabled:
                self.client.loop_stop()
                self.client.disconnect()
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="轻量级 BEV/占用图 + 云端规划 Demo")
    parser.add_argument("--webcam", action="store_true", help="直接使用本机摄像头作为输入（无需 MQTT 摄像头数据）")
    parser.add_argument("--webcam-index", type=int, default=0, help="本机摄像头 index，默认 0")
    parser.add_argument("--disable-mqtt", action="store_true", help="不发布 MQTT 路径（纯离线演示）")
    args = parser.parse_args()

    BevPlannerDemo(
        use_webcam=args.webcam,
        webcam_index=args.webcam_index,
        disable_mqtt=args.disable_mqtt
    ).run()


