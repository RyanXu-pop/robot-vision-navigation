#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
cloud_nav_demo.py

云端导航栈雏形（本地演示版）：
- 在 Windows / 本地电脑上运行，不需要真实机器人
- 读取 config.yaml 中的 MQTT 配置
- 模拟“云端导航任务编排”，按照一组巡航路点循环发布导航目标
- 同时在 MQTT pose 主题上发布虚拟位姿，让 UI 看起来像机器人在移动

用法：
    1. 先启动 UI（可选）：python main.py
    2. 另开终端运行：python cloud_nav_demo.py
       → UI 的地图上会看到虚拟机器人沿着预设路点巡航

依赖：
    pip install paho-mqtt pyyaml
"""

import json
import math
import time
from dataclasses import dataclass
from typing import List

import yaml
import paho.mqtt.client as mqtt


@dataclass
class Waypoint:
    name: str
    x: float
    y: float
    yaw: float


# 演示巡航路点（可按需改成你的场景）
DEMO_WAYPOINTS: List[Waypoint] = [
    Waypoint("起点", 0.0, 0.0, 0.0),
    Waypoint("A 区", 2.0, 1.0, 45.0),
    Waypoint("B 区", 4.0, 1.5, 0.0),
    Waypoint("C 区", 4.5, -1.0, -90.0),
    Waypoint("D 区", 1.5, -1.5, 180.0),
]


def load_mqtt_config(path: str = "config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mqtt_cfg = cfg.get("mqtt", {})
    host = mqtt_cfg.get("host", "localhost")
    port = mqtt_cfg.get("port", 1883)
    username = mqtt_cfg.get("username")
    password = mqtt_cfg.get("password")
    topics = mqtt_cfg.get("topics", {})

    goal_topic = topics.get("goal", "robot/goal")
    pose_topic = topics.get("pose", "robot/pose")
    voltage_topic = topics.get("voltage")

    return host, port, username, password, goal_topic, pose_topic, voltage_topic


def publish_goal(client: mqtt.Client, topic: str, waypoint: Waypoint):
    payload = {
        "x": waypoint.x,
        "y": waypoint.y,
        "yaw": waypoint.yaw,
    }
    client.publish(topic, json.dumps(payload))
    print(f"[GOAL] 已发布巡航目标：{waypoint.name} -> ({waypoint.x:.2f}, {waypoint.y:.2f}, yaw={waypoint.yaw:.1f})")


def publish_pose(client: mqtt.Client, topic: str, x: float, y: float, angle: float):
    payload = {
        "x": x,
        "y": y,
        "z": 0.0,
        "angle": angle,
    }
    client.publish(topic, json.dumps(payload))


def simulate_motion(client: mqtt.Client, pose_topic: str, start: Waypoint, end: Waypoint, duration: float = 6.0):
    """在 UI 上模拟机器人从 start 运动到 end"""
    steps = max(10, int(duration * 10))
    for i in range(steps + 1):
        t = i / steps
        x = start.x + (end.x - start.x) * t
        y = start.y + (end.y - start.y) * t
        angle = start.yaw + (end.yaw - start.yaw) * t
        publish_pose(client, pose_topic, x, y, angle)
        time.sleep(duration / steps)


def main():
    host, port, username, password, goal_topic, pose_topic, voltage_topic = load_mqtt_config()
    print(f"[INFO] 连接到 MQTT {host}:{port}")
    print(f"[INFO] goal_topic={goal_topic}, pose_topic={pose_topic}")

    client = mqtt.Client()
    if username and password:
        client.username_pw_set(username, password)
    client.connect(host, port, keepalive=60)
    client.loop_start()

    try:
        # 初始位置
        current_wp = DEMO_WAYPOINTS[0]
        publish_pose(client, pose_topic, current_wp.x, current_wp.y, current_wp.yaw)
        print("[INFO] 云端巡航 demo 已启动，按 Ctrl+C 结束。\n")

        while True:
            for idx in range(1, len(DEMO_WAYPOINTS)):
                target = DEMO_WAYPOINTS[idx]
                publish_goal(client, goal_topic, target)
                simulate_motion(client, pose_topic, current_wp, target, duration=6.0)
                current_wp = target

            # 回到起点
            target = DEMO_WAYPOINTS[0]
            publish_goal(client, goal_topic, target)
            simulate_motion(client, pose_topic, current_wp, target, duration=6.0)
            current_wp = target

            print("[INFO] 已完成一轮巡航，稍作停顿后继续...")
            time.sleep(2.0)

    except KeyboardInterrupt:
        print("\n[INFO] 收到中断信号，停止巡航 demo")
    finally:
        client.loop_stop()
        client.disconnect()
        print("[INFO] MQTT 已断开")


if __name__ == "__main__":
    main()


