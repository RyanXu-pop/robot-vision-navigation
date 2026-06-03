#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
cloud_nav_demo_ui.py

云端导航栈雏形（图形化巡航 Demo）：
- 在 Windows / 本机运行，不需要真实机器人
- 通过 MQTT 向 UI 发送虚拟位姿和导航目标
- 用表格展示巡航路点，按钮控制开始/停止

用法：
    cd rosConPanel-mqtt
    python cloud_nav_demo_ui.py

依赖：
    pip install paho-mqtt pyyaml PySide6
"""

import json
import time
from dataclasses import dataclass
from typing import List, Optional

import yaml
import paho.mqtt.client as mqtt

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)
from PySide6.QtCore import Qt, QTimer


@dataclass
class Waypoint:
    name: str
    x: float
    y: float
    yaw: float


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

    return host, port, username, password, goal_topic, pose_topic


class CloudNavDemoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cloud Navigation Demo (巡航云端导航雏形)")
        self.resize(720, 480)

        self.host, self.port, self.username, self.password, self.goal_topic, self.pose_topic = load_mqtt_config()

        self.client = mqtt.Client()
        if self.username and self.password:
            self.client.username_pw_set(self.username, self.password)
        self.client.connect(self.host, self.port, keepalive=60)
        self.client.loop_start()

        self.waypoints: List[Waypoint] = [
            Waypoint("起点", 0.0, 0.0, 0.0),
            Waypoint("A 区", 2.0, 1.0, 45.0),
            Waypoint("B 区", 4.0, 1.5, 0.0),
            Waypoint("C 区", 4.5, -1.0, -90.0),
            Waypoint("D 区", 1.5, -1.5, 180.0),
        ]

        self.current_segment_index: int = 0  # segment: wp[i] -> wp[i+1]
        self.segment_start_time: Optional[float] = None
        self.segment_duration: float = 6.0  # 每段运动 6 秒
        self.running: bool = False

        self.timer = QTimer(self)
        self.timer.setInterval(100)  # 100 ms
        self.timer.timeout.connect(self.on_timer)

        self._setup_ui()

    # ---------------- UI ----------------
    def _setup_ui(self):
        central = QWidget(self)
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        # 顶部 MQTT 信息
        self.label_mqtt = QLabel(
            f"MQTT: {self.host}:{self.port} | goal: {self.goal_topic} | pose: {self.pose_topic}"
        )
        self.label_mqtt.setWordWrap(True)
        main_layout.addWidget(self.label_mqtt)

        # 路点表格
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["名称", "X", "Y", "Yaw(度)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 4):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self._refresh_table()
        main_layout.addWidget(self.table, stretch=1)

        # 控制按钮
        btn_layout = QHBoxLayout()
        self.button_start = QPushButton("开始巡航")
        self.button_stop = QPushButton("停止")
        self.button_stop.setEnabled(False)

        self.button_start.clicked.connect(self.start_cruise)
        self.button_stop.clicked.connect(self.stop_cruise)

        btn_layout.addWidget(self.button_start)
        btn_layout.addWidget(self.button_stop)
        btn_layout.addStretch(1)

        main_layout.addLayout(btn_layout)

        # 状态栏
        self.label_status = QLabel("状态: 就绪。编辑表格中的路点，然后点击“开始巡航”。")
        self.label_status.setWordWrap(True)
        main_layout.addWidget(self.label_status)

    def _refresh_table(self):
        self.table.setRowCount(len(self.waypoints))
        for row, wp in enumerate(self.waypoints):
            self.table.setItem(row, 0, QTableWidgetItem(wp.name))
            self.table.setItem(row, 1, QTableWidgetItem(f"{wp.x:.2f}"))
            self.table.setItem(row, 2, QTableWidgetItem(f"{wp.y:.2f}"))
            self.table.setItem(row, 3, QTableWidgetItem(f"{wp.yaw:.1f}"))

    def _read_waypoints_from_table(self):
        wps: List[Waypoint] = []
        for row in range(self.table.rowCount()):
            name_item = self.table.item(row, 0)
            x_item = self.table.item(row, 1)
            y_item = self.table.item(row, 2)
            yaw_item = self.table.item(row, 3)
            if not name_item or not x_item or not y_item or not yaw_item:
                continue
            try:
                name = name_item.text().strip() or f"WP{row}"
                x = float(x_item.text())
                y = float(y_item.text())
                yaw = float(yaw_item.text())
                wps.append(Waypoint(name, x, y, yaw))
            except ValueError:
                continue
        if len(wps) >= 2:
            self.waypoints = wps

    # --------------- MQTT 发送 ---------------
    def publish_goal(self, wp: Waypoint):
        payload = {"x": wp.x, "y": wp.y, "yaw": wp.yaw}
        self.client.publish(self.goal_topic, json.dumps(payload))
        self.label_status.setText(
            f"状态: 已发送目标 {wp.name} ({wp.x:.2f}, {wp.y:.2f}, yaw={wp.yaw:.1f})"
        )

    def publish_pose(self, x: float, y: float, angle: float):
        payload = {"x": x, "y": y, "z": 0.0, "angle": angle}
        self.client.publish(self.pose_topic, json.dumps(payload))

    # --------------- 巡航控制 ---------------
    def start_cruise(self):
        self._read_waypoints_from_table()
        if len(self.waypoints) < 2:
            self.label_status.setText("状态: 至少需要两个路点才能巡航。")
            return

        self.current_segment_index = 0
        self.segment_start_time = time.time()
        self.running = True

        # 发送初始位置
        start_wp = self.waypoints[0]
        self.publish_pose(start_wp.x, start_wp.y, start_wp.yaw)

        self.button_start.setEnabled(False)
        self.button_stop.setEnabled(True)
        self.table.setEnabled(False)

        self.label_status.setText("状态: 巡航已启动，正在前往下一个路点……")
        self.timer.start()

    def stop_cruise(self):
        self.running = False
        self.timer.stop()
        self.button_start.setEnabled(True)
        self.button_stop.setEnabled(False)
        self.table.setEnabled(True)
        self.label_status.setText("状态: 巡航已停止。")

    def on_timer(self):
        if not self.running or self.segment_start_time is None:
            return

        now = time.time()
        t = (now - self.segment_start_time) / self.segment_duration

        start_wp = self.waypoints[self.current_segment_index]
        next_index = (self.current_segment_index + 1) % len(self.waypoints)
        end_wp = self.waypoints[next_index]

        if t >= 1.0:
            # 结束当前段，发送终点位姿，并切换到下一段
            self.publish_pose(end_wp.x, end_wp.y, end_wp.yaw)
            self.current_segment_index = next_index
            self.segment_start_time = time.time()
            # 在新段开始时发送导航目标
            self.publish_goal(end_wp)
            return

        # 插值当前位置
        x = start_wp.x + (end_wp.x - start_wp.x) * t
        y = start_wp.y + (end_wp.y - start_wp.y) * t
        angle = start_wp.yaw + (end_wp.yaw - start_wp.yaw) * t

        self.publish_pose(x, y, angle)

    def closeEvent(self, event):
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass
        event.accept()


def main():
    app = QApplication([])
    win = CloudNavDemoWindow()
    win.show()
    app.exec()


if __name__ == "__main__":
    main()


