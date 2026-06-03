#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pointcloud_analyzer_ui.py

简单的“点云分析”小工具，用于演示：
- 选择一张图片
- 调用单目深度模型估计深度
- 生成 3D 点云并弹出可旋转的 3D 视图
- 在界面中显示一些基础“解读”信息（深度分布等）

依赖：
    pip install opencv-python torch torchvision timm matplotlib PySide6

使用方式：
    cd rosConPanel-mqtt
    python pointcloud_analyzer_ui.py

说明：
- 深度估计 & 点云构建逻辑复用自 demo_3d_from_camera.py
- 本工具定位为“研究演示版点云分析软件”，方便你向他人展示从图片到 3D 场景的流程
"""

import sys
import os

import cv2
import numpy as np
import torch

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QFileDialog,
    QTextEdit,
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt

from demo_3d_from_camera import (
    load_midas_model,
    estimate_depth,
    build_point_cloud,
    show_point_cloud_matplotlib,
)


class PointCloudAnalyzer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image → Depth → 3D Point Cloud Analyzer")
        self.resize(1000, 700)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.midas, self.midas_transform = load_midas_model(device=self.device)

        self.current_image_path: str | None = None
        self.current_image_bgr: np.ndarray | None = None

        self._setup_ui()

    def _setup_ui(self):
        central = QWidget(self)
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(8)

        # 顶部按钮区域
        top_layout = QHBoxLayout()
        self.button_select = QPushButton("选择图片")
        self.button_select.clicked.connect(self.on_select_image)

        self.button_generate = QPushButton("生成 3D 点云")
        self.button_generate.setEnabled(False)
        self.button_generate.clicked.connect(self.on_generate_pointcloud)

        self.label_path = QLabel("未选择图片")
        self.label_path.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        top_layout.addWidget(self.button_select)
        top_layout.addWidget(self.button_generate)
        top_layout.addWidget(self.label_path, stretch=1)

        # 中间：左侧图像预览，右侧分析结果
        middle_layout = QHBoxLayout()
        middle_layout.setSpacing(8)

        self.image_label = QLabel("图片预览")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 300)
        self.image_label.setStyleSheet(
            "QLabel { border: 1px solid #cccccc; background-color: #f8f8f8; }"
        )

        self.text_analysis = QTextEdit()
        self.text_analysis.setReadOnly(True)
        self.text_analysis.setPlaceholderText("在这里显示深度/点云的基础分析结果……")

        middle_layout.addWidget(self.image_label, stretch=3)
        middle_layout.addWidget(self.text_analysis, stretch=2)

        main_layout.addLayout(top_layout)
        main_layout.addLayout(middle_layout)

        hint_label = QLabel(
            "提示：\n"
            "1. 点击“选择图片”，加载一张场景照片（室内/走廊/桌面效果更明显）。\n"
            "2. 点击“生成 3D 点云”，将弹出一个可旋转的 3D 点云窗口，并在右侧显示深度分布统计。\n"
        )
        hint_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        main_layout.addWidget(hint_label)

    def on_select_image(self):
        """选择一张图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择一张图片",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All Files (*)",
        )
        if not file_path:
            return

        img_bgr = cv2.imread(file_path)
        if img_bgr is None:
            self.label_path.setText("无法读取图片")
            self.button_generate.setEnabled(False)
            return

        self.current_image_path = file_path
        self.current_image_bgr = img_bgr

        self.label_path.setText(os.path.basename(file_path))
        self.button_generate.setEnabled(True)

        # 显示预览（缩放适配 label）
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        qimg = QImage(img_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pix)

        self.text_analysis.clear()
        self.text_analysis.append("已加载图片：{}\n".format(os.path.basename(file_path)))

    def on_generate_pointcloud(self):
        """对当前图片进行深度估计并生成点云"""
        if self.current_image_bgr is None:
            self.text_analysis.setPlainText("请先选择一张图片。")
            return

        frame = self.current_image_bgr
        h, w = frame.shape[:2]

        self.text_analysis.append(f"图像尺寸: {w}x{h}")
        self.text_analysis.append("开始进行单目深度估计……")

        depth = estimate_depth(self.midas, self.midas_transform, frame, device=self.device)

        # 基本统计
        depth_min = float(np.min(depth))
        depth_max = float(np.max(depth))
        depth_mean = float(np.mean(depth))
        depth_std = float(np.std(depth))

        self.text_analysis.append(
            "深度统计（归一化 0~1）：\n"
            f"  最小值: {depth_min:.3f}\n"
            f"  最大值: {depth_max:.3f}\n"
            f"  均值:   {depth_mean:.3f}\n"
            f"  方差:   {depth_std:.3f}\n"
        )

        self.text_analysis.append("构建点云并弹出 3D 视图……")

        points, colors = build_point_cloud(frame, depth, downsample=4)

        self.text_analysis.append(f"点云点数: {points.shape[0]}")
        self.text_analysis.append("提示：可以在 3D 窗口中拖动旋转，观察场景的立体结构。\n")

        # 弹出 3D 点云窗口
        show_point_cloud_matplotlib(points, colors)


def main():
    app = QApplication(sys.argv)
    win = PointCloudAnalyzer()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()


