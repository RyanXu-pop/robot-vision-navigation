#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bev_planner_demo_ui.py

本机摄像头 + 轻量级 BEV / 占用栅格 + 局部路径规划 的图形化 Demo。

功能：
- 左侧：实时摄像头画面预览
- 中间：占用栅格（BEV）+ 规划路径（蓝色线）
- 右侧：对当前占用图和 planner 的文字解读（障碍比例、路径长度、是否直线等）

用途（汇报用话术）：
- 说明"仅用普通摄像头，在云端可以构建局部占用网格，并在其上进行路径规划"
- 这是特斯拉/自动驾驶那种 BEV/占用网络 的一个简化、本机 demo 版本

运行：
    cd rosConPanel-mqtt
    python bev_planner_demo_ui.py

依赖：
    pip install opencv-python numpy PySide6 torch torchvision timm
"""

# 使用 HuggingFace 默认主站
# 如果需要使用镜像，请手动设置环境变量 HF_ENDPOINT
import os

import math
from collections import deque
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QAction
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QInputDialog,
    QMessageBox,
)



class BevPlannerUI(QMainWindow):
    def __init__(self, webcam_index: int = 0):
        super().__init__()
        self.setWindowTitle("BEV / 占用栅格 + Planner 演示 (本机摄像头)")
        self.resize(1200, 600)

        self.webcam_index = webcam_index
        self.cap = cv2.VideoCapture(self.webcam_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 index={self.webcam_index}")

        # BEV / 占用图参数
        self.grid_size = 80
        self.occupancy_threshold = 0.45
        # 缓存 BEV 透视变换矩阵：输入分辨率 -> 矩阵
        self._bev_M_cache: dict[tuple[int, int], np.ndarray] = {}

        # 模型相关：是否启用 MiDaS 深度模型（GPU 优先）
        self.use_model = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.midas = None
        self.midas_transform = None


        self._setup_ui()
        self._setup_menu()

        # 定时器：周期性抓图 + 规划
        self.timer = QTimer(self)
        self.timer.setInterval(150)  # 约 6~7Hz
        self.timer.timeout.connect(self.update_frame_and_plan)
        self.timer.start()

    # ---------------- UI ----------------
    def _setup_ui(self):
        central = QWidget(self)
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # 左：摄像头预览
        left_layout = QVBoxLayout()
        self.label_cam = QLabel("摄像头预览")
        self.label_cam.setAlignment(Qt.AlignCenter)
        self.label_cam.setMinimumSize(380, 280)
        self.label_cam.setStyleSheet("QLabel { border:1px solid #ccc; background:#111; }")
        left_layout.addWidget(self.label_cam)

        cam_hint = QLabel("左侧：来自本机摄像头的实时画面\n"
                          "建议拍摄“走廊/桌面/房间一角”等有明显前后层次的场景。")
        cam_hint.setWordWrap(True)
        left_layout.addWidget(cam_hint)

        # 中：BEV / 占用栅格 + 路径
        mid_layout = QVBoxLayout()
        self.label_bev = QLabel("占用栅格 + 规划路径")
        self.label_bev.setAlignment(Qt.AlignCenter)
        self.label_bev.setMinimumSize(380, 280)
        self.label_bev.setStyleSheet("QLabel { border:1px solid #ccc; background:#fff; }")
        mid_layout.addWidget(self.label_bev)

        bev_hint = QLabel(
            "中间：对画面下半部分做一个近似俯视投影（BEV），只保留“地面区域”。\n"
            "在这个 BEV 网格上检测边缘/纹理，生成占用栅格（障碍=深色），"
            "再用 BFS 找到底部→顶部的一条可行路径（蓝线）。"
        )
        bev_hint.setWordWrap(True)
        mid_layout.addWidget(bev_hint)

        # 右：文字解读
        right_layout = QVBoxLayout()
        self.text_info = QTextEdit()
        self.text_info.setReadOnly(True)
        self.text_info.setPlaceholderText("在这里显示 planner 和占用网格的解读……")
        right_layout.addWidget(self.text_info)

        desc = QLabel(
            "右侧：\n"
            "- 障碍比例：占用网格中被视为障碍的格子占比\n"
            "- 路径长度：规划路径经过的格子数\n"
            "- 直线程度：路径是否接近直线（弯折越多说明环境越复杂）\n"
            "- 失败情况：当无法从底部走到顶部时，说明当前视野被“障碍”完全挡住\n"
        )
        desc.setWordWrap(True)
        right_layout.addWidget(desc)

        main_layout.addLayout(left_layout, stretch=3)
        main_layout.addLayout(mid_layout, stretch=3)
        main_layout.addLayout(right_layout, stretch=4)

    def _setup_menu(self):
        """顶部菜单：允许用户随时切换摄像头 index，并切换经典/模型模式"""
        menubar = self.menuBar()
        cam_menu = menubar.addMenu("摄像头")

        act_select = QAction("选择摄像头…", self)
        act_select.triggered.connect(self.on_select_camera)
        cam_menu.addAction(act_select)

        mode_menu = menubar.addMenu("模式")
        self.act_mode_classic = QAction("经典几何模式（CPU）", self, checkable=True)
        self.act_mode_model = QAction("深度模型模式（MiDaS + GPU）", self, checkable=True)
        self.act_mode_classic.setChecked(True)

        self.act_mode_classic.triggered.connect(self.on_set_classic_mode)
        self.act_mode_model.triggered.connect(self.on_set_model_mode)

        mode_menu.addAction(self.act_mode_classic)
        mode_menu.addAction(self.act_mode_model)

    # ---------------- 摄像头选择 ----------------
    def scan_available_cameras(self, max_index: int = 10) -> list[int]:
        indices: list[int] = []
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                indices.append(idx)
                cap.release()
        return indices

    def on_select_camera(self):
        """弹出对话框选择摄像头 index，并重新打开 VideoCapture。"""
        avail = self.scan_available_cameras()
        if not avail:
            QMessageBox.warning(self, "摄像头", "未检测到可用摄像头。")
            return

        items = [str(i) for i in avail]
        current = str(self.webcam_index) if self.webcam_index in avail else items[0]
        idx, ok = QInputDialog.getItem(
            self,
            "选择摄像头",
            "请选择要使用的摄像头索引（例如 0=笔记本内置，1=手机虚拟摄像头）：",
            items,
            items.index(current),
            False,
        )
        if not ok:
            return
        try:
            new_index = int(idx)
        except ValueError:
            return
        if new_index == self.webcam_index:
            QMessageBox.information(self, "摄像头", f"当前已使用摄像头 index={new_index}。")
            return

        new_cap = cv2.VideoCapture(new_index, cv2.CAP_DSHOW)
        if not new_cap.isOpened():
            QMessageBox.critical(self, "摄像头", f"无法打开摄像头 index={new_index}。")
            new_cap.release()
            return

        # 切换成功：关闭旧摄像头
        if self.cap:
            self.cap.release()
        self.cap = new_cap
        self.webcam_index = new_index
        # 清空透视矩阵缓存（分辨率可能变化）
        self._bev_M_cache.clear()
        QMessageBox.information(self, "摄像头", f"已切换到摄像头 index={new_index}。")

    # ---------------- 模式切换 & 模型加载 ----------------
    def on_set_classic_mode(self):
        self.use_model = False
        self.act_mode_classic.setChecked(True)
        self.act_mode_model.setChecked(False)
        QMessageBox.information(self, "模式切换", "已切换到【经典几何模式】（CPU Canny + 透视 BEV）。")

    def on_set_model_mode(self):
        # 懒加载 MiDaS 模型
        if self.midas is None or self.midas_transform is None:
            try:
                self.load_midas_model()
            except Exception as e:
                QMessageBox.critical(self, "模型加载失败", f"无法加载 MiDaS 模型：{e}")
                # 回退到经典模式
                self.use_model = False
                self.act_mode_classic.setChecked(True)
                self.act_mode_model.setChecked(False)
                return

        self.use_model = True
        self.act_mode_classic.setChecked(False)
        self.act_mode_model.setChecked(True)
        QMessageBox.information(
            self,
            "模式切换",
            f"已切换到【深度模型模式】（MiDaS，设备: {self.device}）。\n"
            f"路径规划仍然是同一套 BFS，只是占用栅格来自深度网络。",
        )

    def load_midas_model(self):
        """通过 torch.hub 加载 MiDaS 模型（与 demo_3d_from_camera 复用思路）"""
        print(f"[MiDaS] 使用设备: {self.device}")
        print("[MiDaS] 正在通过 torch.hub 加载 MiDaS 深度模型（首次可能较慢）...")
        model_type = "DPT_Hybrid"
        midas = torch.hub.load("intel-isl/MiDaS", model_type)
        midas.to(self.device)
        midas.eval()

        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if "DPT" in model_type:
            transform = transforms.dpt_transform
        else:
            transform = transforms.small_transform

        self.midas = midas
        self.midas_transform = transform
        print("[MiDaS] 模型加载完成")

    def estimate_depth(self, frame_bgr: np.ndarray) -> np.ndarray:
        """使用 MiDaS 对单帧做深度估计，返回 [0,1] 归一化深度图"""
        assert self.midas is not None and self.midas_transform is not None
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        input_batch = self.midas_transform(img_rgb).to(self.device)
        try:
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
        except Exception as e:
            # 如果 CUDA 内核版本不匹配，自动回退到 CPU，避免整个 UI 崩掉
            print(f"[MiDaS] 在设备 {self.device} 上推理失败，将回退到 CPU。错误: {e}")
            self.device = "cpu"
            self.midas.to(self.device)
            input_batch = self.midas_transform(img_rgb).to(self.device)
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
        depth = prediction.cpu().numpy()
        depth_min = float(depth.min())
        depth_max = float(depth.max())
        if depth_max - depth_min > 1e-5:
            depth_norm = (depth - depth_min) / (depth_max - depth_min)
        else:
            depth_norm = np.zeros_like(depth, dtype=np.float32)
        return depth_norm.astype(np.float32)

    # ---------------- 核心算法 ----------------
    def get_bev_transform(self, frame_shape) -> np.ndarray:
        """
        根据输入图像尺寸构造一个近似的 BEV 透视变换矩阵。
        使用一个经验梯形：底边贴近图像底部（机器人附近），
        顶边在图像中部偏下（远处路面），再映射到正方形网格。
        """
        h, w = frame_shape[:2]
        key = (h, w)
        if key in self._bev_M_cache:
            return self._bev_M_cache[key]

        # 归一化坐标下的梯形（可以根据实际摄像头视角微调）
        top_y = 0.55
        bottom_y = 0.95
        top_margin = 0.25
        src_norm = np.array(
            [
                [top_margin, top_y],          # 左上
                [1.0 - top_margin, top_y],    # 右上
                [1.0, bottom_y],              # 右下
                [0.0, bottom_y],              # 左下
            ],
            dtype=np.float32,
        )
        src = np.stack(
            [src_norm[:, 0] * w, src_norm[:, 1] * h],
            axis=1,
        ).astype(np.float32)

        dst = np.array(
            [
                [0, 0],
                [self.grid_size - 1, 0],
                [self.grid_size - 1, self.grid_size - 1],
                [0, self.grid_size - 1],
            ],
            dtype=np.float32,
        )

        M = cv2.getPerspectiveTransform(src, dst)
        self._bev_M_cache[key] = M
        return M
    def grab_frame(self) -> np.ndarray | None:
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        return frame

    def build_occupancy_grid_classic(self, frame: np.ndarray) -> np.ndarray:
        """
        经典几何版占用栅格：
        - 使用灰度 + Canny 边缘 + 透视 BEV，完全跑在 CPU 上
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        M = self.get_bev_transform(gray.shape)
        bev = cv2.warpPerspective(gray, M, (self.grid_size, self.grid_size))

        edges = cv2.Canny(bev, 60, 120)
        edges = cv2.GaussianBlur(edges, (3, 3), 0)
        norm = edges / 255.0
        grid = cv2.GaussianBlur(norm, (5, 5), 0)
        return np.clip(grid, 0.0, 1.0)

    def build_occupancy_grid_model(self, frame: np.ndarray) -> np.ndarray:
        """
        深度模型版占用栅格：
        1) 使用 MiDaS 在 GPU/CPU 上估计深度（视差）
        2) 对深度图做 BEV 透视变换
        3) 在 BEV 深度上计算梯度/坡度，作为占用概率
        比几何版更关注“高度/形状变化”，效果更接近激光雷达占用图。
        """
        depth = self.estimate_depth(frame)
        M = self.get_bev_transform(depth.shape)
        bev_depth = cv2.warpPerspective(depth, M, (self.grid_size, self.grid_size))

        # 在深度 BEV 上做 Sobel 梯度，突出“高度/坡度变化”的地方（桌腿、瓶子、台阶等）
        gx = cv2.Sobel(bev_depth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(bev_depth, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)

        # 归一化到 0~1，并用幂次放大中高梯度（细小障碍更明显）
        gmax = float(grad_mag.max())
        if gmax > 1e-6:
            norm = grad_mag / gmax
        else:
            norm = grad_mag

        # gamma < 1 提升暗部对比度，让“刚刚有坡度”的地方也能被看到
        norm = np.power(norm, 0.5)

        # 轻微平滑，避免太噪
        norm = cv2.GaussianBlur(norm, (3, 3), 0)
        grid = np.clip(norm * 1.8, 0.0, 1.0)
        return grid

    def build_occupancy_grid(self, frame: np.ndarray) -> np.ndarray:
        """根据当前模式选择占用栅格构建方式"""
        if self.use_model:
            return self.build_occupancy_grid_model(frame)
        return self.build_occupancy_grid_classic(frame)

    def plan_path(self, occupancy: np.ndarray) -> List[Tuple[int, int]]:
        """在 BEV 占用图上用 BFS 找一条从“机器人脚下”到“前方”的路径"""
        grid = (occupancy > self.occupancy_threshold).astype(np.uint8)
        # 起点：靠近底部中心、稍微往上一行，避免贴边
        start = (self.grid_size - 3, self.grid_size // 2)
        # 终点：顶部附近一行
        goal = (2, self.grid_size // 2)

        if grid[start] == 1:
            grid[start] = 0
        if grid[goal] == 1:
            grid[goal] = 0

        neighbors = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        cost = {start: 0}
        came_from = {}
        q = deque([start])

        while q:
            cur = q.popleft()
            if cur == goal:
                break
            for dx, dy in neighbors:
                nx, ny = cur[0] + dx, cur[1] + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and grid[nx, ny] == 0:
                    if (nx, ny) not in cost:
                        cost[(nx, ny)] = cost[cur] + 1
                        came_from[(nx, ny)] = cur
                        q.append((nx, ny))

        if goal not in came_from:
            return []

        path = [goal]
        cur = goal
        while cur != start:
            cur = came_from[cur]
            path.append(cur)
        path.reverse()
        return path

    def render_bev_image(self, occupancy: np.ndarray, path: List[Tuple[int, int]]) -> np.ndarray:
        """将占用栅格和路径渲染成彩色图像（用于 QLabel 显示）"""
        base = (1.0 - occupancy) * 255
        img = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # 画路径（蓝线），再标出起点/终点
        if path:
            for (i, j) in path:
                img[i, j] = (255, 0, 0)
            (i0, j0) = path[0]
            (i1, j1) = path[-1]
            img[i0, j0] = (0, 255, 0)   # 起点：绿色
            img[i1, j1] = (0, 0, 255)   # 终点：红色
        img = cv2.resize(img, (360, 360), interpolation=cv2.INTER_NEAREST)
        return img

    def analyze_and_update_text(self, occupancy: np.ndarray, path: List[Tuple[int, int]], frame_bgr: np.ndarray):
        """生成文字解读 + 场景语义分析"""
        occ = (occupancy > self.occupancy_threshold).astype(np.uint8)
        occ_ratio = float(occ.sum()) / (self.grid_size * self.grid_size)
        mode_text = "深度模型模式（MiDaS + " + self.device + ")" if self.use_model else "经典几何模式（CPU Canny）"

        base_text = ""

        if not path:
            base_text += (
                "【占用网格解读】\n"
                f"- 障碍占比: {occ_ratio*100:.1f}%\n"
                "- 规划结果: 未找到从下到上的连通路径（当前视野被障碍阻断，或阈值过严）\n\n"
                f"【当前模式】\n- {mode_text}\n"
            )
        else:
            # 路径长度
            path_len = len(path)

            # 直线程度（用首尾连线与实际路径的平均偏差衡量）
            (i0, j0) = path[0]
            (i1, j1) = path[-1]
            dx = j1 - j0
            dy = i1 - i0
            denom = math.hypot(dx, dy) + 1e-6

            deviations = []
            for (i, j) in path:
                # 点到首尾连线的距离
                d = abs(dy * j - dx * i + (i1 * j0 - j1 * i0)) / denom
                deviations.append(d)
            mean_dev = float(np.mean(deviations)) if deviations else 0.0

            base_text += (
                "【占用网格解读】\n"
                f"- 网格大小: {self.grid_size} x {self.grid_size}\n"
                f"- 障碍占比: {occ_ratio*100:.1f}%（越高说明环境越拥挤）\n\n"
                "【Planner 解读】\n"
                f"- 是否找到路径: 是\n"
                f"- 路径长度: {path_len} 个网格\n"
                f"- 直线程度: 平均偏差 {mean_dev:.2f} 像素（越接近 0 越直）\n\n"
                f"【当前模式】\n- {mode_text}\n\n"
                "可以这样对老师解释：\n"
                "- 摄像头图像被压到一个小网格上；\n"
                "- 在当前模式下，模型/几何算法会把“高度变化大/纹理多”的格子认为是“障碍”；\n"
                "- Planner 在这些格子上寻找一条从下往上的安全走廊，这就是蓝色路径。\n"
            )


        self.text_info.setPlainText(base_text)

    # ---------------- 定时更新 ----------------
    def update_frame_and_plan(self):
        frame = self.grab_frame()
        if frame is None:
            return

        # 更新左侧摄像头预览
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]
        qimg_cam = QImage(frame_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix_cam = QPixmap.fromImage(qimg_cam).scaled(
            self.label_cam.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.label_cam.setPixmap(pix_cam)

        # 构建占用图 + 规划
        occupancy = self.build_occupancy_grid(frame)
        path = self.plan_path(occupancy)
        bev_img = self.render_bev_image(occupancy, path)

        bev_rgb = cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB)
        bh, bw = bev_rgb.shape[:2]
        qimg_bev = QImage(bev_rgb.data, bw, bh, 3 * bw, QImage.Format_RGB888)
        pix_bev = QPixmap.fromImage(qimg_bev).scaled(
            self.label_bev.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.label_bev.setPixmap(pix_bev)

        # 更新右侧解读（包含占用网格 + 路径 + 场景语义分析）
        self.analyze_and_update_text(occupancy, path, frame)

    def closeEvent(self, event):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        event.accept()


def main():
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="BEV / 占用栅格 + Planner 图形化 Demo")
    parser.add_argument("--webcam-index", type=int, default=0, help="摄像头 index，默认 0")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = BevPlannerUI(webcam_index=args.webcam_index)
    win.show()
    app.exec()


if __name__ == "__main__":
    main()


