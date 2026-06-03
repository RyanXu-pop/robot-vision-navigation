import argparse
import json
import logging
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import torch
import torch.nn.functional as F  # 需要用到插值
import time

from visual_odometry import VisualOdometry
from global_planner import GlobalPlanner
from local_controller import PurePursuitController

# --- 1. 路径修复逻辑 (保持你的正确修改) ---
script_dir = Path(__file__).parent
# 这里的路径改为你实际的文件夹名 (注意大小写和 -main 后缀)
depth_anything_v2_path = script_dir / "Model" / "Depth-Anything-V2-main"
metric_depth_path = depth_anything_v2_path / "metric_depth"

if metric_depth_path.exists():
    # 插入 metric_depth 目录到 sys.path，确保导入支持 max_depth 的版本
    sys.path.insert(0, str(metric_depth_path))
    print(f"✅ 已添加模型库路径: {metric_depth_path}")
else:
    print(f"❌ 警告: 找不到路径 {metric_depth_path}")
    print("请确认文件夹名称是否为 'Depth-Anything-V2-main/metric_depth'")

try:
    # 导入 metric_depth 目录下的 DepthAnythingV2（支持 max_depth 参数）
    from depth_anything_v2.dpt import DepthAnythingV2
    print(f"✅ 成功导入 DepthAnythingV2 (支持 max_depth)")
except ImportError as e:
    print(f"❌ 无法导入 DepthAnythingV2: {e}")
    print(f"   尝试的路径: {metric_depth_path}")
    print(f"   请确认 depth_anything_v2 包存在于该路径下")
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Laptop side brain for cloud-edge nav")
    parser.add_argument("--broker", type=str, default="localhost", help="MQTT broker address")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--username", type=str, default=None, help="MQTT username")
    parser.add_argument("--password", type=str, default=None, help="MQTT password")
    parser.add_argument("--cmd-topic", type=str, default="robot/cmd_vel", help="Command publish topic")
    parser.add_argument("--image-topic", type=str, default="robot/camera", help="Camera subscribe topic")
    parser.add_argument("--device", type=str, default="cuda", help="torch device (cuda/cpu)")
    parser.add_argument("--fov-vert-deg", type=float, default=60.0, help="Assumed vertical FOV")
    parser.add_argument("--fov-horz-deg", type=float, default=70.0, help="Assumed horizontal FOV")
    parser.add_argument("--grid-size", type=int, default=50, help="Grid size")
    parser.add_argument("--grid-range-m", type=float, default=3.0, help="Grid range in meters")
    
    # 默认模型路径 (根据你的目录结构)
    default_model = "Model/Depth-Anything-V2-main/metric_depth/depth_anything_v2_metric_hypersim_vits.pth"
    parser.add_argument("--model-path", type=str, default=default_model, help="Path to .pth file")
    
    # 全局路径规划器参数
    parser.add_argument("--map-path", type=str, default="map/map.png", help="地图文件路径")
    parser.add_argument("--map-resolution", type=float, default=0.025, help="地图分辨率（米/像素）")
    parser.add_argument("--robot-radius", type=float, default=0.3, help="机器人半径（米）")
    parser.add_argument("--map-origin-x", type=float, default=0.0, help="地图原点 X 坐标（米）")
    parser.add_argument("--map-origin-y", type=float, default=0.0, help="地图原点 Y 坐标（米）")
    
    # 语义地图参数
    parser.add_argument("--semantic-map-path", type=str, default="semantic_map.json", help="语义地图 JSON 文件路径")
    
    # 数据录制参数
    parser.add_argument(
        "--record-data",
        action="store_true",
        help="启用录制模式：每隔固定帧保存图像和位姿到 rec_data/",
    )
    
    return parser.parse_args()


class PerceptionModule:
    """Depth-Anything-V2-Metric based perception."""

    def __init__(self, device: str, fov_vert_deg: float, fov_horz_deg: float, grid_size: int, grid_range_m: float, model_path: Optional[str] = None, robot_width: float = 0.4) -> None:
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        
        # --- 模型路径查找逻辑 ---
        if model_path is None:
             model_path = "Model/Depth-Anything-V2-main/metric_depth/depth_anything_v2_metric_hypersim_vits.pth"
        
        path_obj = Path(model_path)
        if not path_obj.exists():
            # 尝试相对路径
            path_obj = Path(__file__).parent / model_path
            
        if not path_obj.exists():
            raise FileNotFoundError(f"找不到模型文件: {path_obj}")

        logging.info(f"Loading Depth Model: {path_obj}")
        
        # --- 初始化模型 ---
        # 1. 配置参数 (针对 vits Small 版本)
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
        }
        
        # 2. 实例化模型 (DepthAnythingV2 类本身没有 infer_image 方法，只是个 nn.Module)
        self.model = DepthAnythingV2(**{**model_configs['vits'], 'max_depth': 20})
        
        # 3. 加载权重
        checkpoint = torch.load(str(path_obj), map_location='cpu')
        self.model.load_state_dict(checkpoint)
        self.model = self.model.to(self.device).eval()
        
        # 参数设置
        self.fov_vert = np.deg2rad(fov_vert_deg)
        self.fov_horz = np.deg2rad(fov_horz_deg)
        self.grid_size = grid_size
        self.grid_range = grid_range_m
        self.cam_height = 0.5  # ⚠️⚠️ 测试时如果是笔记本放桌上，这里改成 0.5 或 0.8，实际机器人用 0.2
        self._grid_center = grid_size // 2
        
        # 虚拟保险杠参数
        self.robot_width = robot_width  # 机器人宽度（米）
        self.bumper_distance_min = 0.0  # 最小检测距离（米）
        self.bumper_distance_max = 0.6  # 最大检测距离（米）
        self.bumper_height_min = 0.05  # 最小检测高度（米，忽略地板）
        self.bumper_height_max = 0.5   # 最大检测高度（米）
        self.bumper_threshold = 50     # 障碍物像素阈值

    def _infer_depth(self, image_bgr: np.ndarray) -> torch.Tensor:
        """
        使用 DepthAnythingV2 的 infer_image 方法进行深度估计。
        该方法已包含正确的预处理（保持宽高比、归一化等）。
        """
        with torch.no_grad():
            # infer_image 方法接受 BGR 图像，返回以米为单位的深度图（numpy array）
            depth_np = self.model.infer_image(image_bgr, input_size=518)
            # 转换为 tensor 并移到设备上
            depth_tensor = torch.from_numpy(depth_np).float().to(self.device)
        
        return depth_tensor  # 单位：米

    def get_local_grid(self, image: np.ndarray):
        """返回：Occupancy Grid, Depth ColorMap, Grid Visualization"""
        h, w = image.shape[:2]
        
        # 1. 推理
        depth_tensor = self._infer_depth(image)
        depth = depth_tensor.cpu().numpy()
        
        # 2. 坐标转换 (像素 -> 3D)
        ys = np.linspace(-0.5, 0.5, h)
        xs = np.linspace(-0.5, 0.5, w)
        xv, yv = np.meshgrid(xs, ys)
        
        theta_v = yv * self.fov_vert
        theta_h = xv * self.fov_horz
        
        z = np.clip(depth, 0.01, 20.0) # 限制最远视距
        
        x_cam = z * np.tan(theta_h)
        y_cam = z * np.tan(theta_v)
        
        x_world = x_cam
        y_world = self.cam_height + y_cam
        z_world = z
        
        # 3. 高度过滤 (关键！)
        # 如果是笔记本测试，确保 cam_height 设置正确，否则这里会过滤掉所有东西
        mask_height = (y_world > 0.05) & (y_world < 0.6) 
        mask_dist = z_world > 0.1
        valid_mask = mask_height & mask_dist
        
        # 初始化空网格
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
        
        if np.any(valid_mask):
            x_valid = x_world[valid_mask]
            z_valid = z_world[valid_mask]
            
            # 4. 投影到 2D 网格
            grid_res = self.grid_range / self.grid_size
            grid_half = self.grid_range / 2.0
            
            gx = np.floor((x_valid + grid_half) / grid_res).astype(int)
            gz = np.floor(z_valid / grid_res).astype(int)
            
            # 过滤出界点
            valid_idx = (gx >= 0) & (gx < self.grid_size) & (gz >= 0) & (gz < self.grid_size)
            grid[gz[valid_idx], gx[valid_idx]] = 1

        # 5. 可视化生成
        # 深度图伪彩
        depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_vis = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
        
        # 在深度图上添加文字显示深度值（米）
        # 计算统计信息
        depth_valid = depth[depth > 0.1]  # 过滤掉太近的点
        if len(depth_valid) > 0:
            depth_min = np.min(depth_valid)
            depth_max = np.max(depth_valid)
            depth_mean = np.mean(depth_valid)
            depth_center = depth[h//2, w//2]  # 中心点深度
            
            # 在图像上添加文字
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            color = (255, 255, 255)  # 白色文字
            
            # 左上角显示统计信息（增加行间距，避免重叠）
            # 如果 test_vision.py 也在显示文字，这里从 y=90 开始，避免重叠
            line_height = 30  # 增加行间距到30像素
            y_offset = 90  # 从第90行开始，避免与 test_vision.py 的文字重叠
            
            cv2.putText(depth_vis, f"Min: {depth_min:.2f}m", (10, y_offset), font, font_scale, color, thickness)
            cv2.putText(depth_vis, f"Max: {depth_max:.2f}m", (10, y_offset + line_height), font, font_scale, color, thickness)
            cv2.putText(depth_vis, f"Mean: {depth_mean:.2f}m", (10, y_offset + line_height * 2), font, font_scale, color, thickness)
            cv2.putText(depth_vis, f"Center: {depth_center:.2f}m", (10, y_offset + line_height * 3), font, font_scale, color, thickness)
            
            # 在中心点画十字和显示深度值
            center_x, center_y = w // 2, h // 2
            cv2.line(depth_vis, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
            cv2.line(depth_vis, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
            cv2.putText(depth_vis, f"{depth_center:.2f}m", 
                       (center_x - 40, center_y - 30), font, 0.7, (0, 255, 0), thickness)
        
        # 网格图可视化 (放大以便观看)
        grid_vis = (grid * 255).astype(np.uint8)
        grid_vis = cv2.resize(grid_vis, (400, 400), interpolation=cv2.INTER_NEAREST)
        grid_vis = cv2.cvtColor(grid_vis, cv2.COLOR_GRAY2BGR)  # 转换为彩色以便添加文字
        # 画个红点代表机器人
        cv2.circle(grid_vis, (200, 390), 5, (0, 0, 255), -1)

        # 在网格图上添加文字说明
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(grid_vis, "Occupancy Grid", (10, 30), font, 0.7, (255, 255, 255), 2)
        cv2.putText(grid_vis, f"Range: {self.grid_range}m x {self.grid_range}m", 
                   (10, 60), font, 0.5, (255, 255, 255), 1)
        
        return grid, depth_vis, grid_vis

    def _draw_roi_on_depth(self, depth_vis: np.ndarray, roi_info: dict, is_blocked: bool) -> np.ndarray:
        """
        在深度图上绘制虚拟保险杠 ROI
        
        Args:
            depth_vis: 深度图可视化（BGR）
            roi_info: ROI 信息字典
            is_blocked: 是否被阻挡
        
        Returns:
            绘制了 ROI 的深度图
        """
        u_min = roi_info['u_min']
        u_max = roi_info['u_max']
        v_min = roi_info['v_min']
        v_max = roi_info['v_max']
        obstacle_count = roi_info['obstacle_count']
        threshold = roi_info['threshold']
        
        # 选择颜色：红色如果被阻挡，绿色如果清晰
        color = (0, 0, 255) if is_blocked else (0, 255, 0)  # BGR
        color_name = "RED (BLOCKED)" if is_blocked else "GREEN (CLEAR)"
        
        # 绘制 ROI 边界框
        thickness = 2
        cv2.rectangle(depth_vis, (u_min, v_min), (u_max, v_max), color, thickness)
        
        # 绘制 ROI 的四个角点（更明显）
        corner_size = 5
        cv2.circle(depth_vis, (u_min, v_min), corner_size, color, -1)
        cv2.circle(depth_vis, (u_max, v_min), corner_size, color, -1)
        cv2.circle(depth_vis, (u_min, v_max), corner_size, color, -1)
        cv2.circle(depth_vis, (u_max, v_max), corner_size, color, -1)
        
        # 添加文字说明
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness_text = 2
        
        # ROI 状态文字（在 ROI 上方）
        status_text = f"Bumper: {color_name}"
        text_y = max(20, v_min - 10)
        cv2.putText(depth_vis, status_text, (u_min, text_y), font, font_scale, color, thickness_text)
        
        # 障碍物计数（在 ROI 下方）
        count_text = f"Obstacles: {obstacle_count}/{threshold}"
        text_y_bottom = min(depth_vis.shape[0] - 10, v_max + 25)
        cv2.putText(depth_vis, count_text, (u_min, text_y_bottom), font, font_scale, color, thickness_text)
        
        return depth_vis

    def process(self, image: np.ndarray, depth_map: Optional[np.ndarray] = None) -> Tuple[bool, dict]:
        """
        虚拟保险杠：检查机器人前方 ROI 区域是否有障碍物
        
        Args:
            image: 输入图像（BGR）
            depth_map: 深度图（米），如果为 None 则从图像推理
        
        Returns:
            (is_blocked, roi_info)
            - is_blocked: 是否被阻挡（bool）
            - roi_info: ROI 信息字典，包含像素边界用于可视化
                {
                    'u_min': int, 'u_max': int,  # 水平像素范围
                    'v_min': int, 'v_max': int,  # 垂直像素范围
                    'obstacle_count': int,      # 障碍物像素数
                }
        """
        h, w = image.shape[:2]
        
        # 如果未提供深度图，则推理
        if depth_map is None:
            depth_tensor = self._infer_depth(image)
            depth_map = depth_tensor.cpu().numpy()
        
        # ================= Step 1: 计算 ROI 的像素范围 =================
        # 基于相机内参计算机器人宽度对应的像素范围
        
        # 估算焦距（像素）
        focal_length = w / (2.0 * np.tan(self.fov_horz / 2.0))
        
        # 计算在最大检测距离处，robot_width 对应的像素宽度
        # 在距离 d 处，物理宽度 W 对应的像素宽度 = W * focal_length / d
        # 我们使用最大检测距离来计算，以确保覆盖整个 ROI
        pixel_width_at_max_dist = self.robot_width * focal_length / self.bumper_distance_max
        
        # ROI 宽度：覆盖图像宽度的中间 1/3 到 1/2
        # 使用更保守的值：中间 1/3
        roi_width_pixels = max(int(pixel_width_at_max_dist), int(w / 3))
        
        # ROI 中心在图像中心
        image_center_u = w // 2
        u_min = max(0, image_center_u - roi_width_pixels // 2)
        u_max = min(w, image_center_u + roi_width_pixels // 2)
        
        # ROI 高度：基于高度范围计算
        # 在相机坐标系中，高度范围 [bumper_height_min, bumper_height_max] 对应不同的像素行
        # y_cam = z * tan(theta_v)，其中 theta_v 是垂直视角
        # 我们需要找到对应的 v 坐标
        
        # 计算高度范围对应的垂直视角范围
        # y_world = cam_height + y_cam = cam_height + z * tan(theta_v)
        # 对于给定的高度范围 [h_min, h_max]：
        # y_cam_min = h_min - cam_height
        # y_cam_max = h_max - cam_height
        
        # 使用平均距离来估算像素范围
        avg_distance = (self.bumper_distance_min + self.bumper_distance_max) / 2.0
        
        # 计算垂直视角范围
        y_cam_min = self.bumper_height_min - self.cam_height
        y_cam_max = self.bumper_height_max - self.cam_height
        
        # 转换为归一化坐标 [-0.5, 0.5]
        theta_v_min = np.arctan2(y_cam_min, avg_distance) if avg_distance > 0 else -self.fov_vert / 2
        theta_v_max = np.arctan2(y_cam_max, avg_distance) if avg_distance > 0 else self.fov_vert / 2
        
        # 归一化到 [-0.5, 0.5]
        norm_v_min = theta_v_min / self.fov_vert
        norm_v_max = theta_v_max / self.fov_vert
        
        # 转换为像素坐标
        v_min = max(0, int(h * (0.5 + norm_v_min)))
        v_max = min(h, int(h * (0.5 + norm_v_max)))
        
        # 确保 v_min < v_max
        if v_min >= v_max:
            v_min = max(0, h // 3)
            v_max = min(h, 2 * h // 3)
        
        # ================= Step 2: 在 3D 点云中筛选 ROI 内的点 =================
        # 提取 ROI 区域的深度
        roi_depth = depth_map[v_min:v_max, u_min:u_max]
        
        # 创建 ROI 的像素坐标网格
        roi_h, roi_w = roi_depth.shape
        roi_u_coords = np.arange(u_min, u_min + roi_w)
        roi_v_coords = np.arange(v_min, v_min + roi_h)
        roi_u_grid, roi_v_grid = np.meshgrid(roi_u_coords, roi_v_coords)
        
        # 转换为归一化坐标 [-0.5, 0.5]
        roi_u_norm = (roi_u_grid - w / 2.0) / w
        roi_v_norm = (roi_v_grid - h / 2.0) / h
        
        # 计算垂直和水平视角
        theta_v_roi = roi_v_norm * self.fov_vert
        theta_h_roi = roi_u_norm * self.fov_horz
        
        # 计算 3D 坐标（相机坐标系）
        z_roi = np.clip(roi_depth, 0.01, 20.0)
        x_cam_roi = z_roi * np.tan(theta_h_roi)
        y_cam_roi = z_roi * np.tan(theta_v_roi)
        
        # 转换到世界坐标系
        y_world_roi = self.cam_height + y_cam_roi
        
        # ================= Step 3: 应用 ROI 边界条件 =================
        # 距离范围：0.0m 到 0.6m
        mask_distance = (z_roi >= self.bumper_distance_min) & (z_roi <= self.bumper_distance_max)
        
        # 高度范围：0.05m 到 0.5m（忽略地板）
        mask_height = (y_world_roi >= self.bumper_height_min) & (y_world_roi <= self.bumper_height_max)
        
        # 宽度范围：在相机坐标系中，x_cam 应该在 [-robot_width/2, robot_width/2] 范围内
        # 但考虑到视角，我们需要在最大距离处检查
        # 简化：使用像素范围 u_min 到 u_max 已经限制了宽度
        
        # 综合掩码
        valid_mask = mask_distance & mask_height & (roi_depth > 0.01)  # 排除无效深度
        
        # ================= Step 4: 统计障碍物点数 =================
        obstacle_count = np.sum(valid_mask)
        
        # ================= Step 5: 判断是否被阻挡 =================
        is_blocked = obstacle_count > self.bumper_threshold
        
        # 返回 ROI 信息用于可视化
        roi_info = {
            'u_min': u_min,
            'u_max': u_max,
            'v_min': v_min,
            'v_max': v_max,
            'obstacle_count': int(obstacle_count),
            'threshold': self.bumper_threshold,
        }
        
        return bool(is_blocked), roi_info


class VLMModule:
    """VLM 模块：使用 Qwen3-VL-8B-Instruct 进行语义理解（空间导航增强）"""

    def __init__(self, device: str):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        
        # 延迟导入，避免在不需要时加载
        try:
            # Qwen3-VL 使用 Qwen3VLForConditionalGeneration（推荐）
            # 如果不可用，回退到 AutoModelForVision2Seq
            try:
                from transformers import Qwen3VLForConditionalGeneration
                use_qwen3vl_class = True
            except ImportError:
                from transformers import AutoModelForVision2Seq as Qwen3VLForConditionalGeneration
                use_qwen3vl_class = False
                logging.warning("Qwen3VLForConditionalGeneration 不可用，使用 AutoModelForVision2Seq")
            
            from transformers import AutoProcessor
            from qwen_vl_utils import process_vision_info
        except ImportError as e:
            logging.error(f"无法导入 VLM 依赖: {e}")
            logging.error("请安装: pip install transformers qwen-vl-utils")
            logging.error("对于 Qwen3-VL，建议使用最新版本: pip install git+https://github.com/huggingface/transformers")
            self.active = False
            return
        
        # 确定模型路径：优先使用本地路径，否则从 Hugging Face 下载
        script_dir = Path(__file__).parent
        model_local_path = script_dir / "Model" / "Qwen3-VL-8B-Instruct"
        
        # 如果本地路径不存在，尝试其他可能的路径
        if not model_local_path.exists():
            # 尝试 Qwen3-VL-main 目录
            alt_path = script_dir / "Model" / "Qwen3-VL-main" / "Qwen3-VL-main"
            if alt_path.exists():
                model_local_path = alt_path
                logging.info(f"使用本地备用路径: {alt_path}")
            else:
                # 本地路径不存在，使用 Hugging Face 模型 ID
                model_id = "Qwen/Qwen3-VL-8B-Instruct"
                logging.info(f"本地模型路径不存在，将从 Hugging Face 加载: {model_id}")
                logging.info(f"首次加载会自动下载模型，请确保网络连接正常")
        else:
            model_id = str(model_local_path)
            logging.info(f"正在加载本地 Qwen3-VL-8B-Instruct 模型: {model_id}")
        
        try:
            # 尝试导入 BitsAndBytesConfig（用于 4-bit 量化）
            try:
                from transformers import BitsAndBytesConfig
                use_bitsandbytes = True
            except ImportError:
                logging.warning("bitsandbytes 未安装，将使用 float16（可能需要更多显存）")
                logging.warning("建议安装: pip install bitsandbytes")
                use_bitsandbytes = False
            
            # 配置量化参数（如果可用）
            if use_bitsandbytes and self.device.type == "cuda":
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                logging.info("使用 BitsAndBytesConfig 4-bit 量化")
            else:
                quantization_config = None
                if self.device.type == "cuda":
                    logging.info("使用 float16（未使用量化）")
                else:
                    logging.info("使用 float32（CPU 模式）")

            # GPU: float16 + device_map='auto' + 量化（如果可用）
            # CPU: float32（兜底）
            if self.device.type == "cuda":
                torch_dtype = torch.float16
                # 如果使用量化，允许部分模块在CPU上运行（显存不足时）
                if quantization_config is not None:
                    device_map = "auto"  # 自动分配，允许部分在CPU
                    # 如果显存不足，允许CPU卸载（需要设置 llm_int8_enable_fp32_cpu_offload）
                    # 但 BitsAndBytesConfig 不支持这个参数，所以我们先尝试 auto
                    # 如果失败，会在异常处理中回退
                else:
                    device_map = "auto"
            else:
                torch_dtype = torch.float32
                device_map = {"": "cpu"}
                quantization_config = None  # CPU 不支持量化

            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            
            # 构建加载参数
            # 根据 Hugging Face 官方文档：https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct
            # 推荐使用 dtype="auto" 和 device_map="auto"
            # 注意：Qwen3VLForConditionalGeneration 支持 dtype="auto"，但需要最新版本的 transformers
            model_kwargs = {
                "device_map": device_map,
                "trust_remote_code": True,
            }
            
            # 尝试使用 dtype="auto"（Qwen3VLForConditionalGeneration 支持）
            # 如果不可用，回退到 torch_dtype
            if use_qwen3vl_class and self.device.type == "cuda":
                try:
                    model_kwargs["dtype"] = "auto"  # Qwen3VLForConditionalGeneration 支持
                except:
                    model_kwargs["torch_dtype"] = torch_dtype
            else:
                model_kwargs["torch_dtype"] = torch_dtype
            
            # 添加量化配置（如果可用）
            if quantization_config is not None:
                model_kwargs["quantization_config"] = quantization_config
            
            # 添加 SDPA 注意力实现（优化显存和速度）
            # 官方也支持 flash_attention_2，但需要额外安装：pip install flash-attn
            model_kwargs["attn_implementation"] = "sdpa"
            
            # 使用 Qwen3VLForConditionalGeneration（如果可用）
            # 如果使用量化且显存不足，尝试回退到不使用量化
            try:
                self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_id,
                    **model_kwargs
                )
            except ValueError as e:
                # 如果是因为显存不足导致量化失败，尝试不使用量化
                if "Some modules are dispatched on the CPU" in str(e) and quantization_config is not None:
                    logging.warning("量化模型加载失败（显存不足），尝试不使用量化...")
                    # 移除量化配置，重新尝试
                    model_kwargs_no_quant = {k: v for k, v in model_kwargs.items() if k != "quantization_config"}
                    try:
                        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                            model_id,
                            **model_kwargs_no_quant
                        )
                        quantization_config = None  # 标记为未使用量化
                        logging.info("✓ 已回退到不使用量化模式")
                    except Exception as e2:
                        logging.error(f"回退加载也失败: {e2}")
                        raise e2
                else:
                    raise e

            self.model.eval()
            self.process_vision_info = process_vision_info
            self.active = True
            logging.info(f"✓ VLM 模型加载完成: {model_id}")
            logging.info(f"  量化: {'4-bit (BitsAndBytes)' if quantization_config else 'None'}")
            logging.info(f"  注意力: SDPA")
            
        except Exception as e:
            logging.error(f"VLM 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            self.active = False
            return
        
        # 线程和队列设置
        self._task_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=2)
        self._result_lock = threading.Lock()
        self._latest_result: str = ""
        self._stop_event = threading.Event()
        
        # 启动工作线程
        self._worker_thread = threading.Thread(target=self._worker_loop, name="VLMWorker", daemon=True)
        self._worker_thread.start()
        logging.info("✓ VLM 工作线程已启动")
    
    def _worker_loop(self) -> None:
        """工作线程循环：从队列获取图像并运行推理"""
        while not self._stop_event.is_set():
            try:
                # 从队列获取图像（超时0.5秒）
                try:
                    image = self._task_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                
                if not self.active:
                    continue
                
                # 运行推理
                try:
                    result_text = self._infer(image)
                    with self._result_lock:
                        self._latest_result = result_text
                except Exception as e:
                    logging.warning(f"VLM 推理失败: {e}")
                    with self._result_lock:
                        self._latest_result = f"Error: {str(e)}"
                
            except Exception as e:
                logging.error(f"VLM 工作线程错误: {e}")

    def _infer(self, image_bgr: np.ndarray) -> str:
        """运行 VLM 推理（空间导航增强输出 JSON）"""
        # 限制输入图像分辨率，避免 8B 模型显存溢出
        h, w = image_bgr.shape[:2]
        max_pixels = 640 * 640  # 限制为 640×640（约 40 万像素），更安全
        if h * w > max_pixels:
            scale = (max_pixels / float(h * w)) ** 0.5
            new_w = int(w * scale)
            new_h = int(h * scale)
            image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            h, w = new_h, new_w
            logging.debug(f"图像已缩放: {h}×{w} (原始分辨率超过 {max_pixels} 像素)")

        # 转换 BGR 到 RGB
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil_image = Image.fromarray(image_rgb)
        
        # 更新提示词：利用 Qwen3 的空间能力
        prompt = (
            "Analyze the scene for robot navigation. "
            "Identify obstacles and clear paths. "
            "Output a concise JSON: "
            "{\"obstacle\": \"...\", \"distance\": \"near/far\", \"action\": \"move/stop/turn\"}"
        )
        
        # 构建消息格式，显式限制图像分辨率
        # max_pixels 在 image 字典中指定，限制图像的最大像素数，避免显存溢出
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image", 
                        "image": pil_image,
                        "max_pixels": 640 * 640  # 限制为 640×640（约 40 万像素）
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        # 使用 process_vision_info 处理视觉信息（内部会根据 max_pixels 调整图像大小）
        image_inputs, video_inputs = self.process_vision_info(messages)
        
        # 准备输入
        inputs = self.processor(
            text=self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        
        # 获取模型所在的设备（处理 device_map="auto" 的情况）
        # 如果模型部分在 CPU，需要将输入也放在 CPU
        try:
            # 优先尝试使用 model.device（如果可用）
            if hasattr(self.model, 'device') and self.model.device is not None:
                model_device = self.model.device
            else:
                # 否则获取第一个参数的设备
                model_device = next(self.model.parameters()).device
        except (StopIteration, AttributeError, RuntimeError):
            # 如果无法获取，回退到 self.device
            model_device = self.device
        
        # 将输入移动到模型所在的设备（使用 hasattr 检查是否有 to 方法）
        inputs = {k: v.to(model_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        
        # 生成回复
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=64)
            # 修复：inputs 是字典，使用 inputs["input_ids"] 而不是 inputs.input_ids
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]
        
        # 解码输出
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        return output_text.strip()
    
    def submit(self, image: np.ndarray) -> None:
        """非阻塞提交图像到队列（如果队列满则丢弃最旧的）"""
        if not self.active:
            return
        
        # 如果队列满，丢弃最旧的
        if self._task_queue.full():
            try:
                self._task_queue.get_nowait()
            except queue.Empty:
                pass
        
        # 添加新图像
        try:
            self._task_queue.put_nowait(image.copy())
        except queue.Full:
            pass  # 如果还是满，忽略
    
    def get_last_result(self) -> str:
        """获取最新的推理结果"""
        with self._result_lock:
            return self._latest_result
    
    def stop(self) -> None:
        """停止工作线程并清理资源"""
        self._stop_event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        
        # 显式清理模型和处理器以释放VRAM
        if hasattr(self, 'model'):
            try:
                del self.model
            except:
                pass
        
        if hasattr(self, 'processor'):
            try:
                del self.processor
            except:
                pass
        
        # 强制垃圾回收和清理CUDA缓存
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        self.active = False

    def run_text(self, prompt: str, max_new_tokens: int = 64) -> str:
        """
        运行仅文本的 VLM 推理（用于自然语言导航命令解析）
        """
        if not self.active:
            logging.warning("VLM 未激活，无法解析文本命令")
            return ""

        try:
            # 仅文本消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            text_input = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = self.processor(
                text=text_input,
                return_tensors="pt",
                padding=True,
            )
            
            # 获取模型所在的设备（处理 device_map="auto" 的情况）
            # 如果模型部分在 CPU，需要将输入也放在 CPU
            try:
                # 优先尝试使用 model.device（如果可用）
                if hasattr(self.model, 'device') and self.model.device is not None:
                    model_device = self.model.device
                else:
                    # 否则获取第一个参数的设备
                    model_device = next(self.model.parameters()).device
            except (StopIteration, AttributeError, RuntimeError):
                # 如果无法获取，回退到 self.device
                model_device = self.device
            
            # 将输入移动到模型所在的设备（使用 hasattr 检查是否有 to 方法）
            inputs = {k: v.to(model_device) if hasattr(v, "to") else v for k, v in inputs.items()}

            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
                # 修复：inputs 是字典，使用 inputs["input_ids"] 而不是 inputs.input_ids
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
                ]

            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            return output_text.strip()
        except Exception as e:
            logging.error(f"VLM 文本解析失败: {e}")
            import traceback
            traceback.print_exc()
            return ""
    
    def run_text_sync(self, prompt: str, max_new_tokens: int = 64) -> str:
        """
        运行仅文本的 VLM 推理（同步版本，run_text 的别名）
        
        Args:
            prompt: 文本提示
            max_new_tokens: 最大生成token数
            
        Returns:
            生成的文本
        """
        return self.run_text(prompt, max_new_tokens)


class LaptopBrain:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        # ---------------- 录制模式相关 ----------------
        self.record_data: bool = bool(getattr(args, "record_data", False))
        self.rec_dir = script_dir / "rec_data"
        self.trajectory_file = self.rec_dir / "trajectory.json"
        self.trajectory_records = []
        self._record_frame_id = 0

        if self.record_data:
            self.rec_dir.mkdir(parents=True, exist_ok=True)
            if self.trajectory_file.exists():
                try:
                    with self.trajectory_file.open("r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        self.trajectory_records = data
                        self._record_frame_id = len(self.trajectory_records)
                        logging.info(
                            f"✓ 载入已有轨迹文件 {self.trajectory_file}，已有 {len(self.trajectory_records)} 条记录"
                        )
                except Exception as e:
                    logging.warning(f"读取已有轨迹文件失败，将从空文件开始: {e}")
            logging.info(f"✓ 录制模式已启用，数据将保存到: {self.rec_dir}")

        # 语义地图（自然语言导航使用）
        self.semantic_map_path = Path(args.semantic_map_path)
        self.semantic_map = {}
        self.current_target_name: Optional[str] = None

        if self.semantic_map_path.exists():
            try:
                with self.semantic_map_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.semantic_map = data
                    logging.info(f"✓ 已加载语义地图: {self.semantic_map_path}，包含 {len(self.semantic_map)} 个目标")
                else:
                    logging.warning(f"语义地图文件格式非 dict，忽略: {self.semantic_map_path}")
            except Exception as e:
                logging.error(f"加载语义地图失败: {e}")
        else:
            logging.warning(f"未找到语义地图文件: {self.semantic_map_path}，自然语言导航将使用空目标列表")

        logging.info("Initializing Perception...")
        self.perception = PerceptionModule(
            device=args.device,
            fov_vert_deg=args.fov_vert_deg,
            fov_horz_deg=args.fov_horz_deg,
            grid_size=args.grid_size,
            grid_range_m=args.grid_range_m,
            model_path=args.model_path,
        )
        
        logging.info("Initializing VLM...")
        self.vlm = VLMModule(device=args.device)
        self._frame_count = 0  # 用于控制 VLM 提交频率
        
        # 初始化视觉里程计
        logging.info("Initializing Visual Odometry...")
        h, w = 480, 640  # 默认图像尺寸
        self.vo = VisualOdometry(
            min_matches=50,
            max_distance=3.0,
            image_width=w,
            image_height=h,
            fov_horz_deg=args.fov_horz_deg,
            fov_vert_deg=args.fov_vert_deg,
        )
        logging.info("✓ Visual Odometry initialized")
        
        # 机器人位姿（全局坐标系）
        self.x = 0.0  # 位置 X（米）
        self.y = 0.0  # 位置 Y（米）
        self.theta = 0.0  # 朝向角度（弧度）
        
        # 用于航迹推算的时间戳
        self._last_time = time.time()
        self._last_cmd_v = 0.0
        self._last_cmd_w = 0.0
        
        # 初始化全局路径规划器
        logging.info("Initializing Global Planner...")
        try:
            self.global_planner = GlobalPlanner(
                map_path=args.map_path,
                resolution=args.map_resolution,
                robot_radius_meters=args.robot_radius,
                map_origin_x=args.map_origin_x,
                map_origin_y=args.map_origin_y,
            )
            logging.info("✓ Global Planner initialized")
        except Exception as e:
            logging.error(f"Global Planner 初始化失败: {e}")
            import traceback
            traceback.print_exc()
            self.global_planner = None
        
        # 初始化局部控制器（Pure Pursuit）
        logging.info("Initializing Pure Pursuit Controller...")
        self.controller = PurePursuitController(
            lookahead_dist=0.5,
            max_v=0.2,
            k_p=2.0,
            stop_dist=0.1
        )
        logging.info("✓ Pure Pursuit Controller initialized")
        
        # 导航状态
        self.nav_state = "IDLE"  # "IDLE" 或 "NAVIGATING"
        self.current_path = []  # 当前规划的路径
        self.target_point = None  # 当前目标点（用于可视化）
        
        # 动态障碍物处理
        self._temp_obstacle_time = None  # 临时障碍物添加时间
        self._temp_obstacle_pos = None  # 临时障碍物位置 (x, y)
        self._original_goal = None  # 原始目标位置（用于重新规划）
        
        # 鼠标回调相关
        self._map_window_name = "Global Map"
        self._mouse_click_pos = None  # 存储鼠标点击位置（像素坐标）

        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

        # 启动自然语言命令输入线程（模拟语音命令）
        self._command_thread = threading.Thread(target=self._command_input_loop, name="CommandInput", daemon=True)
        self._command_thread.start()
    
    @property
    def robot_pose(self) -> Tuple[float, float, float]:
        """获取机器人位姿"""
        return (self.x, self.y, self.theta)

    # ================= 自然语言导航相关 =================
    def _command_input_loop(self) -> None:
        """
        在单独线程中等待用户控制台输入，模拟语音命令。
        示例命令：Go to the kitchen
        """
        if not sys.stdin:
            logging.warning("标准输入不可用，命令输入线程将不工作")
            return

        print("\n=== 自然语言导航命令输入线程已启动 ===")
        print("示例：Go to the kitchen")
        print("注意：这里使用控制台输入模拟语音命令。")
        print("按 Ctrl+C 结束整个程序。\n")

        while True:
            try:
                text = input("NL Command > ").strip()
            except EOFError:
                logging.info("命令输入 EOF，结束命令线程")
                break
            except KeyboardInterrupt:
                # 交给主线程处理退出
                break

            if not text:
                continue

            try:
                self.process_command(text)
            except Exception as e:
                logging.error(f"处理命令时出错: {e}")

    def process_command(self, text: str) -> None:
        """
        处理自然语言导航命令：
        1) 使用 VLM 解析目标 key
        2) 在 self.semantic_map 中查找坐标
        3) 调用 global_planner 规划路径
        4) 设置 nav_state = 'NAVIGATING'
        """
        logging.info(f"收到自然语言命令: {text}")

        if not self.semantic_map:
            logging.warning("语义地图为空，无法执行自然语言导航")
            print("⚠ 语义地图为空，请先使用 build_semantic_map.py 标注位置")
            return

        # 如果 VLM 不可用，退化为简单字符串匹配
        target_key = None

        if getattr(self.vlm, "active", False):
            targets = list(self.semantic_map.keys())
            prompt = (
                f"User command: '{text}'. "
                f"Available targets: {targets}. "
                "Return JSON only, in this exact format: {\"target\": \"key_name\"}. "
                "If no target matches, return {\"target\": null}."
            )

            vlm_output = self.vlm.run_text(prompt, max_new_tokens=64)
            logging.info(f"VLM 命令解析输出: {vlm_output}")

            # 尝试从输出中解析 JSON
            import re
            json_text = None
            try:
                # 提取第一个 {...} 片段
                match = re.search(r"\{.*\}", vlm_output, re.DOTALL)
                if match:
                    json_text = match.group(0)
                    obj = json.loads(json_text)
                    if isinstance(obj, dict):
                        target_key = obj.get("target")
            except Exception as e:
                logging.warning(f"解析 VLM JSON 失败: {e} | 原始输出: {vlm_output!r}")
        else:
            logging.warning("VLM 未激活，将使用简单字符串匹配进行命令解析")

        # 如果 VLM 结果为空，尝试简单字符串匹配
        if not target_key:
            text_lower = text.lower()
            for key in self.semantic_map.keys():
                if key.lower() in text_lower:
                    target_key = key
                    break

        if not target_key:
            logging.warning(f"无法从命令中解析有效目标: {text}")
            print(f"⚠ 无法从命令中解析目标，请重试。可用目标: {list(self.semantic_map.keys())}")
            return

        if target_key not in self.semantic_map:
            logging.warning(f"VLM 解析出的目标不在语义地图中: {target_key}")
            print(f"⚠ 目标 '{target_key}' 不在语义地图中，可用目标: {list(self.semantic_map.keys())}")
            return

        goal_xy = self.semantic_map[target_key]
        if not (isinstance(goal_xy, (list, tuple)) and len(goal_xy) == 2):
            logging.warning(f"语义地图中目标格式错误: {target_key} -> {goal_xy}")
            print(f"⚠ 语义地图中目标格式错误: {target_key} -> {goal_xy}")
            return

        goal_x, goal_y = float(goal_xy[0]), float(goal_xy[1])
        start_pose = (self.x, self.y)
        goal_pose = (goal_x, goal_y)

        if self.global_planner is None:
            logging.warning("Global Planner 未初始化，无法规划自然语言导航路径")
            print("⚠ Global Planner 未初始化，无法规划路径")
            return

        logging.info(f"自然语言导航规划路径: {start_pose} -> {goal_pose} (target='{target_key}')")
        path = self.global_planner.plan_path(start_pose, goal_pose)

        if path and len(path) > 0:
            self.current_path = path
            self.nav_state = "NAVIGATING"
            self.current_target_name = target_key
            logging.info(f"✓ 自然语言导航路径规划成功: {len(path)} 个路径点，开始前往 {target_key}")
            print(f"✓ 正在前往: {target_key} ({goal_x:.2f}, {goal_y:.2f})，路径点数: {len(path)}")
        else:
            logging.warning("自然语言导航路径规划失败：无法找到路径")
            print("✗ 自然语言导航路径规划失败：无法找到路径")

    def handle_dynamic_obstacle(self, action_suggestion: str) -> None:
        """
        处理动态障碍物：根据VLM建议（如"nudge_left"）注入虚拟障碍物并重新规划路径
        
        Args:
            action_suggestion: VLM建议的动作（如"nudge_left", "nudge_right", "stop"等）
        """
        if self.global_planner is None:
            logging.warning("Global Planner 未初始化，无法处理动态障碍物")
            return
        
        # 检查是否包含动态障碍物相关的关键词
        action_lower = action_suggestion.lower()
        if "nudge" not in action_lower and "obstacle" not in action_lower and "avoid" not in action_lower:
            # 不是动态障碍物相关的建议，忽略
            return
        
        # 如果当前没有导航任务，无法处理动态障碍物
        if self.nav_state != "NAVIGATING" or not self.current_path:
            logging.info("当前未在导航中，忽略动态障碍物建议")
            return
        
        # 保存原始目标（如果还没有保存）
        if self._original_goal is None and self.current_path:
            self._original_goal = self.current_path[-1]
        
        # 获取当前机器人位姿
        rx, ry, theta = self.robot_pose
        
        # 计算机器人前方0.5米处的点
        obstacle_x = rx + 0.5 * np.cos(theta)
        obstacle_y = ry + 0.5 * np.sin(theta)
        
        # 检查是否已经添加了临时障碍物
        if self._temp_obstacle_pos is None:
            # 添加临时障碍物
            self.global_planner.add_temporary_obstacle(obstacle_x, obstacle_y, radius=0.3)
            self._temp_obstacle_pos = (obstacle_x, obstacle_y)
            self._temp_obstacle_time = time.time()
            
            logging.info(f"🚧 检测到动态障碍物，已注入虚拟障碍物: ({obstacle_x:.2f}, {obstacle_y:.2f})")
            print(f"🚧 动态障碍物检测: 已在前方0.5m处注入虚拟障碍物")
        
        # 重新规划路径
        if self._original_goal:
            goal_x, goal_y = self._original_goal
            current_pose = (rx, ry)
            goal_pose = (goal_x, goal_y)
            
            logging.info(f"🔄 重新规划路径以避开动态障碍物: {current_pose} -> {goal_pose}")
            new_path = self.global_planner.plan_path(current_pose, goal_pose)
            
            if new_path and len(new_path) > 0:
                self.current_path = new_path
                logging.info(f"✓ 重新规划成功: {len(new_path)} 个路径点")
                print(f"✓ 路径已重新规划以避开障碍物: {len(new_path)} 个路径点")
            else:
                logging.warning("重新规划失败：无法找到避开障碍物的路径")
                print("⚠ 重新规划失败：无法找到避开障碍物的路径")
                # 清除临时障碍物，恢复原始路径
                self._clear_temp_obstacle()
    
    def _clear_temp_obstacle(self) -> None:
        """
        清除临时障碍物并恢复原始路径
        """
        if self.global_planner is None:
            return
        
        if self._temp_obstacle_pos is not None:
            self.global_planner.clear_temporary_obstacles()
            self._temp_obstacle_pos = None
            self._temp_obstacle_time = None
            
            # 如果还有原始目标，重新规划路径
            if self._original_goal:
                rx, ry, _ = self.robot_pose
                current_pose = (rx, ry)
                goal_pose = self._original_goal
                
                new_path = self.global_planner.plan_path(current_pose, goal_pose)
                if new_path and len(new_path) > 0:
                    self.current_path = new_path
                    logging.info(f"✓ 已清除临时障碍物，恢复原始路径: {len(new_path)} 个路径点")
                else:
                    logging.warning("清除临时障碍物后重新规划失败")
            
            self._original_goal = None
    
    def _check_temp_obstacle_cleanup(self) -> None:
        """
        检查是否需要清理临时障碍物（5秒后或已通过障碍物）
        """
        if self._temp_obstacle_pos is None:
            return
        
        current_time = time.time()
        
        # 检查是否超过5秒
        if self._temp_obstacle_time and (current_time - self._temp_obstacle_time) > 5.0:
            logging.info("⏰ 临时障碍物已存在5秒，自动清除")
            self._clear_temp_obstacle()
            return
        
        # 检查是否已通过障碍物（机器人位置超过障碍物位置）
        if self._temp_obstacle_pos:
            obs_x, obs_y = self._temp_obstacle_pos
            rx, ry, theta = self.robot_pose
            
            # 计算机器人到障碍物的向量
            dx = obs_x - rx
            dy = obs_y - ry
            
            # 计算机器人前进方向
            forward_x = np.cos(theta)
            forward_y = np.sin(theta)
            
            # 如果障碍物在机器人后方（点积为负），说明已通过
            dot_product = dx * forward_x + dy * forward_y
            if dot_product < -0.3:  # 障碍物在后方0.3米以外
                logging.info("✓ 已通过临时障碍物，清除")
                self._clear_temp_obstacle()

    def _on_map_click(self, event, x, y, flags, param):
        """
        地图窗口鼠标点击回调函数
        
        Args:
            event: 鼠标事件类型
            x, y: 鼠标点击位置（像素坐标）
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.global_planner is None:
                logging.warning("Global Planner 未初始化，无法设置目标")
            return

            # 将像素坐标转换为世界坐标（米）
            # 注意：OpenCV 的 Y 轴向下，而世界坐标系的 Y 轴向上，需要翻转
            flipped_y = self.global_planner.map_height - y
            goal_x, goal_y = self.global_planner._pixel_to_world(x, flipped_y)
            
            logging.info(f"鼠标点击: 像素({x}, {y}) -> 世界坐标({goal_x:.2f}, {goal_y:.2f})")
            
            # 规划路径
            start_pose = (self.x, self.y)
            goal_pose = (goal_x, goal_y)
            
            logging.info(f"规划路径: ({start_pose[0]:.2f}, {start_pose[1]:.2f}) -> ({goal_pose[0]:.2f}, {goal_pose[1]:.2f})")
            path = self.global_planner.plan_path(start_pose, goal_pose)
            
            if path and len(path) > 0:
                self.current_path = path
                self.nav_state = "NAVIGATING"
                logging.info(f"✓ 路径规划成功: {len(path)} 个路径点，开始导航")
                print(f"✓ 路径规划成功: {len(path)} 个路径点，开始导航")
            else:
                logging.warning("✗ 路径规划失败：无法找到路径")
                print("✗ 路径规划失败：无法找到路径")
                self.current_path = []
                self.nav_state = "IDLE"

    def update_pose_from_vo(self, dx: float, dy: float, dtheta: float) -> None:
        """
        根据视觉里程计结果更新机器人位姿
        
        Args:
            dx: 前进距离（米，相机坐标系 Z 方向）
            dy: 横向位移（米，相机坐标系 X 方向）
            dtheta: 旋转角度（弧度，绕 Y 轴）
        """
        # 更新角度
        self.theta += dtheta
        
        # 将相机坐标系的运动转换到全局坐标系
        # 相机坐标系：X 向右，Y 向上，Z 向前
        # 全局坐标系：X 向前，Y 向左（或根据你的定义调整）
        # 这里假设：dx 是前进（Z），dy 是横向（X）
        # 在全局坐标系中：前进方向是当前朝向，横向是垂直于朝向
        
        # 更新位置（将相机坐标系的运动投影到全局坐标系）
        self.x += dx * np.cos(self.theta) - dy * np.sin(self.theta)
        self.y += dx * np.sin(self.theta) + dy * np.cos(self.theta)
    
    def on_connect(self, client, userdata, flags, rc, properties=None):
        logging.info(f"Connected to MQTT (rc={rc})")
        client.subscribe(self.args.image_topic)

    def on_message(self, client, userdata, msg):
        # 解码图像
        np_buf = np.frombuffer(msg.payload, dtype=np.uint8)
        image = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if image is None: return
        
        # 确保图像尺寸一致（用于 VO）
        image = cv2.resize(image, (640, 480))

        # 1. 深度感知 & 可视化
        # 获取原始深度图（用于视觉里程计和虚拟保险杠）
        depth_tensor = self.perception._infer_depth(image)
        depth_map = depth_tensor.cpu().numpy()  # 单位：米
        
        # 虚拟保险杠检查
        is_blocked, roi_info = self.perception.process(image, depth_map)
        
        # 生成网格和可视化
        grid, depth_vis, grid_vis = self.perception.get_local_grid(image)
        
        # 在深度图上绘制虚拟保险杠 ROI
        depth_vis = self.perception._draw_roi_on_depth(depth_vis, roi_info, is_blocked)
        
        # 2. 视觉里程计定位
        vo_dx, vo_dy, vo_dtheta = self.vo.update(image, depth_map)
        
        # 更新位姿
        if vo_dx != 0.0 or vo_dy != 0.0 or vo_dtheta != 0.0:
            # VO 跟踪成功，使用 VO 结果
            self.update_pose_from_vo(vo_dx, vo_dy, vo_dtheta)
            print(f"📍 VO: dx={vo_dx:.3f}m, dy={vo_dy:.3f}m, dtheta={np.rad2deg(vo_dtheta):.2f}° | Pose: x={self.x:.2f}m, y={self.y:.2f}m, θ={np.rad2deg(self.theta):.1f}°")
        else:
            # VO 跟踪失败，使用航迹推算作为后备
            current_time = time.time()
            dt = current_time - self._last_time
            self._last_time = current_time
            
            # 使用上一次的命令速度进行航迹推算
            if dt > 0 and dt < 1.0:  # 合理的时间间隔
                dead_reckon_dx = self._last_cmd_v * dt
                dead_reckon_dtheta = self._last_cmd_w * dt
                self.update_pose_from_vo(dead_reckon_dx, 0.0, dead_reckon_dtheta)
                print(f"📍 Dead Reckoning: dx={dead_reckon_dx:.3f}m, dtheta={np.rad2deg(dead_reckon_dtheta):.2f}° | Pose: x={self.x:.2f}m, y={self.y:.2f}m, θ={np.rad2deg(self.theta):.1f}°")
        
        # 3. VLM 语义理解（每30帧提交一次，避免过载）
        self._frame_count += 1
        if self._frame_count % 30 == 0:
            self.vlm.submit(image)

        # 获取最新的 VLM 结果
        vlm_text = self.vlm.get_last_result()
        
        # 3.5. 处理动态障碍物（如果VLM检测到）
        if vlm_text and self.nav_state == "NAVIGATING":
            # 尝试解析VLM JSON结果
            import re
            try:
                match = re.search(r"\{.*\}", vlm_text, re.DOTALL)
                if match:
                    json_text = match.group(0)
                    vlm_result = json.loads(json_text)
                    if isinstance(vlm_result, dict):
                        action_suggestion = vlm_result.get("action_suggestion", "")
                        if action_suggestion:
                            self.handle_dynamic_obstacle(action_suggestion)
            except Exception as e:
                # 如果解析失败，尝试从文本中提取关键词
                if any(keyword in vlm_text.lower() for keyword in ["nudge", "obstacle", "avoid", "blocked"]):
                    self.handle_dynamic_obstacle(vlm_text)
        
        # 检查临时障碍物清理
        self._check_temp_obstacle_cleanup()
        
        # 4. 准备显示图像（添加 VLM 文本）
        display_image = image.copy()
        
        # 在图像顶部显示 VLM 结果
        if vlm_text:
            # 计算文字大小和位置
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            color = (255, 255, 0)  # 黄色文字
            
            # 处理长文本：如果太长则换行
            max_width = display_image.shape[1] - 20
            words = vlm_text.split()
            lines = []
            current_line = ""
            
            for word in words:
                test_line = current_line + (" " if current_line else "") + word
                (text_width, _), _ = cv2.getTextSize(test_line, font, font_scale, thickness)
                if text_width > max_width and current_line:
                    lines.append(current_line)
                    current_line = word
                else:
                    current_line = test_line
            if current_line:
                lines.append(current_line)
            
            # 绘制半透明背景
            overlay = display_image.copy()
            y_start = 10
            y_end = 10 + len(lines) * 35 + 10
            cv2.rectangle(overlay, (10, y_start), (display_image.shape[1] - 10, y_end), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, display_image, 0.3, 0, display_image)
            
            # 绘制文字
            for i, line in enumerate(lines):
                y_pos = 35 + i * 35
                cv2.putText(display_image, line, (15, y_pos), font, font_scale, color, thickness)
        
        # 5. 规划与控制（Planning & Control）
        v = 0.0
        w = 0.0
        nav_finished = False
        
        if self.nav_state == "NAVIGATING" and self.current_path:
            # 使用 Pure Pursuit 控制器计算控制命令
            v, w, nav_finished, self.target_point = self.controller.compute_cmd(
                self.robot_pose, self.current_path
            )
            
            if nav_finished:
                self.nav_state = "IDLE"
                self.current_path = []
                self.target_point = None
                # 清除临时障碍物
                self._clear_temp_obstacle()
                logging.info("🎯 Goal Reached!")
                print("🎯 Goal Reached!")
        
        # 6. 安全检查层（Safety Layer - The Reflex）
        if is_blocked:
            # 紧急停止：覆盖控制命令
            v = 0.0
            w = 0.0
            print("🚫 OBSTACLE DETECTED! Emergency Stop!")
            logging.warning("OBSTACLE DETECTED! Emergency Stop!")
        
        # 7. 执行（Execution）
        # 保存命令速度（用于航迹推算）
        self._last_cmd_v = v
        self._last_cmd_w = w
        
        # 发送控制命令（MQTT）
        cmd = {"v": v, "w": w}
        # self.client.publish(self.args.cmd_topic, json.dumps(cmd))
        
        # 打印状态（每30帧）
        if self._frame_count % 30 == 0:
            if vlm_text:
                print(f"🧠 VLM: {vlm_text}")
            if self.nav_state == "NAVIGATING":
                print(f"🧭 Navigating: v={v:.3f}m/s, w={np.rad2deg(w):.1f}°/s")
        
        # 8. 可视化（Visualization）
        # 显示机器人视图（带 VLM 文本）
        cv2.imshow("Robot View", display_image)
        cv2.imshow("Depth Perception (Meters)", depth_vis)
        cv2.imshow("Occupancy Grid", grid_vis)

        # 9. 数据录制（Recording Mode）
        if self.record_data and (self._frame_count % 30 == 0):
            try:
                frame_name = f"frame_{self._record_frame_id:06d}.jpg"
                frame_path = self.rec_dir / frame_name
                # 保存当前原始图像（640x480 BGR）
                cv2.imwrite(str(frame_path), image)

                record = {
                    "frame_id": frame_name,
                    "pose": [float(self.x), float(self.y), float(self.theta)],
                }
                self.trajectory_records.append(record)

                # 将所有记录写入 JSON（方便后续直接读取为列表）
                with self.trajectory_file.open("w", encoding="utf-8") as f:
                    json.dump(self.trajectory_records, f, ensure_ascii=False, indent=2)

                self._record_frame_id += 1
            except Exception as e:
                logging.warning(f"录制数据时出错: {e}")
        
        # 显示全局地图（带路径和机器人位置）
        if self.global_planner:
            # 绘制地图、路径和机器人
            map_vis = self.global_planner.draw_path_on_map(
                robot_pose=(self.x, self.y),
                path=self.current_path,
                robot_theta=self.theta
            )
            
            # 如果有目标点，绘制前瞻向量
            if self.target_point:
                # 计算缩放因子（从地图分辨率）
                scale = 1.0 / self.global_planner.resolution
                # 计算偏移（地图原点）
                offset_x = -self.global_planner.map_origin_x * scale
                offset_y = -self.global_planner.map_origin_y * scale
                # 注意：OpenCV 的 Y 轴向下，需要翻转
                h, w = map_vis.shape[:2]
                offset_y = h - offset_y  # 翻转 Y 轴
                
                # 绘制前瞻向量（注意：draw_lookahead 期望世界坐标，需要转换）
                # 由于地图已经绘制了路径，我们只需要绘制前瞻线
                # 将机器人位置和目标点转换为像素坐标
                robot_px, robot_py = self.global_planner._world_to_pixel(self.x, self.y)
                target_px, target_py = self.global_planner._world_to_pixel(self.target_point[0], self.target_point[1])
                
                # 翻转 Y 轴（OpenCV 坐标系）
                robot_py = h - robot_py
                target_py = h - target_py
                
                # 绘制前瞻线（绿色）
                if 0 <= robot_px < w and 0 <= robot_py < h and 0 <= target_px < w and 0 <= target_py < h:
                    cv2.line(map_vis, (int(robot_px), int(robot_py)), (int(target_px), int(target_py)), (0, 255, 0), 2)
                    cv2.circle(map_vis, (int(target_px), int(target_py)), 5, (0, 255, 0), -1)
            
            # 添加状态文字
            status_text = f"State: {self.nav_state}"
            if self.nav_state == "NAVIGATING":
                status_text += f" | Path points: {len(self.current_path)}"
            cv2.putText(map_vis, status_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(map_vis, "Click on map to set goal", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            # 当前语义目标显示
            if self.current_target_name:
                cv2.putText(map_vis, f"Current Target: {self.current_target_name}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow(self._map_window_name, map_vis)
        
        cv2.waitKey(1)

    def start(self):
        self.client.connect(self.args.broker, self.args.port)

        # 设置地图窗口的鼠标回调（如果全局规划器已初始化）
        if self.global_planner:
            cv2.namedWindow(self._map_window_name)
            cv2.setMouseCallback(self._map_window_name, self._on_map_click)
            logging.info("✓ 地图窗口鼠标回调已设置（点击地图设置目标）")
        
        # 如果没有机器人发送图片，打开本地摄像头测试
        logging.info("Opening Local Webcam for testing...")
        cap = cv2.VideoCapture(0)
        
        try:
            while True:
                ret, frame = cap.read()
                if ret:
                    # 缩小一点以加快速度
                    frame = cv2.resize(frame, (640, 480))
                    # 模拟 MQTT 消息回调
                    class MockMsg: payload = cv2.imencode('.jpg', frame)[1].tobytes()
                    self.on_message(None, None, MockMsg())
                else:
                    break
        except KeyboardInterrupt:
            logging.info("用户中断")
        finally:
            # 清理资源
            cap.release()
            self.vlm.stop()
            cv2.destroyAllWindows()
        
        # self.client.loop_forever() # 真实连接机器人时用这个


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    brain = LaptopBrain(args)
    brain.start()

if __name__ == "__main__":
    main()