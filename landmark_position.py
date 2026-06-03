"""
地标位置计算模块

从 VLM 检测到的边界框、深度图、VO 位姿和对齐参数计算地标在世界地图坐标系中的位置。
"""

import numpy as np
from typing import Tuple, Optional


def calculate_landmark_position(
    bbox: Tuple[float, float, float, float],
    depth_map: np.ndarray,
    vo_pose: Tuple[float, float, float],
    alignment_params: Tuple[float, float, float],
    image_width: int = 640,
    image_height: int = 480,
    focal_length: Optional[float] = None,
    fov_horz_deg: float = 70.0,
) -> Tuple[float, float]:
    """
    计算地标在世界地图坐标系中的位置
    
    Args:
        bbox: 边界框 [u1, v1, u2, v2]（像素坐标，左上角和右下角）
        depth_map: 深度图（单位：米，形状为 [H, W]）
        vo_pose: VO 位姿 (x, y, theta)（世界坐标，米和弧度）
        alignment_params: 对齐参数 (offset_x, offset_y, rotation)（米、米、弧度）
        image_width: 图像宽度（像素）
        image_height: 图像高度（像素）
        focal_length: 相机焦距（像素），如果为 None 则从 FOV 估算
        fov_horz_deg: 水平视场角（度），用于估算焦距
    
    Returns:
        地标在世界地图坐标系中的位置 (x, y)（米）
    
    Step 1: 从 bbox ROI 提取中值深度
    Step 2: 计算相机坐标系下的坐标
    Step 3: 转换到 VO 世界坐标系
    Step 4: 应用对齐参数转换到 Polycam 地图坐标系
    """
    u1, v1, u2, v2 = bbox
    
    # ================= Step 1: 提取中值深度 =================
    # 确保边界框在图像范围内
    u1 = max(0, min(int(u1), depth_map.shape[1] - 1))
    v1 = max(0, min(int(v1), depth_map.shape[0] - 1))
    u2 = max(0, min(int(u2), depth_map.shape[1] - 1))
    v2 = max(0, min(int(v2), depth_map.shape[0] - 1))
    
    # 提取 ROI 区域
    roi = depth_map[v1:v2+1, u1:u2+1]
    
    # 过滤无效深度值（<= 0 或过大）
    valid_depths = roi[roi > 0]
    if len(valid_depths) == 0:
        raise ValueError(f"边界框 ROI 内无有效深度值: bbox=({u1}, {v1}, {u2}, {v2})")
    
    # 计算中值深度
    d = float(np.median(valid_depths))
    
    # ================= Step 2: 计算相机坐标系 =================
    # 计算边界框中心
    cx = (u1 + u2) / 2.0
    cy = (v1 + v2) / 2.0
    
    # 图像中心
    image_center_x = image_width / 2.0
    
    # 估算焦距（如果未提供）
    if focal_length is None:
        focal_length = image_width / (2.0 * np.tan(np.deg2rad(fov_horz_deg) / 2.0))
    
    # 计算横向偏移（相机坐标系：x 向右，z 向前）
    # x_cam = (cx - image_center_x) * d / focal_length
    x_cam = (cx - image_center_x) * d / focal_length
    
    # 前向距离（相机坐标系：z 向前）
    z_cam = d
    
    # ================= Step 3: 转换到 VO 世界坐标系 =================
    vo_x, vo_y, vo_theta = vo_pose
    
    # 将相机坐标系中的点 (x_cam, z_cam) 旋转 vo_theta 角度
    # 相机坐标系：x 向右，z 向前（相对于机器人）
    # 旋转后得到世界坐标系中的相对位置
    cos_theta = np.cos(vo_theta)
    sin_theta = np.sin(vo_theta)
    
    # 旋转向量 (x_cam, z_cam) by vo_theta
    # 在 2D 平面中，旋转矩阵为：
    # [cos(θ) -sin(θ)] [x]
    # [sin(θ)  cos(θ)] [z]
    x_world = x_cam * cos_theta - z_cam * sin_theta
    y_world = x_cam * sin_theta + z_cam * cos_theta
    
    # 加上 VO 位姿的平移（机器人位置）
    x_world += vo_x
    y_world += vo_y
    
    # ================= Step 4: 应用对齐参数转换到 Polycam 地图坐标系 =================
    offset_x, offset_y, rotation = alignment_params
    
    # 构建旋转矩阵（绕 Z 轴旋转）
    cos_align = np.cos(rotation)
    sin_align = np.sin(rotation)
    
    # 先旋转，再平移
    x_map = x_world * cos_align - y_world * sin_align + offset_x
    y_map = x_world * sin_align + y_world * cos_align + offset_y
    
    return (float(x_map), float(y_map))


def build_alignment_transform(
    offset_x: float,
    offset_y: float,
    rotation: float,
) -> np.ndarray:
    """
    构建对齐变换矩阵（齐次坐标）
    
    Args:
        offset_x: X 方向偏移（米）
        offset_y: Y 方向偏移（米）
        rotation: 旋转角度（弧度）
    
    Returns:
        3x3 齐次变换矩阵
    """
    cos_r = np.cos(rotation)
    sin_r = np.sin(rotation)
    
    # 构建旋转+平移矩阵
    transform = np.array([
        [cos_r, -sin_r, offset_x],
        [sin_r,  cos_r, offset_y],
        [0,      0,     1],
    ], dtype=np.float64)
    
    return transform


def apply_alignment_transform(
    points: np.ndarray,
    alignment_params: Tuple[float, float, float],
) -> np.ndarray:
    """
    批量应用对齐变换
    
    Args:
        points: Nx2 数组，每行是一个 (x, y) 点（VO 世界坐标系）
        alignment_params: 对齐参数 (offset_x, offset_y, rotation)
    
    Returns:
        Nx2 数组，变换后的点（Polycam 地图坐标系）
    """
    offset_x, offset_y, rotation = alignment_params
    
    # 构建变换矩阵
    transform = build_alignment_transform(offset_x, offset_y, rotation)
    
    # 转换为齐次坐标
    n_points = points.shape[0]
    points_homogeneous = np.ones((n_points, 3))
    points_homogeneous[:, :2] = points
    
    # 应用变换
    transformed_homogeneous = (transform @ points_homogeneous.T).T
    
    # 提取前两列
    return transformed_homogeneous[:, :2]


def calculate_robot_pose_from_landmark(
    landmark_coords: Tuple[float, float],
    landmark_facing: float,
    bbox_center_x: float,
    measured_distance: float,
    image_width: int = 640,
    fov_horz_deg: float = 70.0,
) -> Tuple[float, float, float]:
    """
    从地标位置反推机器人位姿（用于自动定位）
    
    假设：机器人正看着地标，通过视觉偏移和测量距离计算机器人相对于地标的位置和朝向。
    
    Args:
        landmark_coords: 地标在世界坐标系中的位置 (Lx, Ly)（米）
        landmark_facing: 地标的朝向角 θL（弧度，地标面向的方向）
        bbox_center_x: 边界框中心在图像中的 x 坐标（像素）
        measured_distance: 测量到的距离 d（米，从机器人到地标的距离）
        image_width: 图像宽度（像素）
        fov_horz_deg: 水平视场角（度）
    
    Returns:
        机器人位姿 (xR, yR, θR)（米、米、弧度）
    
    数学逻辑：
    1. 计算视觉偏移角 α：
       α = (bbox_center_x - img_width/2) / img_width × FOV_horizontal
       如果物体在图像右侧，α > 0
    
    2. 计算机器人朝向 θR：
       θR = θL + π + α
       （机器人朝向 = 地标朝向的反方向 + 视觉偏移）
    
    3. 计算机器人位置：
       xR = Lx + d × cos(θL + π + α)
       yR = Ly + d × sin(θL + π + α)
       （机器人位置 = 地标位置 + 距离向量，从地标指向机器人）
    """
    Lx, Ly = landmark_coords
    θL = landmark_facing
    d = measured_distance
    
    # ================= Step 1: 计算视觉偏移角 α =================
    # 计算边界框中心相对于图像中心的偏移（归一化到 [-0.5, 0.5]）
    offset_normalized = (bbox_center_x - image_width / 2.0) / image_width
    
    # 转换为角度（弧度）
    fov_horz_rad = np.deg2rad(fov_horz_deg)
    α = offset_normalized * fov_horz_rad
    
    # 如果物体在图像右侧，α > 0
    
    # ================= Step 2: 计算机器人朝向 θR =================
    # θR = θL + π + α
    # 含义：机器人朝向 = 地标朝向的反方向 + 视觉偏移
    θR = θL + np.pi + α
    
    # 归一化角度到 [-π, π]
    θR = np.arctan2(np.sin(θR), np.cos(θR))
    
    # ================= Step 3: 计算机器人位置 =================
    # xR = Lx + d × cos(θL + π + α)
    # yR = Ly + d × sin(θL + π + α)
    # 含义：机器人位置 = 地标位置 + 距离向量（从地标指向机器人）
    # 方向角：θL + π + α = θR（已经计算过）
    
    xR = Lx + d * np.cos(θR)
    yR = Ly + d * np.sin(θR)
    
    return (float(xR), float(yR), float(θR))

