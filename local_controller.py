"""
局部路径跟踪控制器模块

实现 Pure Pursuit（纯跟踪）算法，用于跟踪全局路径规划器生成的路径。
"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional


class PurePursuitController:
    """
    纯跟踪控制器（Pure Pursuit Controller）
    
    使用前瞻距离（lookahead distance）在路径上选择目标点，
    计算曲率和角速度来跟踪路径。
    """
    
    def __init__(
        self,
        lookahead_dist: float = 0.5,
        max_v: float = 0.2,
        k_p: float = 2.0,
        stop_dist: float = 0.1
    ):
        """
        初始化纯跟踪控制器
        
        Args:
            lookahead_dist: 前瞻距离（米），控制机器人看多远
            max_v: 最大线速度（米/秒）
            k_p: 转向增益，控制转向的敏感度
            stop_dist: 停止距离（米），距离目标点小于此距离时停止
        """
        self.lookahead_dist = lookahead_dist
        self.max_v = max_v
        self.k_p = k_p
        self.stop_dist = stop_dist
        
        logging.info(f"PurePursuitController initialized: "
                    f"lookahead={lookahead_dist}m, max_v={max_v}m/s, k_p={k_p}, stop_dist={stop_dist}m")
    
    def compute_cmd(
        self,
        robot_pose: Tuple[float, float, float],
        path: List[Tuple[float, float]]
    ) -> Tuple[float, float, bool, Optional[Tuple[float, float]]]:
        """
        计算控制命令（线速度和角速度）
        
        Args:
            robot_pose: 机器人位姿 (x, y, theta)，theta 为弧度
            path: 路径点列表，每个点为 (x, y) 元组，单位：米
        
        Returns:
            (v, w, finished, target_point):
                - v: 线速度（米/秒）
                - w: 角速度（弧度/秒）
                - finished: 是否到达终点
                - target_point: 当前目标点 (x, y)，如果已完成则为 None
        """
        if not path or len(path) == 0:
            logging.warning("路径为空，返回零速度")
            return 0.0, 0.0, True, None
        
        robot_x, robot_y, robot_theta = robot_pose
        
        # Step 1: 路径修剪（Pruning）
        # 找到路径上离机器人最近的点，丢弃该点之前的所有点
        closest_idx = 0
        min_dist = float('inf')
        
        for i, waypoint in enumerate(path):
            dx = waypoint[0] - robot_x
            dy = waypoint[1] - robot_y
            dist = np.sqrt(dx * dx + dy * dy)
            
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        
        # 修剪路径：保留从最近点开始的所有点
        pruned_path = path[closest_idx:]
        
        if len(pruned_path) == 0:
            logging.warning("修剪后路径为空，返回零速度")
            return 0.0, 0.0, True, None
        
        # Step 2: 目标点选择（Targeting）
        # 在剩余路径中找到第一个距离 >= lookahead_dist 的点
        target_point = None
        target_idx = None
        
        for i, waypoint in enumerate(pruned_path):
            dx = waypoint[0] - robot_x
            dy = waypoint[1] - robot_y
            dist = np.sqrt(dx * dx + dy * dy)
            
            if dist >= self.lookahead_dist:
                target_point = waypoint
                target_idx = i
                break
        
        # 边缘情况：如果没有点足够远，选择路径的最后一个点
        if target_point is None:
            target_point = pruned_path[-1]
            target_idx = len(pruned_path) - 1
        
        # Step 4: 目标检查（Goal Check）
        # 检查是否到达路径的最后一个点
        last_point = path[-1]
        dx_to_goal = last_point[0] - robot_x
        dy_to_goal = last_point[1] - robot_y
        dist_to_goal = np.sqrt(dx_to_goal * dx_to_goal + dy_to_goal * dy_to_goal)
        
        if dist_to_goal < self.stop_dist:
            logging.info(f"到达目标点，距离: {dist_to_goal:.3f}m < {self.stop_dist}m")
            return 0.0, 0.0, True, None
        
        # Step 3: 控制计算（Control）
        # 将目标点从世界坐标系转换到机器人坐标系
        # 世界坐标系到机器人坐标系的变换：
        # 1. 平移到机器人位置
        # 2. 旋转 -theta 角度
        
        # 平移
        dx_world = target_point[0] - robot_x
        dy_world = target_point[1] - robot_y
        
        # 旋转到机器人坐标系
        cos_theta = np.cos(-robot_theta)
        sin_theta = np.sin(-robot_theta)
        dx_robot = dx_world * cos_theta - dy_world * sin_theta
        dy_robot = dx_world * sin_theta + dy_world * cos_theta
        
        # 计算曲率：gamma = 2 * dy / (lookahead_dist^2)
        # 使用设定的 lookahead_dist（即使实际距离可能不同）
        if self.lookahead_dist > 1e-6:  # 避免除零
            gamma = 2.0 * dy_robot / (self.lookahead_dist * self.lookahead_dist)
        else:
            gamma = 0.0
        
        # 计算速度
        # 可以根据曲率调整速度（曲率越大，速度越小）
        curvature_factor = 1.0 / (1.0 + abs(gamma) * 0.5)  # 简单的速度缩放
        v = self.max_v * curvature_factor
        
        # 计算角速度：w = v * gamma * k_p
        w = v * gamma * self.k_p
        
        # 限制角速度范围（可选，防止过度转向）
        max_w = 1.0  # 最大角速度（弧度/秒）
        if abs(w) > max_w:
            w = max_w if w > 0 else -max_w
        
        return v, w, False, target_point
    
    def draw_lookahead(
        self,
        image: np.ndarray,
        robot_pose: Tuple[float, float, float],
        target_point: Optional[Tuple[float, float]],
        scale: float = 1.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0
    ) -> np.ndarray:
        """
        在图像上绘制前瞻向量（用于调试）
        
        Args:
            image: 输入图像（BGR格式）
            robot_pose: 机器人位姿 (x, y, theta)
            target_point: 目标点 (x, y)，如果为 None 则不绘制
            scale: 坐标缩放因子（像素/米），用于将世界坐标转换为像素坐标
            offset_x: X 轴偏移（像素）
            offset_y: Y 轴偏移（像素）
        
        Returns:
            绘制后的图像
        """
        if target_point is None:
            return image
        
        robot_x, robot_y, robot_theta = robot_pose
        
        # 转换世界坐标到像素坐标
        robot_px = int(robot_x * scale + offset_x)
        robot_py = int(robot_y * scale + offset_y)
        target_px = int(target_point[0] * scale + offset_x)
        target_py = int(target_point[1] * scale + offset_y)
        
        # 确保坐标在图像范围内
        h, w = image.shape[:2]
        robot_px = max(0, min(w - 1, robot_px))
        robot_py = max(0, min(h - 1, robot_py))
        target_px = max(0, min(w - 1, target_px))
        target_py = max(0, min(h - 1, target_py))
        
        # 绘制机器人位置（红色圆点）
        cv2.circle(image, (robot_px, robot_py), 5, (0, 0, 255), -1)
        
        # 绘制机器人朝向（红色箭头）
        arrow_length = 20
        end_x = int(robot_px + arrow_length * np.cos(robot_theta))
        end_y = int(robot_py + arrow_length * np.sin(robot_theta))
        cv2.arrowedLine(image, (robot_px, robot_py), (end_x, end_y), (0, 0, 255), 2, tipLength=0.3)
        
        # 绘制前瞻向量（绿色线）
        cv2.line(image, (robot_px, robot_py), (target_px, target_py), (0, 255, 0), 2)
        
        # 绘制目标点（绿色圆点）
        cv2.circle(image, (target_px, target_py), 5, (0, 255, 0), -1)
        
        # 绘制前瞻距离圆（虚线圆）
        lookahead_pixels = int(self.lookahead_dist * scale)
        cv2.circle(image, (robot_px, robot_py), lookahead_pixels, (0, 255, 255), 1, lineType=cv2.LINE_AA)
        
        return image
    
    def draw_path_on_image(
        self,
        image: np.ndarray,
        path: List[Tuple[float, float]],
        robot_pose: Tuple[float, float, float],
        target_point: Optional[Tuple[float, float]] = None,
        scale: float = 1.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0
    ) -> np.ndarray:
        """
        在图像上绘制完整路径和前瞻向量
        
        Args:
            image: 输入图像（BGR格式）
            path: 路径点列表
            robot_pose: 机器人位姿 (x, y, theta)
            target_point: 目标点（可选）
            scale: 坐标缩放因子（像素/米）
            offset_x: X 轴偏移（像素）
            offset_y: Y 轴偏移（像素）
        
        Returns:
            绘制后的图像
        """
        if not path:
            return image
        
        # 绘制路径（蓝色线）
        for i in range(len(path) - 1):
            p1 = path[i]
            p2 = path[i + 1]
            px1 = int(p1[0] * scale + offset_x)
            py1 = int(p1[1] * scale + offset_y)
            px2 = int(p2[0] * scale + offset_x)
            py2 = int(p2[1] * scale + offset_y)
            
            # 确保坐标在图像范围内
            h, w = image.shape[:2]
            px1 = max(0, min(w - 1, px1))
            py1 = max(0, min(h - 1, py1))
            px2 = max(0, min(w - 1, px2))
            py2 = max(0, min(h - 1, py2))
            
            cv2.line(image, (px1, py1), (px2, py2), (255, 0, 0), 2)
        
        # 绘制路径点（蓝色小圆点）
        for waypoint in path:
            px = int(waypoint[0] * scale + offset_x)
            py = int(waypoint[1] * scale + offset_y)
            h, w = image.shape[:2]
            px = max(0, min(w - 1, px))
            py = max(0, min(h - 1, py))
            cv2.circle(image, (px, py), 3, (255, 0, 0), -1)
        
        # 绘制前瞻向量
        if target_point:
            image = self.draw_lookahead(image, robot_pose, target_point, scale, offset_x, offset_y)
        
        return image

