"""
RGB-D 视觉里程计模块

使用单目图像 + 度量深度图（来自 Depth-Anything-V2）实现视觉里程计。
通过特征点匹配和 3D 投影估计机器人位姿变化。
"""

import cv2
import numpy as np
import logging
from typing import Optional, Tuple


class VisualOdometry:
    """
    RGB-D 视觉里程计类
    
    使用 ORB 特征点检测和匹配，结合深度图进行 3D 投影，
    通过 PnP 求解估计帧间位姿变化。
    """
    
    def __init__(
        self,
        min_matches: int = 50,
        max_distance: float = 3.0,
        camera_fx: Optional[float] = None,
        camera_fy: Optional[float] = None,
        camera_cx: Optional[float] = None,
        camera_cy: Optional[float] = None,
        image_width: int = 640,
        image_height: int = 480,
        fov_horz_deg: float = 70.0,
        fov_vert_deg: float = 60.0,
    ):
        """
        初始化视觉里程计
        
        Args:
            min_matches: 最小匹配点数量，低于此值返回零运动
            max_distance: 最大有效深度（米），超过此值的点将被忽略
            camera_fx, camera_fy: 相机焦距（像素），如果为 None 则从 FOV 估算
            camera_cx, camera_cy: 相机主点（像素），如果为 None 则使用图像中心
            image_width, image_height: 图像尺寸
            fov_horz_deg, fov_vert_deg: 水平和垂直视场角（度）
        """
        self.min_matches = min_matches
        self.max_distance = max_distance
        
        # 图像尺寸
        self.image_width = image_width
        self.image_height = image_height
        
        # 计算相机内参（如果未提供）
        if camera_cx is None:
            camera_cx = image_width / 2.0
        if camera_cy is None:
            camera_cy = image_height / 2.0
        
        if camera_fx is None:
            # 从 FOV 估算焦距
            camera_fx = image_width / (2.0 * np.tan(np.deg2rad(fov_horz_deg) / 2.0))
        if camera_fy is None:
            camera_fy = image_height / (2.0 * np.tan(np.deg2rad(fov_vert_deg) / 2.0))
        
        # 相机内参矩阵
        self.camera_matrix = np.array([
            [camera_fx, 0, camera_cx],
            [0, camera_fy, camera_cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # 畸变系数（假设无畸变）
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float32)
        
        # ORB 特征检测器
        self.orb = cv2.ORB_create(
            nfeatures=2000,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=20
        )
        
        # 暴力匹配器（Hamming 距离用于 ORB）
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        # 存储上一帧的数据
        self.prev_image: Optional[np.ndarray] = None
        self.prev_depth: Optional[np.ndarray] = None
        self.prev_keypoints: Optional[list] = None
        self.prev_descriptors: Optional[np.ndarray] = None
        
        # 累计位姿（用于调试）
        self.accumulated_x = 0.0
        self.accumulated_y = 0.0
        self.accumulated_theta = 0.0
        
        logging.info(f"VisualOdometry 初始化完成")
        logging.info(f"  相机内参: fx={camera_fx:.1f}, fy={camera_fy:.1f}, cx={camera_cx:.1f}, cy={camera_cy:.1f}")
        logging.info(f"  最小匹配点数: {min_matches}, 最大深度: {max_distance}m")
    
    def _pixel_to_3d(self, u: float, v: float, depth: float) -> Optional[np.ndarray]:
        """
        将像素坐标和深度转换为 3D 点（相机坐标系）
        
        Args:
            u, v: 像素坐标
            depth: 深度值（米）
        
        Returns:
            3D 点 [x, y, z] 或 None（如果深度无效）
        """
        if depth <= 0 or depth > self.max_distance:
            return None
        
        # 使用相机内参反投影
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]
        
        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth
        
        return np.array([x, y, z], dtype=np.float32)
    
    def update(self, image: np.ndarray, depth_map: np.ndarray) -> Tuple[float, float, float]:
        """
        更新视觉里程计，计算相对运动
        
        Args:
            image: 当前帧图像（BGR 格式）
            depth_map: 当前帧深度图（米，与图像同尺寸）
        
        Returns:
            (dx, dy, dtheta): 相对运动
                - dx: 前进距离（米，正数表示前进）
                - dy: 横向位移（米，正数表示向右）
                - dtheta: 旋转角度（弧度，正数表示逆时针）
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 确保深度图尺寸匹配
        if depth_map.shape[:2] != gray.shape[:2]:
            depth_map = cv2.resize(depth_map, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        
        # 检测当前帧的关键点和描述符
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        
        # 如果是第一帧，只存储数据，返回零运动
        if self.prev_image is None or self.prev_keypoints is None or self.prev_descriptors is None:
            self.prev_image = gray.copy()
            self.prev_depth = depth_map.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return 0.0, 0.0, 0.0
        
        # 如果没有足够的特征点，返回零运动
        if descriptors is None or len(keypoints) < self.min_matches // 2:
            logging.warning(f"当前帧特征点不足: {len(keypoints) if descriptors is None else 0}")
            self.prev_image = gray.copy()
            self.prev_depth = depth_map.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return 0.0, 0.0, 0.0
        
        # 匹配特征点
        try:
            matches = self.matcher.knnMatch(self.prev_descriptors, descriptors, k=2)
        except Exception as e:
            logging.warning(f"特征匹配失败: {e}")
            self.prev_image = gray.copy()
            self.prev_depth = depth_map.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return 0.0, 0.0, 0.0
        
        # 使用 Lowe's ratio test 过滤匹配
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:  # Lowe's ratio test
                    good_matches.append(m)
        
        if len(good_matches) < self.min_matches:
            logging.warning(f"匹配点不足: {len(good_matches)} < {self.min_matches}")
            self.prev_image = gray.copy()
            self.prev_depth = depth_map.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return 0.0, 0.0, 0.0
        
        # 提取匹配点的 2D 坐标和对应的 3D 点
        prev_points_2d = []
        curr_points_2d = []
        prev_points_3d = []
        
        for match in good_matches:
            # 上一帧的点（3D 点）
            prev_kp = self.prev_keypoints[match.queryIdx]
            prev_u, prev_v = prev_kp.pt
            
            # 确保坐标在图像范围内
            prev_u = int(np.clip(prev_u, 0, self.prev_depth.shape[1] - 1))
            prev_v = int(np.clip(prev_v, 0, self.prev_depth.shape[0] - 1))
            prev_depth = self.prev_depth[prev_v, prev_u]
            
            # 转换为 3D 点
            prev_point_3d = self._pixel_to_3d(prev_u, prev_v, prev_depth)
            if prev_point_3d is None:
                continue
            
            # 当前帧的点（2D 点）
            curr_kp = keypoints[match.trainIdx]
            curr_u, curr_v = curr_kp.pt
            
            prev_points_2d.append([prev_u, prev_v])
            curr_points_2d.append([curr_u, curr_v])
            prev_points_3d.append(prev_point_3d)
        
        if len(prev_points_3d) < self.min_matches:
            logging.warning(f"有效 3D 点不足: {len(prev_points_3d)} < {self.min_matches}")
            self.prev_image = gray.copy()
            self.prev_depth = depth_map.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return 0.0, 0.0, 0.0
        
        # 转换为 numpy 数组
        prev_points_2d = np.array(prev_points_2d, dtype=np.float32)
        curr_points_2d = np.array(curr_points_2d, dtype=np.float32)
        prev_points_3d = np.array(prev_points_3d, dtype=np.float32)
        
        # 使用 PnP 求解位姿
        try:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                prev_points_3d,  # 3D 点（上一帧）
                curr_points_2d,  # 2D 点（当前帧）
                self.camera_matrix,
                self.dist_coeffs,
                reprojectionError=2.0,  # 重投影误差阈值（像素）
                confidence=0.99,
                iterationsCount=100,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if not success or inliers is None or len(inliers) < self.min_matches:
                logging.warning(f"PnP 求解失败或内点不足: success={success}, inliers={len(inliers) if inliers is not None else 0}")
                self.prev_image = gray.copy()
                self.prev_depth = depth_map.copy()
                self.prev_keypoints = keypoints
                self.prev_descriptors = descriptors
                return 0.0, 0.0, 0.0
            
            # 将旋转向量转换为旋转矩阵
            R, _ = cv2.Rodrigues(rvec)
            
            # 提取相对运动
            # 注意：tvec 是从上一帧到当前帧的平移（在上一帧的坐标系中）
            # 我们需要将其转换到当前帧的坐标系
            tvec_world = -R.T @ tvec  # 转换到世界坐标系（简化：假设上一帧为原点）
            
            # 提取平移分量
            dx = float(tvec_world[2, 0])  # 前进距离（Z 方向）
            dy = float(tvec_world[0, 0])  # 横向位移（X 方向）
            
            # 提取旋转角度（绕 Y 轴的旋转，即偏航角）
            # 从旋转矩阵中提取欧拉角
            sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
            singular = sy < 1e-6
            
            if not singular:
                dtheta = np.arctan2(R[1, 0], R[0, 0])
            else:
                dtheta = np.arctan2(-R[0, 1], R[1, 1])
            
            # 更新累计位姿（用于调试）
            self.accumulated_x += dx
            self.accumulated_y += dy
            self.accumulated_theta += dtheta
            
            # 更新上一帧数据
            self.prev_image = gray.copy()
            self.prev_depth = depth_map.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            
            return dx, dy, dtheta
            
        except Exception as e:
            logging.warning(f"位姿估计失败: {e}")
            self.prev_image = gray.copy()
            self.prev_depth = depth_map.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return 0.0, 0.0, 0.0
    
    def reset(self) -> None:
        """重置视觉里程计（清除历史数据）"""
        self.prev_image = None
        self.prev_depth = None
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.accumulated_x = 0.0
        self.accumulated_y = 0.0
        self.accumulated_theta = 0.0
        logging.info("VisualOdometry 已重置")
    
    def get_accumulated_pose(self) -> Tuple[float, float, float]:
        """获取累计位姿（用于调试）"""
        return self.accumulated_x, self.accumulated_y, self.accumulated_theta

