"""
全局路径规划器模块

使用静态地图进行 A* 路径规划，支持机器人半径膨胀和可视化。
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Tuple, Optional

try:
    from pathfinding.core.diagonal_movement import DiagonalMovement
    from pathfinding.core.grid import Grid
    from pathfinding.finder.a_star import AStarFinder
    PATHFINDING_AVAILABLE = True
except ImportError:
    PATHFINDING_AVAILABLE = False
    logging.warning("pathfinding 库未安装，将使用简化的 A* 实现。建议安装: pip install pathfinding")


class GlobalPlanner:
    """
    全局路径规划器类
    
    使用静态地图进行 A* 路径规划，支持：
    - 地图加载和处理
    - 机器人半径膨胀
    - A* 路径规划
    - 坐标转换（米 ↔ 像素）
    - 路径可视化
    """
    
    def __init__(
        self,
        map_path: str,
        resolution: float,
        robot_radius_meters: float = 0.3,
        map_origin_x: float = 0.0,
        map_origin_y: float = 0.0,
    ):
        """
        初始化全局路径规划器
        
        Args:
            map_path: 地图图像文件路径
            resolution: 地图分辨率（米/像素）
            robot_radius_meters: 机器人半径（米），用于膨胀障碍物
            map_origin_x: 地图原点 X 坐标（米）
            map_origin_y: 地图原点 Y 坐标（米）
        """
        self.resolution = resolution  # 米/像素
        self.robot_radius_meters = robot_radius_meters
        self.map_origin_x = map_origin_x
        self.map_origin_y = map_origin_y
        
        # 加载和处理地图
        map_path_obj = Path(map_path)
        if not map_path_obj.exists():
            # 尝试相对路径
            map_path_obj = Path(__file__).parent / map_path
            if not map_path_obj.exists():
                raise FileNotFoundError(f"地图文件未找到: {map_path}")
        
        logging.info(f"正在加载地图: {map_path_obj}")
        self.original_map = cv2.imread(str(map_path_obj))
        
        if self.original_map is None:
            raise ValueError(f"无法加载地图图像: {map_path_obj}")
        
        # 处理地图
        self._process_map()
        
        logging.info(f"地图加载完成: {self.map_height}x{self.map_width} 像素")
        logging.info(f"地图分辨率: {resolution} 米/像素")
        logging.info(f"地图范围: {self.map_width * resolution:.2f}m x {self.map_height * resolution:.2f}m")
        logging.info(f"机器人半径: {robot_radius_meters}m (膨胀 {self.inflation_pixels} 像素)")
    
    def _process_map(self) -> None:
        """
        处理地图：灰度化、二值化、膨胀
        
        地图格式：浅米色地板（亮色），黑色或深灰色障碍物（暗色）
        使用阈值 230：比 230 暗的像素被认为是障碍物
        """
        # 转换为灰度图
        if len(self.original_map.shape) == 3:
            gray = cv2.cvtColor(self.original_map, cv2.COLOR_BGR2GRAY)
        else:
            gray = self.original_map.copy()
        
        # 二值化：识别障碍物
        # 阈值 230：比这个值暗的像素（黑色/深灰色障碍物）变成 255（白色）
        # 比这个值亮的像素（浅米色地板）变成 0（黑色）
        # THRESH_BINARY_INV: 反转，使得暗色变成 255，亮色变成 0
        threshold_value = 230  # 可根据地板亮度调整（地板很亮，墙壁很暗）
        _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY_INV)
        
        # binary 现在：0=自由空间（地板），255=障碍物（墙壁/家具）
        # 但我们需要 free_space_map：255=自由空间，0=障碍物
        # 所以需要再次反转
        self.free_space_map = 255 - binary
        
        # 保存处理后的地图用于调试
        self.processed_binary = binary.copy()
        
        # 计算膨胀像素数
        # 机器人半径 0.3m，分辨率 0.025m/pixel = 12 像素
        # 但膨胀 12 像素可能太大，导致狭窄通道被阻塞
        raw_inflation = int(self.robot_radius_meters / self.resolution)
        # 限制最大膨胀值，避免过度阻塞路径
        max_inflation = 8  # 最大膨胀 8 像素（约 0.2m）
        self.inflation_pixels = min(raw_inflation, max_inflation)
        if raw_inflation > max_inflation:
            logging.warning(f"原始膨胀像素数 {raw_inflation} 过大，限制为 {max_inflation} 像素（约 {max_inflation * self.resolution:.2f}m）")
        
        # 膨胀操作：缩小自由空间（扩大障碍物）
        if self.inflation_pixels > 0:
            kernel = np.ones((2 * self.inflation_pixels + 1, 2 * self.inflation_pixels + 1), np.uint8)
            # 对障碍物进行膨胀（即对自由空间进行腐蚀）
            self.inflated_map = cv2.erode(self.free_space_map, kernel, iterations=1)
        else:
            self.inflated_map = self.free_space_map.copy()
        
        # 保存地图尺寸
        self.map_height, self.map_width = self.inflated_map.shape[:2]
        
        # 创建用于路径规划的网格
        # pathfinding 库的 Grid: 0=障碍物（不可通行），1（或>0）=可通行
        # inflated_map: 255=自由空间（白色），0=障碍物（黑色）
        # 所以：inflated_map // 255 将 255→1（可通行），0→0（障碍物）
        self.grid_map = self.inflated_map // 255  # 255→1（可通行），0→0（障碍物）
        
        # 保存原始网格地图（用于临时障碍物清除）
        self.original_grid_map = self.grid_map.copy()
        
        # 临时障碍物列表：存储 (x, y, radius) 世界坐标
        self.temporary_obstacles: List[Tuple[float, float, float]] = []
        
        # 统计可通行区域
        free_pixels = np.sum(self.grid_map > 0)  # >0 = 可通行
        obstacle_pixels = np.sum(self.grid_map == 0)  # 0 = 障碍物
        total_pixels = self.map_width * self.map_height
        logging.info(f"地图统计: 可通行 {free_pixels} 像素 ({100*free_pixels/total_pixels:.1f}%), "
                    f"障碍物 {obstacle_pixels} 像素 ({100*obstacle_pixels/total_pixels:.1f}%)")
    
    def _world_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """
        将世界坐标（米）转换为像素坐标
        
        Args:
            x, y: 世界坐标（米）
        
        Returns:
            (px, py): 像素坐标
        """
        # 相对于地图原点的坐标
        rel_x = x - self.map_origin_x
        rel_y = y - self.map_origin_y
        
        # 转换为像素坐标
        px = int(rel_x / self.resolution)
        py = int(rel_y / self.resolution)
        
        return px, py
    
    def _pixel_to_world(self, px: int, py: int) -> Tuple[float, float]:
        """
        将像素坐标转换为世界坐标（米）
        
        Args:
            px, py: 像素坐标
        
        Returns:
            (x, y): 世界坐标（米）
        """
        x = px * self.resolution + self.map_origin_x
        y = py * self.resolution + self.map_origin_y
        
        return x, y
    
    def _is_valid_pixel(self, px: int, py: int) -> bool:
        """检查像素坐标是否在地图范围内且可通行"""
        if px < 0 or px >= self.map_width or py < 0 or py >= self.map_height:
            return False
        return self.grid_map[py, px] > 0  # >0 = 可通行（1），0 = 障碍物
    
    def is_valid_pose(self, x: float, y: float) -> bool:
        """
        检查世界坐标是否在地图范围内且可通行
        
        Args:
            x, y: 世界坐标（米）
        
        Returns:
            是否可通行
        """
        px, py = self._world_to_pixel(x, y)
        return self._is_valid_pixel(px, py)
    
    def get_map_bounds(self) -> Tuple[float, float, float, float]:
        """
        获取地图边界（世界坐标）
        
        Returns:
            (min_x, min_y, max_x, max_y): 地图边界（米）
        """
        min_x = self.map_origin_x
        min_y = self.map_origin_y
        max_x = self.map_origin_x + self.map_width * self.resolution
        max_y = self.map_origin_y + self.map_height * self.resolution
        return (min_x, min_y, max_x, max_y)
    
    def plan_path(
        self,
        start_pose: Tuple[float, float],
        goal_pose: Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        """
        使用 A* 算法规划路径
        
        Args:
            start_pose: 起始位置 (x, y) 世界坐标（米）
            goal_pose: 目标位置 (x, y) 世界坐标（米）
        
        Returns:
            路径点列表 [(x1, y1), (x2, y2), ...]，世界坐标（米）
            如果无法找到路径，返回空列表
        """
        # 转换为像素坐标
        start_px, start_py = self._world_to_pixel(start_pose[0], start_pose[1])
        goal_px, goal_py = self._world_to_pixel(goal_pose[0], goal_pose[1])
        
        logging.info(f"路径规划: 起点 世界({start_pose[0]:.2f}, {start_pose[1]:.2f}) -> 像素({start_px}, {start_py})")
        logging.info(f"路径规划: 终点 世界({goal_pose[0]:.2f}, {goal_pose[1]:.2f}) -> 像素({goal_px}, {goal_py})")
        
        # 检查坐标是否有效
        if not self._is_valid_pixel(start_px, start_py):
            logging.warning(f"起始点不可通行或超出地图范围: 世界坐标({start_pose[0]:.2f}, {start_pose[1]:.2f}) -> 像素({start_px}, {start_py})")
            # 检查是否超出范围
            if start_px < 0 or start_px >= self.map_width or start_py < 0 or start_py >= self.map_height:
                logging.warning(f"  起始点超出地图范围: 地图尺寸 ({self.map_width}, {self.map_height})")
            else:
                logging.warning(f"  起始点在障碍物上: grid_map[{start_py}, {start_px}] = {self.grid_map[start_py, start_px]}")
            return []
        
        if not self._is_valid_pixel(goal_px, goal_py):
            logging.warning(f"目标点不可通行或超出地图范围: 世界坐标({goal_pose[0]:.2f}, {goal_pose[1]:.2f}) -> 像素({goal_px}, {goal_py})")
            # 检查是否超出范围
            if goal_px < 0 or goal_px >= self.map_width or goal_py < 0 or goal_py >= self.map_height:
                logging.warning(f"  目标点超出地图范围: 地图尺寸 ({self.map_width}, {self.map_height})")
            else:
                logging.warning(f"  目标点在障碍物上: grid_map[{goal_py}, {goal_px}] = {self.grid_map[goal_py, goal_px]}")
            return []
        
        # 使用 pathfinding 库进行 A* 搜索
        if PATHFINDING_AVAILABLE:
            return self._plan_path_with_library(start_px, start_py, goal_px, goal_py)
        else:
            return self._plan_path_simple(start_px, start_py, goal_px, goal_py)
    
    def _plan_path_with_library(
        self,
        start_px: int,
        start_py: int,
        goal_px: int,
        goal_py: int,
    ) -> List[Tuple[float, float]]:
        """使用 pathfinding 库进行路径规划"""
        try:
            # 验证起点和终点是否可通行
            if start_px < 0 or start_px >= self.map_width or start_py < 0 or start_py >= self.map_height:
                logging.error(f"起点像素坐标超出范围: ({start_px}, {start_py}), 地图尺寸: ({self.map_width}, {self.map_height})")
                return []
            if goal_px < 0 or goal_px >= self.map_width or goal_py < 0 or goal_py >= self.map_height:
                logging.error(f"终点像素坐标超出范围: ({goal_px}, {goal_py}), 地图尺寸: ({self.map_width}, {self.map_height})")
                return []
            
            # 检查起点和终点是否在障碍物上
            if self.grid_map[start_py, start_px] == 0:
                logging.error(f"起点在障碍物上: grid_map[{start_py}, {start_px}] = 0")
                return []
            if self.grid_map[goal_py, goal_px] == 0:
                logging.error(f"终点在障碍物上: grid_map[{goal_py}, {goal_px}] = 0")
                return []
            
            # 创建网格
            # pathfinding 库的 Grid 使用 matrix[y][x] 格式
            # Grid 库中：0 = 可通行（walkable=True），1 = 障碍物（walkable=False）
            # 我们的 grid_map：0 = 可通行，1 = 障碍物
            # 所以直接使用 grid_map 即可
            grid_matrix = self.grid_map.tolist()
            
            # 验证矩阵尺寸
            if len(grid_matrix) != self.map_height or len(grid_matrix[0]) != self.map_width:
                logging.error(f"Grid 矩阵尺寸不匹配: matrix({len(grid_matrix)}, {len(grid_matrix[0])}) vs map({self.map_height}, {self.map_width})")
                return []
            
            # 验证矩阵值（在创建 Grid 之前）
            test_val_start = grid_matrix[start_py][start_px] if start_py < len(grid_matrix) and start_px < len(grid_matrix[0]) else -1
            test_val_goal = grid_matrix[goal_py][goal_px] if goal_py < len(grid_matrix) and goal_px < len(grid_matrix[0]) else -1
            logging.info(f"Grid 矩阵值: 起点 matrix[{start_py}][{start_px}] = {test_val_start}, 终点 matrix[{goal_py}][{goal_px}] = {test_val_goal}")
            logging.info(f"grid_map 值: 起点 grid_map[{start_py}, {start_px}] = {self.grid_map[start_py, start_px]}, 终点 grid_map[{goal_py}, {goal_px}] = {self.grid_map[goal_py, goal_px]}")
            
            # pathfinding 库的 Grid 使用 matrix[y][x] 格式
            # Grid.node(x, y) 访问 matrix[y][x]
            # 我们的 grid_map 是 [height, width]，即 [py, px]
            # grid_map.tolist() 是 [py][px] 格式
            # 所以 grid.node(px, py) 应该访问 matrix[py][px]，即 grid_map[py, px]
            # 但实际测试发现可能索引顺序有问题，尝试转置
            grid = Grid(matrix=grid_matrix)
            
            # 设置起点和终点
            start = grid.node(start_px, start_py)
            end = grid.node(goal_px, goal_py)
            
            # 验证节点是否可通行
            if not start.walkable or not end.walkable:
                # 如果不可通行，尝试转置矩阵（可能是索引顺序问题）
                logging.warning(f"节点不可通行，尝试转置矩阵: start.walkable={start.walkable}, end.walkable={end.walkable}")
                grid_matrix_transposed = self.grid_map.T.tolist()
                grid_transposed = Grid(matrix=grid_matrix_transposed)
                # 转置后，x 和 y 交换
                start_transposed = grid_transposed.node(start_py, start_px)
                end_transposed = grid_transposed.node(goal_py, goal_px)
                
                if start_transposed.walkable and end_transposed.walkable:
                    logging.info(f"转置矩阵后节点可通行！使用转置矩阵，坐标交换: ({start_px}, {start_py}) -> ({start_py}, {start_px})")
                    grid = grid_transposed
                    start = start_transposed
                    end = end_transposed
                    # 标记使用转置矩阵，后续坐标转换需要调整
                    use_transposed = True
                else:
                    logging.error(f"转置矩阵后仍然不可通行: start.walkable={start_transposed.walkable}, end.walkable={end_transposed.walkable}")
                    return []
            else:
                use_transposed = False
            
            # 创建 A* 查找器
            finder = AStarFinder(diagonal_movement=DiagonalMovement.always)
            
            # 运行 A* 算法
            path, runs = finder.find_path(start, end, grid)
            
            if not path:
                logging.warning(f"A* 算法未找到路径: 起点({start_px}, {start_py}), 终点({goal_px}, {goal_py})")
                logging.warning(f"  起点值: {self.grid_map[start_py, start_px]}, 终点值: {self.grid_map[goal_py, goal_px]}")
                return []
            
            # 转换为世界坐标
            world_path = []
            for node_coords in path:
                if use_transposed:
                    # 如果使用了转置矩阵，path 中的坐标是 (py, px)，需要交换回来
                    py, px = node_coords
                else:
                    px, py = node_coords
                x, y = self._pixel_to_world(px, py)
                world_path.append((x, y))
            
            logging.info(f"A* 路径规划成功: {len(world_path)} 个路径点")
            return world_path
            
        except Exception as e:
            logging.error(f"A* 路径规划失败: {e}")
            return []
    
    def _plan_path_simple(
        self,
        start_px: int,
        start_py: int,
        goal_px: int,
        goal_py: int,
    ) -> List[Tuple[float, float]]:
        """简化的 A* 实现（当 pathfinding 库不可用时）"""
        # 简单的直线检查（作为后备方案）
        # 如果起点和终点之间没有障碍物，返回直线路径
        # 否则返回空列表
        
        # 检查直线路径是否可通行
        num_points = max(abs(goal_px - start_px), abs(goal_py - start_py)) + 1
        for i in range(num_points + 1):
            t = i / num_points if num_points > 0 else 0
            px = int(start_px + t * (goal_px - start_px))
            py = int(start_py + t * (goal_py - start_py))
            
            if not self._is_valid_pixel(px, py):
                logging.warning("简化的路径规划：直线路径被障碍物阻挡")
                return []
        
        # 直线路径可通行
        start_world = self._pixel_to_world(start_px, start_py)
        goal_world = self._pixel_to_world(goal_px, goal_py)
        return [start_world, goal_world]
    
    def draw_path_on_map(
        self,
        robot_pose: Tuple[float, float],
        path: List[Tuple[float, float]],
        robot_theta: Optional[float] = None,
    ) -> np.ndarray:
        """
        在地图上绘制路径和机器人位置
        
        Args:
            robot_pose: 机器人当前位置 (x, y) 世界坐标（米）
            path: 路径点列表 [(x1, y1), (x2, y2), ...]
            robot_theta: 机器人朝向角度（弧度，可选）
        
        Returns:
            绘制了路径和机器人位置的图像（BGR格式）
        """
        # 创建可视化图像（使用原始地图作为背景）
        vis_map = self.original_map.copy()
        
        # 如果原始地图是单通道，转换为3通道
        if len(vis_map.shape) == 2:
            vis_map = cv2.cvtColor(vis_map, cv2.COLOR_GRAY2BGR)
        
        # 绘制路径
        if len(path) > 1:
            path_pixels = []
            for x, y in path:
                px, py = self._world_to_pixel(x, y)
                if 0 <= px < self.map_width and 0 <= py < self.map_height:
                    path_pixels.append((px, py))
            
            # 绘制路径线
            if len(path_pixels) > 1:
                for i in range(len(path_pixels) - 1):
                    pt1 = path_pixels[i]
                    pt2 = path_pixels[i + 1]
                    cv2.line(vis_map, pt1, pt2, (0, 255, 0), 2)  # 绿色路径
            
            # 绘制路径点
            for px, py in path_pixels:
                cv2.circle(vis_map, (px, py), 3, (0, 255, 0), -1)  # 绿色点
            
            # 标记起点和终点
            if len(path_pixels) > 0:
                start_px, start_py = path_pixels[0]
                end_px, end_py = path_pixels[-1]
                cv2.circle(vis_map, (start_px, start_py), 8, (255, 0, 0), -1)  # 蓝色起点
                cv2.circle(vis_map, (end_px, end_py), 8, (0, 0, 255), -1)  # 红色终点
        
        # 绘制机器人位置
        robot_px, robot_py = self._world_to_pixel(robot_pose[0], robot_pose[1])
        if 0 <= robot_px < self.map_width and 0 <= robot_py < self.map_height:
            # 绘制机器人（红色圆点）
            cv2.circle(vis_map, (robot_px, robot_py), int(self.robot_radius_meters / self.resolution), (0, 0, 255), 2)
            cv2.circle(vis_map, (robot_px, robot_py), 5, (0, 0, 255), -1)
            
            # 如果提供了朝向，绘制方向箭头
            if robot_theta is not None:
                arrow_length = int(0.5 / self.resolution)  # 0.5米长的箭头
                end_x = int(robot_px + arrow_length * np.cos(robot_theta))
                end_y = int(robot_py + arrow_length * np.sin(robot_theta))
                cv2.arrowedLine(vis_map, (robot_px, robot_py), (end_x, end_y), (0, 0, 255), 2, tipLength=0.3)
        
        return vis_map
    
    def get_map_bounds(self) -> Tuple[float, float, float, float]:
        """
        获取地图边界（世界坐标）
        
        Returns:
            (min_x, min_y, max_x, max_y): 地图边界（米）
        """
        min_x = self.map_origin_x
        min_y = self.map_origin_y
        max_x = self.map_origin_x + self.map_width * self.resolution
        max_y = self.map_origin_y + self.map_height * self.resolution
        return min_x, min_y, max_x, max_y
    
    def is_valid_pose(self, x: float, y: float) -> bool:
        """
        检查世界坐标位置是否可通行
        
        Args:
            x, y: 世界坐标（米）
        
        Returns:
            是否可通行
        """
        px, py = self._world_to_pixel(x, y)
        return self._is_valid_pixel(px, py)
    
    def add_temporary_obstacle(self, x: float, y: float, radius: float = 0.3) -> None:
        """
        添加临时障碍物到地图中
        
        Args:
            x, y: 障碍物中心位置（世界坐标，米）
            radius: 障碍物半径（米）
        """
        # 转换为像素坐标
        px, py = self._world_to_pixel(x, y)
        
        # 计算半径对应的像素数
        radius_pixels = int(radius / self.resolution)
        
        # 创建圆形掩码
        y_coords, x_coords = np.ogrid[:self.map_height, :self.map_width]
        mask = (x_coords - px) ** 2 + (y_coords - py) ** 2 <= radius_pixels ** 2
        
        # 确保不超出地图范围
        mask = mask & (px >= 0) & (px < self.map_width) & (py >= 0) & (py < self.map_height)
        
        # 将圆形区域设置为障碍物（0 = 障碍物）
        self.grid_map[mask] = 0
        
        # 记录临时障碍物
        self.temporary_obstacles.append((x, y, radius))
        
        logging.info(f"已添加临时障碍物: 世界坐标({x:.2f}, {y:.2f}), 半径 {radius:.2f}m, 像素({px}, {py}), 半径 {radius_pixels} 像素")
    
    def clear_temporary_obstacles(self) -> None:
        """
        清除所有临时障碍物，恢复原始地图
        """
        if len(self.temporary_obstacles) == 0:
            return
        
        # 恢复原始网格地图
        self.grid_map = self.original_grid_map.copy()
        
        # 清空临时障碍物列表
        num_cleared = len(self.temporary_obstacles)
        self.temporary_obstacles.clear()
        
        logging.info(f"已清除 {num_cleared} 个临时障碍物，地图已恢复")
    
    def clear_temporary_obstacle_at(self, x: float, y: float, radius: float = 0.3) -> bool:
        """
        清除指定位置的临时障碍物
        
        Args:
            x, y: 障碍物中心位置（世界坐标，米）
            radius: 障碍物半径（米），用于匹配
        
        Returns:
            是否成功清除
        """
        # 查找匹配的临时障碍物
        for i, (obs_x, obs_y, obs_radius) in enumerate(self.temporary_obstacles):
            # 计算距离
            dist = np.sqrt((x - obs_x) ** 2 + (y - obs_y) ** 2)
            if dist < radius + obs_radius:  # 允许一些容差
                # 移除这个障碍物
                self.temporary_obstacles.pop(i)
                
                # 重新构建地图：先恢复原始地图，再添加剩余的临时障碍物
                self.grid_map = self.original_grid_map.copy()
                for remaining_x, remaining_y, remaining_radius in self.temporary_obstacles:
                    # 直接添加障碍物，避免递归调用
                    px, py = self._world_to_pixel(remaining_x, remaining_y)
                    radius_pixels = int(remaining_radius / self.resolution)
                    y_coords, x_coords = np.ogrid[:self.map_height, :self.map_width]
                    mask = (x_coords - px) ** 2 + (y_coords - py) ** 2 <= radius_pixels ** 2
                    mask = mask & (px >= 0) & (px < self.map_width) & (py >= 0) & (py < self.map_height)
                    self.grid_map[mask] = 0
                
                logging.info(f"已清除临时障碍物: 世界坐标({x:.2f}, {y:.2f})")
                return True
        
        return False
    
    def has_temporary_obstacles(self) -> bool:
        """
        检查是否有临时障碍物
        
        Returns:
            是否有临时障碍物
        """
        return len(self.temporary_obstacles) > 0

