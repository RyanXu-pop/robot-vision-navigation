"""
测试脚本：测试全局路径规划器功能

使用方法：
    python test_global_planner.py [--map-path map.png] [--resolution 0.05]

按 'q' 键退出
"""

import argparse
import sys
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from global_planner import GlobalPlanner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试全局路径规划器")
    parser.add_argument("--map-path", type=str, default="../map/map.png", help="地图文件路径")
    parser.add_argument("--resolution", type=float, default=0.025, help="地图分辨率（米/像素）")
    parser.add_argument("--robot-radius", type=float, default=0.3, help="机器人半径（米）")
    parser.add_argument("--origin-x", type=float, default=0.0, help="地图原点 X 坐标（米）")
    parser.add_argument("--origin-y", type=float, default=0.0, help="地图原点 Y 坐标（米）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    print("=" * 70)
    print("全局路径规划器测试")
    print("=" * 70)
    print(f"地图文件: {args.map_path}")
    print(f"分辨率: {args.resolution} 米/像素")
    print(f"机器人半径: {args.robot_radius} 米")
    print(f"地图原点: ({args.origin_x}, {args.origin_y})")
    print("=" * 70)
    
    try:
        # 初始化全局路径规划器
        print("\n正在初始化全局路径规划器...")
        planner = GlobalPlanner(
            map_path=args.map_path,
            resolution=args.resolution,
            robot_radius_meters=args.robot_radius,
            map_origin_x=args.origin_x,
            map_origin_y=args.origin_y,
        )
        print("✓ 全局路径规划器初始化完成")
        
        # 获取地图边界
        min_x, min_y, max_x, max_y = planner.get_map_bounds()
        print(f"\n地图范围:")
        print(f"  X: [{min_x:.2f}, {max_x:.2f}] 米")
        print(f"  Y: [{min_y:.2f}, {max_y:.2f}] 米")
        
        # 交互式路径规划
        print("\n交互式路径规划测试")
        print("在图像窗口中点击设置起点和终点")
        print("  - 左键点击: 设置起点（蓝色）")
        print("  - 右键点击: 设置终点（红色）")
        print("  - 按 'p' 键: 规划路径")
        print("  - 按 'r' 键: 重置")
        print("  - 按 'd' 键: 显示处理后的地图（调试）")
        print("  - 按 'q' 键: 退出")
        print("-" * 70)
        
        # 创建可视化窗口
        start_pose = None
        goal_pose = None
        path = []
        robot_pose = (min_x + (max_x - min_x) / 2, min_y + (max_y - min_y) / 2)  # 地图中心
        robot_theta = 0.0
        
        # 鼠标回调函数
        def mouse_callback(event, x, y, flags, param):
            nonlocal start_pose, goal_pose, path
            
            if event == cv2.EVENT_LBUTTONDOWN:
                # 左键：设置起点
                world_x, world_y = planner._pixel_to_world(x, y)
                if planner.is_valid_pose(world_x, world_y):
                    start_pose = (world_x, world_y)
                    print(f"起点设置: ({world_x:.2f}, {world_y:.2f}) 米")
                    path = []  # 清除旧路径
                else:
                    print(f"警告: 起点位置不可通行 ({world_x:.2f}, {world_y:.2f})")
            
            elif event == cv2.EVENT_RBUTTONDOWN:
                # 右键：设置终点
                world_x, world_y = planner._pixel_to_world(x, y)
                if planner.is_valid_pose(world_x, world_y):
                    goal_pose = (world_x, world_y)
                    print(f"终点设置: ({world_x:.2f}, {world_y:.2f}) 米")
                    path = []  # 清除旧路径
                else:
                    print(f"警告: 终点位置不可通行 ({world_x:.2f}, {world_y:.2f})")
        
        # 创建窗口并设置鼠标回调
        window_name = "Global Planner Test"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        print("\n开始交互测试...")
        
        while True:
            # 绘制地图和路径
            vis_image = planner.draw_path_on_map(robot_pose, path, robot_theta)
            
            # 添加说明文字
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(vis_image, "Left: Start | Right: Goal | 'p': Plan | 'r': Reset | 'd': Debug | 'q': Quit",
                       (10, 30), font, 0.6, (255, 255, 255), 2)
            
            if start_pose:
                sx, sy = planner._world_to_pixel(start_pose[0], start_pose[1])
                cv2.putText(vis_image, f"Start: ({start_pose[0]:.2f}, {start_pose[1]:.2f})",
                           (10, 60), font, 0.5, (255, 0, 0), 1)
            
            if goal_pose:
                gx, gy = planner._world_to_pixel(goal_pose[0], goal_pose[1])
                cv2.putText(vis_image, f"Goal: ({goal_pose[0]:.2f}, {goal_pose[1]:.2f})",
                           (10, 90), font, 0.5, (0, 0, 255), 1)
            
            if path:
                cv2.putText(vis_image, f"Path: {len(path)} waypoints",
                           (10, 120), font, 0.5, (0, 255, 0), 1)
            
            # 显示图像
            cv2.imshow(window_name, vis_image)
            
            # 处理按键
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n退出测试...")
                break
            elif key == ord('p'):
                # 规划路径
                if start_pose and goal_pose:
                    print(f"\n正在规划路径: {start_pose} -> {goal_pose}")
                    # 检查起点和终点是否可通行
                    if not planner.is_valid_pose(start_pose[0], start_pose[1]):
                        print(f"✗ 起点不可通行: {start_pose}")
                    elif not planner.is_valid_pose(goal_pose[0], goal_pose[1]):
                        print(f"✗ 终点不可通行: {goal_pose}")
                    else:
                        path = planner.plan_path(start_pose, goal_pose)
                        if path:
                            print(f"✓ 路径规划成功: {len(path)} 个路径点")
                            path_length = sum(np.sqrt((path[i+1][0]-path[i][0])**2 + (path[i+1][1]-path[i][1])**2) for i in range(len(path)-1))
                            print(f"  路径长度: {path_length:.2f} 米")
                        else:
                            print("✗ 路径规划失败：无法找到路径")
                            print("  提示：请尝试选择不同的起点和终点，确保都在自由空间内")
                else:
                    print("请先设置起点和终点")
            elif key == ord('d'):
                # 调试：显示处理后的地图
                if hasattr(planner, 'processed_binary'):
                    cv2.imshow("Processed Binary Map", planner.processed_binary)
                    cv2.imshow("Free Space Map", planner.free_space_map)
                    cv2.imshow("Inflated Map", planner.inflated_map)
                    print("显示处理后的地图窗口（按任意键关闭）")
                    cv2.waitKey(0)
                    cv2.destroyWindow("Processed Binary Map")
                    cv2.destroyWindow("Free Space Map")
                    cv2.destroyWindow("Inflated Map")
            elif key == ord('r'):
                # 重置
                start_pose = None
                goal_pose = None
                path = []
                print("已重置")
        
    except FileNotFoundError as e:
        print(f"✗ 错误: {e}")
        print("请确保地图文件存在，或使用 --map-path 参数指定正确的路径")
    except Exception as e:
        print(f"✗ 错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()
        print("\n测试完成")


if __name__ == "__main__":
    main()

