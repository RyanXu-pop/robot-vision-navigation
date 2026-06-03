"""
Pure Pursuit 控制器测试脚本

测试局部路径跟踪控制器的功能，包括路径修剪、目标点选择和控制命令计算。
包含实时可视化动画，展示机器人跟踪路径的过程。
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import time

# 添加父目录到路径
script_dir = Path(__file__).parent
parent_dir = script_dir.parent
sys.path.insert(0, str(parent_dir))

from local_controller import PurePursuitController


def generate_sine_wave_path(x_start=0.0, x_end=10.0, num_points=100):
    """
    生成正弦波路径
    
    Args:
        x_start: 起始 x 坐标（米）
        x_end: 结束 x 坐标（米）
        num_points: 路径点数量
    
    Returns:
        路径点列表 [(x1, y1), (x2, y2), ...]
    """
    path = []
    for i in range(num_points):
        x = x_start + (x_end - x_start) * i / (num_points - 1)
        y = np.sin(x)  # y = sin(x)
        path.append((x, y))
    return path


def world_to_pixel(x, y, scale=50.0, offset_x=100, offset_y=300, img_height=600):
    """
    将世界坐标转换为像素坐标
    
    Args:
        x, y: 世界坐标（米）
        scale: 缩放因子（像素/米）
        offset_x, offset_y: 偏移量（像素）
        img_height: 图像高度（用于翻转Y轴）
    
    Returns:
        (px, py): 像素坐标
    """
    px = int(x * scale + offset_x)
    py = int(img_height - (y * scale + offset_y))  # 翻转Y轴（图像坐标系Y向下）
    return px, py


def draw_robot(img, robot_x, robot_y, robot_theta, scale=50.0, offset_x=100, offset_y=300):
    """
    在图像上绘制机器人（红色圆圈+箭头）
    
    Args:
        img: 图像
        robot_x, robot_y: 机器人位置（米）
        robot_theta: 机器人朝向（弧度）
        scale: 缩放因子（像素/米）
        offset_x, offset_y: 偏移量（像素）
    """
    px, py = world_to_pixel(robot_x, robot_y, scale, offset_x, offset_y, img.shape[0])
    
    # 绘制机器人（红色圆圈）
    cv2.circle(img, (px, py), 8, (0, 0, 255), -1)
    
    # 绘制朝向箭头
    arrow_length = 20
    end_x = int(px + arrow_length * np.cos(robot_theta))
    end_y = int(py - arrow_length * np.sin(robot_theta))  # 注意：图像坐标系Y向下，需要翻转
    cv2.arrowedLine(img, (px, py), (end_x, end_y), (0, 0, 255), 2, tipLength=0.3)


def draw_path(img, path, scale=50.0, offset_x=100, offset_y=300):
    """
    在图像上绘制路径（白色线）
    
    Args:
        img: 图像
        path: 路径点列表
        scale: 缩放因子（像素/米）
        offset_x, offset_y: 偏移量（像素）
    """
    if len(path) < 2:
        return
    
    for i in range(len(path) - 1):
        p1 = path[i]
        p2 = path[i + 1]
        px1, py1 = world_to_pixel(p1[0], p1[1], scale, offset_x, offset_y, img.shape[0])
        px2, py2 = world_to_pixel(p2[0], p2[1], scale, offset_x, offset_y, img.shape[0])
        cv2.line(img, (px1, py1), (px2, py2), (255, 255, 255), 2)


def draw_target(img, target_x, target_y, scale=50.0, offset_x=100, offset_y=300):
    """
    在图像上绘制目标点（绿色X）
    
    Args:
        img: 图像
        target_x, target_y: 目标位置（米）
        scale: 缩放因子（像素/米）
        offset_x, offset_y: 偏移量（像素）
    """
    px, py = world_to_pixel(target_x, target_y, scale, offset_x, offset_y, img.shape[0])
    
    # 绘制绿色X
    size = 10
    cv2.line(img, (px - size, py - size), (px + size, py + size), (0, 255, 0), 3)
    cv2.line(img, (px - size, py + size), (px + size, py - size), (0, 255, 0), 3)


def test_sine_wave_simulation():
    """
    正弦波路径跟踪仿真测试
    
    符合用户要求的完整仿真：
    - 正弦波路径（x: 0-10m, y=sin(x)）
    - 30Hz 仿真循环（dt=0.05s）
    - 实时可视化动画
    """
    print("=" * 70)
    print("Pure Pursuit 控制器 - 正弦波路径跟踪仿真")
    print("=" * 70)
    
    # 初始化控制器（符合用户要求）
    controller = PurePursuitController(
        lookahead_dist=0.5,
        max_v=0.5,  # 用户要求：0.5 m/s
        k_p=2.0,
        stop_dist=0.1
    )
    
    # 生成正弦波路径
    path = generate_sine_wave_path(x_start=0.0, x_end=10.0, num_points=100)
    
    print(f"\n路径信息:")
    print(f"  路径点数: {len(path)}")
    print(f"  路径范围: x=[{min(p[0] for p in path):.2f}, {max(p[0] for p in path):.2f}]m, "
          f"y=[{min(p[1] for p in path):.2f}, {max(p[1] for p in path):.2f}]m")
    print(f"控制器参数:")
    print(f"  前瞻距离: {controller.lookahead_dist}m")
    print(f"  最大速度: {controller.max_v}m/s")
    print(f"  停止距离: {controller.stop_dist}m")
    print("\n开始仿真...")
    print("按 'q' 键退出，按空格键暂停/继续")
    print("-" * 70)
    
    # 机器人初始位置（用户要求：(0, 0, 0)）
    robot_x = 0.0
    robot_y = 0.0
    robot_theta = 0.0
    
    # 可视化参数
    img_width = 800
    img_height = 600
    scale = 50.0  # 1米 = 50像素
    offset_x = 100
    offset_y = 300  # 图像中心附近
    
    # 仿真参数（30Hz = dt=0.033s，但用户要求dt=0.05s，约20Hz）
    dt = 0.05  # 用户要求：0.05秒
    target_fps = 1.0 / dt  # 20 FPS
    
    step = 0
    paused = False
    
    # 创建窗口
    window_name = "Pure Pursuit Simulation - Sine Wave Path"
    cv2.namedWindow(window_name)
    
    last_time = time.time()
    
    while True:
        # 处理按键
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n用户退出仿真")
            break
        elif key == ord(' '):
            paused = not paused
            if paused:
                print("仿真暂停（按空格键继续）")
            else:
                print("仿真继续")
        
        if paused:
            # 暂停时仍然显示当前状态
            pass
        else:
            # 仿真循环
            robot_pose = (robot_x, robot_y, robot_theta)
            v, w, finished, target_point = controller.compute_cmd(robot_pose, path)
            
            if finished:
                print(f"\n✓ 到达目标点！")
                print(f"  最终位置: ({robot_x:.3f}, {robot_y:.3f})")
                print(f"  总步数: {step}")
                break
            
            # 物理仿真更新位姿（用户要求的公式）
            robot_theta += w * dt
            robot_x += v * np.cos(robot_theta) * dt
            robot_y += v * np.sin(robot_theta) * dt
            
            # 归一化角度到 [-pi, pi]
            robot_theta = np.arctan2(np.sin(robot_theta), np.cos(robot_theta))
            
            # 打印状态（每20步一次，避免输出过多）
            if step % 20 == 0:
                print(f"Step {step:4d}: 位置=({robot_x:6.3f}, {robot_y:6.3f}), "
                      f"角度={np.rad2deg(robot_theta):6.1f}°, "
                      f"v={v:.3f}m/s, w={np.rad2deg(w):6.1f}°/s")
            
            step += 1
        
        # 可视化
        # 创建黑色背景图像
        img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        
        # 绘制路径（白色线）
        draw_path(img, path, scale, offset_x, offset_y)
        
        # 绘制机器人（红色圆圈+箭头）
        draw_robot(img, robot_x, robot_y, robot_theta, scale, offset_x, offset_y)
        
        # 绘制目标点（绿色X）
        if target_point:
            draw_target(img, target_point[0], target_point[1], scale, offset_x, offset_y)
        
        # 添加文字信息
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, "Pure Pursuit Simulation", (10, 30),
                   font, 0.7, (255, 255, 255), 2)
        cv2.putText(img, f"Step: {step}", (10, 60),
                   font, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"Robot: ({robot_x:.2f}, {robot_y:.2f})", (10, 90),
                   font, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"v={v:.3f}m/s, w={np.rad2deg(w):.1f}deg/s", (10, 120),
                   font, 0.5, (255, 255, 255), 1)
        if target_point:
            cv2.putText(img, f"Target: ({target_point[0]:.2f}, {target_point[1]:.2f})", (10, 150),
                       font, 0.5, (255, 255, 255), 1)
        
        # 图例
        cv2.circle(img, (img_width - 150, 30), 8, (0, 0, 255), -1)
        cv2.putText(img, "Robot", (img_width - 135, 35), font, 0.4, (255, 255, 255), 1)
        
        cv2.line(img, (img_width - 150, 50), (img_width - 130, 50), (0, 255, 0), 3)
        cv2.putText(img, "Target", (img_width - 135, 55), font, 0.4, (255, 255, 255), 1)
        
        cv2.line(img, (img_width - 150, 70), (img_width - 130, 70), (255, 255, 255), 2)
        cv2.putText(img, "Path", (img_width - 135, 75), font, 0.4, (255, 255, 255), 1)
        
        cv2.putText(img, "Press 'q' to quit, SPACE to pause", (10, img_height - 20),
                   font, 0.4, (200, 200, 200), 1)
        
        # 显示图像
        cv2.imshow(window_name, img)
        
        # 控制帧率（约20 FPS，dt=0.05s）
        current_time = time.time()
        elapsed = current_time - last_time
        if elapsed < dt:
            time.sleep(dt - elapsed)
        last_time = time.time()
    
    cv2.destroyAllWindows()
    print("\n仿真完成！")


def test_basic_path_tracking():
    """测试基本的路径跟踪功能（保留原有测试）"""
    print("=" * 70)
    print("Pure Pursuit 控制器 - 基本路径跟踪测试")
    print("=" * 70)
    
    controller = PurePursuitController(
        lookahead_dist=0.5,
        max_v=0.2,
        k_p=2.0,
        stop_dist=0.1
    )
    
    path = [
        (0.0, 0.0),
        (1.0, 0.0),
        (2.0, 0.0),
        (3.0, 0.0),
        (4.0, 0.0),
    ]
    
    print(f"\n路径: {path}")
    print(f"前瞻距离: {controller.lookahead_dist}m")
    print(f"最大速度: {controller.max_v}m/s")
    print(f"停止距离: {controller.stop_dist}m")
    print("\n开始模拟路径跟踪...")
    print("-" * 70)
    
    robot_x = 0.0
    robot_y = 0.0
    robot_theta = 0.0
    
    step = 0
    max_steps = 50
    
    while step < max_steps:
        robot_pose = (robot_x, robot_y, robot_theta)
        v, w, finished, target_point = controller.compute_cmd(robot_pose, path)
        
        if finished:
            print(f"\n✓ 到达目标点！")
            break
        
        if step % 5 == 0:
            print(f"Step {step:3d}: 位置=({robot_x:6.3f}, {robot_y:6.3f}), "
                  f"角度={np.rad2deg(robot_theta):6.1f}°, "
                  f"v={v:.3f}m/s, w={np.rad2deg(w):6.1f}°/s, "
                  f"目标=({target_point[0]:.2f}, {target_point[1]:.2f})")
        
        dt = 0.1
        robot_x += v * np.cos(robot_theta) * dt
        robot_y += v * np.sin(robot_theta) * dt
        robot_theta += w * dt
        robot_theta = np.arctan2(np.sin(robot_theta), np.cos(robot_theta))
        
        step += 1
    
    if step >= max_steps:
        print(f"\n⚠ 达到最大步数 ({max_steps})，停止模拟")


def main():
    """主函数"""
    try:
        # 主要测试：正弦波路径跟踪仿真（符合用户要求）
        test_sine_wave_simulation()
        
        # 可选：基本路径跟踪测试
        # test_basic_path_tracking()
        
        print("\n" + "=" * 70)
        print("所有测试完成！")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n\n用户中断测试")
    except Exception as e:
        print(f"\n\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
