"""
独立测试脚本：使用笔记本摄像头测试深度感知和避障逻辑

使用方法：
    python test_obstacle_avoidance.py

按 'q' 键退出程序
"""

import sys
from pathlib import Path

# 添加父目录到路径，以便导入 laptop_brain
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from laptop_brain import PerceptionModule


def draw_detection_zone(image: np.ndarray, grid_size: int, grid_range_m: float) -> np.ndarray:
    """
    在RGB图像上绘制检测区域（中心底部区域）
    根据 process() 方法中的检测逻辑绘制对应的图像区域
    
    Args:
        image: RGB图像
        grid_size: 网格尺寸
        grid_range_m: 网格范围（米）
    
    Returns:
        绘制了检测区域的图像
    """
    h, w = image.shape[:2]
    
    # 检测区域在网格中的位置（与 process() 方法一致）
    z_start, z_end = 0, 15   # 前方区域（行，Z方向）
    x_start, x_end = 20, 30  # 中间区域（列，X方向）
    
    # 将网格坐标转换为3D空间坐标
    grid_res = grid_range_m / grid_size
    grid_half = grid_range_m / 2.0
    
    # 计算检测区域在3D空间中的范围
    z_min = z_start * grid_res  # 最近距离（米）
    z_max = z_end * grid_res    # 最远距离（米）
    x_min = (x_start * grid_res) - grid_half  # 左侧边界（米）
    x_max = (x_end * grid_res) - grid_half    # 右侧边界（米）
    
    # 相机参数（与 PerceptionModule 中一致）
    fov_horz_deg = 70.0
    fov_vert_deg = 60.0
    fov_horz = np.deg2rad(fov_horz_deg)
    fov_vert = np.deg2rad(fov_vert_deg)
    
    # 将3D坐标投影到图像坐标
    # 对于检测区域，我们需要找到对应的像素范围
    
    # 计算水平角度范围对应的像素宽度
    # 使用平均深度来估算
    avg_depth = (z_min + z_max) / 2.0
    
    # 计算水平角度
    angle_left = np.arctan(x_min / avg_depth)   # 左侧角度
    angle_right = np.arctan(x_max / avg_depth)   # 右侧角度
    
    # 转换为像素坐标（图像中心为原点）
    pixel_left = int(w * (0.5 + angle_left / fov_horz))
    pixel_right = int(w * (0.5 + angle_right / fov_horz))
    
    # 垂直方向：检测区域主要在图像下方（前方区域）
    # 使用深度范围估算垂直像素范围
    # 简化：在图像底部中心区域绘制
    box_top = int(h * 0.5)    # 从图像中部开始
    box_bottom = h - 20        # 到底部，留出边距
    
    # 确保坐标在图像范围内
    pixel_left = max(0, min(pixel_left, w))
    pixel_right = max(0, min(pixel_right, w))
    box_top = max(0, min(box_top, h))
    box_bottom = max(0, min(box_bottom, h))
    
    # 绘制检测区域矩形框（黄色，2像素宽）
    pt1 = (pixel_left, box_top)
    pt2 = (pixel_right, box_bottom)
    cv2.rectangle(image, pt1, pt2, (0, 255, 255), 2)  # 黄色 (BGR)
    
    # 添加标签
    label_y = max(20, box_top - 10)
    cv2.putText(image, "Detection Zone", (pixel_left, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    return image


def main():
    """主函数"""
    print("=" * 60)
    print("深度感知和避障测试")
    print("=" * 60)
    
    # 初始化 PerceptionModule（使用默认参数）
    print("\n正在初始化 PerceptionModule...")
    print("  设备: cuda")
    print("  网格尺寸: 50x50")
    print("  网格范围: 3.0x3.0 米")
    
    try:
        perception = PerceptionModule(
            device='cuda',
            fov_vert_deg=60.0,
            fov_horz_deg=70.0,
            grid_size=50,
            grid_range_m=3.0,
            model_path=None  # 使用默认路径
        )
        
        # 桌面测试调整：设置相机高度
        perception.cam_height = 0.6
        print(f"  相机高度: {perception.cam_height} 米（桌面测试）")
        
        print("✓ PerceptionModule 初始化完成")
        
    except Exception as e:
        print(f"✗ 初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 打开摄像头
    print("\n正在打开摄像头...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("✗ 无法打开摄像头")
        return
    
    # 设置摄像头分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("✓ 摄像头已打开")
    print("\n虚拟保险杠参数:")
    print(f"  机器人宽度: {perception.robot_width} 米")
    print(f"  检测距离范围: {perception.bumper_distance_min} - {perception.bumper_distance_max} 米")
    print(f"  检测高度范围: {perception.bumper_height_min} - {perception.bumper_height_max} 米")
    print(f"  障碍物阈值: {perception.bumper_threshold} 像素")
    print("\n显示窗口:")
    print("  - 'RGB': 原始图像 + 状态显示 + 检测区域")
    print("  - 'Depth': 深度图可视化 + ROI 标注")
    print("  - 'Grid': 占用栅格（俯视图）")
    print("\n按 'q' 键退出")
    print("=" * 60)
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("警告: 无法读取摄像头帧")
                break
            
            frame_count += 1
            
            # Resize 到 640x480（确保尺寸）
            frame = cv2.resize(frame, (640, 480))
            
            # 获取深度感知结果
            grid, depth_vis, grid_vis = perception.get_local_grid(frame)
            
            # 获取深度图（用于虚拟保险杠检测）
            depth_tensor = perception._infer_depth(frame)
            depth_map = depth_tensor.cpu().numpy()
            
            # 获取避障状态（process 返回 (is_blocked, roi_info)）
            is_blocked, roi_info = perception.process(frame, depth_map)
            
            # 在深度图上绘制 ROI
            depth_vis = perception._draw_roi_on_depth(depth_vis, roi_info, is_blocked)
            
            # 准备RGB显示图像（添加状态和检测区域）
            rgb_display = frame.copy()
            
            # 绘制检测区域
            rgb_display = draw_detection_zone(rgb_display, 50, 3.0)
            
            # 添加状态文字覆盖层
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness = 3
            
            if is_blocked:
                # 阻塞状态：红色大文字
                text = "STOP / BLOCKED"
                color = (0, 0, 255)  # 红色 (BGR)
                
                # 获取文字大小
                (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
                
                # 在图像中心绘制半透明背景
                overlay = rgb_display.copy()
                cv2.rectangle(overlay, 
                            (rgb_display.shape[1]//2 - text_width//2 - 10, rgb_display.shape[0]//2 - text_height - 10),
                            (rgb_display.shape[1]//2 + text_width//2 + 10, rgb_display.shape[0]//2 + baseline + 10),
                            (0, 0, 128), -1)  # 深红色背景
                cv2.addWeighted(overlay, 0.6, rgb_display, 0.4, 0, rgb_display)
                
                # 绘制文字
                text_x = rgb_display.shape[1]//2 - text_width//2
                text_y = rgb_display.shape[0]//2
                cv2.putText(rgb_display, text, (text_x, text_y), 
                           font, font_scale, color, thickness)
                
            else:
                # 畅通状态：绿色大文字
                text = "FORWARD"
                color = (0, 255, 0)  # 绿色 (BGR)
                
                # 获取文字大小
                (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
                
                # 在图像中心绘制半透明背景
                overlay = rgb_display.copy()
                cv2.rectangle(overlay,
                            (rgb_display.shape[1]//2 - text_width//2 - 10, rgb_display.shape[0]//2 - text_height - 10),
                            (rgb_display.shape[1]//2 + text_width//2 + 10, rgb_display.shape[0]//2 + baseline + 10),
                            (0, 128, 0), -1)  # 深绿色背景
                cv2.addWeighted(overlay, 0.6, rgb_display, 0.4, 0, rgb_display)
                
                # 绘制文字
                text_x = rgb_display.shape[1]//2 - text_width//2
                text_y = rgb_display.shape[0]//2
                cv2.putText(rgb_display, text, (text_x, text_y),
                           font, font_scale, color, thickness)
            
            # 在RGB图像上添加帧计数和障碍物信息（小字，不遮挡主要信息）
            cv2.putText(rgb_display, f"Frame: {frame_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 显示障碍物计数信息
            obstacle_count = roi_info.get('obstacle_count', 0)
            threshold = roi_info.get('threshold', perception.bumper_threshold)
            obstacle_text = f"Obstacles: {obstacle_count}/{threshold}"
            cv2.putText(rgb_display, obstacle_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 放大网格可视化以便查看
            grid_vis_large = cv2.resize(grid_vis, (400, 400), interpolation=cv2.INTER_NEAREST)
            
            # 在网格上添加占用率信息
            occupied_cells = np.sum(grid > 0)
            total_cells = grid.size
            occupancy_rate = (occupied_cells / total_cells) * 100 if total_cells > 0 else 0
            
            cv2.putText(grid_vis_large, f"Occupied: {occupied_cells}/{total_cells} ({occupancy_rate:.1f}%)",
                       (10, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 显示三个窗口
            cv2.imshow("RGB", rgb_display)
            cv2.imshow("Depth", depth_vis)
            cv2.imshow("Grid", grid_vis_large)
            
            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n用户按下 'q'，退出...")
                break
            
            # 每30帧打印一次状态
            if frame_count % 30 == 0:
                status = "BLOCKED" if is_blocked else "CLEAR"
                obstacle_count = roi_info.get('obstacle_count', 0)
                threshold = roi_info.get('threshold', perception.bumper_threshold)
                roi_u = f"{roi_info.get('u_min', 0)}-{roi_info.get('u_max', 0)}"
                roi_v = f"{roi_info.get('v_min', 0)}-{roi_info.get('v_max', 0)}"
                print(f"帧 {frame_count} | 状态: {status} | 障碍物: {obstacle_count}/{threshold} | ROI: ({roi_u}, {roi_v}) | 占用率: {occupancy_rate:.1f}%")
                
                # 如果一直 BLOCKED，提供调试建议
                if is_blocked and frame_count > 60:
                    print(f"  ⚠ 提示: 如果一直显示 BLOCKED，可能是:")
                    print(f"    1. ROI 区域包含了地面或其他物体")
                    print(f"    2. 阈值 {threshold} 设置过低")
                    print(f"    3. 相机高度 {perception.cam_height}m 设置不当")
                    print(f"    4. 检测距离范围 {perception.bumper_distance_min}-{perception.bumper_distance_max}m 不合适")
    
    except KeyboardInterrupt:
        print("\n\n用户中断 (Ctrl+C)")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 清理资源
        print("\n正在释放资源...")
        cap.release()
        cv2.destroyAllWindows()
        print("✓ 资源已释放，程序退出")


if __name__ == "__main__":
    main()

