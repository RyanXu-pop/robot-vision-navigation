"""
测试脚本：使用笔记本内置摄像头测试 PerceptionModule 的深度感知和占用栅格功能。

使用方法：
    python test_vision.py [--device cuda|cpu] [--cam-height 0.8] [--grid-size 50] [--grid-range 3.0]

按 'q' 键退出。
"""

import argparse
import sys
from pathlib import Path

# 添加父目录到路径，以便导入 laptop_brain
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from laptop_brain import PerceptionModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试 PerceptionModule 视觉感知功能")
    parser.add_argument("--device", type=str, default="cuda", help="torch device (cuda/cpu)")
    parser.add_argument("--cam-height", type=float, default=0.8, help="相机高度（米），桌面测试建议 0.8")
    parser.add_argument("--fov-vert-deg", type=float, default=60.0, help="垂直视场角（度）")
    parser.add_argument("--fov-horz-deg", type=float, default=70.0, help="水平视场角（度）")
    parser.add_argument("--grid-size", type=int, default=50, help="占用栅格尺寸 (grid_size x grid_size)")
    parser.add_argument("--grid-range-m", type=float, default=3.0, help="栅格覆盖范围（米），3x3米")
    parser.add_argument("--camera-id", type=int, default=0, help="摄像头设备ID")
    parser.add_argument("--model-path", type=str, default=None, help="深度模型文件路径（默认: ../Model/depth_anything_v2_metric_hypersim_vits.pth）")
    return parser.parse_args()


def draw_robot_on_grid(grid_vis: np.ndarray, grid_size: int) -> np.ndarray:
    """
    在栅格可视化图像上绘制机器人位置（底部中心）。
    
    Args:
        grid_vis: 栅格可视化图像（BGR格式）
        grid_size: 原始栅格尺寸
    
    Returns:
        绘制了机器人位置的图像
    """
    vis_h, vis_w = grid_vis.shape[:2]
    
    # 计算机器人位置（底部中心）
    robot_x = vis_w // 2
    robot_y = vis_h - 10  # 距离底部10像素
    
    # 绘制机器人（红色圆点）
    cv2.circle(grid_vis, (robot_x, robot_y), 8, (0, 0, 255), -1)  # 红色实心圆
    cv2.circle(grid_vis, (robot_x, robot_y), 12, (0, 0, 255), 2)  # 红色外圈
    
    # 绘制前方方向指示（小箭头）
    arrow_length = 15
    arrow_end_x = robot_x
    arrow_end_y = robot_y - arrow_length
    cv2.arrowedLine(grid_vis, (robot_x, robot_y), (arrow_end_x, arrow_end_y), (0, 255, 0), 2, tipLength=0.3)
    
    # 添加文字标签
    cv2.putText(grid_vis, "Robot", (robot_x - 25, robot_y + 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return grid_vis


def main() -> None:
    args = parse_args()
    
    print("=" * 60)
    print("PerceptionModule 视觉测试")
    print("=" * 60)
    print(f"设备: {args.device}")
    print(f"相机高度: {args.cam_height} 米")
    print(f"栅格尺寸: {args.grid_size}x{args.grid_size}")
    print(f"栅格范围: {args.grid_range_m}x{args.grid_range_m} 米")
    print("按 'q' 键退出")
    print("=" * 60)
    
    # 初始化 PerceptionModule
    print("\n正在加载深度模型...")
    # 如果未指定模型路径，PerceptionModule 会自动搜索 Model 文件夹
    model_path = args.model_path
    
    perception = PerceptionModule(
        device=args.device,
        fov_vert_deg=args.fov_vert_deg,
        fov_horz_deg=args.fov_horz_deg,
        grid_size=args.grid_size,
        grid_range_m=args.grid_range_m,
        model_path=model_path,
    )
    
    # 手动覆盖相机高度（用于桌面测试）
    perception.cam_height = args.cam_height
    print(f"相机高度已设置为: {perception.cam_height} 米")
    
    # 打开摄像头
    print(f"\n正在打开摄像头 (ID={args.camera_id})...")
    cap = cv2.VideoCapture(args.camera_id)
    
    if not cap.isOpened():
        print(f"错误: 无法打开摄像头 {args.camera_id}")
        return
    
    # 设置摄像头分辨率（可选）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("摄像头已打开，开始处理...")
    print("显示窗口:")
    print("  - 'Raw RGB': 原始输入视频")
    print("  - 'Depth Map': 深度图彩色可视化")
    print("  - 'Occupancy Grid': 占用栅格（俯视图）")
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("警告: 无法读取摄像头帧")
                break
            
            frame_count += 1
            
            # 处理图像：获取占用栅格和可视化
            grid, depth_colormap, grid_vis = perception.get_local_grid(frame)
            
            # 放大栅格可视化以便清晰查看（从200x200放大到400x400）
            grid_vis_large = cv2.resize(grid_vis, (400, 400), interpolation=cv2.INTER_NEAREST)
            
            # 在栅格上绘制机器人位置
            grid_vis_large = draw_robot_on_grid(grid_vis_large.copy(), args.grid_size)
            
            # 在深度图上添加信息文本
            depth_with_info = depth_colormap.copy()
            cv2.putText(depth_with_info, f"Frame: {frame_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(depth_with_info, f"Cam Height: {perception.cam_height:.2f}m", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # 在原始图像上添加信息
            frame_with_info = frame.copy()
            cv2.putText(frame_with_info, f"Frame: {frame_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 在栅格上添加信息
            cv2.putText(grid_vis_large, f"Grid: {args.grid_size}x{args.grid_size}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(grid_vis_large, f"Range: {args.grid_range_m}m", (10, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 计算占用率统计
            occupied_cells = np.sum(grid > 0)
            total_cells = grid.size
            occupancy_rate = (occupied_cells / total_cells) * 100 if total_cells > 0 else 0
            cv2.putText(grid_vis_large, f"Occupied: {occupied_cells}/{total_cells} ({occupancy_rate:.1f}%)", 
                       (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # 显示三个窗口
            cv2.imshow("Raw RGB", frame_with_info)
            cv2.imshow("Depth Map", depth_with_info)
            cv2.imshow("Occupancy Grid", grid_vis_large)
            
            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n用户按下 'q'，退出...")
                break
            
            # 每30帧打印一次状态
            if frame_count % 30 == 0:
                print(f"已处理 {frame_count} 帧 | 占用率: {occupancy_rate:.1f}%")
    
    except KeyboardInterrupt:
        print("\n\n用户中断 (Ctrl+C)")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 清理资源
        cap.release()
        cv2.destroyAllWindows()
        print("\n资源已释放，程序退出")


if __name__ == "__main__":
    main()

