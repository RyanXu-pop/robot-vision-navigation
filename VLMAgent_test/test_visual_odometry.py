"""
测试脚本：使用笔记本摄像头测试视觉里程计（Visual Odometry）功能

使用方法：
    python test_visual_odometry.py [--device cuda|cpu] [--cam-height 0.8]

按 'q' 键退出。

测试方法：
1. 将笔记本放在桌面上
2. 缓慢移动笔记本（前后、左右、旋转）
3. 观察控制台输出的 VO 运动量和累计位姿
"""

import argparse
import sys
from pathlib import Path

# 添加父目录到路径，以便导入 laptop_brain 和 visual_odometry
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import time
from laptop_brain import PerceptionModule
from visual_odometry import VisualOdometry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试视觉里程计功能")
    parser.add_argument("--device", type=str, default="cuda", help="torch device (cuda/cpu)")
    parser.add_argument("--cam-height", type=float, default=0.8, help="相机高度（米），桌面测试建议 0.8")
    parser.add_argument("--fov-vert-deg", type=float, default=60.0, help="垂直视场角（度）")
    parser.add_argument("--fov-horz-deg", type=float, default=70.0, help="水平视场角（度）")
    parser.add_argument("--camera-id", type=int, default=0, help="摄像头设备ID")
    parser.add_argument("--model-path", type=str, default=None, help="深度模型文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    print("=" * 70)
    print("视觉里程计（Visual Odometry）测试")
    print("=" * 70)
    print(f"设备: {args.device}")
    print(f"相机高度: {args.cam_height} 米")
    print(f"视场角: {args.fov_horz_deg}° x {args.fov_vert_deg}°")
    print("\n测试说明:")
    print("  1. 将笔记本放在桌面上")
    print("  2. 缓慢移动笔记本（前后、左右、旋转）")
    print("  3. 观察控制台输出的 VO 运动量和累计位姿")
    print("  4. 按 'q' 键退出")
    print("=" * 70)
    
    # 初始化 PerceptionModule（用于获取深度图）
    print("\n正在加载深度模型...")
    perception = PerceptionModule(
        device=args.device,
        fov_vert_deg=args.fov_vert_deg,
        fov_horz_deg=args.fov_horz_deg,
        grid_size=50,
        grid_range_m=3.0,
        model_path=args.model_path,
    )
    perception.cam_height = args.cam_height
    print("✓ 深度模型加载完成")
    
    # 初始化视觉里程计
    print("\n正在初始化视觉里程计...")
    vo = VisualOdometry(
        min_matches=50,
        max_distance=3.0,
        image_width=640,
        image_height=480,
        fov_horz_deg=args.fov_horz_deg,
        fov_vert_deg=args.fov_vert_deg,
    )
    print("✓ 视觉里程计初始化完成")
    
    # 打开摄像头
    print(f"\n正在打开摄像头 (ID={args.camera_id})...")
    cap = cv2.VideoCapture(args.camera_id)
    
    if not cap.isOpened():
        print(f"✗ 错误: 无法打开摄像头 {args.camera_id}")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✓ 摄像头已打开")
    
    print("\n开始测试...")
    print("-" * 70)
    
    frame_count = 0
    last_print_time = time.time()
    print_interval = 0.5  # 每0.5秒打印一次
    
    # 累计位姿（用于显示）
    accumulated_x = 0.0
    accumulated_y = 0.0
    accumulated_theta = 0.0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("警告: 无法读取摄像头帧")
                break
            
            frame_count += 1
            frame = cv2.resize(frame, (640, 480))
            
            # 获取深度图
            depth_tensor = perception._infer_depth(frame)
            depth_map = depth_tensor.cpu().numpy()  # 单位：米
            
            # 运行视觉里程计
            dx, dy, dtheta = vo.update(frame, depth_map)
            
            # 更新累计位姿
            if dx != 0.0 or dy != 0.0 or dtheta != 0.0:
                # VO 跟踪成功
                accumulated_theta += dtheta
                accumulated_x += dx * np.cos(accumulated_theta) - dy * np.sin(accumulated_theta)
                accumulated_y += dx * np.sin(accumulated_theta) + dy * np.cos(accumulated_theta)
                
                # 定期打印结果
                current_time = time.time()
                if current_time - last_print_time >= print_interval:
                    print(f"📍 VO: dx={dx:+.4f}m, dy={dy:+.4f}m, dtheta={np.rad2deg(dtheta):+6.2f}° | "
                          f"累计位姿: x={accumulated_x:+.3f}m, y={accumulated_y:+.3f}m, θ={np.rad2deg(accumulated_theta):+6.1f}°")
                    last_print_time = current_time
            else:
                # VO 跟踪失败
                if frame_count % 30 == 0:
                    print("⚠️  VO 跟踪失败（特征点不足或匹配失败）")
            
            # 可视化：在图像上显示位姿信息
            display_frame = frame.copy()
            
            # 添加文字信息
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            # 显示当前帧的 VO 结果
            y_offset = 30
            cv2.putText(display_frame, f"Frame: {frame_count}", (10, y_offset),
                       font, font_scale, (0, 255, 0), thickness)
            
            if dx != 0.0 or dy != 0.0 or dtheta != 0.0:
                cv2.putText(display_frame, f"VO: dx={dx:+.3f}m, dy={dy:+.3f}m, dtheta={np.rad2deg(dtheta):+.2f}deg",
                           (10, y_offset + 30), font, font_scale, (0, 255, 255), thickness)
            else:
                cv2.putText(display_frame, "VO: Tracking Lost",
                           (10, y_offset + 30), font, font_scale, (0, 0, 255), thickness)
            
            # 显示累计位姿
            cv2.putText(display_frame, f"Pose: x={accumulated_x:+.2f}m, y={accumulated_y:+.2f}m, theta={np.rad2deg(accumulated_theta):+.1f}deg",
                      (10, y_offset + 60), font, font_scale, (255, 255, 0), thickness)
            
            # 显示深度图（用于参考）
            depth_tensor = perception._infer_depth(frame)
            depth = depth_tensor.cpu().numpy()
            depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_vis = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)
            
            # 显示窗口
            cv2.imshow("RGB (Move laptop to test VO)", display_frame)
            cv2.imshow("Depth Map", depth_vis)
            
            # 检查按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n用户按下 'q'，退出...")
                break
    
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
        
        # 打印最终统计
        print("\n" + "=" * 70)
        print("测试完成 - 最终统计")
        print("=" * 70)
        print(f"总帧数: {frame_count}")
        print(f"最终位姿: x={accumulated_x:.3f}m, y={accumulated_y:.3f}m, θ={np.rad2deg(accumulated_theta):.1f}°")
        print(f"总位移: {np.sqrt(accumulated_x**2 + accumulated_y**2):.3f}m")
        print("=" * 70)
        print("资源已释放，程序退出")


if __name__ == "__main__":
    main()

