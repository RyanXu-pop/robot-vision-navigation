"""
测试地标位置计算函数
"""

import numpy as np
import cv2
from pathlib import Path
import sys

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from landmark_position import calculate_landmark_position


def test_basic_calculation():
    """基本计算测试"""
    print("=" * 70)
    print("地标位置计算测试")
    print("=" * 70)
    
    # 模拟参数
    image_width = 640
    image_height = 480
    fov_horz_deg = 70.0
    
    # 创建一个模拟深度图（中心区域深度为 2.0 米）
    depth_map = np.ones((image_height, image_width), dtype=np.float32) * 5.0
    # 中心区域设置为 2.0 米
    center_u, center_v = image_width // 2, image_height // 2
    depth_map[center_v-50:center_v+50, center_u-50:center_u+50] = 2.0
    
    # 边界框（中心位置）
    bbox = (center_u - 30, center_v - 30, center_u + 30, center_v + 30)
    
    # VO 位姿（机器人位置和朝向）
    vo_pose = (1.0, 0.5, 0.0)  # x=1.0m, y=0.5m, theta=0°（朝向正 X）
    
    # 对齐参数（假设无旋转，只有偏移）
    alignment_params = (0.0, 0.0, 0.0)  # offset_x=0, offset_y=0, rotation=0
    
    try:
        x_map, y_map = calculate_landmark_position(
            bbox=bbox,
            depth_map=depth_map,
            vo_pose=vo_pose,
            alignment_params=alignment_params,
            image_width=image_width,
            image_height=image_height,
            fov_horz_deg=fov_horz_deg,
        )
        
        print(f"✓ 计算成功")
        print(f"  边界框中心: ({center_u}, {center_v})")
        print(f"  VO 位姿: x={vo_pose[0]:.2f}m, y={vo_pose[1]:.2f}m, θ={np.rad2deg(vo_pose[2]):.1f}°")
        print(f"  地标地图坐标: x={x_map:.3f}m, y={y_map:.3f}m")
        print(f"  预期：地标应该在机器人前方约 2.0 米处")
        
    except Exception as e:
        print(f"✗ 计算失败: {e}")
        import traceback
        traceback.print_exc()


def test_with_rotation():
    """测试带旋转的情况"""
    print("\n" + "=" * 70)
    print("测试：机器人旋转 90 度")
    print("=" * 70)
    
    image_width = 640
    image_height = 480
    fov_horz_deg = 70.0
    
    # 模拟深度图
    depth_map = np.ones((image_height, image_width), dtype=np.float32) * 5.0
    center_u, center_v = image_width // 2, image_height // 2
    depth_map[center_v-50:center_v+50, center_u-50:center_u+50] = 2.0
    
    # 边界框（中心位置）
    bbox = (center_u - 30, center_v - 30, center_u + 30, center_v + 30)
    
    # VO 位姿（机器人朝向 90 度，即朝向正 Y）
    vo_pose = (1.0, 0.5, np.deg2rad(90.0))
    
    # 对齐参数
    alignment_params = (0.0, 0.0, 0.0)
    
    try:
        x_map, y_map = calculate_landmark_position(
            bbox=bbox,
            depth_map=depth_map,
            vo_pose=vo_pose,
            alignment_params=alignment_params,
            image_width=image_width,
            image_height=image_height,
            fov_horz_deg=fov_horz_deg,
        )
        
        print(f"✓ 计算成功")
        print(f"  VO 位姿: x={vo_pose[0]:.2f}m, y={vo_pose[1]:.2f}m, θ={np.rad2deg(vo_pose[2]):.1f}°")
        print(f"  地标地图坐标: x={x_map:.3f}m, y={y_map:.3f}m")
        
    except Exception as e:
        print(f"✗ 计算失败: {e}")
        import traceback
        traceback.print_exc()


def test_with_alignment():
    """测试带对齐参数的情况"""
    print("\n" + "=" * 70)
    print("测试：应用对齐变换")
    print("=" * 70)
    
    image_width = 640
    image_height = 480
    fov_horz_deg = 70.0
    
    # 模拟深度图
    depth_map = np.ones((image_height, image_width), dtype=np.float32) * 5.0
    center_u, center_v = image_width // 2, image_height // 2
    depth_map[center_v-50:center_v+50, center_u-50:center_u+50] = 2.0
    
    # 边界框
    bbox = (center_u - 30, center_v - 30, center_u + 30, center_v + 30)
    
    # VO 位姿
    vo_pose = (1.0, 0.5, 0.0)
    
    # 对齐参数（有偏移和旋转）
    alignment_params = (2.0, 1.0, np.deg2rad(45.0))  # offset_x=2m, offset_y=1m, rotation=45°
    
    try:
        x_map, y_map = calculate_landmark_position(
            bbox=bbox,
            depth_map=depth_map,
            vo_pose=vo_pose,
            alignment_params=alignment_params,
            image_width=image_width,
            image_height=image_height,
            fov_horz_deg=fov_horz_deg,
        )
        
        print(f"✓ 计算成功")
        print(f"  对齐参数: offset=({alignment_params[0]:.2f}, {alignment_params[1]:.2f}), rotation={np.rad2deg(alignment_params[2]):.1f}°")
        print(f"  地标地图坐标: x={x_map:.3f}m, y={y_map:.3f}m")
        
    except Exception as e:
        print(f"✗ 计算失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_basic_calculation()
    test_with_rotation()
    test_with_alignment()
    print("\n" + "=" * 70)
    print("测试完成")
    print("=" * 70)

