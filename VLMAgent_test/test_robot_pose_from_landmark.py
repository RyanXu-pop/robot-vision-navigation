"""
测试从地标反推机器人位姿的函数（带可视化）
"""

import numpy as np
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Arc
from pathlib import Path

# 设置 matplotlib 中文字体支持
import matplotlib
import platform
import warnings

def setup_chinese_font():
    """设置 matplotlib 中文字体支持"""
    # 根据操作系统设置中文字体
    if platform.system() == 'Windows':
        # Windows 系统常用中文字体
        font_list = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'Arial Unicode MS', 'SimSun']
    elif platform.system() == 'Darwin':  # macOS
        font_list = ['Arial Unicode MS', 'Heiti TC', 'STHeiti', 'PingFang SC']
    else:  # Linux
        font_list = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'Droid Sans Fallback']
    
    plt.rcParams['font.sans-serif'] = font_list
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    # 测试中文字体是否可用
    try:
        fig_test = plt.figure(figsize=(1, 1))
        ax_test = fig_test.add_subplot(111)
        ax_test.text(0.5, 0.5, '测试', fontsize=12)
        plt.close(fig_test)
    except Exception as e:
        warnings.warn(f"中文字体可能不可用: {e}。建议安装中文字体或使用英文标签。")

# 初始化字体设置
setup_chinese_font()

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from landmark_position import calculate_robot_pose_from_landmark


def visualize_robot_pose_from_landmark(
    landmark_coords: tuple,
    landmark_facing: float,
    bbox_center_x: float,
    measured_distance: float,
    image_width: int,
    fov_horz_deg: float,
    robot_pose: tuple,
    title: str = "机器人位姿反推可视化",
    show_image_coords: bool = True,
):
    """
    可视化地标和机器人位姿的几何关系
    
    Args:
        landmark_coords: 地标位置 (Lx, Ly)
        landmark_facing: 地标朝向（弧度）
        bbox_center_x: 边界框中心 x 坐标（像素）
        measured_distance: 测量距离（米）
        image_width: 图像宽度（像素）
        fov_horz_deg: 水平视场角（度）
        robot_pose: 机器人位姿 (xR, yR, θR)
        title: 图表标题
        show_image_coords: 是否显示图像坐标系示意图
    """
    Lx, Ly = landmark_coords
    xR, yR, θR = robot_pose
    
    # 计算视觉偏移角
    offset_normalized = (bbox_center_x - image_width / 2.0) / image_width
    fov_horz_rad = np.deg2rad(fov_horz_deg)
    α = offset_normalized * fov_horz_rad
    
    # 创建图形
    if show_image_coords:
        fig = plt.figure(figsize=(16, 6))
        gs = fig.add_gridspec(1, 2, width_ratios=[2, 1])
        ax1 = fig.add_subplot(gs[0])  # 世界坐标系
        ax2 = fig.add_subplot(gs[1])  # 图像坐标系
    else:
        fig, ax1 = plt.subplots(figsize=(10, 8))
    
    # ========== 世界坐标系可视化 ==========
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('X (米)', fontsize=12)
    ax1.set_ylabel('Y (米)', fontsize=12)
    ax1.set_title(title, fontsize=14, fontweight='bold')
    
    # 绘制地标
    ax1.plot(Lx, Ly, 'ro', markersize=15, label='地标', zorder=5)
    ax1.text(Lx + 0.2, Ly + 0.2, '地标', fontsize=11, color='red', fontweight='bold')
    
    # 绘制地标朝向箭头
    arrow_length = 0.8
    landmark_arrow = FancyArrowPatch(
        (Lx, Ly),
        (Lx + arrow_length * np.cos(landmark_facing), 
         Ly + arrow_length * np.sin(landmark_facing)),
        arrowstyle='->', mutation_scale=20, color='red', linewidth=2,
        label=f'地标朝向 ({np.rad2deg(landmark_facing):.1f}°)'
    )
    ax1.add_patch(landmark_arrow)
    
    # 绘制机器人位置
    ax1.plot(xR, yR, 'bs', markersize=15, label='机器人', zorder=5)
    ax1.text(xR + 0.2, yR + 0.2, '机器人', fontsize=11, color='blue', fontweight='bold')
    
    # 绘制机器人朝向箭头
    robot_arrow = FancyArrowPatch(
        (xR, yR),
        (xR + arrow_length * np.cos(θR),
         yR + arrow_length * np.sin(θR)),
        arrowstyle='->', mutation_scale=20, color='blue', linewidth=2,
        label=f'机器人朝向 ({np.rad2deg(θR):.1f}°)'
    )
    ax1.add_patch(robot_arrow)
    
    # 绘制距离向量（从地标指向机器人）
    ax1.plot([Lx, xR], [Ly, yR], 'k--', linewidth=2, alpha=0.5, label=f'距离向量 ({measured_distance:.2f}m)')
    
    # 绘制距离标注
    mid_x = (Lx + xR) / 2
    mid_y = (Ly + yR) / 2
    ax1.text(mid_x, mid_y, f'{measured_distance:.2f}m', 
             fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    # 绘制视觉偏移角标注（如果不在中心）
    if abs(α) > 0.01:
        # 计算视觉偏移方向
        visual_dir = landmark_facing + np.pi + α
        angle_start_deg = np.rad2deg(landmark_facing + np.pi)
        angle_end_deg = np.rad2deg(visual_dir)
        
        # 绘制视觉偏移角弧线
        arc_radius = 0.4
        arc = Arc((Lx, Ly), 2*arc_radius, 2*arc_radius, 
                 angle=0, theta1=angle_start_deg, theta2=angle_end_deg,
                 color='green', linestyle='--', linewidth=1.5)
        ax1.add_patch(arc)
        
        # 标注角度
        mid_angle = (angle_start_deg + angle_end_deg) / 2
        label_x = Lx + (arc_radius + 0.1) * np.cos(np.deg2rad(mid_angle))
        label_y = Ly + (arc_radius + 0.1) * np.sin(np.deg2rad(mid_angle))
        ax1.text(label_x, label_y, f'α={np.rad2deg(α):.1f}°', 
                fontsize=9, color='green', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='lightgreen', alpha=0.7))
    
    # 设置坐标轴范围
    all_x = [Lx, xR]
    all_y = [Ly, yR]
    margin = 1.0
    ax1.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax1.set_ylim(min(all_y) - margin, max(all_y) + margin)
    
    ax1.legend(loc='upper right', fontsize=10)
    
    # ========== 图像坐标系可视化 ==========
    if show_image_coords:
        ax2.set_aspect('equal')
        ax2.set_xlim(-50, image_width + 50)
        ax2.set_ylim(-50, 50)
        ax2.set_xlabel('图像 X 坐标（像素）', fontsize=11)
        ax2.set_title('图像坐标系', fontsize=12, fontweight='bold')
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=1)
        ax2.axvline(x=image_width/2, color='gray', linestyle='--', linewidth=1, label='图像中心')
        
        # 绘制图像边界
        ax2.plot([0, image_width], [0, 0], 'k-', linewidth=2)
        ax2.plot([0, 0], [-10, 10], 'k-', linewidth=2)
        ax2.plot([image_width, image_width], [-10, 10], 'k-', linewidth=2)
        
        # 标记边界框中心位置
        ax2.plot(bbox_center_x, 0, 'go', markersize=12, label='边界框中心', zorder=5)
        ax2.text(bbox_center_x, 5, f'x={bbox_center_x:.0f}', 
                fontsize=10, ha='center', color='green', fontweight='bold')
        
        # 标记图像中心
        ax2.plot(image_width/2, 0, 'rx', markersize=12, label='图像中心', zorder=5)
        
        # 计算偏移量
        offset_px = bbox_center_x - image_width/2
        if abs(offset_px) > 1:
            # 绘制偏移箭头
            ax2.annotate('', xy=(bbox_center_x, 0), xytext=(image_width/2, 0),
                        arrowprops=dict(arrowstyle='<->', color='orange', lw=2))
            ax2.text(image_width/2 + offset_px/2, -8, 
                    f'偏移: {offset_px:.0f}px\n({np.rad2deg(α):.1f}°)',
                    fontsize=9, ha='center', color='orange', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
        
        ax2.legend(loc='upper right', fontsize=9)
        ax2.set_yticks([])
    
    plt.tight_layout()
    return fig


def test_center_aligned():
    """测试：地标在图像中心，机器人正对地标"""
    print("=" * 70)
    print("测试 1: 地标在图像中心，机器人正对地标")
    print("=" * 70)
    
    # 地标位置和朝向
    landmark_coords = (5.0, 3.0)  # 地标在 (5, 3)
    landmark_facing = np.deg2rad(0.0)  # 地标朝向正 X（0度）
    
    # 边界框中心在图像中心
    bbox_center_x = 320.0  # 图像宽度 640，中心是 320
    measured_distance = 2.0  # 机器人到地标距离 2 米
    
    image_width = 640
    fov_horz_deg = 70.0
    
    xR, yR, θR = calculate_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
    )
    
    print(f"地标位置: ({landmark_coords[0]:.2f}, {landmark_coords[1]:.2f})")
    print(f"地标朝向: {np.rad2deg(landmark_facing):.1f}°")
    print(f"边界框中心 x: {bbox_center_x:.1f} (图像中心)")
    print(f"测量距离: {measured_distance:.2f} 米")
    print()
    print(f"✓ 计算得到的机器人位姿:")
    print(f"  位置: ({xR:.3f}, {yR:.3f}) 米")
    print(f"  朝向: {np.rad2deg(θR):.1f}°")
    print()
    print(f"预期:")
    print(f"  机器人应该在地标后方 2 米处")
    print(f"  朝向应该与地标朝向相反（180°）")
    print(f"  位置应该在 (5.0 - 2.0, 3.0) = (3.0, 3.0) 附近")
    
    # 可视化
    fig = visualize_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
        robot_pose=(xR, yR, θR),
        title="测试 1: 地标在图像中心，机器人正对地标"
    )
    plt.show()


def test_right_offset():
    """测试：地标在图像右侧，机器人需要向右看"""
    print("\n" + "=" * 70)
    print("测试 2: 地标在图像右侧")
    print("=" * 70)
    
    landmark_coords = (5.0, 3.0)
    landmark_facing = np.deg2rad(0.0)  # 地标朝向正 X
    
    # 边界框中心在图像右侧（假设在 x=480）
    bbox_center_x = 480.0  # 图像宽度 640，中心是 320，480 在右侧
    measured_distance = 2.0
    
    image_width = 640
    fov_horz_deg = 70.0
    
    xR, yR, θR = calculate_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
    )
    
    print(f"地标位置: ({landmark_coords[0]:.2f}, {landmark_coords[1]:.2f})")
    print(f"边界框中心 x: {bbox_center_x:.1f} (图像右侧)")
    print(f"测量距离: {measured_distance:.2f} 米")
    print()
    print(f"✓ 计算得到的机器人位姿:")
    print(f"  位置: ({xR:.3f}, {yR:.3f}) 米")
    print(f"  朝向: {np.rad2deg(θR):.1f}°")
    print()
    print(f"预期:")
    print(f"  机器人朝向应该略向右偏（> 180°）")
    print(f"  因为地标在图像右侧，机器人需要向右看")
    
    # 可视化
    fig = visualize_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
        robot_pose=(xR, yR, θR),
        title="测试 2: 地标在图像右侧"
    )
    plt.show()


def test_left_offset():
    """测试：地标在图像左侧"""
    print("\n" + "=" * 70)
    print("测试 3: 地标在图像左侧")
    print("=" * 70)
    
    landmark_coords = (5.0, 3.0)
    landmark_facing = np.deg2rad(0.0)
    
    # 边界框中心在图像左侧
    bbox_center_x = 160.0  # 图像左侧
    measured_distance = 2.0
    
    image_width = 640
    fov_horz_deg = 70.0
    
    xR, yR, θR = calculate_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
    )
    
    print(f"地标位置: ({landmark_coords[0]:.2f}, {landmark_coords[1]:.2f})")
    print(f"边界框中心 x: {bbox_center_x:.1f} (图像左侧)")
    print(f"测量距离: {measured_distance:.2f} 米")
    print()
    print(f"✓ 计算得到的机器人位姿:")
    print(f"  位置: ({xR:.3f}, {yR:.3f}) 米")
    print(f"  朝向: {np.rad2deg(θR):.1f}°")
    print()
    print(f"预期:")
    print(f"  机器人朝向应该略向左偏（< 180°）")
    
    # 可视化
    fig = visualize_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
        robot_pose=(xR, yR, θR),
        title="测试 3: 地标在图像左侧"
    )
    plt.show()


def test_landmark_facing_different_direction():
    """测试：地标朝向不同方向"""
    print("\n" + "=" * 70)
    print("测试 4: 地标朝向 90 度（正 Y）")
    print("=" * 70)
    
    landmark_coords = (5.0, 3.0)
    landmark_facing = np.deg2rad(90.0)  # 地标朝向正 Y（90度）
    
    bbox_center_x = 320.0  # 图像中心
    measured_distance = 2.0
    
    image_width = 640
    fov_horz_deg = 70.0
    
    xR, yR, θR = calculate_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
    )
    
    print(f"地标位置: ({landmark_coords[0]:.2f}, {landmark_coords[1]:.2f})")
    print(f"地标朝向: {np.rad2deg(landmark_facing):.1f}° (正 Y)")
    print(f"边界框中心 x: {bbox_center_x:.1f} (图像中心)")
    print(f"测量距离: {measured_distance:.2f} 米")
    print()
    print(f"✓ 计算得到的机器人位姿:")
    print(f"  位置: ({xR:.3f}, {yR:.3f}) 米")
    print(f"  朝向: {np.rad2deg(θR):.1f}°")
    print()
    print(f"预期:")
    print(f"  机器人应该在地标后方（相对于地标朝向）")
    print(f"  朝向应该是 90° + 180° = 270° (或 -90°)")
    
    # 可视化
    fig = visualize_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
        robot_pose=(xR, yR, θR),
        title="测试 4: 地标朝向 90 度（正 Y）"
    )
    plt.show()


def test_verification():
    """验证：计算得到的机器人位置是否与地标位置和距离一致"""
    print("\n" + "=" * 70)
    print("验证：检查计算结果的合理性")
    print("=" * 70)
    
    landmark_coords = (5.0, 3.0)
    landmark_facing = np.deg2rad(0.0)
    bbox_center_x = 320.0
    measured_distance = 2.0
    
    image_width = 640
    fov_horz_deg = 70.0
    
    xR, yR, θR = calculate_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
    )
    
    # 计算实际距离
    dx = xR - landmark_coords[0]
    dy = yR - landmark_coords[1]
    actual_distance = np.sqrt(dx**2 + dy**2)
    
    print(f"地标位置: ({landmark_coords[0]:.2f}, {landmark_coords[1]:.2f})")
    print(f"机器人位置: ({xR:.3f}, {yR:.3f})")
    print(f"测量距离: {measured_distance:.2f} 米")
    print(f"实际距离: {actual_distance:.3f} 米")
    print(f"距离误差: {abs(actual_distance - measured_distance):.3f} 米")
    
    if abs(actual_distance - measured_distance) < 0.01:
        print("✓ 距离验证通过：实际距离与测量距离一致")
    else:
        print("⚠ 距离验证失败：实际距离与测量距离不一致")
    
    # 可视化
    fig = visualize_robot_pose_from_landmark(
        landmark_coords=landmark_coords,
        landmark_facing=landmark_facing,
        bbox_center_x=bbox_center_x,
        measured_distance=measured_distance,
        image_width=image_width,
        fov_horz_deg=fov_horz_deg,
        robot_pose=(xR, yR, θR),
        title="验证：检查计算结果的合理性"
    )
    plt.show()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="测试从地标反推机器人位姿（带可视化）")
    parser.add_argument("--test", type=int, default=None, 
                       help="运行特定测试 (1-5)，不指定则运行所有测试")
    parser.add_argument("--no-show", action="store_true",
                       help="不显示图形窗口（用于批量测试）")
    args = parser.parse_args()
    
    tests = [
        ("测试 1", test_center_aligned),
        ("测试 2", test_right_offset),
        ("测试 3", test_left_offset),
        ("测试 4", test_landmark_facing_different_direction),
        ("测试 5", test_verification),
    ]
    
    if args.test is not None:
        if 1 <= args.test <= len(tests):
            print(f"\n运行 {tests[args.test - 1][0]}...")
            tests[args.test - 1][1]()
        else:
            print(f"错误：测试编号必须在 1-{len(tests)} 之间")
    else:
        # 运行所有测试
        for test_name, test_func in tests:
            test_func()
            if not args.no_show:
                input("\n按 Enter 继续下一个测试...")
    
    print("\n" + "=" * 70)
    print("测试完成")
    print("=" * 70)
    
    if not args.no_show:
        plt.show()

