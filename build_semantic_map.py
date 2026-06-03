"""
交互式语义地图标注工具

功能：
- 读取 2D 栅格地图（map.png）
- 通过鼠标点击交互，为位置添加语义标签（如 "kitchen"）
- 将像素坐标转换为世界坐标（米），并保存到 semantic_map.json

使用示例：
    python build_semantic_map.py \
        --map-path map/map.png \
        --resolution 0.025 \
        --output semantic_map.json
"""

import cv2
import json
import argparse
from pathlib import Path
from typing import Dict, Tuple, List


# 全局变量（供鼠标回调使用）
g_state = {
    "image": None,          # 原始图像
    "vis_image": None,      # 带标注的可视化图像
    "resolution": 0.025,    # 米/像素
    "labels": {},           # 语义 -> [x, y]
    "pixel_points": {},     # 语义 -> (u, v) 像素坐标
    "window_name": "Semantic Map Builder",
}


def pixel_to_world(u: int, v: int, resolution: float) -> Tuple[float, float]:
    """
    像素坐标 -> 世界坐标（米）

    这里采用简单约定：
    - 原点在图像左上角
    - x 轴向右，y 轴向下
    - 1 像素 = resolution 米
    如需与全局规划严格对齐，可在后续根据 map_origin 等做转换。
    """
    x = u * resolution
    y = v * resolution
    return float(x), float(y)


def draw_labels():
    """根据当前 labels 重新绘制可视化图像。"""
    if g_state["image"] is None:
        return

    vis = g_state["image"].copy()
    for name, (x, y) in g_state["labels"].items():
        u, v = g_state["pixel_points"][name]
        # 画标记点
        cv2.circle(vis, (u, v), 5, (0, 0, 255), -1)
        # 文本稍微偏移，避免遮挡点
        cv2.putText(
            vis,
            name,
            (u + 5, v - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            lineType=cv2.LINE_AA,
        )

    g_state["vis_image"] = vis
    cv2.imshow(g_state["window_name"], g_state["vis_image"])


def on_mouse(event, x, y, flags, userdata):
    """鼠标回调：左键点击标注语义标签。"""
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    resolution = g_state["resolution"]
    world_x, world_y = pixel_to_world(x, y, resolution)

    print(f"\n点击像素坐标: (u={x}, v={y})")
    print(f"转换为世界坐标: (x={world_x:.3f} m, y={world_y:.3f} m)")

    try:
        name = input('请输入位置名称 (例如 "kitchen"，留空则取消本次标注): ').strip()
    except EOFError:
        # 非交互环境下避免崩溃
        print("输入中断，取消本次标注。")
        return

    if not name:
        print("未输入名称，本次点击不保存。")
        return

    # 保存到字典
    g_state["labels"][name] = [world_x, world_y]
    g_state["pixel_points"][name] = (int(x), int(y))

    print(f'已保存标注: "{name}" -> [{world_x:.3f}, {world_y:.3f}]')

    # 更新可视化
    draw_labels()


def parse_args():
    parser = argparse.ArgumentParser(description="交互式语义地图标注工具")
    parser.add_argument(
        "--map-path",
        type=str,
        default="map/map.png",
        help="地图图像路径（默认: map/map.png）",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.025,
        help="地图分辨率（米/像素），默认 0.025",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="semantic_map.json",
        help="输出 JSON 文件路径（默认: semantic_map.json）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    map_path = Path(args.map_path)
    if not map_path.exists():
        print(f"[错误] 地图文件不存在: {map_path}")
        return

    # 读取地图
    img = cv2.imread(str(map_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[错误] 无法读取地图图像: {map_path}")
        return

    g_state["image"] = img
    g_state["vis_image"] = img.copy()
    g_state["resolution"] = float(args.resolution)

    print("=" * 70)
    print("语义地图标注工具 (build_semantic_map.py)")
    print("=" * 70)
    print(f"地图路径: {map_path}")
    print(f"分辨率: {g_state['resolution']} m/px")
    print(f"输出文件: {args.output}")
    print("\n使用说明:")
    print("- 鼠标左键点击地图上的位置，在控制台输入语义名称（例如 kitchen）")
    print("- 同名标签会被新位置覆盖")
    print("- 按 's' 或 'q' 保存 semantic_map.json 并退出")
    print("- 按 ESC 退出（也会保存当前已标注的数据）")
    print("=" * 70)

    window_name = g_state["window_name"]
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, g_state["vis_image"])

    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        key = cv2.waitKey(50) & 0xFF

        if key in (ord("s"), ord("q"), 27):  # 's' / 'q' / ESC
            break

    cv2.destroyAllWindows()

    # 保存 JSON
    output_path = Path(args.output)
    data: Dict[str, List[float]] = g_state["labels"]

    try:
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n已保存语义地图到: {output_path.resolve()}")
        print("内容示例:")
        print(json.dumps(data, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"[错误] 保存 JSON 失败: {e}")


if __name__ == "__main__":
    main()


