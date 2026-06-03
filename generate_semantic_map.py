"""
使用 Qwen2-VL-2B 自动从录制数据生成语义地图 semantic_map.json

数据来源：
- 图像：rec_data/frame_xxxxxx.jpg
- 轨迹：rec_data/trajectory.json
  [
    {"frame_id": "frame_000000.jpg", "pose": [x, y, theta]},
    ...
  ]

流程：
1. 逐帧读取图像和位姿
2. 调用 Qwen2-VL-2B：
   提示词：让模型输出 JSON:
   {"room": "Kitchen", "landmarks": ["table", "fridge"]}
3. 对连续帧中相同 room 的片段做聚类：
   - 若同一 room 连续出现 >= min_consecutive 帧
   - 且机器人在该段内运动距离 >= min_move
   - 则将该段的位姿取平均，作为该 room 的一个候选位置
4. 对每个 room，将所有候选位置再平均，得到最终坐标
5. 保存 semantic_map.json，并在 map.png 上可视化
"""

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

import cv2
import numpy as np
import torch


def load_vlm_model(device: torch.device):
    """加载 Qwen2-VL-2B-Instruct（4bit）"""
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    from qwen_vl_utils import process_vision_info

    logging.info("正在加载 Qwen2-VL-2B-Instruct 模型（4-bit 量化）...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    model_id = "Qwen/Qwen2-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map={"": device},
        trust_remote_code=True,
    )
    model.eval()

    return model, processor, process_vision_info


def vlm_analyze(
    model,
    processor,
    process_vision_info,
    device: torch.device,
    image_bgr: np.ndarray,
) -> Dict[str, Any]:
    """调用 VLM，对单帧图像进行语义分析，返回 dict: {"room": str, "landmarks": [..]}"""
    from PIL import Image

    # BGR -> RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    prompt = (
        "You are a robot indoor navigation assistant.\n"
        "Analyze the image and answer in JSON.\n"
        "Describe the room function (e.g., Kitchen, Living Room, Bedroom, Doorway, Corridor, Office).\n"
        "Also list 2-5 main visible landmarks (objects or furniture).\n"
        "Output JSON ONLY in this exact format:\n"
        "{\"room\": \"RoomName\", \"landmarks\": [\"item1\", \"item2\"]}\n"
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    # 从输出中提取 JSON
    try:
        match = re.search(r"\{.*\}", output_text, re.DOTALL)
        if not match:
            logging.warning(f"VLM 输出中未找到 JSON，原文: {output_text!r}")
            return {}
        json_text = match.group(0)
        obj = json.loads(json_text)
        if not isinstance(obj, dict):
            logging.warning(f"VLM JSON 解析结果不是 dict: {obj!r}")
            return {}
        return obj
    except Exception as e:
        logging.warning(f"解析 VLM JSON 失败: {e} | 输出: {output_text!r}")
        return {}


def parse_args():
    parser = argparse.ArgumentParser(description="生成语义地图 semantic_map.json")
    parser.add_argument("--rec-dir", type=str, default="rec_data", help="录制数据目录（包含图像和 trajectory.json）")
    parser.add_argument("--trajectory", type=str, default="trajectory.json", help="轨迹 JSON 文件名（相对 rec-dir）")
    parser.add_argument("--device", type=str, default="cuda", help="设备：cuda 或 cpu")

    parser.add_argument("--min-consecutive", type=int, default=5, help="同一房间连续帧的最小数量")
    parser.add_argument("--min-move", type=float, default=0.3, help="一个片段内机器人最小运动距离（米）")

    parser.add_argument("--map-path", type=str, default="map/map.png", help="用于可视化的地图文件")
    parser.add_argument("--resolution", type=float, default=0.025, help="地图分辨率（米/像素）")
    parser.add_argument("--map-origin-x", type=float, default=0.0, help="地图原点 X（米）")
    parser.add_argument("--map-origin-y", type=float, default=0.0, help="地图原点 Y（米）")
    parser.add_argument("--output", type=str, default="semantic_map.json", help="输出语义地图 JSON 文件路径")

    return parser.parse_args()


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def cluster_room_segments(
    records: List[Dict[str, Any]],
    min_consecutive: int,
    min_move: float,
) -> Dict[str, List[Tuple[float, float]]]:
    """
    根据 VLM 输出的 room 标签，对连续片段聚类，返回：
    room -> [ (x, y), ... ] 候选位置列表
    """
    room_positions: Dict[str, List[Tuple[float, float]]] = {}

    current_room: str = ""
    current_positions: List[Tuple[float, float]] = []

    def flush_segment():
        nonlocal current_room, current_positions, room_positions
        if not current_room or len(current_positions) < min_consecutive:
            current_positions = []
            return

        # 片段内的位移
        move_dist = distance(current_positions[0], current_positions[-1])
        if move_dist < min_move:
            # 机器人移动太少，可能是站在门口/转头，不计入
            current_positions = []
            return

        # 取平均坐标
        xs = [p[0] for p in current_positions]
        ys = [p[1] for p in current_positions]
        avg_x = float(sum(xs) / len(xs))
        avg_y = float(sum(ys) / len(ys))

        room_positions.setdefault(current_room, []).append((avg_x, avg_y))
        logging.info(
            f"片段聚类: room={current_room}, 帧数={len(current_positions)}, "
            f"move={move_dist:.2f}m, avg=({avg_x:.2f}, {avg_y:.2f})"
        )

        current_positions = []

    for rec in records:
        room = rec.get("room") or ""
        pose = rec.get("pose")
        if not pose or len(pose) < 2:
            continue
        pos_xy = (float(pose[0]), float(pose[1]))

        if not room:
            # 无有效标签，结束当前片段
            flush_segment()
            current_room = ""
            continue

        # 房间标签改变，结束前一个片段
        if current_room and room != current_room:
            flush_segment()

        current_room = room
        current_positions.append(pos_xy)

    # 最后一次
    flush_segment()

    return room_positions


def merge_room_positions(room_positions: Dict[str, List[Tuple[float, float]]]) -> Dict[str, Tuple[float, float]]:
    """
    对每个房间的多个候选位置再做一次平均，得到一个最终坐标
    """
    final_positions: Dict[str, Tuple[float, float]] = {}
    for room, pts in room_positions.items():
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        avg_x = float(sum(xs) / len(xs))
        avg_y = float(sum(ys) / len(ys))
        final_positions[room] = (avg_x, avg_y)
        logging.info(
            f"房间 {room}: {len(pts)} 个候选位置，最终平均点 = ({avg_x:.2f}, {avg_y:.2f})"
        )
    return final_positions


def world_to_pixel(
    x: float,
    y: float,
    resolution: float,
    origin_x: float,
    origin_y: float,
    img_h: int,
) -> Tuple[int, int]:
    """
    世界坐标 -> 像素坐标
    使用与 GlobalPlanner 一致的约定：
    - 地图坐标 (map_x, map_y) = ((x - origin_x)/resolution, (y - origin_y)/resolution)
    - OpenCV 像素 y 轴向下，所以像素 y = img_h - map_y
    """
    map_x = (x - origin_x) / resolution
    map_y = (y - origin_y) / resolution
    px = int(round(map_x))
    py = int(round(img_h - map_y))
    return px, py


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    rec_dir = Path(args.rec_dir)
    traj_path = rec_dir / args.trajectory
    if not traj_path.exists():
        logging.error(f"轨迹文件不存在: {traj_path}")
        return

    # 加载轨迹
    with traj_path.open("r", encoding="utf-8") as f:
        traj_data = json.load(f)

    if not isinstance(traj_data, list):
        logging.error(f"trajectory.json 格式错误，期待 list，实际: {type(traj_data)}")
        return

    logging.info(f"载入轨迹记录 {len(traj_data)} 条")

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    logging.info(f"使用设备: {device}")

    # 加载 VLM
    try:
        model, processor, process_vision_info = load_vlm_model(device)
    except Exception as e:
        logging.error(f"加载 VLM 模型失败: {e}")
        return

    # 逐帧分析
    enriched_records: List[Dict[str, Any]] = []
    for idx, rec in enumerate(traj_data):
        frame_id = rec.get("frame_id")
        pose = rec.get("pose")
        if not frame_id or not pose or len(pose) < 2:
            continue

        img_path = rec_dir / frame_id
        if not img_path.exists():
            logging.warning(f"图像文件不存在，跳过: {img_path}")
            continue

        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            logging.warning(f"无法读取图像，跳过: {img_path}")
            continue

        logging.info(f"[{idx+1}/{len(traj_data)}] 分析帧 {frame_id} @ pose=({pose[0]:.2f}, {pose[1]:.2f})")
        vlm_result = vlm_analyze(model, processor, process_vision_info, device, image)

        room_name = ""
        landmarks = []
        if vlm_result:
            room_name = str(vlm_result.get("room") or "").strip()
            lm = vlm_result.get("landmarks")
            if isinstance(lm, list):
                landmarks = [str(x) for x in lm]

        if room_name:
            logging.info(f"  -> room={room_name}, landmarks={landmarks}")
        else:
            logging.info(f"  -> 无有效房间标签")

        enriched_records.append(
            {
                "frame_id": frame_id,
                "pose": pose,
                "room": room_name,
                "landmarks": landmarks,
            }
        )

    # 聚类连续片段
    room_positions = cluster_room_segments(
        enriched_records,
        min_consecutive=args.min_consecutive,
        min_move=args.min_move,
    )

    # 对每个 room 得到一个最终位置
    final_positions = merge_room_positions(room_positions)

    # 保存 semantic_map.json
    output_path = Path(args.output)
    semantic_map = {room: [x, y] for room, (x, y) in final_positions.items()}

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(semantic_map, f, ensure_ascii=False, indent=2)

    logging.info(f"✓ 已保存语义地图到: {output_path.resolve()}")
    logging.info(f"内容: {json.dumps(semantic_map, ensure_ascii=False, indent=2)}")

    # ================= 可视化 =================
    map_path = Path(args.map_path)
    if not map_path.exists():
        logging.warning(f"地图文件不存在，跳过可视化: {map_path}")
        return

    map_img = cv2.imread(str(map_path), cv2.IMREAD_COLOR)
    if map_img is None:
        logging.warning(f"无法读取地图图像，跳过可视化: {map_path}")
        return

    h, w = map_img.shape[:2]
    vis = map_img.copy()

    for room, (x, y) in final_positions.items():
        px, py = world_to_pixel(
            x,
            y,
            resolution=args.resolution,
            origin_x=args.map_origin_x,
            origin_y=args.map_origin_y,
            img_h=h,
        )
        if 0 <= px < w and 0 <= py < h:
            cv2.circle(vis, (px, py), 6, (0, 0, 255), -1)
            cv2.putText(
                vis,
                room,
                (px + 5, py - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                lineType=cv2.LINE_AA,
            )

    # 保存和显示
    vis_path = output_path.with_suffix(".png")
    cv2.imwrite(str(vis_path), vis)
    logging.info(f"✓ 已保存语义点可视化到: {vis_path.resolve()}")

    cv2.namedWindow("Semantic Map Preview", cv2.WINDOW_NORMAL)
    cv2.imshow("Semantic Map Preview", vis)
    print("按任意键关闭语义地图预览窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


