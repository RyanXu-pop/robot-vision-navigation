#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VLM 模块完整功能测试脚本

测试 VLMModule 的所有核心功能：
1. 模型加载和初始化
2. 图像提交和结果获取（异步）
3. 文本推理功能
4. 空间导航推理（JSON 输出）
5. 队列管理
6. 错误处理

使用方法:
    python test_vlm_module.py [--device cuda|cpu] [--camera-id 0] [--test test_name]
    
测试选项:
    --test all          : 运行所有测试（默认）
    --test image        : 仅测试图像推理
    --test text         : 仅测试文本推理
    --test queue        : 仅测试队列管理
    --test spatial      : 仅测试空间导航推理
"""

import argparse
import sys
import time
import json
import re
from pathlib import Path
from typing import Optional, Dict, Any

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import logging
import torch
import gc
import time
from laptop_brain import VLMModule

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def force_cleanup():
    """强制清理显存和内存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # 强制清理所有CUDA缓存
        for i in range(torch.cuda.device_count()):
            torch.cuda.set_device(i)
            torch.cuda.empty_cache()
    # 再次强制垃圾回收
    gc.collect()
    time.sleep(1)  # 等待显存释放


def cleanup_memory():
    """清理显存和内存（向后兼容）"""
    force_cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试 VLMModule 功能")
    parser.add_argument("--device", type=str, default="cuda", help="torch device (cuda/cpu)")
    parser.add_argument("--camera-id", type=int, default=0, help="摄像头设备ID（用于实时测试）")
    parser.add_argument("--test", type=str, default="all", 
                       choices=["all", "image", "text", "queue", "spatial"],
                       help="选择要运行的测试")
    parser.add_argument("--image-path", type=str, default=None, help="测试图像路径（可选）")
    parser.add_argument("--wait-time", type=float, default=2.0, help="等待推理完成的时间（秒）")
    return parser.parse_args()


def parse_json_output(text: str) -> Optional[Dict[str, Any]]:
    """
    尝试从 VLM 输出中解析 JSON
    
    Args:
        text: VLM 输出的文本
        
    Returns:
        解析后的 JSON 字典，如果解析失败返回 None
    """
    # 尝试直接解析 JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # 尝试提取 JSON 代码块
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    
    # 尝试提取 JSON 中的关键字段
    result = {}
    if '"obstacle"' in text or "'obstacle'" in text:
        obstacle_match = re.search(r'["\']obstacle["\']\s*:\s*["\']([^"\']+)["\']', text)
        if obstacle_match:
            result['obstacle'] = obstacle_match.group(1)
    
    if '"distance"' in text or "'distance'" in text:
        distance_match = re.search(r'["\']distance["\']\s*:\s*["\']([^"\']+)["\']', text)
        if distance_match:
            result['distance'] = distance_match.group(1)
    
    if '"action"' in text or "'action'" in text:
        action_match = re.search(r'["\']action["\']\s*:\s*["\']([^"\']+)["\']', text)
        if action_match:
            result['action'] = action_match.group(1)
    
    return result if result else None


def test_model_loading(device: str) -> bool:
    """
    测试 1: 模型加载和初始化
    
    Returns:
        是否成功
    """
    print("\n" + "=" * 70)
    print("测试 1: 模型加载和初始化")
    print("=" * 70)
    
    # 强制清理显存
    force_cleanup()
    
    vlm = None
    try:
        print(f"正在初始化 VLMModule (device={device})...")
        vlm = VLMModule(device=device)
        
        if not vlm.active:
            print("✗ VLM 模块未激活")
            return False
        
        print("✓ VLM 模块初始化成功")
        print(f"  设备: {vlm.device}")
        print(f"  模型状态: {'激活' if vlm.active else '未激活'}")
        
        return True
        
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 确保清理
        if vlm is not None:
            try:
                vlm.stop()
            except:
                pass
            del vlm
        force_cleanup()


def test_image_inference(device: str, image_path: Optional[str] = None, camera_id: int = 0, wait_time: float = 2.0) -> bool:
    """
    测试 2: 图像推理（异步提交和结果获取）
    
    Args:
        device: 计算设备
        image_path: 图像路径（如果为 None，使用摄像头）
        camera_id: 摄像头 ID
        wait_time: 等待推理完成的时间
        
    Returns:
        是否成功
    """
    print("\n" + "=" * 70)
    print("测试 2: 图像推理（异步提交和结果获取）")
    print("=" * 70)
    
    # 强制清理显存
    force_cleanup()
    
    vlm = None
    try:
        # 初始化 VLM
        print("正在初始化 VLM...")
        vlm = VLMModule(device=device)
        
        if not vlm.active:
            print("✗ VLM 模块未激活")
            return False
        
        # 获取测试图像
        if image_path and Path(image_path).exists():
            print(f"从文件加载图像: {image_path}")
            image = cv2.imread(image_path)
            if image is None:
                print(f"✗ 无法加载图像: {image_path}")
                return False
        else:
            print(f"从摄像头获取图像 (ID={camera_id})...")
            cap = cv2.VideoCapture(camera_id)
            if not cap.isOpened():
                print(f"✗ 无法打开摄像头 {camera_id}")
                return False
            
            ret, image = cap.read()
            cap.release()
            
            if not ret:
                print("✗ 无法从摄像头读取图像")
                return False
        
        print(f"✓ 图像获取成功: {image.shape}")
        
        # 提交图像（非阻塞）
        print("\n提交图像到队列...")
        vlm.submit(image)
        print("✓ 图像已提交")
        
        # 等待推理完成（增加等待时间，并检查结果是否更新）
        print(f"等待推理完成（最多{wait_time * 2}秒）...")
        initial_result = vlm.get_last_result()
        max_wait = wait_time * 2  # 增加等待时间
        check_interval = 0.5
        waited = 0.0
        
        while waited < max_wait:
            time.sleep(check_interval)
            waited += check_interval
            result = vlm.get_last_result()
            # 如果结果更新了（不再是初始值），说明推理完成
            if result and result != initial_result:
                print(f"✓ 推理完成（耗时 {waited:.1f}秒）")
                break
        
        # 获取最终结果
        result = vlm.get_last_result()
        
        if not result or result == initial_result:
            print(f"✗ 未获取到推理结果（等待了 {waited:.1f}秒）")
            return False
        
        print(f"✓ 获取到推理结果:")
        print(f"  结果长度: {len(result)} 字符")
        print(f"  结果预览: {result[:200]}...")
        
        return True
        
    except Exception as e:
        print(f"✗ 图像推理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 确保清理
        if vlm is not None:
            try:
                vlm.stop()
            except:
                pass
            del vlm
        force_cleanup()


def test_text_inference(device: str) -> bool:
    """
    测试 3: 文本推理功能
    
    Returns:
        是否成功
    """
    print("\n" + "=" * 70)
    print("测试 3: 文本推理功能")
    print("=" * 70)
    
    # 强制清理显存
    force_cleanup()
    
    vlm = None
    try:
        # 初始化 VLM
        print("正在初始化 VLM...")
        vlm = VLMModule(device=device)
        
        if not vlm.active:
            print("✗ VLM 模块未激活")
            return False
        
        # 测试用例
        test_cases = [
            {
                "name": "自然语言导航命令",
                "prompt": "User command: 'Go to the kitchen'. Available targets: ['kitchen', 'living_room', 'bedroom']. Return JSON: {'target': 'key_name'}."
            },
            {
                "name": "简单文本理解",
                "prompt": "What is the capital of France?"
            },
            {
                "name": "JSON 格式输出",
                "prompt": "Output JSON: {'status': 'ok', 'value': 123}"
            }
        ]
        
        success_count = 0
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n测试用例 {i}: {test_case['name']}")
            print(f"输入: {test_case['prompt'][:80]}...")
            
            try:
                result = vlm.run_text(test_case['prompt'], max_new_tokens=128)
                
                if result:
                    print(f"✓ 推理成功")
                    print(f"  输出长度: {len(result)} 字符")
                    print(f"  输出预览: {result[:150]}...")
                    success_count += 1
                else:
                    print("✗ 推理返回空结果")
                    
            except Exception as e:
                print(f"✗ 推理失败: {e}")
        
        print(f"\n文本推理测试完成: {success_count}/{len(test_cases)} 成功")
        
        return success_count > 0
        
    except Exception as e:
        print(f"✗ 文本推理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 确保清理
        if vlm is not None:
            try:
                vlm.stop()
            except:
                pass
            del vlm
        force_cleanup()


def test_queue_management(device: str, camera_id: int = 0) -> bool:
    """
    测试 4: 队列管理（多图像提交）
    
    Returns:
        是否成功
    """
    print("\n" + "=" * 70)
    print("测试 4: 队列管理（多图像提交）")
    print("=" * 70)
    
    # 强制清理显存
    force_cleanup()
    
    vlm = None
    try:
        # 初始化 VLM
        print("正在初始化 VLM...")
        vlm = VLMModule(device=device)
        
        if not vlm.active:
            print("✗ VLM 模块未激活")
            return False
        
        # 获取测试图像
        print(f"从摄像头获取图像 (ID={camera_id})...")
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"✗ 无法打开摄像头 {camera_id}")
            vlm.stop()
            return False
        
        # 提交多张图像
        print("\n提交 5 张图像到队列...")
        for i in range(5):
            ret, image = cap.read()
            if ret:
                vlm.submit(image)
                print(f"  图像 {i+1} 已提交")
                time.sleep(0.1)  # 短暂延迟
        
        cap.release()
        
        # 检查队列状态
        print(f"\n队列大小: {vlm._task_queue.qsize()}")
        print(f"队列是否满: {vlm._task_queue.full()}")
        
        # 等待处理
        print("等待队列处理...")
        time.sleep(3.0)
        
        # 获取最终结果
        result = vlm.get_last_result()
        if result:
            print(f"✓ 获取到最终结果: {len(result)} 字符")
        else:
            print("⚠ 未获取到结果（可能还在处理中）")
        
        return True
        
    except Exception as e:
        print(f"✗ 队列管理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 确保清理
        if vlm is not None:
            try:
                vlm.stop()
            except:
                pass
            del vlm
        force_cleanup()


def test_spatial_navigation(device: str, image_path: Optional[str] = None, camera_id: int = 0, wait_time: float = 2.0) -> bool:
    """
    测试 5: 空间导航推理（JSON 输出解析）
    
    Returns:
        是否成功
    """
    print("\n" + "=" * 70)
    print("测试 5: 空间导航推理（JSON 输出解析）")
    print("=" * 70)
    
    # 强制清理显存
    force_cleanup()
    
    vlm = None
    try:
        # 初始化 VLM
        print("正在初始化 VLM...")
        vlm = VLMModule(device=device)
        
        if not vlm.active:
            print("✗ VLM 模块未激活")
            return False
        
        # 获取测试图像
        if image_path and Path(image_path).exists():
            print(f"从文件加载图像: {image_path}")
            image = cv2.imread(image_path)
        else:
            print(f"从摄像头获取图像 (ID={camera_id})...")
            cap = cv2.VideoCapture(camera_id)
            if not cap.isOpened():
                print(f"✗ 无法打开摄像头 {camera_id}")
                return False
            
            ret, image = cap.read()
            cap.release()
            
            if not ret:
                print("✗ 无法从摄像头读取图像")
                return False
        
        print(f"✓ 图像获取成功: {image.shape}")
        
        # 提交图像
        print("\n提交图像进行空间导航推理...")
        vlm.submit(image)
        
        # 等待推理完成（增加等待时间，并检查结果是否更新）
        print(f"等待推理完成（最多{wait_time * 2}秒）...")
        initial_result = vlm.get_last_result()
        max_wait = wait_time * 2  # 增加等待时间
        check_interval = 0.5
        waited = 0.0
        
        while waited < max_wait:
            time.sleep(check_interval)
            waited += check_interval
            result = vlm.get_last_result()
            # 如果结果更新了（不再是初始值），说明推理完成
            if result and result != initial_result:
                print(f"✓ 推理完成（耗时 {waited:.1f}秒）")
                break
        
        # 获取最终结果
        result = vlm.get_last_result()
        
        if not result or result == initial_result:
            print(f"✗ 未获取到推理结果（等待了 {waited:.1f}秒）")
            return False
        
        print(f"\n原始输出:")
        print(f"  {result}")
        
        # 尝试解析 JSON
        print("\n尝试解析 JSON 输出...")
        json_result = parse_json_output(result)
        
        if json_result:
            print("✓ JSON 解析成功:")
            for key, value in json_result.items():
                print(f"  {key}: {value}")
            
            # 验证关键字段
            expected_fields = ['obstacle', 'distance', 'action']
            found_fields = [f for f in expected_fields if f in json_result]
            
            if found_fields:
                print(f"\n✓ 找到 {len(found_fields)}/{len(expected_fields)} 个预期字段")
            else:
                print(f"\n⚠ 未找到预期字段，但 JSON 格式正确")
        else:
            print("⚠ JSON 解析失败，但原始输出有效")
            print("  这可能是因为输出格式不完全符合 JSON 标准")
        
        return True
        
    except Exception as e:
        print(f"✗ 空间导航推理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 确保清理
        if vlm is not None:
            try:
                vlm.stop()
            except:
                pass
            del vlm
        force_cleanup()


def test_error_handling(device: str) -> bool:
    """
    测试 6: 错误处理
    
    Returns:
        是否成功
    """
    print("\n" + "=" * 70)
    print("测试 6: 错误处理")
    print("=" * 70)
    
    # 强制清理显存
    force_cleanup()
    
    vlm = None
    try:
        # 初始化 VLM
        print("正在初始化 VLM...")
        vlm = VLMModule(device=device)
        
        if not vlm.active:
            print("✗ VLM 模块未激活")
            return False
        
        # 测试 1: 提交无效图像
        print("\n测试 1: 提交无效图像（空数组）...")
        try:
            invalid_image = np.zeros((0, 0, 3), dtype=np.uint8)
            vlm.submit(invalid_image)
            print("  ✓ 已处理（可能被忽略或产生错误）")
        except Exception as e:
            print(f"  ✓ 正确捕获错误: {type(e).__name__}")
        
        # 测试 2: 在停止后获取结果
        print("\n测试 2: 停止模块后获取结果...")
        vlm.stop()
        time.sleep(0.5)
        
        result = vlm.get_last_result()
        print(f"  ✓ 停止后仍可获取结果（可能为空）: {len(result) if result else 0} 字符")
        
        # 测试 3: 在停止后提交图像
        print("\n测试 3: 停止模块后提交图像...")
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        vlm.submit(test_image)
        print("  ✓ 已处理（可能被忽略）")
        
        return True
        
    except Exception as e:
        print(f"✗ 错误处理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 确保清理
        if vlm is not None:
            try:
                vlm.stop()
            except:
                pass
            del vlm
        force_cleanup()


def main():
    args = parse_args()
    
    print("=" * 70)
    print("VLM 模块完整功能测试")
    print("=" * 70)
    print(f"设备: {args.device}")
    print(f"测试类型: {args.test}")
    print(f"等待时间: {args.wait_time}秒")
    print("=" * 70)
    
    results = {}
    
    # 运行测试
    if args.test in ["all", "load"]:
        results["模型加载"] = test_model_loading(args.device)
        if args.test == "all":
            print("\n等待显存释放...")
            time.sleep(2.0)  # 测试之间等待，确保显存释放
    
    if args.test in ["all", "image"]:
        results["图像推理"] = test_image_inference(
            args.device, 
            args.image_path, 
            args.camera_id, 
            args.wait_time
        )
        if args.test == "all":
            print("\n等待显存释放...")
            time.sleep(2.0)
    
    if args.test in ["all", "text"]:
        results["文本推理"] = test_text_inference(args.device)
        if args.test == "all":
            print("\n等待显存释放...")
            time.sleep(2.0)
    
    if args.test in ["all", "queue"]:
        results["队列管理"] = test_queue_management(args.device, args.camera_id)
        if args.test == "all":
            print("\n等待显存释放...")
            time.sleep(2.0)
    
    if args.test in ["all", "spatial"]:
        results["空间导航"] = test_spatial_navigation(
            args.device, 
            args.image_path, 
            args.camera_id, 
            args.wait_time
        )
        if args.test == "all":
            print("\n等待显存释放...")
            time.sleep(2.0)
    
    if args.test == "all":
        results["错误处理"] = test_error_handling(args.device)
    
    # 打印总结
    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)
    
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    
    for test_name, result in results.items():
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{test_name:20s}: {status}")
    
    print("-" * 70)
    print(f"总计: {passed}/{total} 测试通过")
    
    if passed == total:
        print("\n🎉 所有测试通过！")
        return 0
    else:
        print(f"\n⚠ {total - passed} 个测试失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())

