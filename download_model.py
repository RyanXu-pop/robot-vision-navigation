#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
下载 Qwen3-VL-8B-Instruct 模型权重

使用方法:
    python download_model.py
"""

import os
import sys
from pathlib import Path

def main():
    print("=" * 70)
    print("Qwen3-VL-8B-Instruct 模型下载脚本")
    print("=" * 70)
    
    # 检查是否安装了 huggingface_hub
    try:
        from huggingface_hub import snapshot_download
        print("✓ huggingface_hub 已安装")
    except ImportError:
        print("✗ 未安装 huggingface_hub")
        print("正在安装 huggingface_hub...")
        os.system(f"{sys.executable} -m pip install huggingface_hub")
        try:
            from huggingface_hub import snapshot_download
            print("✓ huggingface_hub 安装成功")
        except ImportError:
            print("✗ 安装失败，请手动安装: pip install huggingface_hub")
            return
    
    # 确定模型保存路径
    script_dir = Path(__file__).parent
    model_dir = script_dir / "Model" / "Qwen3-VL-8B-Instruct"
    
    print(f"\n模型保存路径: {model_dir}")
    print(f"模型 ID: Qwen/Qwen3-VL-8B-Instruct")
    print(f"预计大小: ~9GB")
    print("\n开始下载...")
    print("-" * 70)
    
    try:
        # 下载模型
        # 注意：新版本的 huggingface_hub 已移除 local_dir_use_symlinks 和 resume_download 参数
        # 下载会自动支持断点续传
        snapshot_download(
            repo_id="Qwen/Qwen3-VL-8B-Instruct",
            local_dir=str(model_dir),
        )
        
        print("\n" + "=" * 70)
        print("✓ 模型下载完成！")
        print(f"模型位置: {model_dir}")
        print("=" * 70)
        
        # 检查关键文件
        required_files = [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
        
        print("\n检查关键文件...")
        all_ok = True
        for file in required_files:
            file_path = model_dir / file
            if file_path.exists():
                print(f"  ✓ {file}")
            else:
                print(f"  ✗ {file} (缺失)")
                all_ok = False
        
        # 检查模型权重文件
        weight_files = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("*.bin"))
        if weight_files:
            print(f"\n✓ 找到模型权重文件: {len(weight_files)} 个")
            for f in weight_files[:3]:  # 只显示前3个
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"  - {f.name} ({size_mb:.1f} MB)")
            if len(weight_files) > 3:
                print(f"  ... 还有 {len(weight_files) - 3} 个文件")
        else:
            print("\n✗ 未找到模型权重文件")
            all_ok = False
        
        if all_ok:
            print("\n✓ 所有文件检查通过，模型可以正常使用！")
        else:
            print("\n⚠ 部分文件缺失，可能需要重新下载")
        
    except KeyboardInterrupt:
        print("\n\n用户中断下载")
        print("下载进度已保存，可以重新运行脚本继续下载")
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        import traceback
        traceback.print_exc()
        print("\n提示:")
        print("1. 检查网络连接")
        print("2. 如果在中国大陆，可能需要使用镜像或代理")
        print("3. 确保有足够的磁盘空间（至少 10GB）")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

