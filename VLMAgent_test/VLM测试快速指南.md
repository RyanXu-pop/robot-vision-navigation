# VLM 测试快速使用指南

## 🚀 快速开始

### 1. 基本运行（推荐）

运行所有测试：

```bash
cd nav_project/VLMAgent_test
python test_vlm_module.py
```

这会运行所有 6 个测试：
- ✅ 模型加载
- ✅ 图像推理
- ✅ 文本推理
- ✅ 队列管理
- ✅ 空间导航推理
- ✅ 错误处理

---

## 📋 常用命令

### 运行所有测试

```bash
python test_vlm_module.py
```

### 运行特定测试

```bash
# 仅测试图像推理
python test_vlm_module.py --test image

# 仅测试文本推理
python test_vlm_module.py --test text

# 仅测试空间导航
python test_vlm_module.py --test spatial

# 仅测试队列管理
python test_vlm_module.py --test queue
```

### 使用 CPU 模式（如果没有 GPU）

```bash
python test_vlm_module.py --device cpu
```

### 使用自定义图像文件

```bash
python test_vlm_module.py --image-path path/to/your/image.jpg
```

### 增加等待时间（如果推理较慢）

```bash
python test_vlm_module.py --wait-time 5.0
```

---

## 🎯 使用场景

### 场景 1：首次测试（验证模型是否正常工作）

```bash
# 运行完整测试套件
python test_vlm_module.py --test all
```

**预期输出**：
```
测试总结
======================================================================
模型加载            : ✓ 通过
图像推理            : ✓ 通过
文本推理            : ✓ 通过
队列管理            : ✓ 通过
空间导航            : ✓ 通过
错误处理            : ✓ 通过
----------------------------------------------------------------------
总计: 6/6 测试通过

🎉 所有测试通过！
```

### 场景 2：快速验证图像推理

```bash
# 仅测试图像推理，使用摄像头
python test_vlm_module.py --test image --wait-time 3.0
```

**预期输出**：
```
测试 2: 图像推理（异步提交和结果获取）
======================================================================
✓ 图像获取成功: (480, 640, 3)
✓ 图像已提交
✓ 获取到推理结果:
  结果长度: 156 字符
  结果预览: {"obstacle": "chair", "distance": "near", "action": "stop"}...
```

### 场景 3：测试文本命令解析

```bash
# 仅测试文本推理
python test_vlm_module.py --test text
```

**预期输出**：
```
测试 3: 文本推理功能
======================================================================
测试用例 1: 自然语言导航命令
✓ 推理成功
  输出: {"target": "kitchen"}
```

### 场景 4：测试空间导航（最重要）

```bash
# 测试空间导航推理
python test_vlm_module.py --test spatial --wait-time 3.0
```

**预期输出**：
```
测试 5: 空间导航推理（JSON 输出解析）
======================================================================
✓ JSON 解析成功:
  obstacle: chair
  distance: near
  action: stop

✓ 找到 3/3 个预期字段
```

---

## ⚙️ 参数说明

### 完整参数列表

```bash
python test_vlm_module.py \
    --device cuda \              # 设备：cuda 或 cpu
    --camera-id 0 \              # 摄像头 ID（默认 0）
    --test all \                 # 测试类型：all/image/text/queue/spatial
    --image-path None \          # 图像路径（可选）
    --wait-time 2.0              # 等待时间（秒）
```

### 参数详解

| 参数 | 可选值 | 默认值 | 说明 |
|------|--------|--------|------|
| `--device` | `cuda`, `cpu` | `cuda` | 计算设备 |
| `--camera-id` | 数字 | `0` | 摄像头设备 ID |
| `--test` | `all`, `image`, `text`, `queue`, `spatial` | `all` | 测试类型 |
| `--image-path` | 文件路径 | `None` | 测试图像路径（可选） |
| `--wait-time` | 数字（秒） | `2.0` | 等待推理完成的时间 |

---

## 🔍 测试输出解读

### 成功示例

```
======================================================================
VLM 模块完整功能测试
======================================================================
设备: cuda
测试类型: all
等待时间: 2.0秒
======================================================================

测试 1: 模型加载和初始化
======================================================================
✓ VLM 模块初始化成功
  设备: cuda:0
  模型状态: 激活

测试 2: 图像推理（异步提交和结果获取）
======================================================================
✓ 图像获取成功: (480, 640, 3)
✓ 图像已提交
✓ 获取到推理结果:
  结果长度: 156 字符
  结果预览: {"obstacle": "chair", "distance": "near", "action": "stop"}...

测试总结
======================================================================
模型加载            : ✓ 通过
图像推理            : ✓ 通过
文本推理            : ✓ 通过
队列管理            : ✓ 通过
空间导航            : ✓ 通过
错误处理            : ✓ 通过
----------------------------------------------------------------------
总计: 6/6 测试通过

🎉 所有测试通过！
```

### 失败示例

如果某个测试失败，会显示：

```
测试 2: 图像推理（异步提交和结果获取）
======================================================================
✗ 未获取到推理结果

测试总结
======================================================================
模型加载            : ✓ 通过
图像推理            : ✗ 失败
...
----------------------------------------------------------------------
总计: 5/6 测试通过

⚠ 1 个测试失败
```

---

## 💡 常见问题解决

### 问题 1：模型加载失败

**错误信息**：
```
✗ VLM 模块未激活
```

**解决方案**：
1. 检查模型文件是否存在：
   ```bash
   ls Model/Qwen3-VL-8B-Instruct/
   ```

2. 检查显存是否足够（至少 12GB）

3. 使用 CPU 模式：
   ```bash
   python test_vlm_module.py --device cpu
   ```

### 问题 2：推理超时

**错误信息**：
```
✗ 未获取到推理结果
```

**解决方案**：
增加等待时间：
```bash
python test_vlm_module.py --wait-time 5.0
```

### 问题 3：摄像头无法打开

**错误信息**：
```
✗ 无法打开摄像头 0
```

**解决方案**：
1. 使用不同的摄像头 ID：
   ```bash
   python test_vlm_module.py --camera-id 1
   ```

2. 使用图像文件：
   ```bash
   python test_vlm_module.py --image-path path/to/image.jpg
   ```

### 问题 4：显存不足

**错误信息**：
```
CUDA out of memory
```

**解决方案**：
1. 使用 CPU 模式（较慢）：
   ```bash
   python test_vlm_module.py --device cpu
   ```

2. 关闭其他占用显存的程序

3. 使用 4-bit 量化（需要修改代码）

---

## 📊 测试流程示例

### 完整测试流程

```bash
# 步骤 1: 验证模型加载
python test_vlm_module.py --test load

# 步骤 2: 测试图像推理
python test_vlm_module.py --test image --wait-time 3.0

# 步骤 3: 测试文本推理
python test_vlm_module.py --test text

# 步骤 4: 测试空间导航（最重要）
python test_vlm_module.py --test spatial --wait-time 3.0

# 步骤 5: 运行所有测试
python test_vlm_module.py --test all
```

---

## 🎯 推荐测试顺序

### 首次使用

1. **快速验证**（1分钟）：
   ```bash
   python test_vlm_module.py --test image --wait-time 3.0
   ```

2. **完整测试**（5-10分钟）：
   ```bash
   python test_vlm_module.py --test all
   ```

3. **重点测试空间导航**（2-3分钟）：
   ```bash
   python test_vlm_module.py --test spatial --wait-time 3.0
   ```

---

## 📝 输出文件

测试脚本会在控制台输出详细结果，包括：
- ✅ 每个测试的通过/失败状态
- ✅ 推理结果的预览
- ✅ JSON 解析结果
- ✅ 最终测试总结

---

## 🔗 相关文档

- **详细说明**：`测试说明_vlm_module.md`
- **测试文档索引**：`测试文档索引.md`
- **未测试模块清单**：`未测试模块清单.md`

---

## 💻 实际使用示例

### 示例 1：快速测试

```bash
# 进入测试目录
cd nav_project/VLMAgent_test

# 运行测试
python test_vlm_module.py
```

### 示例 2：使用图像文件

```bash
# 使用本地图像文件测试
python test_vlm_module.py \
    --test spatial \
    --image-path ../test_images/scene.jpg \
    --wait-time 3.0
```

### 示例 3：CPU 模式测试

```bash
# 如果没有 GPU，使用 CPU 模式
python test_vlm_module.py --device cpu --wait-time 5.0
```

---

**提示**：首次运行可能需要较长时间加载模型（10-30秒），后续运行会更快。

