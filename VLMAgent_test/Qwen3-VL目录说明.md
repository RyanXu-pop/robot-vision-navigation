# Qwen3-VL-main 目录说明

## 📋 目录性质

`Model/Qwen3-VL-main/` 是 **Qwen3-VL 的 GitHub 源代码仓库**，**不是模型权重文件**。

---

## 📁 目录内容

### 主要组成部分

1. **cookbooks/** - 示例代码和教程
   - `spatial_understanding.ipynb` - 空间理解示例
   - `computer_use.ipynb` - 计算机使用示例
   - `ocr.ipynb` - OCR 示例
   - `video_understanding.ipynb` - 视频理解示例
   - 等等...

2. **evaluation/** - 评估脚本
   - `MathVision/` - 数学视觉评估
   - `mmmu/` - 多模态理解评估
   - `ODinW-13/` - 目标检测评估
   - `RealWorldQA/` - 真实世界问答评估

3. **qwen-vl-finetune/** - 微调代码
   - 用于训练和微调 Qwen3-VL 模型
   - 包含数据处理器和训练脚本

4. **qwen-vl-utils/** - 工具库
   - `vision_process.py` - 视觉处理工具
   - 用于处理图像和视频输入

5. **web_demo_mm.py** - Web 演示脚本
   - 用于运行交互式 Web 界面

6. **README.md** - 项目说明文档

---

## ⚠️ 重要区别

### ❌ 这不是模型权重

这个目录**不包含**：
- `config.json` - 模型配置文件
- `model.safetensors` 或 `pytorch_model.bin` - 模型权重文件
- `tokenizer.json` - 分词器文件
- 其他模型权重相关文件

### ✅ 这是源代码和工具

这个目录**包含**：
- Python 示例代码
- 评估脚本
- 微调工具
- 工具库（qwen-vl-utils）

---

## 🔍 如何获取模型权重

### 方法 1：从 Hugging Face 下载（推荐）

```bash
# 使用 Hugging Face CLI
pip install huggingface_hub
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir Model/Qwen3-VL-8B-Instruct
```

### 方法 2：使用 Python 脚本

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3-VL-8B-Instruct",
    local_dir="Model/Qwen3-VL-8B-Instruct",
    local_dir_use_symlinks=False
)
```

### 方法 3：使用 Git LFS

```bash
git lfs install
git clone https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct Model/Qwen3-VL-8B-Instruct
```

---

## 📊 目录结构对比

### 源代码仓库（当前目录）

```
Qwen3-VL-main/
├── cookbooks/          # 示例代码
├── evaluation/         # 评估脚本
├── qwen-vl-finetune/   # 微调代码
├── qwen-vl-utils/      # 工具库
├── README.md           # 说明文档
└── web_demo_mm.py      # Web 演示
```

### 模型权重目录（需要下载）

```
Qwen3-VL-8B-Instruct/
├── config.json              # 模型配置
├── model.safetensors        # 模型权重（约 9GB）
├── tokenizer.json           # 分词器
├── tokenizer_config.json    # 分词器配置
├── generation_config.json   # 生成配置
└── ...                      # 其他模型文件
```

---

## 💡 当前代码的处理逻辑

代码中已经处理了这种情况：

```python
# 1. 优先检查 Model/Qwen3-VL-8B-Instruct/（模型权重目录）
model_local_path = Path("Model/Qwen3-VL-8B-Instruct")

# 2. 如果不存在，检查备用路径（源代码目录）
alt_path = Path("Model/Qwen3-VL-main/Qwen3-VL-main")
# 注意：这个路径不包含模型权重，会继续查找

# 3. 如果都不存在，使用 Hugging Face 自动下载
model_id = "Qwen/Qwen3-VL-8B-Instruct"
```

**当前情况**：
- `Model/Qwen3-VL-8B-Instruct/` 不存在（没有模型权重）
- `Model/Qwen3-VL-main/` 存在（但只是源代码）
- **结果**：代码会从 Hugging Face 自动下载模型权重

---

## 🎯 建议操作

### 选项 1：保留源代码目录（推荐）

源代码目录包含有用的工具和示例，可以保留：
- `qwen-vl-utils/` 工具库已经在使用
- 示例代码可以作为参考

### 选项 2：下载模型权重到正确位置

```bash
# 下载模型权重到 Model/Qwen3-VL-8B-Instruct/
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct \
    --local-dir nav_project/Model/Qwen3-VL-8B-Instruct
```

### 选项 3：让代码自动处理

代码会自动从 Hugging Face 下载模型权重（首次运行时会下载）。

---

## 📝 总结

| 项目 | Qwen3-VL-main | Qwen3-VL-8B-Instruct |
|------|---------------|---------------------|
| **类型** | 源代码仓库 | 模型权重 |
| **大小** | ~100MB | ~9GB |
| **用途** | 示例代码、工具 | 模型推理 |
| **是否必需** | 可选（工具库有用） | 必需（用于推理） |
| **来源** | GitHub | Hugging Face |

**当前状态**：
- ✅ 有源代码仓库（包含工具库）
- ❌ 没有模型权重（需要下载）
- ✅ 代码会自动从 Hugging Face 下载模型权重

---

**最后更新**：2024年12月

