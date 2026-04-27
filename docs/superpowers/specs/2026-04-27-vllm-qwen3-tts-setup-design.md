# Qwen3-TTS vLLM 环境配置与功能测试设计文档

**日期**: 2026-04-27  
**项目**: Qwen3-TTS  
**目标**: 配置 uv 虚拟环境，安装 vllm-omni，测试所有模型的推理功能

---

## 背景

项目 `/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS` 是 Qwen3-TTS 的官方实现，包含 6 个本地模型：

| 模型 | 路径 | 大小 | 功能 |
|------|------|------|------|
| Qwen3-TTS-12Hz-1.7B-Base | `.../models/Qwen3-TTS-12Hz-1.7B-Base` | 4.3GB | 语音克隆 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `.../models/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 4.3GB | 预设音色 |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `.../models/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 4.3GB | 音色设计 |
| Qwen3-TTS-12Hz-0.6B-Base | `.../models/Qwen3-TTS-12Hz-0.6B-Base` | 2.4GB | 轻量级克隆 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | `.../models/Qwen3-TTS-12Hz-0.6B-CustomVoice` | 2.4GB | 轻量级音色 |
| Qwen3-TTS-Tokenizer-12Hz | `.../models/Qwen3-TTS-Tokenizer-12Hz` | 651MB | Speech tokenizer |

**GPU 资源**: GPU0 空闲，NVIDIA H20，97GB 显存  
**工具**: `uv 0.11.7` 已安装

---

## 目标

1. 用 `uv` 配置隔离 Python 环境（Python 3.10）
2. 安装 `qwen_tts` 原生依赖（transformers + torch）
3. 从源码安装 `vllm-omni`（Qwen3-TTS day-0 支持）
4. 下载参考音频到 `examples/audio/`
5. 测试 4 类功能：语音克隆、自定义音色、音色设计、Tokenizer
6. vllm-omni 离线推理专项测试

---

## 环境架构

```
Qwen3-TTS/
├── .venv/                    # uv 虚拟环境 (Python 3.10)
├── examples/
│   ├── audio/                # 下载的参考音频 (clone_1.wav, clone_2.wav)
│   ├── run_base.py           # 语音克隆测试（原生 qwen_tts）
│   ├── run_custom_voice.py   # 自定义音色测试
│   ├── run_voice_design.py   # 音色设计测试
│   ├── run_tokenizer.py      # Tokenizer 编解码测试
│   └── run_vllm_base.py      # vllm-omni 离线推理测试
├── output/                   # 所有生成的 .wav 文件
└── docs/
    └── test-results.md       # 测试结果记录
```

---

## 安装步骤

### Step 1: 创建 uv 虚拟环境

```bash
uv venv .venv --python 3.10
source .venv/bin/activate
```

### Step 2: 安装 PyTorch（CUDA 12.4，适配 H20）

```bash
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Step 3: 安装 qwen_tts 本包及依赖

```bash
uv pip install -e ".[dev]"
# 或者
uv pip install -e .
```

注意：`pyproject.toml` 中 `transformers==4.57.3`，安装时需保持此版本。

### Step 4: 安装 flash_attention_2（可选，加速推理）

```bash
uv pip install flash-attn --no-build-isolation
```

### Step 5: 从源码安装 vllm-omni

```bash
git clone https://github.com/vllm-project/vllm-omni.git /tmp/vllm-omni
cd /tmp/vllm-omni
uv pip install -e . --no-build-isolation
```

> **注意**: vllm-omni 可能要求不同版本的 transformers，需在安装后确认兼容性。若冲突严重，考虑为 vllm-omni 创建独立环境。

---

## 测试脚本设计

所有脚本统一设置：
- `CUDA_VISIBLE_DEVICES=0`
- 模型路径使用绝对路径（`/apdcephfs_gy6/...`）
- 输出写入 `output/` 目录
- 打印推理时间

### 1. `examples/run_base.py` — 语音克隆

测试内容：
- ICL 模式（完整音频+文本克隆）
- xvec_only 模式（仅声纹向量）
- 单条和批量推理
- 中英文双语

参考音频：`examples/audio/clone_1.wav`（中文）、`clone_2.wav`（英文）

### 2. `examples/run_custom_voice.py` — 自定义音色

测试内容：
- 9 种预设音色验证（从文档中取全部支持的 speaker 名称）
- 带/不带情感指令两种模式
- 批量推理

### 3. `examples/run_voice_design.py` — 音色设计

测试内容：
- 中文指令音色设计
- 英文指令音色设计
- 批量推理

### 4. `examples/run_tokenizer.py` — Tokenizer

测试内容：
- 音频编码 → token ids
- token ids 解码 → 音频
- 验证重建音频质量

### 5. `examples/run_vllm_base.py` — vLLM 离线推理

测试内容：
- 使用 `vllm-omni` 的 `LLM` API 加载 Base 模型
- 语音克隆单条推理
- 对比 qwen_tts 原生推理的速度差异

---

## 测试结果文档

每次测试运行后，将结果记录在 `docs/test-results.md`：

```markdown
# 测试结果

## 环境信息
- Python: 3.10.x
- PyTorch: x.x.x
- vllm-omni: commit hash
- GPU: H20 (GPU0)

## 功能测试结果
| 测试 | 模型 | 耗时 | 状态 | 备注 |
|------|------|------|------|------|
| 语音克隆 ICL | 1.7B-Base | Xs | ✅ | |
...
```

---

## 成功标准

- [ ] `uv venv` 环境创建成功，Python 3.10
- [ ] `torch.cuda.is_available()` 返回 True
- [ ] 4 类功能脚本均输出有效 .wav 文件
- [ ] vllm-omni 安装成功并能加载 Base 模型
- [ ] 测试结果文档完整记录在 `docs/test-results.md`
