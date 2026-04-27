# Qwen3-TTS 测试结果

**测试日期**: 2026-04-27  
**GPU**: NVIDIA H20 (GPU0, 97GB)  
**Python**: 3.10.5  

## 环境

| 组件 | 版本 |
|------|------|
| PyTorch | 2.10.0+cu128 |
| transformers | 4.57.3 |
| flash-attn | 未安装（与 torch 2.10 不兼容，已卸载） |
| vllm | 0.19.1 |
| vllm-omni | 0.19.0rc2（源码安装自 /tmp/vllm-omni） |

**注意事项**：
- torch 原计划安装 2.5.1+cu124，但 vllm 0.19.1 依赖将其升级到 2.10.0+cu128
- flash-attn 2.8.3 与 torch 2.10 的 C++ ABI 不兼容（`undefined symbol`），已卸载
- vllm-omni Stage 0 (Talker) 需要 Python.h 头文件做 Triton JIT 编译，已从 conda env-3.10 复制到 `/usr/include/python3.10/`

## 功能测试结果

### 语音克隆（Base 1.7B）

| 测试 | 模式 | 耗时(s) | 输出文件 | 音频时长(s) | 状态 |
|------|------|---------|----------|------------|------|
| 中文单条 | ICL | 24.14 | icl_cn_single_0.wav | 6.5 | ✅ |
| 英文单条 | ICL | 6.87 | icl_en_single_0.wav | 5.8 | ✅ |
| 中英批量 | ICL | 8.25 | icl_batch_0/1.wav | 6.7/5.2 | ✅ |
| 中文单条 | xvec_only | 7.86 | xvec_cn_single_0.wav | 6.7 | ✅ |

### 自定义音色（CustomVoice 1.7B）

| 测试 | 耗时(s) | 输出文件 | 音频时长(s) | 状态 |
|------|---------|----------|------------|------|
| 中文+愤怒指令 (Vivian) | 6.07 | cn_with_instruct_0.wav | 4.5 | ✅ |
| 英文+开心指令 (Ryan) | 2.69 | en_with_instruct_0.wav | 2.2 | ✅ |
| 中文无指令 (Vivian) | 3.09 | cn_no_instruct_0.wav | 2.6 | ✅ |
| 中英混合批量 | 6.39 | batch_0/1.wav | 5.0/2.4 | ✅ |

### 音色设计（VoiceDesign 1.7B）

| 测试 | 耗时(s) | 输出文件 | 音频时长(s) | 状态 |
|------|---------|----------|------------|------|
| 中文萝莉音色 | 6.52 | cn_loli_0.wav | 4.9 | ✅ |
| 中文成熟男声 | 5.23 | cn_mature_male_0.wav | 4.5 | ✅ |
| 英文惊慌语气 | 8.29 | en_panic_0.wav | 7.0 | ✅ |
| 中英混合批量 | 6.97 | batch_0/1.wav | 5.4/4.2 | ✅ |

### Tokenizer 编解码（Tokenizer-12Hz）

| 测试 | 输出文件 | 音频时长(s) | 状态 |
|------|----------|------------|------|
| 单条编码→解码 | decoded_single.wav | 10.6 | ✅ |
| 批量编码→解码 | decoded_batch_0/1.wav | 10.6/27.7 | ✅ |
| dict 格式解码 | decoded_dict.wav | 10.6 | ✅ |
| numpy list[dict] 解码 | decoded_numpy_0/1.wav | 10.6/27.7 | ✅ |

### vllm-omni 离线推理（Base 1.7B）

| 测试 | 模型加载(s) | 推理耗时(s) | 输出文件 | 音频时长(s) | 状态 |
|------|------------|------------|----------|------------|------|
| Base ICL 英文单条 | 175.95 | 11.26 | vllm_base_single.wav | 21.6 | ✅ |

## 问题记录

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| flash-attn ImportError | torch 升级到 2.10 后 ABI 不兼容 | 卸载 flash-attn，使用 PyTorch 原生 attention |
| vllm-omni Stage 0 崩溃 | 缺少 Python.h 头文件，Triton JIT 编译失败 | 从 conda env-3.10 复制头文件到 /usr/include/python3.10/ |
| StrEnum 兼容性 | Python 3.10 无 enum.StrEnum | vllm-omni 源码已修复，从 aenum 导入 |
| vllm-omni 模型加载慢 | 首次运行需捕获 CUDA Graph（175s） | 正常现象，后续运行应更快 |

## 输出文件

所有生成音频在 `output/` 目录：
- `output/base/` — 5 个文件，语音克隆（ICL + xvec_only）
- `output/custom_voice/` — 5 个文件，自定义音色（带/不带情感指令）
- `output/voice_design/` — 5 个文件，音色设计（萝莉/成熟男/惊慌）
- `output/tokenizer/` — 6 个文件，编解码（单条/批量/dict/numpy）
- `output/vllm/` — 1 个文件，vllm-omni 离线推理

**总计**: 22 个 .wav 文件，全部有效（时长 > 1s）
