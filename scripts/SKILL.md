---
name: qwen3-tts-server
description: 管理 Qwen3-TTS vllm-omni 推理服务的启动、停止和 API 调用。使用场景：启动/停止 TTS server、调用语音合成 API、查看服务状态、切换模型。
---

# Qwen3-TTS Server 脚本

## 概述

基于 vllm-omni 的 Qwen3-TTS 推理服务管理脚本，支持 5 个模型变体的一键部署，提供 OpenAI 兼容 API。

## 环境

- Python: 3.10 (.venv)
- vllm: 0.19.1
- vllm-omni: 0.1.dev229
- torch: 2.10.0+cu128
- GPU: NVIDIA H20

## 可用模型

| 模型 | 脚本 | 默认端口 | 说明 |
|------|------|----------|------|
| 1.7B-Base | `start_base.sh` | 8092 | 语音克隆（参考音频+文本） |
| 1.7B-CustomVoice | `start_custom_voice.sh` | 8092 | 9 种预设音色 + 情感指令 |
| 1.7B-VoiceDesign | `start_voice_design.sh` | 8093 | 自然语言描述生成新音色 |
| 0.6B-Base | `start_base_06b.sh` | 8094 | 轻量版语音克隆 |
| 0.6B-CustomVoice | `start_custom_voice_06b.sh` | 8095 | 轻量版预设音色 |

## 启动服务

```bash
# 基本用法
./scripts/start_custom_voice.sh

# 指定端口和 GPU
./scripts/start_base.sh 8092 0

# 全部参数: [端口] [GPU] [TP]
./scripts/start_voice_design.sh 8093 1 2

# 环境变量控制精度和显存
DTYPE=float16 ./scripts/start_base.sh
GPU_MEM=0.5 ./scripts/start_custom_voice.sh 8092 0
```

**参数说明：**
- `$1` - 端口号（默认见上表）
- `$2` - GPU 编号（默认 0）
- `$3` - tensor-parallel-size（默认 1）
- `DTYPE` - 精度，支持 bfloat16/float16（默认 bfloat16）
- `GPU_MEM` - gpu_memory_utilization，0.0-1.0（默认 0.9）

**启动后输出：**
- 脚本使用 `exec` 前台运行，所有日志输出到 stdout/stderr
- 外部调用方自行重定向日志，例如：`./scripts/start_custom_voice.sh > /tmp/cv.log 2>&1 &`

## 停止服务

```bash
# 停止所有 vllm-omni 服务
./scripts/stop_server.sh

# 按端口停止
./scripts/stop_server.sh 8092

# 按模型关键字停止
./scripts/stop_server.sh CustomVoice
./scripts/stop_server.sh Base
```

## API 接口

服务启动后提供 OpenAI 兼容的 TTS API。

### 端点

- `GET /v1/models` - 查看已加载模型
- `POST /v1/audio/speech` - 语音合成

### CustomVoice 请求示例

```bash
curl -X POST http://localhost:8092/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "input": "今天天气不错，我们出去走走吧。",
    "voice": "Vivian",
    "response_format": "wav",
    "extra_body": {
      "language": "Chinese",
      "instruct": "用温柔的语气说"
    }
  }' -o output.wav
```

**CustomVoice 可用 voice：** aiden, dylan, eric, ono_anna, ryan, serena, sohee, uncle_fu, vivian

### VoiceDesign 请求示例

```bash
curl -X POST http://localhost:8093/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    "input": "哥哥，你回来啦！",
    "voice": "default",
    "response_format": "wav",
    "extra_body": {
      "language": "Chinese",
      "instruct": "体现撒娇稚嫩的萝莉女声，音调偏高"
    }
  }' -o output.wav
```

### Base (语音克隆) 请求示例

```python
import requests, base64

with open("ref_audio.wav", "rb") as f:
    ref_b64 = base64.b64encode(f.read()).decode()

resp = requests.post("http://localhost:8092/v1/audio/speech", json={
    "model": "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-Base",
    "input": "要合成的文本内容",
    "voice": "default",
    "response_format": "wav",
    "extra_body": {
        "language": "Chinese",
        "ref_audio": f"data:audio/wav;base64,{ref_b64}",
        "ref_text": "参考音频对应的文本",
    }
})
with open("output.wav", "wb") as f:
    f.write(resp.content)
```

### 响应格式

- 成功：返回 WAV 音频二进制数据（Content-Type: audio/wav）
- 失败：返回 JSON 错误信息

## 查看状态

```bash
# 检查服务是否在运行
curl -s http://localhost:8092/v1/models | python3 -m json.tool

# 查看 GPU 占用
nvidia-smi
```

## 离线推理（不启动 server）

```bash
# Base 模型离线推理
CUDA_VISIBLE_DEVICES=0 .venv/bin/python examples/run_vllm_base.py

# CustomVoice 离线推理
CUDA_VISIBLE_DEVICES=0 .venv/bin/python examples/run_custom_voice.py

# VoiceDesign 离线推理
CUDA_VISIBLE_DEVICES=0 .venv/bin/python examples/run_voice_design.py
```

## 注意事项

- 每个 1.7B 模型启动需约 5-9 分钟，占用约 4GB 显存
- 同一 GPU 上不要同时启动多个模型（显存不足会 OOM）
- 启动时有 `mismatched versions` 警告属正常现象，不影响功能
- 模型路径：`/apdcephfs_gy6/share_303407316/kevintutu/models/`
