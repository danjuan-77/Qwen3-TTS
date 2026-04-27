# Qwen3-TTS vLLM Server 部署与 API 使用指南

## 概述

使用 vllm-omni 部署 Qwen3-TTS，提供 OpenAI 兼容的 HTTP API。支持 3 种 TTS 模型：

| 模型 | task_type | 功能 | 说明 |
|------|-----------|------|------|
| Qwen3-TTS-12Hz-1.7B-Base | `Base` | 语音克隆 | 提供参考音频+文本，克隆音色 |
| Qwen3-TTS-12Hz-1.7B-CustomVoice | `CustomVoice` | 预设音色 | 使用内置音色（Vivian、Ryan 等）+ 情感指令 |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | `VoiceDesign` | 音色设计 | 用自然语言描述想要的音色 |

**注意**：每个 server 实例只能加载一个模型，需要切换模型时需重启 server。

---

## 1. 部署

### 启动命令

```bash
# 通用格式
CUDA_VISIBLE_DEVICES=0 vllm-omni serve <模型路径> \
    --omni \
    --port <端口> \
    --task-type <Base|CustomVoice|VoiceDesign> \
    --dtype bfloat16 \
    --tensor-parallel-size 1
```

### 示例

```bash
# Base 模型（语音克隆）
CUDA_VISIBLE_DEVICES=0 vllm-omni serve /path/to/Qwen3-TTS-12Hz-1.7B-Base \
    --omni --port 8092 --task-type Base --dtype bfloat16 --tensor-parallel-size 1

# CustomVoice 模型（预设音色）
CUDA_VISIBLE_DEVICES=0 vllm-omni serve /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --omni --port 8092 --task-type CustomVoice --dtype bfloat16 --tensor-parallel-size 1

# VoiceDesign 模型（音色设计）
CUDA_VISIBLE_DEVICES=0 vllm-omni serve /path/to/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
    --omni --port 8092 --task-type VoiceDesign --dtype bfloat16 --tensor-parallel-size 1
```

### 快捷启动脚本

```bash
bash examples/start_server.sh Base 8092          # 语音克隆
bash examples/start_server.sh CustomVoice 8092    # 预设音色
bash examples/start_server.sh VoiceDesign 8092    # 音色设计
```

### 启动参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--omni` | 启用 vLLM-Omni 多阶段模式（**必需**） | - |
| `--port` | HTTP 端口 | 8000 |
| `--task-type` | TTS 任务类型 | 自动推断 |
| `--dtype` | 模型精度 | auto |
| `--tensor-parallel-size` | GPU 并行数 | 1 |
| `--stage-init-timeout` | Stage 初始化超时（秒） | 300 |
| `--init-timeout` | 全局初始化超时（秒） | 600 |

启动耗时约 3-5 分钟（含 CUDA Graph 捕获），日志中出现 `Uvicorn running` 表示就绪。

---

## 2. API 端点

### 2.1 `POST /v1/audio/speech` — 语音合成

最核心的接口，将文本转为语音。

#### 请求参数

| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `input` | string | ✅ | 要合成的文本 |
| `model` | string | 否 | 模型标识（server 只有一个模型时可省略） |
| `task_type` | string | 否 | `CustomVoice` / `VoiceDesign` / `Base`，默认 `CustomVoice` |
| `language` | string | 否 | `Chinese` / `English` / `Auto` |
| `voice` | string | 否 | 音色名称（CustomVoice 用，如 `Vivian`、`Ryan`） |
| `instructions` | string | 否 | 情感/风格指令（CustomVoice 和 VoiceDesign 用） |
| `ref_audio` | string | 否 | 参考音频（Base 用，支持 URL / base64 / file URI） |
| `ref_text` | string | 否 | 参考音频的文本转写（Base ICL 模式必需） |
| `x_vector_only_mode` | bool | 否 | 仅用声纹向量（Base 用，默认 false） |
| `response_format` | string | 否 | `wav` / `pcm` / `flac` / `mp3`，默认 `wav` |
| `stream` | bool | 否 | 流式返回音频（需 `response_format=pcm` 或 `wav`） |
| `max_new_tokens` | int | 否 | 最大生成 token 数 |
| `speed` | float | 否 | 语速（0.25-4.0，默认 1.0） |
| `speaker_embedding` | list[float] | 否 | 预计算的说话人向量（替代 ref_audio） |

#### CustomVoice 示例

```bash
curl -X POST http://localhost:8092/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "今天天气不错，我们出去走走吧。",
    "voice": "Vivian",
    "language": "Chinese",
    "instructions": "用开心的语气说",
    "response_format": "wav"
  }' \
  --output output.wav
```

#### VoiceDesign 示例

```bash
curl -X POST http://localhost:8092/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "哥哥，你回来啦！",
    "task_type": "VoiceDesign",
    "language": "Chinese",
    "instructions": "撒娇稚嫩的萝莉女声，音调偏高，黏人卖萌。",
    "response_format": "wav"
  }' \
  --output output.wav
```

#### Base 语音克隆示例

```bash
# ref_audio 使用 base64 编码
REF_AUDIO=$(base64 -w0 reference.wav)

curl -X POST http://localhost:8092/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d "{
    \"input\": \"Good morning, how are you?\",
    \"task_type\": \"Base\",
    \"language\": \"English\",
    \"ref_audio\": \"data:audio/wav;base64,${REF_AUDIO}\",
    \"ref_text\": \"This is the transcript of the reference audio.\",
    \"response_format\": \"wav\"
  }" \
  --output output.wav
```

#### Python 客户端

```python
import requests, base64

SERVER = "http://localhost:8092"

# CustomVoice
resp = requests.post(f"{SERVER}/v1/audio/speech", json={
    "input": "今天天气不错。",
    "voice": "Vivian",
    "language": "Chinese",
    "instructions": "用开心的语气",
})
with open("output.wav", "wb") as f:
    f.write(resp.content)

# Base 语音克隆
with open("reference.wav", "rb") as f:
    ref_b64 = base64.b64encode(f.read()).decode()

resp = requests.post(f"{SERVER}/v1/audio/speech", json={
    "input": "Hello world.",
    "task_type": "Base",
    "language": "English",
    "ref_audio": f"data:audio/wav;base64,{ref_b64}",
    "ref_text": "Transcript of reference audio.",
})
with open("clone.wav", "wb") as f:
    f.write(resp.content)

# 流式（返回 chunked audio）
resp = requests.post(f"{SERVER}/v1/audio/speech", json={
    "input": "这是一段流式语音。",
    "voice": "Vivian",
    "language": "Chinese",
    "stream": True,
    "response_format": "pcm",
}, stream=True)
with open("stream.pcm", "wb") as f:
    for chunk in resp.iter_content(chunk_size=4096):
        f.write(chunk)
```

---

### 2.2 `POST /v1/audio/speech/batch` — 批量合成

一次请求合成多条语音。

#### 请求格式

```json
{
  "voice": "Vivian",
  "language": "Chinese",
  "response_format": "wav",
  "items": [
    {"input": "第一句话。"},
    {"input": "第二句话。", "voice": "Ryan", "language": "English"},
    {"input": "第三句话。", "instructions": "用愤怒的语气"}
  ]
}
```

`items` 中每条可单独覆盖顶层的默认参数。

#### 响应格式

```json
{
  "id": "batch-xxx",
  "total": 3,
  "succeeded": 3,
  "failed": 0,
  "results": [
    {"index": 0, "status": "success", "audio_data": "<base64>", "media_type": "audio/wav"},
    {"index": 1, "status": "success", "audio_data": "<base64>", "media_type": "audio/wav"},
    {"index": 2, "status": "success", "audio_data": "<base64>", "media_type": "audio/wav"}
  ]
}
```

---

### 2.3 `GET /v1/audio/voices` — 查看可用音色

返回当前模型支持的音色列表（仅 CustomVoice 模型有内置音色）。

```bash
curl http://localhost:8092/v1/audio/voices
```

响应：

```json
{
  "voices": ["aiden", "chloe", "emma", "ryan", "sophia", "vivian", ...],
  "uploaded_voices": []
}
```

---

### 2.4 `POST /v1/audio/voices` — 上传自定义音色

上传参考音频注册为可复用的音色（仅 Base 模型）。

```bash
curl -X POST http://localhost:8092/v1/audio/voices \
  -F "audio_sample=@my_voice.wav" \
  -F "name=my_custom_voice" \
  -F "consent=agreed" \
  -F "ref_text=这是参考音频的文本转写"
```

或上传预计算的说话人向量：

```bash
curl -X POST http://localhost:8092/v1/audio/voices \
  -F "speaker_embedding=[0.1, 0.2, ...]" \
  -F "name=my_embedding_voice" \
  -F "consent=agreed"
```

注册后可在 `/v1/audio/speech` 中通过 `voice: "my_custom_voice"` 使用。

---

### 2.5 `DELETE /v1/audio/voices/{name}` — 删除自定义音色

```bash
curl -X DELETE http://localhost:8092/v1/audio/voices/my_custom_voice
```

---

### 2.6 `WebSocket /v1/audio/speech/stream` — 流式合成

通过 WebSocket 实时推送文本，按句子边界返回音频。

```python
import asyncio, websockets, json

async def stream_tts():
    async with websockets.connect("ws://localhost:8092/v1/audio/speech/stream") as ws:
        # 发送配置
        await ws.send(json.dumps({
            "voice": "Vivian",
            "language": "Chinese",
            "response_format": "pcm",
        }))

        # 发送文本
        await ws.send(json.dumps({
            "type": "text",
            "text": "今天天气不错，"
        }))
        await ws.send(json.dumps({
            "type": "text",
            "text": "我们出去走走吧。"
        }))
        await ws.send(json.dumps({"type": "flush"}))

        # 接收音频
        while True:
            msg = await ws.recv()
            if isinstance(msg, bytes):
                # PCM 音频数据
                with open("stream.pcm", "ab") as f:
                    f.write(msg)
            else:
                data = json.loads(msg)
                if data.get("type") == "done":
                    break

asyncio.run(stream_tts())
```

---

### 2.7 `GET /v1/models` — 查看已加载模型

```bash
curl http://localhost:8092/v1/models
```

---

## 3. 模型选择建议

| 场景 | 推荐模型 | 说明 |
|------|---------|------|
| 有参考音频，要克隆声音 | Base | 提供 ref_audio + ref_text |
| 不需要克隆，用固定音色 | CustomVoice | 选择预设 speaker + 可选情感指令 |
| 需要灵活控制音色特征 | VoiceDesign | 用自然语言描述音色 |
| 0.6B 轻量级 | 对应 0.6B 版本 | 显存更少，速度更快，质量略降 |

## 4. 注意事项

- 首次启动耗时 3-5 分钟（CUDA Graph 捕获），后续请求秒级响应
- VoiceDesign 请求**必须**显式传 `task_type: "VoiceDesign"`，否则默认为 CustomVoice
- Base 语音克隆的 `ref_audio` 支持：URL、base64（`data:audio/wav;base64,...`）、本地文件路径
- 当前环境 torch 2.10 + cu128，flash-attn 不可用，不影响功能，推理速度略慢
- 音频输出采样率统一为 24000Hz
