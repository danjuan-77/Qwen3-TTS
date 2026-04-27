# Qwen3-TTS vLLM 环境配置与功能测试 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 使用 uv 配置 Python 3.10 虚拟环境，安装 qwen_tts 原生依赖和 vllm-omni，测试所有 Qwen3-TTS 模型的推理功能并记录结果。

**Architecture:** 单一虚拟环境 `.venv`（Python 3.10）安装全部依赖；测试脚本写入 `examples/`，使用本地模型绝对路径；所有生成音频写入 `output/`；测试结果记录到 `docs/test-results.md`。

**Tech Stack:** uv 0.11.7, Python 3.10, PyTorch (CUDA 12.4), transformers==4.57.3, flash-attn, qwen_tts (本地包), vllm-omni (源码安装), soundfile, NVIDIA H20 GPU0

---

## 环境常量（所有任务共用）

```
PROJECT_ROOT=/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS
MODEL_BASE=/apdcephfs_gy6/share_303407316/kevintutu/models
CUDA_VISIBLE_DEVICES=0
```

---

## 文件结构

```
Qwen3-TTS/
├── .venv/                                  # [新建] uv 虚拟环境
├── examples/
│   ├── audio/                              # [新建] 参考音频目录
│   │   ├── clone_1.wav                     # [下载] 中文参考音频
│   │   ├── clone_2.wav                     # [下载] 英文参考音频
│   │   ├── tokenizer_demo_1.wav            # [下载] tokenizer 测试音频1
│   │   └── tokenizer_demo_2.wav            # [下载] tokenizer 测试音频2
│   ├── run_base.py                         # [新建] 语音克隆测试
│   ├── run_custom_voice.py                 # [新建] 自定义音色测试
│   ├── run_voice_design.py                 # [新建] 音色设计测试
│   ├── run_tokenizer.py                    # [新建] Tokenizer 编解码测试
│   └── run_vllm_base.py                    # [新建] vllm-omni 离线推理测试
├── output/                                 # [新建] 所有生成 wav 文件
└── docs/
    └── test-results.md                     # [新建] 测试结果记录
```

---

## Task 1: 创建 uv 虚拟环境并安装基础依赖

**Files:**
- Create: `.venv/` (by uv)

- [ ] **Step 1: 创建 Python 3.10 虚拟环境**

```bash
cd /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS
uv venv .venv --python 3.10
```

Expected output:
```
Using CPython 3.10.x
Creating virtual environment at: .venv
Activate with: source .venv/bin/activate
```

- [ ] **Step 2: 激活环境并验证 Python 版本**

```bash
source .venv/bin/activate
python --version
which python
```

Expected output:
```
Python 3.10.x
/apdcephfs_gy6/.../Qwen3-TTS/.venv/bin/python
```

- [ ] **Step 3: 安装 PyTorch（CUDA 12.4，适配 H20）**

```bash
CUDA_VISIBLE_DEVICES=0 uv pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Expected: 安装完成，无错误

- [ ] **Step 4: 验证 CUDA 可用**

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected output:
```
2.5.1+cu124
True
NVIDIA H20
```

- [ ] **Step 5: 安装 qwen_tts 本包及依赖**

注意：pyproject.toml 锁定了 transformers==4.57.3，用 `--no-deps` 先装本包再单独处理依赖冲突。

```bash
uv pip install -e . --no-deps
uv pip install transformers==4.57.3 accelerate==1.12.0 librosa soundfile einops onnxruntime
```

Expected: 安装完成

- [ ] **Step 6: 验证 qwen_tts 包可导入**

```bash
python -c "from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer; print('qwen_tts OK')"
```

Expected output:
```
qwen_tts OK
```

- [ ] **Step 7: 安装 flash-attn（可选但推荐）**

```bash
uv pip install flash-attn --no-build-isolation
```

如果编译失败（时间过长或报错），可以跳过，后续测试中去掉 `attn_implementation="flash_attention_2"` 参数。

---

## Task 2: 安装 vllm-omni（源码）

**Files:**
- 安装到 `.venv`（系统级别，无项目文件变更）

- [ ] **Step 1: 检查 vllm-omni 是否已缓存**

```bash
ls /tmp/vllm-omni 2>/dev/null && echo "已存在" || echo "需要克隆"
```

- [ ] **Step 2: 克隆 vllm-omni 仓库**

```bash
git clone https://github.com/vllm-project/vllm-omni.git /tmp/vllm-omni
```

若网络受限，尝试：
```bash
git clone https://gitclone.com/github.com/vllm-project/vllm-omni.git /tmp/vllm-omni
```

- [ ] **Step 3: 安装 vllm-omni**

```bash
cd /tmp/vllm-omni
source /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/.venv/bin/activate
pip install -e . --no-build-isolation
```

注意：vllm-omni 编译时间较长（10-30分钟），正常现象。

- [ ] **Step 4: 验证 vllm-omni 安装**

```bash
python -c "from vllm_omni import Omni; print('vllm-omni OK')"
```

Expected output:
```
vllm-omni OK
```

- [ ] **Step 5: 检查 transformers 版本兼容性**

```bash
python -c "import transformers; print(transformers.__version__)"
```

如果版本被 vllm-omni 改变，记录差异。若 qwen_tts 无法正常导入，则两套功能需分开测试（vllm-omni 用 vllm 自带的 transformers，原生 qwen_tts 用 4.57.3）。

---

## Task 3: 下载参考音频

**Files:**
- Create: `examples/audio/clone_1.wav`
- Create: `examples/audio/clone_2.wav`
- Create: `examples/audio/tokenizer_demo_1.wav`
- Create: `examples/audio/tokenizer_demo_2.wav`

- [ ] **Step 1: 创建 audio 目录**

```bash
mkdir -p /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/examples/audio
```

- [ ] **Step 2: 下载语音克隆参考音频**

```bash
cd /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/examples/audio
wget -O clone_1.wav "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone_1.wav"
wget -O clone_2.wav "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone_2.wav"
```

- [ ] **Step 3: 下载 tokenizer 测试音频**

```bash
wget -O tokenizer_demo_1.wav "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/tokenizer_demo_1.wav"
wget -O tokenizer_demo_2.wav "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/tokenizer_demo_2.wav"
```

- [ ] **Step 4: 验证音频文件**

```bash
python -c "
import soundfile as sf
for f in ['clone_1.wav','clone_2.wav','tokenizer_demo_1.wav','tokenizer_demo_2.wav']:
    d, sr = sf.read('examples/audio/' + f)
    print(f'{f}: duration={len(d)/sr:.1f}s, sr={sr}')
"
```

Expected: 每个文件正常读取，时长不为 0

---

## Task 4: 编写并运行语音克隆测试（Base 模型）

**Files:**
- Create: `examples/run_base.py`
- Create: `output/` (目录)

- [ ] **Step 1: 创建 output 目录**

```bash
mkdir -p /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/output
```

- [ ] **Step 2: 创建 run_base.py**

```python
# examples/run_base.py
# 测试 Qwen3-TTS Base 模型语音克隆功能
# 使用 GPU0，本地模型路径
import os, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

PROJECT_ROOT = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
MODEL_PATH   = "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-Base"
OUT_DIR      = os.path.join(PROJECT_ROOT, "output", "base")
AUDIO_DIR    = os.path.join(PROJECT_ROOT, "examples", "audio")

os.makedirs(OUT_DIR, exist_ok=True)

def run_case(tts, name, fn):
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = fn()
    torch.cuda.synchronize()
    print(f"[{name}] {time.time()-t0:.2f}s, n={len(wavs)}, sr={sr}")
    for i, w in enumerate(wavs):
        sf.write(os.path.join(OUT_DIR, f"{name}_{i}.wav"), w, sr)
    return time.time() - t0

def main():
    print(f"Loading model from {MODEL_PATH}")
    tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    ref_audio_cn = os.path.join(AUDIO_DIR, "clone_1.wav")   # 中文参考音频
    ref_audio_en = os.path.join(AUDIO_DIR, "clone_2.wav")   # 英文参考音频

    ref_text_cn = "甚至出现交易几乎停滞的情况。"
    ref_text_en = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."

    gen_kwargs = dict(
        max_new_tokens=2048, do_sample=True, top_k=50, top_p=1.0,
        temperature=0.9, repetition_penalty=1.05,
        subtalker_dosample=True, subtalker_top_k=50,
        subtalker_top_p=1.0, subtalker_temperature=0.9,
    )

    results = {}

    # ICL 模式：单条中文
    results["icl_cn_single"] = run_case(tts, "icl_cn_single", lambda: tts.generate_voice_clone(
        text="其实我真的有发现，我是一个特别善于观察别人情绪的人。",
        language="Chinese",
        ref_audio=ref_audio_cn, ref_text=ref_text_cn,
        x_vector_only_mode=False, **gen_kwargs,
    ))

    # ICL 模式：单条英文
    results["icl_en_single"] = run_case(tts, "icl_en_single", lambda: tts.generate_voice_clone(
        text="Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye.",
        language="English",
        ref_audio=ref_audio_en, ref_text=ref_text_en,
        x_vector_only_mode=False, **gen_kwargs,
    ))

    # ICL 模式：批量（中英文混合）
    results["icl_batch"] = run_case(tts, "icl_batch", lambda: tts.generate_voice_clone(
        text=["其实我真的有发现，我是一个特别善于观察别人情绪的人。",
              "Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye."],
        language=["Chinese", "English"],
        ref_audio=[ref_audio_cn, ref_audio_en],
        ref_text=[ref_text_cn, ref_text_en],
        x_vector_only_mode=[False, False], **gen_kwargs,
    ))

    # xvec_only 模式：单条中文
    results["xvec_cn_single"] = run_case(tts, "xvec_cn_single", lambda: tts.generate_voice_clone(
        text="其实我真的有发现，我是一个特别善于观察别人情绪的人。",
        language="Chinese",
        ref_audio=ref_audio_cn, ref_text=ref_text_cn,
        x_vector_only_mode=True, **gen_kwargs,
    ))

    print("\n=== Base 语音克隆测试完成 ===")
    for k, v in results.items():
        print(f"  {k}: {v:.2f}s")
    print(f"输出文件在: {OUT_DIR}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 运行测试**

```bash
cd /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python examples/run_base.py
```

Expected: 打印每个 case 的耗时，output/base/ 目录下生成 .wav 文件

- [ ] **Step 4: 验证输出**

```bash
ls -la output/base/*.wav
python -c "
import soundfile as sf, os
for f in os.listdir('output/base'):
    if f.endswith('.wav'):
        d, sr = sf.read(f'output/base/{f}')
        print(f'{f}: {len(d)/sr:.1f}s')
"
```

Expected: 每个 wav 时长大于 1 秒

---

## Task 5: 编写并运行自定义音色测试（CustomVoice 模型）

**Files:**
- Create: `examples/run_custom_voice.py`

- [ ] **Step 1: 创建 run_custom_voice.py**

```python
# examples/run_custom_voice.py
# 测试 Qwen3-TTS CustomVoice 模型
import os, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

PROJECT_ROOT = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
MODEL_PATH   = "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"
OUT_DIR      = os.path.join(PROJECT_ROOT, "output", "custom_voice")

os.makedirs(OUT_DIR, exist_ok=True)

def run_case(tts, name, fn):
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = fn()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    print(f"[{name}] {elapsed:.2f}s, n={len(wavs)}, sr={sr}")
    for i, w in enumerate(wavs):
        sf.write(os.path.join(OUT_DIR, f"{name}_{i}.wav"), w, sr)
    return elapsed

def main():
    print(f"Loading model from {MODEL_PATH}")
    tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    results = {}

    # 中文 + 情感指令
    results["cn_with_instruct"] = run_case(tts, "cn_with_instruct", lambda: tts.generate_custom_voice(
        text="其实我真的有发现，我是一个特别善于观察别人情绪的人。",
        language="Chinese",
        speaker="Vivian",
        instruct="用特别愤怒的语气说",
    ))

    # 英文 + 情感指令
    results["en_with_instruct"] = run_case(tts, "en_with_instruct", lambda: tts.generate_custom_voice(
        text="She said she would be here by noon.",
        language="English",
        speaker="Ryan",
        instruct="Very happy.",
    ))

    # 中文 + 无指令
    results["cn_no_instruct"] = run_case(tts, "cn_no_instruct", lambda: tts.generate_custom_voice(
        text="今天天气不错，我们出去走走吧。",
        language="Chinese",
        speaker="Vivian",
        instruct="",
    ))

    # 批量（中英文，部分有指令）
    results["batch"] = run_case(tts, "batch", lambda: tts.generate_custom_voice(
        text=["其实我真的有发现，我是一个特别善于观察别人情绪的人。",
              "She said she would be here by noon."],
        language=["Chinese", "English"],
        speaker=["Vivian", "Ryan"],
        instruct=["", "Very happy."],
        max_new_tokens=2048,
    ))

    print("\n=== CustomVoice 测试完成 ===")
    for k, v in results.items():
        print(f"  {k}: {v:.2f}s")
    print(f"输出文件在: {OUT_DIR}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行测试**

```bash
cd /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python examples/run_custom_voice.py
```

Expected: output/custom_voice/ 下生成 wav 文件

- [ ] **Step 3: 验证输出**

```bash
ls -la output/custom_voice/*.wav
```

---

## Task 6: 编写并运行音色设计测试（VoiceDesign 模型）

**Files:**
- Create: `examples/run_voice_design.py`

- [ ] **Step 1: 创建 run_voice_design.py**

```python
# examples/run_voice_design.py
# 测试 Qwen3-TTS VoiceDesign 模型
import os, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

PROJECT_ROOT = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
MODEL_PATH   = "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
OUT_DIR      = os.path.join(PROJECT_ROOT, "output", "voice_design")

os.makedirs(OUT_DIR, exist_ok=True)

def run_case(tts, name, fn):
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = fn()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    print(f"[{name}] {elapsed:.2f}s, n={len(wavs)}, sr={sr}")
    for i, w in enumerate(wavs):
        sf.write(os.path.join(OUT_DIR, f"{name}_{i}.wav"), w, sr)
    return elapsed

def main():
    print(f"Loading model from {MODEL_PATH}")
    tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    results = {}

    # 中文萝莉音色
    results["cn_loli"] = run_case(tts, "cn_loli", lambda: tts.generate_voice_design(
        text="哥哥，你回来啦，人家等了你好久好久了，要抱抱！",
        language="Chinese",
        instruct="体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果。",
    ))

    # 中文成熟男声
    results["cn_mature_male"] = run_case(tts, "cn_mature_male", lambda: tts.generate_voice_design(
        text="各位旅客，本次列车即将到站，请做好下车准备。",
        language="Chinese",
        instruct="成熟稳重的男性播音员声音，语速适中，字正腔圆，带有一丝权威感。",
    ))

    # 英文惊讶语气
    results["en_panic"] = run_case(tts, "en_panic", lambda: tts.generate_voice_design(
        text="It's in the top drawer... wait, it's empty? No way, that's impossible! I'm sure I put it there!",
        language="English",
        instruct="Speak in an incredulous tone, but with a hint of panic beginning to creep into your voice.",
    ))

    # 批量（中英文混合指令）
    results["batch"] = run_case(tts, "batch", lambda: tts.generate_voice_design(
        text=["哥哥，你回来啦，人家等了你好久好久了，要抱抱！",
              "It's in the top drawer... wait, it's empty?"],
        language=["Chinese", "English"],
        instruct=["体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果。",
                  "Speak in an incredulous tone, but with a hint of panic beginning to creep into your voice."],
        max_new_tokens=2048,
    ))

    print("\n=== VoiceDesign 测试完成 ===")
    for k, v in results.items():
        print(f"  {k}: {v:.2f}s")
    print(f"输出文件在: {OUT_DIR}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行测试**

```bash
cd /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python examples/run_voice_design.py
```

Expected: output/voice_design/ 下生成 wav 文件

---

## Task 7: 编写并运行 Tokenizer 测试

**Files:**
- Create: `examples/run_tokenizer.py`

- [ ] **Step 1: 创建 run_tokenizer.py**

```python
# examples/run_tokenizer.py
# 测试 Qwen3-TTS Tokenizer 编解码功能
import os, soundfile as sf
from qwen_tts import Qwen3TTSTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

PROJECT_ROOT  = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
MODEL_PATH    = "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-Tokenizer-12Hz"
AUDIO_DIR     = os.path.join(PROJECT_ROOT, "examples", "audio")
OUT_DIR       = os.path.join(PROJECT_ROOT, "output", "tokenizer")

os.makedirs(OUT_DIR, exist_ok=True)

audio_1 = os.path.join(AUDIO_DIR, "tokenizer_demo_1.wav")
audio_2 = os.path.join(AUDIO_DIR, "tokenizer_demo_2.wav")

def main():
    print(f"Loading tokenizer from {MODEL_PATH}")
    tok = Qwen3TTSTokenizer.from_pretrained(MODEL_PATH, device_map="cuda:0")

    # 单条：wav 路径
    enc1 = tok.encode(audio_1)
    print(f"[单条编码] audio_codes shape: {enc1.audio_codes[0].shape}")
    wavs1, sr1 = tok.decode(enc1)
    sf.write(os.path.join(OUT_DIR, "decoded_single.wav"), wavs1[0], sr1)
    print(f"[单条解码] 输出 sr={sr1}, duration={len(wavs1[0])/sr1:.2f}s")

    # 批量：wav 路径列表
    enc2 = tok.encode([audio_1, audio_2])
    print(f"[批量编码] n_samples={len(enc2.audio_codes)}")
    wavs2, sr2 = tok.decode(enc2)
    for i, w in enumerate(wavs2):
        sf.write(os.path.join(OUT_DIR, f"decoded_batch_{i}.wav"), w, sr2)
    print(f"[批量解码] 输出 {len(wavs2)} 条, sr={sr2}")

    # dict 格式解码（模拟序列化传输场景）
    dict_input = {"audio_codes": enc2.audio_codes[0]}
    wavs_d, sr_d = tok.decode(dict_input)
    sf.write(os.path.join(OUT_DIR, "decoded_dict.wav"), wavs_d[0], sr_d)
    print(f"[dict解码] duration={len(wavs_d[0])/sr_d:.2f}s")

    # list[dict] numpy 格式解码
    list_dict_numpy = [{"audio_codes": c.cpu().numpy()} for c in enc2.audio_codes]
    wavs_nd, sr_nd = tok.decode(list_dict_numpy)
    for i, w in enumerate(wavs_nd):
        sf.write(os.path.join(OUT_DIR, f"decoded_numpy_{i}.wav"), w, sr_nd)
    print(f"[numpy list[dict]解码] 输出 {len(wavs_nd)} 条")

    print("\n=== Tokenizer 测试完成 ===")
    print(f"输出文件在: {OUT_DIR}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行测试**

```bash
cd /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python examples/run_tokenizer.py
```

Expected: output/tokenizer/ 下生成 decoded_*.wav，解码结果时长应接近原始音频

---

## Task 8: 编写并运行 vllm-omni 推理测试

**Files:**
- Create: `examples/run_vllm_base.py`

> **前提**: Task 2 中 vllm-omni 安装成功，且 `from vllm_omni import Omni` 可用。

- [ ] **Step 1: 创建 run_vllm_base.py**

```python
# examples/run_vllm_base.py
# 使用 vllm-omni 进行 Qwen3-TTS 离线推理测试
# 对应 vllm-omni/examples/offline_inference/qwen3_tts/end2end.py 功能
import os, time, torch, soundfile as sf

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

PROJECT_ROOT = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
AUDIO_DIR    = os.path.join(PROJECT_ROOT, "examples", "audio")
OUT_DIR      = os.path.join(PROJECT_ROOT, "output", "vllm")

os.makedirs(OUT_DIR, exist_ok=True)

def save_wav(out_dir, name, mm):
    """从 vllm-omni 输出的 multimodal_output 中提取并保存音频。"""
    audio_data = mm["audio"]
    sr_raw = mm["sr"]
    sr = sr_raw[-1] if isinstance(sr_raw, list) else sr_raw
    sr = sr.item() if hasattr(sr, "item") else int(sr)
    audio_tensor = torch.cat(audio_data, dim=-1) if isinstance(audio_data, list) else audio_data
    out_path = os.path.join(out_dir, f"{name}.wav")
    sf.write(out_path, audio_tensor.float().cpu().numpy().flatten(), samplerate=sr, format="WAV")
    print(f"  保存到: {out_path}, sr={sr}")

def main():
    from vllm_omni import Omni

    # Base 模型：语音克隆（ICL 模式）
    MODEL_PATH = "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-Base"
    ref_audio  = os.path.join(AUDIO_DIR, "clone_2.wav")
    ref_text   = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."

    print(f"Loading vllm-omni model from {MODEL_PATH}")
    omni = Omni(model=MODEL_PATH, tensor_parallel_size=1, dtype="bfloat16")

    # 单条推理
    inputs = {
        "prompt_token_ids": [0] * 100,   # 占位符，vllm-omni 内部会替换
        "additional_information": {
            "task_type": ["Base"],
            "text": ["Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye."],
            "language": ["English"],
            "ref_audio": [ref_audio],
            "ref_text": [ref_text],
            "x_vector_only_mode": [False],
        },
    }

    t0 = time.time()
    for stage_outputs in omni.generate([inputs]):
        output = stage_outputs.request_output
        save_wav(OUT_DIR, "vllm_base_single", output.outputs[0].multimodal_output)
    print(f"[vllm Base ICL 单条] {time.time()-t0:.2f}s")

    print("\n=== vllm-omni 推理测试完成 ===")
    print(f"输出文件在: {OUT_DIR}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行测试（使用 vllm-omni 官方 end2end.py 验证先）**

先用官方脚本验证环境：
```bash
cd /tmp/vllm-omni/examples/offline_inference/qwen3_tts
source /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/.venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python end2end.py \
  --query-type Base \
  --mode-tag icl \
  --output-dir /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/output/vllm_official
```

注意：end2end.py 使用 Huggingface model ID，需要修改为本地路径。如果有问题，直接使用自定义的 run_vllm_base.py。

- [ ] **Step 3: 运行自定义测试脚本**

```bash
cd /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python examples/run_vllm_base.py
```

Expected: output/vllm/ 下生成 vllm_base_single.wav

---

## Task 9: 记录测试结果

**Files:**
- Create: `docs/test-results.md`

- [ ] **Step 1: 收集所有测试结果**

```bash
# 检查所有输出
find /apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/output -name "*.wav" | sort
python -c "
import soundfile as sf, os, glob
root = '/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS/output'
for f in sorted(glob.glob(root + '/**/*.wav', recursive=True)):
    try:
        d, sr = sf.read(f)
        rel = f.replace(root+'/', '')
        print(f'{rel}: {len(d)/sr:.1f}s, sr={sr}')
    except Exception as e:
        print(f'{f}: ERROR {e}')
"
```

- [ ] **Step 2: 创建 docs/test-results.md**

根据实际运行结果填写以下模板（先创建文件，运行完成后补充数据）：

```markdown
# Qwen3-TTS 测试结果

**测试日期**: 2026-04-27  
**GPU**: NVIDIA H20 (GPU0, 97GB)  
**Python**: 3.10.x  

## 环境

| 组件 | 版本 |
|------|------|
| PyTorch | x.x.x+cu124 |
| transformers | 4.57.3 |
| flash-attn | x.x.x |
| vllm-omni | commit: xxxxxxx |

## 功能测试结果

| 测试 | 模型 | 模式 | 耗时(s) | 输出文件数 | 状态 |
|------|------|------|---------|-----------|------|
| 语音克隆 ICL 中文单条 | 1.7B-Base | ICL | - | 1 | - |
| 语音克隆 ICL 英文单条 | 1.7B-Base | ICL | - | 1 | - |
| 语音克隆 ICL 批量 | 1.7B-Base | ICL | - | 2 | - |
| 语音克隆 xvec 中文单条 | 1.7B-Base | xvec_only | - | 1 | - |
| 自定义音色 中文+指令 | 1.7B-CustomVoice | - | - | 1 | - |
| 自定义音色 英文+指令 | 1.7B-CustomVoice | - | - | 1 | - |
| 自定义音色 批量 | 1.7B-CustomVoice | - | - | 2 | - |
| 音色设计 中文萝莉 | 1.7B-VoiceDesign | - | - | 1 | - |
| 音色设计 中文成熟男 | 1.7B-VoiceDesign | - | - | 1 | - |
| 音色设计 英文惊慌 | 1.7B-VoiceDesign | - | - | 1 | - |
| 音色设计 批量 | 1.7B-VoiceDesign | - | - | 2 | - |
| Tokenizer 单条编解码 | Tokenizer-12Hz | - | - | 1 | - |
| Tokenizer 批量编解码 | Tokenizer-12Hz | - | - | 2 | - |
| vllm-omni Base ICL | 1.7B-Base | vllm | - | 1 | - |

## 问题记录

（记录遇到的问题和解决方案）

## 输出文件

所有生成音频在 `output/` 目录：
- `output/base/` — 语音克隆
- `output/custom_voice/` — 自定义音色
- `output/voice_design/` — 音色设计
- `output/tokenizer/` — Tokenizer 编解码
- `output/vllm/` — vllm-omni 推理
```

---

## 故障排查指南

### flash-attn 安装失败
去掉 `attn_implementation="flash_attention_2"` 参数即可，性能略降但功能不受影响。

### vllm-omni 与 transformers 版本冲突
若 vllm-omni 要求不同版本 transformers，可以：
1. 记录冲突版本
2. 为 vllm-omni 测试临时切换版本：`uv pip install transformers==<required_version>`
3. 其他测试恢复：`uv pip install transformers==4.57.3`

### CUDA OOM
GPU0 有 97GB 显存，1.7B 模型约占 4GB，不应 OOM。若出现，检查是否有其他进程占用：`nvidia-smi`

### vllm-omni 模型路径
官方 end2end.py 使用 HuggingFace 模型 ID，需要改为本地绝对路径，或设置 `TRANSFORMERS_OFFLINE=1` 并通过 `--model` 参数传入。
