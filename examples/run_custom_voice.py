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
