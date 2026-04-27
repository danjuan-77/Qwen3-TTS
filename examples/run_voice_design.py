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
