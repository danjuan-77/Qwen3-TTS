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
