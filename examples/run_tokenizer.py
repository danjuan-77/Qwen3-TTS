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
