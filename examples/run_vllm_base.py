# examples/run_vllm_base.py
# 使用 vllm-omni 进行 Qwen3-TTS 离线推理测试
# 基于 vllm-omni/examples/offline_inference/qwen3_tts/end2end.py
import os, time, torch, soundfile as sf

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
# 禁用 triton/inductor JIT 编译（避免缺少 Python.h 头文件的环境问题）
os.environ["TORCH_COMPILE_DISABLE"] = "1"

PROJECT_ROOT = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
AUDIO_DIR    = os.path.join(PROJECT_ROOT, "examples", "audio")
OUT_DIR      = os.path.join(PROJECT_ROOT, "output", "vllm")

os.makedirs(OUT_DIR, exist_ok=True)


def save_wav(out_dir, name, mm):
    """从 vllm-omni 输出的 multimodal_output 中提取并保存音频。"""
    audio_data = mm["audio"]
    sr_raw = mm["sr"]
    sr = sr_raw[-1] if isinstance(sr_raw, list) and sr_raw else sr_raw
    sr = sr.item() if hasattr(sr, "item") else int(sr)
    audio_tensor = torch.cat(audio_data, dim=-1) if isinstance(audio_data, list) else audio_data
    out_path = os.path.join(out_dir, f"{name}.wav")
    sf.write(out_path, audio_tensor.float().cpu().numpy().flatten(), samplerate=sr, format="WAV")
    dur = len(audio_tensor.float().cpu().numpy().flatten()) / sr
    print(f"  保存: {out_path}, sr={sr}, duration={dur:.2f}s")


def main():
    from vllm_omni import Omni

    MODEL_PATH = "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-Base"
    ref_audio   = os.path.join(AUDIO_DIR, "clone_2.wav")
    ref_text    = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."

    print(f"Loading vllm-omni model from {MODEL_PATH}")
    t_load = time.time()
    omni = Omni(model=MODEL_PATH, tensor_parallel_size=1, dtype="bfloat16", enforce_eager=True)
    print(f"模型加载耗时: {time.time()-t_load:.2f}s")

    # Base 模型：语音克隆 ICL 模式 - 单条推理
    additional_information = {
        "task_type": ["Base"],
        "text": ["Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye."],
        "language": ["English"],
        "ref_audio": [ref_audio],
        "ref_text": [ref_text],
        "x_vector_only_mode": [False],
        "max_new_tokens": [2048],
    }

    inputs = {
        "prompt_token_ids": [0] * 2048,  # 占位符，vllm-omni 内部会替换
        "additional_information": additional_information,
    }

    print("\n[vllm Base ICL 单条推理]")
    t0 = time.time()
    results = omni.generate([inputs])
    for output in results:
        req_output = output.request_output if hasattr(output, 'request_output') else output
        mm = req_output.outputs[0].multimodal_output
        save_wav(OUT_DIR, "vllm_base_single", mm)
    elapsed = time.time() - t0
    print(f"  推理耗时: {elapsed:.2f}s")

    print("\n=== vllm-omni 推理测试完成 ===")
    print(f"输出文件在: {OUT_DIR}")


if __name__ == "__main__":
    main()
