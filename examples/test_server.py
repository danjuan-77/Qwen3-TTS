# examples/test_server.py
# 测试 vllm-omni TTS server（OpenAI 兼容 API）
import os, time, json, base64, requests

SERVER = "http://localhost:8092"
PROJECT_ROOT = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
OUT_DIR = os.path.join(PROJECT_ROOT, "output", "server")
AUDIO_DIR = os.path.join(PROJECT_ROOT, "examples", "audio")

os.makedirs(OUT_DIR, exist_ok=True)


def save_response(resp, name):
    """保存 server 返回的音频。"""
    out_path = os.path.join(OUT_DIR, f"{name}.wav")
    with open(out_path, "wb") as f:
        f.write(resp.content)
    size_kb = len(resp.content) / 1024
    print(f"  保存: {out_path} ({size_kb:.1f}KB)")


def test_voice_clone():
    """测试 Base 语音克隆（通过 server API）。"""
    print("\n[1] 语音克隆 - Base ICL 模式")

    # 将参考音频转为 base64
    ref_audio_path = os.path.join(AUDIO_DIR, "clone_2.wav")
    with open(ref_audio_path, "rb") as f:
        ref_audio_b64 = base64.b64encode(f.read()).decode()

    payload = {
        "input": "Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye.",
        "model": "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-Base",
        "task_type": "Base",
        "language": "English",
        "ref_audio": f"data:audio/wav;base64,{ref_audio_b64}",
        "ref_text": "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you.",
        "x_vector_only_mode": False,
        "response_format": "wav",
    }

    t0 = time.time()
    resp = requests.post(f"{SERVER}/v1/audio/speech", json=payload, timeout=120)
    elapsed = time.time() - t0

    if resp.status_code == 200:
        save_response(resp, "server_clone")
        print(f"  耗时: {elapsed:.2f}s ✅")
    else:
        print(f"  失败 [{resp.status_code}]: {resp.text[:500]}")


def test_voice_clone_xvec():
    """测试 Base xvec_only 模式。"""
    print("\n[2] 语音克隆 - xvec_only 模式")

    ref_audio_path = os.path.join(AUDIO_DIR, "clone_1.wav")
    with open(ref_audio_path, "rb") as f:
        ref_audio_b64 = base64.b64encode(f.read()).decode()

    payload = {
        "input": "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
        "model": "/apdcephfs_gy6/share_303407316/kevintutu/models/Qwen3-TTS-12Hz-1.7B-Base",
        "task_type": "Base",
        "language": "Chinese",
        "ref_audio": f"data:audio/wav;base64,{ref_audio_b64}",
        "ref_text": "甚至出现交易几乎停滞的情况。",
        "x_vector_only_mode": True,
        "response_format": "wav",
    }

    t0 = time.time()
    resp = requests.post(f"{SERVER}/v1/audio/speech", json=payload, timeout=120)
    elapsed = time.time() - t0

    if resp.status_code == 200:
        save_response(resp, "server_xvec")
        print(f"  耗时: {elapsed:.2f}s ✅")
    else:
        print(f"  失败 [{resp.status_code}]: {resp.text[:500]}")


def main():
    # 检查 server 是否就绪
    try:
        resp = requests.get(f"{SERVER}/v1/models", timeout=5)
        print(f"Server 状态: {resp.status_code}")
        if resp.status_code == 200:
            models = resp.json()
            print(f"可用模型: {json.dumps(models, indent=2, ensure_ascii=False)[:500]}")
    except Exception as e:
        print(f"Server 未就绪: {e}")
        return

    test_voice_clone()
    test_voice_clone_xvec()

    print(f"\n=== Server API 测试完成 ===")
    print(f"输出文件在: {OUT_DIR}")


if __name__ == "__main__":
    main()
