# examples/test_server_all.py
# 测试 vllm-omni TTS server 所有模型类型
import os, sys, time, json, base64, requests, subprocess, signal

PROJECT_ROOT = "/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
MODEL_BASE = "/apdcephfs_gy6/share_303407316/kevintutu/models"
AUDIO_DIR = os.path.join(PROJECT_ROOT, "examples", "audio")
OUT_DIR = os.path.join(PROJECT_ROOT, "output", "server")
PORT = 8092
SERVER = f"http://localhost:{PORT}"

os.makedirs(OUT_DIR, exist_ok=True)


def wait_for_server(timeout=300):
    """等待 server 就绪。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(f"{SERVER}/v1/models", timeout=3)
            if r.status_code == 200:
                return True
        except:
            pass
        time.sleep(5)
    return False


def save_response(resp, name):
    out_path = os.path.join(OUT_DIR, f"{name}.wav")
    with open(out_path, "wb") as f:
        f.write(resp.content)
    size_kb = len(resp.content) / 1024
    print(f"  保存: {out_path} ({size_kb:.1f}KB)")


def test_custom_voice(model_id):
    """测试 CustomVoice。"""
    print("\n--- CustomVoice 测试 ---")
    cases = [
        {
            "name": "cv_cn_vivian",
            "payload": {
                "input": "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
                "model": model_id,
                "voice": "Vivian",
                "language": "Chinese",
                "instructions": "用特别愤怒的语气说",
                "response_format": "wav",
            },
        },
        {
            "name": "cv_en_ryan",
            "payload": {
                "input": "She said she would be here by noon.",
                "model": model_id,
                "voice": "Ryan",
                "language": "English",
                "instructions": "Very happy.",
                "response_format": "wav",
            },
        },
        {
            "name": "cv_cn_no_instruct",
            "payload": {
                "input": "今天天气不错，我们出去走走吧。",
                "model": model_id,
                "voice": "Vivian",
                "language": "Chinese",
                "response_format": "wav",
            },
        },
    ]

    for case in cases:
        print(f"\n[{case['name']}]")
        t0 = time.time()
        try:
            resp = requests.post(f"{SERVER}/v1/audio/speech", json=case["payload"], timeout=120)
            elapsed = time.time() - t0
            if resp.status_code == 200:
                save_response(resp, case["name"])
                print(f"  耗时: {elapsed:.2f}s ✅")
            else:
                print(f"  失败 [{resp.status_code}]: {resp.text[:300]}")
        except Exception as e:
            print(f"  异常: {e}")


def test_voice_design(model_id):
    """测试 VoiceDesign。"""
    print("\n--- VoiceDesign 测试 ---")
    cases = [
        {
            "name": "vd_cn_loli",
            "payload": {
                "input": "哥哥，你回来啦，人家等了你好久好久了，要抱抱！",
                "model": model_id,
                "task_type": "VoiceDesign",
                "language": "Chinese",
                "instructions": "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，营造出黏人、做作又刻意卖萌的听觉效果。",
                "response_format": "wav",
            },
        },
        {
            "name": "vd_en_panic",
            "payload": {
                "input": "It's in the top drawer... wait, it's empty? No way, that's impossible!",
                "model": model_id,
                "task_type": "VoiceDesign",
                "language": "English",
                "instructions": "Speak in an incredulous tone, but with a hint of panic beginning to creep into your voice.",
                "response_format": "wav",
            },
        },
    ]

    for case in cases:
        print(f"\n[{case['name']}]")
        t0 = time.time()
        try:
            resp = requests.post(f"{SERVER}/v1/audio/speech", json=case["payload"], timeout=120)
            elapsed = time.time() - t0
            if resp.status_code == 200:
                save_response(resp, case["name"])
                print(f"  耗时: {elapsed:.2f}s ✅")
            else:
                print(f"  失败 [{resp.status_code}]: {resp.text[:300]}")
        except Exception as e:
            print(f"  异常: {e}")


def test_base_clone(model_id):
    """测试 Base 语音克隆。"""
    print("\n--- Base 语音克隆测试 ---")

    ref_audio_path = os.path.join(AUDIO_DIR, "clone_2.wav")
    with open(ref_audio_path, "rb") as f:
        ref_audio_b64 = base64.b64encode(f.read()).decode()

    case = {
        "name": "base_clone",
        "payload": {
            "input": "Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye.",
            "model": model_id,
            "task_type": "Base",
            "language": "English",
            "ref_audio": f"data:audio/wav;base64,{ref_audio_b64}",
            "ref_text": "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you.",
            "x_vector_only_mode": False,
            "response_format": "wav",
        },
    }

    print(f"\n[{case['name']}]")
    t0 = time.time()
    try:
        resp = requests.post(f"{SERVER}/v1/audio/speech", json=case["payload"], timeout=120)
        elapsed = time.time() - t0
        if resp.status_code == 200:
            save_response(resp, case["name"])
            print(f"  耗时: {elapsed:.2f}s ✅")
        else:
            print(f"  失败 [{resp.status_code}]: {resp.text[:300]}")
    except Exception as e:
        print(f"  异常: {e}")


def main():
    task_type = sys.argv[1] if len(sys.argv) > 1 else None

    print("检查 server 状态...")
    try:
        r = requests.get(f"{SERVER}/v1/models", timeout=5)
        if r.status_code != 200:
            print(f"Server 未就绪: {r.status_code}")
            return
        model_id = r.json()["data"][0]["id"]
        print(f"模型: {model_id}")
    except Exception as e:
        print(f"Server 未就绪: {e}")
        return

    if task_type == "CustomVoice" or "CustomVoice" in model_id:
        test_custom_voice(model_id)
    elif task_type == "VoiceDesign" or "VoiceDesign" in model_id:
        test_voice_design(model_id)
    elif task_type == "Base" or "Base" in model_id:
        test_base_clone(model_id)
    else:
        print(f"未识别的模型类型: {model_id}")

    print(f"\n=== 测试完成，输出在 {OUT_DIR} ===")


if __name__ == "__main__":
    main()
