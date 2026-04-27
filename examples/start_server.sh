#!/bin/bash
# examples/start_server.sh
# 启动 vllm-omni TTS server（OpenAI 兼容）
# 用法: bash examples/start_server.sh [Base|CustomVoice|VoiceDesign] [端口]

set -e

PROJECT_ROOT="/apdcephfs_gy6/share_303407316/kevintutu/workspace/projects/Qwen3-TTS"
MODEL_BASE="/apdcephfs_gy6/share_303407316/kevintutu/models"
TASK_TYPE="${1:-Base}"
PORT="${2:-8092}"

case "$TASK_TYPE" in
    Base)           MODEL_PATH="$MODEL_BASE/Qwen3-TTS-12Hz-1.7B-Base" ;;
    CustomVoice)    MODEL_PATH="$MODEL_BASE/Qwen3-TTS-12Hz-1.7B-CustomVoice" ;;
    VoiceDesign)    MODEL_PATH="$MODEL_BASE/Qwen3-TTS-12Hz-1.7B-VoiceDesign" ;;
    *)  echo "用法: $0 [Base|CustomVoice|VoiceDesign] [端口]"; exit 1 ;;
esac

export CUDA_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

echo "启动 Qwen3-TTS server..."
echo "  模型: $MODEL_PATH"
echo "  任务: $TASK_TYPE"
echo "  端口: $PORT"
echo "  API: http://localhost:$PORT/v1/audio/speech"

${PROJECT_ROOT}/.venv/bin/vllm-omni serve "$MODEL_PATH" \
    --omni \
    --port $PORT \
    --task-type $TASK_TYPE \
    --dtype bfloat16 \
    --tensor-parallel-size 1
