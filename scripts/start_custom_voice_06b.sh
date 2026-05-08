#!/bin/bash
# scripts/start_custom_voice_06b.sh - 启动 Qwen3-TTS-12Hz-0.6B-CustomVoice server
# 用法: ./scripts/start_custom_voice_06b.sh [端口] [GPU] [TP]
# 示例: ./scripts/start_custom_voice_06b.sh 8095 0 1

set -e
source "$(dirname "$0")/env.sh"

MODEL_NAME="Qwen3-TTS-12Hz-0.6B-CustomVoice"
TASK_TYPE="CustomVoice"
PORT=${1:-8095}
GPU=${2:-0}
TP=${3:-1}
DTYPE=${DTYPE:-bfloat16}
GPU_MEM=${GPU_MEM:-0.9}

MODEL_PATH="${MODEL_BASE}/${MODEL_NAME}"

if [ ! -d "${MODEL_PATH}" ]; then
    echo "错误: 模型目录不存在: ${MODEL_PATH}"
    exit 1
fi

if ss -tlnp 2>/dev/null | grep -q ":${PORT} " || lsof -i :${PORT} >/dev/null 2>&1; then
    echo "错误: 端口 ${PORT} 已被占用"
    exit 1
fi

export CUDA_VISIBLE_DEVICES=${GPU}

echo "=========================================="
echo " Qwen3-TTS Server 启动"
echo "=========================================="
echo "  模型: ${MODEL_NAME}"
echo "  任务: ${TASK_TYPE}"
echo "  端口: ${PORT}"
echo "  GPU:  ${GPU}"
echo "  TP:   ${TP}"
echo "  精度: ${DTYPE}"
echo "  显存: ${GPU_MEM}"
echo "  API:  http://localhost:${PORT}/v1/audio/speech"
echo "=========================================="

exec ${VENV_DIR}/bin/vllm-omni serve "${MODEL_PATH}" \
    --omni \
    --port ${PORT} \
    --task-type ${TASK_TYPE} \
    --dtype ${DTYPE} \
    --tensor-parallel-size ${TP} \
    --gpu-memory-utilization ${GPU_MEM}
