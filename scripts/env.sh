#!/bin/bash
# scripts/env.sh - 共享环境变量（被其他脚本 source）

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_DIR="${PROJECT_ROOT}/.venv"
export MODEL_BASE="/apdcephfs_gy6/share_303407316/kevintutu/models"

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1
