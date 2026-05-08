#!/bin/bash
# scripts/stop_server.sh - 停止 vllm-omni TTS server
# 用法:
#   ./scripts/stop_server.sh              # 停止所有 vllm-omni 进程
#   ./scripts/stop_server.sh 8092         # 停止占用 8092 端口的进程
#   ./scripts/stop_server.sh Base         # 停止包含 Base 关键字的进程
#   ./scripts/stop_server.sh CustomVoice  # 停止包含 CustomVoice 关键字的进程

TARGET="$1"

kill_pids() {
    local pids="$1"
    local desc="$2"
    if [ -z "${pids}" ]; then
        echo "未找到匹配的进程: ${desc}"
        return 1
    fi
    echo "正在停止进程 (${desc}):"
    for pid in ${pids}; do
        local cmdline=$(ps -p ${pid} -o args= 2>/dev/null | head -1)
        echo "  PID ${pid}: ${cmdline:0:80}"
        kill ${pid} 2>/dev/null
    done
    sleep 3
    for pid in ${pids}; do
        if kill -0 ${pid} 2>/dev/null; then
            echo "  强制终止 PID ${pid}"
            kill -9 ${pid} 2>/dev/null
        fi
    done
    # 清理子进程
    local child_pids=$(pgrep -f "StageEngineCoreProc" 2>/dev/null)
    if [ -n "${child_pids}" ]; then
        echo "  清理子进程 (StageEngineCoreProc)..."
        kill -9 ${child_pids} 2>/dev/null
    fi
    echo "完成"
}

if [ -z "${TARGET}" ]; then
    pids=$(pgrep -f "vllm-omni serve" 2>/dev/null)
    kill_pids "${pids}" "所有 vllm-omni 服务"

elif [[ "${TARGET}" =~ ^[0-9]+$ ]]; then
    pids=$(pgrep -f "vllm-omni serve.*--port ${TARGET}" 2>/dev/null)
    if [ -z "${pids}" ]; then
        pids=$(pgrep -f "vllm-omni.*${TARGET}" 2>/dev/null)
    fi
    kill_pids "${pids}" "端口 ${TARGET}"

else
    pids=$(pgrep -f "vllm-omni serve.*${TARGET}" 2>/dev/null)
    kill_pids "${pids}" "${TARGET}"
fi
