#!/usr/bin/env bash
# vLLM smoke test on GPU5 using c2f-vllm conda env
set -euo pipefail

export CUDA_VISIBLE_DEVICES=5
export VLLM_WORKER_MULTIPROC_METHOD=spawn

PYTHON="/home/edisonchen/.conda/envs/c2f-vllm/bin/python"
PROJECT_DIR="/data0/edisonchen/mycode/C2F-Text-Self-Consistency"
CONFIG="configs/experiments_qwen3_thinking_cot/smoke_vllm_math500_greedy.yaml"

cd "$PROJECT_DIR"

echo "=== vLLM Smoke Test ==="
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Python: $PYTHON"
echo "Config: $CONFIG"
echo "Start: $(date)"
echo ""

exec "$PYTHON" main.py --config "$CONFIG"
