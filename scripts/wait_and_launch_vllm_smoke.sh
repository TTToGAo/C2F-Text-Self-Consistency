#!/usr/bin/env bash
# Wait for GPU5's math_500_sc_n5 to finish, then launch vLLM smoke test.
# Run in background: nohup bash scripts/wait_and_launch_vllm_smoke.sh &
set -euo pipefail

TARGET_PID=3017133
PRED_FILE="outputs/math-500/math-500_self_consistency_thinking_boxed_n5_qwen3-4b-thinking-2507/predictions.jsonl"
LOG_FILE="logs/vllm_smoke_gpu5.log"

PROJECT_DIR="/data0/edisonchen/mycode/C2F-Text-Self-Consistency"
cd "$PROJECT_DIR"
mkdir -p logs

echo "[$(date)] Waiting for PID $TARGET_PID (math_500_sc_n5) to finish..."

while kill -0 "$TARGET_PID" 2>/dev/null; do
    count=$(wc -l < "$PRED_FILE" 2>/dev/null || echo "?")
    echo "[$(date)] Still running: $count/500 samples"
    sleep 60
done

echo "[$(date)] PID $TARGET_PID finished. Waiting 10s for GPU memory release..."
sleep 10

echo "[$(date)] Launching vLLM smoke test on GPU5..."
export CUDA_VISIBLE_DEVICES=5
export VLLM_WORKER_MULTIPROC_METHOD=spawn

PYTHON="/home/edisonchen/.conda/envs/c2f-vllm/bin/python"
CONFIG="configs/experiments_qwen3_thinking_cot/smoke_vllm_math500_greedy.yaml"

"$PYTHON" main.py --config "$CONFIG" 2>&1 | tee "$LOG_FILE"
echo "[$(date)] vLLM smoke test completed."
