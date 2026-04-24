#!/usr/bin/env bash
# Standalone worker that pops from an existing shared queue (shared with run_qwen3_thinking_cot_multi_gpu.sh).
# Usage: GPU_ID=4 LOG_DIR=/path/to/log_dir bash run_qwen3_thinking_cot_restart_worker.sh

set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="/data0/edisonchen/mycode/C2F-Vision-Self-Consistency/C2F-VSC/.conda-env/bin/python"
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_ENV_PYTHON}}"

GPU_ID="${GPU_ID:?GPU_ID is required}"
LOG_DIR="${LOG_DIR:?LOG_DIR is required}"
QUEUE_FILE="${LOG_DIR}/scheduled_configs.queue"
QUEUE_LOCK_FILE="${QUEUE_FILE}.lock"

cd "${PROJECT_DIR}"

worker_log="${LOG_DIR}/gpu${GPU_ID}.worker.restart.log"
process_prefix="c2f-text-thinking-restart-gpu${GPU_ID}"

pop_next_config() {
  (
    flock -x 200
    if [[ ! -s "${QUEUE_FILE}" ]]; then
      exit 1
    fi
    local next_config
    next_config="$(sed -n '1p' "${QUEUE_FILE}")"
    sed -n '2,$p' "${QUEUE_FILE}" > "${QUEUE_FILE}.tmp"
    mv "${QUEUE_FILE}.tmp" "${QUEUE_FILE}"
    printf '%s\n' "${next_config}"
  ) 200>"${QUEUE_LOCK_FILE}"
}

echo "[INFO][GPU ${GPU_ID}] Restart worker starting at $(date)" | tee -a "${worker_log}"

while true; do
  config_path="$(pop_next_config)" || { echo "[INFO][GPU ${GPU_ID}] Queue empty; exiting." | tee -a "${worker_log}"; break; }
  [[ -n "${config_path}" ]] || { echo "[INFO][GPU ${GPU_ID}] Queue empty; exiting." | tee -a "${worker_log}"; break; }

  config_name="$(basename "${config_path}")"
  run_log="${LOG_DIR}/${config_name%.yaml}.gpu${GPU_ID}.restart.log"
  echo "[START][GPU ${GPU_ID}] ${config_name}" | tee -a "${worker_log}"

  if CUDA_VISIBLE_DEVICES="${GPU_ID}" \
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     C2F_PROCESS_TITLE="${process_prefix}:${config_name%.yaml}" \
     "${PYTHON_BIN}" main.py --config "${config_path}" \
     > "${run_log}" 2>&1; then
    echo "[DONE][GPU ${GPU_ID}] ${config_name}" | tee -a "${worker_log}"
  else
    echo "[FAIL][GPU ${GPU_ID}] ${config_name}" | tee -a "${worker_log}"
    # Do NOT exit on failure; continue to next config so one bad task doesn't idle the GPU.
  fi
done

echo "[INFO][GPU ${GPU_ID}] Restart worker finished at $(date)" | tee -a "${worker_log}"
