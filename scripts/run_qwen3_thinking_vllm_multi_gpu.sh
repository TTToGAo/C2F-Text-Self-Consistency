#!/usr/bin/env bash
# Multi-GPU vLLM experiment launcher for Qwen3-4B-Thinking-2507
# Uses c2f-vllm conda env and shared queue with flock-based concurrency.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/edisonchen/.conda/envs/c2f-vllm/bin/python}"
CONFIG_DIR="${CONFIG_DIR:-configs/experiments_qwen3_thinking_cot}"
GPU_IDS_RAW="${GPU_IDS:-4,6,7}"
RUN_PATTERN="${RUN_PATTERN:-*.yaml}"
EXCLUDE_PATTERN="${EXCLUDE_PATTERN:-smoke_*}"
DRY_RUN="${DRY_RUN:-0}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${RUN_TAG:-qwen3_thinking_vllm_${TIMESTAMP}}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/outputs/launch_logs/${RUN_TAG}}"
QUEUE_FILE="${LOG_DIR}/scheduled_configs.queue"
QUEUE_LOCK_FILE="${QUEUE_FILE}.lock"

cd "${PROJECT_DIR}"

if [[ ! -x "${PYTHON_BIN}" ]] && ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[ERROR] Python executable not found: ${PYTHON_BIN}"
  exit 1
fi

normalize_gpu_ids() {
  local raw="$1"
  raw="${raw//,/ }"
  raw="${raw//;/ }"
  read -r -a GPU_IDS <<<"${raw}"
  if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
    echo "[ERROR] No GPU ids provided."
    exit 1
  fi
}

collect_configs() {
  mapfile -t CONFIGS < <(
    find "${CONFIG_DIR}" -maxdepth 1 -type f -name "${RUN_PATTERN}" \
      ! -name "${EXCLUDE_PATTERN}" | sort
  )
  if [[ "${#CONFIGS[@]}" -eq 0 ]]; then
    echo "[ERROR] No experiment configs matched pattern: ${RUN_PATTERN} under ${CONFIG_DIR}"
    exit 1
  fi
}

schedule_priority() {
  local config_name="$1"
  local n_priority=1
  if [[ "${config_name}" == *_sc_n25_* ]]; then
    n_priority=5
  elif [[ "${config_name}" == *_sc_n15_* ]]; then
    n_priority=4
  elif [[ "${config_name}" == *_sc_n9_* ]]; then
    n_priority=3
  elif [[ "${config_name}" == *_sc_n5_* ]]; then
    n_priority=2
  fi
  local ds_priority=1
  if [[ "${config_name}" == aime2025_* ]]; then
    ds_priority=2
  elif [[ "${config_name}" == math_500_* ]]; then
    ds_priority=3
  fi
  printf "%d%d" "${n_priority}" "${ds_priority}"
}

build_schedule() {
  mapfile -t SORTED_CONFIGS < <(
    for config_path in "${CONFIGS[@]}"; do
      config_name="$(basename "${config_path}")"
      printf "%02d %s\n" "$(schedule_priority "${config_name}")" "${config_path}"
    done | sort -n
  )
}

print_schedule() {
  echo "[INFO] Project dir: ${PROJECT_DIR}"
  echo "[INFO] Python bin: ${PYTHON_BIN}"
  echo "[INFO] Config dir: ${CONFIG_DIR}"
  echo "[INFO] Log dir: ${LOG_DIR}"
  echo "[INFO] GPUs: ${GPU_IDS[*]}"
  echo "[INFO] Matched configs: ${#CONFIGS[@]}"
  echo "[INFO] Queue order:"
  for weighted_config in "${SORTED_CONFIGS[@]}"; do
    local priority_text="${weighted_config%% *}"
    local config_path="${weighted_config#* }"
    echo "  - $(basename "${config_path}") [priority=${priority_text}]"
  done
}

initialize_queue() {
  : > "${QUEUE_FILE}"
  : > "${QUEUE_LOCK_FILE}"
  for weighted_config in "${SORTED_CONFIGS[@]}"; do
    printf '%s\n' "${weighted_config#* }" >> "${QUEUE_FILE}"
  done
}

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

run_gpu_queue() {
  local gpu_id="$1"
  local worker_log="$2"
  local process_prefix="c2f-text-vllm-gpu${gpu_id}"

  while true; do
    local config_path
    config_path="$(pop_next_config)" || break
    [[ -n "${config_path}" ]] || break

    local config_name
    config_name="$(basename "${config_path}")"
    local run_log="${LOG_DIR}/${config_name%.yaml}.gpu${gpu_id}.log"
    echo "[START][GPU ${gpu_id}] ${config_name} $(date)" | tee -a "${worker_log}"

    if ! CUDA_VISIBLE_DEVICES="${gpu_id}" \
      VLLM_WORKER_MULTIPROC_METHOD=spawn \
      C2F_PROCESS_TITLE="${process_prefix}:${config_name%.yaml}" \
      "${PYTHON_BIN}" main.py --config "${config_path}" \
      > >(tee -a "${run_log}" >> "${worker_log}") \
      2> >(tee -a "${run_log}" >> "${worker_log}" >&2); then
      echo "[FAIL][GPU ${gpu_id}] ${config_name} $(date)" | tee -a "${worker_log}"
      # Continue to next config instead of exiting
      continue
    fi
    echo "[DONE][GPU ${gpu_id}] ${config_name} $(date)" | tee -a "${worker_log}"
  done

  echo "[INFO][GPU ${gpu_id}] Queue empty; worker exiting. $(date)" | tee -a "${worker_log}"
}

normalize_gpu_ids "${GPU_IDS_RAW}"
collect_configs
build_schedule
mkdir -p "${LOG_DIR}"
initialize_queue
print_schedule

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[INFO] Dry run only; no experiments launched."
  exit 0
fi

PIDS=()
PID_GPU_IDS=()

for ((gpu_index = 0; gpu_index < ${#GPU_IDS[@]}; gpu_index++)); do
  gpu_id="${GPU_IDS[gpu_index]}"
  worker_log="${LOG_DIR}/gpu${gpu_id}.worker.log"
  run_gpu_queue "${gpu_id}" "${worker_log}" &
  PIDS+=("$!")
  PID_GPU_IDS+=("${gpu_id}")
done

FAILURES=0
for ((pid_index = 0; pid_index < ${#PIDS[@]}; pid_index++)); do
  if ! wait "${PIDS[pid_index]}"; then
    echo "[ERROR] Worker on GPU ${PID_GPU_IDS[pid_index]} failed."
    FAILURES=$((FAILURES + 1))
  fi
done

echo "[DONE] vLLM multi-GPU launch finished. Failures: ${FAILURES}. Logs: ${LOG_DIR}"
