#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ENV_PYTHON="/data0/edisonchen/mycode/C2F-Vision-Self-Consistency/C2F-VSC/.conda-env/bin/python"
if [[ -x "${DEFAULT_ENV_PYTHON}" ]]; then
  DEFAULT_PYTHON_BIN="${DEFAULT_ENV_PYTHON}"
else
  DEFAULT_PYTHON_BIN="python"
fi

PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
GPU_IDS_RAW="${GPU_IDS:-0,1,4,5,6,7}"
RUN_PATTERN="${RUN_PATTERN:-*.yaml}"
EXCLUDE_PATTERN="${EXCLUDE_PATTERN:-*smoke*.yaml}"
INCLUDE_SMOKE="${INCLUDE_SMOKE:-0}"
DRY_RUN="${DRY_RUN:-0}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${RUN_TAG:-full_matrix_${TIMESTAMP}}"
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
  mapfile -t CONFIGS < <(find configs/experiments -maxdepth 1 -type f -name "${RUN_PATTERN}" | sort)
  if [[ "${INCLUDE_SMOKE}" != "1" ]]; then
    local filtered=()
    local config_path
    for config_path in "${CONFIGS[@]}"; do
      if [[ "$(basename "${config_path}")" == ${EXCLUDE_PATTERN} ]]; then
        continue
      fi
      filtered+=("${config_path}")
    done
    CONFIGS=("${filtered[@]}")
  fi
  if [[ "${#CONFIGS[@]}" -eq 0 ]]; then
    echo "[ERROR] No experiment configs matched pattern: ${RUN_PATTERN}"
    exit 1
  fi
}

estimate_cost() {
  local config_name="$1"
  local dataset_size=30
  local sample_count=1
  local prompt_multiplier=10

  if [[ "${config_name}" == math_500_* ]]; then
    dataset_size=500
  fi

  if [[ "${config_name}" == *_sc_n25_* ]]; then
    sample_count=25
  elif [[ "${config_name}" == *_sc_n15_* ]]; then
    sample_count=15
  elif [[ "${config_name}" == *_sc_n9_* ]]; then
    sample_count=9
  elif [[ "${config_name}" == *_sc_n5_* ]]; then
    sample_count=5
  fi

  if [[ "${config_name}" == *_cot.yaml ]]; then
    prompt_multiplier=14
  fi

  echo $((dataset_size * sample_count * prompt_multiplier))
}

build_schedule() {
  mapfile -t SORTED_CONFIGS < <(
    for config_path in "${CONFIGS[@]}"; do
      config_name="$(basename "${config_path}")"
      printf "%09d %s\n" "$(estimate_cost "${config_name}")" "${config_path}"
    done | sort -r
  )
}

print_schedule() {
  local weighted_config
  echo "[INFO] Project dir: ${PROJECT_DIR}"
  echo "[INFO] Python bin: ${PYTHON_BIN}"
  echo "[INFO] Log dir: ${LOG_DIR}"
  echo "[INFO] GPUs: ${GPU_IDS[*]}"
  echo "[INFO] Matched configs: ${#CONFIGS[@]}"
  echo "[INFO] Scheduling mode: dynamic shared queue"
  if [[ "${INCLUDE_SMOKE}" != "1" ]]; then
    echo "[INFO] Excluding smoke configs matching: ${EXCLUDE_PATTERN}"
  fi
  echo "[INFO] Queue order (largest estimated cost first):"
  for weighted_config in "${SORTED_CONFIGS[@]}"; do
    local weight_text="${weighted_config%% *}"
    local weight=$((10#${weight_text}))
    local config_path="${weighted_config#* }"
    echo "  - $(basename "${config_path}") [estimated_cost=${weight}]"
  done
}

initialize_queue() {
  local weighted_config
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
  local process_prefix="c2f-text-gpu${gpu_id}"

  while true; do
    local config_path
    config_path="$(pop_next_config)" || break
    [[ -n "${config_path}" ]] || break

    local config_name
    config_name="$(basename "${config_path}")"
    local run_log="${LOG_DIR}/${config_name%.yaml}.gpu${gpu_id}.log"
    echo "[START][GPU ${gpu_id}] ${config_name}" | tee -a "${worker_log}"
    if ! CUDA_VISIBLE_DEVICES="${gpu_id}" \
      C2F_PROCESS_TITLE="${process_prefix}:${config_name%.yaml}" \
      "${PYTHON_BIN}" main.py --config "${config_path}" \
      > >(tee -a "${run_log}" >> "${worker_log}") \
      2> >(tee -a "${run_log}" >> "${worker_log}" >&2); then
      echo "[FAIL][GPU ${gpu_id}] ${config_name}" | tee -a "${worker_log}"
      return 1
    fi
    echo "[DONE][GPU ${gpu_id}] ${config_name}" | tee -a "${worker_log}"
  done

  echo "[INFO][GPU ${gpu_id}] Queue empty; worker exiting." | tee -a "${worker_log}"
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

if (( FAILURES > 0 )); then
  echo "[ERROR] ${FAILURES} GPU worker(s) failed. Check logs under ${LOG_DIR}"
  exit 1
fi

"${PYTHON_BIN}" scripts/aggregate_results.py
echo "[DONE] Multi-GPU experiment launch finished. Logs: ${LOG_DIR}"
