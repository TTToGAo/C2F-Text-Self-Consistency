#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SCRIPT="${PROJECT_DIR}/scripts/run_qwen3_thinking_cot_multi_gpu.sh"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

DEFAULT_GPU_IDS="4,5,6,7"
DEFAULT_CONFIG_DIR="configs/experiments_qwen3_thinking_cot"
GPU_IDS="${GPU_IDS:-${DEFAULT_GPU_IDS}}"
CONFIG_DIR="${CONFIG_DIR:-${DEFAULT_CONFIG_DIR}}"
RUN_TAG="${RUN_TAG:-qwen3_thinking_cot_bg_${TIMESTAMP}}"
LOG_ROOT="${LOG_ROOT:-${PROJECT_DIR}/outputs/launch_logs}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/${RUN_TAG}}"
STDOUT_LOG="${STDOUT_LOG:-${LOG_ROOT}/${RUN_TAG}.stdout.log}"
PID_FILE="${PID_FILE:-${LOG_ROOT}/${RUN_TAG}.pid}"
META_FILE="${META_FILE:-${LOG_ROOT}/${RUN_TAG}.meta.env}"
LATEST_RUN_FILE="${LATEST_RUN_FILE:-${LOG_ROOT}/latest_background_run.txt}"

if [[ ! -f "${RUN_SCRIPT}" ]]; then
  echo "[ERROR] Run script not found: ${RUN_SCRIPT}"
  exit 1
fi

mkdir -p "${LOG_ROOT}"

ENV_ARGS=(
  "RUN_TAG=${RUN_TAG}"
  "GPU_IDS=${GPU_IDS}"
  "CONFIG_DIR=${CONFIG_DIR}"
  "LOG_DIR=${LOG_DIR}"
)

OPTIONAL_ENV_KEYS=(
  "PYTHON_BIN"
  "RUN_PATTERN"
  "DRY_RUN"
  "LOG_DIR"
  "CONFIG_DIR"
)

for key in "${OPTIONAL_ENV_KEYS[@]}"; do
  if [[ -n "${!key:-}" ]]; then
    ENV_ARGS+=("${key}=${!key}")
  fi
done

nohup env "${ENV_ARGS[@]}" bash "${RUN_SCRIPT}" >"${STDOUT_LOG}" 2>&1 &
LAUNCH_PID=$!
echo "${LAUNCH_PID}" >"${PID_FILE}"

{
  printf 'PROJECT_DIR=%q\n' "${PROJECT_DIR}"
  printf 'RUN_SCRIPT=%q\n' "${RUN_SCRIPT}"
  printf 'RUN_TAG=%q\n' "${RUN_TAG}"
  printf 'GPU_IDS=%q\n' "${GPU_IDS}"
  printf 'CONFIG_DIR=%q\n' "${CONFIG_DIR}"
  printf 'LOG_ROOT=%q\n' "${LOG_ROOT}"
  printf 'LOG_DIR=%q\n' "${LOG_DIR}"
  printf 'STDOUT_LOG=%q\n' "${STDOUT_LOG}"
  printf 'PID_FILE=%q\n' "${PID_FILE}"
  printf 'META_FILE=%q\n' "${META_FILE}"
  printf 'PID=%q\n' "${LAUNCH_PID}"
  printf 'PYTHON_BIN=%q\n' "${PYTHON_BIN:-}"
  printf 'RUN_PATTERN=%q\n' "${RUN_PATTERN:-*.yaml}"
  printf 'DRY_RUN=%q\n' "${DRY_RUN:-0}"
  printf 'LAUNCHED_AT=%q\n' "$(date -Is)"
} >"${META_FILE}"

printf '%s\n' "${RUN_TAG}" >"${LATEST_RUN_FILE}"

echo "[DONE] Background launch started."
echo "[INFO] PID: ${LAUNCH_PID}"
echo "[INFO] RUN_TAG: ${RUN_TAG}"
echo "[INFO] GPUs: ${GPU_IDS}"
echo "[INFO] CONFIG_DIR: ${CONFIG_DIR}"
echo "[INFO] STDOUT_LOG: ${STDOUT_LOG}"
echo "[INFO] PID_FILE: ${PID_FILE}"
echo "[INFO] META_FILE: ${META_FILE}"
echo "[INFO] Watch log: tail -f ${STDOUT_LOG}"
echo "[INFO] Check run: bash ${PROJECT_DIR}/scripts/check_background.sh ${RUN_TAG}"
echo "[INFO] Stop run: kill \$(cat ${PID_FILE})"
echo "[INFO] Stop all runs: bash ${PROJECT_DIR}/scripts/stop_all_tasks.sh"
