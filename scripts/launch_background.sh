#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SCRIPT="${PROJECT_DIR}/scripts/run_full_matrix_multi_gpu.sh"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

DEFAULT_GPU_IDS="0,1,4,5,6,7"
GPU_IDS="${GPU_IDS:-${DEFAULT_GPU_IDS}}"
RUN_TAG="${RUN_TAG:-full_matrix_bg_${TIMESTAMP}}"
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
  "LOG_DIR=${LOG_DIR}"
)

OPTIONAL_ENV_KEYS=(
  "PYTHON_BIN"
  "RUN_PATTERN"
  "EXCLUDE_PATTERN"
  "INCLUDE_SMOKE"
  "DRY_RUN"
  "LOG_DIR"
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
  printf 'LOG_ROOT=%q\n' "${LOG_ROOT}"
  printf 'LOG_DIR=%q\n' "${LOG_DIR}"
  printf 'STDOUT_LOG=%q\n' "${STDOUT_LOG}"
  printf 'PID_FILE=%q\n' "${PID_FILE}"
  printf 'META_FILE=%q\n' "${META_FILE}"
  printf 'PID=%q\n' "${LAUNCH_PID}"
  printf 'PYTHON_BIN=%q\n' "${PYTHON_BIN:-}"
  printf 'RUN_PATTERN=%q\n' "${RUN_PATTERN:-*.yaml}"
  printf 'EXCLUDE_PATTERN=%q\n' "${EXCLUDE_PATTERN:-*smoke*.yaml}"
  printf 'INCLUDE_SMOKE=%q\n' "${INCLUDE_SMOKE:-0}"
  printf 'DRY_RUN=%q\n' "${DRY_RUN:-0}"
  printf 'LAUNCHED_AT=%q\n' "$(date -Is)"
} >"${META_FILE}"

printf '%s\n' "${RUN_TAG}" >"${LATEST_RUN_FILE}"

echo "[DONE] Background launch started."
echo "[INFO] PID: ${LAUNCH_PID}"
echo "[INFO] RUN_TAG: ${RUN_TAG}"
echo "[INFO] GPUs: ${GPU_IDS}"
echo "[INFO] STDOUT_LOG: ${STDOUT_LOG}"
echo "[INFO] PID_FILE: ${PID_FILE}"
echo "[INFO] META_FILE: ${META_FILE}"
echo "[INFO] Watch log: tail -f ${STDOUT_LOG}"
echo "[INFO] Stop run: kill \$(cat ${PID_FILE})"
echo "[INFO] Stop all runs: bash ${PROJECT_DIR}/scripts/stop_all_tasks.sh"
