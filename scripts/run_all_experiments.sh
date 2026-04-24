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
RUN_PATTERN="${RUN_PATTERN:-*.yaml}"
EXCLUDE_PATTERN="${EXCLUDE_PATTERN:-*smoke*.yaml}"
INCLUDE_SMOKE="${INCLUDE_SMOKE:-0}"

cd "${PROJECT_DIR}"

mapfile -t CONFIGS < <(find configs/experiments -maxdepth 1 -type f -name "${RUN_PATTERN}" | sort)

if [[ "${INCLUDE_SMOKE}" != "1" ]]; then
  FILTERED_CONFIGS=()
  for config_path in "${CONFIGS[@]}"; do
    config_name="$(basename "${config_path}")"
    if [[ "${config_name}" == ${EXCLUDE_PATTERN} ]]; then
      continue
    fi
    FILTERED_CONFIGS+=("${config_path}")
  done
  CONFIGS=("${FILTERED_CONFIGS[@]}")
fi

if [[ "${#CONFIGS[@]}" -eq 0 ]]; then
  echo "[ERROR] No experiment configs matched pattern: ${RUN_PATTERN}"
  exit 1
fi

echo "[INFO] Project dir: ${PROJECT_DIR}"
echo "[INFO] Python bin: ${PYTHON_BIN}"
echo "[INFO] Matched configs: ${#CONFIGS[@]}"
if [[ "${INCLUDE_SMOKE}" != "1" ]]; then
  echo "[INFO] Excluding smoke configs matching: ${EXCLUDE_PATTERN}"
fi

for config_path in "${CONFIGS[@]}"; do
  echo "[RUN] ${config_path}"
  "${PYTHON_BIN}" main.py --config "${config_path}"
done

"${PYTHON_BIN}" scripts/aggregate_results.py
echo "[DONE] All experiment configs finished."
