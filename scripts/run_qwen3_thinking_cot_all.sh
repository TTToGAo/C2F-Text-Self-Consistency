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
CONFIG_DIR="${CONFIG_DIR:-configs/experiments_qwen3_thinking_cot}"
RUN_PATTERN="${RUN_PATTERN:-*.yaml}"

cd "${PROJECT_DIR}"

mapfile -t CONFIGS < <(find "${CONFIG_DIR}" -maxdepth 1 -type f -name "${RUN_PATTERN}" | sort)

if [[ "${#CONFIGS[@]}" -eq 0 ]]; then
  echo "[ERROR] No experiment configs matched pattern: ${RUN_PATTERN} under ${CONFIG_DIR}"
  exit 1
fi

echo "[INFO] Project dir: ${PROJECT_DIR}"
echo "[INFO] Python bin: ${PYTHON_BIN}"
echo "[INFO] Config dir: ${CONFIG_DIR}"
echo "[INFO] Matched configs: ${#CONFIGS[@]}"

for config_path in "${CONFIGS[@]}"; do
  echo "[RUN] ${config_path}"
  "${PYTHON_BIN}" main.py --config "${config_path}"
done

"${PYTHON_BIN}" scripts/aggregate_results.py
echo "[DONE] Qwen3-4B-Thinking-2507 CoT experiments finished."
