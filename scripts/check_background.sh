#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ROOT="${LOG_ROOT:-${PROJECT_DIR}/outputs/launch_logs}"
LATEST_RUN_FILE="${LATEST_RUN_FILE:-${LOG_ROOT}/latest_background_run.txt}"
RECENT_ACTIVITY_SECONDS="${RECENT_ACTIVITY_SECONDS:-7200}"
DEFAULT_ENV_PYTHON="/data0/edisonchen/mycode/C2F-Vision-Self-Consistency/C2F-VSC/.conda-env/bin/python"
if [[ -x "${DEFAULT_ENV_PYTHON}" ]]; then
  DEFAULT_PYTHON_BIN="${DEFAULT_ENV_PYTHON}"
else
  DEFAULT_PYTHON_BIN="python"
fi

TAIL_LINES="${TAIL_LINES:-12}"
RUN_TAG="${1:-${RUN_TAG:-}}"

resolve_latest_run_tag() {
  if [[ -n "${RUN_TAG}" ]]; then
    printf '%s\n' "${RUN_TAG}"
    return 0
  fi

  if [[ -f "${LATEST_RUN_FILE}" ]]; then
    local latest_run
    latest_run="$(tr -d '\r\n' <"${LATEST_RUN_FILE}")"
    if [[ -n "${latest_run}" ]]; then
      printf '%s\n' "${latest_run}"
      return 0
    fi
  fi

  local latest_pid
  latest_pid="$(find "${LOG_ROOT}" -maxdepth 1 -type f -name '*.pid' -printf '%T@ %f\n' 2>/dev/null | sort -nr | head -n1 | awk '{print $2}')"
  if [[ -n "${latest_pid}" ]]; then
    printf '%s\n' "${latest_pid%.pid}"
    return 0
  fi

  return 1
}

if ! RUN_TAG="$(resolve_latest_run_tag)"; then
  echo "[ERROR] No background run metadata found under ${LOG_ROOT}"
  exit 1
fi

PID_FILE="${PID_FILE:-${LOG_ROOT}/${RUN_TAG}.pid}"
STDOUT_LOG="${STDOUT_LOG:-${LOG_ROOT}/${RUN_TAG}.stdout.log}"
META_FILE="${META_FILE:-${LOG_ROOT}/${RUN_TAG}.meta.env}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/${RUN_TAG}}"
CONFIG_DIR="${CONFIG_DIR:-${PROJECT_DIR}/configs/experiments}"
RUN_PATTERN="${RUN_PATTERN:-*.yaml}"
EXCLUDE_PATTERN="${EXCLUDE_PATTERN:-*smoke*.yaml}"
INCLUDE_SMOKE="${INCLUDE_SMOKE:-0}"
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
GPU_IDS="${GPU_IDS:-0,1,4,5,6,7}"
LAUNCHED_AT="${LAUNCHED_AT:-unknown}"

ps_snapshot() {
  if [[ -x /usr/bin/ps ]]; then
    /usr/bin/ps -eo pid=,etime=,%cpu=,%mem=,comm=,args= 2>/dev/null
    return
  fi
  ps -eo pid=,etime=,%cpu=,%mem=,comm=,args= 2>/dev/null
}

find_active_process_lines() {
  ps_snapshot | awk '
    {
      line = $0
      if (line ~ /c2f-text-gpu/ || line ~ /c2f-text-thinking-gpu/ || line ~ /run_full_matrix_multi_gpu\.sh/ || line ~ /run_qwen3_thinking_cot_multi_gpu\.sh/ || line ~ /aggregate_results\.py/) {
        if (line !~ /check_background\.sh/ && line !~ /awk / && line !~ /grep /) {
          print line
        }
      }
    }
  ' || true
}

pid_is_alive() {
  local pid="$1"
  [[ -n "${pid}" ]] || return 1
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1

  if kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi

  if [[ -d "/proc/${pid}" ]]; then
    return 0
  fi

  if ps_snapshot | awk '{print $1}' | grep -Fxq "${pid}"; then
    return 0
  fi

  return 1
}

file_mtime_epoch() {
  local target="$1"
  stat -c %Y "${target}" 2>/dev/null || echo 0
}

is_recent_file() {
  local target="$1"
  local now_epoch
  now_epoch="$(date +%s)"
  local mtime_epoch
  mtime_epoch="$(file_mtime_epoch "${target}")"
  [[ "${mtime_epoch}" =~ ^[0-9]+$ ]] || return 1
  (( now_epoch - mtime_epoch <= RECENT_ACTIVITY_SECONDS ))
}

infer_running_from_logs() {
  [[ -d "${LOG_DIR}" ]] || return 1

  local worker_log
  for worker_log in "${LOG_DIR}"/gpu*.worker.log; do
    [[ -f "${worker_log}" ]] || continue
    local last_status
    last_status="$(grep -E '^\[(START|DONE|FAIL)\]\[GPU [0-9]+\]' "${worker_log}" | tail -n1 || true)"
    if [[ "${last_status}" == \[START\]* ]] && is_recent_file "${worker_log}"; then
      return 0
    fi
  done

  if [[ -f "${STDOUT_LOG}" ]] && is_recent_file "${STDOUT_LOG}"; then
    if ! grep -q '\[DONE\] Multi-GPU experiment launch finished' "${STDOUT_LOG}" 2>/dev/null; then
      return 0
    fi
  fi

  return 1
}

if [[ -f "${META_FILE}" ]]; then
  # shellcheck source=/dev/null
  source "${META_FILE}"
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
  CONFIG_DIR="${CONFIG_DIR:-${PROJECT_DIR}/configs/experiments}"
fi

PID=""
if [[ -f "${PID_FILE}" ]]; then
  PID="$(tr -d '\r\n' <"${PID_FILE}")"
fi

STATUS="not_found"
STATUS_SOURCE="none"
PROCESS_LINES="$(find_active_process_lines)"
if [[ -n "${PROCESS_LINES}" ]]; then
  STATUS="running"
  STATUS_SOURCE="process_scan"
elif [[ -n "${PID}" ]] && pid_is_alive "${PID}"; then
  STATUS="running"
  STATUS_SOURCE="launcher_pid"
elif infer_running_from_logs; then
  STATUS="running_inferred"
  STATUS_SOURCE="log_activity"
elif [[ -n "${PID}" ]]; then
  STATUS="exited"
  STATUS_SOURCE="launcher_pid"
fi

echo "[INFO] RUN_TAG: ${RUN_TAG}"
echo "[INFO] STATUS: ${STATUS}"
echo "[INFO] STATUS_SOURCE: ${STATUS_SOURCE}"
echo "[INFO] PID: ${PID:-missing}"
echo "[INFO] LAUNCHED_AT: ${LAUNCHED_AT}"
echo "[INFO] GPU_IDS: ${GPU_IDS}"
echo "[INFO] PID_FILE: ${PID_FILE}"
echo "[INFO] STDOUT_LOG: ${STDOUT_LOG}"
echo "[INFO] LOG_DIR: ${LOG_DIR}"

if [[ -n "${PROCESS_LINES}" ]]; then
  echo "[INFO] ACTIVE_PROCESSES:"
  printf '%s\n' "${PROCESS_LINES}"
elif [[ -n "${PID}" ]] && [[ "${STATUS}" == "running" ]]; then
  PS_LINE="$(ps -p "${PID}" -o pid=,etime=,%cpu=,%mem=,cmd= 2>/dev/null || true)"
  if [[ -n "${PS_LINE}" ]]; then
    echo "[INFO] PROCESS: ${PS_LINE}"
  fi
fi

if [[ ! "${CONFIG_DIR}" = /* ]]; then
  CONFIG_DIR="${PROJECT_DIR}/${CONFIG_DIR}"
fi

mapfile -t CONFIGS < <(find "${CONFIG_DIR}" -maxdepth 1 -type f -name "${RUN_PATTERN}" | sort)
if [[ "${INCLUDE_SMOKE}" != "1" ]]; then
  FILTERED_CONFIGS=()
  for config_path in "${CONFIGS[@]}"; do
    if [[ "$(basename "${config_path}")" == ${EXCLUDE_PATTERN} ]]; then
      continue
    fi
    FILTERED_CONFIGS+=("${config_path}")
  done
  CONFIGS=("${FILTERED_CONFIGS[@]}")
fi

if [[ "${#CONFIGS[@]}" -gt 0 ]]; then
  echo "[INFO] EXPECTED_CONFIGS: ${#CONFIGS[@]}"
  "${PYTHON_BIN}" - "${PROJECT_DIR}" "${TAIL_LINES}" "${CONFIGS[@]}" <<'PY'
import json
import os
import sys
from pathlib import Path

project_dir = Path(sys.argv[1]).resolve()
config_paths = [Path(item).resolve() for item in sys.argv[3:]]
sys.path.insert(0, str(project_dir))

from src.config_manager import ConfigManager

def resolve_output_path(config, key, default_name):
    raw = config.get(key, default_name)
    rendered = config.render_template(raw)
    path = Path(str(rendered)).expanduser()
    if path.is_absolute():
        return path
    return (project_dir / path).resolve()

def count_prediction_records(predictions_path):
    if not predictions_path.exists():
        return 0
    seen = set()
    with predictions_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = str(record.get("task_id", "")).strip()
            if task_id:
                seen.add(task_id)
    return len(seen)

def count_dataset_size(dataset_path):
    if not dataset_path.exists():
        return 0
    count = 0
    with dataset_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if raw_line.strip():
                count += 1
    return count

completed = []
partial = []
pending = []

for config_path in config_paths:
    config = ConfigManager(str(config_path))
    output_dir = resolve_output_path(config, "experiment.output_dir", "outputs/default_run")
    metrics_name = config.render_template(config.get("experiment.metrics_filename", "summary_metrics.json"))
    predictions_name = config.render_template(config.get("experiment.predictions_filename", "predictions.jsonl"))
    metrics_path = output_dir / metrics_name
    predictions_path = output_dir / predictions_name
    dataset_path = resolve_output_path(config, "data.dataset_file", "data/processed/math_500/test.jsonl")
    dataset_limit = int(config.get("data.num_samples_to_eval", 0))
    dataset_size = dataset_limit if dataset_limit > 0 else count_dataset_size(dataset_path)
    done_samples = count_prediction_records(predictions_path)

    item = {
        "config_name": config_path.name,
        "done_samples": done_samples,
        "dataset_size": dataset_size,
    }
    if metrics_path.exists():
        completed.append(item)
    elif predictions_path.exists() and done_samples > 0:
        partial.append(item)
    else:
        pending.append(item)

total = len(config_paths)
done = len(completed)
running = len(partial)
queued = len(pending)
print(f"[INFO] PROGRESS: completed={done}/{total} running_or_partial={running} pending={queued}")

if partial:
    print("[INFO] PARTIAL_RUNS:")
    for item in sorted(partial, key=lambda row: (row["done_samples"] / max(row["dataset_size"], 1)), reverse=True)[:8]:
        print(f"  - {item['config_name']}: {item['done_samples']}/{item['dataset_size']} samples")

if completed:
    recent_completed = sorted(completed, key=lambda row: row["config_name"])[:5]
    print("[INFO] COMPLETED_RUN_SAMPLES:")
    for item in recent_completed:
        print(f"  - {item['config_name']}: {item['done_samples']}/{item['dataset_size']} samples")
PY
else
  echo "[WARN] No configs matched for progress estimation."
fi

IFS=',; ' read -r -a GPU_ARRAY <<<"${GPU_IDS//,/ }"
if [[ -d "${LOG_DIR}" ]]; then
  echo "[INFO] WORKER_STATUS:"
  for gpu_id in "${GPU_ARRAY[@]}"; do
    [[ -z "${gpu_id}" ]] && continue
    worker_log="${LOG_DIR}/gpu${gpu_id}.worker.log"
    if [[ ! -f "${worker_log}" ]]; then
      echo "  - GPU ${gpu_id}: worker log missing"
      continue
    fi
    last_status="$(grep -E '^\[(START|DONE|FAIL)\]\[GPU [0-9]+\]' "${worker_log}" | tail -n1 || true)"
    if [[ -z "${last_status}" ]]; then
      last_status="$(tail -n1 "${worker_log}" 2>/dev/null || true)"
    fi
    echo "  - GPU ${gpu_id}: ${last_status:-no log output yet}"
  done
fi

if [[ -f "${STDOUT_LOG}" ]]; then
  echo "[INFO] STDOUT_TAIL:"
  tail -n "${TAIL_LINES}" "${STDOUT_LOG}"
else
  echo "[WARN] STDOUT log not found: ${STDOUT_LOG}"
fi
