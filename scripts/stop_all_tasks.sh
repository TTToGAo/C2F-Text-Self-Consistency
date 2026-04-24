#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ROOT="${LOG_ROOT:-${PROJECT_DIR}/outputs/launch_logs}"
GRACE_SECONDS="${GRACE_SECONDS:-10}"
FORCE_KILL="${FORCE_KILL:-1}"
DRY_RUN="${DRY_RUN:-0}"
RECENT_ACTIVITY_SECONDS="${RECENT_ACTIVITY_SECONDS:-7200}"

declare -A PID_REASONS=()
declare -A PID_DETAILS=()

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
        if (line !~ /stop_all_tasks\.sh/ && line !~ /check_background\.sh/ && line !~ /awk / && line !~ /grep /) {
          print line
        }
      }
    }
  ' || true
}

process_detail() {
  local pid="$1"
  if [[ -x /usr/bin/ps ]]; then
    /usr/bin/ps -p "${pid}" -o comm=,args= 2>/dev/null | sed -n '1p'
    return
  fi
  ps -p "${pid}" -o comm=,args= 2>/dev/null | sed -n '1p'
}

process_cwd() {
  local pid="$1"
  readlink -f "/proc/${pid}/cwd" 2>/dev/null || true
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

recent_logs_suggest_running() {
  local worker_log
  for worker_log in "${LOG_ROOT}"/*/gpu*.worker.log; do
    [[ -f "${worker_log}" ]] || continue
    local last_status
    last_status="$(grep -E '^\[(START|DONE|FAIL)\]\[GPU [0-9]+\]' "${worker_log}" | tail -n1 || true)"
    if [[ "${last_status}" == \[START\]* ]] && is_recent_file "${worker_log}"; then
      return 0
    fi
  done
  return 1
}

is_relevant_process_detail() {
  local detail="$1"
  local pid="${2:-}"
  [[ -n "${detail}" ]] || return 1

  case "${detail}" in
    c2f-text-gpu*|*" c2f-text-gpu"*|c2f-text-thinking-gpu*|*" c2f-text-thinking-gpu"*|*"${PROJECT_DIR}/scripts/run_full_matrix_multi_gpu.sh"*|*"${PROJECT_DIR}/scripts/run_qwen3_thinking_cot_multi_gpu.sh"*|*"${PROJECT_DIR}/scripts/aggregate_results.py"*)
      return 0
      ;;
  esac

  if [[ "${detail}" == *" main.py --config "* ]] && [[ "$(process_cwd "${pid}")" == "${PROJECT_DIR}" ]]; then
    return 0
  fi

  return 1
}

add_pid() {
  local pid="$1"
  local reason="$2"
  local detail="${3:-}"

  [[ "${pid}" =~ ^[0-9]+$ ]] || return 0
  (( pid > 1 )) || return 0
  pid_is_alive "${pid}" || return 0
  if [[ -z "${detail}" ]]; then
    detail="$(process_detail "${pid}")"
  fi
  is_relevant_process_detail "${detail}" "${pid}" || return 0

  if [[ -n "${PID_REASONS[${pid}]:-}" ]]; then
    PID_REASONS["${pid}"]+=",${reason}"
  else
    PID_REASONS["${pid}"]="${reason}"
  fi
  PID_DETAILS["${pid}"]="$(process_detail "${pid}")"
}

collect_candidate_pids() {
  PID_REASONS=()
  PID_DETAILS=()

  local process_line
  while IFS= read -r process_line; do
    [[ -n "${process_line}" ]] || continue
    local pid_text
    pid_text="$(awk '{print $1}' <<<"${process_line}")"
    add_pid "${pid_text}" "process_scan" "${process_line}"
  done < <(find_active_process_lines)

  if [[ -d "${LOG_ROOT}" ]]; then
    while IFS= read -r -d '' pid_file; do
      local pid_text
      pid_text="$(tr -d '\r\n' <"${pid_file}")"
      add_pid "${pid_text}" "pidfile:$(basename "${pid_file}")"
    done < <(find "${LOG_ROOT}" -maxdepth 1 -type f -name '*.pid' -print0 2>/dev/null)
  fi
}

print_matches() {
  local pid
  if [[ "${#PID_REASONS[@]}" -eq 0 ]]; then
    echo "[INFO] No active experiment processes found under ${PROJECT_DIR}"
    if recent_logs_suggest_running; then
      echo "[WARN] Recent worker logs still show in-progress tasks. Current shell may not see host-level processes."
    fi
    return 0
  fi

  echo "[INFO] Matched ${#PID_REASONS[@]} process(es):"
  while IFS= read -r pid; do
    echo "  - PID ${pid} | ${PID_REASONS[${pid}]} | ${PID_DETAILS[${pid}]}"
  done < <(printf '%s\n' "${!PID_REASONS[@]}" | sort -n)
}

signal_all() {
  local signal_name="$1"
  local pid
  while IFS= read -r pid; do
    kill "-${signal_name}" "${pid}" 2>/dev/null || true
  done < <(printf '%s\n' "${!PID_REASONS[@]}" | sort -n)
}

wait_for_exit() {
  local remaining=0
  local deadline=$((SECONDS + GRACE_SECONDS))
  while (( SECONDS < deadline )); do
    remaining=0
    local pid
    while IFS= read -r pid; do
      if pid_is_alive "${pid}"; then
        remaining=$((remaining + 1))
      fi
    done < <(printf '%s\n' "${!PID_REASONS[@]}")
    if (( remaining == 0 )); then
      return 0
    fi
    sleep 1
  done
  return 1
}

collect_candidate_pids
print_matches

if [[ "${#PID_REASONS[@]}" -eq 0 ]]; then
  exit 0
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[INFO] Dry run only; no signals sent."
  exit 0
fi

echo "[INFO] Sending TERM to matched processes..."
signal_all "TERM"

if wait_for_exit; then
  echo "[DONE] All matched experiment processes stopped gracefully."
  exit 0
fi

collect_candidate_pids
if [[ "${#PID_REASONS[@]}" -eq 0 ]]; then
  echo "[DONE] All matched experiment processes stopped."
  exit 0
fi

if [[ "${FORCE_KILL}" != "1" ]]; then
  echo "[WARN] Some processes are still alive after ${GRACE_SECONDS}s. Re-run with FORCE_KILL=1 to send KILL."
  print_matches
  exit 1
fi

echo "[WARN] Some processes are still alive after ${GRACE_SECONDS}s. Sending KILL..."
signal_all "KILL"
sleep 1

collect_candidate_pids
if [[ "${#PID_REASONS[@]}" -eq 0 ]]; then
  echo "[DONE] All matched experiment processes were force-stopped."
  exit 0
fi

echo "[ERROR] Some experiment processes are still alive after KILL:"
print_matches
exit 1
