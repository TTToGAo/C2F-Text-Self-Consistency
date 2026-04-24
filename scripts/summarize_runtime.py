"""Summarize per-run generation time and end-to-end wall-clock time."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_manager import ConfigManager


TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})")
RUN_NAME_RE = re.compile(r"run_name': '([^']+)'")
PROGRESS_RUN_RE = re.compile(r"([A-Za-z0-9._-]+):\s+\d+%")
ACTIVE_LOG_GRACE_SECONDS = 30 * 60


@dataclass
class LogTiming:
    path: Path
    run_name: str | None
    first_ts: datetime | None
    last_ts: datetime | None
    mtime_ts: datetime
    completed: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize generation time and wall-clock runtime for experiments."
    )
    parser.add_argument(
        "--configs-dir",
        default="configs/experiments",
        help="Directory that contains experiment YAML files.",
    )
    parser.add_argument(
        "--outputs-root",
        default="outputs",
        help="Root outputs directory with per-run results.",
    )
    parser.add_argument(
        "--launch-logs-root",
        default="outputs/launch_logs",
        help="Root directory with per-run launch logs.",
    )
    parser.add_argument(
        "--summary-dir",
        default="outputs/summary",
        help="Directory where runtime summary files will be written.",
    )
    parser.add_argument(
        "--json-filename",
        default="runtime_summary.json",
        help="Output JSON file name.",
    )
    parser.add_argument(
        "--csv-filename",
        default="runtime_summary.csv",
        help="Output CSV file name.",
    )
    parser.add_argument(
        "--include-smoke",
        action="store_true",
        help="Include smoke configs in the summary.",
    )
    return parser.parse_args()


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as file_obj:
        return sum(1 for line in file_obj if line.strip())


def sum_generation_seconds(predictions_path: Path) -> float | None:
    if not predictions_path.exists():
        return None

    total = 0.0
    with predictions_path.open("r", encoding="utf-8") as file_obj:
        for raw_line in file_obj:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += float(record.get("latency_seconds", 0.0) or 0.0)
    return total


def count_dataset_rows(dataset_path: Path) -> int:
    with dataset_path.open("r", encoding="utf-8") as file_obj:
        return sum(1 for line in file_obj if line.strip())


def format_duration(total_seconds: float | None) -> str:
    if total_seconds is None:
        return ""
    seconds = max(0, int(round(total_seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S,%f")


def parse_log_timing(log_path: Path) -> LogTiming | None:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    timestamps = [parse_timestamp(match) for match in TIMESTAMP_RE.findall(text)]
    first_ts = timestamps[0] if timestamps else None
    last_ts = timestamps[-1] if timestamps else None
    mtime_ts = datetime.fromtimestamp(log_path.stat().st_mtime)

    run_name_match = RUN_NAME_RE.search(text)
    if run_name_match:
        run_name = run_name_match.group(1)
    else:
        progress_match = PROGRESS_RUN_RE.search(text)
        run_name = progress_match.group(1) if progress_match else None

    completed = "Final metrics:" in text and run_name is not None
    return LogTiming(
        path=log_path,
        run_name=run_name,
        first_ts=first_ts,
        last_ts=last_ts,
        mtime_ts=mtime_ts,
        completed=completed,
    )


def discover_log_timings(launch_logs_root: Path) -> dict[str, list[LogTiming]]:
    discovered: dict[str, list[LogTiming]] = {}
    for log_path in sorted(launch_logs_root.glob("**/*.gpu*.log")):
        timing = parse_log_timing(log_path)
        if timing is None or timing.run_name is None:
            continue
        discovered.setdefault(timing.run_name, []).append(timing)
    return discovered


def choose_best_log(logs: list[LogTiming]) -> LogTiming | None:
    if not logs:
        return None

    completed_logs = [item for item in logs if item.completed]
    if completed_logs:
        return max(
            completed_logs,
            key=lambda item: item.last_ts or item.mtime_ts,
        )

    return max(logs, key=lambda item: item.mtime_ts)


def collect_config_logs(
    launch_logs_root: Path,
    config_stem: str,
    fallback_logs: list[LogTiming],
) -> list[LogTiming]:
    discovered: list[LogTiming] = []
    for log_path in sorted(launch_logs_root.glob(f"**/{config_stem}.gpu*.log")):
        timing = parse_log_timing(log_path)
        if timing is not None:
            discovered.append(timing)
    if discovered:
        return discovered
    return fallback_logs


def compute_wall_clock_summary(
    logs: list[LogTiming],
    completed_status: bool,
) -> tuple[float | None, str, str, str]:
    if not logs:
        return None, "unavailable", "", ""

    now_ts = datetime.now()
    total_seconds = 0.0
    earliest_start: datetime | None = None
    latest_end: datetime | None = None
    latest_mtime: datetime | None = None

    for item in logs:
        if item.first_ts is None:
            continue
        segment_end = item.last_ts if item.completed and item.last_ts else item.mtime_ts

        segment_seconds = max(0.0, (segment_end - item.first_ts).total_seconds())
        total_seconds += segment_seconds

        if earliest_start is None or item.first_ts < earliest_start:
            earliest_start = item.first_ts
        if latest_end is None or segment_end > latest_end:
            latest_end = segment_end
        if latest_mtime is None or item.mtime_ts > latest_mtime:
            latest_mtime = item.mtime_ts

    if earliest_start is None or latest_end is None:
        return None, "unavailable", "", ""

    if completed_status:
        wall_clock_status = "completed"
    elif latest_mtime is not None and (now_ts - latest_mtime).total_seconds() <= ACTIVE_LOG_GRACE_SECONDS:
        wall_clock_status = "running_so_far"
    else:
        wall_clock_status = "partial_so_far"

    return (
        total_seconds,
        wall_clock_status,
        earliest_start.isoformat(sep=" "),
        latest_end.isoformat(sep=" "),
    )


def build_runtime_records(
    configs_dir: Path,
    outputs_root: Path,
    launch_logs_root: Path,
    include_smoke: bool,
) -> list[dict[str, Any]]:
    log_timings = discover_log_timings(launch_logs_root)
    records: list[dict[str, Any]] = []
    for config_path in sorted(configs_dir.glob("*.yaml")):
        if not include_smoke and "smoke" in config_path.name:
            continue

        config = ConfigManager(str(config_path))
        run_name = config.render_template(config.get("experiment.run_name", "run"))
        output_dir = Path(
            config.render_template(config.get("experiment.output_dir", "outputs/run"))
        )
        if not output_dir.is_absolute():
            output_dir = (PROJECT_ROOT / output_dir).resolve()

        predictions_path = output_dir / str(
            config.render_template(config.get("experiment.predictions_filename", "predictions.jsonl"))
        )
        metrics_path = output_dir / str(
            config.render_template(config.get("experiment.metrics_filename", "summary_metrics.json"))
        )

        dataset_limit = int(config.get("data.num_samples_to_eval", 0) or 0)
        if dataset_limit > 0:
            expected_samples = dataset_limit
        else:
            dataset_file = PROJECT_ROOT / str(config.get("data.dataset_file", ""))
            expected_samples = count_dataset_rows(dataset_file)

        observed_samples = count_jsonl_rows(predictions_path)
        generation_seconds = sum_generation_seconds(predictions_path)

        status = "pending"
        if observed_samples >= expected_samples and expected_samples > 0:
            status = "completed"
        elif observed_samples > 0:
            status = "partial"

        config_logs = collect_config_logs(
            launch_logs_root=launch_logs_root,
            config_stem=config_path.stem,
            fallback_logs=log_timings.get(run_name, []),
        )
        best_log = choose_best_log(config_logs)
        wall_clock_seconds, wall_clock_status, start_time, end_time = compute_wall_clock_summary(
            logs=config_logs,
            completed_status=(status == "completed"),
        )
        log_path = str(best_log.path) if best_log is not None else ""

        metrics: dict[str, Any] = {}
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as file_obj:
                metrics = json.load(file_obj)

        records.append(
            {
                "config_name": config_path.name,
                "run_name": run_name,
                "status": status,
                "dataset_key": str(config.get("data.dataset_key", "")),
                "prompt_style": str(config.get("prompt.style", "")),
                "generation_mode": str(config.get("generation.mode", "")),
                "num_generation_samples": int(config.get("generation.num_samples", 1)),
                "expected_samples": expected_samples,
                "observed_samples": observed_samples,
                "generation_seconds": generation_seconds,
                "generation_hms": format_duration(generation_seconds),
                "wall_clock_seconds": wall_clock_seconds,
                "wall_clock_hms": format_duration(wall_clock_seconds),
                "wall_clock_status": wall_clock_status,
                "overhead_seconds": (
                    None
                    if generation_seconds is None or wall_clock_seconds is None
                    else wall_clock_seconds - generation_seconds
                ),
                "start_time": start_time,
                "end_time": end_time,
                "avg_latency_seconds": metrics.get("avg_latency_seconds"),
                "accuracy": metrics.get("accuracy"),
                "metrics_path": str(metrics_path) if metrics_path.exists() else "",
                "predictions_path": str(predictions_path) if predictions_path.exists() else "",
                "log_path": log_path,
            }
        )

    return records


def write_json(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file_obj:
        json.dump(records, file_obj, ensure_ascii=False, indent=2)


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fieldnames = [
        "config_name",
        "run_name",
        "status",
        "dataset_key",
        "prompt_style",
        "generation_mode",
        "num_generation_samples",
        "expected_samples",
        "observed_samples",
        "generation_seconds",
        "generation_hms",
        "wall_clock_seconds",
        "wall_clock_hms",
        "wall_clock_status",
        "overhead_seconds",
        "start_time",
        "end_time",
        "avg_latency_seconds",
        "accuracy",
        "metrics_path",
        "predictions_path",
        "log_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def main() -> None:
    args = parse_args()
    configs_dir = (PROJECT_ROOT / args.configs_dir).resolve()
    outputs_root = (PROJECT_ROOT / args.outputs_root).resolve()
    launch_logs_root = (PROJECT_ROOT / args.launch_logs_root).resolve()
    summary_dir = (PROJECT_ROOT / args.summary_dir).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)

    records = build_runtime_records(
        configs_dir=configs_dir,
        outputs_root=outputs_root,
        launch_logs_root=launch_logs_root,
        include_smoke=bool(args.include_smoke),
    )

    json_path = summary_dir / args.json_filename
    csv_path = summary_dir / args.csv_filename
    write_json(json_path, records)
    write_csv(csv_path, records)

    completed = sum(1 for record in records if record["status"] == "completed")
    partial = sum(1 for record in records if record["status"] == "partial")
    pending = sum(1 for record in records if record["status"] == "pending")
    print(
        f"[DONE] Wrote runtime summary for {len(records)} runs "
        f"(completed={completed}, partial={partial}, pending={pending})"
    )
    print(f"[INFO] JSON: {json_path}")
    print(f"[INFO] CSV: {csv_path}")


if __name__ == "__main__":
    main()
