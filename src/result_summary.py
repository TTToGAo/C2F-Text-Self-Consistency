"""Project-level result aggregation helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        loaded = json.load(file_obj)
    return loaded if isinstance(loaded, dict) else {}


def collect_run_summaries(outputs_root: str) -> List[Dict[str, Any]]:
    root = Path(outputs_root).expanduser().resolve()
    if not root.exists():
        return []

    summaries: List[Dict[str, Any]] = []
    for metrics_path in sorted(root.glob("**/summary_metrics.json")):
        if "summary" in metrics_path.parts and metrics_path.parent.name == "summary":
            continue
        if "_bak" in metrics_path.parent.name:
            continue
        metrics = _read_json(metrics_path)
        if not metrics:
            continue
        metrics["metrics_path"] = str(metrics_path)
        effective_config_path = metrics_path.parent / "effective_config.yaml"
        if effective_config_path.exists():
            metrics["effective_config_path"] = str(effective_config_path)
        summaries.append(metrics)
    return summaries


def _summary_field_order(records: Iterable[Dict[str, Any]]) -> List[str]:
    preferred = [
        "run_name",
        "dataset_key",
        "prompt_style",
        "generation_mode",
        "num_generation_samples",
        "accuracy",
        "exact_match_rate",
        "avg_majority_ratio",
        "avg_text_tokens",
        "avg_latency_seconds",
        "avg_samples_requested",
        "avg_samples_collected",
        "total_generated_completions",
        "num_samples",
        "model_name",
        "metrics_path",
        "effective_config_path",
    ]
    discovered = set()
    for record in records:
        discovered.update(record.keys())
    remaining = sorted(field for field in discovered if field not in preferred)
    return [field for field in preferred if field in discovered] + remaining


def write_project_summary(
    summary_records: List[Dict[str, Any]],
    summary_dir: str,
    json_filename: str = "summary.json",
    csv_filename: str = "summary.csv",
) -> None:
    target_dir = Path(summary_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / json_filename
    with json_path.open("w", encoding="utf-8") as file_obj:
        json.dump(summary_records, file_obj, ensure_ascii=False, indent=2)

    fieldnames = _summary_field_order(summary_records)
    csv_path = target_dir / csv_filename
    with csv_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for record in summary_records:
            writer.writerow(record)
