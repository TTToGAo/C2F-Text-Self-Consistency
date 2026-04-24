"""Local normalized dataset loading for text-only math experiments."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from src.config_manager import ConfigManager


LOGGER = logging.getLogger(__name__)


class LocalTextDataset:
    """Read normalized JSONL files produced by the local dataset downloader."""

    def __init__(self, config: ConfigManager) -> None:
        self.config = config
        self.dataset_key = str(self.config.get("data.dataset_key", "")).strip() or "dataset"
        self.dataset_file = self._resolve_dataset_file()
        self.task_id_field = str(self.config.get("data.task_id_field", "task_id")).strip()
        self.question_field = str(self.config.get("data.question_field", "question")).strip()
        self.answer_field = str(self.config.get("data.answer_field", "answer")).strip()
        self.task_type = str(self.config.get("data.task_type", "math_open")).strip() or "math_open"
        self.current_idx = 0
        self.records = self._load_records()
        self.dataset_length = len(self.records)

        LOGGER.info(
            "Loaded local dataset '%s' from %s with %d samples.",
            self.dataset_key,
            self.dataset_file,
            self.dataset_length,
        )

    def _resolve_dataset_file(self) -> str:
        raw_value = self.config.get("data.dataset_file", "")
        rendered_value = self.config.render_template(raw_value)
        if not rendered_value:
            raise ValueError("data.dataset_file must be configured.")
        candidate_path = Path(str(rendered_value)).expanduser()
        if candidate_path.is_absolute():
            return str(candidate_path.resolve())
        project_root = Path(__file__).resolve().parents[1]
        return str((project_root / candidate_path).resolve())

    def _sample_limit(self) -> int | None:
        raw_limit = self.config.get("data.num_samples_to_eval", 0)
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError):
            LOGGER.warning(
                "Invalid data.num_samples_to_eval=%r; using the full dataset.",
                raw_limit,
            )
            return None
        if limit <= 0:
            return None
        return limit

    def _load_records(self) -> List[Dict[str, Any]]:
        dataset_path = Path(self.dataset_file)
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {dataset_path}. "
                "Run scripts/download_datasets.py first or update data.dataset_file."
            )

        records: List[Dict[str, Any]] = []
        with dataset_path.open("r", encoding="utf-8") as file_obj:
            for line_number, raw_line in enumerate(file_obj, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Malformed JSONL in {dataset_path} line {line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise RuntimeError(
                        f"Expected dict records in {dataset_path} line {line_number}, "
                        f"got {type(record).__name__}."
                    )
                records.append(record)

        limit = self._sample_limit()
        if limit is not None and limit < len(records):
            records = records[:limit]
        return records

    def _normalize_record(self, record: Dict[str, Any], fallback_idx: int) -> Dict[str, Any]:
        task_id = str(record.get(self.task_id_field, "")).strip() or str(fallback_idx)
        question = str(record.get(self.question_field, "")).strip()
        answer = record.get(self.answer_field, "")
        if not question:
            raise ValueError(
                f"Sample {task_id} is missing question field '{self.question_field}'."
            )
        return {
            "task_id": task_id,
            "question": question,
            "gt_answer": answer,
            "dataset_key": str(record.get("dataset_key", self.dataset_key)).strip() or self.dataset_key,
            "task_type": str(record.get("task_type", self.task_type)).strip() or self.task_type,
            "choices": record.get("choices"),
            "metadata": record.get("metadata", {}),
            "raw_record": record,
        }

    def get_batch(self, batch_size: int) -> List[Dict[str, Any]]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if self.current_idx >= self.dataset_length:
            return []

        batch: List[Dict[str, Any]] = []
        while self.current_idx < self.dataset_length and len(batch) < batch_size:
            idx = self.current_idx
            self.current_idx += 1
            batch.append(self._normalize_record(self.records[idx], fallback_idx=idx))
        return batch
