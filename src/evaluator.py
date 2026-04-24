"""Experiment result tracking and metric persistence."""

from __future__ import annotations

import json
import logging
import os
from statistics import mean
from typing import Any, Dict, List

from src.answer_utils import normalize_answer, score_answer
from src.config_manager import ConfigManager


LOGGER = logging.getLogger(__name__)


class Evaluator:
    """Persist per-sample predictions and compute aggregate run metrics."""

    def __init__(self, config: ConfigManager) -> None:
        self.config = config
        self.results: List[Dict[str, Any]] = []
        self.completed_task_ids: set[str] = set()
        self._prepared_output_dir: str | None = None
        self._predictions_path: str | None = None
        self._metrics_path: str | None = None

    def _resolve_output_paths(self, output_dir: str) -> tuple[str, str]:
        predictions_filename = str(
            self.config.render_template(
                self.config.get("experiment.predictions_filename", "predictions.jsonl")
            )
        )
        metrics_filename = str(
            self.config.render_template(
                self.config.get("experiment.metrics_filename", "summary_metrics.json")
            )
        )
        return (
            os.path.join(output_dir, predictions_filename),
            os.path.join(output_dir, metrics_filename),
        )

    def _resume_enabled(self) -> bool:
        return bool(self.config.get("experiment.resume_from_predictions", True))

    def _load_existing_prediction_records(self, predictions_path: str) -> List[Dict[str, Any]]:
        if not os.path.exists(predictions_path):
            return []

        loaded_records: List[Dict[str, Any]] = []
        task_id_to_index: Dict[str, int] = {}
        with open(predictions_path, "r", encoding="utf-8") as file_obj:
            for line_number, raw_line in enumerate(file_obj, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    LOGGER.warning(
                        "Skipping malformed JSONL line %d in %s: %s",
                        line_number,
                        predictions_path,
                        exc,
                    )
                    continue
                if not isinstance(record, dict):
                    continue
                task_id = str(record.get("task_id", "")).strip()
                if not task_id:
                    continue
                existing_index = task_id_to_index.get(task_id)
                if existing_index is None:
                    task_id_to_index[task_id] = len(loaded_records)
                    loaded_records.append(self._refresh_loaded_record(record))
                else:
                    loaded_records[existing_index] = self._refresh_loaded_record(record)
        return loaded_records

    def _refresh_loaded_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        refreshed = dict(record)
        task_type = str(
            refreshed.get("task_type", self.config.get("data.task_type", "math_open"))
        ).strip()
        pred_answer = refreshed.get("pred_answer", "")
        gt_answer = refreshed.get("gt_answer", "")
        score = float(score_answer(pred_answer, gt_answer, task_type=task_type))

        refreshed["task_type"] = task_type
        refreshed["pred_normalized_answer"] = normalize_answer(pred_answer, task_type=task_type)
        refreshed["gt_normalized_answer"] = normalize_answer(gt_answer, task_type=task_type)
        refreshed["score"] = score
        refreshed["is_correct"] = score >= float(
            self.config.get("evaluation.correct_threshold", 1.0)
        )
        return refreshed

    def restore_existing_results(self, output_dir: str) -> int:
        predictions_path, metrics_path = self._resolve_output_paths(output_dir)
        self._prepared_output_dir = output_dir
        self._predictions_path = predictions_path
        self._metrics_path = metrics_path

        if not self._resume_enabled():
            return 0

        loaded_records = self._load_existing_prediction_records(predictions_path)
        if not loaded_records:
            return 0

        self.results = loaded_records
        self.completed_task_ids = {
            str(record.get("task_id", "")).strip()
            for record in loaded_records
            if str(record.get("task_id", "")).strip()
        }
        if bool(self.config.get("experiment.save_predictions", True)):
            with open(predictions_path, "w", encoding="utf-8") as file_obj:
                for record in loaded_records:
                    file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(self.completed_task_ids)

    def prepare_output_files(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)
        predictions_path, metrics_path = self._resolve_output_paths(output_dir)
        self._prepared_output_dir = output_dir
        self._predictions_path = predictions_path
        self._metrics_path = metrics_path

        if bool(self.config.get("experiment.save_predictions", True)):
            if not os.path.exists(predictions_path) or not self._resume_enabled():
                with open(predictions_path, "w", encoding="utf-8"):
                    pass

    def _build_result_record(self, prediction: Dict[str, Any], sample: Dict[str, Any]) -> Dict[str, Any]:
        task_type = str(sample.get("task_type", self.config.get("data.task_type", "math_open"))).strip()
        pred_answer = prediction.get("pred_answer", "")
        gt_answer = sample.get("gt_answer", "")
        score = float(score_answer(pred_answer, gt_answer, task_type=task_type))

        return {
            "task_id": str(prediction.get("task_id", sample.get("task_id", ""))),
            "dataset_key": str(sample.get("dataset_key", self.config.get("data.dataset_key", ""))),
            "task_type": task_type,
            "question": sample.get("question", ""),
            "pred_answer": pred_answer,
            "pred_normalized_answer": normalize_answer(pred_answer, task_type=task_type),
            "gt_answer": gt_answer,
            "gt_normalized_answer": normalize_answer(gt_answer, task_type=task_type),
            "raw_completions": prediction.get("raw_completions", []),
            "processed_completions": prediction.get("processed_completions", []),
            "extracted_answers": prediction.get("extracted_answers", []),
            "normalized_answers": prediction.get("normalized_answers", []),
            "answer_counts": prediction.get("answer_counts", {}),
            "selected_count": int(prediction.get("selected_count", 0)),
            "majority_ratio": float(prediction.get("majority_ratio", 0.0)),
            "is_tie": bool(prediction.get("is_tie", False)),
            "samples_requested": int(prediction.get("samples_requested", 0)),
            "samples_collected": int(prediction.get("samples_collected", 0)),
            "prompt_style": str(prediction.get("prompt_style", "")),
            "generation_mode": str(prediction.get("generation_mode", "")),
            "total_text_tokens": int(prediction.get("total_text_tokens", 0)),
            "avg_text_tokens_per_completion": float(
                prediction.get("avg_text_tokens_per_completion", 0.0)
            ),
            "prompt_tokens": int(prediction.get("prompt_tokens", 0)),
            "latency_seconds": float(prediction.get("latency_seconds", 0.0)),
            "score": score,
            "is_correct": score >= float(self.config.get("evaluation.correct_threshold", 1.0)),
            "metadata": sample.get("metadata", {}),
            "prompt_text": prediction.get("prompt_text", ""),
            "model_name": str(self.config.get("model.name", "")),
            # Length retry metadata (vLLM backend only).
            "finish_reasons": prediction.get("finish_reasons", []),
            "length_limited_count": int(prediction.get("length_limited_count", 0)),
            "length_retry_applied": bool(prediction.get("length_retry_applied", False)),
            "length_retry_attempts": int(prediction.get("length_retry_attempts", 0)),
            "length_retry_max_tokens": prediction.get("length_retry_max_tokens"),
            "length_retry_recovered": int(prediction.get("length_retry_recovered", 0)),
        }

    def update(self, prediction: Dict[str, Any], sample: Dict[str, Any]) -> Dict[str, Any]:
        result_record = self._build_result_record(prediction, sample)
        self.results.append(result_record)
        self.completed_task_ids.add(str(result_record.get("task_id", "")))
        return result_record

    def append_prediction_record(self, result_record: Dict[str, Any]) -> None:
        if not bool(self.config.get("experiment.save_predictions", True)):
            return
        if self._predictions_path is None:
            raise RuntimeError("Output files must be prepared before incremental saving.")

        with open(self._predictions_path, "a", encoding="utf-8") as file_obj:
            file_obj.write(json.dumps(result_record, ensure_ascii=False) + "\n")

    def compute_metrics(self) -> Dict[str, Any]:
        total_samples = len(self.results)
        if total_samples == 0:
            return {
                "num_samples": 0,
                "accuracy": 0.0,
                "exact_match_rate": 0.0,
                "avg_text_tokens": 0.0,
                "avg_latency_seconds": 0.0,
                "avg_majority_ratio": 0.0,
                "avg_samples_requested": 0.0,
                "avg_samples_collected": 0.0,
                "total_generated_completions": 0,
                "run_name": str(self.config.render_template(self.config.get("experiment.run_name", "run"))),
                "dataset_key": str(self.config.get("data.dataset_key", "")),
                "prompt_style": str(self.config.get("prompt.style", "")),
                "generation_mode": str(self.config.get("generation.mode", "")),
                "num_generation_samples": int(self.config.get("generation.num_samples", 1)),
                "model_name": str(self.config.get("model.name", "")),
            }

        correct_count = sum(1 for record in self.results if record.get("is_correct") is True)
        total_score = sum(float(record.get("score", 0.0)) for record in self.results)
        total_text_tokens = sum(int(record.get("total_text_tokens", 0)) for record in self.results)
        total_generated_completions = sum(
            int(record.get("samples_collected", 0)) for record in self.results
        )

        metrics = {
            "num_samples": total_samples,
            "accuracy": total_score / total_samples,
            "exact_match_rate": correct_count / total_samples,
            "avg_text_tokens": total_text_tokens / total_samples,
            "avg_latency_seconds": mean(
                float(record.get("latency_seconds", 0.0)) for record in self.results
            ),
            "avg_majority_ratio": mean(
                float(record.get("majority_ratio", 0.0)) for record in self.results
            ),
            "avg_samples_requested": mean(
                int(record.get("samples_requested", 0)) for record in self.results
            ),
            "avg_samples_collected": mean(
                int(record.get("samples_collected", 0)) for record in self.results
            ),
            "total_generated_completions": total_generated_completions,
            "run_name": str(
                self.config.render_template(self.config.get("experiment.run_name", "run"))
            ),
            "dataset_key": str(self.config.get("data.dataset_key", "")),
            "prompt_style": str(self.config.get("prompt.style", "")),
            "generation_mode": str(self.config.get("generation.mode", "")),
            "num_generation_samples": int(self.config.get("generation.num_samples", 1)),
            "model_name": str(self.config.get("model.name", "")),
        }
        return metrics

    def save_results(self, output_dir: str) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        if self._prepared_output_dir != output_dir or self._predictions_path is None:
            self.prepare_output_files(output_dir)

        metrics = self.compute_metrics()
        if bool(self.config.get("experiment.save_metrics", True)):
            metrics_path = self._metrics_path or self._resolve_output_paths(output_dir)[1]
            with open(metrics_path, "w", encoding="utf-8") as file_obj:
                json.dump(metrics, file_obj, ensure_ascii=False, indent=2)
        return metrics
