"""Main entry point for text-only self-consistency experiments."""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import random
import time
from typing import Any

LOGGER = logging.getLogger(__name__)


def _configure_process_title(config: ConfigManager) -> None:
    configured_title = os.environ.get(
        "C2F_PROCESS_TITLE",
        config.get("runtime.process_title", ""),
    )
    process_title = str(configured_title).strip()
    if not process_title:
        return

    try:
        import setproctitle  # type: ignore

        setproctitle.setproctitle(process_title)
    except Exception:
        pass

    try:
        libc = ctypes.CDLL(None)
        libc.prctl(15, ctypes.c_char_p(process_title.encode("utf-8")[:15]), 0, 0, 0)
    except Exception:
        pass


def _configure_runtime(config: ConfigManager) -> None:
    import numpy as np
    import torch

    seed = int(config.get("runtime.seed", config.get("project.seed", 42)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    allow_tf32 = bool(config.get("runtime.allow_tf32", True))
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32


def _configure_logging(config: ConfigManager) -> None:
    level = getattr(logging, str(config.get("logging.level", "INFO")).upper(), logging.INFO)
    log_format = str(
        config.get(
            "logging.format",
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    )
    handlers = [logging.StreamHandler()]

    if bool(config.get("logging.save_to_file", False)):
        log_file_path = config.render_template(config.get("logging.filename", "run.log"))
        log_file_path = os.path.expanduser(str(log_file_path))
        if not os.path.isabs(log_file_path):
            project_root = os.path.dirname(__file__)
            log_file_path = os.path.abspath(os.path.join(project_root, log_file_path))
        os.makedirs(os.path.dirname(log_file_path) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file_path, encoding="utf-8"))

    logging.basicConfig(level=level, format=log_format, handlers=handlers, force=True)


def _resolve_output_dir(config: ConfigManager) -> str:
    raw_output_dir = config.get("experiment.output_dir", "outputs/default_run")
    rendered_output_dir = config.render_template(raw_output_dir)
    candidate = os.path.expanduser(str(rendered_output_dir))
    if os.path.isabs(candidate):
        return os.path.abspath(candidate)
    project_root = os.path.dirname(__file__)
    return os.path.abspath(os.path.join(project_root, candidate))


def _save_effective_config(config: ConfigManager, output_dir: str) -> None:
    if not bool(config.get("experiment.save_effective_config", True)):
        return
    filename = str(
        config.render_template(
            config.get("experiment.effective_config_filename", "effective_config.yaml")
        )
    )
    config.save(os.path.join(output_dir, filename))


def _update_project_summary(config: ConfigManager) -> None:
    from src.result_summary import collect_run_summaries, write_project_summary

    if not bool(config.get("summary.enabled", True)):
        return

    project_root = os.path.dirname(__file__)
    outputs_root = os.path.abspath(
        os.path.join(project_root, str(config.get("summary.outputs_root", "outputs")))
    )
    summary_dir = os.path.abspath(
        os.path.join(project_root, str(config.get("summary.output_dir", "outputs/summary")))
    )
    summary_records = collect_run_summaries(outputs_root)
    write_project_summary(
        summary_records=summary_records,
        summary_dir=summary_dir,
        json_filename=str(config.get("summary.json_filename", "summary.json")),
        csv_filename=str(config.get("summary.csv_filename", "summary.csv")),
    )


def _build_prediction(
    config: ConfigManager,
    sample: dict,
    prompt_text: str,
    generation_result: dict,
    vote_result: dict,
    latency_seconds: float,
) -> dict:
    return {
        "task_id": str(sample.get("task_id", "")),
        "pred_answer": vote_result.get("selected_answer", ""),
        "raw_completions": generation_result.get("raw_answers", generation_result.get("answers", [])),
        "processed_completions": generation_result.get(
            "processed_answers",
            generation_result.get("answers", []),
        ),
        "extracted_answers": vote_result.get("extracted_answers", []),
        "normalized_answers": vote_result.get("normalized_answers", []),
        "answer_counts": vote_result.get("answer_counts", {}),
        "selected_count": int(vote_result.get("selected_count", 0)),
        "majority_ratio": float(vote_result.get("majority_ratio", 0.0)),
        "is_tie": bool(vote_result.get("is_tie", False)),
        "samples_requested": int(config.get("generation.num_samples", 1)),
        "samples_collected": len(generation_result.get("answers", [])),
        "prompt_style": str(config.get("prompt.style", "")),
        "generation_mode": str(config.get("generation.mode", "")),
        "total_text_tokens": int(generation_result.get("total_text_tokens", 0)),
        "avg_text_tokens_per_completion": float(generation_result.get("avg_text_tokens", 0)),
        "prompt_tokens": int(generation_result.get("prompt_tokens", 0)),
        "latency_seconds": float(latency_seconds),
        "prompt_text": prompt_text if bool(config.get("experiment.save_prompt_text", True)) else "",
        # Length retry metadata (vLLM backend only).
        "finish_reasons": generation_result.get("finish_reasons", []),
        "length_limited_count": int(generation_result.get("length_limited_count", 0)),
        "length_retry_applied": bool(generation_result.get("length_retry_applied", False)),
        "length_retry_attempts": int(generation_result.get("length_retry_attempts", 0)),
        "length_retry_max_tokens": generation_result.get("length_retry_max_tokens"),
        "length_retry_recovered": int(generation_result.get("length_retry_recovered", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run text-only self-consistency experiments."
    )
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "configs", "default_config.yaml"),
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    from tqdm.auto import tqdm

    from src.answer_utils import majority_vote
    from src.config_manager import ConfigManager
    from src.data_loader import LocalTextDataset
    from src.evaluator import Evaluator
    from src.prompt_builder import PromptBuilder

    config = ConfigManager(config_path=args.config)
    _configure_process_title(config)
    _configure_runtime(config)
    _configure_logging(config)

    output_dir = _resolve_output_dir(config)
    os.makedirs(output_dir, exist_ok=True)

    dataset = LocalTextDataset(config)
    prompt_builder = PromptBuilder(config)

    backend = str(config.get("model.backend", "hf")).strip().lower()
    if backend == "vllm":
        from src.text_vllm_engine import TextvLLMEngine
        engine = TextvLLMEngine(config)
    else:
        from src.text_engine import TextGenerationEngine
        engine = TextGenerationEngine(config)

    evaluator = Evaluator(config)

    resumed_count = evaluator.restore_existing_results(output_dir)
    evaluator.prepare_output_files(output_dir)
    _save_effective_config(config, output_dir)

    batch_size = int(config.get("data.batch_size", 1))
    if batch_size <= 0:
        raise ValueError(f"data.batch_size must be positive, got {batch_size}.")

    progress_label = str(
        config.render_template(config.get("experiment.run_name", "run"))
    ).strip() or "run"
    progress_bar = tqdm(
        total=int(getattr(dataset, "dataset_length", 0) or 0),
        desc=progress_label,
        unit="sample",
        dynamic_ncols=True,
        initial=resumed_count,
    )

    processed_samples = 0
    skipped_samples = 0
    batch = dataset.get_batch(batch_size)

    try:
        while batch:
            pending_batch = [
                sample
                for sample in batch
                if str(sample.get("task_id", "")) not in evaluator.completed_task_ids
            ]
            skipped_samples += len(batch) - len(pending_batch)

            for sample in pending_batch:
                messages, prompt_text = prompt_builder.build_messages(sample)
                started_at = time.perf_counter()
                generation_result = engine.generate_samples(
                    messages=messages,
                    num_samples=int(config.get("generation.num_samples", 1)),
                )
                latency_seconds = time.perf_counter() - started_at
                vote_result = majority_vote(
                    generation_result.get(
                        "processed_answers",
                        generation_result.get("answers", []),
                    ),
                    task_type=str(sample.get("task_type", "math_open")),
                )
                prediction = _build_prediction(
                    config=config,
                    sample=sample,
                    prompt_text=prompt_text,
                    generation_result=generation_result,
                    vote_result=vote_result,
                    latency_seconds=latency_seconds,
                )
                result_record = evaluator.update(prediction, sample)
                evaluator.append_prediction_record(result_record)
                processed_samples += 1
                progress_bar.update(1)

            batch = dataset.get_batch(batch_size)
    finally:
        progress_bar.close()

    metrics = evaluator.save_results(output_dir)
    _update_project_summary(config)
    LOGGER.info(
        "Processed %d new samples. Resumed %d samples. Skipped %d already-completed samples.",
        processed_samples,
        resumed_count,
        skipped_samples,
    )
    LOGGER.info("Final metrics: %s", metrics)


if __name__ == "__main__":
    main()
